"""Cache segmentado do bloco X03 da extensão de 20/11/2026 [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md``, seções 4.4 e 10.3. Dados
SINTÉTICOS e geometria FABRICADA (``tests/extensao_x03_fabricados.py``); nenhum número é resultado. Sem TensorFlow.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from irisauth.data import layout, preprocess, segcache

from extensao_x03_fabricados import circulo, escrever_variantes, fabricar_segcache, fabricar_x02, geometria_de


# ----------------------------------------------------------------------------
# Regra do recorte e da máscara (seções 4.4.1 e 4.4.2)
# ----------------------------------------------------------------------------

def test_recorte_de_um_circulo_poe_a_borda_a_60_pixels_do_centro():
    h, w, cx, cy, r = 480, 640, 331.3, 227.8, 97.0
    img = np.where(circulo(h, w, cx, cy, r), 30, 200).astype(np.uint8)
    rec = segcache.crop_image(img, cx, cy, r)
    assert rec.shape == (150, 150) and rec.dtype == np.uint8
    assert segcache.crop_step(r) == pytest.approx(r / 60.0)
    # ao longo da linha e da coluna centrais, a transição fica a 60 pixels do centro (74,5), com tolerância de 1
    for perfil in (rec[74].astype(float), rec[75].astype(float), rec[:, 74].astype(float)):
        dentro = np.flatnonzero(perfil < 115)
        assert abs((dentro.max() - dentro.min() + 1) / 2.0 - 60.0) <= 1.0
        assert abs((dentro.max() + dentro.min()) / 2.0 - 74.5) <= 1.0
    # o quadrado cabe inteiro na imagem: nenhum pixel do recorte vem de fora
    assert segcache.crop_content_box(cx, cy, r, w, h) == (0, 0, 150, 150)


def test_caixa_de_conteudo_quando_o_quadrado_sai_da_imagem():
    h, w = 280, 320
    cx, cy, r = 40.0, 250.0, 60.0          # perto da borda esquerda e da de baixo
    img = np.full((h, w), 100, dtype=np.uint8)
    rec = segcache.crop_image(img, cx, cy, r)
    u0, v0, u1, v1 = segcache.crop_content_box(cx, cy, r, w, h)
    s, c = r / 60.0, 74.5
    assert u0 == math.ceil(c - cx / s) and u1 == 150 and v0 == 0
    assert v1 == min(150, math.floor(c + (h - 1 - cy) / s) + 1)
    # dentro da caixa o ponto amostrado cai na imagem; fora dela, a pelo menos 1 pixel da borda, o recorte vale 255
    u = np.arange(150)
    x = cx + (u - c) * s
    assert np.all((x[u0:u1] >= 0) & (x[u0:u1] <= w - 1)) and np.all(x[:u0] < 0)
    longe = u[x <= -1.0]
    assert longe.size and np.all(rec[:, longe] == 255)
    assert np.all(rec[v0:v1, u0:u1] == 100)


def _mascara_lenta(m_img: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    """Bilinear exato em float64, ponto a ponto, fundo 0 (sem warpAffine)."""
    h, w = m_img.shape
    s, c = r / 60.0, 74.5
    out = np.zeros((150, 150))
    f = m_img.astype(np.float64)
    for v in range(150):
        for u in range(150):
            x, y = cx + (u - c) * s, cy + (v - c) * s
            x0, y0 = math.floor(x), math.floor(y)
            ax, ay = x - x0, y - y0
            soma = 0.0
            for dy, wy in ((0, 1 - ay), (1, ay)):
                for dx, wx in ((0, 1 - ax), (1, ax)):
                    yy, xx = y0 + dy, x0 + dx
                    if 0 <= yy < h and 0 <= xx < w:
                        soma += wy * wx * f[yy, xx]
            out[v, u] = soma
    return out


def test_mascara_de_s2_contra_implementacao_lenta():
    h, w, cx, cy, r = 240, 320, 161.4, 118.9, 55.0
    rng = np.random.default_rng(7)
    gray = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    iris, pupila = circulo(h, w, cx, cy, r), circulo(h, w, cx, cy, 0.4 * r)
    m_img = segcache.iris_pixel_mask(iris, pupila, gray)
    assert np.array_equal(m_img, iris & ~pupila & (gray < 254))
    rapido = segcache.crop_mask(m_img, cx, cy, r)
    exato = _mascara_lenta(m_img, cx, cy, r)
    lento = exato > 0.5
    difere = rapido != lento
    # o OpenCV quantiza as coordenadas em 1/32 de pixel: só pixels com valor muito perto de 0,5 podem diferir
    assert difere.mean() <= 0.01
    assert np.all(np.abs(exato[difere] - 0.5) < 1.0 / 16)
    rec = segcache.crop_image(gray, cx, cy, r)
    s2 = segcache.masked_crop(rec, rapido)
    assert np.array_equal(s2[rapido], rec[rapido]) and np.all(s2[~rapido] == 255)


def test_empacotamento_das_mascaras_ida_e_volta():
    rng = np.random.default_rng(3)
    m = rng.random((5, 150, 150)) > 0.5
    p = segcache.pack_masks(m)
    assert p.shape == (5, 2813)
    assert np.array_equal(segcache.unpack_masks(p), m)


# ----------------------------------------------------------------------------
# Montagem, carga e conferência (seções 4.4.3 e 5.2, CR4)
# ----------------------------------------------------------------------------

@pytest.fixture()
def montado(fresh_smoke_cfg):
    cfg = fresh_smoke_cfg
    escrever_variantes(cfg.config_path)
    resumo = fabricar_segcache(cfg, {"thousand": (1, 5, 9), "interval": (0,), "lamp": ()})
    return cfg, resumo


def test_linha_sem_geometria_vale_255_e_s2_e_255_fora_da_mascara(montado):
    cfg, resumo = montado
    assert resumo["thousand"]["n_with_geometry"] == len(layout.load_manifest(cfg, "thousand")) - 3
    geo = segcache.load_geometry(cfg, "thousand")
    assert not geo.has_geometry[[1, 5, 9]].any() and geo.has_geometry.sum() == len(geo.image_ids) - 3
    for kind in segcache.SEGMENTED_INPUTS:
        imagens, ids = segcache.load_segcache(cfg, "thousand", kind)
        assert ids == layout.load_manifest(cfg, "thousand")["image_id"].tolist()
        assert np.all(np.asarray(imagens[[1, 5, 9]]) == 255)
        meta = json.loads(segcache.segcache_paths(cfg, "thousand", kind)[1].read_text(encoding="utf-8"))
        assert meta["input"] == kind and meta["n_without_geometry"] == 3 and meta["geometry_sha256"] == geo.sha256
        rel = segcache.check_segcache(cfg, "thousand", kind, imagens, meta, geo, full=True)
        assert rel["canary_rebuilt"] >= 1
    s2, _ = segcache.load_segcache(cfg, "thousand", segcache.INPUT_MASK)
    mascaras = segcache.unpack_masks(geo.masks)
    assert np.all(np.asarray(s2)[~mascaras] == 255)
    # o recorte guardado é o da regra 4.4.1 refeito aqui
    s1, _ = segcache.load_segcache(cfg, "thousand", segcache.INPUT_CROP)
    manifest = layout.load_manifest(cfg, "thousand")
    gray = preprocess.read_gray(layout.image_path(cfg, manifest["rel_path"].iloc[2]))
    cx, cy, r = geometria_de(2, gray.shape[0], gray.shape[1])
    assert np.array_equal(np.asarray(s1[2]), segcache.crop_image(gray, cx, cy, r))
    assert tuple(geo.boxes[2]) == segcache.crop_content_box(cx, cy, r, gray.shape[1], gray.shape[0])


def test_canario_acusa_linha_alterada_e_tem_geometria_divergente(montado):
    cfg, _ = montado
    npy, meta_path = segcache.segcache_paths(cfg, "thousand", segcache.INPUT_CROP)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    linha = next(r for r in meta["canary_rows"] if r not in (1, 5, 9))
    arr = np.load(npy, mmap_mode="r+")
    arr[linha, 10, 10] = (int(arr[linha, 10, 10]) + 1) % 256
    arr.flush()
    del arr
    with pytest.raises(segcache.SegCacheError, match="não confere"):
        segcache.load_segcache(cfg, "thousand", segcache.INPUT_CROP)
    # índice do X02 trocado depois da montagem: o SHA-256 registrado não confere
    fabricar_x02(cfg, "thousand", (1, 5))
    with pytest.raises(segcache.SegCacheError, match="índice do X02"):
        segcache.load_segcache(cfg, "thousand", segcache.INPUT_MASK)


def test_recusa_reconstrucao_implicita_e_sobrescrita(fresh_smoke_cfg):
    cfg = fresh_smoke_cfg
    escrever_variantes(cfg.config_path)
    from irisauth.models.variants import load_variant_config

    vcfg = load_variant_config(cfg.config_path, "seg_recorte")
    with pytest.raises(FileNotFoundError, match="nunca é reconstruído"):
        segcache.load_input_cache(vcfg, "thousand", build=True)
    with pytest.raises(segcache.SegCacheError, match="índice do X02 não encontrado"):
        segcache.build_segcache(cfg, "thousand")
    fabricar_x02(cfg, "thousand", ())
    segcache.build_segcache(cfg, "thousand")
    with pytest.raises(segcache.SegCacheError, match="não sobrescreve"):
        segcache.build_segcache(cfg, "thousand")


def test_hash_divergente_do_arquivo_bruto_para_a_montagem(fresh_smoke_cfg):
    cfg = fresh_smoke_cfg
    fabricar_x02(cfg, "lamp", ())
    manifest = layout.load_manifest(cfg, "lamp")
    alvo = layout.image_path(cfg, manifest["rel_path"].iloc[3])
    alvo.write_bytes(alvo.read_bytes() + b"\x00")
    with pytest.raises(segcache.SegCacheError, match="SHA-256 do arquivo"):
        segcache.build_segcache(cfg, "lamp")
    assert not segcache.segcache_paths(cfg, "lamp", segcache.INPUT_CROP)[0].exists()  # nada gravado pela metade


def test_decodificacao_diferente_e_contada(fresh_smoke_cfg):
    cfg = fresh_smoke_cfg
    fabricar_x02(cfg, "interval", (), decod_diferente=(2, 4))
    resumo = segcache.build_segcache(cfg, "interval")
    assert resumo["n_decodificacao_diferente"] == 2
    geo = segcache.load_geometry(cfg, "interval")
    assert list(np.flatnonzero(~geo.decod_equal)) == [2, 4]


# ----------------------------------------------------------------------------
# Pares restritos e despacho (seção 10.1)
# ----------------------------------------------------------------------------

def test_restrict_pairset_contagens_reindexacao_e_hash(smoke_cfg):
    pairs = layout.load_pairs(smoke_cfg, layout.thousand_pairset_name("val", 0))
    ids = [str(i) for i in pairs.image_ids]
    keep = set(ids[1:])                      # tira a primeira imagem
    restrito = segcache.restrict_pairset(pairs, keep)
    tira = (pairs.idx_a == 0) | (pairs.idx_b == 0)
    assert restrito.n_pairs == int((~tira).sum())
    assert restrito.n_genuine == int(((pairs.label == 1) & ~tira).sum())
    assert [str(i) for i in restrito.image_ids] == ids[1:]
    # os pares restritos são os mesmos pares, reindexados
    a = np.asarray(restrito.image_ids)[restrito.idx_a]
    b = np.asarray(restrito.image_ids)[restrito.idx_b]
    assert np.array_equal(a, np.asarray(pairs.image_ids)[pairs.idx_a[~tira]])
    assert np.array_equal(b, np.asarray(pairs.image_ids)[pairs.idx_b[~tira]])
    assert np.array_equal(restrito.subj_a, pairs.subj_a[~tira])
    assert restrito.meta["fold"] == pairs.meta["fold"] and restrito.meta["part"] == "val"
    assert restrito.meta["restricted_from"]["content_sha256"] == layout.pairset_content_sha256(pairs)
    assert layout.pairset_content_sha256(restrito) != layout.pairset_content_sha256(pairs)
    assert layout.pairset_content_sha256(segcache.restrict_pairset(pairs, keep)) == layout.pairset_content_sha256(restrito)
    igual = segcache.restrict_pairset(pairs, set(ids))
    assert layout.pairset_content_sha256(igual) == layout.pairset_content_sha256(pairs)


def test_despacho_sem_chaves_novas_e_exatamente_o_preprocess(fresh_smoke_cfg, monkeypatch):
    cfg = fresh_smoke_cfg
    preprocess.build_cache(cfg, "thousand")
    assert not segcache.uses_new_keys(cfg) and segcache.preprocess_input(cfg) == "full"
    imagens, ids = segcache.load_input_cache(cfg, "thousand", build=False)
    ref, ref_ids = preprocess.load_cache(cfg, "thousand", build=False)
    assert ids == ref_ids and np.array_equal(np.asarray(imagens), np.asarray(ref))
    npy, meta = segcache.input_cache_info(cfg, "thousand")
    assert npy == preprocess.cache_paths(cfg, "thousand")[0] and meta == preprocess.read_cache_meta(cfg, "thousand")
    chamadas = []
    monkeypatch.setattr(preprocess, "load_cache", lambda *a, **k: chamadas.append((a, k)) or ("x", ["y"]))
    assert segcache.load_input_cache(cfg, "thousand", mmap=False, build=True) == ("x", ["y"])
    assert chamadas == [((cfg, "thousand"), {"mmap": False, "build": True})]


def test_chaves_novas_so_em_variante_e_entrada_segmentada_exige_subconjunto(fresh_smoke_cfg, tmp_path):
    import yaml

    from irisauth.config import load_config

    base = tmp_path / "x.yaml"
    base.write_text(yaml.safe_dump({"_base_": str(fresh_smoke_cfg.config_path), "preprocess": {"input": "iris_crop"},
                                    "train": {"subset": "with_geometry"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="arquivo de variante"):
        segcache.check_keys(load_config(base))
    base.write_text(yaml.safe_dump({"_base_": str(fresh_smoke_cfg.config_path), "variant": "x",
                                    "preprocess": {"input": "iris_crop"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="exige train.subset"):
        segcache.check_keys(load_config(base))
    base.write_text(yaml.safe_dump({"_base_": str(fresh_smoke_cfg.config_path), "variant": "x",
                                    "preprocess": {"input": "polar"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="preprocess.input inválido"):
        segcache.preprocess_input(load_config(base))
