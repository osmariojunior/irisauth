"""Desvios condicionais do bloco X03 nos módulos registrados [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md``, seções 5.2 (CR1 e CR2),
10.2 e 10.3. O que se testa:

1. sem as chaves novas, ``augment_batch`` dá o mesmo SHA-256 gravado ANTES da mudança (código da cópia congelada do
   X01, ``execucoes/2026-11-21_0106_a1_x01_replicas``, que é o código anterior à mudança do X03);
2. com a máscara de conteúdo, o fundo fica em 255 e o consumo do gerador aleatório é o mesmo;
3. sem as chaves novas, a impressão digital do perfil de fumaça é a gravada antes da mudança; com elas, muda só nas
   chaves novas;
4. o filtro de treino, os pares de validação restritos, as caixas e as máscaras do treino;
5. ``embed_dataset`` com entrada segmentada grava só as linhas com geometria, e ``cosine_pair_scores`` dá ``NaN``
   nos demais pares;
6. ``IrisEmbedder`` recusa imagem bruta num modelo segmentado; ``e1_run`` recusa ``latency`` e
   ``score_a_all_epochs`` nessas variantes;
7. (fumaça, só com ``IRISAUTH_X03_FUMACA_TREINO=1`` e ``IRISAUTH_DEVICE=cpu``) um treino de 1 época do braço S2 em
   CPU e a avaliação dele pelo ``e1_run``;
8. (X03, AJUSTE de 21/11/2026 (adendo 7): item que faltava nesta lista; o teste é o do caminho adverso, ajuste D1)
   com entrada segmentada, ``e1_run`` deixa fora só a base que o X02 marca fora (limite ou corte), sem falhar o
   comando dos braços S; sem o resumo do X02, com a base não marcada ou com o X03 que não pode começar, a falta do
   cache continua sendo erro; o Thousand nunca fica fora, e o braço C e o perfil sem variante não mudam.

Dados SINTÉTICOS e geometria FABRICADA; nenhum número é resultado. Só o item 7 importa o TensorFlow.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from irisauth.config import load_config
from irisauth.data import layout, preprocess, segcache
from irisauth.models.augment import AugmentConfig, augment_batch, batch_rng, content_box

from extensao_x03_fabricados import circulo, escrever_variantes, fabricar_segcache

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
# Valores de referência do controle CR2, calculados com o código ANTERIOR à mudança do X03 (o da cópia congelada do
# X01, idêntico ao do repositório antes da mudança: mesmos SHA-256 de train.py, augment.py, embed.py, embedder.py,
# e1_run.py, preprocess.py, layout.py, modelspec.py, config.py e variants.py), pelo roteiro de referência do agente.
REF_AUGMENT = {
    "lote_sha256": "be670a4f2e34e781565dd9e4038b63ed350c646a798f384cb709f8c2706dffc1",
    "com_caixa_sha256": "1642257494442757c083785e011daf152ae18e6859166c38871d1ffea5159dce",
    "sem_caixa_sha256": "29f4ea3be77a70dc32b170f77401510f115cb8921f37e9fd6ae9d978d2bf30b5",
    "desligado_sha256": "c372816fc83f547fcce158722f69931730438d96675b069346a9929b03366f4c",
}
# {arquivo de configs/: [impressão digital do fold 0, do fold 1]}; mesma origem (código anterior à mudança).
REF_FUMACA = {
    "a1_smoke.yaml": [
        "ec4a718d7907ba6b0593fa80e0c4e6c35a5c29991b28593e70d9fcdaccaaf61f",
        "a491d21d59be540ef449f08f5c5add4a06f8aa23b26839599cea72d7b7304584",
    ],
    "smoke.yaml": [
        "ec4a718d7907ba6b0593fa80e0c4e6c35a5c29991b28593e70d9fcdaccaaf61f",
        "a491d21d59be540ef449f08f5c5add4a06f8aa23b26839599cea72d7b7304584",
    ],
    "variants/a1_smoke/x01_r1.yaml": [
        "467594a9c1abef7828c955db95d2bdbb07ef61699576671cca37fc7142db194c",
        "a9a8f00772106b08cb54db486cb9d5c5f8c3f09f9cc000e1fc4648d40bf44fbc",
    ],
    "variants/smoke/entrada_128.yaml": [
        "f07a7c0c2531b33e8f85ddb99d74aaa73ad6c6a7c89bef77d5c31742a9ab06d4",
        "777f4bee820adcd896b14db2c9da8d005cf1e9843f02dab5e60fd0e1a6ce7551",
    ],
    "variants/smoke/margem_zero.yaml": [
        "25782c2f5b3c7822e363d02e4262d46733b5b2d5632d36ca8152b51559518114",
        "b82629a29f15c5969caea26ccb1463e242182dcdfefbd2bead7eab1a063512e7",
    ],
    "variants/smoke/resnet50.yaml": [
        "bf9b544ac558157b52a1add7d3de90beb07fc6745e911702c4121d2baf2a8931",
        "34c082458505ad3e889d964c8174dad78edade4f2d88d9db86c609b5912fe562",
    ],
    "variants/smoke/sem_aumento.yaml": [
        "c5c9634f656f10a236bd45f86f0660f7e35b82d87fd8e3c10a565beab654386d",
        "2b02f22f48fd469b1b2f932683a979f639a161e216bd04443edabe09ea9d403b",
    ],
}
CHAVES_NOVAS = {"preprocess.input", "train_subset", "subset_sha256", "crop_sha256"}


def lote_sintetico() -> np.ndarray:
    """O mesmo lote do roteiro de referência: 8 quadros 150x150 com faixas de preenchimento (sem imagem real)."""
    rng = np.random.default_rng(20261121)
    quadros = []
    for i in range(8):
        h, w = (480, 640) if i % 2 == 0 else (280, 320)
        yy, xx = np.mgrid[0:h, 0:w]
        img = 90 + 100 * xx / w + rng.normal(0, 6, size=(h, w))
        img[(yy - h * 0.5) ** 2 + (xx - w * (0.3 + 0.05 * i)) ** 2 < (h * 0.15) ** 2] = 20 + 3 * i
        quadros.append(preprocess.resize_keep_aspect(np.clip(img, 0, 254).astype(np.uint8), 150, 150, 255))
    return np.stack(quadros)


def caixas_do_lote() -> list:
    return [content_box(640, 480, 150, 150) if i % 2 == 0 else content_box(320, 280, 150, 150) for i in range(8)]


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ----------------------------------------------------------------------------
# 1 e 2. Aumento de dados
# ----------------------------------------------------------------------------

def test_augment_sem_mascara_igual_a_referencia_gravada_antes_da_mudanca():
    lote = lote_sintetico()
    assert _sha(lote) == REF_AUGMENT["lote_sha256"]
    assert _sha(augment_batch(lote, batch_rng(11, 3, 7), AugmentConfig(), caixas_do_lote(), 255)) == \
        REF_AUGMENT["com_caixa_sha256"]
    assert _sha(augment_batch(lote, batch_rng(11, 3, 7), AugmentConfig(), None, 255)) == REF_AUGMENT["sem_caixa_sha256"]
    assert _sha(augment_batch(lote, batch_rng(11, 3, 7), AugmentConfig(enabled=False), caixas_do_lote(), 255)) == \
        REF_AUGMENT["desligado_sha256"]
    # content_masks=None explícito é o mesmo caminho
    assert _sha(augment_batch(lote, batch_rng(11, 3, 7), AugmentConfig(), caixas_do_lote(), 255,
                              content_masks=None)) == REF_AUGMENT["com_caixa_sha256"]


def test_augment_com_mascara_fundo_em_255_e_mesmo_consumo_do_gerador():
    lote = lote_sintetico()
    mascaras = np.stack([circulo(150, 150, 74.5 + i, 74.5 - i, 40 + 2 * i) for i in range(8)])
    # geometria nula (rotação 0, translação 0, zoom 1): a máscara levada pela transformação é a própria máscara
    parada = AugmentConfig(rotation_deg=0.0, translate_frac=0.0, zoom_min=1.0, zoom_max=1.0)
    out = augment_batch(lote, batch_rng(5, 0, 0), parada, caixas_do_lote(), 255, content_masks=mascaras)[..., 0]
    assert np.all(out[~mascaras] == 1.0)
    assert np.any(out[mascaras] != lote[mascaras] / 255.0)        # brilho e contraste valem dentro da máscara
    # consumo do gerador: depois do lote, o estado é o mesmo com e sem máscara
    g1, g2 = batch_rng(11, 3, 7), batch_rng(11, 3, 7)
    augment_batch(lote, g1, AugmentConfig(), caixas_do_lote(), 255)
    augment_batch(lote, g2, AugmentConfig(), caixas_do_lote(), 255, content_masks=mascaras)
    assert g1.bit_generator.state == g2.bit_generator.state
    with pytest.raises(ValueError, match="content_masks"):
        augment_batch(lote, batch_rng(1, 0, 0), AugmentConfig(), None, 255, content_masks=mascaras[:3])


# ----------------------------------------------------------------------------
# 3. Impressão digital
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("arquivo", sorted(REF_FUMACA))
def test_impressao_digital_da_fumaca_sem_chaves_igual_a_gravada_antes(arquivo):
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload

    cfg = load_config(CONFIGS / arquivo)
    if not layout.split_path(cfg, 0).is_file():
        pytest.skip("dados do perfil de fumaça ausentes nesta máquina")
    assert [fingerprint_of(training_fingerprint_payload(cfg, k)) for k in (0, 1)] == REF_FUMACA[arquivo]


def _variante(cfg, braco: str):
    from irisauth.models.variants import load_variant_config

    return load_variant_config(cfg.config_path, {"S1": "seg_recorte", "S2": "seg_mascara", "C": "olho_inteiro_geo"}[braco])


@pytest.fixture()
def tudo_com_geometria(fresh_smoke_cfg):
    cfg = fresh_smoke_cfg
    escrever_variantes(cfg.config_path)
    fabricar_segcache(cfg, {}, bases=("thousand",))
    return cfg


def test_com_as_chaves_a_impressao_muda_so_nas_chaves_novas(tudo_com_geometria):
    from irisauth.models.train import payload_differences, training_fingerprint_payload

    cfg = tudo_com_geometria
    principal = training_fingerprint_payload(cfg, 0)
    assert not ({k.split(".")[0] for k in CHAVES_NOVAS} - {"preprocess"}) & set(principal)
    assert "input" not in principal["preprocess"]
    for braco, esperadas in (("C", {"train_subset", "subset_sha256"}), ("S1", CHAVES_NOVAS), ("S2", CHAVES_NOVAS)):
        p = training_fingerprint_payload(_variante(cfg, braco), 0)
        mudou = {linha.split(":")[0] for linha in payload_differences(principal, p)}
        # com todas as imagens com geometria, as linhas e os pares não mudam: só as chaves novas e o nome da variante
        assert mudou == esperadas | {"variant"}, (braco, mudou)
    s1 = training_fingerprint_payload(_variante(cfg, "S1"), 0)
    s2 = training_fingerprint_payload(_variante(cfg, "S2"), 0)
    assert s1["crop_sha256"] != s2["crop_sha256"] and s1["subset_sha256"] == s2["subset_sha256"]
    assert s1["preprocess"]["input"] == "iris_crop" and s2["preprocess"]["input"] == "iris_mask"


# ----------------------------------------------------------------------------
# 4. Filtro de treino, pares restritos, caixas e máscaras
# ----------------------------------------------------------------------------

@pytest.fixture()
def com_falhas(fresh_smoke_cfg):
    cfg = fresh_smoke_cfg
    escrever_variantes(cfg.config_path)
    manifest = layout.load_manifest(cfg, "thousand")
    split = layout.load_split(cfg, 0)
    treino = manifest[manifest["subject_id"].isin(set(split["train_subjects"]))]
    val = manifest[manifest["subject_id"].isin(set(split["val_subjects"]))]
    pos = {i: k for k, i in enumerate(manifest["image_id"])}
    sem = sorted({pos[treino["image_id"].iloc[0]], pos[treino["image_id"].iloc[5]], pos[val["image_id"].iloc[1]]})
    fabricar_segcache(cfg, {"thousand": sem}, bases=("thousand",))
    preprocess.build_cache(cfg, "thousand")
    return cfg, [str(manifest["image_id"].iloc[r]) for r in sem]


def test_filtro_de_treino_e_pares_de_validacao_restritos(com_falhas):
    from irisauth.models.train import load_training_tables

    cfg, sem = com_falhas
    base_t = load_training_tables(cfg, 0)
    for braco in ("S1", "S2", "C"):
        t = load_training_tables(_variante(cfg, braco), 0)
        assert set(t.train_df["image_id"]) == set(base_t.train_df["image_id"]) - set(sem)
        assert set(t.val_df["image_id"]) == set(base_t.val_df["image_id"]) - set(sem)
        assert t.class_ids == base_t.class_ids                 # nenhuma classe some
        ids = np.asarray(t.pairset.image_ids).astype(str)
        assert not set(sem) & set(ids)
        assert t.pairset.n_pairs < base_t.pairset.n_pairs and t.subset["n_with_geometry"] == len(base_t.manifest) - 3


def test_classe_sem_imagem_com_geometria_impede_o_treino(fresh_smoke_cfg):
    from irisauth.models.train import load_training_tables

    cfg = fresh_smoke_cfg
    escrever_variantes(cfg.config_path)
    manifest = layout.load_manifest(cfg, "thousand")
    split = layout.load_split(cfg, 0)
    treino = manifest[manifest["subject_id"].isin(set(split["train_subjects"]))]
    classe = treino["class_id"].iloc[0]
    sem = [int(r) for r in np.flatnonzero(manifest["class_id"].to_numpy() == classe)]
    fabricar_segcache(cfg, {"thousand": sem}, bases=("thousand",))
    with pytest.raises(ValueError, match="não começa neste fold"):
        load_training_tables(_variante(cfg, "S1"), 0)


def test_caixas_e_mascaras_do_treino_por_braco(com_falhas):
    from irisauth.models.train import load_training_data

    cfg, sem = com_falhas
    geo = segcache.load_geometry(cfg, "thousand")
    pos = {i: k for k, i in enumerate(geo.image_ids)}
    for braco in ("S1", "S2", "C"):
        vcfg = _variante(cfg, braco)
        dados = load_training_data(vcfg, 0, build_cache=False)
        from irisauth.models.train import load_training_tables

        t = load_training_tables(vcfg, 0)
        linhas = np.asarray([pos[i] for i in t.train_df["image_id"]])
        if braco == "C":
            assert dados.masks is None
            assert np.array_equal(dados.boxes, [content_box(int(w), int(h), 150, 150)
                                                for w, h in zip(t.train_df["width"], t.train_df["height"])])
            ref, _ = preprocess.load_cache(cfg, "thousand", build=False)
            assert np.array_equal(dados.x_train, np.asarray(ref)[linhas])
        else:
            assert np.array_equal(dados.boxes, geo.boxes[linhas])
            kind = segcache.INPUT_CROP if braco == "S1" else segcache.INPUT_MASK
            imgs, _ = segcache.load_segcache(cfg, "thousand", kind)
            assert np.array_equal(dados.x_train, np.asarray(imgs)[linhas])
            if braco == "S2":
                assert np.array_equal(dados.masks, geo.masks[linhas])
            else:
                assert dados.masks is None
        assert dados.provenance["x03"]["input"] == {"S1": "iris_crop", "S2": "iris_mask", "C": "full"}[braco]
        assert dados.pairset.n_pairs == t.pairset.n_pairs and len(dados.val_ids) == len(t.pairset.image_ids)


# ----------------------------------------------------------------------------
# 5 e 6. Embeddings, escores e recusas
# ----------------------------------------------------------------------------

class _FalsoEmbedder:
    def __init__(self, kind):
        self.height, self.width, self.pad_value, self.embedding_dim = 150, 150, 255, 8
        self.meta = {"preprocess": {"height": 150, "width": 150, "pad_value": 255, "input": kind}}

    def embed_preprocessed(self, imagens, batch_size=None, progress=None):
        x = np.asarray(imagens, dtype=np.float32).reshape(len(imagens), -1)[:, :8] + 1.0
        return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_embed_segmentado_grava_so_as_linhas_com_geometria(com_falhas, monkeypatch):
    from irisauth.models import embed, train
    from irisauth.models.scoring import cosine_pair_scores

    cfg, sem = com_falhas
    vcfg = _variante(cfg, "S1")
    pasta = layout.e1_dir(vcfg, 0)
    pasta.mkdir(parents=True)
    (pasta / "model.keras").write_bytes(b"modelo fabricado")
    (pasta / "model_meta.json").write_text(json.dumps({"fold": 0}), encoding="utf-8")
    monkeypatch.setattr(train, "assert_model_matches_partition", lambda c, k: {"fingerprint": "f"})
    monkeypatch.setattr(embed, "load_embedder", lambda *a, **k: _FalsoEmbedder("iris_crop"))
    monkeypatch.setattr(embed, "configure_tensorflow", lambda *a, **k: {"device": "cpu"})
    caminho = embed.embed_dataset(vcfg, 0, "thousand", force=True)
    ids, emb, meta = embed.load_embeddings(vcfg, 0, "thousand")
    geo = segcache.load_geometry(cfg, "thousand")
    assert [str(i) for i in ids] == [i for i, f in zip(geo.image_ids, geo.has_geometry) if f]
    assert meta["n_images"] == len(geo.image_ids) - 3 and meta["input"] == "iris_crop"
    assert meta["n_images_without_geometry"] == 3 and meta["geometry_sha256"] == geo.sha256
    # reaproveitado na segunda chamada (confere modelo, manifesto, contagem e geometria)
    antes = caminho.stat().st_mtime_ns
    embed.embed_dataset(vcfg, 0, "thousand")
    assert caminho.stat().st_mtime_ns == antes
    pares = layout.load_pairs(cfg, layout.thousand_pairset_name("test", 0))
    escores = cosine_pair_scores(emb, [str(i) for i in ids], pares)
    sem_img = np.isin(np.asarray(pares.image_ids).astype(str), sem)
    falta = sem_img[pares.idx_a] | sem_img[pares.idx_b]
    assert np.array_equal(np.isnan(escores), falta)
    # modelo de outra entrada: recusa
    monkeypatch.setattr(embed, "load_embedder", lambda *a, **k: _FalsoEmbedder("iris_mask"))
    with pytest.raises(ValueError, match="não foi treinado com a entrada"):
        embed.embed_dataset(vcfg, 0, "thousand", force=True)


def test_iris_embedder_recusa_imagem_bruta_em_modelo_segmentado():
    from irisauth.models.embedder import IrisEmbedder, _segmented_input

    assert _segmented_input({"preprocess": {"height": 150}}) is None
    assert _segmented_input({"preprocess": {"input": "full"}}) is None
    assert _segmented_input({"preprocess": {"input": "iris_mask"}}) == "iris_mask"
    emb = object.__new__(IrisEmbedder)          # sem TensorFlow: só os métodos que recusam
    emb.height = emb.width = 150
    emb.pad_value, emb.embedding_dim, emb.segmented_input = 255, 8, "iris_crop"
    imagem = np.zeros((48, 64), dtype=np.uint8)
    for chamada in (lambda: emb.preprocess(imagem), lambda: emb.embed_arrays([imagem]), lambda: emb.embed_arrays([]),
                    lambda: emb.embed_paths(["x.jpg"]), lambda: emb.embed_paths([])):
        with pytest.raises(RuntimeError, match="entrada segmentada"):
            chamada()
    emb.segmented_input = None
    assert emb.preprocess(imagem).shape == (150, 150)


def test_e1_run_recusa_latency_e_score_a_all_epochs_nas_variantes_segmentadas(fresh_smoke_cfg):
    from irisauth.experiments import e1_run

    cfg = fresh_smoke_cfg
    escrever_variantes(cfg.config_path)
    for braco in ("S1", "S2"):
        vcfg = _variante(cfg, braco)
        for etapa in ("latency", "score_a_all_epochs"):
            with pytest.raises(ValueError, match="entrada segmentada"):
                e1_run.run(vcfg, folds=[0], steps=["embed", etapa])
    assert "latency" in e1_run.VARIANT_STEPS and e1_run.SEGMENTED_REFUSED_STEPS == ("score_a_all_epochs", "latency")


# ----------------------------------------------------------------------------
# 7. Fumaça: um treino de 1 época do braço S2 em CPU e a avaliação dele
# ----------------------------------------------------------------------------

@pytest.mark.skipif(os.environ.get("IRISAUTH_X03_FUMACA_TREINO") != "1" or os.environ.get("IRISAUTH_DEVICE") != "cpu",
                    reason="treino de fumaça só com IRISAUTH_X03_FUMACA_TREINO=1 e IRISAUTH_DEVICE=cpu")
def test_fumaca_treino_de_uma_epoca_do_s2_em_cpu_e_avaliacao(com_falhas):
    from irisauth.data import prepare  # noqa: F401 - os dados já foram preparados pela fixture
    from irisauth.experiments import common, e1_run
    from irisauth.models import train
    from irisauth.models.embed import load_embeddings

    cfg, sem = com_falhas
    for base in ("interval", "lamp"):
        fabricar_segcache(cfg, {}, bases=(base,))
    vcfg = _variante(cfg, "S2")
    meta = train.train(vcfg, 0, epochs=1, device="cpu")
    assert meta["preprocess"]["input"] == "iris_mask" and meta["x03"]["train_subset"] == "with_geometry"
    assert meta["fingerprint_payload"]["preprocess"]["input"] == "iris_mask"
    assert meta["data"]["n_train_images"] == len(train.load_training_tables(vcfg, 0).train_df)
    payload = meta["fingerprint_payload"]
    assert set(payload) >= {"crop_sha256", "subset_sha256", "train_subset"} and payload["variant"] == "seg_mascara"
    train.assert_model_matches_partition(vcfg, 0)
    e1_run.run(vcfg, folds=[0], steps=["embed", "score_a", "metrics"], device="cpu")
    ids, emb, emeta = load_embeddings(vcfg, 0, "thousand")
    assert emeta["input"] == "iris_mask" and len(ids) == len(layout.load_manifest(cfg, "thousand")) - 3
    escores, smeta = common.load_scores(common.scores_file(vcfg, 0, "seg_mascara", "thousand_test_fold0"))
    pares = layout.load_pairs(cfg, "thousand_test_fold0")
    sem_img = np.isin(np.asarray(pares.image_ids).astype(str), sem)
    assert np.array_equal(np.isnan(escores), sem_img[pares.idx_a] | sem_img[pares.idx_b])
    assert smeta["model_sha256"] == layout.file_sha256(layout.e1_dir(vcfg, 0) / "model.keras")


# ----------------------------------------------------------------------------
# 8. X03, AJUSTE de 21/11/2026: base fora pelo X02 (seções 4.3 e 9.4, item 2), sem falhar o comando dos braços S
# ----------------------------------------------------------------------------

def test_e1_run_deixa_fora_so_a_base_que_o_x02_marca_fora(com_falhas, monkeypatch):
    from irisauth.experiments import common, e1_run
    from irisauth.models import embed, train
    from irisauth.models.variants import load_variant_config

    from extensao_x03_fabricados import gravar_resumo_do_x02

    cfg, _ = com_falhas
    fabricar_segcache(cfg, {}, bases=("interval",))                  # o Lamp fica sem cache segmentado
    vcfg = _variante(cfg, "S1")
    pasta = layout.e1_dir(vcfg, 0)
    pasta.mkdir(parents=True)
    (pasta / "model.keras").write_bytes(b"modelo fabricado")
    (pasta / "model_meta.json").write_text(json.dumps({"fold": 0}), encoding="utf-8")
    sha = layout.file_sha256(pasta / "model.keras")
    monkeypatch.setattr(e1_run, "_read_model_meta", lambda c, k: {"model_sha256": sha, "fingerprint": "f"})
    monkeypatch.setattr(train, "assert_model_matches_partition", lambda c, k: {"fingerprint": "f"})
    monkeypatch.setattr(embed, "load_embedder", lambda *a, **k: _FalsoEmbedder("iris_crop"))
    monkeypatch.setattr(embed, "configure_tensorflow", lambda *a, **k: {"device": "cpu"})
    chamadas = []

    def no_processo(command, cwd=None, env=None):                     # a etapa embed sem subprocesso
        args = [str(c) for c in command]
        chamadas.append(args[args.index("--dataset") + 1])
        embed.embed_dataset(load_variant_config(args[args.index("--config") + 1]), int(args[args.index("--fold") + 1]),
                            args[args.index("--dataset") + 1], force="--force" in args)

    monkeypatch.setattr(e1_run.common, "run_command", no_processo)
    lamp_emb = layout.embeddings_path(vcfg, 0, "lamp")
    lamp_escores = common.scores_file(vcfg, 0, "seg_recorte", "lamp_all")
    # 1. o X02 marca o Lamp como fora (LP2): o comando não falha, as outras bases seguem e o Lamp fica sem nada
    gravar_resumo_do_x02(cfg, fora=("lamp",))
    resumo = e1_run.run(vcfg, folds=[0], steps=["embed", "score_a", "metrics"])
    assert resumo["failed_folds"] == [] and chamadas == ["thousand", "interval"]
    estados = resumo["per_fold"]["0"]
    assert (estados["embed"], estados["score_a"], estados["metrics"]) == ("done", "done", "done")
    assert not lamp_emb.exists() and not lamp_escores.exists()
    for nome in ("thousand_test_fold0", "interval_all"):
        assert common.scores_file(vcfg, 0, "seg_recorte", nome).is_file()
    texto = (common.fold_results_dir(vcfg, 0) / "steps.json").read_text(encoding="utf-8")
    assert texto.count('"fora_da_avaliacao_x03": "limite"') == 3          # embed (lamp), score_a e metrics (lamp_all)
    # 2. sem o resumo do X02, a base que falta continua sendo erro
    for nome in ("resumo.json", "PROCEDENCIA.json"):
        (Path(cfg.paths.results) / "x02_geometria" / nome).unlink()
    resumo = e1_run.run(vcfg, folds=[0], steps=["embed"])
    assert resumo["failed_folds"] == [0] and "arquivo lateral" in resumo["per_fold"]["0"]["error"]
    # 3. Lamp cortado no X02 (9.4, item 2): o mesmo caminho, com o motivo "corte"
    gravar_resumo_do_x02(cfg, cortadas=("lamp",))
    assert segcache.base_fora_sem_cache(vcfg, "lamp") == {"motivo": "corte", "limites": []}
    assert e1_run.run(vcfg, folds=[0], steps=["embed", "score_a", "metrics"])["failed_folds"] == []
    # 4. o X02 não marca o Lamp (ou o X03 não pode começar): a falta do cache volta a ser erro
    for kwargs in ({}, {"fora": ("lamp",), "pode_comecar": False}):
        gravar_resumo_do_x02(cfg, **kwargs)
        assert segcache.base_fora_sem_cache(vcfg, "lamp") is None
        assert e1_run.run(vcfg, folds=[0], steps=["embed"])["failed_folds"] == [0]
    # 5. o Thousand nunca fica fora, e sem entrada segmentada (braço C e perfil) nada muda
    gravar_resumo_do_x02(cfg, fora=("lamp",))
    assert segcache.base_fora_sem_cache(vcfg, "thousand") is None
    assert e1_run._x03_bases_fora(_variante(cfg, "C")) == {} and e1_run._x03_bases_fora(cfg) == {}
    assert set(e1_run._x03_bases_fora(vcfg)) == {"lamp"} and set(e1_run._x03_bases_fora(_variante(cfg, "S2"))) == {"lamp"}
    assert not lamp_emb.exists()
