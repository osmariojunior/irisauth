"""Testes do bloco C16 (``irisauth.experiments.complementar.e1_oclusao``).

Cada teste confere uma definição da especificação
(``docs/registros/plano_analises_complementares_20261119/C16_e1_oclusao.md``) num caso cujo resultado se sabe de
antemão, ou um controle de regressão (inclusive que uma divergência para a execução), ou que nada é gravado fora da
pasta do bloco. Tudo com dados FABRICADOS em pastas temporárias: olhos sintéticos (discos de pupila, íris e esclera
com reflexo), escores e embeddings sorteados e um modelo Keras pequeno para o AdaBN. Nenhum dado real é lido.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.config import Config
from irisauth.data import layout
from irisauth.experiments.complementar import comum
from irisauth.experiments.complementar import e1_oclusao as mod
from irisauth.metrics import biometric as bio
from irisauth.metrics import bootstrap as bs
from irisauth.models.scoring import cosine_pair_scores

REPO = Path(__file__).resolve().parents[1]
CAIXA_T = (0, 19, 150, 131)
CAIXA_I = (0, 9, 150, 140)


def _secao() -> dict:
    """A seção ``e1_oclusao`` real de ``configs/complementar.yaml`` (parâmetros, não dados)."""
    dados = yaml.safe_load((REPO / "configs" / "complementar.yaml").read_text(encoding="utf-8"))
    return copy.deepcopy(dados["e1_oclusao"])


# ----------------------------------------------------------------------------
# Dados fabricados
# ----------------------------------------------------------------------------

def _olho(cx=75.0, cy=75.0, rp=13.5, R=30.0, reflexo=True, seed=0, caixa=CAIXA_T, iris=100.0, esclera=200.0):
    """Olho sintético: pupila escura (com reflexo especular 5×5), íris e esclera, no quadro 150×150 com faixas 255."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:150, 0:150]
    r = np.hypot(xx - cx, yy - cy)
    v = np.where(r <= rp, 20.0, np.where(r <= R, iris, esclera)) + rng.normal(0.0, 1.0, (150, 150))
    if reflexo:
        v[(np.abs(xx - (cx - 3)) <= 2) & (np.abs(yy - (cy - 3)) <= 2)] = 250.0
    img = np.full((150, 150), 255, dtype=np.uint8)
    x0, y0, x1, y1 = caixa
    img[y0:y1, x0:x1] = mod.quantizar(v)[y0:y1, x0:x1]
    return img


def _pares(image_ids):
    """Pares i < j: genuíno se mesma classe (indivíduo e olho), impostor se indivíduos diferentes."""
    suj, olho, _ = comum.sujeito_e_olho(image_ids)
    subjects = np.unique(suj)
    pos = {s: k for k, s in enumerate(subjects)}
    a, b, lab = [], [], []
    n = len(image_ids)
    for i in range(n):
        for j in range(i + 1, n):
            if suj[i] == suj[j]:
                if olho[i] == olho[j]:
                    a.append(i), b.append(j), lab.append(1)
            else:
                a.append(i), b.append(j), lab.append(0)
    a, b = np.asarray(a), np.asarray(b)
    sa = np.asarray([pos[s] for s in suj[a]])
    sb = np.asarray([pos[s] for s in suj[b]])
    return layout.PairSet("teste", np.asarray(image_ids), a, b, np.asarray(lab, dtype=np.int8), subjects, sa, sb, {})


def _ids(n_suj, olhos=("L", "R"), por_olho=2, base="thousand"):
    return [f"{base}/{s:03d}/{o}/S5{s:03d}{o}{k:02d}" for s in range(n_suj) for o in olhos for k in range(por_olho)]


def _cfg(tmp_path: Path) -> Config:
    raiz = tmp_path / "projeto"
    (raiz / "configs").mkdir(parents=True, exist_ok=True)
    (raiz / "configs" / "complementar.yaml").write_text(yaml.safe_dump({"e1_oclusao": _secao()}), encoding="utf-8")
    (raiz / "configs" / "full.yaml").write_text("profile: full\n", encoding="utf-8")
    return Config({
        "profile": "full", "project_root": raiz, "config_path": raiz / "configs" / "full.yaml",
        "paths": {"results": raiz / "results" / "full", "artifacts": raiz / "artifacts" / "full",
                  "manifests": raiz / "data" / "manifests", "pairs": raiz / "data" / "pairs",
                  "splits": raiz / "data" / "splits", "raw": raiz / "data" / "raw"},
        "protocol": {"cv": {"n_folds": 5}, "folds": [0, 1, 2, 3, 4]},
    })


def _arvore(raiz: Path) -> set[str]:
    return {str(p.relative_to(raiz)) for p in raiz.rglob("*") if p.is_file()}


# ============================================================================
# Definições 5 a 8: imagem, caixa de conteúdo, cinza médio e filtros
# ============================================================================

def test_definicoes_5_a_8_quantizacao_caixa_cinza_e_nucleo():
    assert mod.quantizar([0.5, 1.5, 2.5, -3.0, 300.0, 254.5]).tolist() == [0, 2, 2, 0, 255, 254]
    assert mod.caixa_conteudo(640, 480) == CAIXA_T and mod.caixa_conteudo(320, 280) == CAIXA_I
    assert [mod.ksize_gaussiano(s) for s in (0.5, 1, 2, 3, 4)] == [5, 9, 17, 25, 33]
    img = np.full((150, 150), 255, dtype=np.uint8)
    img[19:131] = 10
    img[19:20, :2] = 11          # média 10 + 2/16800: arredonda para 10
    assert mod.cinza_medio(img, CAIXA_T) == 10
    borrada = mod.imagem_borrada(img, CAIXA_T)
    assert np.all(borrada[:19] == 255) and np.all(borrada[131:] == 255)   # as faixas continuam 255
    assert borrada.dtype == np.uint8
    f = mod.desfoque_gaussiano(np.zeros((112, 150), np.uint8), 4.0)
    assert f.dtype == np.float32 and f.shape == (112, 150)


# ============================================================================
# Definições 9 e 10: amostra50 e lado do olho
# ============================================================================

def test_definicao_9_amostra50_sorteio_renumeracao_e_pares():
    ps = _pares(_ids(200, olhos=("L", "R"), por_olho=2))
    a = mod.amostra50(ps, 3)
    esperado = np.sort(comum.gerador(16, 0, 3).choice(200, 50, replace=False))
    assert list(a.subjects) == list(ps.subjects[esperado])
    assert len(a.image_ids) == 200 and list(a.image_ids) == sorted(a.image_ids)
    assert a.n_genuinos == 100 and a.n_impostores == math.comb(200, 2) - 50 * math.comb(4, 2)
    # renumeração: o indivíduo j é o j-ésimo da lista crescente; pares coerentes com as imagens
    suj = a.sujeito_da_imagem()
    assert np.array_equal(suj[a.idx_a], a.subj_a) and np.array_equal(suj[a.idx_b], a.subj_b)
    assert set(np.unique(a.subj_a)) <= set(range(50))
    # os pares são os do bloco (posições de origem) e os idx continuam crescentes
    assert np.all(ps.idx_a[a.pares_origem] < ps.idx_b[a.pares_origem]) and np.all(a.idx_a < a.idx_b)
    assert np.array_equal(ps.image_ids[ps.idx_a[a.pares_origem]], a.image_ids[a.idx_a])
    # definição 10: impostor do mesmo lado
    ml = a.mesmo_lado()
    lado = a.lados()
    assert np.array_equal(ml, lado[a.idx_a] == lado[a.idx_b]) and np.all(ml[a.label == 1])
    imp = a.label == 0
    assert ml[imp].sum() * 2 < imp.sum() + 1000 and ml[imp].sum() * 2 > imp.sum() - 1000   # cerca de metade
    # posições na origem (linhas da amostra50 da CNN na robustez)
    pos = mod.posicoes_dos_pares(np.arange(ps.label.size), a.pares_origem)
    assert np.array_equal(pos, a.pares_origem)
    with pytest.raises(comum.ErroComplementar):
        mod.posicoes_dos_pares(np.array([0, 2, 4]), np.array([1]))


# ============================================================================
# Dependências 3 e 4, definições 1 a 3 e 21
# ============================================================================

def _conjunto_sintetico(S=8, seed=1):
    ps = _pares(_ids(S, olhos=("L", "R"), por_olho=3))
    rng = np.random.default_rng(seed)
    score = np.where(ps.label == 1, rng.normal(0.7, 0.15, ps.label.size), rng.normal(0.05, 0.2, ps.label.size))
    score = np.clip(score, -1, 1).astype(np.float32)
    lado = comum.sujeito_e_olho(ps.image_ids)[1]
    return ps, score, lado[ps.idx_a] == lado[ps.idx_b]


def test_dependencia_4_taxas_e_medias_ponderadas_contra_biometric_com_pesos():
    ps, score, ml = _conjunto_sintetico()
    S = len(ps.subjects)
    lim = {"eer": 0.4, "fmr_0.01": 0.55, "fmr_0.001": float(score[ps.label == 0].max())}  # o último: empate aceito
    M = bs.draw_multiplicities(S, 40, 7)
    est = mod.SomasPorIndividuo(score, ps.label, ps.subj_a, ps.subj_b, S, ml, lim).estimativas(
        M, (mod.COS_G, mod.COS_I, mod.COS_IM, mod.COS_IO))
    gen, imp = ps.label == 1, ps.label == 0
    for b in (0, 5, 39):
        wg = M[b, ps.subj_a[gen]].astype(float)
        wi = (M[b, ps.subj_a[imp]] * M[b, ps.subj_b[imp]]).astype(float)
        for k, t in lim.items():
            assert est[f"fmr@limiar={k}"][1][b] == pytest.approx(bio.fmr_at_threshold(score[imp], t, weights=wi), abs=1e-12)
            assert est[f"fnmr@limiar={k}"][1][b] == pytest.approx(bio.fnmr_at_threshold(score[gen], t, weights=wg), abs=1e-12)
        assert est[mod.COS_G][1][b] == pytest.approx(np.average(score[gen].astype(float), weights=wg), abs=1e-12)
        assert est[mod.COS_I][1][b] == pytest.approx(np.average(score[imp].astype(float), weights=wi), abs=1e-12)
        mi = ml[imp]
        assert est[mod.COS_IM][1][b] == pytest.approx(np.average(score[imp][mi].astype(float), weights=wi[mi]), abs=1e-12)
        assert est[mod.COS_IO][1][b] == pytest.approx(np.average(score[imp][~mi].astype(float), weights=wi[~mi]), abs=1e-12)
    # estimativa pontual (M = 1) e empate no limiar (aceito)
    assert est["fmr@limiar=fmr_0.001"][0] == pytest.approx(1 / imp.sum())
    assert est["fnmr@limiar=eer"][0] == pytest.approx(np.mean(score[gen].astype(float) < 0.4))
    # réplica com denominador zero vira NaN (só um indivíduo sorteado: nenhum impostor)
    M0 = np.zeros((1, S), dtype=np.int32)
    M0[0, 2] = S
    e0 = mod.SomasPorIndividuo(score, ps.label, ps.subj_a, ps.subj_b, S, ml, lim).estimativas(M0, (mod.COS_G,))
    assert math.isnan(e0["fmr@limiar=eer"][1][0]) and math.isfinite(e0["fnmr@limiar=eer"][1][0])


def test_definicoes_1_e_21_metricas_do_conjunto_e_eer_mesmo_lado():
    ps, score, ml = _conjunto_sintetico(seed=3)
    S = len(ps.subjects)
    M = bs.draw_multiplicities(S, 30, 11)
    lim = {"eer": 0.4, "fmr_0.01": 0.5, "fmr_0.001": 0.6}
    v = mod.metricas_conjunto(score, ps.label, ps.subj_a, ps.subj_b, S, ml, lim, M, eer_mesmo_lado=True,
                              medias=(mod.COS_G, mod.COS_IM))
    g, i = bio.split_scores(score, ps.label)
    assert v[mod.EER][0] == pytest.approx(bio.eer(g, i))
    assert v[mod.F1][0] == pytest.approx(bio.fnmr_at_fmr(g, i, 0.01))
    i_ml = score[(ps.label == 0) & ml]
    assert v[mod.EER_MESMO][0] == pytest.approx(bio.eer(g, i_ml))
    b = 4
    wg = M[b, ps.subj_a[ps.label == 1]]
    wi = M[b, ps.subj_a[(ps.label == 0) & ml]] * M[b, ps.subj_b[(ps.label == 0) & ml]]
    assert v[mod.EER_MESMO][1][b] == pytest.approx(bio.eer(g, i_ml, genuine_weights=wg, impostor_weights=wi), abs=1e-12)
    with pytest.raises(comum.ErroComplementar, match="definição 3"):
        mod.metricas_conjunto(np.where(np.arange(score.size) == 0, np.nan, score), ps.label, ps.subj_a, ps.subj_b, S,
                              ml, lim, M)


def test_dependencia_3_escore_cruzado_e_controle_8():
    ps, _, _ = _conjunto_sintetico()
    rng = np.random.default_rng(5)
    E0 = rng.normal(size=(len(ps.image_ids), 16)).astype(np.float32)
    E0 /= np.linalg.norm(E0, axis=1, keepdims=True)
    ref = cosine_pair_scores(E0, ps.image_ids, ps)
    cruz = mod.escore_cruzado(E0, E0, ps.idx_a, ps.idx_b, bloco=7)
    assert np.array_equal(ref.view(np.uint32), cruz.view(np.uint32))     # controle 8: sem tolerância
    Ec = E0[::-1].copy()
    c2 = mod.escore_cruzado(E0, Ec, ps.idx_a, ps.idx_b)
    assert np.allclose(c2, np.sum(E0[ps.idx_a] * Ec[ps.idx_b], axis=1), atol=1e-6)   # só idx_b alterado (definição 25)
    assert c2.dtype == np.float32


def test_definicao_3_embedding_fora_da_norma_para_a_execucao():
    E = np.eye(3, dtype=np.float32)
    mod.conferir_embeddings(E)
    with pytest.raises(comum.ErroComplementar, match="definição 3"):
        mod.conferir_embeddings(E * 1.01)
    with pytest.raises(comum.ErroComplementar, match="definição 3"):
        mod.conferir_embeddings(np.array([[np.nan, 0, 0]], dtype=np.float32))


def test_definicao_21_deslocamento_por_individuo():
    E0 = np.eye(4, dtype=np.float32)
    Ec = E0.copy()
    Ec[1] = [0, 0, 1, 0]          # imagem 1: 1 − ⟨e_c, e_0⟩ = 1
    suj = np.array([0, 0, 1, 1])
    M = np.array([[1, 1], [2, 0], [0, 2]])
    pt, rep, d = mod.deslocamento(Ec, E0, suj, 2, M)
    assert pt == pytest.approx(0.25) and d.tolist() == [0.0, 1.0, 0.0, 0.0]
    assert rep.tolist() == pytest.approx([0.25, 0.5, 0.0])
    assert mod.norma_embedding_medio(np.array([[1.0, 0], [0, 1.0]])) == pytest.approx(math.sqrt(0.5))


# ============================================================================
# Definições 13 a 17: localizador, discos de controle e validação
# ============================================================================

def test_definicoes_13_e_14_localizador_em_olho_sintetico_com_reflexo():
    p = _secao()["localizador"]
    img = _olho(cx=74.0, cy=76.0, rp=13.5, R=30.0)
    loc = mod.localizar(img, CAIXA_T, p)
    assert loc["status"] in ("ok", "controle_area_reduzida")
    assert loc["cx"] == pytest.approx(74.0, abs=1.0) and loc["cy"] == pytest.approx(76.0, abs=1.0)
    assert loc["r_pupila"] == pytest.approx(13.5, abs=1.5) and loc["r_iris"] == pytest.approx(30.0, abs=1.0)
    # (d): sem o preenchimento de buracos, o reflexo abre um furo e reduz a área (r_p viesado para baixo)
    C = mod.conteudo(img, CAIXA_T)
    com = mod.localizar_pupila(C, (0, 19), p["pupila"])
    sem = mod.localizar_pupila(C, (0, 19), {**p["pupila"], "preencher_buracos": False})
    assert com["ok"] and (not sem["ok"] or sem["area"] < com["area"])
    # imagem sem componente escuro isolado: falha de pupila; pupila sem borda íris–esclera: falha de íris
    plano = np.full((150, 150), 255, np.uint8)
    plano[19:131] = 120
    assert mod.localizar(plano, CAIXA_T, p)["status"] == "falha_pupila"
    sem_iris = _olho(cx=75, cy=75, rp=13.5, R=13.5, iris=150.0, esclera=150.0, reflexo=False)
    assert mod.localizar(sem_iris, CAIXA_T, p)["status"] == "falha_iris"
    assert mod.angulos_iris(p["iris"]).size == 90


def test_definicao_15_discos_de_controle_e_marcas():
    p = _secao()["localizador"]["controle_disco"]
    u = mod.centros_controle(75.0, 70.0, 20.0)
    assert u == {"esq": (33.0, 70.0), "dir": (117.0, 70.0)}
    ok = mod.discos_controle(75.0, 70.0, 20.0, CAIXA_T, p)
    assert ok["marca"] == "ok" and ok["razao_esq"] == pytest.approx(1.0) and ok["razao_dir"] == pytest.approx(1.0)
    # disco da íris e controles disjuntos (2 px de separação)
    assert not np.any(mod.disco(75, 70, 20) & mod.disco(*u["esq"], 20))
    red = mod.discos_controle(75.0, 75.0, 30.0, CAIXA_T, p)
    assert red["marca"] == "controle_area_reduzida" and 0.5 <= min(red["razao_esq"], red["razao_dir"]) < 0.9
    assert mod.discos_controle(40.0, 75.0, 30.0, CAIXA_T, p)["marca"] == "sem_controle"
    # definição 16: população "regiões"
    assert mod.na_populacao_regioes("ok") and mod.na_populacao_regioes("controle_area_reduzida")
    assert not mod.na_populacao_regioes("sem_controle") and mod.localizada("sem_controle")
    c = mod.contagens_localizador(["ok", "falha_pupila", "sem_controle", "controle_area_reduzida", "falha_iris"])
    assert c == {"n_imagens": 5, "falha_pupila": 1, "falha_iris": 1, "sem_controle": 1, "controle_area_reduzida": 1,
                 "n_regioes": 2}


def test_definicao_17_validacao_automatica_nula_e_sorteio_da_auditoria():
    ids = [f"thousand/{k:03d}/L/S5{k:03d}L00" for k in range(40)]
    rng = np.random.default_rng(2)
    rb = rng.uniform(0.3, 0.45, 40)
    rc = rb + np.where(np.arange(40) < 30, 0.01, 0.2)       # 30 concordam (|Δ| ≤ 0,05)
    ordem = rng.permutation(40)                               # a função reordena por image_id
    v = mod.validar_localizador(np.asarray(ids)[ordem], rc[ordem], rb[ordem], 0.05)["total"]
    assert v["n_com_openiris"] == 40 and v["n_concordantes"] == 30 and v["fracao_concordante"] == 0.75
    perm = comum.gerador(16, 6).permutation(40)
    assert v["fracao_concordante_nula"] == np.mean(np.abs(rc - rb[perm]) <= 0.05)
    assert v["mediana_dif_razao"] == pytest.approx(np.median(rc - rb))
    sorteio = mod.sorteio_auditoria(list(reversed(ids)), 5)
    esperado = np.sort(np.asarray(sorted(ids))[np.sort(comum.gerador(16, 1).choice(40, 5, replace=False))])
    assert list(sorteio) == list(esperado)


def test_definicao_17b_folhas_de_auditoria_em_imagens_sinteticas(tmp_path):
    imgs = [_olho(seed=k) for k in range(3)]
    regs = [{"image_id": f"x{k}", **mod.localizar(im, CAIXA_T, _secao()["localizador"])} for k, im in enumerate(imgs)]
    folhas = mod.folhas_auditoria(imgs, regs, tmp_path / "aud", por_folha=2)
    assert [f.name for f in folhas] == ["folha_01.png", "folha_02.png"]
    planilha = comum.linhas_csv(tmp_path / "aud" / "planilha_auditoria.csv")
    assert [l["image_id"] for l in planilha] == ["x0", "x1", "x2"] and all(l["pupila_correta"] == "" for l in planilha)


# ============================================================================
# Definições 18 a 20: condições e máscaras de oclusão
# ============================================================================

def test_definicao_19_condicoes_mascaras_areas_e_sobreposicoes():
    p = _secao()
    conds = mod.condicoes_oclusao(p)
    nomes = [c.nome for c in conds]
    assert len(conds) == 91 and sum(mod.RESNET in c.modelos for c in conds) == 25
    assert {"O00", "G_c_11", "G_d_55", "Q60_cob_c", "Q105_man_d", "QSe82_man_c", "QSd105_cob_c", "R_man_d",
            "R08_cob_c", "R125_man_c", "RSe_cob_d", "RSd_man_c"} <= set(nomes)
    por = {c.nome: c for c in conds}
    cont = mod.mascara_conteudo(CAIXA_T)
    assert mod.mascara_condicao(por["G_c_11"], CAIXA_T).sum() == 330
    assert mod.mascara_condicao(por["G_c_33"], CAIXA_T).sum() == 900
    assert mod.mascara_condicao(por["G_c_51"], CAIXA_T).sum() == 330
    for s in (60, 82, 105):
        q = mod.mascara_condicao(por[f"Q{s}_cob_c"], CAIXA_T)
        assert q.sum() == s * s                                 # inteiramente dentro do conteúdo
        so = mod.mascara_condicao(por[f"Q{s}_man_c"], CAIXA_T)
        assert np.array_equal(so, cont & ~q)                    # "só o centro": o resto do conteúdo
    assert mod.sobreposicao_quadrado(60, 0) == 0.25 and mod.sobreposicao_quadrado(60, 90) == 0.25
    assert mod.sobreposicao_quadrado(82, 0) == pytest.approx(0.585, abs=1e-3)
    assert mod.sobreposicao_quadrado(105, 0) == pytest.approx(0.790, abs=1e-3)
    assert mod.sobreposicao_quadrado(105, 45) == pytest.approx(0.781, abs=1e-3)
    loc = {"cx": 75.0, "cy": 70.0, "r_iris": 20.0}
    d = mod.mascara_condicao(por["R_cob_c"], CAIXA_T, loc)
    assert np.array_equal(d, mod.disco(75, 70, 20, CAIXA_T))
    assert mod.mascara_condicao(por["R125_cob_c"], CAIXA_T, loc).sum() > d.sum() > \
        mod.mascara_condicao(por["R08_cob_c"], CAIXA_T, loc).sum()
    rse = mod.mascara_condicao(por["RSe_man_c"], CAIXA_T, loc)
    assert np.array_equal(rse, cont & ~mod.disco(33, 70, 20))   # "só o disco" de controle visível
    for c in conds:                                              # nenhuma máscara toca as faixas
        m = mod.mascara_condicao(c, CAIXA_T, loc)
        assert not np.any(m & ~cont)


def test_definicoes_18_e_20_preenchimentos_cinza_e_desfoque():
    p = _secao()
    por = {c.nome: c for c in mod.condicoes_oclusao(p)}
    imgs = np.stack([_olho(seed=1), _olho(seed=2, cx=70)])
    cinzas = np.array([mod.cinza_medio(i, CAIXA_T) for i in imgs])
    borradas = np.stack([mod.imagem_borrada(i, CAIXA_T, 4.0) for i in imgs])
    locs = [{"cx": 75.0, "cy": 75.0, "r_iris": 30.0}, {"cx": 70.0, "cy": 75.0, "r_iris": 28.0}]
    out, areas = mod.imagens_condicao(por["Q60_cob_c"], imgs, CAIXA_T, cinzas, borradas)
    M = mod.mascara_condicao(por["Q60_cob_c"], CAIXA_T)
    assert np.all(out[0][M] == cinzas[0]) and np.all(out[1][M] == cinzas[1]) and areas.tolist() == [3600, 3600]
    assert np.array_equal(out[0][~M], imgs[0][~M])
    out, areas = mod.imagens_condicao(por["R_cob_d"], imgs, CAIXA_T, cinzas, borradas, locs)
    M1 = mod.mascara_condicao(por["R_cob_d"], CAIXA_T, locs[1])
    assert np.array_equal(out[1][M1], borradas[1][M1]) and areas[1] == M1.sum()   # cada imagem com a sua máscara
    assert np.all(out[:, :19] == 255) and np.all(out[:, 131:] == 255)


# ============================================================================
# Definições 25 a 27: robustez
# ============================================================================

def test_definicao_26_grade_da_robustez_e_faixas_do_aumento():
    conds = mod.condicoes_robustez(_secao())
    assert len(conds) == 44
    dentro = {c.nome for c in conds if c.dentro_do_aumento}
    assert dentro == {"rotacao_-10", "rotacao_-5", "rotacao_5", "rotacao_10", "translacao_x_-7", "translacao_x_7",
                      "translacao_y_-7", "translacao_y_7", "escala_0.9", "escala_1.1", "desfoque_0.5", "desfoque_1",
                      "ruido_0.01", "ruido_0.02", "brilho_-0.1", "brilho_0.1", "contraste_0.8", "contraste_1.2"}
    assert not any(c.dentro_do_aumento for c in conds if c.familia in ("jpeg", "faixa_superior"))


def test_definicao_27_perturbacoes_no_conteudo():
    p = _secao()
    por = {c.nome: c for c in mod.condicoes_robustez(p)}
    img = _olho(seed=4)
    for c in por.values():                                       # as faixas de preenchimento continuam 255
        out = mod.perturbar(img, CAIXA_T, c, linha_cache=12)
        assert out.dtype == np.uint8 and np.all(out[:19] == 255) and np.all(out[131:] == 255)
    C = img[19:131].astype(int)
    t = mod.conteudo(mod.perturbar(img, CAIXA_T, por["translacao_x_7"]), CAIXA_T).astype(int)
    assert np.array_equal(t[:, 7:], C[:, :-7])                   # deslocamento inteiro para a direita
    t = mod.conteudo(mod.perturbar(img, CAIXA_T, por["translacao_y_-7"]), CAIXA_T).astype(int)
    assert np.array_equal(t[:-7], C[7:])                         # negativo = para cima
    b = mod.conteudo(mod.perturbar(img, CAIXA_T, por["brilho_0.1"]), CAIXA_T).astype(int)
    assert np.array_equal(b, np.clip(np.rint(C + 25.5), 0, 255))
    k = mod.conteudo(mod.perturbar(img, CAIXA_T, por["contraste_1.2"]), CAIXA_T).astype(float)
    mu = C.mean()
    assert np.allclose(k, np.clip(np.rint((C - mu) * 1.2 + mu), 0, 255), atol=1)
    n1 = mod.conteudo(mod.perturbar(img, CAIXA_T, por["ruido_0.01"], 12), CAIXA_T).astype(float) - C
    z = mod.campo_ruido(12)
    assert np.allclose(n1, np.clip(np.rint(C + 2.55 * z), 0, 255) - C)   # o mesmo campo z em todos os níveis
    assert np.array_equal(z, comum.gerador(16, 5, 12).standard_normal((112, 150), dtype=np.float32))
    f = mod.conteudo(mod.perturbar(img, CAIXA_T, por["faixa_superior_0.3"]), CAIXA_T)
    assert np.all(f[:34] == mod.cinza_medio(img, CAIXA_T)) and np.array_equal(f[34:], img[19 + 34:131])
    r0 = mod.perturbar(img, CAIXA_T, mod.CondicaoRobustez("r", "rotacao", 0.0, True))
    assert np.array_equal(r0, img)                               # rotação nula com escala 1 é a identidade
    j = mod.perturbar(img, CAIXA_T, por["jpeg_30"])
    assert not np.array_equal(j, img)


# ============================================================================
# Definições 29 a 31: geometria casada e AdaBN
# ============================================================================

def test_definicao_29_reducao_moldura_e_fotometria():
    assert [mod.tamanho_reduzido(f) for f in (0.4, 0.5, 0.6)] == [(60, 52), (75, 66), (90, 79)]
    img = _olho(caixa=CAIXA_I, cx=75, cy=74, rp=20, R=45)
    red, caixa_r = mod.reduzir(img, CAIXA_I, 0.5)
    assert caixa_r == (37, 42, 112, 108)
    m = mod.mascara_conteudo(caixa_r)
    assert np.all(red[~m] == 255) and red.dtype == np.uint8
    g4 = mod.moldura_cinza(red, caixa_r, (19, 130))
    g = mod.cinza_medio(red, caixa_r)
    fora = np.zeros((150, 150), bool)
    fora[19:131] = True
    fora &= ~m
    assert np.all(g4[fora] == g) and np.all(g4[:19] == 255) and np.all(g4[131:] == 255)
    assert np.array_equal(g4[m], red[m])
    pilha = np.stack([img, _olho(caixa=CAIXA_I, seed=9)])
    mu, sd, n = mod.media_desvio(pilha, (9, 139), lote=1)
    x = pilha[:, 9:140].astype(float)
    assert mu == pytest.approx(x.mean()) and sd == pytest.approx(x.std()) and n == x.size
    xi = img[9:140].astype(float)
    f = mod.fotometria(img, CAIXA_I, float(xi.mean()), float(xi.std()), 90.0, 20.0)
    assert np.array_equal(f[9:140], np.clip(np.rint((xi - xi.mean()) * (20.0 / xi.std()) + 90.0), 0, 255))
    y = f[9:140].astype(float)
    assert y.mean() == pytest.approx(90.0, abs=0.5) and y.std() == pytest.approx(20.0, abs=0.5)   # sem corte
    assert np.all(f[:9] == 255) and np.all(f[140:] == 255)
    assert mod.fracao_recuperada(0.16, 0.08, 0.02) == pytest.approx(8 / 14)
    assert mod.razao_das_medias([0.1, 0.3], [0.4, 0.4]) == pytest.approx(0.5)


def test_definicao_30_combinacao_de_chan_igual_a_estatistica_direta():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, size=(130, 5, 4, 3)).astype(np.float32)
    acc = None
    for i in range(0, 130, 64):
        acc = mod.combinar_chan(acc, *mod.estatisticas_lote(x[i:i + 64], sub=17))
    n, media, M2 = acc
    plano = x.reshape(-1, 3).astype(np.float64)
    assert n == plano.shape[0]
    assert np.allclose(media, plano.mean(axis=0), atol=1e-12) and np.allclose(M2 / n, plano.var(axis=0), atol=1e-10)


@pytest.fixture(scope="module")
def tf_cpu():
    """TensorFlow só em CPU nos testes deste arquivo (antes de qualquer operação)."""
    tf = pytest.importorskip("tensorflow")
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass
    return tf


def test_definicao_30_adabn_em_modelo_pequeno(tf_cpu):
    import keras
    from keras import layers

    from irisauth.data.preprocess import to_model_input

    keras.utils.set_random_seed(0)
    x_in = keras.Input((12, 12, 1))
    h = layers.Conv2D(3, 3, padding="same", name="Conv1")(x_in)
    h = layers.BatchNormalization(name="BN1")(h)
    h = layers.Flatten()(h)
    h = layers.Dense(4, name="Dense1")(h)
    h = layers.BatchNormalization(scale=False, name="EmbeddingBN")(h)
    modelo = keras.Model(x_in, layers.UnitNormalization(name="L2Norm")(h))
    assert mod.camadas_bn(modelo) == ["BN1", "EmbeddingBN"]
    antes = [w.copy() for w in modelo.get_weights()]
    imgs = np.random.default_rng(1).integers(0, 256, size=(70, 12, 12), dtype=np.uint8)
    vistos = []
    clone, est = mod.adabn(modelo, imgs, ["BN1", "EmbeddingBN"], lote=64, verificar_clone=lambda c: vistos.append(c))
    assert vistos and all(np.array_equal(a, b) for a, b in zip(antes, modelo.get_weights()))   # original intacto
    x = to_model_input(imgs)
    conv = np.asarray(keras.Model(modelo.input, modelo.get_layer("Conv1").output)(x)).reshape(-1, 3).astype(np.float64)
    bn1 = clone.get_layer("BN1")
    assert np.allclose(np.asarray(bn1.moving_mean), conv.mean(axis=0), atol=1e-5)
    assert np.allclose(np.asarray(bn1.moving_variance), conv.var(axis=0), rtol=1e-4)     # populacional (÷ N)
    assert np.array_equal(np.asarray(bn1.gamma), np.asarray(modelo.get_layer("BN1").gamma))   # ganho não muda
    dense = np.asarray(keras.Model(clone.input, clone.get_layer("Dense1").output)(x)).astype(np.float64)
    ebn = clone.get_layer("EmbeddingBN")                 # calculada depois de BN1 atualizada
    assert np.allclose(np.asarray(ebn.moving_mean), dense.mean(axis=0), atol=1e-5)
    assert est["BN1"]["n_valores_por_canal"] == 70 * 144 and est["EmbeddingBN"]["n_valores_por_canal"] == 70


# ============================================================================
# Definições 22 a 24 e 33: contrastes, categorias, agregação e mapas
# ============================================================================

def test_definicao_22_contrastes_e_categorias():
    R = 200
    rng = np.random.default_rng(3)
    nomes = ["R_cob_c", "R_cob_d", "R_man_c", "R_man_d", "R08_cob_c", "R08_man_c", "R125_cob_c", "R125_man_c"] + \
        [f"RS{l}_{t}" for l in "ed" for t in ("cob_c", "cob_d", "man_c", "man_d")]
    v = {n: mod.Valor(0.02, rng.normal(0.02, 0.001, R)) for n in nomes}
    v["R_cob_c"] = mod.Valor(0.05, v["RSe_cob_c"].reps * 0 + 0.05)
    k = mod.contrastes_regiao(v, mod.CNN)
    esperado = v["R_cob_c"].reps - 0.5 * (v["RSe_cob_c"].reps + v["RSd_cob_c"].reps)
    assert np.allclose(k["K1"].reps, esperado) and k["K1"].ponto == pytest.approx(0.03)
    assert np.allclose(k["K1_esq"].reps, v["R_cob_c"].reps - v["RSe_cob_c"].reps)
    assert np.allclose(k["K5"].reps, v["R_man_c"].reps - v["R_cob_c"].reps)
    assert "K5_08" in k and "K5_08" not in mod.contrastes_regiao(v, mod.RESNET)
    assert mod.categoria(*mod.ic(k["K1"].reps)) == "acima"
    assert mod.categoria(-0.02, -0.001) == "abaixo" and mod.categoria(0.0, 0.01) == "inclui_zero"
    assert mod.categoria(float("nan"), 1) is None


def test_definicao_33_agregacao_media_dos_folds_e_das_replicas():
    a = mod.Valor(0.1, np.array([0.1, 0.2, np.nan]))
    b = mod.Valor(0.3, np.array([0.3, 0.4, 0.5]))
    g = mod.agregar([a, b])
    assert g.ponto == pytest.approx(0.2) and g.reps[:2].tolist() == pytest.approx([0.2, 0.3]) and np.isnan(g.reps[2])
    assert mod.fmt_taxa(0.0123456) == "1,23" and mod.fmt_pp(-0.00456) == "-0,46" and mod.fmt_cos(0.83349) == "0,833"
    assert mod.fmt_fracao(0.456) == "0,46"
    lg = mod.linha_grandeza(b, a, False, 0.95)
    assert lg["delta"] == pytest.approx(0.2) and lg["categoria_delta"] == "acima"
    assert mod.linha_grandeza(b, a, True, 0.95)["ic_inf"] is None       # sem intervalo (cauda na amostra50)


def test_definicao_24_mapa_alinhado_a_pupila():
    janelas = mod.janelas_mapa_pupila([2, 3, 4])
    assert len(janelas) == 15 and janelas[0] == (2, 1, 14.5, 44.5)
    dx = np.array([-85.0, 84.9, 85.0, 85.1, 0.0, 0.0])
    dy = np.array([-65.0, 0.0, 65.0, 0.0, 0.0, 0.0])
    d = np.array([1.0, 2.0, 3.0, 9.0, 0.5, 0.7])
    m = mod.mapa_pupila(dx, dy, d, (-85, 85), (-65, 65), 10.0, 1)
    assert m["n"].shape == (13, 17) and m["descartadas"] == 1
    assert m["n"][0, 0] == 1 and m["n"][-1, -1] == 1                    # a última classe é fechada
    assert m["n"][6, 16] == 1 and m["media"][6, 8] == pytest.approx(0.6)
    m2 = mod.mapa_pupila(dx, dy, d, (-85, 85), (-65, 65), 10.0, 2)
    assert np.isnan(m2["media"][0, 0]) and m2["media"][6, 8] == pytest.approx(0.6)   # < n_min fica em branco
    assert mod.janela_contem(2, 3, 60.0, 59.0) and not mod.janela_contem(2, 3, 90.0, 59.0)


# ============================================================================
# Leitura prevista
# ============================================================================

def test_leitura_2_localizador_faixas_e_concordancia():
    base = {"n_imagens": 1000, "falha_pupila": 50, "falha_iris": 30, "sem_controle": 10,
            "fracao_concordante": 0.85, "fracao_concordante_nula": 0.30}
    f = mod.frases_localizador(base, (0.10, 0.25), (0.50, 0.80), (0.10, 0.20))
    assert f[0].startswith("o localizador falhou ou ficou sem controle em 90 de 1000 imagens (9,00%)")
    assert f[1] == "o raio estimado no cache concorda com o do open-iris na maior parte das imagens"
    assert f[-1] == mod.FRASE_AUDITORIA
    f = mod.frases_localizador({**base, "falha_pupila": 200, "fracao_concordante": 0.35}, (0.10, 0.25), (0.50, 0.80),
                               (0.10, 0.20))
    assert "a exclusão é relevante" in f[1] and "não concorda com a do open-iris mais do que pareando" in f[2]
    f = mod.frases_localizador({**base, "falha_pupila": 300, "fracao_concordante": 0.6}, (0.10, 0.25), (0.50, 0.80),
                               (0.10, 0.20))
    assert "subconjunto selecionado" in f[1] and "em parte" in f[2]


def test_leituras_3_a_10_frases_mecanicas():
    assert mod.frase_combinada_k1_k2("acima", "acima").startswith("nesta medida")
    assert mod.frase_combinada_k1_k2("acima", "inclui_zero").startswith("a piora ao cobrir")
    assert mod.frase_combinada_k1_k2("abaixo", "acima").startswith("borrar a íris piorou mais")
    assert mod.frase_combinada_k1_k2("inclui_zero", "abaixo") is None
    cat = {("K1", "eer"): "acima", ("K1_esq", "eer"): "acima", ("K1_dir", "eer"): "abaixo",
           ("K1", "fnmr@fmr=0.01"): "inclui_zero", ("K5", "eer"): "abaixo", ("K5_08", "eer"): "inclui_zero"}
    fr = mod.frases_contrastes(cat, mod.CNN)
    assert "o resultado depende do lado do controle" in fr[0] and "em FNMR em FMR 1%, o contraste fica em inclui_zero" in fr[0]
    assert any("depende do tamanho do disco" in s for s in fr)
    assert "só a íris visível teve EER menor" in fr[1]
    g = mod.frase_geometria("Igualar a fotometria", 0.17, 0.20, 0.03, 0.01, 0.05, "acima", -0.2, False)
    assert "aumentou o EER, de 17,00 para 20,00%" in g and "afastou-se do EER do Thousand" in g
    g = mod.frase_geometria("Reduzir", 0.17, 0.01, -0.16, -0.17, -0.15, "abaixo", 1.1, True)
    assert "mudou o EER de 17,00 para 1,00%" in g and "ultrapassou o EER do Thousand" in g
    c = _secao()["robustez"]["leitura_fmr_realizada"]["fmr_0.01"]
    assert mod.frase_fmr_realizada(0.03, 0.01, c) == "a FMR realizada passou do dobro da nominal"
    assert mod.frase_fmr_realizada(0.004, 0.01, c) == "ficou abaixo da metade da nominal"
    assert mod.frase_fmr_realizada(0.012, 0.01, c) == "ficou entre a metade e o dobro da nominal"
    t = mod.tabela_redacoes({"K1": "acima", "K2": "acima", "K3": "abaixo", "K4": "inclui_zero", "K5": "abaixo",
                             "dR_cob_c": "acima", "dR_man_c": "inclui_zero"})
    assert t[0][1] == "K1 acima; K2 acima; K3 abaixo; K5 abaixo" and t[0][2] == "nenhum"
    assert t[0][3] == "sem indicação: K4 inclui zero"
    assert t[1][1] == "ΔEER de R_cob_c acima" and t[1][2] == "ΔEER de R_man_c inclui zero" and t[1][3] == "nenhum"
    assert t[2][1] == "nenhum" and t[2][2] == "K5 abaixo; ΔEER de R_cob_c acima" and t[2][3] == "nenhum"
    t = mod.tabela_redacoes({"K5": "inclui_zero", "dR_cob_c": "abaixo"})
    assert t[2][3] == "sem indicação: K5 inclui zero; ΔEER de R_cob_c abaixo" and t[0][3].count("n/d") == 4
    u = mod.frase_ultima_epoca(0.021, 0.020, 0.001, -0.001, 0.003, "inclui_zero")
    assert "teve EER de teste 2,10% contra 2,00% do escolhido" in u and "não se distinguiu" in u


def test_leitura_termos_proibidos_e_textos_fixos():
    for ruim in ("um efeito significativo", "isto prova", "o que demonstra", "modelo robusto", "é sensível",
                 "o sistema reconhece a íris", "não reconhece"):
        with pytest.raises(comum.ErroComplementar, match="termos proibidos"):
            mod.conferir_termos(ruim)
    mod.conferir_termos("a reprodução foi aprovada; a robustez e a sensibilidade do raio")   # palavras inteiras
    for texto in (mod.FRASE_OCLUSAO, mod.FRASE_ADAPTACAO, mod.FRASE_RESSALVA, mod.FRASE_LADO_SONDA,
                  mod.FRASE_DECLARACAO_ROBUSTEZ, mod.FRASE_MULTIPLICIDADE, *mod.REDACOES):
        mod.conferir_termos(texto)
    for k in mod.FRASES_K.values():
        for frase in k.values():
            mod.conferir_termos(frase)


# ============================================================================
# Dependência 7, definição 11 e controles: procedência parcial, ordem, divergências e pasta do bloco
# ============================================================================

def test_dependencia_7_procedencia_parcial_e_ordem_das_partes(tmp_path):
    cfg = _cfg(tmp_path)
    p = _secao()
    raiz = Path(cfg.project_root)
    antes = _arvore(raiz)
    ex = mod.ExecucaoParte(cfg, p, tmp_path / "rasc", "reproducao", mod.CNN, 0)
    with pytest.raises(comum.ErroComplementar, match="tem de rodar antes"):
        mod.exigir_parcial(ex, "reproducao", mod.CNN, 1)
    ex.controle("passa", 1.0, 1.0)
    mod.gravar_resultados(ex, {("pop", "c", "eer"): (0.1, np.arange(3.0))}, {"x": 1})
    proc = ex.finalizar({"ok": True})
    assert proc == ex.dir_parcial / "PROCEDENCIA.json"
    assert ex.dir_parcial == (tmp_path / "rasc").resolve() / "e1_oclusao" / "artefatos" / "parciais" / "reproducao" / "cnn" / "fold0"
    assert not (ex.dir_saida / "PROCEDENCIA.json").exists()      # só consolidar grava a procedência do bloco
    dados = json.loads(proc.read_text(encoding="utf-8"))
    assert dados["concluida"] and "parciais/reproducao/cnn/fold0/resultados.npz" in dados["saidas"]
    ex2 = mod.ExecucaoParte(cfg, p, tmp_path / "rasc", "oclusao", mod.CNN, 0)
    assert mod.exigir_parcial(ex2, "reproducao", mod.CNN, 0) == ex.dir_parcial
    r, info, _ = mod.ler_resultados(ex.dir_parcial / "resultados.npz")
    assert r[("pop", "c", "eer")].ponto == 0.1 and info == {"x": 1}
    # um controle reprovado fica na procedência parcial e bloqueia as partes seguintes
    ex3 = mod.ExecucaoParte(cfg, p, tmp_path / "rasc", "reproducao", mod.CNN, 2)
    with pytest.raises(comum.ControleDeRegressaoFalhou):
        ex3.controle("diverge", 0.03, 0.02, tolerancia=1e-6)
    assert json.loads((ex3.dir_parcial / "PROCEDENCIA.json").read_text())["concluida"] is False
    with pytest.raises(comum.ErroComplementar, match="não concluída"):
        mod.exigir_parcial(ex2, "reproducao", mod.CNN, 2)
    assert _arvore(raiz) == antes                                 # nada gravado no projeto (results/ e artifacts/)


def test_controle_12_reprovado_para_antes_de_gravar_as_replicas(tmp_path):
    """Controle 12: um model.keras alterado durante o processo para a execução sem gravar resultados.npz."""
    cfg = _cfg(tmp_path)
    p = _secao()
    raiz = Path(cfg.project_root)
    d = raiz / "artifacts" / "full" / "e1" / "fold0"
    d.mkdir(parents=True)
    (d / "model.keras").write_bytes(b"modelo")
    (d / "model_meta.json").write_text("{}", encoding="utf-8")
    ex = mod.ExecucaoParte(cfg, p, tmp_path / "rasc", "oclusao", mod.CNN, 0)
    ctx = mod.Contexto(ex, p)
    ctx.registrar_integridade_inicio()
    ex.antes_de_gravar = ctx.conferir_integridade_fim
    (d / "model.keras").write_bytes(b"modelo alterado")
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="C12"):
        mod.gravar_resultados(ex, {("pop", "c", "eer"): (0.1, np.arange(3.0))}, {})
    assert not (ex.dir_parcial / "resultados.npz").exists()
    assert json.loads((ex.dir_parcial / "PROCEDENCIA.json").read_text(encoding="utf-8"))["concluida"] is False


def test_consolidacao_le_a_robustez_dividida_por_familia(tmp_path):
    cfg = _cfg(tmp_path)
    p = _secao()
    todas = list(mod.FAMILIAS_ROBUSTEZ) + [mod.FAMILIA_LIMPA]
    for grupo in (todas[:4], todas[4:]):
        ex = mod.ExecucaoParte(cfg, p, tmp_path / "rasc", "robustez", mod.CNN, 0, grupo)
        mod.gravar_resultados(ex, {("bloco_teste", g, "eer"): (0.1, np.zeros(2)) for g in grupo},
                              {"familias": grupo, "populacoes": {}})
        ex.finalizar()
    exc = comum.Execucao(cfg, mod.MODULO, parametros=p, rascunho=tmp_path / "rasc")
    par = mod.carregar_parcial(exc, "robustez", mod.CNN, 0)
    assert len(par.resultados) == len(todas) and sorted(par.info["familias"]) == sorted(todas)
    ex = mod.ExecucaoParte(cfg, p, tmp_path / "rasc2", "robustez", mod.CNN, 0, todas[:3])
    mod.gravar_resultados(ex, {}, {"familias": todas[:3]})
    ex.finalizar()
    with pytest.raises(comum.ErroComplementar, match="famílias incompletas"):
        mod.carregar_parcial(comum.Execucao(cfg, mod.MODULO, parametros=p, rascunho=tmp_path / "rasc2"),
                             "robustez", mod.CNN, 0)


def _mini_projeto_cache(tmp_path: Path, n_suj: int = 60):
    """Mini-projeto com o cache do Thousand (olhos sintéticos), o manifesto e o bloco de teste do fold 0."""
    cfg = _cfg(tmp_path)
    raiz = Path(cfg.project_root)
    ids = sorted(_ids(n_suj, olhos=("L",), por_olho=2))
    imgs = np.stack([_olho(cx=70 + (k % 7), cy=72 + (k % 5), seed=k) for k in range(len(ids))])
    npy = raiz / "artifacts" / "full" / "cache" / "thousand_150x150_pad255.npy"
    npy.parent.mkdir(parents=True)
    np.save(npy, imgs)
    sha = hashlib.sha256(npy.read_bytes()).hexdigest()
    (npy.with_suffix(".json")).write_text(json.dumps({
        "format": 2, "dataset": "thousand", "n_images": len(ids), "height": 150, "width": 150, "pad_value": 255,
        "dtype": "uint8", "manifest_sha256": "m" * 64, "npy_sha256": sha, "opencv_version": "5.0.0",
        "canary_rows": [], "image_ids": ids}), encoding="utf-8")
    man = raiz / "data" / "manifests" / "thousand.csv"
    man.parent.mkdir(parents=True)
    man.write_text("image_id,width,height\n" + "".join(f"{i},640,480\n" for i in ids), encoding="utf-8")
    ps = _pares(ids)
    layout.save_pairset(raiz / "data" / "pairs" / "thousand_test_fold0.npz",
                        {"image_ids": ps.image_ids, "idx_a": ps.idx_a, "idx_b": ps.idx_b, "label": ps.label,
                         "subjects": ps.subjects, "subj_a": ps.subj_a, "subj_b": ps.subj_b},
                        {"identical_rule": layout.IDENTICAL_RULE})
    p = _secao()
    p["cache"]["thousand"].update(sha256=sha, forma=[len(ids), 150, 150])
    return cfg, p, raiz, imgs, ids


def test_parte_localizador_de_ponta_a_ponta_so_grava_na_pasta_do_bloco(tmp_path):
    cfg, p, raiz, imgs, ids = _mini_projeto_cache(tmp_path)
    antes = _arvore(raiz)
    ex = mod.ExecucaoParte(cfg, p, tmp_path / "rasc", "localizador", mod.SEM_MODELO, 0)
    ctx = mod.Contexto(ex, p, n_rascunho=6)
    resumo = mod.parte_localizador(ctx)
    ex.finalizar(resumo)
    assert resumo["contagens"]["n_imagens"] == 6
    linhas = comum.linhas_csv(ex.dir_artefatos / "localizador" / "fold0.csv")
    assert list(linhas[0]) == mod.COLUNAS_LOCALIZADOR and len(linhas) == 6
    _, a50 = ctx.conjuntos_thousand()
    assert [l["image_id"] for l in linhas] == list(a50.image_ids)
    for l in linhas:
        k = ids.index(l["image_id"])
        assert int(l["linha_cache"]) == k
        assert float(l["cx"]) == pytest.approx(70 + (k % 7), abs=1.0)
        assert l["status"] == "controle_area_reduzida"           # íris de raio 30: controles saem do conteúdo
    proc = json.loads((ex.dir_parcial / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] and all(c["ok"] for c in proc["controles_de_regressao"])
    assert "artifacts/full/cache/thousand_150x150_pad255.npy" in proc["entradas"]
    assert _arvore(raiz) == antes                                 # nada fora da pasta do bloco


def test_controle_1_cache_divergente_para_a_execucao(tmp_path):
    cfg, p, raiz, _, _ = _mini_projeto_cache(tmp_path, n_suj=4)
    p["cache"]["thousand"]["sha256"] = "0" * 64
    ex = mod.ExecucaoParte(cfg, p, tmp_path / "rasc", "localizador", mod.SEM_MODELO, 0)
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="SHA-256"):
        mod.Contexto(ex, p).cache("thousand")
    proc = json.loads((ex.dir_parcial / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is False and proc["controles_de_regressao"][-1]["ok"] is False
    # manifesto com outra dimensão de imagem: a execução para (definição 6)
    cfg, p, raiz, _, ids = _mini_projeto_cache(tmp_path / "b", n_suj=4)
    (raiz / "data" / "manifests" / "thousand.csv").write_text(
        "image_id,width,height\n" + "".join(f"{i},640,{480 if k else 481}\n" for k, i in enumerate(ids)), encoding="utf-8")
    ex = mod.ExecucaoParte(cfg, p, tmp_path / "b" / "rasc", "localizador", mod.SEM_MODELO, 0)
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="dimensões"):
        mod.Contexto(ex, p).cache("thousand")


# ============================================================================
# Linha de comando: opções de rascunho recusadas na execução oficial
# ============================================================================

def _args(**kw):
    base = dict(parte="reproducao", modelo=None, folds=[0], familias=None, n_imagens_rascunho=None, rascunho=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_linha_de_comando_combinacoes_validas_e_recusadas(tmp_path):
    cfg, p = _cfg(tmp_path), _secao()
    ped = mod.resolver_argumentos(p, cfg, _args())
    assert (ped.parte, ped.modelo, ped.folds, ped.n_rascunho) == ("reproducao", "cnn", [0], None)
    ped = mod.resolver_argumentos(p, cfg, _args(parte="robustez", modelo="resnet50", folds=[1], familias=["jpeg"],
                                                rascunho=tmp_path, n_imagens_rascunho=64))
    assert ped.familias == ["jpeg"] and ped.n_rascunho == 64
    assert mod.resolver_argumentos(p, cfg, _args(parte="consolidar", folds=None)).folds == [0, 1, 2, 3, 4]
    ruins = [
        _args(n_imagens_rascunho=10),                                   # sem --rascunho
        _args(rascunho=tmp_path, n_imagens_rascunho=65),
        _args(folds=[0, 1]),                                            # um fold por processo
        _args(folds=None),
        _args(modelo="resnet50", folds=[3]),                            # ResNet50 só nos folds 0 e 1
        _args(parte="geometria", modelo="resnet50"),
        _args(parte="localizador", modelo="cnn"),
        _args(parte="consolidar", folds=[0]),                           # consolidação oficial com os cinco folds
        _args(familias=["jpeg"]),                                       # famílias só na robustez
        _args(parte="robustez", familias=["jpeg", "jpeg"]),
        _args(parte="robustez", familias=["nao_existe"]),
    ]
    for a in ruins:
        with pytest.raises(comum.ErroComplementar):
            mod.resolver_argumentos(p, cfg, a)
    assert mod.resolver_argumentos(p, cfg, _args(parte="consolidar", folds=[0], rascunho=tmp_path)).folds == [0]


# ============================================================================
# Ponta a ponta num projeto fabricado: as sete partes, os controles 1 a 12 e as saídas
# ============================================================================

def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _salvar_cache(raiz: Path, base: str, ids, imgs, larg, alt) -> tuple[str, str]:
    man = raiz / "data" / "manifests" / f"{base}.csv"
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text("image_id,width,height\n" + "".join(f"{i},{larg},{alt}\n" for i in ids), encoding="utf-8")
    npy = raiz / "artifacts" / "full" / "cache" / f"{base}_150x150_pad255.npy"
    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, imgs)
    sha, sha_man = _sha(npy), _sha(man)
    npy.with_suffix(".json").write_text(json.dumps({
        "format": 2, "dataset": base, "n_images": len(ids), "height": 150, "width": 150, "pad_value": 255,
        "dtype": "uint8", "manifest_sha256": sha_man, "npy_sha256": sha, "opencv_version": "5.0.0",
        "canary_rows": [], "image_ids": list(ids)}), encoding="utf-8")
    return sha, sha_man


def _salvar_pares(raiz: Path, nome: str, ids) -> layout.PairSet:
    ps = _pares(ids)
    layout.save_pairset(raiz / "data" / "pairs" / f"{nome}.npz",
                        {"image_ids": ps.image_ids, "idx_a": ps.idx_a, "idx_b": ps.idx_b, "label": ps.label,
                         "subjects": ps.subjects, "subj_a": ps.subj_a, "subj_b": ps.subj_b},
                        {"identical_rule": layout.IDENTICAL_RULE})
    return layout.PairSet(nome, ps.image_ids, ps.idx_a, ps.idx_b, ps.label, ps.subjects, ps.subj_a, ps.subj_b, {})


def _projeto_completo(tmp_path: Path, n_boot: int = 40):
    """Mini-projeto com tudo o que as sete partes leem: caches, manifestos, pares, partição, a CNN da prova de conceito
    com pesos sorteados (escolhida e "última época"), embeddings e escores "gravados", CSVs "publicados" e codes.npz."""
    import shutil

    from irisauth.experiments import common as ecommon
    from irisauth.models.backbone import build_models
    from irisauth.models.embedder import IrisEmbedder, load_embedder
    from irisauth.models.modelspec import model_spec_from_config

    cfg = _cfg(tmp_path)
    cfg["model"] = {}
    cfg["preprocess"] = {"height": 150, "width": 150, "pad_value": 255}
    raiz = Path(cfg.project_root)
    p = _secao()
    p["bootstrap"]["n_boot"] = n_boot
    teste, val, treino = [f"{k:03d}" for k in range(52)], [f"{k:03d}" for k in range(60, 63)], ["070", "071"]
    ids_t = sorted(f"thousand/{s}/L/S5{s}L0{j}" for s in teste + val + treino for j in range(2))
    imgs_t = np.stack([_olho(cx=70 + k % 9, cy=70 + k % 7, R=24.0 + k % 3, seed=k) for k in range(len(ids_t))])
    ids_i = sorted(f"interval/{s:03d}/L/S1{s:03d}L0{j}" for s in range(1, 7) for j in range(2))
    imgs_i = np.stack([_olho(cx=72 + k % 5, cy=74, R=26.0, seed=100 + k, caixa=CAIXA_I) for k in range(len(ids_i))])
    sha_t, man_t = _salvar_cache(raiz, "thousand", ids_t, imgs_t, 640, 480)
    sha_i, man_i = _salvar_cache(raiz, "interval", ids_i, imgs_i, 320, 280)
    ps_t = _salvar_pares(raiz, "thousand_test_fold0", [i for i in ids_t if i.split("/")[1] in teste])
    ps_v = _salvar_pares(raiz, "thousand_val_fold0", [i for i in ids_t if i.split("/")[1] in val])
    ps_i = _salvar_pares(raiz, "interval_all", ids_i)
    (raiz / "data" / "splits").mkdir(parents=True)
    (raiz / "data" / "splits" / "thousand_fold0.json").write_text(json.dumps(
        {"train_subjects": treino, "val_subjects": val, "test_subjects": teste}), encoding="utf-8")
    # ---- a CNN da prova de conceito (pesos sorteados), a escolhida e a "última época"
    spec = model_spec_from_config(cfg)
    trainer, inference, _ = build_models(spec, 1440, scale=30.0, margin=0.5)
    d = raiz / "artifacts" / "full" / "e1" / "fold0"
    (d / "trainer_state").mkdir(parents=True)
    inference.save(d / "model.keras")
    shutil.copy(d / "model.keras", d / "trainer_state" / "best.keras")
    sha_m = _sha(d / "model.keras")
    meta = {"fold": 0, "model_sha256": sha_m, "fingerprint": "fp", "model": spec.to_dict(), "num_classes": 1440,
            "thresholds": {"eer": 0.9, "fmr_0.01": 0.95, "fmr_0.001": 0.99}, "val_eer": None, "best_epoch": 72,
            "epochs_run": 82, "data": {"cache_sha256": sha_t, "manifest_sha256": man_t},
            "preprocess": {"height": 150, "width": 150, "pad_value": 255}}
    (d / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    emb = load_embedder(d, warm_up=False)
    camada = inference.get_layer("Dense1")
    # A "última época" difere da escolhida na direção do embedding. Multiplicar o núcleo por uma constante não
    # basta: leaky_relu é homogênea, o EmbeddingBN recém-criado só reescala e a L2 desfaz a escala, de modo que os
    # embeddings ficariam iguais e o C10 não distinguiria last.weights.h5 de model.keras. Soma-se um ruído fixo.
    ruido = np.random.default_rng(8).normal(0.0, 0.05, tuple(camada.kernel.shape)).astype(np.float32)
    camada.kernel.assign(camada.kernel + ruido)
    trainer.save_weights(str(d / "trainer_state" / "last.weights.h5"))
    ultima = IrisEmbedder(inference, 150, 150, 255)
    E_t, E_i = emb.embed_preprocessed(imgs_t), emb.embed_preprocessed(imgs_i)
    E_ult = ultima.embed_preprocessed(imgs_t)
    assert float(np.max(np.abs(E_ult - E_t))) > 1e-3                 # a "última época" de fato difere da escolhida
    pos = {i: k for k, i in enumerate(ids_t)}
    img_v = imgs_t[[pos[i] for i in ps_v.image_ids]]
    eer = lambda E, ps: bio.eer(*bio.split_scores(cosine_pair_scores(E, ps.image_ids, ps), ps.label))   # noqa: E731
    meta["val_eer"] = eer(emb.embed_preprocessed(img_v), ps_v)
    (d / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    hist = ["epoch,val_eer,val_eer_threshold"] + [f"{e},0.5,0.5" for e in range(1, 82)] + \
        [f"82,{eer(ultima.embed_preprocessed(img_v), ps_v)!r},0.95"]
    (d / "history.csv").write_text("\n".join(hist) + "\n", encoding="utf-8")
    (d / "trainer_state" / "state.json").write_text(json.dumps({"fingerprint": "fp", "epochs_done": 82, "best_epoch": 72}))
    # ---- embeddings e escores "gravados" (CNN e o braço ResNet50, aqui a mesma rede)
    pub = {}
    for base, ids, E, man in (("thousand", ids_t, E_t, man_t), ("interval", ids_i, E_i, man_i)):
        np.savez(d / f"embeddings_{base}.npz", image_ids=np.asarray(ids), embeddings=E,
                 meta=np.asarray(json.dumps({"fold": 0, "model_sha256": sha_m, "manifest_sha256": man, "device": "cpu"})))
    for ps, base in ((ps_t, "thousand"), (ps_i, "interval")):
        sc = cosine_pair_scores(E_t if base == "thousand" else E_i, ids_t if base == "thousand" else ids_i, ps)
        ecommon.save_scores(d / f"scores_cnn_{ps.name}.npz", sc, {
            "system": "cnn", "pairset": ps.name, "model_sha256": sha_m, "fold": 0,
            "embeddings_sha256": _sha(d / f"embeddings_{base}.npz"), "pairs_sha256": _sha(raiz / "data" / "pairs" / f"{ps.name}.npz")})
        pub[base] = (sc, ps)
    dr = raiz / "artifacts" / "full" / "e1_variantes" / "resnet50" / "fold0"
    dr.mkdir(parents=True)
    for nome in ("model.keras", "model_meta.json", "embeddings_thousand.npz"):
        shutil.copy(d / nome, dr / nome)
    sc_t, _ = pub["thousand"]
    ecommon.save_scores(dr / "scores_resnet50_thousand_test_fold0.npz", sc_t, {
        "system": "resnet50", "pairset": ps_t.name, "model_sha256": sha_m, "fold": 0,
        "embeddings_sha256": _sha(dr / "embeddings_thousand.npz"),
        "pairs_sha256": _sha(raiz / "data" / "pairs" / "thousand_test_fold0.npz")})
    # ---- números "publicados" do E1, calculados com as mesmas funções e sementes
    res = raiz / "results" / "full" / "e1" / "csv"
    res.mkdir(parents=True)
    esp = p["reproducao"]["esperado"]
    linhas_m, linhas_b = ["fold,dataset,pairset,system,nan_policy,metric,value"], \
        ["scope,dataset,analysis,nan_policy,group,metric,estimate,ci_low,ci_high"]
    sementes = {"thousand": bs.fold_bootstrap_seeds(20261215, 5)[0], "interval": bs.repetition_seeds(20261215, 8)[6]}
    for base, (sc, ps) in pub.items():
        g, i = bio.split_scores(sc, ps.label)
        e, f1 = bio.eer(g, i), bio.fnmr_at_fmr(g, i, 0.01)
        linhas_m += [f"0,{base},{ps.name},cnn,reject,eer,{e!r}", f"0,{base},{ps.name},cnn,reject,fnmr@fmr=0.01,{f1!r}"]
        S = len(ps.subjects)
        r = bs.bootstrap_metrics(sc, ps.label, ps.subj_a, ps.subj_b, metrics=["eer"], n_subjects=S,
                                 multiplicities=bs.draw_multiplicities(S, n_boot, sementes[base]))["eer"]
        analise = "independent" if base == "thousand" else "joint"
        linhas_b.append(f"fold0,{base},{analise},reject,a,eer,{r.estimate!r},{r.ci_low!r},{r.ci_high!r}")
        esp[f"eer_cnn_{base}"][0] = e
        esp[f"ic_eer_cnn_{base}"][0] = [r.ci_low, r.ci_high]
        if base == "thousand":
            esp["fnmr_fmr_0_01_cnn_thousand"][0] = f1
            esp["eer_resnet50_thousand"][0] = e
    (res / "metricas_por_fold.csv").write_text("\n".join(linhas_m) + "\n", encoding="utf-8")
    (res / "bootstrap.csv").write_text("\n".join(linhas_b) + "\n", encoding="utf-8")
    (res / "exploratorio_variantes_metricas.csv").write_text(
        "exploratory,variant,fold,dataset,pairset,nan_policy,metric,value\n"
        f"true,resnet50,0,thousand,{ps_t.name},reject,eer,{esp['eer_resnet50_thousand'][0]!r}\n", encoding="utf-8")
    cod = raiz / "artifacts" / "full" / "openiris" / "thousand"
    cod.mkdir(parents=True)
    np.savez(cod / "codes.npz", image_ids=np.asarray(ids_t), ok=np.ones(len(ids_t), dtype=bool),
             pupil_iris_ratio=np.asarray([13.5 / (24.0 + k % 3) for k in range(len(ids_t))], dtype=np.float32))
    # ---- parâmetros do mini-projeto (o resto é a seção real)
    p["cache"]["thousand"].update(sha256=sha_t, forma=[len(ids_t), 150, 150])
    p["cache"]["interval"].update(sha256=sha_i, forma=[len(ids_i), 150, 150])
    p["amostra"]["impostores_esperados"] = mod.amostra50(ps_t, 0).n_impostores
    p["geometria"]["fotometria"]["n_imagens_alvo"] = 2 * len(treino)
    esperado_ultima = {i: E_ult[k] for k, i in enumerate(ids_t)}     # embeddings do modelo de last.weights.h5
    return cfg, p, raiz, esperado_ultima


def _pedido(parte, modelo, n=None):
    return mod.Pedido(parte, modelo, [0], None, n)


def test_ponta_a_ponta_num_projeto_fabricado(tmp_path, tf_cpu, monkeypatch):
    """As sete partes no fold 0 de um projeto fabricado: todos os controles passam, as saídas do bloco existem, nada é
    gravado fora da pasta do bloco e uma divergência (número publicado, artefato do C16.1) para a execução."""
    cfg, p, raiz, esperado_ultima = _projeto_completo(tmp_path)
    monkeypatch.setattr(mod, "configurar_tf", lambda cfg_, p_: {"device": "cpu", "intra_op": 4, "inter_op": 1})
    antes = _arvore(raiz)
    rasc = tmp_path / "rasc"
    # ordem da definição 11: a oclusão recusa rodar sem o C16.1
    with pytest.raises(comum.ErroComplementar, match="tem de rodar antes"):
        mod.executar_parte(cfg, p, rasc, _pedido("oclusao", mod.CNN, 8))
    for parte, modelo, n in (("reproducao", mod.CNN, None), ("reproducao", mod.RESNET, None),
                             ("localizador", mod.SEM_MODELO, 8), ("oclusao", mod.CNN, 8), ("oclusao", mod.RESNET, 8),
                             ("robustez", mod.CNN, 8), ("robustez", mod.RESNET, 8), ("geometria", mod.CNN, 8),
                             ("ultima_epoca", mod.CNN, None)):
        ex = mod.executar_parte(cfg, p, rasc, _pedido(parte, modelo, n))
        proc = json.loads((ex.dir_parcial / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        assert proc["concluida"] and all(c["ok"] for c in proc["controles_de_regressao"]), (parte, modelo)
        nomes = " ".join(c["nome"] for c in proc["controles_de_regressao"])
        for k in {"reproducao": ("C1", "C2", "C3", "C5", "C6", "C12"), "oclusao": ("C7",), "robustez": ("C7", "C8"),
                  "geometria": ("C7", "C11"), "ultima_epoca": ("C9", "C10", "C12")}.get(parte, ()):
            assert k + ":" in nomes, (parte, k)
        if parte == "reproducao" and modelo == mod.CNN:
            assert "C4:" in nomes
    exc = comum.Execucao(cfg, mod.MODULO, parametros=p, rascunho=rasc)
    resumo = mod.consolidar(exc, p, [0])
    exc.finalizar(resumo)
    saidas = {f.name for f in exc.dir_saida.iterdir() if f.is_file()}
    assert set(p["saidas"]["arquivos"]) <= saidas
    assert comum.ROTULO in (exc.dir_saida / "relatorio.md").read_text(encoding="utf-8")
    met = comum.linhas_csv(exc.dir_saida / "oclusao_metricas.csv")
    assert {l["condicao"] for l in met if l["modelo"] == "cnn"} == {c.nome for c in mod.condicoes_oclusao(p)}
    assert all(l["rotulo"].startswith(comum.ROTULO) for l in met)
    rob = comum.linhas_csv(exc.dir_saida / "robustez_metricas.csv")
    assert {l["populacao"] for l in rob if l["modelo"] == "cnn"} == {"bloco_teste", "amostra50"}
    geo = {l["condicao"] for l in comum.linhas_csv(exc.dir_saida / "geometria_interval.csv")}
    assert geo == set(mod.GEOMETRIAS)
    # definição 32: o modelo da última época é o de trainer_state/last.weights.h5, e não o escolhido
    with np.load(exc.dir_artefatos / "ultima_epoca" / "cnn" / "fold0" / "ultima_teste.npz") as z:
        E_ult = np.asarray(z["embeddings"])
        esperado = np.stack([esperado_ultima[str(i)] for i in z["image_ids"]])
    with np.load(exc.dir_artefatos / "reproducao" / "cnn" / "fold0" / "integra_thousand.npz") as z:
        E_esc = np.asarray(z["embeddings"])
    assert float(np.max(np.abs(E_ult - esperado))) <= 1e-6 and float(np.max(np.abs(E_ult - E_esc))) > 1e-3
    assert _arvore(raiz) == antes                                  # nada gravado fora da pasta do bloco
    # divergência 1: um número publicado diferente para a reprodução e bloqueia as partes seguintes
    p2 = copy.deepcopy(p)
    p2["reproducao"]["esperado"]["eer_cnn_thousand"][0] += 1e-6
    rasc2 = tmp_path / "rasc2"
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="C3"):
        mod.executar_parte(cfg, p2, rasc2, _pedido("reproducao", mod.CNN, None))
    with pytest.raises(comum.ErroComplementar, match="não concluída"):
        mod.executar_parte(cfg, p2, rasc2, _pedido("robustez", mod.CNN, 8))
    # divergência 2: artefato do C16.1 alterado; o controle 7 (determinismo entre processos) para a robustez
    art = exc.dir_artefatos / "reproducao" / "cnn" / "fold0" / "integra_thousand.npz"
    with np.load(art) as z:
        np.savez(art, image_ids=z["image_ids"], embeddings=z["embeddings"] + np.float32(1e-3), meta=z["meta"])
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="C7"):
        mod.executar_parte(cfg, p, rasc, _pedido("robustez", mod.CNN, 8))


def test_leitura_8_geometria_fator_de_reducao_e_gt():
    def linha(cond, v, d, l, u, cat):
        return {"escopo": "agregado", "condicao": cond, "metrica": "eer", "valor": v, "delta": d, "delta_ic_inf": l,
                "delta_ic_sup": u, "categoria_delta": cat}
    geo = [linha("G0", 0.17, None, None, None, None), linha("G1", 0.12, -0.05, -0.08, -0.01, "abaixo"),
           linha("G2", 0.15, -0.02, -0.05, 0.01, "inclui_zero"), linha("G3", 0.13, -0.04, -0.07, -0.01, "abaixo"),
           linha("G7", 0.10, -0.07, -0.09, -0.05, "abaixo"), linha("GT", 0.025, 0.005, 0.001, 0.009, "acima")]
    fr = {("agregado", "G1"): 0.33, ("agregado", "G2"): 0.13, ("agregado", "G3"): 0.27, ("agregado", "G7"): 0.47}
    out = mod.frases_geometria(None, geo, fr)
    assert out[1].startswith("Reduzir o conteúdo do Interval pelo fator 0,5 mudou o EER de 17,00 para 15,00%")
    assert "O AdaBN sobre a original reduziu o EER" in out[3] and "a própria reestimação muda o desempenho" in out[3]
    assert "O efeito depende do fator de redução." in out
    assert out[-1] == mod.FRASE_ADAPTACAO[0].upper() + mod.FRASE_ADAPTACAO[1:] + "."
    geo[-1] = linha("GT", 0.02, 0.0, -0.001, 0.001, "inclui_zero")
    assert not any("reestimação muda" in s for s in mod.frases_geometria(None, geo, fr))


def test_controle_4_ic_agregado_na_consolidacao_e_divergencia(tmp_path):
    cfg, p = _cfg(tmp_path), _secao()
    rng = np.random.default_rng(4)
    reps = {k: rng.normal(0.02, 0.002, 1000) for k in range(5)}
    pts = {k: 0.019 + 0.001 * k for k in range(5)}
    for m, folds in ((mod.CNN, range(5)), (mod.RESNET, range(2))):
        for k in folds:
            ex = mod.ExecucaoParte(cfg, p, tmp_path / "rasc", "reproducao", m, k)
            ext = {"e1_eer_replicas_thousand": reps[k], "e1_eer_ponto_thousand": np.asarray([pts[k]])} if m == mod.CNN else {}
            mod.gravar_resultados(ex, {}, {"linhas_reproducao": [{"modelo": m, "fold": k}]}, ext)
            ex.finalizar()
    agg = np.vstack([reps[k] for k in range(5)]).mean(axis=0)
    l, u = bs.percentile_ci(agg)
    p["reproducao"]["esperado"]["agregado_eer_cnn_thousand"] = [float(np.mean(list(pts.values()))), l, u]
    exc = comum.Execucao(cfg, mod.MODULO, parametros=p, rascunho=tmp_path / "rasc")
    linhas = mod.tabela_reproducao(mod.Consolidacao(exc, p, [0, 1, 2, 3, 4]))
    assert len(linhas) == 7 and sum("C4: " in c["nome"] for c in exc.controles) == 3
    p["reproducao"]["esperado"]["agregado_eer_cnn_thousand"][1] = l + 1e-9
    exc = comum.Execucao(cfg, mod.MODULO, parametros=p, rascunho=tmp_path / "rasc")
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="IC do EER agregado"):
        mod.tabela_reproducao(mod.Consolidacao(exc, p, [0, 1, 2, 3, 4]))
    c = mod.Consolidacao(comum.Execucao(cfg, mod.MODULO, parametros=p, rascunho=tmp_path / "rasc"), p, [0])
    mod.tabela_reproducao(c)
    assert c.nao_conferidos == ["C4 (IC do EER agregado da CNN): não conferido, folds incompletos"]
