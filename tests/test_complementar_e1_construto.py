"""Testes do bloco C07 (``irisauth.experiments.complementar.e1_construto``).

Cada teste confere uma definição da especificação
(``docs/registros/plano_analises_complementares_20261119/C07_e1_construto.md``) num caso cujo resultado se sabe de
antemão, ou um controle de regressão (inclusive que uma divergência para a execução). Tudo com dados FABRICADOS em
pastas temporárias: um mini-projeto com cinco folds de 8 indivíduos (10 quadros por olho), embeddings sintéticos (o
cosseno do projeto calcula os escores de A e da ResNet50), iris codes sintéticos (o casador real do projeto calcula
os escores de B) e os arquivos "publicados" do E1 gerados com as mesmas funções de ``irisauth.metrics``. Nenhum
dado real é lido.
"""
from __future__ import annotations

import copy
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import rankdata, spearmanr

from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.complementar import comum, e1_construto as mod, validacao_b
from irisauth.metrics import biometric as bio
from irisauth.metrics import bootstrap as bs
from irisauth.models import scoring

REPO = Path(__file__).resolve().parents[1]
N_FOLDS = 5
S_TESTE = 8           # indivíduos de teste por fold: 160 imagens, 11.200 impostores (5.600 de cada lado)
S_VAL = 4             # indivíduos de validação por fold
Q = 10                # quadros por olho
N_BOOT = 40
SHAPE = (4, 32, 1, 2)  # iris code sintético (256 bits)
DIM = 16
SEMENTE = 20261215


def _ids(sids, base="thousand", prefixo="S5", q=Q):
    return [f"{base}/{s}/{olho}/{prefixo}{s}{olho}{i:02d}" for s in sids for olho in ("L", "R") for i in range(q)]


def _secao_real() -> dict:
    data = yaml.safe_load((REPO / "configs" / "complementar.yaml").read_text(encoding="utf-8"))
    return copy.deepcopy(data["e1_construto"])


# ============================================================================
# Definições 1 a 5
# ============================================================================

def test_definicao_1_imagens_quadros_e_folds(tmp_path):
    ids = _ids(["007", "012"], q=3)
    im = mod.imagens_do_fold(ids, ["007", "012"])
    assert im["indice"].tolist() == [0] * 6 + [1] * 6
    assert im["olho"].tolist() == ["L"] * 3 + ["R"] * 3 + ["L"] * 3 + ["R"] * 3
    assert im["quadro"].tolist() == [0, 1, 2] * 4
    assert mod.conferir_imagens_por_olho(im["indice"], im["olho"], im["quadro"], 2, 3)
    assert not mod.conferir_imagens_por_olho(im["indice"], im["olho"], im["quadro"], 2, 4)
    quadro_ruim = im["quadro"].copy()
    quadro_ruim[1] = 2                                    # quadro repetido num olho
    assert not mod.conferir_imagens_por_olho(im["indice"], im["olho"], quadro_ruim, 2, 3)
    with pytest.raises(comum.ErroComplementar, match="ordem crescente"):
        mod.imagens_do_fold(ids, ["012", "007"])
    with pytest.raises(comum.ErroComplementar, match="não está em subjects"):
        mod.imagens_do_fold(ids, ["007", "013"])
    assert comum.rotulo_fold(0) == "Fold 1"


def test_definicao_2_pares_de_olhos_opostos():
    sids = ["001", "002"]
    ids = _ids(sids, q=3)
    im = mod.imagens_do_fold(ids, sids)
    conteudo = [f"h{i}" for i in range(len(ids))]
    conteudo[7] = "igual"                # L01 do indivíduo 002 (posição 7) ...
    conteudo[10] = "igual"               # ... e R01 do indivíduo 002 (posição 10): par excluído
    ps, n_excl = mod.pares_olhos_opostos(ids, sids, im, conteudo, "olhos_opostos_fold0")
    assert n_excl == 1 and ps.n_pairs == 2 * 9 - 1
    assert ps.name == "olhos_opostos_fold0" and np.all(ps.label == 1)
    assert np.all(ps.idx_a < ps.idx_b)
    olho = np.asarray(im["olho"])
    assert np.all(olho[ps.idx_a] == "L") and np.all(olho[ps.idx_b] == "R")
    assert np.array_equal(ps.subj_a, ps.subj_b) and np.array_equal(ps.subj_a, im["indice"][ps.idx_a])
    # Ordem: indivíduo, imagem esquerda, imagem direita (todas as combinações L × R do indivíduo 001 primeiro).
    assert list(zip(ps.idx_a[:4].tolist(), ps.idx_b[:4].tolist())) == [(0, 3), (0, 4), (0, 5), (1, 3)]
    assert (7, 10) not in set(zip(ps.idx_a.tolist(), ps.idx_b.tolist()))
    assert np.array_equal(ps.image_ids, np.asarray(ids)) and list(ps.subjects) == sids


def test_definicoes_3_e_4_lados_e_genuinos_em_comum():
    olho = np.array(["L", "L", "R", "R"])
    idx_a = np.array([0, 0, 0, 1, 2])
    idx_b = np.array([1, 2, 3, 3, 3])
    label = np.array([1, 0, 0, 0, 1])
    assert mod.lado_dos_impostores(idx_a, idx_b, label, olho).tolist() == [False, False, False]
    olho2 = np.array(["L", "L", "L", "R"])
    assert mod.lado_dos_impostores(idx_a, idx_b, label, olho2).tolist() == [True, False, False]
    sb = np.array([0.7, np.nan, 0.5, 0.4, np.nan], dtype=np.float32)
    assert mod.genuinos_em_comum(label, sb).tolist() == [True, False, False, False, False]


def test_definicao_5_cosseno_e_casador_de_b(tmp_path):
    rng = np.random.default_rng(1)
    sids = ["001", "002"]
    ids = _ids(sids, q=3)
    E = rng.normal(size=(len(ids), DIM)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    im = mod.imagens_do_fold(ids, sids)
    ps, _ = mod.pares_olhos_opostos(ids, sids, im, [f"h{i}" for i in range(len(ids))], "x")
    # A volta float32 -> float64 -> float32 é exata: o cosseno é o mesmo de cosine_pair_scores nos float32.
    s64 = mod.escores_cosseno(E.astype(np.float64), ids, ps)
    assert mod.iguais_bit_a_bit(s64, scoring.cosine_pair_scores(E, ids, ps))
    np.testing.assert_allclose(s64, np.sum(E[ps.idx_a] * E[ps.idx_b], axis=1), atol=1e-6)
    # B: a mesma chamada de compute_scores; o resultado não depende de threads, chunk nem block.
    from irisauth.baseline import hamming
    from irisauth.baseline.codes import IrisCodes

    ok = np.ones(len(ids), dtype=bool)
    ok[4] = False
    n_bytes = int(np.prod(SHAPE)) // 8
    codes = IrisCodes(path=tmp_path / "c.npz", image_ids=np.asarray(ids), ok=ok,
                      iris_codes=rng.integers(0, 256, (len(ids), n_bytes), dtype=np.uint8),
                      mask_codes=np.full((len(ids), n_bytes), 255, dtype=np.uint8), code_shape=SHAPE,
                      error=np.full(len(ids), ""), error_type=np.full(len(ids), ""), error_stage=np.full(len(ids), ""),
                      error_kind=np.full(len(ids), ""), extract_ms=np.zeros(len(ids)))
    params = hamming.MatcherParams()
    a = mod.escores_hamming(codes, ps, params, chunk=4096, threads=4, block=128)
    b = mod.escores_hamming(codes, ps, params, chunk=3, threads=1, block=2)
    rows = ps.align(codes.image_ids)
    c = hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape, rows[ps.idx_a],
                            rows[ps.idx_b], params=params)
    assert mod.iguais_bit_a_bit(a, b) and mod.iguais_bit_a_bit(a, c)
    assert np.isnan(a[(ps.idx_a == 4) | (ps.idx_b == 4)]).all() and np.isfinite(a[(ps.idx_a != 4) & (ps.idx_b != 4)]).all()
    x = a.copy()
    x[np.flatnonzero(np.isfinite(x))[0]] = np.nextafter(x[np.isfinite(x)][0], np.float32(2))
    assert not mod.iguais_bit_a_bit(a, x)


# ============================================================================
# Definições 7 e 8
# ============================================================================

def test_definicao_7_limiares_nas_tres_origens():
    rng = np.random.default_rng(7)
    gv = rng.normal(0.8, 0.1, 300)
    iv = rng.normal(0.4, 0.1, 5000)
    iv[:400] = np.nan
    lb = mod.limiares_validacao_b(gv, iv, [0.01, 0.001], "art.npz")
    assert [l.nome for l in lb] == ["eer", "fmr_0.01", "fmr_0.001"] and all(l.origem == mod.VAL_CALCULADO for l in lb)
    assert lb[0].valor == bio.eer_with_threshold(gv, iv, nan_policy="omit")[1]
    finitos = iv[np.isfinite(iv)]
    for l, alvo in zip(lb[1:], (0.01, 0.001)):
        assert l.valor == scoring.impostor_threshold_at_fmr(finitos, alvo)
        k = math.floor(alvo * finitos.size + 1e-9)
        assert int(np.sum(finitos >= l.valor)) <= k
        assert (l.fmr, l.fnmr) == bio.rates_at_threshold(gv, iv, l.valor, "omit")
    assert lb[0].n_impostores == finitos.size and lb[0].politica_nan == "omit" and lb[0].com_ic
    mm = {"thresholds": {"eer": 0.5, "fmr_0.01": 0.6, "fmr_0.001": 0.7}, "nan_policy": "reject",
          "threshold_details": {c: {"fmr": 0.01 * i, "fnmr": 0.02 * i} for i, c in enumerate(["eer", "fmr_0.01", "fmr_0.001"])}}
    lg = mod.limiares_gravados("cnn", mm, "model_meta.json", ["eer", "fmr_0.01", "fmr_0.001"], 10, 20)
    assert [(l.valor, l.fmr, l.fnmr, l.origem) for l in lg] == [(0.5, 0.0, 0.0, mod.VAL_GRAVADO),
                                                                (0.6, 0.01, 0.02, mod.VAL_GRAVADO),
                                                                (0.7, 0.02, 0.04, mod.VAL_GRAVADO)]
    gt, it = rng.normal(0.8, 0.1, 300), rng.normal(0.4, 0.1, 20000)
    lr = mod.limiares_recalibrados("cnn", gt, it, "reject", [0.01, 0.001, 0.0001], True, "s.npz")
    assert [l.nome for l in lr] == ["eer", "fmr_0.01", "fmr_0.001", "fmr_0.0001"] and not any(l.com_ic for l in lr)
    assert lr[0].valor == bio.eer_with_threshold(gt, it, nan_policy="reject")[1]
    for l, alvo in zip(lr[1:], (0.01, 0.001, 0.0001)):
        r = bio.threshold_at_fmr(gt, it, alvo, "reject")
        assert (l.valor, l.fmr, l.fnmr) == (r["threshold"], r["fmr"], r["fnmr"])


def test_definicao_8_indice_de_par_e_pesos():
    S = 6
    ta, tb = np.triu_indices(S, 1)
    assert np.array_equal(mod.indice_par(ta, tb, S), np.arange(ta.size))
    M = np.array([[2, 0, 1, 3, 0, 0], [1, 1, 1, 1, 1, 1]])
    W = mod.pesos_de_pares(M)
    assert W.shape == (2, 15) and W[0, mod.indice_par(np.array([0]), np.array([3]), S)[0]] == 6
    assert W[1].tolist() == [1.0] * 15
    with pytest.raises(ValueError):
        mod.indice_par(np.array([2]), np.array([2]), S)


@pytest.mark.parametrize("deslocamento", [0.0, 0.55])
def test_definicao_8_somas_iguais_a_replicar_os_individuos(deslocamento):
    """Médias, desvios e frações com pesos m[s] e m[s]·m[t] = os mesmos números com os pares replicados."""
    rng = np.random.default_rng(8)
    S = 7
    M = bs.draw_multiplicities(S, 5, 3)
    # pares de um mesmo indivíduo (peso m[s]), com um sem escore
    u = rng.integers(0, S, 60)
    x = deslocamento + rng.normal(0, 0.02 if deslocamento else 0.3, 60)
    x[5] = np.nan
    # impostores entre indivíduos (peso m[s]·m[t])
    a = rng.integers(0, S, 400)
    b = (a + rng.integers(1, S, 400)) % S
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    xi = deslocamento + rng.normal(0, 0.02 if deslocamento else 0.3, 400)
    t = deslocamento + 0.1
    s1 = mod.somas(u, x, S, [t])
    s2 = mod.somas(mod.indice_par(lo, hi, S), xi, S * (S - 1) // 2, [t])
    p1 = mod.ponderar(s1, M)
    p2 = mod.ponderar(s2, mod.pesos_de_pares(M))
    for r in range(M.shape[0]):
        for grupo, vals, w, p in (("ind", x, M[r, u], p1), ("imp", xi, M[r, lo] * M[r, hi], p2)):
            fin = np.isfinite(vals)
            rep = np.repeat(vals[fin], w[fin].astype(int))
            assert mod.media(p)[r] == pytest.approx(rep.mean(), abs=1e-13)
            assert mod.desvio(p)[r] == pytest.approx(rep.std(ddof=1), abs=1e-13)
            assert mod.fracao(p, 0)[r] == pytest.approx(np.mean(rep >= t), abs=1e-15)
            assert p.N[r] == rep.size
    # Com w = 1: a média e o desvio de score_distribution (ddof = 1), só com escores finitos.
    from irisauth.experiments.e1_analysis import score_distribution

    um = mod.ponderar(s1, np.ones((1, S)))
    sd = score_distribution(x, xi)
    assert um.N[0] == sd["genuine_n"] and mod.media(um)[0] == pytest.approx(sd["genuine_mean"], abs=1e-14)
    assert mod.desvio(um)[0] == pytest.approx(sd["genuine_std"], abs=1e-14)
    # Grupo vazio e grupo de um par: indefinidos.
    vazio = mod.ponderar(mod.somas(np.array([], dtype=int), np.array([]), S, [0.5]), np.ones((1, S)))
    assert np.isnan(mod.media(vazio)[0]) and np.isnan(mod.desvio(vazio)[0]) and np.isnan(mod.fracao(vazio, 0)[0])
    um_par = mod.ponderar(mod.somas(np.array([0]), np.array([0.3]), S), np.ones((1, S)))
    assert mod.media(um_par)[0] == pytest.approx(0.3) and np.isnan(mod.desvio(um_par)[0])


# ============================================================================
# Definições 9 a 13
# ============================================================================

def _pond(valores_por_unidade, limiares, n_unidades):
    u = np.concatenate([[i] * len(v) for i, v in enumerate(valores_por_unidade)]).astype(int)
    x = np.concatenate([np.asarray(v, dtype=float) for v in valores_por_unidade])
    s = mod.somas(u, x, n_unidades, limiares)
    return s, mod.ponderar(s, np.ones((1, n_unidades)))


def test_definicao_9_sonda_caso_conhecido():
    # olhos opostos: indivíduo 0 com {0.6, 0.2}, indivíduo 1 com {0.4}; impostores: {0.1, 0.3} e {0.5}.
    s_lr, lr = _pond([[0.6, 0.2], [0.4]], [0.35, 0.9], 2)
    s_io, io = _pond([[0.1, 0.3], [0.5]], [0.35, 0.9], 3)
    st = mod.estatisticas_sonda(lr, io)
    assert st["media_lr"][0] == pytest.approx(0.4) and st["media_imp_opostos"][0] == pytest.approx(0.3)
    assert st["dp_lr"][0] == pytest.approx(0.2) and st["dp_imp_opostos"][0] == pytest.approx(0.2)
    assert st["diferenca_medias"][0] == pytest.approx(0.1)
    assert st["dprime"][0] == pytest.approx(0.1 / 0.2)                     # com sinal
    st_inv = mod.estatisticas_sonda(io, lr)
    assert st_inv["dprime"][0] == pytest.approx(-0.5)
    li = mod.estatisticas_sonda_limiar(lr, io, 0)
    assert li["aceitos_lr"][0] == pytest.approx(2 / 3) and li["fmr_imp_opostos"][0] == pytest.approx(1 / 3)
    assert li["diferenca_aceitos"][0] == pytest.approx(1 / 3) and li["razao_aceitos"][0] == pytest.approx(2.0)
    li2 = mod.estatisticas_sonda_limiar(lr, io, 1)                          # ninguém aceito: razão indefinida
    assert li2["aceitos_lr"][0] == 0 and np.isnan(li2["razao_aceitos"][0])
    sup = mod.suporte_sonda(s_lr, s_io, 0)
    assert sup == {"n_lr_aceitos": 2.0, "n_individuos_com_lr_aceito": 2.0, "n_fa_imp_opostos": 1.0,
                   "n_pares_individuos_com_fa_opostos": 1.0}
    # AUC: P(lr > imp), empate 1/2: (0.6 > 3) + (0.2 > 1) + (0.4 > 2) = 6 de 9.
    assert bio.auc([0.6, 0.2, 0.4], [0.1, 0.3, 0.5], "reject") == pytest.approx(6 / 9)


def test_definicao_10_impostores_por_lado_caso_conhecido():
    _, m = _pond([[0.9, 0.1, 0.8, 0.2]], [0.5, 0.95], 1)      # mesmo lado: 2 de 4 aceitos em 0,5
    _, o = _pond([[0.6, 0.1, 0.2, 0.3, 0.1, 0.0]], [0.5, 0.95], 1)  # lados opostos: 1 de 6
    st = mod.estatisticas_por_lado(m, o)
    assert st["proporcao_mesmo_lado"][0] == pytest.approx(0.4)
    assert st["media_mesmo"][0] == pytest.approx(0.5) and st["media_oposto"][0] == pytest.approx(1.3 / 6)
    li = mod.estatisticas_por_lado_limiar(m, o, 0)
    assert li["fmr_mesmo"][0] == 0.5 and li["fmr_oposto"][0] == pytest.approx(1 / 6)
    assert li["fmr_todos"][0] == pytest.approx(3 / 10) and li["diferenca_fmr"][0] == pytest.approx(0.5 - 1 / 6)
    assert li["razao_fmr"][0] == pytest.approx(3.0) and li["fracao_fa_mesmo_lado"][0] == pytest.approx(2 / 3)
    li2 = mod.estatisticas_por_lado_limiar(m, o, 1)          # nenhum falso aceite: razão e fração indefinidas
    assert np.isnan(li2["razao_fmr"][0]) and np.isnan(li2["fracao_fa_mesmo_lado"][0]) and li2["fmr_todos"][0] == 0


def test_definicao_11_concentracao():
    fa_m = np.array([5, 0, 3, 0, 1, 0], dtype=float)
    fa_o = np.array([1, 0, 0, 2, 0, 0], dtype=float)
    comp = np.array([9, 9, 9, 9, 9, 0])
    c = mod.concentracao(fa_m, fa_o, comp, 10, top_n=2, cobertura=0.5)
    assert (c["n_fa"], c["n_fa_mesmo_lado"], c["n_fa_lado_oposto"]) == (12, 9, 3)
    assert (c["n_pares_individuos"], c["n_pares_individuos_comparaveis"]) == (10, 5)
    assert (c["n_pares_com_fa"], c["n_pares_com_fa_mesmo_lado"], c["n_pares_com_fa_lado_oposto"]) == (4, 3, 2)
    assert c["fracao_top10"] == pytest.approx((6 + 3) / 12)           # as 2 maiores contagens: 6 e 3
    assert c["n_pares_50pct"] == 1                                    # 6 >= 0,5·12
    c2 = mod.concentracao(np.array([2, 2, 2.0]), np.zeros(3), np.ones(3), 3, top_n=10, cobertura=0.5)
    assert c2["fracao_top10"] == 1.0 and c2["n_pares_50pct"] == 2      # empates não mudam a soma; 2+2 >= 3
    c3 = mod.concentracao(np.zeros(3), np.zeros(3), np.ones(3), 3)
    assert c3["n_fa"] == 0 and math.isnan(c3["fracao_top10"]) and math.isnan(c3["n_pares_50pct"])


def test_definicao_12_contraste_e_media_agrupada():
    assert mod.distancia_de_quadro(np.array([0, 9, 3]), np.array([1, 0, 3])).tolist() == [1, 9, 0]
    # Perto: indivíduo 0 com {0.5, 0.5, 0.5}, indivíduo 1 com {0.1}: média agrupada 0.4 (a média das médias seria 0.3).
    _, perto = _pond([[0.5, 0.5, 0.5], [0.1]], [], 2)
    _, longe = _pond([[0.2], [0.2]], [], 2)
    st = mod.estatisticas_quadro(perto, longe, np.array([0.5]))
    assert st["contraste_proximidade"][0] == pytest.approx(0.2)
    assert st["contraste_relativo"][0] == pytest.approx(0.4)
    assert np.isnan(mod.estatisticas_quadro(perto, longe, np.array([0.0]))["contraste_relativo"][0])


def test_definicao_13_dimensionalidade():
    rng = np.random.default_rng(13)
    X = rng.normal(size=(4000, 4)) * np.array([2.0, 1.0, 1.0, 0.0])    # autovalores ≈ 4, 1, 1, 0
    d = mod.dimensionalidade(X, (0.90, 0.99))
    lam = d["autovalores"]
    assert np.all(np.diff(lam) <= 0) and lam[-1] == 0.0
    esperado = np.sort(np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False)), 0, None))[::-1]
    np.testing.assert_allclose(lam, esperado)
    assert d["razao_participacao"] == pytest.approx(lam.sum() ** 2 / np.sum(lam ** 2))
    assert d["razao_participacao"] == pytest.approx(36 / 18, rel=0.05)
    assert d["k90"] == 3 and d["k99"] == 3 and d["fracao_lambda1"] == pytest.approx(lam[0] / lam.sum())
    assert d["menor_autovalor_antes_do_corte"] <= 1e-12 and d["n_imagens"] == 4000 and d["dimensao_nominal"] == 4
    assert d["fracao_acumulada"][-1] == pytest.approx(1.0)
    iso = mod.dimensionalidade(rng.normal(size=(20000, 8)))
    assert iso["razao_participacao"] == pytest.approx(8, rel=0.01) and iso["k99"] == 8


# ============================================================================
# Definições 14 a 17 e leitura prevista
# ============================================================================

def test_definicao_14_spearman_postos_ponderados_e_rotulos():
    rng = np.random.default_rng(14)
    x = np.round(rng.normal(size=300), 1)          # com empates
    y = 0.5 * x + rng.normal(size=300)
    assert mod.spearman(x, y) == pytest.approx(spearmanr(x, y)[0], abs=1e-13)
    g = rng.integers(0, 12, 300)
    M = bs.draw_multiplicities(12, 4, 9)
    W = M[:, g].astype(float)
    R = mod.postos_ponderados(x, W)
    assert np.array_equal(mod.postos_ponderados(x, np.ones((1, x.size)))[0], rankdata(x, method="average"))
    reps = mod.spearman_replicas(x, y, g, M)
    for r in range(4):
        w = M[r, g]
        xr, yr = np.repeat(x, w), np.repeat(y, w)
        # O posto de cada item no conjunto replicado é o posto médio ponderado.
        np.testing.assert_allclose(np.repeat(R[r], w), rankdata(xr, method="average"))
        assert reps[r] == pytest.approx(np.corrcoef(rankdata(xr), rankdata(yr))[0, 1], abs=1e-12)
    assert np.isnan(mod.spearman_replicas(np.ones(5), np.arange(5.0), np.zeros(5, int), np.ones((1, 1)))[0])
    limites, rotulos = (0.10, 0.30, 0.50), ("praticamente nula", "fraca", "moderada", "forte")
    for rho, rot in ((0.0999, "praticamente nula"), (0.10, "fraca"), (-0.2999, "fraca"), (0.30, "moderada"),
                     (-0.5, "forte"), (1.0, "forte")):
        assert mod.rotulo_magnitude(rho, limites, rotulos) == rot
    assert mod.rotulo_magnitude(float("nan")) == ""


def test_definicao_15_agregado_entre_folds():
    rng = np.random.default_rng(15)
    sementes = {k: 100 + k for k in range(N_FOLDS)}
    por_fold = {}
    for k in range(N_FOLDS):
        por_fold[k] = [
            {"fold": k, "sistema": "cnn", "grandeza": "media_lr", "limiar_valor": 0.1 * k, "n_pares": 10 + k,
             "_v": mod.Valor(0.1 * k, rng.normal(0.1 * k, 0.01, 30))},
            {"fold": k, "sistema": "cnn", "grandeza": "n_lr_aceitos", "limiar_valor": 0.1 * k, "n_pares": 10 + k,
             "_v": mod.Valor(float(k + 1))},
            {"fold": k, "sistema": "cnn", "grandeza": "razao", "limiar_valor": None, "n_pares": 1,
             "_v": mod.Valor(float("nan") if k == 3 else 1.0, np.full(30, 1.0) if k != 2 else np.r_[np.nan, np.ones(29)])},
        ]
    ag = mod.agregar_linhas(por_fold, ("sistema", "grandeza"), sementes, 6, 0.95, N_FOLDS,
                            contagem=lambda r: r["grandeza"].startswith("n_"), colunas_contagem=("n_pares",))
    m = next(r for r in ag if r["grandeza"] == "media_lr")
    assert m["escopo"] == mod.ESCOPO_MEDIA and m["fold"] is None and m["limiar_valor"] is None
    assert m["_v"].estimativa == pytest.approx(np.mean([0.1 * k for k in range(N_FOLDS)]))
    np.testing.assert_allclose(m["_v"].amostras, np.mean([r[0]["_v"].amostras for r in por_fold.values()], axis=0))
    assert m["n_pares"] == 12.0
    ci = mod.campos_ic(m["_v"], 0.95)
    assert (ci["ic_inf"], ci["ic_sup"]) == bs.percentile_ci(m["_v"].amostras, 0.95) and ci["n_replicas_validas"] == 30
    cont = [r for r in ag if r["grandeza"] == "n_lr_aceitos"]
    assert [r["escopo"] for r in cont] == [mod.ESCOPO_MEDIA, mod.ESCOPO_MIN, mod.ESCOPO_MAX]
    assert [r["_v"].estimativa for r in cont] == [3.0, 1.0, 5.0] and [r["n_pares"] for r in cont] == [12.0, 10.0, 14.0]
    assert all(r["_v"].amostras is None for r in cont)
    raz = next(r for r in ag if r["grandeza"] == "razao")
    assert math.isnan(raz["_v"].estimativa)                     # indefinida num fold, indefinida na média
    c = mod.campos_ic(raz["_v"], 0.95)
    assert c["ic_inf"] is None and c["n_replicas_validas"] == 29  # réplica indefinida: sem IC
    # Sem semente distinta por fold, aggregate_folds recusa o agregado.
    with pytest.raises(ValueError, match="mesma semente"):
        mod.agregar_linhas(por_fold, ("sistema", "grandeza"), {k: 1 for k in range(N_FOLDS)}, 6, 0.95, N_FOLDS)
    largo = mod.agregar_largo({k: [{"sistema": "cnn", "limiar_valor": 1.0, "n_fa": float(k), "fracao_top10": 0.5}]
                               for k in range(N_FOLDS)}, ("sistema",), ("n_fa", "fracao_top10"))
    assert [(r["escopo"], r["n_fa"]) for r in largo] == [(mod.ESCOPO_MEDIA, 2.0), (mod.ESCOPO_MIN, 0.0),
                                                        (mod.ESCOPO_MAX, 4.0)]
    assert all(r["limiar_valor"] is None for r in largo)


def test_definicao_16_unidades_e_arredondamento():
    assert mod.fmt_taxa(0.012345) == "1,23%" and mod.fmt_taxa(0.00095) == "0,095%"
    assert mod.fmt_taxa(0.0011, ref=0.00095) == "0,110%"                 # casas decididas pela estimativa pontual
    linha = {"estimativa": 0.0009, "ic_inf": 0.0005, "ic_sup": 0.0013, "n_replicas_validas": 1000}
    assert mod.com_ic(linha, mod.fmt_taxa, taxa=True) == "0,090% [0,050%; 0,130%]"
    assert mod.fmt_pp(0.01234) == "1,23" and mod.fmt3(0.83456) == "0,835" and mod.fmt1(21.84) == "21,8"
    assert mod.fmt_int(19900) == "19.900" and mod.fmt_int(7960.4) == "7.960"
    assert mod.fmt_alvo(0.01) == "1%" and mod.fmt_alvo(0.001) == "0,1%" and mod.fmt_alvo(0.0001) == "0,01%"
    assert mod.nome_limiar("eer") == "de EER" and mod.nome_limiar("fmr_0.001") == "de FMR de 0,1%"
    sem = {"estimativa": 0.5, "ic_inf": None, "ic_sup": None, "n_replicas_validas": 990, "n_replicas": 1000}
    assert mod.com_ic(sem, mod.fmt3) == "0,500 (sem IC: 10 réplicas indefinidas)"
    assert mod.com_ic(dict(sem, n_replicas_validas=1000), mod.fmt3) == "0,500 (sem IC)"   # sem IC por regra
    # campos_ic: uma réplica indefinida tira o IC; n_replicas_validas é gravado.
    c = mod.campos_ic(mod.Valor(0.5, np.r_[np.nan, np.linspace(0.4, 0.6, 9)]), 0.95)
    assert c["ic_inf"] is None and c["n_replicas_validas"] == 9 and c["n_replicas"] == 10
    c = mod.campos_ic(mod.Valor(0.5, np.linspace(0.4, 0.6, 10)), 0.95)
    assert (c["ic_inf"], c["ic_sup"]) == bs.percentile_ci(np.linspace(0.4, 0.6, 10), 0.95)


def test_definicao_17_linhas_do_protocolo_paragrafo_e_vocabulario():
    params = _secao_real()
    texto = "\n".join(["x"] * 99 + ["Uma imagem 640×480 vira 150×112 e ocupa as linhas 19 a 130 do quadro; ..."])
    linhas = mod.linhas_do_protocolo(texto)
    assert linhas[356] == (100, True) and linhas[71] == (71, False)
    assert mod.linhas_do_protocolo(None)[1664] == (1664, False)
    p = mod.paragrafo_ameaca(linhas, (164, True), ["Frase 1.", "Frase 2."])
    assert "linha 100)" in p and "150×112" in p and "4,27 vezes" in p and "entre 30 e 48" in p
    assert "linha 71 da versão de 19/11/2026" not in p and "Frase 1. Frase 2." in p
    assert p.endswith(mod.FRASE_FINAL_AMEACA) and "linhas 163 a 165" in p
    mod.conferir_vocabulario(p, params)                     # a frase fixa com "só" é liberada
    for ruim in ("A diferença é significativa? não: significativo.", "Isso prova algo.", "uma AUC muito alta",
                 "quase todos", "o sistema usa a íris", "um efeito pequeno", "maior que em B"):
        with pytest.raises(comum.ErroComplementar, match="vocabulário proibido"):
            mod.conferir_vocabulario(ruim, params)
    mod.conferir_vocabulario("grandeza confirmatória; aprovado; `bloco_apenas.py`", params)


def _l(est, lo, hi, n=1000):
    return {"estimativa": est, "ic_inf": lo, "ic_sup": hi, "n_replicas_validas": n}


def test_leitura_prevista_frases():
    params = _secao_real()
    f = mod.frase_sonda_auc("cnn", _l(0.83, 0.81, 0.85), params)
    assert f.startswith("No sistema A, um par de olhos opostos") and "0,830 [0,810; 0,850]" in f and "e1_oclusao" in f
    f = mod.frase_sonda_auc("resnet50", _l(0.96, 0.95, 0.97), params)
    assert f.startswith("Exploratório: No sistema ResNet50")
    f = mod.frase_sonda_auc("openiris", _l(0.55, 0.52, 0.58), params)
    assert "no comparador de textura" in f
    f = mod.frase_sonda_auc("openiris", _l(0.51, 0.49, 0.53), params)
    assert f.startswith("Nesta amostra, o escore de B não distingue") and "hipótese da literatura" in f
    f = mod.frase_sonda_auc("cnn", _l(0.40, 0.35, 0.45), params)
    assert "1 − AUC = 0,600 [0,550; 0,650]" in f
    f = mod.frase_sonda_limiar("cnn", "fmr_0.01", _l(0.08, 0.07, 0.09), _l(0.002, 0.001, 0.003),
                               _l(0.078, 0.068, 0.088), _l(40.0, None, None, 990), params)
    assert "No limiar de FMR de 1% fixado na validação, 8,00% [7,00%; 9,00%] desses pares" in f
    assert "diferença de 7,80 pontos percentuais [6,80; 8,80]" in f and "razão 40,0, sem IC: 10 réplicas sem denominador" in f
    lado = {"diferenca_fmr": _l(0.003, 0.002, 0.004), "fracao_fa_mesmo_lado": _l(0.9, 0.85, 0.95),
            "proporcao_mesmo_lado": _l(0.5, 0.5, 0.5), "fmr_mesmo": _l(0.004, 0.003, 0.005),
            "fmr_oposto": _l(0.0005, 0.0003, 0.0007)}
    f = mod.frase_lado("cnn", "eer", lado, params)
    assert f.endswith("Nesta amostra, os falsos aceites de A dependem do lado do olho.") and "que são 50,00%" in f
    lado["diferenca_fmr"] = _l(0.0001, -0.0001, 0.0003)
    assert "não se distingue da FMR em lados opostos" in mod.frase_lado("openiris", "eer", lado, params)
    lado["diferenca_fmr"] = _l(-0.003, -0.004, -0.002)
    assert mod.frase_lado("cnn", "eer", lado, params).endswith("com FMR menor no mesmo lado.")
    # Regra 5: r só aparece quando o IC da diferença de médias está inteiro acima de 0.
    c, r = _l(0.03, 0.02, 0.04), _l(0.12, 0.08, 0.16)
    assert "do excesso" in mod.frase_quadro("cnn", c, r, _l(0.25, 0.2, 0.3), params)
    assert "do excesso" not in mod.frase_quadro("cnn", c, r, _l(0.01, -0.01, 0.03), params)
    assert "não varia" in mod.frase_quadro("cnn", _l(0.0, -0.01, 0.01), r, _l(0.25, 0.2, 0.3), params)
    assert "é menor entre quadros" in mod.frase_quadro("openiris", _l(-0.03, -0.04, -0.02), None, None, params)
    for ic, fim in (((0.2, 0.4), "positiva."), ((-0.4, -0.2), "negativa."), ((-0.1, 0.1), "nesta amostra.")):
        linha = {"rho_spearman": 0.3, "ic_inf": ic[0], "ic_sup": ic[1], "n_replicas_validas": 1000, "magnitude": "moderada"}
        assert mod.frase_associacao("s_cnn", "dif_sharpness", linha).endswith(fim)
    # Sem IC (casos que as regras 2, 5 e 6 não cobrem): só os números, sem a leitura do caso "contém 0".
    lado["diferenca_fmr"] = {"estimativa": 0.003, "ic_inf": None, "ic_sup": None}
    f = mod.frase_lado("cnn", "eer", lado, params)
    assert "não se distingue" not in f and "dependem do lado" not in f and "(sem IC)" in f
    f = mod.frase_quadro("cnn", {"estimativa": 0.03, "ic_inf": None, "ic_sup": None}, r, _l(0.25, 0.2, 0.3), params)
    assert "não varia" not in f and "maior" not in f and "(sem IC)" in f
    linha = {"rho_spearman": 0.3, "ic_inf": None, "ic_sup": None, "n_replicas_validas": 990, "n_replicas": 1000,
             "magnitude": "moderada"}
    f = mod.frase_associacao("s_cnn", "dif_sharpness", linha)
    assert "distinguível" not in f and "positiva" not in f and "sem IC: 10 réplicas indefinidas" in f
    assert "não existem para as imagens sem template" in mod.FRASE_ASSOC_LEMBRETE
    med = {"n_fa": 796.0, "n_pares_com_fa": 120.0, "fracao_top10": 0.4}
    mi = {"n_fa": 790.0, "n_pares_com_fa": 106.0, "fracao_top10": 0.33}
    ma = {"n_fa": 800.0, "n_pares_com_fa": 139.0, "fracao_top10": 0.55}
    f = mod.frase_concentracao("cnn", 0.0001, med, mi, ma, params, "média dos folds")
    assert "para FMR de 0,01%, os 796 falsos aceites de A (média dos folds; de 790 a 800) vêm de 120 (de 106 a 139) dos " \
           "19.900 pares" in f and "somam 40,00% deles (de 33,00% a 55,00%)" in f


def test_folds_so_com_rascunho(tmp_path):
    cfg = _config_minima(tmp_path)
    params = _secao_real()
    with pytest.raises(comum.ErroComplementar, match="--folds só é aceito com --rascunho"):
        mod.resolver_folds(params, cfg, [0], rascunho=False)
    assert mod.resolver_folds(params, cfg, None, rascunho=False) == [0, 1, 2, 3, 4]
    assert mod.resolver_folds(params, cfg, [3, 0, 3], rascunho=True) == [0, 3]


# ============================================================================
# Ponta a ponta no mini-projeto fabricado
# ============================================================================

def _arvore(raiz: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in raiz.rglob("*") if p.is_file()}


def test_ponta_a_ponta_controles_passam_e_saidas_ficam_na_pasta_do_bloco(projeto):
    raiz, cfg_path = projeto["raiz"], projeto["config"]
    antes = _arvore(raiz)
    rasc = raiz / "fora" / "rasc1"
    assert mod.main(["--config", str(cfg_path), "--rascunho", str(rasc)]) == 0
    saida = rasc / "e1_construto"
    depois = _arvore(raiz)
    novos = sorted(set(depois) - set(antes))
    assert novos and all(Path(p).is_relative_to(saida) for p in novos)      # nada gravado fora da pasta do bloco
    assert all(depois[p] == antes[p] for p in antes)                         # nada alterado fora dela
    proc = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is True and proc["oficial"] is False
    assert proc["controles_de_regressao"] and all(c["ok"] for c in proc["controles_de_regressao"])
    nomes = {c["nome"].split(" ")[0].rstrip(":") for c in proc["controles_de_regressao"]}
    assert {f"C{i}" for i in range(1, 8)} <= nomes and "C8" not in nomes
    params = proc["parametros"]
    for chave, nome in params["saidas"].items():
        assert (saida / nome).is_file(), nome
    resumo = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))
    assert comum.ROTULO in resumo["rotulo"] and resumo["conferencia_cruzada_e1_alcance"]["estado"] == "não conferido"
    assert resumo["controles"]["todos_ok"] and len(resumo["artefatos_novos"]) == 2 * N_FOLDS
    # Definição 6: os pares sem escore de cada grupo são gravados (A não tem NaN).
    p0_ = projeto["pares"][0]
    sem = resumo["contagens_por_fold"]["Fold 1"]
    assert sem["sem_escore_openiris"]["genuinos"] == int(np.isnan(projeto["s"]["openiris"][0][p0_.label == 1]).sum())
    assert sem["sem_escore_openiris"]["impostores_mesmo_lado"] + sem["sem_escore_openiris"]["impostores_lados_opostos"] \
        == int(np.isnan(projeto["s"]["openiris"][0][p0_.label == 0]).sum())
    assert all(v == 0 for v in sem["sem_escore_cnn"].values()) and sem["n_lr_excluidos_conteudo_identico"] == 1
    for k in range(N_FOLDS):
        with np.load(saida / "artefatos" / f"scores_openiris_thousand_val_fold{k}.npz") as d:
            meta = json.loads(str(d["meta"]))
            s_val = d["score"]
        ref, _ = validacao_b.calcular_escores(projeto["cfg"], f"thousand_val_fold{k}", progress=False)
        assert meta["fold"] == k and comum.ROTULO in meta["rotulo"] and mod.iguais_bit_a_bit(s_val, ref)
    # Toda tabela leva o rótulo e as colunas da especificação.
    for chave, colunas in mod.COLUNAS.items():
        linhas = comum.linhas_csv(saida / params["saidas"][chave])
        assert linhas and list(linhas[0].keys()) == colunas
        assert all(comum.ROTULO in r["rotulo"] for r in linhas)
    texto = (saida / "relatorio.md").read_text(encoding="utf-8")
    assert comum.ROTULO in texto and "Ameaça de construto" in texto and mod.FRASE_FINAL_AMEACA in texto
    for bloco in ("e2_seguranca", "e1_oclusao", "e1_uso", "e1_alcance", "e1_falhas"):
        assert bloco in texto
    # O corpo escrito pelo bloco (o cabeçalho de comum.py traz o aviso do perfil de fumaça) não tem vocabulário
    # proibido; as duas frases fixas da especificação com "só" estão presentes como estão.
    corpo = texto.split("## O que o bloco calcula", 1)[1]
    fixa_lado = mod.FRASE_LADO_SEMPRE.format(l71="71 da versão de 19/11/2026")
    assert fixa_lado in corpo
    mod.conferir_vocabulario(corpo, params, liberadas=(mod.FRASE_FINAL_AMEACA, fixa_lado))
    with pytest.raises(comum.ErroComplementar):
        mod.conferir_vocabulario(corpo, params)

    # --- definição 2 e artefato dos olhos opostos (Fold 1: um par excluído por conteúdo idêntico)
    with np.load(saida / "artefatos" / "olhos_opostos_fold0.npz") as d:
        art = {c: d[c] for c in d.files}
    assert art["image_id_a"].size == S_TESTE * Q * Q - 1
    assert all(a.split("/")[2] == "L" and b.split("/")[2] == "R" and a.split("/")[1] == b.split("/")[1] == s
               for a, b, s in zip(art["image_id_a"], art["image_id_b"], art["subj"]))
    meta_lr = json.loads(str(art["meta"]))
    assert meta_lr["exclusoes"]["n_excluidos_conteudo_identico"] == 1 and comum.ROTULO in meta_lr["rotulo"]
    emb = projeto["emb"]["cnn"]
    pos = {i: n for n, i in enumerate(projeto["todas"])}
    ia = np.array([pos[i] for i in art["image_id_a"]])
    ib = np.array([pos[i] for i in art["image_id_b"]])
    np.testing.assert_allclose(art["score_cnn"], np.sum(emb[ia] * emb[ib], axis=1), atol=1e-6)

    # --- definição 9 e 10 conferidas por um segundo caminho (funções de irisauth.metrics)
    sonda = comum.linhas_csv(saida / "olhos_opostos.csv")
    p0 = projeto["pares"][0]
    imp = p0.label == 0
    olho = np.array([i.split("/")[2] for i in p0.image_ids])
    oposto = olho[p0.idx_a[imp]] != olho[p0.idx_b[imp]]
    for s in mod.SISTEMAS:
        pol = "omit" if s == "openiris" else "reject"
        x_io = projeto["s"][s][0][imp][oposto]
        auc = next(r for r in sonda if r["escopo"] == "fold" and r["fold"] == "0" and r["sistema"] == s
                   and r["populacao"] == "todos" and r["grandeza"] == "auc")
        assert float(auc["estimativa"]) == pytest.approx(bio.auc(art[f"score_{s}"], x_io, pol), abs=1e-12)
        assert auc["ic_inf"] != "" and int(auc["n_replicas_validas"]) == N_BOOT
        n_sem = next(r for r in sonda if r["escopo"] == "fold" and r["fold"] == "0" and r["sistema"] == s
                     and r["grandeza"] == "media_lr")
        assert float(n_sem["n_pares_lr_sem_escore"]) == float(np.isnan(art[f"score_{s}"]).sum())
        assert float(n_sem["n_imp_opostos"]) == oposto.sum()
    lado = comum.linhas_csv(saida / "impostores_por_lado.csv")
    g_t, i_t = bio.split_scores(projeto["s"]["openiris"][0], p0.label)
    gv, iv = projeto["val_b"][0]
    t_eer = validacao_b.limiares(gv, iv, "omit")["eer"]
    fmr_todos = next(r for r in lado if r["escopo"] == "fold" and r["fold"] == "0" and r["sistema"] == "openiris"
                     and r["limiar_origem"] == "validacao_calculado" and r["limiar_nome"] == "eer"
                     and r["grandeza"] == "fmr_todos")
    assert float(fmr_todos["limiar_valor"]) == t_eer
    assert float(fmr_todos["estimativa"]) == pytest.approx(bio.rates_at_threshold(g_t, i_t, t_eer, "omit")[0], abs=1e-15)
    assert fmr_todos["ic_inf"] != ""
    rec = [r for r in lado if r["limiar_origem"] == "recalibrado_no_teste"]
    assert rec and all(r["ic_inf"] == "" and r["n_replicas_validas"] == "" for r in rec)   # 7(c) sem IC
    # A: os dois lados têm o mesmo número de impostores, e a proporção do mesmo lado é 1/2.
    prop = next(r for r in lado if r["escopo"] == "fold" and r["fold"] == "0" and r["sistema"] == "cnn"
                and r["grandeza"] == "proporcao_mesmo_lado")
    assert float(prop["estimativa"]) == 0.5

    # --- definição 15: a média dos folds é a média dos folds; contagens com mínimo e máximo
    dif = [r for r in sonda if r["sistema"] == "cnn" and r["populacao"] == "todos" and r["grandeza"] == "diferenca_medias"]
    por_fold = [float(r["estimativa"]) for r in dif if r["escopo"] == "fold"]
    media_ = next(r for r in dif if r["escopo"] == "media_dos_folds")
    assert len(por_fold) == N_FOLDS and float(media_["estimativa"]) == pytest.approx(np.mean(por_fold), abs=1e-15)
    assert media_["limiar_valor"] == "" and media_["fold"] == "" and media_["fold_rotulo"] == "Média dos folds"
    escopos = {r["escopo"] for r in sonda if r["grandeza"] == "n_lr_aceitos"}
    assert escopos == {"fold", "media_dos_folds", "minimo_dos_folds", "maximo_dos_folds"}
    assert {r["escopo"] for r in sonda if r["grandeza"] == "auc"} == {"fold", "media_dos_folds"}
    conc = comum.linhas_csv(saida / "concentracao_fa.csv")
    assert {r["escopo"] for r in conc} == {"fold", "media_dos_folds", "minimo_dos_folds", "maximo_dos_folds"}
    assert all(float(r["n_pares_individuos"]) == 28 for r in conc)
    assert all(r["n_fa"] == str(int(float(r["n_fa"]))) for r in conc if r["escopo"] == "fold")   # inteiros por fold
    # Populações: comuns_com_openiris só para cnn e resnet50.
    assert {r["sistema"] for r in sonda if r["populacao"] == "comuns_com_openiris"} == {"cnn", "resnet50"}

    # --- definições 13 e 14
    dim = comum.linhas_csv(saida / "embedding_dim.csv")
    d0 = next(r for r in dim if r["escopo"] == "fold" and r["fold"] == "0" and r["sistema"] == "cnn")
    X = emb[[pos[i] for i in p0.image_ids]].astype(np.float64)
    ref = mod.dimensionalidade(X)
    assert float(d0["razao_participacao"]) == pytest.approx(ref["razao_participacao"]) and d0["n_imagens"] == "160"
    esp = comum.linhas_csv(saida / "embedding_espectro.csv")
    assert len(esp) == N_FOLDS * 2 * DIM
    assoc = comum.linhas_csv(saida / "associacao_genuinos.csv")
    a0 = [r for r in assoc if r["escopo"] == "fold" and r["fold"] == "0"]
    assert len(a0) == 14
    gc = (p0.label == 1) & np.isfinite(projeto["s"]["openiris"][0])
    r_cb = next(r for r in a0 if r["var_x"] == "s_cnn" and r["var_y"] == "s_openiris")
    assert float(r_cb["rho_spearman"]) == pytest.approx(
        spearmanr(projeto["s"]["cnn"][0][gc], projeto["s"]["openiris"][0][gc])[0], abs=1e-12)
    assert int(float(r_cb["n_pares"])) == int(gc.sum()) and r_cb["magnitude"] in ("praticamente nula", "fraca",
                                                                                   "moderada", "forte")
    lim = comum.linhas_csv(saida / "limiares_usados.csv")
    assert len(lim) == N_FOLDS * 3 * (3 + 4)
    assert {r["origem"] for r in lim if r["sistema"] == "openiris"} == {"validacao_calculado", "recalibrado_no_teste"}
    assert (saida / "fig_olhos_opostos.png").stat().st_size > 1000 and (saida / "fig_espectro.png").stat().st_size > 1000

    # --- uma segunda execução encontra os artefatos, confere a identidade e não os sobrescreve
    rasc2 = raiz / "fora" / "rasc2"
    shutil.copytree(saida / "artefatos", rasc2 / "e1_construto" / "artefatos")
    alvo = rasc2 / "e1_construto" / "artefatos" / "olhos_opostos_fold0.npz"
    mtime = alvo.stat().st_mtime_ns
    assert mod.main(["--config", str(cfg_path), "--rascunho", str(rasc2), "--folds", "0"]) == 0
    proc2 = json.loads((rasc2 / "e1_construto" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert any(c["nome"].startswith("Artefato Fold 1") and c["ok"] for c in proc2["controles_de_regressao"])
    assert alvo.stat().st_mtime_ns == mtime
    # Rascunho parcial: sem linhas de média.
    assert {r["escopo"] for r in comum.linhas_csv(rasc2 / "e1_construto" / "olhos_opostos.csv")} == {"fold"}


def _publicar_e1_alcance(projeto, destino: Path) -> None:
    """Saída "oficial" de e1_alcance fabricada por um caminho independente (funções de irisauth.metrics)."""
    destino.mkdir(parents=True, exist_ok=True)
    lb, ap, sp = [], [], []
    for k in range(N_FOLDS):
        p = projeto["pares"][k]
        gv, iv = projeto["val_b"][k]
        lims_b = validacao_b.limiares(gv, iv, "omit")
        for chave, t in lims_b.items():
            lb.append({"fold": k, "politica": "omit", "chave": chave, "limiar": t})
        for s, linha, pol in (("cnn", "L1", "reject"), ("resnet50", "L6", "reject"), ("openiris", "L3", "omit")):
            g, i = bio.split_scores(projeto["s"][s][k], p.label)
            lims = lims_b if s == "openiris" else projeto["model_meta"][s][k]["thresholds"]
            for chave, t in lims.items():
                ap.append({"sistema": s, "linha": linha, "politica": pol, "chave": chave, "escopo": f"fold{k}",
                           "fmr_teste": bio.rates_at_threshold(g, i, t, pol)[0]})
            imp = p.label == 0
            lo = np.minimum(p.subj_a[imp], p.subj_b[imp])
            hi = np.maximum(p.subj_a[imp], p.subj_b[imp])
            for alvo in (0.01, 0.001, 0.0001, 0.00001):
                t = bio.threshold_at_fmr(g, i, alvo, pol)["threshold"]
                fa = np.isfinite(i) & (np.nan_to_num(i, nan=-np.inf) >= t)
                _, cont = np.unique(lo[fa] * 1000 + hi[fa], return_counts=True)
                total = int(fa.sum())
                frac = (float("nan") if total == 0 else 1.0 if cont.size <= 10
                        else float(np.sort(cont)[::-1][:10].sum() / total))
                sp.append({"linha": linha, "escopo": f"fold{k}", "alvo": alvo, "falsos_aceites": total,
                           "pares_individuos_fa": int(cont.size), "fracao_10_maiores": frac})
    common.write_csv(destino / "limiares_b_validacao.csv", lb)
    common.write_csv(destino / "limiar_a_priori.csv", ap)
    common.write_csv(destino / "suporte_fmr.csv", sp)
    common.write_json(destino / "PROCEDENCIA.json", {"oficial": True, "concluida": True, "modulo": "e1_alcance"})


def test_controle_8_conferencia_cruzada_com_e1_alcance(projeto):
    raiz, cfg_path = projeto["raiz"], projeto["config"]
    destino = Path(projeto["cfg"].paths.results) / "complementar" / "e1_alcance"
    try:
        _publicar_e1_alcance(projeto, destino)
        rasc = raiz / "fora" / "rasc_c8"
        assert mod.main(["--config", str(cfg_path), "--rascunho", str(rasc), "--folds", "0", "2"]) == 0
        proc = json.loads((rasc / "e1_construto" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        c8 = [c for c in proc["controles_de_regressao"] if c["nome"].startswith("C8")]
        assert c8 and all(c["ok"] for c in c8)
        assert len(c8) == 2 * (3 + 3 * 3 + 3 * 3 * 3)       # por fold: 3 limiares de B, 9 FMR, 27 contagens de suporte
        resumo = json.loads((rasc / "e1_construto" / "resumo.json").read_text(encoding="utf-8"))
        assert resumo["conferencia_cruzada_e1_alcance"]["estado"] == "conferido"
        # Uma divergência na saída de e1_alcance para a execução.
        linhas = comum.linhas_csv(destino / "limiares_b_validacao.csv")
        linhas[0]["limiar"] = repr(float(linhas[0]["limiar"]) + 1e-7)
        common.write_csv(destino / "limiares_b_validacao.csv", linhas)
        rasc2 = raiz / "fora" / "rasc_c8b"
        with pytest.raises(comum.ControleDeRegressaoFalhou, match="C8 Fold 1: limiar de validação de B eer"):
            mod.main(["--config", str(cfg_path), "--rascunho", str(rasc2), "--folds", "0"])
        assert sorted(p.name for p in (rasc2 / "e1_construto").iterdir() if p.is_file()) == ["PROCEDENCIA.json"]
        # Uma linha de suporte ausente num alvo da grade de e1_alcance também para a execução (não é pulada).
        _publicar_e1_alcance(projeto, destino)
        sp = [r for r in comum.linhas_csv(destino / "suporte_fmr.csv")
              if not (r["linha"] == "L3" and r["escopo"] == "fold0" and float(r["alvo"]) == 0.001)]
        common.write_csv(destino / "suporte_fmr.csv", sp, list(sp[0].keys()))
        with pytest.raises(comum.ControleDeRegressaoFalhou, match="C8 Fold 1 openiris: n_fa no limiar recalibrado fmr_0.001"):
            mod.main(["--config", str(cfg_path), "--rascunho", str(raiz / "fora" / "rasc_c8c"), "--folds", "0"])
    finally:
        shutil.rmtree(destino, ignore_errors=True)


def _alterar_csv(caminho: Path, filtro, campo: str, delta: float) -> None:
    linhas = comum.linhas_csv(caminho)
    alvo = next(r for r in linhas if filtro(r))
    alvo[campo] = repr(float(alvo[campo]) + delta)
    common.write_csv(caminho, linhas, list(linhas[0].keys()))


@pytest.mark.parametrize("caso", ["C4", "C5", "C7", "C2", "C3"])
def test_divergencia_para_a_execucao_sem_gravar_numero_novo(projeto, caso):
    raiz, cfg = projeto["raiz"], projeto["cfg"]
    csv_dir = Path(cfg.paths.results) / "e1" / "csv"
    arquivos = {
        "C4": csv_dir / "metricas_por_fold.csv", "C7": csv_dir / "bootstrap_replicas_diferenca_eer.csv",
        "C5": Path(cfg.paths.results) / "e1" / "e1_summary.json",
        "C2": layout.scores_path(cfg, 0, "cnn", "thousand_test_fold0"),
        "C3": layout.scores_path(cfg, 0, "openiris", "thousand_test_fold0"),
    }
    caminho = arquivos[caso]
    original = caminho.read_bytes()
    try:
        if caso == "C4":
            _alterar_csv(caminho, lambda r: r["fold"] == "0" and r["system"] == "cnn" and r["metric"] == "eer", "value", 1e-9)
            padrao = "C4 Fold 1: eer cnn reject"
        elif caso == "C7":
            _alterar_csv(caminho, lambda r: r["replica"] == "0", "fold0_independent", 1e-9)
            padrao = "C7 Fold 1: réplica 0"
        elif caso == "C5":
            dados = json.loads(original)
            dados["per_fold"]["0"]["thousand"]["score_distribution"]["cnn"]["genuine_std"] += 1e-6
            caminho.write_text(json.dumps(dados), encoding="utf-8")
            padrao = "C5 Fold 1 cnn: genuine_std"
        else:
            score, meta = common.load_scores(caminho)
            score = score.copy()
            j = int(np.flatnonzero(np.isfinite(score) & (projeto["pares"][0].label == 1))[0])
            score[j] = np.nextafter(score[j], np.float32(2))
            common.save_scores(caminho, score, meta)
            padrao = "C2 Fold 1 cnn" if caso == "C2" else "C3 Fold 1"
        rasc = raiz / "fora" / f"rasc_div_{caso}"
        with pytest.raises(comum.ControleDeRegressaoFalhou, match=padrao):
            mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0"])
        saida = rasc / "e1_construto"
        proc = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        assert proc["concluida"] is False and proc["controles_de_regressao"][-1]["ok"] is False
        assert sorted(p.name for p in saida.rglob("*") if p.is_file()) == ["PROCEDENCIA.json"]   # nada além dela
    finally:
        caminho.write_bytes(original)


def test_divergencia_no_controle_1_para_a_execucao(projeto):
    """Controle 1: uma regra de decisão diferente em model_meta.json para a execução antes de qualquer saída."""
    caminho = layout.e1_primary_dir(projeto["cfg"], 0) / "model_meta.json"
    original = caminho.read_bytes()
    try:
        mm = json.loads(original)
        mm["decision_rule"] = "accept if score > threshold"
        caminho.write_text(json.dumps(mm), encoding="utf-8")
        rasc = projeto["raiz"] / "fora" / "rasc_div_C1"
        with pytest.raises(comum.ControleDeRegressaoFalhou, match="C1 Fold 1 cnn: decision_rule"):
            mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0"])
        assert sorted(p.name for p in (rasc / "e1_construto").rglob("*") if p.is_file()) == ["PROCEDENCIA.json"]
    finally:
        caminho.write_bytes(original)


def test_divergencia_no_controle_6_para_a_execucao(projeto, monkeypatch):
    """Controle 6: se as somas ponderadas das réplicas se afastam do cálculo direto par a par, a execução para."""
    media_original = mod.media

    def media_desviada(p):
        m = media_original(p)
        return m + 1e-9 if np.asarray(p.N).shape[0] > 1 else m      # só nas réplicas; o ponto (C5) fica intacto

    monkeypatch.setattr(mod, "media", media_desviada)
    rasc = projeto["raiz"] / "fora" / "rasc_div_C6"
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="C6 Fold 1 cnn réplica 0: média, olhos opostos"):
        mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0"])
    assert sorted(p.name for p in (rasc / "e1_construto").rglob("*") if p.is_file()) == ["PROCEDENCIA.json"]


# ============================================================================
# Mini-projeto fabricado
# ============================================================================

def _config_minima(raiz: Path):
    from irisauth.config import load_config

    (raiz / "configs").mkdir(parents=True, exist_ok=True)
    perfil = {
        "_base_": str(REPO / "configs" / "base.yaml"), "profile": "teste_c07", "project_root": str(raiz),
        "paths": {"raw": "data/raw", "manifests": "data/manifests", "splits": "data/splits", "pairs": "data/pairs",
                  "artifacts": "artifacts/teste", "results": "results/teste"},
        "synthetic": {"seed": 1},
        "e1": {"n_boot": N_BOOT},
    }
    caminho = raiz / "configs" / "teste_c07.yaml"
    caminho.write_text(yaml.safe_dump(perfil, sort_keys=False), encoding="utf-8")
    if not (raiz / "configs" / "complementar.yaml").exists():
        (raiz / "configs" / "complementar.yaml").write_text(
            yaml.safe_dump({"e1_construto": _secao_real()}, sort_keys=False), encoding="utf-8")
    return load_config(caminho)


def _gravar_pares(cfg, nome: str, ids: list[str], sids: list[str], **meta_extra):
    n_img = len(ids) // (2 * len(sids))
    suj = np.repeat(np.arange(len(sids)), 2 * n_img)
    cls = np.repeat(np.arange(2 * len(sids)), n_img)
    ia, ib = np.triu_indices(len(ids), 1)
    keep = (cls[ia] == cls[ib]) | (suj[ia] != suj[ib])
    ia, ib = ia[keep], ib[keep]
    label = (cls[ia] == cls[ib]).astype(np.int8)
    ordem = np.argsort(1 - label, kind="stable")          # genuínos primeiro
    ia, ib, label = ia[ordem], ib[ordem], label[ordem]
    meta = {"identical_rule": layout.IDENTICAL_RULE, "impostor_rule": "exclude_same_subject", "name": nome,
            "dataset": "thousand", "n_images": len(ids), "n_subjects": len(sids), "n_genuine": int(label.sum()),
            "n_impostor": int((label == 0).sum()), **meta_extra}
    arrays = {"image_ids": ids, "idx_a": ia, "idx_b": ib, "label": label, "subjects": sids,
              "subj_a": suj[ia], "subj_b": suj[ib]}
    layout.save_pairset(layout.pairs_path(cfg, nome), arrays, meta)
    return layout.load_pairs(cfg, nome)


@pytest.fixture(scope="module")
def projeto(tmp_path_factory):
    """Mini-projeto com cinco folds, embeddings e iris codes sintéticos e os arquivos "publicados" do E1."""
    from irisauth.baseline.score import compute_scores, save_scores
    from irisauth.experiments.e1_analysis import score_distribution

    raiz = tmp_path_factory.mktemp("c07")
    cfg = _config_minima(raiz)
    rng = np.random.default_rng(20261120)
    sementes = bs.fold_bootstrap_seeds(SEMENTE, N_FOLDS)
    sids_t = {k: [f"{100 + 10 * k + s:03d}" for s in range(S_TESTE)] for k in range(N_FOLDS)}
    sids_v = {k: [f"{400 + 10 * k + s:03d}" for s in range(S_VAL)] for k in range(N_FOLDS)}
    pares, pares_v = {}, {}
    for k in range(N_FOLDS):
        pares[k] = _gravar_pares(cfg, f"thousand_test_fold{k}", _ids(sids_t[k]), sids_t[k], fold=k, part="test")
        pares_v[k] = _gravar_pares(cfg, f"thousand_val_fold{k}", _ids(sids_v[k]), sids_v[k], fold=k, part="val")
        caminho_split = layout.split_path(cfg, k)
        caminho_split.parent.mkdir(parents=True, exist_ok=True)
        caminho_split.write_text(json.dumps({"fold": k, "test_subjects": sids_t[k], "val_subjects": sids_v[k]}),
                                 encoding="utf-8")
    todas = sorted({str(i) for k in range(N_FOLDS) for p in (pares[k], pares_v[k]) for i in p.image_ids})
    # --- manifesto: no Fold 1, L03 e R07 do primeiro indivíduo têm o mesmo conteúdo (par de olhos opostos excluído)
    conteudo = {i: f"{n:064x}" for n, i in enumerate(todas)}
    s0 = sids_t[0][0]
    conteudo[f"thousand/{s0}/R/S5{s0}R07"] = conteudo[f"thousand/{s0}/L/S5{s0}L03"]
    man = [{"image_id": i, "dataset": "thousand", "subject_id": i.split("/")[1], "eye": i.split("/")[2],
            "class_id": f"thousand:{i.split('/')[1]}:{i.split('/')[2]}", "rel_path": f"{i}.jpg", "width": 640,
            "height": 480, "content_sha256": conteudo[i]} for i in todas]
    common.write_csv(layout.manifest_path(cfg, "thousand"), man, layout.MANIFEST_COLUMNS)
    # --- iris codes: 10% de falhas; medidas de qualidade NaN nas falhas
    ok = rng.random(len(todas)) > 0.10
    base_cls: dict[str, np.ndarray] = {}
    iris, mask = [], []
    for image_id in todas:
        classe = image_id.rsplit("/", 1)[0]
        if classe not in base_cls:
            base_cls[classe] = rng.random(SHAPE) < 0.5
        iris.append(np.packbits(base_cls[classe] ^ (rng.random(SHAPE) < 0.25)))
        mask.append(np.packbits(rng.random(SHAPE) < 0.9))
    iris = np.where(ok[:, None], np.stack(iris), 0).astype(np.uint8)
    mask = np.where(ok[:, None], np.stack(mask), 0).astype(np.uint8)
    qualidade = {c: np.where(ok, rng.uniform(lo, hi, len(todas)), np.nan).astype(np.float32)
                 for c, lo, hi in (("pupil_iris_ratio", 0.3, 0.45), ("sharpness", 900, 1500), ("occlusion90", 0.6, 0.9))}
    codes = layout.codes_path(cfg, "thousand")
    codes.parent.mkdir(parents=True)
    np.savez_compressed(codes, image_ids=np.asarray(todas), ok=ok, iris_codes=iris, mask_codes=mask,
                        code_shape=np.asarray(SHAPE, dtype=np.int32), error=np.asarray(["" if o else "falha" for o in ok]),
                        extract_ms=np.zeros(len(todas), dtype=np.float32), **qualidade,
                        meta=np.asarray(json.dumps({"fingerprint": "teste", "limit": None, "quality_gates": True})))
    # --- embeddings: componente do indivíduo (comum aos dois olhos) + do olho + ruído
    s = {"cnn": {}, "resnet50": {}, "openiris": {}}
    emb_por_sistema, model_meta, val_b = {}, {"cnn": {}, "resnet50": {}}, {}
    ind = {sid: rng.normal(size=DIM) for sid in sorted({i.split("/")[1] for i in todas})}
    for sistema, (a, b, c) in (("cnn", (0.9, 1.4, 0.8)), ("resnet50", (1.2, 1.4, 0.6))):
        olho = {cl: rng.normal(size=DIM) for cl in sorted({i.rsplit("/", 1)[0] for i in todas})}
        emb = np.stack([a * ind[i.split("/")[1]] + b * olho[i.rsplit("/", 1)[0]] + c * rng.normal(size=DIM)
                        for i in todas]).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        emb_por_sistema[sistema] = emb
    for k in range(N_FOLDS):
        p, pv = pares[k], pares_v[k]
        nome = p.name
        sha_p = layout.file_sha256(layout.pairs_path(cfg, nome))
        sb, meta_b = compute_scores(cfg, nome, progress=False)
        save_scores(layout.scores_path(cfg, k, "openiris", nome), sb, {**meta_b, "fold": k})
        s["openiris"][k] = sb
        sv, _ = compute_scores(cfg, pv.name, progress=False)
        val_b[k] = bio.split_scores(sv, pv.label)
        for sistema in ("cnn", "resnet50"):
            base = (layout.e1_primary_dir(cfg, k) if sistema == "cnn"
                    else Path(cfg.paths.artifacts) / "e1_variantes" / "resnet50" / f"fold{k}")
            base.mkdir(parents=True, exist_ok=True)
            emb = emb_por_sistema[sistema]
            modelo = f"modelo-{sistema}-{k}"
            arq_emb = base / "embeddings_thousand.npz"
            np.savez_compressed(arq_emb, image_ids=np.asarray(todas), embeddings=emb,
                                meta=np.asarray(json.dumps({"normalized": "l2", "fold": k, "model_sha256": modelo,
                                                            "system_name": sistema,
                                                            "image_ids_sha256": layout.ids_sha256(todas)})))
            x = scoring.cosine_pair_scores(emb, todas, p)
            common.save_scores(base / f"scores_{sistema}_{nome}.npz", x,
                               {"system": sistema, "pairset": nome, "n_nan": 0, "model_sha256": modelo,
                                "embeddings_sha256": layout.file_sha256(arq_emb), "pairs_sha256": sha_p, "fold": k})
            s[sistema][k] = x
            gv, iv = bio.split_scores(scoring.cosine_pair_scores(emb, todas, pv), pv.label)
            limiares = {"eer": float(bio.eer_with_threshold(gv, iv, nan_policy="reject")[1])}
            for alvo in (0.01, 0.001):
                limiares[scoring.fmr_key(alvo)] = scoring.impostor_threshold_at_fmr(iv, alvo)
            detalhes = {c: scoring.rates_at_threshold(gv, iv, t) for c, t in limiares.items()}
            mm = {"model_sha256": modelo, "nan_policy": "reject", "decision_rule": "accept if score >= threshold",
                  "thresholds": limiares, "threshold_details": detalhes,
                  "data": {"val_pairset": pv.name, "val_pairs_content_sha256": layout.pairset_content_sha256(pv)}}
            (base / "model_meta.json").write_text(json.dumps(mm), encoding="utf-8")
            model_meta[sistema][k] = mm
    # --- arquivos "publicados" do E1, pelas mesmas funções de irisauth.metrics
    out = Path(cfg.paths.results) / "e1"
    met, var, resumo, replicas = [], [], {"per_fold": {}}, {"replica": list(range(N_BOOT))}
    for k in range(N_FOLDS):
        p = pares[k]
        dist = {}
        for sistema in ("cnn", "openiris", "resnet50"):
            g, i = bio.split_scores(s[sistema][k], p.label)
            for pol in ("reject", "omit"):
                for metrica, v in (("eer", bio.eer(g, i, pol)), ("auc", bio.auc(g, i, pol))):
                    linha = {"fold": k, "dataset": "thousand", "pairset": p.name, "nan_policy": pol, "metric": metrica,
                             "value": v}
                    if sistema == "resnet50":
                        var.append({"exploratory": True, "variant": "resnet50", **linha})
                    else:
                        met.append({**linha, "system": sistema})
            if sistema != "resnet50":
                dist[sistema] = score_distribution(g, i)
        resumo["per_fold"][str(k)] = {"thousand": {"score_distribution": dist}}
        r = bs.paired_bootstrap(s["cnn"][k], s["openiris"][k], p.label, p.subj_a, p.subj_b, metrics=("eer", "auc"),
                                n_boot=N_BOOT, seed=sementes[k], nan_policy="reject", n_subjects=S_TESTE)
        replicas[f"fold{k}_independent"] = r.diff["eer"].samples.tolist()
    common.write_csv(out / "csv" / "metricas_por_fold.csv", met)
    common.write_csv(out / "csv" / "exploratorio_variantes_metricas.csv", var)
    common.write_csv(out / "csv" / "bootstrap_replicas_diferenca_eer.csv",
                     [{c: replicas[c][b] for c in replicas} for b in range(N_BOOT)], list(replicas))
    common.write_json(out / "e1_summary.json", resumo)
    # --- parâmetros do bloco no mini-projeto (a mesma seção, com os tamanhos fabricados)
    secao = _secao_real()
    secao["bootstrap"]["n_boot"] = N_BOOT
    secao["bootstrap"]["n_individuos_por_fold"] = S_TESTE
    reg = secao["regressao"]
    reg["contagens_teste_genuinos"] = [int(pares[k].n_genuine) for k in range(N_FOLDS)]
    reg["contagens_teste_impostores"] = int(pares[0].n_impostor)
    reg["contagens_validacao_genuinos"] = [int(pares_v[k].n_genuine) for k in range(N_FOLDS)]
    reg["contagens_validacao_impostores"] = int(pares_v[0].n_impostor)
    reg["impostores_por_lado_cnn"] = int(pares[0].n_impostor) // 2
    reg["passo_impostores_openiris"] = 100
    reg["impostores_controle_openiris_por_fold"] = int(pares[0].n_impostor) // 100
    reg["pares_controle_openiris_total"] = sum(int(pares[k].n_genuine) for k in range(N_FOLDS)) + N_FOLDS * (
        int(pares[0].n_impostor) // 100)
    secao["concentracao"]["pares_de_individuos_por_fold"] = S_TESTE * (S_TESTE - 1) // 2
    secao["dimensionalidade"]["n_imagens"] = 2 * Q * S_TESTE
    secao["dimensionalidade"]["referencia_isotropica"] = DIM
    (raiz / "configs" / "complementar.yaml").write_text(yaml.safe_dump({"e1_construto": secao}, sort_keys=False),
                                                       encoding="utf-8")
    return {"raiz": raiz, "config": cfg.config_path, "cfg": cfg, "pares": pares, "pares_v": pares_v, "s": s,
            "todas": todas, "emb": emb_por_sistema, "model_meta": model_meta, "val_b": val_b}
