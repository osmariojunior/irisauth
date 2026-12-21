"""Testes do bloco C14 (``irisauth.experiments.complementar.e1_sensores_modelos``).

Cada teste confere uma definição da especificação
(``docs/registros/plano_analises_complementares_20261119/C14_e1_sensores_modelos.md``) num caso cujo resultado se
sabe de antemão, ou um controle de regressão. Tudo com dados FABRICADOS em pastas temporárias: um mini-projeto com
cinco folds (Thousand com 30 indivíduos e 10 imagens por olho, Interval com 12 indivíduos e Lamp com 10), embeddings
sintéticos de A, da ResNet50 e de uma ablação, escores de B fabricados com pares sem escore, medições de latência
fabricadas e as tabelas "publicadas" do E1 geradas com as mesmas funções de ``irisauth.metrics`` que o E1 usa.
Nenhum dado real é lido.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.complementar import comum
from irisauth.experiments.complementar import e1_sensores_modelos as mod
from irisauth.metrics import biometric as bio
from irisauth.metrics import bootstrap as bs
from irisauth.metrics import stats as mst
from irisauth.models.scoring import cosine_pair_scores, impostor_threshold_at_fmr
from irisauth.models.scoring import rates_at_threshold as rates_treino

REPO = Path(__file__).resolve().parents[1]
N_FOLDS = 5
N_BOOT = 200
D = 16
N_LAT = 200
M4 = ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "auc")
M3 = M4[:3]
DSS = ("thousand", "interval", "lamp")


# ============================================================================
# Definição 1: convenções
# ============================================================================

@pytest.mark.parametrize("l, u, metrica, esperado", [
    (-0.02, -0.001, "eer", "inteiro abaixo de 0"),
    (-0.01, 0.0, "eer", "contém 0"),                 # extremo fechado
    (0.0, 0.005, "eer", "contém 0"),
    (0.001, 0.009, "eer", "entre 0 e δ"),
    (0.001, 0.01, "eer", "contém δ"),                # extremo fechado em δ
    (0.01, 0.02, "eer", "contém δ"),
    (0.0101, 0.02, "eer", "inteiro acima de δ"),
    (0.003, 0.003, "eer", mod.DEGENERADO),
    (0.02, 0.05, "fnmr@fmr=0.01", "inteiro acima de 0"),
    (-0.2, 0.1, "auc", "contém 0"),
    (-0.2, -0.1, "fnmr@fmr=0.001", "inteiro abaixo de 0"),
    (float("nan"), 0.1, "eer", "n/d"),
])
def test_definicao_1_posicao_do_intervalo(l, u, metrica, esperado):
    assert mod.posicao_intervalo(l, u, metrica, 0.01) == esperado


def test_definicao_1_unidades_e_arredondamento_de_apresentacao():
    assert mod.fmt_taxa(0.15337583470667265) == "15,34" and mod.fmt_pp(-0.1174) == "-11,74"
    assert mod.fmt_auc(0.98414) == "0,9841" and mod.fmt_rad(0.5) == "0,500"
    assert mod.fmt_ms(4.574624, "cnn") == "4,575" and mod.fmt_ms(682.21, "openiris") == "682,2"
    assert mod.fmt_razao(109.99) == "110,0" and mod.fmt_corr(0.8662) == "0,87"
    assert mod.fmt_p(0.0004) == "< 0,001" and mod.fmt_p(0.061) == "0,061" and mod.fmt_p(float("nan")) == "n/d"
    assert mod.fmt_ic(0.01, 0.02) == "[1,00; 2,00]" and mod.lista([0.1, 0.2], mod.fmt_taxa) == "10,00 / 20,00"


def test_definicao_20_termos_proibidos_param_o_texto():
    secao = _secao_real()
    mod.conferir_termos("Leitura descritiva; o intervalo fica contém δ.", secao["textos"]["termos_proibidos"])
    for ruim in ("A é superior a B", "um ganho de 2 p.p.", "efeito significativo", "o piso de B", "sub-ajuste"):
        with pytest.raises(comum.ErroComplementar, match="termos proibidos"):
            mod.conferir_termos(ruim, secao["textos"]["termos_proibidos"])
    # Os textos fixos e as notas do bloco não contêm nenhum termo proibido.
    fixos = " ".join([mod.TEXTO_I, mod.TEXTO_II, mod.TEXTO_III, mod.TEXTO_IV, mod.TEXTO_V, mod.NOTA_LIMIARES,
                      mod.NOTA_Q_I, mod.NOTA_TREINO, mod.NOTA_MARGEM, mod.THREADS_A, mod.THREADS_B,
                      mod.ROTULO_CENTRAGEM, mod.ROTULO_RESNET, mod.NOTA_MULTIPLICIDADE])
    mod.conferir_termos(fixos, secao["textos"]["termos_proibidos"])


# ============================================================================
# Definição 2: cabeça a cabeça
# ============================================================================

def test_definicao_2_mascara_dos_pares_em_comum():
    a = np.array([0.9, 0.8, 0.1, 0.2])
    b = np.array([0.7, np.nan, 0.3, np.nan])
    r = np.array([0.6, 0.5, 0.4, 0.3])
    ac, bc, rc = mod.mascarar_pares_em_comum(a, b, r)
    assert ac.dtype == np.float32 and bc.dtype == np.float32 and rc.dtype == np.float32
    np.testing.assert_array_equal(ac, np.array([0.9, np.nan, 0.1, np.nan], dtype=np.float32))
    np.testing.assert_array_equal(rc, np.array([0.6, np.nan, 0.4, np.nan], dtype=np.float32))
    np.testing.assert_array_equal(np.isnan(bc), np.isnan(b))


def test_definicao_2_multiplicidades_conjuntas_do_E1():
    subj = np.array(["001", "004", "007"])
    M = mod.multiplicidades_conjuntas([subj] * 5, 50, 2140713566)
    esperado = bs.draw_multiplicities(3, 50, 2140713566)
    assert len(M) == 5 and all(np.array_equal(m, esperado) for m in M)   # searchsorted = identidade
    # Com listas diferentes, cada fold recebe as colunas dos seus indivíduos na união.
    M2 = mod.multiplicidades_conjuntas([np.array(["a", "c"]), np.array(["b", "c"])], 20, 7)
    uniao = bs.draw_multiplicities(3, 20, 7)
    assert np.array_equal(M2[0], uniao[:, [0, 2]]) and np.array_equal(M2[1], uniao[:, [1, 2]])


def test_definicao_2_diferenca_pelas_replicas_igual_ao_paired_bootstrap():
    rng = np.random.default_rng(1)
    label, sa, sb, S = _estrutura(8, 3)
    a = np.where(label == 1, rng.normal(0.8, 0.1, label.size), rng.normal(0.3, 0.1, label.size))
    b = a + rng.normal(0, 0.05, label.size)
    b[rng.random(label.size) < 0.1] = np.nan
    M = bs.draw_multiplicities(S, 100, 3)
    pb = bs.paired_bootstrap(a, b, label, sa, sb, metrics=M4, n_boot=100, nan_policy="reject", n_subjects=S,
                             multiplicities=M)
    ba = bs.bootstrap_metrics(a, label, sa, sb, metrics=M4, n_boot=100, n_subjects=S, multiplicities=M)
    bb = bs.bootstrap_metrics(b, label, sa, sb, metrics=M4, n_boot=100, n_subjects=S, multiplicities=M)
    par = mod.pareado(ba.estimates, bb.estimates, 0.95)
    for m in M4:
        for campo in mod.CAMPOS_BOOT:
            assert getattr(par.diff[m], campo) == getattr(pb.diff[m], campo)
        assert np.array_equal(par.diff[m].samples, pb.diff[m].samples)


def test_definicao_2_contagens_das_leituras():
    label = np.array([1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
    b = np.array([0.9, np.nan, 0.8, 0.1, np.nan, np.nan, 0.2])
    c = mod.contagens_de_leitura(label, b)
    assert c["reject"] == {"genuinos_usados": 3, "impostores_usados": 4, "genuinos_sem_escore": 1,
                           "impostores_sem_escore": 2}
    assert c["omit_b"]["genuinos_usados"] == 2 and c["omit_b"]["impostores_usados"] == 2
    assert c["pares_em_comum"] == c["omit_b"] and c["reject_sem_nan"]["genuinos_sem_escore"] == 0


# ============================================================================
# Definição 3: teto da AUC
# ============================================================================

def test_definicao_3_teto_da_auc_com_comparador_perfeito():
    gen = np.array([0.9, 0.95, np.nan, 0.97, np.nan])          # g = 2/5
    imp = np.array([0.1, np.nan, 0.2, 0.3, 0.15, 0.05, np.nan, 0.25])   # i = 2/8
    g, i = 2 / 5, 2 / 8
    assert bio.auc(gen, imp, "reject") == pytest.approx(mod.teto_auc(g, i), abs=1e-15)
    assert mod.teto_auc(g, i) == pytest.approx((1 - g) + g * i / 2)
    assert bio.auc(gen, imp, "omit") == 1.0
    assert mod.teto_auc(0.0, 0.3) == 1.0


# ============================================================================
# Definição 4: limiares
# ============================================================================

def test_definicao_4_limiares_e_razao_rho():
    rng = np.random.default_rng(4)
    gen = rng.normal(0.8, 0.1, 300)
    imp = np.concatenate([rng.normal(0.3, 0.1, 3000), [np.nan] * 30])
    lims = mod.limiares_thousand(gen, imp, [0.01, 0.001])
    det = bio.eer_details(gen, imp, "reject")
    assert lims[0]["limiar"] == det["threshold"] and lims[0]["fmr_origem"] == det["fmr_at_threshold"]
    t01 = bio.threshold_at_fmr(gen, imp, 0.01, "reject")
    assert lims[1]["alvo"] == "fmr=0.01" and lims[1]["limiar"] == t01["threshold"] and lims[1]["fmr_origem"] == t01["fmr"]
    rec = mod.limiares_recalibrados(gen, imp, [0.01])
    assert rec[0]["valor_recalibrado"] == det["eer"] and rec[1]["valor_recalibrado"] == t01["fnmr"]
    meta = {"thresholds": {"eer": 0.4, "fmr_0.01": 0.5, "fmr_0.001": 0.6},
            "threshold_details": {"eer": {"fmr": 0.02}, "fmr_0.01": {"fmr": 0.01}, "fmr_0.001": {"fmr": 0.001}}}
    val = mod.limiares_validacao(meta, ["eer", "fmr_0.01", "fmr_0.001"])
    assert [v["alvo"] for v in val] == ["eer", "fmr=0.01", "fmr=0.001"]
    assert val[1]["convencao"] == "treino (extremo inferior)" and val[0]["convencao"].startswith("métricas")
    nd = mod.limiares_validacao(None, ["eer"])
    assert nd[0]["limiar"] is None and "B não tem" in nd[0]["motivo"]
    assert mod.razao_rho(0.5, 0.01) == 50.0 and math.isnan(mod.razao_rho(0.5, 0.0))
    cortes = [0.5, 2.0, 10.0]
    assert [mod.faixa_rho(x, cortes) for x in (0.49, 0.5, 2.0, 2.01, 10.0, 10.01)] == \
        ["abaixo", "ordem", "ordem", "ate_dez", "ate_dez", "mais_de_dez"]
    linhas = [{"rho": r, "fnmr_sensor": f} for r, f in ((20.0, 0.001), (40.0, 0.002))]
    frase = mod.frase_limiar("interval", "cnn", "a", "eer", linhas, 0.15, cortes)
    assert "mais de dez vezes" in frase and "de 0,10 a 0,20%, contra 15,00%" in frase
    linhas[0]["rho"] = 1.0
    assert "varia entre folds de 1,0 a 40,0" in mod.frase_limiar("lamp", "cnn", "b", "fmr=0.01", linhas, 0.1, cortes)
    linhas[0]["rho"] = float("nan")
    assert "razão não definida" in mod.frase_limiar("lamp", "cnn", "b", "fmr=0.01", linhas, 0.1, cortes)
    resumo = mod.resumo_limiares([
        {"base": "interval", "sistema": "cnn", "origem": "a", "alvo": "eer", "convencao": "x", "fmr_sensor": 0.9,
         "fnmr_sensor": 0.0, "rho": 45.0, "valor_recalibrado": None},
        {"base": "interval", "sistema": "cnn", "origem": "a", "alvo": "eer", "convencao": "x", "fmr_sensor": 0.95,
         "fnmr_sensor": 0.002, "rho": float("nan"), "valor_recalibrado": None}])
    assert resumo[0]["fmr_sensor_min"] == 0.9 and resumo[0]["fmr_sensor_max"] == 0.95
    assert resumo[0]["fmr_sensor_media"] == pytest.approx(0.925) and resumo[0]["rho_n_nd"] == 1


# ============================================================================
# Definição 5: centragem e branqueamento
# ============================================================================

@pytest.mark.parametrize("S, h1, h2", [(249, 124, 125), (411, 205, 206), (10, 5, 5)])
def test_definicao_5_particao_por_sorteio(S, h1, h2):
    H1, H2 = mod.particao(S, 1, 3)
    assert H1.size == h1 and H2.size == h2 and np.intersect1d(H1, H2).size == 0
    assert np.array_equal(np.union1d(H1, H2), np.arange(S))
    pi = comum.gerador(14, 1, 1, 3).permutation(S)          # π = comum.gerador(14, 1, índice_da_base, r)
    assert np.array_equal(H1, np.sort(pi[: S // 2]))
    H1b, _ = mod.particao(S, 0, 3)
    assert not np.array_equal(H1, H1b)                       # outra base, outro sorteio


def test_definicao_5_pares_avaliados_e_reindexacao():
    label = np.array([1, 1, 0, 0, 0, 0], dtype=np.int8)
    sa = np.array([0, 2, 0, 1, 2, 0], dtype=np.int32)
    sb = np.array([0, 2, 1, 2, 3, 3], dtype=np.int32)
    na = np.array([False, True, True, True])          # metade de avaliação = {1, 2, 3}
    m = mod.mascara_avaliada(label, sa, sb, na)
    assert m.tolist() == [False, True, False, True, True, False]
    nsa, nsb, n_v = mod.reindexar(sa[m], sb[m], na)
    assert n_v == 3 and nsa.tolist() == [1, 0, 1] and nsb.tolist() == [1, 1, 2]


def test_definicao_5_transformacoes():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 6))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    mu = x[:20].mean(axis=0)
    y1 = mod.transformar(x, mu)
    np.testing.assert_allclose(np.linalg.norm(y1, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(y1[0], (x[0] - mu) / np.linalg.norm(x[0] - mu), atol=1e-15)
    # Identidade (μ = 0, W = I) reproduz o cosseno dos vetores já normalizados.
    ident = mod.produtos_internos(mod.transformar(x, np.zeros(6), np.eye(6)), np.arange(10), np.arange(10, 20))
    np.testing.assert_allclose(ident, np.einsum("ij,ij->i", x[:10], x[10:20]), atol=1e-6)
    assert ident.dtype == np.float32
    # Branqueamento: com ε = 0 e Σ de posto cheio, W Σ W = I.
    mu2, W = mod.parametros_branqueamento(x[:30], 0.0)
    sigma = np.cov(x[:30], rowvar=False, ddof=1)
    np.testing.assert_allclose(W @ sigma @ W, np.eye(6), atol=1e-9)
    np.testing.assert_array_equal(mu2, x[:30].mean(axis=0))
    # ε relativo: autovalores negativos viram 0 e somam ε·média(λ⁺).
    _, W2 = mod.parametros_branqueamento(x[:3], 1e-3)          # Σ de posto 2 em dimensão 6
    assert np.all(np.isfinite(W2))
    y2 = mod.transformar(x, mu2, W)
    np.testing.assert_allclose(np.linalg.norm(y2, axis=1), 1.0, atol=1e-12)


def test_definicao_5_metricas_da_curva_e_contagem_de_aceitos():
    rng = np.random.default_rng(6)
    label = np.r_[np.ones(200), np.zeros(5000)].astype(np.int8)
    s = np.where(label == 1, rng.normal(0.8, 0.1, label.size), rng.normal(0.3, 0.1, label.size)).astype(np.float32)
    m = mod.metricas_de_curva(s, label, M3, cosseno=True)
    g, i = bio.split_scores(s, label)
    assert m["eer"] == bio.eer(g, i, "reject") and m["fnmr@fmr=0.001"] == bio.fnmr_at_fmr(g, i, 0.001, "reject")
    thr = bio.threshold_at_fmr(g, i, 0.001, "reject")["threshold"]
    assert m["aceitos_fmr=0.001"] == int((i >= thr).sum()) <= 5
    assert m["cos_medio_impostores"] == pytest.approx(float(np.mean(i.astype(np.float64))))
    assert mod.metricas_de_curva(s, label, M3, cosseno=False)["cos_medio_impostores"] is None


def test_definicao_5_resumo_e_classes_da_leitura():
    valores = {(f, r, j): float(f + 10 * r + 100 * j) for f in range(2) for r in range(3) for j in range(2)}
    res = mod.resumo_centragem(valores)
    assert res["n_combinacoes"] == 6 and res["combos"].tolist() == [0.5, 100.5, 10.5, 110.5, 20.5, 120.5]
    assert res["media"] == pytest.approx(60.5) and res["min"] == 0.5 and res["max"] == 120.5
    assert res["por_fold"][1]["media"] == pytest.approx(61.0)
    neg, pos = np.array([-0.01, -0.02]), np.array([0.01, 0.02])
    assert mod.classe_centragem(neg, (-0.03, -0.01), (-0.02, -0.001)) == "a"
    assert mod.classe_centragem(neg, (-0.03, 0.01), (-0.02, -0.001)) == "b"
    assert mod.classe_centragem(pos, (0.01, 0.03), (0.001, 0.02)) == "c"
    assert mod.classe_centragem(pos, (0.01, 0.03), (-0.001, 0.02)) == "d"
    assert mod.classe_centragem(np.array([-0.01, 0.02]), (-0.03, -0.01), (-0.02, -0.001)) == "e"
    d = {"combos": neg, "media": -0.015, "min": -0.02, "max": -0.01}
    y = {"media": 0.05, "min": 0.04, "max": 0.06}
    f = mod.frase_centragem("a", "T1", "cnn", d, y, (0.03, 0.07), (0.02, 0.08), 40)
    assert f.startswith("A transformação T1 reduz o EER de A em 1,50 p.p. (de 1,00 a 2,00 entre as 40")
    assert "no sorteio 0, [3,00; 7,00] na direção 0 e [2,00; 8,00] na direção 1" in f and "sem re-treino" in f
    assert "não tem sinal estável" in mod.frase_centragem("e", "T3", "resnet50", d, y, (0, 1), (0, 1), 40)


# ============================================================================
# Definições 6 a 10
# ============================================================================

def test_definicao_6_dispersao_entre_modelos():
    d = mod.dispersao([0.10, 0.12, 0.14, 0.16, 0.18], [0.01, 0.01, 0.02, 0.02, 0.04])
    assert d["dp"] == pytest.approx(np.std([0.10, 0.12, 0.14, 0.16, 0.18], ddof=1))
    assert d["amplitude"] == pytest.approx(0.08) and d["ep_medio"] == pytest.approx(0.02)
    assert d["ep_min"] == 0.01 and d["ep_max"] == 0.04 and d["razao"] == pytest.approx(d["dp"] / 0.02)
    b = mod.dispersao([0.016] * 5, [0.009] * 5)        # B, sem treino: DP = 0 por construção
    assert b["dp"] == 0.0 and b["razao"] == 0.0


def test_definicao_8_homogeneidade_Q_tau_e_I2():
    h = mod.homogeneidade([0.02] * 5, [0.002] * 5)
    assert h["Q"] == 0.0 and h["tau2"] == 0.0 and h["I2"] == 0.0 and h["p"] == 1.0
    theta = np.array([0.0, 0.0, 0.0, 0.0, 0.05])
    ep = np.full(5, 0.01)
    h = mod.homogeneidade(theta, ep)
    w = 1 / ep ** 2
    tw = np.sum(w * theta) / np.sum(w)
    Q = np.sum(w * (theta - tw) ** 2)                  # = 20,0
    assert h["theta_w"] == pytest.approx(0.01) and h["Q"] == pytest.approx(Q) and Q == pytest.approx(20.0)
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    assert h["tau2"] == pytest.approx((Q - 4) / C) and h["I2"] == pytest.approx((Q - 4) / Q)
    from scipy import stats as sst
    assert h["p"] == pytest.approx(sst.chi2.sf(Q, 4))
    assert sst.chi2.sf(4, 4) == pytest.approx(3 * math.exp(-2), rel=1e-12)   # P(χ²₄ > 4) = 3e⁻² ≈ 0,406
    nd = mod.homogeneidade(theta, [0.01, 0.0, 0.01, 0.01, 0.01])
    assert math.isnan(nd["Q"]) and "EP_K" in nd["motivo"]


def test_definicao_9_fold_como_unidade():
    from scipy import stats as sst
    d = [0.00113, -0.0065, -0.003, -0.00046, -0.00469]
    r = mod.fold_como_unidade(d)
    s = np.std(d, ddof=1)
    t = sst.t.ppf(0.975, 4)
    assert r["d_media"] == float(np.mean(d)) and r["ep_u"] == pytest.approx(s / math.sqrt(5))
    assert r["ic_inf"] == pytest.approx(np.mean(d) - t * s / math.sqrt(5))
    assert r["ic_sup"] == pytest.approx(np.mean(d) + t * s / math.sqrt(5))


def test_definicao_10_regua():
    assert mod.regua(-0.002, 0.003)["marca"] == "menor que a escala"
    assert mod.regua(0.003, 0.003)["marca"] == "não menor que a escala"     # |Δ| < escala é estrito
    assert mod.regua(0.006, 0.003)["razao"] == pytest.approx(2.0)
    assert mod.regua(0.006, 0.0)["marca"] == "n/d"


# ============================================================================
# Definições 12 a 14
# ============================================================================

def _historico(n_ep: int, taxa_ini: float, reducao: int, melhor: int, congeladas: int = 0) -> list[dict]:
    linhas = []
    for e in range(1, n_ep + 1):
        if e <= congeladas:
            lr = 0.001
        elif e <= reducao:
            lr = taxa_ini
        else:
            lr = taxa_ini / 10
        v = 0.01 if e == melhor else 0.02 + 0.001 * (e % 7)
        linhas.append({"epoch": str(e), "learning_rate": repr(lr), "val_eer": repr(v), "is_best": "1" if e == melhor else "0",
                       "loss": "4.0", "train_acc": "0.2", "loss_no_margin": "0.1", "train_acc_no_margin": "0.99",
                       "margin": "0.5"})
    return linhas


def test_definicao_12_ruido_de_epoca():
    h = _historico(30, 0.001, 22, 20)
    r = mod.ruido_de_epoca(h, 0.001, 20)
    assert r["n_epocas"] == 10 and (r["primeira"], r["ultima"]) == (13, 22) and r["escolhida_na_janela"] is True
    assert r["min"] == 0.01 and r["val_eer_escolhida"] == 0.01
    vals = [0.01 if e == 20 else 0.02 + 0.001 * (e % 7) for e in range(13, 23)]
    assert r["max"] == max(vals) and r["amplitude"] == pytest.approx(max(vals) - 0.01)
    # ResNet50: a fase congelada (0,001) sai sozinha pela igualdade exata com train.learning_rate = 0,0001.
    h = _historico(12, 0.0001, 9, 5, congeladas=3)
    r = mod.ruido_de_epoca(h, 0.0001, 5)
    assert r["n_epocas"] == 6 and (r["primeira"], r["ultima"]) == (4, 9)


def test_definicao_13_diagnostico_do_treino():
    h = _historico(30, 0.001, 22, 20)
    meta = {"best_epoch": 20, "epochs_run": 30, "epochs_max": 100, "stop_reason": "early_stopping",
            "first_full_margin_epoch": 11, "margin_at_best_epoch": 0.5, "selected_during_warmup": False,
            "lr_reductions": [{"after_epoch": 22, "learning_rate": 0.0001}], "final_learning_rate": 0.0001,
            "num_classes": 40}
    d = mod.diagnostico_treino(meta, h)
    assert d["lr_na_escolhida"] == 0.001 and d["val_eer_history"] == 0.01 and d["is_best"] == 1
    assert d["lr_reductions_epocas"] == "22" and d["train_acc_no_margin"] == 0.99 and d["training_phases"] == ""


def test_definicao_14_margem_com_prototipos_em_angulos_conhecidos():
    def v(a):
        return [math.cos(a), math.sin(a)]

    # Classe 0 em -0,1 / 0 / 0,1 rad; classe 1 em 0,6 / 0,7 / 0,8 rad (margem de 0,5 rad).
    X = np.array([v(-0.1), v(0.0), v(0.1), v(0.6), v(0.7), v(0.8)])
    cls = ["a", "a", "a", "b", "b", "b"]
    r = mod.margem_por_prototipos(X, cls, 0.5)
    # x = -0,1: protótipo próprio em 0,05 (θ = 0,15), alheio em 0,7 (θ = 0,8): 0,65 < 0,8, satisfaz a margem.
    # x = 0: próprio em 0 (θ = 0), alheio em 0,7 (θ = 0,7): satisfaz.
    # x = 0,1: próprio em -0,05 (θ = 0,15), alheio em 0,7 (θ = 0,6): 0,65 > 0,6, não satisfaz; sem margem, sim.
    # Classe b, por simetria: 0,6 não satisfaz; 0,7 e 0,8 satisfazem. f_0 = 6/6 e f_m = 4/6.
    assert r["n_imagens"] == 6 and r["n_classes"] == 2 and r["n_por_classe_min"] == 3
    assert r["f_0"] == 1.0 and r["f_m"] == pytest.approx(4 / 6)
    th_p = np.array([0.15, 0.0, 0.15, 0.15, 0.0, 0.15])
    assert r["theta_proprio_mediana"] == pytest.approx(np.quantile(th_p, 0.5))
    assert r["theta_proprio_p90"] == pytest.approx(np.quantile(th_p, 0.9))
    with pytest.raises(comum.ErroComplementar, match="menos de duas"):
        mod.margem_por_prototipos(X[:4], ["a", "a", "a", "b"], 0.5)


# ============================================================================
# Definições 15 a 19
# ============================================================================

def test_definicoes_15_a_17_latencia():
    a = np.array([2.0, 4.0, np.nan, 5.0])
    b = np.array([200.0, 300.0, 100.0, np.nan])
    r = mod.razao_latencia(a, b)
    assert r["mediana_a"] == 4.0 and r["mediana_b"] == 200.0 and r["razao_medianas"] == 50.0
    assert r["mediana_razoes"] == pytest.approx(87.5) and r["n_razoes"] == 2          # razões 100 e 75
    assert r["n_nao_finitos_a"] == 1 and r["n_nao_finitos_b"] == 1
    g = mod.media_geometrica([100.0, 110.0, 120.0, 130.0, 140.0])
    assert g["G"] == pytest.approx(math.exp(np.mean(np.log([100, 110, 120, 130, 140]))))
    assert g["ic_inf"] < g["G"] < g["ic_sup"]
    assert mod.autocorrelacao_1(np.array([1.0, -1.0, 1.0, -1.0])) == pytest.approx(-0.75)
    k = np.arange(200)
    o = mod.ordem_de_medicao(k, 500.0 + k, [[0, 49], [150, 199]])
    assert o["spearman"] == pytest.approx(1.0) and o["mediana_primeiro_quarto"] == 524.5
    assert o["mediana_ultimo_quarto"] == 674.5
    with pytest.raises(comum.ErroComplementar):
        mod.ordem_de_medicao(k, np.where(k == 3, np.nan, 1.0 * k), [[0, 49], [150, 199]])


def test_definicao_18_caminhos_etapas_e_utc():
    po = np.array([True, True, False, True])
    eo = np.array([True, False, True, True])
    c = mod.caminhos_b(po, eo)
    assert c["completo"].tolist() == [True, False, False, True]
    assert c["sonda_sem_template"].tolist() == [False, False, True, False]
    assert c["cadastro_sem_template"].tolist() == [False, True, False, False]
    etapas = mod.por_etapa({"extract_ms": np.array([90.0, 80.0]), "match_ms": np.array([10.0, np.nan]),
                            "total_ms": np.array([100.0, 80.0]), "read_ms": np.array([1.0, 1.0])},
                           np.array([100.0, 80.0]))
    e = {x["etapa"]: x for x in etapas}
    assert e["extract_ms"]["fracao_do_total"] == pytest.approx(170 / 180)
    assert e["match_ms"]["fracao_do_total"] == pytest.approx(10 / 100) and e["match_ms"]["n"] == 1
    assert math.isnan(e["read_ms"]["fracao_do_total"]) and e["read_ms"]["motivo"] == "fora do total"
    assert mod.para_utc("2026-11-18T17:31:24-0300").isoformat() == "2026-11-18T20:31:24+00:00"
    assert mod.para_utc("2026-11-18T20:35:27Z").isoformat() == "2026-11-18T20:35:27+00:00"


def test_definicao_19_r_maximo_do_wilcoxon():
    rng = np.random.default_rng(19)
    for n in (200, 1000):
        a = rng.uniform(4, 8, n)
        b = rng.uniform(600, 900, n)
        nw = mod.nota_wilcoxon(a, b)
        assert nw["n_a_mais_rapido"] == n and nw["n_empate"] == 0 and nw["n_b_mais_rapido"] == 0
        assert nw["r_max"] == pytest.approx(math.sqrt(3 * (n + 1) / (2 * (2 * n + 1))), rel=1e-12)
        assert nw["r_max"] == pytest.approx(mst.wilcoxon_paired(a, b)["effect_size_r"], abs=1e-12)
    assert round(math.sqrt(3 * 201 / (2 * 401)), 3) == 0.867 and round(math.sqrt(3 * 1001 / (2 * 2001)), 3) == 0.866
    # Com sinais mistos, r publicado fica abaixo do máximo.
    a = rng.uniform(0, 10, 100)
    b = rng.uniform(0, 10, 100)
    assert mst.wilcoxon_paired(a, b)["effect_size_r"] < mod.nota_wilcoxon(a, b)["r_max"]


# ============================================================================
# Ponta a ponta num mini-projeto fabricado
# ============================================================================

def test_ponta_a_ponta_controles_passam_e_nada_sai_da_pasta_do_bloco(projeto, monkeypatch):
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    raiz = projeto["raiz"]
    antes = _arvore(raiz)
    rasc = raiz / "fora" / "rasc_completo"
    assert mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc)]) == 0
    saida = rasc / mod.MODULO
    depois = _arvore(raiz)
    novos = sorted(set(depois) - set(antes))
    assert novos and all(Path(p).is_relative_to(saida) for p in novos)        # nada gravado fora da pasta do bloco
    assert all(depois[p] == antes[p] for p in antes)                           # nada alterado fora dela
    proc = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is True and proc["oficial"] is False
    ctrl = proc["controles_de_regressao"]
    assert ctrl and all(c["ok"] for c in ctrl)
    assert {c["nome"].split(" ")[0] for c in ctrl} >= {f"C{i}" for i in range(1, 20)}   # os 19 controles rodaram
    secao = proc["parametros"]["saidas"]
    for grupo, nomes in secao.items():
        for nome in nomes:
            caminho = saida / (nome if grupo in ("figuras", "raiz") else f"{grupo}/{nome}")
            assert caminho.is_file(), caminho
    # Toda tabela leva o rótulo.
    for csv in saida.rglob("*.csv"):
        linhas = comum.linhas_csv(csv)
        assert linhas and all(comum.ROTULO in l["rotulo"] for l in linhas), csv
    pub = projeto["pub"]
    # Item 2: a leitura reject agregada é a publicada (controle 4) e B nos pares em comum é B com omit (controle 6).
    cab = comum.linhas_csv(saida / "entre_sensores" / "cabeca_a_cabeca.csv")
    l = next(r for r in cab if r["base"] == "interval" and r["sistema"] == "cnn − openiris" and r["leitura"] == "reject"
             and r["metrica"] == "eer")
    assert float(l["estimativa"]) == pub["agg_interval_diff_eer"] and l["origem_estimativa"] == "publicado"
    assert l["posicao_intervalo"] in ("inteiro abaixo de 0", "contém 0", "entre 0 e δ", "contém δ",
                                      "inteiro acima de δ", mod.DEGENERADO)
    bo = next(r for r in cab if r["base"] == "lamp" and r["sistema"] == "openiris" and r["leitura"] == "omit_b"
              and r["metrica"] == "eer")
    bc = next(r for r in cab if r["base"] == "lamp" and r["sistema"] == "openiris" and r["leitura"] == "pares_em_comum"
              and r["metrica"] == "eer")
    assert bo["estimativa"] == bc["estimativa"] and bo["ic_inf"] == bc["ic_inf"] and bc["origem_ic"] == "novo"
    assert int(bo["genuinos_usados"]) == projeto["lamp_validos"]
    # Definição 20 (v): as tabelas com posição em relação a δ (ou que tratam de U1 e U2) levam o texto (v).
    for nome in ("entre_sensores/cabeca_a_cabeca.csv", "entre_sensores/cabeca_a_cabeca_por_fold.csv",
                 "entre_sensores/centragem_ic_sorteio0.csv", "variancia_modelos/fold_como_unidade.csv",
                 "variancia_modelos/regua_diferencas.csv"):
        assert all(r["texto_v"] == mod.TEXTO_V for r in comum.linhas_csv(saida / nome)), nome
    # Definição 1: tabela com intervalo de bootstrap leva a legenda do IC condicional.
    legenda = _secao_real()["legenda_ic"]
    for nome in ("entre_sensores/cabeca_a_cabeca.csv", "entre_sensores/cabeca_a_cabeca_por_fold.csv",
                 "entre_sensores/centragem_ic_sorteio0.csv", "variancia_modelos/fold_como_unidade.csv"):
        assert all(r["legenda_ic"] == legenda for r in comum.linhas_csv(saida / nome)), nome
    assert not any(r["leitura"] == "pares_em_comum" and r["metrica"] == "auc" for r in cab)   # sem AUC em comum
    porf = comum.linhas_csv(saida / "entre_sensores" / "cabeca_a_cabeca_por_fold.csv")
    assert {r["escopo"] for r in porf} == {f"fold{k}" for k in range(N_FOLDS)}
    # Item 3: teto da AUC de B; no Interval (B separado) a AUC com reject é o teto.
    teto = {r["base"]: r for r in comum.linhas_csv(saida / "entre_sensores" / "teto_auc_b.csv")}
    assert float(teto["interval"]["auc_max_b_reject"]) == pytest.approx(float(teto["interval"]["auc_b_reject"]),
                                                                        abs=1e-12)
    assert float(teto["interval"]["auc_b_omit"]) == 1.0
    # Item 4: 3 sistemas × (1 + 2 + 3 + 3) linhas por fold e base, mais os resumos; B sem limiar de validação.
    lim = comum.linhas_csv(saida / "entre_sensores" / "limiares_transferidos.csv")
    porfold = [r for r in lim if r["escopo"] != "resumo"]
    assert len(porfold) == N_FOLDS * 2 * 3 * 9
    bval = [r for r in porfold if r["sistema"] == "openiris" and r["origem"] == "c"]
    assert bval and all(r["limiar"] == "" and "B não tem" in r["motivo"] for r in bval)
    rec = [r for r in porfold if r["origem"] == "d" and r["alvo"] == "eer" and r["sistema"] == "cnn"]
    assert all(float(r["rho"]) == 1.0 for r in rec)
    # Item 5: 2 modelos × 2 bases × 5 folds × 20 sorteios × 2 direções × 5 linhas (T0 a T3 e B).
    cent = comum.linhas_csv(saida / "entre_sensores" / "centragem_por_sorteio.csv")
    assert len(cent) == 2 * 2 * N_FOLDS * 20 * 2 * 5
    t0 = next(r for r in cent if r["transformacao"] == "T0")
    assert t0["dif_T0_eer"] == "" and t0["norma_mu"] == ""
    assert {r["individuos_avaliacao"] for r in cent if r["base"] == "interval"} == {"6"}
    ic = comum.linhas_csv(saida / "entre_sensores" / "centragem_ic_sorteio0.csv")
    assert {r["escopo"] for r in ic} == {"agregado", *{f"fold{k}" for k in range(N_FOLDS)}}
    assert any(r["comparacao"] == "T1 − T0" and r["escopo"] == "agregado" for r in ic)
    res = comum.linhas_csv(saida / "entre_sensores" / "centragem_resumo.csv")
    assert {r["escopo"] for r in res} == {"media_dos_folds", *{f"fold{k}" for k in range(N_FOLDS)}}
    # Itens 6 a 10.
    disp = comum.linhas_csv(saida / "variancia_modelos" / "dispersao_entre_modelos.csv")
    b = next(r for r in disp if r["sistema"] == "openiris" and r["base"] == "interval" and r["metrica"] == "eer")
    assert float(b["dp"]) == 0.0
    hom = comum.linhas_csv(saida / "variancia_modelos" / "homogeneidade_thousand.csv")
    assert len(hom) == 18 and sum(1 for h in hom if h["valor_p_descritivo"]) == 18
    fu = comum.linhas_csv(saida / "variancia_modelos" / "fold_como_unidade.csv")
    assert [r["item"] for r in fu] == [f"U{i}" for i in range(1, 8)]
    assert {r["item"]: r["unidade"] for r in fu}["U3"] == "modelo como unidade"
    reg = comum.linhas_csv(saida / "variancia_modelos" / "regua_diferencas.csv")
    assert [r["item"] for r in reg] == [f"R{i}" for i in range(1, 14)]
    assert all(r["marca"] in ("menor que a escala", "não menor que a escala") for r in reg)
    # Itens 11 a 14.
    vx = comum.linhas_csv(saida / "selecao" / "validacao_x_teste.csv")
    assert sum(1 for r in vx if r["escopo"] == "resumo") == 2
    mg = comum.linhas_csv(saida / "diagnostico_treino" / "margem_inferencia.csv")
    assert len(mg) == 2 * N_FOLDS * 2 and {r["n_classes"] for r in mg if r["populacao"] == "treino"} == {"40"}
    # Itens 15 a 19.
    wn = comum.linhas_csv(saida / "latencia" / "wilcoxon_nota.csv")
    assert len(wn) == 24
    texto = (saida / "relatorio.md").read_text(encoding="utf-8")
    assert comum.ROTULO in texto and mod.TEXTO_I in texto and mod.TEXTO_IV in texto and mod.TEXTO_V in texto
    assert "destas implementações nesta máquina" in texto and mod.ROTULO_CENTRAGEM in texto
    assert "Valores-p relatados: 18" in texto
    mod.conferir_termos(texto.split("\n", 6)[-1], _secao_real()["textos"]["termos_proibidos"])
    resumo = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))
    assert comum.ROTULO in resumo["rotulo"] and resumo["controles_nao_conferidos"] == []
    assert resumo["folds_completos"] is True and resumo["contagem"]["valores_p"] == 18
    r5 = next(f for f in resumo["leituras"]["var"]["regua"] if f.startswith("R5 "))
    assert r5.endswith(mod.TEXTO_V)                                            # R5 trata de U2: texto (v)
    assert f"Interval: A, B e ResNet50 (agregado). {_secao_real()['legenda_ic']} {mod.TEXTO_V}" in texto
    assert (saida / "fig_cabeca_a_cabeca.png").stat().st_size > 1000


def test_rascunho_parcial_e_opcao_de_rascunho(projeto, monkeypatch):
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    rasc = projeto["raiz"] / "fora" / "rasc_parcial"
    assert mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0",
                     "--sorteios-rascunho", "2"]) == 0
    saida = rasc / mod.MODULO
    resumo = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["folds"] == [0] and resumo["n_sorteios"] == 2 and resumo["controles_nao_conferidos"]
    assert comum.linhas_csv(saida / "entre_sensores" / "cabeca_a_cabeca.csv") == []   # agregado só com 5 folds
    cent = comum.linhas_csv(saida / "entre_sensores" / "centragem_por_sorteio.csv")
    assert len(cent) == 2 * 2 * 1 * 2 * 2 * 5
    # As opções de rascunho são recusadas na execução oficial.
    with pytest.raises(comum.ErroComplementar, match="só são aceitos com --rascunho"):
        mod.main(["--config", str(projeto["config"]), "--folds", "0"])
    with pytest.raises(comum.ErroComplementar, match="só são aceitos com --rascunho"):
        mod.main(["--config", str(projeto["config"]), "--sorteios-rascunho", "2"])
    with pytest.raises(comum.ErroComplementar, match="entre 1 e 20"):
        mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--sorteios-rascunho", "21"])


@pytest.mark.parametrize("arquivo, filtro, campo, nome", [
    ("bootstrap.csv", {"scope": "fold0", "dataset": "interval", "analysis": "joint", "group": "diff", "metric": "eer"},
     "ci_low", "C4 fold0/interval/joint/reject/diff/eer ci_low"),
    ("bootstrap.csv", {"scope": "fold2", "dataset": "lamp", "analysis": "joint", "group": "diff", "metric": "eer"},
     "estimate", "C11 média dos d_K = agregado publicado \\(U4\\)"),
    ("latencia_resumo.csv", {"scope": "fold1", "system": "openiris", "subset": "todas"}, "p50",
     "C17 p50 fold1 openiris todas"),
])
def test_divergencia_num_numero_publicado_para_a_execucao(projeto, monkeypatch, arquivo, filtro, campo, nome):
    """Um número publicado alterado faz o controle falhar: a execução para e nenhum número novo é gravado."""
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    raiz = projeto["raiz"]
    csv = Path(projeto["cfg"].paths.results) / "e1" / "csv" / arquivo
    original = csv.read_text(encoding="utf-8")
    linhas = comum.linhas_csv(csv)
    alvo = next(r for r in linhas if all(r[k] == v for k, v in filtro.items()))
    alvo[campo] = repr(float(alvo[campo]) + 1e-12)
    try:
        common.write_csv(csv, linhas, list(linhas[0].keys()))
        rasc = raiz / "fora" / f"rasc_div_{arquivo}"
        with pytest.raises(comum.ControleDeRegressaoFalhou, match=nome):
            mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0",
                      "--sorteios-rascunho", "1"])
        saida = rasc / mod.MODULO
        proc = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        assert proc["concluida"] is False and proc["controles_de_regressao"][-1]["ok"] is False
        assert sorted(p.name for p in saida.iterdir()) == ["PROCEDENCIA.json"]   # nada além da procedência
    finally:
        csv.write_text(original, encoding="utf-8")


def test_divergencia_nos_escores_para_a_execucao(projeto, monkeypatch):
    """Escores gravados de A que não saem dos embeddings (controle 3) param a execução."""
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    cfg = projeto["cfg"]
    path = layout.scores_path(cfg, 0, "cnn", "lamp_all")
    original = path.read_bytes()
    score, meta = common.load_scores(path)
    score = score.copy()
    score[3] = np.float32(score[3] + np.float32(1e-3))
    try:
        common.save_scores(path, score, meta)
        rasc = projeto["raiz"] / "fora" / "rasc_div_escores"
        with pytest.raises(comum.ControleDeRegressaoFalhou, match="C3 cnn fold0 lamp: cosine_pair_scores"):
            mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0",
                      "--sorteios-rascunho", "1"])
        assert sorted(p.name for p in (rasc / mod.MODULO).iterdir()) == ["PROCEDENCIA.json"]
    finally:
        path.write_bytes(original)


# ============================================================================
# Mini-projeto fabricado
# ============================================================================

def _secao_real() -> dict:
    data = yaml.safe_load((REPO / "configs" / "complementar.yaml").read_text(encoding="utf-8"))
    return copy.deepcopy(data["e1_sensores_modelos"])


def _estrutura(S: int, n_img: int):
    subj = np.repeat(np.arange(S), 2 * n_img)
    cls = np.repeat(np.arange(2 * S), n_img)
    ia, ib = np.triu_indices(subj.size, 1)
    keep = (cls[ia] == cls[ib]) | (subj[ia] != subj[ib])
    ia, ib = ia[keep], ib[keep]
    return (cls[ia] == cls[ib]).astype(np.int8), subj[ia].astype(np.int32), subj[ib].astype(np.int32), S


def _ids_imagens(dataset: str, prefixo: str, ids: list[str], n_img: int) -> list[str]:
    return [f"{dataset}/{sid}/{eye}/{prefixo}{sid}{eye}{i:02d}" for sid in ids for eye in ("L", "R")
            for i in range(n_img)]


def _gravar_pares(cfg, nome: str, dataset: str, prefixo: str, ids: list[str], n_img: int):
    image_ids = _ids_imagens(dataset, prefixo, ids, n_img)
    subj = np.repeat(np.arange(len(ids)), 2 * n_img)
    cls = np.repeat(np.arange(2 * len(ids)), n_img)
    ia, ib = np.triu_indices(len(image_ids), 1)
    keep = (cls[ia] == cls[ib]) | (subj[ia] != subj[ib])
    ia, ib = ia[keep], ib[keep]
    label = (cls[ia] == cls[ib]).astype(np.int8)
    meta = {"identical_rule": layout.IDENTICAL_RULE, "impostor_rule": "exclude_same_subject", "name": nome,
            "dataset": dataset, "n_genuine": int(label.sum()), "n_impostor": int((label == 0).sum()),
            "n_subjects": len(ids)}
    arrays = {"image_ids": image_ids, "idx_a": ia, "idx_b": ib, "label": label, "subjects": ids,
              "subj_a": subj[ia], "subj_b": subj[ib]}
    layout.save_pairset(layout.pairs_path(cfg, nome), arrays, meta)
    return layout.load_pairs(cfg, nome)


def _arvore(raiz: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in raiz.rglob("*") if p.is_file()}


def _sha(texto: str) -> str:
    return hashlib.sha256(texto.encode()).hexdigest()


def _config(raiz: Path):
    from irisauth.config import load_config

    (raiz / "configs").mkdir(parents=True, exist_ok=True)
    perfil = {
        "_base_": str(REPO / "configs" / "base.yaml"), "profile": "teste_c14", "project_root": str(raiz),
        "paths": {"raw": "data/raw", "manifests": "data/manifests", "splits": "data/splits", "pairs": "data/pairs",
                  "artifacts": "artifacts/teste", "results": "results/teste"},
        "synthetic": {"seed": 1},
    }
    caminho = raiz / "configs" / "teste_c14.yaml"
    caminho.write_text(yaml.safe_dump(perfil, sort_keys=False), encoding="utf-8")
    return load_config(caminho)


class _Emb:
    """Embeddings sintéticos: centro da classe + deslocamento do sensor + ruído do modelo e do fold."""

    def __init__(self):
        self.centros: dict[tuple, np.ndarray] = {}

    def centro(self, dataset: str, sid: str, eye: str) -> np.ndarray:
        chave = (dataset, sid, eye)
        if chave not in self.centros:
            semente = [ord(c) for c in f"{dataset}{sid}{eye}"]
            self.centros[chave] = np.random.default_rng(semente).normal(0, 1, D)
        return self.centros[chave]

    def __call__(self, image_ids, dataset: str, modelo: int, fold: int) -> np.ndarray:
        suj, olho, _ = comum.sujeito_e_olho(image_ids)
        rng = np.random.default_rng([modelo, fold, DSS.index(dataset)])
        desloc = {"thousand": 0.0, "interval": 1.2, "lamp": 0.6}[dataset] * np.ones(D)
        x = np.array([self.centro(dataset, s, e) for s, e in zip(suj, olho)]) + desloc
        x = x + rng.normal(0, 0.7, x.shape)
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def _gravar_emb(path: Path, ids, emb, sha: str, fold: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, image_ids=np.asarray(ids, dtype=np.str_), embeddings=emb,
                        meta=np.asarray(json.dumps({"model_sha256": sha, "fold": fold, "normalized": "l2"})))


def _b_fabricado(pares, rng, separado: bool, falha: float) -> np.ndarray:
    gen = pares.label == 1
    if separado:
        s = np.where(gen, rng.uniform(0.75, 0.95, gen.size), rng.uniform(0.3, 0.6, gen.size))
    else:
        s = np.where(gen, rng.normal(0.8, 0.08, gen.size), rng.normal(0.6, 0.08, gen.size))
    sem = rng.random(len(pares.image_ids)) < falha
    s[sem[pares.idx_a] | sem[pares.idx_b]] = np.nan
    return s.astype(np.float32), sem


def _linhas_est(escopo, dataset, analise, politica, grupo, ests, semente, n_subj):
    return [{"scope": escopo, "dataset": dataset, "analysis": analise, "nan_policy": politica, "group": grupo,
             "metric": m, "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high, "ci_level": e.ci_level,
             "std_error": e.std_error, "boot_mean": e.boot_mean, "n_boot": e.n_boot, "n_valid": e.n_valid,
             "bootstrap_seed": semente, "n_subjects": n_subj} for m, e in ests.items()]


def _linhas_var(variante, escopo, dataset, comp, grupo, ests, semente):
    return [{"exploratory": True, "variant": variante, "scope": escopo, "dataset": dataset, "comparison": comp,
             "nan_policy": "reject", "group": grupo, "metric": m, "estimate": e.estimate, "ci_low": e.ci_low,
             "ci_high": e.ci_high, "ci_level": e.ci_level, "std_error": e.std_error, "boot_mean": e.boot_mean,
             "n_boot": e.n_boot, "n_valid": e.n_valid, "bootstrap_seed": semente} for m, e in ests.items()]


def _historico_arquivo(path: Path, n_ep: int, taxa: float, reducao: int, melhor: int, val_eer: float,
                       congeladas: int = 0) -> None:
    linhas = []
    for e in range(1, n_ep + 1):
        lr = 0.001 if e <= congeladas else (taxa if e <= reducao else taxa / 10)
        v = val_eer if e == melhor else val_eer + 0.001 + 0.0005 * (e % 9)
        linhas.append({"epoch": e, "margin": 0.5, "learning_rate": lr, "loss": 4.0 + 0.01 * e, "train_acc": 0.2,
                       "loss_no_margin": 0.1, "train_acc_no_margin": 0.99, "val_eer": v, "is_best": 0})
    menor = math.inf
    for l in linhas:
        if l["val_eer"] < menor:
            menor = l["val_eer"]
            l["is_best"] = 1
    common.write_csv(path, linhas)


@pytest.fixture(scope="module")
def projeto(tmp_path_factory):
    """Mini-projeto fabricado com cinco folds e as tabelas "publicadas" do E1 (mesmas funções de irisauth.metrics)."""
    raiz = tmp_path_factory.mktemp("c14")
    cfg = _config(raiz)
    rng = np.random.default_rng(20261120)
    emb = _Emb()
    art = Path(cfg.paths.artifacts)
    modelos = {"cnn": 0, "resnet50": 1, "sem_aumento": 2}
    # ---- partições e pares
    ids_th = [f"{s:03d}" for s in range(30)]
    todas_th = _ids_imagens("thousand", "S5", ids_th, 10)
    splits, pares = {}, {d: {} for d in DSS}
    pint = _gravar_pares(cfg, "interval_all", "interval", "S1", [f"{s:03d}" for s in range(1, 13)], 3)
    plamp = _gravar_pares(cfg, "lamp_all", "lamp", "S2", [f"{s:03d}" for s in range(1, 11)], 3)
    pval = {}
    for k in range(N_FOLDS):
        teste = ids_th[6 * k: 6 * k + 6]
        resto = [s for s in ids_th if s not in teste]
        val = resto[4 * k: 4 * k + 4]
        treino = [s for s in resto if s not in val]
        splits[k] = {"train_subjects": treino, "val_subjects": val, "test_subjects": teste}
        sp = layout.split_path(cfg, k)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(splits[k]), encoding="utf-8")
        pares["thousand"][k] = _gravar_pares(cfg, f"thousand_test_fold{k}", "thousand", "S5", teste, 10)
        pval[k] = _gravar_pares(cfg, f"thousand_val_fold{k}", "thousand", "S5", val, 10)
        pares["interval"][k], pares["lamp"][k] = pint, plamp
    # ---- escores de B (os de Interval e Lamp idênticos em todos os folds)
    b_int, sem_int = _b_fabricado(pint, rng, True, 0.08)
    b_lamp, sem_lamp = _b_fabricado(plamp, rng, False, 0.08)
    escores = {s: {d: {} for d in DSS} for s in ("cnn", "openiris", "resnet50")}
    sem_b = {"interval": sem_int, "lamp": sem_lamp}
    for k in range(N_FOLDS):
        bt, sem_b[("thousand", k)] = _b_fabricado(pares["thousand"][k], rng, False, 0.07)
        for d, v in (("thousand", bt), ("interval", b_int), ("lamp", b_lamp)):
            nome = pares[d][k].name
            escores["openiris"][d][k] = v
            common.save_scores(layout.scores_path(cfg, k, "openiris", nome), v,
                               {"system": "openiris", "pairset": nome, "fold": k})
    # ---- A, ResNet50 e a ablação: embeddings, escores, model_meta e history.csv
    metas, val_scores = {}, {}
    for nome_m, idx in modelos.items():
        for k in range(N_FOLDS):
            if nome_m == "sem_aumento" and k > 0:
                continue
            base_dir = layout.e1_primary_dir(cfg, k) if nome_m == "cnn" else art / "e1_variantes" / nome_m / f"fold{k}"
            sha = _sha(f"{nome_m}-{k}")
            x_th = emb(todas_th, "thousand", idx, k)
            _gravar_emb(base_dir / "embeddings_thousand.npz", todas_th, x_th, sha, k)
            vs = cosine_pair_scores(x_th, todas_th, pval[k])
            val_scores[(nome_m, k)] = vs
            if nome_m == "sem_aumento":
                (base_dir / "model_meta.json").write_text(json.dumps({"model_sha256": sha}), encoding="utf-8")
                continue
            for d, pr in (("interval", pint), ("lamp", plamp)):
                x = emb(pr.image_ids, d, idx, k)
                _gravar_emb(base_dir / f"embeddings_{d}.npz", pr.image_ids, x, sha, k)
                s = cosine_pair_scores(x, pr.image_ids, pr)
                escores[nome_m][d][k] = s
                common.save_scores(base_dir / f"scores_{nome_m}_{pr.name}.npz", s,
                                   {"system": nome_m, "pairset": pr.name, "model_sha256": sha, "fold": k})
            pt = pares["thousand"][k]
            s = cosine_pair_scores(x_th, todas_th, pt)
            escores[nome_m]["thousand"][k] = s
            common.save_scores(base_dir / f"scores_{nome_m}_{pt.name}.npz", s,
                               {"system": nome_m, "pairset": pt.name, "model_sha256": sha, "fold": k})
            g, i = bio.split_scores(vs, pval[k].label)
            det = bio.eer_details(g, i, "reject")
            thr = {"eer": det["threshold"], "fmr_0.01": impostor_threshold_at_fmr(i, 0.01),
                   "fmr_0.001": impostor_threshold_at_fmr(i, 0.001)}
            detalhes = {c: {"threshold": t, **{kk: vv for kk, vv in rates_treino(g, i, t).items() if kk != "threshold"}}
                        for c, t in thr.items()}
            taxa = 0.001 if nome_m == "cnn" else 0.0001
            congeladas = 0 if nome_m == "cnn" else 3
            reducao, melhor, n_ep = (22 + k, 20 + k, 30 + k) if nome_m == "cnn" else (18 + k, 15 + k, 25 + k)
            meta = {"model_sha256": sha, "best_epoch": melhor, "epochs_run": n_ep, "epochs_max": 100,
                    "stop_reason": "early_stopping", "first_full_margin_epoch": 11, "margin_at_best_epoch": 0.5,
                    "selected_during_warmup": False, "val_eer": det["eer"], "val_eer_during_training": det["eer"],
                    "thresholds": thr, "threshold_details": detalhes,
                    "lr_reductions": [{"after_epoch": reducao, "learning_rate": taxa / 10}],
                    "final_learning_rate": taxa / 10, "num_classes": 40, "train": {"margin": 0.5, "learning_rate": taxa},
                    "data": {"n_train_images": 400, "n_val_images": 80, "n_val_subjects": 4,
                             "val_pairset_sha256": layout.file_sha256(layout.pairs_path(cfg, pval[k].name))}}
            if nome_m == "resnet50":
                meta["training_phases"] = [{"phase": "frozen", "first_epoch": 1, "last_epoch": 3, "learning_rate": 0.001},
                                           {"phase": "full", "first_epoch": 4, "last_epoch": None,
                                            "learning_rate": 0.0001}]
            (base_dir / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            _historico_arquivo(base_dir / "history.csv", n_ep, taxa, reducao, melhor, det["eer"], congeladas)
            metas[(nome_m, k)] = meta
    # ---- latência fabricada (200 verificações por fold, medidas em sequência)
    lat = {}
    t0 = 1_700_000_000
    from datetime import datetime, timedelta, timezone
    for k in range(N_FOLDS):
        n = N_LAT
        po = rng.random(n) > 0.06
        eo = rng.random(n) > 0.06
        ext = (680 + 0.4 * np.arange(n) + rng.normal(0, 8, n)).astype(np.float32)
        mat = np.where(po & eo, 0.5, np.nan).astype(np.float32)
        tot_b = (ext + np.nan_to_num(mat)).astype(np.float32)
        quando = datetime.fromtimestamp(t0 + 600 * k, tz=timezone.utc)
        lat[k] = {"openiris": {"extract_ms": ext, "match_ms": mat, "total_ms": tot_b,
                               "read_ms": rng.uniform(1, 2, n).astype(np.float32), "probe_ok": po, "enrolled_ok": eo,
                               "meta": {"cpu_count": 10, "ort_threads_requested": 0, "ort_intra_op_num_threads": 0,
                                        "versions": {"onnxruntime": "1.16.3"}, "warmup": 10,
                                        "load_average_before": [1.6, 1.7, 1.7], "load_average_after": [4.6, 3.3, 2.4],
                                        "created_utc": (quando + timedelta(minutes=4)).strftime("%Y-%m-%dT%H:%M:%SZ")}}}
        for s, base_ms, dv, minuto in (("cnn_cpu", 5.0, "cpu", 0), ("cnn_auto", 2.2, "gpu", 1)):
            pre = rng.uniform(0.03, 0.07, n).astype(np.float32)
            emb_ms = (base_ms + rng.normal(0, 0.1, n)).astype(np.float32)
            mt = rng.uniform(0.002, 0.006, n).astype(np.float32)
            local = (quando + timedelta(minutes=minuto)).astimezone(timezone(timedelta(hours=-3)))
            lat[k][s] = {"preprocess_ms": pre, "embed_ms": emb_ms, "match_ms": mt,
                         "total_ms": (pre + emb_ms + mt).astype(np.float32),
                         "read_ms": rng.uniform(1, 2, n).astype(np.float32), "probe_ok": np.ones(n, bool),
                         "enrolled_ok": np.ones(n, bool),
                         "meta": {"device": {"device": dv, "tensorflow": "2.19.1", "keras": "3.15.1"},
                                  "device_requested": "cpu" if dv == "cpu" else "auto", "cpu_count": 10,
                                  "batch_size": 1, "warmup": 10, "load_average_before_launch": [1.6, 1.7, 1.7],
                                  "load_average_before": [1.6, 1.7, 1.7], "load_average_after": [1.6, 1.7, 1.7],
                                  "created_at": local.strftime("%Y-%m-%dT%H:%M:%S%z")}}
        ids_p = np.asarray([f"thousand/{i:03d}/L/x" for i in range(n)])
        for s, dados in lat[k].items():
            np.savez_compressed(layout.e1_primary_dir(cfg, k) / f"latency_{s}_thousand_test_fold{k}.npz",
                                probe_ids=ids_p, enrolled_ids=ids_p,
                                **{c: v for c, v in dados.items() if c != "meta"},
                                meta=np.asarray(json.dumps(dados["meta"])))
    # ---- tabelas "publicadas" do E1
    pub = _publicar(cfg, pares, escores, pval, val_scores, metas, sem_b, lat, rng)
    secao = _secao_real()
    secao["incerteza"]["n_boot"] = N_BOOT
    secao["selecao"]["n_individuos_validacao"] = 4
    secao["latencia"]["controles_publicados"].update(pub["latencia"])
    (raiz / "configs" / "complementar.yaml").write_text(
        yaml.safe_dump({"e1_sensores_modelos": secao}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {"raiz": raiz, "config": cfg.config_path, "cfg": cfg, "pub": pub,
            "lamp_validos": int(np.isfinite(b_lamp[plamp.label == 1]).sum())}


def _publicar(cfg, pares, escores, pval, val_scores, metas, sem_b, lat, rng) -> dict:
    """As tabelas do E1 que o bloco lê, calculadas como em ``e1_analysis`` (mesmas funções e sementes)."""
    out_dir = Path(cfg.paths.results) / "e1" / "csv"
    seeds = bs.repetition_seeds(20261215, 8)
    fseeds, jseed = seeds[:5], dict(zip(DSS, seeds[5:8]))
    joint = {}
    for d in DSS:
        ids = {k: np.asarray(pares[d][k].subjects).astype(str) for k in range(N_FOLDS)}
        uniao = np.unique(np.concatenate(list(ids.values())))
        M = bs.draw_multiplicities(uniao.size, N_BOOT, jseed[d])
        joint[d] = {k: M[:, np.searchsorted(uniao, ids[k])] for k in range(N_FOLDS)}
    boot_rows, met_rows, vmet_rows, vboot_rows, falhas = [], [], [], [], []
    boots = {d: {} for d in DSS}
    vb = {}
    valores = {}
    for k in range(N_FOLDS):
        for d in DSS:
            pr = pares[d][k]
            a, b, r = (escores[s][d][k] for s in ("cnn", "openiris", "resnet50"))
            S = len(pr.subjects)
            kw = dict(n_boot=N_BOOT, ci_level=0.95, n_subjects=S)
            res = {}
            if d == "thousand":
                res["independent"] = bs.paired_bootstrap(a, b, pr.label, pr.subj_a, pr.subj_b, metrics=M4,
                                                         seed=fseeds[k], nan_policy="reject", **kw)
                falta = np.isnan(a) | np.isnan(b)
                ac = np.where(falta, np.nan, a).astype(np.float32)
                bc = np.where(falta, np.nan, b).astype(np.float32)
                res["common"] = bs.paired_bootstrap(ac, bc, pr.label, pr.subj_a, pr.subj_b, metrics=M3,
                                                    seed=fseeds[k], nan_policy="omit", **kw)
            res["joint"] = bs.paired_bootstrap(a, b, pr.label, pr.subj_a, pr.subj_b, metrics=M4, seed=jseed[d],
                                               nan_policy="reject", multiplicities=joint[d][k], **kw)
            boots[d][k] = res
            for an, bt in res.items():
                for g in ("a", "b", "diff"):
                    boot_rows += _linhas_est(f"fold{k}", d, an, bt.meta["nan_policy"], g, getattr(bt, g),
                                             bt.meta["seed"], S)
            for sist, sc in (("cnn", a), ("openiris", b), ("resnet50", r)):
                ev = common.evaluate_scores(sc, pr.label, (0.01, 0.001))
                gen, imp = bio.split_scores(sc, pr.label)
                for pol in ("reject", "omit"):
                    for m in M4:
                        v = bio.auc(gen, imp, pol) if m == "auc" else common.metric_value(ev, pol, m)
                        valores[(d, sist, pol, m, k)] = v
                        linha = {"fold": k, "dataset": d, "pairset": pr.name, "system": sist, "nan_policy": pol,
                                 "metric": m, "value": v, "n_genuine": ev["n_genuine"], "n_impostor": ev["n_impostor"],
                                 "n_genuine_not_compared": ev["n_nan_genuine"],
                                 "n_impostor_not_compared": ev["n_nan_impostor"], "n_subjects": S}
                        if sist == "resnet50":
                            vmet_rows.append({"exploratory": True, "variant": "resnet50", "fold": k, "dataset": d,
                                              "pairset": pr.name, "nan_policy": pol, "metric": m, "value": v})
                        else:
                            met_rows.append(linha)
            sem = sem_b[d] if d != "thousand" else sem_b[("thousand", k)]
            gen = pr.label == 1
            nb = np.isnan(b)
            falhas.append({"fold": k, "dataset": d, "pairset": pr.name, "system": "openiris",
                           "n_images": len(pr.image_ids), "n_images_without_template": int(sem.sum()),
                           "rate": float(sem.mean()), "n_genuine_not_compared": int((gen & nb).sum()),
                           "n_impostor_not_compared": int((~gen & nb).sum()),
                           "rate_genuine_not_compared": float((gen & nb).sum() / gen.sum()),
                           "rate_impostor_not_compared": float((~gen & nb).sum() / (~gen).sum())})
            # Variante resnet50 e ablações (estas só no Fold 1), como em e1_analysis._variant_pairset.
            ref = res["independent"] if d == "thousand" else res["joint"]
            variantes = [("resnet50", r)]
            if k == 0:
                variantes += [(abl, (a + rng.normal(0, 0.02, a.size)).astype(np.float32))
                              for abl in ("sem_aumento", "margem_zero", "entrada_128")]
            for nome_v, sv in variantes:
                own = bs.bootstrap_metrics(sv, pr.label, pr.subj_a, pr.subj_b, metrics=M4,
                                           seed=fseeds[k] if d == "thousand" else jseed[d], nan_policy="reject",
                                           multiplicities=None if d == "thousand" else joint[d][k], **kw)
                for comp, g in (("vs_cnn", "a"), ("vs_openiris", "b")):
                    rg = getattr(ref, g)
                    diff = {m: bs.Estimate.from_samples(m, own.estimates[m].estimate - rg[m].estimate,
                                                        own.estimates[m].samples - rg[m].samples, 0.95) for m in M4}
                    pb = bs.PairedBootstrapResult(a=own.estimates, b=rg, diff=diff, meta={})
                    vb.setdefault((nome_v, d, comp), {})[k] = pb
                    for gg in ("a", "b", "diff"):
                        vboot_rows += _linhas_var(nome_v, f"fold{k}", d, comp, gg, getattr(pb, gg),
                                                  fseeds[k] if d == "thousand" else jseed[d])
    for d in DSS:
        for an in boots[d][0]:
            agg = bs.aggregate_repetitions([boots[d][k][an] for k in range(N_FOLDS)], 0.95,
                                           mode="joint" if an == "joint" else "independent")
            for g, ests in agg.groups.items():
                boot_rows += _linhas_est("aggregate", d, an, "omit" if an == "common" else "reject", g, ests, None, None)
        for comp in ("vs_cnn", "vs_openiris"):
            agg = bs.aggregate_repetitions([vb[("resnet50", d, comp)][k] for k in range(N_FOLDS)], 0.95,
                                           mode="independent" if d == "thousand" else "joint")
            for g, ests in agg.groups.items():
                vboot_rows += _linhas_var("resnet50", "aggregate", d, comp, g, ests, None)
    common.write_csv(out_dir / "bootstrap.csv", boot_rows)
    common.write_csv(out_dir / "metricas_por_fold.csv", met_rows)
    common.write_csv(out_dir / "exploratorio_variantes_metricas.csv", vmet_rows)
    common.write_csv(out_dir / "exploratorio_variantes_bootstrap.csv", vboot_rows)
    common.write_csv(out_dir / "falhas_extracao.csv", falhas)
    est_rows = []
    for d in DSS:
        for sist in ("cnn", "openiris"):
            for pol in ("reject", "omit"):
                for m in M4:
                    est_rows.append({"dataset": d, "system": sist, "nan_policy": pol, "metric": m,
                                     **mst.summarize([valores[(d, sist, pol, m, k)] for k in range(N_FOLDS)])})
    common.write_csv(out_dir / "estabilidade.csv", est_rows)
    common.write_csv(out_dir / "treino_por_fold.csv", [
        {"fold": k, "best_epoch": metas[("cnn", k)]["best_epoch"], "epochs_run": metas[("cnn", k)]["epochs_run"],
         "val_eer": metas[("cnn", k)]["val_eer"]} for k in range(N_FOLDS)])
    common.write_csv(out_dir / "exploratorio_variantes_treino.csv", [
        {"exploratory": True, "variant": "resnet50", "fold": k, "best_epoch": metas[("resnet50", k)]["best_epoch"],
         "epochs_run": metas[("resnet50", k)]["epochs_run"], "val_eer": metas[("resnet50", k)]["val_eer"]}
        for k in range(N_FOLDS)])
    abl_rows = []
    pv0 = pval[0]
    bv = bs.paired_bootstrap(val_scores[("sem_aumento", 0)], val_scores[("cnn", 0)], pv0.label, pv0.subj_a, pv0.subj_b,
                             metrics=M4, n_boot=N_BOOT, seed=fseeds[0], ci_level=0.95, nan_policy="reject",
                             n_subjects=len(pv0.subjects))
    abl_rows.append({"exploratory": True, "ablation": "sem_aumento", "fold": 0, "set": "val", "system": "cnn",
                     "nan_policy": "reject", "metric": "eer", "value": metas[("cnn", 0)]["val_eer"]})
    abl_rows.append({"exploratory": True, "ablation": "sem_aumento", "fold": 0, "set": "val",
                     "system": "sem_aumento − cnn", "nan_policy": "reject", "metric": "eer",
                     "value": bv.diff["eer"].estimate, "ci_low": bv.diff["eer"].ci_low,
                     "ci_high": bv.diff["eer"].ci_high, "bootstrap_seed": fseeds[0]})
    for abl in ("sem_aumento", "margem_zero", "entrada_128"):
        e = vb[(abl, "thousand", "vs_cnn")][0].diff["eer"]
        abl_rows.append({"exploratory": True, "ablation": abl, "fold": 0, "set": "test", "system": f"{abl} − cnn",
                         "nan_policy": "reject", "metric": "eer", "value": e.estimate, "ci_low": e.ci_low,
                         "ci_high": e.ci_high, "bootstrap_seed": fseeds[0]})
    common.write_csv(out_dir / "exploratorio_ablacoes.csv", abl_rows)
    # ---- e1_summary.json: QP5.1 (limiar de EER do teste do Thousand aplicado ao sensor)
    per_fold = {}
    for k in range(N_FOLDS):
        per_fold[str(k)] = {}
        for d in ("interval", "lamp"):
            dist = {}
            for sist in ("cnn", "openiris"):
                g_t, i_t = bio.split_scores(escores[sist]["thousand"][k], pares["thousand"][k].label)
                thr = bio.summarize_scores(g_t, i_t, (0.01, 0.001), "reject")["threshold"]
                g_d, i_d = bio.split_scores(escores[sist][d][k], pares[d][k].label)
                fmr, fnmr = bio.rates_at_threshold(g_d, i_d, thr, "reject")
                dist[sist] = {"at_thousand_eer_threshold": {"threshold": thr, "nan_policy": "reject", "fmr": fmr,
                                                            "fnmr": fnmr, "reference": f"thousand_test_fold{k}"}}
            per_fold[str(k)][d] = {"score_distribution": dist}
    common.write_json(Path(cfg.paths.results) / "e1" / "e1_summary.json", {"per_fold": per_fold})
    # ---- latência, como em e1_analysis._latency_analysis
    lat_rows, res_rows, wil_rows = [], [], []
    for k in range(N_FOLDS):
        for i in range(N_LAT):
            lat_rows.append({"fold": k, "k": i, "probe_id": "p", "enrolled_id": "e",
                             **{f"{s}_total_ms": float(lat[k][s]["total_ms"][i]) for s in ("openiris", "cnn_cpu",
                                                                                           "cnn_auto")},
                             "openiris_probe_ok": bool(lat[k]["openiris"]["probe_ok"][i]),
                             "openiris_enrolled_ok": bool(lat[k]["openiris"]["enrolled_ok"][i])})
    comp = {k: lat[k]["openiris"]["probe_ok"] & lat[k]["openiris"]["enrolled_ok"] for k in range(N_FOLDS)}
    escopos = [(f"fold{k}", [k]) for k in range(N_FOLDS)] + [("pooled", list(range(N_FOLDS)))]
    for s in ("cnn_cpu", "cnn_auto", "openiris"):
        for nome, ks in escopos:
            v = np.concatenate([lat[k][s]["total_ms"].astype(np.float64) for k in ks])
            c = np.concatenate([comp[k] for k in ks])
            for sub, mask in (("todas", np.ones_like(c)), ("completas_em_B", c)):
                res_rows.append({"scope": nome, "system": s, "device": "x", "subset": sub,
                                 **mst.describe_latency(v[mask])})
    for s in ("cnn_cpu", "cnn_auto"):
        for nome, ks in escopos:
            a = np.concatenate([lat[k][s]["total_ms"].astype(np.float64) for k in ks])
            b = np.concatenate([lat[k]["openiris"]["total_ms"].astype(np.float64) for k in ks])
            c = np.concatenate([comp[k] for k in ks])
            for sub, mask in (("todas", np.ones_like(c)), ("completas_em_B", c)):
                wil_rows.append({"scope": nome, "comparison": f"{s} x openiris", "primary": s == "cnn_cpu" and
                                 nome == "pooled" and sub == "todas", "subset": sub,
                                 **mst.wilcoxon_paired(a[mask], b[mask], alternative="two-sided")})
    common.write_csv(out_dir / "latencia_por_verificacao.csv", lat_rows)
    common.write_csv(out_dir / "latencia_resumo.csv", res_rows)
    common.write_csv(out_dir / "wilcoxon_latencia.csv", wil_rows)
    # Valores "publicados" da latência fabricada (seção latencia.controles_publicados do bloco).
    a_all = np.concatenate([lat[k]["cnn_cpu"]["total_ms"].astype(np.float64) for k in range(N_FOLDS)])
    b_all = np.concatenate([lat[k]["openiris"]["total_ms"].astype(np.float64) for k in range(N_FOLDS)])
    por_fold = [np.percentile(lat[k]["openiris"]["total_ms"].astype(np.float64), 50)
                / np.percentile(lat[k]["cnn_cpu"]["total_ms"].astype(np.float64), 50) for k in range(N_FOLDS)]
    latencia = {"razao_medianas_agrupada": round(float(np.percentile(b_all, 50) / np.percentile(a_all, 50)), 1),
                "mediana_razoes_por_par": round(float(np.percentile(b_all / a_all, 50)), 1),
                "razao_por_fold_min": round(float(min(por_fold)), 1),
                "razao_por_fold_max": round(float(max(por_fold)), 1),
                "a_mais_rapido": [int((a_all < b_all).sum()), int(a_all.size)],
                "completas_em_b_por_fold": [int(comp[k].sum()) for k in range(N_FOLDS)]}
    agg = next(r for r in boot_rows if r["scope"] == "aggregate" and r["dataset"] == "interval"
               and r["analysis"] == "joint" and r["group"] == "diff" and r["metric"] == "eer")
    return {"latencia": latencia, "agg_interval_diff_eer": agg["estimate"]}
