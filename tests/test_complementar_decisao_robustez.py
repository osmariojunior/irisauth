"""Testes do bloco C08 (``irisauth.experiments.complementar.decisao_robustez``).

Cada teste confere uma definição da especificação
(``docs/registros/plano_analises_complementares_20261119/C08_decisao_robustez.md``) num caso cujo resultado se sabe de
antemão, ou um controle de regressão. Tudo com dados FABRICADOS em pastas temporárias: um mini-projeto com cinco
folds de 12 indivíduos, embeddings sintéticos (o cosseno do projeto dá os escores do sistema A), escores protegidos em
níveis j/128, escores de B com falhas de extração, e os arquivos "publicados" do E1 e do E2 gerados com as mesmas
funções de ``irisauth.metrics`` e de ``irisauth.experiments.e2_performance`` que as análises registradas usam.
Nenhum dado real é lido.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.config import Config
from irisauth.data import layout
from irisauth.experiments import common, e2_common
from irisauth.experiments import e2_performance as perf
from irisauth.experiments.complementar import comum
from irisauth.experiments.complementar import decisao_robustez as mod
from irisauth.metrics import biometric as bio
from irisauth.metrics import bootstrap as bs

REPO = Path(__file__).resolve().parents[1]
N_FOLDS = 5
S = 12                # indivíduos por fold (dois olhos cada)
N_IMG = 3             # imagens por olho
N_BOOT = 40
N_SENS = 100
ALG = "biohash/teste/v1"
METRICAS = ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001")
ALVOS = (0.01, 0.001)
SEMENTES = bs.fold_bootstrap_seeds(20261215, N_FOLDS)


def _secao_real() -> dict:
    texto = (REPO / "configs" / "complementar.yaml").read_text(encoding="utf-8")
    return copy.deepcopy(yaml.safe_load(texto)["decisao_robustez"])


# ============================================================================
# Definições puras
# ============================================================================

def test_definicao_1_decisao_rotulo_e_sufixo():
    d = mod.decisao(-0.02, 0.009, 0.01, -0.005, 0.95)
    assert d["non_inferior"] and not d["superior"] and not d["inferior"] and d["verdict"] == "não inferior"
    d = mod.decisao(0.005, 0.01, 0.01)                   # limite igual a δ não é não inferior (desigualdade estrita)
    assert not d["non_inferior"] and d["verdict"] == "não demonstrada"
    d = mod.decisao(0.011, 0.02, 0.01)
    assert d["inferior"] and d["verdict"] == "A inferior a B por mais que δ"
    assert mod.rotulo_da_decisao(d, mod.LEITURA_COMUM) == "A inferior a B por mais que δ (nos pares comparáveis por B)"
    assert mod.rotulo_da_decisao(d, mod.LEITURA_E2) == "A inferior a B por mais que δ"   # E2: mesmo texto, sem sufixo
    d = mod.decisao(-0.03, -0.01, 0.01)
    assert d["superior"] and d["verdict"] == "não inferior"                             # superior nunca é rótulo
    assert mod.decisao(float("nan"), float("nan"), 0.01)["verdict"] == "inconclusivo"
    with pytest.raises(ValueError):
        mod.decisao(0.0, 0.1, 0.0)                         # δ = 0 fica fora: a função do projeto exige δ > 0


def test_definicao_1_media_por_replica_e_grade_de_margens():
    rng = np.random.default_rng(1)
    xs = [rng.normal(size=50) for _ in range(5)]
    res = [bs.BootstrapResult(estimates={"eer": bs.Estimate.from_samples("eer", 0.1, x, 0.95)},
                              meta={"seed": i, "n_subjects": 10}) for i, x in enumerate(xs)]
    agg = bs.aggregate_repetitions(res, 0.95)
    np.testing.assert_array_equal(mod.media_por_replica(xs), agg.groups["value"]["eer"].samples)
    g = mod.grade_de_margens(1, 200, 1)
    assert len(g) == 200 and g[0] == (1, 0.0001) and g[-1] == (200, 0.02)
    assert dict(g)[100] == 1.0 / 100                       # i = 100 coincide em ponto flutuante com 1,0/100


def test_definicao_3_grade_e_contagem_de_folds():
    x = np.linspace(0.0, 0.02, 1001)                       # quantil q = 0,02·q
    v = mod.Vetor("E2", mod.LEITURA_E2, "fold0", 1001, 0.01, x)
    linhas = {round(l["delta_pp"] * 100): l for l in mod.linhas_grade(v, 0.95, mod.grade_de_margens(1, 200, 1))}
    assert all(not linhas[i]["nao_inferior"] for i in range(1, 195))        # hi = 0,0195
    assert all(linhas[i]["nao_inferior"] for i in range(196, 201))
    assert linhas[4]["inferior"] and not linhas[6]["inferior"]              # lo = 0,0005
    assert linhas[100]["rotulo"] == "não demonstrada" and linhas[200]["rotulo"] == "não inferior"
    grade = mod.grade_de_margens(1, 200, 1)
    c = mod.contagens_por_margem([0.0093, 0.0116, 0.0100168], grade)
    assert c[93] == 0 and c[94] == 1 and c[100] == 1 and c[101] == 2 and c[116] == 2 and c[117] == 3
    assert mod.faixas_da_contagem(grade, c) == [(0, 0.01, 0.93), (1, 0.94, 1.0), (2, 1.01, 1.16), (3, 1.17, 2.0)]


def test_definicao_4_margem_minima_fracoes_e_margem_relativa():
    x = np.array([-1.0, 0.0, 1.0, 2.0, 3.0]) * 0.01
    v = mod.Vetor("E1", mod.LEITURA_REJECT, "fold0", 5, 0.01, x, eer_ref=0.02)
    m = mod.margem_minima(v, 0.95, 0.01)
    lo, hi = bs.percentile_ci(x, 0.95)
    assert m["margem_virada_ni_pp"] == 100 * hi and m["margem_virada_inferior_pp"] == 100 * lo
    assert m["distancia_limite_margem_pp"] == pytest.approx(100 * (0.01 - hi), abs=1e-12)
    assert m["frac_ge_delta"] == 3 / 5 and m["frac_le_delta"] == 3 / 5 and m["margem_relativa"] == 0.5


def test_definicao_5_convencoes_e_deslocamento():
    c = mod.convencoes_de_eer(0.028, 0.027, 0.0294)
    assert c["ponto_medio"] == pytest.approx(0.0282) and c["interpolada"] == 0.028
    lin = mod.linha_convencao("E2", mod.LEITURA_E2, "fold0", "eer_high", "dois_sistemas", None, 0.0294, 0.0188,
                              0.0106, 0.0096, 0.0024, 0.00004)
    assert lin["deslocamento_pp"] == pytest.approx(0.10) and lin["largura_fvc_a_pp"] == pytest.approx(0.24)
    assert lin["ci_low_pp"] is None and lin["nivel"] is None


def test_definicao_6_diagnostico_e_heterogeneidade():
    from scipy import stats

    thetas = [0.0096, 0.0069, 0.0074, 0.0088, 0.0074]
    ses = [0.00116, 0.00112, 0.00137, 0.00114, 0.00101]
    h = mod.heterogeneidade(thetas, ses)
    w = 1 / np.square(ses)
    tbar = float((w * thetas).sum() / w.sum())
    q = float((w * (np.array(thetas) - tbar) ** 2).sum())
    assert h["efeito_comum"] == pytest.approx(tbar) and h["Q"] == pytest.approx(q)
    assert h["se_efeito_comum"] == pytest.approx(w.sum() ** -0.5)
    assert h["p_referencia"] == pytest.approx(stats.chi2.sf(q, 4)) and h["I2"] == (0.0 if q <= 4 else (q - 4) / q)
    h2 = mod.heterogeneidade([0.0, 0.01, 0.02, 0.0, 0.01], [0.001] * 5)
    assert h2["Q"] > 4 and h2["I2"] == pytest.approx((h2["Q"] - 4) / h2["Q"])
    x = np.random.default_rng(2).normal(0.008, 0.001, 1000)
    d = mod.diagnostico_fold(0.008, x, 0.01)
    se = x.std(ddof=1)
    assert d["se"] == pytest.approx(se) and d["z"] == pytest.approx(0.002 / se)
    assert d["lim_sup_95"] == bs.percentile_ci(x, 0.95)[1] and d["lim_sup_90"] == bs.percentile_ci(x, 0.90)[1]
    assert d["lim_sup_bonferroni"] == bs.percentile_ci(x, 0.99)[1]
    assert d["frac_ge_delta2"] == (x >= 0.01).sum() / 1000


def test_definicao_7_poder_contagem_e_delta80():
    from scipy import stats

    z, zp = mod.quantis_normais(0.025, 0.80)
    assert z == pytest.approx(1.959963984540054) and zp == pytest.approx(0.8416212335729143)
    assert mod.poder(0.01, 0.008, 0.001, z) == pytest.approx(stats.norm.cdf(2.0 - z))
    d80 = mod.delta80(0.01, 0.001, z, zp)
    assert mod.poder(0.01, d80, 0.001, z) == pytest.approx(0.80)            # no Δ₈₀ o poder é 80%
    ps = [0.1, 0.5, 0.9, 0.3, 0.7]
    dist = mod.distribuicao_da_contagem(ps)
    bruto = np.zeros(6)
    for comb in itertools.product([0, 1], repeat=5):
        bruto[sum(comb)] += np.prod([p if c else 1 - p for p, c in zip(ps, comb)])
    np.testing.assert_allclose(dist, bruto, atol=1e-15)
    efs = mod.grade_de_efeitos(0.50, 1.00, 0.05)
    assert len(efs) == 11 and efs[0] == (0.5, 0.005) and (0.8, 0.008) in efs and efs[-1] == (1.0, 0.01)


def test_definicao_8_intervalo_monte_carlo_por_estatisticas_de_ordem():
    from scipy import stats

    x = np.random.default_rng(3).normal(size=1000)
    mc = mod.intervalo_monte_carlo(x, 0.975, 0.0)
    n = 1000
    cdf = stats.binom.cdf(np.arange(n), n, 0.975)            # P(B ≤ j − 1), j = 1..n
    j = np.arange(1, n + 1)
    l, u = int(j[cdf <= 0.025].max()), int(j[cdf >= 0.975].min())
    xs = np.sort(x)
    assert (mc["l"], mc["u"]) == (l, u) and mc["mc_inf"] == xs[l - 1] and mc["mc_sup"] == xs[u - 1]
    assert mc["cobertura"] >= 0.95 and not mc["no_extremo"]
    assert mc["limite"] == bs.percentile_ci(x, 0.95)[1]
    assert mod.intervalo_monte_carlo(x, 0.975, (xs[l - 1] + xs[u - 1]) / 2)["margem_dentro"]
    assert not mod.intervalo_monte_carlo(x, 0.975, xs[u - 1] + 1.0)["margem_dentro"]
    # n = 20 e q = 0,995: P(B ≤ 19) = 1 − 0,995²⁰ ≈ 0,095 < 0,975, então não há u e usa-se x₍ₙ₎.
    pequeno = mod.intervalo_monte_carlo(np.arange(20.0), 0.995, 0.0)
    assert pequeno["no_extremo"] and pequeno["u"] == 20 and pequeno["mc_sup"] == 19.0
    assert pequeno["l"] == 19 and pequeno["mc_inf"] == 18.0           # P(B ≤ 18) ≈ 0,0044 ≤ 0,025 < P(B ≤ 19)
    assert mod.limite_no_quantil(x, 0.995) == bs.percentile_ci(x, 0.99)[1]
    assert mod.limite_no_quantil(x, 0.05) == bs.percentile_ci(x, 0.90)[0]


def test_definicao_9_regras_de_combinacao():
    def mc(lim, inf=None, sup=None):
        return {"limite": lim, "mc_inf": lim if inf is None else inf, "mc_sup": lim if sup is None else sup}

    l95 = [0.0116, 0.0093, 0.01002, 0.0112, 0.0094]
    l90 = [0.0113, 0.0089, 0.0097, 0.0108, 0.0092]
    lb = [0.012, 0.0099, 0.0105, 0.0118, 0.0101]
    folds = {k: {0.975: mc(l95[k], *( (0.0099, 0.0103) if k == 2 else (None, None))), 0.95: mc(l90[k]), 0.995: mc(lb[k])}
             for k in range(5)}
    linhas = {r["regra"]: r for r in mod.linhas_regras(folds, {0.975: mc(0.0091)}, {0.975: mc(0.0090)}, 1000, 0.01)}
    assert linhas["todos os folds"]["conclusao"] == "não demonstrada"
    assert linhas["todos os folds"]["margem_virada_pp"] == pytest.approx(1.16)
    assert linhas["agregado estratificado"]["conclusao"] == "não inferior"
    assert linhas["agregado estratificado (joint)"]["conclusao"] == "não inferior"
    assert linhas["algum fold com Bonferroni"]["conclusao"] == mod.NI_ALGUM
    assert linhas["algum fold com Bonferroni"]["margem_virada_pp"] == pytest.approx(0.99)
    c95 = linhas["contagem (95%)"]
    assert c95["conclusao"] == "2 de 5" and c95["conclusao_limites_em_mc_inf"] == "3 de 5" and c95["margem_dentro_ruido"]
    assert linhas["contagem (90%)"]["conclusao"] == "3 de 5"
    assert json.loads(linhas["todos os folds"]["limites_usados"])[0] == pytest.approx(1.16)


def test_definicao_10_indice_par_e_niveis():
    lo, hi = np.triu_indices(6, 1)
    np.testing.assert_array_equal(mod.indice_par(lo, hi, 6), np.arange(lo.size))
    np.testing.assert_array_equal(mod.indice_par(lo, hi, 6), bs._tri_index(lo, hi, 6))
    np.testing.assert_array_equal(mod.niveis_inteiros(np.array([0.5, 0.75, 1.0, 0.0], dtype=np.float32), 128),
                                  [64, 96, 128, 0])
    assert mod.niveis_inteiros(np.array([0.5, 0.501]), 128) is None
    assert mod.niveis_inteiros(np.array([0.5, np.nan]), 128) is None


def _pares_simples(n_sub: int, n_img: int):
    subj = np.repeat(np.arange(n_sub), 2 * n_img)
    cls = np.repeat(np.arange(2 * n_sub), n_img)
    ia, ib = np.triu_indices(subj.size, 1)
    keep = (cls[ia] == cls[ib]) | (subj[ia] != subj[ib])
    ia, ib = ia[keep], ib[keep]
    return (cls[ia] == cls[ib]).astype(np.int8), subj[ia].astype(np.int32), subj[ib].astype(np.int32)


def test_definicao_10_histogramas_reproduzem_pairscoreset_e_pesos_explicitos():
    rng = np.random.default_rng(4)
    label, sa, sb = _pares_simples(7, 3)
    gen = label == 1
    j = np.clip(np.rint(np.where(gen, rng.normal(90, 10, label.size), rng.normal(64, 12, label.size))), 0, 128)
    score = (j / 128).astype(np.float32)
    M = bs.draw_multiplicities(7, 60, 123)
    H = mod.histogramas(mod.niveis_inteiros(score, 128), label, sa, sb, 7, 129, 128)
    assert H.G.sum() == gen.sum() and H.I.sum() == (~gen).sum()
    rep = mod.replicas_protegidas(H, M, ALVOS, bloco=25)
    ev = bs.PairScoreSet(score, label, sa, sb, 7, "reject").evaluate(M, METRICAS)
    for m in METRICAS:
        np.testing.assert_allclose(rep[m], ev[m], atol=1e-12, rtol=0)
    g, i = bio.split_scores(score, label)
    lo, hi = np.minimum(sa[~gen], sb[~gen]), np.maximum(sa[~gen], sb[~gen])
    for r in range(8):
        wg, wi = M[r][sa[gen]].astype(float), (M[r][lo] * M[r][hi]).astype(float)
        det = bio.eer_details(g, i, "reject", genuine_weights=wg, impostor_weights=wi)
        assert rep["eer_low"][r] == pytest.approx(det["eer_low"], abs=1e-12)
        assert rep["eer_high"][r] == pytest.approx(det["eer_high"], abs=1e-12)
        curva = bio.error_rates(g, i, "reject", genuine_weights=wg, impostor_weights=wi)
        for t in ALVOS:
            p = bio.threshold_at_fmr(g, i, t, "reject", genuine_weights=wg, impostor_weights=wi)
            assert rep[f"fnmr_fmr_igual@{t:g}"][r] == pytest.approx(mod.fnmr_em_fmr_igual(curva, p, t)["fnmr_fmr_igual"],
                                                                    abs=1e-12)
            assert rep[f"fmr_realizada@{t:g}"][r] == pytest.approx(p["fmr"], abs=1e-12)
    um = mod.replicas_protegidas(H, np.ones((1, 7)), ALVOS)
    assert um["eer"][0] == pytest.approx(bio.eer(g, i, "reject"), abs=1e-12)


def test_definicao_10_multiplicidades_joint_como_no_e2():
    subjects = {k: np.array([f"{10 * k + s:03d}" for s in range(4)]) for k in range(3)}
    U, Mj, cols = mod.multiplicidades_joint(subjects, 30, 20261215)
    assert U.size == 12
    np.testing.assert_array_equal(Mj, bs.draw_multiplicities(12, 30, 20261215))
    for k in range(3):
        np.testing.assert_array_equal(Mj[:, cols[k]], Mj[:, np.searchsorted(U, subjects[k])])


def test_definicao_12_mascara_dos_pares_em_comum():
    a = np.array([0.9, np.nan, 0.2, 0.4])
    b = np.array([0.8, 0.7, np.nan, 0.3])
    a32, b32, miss = mod.mascarar_pares_em_comum(a, b)
    np.testing.assert_array_equal(miss, [False, True, True, False])
    assert a32.dtype == np.float32 and b32.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(a32), miss)
    np.testing.assert_array_equal(np.isnan(b32), miss)


def test_definicao_13_fnmr_em_fmr_igual_por_interpolacao():
    gen = np.array([0.1, 0.3, 0.6, 0.9])
    imp = np.array([0.2, 0.3, 0.7, 0.8])
    # Curva: (0,1: FMR 1, FNMR 0) (0,2: 1; 0,25) (0,3: 0,75; 0,25) (0,6: 0,5; 0,5) (0,7: 0,5; 0,75) ...
    r = mod.ponto_de_operacao(gen, imp, 0.6)
    assert r["limiar"] == 0.6 and r["fmr_realizada"] == 0.5 and r["fnmr_conservadora"] == 0.5
    assert r["fmr_vizinho"] == 0.75 and r["fnmr_vizinho"] == 0.25 and r["lambda"] == pytest.approx(0.4)
    assert r["fnmr_fmr_igual"] == pytest.approx(0.4) and r["desconto_discretizacao"] == pytest.approx(0.1)
    r = mod.ponto_de_operacao(gen, imp, 0.5)                 # P₊ já no alvo: vale a FNMR conservadora
    assert r["fnmr_fmr_igual"] == r["fnmr_conservadora"] == 0.5 and math.isnan(r["lambda"])
    r = mod.ponto_de_operacao(gen, imp, 1.0)                 # P₊ é o primeiro ponto da curva
    assert r["limiar"] == 0.1 and r["fnmr_fmr_igual"] == 0.0 and math.isnan(r["fmr_vizinho"])


def test_definicao_14_razoes():
    r = mod.razao_com_ic(0.2, 0.1, [0.2, 0.3, 0.1], [0.1, 0.0, 0.05])
    assert r.estimate == 2.0 and r.n_valid == 2                # b_r = 0 vira NaN e sai de n_válidas
    np.testing.assert_array_equal(r.samples, [2.0, np.nan, 2.0])
    a = mod.razao_agregada([0.2, 0.4], [0.1, 0.1], [[0.2, 0.4], [0.4, 0.8]], [[0.1, 0.2], [0.1, 0.2]])
    assert a.estimate == pytest.approx(3.0)                    # (média dos a)/(média dos b), não média das razões
    np.testing.assert_allclose(a.samples, [3.0, 3.0])


def test_definicao_15_taxas_a_limiar_fixo():
    rng = np.random.default_rng(5)
    label, sa, sb = _pares_simples(6, 3)
    gen = label == 1
    s = np.where(gen, rng.uniform(0.4, 1.0, label.size), rng.uniform(0.0, 0.7, label.size)).astype(np.float32)
    t = 0.5
    c = mod.contagens_escores(s, label, sa, sb, 6, t)
    g, i = bio.split_scores(s, label)
    fmr1, fnmr1 = mod.taxas_por_replica(c, np.ones((1, 6)))
    ref = bio.rates_at_threshold(g, i, t, "reject")
    assert fmr1[0] == pytest.approx(ref[0], abs=1e-12) and fnmr1[0] == pytest.approx(ref[1], abs=1e-12)
    M = bs.draw_multiplicities(6, 20, 7)
    fmr, fnmr = mod.taxas_por_replica(c, M, bloco=6)
    lo, hi = np.minimum(sa[~gen], sb[~gen]), np.maximum(sa[~gen], sb[~gen])
    for r in range(20):
        e = bio.rates_at_threshold(g, i, t, "reject", genuine_weights=M[r][sa[gen]].astype(float),
                                   impostor_weights=(M[r][lo] * M[r][hi]).astype(float))
        assert fmr[r] == pytest.approx(e[0], abs=1e-12) and fnmr[r] == pytest.approx(e[1], abs=1e-12)
    # Protegido: contagens a partir de G e I = contagens a partir dos escores; limiar um pouco acima de 0,75 rejeita 0,75.
    sp = (np.clip(np.rint(s * 128), 0, 128) / 128).astype(np.float32)
    H = mod.histogramas(mod.niveis_inteiros(sp, 128), label, sa, sb, 6, 129, 128)
    for lim in (0.5, 0.7500000596046448):
        ch, ce = mod.contagens_histograma(H, lim), mod.contagens_escores(sp, label, sa, sb, 6, lim)
        for nome in ("R_g", "N_g", "A_i", "N_i"):
            np.testing.assert_array_equal(getattr(ch, nome), getattr(ce, nome))
    assert mod.contagens_escores(np.array([0.75], dtype=np.float32), np.array([1]), np.array([0]), np.array([0]), 1,
                                 0.7500000596046448).R_g[0] == 1


def test_definicao_17_precisao():
    x = np.random.default_rng(6).normal(0.008, 0.001, 500)
    v = mod.Vetor("E2", mod.LEITURA_E2, "fold0", 500, 0.008, x)
    z, zp = mod.quantis_normais(0.025, 0.80)
    p = mod.precisao(v, 0.01, z, zp)
    lo, hi = bs.percentile_ci(x, 0.95)
    se = x.std(ddof=1)
    assert p["meia_largura_ic95_pp"] == pytest.approx(100 * (hi - lo) / 2)
    assert p["dist_estimativa_margem_pp"] == pytest.approx(0.2) and p["distancia_em_ep"] == pytest.approx(0.002 / se)
    assert p["dist_limite_sup_margem_pp"] == pytest.approx(100 * (0.01 - hi))
    assert p["dist_limite_inf_margem_pp"] == pytest.approx(100 * (lo - 0.01))
    assert p["razao_meia_largura_distancia"] == pytest.approx(((hi - lo) / 2) / 0.002)
    assert p["delta80_pp"] == pytest.approx(100 * (0.01 - (z + zp) * se))


def test_definicao_18_fluxo_de_unidades():
    meta = {"n_genuine": 10, "n_impostor": 100, "n_classes": 4, "n_genuine_identical_excluded": 1,
            "n_impostor_available": 100, "n_impostor_identical_excluded": 0}
    fa = {"n_images_without_template": 0}
    fb = {"n_images_without_template": 2, "n_genuine_not_compared": 3, "n_impostor_not_compared": 20}
    l0 = mod.linha_fluxo(0, meta, 2, 12, fa, fb, 7, 80, 10, 100, 0)
    assert l0["pares_genuinos_previstos"] == 11 and l0["e1_pares_em_comum_genuinos"] == 7
    total = mod.linha_fluxo_total([l0, l0])
    assert total["fold_relatorio"] == "total" and total["pares_genuinos"] == 20 and total["imagens"] == 24


def test_definicao_21_jackknife_aceleracao_e_bca():
    np.testing.assert_allclose(mod.influencias([1.0, 2.0, 3.0, 4.0]), [4.5, 1.5, -1.5, -4.5])
    assert mod.aceleracao(mod.influencias([1.0, 2.0, 3.0, 4.0])) == 0.0
    u = mod.influencias([0.0, 0.0, 0.0, 1.0])
    assert mod.aceleracao(u) == pytest.approx((u ** 3).sum() / (6 * (u ** 2).sum() ** 1.5))
    J = mod.matriz_jackknife(4)
    assert J.shape == (4, 4) and np.all(np.diag(J) == 0) and J.sum() == 12
    x = np.linspace(-1.0, 1.0, 1001)                          # p₀ = 0,5 e a = 0: o BCa coincide com o percentil
    b = mod.bca(x, 0.0, np.array([1.0, -1.0]), True, 0.95, 0.5, mod.LEITURA_E2)
    assert b["z0"] == pytest.approx(0.0, abs=1e-12) and b["aceleracao"] == 0.0
    assert b["bca_low_pp"] == pytest.approx(b["percentil_low_pp"], abs=1e-9)
    assert b["bca_high_pp"] == pytest.approx(b["percentil_high_pp"], abs=1e-9) and b["igual"]
    assert mod.bca(x, -5.0, u, True, 0.95, 0.5, mod.LEITURA_E2)["situacao"].startswith("sem BCa")   # p₀ = 0
    assert mod.bca(x, 0.0, u, False, 0.95, 0.5, mod.LEITURA_E2)["situacao"].startswith("sem BCa")   # θ₍ᵢ₎ não finito


def test_leitura_prevista_frases():
    t = mod.frase_margem_e1("E1", "não inferior", -0.129, -0.106, 0.0727, 1.0)
    assert "acima de −10,600 p.p." in t.replace("-", "−") and "a mesma para toda margem positiva" in t
    t = mod.frase_margem_e1("E1", "A inferior a B por mais que δ (nos pares comparáveis por B)", 0.01043, 0.01465,
                            2.17, 1.0)
    assert "vale para margens abaixo de 1,043 p.p." in t and "2,17 vezes o EER do comparador" in t
    t = mod.frase_mc("Fold 3", "superior", 0.0100168, 0.00986, 0.01037, True, "δ₂")
    assert "fica dentro dele" in t and "não está determinado de que lado de δ₂" in t
    assert "Mesmo com 10.000 réplicas" in mod.frase_mc_10000(0.0100, 0.0099, 0.0101, True, 0.01)
    assert "fica abaixo de δ₂" in mod.frase_mc_10000(0.0098, 0.0097, 0.0099, False, 0.01)
    assert "da ordem da esperada" in mod.frase_homogeneidade(3.82, 0.43, 0.0, 4)
    assert "dispersão além da amostral" in mod.frase_homogeneidade(9.0, 0.06, 0.556, 4)
    t = mod.frase_margem_e2(2, 5, [(0, 0.01, 0.92), (2, 0.93, 1.0), (3, 1.01, 2.0)], 0.00907, 1.0)
    assert t.startswith("Com δ₂ = 1 p.p., 2 folds de 5") and "a contagem seria 0 com δ₂ entre 0,010 e 0,920 p.p." in t
    assert "acima de 0,907 p.p." in t
    assert "passa de 2 para 3 folds" in mod.frase_nivel(True, 2, 3) and "fica em 2" in mod.frase_nivel(True, 2, 2)


def test_definicao_16_robustez_do_e2_e_leitura_das_regras():
    r = {"contagem": 2, "n_folds": 5, "faixas": [(0, 0.01, 0.92), (2, 0.93, 1.0)], "contagem_90": 3,
         "contagem_convencao": {"eer_low": 4, "eer_high": 0, "ponto_medio": 2}, "contagem_10000": 2,
         "regras": {"todos os folds": "não demonstrada", "agregado estratificado": "não inferior",
                    "algum fold com Bonferroni": mod.NI_ALGUM},
         "rotulo_independent": "não inferior", "rotulo_joint": "não inferior"}
    linhas = {(l["opcao"], l["valor_alternativo"]): l for l in mod.linhas_robustez_e2(r, 1.0)}
    assert all(l["decisao_registrada"].startswith("sem regra de combinação; contagem 2 de 5")
               for l in linhas.values() if not l["opcao"].startswith("agregação"))
    assert linhas[("nível do IC", "90%")]["muda"] == "sim" and linhas[("número de réplicas", "10.000")]["muda"] == "não"
    assert linhas[("convenção de EER (só no protegido, com IC)", "EER_low")]["muda"] == "sim"
    assert linhas[("convenção de EER (só no protegido, com IC)", "ponto médio")]["muda"] == "não"
    assert linhas[("regra de combinação (D4)", "todos os folds")]["muda"] == "não"
    assert linhas[("regra de combinação (D4)", "agregado estratificado")]["muda"] == "sim"
    assert linhas[("regra de combinação (D4)", "algum fold com Bonferroni")]["muda"] == "não"
    assert linhas[("margem", "grade de 0,01 a 2,00 p.p.")]["muda"] == "sim"
    assert linhas[("agregação (para o agregado)", "joint")]["muda"] == "não"


def test_controle_c03_so_roda_com_a_saida_oficial(tmp_path):
    raiz = tmp_path / "proj"
    (raiz / "configs").mkdir(parents=True)
    (raiz / "configs" / "complementar.yaml").write_text("decisao_robustez:\n  bloco: 8\n", encoding="utf-8")
    cfg = Config({"profile": "teste", "project_root": raiz, "config_path": raiz / "configs" / "teste.yaml",
                  "synthetic": {"n_subjects": 4},
                  "paths": {"results": raiz / "results" / "teste", "artifacts": raiz / "artifacts" / "teste",
                            "manifests": raiz / "m", "pairs": raiz / "p", "splits": raiz / "s", "raw": raiz / "r"}})
    ex = comum.Execucao(cfg, mod.MODULO, rascunho=tmp_path / "rasc")
    ctl = mod.Controles(ex, 1e-12)
    linhas = [{"sistema": mod.UNPROT, "escopo": "fold0", "chave": "fmr_0.001", "limiar": 0.65, "fmr_teste": 0.001,
               "fmr_ic_low": 0.0008, "fmr_ic_high": 0.0012, "fnmr_teste": 0.11, "fnmr_ic_low": 0.09, "fnmr_ic_high": 0.13},
              {"sistema": mod.UNPROT, "escopo": mod.ESC_IND, "chave": "fmr_0.001", "limiar": None, "fmr_teste": 0.0011,
               "fmr_ic_low": 0.0009, "fmr_ic_high": 0.0013, "fnmr_teste": 0.10, "fnmr_ic_low": 0.095, "fnmr_ic_high": 0.105}]
    assert mod.conferir_c03(ex, ctl, None, linhas) == mod.NAO_CONFERIDO_C03
    assert ctl.nao_conferidos[-1]["motivo"] == mod.NAO_CONFERIDO_C03
    pasta = Path(cfg.paths.results) / "complementar" / "e1_alcance"
    pasta.mkdir(parents=True)
    c03 = [{"sistema": "cnn", "linha": "L1", "chave": "fmr_0.001", "escopo": e, "limiar": l["limiar"],
            "fmr_teste": l["fmr_teste"], "fmr_ic_inferior": l["fmr_ic_low"], "fmr_ic_superior": l["fmr_ic_high"],
            "fnmr_teste": l["fnmr_teste"], "fnmr_ic_inferior": l["fnmr_ic_low"], "fnmr_ic_superior": l["fnmr_ic_high"]}
           for e, l in (("fold0", linhas[0]), ("agregado", linhas[1]))]
    common.write_csv(pasta / "limiar_a_priori.csv", c03)
    (pasta / "PROCEDENCIA.json").write_text(json.dumps({"oficial": False, "concluida": True}), encoding="utf-8")
    assert mod.conferir_c03(ex, ctl, None, linhas) == mod.NAO_CONFERIDO_C03      # rascunho de C03 não conta
    (pasta / "PROCEDENCIA.json").write_text(json.dumps({"oficial": True, "concluida": True}), encoding="utf-8")
    assert mod.conferir_c03(ex, ctl, None, linhas).startswith("conferido")
    assert all(c["ok"] for c in ex.controles)
    c03[0]["fnmr_teste"] = 0.11 + 1e-9
    common.write_csv(pasta / "limiar_a_priori.csv", c03)
    with pytest.raises(comum.ControleDeRegressaoFalhou):
        mod.conferir_c03(ex, ctl, None, linhas)


def test_retomada_so_reaproveita_artefato_com_o_mesmo_meta(tmp_path):
    p = tmp_path / "a.npz"
    meta = {"codigo_id": "x", "entradas_sha256": {"a": "1"}, "semente": 3, "n_boot": 10, "fold": 0}
    mod._gravar_npz(p, {"k": np.arange(3.0)}, meta)
    assert mod._artefato_reaproveitavel(p, meta) is not None
    assert mod._artefato_reaproveitavel(p, {**meta, "semente": 4}) is None
    assert mod._artefato_reaproveitavel(p, {**meta, "entradas_sha256": {"a": "2"}}) is None
    assert mod._artefato_reaproveitavel(tmp_path / "nao_existe.npz", meta) is None


# ============================================================================
# Mini-projeto fabricado (ponta a ponta)
# ============================================================================

def _gravar_pares(cfg, nome: str, ids: list[str], n_img: int, **meta_extra):
    image_ids, subj, cls = [], [], []
    for si, sid in enumerate(ids):
        for eye in ("L", "R"):
            for i in range(n_img):
                image_ids.append(f"thousand/{sid}/{eye}/S5{sid}{eye}{i:02d}")
                subj.append(si)
                cls.append(2 * si + (eye == "R"))
    subj, cls = np.array(subj), np.array(cls)
    ia, ib = np.triu_indices(len(image_ids), 1)
    keep = (cls[ia] == cls[ib]) | (subj[ia] != subj[ib])
    ia, ib = ia[keep], ib[keep]
    label = (cls[ia] == cls[ib]).astype(np.int8)
    meta = {"identical_rule": layout.IDENTICAL_RULE, "impostor_rule": "exclude_same_subject", "name": nome,
            "dataset": "thousand", "n_genuine": int(label.sum()), "n_impostor": int((label == 0).sum()),
            "n_impostor_available": int((label == 0).sum()), "n_subjects": len(ids), "n_classes": 2 * len(ids),
            "n_genuine_identical_excluded": 1, "n_impostor_identical_excluded": 0, **meta_extra}
    arrays = {"image_ids": image_ids, "idx_a": ia, "idx_b": ib, "label": label, "subjects": ids,
              "subj_a": subj[ia], "subj_b": subj[ib]}
    layout.save_pairset(layout.pairs_path(cfg, nome), arrays, meta)
    return layout.load_pairs(cfg, nome), cls


def _arvore(raiz: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in raiz.rglob("*") if p.is_file()}


def _linhas_boot(escopo, analise, politica, res_grupos, semente, n_subj):
    linhas = []
    for g in ("a", "b", "diff"):
        for m, e in res_grupos[g].items():
            linhas.append({"scope": escopo, "dataset": "thousand", "analysis": analise, "nan_policy": politica, "group": g,
                           "metric": m, "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high,
                           "ci_level": e.ci_level, "std_error": e.std_error, "boot_mean": e.boot_mean, "n_boot": e.n_boot,
                           "n_valid": e.n_valid, "bootstrap_seed": semente, "n_subjects": n_subj})
    return linhas


def _linha_ni(escopo, fold, analise, eer_a, eer_b, d: bs.Estimate):
    dec = bs.noninferiority_from_estimate(d, 1.0)
    from irisauth.experiments.e1_analysis import verdict_label

    return {"scope": escopo, "fold": fold, "analysis": analise, "primary": analise == "independent" and fold is None,
            "eer_a": eer_a, "eer_b": eer_b, "diff_pp": 100 * d.estimate, "ci_low_pp": 100 * d.ci_low,
            "ci_high_pp": 100 * d.ci_high, "delta_pp": 1.0, "ci_level": 0.95, "one_sided_alpha": 0.025,
            "non_inferior": dec["non_inferior"], "superior": dec["superior"], "inferior": dec["inferior"],
            "verdict": verdict_label(dec), "n_boot": d.n_boot, "n_valid": d.n_valid}


@pytest.fixture(scope="module")
def projeto(tmp_path_factory):
    """Mini-projeto fabricado com cinco folds e os arquivos publicados do E1 e do E2."""
    from irisauth.config import load_config
    from irisauth.models.scoring import cosine_pair_scores, impostor_threshold_at_fmr
    from irisauth.protection.settings import protected_scores_path

    raiz = tmp_path_factory.mktemp("c08")
    (raiz / "configs").mkdir(parents=True)
    perfil = {"_base_": str(REPO / "configs" / "base.yaml"), "profile": "teste_c08", "project_root": str(raiz),
              "paths": {"raw": "data/raw", "manifests": "data/manifests", "splits": "data/splits", "pairs": "data/pairs",
                        "artifacts": "artifacts/teste", "results": "results/teste"},
              "synthetic": {"seed": 1}, "e1": {"n_boot": N_BOOT}, "e2": {"n_boot": N_BOOT}}
    cfg_path = raiz / "configs" / "teste_c08.yaml"
    cfg_path.write_text(yaml.safe_dump(perfil, sort_keys=False), encoding="utf-8")
    cfg = load_config(cfg_path)
    rng = np.random.default_rng(20261120)
    res_dir = Path(cfg.paths.results)
    e2_dir = res_dir / "e2" / "dados"
    pares, esc, folds_data = {}, {}, {}
    falhas_rows, e1_per_fold, hyp_per_fold = [], {}, []
    fixos: dict = {}
    for k in range(N_FOLDS):
        ids = [f"{100 + 20 * k + s:03d}" for s in range(S)]
        nome = f"thousand_test_fold{k}"
        p, cls = _gravar_pares(cfg, nome, ids, N_IMG, fold=k)
        pares[k] = p
        pares_sha = layout.file_sha256(layout.pairs_path(cfg, nome))
        centros = rng.normal(size=(2 * S, 16))
        emb = centros[cls] + 0.55 * rng.normal(size=(cls.size, 16))
        emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)
        base = layout.e1_primary_dir(cfg, k)
        base.mkdir(parents=True, exist_ok=True)
        emb_path = base / "embeddings_thousand.npz"
        np.savez_compressed(emb_path, image_ids=np.asarray(p.image_ids), embeddings=emb,
                            meta=np.asarray(json.dumps({"fold": k, "model_sha256": f"modelo-{k}"})))
        emb_sha = layout.file_sha256(emb_path)
        cnn = cosine_pair_scores(emb, p.image_ids, p)
        gen = p.label == 1
        falha = rng.random(len(p.image_ids)) < 0.1
        oi = np.where(gen, rng.uniform(0.55, 0.95, gen.size), rng.uniform(0.3, 0.7, gen.size)).astype(np.float32)
        oi[falha[p.idx_a] | falha[p.idx_b]] = np.nan
        j_st = np.clip(np.rint(64 + 48 * cnn + rng.normal(0, 4, gen.size)), 0, 128)
        j_se = np.where(gen, j_st, np.clip(np.rint(64 + rng.normal(0, 6, gen.size)), 0, 128))
        st, se = (j_st / 128).astype(np.float32), (j_se / 128).astype(np.float32)
        esc[k] = {"cnn": cnn, "openiris": oi, perf.STOLEN: st, perf.SECRET: se}
        common.save_scores(layout.scores_path(cfg, k, "cnn", nome), cnn,
                           {"system": "cnn", "pairset": nome, "model_sha256": f"modelo-{k}", "embeddings_sha256": emb_sha,
                            "pairs_sha256": pares_sha, "n_nan": 0, "fold": k})
        common.save_scores(layout.scores_path(cfg, k, "openiris", nome), oi,
                           {"system": "openiris", "pairset": nome, "pairs_sha256": pares_sha, "fold": k})
        for cen, s in (("stolen", st), ("secret", se)):
            common.save_scores(protected_scores_path(cfg, k, cen, nome), s,
                               {"system": f"biohash_{cen}", "pairset": nome, "algorithm": ALG, "scenario": cen,
                                "reference_side": "idx_a", "token_seed": "20261215", "n_bits": 128, "n_nan": 0,
                                "n_pairs": int(gen.size), "pairs_sha256": pares_sha, "embeddings_sha256": emb_sha})
        limiares = {"eer": 0.4, "fmr_0.01": impostor_threshold_at_fmr(cnn[~gen], 0.01),
                    "fmr_0.001": impostor_threshold_at_fmr(cnn[~gen], 0.001)}
        (base / "model_meta.json").write_text(json.dumps({"model_sha256": f"modelo-{k}", "thresholds": limiares}),
                                              encoding="utf-8")
        prot_lim = {"eer": 0.6, "fmr_0.01": impostor_threshold_at_fmr(st[~gen], 0.01),
                    "fmr_0.001": impostor_threshold_at_fmr(st[~gen], 0.001)}
        (base / "protected_thresholds.json").write_text(json.dumps({
            "model_sha256": f"modelo-{k}", "embeddings_sha256": emb_sha, "token_seed": "20261215", "algorithm": ALG,
            "cosine_thresholds": limiares, "by_bits": {"128": {"scenarios": {"stolen": {"thresholds": prot_lim}}}}}),
            encoding="utf-8")
        if k == 0:
            fixos["c8_limiares_cosseno_fold0"] = [float(limiares["fmr_0.01"]), float(limiares["fmr_0.001"])]
            fixos["c4e_fold0_n_genuine_n_impostor"] = [int(gen.sum()), int((~gen).sum())]
        nan_g = int(np.isnan(oi[gen]).sum())
        nan_i = int(np.isnan(oi[~gen]).sum())
        for sistema, n_sem, ng, ni_ in (("cnn", 0, 0, 0), ("openiris", int(falha.sum()), nan_g, nan_i)):
            falhas_rows.append({"fold": k, "dataset": "thousand", "pairset": nome, "system": sistema,
                                "n_images": len(p.image_ids), "n_images_without_template": n_sem, "rate": n_sem / len(p.image_ids),
                                "n_genuine_not_compared": ng, "n_impostor_not_compared": ni_})
        sist = {}
        for sistema, s in (("cnn", cnn), ("openiris", oi)):
            g_, i_ = bio.split_scores(s, p.label)
            sist[sistema] = {"metrics": {"reject": bio.eer_details(g_, i_, "reject")}}
        e1_per_fold[str(k)] = {"thousand": {"systems": sist}}
        folds_data[k] = {"score_a": cnn, "score_b": oi, "label": p.label, "subj_a": p.subj_a, "subj_b": p.subj_b,
                         "subjects": p.subjects}
    # ---------------- E1 publicado (mesmas funções e sementes do E1)
    kw = dict(metrics=METRICAS, n_boot=N_BOOT, ci_level=0.95, nan_policy="reject", n_folds=N_FOLDS)
    r_ind, agg_ind = bs.paired_bootstrap_folds(folds_data, seed=20261215, mode="independent", **kw)
    r_joint, agg_joint = bs.paired_bootstrap_folds(folds_data, seed=2478414784, mode="joint", **kw)
    r_com = {}
    for k in range(N_FOLDS):
        a32, b32, miss = mod.mascarar_pares_em_comum(esc[k]["cnn"], esc[k]["openiris"])
        r_com[k] = bs.paired_bootstrap(a32, b32, pares[k].label, pares[k].subj_a, pares[k].subj_b, metrics=METRICAS,
                                       n_boot=N_BOOT, seed=SEMENTES[k], ci_level=0.95, nan_policy="omit", n_subjects=S)
        gen = pares[k].label == 1
        cp = {"eer_a": r_com[k].a["eer"].estimate, "eer_b": r_com[k].b["eer"].estimate,
              "n_genuine_used": int((gen & ~miss).sum()), "n_impostor_used": int((~gen & ~miss).sum()),
              "n_genuine": int(gen.sum()), "n_impostor": int((~gen).sum())}
        hyp_per_fold.append({"fold": k, "common_pairs": cp})
        if k == 0:
            fixos["c5_fold0_usados"] = [cp["n_genuine_used"], cp["n_impostor_used"]]
    agg_com = bs.aggregate_repetitions([r_com[k] for k in range(N_FOLDS)], 0.95, mode="independent")
    boot_rows, ni_rows, rep_cols = [], [], {"replica": list(range(N_BOOT))}
    for k in range(N_FOLDS):
        for analise, res, pol, sem in (("independent", r_ind[k], "reject", SEMENTES[k]),
                                       ("joint", r_joint[k], "reject", 2478414784), ("common", r_com[k], "omit", SEMENTES[k])):
            boot_rows += _linhas_boot(f"fold{k}", analise, pol, {"a": res.a, "b": res.b, "diff": res.diff}, sem, S)
        for analise, res in (("independent", r_ind[k]), ("common", r_com[k])):
            ni_rows.append(_linha_ni(f"fold{k}", k, analise, res.a["eer"].estimate, res.b["eer"].estimate, res.diff["eer"]))
        rep_cols[f"fold{k}_independent"] = r_ind[k].diff["eer"].samples.tolist()
        rep_cols[f"fold{k}_joint"] = r_joint[k].diff["eer"].samples.tolist()
    for analise, agg, pol in (("independent", agg_ind, "reject"), ("joint", agg_joint, "reject"), ("common", agg_com, "omit")):
        boot_rows += _linhas_boot("aggregate", analise, pol, agg.groups, None, None)
        ea = float(np.mean(agg.per_repetition["a"]["eer"]))
        eb = float(np.mean(agg.per_repetition["b"]["eer"]))
        ni_rows.append(_linha_ni("aggregate", None, analise, ea, eb, agg.diff["eer"]))
    rep_cols["aggregate_independent"] = agg_ind.diff["eer"].samples.tolist()
    rep_cols["aggregate_joint"] = agg_joint.diff["eer"].samples.tolist()
    csv_dir = res_dir / "e1" / "csv"
    common.write_csv(csv_dir / "bootstrap.csv", boot_rows)
    common.write_csv(csv_dir / "nao_inferioridade.csv", ni_rows)
    common.write_csv(csv_dir / "falhas_extracao.csv", falhas_rows)
    common.write_csv(csv_dir / "bootstrap_replicas_diferenca_eer.csv",
                     [{c: rep_cols[c][i] for c in rep_cols} for i in range(N_BOOT)], list(rep_cols))
    common.write_json(res_dir / "e1" / "e1_summary.json", {"per_fold": e1_per_fold, "hypothesis": {"per_fold": hyp_per_fold}})
    di, dj, dc = agg_ind.diff["eer"], agg_joint.diff["eer"], agg_com.diff["eer"]
    fixos["c2_aggregate_independent_ic_pp"] = [100 * di.ci_low, 100 * di.ci_high]
    fixos["c2_aggregate_joint_ic_pp"] = [100 * dj.ci_low, 100 * dj.ci_high]
    fixos["c5_agregado_common_pp"] = {"diff_pp": 100 * dc.estimate, "ci_low_pp": 100 * dc.ci_low,
                                      "ci_high_pp": 100 * dc.ci_high}
    d2 = r_com[2].diff["eer"]
    fixos["c5_fold2_diff_eer"] = {"estimate": d2.estimate, "ci_low": d2.ci_low, "ci_high": d2.ci_high,
                                  "std_error": d2.std_error}
    # ---------------- E2 publicado (mesmas funções de e2_performance)
    hip_rows, boots, metricas_e2, lim_sup = [], {}, {}, []
    for k in range(N_FOLDS):
        p = pares[k]
        nome = p.name
        scores = {perf.UNPROTECTED: esc[k]["cnn"], perf.SECRET: esc[k][perf.SECRET], perf.STOLEN: esc[k][perf.STOLEN]}
        met = perf.evaluate_systems(scores, p.label, ALVOS, "reject")
        boot, dec = {}, {}
        for prot, ref in perf.COMPARISONS:
            boot[prot], dec[prot] = perf.hypothesis_test(scores[prot], scores[ref], p, delta_pp=1.0, fmr_targets=ALVOS,
                                                         n_boot=N_BOOT, seed=SEMENTES[k], ci_level=0.95,
                                                         nan_policy="reject")
        boots[k] = boot
        pasta = e2_dir / "por_repeticao" / f"fold{k}"
        pasta.mkdir(parents=True, exist_ok=True)
        perf._save_bootstrap(pasta / "bootstrap.npz", boot)
        emb_sha = layout.file_sha256(layout.e1_primary_dir(cfg, k) / "embeddings_thousand.npz")
        resumo = {"fold": k, "n_genuine": p.n_genuine, "n_impostor": p.n_impostor,
                  "inputs": {"bootstrap_seed": SEMENTES[k], "embeddings_sha256": emb_sha,
                             "pairs_sha256": layout.file_sha256(layout.pairs_path(cfg, nome)), "token_seed": "20261215",
                             "algorithm": ALG, "n_bits": 128},
                  "metrics": {s: perf._summary_row(k, s, None if s == perf.UNPROTECTED else 128, m) for s, m in met.items()},
                  "bootstrap": {s: r.to_dict() for s, r in boot.items()}}
        metricas_e2[k] = resumo["metrics"]
        common.write_json(pasta / "desempenho.json", resumo)
        det_rows = []
        for s in perf.SYSTEMS:
            g_, i_ = bio.split_scores(scores[s], p.label)
            pts = bio.det_points(g_, i_, "reject", max_points=None if s != perf.UNPROTECTED else 50)
            det_rows += [{"fold": k, "system": s, "threshold": t, "fmr": a, "fnmr": b}
                         for t, a, b in zip(pts["thresholds"], pts["fmr"], pts["fnmr"])]
        e2_common.write_csv(pasta / "det.csv", det_rows, ["fold", "system", "threshold", "fmr", "fnmr"])
        for prot, _ in perf.COMPARISONS:
            for m in METRICAS:
                d = boot[prot].diff[m]
                hip_rows.append({"fold": k, "scope": "fold", "mode": None, "protected_system": prot, "metric": m,
                                 "estimate_protected": boot[prot].a[m].estimate,
                                 "estimate_unprotected": boot[prot].b[m].estimate, "diff": d.estimate, "ci_low": d.ci_low,
                                 "ci_high": d.ci_high, "ci_level": 0.95, "n_boot": d.n_boot, "n_valid": d.n_valid,
                                 "delta_pp": 1.0 if m == "eer" else None, "role": "teste"})
        lim_sup.append(boot[perf.STOLEN].diff["eer"].ci_high)
        if k == 0:
            fixos["c3_desvio_padrao_eer_stolen_fold0"] = boot[perf.STOLEN].diff["eer"].std_error
            m0 = resumo["metrics"][perf.STOLEN]
            fixos["c4g_fold0_stolen"] = {"eer": m0["eer"], "eer_low": m0["eer_low"], "eer_high": m0["eer_high"],
                                         "limiar_fmr_0.001": m0["threshold_at_fmr_0.001"]}
    fixos["c3_lim_sup_eer_stolen_por_fold"] = [float(x) for x in lim_sup]
    agregado = {}
    for prot, _ in perf.COMPARISONS:
        loaded = [perf._load_bootstrap(e2_dir / "por_repeticao" / f"fold{k}" / "bootstrap.npz")[prot] for k in range(N_FOLDS)]
        ind = bs.aggregate_repetitions(loaded, 0.95, mode="independent")
        reps = [{"score_a": esc[k][prot], "score_b": esc[k]["cnn"], "label": pares[k].label, "subj_a": pares[k].subj_a,
                 "subj_b": pares[k].subj_b, "subjects": pares[k].subjects} for k in range(N_FOLDS)]
        _, jo = bs.paired_bootstrap_repetitions(reps, metrics=METRICAS, n_boot=N_BOOT, seed=20261215, ci_level=0.95,
                                                nan_policy="reject", mode="joint")
        agregado[prot] = {}
        for modo, res in (("independent", ind), ("joint", jo)):
            agregado[prot][modo] = {g: {m: res.groups[g][m].to_dict() for m in METRICAS} for g in ("a", "b", "diff")}
            agregado[prot][modo]["meta"] = res.meta
            for m in METRICAS:
                d = res.diff[m]
                hip_rows.append({"fold": None, "scope": "agregado", "mode": modo, "protected_system": prot, "metric": m,
                                 "estimate_protected": res.a[m].estimate, "estimate_unprotected": res.b[m].estimate,
                                 "diff": d.estimate, "ci_low": d.ci_low, "ci_high": d.ci_high, "ci_level": 0.95,
                                 "n_boot": d.n_boot, "n_valid": d.n_valid, "delta_pp": 1.0 if m == "eer" else None,
                                 "role": "teste"})
            if prot == perf.STOLEN:
                chave = "c3_agregado_independent_eer_stolen_ic" if modo == "independent" else "c4i_joint_eer_stolen_ic"
                fixos[chave] = [res.diff["eer"].ci_low, res.diff["eer"].ci_high]
    common.write_json(e2_dir / "desempenho_agregado.json", {"aggregate": agregado})
    e2_common.write_csv(e2_dir / "hipotese.csv", hip_rows)
    fixos["c10_soma_genuinos_identicos_excluidos"] = N_FOLDS
    fixos["c10_imagens_por_fold"] = len(pares[0].image_ids)
    # ---------------- seção do bloco no mini-projeto (a real, com os tamanhos fabricados)
    secao = _secao_real()
    secao["registrado"]["n_boot"] = N_BOOT
    secao["registrado"]["n_individuos_por_fold"] = S
    secao["registrado"]["n_individuos_uniao"] = S * N_FOLDS
    secao["replicas"]["registradas"] = N_BOOT
    secao["replicas"]["sensibilidade"] = N_SENS
    secao["linhas_por_bloco"] = 16
    secao["valores_fixados_nos_controles"] = json.loads(json.dumps(fixos))
    (raiz / "configs" / "complementar.yaml").write_text(yaml.safe_dump({"decisao_robustez": secao}, sort_keys=False),
                                                       encoding="utf-8")
    return {"raiz": raiz, "config": cfg_path, "cfg": cfg, "pares": pares, "esc": esc, "boots": boots,
            "metricas_e2": metricas_e2, "hip": e2_dir / "hipotese.csv"}


def _ler_csv(p: Path) -> list[dict]:
    return comum.linhas_csv(p)


def test_ponta_a_ponta_controles_passam_e_nada_sai_da_pasta_do_bloco(projeto, tmp_path):
    raiz = projeto["raiz"]
    antes = _arvore(raiz)
    rasc = tmp_path / "rasc"
    assert mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc)]) == 0
    assert _arvore(raiz) == antes                               # nada é gravado no projeto (nem em results/ nem em artifacts/)
    out = rasc / mod.MODULO
    proc = json.loads((out / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] and not proc["oficial"] and not proc["resultado_experimental"]
    assert all(c["ok"] for c in proc["controles_de_regressao"])
    nomes = " ".join(c["nome"] for c in proc["controles_de_regressao"])
    for prefixo in ("C1 ", "C2 ", "C3 ", "C4a ", "C4b ", "C4c ", "C4d ", "C4e ", "C4f ", "C4g ", "C4h ", "C4i ", "C5 ",
                    "C6 ", "C7 ", "C8 ", "C9 ", "C10 ", "C11 "):
        assert prefixo in nomes, prefixo
    for cen in (mod.STOLEN, mod.SECRET):                        # controle 4i nos dois cenários
        assert f"C4i {cen}: U = n_union_subjects" in nomes
    assert "valor da especificação" in nomes                    # os números fixados no texto também são conferidos
    resumo = json.loads((out / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["c03"] == mod.NAO_CONFERIDO_C03 and resumo["completo"]
    for nome in ("relatorio.md", "reproducao_hipotese_e2.csv", "margem_grade.csv", "margem_minima.csv", "convencoes_eer.csv",
                 "diagnostico_folds_e2.csv", "heterogeneidade_e2.json", "poder_e2.csv", "erro_monte_carlo.csv",
                 "limites_10000.csv", "regras.csv", "robustez_escolhas.csv", "multiverso.csv",
                 "replicas_pares_em_comum_diferenca_eer.csv", "e2_ponto_de_operacao.csv", "e2_desfechos_lado_a_lado.csv",
                 "e2_transferencia_limiar.csv", "precisao.csv", "fluxo_unidades.csv", "hierarquia_analises.csv", "bca.csv",
                 "fig_nao_inferioridade_dois_paineis.png", "fig_e2_limites_por_fold.png"):
        assert (out / nome).is_file(), nome
    for p in out.glob("*.csv"):                                 # regra 3 do plano: rótulo em toda tabela
        linhas_csv = _ler_csv(p)
        assert linhas_csv and all(r[mod.COLUNA_ROTULO] == proc["rotulo"] for r in linhas_csv), p.name
        assert comum.ROTULO in proc["rotulo"]
    assert {r["rotulo"] for r in _ler_csv(out / "margem_grade.csv")} <= {"não inferior", "não demonstrada",
                                                                         "A inferior a B por mais que δ",
                                                                         "A inferior a B por mais que δ (nos pares "
                                                                         "comparáveis por B)", "inconclusivo"}
    art = out / "artefatos"
    for nome in [f"e2_replicas_1000_fold{k}.npz" for k in range(5)] + [f"e2_replicas_10000_fold{k}.npz" for k in range(5)] + [
            "e2_replicas_joint_1000.npz", "e1_pares_em_comum_replicas.npz", "jackknife.npz"]:
        with np.load(art / nome, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            assert {"codigo_id", "entradas_sha256", "semente", "n_boot", "fold"} <= set(meta), nome
            if nome.startswith("e2_replicas_1000_"):
                assert "biohash_stolen__a__eer_low" in z.files and "biohash_secret__a__fnmr_fmr_igual@0.001" in z.files
    # Definição 10: a reprodução por histogramas bate em todas as linhas (folds e dois agregados).
    repro = _ler_csv(out / "reproducao_hipotese_e2.csv")
    assert len(repro) == (5 + 2) * 2 * 3 * 3 and all(r["ok"] == "true" for r in repro)
    # Definição 3: 26 vetores (R1, R2, R3, R4 com agregado, R5, R6 com agregado) × 2 níveis × 200 margens.
    grade = _ler_csv(out / "margem_grade.csv")
    assert len(grade) == 26 * 2 * 200
    hip = _ler_csv(projeto["hip"])
    m = sum(1 for r in hip if r["scope"] == "fold" and r["protected_system"] == mod.STOLEN and r["metric"] == "eer"
            and float(r["ci_high"]) < 0.01)
    l100 = [r for r in grade if r["experimento"] == "E2" and r["replicas"] == "40" and r["nivel"] == "0.95"
            and float(r["delta_pp"]) == 1.0]
    assert l100 and all(int(r["contagem_folds"]) == m for r in l100)
    assert all(r["contagem_folds"] == "" for r in grade if r["experimento"] == "E1")
    # Definição 9: 6 linhas com 1.000 réplicas (com o joint) e 5 com 10.000.
    regras = _ler_csv(out / "regras.csv")
    assert len(regras) == 11 and sum(r["regra"] == "agregado estratificado (joint)" for r in regras) == 1
    # Definição 16: multiverso sem contagem nem proporção; E1 26 combinações, E2 104.
    multi = _ler_csv(out / "multiverso.csv")
    assert sum(r["experimento"] == "E1" for r in multi) == 26 and sum(r["experimento"] == "E2" for r in multi) == 104
    rob = _ler_csv(out / "robustez_escolhas.csv")
    assert any(r["muda"] == "sem IC" and r["deslocamento_pp"] != "" for r in rob)
    assert {r["decisao_registrada"] for r in rob if r["experimento"] == "E2" and r["opcao"] == "margem"} == {
        f"sem regra de combinação; contagem {m} de 5"}
    # Definição 8: 13 vetores do E1 × 4 quantis + 13 do E2 × 5.
    assert len(_ler_csv(out / "erro_monte_carlo.csv")) == 13 * 4 + 13 * 5
    # Definição 15: a linha unprotected do fold 1 é rates_at_threshold nos limiares de model_meta.json.
    tr = _ler_csv(out / "e2_transferencia_limiar.csv")
    lim = json.loads((layout.e1_primary_dir(projeto["cfg"], 0) / "model_meta.json").read_text())["thresholds"]["fmr_0.001"]
    g_, i_ = bio.split_scores(projeto["esc"][0]["cnn"], projeto["pares"][0].label)
    fmr, fnmr = bio.rates_at_threshold(g_, i_, lim, "reject")
    r0 = next(r for r in tr if r["sistema"] == mod.UNPROT and r["escopo"] == "fold0" and r["chave"] == "fmr_0.001")
    assert float(r0["fmr_teste"]) == pytest.approx(fmr, abs=1e-12) and float(r0["fnmr_teste"]) == pytest.approx(fnmr, abs=1e-12)
    sec = [r for r in tr if r["sistema"] == mod.SECRET and r["escopo"].startswith("fold")]
    stl = {(r["escopo"], r["chave"]): r["fnmr_teste"] for r in tr if r["sistema"] == mod.STOLEN}
    assert all(r["fnmr_teste"] == stl[(r["escopo"], r["chave"])] for r in sec)      # FNMR do secreto = comprometido
    assert all(r["rotulo"] == "limiar do MVP com token secreto" for r in sec)
    # Definição 13: a linha de ponto conservador do protegido repete desempenho.json.
    op = _ler_csv(out / "e2_ponto_de_operacao.csv")
    o0 = next(r for r in op if r["sistema"] == mod.STOLEN and r["escopo"] == "fold0" and float(r["alvo"]) == 0.001)
    assert float(o0["fnmr_conservadora"]) == projeto["metricas_e2"][0][mod.STOLEN]["fnmr_at_fmr_0.001"]
    assert float(o0["fnmr_fmr_igual"]) <= float(o0["fnmr_conservadora"])
    # Definições 18 e 19.
    fluxo = _ler_csv(out / "fluxo_unidades.csv")
    assert len(fluxo) == 6 and fluxo[-1]["fold_relatorio"] == "total" and int(fluxo[-1]["genuinos_identicos_excluidos"]) == 5
    assert len(_ler_csv(out / "hierarquia_analises.csv")) == len(mod.HIERARQUIA) == 15
    texto = (out / "relatorio.md").read_text(encoding="utf-8")
    for trecho in (comum.ROTULO, mod.FRASE_PRECISAO, mod.DECLARACAO_MULTIPLICIDADE, mod.FRASE_FVC, mod.AVISO_BCA,
                   mod.FRASE_MULTIVERSO, mod.FRASE_CICLO, f"O cálculo por histogramas reproduz as {N_BOOT} réplicas",
                   "a escolha é a D4", "A decisão registrada do E1 muda com:", mod.NAO_CONFERIDO_C03):
        assert trecho in texto, trecho


def test_ponta_a_ponta_divergencia_para_a_execucao(projeto, tmp_path):
    hip = projeto["hip"]
    original = hip.read_text(encoding="utf-8")
    linhas = _ler_csv(hip)
    for r in linhas:
        if r["fold"] == "0" and r["protected_system"] == mod.STOLEN and r["metric"] == "eer":
            r["ci_high"] = repr(float(r["ci_high"]) + 1e-9)
    try:
        e2_common.write_csv(hip, linhas, list(linhas[0]))
        rasc = tmp_path / "rasc"
        with pytest.raises(comum.ControleDeRegressaoFalhou, match="C3 Fold 1 biohash_stolen diff eer: ci_high"):
            mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc)])
    finally:
        hip.write_text(original, encoding="utf-8")
    out = rasc / mod.MODULO
    proc = json.loads((out / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is False and proc["controles_de_regressao"][-1]["ok"] is False
    assert not list(out.glob("*.csv")) and not list(out.glob("*.png")) and not (out / "artefatos").exists()
    texto = (out / "relatorio.md").read_text(encoding="utf-8")
    assert "Controle de regressão falhou" in texto and "Nenhum número novo foi gravado" in texto


def test_fase_b_falha_no_controle_9_nao_grava_artefato_do_fold(projeto, tmp_path, monkeypatch):
    """Fase B: os controles 4, 7 e 9 vêm antes de gravar o artefato do fold; uma falha no 9 para sem gravá-lo."""
    original = mod.Controles.vetor

    def vetor(self, nome, obtido, esperado, fonte, tol=None):
        if nome.startswith("C9 "):
            obtido = np.asarray(obtido, dtype=np.float64) + 1.0
        return original(self, nome, obtido, esperado, fonte, tol)

    monkeypatch.setattr(mod.Controles, "vetor", vetor)
    rasc = tmp_path / "rasc"
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="C9 Fold 1"):
        mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0"])
    out = rasc / mod.MODULO
    assert json.loads((out / "PROCEDENCIA.json").read_text(encoding="utf-8"))["concluida"] is False
    assert not (out / "artefatos" / "e2_replicas_1000_fold0.npz").exists()
    assert not (out / "artefatos" / "e2_replicas_10000_fold0.npz").exists()
    assert not list(out.glob("*.csv"))


def test_folds_so_com_rascunho(projeto):
    with pytest.raises(comum.ErroComplementar, match="--folds só é aceito com --rascunho"):
        mod.main(["--config", str(projeto["config"]), "--folds", "0"])


def test_rascunho_com_folds_parciais_e_retomada_das_10000_replicas(projeto, tmp_path):
    rasc = tmp_path / "rasc"
    args = ["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0"]
    assert mod.main(args) == 0
    out = rasc / mod.MODULO
    resumo = json.loads((out / "resumo.json").read_text(encoding="utf-8"))
    assert not resumo["completo"] and resumo["folds_recalculados"] == [0] and resumo["reaproveitado_10000"] == []
    assert any("C4i" in n["controle"] for n in resumo["nao_conferidos"])
    grade = _ler_csv(out / "margem_grade.csv")
    assert not any(r["leitura"] == mod.LEITURA_COMUM and r["escopo"] == mod.ESC_IND for r in grade)
    assert not any(r["escopo"] == mod.ESC_JOINT and r["experimento"] == "E2" for r in grade)
    assert (out / "artefatos" / "e2_replicas_10000_fold0.npz").is_file()
    assert not (out / "artefatos" / "e2_replicas_joint_1000.npz").exists()
    assert mod.main(args) == 0                                  # retomada: mesmo meta e prefixo igual a R4
    resumo = json.loads((out / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["reaproveitado_10000"] == ["Fold 1"]
