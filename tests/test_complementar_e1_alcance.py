"""Testes do bloco C03 (``irisauth.experiments.complementar.e1_alcance``) e do módulo compartilhado ``validacao_b``.

Cada teste confere uma definição da especificação
(``docs/registros/plano_analises_complementares_20261119/C03_e1_alcance.md``) num caso cujo resultado se sabe de
antemão, ou um controle de regressão. Tudo com dados FABRICADOS em pastas temporárias: um mini-projeto com cinco
folds de 16 indivíduos, iris codes sintéticos (o casador real do projeto calcula os escores de B), escores
fabricados de A, da ResNet50 e das ablações, e CSV "publicados" gerados com as mesmas funções de
``irisauth.metrics`` que o E1 usa. Nenhum dado real é lido.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.experiments import common
from irisauth.experiments.complementar import comum, e1_alcance as mod, validacao_b
from irisauth.metrics import biometric as bio
from irisauth.metrics import bootstrap as bs
from test_metrics_bootstrap import simulate  # dados sintéticos de tests/test_metrics_bootstrap.py (dependência D2)

REPO = Path(__file__).resolve().parents[1]
N_FOLDS = 5
S_TESTE = 16          # indivíduos de teste por fold (impostores: 12.000 por fold)
S_VAL = 6             # indivíduos de validação por fold
N_IMG = 5             # imagens por olho
N_BOOT = 200
SHAPE = (4, 32, 1, 2)  # forma do iris code sintético (256 bits)


# ============================================================================
# Definições puras
# ============================================================================

def test_definicao_2_linhas_e_mascara():
    s_a = np.array([0.9, 0.8, 0.1, 0.2], dtype=np.float32)
    s_b = np.array([0.7, np.nan, 0.3, np.nan], dtype=np.float32)
    s_r = np.array([0.6, 0.5, 0.4, 0.3], dtype=np.float32)
    lin = mod.vetores_das_linhas(s_a, s_b, s_r)
    assert lin["L1"][1] == "reject" and lin["L2"][1] == "reject" and lin["L6"][1] == "reject"
    assert all(lin[k][1] == "omit" for k in ("L3", "L4", "L5", "L7"))
    f32 = lambda v: np.array(v, dtype=np.float32)  # noqa: E731
    np.testing.assert_array_equal(lin["L3"][0], s_b)
    np.testing.assert_array_equal(lin["L4"][0], f32([0.9, np.nan, 0.1, np.nan]))
    np.testing.assert_array_equal(lin["L5"][0], f32([np.nan, 0.8, np.nan, 0.2]))
    np.testing.assert_array_equal(lin["L7"][0], f32([0.6, np.nan, 0.4, np.nan]))
    assert lin["L4"][0].dtype == np.float32
    # L4 e L5 particionam L1 (controle C16).
    assert np.array_equal(np.isnan(lin["L4"][0]), ~np.isnan(lin["L5"][0]))
    np.testing.assert_array_equal(mod.mascarar(s_a, np.isnan(s_b)), lin["L4"][0])


def test_definicao_4_nomes_das_metricas():
    params = _secao_real()
    assert mod.metricas_do_bloco(params) == ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "fnmr@fmr=0.0001",
                                             "fnmr@fmr=1e-05", "auc")
    ruim = dict(params, metricas_bootstrap=["eer", "auc"])
    with pytest.raises(comum.ErroComplementar):
        mod.metricas_do_bloco(ruim)


def test_definicao_5_grade_do_cruzamento_no_tamanho_real():
    N = 7_960_000
    g = mod.grade_cruzamento(N, 1e-5, 1e-2)
    assert g.size == 79_522                         # "com 79.522 pontos por fold"
    assert g[0] == 1e-5 and g[1] == 80 / N and g[-1] == 79_600 / N == 0.01
    assert np.all(np.diff(g) > 0)
    assert mod.fa_tolerados(1e-5, N) == 79          # "79 em 10⁻⁵"
    for j in (80, 796, 7_960, 79_600, 12_345):
        assert mod.fa_tolerados(j / N, N) == j      # "e j em j/N"
    # A FNMR conservadora num alvo f é a mesma do ponto j(f)/N da grade (base do controle C10).
    rng = np.random.default_rng(3)
    imp = rng.normal(0, 1, 12_000)
    gen = rng.normal(2, 1, 300)
    for alvo in (0.01, 0.001, 0.0001):
        j = mod.fa_tolerados(alvo, imp.size)
        a = bio.roc_at_fmr(gen, imp, [alvo, j / imp.size], "reject")["fnmr"]
        assert a[0] == a[1]


@pytest.mark.parametrize("d, situacao, fx, fm, t", [
    ([-1, -1, -1, -1], "S1", None, 0.1, 0),
    ([0, 1, 2, 0], "S2", 0.4, None, 0),            # empate (D = 0) conta contra A
    ([2, 1, -1, -1], "S3", 0.2, 0.3, 1),
    ([-1, -1, 0, 3], "S4", 0.4, 0.1, 1),
    ([1, -1, 1, -1], "S5", 0.3, 0.2, 3),
])
def test_definicao_5_funcionais_e_situacoes(d, situacao, fx, fm, t):
    grade = np.array([0.1, 0.2, 0.3, 0.4])
    f = mod.funcionais_cruzamento(np.array(d, dtype=float), grade, 10)
    assert f["situacao"] == situacao and f["trocas_de_sinal"] == t
    assert (math.isnan(f["fmr_cruzamento"]) if fx is None else f["fmr_cruzamento"] == fx)
    assert (math.isnan(f["fmr_primeira_a_menor"]) if fm is None else f["fmr_primeira_a_menor"] == fm)
    if fx is not None:
        assert f["fa_tolerados_cruzamento"] == math.floor(fx * 10 * (1 + bio.FMR_REL_TOL))


def test_definicao_5_localizacao_em_seis_pontos():
    T6 = [0.01, 0.001, 0.0005, 0.0002, 0.0001, 0.00001]
    assert mod.faixa_seis_pontos(T6, [-1, -1, -0.5, 0.2, 1, 2]) == (0.0002, 0.0005)
    assert mod.faixa_seis_pontos(T6, [-1, -1, -1, -1, -1, -1]) == (mod.ABAIXO_DO_MENOR, 0.00001)
    assert mod.faixa_seis_pontos(T6, [0.0, -1, -1, -1, -1, -1]) == (mod.SEM_F_SUP, mod.SEM_F_SUP)
    # Só conta a sequência contínua a partir do maior alvo: um D < 0 isolado mais abaixo não estende f_sup.
    assert mod.faixa_seis_pontos(T6, [-1, 0.5, -1, -1, -1, -1]) == (0.001, 0.01)
    assert [mod.nome_coluna_d(a) for a in T6] == ["d_1", "d_0_1", "d_0_05", "d_0_02", "d_0_01", "d_0_001"]


def _estrutura_pequena():
    """4 indivíduos; genuínos e impostores com escores fixos (resultado conhecido de antemão)."""
    label = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    subj_a = np.array([0, 0, 1, 2, 0, 0, 0, 1, 1, 2, 0, 1], dtype=np.int32)
    subj_b = np.array([0, 0, 1, 2, 1, 1, 2, 2, 3, 3, 3, 2], dtype=np.int32)
    score = np.array([0.9, 0.4, np.nan, 0.8, 0.7, 0.75, 0.2, np.nan, 0.6, 0.1, 0.65, 0.3])
    return score, label, subj_a, subj_b, mod.Estrutura.de_pares(label, subj_a, subj_b, 4)


def test_definicao_6_contagens_e_suporte_num_limiar():
    score, label, sa, sb, est = _estrutura_pequena()
    # Limiar 0.6: FA = impostores com escore >= 0.6 = {0.7, 0.75 (par 0-1), 0.6 (1-3), 0.65 (0-3)} = 4, de 3 pares.
    c = mod.contagens_no_limiar(score, est, "reject", 0.6)
    r = mod.resumo_de_suporte(c, n_maiores=2, minimo=3)
    assert r["falsos_aceites"] == 4 == c.fa_direto and r["pares_individuos_fa"] == 3
    assert r["impostores_denominador"] == 8 and r["pares_individuos_denominador"] == 6
    assert r["fmr_realizada"] == 4 / 8
    assert r["fracao_10_maiores"] == pytest.approx(3 / 4)          # 2 maiores: par 0-1 (2) + um de 1
    # reject: o genuíno sem escore conta como FNM; FNM = {0.4, nan} = 2 de 4 genuínos, 2 indivíduos (0 e 1).
    assert (r["genuinos_denominador"], r["fnm"], r["individuos_com_fnm"], r["individuos_denominador"]) == (4, 2, 2, 3)
    assert r["fnmr"] == 0.5 and r["suporte_suficiente"] is True
    g, i = bio.split_scores(score, label)
    np.testing.assert_allclose(bio.rates_at_threshold(g, i, 0.6, "reject"), (r["fmr_realizada"], r["fnmr"]))
    # omit: os sem escore saem do numerador e do denominador.
    c = mod.contagens_no_limiar(score, est, "omit", 0.6)
    r = mod.resumo_de_suporte(c, minimo=4)
    assert (r["impostores_denominador"], r["genuinos_denominador"], r["fnm"]) == (7, 3, 1)
    assert r["suporte_suficiente"] is False
    np.testing.assert_allclose(bio.rates_at_threshold(g, i, 0.6, "omit"), (r["fmr_realizada"], r["fnmr"]))
    # Limiar +inf: nenhum falso aceite; fração dos maiores fica vazia.
    r = mod.resumo_de_suporte(mod.contagens_no_limiar(score, est, "reject", np.inf))
    assert r["falsos_aceites"] == 0 and math.isnan(r["fracao_10_maiores"])


def test_definicao_6_fracao_dos_maiores_e_agregado():
    assert mod.fracao_dos_maiores(np.array([5, 0, 3]), 10) == 1.0          # p_FA ≤ 10 vale 1
    assert math.isnan(mod.fracao_dos_maiores(np.zeros(4), 10))
    v = np.arange(1, 21, dtype=float)                                       # 20 pares, total 210
    assert mod.fracao_dos_maiores(v, 10) == pytest.approx(sum(range(11, 21)) / 210)
    f1 = {"impostores_denominador": 10, "pares_individuos_denominador": 4, "falsos_aceites": 3,
          "pares_individuos_fa": 31, "genuinos_denominador": 5, "individuos_denominador": 2, "fnm": 1,
          "individuos_com_fnm": 1, "fmr_realizada": 0.3, "fnmr": 0.2, "suporte_suficiente": True,
          "_fa_pares": np.array([2.0, 1.0])}
    f2 = dict(f1, pares_individuos_fa=12, suporte_suficiente=False, fmr_realizada=0.1, fnmr=0.4,
              _fa_pares=np.array([5.0]))
    a = mod.agregar_suporte([f1, f2], n_maiores=2)
    assert a["falsos_aceites"] == 6 and a["pares_individuos_fa"] == 43 == a["soma_p_fa"]
    assert a["suporte_suficiente"] is False and a["menor_p_fa_fold"] == 12          # regra (a): todos os folds
    assert a["fmr_realizada"] == pytest.approx(0.2) and a["fnmr"] == pytest.approx(0.3)   # taxas: média dos folds
    assert a["fracao_10_maiores"] == pytest.approx(7 / 8)                            # recalculada sobre a união


def test_definicao_6_limite_de_30_pares():
    rng = np.random.default_rng(11)
    S = 12
    label, sa, sb = _pares_completos(S, 3)
    est = mod.Estrutura.de_pares(label, sa, sb, S)
    score = rng.normal(0, 1, label.size)
    score[label == 1] += 3
    score[rng.random(label.size) < 0.05] = np.nan
    for politica in ("reject", "omit"):
        r = mod.limite_30(score, est, politica, minimo=30)
        imp = score[label == 0]
        pares = est.i_par
        fin = ~np.isnan(imp)
        # Força bruta: maior escore impostor observado s com >= 30 pares distintos entre os >= s.
        candidatos = np.sort(np.unique(imp[fin]))[::-1]
        esperado = next(s for s in candidatos if np.unique(pares[fin & (imp >= s)]).size >= 30)
        assert r["limiar_t30"] == esperado and r["pares_t30"] >= 30
        acima = candidatos[candidatos > esperado]
        if acima.size:
            assert np.unique(pares[fin & (imp >= acima.min())]).size < 30
        den = imp.size if politica == "reject" else int(fin.sum())
        assert r["f30"] == r["falsos_aceites_t30"] / den
    menos = mod.limite_30(score, est, "omit", minimo=10_000)
    assert math.isnan(menos["f30"])


@pytest.mark.parametrize("policy", ["reject", "omit"])
def test_dependencia_D3_taxas_por_replica_iguais_a_rates_at_threshold_ponderado(policy):
    data = simulate(n_subjects=9, seed=4, nan_frac=0.15)
    score, label = data["score_b"], data["label"]
    est = mod.Estrutura.de_pares(label, data["subj_a"], data["subj_b"], data["n_subjects"])
    g, i = bio.split_scores(score, label)
    t = float(np.nanquantile(i, 0.9))
    c = mod.contagens_no_limiar(score, est, policy, t)
    M = bs.draw_multiplicities(data["n_subjects"], 25, 7)
    fmr, fnmr = mod.taxas_por_replica(c, M)
    gen, imp = label == 1, label == 0
    for b in range(M.shape[0]):
        m = M[b].astype(float)
        wg = m[data["subj_a"][gen]]
        wi = m[data["subj_a"][imp]] * m[data["subj_b"][imp]]
        ref = bio.rates_at_threshold(g, i, t, policy, genuine_weights=wg, impostor_weights=wi)
        assert fmr[b] == pytest.approx(ref[0], abs=1e-12) and fnmr[b] == pytest.approx(ref[1], abs=1e-12)
    # Controle C15: com M = 1 reproduz rates_at_threshold sem pesos.
    f1, n1 = mod.taxas_por_replica(c, np.ones((1, data["n_subjects"])))
    ref = bio.rates_at_threshold(g, i, t, policy)
    assert abs(f1[0] - ref[0]) <= 1e-12 and abs(n1[0] - ref[1]) <= 1e-12
    # Réplica sem massa vira ausente.
    vazio = mod.taxas_por_replica(c, np.zeros((1, data["n_subjects"])))
    assert math.isnan(vazio[0][0]) and math.isnan(vazio[1][0])


def test_definicao_7_zero_erro():
    assert mod.limite_superior_zero(245) == pytest.approx(1 - 0.05 ** (1 / 245))
    assert mod.limite_superior_zero(1) == pytest.approx(0.95)
    assert math.isnan(mod.limite_superior_zero(0))
    texto = mod.texto_zero_fnmr(8789, 245, mod.limite_superior_zero(245))
    assert texto.startswith("0 em 8.789 comparações genuínas de 245 indivíduos")
    assert "não é limite exato da FNMR por comparação" in texto and "1,22%" in texto
    assert "só referência" in mod.texto_zero_fmr(100, 40, mod.limite_superior_zero(40))
    assert mod.TEXTO_EER_ZERO == "separação completa dos escores válidos"


def test_definicao_10_razao_de_eer():
    a = bs.Estimate.from_samples("eer", 0.02, [0.02, 0.03, 0.01, 0.02], 0.95)
    b = bs.Estimate.from_samples("eer", 0.10, [0.10, 0.10, 0.05, 0.20], 0.95)
    r = mod.razao_eer(a, b, 0.95)
    assert r["razao"] == pytest.approx(0.2) and r["replicas_com_denominador_zero"] == 0
    razoes = np.array([0.02, 0.03, 0.01, 0.02]) / np.array([0.10, 0.10, 0.05, 0.20])   # réplica = razão das réplicas
    assert (r["ic_inferior"], r["ic_superior"]) == bs.percentile_ci(razoes, 0.95)
    b0 = bs.Estimate.from_samples("eer", 0.10, [0.10, 0.0, 0.05, 0.20], 0.95)
    r0 = mod.razao_eer(a, b0, 0.95)
    assert r0["replicas_com_denominador_zero"] == 1 and math.isnan(r0["ic_inferior"])   # (e): sem IC
    # Agregado = razão das médias (os Estimate agregados já trazem as médias).
    agg_a = bs.Estimate.from_samples("eer", np.mean([0.02, 0.04]), [0.03], 0.95)
    agg_b = bs.Estimate.from_samples("eer", np.mean([0.1, 0.3]), [0.2], 0.95)
    assert mod.razao_eer(agg_a, agg_b, 0.95)["razao"] == pytest.approx(0.03 / 0.2)


@pytest.mark.parametrize("ties", [False, True])
def test_dependencia_D2_reponderar(ties):
    data = simulate(n_subjects=10, seed=2, nan_frac=0.2, ties=ties)
    score, label = data["score_b"], data["label"]
    S = data["n_subjects"]
    M = bs.draw_multiplicities(S, 40, 5)
    ps_r = bs.PairScoreSet(score, label, data["subj_a"], data["subj_b"], S, "reject")
    ps_o = bs.PairScoreSet(score, label, data["subj_a"], data["subj_b"], S, "omit")
    rep_r = ps_r.evaluate(M, ("eer",))["eer"]
    rep_o = ps_o.evaluate(M, ("eer",))["eer"]
    # w = 1 reproduz reject e w = 0 reproduz omit, réplica a réplica.
    assert np.array_equal(mod.reponderar(ps_r, 1.0).evaluate(M, ("eer",))["eer"], rep_r, equal_nan=True)
    assert np.array_equal(mod.reponderar(ps_r, 0.0).evaluate(M, ("eer",))["eer"], rep_o, equal_nan=True)
    # w intermediário com multiplicidades inteiras = biometric.eer com os pesos equivalentes.
    g, i = bio.split_scores(score, label)
    gen, imp = label == 1, label == 0
    for w in (0.25, 0.5, 0.9):
        rep = mod.reponderar(ps_r, w).evaluate(M, ("eer",))["eer"]
        for b in range(M.shape[0]):
            m = M[b].astype(float)
            wg = m[data["subj_a"][gen]] * np.where(np.isnan(g), w, 1.0)
            wi = m[data["subj_a"][imp]] * m[data["subj_b"][imp]] * np.where(np.isnan(i), w, 1.0)
            ref = bio.eer(g, i, "reject", genuine_weights=wg, impostor_weights=wi)
            assert rep[b] == pytest.approx(ref, abs=1e-12)
        # M = 1: igual à estimativa pontual ponderada (controle C13).
        um = mod.reponderar(ps_r, w).evaluate(np.ones((1, S)), ("eer",))["eer"][0]
        assert abs(um - mod.eer_ponderado(g, i, w)) <= 1e-12
    # A reponderação não altera o conjunto original.
    assert np.array_equal(ps_r.evaluate(M, ("eer",))["eer"], rep_r, equal_nan=True)
    with pytest.raises(ValueError):
        mod.reponderar(ps_o, 0.5)


def test_definicao_11_extremos_piso_e_ponto_de_virada():
    data = simulate(n_subjects=8, seed=9, nan_frac=0.2)
    g, i = bio.split_scores(data["score_b"], data["label"])
    assert mod.peso_da_grade(0) == 1.0 and mod.peso_da_grade(81) == 0.19 and mod.peso_da_grade(100) == 0.0
    assert mod.eer_ponderado(g, i, 1.0) == bio.eer(g, i, "reject")      # p = 0: idêntico a P1.b
    assert mod.eer_ponderado(g, i, 0.0) == bio.eer(g, i, "omit")        # p = 100: idêntico a L3
    assert mod.piso_fnmr(10, 90, 1.0) == pytest.approx(0.1)
    assert mod.piso_fnmr(10, 90, 0.5) == pytest.approx(5 / 95)
    assert mod.piso_fnmr(10, 90, 0.0) == 0.0
    grade = _secao_real()["interpolacao"]["grade_r_centesimos"]
    assert len(grade) == 29 and grade[:9] == list(range(0, 81, 10)) and grade[9:] == list(range(81, 101))
    rs = [0.0, 0.5, 0.9, 1.0]
    assert mod.ponto_de_virada(rs, [0.001, 0.005, 0.0101, 0.02], 0.01) == (0.9, "0,90")
    assert mod.ponto_de_virada(rs, [0.0, 0.0, 0.0, 0.009], 0.01) == (None, mod.NAO_ATINGIDO)
    assert mod.ponto_de_virada(rs, [0.01, 0.0, 0.0, 0.0], 0.01) == (0.0, mod.ATINGIDO_EM_ZERO)


def test_leitura_prevista_frases_de_sinal_e_r2():
    assert mod.frase_sinal(-0.02, -0.01) == "o intervalo da diferença fica inteiro abaixo de zero"
    assert mod.frase_sinal(0.01, 0.02) == "o intervalo da diferença fica inteiro acima de zero"
    assert mod.frase_sinal(-0.01, 0.0) == "o intervalo não define o sinal da diferença"
    assert mod.frase_nominal(0.0009, 0.0011, 0.001) == "o intervalo inclui o nominal"
    assert mod.frase_nominal(0.0012, 0.0015, 0.001) == "o intervalo fica inteiro acima do nominal"
    assert mod.frase_um(0.1, 0.2) == "o intervalo não inclui 1" and mod.frase_um(0.9, 1.1) == "o intervalo inclui 1"
    base = {"fmr_cruzamento": 0.000352, "fmr_primeira_a_menor": 0.0003521, "trocas_de_sinal": 1,
            "faixa_inf": 0.0002, "faixa_sup": 0.0005}
    s3 = mod.frase_r2(dict(base, situacao="S3"), [0.0003, 0.0008])
    assert "acima de f× ≈ 0,0352% (até 1%)" in s3 and "(por fold, f× de 0,0300% a 0,0800%)" in s3
    assert "entre 0,02% e 0,05%" in s3 and s3.endswith("ficam no denominador da FMR.")
    s5 = mod.frase_r2(dict(base, situacao="S5", trocas_de_sinal=3), [])
    assert "o sinal muda 3 vezes (cruzamento não único)" in s5
    s4 = mod.frase_r2(dict(base, situacao="S4"), [])
    assert "desvio declarado" in s4 and "só abaixo de f⁻" not in s4
    # Nenhuma frase post hoc de FNMR usa os termos proibidos.
    e = bs.Estimate.from_samples("x", 0.1, [0.1, 0.12, 0.08], 0.95)
    d = bs.Estimate.from_samples("x", -0.02, [-0.03, -0.01, -0.02], 0.95)
    texto = mod.frase_r1(0.0001, "sistema de captura única", e, e, d, None, None, False)
    assert texto.startswith("Em FMR = 0,01% (post hoc), na estimanda sistema de captura única")
    for proibida in ("não inferior", "superior", "inferior", "melhor", "pior"):
        assert proibida not in texto
    baixo = mod.frase_r1(0.00001, "x", e, e, d, {"p": 70, "suficiente": False, "menor": 9}, None, False)
    assert "valor com suporte de 70 pares de indivíduos (menor fold: 9); intervalo não interpretado" in baixo
    assert "[" not in baixo.split("a de B")[0]                                  # sem IC no lado sem suporte


def test_formatacao_unidades():
    assert mod.fmt_sig3_pct(0.000352) == "0,0352" and mod.fmt_sig3_pct(1e-5) == "0,00100"
    assert mod.fmt_sig3_pct(0.01) == "1,00" and mod.fmt_pp(-0.031594976) == "-3,16"
    assert mod.fmt_alvo(0.0001) == "0,01%" and mod.fmt_alvo(0.01) == "1%"


def test_dependencia_D5_folds_so_com_rascunho(tmp_path):
    projeto = tmp_path / "p"
    cfg = _config_minima(projeto)
    params = _secao_real()
    with pytest.raises(comum.ErroComplementar, match="só é aceito com --rascunho"):
        mod._resolver_folds(params, cfg, [0], rascunho=False)
    with pytest.raises(comum.ErroComplementar, match="só é aceito com --rascunho"):
        mod._resolver_folds(params, cfg, [0, 1, 2, 3, 4], rascunho=False)
    assert mod._resolver_folds(params, cfg, None, rascunho=False) == [0, 1, 2, 3, 4]
    assert mod._resolver_folds(params, cfg, [3, 0], rascunho=True) == [0, 3]
    with pytest.raises(comum.ErroComplementar, match="só é aceito com --rascunho"):
        mod.main(["--config", str(cfg.config_path), "--folds", "0"])
    assert not (projeto / "results").exists() and not (projeto / "artifacts").exists()


# ============================================================================
# validacao_b (definição 9)
# ============================================================================

def test_validacao_b_limiares_nas_duas_politicas():
    rng = np.random.default_rng(0)
    gen = rng.normal(0.8, 0.05, 400)
    imp = rng.normal(0.5, 0.05, 2000)
    imp[:300] = np.nan
    gen[:20] = np.nan
    lim_r = validacao_b.limiares(gen, imp, "reject")
    lim_o = validacao_b.limiares(gen, imp, "omit")
    assert set(lim_r) == set(lim_o) == {"eer", "fmr_0.01", "fmr_0.001"}
    assert lim_r["eer"] == bio.eer_with_threshold(gen, imp, nan_policy="reject")[1]
    assert lim_o["eer"] == bio.eer_with_threshold(gen, imp, nan_policy="omit")[1]
    validos = np.sort(imp[~np.isnan(imp)])[::-1]
    # reject: n = 2000 (com os sem escore) -> 20 FA tolerados; omit: n = 1700 -> 17.
    assert validacao_b.falsos_aceites_tolerados(2000, 0.01) == 20
    assert validacao_b.falsos_aceites_tolerados(1700, 0.01) == 17
    assert lim_r["fmr_0.01"] == float(np.nextafter(np.float32(validos[20]), np.float32(np.inf)))
    assert lim_o["fmr_0.01"] == float(np.nextafter(np.float32(validos[17]), np.float32(np.inf)))
    for pol, lim in (("reject", lim_r), ("omit", lim_o)):
        t = validacao_b.taxas_na_validacao(gen, imp, lim["fmr_0.01"], pol)
        assert t["falsos_aceites"] == (20 if pol == "reject" else 17)
        assert (t["fmr"], t["fnmr"]) == bio.rates_at_threshold(gen, imp, lim["fmr_0.01"], pol)
    linhas = validacao_b.linhas_do_fold(2, gen, imp)
    assert len(linhas) == 6 and {r["politica"] for r in linhas} == {"reject", "omit"}
    assert all(r["falsos_aceites_validacao"] <= r["fa_tolerados_regra"] for r in linhas if r["chave"] != "eer")
    assert linhas[0]["genuinos_sem_escore"] == 20 and linhas[0]["impostores_sem_escore"] == 300
    # Limiar não finito interrompe (como em mvp.thresholds.compute_thresholds).
    with pytest.raises(validacao_b.LimiarNaoFinito):
        validacao_b.limiares(gen, np.full(50, np.nan), "reject", alvos=(0.5,))


def test_validacao_b_artefato_nunca_sobrescrito(tmp_path):
    caminho = tmp_path / validacao_b.nome_artefato(3)
    assert caminho.name == "scores_openiris_thousand_val_fold3.npz"
    score = np.array([0.5, np.nan, 0.7], dtype=np.float32)
    meta = validacao_b.meta_do_artefato({"system": "openiris", "pairset": "thousand_val_fold3", "codes_sha256": "c",
                                          "matcher": {"x": 1}, "pairs_sha256": "p"}, 3, comum.ROTULO)
    assert meta["fold"] == 3 and meta["rotulo"] == comum.ROTULO
    assert validacao_b.comparar_com_artefato(caminho, score, meta) is None
    validacao_b.gravar_artefato(caminho, score, meta)
    ok = validacao_b.comparar_com_artefato(caminho, score, meta)
    assert all(ok.values())
    diferente = validacao_b.comparar_com_artefato(caminho, score + np.float32(1e-3), dict(meta, codes_sha256="d"))
    assert diferente["vetor_identico"] is False and diferente["codes_sha256_igual"] is False
    with pytest.raises(FileExistsError):
        validacao_b.gravar_artefato(caminho, score, meta)
    with np.load(caminho) as data:
        assert data["score"].dtype == np.float32 and str(data["system"]) == "openiris"
        assert json.loads(str(data["meta"]))["rotulo"] == comum.ROTULO


# ============================================================================
# Ponta a ponta num mini-projeto fabricado: controles, saídas e nada fora da pasta do bloco
# ============================================================================

def test_ponta_a_ponta_controles_passam_e_saidas_ficam_na_pasta_do_bloco(projeto):
    raiz, cfg_path = projeto["raiz"], projeto["config"]
    antes = _arvore(raiz)
    rasc = raiz / "fora" / "rasc1"
    assert mod.main(["--config", str(cfg_path), "--rascunho", str(rasc)]) == 0
    saida = rasc / "e1_alcance"
    depois = _arvore(raiz)
    novos = sorted(set(depois) - set(antes))
    assert novos and all(Path(p).is_relative_to(saida) for p in novos)      # nada gravado fora da pasta do bloco
    assert all(depois[p] == antes[p] for p in antes)                         # nada alterado fora dela
    proc = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is True and proc["oficial"] is False
    assert proc["controles_de_regressao"] and all(c["ok"] for c in proc["controles_de_regressao"])
    nomes = {c["nome"].split(" ")[0] for c in proc["controles_de_regressao"]}
    assert {f"C{i}" for i in range(1, 20)} <= nomes      # C1 a C19 (C20 só existe com artefato já gravado; abaixo)
    params = proc["parametros"]
    for nome in params["saidas"].values():
        assert (saida / nome).is_file(), nome
    for k in range(N_FOLDS):
        art = saida / "artefatos" / f"scores_openiris_thousand_val_fold{k}.npz"
        with np.load(art) as data:
            meta = json.loads(str(data["meta"]))
        assert meta["fold"] == k and comum.ROTULO in meta["rotulo"] and meta["probe"] == "idx_a"
    resumo = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))
    assert comum.ROTULO in resumo["rotulo"] and resumo["controles_nao_conferidos"] == []
    assert len(resumo["artefatos_novos"]) == N_FOLDS
    assert all(v["gravado_nesta_execucao"] for v in resumo["artefatos_novos"].values())
    texto = (saida / "relatorio.md").read_text(encoding="utf-8")
    assert comum.ROTULO in texto and "Parágrafo-proposta (R9)" in texto and "rótulo publicado: 'não inferior'" in texto
    # Toda tabela leva o rótulo; colunas pedidas pela especificação presentes.
    niveis = comum.linhas_csv(saida / "fnmr_fmr_baixa.csv")
    assert all(comum.ROTULO in r["rotulo"] for r in niveis)
    assert {r["linha"] for r in niveis} == set(mod.LINHAS)
    assert len(niveis) == 7 * (N_FOLDS + 1) * 6
    # L1 = P1.a, que reproduz o bootstrap.csv "publicado" (controle C1, visto nas saídas).
    pub = projeto["publicado"]
    l1 = next(r for r in niveis if r["linha"] == "L1" and r["escopo"] == "agregado" and r["metrica"] == "eer")
    assert float(l1["estimativa"]) == pub["agg_a_eer"]
    dif = comum.linhas_csv(saida / "diferencas.csv")
    p1 = next(r for r in dif if r["pareamento"] == "P1" and r["escopo"] == "agregado" and r["metrica"] == "eer")
    assert p1["rotulo_registrado"] == "não inferior" and p1["origem"] == "análise registrada (9.2 e 9.3)"
    p2 = next(r for r in dif if r["pareamento"] == "P2" and r["escopo"] == "agregado" and r["metrica"] == "fnmr@fmr=0.01")
    assert p2["origem"] == "desfecho registrado (9.1), publicado"
    # Suporte: 0,001% com 12.000 impostores tolera 0 FA -> p_FA = 0 < 30 -> IC não interpretável.
    baixo = next(r for r in niveis if r["linha"] == "L1" and r["escopo"] == "fold0" and r["metrica"] == "fnmr@fmr=1e-05")
    assert baixo["ic_interpretavel"] == "false" and "suporte baixo" in baixo["motivo"]
    sup = comum.linhas_csv(saida / "suporte_fmr.csv")
    for r in sup:
        if r["escopo"] != "agregado" and int(r["falsos_aceites"]):
            assert float(r["fmr_realizada"]) == int(r["falsos_aceites"]) / int(r["impostores_denominador"])
    cz = comum.linhas_csv(saida / "cruzamento.csv")
    assert len(cz) == 2 * (N_FOLDS + 1) and all(r["situacao"][:2] in mod.SITUACOES for r in cz)
    interp = comum.linhas_csv(saida / "interpolacao_reject_omit.csv")
    assert len(interp) == 29 * (N_FOLDS + 1)
    lb = comum.linhas_csv(saida / "limiares_b_validacao.csv")
    assert len(lb) == N_FOLDS * 6 and "n_impostores_regra" not in lb[0]
    zeros = comum.linhas_csv(saida / "zero_erros.csv")
    interval = [z for z in zeros if z["dataset"] == "interval"]
    assert {z["metrica"] for z in interval} == {"eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001"}
    fnmr_int = next(z for z in interval if z["metrica"] == "fnmr@fmr=0.01")
    assert int(fnmr_int["genuinos"]) == projeto["interval"]["n_validos"]
    assert float(fnmr_int["limite_superior_95"]) == pytest.approx(1 - 0.05 ** (1 / projeto["interval"]["m"]))
    assert (saida / "fig_det_politicas.png").stat().st_size > 1000
    # A segunda execução encontra os artefatos e confere a identidade (controle C20) sem sobrescrever.
    _copiar_artefatos(saida / "artefatos", raiz / "fora" / "rasc2" / "e1_alcance" / "artefatos")
    art0 = raiz / "fora" / "rasc2" / "e1_alcance" / "artefatos" / "scores_openiris_thousand_val_fold0.npz"
    mtime = art0.stat().st_mtime_ns
    assert mod.main(["--config", str(cfg_path), "--rascunho", str(raiz / "fora" / "rasc2"), "--folds", "0"]) == 0
    proc2 = json.loads((raiz / "fora" / "rasc2" / "e1_alcance" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert any(c["nome"].startswith("C20 Fold 1") and c["ok"] for c in proc2["controles_de_regressao"])
    assert art0.stat().st_mtime_ns == mtime                                  # nunca sobrescrito
    resumo2 = json.loads((raiz / "fora" / "rasc2" / "e1_alcance" / "resumo.json").read_text(encoding="utf-8"))
    assert resumo2["controles_nao_conferidos"]                               # agregados não conferidos com 1 fold


def test_ponta_a_ponta_divergencia_para_a_execucao(projeto, tmp_path):
    """Um número publicado alterado faz o controle falhar: a execução para e nenhum número novo é gravado."""
    raiz = projeto["raiz"]
    csv = raiz / "results" / "teste" / "e1" / "csv" / "bootstrap.csv"
    original = csv.read_text(encoding="utf-8")
    linhas = comum.linhas_csv(csv)
    alvo = next(r for r in linhas if r["scope"] == "fold0" and r["analysis"] == "independent" and r["group"] == "diff"
                and r["metric"] == "eer")
    alvo["estimate"] = repr(float(alvo["estimate"]) + 1e-12)
    try:
        common.write_csv(csv, linhas, list(linhas[0].keys()))
        rasc = raiz / "fora" / "rasc_div"
        with pytest.raises(comum.ControleDeRegressaoFalhou, match="C1 bootstrap.csv reject fold0 diff eer"):
            mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0"])
        saida = rasc / "e1_alcance"
        proc = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        assert proc["concluida"] is False and proc["controles_de_regressao"][-1]["ok"] is False
        assert sorted(p.name for p in saida.iterdir()) == ["PROCEDENCIA.json"]   # nada além da procedência
    finally:
        csv.write_text(original, encoding="utf-8")


def test_controle_C20_artefato_divergente_para(projeto):
    raiz = projeto["raiz"]
    rasc = raiz / "fora" / "rasc_c20"
    destino = rasc / "e1_alcance" / "artefatos" / "scores_openiris_thousand_val_fold0.npz"
    destino.parent.mkdir(parents=True)
    score, meta = validacao_b.calcular_escores(projeto["cfg"], "thousand_val_fold0", progress=False)
    score = score.copy()
    score[np.flatnonzero(np.isfinite(score))[0]] += np.float32(0.01)
    validacao_b.gravar_artefato(destino, score, validacao_b.meta_do_artefato(meta, 0, "x"))
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="C20 Fold 1"):
        mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0"])
    assert not (rasc / "e1_alcance" / "fnmr_fmr_baixa.csv").exists()


# ============================================================================
# Mini-projeto fabricado
# ============================================================================

def _secao_real() -> dict:
    data = yaml.safe_load((REPO / "configs" / "complementar.yaml").read_text(encoding="utf-8"))
    return copy.deepcopy(data["e1_alcance"])


def _config_minima(projeto: Path):
    from irisauth.config import load_config

    (projeto / "configs").mkdir(parents=True, exist_ok=True)
    perfil = {
        "_base_": str(REPO / "configs" / "base.yaml"), "profile": "teste_c03", "project_root": str(projeto),
        "paths": {"raw": "data/raw", "manifests": "data/manifests", "splits": "data/splits", "pairs": "data/pairs",
                  "artifacts": "artifacts/teste", "results": "results/teste"},
        "synthetic": {"seed": 1},
        "e1": {"n_boot": N_BOOT},
        "protocol": {"max_impostor_pairs": {"thousand_test": None, "thousand_val": None, "interval_all": 1000,
                                            "lamp_all": None}},
    }
    caminho = projeto / "configs" / "teste_c03.yaml"
    caminho.write_text(yaml.safe_dump(perfil, sort_keys=False), encoding="utf-8")
    secao = _secao_real()
    (projeto / "configs" / "complementar.yaml").write_text(yaml.safe_dump({"e1_alcance": secao}, sort_keys=False),
                                                          encoding="utf-8")
    return load_config(caminho)


def _pares_completos(S: int, n_img: int):
    subj = np.repeat(np.arange(S), 2 * n_img)
    cls = np.repeat(np.arange(2 * S), n_img)
    ia, ib = np.triu_indices(subj.size, 1)
    keep = (cls[ia] == cls[ib]) | (subj[ia] != subj[ib])
    ia, ib = ia[keep], ib[keep]
    return (cls[ia] == cls[ib]).astype(np.int8), subj[ia].astype(np.int32), subj[ib].astype(np.int32)


def _gravar_pares(cfg, nome: str, dataset: str, prefixo: str, ids: list[str], n_img: int, **meta_extra):
    from irisauth.data import layout

    image_ids, subj, cls = [], [], []
    for si, sid in enumerate(ids):
        for eye in ("L", "R"):
            for i in range(n_img):
                image_ids.append(f"{dataset}/{sid}/{eye}/{prefixo}{sid}{eye}{i:02d}")
                subj.append(si)
                cls.append(2 * si + (eye == "R"))
    subj, cls = np.array(subj), np.array(cls)
    ia, ib = np.triu_indices(len(image_ids), 1)
    keep = (cls[ia] == cls[ib]) | (subj[ia] != subj[ib])
    ia, ib = ia[keep], ib[keep]
    label = (cls[ia] == cls[ib]).astype(np.int8)
    meta = {"identical_rule": layout.IDENTICAL_RULE, "impostor_rule": "exclude_same_subject", "name": nome,
            "dataset": dataset, "n_genuine": int(label.sum()), "n_impostor": int((label == 0).sum()),
            "n_impostor_available": int((label == 0).sum()), "n_subjects": len(ids), **meta_extra}
    arrays = {"image_ids": image_ids, "idx_a": ia, "idx_b": ib, "label": label, "subjects": ids,
              "subj_a": subj[ia], "subj_b": subj[ib]}
    layout.save_pairset(layout.pairs_path(cfg, nome), arrays, meta)
    return layout.load_pairs(cfg, nome)


def _arvore(raiz: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in raiz.rglob("*") if p.is_file()}


def _copiar_artefatos(origem: Path, destino: Path) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    for p in origem.iterdir():
        (destino / p.name).write_bytes(p.read_bytes())


@pytest.fixture(scope="module")
def projeto(tmp_path_factory):
    """Mini-projeto fabricado com cinco folds, iris codes sintéticos e os CSV "publicados" do E1."""
    from irisauth.baseline.score import compute_scores, save_scores
    from irisauth.data import layout

    raiz = tmp_path_factory.mktemp("c03")
    cfg = _config_minima(raiz)
    rng = np.random.default_rng(20261119)
    # --- pares de teste e de validação, e iris codes de todas as imagens do Thousand
    sementes = bs.fold_bootstrap_seeds(20261215, N_FOLDS)
    ids_teste = {k: [f"{100 + 16 * k + s:03d}" for s in range(S_TESTE)] for k in range(N_FOLDS)}
    ids_val = {k: [f"{300 + 6 * k + s:03d}" for s in range(S_VAL)] for k in range(N_FOLDS)}
    pares, pares_val = {}, {}
    for k in range(N_FOLDS):
        pares[k] = _gravar_pares(cfg, f"thousand_test_fold{k}", "thousand", "S5", ids_teste[k], N_IMG, fold=k)
        pares_val[k] = _gravar_pares(cfg, f"thousand_val_fold{k}", "thousand", "S5", ids_val[k], N_IMG, fold=k)
    todas = sorted({str(i) for k in range(N_FOLDS) for p in (pares[k], pares_val[k]) for i in p.image_ids})
    n_bytes = int(np.prod(SHAPE)) // 8
    base_cls: dict[str, np.ndarray] = {}
    iris, mask, ok = [], [], []
    for image_id in todas:
        classe = image_id.rsplit("/", 1)[0]
        if classe not in base_cls:
            base_cls[classe] = rng.random(SHAPE) < 0.5
        bits = base_cls[classe] ^ (rng.random(SHAPE) < 0.12)
        iris.append(np.packbits(bits))
        mask.append(np.packbits(rng.random(SHAPE) < 0.9))
        ok.append(rng.random() > 0.08)
    ok = np.array(ok)
    iris = np.where(ok[:, None], np.stack(iris), 0).astype(np.uint8)
    mask = np.where(ok[:, None], np.stack(mask), 0).astype(np.uint8)
    assert iris.shape[1] == n_bytes
    codes = layout.codes_path(cfg, "thousand")
    codes.parent.mkdir(parents=True)
    np.savez_compressed(codes, image_ids=np.asarray(todas), ok=ok, iris_codes=iris, mask_codes=mask,
                        code_shape=np.asarray(SHAPE, dtype=np.int32), error=np.asarray(["" if o else "falha" for o in ok]),
                        extract_ms=np.zeros(len(todas), dtype=np.float32),
                        meta=np.asarray(json.dumps({"fingerprint": "teste", "limit": None, "quality_gates": True,
                                                    "versions": {"open_iris": "teste"}})))
    # --- escores de B (casador real), de A, da ResNet50 e das ablações
    s = {"cnn": {}, "openiris": {}, "resnet50": {}}
    for k in range(N_FOLDS):
        p = pares[k]
        nome = p.name
        sha = layout.file_sha256(layout.pairs_path(cfg, nome))
        sb, meta_b = compute_scores(cfg, nome, progress=False)
        save_scores(layout.scores_path(cfg, k, "openiris", nome), sb, {**meta_b, "fold": k})
        s["openiris"][k] = sb
        gen = p.label == 1
        for sistema, deslocamento, variante in (("cnn", 0.0, None), ("resnet50", 0.03, "resnet50")):
            x = np.where(gen, rng.normal(0.72 + deslocamento, 0.12, gen.size), rng.normal(0.25, 0.12, gen.size))
            x = x.astype(np.float32)
            s[sistema][k] = x
            modelo_sha = f"modelo-{sistema}-{k}"
            base_dir = (layout.e1_primary_dir(cfg, k) if variante is None
                        else Path(cfg.paths.artifacts) / "e1_variantes" / variante / f"fold{k}")
            common.save_scores(base_dir / f"scores_{sistema}_{nome}.npz", x,
                               {"system": sistema, "pairset": nome, "n_nan": 0, "model_sha256": modelo_sha,
                                "pairs_sha256": sha, "fold": k})
            imp = np.sort(x[~gen])[::-1]
            limiares = {"eer": float(np.float32(0.5)), "fmr_0.01": float(imp[int(0.01 * imp.size)]),
                        "fmr_0.001": float(imp[int(0.001 * imp.size)])}
            detalhes = {c: {"threshold": t, "fmr": 0.01, "fnmr": 0.05} for c, t in limiares.items()}
            (base_dir / "model_meta.json").write_text(json.dumps({
                "model_sha256": modelo_sha, "nan_policy": "reject", "thresholds": limiares,
                "threshold_details": detalhes, "data": {"val_pairset": f"thousand_val_fold{k}"}}), encoding="utf-8")
    abl = {}
    p0 = pares[0]
    for var in ("sem_aumento", "margem_zero", "entrada_128"):
        gen = p0.label == 1
        x = np.where(gen, rng.normal(0.70, 0.13, gen.size), rng.normal(0.26, 0.12, gen.size)).astype(np.float32)
        abl[var] = x
        common.save_scores(Path(cfg.paths.artifacts) / "e1_variantes" / var / "fold0" / f"scores_{var}_{p0.name}.npz", x,
                           {"system": var, "pairset": p0.name, "n_nan": 0,
                            "pairs_sha256": layout.file_sha256(layout.pairs_path(cfg, p0.name))})
    # --- Interval: B com separação completa e alguns pares sem escore, vetor idêntico em todos os folds
    pint = _gravar_pares(cfg, "interval_all", "interval", "S1", [f"{s_:03d}" for s_ in range(1, 7)], 4,
                         n_impostor_available=1500)
    nimg = len(pint.image_ids)
    falha = rng.random(nimg) < 0.1
    gen = pint.label == 1
    vint = np.where(gen, rng.uniform(0.7, 0.9, gen.size), rng.uniform(0.3, 0.6, gen.size)).astype(np.float32)
    vint[falha[pint.idx_a] | falha[pint.idx_b]] = np.nan
    sha_int = layout.file_sha256(layout.pairs_path(cfg, "interval_all"))
    for k in range(N_FOLDS):
        save_scores(layout.scores_path(cfg, k, "openiris", "interval_all"), vint,
                    {"system": "openiris", "pairset": "interval_all", "pairs_sha256": sha_int, "fold": k})
    g_int = vint[gen]
    n_validos = int(np.isfinite(g_int).sum())
    m_int = int(np.unique(pint.subj_a[gen][np.isfinite(g_int)]).size)
    # --- CSV "publicados" do E1, pelas mesmas funções de irisauth.metrics
    publicado = _publicar(cfg, pares, s, abl, vint, pint, sementes)
    # --- parâmetros do bloco no mini-projeto (mesma seção, com os tamanhos fabricados)
    secao = _secao_real()
    secao["bootstrap"]["n_boot"] = N_BOOT
    secao["bootstrap"]["n_individuos_por_fold"] = S_TESTE
    secao["cruzamento"]["n_impostores_esperado_por_fold"] = int((pares[0].label == 0).sum())
    secao["valores_fixados_nos_controles"] = publicado["fixos"]
    secao["valores_fixados_nos_controles"]["c14_interval"] = {"n_genuine": int(gen.sum()),
                                                             "n_genuine_not_compared": int(np.isnan(g_int).sum())}
    (raiz / "configs" / "complementar.yaml").write_text(yaml.safe_dump({"e1_alcance": secao}, sort_keys=False),
                                                       encoding="utf-8")
    return {"raiz": raiz, "config": cfg.config_path, "cfg": cfg, "publicado": publicado,
            "interval": {"n_validos": n_validos, "m": m_int}}


def _linhas_estimativa(escopo, dataset, analise, politica, grupo, ests, semente, n_subj):
    linhas = []
    for metrica, e in ests.items():
        linhas.append({"scope": escopo, "dataset": dataset, "analysis": analise, "nan_policy": politica, "group": grupo,
                       "metric": metrica, "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high,
                       "ci_level": e.ci_level, "std_error": e.std_error, "boot_mean": e.boot_mean, "n_boot": e.n_boot,
                       "n_valid": e.n_valid, "bootstrap_seed": semente, "n_subjects": n_subj})
    return linhas


def _publicar(cfg, pares, s, abl, vint, pint, sementes) -> dict:
    """Gera os CSV de results/<perfil>/e1/csv/ como o E1 os gera (mesmas funções e sementes)."""
    out_dir = Path(cfg.paths.results) / "e1" / "csv"
    metricas = ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001")
    boot_rows, ni_rows, met_rows, var_rows = [], [], [], []
    res_ind, res_com = {}, {}
    replicas = {"replica": list(range(N_BOOT))}
    for k, p in pares.items():
        a, b = s["cnn"][k], s["openiris"][k]
        kw = dict(n_boot=N_BOOT, ci_level=0.95, n_subjects=S_TESTE, seed=sementes[k])
        r = bs.paired_bootstrap(a, b, p.label, p.subj_a, p.subj_b, metrics=(*metricas, "auc"), nan_policy="reject", **kw)
        falta = np.isnan(a) | np.isnan(b)
        rc = bs.paired_bootstrap(np.where(falta, np.nan, a).astype(np.float32), np.where(falta, np.nan, b).astype(np.float32),
                                 p.label, p.subj_a, p.subj_b, metrics=metricas, nan_policy="omit", **kw)
        res_ind[k], res_com[k] = r, rc
        for analise, res, pol in (("independent", r, "reject"), ("common", rc, "omit")):
            for g in ("a", "b", "diff"):
                boot_rows += _linhas_estimativa(f"fold{k}", "thousand", analise, pol, g, getattr(res, g), sementes[k], S_TESTE)
        replicas[f"fold{k}_independent"] = r.diff["eer"].samples.tolist()
        for sistema, x in (("cnn", a), ("openiris", b)):
            g_, i_ = bio.split_scores(x, p.label)
            for pol in ("reject", "omit"):
                resumo = bio.summarize_scores(g_, i_, (0.01, 0.001), pol)
                valores = {"eer": resumo["eer"], "fnmr@fmr=0.01": resumo["fnmr_at_fmr"][0]["fnmr"],
                           "fnmr@fmr=0.001": resumo["fnmr_at_fmr"][1]["fnmr"], "auc": bio.auc(g_, i_, pol)}
                for metrica, v in valores.items():
                    met_rows.append({"fold": k, "dataset": "thousand", "pairset": p.name, "system": sistema,
                                     "nan_policy": pol, "metric": metrica, "value": v, "n_genuine": int(g_.size),
                                     "n_impostor": int(i_.size), "n_genuine_not_compared": int(np.isnan(g_).sum()),
                                     "n_impostor_not_compared": int(np.isnan(i_).sum()), "n_subjects": S_TESTE})
        g_, i_ = bio.split_scores(vint, pint.label)
        for metrica in ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001"):
            met_rows.append({"fold": k, "dataset": "interval", "pairset": "interval_all", "system": "openiris",
                             "nan_policy": "omit", "metric": metrica, "value": 0.0, "n_genuine": int(g_.size),
                             "n_impostor": int(i_.size), "n_genuine_not_compared": int(np.isnan(g_).sum()),
                             "n_impostor_not_compared": int(np.isnan(i_).sum()), "n_subjects": 6})
    agg_ind = bs.aggregate_repetitions([res_ind[k] for k in sorted(res_ind)], 0.95)
    agg_com = bs.aggregate_repetitions([res_com[k] for k in sorted(res_com)], 0.95)
    for analise, agg, pol in (("independent", agg_ind, "reject"), ("common", agg_com, "omit")):
        for g in ("a", "b", "diff"):
            boot_rows += _linhas_estimativa("aggregate", "thousand", analise, pol, g, agg.groups[g], None, None)
    replicas["aggregate_independent"] = agg_ind.diff["eer"].samples.tolist()
    rotulos = {"independent": "não inferior", "common": "A inferior a B por mais que δ"}
    for escopo, ri, rc in [(f"fold{k}", res_ind[k], res_com[k]) for k in sorted(res_ind)] + [("aggregate", agg_ind, agg_com)]:
        for analise, res in (("independent", ri), ("common", rc)):
            d = res.diff["eer"]
            ni_rows.append({"scope": escopo, "fold": escopo[4:] if escopo != "aggregate" else "", "analysis": analise,
                            "eer_a": res.a["eer"].estimate, "eer_b": res.b["eer"].estimate, "diff_pp": 100 * d.estimate,
                            "ci_low_pp": 100 * d.ci_low, "ci_high_pp": 100 * d.ci_high, "verdict": rotulos[analise]})
    # variantes: resnet50 vs_openiris e vs_cnn (cinco folds e agregado) e ablações vs_cnn (fold 0)
    for comp, ref in (("vs_openiris", "openiris"), ("vs_cnn", "cnn")):
        rs = {}
        for k, p in pares.items():
            rs[k] = bs.paired_bootstrap(s["resnet50"][k], s[ref][k], p.label, p.subj_a, p.subj_b,
                                        metrics=(*metricas, "auc"), n_boot=N_BOOT, seed=sementes[k], ci_level=0.95,
                                        nan_policy="reject", n_subjects=S_TESTE)
        agg = bs.aggregate_repetitions([rs[k] for k in sorted(rs)], 0.95)
        for escopo, res in [(f"fold{k}", {g: getattr(rs[k], g) for g in ("a", "b", "diff")}) for k in sorted(rs)] + [
                ("aggregate", agg.groups)]:
            for g in ("a", "b", "diff"):
                for linha in _linhas_estimativa(escopo, "thousand", "", "reject", g, res[g], None, None):
                    var_rows.append({"exploratory": True, "variant": "resnet50", "comparison": comp, **linha})
        if comp == "vs_openiris":
            fixo_c7 = agg.diff["eer"].estimate
    p0 = pares[0]
    fixo_c8 = None
    for var, x in abl.items():
        r = bs.paired_bootstrap(x, s["cnn"][0], p0.label, p0.subj_a, p0.subj_b, metrics=(*metricas, "auc"),
                                n_boot=N_BOOT, seed=sementes[0], ci_level=0.95, nan_policy="reject", n_subjects=S_TESTE)
        for g in ("a", "b", "diff"):
            for linha in _linhas_estimativa("fold0", "thousand", "", "reject", g, getattr(r, g), sementes[0], None):
                var_rows.append({"exploratory": True, "variant": var, "comparison": "vs_cnn", **linha})
        if var == "sem_aumento":
            fixo_c8 = [r.diff["eer"].estimate, r.diff["eer"].ci_low, r.diff["eer"].ci_high]
    common.write_csv(out_dir / "bootstrap.csv", boot_rows)
    common.write_csv(out_dir / "nao_inferioridade.csv", ni_rows)
    common.write_csv(out_dir / "metricas_por_fold.csv", met_rows)
    common.write_csv(out_dir / "exploratorio_variantes_bootstrap.csv", var_rows)
    linhas_rep = [{c: replicas[c][i] for c in replicas} for i in range(N_BOOT)]
    common.write_csv(out_dir / "bootstrap_replicas_diferenca_eer.csv", linhas_rep, list(replicas))
    d_ind, d_com = agg_ind.diff, agg_com.diff
    fixos = {
        "c1_agregado_diff": {m: [d_ind[m].estimate, d_ind[m].ci_low, d_ind[m].ci_high] for m in ("fnmr@fmr=0.001", "eer")},
        "c2_agregado_diff": {m: [d_com[m].estimate, d_com[m].ci_low, d_com[m].ci_high] for m in ("fnmr@fmr=0.001", "eer")},
        "c4_replica0_agregado": float(d_ind["eer"].samples[0]),
        "c5_agregado_pp": {"independent": [100 * d_ind["eer"].estimate, 100 * d_ind["eer"].ci_low, 100 * d_ind["eer"].ci_high],
                           "common": [100 * d_com["eer"].estimate, 100 * d_com["eer"].ci_low, 100 * d_com["eer"].ci_high]},
        "c6_fold0_ausentes": [int(np.isnan(s["openiris"][0][p0.label == 1]).sum()),
                              int(np.isnan(s["openiris"][0][p0.label == 0]).sum())],
        "c7_agregado_diff_eer_vs_openiris": float(fixo_c7),
        "c8_sem_aumento_diff": [float(v) for v in fixo_c8],
    }
    fixos = json.loads(json.dumps(fixos))  # floats simples para o YAML
    return {"fixos": fixos, "agg_a_eer": agg_ind.a["eer"].estimate}
