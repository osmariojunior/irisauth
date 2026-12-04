"""Testes de irisauth.metrics.biometric: verdades analíticas, empates, NaN e pesos."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from irisauth.metrics import biometric as bio


# --------------------------------------------------------------------------- #
# Implementação de força bruta (independente do código testado)
# --------------------------------------------------------------------------- #
def brute_rates(genuine, impostor, threshold, policy="reject"):
    g = [float(x) for x in genuine]
    i = [float(x) for x in impostor]
    if policy == "omit":
        g = [x for x in g if not math.isnan(x)]
        i = [x for x in i if not math.isnan(x)]
    false_non_match = sum(1 for x in g if math.isnan(x) or x < threshold)
    false_match = sum(1 for x in i if (not math.isnan(x)) and x >= threshold)
    return false_match / len(i), false_non_match / len(g)


def brute_points(genuine, impostor, policy="reject"):
    finite = sorted({float(x) for x in list(genuine) + list(impostor) if not math.isnan(float(x))})
    thresholds = finite + [math.inf]
    rates = [brute_rates(genuine, impostor, t, policy) for t in thresholds]
    return thresholds, [r[0] for r in rates], [r[1] for r in rates]


def brute_eer(genuine, impostor, policy="reject"):
    _, fmr, fnmr = brute_points(genuine, impostor, policy)
    if fnmr[0] > fmr[0]:
        return fnmr[0]
    for j in range(len(fmr) - 1):
        d0 = fnmr[j] - fmr[j]
        d1 = fnmr[j + 1] - fmr[j + 1]
        if d0 <= 0 < d1:
            a = -d0 / (d1 - d0)
            return fmr[j] + a * (fmr[j + 1] - fmr[j])
    raise AssertionError("sem cruzamento")


def brute_fnmr_at_fmr(genuine, impostor, target, policy="reject"):
    _, fmr, fnmr = brute_points(genuine, impostor, policy)
    return min(b for a, b in zip(fmr, fnmr) if a <= target + 1e-15)


def random_case(rng, ties, nan_frac, n_g=None, n_i=None):
    n_g = n_g or int(rng.integers(3, 40))
    n_i = n_i or int(rng.integers(3, 80))
    g = rng.normal(1.0, 1.0, n_g)
    i = rng.normal(0.0, 1.0, n_i)
    if ties:
        g = np.round(g * 2) / 2
        i = np.round(i * 2) / 2
    if nan_frac:
        g[rng.random(n_g) < nan_frac] = np.nan
        i[rng.random(n_i) < nan_frac] = np.nan
        if np.all(np.isnan(g)):
            g[0] = 0.5
        if np.all(np.isnan(i)):
            i[0] = 0.0
    return g, i


# --------------------------------------------------------------------------- #
# Verdades analíticas
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("d_prime", [1.0, 2.0, 3.0])
def test_gaussian_eer_matches_theory(d_prime):
    rng = np.random.default_rng(100 + int(d_prime * 10))
    n = 200_000
    genuine = rng.normal(d_prime, 1.0, n)
    impostor = rng.normal(0.0, 1.0, n)
    expected = norm.cdf(-d_prime / 2)
    value, threshold = bio.eer_with_threshold(genuine, impostor)
    # FMR e FNMR no cruzamento têm erro padrão ~ sqrt(p(1-p)/n) cada.
    se = math.sqrt(expected * (1 - expected) / n)
    assert abs(value - expected) < 4 * se
    assert abs(threshold - d_prime / 2) < 0.05


def test_gaussian_fnmr_at_fmr_matches_theory():
    rng = np.random.default_rng(7)
    n = 400_000
    genuine = rng.normal(3.0, 1.0, n)
    impostor = rng.normal(0.0, 1.0, n)
    for target in (0.01, 0.001):
        expected = norm.cdf(norm.ppf(1 - target) - 3.0)
        got = bio.fnmr_at_fmr(genuine, impostor, target)
        assert got == pytest.approx(expected, abs=0.012)


def test_perfect_separation_identical_and_inverted():
    genuine = np.array([0.7, 0.8, 0.9, 0.95])
    impostor = np.array([0.1, 0.2, 0.3, 0.65])
    assert bio.eer(genuine, impostor) == 0.0
    value, threshold = bio.eer_with_threshold(genuine, impostor)
    assert (value, threshold) == (0.0, 0.7)
    assert bio.fnmr_at_fmr(genuine, impostor, 0.0) == 0.0
    same = np.linspace(0, 1, 101)
    assert bio.eer(same, same) == pytest.approx(0.5, abs=1e-12)
    assert bio.eer(impostor, genuine) == 1.0


def test_eer_is_symmetric_under_score_negation():
    rng = np.random.default_rng(3)
    g, i = random_case(rng, ties=False, nan_frac=0, n_g=300, n_i=500)
    # Trocar os papéis e o sinal do escore troca FMR com FNMR: o EER não muda.
    assert bio.eer(g, i) == pytest.approx(bio.eer(-i, -g), abs=1e-12)


# --------------------------------------------------------------------------- #
# Empates e degraus discretos
# --------------------------------------------------------------------------- #
def test_hand_computed_case_with_ties():
    genuine = [1, 2, 2, 3]
    impostor = [0, 1, 2, 2]
    rates = bio.error_rates(genuine, impostor)
    assert rates["thresholds"].tolist() == [0.0, 1.0, 2.0, 3.0, math.inf]
    assert rates["fmr"].tolist() == [1.0, 0.75, 0.5, 0.0, 0.0]
    assert rates["fnmr"].tolist() == [0.0, 0.0, 0.25, 0.75, 1.0]
    det = bio.eer_details(genuine, impostor)
    assert det["eer"] == pytest.approx(0.375)
    assert det["threshold"] == 2.0
    assert (det["fmr_at_threshold"], det["fnmr_at_threshold"]) == (0.5, 0.25)
    assert (det["eer_low"], det["eer_high"]) == (0.25, 0.5)
    assert det["crossing"] is True
    # limiar conservador: FMR <= 0.5 é atingido já em t = 2; FMR <= 0.49 só em t = 3
    assert bio.fnmr_at_fmr(genuine, impostor, 0.5) == 0.25
    assert bio.fnmr_at_fmr(genuine, impostor, 0.49) == 0.75
    assert bio.threshold_at_fmr(genuine, impostor, 0.49) == {"threshold": 3.0, "fmr": 0.0, "fnmr": 0.75}


def test_all_scores_equal():
    assert bio.eer([1.0, 1.0, 1.0], [1.0, 1.0]) == pytest.approx(0.5)
    det = bio.eer_details([1.0, 1.0, 1.0], [1.0, 1.0])
    assert det["threshold"] == 1.0  # empate de |FMR-FNMR|: fica o limiar finito


def test_exact_crossing_returns_that_operating_point():
    det = bio.eer_details([0.1, 0.4, 0.35, 0.8], [0.2, 0.3, 0.5, 0.05])
    assert det["eer"] == 0.25
    assert det["fmr_at_threshold"] == det["fnmr_at_threshold"] == 0.25
    assert det["eer_low"] == det["eer_high"] == 0.25


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("nan_frac", [0.0, 0.2])
@pytest.mark.parametrize("policy", ["reject", "omit"])
def test_against_brute_force(ties, nan_frac, policy):
    rng = np.random.default_rng([int(ties), int(nan_frac * 100), len(policy)])
    for _ in range(60):
        g, i = random_case(rng, ties, nan_frac)
        thresholds, fmr, fnmr = brute_points(g, i, policy)
        rates = bio.error_rates(g, i, policy)
        assert rates["thresholds"].tolist() == thresholds
        np.testing.assert_allclose(rates["fmr"], fmr, atol=1e-15)
        np.testing.assert_allclose(rates["fnmr"], fnmr, atol=1e-15)
        assert np.all(np.diff(rates["fmr"]) <= 0) and np.all(np.diff(rates["fnmr"]) >= 0)
        value = bio.eer(g, i, policy)
        assert value == pytest.approx(brute_eer(g, i, policy), abs=1e-12)
        # o EER fica entre max(min) e min(max) dos pontos de operação
        lo = max(min(a, b) for a, b in zip(fmr, fnmr))
        hi = min(max(a, b) for a, b in zip(fmr, fnmr))
        assert lo - 1e-12 <= value <= hi + 1e-12
        det = bio.eer_details(g, i, policy)
        assert det["eer_low"] - 1e-12 <= value <= det["eer_high"] + 1e-12
        got_rates = bio.rates_at_threshold(g, i, det["threshold"], policy)
        assert got_rates == pytest.approx((det["fmr_at_threshold"], det["fnmr_at_threshold"]))
        for target in (0.0, 0.01, 0.1, 0.25, 1.0):
            assert bio.fnmr_at_fmr(g, i, target, policy) == pytest.approx(
                brute_fnmr_at_fmr(g, i, target, policy), abs=1e-12
            )


def test_fnmr_at_fmr_is_conservative_and_exact_at_the_target():
    rng = np.random.default_rng(11)
    impostor = rng.permutation(np.arange(3000, dtype=np.float64))  # 3000 escores distintos
    genuine = rng.uniform(2900, 3100, 500)
    for target, allowed in ((0.001, 3), (0.01, 30), (0.0105, 31), (0.0, 0)):
        point = bio.threshold_at_fmr(genuine, impostor, target)
        assert point["fmr"] <= target
        assert point["fmr"] == allowed / 3000  # usa todo o orçamento, sem ultrapassar
        assert point["fnmr"] == np.mean(genuine < point["threshold"])
        # qualquer limiar menor que o devolvido viola o alvo
        lower = np.nextafter(impostor[impostor < point["threshold"]].max(), -np.inf)
        assert bio.fmr_at_threshold(impostor, lower) > target


def test_fnmr_at_fmr_unreachable_target_rejects_everything():
    point = bio.threshold_at_fmr([1.0, 2.0], [5.0, 5.0, 5.0], 0.0)
    assert point == {"threshold": math.inf, "fmr": 0.0, "fnmr": 1.0}
    # genuíno empatado com o impostor que precisa ser rejeitado também é rejeitado
    assert bio.fnmr_at_fmr([5.0, 6.0], [5.0, 1.0], 0.0) == 0.5


def test_rates_at_threshold_boundary_and_vector():
    genuine = [0.2, 0.5, 0.5, 0.9]
    impostor = [0.1, 0.5, 0.7]
    fmr, fnmr = bio.rates_at_threshold(genuine, impostor, 0.5)
    assert fmr == pytest.approx(2 / 3)  # escore == limiar é aceito
    assert fnmr == 0.25
    fmr_v = bio.fmr_at_threshold(impostor, [0.0, 0.5, 0.71, np.inf])
    np.testing.assert_allclose(fmr_v, [1.0, 2 / 3, 0.0, 0.0])
    fnmr_v = bio.fnmr_at_threshold(genuine, [0.0, 0.5, 0.51, np.inf])
    np.testing.assert_allclose(fnmr_v, [0.0, 0.25, 0.75, 1.0])


# --------------------------------------------------------------------------- #
# Políticas de NaN
# --------------------------------------------------------------------------- #
def test_nan_policies_hand_case():
    genuine = [np.nan, 1.0, 2.0, 3.0]
    impostor = [0.0, 0.0, np.nan]
    rates = bio.error_rates(genuine, impostor, "reject")
    assert rates["thresholds"].tolist() == [0.0, 1.0, 2.0, 3.0, math.inf]
    np.testing.assert_allclose(rates["fmr"], [2 / 3, 0, 0, 0, 0])
    np.testing.assert_allclose(rates["fnmr"], [0.25, 0.25, 0.5, 0.75, 1.0])
    assert bio.eer(genuine, impostor, "reject") == pytest.approx(0.25)
    assert bio.eer(genuine, impostor, "omit") == 0.0
    assert bio.fnmr_at_fmr(genuine, impostor, 0.0, "reject") == 0.25
    assert bio.fnmr_at_fmr(genuine, impostor, 0.0, "omit") == 0.0
    det = bio.eer_details(genuine, impostor)
    assert (det["n_nan_genuine"], det["n_nan_impostor"]) == (1, 1)
    assert (det["n_genuine"], det["n_impostor"]) == (4, 3)


def test_reject_policy_equals_scoring_failures_below_everything():
    rng = np.random.default_rng(21)
    for _ in range(40):
        g, i = random_case(rng, ties=True, nan_frac=0.15)
        if np.mean(np.isnan(g)) + np.mean(np.isnan(i)) >= 1:
            continue
        g_low = np.where(np.isnan(g), -1e9, g)
        i_low = np.where(np.isnan(i), -1e9, i)
        assert bio.eer(g, i, "reject") == pytest.approx(bio.eer(g_low, i_low), abs=1e-12)
        for target in (0.01, 0.1):
            assert bio.fnmr_at_fmr(g, i, target, "reject") == pytest.approx(
                bio.fnmr_at_fmr(g_low, i_low, target), abs=1e-12
            )
        # FNMR generalizada nunca fica abaixo da fração de falhas dos genuínos
        assert bio.error_rates(g, i)["fnmr"].min() == pytest.approx(np.mean(np.isnan(g)))


def test_omit_policy_equals_dropping_nans():
    rng = np.random.default_rng(22)
    g, i = random_case(rng, ties=False, nan_frac=0.3, n_g=50, n_i=90)
    assert bio.eer(g, i, "omit") == bio.eer(g[~np.isnan(g)], i[~np.isnan(i)])


def test_degenerate_no_crossing_returns_lowest_fnmr():
    genuine = [np.nan, np.nan, np.nan, 1.0]
    impostor = [0.0, np.nan, np.nan, np.nan]
    det = bio.eer_details(genuine, impostor)
    assert det["crossing"] is False
    assert det["eer"] == 0.75  # menor max(FMR, FNMR) possível
    assert det["threshold"] == 0.0


def test_empty_side_gives_nan():
    assert math.isnan(bio.eer([], [1.0, 2.0]))
    assert math.isnan(bio.eer([np.nan], [1.0], "omit"))
    assert math.isnan(bio.fnmr_at_fmr([1.0], [], 0.01))


# --------------------------------------------------------------------------- #
# Pesos
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("policy", ["reject", "omit"])
def test_integer_weights_equal_replication(ties, policy):
    rng = np.random.default_rng(31 + ties)
    for _ in range(40):
        g, i = random_case(rng, ties, nan_frac=0.15)
        wg = rng.integers(0, 4, g.size)
        wi = rng.integers(0, 4, i.size)
        if wg[~np.isnan(g)].sum() == 0 or wi[~np.isnan(i)].sum() == 0:
            continue
        g_rep = np.repeat(g, wg)
        i_rep = np.repeat(i, wi)
        kw = dict(genuine_weights=wg, impostor_weights=wi)
        weighted = bio.error_rates(g, i, policy, **kw)
        replicated = bio.error_rates(g_rep, i_rep, policy)
        for key in ("thresholds", "fmr", "fnmr"):
            np.testing.assert_allclose(weighted[key], replicated[key], atol=1e-15)
        assert bio.eer(g, i, policy, **kw) == pytest.approx(bio.eer(g_rep, i_rep, policy), abs=1e-14)
        assert bio.eer_with_threshold(g, i, policy, **kw)[1] == bio.eer_with_threshold(
            g_rep, i_rep, policy
        )[1]
        for target in (0.0, 0.05, 0.2):
            assert bio.fnmr_at_fmr(g, i, target, policy, **kw) == pytest.approx(
                bio.fnmr_at_fmr(g_rep, i_rep, target, policy), abs=1e-14
            )
        t = float(np.nanmedian(i))
        assert bio.rates_at_threshold(g, i, t, policy, **kw) == pytest.approx(
            bio.rates_at_threshold(g_rep, i_rep, t, policy)
        )


def test_weights_are_scale_invariant_and_unit_weights_are_neutral():
    rng = np.random.default_rng(41)
    g, i = random_case(rng, ties=True, nan_frac=0.1, n_g=60, n_i=120)
    wg = rng.uniform(0.1, 3, g.size)
    wi = rng.uniform(0.1, 3, i.size)
    base = bio.eer(g, i, genuine_weights=wg, impostor_weights=wi)
    assert bio.eer(g, i, genuine_weights=7 * wg, impostor_weights=0.3 * wi) == pytest.approx(base)
    assert bio.eer(g, i, genuine_weights=np.ones(g.size), impostor_weights=np.ones(i.size)) == bio.eer(g, i)


# --------------------------------------------------------------------------- #
# Utilidades e validação
# --------------------------------------------------------------------------- #
def test_split_scores():
    score = np.array([0.9, 0.1, np.nan, 0.8], dtype=np.float32)
    label = np.array([1, 0, 0, 1], dtype=np.int8)
    genuine, impostor = bio.split_scores(score, label)
    assert genuine.tolist() == pytest.approx([0.9, 0.8])
    assert impostor[0] == pytest.approx(0.1) and np.isnan(impostor[1])
    with pytest.raises(ValueError):
        bio.split_scores(score, [1, 0, 2, 1])
    with pytest.raises(ValueError):
        bio.split_scores(score, [1, 0])


def test_invalid_inputs():
    with pytest.raises(ValueError):
        bio.eer([1.0], [0.0], "ignore")
    with pytest.raises(ValueError):
        bio.eer([np.inf], [0.0])
    with pytest.raises(ValueError):
        bio.fnmr_at_fmr([1.0], [0.0], 1.5)
    with pytest.raises(ValueError):
        bio.eer([1.0, 2.0], [0.0], genuine_weights=[1.0])
    with pytest.raises(ValueError):
        bio.eer([1.0, 2.0], [0.0], genuine_weights=[1.0, -1.0])
    with pytest.raises(ValueError):
        bio.fmr_at_threshold([0.1], np.nan)


def test_float32_scores_and_thresholds_are_consistent():
    rng = np.random.default_rng(51)
    genuine = rng.normal(2, 1, 5000).astype(np.float32)
    impostor = rng.normal(0, 1, 200_000).astype(np.float32)
    value, threshold = bio.eer_with_threshold(genuine, impostor)
    # o limiar devolvido, aplicado diretamente aos escores float32, reproduz as taxas
    fmr = float(np.mean(impostor >= threshold))
    fnmr = float(np.mean(genuine < threshold))
    assert bio.rates_at_threshold(genuine, impostor, threshold) == pytest.approx((fmr, fnmr))
    assert min(fmr, fnmr) - 1e-12 <= value <= max(fmr, fnmr) + 1e-12


def test_det_points_thinning_keeps_real_operating_points():
    rng = np.random.default_rng(61)
    genuine = rng.normal(2.5, 1, 3000)
    impostor = rng.normal(0, 1, 50_000)
    full = bio.det_points(genuine, impostor)
    assert full["fmr"][0] == 1.0 and full["fnmr"][0] == 0.0
    assert full["fmr"][-1] == 0.0 and full["fnmr"][-1] == 1.0
    assert math.isinf(full["thresholds"][-1])
    thin = bio.det_points(genuine, impostor, max_points=200)
    assert 2 <= thin["fmr"].size <= 202
    assert np.all(np.isin(thin["thresholds"], full["thresholds"]))
    index = np.searchsorted(full["thresholds"], thin["thresholds"])
    np.testing.assert_array_equal(full["fmr"][index], thin["fmr"])
    np.testing.assert_array_equal(full["fnmr"][index], thin["fnmr"])
    assert thin["fmr"][0] == 1.0 and thin["fnmr"][-1] == 1.0


def test_summarize_scores_matches_individual_functions():
    rng = np.random.default_rng(71)
    g, i = random_case(rng, ties=False, nan_frac=0.1, n_g=200, n_i=2000)
    summary = bio.summarize_scores(g, i, fmr_targets=(0.01, 0.001))
    assert summary["eer"] == bio.eer(g, i)
    assert summary["threshold"] == bio.eer_with_threshold(g, i)[1]
    assert [p["fmr_target"] for p in summary["fnmr_at_fmr"]] == [0.01, 0.001]
    for point in summary["fnmr_at_fmr"]:
        assert point["fnmr"] == bio.fnmr_at_fmr(g, i, point["fmr_target"])
        assert point["fmr"] <= point["fmr_target"]
    assert summary["n_nan_genuine"] == int(np.isnan(g).sum())


def test_package_exports_the_shared_api():
    from irisauth import metrics

    for name in ("eer", "eer_with_threshold", "fnmr_at_fmr", "error_rates", "split_scores"):
        assert getattr(metrics, name) is getattr(bio, name)


# --------------------------------------------------------------------------- #
# F21: convenção do treino x convenção deste módulo para o limiar em FMR alvo
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_impostor,target,nan_imp", [
    (4000, 0.01, 0), (1000, 0.001, 7), (1234, 0.01, 3), (60, 0.0, 0), (40, 1.0, 2),
])
def test_training_and_metrics_fmr_thresholds_share_the_operating_point(n_impostor, target, nan_imp):
    from irisauth.models.scoring import impostor_threshold_at_fmr, rates_at_threshold

    rng = np.random.default_rng(n_impostor)
    impostor = np.round(rng.normal(0.0, 0.1, n_impostor), 3).astype(np.float32)  # empates de propósito
    genuine = np.round(rng.normal(0.35, 0.1, 400), 3).astype(np.float32)
    impostor[:nan_imp] = np.nan
    genuine[:2] = np.nan
    t_train = impostor_threshold_at_fmr(impostor, target)
    point = bio.threshold_at_fmr(genuine, impostor, target, "reject")
    # o treino grava o extremo inferior do intervalo; este módulo, o superior (um escore observado)
    assert t_train <= point["threshold"]
    observed = np.concatenate([genuine, impostor]).astype(np.float64)
    observed = observed[np.isfinite(observed)]
    assert not np.any((observed >= t_train) & (observed < point["threshold"]))
    assert point["threshold"] == math.inf or point["threshold"] in set(observed.tolist())
    # mesmo ponto de operação (regra escore >= limiar; NaN nunca aceito; política reject)
    rates = rates_at_threshold(genuine, impostor, t_train)
    assert rates["fmr"] == pytest.approx(point["fmr"], abs=1e-15)
    assert rates["fnmr"] == pytest.approx(point["fnmr"], abs=1e-15)
    assert bio.fmr_at_threshold(impostor, t_train) == pytest.approx(point["fmr"], abs=1e-15)


def test_fmr_threshold_conventions_differ_on_new_scores_and_under_omit():
    from irisauth.models.scoring import impostor_threshold_at_fmr

    impostor = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95], dtype=np.float32)
    genuine = np.array([0.97, 0.99], dtype=np.float32)
    t_train = impostor_threshold_at_fmr(impostor, 0.1)           # 1 falso aceite tolerado: logo acima de 0.90
    point = bio.threshold_at_fmr(genuine, impostor, 0.1)
    assert t_train == float(np.nextafter(np.float32(0.90), np.float32(np.inf)))
    assert point["threshold"] == pytest.approx(0.95)              # próximo escore observado
    # um escore NOVO entre os dois limiares: aceito pela convenção do treino, rejeitado pela deste módulo
    new_score = np.float32(0.92)
    assert new_score >= t_train and new_score < point["threshold"]
    # política omit: este módulo tira os NaN do denominador; o treino os mantém (como reject)
    with_nan = np.append(impostor, np.float32(np.nan) * np.ones(10, dtype=np.float32))
    assert impostor_threshold_at_fmr(with_nan, 0.1) == float(np.nextafter(np.float32(0.80), np.float32(np.inf)))
    assert bio.threshold_at_fmr(genuine, with_nan, 0.1, "reject")["threshold"] == pytest.approx(0.90)
    assert bio.threshold_at_fmr(genuine, with_nan, 0.1, "omit")["threshold"] == pytest.approx(0.95)
    assert "Duas convenções de limiar em FMR alvo" in bio.__doc__


# --------------------------------------------------------------------------- #
# ROC e AUC (spec_ml_adicoes, seção 3)
# --------------------------------------------------------------------------- #
def brute_auc(genuine, impostor, policy="reject"):
    """Mann-Whitney por força bruta: NaN = -inf em 'reject' (empate entre NaN vale 1/2), descartado em 'omit'."""
    g = [float(x) for x in genuine]
    i = [float(x) for x in impostor]
    if policy == "omit":
        g = [x for x in g if not math.isnan(x)]
        i = [x for x in i if not math.isnan(x)]
    g = [-math.inf if math.isnan(x) else x for x in g]
    i = [-math.inf if math.isnan(x) else x for x in i]
    total = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in g for b in i)
    return total / (len(g) * len(i))


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("nan_frac", [0.0, 0.2])
@pytest.mark.parametrize("policy", ["reject", "omit"])
def test_auc_matches_brute_force_and_trapezoid(ties, nan_frac, policy):
    rng = np.random.default_rng(int(ties) * 10 + int(nan_frac * 10) + (policy == "omit"))
    for _ in range(25):
        g, i = random_case(rng, ties, nan_frac)
        value = bio.auc(g, i, policy)
        assert value == pytest.approx(brute_auc(g, i, policy), abs=1e-12)
        roc = bio.roc_points(g, i, policy)
        assert bio.auc_trapezoid(roc["fmr"], roc["tmr"]) == pytest.approx(value, abs=1e-12)


def test_auc_matches_scipy_and_sklearn_on_simulated_data():
    from scipy.stats import mannwhitneyu

    rng = np.random.default_rng(31)
    genuine = np.round(rng.normal(1.2, 1.0, 3000), 2)   # arredondado: muitos empates
    impostor = np.round(rng.normal(0.0, 1.0, 9000), 2)
    value = bio.auc(genuine, impostor)
    u = mannwhitneyu(genuine, impostor, alternative="two-sided", method="asymptotic").statistic
    assert value == pytest.approx(u / (genuine.size * impostor.size), abs=1e-12)
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    labels = np.r_[np.ones(genuine.size), np.zeros(impostor.size)]
    assert value == pytest.approx(sklearn_metrics.roc_auc_score(labels, np.r_[genuine, impostor]), abs=1e-12)
    # analítico: P(G > I) = Phi(d' / sqrt(2)) para gaussianas de variância 1
    big = bio.auc(rng.normal(1.0, 1.0, 200_000), rng.normal(0.0, 1.0, 200_000))
    assert big == pytest.approx(norm.cdf(1.0 / math.sqrt(2.0)), abs=3e-3)


def test_auc_nan_policies():
    g = np.array([0.9, 0.8, np.nan, 0.7])
    i = np.array([0.1, np.nan, 0.75, 0.2, np.nan])
    # omit: só os válidos
    assert bio.auc(g, i, "omit") == pytest.approx(brute_auc(g[~np.isnan(g)], i[~np.isnan(i)]))
    # reject: NaN como o pior escore dos dois lados; empate NaN x NaN = 1/2
    finite = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in (0.9, 0.8, 0.7) for b in (0.1, 0.75, 0.2))
    expected = (finite + 3 * 2 + 0.5 * 1 * 2) / (4 * 5)
    assert bio.auc(g, i, "reject") == pytest.approx(expected)
    assert bio.auc(g, i) < bio.auc(g, i, "omit")
    # sem genuínos ou impostores: NaN; sistema perfeito e invertido
    assert math.isnan(bio.auc([], [0.1])) and math.isnan(bio.auc([np.nan], [0.1], "omit"))
    assert bio.auc([2.0, 3.0], [0.0, 1.0]) == 1.0 and bio.auc([0.0], [1.0, 2.0]) == 0.0
    assert bio.auc([1.0, 1.0], [1.0]) == 0.5
    with pytest.raises(ValueError):
        bio.auc(g, i, "ignore")


def test_auc_weights_equal_replication():
    rng = np.random.default_rng(5)
    g, i = random_case(rng, ties=True, nan_frac=0.1, n_g=15, n_i=30)
    wg = rng.integers(0, 4, g.size)
    wi = rng.integers(0, 4, i.size)
    wg[0] = wi[0] = 1
    for policy in ("reject", "omit"):
        expected = bio.auc(np.repeat(g, wg), np.repeat(i, wi), policy)
        got = bio.auc(g, i, policy, genuine_weights=wg, impostor_weights=wi)
        assert got == pytest.approx(expected, abs=1e-12)


def test_auc_is_sorting_based_on_millions_of_pairs():
    rng = np.random.default_rng(9)
    genuine = rng.normal(2.0, 1.0, 20_000).astype(np.float32)
    impostor = rng.normal(0.0, 1.0, 4_000_000).astype(np.float32)   # 8e10 comparações: impossível por matriz
    value = bio.auc(genuine, impostor)
    assert 0.9 < value < 0.95
    # mesma AUC pela regra do trapézio sobre todos os pontos de operação exatos
    roc = bio.roc_points(genuine, impostor)
    assert bio.auc_trapezoid(roc["fmr"], roc["tmr"]) == pytest.approx(value, abs=1e-9)


def test_roc_points_are_the_det_operating_points():
    rng = np.random.default_rng(2)
    g, i = random_case(rng, ties=True, nan_frac=0.2, n_g=40, n_i=90)
    det = bio.det_points(g, i)
    roc = bio.roc_points(g, i)
    np.testing.assert_array_equal(roc["fmr"], det["fmr"])
    np.testing.assert_array_equal(roc["tmr"], 1.0 - det["fnmr"])
    assert roc["thresholds"][-1] == math.inf and roc["fmr"][-1] == 0.0 and roc["tmr"][-1] == 0.0
    # reject com NaN: o menor limiar não chega a (1, 1)
    assert roc["fmr"][0] < 1.0 and roc["tmr"][0] < 1.0
    thin = bio.roc_points(g, i, max_points=10)
    assert thin["fmr"].size <= 12 and set(thin["fmr"].tolist()) <= set(roc["fmr"].tolist())


def test_roc_at_fmr_uses_the_conservative_point():
    rng = np.random.default_rng(3)
    g, i = random_case(rng, ties=True, nan_frac=0.1, n_g=50, n_i=120)
    targets = [0.0, 0.01, 0.05, 0.2, 1.0]
    for policy in ("reject", "omit"):
        grid = bio.roc_at_fmr(g, i, targets, policy)
        for k, target in enumerate(targets):
            point = bio.threshold_at_fmr(g, i, target, policy)
            assert grid["threshold"][k] == point["threshold"] and grid["fnmr"][k] == point["fnmr"]
            assert grid["tmr"][k] == pytest.approx(1.0 - point["fnmr"]) and grid["fmr"][k] <= target + 1e-15
    empty = bio.roc_at_fmr([], [0.1, 0.2], [0.1])
    assert np.isnan(empty["tmr"]).all()
    with pytest.raises(ValueError):
        bio.roc_at_fmr(g, i, [1.5])


def test_auc_trapezoid_and_summary():
    assert bio.auc_trapezoid([0.0, 0.5, 1.0], [0.0, 1.0, 1.0]) == pytest.approx(0.75)
    assert bio.auc_trapezoid([], []) == pytest.approx(0.5)   # só a diagonal (0,0)-(1,1)
    with pytest.raises(ValueError):
        bio.auc_trapezoid([0.1], [0.2, 0.3])
    rng = np.random.default_rng(4)
    g, i = random_case(rng, ties=True, nan_frac=0.1)
    for policy in ("reject", "omit"):
        summary = bio.summarize_scores(g, i, nan_policy=policy, include_auc=True)
        assert summary["auc"] == pytest.approx(bio.auc(g, i, policy), abs=1e-15)
        assert "auc" not in bio.summarize_scores(g, i, nan_policy=policy)  # padrão inalterado (E2/E3)


def test_far_frr_note():
    note = bio.FAR_FRR_NOTE
    assert "ISO/IEC 19795-1" in note and "por transação" in note and "FTE/FTA" in note
    assert "'reject'" in note and "FRR generalizada" in note and "'omit'" in note
