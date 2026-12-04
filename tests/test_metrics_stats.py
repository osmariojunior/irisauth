"""Testes de irisauth.metrics.stats (Wilcoxon pareado e resumos)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps

from irisauth.metrics import stats


def test_wilcoxon_matches_scipy_and_reports_effect_sizes():
    rng = np.random.default_rng(0)
    x = rng.lognormal(1.0, 0.3, 200)
    y = x * rng.lognormal(0.08, 0.1, 200)  # y sistematicamente maior
    out = stats.wilcoxon_paired(x, y)
    ref = sps.wilcoxon(x, y)
    assert out["p_value"] == pytest.approx(ref.pvalue)
    assert out["statistic"] == pytest.approx(ref.statistic)
    assert out["n"] == out["n_nonzero"] == 200 and out["n_zero"] == 0
    assert out["w_plus"] + out["w_minus"] == pytest.approx(200 * 201 / 2)
    assert out["statistic"] == pytest.approx(min(out["w_plus"], out["w_minus"]))
    assert out["rank_biserial"] == pytest.approx((out["w_plus"] - out["w_minus"]) / (200 * 201 / 2))
    assert out["rank_biserial"] < -0.5 and out["median_diff"] < 0
    assert 0 < out["effect_size_r"] <= 1
    # Z da aproximação normal reproduz o valor-p assintótico do scipy
    asymptotic = sps.wilcoxon(x, y, method="asymptotic", correction=False)
    assert 2 * sps.norm.sf(abs(out["z"])) == pytest.approx(asymptotic.pvalue, rel=1e-6)
    one_sided = stats.wilcoxon_paired(x, y, alternative="less")
    assert one_sided["p_value"] == pytest.approx(sps.wilcoxon(x, y, alternative="less").pvalue)
    assert one_sided["p_value"] < out["p_value"]


def test_wilcoxon_extreme_and_null_cases():
    x = np.arange(1.0, 21.0)
    up = stats.wilcoxon_paired(x + np.linspace(0.1, 2.0, 20), x)
    assert up["rank_biserial"] == 1.0 and up["w_minus"] == 0.0
    assert up["p_value"] == pytest.approx(2 / 2**20)  # exato, sem empates
    assert up["effect_size_r"] > 0.8
    same = stats.wilcoxon_paired(x, x)
    assert same["p_value"] == 1.0 and same["n_nonzero"] == 0 and same["rank_biserial"] == 0.0
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 400)
    null = stats.wilcoxon_paired(a + rng.normal(0, 1, 400), a + rng.normal(0, 1, 400))
    assert abs(null["rank_biserial"]) < 0.15 and null["p_value"] > 0.01


def test_wilcoxon_handles_zeros_ties_nan_and_shift():
    x = np.array([10.0, 12.0, 11.0, 15.0, np.nan, 9.0, 14.0, 13.0, 10.0])
    y = np.array([9.0, 12.0, 13.0, 12.0, 8.0, np.nan, 10.0, 11.0, 9.0])
    out = stats.wilcoxon_paired(x, y)
    assert out["n"] == 7 and out["n_dropped"] == 2 and out["n_zero"] == 1 and out["n_nonzero"] == 6
    d = np.array([1.0, -2.0, 3.0, 4.0, 2.0, 1.0])
    ranks = sps.rankdata(np.abs(d))
    assert out["w_plus"] == ranks[d > 0].sum() and out["w_minus"] == ranks[d < 0].sum()
    assert out["median_diff"] == pytest.approx(np.median([1, 0, -2, 3, 4, 2, 1]))
    # deslocamento constante: pseudomediana de Hodges-Lehmann = deslocamento
    base = np.random.default_rng(2).normal(50, 5, 100)
    shift = stats.wilcoxon_paired(base + 3.5, base)
    assert shift["hodges_lehmann"] == pytest.approx(3.5)
    assert shift["mean_diff"] == pytest.approx(3.5)
    assert stats.wilcoxon_paired(base + 3.5, base, hl_max_n=10)["hodges_lehmann"] is None
    with pytest.raises(ValueError):
        stats.wilcoxon_paired([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        stats.wilcoxon_paired([1.0], [2.0], alternative="maior")
    with pytest.raises(ValueError):
        stats.wilcoxon_paired([np.nan], [1.0])


def test_summarize_and_repetitions():
    out = stats.summarize([0.02, 0.03, 0.025, 0.035, 0.03])
    assert out["n"] == 5 and out["n_missing"] == 0
    assert out["mean"] == pytest.approx(0.028)
    assert out["std"] == pytest.approx(np.std([0.02, 0.03, 0.025, 0.035, 0.03], ddof=1))
    assert (out["min"], out["max"], out["median"]) == (0.02, 0.035, 0.03)
    with_nan = stats.summarize([1.0, np.nan, 3.0])
    assert with_nan["n"] == 2 and with_nan["n_missing"] == 1 and with_nan["mean"] == 2.0
    single = stats.summarize([4.2])
    assert single["mean"] == 4.2 and math.isnan(single["std"])
    assert stats.summarize([])["n"] == 0
    table = stats.summarize_repetitions({"eer": [0.01, 0.03], "fnmr": [0.1, 0.2, 0.3]})
    assert table["eer"]["mean"] == pytest.approx(0.02) and table["fnmr"]["n"] == 3


def test_describe_latency():
    values = np.arange(1.0, 101.0)
    out = stats.describe_latency(values)
    assert out["n"] == 100 and out["mean"] == 50.5 and out["min"] == 1.0 and out["max"] == 100.0
    assert out["p50"] == pytest.approx(50.5) and out["p95"] == pytest.approx(np.percentile(values, 95))
    assert set(out) == {"n", "mean", "std", "min", "max", "p50", "p90", "p95", "p99"}


def test_summarize_folds_keeps_fold_indices():
    table = stats.summarize_folds({"eer": {2: 0.03, 0: 0.01}, "fnmr": {"1": 0.2, "0": 0.1}})
    assert table["eer"]["folds"] == [0, 2] and table["eer"]["mean"] == pytest.approx(0.02)
    assert table["fnmr"]["folds"] == [0, 1] and table["fnmr"]["std"] == pytest.approx(np.std([0.1, 0.2], ddof=1))
