"""Testes de irisauth.metrics.bootstrap: exatidão, reprodutibilidade e cobertura."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from irisauth.metrics import biometric as bio
from irisauth.metrics import bootstrap as bs

METRICS = ("eer", "fnmr@fmr=0.1", "fnmr@fmr=0.01", "fnmr@fmr=0")


# --------------------------------------------------------------------------- #
# Dados simulados com estrutura de indivíduos
# --------------------------------------------------------------------------- #
def simulate(n_subjects=12, eyes=2, per_class=3, seed=0, d=1.5, ties=False, nan_frac=0.0, shift_b=0.3):
    """Conjunto de pares completo (protocolo do projeto) e escores de dois sistemas.

    Devolve dict com score_a, score_b, label, subj_a, subj_b, n_subjects e os
    vetores por imagem (subj, cls) para as implementações ingênuas.
    """
    rng = np.random.default_rng(seed)
    subj = np.repeat(np.arange(n_subjects), eyes * per_class)
    cls = np.repeat(np.arange(n_subjects * eyes), per_class)
    n = subj.size
    ia, ib = np.triu_indices(n, 1)
    same_class = cls[ia] == cls[ib]
    same_subj = subj[ia] == subj[ib]
    keep = same_class | ~same_subj  # exclui esquerdo x direito do mesmo indivíduo
    ia, ib = ia[keep], ib[keep]
    label = same_class[keep].astype(np.int8)
    quality = rng.normal(0, 0.5, n)
    subj_eff = rng.normal(0, 0.4, n_subjects)
    common = quality[ia] + quality[ib] + subj_eff[subj[ia]] + subj_eff[subj[ib]]
    score_a = np.where(label == 1, d, 0.0) + common + rng.normal(0, 1, ia.size)
    score_b = np.where(label == 1, d + shift_b, 0.0) + common + rng.normal(0, 1, ia.size)
    if ties:
        score_a = np.round(score_a * 2) / 2
        score_b = np.round(score_b * 2) / 2
    if nan_frac:
        bad = rng.random(n) < nan_frac
        score_b = np.where(bad[ia] | bad[ib], np.nan, score_b)
        bad_a = rng.random(n) < nan_frac / 2
        score_a = np.where(bad_a[ia] | bad_a[ib], np.nan, score_a)
    return {
        "score_a": score_a.astype(np.float32),
        "score_b": score_b.astype(np.float32),
        "label": label,
        "subj_a": subj[ia].astype(np.int32),
        "subj_b": subj[ib].astype(np.int32),
        "n_subjects": n_subjects,
        "img_a": ia,
        "img_b": ib,
        "subj": subj,
        "cls": cls,
    }


def weighted_reference(data, key, mult, policy, metrics=METRICS):
    """Métricas de uma réplica pelo caminho ponderado direto de biometric.py."""
    score, label = data[key], data["label"]
    genuine, impostor = bio.split_scores(score, label)
    gen, imp = label == 1, label == 0
    wg = mult[data["subj_a"][gen]]
    wi = mult[data["subj_a"][imp]] * mult[data["subj_b"][imp]]
    kw = dict(genuine_weights=wg, impostor_weights=wi)
    out = []
    for name in metrics:
        if name == "eer":
            out.append(bio.eer(genuine, impostor, policy, **kw))
        else:
            target = float(name.split("=")[1])
            out.append(bio.fnmr_at_fmr(genuine, impostor, target, policy, **kw))
    return np.array(out)


def naive_resampled_scores(data, key, mult):
    """Reamostragem ingênua de primeira ordem: materializa as cópias dos indivíduos.

    Cria a lista de (cópia, imagem) do conjunto reamostrado e enumera todos os
    pares de imagens: mesma cópia e mesma classe -> genuíno; indivíduos
    diferentes -> impostor; mesmo indivíduo em outra situação -> excluído.
    """
    n = data["subj"].size
    matrix = np.full((n, n), np.nan)
    matrix[data["img_a"], data["img_b"]] = data[key]
    matrix[data["img_b"], data["img_a"]] = data[key]
    valid = np.zeros((n, n), dtype=bool)
    valid[data["img_a"], data["img_b"]] = True
    valid[data["img_b"], data["img_a"]] = True
    items = []  # (id da cópia, índice da imagem)
    copy_id = 0
    for s, m in enumerate(mult):
        for _ in range(int(m)):
            items.extend((copy_id, int(img)) for img in np.flatnonzero(data["subj"] == s))
            copy_id += 1
    genuine, impostor = [], []
    for x in range(len(items)):
        cx, ix = items[x]
        for y in range(x + 1, len(items)):
            cy, iy = items[y]
            same_subject = data["subj"][ix] == data["subj"][iy]
            if cx == cy and data["cls"][ix] == data["cls"][iy]:
                assert valid[ix, iy]
                genuine.append(matrix[ix, iy])
            elif not same_subject:
                assert valid[ix, iy]
                impostor.append(matrix[ix, iy])
    return np.array(genuine), np.array(impostor)


# --------------------------------------------------------------------------- #
# Exatidão do motor rápido
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("nan_frac", [0.0, 0.15])
@pytest.mark.parametrize("policy", ["reject", "omit"])
def test_fast_engine_equals_weighted_reference(ties, nan_frac, policy):
    for seed in range(6):
        data = simulate(seed=seed, ties=ties, nan_frac=nan_frac)
        S = data["n_subjects"]
        mult = bs.draw_multiplicities(S, 25, seed)
        mult = np.vstack([mult, np.ones((1, S), dtype=mult.dtype)])
        for blocks_kw in ({}, {"max_cells": 66 * 7, "min_block": 5}):
            ps = bs.PairScoreSet(
                data["score_b"], data["label"], data["subj_a"], data["subj_b"], S, policy, **blocks_kw
            )
            got = ps.evaluate(mult, METRICS)
            for r in range(mult.shape[0]):
                ref = weighted_reference(data, "score_b", mult[r], policy)
                np.testing.assert_allclose(
                    [got[m][r] for m in METRICS], ref, rtol=0, atol=1e-12, equal_nan=True
                )
            # réplica com todas as multiplicidades 1 = estimativa pontual
            point = ps.point(METRICS)
            np.testing.assert_allclose(
                [got[m][-1] for m in METRICS], [point[m] for m in METRICS], atol=1e-12
            )
        assert ps.n_blocks > 3  # a variante com blocos pequenos exercita várias janelas


# --------------------------------------------------------------------------- #
# AUC no bootstrap (exata em cada réplica)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("nan_frac", [0.0, 0.15])
@pytest.mark.parametrize("policy", ["reject", "omit"])
def test_auc_engine_equals_weighted_mann_whitney(ties, nan_frac, policy):
    for seed in range(4):
        data = simulate(seed=seed, ties=ties, nan_frac=nan_frac)
        S = data["n_subjects"]
        mult = np.vstack([bs.draw_multiplicities(S, 20, seed), np.ones((1, S), dtype=np.int32)])
        genuine, impostor = bio.split_scores(data["score_b"], data["label"])
        gen, imp = data["label"] == 1, data["label"] == 0
        # blocos pequenos: várias fatias de posições, de impostores e de pares no cálculo de H
        for kw in ({}, {"max_cells": 12 * 7, "min_block": 5}):
            ps = bs.PairScoreSet(data["score_b"], data["label"], data["subj_a"], data["subj_b"], S, policy, **kw)
            got = ps.evaluate(mult, ("eer", "auc"))
            for r in range(mult.shape[0]):
                m = mult[r]
                ref = bio.auc(genuine, impostor, policy, genuine_weights=m[data["subj_a"][gen]],
                              impostor_weights=m[data["subj_a"][imp]] * m[data["subj_b"][imp]])
                assert got["auc"][r] == pytest.approx(ref, abs=1e-12)
            assert got["auc"][-1] == pytest.approx(ps.point(("auc",))["auc"], abs=1e-12)
            assert ps.point(("auc",))["auc"] == pytest.approx(bio.auc(genuine, impostor, policy), abs=1e-15)


def test_auc_equals_naive_replication_of_subjects():
    data = simulate(n_subjects=5, per_class=2, seed=4, ties=True, nan_frac=0.1)
    mult = np.array([2, 0, 1, 1, 1])
    ps = bs.PairScoreSet(data["score_b"], data["label"], data["subj_a"], data["subj_b"], 5, "reject")
    got = ps.evaluate(mult[None, :], ("auc",))["auc"][0]
    genuine, impostor = naive_resampled_scores(data, "score_b", mult)
    assert got == pytest.approx(bio.auc(genuine, impostor, "reject"), abs=1e-12)


def test_adding_auc_does_not_change_the_eer_replicates():
    data = simulate(seed=7, nan_frac=0.1)
    args = (data["score_a"], data["score_b"], data["label"], data["subj_a"], data["subj_b"])
    kw = dict(n_boot=60, seed=11, n_subjects=data["n_subjects"])
    plain = bs.paired_bootstrap(*args, metrics=("eer", "fnmr@fmr=0.01"), **kw)
    with_auc = bs.paired_bootstrap(*args, metrics=("eer", "fnmr@fmr=0.01", "auc"), **kw)
    for group in ("a", "b", "diff"):
        for metric in ("eer", "fnmr@fmr=0.01"):
            np.testing.assert_array_equal(getattr(plain, group)[metric].samples,
                                          getattr(with_auc, group)[metric].samples)
    diff = with_auc.diff["auc"]
    assert diff.estimate == pytest.approx(with_auc.a["auc"].estimate - with_auc.b["auc"].estimate)
    np.testing.assert_allclose(diff.samples, with_auc.a["auc"].samples - with_auc.b["auc"].samples)
    assert diff.ci_low <= diff.estimate <= diff.ci_high
    assert 0.0 <= with_auc.a["auc"].ci_low <= with_auc.a["auc"].ci_high <= 1.0
    # agregado entre folds também carrega a AUC
    reps = [bs.paired_bootstrap(*args, metrics=("eer", "auc"), n_boot=30, seed=s, n_subjects=data["n_subjects"])
            for s in (1, 2)]
    agg = bs.aggregate_folds(reps, folds=[0, 1])
    assert agg.diff["auc"].estimate == pytest.approx(np.mean([r.diff["auc"].estimate for r in reps]))


def test_auc_of_replicate_without_impostors_is_nan():
    data = simulate(n_subjects=4, seed=1)
    ps = bs.PairScoreSet(data["score_a"], data["label"], data["subj_a"], data["subj_b"], 4)
    got = ps.evaluate(np.array([[4, 0, 0, 0], [1, 1, 1, 1]]), ("auc",))["auc"]
    assert np.isnan(got[0]) and np.isfinite(got[1])


def test_block_layout_does_not_change_results():
    data = simulate(n_subjects=20, seed=5, ties=True, nan_frac=0.05)
    S = data["n_subjects"]
    mult = bs.draw_multiplicities(S, 40, 123)
    args = (data["score_a"], data["label"], data["subj_a"], data["subj_b"], S)
    one_block = bs.PairScoreSet(*args, max_cells=1).evaluate(mult, METRICS)
    many_blocks = bs.PairScoreSet(*args, max_cells=190 * 40, min_block=3).evaluate(mult, METRICS)
    for name in METRICS:
        np.testing.assert_allclose(one_block[name], many_blocks[name], rtol=0, atol=1e-12)


def test_weights_equal_naive_replication_of_subjects():
    data = simulate(n_subjects=6, eyes=2, per_class=3, seed=9, nan_frac=0.1)
    S = data["n_subjects"]
    mult = bs.draw_multiplicities(S, 12, 77)
    assert (mult == 0).any() and (mult >= 2).any()
    for key in ("score_a", "score_b"):
        ps = bs.PairScoreSet(data[key], data["label"], data["subj_a"], data["subj_b"], S)
        got = ps.evaluate(mult, METRICS)
        for r in range(mult.shape[0]):
            genuine, impostor = naive_resampled_scores(data, key, mult[r])
            assert bio.eer(genuine, impostor) == pytest.approx(got["eer"][r], abs=1e-12)
            for name in METRICS[1:]:
                target = float(name.split("=")[1])
                assert bio.fnmr_at_fmr(genuine, impostor, target) == pytest.approx(
                    got[name][r], abs=1e-12
                )


def test_paired_bootstrap_agrees_with_slow_naive_implementation():
    data = simulate(n_subjects=7, eyes=1, per_class=4, seed=4)
    S = data["n_subjects"]
    n_boot, seed, level = 60, 2024, 0.90
    res = bs.paired_bootstrap(
        data["score_a"], data["score_b"], data["label"], data["subj_a"], data["subj_b"],
        metrics=("eer",), n_boot=n_boot, seed=seed, ci_level=level, n_subjects=S,
    )
    # implementação ingênua completa: mesmas multiplicidades, cópias materializadas
    mult = np.random.default_rng(seed).multinomial(S, np.full(S, 1 / S), size=n_boot)
    diffs = []
    for r in range(n_boot):
        ga, ia = naive_resampled_scores(data, "score_a", mult[r])
        gb, ib = naive_resampled_scores(data, "score_b", mult[r])
        diffs.append(bio.eer(ga, ia) - bio.eer(gb, ib))
    diffs = np.array(diffs)
    np.testing.assert_allclose(res.diff["eer"].samples, diffs, atol=1e-12)
    low, high = np.quantile(diffs, [0.05, 0.95])
    assert res.diff["eer"].ci_low == pytest.approx(low)
    assert res.diff["eer"].ci_high == pytest.approx(high)
    ga, ia = bio.split_scores(data["score_a"], data["label"])
    gb, ib = bio.split_scores(data["score_b"], data["label"])
    assert res.diff["eer"].estimate == pytest.approx(bio.eer(ga, ia) - bio.eer(gb, ib))
    assert res.a["eer"].estimate == bio.eer(ga, ia)


def test_chunked_evaluation_matches_row_by_row():
    data = simulate(n_subjects=10, seed=2)
    S = data["n_subjects"]
    ps = bs.PairScoreSet(data["score_a"], data["label"], data["subj_a"], data["subj_b"], S)
    mult = bs.draw_multiplicities(S, 300, 5)  # mais linhas que um bloco interno (256)
    whole = ps.evaluate(mult, ("eer", "fnmr@fmr=0.01"))
    for r in (0, 1, 255, 256, 299):
        single = ps.evaluate(mult[r : r + 1], ("eer", "fnmr@fmr=0.01"))
        assert single["eer"][0] == whole["eer"][r]
        assert single["fnmr@fmr=0.01"][0] == whole["fnmr@fmr=0.01"][r]


# --------------------------------------------------------------------------- #
# Reprodutibilidade e propriedades
# --------------------------------------------------------------------------- #
def test_multiplicities():
    mult = bs.draw_multiplicities(50, 200, 1)
    assert mult.shape == (200, 50)
    assert np.all(mult.sum(axis=1) == 50) and mult.min() >= 0
    np.testing.assert_array_equal(mult, bs.draw_multiplicities(50, 200, 1))
    assert not np.array_equal(mult, bs.draw_multiplicities(50, 200, 2))
    # média ~1 e variância ~1 - 1/S por indivíduo (multinomial)
    assert mult.mean() == pytest.approx(1.0)
    assert mult.var() == pytest.approx(1 - 1 / 50, rel=0.1)


def test_reproducible_with_seed():
    data = simulate(seed=1)
    args = (data["score_a"], data["score_b"], data["label"], data["subj_a"], data["subj_b"])
    kw = dict(metrics=("eer", "fnmr@fmr=0.01"), n_boot=80, n_subjects=data["n_subjects"])
    r1 = bs.paired_bootstrap(*args, seed=42, **kw)
    r2 = bs.paired_bootstrap(*args, seed=42, **kw)
    r3 = bs.paired_bootstrap(*args, seed=43, **kw)
    for name in ("eer", "fnmr@fmr=0.01"):
        np.testing.assert_array_equal(r1.diff[name].samples, r2.diff[name].samples)
        assert r1.diff[name].ci_low == r2.diff[name].ci_low
    assert not np.array_equal(r1.diff["eer"].samples, r3.diff["eer"].samples)
    assert r1.diff["eer"].estimate == r3.diff["eer"].estimate  # a estimativa pontual não depende da semente
    # o bootstrap de um sistema usa as mesmas réplicas do pareado
    single = bs.bootstrap_metrics(
        data["score_a"], data["label"], data["subj_a"], data["subj_b"], seed=42, **kw
    )
    np.testing.assert_array_equal(single["eer"].samples, r1.a["eer"].samples)
    assert single["eer"].ci_low == r1.a["eer"].ci_low
    assert single.meta["n_boot"] == 80 and single.meta["seed"] == 42


def test_paired_difference_structure():
    data = simulate(seed=3, nan_frac=0.1)
    args = (data["label"], data["subj_a"], data["subj_b"])
    res = bs.paired_bootstrap(data["score_a"], data["score_b"], *args, n_boot=100, seed=7,
                              n_subjects=data["n_subjects"])
    d = res.diff["eer"]
    np.testing.assert_allclose(d.samples, res.a["eer"].samples - res.b["eer"].samples)
    assert d.estimate == pytest.approx(res.a["eer"].estimate - res.b["eer"].estimate)
    assert d.ci_low <= d.ci_high and d.n_valid == d.n_boot == 100
    assert res.meta["n_nan_genuine_b"] > 0 and res.meta["paired"] is True
    as_dict = res.to_dict()
    assert "samples" not in as_dict["diff"]["eer"]
    assert len(res.to_dict(include_samples=True)["diff"]["eer"]["samples"]) == 100
    # sistema comparado consigo mesmo: diferença identicamente nula
    same = bs.paired_bootstrap(data["score_a"], data["score_a"], *args, n_boot=50, seed=7)
    assert np.all(same.diff["eer"].samples == 0.0)
    assert (same.diff["eer"].ci_low, same.diff["eer"].ci_high) == (0.0, 0.0)
    # trocar A e B inverte o sinal
    swapped = bs.paired_bootstrap(data["score_b"], data["score_a"], *args, n_boot=100, seed=7,
                                  n_subjects=data["n_subjects"])
    np.testing.assert_allclose(swapped.diff["eer"].samples, -d.samples)
    assert swapped.diff["eer"].ci_high == pytest.approx(-d.ci_low)


def test_pairing_reduces_the_variance_of_the_difference():
    data = simulate(n_subjects=30, eyes=1, per_class=4, seed=8)
    res = bs.paired_bootstrap(data["score_a"], data["score_b"], data["label"], data["subj_a"],
                              data["subj_b"], n_boot=300, seed=1, n_subjects=30)
    # A e B compartilham os efeitos de imagem/indivíduo: a diferença pareada varia
    # menos do que variaria com reamostragens independentes.
    independent = math.hypot(res.a["eer"].std_error, res.b["eer"].std_error)
    assert res.diff["eer"].std_error < 0.9 * independent


def test_nan_reject_floor_in_every_replicate():
    data = simulate(seed=6, nan_frac=0.2)
    S = data["n_subjects"]
    ps = bs.PairScoreSet(data["score_b"], data["label"], data["subj_a"], data["subj_b"], S)
    mult = bs.draw_multiplicities(S, 50, 3)
    out = ps.evaluate(mult, ("fnmr@fmr=1", "eer"))
    gen = data["label"] == 1
    nan_gen = np.isnan(data["score_b"][gen])
    floor = (mult[:, data["subj_a"][gen]] * nan_gen).sum(axis=1) / mult[:, data["subj_a"][gen]].sum(axis=1)
    # com FMR alvo 1 (aceita tudo) sobra exatamente a fração de genuínos sem template
    np.testing.assert_allclose(out["fnmr@fmr=1"], floor, atol=1e-12)
    omit = bs.PairScoreSet(data["score_b"], data["label"], data["subj_a"], data["subj_b"], S, "omit")
    assert np.all(omit.evaluate(mult, ("fnmr@fmr=1",))["fnmr@fmr=1"] == 0.0)


def test_validation_errors():
    data = simulate(seed=0)
    label, sa, sb = data["label"], data["subj_a"], data["subj_b"]
    with pytest.raises(ValueError, match="impostores do mesmo indivíduo"):
        bs.PairScoreSet(data["score_a"], np.zeros_like(label), sa, sb)
    with pytest.raises(ValueError, match="genuínos entre indivíduos diferentes"):
        bs.PairScoreSet(data["score_a"], np.ones_like(label), sa, sb)
    with pytest.raises(ValueError, match="n_subjects"):
        bs.PairScoreSet(data["score_a"], label, sa, sb, n_subjects=3)
    with pytest.raises(ValueError, match="alinhados"):
        bs.paired_bootstrap(data["score_a"], data["score_b"][:-1], label, sa, sb)
    with pytest.raises(ValueError, match="métrica desconhecida"):
        bs.bootstrap_metrics(data["score_a"], label, sa, sb, metrics=("d_prime",), n_boot=5)
    ps = bs.PairScoreSet(data["score_a"], label, sa, sb)
    with pytest.raises(ValueError, match="multiplicities"):
        ps.evaluate(np.ones((3, ps.n_subjects + 1)))
    assert bs.fnmr_at_fmr_name(0.001) == "fnmr@fmr=0.001"
    assert bs.fnmr_at_fmr_name(0.01) == "fnmr@fmr=0.01"


def test_replicate_without_impostors_is_nan_not_crash():
    data = simulate(n_subjects=4, eyes=1, per_class=3, seed=0)
    ps = bs.PairScoreSet(data["score_a"], data["label"], data["subj_a"], data["subj_b"], 4)
    mult = np.array([[4, 0, 0, 0], [1, 1, 1, 1]])  # 1ª réplica: um único indivíduo
    out = ps.evaluate(mult, ("eer",))
    assert math.isnan(out["eer"][0]) and np.isfinite(out["eer"][1])
    est = bs.Estimate.from_samples("eer", 0.1, out["eer"], 0.95)
    assert est.n_valid == 1 and est.n_boot == 2


# --------------------------------------------------------------------------- #
# Cobertura em dados simulados com estrutura de indivíduos
# --------------------------------------------------------------------------- #
def test_coverage_on_subject_structured_population():
    """IC de 95% do EER deve cobrir o EER populacional em ~95% dos conjuntos.

    População: genuínos ~ N(d + a_s, 1), impostores ~ N(b_s + b_t, 1), com
    efeitos por indivíduo a_s ~ N(0, sa^2) e b_s ~ N(0, sb^2). As marginais
    são gaussianas, logo EER = Phi(-d / (sg + si)).
    """
    d, sa, sb = 2.5, 0.7, 0.3
    true_eer = norm.cdf(-d / (math.sqrt(1 + sa**2) + math.sqrt(1 + 2 * sb**2)))
    n_subjects, per_class, n_sets, n_boot = 40, 4, 200, 200
    subj = np.repeat(np.arange(n_subjects), per_class)
    ia, ib = np.triu_indices(subj.size, 1)
    label = (subj[ia] == subj[ib]).astype(np.int8)
    s_a, s_b = subj[ia], subj[ib]
    rng = np.random.default_rng(20261215)
    covered, estimates, std_errors = 0, [], []
    for k in range(n_sets):
        a = rng.normal(0, sa, n_subjects)
        b = rng.normal(0, sb, n_subjects)
        score = np.where(label == 1, d + a[s_a], b[s_a] + b[s_b]) + rng.normal(0, 1, ia.size)
        res = bs.bootstrap_metrics(score, label, s_a, s_b, n_boot=n_boot, seed=k,
                                   n_subjects=n_subjects)["eer"]
        covered += res.ci_low <= true_eer <= res.ci_high
        estimates.append(res.estimate)
        std_errors.append(res.std_error)
    coverage = covered / n_sets
    # binomial(200, 0.95): desvio padrão 0,015; folga para a discretização do EER
    assert 0.88 <= coverage <= 0.995, coverage
    # o erro padrão do bootstrap acompanha a variação real entre conjuntos
    ratio = float(np.mean(std_errors) / np.std(estimates, ddof=1))
    assert 0.8 <= ratio <= 1.25, ratio
    assert np.mean(estimates) == pytest.approx(true_eer, abs=0.01)


# --------------------------------------------------------------------------- #
# Repetições e não inferioridade
# --------------------------------------------------------------------------- #
def _repetitions(n=3, n_subjects=12, same_data=False):
    reps = []
    for r in range(n):
        data = simulate(n_subjects=n_subjects, seed=0 if same_data else 10 + r)
        first = 0 if same_data else 4 * r  # conjuntos de indivíduos com sobreposição parcial
        data["subjects"] = np.array([f"S{first + j:04d}" for j in range(n_subjects)])
        reps.append(data)
    return reps


def test_aggregate_over_repetitions_independent():
    reps = _repetitions()
    results, agg = bs.paired_bootstrap_repetitions(reps, metrics=("eer", "fnmr@fmr=0.01"),
                                                   n_boot=120, seed=99)
    assert len(results) == 3 and agg.meta["n_repetitions"] == 3 and agg.meta["mode"] == "independent"
    seeds = [r.meta["seed"] for r in results]
    assert len(set(seeds)) == 3 and seeds == bs.repetition_seeds(99, 3)
    for name in ("eer", "fnmr@fmr=0.01"):
        points = [r.diff[name].estimate for r in results]
        assert agg.diff[name].estimate == pytest.approx(np.mean(points))
        assert agg.per_repetition["diff"][name] == pytest.approx(points)
        assert agg.across["diff"][name]["std"] == pytest.approx(np.std(points, ddof=1))
        stacked = np.mean([r.diff[name].samples for r in results], axis=0)
        np.testing.assert_allclose(agg.diff[name].samples, stacked)
        assert agg.diff[name].ci_low == pytest.approx(np.quantile(stacked, 0.025))
    assert agg.a["eer"].estimate == pytest.approx(np.mean([r.a["eer"].estimate for r in results]))
    # a média de 3 repetições independentes varia menos que uma repetição
    assert agg.diff["eer"].std_error < np.mean([r.diff["eer"].std_error for r in results])
    # reagregar resultados salvos dá o mesmo
    again = bs.aggregate_repetitions(results)
    assert again.diff["eer"].ci_high == agg.diff["eer"].ci_high
    assert set(agg.to_dict()) == {"groups", "per_repetition", "across", "meta"}


def test_aggregate_refuses_repeated_seeds():
    reps = _repetitions(2)
    one = [
        bs.paired_bootstrap(d["score_a"], d["score_b"], d["label"], d["subj_a"], d["subj_b"],
                            n_boot=20, seed=5, n_subjects=d["n_subjects"])
        for d in reps
    ]
    with pytest.raises(ValueError, match="mesma semente"):
        bs.aggregate_repetitions(one)
    assert bs.aggregate_repetitions(one, check_seeds=False).meta["n_repetitions"] == 2
    other = bs.paired_bootstrap(reps[0]["score_a"], reps[0]["score_b"], reps[0]["label"],
                                reps[0]["subj_a"], reps[0]["subj_b"], n_boot=30, seed=6)
    with pytest.raises(ValueError, match="n_boot"):
        bs.aggregate_repetitions([one[0], other])


def test_joint_mode_shares_multiplicities_between_repetitions():
    # Repetições idênticas (mesmos indivíduos e escores): no modo conjunto as
    # réplicas coincidem e a média não reduz a variância; no independente reduz.
    reps = _repetitions(3, same_data=True)
    joint_results, joint = bs.paired_bootstrap_repetitions(reps, n_boot=150, seed=1, mode="joint")
    for other in joint_results[1:]:
        np.testing.assert_array_equal(other.diff["eer"].samples, joint_results[0].diff["eer"].samples)
    np.testing.assert_allclose(joint.diff["eer"].samples, joint_results[0].diff["eer"].samples)
    assert joint.meta["n_union_subjects"] == 12
    _, indep = bs.paired_bootstrap_repetitions(reps, n_boot=150, seed=1, mode="independent")
    assert indep.diff["eer"].std_error < 0.8 * joint.diff["eer"].std_error
    # sobreposição parcial: a união tem mais indivíduos que cada repetição
    partial = _repetitions(3)
    results, agg = bs.paired_bootstrap_repetitions(partial, n_boot=60, seed=1, mode="joint")
    assert agg.meta["n_union_subjects"] == 20 and agg.diff["eer"].n_valid == 60
    with pytest.raises(ValueError, match="subjects"):
        bs.paired_bootstrap_repetitions([{k: v for k, v in partial[0].items() if k != "subjects"}],
                                        n_boot=5, mode="joint")


# --------------------------------------------------------------------------- #
# Folds da validação cruzada (blocos de teste disjuntos)
# --------------------------------------------------------------------------- #
def _folds(n_folds=3, n_subjects=10, done=None):
    """Blocos de teste DISJUNTOS, como na validação cruzada por indivíduo."""
    out = {}
    for k in (range(n_folds) if done is None else done):
        data = simulate(n_subjects=n_subjects, seed=30 + k)
        data["subjects"] = np.array([f"S{k * n_subjects + j:04d}" for j in range(n_subjects)])
        out[k] = data
    return out


def test_paired_bootstrap_folds_is_stratified_by_fold():
    folds = _folds(3)
    results, agg = bs.paired_bootstrap_folds(folds, metrics=("eer", "fnmr@fmr=0.01"), n_boot=80, seed=7)
    assert sorted(results) == [0, 1, 2] and agg.folds == [0, 1, 2]
    assert agg.meta["stratified_by"] == "fold" and agg.meta["n_folds"] == 3
    assert agg.meta["disjoint_test_subjects"] is True
    # a semente do fold k é o item k de fold_bootstrap_seeds
    seeds = bs.fold_bootstrap_seeds(7, 3)
    assert [results[k].meta["seed"] for k in range(3)] == seeds
    assert [results[k].meta["fold"] for k in range(3)] == [0, 1, 2]
    # cada fold mantém o seu número de indivíduos em toda réplica (estrato)
    for k, data in folds.items():
        mult = bs.draw_multiplicities(len(data["subjects"]), 80, seeds[k])
        assert np.all(mult.sum(axis=1) == len(data["subjects"]))
        ref = bs.paired_bootstrap(data["score_a"], data["score_b"], data["label"], data["subj_a"],
                                  data["subj_b"], n_boot=80, seed=seeds[k], metrics=("eer", "fnmr@fmr=0.01"),
                                  n_subjects=len(data["subjects"]))
        np.testing.assert_array_equal(ref.diff["eer"].samples, results[k].diff["eer"].samples)
    # agregado = média entre folds, das estimativas e das réplicas
    for name in ("eer", "fnmr@fmr=0.01"):
        points = [results[k].diff[name].estimate for k in range(3)]
        assert agg.diff[name].estimate == pytest.approx(np.mean(points))
        np.testing.assert_allclose(agg.diff[name].samples,
                                   np.mean([results[k].diff[name].samples for k in range(3)], axis=0))
        assert agg.per_fold["diff"][name] == pytest.approx(dict(enumerate(points)))
    # reagregar a partir dos resultados salvos dá o mesmo
    again = bs.aggregate_folds(results)
    assert again.diff["eer"].ci_high == agg.diff["eer"].ci_high and again.folds == [0, 1, 2]


def test_fold_seed_does_not_depend_on_which_folds_are_done():
    all_folds = _folds(4)
    full, _ = bs.paired_bootstrap_folds(all_folds, n_boot=40, seed=3, n_folds=4)
    partial, agg = bs.paired_bootstrap_folds({k: all_folds[k] for k in (1, 3)}, n_boot=40, seed=3, n_folds=4)
    assert agg.folds == [1, 3] and agg.meta["n_folds"] == 4
    for k in (1, 3):
        assert partial[k].meta["seed"] == full[k].meta["seed"]
        np.testing.assert_array_equal(partial[k].diff["eer"].samples, full[k].diff["eer"].samples)


def test_joint_mode_over_disjoint_folds_resamples_the_union():
    folds = _folds(3, n_subjects=8)
    results, joint = bs.paired_bootstrap_folds(folds, n_boot=60, seed=11, mode="joint")
    assert joint.meta["mode"] == "joint" and joint.meta["n_union_subjects"] == 24
    assert joint.meta["stratified_by"] is None and joint.meta["disjoint_test_subjects"] is True
    union_mult = bs.draw_multiplicities(24, 60, 11)
    # o número de indivíduos sorteados em cada fold varia de réplica para réplica; a soma é a união
    per_fold = [union_mult[:, 8 * k:8 * (k + 1)].sum(axis=1) for k in range(3)]
    assert np.all(sum(per_fold) == 24) and len(np.unique(per_fold[0])) > 1
    ref = bs.paired_bootstrap(folds[2]["score_a"], folds[2]["score_b"], folds[2]["label"], folds[2]["subj_a"],
                              folds[2]["subj_b"], n_boot=60, multiplicities=union_mult[:, 16:24])
    np.testing.assert_array_equal(ref.diff["eer"].samples, results[2].diff["eer"].samples)
    with pytest.raises(ValueError, match="subjects"):
        bs.paired_bootstrap_folds({0: {k: v for k, v in folds[0].items() if k != "subjects"}},
                                  n_boot=5, mode="joint")


def test_fold_api_validation():
    folds = _folds(2)
    overlapping = {0: folds[0], 1: dict(folds[1], subjects=folds[0]["subjects"])}
    _, agg = bs.paired_bootstrap_folds(overlapping, n_boot=20, seed=1)
    assert agg.meta["disjoint_test_subjects"] is False
    with pytest.raises(ValueError, match="fora de 0..4"):
        bs.paired_bootstrap_folds({11: folds[0]}, n_boot=5, n_folds=5)   # uma SEMENTE no lugar do fold
    with pytest.raises(ValueError, match="fold inválido"):
        bs.aggregate_folds([object()], folds=[True])
    results, _ = bs.paired_bootstrap_folds(folds, n_boot=20, seed=1)
    with pytest.raises(ValueError, match="resultados para"):
        bs.aggregate_folds([results[0]], folds=[0, 1])
    with pytest.raises(ValueError, match="folds repetidos"):
        bs.aggregate_folds([results[0], results[1]], folds=[1, 1])
    with pytest.raises(ValueError, match="informe 'folds'"):
        bs.aggregate_folds([results[0], results[1]])
    seq = bs.aggregate_folds([results[1], results[0]], folds=[1, 0])   # reordenado por fold
    assert seq.folds == [0, 1] and seq.per_repetition["diff"]["eer"][0] == results[0].diff["eer"].estimate
    with pytest.raises(ValueError, match="mesma semente"):
        same = [bs.paired_bootstrap(d["score_a"], d["score_b"], d["label"], d["subj_a"], d["subj_b"],
                                    n_boot=20, seed=5, n_subjects=10) for d in folds.values()]
        bs.aggregate_folds(dict(enumerate(same)))
    legacy = bs.aggregate_repetitions(list(results.values()))
    with pytest.raises(ValueError, match="não identifica os folds"):
        legacy.per_fold
    assert bs.fold_bootstrap_seeds(99, 3) == bs.repetition_seeds(99, 3) == bs.repetition_seeds(99, 6)[:3]


def test_noninferiority_decision():
    ok = bs.noninferiority_decision(0.004, 0.01, ci_low=-0.002, estimate=0.001)
    assert ok["non_inferior"] and not ok["superior"] and not ok["inferior"]
    assert ok["one_sided_alpha"] == pytest.approx(0.025)
    better = bs.noninferiority_decision(-0.001, 0.01, ci_low=-0.02)
    assert better["non_inferior"] and better["superior"]
    unclear = bs.noninferiority_decision(0.02, 0.01, ci_low=0.001)
    assert not unclear["non_inferior"] and not unclear["inferior"]
    worse = bs.noninferiority_decision(0.05, 0.01, ci_low=0.02)
    assert not worse["non_inferior"] and worse["inferior"]
    # limite superior exatamente igual a delta NÃO rejeita H0 (desigualdade estrita)
    assert not bs.noninferiority_decision(0.01, 0.01)["non_inferior"]
    assert not bs.noninferiority_decision(float("nan"), 0.01)["non_inferior"]
    with pytest.raises(ValueError):
        bs.noninferiority_decision(0.0, 0.0)
    est = bs.Estimate.from_samples("eer", 0.002, np.linspace(-0.004, 0.008, 1001), 0.95)
    out = bs.noninferiority_from_estimate(est, delta_pp=1.0)
    assert out["delta"] == pytest.approx(0.01) and out["non_inferior"] and out["metric"] == "eer"
    assert not bs.noninferiority_from_estimate(est, delta_pp=0.5)["non_inferior"]
    assert all(isinstance(v["conclusion"], str) for v in (ok, better, unclear, worse))


def test_percentile_ci():
    samples = np.arange(1001, dtype=float)
    assert bs.percentile_ci(samples, 0.95) == pytest.approx((25.0, 975.0))
    low, high = bs.percentile_ci(np.append(samples, np.nan), 0.90)
    assert (low, high) == pytest.approx((50.0, 950.0))
    assert all(math.isnan(v) for v in bs.percentile_ci([np.nan]))
    with pytest.raises(ValueError):
        bs.percentile_ci(samples, 1.0)


# --------------------------------------------------------------------------- #
# Integração com os conjuntos de pares do projeto e com a CLI de benchmark
# --------------------------------------------------------------------------- #
def test_works_on_project_pair_sets(smoke_cfg):
    from irisauth.data import load_pairs, pairset_names

    from irisauth.data import layout

    rng = np.random.default_rng(0)
    fold = layout.folds(smoke_cfg)[0]
    for name in pairset_names(smoke_cfg, fold):
        pairs = load_pairs(smoke_cfg, name)
        quality = rng.normal(0, 0.3, len(pairs.image_ids))
        base = quality[pairs.idx_a] + quality[pairs.idx_b]
        score_a = (np.where(pairs.label == 1, 2.0, 0.0) + base + rng.normal(0, 1, pairs.n_pairs)).astype(np.float32)
        score_b = score_a + rng.normal(0, 0.5, pairs.n_pairs).astype(np.float32)
        score_b[(pairs.idx_a == 0) | (pairs.idx_b == 0)] = np.nan  # imagem 0 sem template em B
        res = bs.paired_bootstrap(score_a, score_b, pairs.label, pairs.subj_a, pairs.subj_b,
                                  metrics=("eer", "fnmr@fmr=0.01"), n_boot=30,
                                  seed=int(smoke_cfg.e1.bootstrap_seed), n_subjects=len(pairs.subjects))
        assert res.meta["n_subjects"] == len(pairs.subjects)
        assert res.meta["n_genuine"] == pairs.n_genuine and res.meta["n_impostor"] == pairs.n_impostor
        genuine, impostor = bio.split_scores(score_a, pairs.label)
        assert res.a["eer"].estimate == bio.eer(genuine, impostor, smoke_cfg.e1.nan_policy)
        assert res.meta["n_nan_genuine_b"] + res.meta["n_nan_impostor_b"] > 0
        assert res.diff["eer"].ci_low <= res.diff["eer"].ci_high


def test_benchmark_cli_on_tiny_simulation(smoke_cfg_path, tmp_path, capsys):
    from irisauth.metrics import benchmark

    out = tmp_path / "bench.json"
    code = benchmark.main(["--config", str(smoke_cfg_path), "--subjects", "8", "--images", "4",
                           "--n-boot", "25", "--output", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "DADOS SIMULADOS" in text and "A - B em eer" in text
    import json

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["simulated"] is True and report["n_boot"] == 25
    assert report["n_genuine"] == 8 * 2 * 6 and report["max_abs_diff_vs_reference"] < 1e-12


def test_benchmark_default_subjects_come_from_the_fold_split(smoke_cfg):
    from irisauth.data import layout
    from irisauth.metrics import benchmark

    fold = layout.folds(smoke_cfg)[0]
    n, origin = benchmark.default_test_subjects(smoke_cfg)
    assert n == len(layout.load_split(smoke_cfg, fold)["test_subjects"]) and layout.rep_tag(fold) in origin
    assert "split" not in smoke_cfg.protocol   # F17: a chave antiga não existe mais
