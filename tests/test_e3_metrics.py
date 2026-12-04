"""E3: lógica de decisão, métricas e relatório testados com ESCORES FABRICADOS (sem TensorFlow).

Convenção verificada aqui: escore maior = mais provável genuína; genuína se
``escore >= limiar``; APCER = ataques aceitos; BPCER = genuínas rejeitadas.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from irisauth.experiments import e3_metrics as m
from irisauth.experiments import e3_report
from irisauth.metrics import pad


def _fabricated_scores(seed: int = 0, shift: float = 3.0, n_test_subjects: int = 12, with_stats: bool = True):
    """Escores no formato de ``scores.npz``: validação, teste e genuínas de outro sensor."""
    rng = np.random.default_rng(seed)
    score, label, part, cluster = [], [], [], []

    def add(name, n_clusters, per_cluster, lab, mean, prefix):
        for c in range(n_clusters):
            score.extend(rng.normal(mean, 1.0, per_cluster))
            label.extend([lab] * per_cluster)
            part.extend([name] * per_cluster)
            cluster.extend([f"{prefix}:{name}:{c}"] * per_cluster)

    add("val", 6, 10, 1, shift, "thousand")
    add("val", 5, 8, 0, 0.0, "syn")
    add("test", n_test_subjects, 10, 1, shift, "thousand")
    add("test", 9, 8, 0, 0.0, "syn")
    add("gen:interval", 7, 6, 1, shift - 2.0, "interval")
    out = {
        "score": np.array(score, dtype=np.float32),
        "label": np.array(label, dtype=np.int8),
        "part": np.array(part),
        "cluster": np.array(cluster),
    }
    if with_stats:
        # Estatística "trivial" que separa as classes ao contrário (valor alto = ataque).
        out["stat_fake"] = -out["score"].astype(np.float64) + rng.normal(0, 0.1, out["score"].size)
    return out


# --------------------------------------------------------------------------- #
# Posicionamento do limiar
# --------------------------------------------------------------------------- #
def test_place_threshold_midpoint_and_conservative():
    observed = [0.0, 1.0, 4.0, 6.0]
    mid = m.place_threshold(observed, 4.0, "midpoint")
    assert mid["threshold"] == pytest.approx(2.5)
    assert mid["lower"] == 1.0 and mid["conservative"] == 4.0 and not mid["degenerate"]
    cons = m.place_threshold(observed, 4.0, "conservative")
    assert cons["threshold"] == 4.0 and not cons["degenerate"]


def test_place_threshold_edge_cases():
    observed = [0.0, 1.0, 4.0]
    lowest = m.place_threshold(observed, 0.0, "midpoint")  # nada abaixo: o limiar aceita tudo
    assert lowest["threshold"] == 0.0 and lowest["lower"] == -math.inf
    top = m.place_threshold(observed, math.inf, "midpoint")  # só rejeitando tudo
    assert top["degenerate"] and top["threshold"] > 4.0 and math.isfinite(top["threshold"])
    assert top["threshold"] == np.nextafter(4.0, np.inf)
    assert m.place_threshold(observed, math.inf, "conservative")["threshold"] == math.inf
    assert math.isnan(m.place_threshold(observed, float("nan"))["threshold"])
    with pytest.raises(ValueError):
        m.place_threshold(observed, 1.0, "meio")


def test_place_threshold_adjacent_floats_fall_back_to_conservative():
    low = 1.0
    high = float(np.nextafter(low, np.inf))
    placed = m.place_threshold([low, high], high, "midpoint")
    assert low < placed["threshold"] <= high


# --------------------------------------------------------------------------- #
# Limiares da validação
# --------------------------------------------------------------------------- #
def test_validation_thresholds_separable_classes_use_the_middle_of_the_gap():
    bona = np.array([5.0, 6.0, 7.0, 9.0])
    attack = np.array([-3.0, -1.0, 1.0])
    thresholds = m.validation_thresholds(bona, attack, (0.1, 0.01))
    eer = thresholds["eer"]
    assert eer["val_d_eer"] == 0.0
    assert eer["threshold"] == pytest.approx(3.0)  # meio entre 1 (maior ataque) e 5 (menor genuína)
    assert eer["val_apcer"] == 0.0 and eer["val_bpcer"] == 0.0
    assert eer["probability"] == pytest.approx(1 / (1 + math.exp(-3.0)))
    assert set(thresholds) == {"eer", "apcer_0.1", "apcer_0.01"}
    assert thresholds["apcer_0.01"]["threshold"] == pytest.approx(3.0)
    conservative = m.validation_thresholds(bona, attack, (0.1,), placement="conservative")
    assert conservative["eer"]["threshold"] == 5.0


@pytest.mark.parametrize("seed", range(8))
def test_validation_thresholds_midpoint_gives_the_same_validation_decisions(seed):
    rng = np.random.default_rng(seed)
    bona = rng.normal(1.0, 1.0, 60).astype(np.float32)
    attack = rng.normal(0.0, 1.0, 40).astype(np.float32)
    targets = (0.2, 0.05, 0.01)
    mid = m.validation_thresholds(bona, attack, targets, placement="midpoint")
    cons = m.validation_thresholds(bona, attack, targets, placement="conservative")
    for name in mid:
        for scores in (bona, attack):
            assert np.array_equal(scores >= mid[name]["threshold"], scores >= cons[name]["threshold"])
        assert mid[name]["val_apcer"] == cons[name]["val_apcer"]
        assert mid[name]["val_bpcer"] == cons[name]["val_bpcer"]
        assert mid[name]["threshold"] <= cons[name]["threshold"]


@pytest.mark.parametrize("seed", range(5))
def test_apcer_target_thresholds_respect_the_target_and_are_minimal(seed):
    rng = np.random.default_rng(100 + seed)
    bona = rng.normal(1.5, 1.0, 80)
    attack = rng.normal(0.0, 1.0, 50)
    for target in (0.2, 0.1, 0.02):
        entry = m.validation_thresholds(bona, attack, (target,))[m.apcer_rule_name(target)]
        assert entry["apcer_target"] == target
        assert entry["val_apcer"] <= target + 1e-12
        assert entry["val_apcer"] == pad.apcer(attack, entry["threshold"])
        assert entry["val_bpcer"] == pad.bpcer(bona, entry["threshold"])
        # Aceitar também o escore logo abaixo (um ataque) já estouraria o alvo.
        assert pad.apcer(attack, entry["lower"]) > target


def test_validation_thresholds_never_look_at_anything_but_validation():
    with pytest.raises(ValueError):
        m.validation_thresholds([], [0.0])
    with pytest.raises(ValueError):
        m.validation_thresholds([1.0], [])


def test_rule_names():
    assert m.apcer_rule_name(0.05) == "apcer_0.05"
    assert m.bpcer_at_apcer_name(0.1) == "bpcer@apcer=0.1"
    assert m.sigmoid(0.0) == 0.5
    assert m.sigmoid(1000.0) == 1.0 and m.sigmoid(-1000.0) == 0.0


# --------------------------------------------------------------------------- #
# Taxas em limiar fixo
# --------------------------------------------------------------------------- #
def test_cluster_error_counts_by_hand():
    scores = np.array([0.1, 0.9, 0.4, 0.6, np.nan, 0.7])
    clusters = np.array(["a", "a", "b", "b", "c", "c"])
    names, n, err = m.cluster_error_counts(scores, clusters, 0.5, "bpcer")
    assert names.tolist() == ["a", "b", "c"]
    assert n.tolist() == [2, 2, 2] and err.tolist() == [1, 1, 1]  # NaN genuína = rejeitada
    _, n, err = m.cluster_error_counts(scores, clusters, 0.5, "apcer")
    assert n.tolist() == [2, 2, 2] and err.tolist() == [1, 1, 1]  # NaN de ataque = rejeitado (acerto)
    _, n, err = m.cluster_error_counts(scores, clusters, 0.5, "bpcer", nan_policy="omit")
    assert n.tolist() == [2, 2, 1] and err.tolist() == [1, 1, 0]
    # Empate no limiar: escore == limiar é ACEITO (não é erro de BPCER, é erro de APCER).
    _, _, err_b = m.cluster_error_counts([0.5], ["a"], 0.5, "bpcer")
    _, _, err_a = m.cluster_error_counts([0.5], ["a"], 0.5, "apcer")
    assert err_b.tolist() == [0] and err_a.tolist() == [1]
    with pytest.raises(ValueError):
        m.cluster_error_counts(scores, clusters, 0.5, "fmr")
    with pytest.raises(ValueError):
        m.cluster_error_counts(scores, clusters[:-1], 0.5, "apcer")


@pytest.mark.parametrize("nan_policy", ["reject", "omit"])
def test_fixed_threshold_rate_matches_pad_metrics(nan_policy):
    rng = np.random.default_rng(3)
    scores = rng.normal(0.0, 1.0, 200)
    scores[::17] = np.nan
    clusters = np.repeat(np.arange(20), 10)
    for kind, reference in (("apcer", pad.apcer), ("bpcer", pad.bpcer)):
        est = m.fixed_threshold_rate(scores, clusters, 0.3, kind, n_boot=300, seed=1, nan_policy=nan_policy)
        assert est["estimate"] == pytest.approx(reference(scores, 0.3, nan_policy), abs=1e-12)
        assert est["ci_low"] <= est["estimate"] <= est["ci_high"]
        assert est["n_clusters"] == 20 and est["n_boot"] == 300 and est["metric"] == kind
        assert est["zero_error_upper_bound"] is None
    again = m.fixed_threshold_rate(scores, clusters, 0.3, "bpcer", n_boot=300, seed=1, nan_policy=nan_policy)
    first = m.fixed_threshold_rate(scores, clusters, 0.3, "bpcer", n_boot=300, seed=1, nan_policy=nan_policy)
    assert again == first  # determinístico dada a semente
    other = m.fixed_threshold_rate(scores, clusters, 0.3, "bpcer", n_boot=300, seed=2, nan_policy=nan_policy)
    assert (other["ci_low"], other["ci_high"]) != (first["ci_low"], first["ci_high"])


def test_fixed_threshold_rate_resamples_clusters_not_images():
    # 10 indivíduos x 10 imagens; TODOS os erros no mesmo indivíduo.
    scores = np.ones(100)
    scores[:10] = -1.0
    clusters = np.repeat(np.arange(10), 10)
    est = m.fixed_threshold_rate(scores, clusters, 0.0, "bpcer", n_boot=2000, seed=7)
    assert est["estimate"] == pytest.approx(0.10) and est["n_errors"] == 10
    # Em ~35% das réplicas o indivíduo com erros não é sorteado: o limite inferior é 0.
    assert est["ci_low"] == 0.0
    assert est["ci_high"] >= 0.3
    # Um bootstrap ingênuo por imagem daria um intervalo bem mais estreito (≈ [0,05; 0,16]).
    by_image = m.fixed_threshold_rate(scores, np.arange(100), 0.0, "bpcer", n_boot=2000, seed=7)
    assert by_image["ci_high"] - by_image["ci_low"] < est["ci_high"] - est["ci_low"]


def test_zero_errors_give_degenerate_ci_and_exact_upper_bound():
    scores = np.full(60, 5.0)
    clusters = np.repeat(np.arange(12), 5)
    est = m.fixed_threshold_rate(scores, clusters, 0.0, "bpcer", n_boot=200, seed=0)
    assert est["estimate"] == 0.0 and est["ci_low"] == 0.0 and est["ci_high"] == 0.0 and est["n_errors"] == 0
    assert est["zero_error_upper_bound"] == pytest.approx(1 - 0.05 ** (1 / 12))
    assert m.zero_error_upper_bound(100) == pytest.approx(0.0295, abs=5e-4)  # "regra de três": ~3/n
    assert math.isnan(m.zero_error_upper_bound(0))
    with pytest.raises(ValueError):
        m.zero_error_upper_bound(10, 1.0)


def test_inverted_detector_is_reported_as_bad_not_silently_flipped():
    """Se os rótulos/escores estivessem invertidos, as taxas teriam de ser péssimas."""
    bona = np.array([-3.0, -2.5, -2.0, -1.0])
    attack = np.array([1.0, 2.0, 3.0])
    assert pad.apcer(attack, 0.0) == 1.0 and pad.bpcer(bona, 0.0) == 1.0
    curve = m.curve_metrics(bona, np.arange(4), attack, np.arange(3), (0.1,), n_boot=20, seed=0)
    assert curve["d_eer"]["estimate"] == 1.0


# --------------------------------------------------------------------------- #
# Grandezas de curva
# --------------------------------------------------------------------------- #
def test_curve_metrics_match_pad_and_are_deterministic():
    rng = np.random.default_rng(11)
    bona = rng.normal(2.0, 1.0, 120)
    attack = rng.normal(0.0, 1.0, 90)
    bona_clusters = np.repeat(np.arange(12), 10)
    attack_clusters = np.repeat(np.arange(9), 10)
    targets = (0.1, 0.05, 0.01)
    out = m.curve_metrics(bona, bona_clusters, attack, attack_clusters, targets, n_boot=150, seed=5)
    assert list(out) == ["d_eer", "bpcer@apcer=0.1", "bpcer@apcer=0.05", "bpcer@apcer=0.01"]
    assert out["d_eer"]["estimate"] == pytest.approx(pad.detection_eer(bona, attack)[0], abs=1e-12)
    for target in targets:
        est = out[m.bpcer_at_apcer_name(target)]
        assert est["estimate"] == pytest.approx(pad.bpcer_at_apcer(bona, attack, target)["bpcer"], abs=1e-12)
        assert est["apcer_target"] == target
        assert est["ci_low"] <= est["ci_high"]
    assert out["d_eer"]["ci_low"] <= out["d_eer"]["estimate"] <= out["d_eer"]["ci_high"]
    assert out["d_eer"]["n_bona_fide_clusters"] == 12 and out["d_eer"]["n_attack_clusters"] == 9
    again = m.curve_metrics(bona, bona_clusters, attack, attack_clusters, targets, n_boot=150, seed=5)
    assert again == out
    # BPCER em APCER fixo não pode diminuir quando o alvo fica mais exigente.
    values = [out[m.bpcer_at_apcer_name(t)]["estimate"] for t in targets]
    assert values == sorted(values)


def test_curve_metrics_perfect_separation():
    out = m.curve_metrics([5.0, 6.0, 7.0], [0, 1, 2], [-1.0, 0.0], [0, 1], (0.05,), n_boot=50, seed=0)
    assert out["d_eer"]["estimate"] == 0.0 and out["d_eer"]["ci_high"] == 0.0
    assert out["bpcer@apcer=0.05"]["estimate"] == 0.0
    with pytest.raises(ValueError):
        m.curve_metrics([1.0], [0], [0.0], [0], (0.1, 0.1), n_boot=5)


def test_statistic_control_picks_orientation_on_validation():
    rng = np.random.default_rng(2)
    val_b, val_a = rng.normal(0, 1, 50), rng.normal(4, 1, 50)   # valor alto = ataque
    test_b, test_a = rng.normal(0, 1, 80), rng.normal(4, 1, 80)
    control = m.statistic_control(val_b, val_a, test_b, test_a)
    assert control["orientation"] == -1 and control["higher_means"] == "attack"
    assert control["test_d_eer"] < 0.1
    useless = m.statistic_control(rng.normal(0, 1, 200), rng.normal(0, 1, 200),
                                  rng.normal(0, 1, 400), rng.normal(0, 1, 400))
    assert 0.35 < useless["test_d_eer"] < 0.65


# --------------------------------------------------------------------------- #
# Análise de um fold
# --------------------------------------------------------------------------- #
ANALYSIS = dict(apcer_targets=(0.1, 0.05), n_boot=120, bootstrap_seed=99)
# Índice do fold -> semente do fold (protocol.fold_seeds); diferem de propósito.
FOLD_SEEDS = {0: 11, 1: 23, 2: 37}


def _analyze(scores, fold, **kwargs):
    return m.analyze_fold(scores, fold, FOLD_SEEDS[fold], **{**ANALYSIS, **kwargs})


def test_analyze_fold_structure_and_consistency():
    scores = _fabricated_scores()
    a = _analyze(scores, 0)
    assert a["fold"] == 0 and a["fold_seed"] == 11 and a["primary_rule"] == "eer"
    assert "seed" not in a
    assert set(a["thresholds"]) == {"eer", "apcer_0.1", "apcer_0.05"}
    assert a["counts"]["val"]["bona_fide"] == {"images": 60, "clusters": 6}
    assert a["counts"]["test"]["attack"] == {"images": 72, "clusters": 9}
    assert a["generalization"]["interval"]["counts"] == {"images": 42, "clusters": 7}
    score, label, part = scores["score"].astype(np.float64), scores["label"], scores["part"]
    for rule, entry in a["thresholds"].items():
        point = a["test"]["operating_points"][rule]
        assert point["threshold"] == entry["threshold"]
        test_a = score[(part == "test") & (label == 0)]
        test_b = score[(part == "test") & (label == 1)]
        assert point["apcer"]["estimate"] == pytest.approx(pad.apcer(test_a, entry["threshold"]))
        assert point["bpcer"]["estimate"] == pytest.approx(pad.bpcer(test_b, entry["threshold"]))
        gen = a["generalization"]["interval"]["operating_points"][rule]["bpcer"]
        assert gen["estimate"] == pytest.approx(pad.bpcer(score[part == "gen:interval"], entry["threshold"]))
        assert gen["n_clusters"] == 7
    # As genuínas "de outro sensor" foram fabricadas com escores mais baixos: BPCER maior que no teste.
    primary = a["thresholds"]["eer"]["threshold"]
    assert (a["generalization"]["interval"]["operating_points"]["eer"]["bpcer"]["estimate"]
            > a["test"]["operating_points"]["eer"]["bpcer"]["estimate"])
    assert math.isfinite(primary)
    assert a["controls"]["fake"]["higher_means"] == "attack"
    assert a["controls"]["fake"]["test_d_eer"] == pytest.approx(a["test"]["curve"]["d_eer"]["estimate"], abs=0.05)
    assert _analyze(scores, 0) == a  # determinístico


def test_thresholds_do_not_depend_on_test_scores():
    scores = _fabricated_scores(seed=4)
    changed = {k: v.copy() for k, v in scores.items()}
    test = changed["part"] == "test"
    changed["score"][test & (changed["label"] == 0)] = 50.0   # todo ataque de teste vira "muito genuíno"
    changed["score"][test & (changed["label"] == 1)] = -50.0  # toda genuína de teste vira "muito ataque"
    a, b = _analyze(scores, 1), _analyze(changed, 1)
    assert a["thresholds"] == b["thresholds"]
    for rule in b["thresholds"]:
        assert b["test"]["operating_points"][rule]["apcer"]["estimate"] == 1.0
        assert b["test"]["operating_points"][rule]["bpcer"]["estimate"] == 1.0
    assert b["test"]["curve"]["d_eer"]["estimate"] == 1.0


def test_analyze_fold_bootstrap_draws_come_from_the_fold_seed_not_the_fold_index():
    scores = _fabricated_scores(seed=5, shift=1.0)
    a, b = _analyze(scores, 0), _analyze(scores, 1)
    pa, pb = a["test"]["operating_points"]["eer"], b["test"]["operating_points"]["eer"]
    assert pa["bpcer"]["estimate"] == pb["bpcer"]["estimate"]
    assert (pa["bpcer"]["ci_low"], pa["bpcer"]["ci_high"]) != (pb["bpcer"]["ci_low"], pb["bpcer"]["ci_high"])
    # Mesmo índice de fold com outra semente muda as réplicas; a mesma semente com outro índice não muda.
    other_seed = m.analyze_fold(scores, 0, 12, **ANALYSIS)["test"]["operating_points"]["eer"]["bpcer"]
    assert (other_seed["ci_low"], other_seed["ci_high"]) != (pa["bpcer"]["ci_low"], pa["bpcer"]["ci_high"])
    same_seed = m.analyze_fold(scores, 4, 11, **ANALYSIS)
    assert same_seed["test"] == a["test"] and same_seed["fold"] == 4


def test_analyze_fold_rejects_bad_inputs():
    scores = _fabricated_scores()
    leaked = {k: v.copy() for k, v in scores.items()}
    first_test = np.flatnonzero(leaked["part"] == "test")[0]
    leaked["cluster"][first_test] = leaked["cluster"][np.flatnonzero(leaked["part"] == "val")[0]]
    with pytest.raises(ValueError, match="validação E no teste"):
        _analyze(leaked, 0)
    no_attack = {k: v[~((scores["part"] == "test") & (scores["label"] == 0))] for k, v in scores.items()}
    with pytest.raises(ValueError, match=r"fold 0\): não há escores de ataques de teste"):
        _analyze(no_attack, 0)
    with pytest.raises(ValueError, match="primary_threshold"):
        _analyze(scores, 0, primary_rule="apcer_0.5")


def test_metric_rows_and_aggregate_folds():
    analyses = [_analyze(_fabricated_scores(seed=s), k) for k, s in FOLD_SEEDS.items()]
    rows = [r for a in analyses for r in m.metric_rows(a)]
    assert set(r["scope"] for r in rows) == {"val", "test", "gen:interval"}
    assert all(set(r) == set(m.ROW_COLUMNS) for r in rows)
    assert "fold" in m.ROW_COLUMNS and "seed" not in m.ROW_COLUMNS
    assert sorted({r["fold"] for r in rows}) == [0, 1, 2]
    # por fold: 3 regras x 2 (validação) + 3 x 2 (teste) + 3 de curva + 3 (outro sensor)
    assert len(rows) == 3 * (6 + 6 + 3 + 3)
    summary = m.aggregate_folds([r for r in rows if r["scope"] != "val"])
    entry = next(s for s in summary if (s["scope"], s["threshold_rule"], s["metric"]) == ("test", "eer", "bpcer"))
    values = [a["test"]["operating_points"]["eer"]["bpcer"]["estimate"] for a in analyses]
    assert entry["n_folds_used"] == 3
    assert entry["mean"] == pytest.approx(np.mean(values))
    assert entry["std"] == pytest.approx(np.std(values, ddof=1))
    assert entry["min"] == min(values) and entry["max"] == max(values)


# --------------------------------------------------------------------------- #
# Relatório
# --------------------------------------------------------------------------- #
def _context(synthetic: bool) -> dict:
    return {
        "profile": "smoke" if synthetic else "full", "synthetic_data": synthetic, "folds": [0, 1],
        "missing_folds": [2], "bona_fide_dataset": "thousand", "attack_dataset": "syn",
        "generalization_datasets": ["interval"], "command": "teste", "generated_at": "2026-11-11T00:00:00",
    }


def test_formatting_helpers():
    assert e3_report.pct(0.12345) == "12,35"
    assert e3_report.pct(None) == "—" and e3_report.pct(float("nan")) == "—"
    assert e3_report.jsonable({"a": np.float32(1.5), "b": float("inf"), "c": np.array([1, 2]), "d": float("nan")}) == {
        "a": 1.5, "b": None, "c": [1, 2], "d": None}
    assert e3_report.fold_label(0) == "Fold 1" and e3_report.fold_label(4) == "Fold 5"


@pytest.mark.parametrize("synthetic", [True, False])
def test_tables_markdown_and_latex(synthetic):
    analyses = [_analyze(_fabricated_scores(seed=s), k) for k, s in ((0, 11), (1, 23))]
    tables = e3_report.build_tables(analyses)
    keys = [t["key"] for t in tables]
    assert keys == ["ponto_principal", "outros_limiares", "curva_teste", "controle_estatisticas", "contagens"]
    for table in tables:
        assert all(len(row) == len(table["headers"]) for row in table["rows"])
    main = tables[0]
    assert main["rows"][-1][0] == "Média ± DP" and len(main["rows"]) == 3
    assert main["headers"][0] == "Fold" and [r[0] for r in main["rows"][:2]] == ["Fold 1", "Fold 2"]
    assert any("Interval" in h for h in main["headers"])
    markdown = e3_report.render_markdown(tables, _context(synthetic))
    latex = e3_report.render_latex(tables, _context(synthetic))
    assert ("PERFIL DE FUMAÇA" in markdown) == synthetic
    assert ("FUMAÇA" in latex) == synthetic
    assert "APCER" in markdown and "BPCER" in markdown and "Limitações a declarar" in markdown
    assert "um único método de síntese" in markdown.lower() and "artefatos" in markdown
    assert "Folds analisados: Fold 1, Fold 2" in markdown and "sem resultado: Fold 3" in markdown
    assert "semente" not in markdown.lower().replace("semente do fold", "")
    assert latex.count(r"\begin{table}") == len(tables) == latex.count(r"\end{table}")
    assert r"\toprule" in latex and "±" not in latex and "%" not in latex.replace(r"\%", "").replace("% ", "")


def test_zero_error_cells_show_the_upper_bound():
    scores = _fabricated_scores(seed=1, shift=40.0)  # classes totalmente separadas
    analysis = _analyze(scores, 0)
    point = analysis["test"]["operating_points"]["eer"]
    assert point["apcer"]["estimate"] == 0.0 and point["bpcer"]["estimate"] == 0.0
    assert point["apcer"]["zero_error_upper_bound"] == pytest.approx(1 - 0.05 ** (1 / 9))
    table = e3_report.build_tables([analysis])[0]
    row = table["rows"][0]
    apcer = table["headers"].index("APCER teste [IC 95%]")
    bpcer = table["headers"].index("BPCER teste [IC 95%]")
    assert "†≤" in row[apcer] and "†≤" in row[bpcer]
    assert row[table["headers"].index("Ataques aceitos (teste)")] == "0 de 72"


def test_write_report_files_and_strict_json(tmp_path):
    scores_by_fold = {k: _fabricated_scores(seed=s) for k, s in ((0, 11), (1, 23))}
    analyses = [_analyze(scores_by_fold[k], k) for k in (0, 1)]
    summary = e3_report.write_report(tmp_path / "e3", analyses, scores_by_fold, _context(True))
    out = tmp_path / "e3"
    for name in ("e3_metricas_por_fold.csv", "e3_resumo.csv", "e3_tabelas.md", "e3_tabelas.tex",
                 "e3_summary.json", "fig/e3_det.pdf", "fig/e3_det.png", "fig/e3_escores_fold0.png",
                 "fig/e3_escores_interval_fold1.pdf"):
        assert (out / name).is_file() and (out / name).stat().st_size > 0, name
    assert not list(out.rglob("*seed*"))  # nenhum nome de arquivo designa a repetição por semente
    loaded = json.loads((out / "e3_summary.json").read_text(encoding="utf-8"),
                        parse_constant=lambda c: pytest.fail(f"JSON não estrito: {c}"))
    assert loaded["warning"].startswith("PERFIL DE FUMAÇA") and loaded["synthetic_data"] is True
    assert [a["fold"] for a in loaded["per_fold"]] == [0, 1]
    assert [a["fold_seed"] for a in loaded["per_fold"]] == [11, 23]
    assert "across_folds" in loaded and "per_seed" not in loaded and "across_seeds" not in loaded
    assert len(loaded["limitations"]) >= 2 and summary["folds"] == [0, 1]
    header = (out / "e3_metricas_por_fold.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == ["profile"] + m.ROW_COLUMNS
    summary_header = (out / "e3_resumo.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "n_folds_used" in summary_header.split(",")


# --------------------------------------------------------------------------- #
# Sensibilidade ao limiar e leitura qualitativa (descritivas, do relatório)
# --------------------------------------------------------------------------- #
def _hand_scores():
    """Validação separada (ataques -1 e 0; genuínas 2, 3 e 4): limiar no ponto médio 1 da margem (0; 2]."""
    score, label, part, cluster = [], [], [], []

    def add(name, values, lab, prefix):
        for k, v in enumerate(values):
            score.append(v)
            label.append(lab)
            part.append(name)
            cluster.append(f"{prefix}:{name}:{k}")

    add("val", [2.0, 3.0, 4.0], 1, "thousand")
    add("val", [-1.0, 0.0], 0, "syn")
    add("test", [1.5, 5.0], 1, "thousand")
    add("test", [0.5, 1.5, -2.0], 0, "syn")
    add("gen:interval", [0.5, 1.5, 2.5, -0.5], 1, "interval")
    return {"score": np.array(score), "label": np.array(label, dtype=np.int8), "part": np.array(part),
            "cluster": np.array(cluster)}


def test_auc_counts_ties_as_half():
    assert e3_report._auc([1.5, 5.0], [0.5, 1.5, 2.5, -0.5]) == pytest.approx(6.5 / 8)
    assert e3_report._auc([1.0, 2.0], [0.0]) == 1.0 and e3_report._auc([0.0], [1.0, 2.0]) == 0.0
    assert math.isnan(e3_report._auc([], [1.0])) and e3_report._auc([np.nan, 1.0], [0.0]) == 1.0


def test_threshold_sensitivity_by_hand():
    scores = _hand_scores()
    analysis = _analyze(scores, 0, apcer_targets=(0.5,), n_boot=20)
    thr = analysis["thresholds"]["eer"]
    assert (thr["lower"], thr["conservative"], thr["threshold"]) == (0.0, 2.0, 1.0)
    s = e3_report.threshold_sensitivity(analysis, scores)
    assert s["validation_separated"] is True and s["width"] == 2.0 and s["midpoint"] == 1.0
    assert (s["val_attack_max"], s["val_bona_fide_min"], s["test_attack_max"]) == (0.0, 2.0, 1.5)
    # APCER de teste (ataques 0,5; 1,5; -2): aceitos se escore >= limiar.
    assert s["test"]["apcer"] == pytest.approx({"lower": 2 / 3, "midpoint": 1 / 3, "upper": 0.0})
    assert s["test"]["bpcer"] == pytest.approx({"lower": 0.0, "midpoint": 0.0, "upper": 0.5})
    gen = s["generalization"]["interval"]
    assert gen["bpcer"] == pytest.approx({"lower": 0.25, "midpoint": 0.5, "upper": 0.75})
    assert gen["in_interval"] == pytest.approx(0.5)           # 0,5 e 1,5 caem em [0; 2)
    assert gen["auc_bona_fide_test_vs_this"] == pytest.approx(6.5 / 8)
    assert gen["auc_this_vs_attack_test"] == pytest.approx(8 / 12)
    # O ponto médio coincide com a análise (nada é recalculado de outro jeito).
    assert gen["bpcer"]["midpoint"] == analysis["generalization"]["interval"]["operating_points"]["eer"]["bpcer"]["estimate"]
    assert s["test"]["apcer"]["midpoint"] == analysis["test"]["operating_points"]["eer"]["apcer"]["estimate"]


def _with_accepted_attacks(analysis, n_errors):
    import copy

    out = copy.deepcopy(analysis)
    out["test"]["operating_points"]["eer"]["apcer"]["n_errors"] = n_errors
    return out


def test_tables_show_apcer_per_fold_the_driving_fold_and_the_sensitivity_table():
    scores = {k: _fabricated_scores(seed=s) for k, s in ((0, 11), (1, 23), (2, 37))}
    analyses = [_analyze(scores[k], k) for k in (0, 1, 2)]
    analyses = [_with_accepted_attacks(a, e) for a, e in zip(analyses, (1, 32, 4))]
    sensitivity = {a["fold"]: e3_report.threshold_sensitivity(a, scores[a["fold"]]) for a in analyses}
    tables = e3_report.build_tables(analyses, sensitivity=sensitivity)
    assert [t["key"] for t in tables][:2] == ["ponto_principal", "sensibilidade_limiar"]
    main = tables[0]
    assert "Ataques aceitos (teste)" in main["headers"]
    column = main["headers"].index("Ataques aceitos (teste)")
    assert [r[column].split(" de ")[0] for r in main["rows"][:3]] == ["1", "32", "4"]
    assert main["rows"][-1][0] == "Média ± DP" and "–" in main["rows"][-1][4]   # média com mínimo–máximo
    assert any("puxado pelo Fold 2 (32 dos 37" in n for n in main["notes"])
    sens = tables[1]
    assert [r[0] for r in sens["rows"]] == ["Fold 1", "Fold 2", "Fold 3"]
    assert all(len(r) == len(sens["headers"]) for r in sens["rows"])
    assert any("fora do protocolo" in n for n in sens["notes"])
    # Sem a sensibilidade, as tabelas ficam como antes.
    assert "sensibilidade_limiar" not in [t["key"] for t in e3_report.build_tables(analyses)]


def test_driving_fold_note_only_when_one_fold_has_most_errors():
    scores = {k: _fabricated_scores(seed=s) for k, s in ((0, 11), (1, 23))}
    analyses = [_with_accepted_attacks(_analyze(scores[k], k), e) for k, e in ((0, 3), (1, 3))]
    notes = e3_report.build_tables(analyses)[0]["notes"]
    assert not any("puxado pelo" in n for n in notes)


def test_qualitative_reading_is_descriptive_and_never_claims_liveness():
    scores = {k: _fabricated_scores(seed=s) for k, s in ((0, 11), (1, 23), (2, 37))}
    analyses = [_with_accepted_attacks(_analyze(scores[k], k), e) for k, e in ((0, 1), (1, 32), (2, 4))]
    sensitivity = {a["fold"]: e3_report.threshold_sensitivity(a, scores[a["fold"]]) for a in analyses}
    reading = e3_report.qualitative_reading(analyses, sensitivity)
    text = "\n".join(reading)
    assert "Fold 2: 32 de" in text and "A média é puxada pelo Fold 2" in text
    assert "Genuínas de outro sensor (Interval)" in text and "AUC (Thousand de teste > Interval)" in text
    assert "Controles de artefato" in text and "natureza sintética" in text
    assert "Não é uma avaliação de detecção de vivacidade nem de ataques de apresentação" in text
    assert "liveness" not in text.lower()
    for sentence in text.replace("\n", " ").split(". "):
        if "vivacidade" in sentence:
            assert "Não é" in sentence or "não é" in sentence, sentence
    # Interval deslocado 2 abaixo do Thousand nos escores fabricados: AUC alta, assinatura de semelhança.
    aucs = [s["generalization"]["interval"]["auc_bona_fide_test_vs_this"] for s in sensitivity.values()]
    if sum(v >= e3_report.SIMILARITY_AUC for v in aucs) > len(aucs) / 2:
        assert "semelhança com o Thousand" in text and "aprendeu em grande parte" in text
    else:
        assert "não aparece na maioria dos folds" in text


def test_qualitative_reading_without_similarity_signature():
    scores = _hand_scores()
    analysis = _analyze(scores, 0, apcer_targets=(0.5,), n_boot=20)
    sens = e3_report.threshold_sensitivity(analysis, scores)
    sens["generalization"]["interval"]["auc_bona_fide_test_vs_this"] = 0.6
    text = "\n".join(e3_report.qualitative_reading([analysis], {0: sens}))
    assert "não aparece na maioria dos folds" in text and "aprendeu em grande parte" not in text


def test_write_report_has_sensitivity_and_reading(tmp_path):
    scores_by_fold = {k: _fabricated_scores(seed=s) for k, s in ((0, 11), (1, 23))}
    analyses = [_analyze(scores_by_fold[k], k) for k in (0, 1)]
    summary = e3_report.write_report(tmp_path / "e3", analyses, scores_by_fold, _context(False), figures=False)
    markdown = (tmp_path / "e3" / "e3_tabelas.md").read_text(encoding="utf-8")
    assert "Sensibilidade ao limiar" in markdown and "## Leitura dos resultados (qualitativa)" in markdown
    assert markdown.index("## Leitura dos resultados") < markdown.index("## Limitações a declarar")
    latex = (tmp_path / "e3" / "e3_tabelas.tex").read_text(encoding="utf-8")
    assert r"\label{tab:e3-sensibilidade-limiar}" in latex
    loaded = json.loads((tmp_path / "e3" / "e3_summary.json").read_text(encoding="utf-8"))
    assert set(loaded["threshold_sensitivity"]) == {"0", "1"} and loaded["reading"] == summary["reading"]
    assert "não é avaliação de ataques de apresentação" in loaded["metrics_standard"]
    assert any("CASIA-IrisV1" in text for text in loaded["limitations"])
