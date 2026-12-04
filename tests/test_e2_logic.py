"""Testes rápidos da lógica do E2 com embeddings e linhas FABRICADOS (sem cadeia, sem TensorFlow)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from test_e2_support import FakeEmbedder


def make_pairs(n_subjects: int = 6, n_images: int = 4, noise: float = 0.5, dim: int = 64, common: float = 0.0):
    """Embeddings fabricados (2 olhos por indivíduo) e o conjunto de pares correspondente.

    ``common`` soma uma componente comum a todas as identidades (como em embeddings de uma
    CNN real, em que o cosseno entre impostores é positivo); é o que faz aparecer o artefato
    do token secreto de Kong et al. (2006).
    """
    from irisauth.data.layout import PairSet
    from irisauth.data.pairs import build_pairset

    embedder = FakeEmbedder(dim=dim, noise=noise)
    image_ids, subjects, classes, vectors = [], [], [], []
    for s in range(n_subjects):
        for eye in "LR":
            for k in range(n_images):
                image_ids.append(f"thousand/{s:03d}/{eye}/img{k}")
                subjects.append(f"{s:03d}")
                classes.append(f"thousand:{s:03d}:{eye}")
                vectors.append(embedder.embed((f"{s:03d}/{eye}", k)))
    arrays, meta = build_pairset(image_ids, subjects, classes, name="fabricado")
    pairs = PairSet(name="fabricado", meta=meta, **{k: arrays[k] for k in (
        "image_ids", "idx_a", "idx_b", "label", "subjects", "subj_a", "subj_b")})
    matrix = np.stack(vectors).astype(np.float64)
    if common:
        shared = np.random.default_rng(1).standard_normal(dim)
        matrix = matrix + common * shared / np.linalg.norm(shared)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.asarray(image_ids), matrix.astype(np.float32), pairs


# ---------------------------------------------------------------------------- (i) desempenho
def test_compute_scores_and_scenario_properties():
    from irisauth.experiments import e2_performance as perf
    from irisauth.models.scoring import cosine_pair_scores

    ids, embeddings, pairs = make_pairs()
    scores = perf.compute_scores(embeddings, ids, pairs, n_bits=64, token_seed=3, include_unlinkability=True)
    assert set(scores) == {perf.UNPROTECTED, perf.SECRET, perf.STOLEN, "unlinkability"}
    for values in scores.values():
        assert values.shape == (len(pairs),) and values.dtype == np.float32 and np.isfinite(values).all()
    np.testing.assert_array_equal(scores[perf.UNPROTECTED], cosine_pair_scores(embeddings, ids, pairs))
    genuine = pairs.label == 1
    # mesma classe => mesmo token nos dois cenários: os escores genuínos coincidem
    np.testing.assert_array_equal(scores[perf.SECRET][genuine], scores[perf.STOLEN][genuine])
    # token secreto: impostores ficam em torno de 0,5; token roubado: acompanham o cosseno
    assert abs(float(scores[perf.SECRET][~genuine].mean()) - 0.5) < 0.03
    assert np.corrcoef(scores[perf.STOLEN][~genuine], scores[perf.UNPROTECTED][~genuine])[0, 1] > 0.6
    assert np.corrcoef(scores[perf.SECRET][~genuine], scores[perf.UNPROTECTED][~genuine])[0, 1] < 0.3


def test_evaluate_systems_shows_the_secret_token_artifact():
    from irisauth.experiments import e2_performance as perf

    ids, embeddings, pairs = make_pairs(n_subjects=8, noise=1.0, common=1.0)  # classes sobrepostas: EER não nula
    scores = perf.compute_scores(embeddings, ids, pairs, n_bits=64, token_seed=3)
    metrics = perf.evaluate_systems(scores, pairs.label, fmr_targets=(0.01, 0.001))
    assert set(metrics) == set(perf.SYSTEMS)
    for summary in metrics.values():
        assert 0.0 <= summary["eer"] <= 1.0 and summary["n_genuine"] == pairs.n_genuine
        assert [p["fmr_target"] for p in summary["fnmr_at_fmr"]] == [0.01, 0.001]
    # Kong et al. (2006): com o token secreto o erro fica artificialmente baixo.
    assert metrics[perf.SECRET]["eer"] < metrics[perf.STOLEN]["eer"]
    assert metrics[perf.UNPROTECTED]["eer"] > 0.0
    assert metrics[perf.STOLEN]["eer"] > metrics[perf.UNPROTECTED]["eer"]  # binarizar custa desempenho


def test_hypothesis_test_decisions():
    from irisauth.experiments import e2_performance as perf

    ids, embeddings, pairs = make_pairs(n_subjects=8, noise=1.0, common=1.0)
    scores = perf.compute_scores(embeddings, ids, pairs, n_bits=64, token_seed=3)
    common = dict(delta_pp=1.0, fmr_targets=(0.01,), n_boot=60, seed=5)

    same, decision = perf.hypothesis_test(scores[perf.UNPROTECTED], scores[perf.UNPROTECTED], pairs, **common)
    assert same.diff["eer"].estimate == 0.0 and same.diff["eer"].ci_low == 0.0 == same.diff["eer"].ci_high
    assert decision["non_inferior"] is True and decision["superior"] is False and decision["delta_pp"] == 1.0
    assert "não inferior" in perf.decision_text(decision, perf.STOLEN)

    rng = np.random.default_rng(0)
    noise = rng.random(len(pairs)).astype(np.float32)  # sistema "protegido" sem informação: EER ~50%
    worse, decision = perf.hypothesis_test(noise, scores[perf.UNPROTECTED], pairs, **common)
    assert worse.diff["eer"].estimate > 0.2 and decision["non_inferior"] is False and decision["inferior"] is True
    assert "degrada" in perf.decision_text(decision, perf.STOLEN)
    assert set(worse.diff) == {"eer", "fnmr@fmr=0.01"} and worse.diff["eer"].n_boot == 60

    better, decision = perf.hypothesis_test(scores[perf.SECRET], scores[perf.UNPROTECTED], pairs, **common)
    assert better.diff["eer"].estimate < 0 and decision["non_inferior"] is True
    # mesma semente => mesmas réplicas (reprodutível)
    again, _ = perf.hypothesis_test(scores[perf.SECRET], scores[perf.UNPROTECTED], pairs, **common)
    np.testing.assert_array_equal(better.diff["eer"].samples, again.diff["eer"].samples)
    assert "Inconclusivo" in perf.decision_text({"ci_high": float("nan")}, perf.STOLEN)


def test_sweep_bits_rows_and_trend():
    from irisauth.experiments import e2_performance as perf

    ids, embeddings, pairs = make_pairs(n_subjects=8, noise=1.0, common=1.0)
    rows = perf.sweep_bits(embeddings, ids, pairs, [8, 64, 64, 512], token_seed=3, fmr_targets=(0.01,))
    assert [(r["n_bits"], r["system"]) for r in rows] == [
        (8, perf.SECRET), (8, perf.STOLEN), (64, perf.SECRET), (64, perf.STOLEN)]  # 512 > dimensão: ignorado
    by = {(r["n_bits"], r["system"]): r for r in rows}
    assert by[(8, perf.STOLEN)]["template_bytes"] == 1 and by[(64, perf.STOLEN)]["template_bytes"] == 8
    assert by[(8, perf.STOLEN)]["eer"] > by[(64, perf.STOLEN)]["eer"]  # menos bits, mais erro
    for row in rows:
        assert row["eer_diff_vs_unprotected"] == pytest.approx(row["eer"] - row["eer_unprotected"])
        assert "fnmr_at_fmr_0.01" in row
    # escores já calculados são reaproveitados sem alterar o resultado
    known = perf.compute_scores(embeddings, ids, pairs, n_bits=64, token_seed=3)
    reused = perf.sweep_bits(embeddings, ids, pairs, [64], 3, (0.01,), known={64: known})
    assert reused[1]["eer"] == by[(64, perf.STOLEN)]["eer"]


def test_bootstrap_results_survive_the_round_trip_to_disk(tmp_path):
    from irisauth.experiments import e2_performance as perf

    ids, embeddings, pairs = make_pairs()
    scores = perf.compute_scores(embeddings, ids, pairs, n_bits=32, token_seed=3)
    result, _ = perf.hypothesis_test(scores[perf.STOLEN], scores[perf.UNPROTECTED], pairs, delta_pp=1.0,
                                     fmr_targets=(0.01,), n_boot=30, seed=9)
    perf._save_bootstrap(tmp_path / "bootstrap.npz", {perf.STOLEN: result})
    loaded = perf._load_bootstrap(tmp_path / "bootstrap.npz")[perf.STOLEN]
    for group in ("a", "b", "diff"):
        for name, estimate in getattr(result, group).items():
            other = getattr(loaded, group)[name]
            np.testing.assert_array_equal(estimate.samples, other.samples)
            assert estimate.estimate == other.estimate and estimate.ci_high == other.ci_high
    assert loaded.meta["seed"] == 9 and loaded.meta["n_subjects"] == len(pairs.subjects)


# ---------------------------------------------------------------------------- (ii) desvinculação
def test_unlinkability_conditions_order():
    from irisauth.experiments import e2_performance as perf
    from irisauth.experiments import e2_unlinkability as unlink

    ids, embeddings, pairs = make_pairs(n_subjects=10, n_images=5, noise=0.5)
    scores = perf.compute_scores(embeddings, ids, pairs, n_bits=64, token_seed=3, include_unlinkability=True)
    analysis = unlink.analyse(
        {"different_tokens": scores["unlinkability"], "same_token": scores[perf.STOLEN],
         "unprotected": scores[perf.UNPROTECTED]}, pairs.label, n_bits=64)
    assert list(analysis) == list(unlink.CONDITIONS)
    different = analysis["different_tokens"]
    assert different["result"].n_mated == pairs.n_genuine and different["result"].n_non_mated == pairs.n_impostor
    assert different["result"].d_sys < 0.25                      # tokens diferentes: quase desvinculável
    assert analysis["same_token"]["result"].d_sys > 0.8          # mesmo token: vinculável
    assert analysis["unprotected"]["result"].d_sys > 0.8         # sem proteção: vinculável
    assert analysis["unprotected"]["d_sys_discrete"] is None
    assert 0.0 <= different["d_sys_discrete"] <= 1.0 and different["n_bins_discrete"] >= 2
    row = unlink._row(1, "different_tokens", different, 64)
    assert row["fold"] == 1 and "seed" not in row and row["n_bits"] == 64 and row["d_sys"] == different["result"].d_sys


def test_discrete_bins_put_one_score_level_per_bin():
    from irisauth.experiments.e2_unlinkability import discrete_bins

    n_bits = 16
    mated = np.array([8, 9, 12], dtype=np.float64) / n_bits
    non_mated = np.array([6, 8, 10], dtype=np.float64) / n_bits
    bins = discrete_bins(mated, non_mated, n_bits)
    assert bins == 7  # níveis 6..12
    edges = np.linspace(6 / n_bits, 12 / n_bits, bins + 1)
    levels = np.arange(6, 13) / n_bits
    counts, _ = np.histogram(levels, bins=edges)
    np.testing.assert_array_equal(counts, np.ones(7))
    assert discrete_bins([np.nan], [np.nan], n_bits) is None


# ---------------------------------------------------------------------------- (iii)-(v) ciclo de vida
def lifecycle_rows(n_users: int = 4, genuine_fail=(2,), warmup=(0,)) -> list[dict]:
    """Linhas fabricadas no formato de ``e2_lifecycle.run_flow`` (decisões conhecidas)."""
    from irisauth.experiments import e2_lifecycle as lc

    rows = []
    for user in range(n_users):
        for step in lc.STEPS:
            function, variant = lc.GAS_VARIANT[step]
            expected = lc.EXPECTED.get(step)
            accepted = expected
            if step in ("verify_genuine", "verify_new_token") and user in genuine_fail:
                accepted = False
            gas = {"registerTemplate": 94000, "logVerification": 31000, "revokeTemplate": 34000,
                   "reissueTemplate": 60000}[function] + user
            service_step = step in lc.LATENCY_GROUP
            rows.append({
                "fold": 0, "user_index": user, "class_id": f"c{user}", "warmup": user in warmup, "step": step,
                "operation": "x", "contract_function": function, "gas_variant": variant, "expected": expected,
                "accepted": accepted, "matched": accepted if step.startswith("verify") else (True if expected is False else None),
                "gas_used": gas, "chain_latency_ms": 5.0 + user,
                "total_ms": (100.0 + user) if service_step else None,
                "preprocess_ms": 1.0 if service_step else None, "embedding_ms": 10.0 if service_step else None,
                "biohash_ms": 5.0 if service_step else None, "store_ms": 1.0 if service_step else None,
                "chain_read_ms": 2.0 if service_step else None, "chain_tx_ms": 6.0 if service_step else None,
                "chain_ms": 8.0 if service_step else None, "other_ms": 0.5 if service_step else None,
            })
    return rows


def test_renewability_rates_exclude_warmup_and_count_exactly():
    from irisauth.experiments import e2_lifecycle as lc

    rates = lc.renewability_rates(lifecycle_rows())  # usuários 1, 2, 3 medidos; o 2 falha na aceitação
    assert rates["genuine_accept_rate"]["successes"] == 2 and rates["genuine_accept_rate"]["n"] == 3
    assert rates["reissued_accept_rate"]["rate"] == pytest.approx(2 / 3)
    for name in ("revoked_rejected_rate", "old_token_rejected_rate", "impostor_stolen_token_reject_rate"):
        assert rates[name]["rate"] == 1.0 and rates[name]["n"] == 3
    assert rates["contract_rejects_stale_rate"]["n"] == 6 and rates["contract_rejects_stale_rate"]["rate"] == 1.0
    assert rates["reissued_accept_given_genuine_rate"]["n"] == 2 and rates["reissued_accept_given_genuine_rate"]["rate"] == 1.0
    assert rates["full_cycle_rate"]["successes"] == 2 and rates["full_cycle_rate"]["n"] == 3
    low, high = rates["revoked_rejected_rate"]["ci_low"], rates["revoked_rejected_rate"]["ci_high"]
    assert 0.4 < low < 0.5 and high == 1.0  # Wilson para 3/3


def test_rates_are_the_same_after_a_csv_round_trip(tmp_path):
    from irisauth.experiments import e2_common as common
    from irisauth.experiments import e2_lifecycle as lc

    rows = lifecycle_rows()
    common.write_csv(tmp_path / "ops.csv", rows)
    back = common.read_csv(tmp_path / "ops.csv")
    assert lc.renewability_rates(back) == lc.renewability_rates(rows)
    assert lc.gas_rows(back) == lc.gas_rows(rows)
    assert lc.latency_rows(back) == lc.latency_rows(rows)


def test_wilson_interval_known_values():
    from irisauth.experiments.e2_lifecycle import wilson_interval

    low, high = wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-3)
    low, high = wilson_interval(10, 10)
    assert low == pytest.approx(0.7225, abs=1e-3) and high == 1.0
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)
    assert all(np.isnan(v) for v in wilson_interval(0, 0))


def test_latency_and_gas_tables_from_rows():
    from irisauth.experiments import e2_lifecycle as lc

    rows = lifecycle_rows()
    latency = {r["group"]: r for r in lc.latency_rows(rows)}
    assert list(latency) == ["enroll", "verify", "verify_revoked", "revoke", "reissue"]
    assert latency["enroll"]["n"] == 3 and latency["verify"]["n"] == 15 and latency["reissue"]["n"] == 6
    assert latency["enroll"]["mean_ms"] == pytest.approx(102.0) and latency["enroll"]["median_ms"] == pytest.approx(102.0)
    assert latency["verify"]["stage_embedding_ms"] == 10.0 and latency["verify"]["stage_chain_ms"] == 8.0
    chain = {r["contract_function"]: r for r in lc.chain_latency_rows(rows)}
    assert chain["logVerification"]["n"] == 24 and chain["registerTemplate"]["median_ms"] == pytest.approx(7.0)

    gas = lc.gas_rows(rows)
    totals = {r["contract_function"]: r for r in gas if r["gas_variant"] == "todas"}
    assert totals["registerTemplate"] == {
        "contract_function": "registerTemplate", "gas_variant": "todas", "n": 3, "mean": 94002.0, "min": 94001,
        "max": 94003, "median": 94002.0, "std": 1.0}
    assert totals["logVerification"]["n"] == 24 and totals["reissueTemplate"]["n"] == 6
    variants = {r["gas_variant"] for r in gas if r["contract_function"] == "logVerification"}
    assert "verificação, template ativo (comparação casou)" in variants
    assert "verificação, template ativo (comparação não casou)" in variants
    assert "hash antigo com matched = true, template substituído" in variants
    assert {r["gas_variant"] for r in gas if r["contract_function"] == "reissueTemplate"} == {
        "todas", "reemissão a partir de ativo", "reemissão a partir de revogado"}


def test_plan_users_is_deterministic_and_respects_the_protocol():
    from irisauth.experiments.e2_lifecycle import plan_users

    records = []
    for s in range(5):
        for eye in "LR":
            for k in range(4):
                records.append({"subject_id": f"{s:03d}", "class_id": f"thousand:{s:03d}:{eye}",
                                "image_id": f"thousand/{s:03d}/{eye}/i{k}", "rel_path": f"T/{s:03d}/{eye}/i{k}.jpg"})
    manifest = pd.DataFrame.from_records(records)
    test_subjects = ["001", "002", "004"]
    plans = plan_users(manifest, test_subjects, n_users=4, seed=3, n_warmup=1)
    assert plans == plan_users(manifest, test_subjects, n_users=4, seed=3, n_warmup=1)
    assert plans != plan_users(manifest, test_subjects, n_users=4, seed=4, n_warmup=1)
    assert len(plans) == 5 and [p.warmup for p in plans] == [True, False, False, False, False]
    assert len({p.class_id for p in plans}) == 5
    for plan in plans:
        subject = plan.class_id.split(":")[1]
        assert subject in test_subjects
        own = f"T/{subject}/{plan.class_id.split(':')[2]}/"
        assert plan.enroll_image.startswith(own) and plan.probe_image.startswith(own)
        assert plan.reissue_image.startswith(own)
        assert len({plan.enroll_image, plan.probe_image, plan.reissue_image}) == 3
        assert plan.impostor_image.split("/")[1] != subject and plan.impostor_image.split("/")[1] in test_subjects
    # pedido maior que o disponível: usa todas as classes (6) e mantém ao menos uma medida
    assert len(plan_users(manifest, test_subjects, n_users=50, seed=3, n_warmup=2)) == 6
    with pytest.raises(ValueError, match="dois indivíduos"):
        plan_users(manifest, ["001"], n_users=2, seed=3)


# ---------------------------------------------------------------------------- (vi) vazão
def test_throughput_calls_and_summary():
    from irisauth.experiments import e2_throughput as tp

    setup, calls = tp.build_calls("registerTemplate", "a", 5)
    assert setup == [] and len(calls) == 5 and len({c[1] for c in calls}) == 5 and len({c[2] for c in calls}) == 5
    assert all(len(c[1]) == 32 and len(c[2]) == 32 for c in calls)
    setup, calls = tp.build_calls("logVerification", "b", 7, n_users=3)
    assert len(setup) == 3 and len(calls) == 7 and calls[3][1] == calls[0][1] and calls[0][3] is True
    assert {c[1] for c in calls} == {s[1] for s in setup}
    assert tp.build_calls("registerTemplate", "a", 2)[1] != tp.build_calls("registerTemplate", "c", 2)[1]
    with pytest.raises(ValueError):
        tp.build_calls("revokeTemplate", "a", 1)

    rows = [
        {"mining": "auto", "operation": "logVerification", "sending": "sequential", "workers": 1, "n_submitted": 10,
         "n_failed": 0, "tps": 100.0, "tps_gas_cap": None, "latency_median_ms": 9.0, "latency_p95_ms": 12.0,
         "n_blocks": 10, "block_time_ms": None},
        {"mining": "auto", "operation": "logVerification", "sending": "sequential", "workers": 1, "n_submitted": 10,
         "n_failed": 1, "tps": 120.0, "tps_gas_cap": None, "latency_median_ms": 11.0, "latency_p95_ms": 14.0,
         "n_blocks": 10, "block_time_ms": None},
    ]
    (summary,) = tp.summarize(rows)
    assert summary["tps_mean"] == pytest.approx(110.0) and summary["tps_std"] == pytest.approx(np.std([100, 120], ddof=1))
    assert summary["repetitions"] == 2 and summary["n_failed"] == 1 and summary["latency_median_ms"] == 10.0
    assert summary["tps_gas_cap"] is None and summary["tps_min"] == 100.0 and summary["tps_max"] == 120.0


def test_throughput_interval_note_says_send_rate_not_gas_when_below_the_cap():
    """Parecer final de 18/11/2026, seção 3.3: com intervalo, a vazão ficou abaixo do teto pelo gás."""
    from irisauth.experiments.e2_report import THROUGHPUT_SCOPE_NOTE, throughput_interval_notes

    def row(operation, tps, cap, mining="interval"):
        return {"mining": mining, "operation": operation, "block_time_ms": 1000 if mining == "interval" else None,
                "tps_mean": tps, "tps_gas_cap": cap}

    rows = [row("registerTemplate", 154.2, 315.0), row("registerTemplate", 144.3, 315.0),
            row("logVerification", 142.0, 903.0), row("logVerification", 150.4, 903.0),
            row("logVerification", 834.7, None, mining="auto")]
    (note,) = throughput_interval_notes(rows)
    assert note.startswith("Com mineração por intervalo de 1 s, a vazão foi de 142 a 154 tx/s")
    assert "abaixo dos tetos pelo gás (315 a 903 tx/s)" in note and "quase igual entre as funções" in note
    assert "o limite foi a taxa de envio do cliente e do nó, e não o gás" in note
    assert "limitada pelo gás" not in note
    # perto do teto: nada é atribuído ao envio
    (near,) = throughput_interval_notes([row("registerTemplate", 300.0, 315.0)])
    assert "taxa de envio" not in near and "teto pelo gás está na coluna" in near
    assert throughput_interval_notes([row("logVerification", 834.7, None, mining="auto")]) == []
    assert "limite inferior (melhor caso)" in THROUGHPUT_SCOPE_NOTE and "só o gás é transferível" in THROUGHPUT_SCOPE_NOTE
    # revisão de 19/11/2026 (BC-7 e BC-9): a ressalva do gás e quem assina vêm depois do trecho acima
    assert "apenas sob a mesma tabela de gás" in THROUGHPUT_SCOPE_NOTE
    assert "quem assina as transações é o nó" in THROUGHPUT_SCOPE_NOTE


def test_automine_scope_notes_and_throughput_docstring():
    """Parecer final de 18/11/2026, seções 3.3 e 3.6: automine é limite inferior; só o gás se transfere."""
    from irisauth.experiments import e2_report, e2_throughput

    for note in (e2_report.AUTOMINE_SCOPE_NOTE, e2_report.TARGETS_CHAIN_NOTE):
        assert "limite inferior (melhor caso)" in note and "sem intervalo de bloco" in note
        assert "só o gás é transferível para outra rede EVM" in note
        assert "só o gás é transferível para outra rede EVM, apenas sob a mesma tabela de gás" in note  # 19/11/2026
    doc = e2_throughput.__doc__
    assert "a vazão é limitada pelo gás" not in doc and "taxa de envio do cliente e do nó" in doc
    assert "do envio até\no cliente observar" in doc
    assert "apenas sob a mesma tabela de gás" in doc and "quem assina as" in doc   # 19/11/2026


def test_fold_interference_note_names_the_slow_fold_and_gives_per_fold_p95():
    """Parecer final de 18/11/2026, seção 3.4: um fold mais lento (interferência) pesa no p95 reunido."""
    from irisauth.experiments import e2_lifecycle as lc

    rows = []
    for fold, extra in ((0, 0.0), (1, 60.0), (2, 0.0)):
        for row in lifecycle_rows():
            item = dict(row, fold=fold)
            if item["total_ms"] is not None:
                item["total_ms"] = item["total_ms"] + extra
            rows.append(item)
    note = lc.fold_interference_note({0: 34.7, 1: 49.4, 2: 31.8}, rows)
    assert note.startswith("O ciclo de vida do fold 2 levou 49,4 s, contra 31,8 a 34,7 s nos demais folds")
    assert "interferência da máquina" in note and "portão de carga" in note and "p95" in note
    verify = {fold: next(r for r in lc.latency_rows([x for x in rows if x["fold"] == fold]) if r["group"] == "verify")
              for fold in (0, 1, 2)}
    assert f"fold 2: {verify[1]['median_ms']:.1f}".replace(".", ",") in note
    assert f"{verify[1]['p95_ms']:.1f} ms".replace(".", ",") in note
    # os números reunidos da tabela não dependem da nota
    assert lc.latency_rows(rows) == lc.latency_rows(list(rows))
    assert lc.fold_interference_note({0: 34.7, 1: 36.0, 2: 31.8}, rows) is None      # nenhum fold destoa
    assert lc.fold_interference_note({0: 34.7, 1: 49.4}, rows) is None                # folds de menos


# ---------------------------------------------------------------------------- metas e utilidades
def test_evaluate_targets_measured_vs_proposed():
    from irisauth.experiments import e2_lifecycle as lc
    from irisauth.experiments.e2_report import evaluate_targets
    from irisauth.mvp.settings import DEFAULTS

    rows = lifecycle_rows(genuine_fail=())
    measured = {
        "d_sys_max": 0.2,
        "rates": lc.renewability_rates(rows),
        "latency": lc.latency_rows(rows),
        "gas": lc.gas_rows(rows),
        "throughput": [{"mining": "auto", "sending": "sequential", "operation": "logVerification", "tps_mean": 80.0}],
    }
    checks = {c["id"]: c for c in evaluate_targets(DEFAULTS["targets"], measured)}
    assert checks["d_sys"]["met"] is False and checks["d_sys"]["target"] == 0.10
    assert checks["revoked_rejected_rate"]["met"] is True and checks["revoked_rejected_rate"]["measured"] == 100.0
    assert checks["reissued_accept_rate"]["met"] is True
    assert checks["latency_verify_median_ms"]["met"] is True and checks["latency_enroll_p95_ms"]["measured"] > 100
    assert checks["gas_registerTemplate"]["met"] is True and checks["gas_registerTemplate"]["measured"] == 94003
    assert checks["throughput_sequential"]["met"] is True
    # nada medido: nenhuma meta é dada como atendida
    empty = evaluate_targets(DEFAULTS["targets"], {})
    assert all(c["met"] is None and c["measured"] is None for c in empty) and len(empty) == len(checks)


def test_common_steps_tables_and_formatting(tmp_path):
    from irisauth.experiments import e2_common as common

    p = common.Paths(tmp_path / "e2").ensure()
    inputs = {"a": 1, "b": [1.5, None]}
    out = p.data / "x.json"
    assert not common.step_done(p, "etapa", inputs, [out])
    common.write_json(out, {"v": float("nan"), "n": np.int64(3), "arr": np.arange(2)})
    common.mark_step(p, "etapa", inputs, {"ok": True}, 1.2)
    assert common.step_done(p, "etapa", inputs, [out])
    assert common.step_done(p, "etapa", {"b": [1.5, None], "a": 1}, [out])      # ordem das chaves irrelevante
    assert not common.step_done(p, "etapa", {"a": 2, "b": [1.5, None]}, [out])  # entrada mudou
    assert not common.step_done(p, "etapa", inputs, [out], force=True)
    assert not common.step_done(p, "etapa", inputs, [p.data / "ausente"])       # saída sumiu
    assert common.read_json(out) == {"v": None, "n": 3, "arr": [0, 1]}
    assert common.load_step(p, "etapa")["summary"] == {"ok": True}

    assert common.fmt_num(1234.5, 1) == "1234,5" and common.fmt_pct(0.01234) == "1,23"
    assert common.fmt_pp(0.0142) == "+1,42" and common.fmt_pp(-0.079) == "-7,90" and common.fmt_pp(None) == "n/d"
    assert common.fmt_int(7978000) == "7.978.000" and common.fmt_bool(None) == "n/d" and common.fmt_bool(0) == "não"
    assert common.fmt_num(float("nan")) == "n/d"
    assert common.mean_std([1.0, 3.0, None]) == (2.0, pytest.approx(np.sqrt(2)), 2)

    md = common.markdown_table(["A", "B"], [["x|y", 1]], "Legenda", ["nota"])
    assert "**Legenda**" in md and "x\\|y" in md and "_nota_" in md
    tex = common.latex_table(["Taxa (%)", "ΔEER"], [["a_b", "≤ 5%"]], "Legenda & cia", "tab:x", ["δ₂ = 1"])
    assert r"Taxa (\%)" in tex and r"$\Delta$EER" in tex and r"a\_b" in tex and r"$\leq$ 5\%" in tex
    assert r"\caption{Legenda \& cia}" in tex and r"\label{tab:x}" in tex and r"$\delta$$_2$" in tex
    assert tex.count(r"\begin{table}") == 1 and r"\toprule" in tex and r"\bottomrule" in tex


def test_e2_run_rejects_unknown_folds_and_steps(smoke_cfg):
    from irisauth.experiments import e2_common, e2_run

    with pytest.raises(ValueError, match="fora do protocolo"):
        e2_run.run(smoke_cfg, folds=[11], steps=["report"])  # semente no lugar do índice do fold
    with pytest.raises(ValueError, match="fora de protocol.folds"):
        e2_run.run(smoke_cfg, folds=[3], steps=["report"])   # fold válido, mas não executado
    assert e2_common.check_folds(smoke_cfg, None) == [0, 1] and e2_common.check_folds(smoke_cfg, [1, 0, 1]) == [0, 1]
    assert e2_common.fold_label(0) == "fold 1" and e2_common.fold_label(4) == "fold 5"
    with pytest.raises(ValueError, match="etapas desconhecidas"):
        e2_run.run(smoke_cfg, steps=["nada"])


# ---------------------------------------------------------------------------- redação do relatório (sem cálculo)
def _fabricated_fold(ci_high: float, estimate: float, non_inferior: bool, eer_low: float = 0.026,
                     eer_high: float = 0.029) -> dict:
    """Entrada de ``desempenho.json`` reduzida ao que a leitura usa (valores fabricados, frações)."""
    from irisauth.experiments import e2_performance as perf

    def diff(est, low, high):
        return {"eer": {"estimate": est, "ci_low": low, "ci_high": high, "ci_level": 0.95, "n_boot": 1000}}

    return {
        "metrics": {
            perf.UNPROTECTED: {"eer": 0.020, "eer_low": 0.020, "eer_high": 0.020},
            perf.SECRET: {"eer": 0.008, "eer_low": 0.005, "eer_high": 0.009},
            perf.STOLEN: {"eer": 0.020 + estimate, "eer_low": eer_low, "eer_high": eer_high},
        },
        "bootstrap": {perf.STOLEN: {"diff": diff(estimate, estimate - 0.002, ci_high)},
                      perf.SECRET: {"diff": diff(-0.012, -0.014, -0.010)}},
        "decision": {perf.STOLEN: {"ci_high": ci_high, "non_inferior": non_inferior, "superior": False,
                                   "inferior": False},
                     perf.SECRET: {"ci_high": -0.010, "non_inferior": True, "superior": True, "inferior": False}},
    }


def _five_folds():
    # Limites superiores (frações) como os do parecer de 17/11/2026: 1,161; 0,930; 1,002; 1,118; 0,944 pp.
    highs = (0.011611, 0.009299, 0.0100169, 0.011176, 0.009443)
    estimates = (0.009593, 0.006915, 0.007420, 0.008800, 0.007417)
    return {k: _fabricated_fold(h, e, h < 0.01) for k, (h, e) in enumerate(zip(highs, estimates))}


def test_decision_text_secret_token_is_two_factor_never_superiority():
    from irisauth.experiments import e2_performance as perf

    decision = {"ci_high": -0.009, "non_inferior": True, "superior": True, "inferior": False}
    text = perf.decision_text(decision, perf.SECRET)
    assert text.startswith("Descritivo") and "dois fatores" in text and "sigilo do token" in text
    assert "H0 rejeitada" not in text and "nem indica superioridade" in text
    # No cenário de token comprometido a decisão continua sendo o teste de não inferioridade.
    assert perf.decision_text(decision, perf.STOLEN).startswith("H0 rejeitada")


def test_hypothesis_reading_is_per_fold_mixed_with_borderline_fold():
    from irisauth.experiments import e2_performance as perf
    from irisauth.experiments.e2_report import FOLD_NOTE, hypothesis_reading

    aggregate = {"aggregate": {perf.STOLEN: {
        "independent": {"diff": {"eer": {"estimate": 0.00803, "ci_low": 0.0071, "ci_high": 0.0091}}},
        "joint": {"diff": {"eer": {"estimate": 0.00803, "ci_low": 0.0070, "ci_high": 0.0090}}},
    }}}
    reading = hypothesis_reading(_five_folds(), aggregate, delta_pp=1.0, n_bits=128)
    primary = reading["primary"]
    assert primary["classification"] == "misto" and primary["combination_rule"] is None
    assert primary["non_inferior_folds"] == [1, 4] and primary["n_non_inferior"] == 2
    assert primary["on_margin_folds"] == [2]                       # 1,0017 pp arredonda para δ₂
    assert primary["point_estimate_below_delta_folds"] == [0, 1, 2, 3, 4]
    text = "\n".join(reading["paragraphs"])
    assert "2 de 5 folds (fold 2 e fold 5)" in text                # folds 1 a 5 no texto
    assert "fold 0" not in text and FOLD_NOTE in reading["paragraphs"]
    assert "No fold 3" in text and "1,002 pp" in text and "praticamente sobre a margem" in text
    assert "relatado como misto" in text and "não fixou previamente uma regra" in text
    assert "complementar" in text and "sem o papel de decisão" in text and "[+0,71; +0,91]" in text
    assert "mesma regra" not in text
    assert "dois fatores" in text and "não indica superioridade" in text
    assert "idx_a" in text and "única direção" in text
    assert "passos de 1/128" in text and "FVC" in text


def test_hypothesis_reading_all_and_none():
    from irisauth.experiments.e2_report import hypothesis_reading

    all_folds = {k: _fabricated_fold(0.009, 0.006, True) for k in range(3)}
    reading = hypothesis_reading(all_folds, None, delta_pp=1.0, n_bits=64)
    assert reading["primary"]["classification"] == "todos" and reading["complementary"] == {}
    assert "em todos os 3 folds" in "\n".join(reading["paragraphs"])
    none = {k: _fabricated_fold(0.012, 0.009, False) for k in range(2)}
    reading = hypothesis_reading(none, None, delta_pp=1.0, n_bits=64)
    assert reading["primary"]["classification"] == "nenhum" and reading["primary"]["on_margin_folds"] == []
    assert "em nenhum fold" in "\n".join(reading["paragraphs"])
