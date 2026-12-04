"""Testes rápidos da análise do E1 sobre escores FABRICADOS (sem treino e sem open-iris).

Usa um perfil sintético próprio do módulo, preparado de verdade (manifestos, partições e pares
com a regra dos idênticos): 24 indivíduos do Thousand em 3 folds (8 de teste, 2 de validação e
14 de treino por fold), os três executados. Os modelos são metadados fabricados com a impressão
digital REAL do treino de cada fold (F1). Os escores são simulados (genuínos ~ N(d', 1),
impostores ~ N(0, 1)) e gravados nos formatos das convenções. Verificam-se as saídas (JSON,
CSV, tabelas, figuras), a lógica de decisão do teste de não inferioridade (um caso em que vale e
um em que não vale), as conferências de modelo e partição, a tabela de treino por fold (F8), as
ressalvas obrigatórias e as análises de sensibilidade (F16).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common, e1_analysis
from irisauth.experiments.common import SYSTEM_A, SYSTEM_B
from irisauth.experiments.e1_latency import save_latency
from irisauth.experiments.e1_run import all_epochs_system, latency_file
from irisauth.metrics import biometric
from irisauth.models.train import fingerprint_of, training_fingerprint_payload

REPO_ROOT = Path(__file__).resolve().parents[1]
FOLDS = (0, 1, 2)
N_TEST = 8                      # indivíduos de teste por fold
IMAGES = 4                      # imagens por classe no Thousand (quadros 00 a 03)


@pytest.fixture(scope="module")
def profile(tmp_path_factory) -> Path:
    """Perfil sintético preparado (dados, manifestos, partições e pares), compartilhado pelo módulo (somente leitura)."""
    from irisauth.data import prepare

    base = tmp_path_factory.mktemp("e1_analysis_profile")
    data = {
        "_base_": str(REPO_ROOT / "configs" / "smoke.yaml"),
        "profile": "smoke",
        "paths": {key: str(base / "data" / key) for key in ("raw", "manifests", "splits", "pairs")}
        | {"artifacts": str(base / "artifacts"), "results": str(base / "results")},
        "protocol": {"cv": {"n_folds": 3, "val_subjects": 2}, "folds": list(FOLDS), "fold_seeds": [11, 23, 37],
                     "max_impostor_pairs": {"thousand_test": None, "thousand_val": None, "interval_all": None,
                                            "lamp_all": None}},
        "synthetic": {
            "seed": 20261111, "jpeg_quality": 80,
            "thousand": {"subjects": 24, "first_subject": 0, "images_per_class": IMAGES, "width": 320, "height": 240},
            "interval": {"subjects": 8, "first_subject": 1, "images_per_class": 3, "width": 320, "height": 280},
            "lamp": {"subjects": 8, "first_subject": 1, "images_per_class": 3, "width": 320, "height": 240},
            "syn": {"classes": 2, "first_subject": 0, "images_per_class": 2, "width": 320, "height": 240},
        },
    }
    path = base / "perfil.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    prepare.prepare(load_config(path))
    return path


def make_cfg(profile: Path, tmp_path: Path, e1: dict | None = None):
    """YAML próprio do teste (herda o perfil preparado; artefatos e resultados isolados), para servir também à CLI."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = {
        "_base_": str(profile),
        "paths": {"artifacts": str(tmp_path / "artifacts"), "results": str(tmp_path / "results")},
        "e1": {"n_boot": 120, "latency": {"n_probes": 16, "warmup": 2}, **(e1 or {})},
    }
    path = tmp_path / "e1.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_config(path)


def write_model(cfg, fold: int, /, **changes) -> str:
    """``model.keras`` fabricado + ``model_meta.json`` com a impressão digital real do fold."""
    model_dir = layout.e1_dir(cfg, fold)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.keras").write_bytes(f"modelo-{fold}".encode())
    sha = layout.file_sha256(model_dir / "model.keras")
    payload = training_fingerprint_payload(cfg, fold)
    meta = {
        "profile": cfg.profile, "fold": fold, "fold_seed": layout.fold_seed(cfg, fold), "model_sha256": sha,
        "fingerprint": fingerprint_of(payload), "fingerprint_payload": payload, "embedding_dim": 128,
        "num_classes": payload["num_classes"], "epochs_run": 80, "epochs_max": int(cfg.train.epochs),
        "best_epoch": 79, "stop_reason": "max_epochs", "first_full_margin_epoch": 61, "margin_at_best_epoch": 0.5,
        "selected_during_warmup": False, "warmup_best_epoch": 50, "warmup_best_val_eer": 0.20,
        "warmup_best_file": "warmup_best.keras", "val_eer": 0.05, "val_eer_during_training": 0.05,
        "lr_reductions": [], "final_learning_rate": 0.001, "extensions": [], "train_seconds": 600.0,
        "device": {"device": "gpu"},
    }
    meta.update(changes)
    (model_dir / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return sha


def simulate(pairs, dprime: float, rng, failed_images: np.ndarray | None = None) -> np.ndarray:
    score = rng.normal(0.0, 1.0, pairs.n_pairs)
    score[pairs.label == 1] += dprime
    score = (score / 10.0).astype(np.float32)  # escala parecida com a de uma similaridade
    if failed_images is not None and failed_images.size:
        bad = np.isin(pairs.idx_a, failed_images) | np.isin(pairs.idx_b, failed_images)
        score[bad] = np.nan
    return score


def write_scores(cfg, fold: int, system: str, pairs, score: np.ndarray, n_failed: int = 0, profile=None, **extra):
    meta = {
        "system": system, "pairset": pairs.name, "dataset": layout.pairset_dataset(pairs.name), "fold": fold,
        "profile": profile if profile is not None else cfg.profile,
        "pairs_sha256": layout.file_sha256(layout.pairs_path(cfg, pairs.name)),
        "n_images": len(pairs.image_ids), "n_images_without_template": int(n_failed),
    }
    if system == SYSTEM_A:
        meta["template_bytes"] = 512
        meta["model_sha256"] = layout.file_sha256(layout.e1_dir(cfg, fold) / "model.keras")
    elif system == SYSTEM_B:
        meta["codes_complete"] = True
    meta.update(extra)
    return common.save_scores(common.scores_file(cfg, fold, system, pairs.name), score, meta)


def write_latency(cfg, fold: int, rng, n: int = 16, a_ms: float = 6.0, b_ms: float = 700.0, shuffle_b: bool = False):
    pairset = layout.thousand_pairset_name("test", fold)
    probes = np.asarray([f"thousand/{i:03d}/L/p{i}" for i in range(n)])
    enrolled = np.asarray([f"thousand/{i:03d}/L/e{i}" for i in range(n)])
    ok = np.ones(n, dtype=bool)
    ok[0] = False  # uma sonda em que o sistema B falha
    for device, actual, scale in (("cpu", "cpu", 1.0), ("auto", "gpu", 2.0)):
        total = rng.normal(a_ms * scale, 0.3, n)
        save_latency(latency_file(cfg, fold, SYSTEM_A, pairset, device), {
            "probe_ids": probes, "enrolled_ids": enrolled, "total_ms": total, "preprocess_ms": total * 0.1,
            "embed_ms": total * 0.89, "match_ms": total * 0.01, "read_ms": np.ones(n), "probe_ok": np.ones(n, bool),
            "enrolled_ok": np.ones(n, bool), "similarity": np.zeros(n),
            "meta": {"system": "cnn", "profile": cfg.profile, "device": {"device": actual}, "cpu_count": 10,
                     "load_average_before": [1.0, 1.0, 1.0], "warmup": 2},
        })
    total_b = rng.normal(b_ms, 30.0, n)
    save_latency(latency_file(cfg, fold, SYSTEM_B, pairset), {
        "probe_ids": probes[::-1] if shuffle_b else probes, "enrolled_ids": enrolled, "total_ms": total_b,
        "extract_ms": total_b - 1.0, "match_ms": np.ones(n), "read_ms": np.ones(n), "probe_ok": ok,
        "enrolled_ok": np.ones(n, bool), "similarity": np.zeros(n),
        "meta": {"system": "openiris", "cpu_count": 10, "load_average_before": [9.0, 9.0, 9.0], "warmup": 2},
    })


def build_e1(profile: Path, tmp_path: Path, a_dprime: float, b_dprime: float, *, folds_with_scores=FOLDS,
             identical: bool = False, b_fail_fraction: float = 0.0, latency: bool = True, e1: dict | None = None,
             b_fail_by_dataset: dict | None = None):
    """Monta um E1 fabricado completo (modelos, escores e latências) e devolve a configuração.

    ``b_fail_by_dataset`` (``thousand``/``interval``/``lamp`` -> fração) substitui ``b_fail_fraction`` por base.
    """
    cfg = make_cfg(profile, tmp_path, e1)
    rng = np.random.default_rng(2026)
    cross = {d: layout.load_pairs(cfg, n) for d, n in (("interval", "interval_all"), ("lamp", "lamp_all"))}
    for fold in FOLDS:
        write_model(cfg, fold)
        if fold not in folds_with_scores:
            continue
        test = layout.load_pairs(cfg, layout.thousand_pairset_name("test", fold))
        for dataset, pairs, shift in (("thousand", test, 0.0), ("interval", cross["interval"], 1.0),
                                      ("lamp", cross["lamp"], 1.5)):
            n_images = len(pairs.image_ids)
            fraction = (b_fail_by_dataset or {}).get(dataset, b_fail_fraction)
            failed = rng.choice(n_images, size=int(round(fraction * n_images)), replace=False)
            score_a = simulate(pairs, a_dprime - shift, rng)
            score_b = score_a.copy() if identical else simulate(pairs, b_dprime - shift / 2, rng, failed)
            write_scores(cfg, fold, SYSTEM_A, pairs, score_a)
            write_scores(cfg, fold, SYSTEM_B, pairs, score_b, n_failed=failed.size)
        if latency:
            write_latency(cfg, fold, rng)
    return cfg


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------
# Caso 1: a não inferioridade vale (A melhor que B) + conferência de todas as saídas
# ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def good(profile, tmp_path_factory):
    cfg = build_e1(profile, tmp_path_factory.mktemp("e1_good"), a_dprime=4.0, b_dprime=2.0, b_fail_fraction=0.1)
    return cfg, e1_analysis.analyse(cfg)


def test_noninferiority_holds_when_a_is_better(good):
    cfg, summary = good
    hyp = summary["hypothesis"]
    assert hyp["folds_done"] == list(FOLDS) and hyp["folds_planned"] == list(FOLDS) and hyp["partial"] is False
    primary = hyp["primary"]
    assert primary["analysis"] == "independent" and primary["n_folds"] == 3 and primary["folds"] == list(FOLDS)
    decision = primary["decision"]
    assert decision["non_inferior"] is True and decision["verdict"] == "não inferior"
    assert decision["superior"] is True  # intervalo inteiro abaixo de zero
    assert decision["ci_high_pp"] < hyp["delta_pp"] == 1.0
    assert decision["one_sided_alpha"] == pytest.approx(0.025)
    assert hyp["n_folds_non_inferior"] == 3 and len(hyp["per_fold"]) == 3
    assert hyp["sensitivity"]["aggregate_joint"]["decision"]["non_inferior"] is True
    assert hyp["sensitivity_agrees_with_primary"] is True
    assert "H0 rejeitada" in hyp["conclusion"] and "PARCIAL" not in hyp["conclusion"]
    # a regra de decisão está escrita por extenso (média entre folds, bootstrap estratificado por fold)
    assert "δ = 1,00" in hyp["rule"] and "2,5%" in hyp["rule"] and "estratificado por fold" in hyp["rule"]
    assert "média D das d_k" in hyp["rule"]
    assert any("δ" in text for text in summary["decisions_to_validate"])
    assert any("aggregate_mode" in text for text in summary["decisions_to_validate"])
    # o fold 0 é relatado também em separado
    assert hyp["fold0"]["fold"] == 0 and hyp["fold0"]["label"] == "Fold 1" and "escolha" in hyp["fold0"]["note"]
    assert [e["label"] for e in hyp["per_fold"]] == ["Fold 1", "Fold 2", "Fold 3"]


def test_point_estimates_match_metrics_module(good):
    cfg, summary = good
    diffs = []
    for fold in FOLDS:
        name = layout.thousand_pairset_name("test", fold)
        pairs = layout.load_pairs(cfg, name)
        assert sorted(pairs.subjects.tolist()) == sorted(layout.load_split(cfg, fold)["test_subjects"])
        eers = {}
        for system in (SYSTEM_A, SYSTEM_B):
            score, _ = common.load_scores(common.scores_file(cfg, fold, system, name))
            genuine, impostor = biometric.split_scores(score, pairs.label)
            for policy in ("reject", "omit"):
                expected = biometric.eer(genuine, impostor, policy)
                got = summary["per_fold"][str(fold)]["thousand"]["systems"][system]["metrics"][policy]["eer"]
                assert got == pytest.approx(expected)
            eers[system] = biometric.eer(genuine, impostor, "reject")
        rep = next(e for e in summary["hypothesis"]["per_fold"] if e["fold"] == fold)
        assert rep["eer_a"] == pytest.approx(eers[SYSTEM_A]) and rep["eer_b"] == pytest.approx(eers[SYSTEM_B])
        assert rep["decision"]["estimate"] == pytest.approx(eers[SYSTEM_A] - eers[SYSTEM_B])
        assert rep["decision"]["ci_low"] <= rep["decision"]["estimate"] <= rep["decision"]["ci_high"]
        diffs.append(eers[SYSTEM_A] - eers[SYSTEM_B])
    # estatística da decisão principal = média das diferenças dos folds
    assert summary["hypothesis"]["primary"]["decision"]["estimate"] == pytest.approx(np.mean(diffs))
    stab = summary["stability"]["eer_difference_a_minus_b"]
    assert stab["n"] == 3 and stab["mean"] == pytest.approx(np.mean(diffs))
    assert stab["std"] == pytest.approx(np.std(diffs, ddof=1))
    # sementes de bootstrap distintas por fold
    seeds = [e["bootstrap_seed"] for e in summary["hypothesis"]["per_fold"]]
    assert len(set(seeds)) == 3


def test_failures_reject_versus_omit(good):
    _, summary = good
    for fold in FOLDS:
        block = summary["per_fold"][str(fold)]["thousand"]["systems"]
        b = block[SYSTEM_B]
        n_images = b["failure_to_extract"]["n_images"]
        assert n_images == N_TEST * 2 * IMAGES
        assert b["failure_to_extract"]["rate"] == pytest.approx(round(0.1 * n_images) / n_images)
        assert b["failure_to_extract"]["n_genuine_not_compared"] > 0
        assert b["metrics"]["reject"]["eer"] > b["metrics"]["omit"]["eer"]
        assert block[SYSTEM_A]["failure_to_extract"]["rate"] == 0.0
        assert block[SYSTEM_A]["metrics"]["reject"]["eer"] == pytest.approx(block[SYSTEM_A]["metrics"]["omit"]["eer"])
        boot = summary["per_fold"][str(fold)]["thousand"]["bootstrap"]
        assert set(boot) == {"independent", "joint", "common", "frame_gap_adjacent", "frame_gap_non_adjacent",
                             "all_epochs_selection"}
        assert boot["common"]["meta"]["nan_policy"] == "omit"
        assert boot["common"]["meta"]["n_genuine_used"] < N_TEST * 2 * 6
    assert summary["hypothesis"]["sensitivity"]["common_pairs"]["decision"]["non_inferior"] is True


def test_stability_and_cross_sensor(good):
    _, summary = good
    stab = summary["stability"]
    for dataset in ("thousand", "interval", "lamp"):
        for system in (SYSTEM_A, SYSTEM_B):
            entry = stab[dataset][system]["reject"]["eer"]
            assert entry["n"] == 3 and len(entry["values"]) == 3
            assert entry["mean"] == pytest.approx(np.mean(entry["values"]))
            assert entry["std"] == pytest.approx(np.std(entry["values"], ddof=1))
    cross = summary["cross_sensor"][SYSTEM_A]["eer"]
    base = cross["thousand"]["values"]
    for target in ("interval", "lamp"):
        values = cross[target]["values"]
        absolute = [100 * (values[k] - base[k]) for k in FOLDS]
        relative = [100 * (values[k] - base[k]) / base[k] for k in FOLDS]
        assert cross[target]["absolute_pp"]["mean"] == pytest.approx(np.mean(absolute))
        assert cross[target]["relative_pct"]["mean"] == pytest.approx(np.mean(relative))
        assert cross[target]["absolute_pp"]["mean"] > 0  # os escores fabricados pioram fora do Thousand
        assert cross[target]["mean_ci"][0] <= cross[target]["mean"] <= cross[target]["mean_ci"][1]
    assert summary["aggregates"]["interval"]["joint"]["meta"]["mode"] == "joint"


def test_latency_wilcoxon_and_template(good):
    _, summary = good
    lat = summary["latency"]
    assert lat["available"] and lat["folds"] == list(FOLDS) and lat["primary_device_system_a"] == "cpu"
    primary = [w for w in lat["wilcoxon"] if w["primary"]]
    assert len(primary) == 1
    test = primary[0]
    assert test["comparison"] == "cnn_cpu x openiris" and test["scope"] == "pooled" and test["n"] == 48
    assert test["p_value"] < 0.001 and test["median_diff"] < -500 and test["rank_biserial"] == pytest.approx(-1.0)
    complete = [w for w in lat["wilcoxon"] if w["scope"] == "pooled" and w["subset"] == "completas_em_B"
                and w["device_a"] == "cpu"]
    assert complete[0]["n"] == 45  # uma sonda por fold falhou no sistema B
    assert {w["scope"] for w in lat["wilcoxon"]} == {"fold0", "fold1", "fold2", "pooled"}
    pooled = {(d["system"], d["subset"]): d for d in lat["descriptive"] if d["scope"] == "pooled"}
    assert pooled[("cnn_cpu", "todas")]["n"] == 48 and pooled[("cnn_cpu", "todas")]["p50"] < 10
    assert pooled[("openiris", "todas")]["p50"] > 500
    assert pooled[("cnn_auto", "todas")]["device"] == "gpu"
    medians = summary["stability"]["latency_median_ms"]
    assert medians["openiris"]["n"] == 3 and medians["cnn_cpu"]["mean"] < 10 < medians["openiris"]["mean"]
    # a medição do sistema B foi fabricada com carga 9 em 10 CPUs: deve gerar aviso
    assert any("máquina ocupada" in w and "Fold 1" in w for w in lat["warnings"])
    assert summary["template"][SYSTEM_A]["bytes"] == 512
    assert summary["template"][SYSTEM_B]["bytes"] is None  # sem codes.npz no cenário fabricado


def test_output_files(good):
    cfg, summary = good
    out = common.e1_results_dir(cfg)
    text = (out / "e1_summary.json").read_text(encoding="utf-8")
    saved = json.loads(text)  # JSON estrito
    assert saved["hypothesis"]["primary"]["decision"]["non_inferior"] is True
    assert saved["profile"] == "smoke" and saved["synthetic_data"] is True and saved["is_experimental_result"] is False
    assert not re.search(r":\s*(NaN|Infinity)", text) and not re.search(r"seed\d", text) and "repetitions" not in saved
    replicas = read_csv(out / "csv" / "bootstrap_replicas_diferenca_eer.csv")
    assert len(replicas) == 120 and {"fold0_independent", "fold2_joint", "aggregate_independent",
                                     "aggregate_joint"} <= set(replicas[0])
    values = np.array([float(r["aggregate_independent"]) for r in replicas])
    decision = summary["hypothesis"]["primary"]["decision"]
    assert np.quantile(values, 0.975) == pytest.approx(decision["ci_high"])
    assert np.quantile(values, 0.025) == pytest.approx(decision["ci_low"])
    per_fold = np.array([[float(r[f"fold{k}_independent"]) for k in FOLDS] for r in replicas])
    assert np.allclose(per_fold.mean(axis=1), values)  # réplica do agregado = média das réplicas dos folds
    for name in ("metricas_por_fold", "bootstrap", "nao_inferioridade", "estabilidade", "falhas_extracao",
                 "degradacao_entre_sensores", "latencia_por_verificacao", "latencia_resumo", "wilcoxon_latencia",
                 "tamanho_template", "treino_por_fold", "auc"):
        assert (out / "csv" / f"{name}.csv").is_file(), name
    rows = read_csv(out / "csv" / "metricas_por_fold.csv")
    assert len(rows) == 3 * 3 * 2 * 2 * 4  # folds x subconjuntos x sistemas x políticas x métricas (com AUC)
    assert {r["metric"] for r in rows} == {"eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "auc"}
    assert {r["fold"] for r in rows} == {"0", "1", "2"}
    ni = read_csv(out / "csv" / "nao_inferioridade.csv")
    assert [r for r in ni if r["primary"] == "true"][0]["analysis"] == "independent"
    assert {r["scope"] for r in ni} == {"fold0", "fold1", "fold2", "aggregate"}
    assert len(read_csv(out / "csv" / "latencia_por_verificacao.csv")) == 48
    for name in ("tab_e1_desempenho", "tab_e1_desempenho_alt", "tab_e1_nao_inferioridade", "tab_e1_sensibilidade",
                 "tab_e1_entre_sensores", "tab_e1_falhas_extracao", "tab_e1_latencia", "tab_e1_wilcoxon_latencia",
                 "tab_e1_treino", "tab_e1_template", "tab_e1_auc"):
        md = (out / "tabelas" / f"{name}.md").read_text(encoding="utf-8")
        tex = (out / "tabelas" / f"{name}.tex").read_text(encoding="utf-8")
        assert md.startswith("**E1") and "| :---" in md
        assert r"\begin{table}" in tex and r"\caption{E1" in tex and r"\bottomrule" in tex
        # perfil de fumaça: toda tabela carrega o aviso
        assert "NÃO É RESULTADO EXPERIMENTAL" in md and "ATENCAO" in tex
        assert "Repetição" not in md and "semente" not in md
    table = (out / "tabelas" / "tab_e1_nao_inferioridade.md").read_text(encoding="utf-8")
    assert "[decisão principal]" in table and "Fold 3" in table and "não inferior" in table
    assert "Fold 1 [fora da escolha da configuração]" in table and "condicional aos modelos" in table
    report = (out / "e1_relatorio.md").read_text(encoding="utf-8")
    assert "Regra" in report or "regra" in report
    assert "Decisões a validar antes de reportar" in report and "DADOS SINTÉTICOS" in report
    # ressalvas obrigatórias (spec, seção 7) e fold 0 em separado
    assert "## Ressalvas obrigatórias" in report and "NÃO são réplicas independentes" in report
    assert "CONDICIONAL aos modelos treinados" in report and "DESCRITIVOS" in report
    assert "Fold 1 (índice 0), relatado em separado" in report
    assert "## Análises de sensibilidade definidas antes dos escores de teste (F16)" in report
    for name in ("fig_e1_det_thousand", "fig_e1_det_interval", "fig_e1_det_lamp", "fig_e1_det_thousand_fold1",
                 "fig_e1_escores_cnn_thousand", "fig_e1_escores_openiris_lamp", "fig_e1_nao_inferioridade",
                 "fig_e1_latencia", "fig_e1_roc_thousand", "fig_e1_roc_thousand_linear", "fig_e1_roc_lamp_fold2",
                 "fig_e1_roc_interval_media", "fig_e1_roc_interval_media_linear"):
        for ext in ("pdf", "png"):
            path = out / "figuras" / f"{name}.{ext}"
            assert path.is_file() and path.stat().st_size > 1000, path
    assert summary["representative_fold"] in FOLDS
    assert (out / "PERFIL.json").is_file()


def test_caveats_use_the_actual_fold_overlaps(good):
    cfg, summary = good
    overlaps = summary["folds"]["overlaps"]
    # 24 indivíduos em 3 blocos de 8: dois folds compartilham exatamente um bloco do desenvolvimento
    assert overlaps["n_development"] == [16] and overlaps["shared_development_min"] == 8
    assert overlaps["shared_development_max"] == 8 and overlaps["n_train"] == [14]
    splits = {k: layout.load_split(cfg, k) for k in FOLDS}
    shared = [len(set(splits[a]["train_subjects"]) & set(splits[b]["train_subjects"]))
              for a in FOLDS for b in FOLDS if a < b]
    assert overlaps["shared_train_min"] == min(shared) and overlaps["shared_train_max"] == max(shared)
    # extremos iguais: "8 dos 16", e não "8 a 8 dos 16"
    assert "compartilham 8 dos 16 indivíduos de desenvolvimento" in summary["caveats"][0]
    assert "8 a 8" not in summary["caveats"][0]
    assert summary["caveats"] == e1_analysis.mandatory_caveats(overlaps, 3,
                                                                summary["hypothesis"]["policy_dependence"])
    assert e1_analysis.mandatory_caveats(overlaps, 3)[:3] == summary["caveats"][:3]


# ----------------------------------------------------------------------------
# F8: tabela de treino por fold e configuração idêntica entre folds
# ----------------------------------------------------------------------------

def test_training_table_and_consistency(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False)
    write_model(cfg, 1, lr_reductions=[{"after_epoch": 40, "learning_rate": 1e-4}], final_learning_rate=1e-4,
                stop_reason="early_stopping", epochs_run=60, best_epoch=50)
    write_model(cfg, 2, epochs_max=150, epochs_run=150, best_epoch=140,
                extensions=[{"from_epochs_max": int(cfg.train.epochs), "to_epochs_max": 150, "at_epoch": 80}])
    for fold in (1, 2):   # os escores do sistema A são recalculados com o modelo "novo"
        for name in common.e1_pairsets(cfg, fold):
            path = common.scores_file(cfg, fold, SYSTEM_A, name)
            score, meta = common.load_scores(path)
            common.save_scores(path, score, dict(meta, model_sha256=layout.file_sha256(layout.e1_dir(cfg, fold) / "model.keras")))
    summary = e1_analysis.analyse(cfg, figures=False)
    training = summary["training"]
    assert set(training) == {"0", "1", "2"} and training["1"]["n_lr_reductions"] == 1
    assert training["1"]["final_learning_rate"] == pytest.approx(1e-4) and training["0"]["margin_at_best_epoch"] == 0.5
    assert training["2"]["extensions"][0]["to_epochs_max"] == 150
    consistency = summary["training_consistency"]
    assert consistency["identical"] is True and consistency["folds"] == [0, 1, 2]
    assert "train" in consistency["compared_keys"] and "fold" not in consistency["compared_keys"]
    table = (common.e1_results_dir(cfg) / "tabelas" / "tab_e1_treino.md").read_text(encoding="utf-8")
    assert "Fold 1 [fora da escolha da configuração]" in table and "parada antecipada" in table
    assert f"150 de 150 (estendido de {int(cfg.train.epochs)})" in table and "1e-04" in table.replace(",", ".")
    assert any("Fold 3" in w and "P4" in w for w in summary["warnings"])
    assert not any("Fold 1 " in w and "limite" in w for w in summary["warnings"])

    # configuração de treino diferente entre folds: a agregação é recusada (fora dos campos próprios do fold)
    metas = {k: json.loads((layout.e1_dir(cfg, k) / "model_meta.json").read_text(encoding="utf-8")) for k in FOLDS}
    assert e1_analysis.check_training_consistency(metas)["identical"] is True
    changed = json.loads(json.dumps(metas[2]))
    changed["fingerprint_payload"]["train"]["learning_rate"] = 0.0003
    with pytest.raises(RuntimeError, match=r"train\.learning_rate"):
        e1_analysis.check_training_consistency({**metas, 2: changed})
    assert set(e1_analysis.FOLD_PAYLOAD_KEYS) <= set(metas[0]["fingerprint_payload"])


# ----------------------------------------------------------------------------
# F1: modelo do fold conferido contra a partição; escores do modelo conferido
# ----------------------------------------------------------------------------

def test_models_are_checked_against_the_partition(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False)
    meta_path = layout.e1_dir(cfg, 1) / "model_meta.json"
    original = meta_path.read_text(encoding="utf-8")
    # modelo de outra configuração de treino: ERRO com a chave divergente
    meta = json.loads(original)
    meta["fingerprint_payload"]["arcface_extra"] = 1
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="arcface_extra"):
        e1_analysis.analyse(cfg, figures=False)
    # modelo de outra partição
    meta = json.loads(original)
    meta["fingerprint_payload"]["split_content_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="split_content_sha256"):
        e1_analysis.analyse(cfg, figures=False)
    # modelo retreinado depois dos escores: a análise recusa em vez de reportar números de outro modelo
    meta = json.loads(original)
    meta["model_sha256"] = "modelo-novo"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="outro modelo"):
        e1_analysis.analyse(cfg, figures=False)
    # modelo apagado (retreino em andamento): ERRO que oferece as saídas; os outros folds podem ser analisados
    meta_path.unlink()
    with pytest.raises(FileNotFoundError, match="--folds"):
        e1_analysis.analyse(cfg, figures=False)
    summary = e1_analysis.analyse(cfg, folds=[0, 2], figures=False)
    assert summary["hypothesis"]["folds_done"] == [0, 2] and summary["hypothesis"]["partial"] is True
    assert set(summary["training"]) == {"0", "2"}
    meta_path.write_text(original, encoding="utf-8")
    # pares de teste que não são os indivíduos de teste do fold: recusados
    name = layout.thousand_pairset_name("test", 0)
    score, meta = common.load_scores(common.scores_file(cfg, 0, SYSTEM_A, name))
    other = layout.load_pairs(cfg, layout.thousand_pairset_name("test", 1))
    from irisauth.experiments.e1_run import check_test_pairset

    with pytest.raises(RuntimeError, match="fold"):
        check_test_pairset(cfg, 0, other)
    prov = e1_analysis.analyse(cfg, figures=False)["per_fold"]["0"]["thousand"]["systems"][SYSTEM_A]["provenance"]
    assert prov["model_sha256"] == layout.file_sha256(layout.e1_dir(cfg, 0) / "model.keras")
    assert len(prov["scores_sha256"]) == 64 and len(prov["pairs_sha256"]) == 64


# ----------------------------------------------------------------------------
# F16: sensibilidades definidas antes dos escores de teste
# ----------------------------------------------------------------------------

def test_frame_gap_sensitivity(good):
    cfg, summary = good
    for fold in FOLDS:
        pairs = layout.load_pairs(cfg, layout.thousand_pairset_name("test", fold))
        gaps = e1_analysis.frame_gaps(pairs)
        assert np.all(gaps[pairs.label == 0] == -1) and np.all(gaps[pairs.label == 1] >= 1)
        counts = summary["per_fold"][str(fold)]["thousand"]["sensitivity_counts"]
        # 4 quadros por classe: 6 pares genuínos por classe, 3 adjacentes (0-1, 1-2, 2-3) e 3 não adjacentes
        assert counts["frame_gap_adjacent_n_genuine"] == int(np.sum(gaps == 1)) == N_TEST * 2 * 3
        assert counts["frame_gap_non_adjacent_n_genuine"] == int(np.sum(gaps >= 2)) == N_TEST * 2 * 3
        boot = summary["per_fold"][str(fold)]["thousand"]["bootstrap"]["frame_gap_adjacent"]
        assert boot["meta"]["n_genuine_used"] == N_TEST * 2 * 3 and boot["meta"]["n_impostor_used"] == pairs.n_impostor
    sens = summary["hypothesis"]["sensitivity"]
    for key in ("frame_gap_adjacent", "frame_gap_non_adjacent"):
        assert sens[key]["n_folds"] == 3 and sens[key]["decision"]["verdict"] in (
            "não inferior", "não demonstrada", e1_analysis.INFERIOR_VERDICT)
    assert e1_analysis.frame_index("thousand/000/L/S5000L03") == 3 and e1_analysis.frame_index("interval/x/L/S1001L10") == 10
    weird = SimpleNamespace(name="x", image_ids=np.asarray(["a/b/c/semnumero", "a/b/c/S1L01"]),
                            idx_a=np.asarray([0]), idx_b=np.asarray([1]), label=np.asarray([1]))
    with pytest.raises(ValueError, match="quadro"):
        e1_analysis.frame_gaps(weird)
    assert "adjacentes" in summary["sensitivity_definitions"]["frame_gap"]
    assert "nunca são filtrados" in summary["sensitivity_definitions"]["frame_gap"]


def test_all_epochs_selection_sensitivity(good, profile, tmp_path):
    # no cenário 'good' o aquecimento perde em todos os folds: a sensibilidade coincide com a análise principal
    _, summary = good
    sens = summary["hypothesis"]["sensitivity"]["all_epochs_selection"]
    assert sens["decision"]["estimate"] == pytest.approx(summary["hypothesis"]["primary"]["decision"]["estimate"])
    assert all(summary["per_fold"][str(k)]["thousand"]["sensitivity_counts"]["all_epochs_selection"]["source"]
               == "primary" for k in FOLDS)

    # fold 1: o aquecimento vence e os escores de sensibilidade existem; fold 2: vence, mas os escores faltam
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False)
    for fold in (1, 2):
        write_model(cfg, fold, warmup_best_val_eer=0.01)
    name = layout.thousand_pairset_name("test", 1)
    pairs = layout.load_pairs(cfg, name)
    worse = simulate(pairs, 1.0, np.random.default_rng(5))
    write_scores(cfg, 1, all_epochs_system(cfg), pairs, worse,
                 primary_model_sha256=layout.file_sha256(layout.e1_dir(cfg, 1) / "model.keras"))
    summary = e1_analysis.analyse(cfg, figures=False)
    entry = summary["hypothesis"]["sensitivity"]["all_epochs_selection"]
    assert entry["folds"] == [0, 1] and entry["incomplete"] is True
    assert entry["decision"]["estimate"] != pytest.approx(summary["hypothesis"]["primary"]["decision"]["estimate"])
    assert any("Fold 3" in w and "score_a_all_epochs" in w for w in summary["warnings"])
    assert "[incompleta]" in (common.e1_results_dir(cfg) / "tabelas" / "tab_e1_sensibilidade.md").read_text(
        encoding="utf-8")
    # a decisão principal não muda com a sensibilidade
    assert summary["hypothesis"]["primary"]["decision"]["non_inferior"] is True


# ----------------------------------------------------------------------------
# F21: as duas convenções de limiar em FMR alvo escolhem o mesmo ponto de operação
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("n_impostor,target", [(2000, 0.01), (1000, 0.001), (777, 0.01), (50, 0.0)])
def test_fmr_threshold_conventions_pick_the_same_operating_point(n_impostor, target):
    from irisauth.models.scoring import impostor_threshold_at_fmr, rates_at_threshold

    rng = np.random.default_rng(n_impostor)
    impostor = np.round(rng.normal(0.0, 0.1, n_impostor), 3).astype(np.float32)   # empates de propósito
    genuine = np.round(rng.normal(0.4, 0.1, 300), 3).astype(np.float32)
    impostor[:5] = np.nan
    genuine[:3] = np.nan
    t_train = impostor_threshold_at_fmr(impostor, target)
    point = biometric.threshold_at_fmr(genuine, impostor, target, "reject")
    assert t_train <= point["threshold"]
    # mesmo ponto de operação: FMR e FNMR iguais (regra escore >= limiar, NaN = rejeição)
    rates_train = rates_at_threshold(genuine, impostor, t_train)
    rates_metrics = rates_at_threshold(genuine, impostor, point["threshold"])
    assert rates_train["fmr"] == pytest.approx(rates_metrics["fmr"]) == pytest.approx(point["fmr"])
    assert rates_train["fnmr"] == pytest.approx(rates_metrics["fnmr"]) == pytest.approx(point["fnmr"])
    # nenhum escore observado fica entre os dois limiares (só o valor numérico difere)
    observed = np.concatenate([genuine, impostor])
    observed = observed[np.isfinite(observed)]
    assert not np.any((observed >= t_train) & (observed < point["threshold"]))
    assert "mesmo ponto de operação" in e1_analysis.FMR_THRESHOLD_CONVENTIONS.replace("MESMO", "mesmo")


# ----------------------------------------------------------------------------
# Caso 2: a não inferioridade NÃO vale (A pior que B) e outras decisões
# ----------------------------------------------------------------------------

def test_noninferiority_not_shown_when_a_is_worse(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=2.0, b_dprime=4.0, latency=False)
    summary = e1_analysis.analyse(cfg, figures=False)
    hyp = summary["hypothesis"]
    decision = hyp["primary"]["decision"]
    assert decision["non_inferior"] is False and decision["superior"] is False
    # o IC inteiro acima de δ: o rótulo reflete o indicador "inferior" (a decisão não muda)
    assert decision["inferior"] is True and decision["verdict"] == e1_analysis.INFERIOR_VERDICT
    assert decision["ci_low_pp"] > hyp["delta_pp"]
    assert hyp["n_folds_non_inferior"] == 0
    assert "H0 não rejeitada" in hyp["conclusion"]
    assert summary["latency"]["available"] is False
    out = common.e1_results_dir(cfg)
    assert not (out / "csv" / "wilcoxon_latencia.csv").exists()
    assert not (out / "tabelas" / "tab_e1_latencia.md").exists()
    table = (out / "tabelas" / "tab_e1_nao_inferioridade.md").read_text(encoding="utf-8")
    assert "A inferior a B por mais que δ" in table and "não demonstrada" not in table
    for e in hyp["per_fold"]:
        d = e["decision"]
        assert d["verdict"] == (e1_analysis.INFERIOR_VERDICT if d["inferior"] else "não demonstrada")
    assert not list((out / "figuras").iterdir())


def test_identical_systems_are_non_inferior_but_not_superior(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=3.0, b_dprime=3.0, identical=True, latency=False)
    summary = e1_analysis.analyse(cfg, figures=False)
    decision = summary["hypothesis"]["primary"]["decision"]
    assert decision["estimate"] == 0.0 and decision["ci_low"] == 0.0 and decision["ci_high"] == 0.0
    assert decision["non_inferior"] is True and decision["superior"] is False and decision["inferior"] is False
    # sem comparações impossíveis: nenhuma ressalva de política de NaN e nenhuma leitura de piso
    hyp = summary["hypothesis"]
    assert hyp["impossible_comparisons"]["any"] is False and hyp["policy_dependence"] is None
    assert len(summary["caveats"]) == 3 and hyp["readings"]["superiority"] is None
    assert "pares em comum leva à mesma decisão" in hyp["conclusion"]


def test_margin_changes_the_decision(profile, tmp_path):
    """Mesmo dado, margens diferentes: com δ enorme vale; com δ minúsculo e A pior, não vale."""
    cfg = build_e1(profile, tmp_path / "a", a_dprime=2.0, b_dprime=4.0, latency=False, e1={"delta_eer_pp": 60.0})
    assert e1_analysis.analyse(cfg, figures=False)["hypothesis"]["primary"]["decision"]["non_inferior"] is True
    cfg = build_e1(profile, tmp_path / "b", a_dprime=2.0, b_dprime=4.0, latency=False, e1={"delta_eer_pp": 0.5})
    assert e1_analysis.analyse(cfg, figures=False)["hypothesis"]["primary"]["decision"]["non_inferior"] is False


def test_joint_mode_can_be_the_primary_rule(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False, e1={"aggregate_mode": "joint"})
    hyp = e1_analysis.analyse(cfg, figures=False)["hypothesis"]
    assert hyp["primary"]["analysis"] == "joint" and "aggregate_independent" in hyp["sensitivity"]
    assert "união dos blocos de teste" in hyp["rule"]
    # os blocos de teste dos folds são disjuntos: a união tem 3 x 8 indivíduos
    assert hyp["union_subjects_joint"] == 3 * N_TEST


# ----------------------------------------------------------------------------
# Folds parciais, perfis e erros
# ----------------------------------------------------------------------------

def test_partial_folds(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, folds_with_scores=(0, 2), latency=False)
    assert e1_analysis.available_folds(cfg)["thousand"] == [0, 2]
    summary = e1_analysis.analyse(cfg, figures=False)
    hyp = summary["hypothesis"]
    assert hyp["folds_done"] == [0, 2] and hyp["partial"] is True
    assert hyp["primary"]["n_folds"] == 2 and "RESULTADO PARCIAL (2 de 3" in hyp["conclusion"]
    assert [e["fold"] for e in hyp["per_fold"]] == [0, 2] and [e["label"] for e in hyp["per_fold"]] == ["Fold 1", "Fold 3"]
    assert "ANÁLISE PARCIAL" in (common.e1_results_dir(cfg) / "tabelas" / "tab_e1_nao_inferioridade.md").read_text(
        encoding="utf-8")
    # a semente de bootstrap de um fold não depende de quais outros já terminaram
    full = e1_analysis.analyse(build_e1(profile, tmp_path / "todos", a_dprime=4.0, b_dprime=2.0, latency=False),
                               figures=False)
    by_fold = {e["fold"]: e["bootstrap_seed"] for e in full["hypothesis"]["per_fold"]}
    assert {e["fold"]: e["bootstrap_seed"] for e in hyp["per_fold"]} == {0: by_fold[0], 2: by_fold[2]}
    # restrição explícita a um fold
    one = e1_analysis.analyse(cfg, folds=[2], figures=False)
    assert one["hypothesis"]["folds_done"] == [2] and one["hypothesis"]["primary"]["n_folds"] == 1
    assert one["hypothesis"]["fold0"] is None
    with pytest.raises(ValueError, match="fold"):
        e1_analysis.analyse(cfg, folds=[11])            # a semente do fold 0 não é um fold
    with pytest.raises(ValueError, match="fold"):
        e1_analysis.analyse(cfg, folds=[3])             # fora de range(n_folds)


def test_no_completed_fold(profile, tmp_path, capsys):
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, folds_with_scores=(), latency=False)
    with pytest.raises(FileNotFoundError, match="nenhum fold concluído"):
        e1_analysis.analyse(cfg)
    assert e1_analysis.main(["--config", str(cfg.config_path)]) == 1
    assert "ERRO" in capsys.readouterr().err


def test_never_mixes_profiles(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False)
    # escores do sistema A gravados por OUTRO perfil no mesmo lugar
    name = layout.thousand_pairset_name("test", 0)
    pairs = layout.load_pairs(cfg, name)
    score, _ = common.load_scores(common.scores_file(cfg, 0, SYSTEM_A, name))
    write_scores(cfg, 0, SYSTEM_A, pairs, score, profile="full")
    with pytest.raises(common.ProfileMismatchError):
        e1_analysis.analyse(cfg, figures=False)
    # escores do sistema B calculados com iris codes de outro diretório de artefatos
    write_scores(cfg, 0, SYSTEM_A, pairs, score)
    score_b, meta = common.load_scores(common.scores_file(cfg, 0, SYSTEM_B, name))
    meta["codes_file"] = str(tmp_path / "outro" / "artifacts" / "openiris" / "thousand" / "codes.npz")
    common.save_scores(common.scores_file(cfg, 0, SYSTEM_B, name), score_b, meta)
    with pytest.raises(common.ProfileMismatchError, match="outro diretório de artefatos"):
        e1_analysis.analyse(cfg, figures=False)


def test_stale_scores_are_refused(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False)
    name = layout.thousand_pairset_name("test", 1)
    score, meta = common.load_scores(common.scores_file(cfg, 1, SYSTEM_A, name))
    meta["pairs_sha256"] = "0" * 64
    common.save_scores(common.scores_file(cfg, 1, SYSTEM_A, name), score, meta)
    with pytest.raises(RuntimeError, match="outra versão do conjunto de pares"):
        e1_analysis.analyse(cfg, figures=False)
    common.save_scores(common.scores_file(cfg, 1, SYSTEM_A, name), score[:-1], dict(meta, pairs_sha256=None))
    with pytest.raises(RuntimeError, match="escores para"):
        e1_analysis.analyse(cfg, figures=False)


def test_stale_embeddings_and_codes(profile, tmp_path):
    from irisauth.baseline.codes import codes_file

    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False)
    # iris codes mínimos e válidos do "Thousand": servem para o tamanho do template e para a conferência
    codes = codes_file(cfg, "thousand", SYSTEM_B)
    codes.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        codes, image_ids=np.asarray(["thousand/000/L/a", "thousand/000/L/b"]), ok=np.asarray([True, False]),
        iris_codes=np.zeros((2, 2048), np.uint8), mask_codes=np.zeros((2, 2048), np.uint8),
        code_shape=np.asarray([16, 256, 2, 2], np.int32), error=np.asarray(["", "x"]),
        extract_ms=np.asarray([1.0, 2.0], np.float32), meta=np.asarray(json.dumps({"limit": None})),
    )
    emb = layout.embeddings_path(cfg, 0, "thousand")
    emb.write_bytes(b"embeddings-fabricados")
    name = layout.thousand_pairset_name("test", 0)

    def set_meta(system, **changes):
        path = common.scores_file(cfg, 0, system, name)
        score, meta = common.load_scores(path)
        common.save_scores(path, score, dict(meta, **changes))

    set_meta(SYSTEM_A, embeddings_sha256=layout.file_sha256(emb))
    set_meta(SYSTEM_B, codes_sha256=layout.file_sha256(codes), codes_file=str(codes))
    summary = e1_analysis.analyse(cfg, figures=False)
    assert summary["template"][SYSTEM_B]["bytes"] == 4096 and summary["template"]["ratio_b_over_a"] == 8.0

    emb.write_bytes(b"embeddings-refeitos")
    with pytest.raises(RuntimeError, match="outra versão dos embeddings"):
        e1_analysis.analyse(cfg, figures=False)
    set_meta(SYSTEM_A, embeddings_sha256=layout.file_sha256(emb))
    set_meta(SYSTEM_B, codes_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="outra versão dos iris codes"):
        e1_analysis.analyse(cfg, figures=False)


def test_latency_must_use_the_same_verifications(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False)
    write_latency(cfg, 0, np.random.default_rng(1), shuffle_b=True)
    with pytest.raises(RuntimeError, match="mesmas"):
        e1_analysis.analyse(cfg, figures=False)


def test_full_profile_has_no_smoke_warning(profile, tmp_path, monkeypatch):
    """Perfil de resultado (simulado): tabelas sem o aviso de fumaça, mas com as ressalvas obrigatórias."""
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False)
    monkeypatch.setattr(common, "profile_info", lambda cfg_: {
        "profile": "full", "synthetic": False, "is_result": True, "warning": "", "caption_suffix": "",
        "figure_tag": ""})
    summary = e1_analysis.analyse(cfg, n_boot=60, figures=False)
    assert summary["aviso"] == "" and summary["is_experimental_result"] is True
    assert summary["settings"]["n_boot_used"] == 60
    out = common.e1_results_dir(cfg)
    md = (out / "tabelas" / "tab_e1_desempenho.md").read_text(encoding="utf-8")
    tex = (out / "tabelas" / "tab_e1_desempenho.tex").read_text(encoding="utf-8")
    assert "FUMAÇA" not in md and "ATENCAO" not in tex and "descritivos" in md
    report = (out / "e1_relatorio.md").read_text(encoding="utf-8")
    assert "DADOS SINTÉTICOS" not in report and "Ressalvas obrigatórias" in report


def test_cli(profile, tmp_path, capsys):
    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, latency=False)
    assert e1_analysis.main(["--config", str(cfg.config_path), "--n-boot", "50", "--no-figures", "--folds", "0",
                             "1"]) == 0
    out = capsys.readouterr().out
    assert "Decisão:" in out and "ATENÇÃO" in out and "p.p." in out and "Folds: [0, 1]" in out
    assert (common.e1_results_dir(cfg) / "e1_analysis.log").is_file()
    with pytest.raises(SystemExit):
        e1_analysis.main(["--config", str(cfg.config_path), "--seeds", "11"])


# ----------------------------------------------------------------------------
# ROC, AUC e FAR/FRR (spec_ml_adicoes, seção 3)
# ----------------------------------------------------------------------------

def test_auc_per_fold_and_aggregate(good):
    cfg, summary = good
    block = summary["auc"]["datasets"]
    assert set(block) == {"thousand", "interval", "lamp"} and "descritiva" in summary["auc"]["status"]
    assert block["thousand"]["bootstrap_analysis"] == "independent" and block["lamp"]["bootstrap_analysis"] == "joint"
    for dataset in ("thousand", "interval", "lamp"):
        per_fold = block[dataset]["per_fold"]
        for fold in FOLDS:
            name = layout.thousand_pairset_name("test", fold) if dataset == "thousand" else f"{dataset}_all"
            pairs = layout.load_pairs(cfg, name)
            expected = {}
            for system in (SYSTEM_A, SYSTEM_B):
                score, _ = common.load_scores(common.scores_file(cfg, fold, system, name))
                genuine, impostor = biometric.split_scores(score, pairs.label)
                expected[system] = biometric.auc(genuine, impostor, "reject")
                metrics = summary["per_fold"][str(fold)][dataset]["systems"][system]["metrics"]
                assert metrics["reject"]["auc"] == pytest.approx(expected[system])
                assert metrics["omit"]["auc"] == pytest.approx(biometric.auc(genuine, impostor, "omit"))
            entry = per_fold[str(fold)]
            assert entry["a"] == pytest.approx(expected[SYSTEM_A]) and entry["b"] == pytest.approx(expected[SYSTEM_B])
            assert entry["diff"] == pytest.approx(expected[SYSTEM_A] - expected[SYSTEM_B])
            assert entry["diff_ci"][0] <= entry["diff"] <= entry["diff_ci"][1]
        agg = block[dataset]["aggregate"]
        assert agg["folds"] == list(FOLDS)
        assert agg["a"]["estimate"] == pytest.approx(np.mean([per_fold[str(k)]["a"] for k in FOLDS]))
        for group in ("a", "b", "diff"):
            assert agg[group]["ci_low"] <= agg[group]["estimate"] <= agg[group]["ci_high"]
    # A (d' = 4) separa melhor que B (d' = 2 e 10% de falhas): AUC maior, diferença positiva
    assert block["thousand"]["aggregate"]["diff"]["ci_low"] > 0
    # a AUC entra no bootstrap principal e no conjunto, não nas sensibilidades; a decisão continua sendo a do EER
    boot = summary["per_fold"]["0"]["thousand"]["bootstrap"]
    assert "auc" in boot["independent"]["diff"] and "auc" in boot["joint"]["diff"]
    assert "auc" not in boot["common"]["diff"] and summary["hypothesis"]["primary"]["decision"]["metric"] == "eer"
    out = common.e1_results_dir(cfg)
    rows = read_csv(out / "csv" / "auc.csv")
    assert {r["scope"] for r in rows} == {"fold0", "fold1", "fold2", "aggregate"} and len(rows) == 3 * 4 * 3
    table = (out / "tabelas" / "tab_e1_auc.md").read_text(encoding="utf-8")
    assert "A − B" in table and "Mann-Whitney" in table and "não entra na decisão" in table


def test_tables_name_far_and_frr_with_the_fixed_note(good):
    cfg, summary = good
    out = common.e1_results_dir(cfg)
    for name in ("tab_e1_desempenho", "tab_e1_desempenho_alt", "tab_e1_entre_sensores"):
        md = (out / "tabelas" / f"{name}.md").read_text(encoding="utf-8")
        assert "FNMR (FRR) em FMR (FAR) = 1%" in md and "FNMR (FRR) em FMR (FAR) = 0,1%" in md, name
        assert e1_analysis.FAR_FRR_NOTE in md, name
    md = (out / "tabelas" / "tab_e1_desempenho.md").read_text(encoding="utf-8")
    header = md.splitlines()[2]
    assert "| AUC |" in header and "FTE/FTA" in header
    assert "FTE/FTA" in (out / "tabelas" / "tab_e1_falhas_extracao.md").read_text(encoding="utf-8")
    tex = (out / "tabelas" / "tab_e1_desempenho.tex").read_text(encoding="utf-8")
    assert "FNMR (FRR) em FMR (FAR) = 1\\%" in tex
    assert summary["far_frr_note"] == e1_analysis.FAR_FRR_NOTE
    assert any("'omit'" in text and "decisão de protocolo" in text for text in summary["decisions_to_validate"])
    report = (out / "e1_relatorio.md").read_text(encoding="utf-8")
    assert "## ROC, AUC e FAR/FRR (descritivos)" in report and "AUC média dos folds em Thousand (teste)" in report
    assert e1_analysis.rate_label("fnmr@fmr=0.001") == "FNMR (FRR) em FMR (FAR) = 0,1%"
    assert e1_analysis.rate_label("auc") == "AUC" and e1_analysis.rate_label("eer") == "EER"


# ----------------------------------------------------------------------------
# Variantes do sistema A: seções EXPLORATÓRIAS (spec_ml_adicoes, seções 1 e 2)
# ----------------------------------------------------------------------------

def write_variant(cfg, name: str, changes: dict | None = None) -> object:
    """``<dir da configuração>/variants/<nome>.yaml`` sobre a configuração do teste (como configs/variants/)."""
    from irisauth.models.variants import load_variant_config

    root = Path(cfg.config_path).parent / "variants"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}.yaml"
    data = {"_base_": f"../{Path(cfg.config_path).name}", "variant": name,
            **(changes if changes is not None else {"arcface": {"margin": 0.0}})}
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_variant_config(path)


def build_variant(cfg, name: str, dprime: float, folds_thousand=FOLDS, folds_cross=FOLDS, changes=None):
    """Modelos (impressão digital real da variante) e escores fabricados de uma variante."""
    vcfg = write_variant(cfg, name, changes)
    rng = np.random.default_rng(77)
    for fold in sorted(set(folds_thousand) | set(folds_cross)):
        write_model(vcfg, fold, backbone="resnet50", pretrained_weights={"weights": "imagenet"}, model_parameters=1000)
        sha = layout.file_sha256(layout.e1_dir(vcfg, fold) / "model.keras")
        names = ([layout.thousand_pairset_name("test", fold)] if fold in folds_thousand else []) + (
            ["interval_all", "lamp_all"] if fold in folds_cross else [])
        for pairset in names:
            pairs = layout.load_pairs(cfg, pairset)
            write_scores(vcfg, fold, name, pairs, simulate(pairs, dprime, rng), model_sha256=sha, template_bytes=512)
    return vcfg


def test_variants_are_exploratory_and_do_not_change_the_decision(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=3.0, b_dprime=2.5, latency=False)
    before = e1_analysis.analyse(cfg, figures=False)
    assert before["exploratory"]["variants"] == {} and before["exploratory"]["not_analysed"] == {}
    vcfg = build_variant(cfg, "resnet50", dprime=4.5, folds_thousand=(0, 1), folds_cross=(0,))
    # a variante sem fold do Thousand e um marcador sem arquivo de configuração ficam fora, com motivo
    write_variant(cfg, "sem_escores", {"train": {"augment": {"enabled": False}}})
    marker = Path(cfg.paths.results) / "e1_variantes" / "fantasma" / "VARIANTE.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"variant": "fantasma", "variant_config": str(tmp_path / "nao_existe.yaml")}))
    after = e1_analysis.analyse(cfg)
    # decisão principal idêntica, com ou sem variantes
    assert json.dumps(after["hypothesis"], sort_keys=True, default=str) == json.dumps(
        before["hypothesis"], sort_keys=True, default=str)
    section = after["exploratory"]
    assert section["exploratory"] is True and "EXPLORATÓRIO" in section["note"]
    assert set(section["not_analysed"]) == {"sem_escores", "fantasma"}
    item = section["variants"]["resnet50"]
    assert item["exploratory"] is True and item["partial"] is True
    assert item["folds"] == {"thousand": [0, 1], "interval": [0], "lamp": [0]} and item["excluded"] == []
    assert not any(key.startswith("_") for key in item)
    # diferenças pareadas variante − A e variante − B, mesmas multiplicidades da análise principal
    for fold in (0, 1):
        name = layout.thousand_pairset_name("test", fold)
        pairs = layout.load_pairs(cfg, name)
        eer = {}
        for system, c in ((SYSTEM_A, cfg), (SYSTEM_B, cfg), ("resnet50", vcfg)):
            score, _ = common.load_scores(common.scores_file(c, fold, system, name))
            eer[system] = biometric.eer(*biometric.split_scores(score, pairs.label))
        boot = item["per_fold"][str(fold)]["thousand"]["bootstrap"]
        assert boot["vs_cnn"]["diff"]["eer"]["estimate"] == pytest.approx(eer["resnet50"] - eer[SYSTEM_A])
        assert boot["vs_openiris"]["diff"]["eer"]["estimate"] == pytest.approx(eer["resnet50"] - eer[SYSTEM_B])
        assert boot["vs_cnn"]["meta"]["seed"] == after["per_fold"][str(fold)]["thousand"]["bootstrap"][
            "independent"]["meta"]["seed"]
        assert "auc" in boot["vs_cnn"]["diff"] and boot["vs_cnn"]["meta"]["exploratory"] is True
        # as réplicas de A e B reaproveitadas da análise principal = bootstrap pareado direto (mesmas multiplicidades)
        from irisauth.metrics.bootstrap import paired_bootstrap

        score_v, _ = common.load_scores(common.scores_file(vcfg, fold, "resnet50", name))
        score_b, _ = common.load_scores(common.scores_file(cfg, fold, SYSTEM_B, name))
        direct = paired_bootstrap(score_v, score_b, pairs.label, pairs.subj_a, pairs.subj_b, metrics=("eer", "auc"),
                                  n_boot=120, seed=boot["vs_openiris"]["meta"]["seed"], n_subjects=len(pairs.subjects))
        for metric in ("eer", "auc"):
            got = boot["vs_openiris"]["diff"][metric]
            assert (got["ci_low"], got["ci_high"]) == pytest.approx((direct.diff[metric].ci_low,
                                                                    direct.diff[metric].ci_high), abs=1e-12)
    agg = item["aggregates"]["thousand"]["vs_cnn"]
    assert agg["meta"]["folds"] == [0, 1] and agg["groups"]["diff"]["eer"]["ci_high"] < 0   # variante melhor
    assert item["aggregates"]["lamp"]["vs_openiris"]["meta"]["mode"] == "joint"
    assert item["training"]["0"]["backbone"] == "resnet50" and item["model"]["parameters"] == 1000
    assert item["stability"]["thousand"]["reject"]["auc"]["n"] == 2
    assert "eer" in item["cross_sensor_delta"]["interval"]
    # saídas exploratórias: CSV, tabelas, figuras e relatório, sempre rotuladas
    out = common.e1_results_dir(cfg)
    rows = read_csv(out / "csv" / "exploratorio_variantes_metricas.csv")
    assert {r["variant"] for r in rows} == {"resnet50"} and {r["exploratory"] for r in rows} == {"true"}
    assert (out / "csv" / "exploratorio_variantes_bootstrap.csv").is_file()
    for name in ("tab_e1_exploratorio_variantes_desempenho", "tab_e1_exploratorio_variantes_diferencas",
                 "tab_e1_exploratorio_variantes_treino"):
        md = (out / "tabelas" / f"{name}.md").read_text(encoding="utf-8")
        assert md.startswith("**E1 (EXPLORATÓRIO)") and "Variante resnet50 (exploratória)" in md, name
        assert "altera a decisão principal" in md and "NÃO É RESULTADO EXPERIMENTAL" in md
    diffs = (out / "tabelas" / "tab_e1_exploratorio_variantes_diferencas.md").read_text(encoding="utf-8")
    assert "variante − A (CNN)" in diffs and "variante − B (open-iris)" in diffs and "Δ AUC" in diffs
    for name in ("fig_e1_exploratorio_resnet50_det_thousand_fold1", "fig_e1_exploratorio_resnet50_roc_thousand_fold0",
                 "fig_e1_exploratorio_resnet50_roc_lamp_media", "fig_e1_exploratorio_resnet50_roc_thousand_media_linear"):
        assert (out / "figuras" / f"{name}.png").is_file(), name
    report = (out / "e1_relatorio.md").read_text(encoding="utf-8")
    head, _, tail = report.partition("## Seções exploratórias: variantes do sistema A (não alteram a decisão principal)")
    assert tail and "tab_e1_exploratorio" not in head and "**E1 (EXPLORATÓRIO)" in tail
    assert "`fantasma`: fora da análise" in tail and "(**parcial**)" in tail
    saved = json.loads((out / "e1_summary.json").read_text(encoding="utf-8"))
    assert saved["exploratory"]["variants"]["resnet50"]["exploratory"] is True


def test_variant_with_a_stale_model_is_excluded_not_fatal(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=3.0, b_dprime=2.5, latency=False)
    vcfg = build_variant(cfg, "resnet50", dprime=4.0, folds_cross=())
    write_model(vcfg, 2, model_sha256="1" * 64)                                   # fold 2 retreinado: escores velhos
    write_model(vcfg, 1, fingerprint="0" * 64)                                     # modelo de outra configuração
    summary = e1_analysis.analyse(cfg, figures=False)
    item = summary["exploratory"]["variants"]["resnet50"]
    assert item["folds"]["thousand"] == [0]
    reasons = {e["fold"]: e["reason"] for e in item["excluded"]}
    assert set(reasons) == {1, 2} and "outro modelo" in reasons[2]
    assert summary["hypothesis"]["primary"]["folds"] == list(FOLDS)


def test_variant_config_is_redirected_to_the_profile(profile, tmp_path, capsys):
    cfg = build_e1(profile, tmp_path, a_dprime=3.0, b_dprime=2.5, latency=False)
    vcfg = build_variant(cfg, "resnet50", dprime=4.0, folds_thousand=(0,), folds_cross=())
    found = e1_analysis.discover_variants(cfg)
    assert set(found) == {"resnet50"} and found["resnet50"]["error"] is None
    with pytest.raises(ValueError, match="PERFIL"):
        e1_analysis.analyse(vcfg)
    assert e1_analysis.main(["--config", str(vcfg.config_path), "--n-boot", "40", "--no-figures"]) == 0
    assert "Decisão:" in capsys.readouterr().out
    summary = json.loads((common.e1_results_dir(cfg) / "e1_summary.json").read_text(encoding="utf-8"))
    assert summary["variant"] is None and summary["exploratory"]["variants"]["resnet50"]["folds"]["thousand"] == [0]
    assert not (Path(cfg.paths.results) / "e1_variantes" / "resnet50" / "e1_summary.json").exists()


def test_vertical_average_stops_at_the_reachable_fmr():
    rng = np.random.default_rng(0)
    genuine, impostor = rng.normal(2.0, 1.0, 300), rng.normal(0.0, 1.0, 900)
    full = biometric.roc_at_fmr(genuine, impostor, e1_analysis.ROC_FMR_GRID)
    impostor_nan = impostor.copy()
    impostor_nan[:300] = np.nan          # 1/3 dos impostores sem comparação: FMR máxima = 2/3 em 'reject'
    partial = biometric.roc_at_fmr(genuine, impostor_nan, e1_analysis.ROC_FMR_GRID)
    avg = e1_analysis._vertical_average([full, partial])
    assert avg["n_folds"] == 2 and avg["max_fmr_reached"] == pytest.approx(2 / 3)
    assert avg["fmr"].max() <= 2 / 3 and avg["fmr"].min() == 0.0
    k = np.searchsorted(e1_analysis.ROC_FMR_GRID, avg["fmr"])
    np.testing.assert_allclose(avg["tmr"], (full["tmr"][k] + partial["tmr"][k]) / 2)
    assert e1_analysis._vertical_average([full])["fmr"].max() == 1.0
    assert e1_analysis._vertical_average([None]) is None


# ----------------------------------------------------------------------------
# Rótulos e leituras do relatório (parecer de conferência de 17/11/2026): só texto, nenhuma decisão muda
# ----------------------------------------------------------------------------

def test_verdict_label_reflects_the_three_flags():
    label = e1_analysis.verdict_label
    assert label({"ci_high": float("nan"), "non_inferior": False, "inferior": False}) == "inconclusivo"
    assert label({"ci_high": 0.005, "non_inferior": True, "inferior": False}) == "não inferior"
    assert label({"ci_high": 0.02, "non_inferior": False, "inferior": True}) == "A inferior a B por mais que δ"
    assert label({"ci_high": 0.02, "non_inferior": False, "inferior": False}) == "não demonstrada"
    assert e1_analysis.INFERIOR_VERDICT == "A inferior a B por mais que δ"


def test_caveat_overlap_ranges_collapse_when_the_extremes_coincide():
    overlaps = {"n_pairs_of_folds": 10, "shared_development_min": 600, "shared_development_max": 600,
                "n_development": [800], "shared_development_fraction": 0.75, "shared_train_min": 479,
                "shared_train_max": 499, "n_train": [720]}
    text = e1_analysis.mandatory_caveats(overlaps, 5)[0]
    assert "compartilham 600 dos 800 indivíduos de desenvolvimento (75%)" in text
    assert "600 a 600" not in text and "479 a 499 dos 720 indivíduos de treino" in text


def test_impossible_comparison_share_matches_the_operating_point():
    # 10 genuínos, 2 sem escore; impostores bem separados: com 'reject' a FNMR no ponto de EER é o piso 2/10
    genuine = np.array([np.nan, np.nan, *np.linspace(0.8, 0.9, 8)])
    impostor = np.linspace(0.0, 0.3, 50)
    score = np.concatenate([genuine, impostor]).astype(np.float32)
    label = np.concatenate([np.ones(10, np.int8), np.zeros(50, np.int8)])
    evaluation = common.evaluate_scores(score, label)
    share = e1_analysis.impossible_comparison_share(evaluation, "reject")
    assert share["rate_genuine_not_compared"] == pytest.approx(0.2)
    assert share["fnmr_at_eer_threshold"] == pytest.approx(0.2) and share["share_of_fnmr"] == pytest.approx(1.0)
    assert share["score_error_fnmr"] == pytest.approx(0.0)
    omit = e1_analysis.impossible_comparison_share(evaluation, "omit")
    assert omit["impossible_fnmr"] == 0.0 and omit["share_of_fnmr"] in (None, 0.0)


@pytest.fixture(scope="module")
def fte(profile, tmp_path_factory):
    """Cenário do E1 real: B compara melhor, mas falha muito na extração no Thousand e pouco no Interval.

    Com 'reject' A é não inferior e superior; nos pares em comum A é inferior a B por mais que δ.
    """
    cfg = build_e1(profile, tmp_path_factory.mktemp("e1_fte"), a_dprime=2.5, b_dprime=8.0,
                   b_fail_by_dataset={"thousand": 0.15, "interval": 0.02, "lamp": 0.05})
    return cfg, e1_analysis.analyse(cfg, figures=False)


def test_fte_scenario_keeps_the_decision_and_labels_the_adverse_sensitivity(fte):
    cfg, summary = fte
    hyp = summary["hypothesis"]
    primary = hyp["primary"]["decision"]
    assert primary["non_inferior"] is True and primary["superior"] is True and primary["verdict"] == "não inferior"
    assert hyp["nan_policy"] == "reject" and "H0 rejeitada" in hyp["conclusion"]
    common_pairs = hyp["sensitivity"]["common_pairs"]["decision"]
    assert common_pairs["inferior"] is True and common_pairs["verdict"] == e1_analysis.INFERIOR_VERDICT
    # a sensibilidade adversa está ao lado da decisão (conclusão e parágrafo da decisão)
    assert "pares em comum leva a decisão DIFERENTE (A − B = " in hyp["conclusion"]
    assert hyp["conclusion"].endswith("A inferior a B por mais que δ (nos pares comparáveis por B).")
    readings = hyp["readings"]
    assert readings["common_pairs_agrees"] is False and "(ADVERSA)" in readings["common_pairs"]
    assert "seção 15, item 3" in readings["common_pairs"]
    # contagens por fold: a de 'reject' e a dos pares em comum
    assert hyp["n_folds_non_inferior"] == 3 and hyp["n_folds_common_pairs_non_inferior"] == 0
    assert hyp["n_folds_common_pairs_inferior"] == sum(
        1 for e in hyp["per_fold"] if e["common_pairs"]["decision"]["inferior"])
    ni = read_csv(common.e1_results_dir(cfg) / "csv" / "nao_inferioridade.csv")
    for row in ni:
        expected = e1_analysis.INFERIOR_VERDICT if row["inferior"] == "true" else (
            "não inferior" if row["non_inferior"] == "true" else "não demonstrada")
        assert row["verdict"] == expected, row


def test_fte_scenario_superiority_is_qualified_by_the_impossible_comparisons(fte):
    cfg, summary = fte
    hyp = summary["hypothesis"]
    shares = []
    for fold in FOLDS:
        name = layout.thousand_pairset_name("test", fold)
        pairs = layout.load_pairs(cfg, name)
        score, _ = common.load_scores(common.scores_file(cfg, fold, SYSTEM_B, name))
        genuine, impostor = biometric.split_scores(score, pairs.label)
        details = biometric.eer_details(genuine, impostor, "reject")
        rate = np.isnan(genuine).mean()
        got = hyp["impossible_comparisons"]["per_fold"][str(fold)][SYSTEM_B]
        assert got["rate_genuine_not_compared"] == pytest.approx(rate)
        assert got["share_of_fnmr"] == pytest.approx(rate / details["fnmr_at_threshold"])
        assert got["score_error_fnmr"] == pytest.approx(details["fnmr_at_threshold"] - rate)
        assert hyp["impossible_comparisons"]["per_fold"][str(fold)][SYSTEM_A]["share_of_fnmr"] == 0.0
        shares.append(rate / details["fnmr_at_threshold"])
    assert min(shares) > 0.5
    text = hyp["readings"]["superiority"]
    assert "comparações impossíveis" in text and "A superioridade de A nesta leitura" in text
    assert "sobretudo efeito da falha de extração de B" in text and "captura única" in text
    assert f"média {common.fmt_pct(np.mean(shares), 1)}%" in text
    report = (common.e1_results_dir(cfg) / "e1_relatorio.md").read_text(encoding="utf-8")
    decision = report.split("## Decisão", 1)[1].split("## Ressalvas obrigatórias", 1)[0]
    assert text in decision and hyp["readings"]["common_pairs"] in decision
    assert decision.index(hyp["conclusion"]) < decision.index(text)
    assert "Folds individualmente não inferiores (política 'reject'): 3 de 3; nos pares em comum: 0 de 3" in decision


def test_fte_scenario_caveats_tables_and_notes(fte):
    cfg, summary = fte
    caveats = summary["caveats"]
    assert len(caveats) == 3 + 3
    assert "DEPENDE DA POLÍTICA DE NaN" in caveats[3] and "decisões DIFERENTES" in caveats[3]
    assert "'Folds individualmente não inferiores: 3 de 3' vale com 'reject'" in caveats[3]
    assert "nos pares em comum são 0 de 3" in caveats[3]
    assert "PISOS" in caveats[4] and caveats[4].startswith("Com 'reject', a FNMR de B") and "teto" in caveats[4]
    assert e1_analysis.SINGLE_ATTEMPT_NOTE in caveats[5]
    out = common.e1_results_dir(cfg)
    ni = (out / "tabelas" / "tab_e1_nao_inferioridade.md").read_text(encoding="utf-8")
    assert "Média dos folds, pares em comum (A e B nos mesmos pares" in ni and "('omit')" not in ni
    assert "A inferior a B por mais que δ (nos pares comparáveis por B)" in ni and "[sensibilidade ADVERSA]" in ni
    common_md = (out / "tabelas" / "tab_e1_pares_em_comum.md").read_text(encoding="utf-8")
    assert "Fold 3" in common_md and "Genuínos descartados (%)" in common_md and "seção 15, item 3" in common_md
    # tabela 'omit': A e B também no MESMO conjunto de pares (linhas "pares em comum")
    alt = (out / "tabelas" / "tab_e1_desempenho_alt.md").read_text(encoding="utf-8")
    assert "pares de cada sistema" in alt and "NÃO comparam A e B no mesmo conjunto de pares" in alt
    rows = [line for line in alt.splitlines() if "pares em comum (A e B nos mesmos pares)" in line]
    assert len(rows) == 2
    for line, system in zip(rows, ("a", "b")):
        eers = [summary["per_fold"][str(k)]["thousand"]["bootstrap"]["common"][system]["eer"]["estimate"]
                for k in FOLDS]
        cells = [c.strip() for c in line.split("|")]
        assert cells[4] == f"{common.fmt_pct(np.mean(eers))} ± {common.fmt_pct(np.std(eers, ddof=1))}"
    primary = (out / "tabelas" / "tab_e1_desempenho.md").read_text(encoding="utf-8")
    assert "pisos impostos pela falha de extração (FTE)" in primary
    # 'reject' = FRR generalizada só para captura única
    assert e1_analysis.E1_FAR_FRR_NOTE in primary and e1_analysis.FAR_FRR_NOTE in primary
    assert any("captura única" in text for text in summary["decisions_to_validate"])
    assert summary["far_frr_scope_note"] == e1_analysis.SINGLE_ATTEMPT_NOTE


def test_fte_scenario_cross_sensor_reading(fte):
    cfg, summary = fte
    reading = summary["cross_sensor_reading"]
    b = reading["by_system"][SYSTEM_B]["interval"]
    # B falha menos no Interval: EER menor, quase todo de comparações impossíveis
    assert b["eer"]["interval"]["mean"] < b["eer"]["thousand"]["mean"]
    text_b = next(t for t in reading["texts"] if t.startswith("B no Interval"))
    assert "degradação NEGATIVA de B" in text_b and "não mede o comparador" in text_b
    # o limiar de EER do Thousand de B é degenerado (fixado pela falha de extração): a FMR nele fica só no JSON
    assert "limiar de EER do teste do Thousand" not in text_b and b["fmr_at_thousand_eer_threshold"]["n"] == 3
    # A: FMR e FNMR no Interval no limiar de EER do Thousand do mesmo fold, conferidas contra o módulo de métricas
    pairs_th = layout.load_pairs(cfg, layout.thousand_pairset_name("test", 0))
    score_th, _ = common.load_scores(common.scores_file(cfg, 0, SYSTEM_A, pairs_th.name))
    threshold = biometric.eer_details(*biometric.split_scores(score_th, pairs_th.label), "reject")["threshold"]
    pairs = layout.load_pairs(cfg, "interval_all")
    score, _ = common.load_scores(common.scores_file(cfg, 0, SYSTEM_A, "interval_all"))
    genuine, impostor = biometric.split_scores(score, pairs.label)
    fmr, fnmr = biometric.rates_at_threshold(genuine, impostor, threshold, "reject")
    at = summary["per_fold"]["0"]["interval"]["score_distribution"][SYSTEM_A]["at_thousand_eer_threshold"]
    assert at["threshold"] == pytest.approx(threshold) and at["fmr"] == pytest.approx(fmr)
    assert at["fnmr"] == pytest.approx(fnmr)
    dist = summary["per_fold"]["0"]["interval"]["score_distribution"][SYSTEM_A]
    assert dist["impostor_mean"] == pytest.approx(float(np.mean(impostor)))
    assert "at_thousand_eer_threshold" not in summary["per_fold"]["0"]["thousand"]["score_distribution"][SYSTEM_A]
    text_a = next(t for t in reading["texts"] if t.startswith("A no Interval"))
    assert "limiar de EER do teste do Thousand" in text_a and "escore médio dos impostores" in text_a
    table = (common.e1_results_dir(cfg) / "tabelas" / "tab_e1_entre_sensores.md").read_text(encoding="utf-8")
    assert "degradação NEGATIVA de B" in table
    report = (common.e1_results_dir(cfg) / "e1_relatorio.md").read_text(encoding="utf-8")
    assert "## Leitura da degradação entre sensores (QP5.1, descritiva)" in report


def test_fte_scenario_latency_condition(fte):
    cfg, summary = fte
    text = summary["latency"]["condition"]
    # latências fabricadas: carga 1,0 (A) e 9,0 (B) em 10 CPUs; limite 0,5 x 10 = 5,0
    assert "NÃO foi atendida em sentido estrito" in text and "0,50 × 10 CPUs = 5,0" in text
    assert "de 1,00 a 9,00" in text and "estas implementações nesta máquina" in text
    assert f"até {summary['settings']['latency']['idle_wait_s']} s" in text
    # sem a recomendação circular de repetir a etapa (parecer final de 18/11/2026, seção 3.2)
    assert "--steps latency --force" not in text and "não apenas repetir a etapa" in text
    assert "acima do limite em parte das medições" in text and "começou com a máquina ociosa" not in text
    out = common.e1_results_dir(cfg)
    assert text in (out / "tabelas" / "tab_e1_latencia.md").read_text(encoding="utf-8")
    assert "## Condição da medição de latência" in (out / "e1_relatorio.md").read_text(encoding="utf-8")


def _latency_for_condition(b_first_quarter_ms: float, b_last_quarter_ms: float) -> tuple[dict, dict]:
    """Latência fabricada no formato de ``_latency_analysis``: 3 folds em sequência, o primeiro ocioso."""
    before = {0: (1.6, 1.7), 1: (4.6, 4.9), 2: (4.3, 4.5)}           # (A, B) antes de cada medição
    after_b = {0: 4.6, 1: 5.5, 2: 5.9}
    per_fold_meta = {
        str(fold): {
            f"{SYSTEM_A}_cpu": {"load_average_before": [a, a, a], "load_average_after": [a, a, a], "cpu_count": 10},
            SYSTEM_B: {"load_average_before": [b, b, b], "load_average_after": [after_b[fold]] * 3, "cpu_count": 10,
                       "ort_threads": 0},
        }
        for fold, (a, b) in before.items()
    }
    n = 200
    b_fold0 = np.r_[np.full(n // 4, b_first_quarter_ms), np.full(n // 2, 650.0), np.full(n // 4, b_last_quarter_ms)]
    rows = [{"fold": fold, "k": k, f"{SYSTEM_B}_total_ms": float(b_fold0[k]) if fold == 0 else 800.0,
             f"{SYSTEM_A}_cpu_total_ms": 6.0} for fold in before for k in range(n)]
    descriptive = [{"scope": f"fold{fold}", "subset": "todas", "system": system, "p50": value}
                   for fold, values in {0: (4.57, 682.2), 1: (7.55, 833.3), 2: (6.0, 760.0)}.items()
                   for system, value in zip((f"{SYSTEM_A}_cpu", SYSTEM_B), values)]
    latency = {"available": True, "per_fold_meta": per_fold_meta, "rows": rows, "descriptive": descriptive}
    settings = {"latency": {"max_load_fraction": 0.5, "idle_wait_s": 300, "primary_device": "cpu"}}
    return latency, settings


def test_latency_condition_text_load_from_b_itself_and_drift_within_the_first_fold():
    """Redação do parecer final de 18/11/2026 (seção 5.2): carga vinda da própria medição de B e deriva térmica."""
    latency, settings = _latency_for_condition(568.6, 706.8)
    text = e1_analysis.latency_condition_text(latency, settings)
    assert "começou com a máquina ociosa: carga de 1 minuto de 1,60 a 1,70 antes das medições do Fold 1" in text
    assert "Os 3 folds rodaram em sequência" in text
    assert "threads padrão do onnxruntime" in text and "elevou a carga de 1 minuto para 4,60 a 5,90" in text
    assert "dos Folds 2 a 3 foi de 4,30 a 4,90, resíduo da medição anterior, e não de outro trabalho" in text
    assert "(até 300 s)" in text and "0,50 × 10 CPUs = 5,0, sem controle de temperatura" in text
    assert "Mesmo no Fold 1, que começou ocioso, a mediana de B subiu de cerca de 570 para cerca de 705 ms" in text
    assert "de 4,57 a 7,55 ms para A em 'cpu' e de 682 a 833 ms para B" in text
    assert "estas implementações nesta máquina" in text and "não apenas repetir a etapa" in text
    assert "NÃO foi atendida" not in text and "máquina carregada" not in text
    assert "--force" not in text and "refazer a medição" not in text
    # sem deriva relevante (< 10%) no primeiro fold, a frase da deriva não aparece; os números não mudam
    latency, settings = _latency_for_condition(650.0, 660.0)
    stable = e1_analysis.latency_condition_text(latency, settings)
    assert "a mediana de B subiu" not in stable and "de 682 a 833 ms para B" in stable
    assert e1_analysis.latency_condition_text({"available": False}, settings) is None


def test_resnet50_variant_reading_and_scope_note():
    """Leitura do braço ResNet50 (parecer final de 18/11/2026, seção 5.3): pacote, ganho pequeno e não uniforme."""
    def est(value, low, high):
        return {"estimate": value, "ci_low": low, "ci_high": high}

    folds = [0, 1, 2, 3, 4]
    per_fold = [0.00113, -0.0065, -0.0030, -0.00046, -0.00469]
    item = {"aggregates": {
        "thousand": {f"vs_{SYSTEM_A}": {"meta": {"folds": folds}, "per_repetition": {"diff": {"eer": per_fold}},
                                         "groups": {"diff": {"eer": est(-0.0027, -0.0044, -0.0011),
                                                             "auc": est(0.0002, -0.0001, 0.0006)}}}},
        "interval": {f"vs_{SYSTEM_A}": {"groups": {"diff": {"eer": est(-0.0845, -0.0939, -0.0751)}}}},
        "lamp": {f"vs_{SYSTEM_A}": {"groups": {"diff": {"eer": est(-0.0275, -0.0316, -0.0235)}}}},
    }}
    settings = {"delta_eer_pp": 1.0}
    text = e1_analysis.variant_reading_text("resnet50", item, settings)
    assert "ΔEER médio de -0,27 [-0,44; -0,11] p.p." in text and "pequeno diante de δ = 1,00 p.p." in text
    assert "não é uniforme" in text and "pior em Fold 1 (+0,11 p.p.)" in text and "de -0,65 a -0,05 p.p." in text
    assert "inclui o zero" in text
    assert "maiores: -8,45 [-9,39; -7,51] p.p. no Interval e -2,75 [-3,16; -2,35] p.p. no Lamp" in text
    # ablações e variantes de um fold só não ganham esta leitura
    assert e1_analysis.variant_reading_text("sem_aumento", item, settings) is None
    one = {"aggregates": {"thousand": {f"vs_{SYSTEM_A}": {**item["aggregates"]["thousand"][f"vs_{SYSTEM_A}"],
                                                          "meta": {"folds": [0]},
                                                          "per_repetition": {"diff": {"eer": [0.001]}}}}}}
    assert e1_analysis.variant_reading_text("resnet50", one, settings) is None
    note = e1_analysis.VARIANT_SCOPE_NOTES["resnet50"]
    assert "PACOTE ResNet50 pré-treinada" in note and "não isola o efeito do pré-treino" in note
    assert "fase 2" in note and "modo de TREINO" in note and "lotes de 32 imagens NIR" in note


def test_agreeing_common_pairs_sensitivity_is_not_flagged(good):
    _, summary = good
    hyp = summary["hypothesis"]
    assert hyp["sensitivity"]["common_pairs"]["decision"]["non_inferior"] is True
    assert hyp["readings"]["common_pairs_agrees"] is True and "ADVERSA" not in hyp["readings"]["common_pairs"]
    assert "pares em comum leva à mesma decisão" in hyp["conclusion"]
    assert "As duas leituras levam à mesma decisão" in summary["caveats"][3]


def test_decision_readings_with_an_inconclusive_common_pairs_sensitivity():
    primary = {"non_inferior": True, "superior": True, "inferior": False, "verdict": "não inferior",
               "estimate_pp": -5.0, "ci_low_pp": -6.0, "ci_high_pp": -4.0}
    common_pairs = {"non_inferior": False, "superior": False, "inferior": False, "verdict": "inconclusivo",
                    "estimate_pp": None, "ci_low_pp": None, "ci_high_pp": float("nan")}
    hyp = {"primary": {"decision": primary}, "per_fold": [],
           "sensitivity": {"common_pairs": {"decision": common_pairs, "eer_a_mean": None, "eer_b_mean": None}}}
    readings = e1_analysis.decision_readings(hyp, "reject")
    assert readings["superiority"] is None and readings["common_pairs_agrees"] is None
    assert "inconclusiva" in readings["common_pairs"] and "DIFERENTE" not in readings["conclusion_suffix"]
    dep = {"policy": "reject", "primary": primary, "common": common_pairs, "n_folds": 2, "n_folds_non_inferior": 2,
           "n_folds_common_non_inferior": 0, "n_folds_common_inferior": 0, "floors": []}
    caveats = e1_analysis.mandatory_caveats({"n_pairs_of_folds": 0}, 2, dep)
    assert "inconclusiva" in caveats[3] and "vale com 'reject'" in caveats[3]
    assert e1_analysis.SINGLE_ATTEMPT_NOTE in caveats[4]
