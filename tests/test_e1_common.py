"""Testes das utilidades compartilhadas dos experimentos (irisauth.experiments.common)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.config import load_config
from irisauth.experiments import common
from irisauth.metrics import biometric

REPO_ROOT = Path(__file__).resolve().parents[1]


def _profile(tmp_path: Path, base: str = "smoke", name: str = "p", **sections) -> Path:
    data = {
        "_base_": str(REPO_ROOT / "configs" / f"{base}.yaml"),
        "paths": {key: str(tmp_path / name / key) for key in
                  ("raw", "manifests", "splits", "pairs", "artifacts", "results")},
    }
    data.update(sections)
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_e1_settings_defaults_and_validation(tmp_path):
    cfg = load_config(_profile(tmp_path))
    settings = common.e1_settings(cfg)
    assert settings["delta_eer_pp"] == 1.0
    assert settings["nan_policy"] == "reject"
    assert settings["aggregate_mode"] == "independent"
    assert settings["latency"]["primary_device"] in settings["latency"]["devices"]
    assert settings["n_boot"] == 200  # sobreposição do perfil de fumaça preservada

    bad = load_config(_profile(tmp_path, name="bad1", e1={"aggregate_mode": "qualquer"}))
    with pytest.raises(ValueError, match="aggregate_mode"):
        common.e1_settings(bad)
    bad = load_config(_profile(tmp_path, name="bad2", e1={"latency": {"devices": ["cpu"], "primary_device": "gpu"}}))
    with pytest.raises(ValueError, match="primary_device"):
        common.e1_settings(bad)
    bad = load_config(_profile(tmp_path, name="bad3", e1={"delta_eer_pp": 0}))
    with pytest.raises(ValueError, match="delta_eer_pp"):
        common.e1_settings(bad)


def test_profile_info_and_marker_never_mix_profiles(tmp_path):
    smoke = load_config(_profile(tmp_path, base="smoke", name="smoke"))
    full = load_config(_profile(tmp_path, base="full", name="full"))
    info_smoke = common.profile_info(smoke)
    info_full = common.profile_info(full)
    assert info_smoke["synthetic"] and not info_smoke["is_result"] and "NÃO são resultados" in info_smoke["warning"]
    assert info_full["is_result"] and info_full["warning"] == ""
    assert info_full["caption_suffix"] == "" and info_full["figure_tag"] == ""
    assert "FUMAÇA" in info_smoke["caption_suffix"] and "FUMAÇA" in info_smoke["figure_tag"]
    # perfil derivado do completo, mas com outro nome (piloto, teste de escala): também não é resultado
    pilot = common.profile_info(load_config(_profile(tmp_path, base="full", name="piloto", profile="piloto")))
    assert not pilot["is_result"] and not pilot["synthetic"]
    assert "PERFIL 'piloto'" in pilot["caption_suffix"] and "NÃO É RESULTADO" in pilot["caption_suffix"]

    shared = tmp_path / "saida"
    common.ensure_profile_marker(shared, smoke)
    common.ensure_profile_marker(shared, smoke)  # mesma origem: aceita
    marker = json.loads((shared / "PERFIL.json").read_text(encoding="utf-8"))
    assert marker["profile"] == "smoke" and marker["synthetic"] is True
    with pytest.raises(common.ProfileMismatchError):
        common.ensure_profile_marker(shared, full)


def test_e1_pairsets_and_paths(tmp_path):
    """A repetição é o fold: nomes e caminhos saem de irisauth.data.layout (nada de ``seed<...>``)."""
    cfg = load_config(_profile(tmp_path))
    assert (common.SYSTEM_A, common.SYSTEM_B, common.SYSTEMS) == ("cnn", "openiris", ("cnn", "openiris"))
    assert common.e1_pairsets(cfg, 0) == ["thousand_test_fold0", "interval_all", "lamp_all"]
    assert common.e1_pairsets(cfg, 4) == ["thousand_test_fold4", "interval_all", "lamp_all"]
    assert common.e1_results_dir(cfg) == Path(cfg.paths.results) / "e1"
    assert common.fold_results_dir(cfg, 1) == Path(cfg.paths.results) / "e1" / "fold1"
    scores = common.scores_file(cfg, 1, common.SYSTEM_A, "interval_all")
    assert scores == Path(cfg.paths.artifacts) / "e1" / "fold1" / "scores_cnn_interval_all.npz"
    assert common.scores_file(cfg, 1, common.SYSTEM_B, "thousand_test_fold1") == (
        Path(cfg.paths.artifacts) / "e1" / "fold1" / "scores_openiris_thousand_test_fold1.npz")
    # a SEMENTE do fold (11, 23, ...) não é um índice de fold; os ajudantes antigos não existem mais
    for helper in (common.e1_pairsets, common.fold_results_dir):
        with pytest.raises(ValueError, match="fold"):
            helper(cfg, 11)
    with pytest.raises(ValueError, match="fold"):
        common.scores_file(cfg, 11, common.SYSTEM_A, "interval_all")
    assert not hasattr(common, "seed_results_dir") and "seed_results_dir" not in common.__all__
    assert "fold_results_dir" in common.__all__


def test_paths_with_a_variant(tmp_path):
    """Com variante, as saídas do sistema A mudam de pasta; as do open-iris e os pares não."""
    cfg = load_config(_profile(tmp_path, name="var", variant="sem_aumento"))
    assert common.e1_results_dir(cfg) == Path(cfg.paths.results) / "e1_variantes" / "sem_aumento"
    assert common.fold_results_dir(cfg, 0) == Path(cfg.paths.results) / "e1_variantes" / "sem_aumento" / "fold0"
    assert common.e1_pairsets(cfg, 0) == ["thousand_test_fold0", "interval_all", "lamp_all"]
    assert common.scores_file(cfg, 0, "sem_aumento", "lamp_all") == (
        Path(cfg.paths.artifacts) / "e1_variantes" / "sem_aumento" / "fold0" / "scores_sem_aumento_lamp_all.npz")
    assert common.scores_file(cfg, 0, common.SYSTEM_B, "lamp_all") == (
        Path(cfg.paths.artifacts) / "e1" / "fold0" / "scores_openiris_lamp_all.npz")


def test_write_json_is_strict_and_handles_numpy(tmp_path):
    payload = {"a": np.float32(1.5), "b": float("nan"), "c": np.array([1, 2]), "d": {3: np.inf}, "e": Path("x/y"),
               "f": np.bool_(True), "g": np.int64(7)}
    path = common.write_json(tmp_path / "x.json", payload)
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    data = json.loads(text)
    assert data == {"a": 1.5, "b": None, "c": [1, 2], "d": {"3": None}, "e": "x/y", "f": True, "g": 7}


def test_write_csv_tidy(tmp_path):
    rows = [{"a": 1, "b": 0.5, "c": None}, {"a": 2, "b": float("nan"), "d": True}]
    path = common.write_csv(tmp_path / "t.csv", rows)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "a,b,c,d"
    assert lines[1] == "1,0.5,,"
    assert lines[2] == "2,,,true"


def test_scores_roundtrip(tmp_path):
    score = np.array([0.1, np.nan, 0.9], dtype=np.float64)
    path = common.save_scores(tmp_path / "s.npz", score, {"system": "cnn", "pairset": "interval_all", "x": np.nan})
    loaded, meta = common.load_scores(path)
    assert loaded.dtype == np.float32 and np.isnan(loaded[1]) and loaded[2] == np.float32(0.9)
    assert meta["system"] == "cnn" and meta["pairset"] == "interval_all" and meta["x"] is None
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"score", "system", "pairset", "meta"}
    with pytest.raises(FileNotFoundError):
        common.load_scores(tmp_path / "nao_existe.npz")


def test_evaluate_scores_matches_metrics_module():
    rng = np.random.default_rng(0)
    label = np.r_[np.ones(300, np.int8), np.zeros(3000, np.int8)]
    score = np.r_[rng.normal(2.5, 1, 300), rng.normal(0, 1, 3000)].astype(np.float32)
    score[:30] = np.nan      # 10% dos genuínos sem comparação
    score[300:600] = np.nan  # 10% dos impostores sem comparação
    ev = common.evaluate_scores(score, label, (0.01, 0.001))
    genuine, impostor = biometric.split_scores(score, label)
    assert ev["n_genuine"] == 300 and ev["n_impostor"] == 3000
    assert ev["n_nan_genuine"] == 30 and ev["n_nan_impostor"] == 300
    for policy in ("reject", "omit"):
        assert common.metric_value(ev, policy, "eer") == pytest.approx(biometric.eer(genuine, impostor, policy))
        for target in (0.01, 0.001):
            assert common.metric_value(ev, policy, f"fnmr@fmr={target:g}") == pytest.approx(
                biometric.fnmr_at_fmr(genuine, impostor, target, policy))
    # falhas contam como erro na política reject
    assert common.metric_value(ev, "reject", "eer") > common.metric_value(ev, "omit", "eer")
    assert common.metric_keys((0.01, 0.001)) == ["eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001"]
    with pytest.raises(KeyError):
        common.metric_value(ev, "reject", "fnmr@fmr=0.5")


def test_number_formatting_ptbr():
    assert common.fmt_num(1.2345, 2) == "1,23"
    assert common.fmt_pct(0.01234) == "1,23"
    assert common.fmt_int(7960000) == "7.960.000"
    assert common.fmt_num(float("nan")) == "n/d" and common.fmt_pct(None) == "n/d"
    assert common.fmt_num(-0.001) == "0,00" and common.fmt_num(-0.006) == "-0,01" and common.fmt_pct(-0.5) == "-50,00"
    assert common.metric_label("eer") == "EER"
    assert common.metric_label("fnmr@fmr=0.001") == "FNMR@FMR=0,1%"
    assert common.metric_label("fnmr@fmr=0.01") == "FNMR@FMR=1%"


def test_markdown_and_latex_tables():
    headers = ["Sistema", "EER (%)"]
    rows = [["A (CNN)", "1,23 ± 0,10"], ["B (open-iris)", "2,00"]]
    md = common.markdown_table(headers, rows, "Legenda de teste")
    assert md.splitlines()[0] == "**Legenda de teste**"
    assert "| Sistema | EER (%) |" in md and "| :--- | ---: |" in md and "| A (CNN) | 1,23 ± 0,10 |" in md
    tex = common.latex_table(headers, rows, "Diferença A − B com δ = 1 p.p. (50%)", "tab:x", note="nota_1")
    assert r"\begin{table}" in tex and r"\toprule" in tex and r"\label{tab:x}" in tex
    assert r"EER (\%)" in tex and r"1,23 $\pm$ 0,10" in tex
    assert r"$\delta$" in tex and r"A $-$ B" in tex and r"(50\%)" in tex and r"nota\_1" in tex
    # sinal de menos antes de número vira menos matemático; hífen de palavra composta fica como está
    assert common.latex_escape("-1,50 [-2,00; 0,10] open-iris 10-20") == "$-$1,50 [$-$2,00; 0,10] open-iris 10-20"
    assert common.latex_escape("r = |Z|/√n, p < 0,001, Δ") == r"r = $|$Z$|$/$\surd$n, p $<$ 0,001, $\Delta$"
    assert "r = \\|Z\\|" in common.markdown_table(["a", "r = |Z|"], [["1", "2"]])
    assert tex.count(r"\\") == 3
