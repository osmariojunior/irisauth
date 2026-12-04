"""Guardas de procedência independentes do caminho absoluto (revisão de 19/11/2026, lente de reprodutibilidade).

Simula a árvore do projeto copiada para outra pasta: o marcador ``PERFIL.json`` e os metadados dos escores do
sistema B gravam caminhos absolutos da árvore original. A análise do E1 (``_check_score_meta``) e o relatório da
ponte (``ensure_profile_marker``) têm de aceitar a cópia e continuar recusando fumaça misturada com o perfil
completo, caminhos de outra árvore e marcadores incoerentes. Nada aqui calcula métrica.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from irisauth.config import load_config
from irisauth.experiments import common, e1_analysis

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tree(base: Path, name: str, **paths):
    """Árvore mínima do projeto em ``base/name`` (pyproject.toml e configs/full.yaml herdando o perfil completo)."""
    root = base / name
    (root / "configs").mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    data = {"_base_": str(REPO_ROOT / "configs" / "full.yaml"), "project_root": str(root)}
    if paths:
        data["paths"] = {key: str(value) for key, value in paths.items()}
    path = root / "configs" / "full.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_config(path)


def _copy_results(source, target) -> None:
    shutil.copytree(Path(source.paths.results), Path(target.paths.results))


def _marker(directory: Path, **fields) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"profile": "full", "synthetic": False, "is_result": True, **fields}
    (directory / "PERFIL.json").write_text(json.dumps(payload), encoding="utf-8")


def _meta(cfg, codes_file) -> dict:
    return {"profile": cfg.profile, "pairs_sha256": "pares", "codes_file": str(codes_file), "codes_complete": True}


def _check(cfg, codes_file) -> None:
    e1_analysis._check_score_meta(cfg, Path("scores_openiris.npz"), _meta(cfg, codes_file), 1, 1, "pares")


def test_profile_marker_accepts_the_same_tree_in_another_folder(tmp_path):
    original = _tree(tmp_path, "original")
    out = common.e1_results_dir(original)
    common.ensure_profile_marker(out, original)
    saved = json.loads((out / "PERFIL.json").read_text(encoding="utf-8"))
    assert saved["artifacts"] == str(original.paths.artifacts)   # o marcador novo continua absoluto, como antes
    before = (out / "PERFIL.json").read_bytes()

    copy = _tree(tmp_path / "outra_maquina", "Mestrado")
    _copy_results(original, copy)
    moved = common.e1_results_dir(copy)
    common.ensure_profile_marker(moved, copy)                    # antes de 19/11/2026: ProfileMismatchError
    assert (moved / "PERFIL.json").read_bytes() == before          # conferido, não regravado
    assert common.recorded_project_root(moved, copy) == Path(original.project_root).resolve()
    assert common.recorded_project_root(out, original) == Path(original.project_root).resolve()
    assert common.recorded_project_root(tmp_path / "sem_marcador", copy) is None


def test_profile_marker_still_refuses_other_origins(tmp_path):
    original = _tree(tmp_path, "original")
    copy = _tree(tmp_path, "copia")
    old = Path(original.project_root).resolve()
    results = common.e1_results_dir(copy)
    # fumaça gravada na árvore original: artifacts/smoke não ocupa o lugar de artifacts/full
    _marker(results, artifacts=str(old / "artifacts" / "smoke"), raw=str(old / "data" / "raw"))
    with pytest.raises(common.ProfileMismatchError, match="artifacts"):
        common.ensure_profile_marker(results, copy)
    # artefatos e dados de raízes diferentes: não é uma cópia da mesma árvore
    _marker(results, artifacts=str(old / "artifacts" / "full"), raw=str(tmp_path / "terceira" / "data" / "raw"))
    with pytest.raises(common.ProfileMismatchError, match="raízes de projeto diferentes"):
        common.ensure_profile_marker(results, copy)
    # artefatos da árvore atual e dados da original: também incoerente
    _marker(results, artifacts=str(copy.paths.artifacts), raw=str(old / "data" / "raw"))
    with pytest.raises(common.ProfileMismatchError, match="raízes de projeto diferentes"):
        common.ensure_profile_marker(results, copy)
    # outro perfil: recusado como antes
    _marker(results, profile="smoke", synthetic=True, artifacts=str(copy.paths.artifacts), raw=str(copy.paths.raw))
    with pytest.raises(common.ProfileMismatchError, match="profile"):
        common.ensure_profile_marker(results, copy)
    # diretório de artefatos fora da raiz do projeto: só a igualdade exata vale
    outside = _tree(tmp_path, "externa", artifacts=tmp_path / "disco" / "artifacts" / "full")
    results = common.e1_results_dir(outside)
    _marker(results, artifacts=str(old / "artifacts" / "full"), raw=str(old / "data" / "raw"))
    with pytest.raises(common.ProfileMismatchError, match="artifacts"):
        common.ensure_profile_marker(results, outside)
    _marker(results, artifacts=str(outside.paths.artifacts), raw=str(outside.paths.raw))
    common.ensure_profile_marker(results, outside)
    # caminho gravado relativo à raiz (forma aceita na leitura)
    results = common.e1_results_dir(copy)
    _marker(results, artifacts="artifacts/full", raw="data/raw")
    common.ensure_profile_marker(results, copy)


def test_e1_codes_file_guard_follows_the_tree_not_the_absolute_path(tmp_path):
    original = _tree(tmp_path, "original")
    common.ensure_profile_marker(common.e1_results_dir(original), original)
    codes = Path(original.paths.artifacts) / "openiris" / "thousand" / "codes.npz"
    _check(original, codes)                                       # mesma árvore: como antes

    copy = _tree(tmp_path / "outra_maquina", "Mestrado")
    _copy_results(original, copy)
    _check(copy, codes)                                           # antes de 19/11/2026: ProfileMismatchError
    _check(copy, "artifacts/full/openiris/thousand/codes.npz")    # relativo à raiz do projeto
    old = Path(original.project_root)
    for bad in (old / "artifacts" / "smoke" / "openiris" / "thousand" / "codes.npz",
                old / "outro" / "openiris" / "thousand" / "codes.npz",
                tmp_path / "terceira" / "artifacts" / "full" / "openiris" / "thousand" / "codes.npz",
                "artifacts/smoke/openiris/thousand/codes.npz"):
        with pytest.raises(common.ProfileMismatchError, match="outro diretório de artefatos"):
            _check(copy, bad)
    # sem o marcador da árvore original não há como saber de onde veio o caminho absoluto: recusa
    (common.e1_results_dir(copy) / "PERFIL.json").unlink()
    with pytest.raises(common.ProfileMismatchError, match="outro diretório de artefatos"):
        _check(copy, codes)


def test_project_relative_paths(tmp_path):
    cfg = _tree(tmp_path, "arvore")
    root = Path(cfg.project_root)
    assert common.project_path(Path(cfg.paths.results) / "e1" / "e1_summary.json", cfg) == "results/full/e1/e1_summary.json"
    assert common.project_path("results/full/e1/x.csv", cfg) == "results/full/e1/x.csv"
    outside = tmp_path / "fora" / "x.json"
    assert common.project_path(outside, cfg) == str(outside)
    assert common.project_path(None, cfg) is None
    assert common.project_relative(outside, None) == str(outside)
    command = [str(root / "execucoes" / "copia" / "src" / "e1_analysis.py"), "--config", "configs/full.yaml"]
    assert common.project_command(command, cfg) == "execucoes/copia/src/e1_analysis.py --config configs/full.yaml"
    assert common.project_command([str(outside), "--x"], cfg) == f"{outside} --x"


def test_ponte_prediction_fallback_reads_paths_relative_to_the_project_root(tmp_path, monkeypatch):
    from irisauth.experiments import ponte_report as r
    from irisauth.experiments.ponte_run import NOTEBOOK_SEED, notebook_split

    n, seed = 40, NOTEBOOK_SEED
    split = notebook_split(n, seed, 0.8, 0.1)
    classes = [f"c{k % 4}" for k in range(n)]
    data = SimpleNamespace(n_images=n, image_ids=np.array([f"img{k}" for k in range(n)]),
                           class_ids=np.array(classes), content_sha256=np.array([f"h{k}" for k in range(n)]))
    monkeypatch.setattr(r, "run_results_dir", lambda cfg, s: tmp_path / "vazio")    # caminho padrão ausente
    stored = {}
    for model in r.EVAL_MODELS:
        relative = f"results/full/ponte/semente{seed}/predicoes_teste_{model}.csv"
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["image_id", "true_class", "pred_class", "correct"])
            for i in split["test"]:
                writer.writerow([f"img{int(i)}", classes[int(i)], classes[int(i)], "True"])
        stored[model] = {"predictions_csv": relative}
    cfg = SimpleNamespace(project_root=tmp_path)
    checks = r.prediction_checks(cfg, {seed: {"models": stored}}, {"train_fraction": 0.8, "val_fraction": 0.1},
                                 data=data)
    for model in r.EVAL_MODELS:
        assert "error" not in checks[str(seed)]["models"][model]
        assert checks[str(seed)]["models"][model]["accuracy"] == pytest.approx(1.0)
