"""Latência por verificação e tamanho do template do sistema B (open-iris)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from irisauth.baseline import latency
from irisauth.config import load_config
from irisauth.data.layout import load_pairs

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def cfg(smoke_cfg_path, tmp_path):
    return load_config(smoke_cfg_path, overrides={
        "paths": {"artifacts": str(tmp_path / "artifacts"), "results": str(tmp_path / "results")},
    })


def test_template_size_default():
    size = latency.template_size()
    assert size["total_bytes"] == 4096 and size["iris_code_bytes"] == 2048 and size["mask_code_bytes"] == 2048
    assert size["code_shape"] == [16, 256, 2, 2]


def test_sample_verification_pairs_is_deterministic(cfg):
    name = "thousand_test_fold0"
    pairs = load_pairs(cfg, name)
    first = latency.sample_verification_pairs(cfg, name, 10, seed=3)
    assert first == latency.sample_verification_pairs(cfg, name, 10, seed=3)
    assert first != latency.sample_verification_pairs(cfg, name, 10, seed=4)
    assert len(first) == 10 and len(set(first)) == 10
    known = set(zip(pairs.image_ids[pairs.idx_a].tolist(), pairs.image_ids[pairs.idx_b].tolist()))
    assert set(first) <= known
    labels = {(str(a), str(b)): int(l) for a, b, l in
              zip(pairs.image_ids[pairs.idx_a], pairs.image_ids[pairs.idx_b], pairs.label)}
    assert sum(labels[p] for p in first) == 5                     # metade genuínas
    assert len(latency.sample_verification_pairs(cfg, name, 10**6, seed=1)) <= len(pairs)


def test_summarize_latency_handles_failures():
    result = {
        "total_ms": np.array([100.0, 120.0, 50.0], dtype=np.float32),
        "extract_ms": np.array([99.0, 118.0, 50.0], dtype=np.float32),
        "match_ms": np.array([1.0, 2.0, np.nan], dtype=np.float32),
        "read_ms": np.array([0.5, 0.5, 0.5], dtype=np.float32),
        "probe_ok": np.array([True, True, False]),
        "enrolled_ok": np.array([True, True, True]),
        "meta": {},
    }
    summary = latency.summarize_latency(result)
    assert summary["n_verifications"] == 3 and summary["n_complete"] == 2 and summary["n_probe_failed"] == 1
    assert summary["total_ms_all"]["n"] == 3 and summary["total_ms_complete"]["median"] == pytest.approx(110.0)
    assert summary["match_ms"]["n"] == 2


def test_measure_latency_with_openiris(cfg):
    python = Path(os.environ.get("IRISAUTH_OPENIRIS_PYTHON") or REPO_ROOT / ".venv-openiris" / "bin" / "python")
    if not python.is_file() or subprocess.run([str(python), "-c", "import iris"], capture_output=True).returncode:
        pytest.skip(f"ambiente do open-iris ausente ou sem o pacote iris ({python})")
    pairs = latency.sample_verification_pairs(cfg, "thousand_test_fold0", 3, seed=1)
    result = latency.measure_latency(cfg, "thousand", pairs, warmup=1)
    assert [str(v) for v in result["probe_ids"]] == [p[0] for p in pairs]
    assert [str(v) for v in result["enrolled_ids"]] == [p[1] for p in pairs]
    assert result["total_ms"].shape == (3,) and np.isfinite(result["total_ms"]).all()
    assert (result["total_ms"] >= result["extract_ms"] - 1e-3).all() and (result["extract_ms"] > 0).all()
    compared = result["probe_ok"] & result["enrolled_ok"]
    np.testing.assert_array_equal(np.isfinite(result["match_ms"]), compared)
    np.testing.assert_array_equal(np.isfinite(result["similarity"]), compared)
    assert result["meta"]["versions"]["open_iris"] == "1.11.2" and result["meta"]["system"] == "openiris"
    with pytest.raises(ValueError):
        latency.measure_latency(cfg, "thousand", [("thousand/inexistente", pairs[0][1])])
