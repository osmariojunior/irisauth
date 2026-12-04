"""Testes da calibração do limiar protegido e da leitura da seção ``e2`` (sem cadeia, sem TensorFlow)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from test_e2_support import write_fabricated_profile


@pytest.fixture(scope="module")
def cfg(tmp_path_factory, smoke_cfg_path):
    from irisauth.config import load_config

    return load_config(write_fabricated_profile(tmp_path_factory.mktemp("limiares"), smoke_cfg_path))


def test_compute_thresholds_on_known_scores():
    from irisauth.mvp.thresholds import compute_thresholds

    genuine = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
    impostor = np.linspace(0.30, 0.59, 100, dtype=np.float32)
    out = compute_thresholds(genuine, impostor, fmr_targets=(0.01, 0.001))
    assert out["val_eer"] == 0.0 and out["n_genuine"] == 4 and out["n_impostor"] == 100
    # FMR 1% com 100 impostores tolera 1 falso aceite: limiar logo acima do 2º maior escore impostor.
    second_largest = np.sort(impostor)[-2]
    assert second_largest < out["thresholds"]["fmr_0.01"] <= np.sort(impostor)[-1]
    assert out["details"]["fmr_0.01"]["fmr"] == pytest.approx(0.01)
    # FMR 0,1% não tolera nenhum: limiar logo acima do maior escore impostor.
    assert out["thresholds"]["fmr_0.001"] > impostor.max() and out["details"]["fmr_0.001"]["fmr"] == 0.0
    assert out["details"]["fmr_0.001"]["fnmr"] == 0.0
    assert 0.59 < out["thresholds"]["eer"] <= 0.6 + 1e-6


def test_compute_thresholds_refuses_degenerate_sets():
    from irisauth.mvp.thresholds import compute_thresholds

    with pytest.raises(ValueError):
        compute_thresholds([], [0.1, 0.2])
    with pytest.raises(ValueError, match="não é finito"):
        # um único impostor com alvo de 100%: todo impostor seria aceito (limiar -inf)
        compute_thresholds([0.9], [0.1], fmr_targets=(1.0,))


def test_calibrate_writes_next_to_the_model_and_is_reused(cfg):
    from irisauth.data import e1_dir
    from irisauth.mvp import thresholds

    document = thresholds.calibrate(cfg, 0)
    path = thresholds.thresholds_path(e1_dir(cfg, 0))
    assert path.is_file() and path.parent == e1_dir(cfg, 0)
    assert document["schema"] == thresholds.SCHEMA and document["pairset"] == "thousand_val_fold0"
    assert document["synthetic_data"] is True and set(document["by_bits"]) == {"16", "64"}
    assert document["fold"] == 0 and document["fold_seed"] == 11 and document["model_fingerprint"]
    block = document["by_bits"]["64"]["scenarios"]
    assert set(block) == {"stolen", "secret"}
    for scenario in block.values():
        assert set(scenario["thresholds"]) == {"eer", "fmr_0.01", "fmr_0.001"}
        assert all(0.0 < value < 1.01 for value in scenario["thresholds"].values())
        assert scenario["details"]["fmr_0.001"]["fmr"] <= 0.001
    # O cenário de token comprometido exige limiar mais alto que o de token secreto.
    assert block["stolen"]["thresholds"]["fmr_0.001"] >= block["secret"]["thresholds"]["fmr_0.001"]
    # model_meta.json do módulo de treino não é alterado.
    assert "by_bits" not in json.loads((e1_dir(cfg, 0) / "model_meta.json").read_text(encoding="utf-8"))

    stamp = path.stat().st_mtime_ns
    again = thresholds.calibrate(cfg, 0)
    assert path.stat().st_mtime_ns == stamp and again["created_at"] == document["created_at"]
    thresholds.calibrate(cfg, 0, force=True)
    assert path.stat().st_mtime_ns != stamp


def test_operating_threshold_lookup_and_guards(cfg):
    from irisauth.data import e1_dir
    from irisauth.mvp import thresholds

    document = thresholds.calibrate(cfg, 0)
    model_dir = e1_dir(cfg, 0)
    value, info = thresholds.operating_threshold(model_dir, 64, "fmr_0.001", "stolen", document["model_sha256"])
    assert value == document["by_bits"]["64"]["scenarios"]["stolen"]["thresholds"]["fmr_0.001"]
    assert info["operating_point"] == "fmr_0.001" and info["scenario"] == "stolen" and info["n_bits"] == 64
    assert info["validation"]["fmr"] <= 0.001 and info["pairset"] == "thousand_val_fold0"
    with pytest.raises(ValueError, match="outro modelo"):
        thresholds.operating_threshold(model_dir, 64, model_sha256="0" * 64)
    with pytest.raises(KeyError, match="48 bits"):
        thresholds.operating_threshold(model_dir, 48)
    with pytest.raises(KeyError, match="ponto de operação"):
        thresholds.operating_threshold(model_dir, 64, operating_point="fmr_0.5")
    with pytest.raises(FileNotFoundError, match="calibrate"):
        thresholds.load_thresholds(model_dir / "inexistente")


def test_calibration_detects_changed_inputs(cfg):
    from irisauth.data import e1_dir, embeddings_path
    from irisauth.mvp import thresholds

    thresholds.calibrate(cfg, 1)
    path = thresholds.thresholds_path(e1_dir(cfg, 1))
    stamp = path.stat().st_mtime_ns
    with np.load(embeddings_path(cfg, 1, "thousand"), allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    # embeddings gerados por OUTRO modelo: a calibração recusa
    payload["meta"] = np.asarray(json.dumps({"fold": 1, "model_sha256": "1" * 64}))
    np.savez_compressed(embeddings_path(cfg, 1, "thousand"), **payload)
    with pytest.raises(RuntimeError, match="outro modelo"):
        thresholds.calibrate(cfg, 1)
    # mesmos metadados, conteúdo diferente: recalibra
    payload["meta"] = np.asarray(json.dumps({"fold": 1}))
    payload["embeddings"] = payload["embeddings"][:, ::-1].copy()
    np.savez_compressed(embeddings_path(cfg, 1, "thousand"), **payload)
    thresholds.calibrate(cfg, 1)
    assert path.stat().st_mtime_ns != stamp


def test_calibration_refuses_a_model_that_does_not_match_the_partition(cfg):
    """F1: modelo de outra configuração/partição, ou sem impressão digital, é recusado (falha dura)."""
    from irisauth.data import e1_dir
    from irisauth.mvp import thresholds

    meta_path = e1_dir(cfg, 1) / "model_meta.json"
    original = meta_path.read_text(encoding="utf-8")
    try:
        meta = json.loads(original)
        meta["fingerprint_payload"] = dict(meta["fingerprint_payload"], split_content_sha256="0" * 64)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(RuntimeError, match="NÃO será reaproveitado"):
            thresholds.calibrate(cfg, 1, force=True)
        meta.pop("fingerprint_payload")
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(RuntimeError, match="fingerprint_payload"):
            thresholds.calibrate(cfg, 1)
    finally:
        meta_path.write_text(original, encoding="utf-8")
    # O índice do fold é conferido: uma SEMENTE no lugar do fold é recusada.
    with pytest.raises(ValueError, match="fold 11 fora do protocolo"):
        thresholds.calibrate(cfg, 11)


def test_e2_settings_merge_defaults_and_profile(cfg):
    from irisauth.mvp import settings

    merged = settings.e2_settings(cfg)
    assert merged["biohash_bits"] == 64 and merged["lifecycle"] == {"n_users": 3, "warmup_users": 1, "seed": 5}
    assert merged["mvp"]["operating_point"] == "fmr_0.001" and merged["mvp"]["threshold_scenario"] == "stolen"
    assert merged["mvp"]["fold"] == 0 and settings.mvp_fold(cfg) == 0
    assert merged["targets"]["status"] == "proposta" and merged["targets"]["gas_max"]["registerTemplate"] == 100000
    assert merged["protection"]["token_seed"] == 7
    assert settings.is_smoke(cfg) and settings.experiment_port(cfg) == 8546
    assert settings.results_dir(cfg).name == "e2" and settings.mvp_dir(cfg).parent == settings.work_dir(cfg)
    assert settings.DEFAULTS["lifecycle"]["n_users"] == 200  # os padrões não são alterados pela leitura
