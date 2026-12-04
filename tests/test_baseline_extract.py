"""Extração e escores do sistema B (open-iris).

Os testes de formato, retomada e relatório usam apenas numpy. Os que executam
o pipeline do open-iris são pulados se ``.venv-openiris`` não existir. A repetição
é o FOLD (o perfil miniatura executa os folds 0 e 1).

Os testes de interrupção (F12) rodam o script de extração com o pipeline substituído por
tarefas lentas fabricadas (sem open-iris), mandam SIGTERM e conferem que nenhum processo
trabalhador sobrevive.
"""
from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from irisauth.baseline import codes as codes_mod
from irisauth.baseline import hamming, openiris_extract as oe
from irisauth.baseline import score as score_mod
from irisauth.baseline.extract import build_command, extract_dataset
from irisauth.config import load_config
from irisauth.data.layout import codes_path, load_manifest, load_pairs, manifest_path, scores_path, thousand_pairset_name

SHAPE = (16, 256, 2, 2)
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def cfg(smoke_cfg_path, tmp_path):
    """Perfil de fumaça miniatura com artifacts/results próprios deste teste."""
    return load_config(smoke_cfg_path, overrides={
        "paths": {"artifacts": str(tmp_path / "artifacts"), "results": str(tmp_path / "results")},
    })


@pytest.fixture(scope="module")
def openiris_python() -> Path:
    python = Path(os.environ.get("IRISAUTH_OPENIRIS_PYTHON") or REPO_ROOT / ".venv-openiris" / "bin" / "python")
    if not python.is_file():
        pytest.skip(f"ambiente do open-iris ausente ({python})")
    probe = subprocess.run([str(python), "-c", "import iris"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip(f"open-iris não importável em {python}: {probe.stderr[-300:]}")
    return python


def fake_record(image_id: str, rng, ok: bool = True, error_type: str = "VectorizationError",
                stage: str = "vectorization", kind: str = "algoritmo") -> dict:
    record = oe.empty_record(image_id)
    record["extract_ms"] = float(rng.uniform(100, 200))
    record["read_ms"] = 1.0
    if ok:
        iris = rng.random(SHAPE) < 0.5
        mask = rng.random(SHAPE) < 0.8
        record.update(ok=True, iris=np.packbits(iris), mask=np.packbits(mask), shape=SHAPE, version="v0.1",
                      mask_fraction=float(mask.mean()), sharpness=500.0)
    else:
        record.update(error_type=error_type, error_stage=stage, error_kind=kind, error=f"{error_type}: teste")
    return record


def write_fake_codes(cfg, dataset: str, failed: set[str] = frozenset(), limit: int | None = None, seed: int = 0):
    """Grava um codes.npz sintético (templates aleatórios) para todas as imagens do manifesto."""
    rng = np.random.default_rng(seed)
    ids = list(load_manifest(cfg, dataset)["image_id"])[:limit]
    records = [fake_record(i, rng, ok=i not in failed) for i in ids]
    arrays = oe.records_to_arrays(records)
    arrays["meta"] = np.asarray(json.dumps({"fingerprint": "teste", "limit": limit, "quality_gates": True,
                                            "versions": {"open_iris": "teste"}}))
    path = codes_path(cfg, dataset)
    oe.save_npz(path, arrays)
    return path, records


# ----------------------------------------------------------------------------
# Formato, shards e relatório (sem open-iris)
# ----------------------------------------------------------------------------

def test_importing_the_standalone_script_has_no_side_effects():
    """O módulo só limita threads quando roda como script (não ao ser importado no ambiente principal)."""
    source = Path(oe.__file__).read_text(encoding="utf-8")
    assert 'if __name__ in ("__main__", "__mp_main__")' in source
    assert "import irisauth" not in source and "from irisauth" not in source
    assert "import tensorflow" not in source and "import pandas" not in source


def test_records_round_trip_and_report(tmp_path):
    rng = np.random.default_rng(1)
    records = [fake_record(f"thousand/000/L/img{i}", rng, ok=i % 3 != 0) for i in range(9)]
    records[0].update(error_type="MaskTooSmallError", error_stage="encoder", error_kind="validador")
    arrays = oe.records_to_arrays(records)
    assert arrays["iris_codes"].shape == (9, 2048) and arrays["iris_codes"].dtype == np.uint8
    assert arrays["mask_codes"].shape == (9, 2048)
    assert tuple(arrays["code_shape"]) == SHAPE
    assert arrays["ok"].tolist() == [i % 3 != 0 for i in range(9)]
    assert not arrays["iris_codes"][~arrays["ok"]].any()          # falhas ficam zeradas
    assert arrays["extract_ms"].dtype == np.float32

    path = tmp_path / "codes.npz"
    arrays["meta"] = np.asarray(json.dumps({"limit": None}))
    oe.save_npz(path, arrays)
    loaded = codes_mod.load_codes(path)
    assert len(loaded) == 9 and loaded.n_ok == 6 and loaded.n_failed == 3
    assert loaded.failure_rate == pytest.approx(3 / 9)
    assert loaded.code_shape == SHAPE and loaded.template_bytes == 4096
    assert "sharpness" in loaded.extra and "read_ms" in loaded.extra
    # Os bytes guardados reconstroem exatamente os bits originais.
    bits = np.unpackbits(loaded.iris_codes[1])[: int(np.prod(SHAPE))].reshape(SHAPE)
    np.testing.assert_array_equal(np.packbits(bits), records[1]["iris"])

    report = oe.failure_report(arrays, "thousand")
    assert report["n_images"] == 9 and report["n_failed"] == 3
    assert report["failure_rate"] == pytest.approx(1 / 3)
    by_type = {row["name"]: row["count"] for row in report["by_error_type"]}
    assert by_type == {"VectorizationError": 2, "MaskTooSmallError": 1}
    assert {row["name"]: row["count"] for row in report["by_kind"]} == {"algoritmo": 2, "validador": 1}
    assert sum(row["count"] for row in report["by_reason"]) == 3
    assert "33.33%" in oe.format_report(report)

    oe.write_failures_csv(tmp_path / "failures.csv", arrays)
    with (tmp_path / "failures.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3 and rows[0]["error_type"] == "MaskTooSmallError"

    rows = codes_mod.failure_rows(loaded, "thousand")
    assert rows[0]["reason"] == "TOTAL" and rows[0]["count"] == 3 and rows[0]["n_images"] == 9
    assert {r["reason"]: r["count"] for r in rows[1:]} == by_type


def test_shards_resume_and_concatenate(tmp_path):
    rng = np.random.default_rng(2)
    ids = [f"interval/001/L/img{i}" for i in range(7)]
    first = [fake_record(i, rng, ok=False) for i in ids[:4]]            # shard sem nenhum template
    second = [fake_record(i, rng, ok=True) for i in ids[4:]]
    paths = []
    for start, end, records in ((0, 4, first), (4, 7, second)):
        arrays = oe.records_to_arrays(records)
        arrays["fingerprint"] = np.asarray("abc")
        path = oe.shard_path(tmp_path, start, end)
        oe.save_npz(path, arrays)
        paths.append(path)
    assert oe.shard_is_valid(paths[0], ids[:4], "abc")
    assert not oe.shard_is_valid(paths[0], ids[:4], "outra-config")
    assert not oe.shard_is_valid(paths[0], ids[:3], "abc")
    assert not oe.shard_is_valid(tmp_path / "inexistente.npz", ids[:4], "abc")
    paths[1].with_name("shard_lixo.npz").write_bytes(b"corrompido")
    assert not oe.shard_is_valid(paths[1].with_name("shard_lixo.npz"), ids[4:], "abc")

    merged = oe.concatenate_shards(paths)
    assert [str(v) for v in merged["image_ids"]] == ids
    assert merged["iris_codes"].shape == (7, 2048) and tuple(merged["code_shape"]) == SHAPE
    assert merged["ok"].tolist() == [False] * 4 + [True] * 3
    np.testing.assert_array_equal(merged["iris_codes"][4], second[0]["iris"])


def test_read_manifest_and_fingerprint(tmp_path, smoke_cfg):
    path = manifest_path(smoke_cfg, "thousand")
    rows = oe.read_manifest(path)
    assert [r["image_id"] for r in rows] == list(load_manifest(smoke_cfg, "thousand")["image_id"])
    assert len(oe.read_manifest(path, limit=5)) == 5
    with pytest.raises(ValueError):
        oe.read_manifest(path, limit=0)
    bad = tmp_path / "bad.csv"
    bad.write_text("image_id,eye\nx,L\n", encoding="utf-8")
    with pytest.raises(ValueError):
        oe.read_manifest(bad)
    info = {"open_iris": "1.11.2", "onnxruntime": "1.16.3", "pipeline_config_sha256": "x"}
    assert oe.settings_fingerprint(info, True) != oe.settings_fingerprint(info, False)
    assert oe.settings_fingerprint(info, True) != oe.settings_fingerprint({**info, "open_iris": "1.12.0"}, True)
    assert oe.EYE_SIDES == {"L": "left", "R": "right"}


def test_build_command_uses_config_paths(cfg, monkeypatch, tmp_path):
    fake_python = tmp_path / "python"
    fake_python.write_text("", encoding="utf-8")
    monkeypatch.setenv("IRISAUTH_OPENIRIS_PYTHON", str(fake_python))
    command = build_command(cfg, "interval", limit=7, workers=3)
    assert command[0] == str(fake_python) and command[1].endswith("openiris_extract.py")
    args = dict(zip(command[2::2], command[3::2]))
    assert args["--manifest"] == str(manifest_path(cfg, "interval"))
    assert args["--raw-root"] == str(cfg.paths.raw)
    assert args["--out"] == str(codes_path(cfg, "interval"))
    assert args["--workers"] == "3" and args["--limit"] == "7" and args["--expect-version"] == "1.11.2"
    assert "--disable-quality-gates" not in command and "--force" not in command
    variant = build_command(cfg, "interval", quality_gates=False, force=True)
    assert "--disable-quality-gates" in variant and "--force" in variant
    assert str(Path(cfg.paths.artifacts) / "openiris_noqa" / "interval" / "codes.npz") in variant
    with pytest.raises(ValueError):
        build_command(cfg, "inexistente")
    monkeypatch.setenv("IRISAUTH_OPENIRIS_PYTHON", str(tmp_path / "nao_existe"))
    with pytest.raises(FileNotFoundError):
        build_command(cfg, "interval")


# ----------------------------------------------------------------------------
# Escores (sem open-iris): codes.npz sintético
# ----------------------------------------------------------------------------

def test_score_pairset_format_and_nan(cfg):
    name = thousand_pairset_name("test", 0)
    pairs = load_pairs(cfg, name)
    failed = {str(pairs.image_ids[0]), str(pairs.image_ids[5])}
    _, records = write_fake_codes(cfg, "thousand", failed=failed)
    targets = score_mod.score_pairset(cfg, name)
    assert targets == [scores_path(cfg, 0, "openiris", name)]
    with np.load(targets[0], allow_pickle=False) as data:
        score = data["score"]
        assert str(data["system"]) == "openiris" and str(data["pairset"]) == name
        meta = json.loads(str(data["meta"]))
    assert score.dtype == np.float32 and score.shape == (len(pairs),) and meta["fold"] == 0

    ids_a = pairs.image_ids[pairs.idx_a]
    ids_b = pairs.image_ids[pairs.idx_b]
    expected_nan = np.isin(ids_a, list(failed)) | np.isin(ids_b, list(failed))
    np.testing.assert_array_equal(np.isnan(score), expected_nan)
    assert meta["n_nan"] == int(expected_nan.sum()) > 0
    assert meta["n_nan_genuine"] + meta["n_nan_impostor"] == meta["n_nan"]
    assert meta["n_images_without_template"] == 2 and meta["n_images_missing_from_codes"] == 0
    assert meta["codes_complete"] is True and meta["matcher"]["rotation_shift"] == 15
    valid = score[~expected_nan]
    assert np.all((valid >= 0.0) & (valid <= 1.0))

    # Confere alguns pares diretamente: idx_a é a sonda, idx_b a galeria.
    by_id = {r["image_id"]: r for r in records}
    for k in np.flatnonzero(~expected_nan)[:5]:
        a, b = by_id[str(ids_a[k])], by_id[str(ids_b[k])]
        packed = hamming.pack_codes(np.stack([a["iris"], b["iris"]]), np.stack([a["mask"], b["mask"]]), SHAPE)
        assert float(score[k]) == pytest.approx(1.0 - hamming.pair_distances(packed, [0], [1])[0], abs=1e-6)

    # Reexecutar não recalcula; --force recalcula e dá o mesmo resultado.
    mtime = targets[0].stat().st_mtime_ns
    score_mod.score_pairset(cfg, name)
    assert targets[0].stat().st_mtime_ns == mtime
    score_mod.score_pairset(cfg, name, force=True)
    again, _ = score_mod.load_scores(cfg, 0, name)
    np.testing.assert_array_equal(np.isnan(again), expected_nan)
    np.testing.assert_array_equal(again[~expected_nan], valid)
    with pytest.raises(ValueError):
        score_mod.score_pairset(cfg, name, fold=1)          # os pares do fold 0 não são do fold 1
    with pytest.raises(ValueError, match="esquema antigo"):
        score_mod.score_pairset(cfg, "thousand_test_seed11")  # nome do esquema antigo: recusado


def test_cross_sensor_scores_are_written_for_every_fold(cfg):
    write_fake_codes(cfg, "interval")
    targets = score_mod.score_pairset(cfg, "interval_all")
    assert targets == [scores_path(cfg, k, "openiris", "interval_all") for k in (0, 1)]
    assert targets[0].parent.name == "fold0" and targets[1].parent.name == "fold1"
    first, meta0 = score_mod.load_scores(cfg, 0, "interval_all")
    second, meta1 = score_mod.load_scores(cfg, 1, "interval_all")
    np.testing.assert_array_equal(first, second)
    assert not np.isnan(first).any() and (meta0["fold"], meta1["fold"]) == (0, 1)
    only = score_mod.score_pairset(cfg, "interval_all", fold=1, force=True)
    assert only == [scores_path(cfg, 1, "openiris", "interval_all")]
    with pytest.raises(ValueError, match="fold"):
        score_mod.score_pairset(cfg, "interval_all", fold=11)   # a semente do fold 0 não é um fold
    assert score_mod.pairset_folds(cfg, "lamp_all") == [0, 1]


def test_partial_codes_are_refused_unless_allowed(cfg):
    write_fake_codes(cfg, "lamp", limit=6)
    with pytest.raises(RuntimeError, match="allow-missing"):
        score_mod.score_pairset(cfg, "lamp_all")
    targets = score_mod.score_pairset(cfg, "lamp_all", allow_missing=True)
    score, meta = score_mod.load_scores(cfg, 0, "lamp_all")
    assert targets and np.isnan(score).any() and not np.isnan(score).all()
    assert meta["codes_complete"] is False and meta["n_images_missing_from_codes"] > 0
    with pytest.raises(FileNotFoundError):
        score_mod.score_pairset(cfg, thousand_pairset_name("val", 0))   # codes.npz do Thousand não existe aqui
    with pytest.raises(ValueError):
        score_mod.pairset_folds(cfg, "conjunto_desconhecido")


def test_failure_summary_across_datasets(cfg):
    write_fake_codes(cfg, "interval", failed=set(list(load_manifest(cfg, "interval")["image_id"])[:3]))
    write_fake_codes(cfg, "lamp")
    path = codes_mod.write_failure_summary(cfg, ["thousand", "interval", "lamp"])
    assert path == Path(cfg.paths.results) / "baseline" / "falhas_openiris.csv"
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    totals = {r["dataset"]: r for r in rows if r["reason"] == "TOTAL"}
    assert set(totals) == {"interval", "lamp"}                  # thousand ainda não foi extraído
    assert totals["interval"]["count"] == "3" and totals["lamp"]["count"] == "0"
    n_interval = len(load_manifest(cfg, "interval"))
    assert float(totals["interval"]["rate"]) == pytest.approx(3 / n_interval)
    payload = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["datasets"]["interval"]["n_failed"] == 3 and payload["datasets"]["lamp"]["complete"] is True


# ----------------------------------------------------------------------------
# Com o open-iris de verdade (.venv-openiris)
# ----------------------------------------------------------------------------

def test_extract_with_openiris_end_to_end(cfg, openiris_python, tmp_path):
    """Extrai algumas imagens sintéticas, retoma sem refazer e trata imagem ilegível."""
    out = extract_dataset(cfg, "interval", limit=6, workers=2)
    assert out == codes_path(cfg, "interval")
    codes = codes_mod.load_codes(out)
    manifest_ids = list(load_manifest(cfg, "interval")["image_id"])
    assert [str(v) for v in codes.image_ids] == manifest_ids[:6]
    assert codes.ok.dtype == bool and codes.iris_codes.dtype == np.uint8
    assert np.isfinite(codes.extract_ms).all() and (codes.extract_ms > 0).all()
    assert codes.meta["limit"] == 6 and codes.meta["quality_gates"] is True
    assert codes.meta["versions"]["open_iris"] == "1.11.2"
    assert codes.meta["n_ok"] + codes.meta["n_failed"] == 6
    failed = ~codes.ok
    assert all(codes.error[~failed] == "") and all(codes.error[failed] != "")
    assert set(codes.error_kind[failed]) <= {"validador", "algoritmo"}
    assert all(codes.error_stage[failed] != "")
    if codes.n_ok:
        assert codes.code_shape == SHAPE and codes.template_bytes == 4096
        assert codes.iris_codes[codes.ok].any()
    for name in ("failure_report.json", "failures.csv", "extract.log"):
        assert (out.parent / name).is_file()
    report = json.loads((out.parent / "failure_report.json").read_text(encoding="utf-8"))
    assert report["n_images"] == 6 and report["n_failed"] == codes.n_failed
    assert (Path(cfg.paths.results) / "baseline" / "falhas_openiris.csv").is_file()

    # Retomada: nada é reprocessado e o arquivo não é regravado.
    mtime = out.stat().st_mtime_ns
    extract_dataset(cfg, "interval", limit=6, workers=2)
    assert out.stat().st_mtime_ns == mtime
    # Um codes.npz maior não é substituído por uma execução menor sem --force.
    with pytest.raises(RuntimeError):
        extract_dataset(cfg, "interval", limit=2, workers=1)

    # Imagem ilegível e arquivo ausente viram falhas registradas, sem derrubar a extração.
    raw = tmp_path / "raw_ruim"
    raw.mkdir()
    (raw / "lixo.jpg").write_bytes(b"isto nao e uma imagem")
    manifest = tmp_path / "ruim.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_id", "dataset", "subject_id", "eye", "class_id", "rel_path", "width", "height"])
        writer.writerow(["x/1/L/lixo", "x", "1", "L", "x:1:L", "lixo.jpg", 1, 1])
        writer.writerow(["x/1/R/ausente", "x", "1", "R", "x:1:R", "ausente.jpg", 1, 1])
    bad_out = tmp_path / "ruim" / "codes.npz"
    result = subprocess.run(
        [str(openiris_python), str(codes_mod.extract_script()), "--manifest", str(manifest), "--raw-root", str(raw),
         "--out", str(bad_out), "--workers", "1"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    bad = codes_mod.load_codes(bad_out)
    assert bad.n_ok == 0 and bad.failure_rate == 1.0
    assert set(bad.error_type) == {"ImageReadError"} and set(bad.error_kind) == {"leitura"}
    assert np.isnan(bad.extract_ms).all()


# ----------------------------------------------------------------------------
# F11: só o arquivo do manifesto mudou -> só os metadados de codes.npz são reescritos
# ----------------------------------------------------------------------------

def test_codes_metadata_refresh_when_only_the_manifest_file_changed(cfg, monkeypatch):
    from irisauth.data.layout import file_sha256
    from irisauth.experiments import e1_run

    info = {"open_iris": "1.11.2", "onnxruntime": "1.16.3", "pipeline_config_sha256": "x"}
    monkeypatch.setattr(oe, "openiris_info", lambda: dict(info))
    monkeypatch.setattr(oe, "ensure_segmentation_model",
                        lambda: (_ for _ in ()).throw(AssertionError("não deveria reprocessar nada")))
    path, _ = write_fake_codes(cfg, "interval")
    arrays = oe.load_npz(path)
    stale = {"fingerprint": oe.settings_fingerprint(info, True), "limit": None, "manifest_sha256": "manifesto-antigo",
             "manifest": "/caminho/antigo.csv", "n_images": int(arrays["ok"].size)}
    arrays["meta"] = np.asarray(json.dumps(stale))
    oe.save_npz(path, arrays)
    current, _, reason = e1_run._codes_current(cfg, "interval")
    assert not current and "só atualiza os metadados" in reason

    manifest = manifest_path(cfg, "interval")
    args = oe.build_parser().parse_args(["--manifest", str(manifest), "--raw-root", str(cfg.paths.raw),
                                         "--out", str(path), "--dataset", "interval"])
    assert oe.run(args) == 0
    refreshed = codes_mod.load_codes(path)
    assert refreshed.meta["manifest_sha256"] == file_sha256(manifest)
    assert refreshed.meta["manifest_sha256_previous"] == "manifesto-antigo"
    assert refreshed.meta["metadata_refreshed_utc"] and refreshed.meta["n_images"] == stale["n_images"]
    for key in ("iris_codes", "mask_codes", "ok", "image_ids", "extract_ms"):     # nenhum array mudou
        np.testing.assert_array_equal(oe.load_npz(path)[key], arrays[key])
    assert e1_run._codes_current(cfg, "interval")[0] is True
    # segunda chamada: nada a fazer, o arquivo não é regravado
    mtime = path.stat().st_mtime_ns
    assert oe.run(args) == 0 and path.stat().st_mtime_ns == mtime


# ----------------------------------------------------------------------------
# F12: SIGTERM encerra o pool de trabalhadores (nenhum processo órfão)
# ----------------------------------------------------------------------------

_DRIVER = """
import sys
import time
from pathlib import Path

sys.path.insert(0, {baseline_dir!r})
import openiris_extract as oe


def slow_init(ort_threads, quality_gates):
    pass


def slow_task(task):
    time.sleep(120)
    return oe.empty_record(task[0])


if __name__ == "__main__":
    oe._worker_init = slow_init
    oe._process_task = slow_task
    oe.openiris_info = lambda: {{"open_iris": "x", "onnxruntime": "y", "pipeline_config_sha256": "z"}}
    oe.ensure_segmentation_model = lambda: Path(__file__)
    oe.build_pipeline = lambda **kwargs: None
    sys.exit(oe.main(sys.argv[1:]))
"""


def _wait_for_children(pid: int, predicate, n: int, timeout: float = 90.0) -> list:
    import psutil

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = []
        for child in psutil.Process(pid).children(recursive=True):
            try:
                if predicate(" ".join(child.cmdline())):
                    found.append(child)
            except psutil.Error:
                continue
        if len(found) >= n:
            return found
        time.sleep(0.5)
    raise AssertionError(f"os {n} processos-filho esperados não apareceram em {timeout} s")


def test_sigterm_terminates_the_worker_pool_without_orphans(tmp_path):
    psutil = pytest.importorskip("psutil")
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent(_DRIVER.format(baseline_dir=str(Path(oe.__file__).parent))), encoding="utf-8")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_id", "dataset", "eye", "rel_path"])
        for i in range(6):
            writer.writerow([f"x/1/L/img{i}", "x", "L", f"img{i}.jpg"])
    out = tmp_path / "saida" / "codes.npz"
    proc = subprocess.Popen(
        [sys.executable, str(driver), "--manifest", str(manifest), "--raw-root", str(tmp_path), "--out", str(out),
         "--workers", "2", "--shard-size", "6", "--progress-seconds", "1"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        workers = _wait_for_children(proc.pid, lambda cmd: "spawn_main" in cmd, 2)
        everything = psutil.Process(proc.pid).children(recursive=True)
        proc.send_signal(signal.SIGTERM)
        output, _ = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 143, output[-2000:]
    assert "SIGTERM" in output or "interrompido" in output
    _, alive = psutil.wait_procs(everything, timeout=20)
    assert not alive, f"processos sobreviventes: {[p.pid for p in alive]}"
    assert all(not psutil.pid_exists(w.pid) or w.status() == psutil.STATUS_ZOMBIE for w in workers)
    assert not out.exists() and not list((out.parent / "shards").glob("shard_*.npz"))


def test_launcher_forwards_sigterm_to_the_extraction(tmp_path):
    psutil = pytest.importorskip("psutil")
    driver = tmp_path / "launcher.py"
    driver.write_text(textwrap.dedent("""
        import sys
        from irisauth.baseline.extract import run_child

        sys.exit(run_child([sys.executable, "-c", "import time; time.sleep(120)"]))
    """), encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(driver)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        (child,) = _wait_for_children(proc.pid, lambda cmd: "time.sleep(120)" in cmd, 1)
        proc.send_signal(signal.SIGTERM)
        output, _ = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode != 0 and "encerrando a extração" in output
    _, alive = psutil.wait_procs([child], timeout=20)
    assert not alive
