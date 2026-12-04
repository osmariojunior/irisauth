"""Testes rápidos da orquestração do E1 (irisauth.experiments.e1_run) sem treino e sem open-iris.

Usam os dados do perfil de fumaça miniatura (``smoke_cfg``: manifestos, partições
e pares reais do gerador sintético; 5 folds, executando os folds 0 e 1), com artefatos e
resultados em um diretório temporário próprio, e substituem por arquivos fabricados o que
exigiria TensorFlow ou o ambiente do open-iris (modelo, embeddings, escores do sistema B e
as medições de latência). Os metadados do modelo fabricado trazem a impressão digital REAL do
treino do fold (``training_fingerprint_payload``), como o treino grava: é ela que o
``e1_run`` confere antes de qualquer escore (F1).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common, e1_run
from irisauth.experiments.common import SYSTEM_A, SYSTEM_B
from irisauth.experiments.e1_latency import load_latency, save_latency
from irisauth.metrics import biometric
from irisauth.models.train import fingerprint_of, training_fingerprint_payload

FOLDS = (0, 1)


@pytest.fixture()
def cfg(smoke_cfg, smoke_cfg_path, tmp_path):
    """Perfil miniatura com os dados compartilhados e artefatos/resultados isolados neste teste."""
    data = {
        "_base_": str(smoke_cfg_path),
        "paths": {
            **{key: str(smoke_cfg.paths[key]) for key in ("raw", "manifests", "splits", "pairs")},
            "artifacts": str(tmp_path / "artifacts"),
            "results": str(tmp_path / "results"),
        },
        "e1": {"n_boot": 50, "latency": {"n_probes": 8, "warmup": 2}},
    }
    path = tmp_path / "e1.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_config(path)


def fake_model(cfg, fold: int, /, **changes) -> str:
    """Grava arquivos mínimos de modelo com a impressão digital REAL do fold (o .keras não é um modelo de verdade)."""
    model_dir = layout.e1_dir(cfg, fold)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.keras").write_bytes(f"modelo-fabricado-{fold}-{sorted(changes.items())}".encode())
    sha = layout.file_sha256(model_dir / "model.keras")
    payload = training_fingerprint_payload(cfg, fold)
    meta = {"profile": cfg.profile, "fold": fold, "fold_seed": layout.fold_seed(cfg, fold), "embedding_dim": 16,
            "model_sha256": sha, "val_eer": 0.1, "val_eer_during_training": 0.1, "best_epoch": 1, "epochs_run": 1,
            "epochs_max": int(cfg.train.epochs), "stop_reason": "max_epochs", "device": {"device": "cpu"},
            "fingerprint": fingerprint_of(payload), "fingerprint_payload": payload,
            "warmup_best_epoch": None, "warmup_best_val_eer": None, "warmup_best_file": None,
            "selected_during_warmup": False}
    meta.update(changes)
    (model_dir / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return sha


def fake_embeddings(cfg, fold: int, model_sha: str, dim: int = 16) -> None:
    """Embeddings unitários em que imagens da mesma classe ficam próximas."""
    rng = np.random.default_rng(fold + 100)
    for dataset in common.E1_DATASETS:
        manifest = layout.load_manifest(cfg, dataset)
        classes = {c: rng.normal(size=dim) for c in sorted(manifest["class_id"].unique())}
        emb = np.stack([classes[c] + 0.4 * rng.normal(size=dim) for c in manifest["class_id"]])
        emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)
        meta = {"model_sha256": model_sha, "profile": cfg.profile, "fold": fold, "n_images": len(manifest),
                "manifest_sha256": layout.file_sha256(layout.manifest_path(cfg, dataset))}
        path = layout.embeddings_path(cfg, fold, dataset)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, image_ids=manifest["image_id"].to_numpy().astype(np.str_), embeddings=emb,
                            meta=np.asarray(json.dumps(meta)))


def fake_scores_b(cfg, fold: int, missing: tuple[str, ...] = ()) -> None:
    rng = np.random.default_rng(100 + fold)
    for name in common.e1_pairsets(cfg, fold):
        if name in missing:
            continue
        pairs = layout.load_pairs(cfg, name)
        score = rng.normal(0.5, 0.05, pairs.n_pairs)
        score[pairs.label == 1] += 0.2
        failed = np.array([0])  # a primeira imagem do conjunto não tem template
        score[np.isin(pairs.idx_a, failed) | np.isin(pairs.idx_b, failed)] = np.nan
        common.save_scores(common.scores_file(cfg, fold, SYSTEM_B, name), score, {
            "system": SYSTEM_B, "pairset": name, "codes_complete": True, "n_images": len(pairs.image_ids),
            "n_images_without_template": 1, "pairs_sha256": layout.file_sha256(layout.pairs_path(cfg, name)),
            "fold": fold,
        })


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_score_a_and_metrics_steps(cfg):
    sha = fake_model(cfg, 0)
    fake_embeddings(cfg, 0, sha)
    status, detail = e1_run.step_score_a(cfg, 0, force=False)
    assert status == "done" and set(detail) == set(common.e1_pairsets(cfg, 0))
    for name in common.e1_pairsets(cfg, 0):
        score, meta = common.load_scores(common.scores_file(cfg, 0, SYSTEM_A, name))
        pairs = layout.load_pairs(cfg, name)
        assert score.shape == (pairs.n_pairs,) and not np.isnan(score).any()
        assert meta["system"] == SYSTEM_A and meta["profile"] == "smoke" and meta["template_bytes"] == 64
        assert meta["n_images_without_template"] == 0 and meta["model_sha256"] == sha
        assert meta["fold"] == 0 and meta["fold_seed"] == 11 and "seed" not in meta
        ids = np.load(layout.embeddings_path(cfg, 0, layout.pairset_dataset(name)))
        rows = pairs.align(ids["image_ids"])
        k = pairs.n_pairs // 2
        expected = float(ids["embeddings"][rows[pairs.idx_a[k]]] @ ids["embeddings"][rows[pairs.idx_b[k]]])
        assert score[k] == pytest.approx(expected, abs=1e-6)
    assert e1_run.step_score_a(cfg, 0, force=False)[0] == "skipped"
    assert e1_run.step_score_a(cfg, 0, force=True)[0] == "done"
    # embeddings de OUTRO modelo: recusados (não se calcula escore com embeddings que não são do modelo conferido)
    fake_embeddings(cfg, 0, "outro-modelo")
    with pytest.raises(RuntimeError, match="outro modelo"):
        e1_run.step_score_a(cfg, 0, force=False)
    fake_embeddings(cfg, 0, sha, dim=8)
    assert e1_run.step_score_a(cfg, 0, force=False)[0] == "done"   # embeddings refeitos: escores refeitos

    # métricas: só o sistema A -> parcial; com o sistema B -> completo
    status, detail = e1_run.step_metrics(cfg, 0, force=False)
    assert status == "partial" and len(detail["missing"]) == 3
    fake_scores_b(cfg, 0)
    status, detail = e1_run.step_metrics(cfg, 0, force=False)
    assert status == "done"
    out = common.fold_results_dir(cfg, 0)
    assert out == common.e1_results_dir(cfg) / "fold0"
    name = layout.thousand_pairset_name("test", 0)
    assert e1_run.metrics_file(cfg, 0, SYSTEM_B, name) == out / f"metrics_{SYSTEM_B}_{name}.json"
    payload = json.loads(e1_run.metrics_file(cfg, 0, SYSTEM_B, name).read_text(encoding="utf-8"))
    pairs = layout.load_pairs(cfg, name)
    score, _ = common.load_scores(common.scores_file(cfg, 0, SYSTEM_B, name))
    genuine, impostor = biometric.split_scores(score, pairs.label)
    assert payload["metrics"]["reject"]["eer"] == pytest.approx(biometric.eer(genuine, impostor, "reject"))
    assert payload["metrics"]["omit"]["eer"] == pytest.approx(biometric.eer(genuine, impostor, "omit"))
    assert payload["n_genuine"] == pairs.n_genuine and payload["n_impostor"] == pairs.n_impostor
    assert payload["fold"] == 0 and payload["fold_seed"] == 11 and "seed" not in payload
    assert payload["failure_to_extract"]["rate"] == pytest.approx(1 / len(pairs.image_ids))
    assert payload["failure_to_extract"]["n_genuine_not_compared"] == int(np.isnan(genuine).sum()) > 0
    assert payload["primary_nan_policy"] == "reject" and payload["synthetic_data"] is True
    assert [p["fmr_target"] for p in payload["metrics"]["reject"]["fnmr_at_fmr"]] == [0.01, 0.001]
    det = read_csv(out / f"det_{SYSTEM_B}_{name}.csv")
    assert {r["nan_policy"] for r in det} == {"reject", "omit"}
    assert all(0.0 <= float(r["fmr"]) <= 1.0 and 0.0 <= float(r["fnmr"]) <= 1.0 for r in det)
    assert det[-1]["threshold"] == "inf"
    rows = read_csv(out / "metricas.csv")
    assert len(rows) == 3 * 2 * 2 * 3 and {r["fold"] for r in rows} == {"0"}
    assert e1_run.step_metrics(cfg, 0, force=False)[0] == "skipped"
    assert e1_run.step_metrics(cfg, 0, force=True)[0] == "done"


# ----------------------------------------------------------------------------
# F1: o modelo e os pares são conferidos contra a partição antes de qualquer escore
# ----------------------------------------------------------------------------

def test_model_of_another_configuration_or_partition_is_refused(cfg):
    sha = fake_model(cfg, 0)
    fake_embeddings(cfg, 0, sha)
    payload = training_fingerprint_payload(cfg, 0)
    # treinado com outra escala do ArcFace: a impressão digital diverge e a etapa falha nomeando a chave
    other = json.loads(json.dumps(payload))
    other["train"]["scale"] = 16.0
    fake_model(cfg, 0, fingerprint_payload=other, fingerprint=fingerprint_of(other))
    for step in (lambda: e1_run.step_score_a(cfg, 0, force=False), lambda: e1_run.step_embed(cfg, 0, False, None),
                 lambda: e1_run.step_latency(cfg, 0, force=False)):
        with pytest.raises(RuntimeError, match=r"train\.scale"):
            step()
    # treinado com OUTRA partição (conteúdo da partição diferente)
    other = dict(payload, split_content_sha256="0" * 64)
    fake_model(cfg, 0, fingerprint_payload=other, fingerprint=fingerprint_of(other))
    with pytest.raises(RuntimeError, match="split_content_sha256"):
        e1_run.step_score_a(cfg, 0, force=False)
    # metadados sem a impressão digital (modelo do esquema antigo, por semente): recusado, nunca reaproveitado
    fake_model(cfg, 0, fingerprint_payload=None)
    with pytest.raises(RuntimeError, match="fingerprint_payload"):
        e1_run.step_score_a(cfg, 0, force=False)
    # metadados de outro fold copiados para este diretório
    fake_model(cfg, 0, fold=1)
    with pytest.raises(RuntimeError, match="fold"):
        e1_run.step_score_a(cfg, 0, force=False)
    assert not list(layout.e1_dir(cfg, 0).glob("scores_*.npz"))


def test_test_pairs_must_be_the_test_subjects_of_the_fold(cfg):
    pairs0 = layout.load_pairs(cfg, layout.thousand_pairset_name("test", 0))
    e1_run.check_test_pairset(cfg, 0, pairs0)
    # os pares de teste do fold 1 não servem para o fold 0 (outros indivíduos, metadados de outro fold)
    with pytest.raises(RuntimeError, match="fold"):
        e1_run.check_test_pairset(cfg, 0, layout.load_pairs(cfg, layout.thousand_pairset_name("test", 1)))
    split = layout.load_split(cfg, 0)
    wrong = SimpleNamespace(name="thousand_test_fold0", meta={"fold": 0, "part": "test"},
                            subjects=np.asarray(sorted(split["test_subjects"])[1:] + split["val_subjects"][:1]))
    with pytest.raises(RuntimeError, match="indivíduos de teste do fold 0") as excinfo:
        e1_run.check_test_pairset(cfg, 0, wrong)
    assert "prepare" in str(excinfo.value) and "restaure" in str(excinfo.value)
    missing = SimpleNamespace(name="thousand_test_fold0", meta={}, subjects=np.asarray(sorted(split["test_subjects"])[1:]))
    with pytest.raises(RuntimeError, match="faltando"):
        e1_run.check_test_pairset(cfg, 0, missing)


def test_run_orchestration_resume_and_failures(cfg):
    for fold in FOLDS:
        fake_embeddings(cfg, fold, fake_model(cfg, fold))
        fake_scores_b(cfg, fold)
    # fold 1 sem embeddings do Lamp: deve falhar sem derrubar o fold 0
    layout.embeddings_path(cfg, 1, "lamp").unlink()
    summary = e1_run.run(cfg, steps=["score_a", "metrics"])
    assert summary["folds"] == [0, 1] and summary["failed_folds"] == [1]
    assert summary["per_fold"]["0"] == {"score_a": "done", "metrics": "done",
                                        "seconds": summary["per_fold"]["0"]["seconds"]}
    assert "FileNotFoundError" in summary["per_fold"]["1"]["error"] and "metrics" not in summary["per_fold"]["1"]
    results = common.e1_results_dir(cfg)
    assert (results / "PERFIL.json").is_file() and list((results / "runs").glob("run_*.json"))
    steps0 = json.loads((common.fold_results_dir(cfg, 0) / "steps.json").read_text(encoding="utf-8"))["steps"]
    assert steps0["score_a"]["status"] == "done" and steps0["metrics"]["status"] == "done"
    steps1 = json.loads((common.fold_results_dir(cfg, 1) / "steps.json").read_text(encoding="utf-8"))["steps"]
    assert steps1["score_a"]["status"] == "failed" and "error" in steps1["score_a"]["detail"]
    assert not list(results.glob("seed*"))

    # retomada: o fold 0 é pulado e o 1 termina depois que a entrada aparece
    fake_embeddings(cfg, 1, layout.file_sha256(layout.e1_dir(cfg, 1) / "model.keras"))
    first_seconds = steps0["score_a"]["seconds"]
    summary = e1_run.run(cfg, folds=[1, 0], steps=["score_a", "metrics"])
    assert summary["failed_folds"] == [] and summary["folds"] == [1, 0]
    assert summary["per_fold"]["0"]["score_a"] == "skipped" and summary["per_fold"]["0"]["metrics"] == "skipped"
    assert summary["per_fold"]["1"]["score_a"] == "done"
    steps0 = json.loads((common.fold_results_dir(cfg, 0) / "steps.json").read_text(encoding="utf-8"))["steps"]
    # a duração registrada da execução real não é apagada por uma retomada que só confere
    assert steps0["score_a"]["status"] == "done" and steps0["score_a"]["seconds"] == first_seconds
    assert steps0["score_a"]["last_status"] == "skipped"


def test_default_run_never_trains(cfg, monkeypatch):
    """Sem --steps rodam todas as etapas MENOS train: um fold sem modelo falha, nenhum treino é lançado."""
    assert "train" not in e1_run.DEFAULT_STEPS and set(e1_run.DEFAULT_STEPS) == set(e1_run.STEPS) - {"train"}
    calls: list[list[str]] = []
    monkeypatch.setattr(common, "run_command", lambda command, cwd=None, env=None: calls.append(list(command)))
    monkeypatch.setattr(e1_run, "step_env", lambda cfg_: ("done", {}))
    monkeypatch.setattr(e1_run, "step_extract_b", lambda cfg_, force, workers=None: ("skipped", {}))
    summary = e1_run.run(cfg)
    assert summary["failed_folds"] == [0, 1] and "train" not in summary["steps"]
    for fold in ("0", "1"):
        assert "FileNotFoundError" in summary["per_fold"][fold]["error"]
        assert "--steps train" in summary["per_fold"][fold]["error"]   # a mensagem diz como treinar à parte
    assert not any("irisauth.models.train" in c for command in calls for c in command)
    assert not (layout.e1_dir(cfg, 0) / "model.keras").exists()


def test_run_argument_validation(cfg):
    with pytest.raises(ValueError, match="--force exige --steps"):
        e1_run.run(cfg, force=True)
    with pytest.raises(ValueError, match="fold"):
        e1_run.run(cfg, folds=[11], steps=["metrics"])       # a SEMENTE do fold 0 não é um fold
    with pytest.raises(ValueError, match="fora do protocolo"):
        e1_run.run(cfg, folds=[2], steps=["metrics"])        # existe na partição, mas não está em protocol.folds
    with pytest.raises(ValueError, match="etapas desconhecidas"):
        e1_run.run(cfg, steps=["nao_existe"])
    with pytest.raises(ValueError, match="--extend exige"):
        e1_run.run(cfg, steps=["metrics"], extend=True, epochs=100)
    with pytest.raises(ValueError, match="--extend exige"):
        e1_run.run(cfg, steps=["train"], extend=True)
    with pytest.raises(ValueError, match="--workers"):
        e1_run.run(cfg, steps=["metrics"], workers=0)
    assert e1_run.main(["--config", str(cfg.config_path), "--force"]) == 1
    for old in (["--seeds", "11"], ["--fold", "0"]):        # opção antiga e opção interna: recusadas
        with pytest.raises(SystemExit):
            e1_run.main(["--config", str(cfg.config_path), *old])


def test_run_refuses_results_of_another_profile(cfg):
    results = common.e1_results_dir(cfg)
    results.mkdir(parents=True)
    (results / "PERFIL.json").write_text(json.dumps({"profile": "full", "synthetic": False, "artifacts": "x",
                                                     "raw": "y"}), encoding="utf-8")
    with pytest.raises(common.ProfileMismatchError):
        e1_run.run(cfg, steps=["metrics"])


def test_model_of_another_profile_is_refused(cfg):
    fake_model(cfg, 0, profile="full")
    with pytest.raises(common.ProfileMismatchError):
        e1_run.step_train(cfg, 0, force=False, epochs=None, device=None)
    with pytest.raises(common.ProfileMismatchError):
        e1_run.step_score_a(cfg, 0, force=False)


def test_existing_model_is_checked_not_silently_reused(cfg, monkeypatch):
    """Etapa train explícita com modelo pronto: confere impressão digital e limite de épocas; nunca reaproveita em silêncio."""
    calls: list[list[str]] = []
    monkeypatch.setattr(common, "run_command", lambda command, cwd=None, env=None: calls.append(list(command)))
    fake_model(cfg, 0, epochs_max=1, epochs_run=1)               # terminou pelo limite de 1 época
    with pytest.raises(RuntimeError, match="limite"):
        e1_run.step_train(cfg, 0, force=False, epochs=None, device=None)   # train.epochs da configuração != 1
    status, detail = e1_run.step_train(cfg, 0, force=False, epochs=1, device=None)
    assert status == "skipped" and detail["fold"] == 0 and detail["epochs_max"] == 1
    other = dict(training_fingerprint_payload(cfg, 0), fold_seed=999)
    fake_model(cfg, 0, fingerprint_payload=other, fingerprint=fingerprint_of(other))
    with pytest.raises(RuntimeError, match="fold_seed"):
        e1_run.step_train(cfg, 0, force=False, epochs=None, device=None)
    assert calls == []                                            # nada foi lançado


def test_train_and_embed_steps_skip_or_spawn(cfg, monkeypatch):
    calls: list[list[str]] = []

    def fake_run(command, cwd=None, env=None):
        calls.append([str(c) for c in command])
        fold = int(command[command.index("--fold") + 1])
        if "irisauth.models.train" in command:
            epochs = int(command[command.index("--epochs") + 1]) if "--epochs" in command else int(cfg.train.epochs)
            changes = {"epochs_max": epochs, "epochs_run": epochs}
            if "--extend" in command:
                changes["extensions"] = [{"from_epochs_max": int(cfg.train.epochs), "to_epochs_max": epochs}]
            fake_model(cfg, fold, **changes)
        else:
            dataset = command[command.index("--dataset") + 1]
            sha = layout.file_sha256(layout.e1_dir(cfg, fold) / "model.keras")
            manifest = layout.load_manifest(cfg, dataset)
            meta = {"model_sha256": sha, "fold": fold, "n_images": len(manifest),
                    "manifest_sha256": layout.file_sha256(layout.manifest_path(cfg, dataset))}
            np.savez_compressed(layout.embeddings_path(cfg, fold, dataset),
                                image_ids=manifest["image_id"].to_numpy().astype(np.str_),
                                embeddings=np.ones((len(manifest), 4), np.float32), meta=np.asarray(json.dumps(meta)))

    monkeypatch.setattr(common, "run_command", fake_run)
    status, detail = e1_run.step_train(cfg, 0, force=False, epochs=3, device="cpu")
    assert status == "done" and detail["best_epoch"] == 1 and detail["fold"] == 0
    assert calls[0][1:3] == ["-m", "irisauth.models.train"]
    assert calls[0][calls[0].index("--fold") + 1] == "0" and "--seed" not in calls[0]
    assert calls[0][-4:] == ["--epochs", "3", "--device", "cpu"] and "--force" not in calls[0]
    assert e1_run.step_train(cfg, 0, force=False, epochs=3, device=None)[0] == "skipped" and len(calls) == 1
    assert e1_run.step_train(cfg, 0, force=True, epochs=None, device=None)[0] == "done" and "--force" in calls[1]
    # extensão do P4: o modelo terminou pelo limite e o limite pedido é maior -> o treino é lançado com --extend
    target = int(cfg.train.epochs) + 10
    status, detail = e1_run.step_train(cfg, 0, force=False, epochs=target, device=None, extend=True)
    assert status == "done" and "--extend" in calls[2] and calls[2][calls[2].index("--epochs") + 1] == str(target)
    assert detail["extensions"][0]["to_epochs_max"] == target

    calls.clear()
    status, detail = e1_run.step_embed(cfg, 0, force=False, device=None)
    assert status == "done" and [c[c.index("--dataset") + 1] for c in calls] == ["thousand", "interval", "lamp"]
    assert all(c[c.index("--fold") + 1] == "0" for c in calls)
    calls.clear()
    assert e1_run.step_embed(cfg, 0, force=False, device=None)[0] == "skipped" and not calls
    # modelo retreinado: os embeddings antigos deixam de valer
    fake_model(cfg, 0, epochs_max=target, epochs_run=target, best_epoch=2)
    assert e1_run.step_embed(cfg, 0, force=False, device=None)[0] == "done" and len(calls) == 3
    with pytest.raises(FileNotFoundError, match="--steps train"):
        e1_run.step_embed(cfg, 1, force=False, device=None)


def test_latency_tasks_are_deterministic(cfg):
    name = layout.thousand_pairset_name("test", 0)
    tasks = e1_run.latency_tasks(cfg, name, 8, 123)
    again = e1_run.latency_tasks(cfg, name, 8, 123)
    other = e1_run.latency_tasks(cfg, name, 8, 124)
    assert tasks == again and tasks != other and len(tasks) == 8
    assert sum(t["probe"]["class_id"] == t["enrolled"]["class_id"] for t in tasks) == 4  # metade genuínas
    assert all(Path(t["probe"]["path"]).is_file() and Path(t["enrolled"]["path"]).is_file() for t in tasks)
    assert e1_run.tasks_fingerprint(tasks, 2) == e1_run.tasks_fingerprint(again, 2)
    assert e1_run.tasks_fingerprint(tasks, 2) != e1_run.tasks_fingerprint(tasks, 3)
    assert e1_run.tasks_fingerprint(tasks, 2) != e1_run.tasks_fingerprint(other, 2)
    assert e1_run.latency_file(cfg, 0, SYSTEM_A, "p", "cpu") == layout.e1_dir(cfg, 0) / "latency_cnn_cpu_p.npz"
    assert e1_run.latency_file(cfg, 0, SYSTEM_B, "p") == layout.e1_primary_dir(cfg, 0) / "latency_openiris_p.npz"


def test_latency_step_with_fabricated_measurements(cfg, monkeypatch):
    """A etapa de latência monta a tabela pareada e o resumo; as medições são substituídas por valores fabricados."""
    fake_model(cfg, 0)
    counters = {"a": 0, "b": 0}

    def fake_run(command, cwd=None, env=None):
        counters["a"] += 1
        assert command[command.index("--fold") + 1] == "0"
        tasks = json.loads(Path(command[command.index("--tasks") + 1]).read_text(encoding="utf-8"))["pairs"]
        device = command[command.index("--device") + 1]
        n = len(tasks)
        total = np.full(n, 5.0 if device == "cpu" else 9.0)
        save_latency(Path(command[command.index("--out") + 1]), {
            "probe_ids": [t["probe"]["image_id"] for t in tasks],
            "enrolled_ids": [t["enrolled"]["image_id"] for t in tasks],
            "total_ms": total, "preprocess_ms": total * 0.2, "embed_ms": total * 0.7, "match_ms": total * 0.1,
            "read_ms": np.ones(n), "probe_ok": np.ones(n, bool), "enrolled_ok": np.ones(n, bool),
            "similarity": np.zeros(n),
            "meta": {"system": "cnn", "profile": cfg.profile, "device": {"device": "cpu" if device == "cpu" else "gpu"},
                     "model_sha256": layout.file_sha256(layout.e1_dir(cfg, 0) / "model.keras"), "cpu_count": 10,
                     "load_average_before": [0.5, 0.5, 0.5], "created_at": "agora"},
        })

    def fake_measure(cfg_, dataset, pairs, *, system, warmup, **kwargs):
        counters["b"] += 1
        n = len(pairs)
        ok = np.ones(n, bool)
        ok[-1] = False
        return {
            "probe_ids": np.asarray([p[0] for p in pairs]), "enrolled_ids": np.asarray([p[1] for p in pairs]),
            "extract_ms": np.full(n, 600.0), "match_ms": np.full(n, 1.0), "total_ms": np.full(n, 601.0),
            "read_ms": np.ones(n), "probe_ok": ok, "enrolled_ok": np.ones(n, bool),
            "similarity": np.zeros(n, np.float32), "meta": {"system": system, "dataset": dataset, "warmup": warmup},
        }

    monkeypatch.setattr(common, "run_command", fake_run)
    monkeypatch.setattr("irisauth.baseline.latency.measure_latency", fake_measure)
    status, detail = e1_run.step_latency(cfg, 0, force=False)
    assert status == "done" and counters == {"a": 2, "b": 1}
    assert detail["n_verifications"] == 8 and detail["cnn_cpu"]["median_ms"] == pytest.approx(5.0)
    name = layout.thousand_pairset_name("test", 0)
    stored = load_latency(e1_run.latency_file(cfg, 0, SYSTEM_A, name, "cpu"))
    assert stored["meta"]["tasks_sha256"] and stored["meta"]["pairset"] == name
    stored_b = load_latency(e1_run.latency_file(cfg, 0, SYSTEM_B, name))
    assert stored_b["meta"]["tasks_sha256"] == stored["meta"]["tasks_sha256"] and stored_b["meta"]["fold"] == 0
    out = common.fold_results_dir(cfg, 0)
    rows = read_csv(out / "latencia_por_verificacao.csv")
    assert len(rows) == 8 and sum(int(r["genuine"]) for r in rows) == 4 and {r["fold"] for r in rows} == {"0"}
    assert {float(r["cnn_cpu_total_ms"]) for r in rows} == {5.0} and {float(r["cnn_auto_total_ms"]) for r in rows} == {9.0}
    assert {float(r["openiris_total_ms"]) for r in rows} == {601.0}
    assert [r["openiris_probe_ok"] for r in rows].count("false") == 1
    summary = json.loads((out / "latencia.json").read_text(encoding="utf-8"))
    assert summary["template_bytes"] == {SYSTEM_A: 64, SYSTEM_B: 4096} and summary["fold"] == 0
    assert summary["systems"]["cnn_auto"]["device"] == "gpu" and summary["systems"]["openiris"]["n_complete"] == 7
    assert summary["systems"]["openiris"]["total_ms"]["p50"] == pytest.approx(601.0)
    # retomada: nada é medido de novo; --force mede tudo outra vez
    assert e1_run.step_latency(cfg, 0, force=False)[0] == "skipped" and counters == {"a": 2, "b": 1}
    assert e1_run.step_latency(cfg, 0, force=True)[0] == "done" and counters == {"a": 4, "b": 2}
    # modelo retreinado: a latência do sistema A é medida de novo, a do B é reaproveitada
    fake_model(cfg, 0, best_epoch=7)
    e1_run.step_latency(cfg, 0, force=False)
    assert counters == {"a": 6, "b": 2}


# ----------------------------------------------------------------------------
# F16: seleção do modelo entre todas as épocas (sensibilidade)
# ----------------------------------------------------------------------------

def test_all_epochs_selection_rule():
    base = {"best_epoch": 70, "val_eer": 0.05, "val_eer_during_training": 0.05, "warmup_best_epoch": 9,
            "warmup_best_file": "warmup_best.keras", "selected_during_warmup": False}
    assert e1_run.all_epochs_selection({**base, "warmup_best_val_eer": 0.08})["source"] == "primary"
    chosen = e1_run.all_epochs_selection({**base, "warmup_best_val_eer": 0.04})
    assert chosen["source"] == "warmup" and chosen["model_file"] == "warmup_best.keras" and chosen["epoch"] == 9
    # empate: a época mais antiga (a do aquecimento), como na contabilidade do treino
    assert e1_run.all_epochs_selection({**base, "warmup_best_val_eer": 0.05})["source"] == "warmup"
    # treino que terminou no aquecimento: o modelo do fold já é o melhor do aquecimento
    assert e1_run.all_epochs_selection({**base, "warmup_best_val_eer": 0.01, "selected_during_warmup": True,
                                        "warmup_best_file": "model.keras"})["source"] == "primary"
    assert e1_run.all_epochs_selection({**base, "warmup_best_val_eer": None})["source"] == "primary"


def test_score_a_all_epochs_step(cfg, monkeypatch):
    sha = fake_model(cfg, 0, warmup_best_val_eer=0.5, warmup_best_epoch=3, warmup_best_file="warmup_best.keras")
    status, detail = e1_run.step_score_a_all_epochs(cfg, 0, force=False, device=None)
    assert status == "skipped" and detail["selection"]["source"] == "primary"   # o aquecimento perde: nada a fazer
    name = layout.thousand_pairset_name("test", 0)
    system = e1_run.all_epochs_system(cfg)
    assert system == "cnn_all_epochs" and not common.scores_file(cfg, 0, system, name).exists()

    sha = fake_model(cfg, 0, warmup_best_val_eer=0.01, warmup_best_epoch=3, warmup_best_file="warmup_best.keras")
    (layout.e1_dir(cfg, 0) / "warmup_best.keras").write_bytes(b"modelo-do-aquecimento")
    calls: list[list[str]] = []

    def fake_run(command, cwd=None, env=None):
        calls.append(list(command))
        assert command[command.index("--embed-model") + 1] == "warmup_best.keras"
        pairs = layout.load_pairs(cfg, name)
        emb = np.random.default_rng(1).normal(size=(len(pairs.image_ids), 8)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        meta = {"fold": 0, "model_sha256": layout.file_sha256(layout.e1_dir(cfg, 0) / "warmup_best.keras"),
                "device": "cpu", "seconds": 0.1}
        np.savez_compressed(Path(command[command.index("--out") + 1]), image_ids=pairs.image_ids.astype(np.str_),
                            embeddings=emb, meta=np.asarray(json.dumps(meta)))

    monkeypatch.setattr(common, "run_command", fake_run)
    status, detail = e1_run.step_score_a_all_epochs(cfg, 0, force=False, device="cpu")
    assert status == "done" and len(calls) == 1 and calls[0][-2:] == ["--device", "cpu"]
    score, meta = common.load_scores(common.scores_file(cfg, 0, system, name))
    assert score.shape == (layout.load_pairs(cfg, name).n_pairs,) and meta["primary_model_sha256"] == sha
    assert meta["selection"]["source"] == "warmup" and meta["fold"] == 0
    assert e1_run.step_score_a_all_epochs(cfg, 0, force=False, device=None)[0] == "skipped" and len(calls) == 1


# ----------------------------------------------------------------------------
# Sistema B: motivo de codes.npz desatualizado (F11) e --workers (F10)
# ----------------------------------------------------------------------------

def test_codes_reason_and_workers_forwarding(cfg, monkeypatch):
    from irisauth.baseline import extract as extract_mod
    from irisauth.baseline.codes import codes_file

    current, _, reason = e1_run._codes_current(cfg, "interval")
    assert not current and "não existe" in reason
    manifest = layout.load_manifest(cfg, "interval")
    path = codes_file(cfg, "interval")
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(meta):
        n = len(manifest)
        np.savez_compressed(path, image_ids=manifest["image_id"].to_numpy().astype(np.str_), ok=np.ones(n, bool),
                            iris_codes=np.zeros((n, 4), np.uint8), mask_codes=np.zeros((n, 4), np.uint8),
                            code_shape=np.asarray([2, 2, 2, 2], np.int32), error=np.full(n, "", dtype=np.str_),
                            extract_ms=np.ones(n, np.float32), meta=np.asarray(json.dumps(meta)))

    ids_sha = layout.ids_sha256(manifest["image_id"].tolist())
    write({"limit": None, "manifest_sha256": "manifesto-antigo", "image_ids_sha256": ids_sha})
    current, _, reason = e1_run._codes_current(cfg, "interval")
    assert not current and "só atualiza os metadados" in reason
    write({"limit": None, "manifest_sha256": "x", "image_ids_sha256": "outras-imagens"})
    assert "outras imagens" in e1_run._codes_current(cfg, "interval")[2]
    sha = layout.file_sha256(layout.manifest_path(cfg, "interval"))
    write({"limit": 3, "manifest_sha256": sha, "image_ids_sha256": ids_sha})
    assert "parcial" in e1_run._codes_current(cfg, "interval")[2]
    write({"limit": None, "manifest_sha256": sha, "image_ids_sha256": ids_sha})
    assert e1_run._codes_current(cfg, "interval")[0] is True

    seen = []

    def fake_extract(cfg_, dataset, *, force=False, workers=None, **kwargs):
        seen.append((dataset, workers))
        write({"limit": None, "manifest_sha256": layout.file_sha256(layout.manifest_path(cfg, dataset)),
               "image_ids_sha256": layout.ids_sha256(layout.load_manifest(cfg, dataset)["image_id"].tolist())})
        return path

    monkeypatch.setattr(extract_mod, "extract_dataset", fake_extract)
    monkeypatch.setattr(e1_run, "_codes_current",
                        lambda cfg_, dataset: (dataset == "interval", {}, "teste") if not seen else (True, {}, "atual"))
    status, _ = e1_run.step_extract_b(cfg, force=False, workers=2)
    assert status == "done" and seen == [("thousand", 2)]


def test_steplog_keeps_real_duration(tmp_path):
    steplog = e1_run.StepLog(tmp_path / "steps.json")
    steplog.record("train", "done", 123.4, {"best_epoch": 7})
    steplog.record("train", "skipped", 0.1, {"best_epoch": 7})
    entry = e1_run.StepLog(tmp_path / "steps.json").data["steps"]["train"]
    assert entry["status"] == "done" and entry["seconds"] == 123.4 and entry["last_status"] == "skipped"
    steplog.record("train", "failed", 2.0, {"error": "x"})
    assert e1_run.StepLog(tmp_path / "steps.json").data["steps"]["train"]["status"] == "failed"


# ----------------------------------------------------------------------------
# Variantes do sistema A (exploratórias; docs/variantes.md)
# ----------------------------------------------------------------------------

VARIANT = "resnet50"


@pytest.fixture()
def vcfg(cfg, tmp_path):
    """Variante ``resnet50`` escrita sobre o perfil do teste (pesos aleatórios: nada é lido nem baixado)."""
    from irisauth.models.variants import load_variant_config

    data = {
        "_base_": "../e1.yaml",
        "variant": VARIANT,
        "model": {"backbone": "resnet50", "embedding_activation": "linear", "head_dropout": 0.4, "pretrained": None},
        "train": {"learning_rate": 0.0001, "frozen_backbone": {"epochs": 2, "learning_rate": 0.001}},
        "arcface": {"margin_hold_epochs": 2, "margin_warmup_epochs": 1},
    }
    path = tmp_path / "variants" / f"{VARIANT}.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_variant_config(path)


def _tree(base: Path) -> dict:
    return {str(p.relative_to(base)): p.stat().st_mtime_ns for p in sorted(base.rglob("*")) if p.is_file()} \
        if base.is_dir() else {}


def test_variant_runs_only_system_a_and_reuses_the_primary_open_iris_scores(cfg, vcfg):
    assert e1_run._systems(vcfg) == (VARIANT,) and e1_run._systems(cfg) == (SYSTEM_A, SYSTEM_B)
    fake_scores_b(cfg, 0)                                   # escores do open-iris do tratamento PRINCIPAL
    sha = fake_model(vcfg, 0)
    fake_embeddings(vcfg, 0, sha)
    primary = layout.e1_primary_dir(cfg, 0)
    before = _tree(primary)
    summary = e1_run.run(vcfg, folds=[0], steps=["score_a", "metrics"])
    assert summary["failed_folds"] == [] and summary["variant"] == VARIANT and summary["exploratory"] is True
    assert _tree(primary) == before                         # o tratamento principal não foi tocado
    vdir = layout.e1_dir(vcfg, 0)
    assert vdir == Path(cfg.paths.artifacts) / "e1_variantes" / VARIANT / "fold0"
    for name in common.e1_pairsets(cfg, 0):
        score, meta = common.load_scores(vdir / f"scores_{VARIANT}_{name}.npz")
        assert meta["system"] == VARIANT and meta["variant"] == VARIANT and meta["exploratory"] is True
        assert not (vdir / f"scores_{SYSTEM_B}_{name}.npz").exists()
    results = common.fold_results_dir(vcfg, 0)
    assert results == Path(cfg.paths.results) / "e1_variantes" / VARIANT / "fold0"
    written = sorted(p.name for p in results.glob("metrics_*.json"))
    assert written == sorted(f"metrics_{VARIANT}_{name}.json" for name in common.e1_pairsets(cfg, 0))
    payload = json.loads((results / written[0]).read_text(encoding="utf-8"))
    assert payload["exploratory"] is True and payload["variant"] == VARIANT and "exploratória" in payload["system_label"]
    assert {r["system"] for r in read_csv(results / "metricas.csv")} == {VARIANT}
    marker = json.loads((common.e1_results_dir(vcfg) / e1_run.VARIANT_MARKER).read_text(encoding="utf-8"))
    assert marker["variant"] == VARIANT and marker["exploratory"] is True
    assert marker["base_profile"] == str(Path(cfg.config_path).resolve())
    assert not (common.e1_results_dir(cfg) / "fold0").exists()   # nada nos resultados do principal

    # sem --steps: as etapas do sistema B não entram; pedidas explicitamente, são recusadas
    assert "extract_b" not in e1_run.VARIANT_STEPS and "score_b" not in e1_run.VARIANT_STEPS
    for steps in (["score_b"], ["extract_b", "metrics"]):
        with pytest.raises(ValueError, match="só executa as etapas do sistema A"):
            e1_run.run(vcfg, folds=[0], steps=steps)
    # o modelo principal NÃO é aceito no lugar do da variante (impressões digitais diferentes)
    from irisauth.models.train import assert_model_matches_partition

    fake_model(cfg, 0)
    primary_meta = json.loads((layout.e1_primary_dir(cfg, 0) / "model_meta.json").read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match="NÃO será reaproveitado"):
        assert_model_matches_partition(vcfg, 0, meta=primary_meta)


def test_variant_default_steps_never_touch_system_b(vcfg, monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(common, "run_command", lambda command, cwd=None, env=None: calls.append(list(command)))
    monkeypatch.setattr(e1_run, "step_env", lambda cfg_: ("done", {}))

    def boom(*args, **kwargs):
        raise AssertionError("uma variante não executa etapas do sistema B")

    monkeypatch.setattr(e1_run, "step_extract_b", boom)
    monkeypatch.setattr(e1_run, "step_score_b", boom)
    summary = e1_run.run(vcfg, folds=[0])
    assert summary["steps"] == [s for s in e1_run.DEFAULT_STEPS if s in e1_run.VARIANT_STEPS]
    assert "FileNotFoundError" in summary["per_fold"]["0"]["error"]          # sem modelo da variante
    assert not any("irisauth.models.train" in c for command in calls for c in command)


def test_variant_from_the_cli_and_subprocesses_use_the_variant_file(cfg, vcfg, monkeypatch):
    seen: dict = {}

    def fake_run(cfg_, **kwargs):
        seen.update(variant=cfg_.variant, config=Path(cfg_.config_path))
        return {"per_fold": {}, "failed_folds": []}

    monkeypatch.setattr(e1_run, "run", fake_run)
    assert e1_run.main(["--config", str(cfg.config_path), "--variant", VARIANT, "--steps", "metrics"]) == 0
    assert seen == {"variant": VARIANT, "config": Path(vcfg.config_path)}
    seen.clear()
    assert e1_run.main(["--config", str(vcfg.config_path), "--steps", "metrics"]) == 0
    assert seen["variant"] == VARIANT
    assert e1_run.main(["--config", str(vcfg.config_path), "--variant", "outra"]) == 1
    assert e1_run.main(["--config", str(cfg.config_path), "--variant", "inexistente"]) == 1
    # o treino da variante é lançado com o ARQUIVO da variante (o subprocesso grava em e1_variantes/)
    commands: list[list[str]] = []
    monkeypatch.setattr(common, "run_command", lambda command, cwd=None, env=None: commands.append(list(command)))
    monkeypatch.setattr(e1_run, "_read_model_meta", lambda cfg_, fold: {"fold": fold})
    e1_run.step_train(vcfg, 0, force=False, epochs=4, device="cpu")
    assert commands[0][commands[0].index("--config") + 1] == str(vcfg.config_path)


def test_incompatible_variant_is_refused(cfg, tmp_path):
    from irisauth.models.variants import load_variant_config

    path = tmp_path / "variants" / "muda_protocolo.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump({"_base_": "../e1.yaml", "variant": "muda_protocolo",
                                    "protocol": {"max_impostor_pairs": {"interval_all": 10}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        load_variant_config(path)
    with pytest.raises(ValueError, match="protocol"):
        e1_run.run(load_config(path), steps=["metrics"])


def test_variant_latency_measures_only_system_a(cfg, vcfg, monkeypatch):
    counters = {"a": 0, "b": 0}

    def fake_run(command, cwd=None, env=None):
        counters["a"] += 1
        config = load_config(command[command.index("--config") + 1])
        tasks = json.loads(Path(command[command.index("--tasks") + 1]).read_text(encoding="utf-8"))["pairs"]
        n = len(tasks)
        total = np.full(n, 7.0)
        save_latency(Path(command[command.index("--out") + 1]), {
            "probe_ids": [t["probe"]["image_id"] for t in tasks],
            "enrolled_ids": [t["enrolled"]["image_id"] for t in tasks],
            "total_ms": total, "preprocess_ms": total * 0.2, "embed_ms": total * 0.7, "match_ms": total * 0.1,
            "read_ms": np.ones(n), "probe_ok": np.ones(n, bool), "enrolled_ok": np.ones(n, bool),
            "similarity": np.zeros(n),
            "meta": {"system": layout.system_a_name(config), "profile": cfg.profile, "device": {"device": "cpu"},
                     "model_sha256": layout.file_sha256(layout.e1_dir(config, 0) / "model.keras"),
                     "created_at": "agora"},
        })

    def fake_measure(cfg_, dataset, pairs, *, system, warmup, **kwargs):
        counters["b"] += 1
        n = len(pairs)
        return {
            "probe_ids": np.asarray([p[0] for p in pairs]), "enrolled_ids": np.asarray([p[1] for p in pairs]),
            "extract_ms": np.full(n, 600.0), "match_ms": np.full(n, 1.0), "total_ms": np.full(n, 601.0),
            "read_ms": np.ones(n), "probe_ok": np.ones(n, bool), "enrolled_ok": np.ones(n, bool),
            "similarity": np.zeros(n, np.float32), "meta": {"system": system, "dataset": dataset, "warmup": warmup},
        }

    monkeypatch.setattr(common, "run_command", fake_run)
    monkeypatch.setattr("irisauth.baseline.latency.measure_latency", fake_measure)
    fake_model(vcfg, 0)
    # sem a medição do open-iris do principal: só o sistema A da variante
    status, detail = e1_run.step_latency(vcfg, 0, force=False)
    assert status == "done" and counters == {"a": 2, "b": 0} and set(detail) >= {f"{VARIANT}_cpu", f"{VARIANT}_auto"}
    rows = read_csv(common.fold_results_dir(vcfg, 0) / "latencia_por_verificacao.csv")
    assert {float(r[f"{VARIANT}_cpu_total_ms"]) for r in rows} == {7.0} and "openiris_total_ms" not in rows[0]
    summary = json.loads((common.fold_results_dir(vcfg, 0) / "latencia.json").read_text(encoding="utf-8"))
    assert summary["template_bytes"] == {VARIANT: 64} and summary["exploratory"] is True
    assert e1_run.latency_file(vcfg, 0, VARIANT, layout.thousand_pairset_name("test", 0), "cpu").parent \
        == layout.e1_dir(vcfg, 0)
    # o principal mede o open-iris; a variante passa a juntar essa medição (mesmas verificações), sem medir B
    fake_model(cfg, 0)
    e1_run.step_latency(cfg, 0, force=False)
    assert counters == {"a": 4, "b": 1}
    e1_run.step_latency(vcfg, 0, force=True)
    assert counters == {"a": 6, "b": 1}
    rows = read_csv(common.fold_results_dir(vcfg, 0) / "latencia_por_verificacao.csv")
    assert {float(r["openiris_total_ms"]) for r in rows} == {601.0}
    summary = json.loads((common.fold_results_dir(vcfg, 0) / "latencia.json").read_text(encoding="utf-8"))
    assert summary["template_bytes"] == {VARIANT: 64, SYSTEM_B: 4096}
