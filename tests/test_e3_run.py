"""E3: parâmetros, partições por fold, detector e execução ponta a ponta no perfil de fumaça miniatura (CPU).

Os treinos aqui duram poucas épocas e servem só para verificar o encanamento.
No perfil miniatura as "genuínas" e os "ataques" vêm do mesmo gerador, então o
detector não tem o que aprender; a orientação do escore (maior = genuína) é
verificada à parte, em imagens fabricadas facilmente separáveis.

A repetição é o FOLD. O perfil miniatura compartilhado (``smoke_cfg``) tem só 4 classes
sintéticas para 5 folds, o que não basta para dar a cada fold um bloco de teste próprio do
Syn; por isso este módulo gera o seu perfil miniatura, com 10 classes sintéticas (por fold:
2 de teste, 2 de validação e 6 de treino, como os indivíduos do Thousand).
"""
from __future__ import annotations

import csv
import dataclasses
import json

import numpy as np
import pytest
import yaml

FOLD = 0
FOLD_SEED = 11  # protocol.fold_seeds[0]; difere do índice do fold de propósito
E3_FAST = {"e3": {"epochs": 2, "early_stopping_patience": 2, "n_boot": 50, "audit_sample": 6,
                  "apcer_targets": [0.1, 0.05]}}


@pytest.fixture(scope="module", autouse=True)
def _tf_cpu():
    from irisauth.config import configure_tensorflow

    try:
        configure_tensorflow(device="cpu")
    except RuntimeError:
        pass


@pytest.fixture(scope="module")
def e3_cfg_path(smoke_cfg_path, tmp_path_factory):
    """Perfil miniatura próprio do E3 (10 classes sintéticas), com dados, partições e pares preparados."""
    from irisauth.config import load_config
    from irisauth.data import prepare

    base = tmp_path_factory.mktemp("e3")
    profile = {
        "_base_": str(smoke_cfg_path),
        "paths": {
            "raw": str(base / "data" / "raw"), "manifests": str(base / "data" / "manifests"),
            "splits": str(base / "data" / "splits"), "pairs": str(base / "data" / "pairs"),
            "artifacts": str(base / "artifacts"), "results": str(base / "results"),
        },
        "synthetic": {"syn": {"classes": 10}},
        **E3_FAST,
    }
    path = base / "e3_tiny.yaml"
    path.write_text(yaml.safe_dump(profile, sort_keys=False, allow_unicode=True), encoding="utf-8")
    prepare.prepare(load_config(path))
    return path


@pytest.fixture(scope="module")
def e3_cfg(e3_cfg_path):
    from irisauth.config import load_config

    return load_config(e3_cfg_path)


@pytest.fixture(scope="module")
def executed(e3_cfg):
    from irisauth.experiments import e3_run

    summary = e3_run.run(e3_cfg, folds=[FOLD], device="cpu", command="pytest")
    return e3_cfg, summary


def _with(cfg, **sections):
    """Recarrega a configuração de ``cfg`` com seções sobrepostas (mesmos caminhos)."""
    from irisauth.config import load_config

    return load_config(cfg.config_path, overrides={"paths": {k: str(v) for k, v in cfg.paths.items()},
                                                   **sections})


# --------------------------------------------------------------------------- #
# Parâmetros e partições
# --------------------------------------------------------------------------- #
def test_settings_defaults_and_validation(smoke_cfg, smoke_cfg_path):
    from irisauth.config import load_config
    from irisauth.experiments.e3_data import settings_from_config

    settings = settings_from_config(smoke_cfg)
    assert settings.bona_fide_dataset == "thousand" and settings.attack_dataset == "syn"
    assert settings.generalization_datasets == ("interval",)
    assert settings.primary_threshold == "eer" and settings.threshold_placement == "midpoint"
    assert settings_from_config(smoke_cfg, epochs=3).epochs == 3
    for bad in ({"epocas": 3}, {"attack_dataset": "thousand"}, {"generalization_datasets": ["thousand"]},
                {"primary_threshold": "apcer_0.5"}, {"apcer_targets": [0.1, 0.1]}, {"apcer_targets": [1.5]},
                {"threshold_placement": "meio"}, {"batch_size": 1}, {"attack_dataset": "inexistente"}):
        with pytest.raises(ValueError):
            settings_from_config(load_config(smoke_cfg_path, overrides={"e3": bad}))


def test_full_and_smoke_profiles_enable_e3(repo_root):
    from irisauth.config import load_config
    from irisauth.experiments.e3_data import settings_from_config

    settings = settings_from_config(load_config(repo_root / "configs" / "full.yaml"))
    assert settings.enabled is True  # decisão do autor: o E3 entra na campanha (validação cruzada por fold)
    assert settings.n_boot == 1000 and settings.apcer_targets == (0.1, 0.05, 0.01)
    assert settings_from_config(load_config(repo_root / "configs" / "smoke.yaml")).enabled is True


def test_syn_val_size_follows_the_thousand_proportion():
    from irisauth.experiments.e3_data import syn_val_size

    assert syn_val_size(1000, 1000, 80) == 80   # perfil completo
    assert syn_val_size(20, 40, 4) == 2         # perfil de fumaça
    assert syn_val_size(10, 10, 2) == 2         # perfil miniatura deste módulo
    assert syn_val_size(3, 1000, 80) == 1       # nunca menos de 1
    with pytest.raises(ValueError):
        syn_val_size(0, 10, 2)


def test_partition_uses_the_e1_fold_and_the_documented_syn_construction(e3_cfg):
    from irisauth.data import layout, load_manifest
    from irisauth.data.splits import make_folds
    from irisauth.experiments.e3_data import PARTS, attack_folds, build_partition, partition_sha256

    n_folds = layout.n_folds(e3_cfg)
    classes = sorted(set(load_manifest(e3_cfg, "syn")["class_id"]))
    assert len(classes) == 10
    # Construção documentada: make_folds sobre as classes, com protocol.cv; validação proporcional.
    expected = make_folds(classes, n_folds, int(e3_cfg.protocol.cv.partition_seed), 2, dataset="syn")
    assert attack_folds(e3_cfg) == expected
    seen_test: list[str] = []
    for k in range(n_folds):  # todos os folds da partição, não só os de protocol.folds
        part = build_partition(e3_cfg, k)
        split = layout.load_split(e3_cfg, k)
        assert part["fold"] == k and part["n_folds"] == n_folds and "seed" not in part
        for name in PARTS:
            assert part["bona_fide"][name] == sorted(split[f"{name}_subjects"])  # a mesma partição do E1
            assert part["attack"][name] == expected[k][f"{name}_subjects"]
        for group in ("bona_fide", "attack"):
            sets = [set(part[group][name]) for name in PARTS]
            assert all(sets) and not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        assert set().union(*(part["attack"][name] for name in PARTS)) == set(classes)
        assert [len(part["attack"][name]) for name in PARTS] == [6, 2, 2]
        seen_test += part["attack"]["test"]
        assert partition_sha256(build_partition(e3_cfg, k)) == partition_sha256(part)  # determinística
    # Cada classe sintética é teste em exatamente um fold.
    assert sorted(seen_test) == classes
    assert partition_sha256(build_partition(e3_cfg, 0)) != partition_sha256(build_partition(e3_cfg, 1))
    # A partição não depende da semente do fold (só de protocol.cv e da lista de classes).
    reseeded = _with(e3_cfg, protocol={"fold_seeds": [97, 89, 83, 79, 73]})
    assert partition_sha256(build_partition(reseeded, 0)) == partition_sha256(build_partition(e3_cfg, 0))
    with pytest.raises(ValueError, match="fold"):
        build_partition(e3_cfg, 11)  # a semente do fold não é índice de fold


def test_partition_refuses_too_few_synthetic_classes(smoke_cfg):
    from irisauth.experiments.e3_data import build_partition

    # O perfil miniatura compartilhado tem 4 classes sintéticas para 5 folds.
    with pytest.raises(ValueError, match="E3: não é possível dividir as 4 classes de syn em 5 folds"):
        build_partition(smoke_cfg, 0)


def test_load_data_labels_clusters_and_generalization(e3_cfg):
    from irisauth.data import load_manifest
    from irisauth.experiments.e3_data import build_partition, image_statistics, load_data

    data = load_data(e3_cfg, FOLD)
    part = build_partition(e3_cfg, FOLD)
    height, width = e3_cfg.preprocess.height, e3_cfg.preprocess.width
    seen = set()
    for name, images in (("train", data.train), ("val", data.val), ("test", data.test)):
        assert images.x.shape == (len(images), height, width) and images.x.dtype == np.uint8
        bona = images.label == 1
        assert bona.any() and (~bona).any()
        assert set(images.dataset[bona]) == {"thousand"} and set(images.dataset[~bona]) == {"syn"}
        assert {c.split(":")[1] for c in images.cluster[bona]} == set(part["bona_fide"][name])
        assert set(images.cluster[~bona]) == set(part["attack"][name])
        assert all(i.startswith("thousand/") for i in images.image_ids[bona])
        assert all(i.startswith("syn/") for i in images.image_ids[~bona])
        assert not seen & set(images.cluster)  # nenhum indivíduo/classe em duas partições
        seen |= set(images.cluster)
        assert images.boxes.shape == (len(images), 4)
    assert data.provenance["fold"] == FOLD
    interval = data.generalization["interval"]
    assert len(interval) == len(load_manifest(e3_cfg, "interval")) and set(interval.label) == {1}
    assert not seen & set(interval.cluster)
    # A área útil do Interval (320x280) no quadro difere da do Thousand/Syn (640x480).
    assert tuple(interval.boxes[0]) != tuple(data.test.boxes[0])
    stats = image_statistics(data.val)
    assert set(stats) == {"mean", "std", "laplacian_var", "file_bytes"}
    assert all(v.shape == (len(data.val),) and np.all(np.isfinite(v)) for v in stats.values())
    partial = load_data(e3_cfg, FOLD, parts=("val", "test"), generalization=False)
    assert len(partial.train) == 0 and len(partial.val) == len(data.val) and partial.generalization == {}


def test_artifact_audit_reports_each_dataset(e3_cfg):
    from irisauth.experiments.e3_data import artifact_audit

    audit = artifact_audit(e3_cfg)
    assert list(audit) == ["thousand", "syn", "interval"]
    assert audit["thousand"]["resolutions"] == {"640x480": audit["thousand"]["images"]}
    assert audit["interval"]["resolutions"] == {"320x280": audit["interval"]["images"]}
    assert audit["interval"]["content_boxes"] != audit["thousand"]["content_boxes"]
    for info in audit.values():
        assert info["file_bytes"]["n"] == info["images"] and info["file_bytes"]["median"] > 0
        assert info["sample"]["formats"] == {"JPEG": info["sample"]["n"]}
        assert sum(info["sample"]["jpeg_quantization_signatures"].values()) == info["sample"]["n"]


def test_training_fingerprint_covers_fold_seed_and_model_but_not_unrelated_sections(e3_cfg):
    from irisauth.experiments.e3_data import settings_from_config
    from irisauth.experiments.e3_run import training_fingerprint

    def fp(cfg, fold=FOLD):
        return training_fingerprint(cfg, fold, settings_from_config(cfg))[0]

    base = fp(e3_cfg)
    assert fp(e3_cfg, 1) != base
    # Semente do fold, modelo e parâmetros de treino do E3 mudam o modelo treinado.
    assert fp(_with(e3_cfg, protocol={"fold_seeds": [12, 23, 37, 53, 71]})) != base
    assert fp(_with(e3_cfg, model={"bn_momentum": 0.5})) != base
    assert fp(_with(e3_cfg, e3={**E3_FAST["e3"], "learning_rate": 0.0005})) != base
    # Seções não relacionadas e parâmetros só de análise do E3 não mudam.
    assert fp(_with(e3_cfg, e1={"n_boot": 7}, e2={"n_boot": 7})) == base
    assert fp(_with(e3_cfg, e3={**E3_FAST["e3"], "n_boot": 30, "ci_level": 0.9})) == base
    assert fp(_with(e3_cfg, protocol={"fold_seeds": [11, 23, 37, 53, 99]})) == base  # semente de outro fold


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
def _fabricated_images(n_clusters, per_cluster, label, rng, prefix, size=128):
    """Genuínas: textura suave. Ataques: a mesma textura com listras verticais marcadas."""
    import cv2

    from irisauth.experiments.e3_data import ImageSet

    images, clusters = [], []
    for c in range(n_clusters):
        for _ in range(per_cluster):
            img = cv2.GaussianBlur(rng.normal(150, 30, (size, size)).astype(np.float32), (0, 0), 2.0)
            if label == 0:
                img += 40 * np.sign(np.sin(np.arange(size) / 4.0))[None, :]
            images.append(np.clip(img, 0, 255).astype(np.uint8))
            clusters.append(f"{prefix}:{c}")
    n = len(images)
    return ImageSet(
        x=np.stack(images), label=np.full(n, label, np.int8),
        image_ids=np.array([f"{prefix}/{i}" for i in range(n)]), cluster=np.array(clusters),
        dataset=np.full(n, prefix), boxes=np.tile(np.array([0, 0, size, size], np.int32), (n, 1)),
    )


def test_detector_learns_and_scores_bona_fide_higher(smoke_cfg):
    """Num problema fácil o detector aprende e o logit das GENUÍNAS é o maior (orientação do escore)."""
    import keras

    from irisauth.experiments import e3_metrics, e3_model
    from irisauth.experiments.e3_data import _concat, settings_from_config
    from irisauth.models.augment import AugmentConfig
    from irisauth.models.modelspec import ModelSpec

    rng = np.random.default_rng(0)
    train = _concat([_fabricated_images(6, 8, 1, rng, "b"), _fabricated_images(3, 8, 0, rng, "a")])
    val = _concat([_fabricated_images(3, 8, 1, rng, "bv"), _fabricated_images(2, 8, 0, rng, "av")])
    settings = dataclasses.replace(settings_from_config(smoke_cfg), epochs=6, batch_size=16,
                                   early_stopping_patience=6, log_every_steps=0)
    spec = ModelSpec(height=128, width=128, bn_momentum=0.8)
    keras.utils.set_random_seed(1)
    model, history, info = e3_model.train_detector(train, val, spec, settings, AugmentConfig(), seed=1)
    assert model.output_shape == (None, 1)
    assert info["class_weights"] == {"bona_fide": pytest.approx(0.75), "attack": pytest.approx(1.5)}
    assert len(history) == info["epochs_run"] <= 6 and history[info["best_epoch"] - 1]["is_best"] == 1
    assert set(history[0]) == set(e3_model.HISTORY_COLUMNS)
    logits = e3_model.predict_logits(model, val.x, batch_size=16)
    bona, attack = logits[val.label == 1], logits[val.label == 0]
    assert bona.mean() > attack.mean()
    thresholds = e3_metrics.validation_thresholds(bona, attack, (0.1,))
    assert thresholds["eer"]["val_d_eer"] <= 0.2
    # O modelo devolvido é o da melhor época segundo (D-EER de validação, perda de validação).
    best = min(history, key=lambda h: (h["val_d_eer"], h["val_loss"]))
    assert best["epoch"] == info["best_epoch"]
    assert e3_model.balanced_bce(logits, val.label) == pytest.approx(best["val_loss"], rel=1e-4, abs=1e-5)


def test_class_weights_and_balanced_loss():
    from irisauth.experiments.e3_model import balanced_bce, class_weights

    label = np.array([1] * 30 + [0] * 10)
    weights = class_weights(label)
    assert weights[1] * 30 == pytest.approx(weights[0] * 10)  # as duas classes pesam o mesmo
    assert class_weights(label, balance=False) == {1: 1.0, 0: 1.0}
    with pytest.raises(ValueError):
        class_weights(np.ones(5, dtype=int))
    assert balanced_bce(np.zeros(4), np.array([1, 1, 0, 0])) == pytest.approx(np.log(2))
    assert balanced_bce(np.array([20.0, -20.0]), np.array([1, 0])) < 1e-6
    assert balanced_bce(np.array([-20.0, 20.0]), np.array([1, 0])) > 19


# --------------------------------------------------------------------------- #
# Execução ponta a ponta (perfil miniatura; verificação de encanamento)
# --------------------------------------------------------------------------- #
def test_run_writes_artifacts_and_report(executed):
    from irisauth.data import layout
    from irisauth.experiments import e3_run
    from irisauth.experiments.e3_data import e3_dir, results_dir

    cfg, summary = executed
    out = e3_dir(cfg, FOLD)
    assert out == cfg.paths.artifacts / "e3" / layout.rep_tag(FOLD) and out.name == "fold0"
    for name in ("model.keras", "train_meta.json", "history.csv", "partition.json", "scores.npz", "train.log"):
        assert (out / name).is_file(), name
    meta = json.loads((out / "train_meta.json").read_text(encoding="utf-8"))
    assert meta["synthetic_data"] is True and meta["profile"] == "smoke"
    assert meta["fold"] == FOLD and meta["fold_seed"] == FOLD_SEED and meta["keras_seed"] == FOLD_SEED
    assert meta["n_folds"] == layout.n_folds(cfg) and "seed" not in meta
    assert "code_id" in meta and "code_dir" in meta
    assert meta["epochs_run"] <= 2 and meta["device"]["device"] == "cpu"
    assert meta["labels"] == {"bona_fide": 1, "attack": 0}
    with (out / "history.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == meta["epochs_run"]

    scores, scores_meta = e3_run.load_scores(out / "scores.npz")
    assert set(np.unique(scores["part"])) == {"val", "test", "gen:interval"}
    assert not np.any(scores["part"] == "train")  # o treino não é pontuado; o teste não entra no treino
    assert scores["score"].dtype == np.float32 and np.all(np.isfinite(scores["score"]))
    assert set(scores["label"][scores["part"] == "gen:interval"]) == {1}
    assert scores_meta["signature"]["model_sha256"] == meta["model_sha256"]
    assert scores_meta["fold"] == FOLD and scores_meta["fold_seed"] == FOLD_SEED
    partition = json.loads((out / "partition.json").read_text(encoding="utf-8"))
    assert partition["fold"] == FOLD
    test_clusters = set(scores["cluster"][scores["part"] == "test"])
    assert test_clusters == {f"thousand:{s}" for s in partition["bona_fide"]["test"]} | set(partition["attack"]["test"])

    results = results_dir(cfg)
    for name in ("e3_metricas_por_fold.csv", "e3_resumo.csv", "e3_tabelas.md", "e3_tabelas.tex",
                 "e3_summary.json", "fig/e3_det.pdf", "fig/e3_det.png", "fig/e3_escores_fold0.png",
                 "fig/e3_escores_interval_fold0.pdf"):
        assert (results / name).is_file(), name
    assert not [p for p in (cfg.paths.artifacts / "e3").rglob("*") if "seed" in p.name]
    assert not [p for p in results.rglob("*") if "seed" in p.name]
    loaded = json.loads((results / "e3_summary.json").read_text(encoding="utf-8"),
                        parse_constant=lambda c: pytest.fail(f"JSON não estrito: {c}"))
    assert loaded["warning"].startswith("PERFIL DE FUMAÇA")
    assert loaded["folds"] == [FOLD] and loaded["missing_folds"] == [1]
    assert loaded["fold_seeds"] == {"0": 11, "1": 23} and loaded["e3_enabled_in_config"] is True
    assert summary["folds"] == [FOLD]
    analysis = loaded["per_fold"][0]
    assert analysis["fold"] == FOLD and analysis["fold_seed"] == FOLD_SEED
    assert set(analysis["thresholds"]) == {"eer", "apcer_0.1", "apcer_0.05"}
    assert set(analysis["test"]["operating_points"]["eer"]) == {"threshold", "apcer", "bpcer"}
    assert "interval" in analysis["generalization"]
    assert set(analysis["controls"]) == {"mean", "std", "laplacian_var", "file_bytes"}
    assert set(loaded["artifact_audit"]) == {"thousand", "syn", "interval"}
    tables = (results / "e3_tabelas.md").read_text(encoding="utf-8")
    assert "PERFIL DE FUMAÇA" in tables and "Folds analisados: Fold 1." in tables


def test_rerun_reuses_model_and_scores(executed):
    from irisauth.experiments import e3_run
    from irisauth.experiments.e3_data import e3_dir

    cfg, first = executed
    out = e3_dir(cfg, FOLD)
    stamps = {name: (out / name).stat().st_mtime_ns for name in ("model.keras", "scores.npz", "train_meta.json")}
    again = e3_run.run(cfg, folds=[FOLD], device="cpu", command="pytest")
    assert {name: (out / name).stat().st_mtime_ns for name in stamps} == stamps
    report_only = e3_run.run(cfg, report_only=True, figures=False, command="pytest")
    assert {name: (out / name).stat().st_mtime_ns for name in stamps} == stamps
    # A análise é determinística: mesmos limiares, estimativas e intervalos.
    for other in (again, report_only):
        assert other["per_fold"][0]["thresholds"] == first["per_fold"][0]["thresholds"]
        assert other["per_fold"][0]["test"] == first["per_fold"][0]["test"]
    # Uma seção não relacionada (e1) não invalida o modelo nem os escores.
    unrelated = e3_run.run(_with(cfg, e1={"n_boot": 7}), report_only=True, figures=False, command="pytest")
    assert unrelated["folds"] == [FOLD]


def test_changed_configuration_requires_force(executed):
    from irisauth.experiments import e3_run

    cfg, _ = executed
    changed = _with(cfg, e3={**E3_FAST["e3"], "learning_rate": 0.0005})
    with pytest.raises(RuntimeError, match="--force"):
        e3_run.run(changed, folds=[FOLD], device="cpu", command="pytest")
    # Sem treinar de novo, o fold não entra no relatório dessa outra configuração.
    with pytest.raises(RuntimeError, match="nenhum fold"):
        e3_run.run(changed, report_only=True, command="pytest")
    # A semente do fold também define o modelo.
    with pytest.raises(RuntimeError, match="nenhum fold"):
        e3_run.run(_with(cfg, protocol={"fold_seeds": [12, 23, 37, 53, 71]}), report_only=True, command="pytest")
    # Parâmetros só de análise (bootstrap) não invalidam o modelo.
    summary = e3_run.run(_with(cfg, e3={**E3_FAST["e3"], "n_boot": 30}), report_only=True, figures=False,
                         command="pytest")
    assert summary["per_fold"][0]["bootstrap"]["n_boot"] == 30


def test_old_scheme_outputs_are_refused(e3_cfg, tmp_path):
    from irisauth.experiments import e3_run
    from irisauth.experiments.e3_data import old_scheme_outputs

    cfg = _with(e3_cfg, paths={**{k: str(v) for k, v in e3_cfg.paths.items()},
                               "artifacts": str(tmp_path / "artifacts"), "results": str(tmp_path / "results")})
    assert old_scheme_outputs(cfg) == []
    stale = tmp_path / "artifacts" / "e3" / "seed11"
    stale.mkdir(parents=True)
    old_fig = tmp_path / "results" / "e3" / "fig" / "e3_escores_seed11.png"
    old_fig.parent.mkdir(parents=True)
    old_fig.write_bytes(b"x")
    assert old_scheme_outputs(cfg) == sorted([stale, old_fig])
    with pytest.raises(RuntimeError, match="esquema antigo"):
        e3_run.run(cfg, report_only=True, command="pytest")
    assert stale.is_dir() and old_fig.is_file()  # recusa sem apagar nada


def test_cli_errors(e3_cfg_path):
    from irisauth.experiments import e3_run

    # Índice fora de range(n_folds) (por exemplo, a semente do fold no lugar do índice).
    assert e3_run.main(["--config", str(e3_cfg_path), "--folds", "11", "--device", "cpu"]) == 1
    # Fold válido, mas fora de protocol.folds.
    assert e3_run.main(["--config", str(e3_cfg_path), "--folds", "3", "--device", "cpu"]) == 1
    assert e3_run.main(["--config", str(e3_cfg_path.with_name("nao_existe.yaml"))]) == 1
    with pytest.raises(SystemExit):  # a opção antiga não existe mais
        e3_run.main(["--config", str(e3_cfg_path), "--seeds", "11"])
