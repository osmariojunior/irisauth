"""Experimento-ponte (``docs/experimento_ponte.md``): a prova de conceito reproduzida em conjunto FECHADO.

Sem rede e sem pesos pré-treinados. Os treinos usam o perfil miniatura (dados SINTÉTICOS, CPU, 1 ou 2
épocas): só verificam o encanamento (partição do notebook, regras dos callbacks, retomada, recusa,
métricas, predições brutas e relatório). Nenhum número daqui é resultado.
"""
from __future__ import annotations

import fcntl
import json
import os

import numpy as np
import pytest

NOTEBOOK_SEED = 1190652
# Impressão digital do treino dos modelos principais (perfil completo, fold 0): a seção ponte não pode mudá-la.
FULL_FOLD0_FINGERPRINT = "ad8743c2f4509cb53163629464c8f6588777598d007e4e8a4c677c8d6c2c1811"
NOTEBOOK_RULES = {"early_stopping_patience": 10, "reduce_lr_patience": 7, "reduce_lr_factor": 0.1,
                  "reduce_lr_min_delta": 0.0001}


@pytest.fixture(scope="module")
def ponte_cfg_path(tmp_path_factory):
    """Perfil miniatura próprio do módulo, já com o cache de imagens (o experimento-ponte não gera cache)."""
    from conftest import write_tiny_profile

    from irisauth.config import load_config
    from irisauth.data import prepare

    base = tmp_path_factory.mktemp("ponte")
    path = write_tiny_profile(base)
    prepare.prepare(load_config(path), cache=True)
    return path


@pytest.fixture(scope="module")
def ponte_cfg(ponte_cfg_path):
    from irisauth.config import load_config

    return load_config(ponte_cfg_path)


@pytest.fixture(scope="module")
def tf_cpu():
    from irisauth.config import configure_tensorflow

    try:
        configure_tensorflow(device="cpu")
    except RuntimeError:
        pass


def _cfg(path, **ponte):
    from irisauth.config import load_config

    return load_config(path, overrides={"ponte": ponte} if ponte else None)


# ----------------------------------------------------------------------------
# Configuração, partição e impressão digital (sem TensorFlow)
# ----------------------------------------------------------------------------

def test_settings_are_the_notebook_values(repo_root):
    from irisauth.config import load_config
    from irisauth.experiments import ponte_run as p

    full = load_config(repo_root / "configs" / "full.yaml")
    s = p.ponte_settings(full)
    assert s["seeds"][0] == NOTEBOOK_SEED and len(s["seeds"]) == 3
    assert {k: s[k] for k in p.NOTEBOOK_TRAINING} == p.NOTEBOOK_TRAINING
    assert (s["expected_images"], s["expected_classes"]) == (20000, 2000)
    assert p.notebook_differences(p.ponte_model_spec(full), s) == []
    smoke = load_config(repo_root / "configs" / "smoke.yaml")
    assert p.ponte_settings(smoke)["epochs"] == 2
    assert "ponte.epochs = 2 (notebook: 100)" in p.notebook_differences(p.ponte_model_spec(smoke),
                                                                         p.ponte_settings(smoke))
    for bad in ({"seeds": []}, {"seeds": [1, 1]}, {"seeds": [-1]}, {"train_fraction": 0.95},
                {"reduce_lr_factor": 1.0}, {"epochs": 0}, {"dataset": "interval"}, {"ci_level": 1.0}):
        with pytest.raises(ValueError):
            p.ponte_settings(load_config(repo_root / "configs" / "smoke.yaml", overrides={"ponte": bad}))
    with pytest.raises(ValueError, match="poc_cnn"):
        p.ponte_model_spec(load_config(repo_root / "configs" / "smoke.yaml",
                                       overrides={"model": {"backbone": "resnet50", "pretrained": None}}))
    assert p.seed_tag(NOTEBOOK_SEED) == "semente1190652"
    # o train.log é um handler do logger "irisauth": com python -m, __name__ seria "__main__" e ficaria fora dele
    assert p.log.name.startswith("irisauth.")
    with pytest.raises(ValueError):
        p.seed_tag(True)


def test_notebook_split_is_split_dataset_of_the_notebook():
    from irisauth.experiments.ponte_run import notebook_split

    split = notebook_split(20000, NOTEBOOK_SEED)
    # o código do notebook, literalmente (estado global do numpy)
    np.random.seed(1190652)
    indices = np.arange(20000)
    np.random.shuffle(indices)
    assert np.array_equal(split["train"], indices[:16000])
    assert np.array_equal(split["val"], indices[16000:18000])
    assert np.array_equal(split["test"], indices[18000:])
    union = np.concatenate([split["train"], split["val"], split["test"]])
    assert np.array_equal(np.sort(union), np.arange(20000))
    small = notebook_split(80, 7)
    assert [small[k].size for k in ("train", "val", "test")] == [64, 8, 8]
    assert not np.array_equal(small["test"], notebook_split(80, 8)["test"])
    with pytest.raises(ValueError):
        notebook_split(2, 7)


def test_ponte_section_does_not_change_the_training_fingerprint(ponte_cfg_path, repo_root):
    from irisauth.config import load_config
    from irisauth.data import layout
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload

    base = training_fingerprint_payload(_cfg(ponte_cfg_path), 0)
    changed = training_fingerprint_payload(_cfg(ponte_cfg_path, epochs=7, seeds=[3], batch_size=8), 0)
    assert fingerprint_of(base) == fingerprint_of(changed)
    full = load_config(repo_root / "configs" / "full.yaml")
    if not (layout.split_path(full, 0).is_file() and layout.manifest_path(full, "thousand").is_file()
            and layout.pairs_path(full, layout.thousand_pairset_name("val", 0)).is_file()):
        pytest.skip("dados do perfil completo ausentes nesta máquina")
    assert fingerprint_of(training_fingerprint_payload(full, 0)) == FULL_FOLD0_FINGERPRINT


def test_data_labels_and_run_fingerprint(ponte_cfg_path):
    from irisauth.experiments import ponte_run as p
    from irisauth.models.train import fingerprint_of

    cfg = _cfg(ponte_cfg_path)
    s = p.ponte_settings(cfg)
    data = p.load_ponte_data(cfg, s, load_images=False)
    assert data.images is None and data.n_images == 80 and data.n_classes == 20
    assert data.classes == sorted(data.classes) and list(data.image_ids) == sorted(data.image_ids)
    assert [data.classes[k] for k in data.labels] == list(data.class_ids)
    summary = p.split_summary(data, p.notebook_split(data.n_images, NOTEBOOK_SEED))
    assert (summary["n_train"], summary["n_val"], summary["n_test"]) == (64, 8, 8)
    assert summary["classes_without_test"] == 20 - summary["classes_in_test"]
    fp = fingerprint_of(p.run_fingerprint_payload(cfg, s, NOTEBOOK_SEED, data))
    assert fp != fingerprint_of(p.run_fingerprint_payload(cfg, s, 7, data))
    other = _cfg(ponte_cfg_path, batch_size=16)
    assert fp != fingerprint_of(p.run_fingerprint_payload(other, p.ponte_settings(other), NOTEBOOK_SEED, data))
    # parâmetros só da avaliação não mudam o modelo
    evals = _cfg(ponte_cfg_path, n_boot=10, top_k=3)
    assert fp == fingerprint_of(p.run_fingerprint_payload(evals, p.ponte_settings(evals), NOTEBOOK_SEED, data))
    with pytest.raises(ValueError, match="expected_images"):
        p.load_ponte_data(_cfg(ponte_cfg_path, expected_images=20000), load_images=False)
    with pytest.raises(ValueError, match="expected_classes"):
        p.load_ponte_data(_cfg(ponte_cfg_path, expected_classes=2000), load_images=False)


def test_dry_run_plans_without_writing(ponte_cfg_path, capsys, monkeypatch):
    from irisauth.experiments import ponte_run as p

    # setup_logging() da CLI prenderia um StreamHandler ao stderr capturado DESTE teste (fechado depois dele)
    monkeypatch.setattr(p, "setup_logging", lambda *a, **k: None)
    cfg = _cfg(ponte_cfg_path)
    assert p.main(["--config", str(ponte_cfg_path), "--dry-run", "--seeds", "99"]) == 0
    out = capsys.readouterr().out
    assert "conjunto FECHADO" in out and "semente 99: treinar do zero" in out and "64/8/8" in out
    assert not p.run_dir(cfg, 99).exists() and not (p.ponte_results_dir(cfg) / "semente99").exists()


# ----------------------------------------------------------------------------
# Métricas e bootstrap (sem TensorFlow)
# ----------------------------------------------------------------------------

def test_classification_metrics_match_scikit_learn():
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    from irisauth.experiments.ponte_run import classification_metrics

    rng = np.random.default_rng(3)
    c = 30
    y = rng.integers(0, c - 5, size=400)              # 5 classes sem suporte
    yp = np.where(rng.random(400) < 0.6, y, rng.integers(0, c, size=400))
    m = classification_metrics(y, yp, c)
    labels = np.unique(y)
    for average in ("macro", "weighted"):
        prec, rec, f1, _ = precision_recall_fscore_support(y, yp, labels=labels, average=average, zero_division=0)
        assert m[f"precision_{average}"] == pytest.approx(prec, abs=1e-12)
        assert m[f"recall_{average}"] == pytest.approx(rec, abs=1e-12)
        assert m[f"f1_{average}"] == pytest.approx(f1, abs=1e-12)
    prec, rec, f1, _ = precision_recall_fscore_support(y, yp, average="micro", zero_division=0)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, yp))
    assert m["precision_micro"] == m["recall_micro"] == m["f1_micro"] == pytest.approx(prec) == pytest.approx(rec)
    assert m["n_classes_evaluated"] == labels.size
    # multiplicidades = repetir as linhas
    w = rng.integers(0, 3, size=400)
    weighted = classification_metrics(y, yp, c, weights=w)
    repeated = classification_metrics(np.repeat(y, w), np.repeat(yp, w), c)
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "n_classes_evaluated"):
        assert weighted[key] == pytest.approx(repeated[key], abs=1e-12)


def test_macro_conventions_match_scikit_learn_both_ways():
    from sklearn.metrics import precision_recall_fscore_support

    from irisauth.experiments.ponte_report import macro_conventions

    rng = np.random.default_rng(5)
    y = rng.integers(0, 20, size=300)                  # classes 20..29 só aparecem como predição
    yp = np.where(rng.random(300) < 0.7, y, rng.integers(0, 30, size=300))
    out = macro_conventions([f"c{v}" for v in y], [f"c{v}" for v in yp])
    labels = np.unique(y)
    for key, kwargs in (("present", {"labels": labels}), ("sklearn", {})):
        prec, rec, f1, _ = precision_recall_fscore_support(y, yp, average="macro", zero_division=0, **kwargs)
        assert out[key]["precision_macro"] == pytest.approx(prec, abs=1e-12)
        assert out[key]["recall_macro"] == pytest.approx(rec, abs=1e-12)
        assert out[key]["f1_macro"] == pytest.approx(f1, abs=1e-12)
    assert out["n_classes_with_test"] == labels.size and out["n_classes_union"] == np.union1d(y, yp).size
    assert out["predicted_outside_support"] == pytest.approx(np.mean(~np.isin(yp, labels)))
    assert out["sklearn"]["f1_macro"] < out["present"]["f1_macro"]
    with pytest.raises(ValueError):
        macro_conventions(["a"], ["a", "b"])


def test_identical_to_train_by_hand():
    from irisauth.experiments.ponte_report import identical_to_train

    ids = ["i0", "i1", "i2", "i3", "i4"]
    classes = ["A", "A", "B", "B", "A"]
    hashes = ["h0", "h1", "h0", "h2", "h1"]
    out = identical_to_train(ids, classes, hashes, train=[0, 1], test=[2, 3, 4])
    assert out == {"same_class": ["i4"], "any_class": ["i2", "i4"]}   # i2 é idêntica a i0, mas de outra classe


def test_prediction_checks_and_reading_from_saved_predictions(tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace

    from irisauth.experiments import ponte_report as r
    from irisauth.experiments.ponte_run import notebook_split

    n, seed = 40, NOTEBOOK_SEED
    split = notebook_split(n, seed, 0.8, 0.1)
    classes = [f"c{k % 4}" for k in range(n)]
    hashes = [f"h{k}" for k in range(n)]
    test = [int(i) for i in split["test"]]
    twin = next(int(i) for i in split["train"] if classes[int(i)] == classes[test[0]])
    hashes[test[0]] = hashes[twin]                               # uma imagem de teste idêntica a uma de treino
    data = SimpleNamespace(n_images=n, image_ids=np.array([f"img{k}" for k in range(n)]),
                           class_ids=np.array(classes), content_sha256=np.array(hashes))
    monkeypatch.setattr(r, "run_results_dir", lambda cfg, s: tmp_path / f"semente{s}")
    out_dir = tmp_path / f"semente{seed}"
    out_dir.mkdir()
    for model in r.EVAL_MODELS:
        with (out_dir / f"predicoes_teste_{model}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["image_id", "true_class", "pred_class", "correct"])
            for j, i in enumerate(test):
                pred = classes[i] if j != 1 else "c9"            # um erro, numa classe sem imagem de teste
                writer.writerow([f"img{i}", classes[i], pred, str(pred == classes[i])])
    settings = {"train_fraction": 0.8, "val_fraction": 0.1}
    checks = r.prediction_checks(None, {seed: {"models": {}}}, settings, data=data)
    entry = checks[str(seed)]
    assert entry["identical_same_class"] == 1 and entry["identical_image_ids"] == [f"img{test[0]}"]
    final = entry["models"]["final"]
    assert final["accuracy"] == pytest.approx(3 / 4) and final["identical_correct"] == 1
    assert final["accuracy_without_identical"] == pytest.approx(2 / 3) and final["n_without_identical"] == 3
    assert final["n_classes_union"] == final["n_classes_with_test"] + 1
    assert final["predicted_outside_support"] == pytest.approx(1 / 4)

    summary = {
        "reference_seed": seed, "seeds_done": [seed], "seeds_planned": [seed, 7], "prediction_checks": checks,
        "per_seed": {str(seed): {"models": {"final": {
            "metrics": {"accuracy": 0.9235},
            "bootstrap": {"accuracy": {"ci_low": 0.912, "ci_high": 0.9355, "n_boot": 1000}}}}}},
    }
    text = "\n".join(r.reading_paragraphs(summary))
    assert r.NOT_PAIRED_NOTE in text and "não é pareada" in text
    assert "[91,20; 93,55]%" in text and "[91,2; 93,6]%" in text      # 93,55 arredonda para 93,6
    assert "estão dentro desse intervalo" in text and "nada mais que isso" in text
    assert "padrão do scikit-learn" in text and "Arquivos idênticos: 1 imagem de teste é arquivo idêntico" in text and "(-8,33 p.p.)" in text
    assert "Sementes: 1 de 2 concluídas" in text and "faixa" in text
    assert r._round_half_up(0.9355, 1) == "93,6" and r._round_half_up(0.91125, 2) == "91,13"
    table = r._conventions_table(summary)
    assert table["name"] == "tab_ponte_convencoes" and len(table["rows"]) == 2
    assert all(len(row) == len(table["headers"]) for row in table["rows"])


def test_top_k_log_loss_and_bootstrap():
    from irisauth.experiments.ponte_run import bootstrap_classification, classification_metrics, per_image_arrays

    probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6], [0.4, 0.4, 0.2], [0.1, 0.2, 0.7]], dtype=np.float32)
    y = np.array([0, 1, 1, 0])
    arrays = per_image_arrays(y, probs, top_k=2)
    assert arrays["pred"].tolist() == [0, 2, 0, 2]          # empate (linha 3): o primeiro índice, como argmax
    assert arrays["top_k"][2].tolist() == [0, 1]
    assert arrays["top_k_hit"].tolist() == [True, False, True, False]
    m = classification_metrics(y, arrays["pred"], 3, arrays["top_k_hit"], arrays["p_true"])
    assert m["accuracy"] == 0.25 and m["top_k_accuracy"] == 0.5
    assert m["log_loss"] == pytest.approx(-np.mean(np.log([0.5, 0.2, 0.4, 0.1])), rel=1e-6)

    rng = np.random.default_rng(5)
    y = rng.integers(0, 10, size=200)
    probs = rng.dirichlet(np.ones(10), size=200).astype(np.float32)
    arrays = per_image_arrays(y, probs, top_k=5)
    args = (y, arrays["pred"], 10, arrays["top_k_hit"], arrays["p_true"], 100)
    a = bootstrap_classification(*args, seed=[1, 2], ci_level=0.9)
    b = bootstrap_classification(*args, seed=[1, 2], ci_level=0.9)
    assert a == b and set(a) >= {"accuracy", "top_k_accuracy", "f1_macro", "f1_weighted", "log_loss"}
    for est in a.values():
        assert est["n_boot"] == 100 and est["ci_low"] <= est["ci_high"] and est["ci_level"] == 0.9
    assert a["accuracy"]["ci_low"] <= a["accuracy"]["estimate"] <= a["accuracy"]["ci_high"]
    assert bootstrap_classification(*args, seed=[1, 3])["accuracy"] != a["accuracy"]


# ----------------------------------------------------------------------------
# Regras dos callbacks do notebook
# ----------------------------------------------------------------------------

def _run_rules(losses, lr=0.0010000000474974513, rules=NOTEBOOK_RULES):
    from irisauth.experiments.ponte_run import callback_step, new_callback_state

    state = new_callback_state(lr)
    trace = []
    for epoch, value in enumerate(losses, start=1):
        state, events = callback_step(state, epoch, value, rules)
        trace.append((events, float(np.float32(state["learning_rate"]))))
        if events["stop"]:
            break
    return state, trace


def test_callback_rules_reproduce_the_notebook_log():
    """Melhor val_loss na época 69 e nenhuma melhora depois: redução da taxa na 76 e parada na 79 (como no log)."""
    losses = [3.0 - 0.01 * k for k in range(69)]       # melhora a cada época até a 69
    losses += [3.0] * 40
    state, trace = _run_rules(losses)
    assert len(trace) == 79 and state["stopped_epoch"] == 79
    assert state["best_epoch"] == 69 and state["lr_reductions"] == [76]
    assert state["learning_rate"] == pytest.approx(1.0000000474974514e-04, rel=1e-12)
    # melhora menor que min_delta conta para a parada antecipada, não para a redução da taxa
    tiny = [1.0] + [1.0 - 1e-5 * k for k in range(1, 12)]
    state, trace = _run_rules(tiny)
    assert state["stopped_epoch"] is None and state["lr_reductions"] == [8] and state["best_epoch"] == 12
    # val_loss não finito nunca é melhora
    state, _ = _run_rules([1.0, float("nan"), 0.5])
    assert state["best_epoch"] == 3 and state["es_wait"] == 0


def test_callback_rules_match_the_keras_callbacks(tf_cpu):
    import keras

    model = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0010000000474974513), loss="mse")
    model.optimizer.build(model.trainable_variables)
    rng = np.random.default_rng(11)
    # Passos contínuos: melhoras grandes, melhoras menores que min_delta, empates exatos e pioras. (Empates no
    # limite da precisão de float32 podem decidir diferente entre versões do Keras; ficam fora do teste.)
    for trial in range(6):
        kind = rng.integers(0, 4, size=60)
        magnitude = np.where(kind == 0, rng.uniform(0.005, 0.02, 60),
                             np.where(kind == 1, rng.uniform(1e-6, 9e-5, 60), rng.uniform(0.001, 0.01, 60)))
        steps = np.where(kind == 0, -magnitude, np.where(kind == 1, -magnitude, np.where(kind == 2, 0.0, magnitude)))
        losses = [float(np.float32(v)) for v in np.cumsum(steps) + 0.5]
        model.optimizer.learning_rate = 0.0010000000474974513
        es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, verbose=0, mode="min")
        rlr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=7, verbose=0,
                                                min_delta=1e-4, mode="min")
        for cb in (es, rlr):
            cb.set_model(model)
            cb.on_train_begin()
        model.stop_training = False
        keras_trace = []
        for epoch, value in enumerate(losses):
            logs = {"val_loss": float(value)}
            es.on_epoch_end(epoch, logs)
            rlr.on_epoch_end(epoch, dict(logs))
            keras_trace.append(float(np.asarray(model.optimizer.learning_rate)))
            if model.stop_training:
                break
        state, trace = _run_rules(losses)
        assert len(trace) == len(keras_trace), trial
        assert [lr for _, lr in trace] == pytest.approx(keras_trace, rel=1e-6), trial
        assert (state["stopped_epoch"] is not None) == bool(model.stop_training), trial


# ----------------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------------

def test_model_is_the_notebook_architecture(tf_cpu):
    from irisauth.experiments.ponte_run import NOTEBOOK_PARAMS_2000, NOTEBOOK_TRAINABLE_PARAMS_2000, build_ponte_model
    from irisauth.models.modelspec import ModelSpec

    model = build_ponte_model(ModelSpec(), 2000)
    trainable = sum(int(np.prod(v.shape)) for v in model.trainable_weights)
    assert model.count_params() == NOTEBOOK_PARAMS_2000 and trainable == NOTEBOOK_TRAINABLE_PARAMS_2000
    names = [layer.name for layer in model.layers]
    assert "EmbeddingBN" not in names and names[-2:] == ["Dense1", "SoftmaxClasses"]
    assert model.get_layer("SoftmaxClasses").activation.__name__ == "softmax"
    assert model.loss == "sparse_categorical_crossentropy"
    assert float(np.asarray(model.optimizer.learning_rate)) == pytest.approx(0.001)
    out = model.predict_on_batch(np.zeros((2, 150, 150, 1), dtype=np.float32))
    assert out.shape == (2, 2000) and np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


# ----------------------------------------------------------------------------
# Treino, retomada, recusa, avaliação e relatório (perfil miniatura, CPU)
# ----------------------------------------------------------------------------

def test_train_evaluate_report_and_reuse(ponte_cfg_path, tf_cpu):
    from irisauth.experiments import ponte_report, ponte_run as p

    cfg = _cfg(ponte_cfg_path, seeds=[NOTEBOOK_SEED, 7], n_boot=50)
    out = p.run_ponte(cfg, seeds=[NOTEBOOK_SEED], device="cpu")
    run = p.run_dir(cfg, NOTEBOOK_SEED)
    meta = json.loads((run / p.META_FILENAME).read_text(encoding="utf-8"))
    assert meta["status"] == "complete" and meta["exploratory"] and meta["closed_set"]
    assert meta["training"]["epochs_done"] == 2 and meta["training"]["stop_reason"] == "max_epochs"
    assert not (run / p.CHECKPOINT_DIRNAME).exists()
    for name in p.MODEL_FILES.values():
        assert (run / name).is_file()
    assert len((run / p.HISTORY_FILENAME).read_text(encoding="utf-8").strip().splitlines()) == 3
    with np.load(run / "predicoes_teste_final.npz") as npz:
        assert npz["probabilities"].shape == (8, 20) and npz["image_ids"].shape == (8,)
        assert np.allclose(npz["probabilities"].sum(axis=1), 1.0, atol=1e-5)
    metrics = json.loads((p.run_results_dir(cfg, NOTEBOOK_SEED) / p.METRICS_FILENAME).read_text(encoding="utf-8"))
    assert metrics["closed_set_note"] == p.CLOSED_SET_NOTE and metrics["primary_model"] == "final"
    assert set(metrics["models"]) == set(p.EVAL_MODELS)
    final = metrics["models"]["final"]
    assert final["bootstrap"]["accuracy"]["n_boot"] == 50
    assert final["metrics"]["precision_micro"] == final["metrics"]["accuracy"]
    assert "ponte.epochs = 2 (notebook: 100)" in metrics["differences_from_notebook"]
    rows = (p.run_results_dir(cfg, NOTEBOOK_SEED) / "predicoes_teste_final.csv").read_text(encoding="utf-8")
    assert len(rows.strip().splitlines()) == 9 and "top_k_classes" in rows.splitlines()[0]

    # relatório (semente 7 pedida mas não concluída: análise parcial)
    summary = out["report"]["summary"]
    assert summary["exploratory"] and summary["closed_set"] and summary["partial"]
    assert summary["seeds_done"] == [NOTEBOOK_SEED] and summary["reference_seed"] == NOTEBOOK_SEED
    results = p.ponte_results_dir(cfg)
    text = (results / "ponte_relatorio.md").read_text(encoding="utf-8")
    assert p.CLOSED_SET_NOTE in text and "NÃO são comparáveis ao EER" in text
    assert "ATENÇÃO" in text and "DADOS SINTÉTICOS" in text   # perfil de fumaça: não é resultado
    table = (results / "tabelas" / "tab_ponte_comparacao.md").read_text(encoding="utf-8")
    assert "92,50" in table and "90,70*" in table and "94,30*" in table and "não calculado" in table
    assert "exploratório" in table and "conjunto fechado" in table.lower()
    tex = (results / "tabelas" / "tab_ponte_comparacao.tex").read_text(encoding="utf-8")
    assert "EXPLORATORIO" in tex and r"\begin{table}" in tex
    assert (results / "csv" / "ponte_metricas.csv").is_file()
    assert "## Leitura dos números" in text and "não é pareada" in text
    conventions = (results / "tabelas" / "tab_ponte_convencoes.md").read_text(encoding="utf-8")
    assert "F1 macro (padrão scikit-learn)" in conventions and "F1 macro (classes com teste)" in conventions
    assert (results / "figuras" / f"fig_ponte_treino_semente{NOTEBOOK_SEED}.png").is_file()
    data = json.loads((results / "ponte_summary.json").read_text(encoding="utf-8"))
    assert data["notebook_reference"]["test_accuracy"] == 0.925 and "precision" in data["article_not_reproducible"]
    checks = data["prediction_checks"][str(NOTEBOOK_SEED)]
    final_check = checks["models"]["final"]
    assert final_check["present"]["f1_macro"] == pytest.approx(final["metrics"]["f1_macro"], abs=1e-12)
    assert final_check["sklearn"]["f1_macro"] <= final_check["present"]["f1_macro"] + 1e-12
    assert final_check["accuracy"] == pytest.approx(final["metrics"]["accuracy"])
    assert checks["identical_any_class"] == metrics["split"]["test_identical_to_train"] >= checks["identical_same_class"]
    assert data["reading"] and data["not_paired_note"] == ponte_report.NOT_PAIRED_NOTE

    # reaproveitamento: mesma impressão digital = nada é refeito
    before = meta["finished_at"]
    again = p.train_run(cfg, NOTEBOOK_SEED, tf_info={})
    assert again["finished_at"] == before
    assert p.evaluate_run(cfg, NOTEBOOK_SEED)["generated_at"] == metrics["generated_at"]

    # outra configuração: recusa (sem --force) e arquiva (com --force)
    other = _cfg(ponte_cfg_path, seeds=[NOTEBOOK_SEED], epochs=1)
    with pytest.raises(RuntimeError, match="training.epochs"):
        p.train_run(other, NOTEBOOK_SEED, tf_info={})
    with pytest.raises(RuntimeError, match="outra configuração"):
        p.evaluate_run(other, NOTEBOOK_SEED)
    meta2 = p.train_run(other, NOTEBOOK_SEED, force=True, tf_info={})
    assert meta2["training"]["epochs_done"] == 1
    assert any((run / p.ATTEMPTS_DIRNAME).iterdir())

    # métricas de outra impressão digital ficam fora do relatório
    runs, warnings_ = ponte_report.collect(cfg)
    assert NOTEBOOK_SEED not in runs and any("não correspondem ao modelo gravado" in w for w in warnings_)
    runs, warnings_ = ponte_report.collect(other)
    assert NOTEBOOK_SEED not in runs and any("outra configuração" in w for w in warnings_)


def test_interrupted_training_resumes_from_the_checkpoint(ponte_cfg_path, tf_cpu, monkeypatch):
    from irisauth.experiments import ponte_run as p

    seed = 21
    cfg = _cfg(ponte_cfg_path, seeds=[seed], epochs=2)
    original = p._save_checkpoint
    calls = {"n": 0}

    def interrupt_after_first(out_dir, model, state, improved):
        original(out_dir, model, state, improved)
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt("simulação de queda depois da época 1")

    monkeypatch.setattr(p, "_save_checkpoint", interrupt_after_first)
    with pytest.raises(KeyboardInterrupt):
        p.train_run(cfg, seed, tf_info={})
    run = p.run_dir(cfg, seed)
    assert (run / p.CHECKPOINT_DIRNAME / "state.json").is_file() and not (run / p.META_FILENAME).exists()
    meta = p.train_run(cfg, seed, tf_info={})
    assert meta["training"]["epochs_done"] == 2 and meta["training"]["resumed_at_epochs"] == [1]
    history = (run / p.HISTORY_FILENAME).read_text(encoding="utf-8").strip().splitlines()
    assert [line.split(",")[0] for line in history[1:]] == ["1", "2"]
    train_log = (run / p.LOG_FILENAME).read_text(encoding="utf-8")
    assert "retomando depois da época 1" in train_log and "época 2/2" in train_log
    # checkpoint de outra configuração: recusa
    monkeypatch.setattr(p, "_save_checkpoint", original)
    calls["n"] = 0
    seed2 = 22
    cfg2 = _cfg(ponte_cfg_path, seeds=[seed2], epochs=2)
    monkeypatch.setattr(p, "_save_checkpoint", interrupt_after_first)
    with pytest.raises(KeyboardInterrupt):
        p.train_run(cfg2, seed2, tf_info={})
    with pytest.raises(RuntimeError, match="outra configuração"):
        p.train_run(_cfg(ponte_cfg_path, seeds=[seed2], epochs=2, batch_size=16), seed2, tf_info={})


def test_training_lock_is_shared_with_the_system_a_training(ponte_cfg_path, tf_cpu):
    from irisauth.experiments import ponte_run as p
    from irisauth.models.train import lock_path

    cfg = _cfg(ponte_cfg_path, seeds=[31])
    path = lock_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="treino em andamento"):
            p.train_run(cfg, 31, tf_info={})
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert not p.run_dir(cfg, 31).exists()
