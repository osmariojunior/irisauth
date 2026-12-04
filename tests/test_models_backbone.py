"""Backbone do sistema A: fidelidade à arquitetura da prova de conceito e modelos derivados."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest


@pytest.fixture(scope="module", autouse=True)
def _tf_cpu():
    from irisauth.config import configure_tensorflow

    try:
        configure_tensorflow(device="cpu")
    except RuntimeError:
        pass


@pytest.fixture(scope="module")
def poc_reference(repo_root):
    """CNN do notebook (porta literal mantida em scripts/env_report.py), usada como referência."""
    spec = importlib.util.spec_from_file_location("env_report_ref", repo_root / "scripts" / "env_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_poc_cnn(input_shape=(150, 150, 1), num_classes=2000)


def _describe(layer) -> tuple:
    """Resumo comparável de uma camada (tipo + hiperparâmetros relevantes)."""
    cfg = layer.get_config()
    kind = type(layer).__name__
    if kind == "Conv2D":
        return (kind, cfg["filters"], tuple(cfg["kernel_size"]), cfg["padding"], cfg["activation"], tuple(cfg["strides"]))
    if kind == "BatchNormalization":
        return (kind, cfg["axis"] if isinstance(cfg["axis"], int) else tuple(cfg["axis"]))
    if kind == "MaxPooling2D":
        return (kind, tuple(cfg["pool_size"]), cfg["padding"])
    if kind == "GaussianNoise":
        return (kind, cfg["stddev"])
    if kind == "Dropout":
        return (kind, cfg["rate"])
    if kind == "Dense":
        return (kind, cfg["units"], cfg["activation"])
    return (kind,)


def test_feature_extractor_is_identical_to_the_notebook(poc_reference):
    from irisauth.models.backbone import ModelSpec, build_backbone

    backbone = build_backbone(ModelSpec())
    ours = [_describe(l) for l in backbone.layers if type(l).__name__ != "InputLayer"]
    theirs = [_describe(l) for l in poc_reference.layers if type(l).__name__ != "InputLayer"]
    # Tudo até a Dense1 (inclusive) é igual; o notebook termina em Dense(2000, softmax),
    # aqui termina no BatchNormalization do embedding.
    assert ours[:-1] == theirs[:-1]
    assert theirs[-1] == ("Dense", 2000, "softmax")
    assert ours[-1][0] == "BatchNormalization"
    names_ours = [l.name for l in backbone.layers if type(l).__name__ not in ("InputLayer", "Flatten")]
    names_theirs = [l.name for l in poc_reference.layers if type(l).__name__ not in ("InputLayer", "Flatten")]
    assert names_ours[:-1] == names_theirs[:-1]
    assert names_ours[-1] == "EmbeddingBN"
    # mesmos pesos treináveis até a Dense1
    shapes_ours = [tuple(w.shape) for l in backbone.layers[:-1] for w in l.weights]
    shapes_theirs = [tuple(w.shape) for l in poc_reference.layers[:-1] for w in l.weights]
    assert shapes_ours == shapes_theirs


def test_leaky_relu_slope_matches_keras_string_activation():
    import keras

    out = np.asarray(keras.activations.get("leaky_relu")(np.array([-1.0, 2.0], dtype=np.float32)))
    np.testing.assert_allclose(out, [-0.2, 2.0], atol=1e-6)   # inclinação 0,2 (ativação por string, como no notebook)


@pytest.mark.parametrize("side", [150, 128])
def test_builds_and_outputs_unit_norm(side):
    from irisauth.models.backbone import ModelSpec, build_models

    spec = ModelSpec(height=side, width=side)
    trainer, inference, head = build_models(spec, num_classes=30, scale=30.0, margin=0.5)
    assert inference.input_shape == (None, side, side, 1)
    assert inference.output_shape == (None, 128)
    assert trainer.output_names == ["arcface", "cosine"]
    assert list(trainer.output_shape) == [(None, 30), (None, 30)]
    x = np.random.default_rng(0).random((5, side, side, 1), dtype=np.float32)
    emb = np.asarray(inference(x, training=False))
    assert emb.shape == (5, 128) and emb.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    labels = np.arange(5, dtype=np.int32)
    out = trainer([x, labels], training=False)
    logits, cosine = np.asarray(out["arcface"]), np.asarray(out["cosine"])
    assert logits.shape == (5, 30) and np.all(np.isfinite(logits))
    # as duas saídas só diferem no logit da classe correta (onde a margem é aplicada)
    mask = np.ones_like(logits, dtype=bool)
    mask[np.arange(5), labels] = False
    np.testing.assert_allclose(logits[mask], cosine[mask], atol=1e-5)
    assert np.all(logits[~mask] < cosine[~mask])
    assert np.all(np.abs(cosine) <= 30.0 + 1e-4)
    assert head.get_margin() == pytest.approx(0.5)


def test_rejects_too_small_input_and_bad_spec():
    from irisauth.models.backbone import ModelSpec

    with pytest.raises(ValueError):
        ModelSpec(height=100, width=150)
    with pytest.raises(ValueError):
        ModelSpec(dropout_rates=(0.1, 0.2))
    with pytest.raises(ValueError):
        ModelSpec(bn_momentum=1.0)


def test_spec_from_config_honours_config(smoke_cfg):
    from irisauth.models.backbone import build_backbone
    from irisauth.models.modelspec import model_spec_from_config

    spec = model_spec_from_config(smoke_cfg)
    assert spec.input_shape == (150, 150, 1)
    assert spec.embedding_dim == 128
    assert spec.bn_momentum == pytest.approx(0.9)          # sobreposição do perfil de fumaça
    assert spec.dropout_rates == (0.1, 0.1, 0.25, 0.25, 0.25, 0.45, 0.5)
    assert spec.gaussian_noise == pytest.approx(0.1)
    backbone = build_backbone(spec)
    momenta = {l.momentum for l in backbone.layers if type(l).__name__ == "BatchNormalization"}
    assert momenta == {0.9}


def test_configurable_embedding_dim_dropout_and_noise():
    from irisauth.models.backbone import ModelSpec, build_backbone

    spec = ModelSpec(embedding_dim=64, gaussian_noise=0.0, dropout_rates=(0.0,) * 7, embedding_activation="linear")
    backbone = build_backbone(spec)
    kinds = [type(l).__name__ for l in backbone.layers]
    assert "GaussianNoise" not in kinds and "Dropout" not in kinds
    assert backbone.output_shape == (None, 64)
    assert backbone.get_layer("Dense1").get_config()["activation"] == "linear"


def test_training_and_inference_models_share_weights():
    from irisauth.models.backbone import ModelSpec, build_models

    trainer, inference, _ = build_models(ModelSpec(height=128, width=128), num_classes=10)
    conv_t = trainer.get_layer("Conv1")
    conv_i = inference.get_layer("Conv1")
    assert conv_t is conv_i
    x = np.random.default_rng(1).random((2, 128, 128, 1), dtype=np.float32)
    before = np.asarray(inference(x, training=False))
    # (multiplicar por uma constante não serviria: com vieses nulos a rede é homogênea e a norma L2 cancela)
    noise = np.random.default_rng(2).normal(size=tuple(conv_t.kernel.shape)).astype(np.float32)
    conv_t.kernel.assign(np.asarray(conv_t.kernel) + noise)
    after = np.asarray(inference(x, training=False))
    assert not np.allclose(before, after)


def test_inference_model_saves_and_loads_without_custom_objects(tmp_path):
    import keras

    from irisauth.models.backbone import ModelSpec, build_models

    _, inference, _ = build_models(ModelSpec(height=128, width=128), num_classes=10)
    x = np.random.default_rng(2).random((3, 128, 128, 1), dtype=np.float32)
    want = np.asarray(inference(x, training=False))
    path = tmp_path / "model.keras"
    inference.save(path)
    # safe_mode=True e sem custom_objects: o arquivo só contém camadas padrão do Keras
    loaded = keras.saving.load_model(path, compile=False, safe_mode=True)
    assert all(type(l).__module__.startswith("keras") for l in loaded.layers)
    np.testing.assert_allclose(np.asarray(loaded(x, training=False)), want, atol=1e-6)
