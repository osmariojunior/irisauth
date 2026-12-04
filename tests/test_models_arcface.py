"""Cabeça ArcFace: comparação com uma implementação de referência direta em NumPy."""
from __future__ import annotations

import math

import numpy as np
import pytest


@pytest.fixture(scope="module", autouse=True)
def _tf_cpu():
    """Testes na CPU (se o TensorFlow já foi inicializado por outro teste, segue como está)."""
    from irisauth.config import configure_tensorflow

    try:
        configure_tensorflow(device="cpu")
    except RuntimeError:
        pass


# ----------------------------------------------------------------------------
# Referência em NumPy (float64), escrita a partir da definição com arccos
# ----------------------------------------------------------------------------

def arcface_logits_reference(x, w, labels, scale, margin):
    """logit_y = s*cos(theta_y + m) se theta_y + m < pi; senão s*(cos(theta_y) - m*sin(m))."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    wn = w / np.linalg.norm(w, axis=1, keepdims=True)
    cos = np.clip(xn @ wn.T, -1.0, 1.0)
    logits = scale * cos
    for i, y in enumerate(labels):
        theta = math.acos(cos[i, y])
        if theta + margin < math.pi:
            target = math.cos(theta + margin)
        else:
            target = cos[i, y] - margin * math.sin(margin)
        logits[i, y] = scale * target
    return logits


def cross_entropy_reference(logits, labels):
    z = logits - logits.max(axis=1, keepdims=True)
    log_prob = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_prob[np.arange(len(labels)), labels].mean())


def make_layer(num_classes, dim, scale, margin, weights=None):
    from irisauth.models.arcface import ArcFace

    layer = ArcFace(num_classes=num_classes, scale=scale, margin=margin)
    layer.build([(None, dim), (None,)])
    if weights is not None:
        layer.class_centers.assign(weights)
    return layer


def run_layer(layer, x, labels):
    return np.asarray(layer([np.asarray(x, dtype=np.float32), np.asarray(labels, dtype=np.int32)]))


# ----------------------------------------------------------------------------
# Testes
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("margin", [0.0, 0.2, 0.35, 0.5])
@pytest.mark.parametrize("scale", [16.0, 30.0, 64.0])
def test_logits_match_numpy_reference(margin, scale):
    rng = np.random.default_rng(7)
    n, dim, classes = 64, 16, 23
    x = rng.normal(size=(n, dim)) * rng.uniform(0.1, 10.0, size=(n, 1))   # normas variadas
    w = rng.normal(size=(classes, dim))
    labels = rng.integers(0, classes, size=n)
    layer = make_layer(classes, dim, scale, margin, w)
    got = run_layer(layer, x, labels)
    want = arcface_logits_reference(x, w, labels, scale, margin)
    assert got.shape == (n, classes) and got.dtype == np.float32
    np.testing.assert_allclose(got, want, atol=2e-4 * scale, rtol=0)


def test_loss_matches_numpy_reference():
    import keras

    rng = np.random.default_rng(11)
    n, dim, classes, scale, margin = 48, 32, 40, 30.0, 0.5
    x = rng.normal(size=(n, dim))
    w = rng.normal(size=(classes, dim))
    labels = rng.integers(0, classes, size=n)
    layer = make_layer(classes, dim, scale, margin, w)
    logits = run_layer(layer, x, labels)
    loss = float(keras.losses.SparseCategoricalCrossentropy(from_logits=True)(labels, logits))
    want = cross_entropy_reference(arcface_logits_reference(x, w, labels, scale, margin), labels)
    assert loss == pytest.approx(want, rel=1e-4, abs=1e-4)


def test_region_beyond_pi_uses_linear_penalty():
    """theta + m > pi: o logit da classe correta é s*(cos(theta) - m*sin(m)).

    O logit é monotonicamente decrescente em theta, com um salto para baixo de
    cos(m) + m*sin(m) - 1 em theta = pi - m (0,117 em cosseno, 3,52 logits para m = 0,5 e s = 30):
    não é contínuo nesse ponto.
    """
    dim, classes, scale, margin = 8, 5, 30.0, 0.5
    rng = np.random.default_rng(3)
    w = rng.normal(size=(classes, dim))
    labels = np.array([0, 1, 2, 3])
    # ângulos em relação ao centro da classe correta: dos dois lados de pi - m
    thetas = np.array([math.pi - margin - 0.05, math.pi - margin + 0.05, math.pi - 0.2, math.pi - 0.01])
    x = []
    for y, theta in zip(labels, thetas):
        center = w[y] / np.linalg.norm(w[y])
        ortho = rng.normal(size=dim)
        ortho -= ortho @ center * center
        ortho /= np.linalg.norm(ortho)
        x.append(math.cos(theta) * center + math.sin(theta) * ortho)
    x = np.array(x)
    layer = make_layer(classes, dim, scale, margin, w)
    got = run_layer(layer, x, labels)
    want = arcface_logits_reference(x, w, labels, scale, margin)
    np.testing.assert_allclose(got, want, atol=1e-2, rtol=0)
    target = got[np.arange(4), labels] / scale
    # primeiro caso: fórmula do cosseno; demais: penalidade linear
    assert target[0] == pytest.approx(math.cos(thetas[0] + margin), abs=1e-4)
    for k in (1, 2, 3):
        assert target[k] == pytest.approx(math.cos(thetas[k]) - margin * math.sin(margin), abs=1e-4)
    # monótono decrescente em theta (a margem nunca "premia" um ângulo maior)
    assert np.all(np.diff(target) < 0)
    # salto em theta = pi - m: o ramo do cosseno chega a -1 e a penalidade linear começa em
    # -cos(m) - m*sin(m); a diferença é cos(m) + m*sin(m) - 1 = 0,1173 (3,52 logits com s = 30)
    jump = math.cos(margin) + margin * math.sin(margin) - 1.0
    assert jump == pytest.approx(0.1173, abs=1e-4) and scale * jump == pytest.approx(3.52, abs=5e-3)
    below = math.cos(thetas[0] + margin) + 1.0            # distância do 1º ponto até o limite -1 do ramo do cosseno
    above = (-math.cos(margin) - margin * math.sin(margin)) - (math.cos(thetas[1]) - margin * math.sin(margin))
    assert target[0] - target[1] == pytest.approx(jump + below + above, abs=1e-4)
    assert target[0] - target[1] > jump


def test_margin_zero_is_normalized_softmax_and_non_target_logits_unchanged():
    rng = np.random.default_rng(5)
    n, dim, classes = 20, 12, 9
    x, w = rng.normal(size=(n, dim)), rng.normal(size=(classes, dim))
    labels = rng.integers(0, classes, size=n)
    cos = (x / np.linalg.norm(x, axis=1, keepdims=True)) @ (w / np.linalg.norm(w, axis=1, keepdims=True)).T
    plain = run_layer(make_layer(classes, dim, 30.0, 0.0, w), x, labels)
    np.testing.assert_allclose(plain, 30.0 * cos, atol=1e-3)
    with_margin = run_layer(make_layer(classes, dim, 30.0, 0.5, w), x, labels)
    mask = np.ones_like(plain, dtype=bool)
    mask[np.arange(n), labels] = False
    np.testing.assert_allclose(with_margin[mask], plain[mask], atol=1e-5)
    assert np.all(with_margin[~mask] < plain[~mask])     # a margem sempre reduz o logit da classe correta


def test_scale_invariance_of_embedding_and_centers():
    rng = np.random.default_rng(9)
    x, w = rng.normal(size=(10, 6)), rng.normal(size=(4, 6))
    labels = rng.integers(0, 4, size=10)
    a = run_layer(make_layer(4, 6, 30.0, 0.5, w), x, labels)
    b = run_layer(make_layer(4, 6, 30.0, 0.5, 7.5 * w), 0.01 * x, labels)
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_gradients_are_finite_at_the_extremes():
    """Embedding igual (cos = 1) ou oposto (cos = -1) ao centro: perda e gradientes finitos."""
    import keras
    import tensorflow as tf

    dim, classes = 6, 4
    w = np.eye(classes, dim, dtype=np.float32)
    layer = make_layer(classes, dim, 64.0, 0.5, w)
    x = tf.Variable(np.array([w[0], -w[1], w[2] * 1e-3, -5.0 * w[3]], dtype=np.float32))
    labels = tf.constant([0, 1, 2, 3], dtype=tf.int32)
    with tf.GradientTape() as tape:
        logits = layer([x, labels])
        loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)(labels, logits)
    grads = tape.gradient(loss, [x, layer.class_centers])
    assert np.isfinite(float(loss))
    for g in grads:
        assert g is not None and np.all(np.isfinite(np.asarray(g)))


def test_gradient_matches_finite_differences():
    import keras
    import tensorflow as tf

    rng = np.random.default_rng(21)
    n, dim, classes, scale, margin = 6, 5, 4, 10.0, 0.4
    x0 = rng.normal(size=(n, dim))
    w = rng.normal(size=(classes, dim))
    labels = rng.integers(0, classes, size=n)
    layer = make_layer(classes, dim, scale, margin, w)
    x = tf.Variable(x0.astype(np.float32))
    with tf.GradientTape() as tape:
        loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)(labels, layer([x, labels]))
    grad = np.asarray(tape.gradient(loss, x))

    def ref_loss(xv):
        return cross_entropy_reference(arcface_logits_reference(xv, w, labels, scale, margin), labels)

    numeric = np.zeros_like(x0)
    eps = 1e-5
    for i in range(n):
        for j in range(dim):
            plus, minus = x0.copy(), x0.copy()
            plus[i, j] += eps
            minus[i, j] -= eps
            numeric[i, j] = (ref_loss(plus) - ref_loss(minus)) / (2 * eps)
    np.testing.assert_allclose(grad, numeric, atol=2e-3, rtol=2e-2)


def test_set_margin_changes_output_without_rebuilding():
    rng = np.random.default_rng(2)
    x, w = rng.normal(size=(8, 6)), rng.normal(size=(5, 6))
    labels = rng.integers(0, 5, size=8)
    layer = make_layer(5, 6, 30.0, 0.0, w)
    for margin in (0.0, 0.25, 0.5):
        layer.set_margin(margin)
        assert layer.get_margin() == pytest.approx(margin)
        np.testing.assert_allclose(
            run_layer(layer, x, labels), arcface_logits_reference(x, w, labels, 30.0, margin), atol=6e-3
        )
    # a margem não é treinável; só os centros de classe são
    assert [v.path.split("/")[-1] for v in layer.trainable_weights] == ["class_centers"]
    with pytest.raises(ValueError):
        layer.set_margin(2.0)


def test_margin_schedule_linear_warmup():
    from irisauth.models.arcface import margin_schedule

    values = [margin_schedule(e, 0.5, warmup_epochs=5, start=0.0) for e in range(8)]
    assert values == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.5])
    assert [margin_schedule(e, 0.5, warmup_epochs=0) for e in range(3)] == [0.5, 0.5, 0.5]
    assert margin_schedule(1, 0.5, warmup_epochs=2, start=0.1) == pytest.approx(0.3)
    held = [margin_schedule(e, 0.5, warmup_epochs=2, start=0.0, hold_epochs=2) for e in range(6)]
    assert held == pytest.approx([0.0, 0.0, 0.0, 0.25, 0.5, 0.5])
    assert [margin_schedule(e, 0.4, warmup_epochs=0, start=0.1, hold_epochs=2) for e in range(4)] == [0.1, 0.1, 0.4, 0.4]
    with pytest.raises(ValueError):
        margin_schedule(-1, 0.5, 5)


def test_return_cosine_gives_margin_free_logits():
    from irisauth.models.arcface import ArcFace

    rng = np.random.default_rng(13)
    x, w = rng.normal(size=(12, 6)), rng.normal(size=(5, 6))
    labels = rng.integers(0, 5, size=12)
    layer = ArcFace(num_classes=5, scale=30.0, margin=0.5, return_cosine=True)
    layer.build([(None, 6), (None,)])
    layer.class_centers.assign(w)
    logits, cosine = layer([x.astype(np.float32), labels.astype(np.int32)])
    np.testing.assert_allclose(np.asarray(logits), arcface_logits_reference(x, w, labels, 30.0, 0.5), atol=6e-3)
    np.testing.assert_allclose(np.asarray(cosine), arcface_logits_reference(x, w, labels, 30.0, 0.0), atol=6e-3)
    assert layer.get_config()["return_cosine"] is True


def test_layer_serialization_roundtrip_and_validation():
    import keras

    from irisauth.models.arcface import ArcFace

    layer = ArcFace(num_classes=7, scale=32.0, margin=0.3, name="ArcFace")
    clone = keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(layer))
    assert isinstance(clone, ArcFace)
    assert (clone.num_classes, clone.scale, clone.initial_margin) == (7, 32.0, 0.3)
    for bad in (dict(num_classes=1), dict(num_classes=5, scale=0.0), dict(num_classes=5, margin=2.0)):
        with pytest.raises(ValueError):
            ArcFace(**bad)
