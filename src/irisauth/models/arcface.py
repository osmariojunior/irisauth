"""Cabeça ArcFace (margem angular aditiva) para Keras 3.

Referência: DENG, J. et al. ArcFace: additive angular margin loss for deep face
recognition. CVPR, 2019.

Dado o embedding ``x`` e os centros de classe ``W`` (ambos normalizados em L2),
``cos(theta_j) = <x, W_j>``. O logit da classe correta ``y`` recebe a margem
angular ``m``; os demais ficam inalterados; tudo é multiplicado pela escala ``s``:

    logit_y = s * cos(theta_y + m)
    logit_j = s * cos(theta_j)                      (j != y)

Quando ``theta_y + m`` ultrapassa ``pi``, ``cos(theta + m)`` deixa de ser
monótono em ``theta``. Usa-se o tratamento padrão das implementações de
referência (``easy_margin=False``): nessa região o logit vira a penalidade linear
``cos(theta_y) - m * sin(m)``. O logit da classe correta fica assim monotonicamente
decrescente em ``theta_y`` (o gradiente sempre aponta para a redução de ``theta_y``),
mas NÃO é contínuo: em ``theta_y = pi - m`` há um salto para baixo de
``cos(m) + m * sin(m) - 1`` (0,117 em cosseno, 3,52 logits para ``m = 0,5`` e ``s = 30``).

A perda é a entropia cruzada (softmax) sobre esses logits; a camada devolve os
logits e a perda fica por conta de ``SparseCategoricalCrossentropy(from_logits=True)``.

A margem fica em um peso NÃO treinável (``margin``) para que possa ser alterada
durante o treino (aquecimento da margem, ver :func:`margin_schedule`) sem
recompilar o grafo.
"""
from __future__ import annotations

import math

import keras
from keras import ops

__all__ = ["ArcFace", "margin_schedule", "COS_EPS"]

# Folga usada ao limitar o cosseno a (-1, 1): mantém finita a derivada de
# sqrt(1 - cos^2) quando o embedding coincide com (ou é oposto a) um centro de classe.
COS_EPS = 1e-6


def margin_schedule(
    epoch: int,
    target: float,
    warmup_epochs: int = 0,
    start: float = 0.0,
    hold_epochs: int = 0,
) -> float:
    """Margem usada na época ``epoch`` (0 = primeira época).

    Três fases:
        1. ``hold_epochs`` épocas com a margem fixa em ``start`` (com ``start = 0`` é um
           softmax normalizado, sem margem);
        2. aquecimento linear durante ``warmup_epochs`` épocas, de ``start`` até ``target``;
        3. margem fixa em ``target``.

    Com ``hold_epochs = 0`` e ``warmup_epochs = 0`` a margem é ``target`` desde o início.

    Exemplo (target=0.5, warmup_epochs=5): 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.5, ...
    Exemplo (target=0.5, warmup_epochs=2, hold_epochs=2): 0.0, 0.0, 0.0, 0.25, 0.5, 0.5, ...
    """
    if epoch < 0:
        raise ValueError("epoch deve ser >= 0")
    target = float(target)
    start = float(start)
    hold = max(0, int(hold_epochs or 0))
    warmup = max(0, int(warmup_epochs or 0))
    if epoch < hold:
        return start
    if warmup == 0 or epoch >= hold + warmup:
        return target
    return start + (target - start) * (epoch - hold) / float(warmup)


@keras.saving.register_keras_serializable(package="irisauth")
class ArcFace(keras.layers.Layer):
    """Camada ArcFace: recebe ``[embedding, rótulo]`` e devolve os logits ``(N, num_classes)``.

    Args:
        num_classes: número de classes de treino (um olho de um indivíduo = uma classe).
        scale: escala ``s`` aplicada aos logits.
        margin: margem angular ``m`` em radianos (valor inicial do peso ``margin``).
        return_cosine: se verdadeiro, devolve ``(logits, s * cos(theta))``. O segundo tensor são
            os logits SEM margem; serve apenas para acompanhar o treino (perda e acurácia
            comparáveis entre épocas enquanto a margem é aquecida) e não entra na perda.

    O embedding NÃO precisa chegar normalizado: a camada normaliza o embedding e
    os centros de classe. Os rótulos são inteiros em ``[0, num_classes)``.
    """

    def __init__(
        self,
        num_classes: int,
        scale: float = 30.0,
        margin: float = 0.5,
        return_cosine: bool = False,
        **kwargs,
    ):
        # Os logits ficam sempre em float32 (estabilidade numérica do softmax).
        kwargs.setdefault("dtype", "float32")
        super().__init__(**kwargs)
        if int(num_classes) < 2:
            raise ValueError("ArcFace exige pelo menos 2 classes")
        if float(scale) <= 0:
            raise ValueError("arcface.scale deve ser positivo")
        if not 0.0 <= float(margin) < math.pi / 2:
            raise ValueError("arcface.margin deve estar em [0, pi/2)")
        self.num_classes = int(num_classes)
        self.scale = float(scale)
        self.initial_margin = float(margin)
        self.return_cosine = bool(return_cosine)

    def build(self, input_shape):
        embedding_shape = input_shape[0]
        dim = int(embedding_shape[-1])
        self.class_centers = self.add_weight(
            name="class_centers",
            shape=(self.num_classes, dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.margin = self.add_weight(
            name="margin",
            shape=(),
            initializer=keras.initializers.Constant(self.initial_margin),
            trainable=False,
        )
        super().build(input_shape)

    def set_margin(self, value: float) -> None:
        """Altera a margem em uso (chamado a cada época pelo aquecimento)."""
        value = float(value)
        if not 0.0 <= value < math.pi / 2:
            raise ValueError("a margem deve estar em [0, pi/2)")
        self.margin.assign(value)

    def get_margin(self) -> float:
        return float(ops.convert_to_numpy(self.margin))

    def call(self, inputs):
        embedding, labels = inputs
        embedding = ops.cast(embedding, "float32")
        labels = ops.cast(ops.reshape(labels, (-1,)), "int32")

        x = ops.normalize(embedding, axis=-1, order=2)
        w = ops.normalize(self.class_centers, axis=-1, order=2)
        cos = ops.matmul(x, ops.transpose(w))
        cos = ops.clip(cos, -1.0 + COS_EPS, 1.0 - COS_EPS)
        sin = ops.sqrt(1.0 - ops.square(cos))

        m = ops.cast(self.margin, "float32")
        cos_m, sin_m = ops.cos(m), ops.sin(m)
        # cos(theta + m) = cos(theta) cos(m) - sin(theta) sin(m)
        phi = cos * cos_m - sin * sin_m
        # theta + m > pi  <=>  cos(theta) <= cos(pi - m) = -cos(m)
        threshold = -cos_m
        fallback = cos - m * sin_m
        phi = ops.where(cos > threshold, phi, fallback)

        one_hot = ops.one_hot(labels, self.num_classes, dtype="float32")
        logits = self.scale * (one_hot * phi + (1.0 - one_hot) * cos)
        if self.return_cosine:
            return logits, self.scale * cos
        return logits

    def compute_output_shape(self, input_shape):
        shape = (input_shape[0][0], self.num_classes)
        return (shape, shape) if self.return_cosine else shape

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes,
            "scale": self.scale,
            "margin": self.initial_margin,
            "return_cosine": self.return_cosine,
        })
        return config
