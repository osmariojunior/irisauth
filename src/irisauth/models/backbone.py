"""Sistema A: CNN livre de segmentação da prova de conceito, terminando em um embedding.

Porta da arquitetura do notebook ``docs/referencias/Iris_recognition_poc.ipynb``
(função ``create_model``): sete blocos ``Conv2D(leaky_relu) -> BatchNormalization
-> MaxPooling2D(2x2) -> [GaussianNoise(0.1) só no bloco 1] -> Dropout``, com os
mesmos filtros, kernels e taxas de dropout, seguidos de ``Flatten`` e
``Dense(128, leaky_relu)`` (camada ``Dense1``).

Diferença em relação ao notebook: a camada ``Dense(2000, softmax)`` (conjunto
fechado) é substituída por ``BatchNormalization`` (``EmbeddingBN``) e, na
inferência, normalização L2. O treino usa a cabeça ArcFace (``arcface.py``)
sobre a saída do ``EmbeddingBN``.

Três modelos compartilham as MESMAS camadas (e, portanto, os mesmos pesos):

    build_backbone        imagem -> embedding (saída do EmbeddingBN, não normalizada)
    build_inference_model imagem -> embedding com norma L2 unitária (o que é salvo e usado)
    build_training_model  [imagem, rótulo] -> logits ArcFace com e sem margem (usado só no treino)

Braço exploratório ``resnet50`` (``model.backbone: resnet50``; variante descrita em
``docs/variantes.md``): a MESMA entrada ``(150, 150, 1)`` em [0, 1] (mesmo cache, mesmo aumento de
dados, mesmo contrato do embedder). Dentro do grafo, ``Rescaling(255)`` volta à escala 0-255, o canal
é repetido 3 vezes e as médias da ImageNet no estilo "caffe" são subtraídas (o que
``keras.applications.resnet50.preprocess_input`` faz; a troca RGB -> BGR não tem efeito com três
canais iguais). Seguem a ``ResNet50(include_top=False)`` (submodelo ``resnet50``, que pode ser
congelado) e a cabeça BN-Dropout-FC-BN de Deng et al. (2019): ``GlobalAveragePooling2D -> BN ->
Dropout(head_dropout) -> Dense(embedding_dim, linear) -> BN(scale=False)``. O ArcFace, a L2 da
inferência e o modelo de treino são os mesmos da CNN principal. Tudo são camadas padrão do Keras:
``model.keras`` carrega sem objetos personalizados.
"""
from __future__ import annotations

import keras
from keras import layers

from irisauth.models.arcface import ArcFace
from irisauth.models.modelspec import (
    CAFFE_MEAN_BGR,
    MIN_INPUT_SIDE,
    POC_BLOCKS,
    POC_GAUSSIAN_NOISE,
    ModelSpec,
    model_spec_from_config,
)

__all__ = [
    "POC_BLOCKS",
    "POC_GAUSSIAN_NOISE",
    "MIN_INPUT_SIDE",
    "ModelSpec",
    "model_spec_from_config",
    "build_backbone",
    "build_inference_model",
    "build_training_model",
    "build_models",
    "set_pretrained_trainable",
    "pretrained_part",
    "TRAIN_OUTPUT",
    "MONITOR_OUTPUT",
    "PRETRAINED_LAYER",
]

# Nomes das saídas do modelo de treino.
TRAIN_OUTPUT = "arcface"
MONITOR_OUTPUT = "cosine"
# Nome do submodelo pré-treinado (a parte congelada na fase 1 do ajuste fino).
PRETRAINED_LAYER = "resnet50"


def build_backbone(spec: ModelSpec | None = None, weights: str | None = None) -> keras.Model:
    """Backbone até o embedding: imagem ``(H, W, 1)`` em [0, 1] -> ``(embedding_dim,)``.

    A saída é a do ``EmbeddingBN`` (sem normalização L2); a cabeça ArcFace e o
    modelo de inferência normalizam por conta própria.

    ``weights``: só para ``resnet50``: caminho de um arquivo de pesos LOCAL (já conferido por
    ``irisauth.models.pretrained.check_pretrained_weights``) ou ``None`` (inicialização aleatória,
    usada nos testes). Nada é baixado. Para ``poc_cnn`` deve ser ``None``.
    """
    spec = spec or ModelSpec()
    if spec.backbone == "resnet50":
        return _build_resnet50_backbone(spec, weights)
    if weights is not None:
        raise ValueError("a CNN da prova de conceito é treinada do zero: weights deve ser None")
    image = keras.Input(shape=spec.input_shape, dtype="float32", name="image")
    x = image
    for i, ((filters, kernel, _), rate) in enumerate(zip(POC_BLOCKS, spec.dropout_rates), start=1):
        x = layers.Conv2D(
            filters, (kernel, kernel), padding="same", activation=spec.activation, name=f"Conv{i}"
        )(x)
        x = layers.BatchNormalization(axis=-1, momentum=spec.bn_momentum, name=f"BN{i}")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), padding="valid", name=f"Mpool{i}")(x)
        if i == 1 and spec.gaussian_noise > 0:
            x = layers.GaussianNoise(spec.gaussian_noise, name="GaussianNoise")(x)
        if rate > 0:
            x = layers.Dropout(rate, name=f"Dropout{i}")(x)
    x = layers.Flatten(name="Flatten")(x)
    activation = None if spec.embedding_activation in ("linear", "none", "") else spec.embedding_activation
    x = layers.Dense(spec.embedding_dim, activation=activation, name="Dense1")(x)
    # BN do embedding sem o ganho (gamma fixo em 1), como na cabeça BN-FC-BN do ArcFace.
    x = layers.BatchNormalization(
        axis=-1, momentum=spec.bn_momentum, scale=False, dtype="float32", name="EmbeddingBN"
    )(x)
    return keras.Model(image, x, name="iris_backbone")


def _build_resnet50_backbone(spec: ModelSpec, weights: str | None) -> keras.Model:
    """ResNet50 (ImageNet) + cabeça BN-Dropout-FC-BN sobre a entrada ``(H, W, 1)`` em [0, 1]."""
    if weights is not None:
        from pathlib import Path

        if not Path(weights).is_file():
            raise FileNotFoundError(f"arquivo de pesos não encontrado: {weights} (nada é baixado)")
    image = keras.Input(shape=spec.input_shape, dtype="float32", name="image")
    x = layers.Rescaling(255.0, name="ToPixelRange")(image)
    x = layers.Concatenate(axis=-1, name="GrayToRGB")([x, x, x])
    # "caffe": subtrai as médias BGR da ImageNet, sem escala (os três canais são iguais, então a
    # troca RGB -> BGR de preprocess_input não muda nada).
    x = layers.Rescaling(1.0, offset=[-m for m in CAFFE_MEAN_BGR], name="CaffePreprocess")(x)
    base = keras.applications.ResNet50(
        include_top=False,
        weights=None if weights is None else str(weights),
        input_shape=(spec.height, spec.width, 3),
        pooling=None,
        name=PRETRAINED_LAYER,
    )
    # ATENÇÃO: o training=False abaixo NÃO tem efeito no treino. No Keras 3 instalado (3.15), o
    # modelo funcional repassa o ``training`` do contexto de chamada a cada suboperação e sobrepõe o
    # training=False gravado no grafo. Por isso, o que de fato aconteceu nos modelos treinados foi:
    #   * fase 1 (submodelo congelado, trainable=False): os BatchNormalization da ResNet50 rodam em
    #     modo de inferência, porque trainable=False força esse modo; as médias móveis da ImageNet
    #     não mudam;
    #   * fase 2 (submodelo destravado): os BatchNormalization rodam em modo de TREINO; normalizam
    #     com as estatísticas de cada lote e reestimam as médias móveis em lotes de 32 imagens NIR
    #     (conferido nos pesos dos modelos treinados; ver
    #     docs/registros/parecer_conferencia_final_20261118.md, seção 3.1).
    # Essa é a leitura literal da especificação original ("tudo destravado" na fase 2), mas contraria
    # a intenção registrada na decisão de 16/11/2026 (BN sempre em modo de inferência). Decisão do
    # autor em 18/11/2026: manter os modelos treinados e corrigir só o texto. O argumento fica como
    # está para não mudar o grafo dos modelos já treinados; tests/test_models_resnet50.py documenta o
    # comportamento real (moving_mean parado na fase 1 e alterado na fase 2).
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="GAP")(x)
    x = layers.BatchNormalization(axis=-1, momentum=spec.bn_momentum, name="HeadBN")(x)
    if spec.head_dropout > 0:
        x = layers.Dropout(spec.head_dropout, name="HeadDropout")(x)
    activation = None if spec.embedding_activation in ("linear", "none", "") else spec.embedding_activation
    x = layers.Dense(spec.embedding_dim, activation=activation, name="Dense1")(x)
    x = layers.BatchNormalization(
        axis=-1, momentum=spec.bn_momentum, scale=False, dtype="float32", name="EmbeddingBN"
    )(x)
    return keras.Model(image, x, name="iris_backbone_resnet50")


def pretrained_part(model: keras.Model) -> keras.Model | None:
    """O submodelo pré-treinado (``resnet50``) de um modelo do sistema A, ou ``None`` se não houver."""
    for layer in model.layers:
        if layer.name == PRETRAINED_LAYER and isinstance(layer, keras.Model):
            return layer
    return None


def set_pretrained_trainable(model: keras.Model, trainable: bool) -> bool:
    """Congela (``False``) ou destrava (``True``) o submodelo pré-treinado; devolve se ele existe.

    Congelado, o submodelo inteiro fica fora do gradiente e os BatchNormalization internos rodam em
    modo de inferência (médias móveis da ImageNet, inalteradas). Destravado, os BatchNormalization
    internos rodam em modo de TREINO durante o treino: o Keras 3 sobrepõe o ``training=False`` gravado
    no grafo, e as médias móveis são reestimadas nos lotes de treino (ver o comentário em
    ``_build_resnet50_backbone``). Depois de mudar, o modelo de treino tem de ser COMPILADO de novo,
    com um otimizador novo (``irisauth.models.train.apply_training_phase``).
    """
    part = pretrained_part(model)
    if part is None:
        return False
    part.trainable = bool(trainable)
    return True


def build_inference_model(backbone: keras.Model) -> keras.Model:
    """Modelo de inferência: mesma CNN + normalização L2 (só camadas padrão do Keras).

    É este o modelo gravado em ``model.keras``; carrega com ``keras.saving.load_model``
    sem objetos personalizados.
    """
    normalized = layers.UnitNormalization(axis=-1, dtype="float32", name="L2Norm")(backbone.output)
    return keras.Model(backbone.input, normalized, name="iris_embedder")


def build_training_model(
    backbone: keras.Model, num_classes: int, scale: float = 30.0, margin: float = 0.5
) -> tuple[keras.Model, ArcFace]:
    """Modelo de treino e a camada ArcFace (para ajustar a margem durante o aquecimento).

    Entradas ``[imagem, rótulo]``; saídas em um dicionário:

        "arcface"  logits com a margem angular (é sobre eles que a perda é calculada);
        "cosine"   logits sem margem, ``s * cos(theta)`` (só para métricas de acompanhamento).
    """
    label = keras.Input(shape=(), dtype="int32", name="label")
    head = ArcFace(num_classes=num_classes, scale=scale, margin=margin, return_cosine=True, name="ArcFace")
    logits, cosine = head([backbone.output, label])
    outputs = {
        TRAIN_OUTPUT: layers.Identity(dtype="float32", name=TRAIN_OUTPUT)(logits),
        MONITOR_OUTPUT: layers.Identity(dtype="float32", name=MONITOR_OUTPUT)(cosine),
    }
    return keras.Model([backbone.input, label], outputs, name="iris_arcface_trainer"), head


def build_models(
    spec: ModelSpec, num_classes: int, scale: float = 30.0, margin: float = 0.5, weights: str | None = None
) -> tuple[keras.Model, keras.Model, ArcFace]:
    """Atalho: devolve ``(modelo de treino, modelo de inferência, camada ArcFace)`` com pesos compartilhados.

    ``weights``: arquivo local de pesos pré-treinados (só ``resnet50``; ver ``build_backbone``).
    """
    backbone = build_backbone(spec, weights=weights)
    inference = build_inference_model(backbone)
    trainer, head = build_training_model(backbone, num_classes, scale=scale, margin=margin)
    return trainer, inference, head
