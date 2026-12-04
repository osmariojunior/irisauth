"""Especificação da arquitetura do sistema A (sem dependência do Keras/TensorFlow).

Fica separada de ``backbone.py`` para que a configuração possa ser lida e validada
antes de ``irisauth.config.configure_tensorflow`` (que precisa rodar antes de
qualquer operação do TensorFlow).

Dois *backbones* (``model.backbone``):

* ``poc_cnn`` (tratamento principal): a CNN da prova de conceito;
* ``resnet50`` (braço exploratório, variante ``resnet50``; ``docs/variantes.md``): ResNet50 da
  ImageNet com a cabeça BN-Dropout-FC-BN de Deng et al. (2019), sobre a MESMA entrada 150x150x1.

Estabilidade da impressão digital: ``ModelSpec.to_dict`` é o conteúdo ``model`` da impressão
digital do treino (``irisauth.models.train.training_fingerprint_payload``). Para ``poc_cnn`` ele é
exatamente o dicionário anterior à existência dos campos ``backbone``, ``head_dropout``,
``pretrained`` e ``pretrained_sha256``: esses campos só aparecem com outro *backbone*. Assim os
modelos principais já treinados continuam aceitos.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

__all__ = [
    "POC_BLOCKS", "POC_GAUSSIAN_NOISE", "MIN_INPUT_SIDE", "BACKBONES", "PRETRAINED_CHOICES",
    "RESNET50_MIN_INPUT_SIDE", "CAFFE_MEAN_BGR", "ModelSpec", "model_spec_from_config",
]

# (filtros, lado do kernel, dropout) de cada bloco, exatamente como no notebook.
POC_BLOCKS: tuple[tuple[int, int, float], ...] = (
    (32, 5, 0.10),
    (64, 5, 0.10),
    (128, 5, 0.25),
    (256, 3, 0.25),
    (256, 3, 0.25),
    (512, 3, 0.45),
    (512, 2, 0.50),
)
POC_GAUSSIAN_NOISE = 0.1
# Sete MaxPooling 2x2 com padding "valid": cada lado é dividido por 2 (piso) sete vezes.
MIN_INPUT_SIDE = 2 ** len(POC_BLOCKS)

BACKBONES: tuple[str, ...] = ("poc_cnn", "resnet50")
# Pesos de partida do backbone pré-treinado (None = inicialização aleatória; só em testes).
PRETRAINED_CHOICES: tuple[str | None, ...] = (None, "imagenet")
# keras.applications.ResNet50 com include_top=False exige lados >= 32.
RESNET50_MIN_INPUT_SIDE = 32
# Médias por canal do pré-processamento "caffe" da ImageNet (ordem BGR), as de
# keras.applications.resnet50.preprocess_input sobre valores 0-255.
CAFFE_MEAN_BGR: tuple[float, float, float] = (103.939, 116.779, 123.68)
# Campos acrescentados depois do treino dos modelos principais: ficam FORA de to_dict no poc_cnn.
_LATER_FIELDS = ("backbone", "head_dropout", "pretrained", "pretrained_sha256")
# Campos que só têm efeito na CNN da prova de conceito (fora de to_dict no resnet50).
_POC_ONLY_FIELDS = ("activation", "gaussian_noise", "dropout_rates")


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class ModelSpec:
    """Parâmetros que definem a arquitetura (tudo vem de ``cfg.model`` e ``cfg.preprocess``).

    ``activation``, ``gaussian_noise`` e ``dropout_rates`` só valem para ``poc_cnn``;
    ``head_dropout``, ``pretrained`` e ``pretrained_sha256`` só para ``resnet50``.
    """

    height: int = 150
    width: int = 150
    channels: int = 1
    embedding_dim: int = 128
    activation: str = "leaky_relu"
    embedding_activation: str = "leaky_relu"
    bn_momentum: float = 0.99
    gaussian_noise: float = POC_GAUSSIAN_NOISE
    dropout_rates: tuple[float, ...] = field(default_factory=lambda: tuple(b[2] for b in POC_BLOCKS))
    backbone: str = "poc_cnn"
    head_dropout: float = 0.4
    pretrained: str | None = None
    pretrained_sha256: str | None = None

    def __post_init__(self):
        if self.backbone not in BACKBONES:
            raise ValueError(f"model.backbone não suportado: {self.backbone!r} (disponíveis: {', '.join(BACKBONES)})")
        if self.channels != 1:
            raise ValueError("a entrada do sistema A tem um canal (tons de cinza); channels deve ser 1")
        if self.embedding_dim < 2:
            raise ValueError("model.embedding_dim deve ser >= 2")
        if not 0.0 < float(self.bn_momentum) < 1.0:
            raise ValueError("model.bn_momentum deve estar em (0, 1)")
        if self.backbone == "poc_cnn":
            if min(self.height, self.width) < MIN_INPUT_SIDE:
                raise ValueError(
                    f"entrada {self.height}x{self.width} pequena demais: a CNN tem {len(POC_BLOCKS)} "
                    f"MaxPooling 2x2 e exige lados >= {MIN_INPUT_SIDE}"
                )
            if len(self.dropout_rates) != len(POC_BLOCKS):
                raise ValueError(
                    f"model.dropout_rates deve ter {len(POC_BLOCKS)} valores (um por bloco convolucional)"
                )
            if not all(0.0 <= float(r) < 1.0 for r in self.dropout_rates):
                raise ValueError("model.dropout_rates: cada taxa deve estar em [0, 1)")
            if float(self.gaussian_noise) < 0:
                raise ValueError("model.gaussian_noise deve ser >= 0")
            if self.pretrained is not None or self.pretrained_sha256 is not None:
                raise ValueError("model.pretrained só existe para backbones pré-treinados (poc_cnn é treinada do zero)")
            return
        # resnet50
        if min(self.height, self.width) < RESNET50_MIN_INPUT_SIDE:
            raise ValueError(
                f"entrada {self.height}x{self.width} pequena demais para a ResNet50 (lados >= {RESNET50_MIN_INPUT_SIDE})"
            )
        if not 0.0 <= float(self.head_dropout) < 1.0:
            raise ValueError("model.head_dropout deve estar em [0, 1)")
        if self.pretrained not in PRETRAINED_CHOICES:
            raise ValueError(f"model.pretrained.weights suportado: imagenet ou null; recebido {self.pretrained!r}")
        if self.pretrained is None and self.pretrained_sha256 is not None:
            raise ValueError("model.pretrained.sha256 sem model.pretrained.weights")
        if self.pretrained is not None and not _is_sha256(self.pretrained_sha256):
            raise ValueError(
                "model.pretrained.sha256 deve ser o SHA-256 (64 dígitos hexadecimais minúsculos) do arquivo de pesos"
            )

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, self.channels)

    @property
    def is_pretrained(self) -> bool:
        """Verdadeiro se o backbone parte de pesos pré-treinados (arquivo conferido antes do treino)."""
        return self.pretrained is not None

    @property
    def has_frozen_part(self) -> bool:
        """Verdadeiro se há um backbone que pode ser congelado (fase 1 do ajuste fino)."""
        return self.backbone != "poc_cnn"

    def to_dict(self) -> dict:
        """Campos que determinam a arquitetura (conteúdo ``model`` da impressão digital do treino).

        ``poc_cnn``: exatamente os campos de antes do braço ResNet50 (sem ``backbone`` e afins).
        ``resnet50``: sem os campos que só existem na CNN da prova de conceito.
        """
        out = asdict(self)
        out["dropout_rates"] = [float(r) for r in self.dropout_rates]
        drop = _LATER_FIELDS if self.backbone == "poc_cnn" else _POC_ONLY_FIELDS
        for key in drop:
            out.pop(key)
        return out


def _pretrained_section(model_cfg) -> tuple[str | None, str | None]:
    """``(weights, sha256)`` de ``model.pretrained`` (mapeamento ou ``null``)."""
    section = model_cfg.get("pretrained")
    if section is None:
        return None, None
    if not hasattr(section, "get"):
        raise ValueError("model.pretrained deve ser um mapeamento {weights, file, sha256, bytes} ou null")
    weights = section.get("weights")
    sha = section.get("sha256")
    return (None if weights is None else str(weights)), (None if sha is None else str(sha).lower())


def model_spec_from_config(cfg) -> ModelSpec:
    """Monta a :class:`ModelSpec` a partir de ``cfg.model`` e ``cfg.preprocess``."""
    model_cfg = cfg.model
    backbone = str(model_cfg.get("backbone", "poc_cnn"))
    if backbone not in BACKBONES:
        raise ValueError(f"model.backbone não suportado: {backbone!r} (disponíveis: {', '.join(BACKBONES)})")
    rates: Sequence[float] | None = model_cfg.get("dropout_rates")
    extra: dict = {}
    if backbone != "poc_cnn":
        weights, sha = _pretrained_section(model_cfg)
        extra = {
            "backbone": backbone,
            "head_dropout": float(model_cfg.get("head_dropout", 0.4)),
            "pretrained": weights,
            "pretrained_sha256": sha,
        }
    return ModelSpec(
        height=int(cfg.preprocess.height),
        width=int(cfg.preprocess.width),
        channels=1,
        embedding_dim=int(model_cfg.get("embedding_dim", 128)),
        activation=str(model_cfg.get("activation", "leaky_relu")),
        embedding_activation=str(model_cfg.get("embedding_activation", "leaky_relu")),
        bn_momentum=float(model_cfg.get("bn_momentum", 0.99)),
        gaussian_noise=float(model_cfg.get("gaussian_noise", POC_GAUSSIAN_NOISE)),
        dropout_rates=tuple(float(r) for r in rates) if rates is not None else tuple(b[2] for b in POC_BLOCKS),
        **extra,
    )
