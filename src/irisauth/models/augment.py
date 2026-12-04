"""Aumento de dados para o treino em conjunto aberto (NumPy + OpenCV, na CPU).

Transformações, todas pequenas e plausíveis para capturas de íris em NIR:

    geométricas   rotação, translação e zoom (uma única transformação afim);
    fotométricas  brilho (aditivo) e contraste (em torno da média da imagem);
    degradação    desfoque gaussiano leve e ruído gaussiano aditivo.

NÃO há espelhamento horizontal: ele transformaria um olho esquerdo em um falso
olho direito, e olho esquerdo/direito são classes biométricas diferentes.

O pré-processamento do notebook centraliza a imagem em um quadro com faixas de
preenchimento (``pad_value``). As mudanças fotométricas e o ruído são aplicados
apenas à área da imagem (``content_box``); o preenchimento continua com
``pad_value``, como ficaria em uma captura real pré-processada.

Determinismo: cada lote usa um gerador ``numpy.random.default_rng([seed, epoch,
batch])``; o aumento não depende de threads nem da ordem de execução, e uma
retomada do treino reproduz exatamente os mesmos lotes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import cv2
import numpy as np

__all__ = ["AugmentConfig", "augment_config_from", "content_box", "augment_image", "augment_batch", "batch_rng"]


@dataclass(frozen=True)
class AugmentConfig:
    """Intensidades do aumento (seção ``train.augment`` da configuração)."""

    enabled: bool = True
    rotation_deg: float = 10.0        # rotação uniforme em [-r, +r] graus
    translate_frac: float = 0.05      # translação uniforme em [-t, +t] x lado da imagem
    zoom_min: float = 0.9             # fator de escala uniforme em [zoom_min, zoom_max]
    zoom_max: float = 1.1
    brightness: float = 0.10          # deslocamento aditivo uniforme em [-b, +b] (escala [0, 1])
    contrast_min: float = 0.8         # ganho de contraste uniforme em [contrast_min, contrast_max]
    contrast_max: float = 1.2
    blur_prob: float = 0.3            # probabilidade de aplicar desfoque gaussiano
    blur_sigma_max: float = 1.0       # sigma do desfoque uniforme em (0, max] pixels
    noise_prob: float = 0.3           # probabilidade de aplicar ruído gaussiano
    noise_std_max: float = 0.02       # desvio padrão do ruído uniforme em (0, max] (escala [0, 1])

    def __post_init__(self):
        if self.rotation_deg < 0 or self.translate_frac < 0 or self.brightness < 0:
            raise ValueError("train.augment: rotation_deg, translate_frac e brightness devem ser >= 0")
        if not 0 < self.zoom_min <= self.zoom_max:
            raise ValueError("train.augment: exige 0 < zoom_min <= zoom_max")
        if not 0 < self.contrast_min <= self.contrast_max:
            raise ValueError("train.augment: exige 0 < contrast_min <= contrast_max")
        for name in ("blur_prob", "noise_prob"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"train.augment.{name} deve estar em [0, 1]")
        if self.blur_sigma_max < 0 or self.noise_std_max < 0:
            raise ValueError("train.augment: blur_sigma_max e noise_std_max devem ser >= 0")

    def to_dict(self) -> dict:
        return asdict(self)


def augment_config_from(section) -> AugmentConfig:
    """Cria a configuração a partir da seção ``train.augment`` (dict); chaves ausentes usam o padrão."""
    if section is None:
        return AugmentConfig()
    known = set(AugmentConfig.__dataclass_fields__)
    unknown = sorted(set(section) - known)
    if unknown:
        raise ValueError(f"train.augment: chaves desconhecidas {unknown} (aceitas: {sorted(known)})")
    values = {}
    for key, value in dict(section).items():
        values[key] = bool(value) if key == "enabled" else float(value)
    return AugmentConfig(**values)


def content_box(orig_width: int, orig_height: int, height: int, width: int) -> tuple[int, int, int, int]:
    """Área ocupada pela imagem dentro do quadro pré-processado: ``(x0, y0, x1, y1)``.

    Reproduz a conta de ``irisauth.data.preprocess.resize_keep_aspect`` (novo lado
    truncado por ``int()`` e centralização por divisão inteira).
    """
    aspect_ratio = orig_width / orig_height
    if aspect_ratio > width / height:
        new_width = width
        new_height = int(width / aspect_ratio)
    else:
        new_height = height
        new_width = int(height * aspect_ratio)
    new_width = max(1, new_width)
    new_height = max(1, new_height)
    x0 = (width - new_width) // 2
    y0 = (height - new_height) // 2
    return x0, y0, x0 + new_width, y0 + new_height


def batch_rng(seed: int, epoch: int, batch: int) -> np.random.Generator:
    """Gerador determinístico de um lote: depende só de (semente, época, índice do lote)."""
    return np.random.default_rng([int(seed), int(epoch), int(batch)])


def augment_image(
    image: np.ndarray,
    rng: np.random.Generator,
    config: AugmentConfig,
    box: tuple[int, int, int, int] | None = None,
    pad_value: int = 255,
    content_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Aplica o aumento a UMA imagem pré-processada.

    Args:
        image: uint8 ``(H, W)`` (saída de ``preprocess_uint8`` / cache).
        rng: gerador de números aleatórios.
        config: intensidades.
        box: área da imagem dentro do quadro (``content_box``); ``None`` = quadro inteiro.
        pad_value: valor do preenchimento (0 a 255).
        content_mask: booleano ``(H, W)`` opcional (bloco X03 da extensão de 20/11/2026, recorte mascarado):
            quando dado, substitui o retângulo de ``box`` como área tratada como conteúdo. O resto da função e o
            consumo do gerador aleatório não mudam; sem ele, nada muda.

    Returns:
        float32 ``(H, W)`` em [0, 1].
    """
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError(f"augment_image espera uma imagem (H, W); recebeu shape={img.shape}")
    height, width = img.shape
    pad = np.float32(pad_value / 255.0)
    out = img.astype(np.float32) / np.float32(255.0)
    if not config.enabled:
        return out

    mask = np.zeros((height, width), dtype=np.float32)
    if box is None:
        mask[:] = 1.0
    else:
        x0, y0, x1, y1 = box
        mask[y0:y1, x0:x1] = 1.0
    if content_mask is not None:
        content = np.asarray(content_mask, dtype=bool)
        if content.shape != (height, width):
            raise ValueError(f"content_mask com shape={content.shape}; a imagem tem {(height, width)}")
        mask = content.astype(np.float32)

    # --- geométrico: rotação + zoom em torno do centro, depois translação ---
    angle = rng.uniform(-config.rotation_deg, config.rotation_deg)
    zoom = rng.uniform(config.zoom_min, config.zoom_max)
    tx = rng.uniform(-config.translate_frac, config.translate_frac) * width
    ty = rng.uniform(-config.translate_frac, config.translate_frac) * height
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2.0, (height - 1) / 2.0), float(angle), float(zoom))
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    out = cv2.warpAffine(
        out, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=float(pad),
    )
    # A mesma transformação leva a área da imagem; fora dela o quadro fica com pad_value.
    mask = cv2.warpAffine(
        mask, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    ) > 0.5
    inside = int(np.count_nonzero(mask))

    # --- fotométrico (só na área da imagem) ---
    contrast = np.float32(rng.uniform(config.contrast_min, config.contrast_max))
    brightness = np.float32(rng.uniform(-config.brightness, config.brightness))
    if inside:
        mean = np.float32(float(np.sum(out, where=mask, dtype=np.float64)) / inside)
        changed = (out - mean) * contrast + (mean + brightness)
    else:
        changed = out

    # --- degradação ---
    apply_blur = rng.random() < config.blur_prob
    blur_sigma = rng.uniform(0.0, config.blur_sigma_max)
    apply_noise = rng.random() < config.noise_prob
    noise_std = rng.uniform(0.0, config.noise_std_max)
    if apply_blur and blur_sigma > 1e-3:
        changed = cv2.GaussianBlur(changed, (0, 0), sigmaX=float(blur_sigma), borderType=cv2.BORDER_REPLICATE)
    if apply_noise and noise_std > 0:
        changed = changed + np.float32(noise_std) * rng.standard_normal(changed.shape, dtype=np.float32)

    out = np.where(mask, changed, pad).astype(np.float32)
    return np.clip(out, 0.0, 1.0, out=out)


def augment_batch(
    images: np.ndarray,
    rng: np.random.Generator,
    config: AugmentConfig,
    boxes: Sequence[tuple[int, int, int, int]] | None = None,
    pad_value: int = 255,
    content_masks: np.ndarray | None = None,
) -> np.ndarray:
    """Aumenta um lote: uint8 ``(N, H, W)`` -> float32 ``(N, H, W, 1)`` em [0, 1].

    Com ``config.enabled = False`` equivale a ``irisauth.data.preprocess.to_model_input``.
    ``content_masks`` (opcional, bloco X03): booleano ``(N, H, W)``, uma máscara de conteúdo por imagem, que
    substitui a caixa (ver ``augment_image``); sem ele, nada muda.
    """
    images = np.asarray(images)
    if images.ndim != 3:
        raise ValueError(f"augment_batch espera (N, H, W); recebeu shape={images.shape}")
    out = np.empty(images.shape + (1,), dtype=np.float32)
    if content_masks is not None and len(content_masks) != images.shape[0]:
        raise ValueError(f"content_masks com {len(content_masks)} máscaras para {images.shape[0]} imagens")
    for i in range(images.shape[0]):
        box = None if boxes is None else boxes[i]
        if content_masks is not None:
            out[i, :, :, 0] = augment_image(images[i], rng, config, box=box, pad_value=pad_value,
                                            content_mask=content_masks[i])
            continue
        out[i, :, :, 0] = augment_image(images[i], rng, config, box=box, pad_value=pad_value)
    return out
