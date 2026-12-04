"""Aumento de dados: determinismo, limites, ausência de espelhamento e preservação do preenchimento."""
from __future__ import annotations

import numpy as np
import pytest

from irisauth.data.preprocess import resize_keep_aspect, to_model_input
from irisauth.models.augment import (
    AugmentConfig,
    augment_batch,
    augment_config_from,
    augment_image,
    batch_rng,
    content_box,
)


def _eye_like(height=480, width=640, seed=0) -> np.ndarray:
    """Imagem assimétrica (gradiente + mancha escura deslocada para a esquerda)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    img = 90 + 100 * xx / width + rng.normal(0, 4, size=(height, width))
    img[(yy - height * 0.5) ** 2 + (xx - width * 0.3) ** 2 < (height * 0.15) ** 2] = 20
    return np.clip(img, 0, 254).astype(np.uint8)


@pytest.fixture(scope="module")
def frame() -> np.ndarray:
    return resize_keep_aspect(_eye_like(), 150, 150, 255)


def test_disabled_equals_plain_model_input(frame):
    batch = np.stack([frame, frame[::-1].copy()])
    out = augment_batch(batch, batch_rng(1, 0, 0), AugmentConfig(enabled=False))
    np.testing.assert_array_equal(out, to_model_input(batch))


def test_output_shape_dtype_and_range(frame):
    batch = np.stack([frame] * 16)
    out = augment_batch(batch, batch_rng(1, 0, 0), AugmentConfig(), [content_box(640, 480, 150, 150)] * 16)
    assert out.shape == (16, 150, 150, 1) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0
    # cada imagem recebe uma transformação diferente
    assert len({out[i].tobytes() for i in range(16)}) == 16


def test_deterministic_given_seed_epoch_batch(frame):
    batch = np.stack([frame] * 4)
    cfg = AugmentConfig()
    a = augment_batch(batch, batch_rng(11, 3, 7), cfg)
    b = augment_batch(batch, batch_rng(11, 3, 7), cfg)
    np.testing.assert_array_equal(a, b)
    for other in (batch_rng(12, 3, 7), batch_rng(11, 4, 7), batch_rng(11, 3, 8)):
        assert not np.array_equal(a, augment_batch(batch, other, cfg))


def test_no_horizontal_flip(frame):
    """Nenhuma amostra aumentada pode se parecer mais com a imagem espelhada do que com a original."""
    assert "flip" not in " ".join(AugmentConfig.__dataclass_fields__)
    original = to_model_input(frame)[..., 0]
    flipped = original[:, ::-1]
    rng = np.random.default_rng(123)
    box = content_box(640, 480, 150, 150)
    for _ in range(200):
        out = augment_image(frame, rng, AugmentConfig(), box=box)
        d_orig = np.mean((out - original) ** 2)
        d_flip = np.mean((out - flipped) ** 2)
        assert d_orig < d_flip


def test_content_box_matches_preprocessing():
    for width, height in ((640, 480), (320, 280), (480, 640), (150, 150), (1000, 200)):
        black = np.zeros((height, width), dtype=np.uint8)
        framed = resize_keep_aspect(black, 150, 150, 255)
        x0, y0, x1, y1 = content_box(width, height, 150, 150)
        expected = np.full((150, 150), 255, dtype=np.uint8)
        expected[y0:y1, x0:x1] = 0
        np.testing.assert_array_equal(framed, expected)
    for width, height in ((640, 480), (320, 280)):
        framed = resize_keep_aspect(np.zeros((height, width), dtype=np.uint8), 128, 128, 255)
        x0, y0, x1, y1 = content_box(width, height, 128, 128)
        assert framed[y0:y1, x0:x1].max() == 0 and (framed == 0).sum() == (x1 - x0) * (y1 - y0)


def test_padding_keeps_pad_value_under_photometric_changes(frame):
    """Sem transformação geométrica, as faixas de preenchimento continuam exatamente em pad_value."""
    cfg = AugmentConfig(
        rotation_deg=0.0, translate_frac=0.0, zoom_min=1.0, zoom_max=1.0,
        brightness=0.2, contrast_min=0.5, contrast_max=1.5, blur_prob=1.0, noise_prob=1.0,
    )
    box = content_box(640, 480, 150, 150)
    x0, y0, x1, y1 = box
    rng = np.random.default_rng(4)
    changed = 0
    for _ in range(10):
        out = augment_image(frame, rng, cfg, box=box, pad_value=255)
        assert np.all(out[:y0] == 1.0) and np.all(out[y1:] == 1.0)
        changed += int(not np.allclose(out[y0:y1], frame[y0:y1] / 255.0, atol=1e-3))
    assert changed == 10


def test_geometric_transform_is_small(frame):
    """Só com a parte geométrica, a imagem aumentada continua muito correlacionada com a original."""
    cfg = AugmentConfig(brightness=0.0, contrast_min=1.0, contrast_max=1.0, blur_prob=0.0, noise_prob=0.0)
    original = to_model_input(frame)[..., 0]
    rng = np.random.default_rng(8)
    correlations = [
        np.corrcoef(augment_image(frame, rng, cfg, box=content_box(640, 480, 150, 150)).ravel(), original.ravel())[0, 1]
        for _ in range(50)
    ]
    assert min(correlations) > 0.3 and np.mean(correlations) > 0.6


def test_config_validation():
    assert augment_config_from(None) == AugmentConfig()
    cfg = augment_config_from({"enabled": False, "rotation_deg": 5})
    assert cfg.enabled is False and cfg.rotation_deg == 5.0
    with pytest.raises(ValueError):
        augment_config_from({"horizontal_flip": True})
    with pytest.raises(ValueError):
        AugmentConfig(zoom_min=1.2, zoom_max=1.0)
    with pytest.raises(ValueError):
        AugmentConfig(blur_prob=1.5)
    with pytest.raises(ValueError):
        augment_image(np.zeros((2, 3, 4), dtype=np.uint8), np.random.default_rng(0), AugmentConfig())


def test_repo_config_augment_section_is_valid(smoke_cfg):
    cfg = augment_config_from(smoke_cfg.train.get("augment"))
    assert cfg.enabled and cfg.rotation_deg <= 15 and cfg.translate_frac <= 0.1
