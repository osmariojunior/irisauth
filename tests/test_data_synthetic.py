"""Testes do gerador sintético de fumaça: layout oficial, marcação, determinismo e salvaguardas."""
import cv2
import numpy as np
import pytest
from PIL import Image

from irisauth.config import load_config
from irisauth.data import index, layout, synthetic


def test_layout_is_exactly_the_official_one(smoke_cfg):
    raw = smoke_cfg.paths.raw
    assert (raw / "CASIA-Iris-Thousand" / "000" / "L" / "S5000L00.jpg").is_file()
    assert (raw / "CASIA-Iris-Thousand" / "009" / "R" / "S5009R03.jpg").is_file()
    assert (raw / "CASIA-Iris-Interval" / "001" / "L" / "S1001L01.jpg").is_file()
    assert (raw / "CASIA-Iris-Lamp" / "004" / "R" / "S2004R03.jpg").is_file()
    assert (raw / "CASIA-Iris-Syn" / "003" / "S6003S02.jpg").is_file()
    assert sorted(p.name for p in raw.iterdir()) == [
        "CASIA-Iris-Interval", "CASIA-Iris-Lamp", "CASIA-Iris-Syn", "CASIA-Iris-Thousand", "LEIA-ME.txt",
    ]
    sizes = {"thousand": (640, 480), "interval": (320, 280), "lamp": (640, 480), "syn": (640, 480)}
    for dataset, size in sizes.items():
        row = layout.load_manifest(smoke_cfg, dataset).iloc[0]
        with Image.open(layout.image_path(smoke_cfg, row["rel_path"])) as img:
            assert img.size == size and img.mode == "L" and img.format == "JPEG"


def test_every_generated_folder_is_marked_as_synthetic(smoke_cfg):
    raw = smoke_cfg.paths.raw
    for folder in [raw, *[raw / smoke_cfg.datasets[d] for d in layout.DATASETS]]:
        text = (folder / "LEIA-ME.txt").read_text(encoding="utf-8")
        assert "SINTETICOS" in text and "NAO SAO IMAGENS DO CASIA" in text
    assert all(index.is_synthetic_dir(raw / smoke_cfg.datasets[d]) for d in layout.DATASETS)
    with Image.open(raw / "CASIA-Iris-Thousand" / "000" / "L" / "S5000L00.jpg") as img:
        assert b"SINTETICOS" in img.info.get("comment", b"")  # marcação dentro do próprio JPEG


def test_generation_is_deterministic_and_resumable(smoke_cfg, tmp_path):
    spec = {"subjects": 1, "first_subject": 0, "images_per_class": 2, "width": 640, "height": 480}
    seed = int(smoke_cfg.synthetic.seed)
    first = synthetic.generate_dataset(tmp_path / "raw", "thousand", "CASIA-Iris-Thousand", spec, seed)
    assert first["written"] == 4 and first["skipped"] == 0
    again = synthetic.generate_dataset(tmp_path / "raw", "thousand", "CASIA-Iris-Thousand", spec, seed)
    assert again["written"] == 0 and again["skipped"] == 4
    rel = "CASIA-Iris-Thousand/000/L/S5000L00.jpg"
    assert (tmp_path / "raw" / rel).read_bytes() == (smoke_cfg.paths.raw / rel).read_bytes()
    other = synthetic.generate_dataset(tmp_path / "raw2", "thousand", "CASIA-Iris-Thousand", spec, seed + 1)
    assert other["written"] == 4
    assert (tmp_path / "raw2" / rel).read_bytes() != (smoke_cfg.paths.raw / rel).read_bytes()


def test_eye_is_plausible_and_classes_have_stable_texture(smoke_cfg):
    manifest = layout.load_manifest(smoke_cfg, "thousand")
    images = {row["image_id"]: cv2.imread(str(layout.image_path(smoke_cfg, row["rel_path"])), cv2.IMREAD_GRAYSCALE)
              for _, row in manifest.iterrows()}
    for img in images.values():
        smooth = cv2.GaussianBlur(img, (0, 0), 6)
        assert smooth.min() < 70      # pupila escura
        assert smooth.max() > 150     # esclera/pele claras
        assert img.std() > 10         # não é uma imagem chapada
    # A textura da classe é estável: desenrolando a íris com a geometria conhecida do
    # gerador não é trivial aqui, então verificamos algo mais simples e robusto:
    # imagens da mesma classe diferem entre si (variação intraclasse) ...
    a, b = images["thousand/000/L/S5000L00"], images["thousand/000/L/S5000L01"]
    assert np.mean(np.abs(a.astype(int) - b.astype(int))) > 1.0
    # ... e a textura polar semeada pela classe é idêntica entre chamadas e distinta entre classes.
    seed = int(smoke_cfg.synthetic.seed)
    tex1 = synthetic.class_texture(synthetic._rng(seed, "thousand:000:L", "class"))
    tex2 = synthetic.class_texture(synthetic._rng(seed, "thousand:000:L", "class"))
    tex3 = synthetic.class_texture(synthetic._rng(seed, "thousand:000:R", "class"))
    assert np.array_equal(tex1, tex2)
    assert abs(float(np.corrcoef(tex1.ravel(), tex3.ravel())[0, 1])) < 0.2


def test_refuses_to_overwrite_what_may_be_real_data(tmp_path):
    real = tmp_path / "raw" / "CASIA-Iris-Thousand" / "000" / "L"
    real.mkdir(parents=True)
    cv2.imwrite(str(real / "S5000L00.jpg"), np.zeros((48, 64), np.uint8))
    spec = {"subjects": 1, "images_per_class": 1, "width": 640, "height": 480}
    with pytest.raises(RuntimeError, match="CASIA real"):
        synthetic.generate_dataset(tmp_path / "raw", "thousand", "CASIA-Iris-Thousand", spec, seed=1)
    assert not (tmp_path / "raw" / "CASIA-Iris-Thousand" / "LEIA-ME.txt").exists()


def test_full_profile_never_generates_synthetic_data(repo_root):
    cfg = load_config(repo_root / "configs" / "full.yaml")
    with pytest.raises(RuntimeError, match="synthetic"):
        synthetic.generate_all(cfg)
