"""Testes do índice: nomenclatura de cada subconjunto, espelhos aninhados, lixo e hash de conteúdo."""
import hashlib
import json

import cv2
import numpy as np
import pytest

from irisauth.config import load_config
from irisauth.data import index, layout


def _write_image(path, width=64, height=48, value=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(path.name)) % (2**32))
    img = rng.integers(0, 256, size=(height, width), dtype=np.uint8) if value is None else np.full((height, width), value, np.uint8)
    assert cv2.imwrite(str(path), img)


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("S5000L00", ("5", "000", "L", 0)),      # Thousand
        ("S5999R09", ("5", "999", "R", 9)),
        ("S1001L01", ("1", "001", "L", 1)),      # Interval
        ("S2411R20", ("2", "411", "R", 20)),     # Lamp
        ("S6042S07", ("6", "042", "S", 7)),      # Syn
        ("s5012r03", ("5", "012", "R", 3)),      # minúsculas
    ],
)
def test_parse_filename_schemes(stem, expected):
    info = index.parse_filename(stem)
    assert (info["sensor"], info["subject_id"], info["eye"], info["index"]) == expected


@pytest.mark.parametrize("stem", ["Thumbs", "image1", "S5000X00", "S500L00", "S5000L", "000_1_1"])
def test_parse_filename_rejects_other_names(stem):
    assert index.parse_filename(stem) is None


def test_parse_directories_fallback():
    assert index.parse_directories(("CASIA-Iris-Thousand", "007", "r", "foto.jpg"), "thousand") == {"subject_id": "007", "eye": "R"}
    assert index.parse_directories(("12", "L", "x.jpg"), "lamp") == {"subject_id": "012", "eye": "L"}
    assert index.parse_directories(("CASIA-Iris-Syn", "042", "x.jpg"), "syn") == {"subject_id": "042", "eye": "S"}
    assert index.parse_directories(("solto.jpg",), "thousand") is None


def test_nested_mirror_layout_with_junk(tmp_path):
    raw = tmp_path / "raw"
    root = raw / "CASIA-Iris-Thousand" / "CASIA-Iris-Thousand"  # espelho aninhado duas vezes
    for subject in ("000", "001"):
        for eye in ("L", "R"):
            for k in range(3):
                _write_image(root / subject / eye / f"S5{subject}{eye}{k:02d}.jpg")
    _write_image(root / "002" / "L" / "S5002L00.BMP")            # extensão em maiúsculas
    _write_image(root / "002" / "L" / "s5002l01.png")            # nome em minúsculas
    _write_image(root / "002" / "R" / "foto_sem_padrao.jpeg")    # só os diretórios identificam
    _write_image(root / "003" / "L" / "S5000L00.jpg")            # id duplicado (diverge do diretório)
    _write_image(root / "solta.jpg")                             # sem indivíduo/olho
    (root / "000" / "L" / "Thumbs.db").write_bytes(b"lixo")
    (root / "000" / ".DS_Store").write_bytes(b"lixo")
    (root / "000" / "L" / "._S5000L00.jpg").write_bytes(b"lixo")  # resource fork do macOS
    (root / "001" / "R" / "S5001R07.jpg").write_bytes(b"isto nao e um jpeg")  # corrompida
    (root / "001" / "R" / "S5001R08.jpg").write_bytes(b"")                    # vazia
    (raw / "CASIA-Iris-Thousand" / "leia.txt").write_text("x")

    df, summary = index.scan_dataset(raw, "thousand", "CASIA-Iris-Thousand", workers=2)

    assert list(df.columns) == layout.MANIFEST_COLUMNS
    assert summary["images"] == len(df) == 15
    assert summary["subjects"] == 3 and summary["classes"] == 6
    assert set(df["subject_id"]) == {"000", "001", "002"}
    assert df["image_id"].is_unique and list(df["image_id"]) == sorted(df["image_id"])
    assert "thousand/002/L/S5002L00" in set(df["image_id"])
    assert "thousand/002/L/s5002l01" in set(df["image_id"])
    assert "thousand/002/R/foto_sem_padrao" in set(df["image_id"])
    row = df[df["image_id"] == "thousand/000/L/S5000L00"].iloc[0]
    assert row["class_id"] == "thousand:000:L" and row["eye"] == "L"
    assert row["rel_path"] == "CASIA-Iris-Thousand/CASIA-Iris-Thousand/000/L/S5000L00.jpg"
    assert (raw / row["rel_path"]).is_file() and (row["width"], row["height"]) == (64, 48)
    # content_sha256 = SHA-256 dos bytes do arquivo, última coluna do manifesto
    assert df.columns[-1] == "content_sha256"
    for _, line in df.iterrows():
        assert line["content_sha256"] == hashlib.sha256((raw / line["rel_path"]).read_bytes()).hexdigest()

    assert summary["parsed_from_directories"] == 1
    assert len(summary["unreadable_files"]) == 2
    assert len(summary["unparsed_files"]) == 1 and summary["unparsed_files"][0].endswith("solta.jpg")
    assert len(summary["duplicate_ids"]) == 1 and summary["duplicate_ids"][0]["dropped"].endswith("003/L/S5000L00.jpg")
    assert len(summary["name_directory_mismatch"]) == 1
    assert summary["ignored_files"] == {".db": 1, ".ds_store": 1, ".jpg": 1, ".txt": 1}
    assert summary["synthetic"] is False
    assert summary["matches_official"] == {"images": False, "subjects": False, "classes": False}
    assert any("imagens" in w and "20000" in w for w in summary["warnings"])  # avisa, mas não falha


def test_case_insensitive_directory_and_content_duplicates(tmp_path):
    raw = tmp_path / "raw"
    _write_image(raw / "casia-iris-lamp" / "001" / "L" / "S2001L01.jpg", value=7)
    _write_image(raw / "casia-iris-lamp" / "001" / "L" / "S2001L02.jpg", value=7)  # conteúdo idêntico
    _write_image(raw / "casia-iris-lamp" / "001" / "R" / "S5001R01.jpg")           # código de sensor errado
    df, summary = index.scan_dataset(raw, "lamp", "CASIA-Iris-Lamp")
    assert len(df) == 3 and summary["directory"] == "casia-iris-lamp"
    assert summary["duplicate_content"] == [["lamp/001/L/S2001L01", "lamp/001/L/S2001L02"]]
    assert summary["duplicate_content_stats"] == {
        "groups": 1, "images": 2, "pairs": 1, "subjects": 1, "classes": 1, "group_sizes": {"2": 1},
        "cross_class_groups": 0, "cross_subject_groups": 0,
    }
    assert summary["duplicate_content_cross_class"] == [] and summary["duplicate_content_cross_subject"] == []
    hashes = dict(zip(df["image_id"], df["content_sha256"]))
    assert hashes["lamp/001/L/S2001L01"] == hashes["lamp/001/L/S2001L02"] != hashes["lamp/001/R/S5001R01"]
    assert len(summary["unexpected_sensor_code"]) == 1
    assert "arquivos idênticos" in index.format_summary(summary) and "pares=1" in index.format_summary(summary)
    with pytest.raises(FileNotFoundError):
        index.scan_dataset(raw, "syn", "CASIA-Iris-Syn")


def test_duplicate_groups_crossing_classes_or_subjects_are_reported_not_fixed(tmp_path):
    raw = tmp_path / "raw"
    root = raw / "CASIA-Iris-Thousand"
    _write_image(root / "000" / "L" / "S5000L00.jpg", value=10)
    _write_image(root / "000" / "L" / "S5000L01.jpg", value=10)   # mesma classe
    _write_image(root / "000" / "L" / "S5000L02.jpg", value=10)   # grupo de três: 3 pares
    _write_image(root / "001" / "L" / "S5001L00.jpg", value=20)
    _write_image(root / "001" / "R" / "S5001R00.jpg", value=20)   # cruza classe (mesmo indivíduo)
    _write_image(root / "002" / "L" / "S5002L00.jpg", value=30)
    _write_image(root / "003" / "R" / "S5003R00.jpg", value=30)   # cruza indivíduo
    _write_image(root / "004" / "L" / "S5004L00.jpg")
    df, summary = index.scan_dataset(raw, "thousand", "CASIA-Iris-Thousand")
    assert len(df) == 8                                           # nada é removido do manifesto
    stats = summary["duplicate_content_stats"]
    assert (stats["groups"], stats["images"], stats["pairs"]) == (3, 7, 3 + 1 + 1)
    assert stats["group_sizes"] == {"2": 2, "3": 1}
    assert (stats["cross_class_groups"], stats["cross_subject_groups"]) == (2, 1)
    assert summary["duplicate_content_cross_class"] == [
        ["thousand/001/L/S5001L00", "thousand/001/R/S5001R00"], ["thousand/002/L/S5002L00", "thousand/003/R/S5003R00"],
    ]
    assert summary["duplicate_content_cross_subject"] == [["thousand/002/L/S5002L00", "thousand/003/R/S5003R00"]]
    warnings = " | ".join(summary["warnings"])
    assert "CRUZAM CLASSES" in warnings and "CRUZAM INDIVÍDUOS" in warnings and "apenas relatado" in warnings


def test_manifest_is_independent_of_filesystem_order(tmp_path):
    names = [("003", "R", 1), ("000", "L", 0), ("002", "L", 5), ("000", "R", 2), ("001", "L", 9)]
    frames = []
    for variant, order in enumerate((names, names[::-1])):
        raw = tmp_path / f"raw{variant}"
        for subject, eye, k in order:
            _write_image(raw / "CASIA-Iris-Interval" / subject / eye / f"S1{subject}{eye}{k:02d}.jpg", width=32, height=28)
        frames.append(index.scan_dataset(raw, "interval", "CASIA-Iris-Interval")[0])
    assert frames[0].equals(frames[1])


def test_smoke_manifests_follow_each_scheme(smoke_cfg):
    expected = {
        "thousand": (80, 10, 20, "640x480", "thousand/000/L/S5000L00", "CASIA-Iris-Thousand/000/L/S5000L00.jpg"),
        "interval": (24, 4, 8, "320x280", "interval/001/L/S1001L01", "CASIA-Iris-Interval/001/L/S1001L01.jpg"),
        "lamp": (24, 4, 8, "640x480", "lamp/001/L/S2001L01", "CASIA-Iris-Lamp/001/L/S2001L01.jpg"),
        "syn": (12, 4, 4, "640x480", "syn/000/S/S6000S00", "CASIA-Iris-Syn/000/S6000S00.jpg"),
    }
    for dataset, (n_images, n_subjects, n_classes, resolution, first_id, first_path) in expected.items():
        df = layout.load_manifest(smoke_cfg, dataset)
        assert list(df.columns) == layout.MANIFEST_COLUMNS
        assert len(df) == n_images and df["subject_id"].nunique() == n_subjects and df["class_id"].nunique() == n_classes
        assert df.iloc[0]["image_id"] == first_id and df.iloc[0]["rel_path"] == first_path
        assert set(df["dataset"]) == {dataset}
        assert all(isinstance(s, str) and len(s) == 3 for s in df["subject_id"])  # zeros à esquerda preservados
        assert (df["class_id"] == df["dataset"] + ":" + df["subject_id"] + ":" + df["eye"]).all()
        assert set(df["eye"]) == ({"S"} if dataset == "syn" else {"L", "R"})
        assert layout.image_path(smoke_cfg, df.iloc[-1]["rel_path"]).is_file()
        summary = __import__("json").loads(layout.summary_path(smoke_cfg, dataset).read_text(encoding="utf-8"))
        assert summary["synthetic"] is True and summary["resolutions"] == {resolution: n_images}
        assert summary["unreadable_files"] == [] and summary["duplicate_ids"] == []
        assert summary["ignored_files"] == {".txt": 1}  # só o LEIA-ME
        assert summary["manifest_sha256"] == layout.file_sha256(layout.manifest_path(smoke_cfg, dataset))
        assert summary["duplicate_content"] == [] and summary["duplicate_content_stats"]["groups"] == 0
        for _, row in df.iloc[[0, len(df) // 2, -1]].iterrows():
            raw_bytes = layout.image_path(smoke_cfg, row["rel_path"]).read_bytes()
            assert row["content_sha256"] == hashlib.sha256(raw_bytes).hexdigest()
        assert df["content_sha256"].is_unique


def test_build_manifest_is_resumable(smoke_cfg):
    path = layout.manifest_path(smoke_cfg, "syn")
    before = path.stat().st_mtime_ns
    summary = index.build_manifest(smoke_cfg, "syn")
    assert path.stat().st_mtime_ns == before and summary["images"] == 12


def test_old_or_altered_manifest_is_refused_without_force(smoke_cfg, tmp_path):
    other = load_config(smoke_cfg.config_path, overrides={"paths": {"manifests": str(tmp_path)}})
    summary = index.build_manifest(other, "syn")
    csv_path, json_path = layout.manifest_path(other, "syn"), layout.summary_path(other, "syn")
    assert summary["images"] == 12 and index.build_manifest(other, "syn") == json.loads(json_path.read_text(encoding="utf-8"))
    good = csv_path.read_text(encoding="utf-8")
    # manifesto do esquema antigo: sem a coluna content_sha256
    df = layout.load_manifest(other, "syn")
    df.drop(columns=["content_sha256"]).to_csv(csv_path, index=False)
    with pytest.raises(RuntimeError, match="esquema antigo") as error:
        index.build_manifest(other, "syn")
    assert "--force" in str(error.value) and "content_sha256" in str(error.value)
    # manifesto alterado depois de gerado (o resumo guarda o hash do arquivo)
    csv_path.write_text(good.replace("syn/000/S/S6000S00", "syn/000/S/S6000S99", 1), encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest_sha256"):
        index.build_manifest(other, "syn")
    index.build_manifest(other, "syn", force=True)
    assert csv_path.read_text(encoding="utf-8") == good
