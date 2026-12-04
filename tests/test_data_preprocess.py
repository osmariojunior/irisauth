"""Testes do pré-processamento: fidelidade ao notebook, formato, faixa, preenchimento e cache."""
import json
import logging
import os
import stat

import cv2
import numpy as np
import pytest

from irisauth.config import load_config
from irisauth.data import layout, preprocess


def notebook_resize(img, target_height=150, target_width=150, pad_value=255):
    """Cópia literal de resize_keep_aspect_ration do notebook da prova de conceito."""
    aspect_ratio = img.shape[1] / img.shape[0]
    if aspect_ratio > target_width / target_height:
        new_width = target_width
        new_height = int(target_width / aspect_ratio)
    else:
        new_height = target_height
        new_width = int(target_height * aspect_ratio)
    resized_img = cv2.resize(img, (new_width, new_height))
    preprocessed_img = np.full((target_height, target_width), pad_value, dtype=np.uint8)
    x_offset = (target_width - new_width) // 2
    y_offset = (target_height - new_height) // 2
    preprocessed_img[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized_img
    return preprocessed_img


@pytest.mark.parametrize("shape", [(480, 640), (280, 320), (400, 200), (300, 300), (150, 150), (37, 501)])
def test_matches_notebook_implementation(shape):
    img = np.random.default_rng(sum(shape)).integers(0, 256, size=shape, dtype=np.uint8)
    out = preprocess.resize_keep_aspect(img, 150, 150, 255)
    assert out.shape == (150, 150) and out.dtype == np.uint8
    assert np.array_equal(out, notebook_resize(img))
    as_float = preprocess.preprocess_image(img)
    assert np.allclose(as_float[..., 0], notebook_resize(img) / 255.0, atol=1e-7)  # notebook: img/255.


def test_shape_dtype_and_range():
    img = np.random.default_rng(0).integers(0, 256, size=(480, 640), dtype=np.uint8)
    out = preprocess.preprocess_image(img)
    assert out.shape == (150, 150, 1) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_centred_padding_with_255_for_casia_resolutions():
    # 640x480 -> 150x112 centralizado: 19 linhas de preenchimento em cima e 19 embaixo
    out = preprocess.preprocess_image(np.zeros((480, 640), np.uint8))[..., 0]
    assert np.all(out[:19] == 1.0) and np.all(out[131:] == 1.0) and np.all(out[19:131] == 0.0)
    # 320x280 -> 150x131: 9 linhas em cima e 10 embaixo
    out = preprocess.preprocess_image(np.zeros((280, 320), np.uint8))[..., 0]
    assert np.all(out[:9] == 1.0) and np.all(out[140:] == 1.0) and np.all(out[9:140] == 0.0)
    # imagem "em pé": preenchimento nas laterais
    out = preprocess.preprocess_image(np.zeros((400, 200), np.uint8))[..., 0]
    assert np.all(out[:, :37] == 1.0) and np.all(out[:, 112:] == 1.0) and np.all(out[:, 37:112] == 0.0)
    # outro valor de preenchimento
    out = preprocess.preprocess_uint8(np.full((480, 640), 200, np.uint8), pad_value=0)
    assert np.all(out[:19] == 0) and np.all(out[19:131] == 200)


def test_other_target_size_is_one_config_change_away(repo_root):
    cfg = load_config(repo_root / "configs" / "smoke.yaml", overrides={"preprocess": {"height": 128, "width": 128}})
    img = np.random.default_rng(1).integers(0, 256, size=(480, 640), dtype=np.uint8)
    out = preprocess.preprocess_from_config(cfg, img)
    assert out.shape == (128, 128, 1)
    assert np.array_equal(np.rint(out[..., 0] * 255).astype(np.uint8), notebook_resize(img, 128, 128))


def test_path_and_array_inputs_agree(tmp_path):
    gray = np.random.default_rng(2).integers(0, 256, size=(480, 640), dtype=np.uint8)
    path = tmp_path / "olho.png"  # PNG é sem perdas
    assert cv2.imwrite(str(path), gray)
    from_path = preprocess.preprocess_image(path)
    assert np.array_equal(from_path, preprocess.preprocess_image(str(path)))
    assert np.array_equal(from_path, preprocess.preprocess_image(gray))
    assert np.array_equal(from_path, preprocess.preprocess_image(gray[..., None]))
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    assert np.array_equal(from_path, preprocess.preprocess_image(bgr))
    assert np.array_equal(from_path, preprocess.preprocess_image(bgr[..., ::-1], rgb=True))
    assert np.array_equal(from_path, preprocess.preprocess_image(gray.astype(np.float32) / 255.0))


def test_unreadable_inputs_raise(tmp_path):
    bad = tmp_path / "ruim.jpg"
    bad.write_bytes(b"nao e imagem")
    with pytest.raises(ValueError):
        preprocess.preprocess_image(bad)
    with pytest.raises((FileNotFoundError, ValueError)):
        preprocess.preprocess_image(tmp_path / "nao_existe.jpg")
    with pytest.raises(ValueError):
        preprocess.preprocess_image(np.zeros((4, 4, 2), np.uint8))


def test_to_model_input_batches():
    batch = np.random.default_rng(3).integers(0, 256, size=(5, 150, 150), dtype=np.uint8)
    out = preprocess.to_model_input(batch)
    assert out.shape == (5, 150, 150, 1) and out.dtype == np.float32
    assert np.allclose(out[..., 0], batch / 255.0, atol=1e-7)


def test_cache_builder(smoke_cfg):
    path = preprocess.build_cache(smoke_cfg, "interval")
    npy, meta = preprocess.cache_paths(smoke_cfg, "interval")
    assert path == npy and npy.name == "interval_150x150_pad255.npy" and meta.is_file()
    assert npy.parent == smoke_cfg.paths.artifacts / "cache"
    images, ids = preprocess.load_cache(smoke_cfg, "interval")
    manifest = layout.load_manifest(smoke_cfg, "interval")
    assert images.shape == (24, 150, 150) and images.dtype == np.uint8
    assert ids == manifest["image_id"].tolist()
    for row in (0, 11, 23):
        direct = preprocess.preprocess_uint8(layout.image_path(smoke_cfg, manifest.iloc[row]["rel_path"]))
        assert np.array_equal(images[row], direct)
    assert np.all(images[:, :9] == 255) and np.all(images[:, 140:] == 255)  # preenchimento do 320x280
    assert images[:, 9:140].std() > 10                                       # e conteúdo no meio
    before = npy.stat().st_mtime_ns
    preprocess.build_cache(smoke_cfg, "interval")                            # retomável: não refaz
    assert npy.stat().st_mtime_ns == before
    first_hash = layout.file_sha256(npy)
    preprocess.build_cache(smoke_cfg, "interval", force=True)
    assert np.array_equal(np.load(npy), np.asarray(images))
    assert layout.file_sha256(npy) == first_hash                             # o .npy refeito é idêntico byte a byte


def _own_artifacts(smoke_cfg, tmp_path, **extra):
    """Mesmo perfil, com artefatos (e portanto o cache) em um diretório só deste teste."""
    return load_config(smoke_cfg.config_path, overrides={"paths": {"artifacts": str(tmp_path / "artifacts"), **extra}})


def test_cache_metadata_records_hash_and_opencv_version(smoke_cfg, tmp_path):
    cfg = _own_artifacts(smoke_cfg, tmp_path)
    npy = preprocess.build_cache(cfg, "lamp")
    _, meta_path = preprocess.cache_paths(cfg, "lamp")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta == preprocess.read_cache_meta(cfg, "lamp")
    assert meta["npy_sha256"] == layout.file_sha256(npy)
    assert meta["opencv_version"] == cv2.__version__
    assert meta["manifest_sha256"] == layout.file_sha256(layout.manifest_path(cfg, "lamp"))
    assert (meta["n_images"], meta["height"], meta["width"], meta["pad_value"], meta["dtype"]) == (24, 150, 150, 255, "uint8")
    assert meta["canary_rows"] == preprocess.canary_rows(24) and len(meta["canary_rows"]) == 16
    assert meta["canary_rows"][0] == 0 and meta["canary_rows"][-1] == 23
    assert preprocess.canary_rows(20000)[:2] == [0, 1333] and len(preprocess.canary_rows(20000)) == 16
    assert preprocess.canary_rows(5) == [0, 1, 2, 3, 4] and preprocess.canary_rows(0) == []
    # nenhum temporário sobra e os arquivos ficam legíveis (mkstemp cria com 0600)
    assert sorted(p.name for p in npy.parent.iterdir()) == ["lamp_150x150_pad255.json", "lamp_150x150_pad255.npy"]
    assert stat.S_IMODE(npy.stat().st_mode) == 0o644 and stat.S_IMODE(meta_path.stat().st_mode) == 0o644
    images, _ = preprocess.load_cache(cfg, "lamp", build=False)
    preprocess.check_cache(cfg, "lamp", images, meta, full=True)             # conferência completa (SHA-256 do .npy)
    with pytest.raises(FileNotFoundError):
        preprocess.read_cache_meta(cfg, "interval")


def test_cache_uses_a_unique_temporary_name(smoke_cfg, tmp_path, monkeypatch):
    """Dois processos refazendo o cache ao mesmo tempo não podem escrever no mesmo temporário."""
    cfg = _own_artifacts(smoke_cfg, tmp_path)
    seen = []
    original = np.lib.format.open_memmap

    def spy(filename, *args, **kwargs):
        seen.append(os.fspath(filename))
        return original(filename, *args, **kwargs)

    monkeypatch.setattr(np.lib.format, "open_memmap", spy)
    preprocess.build_cache(cfg, "syn")
    preprocess.build_cache(cfg, "syn", force=True)
    npy, _ = preprocess.cache_paths(cfg, "syn")
    assert len(seen) == 2 and seen[0] != seen[1]
    for name in seen:
        assert os.path.dirname(name) == str(npy.parent)                       # mesma pasta: o rename é atômico
        assert name != str(npy) and os.path.basename(name) != "syn_150x150_pad255.tmp.npy"
        assert not os.path.exists(name)


def test_failed_build_cleans_up_and_keeps_the_previous_cache(smoke_cfg, tmp_path, monkeypatch):
    cfg = _own_artifacts(smoke_cfg, tmp_path)
    npy = preprocess.build_cache(cfg, "syn")
    _, meta_path = preprocess.cache_paths(cfg, "syn")
    before = (layout.file_sha256(npy), meta_path.read_text(encoding="utf-8"))
    original = preprocess.preprocess_uint8
    calls = {"n": 0}

    def failing(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > 5:
            raise OSError("disco cheio (simulado)")
        return original(*args, **kwargs)

    monkeypatch.setattr(preprocess, "preprocess_uint8", failing)
    with pytest.raises(OSError, match="simulado"):
        preprocess.build_cache(cfg, "syn", force=True)
    monkeypatch.setattr(preprocess, "preprocess_uint8", original)
    assert sorted(p.name for p in npy.parent.iterdir()) == ["syn_150x150_pad255.json", "syn_150x150_pad255.npy"]
    assert (layout.file_sha256(npy), meta_path.read_text(encoding="utf-8")) == before
    images, ids = preprocess.load_cache(cfg, "syn", build=False)             # o cache anterior continua válido
    assert images.shape == (12, 150, 150) and len(ids) == 12


def test_canary_detects_corruption_and_never_rebuilds(smoke_cfg, tmp_path, caplog):
    cfg = _own_artifacts(smoke_cfg, tmp_path)
    npy = preprocess.build_cache(cfg, "thousand")
    meta = preprocess.read_cache_meta(cfg, "thousand")
    canary = meta["canary_rows"]
    outside = next(r for r in range(meta["n_images"]) if r not in canary)

    def poke(row):
        data = np.load(npy, mmap_mode="r+")
        data[row, 75, 75] ^= 0xFF
        data.flush()
        del data

    # linha fora do canário: a carga passa, a conferência completa (SHA-256) acusa
    poke(outside)
    images, _ = preprocess.load_cache(cfg, "thousand", build=False)
    with pytest.raises(RuntimeError, match="SHA-256"):
        preprocess.check_cache(cfg, "thousand", images, meta, full=True)
    del images
    poke(outside)
    # linha do canário: a carga falha, com build=True também, e o arquivo NÃO é refeito
    poke(canary[7])
    stamp = npy.stat().st_mtime_ns
    caplog.clear()  # só vale o que for registrado daqui em diante (o nível do logger pode vir de outro teste)
    with caplog.at_level(logging.WARNING, logger="irisauth"):
        for build in (False, True):
            with pytest.raises(RuntimeError, match="não confere com a imagem"):
                preprocess.load_cache(cfg, "thousand", build=build)
    assert npy.stat().st_mtime_ns == stamp and not caplog.records
    poke(canary[7])
    assert preprocess.load_cache(cfg, "thousand", build=False)[0].shape == (80, 150, 150)
    assert layout.file_sha256(npy) == meta["npy_sha256"]


def test_opencv_version_mismatch_raises_instead_of_rebuilding(smoke_cfg, tmp_path, caplog):
    cfg = _own_artifacts(smoke_cfg, tmp_path)
    npy = preprocess.build_cache(cfg, "interval")
    _, meta_path = preprocess.cache_paths(cfg, "interval")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps(dict(meta, opencv_version="4.7.0")) + "\n", encoding="utf-8")
    stamp = npy.stat().st_mtime_ns
    caplog.clear()  # só vale o que for registrado daqui em diante (o nível do logger pode vir de outro teste)
    with caplog.at_level(logging.WARNING, logger="irisauth"):
        with pytest.raises(RuntimeError, match="4.7.0") as error:
            preprocess.load_cache(cfg, "interval")                           # build=True: mesmo assim não refaz
    assert cv2.__version__ in str(error.value) and "--force" in str(error.value)
    assert npy.stat().st_mtime_ns == stamp and not caplog.records
    assert preprocess.build_cache(cfg, "interval") == npy and npy.stat().st_mtime_ns == stamp  # "confere" com o manifesto
    preprocess.build_cache(cfg, "interval", force=True)                      # refazer é sempre um ato explícito
    assert preprocess.read_cache_meta(cfg, "interval")["opencv_version"] == cv2.__version__
    assert preprocess.load_cache(cfg, "interval")[0].shape == (24, 150, 150)


def test_implicit_rebuild_logs_a_warning(smoke_cfg, tmp_path, caplog):
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    for name in ("lamp.csv", "lamp_summary.json"):
        (manifests / name).write_bytes((smoke_cfg.paths.manifests / name).read_bytes())
    cfg = _own_artifacts(smoke_cfg, tmp_path, manifests=str(manifests))
    npy, meta_path = preprocess.cache_paths(cfg, "lamp")

    def warnings():
        return [r for r in caplog.records if r.levelno == logging.WARNING and "RECONSTRUINDO" in r.getMessage()]

    # 1) cache ausente
    with pytest.raises(FileNotFoundError, match="ausente"):
        preprocess.load_cache(cfg, "lamp", build=False)
    with caplog.at_level(logging.INFO, logger="irisauth"):
        images, ids = preprocess.load_cache(cfg, "lamp")
    assert images.shape == (24, 150, 150) and len(warnings()) == 1 and "ausente" in warnings()[0].getMessage()
    # 2) cache válido: nenhuma reconstrução, nenhum aviso
    caplog.clear()
    stamp = npy.stat().st_mtime_ns
    with caplog.at_level(logging.INFO, logger="irisauth"):
        preprocess.load_cache(cfg, "lamp")
    assert npy.stat().st_mtime_ns == stamp and not warnings()
    # 3) o manifesto mudou (uma coluna a mais muda o hash do arquivo): reconstrução implícita, com aviso
    path = layout.manifest_path(cfg, "lamp")
    path.write_text(path.read_text(encoding="utf-8").replace("\n", ",\n").replace("content_sha256,", "content_sha256,extra", 1),
                    encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="manifesto mudou"):
        preprocess.load_cache(cfg, "lamp", build=False)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="irisauth"):
        preprocess.load_cache(cfg, "lamp")
    assert len(warnings()) == 1 and "manifesto mudou" in warnings()[0].getMessage()
    assert preprocess.read_cache_meta(cfg, "lamp")["manifest_sha256"] == layout.file_sha256(path)
    # 4) metadados de formato antigo (sem npy_sha256/opencv_version): tratado como desatualizado
    meta = preprocess.read_cache_meta(cfg, "lamp")
    old = {k: v for k, v in meta.items() if k not in ("npy_sha256", "opencv_version", "canary_rows", "format")}
    meta_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="formato antigo"):
        preprocess.load_cache(cfg, "lamp", build=False)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="irisauth"):
        preprocess.load_cache(cfg, "lamp")
    assert len(warnings()) == 1 and preprocess.read_cache_meta(cfg, "lamp")["npy_sha256"] == layout.file_sha256(npy)
