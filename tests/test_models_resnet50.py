"""Variantes do sistema A e braço exploratório ResNet50 (``docs/variantes.md``).

Sem rede: os modelos são construídos com ``weights=None`` (inicialização aleatória) e o arquivo de
pesos da ImageNet nunca é lido aqui; a conferência do arquivo é testada com arquivos fabricados.
O treino de fumaça usa o perfil miniatura (dados SINTÉTICOS, CPU, 2 + 2 épocas): só verifica o
encanamento das duas fases, da retomada e das saídas da variante.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

FOLD = 0
# Impressão digital do treino dos modelos principais (perfil completo, fold 0): os acréscimos de
# variantes não podem mudá-la (seria recusar os cinco modelos já treinados).
FULL_FOLD0_FINGERPRINT = "ad8743c2f4509cb53163629464c8f6588777598d007e4e8a4c677c8d6c2c1811"
# Idem para os modelos do braço ResNet50 (configs/variants/resnet50.yaml, fold 0), treinados com os BN do backbone
# em modo de treino na fase 2 (ver test_resnet50_backbone_batchnorm_mode_in_each_phase_documents_what_ran).
RESNET50_FOLD0_FINGERPRINT = "ea80cfd559ce01bb0d7f9ceb55c8591c529b96e8ea96d9b7fd08cdf12ed8ab2e"
# Chaves de ModelSpec.to_dict da CNN principal (as de antes do braço ResNet50).
POC_SPEC_KEYS = {"height", "width", "channels", "embedding_dim", "activation", "embedding_activation",
                 "bn_momentum", "gaussian_noise", "dropout_rates"}
RESNET_SECTIONS = {
    "model": {"backbone": "resnet50", "embedding_dim": 128, "embedding_activation": "linear", "head_dropout": 0.4,
              "pretrained": None},
    "train": {"epochs": 4, "learning_rate": 0.0001, "frozen_backbone": {"epochs": 2, "learning_rate": 0.001}},
    "arcface": {"margin_hold_epochs": 2, "margin_warmup_epochs": 1},
}


@pytest.fixture(scope="module", autouse=True)
def _tf_cpu():
    from irisauth.config import configure_tensorflow

    try:
        configure_tensorflow(device="cpu")
    except RuntimeError:
        pass


def write_variant(directory: Path, base: Path, name: str = "resnet50", **sections) -> Path:
    """Arquivo ``<directory>/variants/<name>.yaml`` com ``_base_`` no perfil ``base``."""
    data = {"_base_": str(base), "variant": name, **(sections or RESNET_SECTIONS)}
    path = directory / "variants" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture()
def variant_cfg(smoke_cfg_path, tmp_path):
    from irisauth.models.variants import load_variant_config

    return load_variant_config(write_variant(tmp_path, smoke_cfg_path))


# ----------------------------------------------------------------------------
# Especificação e impressão digital (sem TensorFlow)
# ----------------------------------------------------------------------------

def test_poc_spec_and_train_params_keep_the_old_fingerprint_content(smoke_cfg):
    from irisauth.models.modelspec import ModelSpec, model_spec_from_config
    from irisauth.models.train import TRAIN_PARAMS_LATER_DEFAULTS, train_params_from_config

    spec = model_spec_from_config(smoke_cfg)
    assert spec.backbone == "poc_cnn" and not spec.is_pretrained and not spec.has_frozen_part
    assert set(spec.to_dict()) == POC_SPEC_KEYS
    params = train_params_from_config(smoke_cfg)
    assert params.frozen_epochs == 0 and params.frozen_learning_rate is None
    assert not set(TRAIN_PARAMS_LATER_DEFAULTS) & set(params.to_dict())
    with pytest.raises(ValueError, match="pré-treinados"):
        ModelSpec(pretrained="imagenet", pretrained_sha256="0" * 64)


def test_full_profile_fingerprint_is_unchanged(repo_root):
    """A impressão digital dos modelos principais já treinados (perfil completo, fold 0) continua a mesma."""
    from irisauth.config import load_config
    from irisauth.data import layout
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload

    cfg = load_config(repo_root / "configs" / "full.yaml")
    if not (layout.split_path(cfg, 0).is_file() and layout.manifest_path(cfg, "thousand").is_file()
            and layout.pairs_path(cfg, layout.thousand_pairset_name("val", 0)).is_file()):
        pytest.skip("dados do perfil completo ausentes nesta máquina")
    assert fingerprint_of(training_fingerprint_payload(cfg, 0)) == FULL_FOLD0_FINGERPRINT


def test_full_profile_resnet50_fingerprint_is_unchanged(repo_root):
    """A impressão digital dos cinco modelos já treinados do braço ResNet50 (fold 0) continua a mesma.

    A decisão de 18/11/2026 foi corrigir só o texto (BN em modo de treino na fase 2), sem retreinar.
    """
    from irisauth.config import load_config
    from irisauth.data import layout
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload
    from irisauth.models.variants import load_variant_config

    cfg = load_config(repo_root / "configs" / "full.yaml")
    if not (layout.split_path(cfg, 0).is_file() and layout.manifest_path(cfg, "thousand").is_file()
            and layout.pairs_path(cfg, layout.thousand_pairset_name("val", 0)).is_file()):
        pytest.skip("dados do perfil completo ausentes nesta máquina")
    vcfg = load_variant_config(repo_root / "configs" / "variants" / "resnet50.yaml")
    assert fingerprint_of(training_fingerprint_payload(vcfg, 0)) == RESNET50_FOLD0_FINGERPRINT


def test_resnet50_spec_validation_and_fingerprint(smoke_cfg, variant_cfg):
    from irisauth.models.modelspec import ModelSpec, model_spec_from_config
    from irisauth.models.train import (
        check_phase_config, payload_differences, phase_learning_rate, train_params_from_config, training_phase,
        training_fingerprint_payload,
    )

    spec = model_spec_from_config(variant_cfg)
    assert spec.backbone == "resnet50" and spec.embedding_activation == "linear" and spec.head_dropout == 0.4
    assert spec.has_frozen_part and not spec.is_pretrained
    assert set(spec.to_dict()) == {"backbone", "height", "width", "channels", "embedding_dim", "embedding_activation",
                                   "bn_momentum", "head_dropout", "pretrained", "pretrained_sha256"}
    for bad in ({"head_dropout": 1.0}, {"height": 16}, {"pretrained": "imagenet"},
                {"pretrained": "imagenet", "pretrained_sha256": "abc"}, {"pretrained": "outra"},
                {"pretrained_sha256": "0" * 64}):
        with pytest.raises(ValueError):
            ModelSpec(backbone="resnet50", **bad)
    with pytest.raises(ValueError, match="backbone"):
        ModelSpec(backbone="vgg16")

    params = train_params_from_config(variant_cfg)
    assert (params.frozen_epochs, params.frozen_learning_rate, params.learning_rate) == (2, 1e-3, 1e-4)
    assert [training_phase(params, e) for e in range(4)] == ["frozen", "frozen", "full", "full"]
    assert [phase_learning_rate(params, e) for e in (0, 1, 2)] == [1e-3, 1e-3, 1e-4]
    check_phase_config(spec, params)
    with pytest.raises(ValueError, match="não tem parte"):
        check_phase_config(model_spec_from_config(smoke_cfg), params)

    main, other = training_fingerprint_payload(smoke_cfg, FOLD), training_fingerprint_payload(variant_cfg, FOLD)
    keys = {line.split(":")[0].split(".")[0] for line in payload_differences(main, other)}
    assert keys == {"model", "train", "variant"} and other["variant"] == "resnet50"
    assert other["train"]["frozen_epochs"] == 2 and other["train"]["frozen_learning_rate"] == 1e-3


def test_pretrained_weights_file_is_checked_and_never_downloaded(smoke_cfg_path, tmp_path):
    from irisauth.config import load_config
    from irisauth.models import pretrained

    weights = tmp_path / "pesos_notop.h5"
    weights.write_bytes(b"pesos fabricados")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()

    def cfg_with(**section):
        base = {"weights": "imagenet", "file": str(weights), "bytes": weights.stat().st_size, "sha256": sha}
        return load_config(smoke_cfg_path, overrides={"model": {"backbone": "resnet50",
                                                                "pretrained": {**base, **section}}})

    info = pretrained.check_pretrained_weights(cfg_with())
    assert info["sha256"] == sha and info["file"] == str(weights) and info["bytes"] == weights.stat().st_size
    with pytest.raises(FileNotFoundError, match="não baixa"):
        pretrained.check_pretrained_weights(cfg_with(file=str(tmp_path / "ausente.h5")))
    with pytest.raises(RuntimeError, match="SHA-256"):
        pretrained.check_pretrained_weights(cfg_with(sha256="0" * 64))
    with pytest.raises(RuntimeError, match="bytes"):
        pretrained.check_pretrained_weights(cfg_with(bytes=94765736))
    with pytest.raises(ValueError):
        pretrained.check_pretrained_weights(cfg_with(sha256=None))
    assert pretrained.check_pretrained_weights(load_config(smoke_cfg_path)) is None


def test_training_refuses_a_bad_weights_file_before_touching_anything(smoke_cfg_path, tmp_path):
    """Hash errado: o treino falha antes de criar a pasta de saída (e o --dry-run também)."""
    from irisauth.data import layout
    from irisauth.models import train
    from irisauth.models.variants import load_variant_config

    weights = tmp_path / "pesos.h5"
    weights.write_bytes(b"x" * 10)
    sections = {**RESNET_SECTIONS, "model": {**RESNET_SECTIONS["model"], "pretrained": {
        "weights": "imagenet", "file": str(weights), "bytes": 10, "sha256": "1" * 64}}}
    cfg = load_variant_config(write_variant(tmp_path, smoke_cfg_path, name="pesos_errados", **sections))
    out_dir = layout.e1_dir(cfg, FOLD)
    for call in (lambda: train.train(cfg, FOLD, device="cpu"), lambda: train.plan_training(cfg, FOLD, device="cpu")):
        with pytest.raises(RuntimeError, match="SHA-256"):
            call()
    assert not out_dir.exists()


# ----------------------------------------------------------------------------
# Mecanismo de variantes (sem TensorFlow)
# ----------------------------------------------------------------------------

def test_variant_resolution_paths_and_compatibility(smoke_cfg, smoke_cfg_path, tmp_path):
    from irisauth.data import layout
    from irisauth.models.variants import available_variants, load_variant_config, variant_config_path

    profile = tmp_path / "perfil.yaml"
    profile.write_text(yaml.safe_dump({"_base_": str(smoke_cfg_path)}), encoding="utf-8")
    path = write_variant(tmp_path, Path("../perfil.yaml"))
    assert variant_config_path(profile, "resnet50") == path
    assert available_variants(profile) == {"resnet50": path}
    cfg = load_variant_config(profile, "resnet50")
    assert cfg.variant == "resnet50" and Path(cfg.config_path) == path and cfg.profile == "smoke"
    assert load_variant_config(path).variant == "resnet50"
    assert load_variant_config(path, "resnet50").variant == "resnet50"
    with pytest.raises(ValueError, match="já é o arquivo"):
        load_variant_config(path, "outra")
    with pytest.raises(FileNotFoundError, match="não encontrada"):
        load_variant_config(profile, "inexistente")
    other_profile = tmp_path / "outro_perfil.yaml"
    other_profile.write_text(yaml.safe_dump({"_base_": str(smoke_cfg_path)}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match=r"_base_ = .*perfil\.yaml"):
        variant_config_path(other_profile, "resnet50")        # o arquivo existe, mas é de outro perfil
    with pytest.raises(ValueError, match="padrão"):
        variant_config_path(profile, "ResNet-50")

    # caminhos: o sistema A vai para e1_variantes/<nome>; o open-iris continua no tratamento principal
    assert layout.e1_dir(cfg, FOLD) == Path(smoke_cfg.paths.artifacts) / "e1_variantes" / "resnet50" / "fold0"
    assert layout.e1_results_dir(cfg) == Path(smoke_cfg.paths.results) / "e1_variantes" / "resnet50"
    assert layout.system_a_name(cfg) == "resnet50"
    pairset = layout.thousand_pairset_name("test", FOLD)
    assert layout.scores_path(cfg, FOLD, "openiris", pairset) == layout.scores_path(smoke_cfg, FOLD, "openiris", pairset)
    assert layout.scores_path(cfg, FOLD, "resnet50", pairset).parent == layout.e1_dir(cfg, FOLD)
    assert layout.pairs_path(cfg, pairset) == layout.pairs_path(smoke_cfg, pairset)

    # uma variante só muda o treino do sistema A
    for name, section in (("muda_protocolo", {"protocol": {"cv": {"val_subjects": 3}}}),
                          ("muda_caminhos", {"paths": {"artifacts": str(tmp_path / "outro")}}),
                          ("muda_avaliacao", {"e1": {"n_boot": 7}})):
        bad = write_variant(tmp_path, Path("../perfil.yaml"), name=name, **section)
        with pytest.raises(ValueError, match="só pode mudar o treino"):
            load_variant_config(bad)
    wrong_name = write_variant(tmp_path, Path("../perfil.yaml"), name="nome_do_arquivo", variant_x=1)
    data = yaml.safe_load(wrong_name.read_text(encoding="utf-8"))
    data["variant"] = "outro_nome"
    wrong_name.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="se chama"):
        load_variant_config(wrong_name)


def test_repository_resnet50_variant_files(repo_root):
    """configs/variants/resnet50.yaml (completo) e smoke/resnet50.yaml (fumaça): mesmos modelo e taxas."""
    from irisauth.config import load_config
    from irisauth.models.modelspec import model_spec_from_config
    from irisauth.models.train import train_params_from_config
    from irisauth.models.variants import load_variant_config

    full = load_variant_config(repo_root / "configs" / "full.yaml", "resnet50")
    smoke = load_variant_config(repo_root / "configs" / "smoke.yaml", "resnet50")
    assert Path(full.config_path) == repo_root / "configs" / "variants" / "resnet50.yaml"
    assert Path(smoke.config_path) == repo_root / "configs" / "variants" / "smoke" / "resnet50.yaml"
    assert (full.profile, smoke.profile) == ("full", "smoke")
    assert load_config(repo_root / "configs" / "full.yaml").model.backbone == "poc_cnn"    # o principal não muda
    spec = model_spec_from_config(full)
    assert spec.backbone == "resnet50" and spec.is_pretrained and spec.input_shape == (150, 150, 1)
    assert spec.pretrained_sha256 == "66c8b43daff3fcc15bc4f30e3d2a167e21a14d9c9598a5394e5516471f4af504"
    assert int(full.model.pretrained.bytes) == 94765736 and full.model.pretrained.file.endswith("notop.h5")
    assert full.model.pretrained.to_dict() == smoke.model.pretrained.to_dict()
    for key in ("backbone", "embedding_dim", "embedding_activation", "head_dropout"):
        assert full.model[key] == smoke.model[key], key
    p_full, p_smoke = train_params_from_config(full), train_params_from_config(smoke)
    assert (p_full.frozen_epochs, p_full.frozen_learning_rate, p_full.learning_rate, p_full.batch_size,
            p_full.epochs) == (3, 1e-3, 1e-4, 32, 60)
    assert (full.arcface.margin_hold_epochs, full.arcface.margin_warmup_epochs, full.arcface.margin) == (3, 10, 0.5)
    assert (p_smoke.frozen_epochs, p_smoke.epochs) == (2, 4)
    assert (p_smoke.frozen_learning_rate, p_smoke.learning_rate, p_smoke.batch_size, p_smoke.scale) == (
        p_full.frozen_learning_rate, p_full.learning_rate, p_full.batch_size, p_full.scale)
    assert not full.runtime.mixed_precision and not smoke.runtime.mixed_precision


# ----------------------------------------------------------------------------
# Modelo (TensorFlow na CPU, weights=None)
# ----------------------------------------------------------------------------

def test_resnet50_input_contract_preprocessing_and_head(tmp_path):
    import keras

    from irisauth.models.backbone import PRETRAINED_LAYER, build_models, pretrained_part
    from irisauth.models.embedder import IrisEmbedder
    from irisauth.models.modelspec import ModelSpec

    spec = ModelSpec(backbone="resnet50", height=64, width=64, embedding_activation="linear")
    trainer, inference, head = build_models(spec, num_classes=7, weights=None)
    assert inference.input_shape == (None, 64, 64, 1) and inference.output_shape == (None, 128)
    assert trainer.output_names == ["arcface", "cosine"]
    # pré-processamento no grafo == keras.applications.resnet50.preprocess_input do canal repetido em 0-255
    x = np.random.default_rng(0).random((3, 64, 64, 1), dtype=np.float32)
    to_base = keras.Model(inference.input, inference.get_layer("CaffePreprocess").output)
    want = keras.applications.resnet50.preprocess_input(np.repeat(x * 255.0, 3, axis=-1))
    np.testing.assert_allclose(np.asarray(to_base(x)), want, atol=1e-4)
    # cabeça BN-Dropout-FC-BN
    names = [layer.name for layer in inference.layers]
    assert names[names.index(PRETRAINED_LAYER):] == ["resnet50", "GAP", "HeadBN", "HeadDropout", "Dense1",
                                                     "EmbeddingBN", "L2Norm"]
    assert inference.get_layer("HeadDropout").rate == pytest.approx(0.4)
    dense = inference.get_layer("Dense1").get_config()
    assert dense["units"] == 128 and dense["activation"] == "linear"
    assert inference.get_layer("EmbeddingBN").get_config()["scale"] is False
    assert pretrained_part(inference).name == PRETRAINED_LAYER
    emb = np.asarray(inference(x, training=False))
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    # mesmo contrato do embedder (entrada uint8 HxW) e arquivo .keras só com camadas padrão
    path = tmp_path / "model.keras"
    inference.save(path)
    loaded = keras.saving.load_model(path, compile=False, safe_mode=True)
    np.testing.assert_allclose(np.asarray(loaded(x, training=False)), emb, atol=1e-5)
    embedder = IrisEmbedder(loaded, 64, 64, 255, batch_size=4)
    out = embedder.embed_preprocessed((x[..., 0] * 255).astype(np.uint8))
    assert out.shape == (3, 128)


def test_freeze_then_unfreeze_changes_only_what_it_should(smoke_cfg_path):
    import keras

    from irisauth.config import load_config
    from irisauth.models.backbone import pretrained_part
    from irisauth.models.modelspec import ModelSpec
    from irisauth.models.train import apply_training_phase, build_trainer, train_params_from_config

    cfg = load_config(smoke_cfg_path, overrides={"train": {"learning_rate": 1e-4, "frozen_backbone": {
        "epochs": 1, "learning_rate": 1e-3}}})
    params = train_params_from_config(cfg)
    spec = ModelSpec(backbone="resnet50", height=32, width=32, embedding_activation="linear")
    with pytest.raises(ValueError, match="pesos pré-treinados"):
        build_trainer(ModelSpec(backbone="resnet50", pretrained="imagenet", pretrained_sha256="0" * 64,
                                height=32, width=32), params, 5)
    built = build_trainer(spec, params, 5, epoch=0)
    base = pretrained_part(built.trainer)
    assert built.phase == "frozen" and not base.trainable
    assert float(built.optimizer.learning_rate) == pytest.approx(1e-3)
    rng = np.random.default_rng(3)
    xb = rng.random((8, 32, 32, 1), dtype=np.float32)
    yb = rng.integers(0, 5, 8).astype(np.int32)

    def snapshot(model):
        return [keras.ops.convert_to_numpy(w) for w in model.weights]

    base_before, dense_before = snapshot(base), keras.ops.convert_to_numpy(built.trainer.get_layer("Dense1").kernel)
    built.trainer.train_on_batch([xb, yb], built.targets(yb))
    # congelado: nenhum peso da ResNet (nem as médias móveis do BatchNorm, em modo de inferência) muda; a cabeça muda
    for a, b in zip(base_before, snapshot(base)):
        np.testing.assert_array_equal(a, b)
    assert not np.allclose(dense_before, keras.ops.convert_to_numpy(built.trainer.get_layer("Dense1").kernel))
    n_frozen_vars = len(built.optimizer.variables)

    apply_training_phase(built, params, "full")
    assert built.phase == "full" and base.trainable
    assert float(built.optimizer.learning_rate) == pytest.approx(1e-4)
    base_before = snapshot(base)
    built.trainer.train_on_batch([xb, yb], built.targets(yb))
    # destravado: pesos treináveis E médias móveis dos BN mudam (BN em modo de treino; ver o teste seguinte)
    changed = [not np.array_equal(a, b) for a, b in zip(base_before, snapshot(base))]
    assert sum(changed) > len(changed) // 2
    assert len(built.optimizer.variables) > n_frozen_vars
    apply_training_phase(built, params, "full")          # já está na fase: nada muda
    assert built.phase == "full"


def _bn_moving_stats(base):
    """``{nome da camada: (moving_mean, moving_variance)}`` dos BatchNormalization do submodelo ResNet50."""
    import keras

    return {layer.name: (keras.ops.convert_to_numpy(layer.moving_mean),
                         keras.ops.convert_to_numpy(layer.moving_variance))
            for layer in base.layers if isinstance(layer, keras.layers.BatchNormalization)}


def test_resnet50_backbone_batchnorm_mode_in_each_phase_documents_what_ran(smoke_cfg_path):
    """Comportamento REAL dos BN do backbone (parecer final de 18/11/2026, seção 3.1; decisão: só corrigir o texto).

    O ``base(x, training=False)`` de ``_build_resnet50_backbone`` não vale no treino: o Keras 3 sobrepõe o
    ``training`` gravado no grafo funcional. Na fase 1 (backbone congelado) os BN ficam em modo de inferência e as
    médias móveis não mudam; na fase 2 (destravado) os BN rodam em modo de TREINO e um único passo de treino já
    reestima ``moving_mean`` e ``moving_variance`` em TODAS as camadas BN do backbone. Foi assim que os cinco
    modelos do braço ResNet50 foram treinados; se este teste falhar, o código deixou de reproduzir esse treino.
    Na inferência (``training=False`` explícito na chamada), as médias móveis não mudam.
    """
    from irisauth.config import load_config
    from irisauth.models.backbone import pretrained_part
    from irisauth.models.modelspec import ModelSpec
    from irisauth.models.train import apply_training_phase, build_trainer, train_params_from_config

    cfg = load_config(smoke_cfg_path, overrides={"train": {"learning_rate": 1e-4, "frozen_backbone": {
        "epochs": 1, "learning_rate": 1e-3}}})
    params = train_params_from_config(cfg)
    spec = ModelSpec(backbone="resnet50", height=32, width=32, embedding_activation="linear")
    built = build_trainer(spec, params, 5, epoch=0)
    base = pretrained_part(built.trainer)
    rng = np.random.default_rng(11)
    # imagens claras (longe da média "caffe" subtraída no grafo): as estatísticas do lote diferem das iniciais
    xb = rng.uniform(0.6, 1.0, (8, 32, 32, 1)).astype(np.float32)
    yb = rng.integers(0, 5, 8).astype(np.int32)
    initial = _bn_moving_stats(base)
    assert len(initial) == 53                             # os 53 BN da ResNet50 (sem os da cabeça)

    # fase 1: congelado -> BN em modo de inferência; nada muda
    assert built.phase == "frozen"
    built.trainer.train_on_batch([xb, yb], built.targets(yb))
    for name, (mean, var) in _bn_moving_stats(base).items():
        np.testing.assert_array_equal(mean, initial[name][0], err_msg=name)
        np.testing.assert_array_equal(var, initial[name][1], err_msg=name)

    # fase 2: destravado -> BN em modo de TREINO, apesar do training=False do grafo
    apply_training_phase(built, params, "full")
    assert built.phase == "full" and base.trainable
    built.trainer.train_on_batch([xb, yb], built.targets(yb))
    after = _bn_moving_stats(base)
    changed_mean = [name for name, (mean, _var) in after.items() if not np.array_equal(mean, initial[name][0])]
    changed_var = [name for name, (_mean, var) in after.items() if not np.array_equal(var, initial[name][1])]
    assert len(changed_mean) == len(initial) and len(changed_var) == len(initial)
    assert base.get_layer("conv1_bn").name in changed_mean

    # inferência (como na extração dos embeddings): as médias móveis não mudam
    np.asarray(base(np.repeat(xb * 255.0, 3, axis=-1), training=False))
    for name, (mean, var) in _bn_moving_stats(base).items():
        np.testing.assert_array_equal(mean, after[name][0], err_msg=name)
        np.testing.assert_array_equal(var, after[name][1], err_msg=name)


# ----------------------------------------------------------------------------
# Treino de fumaça da variante (CPU, 2 + 2 épocas, com queda e retomada na troca de fase)
# ----------------------------------------------------------------------------

class Interrupted(Exception):
    pass


def test_resnet50_variant_smoke_training_with_resume_across_the_phase_change(variant_cfg, smoke_cfg, monkeypatch):
    import csv

    from irisauth.data import layout
    from irisauth.models import embed, train

    cfg = variant_cfg
    out_dir = layout.e1_dir(cfg, FOLD)
    assert out_dir == Path(smoke_cfg.paths.artifacts) / "e1_variantes" / "resnet50" / "fold0"
    primary_before = sorted(p.name for p in layout.e1_primary_dir(smoke_cfg, FOLD).glob("*")) \
        if layout.e1_primary_dir(smoke_cfg, FOLD).is_dir() else []

    original = train._write_history
    calls = {"n": 0}

    def flaky(path, rows):
        original(path, rows)
        calls["n"] += 1
        if calls["n"] == 2:
            raise Interrupted()

    monkeypatch.setattr(train, "_write_history", flaky)
    with pytest.raises(Interrupted):
        train.train(cfg, FOLD, force=True, device="cpu")
    monkeypatch.setattr(train, "_write_history", original)
    state = json.loads((out_dir / "checkpoint" / "state.json").read_text(encoding="utf-8"))
    assert state["epochs_done"] == 2 and "phase_changes" not in state
    assert state["phase_by_epoch"] == {"1": "frozen", "2": "frozen"}

    meta = train.train(cfg, FOLD, device="cpu")       # retoma na época 3, que já é da fase destravada
    assert meta["variant"] == "resnet50" and meta["system_name"] == "resnet50" and meta["exploratory"] is True
    assert meta["backbone"] == "resnet50" and meta["pretrained_weights"] is None
    assert meta["resumed_at_epochs"] == [2] and meta["epochs_run"] == 4 and meta["stop_reason"] == "max_epochs"
    assert meta["phase_changes"] == [{"at_epoch": 3, "phase": "full", "learning_rate": 1e-4}]
    assert meta["phase_by_epoch"] == {"1": "frozen", "2": "frozen", "3": "full", "4": "full"}
    assert [p["phase"] for p in meta["training_phases"]] == ["frozen", "full"]
    assert meta["first_full_margin_epoch"] == 4 and meta["best_epoch"] == 4 and not meta["selected_during_warmup"]
    assert "ResNet50" in meta["description"] and meta["model"]["backbone"] == "resnet50"
    with (out_dir / "history.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [float(r["learning_rate"]) for r in rows] == [1e-3, 1e-3, 1e-4, 1e-4]
    assert [float(r["margin"]) for r in rows] == [0.0, 0.0, 0.0, 0.5]
    # o modelo pronto é aceito pelo e1_run e pela extração; os embeddings ficam na pasta da variante
    assert train.check_finished_model(cfg, FOLD)["fingerprint"] == meta["fingerprint"]
    assert train.train(cfg, FOLD, device="cpu")["finished_at"] == meta["finished_at"]   # nada refeito
    path = embed.embed_dataset(cfg, FOLD, "thousand", device="cpu")
    assert path == layout.embeddings_path(cfg, FOLD, "thousand") and path.parent == out_dir
    with np.load(path, allow_pickle=False) as data:
        emb_meta = json.loads(str(data["meta"]))
        assert data["embeddings"].shape[1] == 128
    assert emb_meta["variant"] == "resnet50" and emb_meta["system_name"] == "resnet50"
    # o tratamento principal não foi tocado e o modelo da variante não serve como o principal
    after = sorted(p.name for p in layout.e1_primary_dir(smoke_cfg, FOLD).glob("*")) \
        if layout.e1_primary_dir(smoke_cfg, FOLD).is_dir() else []
    assert after == primary_before
    with pytest.raises(RuntimeError, match="NÃO será reaproveitado"):
        train.assert_model_matches_partition(smoke_cfg, FOLD, meta=meta)
