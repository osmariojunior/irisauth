"""Testes do carregamento de configuração."""
from pathlib import Path

import pytest

from irisauth.config import Config, load_config, resolve_path


def test_full_profile_protocol(repo_root):
    cfg = load_config(repo_root / "configs" / "full.yaml")
    assert cfg.profile == "full"
    cv = cfg.protocol.cv
    assert (cv.dataset, cv.n_folds, cv.partition_seed, cv.val_subjects) == ("thousand", 5, 20261215, 80)
    assert cfg.protocol.folds == [0, 1, 2, 3, 4]
    assert cfg.protocol.fold_seeds == [11, 23, 37, 53, 71]
    assert "seeds" not in cfg.protocol and "split" not in cfg.protocol       # esquema antigo
    assert cfg.variant is None                                                # tratamento principal
    assert cfg.protocol.impostor_rule == "exclude_same_subject"
    assert cfg.protocol.max_impostor_pairs.thousand_test is None
    assert cfg.protocol.max_impostor_pairs.interval_all == 2_000_000
    assert cfg.protocol.max_impostor_pairs.lamp_all == 2_000_000
    assert (cfg.preprocess.height, cfg.preprocess.width, cfg.preprocess.pad_value) == (150, 150, 255)
    assert cfg.e1.delta_eer_pp == 1.0 and cfg.e1.n_boot == 1000 and cfg.e1.fmr_targets == [0.01, 0.001]
    assert cfg.e2.delta2_eer_pp == 1.0 and cfg.e2.biohash_bits <= cfg.model.embedding_dim
    assert cfg.paths.raw == repo_root / "data" / "raw"
    assert cfg.paths.artifacts == repo_root / "artifacts" / "full"
    assert cfg.paths.results == repo_root / "results" / "full"
    assert "synthetic" not in cfg


def test_baseline_workers_is_a_fixed_safe_value(repo_root):
    # 16 GB: o automático (null = número de CPUs = 10 processos) reiniciou a máquina em 11/11/2026.
    for profile in ("full", "smoke"):
        assert load_config(repo_root / "configs" / f"{profile}.yaml").baseline.workers == 4


@pytest.mark.parametrize("profile", ["full", "smoke"])
def test_fold_seeds_differ_from_fold_indices_in_every_profile(repo_root, profile):
    cfg = load_config(repo_root / "configs" / f"{profile}.yaml")
    seeds = cfg.protocol.fold_seeds
    assert len(seeds) == cfg.protocol.cv.n_folds and len(set(seeds)) == len(seeds)
    assert all(seed != k for k, seed in enumerate(seeds))
    assert not set(seeds) & set(range(cfg.protocol.cv.n_folds))  # nenhuma semente passa por índice de fold


def test_smoke_profile_overrides_base(repo_root):
    cfg = load_config(repo_root / "configs" / "smoke.yaml")
    assert cfg.profile == "smoke"
    assert cfg.paths.raw == repo_root / "data" / "smoke" / "raw"
    assert cfg.paths.artifacts == repo_root / "artifacts" / "smoke"
    assert cfg.paths.results == repo_root / "results" / "smoke"
    assert cfg.datasets.thousand == "CASIA-Iris-Thousand"  # herdado da base
    assert cfg.protocol.pair_sampling_seed == 20261215  # herdado da base
    assert "synthetic" in cfg
    # 40 indivíduos sintéticos em 5 folds (28/4/8 por fold); só dois folds são executados
    cv = cfg.protocol.cv
    assert (cv.dataset, cv.n_folds, cv.partition_seed, cv.val_subjects) == ("thousand", 5, 20261215, 4)
    assert cfg.protocol.folds == [0, 1]
    assert cfg.protocol.fold_seeds == [11, 23, 37, 53, 71]  # herdadas da base
    assert cfg.synthetic.thousand.subjects == 40


def test_tiny_fixture_profile(smoke_cfg):
    cv = smoke_cfg.protocol.cv
    assert (cv.n_folds, cv.val_subjects) == (5, 2) and smoke_cfg.protocol.folds == [0, 1]
    assert all(seed != k for k, seed in enumerate(smoke_cfg.protocol.fold_seeds))
    assert smoke_cfg.variant is None


def test_paths_are_absolute_and_attribute_access(repo_root):
    cfg = load_config(repo_root / "configs" / "smoke.yaml")
    for key, value in cfg.paths.items():
        assert isinstance(value, Path) and value.is_absolute(), key
    assert cfg["paths"]["raw"] == cfg.paths.raw
    assert isinstance(cfg.protocol, Config) and isinstance(cfg.protocol.cv, Config)
    assert cfg.project_root == repo_root
    assert resolve_path(cfg, "blockchain") == repo_root / "blockchain"
    with pytest.raises(AttributeError, match="cfg.protocol.nao_existe"):
        _ = cfg.protocol.nao_existe
    as_dict = cfg.to_dict(stringify_paths=True)
    assert isinstance(as_dict["paths"]["raw"], str) and type(as_dict["protocol"]) is dict


def test_overrides_and_validation(repo_root, tmp_path):
    cfg = load_config(repo_root / "configs" / "smoke.yaml", overrides={"preprocess": {"height": 128, "width": 128}})
    assert (cfg.preprocess.height, cfg.preprocess.width, cfg.preprocess.pad_value) == (128, 128, 255)
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"_base_: {repo_root / 'configs' / 'base.yaml'}\npreprocess:\n  height: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="preprocess.height"):
        load_config(bad)


def _load(repo_root, **protocol):
    return load_config(repo_root / "configs" / "base.yaml", overrides={"protocol": protocol})


@pytest.mark.parametrize(
    "protocol, message",
    [
        ({"folds": [0, 5]}, "fora de 0..4"),                                   # fora de range(n_folds)
        ({"folds": [-1]}, "fora de 0..4"),
        ({"folds": [0, 0, 1]}, "repetidos"),
        ({"folds": []}, "protocol.folds"),
        ({"folds": [0, True]}, "protocol.folds"),                              # bool não é fold
        ({"folds": ["0"]}, "protocol.folds"),
        ({"fold_seeds": [11, 23, 37, 53]}, "fold_seeds tem 4"),                # len != n_folds
        ({"fold_seeds": [11, 23, 37, 53, 71, 89]}, "fold_seeds tem 6"),
        ({"fold_seeds": [11, 11, 37, 53, 71]}, "distintas"),
        ({"fold_seeds": [11, 23, 37, 53, 7.5]}, "fold_seeds"),
        ({"cv": {"n_folds": 1}}, "n_folds"),
        ({"cv": {"n_folds": 3}}, "fora de 0..2"),                              # folds herdados passam do novo n_folds
        ({"cv": {"n_folds": 3}, "folds": [0]}, "fold_seeds tem 5"),            # n_folds e fold_seeds andam juntos
        ({"cv": {"val_subjects": 0}}, "val_subjects"),
        ({"cv": {"partition_seed": None}}, "partition_seed"),
        ({"cv": {"dataset": "lamp"}}, "cv.dataset"),
    ],
)
def test_cv_validation(repo_root, protocol, message):
    with pytest.raises(ValueError, match=message):
        _load(repo_root, **protocol)


def test_consistent_reduced_cv_is_accepted(repo_root):
    cfg = _load(repo_root, cv={"n_folds": 3, "val_subjects": 2}, folds=[2], fold_seeds=[101, 102, 103])
    assert cfg.protocol.cv.n_folds == 3 and cfg.protocol.folds == [2] and cfg.protocol.fold_seeds == [101, 102, 103]


@pytest.mark.parametrize("old", [{"seeds": [11, 23]}, {"split": {"train_subjects": 720, "val_subjects": 80, "test_subjects": 200}}])
def test_old_seed_scheme_keys_are_refused(repo_root, old):
    with pytest.raises(ValueError, match="esquema antigo"):
        _load(repo_root, **old)


def test_missing_cv_section_is_an_error(repo_root, tmp_path):
    bare = tmp_path / "sem_cv.yaml"
    sections = "paths datasets preprocess runtime model train arcface e1 e2 e3 chain app".split()
    lines = [f"{name}: {{}}" for name in sections if name != "paths"]
    lines.append("paths: {raw: a, manifests: b, splits: c, pairs: d, artifacts: e, results: f}")
    lines.append("protocol: {impostor_rule: exclude_same_subject}")
    bare.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="protocol.cv ausente"):
        load_config(bare)


def test_variant_key(repo_root, tmp_path):
    base = repo_root / "configs" / "smoke.yaml"
    assert load_config(base).variant is None
    assert load_config(base, overrides={"variant": None}).variant is None
    assert load_config(base, overrides={"variant": "resnet50"}).variant == "resnet50"
    assert load_config(base, overrides={"variant": "sem_aumento"}).variant == "sem_aumento"
    # arquivo de variante: `_base_` apontando para o perfil + a chave de topo
    variant_file = tmp_path / "margem_zero.yaml"
    variant_file.write_text(f"_base_: {base}\nvariant: margem_zero\narcface:\n  margin: 0.0\n", encoding="utf-8")
    cfg = load_config(variant_file)
    assert cfg.variant == "margem_zero" and cfg.arcface.margin == 0.0 and cfg.profile == "smoke"
    for bad in ("ResNet50", "com espaco", "a-b", "", "ç", 5, ["x"], "a/b", "../x"):
        with pytest.raises(ValueError, match="variant"):
            load_config(base, overrides={"variant": bad})
    for reserved in ("cnn", "openiris", "openiris_noqa"):
        with pytest.raises(ValueError, match="reservado"):
            load_config(base, overrides={"variant": reserved})
