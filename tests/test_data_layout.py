"""Testes de irisauth.data.layout: nomes e caminhos por fold, variante, hashes de conteúdo e recusas."""
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from irisauth.config import load_config
from irisauth.data import layout


def _with(cfg, **overrides):
    return load_config(cfg.config_path, overrides=overrides)


# ----------------------------------------------------------------------------
# Repetição = fold; semente do fold; nomes
# ----------------------------------------------------------------------------

def test_fold_helpers(smoke_cfg):
    assert layout.n_folds(smoke_cfg) == 5
    assert layout.folds(smoke_cfg) == [0, 1]
    assert [layout.rep_tag(k) for k in (0, 4, 12)] == ["fold0", "fold4", "fold12"]
    assert layout.rep_tag(np.int64(3)) == "fold3"
    for bad in (-1, 1.0, "1", None, True):
        with pytest.raises(ValueError, match="fold inválido"):
            layout.rep_tag(bad)
    # a semente do fold nunca é o índice do fold
    assert [layout.fold_seed(smoke_cfg, k) for k in range(5)] == [11, 23, 37, 53, 71]
    assert all(layout.fold_seed(smoke_cfg, k) != k for k in range(5))
    # passar a SEMENTE onde se espera o fold é recusado
    for helper in (layout.fold_seed, layout.split_path, layout.e1_dir, layout.e1_primary_dir, layout.load_split):
        with pytest.raises(ValueError, match="fora do protocolo"):
            helper(smoke_cfg, 11)
    with pytest.raises(ValueError, match="fora do protocolo"):
        layout.embeddings_path(smoke_cfg, 5, "thousand")
    with pytest.raises(ValueError, match="fora do protocolo"):
        layout.scores_path(smoke_cfg, 23, "cnn", "interval_all")
    with pytest.raises(ValueError, match="fora do protocolo"):
        layout.pairset_names(smoke_cfg, fold=11)
    # fold fora de protocol.folds, mas dentro de range(n_folds), é válido para nomes e caminhos
    assert layout.split_path(smoke_cfg, 4).name == "thousand_fold4.json"


def test_no_function_takes_a_seed_parameter_for_the_repetition():
    """Emenda E2: funções que recebiam ``seed`` passam a receber ``fold``; nenhuma aceita os dois."""
    for name, func in inspect.getmembers(layout, inspect.isfunction):
        if func.__module__ != layout.__name__:
            continue
        assert "seed" not in inspect.signature(func).parameters, name


def test_frozen_api_signatures():
    expected = {
        "n_folds": ["cfg"], "folds": ["cfg"], "rep_tag": ["fold"], "fold_seed": ["cfg", "fold"],
        "variant": ["cfg"], "system_a_name": ["cfg"], "thousand_pairset_name": ["part", "fold"],
        "pairset_names": ["cfg", "fold"], "split_path": ["cfg", "fold"], "folds_map_path": ["cfg"],
        "load_split": ["cfg", "fold"], "split_images": ["cfg", "fold", "part", "manifest"],
        "e1_primary_dir": ["cfg", "fold"], "e1_dir": ["cfg", "fold"], "e1_results_dir": ["cfg"],
        "embeddings_path": ["cfg", "fold", "dataset"], "scores_path": ["cfg", "fold", "system", "pairset"],
        "validate_split": ["split", "manifest"], "split_content_sha256": ["split"],
        "pairset_content_sha256": ["pairset"],
    }
    for name, params in expected.items():
        assert list(inspect.signature(getattr(layout, name)).parameters) == params, name
    assert list(inspect.signature(layout.rows_content_sha256).parameters)[0] == "df"
    assert inspect.signature(layout.pairset_names).parameters["fold"].default is None


def test_pairset_names(smoke_cfg):
    assert layout.thousand_pairset_name("test", 0) == "thousand_test_fold0"
    assert layout.thousand_pairset_name("val", 3) == "thousand_val_fold3"
    with pytest.raises(ValueError):
        layout.thousand_pairset_name("train", 0)
    assert layout.pairset_names(smoke_cfg) == [
        "thousand_test_fold0", "thousand_val_fold0", "thousand_test_fold1", "thousand_val_fold1",
        "interval_all", "lamp_all",
    ]
    assert layout.pairset_names(smoke_cfg, fold=1) == ["thousand_test_fold1", "thousand_val_fold1", "interval_all", "lamp_all"]
    assert layout.pairset_names(smoke_cfg, fold=4)[0] == "thousand_test_fold4"
    assert layout.parse_thousand_pairset_name("thousand_val_fold3") == ("val", 3)
    assert layout.parse_thousand_pairset_name("lamp_all") is None
    assert layout.pairset_dataset("thousand_test_fold0") == "thousand" and layout.pairset_dataset("interval_all") == "interval"
    for old in ("thousand_test_seed11", "thousand_val_seed71"):
        with pytest.raises(ValueError, match="esquema antigo"):
            layout.parse_thousand_pairset_name(old)
        with pytest.raises(ValueError, match="esquema antigo"):
            layout.pairset_dataset(old)
        with pytest.raises(ValueError, match="esquema antigo"):
            layout.load_pairs(smoke_cfg, old)
    with pytest.raises(ValueError, match="desconhecido"):
        layout.pairset_dataset("thousand_test")


# ----------------------------------------------------------------------------
# Caminhos, com e sem variante
# ----------------------------------------------------------------------------

def test_paths_without_variant(smoke_cfg):
    art, res = smoke_cfg.paths.artifacts, smoke_cfg.paths.results
    assert layout.variant(smoke_cfg) is None and layout.system_a_name(smoke_cfg) == "cnn"
    assert layout.split_path(smoke_cfg, 1) == smoke_cfg.paths.splits / "thousand_fold1.json"
    assert layout.folds_map_path(smoke_cfg) == smoke_cfg.paths.splits / "thousand_folds.json"
    assert layout.e1_primary_dir(smoke_cfg, 0) == art / "e1" / "fold0"
    assert layout.e1_dir(smoke_cfg, 0) == layout.e1_primary_dir(smoke_cfg, 0)
    assert layout.e1_results_dir(smoke_cfg) == res / "e1"
    assert layout.embeddings_path(smoke_cfg, 1, "lamp") == art / "e1" / "fold1" / "embeddings_lamp.npz"
    assert layout.scores_path(smoke_cfg, 1, "cnn", "thousand_test_fold1") == art / "e1" / "fold1" / "scores_cnn_thousand_test_fold1.npz"
    assert layout.scores_path(smoke_cfg, 1, "openiris", "lamp_all") == art / "e1" / "fold1" / "scores_openiris_lamp_all.npz"


def test_paths_with_variant(smoke_cfg):
    cfg = _with(smoke_cfg, variant="resnet50")
    art, res = cfg.paths.artifacts, cfg.paths.results
    assert layout.variant(cfg) == "resnet50" and layout.system_a_name(cfg) == "resnet50"
    # o diretório do tratamento principal nunca depende da variante
    assert layout.e1_primary_dir(cfg, 0) == art / "e1" / "fold0" == layout.e1_primary_dir(smoke_cfg, 0)
    assert layout.e1_dir(cfg, 0) == art / "e1_variantes" / "resnet50" / "fold0"
    assert layout.e1_results_dir(cfg) == res / "e1_variantes" / "resnet50"
    assert layout.embeddings_path(cfg, 1, "thousand") == art / "e1_variantes" / "resnet50" / "fold1" / "embeddings_thousand.npz"
    name = layout.system_a_name(cfg)
    assert layout.scores_path(cfg, 1, name, "interval_all") == art / "e1_variantes" / "resnet50" / "fold1" / "scores_resnet50_interval_all.npz"
    # escores do open-iris (e das suas sensibilidades) não se duplicam por variante
    for system in ("openiris", "openiris_noqa"):
        assert layout.scores_path(cfg, 1, system, "interval_all") == art / "e1" / "fold1" / f"scores_{system}_interval_all.npz"
        assert layout.scores_path(cfg, 1, system, "interval_all") == layout.scores_path(smoke_cfg, 1, system, "interval_all")
    # partições e pares são os do perfil (a variante não os duplica)
    assert layout.split_path(cfg, 0) == layout.split_path(smoke_cfg, 0)
    assert layout.pairs_path(cfg, "lamp_all") == layout.pairs_path(smoke_cfg, "lamp_all")
    assert layout.pairset_names(cfg) == layout.pairset_names(smoke_cfg)
    assert layout.fold_seed(cfg, 1) == layout.fold_seed(smoke_cfg, 1)


# ----------------------------------------------------------------------------
# Manifesto
# ----------------------------------------------------------------------------

def test_manifest_has_content_hash_as_last_column_and_text_dtypes(smoke_cfg):
    assert layout.MANIFEST_COLUMNS[-1] == "content_sha256"
    df = layout.load_manifest(smoke_cfg, "thousand")
    assert list(df.columns) == layout.MANIFEST_COLUMNS
    for col in layout.MANIFEST_COLUMNS:
        if col in ("width", "height"):
            assert str(df[col].dtype) == "int32", col
        else:
            assert df[col].dtype == object and all(isinstance(v, str) for v in df[col]), col
    assert df["content_sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
    raw_header = layout.manifest_path(smoke_cfg, "thousand").read_text(encoding="utf-8").splitlines()[0]
    assert raw_header.split(",") == layout.MANIFEST_COLUMNS


def test_manifest_is_cast_by_name_not_by_position(smoke_cfg, tmp_path):
    """Colunas em outra ordem no arquivo (hash no meio) continuam saindo como texto, na ordem canônica."""
    df = layout.load_manifest(smoke_cfg, "interval")
    other = _with(smoke_cfg, paths={"manifests": str(tmp_path)})
    shuffled = ["content_sha256", "width", "image_id", "rel_path", "dataset", "height", "class_id", "eye", "subject_id"]
    df[shuffled].to_csv(layout.manifest_path(other, "interval"), index=False)
    again = layout.load_manifest(other, "interval")
    assert list(again.columns) == layout.MANIFEST_COLUMNS
    assert again.equals(df) and again["subject_id"].iloc[0] == "001"
    assert again["rel_path"].dtype == object and again["content_sha256"].dtype == object


def test_old_manifest_without_content_hash_is_refused(smoke_cfg, tmp_path):
    df = layout.load_manifest(smoke_cfg, "syn")
    other = _with(smoke_cfg, paths={"manifests": str(tmp_path)})
    df.drop(columns=["content_sha256"]).to_csv(layout.manifest_path(other, "syn"), index=False)
    with pytest.raises(ValueError, match="esquema antigo"):
        layout.load_manifest(other, "syn")


# ----------------------------------------------------------------------------
# Hashes de conteúdo
# ----------------------------------------------------------------------------

def test_rows_content_sha256(smoke_cfg):
    import hashlib

    df = layout.load_manifest(smoke_cfg, "lamp")
    reference = hashlib.sha256("".join(
        f"{r.image_id},{r.class_id},{r.subject_id},{r.content_sha256}\n" for r in df.sort_values("image_id").itertuples()
    ).encode("utf-8")).hexdigest()
    assert layout.rows_content_sha256(df) == reference
    assert layout.rows_content_sha256(df.iloc[::-1]) == reference                       # ordem de entrada irrelevante
    assert layout.rows_content_sha256(df.drop(columns=["rel_path", "width"])) == reference  # outras colunas não entram
    changed = df.copy()
    changed.loc[changed.index[3], "content_sha256"] = "0" * 64
    assert layout.rows_content_sha256(changed) != reference
    relabelled = df.copy()
    relabelled.loc[relabelled.index[3], "class_id"] = "lamp:999:L"
    assert layout.rows_content_sha256(relabelled) != reference
    assert layout.rows_content_sha256(df.iloc[1:]) != reference
    # duas tabelas (treino seguido de validação): a fronteira entre os blocos entra no hash
    a, b = df.iloc[:10], df.iloc[10:]
    both = layout.rows_content_sha256(a, b)
    assert both != reference and both != layout.rows_content_sha256(b, a)
    assert both != layout.rows_content_sha256(df.iloc[:11], df.iloc[11:])
    assert both == layout.rows_content_sha256(a.iloc[::-1], b.sample(frac=1.0, random_state=0))
    with pytest.raises(ValueError, match="colunas ausentes"):
        layout.rows_content_sha256(df[["image_id", "class_id"]])
    with pytest.raises(ValueError, match="repetido"):
        layout.rows_content_sha256(pd.concat([df, df.iloc[:1]]))


def test_pairset_content_sha256(smoke_cfg, tmp_path):
    ps = layout.load_pairs(smoke_cfg, "interval_all")
    reference = layout.pairset_content_sha256(ps)
    arrays = {key: getattr(ps, key) for key in layout.PAIRSET_ARRAYS}
    assert layout.pairset_content_sha256(arrays) == reference                            # PairSet ou dicionário
    # regravado com outros metadados e outros dtypes: o conteúdo é o mesmo, os bytes do arquivo não
    copy = tmp_path / "copia.npz"
    layout.save_pairset(copy, {**arrays, "idx_a": arrays["idx_a"].astype(np.int64)}, {**ps.meta, "nota": "regravado"})
    assert layout.file_sha256(copy) != layout.file_sha256(layout.pairs_path(smoke_cfg, "interval_all"))
    with np.load(copy) as data:
        assert layout.pairset_content_sha256({k: data[k] for k in data.files if k != "meta"}) == reference
    flipped = dict(arrays, label=arrays["label"].copy())
    flipped["label"][0] ^= 1
    assert layout.pairset_content_sha256(flipped) != reference
    swapped = dict(arrays, idx_b=arrays["idx_b"].copy())
    swapped["idx_b"][[0, 1]] = swapped["idx_b"][[1, 0]]
    if swapped["idx_b"][0] != arrays["idx_b"][0]:
        assert layout.pairset_content_sha256(swapped) != reference
    renamed = dict(arrays, image_ids=np.array(["x" + str(i) for i in arrays["image_ids"]]))
    assert layout.pairset_content_sha256(renamed) != reference
    assert layout.pairset_content_sha256(dict(arrays, idx_a=arrays["idx_a"][:-1], idx_b=arrays["idx_b"][:-1], label=arrays["label"][:-1])) != reference


# ----------------------------------------------------------------------------
# Recusa de artefatos do esquema antigo
# ----------------------------------------------------------------------------

def test_old_scheme_files_are_detected_and_refused(smoke_cfg, tmp_path):
    other = _with(smoke_cfg, paths={"splits": str(tmp_path / "splits"), "pairs": str(tmp_path / "pairs")})
    (tmp_path / "splits").mkdir()
    (tmp_path / "pairs").mkdir()
    assert layout.old_scheme_files(tmp_path / "splits") == [] and layout.old_scheme_files(tmp_path / "ausente") == []
    old_split = tmp_path / "splits" / "thousand_seed11.json"
    old_split.write_text(json.dumps({"seed": 11, "train_subjects": [], "val_subjects": [], "test_subjects": []}))
    (tmp_path / "pairs" / "thousand_val_seed11.npz").write_bytes(b"x")
    (tmp_path / "pairs" / "thousand_test_seed23.npz").write_bytes(b"x")
    (tmp_path / "pairs" / "interval_all.npz").write_bytes(b"x")          # nome que não muda: não é "antigo" pelo nome
    assert [p.name for p in layout.old_scheme_files(tmp_path / "splits")] == ["thousand_seed11.json"]
    assert [p.name for p in layout.old_scheme_files(tmp_path / "pairs")] == ["thousand_test_seed23.npz", "thousand_val_seed11.npz"]
    with pytest.raises(RuntimeError, match="esquema antigo"):
        layout.refuse_old_scheme(tmp_path / "splits")
    # o fold pedido não existe e há arquivo antigo na pasta: a mensagem aponta o esquema antigo
    with pytest.raises(RuntimeError, match="thousand_seed11.json"):
        layout.load_split(other, 0)
    with pytest.raises(RuntimeError, match="esquema antigo"):
        layout.load_pairs(other, "thousand_val_fold0")
    # um arquivo com o conteúdo antigo sob o nome novo também é recusado
    layout.split_path(other, 0).write_text(old_split.read_text())
    with pytest.raises(ValueError, match="esquema antigo"):
        layout.load_split(other, 0)


def test_pair_file_without_identical_rule_is_refused_at_load(smoke_cfg, tmp_path):
    ps = layout.load_pairs(smoke_cfg, "lamp_all")
    assert ps.meta["identical_rule"] == layout.IDENTICAL_RULE == "exclude_same_content_hash"
    other = _with(smoke_cfg, paths={"pairs": str(tmp_path)})
    arrays = {key: getattr(ps, key) for key in layout.PAIRSET_ARRAYS}
    old_meta = {k: v for k, v in ps.meta.items() if k not in ("identical_rule", "n_genuine_identical_excluded", "n_impostor_identical_excluded")}
    layout.save_pairset(layout.pairs_path(other, "lamp_all"), arrays, old_meta)
    with pytest.raises(RuntimeError, match="identical_rule"):
        layout.load_pairs(other, "lamp_all")
    layout.save_pairset(layout.pairs_path(other, "lamp_all"), arrays, ps.meta)
    assert layout.load_pairs(other, "lamp_all").n_pairs == ps.n_pairs
    with pytest.raises(FileNotFoundError):
        layout.load_pairs(other, "interval_all")
