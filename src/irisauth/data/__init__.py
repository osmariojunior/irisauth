"""Dados: índice, partições (folds), pares, pré-processamento e gerador sintético de fumaça.

API de leitura usada pelos demais módulos (importe daqui ou de ``irisauth.data.layout``):

    from irisauth.data import load_manifest, load_split, split_images, load_pairs
    from irisauth.data import load_cache, preprocess_image, to_model_input

A repetição do experimento é o FOLD: nomes e caminhos derivados dela saem só dos ajudantes de
``irisauth.data.layout`` (``rep_tag``, ``fold_seed``, ``thousand_pairset_name``, ``split_path``,
``e1_dir``, ``scores_path`` ...).
"""
from irisauth.data.layout import (
    CROSS_SENSOR_PAIRSETS,
    DATASETS,
    IDENTICAL_RULE,
    MANIFEST_COLUMNS,
    PairSet,
    cache_dir,
    check_fold,
    codes_path,
    e1_dir,
    e1_primary_dir,
    e1_results_dir,
    embeddings_path,
    fold_seed,
    folds,
    folds_map_path,
    image_path,
    load_manifest,
    load_pairs,
    load_split,
    manifest_path,
    n_folds,
    pairs_path,
    pairset_content_sha256,
    pairset_dataset,
    pairset_names,
    parse_thousand_pairset_name,
    rep_tag,
    rows_content_sha256,
    scores_path,
    split_content_sha256,
    split_images,
    split_path,
    summary_path,
    system_a_name,
    thousand_pairset_name,
    validate_split,
    variant,
)
_PREPROCESS_NAMES = (
    "build_cache", "load_cache", "preprocess_from_config", "preprocess_image",
    "preprocess_uint8", "read_cache_meta", "read_gray", "resize_keep_aspect", "to_model_input",
)


def __getattr__(name: str):
    """Importa irisauth.data.preprocess sob demanda (evita importá-lo ao rodar o próprio CLI)."""
    if name in _PREPROCESS_NAMES:
        from irisauth.data import preprocess

        return getattr(preprocess, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CROSS_SENSOR_PAIRSETS", "DATASETS", "IDENTICAL_RULE", "MANIFEST_COLUMNS", "PairSet",
    "cache_dir", "check_fold", "codes_path", "e1_dir", "e1_primary_dir", "e1_results_dir", "embeddings_path",
    "fold_seed", "folds", "folds_map_path", "image_path",
    "load_manifest", "load_pairs", "load_split", "manifest_path", "n_folds", "pairs_path",
    "pairset_content_sha256", "pairset_dataset", "pairset_names", "parse_thousand_pairset_name", "rep_tag",
    "rows_content_sha256", "scores_path", "split_content_sha256", "split_images", "split_path",
    "summary_path", "system_a_name", "thousand_pairset_name", "validate_split", "variant",
    "build_cache", "load_cache", "preprocess_from_config", "preprocess_image",
    "preprocess_uint8", "read_cache_meta", "read_gray", "resize_keep_aspect", "to_model_input",
]
