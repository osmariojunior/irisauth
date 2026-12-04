"""Extrai os embeddings do sistema A para todas as imagens de um subconjunto.

Uso:
    python -m irisauth.models.embed --config configs/full.yaml --fold 0 --dataset thousand [--force]

Lê o modelo treinado do fold (``<artifacts>/e1/fold<K>/model.keras``; com variante,
``<artifacts>/e1_variantes/<variante>/fold<K>/``) e o cache pré-processado do subconjunto (mesmo
pré-processamento do treino) e grava ``embeddings_<dataset>.npz`` na mesma pasta, com:

    image_ids   (N,)   str, na ordem do manifesto (ordenado por image_id)
    embeddings  (N, D) float32, norma L2 unitária  (escore do sistema A = cosseno)
    meta        str    JSON com a proveniência (fold, modelo, manifesto, dispositivo, tempo)

O arquivo carrega com ``numpy.load(..., allow_pickle=False)``. Se já existir e
corresponder ao modelo e ao manifesto atuais, nada é refeito (use ``--force``).

Antes de extrair, o modelo é conferido contra a configuração, a partição e os pares atuais
(``irisauth.models.train.assert_model_matches_partition``): um modelo treinado com outra
configuração ou outra partição é recusado, nunca usado em silêncio.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from irisauth.config import add_config_argument, cli_errors, configure_tensorflow, load_config, setup_logging
from irisauth.data import layout
from irisauth.data import segcache
from irisauth.data.preprocess import load_cache
from irisauth.models.embedder import META_FILENAME, MODEL_FILENAME, load_embedder

log = logging.getLogger(__name__)

EMBED_DATASETS = ("thousand", "interval", "lamp", "syn")

__all__ = ["embed_dataset", "load_embeddings", "EMBED_DATASETS"]


def load_embeddings(cfg, fold: int, dataset: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Lê ``embeddings_<dataset>.npz`` do fold: devolve ``(image_ids, embeddings, meta)``.

    Um arquivo cujos metadados não são deste fold (ou não têm ``fold``: esquema antigo, por
    semente) é recusado com ``RuntimeError``.
    """
    fold = layout.check_fold(cfg, fold)
    path = layout.embeddings_path(cfg, fold, dataset)
    if not path.is_file():
        raise FileNotFoundError(
            f"embeddings não encontrados: {path}. Execute: python -m irisauth.models.embed "
            f"--config <yaml> --fold {fold} --dataset {dataset}"
        )
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        if meta.get("fold") != fold:
            raise RuntimeError(
                f"{path}: os metadados dizem fold {meta.get('fold')!r} (esperado {fold}); arquivo do esquema antigo "
                "(repetições por semente) ou copiado de outro fold. Refaça com python -m irisauth.models.embed "
                f"--config <yaml> --fold {fold} --dataset {dataset} --force"
            )
        return data["image_ids"], data["embeddings"], meta


def _is_current(path: Path, fold: int, model_sha: str, manifest_sha: str, n_images: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
            n_saved = int(data["embeddings"].shape[0])
    except (OSError, ValueError, KeyError):
        return False
    return (
        meta.get("fold") == fold
        and meta.get("model_sha256") == model_sha
        and meta.get("manifest_sha256") == manifest_sha
        and n_saved == n_images
    )


def embed_dataset(cfg, fold: int, dataset: str, force: bool = False, device: str | None = None) -> Path:
    """Gera (ou reaproveita) o NPZ de embeddings de ``dataset`` com o modelo do fold ``fold``."""
    fold = layout.check_fold(cfg, fold)
    if dataset not in EMBED_DATASETS:
        raise ValueError(f"subconjunto inválido: {dataset!r} (use um de {EMBED_DATASETS})")
    model_dir = layout.e1_dir(cfg, fold)
    model_path = model_dir / MODEL_FILENAME
    if not model_path.is_file() or not (model_dir / META_FILENAME).is_file():
        raise FileNotFoundError(
            f"modelo do fold {fold} não encontrado em {model_dir}. Execute: "
            f"python -m irisauth.models.train --config <yaml> --fold {fold}"
        )
    # Modelo de outra configuração/partição: erro (import tardio: train.py não importa o TensorFlow).
    from irisauth.models.train import assert_model_matches_partition

    model_meta = assert_model_matches_partition(cfg, fold)
    if segcache.is_segmented_input(cfg):
        # Bloco X03 da extensão de 20/11/2026: entrada segmentada, só as imagens com geometria têm embedding.
        return _embed_segmented(cfg, fold, dataset, force, device, model_dir, model_path, model_meta)

    out_path = layout.embeddings_path(cfg, fold, dataset)
    manifest = layout.load_manifest(cfg, dataset)
    manifest_sha = layout.file_sha256(layout.manifest_path(cfg, dataset))
    model_sha = layout.file_sha256(model_path)
    if not force and _is_current(out_path, fold, model_sha, manifest_sha, len(manifest)):
        log.info("embeddings de %s (fold %d) já existem e conferem: %s", dataset, fold, out_path)
        return out_path

    tf_info = configure_tensorflow(cfg, device=device)
    batch_size = int(cfg.train.get("eval_batch_size", 64))
    embedder = load_embedder(model_dir, batch_size=batch_size, warm_up=True)
    pre = cfg.preprocess
    if (embedder.height, embedder.width, embedder.pad_value) != (int(pre.height), int(pre.width), int(pre.pad_value)):
        raise ValueError(
            f"o modelo foi treinado com pré-processamento {embedder.height}x{embedder.width} "
            f"(pad {embedder.pad_value}), diferente de cfg.preprocess; use a mesma configuração do treino"
        )

    images, image_ids = load_cache(cfg, dataset)
    if list(image_ids) != manifest["image_id"].tolist():
        raise RuntimeError(f"cache de {dataset} fora de ordem em relação ao manifesto; refaça com irisauth.data.preprocess --force")

    log.info("extraindo embeddings de %d imagens de %s (fold %d, dispositivo %s) ...",
             len(image_ids), dataset, fold, tf_info["device"])
    last_log = [time.perf_counter()]

    def progress(done: int, total: int) -> None:
        now = time.perf_counter()
        if now - last_log[0] >= 10.0 and done < total:
            log.info("  %s: %d/%d", dataset, done, total)
            last_log[0] = now

    t0 = time.perf_counter()
    embeddings = embedder.embed_preprocessed(images, batch_size=batch_size, progress=progress)
    seconds = time.perf_counter() - t0
    if not np.all(np.isfinite(embeddings)):
        raise RuntimeError(f"embeddings de {dataset} com valores não finitos")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise RuntimeError(f"embeddings de {dataset} não estão normalizados (norma entre {norms.min():.4f} e {norms.max():.4f})")

    meta = {
        "system": "A",
        "system_name": layout.system_a_name(cfg),
        "dataset": dataset,
        "fold": fold,
        "fold_seed": layout.fold_seed(cfg, fold),
        "n_folds": layout.n_folds(cfg),
        "partition_seed": int(cfg.protocol.cv.partition_seed),
        "variant": layout.variant(cfg),
        "profile": cfg.profile,
        "n_images": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "normalized": "l2",
        "score": "cosine_similarity",
        "model_sha256": model_sha,
        "model_fingerprint": model_meta.get("fingerprint"),
        "manifest_sha256": manifest_sha,
        "image_ids_sha256": layout.ids_sha256(image_ids),
        "preprocess": {"height": embedder.height, "width": embedder.width, "pad_value": embedder.pad_value},
        "device": tf_info["device"],
        "batch_size": batch_size,
        "seconds": round(seconds, 3),
        "images_per_second": round(len(image_ids) / seconds, 2) if seconds > 0 else None,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        image_ids=np.asarray(image_ids, dtype=np.str_),
        embeddings=embeddings.astype(np.float32, copy=False),
        meta=np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
    )
    tmp.replace(out_path)
    log.info("embeddings de %s gravados em %s (%d x %d, %.1f s)", dataset, out_path, *embeddings.shape, seconds)
    return out_path


def _segmented_current(path: Path, geometry_sha256: str, kind: str) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
    except (OSError, ValueError, KeyError):
        return False
    return meta.get("geometry_sha256") == geometry_sha256 and meta.get("input") == kind


def _embed_segmented(cfg, fold: int, dataset: str, force: bool, device: str | None, model_dir: Path,
                     model_path: Path, model_meta: dict) -> Path:
    """Embeddings de um braço de entrada segmentada do bloco X03 (só com ``preprocess.input`` segmentado).

    Só as imagens com geometria (``tem_geometria`` do arquivo lateral do cache segmentado) recebem embedding; as
    demais ficam fora do arquivo, e ``irisauth.models.scoring.cosine_pair_scores`` dá ``NaN`` aos pares em que
    alguma imagem não tem embedding (convenção que já existe). O arquivo traz ``image_ids`` só dessas imagens, na
    ordem do manifesto, e o ``meta`` registra a entrada e o arquivo lateral.
    """
    kind = segcache.preprocess_input(cfg)
    out_path = layout.embeddings_path(cfg, fold, dataset)
    manifest = layout.load_manifest(cfg, dataset)
    manifest_sha = layout.file_sha256(layout.manifest_path(cfg, dataset))
    model_sha = layout.file_sha256(model_path)
    geometry = segcache.load_geometry(cfg, dataset)
    rows = geometry.rows_with_geometry
    if (not force and _is_current(out_path, fold, model_sha, manifest_sha, int(rows.size))
            and _segmented_current(out_path, geometry.sha256, kind)):
        log.info("embeddings de %s (fold %d) já existem e conferem: %s", dataset, fold, out_path)
        return out_path

    tf_info = configure_tensorflow(cfg, device=device)
    batch_size = int(cfg.train.get("eval_batch_size", 64))
    embedder = load_embedder(model_dir, batch_size=batch_size, warm_up=True)
    pre = cfg.preprocess
    if (embedder.height, embedder.width, embedder.pad_value) != (int(pre.height), int(pre.width), int(pre.pad_value)):
        raise ValueError(
            f"o modelo foi treinado com pré-processamento {embedder.height}x{embedder.width} "
            f"(pad {embedder.pad_value}), diferente de cfg.preprocess; use a mesma configuração do treino"
        )
    if ((embedder.meta.get("preprocess") or {}).get("input")) != kind:
        raise ValueError(f"o modelo não foi treinado com a entrada {kind!r} (model_meta.json: "
                         f"{(embedder.meta.get('preprocess') or {}).get('input')!r})")

    images, image_ids = segcache.load_input_cache(cfg, dataset)
    if list(image_ids) != manifest["image_id"].tolist():
        raise RuntimeError(f"cache segmentado de {dataset} fora de ordem em relação ao manifesto")
    ids = [str(image_ids[int(r)]) for r in rows]
    log.info("extraindo embeddings de %d de %d imagens de %s (com geometria; entrada %s; fold %d, dispositivo %s) ...",
             rows.size, len(image_ids), dataset, kind, fold, tf_info["device"])
    t0 = time.perf_counter()
    parts = []
    step = 4096
    for start in range(0, int(rows.size), step):
        chunk = np.asarray(images[rows[start:start + step]])
        parts.append(embedder.embed_preprocessed(chunk, batch_size=batch_size))
        log.info("  %s: %d/%d", dataset, min(start + step, int(rows.size)), int(rows.size))
    embeddings = np.concatenate(parts, axis=0) if parts else np.empty((0, embedder.embedding_dim), dtype=np.float32)
    seconds = time.perf_counter() - t0
    if not np.all(np.isfinite(embeddings)):
        raise RuntimeError(f"embeddings de {dataset} com valores não finitos")
    norms = np.linalg.norm(embeddings, axis=1)
    if norms.size and not np.allclose(norms, 1.0, atol=1e-3):
        raise RuntimeError(f"embeddings de {dataset} não estão normalizados (norma entre {norms.min():.4f} e {norms.max():.4f})")

    meta = {
        "system": "A",
        "system_name": layout.system_a_name(cfg),
        "dataset": dataset,
        "fold": fold,
        "fold_seed": layout.fold_seed(cfg, fold),
        "n_folds": layout.n_folds(cfg),
        "partition_seed": int(cfg.protocol.cv.partition_seed),
        "variant": layout.variant(cfg),
        "profile": cfg.profile,
        "n_images": int(embeddings.shape[0]),
        "embedding_dim": int(embedder.embedding_dim),
        "normalized": "l2",
        "score": "cosine_similarity",
        "model_sha256": model_sha,
        "model_fingerprint": model_meta.get("fingerprint"),
        "manifest_sha256": manifest_sha,
        "image_ids_sha256": layout.ids_sha256(ids),
        "preprocess": {"height": embedder.height, "width": embedder.width, "pad_value": embedder.pad_value,
                       "input": kind},
        "input": kind,
        "n_images_manifest": int(len(image_ids)),
        "n_images_without_geometry": int(len(image_ids) - rows.size),
        "geometry_file": str(geometry.path),
        "geometry_sha256": geometry.sha256,
        "device": tf_info["device"],
        "batch_size": batch_size,
        "seconds": round(seconds, 3),
        "images_per_second": round(rows.size / seconds, 2) if seconds > 0 else None,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        image_ids=np.asarray(ids, dtype=np.str_),
        embeddings=embeddings.astype(np.float32, copy=False),
        meta=np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
    )
    tmp.replace(out_path)
    log.info("embeddings de %s gravados em %s (%d x %d, %.1f s)", dataset, out_path, *embeddings.shape, seconds)
    return out_path


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extrai os embeddings (L2-normalizados) do sistema A para um subconjunto.",
    )
    add_config_argument(parser)
    parser.add_argument("--fold", required=True, type=int,
                        help="índice do fold do modelo treinado (0 a protocol.cv.n_folds - 1); NÃO é a semente")
    parser.add_argument("--dataset", required=True, choices=EMBED_DATASETS,
                        help="subconjunto (thousand, interval ou lamp; syn apenas para o E3 opcional)")
    parser.add_argument("--force", action="store_true", help="refaz mesmo que o arquivo exista e confira")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default=None,
                        help="dispositivo (padrão: IRISAUTH_DEVICE ou runtime.device)")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    path = embed_dataset(cfg, args.fold, args.dataset, force=args.force, device=args.device)
    with np.load(path, allow_pickle=False) as data:
        print(f"{args.dataset}: embeddings {data['embeddings'].shape} {data['embeddings'].dtype} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
