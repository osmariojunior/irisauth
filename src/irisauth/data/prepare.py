"""Preparação dos dados de um perfil: índice -> partições (folds) -> pares -> conferência -> cache.

No perfil de fumaça (que tem a seção ``synthetic``), se os dados brutos ainda não
existem, eles são gerados antes (imagens SINTÉTICAS, ver irisauth.data.synthetic).
No perfil completo, os dados reais precisam estar em ``data/raw`` (ver data/README.md).

Ordem (é também a ordem de dependência: cada etapa amarra a seguinte por hash):
    1. manifestos, com ``content_sha256`` de cada imagem;
    2. partições de TODOS os folds (``thousand_fold<K>.json``) e ``thousand_folds.json``;
    3. conjuntos de pares, já sem os pares de arquivos idênticos;
    4. conferência: cada arquivo de pares é REABERTO e conferido contra o manifesto e a partição,
       e as contagens são impressas;
    5. com ``--cache``: cache de imagens pré-processadas, com o SHA-256 conferido.

No perfil completo, ``--force`` roda UMA vez, antes do primeiro treino (ele muda manifestos, pares
e cache, que entram na impressão digital do treino). Depois disso, rode sem ``--force``: o que
existe é reconferido e qualquer divergência é recusada.

Uso:
    python -m irisauth.data.prepare --config configs/smoke.yaml
    python -m irisauth.data.prepare --config configs/full.yaml [--force] [--cache]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data import index, layout, pairs, splits

log = logging.getLogger(__name__)


def prepare(cfg, force: bool = False, cache: bool = False) -> dict:
    """Executa índice, partições, pares e conferência para o perfil; devolve um resumo serializável.

    Args:
        force: refaz manifestos, partições e pares mesmo que existam.
        cache: também gera o cache de imagens pré-processadas (irisauth.data.preprocess).

    Artefatos do esquema antigo (repetições por semente) em ``paths.splits`` ou ``paths.pairs``
    fazem a preparação falhar com mensagem clara, mesmo com ``force``: eles devem ser apagados.
    """
    raw = Path(cfg.paths.raw)
    layout.refuse_old_scheme(Path(cfg.paths.splits))
    layout.refuse_old_scheme(Path(cfg.paths.pairs))
    if "synthetic" in cfg:
        from irisauth.data import synthetic

        missing = [d for d in layout.DATASETS if d in cfg.synthetic and index.find_dataset_dir(raw, cfg.datasets[d]) is None]
        if missing:
            log.info("perfil %s: gerando dados SINTÉTICOS para %s", cfg.profile, missing)
            synthetic.generate_all(cfg, datasets=missing)

    summaries = index.build_all_manifests(cfg, force=force)
    if "thousand" not in summaries:
        raise FileNotFoundError(
            f"o subconjunto Thousand é obrigatório e não foi encontrado em {raw / cfg.datasets['thousand']} "
            "(ver data/README.md)."
        )
    split_files = splits.build_splits(cfg, force=force)
    folds = splits.load_partition(cfg)
    pair_metas = pairs.build_all_pairs(cfg, force=force)

    # Conferência pós-gravação: reabre cada arquivo de pares e rederiva classe, indivíduo e hash
    # de conteúdo do manifesto pelo image_id (falha se algo não conferir).
    manifests = {dataset: layout.load_manifest(cfg, dataset) for dataset in {layout.pairset_dataset(n) for n in pair_metas}}
    pair_checks = {
        name: pairs.verify_pairset_file(cfg, name, manifest=manifests[layout.pairset_dataset(name)])
        for name in pair_metas
    }

    caches: dict[str, dict] = {}
    if cache:
        from irisauth.data import preprocess

        for dataset in summaries:
            npy = preprocess.build_cache(cfg, dataset, force=force)
            images, _ = preprocess.load_cache(cfg, dataset, build=False)
            meta = preprocess.read_cache_meta(cfg, dataset)
            preprocess.check_cache(cfg, dataset, images, meta, full=True)
            caches[dataset] = {
                "file": str(npy),
                "shape": [int(v) for v in images.shape],
                "npy_sha256": meta["npy_sha256"],
                "opencv_version": meta["opencv_version"],
                "manifest_sha256": meta["manifest_sha256"],
            }
            del images

    cv = cfg.protocol.cv
    result = {
        "profile": cfg.profile,
        "synthetic": any(s.get("synthetic") for s in summaries.values()),
        "datasets": summaries,
        "cv": {
            "dataset": str(cv.dataset),
            "n_folds": layout.n_folds(cfg),
            "partition_seed": int(cv.partition_seed),
            "n_val_subjects": int(cv.val_subjects),
            "folds_to_run": layout.folds(cfg),
            "fold_seeds": [int(s) for s in cfg.protocol.fold_seeds],
        },
        "splits": [str(p) for p in split_files],
        "folds_map": str(layout.folds_map_path(cfg)),
        "folds": [
            {
                "fold": int(split["fold"]),
                "file": str(layout.split_path(cfg, split["fold"])),
                "file_sha256": layout.file_sha256(layout.split_path(cfg, split["fold"])),
                "split_content_sha256": layout.split_content_sha256(split),
                "n_train_subjects": len(split["train_subjects"]),
                "n_val_subjects": len(split["val_subjects"]),
                "n_test_subjects": len(split["test_subjects"]),
            }
            for split in folds
        ],
        "val_by_test_block": splits.val_by_test_block(folds),
        "fold_overlaps": splits.pairwise_overlaps(folds),
        "pairs": pair_metas,
        "pair_checks": pair_checks,
        "caches": caches,
    }
    out = Path(cfg.paths.manifests) / "prepare_summary.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    return result


def format_report(cfg, result: dict) -> str:
    """Resumo legível da preparação (para o console)."""
    lines = [f"=== Preparação dos dados: perfil {result['profile']} ==="]
    if result["synthetic"]:
        lines.append("*** DADOS SINTÉTICOS: verificação de encanamento, NÃO são resultados experimentais ***")
    lines.append(f"dados brutos: {cfg.paths.raw}")
    lines.append("")
    lines.append("-- Subconjuntos --")
    for summary in result["datasets"].values():
        lines.append(index.format_summary(summary))
    absent = [d for d in layout.DATASETS if d not in result["datasets"]]
    if absent:
        lines.append(f"AVISO: subconjuntos ausentes: {absent}")
    lines.append("")
    lines.append("-- Partições do Thousand (validação cruzada disjunta por indivíduo) --")
    lines.extend(splits.format_partition(splits.load_partition(cfg)))
    lines.append(f"folds a executar (protocol.folds): {result['cv']['folds_to_run']}")
    lines.append("")
    lines.append("-- Conjuntos de pares (arquivos reabertos e conferidos contra manifesto e partição) --")
    for name in result["pairs"]:
        lines.append(pairs.format_pairset_line(result["pair_checks"][name]))
    checks = result["pair_checks"]
    for part, label in (("test", "teste"), ("val", "validação")):
        chosen = [c for name, c in checks.items() if name.startswith(f"thousand_{part}_")]
        if chosen:
            lines.append(
                f"soma nos {len(chosen)} conjuntos de {label} do Thousand: "
                f"genuínos={sum(c['n_genuine'] for c in chosen)} "
                f"genuínos idênticos excluídos={sum(c['n_genuine_identical_excluded'] for c in chosen)} "
                f"impostores={sum(c['n_impostor'] for c in chosen)} "
                f"impostores idênticos excluídos={sum(c['n_impostor_identical_excluded'] for c in chosen)}"
            )
    if result["caches"]:
        lines.append("")
        lines.append("-- Caches de pré-processamento (SHA-256 conferido) --")
        for dataset, info in result["caches"].items():
            lines.append(
                f"{dataset}: {tuple(info['shape'])} sha256={info['npy_sha256']} OpenCV {info['opencv_version']}"
                f"  {info['file']}"
            )
    lines.append("")
    lines.append(f"manifestos: {cfg.paths.manifests}")
    lines.append(f"partições:  {cfg.paths.splits}")
    lines.append(f"pares:      {cfg.paths.pairs}")
    return "\n".join(lines)


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepara os dados de um perfil: índice, partições (folds), pares e conferência."
    )
    add_config_argument(parser)
    parser.add_argument("--force", action="store_true", help="refaz manifestos, partições e pares existentes")
    parser.add_argument("--cache", action="store_true", help="gera também o cache de imagens pré-processadas")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    result = prepare(cfg, force=args.force, cache=args.cache)
    print(format_report(cfg, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
