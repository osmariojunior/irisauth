"""Partições do CASIA-Iris-Thousand por validação cruzada k-fold disjunta por INDIVÍDUO.

Construção exata (congelada no protocolo; é a mesma escrita em ``configs/base.yaml`` e em
``docs/protocolo.md``; mudar qualquer linha regenera partições e pares e obriga a retreinar
todos os folds):

    ordered = sorted(subjects)                                   # ids como texto, ordem lexicográfica
    perm    = np.random.default_rng(partition_seed).permutation(len(ordered))
    blocks  = np.array_split(perm, n_folds)
    test_k  = sorted(ordered[i] for i in blocks[k])
    dev_k   = sorted(ordered[i] for j in range(n_folds) if j != k for i in blocks[j])
    pick    = np.random.default_rng([partition_seed, 1, k]).permutation(len(dev_k))[:n_val]
    val_k   = sorted(dev_k[i] for i in pick)
    train_k = sorted(set(dev_k) - set(val_k))

O rótulo ``1`` em ``[partition_seed, 1, k]`` separa os fluxos da validação do fluxo do
embaralhamento (``default_rng(S)`` e ``default_rng([S, 0])`` são o MESMO fluxo no numpy). Cada
indivíduo é teste em exatamente um fold; os dois olhos de um indivíduo ficam sempre na mesma lista.
A partição deve ser gerada só com o ambiente principal (numpy 2.1.3): não foi conferido se outra
versão do numpy produz a mesma permutação.

Arquivos (``paths.splits``):
    thousand_fold<K>.json  um por fold, SEMPRE para todos os ``n_folds`` (qualquer que seja
                           ``protocol.folds``), todos calculados de uma única partição em memória:
                           {dataset, fold, n_folds, partition_seed, n_val_subjects, subjects_sha256,
                            train_subjects, val_subjects, test_subjects}
    thousand_folds.json    mapa indivíduo -> fold de teste. DERIVADO e não autoritativo: a fonte de
                           verdade são os arquivos por fold.

Uso:
    python -m irisauth.data.splits --config configs/full.yaml [--force]
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data import layout

log = logging.getLogger(__name__)
PARTS = layout.SPLIT_PARTS
FOLDS_MAP_KEYS: tuple[str, ...] = (
    "dataset", "n_folds", "partition_seed", "n_val_subjects", "subjects_sha256", "test_fold",
)
FOLDS_MAP_NOTE = (
    "Arquivo DERIVADO dos thousand_fold<K>.json (mapa indivíduo -> fold de teste); não é fonte de verdade."
)


def make_folds(
    subjects: Iterable[str], n_folds: int, partition_seed: int, n_val: int, dataset: str = "thousand"
) -> list[dict]:
    """Calcula a partição de TODOS os folds de uma vez (ver a construção exata no topo do módulo).

    Args:
        subjects: ids dos indivíduos (duplicatas e ordem de entrada são irrelevantes).
        n_folds: número de blocos; o bloco ``k`` é o teste do fold ``k``.
        partition_seed: semente da partição (``protocol.cv.partition_seed``).
        n_val: indivíduos de validação retirados do desenvolvimento de cada fold
            (``protocol.cv.val_subjects``); deve ser menor que o menor desenvolvimento.
        dataset: subconjunto particionado (gravado no arquivo).

    Returns:
        lista com ``n_folds`` dicionários no esquema do arquivo de partição, todas as listas em
        ordem crescente. Blocos de tamanhos desiguais (``np.array_split``) são permitidos.
    """
    ordered = sorted({str(s) for s in subjects})
    n = len(ordered)
    n_folds, partition_seed, n_val = int(n_folds), int(partition_seed), int(n_val)
    if n_folds < 2:
        raise ValueError(f"n_folds deve ser >= 2 (recebido {n_folds})")
    if n < n_folds:
        raise ValueError(f"há {n} indivíduos para {n_folds} folds: cada bloco de teste precisa de pelo menos um")
    if n_val < 1:
        raise ValueError(f"val_subjects deve ser positivo (recebido {n_val})")

    perm = np.random.default_rng(partition_seed).permutation(n)
    blocks = np.array_split(perm, n_folds)
    smallest_dev = n - max(len(block) for block in blocks)
    if n_val >= smallest_dev:
        raise ValueError(
            f"protocol.cv.val_subjects = {n_val} não é menor que o desenvolvimento de um fold "
            f"({smallest_dev} indivíduos com {n} indivíduos em {n_folds} folds): não sobraria treino. "
            "Ajuste protocol.cv conscientemente (isso muda o protocolo) ou verifique os dados."
        )
    subjects_hash = layout.ids_sha256(ordered)
    folds: list[dict] = []
    for k in range(n_folds):
        test_k = sorted(ordered[i] for i in blocks[k])
        dev_k = sorted(ordered[i] for j in range(n_folds) if j != k for i in blocks[j])
        pick = np.random.default_rng([partition_seed, 1, k]).permutation(len(dev_k))[:n_val]
        val_k = sorted(dev_k[i] for i in pick)
        train_k = sorted(set(dev_k) - set(val_k))
        folds.append({
            "dataset": str(dataset),
            "fold": k,
            "n_folds": n_folds,
            "partition_seed": partition_seed,
            "n_val_subjects": n_val,
            "subjects_sha256": subjects_hash,
            "train_subjects": train_k,
            "val_subjects": val_k,
            "test_subjects": test_k,
        })
    check_partition(folds, expected=ordered)
    return folds


def check_partition(folds: Sequence[dict], expected: Iterable[str] | None = None) -> None:
    """Confere a partição inteira (``ValueError`` se algo falhar; nunca ``assert``).

    Em cada fold: listas sem repetição e disjuntas duas a duas. Entre folds: os conjuntos de teste
    são disjuntos, a união dos testes é o conjunto completo e todo fold cobre os mesmos indivíduos.
    Com ``expected``, o conjunto completo tem de ser exatamente esse.
    """
    if not folds:
        raise ValueError("partição vazia")
    n_folds = len(folds)
    universe: set[str] | None = None
    seen_test: dict[str, int] = {}
    for position, split in enumerate(folds):
        layout.check_split(split, source=f"fold {position}")
        if int(split["fold"]) != position or int(split["n_folds"]) != n_folds:
            raise ValueError(f"fold {position}: campos fold/n_folds incoerentes com a posição na partição")
        members = set(split["train_subjects"]) | set(split["val_subjects"]) | set(split["test_subjects"])
        if universe is None:
            universe = members
        elif members != universe:
            raise ValueError(f"fold {position}: a união treino + validação + teste difere da do fold 0")
        for subject in split["test_subjects"]:
            if subject in seen_test:
                raise ValueError(
                    f"o indivíduo {subject} é teste nos folds {seen_test[subject]} e {position}: "
                    "os blocos de teste devem ser disjuntos"
                )
            seen_test[subject] = position
    if set(seen_test) != universe:
        raise ValueError("a união dos conjuntos de teste dos folds difere do conjunto de indivíduos")
    if expected is not None and universe != {str(s) for s in expected}:
        raise ValueError("a união das partições difere do conjunto de indivíduos esperado")


def subject_fold_map(folds: Sequence[dict]) -> dict[str, int]:
    """Mapa ``indivíduo -> fold em que ele é teste``, em ordem crescente de indivíduo."""
    fold_of = {subject: int(split["fold"]) for split in folds for subject in split["test_subjects"]}
    return {subject: fold_of[subject] for subject in sorted(fold_of)}


def folds_map_payload(folds: Sequence[dict]) -> dict:
    """Conteúdo de ``thousand_folds.json`` (derivado dos arquivos por fold)."""
    first = folds[0]
    return {
        "dataset": first["dataset"],
        "derived": True,
        "note": FOLDS_MAP_NOTE,
        "n_folds": first["n_folds"],
        "partition_seed": first["partition_seed"],
        "n_val_subjects": first["n_val_subjects"],
        "subjects_sha256": first["subjects_sha256"],
        "test_fold": subject_fold_map(folds),
    }


def pairwise_overlaps(folds: Sequence[dict]) -> list[dict]:
    """Indivíduos compartilhados entre cada par de folds (os folds não são réplicas independentes).

    Para cada par ``(a, b)``: ``dev`` (desenvolvimento = treino + validação em comum), ``train``
    (treino em comum) e ``val`` (validação em comum).
    """
    rows: list[dict] = []
    for a in range(len(folds)):
        for b in range(a + 1, len(folds)):
            train_a, train_b = set(folds[a]["train_subjects"]), set(folds[b]["train_subjects"])
            val_a, val_b = set(folds[a]["val_subjects"]), set(folds[b]["val_subjects"])
            rows.append({
                "folds": [a, b],
                "dev": len((train_a | val_a) & (train_b | val_b)),
                "train": len(train_a & train_b),
                "val": len(val_a & val_b),
            })
    return rows


def val_by_test_block(folds: Sequence[dict]) -> list[list[int]]:
    """Para cada fold, quantos dos seus indivíduos de validação pertencem ao bloco de teste de cada fold."""
    fold_of = subject_fold_map(folds)
    return [[sum(1 for s in split["val_subjects"] if fold_of[s] == j) for j in range(len(folds))] for split in folds]


def load_partition(cfg) -> list[dict]:
    """Lê os arquivos de TODOS os folds (com as conferências de ``layout.load_split``) e confere o conjunto."""
    folds = [layout.load_split(cfg, k) for k in range(layout.n_folds(cfg))]
    check_partition(folds)
    return folds


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")
    tmp.replace(path)


def build_splits(cfg, force: bool = False) -> list[Path]:
    """Gera ``splits/thousand_fold<K>.json`` para TODOS os folds e ``splits/thousand_folds.json``.

    Os ``n_folds`` arquivos saem de uma única partição calculada em memória, qualquer que seja
    ``protocol.folds``. Um arquivo existente é mantido se TODOS os campos do esquema forem iguais
    aos recalculados; se algum divergir (dados ou protocolo mudaram), a função falha antes de
    gravar qualquer coisa, a menos que ``force=True``: o protocolo congelado não muda em silêncio.

    Returns:
        caminhos dos arquivos por fold, em ordem de fold.
    """
    cv = cfg.protocol.cv
    manifest = layout.load_manifest(cfg, str(cv.dataset))
    layout.refuse_old_scheme(Path(cfg.paths.splits))
    folds = make_folds(
        manifest["subject_id"].unique(), layout.n_folds(cfg), int(cv.partition_seed), int(cv.val_subjects),
        dataset=str(cv.dataset),
    )
    for split in folds:
        layout.validate_split(split, manifest)
    targets: list[tuple[Path, dict, tuple[str, ...], str]] = [
        (layout.split_path(cfg, split["fold"]), split, layout.SPLIT_KEYS, f"fold {split['fold']}") for split in folds
    ]
    targets.append((layout.folds_map_path(cfg), folds_map_payload(folds), FOLDS_MAP_KEYS, "mapa de folds"))

    # 1) Conferência de tudo o que já existe, antes de gravar qualquer arquivo.
    to_write: list[tuple[Path, dict, str]] = []
    problems: list[str] = []
    for path, payload, keys, label in targets:
        if not path.is_file() or force:
            to_write.append((path, payload, label))
            continue
        try:
            existing = layout.read_split_file(path)
        except (OSError, ValueError) as exc:
            problems.append(f"{path.name}: ilegível ({exc})")
            continue
        differing = [key for key in keys if key not in existing or existing[key] != payload[key]]
        if differing:
            problems.append(f"{path.name}: campos diferentes: {', '.join(differing)}")
        else:
            log.info("partição (%s) já existe e confere (%s)", label, path)
    if problems:
        raise RuntimeError(
            f"partições em {cfg.paths.splits} já existem e diferem das recalculadas (manifesto ou protocolo "
            f"mudou): {'; '.join(problems)}. Use --force para sobrescrever (isso muda os dados de todos os folds)."
        )

    # 2) Gravação (atômica por arquivo).
    for path, payload, label in to_write:
        _write_json(path, payload)
        if "fold" in payload:
            log.info(
                "partição fold %d: %d treino / %d validação / %d teste -> %s",
                payload["fold"], len(payload["train_subjects"]), len(payload["val_subjects"]),
                len(payload["test_subjects"]), path,
            )
        else:
            log.info("mapa indivíduo -> fold de teste (%d indivíduos) -> %s", len(payload["test_fold"]), path)
    return [path for path, payload, _, _ in targets if "fold" in payload]


def format_partition(folds: Sequence[dict]) -> list[str]:
    """Linhas de resumo da partição: tamanhos por fold e sobreposições entre folds."""
    first = folds[0]
    lines = [
        f"{first['n_folds']} folds, partition_seed={first['partition_seed']}, "
        f"validação={first['n_val_subjects']} indivíduos por fold"
    ]
    spread = val_by_test_block(folds)
    for split in folds:
        k = split["fold"]
        lines.append(
            f"fold {k}: treino={len(split['train_subjects'])} validação={len(split['val_subjects'])} "
            f"teste={len(split['test_subjects'])}  (thousand_{layout.rep_tag(k)}.json; "
            f"validação por bloco de teste: {spread[k]})"
        )
    overlaps = pairwise_overlaps(folds)
    if overlaps:
        lines.append("indivíduos em comum entre folds (os folds NÃO são réplicas independentes):")
        for row in overlaps:
            a, b = row["folds"]
            lines.append(
                f"  folds {a} e {b}: desenvolvimento={row['dev']} treino={row['train']} validação={row['val']}"
            )
    return lines


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera as partições do Thousand por validação cruzada k-fold disjunta por indivíduo."
    )
    add_config_argument(parser)
    parser.add_argument("--force", action="store_true", help="sobrescreve partições existentes")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    build_splits(cfg, force=args.force)
    for line in format_partition(load_partition(cfg)):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
