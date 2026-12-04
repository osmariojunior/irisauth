"""Escores do sistema B (open-iris) para um conjunto de pares do protocolo.

    python -m irisauth.baseline.score --config configs/full.yaml --pairset thousand_test_fold0
    python -m irisauth.baseline.score --config configs/full.yaml --pairset interval_all
    python -m irisauth.baseline.score --config configs/full.yaml --pairset all [--fold 0]

Lê ``<artifacts>/openiris/<dataset>/codes.npz`` e o conjunto de pares (o mesmo
usado pelo sistema A) e grava ``layout.scores_path(cfg, fold, "openiris", pairset)``
(``<artifacts>/e1/fold<K>/scores_openiris_<pairset>.npz``, sempre no diretório do tratamento
principal, mesmo com variante) com ``score`` (float32, alinhado ao conjunto de pares),
``system`` e ``pairset``.

Convenções:
* escore = SIMILARIDADE = 1 - distância de Hamming normalizada e mascarada do
  open-iris (maior = mais provável ser a mesma íris);
* NaN = a comparação não pôde ser feita porque o open-iris não produziu template
  para pelo menos uma das duas imagens (falha de segmentação/qualidade/codificação);
* no par ``(idx_a, idx_b)``, ``idx_a`` é a sonda (rotacionada) e ``idx_b`` a galeria.

A repetição é o FOLD. Os conjuntos entre sensores (``interval_all``, ``lamp_all``) não
dependem do fold; sem ``--fold`` o mesmo escore é gravado no diretório de cada fold a executar
(``protocol.folds``), para que a análise do E1 encontre os dois sistemas no mesmo lugar.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from irisauth.baseline import hamming
from irisauth.baseline.codes import SYSTEM, SYSTEMS, baseline_setting, codes_file, load_codes, matcher_settings
from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data.layout import (
    check_fold,
    file_sha256,
    folds,
    load_pairs,
    pairs_path,
    pairset_dataset,
    pairset_names,
    parse_thousand_pairset_name,
    scores_path,
)

LOG = logging.getLogger("irisauth.baseline.score")

__all__ = ["pairset_folds", "compute_scores", "score_pairset", "load_scores", "main"]


def pairset_folds(cfg, pairset: str, fold: int | None = None) -> list[int]:
    """Folds em cujo diretório o escore de ``pairset`` é gravado.

    ``thousand_<parte>_fold<K>``: só o fold ``K`` (``fold``, se informado, tem de ser ``K``). Conjuntos entre
    sensores: ``[fold]`` ou, sem ``fold``, todos os folds a executar (``protocol.folds``). Nomes do esquema
    antigo (``..._seed<SEED>``) e desconhecidos geram ``ValueError``.
    """
    parsed = parse_thousand_pairset_name(pairset)
    if parsed is not None:
        own = check_fold(cfg, parsed[1])
        if fold is not None and check_fold(cfg, fold) != own:
            raise ValueError(f"--fold {fold} não corresponde ao conjunto de pares {pairset!r}")
        return [own]
    return [check_fold(cfg, fold)] if fold is not None else folds(cfg)


def compute_scores(cfg, pairset_name: str, system: str = SYSTEM, allow_missing: bool = False,
                   progress: bool = True) -> tuple[np.ndarray, dict]:
    """Calcula o escore do sistema B para todos os pares de um conjunto.

    Returns:
        (score float32 alinhado ao conjunto de pares, metadados de proveniência).
    """
    pairs = load_pairs(cfg, pairset_name)
    dataset = pairset_dataset(pairset_name)
    codes = load_codes(codes_file(cfg, dataset, system))
    rows = pairs.align(codes.image_ids)
    n_missing = int(np.count_nonzero(rows < 0))
    if n_missing and not allow_missing:
        raise RuntimeError(
            f"{n_missing} de {len(rows)} imagens de {pairset_name!r} não estão em {codes.path} "
            "(extração parcial, feita com --limit?). Refaça a extração completa ou use --allow-missing "
            "apenas para verificar o encanamento: imagens ausentes viram NaN e NÃO são falhas do open-iris."
        )
    params = hamming.MatcherParams.from_mapping(matcher_settings(cfg))
    chunk = int(baseline_setting(cfg, "score_chunk"))
    block = int(baseline_setting(cfg, "score_block"))
    threads = baseline_setting(cfg, "score_threads")

    state = {"last": time.perf_counter()}

    def report(done: int, total: int) -> None:
        now = time.perf_counter()
        if now - state["last"] >= 15.0 or done == total:
            state["last"] = now
            LOG.info("%s: %d/%d pares comparados (%.1f%%)", pairset_name, done, total, 100 * done / total)

    start = time.perf_counter()
    score = hamming.score_pairs(
        codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape,
        rows[pairs.idx_a], rows[pairs.idx_b],
        params=params, chunk=chunk, threads=threads, progress=report if progress else None, block=block,
    )
    seconds = time.perf_counter() - start

    nan = np.isnan(score)
    genuine = pairs.label == 1
    present = rows >= 0
    image_ok = np.zeros(len(rows), dtype=bool)
    image_ok[present] = codes.ok[rows[present]]
    n_compared = int(np.count_nonzero(~nan))
    meta = {
        "system": system,
        "pairset": pairset_name,
        "dataset": dataset,
        "score_convention": "similaridade = 1 - distância de Hamming normalizada (open-iris); NaN = sem template",
        "probe": "idx_a",
        "gallery": "idx_b",
        "matcher": params.to_dict(),
        "n_pairs": int(score.shape[0]),
        "n_genuine": int(genuine.sum()),
        "n_impostor": int((~genuine).sum()),
        "n_nan": int(nan.sum()),
        "n_nan_genuine": int((nan & genuine).sum()),
        "n_nan_impostor": int((nan & ~genuine).sum()),
        "n_images": int(len(rows)),
        "n_images_without_template": int(np.count_nonzero(present & ~image_ok)),
        "n_images_missing_from_codes": n_missing,
        "codes_complete": n_missing == 0 and codes.meta.get("limit") is None,
        "codes_file": str(codes.path),
        "codes_sha256": file_sha256(codes.path),
        "codes_fingerprint": codes.meta.get("fingerprint"),
        "codes_versions": codes.meta.get("versions", {}),
        "quality_gates": codes.meta.get("quality_gates"),
        "pairs_sha256": file_sha256(pairs_path(cfg, pairset_name)),
        "seconds": seconds,
        "pairs_per_second": n_compared / seconds if seconds > 0 else None,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return score, meta


def _is_current(path: Path, cfg, pairset_name: str, system: str) -> bool:
    """True se ``path`` já foi calculado com os mesmos pares, códigos e parâmetros."""
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
    except Exception:
        return False
    dataset = pairset_dataset(pairset_name)
    codes_path = codes_file(cfg, dataset, system)
    if not codes_path.is_file():
        return False
    params = hamming.MatcherParams.from_mapping(matcher_settings(cfg)).to_dict()
    return (
        meta.get("pairs_sha256") == file_sha256(pairs_path(cfg, pairset_name))
        and meta.get("codes_sha256") == file_sha256(codes_path)
        and meta.get("matcher") == params
    )


def save_scores(path: Path, score: np.ndarray, meta: dict) -> None:
    """Grava o NPZ de escores (formato das convenções) de forma atômica."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        score=np.asarray(score, dtype=np.float32),
        system=np.asarray(meta["system"]),
        pairset=np.asarray(meta["pairset"]),
        meta=np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
    )
    tmp.replace(path)


def load_scores(cfg, fold: int, pairset_name: str, system: str = SYSTEM) -> tuple[np.ndarray, dict]:
    """Lê os escores gravados no diretório do fold: (score float32, metadados)."""
    path = scores_path(cfg, fold, system, pairset_name)
    if not path.is_file():
        raise FileNotFoundError(
            f"escores não encontrados: {path}. Execute: python -m irisauth.baseline.score --config <yaml> "
            f"--pairset {pairset_name}"
        )
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        return data["score"], meta


def score_pairset(cfg, pairset_name: str, fold: int | None = None, system: str = SYSTEM, force: bool = False,
                  allow_missing: bool = False) -> list[Path]:
    """Calcula (se necessário) e grava os escores de um conjunto de pares; devolve os arquivos (um por fold)."""
    chosen = pairset_folds(cfg, pairset_name, fold)
    targets = [scores_path(cfg, k, system, pairset_name) for k in chosen]
    if not force and all(_is_current(t, cfg, pairset_name, system) for t in targets):
        LOG.info("%s: escores já calculados com os mesmos pares, códigos e parâmetros (use --force para refazer)",
                 pairset_name)
        return targets
    score, meta = compute_scores(cfg, pairset_name, system=system, allow_missing=allow_missing)
    for k, target in zip(chosen, targets):
        save_scores(target, score, {**meta, "fold": int(k)})
    rate = meta["pairs_per_second"]
    LOG.info(
        "%s: %d pares (%d genuínos, %d impostores) | sem escore (NaN): %d genuínos, %d impostores | "
        "%d de %d imagens sem template | %.1f s (%s pares/s) -> %s",
        pairset_name, meta["n_pairs"], meta["n_genuine"], meta["n_impostor"], meta["n_nan_genuine"],
        meta["n_nan_impostor"], meta["n_images_without_template"], meta["n_images"], meta["seconds"],
        f"{rate:,.0f}" if rate else "n/d", ", ".join(str(t) for t in targets),
    )
    if not meta["codes_complete"]:
        LOG.warning("%s: codes.npz PARCIAL; estes escores servem apenas para verificar o encanamento", pairset_name)
    return targets


@cli_errors
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Calcula os escores do sistema B (open-iris) para um conjunto de pares do protocolo.",
    )
    add_config_argument(parser)
    parser.add_argument("--pairset", required=True, nargs="+",
                        help="nome(s) do conjunto de pares (ex.: thousand_test_fold0, interval_all) ou 'all'")
    parser.add_argument("--fold", type=int, default=None,
                        help="índice do fold (só para restringir 'all', interval_all e lamp_all a um fold); "
                             "NÃO é a semente")
    parser.add_argument("--system", default=SYSTEM, choices=SYSTEMS,
                        help="openiris (padrão) ou openiris_noqa (sem validadores de qualidade)")
    parser.add_argument("--force", action="store_true", help="recalcula mesmo que o arquivo exista")
    parser.add_argument("--allow-missing", action="store_true",
                        help="aceita imagens ausentes de codes.npz (viram NaN); só para verificação do encanamento")
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)
    names: list[str] = []
    for name in args.pairset:
        if name == "all":
            names.extend(pairset_names(cfg, args.fold))
        else:
            names.append(name)
    for name in dict.fromkeys(names):
        score_pairset(cfg, name, fold=args.fold, system=args.system, force=args.force,
                      allow_missing=args.allow_missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
