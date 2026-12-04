"""Escores protegidos (BioHashing) nos cenários de avaliação do experimento E2.

Todo escore é uma SIMILARIDADE, ``1 - distância de Hamming normalizada`` entre
dois templates; aceita-se se ``escore >= limiar``. ``NaN`` indica que a
comparação não pôde ser feita (embedding ausente ou inválido).

Em cada par ``(a, b)`` do conjunto de pares, ``a`` (``idx_a``) é a REFERÊNCIA
cadastrada e ``b`` (``idx_b``) é a AMOSTRA apresentada. Cada classe biométrica
(um olho de um indivíduo) tem o seu próprio token.

Cenários:
    ``secret``  Token secreto: cada lado usa o token da própria classe. O impostor
        apresenta a sua biometria com o SEU token:
        ``sim(BH(e_a, t[classe a]), BH(e_b, t[classe b]))``.
    ``stolen``  Token comprometido (roubado): o impostor apresenta a sua biometria
        com o token da VÍTIMA; os dois lados usam a mesma projeção:
        ``sim(BH(e_a, t[classe a]), BH(e_b, t[classe a]))``.
        É o cenário obrigatório do roteiro (Kong et al., 2006).
    ``unlinkability``  Mesmas imagens protegidas em duas aplicações com tokens
        independentes: ``sim(BH(e_a, t1[classe a]), BH(e_b, t2[classe b]))``.
        Pares genuínos viram comparações "mated" e impostores "non-mated", as
        duas distribuições usadas na medida de desvinculação de Gomez-Barrero
        et al. (2018).

Nos pares genuínos as duas imagens são da mesma classe; logo os escores de
``secret`` e ``stolen`` coincidem nesses pares.

CLI (grava ``<artifacts>/e2/fold<K>/scores_biohash_<cenário>_<pairset>.npz``; a repetição é o
FOLD da validação cruzada por indivíduo)::

    python -m irisauth.protection.scenarios --config configs/smoke.yaml [--folds 0 1]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from . import biohash as bh
from .settings import biohash_bits, protected_scores_path, protection_settings

logger = logging.getLogger("irisauth.protection.scenarios")

SCENARIOS: tuple[str, ...] = ("secret", "stolen", "unlinkability")
# Contexto de derivação dos tokens da segunda aplicação (cenário unlinkability).
SECOND_APPLICATION = "app2"


# ----------------------------------------------------------------------------
# Classes e tokens de experimento
# ----------------------------------------------------------------------------

def class_ids_from_image_ids(image_ids: Sequence[str]) -> np.ndarray:
    """``<dataset>/<subject>/<eye>/<stem>`` -> ``<dataset>:<subject>:<eye>`` (classe biométrica)."""
    out = []
    for image_id in image_ids:
        parts = str(image_id).split("/", 3)
        if len(parts) != 4:
            raise ValueError(f"image_id fora do formato <dataset>/<subject>/<eye>/<stem>: {image_id!r}")
        out.append(f"{parts[0]}:{parts[1]}:{parts[2]}")
    return np.asarray(out, dtype=np.str_)


def experiment_tokens(class_ids: Sequence[str], token_seed, context: str = "") -> list[bytes]:
    """Token de experimento de cada classe: ``derive_token(token_seed, class_id, context)``."""
    return [bh.derive_token(token_seed, str(class_id), context) for class_id in class_ids]


def _matrices_for(tokens: Sequence[bytes], dim: int, n_bits: int, cache: dict | None) -> list[np.ndarray]:
    """Matrizes de projeção dos tokens, reaproveitando ``cache`` (chave: token, dim, n_bits)."""
    cache = {} if cache is None else cache
    missing = [t for t in dict.fromkeys(tokens) if (t, dim, n_bits) not in cache]
    for start in range(0, len(missing), 256):
        block = missing[start:start + 256]
        for token, matrix in zip(block, bh.projection_matrices(block, dim, n_bits)):
            cache[(token, dim, n_bits)] = matrix
        if len(missing) > 256:
            logger.info("matrizes de projeção: %d/%d", min(start + 256, len(missing)), len(missing))
    return [cache[(t, dim, n_bits)] for t in tokens]


# ----------------------------------------------------------------------------
# Escores por par
# ----------------------------------------------------------------------------

def _prepare(embeddings, class_index, idx_a, idx_b, valid):
    array = np.asarray(embeddings, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("embeddings deve ser uma matriz (N, dim)")
    # Índices ficam no tipo recebido (int32 nos conjuntos de pares): com ~8 milhões
    # de pares, convertê-los para int64 custaria mais de 100 MB sem necessidade.
    class_index = np.asarray(class_index)
    idx_a, idx_b = np.asarray(idx_a), np.asarray(idx_b)
    for name, values in (("class_index", class_index), ("idx_a", idx_a), ("idx_b", idx_b)):
        if values.dtype.kind not in "iu":
            raise ValueError(f"{name} deve ser um array de inteiros")
    class_index = class_index.astype(np.int32, copy=False)
    if class_index.shape != (array.shape[0],):
        raise ValueError("class_index deve ter uma entrada por embedding")
    if idx_a.shape != idx_b.shape or idx_a.ndim != 1:
        raise ValueError("idx_a e idx_b devem ser vetores de mesmo tamanho")
    if idx_a.size and (min(idx_a.min(), idx_b.min()) < 0 or max(idx_a.max(), idx_b.max()) >= array.shape[0]):
        raise ValueError("índice de par fora do intervalo dos embeddings")
    finite = np.isfinite(array).all(axis=1)
    cleaned = np.where(finite[:, None], array, 0.0)
    norms = np.sqrt(np.einsum("ij,ij->i", cleaned, cleaned))
    ok = finite & (norms > 0)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    if not ok.all():
        # Linhas inválidas recebem um vetor qualquer; os pares que as usam viram NaN.
        array = array.copy()
        array[~ok] = 0.0
        array[~ok, 0] = 1.0
        norms = np.where(ok, norms, 1.0)
    return array, norms, class_index, idx_a, idx_b, ok


def score_pairs(
    embeddings,
    class_index,
    idx_a,
    idx_b,
    matrices: Sequence[np.ndarray],
    scenario: str,
    matrices_b: Sequence[np.ndarray] | None = None,
    valid=None,
) -> np.ndarray:
    """Escores protegidos de um conjunto de pares em um cenário: float32 (P,).

    Args:
        embeddings: (N, dim).
        class_index: (N,) índice da classe de cada embedding.
        idx_a, idx_b: (P,) índices dos embeddings de referência e de amostra.
        matrices: sequência indexada pela classe com a matriz de projeção
            (n_bits, dim) do token de cada classe (``projection_matrices``).
        scenario: ``secret``, ``stolen`` ou ``unlinkability``.
        matrices_b: matrizes da segunda aplicação (obrigatório em ``unlinkability``).
        valid: (N,) bool opcional; linhas falsas (e linhas não finitas ou nulas)
            produzem ``NaN`` nos pares que as usam.

    Nenhuma matriz é criada por comparação: em ``secret`` e ``unlinkability``
    cada imagem é projetada uma vez (duas, com as duas aplicações); em ``stolen``
    os pares são agrupados pela classe da referência e cada matriz é usada uma
    vez, sobre as imagens que aparecem nos pares daquele grupo.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"cenário desconhecido: {scenario!r} (use um de {SCENARIOS})")
    array, norms, class_index, idx_a, idx_b, ok = _prepare(embeddings, class_index, idx_a, idx_b, valid)
    n_images = array.shape[0]
    if len(matrices) == 0:
        raise ValueError("matrices vazio")
    n_bits = int(np.shape(matrices[0])[0])
    out = np.empty(idx_a.shape[0], dtype=np.float32)

    if scenario in ("secret", "unlinkability"):
        if scenario == "unlinkability" and matrices_b is None:
            raise ValueError("o cenário unlinkability exige matrices_b (tokens da segunda aplicação)")
        words_a = bh.bits_to_words(_bits_by_class(array, norms, class_index, matrices))
        if scenario == "secret":
            words_b = words_a
        else:
            words_b = bh.bits_to_words(_bits_by_class(array, norms, class_index, matrices_b))
        out[:] = bh.pair_similarity(words_a, words_b, idx_a, idx_b, n_bits)
    else:
        ref_class = class_index[idx_a]
        order = np.argsort(ref_class, kind="stable")
        bounds = np.flatnonzero(np.diff(ref_class[order])) + 1
        for group in np.split(order, bounds):
            if group.size == 0:
                continue
            matrix = matrices[int(ref_class[group[0]])]
            a, b = idx_a[group], idx_b[group]
            if 2 * group.size >= n_images:
                words = bh.bits_to_words(bh.project_bits(array, matrix, norms))
                out[group] = bh.pair_similarity(words, words, a, b, n_bits)
            else:
                needed, inverse = np.unique(np.concatenate([a, b]), return_inverse=True)
                words = bh.bits_to_words(bh.project_bits(array[needed], matrix, norms[needed]))
                out[group] = bh.pair_similarity(words, words, inverse[:a.size], inverse[a.size:], n_bits)

    if not ok.all():
        out[~(ok[idx_a] & ok[idx_b])] = np.nan
    return out


def _bits_by_class(array, norms, class_index, matrices) -> np.ndarray:
    n_bits = int(np.shape(matrices[0])[0])
    bits = np.zeros((array.shape[0], n_bits), dtype=bool)
    order = np.argsort(class_index, kind="stable")
    bounds = np.flatnonzero(np.diff(class_index[order])) + 1
    for rows in np.split(order, bounds):
        if rows.size:
            bits[rows] = bh.project_bits(array[rows], matrices[int(class_index[rows[0]])], norms[rows])
    return bits


def score_pairs_reference(
    embeddings, class_index, idx_a, idx_b, tokens: Sequence[bytes], n_bits: int, scenario: str,
    tokens_b: Sequence[bytes] | None = None,
) -> np.ndarray:
    """Implementação LENTA de referência: um ``biohash`` por lado de cada par.

    Serve para conferir ``score_pairs`` em casos pequenos (testes); não use em
    conjuntos grandes.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"cenário desconhecido: {scenario!r}")
    out = np.empty(len(idx_a), dtype=np.float32)
    for i, (a, b) in enumerate(zip(idx_a, idx_b)):
        token_a = tokens[int(class_index[a])]
        if scenario == "secret":
            token_b = tokens[int(class_index[b])]
        elif scenario == "stolen":
            token_b = token_a
        else:
            if tokens_b is None:
                raise ValueError("o cenário unlinkability exige tokens_b")
            token_b = tokens_b[int(class_index[b])]
        template_a = bh.biohash(embeddings[a], token_a, n_bits)
        template_b = bh.biohash(embeddings[b], token_b, n_bits)
        out[i] = 1.0 - np.count_nonzero(template_a != template_b) / float(n_bits)
    return out


# ----------------------------------------------------------------------------
# Alto nível: embeddings + conjunto de pares
# ----------------------------------------------------------------------------

def protected_scores(
    embeddings,
    embedding_ids: Sequence[str],
    pairs,
    n_bits: int,
    token_seed=None,
    scenarios: Sequence[str] = SCENARIOS,
    tokens: Mapping[str, bytes] | None = None,
    tokens_b: Mapping[str, bytes] | None = None,
    matrix_cache: dict | None = None,
) -> dict[str, np.ndarray]:
    """Escores protegidos de um conjunto de pares, alinhados com ``pairs`` (float32).

    Args:
        embeddings: (N, dim) do sistema A (L2-normalizados).
        embedding_ids: ``image_ids`` correspondentes às linhas de ``embeddings``.
        pairs: ``irisauth.data.PairSet`` (o mesmo usado para os escores não protegidos).
        n_bits: tamanho do template (``cfg.e2.biohash_bits``).
        token_seed: semente dos tokens de experimento (``derive_token``); usada
            quando ``tokens`` não é dado.
        scenarios: cenários a calcular.
        tokens: mapeamento ``class_id -> token`` (opcional; substitui ``token_seed``).
        tokens_b: idem, para a segunda aplicação do cenário ``unlinkability``.
        matrix_cache: dicionário reutilizável entre chamadas (evita regerar matrizes).

    Returns:
        ``{cenário: escores}``; pares com imagem sem embedding recebem ``NaN``.
    """
    for scenario in scenarios:
        if scenario not in SCENARIOS:
            raise ValueError(f"cenário desconhecido: {scenario!r} (use um de {SCENARIOS})")
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(embedding_ids):
        raise ValueError("embeddings deve ser (N, dim) com uma linha por embedding_id")
    dim = embeddings.shape[1]

    rows = pairs.align(embedding_ids)
    present = rows >= 0
    if not present.all():
        logger.warning("%d de %d imagens do conjunto %s sem embedding (pares ficam NaN)",
                       int((~present).sum()), rows.size, getattr(pairs, "name", "?"))
    local = np.zeros((rows.size, dim), dtype=np.float64)
    local[present] = embeddings[rows[present]]

    class_ids = class_ids_from_image_ids(pairs.image_ids)
    classes, class_index = np.unique(class_ids, return_inverse=True)
    class_index = class_index.astype(np.int32)
    same_class = class_index[pairs.idx_a] == class_index[pairs.idx_b]
    if not np.array_equal(same_class, np.asarray(pairs.label) == 1):
        raise ValueError(
            "rótulos do conjunto de pares incompatíveis com as classes derivadas dos image_ids "
            "(genuíno deve ser mesma classe)"
        )

    def resolve(mapping, context):
        if mapping is not None:
            absent = [c for c in classes if str(c) not in mapping]
            if absent:
                raise ValueError(f"token ausente para {len(absent)} classe(s), ex.: {absent[0]}")
            return [bytes(mapping[str(c)]) for c in classes]
        if token_seed is None:
            raise ValueError("informe token_seed ou o mapeamento de tokens por classe")
        return experiment_tokens(classes, token_seed, context)

    matrices = _matrices_for(resolve(tokens, ""), dim, int(n_bits), matrix_cache)
    out: dict[str, np.ndarray] = {}
    for scenario in scenarios:
        second = None
        if scenario == "unlinkability":
            second = _matrices_for(resolve(tokens_b, SECOND_APPLICATION), dim, int(n_bits), matrix_cache)
        out[scenario] = score_pairs(
            local, class_index, pairs.idx_a, pairs.idx_b, matrices, scenario, matrices_b=second, valid=present,
        )
    return out


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _load_embeddings(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(
            f"embeddings não encontrados: {path}. Gere os embeddings do sistema A deste fold antes."
        )
    with np.load(path, allow_pickle=False) as data:
        return data["image_ids"], data["embeddings"]


def _read_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"])) if "meta" in data.files else {}


def run(
    cfg,
    folds: Sequence[int] | None = None,
    pairsets: Sequence[str] | None = None,
    scenarios: Sequence[str] | None = None,
    force: bool = False,
) -> list[dict]:
    """Calcula e grava os escores protegidos de cada fold e conjunto de pares.

    ``folds``: índices dos folds (padrão: ``protocol.folds``). Saídas existentes e coerentes
    com as entradas atuais são puladas; se as entradas mudaram (embeddings, pares, semente de
    tokens, bits), a função falha e pede ``force``.
    """
    from irisauth.data import embeddings_path, layout, load_pairs, pairs_path, pairset_dataset, pairset_names
    from irisauth.data.layout import file_sha256

    allowed = layout.folds(cfg)
    folds = [layout.check_fold(cfg, f) for f in (folds if folds else allowed)]
    unknown = [f for f in folds if f not in allowed]
    if unknown:
        raise ValueError(f"folds fora de protocol.folds ({allowed}): {unknown}")
    scenarios = list(scenarios) if scenarios else list(SCENARIOS)
    n_bits = biohash_bits(cfg)
    token_seed = protection_settings(cfg)["token_seed"]
    cache: dict = {}
    report: list[dict] = []

    for fold in folds:
        names = [n for n in pairset_names(cfg, fold) if not pairsets or n in pairsets]
        for name in names:
            emb_path = embeddings_path(cfg, fold, pairset_dataset(name))
            outputs = {s: protected_scores_path(cfg, fold, s, name) for s in scenarios}
            if not emb_path.is_file():
                raise FileNotFoundError(
                    f"embeddings não encontrados: {emb_path}. Gere os embeddings do sistema A deste fold antes "
                    f"(python -m irisauth.models.embed --config <yaml> --fold {fold} --dataset {pairset_dataset(name)})."
                )
            fingerprint = {
                "algorithm": bh.ALGORITHM_ID,
                "n_bits": n_bits,
                "token_seed": str(token_seed),
                "embeddings_sha256": file_sha256(emb_path),
                "pairs_sha256": file_sha256(pairs_path(cfg, name)),
            }
            todo = []
            for scenario, path in outputs.items():
                if path.is_file() and not force:
                    old = _read_meta(path)
                    if all(old.get(k) == v for k, v in fingerprint.items()):
                        logger.info("já existe, pulando: %s", path)
                        report.append({"fold": fold, "pairset": name, "scenario": scenario,
                                       "path": str(path), "status": "skipped"})
                        continue
                    raise RuntimeError(
                        f"{path} foi gerado com outras entradas (embeddings, pares, tokens ou bits mudaram). "
                        "Use --force para recalcular."
                    )
                todo.append(scenario)
            if not todo:
                continue

            pairs = load_pairs(cfg, name)
            ids, embeddings = _load_embeddings(emb_path)
            start = time.perf_counter()
            scores = protected_scores(embeddings, ids, pairs, n_bits, token_seed=token_seed,
                                      scenarios=todo, matrix_cache=cache)
            elapsed = time.perf_counter() - start
            for scenario in todo:
                score = scores[scenario]
                meta = dict(fingerprint)
                meta.update({
                    "scenario": scenario,
                    "pairset": name,
                    "fold": fold,
                    "variant": layout.variant(cfg),
                    "profile": str(cfg.profile),
                    "n_pairs": int(score.size),
                    "n_nan": int(np.isnan(score).sum()),
                    "reference_side": "idx_a",
                    "embedding_dim": int(embeddings.shape[1]),
                    "template_bytes": bh.template_nbytes(n_bits),
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                })
                path = outputs[scenario]
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.stem + ".tmp.npz")
                np.savez_compressed(
                    tmp,
                    score=score.astype(np.float32),
                    system=np.asarray(f"biohash_{scenario}"),
                    pairset=np.asarray(name),
                    n_bits=np.asarray(n_bits, dtype=np.int32),
                    meta=np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
                )
                tmp.replace(path)
                report.append({"fold": fold, "pairset": name, "scenario": scenario, "path": str(path),
                               "status": "written", "n_pairs": int(score.size), "n_nan": meta["n_nan"]})
            logger.info("fold %d, %s: %d pares, cenários %s em %.1f s",
                        fold, name, len(pairs), ", ".join(todo), elapsed)
    return report


def _main(argv=None) -> int:
    from irisauth.config import add_config_argument, load_config, setup_logging

    parser = argparse.ArgumentParser(
        prog="python -m irisauth.protection.scenarios",
        description="Calcula os escores protegidos (BioHashing) do E2 nos cenários de token secreto, "
                    "token comprometido e desvinculação, sobre os mesmos pares do E1.",
    )
    add_config_argument(parser)
    parser.add_argument("--folds", type=int, nargs="+",
                        help="índices dos folds (padrão: protocol.folds); NÃO são as sementes dos folds")
    parser.add_argument("--pairsets", nargs="+", help="conjuntos de pares (padrão: todos do fold)")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, help="cenários (padrão: todos)")
    parser.add_argument("--force", action="store_true", help="recalcula mesmo que a saída exista")
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)
    report = run(cfg, folds=args.folds, pairsets=args.pairsets, scenarios=args.scenarios, force=args.force)
    written = sum(1 for r in report if r["status"] == "written")
    print(f"escores protegidos: {written} arquivo(s) gravado(s), {len(report) - written} pulado(s) "
          f"[perfil {cfg.profile}, {biohash_bits(cfg)} bits]")
    return 0


def main(argv=None) -> int:
    """Ponto de entrada do CLI (erros esperados viram mensagem curta e código 1)."""
    from irisauth.config import cli_errors

    return cli_errors(_main)(argv)


if __name__ == "__main__":
    raise SystemExit(main())
