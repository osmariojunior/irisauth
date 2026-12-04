"""Conjuntos de pares de comparação (genuínos e impostores).

Definições (convenções do projeto):
    * classe biométrica = um olho de um indivíduo;
    * par GENUÍNO: duas imagens diferentes da mesma classe (todos são gerados);
    * par IMPOSTOR: imagens de INDIVÍDUOS diferentes (olho esquerdo x direito do
      mesmo indivíduo é excluído: ``impostor_rule: exclude_same_subject``);
    * par de ARQUIVOS IDÊNTICOS: todo par cujas duas imagens têm o mesmo ``content_sha256``
      (coluna do manifesto) é excluído, genuíno ou impostor, ANTES de contar e de amostrar
      (``identical_rule: exclude_same_content_hash``). As contagens excluídas ficam nos metadados.
      Pares genuínos quase idênticos (quadros consecutivos) são mantidos;
    * os sistemas A (CNN) e B (open-iris) são sempre avaliados exatamente no mesmo
      conjunto de pares (desenho pareado).

Conjuntos gerados: ``thousand_test_fold<K>`` e ``thousand_val_fold<K>`` para cada fold de
``protocol.folds``, ``interval_all`` e ``lamp_all``. O limite de impostores vem de
``protocol.max_impostor_pairs`` (null = todos); quando há limite, sorteia-se uma
amostra uniforme SEM reposição com semente fixa (``protocol.pair_sampling_seed``
combinada com o nome do conjunto).

Formato NPZ: image_ids, idx_a, idx_b (int32, idx_a < idx_b), label (int8),
subjects, subj_a, subj_b (int32) e meta (JSON com a proveniência).

Uso:
    python -m irisauth.data.pairs --config configs/full.yaml [--force]
"""
from __future__ import annotations

import argparse
import logging
import zlib
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data import layout

log = logging.getLogger(__name__)

# Acima deste total de pares candidatos, a amostragem usa rejeição em vez de
# enumerar todos os pares (131 milhões no Lamp completo).
ENUMERATION_LIMIT = 12_000_000
_BLOCK_CELLS = 4_000_000
IDENTICAL_RULE = layout.IDENTICAL_RULE


def _codes(values: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Codifica rótulos de texto como inteiros (ordem lexicográfica dos únicos)."""
    uniques, inverse = np.unique(np.asarray(values, dtype=np.str_), return_inverse=True)
    return uniques, inverse.astype(np.int32)


def genuine_pairs(class_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Todos os pares (a < b) de imagens com o mesmo código, em ordem crescente de (a, b).

    Com códigos de classe são os pares genuínos; com códigos de hash de conteúdo, os pares de
    arquivos idênticos (``identical_pairs``).
    """
    class_codes = np.asarray(class_codes)
    order = np.argsort(class_codes, kind="stable")
    sorted_codes = class_codes[order]
    boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
    parts_a: list[np.ndarray] = []
    parts_b: list[np.ndarray] = []
    for group in np.split(order, boundaries):
        if group.size < 2:
            continue
        group = np.sort(group)
        ia, ib = np.triu_indices(group.size, k=1)
        parts_a.append(group[ia])
        parts_b.append(group[ib])
    if not parts_a:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    a = np.concatenate(parts_a).astype(np.int32)
    b = np.concatenate(parts_b).astype(np.int32)
    order = np.lexsort((b, a))
    return a[order], b[order]


def identical_pairs(hash_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Todos os pares (a < b) de imagens com o mesmo hash de conteúdo (arquivos idênticos)."""
    return genuine_pairs(hash_codes)


def count_identical_impostor_pairs(subject_codes: np.ndarray, hash_codes: np.ndarray | None) -> int:
    """Pares de arquivos idênticos entre INDIVÍDUOS diferentes (candidatos a impostor a excluir)."""
    if hash_codes is None:
        return 0
    a, b = identical_pairs(hash_codes)
    return int(np.count_nonzero(subject_codes[a] != subject_codes[b]))


def count_impostor_pairs(subject_codes: np.ndarray, hash_codes: np.ndarray | None = None) -> int:
    """Número de pares de imagens de indivíduos diferentes (sem enumerar).

    Com ``hash_codes``, os pares de arquivos idênticos entre indivíduos diferentes já saem da
    contagem: é o total de onde os impostores são enumerados ou amostrados.
    """
    n = int(subject_codes.size)
    per_subject = np.bincount(subject_codes).astype(np.int64)
    total = n * (n - 1) // 2 - int(np.sum(per_subject * (per_subject - 1) // 2))
    return total - count_identical_impostor_pairs(subject_codes, hash_codes)


def all_impostor_pairs(
    subject_codes: np.ndarray, hash_codes: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Enumera todos os pares (a < b) de indivíduos diferentes, em blocos de linhas.

    Com ``hash_codes``, pares de arquivos idênticos ficam de fora (e a pré-alocação usa a contagem
    já reduzida).
    """
    n = int(subject_codes.size)
    total = count_impostor_pairs(subject_codes, hash_codes)
    # Sem nenhum par idêntico entre indivíduos a máscara de hash não muda nada: evita o custo.
    use_hash = hash_codes is not None and count_identical_impostor_pairs(subject_codes, hash_codes) > 0
    out_a = np.empty(total, dtype=np.int32)
    out_b = np.empty(total, dtype=np.int32)
    cols = np.arange(n, dtype=np.int32)
    rows_per_block = max(1, _BLOCK_CELLS // max(n, 1))
    filled = 0
    for start in range(0, n, rows_per_block):
        stop = min(n, start + rows_per_block)
        rows = np.arange(start, stop, dtype=np.int32)
        mask = (cols[None, :] > rows[:, None]) & (subject_codes[None, :] != subject_codes[rows][:, None])
        if use_hash:
            mask &= hash_codes[None, :] != hash_codes[rows][:, None]
        r, c = np.nonzero(mask)
        if filled + r.size > total:
            raise RuntimeError("contagem de pares impostores inconsistente (mais pares que o previsto)")
        out_a[filled:filled + r.size] = rows[r]
        out_b[filled:filled + r.size] = c
        filled += r.size
    if filled != total:
        raise RuntimeError(f"contagem de pares impostores inconsistente ({filled} enumerados, {total} previstos)")
    return out_a, out_b


def sample_impostor_pairs(
    subject_codes: np.ndarray, n_pairs: int, rng: np.random.Generator, hash_codes: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Amostra uniforme, sem reposição, de ``n_pairs`` pares impostores.

    Se o total de pares candidatos é pequeno (ou se a amostra pedida passa da
    metade dos disponíveis), enumera todos e sorteia; caso contrário usa
    amostragem por rejeição (sorteia pares de imagens, descarta
    os do mesmo indivíduo, os de arquivos idênticos e os repetidos, e por fim sorteia
    exatamente ``n_pairs`` entre os distintos obtidos, o que preserva a uniformidade).
    Os pares de arquivos idênticos (``hash_codes``) nunca entram na população amostrada.
    """
    n = int(subject_codes.size)
    total = count_impostor_pairs(subject_codes, hash_codes)
    if n_pairs >= total:
        return all_impostor_pairs(subject_codes, hash_codes)
    if n * (n - 1) // 2 <= ENUMERATION_LIMIT or n_pairs > total // 2:
        a, b = all_impostor_pairs(subject_codes, hash_codes)
        chosen = np.sort(rng.choice(total, size=n_pairs, replace=False))
        return a[chosen], b[chosen]

    use_hash = hash_codes is not None and count_identical_impostor_pairs(subject_codes, hash_codes) > 0
    keys = np.zeros(0, dtype=np.int64)
    acceptance = total / (n * n / 2.0)
    while keys.size < n_pairs:
        need = n_pairs - keys.size
        draw = int(need / max(acceptance, 1e-6) * 1.15) + 1024
        a = rng.integers(0, n, size=draw, dtype=np.int64)
        b = rng.integers(0, n, size=draw, dtype=np.int64)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        ok = (lo != hi) & (subject_codes[lo] != subject_codes[hi])
        if use_hash:
            ok &= hash_codes[lo] != hash_codes[hi]
        keys = np.unique(np.concatenate([keys, lo[ok] * n + hi[ok]]))
    chosen = np.sort(rng.choice(keys.size, size=n_pairs, replace=False))
    keys = keys[chosen]
    return (keys // n).astype(np.int32), (keys % n).astype(np.int32)


def sampling_rng(seed: int, name: str) -> np.random.Generator:
    """Gerador da amostragem de impostores: semente do protocolo + nome do conjunto."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(name.encode("utf-8"))]))


def build_pairset(
    image_ids: Sequence[str],
    subject_ids: Sequence[str],
    class_ids: Sequence[str],
    max_impostor: int | None = None,
    seed: int = 0,
    name: str = "pairs",
    content_hashes: Sequence[str] | None = None,
) -> tuple[dict, dict]:
    """Monta um conjunto de pares a partir da lista de imagens.

    Args:
        image_ids, subject_ids, class_ids: uma entrada por imagem (qualquer ordem;
            internamente as imagens são ordenadas por ``image_id``).
        max_impostor: limite de pares impostores (None = todos).
        seed: ``protocol.pair_sampling_seed`` (semente da AMOSTRAGEM; não é a repetição).
        name: nome do conjunto (entra na semente da amostragem).
        content_hashes: ``content_sha256`` de cada imagem. Com eles, todo par de imagens com o
            mesmo hash é excluído antes de contar e de amostrar, e os metadados levam
            ``identical_rule``. Sem eles (uso em testes com dados fabricados) nada é excluído e
            ``identical_rule`` fica ``None``: um arquivo assim é recusado por ``layout.load_pairs``.

    Returns:
        (arrays, meta): ``arrays`` tem as chaves do formato NPZ; os genuínos vêm
        primeiro, depois os impostores, cada bloco em ordem crescente de (idx_a, idx_b).
    """
    ids = np.asarray(image_ids, dtype=np.str_)
    if ids.size != len(subject_ids) or ids.size != len(class_ids):
        raise ValueError("image_ids, subject_ids e class_ids devem ter o mesmo tamanho")
    if content_hashes is not None and ids.size != len(content_hashes):
        raise ValueError("content_hashes deve ter uma entrada por imagem")
    if np.unique(ids).size != ids.size:
        raise ValueError("image_ids duplicados no conjunto de pares")
    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    subject_labels = np.asarray(subject_ids, dtype=np.str_)[order]
    class_labels = np.asarray(class_ids, dtype=np.str_)[order]
    subjects, subject_codes = _codes(subject_labels)
    classes, class_codes = _codes(class_labels)
    hash_labels: np.ndarray | None = None
    hash_codes: np.ndarray | None = None
    if content_hashes is not None:
        hash_labels = np.asarray(content_hashes, dtype=np.str_)[order]
        if np.any(hash_labels == ""):
            raise ValueError("content_hashes tem entradas vazias (manifesto sem content_sha256?)")
        _, hash_codes = _codes(hash_labels)

    # Coerência: uma classe pertence a um único indivíduo.
    owners = pd.DataFrame({"c": class_codes, "s": subject_codes}).groupby("c")["s"].nunique()
    if (owners > 1).any():
        raise ValueError("há classes associadas a mais de um indivíduo")

    # Exclusão dos pares de arquivos idênticos ANTES de contar e de amostrar.
    gen_a, gen_b = genuine_pairs(class_codes)
    n_genuine_total = int(gen_a.size)
    if hash_codes is not None:
        keep = hash_codes[gen_a] != hash_codes[gen_b]
        gen_a, gen_b = gen_a[keep], gen_b[keep]
    n_genuine_excluded = n_genuine_total - int(gen_a.size)
    n_impostor_excluded = count_identical_impostor_pairs(subject_codes, hash_codes)
    available = count_impostor_pairs(subject_codes, hash_codes)
    sampled = max_impostor is not None and int(max_impostor) < available
    if sampled:
        imp_a, imp_b = sample_impostor_pairs(subject_codes, int(max_impostor), sampling_rng(seed, name), hash_codes)
    else:
        imp_a, imp_b = all_impostor_pairs(subject_codes, hash_codes)

    idx_a = np.concatenate([gen_a, imp_a]).astype(np.int32)
    idx_b = np.concatenate([gen_b, imp_b]).astype(np.int32)
    label = np.concatenate([np.ones(gen_a.size, np.int8), np.zeros(imp_a.size, np.int8)])
    arrays = {
        "image_ids": ids,
        "idx_a": idx_a,
        "idx_b": idx_b,
        "label": label,
        "subjects": subjects,
        "subj_a": subject_codes[idx_a].astype(np.int32),
        "subj_b": subject_codes[idx_b].astype(np.int32),
    }
    meta = {
        "name": name,
        "n_images": int(ids.size),
        "n_subjects": int(subjects.size),
        "n_classes": int(classes.size),
        "n_genuine": int(gen_a.size),
        "n_impostor": int(imp_a.size),
        # Impostores disponíveis para enumerar/amostrar, já sem os pares de arquivos idênticos.
        "n_impostor_available": int(available),
        "max_impostor": None if max_impostor is None else int(max_impostor),
        "impostor_sampled": bool(sampled),
        "impostor_rule": "exclude_same_subject",
        "identical_rule": IDENTICAL_RULE if hash_codes is not None else None,
        "n_genuine_identical_excluded": int(n_genuine_excluded),
        "n_impostor_identical_excluded": int(n_impostor_excluded),
        "pair_sampling_seed": int(seed),
        "image_ids_sha256": layout.ids_sha256(ids),
        "rows_content_sha256": None,
    }
    if hash_labels is not None:
        meta["rows_content_sha256"] = layout.rows_content_sha256(pd.DataFrame({
            "image_id": ids.tolist(), "class_id": class_labels.tolist(),
            "subject_id": subject_labels.tolist(), "content_sha256": hash_labels.tolist(),
        }))
    check_pairset(arrays, class_codes=class_codes, content_hashes=hash_labels, subject_codes=subject_codes, meta=meta)
    return arrays, meta


def _fail(message: str) -> None:
    raise ValueError(f"conjunto de pares inválido: {message}")


def check_pairset(
    arrays: dict,
    class_codes: Sequence | None = None,
    content_hashes: Sequence | None = None,
    *,
    subject_codes: Sequence | None = None,
    meta: dict | None = None,
) -> None:
    """Verifica os invariantes de um conjunto de pares (falha com ``ValueError``).

    Sempre: formatos, índices válidos, ``idx_a < idx_b``, rótulos em {0, 1}, nenhum par repetido,
    cada imagem associada a um único indivíduo, genuíno no mesmo indivíduo e impostor entre
    indivíduos diferentes.

    Args:
        class_codes: classe de cada imagem (alinhada a ``image_ids``; texto ou inteiro). Com ela,
            todo par de rótulo 1 tem de ser da MESMA CLASSE (não basta o mesmo indivíduo) e o
            conjunto de genuínos tem de ser COMPLETO: exatamente todos os pares da mesma classe,
            menos os de arquivos idênticos quando ``content_hashes`` é dado
            (``n_genuine + n_genuine_identical_excluded == soma de C(n_c, 2) sobre as classes``).
        content_hashes: ``content_sha256`` de cada imagem. Com eles, nenhum par pode ter as duas
            imagens com o mesmo hash, e as contagens de excluídos são recalculadas de forma
            independente a partir dos hashes.
        subject_codes: indivíduo de cada imagem derivado de outra fonte (o manifesto); confere com
            ``subjects``/``subj_a``/``subj_b`` do próprio conjunto.
        meta: metadados do conjunto. Com eles, as contagens gravadas têm de bater com as
            recalculadas e, quando os impostores não são amostrados,
            ``n_impostor + n_impostor_identical_excluded`` tem de ser o total de pares entre
            indivíduos diferentes.
    """
    a, b, label = np.asarray(arrays["idx_a"]), np.asarray(arrays["idx_b"]), np.asarray(arrays["label"])
    subj_a, subj_b = np.asarray(arrays["subj_a"]), np.asarray(arrays["subj_b"])
    n = len(arrays["image_ids"])
    if not (a.shape == b.shape == label.shape == subj_a.shape == subj_b.shape) or a.ndim != 1:
        _fail("arrays de pares com tamanhos diferentes")
    if not np.all((label == 0) | (label == 1)):
        _fail("rótulo fora de {0, 1}")
    genuine = label == 1
    image_subject = np.full(n, -1, dtype=np.int64)
    if a.size:
        if a.min() < 0 or b.max() >= n:
            _fail("índice fora do intervalo")
        if not np.all(a < b):
            _fail("todo par deve ter idx_a < idx_b")
        if not np.all(subj_a[genuine] == subj_b[genuine]):
            _fail("par genuíno entre indivíduos diferentes")
        if not np.all(subj_a[~genuine] != subj_b[~genuine]):
            _fail("par impostor do mesmo indivíduo")
        keys = a.astype(np.int64) * n + b.astype(np.int64)
        if np.unique(keys).size != keys.size:
            _fail("pares duplicados")
        # Cada imagem pertence a um único indivíduo em todos os pares em que aparece.
        image_subject[a] = subj_a
        image_subject[b] = subj_b
        if not (np.all(image_subject[a] == subj_a) and np.all(image_subject[b] == subj_b)):
            _fail("a mesma imagem aparece associada a indivíduos diferentes")
    n_subjects = len(arrays["subjects"])
    if subject_codes is not None:
        given = np.asarray(subject_codes)
        if given.shape[0] != n:
            _fail("subject_codes deve ter uma entrada por imagem")
        uniques, given_codes = np.unique(given, return_inverse=True)
        if uniques.size != n_subjects:
            _fail(f"o conjunto declara {n_subjects} indivíduos, mas as imagens são de {uniques.size}")
        if given.dtype.kind in "US" and not np.array_equal(uniques.astype(np.str_), np.asarray(arrays["subjects"], dtype=np.str_)):
            _fail("a lista de indivíduos do conjunto difere da derivada das imagens")
        if a.size and not (np.array_equal(given_codes[a], subj_a) and np.array_equal(given_codes[b], subj_b)):
            _fail("subj_a/subj_b não conferem com o indivíduo de cada imagem")
        image_subject = given_codes.astype(np.int64)

    hash_codes: np.ndarray | None = None
    if content_hashes is not None:
        hashes = np.asarray(content_hashes)
        if hashes.shape[0] != n:
            _fail("content_hashes deve ter uma entrada por imagem")
        hash_codes = np.unique(hashes, return_inverse=True)[1]
        if a.size and np.any(hash_codes[a] == hash_codes[b]):
            _fail("há par com as duas imagens de conteúdo idêntico (mesmo content_sha256)")

    genuine_excluded: int | None = None
    if class_codes is not None:
        classes = np.asarray(class_codes)
        if classes.shape[0] != n:
            _fail("class_codes deve ter uma entrada por imagem")
        codes = np.unique(classes, return_inverse=True)[1]
        if a.size and not np.all(codes[a[genuine]] == codes[b[genuine]]):
            _fail("par genuíno entre classes diferentes (ex.: olho esquerdo x direito do mesmo indivíduo)")
        exp_a, exp_b = genuine_pairs(codes)
        n_total = int(exp_a.size)
        if hash_codes is not None:
            keep = hash_codes[exp_a] != hash_codes[exp_b]
            exp_a, exp_b = exp_a[keep], exp_b[keep]
        genuine_excluded = n_total - int(exp_a.size)
        expected = np.sort(exp_a.astype(np.int64) * n + exp_b.astype(np.int64))
        found = np.sort(a[genuine].astype(np.int64) * n + b[genuine].astype(np.int64))
        if not np.array_equal(expected, found):
            _fail(
                f"conjunto de genuínos incompleto ou com pares a mais: {found.size} gravados, "
                f"{expected.size} esperados ({n_total} pares da mesma classe menos {genuine_excluded} idênticos)"
            )

    if meta is None:
        return
    n_genuine, n_impostor = int(np.count_nonzero(genuine)), int(np.count_nonzero(~genuine))
    if meta.get("n_genuine") != n_genuine or meta.get("n_impostor") != n_impostor:
        _fail("n_genuine/n_impostor dos metadados não conferem com os rótulos")
    if meta.get("n_images") != n:
        _fail("n_images dos metadados não confere")
    if genuine_excluded is not None and hash_codes is not None:
        if meta.get("n_genuine_identical_excluded") != genuine_excluded:
            _fail(
                f"n_genuine_identical_excluded = {meta.get('n_genuine_identical_excluded')}, "
                f"mas os hashes dão {genuine_excluded} pares genuínos idênticos"
            )
    complete_subjects = bool(np.all(image_subject >= 0))
    if not complete_subjects and n_subjects > 1 and not meta.get("impostor_sampled"):
        _fail("há imagem sem nenhum par em um conjunto com impostores não amostrados")
    if complete_subjects:
        codes_by_image = image_subject.astype(np.int64)
        candidates = count_impostor_pairs(codes_by_image)
        impostor_excluded = count_identical_impostor_pairs(codes_by_image, hash_codes)
        if hash_codes is not None and meta.get("n_impostor_identical_excluded") != impostor_excluded:
            _fail(
                f"n_impostor_identical_excluded = {meta.get('n_impostor_identical_excluded')}, "
                f"mas os hashes dão {impostor_excluded} pares idênticos entre indivíduos"
            )
        excluded = int(meta.get("n_impostor_identical_excluded") or 0)
        if meta.get("n_impostor_available") != candidates - excluded:
            _fail("n_impostor_available não confere com o total de pares entre indivíduos diferentes")
        if not meta.get("impostor_sampled"):
            if n_impostor + excluded != candidates:
                _fail(
                    f"impostores incompletos: {n_impostor} gravados + {excluded} idênticos excluídos != "
                    f"{candidates} pares entre indivíduos diferentes"
                )
        elif meta.get("max_impostor") != n_impostor or n_impostor >= candidates - excluded:
            _fail("amostra de impostores com tamanho diferente de max_impostor")


def _pairset_limit(cfg, name: str) -> int | None:
    """Limite de impostores do conjunto em ``protocol.max_impostor_pairs`` (None = todos)."""
    parsed = layout.parse_thousand_pairset_name(name)
    key = name if parsed is None else f"thousand_{parsed[0]}"
    value = cfg.protocol.max_impostor_pairs.get(key)
    return None if value is None else int(value)


def _build_and_save(cfg, name: str, images: pd.DataFrame, force: bool) -> dict:
    path = layout.pairs_path(cfg, name)
    max_impostor = _pairset_limit(cfg, name)
    seed = int(cfg.protocol.pair_sampling_seed)
    if len(images) < 2:
        raise ValueError(f"{name}: são necessárias pelo menos duas imagens")

    if path.is_file() and not force:
        # Confere a proveniência sem refazer os pares: imagens (ids, classe, indivíduo e hash de
        # conteúdo), parâmetros e regras, inclusive a dos pares de arquivos idênticos.
        existing = layout.read_pairset_meta(path)
        current_ids = np.sort(np.asarray(images["image_id"], dtype=np.str_))
        checks = {
            "image_ids_sha256": layout.ids_sha256(current_ids),
            "rows_content_sha256": layout.rows_content_sha256(images),
            "max_impostor": max_impostor,
            "pair_sampling_seed": seed,
            "impostor_rule": cfg.protocol.impostor_rule,
            "identical_rule": IDENTICAL_RULE,
        }
        differing = [key for key, value in checks.items() if existing.get(key) != value]
        if not differing:
            log.info("conjunto de pares %s já existe e confere (%s)", name, path)
            return existing
        old = " (arquivo do construtor antigo: sem a exclusão dos pares de arquivos idênticos)" \
            if existing.get("identical_rule") != IDENTICAL_RULE else ""
        raise RuntimeError(
            f"{path} já existe, mas foi gerado com outras imagens, outros parâmetros ou outra regra "
            f"(campos diferentes: {', '.join(differing)}){old}. Use --force para refazer."
        )

    arrays, meta = build_pairset(
        images["image_id"].tolist(), images["subject_id"].tolist(), images["class_id"].tolist(),
        max_impostor=max_impostor, seed=seed, name=name, content_hashes=images["content_sha256"].tolist(),
    )
    meta["dataset"] = layout.pairset_dataset(name)
    parsed = layout.parse_thousand_pairset_name(name)
    if parsed is not None:
        meta["part"], meta["fold"] = parsed[0], int(parsed[1])
    layout.save_pairset(path, arrays, meta)
    log.info(
        "pares %s: %d imagens, %d genuínos (%d idênticos excluídos), %d impostores%s (%d idênticos excluídos) -> %s",
        name, meta["n_images"], meta["n_genuine"], meta["n_genuine_identical_excluded"], meta["n_impostor"],
        f" (amostra de {meta['n_impostor_available']})" if meta["impostor_sampled"] else " (todos)",
        meta["n_impostor_identical_excluded"], path,
    )
    return meta


def build_all_pairs(cfg, force: bool = False) -> dict[str, dict]:
    """Gera todos os conjuntos de pares do protocolo; devolve ``{nome: meta}``.

    Os conjuntos do Thousand são gerados para os folds de ``protocol.folds``; a partição de cada
    fold é conferida contra o manifesto (``layout.validate_split``) antes de ser usada. Interval e
    Lamp são opcionais (se o manifesto não existe, apenas avisa).
    """
    layout.refuse_old_scheme(Path(cfg.paths.pairs))
    metas: dict[str, dict] = {}
    thousand = layout.load_manifest(cfg, "thousand")
    for fold in layout.folds(cfg):
        layout.validate_split(layout.load_split(cfg, fold), thousand)
        for part in ("test", "val"):
            name = layout.thousand_pairset_name(part, fold)
            images = layout.split_images(cfg, fold, part, manifest=thousand)
            metas[name] = _build_and_save(cfg, name, images, force)
    for name, dataset in layout.CROSS_SENSOR_PAIRSETS.items():
        if not layout.manifest_path(cfg, dataset).is_file():
            log.warning("manifesto de %s ausente: conjunto de pares %s não foi gerado", dataset, name)
            continue
        metas[name] = _build_and_save(cfg, name, layout.load_manifest(cfg, dataset), force)
    return metas


def verify_pairset_file(cfg, name: str, manifest: pd.DataFrame | None = None) -> dict:
    """Reabre um conjunto de pares gravado e o confere contra o manifesto e a partição.

    Classe, indivíduo e hash de conteúdo de cada imagem são rederivados do MANIFESTO pelo
    ``image_id`` (nada é aproveitado dos arrays ``subj_*`` do arquivo). Confere: ids ordenados,
    únicos e presentes no manifesto; rótulos; ``idx_a < idx_b``; nenhum par repetido; genuíno =
    mesma classe e conjunto de genuínos completo; impostor = indivíduos diferentes; nenhum par de
    arquivos idênticos; contagens e hashes dos metadados. Para os conjuntos do Thousand, os
    indivíduos do conjunto são exatamente os da lista daquela parte na partição do fold, disjuntos
    das outras duas, e as imagens são todas as desses indivíduos; para Interval e Lamp, as imagens
    são todas as do manifesto.

    Returns:
        dicionário com as contagens conferidas e os hashes do arquivo (para o resumo do ``prepare``).
        Falha com ``ValueError``/``RuntimeError`` se algo não conferir.
    """
    path = layout.pairs_path(cfg, name)
    pairset = layout.load_pairs(cfg, name)
    dataset = layout.pairset_dataset(name)
    if manifest is None:
        manifest = layout.load_manifest(cfg, dataset)
    ids = [str(i) for i in pairset.image_ids]
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: image_ids fora de ordem ou repetidos")
    indexed = manifest.set_index("image_id")
    unknown = [i for i in ids if i not in indexed.index]
    if unknown:
        raise ValueError(f"{path}: {len(unknown)} imagem(ns) não estão no manifesto (ex.: {unknown[0]})")
    rows = indexed.loc[ids]
    if set(rows["dataset"]) != {dataset}:
        raise ValueError(f"{path}: imagens de outro subconjunto")
    classes = rows["class_id"].to_numpy(dtype=np.str_)
    subjects = rows["subject_id"].to_numpy(dtype=np.str_)
    hashes = rows["content_sha256"].to_numpy(dtype=np.str_)
    arrays = {key: getattr(pairset, key) for key in layout.PAIRSET_ARRAYS}
    try:
        check_pairset(arrays, class_codes=classes, content_hashes=hashes, subject_codes=subjects, meta=pairset.meta)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc

    meta = pairset.meta
    rows_frame = rows.reset_index()
    expected_meta = {
        "name": name,
        "dataset": dataset,
        "image_ids_sha256": layout.ids_sha256(ids),
        "rows_content_sha256": layout.rows_content_sha256(rows_frame),
        "max_impostor": _pairset_limit(cfg, name),
        "pair_sampling_seed": int(cfg.protocol.pair_sampling_seed),
        "impostor_rule": cfg.protocol.impostor_rule,
        "identical_rule": IDENTICAL_RULE,
        "n_subjects": int(np.unique(subjects).size),
        "n_classes": int(np.unique(classes).size),
    }
    differing = [key for key, value in expected_meta.items() if meta.get(key) != value]
    if differing:
        raise ValueError(f"{path}: metadados não conferem com o manifesto/configuração: {', '.join(differing)}")

    subject_set = set(subjects.tolist())
    parsed = layout.parse_thousand_pairset_name(name)
    if parsed is not None:
        part, fold = parsed
        split = layout.load_split(cfg, fold)
        layout.validate_split(split, manifest)
        if subject_set != set(split[f"{part}_subjects"]):
            raise ValueError(f"{path}: os indivíduos do conjunto diferem de {part}_subjects do fold {fold}")
        for other in layout.SPLIT_PARTS:
            if other != part and subject_set & set(split[f"{other}_subjects"]):
                raise ValueError(f"{path}: há indivíduos de {other}_subjects do fold {fold} no conjunto")
        if meta.get("fold") != fold or meta.get("part") != part:
            raise ValueError(f"{path}: fold/part dos metadados não conferem com o nome do conjunto")
        wanted = manifest[manifest["subject_id"].isin(subject_set)]
    else:
        wanted = manifest
    if sorted(wanted["image_id"].tolist()) != ids:
        raise ValueError(f"{path}: o conjunto não contém exatamente todas as imagens esperadas")

    per_class = pd.Series(classes).value_counts().to_numpy(dtype=np.int64)
    n_genuine_total = int(np.sum(per_class * (per_class - 1) // 2))
    return {
        "name": name,
        "file": str(path),
        "file_sha256": layout.file_sha256(path),
        "content_sha256": layout.pairset_content_sha256(pairset),
        "n_images": len(ids),
        "n_subjects": expected_meta["n_subjects"],
        "n_classes": expected_meta["n_classes"],
        "n_genuine": pairset.n_genuine,
        "n_genuine_identical_excluded": int(meta["n_genuine_identical_excluded"]),
        "n_genuine_same_class_pairs": n_genuine_total,
        "n_impostor": pairset.n_impostor,
        "n_impostor_identical_excluded": int(meta["n_impostor_identical_excluded"]),
        "n_impostor_available": int(meta["n_impostor_available"]),
        "impostor_sampled": bool(meta["impostor_sampled"]),
        "verified": True,
    }


def format_pairset_line(report: dict) -> str:
    """Linha de resumo de um conjunto de pares conferido (``verify_pairset_file``) ou dos metadados."""
    sampled = f"amostra de {report['n_impostor_available']}" if report["impostor_sampled"] else "todos"
    line = (
        f"{report['name']}: imagens={report['n_images']} indivíduos={report['n_subjects']} "
        f"genuínos={report['n_genuine']} (+{report['n_genuine_identical_excluded']} idênticos excluídos"
    )
    if "n_genuine_same_class_pairs" in report:
        line += f" = {report['n_genuine_same_class_pairs']} pares da mesma classe"
    line += (
        f") impostores={report['n_impostor']} ({sampled}; "
        f"{report['n_impostor_identical_excluded']} idênticos excluídos)"
    )
    if report.get("verified"):
        line += " [arquivo reaberto e conferido]"
    return line


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera os conjuntos de pares genuínos/impostores do protocolo.")
    add_config_argument(parser)
    parser.add_argument("--force", action="store_true", help="refaz conjuntos de pares existentes")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    for name in build_all_pairs(cfg, force=args.force):
        print(format_pairset_line(verify_pairset_file(cfg, name)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
