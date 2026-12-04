"""Distância de Hamming mascarada do open-iris, vetorizada (numpy puro, ambiente principal).

Reproduz a semântica de ``iris.HammingDistanceMatcher`` do open-iris 1.11.2
(``iris/nodes/matcher/utils.py::hamming_distance``) com os parâmetros padrão
``rotation_shift=15, normalise=True, norm_mean=0.45, norm_gradient=5e-5,
separate_half_matching=True`` e sem tabela de pesos. Para cada deslocamento
``s`` em ``[0, -1, 1, ..., -15, 15]`` colunas:

1. o código e a máscara da SONDA são rotacionados (``np.roll`` no eixo das colunas);
2. ``maskbits = máscara_sonda_rot & máscara_galeria`` e
   ``irisbits = (código_sonda_rot != código_galeria) & maskbits``;
3. as contagens são feitas separadamente nas duas metades das colunas
   (índice 0 = colunas ``[C/2:]``, índice 1 = colunas ``[:C/2]``) e, como no
   código oficial, cada uma é multiplicada por 2;
4. ``HD_norm(ib, mb) = max(0, m - (m - ib/mb) * (g*mb + 0.5))`` com ``m = norm_mean``
   e ``g = norm_gradient``;
5. ``d_s = média(HD_norm(total), (HD_norm_0*mb_0 + HD_norm_1*mb_1) / mb_total)``;
6. a distância é o menor ``d_s`` (nunca maior que 1; deslocamentos sem bits
   válidos em comum são ignorados).

Os casos-limite do código oficial também são reproduzidos (metade sem bits
válidos). A equivalência é verificada contra o casador oficial em
``tests/test_baseline_hamming.py``.

Convenção de escore do projeto: SIMILARIDADE = 1 - distância (maior = mais
provável ser a mesma íris); NaN quando algum dos dois templates não existe.

Implementação: os bits de cada coluna do código (linhas x wavelets x 2) são
empacotados em palavras de 64 bits, de modo que rotacionar colunas é deslocar
palavras e contar bits é ``popcount``. Os pares são processados em blocos, em
várias threads (o numpy libera o GIL nessas operações).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "MatcherParams", "PackedCodes", "shift_sequence", "pack_columns", "pack_bits",
    "hamming_distances", "pair_distances", "score_pairs", "template_size_bytes",
]


@dataclass(frozen=True)
class MatcherParams:
    """Parâmetros do casador (padrões do ``HammingDistanceMatcher`` do open-iris 1.11.2)."""

    rotation_shift: int = 15
    normalise: bool = True
    norm_mean: float = 0.45
    norm_gradient: float = 0.00005
    separate_half_matching: bool = True

    def __post_init__(self) -> None:
        if int(self.rotation_shift) != self.rotation_shift or self.rotation_shift < 0:
            raise ValueError("rotation_shift deve ser um inteiro >= 0")
        if not 0.0 <= float(self.norm_mean) <= 1.0:
            raise ValueError("norm_mean deve estar em [0, 1]")

    @classmethod
    def from_mapping(cls, values) -> "MatcherParams":
        """Cria a partir de um dicionário (ex.: ``cfg.baseline.matcher``); recusa chaves desconhecidas."""
        values = dict(values or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"parâmetros de casador não suportados: {sorted(unknown)}")
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)


def shift_sequence(rotation_shift: int) -> list[int]:
    """Deslocamentos testados, na ordem do código oficial: ``[0, -1, 1, -2, 2, ...]``."""
    return [0] + [y for x in range(1, int(rotation_shift) + 1) for y in (-x, x)]


# ----------------------------------------------------------------------------
# Empacotamento por coluna
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class PackedCodes:
    """Códigos reempacotados para o casamento.

    Atributos:
        iris, mask: uint64 (N, C * words_per_column); cada coluna do código ocupa
            ``words_per_column`` palavras consecutivas (bits excedentes são zero).
        n_columns: C, número de colunas (direção angular) do iris code.
        words_per_column: palavras de 64 bits por coluna.
    """

    iris: np.ndarray
    mask: np.ndarray
    n_columns: int
    words_per_column: int

    def __len__(self) -> int:
        return int(self.iris.shape[0])


def _bits_to_words(bits: np.ndarray) -> np.ndarray:
    """(N, linhas, colunas, ...) bool -> uint64 (N, colunas * palavras_por_coluna)."""
    n, _, n_cols = bits.shape[:3]
    per_column = np.moveaxis(bits.reshape(n, bits.shape[1], n_cols, -1), 2, 1).reshape(n, n_cols, -1)
    n_bits = per_column.shape[2]
    words = max(1, -(-n_bits // 64))
    if words * 64 != n_bits:
        pad = np.zeros((n, n_cols, words * 64 - n_bits), dtype=per_column.dtype)
        per_column = np.concatenate([per_column, pad], axis=2)
    packed = np.packbits(per_column.astype(np.uint8), axis=2)  # (N, C, 8 * palavras)
    return np.ascontiguousarray(packed).view(np.uint64).reshape(n, n_cols * words)


def pack_bits(iris_bits: np.ndarray, mask_bits: np.ndarray) -> PackedCodes:
    """Empacota arrays bool de forma (N, linhas, colunas, wavelets, 2) (formato "antigo" do open-iris)."""
    iris_bits = np.asarray(iris_bits).astype(bool)
    mask_bits = np.asarray(mask_bits).astype(bool)
    if iris_bits.shape != mask_bits.shape or iris_bits.ndim < 3:
        raise ValueError(f"formas incompatíveis: {iris_bits.shape} x {mask_bits.shape}")
    n_cols = int(iris_bits.shape[2])
    if n_cols % 2 != 0:
        raise ValueError("o número de colunas do iris code precisa ser par")  # mesma exigência do open-iris
    mask = _bits_to_words(mask_bits)
    iris = _bits_to_words(iris_bits)
    return PackedCodes(iris=iris, mask=mask, n_columns=n_cols, words_per_column=mask.shape[1] // n_cols)


def pack_columns(packed: np.ndarray, code_shape: Sequence[int]) -> np.ndarray:
    """Converte os bytes de ``codes.npz`` (np.packbits de ``code_shape``) em palavras por coluna.

    Args:
        packed: uint8 (N, B).
        code_shape: (linhas, colunas, wavelets, 2).

    Returns:
        uint64 (N, colunas * palavras_por_coluna).
    """
    shape = tuple(int(v) for v in code_shape)
    n_bits = int(np.prod(shape))
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.ndim != 2 or packed.shape[1] * 8 < n_bits:
        raise ValueError(f"códigos empacotados com forma {packed.shape} não comportam {shape}")
    bits = np.unpackbits(packed, axis=1)[:, :n_bits].reshape((packed.shape[0],) + shape)
    return _bits_to_words(bits)


def pack_codes(iris_packed: np.ndarray, mask_packed: np.ndarray, code_shape: Sequence[int],
               block: int = 4096) -> PackedCodes:
    """Empacota os arrays ``iris_codes`` e ``mask_codes`` de ``codes.npz`` para o casamento."""
    shape = tuple(int(v) for v in code_shape)
    if len(shape) < 2 or shape[1] % 2 != 0:
        raise ValueError(f"forma de código inválida (colunas precisam ser pares): {shape}")
    n = int(np.asarray(iris_packed).shape[0])
    iris_parts, mask_parts = [], []
    for start in range(0, n, block):  # em blocos: os bits desempacotados ocupam 8x mais memória
        iris_parts.append(pack_columns(iris_packed[start:start + block], shape))
        mask_parts.append(pack_columns(mask_packed[start:start + block], shape))
    words = (max(1, -(-int(np.prod(shape)) // shape[1] // 64))) * shape[1]
    iris = np.concatenate(iris_parts) if iris_parts else np.zeros((0, words), dtype=np.uint64)
    mask = np.concatenate(mask_parts) if mask_parts else np.zeros((0, words), dtype=np.uint64)
    return PackedCodes(iris=iris, mask=mask, n_columns=shape[1], words_per_column=iris.shape[1] // shape[1])


# ----------------------------------------------------------------------------
# Núcleo: distâncias de um bloco de pares
# ----------------------------------------------------------------------------

if hasattr(np, "bitwise_count"):  # numpy >= 2.0
    def _popcount(words: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        return np.bitwise_count(words, out=out)
else:  # numpy 1.x: tabela de 8 bits
    _POPCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def _popcount(words: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        counts = _POPCOUNT_TABLE[words.view(np.uint8)].reshape(words.shape + (8,)).sum(axis=-1, dtype=np.uint8)
        if out is not None:
            out[...] = counts
            return out
        return counts


def _normalized_hd(irisbits: np.ndarray, maskbits: np.ndarray, norm_mean: float, norm_gradient: float) -> np.ndarray:
    """``normalized_HD`` do open-iris, elemento a elemento (float64). Divisão por zero gera NaN."""
    ratio = irisbits / maskbits
    return np.maximum(0.0, norm_mean - (norm_mean - ratio) * (norm_gradient * maskbits + 0.5))


def _extend(words: np.ndarray, pad: int) -> np.ndarray:
    """(N, W) -> (N, W + 2*pad): ``[últimas pad | todas | primeiras pad]`` palavras (extensão circular)."""
    if pad == 0:
        return np.ascontiguousarray(words)
    return np.concatenate([words[:, -pad:], words, words[:, :pad]], axis=1)


def _half_counts(words: np.ndarray, counts: np.ndarray, half: int) -> tuple[np.ndarray, np.ndarray]:
    """Bits ligados em cada metade das colunas: (n, S, W) uint64 -> dois int64 (n, S): [:half] e [half:]."""
    n, n_shifts, width = words.shape
    _popcount(words, out=counts)
    if half * 64 <= np.iinfo(np.uint16).max:
        sums = counts.reshape(n, n_shifts, 2, half).sum(axis=3, dtype=np.uint16).astype(np.int64)
    else:
        sums = counts.reshape(n, n_shifts, 2, half).sum(axis=3, dtype=np.int64)
    return sums[..., 0], sums[..., 1]


def _block_distances(
    probe_iris_ext: np.ndarray,
    probe_mask_ext: np.ndarray,
    gallery_iris: np.ndarray,
    gallery_mask: np.ndarray,
    words_per_column: int,
    params: MatcherParams,
    buffers: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Distância de um bloco pequeno de pares, com todos os deslocamentos de uma vez.

    ``probe_*_ext`` são as linhas da sonda estendidas circularmente por
    ``rotation_shift * words_per_column`` palavras de cada lado (:func:`_extend`), de
    modo que a janela que começa em ``(r - s) * words_per_column`` é exatamente
    ``np.roll(sonda, s)`` no eixo das colunas (r = rotation_shift).
    """
    n, width = gallery_iris.shape
    half = width // 2
    norm_mean, norm_gradient = float(params.norm_mean), float(params.norm_gradient)
    factor = 2 if params.separate_half_matching else 1
    # Janelas deslizantes sem cópia: (n, 2r + 1, W); a ordem dos deslocamentos não importa (mínimo).
    rolled_iris = sliding_window_view(probe_iris_ext, width, axis=1)[:, ::words_per_column]
    rolled_mask = sliding_window_view(probe_mask_ext, width, axis=1)[:, ::words_per_column]
    n_shifts = rolled_iris.shape[1]
    if buffers is None:
        buffers = _make_buffers(n, n_shifts, width)
    common, diff, counts = (buffer[:n] for buffer in buffers)

    np.bitwise_and(rolled_mask, gallery_mask[:, None, :], out=common)
    np.bitwise_xor(rolled_iris, gallery_iris[:, None, :], out=diff)
    np.bitwise_and(diff, common, out=diff)
    iris_low, iris_high = _half_counts(diff, counts, half)
    mask_low, mask_high = _half_counts(common, counts, half)

    # Índice 0 = colunas [C/2:], índice 1 = colunas [:C/2], cada um multiplicado por 2 quando
    # separate_half_matching=True (como em count_nonmatchbits do open-iris).
    ib0, ib1 = factor * iris_high, factor * iris_low
    mb0, mb1 = factor * mask_high, factor * mask_low
    ib_total, mb_total = ib0 + ib1, mb0 + mb1
    valid = mb_total > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        if params.normalise:
            dist = _normalized_hd(ib_total, mb_total, norm_mean, norm_gradient)
            if params.separate_half_matching:
                # O código oficial testa mb0 > 0 para as DUAS metades; com mb0 > 0 e mb1 == 0
                # a metade 1 vale max(0, nan) = 0 (e é ponderada por mb1 = 0).
                has0 = mb0 > 0
                nd0 = np.where(has0, _normalized_hd(ib0, mb0, norm_mean, norm_gradient), norm_mean)
                nd1 = np.where(mb1 > 0, _normalized_hd(ib1, mb1, norm_mean, norm_gradient), 0.0)
                nd1 = np.where(has0, nd1, norm_mean)
                dist = (dist + (nd0 * mb0 + nd1 * mb1) / mb_total) / 2.0
        else:
            dist = ib_total / mb_total
    # Deslocamentos sem bits válidos em comum são ignorados; a distância nunca passa de 1.
    return np.minimum(1.0, np.where(valid, dist, 1.0).min(axis=1))


def _make_buffers(n: int, n_shifts: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.empty((n, n_shifts, width), dtype=np.uint64),
        np.empty((n, n_shifts, width), dtype=np.uint64),
        np.empty((n, n_shifts, width), dtype=np.uint8),
    )


def _check_rotation(params: MatcherParams, n_columns: int) -> int:
    shift = int(params.rotation_shift)
    if shift > n_columns:
        raise ValueError(f"rotation_shift ({shift}) maior que o número de colunas do código ({n_columns})")
    return shift


def hamming_distances(
    probe_iris: np.ndarray,
    probe_mask: np.ndarray,
    gallery_iris: np.ndarray,
    gallery_mask: np.ndarray,
    words_per_column: int = 1,
    params: MatcherParams = MatcherParams(),
    block: int = 128,
) -> np.ndarray:
    """Distância de cada par (linha i da sonda x linha i da galeria).

    Args:
        probe_iris, probe_mask, gallery_iris, gallery_mask: uint64 (n, W), no
            formato de :func:`pack_columns` (W = colunas * words_per_column).
        words_per_column: palavras de 64 bits por coluna.
        params: parâmetros do casador.
        block: pares processados por vez (operações numpy longas o bastante para liberar o GIL).

    Returns:
        float64 (n,): distância mínima sobre os deslocamentos (como o casador oficial).
    """
    n, width = probe_iris.shape
    pad = _check_rotation(params, width // words_per_column) * words_per_column
    probe_iris_ext = _extend(probe_iris, pad)
    probe_mask_ext = _extend(probe_mask, pad)
    out = np.empty(n, dtype=np.float64)
    block = max(1, int(block))
    buffers = _make_buffers(min(block, n), 2 * int(params.rotation_shift) + 1, width) if n else None
    for start in range(0, n, block):
        stop = min(start + block, n)
        out[start:stop] = _block_distances(
            probe_iris_ext[start:stop], probe_mask_ext[start:stop],
            np.ascontiguousarray(gallery_iris[start:stop]), np.ascontiguousarray(gallery_mask[start:stop]),
            words_per_column, params, buffers,
        )
    return out


def pair_distances(
    codes: PackedCodes,
    idx_probe: np.ndarray,
    idx_gallery: np.ndarray,
    params: MatcherParams = MatcherParams(),
    chunk: int = 4096,
    threads: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    block: int = 128,
) -> np.ndarray:
    """Distâncias de muitos pares de linhas de ``codes`` (sonda = ``idx_probe``, galeria = ``idx_gallery``).

    Todos os índices devem apontar para templates válidos. Os pares são divididos
    em tarefas de ``chunk`` pares, distribuídas em ``threads`` threads; dentro de
    cada tarefa o cálculo é feito em blocos de ``block`` pares.
    """
    idx_probe = np.asarray(idx_probe, dtype=np.int64)
    idx_gallery = np.asarray(idx_gallery, dtype=np.int64)
    if idx_probe.shape != idx_gallery.shape or idx_probe.ndim != 1:
        raise ValueError("idx_probe e idx_gallery devem ser vetores do mesmo tamanho")
    n = int(idx_probe.shape[0])
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if threads is None:
        threads = min(8, os.cpu_count() or 1)
    threads = max(1, int(threads))
    chunk = max(1, int(chunk))
    block = max(1, int(block))
    wpc = codes.words_per_column
    width = codes.iris.shape[1]
    pad = _check_rotation(params, codes.n_columns) * wpc
    iris_ext = _extend(codes.iris, pad)      # extensão circular feita uma única vez por template
    mask_ext = _extend(codes.mask, pad)
    n_shifts = 2 * int(params.rotation_shift) + 1
    starts = list(range(0, n, chunk))

    def work(start: int) -> int:
        stop = min(start + chunk, n)
        buffers = _make_buffers(min(block, stop - start), n_shifts, width)
        for first in range(start, stop, block):
            last = min(first + block, stop)
            a = idx_probe[first:last]
            b = idx_gallery[first:last]
            out[first:last] = _block_distances(
                iris_ext[a], mask_ext[a], codes.iris[b], codes.mask[b], wpc, params, buffers
            )
        return stop - start

    done = 0
    if threads == 1 or len(starts) == 1:
        for start in starts:
            done += work(start)
            if progress is not None:
                progress(done, n)
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for count in pool.map(work, starts):
                done += count
                if progress is not None:
                    progress(done, n)
    return out


def score_pairs(
    iris_packed: np.ndarray,
    mask_packed: np.ndarray,
    ok: np.ndarray,
    code_shape: Sequence[int],
    rows_a: np.ndarray,
    rows_b: np.ndarray,
    params: MatcherParams = MatcherParams(),
    chunk: int = 4096,
    threads: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    block: int = 128,
) -> np.ndarray:
    """Similaridade (1 - distância) de cada par; NaN quando falta algum template.

    Args:
        iris_packed, mask_packed, ok, code_shape: arrays de ``codes.npz``.
        rows_a, rows_b: linha de ``codes.npz`` de cada lado do par (a = sonda,
            b = galeria); ``-1`` indica imagem ausente do arquivo (escore NaN).
        params, chunk, threads, progress, block: ver :func:`pair_distances`.

    Returns:
        float32 (n_pares,).
    """
    rows_a = np.asarray(rows_a, dtype=np.int64)
    rows_b = np.asarray(rows_b, dtype=np.int64)
    ok = np.asarray(ok, dtype=bool)
    score = np.full(rows_a.shape[0], np.nan, dtype=np.float32)
    present = (rows_a >= 0) & (rows_b >= 0)
    valid = present.copy()
    valid[present] = ok[rows_a[present]] & ok[rows_b[present]]
    if not valid.any():
        return score
    # Só os templates usados e válidos são reempacotados.
    used = np.unique(np.concatenate([rows_a[valid], rows_b[valid]]))
    remap = np.full(ok.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    codes = pack_codes(np.asarray(iris_packed)[used], np.asarray(mask_packed)[used], code_shape)
    distance = pair_distances(codes, remap[rows_a[valid]], remap[rows_b[valid]], params, chunk, threads, progress,
                              block)
    score[valid] = (1.0 - distance).astype(np.float32)
    return score


def template_size_bytes(code_shape: Sequence[int]) -> dict:
    """Tamanho do template do sistema B em bytes (iris code + máscara, 1 bit por posição).

    Também informa o tamanho da serialização oficial do open-iris
    (``IrisTemplate.serialize``: base64 dos mesmos bits empacotados).
    """
    n_bits = int(np.prod([int(v) for v in code_shape]))
    packed = (n_bits + 7) // 8
    base64_len = 4 * ((packed + 2) // 3)
    return {
        "code_shape": [int(v) for v in code_shape],
        "bits_per_code": n_bits,
        "iris_code_bytes": packed,
        "mask_code_bytes": packed,
        "total_bytes": 2 * packed,
        "serialized_base64_bytes": 2 * base64_len,
    }


def benchmark(n_templates: int = 512, n_pairs: int = 200_000, chunk: int = 4096, threads: int | None = None,
              code_shape: Sequence[int] = (16, 256, 2, 2), seed: int = 0, block: int = 128) -> dict:
    """Mede a vazão do casamento (pares/s) com templates aleatórios."""
    rng = np.random.default_rng(seed)
    n_bytes = int(np.prod(code_shape)) // 8
    iris = rng.integers(0, 256, size=(n_templates, n_bytes), dtype=np.uint8)
    mask = rng.integers(0, 256, size=(n_templates, n_bytes), dtype=np.uint8) | rng.integers(
        0, 256, size=(n_templates, n_bytes), dtype=np.uint8)
    codes = pack_codes(iris, mask, code_shape)
    a = rng.integers(0, n_templates, size=n_pairs)
    b = rng.integers(0, n_templates, size=n_pairs)
    start = time.perf_counter()
    pair_distances(codes, a, b, MatcherParams(), chunk=chunk, threads=threads, block=block)
    seconds = time.perf_counter() - start
    return {"n_pairs": n_pairs, "seconds": seconds, "pairs_per_second": n_pairs / seconds, "chunk": chunk,
            "block": block, "threads": threads}
