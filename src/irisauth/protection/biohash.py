"""BioHashing: templates canceláveis a partir do embedding da CNN (experimento E2).

Método (Jin, Ling e Goh, 2004): o embedding ``x`` (dimensão ``dim``) é projetado
em ``n_bits`` direções ortonormais pseudoaleatórias derivadas de um *token* do
usuário e cada projeção é binarizada pelo sinal::

    template = [ <q_k, x> > 0 ]   para k = 0..n_bits-1

Revogar um template é trocar o token: a nova matriz de projeção é independente
da anterior e o template antigo deixa de corresponder.

ESPECIFICAÇÃO DA MATRIZ DE PROJEÇÃO (identificador ``ALGORITHM_ID``)
--------------------------------------------------------------------
A matriz precisa ser regenerada bit a bit a cada verificação, em qualquer
máquina e versão de biblioteca. Por isso NADA aqui depende das distribuições
de ``numpy.random`` nem de funções transcendentais da libm (``log``, ``cos``...),
cujo resultado pode variar no último bit entre plataformas. Só são usadas
operações que a IEEE 754 exige corretamente arredondadas (+, -, *, / e raiz
quadrada em binary64, arredondamento para o mais próximo), aplicadas elemento a
elemento e em ordem fixa.

1. Fluxo de bytes: ``SHAKE-256("irisauth/biohash/matrix/v1" || 0x00 || dim em
   uint32 big-endian || token)``, lido em palavras de 8 bytes big-endian. A
   palavra de índice ``i*dim + j`` gera o elemento (i, j); logo as primeiras
   linhas não dependem de ``n_bits`` (um template de 64 bits é o prefixo do de
   128 bits emitido com o mesmo token).
2. Uniforme: dos 64 bits ficam os 52 mais significativos, ``k``; define-se o
   inteiro ímpar ``J = 2k + 1 - 2^52`` e ``u - 1/2 = J / 2^53`` (exato em
   binary64, nunca zero; ``u`` está em (0, 1)).
3. Gaussiana: inversa da distribuição normal padrão pelo algoritmo AS241
   (Wichura, 1988; PPND16, erro relativo ~1e-16), avaliado pela regra de Horner.
   O logaritmo natural usado nas caudas é calculado por ``frexp`` (exato) e pela
   série de ``2*atanh(z)`` com número fixo de termos (``_det_log``).
4. Ortonormalização: Gram-Schmidt modificado sobre as LINHAS, na ordem 0, 1, ...,
   aplicado duas vezes (reortogonalização), em float64. Todo produto interno é a
   soma, em árvore binária balanceada de ordem fixa (vizinhos 2k e 2k+1 a cada
   nível, vetor completado com zeros até a potência de 2 seguinte), dos produtos
   elemento a elemento. Não há BLAS nem ``numpy.sum``/``dot`` nesse caminho.

Binarização: ``bit_k = 1`` se ``<q_k, x> > 0`` (limiar 0). O produto interno do
caminho de referência (``biohash``) usa a mesma soma em árvore. As versões em lote
usam BLAS e recalculam pelo caminho de referência toda projeção com módulo
abaixo de ``1e-9 * ||x||`` (o erro de arredondamento do produto interno é da ordem
de ``dim * 1e-16 * ||x||``), de modo que os bits são os mesmos nos dois caminhos.

Formato do template: bits empacotados em bytes, bit 0 no bit mais significativo
do byte 0 (``numpy.packbits``); os bits de preenchimento do último byte são 0.

Referências:
    JIN, A. T. B.; LING, D. N. C.; GOH, A. Biohashing: two factor authentication
    featuring fingerprint data and tokenised random number. Pattern Recognition,
    v. 37, n. 11, 2004.
    WICHURA, M. J. Algorithm AS 241: the percentage points of the normal
    distribution. Applied Statistics, v. 37, n. 3, 1988.
"""
from __future__ import annotations

import hashlib
import secrets
import struct
from typing import Iterable, Sequence

import numpy as np

TOKEN_BYTES = 32
ALGORITHM_ID = "biohash/shake256-as241-mgs2/v1"

_MATRIX_DOMAIN = b"irisauth/biohash/matrix/v1\x00"
_TOKEN_DOMAIN = b"irisauth/biohash/experiment-token/v1\x00"

_TWO_52 = 1 << 52
_TWO_M53 = 2.0 ** -53
_LN2 = 0.6931471805599453
_SQRT_HALF = 0.7071067811865476
# Abaixo deste módulo relativo, o sinal da projeção calculada por BLAS é refeito
# pelo caminho de referência (ver docstring do módulo).
_GUARD = 1e-9
# Norma mínima aceitável de uma linha durante a ortonormalização.
_MIN_ROW_NORM = 1e-6

# Coeficientes do AS241 (PPND16), do termo de maior grau para o de menor grau.
_A = (2.5090809287301226727e+3, 3.3430575583588128105e+4, 6.7265770927008700853e+4,
      4.5921953931549871457e+4, 1.3731693765509461125e+4, 1.9715909503065514427e+3,
      1.3314166789178437745e+2, 3.3871328727963666080e+0)
_B = (5.2264952788528545610e+3, 2.8729085735721942674e+4, 3.9307895800092710610e+4,
      2.1213794301586595867e+4, 5.3941960214247511077e+3, 6.8718700749205790830e+2,
      4.2313330701600911252e+1, 1.0)
_C = (7.74545014278341407640e-4, 2.27238449892691845833e-2, 2.41780725177450611770e-1,
      1.27045825245236838258e+0, 3.64784832476320460504e+0, 5.76949722146069140550e+0,
      4.63033784615654529590e+0, 1.42343711074968357734e+0)
_D = (1.05075007164441684324e-9, 5.47593808499534494600e-4, 1.51986665636164571966e-2,
      1.48103976427480074590e-1, 6.89767334985100004550e-1, 1.67638483018380384940e+0,
      2.05319162663775882187e+0, 1.0)
_E = (2.01033439929228813265e-7, 2.71155556874348757815e-5, 1.24266094738807843860e-3,
      2.65321895265761230930e-2, 2.96560571828504891230e-1, 1.78482653991729133580e+0,
      5.46378491116411436990e+0, 6.65790464350110377720e+0)
_F = (2.04426310338993978564e-15, 1.42151175831644588870e-7, 1.84631831751005468180e-5,
      7.86869131145613259100e-4, 1.48753612908506148525e-2, 1.36929880922735805310e-1,
      5.99832206555887937690e-1, 1.0)
# Série de 2*atanh(z) = 2*z*(1 + w/3 + w^2/5 + ...), w = z^2: coeficientes 1/(2k+1),
# k = 12..0 (|z| <= 0,1716, o termo k = 12 já está abaixo de 1e-19).
_ATANH = tuple(1.0 / (2 * k + 1) for k in range(12, -1, -1))


# ----------------------------------------------------------------------------
# Tokens
# ----------------------------------------------------------------------------

def generate_token() -> bytes:
    """Sorteia um token de usuário: 32 bytes do gerador criptográfico do sistema operacional.

    O token é o segundo fator do BioHashing e fica com o usuário; nunca é
    gravado no repositório de templates nem na blockchain.
    """
    return secrets.token_bytes(TOKEN_BYTES)


def derive_token(seed: int | str | bytes, label: str, context: str = "") -> bytes:
    """Deriva um token reprodutível para EXPERIMENTOS (nunca para usuários reais).

    ``token = SHAKE-256(domínio || seed || 0x00 || label || 0x00 || context)[:32]``.
    Na avaliação do E2 cada classe biométrica recebe o token
    ``derive_token(e2.protection.token_seed, class_id)``; ``context`` distingue
    emissões independentes da mesma classe (reemissão, segunda aplicação).
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, str, bytes)):
        raise ValueError("seed deve ser int, str ou bytes")
    if isinstance(seed, int):
        seed_bytes = str(seed).encode("ascii")
    elif isinstance(seed, str):
        seed_bytes = seed.encode("utf-8")
    else:
        seed_bytes = bytes(seed)
    material = b"\x00".join([seed_bytes, str(label).encode("utf-8"), str(context).encode("utf-8")])
    return hashlib.shake_256(_TOKEN_DOMAIN + material).digest(TOKEN_BYTES)


def _as_token(token) -> bytes:
    if not isinstance(token, (bytes, bytearray, memoryview)):
        raise ValueError("o token deve ser um objeto bytes de 32 bytes")
    token = bytes(token)
    if len(token) != TOKEN_BYTES:
        raise ValueError(f"o token deve ter {TOKEN_BYTES} bytes (recebidos {len(token)})")
    return token


def _check_shape(dim: int, n_bits: int) -> tuple[int, int]:
    dim, n_bits = int(dim), int(n_bits)
    if dim < 1:
        raise ValueError("dim deve ser >= 1")
    if not 1 <= n_bits <= dim:
        raise ValueError(f"n_bits deve estar em [1, dim={dim}] para a projeção ser ortonormal (recebido {n_bits})")
    return dim, n_bits


# ----------------------------------------------------------------------------
# Aritmética determinística
# ----------------------------------------------------------------------------

def _tree_sum(values: np.ndarray) -> np.ndarray:
    """Soma sobre o último eixo em árvore binária balanceada de ordem fixa."""
    n = values.shape[-1]
    size = 1 << max(n - 1, 0).bit_length()
    if size != n:
        padded = np.zeros(values.shape[:-1] + (size,), dtype=np.float64)
        padded[..., :n] = values
        values = padded
    while values.shape[-1] > 1:
        values = values[..., 0::2] + values[..., 1::2]
    return values[..., 0]


def _horner(coefficients: Sequence[float], r: np.ndarray) -> np.ndarray:
    """Polinômio pela regra de Horner; multiplicação e soma são chamadas separadas (sem FMA)."""
    acc = np.full(r.shape, coefficients[0], dtype=np.float64)
    for c in coefficients[1:]:
        acc *= r
        acc += c
    return acc


def _det_log(t: np.ndarray) -> np.ndarray:
    """Logaritmo natural de ``t > 0`` só com operações básicas IEEE 754 (reprodutível bit a bit).

    ``t = m * 2^e`` com ``m`` em [sqrt(1/2), sqrt(2))`` e ``ln t = e*ln2 + 2*atanh((m-1)/(m+1))``.
    A precisão é de poucos ulps; o que importa aqui é ser idêntico em toda plataforma.
    """
    m, e = np.frexp(t)
    low = m < _SQRT_HALF
    m = np.where(low, m * 2.0, m)
    e = e - low
    z = (m - 1.0) / (m + 1.0)
    series = _horner(_ATANH, z * z)
    return e * _LN2 + 2.0 * (z * series)


def _normal_from_integers(j: np.ndarray) -> np.ndarray:
    """Quantil normal padrão de ``u = 1/2 + J/2^53`` (AS241), com ``J`` inteiro ímpar em (-2^52, 2^52)."""
    j = np.asarray(j, dtype=np.int64)
    q = j.astype(np.float64) * _TWO_M53
    out = np.empty(q.shape, dtype=np.float64)

    central = np.abs(q) <= 0.425
    qc = q[central]
    r = 0.180625 - qc * qc
    out[central] = (qc * _horner(_A, r)) / _horner(_B, r)

    tail = ~central
    if tail.any():
        jt = j[tail]
        # p = min(u, 1 - u) = (2^52 - |J|) / 2^53, exato e sempre > 0.
        p = (_TWO_52 - np.abs(jt)).astype(np.float64) * _TWO_M53
        r = np.sqrt(-_det_log(p))
        x = np.empty(r.shape, dtype=np.float64)
        near = r <= 5.0
        rn = r[near] - 1.6
        x[near] = _horner(_C, rn) / _horner(_D, rn)
        far = ~near
        if far.any():
            rf = r[far] - 5.0
            x[far] = _horner(_E, rf) / _horner(_F, rf)
        out[tail] = np.where(jt < 0, -x, x)
    return out


def _stream_integers(token: bytes, dim: int, n_rows: int) -> np.ndarray:
    """Inteiros ímpares ``J`` (n_rows, dim) extraídos do fluxo SHAKE-256 do token."""
    raw = hashlib.shake_256(_MATRIX_DOMAIN + struct.pack(">I", dim) + token).digest(8 * n_rows * dim)
    words = np.frombuffer(raw, dtype=">u8").astype(np.uint64)
    k = (words >> np.uint64(12)).astype(np.int64)
    return (2 * k + 1 - _TWO_52).reshape(n_rows, dim)


def _mgs_pass(v: np.ndarray) -> None:
    """Uma passada de Gram-Schmidt modificado sobre as linhas de ``v`` (K, n, dim), no lugar."""
    n = v.shape[1]
    for j in range(n):
        row = v[:, j, :]
        norm = np.sqrt(_tree_sum(row * row))
        if not np.all(norm > _MIN_ROW_NORM):
            raise ValueError("linhas linearmente dependentes ao ortonormalizar a projeção; gere outro token")
        q = row / norm[:, None]
        v[:, j, :] = q
        if j + 1 < n:
            rest = v[:, j + 1:, :]
            coef = _tree_sum(rest * q[:, None, :])
            rest -= coef[..., None] * q[:, None, :]


# ----------------------------------------------------------------------------
# Matriz de projeção
# ----------------------------------------------------------------------------

def gaussian_matrix(token: bytes, dim: int, n_rows: int) -> np.ndarray:
    """Matriz (n_rows, dim) de valores N(0, 1) derivada do token (passos 1 a 3 da especificação)."""
    token = _as_token(token)
    dim, n_rows = _check_shape(dim, n_rows)
    return _normal_from_integers(_stream_integers(token, dim, n_rows))


def projection_matrices(
    tokens: Iterable[bytes], dim: int, n_bits: int, chunk: int = 32,
) -> np.ndarray:
    """Matrizes de projeção de vários tokens de uma vez: array float64 (G, n_bits, dim).

    Cada matriz é idêntica, bit a bit, à de ``projection_matrix`` para o mesmo
    token (as operações são elemento a elemento). ``chunk`` limita a memória
    temporária (``chunk * n_bits * dim * 8`` bytes por array intermediário).
    """
    tokens = [_as_token(t) for t in tokens]
    dim, n_bits = _check_shape(dim, n_bits)
    out = np.empty((len(tokens), n_bits, dim), dtype=np.float64)
    chunk = max(1, int(chunk))
    for start in range(0, len(tokens), chunk):
        block = tokens[start:start + chunk]
        integers = np.stack([_stream_integers(t, dim, n_bits) for t in block])
        v = _normal_from_integers(integers)
        _mgs_pass(v)
        _mgs_pass(v)
        out[start:start + len(block)] = v
    return out


def projection_matrix(token: bytes, dim: int, n_bits: int) -> np.ndarray:
    """Matriz de projeção (n_bits, dim), float64, de linhas ortonormais, derivada do token.

    Determinística e independente de plataforma (ver a especificação no docstring
    do módulo). ``n_bits <= dim``.
    """
    return projection_matrices([token], dim, n_bits)[0]


# ----------------------------------------------------------------------------
# BioHash
# ----------------------------------------------------------------------------

def _as_embeddings(embeddings) -> np.ndarray:
    array = np.asarray(embeddings, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("embeddings deve ser uma matriz (N, dim)")
    return array


def _check_embeddings(array: np.ndarray) -> np.ndarray:
    """Valida embeddings (finitos e não nulos) e devolve as normas."""
    if not np.isfinite(array).all():
        raise ValueError("embedding com valores não finitos (NaN ou infinito)")
    norms = np.sqrt(np.einsum("ij,ij->i", array, array))
    if not np.all(norms > 0):
        raise ValueError("embedding nulo: não é possível gerar o template")
    return norms


def project_bits(embeddings: np.ndarray, matrix: np.ndarray, norms: np.ndarray | None = None) -> np.ndarray:
    """Binariza ``embeddings @ matrix.T`` (caminho rápido, BLAS + guarda de sinal).

    Args:
        embeddings: float64 (N, dim), linhas finitas e não nulas.
        matrix: (n_bits, dim), de ``projection_matrix``.
        norms: normas das linhas de ``embeddings`` (calculadas se omitidas).

    Returns:
        bool (N, n_bits), igual ao do caminho de referência usado por ``biohash``.
    """
    if norms is None:
        norms = np.sqrt(np.einsum("ij,ij->i", embeddings, embeddings))
    # O BLAS do macOS (Accelerate) levanta sinalizadores espúrios de ponto flutuante
    # em matmul; as entradas já foram validadas e o resultado é conferido abaixo.
    with np.errstate(all="ignore"):
        projection = embeddings @ matrix.T
    if not np.isfinite(projection).all():
        raise ValueError("projeção não finita: embeddings ou matriz inválidos")
    bits = projection > 0
    doubtful = np.abs(projection) <= _GUARD * norms[:, None]
    if doubtful.any():
        rows, cols = np.nonzero(doubtful)
        bits[rows, cols] = _tree_sum(matrix[cols] * embeddings[rows]) > 0
    return bits


def biohash(embedding, token: bytes, n_bits: int) -> np.ndarray:
    """BioHash de um embedding: array uint8 (n_bits,) de zeros e uns.

    Caminho de referência: matriz determinística e produto interno em árvore de
    ordem fixa, de modo que o mesmo (embedding, token, n_bits) produz exatamente
    os mesmos bits em qualquer máquina.
    """
    x = np.asarray(embedding, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("embedding deve ser um vetor (dim,)")
    _check_embeddings(x[None, :])
    matrix = projection_matrix(token, x.shape[0], n_bits)
    return (_tree_sum(matrix * x[None, :]) > 0).astype(np.uint8)


def biohash_bytes(embedding, token: bytes, n_bits: int) -> bytes:
    """BioHash empacotado em bytes (formato do template protegido)."""
    return bits_to_bytes(biohash(embedding, token, n_bits))


def biohash_batch(embeddings, token: bytes, n_bits: int) -> np.ndarray:
    """BioHash de vários embeddings com o MESMO token: uint8 (N, n_bits)."""
    array = _as_embeddings(embeddings)
    norms = _check_embeddings(array)
    matrix = projection_matrix(token, array.shape[1], n_bits)
    return project_bits(array, matrix, norms).astype(np.uint8)


def biohash_by_class(embeddings, class_index, matrices: np.ndarray) -> np.ndarray:
    """BioHash em que cada embedding usa a matriz da sua classe: uint8 (N, n_bits).

    Args:
        embeddings: (N, dim).
        class_index: (N,) inteiro, índice da classe de cada linha em ``matrices``.
        matrices: (G, n_bits, dim), de ``projection_matrices``.
    """
    array = _as_embeddings(embeddings)
    norms = _check_embeddings(array)
    class_index = np.asarray(class_index, dtype=np.int64)
    matrices = np.asarray(matrices, dtype=np.float64)
    if class_index.shape != (array.shape[0],):
        raise ValueError("class_index deve ter uma entrada por embedding")
    if matrices.ndim != 3 or matrices.shape[2] != array.shape[1]:
        raise ValueError("matrices deve ter formato (G, n_bits, dim) com dim igual à dos embeddings")
    if class_index.size and (class_index.min() < 0 or class_index.max() >= matrices.shape[0]):
        raise ValueError("class_index fora do intervalo de matrices")
    bits = np.zeros((array.shape[0], matrices.shape[1]), dtype=np.uint8)
    order = np.argsort(class_index, kind="stable")
    bounds = np.flatnonzero(np.diff(class_index[order])) + 1
    for rows in np.split(order, bounds):
        if rows.size:
            bits[rows] = project_bits(array[rows], matrices[class_index[rows[0]]], norms[rows])
    return bits


# ----------------------------------------------------------------------------
# Empacotamento e distância de Hamming
# ----------------------------------------------------------------------------

def template_nbytes(n_bits: int) -> int:
    """Tamanho do template empacotado, em bytes: ``ceil(n_bits / 8)``."""
    n_bits = int(n_bits)
    if n_bits < 1:
        raise ValueError("n_bits deve ser >= 1")
    return (n_bits + 7) // 8


def _as_bits(bits) -> np.ndarray:
    array = np.asarray(bits)
    if array.dtype != np.bool_ and not np.isin(array, (0, 1)).all():
        raise ValueError("o array de bits deve conter apenas 0 e 1")
    return array.astype(np.uint8)


def pack_bits(bits) -> np.ndarray:
    """Empacota bits (..., n_bits) em uint8 (..., ceil(n_bits/8)); bit 0 no bit mais significativo."""
    return np.packbits(_as_bits(bits), axis=-1)


def unpack_bits(packed, n_bits: int) -> np.ndarray:
    """Inverso de ``pack_bits``: uint8 (..., n_bits) de zeros e uns."""
    array = np.asarray(packed, dtype=np.uint8)
    if array.shape[-1] != template_nbytes(n_bits):
        raise ValueError(
            f"template com {array.shape[-1]} bytes; esperado {template_nbytes(n_bits)} para {n_bits} bits"
        )
    return np.unpackbits(array, axis=-1, count=int(n_bits))


def bits_to_bytes(bits) -> bytes:
    """Template (n_bits,) -> bytes empacotados."""
    array = _as_bits(bits)
    if array.ndim != 1:
        raise ValueError("bits deve ser um vetor (n_bits,)")
    return np.packbits(array).tobytes()


def bytes_to_bits(data: bytes, n_bits: int) -> np.ndarray:
    """Bytes empacotados -> template uint8 (n_bits,); recusa tamanho ou preenchimento inválidos."""
    data = bytes(data)
    bits = unpack_bits(np.frombuffer(data, dtype=np.uint8), n_bits)
    if np.packbits(bits).tobytes() != data:
        raise ValueError("bits de preenchimento não nulos no template")
    return bits


def hamming_distance(a, b) -> np.ndarray:
    """Distância de Hamming entre arrays de bits (..., n_bits) de mesmo formato (inteiro por linha)."""
    a, b = _as_bits(a), _as_bits(b)
    if a.shape != b.shape:
        raise ValueError("os templates devem ter o mesmo formato")
    return np.count_nonzero(a != b, axis=-1)


def hamming_similarity(a, b) -> np.ndarray:
    """Similaridade ``1 - distância de Hamming normalizada`` (maior = mais provável a mesma íris)."""
    a, b = _as_bits(a), _as_bits(b)
    return 1.0 - hamming_distance(a, b) / a.shape[-1]


def template_similarity(a: bytes, b: bytes, n_bits: int) -> float:
    """Similaridade entre dois templates EMPACOTADOS (bytes): ``1 - HD / n_bits``.

    É a comparação usada na verificação do MVP (template decifrado x BioHash da
    amostra). Recusa tamanhos incompatíveis com ``n_bits`` e bits de
    preenchimento não nulos.
    """
    size = template_nbytes(n_bits)
    a, b = bytes(a), bytes(b)
    if len(a) != size or len(b) != size:
        raise ValueError(f"templates devem ter {size} bytes para {int(n_bits)} bits")
    value_a, value_b = int.from_bytes(a, "big"), int.from_bytes(b, "big")
    padding = (1 << (8 * size - int(n_bits))) - 1
    if (value_a | value_b) & padding:
        raise ValueError("bits de preenchimento não nulos no template")
    return 1.0 - (value_a ^ value_b).bit_count() / int(n_bits)


def _popcount(words: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(words)
    as_bytes = words.view(np.uint8).reshape(words.shape + (words.dtype.itemsize,))
    table = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint8)
    return table[as_bytes].sum(axis=-1)


def bits_to_words(bits: np.ndarray) -> np.ndarray:
    """Bits (N, n_bits) -> palavras uint64 (N, W) para contagem rápida de diferenças."""
    packed = np.packbits(np.asarray(bits, dtype=np.uint8), axis=1)
    pad = (-packed.shape[1]) % 8
    if pad:
        packed = np.concatenate([packed, np.zeros((packed.shape[0], pad), dtype=np.uint8)], axis=1)
    return np.ascontiguousarray(packed).view(np.uint64)


def pair_similarity(
    words_a: np.ndarray, words_b: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray,
    n_bits: int, chunk: int = 1 << 20,
) -> np.ndarray:
    """Similaridade de Hamming de pares ``(words_a[idx_a[i]], words_b[idx_b[i]])``: float32 (P,).

    ``words_*`` vêm de ``bits_to_words``; os pares são processados em blocos para
    limitar a memória.
    """
    n_pairs = len(idx_a)
    out = np.empty(n_pairs, dtype=np.float32)
    for start in range(0, n_pairs, chunk):
        stop = min(start + chunk, n_pairs)
        diff = words_a[idx_a[start:stop]] ^ words_b[idx_b[start:stop]]
        distance = _popcount(diff).sum(axis=1, dtype=np.int64)
        out[start:stop] = 1.0 - distance / float(n_bits)
    return out
