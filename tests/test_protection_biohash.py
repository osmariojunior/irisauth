"""Testes do BioHashing: matriz de projeção determinística, binarização e empacotamento."""
from __future__ import annotations

import hashlib
import math
import os
import struct
import subprocess
import sys

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtri

from irisauth.protection import biohash as bh

TOKEN = bytes(range(32))
# Respostas conhecidas (calculadas em macOS arm64, numpy 2.1.3). Como a
# especificação só usa operações básicas IEEE 754, qualquer máquina deve
# reproduzi-las; uma falha aqui significa que templates já emitidos deixariam
# de ser regenerados.
MATRIX_SHA256 = {
    (128, 128): "0b043c3349db38e3f32c8dddfcc6272b2471deae19ab732a357095eb5ee3412a",
    (128, 64): "196f60e185e23a728f3fcccb04c484c88d9bd0f5e6253f6bf8336728f541abde",
    (24, 24): "7a571700f07467b688f9c14f393799a98f87d18637ae596583eb1fd36f6f567e",
    (512, 128): "bfac63186889ff1511f2c15e94f2b54dc99c63f91f87c89515fab0689c25c9c0",
}
TEMPLATE_128 = "1fa6ba06e719a254e599ff953e3a0395"
TEMPLATE_100 = "1fa6ba06e719a254e599ff9530"
TEMPLATE_24 = "5be10f"
GAUSSIAN_FIRST = ["0x1.2c05223e50cfep+0", "-0x1.53e5d09d3a3e7p+0", "0x1.bc8eccd5add07p-1"]


def fixed_embedding(dim: int = 128) -> np.ndarray:
    """Embedding fixo com valores exatamente representáveis (não depende de gerador algum)."""
    return np.array([((i * 37 + 11) % 101 - 50) / 64.0 for i in range(dim)])


def matrix_digest(matrix: np.ndarray) -> str:
    return hashlib.sha256(matrix.astype(">f8").tobytes()).hexdigest()


def unit_rows(rng, n, dim):
    x = rng.standard_normal((n, dim))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# Implementação independente da especificação, em Python puro (escalares)
# ----------------------------------------------------------------------------

def _py_tree_sum(values):
    size = 1
    while size < len(values):
        size *= 2
    values = list(values) + [0.0] * (size - len(values))
    while len(values) > 1:
        values = [values[i] + values[i + 1] for i in range(0, len(values), 2)]
    return values[0]


def _py_horner(coefficients, r):
    acc = coefficients[0]
    for c in coefficients[1:]:
        acc = acc * r
        acc = acc + c
    return acc


def _py_log(t):
    m, e = math.frexp(t)
    if m < 0.7071067811865476:
        m, e = m * 2.0, e - 1
    z = (m - 1.0) / (m + 1.0)
    series = _py_horner([1.0 / (2 * k + 1) for k in range(12, -1, -1)], z * z)
    return e * 0.6931471805599453 + 2.0 * (z * series)


def _py_normal(j):
    q = j * 2.0 ** -53
    if abs(q) <= 0.425:
        r = 0.180625 - q * q
        return (q * _py_horner(bh._A, r)) / _py_horner(bh._B, r)
    p = ((1 << 52) - abs(j)) * 2.0 ** -53
    r = math.sqrt(-_py_log(p))
    if r <= 5.0:
        r = r - 1.6
        x = _py_horner(bh._C, r) / _py_horner(bh._D, r)
    else:
        r = r - 5.0
        x = _py_horner(bh._E, r) / _py_horner(bh._F, r)
    return -x if j < 0 else x


def py_projection_matrix(token: bytes, dim: int, n_bits: int) -> list[list[float]]:
    raw = hashlib.shake_256(b"irisauth/biohash/matrix/v1\x00" + struct.pack(">I", dim) + token).digest(
        8 * n_bits * dim
    )
    rows = []
    for i in range(n_bits):
        row = []
        for j in range(dim):
            (word,) = struct.unpack_from(">Q", raw, 8 * (i * dim + j))
            row.append(_py_normal(2 * (word >> 12) + 1 - (1 << 52)))
        rows.append(row)
    for _ in range(2):
        for j in range(n_bits):
            norm = math.sqrt(_py_tree_sum([a * a for a in rows[j]]))
            rows[j] = [a / norm for a in rows[j]]
            for i in range(j + 1, n_bits):
                coef = _py_tree_sum([a * b for a, b in zip(rows[i], rows[j])])
                rows[i] = [a - coef * b for a, b in zip(rows[i], rows[j])]
    return rows


# ----------------------------------------------------------------------------
# Tokens
# ----------------------------------------------------------------------------

def test_generate_token_is_32_random_bytes():
    tokens = {bh.generate_token() for _ in range(50)}
    assert len(tokens) == 50
    assert all(isinstance(t, bytes) and len(t) == bh.TOKEN_BYTES == 32 for t in tokens)


def test_derive_token_is_reproducible_and_separated():
    assert bh.derive_token(20261215, "thousand:000:L").hex() == (
        "9c72e7e8f994cbc4b143754ccf64c6c226595c4ade971d233fb8b2945c6b597c"
    )
    assert bh.derive_token(20261215, "thousand:000:L", "app2").hex() == (
        "180ec712f0e3f72c52260d9d6dc92e70929533800614dcf13344bfc2a6459d38"
    )
    assert bh.derive_token(1, "a") != bh.derive_token(2, "a") != bh.derive_token(1, "b")
    assert bh.derive_token(1, "a") == bh.derive_token("1", "a") == bh.derive_token(b"1", "a")
    with pytest.raises(ValueError):
        bh.derive_token(1.5, "a")


@pytest.mark.parametrize("bad", [b"", b"x" * 31, b"x" * 33, "a" * 32, None, 123])
def test_invalid_token_rejected(bad):
    with pytest.raises(ValueError):
        bh.projection_matrix(bad, 16, 8)


# ----------------------------------------------------------------------------
# Gaussiana determinística
# ----------------------------------------------------------------------------

def test_deterministic_log_matches_libm():
    rng = np.random.default_rng(0)
    t = np.concatenate([rng.random(200_000) * 0.5, 2.0 ** -rng.integers(1, 54, 2000), [2.0 ** -53, 0.4999999]])
    t = t[t > 0]
    relative = np.abs(bh._det_log(t) - np.log(t)) / np.abs(np.log(t))
    assert relative.max() < 1e-15


def test_normal_quantile_matches_scipy_in_all_branches():
    rng = np.random.default_rng(1)
    k = rng.integers(0, 1 << 52, 300_000, dtype=np.int64)
    extremes = np.array([0, 1, 2, 1000, (1 << 52) - 1, (1 << 52) - 2, (1 << 51), (1 << 51) - 1, 1 << 20], dtype=np.int64)
    k = np.concatenate([k, extremes])
    j = 2 * k + 1 - (1 << 52)
    values = bh._normal_from_integers(j)
    u = 0.5 + j.astype(np.float64) * 2.0 ** -53
    expected = ndtri(u)
    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-13)
    # A cauda distante (r > 5, p < 1,4e-11) foi exercitada pelos extremos.
    assert values.min() < -8.0 and values.max() > 8.0
    # Antissimetria exata: u e 1-u dão valores opostos.
    np.testing.assert_array_equal(bh._normal_from_integers(-j), -values)


def test_gaussian_matrix_is_standard_normal():
    g = bh.gaussian_matrix(TOKEN, 256, 256).ravel()
    assert [float(v).hex() for v in bh.gaussian_matrix(TOKEN, 128, 2)[0, :3]] == GAUSSIAN_FIRST
    assert abs(g.mean()) < 0.02 and abs(g.std() - 1.0) < 0.02
    assert stats.kstest(g, "norm").pvalue > 0.01


# ----------------------------------------------------------------------------
# Matriz de projeção
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("dim,n_bits", [(128, 128), (128, 64), (128, 1), (512, 128), (24, 24), (100, 37)])
def test_projection_rows_are_orthonormal(dim, n_bits):
    for seed in range(4):
        q = bh.projection_matrix(bh.derive_token(seed, "orth"), dim, n_bits)
        assert q.shape == (n_bits, dim) and q.dtype == np.float64
        gram = np.einsum("id,jd->ij", q, q)
        assert np.abs(gram - np.eye(n_bits)).max() < 1e-13


@pytest.mark.parametrize("shape", sorted(MATRIX_SHA256))
def test_projection_matrix_known_answer(shape):
    assert matrix_digest(bh.projection_matrix(TOKEN, *shape)) == MATRIX_SHA256[shape]


@pytest.mark.parametrize("dim,n_bits", [(24, 24), (128, 6), (13, 5)])
def test_projection_matrix_matches_pure_python_reference(dim, n_bits):
    expected = np.array(py_projection_matrix(TOKEN, dim, n_bits))
    np.testing.assert_array_equal(bh.projection_matrix(TOKEN, dim, n_bits), expected)


def test_projection_prefix_property_and_batch_equivalence():
    tokens = [bh.derive_token(7, str(i)) for i in range(5)]
    full = bh.projection_matrices(tokens, 64, 64, chunk=2)
    for i, token in enumerate(tokens):
        single = bh.projection_matrix(token, 64, 64)
        np.testing.assert_array_equal(full[i], single)
        np.testing.assert_array_equal(bh.projection_matrix(token, 64, 20), single[:20])
    # dim entra na derivação: matrizes de dimensões diferentes não são prefixo uma da outra.
    assert not np.array_equal(bh.projection_matrix(tokens[0], 65, 4)[:, :64], full[0][:4])


def test_projection_shape_validation():
    with pytest.raises(ValueError):
        bh.projection_matrix(TOKEN, 16, 17)
    with pytest.raises(ValueError):
        bh.projection_matrix(TOKEN, 16, 0)
    with pytest.raises(ValueError):
        bh.projection_matrix(TOKEN, 0, 0)


_SUBPROCESS_CODE = """
import hashlib, numpy as np
from irisauth.protection import biohash as bh
token = bytes(range(32))
x = np.array([((i * 37 + 11) % 101 - 50) / 64.0 for i in range(128)])
q = bh.projection_matrix(token, 128, 128)
print(hashlib.sha256(q.astype('>f8').tobytes()).hexdigest())
print(bh.biohash_bytes(x, token, 128).hex())
print(bh.pack_bits(bh.biohash_batch(x[None, :], token, 128))[0].tobytes().hex())
"""


@pytest.mark.parametrize("extra_env", [
    {},
    {"PYTHONHASHSEED": "12345", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
])
def test_determinism_across_processes(extra_env):
    env = dict(os.environ, **extra_env)
    result = subprocess.run([sys.executable, "-c", _SUBPROCESS_CODE], capture_output=True, text=True, env=env, check=True)
    digest, template, batch_template = result.stdout.split()
    assert digest == matrix_digest(bh.projection_matrix(TOKEN, 128, 128)) == MATRIX_SHA256[(128, 128)]
    assert template == bh.biohash_bytes(fixed_embedding(), TOKEN, 128).hex() == TEMPLATE_128
    assert batch_template == TEMPLATE_128


# ----------------------------------------------------------------------------
# BioHash
# ----------------------------------------------------------------------------

def test_biohash_known_answers_and_format():
    x = fixed_embedding()
    bits = bh.biohash(x, TOKEN, 128)
    assert bits.dtype == np.uint8 and bits.shape == (128,) and set(np.unique(bits)) <= {0, 1}
    assert bh.biohash_bytes(x, TOKEN, 128).hex() == TEMPLATE_128
    assert bh.biohash_bytes(x, TOKEN, 100).hex() == TEMPLATE_100
    assert bh.biohash_bytes(x[:24], TOKEN, 24).hex() == TEMPLATE_24
    # float32 (formato dos embeddings do sistema A) e mudança de escala não alteram o template.
    x32 = x.astype(np.float32)
    np.testing.assert_array_equal(bh.biohash(x32, TOKEN, 128), bh.biohash(x32.astype(np.float64), TOKEN, 128))
    np.testing.assert_array_equal(bh.biohash(4.0 * x, TOKEN, 128), bits)
    np.testing.assert_array_equal(bh.biohash(-x, TOKEN, 128), 1 - bits)


def test_biohash_rejects_invalid_embeddings():
    with pytest.raises(ValueError):
        bh.biohash(np.zeros(16), TOKEN, 8)
    with pytest.raises(ValueError):
        bh.biohash(np.array([1.0, np.nan] * 8), TOKEN, 8)
    with pytest.raises(ValueError):
        bh.biohash(np.ones((2, 16)), TOKEN, 8)
    with pytest.raises(ValueError):
        bh.biohash(np.ones(16), TOKEN, 32)
    with pytest.raises(ValueError):
        bh.biohash_batch(np.ones(16), TOKEN, 8)
    with pytest.raises(ValueError):
        bh.biohash_batch(np.array([[1.0] * 16, [np.inf] * 16]), TOKEN, 8)


def test_batch_equals_single_reference_path():
    rng = np.random.default_rng(3)
    for dim, n_bits in [(128, 128), (64, 40), (33, 9)]:
        token = bh.derive_token(dim, "batch")
        x = unit_rows(rng, 200, dim).astype(np.float32)
        batch = bh.biohash_batch(x, token, n_bits)
        assert batch.shape == (200, n_bits) and batch.dtype == np.uint8
        for i in range(0, 200, 7):
            np.testing.assert_array_equal(batch[i], bh.biohash(x[i], token, n_bits))


def test_batch_sign_guard_on_near_zero_projections():
    """Embeddings iguais às próprias linhas da matriz têm projeções ~1e-17 nas demais linhas.

    Nesses casos o sinal calculado por BLAS não é confiável; o caminho em lote
    deve refazer a conta pelo caminho de referência e dar exatamente os mesmos bits.
    """
    token = bh.derive_token(5, "guard")
    q = bh.projection_matrix(token, 64, 64)
    with np.errstate(all="ignore"):
        near_zero = np.abs(q @ q.T) < 1e-12
    assert near_zero.sum() >= 64 * 63  # a guarda é de fato acionada
    batch = bh.biohash_batch(q, token, 64)
    for i in range(64):
        np.testing.assert_array_equal(batch[i], bh.biohash(q[i], token, 64))
    assert np.all(np.diag(batch) == 1)


def test_biohash_by_class_uses_each_class_token():
    rng = np.random.default_rng(4)
    x = unit_rows(rng, 30, 32)
    classes = rng.integers(0, 4, 30)
    tokens = [bh.derive_token(9, str(c)) for c in range(4)]
    matrices = bh.projection_matrices(tokens, 32, 20)
    bits = bh.biohash_by_class(x, classes, matrices)
    for i in range(30):
        np.testing.assert_array_equal(bits[i], bh.biohash(x[i], tokens[classes[i]], 20))
    with pytest.raises(ValueError):
        bh.biohash_by_class(x, classes + 4, matrices)


def test_different_tokens_give_about_half_different_bits():
    x = unit_rows(np.random.default_rng(5), 1, 128)[0]
    reference = bh.biohash(x, bh.derive_token(0, "ref"), 128)
    fractions = np.array([
        np.mean(reference != bh.biohash(x, bh.derive_token(0, f"other{i}"), 128)) for i in range(200)
    ])
    assert 0.48 < fractions.mean() < 0.52
    assert fractions.min() > 0.30 and fractions.max() < 0.70


def test_shared_token_hamming_tracks_cosine():
    """Com o mesmo token, a similaridade de Hamming é função monótona do cosseno (E[HD/n] = ângulo/pi)."""
    rng = np.random.default_rng(6)
    dim = n_bits = 128
    angles = np.linspace(0.05, math.pi - 0.05, 80)
    cosine, similarity = [], []
    for trial, angle in enumerate(angles):
        x = unit_rows(rng, 1, dim)[0]
        u = rng.standard_normal(dim)
        u -= (u @ x) * x
        u /= np.linalg.norm(u)
        y = math.cos(angle) * x + math.sin(angle) * u
        token = bh.derive_token(6, f"shared{trial % 5}")
        cosine.append(float(x @ y))
        similarity.append(float(bh.hamming_similarity(bh.biohash(x, token, n_bits), bh.biohash(y, token, n_bits))))
    cosine, similarity = np.array(cosine), np.array(similarity)
    assert stats.spearmanr(cosine, similarity).statistic > 0.97
    expected = 1.0 - angles / math.pi
    assert np.abs(similarity - expected).mean() < 0.04
    assert np.abs(similarity - expected).max() < 0.15


def test_revocation_new_token_does_not_match_old_template():
    rng = np.random.default_rng(7)
    n_bits = 128
    person = unit_rows(rng, 1, 128)[0]

    def sample():
        noisy = person + 0.02 * rng.standard_normal(128)
        return noisy / np.linalg.norm(noisy)

    old_token, new_token = bh.derive_token(7, "user"), bh.derive_token(7, "user", "reissue1")
    old_template = bh.biohash(sample(), old_token, n_bits)
    new_template = bh.biohash(sample(), new_token, n_bits)
    threshold = 0.75
    # Antes da revogação: a mesma pessoa, com o token antigo, é aceita.
    assert bh.hamming_similarity(old_template, bh.biohash(sample(), old_token, n_bits)) > threshold
    # Depois da reemissão: o novo template aceita a mesma pessoa com o novo token...
    assert bh.hamming_similarity(new_template, bh.biohash(sample(), new_token, n_bits)) > threshold
    # ...e nem o template antigo nem o token antigo servem mais.
    assert bh.hamming_similarity(new_template, old_template) < 0.65
    assert bh.hamming_similarity(new_template, bh.biohash(sample(), old_token, n_bits)) < 0.65
    assert bh.hamming_similarity(old_template, bh.biohash(sample(), new_token, n_bits)) < 0.65


# ----------------------------------------------------------------------------
# Empacotamento e Hamming
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("n_bits,expected", [(1, 1), (8, 1), (9, 2), (100, 13), (128, 16), (256, 32)])
def test_template_nbytes(n_bits, expected):
    assert bh.template_nbytes(n_bits) == expected
    rng = np.random.default_rng(n_bits)
    bits = rng.integers(0, 2, (5, n_bits)).astype(np.uint8)
    packed = bh.pack_bits(bits)
    assert packed.shape == (5, expected) and packed.dtype == np.uint8
    np.testing.assert_array_equal(bh.unpack_bits(packed, n_bits), bits)
    data = bh.bits_to_bytes(bits[0])
    assert isinstance(data, bytes) and len(data) == expected
    np.testing.assert_array_equal(bh.bytes_to_bits(data, n_bits), bits[0])


def test_packing_validation():
    with pytest.raises(ValueError):
        bh.template_nbytes(0)
    with pytest.raises(ValueError):
        bh.pack_bits(np.array([0, 1, 2]))
    with pytest.raises(ValueError):
        bh.unpack_bits(np.zeros(3, dtype=np.uint8), 128)
    with pytest.raises(ValueError):
        bh.bytes_to_bits(b"\xff\xff", 12)  # bits de preenchimento não nulos
    assert bh.pack_bits(np.array([1, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.uint8)).tolist() == [0x80, 0x80]


def test_hamming_functions_agree():
    rng = np.random.default_rng(8)
    for n_bits in (24, 100, 128, 200):
        a = rng.integers(0, 2, (50, n_bits)).astype(np.uint8)
        b = rng.integers(0, 2, (50, n_bits)).astype(np.uint8)
        distance = bh.hamming_distance(a, b)
        np.testing.assert_array_equal(distance, (a != b).sum(axis=1))
        np.testing.assert_allclose(bh.hamming_similarity(a, b), 1.0 - distance / n_bits)
        assert bh.template_similarity(bh.bits_to_bytes(a[0]), bh.bits_to_bytes(b[0]), n_bits) == pytest.approx(
            1.0 - distance[0] / n_bits
        )
        words_a, words_b = bh.bits_to_words(a), bh.bits_to_words(b)
        idx_a, idx_b = rng.integers(0, 50, 500), rng.integers(0, 50, 500)
        fast = bh.pair_similarity(words_a, words_b, idx_a, idx_b, n_bits, chunk=64)
        slow = 1.0 - (a[idx_a] != b[idx_b]).sum(axis=1) / n_bits
        assert fast.dtype == np.float32
        np.testing.assert_array_equal(fast, slow.astype(np.float32))
    assert bh.hamming_similarity(a[0], a[0]) == 1.0
    with pytest.raises(ValueError):
        bh.hamming_distance(a[0], b[0][:-1])
    with pytest.raises(ValueError):
        bh.template_similarity(bytes(16), bytes(15), 128)
    with pytest.raises(ValueError):
        bh.template_similarity(b"\xff\xff", b"\xff\xf0", 12)  # preenchimento não nulo
    assert bh.template_similarity(b"\xff\xf0", b"\x00\x00", 12) == 0.0
    assert bh.template_similarity(b"\xff\xf0", b"\xff\xe0", 12) == pytest.approx(11 / 12)
