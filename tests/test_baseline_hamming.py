"""Casador do sistema B (irisauth.baseline.hamming).

Duas camadas de verificação:

1. contra uma transcrição ingênua (arrays bool + ``np.roll``) do algoritmo de
   ``iris/nodes/matcher/utils.py::hamming_distance`` do open-iris 1.11.2, que roda
   sempre (só numpy);
2. contra o casador OFICIAL (``iris.HammingDistanceMatcher``) executado dentro de
   ``.venv-openiris``, com templates aleatórios (inclui casos-limite) e com
   templates REAIS (imagem de exemplo do open-iris e imagens sintéticas de
   fumaça). Esses testes são pulados se ``.venv-openiris`` não existir.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from irisauth.baseline import hamming
from irisauth.baseline.hamming import MatcherParams

SHAPE = (16, 256, 2, 2)  # (linhas, colunas, wavelets, real/imag) do open-iris 1.11.2
TOLERANCE = 1e-6


# ----------------------------------------------------------------------------
# Transcrição ingênua do algoritmo oficial (referência independente da vetorização)
# ----------------------------------------------------------------------------

def _normalized_hd(irisbitcount, maskbitcount, norm_mean, norm_gradient):
    with np.errstate(divide="ignore", invalid="ignore"):
        value = norm_mean - (norm_mean - irisbitcount / maskbitcount) * (norm_gradient * maskbitcount + 0.5)
    return max(0, value)  # max(0, nan) == 0, como no código oficial


def naive_distance(iris_p, mask_p, iris_g, mask_g, params: MatcherParams) -> float:
    """Distância de um par; entradas bool (linhas, colunas, wavelets, 2)."""
    n_wavelets = iris_p.shape[2]
    probe_codes = [iris_p[:, :, i, :] for i in range(n_wavelets)]
    probe_masks = [mask_p[:, :, i, :] for i in range(n_wavelets)]
    gallery_codes = [iris_g[:, :, i, :] for i in range(n_wavelets)]
    gallery_masks = [mask_g[:, :, i, :] for i in range(n_wavelets)]
    half = iris_p.shape[1] // 2
    best = 1
    for shift in [0] + [y for x in range(1, params.rotation_shift + 1) for y in (-x, x)]:
        irisbits = [np.roll(p, shift, axis=1) != g for p, g in zip(probe_codes, gallery_codes)]
        maskbits = [np.roll(p, shift, axis=1) & g for p, g in zip(probe_masks, gallery_masks)]
        iris_count = [np.sum(x & y, axis=0) for x, y in zip(irisbits, maskbits)]
        mask_count = [np.sum(y, axis=0) for y in maskbits]
        if params.separate_half_matching:
            total_iris = np.sum([[np.sum(x[half:, ...]) * 2, np.sum(x[:half, ...]) * 2] for x in iris_count], axis=0)
            total_mask = np.sum([[np.sum(y[half:, ...]) * 2, np.sum(y[:half, ...]) * 2] for y in mask_count], axis=0)
        else:
            total_iris = np.sum(iris_count)
            total_mask = np.sum(mask_count)
        mask_sum = total_mask.sum()
        if mask_sum == 0:
            continue
        if params.normalise:
            dist = _normalized_hd(total_iris.sum(), mask_sum, params.norm_mean, params.norm_gradient)
            if params.separate_half_matching:
                d0 = (_normalized_hd(total_iris[0], total_mask[0], params.norm_mean, params.norm_gradient)
                      if total_mask[0] > 0 else params.norm_mean)
                d1 = (_normalized_hd(total_iris[1], total_mask[1], params.norm_mean, params.norm_gradient)
                      if total_mask[0] > 0 else params.norm_mean)
                dist = np.mean([dist, (d0 * total_mask[0] + d1 * total_mask[1]) / mask_sum])
        else:
            dist = total_iris.sum() / mask_sum
        if dist < best:
            best = dist
    return float(best)


def random_templates(n: int, seed: int, shape=SHAPE) -> tuple[np.ndarray, np.ndarray]:
    """Templates aleatórios com vários perfis de máscara, incluindo os casos-limite do casador."""
    rng = np.random.default_rng(seed)
    iris = rng.random((n,) + shape) < 0.5
    mask = np.zeros((n,) + shape, dtype=bool)
    half = shape[1] // 2
    for i in range(n):
        kind = i % 8
        if kind == 0:
            mask[i] = True                                    # máscara cheia
        elif kind == 1:
            mask[i] = rng.random(shape) < 0.8                 # típica
        elif kind == 2:
            mask[i] = rng.random(shape) < 0.05                # quase vazia
        elif kind == 3:
            mask[i, :, :half] = rng.random(mask[i, :, :half].shape) < 0.7   # só a primeira metade das colunas
        elif kind == 4:
            mask[i, :, half:] = rng.random(mask[i, :, half:].shape) < 0.7   # só a segunda metade
        elif kind == 5:
            pass                                              # máscara toda zero
        elif kind == 6:
            mask[i, : shape[0] // 2] = True                   # metade das linhas (pálpebra)
        else:
            mask[i, :, 20:60] = True                          # faixa estreita de colunas
    # Alguns templates correlacionados (pares "genuínos"): cópia rotacionada com ruído.
    for i in range(8, n, 5):
        source = i - 8
        noise = rng.random(shape) < 0.08
        iris[i] = np.roll(iris[source], int(rng.integers(-12, 13)), axis=1) ^ noise
    return iris, mask


def pack(bits: np.ndarray) -> np.ndarray:
    """Empacota como em codes.npz: np.packbits sobre cada template achatado."""
    return np.packbits(bits.reshape(bits.shape[0], -1), axis=1)


def vectorized(iris, mask, idx_a, idx_b, params=MatcherParams(), **kwargs) -> np.ndarray:
    codes = hamming.pack_bits(iris, mask)
    return hamming.pair_distances(codes, idx_a, idx_b, params, **kwargs)


# ----------------------------------------------------------------------------
# Testes só com numpy
# ----------------------------------------------------------------------------

def test_shift_sequence_matches_official_order():
    assert hamming.shift_sequence(0) == [0]
    assert hamming.shift_sequence(2) == [0, -1, 1, -2, 2]
    assert len(hamming.shift_sequence(15)) == 31


def test_default_params_are_the_openiris_defaults():
    assert MatcherParams().to_dict() == {
        "rotation_shift": 15, "normalise": True, "norm_mean": 0.45, "norm_gradient": 0.00005,
        "separate_half_matching": True,
    }
    with pytest.raises(ValueError):
        MatcherParams.from_mapping({"weights": [1, 2]})
    with pytest.raises(ValueError):
        MatcherParams(rotation_shift=-1)


@pytest.mark.parametrize("params", [
    MatcherParams(),
    MatcherParams(rotation_shift=0),
    MatcherParams(rotation_shift=4, normalise=False),
    MatcherParams(rotation_shift=4, separate_half_matching=False),
    MatcherParams(rotation_shift=3, normalise=False, separate_half_matching=False),
    MatcherParams(rotation_shift=5, norm_mean=0.5, norm_gradient=0.0001),
])
def test_matches_naive_transcription(params):
    iris, mask = random_templates(24, seed=1)
    rng = np.random.default_rng(2)
    idx_a = rng.integers(0, 24, size=120)
    idx_b = rng.integers(0, 24, size=120)
    expected = np.array([naive_distance(iris[a], mask[a], iris[b], mask[b], params) for a, b in zip(idx_a, idx_b)])
    got = vectorized(iris, mask, idx_a, idx_b, params, chunk=32, threads=2)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_edge_cases_of_empty_halves():
    """Metade sem bits válidos: reproduz os ramos especiais do código oficial."""
    iris, mask = random_templates(16, seed=3)
    pairs = [(a, b) for a in range(16) for b in range(16)]
    idx_a, idx_b = (np.array(v) for v in zip(*pairs))
    expected = np.array([naive_distance(iris[a], mask[a], iris[b], mask[b], MatcherParams()) for a, b in pairs])
    got = vectorized(iris, mask, idx_a, idx_b)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
    # Máscara toda zero de um dos lados: nenhum deslocamento é válido e a distância fica em 1.
    zero_mask = [k for k, (a, b) in enumerate(pairs) if a % 8 == 5 or b % 8 == 5]
    assert zero_mask and np.all(got[zero_mask] == 1.0)
    assert np.all((got >= 0.0) & (got <= 1.0))


def test_columns_not_multiple_of_64_bits():
    """Formas com bits por coluna diferentes de 64 (preenchimento com zeros)."""
    for shape in ((8, 16, 1, 2), (5, 12, 3, 2), (20, 8, 2, 2)):
        rng = np.random.default_rng(4)
        iris = rng.random((10,) + shape) < 0.5
        mask = rng.random((10,) + shape) < 0.7
        params = MatcherParams(rotation_shift=3)
        idx_a = rng.integers(0, 10, size=40)
        idx_b = rng.integers(0, 10, size=40)
        expected = np.array([naive_distance(iris[a], mask[a], iris[b], mask[b], params)
                             for a, b in zip(idx_a, idx_b)])
        np.testing.assert_allclose(vectorized(iris, mask, idx_a, idx_b, params), expected, rtol=0, atol=1e-12)


def test_pack_columns_layout():
    """Cada coluna do código ocupa uma palavra; rotacionar colunas = deslocar palavras."""
    bits = np.zeros((1,) + SHAPE, dtype=bool)
    bits[0, 3, 10, 1, 0] = True
    bits[0, 15, 200, 0, 1] = True
    words = hamming.pack_columns(pack(bits), SHAPE)
    assert words.shape == (1, 256) and words.dtype == np.uint64
    assert sorted(np.flatnonzero(words[0]).tolist()) == [10, 200]
    rolled = hamming.pack_columns(pack(np.roll(bits, 7, axis=2)), SHAPE)
    np.testing.assert_array_equal(rolled, np.roll(words, 7, axis=1))
    with pytest.raises(ValueError):
        hamming.pack_bits(np.zeros((1, 4, 5, 1, 2), bool), np.zeros((1, 4, 5, 1, 2), bool))  # colunas ímpares


def test_rotation_compensation():
    """Com máscara cheia, uma rotação de até 15 colunas é totalmente compensada."""
    rng = np.random.default_rng(5)
    base = rng.random(SHAPE) < 0.5
    full = np.ones(SHAPE, dtype=bool)
    shifts = [0, 1, -1, 7, -15, 15, 16, -40]
    iris = np.stack([base] + [np.roll(base, s, axis=1) for s in shifts])
    mask = np.stack([full] * len(iris))
    dist = vectorized(iris, mask, np.arange(1, len(iris)), np.zeros(len(shifts), dtype=int))
    assert np.all(dist[:6] == 0.0)          # |deslocamento| <= 15
    assert np.all(dist[6:] > 0.35)          # fora do alcance: parece impostor
    unrelated = rng.random(SHAPE) < 0.5
    far = vectorized(np.stack([base, unrelated]), np.stack([full, full]), [0], [1])
    assert 0.35 < far[0] < 0.6


def test_chunks_and_threads_do_not_change_results():
    iris, mask = random_templates(40, seed=6)
    rng = np.random.default_rng(7)
    idx_a = rng.integers(0, 40, size=1000)
    idx_b = rng.integers(0, 40, size=1000)
    reference = vectorized(iris, mask, idx_a, idx_b, chunk=1000, threads=1)
    seen = []
    other = vectorized(iris, mask, idx_a, idx_b, chunk=37, threads=4, progress=lambda done, total: seen.append(done))
    np.testing.assert_array_equal(reference, other)
    assert seen[-1] == 1000 and seen == sorted(seen)
    for block in (1, 5, 64):
        np.testing.assert_array_equal(reference, vectorized(iris, mask, idx_a, idx_b, chunk=300, threads=2, block=block))
    codes = hamming.pack_bits(iris, mask)
    direct = hamming.hamming_distances(codes.iris[idx_a], codes.mask[idx_a], codes.iris[idx_b], codes.mask[idx_b],
                                       codes.words_per_column, block=7)
    np.testing.assert_array_equal(reference, direct)
    with pytest.raises(ValueError):
        hamming.pair_distances(codes, idx_a, idx_b, MatcherParams(rotation_shift=1000))


def test_score_pairs_convention_and_nan():
    """Escore = 1 - distância (float32); NaN quando falta template de algum lado."""
    iris, mask = random_templates(12, seed=8)
    ok = np.ones(12, dtype=bool)
    ok[[2, 9]] = False
    rows_a = np.array([0, 1, 2, 3, 4, -1, 9, 6])
    rows_b = np.array([1, 0, 3, 2, 4, 5, 9, 7])
    score = hamming.score_pairs(pack(iris), pack(mask), ok, SHAPE, rows_a, rows_b, chunk=3)
    assert score.dtype == np.float32 and score.shape == (8,)
    expected_nan = np.array([False, False, True, True, False, True, True, False])
    np.testing.assert_array_equal(np.isnan(score), expected_nan)
    for k in np.flatnonzero(~expected_nan):
        d = naive_distance(iris[rows_a[k]], mask[rows_a[k]], iris[rows_b[k]], mask[rows_b[k]], MatcherParams())
        assert abs(float(score[k]) - (1.0 - d)) < 1e-6
    # Tudo inválido: só NaN, sem erro.
    assert np.isnan(hamming.score_pairs(pack(iris), pack(mask), np.zeros(12, bool), SHAPE, rows_a, rows_b)).all()
    assert hamming.score_pairs(pack(iris), pack(mask), ok, SHAPE, np.zeros(0, int), np.zeros(0, int)).shape == (0,)


def test_template_size_bytes():
    size = hamming.template_size_bytes(SHAPE)
    assert size["iris_code_bytes"] == 2048 and size["mask_code_bytes"] == 2048 and size["total_bytes"] == 4096
    assert size["bits_per_code"] == 16384
    assert size["serialized_base64_bytes"] == 2 * 2732   # como IrisTemplate.serialize() do open-iris


# ----------------------------------------------------------------------------
# Validação contra o casador oficial (.venv-openiris)
# ----------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_SCRIPT = REPO_ROOT / "src" / "irisauth" / "baseline" / "openiris_reference.py"
EXAMPLE_IMAGE = REPO_ROOT / "artifacts" / "openiris_example" / "example_orb_image_1.png"


@pytest.fixture(scope="module")
def openiris_python() -> Path:
    """Interpretador de .venv-openiris; pula o teste se o ambiente não existir ou não importar o open-iris."""
    python = Path(os.environ.get("IRISAUTH_OPENIRIS_PYTHON") or REPO_ROOT / ".venv-openiris" / "bin" / "python")
    if not python.is_file():
        pytest.skip(f"ambiente do open-iris ausente ({python})")
    probe = subprocess.run([str(python), "-c", "import iris; print(iris.__version__)"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip(f"open-iris não importável em {python}: {probe.stderr[-300:]}")
    return python


def _run(python: Path, *args: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    result = subprocess.run([str(python), str(REFERENCE_SCRIPT), *args], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def _official_distances(python: Path, tmp: Path, codes_path: Path, idx_a, idx_b, params: dict | None = None):
    pairs_path = tmp / "pairs.npz"
    out_path = tmp / "official.npz"
    np.savez(pairs_path, idx_a=np.asarray(idx_a), idx_b=np.asarray(idx_b))
    args = ["match", "--codes", str(codes_path), "--pairs", str(pairs_path), "--out", str(out_path)]
    if params:
        args += ["--params", json.dumps(params)]
    _run(python, *args)
    with np.load(out_path) as data:
        return data["distance"]


@pytest.mark.parametrize("params", [
    {},
    {"rotation_shift": 4, "normalise": False},
    {"rotation_shift": 6, "separate_half_matching": False},
])
def test_matches_official_matcher_on_random_templates(openiris_python, tmp_path, params):
    iris, mask = random_templates(48, seed=11)
    codes_path = tmp_path / "codes.npz"
    np.savez(codes_path, iris_codes=pack(iris), mask_codes=pack(mask), ok=np.ones(48, dtype=bool),
             code_shape=np.asarray(SHAPE, dtype=np.int32))
    rng = np.random.default_rng(12)
    idx_a = rng.integers(0, 48, size=400)
    idx_b = rng.integers(0, 48, size=400)
    official = _official_distances(openiris_python, tmp_path, codes_path, idx_a, idx_b, params)
    assert np.isfinite(official).all()
    mine = vectorized(iris, mask, idx_a, idx_b, MatcherParams.from_mapping(params))
    assert np.max(np.abs(mine - official)) <= TOLERANCE


def test_matches_official_matcher_on_real_templates(openiris_python, tmp_path, smoke_cfg):
    """Templates reais: variações da imagem de exemplo do open-iris + imagens sintéticas de fumaça."""
    from irisauth.baseline.codes import load_codes
    from irisauth.data.layout import manifest_path

    codes_path = tmp_path / "real_codes.npz"
    args = ["templates", "--out", str(codes_path), "--manifest", str(manifest_path(smoke_cfg, "thousand")),
            "--raw-root", str(smoke_cfg.paths.raw), "--n-manifest", "12"]
    if EXAMPLE_IMAGE.is_file():
        args += ["--image", str(EXAMPLE_IMAGE), "--n-derived", "18"]
    _run(openiris_python, *args)
    codes = load_codes(codes_path)
    ok = np.flatnonzero(codes.ok)
    if ok.size < 4:
        pytest.skip(f"apenas {ok.size} templates reais foram produzidos (imagem de exemplo ausente?)")
    assert codes.code_shape == SHAPE
    a, b = (v.ravel() for v in np.meshgrid(ok, ok, indexing="ij"))       # todos os pares ordenados
    official = _official_distances(openiris_python, tmp_path, codes_path, a, b)
    score = hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape, a, b)
    assert np.isfinite(official).all() and not np.isnan(score).any()
    assert np.max(np.abs((1.0 - score.astype(np.float64)) - official)) <= TOLERANCE
    # Em float64 a implementação reproduz o casador oficial bit a bit (folga só para arredondamento).
    packed = hamming.pack_codes(codes.iris_codes, codes.mask_codes, codes.code_shape)
    exact = hamming.pair_distances(packed, a, b)
    assert np.max(np.abs(exact - official)) <= 1e-12
    # Pares com falha de extração viram NaN.
    failed = np.flatnonzero(~codes.ok)
    if failed.size:
        nan = hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape,
                                  failed[:1], ok[:1])
        assert np.isnan(nan).all()
