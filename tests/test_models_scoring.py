"""Escores de cosseno por conjunto de pares e limiares de decisão do sistema A."""
from __future__ import annotations

import numpy as np
import pytest

from irisauth.models.scoring import cosine_pair_scores, fmr_key, impostor_threshold_at_fmr, rates_at_threshold

VAL_PAIRS = "thousand_val_fold0"     # validação do fold 0 no perfil miniatura (dados sintéticos)


def _unit(rng, n, d):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_cosine_pair_scores_match_brute_force(smoke_cfg):
    from irisauth.data import load_pairs

    ps = load_pairs(smoke_cfg, VAL_PAIRS)
    rng = np.random.default_rng(0)
    ids = [str(i) for i in ps.image_ids]
    # embeddings em ordem embaralhada e com imagens extras: o alinhamento é por image_id
    extra = [f"thousand/999/L/extra{i}" for i in range(5)]
    all_ids = ids + extra
    order = rng.permutation(len(all_ids))
    shuffled_ids = [all_ids[i] for i in order]
    emb = _unit(rng, len(all_ids), 16)
    lookup = dict(zip(shuffled_ids, emb))
    scores = cosine_pair_scores(emb, shuffled_ids, ps, chunk=37)
    assert scores.dtype == np.float32 and scores.shape == (ps.n_pairs,)
    want = np.array([float(lookup[ids[a]] @ lookup[ids[b]]) for a, b in zip(ps.idx_a, ps.idx_b)])
    np.testing.assert_allclose(scores, want, atol=1e-6)
    assert np.all(np.abs(scores) <= 1.0 + 1e-6)


def test_cosine_pair_scores_nan_when_embedding_missing(smoke_cfg):
    from irisauth.data import load_pairs

    ps = load_pairs(smoke_cfg, VAL_PAIRS)
    ids = [str(i) for i in ps.image_ids]
    emb = _unit(np.random.default_rng(1), len(ids) - 1, 8)
    scores = cosine_pair_scores(emb, ids[1:], ps)       # falta a imagem ids[0]
    missing = (ps.idx_a == 0) | (ps.idx_b == 0)
    assert missing.any()
    assert np.all(np.isnan(scores[missing])) and not np.any(np.isnan(scores[~missing]))
    with pytest.raises(ValueError):
        cosine_pair_scores(emb, ids, ps)


def _random_pairset(rng, n_images: int, n_pairs: int):
    """Conjunto de pares artificial (só os campos que ``cosine_pair_scores`` usa)."""
    from irisauth.data.layout import PairSet

    ids = np.array([f"t/{i:06d}" for i in range(n_images)])
    idx_a = rng.integers(0, n_images - 1, size=n_pairs).astype(np.int32)
    idx_b = (idx_a + 1 + rng.integers(0, n_images - 1 - idx_a)).astype(np.int32)
    zeros = np.zeros(n_pairs, dtype=np.int32)
    return ids, PairSet(name="t", image_ids=ids, idx_a=idx_a, idx_b=idx_b,
                        label=(rng.random(n_pairs) < 0.1).astype(np.int8), subjects=np.array(["s"]),
                        subj_a=zeros, subj_b=zeros, meta={})


def test_cosine_pair_scores_are_bit_identical_for_any_chunk():
    """O tamanho do bloco só limita a memória: os escores são idênticos BIT A BIT (padrão: 65.536 pares)."""
    import inspect

    assert inspect.signature(cosine_pair_scores).parameters["chunk"].default == 65_536
    rng = np.random.default_rng(11)
    n_images, n_pairs, dim = 1600, 200_000, 128          # mais de três blocos de 65.536 pares
    ids, ps = _random_pairset(rng, n_images, n_pairs)
    emb = _unit(rng, n_images, dim)
    assert np.all(ps.idx_a < ps.idx_b) and ps.idx_b.max() < n_images

    reference = cosine_pair_scores(emb, ids, ps, chunk=1_000_000)      # o padrão antigo: um bloco só
    assert reference.shape == (n_pairs,) and reference.dtype == np.float32
    for chunk in (65_536, 65_535, 50_000, 4_097, n_pairs, n_pairs + 1):
        got = cosine_pair_scores(emb, ids, ps, chunk=chunk)
        assert got.tobytes() == reference.tobytes(), chunk
    assert cosine_pair_scores(emb, ids, ps).tobytes() == reference.tobytes()        # padrão novo
    # o mesmo valor que o produto interno par a par, e limitado a [-1, 1]
    sample = rng.integers(0, n_pairs, size=500)
    want = np.einsum("ij,ij->i", emb[ps.idx_a[sample]], emb[ps.idx_b[sample]])
    np.testing.assert_allclose(reference[sample], want, atol=1e-6)
    # com embeddings ausentes (NaN), em outra ordem: continua idêntico entre tamanhos de bloco
    order = rng.permutation(n_images)[: n_images - 7]
    partial_ids = [ids[i] for i in order]
    with_nan = cosine_pair_scores(emb[order], partial_ids, ps, chunk=1_000_000)
    assert np.isnan(with_nan).any() and not np.isnan(with_nan).all()
    assert cosine_pair_scores(emb[order], partial_ids, ps).tobytes() == with_nan.tobytes()
    assert cosine_pair_scores(emb[order], partial_ids, ps, chunk=333).tobytes() == with_nan.tobytes()
    with pytest.raises(ValueError):
        cosine_pair_scores(emb, ids, ps, chunk=0)


def test_cosine_pair_scores_default_chunk_bounds_the_transient_memory():
    """Pico de memória: duas matrizes de 65.536 x 128 float32 (64 MiB), e não uma por bloco acumulada."""
    import tracemalloc

    rng = np.random.default_rng(12)
    n_images, n_pairs, dim = 1600, 300_000, 128
    ids, ps = _random_pairset(rng, n_images, n_pairs)
    emb = _unit(rng, n_images, dim)

    def peak_mib(**kwargs) -> float:
        tracemalloc.start()
        try:
            cosine_pair_scores(emb, ids, ps, **kwargs)
            return tracemalloc.get_traced_memory()[1] / 2**20
        finally:
            tracemalloc.stop()

    block = 2 * 65_536 * dim * 4 / 2**20                 # 64 MiB: as duas matrizes de um bloco
    whole = 2 * n_pairs * dim * 4 / 2**20                # 293 MiB: o conjunto inteiro de uma vez
    default_peak = peak_mib()
    # sem o `del a, b` o pico seria de três matrizes (96 MiB + índices): a de um lado do bloco anterior
    # ainda estaria viva quando a nova é alocada
    assert block <= default_peak < block + 20, default_peak
    assert peak_mib(chunk=1_000_000) > whole


@pytest.mark.parametrize("target", [0.1, 0.01, 0.001, 0.0])
def test_impostor_threshold_is_the_smallest_meeting_the_target(target):
    rng = np.random.default_rng(3)
    impostor = rng.normal(0.1, 0.2, size=5000).astype(np.float32)
    threshold = impostor_threshold_at_fmr(impostor, target)
    fmr = np.mean(impostor >= threshold)
    assert fmr <= target
    # qualquer limiar menor que inclua mais um impostor estoura o alvo (ou já estamos no máximo permitido)
    below = np.max(impostor[impostor < threshold])
    assert np.mean(impostor >= below) > target
    assert np.isfinite(threshold)


def test_impostor_threshold_agrees_with_metrics_module():
    from irisauth.metrics import biometric as bm

    rng = np.random.default_rng(4)
    genuine = rng.normal(0.6, 0.15, size=700).astype(np.float32)
    impostor = rng.normal(0.1, 0.15, size=20000).astype(np.float32)
    for target in (0.05, 0.01, 0.001):
        threshold = impostor_threshold_at_fmr(impostor, target)
        rates = rates_at_threshold(genuine, impostor, threshold)
        assert rates["fmr"] <= target
        assert rates["fnmr"] == pytest.approx(bm.fnmr_at_fmr(genuine, impostor, target))
        fmr_ref, fnmr_ref = bm.rates_at_threshold(genuine, impostor, threshold)
        assert rates["fmr"] == pytest.approx(fmr_ref) and rates["fnmr"] == pytest.approx(fnmr_ref)


def test_impostor_threshold_with_ties_nan_and_edges():
    impostor = np.array([0.5, 0.5, 0.5, 0.2, 0.1, np.nan, np.nan, 0.0, -0.3, 0.4], dtype=np.float32)
    # 10 impostores (NaN no denominador). Alvo 0,2 -> até 2 falsos aceites; os três 0.5 empatam,
    # logo o limiar tem de ficar acima de 0.5.
    t = impostor_threshold_at_fmr(impostor, 0.2)
    assert t > 0.5 and np.sum(impostor >= t) == 0
    t = impostor_threshold_at_fmr(impostor, 0.3)
    assert 0.4 < t <= 0.5 and np.sum(impostor >= t) == 3
    assert impostor_threshold_at_fmr(impostor, 1.0) == float("-inf")
    assert impostor_threshold_at_fmr(np.linspace(0, 1, 1000, dtype=np.float32), 0.001) > 0.998
    with pytest.raises(ValueError):
        impostor_threshold_at_fmr(np.array([]), 0.1)
    with pytest.raises(ValueError):
        impostor_threshold_at_fmr(impostor, 1.5)


def test_rates_at_threshold_decision_rule_and_nan_as_reject():
    genuine = np.array([0.9, 0.7, 0.5, np.nan], dtype=np.float32)
    impostor = np.array([0.5, 0.3, np.nan, 0.1], dtype=np.float32)
    rates = rates_at_threshold(genuine, impostor, 0.5)
    assert rates["fmr"] == pytest.approx(1 / 4)     # 0.5 >= 0.5 é aceito; NaN nunca é aceito
    assert rates["fnmr"] == pytest.approx(1 / 4)    # só o NaN genuíno é rejeitado
    assert rates_at_threshold(genuine, impostor, 0.51)["fnmr"] == pytest.approx(2 / 4)


def test_fmr_key_format():
    assert fmr_key(0.01) == "fmr_0.01"
    assert fmr_key(0.001) == "fmr_0.001"
