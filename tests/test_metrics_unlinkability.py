"""Testes de irisauth.metrics.unlinkability (Gomez-Barrero et al., 2018)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from irisauth.metrics.unlinkability import default_n_bins, local_measure, unlinkability


def reference_formula(mated, non_mated, omega=1.0, n_bins=None):
    """Oráculo do teste: as etapas do script público dos autores, reescritas.

    Histogramas de densidade em intervalos iguais entre o mínimo e o máximo
    globais; LR = y1/y2 (1 onde y2 = 0); D = 2*w*LR/(1+w*LR) - 1; D = 0 onde
    w*LR <= 1; D = 1 onde y2 = 0; Dsys = trapézio de D*y1 sobre os centros.
    """
    if n_bins is None:
        n_bins = int(min(len(mated) / 10, 100))
    edges = np.linspace(min(mated.min(), non_mated.min()), max(mated.max(), non_mated.max()),
                        num=n_bins + 1, endpoint=True)
    centers = (edges[1:] + edges[:-1]) / 2
    y1 = np.histogram(mated, bins=edges, density=True)[0]
    y2 = np.histogram(non_mated, bins=edges, density=True)[0]
    lr = np.divide(y1, y2, out=np.ones_like(y1), where=y2 != 0)
    d = 2 * (omega * lr / (1 + omega * lr)) - 1
    d[omega * lr <= 1] = 0
    d[y2 == 0] = 1
    return d, float(np.trapezoid(d * y1, centers))


def test_identical_distributions_are_fully_unlinkable():
    rng = np.random.default_rng(0)
    scores = rng.normal(0.5, 0.05, 5000)
    res = unlinkability(scores, scores.copy())
    assert res.d_sys == 0.0 and res.d_max == 0.0
    assert np.all(res.d_local[res.pdf_non_mated > 0] == 0.0)
    assert res.n_bins == 100


def test_fully_separated_distributions_are_fully_linkable():
    rng = np.random.default_rng(1)
    mated = rng.uniform(0.8, 1.0, 3000)
    non_mated = rng.uniform(0.0, 0.2, 30000)
    res = unlinkability(mated, non_mated)
    assert res.d_sys == pytest.approx(1.0, abs=1e-12)
    assert res.d_max == 1.0
    assert np.all(np.isinf(res.likelihood_ratio[res.pdf_mated > 0]))
    # a regra do trapézio do script dá meio peso ao último intervalo (massa ~1/20 aqui)
    width = res.bin_edges[1] - res.bin_edges[0]
    assert res.d_sys_trapz == pytest.approx(1.0 - 0.5 * width * res.pdf_mated[-1], abs=1e-12)
    assert 0.95 < res.d_sys_trapz < 1.0


def test_same_distribution_independent_samples_is_close_to_zero():
    rng = np.random.default_rng(2)
    res = unlinkability(rng.normal(0.5, 0.05, 20000), rng.normal(0.5, 0.05, 200000), n_bins=40)
    # viés positivo do estimador por histograma: pequeno, mas não nulo
    assert 0.0 <= res.d_sys < 0.03


@pytest.mark.parametrize("omega", [1.0, 0.5, 2.0])
@pytest.mark.parametrize("n_bins", [None, 30])
def test_matches_reference_formula(omega, n_bins):
    rng = np.random.default_rng(3)
    mated = rng.normal(0.56, 0.05, 4000)
    non_mated = rng.normal(0.50, 0.04, 40000)
    res = unlinkability(mated, non_mated, omega=omega, n_bins=n_bins)
    d_ref, dsys_ref = reference_formula(mated, non_mated, omega, n_bins)
    np.testing.assert_allclose(res.d_local, d_ref, atol=1e-12)
    assert res.d_sys_trapz == pytest.approx(dsys_ref, abs=1e-12)
    # as duas regras de integração diferem só pelo peso dos intervalos extremos
    width = res.bin_edges[1] - res.bin_edges[0]
    ends = 0.5 * width * (res.d_local[0] * res.pdf_mated[0] + res.d_local[-1] * res.pdf_mated[-1])
    assert res.d_sys == pytest.approx(res.d_sys_trapz + ends, abs=1e-12)
    assert np.all((res.d_local >= 0) & (res.d_local <= 1))
    assert 0 <= res.d_sys <= 1


@pytest.mark.parametrize("mu", [0.5, 1.0, 2.0, 4.0])
def test_gaussian_analytic_value(mu):
    """Pareados N(mu, 1) e não pareados N(0, 1): LR(s) = exp(mu*s - mu^2/2)."""

    def integrand(s):
        lr = math.exp(mu * s - mu * mu / 2)
        return norm.pdf(s, mu, 1) * (2 * lr / (1 + lr) - 1)

    expected, _ = integrate.quad(integrand, mu / 2, mu + 12)
    rng = np.random.default_rng(int(mu * 10))
    res = unlinkability(rng.normal(mu, 1, 200_000), rng.normal(0, 1, 200_000), n_bins=60)
    assert res.d_sys == pytest.approx(expected, abs=0.02)


def test_omega_monotonicity_and_local_measure():
    rng = np.random.default_rng(4)
    mated = rng.normal(1.0, 1, 20000)
    non_mated = rng.normal(0.0, 1, 20000)
    values = [unlinkability(mated, non_mated, omega=w, n_bins=50).d_sys for w in (0.25, 1.0, 4.0)]
    assert values[0] < values[1] < values[2]
    np.testing.assert_allclose(local_measure([0.0, 0.5, 1.0, 3.0, np.inf]), [0, 0, 0, 0.5, 1.0])
    np.testing.assert_allclose(local_measure([0.5, 1.0, 3.0], omega=2.0), [0.0, 1 / 3, 5 / 7])


def test_nan_handling_edge_cases_and_serialisation():
    rng = np.random.default_rng(5)
    mated = np.append(rng.normal(0.6, 0.05, 500), [np.nan, np.nan])
    non_mated = np.append(rng.normal(0.5, 0.05, 5000), np.nan)
    res = unlinkability(mated, non_mated)
    assert (res.n_mated, res.n_nan_mated, res.n_non_mated, res.n_nan_non_mated) == (500, 2, 5000, 1)
    assert res.n_bins == default_n_bins(500) == 50
    assert res.bin_centers.size == res.d_local.size == res.pdf_mated.size == 50
    assert np.sum(res.pdf_mated * np.diff(res.bin_edges)) == pytest.approx(1.0)
    as_dict = res.to_dict()
    assert len(as_dict["d_local"]) == 50 and "bin_edges" in as_dict
    assert "d_local" not in res.to_dict(include_curve=False)
    import json

    json.dumps(as_dict, allow_nan=False)  # serializável em JSON estrito
    constant = unlinkability(np.full(50, 0.5), np.full(80, 0.5))
    assert constant.d_sys == 0.0 and constant.n_bins == 1
    assert default_n_bins(5) == 1 and default_n_bins(100_000) == 100
    with pytest.raises(ValueError):
        unlinkability([np.nan], [0.1])
    with pytest.raises(ValueError):
        unlinkability([0.1], [0.2], omega=0)
    with pytest.raises(ValueError):
        unlinkability([0.1, np.inf], [0.2])
