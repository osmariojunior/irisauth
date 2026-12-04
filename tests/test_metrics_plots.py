"""Testes de irisauth.metrics.plots: as figuras são geradas em PDF e PNG sem interface gráfica."""
from __future__ import annotations

import numpy as np
import pytest

from irisauth.metrics import biometric as bio
from irisauth.metrics import plots
from irisauth.metrics.unlinkability import unlinkability


@pytest.fixture(scope="module")
def scores():
    rng = np.random.default_rng(0)
    return {
        "g_a": rng.normal(3.0, 1.0, 2000),
        "g_b": rng.normal(2.4, 1.2, 2000),
        "imp": rng.normal(0.0, 1.0, 40000),
    }


def _check(paths, tmp_path, name):
    assert [p.name for p in paths] == [f"{name}.pdf", f"{name}.png"]
    for path in paths:
        assert path.parent == tmp_path / "figs" and path.stat().st_size > 2000
    assert paths[0].read_bytes()[:5] == b"%PDF-"
    assert paths[1].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_det(scores, tmp_path):
    curves = {
        "A — CNN": bio.det_points(scores["g_a"], scores["imp"], max_points=500),
        "B — open-iris": bio.det_points(scores["g_b"], scores["imp"]),
    }
    eer = {"A — CNN": bio.eer(scores["g_a"], scores["imp"]), "B — open-iris": float("nan")}
    paths = plots.plot_det(curves, tmp_path / "figs" / "det", title="Teste", eer=eer, dpi=80)
    _check(paths, tmp_path, "det")
    # tupla (fmr, fnmr), separação perfeita (taxas zero) e extensão no caminho
    perfect = bio.det_points([0.9, 0.95], [0.1, 0.2])
    paths = plots.plot_det({"perfeito": (perfect["fmr"], perfect["fnmr"])},
                           tmp_path / "figs" / "det2.png", dpi=80)
    _check(paths, tmp_path, "det2")


def test_plot_det_validation(scores, tmp_path):
    curve = bio.det_points(scores["g_a"], scores["imp"], max_points=50)
    with pytest.raises(ValueError):
        plots.plot_det({}, tmp_path / "x")
    with pytest.raises(ValueError):
        plots.plot_det({str(k): curve for k in range(len(plots.SERIES_STYLES) + 1)}, tmp_path / "x")
    with pytest.raises(ValueError):
        plots.plot_det({"a": curve}, tmp_path / "x", limits=(0.5, 0.1))
    with pytest.raises(ValueError):
        plots.plot_det({"a": ([0.1, 0.2], [0.3])}, tmp_path / "x")
    assert not (tmp_path / "x.pdf").exists()


@pytest.mark.parametrize("scale", plots.ROC_SCALES)
def test_plot_roc(scores, tmp_path, scale):
    curves = {
        "A — CNN": bio.roc_points(scores["g_a"], scores["imp"], max_points=500),
        "B — open-iris": bio.det_points(scores["g_b"], scores["imp"]),   # det_points também serve (TMR = 1 − FNMR)
    }
    auc = {"A — CNN": bio.auc(scores["g_a"], scores["imp"]), "B — open-iris": float("nan")}
    paths = plots.plot_roc(curves, tmp_path / "figs" / f"roc_{scale}", fmr_scale=scale, title="Teste", auc=auc,
                           dpi=80)
    _check(paths, tmp_path, f"roc_{scale}")
    # tupla (fmr, tmr), separação perfeita (FMR = 0 fora do eixo log) e média vertical numa grade
    perfect = bio.roc_points([0.9, 0.95], [0.1, 0.2])
    grid = bio.roc_at_fmr(scores["g_a"], scores["imp"], np.logspace(-5, 0, 30))
    paths = plots.plot_roc({"perfeito": (perfect["fmr"], perfect["tmr"]), "grade": grid},
                           tmp_path / "figs" / f"roc2_{scale}.png", fmr_scale=scale, dpi=80)
    _check(paths, tmp_path, f"roc2_{scale}")


def test_plot_roc_validation(scores, tmp_path):
    curve = bio.roc_points(scores["g_a"], scores["imp"], max_points=50)
    with pytest.raises(ValueError):
        plots.plot_roc({}, tmp_path / "x")
    with pytest.raises(ValueError):
        plots.plot_roc({str(k): curve for k in range(len(plots.SERIES_STYLES) + 1)}, tmp_path / "x")
    with pytest.raises(ValueError):
        plots.plot_roc({"a": curve}, tmp_path / "x", fmr_scale="probit")
    with pytest.raises(ValueError):
        plots.plot_roc({"a": curve}, tmp_path / "x", fmr_min=0.0)
    with pytest.raises(ValueError):
        plots.plot_roc({"a": ([0.1, 0.2], [0.3])}, tmp_path / "x")
    assert not (tmp_path / "x.pdf").exists()


def test_plot_score_histograms(scores, tmp_path):
    genuine = np.append(scores["g_a"], np.nan)
    paths = plots.plot_score_histograms(genuine, scores["imp"], tmp_path / "figs" / "hist",
                                        threshold=1.5, title="Teste", dpi=80)
    _check(paths, tmp_path, "hist")
    with pytest.raises(ValueError):
        plots.plot_score_histograms([np.nan], scores["imp"], tmp_path / "figs" / "vazio")


def test_plot_unlinkability(tmp_path):
    rng = np.random.default_rng(1)
    result = unlinkability(rng.normal(0.52, 0.04, 3000), rng.normal(0.5, 0.04, 30000))
    paths = plots.plot_unlinkability(result, tmp_path / "figs" / "unlink", title="Teste", dpi=80)
    _check(paths, tmp_path, "unlink")
    separated = unlinkability(rng.uniform(0.8, 1, 500), rng.uniform(0, 0.2, 500))
    _check(plots.plot_unlinkability(separated, tmp_path / "figs" / "unlink2", dpi=80), tmp_path, "unlink2")


def test_formatting_helpers_and_styles():
    assert plots.format_percent(0.01) == "1%"
    assert plots.format_percent(0.001) == "0,1%"
    assert plots.format_percent(0.0001) == "0,01%"
    assert plots.format_percent(0.0533) == "5,33%"
    # cada série difere em traço e marcador (legível em tons de cinza)
    assert len({str(s["linestyle"]) for s in plots.SERIES_STYLES}) == len(plots.SERIES_STYLES)
    assert len({s["marker"] for s in plots.SERIES_STYLES}) == len(plots.SERIES_STYLES)


def test_does_not_touch_pyplot_state(scores, tmp_path):
    import matplotlib

    before = matplotlib.get_backend()
    font_before = matplotlib.rcParams["font.size"]
    plots.plot_score_histograms(scores["g_a"], scores["imp"], tmp_path / "figs" / "h", dpi=60)
    assert matplotlib.get_backend() == before
    assert matplotlib.rcParams["font.size"] == font_before
