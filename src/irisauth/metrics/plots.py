"""Figuras dos experimentos (matplotlib, sem interface gráfica).

* :func:`plot_det` — curvas DET de vários sistemas em eixos de desvio normal.
* :func:`plot_roc` — curvas ROC (TMR x FMR), eixo de FMR logarítmico ou linear.
* :func:`plot_score_histograms` — distribuições de escores genuínos e impostores.
* :func:`plot_unlinkability` — distribuições pareada/não pareada e ``D<->(s)``.

Todas salvam em PDF (vetorial, fontes incorporadas) e PNG e devolvem a lista
de arquivos gravados. As figuras usam o backend Agg diretamente (não tocam no
estado global do ``pyplot``), têm rótulos em português e continuam legíveis em
impressão em tons de cinza: cada série é identificada por estilo de traço,
marcador ou hachura, nunca apenas pela cor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "SERIES_STYLES",
    "format_percent",
    "save_figure",
    "plot_det",
    "plot_roc",
    "ROC_SCALES",
    "plot_score_histograms",
    "plot_unlinkability",
]

# Cor, traço e marcador de cada série, em ordem fixa (a primeira é sempre o
# sistema A). As cores passam nas verificações de separação para daltonismo;
# traço e marcador garantem a leitura em tons de cinza.
SERIES_STYLES: tuple[dict[str, Any], ...] = (
    {"color": "#1c5cab", "linestyle": "-", "marker": "o"},
    {"color": "#eb6834", "linestyle": "--", "marker": "s"},
    {"color": "#1baf7a", "linestyle": "-.", "marker": "^"},
    {"color": "#eda100", "linestyle": ":", "marker": "D"},
    {"color": "#111111", "linestyle": (0, (5, 1, 1, 1, 1, 1)), "marker": "v"},
    {"color": "#6b6b6b", "linestyle": (0, (1, 1)), "marker": "x"},
)

_INK = "#111111"
_MUTED = "#6b6b6b"
_GRID = "#d9d9d9"

_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.edgecolor": _MUTED,
    "axes.labelcolor": _INK,
    "xtick.color": _MUTED,
    "ytick.color": _MUTED,
    "xtick.labelcolor": _INK,
    "ytick.labelcolor": _INK,
    "text.color": _INK,
    "axes.linewidth": 0.6,
    "grid.color": _GRID,
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def format_percent(rate: float) -> str:
    """Formata uma taxa em [0, 1] como percentual em português (``0,1%``)."""
    value = rate * 100.0
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text.replace(".", ",") + "%"


def _format_number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _comma_axis(axis: Any) -> None:
    """Usa vírgula como separador decimal nos rótulos numéricos de um eixo."""
    from matplotlib.ticker import FuncFormatter

    axis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}".replace(".", ",")))


def _legend_below(fig: Any, ax: Any, ncols: int = 1) -> None:
    """Legenda fora da área do gráfico (abaixo), para nunca cobrir as curvas."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=ncols, frameon=False)


def _new_figure(figsize: tuple[float, float], nrows: int = 1, **kwargs: Any):
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with matplotlib.rc_context(_RC):
        fig = Figure(figsize=figsize, layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(nrows, 1, **kwargs)
    return fig, axes


def save_figure(
    fig: Any,
    path: str | Path,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
) -> list[Path]:
    """Grava a figura em cada formato; ``path`` é o caminho SEM extensão.

    Uma extensão conhecida em ``path`` (``.pdf``, ``.png``, ``.svg``) é
    ignorada. Cria o diretório se necessário e devolve os arquivos gravados.
    """
    import matplotlib

    base = Path(path)
    if base.suffix.lower() in (".pdf", ".png", ".svg"):
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    with matplotlib.rc_context(_RC):
        for fmt in formats:
            target = base.parent / f"{base.name}.{fmt}"
            fig.savefig(target, dpi=dpi, format=fmt, facecolor="white")
            written.append(target)
    return written


# --------------------------------------------------------------------------- #
# DET
# --------------------------------------------------------------------------- #
_DET_TICKS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99)


def _curve_arrays(curve: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(curve, Mapping):
        fmr, fnmr = curve["fmr"], curve["fnmr"]
    else:
        fmr, fnmr = curve
    fmr = np.asarray(fmr, dtype=np.float64).ravel()
    fnmr = np.asarray(fnmr, dtype=np.float64).ravel()
    if fmr.shape != fnmr.shape or fmr.size == 0:
        raise ValueError("curva DET inválida: fmr e fnmr devem ter o mesmo tamanho (> 0)")
    return fmr, fnmr


def _thin(x: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    """Índices de ~n pontos a espaços iguais ao longo da curva (x, y)."""
    if x.size <= n:
        return np.arange(x.size)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    if arc[-1] <= 0:
        return np.array([0, x.size - 1])
    idx = np.searchsorted(arc, np.linspace(0.0, arc[-1], n), side="left")
    return np.unique(np.clip(np.concatenate([[0], idx, [x.size - 1]]), 0, x.size - 1))


def plot_det(
    curves: Mapping[str, Any],
    path: str | Path,
    *,
    title: str | None = None,
    limits: tuple[float, float] = (1e-4, 0.5),
    eer: Mapping[str, float] | None = None,
    max_points: int = 4000,
    n_markers: int = 7,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
    figsize: tuple[float, float] = (4.6, 5.0),
) -> list[Path]:
    """Curvas DET (FNMR x FMR) de vários sistemas em eixos de desvio normal.

    ``curves``: ``{rótulo: curva}``, em que a curva é a saída de
    :func:`irisauth.metrics.biometric.det_points` (ou qualquer mapeamento com
    ``fmr`` e ``fnmr``, ou a tupla ``(fmr, fnmr)``). A ordem do dicionário
    define o estilo de cada sistema (mantenha a mesma ordem em todas as
    figuras). ``eer``: opcional, ``{rótulo: EER em fração}`` para a legenda.
    ``limits``: menor e maior taxa mostradas nos dois eixos. Os pontos de
    operação são ligados por segmentos de reta, o que é coerente com a
    convenção de EER por interpolação; taxas iguais a zero ficam fora da área
    desenhada (a escala de desvio normal não as representa).
    """
    from scipy.special import ndtri

    if not curves:
        raise ValueError("nenhuma curva informada")
    if len(curves) > len(SERIES_STYLES):
        raise ValueError(f"no máximo {len(SERIES_STYLES)} curvas por figura")
    lo, hi = limits
    if not (0 < lo < hi < 1):
        raise ValueError("limits deve satisfazer 0 < mínimo < máximo < 1")
    import matplotlib

    fig, ax = _new_figure(figsize)
    floor = lo / 4.0
    with matplotlib.rc_context(_RC):
        z_lo, z_hi = float(ndtri(lo)), float(ndtri(hi))
        ax.plot([z_lo, z_hi], [z_lo, z_hi], color=_MUTED, linewidth=0.6, linestyle=(0, (1, 3)),
                label="FMR = FNMR", zorder=1)
        for (label, curve), style in zip(curves.items(), SERIES_STYLES):
            fmr, fnmr = _curve_arrays(curve)
            x = ndtri(np.clip(fmr, floor, 1 - floor))
            y = ndtri(np.clip(fnmr, floor, 1 - floor))
            keep = _thin(x, y, max_points)
            x, y = x[keep], y[keep]
            visible = (x >= z_lo) & (x <= z_hi) & (y >= z_lo) & (y <= z_hi)
            marks = np.flatnonzero(visible)
            if marks.size > n_markers:
                marks = marks[_thin(x[marks], y[marks], n_markers)]
            text = str(label)
            if eer is not None and label in eer and np.isfinite(eer[label]):
                text += f" (EER = {format_percent(round(float(eer[label]), 4))})"
            ax.plot(x, y, color=style["color"], linestyle=style["linestyle"], linewidth=1.5,
                    marker=style["marker"], markersize=4.5, markevery=marks.tolist(),
                    markerfacecolor="white", markeredgewidth=1.0, label=text, zorder=3)
        ticks = [t for t in _DET_TICKS if lo <= t <= hi]
        ax.set_xticks(ndtri(ticks), [format_percent(t) for t in ticks])
        ax.set_yticks(ndtri(ticks), [format_percent(t) for t in ticks])
        ax.set_xlim(z_lo, z_hi)
        ax.set_ylim(z_lo, z_hi)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_xlabel("Taxa de falsa correspondência — FMR")
        ax.set_ylabel("Taxa de falsa não correspondência — FNMR")
        if title:
            ax.set_title(title)
        _legend_below(fig, ax)
    return save_figure(fig, path, formats, dpi)


# --------------------------------------------------------------------------- #
# ROC
# --------------------------------------------------------------------------- #
ROC_SCALES = ("log", "linear")
_ROC_LOG_TICKS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def _roc_arrays(curve: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(curve, Mapping):
        fmr = curve["fmr"]
        tmr = curve["tmr"] if "tmr" in curve else 1.0 - np.asarray(curve["fnmr"], dtype=np.float64)
    else:
        fmr, tmr = curve
    fmr = np.asarray(fmr, dtype=np.float64).ravel()
    tmr = np.asarray(tmr, dtype=np.float64).ravel()
    if fmr.shape != tmr.shape or fmr.size == 0:
        raise ValueError("curva ROC inválida: fmr e tmr devem ter o mesmo tamanho (> 0)")
    order = np.lexsort((tmr, fmr))
    return fmr[order], tmr[order]


def plot_roc(
    curves: Mapping[str, Any],
    path: str | Path,
    *,
    fmr_scale: str = "log",
    title: str | None = None,
    fmr_min: float = 1e-4,
    tmr_min: float | None = None,
    auc: Mapping[str, float] | None = None,
    max_points: int = 4000,
    n_markers: int = 7,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
    figsize: tuple[float, float] = (4.8, 4.6),
) -> list[Path]:
    """Curvas ROC (TMR = 1 − FNMR contra FMR) de vários sistemas.

    ``curves``: ``{rótulo: curva}``, com a saída de
    :func:`irisauth.metrics.biometric.roc_points` (ou ``det_points``: a TMR é
    ``1 − fnmr``), um mapeamento com ``fmr`` e ``tmr`` ou a tupla
    ``(fmr, tmr)``. Mesmas convenções visuais de :func:`plot_det`: a ordem do
    dicionário define o estilo (o primeiro é o sistema A), cada série tem traço
    e marcador próprios (legível em tons de cinza), legenda abaixo do gráfico
    e vírgula decimal. ``fmr_scale``: ``"log"`` (eixo de FMR logarítmico de
    ``fmr_min`` a 1; pontos com FMR = 0 ficam fora da área desenhada) ou
    ``"linear"`` (FMR de 0 a 1). ``tmr_min``: menor TMR mostrada (padrão: 0 na
    escala linear; na logarítmica, arredondado para baixo a partir da menor TMR
    visível). ``auc``: opcional, ``{rótulo: AUC}`` para a legenda. Os pontos de
    operação são ligados por segmentos de reta (a área sob esses segmentos é a
    AUC exata).
    """
    if not curves:
        raise ValueError("nenhuma curva informada")
    if len(curves) > len(SERIES_STYLES):
        raise ValueError(f"no máximo {len(SERIES_STYLES)} curvas por figura")
    if fmr_scale not in ROC_SCALES:
        raise ValueError(f"fmr_scale inválida: {fmr_scale!r} (use uma de {ROC_SCALES})")
    if not (0 < fmr_min < 1):
        raise ValueError("fmr_min deve estar em (0, 1)")
    import matplotlib

    log_x = fmr_scale == "log"
    x_lo = fmr_min if log_x else 0.0
    arrays = {label: _roc_arrays(curve) for label, curve in curves.items()}
    if tmr_min is None:
        if log_x:
            visible = [t[(f >= x_lo) & np.isfinite(t)] for f, t in arrays.values()]
            low = min((float(v.min()) for v in visible if v.size), default=0.0)
            tmr_min = max(0.0, np.floor(low * 10.0) / 10.0)
            if tmr_min >= 1.0:
                tmr_min = 0.9
        else:
            tmr_min = 0.0
    if not (0.0 <= tmr_min < 1.0):
        raise ValueError("tmr_min deve estar em [0, 1)")
    fig, ax = _new_figure(figsize)
    with matplotlib.rc_context(_RC):
        if not log_x:
            ax.plot([0.0, 1.0], [0.0, 1.0], color=_MUTED, linewidth=0.6, linestyle=(0, (1, 3)),
                    label="Acaso (TMR = FMR)", zorder=1)
        for (label, (fmr, tmr)), style in zip(arrays.items(), SERIES_STYLES):
            keep = np.isfinite(fmr) & np.isfinite(tmr)
            fmr, tmr = fmr[keep], tmr[keep]
            if log_x:
                keep = fmr > 0
                fmr, tmr = fmr[keep], tmr[keep]
            if fmr.size == 0:
                continue
            xs = np.log10(fmr) if log_x else fmr
            idx = _thin(xs, tmr, max_points)
            fmr, tmr, xs = fmr[idx], tmr[idx], xs[idx]
            visible = np.flatnonzero((fmr >= x_lo) & (tmr >= tmr_min))
            marks = visible
            if marks.size > n_markers:
                marks = marks[_thin(xs[marks], tmr[marks], n_markers)]
            text = str(label)
            if auc is not None and label in auc and np.isfinite(auc[label]):
                text += f" (AUC = {_format_number(float(auc[label]), 4)})"
            ax.plot(fmr, tmr, color=style["color"], linestyle=style["linestyle"], linewidth=1.5,
                    marker=style["marker"], markersize=4.5, markevery=marks.tolist(),
                    markerfacecolor="white", markeredgewidth=1.0, label=text, zorder=3)
        if log_x:
            ax.set_xscale("log")
            ticks = [t for t in _ROC_LOG_TICKS if fmr_min <= t <= 1.0]
            ax.set_xticks(ticks, [format_percent(t) for t in ticks])
            ax.minorticks_off()
            ax.set_xlim(fmr_min, 1.0)
            ax.set_xlabel("Taxa de falsa correspondência — FMR (escala logarítmica)")
        else:
            ax.set_xlim(0.0, 1.0)
            ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            ax.set_xticks(ticks, [format_percent(t) for t in ticks])
            ax.set_xlabel("Taxa de falsa correspondência — FMR")
        y_ticks = [t for t in np.round(np.linspace(0.0, 1.0, 11), 2) if t >= tmr_min - 1e-12]
        if len(y_ticks) < 3:
            y_ticks = list(np.round(np.linspace(tmr_min, 1.0, 5), 3))
        ax.set_yticks(y_ticks, [format_percent(float(t)) for t in y_ticks])
        ax.set_ylim(tmr_min, 1.0 + 0.01 * (1.0 - tmr_min))
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_ylabel("Taxa de verdadeira correspondência — TMR = 1 − FNMR")
        if title:
            ax.set_title(title)
        _legend_below(fig, ax)
    return save_figure(fig, path, formats, dpi)


# --------------------------------------------------------------------------- #
# Histogramas de escores
# --------------------------------------------------------------------------- #
def plot_score_histograms(
    genuine: Any,
    impostor: Any,
    path: str | Path,
    *,
    bins: int = 80,
    threshold: float | None = None,
    title: str | None = None,
    xlabel: str = "Escore de similaridade",
    labels: tuple[str, str] = ("Genuínos", "Impostores"),
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
    figsize: tuple[float, float] = (5.4, 3.9),
) -> list[Path]:
    """Histogramas (densidade) dos escores genuínos e impostores.

    Cada distribuição é normalizada separadamente (área 1), pois há muito mais
    impostores que genuínos. ``NaN`` são descartados; a legenda informa a
    quantidade de escores válidos de cada classe. ``threshold``: traça uma
    linha vertical no limiar de decisão.
    """
    import matplotlib

    g = np.asarray(genuine, dtype=np.float64).ravel()
    i = np.asarray(impostor, dtype=np.float64).ravel()
    g = g[np.isfinite(g)]
    i = i[np.isfinite(i)]
    if g.size == 0 or i.size == 0:
        raise ValueError("são necessários escores genuínos e impostores válidos")
    lo = float(min(g.min(), i.min()))
    hi = float(max(g.max(), i.max()))
    if hi == lo:
        lo, hi = lo - 0.5, hi + 0.5
    edges = np.linspace(lo, hi, int(bins) + 1)
    fig, ax = _new_figure(figsize)
    count = lambda n: f"{n:,}".replace(",", ".")  # noqa: E731 - separador de milhar pt-BR
    with matplotlib.rc_context(_RC):
        imp_style, gen_style = SERIES_STYLES[1], SERIES_STYLES[0]
        ax.hist(i, bins=edges, density=True, histtype="stepfilled", facecolor="#f6c9b5",
                edgecolor=imp_style["color"], linewidth=1.0, hatch="////", alpha=0.9,
                label=f"{labels[1]} (n = {count(i.size)})", zorder=2)
        ax.hist(g, bins=edges, density=True, histtype="stepfilled", facecolor="#b7d3f6",
                edgecolor=gen_style["color"], linewidth=1.2, hatch="..", alpha=0.75,
                label=f"{labels[0]} (n = {count(g.size)})", zorder=3)
        if threshold is not None and np.isfinite(threshold):
            ax.axvline(float(threshold), color=_INK, linewidth=1.0, linestyle="--",
                       label=f"Limiar = {_format_number(float(threshold))}", zorder=4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Densidade")
        ax.set_ylim(bottom=0)
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        _comma_axis(ax.xaxis)
        _comma_axis(ax.yaxis)
        if title:
            ax.set_title(title)
        _legend_below(fig, ax)
    return save_figure(fig, path, formats, dpi)


# --------------------------------------------------------------------------- #
# Desvinculação
# --------------------------------------------------------------------------- #
def plot_unlinkability(
    result: Any,
    path: str | Path,
    *,
    title: str | None = None,
    xlabel: str = "Escore entre templates protegidos",
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
    figsize: tuple[float, float] = (5.4, 5.0),
) -> list[Path]:
    """Figura da análise de desvinculação (Gomez-Barrero et al., 2018).

    ``result``: saída de :func:`irisauth.metrics.unlinkability.unlinkability`.
    Painel superior: densidades dos escores pareados (mesma íris, chaves
    diferentes) e não pareados. Painel inferior: medida local ``D<->(s)``, no
    mesmo eixo de escores (dois painéis em vez de dois eixos verticais
    sobrepostos). O título traz a medida global ``D<->sys``.
    """
    import matplotlib

    edges = np.asarray(result.bin_edges, dtype=np.float64)
    fig, (top, bottom) = _new_figure(figsize, nrows=2, sharex=True,
                                     gridspec_kw={"height_ratios": [3, 2]})
    with matplotlib.rc_context(_RC):
        mated, non_mated = SERIES_STYLES[0], SERIES_STYLES[1]
        top.stairs(result.pdf_non_mated, edges, fill=True, facecolor="#f6c9b5",
                   edgecolor=non_mated["color"], linewidth=1.0, hatch="////", alpha=0.9,
                   label="Não pareados (íris diferentes)", zorder=2)
        top.stairs(result.pdf_mated, edges, fill=True, facecolor="#b7d3f6",
                   edgecolor=mated["color"], linewidth=1.2, hatch="..", alpha=0.75,
                   label="Pareados (mesma íris, chaves diferentes)", zorder=3)
        top.set_ylabel("Densidade")
        top.set_ylim(bottom=0)
        top.grid(True, axis="y")
        top.set_axisbelow(True)
        _comma_axis(top.yaxis)
        _comma_axis(bottom.xaxis)
        _legend_below(fig, top)
        head = title + "\n" if title else ""
        top.set_title(
            head + r"$D_{\leftrightarrow}^{\mathrm{sys}}$ = " + _format_number(result.d_sys, 3)
        )
        # D<->(s) só é desenhado onde há escores (em intervalos vazios é indefinido).
        has_data = (np.asarray(result.pdf_mated) > 0) | (np.asarray(result.pdf_non_mated) > 0)
        d_local = np.where(has_data, np.asarray(result.d_local, dtype=np.float64), np.nan)
        bottom.stairs(d_local, edges, color=_INK, linewidth=1.4, baseline=None, zorder=3)
        bottom.set_ylim(-0.03, 1.03)
        bottom.set_yticks([0.0, 0.5, 1.0], ["0", "0,5", "1"])
        bottom.set_ylabel(r"$D_{\leftrightarrow}(s)$")
        bottom.set_xlabel(xlabel)
        bottom.grid(True, axis="y")
        bottom.set_axisbelow(True)
    return save_figure(fig, path, formats, dpi)
