"""Desvinculação (unlinkability) de templates protegidos.

Implementa o arcabouço de Gomez-Barrero et al., "General Framework to Evaluate
Unlinkability in Biometric Template Protection Systems", IEEE TIFS 13(6),
2018 — métrica exigida pelo E2 (requisito de desvinculação da ISO/IEC 24745).

Definições
----------
Dois conjuntos de escores entre templates protegidos gerados com chaves
(tokens) DIFERENTES:

* *mated* (pareados, hipótese ``H_m``): os dois templates vêm da MESMA
  instância biométrica (mesma íris);
* *non-mated* (não pareados, ``H_nm``): vêm de instâncias diferentes.

Com a razão de verossimilhança ``LR(s) = p(s | H_m) / p(s | H_nm)`` e a razão
de probabilidades a priori ``omega = p(H_m) / p(H_nm)``:

* medida local: ``D<->(s) = 2 * omega*LR(s) / (1 + omega*LR(s)) - 1`` se
  ``omega * LR(s) > 1`` e ``0`` caso contrário (em [0, 1]);
* medida global: ``D<->sys = integral de p(s | H_m) * D<->(s) ds`` (em [0, 1];
  0 = totalmente desvinculável, 1 = totalmente vinculável).

As densidades são estimadas por histogramas com os mesmos intervalos. A
métrica depende apenas da razão de verossimilhança, portanto vale tanto para
escores de similaridade quanto de dissimilaridade.

Relação com o script de referência dos autores
----------------------------------------------
O script público ``evaluateUnlinkability.py`` (dasec/unlinkability-metric,
Hochschule Darmstadt) foi lido e usado para conferência; esta é uma
implementação independente das fórmulas do artigo. Escolhas iguais às do
script: número padrão de intervalos ``min(n_mated / 10, 100)``, intervalos de
largura igual entre o menor e o maior escore observado, ``omega = 1`` e
``D<->(s) = 1`` onde a densidade não pareada é zero. Única diferença: o
script integra pela regra do trapézio sobre os CENTROS dos intervalos, o que
dá peso pela metade aos dois intervalos extremos; aqui o valor principal
(``d_sys``) é a integral exata do histograma, ``sum(D<->(s_k) * P(s_k | H_m))``
(que resulta exatamente 1 para distribuições disjuntas). O valor pela regra do
script é devolvido em ``d_sys_trapz`` para comparação.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["UnlinkabilityResult", "default_n_bins", "unlinkability", "local_measure"]


def default_n_bins(n_mated: int) -> int:
    """Número padrão de intervalos do script de referência: ``min(n_mated/10, 100)`` (mínimo 1)."""
    return int(max(1, min(n_mated // 10, 100)))


def local_measure(lr: Any, omega: float = 1.0) -> np.ndarray:
    """``D<->`` a partir da razão de verossimilhança (``inf`` é aceito e resulta em 1)."""
    lr = np.asarray(lr, dtype=np.float64)
    x = omega * lr
    with np.errstate(invalid="ignore", over="ignore"):
        d = np.where(np.isinf(x), 1.0, 2.0 * x / (1.0 + x) - 1.0)
    return np.where(x > 1.0, d, 0.0)


@dataclass
class UnlinkabilityResult:
    """Resultado da análise de desvinculação (com a curva para plotagem)."""

    d_sys: float  # medida global (integral exata do histograma)
    d_sys_trapz: float  # mesma medida pela regra do trapézio do script de referência
    omega: float
    n_bins: int
    n_mated: int
    n_non_mated: int
    n_nan_mated: int
    n_nan_non_mated: int
    d_max: float  # maior D<->(s) entre os intervalos com escores pareados
    bin_edges: np.ndarray = field(repr=False)
    bin_centers: np.ndarray = field(repr=False)
    d_local: np.ndarray = field(repr=False)  # D<->(s) por intervalo
    pdf_mated: np.ndarray = field(repr=False)  # densidade p(s | H_m)
    pdf_non_mated: np.ndarray = field(repr=False)  # densidade p(s | H_nm)
    likelihood_ratio: np.ndarray = field(repr=False)  # inf onde p(s | H_nm) = 0 < p(s | H_m)

    def to_dict(self, include_curve: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "d_sys": self.d_sys,
            "d_sys_trapz": self.d_sys_trapz,
            "omega": self.omega,
            "n_bins": self.n_bins,
            "n_mated": self.n_mated,
            "n_non_mated": self.n_non_mated,
            "n_nan_mated": self.n_nan_mated,
            "n_nan_non_mated": self.n_nan_non_mated,
            "d_max": self.d_max,
        }
        if include_curve:
            lr = np.where(np.isfinite(self.likelihood_ratio), self.likelihood_ratio, -1.0)
            out.update(
                bin_edges=self.bin_edges.tolist(),
                bin_centers=self.bin_centers.tolist(),
                d_local=self.d_local.tolist(),
                pdf_mated=self.pdf_mated.tolist(),
                pdf_non_mated=self.pdf_non_mated.tolist(),
                # -1 marca razão infinita ou indefinida (JSON não tem inf/NaN)
                likelihood_ratio=lr.tolist(),
            )
        return out


def unlinkability(
    mated: Any,
    non_mated: Any,
    omega: float = 1.0,
    n_bins: int | None = None,
) -> UnlinkabilityResult:
    """Calcula ``D<->(s)`` e ``D<->sys`` a partir dos escores pareados e não pareados.

    ``NaN`` são descartados (e contados no resultado). ``omega`` é a razão de
    probabilidades a priori ``p(H_m)/p(H_nm)`` (1 = hipóteses equiprováveis,
    como no artigo). ``n_bins``: número de intervalos do histograma; padrão
    :func:`default_n_bins`. O valor de ``D<->sys`` depende de ``n_bins``:
    reporte-o junto com o resultado.
    """
    if not (omega > 0):
        raise ValueError(f"omega deve ser positivo (recebido {omega})")
    m = np.asarray(mated, dtype=np.float64).ravel()
    nm = np.asarray(non_mated, dtype=np.float64).ravel()
    if np.any(np.isinf(m)) or np.any(np.isinf(nm)):
        raise ValueError("escores contêm infinito")
    n_nan_m = int(np.isnan(m).sum())
    n_nan_nm = int(np.isnan(nm).sum())
    m = m[~np.isnan(m)]
    nm = nm[~np.isnan(nm)]
    if m.size == 0 or nm.size == 0:
        raise ValueError("são necessários escores pareados e não pareados válidos")
    if n_bins is None:
        n_bins = default_n_bins(m.size)
    n_bins = int(n_bins)
    if n_bins < 1:
        raise ValueError("n_bins deve ser >= 1")

    lo = float(min(m.min(), nm.min()))
    hi = float(max(m.max(), nm.max()))
    if hi == lo:  # todos os escores idênticos: um único intervalo
        lo, hi = lo - 0.5, hi + 0.5
        n_bins = 1
    edges = np.linspace(lo, hi, n_bins + 1, endpoint=True)
    centers = (edges[1:] + edges[:-1]) / 2.0
    widths = np.diff(edges)
    count_m = np.histogram(m, bins=edges)[0].astype(np.float64)
    count_nm = np.histogram(nm, bins=edges)[0].astype(np.float64)
    prob_m = count_m / m.size
    pdf_m = prob_m / widths
    pdf_nm = count_nm / nm.size / widths

    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where(pdf_nm > 0, pdf_m / pdf_nm, np.where(pdf_m > 0, np.inf, np.nan))
    d_local = local_measure(np.where(np.isnan(lr), 0.0, lr), omega)
    # Como no script de referência: D = 1 onde a densidade não pareada é zero
    # (os intervalos sem nenhum escore não pesam em D_sys, pois p(s|H_m) = 0).
    d_local = np.where(pdf_nm == 0, 1.0, d_local)

    d_sys = float(np.sum(d_local * prob_m))
    if n_bins > 1:
        d_sys_trapz = float(np.trapezoid(d_local * pdf_m, centers))
    else:
        d_sys_trapz = float("nan")
    has_mated = count_m > 0
    return UnlinkabilityResult(
        d_sys=d_sys,
        d_sys_trapz=d_sys_trapz,
        omega=float(omega),
        n_bins=n_bins,
        n_mated=int(m.size),
        n_non_mated=int(nm.size),
        n_nan_mated=n_nan_m,
        n_nan_non_mated=n_nan_nm,
        d_max=float(d_local[has_mated].max()),
        bin_edges=edges,
        bin_centers=centers,
        d_local=d_local,
        pdf_mated=pdf_m,
        pdf_non_mated=pdf_nm,
        likelihood_ratio=lr,
    )
