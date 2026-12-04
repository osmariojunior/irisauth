"""Métricas e estatística dos experimentos E1, E2 e E3.

Submódulos:

* :mod:`irisauth.metrics.biometric` — FMR, FNMR, EER, FNMR@FMR, curvas DET e ROC e AUC (ISO/IEC 19795-1).
* :mod:`irisauth.metrics.bootstrap` — bootstrap por indivíduos, diferença pareada e não inferioridade.
* :mod:`irisauth.metrics.stats` — Wilcoxon pareado e resumos entre repetições.
* :mod:`irisauth.metrics.unlinkability` — desvinculação D<->(s) e D<->sys (Gomez-Barrero et al., 2018).
* :mod:`irisauth.metrics.pad` — APCER/BPCER (ISO/IEC 30107-3).
* :mod:`irisauth.metrics.plots` — figuras (matplotlib, sem interface gráfica).
* :mod:`irisauth.metrics.benchmark` — CLI que mede tempo/memória do bootstrap em dados simulados.

Só :mod:`biometric` é importado aqui (depende apenas de numpy); os demais são
importados sob demanda para não carregar scipy/matplotlib sem necessidade.
"""

from irisauth.metrics.biometric import (
    FAR_FRR_NOTE,
    NAN_POLICIES,
    auc,
    auc_trapezoid,
    det_points,
    eer,
    eer_details,
    eer_with_threshold,
    error_rates,
    fmr_at_threshold,
    fnmr_at_fmr,
    fnmr_at_threshold,
    rates_at_threshold,
    roc_at_fmr,
    roc_points,
    split_scores,
    summarize_scores,
    threshold_at_fmr,
)

__all__ = [
    "FAR_FRR_NOTE",
    "NAN_POLICIES",
    "auc",
    "auc_trapezoid",
    "det_points",
    "eer",
    "eer_details",
    "eer_with_threshold",
    "error_rates",
    "fmr_at_threshold",
    "fnmr_at_fmr",
    "fnmr_at_threshold",
    "rates_at_threshold",
    "roc_at_fmr",
    "roc_points",
    "split_scores",
    "summarize_scores",
    "threshold_at_fmr",
]
