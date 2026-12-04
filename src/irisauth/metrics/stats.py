"""Testes estatísticos e resumos descritivos usados no E1 e no E2.

* :func:`wilcoxon_paired` — teste dos postos sinalizados de Wilcoxon para
  amostras pareadas (comparação de latências A x B medidas nas mesmas
  verificações), com tamanhos de efeito.
* :func:`summarize` / :func:`summarize_repetitions` / :func:`summarize_folds` —
  média e desvio padrão entre repetições, que na validação cruzada são os
  folds (estabilidade entre os 5 folds). Os folds compartilham indivíduos de
  treino: esses resumos são DESCRITIVOS, não estimativas de variância entre
  réplicas independentes.
* :func:`describe_latency` — resumo descritivo de latências (ms).
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

__all__ = [
    "wilcoxon_paired",
    "summarize",
    "summarize_repetitions",
    "summarize_folds",
    "describe_latency",
]


def _finite_pairs(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray, int]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"amostras pareadas com tamanhos diferentes: {x.shape} e {y.shape}")
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok], int((~ok).sum())


def wilcoxon_paired(
    x: Any,
    y: Any,
    alternative: str = "two-sided",
    *,
    hl_max_n: int = 5000,
) -> dict[str, Any]:
    """Teste de Wilcoxon pareado de ``x`` contra ``y`` (diferenças ``d = x - y``).

    Pares com valor não finito em qualquer lado são descartados (contados em
    ``n_dropped``). Diferenças nulas são descartadas do teste (método de
    Wilcoxon, ``zero_method="wilcox"``) e contadas em ``n_zero``. O valor-p
    vem de ``scipy.stats.wilcoxon`` (exato para amostras pequenas sem empates;
    aproximação normal com correção de empates nos demais casos).

    ``alternative``: ``"two-sided"``, ``"less"`` (x tende a ser MENOR que y)
    ou ``"greater"``.

    Tamanhos de efeito devolvidos:

    * ``rank_biserial`` — correlação bisserial por postos para pares
      (Kerby, 2014): ``(W+ - W-) / (W+ + W-)``, em [-1, 1]; positivo quando
      ``x > y`` predomina.
    * ``effect_size_r`` — ``|Z| / sqrt(n)`` com ``n`` = número de diferenças
      não nulas e ``Z`` da aproximação normal com correção de empates (sem
      correção de continuidade). Referência usual: 0,1 pequeno, 0,3 médio,
      0,5 grande.
    * ``median_diff`` — mediana das diferenças pareadas (inclui as nulas).
    * ``hodges_lehmann`` — pseudomediana (mediana das médias de Walsh) das
      diferenças, o estimador de localização associado ao teste. Calculada
      apenas se ``n <= hl_max_n`` (custo quadrático); caso contrário ``None``.

    Outras chaves: ``n`` (pares válidos), ``n_nonzero``, ``w_plus``,
    ``w_minus``, ``statistic`` (a estatística devolvida pelo scipy),
    ``z``, ``p_value``, ``method``, ``median_x``, ``median_y``,
    ``mean_diff``.
    """
    from scipy import stats

    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(f"alternative inválida: {alternative!r}")
    x, y, n_dropped = _finite_pairs(x, y)
    n = int(x.size)
    if n == 0:
        raise ValueError("nenhum par válido para o teste de Wilcoxon")
    d = x - y
    nz = d[d != 0.0]
    n_nz = int(nz.size)
    out: dict[str, Any] = {
        "test": "Wilcoxon signed-rank (pareado)",
        "alternative": alternative,
        "n": n,
        "n_dropped": n_dropped,
        "n_zero": n - n_nz,
        "n_nonzero": n_nz,
        "median_x": float(np.median(x)),
        "median_y": float(np.median(y)),
        "median_diff": float(np.median(d)),
        "mean_diff": float(d.mean()),
    }
    if n <= hl_max_n:
        iu = np.triu_indices(n)
        out["hodges_lehmann"] = float(np.median((d[iu[0]] + d[iu[1]]) / 2.0))
    else:
        out["hodges_lehmann"] = None
    if n_nz == 0:
        out.update(
            w_plus=0.0, w_minus=0.0, statistic=0.0, z=0.0, p_value=1.0,
            rank_biserial=0.0, effect_size_r=0.0,
            method="todas as diferenças são nulas (teste não aplicável)",
        )
        return out
    ranks = stats.rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    total = n_nz * (n_nz + 1) / 2.0
    mean_w = total / 2.0
    _, tie_counts = np.unique(np.abs(nz), return_counts=True)
    var_w = n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0 - float(
        (tie_counts**3 - tie_counts).sum()
    ) / 48.0
    z = (w_plus - mean_w) / math.sqrt(var_w) if var_w > 0 else 0.0
    res = stats.wilcoxon(nz, alternative=alternative, zero_method="wilcox", method="auto")
    out.update(
        w_plus=w_plus,
        w_minus=w_minus,
        statistic=float(res.statistic),
        z=float(z),
        p_value=float(res.pvalue),
        rank_biserial=float((w_plus - w_minus) / total),
        effect_size_r=float(abs(z) / math.sqrt(n_nz)),
        method="scipy.stats.wilcoxon(zero_method='wilcox', method='auto')",
    )
    return out


def summarize(values: Any) -> dict[str, float]:
    """Média, desvio padrão amostral (ddof=1), mediana, mínimo e máximo.

    Valores não finitos são ignorados (``n`` conta só os finitos e
    ``n_missing`` os demais). Com um único valor o desvio padrão é ``NaN``.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    finite = v[np.isfinite(v)]
    nan = float("nan")
    if finite.size == 0:
        return {"n": 0, "n_missing": int(v.size), "mean": nan, "std": nan,
                "median": nan, "min": nan, "max": nan}
    return {
        "n": int(finite.size),
        "n_missing": int(v.size - finite.size),
        "mean": float(finite.mean()),
        "std": float(finite.std(ddof=1)) if finite.size > 1 else nan,
        "median": float(np.median(finite)),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


def summarize_repetitions(table: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Aplica :func:`summarize` a cada métrica de ``{métrica: valores por repetição}``."""
    return {name: summarize(values) for name, values in table.items()}


def summarize_folds(table: Mapping[str, Mapping[Any, Any]]) -> dict[str, dict[str, Any]]:
    """Resumo descritivo entre folds de ``{métrica: {fold: valor}}``.

    Igual a :func:`summarize` por métrica, mais ``folds`` (os índices dos folds
    resumidos, em ordem crescente). Descritivo: os folds não são réplicas
    independentes (compartilham indivíduos de treino).
    """
    out: dict[str, dict[str, Any]] = {}
    for name, by_fold in table.items():
        folds = sorted(int(k) for k in by_fold)
        values = [by_fold[k] if k in by_fold else by_fold[str(k)] for k in folds]
        out[name] = {**summarize(values), "folds": folds}
    return out


def describe_latency(values_ms: Any, percentiles: Any = (50, 90, 95, 99)) -> dict[str, float]:
    """Resumo descritivo de latências em milissegundos.

    Devolve ``n``, ``mean``, ``std`` (ddof=1), ``min``, ``max`` e os percentis
    pedidos como ``p50``, ``p90``... Latências têm cauda longa: reporte a
    mediana (``p50``) junto com a média.
    """
    v = np.asarray(values_ms, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    out = {k: val for k, val in summarize(v).items() if k not in ("n_missing", "median")}
    for p in percentiles:
        key = f"p{p:g}"
        out[key] = float(np.percentile(v, p)) if v.size else float("nan")
    return out
