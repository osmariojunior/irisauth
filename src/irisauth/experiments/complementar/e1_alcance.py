"""C03 — E1: alcance da conclusão (curva inteira de operação, três estimandas, limiar a priori e suporte).

Análise COMPLEMENTAR e post hoc do bloco C03 (item M03) do plano
``docs/registros/plano_analises_complementares_20261119.md``. A especificação, que este módulo implementa
definição por definição, está em ``docs/registros/plano_analises_complementares_20261119/C03_e1_alcance.md``
e os parâmetros na seção ``e1_alcance`` de ``configs/complementar.yaml``. Nenhuma saída é teste de hipótese
nem muda decisão registrada em ``docs/protocolo.md``.

Mapa das definições (o número da definição está na docstring de cada função):

* 1 e 2 — população, convenções e linhas L1 a L7: :func:`vetores_das_linhas`, :func:`mascarar`;
* 3 — pareamentos P1 a P4 e L5: :func:`pareamento`, :func:`bootstrap_l5`, :func:`dados_k`;
* 4 — métricas: nomes em :func:`metricas_do_bloco` (o cálculo é de ``irisauth.metrics``);
* 5 — cruzamento com ``reject``: :func:`grade_cruzamento`, :func:`fa_tolerados`, :func:`funcionais_cruzamento`,
  :func:`faixa_seis_pontos`;
* 6 — suporte: :func:`contagens_no_limiar`, :func:`resumo_de_suporte`, :func:`fracao_dos_maiores`,
  :func:`agregar_suporte`, :func:`limite_30`;
* 7 — zero erro: :func:`limite_superior_zero`, :func:`texto_zero_fnmr`, :func:`texto_zero_fmr`;
* 8 e 9 — limiar a priori de A e de B: :func:`taxas_por_replica` (dependência D3) e
  :mod:`irisauth.experiments.complementar.validacao_b`;
* 10 — razão de EER: :func:`razao_eer`;
* 11 — interpolação entre ``reject`` e ``omit`` só para B: :func:`reponderar` (dependência D2),
  :func:`eer_ponderado`, :func:`piso_fnmr`, :func:`ponto_de_virada`;
* 12 — ablações e ResNet50 − A: :func:`executar` (seção "definição 12");
* 13 a 15 — tabelas, figura e unidades: :func:`linhas_estimandas`, :func:`figura_det`, formatação ``fmt_*``;
* leitura prevista (R1 a R9): funções ``frase_*``.

Execução oficial (cópia congelada, os cinco folds)::

    scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.complementar.e1_alcance --config configs/full.yaml

Rascunho (``--folds`` só é aceito com ``--rascunho``)::

    .venv/bin/python -m irisauth.experiments.complementar.e1_alcance --config configs/full.yaml \
        --rascunho <pasta> --folds 0
"""
from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.config import load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.complementar import comum, validacao_b
from irisauth.metrics import biometric, bootstrap
from irisauth.metrics.bootstrap import Estimate, fnmr_at_fmr_name, percentile_ci

MODULO = "e1_alcance"
DESCRICAO = "E1: alcance da conclusão — curva de operação, três estimandas, limiar a priori e suporte (C03)"
log = logging.getLogger("irisauth.experiments.complementar.e1_alcance")

LINHAS = ("L1", "L2", "L3", "L4", "L5", "L6", "L7")
DESCRICAO_LINHA = {
    "L1": "A, todos os pares",
    "L2": "B com reject",
    "L3": "B nos pares que compara",
    "L4": "A nos pares em comum",
    "L5": "A nos pares que B não compara (complemento)",
    "L6": "ResNet50, todos os pares (exploratória)",
    "L7": "ResNet50 nos pares em comum (exploratória)",
}
LINHAS_EXPLORATORIAS = ("L6", "L7")
ROTULO_ESTIMANDA = {
    "sistema_de_captura_unica": "sistema de captura única",
    "comparador_pares_em_comum": "comparador (pares em comum)",
    "pares_que_b_nao_compara": "pares que B não compara (só A)",
}
ORIGEM_TEXTO = {
    "analise_registrada": "análise registrada (9.2 e 9.3)",
    "sensibilidade_registrada": "sensibilidade registrada (9.3, pares em comum)",
    "desfecho_registrado": "desfecho registrado (9.1), publicado",
    "descritivo_publicado": "descritivo publicado",
    "post_hoc": "post hoc",
}
SITUACOES = {
    "S1": "A menor em toda a faixa",
    "S2": "A não menor em nenhum ponto",
    "S3": "cruzamento único, A menor acima",
    "S4": "cruzamento único, A menor abaixo",
    "S5": "cruzamento não único",
}
SEM_F_SUP = "indefinido (A não menor em 1%)"
ABAIXO_DO_MENOR = "abaixo de 0,001%"
NAO_ATINGIDO = "não atingido em [0; 1]"
ATINGIDO_EM_ZERO = "atingido já em r = 0"
CSV_E1 = "results/full/e1/csv"


# ============================================================================
# Utilidades puras
# ============================================================================

def mascarar(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Definição 3 (notação): ``numpy.where(m, nan, x)``."""
    return np.where(m, np.nan, x)


def metricas_do_bloco(params: Mapping[str, Any]) -> tuple[str, ...]:
    """Definição 4: METRICAS = (``eer``, ``fnmr@fmr=0.01``, ``fnmr@fmr=0.001``, ``fnmr@fmr=0.0001``,
    ``fnmr@fmr=1e-05``, ``auc``), nomes de ``bootstrap.fnmr_at_fmr_name``."""
    nomes = tuple(str(m) for m in params["metricas_bootstrap"])
    esperado = ("eer", *(fnmr_at_fmr_name(f) for f in params["fmr_relatados"]), "auc")
    if nomes != esperado:
        raise comum.ErroComplementar(f"metricas_bootstrap {nomes} não correspondem a fmr_relatados {esperado}")
    return nomes


def desvio_maximo(obtido: Any, esperado: Any) -> float:
    """Dependência D1: desvio máximo absoluto entre dois vetores (``inf`` se os ausentes não coincidem)."""
    a = np.asarray(obtido, dtype=np.float64).ravel()
    b = np.asarray(esperado, dtype=np.float64).ravel()
    if a.shape != b.shape:
        return float("inf")
    na, nb = np.isnan(a), np.isnan(b)
    if np.any(na != nb):
        return float("inf")
    if not np.any(~na):
        return 0.0
    return float(np.max(np.abs(a[~na] - b[~na])))


def vetores_iguais(obtido: Any, esperado: Any) -> bool:
    """Dependência D1: ``numpy.array_equal(..., equal_nan=True)``."""
    a = np.asarray(obtido, dtype=np.float64)
    b = np.asarray(esperado, dtype=np.float64)
    return bool(a.shape == b.shape and np.array_equal(a, b, equal_nan=True))


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produto de matrizes sem os avisos espúrios do BLAS do macOS (mesma ideia de ``bootstrap._matmul``)."""
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("produto de matrizes com resultado não finito")
    return out


def escopo_fold(fold: int) -> str:
    return f"fold{int(fold)}"


ESCOPO_AGREGADO = "agregado"


def rotulo_escopo(escopo: str, n_folds_agregados: int) -> str:
    """Rótulo do escopo nos relatórios: ``Fold 1`` a ``Fold 5`` ou o agregado."""
    if escopo == ESCOPO_AGREGADO:
        return f"Agregado ({n_folds_agregados} fold{'s' if n_folds_agregados != 1 else ''})"
    return comum.rotulo_fold(int(escopo.replace("fold", "")))


# ============================================================================
# Definições 1 e 2: linhas
# ============================================================================

def vetores_das_linhas(s_a: np.ndarray, s_b: np.ndarray, s_r: np.ndarray | None) -> dict[str, tuple[np.ndarray, str]]:
    """Definição 2: o vetor de escores e a política de cada linha, com ``m = isnan(sB)``.

    L1 = sA (``reject``); L2 = sB (``reject``); L3 = sB (``omit``, igual aos pares em comum porque A não tem
    escore ausente); L4 = sA mascarado onde m (``omit``); L5 = sA ausente onde ~m (``omit``, complemento);
    L6 e L7 = a ResNet50 nos papéis de L1 e de L4.
    """
    m = np.isnan(s_b)
    out = {
        "L1": (s_a, "reject"),
        "L2": (s_b, "reject"),
        "L3": (s_b, "omit"),
        "L4": (mascarar(s_a, m), "omit"),
        "L5": (np.where(~m, np.nan, s_a), "omit"),
    }
    if s_r is not None:
        out["L6"] = (s_r, "reject")
        out["L7"] = (mascarar(s_r, m), "omit")
    return out


# ============================================================================
# Definição 3: pareamentos
# ============================================================================

def dados_k(x: np.ndarray, y: np.ndarray, label: np.ndarray, subj_a: np.ndarray, subj_b: np.ndarray,
            subjects: np.ndarray) -> dict:
    """Definição 3: dados_k(x, y) = {score_a: x, score_b: y, label, subj_a, subj_b, subjects}."""
    return {"score_a": x, "score_b": y, "label": label, "subj_a": subj_a, "subj_b": subj_b, "subjects": subjects}


def pareamento(dados: Mapping[int, Mapping[str, Any]], metricas: Sequence[str], n_boot: int, semente: int,
               ci_level: float, politica: str, n_folds: int):
    """Definição 3: ``paired_bootstrap_folds(dados, metrics, n_boot, seed, ci_level, nan_policy, "independent", n_folds)``."""
    return bootstrap.paired_bootstrap_folds(
        dados, metrics=tuple(metricas), n_boot=int(n_boot), seed=int(semente), ci_level=float(ci_level),
        nan_policy=politica, mode="independent", n_folds=int(n_folds),
    )


def bootstrap_l5(entradas: Mapping[int, Mapping[str, Any]], metricas: Sequence[str], n_boot: int, semente: int,
                 ci_level: float, n_folds: int, n_subjects: int):
    """Definição 3 (L5): ``bootstrap_metrics(sA_c, ..., nan_policy="omit", n_subjects=200)`` por fold, com
    ``sA_c = where(~m, nan, sA)`` e a semente ``fold_bootstrap_seeds(20261215, 5)[k]``; agregado por
    ``aggregate_folds(..., mode="independent", n_folds=5)``.

    ``entradas[k]`` traz ``score`` (já sA_c), ``label``, ``subj_a`` e ``subj_b``.
    """
    sementes = bootstrap.fold_bootstrap_seeds(int(semente), int(n_folds))
    resultados = {}
    for k in sorted(entradas):
        e = entradas[k]
        resultados[k] = bootstrap.bootstrap_metrics(
            e["score"], e["label"], e["subj_a"], e["subj_b"], metrics=tuple(metricas), n_boot=int(n_boot),
            seed=sementes[k], ci_level=float(ci_level), nan_policy="omit", n_subjects=int(n_subjects),
        )
    agregado = bootstrap.aggregate_folds(resultados, mode="independent", n_folds=int(n_folds))
    return resultados, agregado


def niveis_do_pareamento(resultado, grupos: Sequence[str] = ("a", "b", "diff")) -> dict[str, dict[str, dict[str, Estimate]]]:
    """``{escopo: {grupo: {métrica: Estimate}}}`` de um pareamento (folds e agregado)."""
    por_fold, agregado = resultado
    out: dict[str, dict[str, dict[str, Estimate]]] = {}
    for k, res in sorted(por_fold.items()):
        if isinstance(res, bootstrap.PairedBootstrapResult):
            out[escopo_fold(k)] = {"a": res.a, "b": res.b, "diff": res.diff}
        else:
            out[escopo_fold(k)] = {"value": res.estimates}
    out[ESCOPO_AGREGADO] = {g: agregado.groups[g] for g in agregado.groups}
    return {e: {g: v for g, v in gs.items() if g in grupos or g == "value"} for e, gs in out.items()}


# ============================================================================
# Definição 5: cruzamento das curvas com reject
# ============================================================================

def fa_tolerados(f: float, n_impostor: int) -> int:
    """Definição 5: j(f) = ⌊f·N·(1 + FMR_REL_TOL)⌋, falsos aceites tolerados no ponto f."""
    return int(math.floor(float(f) * int(n_impostor) * (1.0 + biometric.FMR_REL_TOL)))


def grade_cruzamento(n_impostor: int, fmr_min: float = 1e-5, fmr_max: float = 1e-2) -> np.ndarray:
    """Definição 5: G = {fmr_min} ∪ {j/N : ⌈fmr_min·N⌉ ≤ j ≤ ⌊fmr_max·N⌋}, em ordem crescente.

    Com N = 7.960.000 são 79.522 pontos. Como L1, L2 e L6 têm o mesmo denominador N, a FNMR no limiar
    conservador só muda em f = j/N, e os valores em G são todos os que a diferença assume em [fmr_min; fmr_max].
    """
    n = int(n_impostor)
    j0 = int(math.ceil(float(fmr_min) * n))
    j1 = int(math.floor(float(fmr_max) * n))
    js = np.arange(j0, j1 + 1, dtype=np.float64)
    return np.unique(np.concatenate([[float(fmr_min)], js / n]))


def funcionais_cruzamento(d: np.ndarray, grade: np.ndarray, n_impostor: int) -> dict:
    """Definição 5: funcionais de D(f) = FNMR_L1(f) − FNMR_L2(f) sobre a grade em ordem crescente.

    I(f) = 1 se D(f) ≥ 0 (o empate conta contra A). f× = max{f : I = 1} (com j× = j(f×)); f⁻ = min{f : I = 0};
    t = número de pares de pontos consecutivos em que I muda. Situação: S1 (nenhum I = 1), S2 (nenhum I = 0),
    S3 (t = 1 e I no maior ponto = 0), S4 (t = 1 e I no maior ponto = 1), S5 (t ≥ 2).
    """
    d = np.asarray(d, dtype=np.float64)
    grade = np.asarray(grade, dtype=np.float64)
    if d.shape != grade.shape or d.size == 0:
        raise ValueError("D e a grade precisam ter o mesmo tamanho (> 0)")
    if not np.all(np.isfinite(d)):
        raise ValueError("D(f) não finito na grade do cruzamento")
    if np.any(np.diff(grade) <= 0):
        raise ValueError("a grade do cruzamento tem de ser estritamente crescente")
    ind = d >= 0.0
    tem1, tem0 = bool(ind.any()), bool((~ind).any())
    trocas = int(np.count_nonzero(ind[1:] != ind[:-1]))
    if not tem1:
        situacao = "S1"
    elif not tem0:
        situacao = "S2"
    elif trocas == 1:
        situacao = "S4" if bool(ind[-1]) else "S3"
    else:
        situacao = "S5"
    f_cruz = float(grade[ind].max()) if tem1 else float("nan")
    return {
        "situacao": situacao,
        "fmr_cruzamento": f_cruz,
        "fa_tolerados_cruzamento": fa_tolerados(f_cruz, n_impostor) if tem1 else None,
        "fmr_primeira_a_menor": float(grade[~ind].min()) if tem0 else float("nan"),
        "trocas_de_sinal": trocas,
    }


def faixa_seis_pontos(alvos: Sequence[float], d: Sequence[float]) -> tuple[Any, Any]:
    """Definição 5 (localização em seis pontos): ``(f_inf, f_sup)`` na grade T6.

    f_sup é o menor ponto de T6 em que D < 0 nele e em todos os pontos maiores; f_inf é o ponto de T6
    imediatamente abaixo. Se D(1%) ≥ 0, f_sup (e f_inf) ficam "indefinido (A não menor em 1%)"; se
    f_sup = 0,001%, f_inf = "abaixo de 0,001%".
    """
    pares = sorted(zip((float(a) for a in alvos), (float(x) for x in d)), key=lambda p: -p[0])
    if not pares or not (pares[0][1] < 0.0):
        return SEM_F_SUP, SEM_F_SUP
    i = 0
    while i + 1 < len(pares) and pares[i + 1][1] < 0.0:
        i += 1
    f_sup = pares[i][0]
    f_inf = pares[i + 1][0] if i + 1 < len(pares) else ABAIXO_DO_MENOR
    return f_inf, f_sup


def nome_coluna_d(alvo: float) -> str:
    """``d_1``, ``d_0_1``, ``d_0_05``, ``d_0_02``, ``d_0_01``, ``d_0_001`` (alvo em %)."""
    return "d_" + f"{100.0 * float(alvo):g}".replace(".", "_")


# ============================================================================
# Definição 6 e dependência D3: contagens num limiar
# ============================================================================

@dataclass
class Estrutura:
    """Genuínos e impostores de um conjunto de pares, com o indivíduo e o par de indivíduos de cada um."""

    n_subjects: int
    gen: np.ndarray          # bool, label == 1
    imp: np.ndarray          # bool, label == 0
    g_subj: np.ndarray       # int64, indivíduo de cada genuíno
    i_par: np.ndarray        # int64, lo·S + hi de cada impostor (par não ordenado {subj_a, subj_b})

    @classmethod
    def de_pares(cls, label: np.ndarray, subj_a: np.ndarray, subj_b: np.ndarray, n_subjects: int) -> "Estrutura":
        label = np.asarray(label)
        gen, imp = label == 1, label == 0
        if not np.all(gen | imp):
            raise ValueError("label deve conter apenas 0 e 1")
        a, b = np.asarray(subj_a), np.asarray(subj_b)
        if np.any(a[gen] != b[gen]) or np.any(a[imp] == b[imp]):
            raise ValueError("pares genuínos entre indivíduos diferentes ou impostores do mesmo indivíduo")
        lo = np.minimum(a[imp], b[imp]).astype(np.int64)
        hi = np.maximum(a[imp], b[imp]).astype(np.int64)
        S = int(n_subjects)
        return cls(n_subjects=S, gen=gen, imp=imp, g_subj=a[gen].astype(np.int64), i_par=lo * S + hi)


@dataclass
class Contagens:
    """Contagens num limiar fixo t (definição 6 e dependência D3).

    ``fnm_s``/``g_s``: por indivíduo s, as FNM e os genuínos no denominador. ``fa_su``/``i_su``: matrizes
    S × S simétricas (diagonal nula) com os falsos aceites e os impostores no denominador de cada par de
    indivíduos {s, u}. ``fa_direto``: impostores com escore ≥ t contados direto no vetor (controle C18).
    """

    fnm_s: np.ndarray
    g_s: np.ndarray
    fa_su: np.ndarray
    i_su: np.ndarray
    fa_direto: int


def contagens_no_limiar(score: np.ndarray, est: Estrutura, politica: str, limiar: float) -> Contagens:
    """Definição 6 / D3: contagens por indivíduo e por par de indivíduos num limiar t (aceita se escore ≥ t).

    Genuínos no denominador: todos em ``reject``, só os com escore em ``omit``. FNM: genuínos com escore < t,
    mais os sem escore em ``reject``. Impostores no denominador: todos em ``reject`` (os sem escore nunca são
    aceitos), só os com escore em ``omit``. FA: impostores com escore ≥ t.
    """
    if politica not in biometric.NAN_POLICIES:
        raise ValueError(f"política inválida: {politica!r}")
    s = np.asarray(score, dtype=np.float64)
    t = float(limiar)
    if math.isnan(t):
        raise ValueError("limiar NaN")
    S = est.n_subjects
    gs = s[est.gen]
    g_nan = np.isnan(gs)
    with np.errstate(invalid="ignore"):
        abaixo = gs < t
    if politica == "reject":
        g_den = np.ones(gs.size, dtype=bool)
        g_fnm = g_nan | abaixo
    else:
        g_den = ~g_nan
        g_fnm = abaixo & ~g_nan
    g_s = np.bincount(est.g_subj[g_den], minlength=S).astype(np.float64)
    fnm_s = np.bincount(est.g_subj[g_fnm], minlength=S).astype(np.float64)
    is_ = s[est.imp]
    i_nan = np.isnan(is_)
    with np.errstate(invalid="ignore"):
        aceito = is_ >= t
    aceito &= ~i_nan
    i_den = np.ones(is_.size, dtype=bool) if politica == "reject" else ~i_nan
    i_su = np.bincount(est.i_par[i_den], minlength=S * S).astype(np.float64).reshape(S, S)
    fa_su = np.bincount(est.i_par[aceito], minlength=S * S).astype(np.float64).reshape(S, S)
    return Contagens(fnm_s=fnm_s, g_s=g_s, fa_su=fa_su + fa_su.T, i_su=i_su + i_su.T,
                     fa_direto=int(np.count_nonzero(aceito)))


def fracao_dos_maiores(fa_por_par: np.ndarray, n: int = 10) -> float:
    """Definição 6: soma dos FA dos n pares de indivíduos com mais FA dividida por FA (1 se p_FA ≤ n; NaN se FA = 0)."""
    v = np.asarray(fa_por_par, dtype=np.float64).ravel()
    total = float(v.sum())
    if total == 0.0:
        return float("nan")
    positivos = v[v > 0]
    if positivos.size <= int(n):
        return 1.0
    return float(np.sort(positivos)[::-1][: int(n)].sum() / total)


def resumo_de_suporte(c: Contagens, n_maiores: int = 10, minimo: int = 30) -> dict:
    """Definição 6: I_den, pares no denominador, FA, FMR realizada, p_FA, fração dos 10 maiores, G_den,
    indivíduos no denominador, FNM, indivíduos com FNM, FNMR e o suporte suficiente (p_FA ≥ 30)."""
    S = c.g_s.size
    iu = np.triu_indices(S, 1)
    fa_pares = c.fa_su[iu]
    i_pares = c.i_su[iu]
    fa = float(fa_pares.sum())
    i_den = float(i_pares.sum())
    g_den = float(c.g_s.sum())
    fnm = float(c.fnm_s.sum())
    p_fa = int(np.count_nonzero(fa_pares > 0))
    return {
        "impostores_denominador": int(i_den),
        "pares_individuos_denominador": int(np.count_nonzero(i_pares > 0)),
        "falsos_aceites": int(fa),
        "fmr_realizada": fa / i_den if i_den > 0 else float("nan"),
        "pares_individuos_fa": p_fa,
        "fracao_10_maiores": fracao_dos_maiores(fa_pares, n_maiores),
        "genuinos_denominador": int(g_den),
        "individuos_denominador": int(np.count_nonzero(c.g_s > 0)),
        "fnm": int(fnm),
        "individuos_com_fnm": int(np.count_nonzero(c.fnm_s > 0)),
        "fnmr": fnm / g_den if g_den > 0 else float("nan"),
        "suporte_suficiente": bool(p_fa >= int(minimo)),
        "_fa_pares": fa_pares,
    }


def agregar_suporte(por_fold: Sequence[Mapping[str, Any]], n_maiores: int = 10) -> dict:
    """Definição 6 (agregado): contagens somadas nos folds (blocos disjuntos), fração dos 10 maiores sobre a
    união, taxas pela média dos folds (definição 1), suporte suficiente só se todos os folds tiverem, e a
    soma dos p_FA."""
    if not por_fold:
        raise ValueError("nenhum fold para agregar")
    soma = {k: int(sum(int(r[k]) for r in por_fold)) for k in (
        "impostores_denominador", "pares_individuos_denominador", "falsos_aceites", "pares_individuos_fa",
        "genuinos_denominador", "individuos_denominador", "fnm", "individuos_com_fnm")}
    uniao = np.concatenate([np.asarray(r["_fa_pares"], dtype=np.float64) for r in por_fold])
    return {
        **soma,
        "fmr_realizada": float(np.mean([r["fmr_realizada"] for r in por_fold])),
        "fnmr": float(np.mean([r["fnmr"] for r in por_fold])),
        "fracao_10_maiores": fracao_dos_maiores(uniao, n_maiores),
        "suporte_suficiente": bool(all(r["suporte_suficiente"] for r in por_fold)),
        "soma_p_fa": soma["pares_individuos_fa"],
        "menor_p_fa_fold": int(min(int(r["pares_individuos_fa"]) for r in por_fold)),
    }


def limite_30(score: np.ndarray, est: Estrutura, politica: str, minimo: int = 30) -> dict:
    """Definição 6 (f₃₀): t₃₀ é o maior escore impostor observado s tal que os impostores com escore ≥ s
    venham de pelo menos 30 pares de indivíduos distintos; f₃₀ = (impostores com escore ≥ t₃₀) / I_den.

    É o menor alvo f com p_FA(f) ≥ 30, sem grade. Se os impostores com escore vêm de menos de 30 pares,
    t₃₀ e f₃₀ ficam ausentes.
    """
    s = np.asarray(score, dtype=np.float64)[est.imp]
    finito = ~np.isnan(s)
    i_den = int(s.size) if politica == "reject" else int(finito.sum())
    valores = s[finito]
    pares = est.i_par[finito]
    ordem = np.argsort(-valores, kind="stable")
    desc = valores[ordem]
    _, primeira = np.unique(pares[ordem], return_index=True)
    if primeira.size < int(minimo):
        return {"limiar_t30": float("nan"), "falsos_aceites_t30": None, "f30": float("nan"), "pares_t30": None}
    i = int(np.partition(primeira, int(minimo) - 1)[int(minimo) - 1])
    t30 = float(desc[i])
    aceitos = valores >= t30
    return {
        "limiar_t30": t30,
        "falsos_aceites_t30": int(np.count_nonzero(aceitos)),
        "f30": float(np.count_nonzero(aceitos)) / i_den if i_den else float("nan"),
        "pares_t30": int(np.unique(pares[aceitos]).size),
    }


def taxas_por_replica(c: Contagens, multiplicidades: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dependência D3 (definições 8 e 9): FMR e FNMR num limiar fixo em cada réplica, por produtos de matrizes.

    FNMR_b = Σ_s M_bs·FNM_s / Σ_s M_bs·G_s e FMR_b = Σ_{s<u} M_bs·M_bu·FA_su / Σ_{s<u} M_bs·M_bu·I_su. As somas
    em s < u saem de ½·Σ_s M_bs·(A·M_b)_s com A simétrica de diagonal nula; com multiplicidades e contagens
    inteiras as contas são exatas em float64. Réplica sem massa vira ausente. Com M = 1 reproduz
    ``biometric.rates_at_threshold`` (controle C15).
    """
    M = np.asarray(multiplicidades, dtype=np.float64)
    if M.ndim != 2 or M.shape[1] != c.g_s.size:
        raise ValueError(f"multiplicidades com formato {M.shape}; esperado (R, {c.g_s.size})")
    num_g = _matmul(M, c.fnm_s)
    den_g = _matmul(M, c.g_s)
    num_i = 0.5 * np.einsum("rs,rs->r", _matmul(M, c.fa_su), M)
    den_i = 0.5 * np.einsum("rs,rs->r", _matmul(M, c.i_su), M)
    with np.errstate(invalid="ignore", divide="ignore"):
        fnmr = np.where(den_g > 0, num_g / np.where(den_g > 0, den_g, 1.0), np.nan)
        fmr = np.where(den_i > 0, num_i / np.where(den_i > 0, den_i, 1.0), np.nan)
    return fmr, fnmr


# ============================================================================
# Definição 7: zero erro
# ============================================================================

def limite_superior_zero(m: int, alfa: float = 0.05) -> float:
    """Definição 7: LS = 1 − alfa^(1/m), limite exato unilateral de Clopper-Pearson com 0 sucessos em m."""
    if int(m) < 1:
        return float("nan")
    return 1.0 - float(alfa) ** (1.0 / int(m))


def fmt_int(n: Any) -> str:
    return common.fmt_int(n)


def texto_zero_fnmr(n: int, m: int, ls: float) -> str:
    """Definição 7: "0 em n comparações genuínas de m indivíduos", com o limite e a ressalva."""
    return (f"0 em {fmt_int(n)} comparações genuínas de {fmt_int(m)} indivíduos; limite superior unilateral de "
            f"95% = {fmt_pct(ls)}% (limite exato de Clopper-Pearson para a probabilidade de um indivíduo ter ao "
            "menos uma FNM; limita também a FNMR média por indivíduo, com cada indivíduo de mesmo peso; não é "
            "limite exato da FNMR por comparação quando o número de genuínos varia entre indivíduos)")


def texto_zero_fmr(n: int, m: int, ls: float) -> str:
    """Definição 7 (FMR com FA = 0): mesma fórmula com m pares de indivíduos, só como referência."""
    return (f"0 em {fmt_int(n)} comparações impostoras de {fmt_int(m)} pares de indivíduos; limite de referência "
            f"= {fmt_pct(ls)}% (só referência: os pares de indivíduos compartilham indivíduos)")


TEXTO_EER_ZERO = "separação completa dos escores válidos"


# ============================================================================
# Definição 10: razão de EER
# ============================================================================

def razao_eer(a: Estimate, b: Estimate, ci_level: float) -> dict:
    """Definição 10: R = EER(A)/EER(B) e as réplicas como razão das réplicas; denominador 0 vira ausente.

    No agregado, ``a`` e ``b`` são os Estimate agregados (estimativa = média dos folds; réplica = média das
    réplicas dos folds), de modo que R é a razão das médias. Sem IC se alguma réplica tiver denominador 0.
    """
    num = np.asarray(a.samples, dtype=np.float64)
    den = np.asarray(b.samples, dtype=np.float64)
    zero = den == 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(zero, np.nan, num / np.where(zero, 1.0, den))
    n_zero = int(np.count_nonzero(zero))
    if n_zero:
        lo, hi = float("nan"), float("nan")
    else:
        lo, hi = percentile_ci(r, ci_level)
    return {
        "eer_a": float(a.estimate), "eer_b": float(b.estimate),
        "razao": float(a.estimate) / float(b.estimate) if float(b.estimate) != 0.0 else float("nan"),
        "ic_inferior": lo, "ic_superior": hi, "replicas_com_denominador_zero": n_zero,
    }


# ============================================================================
# Definição 11 e dependência D2: interpolação entre reject e omit
# ============================================================================

def peso_da_grade(p: int) -> float:
    """Definição 11: w = (100 − p)/100 em float64."""
    return (100 - int(p)) / 100.0


def reponderar(ps: bootstrap.PairScoreSet, w: float) -> bootstrap.PairScoreSet:
    """Dependência D2: cópia rasa do ``PairScoreSet`` construído com ``reject`` em que cada comparação
    impossível pesa w.

    Com nan0, pnan0 e tot0 as massas originais: ``_g_nan_count`` = w·nan0; ``_g_total_count`` =
    ``_g_fin_count`` + ``_g_nan_count``; ``_pair_nan`` = w·pnan0; ``_pair_total`` = (tot0 − pnan0) +
    ``_pair_nan``. Nada em ``irisauth.metrics`` é alterado. (Atributos privados: a cópia congelada fixa a
    versão dos nomes.)
    """
    if ps.nan_policy != "reject":
        raise ValueError("reponderar exige o PairScoreSet construído com nan_policy='reject'")
    w = float(w)
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"peso fora de [0, 1]: {w}")
    nan0 = ps._g_nan_count
    pnan0 = ps._pair_nan
    tot0 = ps._pair_total
    novo = copy.copy(ps)
    novo._g_nan_count = w * nan0
    novo._g_total_count = ps._g_fin_count + novo._g_nan_count
    novo._pair_nan = w * pnan0
    novo._pair_total = (tot0 - pnan0) + novo._pair_nan
    return novo


def pesos_das_comparacoes(scores: np.ndarray, w: float) -> np.ndarray:
    """Definição 11: peso 1 para cada comparação com escore e w para cada comparação impossível."""
    s = np.asarray(scores, dtype=np.float64)
    return np.where(np.isnan(s), float(w), 1.0)


def eer_ponderado(genuine: np.ndarray, impostor: np.ndarray, w: float) -> float:
    """Definição 11: EER_B(p) = ``biometric.eer(gen_B, imp_B, "reject", genuine_weights=wg, impostor_weights=wi)``."""
    return float(biometric.eer(genuine, impostor, "reject", genuine_weights=pesos_das_comparacoes(genuine, w),
                               impostor_weights=pesos_das_comparacoes(impostor, w)))


def piso_fnmr(g0: int, g1: int, w: float) -> float:
    """Definição 11: piso de FNMR de B = w·g₀/(g₁ + w·g₀)."""
    den = int(g1) + float(w) * int(g0)
    return float(w) * int(g0) / den if den > 0 else float("nan")


def ponto_de_virada(rs: Sequence[float], limites_superiores: Sequence[float], delta: float) -> tuple[float | None, str]:
    """Definição 11: r* = menor r da grade com limite superior do IC de D(r) ≥ δ.

    Devolve ``(r*, texto)``: ``(None, "não atingido em [0; 1]")`` se nenhum r atinge δ e
    ``(0.0, "atingido já em r = 0")`` se já atinge em r = 0.
    """
    for r, lim in sorted(zip((float(x) for x in rs), (float(y) for y in limites_superiores))):
        if math.isfinite(lim) and lim >= float(delta):
            return r, (ATINGIDO_EM_ZERO if r == 0.0 else fmt_num(r, 2))
    return None, NAO_ATINGIDO


# ============================================================================
# Formatação (definição 15) e frases da leitura prevista
# ============================================================================

def _finito(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


def fmt_num(x: Any, casas: int = 2) -> str:
    return common.fmt_num(x, casas)


def fmt_pct(x: Any, casas: int = 2) -> str:
    """Taxa em % (sem o símbolo), com ``casas`` casas: 2 nas taxas, 3 na FMR realizada."""
    return common.fmt_pct(x, casas)


def fmt_pp(x: Any) -> str:
    """Diferença em p.p. com 2 casas."""
    return common.fmt_num(100.0 * float(x), 2) if _finito(x) else "n/d"


def fmt_sig3_pct(f: Any) -> str:
    """f× e f⁻ em % com 3 algarismos significativos."""
    if not _finito(f):
        return "n/d"
    texto = f"{100.0 * float(f):#.3g}"
    if "e" in texto:
        texto = f"{100.0 * float(f):.3e}"
    return texto.rstrip(".").replace(".", ",")


def fmt_alvo(f: float) -> str:
    """Alvo de FMR em % (``0,01%``)."""
    return f"{100.0 * float(f):g}".replace(".", ",") + "%"


def fmt_ic(lo: Any, hi: Any, fmt=fmt_pct) -> str:
    return f"[{fmt(lo)}; {fmt(hi)}]"


def frase_sinal(lo: Any, hi: Any) -> str:
    """R1: as três frases de sinal do intervalo da diferença."""
    if not (_finito(lo) and _finito(hi)):
        return "intervalo não calculado"
    if float(hi) < 0.0:
        return "o intervalo da diferença fica inteiro abaixo de zero"
    if float(lo) > 0.0:
        return "o intervalo da diferença fica inteiro acima de zero"
    return "o intervalo não define o sinal da diferença"


def frase_nominal(lo: Any, hi: Any, nominal: float) -> str:
    """R5: posição do IC da FMR de teste em relação ao nominal."""
    if not (_finito(lo) and _finito(hi)):
        return "intervalo não calculado"
    if float(lo) > float(nominal):
        return "o intervalo fica inteiro acima do nominal"
    if float(hi) < float(nominal):
        return "o intervalo fica inteiro abaixo do nominal"
    return "o intervalo inclui o nominal"


def frase_um(lo: Any, hi: Any) -> str:
    """R6: o intervalo da razão inclui ou não 1."""
    if not (_finito(lo) and _finito(hi)):
        return "sem intervalo"
    return "o intervalo inclui 1" if float(lo) <= 1.0 <= float(hi) else "o intervalo não inclui 1"


def frase_suporte_baixo(p: int, q: int) -> str:
    """R1: "valor com suporte de p pares de indivíduos (menor fold: q); intervalo não interpretado"."""
    return f"valor com suporte de {fmt_int(p)} pares de indivíduos (menor fold: {fmt_int(q)}); intervalo não interpretado"


def frase_r2(cz: Mapping[str, Any], folds_fx: Sequence[float], n_folds: int = 5) -> str:
    """R2: cruzamento com ``reject`` na curva média (agregado), conforme a situação.

    DESVIO DA ESPECIFICAÇÃO: na situação S4 ("cruzamento único, A menor abaixo"), a frase prevista
    "a FNMR de A é menor só abaixo de f⁻ ≈ y%" é inconsistente com a definição 5: em S4, I = 0 nos pontos
    baixos e I = 1 nos altos, de modo que f⁻ = min{f : I = 0} é o menor ponto da grade (0,001%) e não localiza
    o cruzamento, e nenhum funcional definido o localiza. A frase de S4 não é escrita com número: fica o
    registro da situação e a remissão à tabela e à grade de seis pontos.
    """
    media = "na média dos cinco folds" if int(n_folds) == 5 else f"na média dos {int(n_folds)} folds deste rascunho"
    pre = f"Com `reject`, {media}, "
    s = cz["situacao"]
    fx = fmt_sig3_pct(cz["fmr_cruzamento"]) + "%"
    fm = fmt_sig3_pct(cz["fmr_primeira_a_menor"]) + "%"
    finitos = [f for f in folds_fx if _finito(f)]
    if s == "S3":
        faixa = (f" (por fold, f× de {fmt_sig3_pct(min(finitos))}% a {fmt_sig3_pct(max(finitos))}%)" if finitos else "")
        texto = (f"{pre}a FNMR de A é menor que a de B em toda FMR acima de f× ≈ {fx} (até 1%) e não é menor em "
                 f"nenhuma FMR de 0,001% até f×{faixa}.")
    elif s == "S5":
        texto = (f"{pre}a FNMR de A é menor em toda FMR acima de f× ≈ {fx}; abaixo de f⁻ ≈ {fm}, não é menor em "
                 f"nenhum ponto; entre as duas, o sinal muda {cz['trocas_de_sinal']} vezes (cruzamento não único).")
    elif s == "S1":
        texto = f"{pre}a FNMR de A é menor em toda a faixa de 0,001% a 1%."
    elif s == "S2":
        texto = f"{pre}em nenhum ponto da faixa a FNMR de A é menor."
    else:  # S4 — ver o desvio declarado na docstring
        texto = (f"{pre}a situação é S4 ({SITUACOES['S4']}); a frase prevista com f⁻ não é escrita porque, nesta "
                 "situação, f⁻ é o menor ponto da grade e não localiza o cruzamento (desvio declarado); ver a "
                 "tabela do cruzamento e a grade de seis pontos.")
    f_inf, f_sup = cz["faixa_inf"], cz["faixa_sup"]
    texto += f" Na grade de seis pontos: entre {_texto_ponto(f_inf)} e {_texto_ponto(f_sup)}."
    return texto + " Com `reject`, os impostores sem escore de B ficam no denominador da FMR."


def _texto_ponto(f: Any) -> str:
    return fmt_alvo(f) if _finito(f) else str(f)


# ============================================================================
# Estruturas de execução
# ============================================================================

@dataclass
class DadosFold:
    """Entradas de um fold: pares de teste, escores de A, B e ResNet50 e os metadados."""

    fold: int
    pairset: str
    label: np.ndarray
    subj_a: np.ndarray
    subj_b: np.ndarray
    subjects: np.ndarray
    meta_pares: dict
    pairs_sha256: str
    s_a: np.ndarray
    s_b: np.ndarray
    s_r: np.ndarray
    meta_a: dict
    meta_b: dict
    meta_r: dict
    model_meta_a: dict
    model_meta_r: dict

    @property
    def m(self) -> np.ndarray:
        return np.isnan(self.s_b)

    @property
    def n_subjects(self) -> int:
        return int(len(self.subjects))


@dataclass
class Publicados:
    """CSV publicados do E1, usados só nos controles."""

    bootstrap: dict = field(default_factory=dict)
    nao_inferioridade: dict = field(default_factory=dict)
    replicas: dict = field(default_factory=dict)
    metricas: dict = field(default_factory=dict)
    variantes: dict = field(default_factory=dict)


def ler_publicados(ex: comum.Execucao) -> Publicados:
    """Lê os CSV de ``results/full/e1/csv/`` usados nos controles (registrados como entradas)."""
    base = Path(ex.cfg.paths.results) / "e1" / "csv"
    pub = Publicados()
    for row in comum.linhas_csv(ex.entrada(base / "bootstrap.csv")):
        pub.bootstrap[(row["scope"], row["dataset"], row["analysis"], row["nan_policy"], row["group"],
                       row["metric"])] = row
    for row in comum.linhas_csv(ex.entrada(base / "nao_inferioridade.csv")):
        pub.nao_inferioridade[(row["scope"], row["analysis"])] = row
    linhas = comum.linhas_csv(ex.entrada(base / "bootstrap_replicas_diferenca_eer.csv"))
    for coluna in (linhas[0].keys() if linhas else []):
        pub.replicas[coluna] = np.array([comum.numero(r[coluna]) for r in linhas], dtype=np.float64)
    for row in comum.linhas_csv(ex.entrada(base / "metricas_por_fold.csv")):
        pub.metricas[(int(row["fold"]), row["dataset"], row["system"], row["nan_policy"], row["metric"])] = row
    for row in comum.linhas_csv(ex.entrada(base / "exploratorio_variantes_bootstrap.csv")):
        pub.variantes[(row["variant"], row["scope"], row["dataset"], row["comparison"], row["nan_policy"],
                       row["group"], row["metric"])] = row
    return pub


def _campos_publicados(row: Mapping[str, str]) -> list[float]:
    return [comum.numero(row["estimate"]), comum.numero(row["ci_low"]), comum.numero(row["ci_high"]),
            comum.numero(row["n_valid"])]


def _campos_estimativa(e: Estimate) -> list[float]:
    return [float(e.estimate), float(e.ci_low), float(e.ci_high), float(e.n_valid)]


class Controles:
    """Atalhos para ``Execucao.controle`` com as reduções da dependência D1."""

    def __init__(self, ex: comum.Execucao, aplicar_agregado: bool) -> None:
        self.ex = ex
        self.aplicar_agregado = bool(aplicar_agregado)
        self.nao_conferidos: list[str] = []

    def escalar(self, nome: str, obtido: Any, esperado: Any, tol: float = 0.0, fonte: str = "") -> None:
        self.ex.controle(nome, obtido, esperado, tolerancia=tol, fonte=fonte)

    def vetor(self, nome: str, obtido: Any, esperado: Any, tol: float = 0.0, fonte: str = "") -> None:
        dev = desvio_maximo(obtido, esperado)
        if not (dev <= tol):
            log.error("%s: obtido %r, esperado %r", nome, np.asarray(obtido).ravel()[:8].tolist(),
                      np.asarray(esperado).ravel()[:8].tolist())
        self.ex.controle(f"{nome} [desvio máximo absoluto]", dev, 0.0, tolerancia=tol, fonte=fonte)

    def igual(self, nome: str, obtido: Any, esperado: Any, fonte: str = "") -> None:
        self.ex.controle(f"{nome} [array_equal]", vetores_iguais(obtido, esperado), True, fonte=fonte)

    def booleano(self, nome: str, valor: bool, fonte: str = "") -> None:
        self.ex.controle(nome, bool(valor), True, fonte=fonte)

    def estimativa(self, nome: str, est: Estimate, row: Mapping[str, str] | None, tol: float, fonte: str) -> None:
        if row is None:
            self.ex.controle(f"{nome}: linha publicada", "ausente", "presente", fonte=fonte)
        self.vetor(f"{nome} (estimate, ci_low, ci_high, n_valid)", _campos_estimativa(est), _campos_publicados(row),
                   tol, fonte)

    def agregado(self, escopo: str, nome: str) -> bool:
        """Controles de escopo agregado só valem com todos os folds; num rascunho parcial ficam registrados."""
        if escopo != ESCOPO_AGREGADO or self.aplicar_agregado:
            return True
        self.nao_conferidos.append(nome)
        return False


# ============================================================================
# Execução
# ============================================================================

def _resolver_folds(params: Mapping[str, Any], cfg, folds_arg: Sequence[int] | None, rascunho: bool) -> list[int]:
    """Definição 1 e dependência D5: a execução oficial exige os cinco folds; ``--folds`` só com ``--rascunho``."""
    todos = [int(k) for k in params["folds"]]
    if int(params["n_folds"]) != layout.n_folds(cfg):
        raise comum.ErroComplementar(
            f"n_folds = {params['n_folds']} em complementar.yaml, mas protocol.cv.n_folds = {layout.n_folds(cfg)}"
        )
    if folds_arg is not None and len(folds_arg) and not rascunho:
        raise comum.ErroComplementar(
            "--folds só é aceito com --rascunho: a execução oficial exige os cinco folds (definição 1, D5)"
        )
    if not rascunho:
        if sorted(layout.folds(cfg)) != sorted(todos):
            raise comum.ErroComplementar(f"a execução oficial exige os folds {todos}; protocol.folds = {layout.folds(cfg)}")
        return todos
    pedidos = comum.folds_pedidos(cfg, folds_arg) if folds_arg else list(todos)
    fora = [k for k in pedidos if k not in todos]
    if fora:
        raise comum.ErroComplementar(f"folds fora de {todos}: {fora}")
    return sorted(dict.fromkeys(pedidos))


def _conferir_parametros(params: Mapping[str, Any], cfg) -> None:
    """Os parâmetros de bootstrap do bloco têm de ser os do E1 (``e1.bootstrap_seed``, ``n_boot``, ``ci_level``)."""
    e1 = cfg.get("e1") or {}
    boot = params["bootstrap"]
    pares = {"n_boot": (boot["n_boot"], e1.get("n_boot")), "ci_level": (boot["ci_level"], e1.get("ci_level")),
             "semente": (boot["semente"], e1.get("bootstrap_seed")),
             "delta_pp": (params["interpolacao"]["delta_pp"], e1.get("delta_eer_pp"))}
    for nome, (bloco, e1v) in pares.items():
        if e1v is not None and float(bloco) != float(e1v):
            raise comum.ErroComplementar(f"parâmetro {nome} = {bloco} difere do E1 ({e1v}) na configuração")


def carregar_fold(ex: comum.Execucao, params: Mapping[str, Any], fold: int) -> DadosFold:
    """Lê os pares e os escores de um fold (definições 1 e 2), registrando as entradas."""
    cfg = ex.cfg
    pairset = params["conjuntos_de_pares"]["teste"].format(k=fold)
    pares = ex.pares(pairset)
    pairs_sha = comum.sha256_arquivo(layout.pairs_path(cfg, pairset))
    sist = params["sistemas"]
    s_a, meta_a = ex.escores(fold, sist["a"], pairset)
    s_b, meta_b = ex.escores(fold, sist["b"], pairset)
    expl = sist["exploratoria"]
    s_r, meta_r = ex.escores(fold, expl["sistema"], pairset, variante=expl["variante"])
    mm_a = ex.json_entrada(layout.e1_primary_dir(cfg, fold) / "model_meta.json")
    mm_r = ex.json_entrada(Path(cfg.paths.artifacts) / "e1_variantes" / expl["variante"] / layout.rep_tag(fold)
                           / "model_meta.json")
    # Os escores gravados são float32; a volta a float32 é exata e reduz a memória (todas as funções de
    # irisauth.metrics convertem para float64 internamente).
    return DadosFold(
        fold=fold, pairset=pairset, label=np.asarray(pares.label), subj_a=np.asarray(pares.subj_a),
        subj_b=np.asarray(pares.subj_b), subjects=np.asarray(pares.subjects), meta_pares=dict(pares.meta),
        pairs_sha256=pairs_sha, s_a=s_a.astype(np.float32), s_b=s_b.astype(np.float32), s_r=s_r.astype(np.float32),
        meta_a=meta_a, meta_b=meta_b, meta_r=meta_r, model_meta_a=mm_a, model_meta_r=mm_r,
    )


def _origem(params: Mapping[str, Any], pareamento_id: str | None, metrica: str) -> str:
    """Definição 13 ("Origem de cada célula"), pela seção ``origem_das_celulas`` do YAML."""
    origens = params["origem_das_celulas"]
    for chave in ("analise_registrada", "sensibilidade_registrada", "desfecho_registrado", "descritivo_publicado"):
        for item in origens.get(chave, []) or []:
            metricas = item.get("metricas") or [item.get("metrica")]
            if pareamento_id is not None and item.get("pareamento") == pareamento_id and metrica in metricas:
                return ORIGEM_TEXTO[chave]
    return ORIGEM_TEXTO["post_hoc"]


def _alvo_da_metrica(metrica: str) -> float | None:
    return float(metrica.split("=", 1)[1]) if metrica.startswith("fnmr@fmr=") else None


def executar(ex: comum.Execucao, folds: list[int], progresso: bool = True) -> dict:
    """Roda o bloco C03 inteiro: entradas, controles de regressão, cálculos e saídas.

    Ordem: (A) entradas e controles baratos; (B) pareamentos P1 a P4, L5 e definição 12, com os controles
    dos números publicados; (C) C12 nos cinco folds; (D) por fold: cruzamento, suporte, f₃₀, DET, limiares a
    priori de A e de B e interpolação; (E) agregados; (F) só então as saídas (nenhum número novo é gravado
    antes de todos os controles passarem).
    """
    t0 = time.time()
    params = ex.parametros
    cfg = ex.cfg
    _conferir_parametros(params, cfg)
    metricas = metricas_do_bloco(params)
    boot = params["bootstrap"]
    n_boot, ci_level, semente = int(boot["n_boot"]), float(boot["ci_level"]), int(boot["semente"])
    n_folds = int(params["n_folds"])
    S_esperado = int(boot["n_individuos_por_fold"])
    todos = [int(k) for k in params["folds"]]
    completo = sorted(folds) == sorted(todos)
    ctl = Controles(ex, aplicar_agregado=completo)
    tol = params["tolerancias_controle"]
    tol0, tol12, tolpp = float(tol["mesmo_caminho"]), float(tol["caminhos_diferentes"]), float(tol["pontos_percentuais"])
    fixos = params.get("valores_fixados_nos_controles") or {}
    fonte_boot = f"{CSV_E1}/bootstrap.csv"
    fonte_met = f"{CSV_E1}/metricas_por_fold.csv"
    fonte_var = f"{CSV_E1}/exploratorio_variantes_bootstrap.csv"
    sementes = bootstrap.fold_bootstrap_seeds(semente, n_folds)
    alvos_sup = [float(a) for a in params["suporte"]["alvos"]]
    minimo = int(params["suporte"]["minimo_pares_de_individuos"])
    n_maiores = int(params["suporte"]["n_maiores_pares"])

    def etapa(texto: str) -> None:
        log.info("[%6.1f s] %s", time.time() - t0, texto)

    # ------------------------------------------------------------------ (A) entradas
    etapa(f"entradas dos folds {folds}")
    dados: dict[int, DadosFold] = {}
    for k in folds:
        d = carregar_fold(ex, params, k)
        dados[k] = d
        # C11: A sem escore ausente e pares iguais.
        for nome, s, meta in (("cnn", d.s_a, d.meta_a), ("resnet50", d.s_r, d.meta_r)):
            ctl.escalar(f"C11 {nome} Fold {k + 1}: meta.n_nan", int(meta.get("n_nan", -1)), 0)
            ctl.escalar(f"C11 {nome} Fold {k + 1}: NaN no vetor de teste", int(np.isnan(s).sum()), 0)
        ctl.escalar(f"C11 cnn Fold {k + 1}: model_sha256", str(d.meta_a.get("model_sha256")),
                    str(d.model_meta_a.get("model_sha256")), fonte="model_meta.json")
        ctl.escalar(f"C11 resnet50 Fold {k + 1}: model_sha256", str(d.meta_r.get("model_sha256")),
                    str(d.model_meta_r.get("model_sha256")), fonte="e1_variantes/resnet50 model_meta.json")
        for nome, meta in (("cnn", d.meta_a), ("openiris", d.meta_b), ("resnet50", d.meta_r)):
            ctl.escalar(f"C11 {nome} Fold {k + 1}: pairs_sha256", str(meta.get("pairs_sha256")), d.pairs_sha256)
        # C10 (contagens) e população da definição 1.
        n_imp_esperado = int(params["cruzamento"]["n_impostores_esperado_por_fold"])
        ctl.escalar(f"C10 Fold {k + 1}: meta.n_impostor", int(d.meta_pares.get("n_impostor", -1)), n_imp_esperado)
        ctl.escalar(f"C10 Fold {k + 1}: número de label == 0", int((d.label == 0).sum()), n_imp_esperado)
        if d.n_subjects != S_esperado:
            raise comum.ErroComplementar(f"Fold {k + 1}: {d.n_subjects} indivíduos; esperado {S_esperado}")
        if d.meta_pares.get("impostor_rule") != "exclude_same_subject":
            raise comum.ErroComplementar(f"Fold {k + 1}: impostor_rule = {d.meta_pares.get('impostor_rule')!r}")
        # C19 (A e ResNet50): limiares gravados.
        for nome, mm in (("cnn", d.model_meta_a), ("resnet50", d.model_meta_r)):
            for c in params["limiar_a_priori"]["chaves"]:
                ctl.escalar(f"C19 {nome} Fold {k + 1}: thresholds[{c}] = threshold_details[{c}].threshold",
                            float(mm["thresholds"][c]), float(mm["threshold_details"][c]["threshold"]))
            ctl.escalar(f"C19 {nome} Fold {k + 1}: data.val_pairset", str(mm["data"]["val_pairset"]),
                        params["conjuntos_de_pares"]["validacao"].format(k=k))
            if mm.get("nan_policy") != params["limiar_a_priori"]["politica_a"]:
                raise comum.ErroComplementar(f"{nome} Fold {k + 1}: nan_policy = {mm.get('nan_policy')!r}")

    pub = ler_publicados(ex)
    # C3: sementes.
    esperadas = [int(s) for s in boot["sementes_esperadas_por_fold"]]
    ctl.booleano("C3 fold_bootstrap_seeds(20261215, 5) = sementes esperadas", sementes == esperadas)
    for k in folds:
        linhas = [r for key, r in pub.bootstrap.items()
                  if key[0] == escopo_fold(k) and key[1] == "thousand" and key[2] == "independent"]
        ctl.escalar(f"C3 bootstrap.csv Fold {k + 1}: bootstrap_seed",
                    sorted({int(r["bootstrap_seed"]) for r in linhas}) == [esperadas[k]], True, fonte=fonte_boot)
        ctl.escalar(f"C3 bootstrap.csv Fold {k + 1}: n_subjects",
                    sorted({int(r["n_subjects"]) for r in linhas}) == [S_esperado], True, fonte=fonte_boot)

    # Interval (definição 7, controle C14).
    etapa("Interval (zero erro publicado)")
    cel = params["zero_erro"]["celulas_publicadas"][0]
    pares_int = ex.pares(cel["pairset"])
    int_sha = comum.sha256_arquivo(layout.pairs_path(cfg, cel["pairset"]))
    vetores_int = {}
    for k in folds:
        s, meta = ex.escores(k, cel["sistema"], cel["pairset"])
        vetores_int[k] = s
        ctl.escalar(f"C11 openiris interval Fold {k + 1}: pairs_sha256", str(meta.get("pairs_sha256")), int_sha)
    k0 = folds[0]
    for k in folds[1:]:
        ctl.igual(f"C14 escores do Interval Fold {k + 1} = Fold {k0 + 1}", vetores_int[k], vetores_int[k0])
    c14 = fixos.get("c14_interval", {})
    for k in folds:
        for met in cel["metricas"]:
            row = pub.metricas[(k, "interval", cel["sistema"], cel["politica"], met)]
            ctl.escalar(f"C14 metricas_por_fold interval omit {met} Fold {k + 1}", comum.numero(row["value"]), 0.0,
                        fonte=fonte_met)
            ctl.escalar(f"C14 n_genuine Fold {k + 1} {met}", int(row["n_genuine"]), int(c14["n_genuine"]), fonte=fonte_met)
            ctl.escalar(f"C14 n_genuine_not_compared Fold {k + 1} {met}", int(row["n_genuine_not_compared"]),
                        int(c14["n_genuine_not_compared"]), fonte=fonte_met)
    g_int, i_int = biometric.split_scores(vetores_int[k0], pares_int.label)
    ctl.escalar("C14 interval_all.npz: genuínos recalculados", int(g_int.size), int(c14["n_genuine"]))
    ctl.escalar("C14 interval_all.npz: genuínos sem escore recalculados", int(np.isnan(g_int).sum()),
                int(c14["n_genuine_not_compared"]))
    zero_int = _zero_interval(params, cfg, pares_int, vetores_int[k0], folds)
    del vetores_int

    # ------------------------------------------------------------------ (B) pareamentos
    etapa("P1 (sistema de captura única): A × B com reject")
    P1 = pareamento({k: dados_k(d.s_a, d.s_b, d.label, d.subj_a, d.subj_b, d.subjects) for k, d in dados.items()},
                    metricas, n_boot, semente, ci_level, "reject", n_folds)
    niv = {"P1": niveis_do_pareamento(P1)}
    for k in folds:
        ctl.escalar(f"C3 P1 Fold {k + 1}: semente", int(P1[0][k].meta["seed"]), esperadas[k])
    for escopo in [escopo_fold(k) for k in folds] + [ESCOPO_AGREGADO]:
        if not ctl.agregado(escopo, f"C1 {escopo}"):
            continue
        sc = "aggregate" if escopo == ESCOPO_AGREGADO else escopo
        for g in ("a", "b", "diff"):
            for met in ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "auc"):
                ctl.estimativa(f"C1 bootstrap.csv reject {sc} {g} {met}", niv["P1"][escopo][g][met],
                               pub.bootstrap.get((sc, "thousand", "independent", "reject", g, met)), tol0, fonte_boot)
    if ctl.agregado(ESCOPO_AGREGADO, "C1 exemplos do agregado"):
        for met, valores in (fixos.get("c1_agregado_diff") or {}).items():
            e = niv["P1"][ESCOPO_AGREGADO]["diff"][met]
            ctl.vetor(f"C1 exemplo agregado diff {met}", [e.estimate, e.ci_low, e.ci_high], valores, tol0,
                      "especificação C03, C1")
    # C4: réplicas.
    for k in folds:
        ctl.vetor(f"C4 réplicas diff eer Fold {k + 1}", P1[0][k].diff["eer"].samples,
                  pub.replicas[f"fold{k}_independent"], tol0, f"{CSV_E1}/bootstrap_replicas_diferenca_eer.csv")
    if ctl.agregado(ESCOPO_AGREGADO, "C4 réplicas do agregado"):
        ctl.vetor("C4 réplicas diff eer agregado", P1[1].diff["eer"].samples, pub.replicas["aggregate_independent"],
                  tol0, f"{CSV_E1}/bootstrap_replicas_diferenca_eer.csv")
        if "c4_replica0_agregado" in fixos:
            ctl.escalar("C4 exemplo: réplica 0 do agregado", float(P1[1].diff["eer"].samples[0]),
                        float(fixos["c4_replica0_agregado"]), fonte="especificação C03, C4")

    etapa("P2 (comparador): A × B nos pares em comum, omit")
    P2 = pareamento({k: dados_k(mascarar(d.s_a, d.m), d.s_b, d.label, d.subj_a, d.subj_b, d.subjects)
                     for k, d in dados.items()}, metricas, n_boot, semente, ci_level, "omit", n_folds)
    niv["P2"] = niveis_do_pareamento(P2)
    for escopo in [escopo_fold(k) for k in folds] + [ESCOPO_AGREGADO]:
        if not ctl.agregado(escopo, f"C2 {escopo}"):
            continue
        sc = "aggregate" if escopo == ESCOPO_AGREGADO else escopo
        for g in ("a", "b", "diff"):
            for met in ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001"):
                ctl.estimativa(f"C2 bootstrap.csv common {sc} {g} {met}", niv["P2"][escopo][g][met],
                               pub.bootstrap.get((sc, "thousand", "common", "omit", g, met)), tol0, fonte_boot)
    if ctl.agregado(ESCOPO_AGREGADO, "C2 exemplos do agregado"):
        for met, valores in (fixos.get("c2_agregado_diff") or {}).items():
            e = niv["P2"][ESCOPO_AGREGADO]["diff"][met]
            ctl.vetor(f"C2 exemplo agregado diff {met}", [e.estimate, e.ci_low, e.ci_high], valores, tol0,
                      "especificação C03, C2")
    # C5: nao_inferioridade.csv.
    for escopo in [escopo_fold(k) for k in folds] + [ESCOPO_AGREGADO]:
        if not ctl.agregado(escopo, f"C5 {escopo}"):
            continue
        sc = "aggregate" if escopo == ESCOPO_AGREGADO else escopo
        for analise, pid in (("independent", "P1"), ("common", "P2")):
            row = pub.nao_inferioridade[(sc, analise)]
            dif = niv[pid][escopo]["diff"]["eer"]
            ctl.vetor(f"C5 nao_inferioridade {sc} {analise}: diff_pp, ci_low_pp, ci_high_pp",
                      [100.0 * dif.estimate, 100.0 * dif.ci_low, 100.0 * dif.ci_high],
                      [comum.numero(row["diff_pp"]), comum.numero(row["ci_low_pp"]), comum.numero(row["ci_high_pp"])],
                      tolpp, f"{CSV_E1}/nao_inferioridade.csv")
            ctl.vetor(f"C5 nao_inferioridade {sc} {analise}: eer_a, eer_b",
                      [niv[pid][escopo]["a"]["eer"].estimate, niv[pid][escopo]["b"]["eer"].estimate],
                      [comum.numero(row["eer_a"]), comum.numero(row["eer_b"])], tol12, f"{CSV_E1}/nao_inferioridade.csv")
    if ctl.agregado(ESCOPO_AGREGADO, "C5 valores do agregado"):
        for analise, valores in (fixos.get("c5_agregado_pp") or {}).items():
            pid = "P1" if analise == "independent" else "P2"
            dif = niv[pid][ESCOPO_AGREGADO]["diff"]["eer"]
            ctl.vetor(f"C5 valores fixados do agregado {analise}", [100 * dif.estimate, 100 * dif.ci_low,
                                                                     100 * dif.ci_high], valores, tolpp,
                      "especificação C03, C5")
    # C6: B com omit = L3; contagens de ausentes.
    for k in folds:
        d = dados[k]
        for met in ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "auc"):
            row = pub.metricas[(k, "thousand", "openiris", "omit", met)]
            ctl.escalar(f"C6 metricas_por_fold openiris omit {met} Fold {k + 1}", niv["P2"][escopo_fold(k)]["b"][met].estimate,
                        comum.numero(row["value"]), tol12, fonte_met)
        gb, ib = biometric.split_scores(d.s_b, d.label)
        row = pub.metricas[(k, "thousand", "openiris", "omit", "eer")]
        ctl.escalar(f"C6 n_genuine_not_compared Fold {k + 1}", int(np.isnan(gb).sum()), int(row["n_genuine_not_compared"]),
                    fonte=fonte_met)
        ctl.escalar(f"C6 n_impostor_not_compared Fold {k + 1}", int(np.isnan(ib).sum()), int(row["n_impostor_not_compared"]),
                    fonte=fonte_met)
        ex6 = fixos.get("c6_fold0_ausentes")
        if k == 0 and ex6:
            ctl.vetor("C6 exemplo Fold 1: genuínos e impostores sem escore", [np.isnan(gb).sum(), np.isnan(ib).sum()],
                      ex6, tol0, "especificação C03, C6")

    etapa("P3 e P4 (exploratórios): ResNet50 × B")
    P3 = pareamento({k: dados_k(d.s_r, d.s_b, d.label, d.subj_a, d.subj_b, d.subjects) for k, d in dados.items()},
                    metricas, n_boot, semente, ci_level, "reject", n_folds)
    niv["P3"] = niveis_do_pareamento(P3)
    P4 = pareamento({k: dados_k(mascarar(d.s_r, d.m), d.s_b, d.label, d.subj_a, d.subj_b, d.subjects)
                     for k, d in dados.items()}, metricas, n_boot, semente, ci_level, "omit", n_folds)
    niv["P4"] = niveis_do_pareamento(P4)
    # C7 (vs_openiris) e C17.
    for escopo in [escopo_fold(k) for k in folds] + [ESCOPO_AGREGADO]:
        for (pa, pb) in (("P3", "P1"), ("P4", "P2")):
            for met in metricas:
                ea, eb = niv[pa][escopo]["b"][met], niv[pb][escopo]["b"][met]
                ctl.escalar(f"C17 {pa}.b = {pb}.b {escopo} {met}: estimativa", ea.estimate, eb.estimate)
                ctl.igual(f"C17 {pa}.b = {pb}.b {escopo} {met}: réplicas", ea.samples, eb.samples)
        if not ctl.agregado(escopo, f"C7 vs_openiris {escopo}"):
            continue
        sc = "aggregate" if escopo == ESCOPO_AGREGADO else escopo
        for g in ("a", "b", "diff"):
            for met in ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "auc"):
                ctl.estimativa(f"C7 variantes resnet50 vs_openiris {sc} {g} {met}", niv["P3"][escopo][g][met],
                               pub.variantes.get(("resnet50", sc, "thousand", "vs_openiris", "reject", g, met)), tol0,
                               fonte_var)
    if ctl.agregado(ESCOPO_AGREGADO, "C7 exemplo do agregado") and "c7_agregado_diff_eer_vs_openiris" in fixos:
        ctl.escalar("C7 exemplo: diff eer agregado vs_openiris", niv["P3"][ESCOPO_AGREGADO]["diff"]["eer"].estimate,
                    float(fixos["c7_agregado_diff_eer_vs_openiris"]), fonte="especificação C03, C7")

    etapa("L5 (pares que B não compara)")
    L5 = bootstrap_l5({k: {"score": np.where(~d.m, np.nan, d.s_a), "label": d.label, "subj_a": d.subj_a,
                           "subj_b": d.subj_b} for k, d in dados.items()},
                      metricas, n_boot, semente, ci_level, n_folds, S_esperado)
    niv["L5"] = niveis_do_pareamento(L5)
    alvos_metricas = [_alvo_da_metrica(m) for m in metricas if _alvo_da_metrica(m) is not None]
    for k in folds:
        d = dados[k]
        lin = vetores_das_linhas(d.s_a, d.s_b, None)
        conta = {}
        for nome in ("L1", "L3", "L4", "L5"):
            g, i = biometric.split_scores(lin[nome][0], d.label)
            conta[nome] = (int((~np.isnan(g)).sum()), int((~np.isnan(i)).sum()))
        ctl.escalar(f"C16 Fold {k + 1}: genuínos L4 + L5 = L1", conta["L4"][0] + conta["L5"][0], conta["L1"][0])
        ctl.escalar(f"C16 Fold {k + 1}: impostores L4 + L5 = L1", conta["L4"][1] + conta["L5"][1], conta["L1"][1])
        ctl.escalar(f"C16 Fold {k + 1}: genuínos L3 = L4", conta["L3"][0], conta["L4"][0])
        ctl.escalar(f"C16 Fold {k + 1}: impostores L3 = L4", conta["L3"][1], conta["L4"][1])
        g, i = biometric.split_scores(lin["L5"][0], d.label)
        resumo = biometric.summarize_scores(g, i, tuple(alvos_metricas), "omit", include_auc=True)
        ref = {"eer": resumo["eer"], "auc": resumo["auc"],
               **{fnmr_at_fmr_name(p["fmr_target"]): p["fnmr"] for p in resumo["fnmr_at_fmr"]}}
        est = niv["L5"][escopo_fold(k)]["value"]
        ctl.vetor(f"C16 Fold {k + 1}: L5 = summarize_scores", [est[m].estimate for m in metricas],
                  [ref[m] for m in metricas], tol12)
        del lin

    etapa("definição 12: ResNet50 − A e ablações")
    expl = params["ablacoes"]["braco_exploratorio_cinco_folds"]
    RA = {
        "todos_reject": pareamento({k: dados_k(d.s_r, d.s_a, d.label, d.subj_a, d.subj_b, d.subjects)
                                    for k, d in dados.items()}, ("eer",), n_boot, semente, ci_level, "reject", n_folds),
        "em_comum_omit": pareamento({k: dados_k(mascarar(d.s_r, d.m), mascarar(d.s_a, d.m), d.label, d.subj_a,
                                                d.subj_b, d.subjects) for k, d in dados.items()},
                                    ("eer",), n_boot, semente, ci_level, "omit", n_folds),
    }
    niv_ra = {leitura: niveis_do_pareamento(r) for leitura, r in RA.items()}
    for escopo in [escopo_fold(k) for k in folds] + [ESCOPO_AGREGADO]:
        if not ctl.agregado(escopo, f"C7 vs_cnn {escopo}"):
            continue
        sc = "aggregate" if escopo == ESCOPO_AGREGADO else escopo
        for g in ("a", "b", "diff"):
            ctl.estimativa(f"C7 variantes resnet50 vs_cnn {sc} {g} eer", niv_ra["todos_reject"][escopo][g]["eer"],
                           pub.variantes.get((expl["variante"], sc, "thousand", "vs_cnn", "reject", g, "eer")), tol0,
                           fonte_var)
    ablacoes: dict[str, dict[str, Any]] = {}
    fold_abl = int(params["ablacoes"]["fold"])
    if fold_abl in dados:
        d = dados[fold_abl]
        semente_abl = int(params["ablacoes"]["semente_do_fold"])
        ctl.escalar("C3 semente das ablações = semente do Fold 1", semente_abl, sementes[fold_abl])
        for var in params["ablacoes"]["variantes"]:
            s_v, meta_v = ex.escores(fold_abl, var, d.pairset, variante=var)
            s_v = s_v.astype(np.float32)
            ctl.escalar(f"C11 {var}: pairs_sha256", str(meta_v.get("pairs_sha256")), d.pairs_sha256)
            ablacoes[var] = {}
            for leitura, (x, y, pol) in {
                "todos_reject": (s_v, d.s_a, "reject"),
                "em_comum_omit": (mascarar(s_v, d.m), mascarar(d.s_a, d.m), "omit"),
            }.items():
                ablacoes[var][leitura] = bootstrap.paired_bootstrap(
                    x, y, d.label, d.subj_a, d.subj_b, metrics=("eer",), n_boot=n_boot, seed=semente_abl,
                    ci_level=ci_level, nan_policy=pol, n_subjects=S_esperado)
            res = ablacoes[var]["todos_reject"]
            for g in ("a", "b", "diff"):
                ctl.estimativa(f"C8 variantes {var} vs_cnn fold0 {g} eer", getattr(res, g)["eer"],
                               pub.variantes.get((var, "fold0", "thousand", "vs_cnn", "reject", g, "eer")), tol0, fonte_var)
            if var == "sem_aumento" and "c8_sem_aumento_diff" in fixos:
                e = res.diff["eer"]
                ctl.vetor("C8 exemplo sem_aumento diff", [e.estimate, e.ci_low, e.ci_high], fixos["c8_sem_aumento_diff"],
                          tol0, "especificação C03, C8")
            del s_v
    else:
        ctl.nao_conferidos.append("C8 e ablações (o Fold 1 não está entre os folds pedidos)")

    # ------------------------------------------------------------------ (C) C12 antes da validação
    etapa("C12: casador de B no teste")
    for k in folds:
        d = dados[k]
        if k == folds[0]:
            ex.entrada(validacao_b.arquivo_de_codigos(cfg))  # D4: compute_scores lê codes.npz por conta própria
        recalc, meta_rc = validacao_b.calcular_escores(cfg, d.pairset, progress=progresso)
        ctl.igual(f"C12 compute_scores({d.pairset}) = escores gravados", recalc, d.s_b)
        ctl.escalar(f"C12 Fold {k + 1}: codes_sha256", str(meta_rc.get("codes_sha256")), str(d.meta_b.get("codes_sha256")))
        ctl.escalar(f"C12 Fold {k + 1}: matcher", meta_rc.get("matcher") == d.meta_b.get("matcher"), True)
        del recalc

    # ------------------------------------------------------------------ (D) por fold
    grade_por_fold: dict[int, np.ndarray] = {}
    d_cruz: dict[str, dict[int, np.ndarray]] = {"L1": {}, "L6": {}}
    d_seis: dict[str, dict[int, np.ndarray]] = {"L1": {}, "L6": {}}
    T6 = [float(a) for a in params["cruzamento"]["pontos_de_localizacao"]]
    sup: dict[tuple[str, int, float], dict] = {}
    f30: dict[tuple[str, int], dict] = {}
    det_grid_full = np.asarray(_det_grid(params), dtype=np.float64)
    det_pts: dict[str, dict[int, dict]] = {L: {} for L in params["det"]["linhas"]}
    a_priori: dict[tuple[str, str, str, int], dict] = {}
    val_b_rows: list[dict] = []
    val_b_artefatos: dict[int, tuple[np.ndarray, dict]] = {}
    interp: dict[int, dict[int, dict]] = {}
    grade_r = [int(p) for p in params["interpolacao"]["grade_r_centesimos"]]
    alvos_fmr_ap = [float(a) for a in params["limiar_a_priori"]["alvos_fmr"]]
    chaves_ap = list(params["limiar_a_priori"]["chaves"])
    for k in folds:
        d = dados[k]
        etapa(f"Fold {k + 1}: cruzamento, suporte, f30, DET, limiares a priori e interpolação")
        est = Estrutura.de_pares(d.label, d.subj_a, d.subj_b, d.n_subjects)
        lin = vetores_das_linhas(d.s_a, d.s_b, d.s_r)
        N = int(d.meta_pares["n_impostor"])
        # Definição 5.
        grade = grade_cruzamento(N, float(params["cruzamento"]["fmr_min"]), float(params["cruzamento"]["fmr_max"]))
        grade_por_fold[k] = grade
        alvos = np.concatenate([grade, np.asarray(T6)])
        fnmr_grade = {}
        for nome in ("L1", "L2", "L6"):
            g, i = biometric.split_scores(lin[nome][0], d.label)
            fnmr_grade[nome] = biometric.roc_at_fmr(g, i, alvos, "reject")["fnmr"]
        for nome in ("L1", "L6"):
            dd = fnmr_grade[nome] - fnmr_grade["L2"]
            d_cruz[nome][k] = dd[: grade.size]
            d_seis[nome][k] = dd[grade.size:]
        # C10: D_k nos pontos da grade.
        dk = d_cruz["L1"][k]
        for alvo, fonte in ((0.01, "bootstrap.csv"), (0.001, "bootstrap.csv"), (0.0001, "P1"), (0.00001, "P1")):
            f_ponto = float(params["cruzamento"]["fmr_min"]) if alvo == 0.00001 else fa_tolerados(alvo, N) / N
            pos = np.flatnonzero(grade == f_ponto)
            met = fnmr_at_fmr_name(alvo)
            if pos.size != 1:
                raise comum.ErroComplementar(f"Fold {k + 1}: ponto {f_ponto} ausente da grade do cruzamento")
            if fonte == "bootstrap.csv":
                esperado = comum.numero(pub.bootstrap[(escopo_fold(k), "thousand", "independent", "reject", "diff", met)]["estimate"])
            else:
                esperado = niv["P1"][escopo_fold(k)]["diff"][met].estimate
            ctl.escalar(f"C10 Fold {k + 1}: D_k(j = {fa_tolerados(f_ponto, N)}) = diff {met} ({fonte})",
                        float(dk[pos[0]]), esperado, tol12, fonte=fonte_boot if fonte == "bootstrap.csv" else "P1")
        del fnmr_grade
        # Definição 6 (suporte) e f30.
        for nome in LINHAS:
            score, pol = lin[nome]
            g, i = biometric.split_scores(score, d.label)
            nivel = _nivel_da_linha(niv, nome, escopo_fold(k))
            for alvo in alvos_sup:
                tp = biometric.threshold_at_fmr(g, i, alvo, pol)
                c = contagens_no_limiar(score, est, pol, tp["threshold"])
                r = resumo_de_suporte(c, n_maiores, minimo)
                r["limiar"] = float(tp["threshold"])
                sup[(nome, k, alvo)] = r
                # C18.
                met = fnmr_at_fmr_name(alvo)
                ctl.escalar(f"C18 {nome} Fold {k + 1} {met}: Σ FA_su = FA", r["falsos_aceites"], c.fa_direto)
                ctl.booleano(f"C18 {nome} Fold {k + 1} {met}: p_FA ≤ min(FA, pares no denominador)",
                             r["pares_individuos_fa"] <= min(r["falsos_aceites"], r["pares_individuos_denominador"]))
                ctl.escalar(f"C18 {nome} Fold {k + 1} {met}: FA/I_den = fmr de threshold_at_fmr", r["fmr_realizada"],
                            float(tp["fmr"]), tol12)
                ctl.escalar(f"C18 {nome} Fold {k + 1} {met}: FNM/G_den = FNMR da definição 4", r["fnmr"],
                            nivel[met].estimate, tol12)
                # C9.
                if alvo in (0.01, 0.001):
                    if nome in ("L1", "L2", "L3"):
                        sistema = "cnn" if nome == "L1" else "openiris"
                        politica = "omit" if nome == "L3" else "reject"
                        row = pub.metricas[(k, "thousand", sistema, politica, met)]
                        ctl.escalar(f"C9 {nome} Fold {k + 1} {met}: FNM/G_den = metricas_por_fold", r["fnmr"],
                                    comum.numero(row["value"]), tol12, fonte=fonte_met)
                    elif nome == "L4":
                        row = pub.bootstrap[(escopo_fold(k), "thousand", "common", "omit", "a", met)]
                        ctl.escalar(f"C9 L4 Fold {k + 1} {met}: FNM/G_den = bootstrap.csv common a", r["fnmr"],
                                    comum.numero(row["estimate"]), tol12, fonte=fonte_boot)
            f30[(nome, k)] = limite_30(score, est, pol, minimo)
        # Definição 14 (pontos da DET).
        for nome in params["det"]["linhas"]:
            score, pol = lin[nome]
            g, i = biometric.split_scores(score, d.label)
            det_pts[nome][k] = biometric.roc_at_fmr(g, i, det_grid_full, pol)
        # Multiplicidades do E1 (as mesmas de P1 a P4).
        M = bootstrap.draw_multiplicities(d.n_subjects, n_boot, sementes[k])
        um = np.ones((1, d.n_subjects))
        # Definição 8: limiar a priori de A e da ResNet50 (L1 e L6, reject).
        for sistema, nome, mm in (("cnn", "L1", d.model_meta_a), ("resnet50", "L6", d.model_meta_r)):
            score, pol = lin[nome]
            g, i = biometric.split_scores(score, d.label)
            for chave in chaves_ap:
                t = float(mm["thresholds"][chave])
                a_priori[(sistema, nome, chave, k)] = _taxas_a_priori(
                    ctl, f"{sistema} {chave} Fold {k + 1}", score, g, i, est, pol, t, M, um, n_maiores, minimo,
                    fmr_val=float(mm["threshold_details"][chave]["fmr"]),
                    fnmr_val=float(mm["threshold_details"][chave]["fnmr"]), politica=pol, tol=tol12)
        # Definição 9: limiar a priori de B.
        nome_val = params["conjuntos_de_pares"]["validacao"].format(k=k)
        pares_val = ex.pares(nome_val)
        s_val, meta_val = validacao_b.calcular_escores(cfg, nome_val, progress=progresso)
        ctl.escalar(f"C19 B Fold {k + 1}: codes_sha256 da validação = do teste", str(meta_val.get("codes_sha256")),
                    str(d.meta_b.get("codes_sha256")))
        ctl.escalar(f"C19 B Fold {k + 1}: matcher da validação = do teste", meta_val.get("matcher") == d.meta_b.get("matcher"),
                    True)
        ctl.escalar(f"C19 B Fold {k + 1}: pairs_sha256 da validação", str(meta_val.get("pairs_sha256")),
                    comum.sha256_arquivo(layout.pairs_path(cfg, nome_val)))
        meta_art = validacao_b.meta_do_artefato(meta_val, k, ex.rotulo)
        caminho_art = ex.caminho_artefato(params["artefatos"]["escores_b_validacao"].format(k=k))
        conf = validacao_b.comparar_com_artefato(caminho_art, s_val, meta_art)
        if conf is not None:
            for chave_c, valor in conf.items():
                ctl.booleano(f"C20 Fold {k + 1}: artefato de validação existente, {chave_c}", valor)
        val_b_artefatos[k] = (s_val, meta_art, conf is None)
        gv, iv = biometric.split_scores(s_val, pares_val.label)
        linhas_val = validacao_b.linhas_do_fold(k, gv, iv, alvos_fmr_ap, params["limiar_a_priori"]["politicas_b"])
        for row in linhas_val:
            if row["fa_tolerados_regra"] is not None:
                ctl.booleano(f"C19 B Fold {k + 1} {row['politica']} {row['chave']}: FA de validação ≤ ⌊alvo·n + 1e-9⌋",
                             row["falsos_aceites_validacao"] <= row["fa_tolerados_regra"])
            val_b_rows.append(row)
            nome = "L2" if row["politica"] == "reject" else "L3"
            score, pol = lin[nome]
            g, i = biometric.split_scores(score, d.label)
            a_priori[("openiris", nome, row["chave"], k)] = _taxas_a_priori(
                ctl, f"openiris {row['politica']} {row['chave']} Fold {k + 1}", score, g, i, est, pol, row["limiar"],
                M, um, n_maiores, minimo, fmr_val=row["fmr_validacao"], fnmr_val=row["fnmr_validacao"],
                politica=pol, tol=tol12)
        del pares_val, gv, iv
        # Definição 11: interpolação.
        interp[k] = _interpolacao_fold(ctl, d, M, um, grade_r, niv["P1"][escopo_fold(k)]["a"]["eer"],
                                       niv["P1"][escopo_fold(k)]["b"]["eer"], niv["P2"][escopo_fold(k)]["b"]["eer"],
                                       pub.metricas[(k, "thousand", "openiris", "omit", "eer")], tol0, tol12,
                                       n_subjects=d.n_subjects)
        del lin, est, M

    # ------------------------------------------------------------------ (E) agregados
    etapa("agregados")
    n_ag = len(folds)
    resultados = _montar_resultados(params, folds, niv, sup, f30, grade_por_fold, d_cruz, d_seis, T6, det_pts,
                                    a_priori, interp, grade_r, ci_level, ablacoes, niv_ra, pub, ctl, tol0, n_ag,
                                    zero_int, dados, val_b_rows)

    # ------------------------------------------------------------------ (F) saídas
    etapa("saídas")
    artefatos = {}
    for k, (s_val, meta_art, novo) in sorted(val_b_artefatos.items()):
        caminho = ex.caminho_artefato(params["artefatos"]["escores_b_validacao"].format(k=k))
        if novo:
            validacao_b.gravar_artefato(caminho, s_val, meta_art)
        artefatos[str(caminho)] = {"sha256": comum.sha256_arquivo(caminho), "gravado_nesta_execucao": bool(novo)}
    resultados["resumo"]["artefatos_novos"] = artefatos
    resultados["resumo"]["controles_nao_conferidos"] = ctl.nao_conferidos
    escrever_saidas(ex, params, resultados, folds)
    etapa("concluído")
    return resultados["resumo"]


def _det_grid(params: Mapping[str, Any]) -> list[float]:
    """Definição 14: ``e1_analysis.ROC_FMR_GRID`` restrita a [10⁻⁵; 0,5], mais o alvo 1,0 (alcance do fold)."""
    from irisauth.experiments.e1_analysis import ROC_FMR_GRID

    lo, hi = float(params["det"]["fmr_min"]), float(params["det"]["fmr_max"])
    grade = [float(f) for f in ROC_FMR_GRID if lo <= f <= hi]
    return grade + [float(np.max(ROC_FMR_GRID))]


def _nivel_da_linha(niv: Mapping[str, Any], linha: str, escopo: str) -> dict[str, Estimate]:
    """Definição 3 ("De onde vêm os níveis"): L1 = P1.a; L2 = P1.b; L3 = P2.b; L4 = P2.a; L5; L6 = P3.a; L7 = P4.a."""
    origem = {"L1": ("P1", "a"), "L2": ("P1", "b"), "L3": ("P2", "b"), "L4": ("P2", "a"), "L5": ("L5", "value"),
              "L6": ("P3", "a"), "L7": ("P4", "a")}[linha]
    return niv[origem[0]][escopo][origem[1]]


def _taxas_a_priori(ctl: Controles, nome: str, score: np.ndarray, g: np.ndarray, i: np.ndarray, est: Estrutura,
                    pol: str, t: float, M: np.ndarray, um: np.ndarray, n_maiores: int, minimo: int, *,
                    fmr_val: float, fnmr_val: float, politica: str, tol: float) -> dict:
    """Definições 8 e 9 (aplicação ao teste): taxas no limiar fixo, réplicas (D3), FA e p_FA; controle C15."""
    fmr, fnmr = biometric.rates_at_threshold(g, i, float(t), politica)
    c = contagens_no_limiar(score, est, pol, t)
    r = resumo_de_suporte(c, n_maiores, minimo)
    fmr1, fnmr1 = taxas_por_replica(c, um)
    ctl.vetor(f"C15 {nome}: D3 com M = 1 = rates_at_threshold", [fmr1[0], fnmr1[0]], [fmr, fnmr], tol)
    fmr_b, fnmr_b = taxas_por_replica(c, M)
    return {"limiar": float(t), "fmr_validacao": float(fmr_val), "fnmr_validacao": float(fnmr_val),
            "fmr_teste": float(fmr), "fnmr_teste": float(fnmr), "fmr_replicas": fmr_b, "fnmr_replicas": fnmr_b,
            "falsos_aceites": r["falsos_aceites"], "pares_individuos_fa": r["pares_individuos_fa"],
            "fnm": r["fnm"], "genuinos_denominador": r["genuinos_denominador"],
            "individuos_denominador": r["individuos_denominador"],
            "impostores_denominador": r["impostores_denominador"],
            "pares_individuos_denominador": r["pares_individuos_denominador"],
            "suporte_suficiente": r["suporte_suficiente"], "politica": politica}


def _interpolacao_fold(ctl: Controles, d: DadosFold, M: np.ndarray, um: np.ndarray, grade_r: Sequence[int],
                       eer_a: Estimate, eer_b_p1: Estimate, eer_b_p2: Estimate, row_omit: Mapping[str, str],
                       tol0: float, tol12: float, *, n_subjects: int) -> dict[int, dict]:
    """Definição 11 num fold: EER_B(p) pontual e por réplica (D2), D_k(p), IC, piso; controle C13."""
    k = d.fold
    gen_b, imp_b = biometric.split_scores(d.s_b, d.label)
    g0 = int(np.isnan(gen_b).sum())
    g1 = int(gen_b.size - g0)
    ps = bootstrap.PairScoreSet(d.s_b, d.label, d.subj_a, d.subj_b, n_subjects, "reject")
    out: dict[int, dict] = {}
    for p in grade_r:
        w = peso_da_grade(p)
        ps_w = reponderar(ps, w)
        pontual = eer_ponderado(gen_b, imp_b, w)
        replicas = ps_w.evaluate(M, ("eer",))["eer"]
        com_um = float(ps_w.evaluate(um, ("eer",))["eer"][0])
        ctl.escalar(f"C13 Fold {k + 1} p = {p}: evaluate(M = 1) = estimativa ponderada", com_um, pontual, tol12)
        if p == 0:
            ctl.igual(f"C13 Fold {k + 1}: réplicas de EER_B(p = 0) = P1.b", replicas, eer_b_p1.samples)
            ctl.escalar(f"C13 Fold {k + 1}: EER_B(p = 0) = P1.b", pontual, eer_b_p1.estimate, tol0)
        if p == 100:
            ctl.igual(f"C13 Fold {k + 1}: réplicas de EER_B(p = 100) = P2.b", replicas, eer_b_p2.samples)
            ctl.escalar(f"C13 Fold {k + 1}: EER_B(p = 100) = metricas_por_fold (openiris, omit, eer)", pontual,
                        comum.numero(row_omit["value"]), tol12, fonte=f"{CSV_E1}/metricas_por_fold.csv")
        d_rep = np.asarray(eer_a.samples, dtype=np.float64) - replicas
        lo, hi = percentile_ci(d_rep, float(eer_a.ci_level))
        out[p] = {"r": p / 100.0, "eer_a": float(eer_a.estimate), "eer_b_r": pontual,
                  "d": float(eer_a.estimate) - pontual, "d_replicas": d_rep, "eer_b_replicas": replicas,
                  "ic_inferior": lo, "ic_superior": hi, "piso_fnmr_b": piso_fnmr(g0, g1, w),
                  "n_replicas_validas": int(np.isfinite(d_rep).sum())}
    del ps
    return out


def _zero_interval(params: Mapping[str, Any], cfg, pares, vetor: np.ndarray, folds: Sequence[int]) -> list[dict]:
    """Definição 7 (células já publicadas): Interval, B com ``omit``, EER e FNMR em 1% e 0,1%."""
    cel = params["zero_erro"]["celulas_publicadas"][0]
    alfa = float(params["zero_erro"]["alfa_unilateral"])
    g, i = biometric.split_scores(vetor, pares.label)
    gsub = np.asarray(pares.subj_a)[np.asarray(pares.label) == 1]
    validos = ~np.isnan(g)
    n_gen = int(validos.sum())
    m_ind = int(np.unique(gsub[validos]).size)
    n_imp_validos = int((~np.isnan(i)).sum())
    meta = dict(pares.meta)
    maximo = None
    try:
        maximo = int(cfg.protocol.max_impostor_pairs[cel["pairset"]])
    except (AttributeError, KeyError, TypeError):
        maximo = None
    nota = (f"{fmt_int(n_imp_validos)} impostores com escore, de uma amostra de {fmt_int(meta.get('n_impostor'))} "
            f"entre {fmt_int(meta.get('n_impostor_available'))} pares impostores disponíveis "
            f"(configs/base.yaml, max_impostor_pairs = {fmt_int(maximo) if maximo else 'n/d'}); o vetor é idêntico "
            f"nos folds {', '.join(str(k + 1) for k in folds)} (controle C14), por isso há uma linha só")
    linhas = []
    for met in cel["metricas"]:
        if met == "eer":
            valor = biometric.eer(g, i, cel["politica"])
            if valor != 0.0:
                continue
            ls, texto, fnm = None, f"{TEXTO_EER_ZERO}; {nota}", None
        else:
            alvo = _alvo_da_metrica(met)
            tp = biometric.threshold_at_fmr(g, i, alvo, cel["politica"])
            with np.errstate(invalid="ignore"):
                fnm = int(np.count_nonzero(g[validos] < tp["threshold"]))
            if fnm != 0:
                continue
            ls = limite_superior_zero(m_ind, alfa)
            texto = f"{texto_zero_fnmr(n_gen, m_ind, ls)}; {nota}"
        linhas.append({"origem": "célula publicada (metricas_por_fold.csv)", "dataset": cel["dataset"],
                       "linha": "B (openiris)", "politica": cel["politica"], "escopo": "folds_identicos",
                       "fold_relatorio": "Folds " + ", ".join(str(k + 1) for k in folds), "metrica": met,
                       "genuinos": n_gen, "individuos": m_ind, "fnm": fnm, "limite_superior_95": ls, "texto": texto})
    return linhas


# ============================================================================
# Montagem dos resultados (agregados e tabelas)
# ============================================================================

def _estimativa_de(valores: Sequence[float], replicas: Sequence[np.ndarray], ci_level: float, nome: str) -> Estimate:
    """Agregado pela média (ponto e réplica a réplica), como ``aggregate_repetitions``."""
    pontos = np.array([float(v) for v in valores], dtype=np.float64)
    amostras = np.vstack([np.asarray(r, dtype=np.float64) for r in replicas]).mean(axis=0)
    return Estimate.from_samples(nome, float(pontos.mean()), amostras, ci_level)


def _montar_resultados(params, folds, niv, sup, f30, grade_por_fold, d_cruz, d_seis, T6, det_pts, a_priori, interp,
                       grade_r, ci_level, ablacoes, niv_ra, pub, ctl: Controles, tol0, n_ag, zero_int, dados,
                       val_b_rows) -> dict:
    metricas = metricas_do_bloco(params)
    alvos_sup = [float(a) for a in params["suporte"]["alvos"]]
    n_maiores = int(params["suporte"]["n_maiores_pares"])
    minimo = int(params["suporte"]["minimo_pares_de_individuos"])
    escopos = [escopo_fold(k) for k in folds] + [ESCOPO_AGREGADO]
    n_boot = int(params["bootstrap"]["n_boot"])
    alfa = float(params["zero_erro"]["alfa_unilateral"])
    delta = float(params["interpolacao"]["delta_pp"]) / 100.0

    # --- suporte agregado
    sup_ag = {(L, alvo): agregar_suporte([sup[(L, k, alvo)] for k in folds], n_maiores) for L in LINHAS for alvo in alvos_sup}

    def suporte_de(L: str, escopo: str, met: str) -> dict | None:
        alvo = _alvo_da_metrica(met)
        if alvo is None or alvo not in alvos_sup:
            return None
        if escopo == ESCOPO_AGREGADO:
            a = sup_ag[(L, alvo)]
            return {"p": a["pares_individuos_fa"], "suficiente": a["suporte_suficiente"], "menor": a["menor_p_fa_fold"]}
        r = sup[(L, int(escopo.replace("fold", "")), alvo)]
        return {"p": r["pares_individuos_fa"], "suficiente": r["suporte_suficiente"], "menor": r["pares_individuos_fa"]}

    def motivo_suporte(s: dict | None, escopo: str, linha: str | None = None) -> str:
        """Incerteza (a): suporte baixo no fold (p_FA < 30) ou, no agregado, em algum fold."""
        if s is None or s["suficiente"]:
            return ""
        onde = f" em {linha}" if linha else ""
        if escopo == ESCOPO_AGREGADO:
            return (f"suporte baixo{onde}: p_FA < {minimo} em algum fold (menor fold: {s['menor']}; soma dos folds: "
                    f"{s['p']})")
        return f"suporte baixo{onde}: p_FA = {s['p']} < {minimo}"

    def motivo_replicas(e: Estimate) -> str:
        """Incerteza (g): menos réplicas válidas que n_boot."""
        return f"réplicas válidas: {e.n_valid} de {n_boot}" if e.n_valid < n_boot else ""

    def motivo_de(s: dict | None, e: Estimate, escopo: str) -> str:
        return "; ".join(p for p in (motivo_suporte(s, escopo), motivo_replicas(e)) if p)

    # --- fnmr_fmr_baixa.csv
    pareamento_da_linha = {"L1": "P1", "L2": "P1", "L3": "P2", "L4": "P2", "L5": None, "L6": None, "L7": None}
    niveis_rows = []
    for L in LINHAS:
        for escopo in escopos:
            nivel = _nivel_da_linha(niv, L, escopo)
            for met in metricas:
                e = nivel[met]
                s = suporte_de(L, escopo, met)
                niveis_rows.append({
                    "linha": L, "descricao": DESCRICAO_LINHA[L], "exploratoria": L in LINHAS_EXPLORATORIAS,
                    "origem": _origem(params, pareamento_da_linha[L], met), "escopo": escopo,
                    "fold_indice": None if escopo == ESCOPO_AGREGADO else int(escopo[4:]),
                    "fold_relatorio": rotulo_escopo(escopo, n_ag), "metrica": met, "estimativa": e.estimate,
                    "ic_inferior": e.ci_low, "ic_superior": e.ci_high, "erro_padrao": e.std_error,
                    "n_replicas_validas": e.n_valid, "pares_individuos_fa": None if s is None else s["p"],
                    "suporte_suficiente": None if s is None else s["suficiente"],
                    "ic_interpretavel": True if s is None else s["suficiente"], "motivo": motivo_de(s, e, escopo),
                })

    # --- diferencas.csv
    linhas_par = {"P1": ("L1", "L2"), "P2": ("L4", "L3"), "P3": ("L6", "L2"), "P4": ("L7", "L3")}
    estimanda_par = {pid: params["pareamentos"][pid]["estimanda"] for pid in linhas_par}
    expl_par = {pid: bool(params["pareamentos"][pid]["exploratoria"]) for pid in linhas_par}
    verdict = {"P1": pub.nao_inferioridade, "P2": pub.nao_inferioridade}
    dif_rows = []
    for pid, (La, Lb) in linhas_par.items():
        for escopo in escopos:
            for met in metricas:
                ea, eb, ed = (niv[pid][escopo][g][met] for g in ("a", "b", "diff"))
                sa, sb = suporte_de(La, escopo, met), suporte_de(Lb, escopo, met)
                interp_ok = (sa is None or sa["suficiente"]) and (sb is None or sb["suficiente"])
                # Uma diferença herda a marca de qualquer um dos lados.
                motivos = [m for m in (motivo_suporte(sa, escopo, La), motivo_suporte(sb, escopo, Lb),
                                       motivo_replicas(ed)) if m]
                rotulo = None
                if met == "eer" and pid in verdict:
                    sc = "aggregate" if escopo == ESCOPO_AGREGADO else escopo
                    row = verdict[pid].get((sc, "independent" if pid == "P1" else "common"))
                    rotulo = row["verdict"] if row else None
                dif_rows.append({
                    "pareamento": pid, "estimanda": estimanda_par[pid], "exploratoria": expl_par[pid],
                    "origem": _origem(params, pid, met), "escopo": escopo, "fold_relatorio": rotulo_escopo(escopo, n_ag),
                    "metrica": met, "a": ea.estimate, "b": eb.estimate, "diferenca": ed.estimate,
                    "ic_inferior": ed.ci_low, "ic_superior": ed.ci_high, "n_replicas_validas": ed.n_valid,
                    "ic_interpretavel": bool(interp_ok), "motivo": "; ".join(motivos),
                    "rotulo_registrado": rotulo,
                })

    # --- cruzamento.csv
    cruz_rows = []
    cruz_res: dict[str, dict[str, dict]] = {}
    for La, comp in (("L1", "L1 − L2"), ("L6", "L6 − L2")):
        cruz_res[La] = {}
        for k in folds:
            f = funcionais_cruzamento(d_cruz[La][k], grade_por_fold[k], int(dados[k].meta_pares["n_impostor"]))
            f_inf, f_sup = faixa_seis_pontos(T6, d_seis[La][k])
            cruz_res[La][escopo_fold(k)] = {**f, "d6": [float(x) for x in d_seis[La][k]], "faixa_inf": f_inf,
                                           "faixa_sup": f_sup}
        grades = [grade_por_fold[k] for k in folds]
        if any(g.shape != grades[0].shape or np.any(g != grades[0]) for g in grades):
            raise comum.ErroComplementar("as grades do cruzamento diferem entre folds (C10 exige o mesmo N)")
        d_media = np.mean(np.vstack([d_cruz[La][k] for k in folds]), axis=0)
        f = funcionais_cruzamento(d_media, grades[0], int(dados[folds[0]].meta_pares["n_impostor"]))
        d6_media = np.mean(np.vstack([d_seis[La][k] for k in folds]), axis=0)
        f_inf, f_sup = faixa_seis_pontos(T6, d6_media)
        fx = [cruz_res[La][escopo_fold(k)]["fmr_cruzamento"] for k in folds]
        fm = [cruz_res[La][escopo_fold(k)]["fmr_primeira_a_menor"] for k in folds]
        fxd, fmd = [x for x in fx if _finito(x)], [x for x in fm if _finito(x)]
        cruz_res[La][ESCOPO_AGREGADO] = {
            **f, "d6": [float(x) for x in d6_media], "faixa_inf": f_inf, "faixa_sup": f_sup,
            "fmr_cruzamento_min": min(fxd) if fxd else None, "fmr_cruzamento_max": max(fxd) if fxd else None,
            "fmr_primeira_a_menor_min": min(fmd) if fmd else None, "fmr_primeira_a_menor_max": max(fmd) if fmd else None,
        }
        for escopo in escopos:
            c = cruz_res[La][escopo]
            row = {"comparacao": comp, "exploratoria": La == "L6", "escopo": escopo,
                   "fold_relatorio": rotulo_escopo(escopo, n_ag), "situacao": f"{c['situacao']} ({SITUACOES[c['situacao']]})",
                   "fmr_cruzamento": c["fmr_cruzamento"], "fa_tolerados_cruzamento": c["fa_tolerados_cruzamento"],
                   "fmr_primeira_a_menor": c["fmr_primeira_a_menor"], "trocas_de_sinal": c["trocas_de_sinal"]}
            for alvo, v in zip(T6, c["d6"]):
                row[nome_coluna_d(alvo)] = v
            row["faixa_inf"], row["faixa_sup"] = c["faixa_inf"], c["faixa_sup"]
            if escopo == ESCOPO_AGREGADO:
                for chave in ("fmr_cruzamento_min", "fmr_cruzamento_max", "fmr_primeira_a_menor_min",
                              "fmr_primeira_a_menor_max"):
                    row[chave] = c[chave]
            cruz_rows.append(row)

    # --- suporte_fmr.csv e suporte_limite_30.csv
    sup_rows = []
    for L in LINHAS:
        for alvo in alvos_sup:
            for k in folds:
                r = sup[(L, k, alvo)]
                sup_rows.append({"linha": L, "escopo": escopo_fold(k), "fold_relatorio": comum.rotulo_fold(k), "alvo": alvo,
                                 **{c: r[c] for c in _COLUNAS_SUPORTE if c in r}, "soma_p_fa": None})
            a = sup_ag[(L, alvo)]
            sup_rows.append({"linha": L, "escopo": ESCOPO_AGREGADO, "fold_relatorio": rotulo_escopo(ESCOPO_AGREGADO, n_ag),
                             "alvo": alvo, "limiar": None, **{c: a[c] for c in _COLUNAS_SUPORTE if c in a and c != "limiar"},
                             "soma_p_fa": a["soma_p_fa"]})
    f30_rows = []
    f30_estrela = None
    for L in LINHAS:
        for k in folds:
            r = f30[(L, k)]
            f30_rows.append({"linha": L, "fold": k, "fold_relatorio": comum.rotulo_fold(k), "limiar_t30": r["limiar_t30"],
                             "falsos_aceites_t30": r["falsos_aceites_t30"], "f30": r["f30"]})
    validos = [f30[(L, k)]["f30"] for L in params["suporte"]["linhas_da_figura"] for k in folds if _finito(f30[(L, k)]["f30"])]
    if validos:
        f30_estrela = float(max(validos))
    f30_rows.append({"linha": "f30* (máximo de L1 a L4 nos folds)", "fold": None, "fold_relatorio": rotulo_escopo(ESCOPO_AGREGADO, n_ag),
                     "limiar_t30": None, "falsos_aceites_t30": None, "f30": f30_estrela})

    # --- limiar_a_priori.csv
    ap_rows = []
    ap_res: dict[tuple[str, str, str], dict] = {}
    grupos_ap = sorted({(s, L, c) for (s, L, c, _k) in a_priori}, key=lambda x: (x[0] != "cnn", x[0], x[1], x[2]))
    for (sistema, L, chave) in grupos_ap:
        pf = [a_priori[(sistema, L, chave, k)] for k in folds]
        politica = pf[0]["politica"]
        for k, r in zip(folds, pf):
            fe = Estimate.from_samples("fmr", r["fmr_teste"], r["fmr_replicas"], ci_level)
            ne = Estimate.from_samples("fnmr", r["fnmr_teste"], r["fnmr_replicas"], ci_level)
            ap_rows.append(_linha_a_priori(sistema, L, politica, chave, escopo_fold(k), comum.rotulo_fold(k), r["limiar"],
                                           r["fmr_validacao"], r["fnmr_validacao"], fe, ne, r["falsos_aceites"],
                                           r["pares_individuos_fa"], r["suporte_suficiente"]))
        fe = _estimativa_de([r["fmr_teste"] for r in pf], [r["fmr_replicas"] for r in pf], ci_level, "fmr")
        ne = _estimativa_de([r["fnmr_teste"] for r in pf], [r["fnmr_replicas"] for r in pf], ci_level, "fnmr")
        ok = all(r["suporte_suficiente"] for r in pf)
        linha = _linha_a_priori(sistema, L, politica, chave, ESCOPO_AGREGADO, rotulo_escopo(ESCOPO_AGREGADO, n_ag), None,
                                float(np.mean([r["fmr_validacao"] for r in pf])), float(np.mean([r["fnmr_validacao"] for r in pf])),
                                fe, ne, int(sum(r["falsos_aceites"] for r in pf)),
                                int(sum(r["pares_individuos_fa"] for r in pf)), ok)
        ap_rows.append(linha)
        ap_res[(sistema, L, chave)] = {"agregado": linha, "folds_fmr": [r["fmr_teste"] for r in pf],
                                       "menor_p_fa": min(r["pares_individuos_fa"] for r in pf),
                                       "fnm": int(sum(r["fnm"] for r in pf)), "por_fold": pf}

    # --- razao_eer.csv
    razao_rows = []
    razao_res = {}
    for pid in ("P1", "P2"):
        for escopo in escopos:
            r = razao_eer(niv[pid][escopo]["a"]["eer"], niv[pid][escopo]["b"]["eer"], ci_level)
            razao_rows.append({"pareamento": pid, "escopo": escopo, "fold_relatorio": rotulo_escopo(escopo, n_ag), **r})
            razao_res[(pid, escopo)] = r

    # --- interpolacao_reject_omit.csv
    interp_rows = []
    interp_ag: dict[int, dict] = {}
    for p in grade_r:
        pf = [interp[k][p] for k in folds]
        for k, r in zip(folds, pf):
            interp_rows.append({"r": r["r"], "escopo": escopo_fold(k), "fold_relatorio": comum.rotulo_fold(k),
                                "eer_a": r["eer_a"], "eer_b_r": r["eer_b_r"], "d": r["d"], "ic_inferior": r["ic_inferior"],
                                "ic_superior": r["ic_superior"], "piso_fnmr_b": r["piso_fnmr_b"],
                                "limite_superior_atinge_delta": bool(_finito(r["ic_superior"]) and r["ic_superior"] >= delta)})
        de = _estimativa_de([r["d"] for r in pf], [r["d_replicas"] for r in pf], ci_level, "d")
        ag = {"r": p / 100.0, "eer_a": float(np.mean([r["eer_a"] for r in pf])),
              "eer_b_r": float(np.mean([r["eer_b_r"] for r in pf])), "d": de.estimate, "ic_inferior": de.ci_low,
              "ic_superior": de.ci_high, "piso_fnmr_b": float(np.mean([r["piso_fnmr_b"] for r in pf])),
              "estimate": de}
        interp_ag[p] = ag
        interp_rows.append({"r": ag["r"], "escopo": ESCOPO_AGREGADO, "fold_relatorio": rotulo_escopo(ESCOPO_AGREGADO, n_ag),
                            "eer_a": ag["eer_a"], "eer_b_r": ag["eer_b_r"], "d": ag["d"], "ic_inferior": ag["ic_inferior"],
                            "ic_superior": ag["ic_superior"], "piso_fnmr_b": ag["piso_fnmr_b"],
                            "limite_superior_atinge_delta": bool(_finito(ag["ic_superior"]) and ag["ic_superior"] >= delta)})
    # C13: D(0) agregado = diff eer de C1 (P1).
    p0 = min(grade_r)
    d1 = niv["P1"][ESCOPO_AGREGADO]["diff"]["eer"]
    if ctl.agregado(ESCOPO_AGREGADO, "C13 D(0) agregado = diff eer de C1"):
        ctl.vetor("C13 D(0) agregado = diff eer de P1 (estimativa e IC)",
                  [interp_ag[p0]["d"], interp_ag[p0]["ic_inferior"], interp_ag[p0]["ic_superior"]],
                  [d1.estimate, d1.ci_low, d1.ci_high], tol0)
        ctl.igual("C13 réplicas de D(0) agregado = réplicas do diff eer de P1", interp_ag[p0]["estimate"].samples, d1.samples)
    rs = [p / 100.0 for p in grade_r]
    r_estrela, r_texto = ponto_de_virada(rs, [interp_ag[p]["ic_superior"] for p in grade_r], delta)
    r_k = {}
    for k in folds:
        rk, tk = ponto_de_virada(rs, [interp[k][p]["ic_superior"] for p in grade_r], delta)
        r_k[k] = {"r": rk, "texto": tk, "piso": interp[k][int(round(rk * 100))]["piso_fnmr_b"] if rk is not None else None}
    piso_estrela = interp_ag[int(round(r_estrela * 100))]["piso_fnmr_b"] if r_estrela is not None else None

    # --- ablacoes_pares_em_comum.csv
    abl_rows = []
    for var, leituras in ablacoes.items():
        for leitura, res in leituras.items():
            abl_rows.append({"variante": var, "escopo": "fold0", "fold_relatorio": comum.rotulo_fold(0), "leitura": leitura,
                             "eer_variante": res.a["eer"].estimate, "eer_a": res.b["eer"].estimate,
                             "diferenca": res.diff["eer"].estimate, "ic_inferior": res.diff["eer"].ci_low,
                             "ic_superior": res.diff["eer"].ci_high})
    var_r = params["ablacoes"]["braco_exploratorio_cinco_folds"]["variante"]
    for leitura, nv in niv_ra.items():
        for escopo in escopos:
            abl_rows.append({"variante": var_r, "escopo": escopo, "fold_relatorio": rotulo_escopo(escopo, n_ag),
                             "leitura": leitura, "eer_variante": nv[escopo]["a"]["eer"].estimate,
                             "eer_a": nv[escopo]["b"]["eer"].estimate, "diferenca": nv[escopo]["diff"]["eer"].estimate,
                             "ic_inferior": nv[escopo]["diff"]["eer"].ci_low, "ic_superior": nv[escopo]["diff"]["eer"].ci_high})

    # --- zero_erros.csv
    zero_rows = list(zero_int)
    for L in LINHAS:
        for alvo in alvos_sup:
            met = fnmr_at_fmr_name(alvo)
            itens = [(escopo_fold(k), comum.rotulo_fold(k), sup[(L, k, alvo)]) for k in folds]
            itens.append((ESCOPO_AGREGADO, rotulo_escopo(ESCOPO_AGREGADO, n_ag), sup_ag[(L, alvo)]))
            for escopo, rot, r in itens:
                zero_rows.extend(_linhas_zero(f"suporte (definição 6), FNMR em FMR = {fmt_alvo(alvo)}", "thousand", L,
                                              _politica_da_linha(L), escopo, rot, met, r, alfa))
    for (sistema, L, chave), res in ap_res.items():
        itens = [(escopo_fold(k), comum.rotulo_fold(k), r) for k, r in zip(folds, res["por_fold"])]
        ag = res["agregado"]
        itens.append((ESCOPO_AGREGADO, rotulo_escopo(ESCOPO_AGREGADO, n_ag), {
            "fnm": res["fnm"], "genuinos_denominador": int(sum(r["genuinos_denominador"] for r in res["por_fold"])),
            "individuos_denominador": int(sum(r["individuos_denominador"] for r in res["por_fold"])),
            "falsos_aceites": ag["falsos_aceites"],
            "impostores_denominador": int(sum(r["impostores_denominador"] for r in res["por_fold"])),
            "pares_individuos_denominador": int(sum(r["pares_individuos_denominador"] for r in res["por_fold"]))}))
        for escopo, rot, r in itens:
            zero_rows.extend(_linhas_zero(f"limiar a priori (definição {'8' if sistema != 'openiris' else '9'}), chave {chave}",
                                          "thousand", L, _politica_da_linha(L), escopo, rot, f"taxas no limiar {chave}", r,
                                          alfa))
    for L in LINHAS:
        for escopo in escopos:
            e = _nivel_da_linha(niv, L, escopo)["eer"]
            if e.estimate == 0.0:
                zero_rows.append({"origem": "EER (definição 4)", "dataset": "thousand", "linha": L,
                                  "politica": _politica_da_linha(L), "escopo": escopo,
                                  "fold_relatorio": rotulo_escopo(escopo, n_ag), "metrica": "eer", "genuinos": None,
                                  "individuos": None, "fnm": None, "limite_superior_95": None, "texto": TEXTO_EER_ZERO})

    # --- estimandas.csv
    est_rows = linhas_estimandas(params, niv, suporte_de, sup_ag, alvos_sup, metricas, pub)

    # --- DET
    det = _curvas_det(params, det_pts, folds, niv)

    resumo = {
        "folds": folds, "folds_relatorio": [comum.rotulo_fold(k) for k in folds],
        "execucao_com_todos_os_folds": ctl.aplicar_agregado,
        "cruzamento": {comp: {escopo: {k: v for k, v in c.items() if k != "d6"} | {"d_seis_pontos": dict(zip(
            [fmt_alvo(a) for a in T6], c["d6"]))} for escopo, c in cruz_res[La].items()}
            for La, comp in (("L1", "L1 − L2"), ("L6", "L6 − L2 (exploratória)"))},
        "f30_estrela": f30_estrela,
        "interpolacao": {"r_estrela": r_estrela, "texto": r_texto, "piso_fnmr_b_em_r_estrela": piso_estrela,
                         "r_estrela_por_fold": {comum.rotulo_fold(k): v for k, v in r_k.items()}, "delta": delta},
        "razao_eer": {f"{pid} {escopo}": r for (pid, escopo), r in razao_res.items()},
        "n_controles": len(ctl.ex.controles),
        "controles": [{"nome": c["nome"], "ok": c["ok"]} for c in ctl.ex.controles],
        "desvios_declarados": DESVIOS_DECLARADOS,
    }
    return {
        "niveis": niveis_rows, "diferencas": dif_rows, "cruzamento": cruz_rows, "suporte": sup_rows,
        "suporte_30": f30_rows, "zero": zero_rows, "limiares_b": val_b_rows, "a_priori": ap_rows,
        "razao": razao_rows, "interpolacao": interp_rows, "ablacoes": abl_rows, "estimandas": est_rows,
        "det": det, "resumo": resumo,
        # para o relatório
        "_niv": niv, "_sup_ag": sup_ag, "_cruz": cruz_res, "_ap": ap_res, "_razao": razao_res, "_interp_ag": interp_ag,
        "_r": (r_estrela, r_texto, piso_estrela, r_k), "_abl": ablacoes, "_niv_ra": niv_ra, "_pub": pub,
        "_suporte_de": suporte_de, "_n_ag": n_ag, "_f30": f30_estrela, "_sup": sup,
    }


DESVIOS_DECLARADOS = [
    "R2, situação S4: a frase prevista com f⁻ não localiza o cruzamento (f⁻ é o menor ponto da grade em S4); a "
    "frase de S4 não é escrita com número.",
    "Todos os CSV levam a coluna 'rotulo' (regra 3 do plano: rótulo em toda tabela) e, onde a lista de colunas "
    "não trazia, 'fold_relatorio' (definição 15: fold por índice e por rótulo).",
]

_COLUNAS_SUPORTE = ("limiar", "impostores_denominador", "pares_individuos_denominador", "falsos_aceites", "fmr_realizada",
                    "pares_individuos_fa", "fracao_10_maiores", "genuinos_denominador", "individuos_denominador", "fnm",
                    "individuos_com_fnm", "fnmr", "suporte_suficiente")


def _politica_da_linha(L: str) -> str:
    return "reject" if L in ("L1", "L2", "L6") else "omit"


def _linha_a_priori(sistema, L, politica, chave, escopo, rot, limiar, fmr_val, fnmr_val, fe: Estimate, ne: Estimate,
                    fa, p_fa, suficiente) -> dict:
    return {"sistema": sistema, "linha": L, "exploratoria": L in LINHAS_EXPLORATORIAS, "politica": politica,
            "chave": chave, "escopo": escopo, "fold_relatorio": rot, "limiar": limiar, "fmr_validacao": fmr_val,
            "fnmr_validacao": fnmr_val, "fmr_teste": fe.estimate, "fmr_ic_inferior": fe.ci_low,
            "fmr_ic_superior": fe.ci_high, "fnmr_teste": ne.estimate, "fnmr_ic_inferior": ne.ci_low,
            "fnmr_ic_superior": ne.ci_high, "falsos_aceites": fa, "pares_individuos_fa": p_fa,
            "n_replicas_validas": int(min(fe.n_valid, ne.n_valid)), "ic_interpretavel": bool(suficiente)}


def _linhas_zero(origem, dataset, L, politica, escopo, rot, metrica, r: Mapping[str, Any], alfa) -> list[dict]:
    """Definição 7: uma linha por célula de FNMR com FNM = 0 e por célula de FMR com FA = 0."""
    out = []
    if int(r["fnm"]) == 0 and int(r["genuinos_denominador"]) > 0:
        m = int(r["individuos_denominador"])
        ls = limite_superior_zero(m, alfa)
        out.append({"origem": origem, "dataset": dataset, "linha": L, "politica": politica, "escopo": escopo,
                    "fold_relatorio": rot, "metrica": f"fnmr ({metrica})", "genuinos": int(r["genuinos_denominador"]),
                    "individuos": m, "fnm": 0, "limite_superior_95": ls,
                    "texto": texto_zero_fnmr(int(r["genuinos_denominador"]), m, ls)})
    if int(r["falsos_aceites"]) == 0 and int(r["impostores_denominador"]) > 0:
        m = int(r["pares_individuos_denominador"])
        ls = limite_superior_zero(m, alfa)
        out.append({"origem": origem, "dataset": dataset, "linha": L, "politica": politica, "escopo": escopo,
                    "fold_relatorio": rot, "metrica": f"fmr ({metrica})", "genuinos": None, "individuos": m,
                    "fnm": None, "limite_superior_95": ls,
                    "texto": texto_zero_fmr(int(r["impostores_denominador"]), m, ls)})
    return out


def linhas_estimandas(params, niv, suporte_de, sup_ag, alvos_sup, metricas, pub) -> list[dict]:
    """Definição 13: tabela estimanda × desfecho (só agregados), com A [IC], B [IC] e A − B [IC] por métrica."""
    linhas = [("P1", "sistema_de_captura_unica", False, "L1", "L2"),
              ("P2", "comparador_pares_em_comum", False, "L4", "L3"),
              ("L5", "pares_que_b_nao_compara", False, "L5", None),
              ("P3", "sistema_de_captura_unica", True, "L6", "L2"),
              ("P4", "comparador_pares_em_comum", True, "L7", "L3")]
    out = []
    E = ESCOPO_AGREGADO
    primeiro = alvos_sup[0]
    total_gen = None
    for pid, estimanda, expl, La, Lb in linhas:
        row: dict[str, Any] = {"pareamento": pid, "estimanda": ROTULO_ESTIMANDA[estimanda], "exploratoria": expl}
        for met in metricas:
            prefixo = _prefixo_metrica(met)
            na = _nivel_da_linha(niv, La, E)[met]
            nb = _nivel_da_linha(niv, Lb, E)[met] if Lb else None
            nd = niv[pid][E]["diff"][met] if pid != "L5" else None
            sa = suporte_de(La, E, met)
            sb = suporte_de(Lb, E, met) if Lb else None
            ok_a = sa is None or sa["suficiente"]
            ok_b = sb is None or sb["suficiente"]
            ok_d = ok_a and ok_b
            row[f"{prefixo}_origem"] = _origem(params, pid if pid != "L5" else None, met)
            for parte, e, ok, s in (("a", na, ok_a, sa), ("b", nb, ok_b, sb)):
                row[f"{prefixo}_{parte}"] = None if e is None else e.estimate
                row[f"{prefixo}_{parte}_ic_inferior"] = e.ci_low if (e is not None and ok) else None
                row[f"{prefixo}_{parte}_ic_superior"] = e.ci_high if (e is not None and ok) else None
                row[f"{prefixo}_{parte}_suporte_pares"] = None if (s is None or ok) else s["p"]
            row[f"{prefixo}_diferenca"] = None if nd is None else nd.estimate
            row[f"{prefixo}_diferenca_ic_inferior"] = nd.ci_low if (nd is not None and ok_d) else None
            row[f"{prefixo}_diferenca_ic_superior"] = nd.ci_high if (nd is not None and ok_d) else None
            limitante = min([s for s in (sa, sb) if s is not None and not s["suficiente"]], key=lambda s: s["menor"],
                            default=None)
            row[f"{prefixo}_diferenca_suporte_pares"] = None if (nd is None or limitante is None) else limitante["p"]
        rotulo = None
        if pid in ("P1", "P2"):
            r = pub.nao_inferioridade.get(("aggregate", "independent" if pid == "P1" else "common"))
            rotulo = r["verdict"] if r else None
        row["rotulo_registrado_eer"] = rotulo
        base = sup_ag[(La, primeiro)]
        g_total = sup_ag[("L1", primeiro)]["genuinos_denominador"]
        total_gen = g_total if total_gen is None else total_gen
        row["genuinos_usados"] = base["genuinos_denominador"]
        row["impostores_usados"] = base["impostores_denominador"]
        row["individuos_usados"] = base["individuos_denominador"]
        row["genuinos_do_conjunto"] = g_total
        row["fracao_genuinos_excluida"] = 1.0 - base["genuinos_denominador"] / g_total if g_total else None
        out.append(row)
    return out


def _prefixo_metrica(met: str) -> str:
    alvo = _alvo_da_metrica(met)
    if alvo is None:
        return met
    return "fnmr_" + f"{100.0 * alvo:g}".replace(".", "_")


# ============================================================================
# Definição 14: figura DET
# ============================================================================

def media_e_faixa(curvas: Sequence[Mapping[str, np.ndarray]], grade: np.ndarray, alcance_alvo: float) -> dict | None:
    """Definição 14: média e faixa (mínimo a máximo) das FNMR dos folds na escala linear; a FMR acima do
    alcance de algum fold (a FMR do ponto conservador no maior alvo, como em ``_vertical_average``) não é
    desenhada."""
    if not curvas:
        return None
    alvos = np.asarray(curvas[0]["fmr_target"], dtype=np.float64)
    pos = np.flatnonzero(alvos == float(alcance_alvo))
    alcance = min(float(np.asarray(c["fmr"])[pos[0]]) for c in curvas) if pos.size else float("inf")
    sel = np.isin(alvos, grade)
    pilha = np.vstack([np.asarray(c["fnmr"], dtype=np.float64)[sel] for c in curvas])
    fmr = alvos[sel]
    manter = np.all(np.isfinite(pilha), axis=0) & (fmr <= alcance * (1.0 + 1e-12))
    return {"fmr": fmr[manter], "media": pilha[:, manter].mean(axis=0), "minimo": pilha[:, manter].min(axis=0),
            "maximo": pilha[:, manter].max(axis=0), "alcance": alcance}


def _curvas_det(params, det_pts, folds, niv) -> dict:
    lo, hi = float(params["det"]["fmr_min"]), float(params["det"]["fmr_max"])
    grade_full = np.asarray(_det_grid(params))
    grade = grade_full[(grade_full >= lo) & (grade_full <= hi)]
    alcance_alvo = float(grade_full[-1])
    out = {}
    for L in params["det"]["linhas"]:
        mf = media_e_faixa([det_pts[L][k] for k in folds], grade, alcance_alvo)
        marcadores = []
        for alvo in params["suporte"]["alvos"]:
            met = fnmr_at_fmr_name(float(alvo))
            marcadores.append((float(alvo), float(_nivel_da_linha(niv, L, ESCOPO_AGREGADO)[met].estimate)))
        out[L] = {**(mf or {}), "marcadores": marcadores}
    return out


def figura_det(ex: comum.Execucao, params: Mapping[str, Any], det: Mapping[str, Any], f30_estrela: float | None,
               nome: str):
    """Definição 14: DET de L1 a L4 (média e faixa dos folds), eixos de desvio normal em [10⁻⁵; 0,5], marcas
    ``plots._DET_TICKS``, valores fora dos limites cortados no limite, sombra em FMR < f₃₀* e marcadores nos
    quatro alvos. Título com ``Execucao.legenda``; PNG de 200 dpi."""
    import matplotlib
    from scipy.special import ndtri

    from irisauth.metrics import plots

    lo = float(params["det"]["fmr_min"])
    hi = float(params["det"]["fmr_max"])
    ylo, yhi = float(params["det"]["fnmr_min"]), float(params["det"]["fnmr_max"])
    fig, ax = plots._new_figure((6.4, 6.6))
    with matplotlib.rc_context(plots._RC):
        zx = lambda v: ndtri(np.clip(np.asarray(v, dtype=np.float64), lo, hi))  # noqa: E731
        zy = lambda v: ndtri(np.clip(np.asarray(v, dtype=np.float64), ylo, yhi))  # noqa: E731
        if f30_estrela is not None and _finito(f30_estrela) and f30_estrela > lo:
            ax.axvspan(float(zx(lo)), float(zx(min(f30_estrela, hi))), color="#d9d9d9", alpha=0.6, zorder=0,
                       label=f"FMR < f₃₀* = {fmt_sig3_pct(f30_estrela)}% (menos de 30 pares de indivíduos)")
        for (L, curva), estilo in zip(det.items(), plots.SERIES_STYLES):
            if curva.get("fmr") is None or len(curva["fmr"]) == 0:
                continue
            x = zx(curva["fmr"])
            ax.fill_between(x, zy(curva["minimo"]), zy(curva["maximo"]), color=estilo["color"], alpha=0.15, linewidth=0)
            ax.plot(x, zy(curva["media"]), color=estilo["color"], linestyle=estilo["linestyle"], linewidth=1.4,
                    label=f"{L}: {DESCRICAO_LINHA[L]}")
            mx = [m[0] for m in curva["marcadores"]]
            my = [m[1] for m in curva["marcadores"]]
            ax.plot(zx(mx), zy(my), linestyle="none", marker=estilo["marker"], color=estilo["color"],
                    markerfacecolor="white", markersize=5)
        ticks_x = [t for t in plots._DET_TICKS if lo <= t <= hi]
        ticks_y = [t for t in plots._DET_TICKS if ylo <= t <= yhi]
        ax.set_xticks(ndtri(ticks_x), [plots.format_percent(t) for t in ticks_x])
        ax.set_yticks(ndtri(ticks_y), [plots.format_percent(t) for t in ticks_y])
        ax.set_xlim(float(ndtri(lo)), float(ndtri(hi)))
        ax.set_ylim(float(ndtri(ylo)), float(ndtri(yhi)))
        ax.grid(True)
        ax.set_xlabel("FMR (limiar conservador; média dos folds)")
        ax.set_ylabel("FNMR")
        ax.set_title(ex.legenda("E1: DET com reject e nos pares em comum"), fontsize=8)
        plots._legend_below(fig, ax)
    return ex.figura(fig, nome)


# ============================================================================
# Saídas
# ============================================================================

COLUNAS = {
    "niveis": ["linha", "descricao", "exploratoria", "origem", "escopo", "fold_indice", "fold_relatorio", "metrica",
               "estimativa", "ic_inferior", "ic_superior", "erro_padrao", "n_replicas_validas", "pares_individuos_fa",
               "suporte_suficiente", "ic_interpretavel", "motivo"],
    "diferencas": ["pareamento", "estimanda", "exploratoria", "origem", "escopo", "fold_relatorio", "metrica", "a", "b",
                   "diferenca", "ic_inferior", "ic_superior", "n_replicas_validas", "ic_interpretavel", "motivo",
                   "rotulo_registrado"],
    "cruzamento": ["comparacao", "exploratoria", "escopo", "fold_relatorio", "situacao", "fmr_cruzamento",
                   "fa_tolerados_cruzamento", "fmr_primeira_a_menor", "trocas_de_sinal", "d_1", "d_0_1", "d_0_05",
                   "d_0_02", "d_0_01", "d_0_001", "faixa_inf", "faixa_sup", "fmr_cruzamento_min", "fmr_cruzamento_max",
                   "fmr_primeira_a_menor_min", "fmr_primeira_a_menor_max"],
    "suporte": ["linha", "escopo", "fold_relatorio", "alvo", "limiar", "impostores_denominador",
                "pares_individuos_denominador", "falsos_aceites", "fmr_realizada", "pares_individuos_fa",
                "fracao_10_maiores", "genuinos_denominador", "individuos_denominador", "fnm", "individuos_com_fnm",
                "fnmr", "suporte_suficiente", "soma_p_fa"],
    "suporte_30": ["linha", "fold", "fold_relatorio", "limiar_t30", "falsos_aceites_t30", "f30"],
    "zero": ["origem", "dataset", "linha", "politica", "escopo", "fold_relatorio", "metrica", "genuinos", "individuos",
             "fnm", "limite_superior_95", "texto"],
    "limiares_b": ["fold", "fold_relatorio", "politica", "chave", "limiar", "fmr_validacao", "fnmr_validacao",
                   "falsos_aceites_validacao", "genuinos_com_escore", "genuinos_sem_escore", "impostores_com_escore",
                   "impostores_sem_escore"],
    "a_priori": ["sistema", "linha", "exploratoria", "politica", "chave", "escopo", "fold_relatorio", "limiar",
                 "fmr_validacao", "fnmr_validacao", "fmr_teste", "fmr_ic_inferior", "fmr_ic_superior", "fnmr_teste",
                 "fnmr_ic_inferior", "fnmr_ic_superior", "falsos_aceites", "pares_individuos_fa", "n_replicas_validas",
                 "ic_interpretavel"],
    "razao": ["pareamento", "escopo", "fold_relatorio", "eer_a", "eer_b", "razao", "ic_inferior", "ic_superior",
              "replicas_com_denominador_zero"],
    "interpolacao": ["r", "escopo", "fold_relatorio", "eer_a", "eer_b_r", "d", "ic_inferior", "ic_superior",
                     "piso_fnmr_b", "limite_superior_atinge_delta"],
    "ablacoes": ["variante", "escopo", "fold_relatorio", "leitura", "eer_variante", "eer_a", "diferenca", "ic_inferior",
                 "ic_superior"],
}
SAIDA_DA_TABELA = {"niveis": "niveis", "diferencas": "diferencas", "estimandas": "estimandas", "cruzamento": "cruzamento",
                   "suporte": "suporte", "suporte_30": "suporte_limite_30", "zero": "zero_erros",
                   "limiares_b": "limiares_b_validacao", "a_priori": "limiar_a_priori", "razao": "razao_eer",
                   "interpolacao": "interpolacao", "ablacoes": "ablacoes"}


def escrever_saidas(ex: comum.Execucao, params: Mapping[str, Any], res: Mapping[str, Any], folds: Sequence[int]) -> None:
    """Saídas do bloco (seção "Saídas" da especificação), todas com o rótulo da execução."""
    nomes = params["saidas"]
    for tabela, chave_saida in SAIDA_DA_TABELA.items():
        linhas = [dict(r, rotulo=ex.rotulo) for r in res[tabela]]
        if tabela == "limiares_b":
            linhas = [dict(r, fold_relatorio=comum.rotulo_fold(int(r["fold"]))) for r in linhas]
        colunas = (COLUNAS[tabela] + ["rotulo"]) if tabela in COLUNAS else (list(linhas[0].keys()) if linhas else ["rotulo"])
        ex.csv(nomes[chave_saida], linhas, colunas)
    figura_det(ex, params, res["det"], res["resumo"]["f30_estrela"], nomes["figura_det"])
    ex.json(nomes["resumo"], res["resumo"])
    ex.relatorio("E1: alcance da conclusão (C03)", relatorio_md(ex, params, res, folds), nome=nomes["relatorio"])
    ex.finalizar(res["resumo"])


# ============================================================================
# Relatório (leitura prevista R1 a R9)
# ============================================================================

def _texto_nivel(e: Estimate, ok: bool) -> str:
    return f"{fmt_pct(e.estimate)}% {fmt_ic(e.ci_low, e.ci_high)}" if ok else f"{fmt_pct(e.estimate)}%"


def frase_r1(f: float, estimanda: str, ea: Estimate, eb: Estimate, ed: Estimate, sa: dict | None, sb: dict | None,
             registrado: bool, incluir_prefixo: bool = True) -> str:
    """R1: "Em FMR = f, na estimanda E, a FNMR de A é x% [IC] e a de B é y% [IC]; A − B = d [IC] p.p." e a frase
    de sinal (ou a de suporte baixo); "(desfecho registrado)" em 1% e 0,1%, "(post hoc)" em 0,01% e 0,001%."""
    ok_a = sa is None or sa["suficiente"]
    ok_b = sb is None or sb["suficiente"]
    marca = "(desfecho registrado)" if registrado else "(post hoc)"
    corpo = (f"na estimanda {estimanda}, a FNMR de A é {_texto_nivel(ea, ok_a)} e a de B é {_texto_nivel(eb, ok_b)}; "
             f"A − B = {fmt_pp(ed.estimate)}")
    if ok_a and ok_b:
        corpo += f" {fmt_ic(ed.ci_low, ed.ci_high, fmt_pp)} p.p.; {frase_sinal(ed.ci_low, ed.ci_high)}"
    else:
        baixo = min([s for s in (sa, sb) if s is not None and not s["suficiente"]], key=lambda s: s["menor"])
        corpo += f" p.p.; {frase_suporte_baixo(baixo['p'], baixo['menor'])}"
    if incluir_prefixo:
        return f"Em FMR = {fmt_alvo(f)} {marca}, {corpo}."
    return corpo


def frase_r1b(estimanda: str, ea: Estimate, eb: Estimate, ed: Estimate) -> str:
    """R1b: "AUC de A x [IC], de B y [IC]; A − B = d [IC]" e a frase de sinal."""
    f4 = lambda v: fmt_num(v, 4)  # noqa: E731
    return (f"Na estimanda {estimanda}, AUC de A {f4(ea.estimate)} {fmt_ic(ea.ci_low, ea.ci_high, f4)}, de B "
            f"{f4(eb.estimate)} {fmt_ic(eb.ci_low, eb.ci_high, f4)}; A − B = {f4(ed.estimate)} "
            f"{fmt_ic(ed.ci_low, ed.ci_high, f4)}; {frase_sinal(ed.ci_low, ed.ci_high)}.")


def frase_r3(n_gen: int, m_ind: int, eer5: Estimate, f5: Estimate, s5: dict | None, eer4: Estimate, f4: Estimate) -> str:
    """R3: pares que B não compara, lado a lado com os pares em comum, sem frase sobre a diferença."""
    ok = s5 is None or s5["suficiente"]
    fnmr_txt = f"{fmt_pct(f5.estimate)}% {fmt_ic(f5.ci_low, f5.ci_high)}" if ok else (
        f"{fmt_pct(f5.estimate)}% ({frase_suporte_baixo(s5['p'], s5['menor'])})")
    return (f"Nos pares em que B não gera template de ao menos uma das imagens ({fmt_int(n_gen)} genuínos de "
            f"{fmt_int(m_ind)} indivíduos), A tem EER {fmt_pct(eer5.estimate)}% {fmt_ic(eer5.ci_low, eer5.ci_high)} e "
            f"FNMR em 0,1% de {fnmr_txt}, com o limiar recalculado nesses pares; nos pares em comum, "
            f"{fmt_pct(eer4.estimate)}% e {fmt_pct(f4.estimate)}%.")


def frase_r4(f: float, L: str, a: Mapping[str, Any]) -> str:
    """R4: "Em FMR = f, o limiar de L é fixado por FA falsos aceites de p pares de indivíduos; os 10 maiores
    respondem por q%." e a marca de suporte insuficiente."""
    q = a["fracao_10_maiores"]
    texto = (f"Em FMR = {fmt_alvo(f)}, o limiar de {L} ({DESCRICAO_LINHA[L]}) é fixado por {fmt_int(a['falsos_aceites'])} "
             f"falsos aceites de {fmt_int(a['pares_individuos_fa'])} pares de indivíduos; ")
    texto += f"os 10 maiores respondem por {fmt_pct(q)}%" if _finito(q) else "não há falso aceite"
    if not a["suporte_suficiente"]:
        texto += "; abaixo do suporte mínimo fixado (30 pares em cada fold)"
    return texto + "."


def frase_r5(sistema: str, L: str, chave: str, linha: Mapping[str, Any], folds_fmr: Sequence[float], menor_p: int) -> str:
    """R5: limiar a priori (chaves de FMR e de EER), com as ressalvas de cada sistema."""
    ok = bool(linha["ic_interpretavel"])
    fmr_txt = (f"{fmt_pct(linha['fmr_teste'], 3)}% {fmt_ic(linha['fmr_ic_inferior'], linha['fmr_ic_superior'], lambda v: fmt_pct(v, 3))}"
               if ok else f"{fmt_pct(linha['fmr_teste'], 3)}%")
    fnmr_txt = (f"{fmt_pct(linha['fnmr_teste'])}% {fmt_ic(linha['fnmr_ic_inferior'], linha['fnmr_ic_superior'])}"
                if ok else f"{fmt_pct(linha['fnmr_teste'])}%")
    nome = f"{L} ({DESCRICAO_LINHA[L]})"
    if chave == "eer":
        texto = f"No limiar de EER da validação, a FMR de teste de {nome} é {fmr_txt} e a FNMR é {fnmr_txt}"
    else:
        nominal = float(chave.split("_", 1)[1])
        texto = (f"No limiar da validação para FMR nominal {fmt_alvo(nominal)}, a FMR de teste de {nome} é {fmr_txt} "
                 f"(folds de {fmt_pct(min(folds_fmr), 3)}% a {fmt_pct(max(folds_fmr), 3)}%) e a FNMR é {fnmr_txt}")
        if ok:
            texto += f"; {frase_nominal(linha['fmr_ic_inferior'], linha['fmr_ic_superior'], nominal)}"
    if not ok:
        texto += f"; {frase_suporte_baixo(linha['pares_individuos_fa'], menor_p)}"
    if sistema in ("cnn", "resnet50"):
        texto += "; os pares de validação também escolheram a época do modelo"
    elif linha["politica"] == "reject":
        texto += ("; a FNMR inclui a fração de genuínos sem template e a FMR mantém os impostores sem template no "
                  "denominador")
        if chave == "eer":
            texto += ("; limiar marcado: o ponto de EER com reject cai onde domina a falha de extração (FMR de "
                      "validação em torno de 13%)")
    else:
        texto += "; limiar pela regra do treino aplicada só aos impostores com escore"
    return texto + "."


def frase_r6(r1: Mapping[str, Any], r2: Mapping[str, Any]) -> str:
    """R6: "EER(A)/EER(B) = x [IC] com reject e y [IC] nos pares em comum" e as frases sobre 1."""
    def parte(r):
        if r["replicas_com_denominador_zero"]:
            return f"{fmt_num(r['razao'], 2)} (sem IC: {r['replicas_com_denominador_zero']} réplicas com denominador 0)"
        return f"{fmt_num(r['razao'], 2)} {fmt_ic(r['ic_inferior'], r['ic_superior'], lambda v: fmt_num(v, 2))}"
    return (f"EER(A)/EER(B) = {parte(r1)} com `reject` e {parte(r2)} nos pares em comum; com `reject`, "
            f"{frase_um(r1['ic_inferior'], r1['ic_superior'])}; nos pares em comum, "
            f"{frase_um(r2['ic_inferior'], r2['ic_superior'])}.")


def frase_r7(r_estrela: float | None, piso: float | None) -> str:
    """R7: ponto de virada da interpolação, com o complemento fixo."""
    if r_estrela is None:
        texto = "O limite superior de D(r) não chega a δ = 1 p.p. em [0; 1]"
    elif r_estrela == 0.0:
        texto = f"O limite superior de D(r) chega já em r = 0 a δ = 1 p.p. (piso de FNMR de B de {fmt_pct(piso)}%)"
    else:
        texto = (f"O limite superior de D(r) chega a δ = 1 p.p. em r* = {fmt_num(r_estrela, 2)}, quando o piso de FNMR "
                 f"de B é {fmt_pct(piso)}%")
    return texto + "; interpolação entre políticas, não modelo de nova captura; r = 1 não é a leitura dos pares em comum."


def relatorio_md(ex: comum.Execucao, params: Mapping[str, Any], res: Mapping[str, Any], folds: Sequence[int]) -> str:
    """Corpo do ``relatorio.md``: leituras previstas (só agregados), parágrafo-proposta, tabelas, figura e o que já foi visto."""
    niv, sup_ag, cruz, ap, razao = res["_niv"], res["_sup_ag"], res["_cruz"], res["_ap"], res["_razao"]
    suporte_de = res["_suporte_de"]
    n_ag = res["_n_ag"]
    E = ESCOPO_AGREGADO
    alvos = [float(a) for a in params["suporte"]["alvos"]]
    registrados = {0.01, 0.001}
    L_ = []
    if len(folds) != len(params["folds"]):
        L_ += [f"> **Rascunho com {len(folds)} fold(s) ({', '.join(comum.rotulo_fold(k) for k in folds)}): o "
               "'agregado' é a média só desses folds e os controles de escopo agregado não foram conferidos.**", ""]
    L_ += ["## Leitura prevista (só agregados)", ""]
    # R1 e R1b
    L_ += ["### Diferenças de FNMR (R1) e AUC (R1b)", ""]
    for pid, La, Lb in (("P1", "L1", "L2"), ("P2", "L4", "L3")):
        est_txt = ROTULO_ESTIMANDA[params["pareamentos"][pid]["estimanda"]]
        for f in alvos:
            met = fnmr_at_fmr_name(f)
            L_.append("- " + frase_r1(f, est_txt, niv[pid][E]["a"][met], niv[pid][E]["b"][met], niv[pid][E]["diff"][met],
                                      suporte_de(La, E, met), suporte_de(Lb, E, met), f in registrados))
        L_.append("- " + frase_r1b(est_txt, niv[pid][E]["a"]["auc"], niv[pid][E]["b"]["auc"], niv[pid][E]["diff"]["auc"]))
    L_ += [""]
    # R2
    folds_fx = [cruz["L1"][escopo_fold(k)]["fmr_cruzamento"] for k in folds]
    r2 = frase_r2(cruz["L1"][E], folds_fx, len(folds))
    folds_fx6 = [cruz["L6"][escopo_fold(k)]["fmr_cruzamento"] for k in folds]
    L_ += ["### Cruzamento com `reject` (R2)", "", r2, "",
           "Exploratório (L6 no lugar de L1): " + frase_r2(cruz["L6"][E], folds_fx6, len(folds)), ""]
    # R3
    s5 = suporte_de("L5", E, "fnmr@fmr=0.001")
    sup5 = sup_ag[("L5", alvos[0])]
    r3 = frase_r3(sup5["genuinos_denominador"], sup5["individuos_denominador"], niv["L5"][E]["value"]["eer"],
                  niv["L5"][E]["value"]["fnmr@fmr=0.001"], s5, niv["P2"][E]["a"]["eer"], niv["P2"][E]["a"]["fnmr@fmr=0.001"])
    L_ += ["### Pares que B não compara (R3)", "", r3, ""]
    # R4
    L_ += ["### Suporte (R4)", ""]
    for Ll in LINHAS:
        for f in alvos:
            L_.append("- " + frase_r4(f, Ll, sup_ag[(Ll, f)]))
    zeros = [z for z in res["zero"]]
    if zeros:
        L_ += ["", "Zero erro (definição 7):", ""]
        for z in zeros:
            L_.append(f"- {z['origem']}; {z['dataset']}, {z['linha']}, {z['politica']}, {z['fold_relatorio']}, "
                      f"{z['metrica']}: {z['texto']}.")
    L_ += [""]
    # R5
    L_ += ["### Limiar a priori (R5)", ""]
    for (sistema, Ll, chave), item in ap.items():
        L_.append("- " + frase_r5(sistema, Ll, chave, item["agregado"], item["folds_fmr"], item["menor_p_fa"]))
    L_ += [""]
    # R6
    L_ += ["### Razão de EER (R6)", "", frase_r6(razao[("P1", E)], razao[("P2", E)]), ""]
    # R7
    r_estrela, r_texto, piso, r_k = res["_r"]
    L_ += ["### Interpolação entre `reject` e `omit` (R7)", "", frase_r7(r_estrela, piso),
           "Por fold (só tabela): " + "; ".join(f"{comum.rotulo_fold(k)}: {v['texto']}" for k, v in r_k.items()) + ".", ""]
    # R8
    L_ += ["### Ablações e ResNet50 − A (R8)", ""]
    for var, leituras in res["_abl"].items():
        c, t = leituras["em_comum_omit"].diff["eer"], leituras["todos_reject"].diff["eer"]
        L_.append(f"- {var} − A: nos pares em comum, {fmt_pp(c.estimate)} {fmt_ic(c.ci_low, c.ci_high, fmt_pp)} p.p. "
                  f"({frase_sinal(c.ci_low, c.ci_high)}); em todos os pares (publicado), {fmt_pp(t.estimate)} "
                  f"{fmt_ic(t.ci_low, t.ci_high, fmt_pp)} p.p. ({frase_sinal(t.ci_low, t.ci_high)}); exploratório, um fold.")
    nra = res["_niv_ra"]
    c, t = nra["em_comum_omit"][E]["diff"]["eer"], nra["todos_reject"][E]["diff"]["eer"]
    L_.append(f"- ResNet50 − A: nos pares em comum, {fmt_pp(c.estimate)} {fmt_ic(c.ci_low, c.ci_high, fmt_pp)} p.p. "
              f"({frase_sinal(c.ci_low, c.ci_high)}); em todos os pares (publicado), {fmt_pp(t.estimate)} "
              f"{fmt_ic(t.ci_low, t.ci_high, fmt_pp)} p.p. ({frase_sinal(t.ci_low, t.ci_high)}); exploratório.")
    L_ += [""]
    # R9
    pub = res["_pub"]
    v_ind = (pub.nao_inferioridade.get(("aggregate", "independent")) or {}).get("verdict", "n/d")
    v_com = (pub.nao_inferioridade.get(("aggregate", "common")) or {}).get("verdict", "n/d")
    d1, d2 = niv["P1"][E]["diff"]["eer"], niv["P2"][E]["diff"]["eer"]

    def r1(pid, La, Lb, f):
        met = fnmr_at_fmr_name(f)
        return frase_r1(f, ROTULO_ESTIMANDA[params["pareamentos"][pid]["estimanda"]], niv[pid][E]["a"][met],
                        niv[pid][E]["b"][met], niv[pid][E]["diff"][met], suporte_de(La, E, met), suporte_de(Lb, E, met),
                        f in registrados, incluir_prefixo=False)

    r2_curto = r2.rstrip(".")
    r2_curto = r2_curto[0].lower() + r2_curto[1:]
    r3_curto = r3.rstrip(".")
    r3_curto = r3_curto[0].lower() + r3_curto[1:]
    paragrafo = (
        f"Com a política registrada para falha de extração (`reject`), que descreve um sistema de captura única, A − B "
        f"em EER foi de {fmt_pp(d1.estimate)} {fmt_ic(d1.ci_low, d1.ci_high, fmt_pp)} p.p. (análise registrada; rótulo "
        f"publicado: '{v_ind}', inalterado). Ao longo da curva, {r2_curto}; em FMR = 0,1% (desfecho registrado), "
        f"{r1('P1', 'L1', 'L2', 0.001)}; em 0,01% (post hoc), {r1('P1', 'L1', 'L2', 0.0001)}. Nos pares que os dois "
        f"sistemas comparam, que descrevem o comparador condicionado à extração de B, A − B em EER foi de "
        f"{fmt_pp(d2.estimate)} {fmt_ic(d2.ci_low, d2.ci_high, fmt_pp)} p.p. (sensibilidade registrada; rótulo publicado: "
        f"'{v_com}', inalterado); em FMR = 0,1%, {r1('P2', 'L4', 'L3', 0.001)}; em 0,01%, {r1('P2', 'L4', 'L3', 0.0001)}. "
        f"Onde B não gera template, {r3_curto}. São leituras complementares e post hoc; a política confirmatória (D1) e "
        "a entrada no texto (D3) são dos autores."
    )
    L_ += ["## Parágrafo-proposta (R9)", "", "> " + paragrafo, ""]
    # Tabelas
    L_ += ["## Tabelas", ""]
    L_ += [_tabela_estimandas(ex, res["estimandas"], params), ""]
    L_ += [_tabela_cruzamento(ex, res["cruzamento"]), ""]
    L_ += [_tabela_suporte(ex, res["suporte"]), ""]
    L_ += [_tabela_a_priori(ex, res["a_priori"], int(params["bootstrap"]["n_boot"])), ""]
    L_ += [_tabela_limiares_b(ex, res["limiares_b"]), ""]
    L_ += [_tabela_razao(ex, res["razao"]), ""]
    L_ += [_tabela_interp(ex, res["interpolacao"]), ""]
    L_ += [_tabela_ablacoes(ex, res["ablacoes"]), ""]
    L_ += ["## Figura", "", f"![DET]({params['saidas']['figura_det']})", "",
           ex.legenda("DET de L1 a L4: média dos folds (linha) e faixa de mínimo a máximo (sombra clara), na escala "
                      "linear e depois transformada; sombra cinza em FMR < f₃₀*; marcadores nos alvos de 1%, 0,1%, "
                      "0,01% e 0,001%; valores fora de [10⁻⁵; 0,5], inclusive FNMR = 0, cortados no limite."), ""]
    L_ += ["## Notas fixas", "",
           "- Todo IC é condicional aos cinco modelos treinados; os folds não são réplicas independentes (seções 3.5 e 9.3).",
           "- O bloco produz algumas centenas de IC, sem correção para comparações múltiplas; os IC são descritivos.",
           "- Células com p_FA < 30 em algum fold: o IC fica gravado nos CSV com `ic_interpretavel = false` e não é "
           "interpretado; o cruzamento (f×, f⁻) e r* não têm IC; as contagens são exatas.",
           "- A menor margem com que a não inferioridade valeria não é calculada aqui (bloco M08, `decisao_robustez`).",
           "- Desvios declarados: " + " ".join(DESVIOS_DECLARADOS), ""]
    L_ += ["## O que já foi visto antes deste cálculo", "", TEXTO_JA_VISTO, ""]
    n_ok = sum(1 for c in ex.controles if c["ok"])
    L_ += ["## Controles de regressão", "", f"{n_ok} de {len(ex.controles)} controles passaram (lista completa em "
           "`PROCEDENCIA.json`)." + (f" Não conferidos neste rascunho: {len(res['resumo']['controles_nao_conferidos'])} "
                                     "(escopo agregado ou ablações)." if res["resumo"].get("controles_nao_conferidos") else ""), ""]
    return "\n".join(L_)


TEXTO_JA_VISTO = (
    "Conforme a seção \"O que já foi visto\" da especificação: FNMR em FMR baixa nas médias dos folds (A, B com "
    "`reject`, B com `omit` e A nos pares em comum, de 1% a 0,001%), as diferenças A − B com `reject` por fold em "
    "0,05%, 0,02% e 0,01% (logo, a localização do cruzamento na grade de seis pontos), o cruzamento aproximado de "
    "0,03% a 0,08% lido nos CSV de DET subamostrados, a FNMR da ResNet50 em 0,01%, o suporte de A e de B com `omit` "
    "(falsos aceites e pares de indivíduos), o zero erro no Interval (0 em 8.789 genuínos válidos de 245 indivíduos), "
    "as taxas de teste de A nos limiares da validação, o EER aproximado de A nos pares que B não compara, as AUC "
    "publicadas e as dos pares em comum, a variação de EER das ablações e de ResNet50 − A nos pares em comum, as "
    "estimativas pontuais da razão de EER e só a ordem de grandeza da interpolação (r ≈ 0,9) e o extremo r = 1. Não "
    "tinham sido vistos: os IC em 0,01% e 0,001%, L5 com o próprio limiar, f×, f⁻, j× e as trocas exatas, os pares de "
    "indivíduos entre os falsos aceites de B com `reject`, de A nos pares em comum, de L5 e da ResNet50, as contagens "
    "do lado das FNM e f₃₀, os escores e limiares de validação de B e as taxas de teste neles, o limiar a priori da "
    "ResNet50 e os IC das taxas a priori, os IC da razão, D(r) com IC e r*, os IC das ablações e de ResNet50 − A nos "
    "pares em comum, os IC da AUC nos pares em comum e a DET com quatro curvas desde 10⁻⁵."
)


def _tabela_estimandas(ex, linhas, params) -> str:
    metricas = metricas_do_bloco(params)
    cab = ["Estimanda", "Métrica", "A [IC]", "B [IC]", "A − B [IC]", "Origem"]
    corpo = []
    for r in linhas:
        nome = r["estimanda"] + (" (exploratória, " + r["pareamento"] + ")" if r["exploratoria"] else f" ({r['pareamento']})")
        for met in metricas:
            p = _prefixo_metrica(met)
            fmt = (lambda v: fmt_num(v, 4)) if met == "auc" else fmt_pct
            fmtd = (lambda v: fmt_num(v, 4)) if met == "auc" else fmt_pp

            def cel(parte, f):
                v = r.get(f"{p}_{parte}")
                if v is None:
                    return "—"
                lo, hi = r.get(f"{p}_{parte}_ic_inferior"), r.get(f"{p}_{parte}_ic_superior")
                if lo is None:
                    sp = r.get(f"{p}_{parte}_suporte_pares")
                    return f"{f(v)} (suporte: {fmt_int(sp)} pares)" if sp is not None else f(v)
                return f"{f(v)} {fmt_ic(lo, hi, f)}"
            corpo.append([nome, met, cel("a", fmt), cel("b", fmt), cel("diferenca", fmtd), r[f"{p}_origem"]])
        rot = r.get("rotulo_registrado_eer")
        if rot:
            corpo.append([nome, "rótulo publicado (EER)", "", "", f"'{rot}'", "nao_inferioridade.csv"])
        corpo.append([nome, "genuínos / impostores / indivíduos usados", fmt_int(r["genuinos_usados"]),
                      fmt_int(r["impostores_usados"]), fmt_int(r["individuos_usados"]),
                      f"fração de genuínos excluída: {fmt_pct(r['fracao_genuinos_excluida'])}%"])
    return ex.tabela_md(cab, corpo, "Tabela estimanda × desfecho (agregados; taxas em %, diferenças em p.p., AUC com 4 casas)",
                        alinhamento=["l", "l", "r", "r", "r", "l"])


def _tabela_cruzamento(ex, linhas) -> str:
    cab = ["Comparação", "Escopo", "Situação", "f× (j×)", "f⁻", "Trocas", "D em 1% / 0,1% / 0,05% / 0,02% / 0,01% / 0,001% (p.p.)",
           "Faixa (6 pontos)"]
    corpo = []
    for r in linhas:
        ds = " / ".join(fmt_pp(r[c]) for c in ("d_1", "d_0_1", "d_0_05", "d_0_02", "d_0_01", "d_0_001"))
        fx = f"{fmt_sig3_pct(r['fmr_cruzamento'])}% ({r['fa_tolerados_cruzamento'] if r['fa_tolerados_cruzamento'] is not None else 'n/d'})"
        corpo.append([r["comparacao"] + (" (exploratória)" if r["exploratoria"] else ""), r["fold_relatorio"],
                      r["situacao"], fx, f"{fmt_sig3_pct(r['fmr_primeira_a_menor'])}%", r["trocas_de_sinal"], ds,
                      f"{_texto_ponto(r['faixa_inf'])} a {_texto_ponto(r['faixa_sup'])}"])
    return ex.tabela_md(cab, corpo, "Cruzamento das curvas com reject (definição 5); sem IC (funcionais descontínuos)")


def _tabela_suporte(ex, linhas) -> str:
    cab = ["Linha", "Alvo", "FA", "p_FA", "10 maiores", "FMR realizada", "G_den / indivíduos", "FNM / ind. com FNM",
           "Suporte"]
    corpo = []
    for r in linhas:
        if r["escopo"] != ESCOPO_AGREGADO:
            continue
        corpo.append([r["linha"], fmt_alvo(r["alvo"]), fmt_int(r["falsos_aceites"]), fmt_int(r["pares_individuos_fa"]),
                      (fmt_pct(r["fracao_10_maiores"]) + "%") if _finito(r["fracao_10_maiores"]) else "—",
                      fmt_pct(r["fmr_realizada"], 3) + "%",
                      f"{fmt_int(r['genuinos_denominador'])} / {fmt_int(r['individuos_denominador'])}",
                      f"{fmt_int(r['fnm'])} / {fmt_int(r['individuos_com_fnm'])}",
                      "suficiente" if r["suporte_suficiente"] else "insuficiente (p_FA < 30 em algum fold)"])
    return ex.tabela_md(cab, corpo, "Suporte das taxas em FMR alvo (definição 6; agregado = soma dos folds)")


def _tabela_a_priori(ex, linhas, n_boot: int) -> str:
    cab =["Sistema", "Linha", "Chave", "Escopo", "FMR val.", "FNMR val.", "FMR teste [IC]", "FNMR teste [IC]", "FA / p_FA"]
    corpo = []
    for r in linhas:
        ok = r["ic_interpretavel"]
        f3 = lambda v: fmt_pct(v, 3)  # noqa: E731
        marca = " ‡" if (r["sistema"] == "openiris" and r["politica"] == "reject" and r["chave"] == "eer") else ""
        corpo.append([r["sistema"] + (" (exploratória)" if r["exploratoria"] else ""), r["linha"], r["chave"] + marca,
                      r["fold_relatorio"], f3(r["fmr_validacao"]), fmt_pct(r["fnmr_validacao"]),
                      f3(r["fmr_teste"]) + (" " + fmt_ic(r["fmr_ic_inferior"], r["fmr_ic_superior"], f3) if ok else ""),
                      fmt_pct(r["fnmr_teste"]) + (" " + fmt_ic(r["fnmr_ic_inferior"], r["fnmr_ic_superior"]) if ok else ""),
                      f"{fmt_int(r['falsos_aceites'])} / {fmt_int(r['pares_individuos_fa'])}"
                      + ("" if ok else " (suporte baixo; IC não interpretado)")
                      + ("" if r["n_replicas_validas"] >= n_boot else f" (réplicas válidas: {r['n_replicas_validas']})")])
    return ex.tabela_md(cab, corpo, "Limiares a priori aplicados ao teste (definições 8 e 9; taxas em %); ‡ ponto de EER de "
                        "B com reject, dominado pela falha de extração (FMR de validação em torno de 13%)")


def _tabela_limiares_b(ex, linhas) -> str:
    cab = ["Fold", "Política", "Chave", "Limiar", "FMR val.", "FNMR val.", "FA val.", "Genuínos com/sem escore",
           "Impostores com/sem escore"]
    corpo = [[comum.rotulo_fold(int(r["fold"])), r["politica"], r["chave"], fmt_num(r["limiar"], 6),
              fmt_pct(r["fmr_validacao"], 3), fmt_pct(r["fnmr_validacao"]), fmt_int(r["falsos_aceites_validacao"]),
              f"{fmt_int(r['genuinos_com_escore'])} / {fmt_int(r['genuinos_sem_escore'])}",
              f"{fmt_int(r['impostores_com_escore'])} / {fmt_int(r['impostores_sem_escore'])}"] for r in linhas]
    return ex.tabela_md(cab, corpo, "Limiares de validação de B (definição 9; taxas em %)")


def _tabela_razao(ex, linhas) -> str:
    cab = ["Pareamento", "Escopo", "EER A", "EER B", "Razão [IC]", "Réplicas com denominador 0"]
    corpo = [[r["pareamento"], r["fold_relatorio"], fmt_pct(r["eer_a"]), fmt_pct(r["eer_b"]),
              f"{fmt_num(r['razao'], 2)} " + (fmt_ic(r["ic_inferior"], r["ic_superior"], lambda v: fmt_num(v, 2))
                                               if not r["replicas_com_denominador_zero"] else "(sem IC)"),
              r["replicas_com_denominador_zero"]] for r in linhas]
    return ex.tabela_md(cab, corpo, "Razão de EER, EER(A)/EER(B) (definição 10)")


def _tabela_interp(ex, linhas) -> str:
    cab = ["r", "EER A", "EER B(r)", "D(r) [IC] (p.p.)", "Piso de FNMR de B", "Limite superior ≥ δ"]
    corpo = [[fmt_num(r["r"], 2), fmt_pct(r["eer_a"]), fmt_pct(r["eer_b_r"]),
              f"{fmt_pp(r['d'])} {fmt_ic(r['ic_inferior'], r['ic_superior'], fmt_pp)}", fmt_pct(r["piso_fnmr_b"]) + "%",
              "sim" if r["limite_superior_atinge_delta"] else "não"] for r in linhas if r["escopo"] == ESCOPO_AGREGADO]
    return ex.tabela_md(cab, corpo, "Interpolação entre reject e omit só para B (definição 11; agregado); interpolação entre "
                        "políticas, não modelo de nova captura; r = 1 não é a leitura dos pares em comum")


def _tabela_ablacoes(ex, linhas) -> str:
    cab = ["Variante", "Escopo", "Leitura", "EER variante", "EER A", "Diferença [IC] (p.p.)"]
    corpo = [[r["variante"], r["fold_relatorio"], r["leitura"], fmt_pct(r["eer_variante"]), fmt_pct(r["eer_a"]),
              f"{fmt_pp(r['diferenca'])} {fmt_ic(r['ic_inferior'], r['ic_superior'], fmt_pp)}"] for r in linhas]
    return ex.tabela_md(cab, corpo, "Ablações (exploratório, um fold) e ResNet50 − A (exploratório), definição 12")


# ============================================================================
# Linha de comando
# ============================================================================

def criar_parser():
    return comum.criar_parser(MODULO, DESCRICAO)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada: ``--config``, ``--rascunho`` e ``--folds`` (este só com ``--rascunho``)."""
    args = criar_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    params = comum.carregar_parametros(cfg, MODULO)
    folds = _resolver_folds(params, cfg, args.folds, rascunho=args.rascunho is not None)
    ex = comum.Execucao(cfg, MODULO, parametros=params, rascunho=args.rascunho)
    resumo = executar(ex, folds)
    print(f"[{ex.rotulo}] saídas em {ex.dir_saida}")
    cz = resumo["cruzamento"]["L1 − L2"][ESCOPO_AGREGADO]
    print(f"Cruzamento com reject (agregado): {cz['situacao']}; f× = {fmt_sig3_pct(cz['fmr_cruzamento'])}%")
    print(f"r* = {resumo['interpolacao']['texto']}; f30* = {fmt_sig3_pct(resumo['f30_estrela'])}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
