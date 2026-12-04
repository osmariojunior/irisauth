"""Bootstrap por indivíduos para métricas de verificação e teste de não inferioridade.

Análise prevista no roteiro (seção 4.3): intervalo de confiança de 95% da
diferença de EER entre os sistemas A e B por bootstrap PAREADO sobre
INDIVÍDUOS (1.000 reamostragens); rejeita-se H0 (``EER_A - EER_B >= delta``)
se o limite superior do intervalo ficar abaixo de ``delta``.

Esquema de reamostragem ("subsets bootstrap", Bolle et al., 2004)
-----------------------------------------------------------------
Os escores de comparação não são independentes: todos os pares que envolvem o
mesmo indivíduo são correlacionados. Por isso a unidade reamostrada é o
INDIVÍDUO, não o par. Em cada réplica sorteiam-se ``S`` indivíduos com
reposição entre os ``S`` do conjunto; seja ``m[s]`` o número de vezes que o
indivíduo ``s`` foi sorteado (multiplicidade). Então:

* um par genuíno do indivíduo ``s`` recebe peso ``m[s]``;
* um par impostor entre os indivíduos ``s`` e ``t`` recebe peso ``m[s] * m[t]``;
* as MESMAS multiplicidades são aplicadas aos dois sistemas (desenho pareado),
  de modo que a diferença ``A - B`` de cada réplica é calculada sobre o mesmo
  conjunto reamostrado de indivíduos.

Pares entre duas cópias do mesmo indivíduo não são criados (não existem nos
dados originais: genuínos entre cópias seriam comparações de uma imagem com
ela mesma e impostores do mesmo indivíduo são excluídos pelo protocolo).

Implementação exata e rápida
----------------------------
Cada réplica equivale a recalcular a métrica com pesos por escore, exatamente
como em :mod:`irisauth.metrics.biometric` (mesmas fórmulas, mesma convenção de
EER, mesmo limiar conservador em FNMR@FMR). Para não somar ~8 milhões de pesos
por réplica, os impostores ordenados são divididos uma única vez em blocos
(nunca cortando um grupo de escores empatados) e, para cada bloco, conta-se
quantos pares há de cada par de indivíduos. A massa de cada bloco em todas as
réplicas sai de um produto de matrizes; isso localiza o bloco em que está o
cruzamento (ou o limiar da FMR alvo) e só dentro dele as somas acumuladas são
feitas escore a escore. O resultado é idêntico ao do cálculo ponderado direto
(testado contra :func:`irisauth.metrics.biometric.eer` com pesos explícitos e
contra uma implementação ingênua que replica os escores).

AUC no bootstrap
----------------
A métrica ``"auc"`` (:func:`irisauth.metrics.biometric.auc`) também é exata em
cada réplica. Com pesos ``m[s]`` nos genuínos e ``m[s] * m[t]`` nos impostores,
o numerador de Mann-Whitney é um polinômio cúbico nas multiplicidades:
``sum_{s, (t,u)} m[s] m[t] m[u] H[s, (t,u)]``, em que ``H[s, (t,u)]`` soma, sobre
os genuínos do indivíduo ``s`` e os impostores do par ``(t, u)``, 1 quando o
genuíno é maior e 1/2 no empate. ``H`` (indivíduos x pares de indivíduos) é
calculada UMA vez por ordenação (genuínos e impostores já ordenados, blocos
de genuínos e um produto esparso; nenhuma matriz genuínos x impostores), e a
AUC de todas as réplicas sai de um produto de matrizes. Os ``NaN`` seguem a
política (``-inf`` com empate entre ``NaN`` em ``"reject"``; descartados em
``"omit"``). A AUC é "maior = melhor": a diferença ``A - B`` positiva favorece A.

Intervalos: percentis das réplicas (método percentil). O bootstrap é
reprodutível: as multiplicidades dependem apenas de ``seed``, ``n_boot`` e do
número de indivíduos.

Agregação entre folds (validação cruzada 5-fold por indivíduo)
--------------------------------------------------------------
A repetição do experimento é o FOLD: cada indivíduo do Thousand é de teste em
exatamente um fold, de modo que os blocos de teste são DISJUNTOS e a sua
união é o conjunto completo de indivíduos. O agregado é a MÉDIA, entre os
folds, da grandeza de cada fold (no E1, a diferença de EER A - B), e a réplica
``b`` do agregado é a média das réplicas ``b`` dos folds.

* ``mode="independent"`` (principal): bootstrap ESTRATIFICADO POR FOLD. Os
  indivíduos de teste são reamostrados dentro de cada fold (o fold é o
  estrato; cada fold mantém o seu número de indivíduos), com uma semente de
  bootstrap por fold e as mesmas multiplicidades para A e B dentro do fold. A
  semente do fold ``k`` é ``fold_bootstrap_seeds(seed, n_folds)[k]``: depende
  do ÍNDICE do fold, não de quais folds já terminaram.
* ``mode="joint"`` (sensibilidade): os indivíduos são reamostrados uma única
  vez na UNIÃO dos blocos de teste, e cada indivíduo sorteado é avaliado pelo
  modelo do fold em que é teste. O número de indivíduos de cada fold passa a
  variar de réplica para réplica.

O que o intervalo mede: a incerteza da AMOSTRA DE INDIVÍDUOS DE TESTE,
condicional aos modelos treinados. Os folds não são réplicas independentes
(dois folds compartilham 75% dos indivíduos de desenvolvimento e cerca de dois
terços dos de treino), e nenhum dos dois modos representa a variação do
treino; a média e o desvio padrão entre folds (``across``) são descritivos.
Ver :func:`paired_bootstrap_folds` e :func:`aggregate_folds`.

Os nomes ``aggregate_repetitions``, ``paired_bootstrap_repetitions``,
``repetition_seeds`` e ``RepetitionsResult`` continuam válidos: são o mecanismo
genérico (uma "repetição" é um fold); as funções ``*_folds`` acrescentam a
identificação dos folds e as conferências próprias da validação cruzada.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.metrics import biometric as _bio

__all__ = [
    "AUC_NAME",
    "Estimate",
    "BootstrapResult",
    "PairedBootstrapResult",
    "RepetitionsResult",
    "PairScoreSet",
    "fnmr_at_fmr_name",
    "draw_multiplicities",
    "percentile_ci",
    "bootstrap_metrics",
    "paired_bootstrap",
    "repetition_seeds",
    "aggregate_repetitions",
    "paired_bootstrap_repetitions",
    "fold_bootstrap_seeds",
    "aggregate_folds",
    "paired_bootstrap_folds",
    "noninferiority_decision",
    "noninferiority_from_estimate",
]


# --------------------------------------------------------------------------- #
# Especificação das métricas
# --------------------------------------------------------------------------- #
def fnmr_at_fmr_name(fmr_target: float) -> str:
    """Nome canônico da métrica FNMR em FMR fixa, ex.: ``"fnmr@fmr=0.001"``."""
    return f"fnmr@fmr={float(fmr_target):g}"


AUC_NAME = "auc"


def _parse_metrics(metrics: Any) -> list[tuple[str, str, float | None]]:
    if isinstance(metrics, str):
        metrics = [metrics]
    specs: list[tuple[str, str, float | None]] = []
    for item in metrics:
        if not isinstance(item, str):
            raise ValueError(f"métrica inválida: {item!r} (use 'eer', 'auc' ou 'fnmr@fmr=<alvo>')")
        key = item.strip().lower()
        if key == "eer":
            specs.append(("eer", "eer", None))
        elif key == AUC_NAME:
            specs.append((AUC_NAME, "auc", None))
        elif key.startswith("fnmr@fmr="):
            try:
                target = float(key.split("=", 1)[1])
            except ValueError as exc:
                raise ValueError(f"métrica inválida: {item!r}") from exc
            target = _bio._check_target(target)
            specs.append((fnmr_at_fmr_name(target), "fnmr_at_fmr", target))
        else:
            raise ValueError(f"métrica desconhecida: {item!r} (use 'eer', 'auc' ou 'fnmr@fmr=<alvo>')")
    names = [s[0] for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"métricas repetidas: {names}")
    if not specs:
        raise ValueError("nenhuma métrica informada")
    return specs


# --------------------------------------------------------------------------- #
# Resultados
# --------------------------------------------------------------------------- #
def percentile_ci(samples: Any, ci_level: float = 0.95) -> tuple[float, float]:
    """Intervalo percentil das réplicas (ignora réplicas ``NaN``)."""
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level deve estar em (0, 1) (recebido {ci_level})")
    x = np.asarray(samples, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    alpha = 1.0 - ci_level
    low, high = np.quantile(x, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


@dataclass
class Estimate:
    """Estimativa pontual + intervalo de confiança bootstrap de uma grandeza."""

    name: str
    estimate: float  # valor nos dados originais (não é a média das réplicas)
    ci_low: float
    ci_high: float
    ci_level: float
    std_error: float  # desvio padrão das réplicas
    boot_mean: float  # média das réplicas (estimativa - boot_mean indica viés)
    n_boot: int
    n_valid: int  # réplicas com valor finito
    samples: np.ndarray = field(repr=False)

    @classmethod
    def from_samples(cls, name: str, estimate: float, samples: Any, ci_level: float) -> "Estimate":
        samples = np.asarray(samples, dtype=np.float64)
        finite = samples[np.isfinite(samples)]
        low, high = percentile_ci(samples, ci_level)
        return cls(
            name=name,
            estimate=float(estimate),
            ci_low=low,
            ci_high=high,
            ci_level=float(ci_level),
            std_error=float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
            boot_mean=float(finite.mean()) if finite.size else float("nan"),
            n_boot=int(samples.size),
            n_valid=int(finite.size),
            samples=samples,
        )

    def to_dict(self, include_samples: bool = False) -> dict[str, Any]:
        out = {
            "name": self.name,
            "estimate": self.estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "std_error": self.std_error,
            "boot_mean": self.boot_mean,
            "n_boot": self.n_boot,
            "n_valid": self.n_valid,
        }
        if include_samples:
            out["samples"] = self.samples.tolist()
        return out


def _estimates_to_dict(estimates: Mapping[str, Estimate], include_samples: bool) -> dict[str, Any]:
    return {name: est.to_dict(include_samples) for name, est in estimates.items()}


@dataclass
class BootstrapResult:
    """Bootstrap de um único sistema: ``estimates[nome_da_métrica]``."""

    estimates: dict[str, Estimate]
    meta: dict[str, Any]

    def __getitem__(self, name: str) -> Estimate:
        return self.estimates[name]

    def to_dict(self, include_samples: bool = False) -> dict[str, Any]:
        return {"estimates": _estimates_to_dict(self.estimates, include_samples), "meta": dict(self.meta)}


@dataclass
class PairedBootstrapResult:
    """Bootstrap pareado: ``a`` e ``b`` por sistema e ``diff`` = A - B."""

    a: dict[str, Estimate]
    b: dict[str, Estimate]
    diff: dict[str, Estimate]
    meta: dict[str, Any]

    def to_dict(self, include_samples: bool = False) -> dict[str, Any]:
        return {
            "a": _estimates_to_dict(self.a, include_samples),
            "b": _estimates_to_dict(self.b, include_samples),
            "diff": _estimates_to_dict(self.diff, include_samples),
            "meta": dict(self.meta),
        }


@dataclass
class RepetitionsResult:
    """Agregado de várias repetições (média entre repetições).

    ``groups[grupo][métrica]`` é um :class:`Estimate` da MÉDIA entre
    repetições; ``grupo`` é ``"a"``, ``"b"`` e ``"diff"`` (bootstrap pareado)
    ou ``"value"`` (sistema único). ``per_repetition[grupo][métrica]`` lista as
    estimativas pontuais de cada repetição e ``across[grupo][métrica]`` traz
    ``mean``, ``std`` (ddof=1), ``min`` e ``max`` dessas estimativas.

    Na validação cruzada cada repetição é um fold: :func:`aggregate_folds`
    grava a lista dos folds em ``meta["folds"]`` (mesma ordem de
    ``per_repetition``) e :attr:`per_fold` dá as estimativas por fold.
    """

    groups: dict[str, dict[str, Estimate]]
    per_repetition: dict[str, dict[str, list[float]]]
    across: dict[str, dict[str, dict[str, float]]]
    meta: dict[str, Any]

    @property
    def folds(self) -> list[int] | None:
        """Índices dos folds agregados (``None`` se o agregado não identificou os folds)."""
        folds = self.meta.get("folds")
        return None if folds is None else [int(k) for k in folds]

    @property
    def per_fold(self) -> dict[str, dict[str, dict[int, float]]]:
        """``per_fold[grupo][métrica][fold]``: estimativa pontual de cada fold.

        Exige ``meta["folds"]`` (gravado por :func:`aggregate_folds`).
        """
        folds = self.folds
        if folds is None:
            raise ValueError("o agregado não identifica os folds (use aggregate_folds)")
        return {
            group: {metric: dict(zip(folds, values)) for metric, values in metrics.items()}
            for group, metrics in self.per_repetition.items()
        }

    @property
    def diff(self) -> dict[str, Estimate]:
        return self.groups["diff"]

    @property
    def a(self) -> dict[str, Estimate]:
        return self.groups["a"]

    @property
    def b(self) -> dict[str, Estimate]:
        return self.groups["b"]

    def to_dict(self, include_samples: bool = False) -> dict[str, Any]:
        return {
            "groups": {g: _estimates_to_dict(e, include_samples) for g, e in self.groups.items()},
            "per_repetition": self.per_repetition,
            "across": self.across,
            "meta": dict(self.meta),
        }


# --------------------------------------------------------------------------- #
# Multiplicidades
# --------------------------------------------------------------------------- #
def draw_multiplicities(n_subjects: int, n_boot: int, seed: Any) -> np.ndarray:
    """Sorteia as multiplicidades dos indivíduos de todas as réplicas.

    Devolve inteiros ``(n_boot, n_subjects)``; cada linha soma ``n_subjects``
    (sorteio de ``n_subjects`` indivíduos com reposição). ``seed`` pode ser um
    inteiro, uma ``numpy.random.SeedSequence`` ou um ``Generator``.
    """
    if n_subjects < 1 or n_boot < 1:
        raise ValueError("n_subjects e n_boot devem ser >= 1")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    pvals = np.full(n_subjects, 1.0 / n_subjects)
    return rng.multinomial(n_subjects, pvals, size=n_boot).astype(np.int32)


# --------------------------------------------------------------------------- #
# Estrutura pré-processada de um sistema
# --------------------------------------------------------------------------- #
def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produto de matrizes sem os avisos espúrios de ponto flutuante do BLAS.

    No macOS arm64 (Accelerate) o ``matmul`` do numpy pode sinalizar
    "divide by zero/overflow/invalid" mesmo com operandos e resultado finitos.
    Os avisos são silenciados e a finitude do resultado é verificada.
    """
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("produto de matrizes com resultado não finito")
    return out


def _tri_index(lo: np.ndarray, hi: np.ndarray, n: int) -> np.ndarray:
    """Índice do par não ordenado (lo < hi) na ordem de ``numpy.triu_indices(n, 1)``."""
    lo = lo.astype(np.int64)
    hi = hi.astype(np.int64)
    return lo * n - (lo * (lo + 1)) // 2 + (hi - lo - 1)


class PairScoreSet:
    """Escores de UM sistema em UM conjunto de pares, prontos para o bootstrap.

    Parâmetros
    ----------
    score : escores alinhados ao conjunto de pares (``NaN`` = comparação impossível).
    label : 1 genuíno, 0 impostor.
    subj_a, subj_b : índices (0..S-1) dos indivíduos das duas imagens de cada par,
        como no NPZ do conjunto de pares.
    n_subjects : ``S``; se omitido, ``max(índice) + 1``. Informe sempre que
        possível (``len(pairset.subjects)``).
    nan_policy : ``"reject"`` ou ``"omit"`` (ver :mod:`irisauth.metrics.biometric`).
    max_cells : limite de células da matriz bloco x par de indivíduos (memória
        = 8 bytes por célula). Não altera o resultado, só o custo.
    """

    def __init__(
        self,
        score: Any,
        label: Any,
        subj_a: Any,
        subj_b: Any,
        n_subjects: int | None = None,
        nan_policy: str = "reject",
        *,
        max_cells: int = 8_000_000,
        min_block: int = 1024,
    ) -> None:
        _bio._check_policy(nan_policy)
        score = np.asarray(score)
        label = np.asarray(label)
        subj_a = np.asarray(subj_a)
        subj_b = np.asarray(subj_b)
        if score.ndim != 1:
            raise ValueError("score deve ser um vetor 1-D")
        n = score.size
        for name, arr in (("label", label), ("subj_a", subj_a), ("subj_b", subj_b)):
            if arr.shape != (n,):
                raise ValueError(f"{name} com formato {arr.shape}; esperado ({n},)")
        if n == 0:
            raise ValueError("conjunto de pares vazio")
        if np.any(np.isinf(score)):
            raise ValueError("escores contêm infinito")
        is_gen = label == 1
        is_imp = label == 0
        if not np.all(is_gen | is_imp):
            raise ValueError("label deve conter apenas 1 (genuíno) e 0 (impostor)")
        if subj_a.min() < 0 or subj_b.min() < 0:
            raise ValueError("índices de indivíduo negativos")
        top = int(max(subj_a.max(), subj_b.max()))
        if n_subjects is None:
            n_subjects = top + 1
        elif top >= n_subjects:
            raise ValueError(f"índice de indivíduo {top} >= n_subjects={n_subjects}")
        if np.any(subj_a[is_gen] != subj_b[is_gen]):
            raise ValueError("há pares genuínos entre indivíduos diferentes")
        if np.any(subj_a[is_imp] == subj_b[is_imp]):
            raise ValueError(
                "há pares impostores do mesmo indivíduo; o protocolo os exclui "
                "(impostor_rule = exclude_same_subject)"
            )

        S = int(n_subjects)
        self.n_subjects = S
        self.nan_policy = nan_policy
        self.n_genuine = int(is_gen.sum())
        self.n_impostor = int(is_imp.sum())
        self._score = score
        self._label = label

        # ---------------- genuínos ----------------
        g_score = score[is_gen].astype(np.float64)
        g_subj = subj_a[is_gen].astype(np.intp)
        g_nan = np.isnan(g_score)
        self.n_nan_genuine = int(g_nan.sum())
        nan_count = np.bincount(g_subj[g_nan], minlength=S).astype(np.float64)
        fin_count = np.bincount(g_subj[~g_nan], minlength=S).astype(np.float64)
        if nan_policy == "omit":
            nan_count[:] = 0.0
        self._g_nan_count = nan_count
        self._g_fin_count = fin_count
        self._g_total_count = fin_count + nan_count
        g_score = g_score[~g_nan]
        g_subj = g_subj[~g_nan]
        order = np.argsort(g_score, kind="stable")
        self._g_scores = g_score[order]
        self._g_subj = g_subj[order]

        # ---------------- impostores ----------------
        self._tri_a, self._tri_b = np.triu_indices(S, k=1)
        P = self._tri_a.size
        i_score = score[is_imp].astype(np.float64)
        sa = subj_a[is_imp]
        sb = subj_b[is_imp]
        sub_dtype = np.int16 if S <= np.iinfo(np.int16).max else np.int32
        i_lo = np.minimum(sa, sb).astype(sub_dtype)
        i_hi = np.maximum(sa, sb).astype(sub_dtype)
        del sa, sb
        i_nan = np.isnan(i_score)
        self.n_nan_impostor = int(i_nan.sum())
        if self.n_nan_impostor:
            keep = ~i_nan
            if nan_policy == "reject":
                nan_pairs = np.bincount(
                    _tri_index(i_lo[i_nan], i_hi[i_nan], S), minlength=P
                ).astype(np.float64)
            else:
                nan_pairs = np.zeros(P)
            i_score, i_lo, i_hi = i_score[keep], i_lo[keep], i_hi[keep]
        else:
            nan_pairs = np.zeros(P)
        order = np.argsort(i_score, kind="stable")
        i_score = i_score[order]
        i_lo = i_lo[order]
        i_hi = i_hi[order]
        del order
        self._i_scores = i_score
        self._i_lo = i_lo
        self._i_hi = i_hi
        n_i = i_score.size

        # Blocos alinhados aos grupos de empate.
        k_max = max(1, int(max_cells) // max(P, 1))
        block = max(int(min_block), -(-n_i // k_max)) if n_i else 1
        bounds = [0]
        if n_i:
            is_start = np.empty(n_i, dtype=bool)
            is_start[0] = True
            np.not_equal(i_score[1:], i_score[:-1], out=is_start[1:])
            starts = np.flatnonzero(is_start)
            wanted = np.arange(block, n_i, block)
            idx = np.searchsorted(starts, wanted, side="left")
            idx = idx[idx < starts.size]
            bounds.extend(np.unique(starts[idx]).tolist())
            del is_start, starts
        if bounds[-1] != n_i or len(bounds) == 1:
            bounds.append(n_i)
        self._bpos = np.asarray(bounds, dtype=np.int64)
        K = self._bpos.size - 1
        self.n_blocks = K

        counts = np.zeros((K, P), dtype=np.float64)
        for k in range(K):
            lo, hi = self._bpos[k], self._bpos[k + 1]
            if hi > lo:
                counts[k] = np.bincount(_tri_index(i_lo[lo:hi], i_hi[lo:hi], S), minlength=P)
        self._counts_t = np.ascontiguousarray(counts.T)  # (P, K)
        self._pair_total = counts.sum(axis=0) + nan_pairs  # denominador da FMR
        self._pair_nan = nan_pairs  # impostores NaN por par de indivíduos (zero em "omit")
        del counts

        # Posição dos limiares de fronteira entre os genuínos ordenados.
        gpos = np.zeros(K + 1, dtype=np.int64)
        if K > 1:
            taus = i_score[self._bpos[1:K]]
            gpos[1:K] = np.searchsorted(self._g_scores, taus, side="left")
        gpos[K] = self._g_scores.size
        self._gpos = gpos
        self._windows: dict[int, tuple[np.ndarray, ...]] = {}
        self._auc_max_cells = int(max_cells)

    # ------------------------------------------------------------------ #
    def point(self, metrics: Any = ("eer",)) -> dict[str, float]:
        """Estimativas pontuais nos dados originais (caminho de referência)."""
        specs = _parse_metrics(metrics)
        genuine, impostor = _bio.split_scores(self._score, self._label)
        curve = _bio._build_curve(genuine, impostor, self.nan_policy)
        out: dict[str, float] = {}
        for name, kind, target in specs:
            if not curve.valid:
                out[name] = float("nan")
            elif kind == "auc":
                out[name] = _bio._auc_from_sides(curve.gen, curve.imp)
            elif kind == "eer":
                out[name] = _bio._eer_from_points(curve.fmr, curve.fnmr)[0]
            else:
                out[name] = _bio._point_at_fmr(curve, target)["fnmr"]
        return out

    # ------------------------------------------------------------------ #
    def _auc_matrix(self) -> np.ndarray:
        """``H`` (S x P): soma de [genuíno > impostor] + [empate] / 2 por indivíduo e par de indivíduos.

        ``H[s, p] = sum_{i no par p} (C[l_lo(i), s] + C[l_hi(i), s]) / 2``, em que ``C[l, s]`` é o número de
        genuínos finitos do indivíduo ``s`` com posição ``>= l`` na ordem crescente e ``l_lo``/``l_hi`` são as
        posições de inserção do impostor entre os genuínos (à esquerda/à direita dos empates). As linhas de ``C``
        são geradas por blocos de posições (nunca a matriz inteira) e cada bloco entra por um produto esparso
        (pares x posições) @ (posições x indivíduos), também em fatias de pares. Memória: a própria ``H``
        (8 bytes x S x P) mais temporários limitados por ``max_cells``. Não fica guardada: é recalculada a cada
        :meth:`evaluate` que pede a AUC.
        """
        from scipy import sparse

        S = self.n_subjects
        P = self._tri_a.size
        n_g = self._g_scores.size
        n_i = self._i_scores.size
        H = np.zeros((S, P), dtype=np.float64)
        if not (n_g and n_i and P):
            return H
        cells = max(int(self._auc_max_cells), S)
        pair = _tri_index(self._i_lo, self._i_hi, S).astype(np.int32)
        l_lo = np.searchsorted(self._g_scores, self._i_scores, side="left").astype(np.int32)
        l_hi = np.searchsorted(self._g_scores, self._i_scores, side="right").astype(np.int32)
        g_subj = self._g_subj
        rows_per_block = int(np.clip(cells // S, 256, n_g + 1))
        pairs_per_slice = int(np.clip(cells // S, 1, P))
        chunk = max(cells // 4, 1024)  # impostores por produto esparso
        suffix = np.zeros(S, dtype=np.float64)  # C[stop] do bloco corrente (blocos do fim para o início)
        for start in reversed(range(0, n_g + 1, rows_per_block)):
            stop = min(start + rows_per_block, n_g + 1)  # posições start..stop-1; C[n_g] = 0
            block = np.zeros((stop - start, S), dtype=np.float64)
            top = min(stop, n_g)
            if top > start:
                block[np.arange(top - start), g_subj[start:top]] = 1.0
            block = np.cumsum(block[::-1], axis=0)[::-1] + suffix
            suffix = block[0].copy()
            for pos in (l_lo, l_hi):  # cada lado do empate vale 1/2
                a, b = (int(x) for x in np.searchsorted(pos, [start, stop], side="left"))
                for c0 in range(a, b, chunk):
                    c1 = min(c0 + chunk, b)
                    d = sparse.csr_matrix(
                        (np.full(c1 - c0, 0.5), (pair[c0:c1], pos[c0:c1] - start)), shape=(P, stop - start)
                    )
                    for p0 in range(0, P, pairs_per_slice):
                        p1 = min(p0 + pairs_per_slice, P)
                        piece = d[p0:p1]
                        if piece.nnz:
                            H[:, p0:p1] += (piece @ block).T
        return H

    def _window(self, k: int) -> tuple[np.ndarray, ...]:
        win = self._windows.get(k)
        if win is None:
            gl, gr = int(self._gpos[k]), int(self._gpos[k + 1])
            il, ir = int(self._bpos[k]), int(self._bpos[k + 1])
            g = self._g_scores[gl:gr]
            i = self._i_scores[il:ir]
            u = _bio._merge_unique(_bio._sorted_unique(g), _bio._sorted_unique(i))
            # Limiares da janela + ponto final (fronteira seguinte ou +inf).
            gcnt = np.append(np.searchsorted(g, u, side="left"), gr - gl) + gl
            icnt = np.append(np.searchsorted(i, u, side="left"), ir - il)
            lo = self._i_lo[il:ir].astype(np.intp)
            hi = self._i_hi[il:ir].astype(np.intp)
            win = (gcnt, icnt, lo, hi)
            self._windows[k] = win
        return win

    def evaluate(self, multiplicities: Any, metrics: Any = ("eer",)) -> dict[str, np.ndarray]:
        """Calcula as métricas em cada réplica.

        ``multiplicities``: matriz ``(R, S)`` de pesos não negativos por
        indivíduo (normalmente a saída de :func:`draw_multiplicities`).
        Devolve ``{nome: vetor (R,)}``; uma réplica sem massa genuína ou
        impostora resulta em ``NaN``.
        """
        specs = _parse_metrics(metrics)
        M = np.asarray(multiplicities)
        if M.ndim != 2 or M.shape[1] != self.n_subjects:
            raise ValueError(
                f"multiplicities com formato {M.shape}; esperado (R, {self.n_subjects})"
            )
        if M.size and M.min() < 0:
            raise ValueError("multiplicidades negativas")
        R = M.shape[0]
        out = {name: np.full(R, np.nan) for name, _, _ in specs}
        K = self.n_blocks
        P = self._tri_a.size
        n_g = self._g_scores.size
        rows = int(np.clip(20_000_000 // max(P, n_g + 1, 1), 1, 256))
        auc_specs = [name for name, kind, _ in specs if kind == "auc"]
        H = self._auc_matrix() if auc_specs else None  # (S, P); liberada ao sair
        for start in range(0, R, rows):
            Mf = np.ascontiguousarray(M[start : start + rows], dtype=np.float64)
            rc = Mf.shape[0]
            w_gen = _matmul(Mf, self._g_total_count)
            nan_gen = _matmul(Mf, self._g_nan_count)
            pair_w = Mf[:, self._tri_a] * Mf[:, self._tri_b]  # (rc, P)
            w_imp = _matmul(pair_w, self._pair_total)
            if H is not None:
                # Mann-Whitney exato: termo finito x finito + NaN como -inf (empate entre NaN vale 1/2).
                nan_imp = _matmul(pair_w, self._pair_nan)
                fin_gen = _matmul(Mf, self._g_fin_count)
                finite = np.einsum("rp,rp->r", _matmul(Mf, H), pair_w)
                numer = finite + fin_gen * nan_imp + 0.5 * nan_gen * nan_imp
                denom = w_gen * w_imp
                ok_auc = (w_gen > 0) & (w_imp > 0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    value = np.where(ok_auc, numer / np.where(ok_auc, denom, 1.0), np.nan)
                for name in auc_specs:
                    out[name][start : start + rc] = value
            cum_imp = np.zeros((rc, K + 1))
            np.cumsum(_matmul(pair_w, self._counts_t), axis=1, out=cum_imp[:, 1:])
            del pair_w
            fin_imp = cum_imp[:, K]
            cum_gen = np.zeros((rc, n_g + 1))
            if n_g:
                np.cumsum(Mf[:, self._g_subj], axis=1, out=cum_gen[:, 1:])
            ok = (w_gen > 0) & (w_imp > 0)
            safe_g = np.where(ok, w_gen, 1.0)
            safe_i = np.where(ok, w_imp, 1.0)

            # Janela de cada métrica em cada réplica, a partir das fronteiras.
            windows: list[np.ndarray] = []
            needs: list[np.ndarray | None] = []
            for _, kind, target in specs:
                if kind == "auc":
                    windows.append(np.zeros(rc, dtype=np.int64))
                    needs.append(None)
                elif kind == "eer":
                    if K > 1:
                        fnmr_b = (nan_gen[:, None] + cum_gen[:, self._gpos[1:K]]) / safe_g[:, None]
                        fmr_b = (fin_imp[:, None] - cum_imp[:, 1:K]) / safe_i[:, None]
                        windows.append(((fnmr_b - fmr_b) <= 0.0).sum(axis=1))
                    else:
                        windows.append(np.zeros(rc, dtype=np.int64))
                    needs.append(None)
                else:
                    need = fin_imp - _bio._fmr_limit(target, w_imp)
                    if K > 1:
                        windows.append((cum_imp[:, 1:K] < need[:, None]).sum(axis=1))
                    else:
                        windows.append(np.zeros(rc, dtype=np.int64))
                    needs.append(need)

            for r in range(rc):
                if not ok[r]:
                    continue
                m = Mf[r]
                cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                for (name, kind, _), win_idx, need in zip(specs, windows, needs):
                    if kind == "auc":
                        continue
                    k = int(win_idx[r])
                    rates = cache.get(k)
                    if rates is None:
                        gcnt, icnt, lo, hi = self._window(k)
                        ci = np.empty(lo.size + 1)
                        ci[0] = 0.0
                        np.cumsum(m[lo] * m[hi], out=ci[1:])
                        consumed = cum_imp[r, k] + ci[icnt]
                        gmass = nan_gen[r] + cum_gen[r, gcnt]
                        rates = (consumed, gmass)
                        cache[k] = rates
                    consumed, gmass = rates
                    if kind == "eer":
                        fmr = (fin_imp[r] - consumed) / w_imp[r]
                        fnmr = gmass / w_gen[r]
                        value = _bio._eer_from_points(fmr, fnmr)[0]
                    else:
                        j = int(np.searchsorted(consumed, need[r], side="left"))
                        j = min(j, consumed.size - 1)
                        value = gmass[j] / w_gen[r]
                    out[name][start + r] = value
        return out


# --------------------------------------------------------------------------- #
# Funções de alto nível
# --------------------------------------------------------------------------- #
def _resolve_multiplicities(
    multiplicities: Any, n_subjects: int, n_boot: int, seed: Any
) -> np.ndarray:
    if multiplicities is None:
        return draw_multiplicities(n_subjects, n_boot, seed)
    M = np.asarray(multiplicities)
    if M.ndim != 2 or M.shape[1] != n_subjects:
        raise ValueError(f"multiplicities com formato {M.shape}; esperado (R, {n_subjects})")
    return M


def _base_meta(ps: PairScoreSet, M: np.ndarray, seed: Any, ci_level: float) -> dict[str, Any]:
    return {
        "method": "bootstrap por indivíduos (subsets bootstrap), IC percentil",
        "n_boot": int(M.shape[0]),
        "seed": seed if isinstance(seed, (int, np.integer)) or seed is None else repr(seed),
        "ci_level": float(ci_level),
        "n_subjects": ps.n_subjects,
        "n_genuine": ps.n_genuine,
        "n_impostor": ps.n_impostor,
        "nan_policy": ps.nan_policy,
    }


def bootstrap_metrics(
    score: Any,
    label: Any,
    subj_a: Any,
    subj_b: Any,
    *,
    metrics: Any = ("eer",),
    n_boot: int = 1000,
    seed: Any = 0,
    ci_level: float = 0.95,
    nan_policy: str = "reject",
    n_subjects: int | None = None,
    multiplicities: Any = None,
) -> BootstrapResult:
    """Bootstrap por indivíduos das métricas de UM sistema.

    ``metrics``: nomes entre ``"eer"``, ``"auc"`` e ``"fnmr@fmr=<alvo>"`` (use
    :func:`fnmr_at_fmr_name`). Todas as métricas usam as mesmas réplicas (as
    multiplicidades não dependem das métricas pedidas: acrescentar ``"auc"`` não
    muda as réplicas do EER).
    """
    ps = PairScoreSet(score, label, subj_a, subj_b, n_subjects, nan_policy)
    M = _resolve_multiplicities(multiplicities, ps.n_subjects, n_boot, seed)
    point = ps.point(metrics)
    samples = ps.evaluate(M, metrics)
    estimates = {
        name: Estimate.from_samples(name, point[name], samples[name], ci_level) for name in point
    }
    meta = _base_meta(ps, M, seed, ci_level)
    meta.update(n_nan_genuine=ps.n_nan_genuine, n_nan_impostor=ps.n_nan_impostor)
    return BootstrapResult(estimates=estimates, meta=meta)


def paired_bootstrap(
    score_a: Any,
    score_b: Any,
    label: Any,
    subj_a: Any,
    subj_b: Any,
    *,
    metrics: Any = ("eer",),
    n_boot: int = 1000,
    seed: Any = 0,
    ci_level: float = 0.95,
    nan_policy: str = "reject",
    n_subjects: int | None = None,
    multiplicities: Any = None,
) -> PairedBootstrapResult:
    """Bootstrap pareado da diferença ``A - B`` no MESMO conjunto de pares.

    ``score_a`` e ``score_b`` são os escores dos dois sistemas alinhados ao
    mesmo conjunto de pares (mesmos ``label``, ``subj_a``, ``subj_b``). Em cada
    réplica as mesmas multiplicidades de indivíduos são aplicadas aos dois
    sistemas. ``diff[métrica]`` traz a estimativa pontual ``A - B`` e o IC
    percentil da diferença.

    Com ``nan_policy="omit"`` cada sistema descarta os seus próprios ``NaN`` e
    os dois deixam de ser avaliados exatamente nos mesmos pares; para a
    comparação A x B use ``"reject"`` (padrão).
    """
    score_a = np.asarray(score_a)
    score_b = np.asarray(score_b)
    if score_a.shape != score_b.shape:
        raise ValueError(
            f"score_a {score_a.shape} e score_b {score_b.shape} não estão alinhados "
            "ao mesmo conjunto de pares"
        )
    ps_a = PairScoreSet(score_a, label, subj_a, subj_b, n_subjects, nan_policy)
    ps_b = PairScoreSet(score_b, label, subj_a, subj_b, ps_a.n_subjects, nan_policy)
    M = _resolve_multiplicities(multiplicities, ps_a.n_subjects, n_boot, seed)
    point_a = ps_a.point(metrics)
    point_b = ps_b.point(metrics)
    samples_a = ps_a.evaluate(M, metrics)
    samples_b = ps_b.evaluate(M, metrics)
    est_a, est_b, est_d = {}, {}, {}
    for name in point_a:
        est_a[name] = Estimate.from_samples(name, point_a[name], samples_a[name], ci_level)
        est_b[name] = Estimate.from_samples(name, point_b[name], samples_b[name], ci_level)
        est_d[name] = Estimate.from_samples(
            name, point_a[name] - point_b[name], samples_a[name] - samples_b[name], ci_level
        )
    meta = _base_meta(ps_a, M, seed, ci_level)
    meta.update(
        paired=True,
        difference="A - B",
        n_nan_genuine_a=ps_a.n_nan_genuine,
        n_nan_impostor_a=ps_a.n_nan_impostor,
        n_nan_genuine_b=ps_b.n_nan_genuine,
        n_nan_impostor_b=ps_b.n_nan_impostor,
    )
    return PairedBootstrapResult(a=est_a, b=est_b, diff=est_d, meta=meta)


# --------------------------------------------------------------------------- #
# Várias repetições
# --------------------------------------------------------------------------- #
def repetition_seeds(seed: int, n_repetitions: int) -> list[int]:
    """Sementes de bootstrap distintas e reprodutíveis, uma por repetição."""
    state = np.random.SeedSequence(int(seed)).generate_state(n_repetitions, dtype=np.uint32)
    return [int(x) for x in state]


def _groups_of(result: Any) -> dict[str, dict[str, Estimate]]:
    if isinstance(result, PairedBootstrapResult):
        return {"a": result.a, "b": result.b, "diff": result.diff}
    if isinstance(result, BootstrapResult):
        return {"value": result.estimates}
    raise TypeError(f"resultado de tipo inesperado: {type(result).__name__}")


def aggregate_repetitions(
    results: Sequence[Any],
    ci_level: float | None = None,
    *,
    check_seeds: bool = True,
    mode: str = "independent",
) -> RepetitionsResult:
    """Agrega várias repetições pela MÉDIA entre repetições.

    Para cada grandeza, a estimativa pontual é a média das estimativas das
    repetições e a réplica ``b`` do agregado é a média das réplicas ``b`` de
    cada repetição; o IC é o percentil dessas médias. Com réplicas sorteadas
    de forma independente em cada repetição (sementes distintas), isso
    corresponde a reamostrar os indivíduos dentro de cada repetição, isto é,
    ao bootstrap estratificado por repetição.

    Na validação cruzada por indivíduo as repetições são os folds e os blocos
    de teste são disjuntos: o modo independente é então exatamente o
    bootstrap estratificado por fold sobre a união dos indivíduos de teste
    (use :func:`aggregate_folds`, que registra os folds). Se as repetições
    compartilharem indivíduos de teste (repetições por sorteio independente),
    o modo independente ignora essa dependência e tende a estreitar o
    intervalo; o modo ``"joint"`` de :func:`paired_bootstrap_repetitions` a
    leva em conta. Nos dois casos o intervalo é condicional aos modelos
    treinados.

    ``check_seeds``: recusa repetições geradas com a mesma semente e o mesmo
    número de indivíduos (as réplicas seriam idênticas índice a índice, o que
    não é nem independente nem conjunto). Use :func:`repetition_seeds`.
    """
    if len(results) == 0:
        raise ValueError("nenhuma repetição para agregar")
    grouped = [_groups_of(r) for r in results]
    names = list(grouped[0])
    if any(list(g) != names for g in grouped):
        raise ValueError("as repetições misturam resultados pareados e não pareados")
    metric_names = list(grouped[0][names[0]])
    n_boot = {int(g[names[0]][metric_names[0]].n_boot) for g in grouped}
    if len(n_boot) != 1:
        raise ValueError(f"as repetições têm n_boot diferentes: {sorted(n_boot)}")
    if ci_level is None:
        ci_level = float(grouped[0][names[0]][metric_names[0]].ci_level)
    if check_seeds and mode == "independent" and len(results) > 1:
        keys = [(r.meta.get("seed"), r.meta.get("n_subjects")) for r in results]
        if all(k[0] is not None for k in keys) and len(set(keys)) != len(keys):
            raise ValueError(
                "repetições com a mesma semente de bootstrap e o mesmo número de "
                "indivíduos: as réplicas não são independentes. Gere uma semente por "
                "repetição com repetition_seeds()."
            )
    groups: dict[str, dict[str, Estimate]] = {}
    per_rep: dict[str, dict[str, list[float]]] = {}
    across: dict[str, dict[str, dict[str, float]]] = {}
    for gname in names:
        groups[gname], per_rep[gname], across[gname] = {}, {}, {}
        for metric in metric_names:
            if any(metric not in g[gname] for g in grouped):
                raise ValueError(f"métrica {metric!r} ausente em alguma repetição")
            points = np.array([g[gname][metric].estimate for g in grouped], dtype=np.float64)
            samples = np.vstack([g[gname][metric].samples for g in grouped]).mean(axis=0)
            groups[gname][metric] = Estimate.from_samples(
                metric, float(points.mean()), samples, ci_level
            )
            per_rep[gname][metric] = [float(x) for x in points]
            across[gname][metric] = {
                "n": int(points.size),
                "mean": float(points.mean()),
                "std": float(points.std(ddof=1)) if points.size > 1 else float("nan"),
                "min": float(points.min()),
                "max": float(points.max()),
            }
    meta = {
        "n_repetitions": len(results),
        "n_boot": n_boot.pop(),
        "ci_level": float(ci_level),
        "mode": mode,
        "aggregate": "média entre repetições; IC percentil das médias das réplicas",
    }
    return RepetitionsResult(groups=groups, per_repetition=per_rep, across=across, meta=meta)


def paired_bootstrap_repetitions(
    repetitions: Sequence[Mapping[str, Any]],
    *,
    metrics: Any = ("eer",),
    n_boot: int = 1000,
    seed: int = 0,
    ci_level: float = 0.95,
    nan_policy: str = "reject",
    mode: str = "independent",
) -> tuple[list[PairedBootstrapResult], RepetitionsResult]:
    """Bootstrap pareado em várias repetições e agregado (média das diferenças).

    Cada item de ``repetitions`` é um mapeamento com ``score_a``, ``score_b``,
    ``label``, ``subj_a``, ``subj_b`` e ``subjects`` (identificadores dos
    indivíduos, na ordem dos índices; é o campo ``subjects`` do conjunto de
    pares) ou ``n_subjects``.

    ``mode``:

    * ``"independent"`` (previsto no roteiro): os indivíduos são reamostrados
      dentro de cada repetição, com sementes derivadas de ``seed`` por
      :func:`repetition_seeds`.
    * ``"joint"``: os indivíduos são reamostrados uma única vez na UNIÃO dos
      conjuntos das repetições e a mesma multiplicidade vale para o indivíduo
      em todas as repetições em que ele aparece. Preserva a dependência entre
      repetições que compartilham indivíduos; exige ``subjects``. O número de
      indivíduos sorteados em cada repetição passa a variar de réplica para
      réplica.

    Devolve ``(resultados_por_repetição, agregado)``.
    """
    if mode not in ("independent", "joint"):
        raise ValueError(f"mode inválido: {mode!r} (use 'independent' ou 'joint')")
    if len(repetitions) == 0:
        raise ValueError("nenhuma repetição informada")

    def n_subj(rep: Mapping[str, Any]) -> int | None:
        if rep.get("subjects") is not None:
            return len(rep["subjects"])
        return rep.get("n_subjects")

    mults: list[Any]
    seeds: list[Any]
    if mode == "independent":
        seeds = list(repetition_seeds(seed, len(repetitions)))
        mults = [None] * len(repetitions)
    else:
        if any(rep.get("subjects") is None for rep in repetitions):
            raise ValueError("mode='joint' exige o campo 'subjects' em todas as repetições")
        ids = [np.asarray(rep["subjects"]).astype(str) for rep in repetitions]
        for rep_ids in ids:
            if np.unique(rep_ids).size != rep_ids.size:
                raise ValueError("'subjects' contém identificadores repetidos")
        union = np.unique(np.concatenate(ids))
        joint = draw_multiplicities(union.size, n_boot, seed)
        mults = [joint[:, np.searchsorted(union, rep_ids)] for rep_ids in ids]
        seeds = [seed] * len(repetitions)

    results = []
    for rep, rep_seed, mult in zip(repetitions, seeds, mults):
        res = paired_bootstrap(
            rep["score_a"], rep["score_b"], rep["label"], rep["subj_a"], rep["subj_b"],
            metrics=metrics, n_boot=n_boot, seed=rep_seed, ci_level=ci_level,
            nan_policy=nan_policy, n_subjects=n_subj(rep), multiplicities=mult,
        )
        res.meta["mode"] = mode
        results.append(res)
    aggregate = aggregate_repetitions(results, ci_level, mode=mode)
    aggregate.meta["seed"] = int(seed)
    if mode == "joint":
        aggregate.meta["n_union_subjects"] = int(union.size)
    return results, aggregate


# --------------------------------------------------------------------------- #
# Folds da validação cruzada
# --------------------------------------------------------------------------- #
def _check_fold_indices(folds: Sequence[Any], n_folds: int | None = None) -> list[int]:
    out: list[int] = []
    for fold in folds:
        if isinstance(fold, (bool, np.bool_)) or not isinstance(fold, (int, np.integer)) or int(fold) < 0:
            raise ValueError(f"fold inválido: {fold!r} (esperado um índice inteiro >= 0)")
        if n_folds is not None and int(fold) >= int(n_folds):
            raise ValueError(
                f"fold {int(fold)} fora de 0..{int(n_folds) - 1} (n_folds = {int(n_folds)}); "
                "a repetição é o índice do fold, não a semente do fold"
            )
        out.append(int(fold))
    if len(set(out)) != len(out):
        raise ValueError(f"folds repetidos: {out}")
    return out


def fold_bootstrap_seeds(seed: int, n_folds: int) -> list[int]:
    """Sementes de bootstrap por fold: o item ``k`` é a semente do fold ``k``.

    É :func:`repetition_seeds` indexada pelo ÍNDICE do fold (``0..n_folds-1``),
    de modo que a semente de um fold não depende de quais folds já terminaram
    nem da ordem em que foram analisados. A lista é prefixo estável:
    ``repetition_seeds(seed, n_folds + m)[:n_folds]`` dá as mesmas sementes (a
    análise do E1 sorteia de uma vez as dos folds e as dos agregados conjuntos).
    Não confundir com a semente dos geradores aleatórios do treino do fold
    (``protocol.fold_seeds``).
    """
    if int(n_folds) < 1:
        raise ValueError("n_folds deve ser >= 1")
    return repetition_seeds(int(seed), int(n_folds))


def aggregate_folds(
    results: Mapping[int, Any] | Sequence[Any],
    folds: Sequence[int] | None = None,
    ci_level: float | None = None,
    *,
    mode: str = "independent",
    check_seeds: bool = True,
    n_folds: int | None = None,
) -> RepetitionsResult:
    """Agrega resultados por fold pela MÉDIA entre folds (ver o cabeçalho do módulo).

    ``results`` é um mapeamento ``{fold: resultado}`` ou uma sequência de
    resultados acompanhada de ``folds`` (mesma ordem). Os resultados são
    :class:`PairedBootstrapResult` (grupos ``a``, ``b`` e ``diff``) ou
    :class:`BootstrapResult` (grupo ``value``), todos com o mesmo ``n_boot``.

    ``mode="independent"``: bootstrap estratificado por fold (cada fold
    reamostrado com a sua própria semente; por isso as sementes têm de ser
    distintas, salvo ``check_seeds=False``). ``mode="joint"``: os resultados
    devem ter sido calculados com multiplicidades conjuntas
    (:func:`paired_bootstrap_folds` com ``mode="joint"``).

    O agregado registra ``meta["folds"]`` (em ordem crescente),
    ``meta["n_folds_aggregated"]``, ``meta["stratified_by"]`` (``"fold"`` no modo
    independente) e, se informado, ``meta["n_folds"]`` do protocolo.
    """
    if mode not in ("independent", "joint"):
        raise ValueError(f"mode inválido: {mode!r} (use 'independent' ou 'joint')")
    if isinstance(results, Mapping):
        if folds is not None:
            raise ValueError("informe os folds pelas chaves do mapeamento OU por 'folds', não pelos dois")
        pairs = sorted(((int(k), v) for k, v in results.items()), key=lambda kv: kv[0])
        fold_list = _check_fold_indices([k for k, _ in pairs], n_folds)
        items = [v for _, v in pairs]
    else:
        items = list(results)
        if folds is None:
            raise ValueError("informe 'folds' (um índice de fold por resultado)")
        fold_list = _check_fold_indices(list(folds), n_folds)
        if len(fold_list) != len(items):
            raise ValueError(f"{len(items)} resultados para {len(fold_list)} folds")
        order = np.argsort(fold_list, kind="stable")
        fold_list = [fold_list[i] for i in order]
        items = [items[i] for i in order]
    aggregate = aggregate_repetitions(items, ci_level, check_seeds=check_seeds, mode=mode)
    aggregate.meta.update(
        folds=fold_list,
        n_folds_aggregated=len(fold_list),
        stratified_by="fold" if mode == "independent" else None,
        aggregate="média entre folds; IC percentil das médias das réplicas",
    )
    if n_folds is not None:
        aggregate.meta["n_folds"] = int(n_folds)
    return aggregate


def paired_bootstrap_folds(
    folds_data: Mapping[int, Mapping[str, Any]],
    *,
    metrics: Any = ("eer",),
    n_boot: int = 1000,
    seed: int = 0,
    ci_level: float = 0.95,
    nan_policy: str = "reject",
    mode: str = "independent",
    n_folds: int | None = None,
) -> tuple[dict[int, PairedBootstrapResult], RepetitionsResult]:
    """Bootstrap pareado por fold e agregado entre folds (média das diferenças A - B).

    ``folds_data`` mapeia o ÍNDICE do fold nos dados do seu bloco de teste:
    ``score_a``, ``score_b``, ``label``, ``subj_a``, ``subj_b`` e ``subjects``
    (identificadores dos indivíduos na ordem dos índices; campo ``subjects`` do
    conjunto de pares) ou ``n_subjects``.

    * ``mode="independent"`` (principal): estratificado por fold. O fold ``k``
      usa a semente ``fold_bootstrap_seeds(seed, n_folds)[k]``; ``n_folds`` é o
      número de folds do protocolo (padrão: maior índice + 1). Analisar só
      parte dos folds não muda a semente de nenhum deles.
    * ``mode="joint"`` (sensibilidade): uma única reamostragem na união dos
      indivíduos (exige ``subjects`` em todos os folds).

    Quando todos os folds informam ``subjects``, o agregado registra em
    ``meta["disjoint_test_subjects"]`` se os blocos de teste são disjuntos (o
    esperado na validação cruzada por indivíduo; ``False`` indica blocos de
    outro desenho, e então o modo independente ignora a dependência entre
    eles).

    Devolve ``({fold: resultado}, agregado)``.
    """
    if mode not in ("independent", "joint"):
        raise ValueError(f"mode inválido: {mode!r} (use 'independent' ou 'joint')")
    if not folds_data:
        raise ValueError("nenhum fold informado")
    fold_list = _check_fold_indices(sorted(int(k) for k in folds_data), n_folds)
    total = int(n_folds) if n_folds is not None else max(fold_list) + 1
    reps = [folds_data[k] for k in fold_list]

    def n_subj(rep: Mapping[str, Any]) -> int | None:
        if rep.get("subjects") is not None:
            return len(rep["subjects"])
        return rep.get("n_subjects")

    with_ids = all(rep.get("subjects") is not None for rep in reps)
    disjoint: bool | None = None
    if with_ids:
        ids = [np.asarray(rep["subjects"]).astype(str) for rep in reps]
        for rep_ids in ids:
            if np.unique(rep_ids).size != rep_ids.size:
                raise ValueError("'subjects' contém identificadores repetidos")
        union = np.unique(np.concatenate(ids))
        disjoint = bool(union.size == sum(rep_ids.size for rep_ids in ids))

    if mode == "independent":
        all_seeds = fold_bootstrap_seeds(int(seed), total)
        seeds: list[Any] = [all_seeds[k] for k in fold_list]
        mults: list[Any] = [None] * len(reps)
    else:
        if not with_ids:
            raise ValueError("mode='joint' exige o campo 'subjects' em todos os folds")
        joint = draw_multiplicities(union.size, n_boot, seed)
        mults = [joint[:, np.searchsorted(union, rep_ids)] for rep_ids in ids]
        seeds = [seed] * len(reps)

    results: dict[int, PairedBootstrapResult] = {}
    for fold, rep, rep_seed, mult in zip(fold_list, reps, seeds, mults):
        res = paired_bootstrap(
            rep["score_a"], rep["score_b"], rep["label"], rep["subj_a"], rep["subj_b"],
            metrics=metrics, n_boot=n_boot, seed=rep_seed, ci_level=ci_level,
            nan_policy=nan_policy, n_subjects=n_subj(rep), multiplicities=mult,
        )
        res.meta.update(mode=mode, fold=fold)
        results[fold] = res
    aggregate = aggregate_folds(results, ci_level=ci_level, mode=mode, n_folds=total)
    aggregate.meta["seed"] = int(seed)
    aggregate.meta["disjoint_test_subjects"] = disjoint
    if mode == "joint":
        aggregate.meta["n_union_subjects"] = int(union.size)
    return results, aggregate


# --------------------------------------------------------------------------- #
# Não inferioridade
# --------------------------------------------------------------------------- #
def noninferiority_decision(
    ci_high: float,
    delta: float,
    *,
    ci_low: float | None = None,
    estimate: float | None = None,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Decisão do teste de não inferioridade a partir do IC da diferença ``A - B``.

    Hipóteses (métrica de erro, menor é melhor): ``H0: A - B >= delta`` contra
    ``H1: A - B < delta``. Rejeita-se H0 (A é não inferior a B) se o limite
    SUPERIOR do IC ficar abaixo de ``delta``. ``delta`` e os limites devem
    estar na MESMA unidade (as funções deste módulo trabalham em fração:
    1 ponto percentual = 0.01).

    Com um IC bilateral de nível ``ci_level``, o teste unilateral tem nível de
    significância ``(1 - ci_level) / 2`` (2,5% para o IC de 95%).

    Chaves do resultado: ``non_inferior`` (decisão principal), ``superior``
    (limite superior < 0: A é melhor que B), ``inferior`` (limite inferior
    > delta, se informado: A é pior que B além da margem), ``conclusion``
    (frase em português).
    """
    if not (delta > 0):
        raise ValueError(f"a margem delta deve ser positiva (recebido {delta})")
    ci_high = float(ci_high)
    valid = bool(np.isfinite(ci_high))
    non_inferior = bool(valid and ci_high < delta)
    superior = bool(valid and ci_high < 0.0)
    inferior = bool(ci_low is not None and np.isfinite(ci_low) and ci_low > delta)
    if not valid:
        conclusion = "Inconclusivo: o intervalo de confiança não pôde ser calculado."
    elif superior:
        conclusion = (
            "H0 rejeitada: A é não inferior a B; o intervalo inteiro fica abaixo de "
            "zero, o que também evidencia superioridade de A."
        )
    elif non_inferior:
        conclusion = "H0 rejeitada: A é não inferior a B dentro da margem delta."
    elif inferior:
        conclusion = (
            "H0 não rejeitada: o intervalo inteiro fica acima de delta, isto é, A é "
            "inferior a B além da margem."
        )
    else:
        conclusion = (
            "H0 não rejeitada: não foi possível demonstrar a não inferioridade de A "
            "(o limite superior do intervalo não ficou abaixo de delta)."
        )
    return {
        "delta": float(delta),
        "estimate": None if estimate is None else float(estimate),
        "ci_low": None if ci_low is None else float(ci_low),
        "ci_high": ci_high,
        "ci_level": float(ci_level),
        "one_sided_alpha": (1.0 - float(ci_level)) / 2.0,
        "non_inferior": non_inferior,
        "superior": superior,
        "inferior": inferior,
        "conclusion": conclusion,
    }


def noninferiority_from_estimate(diff: Estimate, delta_pp: float) -> dict[str, Any]:
    """Decisão de não inferioridade para um :class:`Estimate` de diferença.

    ``diff`` está em fração (como devolvido por :func:`paired_bootstrap`) e
    ``delta_pp`` em PONTOS PERCENTUAIS, como nas chaves ``e1.delta_eer_pp`` e
    ``e2.delta2_eer_pp`` da configuração (1.0 = 1 ponto percentual = 0.01).
    """
    out = noninferiority_decision(
        diff.ci_high,
        float(delta_pp) / 100.0,
        ci_low=diff.ci_low,
        estimate=diff.estimate,
        ci_level=diff.ci_level,
    )
    out["delta_pp"] = float(delta_pp)
    out["metric"] = diff.name
    return out
