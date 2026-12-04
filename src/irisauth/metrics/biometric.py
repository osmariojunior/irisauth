"""Métricas de desempenho biométrico no estilo da ISO/IEC 19795-1.

Convenções (valem para todo o projeto)
--------------------------------------
* Todo escore é uma SIMILARIDADE: quanto maior, mais provável que as duas
  amostras sejam da mesma íris. Regra de decisão: aceita se ``score >= limiar``.
* ``FMR(t)``  = fração (ponderada) dos escores impostores com ``score >= t``.
* ``FNMR(t)`` = fração (ponderada) dos escores genuínos com ``score < t``.
* ``NaN`` = a comparação não pôde ser feita (falha na extração do template de
  pelo menos uma das imagens). Duas políticas:

  - ``"reject"`` (padrão): taxas generalizadas da ISO/IEC 19795-1. Um genuíno
    ``NaN`` conta como falsa não correspondência em QUALQUER limiar; um impostor
    ``NaN`` nunca conta como falsa correspondência, mas permanece no
    denominador da FMR.
  - ``"omit"``: os ``NaN`` são descartados antes do cálculo.

Estimativas pontuais exatas
---------------------------
As taxas são funções em escada dos escores observados. O conjunto de pontos de
operação distintos é obtido avaliando os limiares ``t`` iguais a cada valor
distinto de escore (genuíno ou impostor) e ``t = +inf`` (rejeita tudo). Não há
histogramas nem arredondamentos: os escores são ordenados uma vez e as taxas
saem de somas acumuladas, com empates tratados em bloco (todos os escores
iguais a ``t`` são aceitos no limiar ``t``).

Convenção de EER
----------------
Como FMR e FNMR são discretas, pode não existir limiar com ``FMR == FNMR``.
Sejam ``P_k`` e ``P_{k+1}`` os dois pontos de operação consecutivos tais que
``FNMR - FMR <= 0`` em ``P_k`` e ``> 0`` em ``P_{k+1}``. O EER reportado é o
ponto em que o segmento de reta ``P_k P_{k+1}`` cruza a diagonal
``FMR = FNMR`` (interpolação linear da curva ROC/DET em escala linear, que
equivale a decidir aleatoriamente entre os dois limiares vizinhos). Quando
existe limiar com ``FMR == FNMR``, o valor coincide com ele. O valor sempre
fica dentro do intervalo ``[EER_low, EER_high]`` do protocolo FVC (Maio et
al., 2002), também devolvido por :func:`eer_details`.

O limiar devolvido por :func:`eer_with_threshold` é o do ponto de operação
(``P_k`` ou ``P_{k+1}``) com menor ``|FMR - FNMR|`` (em caso de empate, o menor
limiar).

Caso degenerado: com a política ``"reject"`` e taxas de falha muito altas
(fração de genuínos ``NaN`` maior que a fração de impostores válidos) as
curvas não se cruzam. Nesse caso devolve-se a FNMR no menor limiar, que é o
menor valor possível de ``max(FMR, FNMR)``.

FNMR em FMR fixa
----------------
:func:`fnmr_at_fmr` usa o limiar CONSERVADOR: o menor limiar cujo FMR é
``<= alvo`` (nunca interpola para um FMR acima do alvo).

Duas convenções de limiar em FMR alvo (F21)
-------------------------------------------
O projeto tem duas funções que devolvem "o limiar da FMR alvo". Elas escolhem
o MESMO ponto de operação e diferem só no VALOR numérico do limiar:

* :func:`threshold_at_fmr` (este módulo; usada nas FNMR@FMR do E1 e do E2,
  calculadas no próprio conjunto avaliado, e nos limiares de APCER que o E3
  fixa na validação e aplica ao teste): o menor ESCORE OBSERVADO (genuíno ou
  impostor) cujo FMR é ``<= alvo``, ou ``+inf``. É o extremo SUPERIOR do
  intervalo de limiares equivalentes.
* ``irisauth.models.scoring.impostor_threshold_at_fmr`` (treino; limiares
  gravados em ``model_meta.json`` e em ``protected_thresholds.json``, usados
  pelo E2, pelo MVP e pelo protótipo): com ``n`` impostores tolera
  ``k = floor(alvo * n)`` falsos aceites e devolve o menor ``float32``
  estritamente acima do ``(k + 1)``-ésimo maior escore impostor válido (ou
  ``-inf`` se ``k`` cobre todos). É o extremo INFERIOR do mesmo intervalo.

Nos escores em que o limiar é calculado, as duas dão a mesma FMR e a mesma
FNMR: nenhum escore observado fica entre os dois valores. Para os alvos do
protocolo (1% e 0,1%) a tolerância de arredondamento das duas (``1e-9``
absoluto contra ``FMR_REL_TOL`` relativo) não muda a contagem de falsos
aceites. Diferenças que existem e são declaradas:

1. **Transferência para outro conjunto.** Quando um limiar calculado na
   validação é aplicado ao teste (E2 e MVP com a convenção do treino; E3 com a
   deste módulo), um escore de teste que caia entre os dois valores é aceito
   pela convenção do treino e rejeitado por esta. As FNMR@FMR do E1 recalculam
   o limiar no próprio conjunto avaliado, portanto não são afetadas.
2. **Política ``omit``.** A função do treino mantém sempre os ``NaN`` no
   denominador da FMR (como ``reject``); com ``omit`` esta função os retira.

A convenção do treino é a operacional (limiares aplicados a dados novos); a
deste módulo descreve um ponto de operação observado. Nenhuma das duas é
alterada: os limiares dos modelos já treinados ficam como foram gravados.

ROC e AUC
---------
A curva ROC é ``TMR = 1 - FNMR`` contra ``FMR`` nos MESMOS pontos de operação
exatos da curva DET (:func:`roc_points`). A AUC (:func:`auc`) é a área exata
sob a ROC: a estatística de Mann-Whitney ``P(escore genuíno > escore
impostor)``, com empates valendo 1/2, calculada por ordenação (uma ordenação
de cada lado e buscas binárias; nenhuma matriz genuínos x impostores).

Os ``NaN`` seguem as mesmas políticas do EER:

* ``"omit"``: descartados; é a AUC usual dos escores válidos.
* ``"reject"``: um ``NaN`` vale como o PIOR escore possível (``-inf``), dos
  dois lados: genuíno ``NaN`` x impostor válido conta 0, genuíno válido x
  impostor ``NaN`` conta 1 e genuíno ``NaN`` x impostor ``NaN`` é empate
  (1/2). Os denominadores são os totais com os ``NaN``, como na FMR e na FNMR
  generalizadas. Geometricamente: o ponto de operação no menor limiar é
  ``(FMR, TMR) = (massa impostora válida, massa genuína válida) / totais``, e a
  AUC é a área da ROC exata fechada pelo segmento de reta até ``(1, 1)`` (o
  bloco de empates dos ``NaN``; a mesma leitura de "decidir ao acaso entre
  pontos vizinhos" do EER). :func:`auc_trapezoid` calcula essa área pela
  regra do trapézio e serve de conferência.

FMR/FNMR e FAR/FRR
------------------
FMR e FNMR são taxas POR COMPARAÇÃO (ISO/IEC 19795-1). FAR e FRR, os termos
usados na qualificação, são taxas POR TRANSAÇÃO, que incluem as falhas de
aquisição. Com a política ``"reject"`` (falha de extração conta como não
correspondência) a FNMR calculada aqui é a FNMR generalizada, equivalente à
FRR; com ``"omit"``, é a FNMR do algoritmo. Ver :data:`FAR_FRR_NOTE`.

Pesos
-----
Todas as funções aceitam pesos opcionais por escore (``genuine_weights`` e
``impostor_weights``). Pesos inteiros equivalem exatamente a replicar o escore
esse número de vezes; peso zero equivale a remover o escore. É o mecanismo
usado pelo bootstrap por indivíduos (:mod:`irisauth.metrics.bootstrap`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "NAN_POLICIES",
    "split_scores",
    "error_rates",
    "eer",
    "eer_with_threshold",
    "eer_details",
    "fnmr_at_fmr",
    "threshold_at_fmr",
    "fmr_at_threshold",
    "fnmr_at_threshold",
    "rates_at_threshold",
    "det_points",
    "roc_points",
    "roc_at_fmr",
    "auc",
    "auc_trapezoid",
    "summarize_scores",
    "FAR_FRR_NOTE",
]

NAN_POLICIES = ("reject", "omit")

# Tolerância relativa usada na comparação "FMR <= alvo". As massas são somas de
# contagens (ou de produtos de multiplicidades inteiras), portanto exatas em
# float64; a tolerância só absorve o erro de arredondamento do produto
# alvo * massa_total (ex.: 0.001 * 7_960_000).
FMR_REL_TOL = 1e-12

# Nota fixa das tabelas (qualificação 2.2.3 e 5.2.3): o que FMR/FNMR e FAR/FRR significam aqui.
FAR_FRR_NOTE = (
    "FMR/FNMR são as taxas por comparação da ISO/IEC 19795-1; FAR/FRR, termos usados na qualificação, são as taxas "
    "por transação, que incluem falhas de aquisição. Com a política 'reject' (falha de extração conta como não "
    "correspondência), a FNMR relatada equivale à FRR generalizada; com 'omit', à FNMR do algoritmo. A taxa de "
    "falha de extração (FTE/FTA) de cada sistema e subconjunto é relatada ao lado."
)


# --------------------------------------------------------------------------- #
# Preparação dos escores
# --------------------------------------------------------------------------- #
def _check_policy(nan_policy: str) -> None:
    if nan_policy not in NAN_POLICIES:
        raise ValueError(
            f"nan_policy inválida: {nan_policy!r} (use uma de {NAN_POLICIES})"
        )


def split_scores(score: Any, label: Any) -> tuple[np.ndarray, np.ndarray]:
    """Separa um vetor de escores em genuínos (label 1) e impostores (label 0).

    Os ``NaN`` são preservados (quem decide o que fazer com eles é a
    ``nan_policy`` das funções de métrica).
    """
    score = np.asarray(score)
    label = np.asarray(label)
    if score.ndim != 1 or label.shape != score.shape:
        raise ValueError(
            "score e label devem ser vetores 1-D de mesmo tamanho "
            f"(recebido {score.shape} e {label.shape})"
        )
    is_gen = label == 1
    is_imp = label == 0
    if not np.all(is_gen | is_imp):
        raise ValueError("label deve conter apenas 1 (genuíno) e 0 (impostor)")
    return score[is_gen], score[is_imp]


@dataclass(frozen=True)
class _Side:
    """Escores finitos ordenados de um lado (genuíno ou impostor)."""

    scores: np.ndarray  # float64, ordem crescente, apenas finitos com peso > 0
    cum: np.ndarray  # massa acumulada EXCLUSIVA, tamanho n+1 (cum[j] = massa dos j menores)
    nan_mass: float  # massa dos NaN (0 na política "omit")
    total: float  # massa total do denominador (finitos + NaN na política "reject")
    n_finite: int
    n_nan: int  # quantidade de NaN recebidos (independe da política)

    @property
    def finite_mass(self) -> float:
        return float(self.cum[-1])


def _prepare_side(scores: Any, weights: Any, nan_policy: str, name: str) -> _Side:
    s = np.asarray(scores, dtype=np.float64).ravel()
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape != s.shape:
            raise ValueError(
                f"pesos de {name} com tamanho {w.shape} diferente dos escores {s.shape}"
            )
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError(f"pesos de {name} devem ser finitos e não negativos")
    else:
        w = None
    nan = np.isnan(s)
    if np.any(np.isinf(s)):
        raise ValueError(f"escores de {name} contêm infinito")
    n_nan = int(nan.sum())
    if n_nan:
        if w is None:
            nan_mass = float(n_nan)
        else:
            nan_mass = float(w[nan].sum())
            w = w[~nan]
        s = s[~nan]
    else:
        nan_mass = 0.0
    if nan_policy == "omit":
        nan_mass = 0.0
    if w is not None:
        keep = w > 0
        if not keep.all():
            s = s[keep]
            w = w[keep]
    order = np.argsort(s, kind="stable")
    s = s[order]
    cum = np.empty(s.size + 1, dtype=np.float64)
    cum[0] = 0.0
    if w is None:
        cum[1:] = np.arange(1, s.size + 1, dtype=np.float64)
    else:
        np.cumsum(w[order], out=cum[1:])
    return _Side(
        scores=s,
        cum=cum,
        nan_mass=nan_mass,
        total=float(cum[-1]) + nan_mass,
        n_finite=int(s.size),
        n_nan=n_nan,
    )


def _sorted_unique(sorted_values: np.ndarray) -> np.ndarray:
    if sorted_values.size == 0:
        return sorted_values
    keep = np.empty(sorted_values.size, dtype=bool)
    keep[0] = True
    np.not_equal(sorted_values[1:], sorted_values[:-1], out=keep[1:])
    return sorted_values[keep]


def _merge_unique(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """União ordenada de dois vetores já ordenados e sem repetição (O(n))."""
    if a.size < b.size:
        a, b = b, a
    if b.size == 0:
        return a
    pos = np.searchsorted(a, b, side="left")
    present = np.zeros(b.size, dtype=bool)
    inside = pos < a.size
    present[inside] = a[pos[inside]] == b[inside]
    new = ~present
    if not new.any():
        return a
    return np.insert(a, pos[new], b[new])


@dataclass(frozen=True)
class _Curve:
    """Todos os pontos de operação distintos, em ordem crescente de limiar."""

    thresholds: np.ndarray  # (T+1,), o último é +inf
    fmr: np.ndarray  # não crescente, termina em 0
    fnmr: np.ndarray  # não decrescente, termina em 1
    consumed: np.ndarray  # massa impostora finita com escore < limiar
    gen: _Side
    imp: _Side

    @property
    def valid(self) -> bool:
        return self.gen.total > 0 and self.imp.total > 0


def _build_curve(
    genuine: Any,
    impostor: Any,
    nan_policy: str = "reject",
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> _Curve:
    _check_policy(nan_policy)
    gen = _prepare_side(genuine, genuine_weights, nan_policy, "genuínos")
    imp = _prepare_side(impostor, impostor_weights, nan_policy, "impostores")
    return _curve_from_sides(gen, imp)


def _curve_from_sides(gen: _Side, imp: _Side) -> _Curve:
    finite_thr = _merge_unique(_sorted_unique(gen.scores), _sorted_unique(imp.scores))
    thresholds = np.append(finite_thr, np.inf)
    # Massas com escore estritamente menor que cada limiar (em +inf: todas).
    g_below = gen.cum[np.searchsorted(gen.scores, thresholds, side="left")]
    i_below = imp.cum[np.searchsorted(imp.scores, thresholds, side="left")]
    with np.errstate(invalid="ignore", divide="ignore"):
        fnmr = (gen.nan_mass + g_below) / gen.total
        fmr = (imp.finite_mass - i_below) / imp.total
    return _Curve(thresholds, fmr, fnmr, i_below, gen, imp)


# --------------------------------------------------------------------------- #
# Núcleo compartilhado com o bootstrap (mesmas fórmulas => mesmos números)
# --------------------------------------------------------------------------- #
def _eer_from_points(fmr: np.ndarray, fnmr: np.ndarray) -> tuple[float, int, int]:
    """EER por interpolação a partir de pontos de operação ordenados por limiar.

    ``fmr`` não crescente e ``fnmr`` não decrescente. Devolve
    ``(eer, k, k1)``: os índices dos dois pontos que cercam o cruzamento
    (``k == k1`` quando não há interpolação a fazer; ``k == -1`` quando as
    curvas não se cruzam).
    """
    d = fnmr - fmr
    k = int(np.searchsorted(d, 0.0, side="right")) - 1
    if k < 0:
        # Sem cruzamento: FNMR > FMR já no menor limiar (caso degenerado).
        return float(fnmr[0]), -1, 0
    if k >= d.size - 1:
        return float(fmr[k]), k, k
    d0 = d[k]
    d1 = d[k + 1]
    if d0 == 0.0:
        return float(fmr[k]), k, k
    a = -d0 / (d1 - d0)
    value = fmr[k] + a * (fmr[k + 1] - fmr[k])
    return float(value), k, k + 1


def _fmr_limit(fmr_target: float, impostor_total: float) -> float:
    """Massa impostora aceita máxima para que FMR <= alvo (com tolerância)."""
    return fmr_target * impostor_total * (1.0 + FMR_REL_TOL)


def _first_index_at_fmr(consumed: np.ndarray, finite_mass: float, limit: float) -> int:
    """Primeiro ponto de operação (limiar crescente) com massa aceita <= limite.

    ``consumed`` = massa impostora finita com escore < limiar (não decrescente).
    A massa aceita é ``finite_mass - consumed``.
    """
    return int(np.searchsorted(consumed, finite_mass - limit, side="left"))


def _check_target(fmr_target: float) -> float:
    fmr_target = float(fmr_target)
    if not (0.0 <= fmr_target <= 1.0):
        raise ValueError(f"fmr_target deve estar em [0, 1] (recebido {fmr_target})")
    return fmr_target


# --------------------------------------------------------------------------- #
# API pública
# --------------------------------------------------------------------------- #
def error_rates(
    genuine: Any,
    impostor: Any,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> dict[str, np.ndarray]:
    """FMR e FNMR em todos os pontos de operação distintos.

    Devolve ``dict(thresholds, fmr, fnmr)``, vetores de mesmo tamanho em ordem
    crescente de limiar. ``thresholds`` contém cada valor distinto de escore e
    termina em ``+inf`` (FMR = 0, FNMR = 1).
    """
    curve = _build_curve(genuine, impostor, nan_policy, genuine_weights, impostor_weights)
    return {"thresholds": curve.thresholds, "fmr": curve.fmr, "fnmr": curve.fnmr}


def eer_details(
    genuine: Any,
    impostor: Any,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> dict[str, Any]:
    """EER com todos os detalhes do cruzamento.

    Chaves: ``eer``, ``threshold``, ``fmr_at_threshold``, ``fnmr_at_threshold``
    (ponto de operação real mais próximo do cruzamento), ``eer_low`` e
    ``eer_high`` (intervalo FVC), ``crossing`` (False no caso degenerado sem
    cruzamento) e contagens (``n_genuine``, ``n_impostor``,
    ``n_nan_genuine``, ``n_nan_impostor``).
    """
    curve = _build_curve(genuine, impostor, nan_policy, genuine_weights, impostor_weights)
    return _details_from_curve(curve)


def _details_from_curve(curve: _Curve) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_genuine": curve.gen.n_finite + curve.gen.n_nan,
        "n_impostor": curve.imp.n_finite + curve.imp.n_nan,
        "n_nan_genuine": curve.gen.n_nan,
        "n_nan_impostor": curve.imp.n_nan,
    }
    nan = float("nan")
    if not curve.valid:
        out.update(
            eer=nan, threshold=nan, fmr_at_threshold=nan, fnmr_at_threshold=nan,
            eer_low=nan, eer_high=nan, crossing=False,
        )
        return out
    fmr, fnmr = curve.fmr, curve.fnmr
    value, k, k1 = _eer_from_points(fmr, fnmr)
    if k < 0:
        j = 0
        low, high = float(fmr[0]), float(fnmr[0])
        crossing = False
    else:
        crossing = True
        if k1 == k:
            j = k
            low, high = sorted((float(fmr[k]), float(fnmr[k])))
        else:
            d0 = abs(fnmr[k] - fmr[k])
            d1 = abs(fnmr[k1] - fmr[k1])
            j = k if d0 <= d1 else k1
            if fmr[k] + fnmr[k] <= fmr[k1] + fnmr[k1]:
                low, high = float(fnmr[k]), float(fmr[k])
            else:
                low, high = float(fmr[k1]), float(fnmr[k1])
    out.update(
        eer=value,
        threshold=float(curve.thresholds[j]),
        fmr_at_threshold=float(fmr[j]),
        fnmr_at_threshold=float(fnmr[j]),
        eer_low=low,
        eer_high=high,
        crossing=crossing,
    )
    return out


def eer_with_threshold(
    genuine: Any,
    impostor: Any,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> tuple[float, float]:
    """Devolve ``(eer, limiar)``; ver a convenção no cabeçalho do módulo.

    ``eer`` está em [0, 1]. Devolve ``(nan, nan)`` se não houver genuínos ou
    impostores.
    """
    det = eer_details(
        genuine, impostor, nan_policy,
        genuine_weights=genuine_weights, impostor_weights=impostor_weights,
    )
    return det["eer"], det["threshold"]


def eer(
    genuine: Any,
    impostor: Any,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> float:
    """Equal Error Rate em [0, 1] (convenção no cabeçalho do módulo)."""
    return eer_with_threshold(
        genuine, impostor, nan_policy,
        genuine_weights=genuine_weights, impostor_weights=impostor_weights,
    )[0]


def threshold_at_fmr(
    genuine: Any,
    impostor: Any,
    fmr_target: float,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> dict[str, float]:
    """Ponto de operação conservador para uma FMR alvo.

    Devolve ``dict(threshold, fmr, fnmr)`` do MENOR limiar cujo FMR é
    ``<= fmr_target``. Pode ser ``+inf`` (rejeita tudo, FNMR = 1) quando nem o
    maior escore impostor satisfaz o alvo (ex.: alvo 0).

    O limiar é sempre um escore observado (ou ``+inf``): é o extremo superior
    do intervalo de limiares com o mesmo ponto de operação. O treino grava o
    extremo inferior (``irisauth.models.scoring.impostor_threshold_at_fmr``);
    ver "Duas convenções de limiar em FMR alvo" no cabeçalho do módulo.
    """
    fmr_target = _check_target(fmr_target)
    curve = _build_curve(genuine, impostor, nan_policy, genuine_weights, impostor_weights)
    return _point_at_fmr(curve, fmr_target)


def _point_at_fmr(curve: _Curve, fmr_target: float) -> dict[str, float]:
    if not curve.valid:
        nan = float("nan")
        return {"threshold": nan, "fmr": nan, "fnmr": nan}
    limit = _fmr_limit(fmr_target, curve.imp.total)
    j = _first_index_at_fmr(curve.consumed, curve.imp.finite_mass, limit)
    j = min(j, curve.thresholds.size - 1)
    return {
        "threshold": float(curve.thresholds[j]),
        "fmr": float(curve.fmr[j]),
        "fnmr": float(curve.fnmr[j]),
    }


def fnmr_at_fmr(
    genuine: Any,
    impostor: Any,
    fmr_target: float,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> float:
    """FNMR no menor limiar cujo FMR é ``<= fmr_target`` (limiar conservador)."""
    return threshold_at_fmr(
        genuine, impostor, fmr_target, nan_policy,
        genuine_weights=genuine_weights, impostor_weights=impostor_weights,
    )["fnmr"]


def _rate_below(side: _Side, threshold: Any) -> np.ndarray:
    thr = np.asarray(threshold, dtype=np.float64)
    if np.any(np.isnan(thr)):
        raise ValueError("limiar NaN")
    return side.cum[np.searchsorted(side.scores, thr, side="left")]


def fmr_at_threshold(
    impostor: Any,
    threshold: Any,
    nan_policy: str = "reject",
    *,
    weights: Any = None,
) -> Any:
    """FMR em um limiar (ou vetor de limiares): fração de impostores com ``score >= t``."""
    _check_policy(nan_policy)
    side = _prepare_side(impostor, weights, nan_policy, "impostores")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (side.finite_mass - _rate_below(side, threshold)) / side.total
    return float(out) if np.ndim(out) == 0 else out


def fnmr_at_threshold(
    genuine: Any,
    threshold: Any,
    nan_policy: str = "reject",
    *,
    weights: Any = None,
) -> Any:
    """FNMR em um limiar (ou vetor de limiares): fração de genuínos com ``score < t``."""
    _check_policy(nan_policy)
    side = _prepare_side(genuine, weights, nan_policy, "genuínos")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (side.nan_mass + _rate_below(side, threshold)) / side.total
    return float(out) if np.ndim(out) == 0 else out


def rates_at_threshold(
    genuine: Any,
    impostor: Any,
    threshold: Any,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> tuple[Any, Any]:
    """Devolve ``(fmr, fnmr)`` em um limiar fixo (ou vetor de limiares)."""
    return (
        fmr_at_threshold(impostor, threshold, nan_policy, weights=impostor_weights),
        fnmr_at_threshold(genuine, threshold, nan_policy, weights=genuine_weights),
    )


def _probit(p: np.ndarray, floor: float) -> np.ndarray:
    from scipy.special import ndtri

    return ndtri(np.clip(p, floor, 1.0 - floor))


def det_points(
    genuine: Any,
    impostor: Any,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
    max_points: int | None = None,
    floor: float = 1e-7,
) -> dict[str, np.ndarray]:
    """Pontos da curva DET (FMR x FNMR), em ordem crescente de limiar.

    Devolve ``dict(thresholds, fmr, fnmr)`` com os pontos de operação exatos.
    Com ``max_points`` a curva é dizimada para plotagem: mantém o primeiro e o
    último ponto e escolhe os demais a espaços aproximadamente iguais ao longo
    da curva em escala de desvio normal (probit, taxas limitadas a
    ``[floor, 1 - floor]``). Os pontos mantidos continuam sendo pontos de
    operação reais (não há interpolação).
    """
    curve = _build_curve(genuine, impostor, nan_policy, genuine_weights, impostor_weights)
    thr, fmr, fnmr = curve.thresholds, curve.fmr, curve.fnmr
    if max_points is not None and thr.size > max_points:
        if max_points < 2:
            raise ValueError("max_points deve ser >= 2")
        x = _probit(fmr, floor)
        y = _probit(fnmr, floor)
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        if arc[-1] > 0:
            targets = np.linspace(0.0, arc[-1], max_points)
            idx = np.searchsorted(arc, targets, side="left")
        else:
            idx = np.linspace(0, thr.size - 1, max_points).astype(np.int64)
        idx = np.unique(np.clip(np.concatenate([[0], idx, [thr.size - 1]]), 0, thr.size - 1))
        thr, fmr, fnmr = thr[idx], fmr[idx], fnmr[idx]
    return {"thresholds": thr, "fmr": fmr, "fnmr": fnmr}


def roc_points(
    genuine: Any,
    impostor: Any,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
    max_points: int | None = None,
    floor: float = 1e-7,
) -> dict[str, np.ndarray]:
    """Pontos da curva ROC (TMR = 1 - FNMR contra FMR), em ordem crescente de limiar.

    Devolve ``dict(thresholds, fmr, fnmr, tmr)``: os mesmos pontos de operação
    exatos de :func:`det_points` (mesma varredura e, com ``max_points``, a
    mesma dizimação para plotagem). O último ponto é o limiar ``+inf``
    (``FMR = TMR = 0``); o primeiro, o menor escore observado. Com a política
    ``"reject"`` e ``NaN`` a curva não chega a ``(1, 1)``; a AUC a fecha com um
    segmento de reta (ver o cabeçalho do módulo).
    """
    out = det_points(
        genuine, impostor, nan_policy,
        genuine_weights=genuine_weights, impostor_weights=impostor_weights,
        max_points=max_points, floor=floor,
    )
    out["tmr"] = 1.0 - out["fnmr"]
    return out


def roc_at_fmr(
    genuine: Any,
    impostor: Any,
    fmr_targets: Any,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> dict[str, np.ndarray]:
    """Pontos de operação conservadores em uma grade de FMR alvo (uma ordenação só).

    Para cada alvo, o MENOR limiar cujo FMR é ``<= alvo`` (a regra de
    :func:`threshold_at_fmr`). Devolve ``dict(fmr_target, threshold, fmr,
    fnmr, tmr)`` com vetores do tamanho da grade (``NaN`` se não houver
    genuínos ou impostores). Serve à média vertical de curvas ROC de vários
    folds: em cada FMR da grade, a TMR do ponto conservador de cada fold.
    """
    targets = np.atleast_1d(np.asarray(fmr_targets, dtype=np.float64))
    for target in targets:
        _check_target(float(target))
    curve = _build_curve(genuine, impostor, nan_policy, genuine_weights, impostor_weights)
    nan = np.full(targets.shape, np.nan)
    if not curve.valid:
        return {"fmr_target": targets, "threshold": nan, "fmr": nan.copy(), "fnmr": nan.copy(), "tmr": nan.copy()}
    limit = targets * curve.imp.total * (1.0 + FMR_REL_TOL)
    j = np.searchsorted(curve.consumed, curve.imp.finite_mass - limit, side="left")
    j = np.minimum(j, curve.thresholds.size - 1)
    fnmr = curve.fnmr[j]
    return {
        "fmr_target": targets,
        "threshold": curve.thresholds[j],
        "fmr": curve.fmr[j],
        "fnmr": fnmr,
        "tmr": 1.0 - fnmr,
    }


def _auc_from_sides(gen: _Side, imp: _Side) -> float:
    """AUC (Mann-Whitney, empates = 1/2) a partir dos dois lados já ordenados.

    Massa impostora abaixo de cada genuíno por busca binária: O((n_g + n_i) log n_i)
    e memória linear. Os ``NaN`` entram como ``-inf`` quando a política os mantém
    (``nan_mass > 0`` só em ``"reject"``).
    """
    if not (gen.total > 0 and imp.total > 0):
        return float("nan")
    weights = np.diff(gen.cum)  # peso de cada genuíno finito, na ordem crescente
    lo = np.searchsorted(imp.scores, gen.scores, side="left")
    hi = np.searchsorted(imp.scores, gen.scores, side="right")
    below = imp.cum[lo]
    tied = imp.cum[hi] - below
    finite = float(np.dot(weights, below + 0.5 * tied))
    numerator = finite + gen.finite_mass * imp.nan_mass + 0.5 * gen.nan_mass * imp.nan_mass
    return numerator / (gen.total * imp.total)


def auc(
    genuine: Any,
    impostor: Any,
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
) -> float:
    """Área exata sob a curva ROC, em [0, 1] (maior = melhor).

    É a estatística de Mann-Whitney ``P(genuíno > impostor) + P(empate) / 2``
    (ponderada pelos pesos, se informados), com as políticas de ``NaN`` do EER
    (ver "ROC e AUC" no cabeçalho do módulo). Implementação por ordenação, sem
    matriz quadrática. ``NaN`` se não houver genuínos ou impostores.
    """
    _check_policy(nan_policy)
    gen = _prepare_side(genuine, genuine_weights, nan_policy, "genuínos")
    imp = _prepare_side(impostor, impostor_weights, nan_policy, "impostores")
    return _auc_from_sides(gen, imp)


def auc_trapezoid(fmr: Any, tmr: Any) -> float:
    """Área sob uma ROC dada por pontos ``(FMR, TMR)``, pela regra do trapézio.

    Os pontos são ordenados por FMR (e TMR) crescente e a curva é fechada em
    ``(0, 0)`` e ``(1, 1)``. Aplicada aos pontos EXATOS de :func:`roc_points`
    (sem ``max_points``) dá o mesmo valor de :func:`auc`: os segmentos de reta
    entre pontos vizinhos são exatamente os empates contados como 1/2, e o
    segmento final até ``(1, 1)`` é o bloco dos ``NaN`` na política
    ``"reject"``. Serve de conferência; numa curva dizimada é uma aproximação.
    """
    x = np.asarray(fmr, dtype=np.float64).ravel()
    y = np.asarray(tmr, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError("fmr e tmr devem ter o mesmo tamanho")
    ok = np.isfinite(x) & np.isfinite(y)
    x = np.concatenate([[0.0], x[ok], [1.0]])
    y = np.concatenate([[0.0], y[ok], [1.0]])
    order = np.lexsort((y, x))
    x, y = x[order], y[order]
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def summarize_scores(
    genuine: Any,
    impostor: Any,
    fmr_targets: Any = (0.01, 0.001),
    nan_policy: str = "reject",
    *,
    genuine_weights: Any = None,
    impostor_weights: Any = None,
    include_auc: bool = False,
) -> dict[str, Any]:
    """Resumo pronto para tabela: EER, limiar e FNMR nas FMR alvo (uma ordenação só).

    Chaves: as de :func:`eer_details`, mais ``nan_policy`` e
    ``fnmr_at_fmr`` = lista de ``dict(fmr_target, threshold, fmr, fnmr)``. Com
    ``include_auc=True`` acrescenta ``auc`` (:func:`auc`, sobre a mesma
    ordenação); o padrão mantém o resumo como era para os chamadores antigos.
    """
    curve = _build_curve(genuine, impostor, nan_policy, genuine_weights, impostor_weights)
    out = _details_from_curve(curve)
    out["nan_policy"] = nan_policy
    if include_auc:
        out["auc"] = _auc_from_sides(curve.gen, curve.imp)
    points = []
    for target in fmr_targets:
        target = _check_target(target)
        point = _point_at_fmr(curve, target)
        points.append({"fmr_target": target, **point})
    out["fnmr_at_fmr"] = points
    return out
