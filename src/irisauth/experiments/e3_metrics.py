"""E3 (opcional): lógica de decisão e de métricas da detecção de íris sintéticas.

Só depende de numpy e de ``irisauth.metrics`` (nada de TensorFlow), para que
tudo aqui possa ser testado com escores fabricados.

Convenções (as mesmas de ``irisauth.metrics.pad``):

* o escore do detector é uma pontuação de GENUINIDADE: quanto maior, mais
  provável que a imagem seja genuína (*bona fide*). No E3 o escore é o logit da
  cabeça sigmoide (``p = 1 / (1 + exp(-escore))``); usa-se o logit, e não ``p``,
  porque ``p`` satura em 0 e 1 em float32 e criaria empates artificiais;
* decisão: genuína se ``escore >= limiar``; senão, ataque;
* ``APCER`` = fração dos ATAQUES aceitos como genuínos; ``BPCER`` = fração das
  GENUÍNAS rejeitadas como ataque (ISO/IEC 30107-3). Há uma única espécie de
  ataque (imagens do CASIA-Iris-Syn), logo o APCER "pior caso entre espécies"
  coincide com o APCER dessa espécie.

O que este módulo faz:

1. escolhe os limiares na VALIDAÇÃO (:func:`validation_thresholds`): o ponto de
   D-EER e um limiar por APCER alvo;
2. mede APCER/BPCER no TESTE com esses limiares fixos e dá intervalos de
   confiança por *bootstrap* de agrupamentos (:func:`fixed_threshold_rate`): a
   unidade reamostrada é o indivíduo (genuínas) ou a classe sintética (ataques),
   porque imagens do mesmo indivíduo/classe não são independentes;
3. mede as grandezas "de curva" no teste — D-EER e BPCER em APCER fixo — com o
   mesmo bootstrap (:func:`curve_metrics`);
4. monta a análise completa de um fold (:func:`analyze_fold`) e o resumo
   entre folds (:func:`aggregate_folds`).

Taxa com zero erros observados: o intervalo percentil do bootstrap degenera em
[0; 0]. Nesses casos :func:`zero_error_upper_bound` dá o limite superior exato
(Clopper-Pearson unilateral, a "regra de três") calculado sobre o número de
AGRUPAMENTOS, que é conservador para a taxa por imagem.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.metrics import biometric as bio
from irisauth.metrics import pad
from irisauth.metrics.bootstrap import Estimate, draw_multiplicities

__all__ = [
    "BONA_FIDE",
    "ATTACK",
    "EER_RULE",
    "PLACEMENTS",
    "apcer_rule_name",
    "bpcer_at_apcer_name",
    "sigmoid",
    "place_threshold",
    "validation_thresholds",
    "cluster_error_counts",
    "fixed_threshold_rate",
    "curve_metrics",
    "zero_error_upper_bound",
    "statistic_control",
    "analyze_fold",
    "aggregate_folds",
    "metric_rows",
]

BONA_FIDE = 1
ATTACK = 0
EER_RULE = "eer"
PLACEMENTS = ("midpoint", "conservative")


def apcer_rule_name(target: float) -> str:
    """Nome do limiar fixado na validação para um APCER alvo (``apcer_0.05``)."""
    return f"apcer_{float(target):g}"


def bpcer_at_apcer_name(target: float) -> str:
    """Nome da métrica de curva ``bpcer@apcer=<alvo>`` (0.1 -> BPCER10, 0.05 -> BPCER20, 0.01 -> BPCER100)."""
    return f"bpcer@apcer={float(target):g}"


def sigmoid(value: Any) -> Any:
    """Probabilidade de genuína correspondente a um logit (estável para valores grandes)."""
    z = np.asarray(value, dtype=np.float64)
    out = np.exp(-np.logaddexp(0.0, -z))  # 1 / (1 + exp(-z)) sem estouro
    return float(out) if out.ndim == 0 else out


def _finite(values: Any) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64).ravel()
    return v[np.isfinite(v)]


# --------------------------------------------------------------------------- #
# Limiares escolhidos na validação
# --------------------------------------------------------------------------- #
def place_threshold(observed: Any, conservative: float, placement: str = "midpoint") -> dict[str, Any]:
    """Posiciona um limiar dentro do intervalo de limiares equivalentes na validação.

    ``conservative`` é um ponto de operação observado (um escore da validação ou
    ``+inf``), como devolvem as funções de ``irisauth.metrics``. Seja ``lower``
    o maior escore observado estritamente abaixo dele: qualquer limiar em
    ``(lower, conservative]`` produz exatamente as mesmas decisões na validação.

    * ``"conservative"``: usa o próprio ponto observado (o maior limiar do
      intervalo; no teste é o que mais rejeita);
    * ``"midpoint"`` (padrão do E3): usa o ponto médio do intervalo. Quando as
      duas classes ficam totalmente separadas na validação, isso põe o limiar no
      meio da margem entre o maior escore de ataque e o menor escore genuíno, em
      vez de colá-lo no menor escore genuíno.

    Casos de borda: sem escore abaixo (``lower = -inf``, o limiar aceita tudo)
    mantém-se ``conservative``; com ``conservative = +inf`` (só rejeitando tudo
    se atinge o alvo) o ponto médio não existe e usa-se o menor número acima do
    maior escore observado, com ``degenerate = True``.

    Devolve ``dict(threshold, conservative, lower, placement, degenerate)``.
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"placement inválido: {placement!r} (use um de {PLACEMENTS})")
    conservative = float(conservative)
    if math.isnan(conservative):
        return {"threshold": float("nan"), "conservative": conservative, "lower": float("nan"),
                "placement": placement, "degenerate": True}
    scores = _finite(observed)
    below = scores[scores < conservative]
    lower = float(below.max()) if below.size else float("-inf")
    degenerate = False
    if placement == "conservative":
        threshold = conservative
        degenerate = math.isinf(conservative)
    elif math.isinf(conservative):
        degenerate = True
        threshold = float(np.nextafter(lower, np.inf)) if math.isfinite(lower) else conservative
    elif math.isinf(lower):
        threshold = conservative
    else:
        threshold = lower + (conservative - lower) / 2.0
        if not (lower < threshold <= conservative):  # escores vizinhos em ponto flutuante
            threshold = conservative
    return {"threshold": threshold, "conservative": conservative, "lower": lower,
            "placement": placement, "degenerate": degenerate}


def validation_thresholds(
    bona_fide: Any,
    attack: Any,
    apcer_targets: Sequence[float] = (0.1, 0.05, 0.01),
    nan_policy: str = "reject",
    placement: str = "midpoint",
) -> dict[str, dict[str, Any]]:
    """Limiares de decisão escolhidos SOMENTE com os escores de validação.

    Regras (chaves do dicionário devolvido):

    * ``"eer"``: ponto de D-EER da validação (APCER = BPCER), isto é, o ponto de
      operação observado mais próximo do cruzamento
      (``irisauth.metrics.biometric.eer_details``);
    * ``"apcer_<alvo>"``: menor limiar com APCER de validação ``<= alvo``
      (``irisauth.metrics.biometric.threshold_at_fmr``).

    Cada ponto observado é depois posicionado por :func:`place_threshold`.
    Cada entrada traz: ``threshold``, ``rule``, ``apcer_target`` (ou ``None``),
    ``conservative``, ``lower``, ``placement``, ``degenerate``, ``probability``
    (sigmoide do limiar), ``val_apcer`` e ``val_bpcer`` (taxas da validação no
    limiar final) e, para ``"eer"``, ``val_d_eer``.
    """
    bona = np.asarray(bona_fide, dtype=np.float64).ravel()
    att = np.asarray(attack, dtype=np.float64).ravel()
    if bona.size == 0 or att.size == 0:
        raise ValueError("a validação precisa de escores genuínos e de ataque para fixar os limiares")
    pooled = np.concatenate([bona, att])
    details = bio.eer_details(bona, att, nan_policy)
    points: list[tuple[str, float | None, float, dict]] = [
        (EER_RULE, None, float(details["threshold"]),
         {"val_d_eer": float(details["eer"]), "val_crossing": bool(details["crossing"])}),
    ]
    for target in apcer_targets:
        point = bio.threshold_at_fmr(bona, att, float(target), nan_policy)
        points.append((apcer_rule_name(target), float(target), float(point["threshold"]), {}))
    out: dict[str, dict[str, Any]] = {}
    for name, target, conservative, extra in points:
        if name in out:
            raise ValueError(f"regra de limiar repetida: {name}")
        placed = place_threshold(pooled, conservative, placement)
        threshold = placed["threshold"]
        entry = {"rule": name, "apcer_target": target, **placed, **extra}
        if math.isnan(threshold):
            entry.update(probability=float("nan"), val_apcer=float("nan"), val_bpcer=float("nan"))
        else:
            entry.update(
                probability=1.0 if math.isinf(threshold) else sigmoid(threshold),
                val_apcer=float(pad.apcer(att, threshold, nan_policy)),
                val_bpcer=float(pad.bpcer(bona, threshold, nan_policy)),
            )
        out[name] = entry
    return out


# --------------------------------------------------------------------------- #
# Taxas em limiar fixo, com bootstrap de agrupamentos
# --------------------------------------------------------------------------- #
def _cluster_index(clusters: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(clusters).ravel()
    if labels.shape[0] != n:
        raise ValueError(f"clusters com {labels.shape[0]} entradas para {n} escores")
    names, index = np.unique(labels.astype(str), return_inverse=True)
    return names, index.astype(np.int64)


def cluster_error_counts(
    scores: Any, clusters: Any, threshold: float, kind: str, nan_policy: str = "reject"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contagens por agrupamento de apresentações e de erros em um limiar fixo.

    ``kind="bpcer"``: escores de GENUÍNAS; erro = rejeitada (``score < limiar``).
    ``kind="apcer"``: escores de ATAQUE; erro = aceito (``score >= limiar``).
    ``NaN`` com ``nan_policy="reject"`` é tratado como rejeição (erro para
    genuínas, acerto para ataques); com ``"omit"`` a apresentação sai da conta.

    Devolve ``(nomes dos agrupamentos, n por agrupamento, erros por agrupamento)``.
    """
    if kind not in ("apcer", "bpcer"):
        raise ValueError(f"kind inválido: {kind!r} (use 'apcer' ou 'bpcer')")
    if nan_policy not in bio.NAN_POLICIES:
        raise ValueError(f"nan_policy inválida: {nan_policy!r}")
    s = np.asarray(scores, dtype=np.float64).ravel()
    names, index = _cluster_index(clusters, s.size)
    threshold = float(threshold)
    if math.isnan(threshold):
        raise ValueError("limiar NaN")
    nan = np.isnan(s)
    counted = ~nan if nan_policy == "omit" else np.ones(s.size, dtype=bool)
    with np.errstate(invalid="ignore"):
        error = (s >= threshold) if kind == "apcer" else ((s < threshold) | nan)
    error &= counted
    n = np.bincount(index, weights=counted.astype(np.float64), minlength=names.size)
    errors = np.bincount(index, weights=error.astype(np.float64), minlength=names.size)
    return names, n, errors


def zero_error_upper_bound(n_units: int, confidence: float = 0.95) -> float:
    """Limite superior unilateral exato de uma proporção com ZERO erros em ``n_units`` unidades.

    ``1 - (1 - confiança)^(1/n)`` (Clopper-Pearson; aproximadamente ``3/n`` para
    95%, a "regra de três"). Vale para unidades independentes: no E3 use o
    número de agrupamentos (indivíduos ou classes sintéticas), não o de imagens.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence deve estar em (0, 1)")
    if n_units < 1:
        return float("nan")
    return float(1.0 - (1.0 - confidence) ** (1.0 / n_units))


def _estimate_dict(est: Estimate, **extra: Any) -> dict[str, Any]:
    out = est.to_dict()
    out.update(extra)
    return out


def fixed_threshold_rate(
    scores: Any,
    clusters: Any,
    threshold: float,
    kind: str,
    *,
    n_boot: int = 1000,
    seed: Any = 0,
    ci_level: float = 0.95,
    nan_policy: str = "reject",
) -> dict[str, Any]:
    """APCER ou BPCER em um limiar fixo, com IC percentil por bootstrap de agrupamentos.

    Cada réplica sorteia, com reposição, tantos agrupamentos quantos existem e
    recalcula a taxa (soma dos erros / soma das apresentações dos agrupamentos
    sorteados). A estimativa pontual é a taxa nos dados originais e coincide com
    ``irisauth.metrics.pad.apcer`` / ``bpcer``.

    Devolve o dicionário de ``Estimate`` acrescido de ``metric``, ``threshold``,
    ``n_images``, ``n_clusters``, ``n_errors`` e ``zero_error_upper_bound``
    (``None`` quando há erros observados).
    """
    names, n, errors = cluster_error_counts(scores, clusters, threshold, kind, nan_policy)
    total = float(n.sum())
    point = float(errors.sum() / total) if total > 0 else float("nan")
    if names.size >= 1 and total > 0:
        multiplicities = draw_multiplicities(int(names.size), int(n_boot), seed).astype(np.float64)
        with np.errstate(all="ignore"):
            numerator = (multiplicities * errors[None, :]).sum(axis=1)
            denominator = (multiplicities * n[None, :]).sum(axis=1)
            samples = np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1.0), np.nan)
    else:
        samples = np.full(int(n_boot), np.nan)
    est = Estimate.from_samples(kind, point, samples, ci_level)
    n_errors = int(round(float(errors.sum())))
    return _estimate_dict(
        est,
        metric=kind,
        threshold=float(threshold),
        n_images=int(round(total)),
        n_clusters=int(names.size),
        n_errors=n_errors,
        zero_error_upper_bound=(
            zero_error_upper_bound(int(names.size), ci_level) if n_errors == 0 and total > 0 else None
        ),
    )


def curve_metrics(
    bona_fide: Any,
    bona_fide_clusters: Any,
    attack: Any,
    attack_clusters: Any,
    apcer_targets: Sequence[float] = (0.1, 0.05, 0.01),
    *,
    n_boot: int = 1000,
    seed: Any = 0,
    ci_level: float = 0.95,
    nan_policy: str = "reject",
) -> dict[str, dict[str, Any]]:
    """D-EER e BPCER em APCER fixo calculados NO PRÓPRIO conjunto (limiar a posteriori).

    São as grandezas usuais de comparação entre detectores (BPCER10, BPCER20,
    BPCER100...), mas o limiar de cada uma é determinado no próprio conjunto
    avaliado; não são o desempenho de um limiar fixado de antemão (para isso,
    use :func:`fixed_threshold_rate` com os limiares da validação).

    Bootstrap: indivíduos (genuínas) e classes sintéticas (ataques) são
    reamostrados de forma independente; em cada réplica toda a curva é
    recalculada com os escores ponderados pelas multiplicidades.

    Devolve ``{"d_eer": ..., "bpcer@apcer=<alvo>": ...}``; cada valor é o
    dicionário de ``Estimate`` mais ``metric`` e as contagens.
    """
    bona = np.asarray(bona_fide, dtype=np.float64).ravel()
    att = np.asarray(attack, dtype=np.float64).ravel()
    targets = [float(t) for t in apcer_targets]
    names = ["d_eer"] + [bpcer_at_apcer_name(t) for t in targets]
    if len(set(names)) != len(names):
        raise ValueError(f"alvos de APCER repetidos: {targets}")
    bona_names, bona_index = _cluster_index(bona_fide_clusters, bona.size)
    att_names, att_index = _cluster_index(attack_clusters, att.size)

    def evaluate(bona_weights=None, att_weights=None) -> list[float]:
        summary = bio.summarize_scores(
            bona, att, targets, nan_policy, genuine_weights=bona_weights, impostor_weights=att_weights
        )
        return [float(summary["eer"])] + [float(p["fnmr"]) for p in summary["fnmr_at_fmr"]]

    counts = {
        "n_bona_fide": int(bona.size), "n_attack": int(att.size),
        "n_bona_fide_clusters": int(bona_names.size), "n_attack_clusters": int(att_names.size),
    }
    samples = np.full((int(n_boot), len(names)), np.nan)
    if bona.size and att.size:
        point = evaluate()
        sequence = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        seeds = sequence.spawn(2)
        m_bona = draw_multiplicities(int(bona_names.size), int(n_boot), np.random.default_rng(seeds[0]))
        m_att = draw_multiplicities(int(att_names.size), int(n_boot), np.random.default_rng(seeds[1]))
        for r in range(int(n_boot)):
            samples[r] = evaluate(m_bona[r, bona_index], m_att[r, att_index])
    else:
        point = [float("nan")] * len(names)
    out = {}
    for j, name in enumerate(names):
        est = Estimate.from_samples(name, point[j], samples[:, j], ci_level)
        out[name] = _estimate_dict(est, metric=name, **counts)
    for target, name in zip(targets, names[1:]):
        out[name]["apcer_target"] = target
    return out


# --------------------------------------------------------------------------- #
# Controle de artefatos: estatísticas triviais da imagem como "detector"
# --------------------------------------------------------------------------- #
def statistic_control(
    val_bona: Any, val_attack: Any, test_bona: Any, test_attack: Any, nan_policy: str = "reject"
) -> dict[str, Any]:
    """D-EER de UMA estatística trivial da imagem (brilho médio, nitidez, bytes do JPEG...) usada como escore.

    A orientação (se valores altos indicam genuína ou ataque) é escolhida na
    validação e mantida no teste. Um D-EER baixo aqui significa que as duas bases
    se separam por uma propriedade que nada tem a ver com "ser sintética", e a
    CNN pode estar usando exatamente esse atalho.
    """
    vb, va = np.asarray(val_bona, dtype=np.float64), np.asarray(val_attack, dtype=np.float64)
    tb, ta = np.asarray(test_bona, dtype=np.float64), np.asarray(test_attack, dtype=np.float64)
    direct = float(bio.eer(vb, va, nan_policy))
    inverted = float(bio.eer(-vb, -va, nan_policy))
    orientation = 1 if direct <= inverted else -1
    return {
        "orientation": orientation,
        "higher_means": "bona_fide" if orientation == 1 else "attack",
        "val_d_eer": min(direct, inverted),
        "test_d_eer": float(bio.eer(orientation * tb, orientation * ta, nan_policy)),
        "test_median_bona_fide": float(np.nanmedian(tb)) if tb.size else float("nan"),
        "test_median_attack": float(np.nanmedian(ta)) if ta.size else float("nan"),
    }


# --------------------------------------------------------------------------- #
# Análise de um fold
# --------------------------------------------------------------------------- #
def _subset(scores: Mapping[str, Any], part: str, label: int | None = None) -> np.ndarray:
    mask = np.asarray(scores["part"]).astype(str) == part
    if label is not None:
        mask &= np.asarray(scores["label"]).astype(np.int64) == label
    return mask


def _count(scores: Mapping[str, Any], mask: np.ndarray) -> dict[str, int]:
    clusters = np.asarray(scores["cluster"]).astype(str)[mask]
    return {"images": int(mask.sum()), "clusters": int(np.unique(clusters).size)}


def _bootstrap_seed(base: int, fold_seed: int, *tags: str) -> np.random.SeedSequence:
    """Semente do bootstrap própria de cada (fold, grandeza), para que as réplicas não se repitam.

    A palavra do fold é a SEMENTE do fold (``protocol.fold_seeds[fold]``), nunca o índice do fold.
    """
    words = [int(base), int(fold_seed)]
    for tag in tags:
        words.extend(int(b) for b in str(tag).encode("utf-8"))
    return np.random.SeedSequence(words)


def analyze_fold(
    scores: Mapping[str, Any],
    fold: int,
    fold_seed: int,
    *,
    apcer_targets: Sequence[float] = (0.1, 0.05, 0.01),
    primary_rule: str = EER_RULE,
    placement: str = "midpoint",
    n_boot: int = 1000,
    ci_level: float = 0.95,
    bootstrap_seed: int = 0,
    nan_policy: str = "reject",
) -> dict[str, Any]:
    """Análise completa de um fold (a repetição) a partir dos escores gravados.

    ``fold`` é o índice do fold (só identifica a análise); ``fold_seed`` é a semente do fold
    (``irisauth.data.layout.fold_seed``), usada nas reamostragens do bootstrap.

    ``scores`` é um mapeamento com vetores alinhados: ``score`` (logit),
    ``label`` (1 genuína, 0 ataque), ``part`` (``"val"``, ``"test"`` ou
    ``"gen:<dataset>"`` para as genuínas de outro sensor) e ``cluster``
    (indivíduo ou classe sintética). Vetores opcionais ``stat_<nome>`` (uma
    estatística trivial por imagem) alimentam o controle de artefatos.

    Passos: limiares na validação -> APCER/BPCER no teste em cada limiar ->
    BPCER nas genuínas de outro sensor em cada limiar -> grandezas de curva no
    teste. Nada do teste entra na escolha dos limiares.
    """
    score = np.asarray(scores["score"], dtype=np.float64).ravel()
    cluster = np.asarray(scores["cluster"]).astype(str).ravel()
    parts = np.asarray(scores["part"]).astype(str).ravel()
    val_b, val_a = _subset(scores, "val", BONA_FIDE), _subset(scores, "val", ATTACK)
    test_b, test_a = _subset(scores, "test", BONA_FIDE), _subset(scores, "test", ATTACK)
    for name, mask in (("genuínas de validação", val_b), ("ataques de validação", val_a),
                       ("genuínas de teste", test_b), ("ataques de teste", test_a)):
        if not mask.any():
            raise ValueError(f"E3 (fold {fold}): não há escores de {name}")
    overlap = (set(cluster[val_b | val_a]) & set(cluster[test_b | test_a]))
    if overlap:
        raise ValueError(
            f"E3 (fold {fold}): {len(overlap)} agrupamentos aparecem na validação E no teste "
            f"(ex.: {sorted(overlap)[0]}); as partições deveriam ser disjuntas"
        )

    thresholds = validation_thresholds(score[val_b], score[val_a], apcer_targets, nan_policy, placement)
    if primary_rule not in thresholds:
        raise ValueError(f"e3.primary_threshold={primary_rule!r} não está entre as regras {sorted(thresholds)}")
    common = {"n_boot": int(n_boot), "ci_level": float(ci_level), "nan_policy": nan_policy}

    gen_parts = sorted(p for p in np.unique(parts) if p.startswith("gen:"))
    test_points: dict[str, Any] = {}
    generalization: dict[str, Any] = {
        p.split(":", 1)[1]: {"counts": _count(scores, parts == p), "operating_points": {}} for p in gen_parts
    }
    for name, entry in thresholds.items():
        threshold = entry["threshold"]
        if math.isnan(threshold):
            continue
        test_points[name] = {
            "threshold": threshold,
            "apcer": fixed_threshold_rate(
                score[test_a], cluster[test_a], threshold, "apcer",
                seed=_bootstrap_seed(bootstrap_seed, fold_seed, "test", name, "apcer"), **common),
            "bpcer": fixed_threshold_rate(
                score[test_b], cluster[test_b], threshold, "bpcer",
                seed=_bootstrap_seed(bootstrap_seed, fold_seed, "test", name, "bpcer"), **common),
        }
        for p in gen_parts:
            mask = parts == p
            generalization[p.split(":", 1)[1]]["operating_points"][name] = {
                "threshold": threshold,
                "bpcer": fixed_threshold_rate(
                    score[mask], cluster[mask], threshold, "bpcer",
                    seed=_bootstrap_seed(bootstrap_seed, fold_seed, p, name, "bpcer"), **common),
            }

    curve = curve_metrics(
        score[test_b], cluster[test_b], score[test_a], cluster[test_a], apcer_targets,
        seed=_bootstrap_seed(bootstrap_seed, fold_seed, "test", "curve"), **common)

    controls = {}
    for key in sorted(k for k in scores if str(k).startswith("stat_")):
        values = np.asarray(scores[key], dtype=np.float64).ravel()
        controls[str(key)[len("stat_"):]] = statistic_control(
            values[val_b], values[val_a], values[test_b], values[test_a], nan_policy)

    return {
        "fold": int(fold),
        "fold_seed": int(fold_seed),
        "primary_rule": primary_rule,
        "placement": placement,
        "apcer_targets": [float(t) for t in apcer_targets],
        "nan_policy": nan_policy,
        "bootstrap": {"n_boot": int(n_boot), "ci_level": float(ci_level), "seed": int(bootstrap_seed),
                      "unit": "indivíduo (genuínas) / classe sintética (ataques)"},
        "counts": {
            "val": {"bona_fide": _count(scores, val_b), "attack": _count(scores, val_a)},
            "test": {"bona_fide": _count(scores, test_b), "attack": _count(scores, test_a)},
        },
        "thresholds": thresholds,
        "test": {"operating_points": test_points, "curve": curve},
        "generalization": generalization,
        "controls": controls,
    }


# --------------------------------------------------------------------------- #
# Tabelas longas e resumo entre folds
# --------------------------------------------------------------------------- #
ROW_COLUMNS = [
    "fold", "scope", "threshold_rule", "threshold", "metric", "estimate", "ci_low", "ci_high",
    "ci_level", "n_images", "n_clusters", "n_errors", "zero_error_upper_bound",
]


def _row(fold: int, scope: str, rule: str, threshold: Any, est: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "fold": int(fold), "scope": scope, "threshold_rule": rule, "threshold": threshold,
        "metric": est["metric"], "estimate": est["estimate"], "ci_low": est["ci_low"],
        "ci_high": est["ci_high"], "ci_level": est["ci_level"],
        "n_images": est.get("n_images", est.get("n_bona_fide", 0) + est.get("n_attack", 0)),
        "n_clusters": est.get("n_clusters", est.get("n_bona_fide_clusters", 0) + est.get("n_attack_clusters", 0)),
        "n_errors": est.get("n_errors"),
        "zero_error_upper_bound": est.get("zero_error_upper_bound"),
    }


def metric_rows(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Achata a análise de um fold em linhas (formato longo; colunas em ``ROW_COLUMNS``).

    ``scope``: ``val`` (taxas da validação no limiar escolhido, sem IC),
    ``test`` ou ``gen:<dataset>``. ``threshold_rule``: regra do limiar fixado na
    validação, ou ``"a_posteriori"`` para as grandezas de curva do teste.
    """
    fold = int(analysis["fold"])
    rows: list[dict[str, Any]] = []
    nan = float("nan")
    for rule, entry in analysis["thresholds"].items():
        for metric, key in (("apcer", "val_apcer"), ("bpcer", "val_bpcer")):
            rows.append({
                "fold": fold, "scope": "val", "threshold_rule": rule, "threshold": entry["threshold"],
                "metric": metric, "estimate": entry[key], "ci_low": nan, "ci_high": nan, "ci_level": nan,
                "n_images": analysis["counts"]["val"]["attack" if metric == "apcer" else "bona_fide"]["images"],
                "n_clusters": analysis["counts"]["val"]["attack" if metric == "apcer" else "bona_fide"]["clusters"],
                "n_errors": None, "zero_error_upper_bound": None,
            })
    for rule, point in analysis["test"]["operating_points"].items():
        rows.append(_row(fold, "test", rule, point["threshold"], point["apcer"]))
        rows.append(_row(fold, "test", rule, point["threshold"], point["bpcer"]))
    for name, est in analysis["test"]["curve"].items():
        rows.append(_row(fold, "test", "a_posteriori", nan, est))
    for dataset, block in analysis["generalization"].items():
        for rule, point in block["operating_points"].items():
            rows.append(_row(fold, f"gen:{dataset}", rule, point["threshold"], point["bpcer"]))
    return rows


def aggregate_folds(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Resumo descritivo entre folds: média, desvio padrão (ddof=1), mínimo e máximo por grandeza.

    Os testes dos folds são disjuntos (cada indivíduo e cada classe sintética é teste em um só
    fold), mas os treinos compartilham a maior parte dos indivíduos e das classes: os folds NÃO são
    réplicas independentes, e o desvio padrão entre folds descreve a variação entre repetições,
    não é um erro padrão. ``n_folds_used`` é o número de folds com valor finito.
    """
    from irisauth.metrics.stats import summarize

    groups: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        key = (str(row["scope"]), str(row["threshold_rule"]), str(row["metric"]))
        value = row["estimate"]
        groups.setdefault(key, []).append(float("nan") if value is None else float(value))
    out = []
    for (scope, rule, metric), values in groups.items():
        stats = summarize(values)
        out.append({
            "scope": scope, "threshold_rule": rule, "metric": metric, "n_folds_used": stats["n"],
            "mean": stats["mean"], "std": stats["std"], "min": stats["min"], "max": stats["max"],
        })
    return out
