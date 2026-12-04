"""Métricas de detecção (definições de APCER e BPCER da ISO/IEC 30107-3) para o E3 opcional.

Escopo (esclarecimento de 19/11/2026; revisão de 19/11/2026, PAD-11): no E3, o
"ataque" é uma imagem sintética (CASIA-Iris-Syn) entregue em arquivo digital ao
detector, e não uma apresentação a um sensor. Da norma se usam só as definições
de APCER e BPCER; o E3 não é uma avaliação de detecção de ataque de
apresentação (PAD) nem de vivacidade segundo a ISO/IEC 30107-3. Na leitura do
E3, APCER é a taxa de sintéticas aceitas como genuínas, e BPCER, a taxa de
genuínas rejeitadas. Os nomes de funções e campos com "apresentação", "pad" ou
"bona fide" seguem o vocabulário da norma e não mudam o escopo.

Convenção de escore (coerente com o resto do projeto): o escore do detector é
uma "pontuação de genuinidade" — quanto MAIOR, mais provável que a
apresentação seja genuína (*bona fide*). Regra: classifica como genuína se
``score >= limiar``; caso contrário, como ataque.

* ``APCER(t)`` = fração das apresentações de ATAQUE classificadas como
  genuínas (``score >= t``). A norma pede o APCER por espécie de instrumento
  de ataque (PAI) e, como resumo, o pior caso (máximo entre as espécies).
* ``BPCER(t)`` = fração das apresentações GENUÍNAS classificadas como ataque
  (``score < t``).

``NaN`` (o detector não produziu escore): com ``nan_policy="reject"`` a
apresentação é tratada como ataque (uma genuína ``NaN`` conta como erro de
BPCER; um ataque ``NaN`` não conta como erro de APCER); com ``"omit"`` é
descartada. A norma também define taxas de não resposta (APNRR/BPNRR), que
aqui correspondem às frações de ``NaN`` devolvidas em ``attack_nan_rate`` e
``bona_fide_nan_rate``.

No E3 há uma única espécie de ataque (íris sintéticas do CASIA-Iris-Syn);
``attack_species`` é opcional.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from irisauth.metrics import biometric as _bio

__all__ = ["apcer", "bpcer", "apcer_bpcer", "bpcer_at_apcer", "detection_eer"]


def _nan_rate(scores: Any) -> float:
    s = np.asarray(scores, dtype=np.float64).ravel()
    return float(np.isnan(s).mean()) if s.size else float("nan")


def _by_species(attack: Any, attack_species: Any) -> dict[str, np.ndarray]:
    attack = np.asarray(attack, dtype=np.float64).ravel()
    if attack_species is None:
        return {"all": attack}
    species = np.asarray(attack_species).ravel()
    if species.shape != attack.shape:
        raise ValueError("attack_species deve ter o mesmo tamanho dos escores de ataque")
    return {str(name): attack[species == name] for name in np.unique(species)}


def apcer(
    attack: Any,
    threshold: float,
    nan_policy: str = "reject",
    *,
    attack_species: Any = None,
) -> Any:
    """APCER em um limiar.

    Sem ``attack_species`` devolve um float. Com ``attack_species`` (rótulo da
    espécie de cada apresentação de ataque) devolve
    ``dict(by_species={espécie: apcer}, max=pior caso)``.
    """
    groups = _by_species(attack, attack_species)
    rates = {
        name: _bio.fmr_at_threshold(scores, threshold, nan_policy) for name, scores in groups.items()
    }
    if attack_species is None:
        return rates["all"]
    return {"by_species": rates, "max": float(np.nanmax(list(rates.values())))}


def bpcer(bona_fide: Any, threshold: float, nan_policy: str = "reject") -> float:
    """BPCER em um limiar."""
    return _bio.fnmr_at_threshold(bona_fide, threshold, nan_policy)


def apcer_bpcer(
    bona_fide: Any,
    attack: Any,
    threshold: float,
    nan_policy: str = "reject",
    *,
    attack_species: Any = None,
) -> dict[str, Any]:
    """APCER (pior caso entre espécies), BPCER e ACER em um limiar fixo.

    ``acer`` = média de APCER e BPCER; é devolvido por ser comum na
    literatura, mas foi retirado da ISO/IEC 30107-3:2023 (afirmação não
    conferida no texto da norma; a conferir, segundo a revisão de 19/11/2026):
    reporte sempre APCER e BPCER separadamente.
    """
    groups = _by_species(attack, attack_species)
    by_species = {
        name: _bio.fmr_at_threshold(scores, threshold, nan_policy) for name, scores in groups.items()
    }
    worst = float(np.nanmax(list(by_species.values())))
    b = bpcer(bona_fide, threshold, nan_policy)
    return {
        "threshold": float(threshold),
        "apcer": worst,
        "apcer_by_species": by_species,
        "bpcer": b,
        "acer": (worst + b) / 2.0,
        "n_bona_fide": int(np.size(bona_fide)),
        "n_attack": int(np.size(attack)),
        "bona_fide_nan_rate": _nan_rate(bona_fide),
        "attack_nan_rate": _nan_rate(attack),
        "nan_policy": nan_policy,
    }


def bpcer_at_apcer(
    bona_fide: Any,
    attack: Any,
    apcer_target: float,
    nan_policy: str = "reject",
    *,
    attack_species: Any = None,
) -> dict[str, Any]:
    """BPCER no menor limiar em que o APCER de TODAS as espécies é ``<= apcer_target``.

    Limiar conservador (o APCER nunca excede o alvo). Alvos usuais:
    0,10 (BPCER10), 0,05 (BPCER20) e 0,01 (BPCER100). Devolve
    ``dict(apcer_target, threshold, apcer, apcer_by_species, bpcer)``; o
    limiar pode ser ``+inf`` (rejeita tudo, BPCER = 1) se o alvo for
    inatingível.
    """
    apcer_target = _bio._check_target(apcer_target)
    _bio._check_policy(nan_policy)
    groups = _by_species(attack, attack_species)
    bona = np.asarray(bona_fide, dtype=np.float64).ravel()
    thresholds = [
        _bio.threshold_at_fmr(bona, scores, apcer_target, nan_policy)["threshold"]
        for scores in groups.values()
    ]
    threshold = float(np.max(thresholds))
    by_species = {
        name: _bio.fmr_at_threshold(scores, threshold, nan_policy) for name, scores in groups.items()
    }
    return {
        "apcer_target": apcer_target,
        "threshold": threshold,
        "apcer": float(np.nanmax(list(by_species.values()))),
        "apcer_by_species": by_species,
        "bpcer": bpcer(bona, threshold, nan_policy),
    }


def detection_eer(bona_fide: Any, attack: Any, nan_policy: str = "reject") -> tuple[float, float]:
    """D-EER (EER de detecção): ponto em que APCER = BPCER (todas as espécies juntas). Devolve ``(d_eer, limiar)``.

    O termo D-EER é usado aqui como definido nesta linha; não foi conferido se a ISO/IEC 30107-3 o define.
    """
    return _bio.eer_with_threshold(bona_fide, attack, nan_policy)
