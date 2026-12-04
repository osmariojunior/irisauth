"""Testes de irisauth.metrics.pad (APCER/BPCER, ISO/IEC 30107-3)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from irisauth.metrics import pad


def test_apcer_bpcer_at_threshold():
    bona_fide = [0.9, 0.8, 0.6, 0.4]
    attack = [0.1, 0.3, 0.5, 0.7, 0.5]
    out = pad.apcer_bpcer(bona_fide, attack, 0.5)
    assert out["apcer"] == pytest.approx(3 / 5)  # escore == limiar conta como genuíno
    assert out["bpcer"] == pytest.approx(1 / 4)
    assert out["acer"] == pytest.approx((3 / 5 + 1 / 4) / 2)
    assert out["apcer_by_species"] == {"all": pytest.approx(3 / 5)}
    assert pad.apcer(attack, 0.5) == pytest.approx(3 / 5)
    assert pad.bpcer(bona_fide, 0.5) == pytest.approx(1 / 4)
    assert pad.apcer(attack, 0.71) == 0.0 and pad.bpcer(bona_fide, 0.95) == 1.0


def test_apcer_worst_case_over_species():
    attack = np.array([0.1, 0.2, 0.9, 0.8, 0.7, 0.2])
    species = np.array(["syn", "syn", "print", "print", "print", "syn"])
    out = pad.apcer(attack, 0.5, attack_species=species)
    assert out["by_species"] == {"print": 1.0, "syn": 0.0} and out["max"] == 1.0
    full = pad.apcer_bpcer([0.9, 0.6], attack, 0.5, attack_species=species)
    assert full["apcer"] == 1.0  # pior espécie, não a média (0,5)
    with pytest.raises(ValueError):
        pad.apcer(attack, 0.5, attack_species=species[:-1])


def test_bpcer_at_apcer_is_conservative():
    rng = np.random.default_rng(0)
    bona_fide = rng.normal(2.0, 1.0, 2000)
    attack = rng.normal(0.0, 1.0, 1000)
    for target in (0.10, 0.05, 0.01):
        out = pad.bpcer_at_apcer(bona_fide, attack, target)
        assert out["apcer"] <= target
        assert out["apcer"] == pytest.approx(math.floor(target * 1000 + 1e-9) / 1000)
        assert out["bpcer"] == pytest.approx(np.mean(bona_fide < out["threshold"]))
    assert pad.bpcer_at_apcer(bona_fide, attack, 0.01)["bpcer"] > pad.bpcer_at_apcer(
        bona_fide, attack, 0.10
    )["bpcer"]
    species = np.where(np.arange(1000) % 2 == 0, "a", "b")
    attack_shifted = attack + np.where(species == "b", 1.0, 0.0)  # espécie "b" é mais difícil
    out = pad.bpcer_at_apcer(bona_fide, attack_shifted, 0.05, attack_species=species)
    assert max(out["apcer_by_species"].values()) <= 0.05
    assert out["apcer_by_species"]["b"] == pytest.approx(0.05)
    assert out["apcer_by_species"]["a"] < 0.05
    assert out["bpcer"] > pad.bpcer_at_apcer(bona_fide, attack_shifted, 0.05)["bpcer"]


def test_nan_policy_and_detection_eer():
    bona_fide = [0.9, np.nan, 0.8, 0.7]
    attack = [0.1, np.nan, 0.2, 0.3]
    out = pad.apcer_bpcer(bona_fide, attack, 0.5)
    assert out["bpcer"] == 0.25 and out["apcer"] == 0.0  # NaN é tratado como ataque
    assert out["bona_fide_nan_rate"] == 0.25 and out["attack_nan_rate"] == 0.25
    assert pad.apcer_bpcer(bona_fide, attack, 0.5, "omit")["bpcer"] == 0.0
    d_eer, threshold = pad.detection_eer([0.9, 0.8, 0.7], [0.1, 0.2, 0.3])
    assert d_eer == 0.0 and threshold == 0.7
    same = np.linspace(0, 1, 51)
    assert pad.detection_eer(same, same)[0] == pytest.approx(0.5)
    unreachable = pad.bpcer_at_apcer([0.5, 0.6], [0.9, 0.9], 0.0)
    assert unreachable["bpcer"] == 1.0 and math.isinf(unreachable["threshold"])
