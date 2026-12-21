"""Escores e limiares de validação do sistema B (open-iris), compartilhados entre blocos complementares.

Seção 5.1, regra 1, do plano (``docs/registros/plano_analises_complementares_20261119.md``): os escores e
os limiares de validação de B são calculados uma vez, pelo bloco C03 (``e1_alcance``), com o casador do
projeto sobre ``codes.npz`` e a regra de ``irisauth.models.train.decision_thresholds``. O bloco C07
(``e1_construto``) importa este módulo e roda depois de C03; o controle 8 de C07 confere a igualdade com
a saída de C03. A definição é a da definição 9 da especificação de C03
(``docs/registros/plano_analises_complementares_20261119/C03_e1_alcance.md``).

Interface (tudo puro, salvo :func:`calcular_escores`, que lê ``codes.npz`` e o conjunto de pares, e
:func:`gravar_artefato`/:func:`comparar_com_artefato`, que tocam um arquivo):

* :func:`calcular_escores` — ``irisauth.baseline.score.compute_scores(cfg, "thousand_val_fold{k}")``: os
  mesmos ``codes.npz``, o mesmo casador e a mesma ordem do teste (``idx_a`` é a sonda, ``idx_b`` a galeria).
* :func:`meta_do_artefato`, :func:`comparar_com_artefato` e :func:`gravar_artefato` — o artefato
  ``scores_openiris_thousand_val_fold{k}.npz`` (``score`` float32, ``system``, ``pairset`` e o ``meta`` de
  ``compute_scores`` acrescido de ``fold`` e ``rotulo``), gravado por ``irisauth.baseline.score.save_scores``
  e nunca sobrescrito: se já existir, o vetor recalculado tem de ser idêntico a ele, com os mesmos
  ``codes_sha256``, ``matcher`` e ``pairs_sha256`` (controle C20 de C03).
* :func:`limiares` — para cada política ``π`` (``reject`` ou ``omit``):

  - ``eer`` = ``biometric.eer_with_threshold(gen_val, imp_val, nan_policy=π)[1]``;
  - ``fmr_<alvo>`` = ``scoring.impostor_threshold_at_fmr(imp, alvo)``, com ``imp`` = todos os impostores
    de validação em ``reject`` (os sem escore ficam no denominador, como no treino) e só os impostores com
    escore em ``omit`` (o alvo se refere às comparações possíveis; adaptação declarada da regra do treino);
  - limiar não finito interrompe (:class:`LimiarNaoFinito`), como em ``mvp.thresholds.compute_thresholds``.

* :func:`taxas_na_validacao` — FMR e FNMR na própria validação por ``biometric.rates_at_threshold`` com a
  mesma política, e os falsos aceites (impostores com escore ``>=`` limiar).
* :func:`contagens` — genuínos e impostores de validação com e sem escore.
* :func:`linhas_do_fold` — as linhas de ``limiares_b_validacao.csv`` de um fold.

A aplicação ao teste (definição 9, "Aplicação") é ``biometric.rates_at_threshold(gen, imp, t, π)`` com a
mesma política: L2 para ``reject`` e L3 para ``omit``; fica no módulo de cada bloco.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.data import layout
from irisauth.metrics import biometric
from irisauth.models.scoring import fmr_key, impostor_threshold_at_fmr

__all__ = [
    "SISTEMA", "POLITICAS", "ALVOS_FMR", "TOLERANCIA_TREINO", "LimiarNaoFinito",
    "nome_pares_validacao", "nome_pares_teste", "nome_artefato", "chaves", "arquivo_de_codigos",
    "calcular_escores", "meta_do_artefato", "comparar_com_artefato", "gravar_artefato",
    "impostores_do_denominador", "falsos_aceites_tolerados", "limiares", "taxas_na_validacao", "contagens",
    "linhas_do_fold",
]

SISTEMA = "openiris"
POLITICAS = ("reject", "omit")
ALVOS_FMR = (0.01, 0.001)
# Tolerância absoluta de ``impostor_threshold_at_fmr`` no número de falsos aceites: floor(alvo·n + 1e-9).
TOLERANCIA_TREINO = 1e-9


class LimiarNaoFinito(RuntimeError):
    """Um limiar de validação de B não é finito: a execução para (definição 9 de C03)."""


# ----------------------------------------------------------------------------
# Nomes
# ----------------------------------------------------------------------------

def nome_pares_validacao(fold: int) -> str:
    """``thousand_val_fold{k}``."""
    return layout.thousand_pairset_name("val", int(fold))


def nome_pares_teste(fold: int) -> str:
    """``thousand_test_fold{k}``."""
    return layout.thousand_pairset_name("test", int(fold))


def nome_artefato(fold: int) -> str:
    """Nome do artefato de escores de validação: ``scores_openiris_thousand_val_fold{k}.npz``."""
    return f"scores_{SISTEMA}_{nome_pares_validacao(fold)}.npz"


def chaves(alvos: Sequence[float] = ALVOS_FMR) -> tuple[str, ...]:
    """Chaves dos limiares, as mesmas de ``model_meta.json``: ``eer``, ``fmr_0.01`` e ``fmr_0.001``."""
    return ("eer", *(fmr_key(float(a)) for a in alvos))


def arquivo_de_codigos(cfg) -> Path:
    """``codes.npz`` do Thousand lido por ``compute_scores`` (cobre também as imagens de validação)."""
    from irisauth.baseline.codes import codes_file

    return codes_file(cfg, "thousand", SISTEMA)


# ----------------------------------------------------------------------------
# Escores e artefato
# ----------------------------------------------------------------------------

def calcular_escores(cfg, pairset: str, progress: bool = True) -> tuple[np.ndarray, dict]:
    """``irisauth.baseline.score.compute_scores(cfg, pairset)``: ``(score float32, meta)``.

    Serve tanto aos escores de validação (``thousand_val_fold{k}``) quanto à reprodução dos escores de
    teste (controle C12 de C03). Usa a configuração registrada do casador (``baseline.matcher``,
    ``score_chunk``, ``score_block`` e ``score_threads``), sem sobrescrita em memória.
    """
    from irisauth.baseline.score import compute_scores

    score, meta = compute_scores(cfg, pairset, progress=progress)
    return np.asarray(score, dtype=np.float32), dict(meta)


def meta_do_artefato(meta: Mapping[str, Any], fold: int, rotulo: str) -> dict:
    """``meta`` de ``compute_scores`` acrescido de ``fold`` e ``rotulo``."""
    out = dict(meta)
    out["fold"] = int(fold)
    out["rotulo"] = str(rotulo)
    return out


def _ler_artefato(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        return np.asarray(data["score"], dtype=np.float32), meta


def comparar_com_artefato(path: Path, score: np.ndarray, meta: Mapping[str, Any]) -> dict | None:
    """Compara o vetor recalculado com um artefato já gravado (controle C20 de C03).

    Devolve ``None`` se o arquivo não existe; senão ``{"vetor_identico", "codes_sha256_igual",
    "matcher_igual", "pairs_sha256_igual"}`` (booleanos). O vetor é comparado com
    ``numpy.array_equal(..., equal_nan=True)``.
    """
    path = Path(path)
    if not path.is_file():
        return None
    gravado, meta_gravado = _ler_artefato(path)
    novo = np.asarray(score, dtype=np.float32)
    return {
        "vetor_identico": bool(gravado.shape == novo.shape and np.array_equal(gravado, novo, equal_nan=True)),
        "codes_sha256_igual": meta_gravado.get("codes_sha256") == meta.get("codes_sha256"),
        "matcher_igual": meta_gravado.get("matcher") == meta.get("matcher"),
        "pairs_sha256_igual": meta_gravado.get("pairs_sha256") == meta.get("pairs_sha256"),
    }


def gravar_artefato(path: Path, score: np.ndarray, meta: Mapping[str, Any]) -> Path:
    """Grava o artefato com ``irisauth.baseline.score.save_scores``; recusa sobrescrever um arquivo existente."""
    from irisauth.baseline.score import save_scores

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} já existe e nunca é sobrescrito (confira-o com comparar_com_artefato)")
    save_scores(path, np.asarray(score, dtype=np.float32), dict(meta))
    return path


# ----------------------------------------------------------------------------
# Limiares e taxas (funções puras)
# ----------------------------------------------------------------------------

def impostores_do_denominador(impostor: np.ndarray, politica: str) -> np.ndarray:
    """Impostores passados a ``impostor_threshold_at_fmr``: todos em ``reject``; só os com escore em ``omit``."""
    if politica not in POLITICAS:
        raise ValueError(f"política inválida: {politica!r}")
    imp = np.asarray(impostor)
    return imp if politica == "reject" else imp[~np.isnan(imp)]


def falsos_aceites_tolerados(n: int, alvo: float) -> int:
    """⌊alvo·n + 1e-9⌋: falsos aceites tolerados por ``impostor_threshold_at_fmr`` entre ``n`` impostores."""
    return int(math.floor(float(alvo) * int(n) + TOLERANCIA_TREINO))


def limiares(genuine: np.ndarray, impostor: np.ndarray, politica: str,
             alvos: Sequence[float] = ALVOS_FMR) -> dict[str, float]:
    """Limiares de validação de B numa política (definição 9 de C03); interrompe se algum não for finito.

    ``eer``: ``biometric.eer_with_threshold(gen, imp, nan_policy=politica)[1]``. ``fmr_<alvo>``:
    ``impostor_threshold_at_fmr(impostores_do_denominador(imp, politica), alvo)``.
    """
    if politica not in POLITICAS:
        raise ValueError(f"política inválida: {politica!r}")
    out = {"eer": float(biometric.eer_with_threshold(genuine, impostor, nan_policy=politica)[1])}
    imp = impostores_do_denominador(impostor, politica)
    for alvo in alvos:
        out[fmr_key(float(alvo))] = float(impostor_threshold_at_fmr(imp, float(alvo)))
    for chave, valor in out.items():
        if not math.isfinite(valor):
            raise LimiarNaoFinito(
                f"limiar de validação de B {chave!r} com {politica!r} não é finito ({valor}); a execução para"
            )
    return out


def taxas_na_validacao(genuine: np.ndarray, impostor: np.ndarray, limiar: float, politica: str) -> dict:
    """FMR e FNMR por ``biometric.rates_at_threshold(gen, imp, limiar, politica)`` e os falsos aceites."""
    fmr, fnmr = biometric.rates_at_threshold(genuine, impostor, float(limiar), politica)
    imp = np.asarray(impostor, dtype=np.float64)
    finitos = imp[~np.isnan(imp)]
    return {"fmr": float(fmr), "fnmr": float(fnmr), "falsos_aceites": int(np.count_nonzero(finitos >= float(limiar)))}


def contagens(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, int]:
    """Genuínos e impostores com e sem escore."""
    g = np.isnan(np.asarray(genuine, dtype=np.float64))
    i = np.isnan(np.asarray(impostor, dtype=np.float64))
    return {
        "genuinos_com_escore": int((~g).sum()), "genuinos_sem_escore": int(g.sum()),
        "impostores_com_escore": int((~i).sum()), "impostores_sem_escore": int(i.sum()),
    }


def linhas_do_fold(fold: int, genuine: np.ndarray, impostor: np.ndarray,
                   alvos: Sequence[float] = ALVOS_FMR, politicas: Sequence[str] = POLITICAS) -> list[dict]:
    """Linhas de ``limiares_b_validacao.csv`` de um fold, uma por política e chave.

    Colunas: ``fold``, ``politica``, ``chave``, ``limiar``, ``fmr_validacao``, ``fnmr_validacao``,
    ``falsos_aceites_validacao``, ``genuinos_com_escore``, ``genuinos_sem_escore``,
    ``impostores_com_escore`` e ``impostores_sem_escore``. Inclui ``n_impostores_regra`` e
    ``fa_tolerados_regra`` (n e ⌊alvo·n + 1e-9⌋ da regra do treino, só nas chaves de FMR), usados no
    controle C19 de C03.
    """
    base = contagens(genuine, impostor)
    linhas = []
    for politica in politicas:
        lim = limiares(genuine, impostor, politica, alvos)
        n_regra = int(impostores_do_denominador(impostor, politica).size)
        for chave, valor in lim.items():
            taxas = taxas_na_validacao(genuine, impostor, valor, politica)
            alvo = None if chave == "eer" else float(chave.split("_", 1)[1])
            linhas.append({
                "fold": int(fold), "politica": politica, "chave": chave, "limiar": valor,
                "fmr_validacao": taxas["fmr"], "fnmr_validacao": taxas["fnmr"],
                "falsos_aceites_validacao": taxas["falsos_aceites"], **base,
                "n_impostores_regra": None if alvo is None else n_regra,
                "fa_tolerados_regra": None if alvo is None else falsos_aceites_tolerados(n_regra, alvo),
            })
    return linhas
