"""E2, variável (ii): desvinculação D↔sys (Gomez-Barrero et al., 2018).

Pergunta: dados dois templates protegidos, guardados em aplicações diferentes
(tokens diferentes), um adversário consegue dizer se vêm da mesma íris?

Distribuições comparadas, no conjunto de pares de teste de cada fold (``thousand_test_fold<K>``)
(cenário ``unlinkability`` de ``irisauth.protection.scenarios``):

* PAREADOS ("mated"): mesma íris (mesma classe, imagens diferentes), cada template
  protegido com um token DIFERENTE (aplicação 1 x aplicação 2);
* NÃO PAREADOS ("non-mated"): íris de INDIVÍDUOS diferentes, tokens diferentes.

``D↔sys`` vai de 0 (totalmente desvinculável: as duas distribuições coincidem) a 1
(totalmente vinculável). O cálculo é o de ``irisauth.metrics.unlinkability``.

Além da condição principal, duas referências ajudam a ler o número:

* ``same_token``: os dois templates usam o MESMO token (o que acontece se o usuário
  reutiliza o token em duas aplicações, ou no cenário de token comprometido);
* ``unprotected``: embeddings sem proteção (cosseno).

Sobre os intervalos do histograma: o escore protegido é discreto (múltiplos de
``1/n_bits``). São reportados dois valores: com o número de intervalos do script de
referência dos autores (``min(n_pareados/10, 100)``, ou ``e2.unlinkability.n_bins``) e
com um intervalo por nível discreto (``d_sys_discrete``), que não mistura níveis
vizinhos. O estimador por histograma tem um pequeno viés positivo quando há poucos
escores pareados; não há intervalo de confiança para ``D↔sys``.
"""
from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np

from irisauth.experiments import e2_common as common
from irisauth.experiments.e2_performance import fold_dir
from irisauth.mvp.settings import e2_settings

__all__ = ["CONDITIONS", "CONDITION_LABELS", "discrete_bins", "analyse", "run_fold"]

log = logging.getLogger(__name__)

DIFFERENT_TOKENS = "different_tokens"
SAME_TOKEN = "same_token"
UNPROTECTED = "unprotected"
CONDITIONS: tuple[str, ...] = (DIFFERENT_TOKENS, SAME_TOKEN, UNPROTECTED)
CONDITION_LABELS = {
    DIFFERENT_TOKENS: "BioHash, tokens diferentes (condição avaliada)",
    SAME_TOKEN: "BioHash, mesmo token (referência)",
    UNPROTECTED: "Sem proteção, cosseno (referência)",
}


def discrete_bins(mated: np.ndarray, non_mated: np.ndarray, n_bits: int) -> int | None:
    """Número de intervalos que coloca exatamente um nível discreto (``k/n_bits``) por intervalo.

    Com ``L`` níveis entre o menor e o maior escore observados, ``linspace(lo, hi, L + 1)``
    separa os níveis um a um. Devolve ``None`` se não houver escores válidos.
    """
    values = np.concatenate([np.asarray(mated, dtype=np.float64).ravel(), np.asarray(non_mated, dtype=np.float64).ravel()])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return int(round((values.max() - values.min()) * int(n_bits))) + 1


def analyse(
    scores: Mapping[str, np.ndarray],
    label: np.ndarray,
    n_bits: int,
    omega: float = 1.0,
    n_bins: int | None = None,
) -> dict[str, dict]:
    """Calcula ``D↔sys`` de cada condição presente em ``scores``.

    Args:
        scores: ``{condição: escores alinhados ao conjunto de pares}``; condições em ``CONDITIONS``.
        label: 1 = pareado (mesma íris), 0 = não pareado (indivíduos diferentes).
        n_bits: tamanho do template (define os níveis discretos do escore protegido).
        omega: razão das probabilidades a priori ``p(pareado)/p(não pareado)``.
        n_bins: intervalos do histograma (``None`` = regra do script de referência).

    Returns:
        ``{condição: {"result": UnlinkabilityResult, "d_sys_discrete": float | None,
        "n_bins_discrete": int | None}}``.
    """
    from irisauth.metrics import biometric
    from irisauth.metrics.unlinkability import unlinkability

    out: dict[str, dict] = {}
    for condition in CONDITIONS:
        if condition not in scores:
            continue
        mated, non_mated = biometric.split_scores(scores[condition], label)
        result = unlinkability(mated, non_mated, omega=omega, n_bins=n_bins)
        entry: dict[str, Any] = {"result": result, "d_sys_discrete": None, "n_bins_discrete": None}
        if condition != UNPROTECTED:
            levels = discrete_bins(mated, non_mated, n_bits)
            if levels is not None:
                exact = unlinkability(mated, non_mated, omega=omega, n_bins=levels)
                entry["d_sys_discrete"] = exact.d_sys
                entry["n_bins_discrete"] = exact.n_bins
        out[condition] = entry
    return out


def _row(fold: int, condition: str, entry: Mapping[str, Any], n_bits: int) -> dict:
    result = entry["result"]
    return {
        "fold": fold,
        "condition": condition,
        "n_bits": None if condition == UNPROTECTED else n_bits,
        "d_sys": result.d_sys,
        "d_sys_trapz": result.d_sys_trapz,
        "d_sys_discrete": entry["d_sys_discrete"],
        "d_max": result.d_max,
        "omega": result.omega,
        "n_bins": result.n_bins,
        "n_bins_discrete": entry["n_bins_discrete"],
        "n_mated": result.n_mated,
        "n_non_mated": result.n_non_mated,
        "n_nan_mated": result.n_nan_mated,
        "n_nan_non_mated": result.n_nan_non_mated,
    }


def run_fold(cfg, fold: int, force: bool = False) -> dict:
    """Análise de desvinculação de um fold (retomável).

    Grava ``dados/por_repeticao/fold<K>/desvinculacao.json`` (linhas + curvas) e a figura
    ``figuras/desvinculacao_fold<K>`` da condição avaliada. Confere antes o modelo do fold e os
    indivíduos de ``thousand_test_fold<K>`` (falha dura).
    """
    from irisauth.data import embeddings_path, layout, load_pairs, pairs_path, thousand_pairset_name
    from irisauth.data.layout import file_sha256
    from irisauth.metrics import plots
    from irisauth.models.embed import load_embeddings
    from irisauth.models.scoring import cosine_pair_scores
    from irisauth.protection import scenarios
    from irisauth.protection.settings import protected_scores_path, protection_settings

    fold = layout.check_fold(cfg, fold)
    settings = e2_settings(cfg)
    p = common.paths(cfg)
    model_meta = common.check_model(cfg, fold)
    pairset = thousand_pairset_name("test", fold)
    n_bits = int(settings["biohash_bits"])
    omega = float(settings["unlinkability"]["omega"])
    n_bins = settings["unlinkability"].get("n_bins")
    emb_path = embeddings_path(cfg, fold, "thousand")
    if not emb_path.is_file():
        raise FileNotFoundError(
            f"embeddings não encontrados: {emb_path}. Execute: python -m irisauth.models.embed "
            f"--config <yaml> --fold {fold} --dataset thousand"
        )
    inputs = {
        "fold": fold,
        "variant": layout.variant(cfg),
        "model_fingerprint": model_meta.get("fingerprint"),
        "pairset": pairset,
        "embeddings_sha256": file_sha256(emb_path),
        "pairs_sha256": file_sha256(pairs_path(cfg, pairset)),
        "token_seed": str(protection_settings(cfg)["token_seed"]),
        "n_bits": n_bits,
        "omega": omega,
        "n_bins": n_bins,
    }
    label_text = common.fold_ref(fold)  # mensagens de log
    step = f"desvinculacao_{layout.rep_tag(fold)}"
    out_path = fold_dir(cfg, fold) / "desvinculacao.json"
    if common.step_done(p, step, inputs, [out_path], force):
        log.info("desvinculação do %s já calculada; pulando", label_text)
        return common.read_json(out_path)

    watch = common.Stopwatch()
    pairs = load_pairs(cfg, pairset)
    common.check_test_pairset(cfg, fold, pairs)
    scenarios.run(cfg, folds=[fold], pairsets=[pairset], scenarios=["unlinkability", "stolen"], force=force)
    ids, embeddings, _ = load_embeddings(cfg, fold, "thousand")
    scores = {UNPROTECTED: cosine_pair_scores(embeddings, ids, pairs)}
    for condition, scenario in ((DIFFERENT_TOKENS, "unlinkability"), (SAME_TOKEN, "stolen")):
        with np.load(protected_scores_path(cfg, fold, scenario, pairset), allow_pickle=False) as data:
            scores[condition] = data["score"]

    analysis = analyse(scores, np.asarray(pairs.label), n_bits, omega=omega, n_bins=n_bins)
    rows = [_row(fold, condition, entry, n_bits) for condition, entry in analysis.items()]
    main = analysis[DIFFERENT_TOKENS]["result"]
    banner = "\n[fumaça: dados sintéticos]" if common.profile_banner(cfg) else ""
    figures = [str(f) for f in plots.plot_unlinkability(
        main, p.figures / f"desvinculacao_{layout.rep_tag(fold)}",
        title=f"Desvinculação, {common.fold_label(fold)} ({n_bits} bits){banner}",
    )]
    log.info(
        "%s: D_sys = %.4f (tokens diferentes; %d intervalos), %.4f (mesmo token), %.4f (sem proteção)",
        label_text, main.d_sys, main.n_bins, analysis[SAME_TOKEN]["result"].d_sys,
        analysis[UNPROTECTED]["result"].d_sys,
    )
    summary = {
        "fold": fold,
        "fold_seed": layout.fold_seed(cfg, fold),
        "profile": str(cfg.profile),
        "pairset": pairset,
        "inputs": inputs,
        "rows": rows,
        "curves": {condition: entry["result"].to_dict(include_curve=True) for condition, entry in analysis.items()},
        "figures": figures,
        "seconds": watch.seconds,
        "finished_at": common.now_iso(),
    }
    common.write_json(out_path, summary)
    common.mark_step(p, step, inputs, {"d_sys": main.d_sys}, watch.seconds)
    return common.read_json(out_path)
