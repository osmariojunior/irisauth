"""E2, variável (i): desempenho do sistema protegido (BioHash) x não protegido (cosseno).

Para cada repetição (FOLD da validação cruzada por indivíduo), no conjunto de pares de
TESTE do Thousand (``thousand_test_fold<K>``, o mesmo do E1), três sistemas são avaliados
exatamente nos mesmos pares:

* ``unprotected``     embedding da CNN, escore = cosseno;
* ``biohash_secret``  BioHash, token secreto (o impostor usa o seu próprio token). Mede o
  desempenho de DOIS fatores (token e íris): otimista e válido só sob a hipótese de sigilo do
  token; não indica superioridade biométrica do sistema protegido;
* ``biohash_stolen``  BioHash, token COMPROMETIDO (o impostor usa o token da vítima).
  É o cenário obrigatório do roteiro (Kong et al., 2006) e o da hipótese principal. Cada par
  impostor é avaliado numa única direção: os dois lados usam o token da classe de ``idx_a``
  (a vítima; nos conjuntos de pares, ``idx_a < idx_b``).

Saídas por fold: EER, FNMR em FMR = 1% e 0,1%, curva DET, histogramas de
escores, varredura do número de bits e a hipótese principal do E2:

    H0: EER(protegido, token comprometido) - EER(não protegido) >= delta2
    H1: EER(protegido, token comprometido) - EER(não protegido) <  delta2

testada pelo IC de 95% da diferença, por bootstrap pareado sobre INDIVÍDUOS
(``irisauth.metrics.bootstrap.paired_bootstrap``): rejeita-se H0 se o limite
superior do IC ficar abaixo de ``delta2`` (``e2.delta2_eer_pp``). Como o IC é
bilateral, o teste unilateral tem nível de 2,5%.

Agregado entre folds (``e2.aggregate_modes``): ``independent`` reamostra os indivíduos
dentro de cada fold (bootstrap estratificado por fold); ``joint`` reamostra uma única vez na
união dos indivíduos de teste (cada indivíduo é teste em exatamente um fold e entra avaliado
pelo modelo do seu fold). A análise primária é a POR FOLD; os agregados são complementares
(calculados como no E1, mas sem o papel de decisão que o agregado tem no E1). O protocolo não
fixou regra para combinar as decisões por fold: o relatório conta os folds e não decide por eles.
Os folds compartilham indivíduos de TREINO (não são réplicas independentes): média e desvio
padrão entre folds são descritivos, e o IC é condicional aos modelos treinados.

Antes de calcular escores de teste, o modelo do fold é conferido contra a configuração, a
partição e os pares atuais (``assert_model_matches_partition``) e os indivíduos de
``thousand_test_fold<K>`` são conferidos contra a lista de teste da partição (falha dura).

As funções ``compute_scores``, ``evaluate_systems``, ``hypothesis_test`` e
``sweep_bits`` trabalham só com arrays e são usadas nos testes com embeddings
fabricados.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.experiments import e2_common as common
from irisauth.mvp.settings import e2_settings

__all__ = [
    "UNPROTECTED",
    "SECRET",
    "STOLEN",
    "SYSTEMS",
    "SYSTEM_LABELS",
    "COMPARISONS",
    "metric_names",
    "compute_scores",
    "evaluate_systems",
    "hypothesis_test",
    "decision_text",
    "sweep_bits",
    "run_fold",
    "aggregate",
    "fold_dir",
]

log = logging.getLogger(__name__)

UNPROTECTED = "unprotected"
SECRET = "biohash_secret"
STOLEN = "biohash_stolen"
SYSTEMS: tuple[str, ...] = (UNPROTECTED, SECRET, STOLEN)
SYSTEM_LABELS = {
    UNPROTECTED: "Não protegido (cosseno)",
    SECRET: "BioHash, token secreto",
    STOLEN: "BioHash, token comprometido",
}
#: Comparações pareadas (protegido - não protegido). A primeira é a hipótese principal.
COMPARISONS: tuple[tuple[str, str], ...] = ((STOLEN, UNPROTECTED), (SECRET, UNPROTECTED))
_SCENARIO_OF = {SECRET: "secret", STOLEN: "stolen"}


def metric_names(fmr_targets: Sequence[float]) -> list[str]:
    """Nomes das métricas do bootstrap: ``eer`` e ``fnmr@fmr=<alvo>`` por alvo."""
    from irisauth.metrics.bootstrap import fnmr_at_fmr_name

    return ["eer"] + [fnmr_at_fmr_name(float(t)) for t in fmr_targets]


# ---------------------------------------------------------------------------- funções sobre arrays
def compute_scores(
    embeddings: np.ndarray,
    embedding_ids: Sequence[str],
    pairs,
    n_bits: int,
    token_seed,
    include_unlinkability: bool = False,
    matrix_cache: dict | None = None,
) -> dict[str, np.ndarray]:
    """Escores dos três sistemas (e, opcionalmente, do cenário de desvinculação) no mesmo conjunto de pares.

    Returns:
        ``{"unprotected", "biohash_secret", "biohash_stolen"[, "unlinkability"]}``: float32
        alinhados com ``pairs``.
    """
    from irisauth.models.scoring import cosine_pair_scores
    from irisauth.protection.scenarios import protected_scores

    scenarios = ["secret", "stolen"] + (["unlinkability"] if include_unlinkability else [])
    protected = protected_scores(
        embeddings, embedding_ids, pairs, int(n_bits), token_seed=token_seed,
        scenarios=scenarios, matrix_cache=matrix_cache,
    )
    out = {
        UNPROTECTED: cosine_pair_scores(embeddings, embedding_ids, pairs),
        SECRET: protected["secret"],
        STOLEN: protected["stolen"],
    }
    if include_unlinkability:
        out["unlinkability"] = protected["unlinkability"]
    return out


def evaluate_systems(
    scores: Mapping[str, np.ndarray], label: np.ndarray, fmr_targets: Sequence[float], nan_policy: str = "reject",
) -> dict[str, dict]:
    """Métricas de cada sistema: saída de ``biometric.summarize_scores`` por nome de sistema."""
    from irisauth.metrics import biometric

    out = {}
    for system in SYSTEMS:
        if system not in scores:
            continue
        genuine, impostor = biometric.split_scores(scores[system], label)
        out[system] = biometric.summarize_scores(genuine, impostor, fmr_targets=tuple(fmr_targets), nan_policy=nan_policy)
    return out


def hypothesis_test(
    score_protected: np.ndarray,
    score_unprotected: np.ndarray,
    pairs,
    *,
    delta_pp: float,
    fmr_targets: Sequence[float],
    n_boot: int,
    seed: int,
    ci_level: float = 0.95,
    nan_policy: str = "reject",
) -> tuple[Any, dict]:
    """Bootstrap pareado (indivíduos) de ``protegido - não protegido`` e decisão de não inferioridade.

    Returns:
        ``(PairedBootstrapResult, decisão)``; a decisão vem de
        ``noninferiority_from_estimate(diff["eer"], delta_pp)``.
    """
    from irisauth.metrics.bootstrap import noninferiority_from_estimate, paired_bootstrap

    result = paired_bootstrap(
        score_protected, score_unprotected, pairs.label, pairs.subj_a, pairs.subj_b,
        metrics=tuple(metric_names(fmr_targets)), n_boot=int(n_boot), seed=int(seed),
        ci_level=float(ci_level), nan_policy=nan_policy, n_subjects=len(pairs.subjects),
    )
    return result, noninferiority_from_estimate(result.diff["eer"], float(delta_pp))


def sweep_bits(
    embeddings: np.ndarray,
    embedding_ids: Sequence[str],
    pairs,
    bit_sizes: Sequence[int],
    token_seed,
    fmr_targets: Sequence[float],
    nan_policy: str = "reject",
    known: Mapping[int, Mapping[str, np.ndarray]] | None = None,
) -> list[dict]:
    """Métricas dos dois cenários protegidos para cada número de bits (linhas organizadas).

    ``known`` permite reaproveitar escores já calculados: ``{n_bits: {sistema: escores}}``.
    A coluna ``eer_diff_vs_unprotected`` é a diferença pontual em relação ao sistema não
    protegido no mesmo conjunto de pares (fração).
    """
    from irisauth.metrics import biometric
    from irisauth.models.scoring import cosine_pair_scores
    from irisauth.protection.scenarios import protected_scores

    label = np.asarray(pairs.label)
    genuine, impostor = biometric.split_scores(cosine_pair_scores(embeddings, embedding_ids, pairs), label)
    baseline = float(biometric.eer(genuine, impostor, nan_policy))
    rows: list[dict] = []
    dim = int(np.asarray(embeddings).shape[1])
    for n_bits in sorted({int(b) for b in bit_sizes}):
        if not 1 <= n_bits <= dim:
            log.warning("varredura de bits: %d ignorado (fora de 1..%d)", n_bits, dim)
            continue
        if known and n_bits in known:
            scores = known[n_bits]
        else:
            protected = protected_scores(embeddings, embedding_ids, pairs, n_bits, token_seed=token_seed,
                                         scenarios=("secret", "stolen"))
            scores = {SECRET: protected["secret"], STOLEN: protected["stolen"]}
        for system in (SECRET, STOLEN):
            gen, imp = biometric.split_scores(scores[system], label)
            summary = biometric.summarize_scores(gen, imp, fmr_targets=tuple(fmr_targets), nan_policy=nan_policy)
            row = {
                "n_bits": n_bits,
                "template_bytes": (n_bits + 7) // 8,
                "system": system,
                "eer": summary["eer"],
                "eer_unprotected": baseline,
                "eer_diff_vs_unprotected": summary["eer"] - baseline,
            }
            for point in summary["fnmr_at_fmr"]:
                row[f"fnmr_at_fmr_{point['fmr_target']:g}"] = point["fnmr"]
            rows.append(row)
    return rows


def decision_text(decision: Mapping[str, Any], system: str) -> str:
    """Conclusão do teste de não inferioridade nos termos do E2 (protegido x não protegido).

    Só o cenário de token comprometido testa a hipótese do estudo. No de token secreto o texto é
    descritivo: a EER menor é o efeito de dois fatores (token e íris), não superioridade.
    """
    label = SYSTEM_LABELS.get(system, system)
    ci_high = decision.get("ci_high")
    if ci_high is None or not np.isfinite(float(ci_high)):
        return f"Inconclusivo ({label}): o intervalo de confiança não pôde ser calculado."
    if system == SECRET:
        return (f"Descritivo ({label}): desempenho de dois fatores (token e íris), otimista e válido só sob a "
                "hipótese de sigilo do token; não testa a hipótese do estudo (que é a do token comprometido) "
                "nem indica superioridade do sistema protegido ou melhora na discriminação biométrica.")
    if decision.get("superior"):
        return (f"H0 rejeitada ({label}): o sistema protegido é não inferior ao não protegido dentro da margem "
                "δ₂; o intervalo inteiro fica abaixo de zero (EER protegida menor no mesmo conjunto de pares).")
    if decision.get("non_inferior"):
        return f"H0 rejeitada ({label}): o sistema protegido é não inferior ao não protegido dentro da margem δ₂."
    if decision.get("inferior"):
        return (f"H0 não rejeitada ({label}): o intervalo inteiro fica acima de δ₂, isto é, a proteção degrada "
                "a EER além da margem.")
    return (f"H0 não rejeitada ({label}): não foi possível demonstrar a não inferioridade (o limite superior "
            "do intervalo não ficou abaixo de δ₂).")


# ---------------------------------------------------------------------------- por fold
def fold_dir(cfg, fold: int) -> Path:
    """``<results>/e2/dados/por_repeticao/fold<K>`` (nome do fold por ``layout.rep_tag``)."""
    from irisauth.data import layout

    directory = common.paths(cfg).data / "por_repeticao" / layout.rep_tag(layout.check_fold(cfg, fold))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _step_name(base: str, fold: int) -> str:
    """Nome do marcador de etapa de um fold: ``<etapa>_fold<K>``."""
    from irisauth.data import layout

    return f"{base}_{layout.rep_tag(fold)}"


def _load_protected(cfg, fold: int, pairset: str, force: bool) -> dict[str, np.ndarray]:
    """Gera (ou reaproveita) e lê os arquivos de escores protegidos das convenções."""
    from irisauth.protection import scenarios
    from irisauth.protection.settings import protected_scores_path

    scenarios.run(cfg, folds=[fold], pairsets=[pairset], scenarios=list(scenarios.SCENARIOS), force=force)
    out = {}
    for scenario in scenarios.SCENARIOS:
        with np.load(protected_scores_path(cfg, fold, scenario, pairset), allow_pickle=False) as data:
            out[scenario] = data["score"]
    return out


def _bootstrap_seed(cfg, settings: dict, fold: int) -> int:
    """Semente de bootstrap do fold: ``repetition_seeds(e2.bootstrap_seed, n_folds)[fold]``.

    É a mesma sequência do esquema anterior (posição da repetição), agora indexada pelo fold;
    ``e2.bootstrap_seed`` não é semente de repetição e não muda.
    """
    from irisauth.data import layout
    from irisauth.metrics.bootstrap import repetition_seeds

    fold = layout.check_fold(cfg, fold)
    return repetition_seeds(int(settings["bootstrap_seed"]), layout.n_folds(cfg))[fold]


def _summary_row(fold: int, system: str, n_bits: int | None, summary: Mapping[str, Any]) -> dict:
    row = {
        "fold": fold,
        "system": system,
        "n_bits": n_bits,
        "n_genuine": summary["n_genuine"],
        "n_impostor": summary["n_impostor"],
        "n_nan_genuine": summary["n_nan_genuine"],
        "n_nan_impostor": summary["n_nan_impostor"],
        "eer": summary["eer"],
        "eer_low": summary["eer_low"],
        "eer_high": summary["eer_high"],
        "eer_threshold": summary["threshold"],
    }
    for point in summary["fnmr_at_fmr"]:
        row[f"fnmr_at_fmr_{point['fmr_target']:g}"] = point["fnmr"]
        row[f"threshold_at_fmr_{point['fmr_target']:g}"] = point["threshold"]
    return row


def _save_bootstrap(path: Path, results: Mapping[str, Any]) -> None:
    """Grava as réplicas do bootstrap (``<comparação>__<grupo>__<métrica>``) para a agregação."""
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    for comparison, result in results.items():
        meta[comparison] = dict(result.meta)
        for group, estimates in (("a", result.a), ("b", result.b), ("diff", result.diff)):
            for metric, estimate in estimates.items():
                arrays[f"{comparison}__{group}__{metric}"] = np.asarray(estimate.samples, dtype=np.float64)
                meta.setdefault("estimates", {})[f"{comparison}__{group}__{metric}"] = {
                    "estimate": estimate.estimate, "ci_level": estimate.ci_level,
                }
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, meta=np.asarray(json.dumps(common.to_jsonable(meta), ensure_ascii=False)), **arrays)
    tmp.replace(path)


def _load_bootstrap(path: Path) -> dict[str, Any]:
    """Reconstrói os ``PairedBootstrapResult`` gravados por :func:`_save_bootstrap`."""
    from irisauth.metrics.bootstrap import Estimate, PairedBootstrapResult

    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {key: data[key] for key in data.files if key != "meta"}
    out: dict[str, Any] = {}
    for key, samples in arrays.items():
        comparison, group, metric = key.split("__", 2)
        info = meta["estimates"][key]
        estimate = float("nan") if info["estimate"] is None else float(info["estimate"])
        slot = out.setdefault(comparison, {"a": {}, "b": {}, "diff": {}})
        slot[group][metric] = Estimate.from_samples(metric, estimate, samples, float(info["ci_level"]))
    return {
        comparison: PairedBootstrapResult(a=groups["a"], b=groups["b"], diff=groups["diff"], meta=meta[comparison])
        for comparison, groups in out.items()
    }


def _check_embeddings(cfg, fold: int, emb_meta: Mapping[str, Any], model_meta: Mapping[str, Any]) -> None:
    """Os embeddings do fold foram gerados pelo modelo conferido? (falha dura se não)."""
    from irisauth.data.layout import embeddings_path

    for key, expected in (("model_sha256", model_meta.get("model_sha256")),
                          ("model_fingerprint", model_meta.get("fingerprint"))):
        if expected is not None and emb_meta.get(key) not in (None, expected):
            raise RuntimeError(
                f"os embeddings de {embeddings_path(cfg, fold, 'thousand')} foram gerados com outro modelo ({key}); "
                f"refaça com: python -m irisauth.models.embed --config <yaml> --fold {fold} --dataset thousand --force"
            )


def _fold_inputs(cfg, fold: int, settings: dict, model_meta: Mapping[str, Any]) -> dict:
    from irisauth.data import embeddings_path, layout, pairs_path, thousand_pairset_name
    from irisauth.data.layout import file_sha256
    from irisauth.protection import biohash as bh
    from irisauth.protection.settings import protection_settings

    pairset = thousand_pairset_name("test", fold)
    emb_path = embeddings_path(cfg, fold, "thousand")
    if not emb_path.is_file():
        raise FileNotFoundError(
            f"embeddings não encontrados: {emb_path}. Execute: python -m irisauth.models.embed "
            f"--config <yaml> --fold {fold} --dataset thousand"
        )
    return {
        "fold": int(fold),
        "fold_seed": layout.fold_seed(cfg, fold),
        "variant": layout.variant(cfg),
        "model_fingerprint": model_meta.get("fingerprint"),
        "pairset": pairset,
        "embeddings_sha256": file_sha256(emb_path),
        "pairs_sha256": file_sha256(pairs_path(cfg, pairset)),
        "algorithm": bh.ALGORITHM_ID,
        "token_seed": str(protection_settings(cfg)["token_seed"]),
        "n_bits": int(settings["biohash_bits"]),
        "bits_sweep": sorted(int(b) for b in settings["bits_sweep"]),
        "delta2_eer_pp": float(settings["delta2_eer_pp"]),
        "n_boot": int(settings["n_boot"]),
        "ci_level": float(settings["ci_level"]),
        "bootstrap_seed": _bootstrap_seed(cfg, settings, fold),
        "fmr_targets": [float(t) for t in settings["fmr_targets"]],
        "nan_policy": str(settings["nan_policy"]),
        "det_max_points": int(settings["det_max_points"]),
    }


def run_fold(cfg, fold: int, force: bool = False) -> dict:
    """Executa a análise de desempenho de um fold (retomável) e devolve o resumo gravado.

    Grava em ``dados/por_repeticao/fold<K>``: ``desempenho.json`` (métricas, bootstrap,
    decisão e varredura), ``bootstrap.npz`` (réplicas), ``det.csv`` (pontos da curva DET);
    e em ``figuras``: ``det_fold<K>`` e ``escores_<cenário>_fold<K>``.

    Antes de tudo confere o modelo do fold (F1, falha dura), a origem dos embeddings e os
    indivíduos de ``thousand_test_fold<K>`` contra a partição.
    """
    from irisauth.data import layout, load_pairs
    from irisauth.metrics import biometric, plots
    from irisauth.models.embed import load_embeddings

    fold = layout.check_fold(cfg, fold)
    settings = e2_settings(cfg)
    p = common.paths(cfg)
    model_meta = common.check_model(cfg, fold)
    directory = fold_dir(cfg, fold)
    inputs = _fold_inputs(cfg, fold, settings, model_meta)
    step = _step_name("desempenho", fold)
    summary_path = directory / "desempenho.json"
    boot_path = directory / "bootstrap.npz"
    label_text = common.fold_ref(fold)  # mensagens de log
    if common.step_done(p, step, inputs, [summary_path, boot_path], force):
        log.info("desempenho do %s já calculado; pulando", label_text)
        return common.read_json(summary_path)

    watch = common.Stopwatch()
    pairs = load_pairs(cfg, inputs["pairset"])
    common.check_test_pairset(cfg, fold, pairs)
    ids, embeddings, emb_meta = load_embeddings(cfg, fold, "thousand")
    _check_embeddings(cfg, fold, emb_meta, model_meta)
    label = np.asarray(pairs.label)
    fmr_targets = inputs["fmr_targets"]
    nan_policy = inputs["nan_policy"]
    n_bits = inputs["n_bits"]

    from irisauth.models.scoring import cosine_pair_scores

    protected = _load_protected(cfg, fold, inputs["pairset"], force)
    scores = {
        UNPROTECTED: cosine_pair_scores(embeddings, ids, pairs),
        SECRET: protected["secret"],
        STOLEN: protected["stolen"],
    }
    if not np.array_equal(scores[SECRET][label == 1], scores[STOLEN][label == 1], equal_nan=True):
        raise RuntimeError(
            "os escores genuínos dos cenários secret e stolen deveriam coincidir (mesma classe, mesmo token)"
        )
    metrics = evaluate_systems(scores, label, fmr_targets, nan_policy)
    log.info(
        "%s (%s, %d bits): EER não protegido %.4f | token secreto %.4f | token comprometido %.4f",
        label_text, inputs["pairset"], n_bits, metrics[UNPROTECTED]["eer"], metrics[SECRET]["eer"],
        metrics[STOLEN]["eer"],
    )

    # Hipótese principal e comparação descritiva, com as mesmas réplicas de indivíduos.
    bootstrap: dict[str, Any] = {}
    decisions: dict[str, dict] = {}
    for protected_system, reference in COMPARISONS:
        result, decision = hypothesis_test(
            scores[protected_system], scores[reference], pairs, delta_pp=inputs["delta2_eer_pp"],
            fmr_targets=fmr_targets, n_boot=inputs["n_boot"], seed=inputs["bootstrap_seed"],
            ci_level=inputs["ci_level"], nan_policy=nan_policy,
        )
        decision["conclusion_e2"] = decision_text(decision, protected_system)
        bootstrap[protected_system] = result
        decisions[protected_system] = decision
        diff = result.diff["eer"]
        log.info(
            "  %s - não protegido: ΔEER = %+.4f, IC%.0f%% [%+.4f, %+.4f]; %s",
            SYSTEM_LABELS[protected_system], diff.estimate, 100 * diff.ci_level, diff.ci_low, diff.ci_high,
            decision["conclusion_e2"],
        )
    _save_bootstrap(boot_path, bootstrap)

    sweep = sweep_bits(
        embeddings, ids, pairs, inputs["bits_sweep"], inputs["token_seed"], fmr_targets, nan_policy,
        known={n_bits: scores},
    )
    for row in sweep:
        row["fold"] = fold

    # Curvas DET e histogramas (figuras por fold).
    tag = layout.rep_tag(fold)
    curves, det_rows, eers = {}, [], {}
    for system in SYSTEMS:
        genuine, impostor = biometric.split_scores(scores[system], label)
        points = biometric.det_points(genuine, impostor, nan_policy, max_points=inputs["det_max_points"])
        curves[SYSTEM_LABELS[system]] = points
        eers[SYSTEM_LABELS[system]] = metrics[system]["eer"]
        for threshold, fmr, fnmr in zip(points["thresholds"], points["fmr"], points["fnmr"]):
            det_rows.append({"fold": fold, "system": system, "threshold": threshold, "fmr": fmr, "fnmr": fnmr})
    common.write_csv(directory / "det.csv", det_rows, ["fold", "system", "threshold", "fmr", "fnmr"])
    banner = "\n[fumaça: dados sintéticos]" if common.profile_banner(cfg) else ""
    figures = [str(f) for f in plots.plot_det(
        curves, p.figures / f"det_{tag}", eer=eers,
        title=f"Curvas DET, {common.fold_label(fold)} ({n_bits} bits){banner}",
    )]
    from irisauth.experiments.e2_unlinkability import discrete_bins

    for system in (SECRET, STOLEN):
        genuine, impostor = biometric.split_scores(scores[system], label)
        # Um intervalo por nível discreto do escore (k/n_bits): evita o efeito de "pente" no histograma.
        levels = discrete_bins(genuine, impostor, n_bits) or 1
        figures += [str(f) for f in plots.plot_score_histograms(
            genuine, impostor, p.figures / f"escores_{_SCENARIO_OF[system]}_{tag}",
            bins=levels, threshold=metrics[system]["threshold"],
            title=f"{SYSTEM_LABELS[system]}, {common.fold_label(fold)}{banner}",
            xlabel="Escore protegido (1 − distância de Hamming normalizada)",
        )]

    summary = {
        "fold": fold,
        "fold_seed": inputs["fold_seed"],
        "profile": str(cfg.profile),
        "pairset": inputs["pairset"],
        "n_bits": n_bits,
        "n_pairs": int(label.size),
        "n_genuine": int(pairs.n_genuine),
        "n_impostor": int(pairs.n_impostor),
        "n_subjects": int(len(pairs.subjects)),
        "embeddings_model_sha256": emb_meta.get("model_sha256"),
        "model_fingerprint": model_meta.get("fingerprint"),
        "inputs": inputs,
        "metrics": {system: _summary_row(fold, system, None if system == UNPROTECTED else n_bits, m)
                    for system, m in metrics.items()},
        "bootstrap": {system: result.to_dict(include_samples=False) for system, result in bootstrap.items()},
        "decision": decisions,
        "sweep": sweep,
        "figures": figures,
        "seconds": watch.seconds,
        "load_average": common.load_average(),
        "finished_at": common.now_iso(),
    }
    common.write_json(summary_path, summary)
    common.mark_step(p, step, inputs, {"eer": {s: metrics[s]["eer"] for s in metrics}}, watch.seconds)
    return common.read_json(summary_path)


# ---------------------------------------------------------------------------- agregado
def _joint(cfg, folds: Sequence[int], settings: dict, protected_system: str) -> Any:
    """Bootstrap conjunto: indivíduos reamostrados uma vez na união dos conjuntos de teste dos folds.

    Como cada indivíduo é teste em exatamente um fold, cada um entra avaliado pelo modelo do
    seu fold (análise de sensibilidade do agregado).
    """
    from irisauth.data import load_pairs, thousand_pairset_name
    from irisauth.metrics.bootstrap import paired_bootstrap_repetitions
    from irisauth.models.embed import load_embeddings
    from irisauth.models.scoring import cosine_pair_scores
    from irisauth.protection.settings import protected_scores_path

    repetitions = []
    for fold in folds:
        name = thousand_pairset_name("test", fold)
        pairs = load_pairs(cfg, name)
        common.check_test_pairset(cfg, fold, pairs)
        ids, embeddings, _ = load_embeddings(cfg, fold, "thousand")
        with np.load(protected_scores_path(cfg, fold, _SCENARIO_OF[protected_system], name), allow_pickle=False) as data:
            protected = data["score"]
        repetitions.append({
            "score_a": protected,
            "score_b": cosine_pair_scores(embeddings, ids, pairs),
            "label": pairs.label, "subj_a": pairs.subj_a, "subj_b": pairs.subj_b, "subjects": pairs.subjects,
        })
    _results, aggregate_result = paired_bootstrap_repetitions(
        repetitions, metrics=tuple(metric_names(settings["fmr_targets"])), n_boot=int(settings["n_boot"]),
        seed=int(settings["bootstrap_seed"]), ci_level=float(settings["ci_level"]),
        nan_policy=str(settings["nan_policy"]), mode="joint",
    )
    return aggregate_result


def aggregate(cfg, folds: Sequence[int], force: bool = False) -> dict:
    """Agrega os folds já calculados: média e desvio padrão, e IC do agregado.

    Returns:
        dicionário com ``folds``, ``across`` (média/desvio por sistema e métrica),
        ``aggregate[<sistema protegido>][<modo>]`` (IC da média das diferenças + decisão) e
        ``sweep`` (média/desvio por número de bits). Gravado em ``dados/desempenho_agregado.json``.
    """
    from irisauth.data import layout
    from irisauth.metrics.bootstrap import aggregate_repetitions, noninferiority_from_estimate

    folds = [layout.check_fold(cfg, f) for f in folds]
    settings = e2_settings(cfg)
    p = common.paths(cfg)
    summaries = []
    for fold in folds:
        summary = common.read_json(fold_dir(cfg, fold) / "desempenho.json")
        if summary is None:
            raise FileNotFoundError(
                f"desempenho do {common.fold_label(fold)} (--folds {fold}) ainda não calculado; execute a etapa "
                "'scores' para esse fold"
            )
        summaries.append(summary)
    inputs = {
        "folds": folds,
        "per_fold": [s["inputs"] for s in summaries],
        "modes": list(settings["aggregate_modes"]),
    }
    out_path = p.data / "desempenho_agregado.json"
    if common.step_done(p, "desempenho_agregado", inputs, [out_path], force):
        log.info("agregado do desempenho já calculado; pulando")
        return common.read_json(out_path)

    watch = common.Stopwatch()
    names = metric_names(settings["fmr_targets"])
    across: dict[str, dict] = {}
    for system in SYSTEMS:
        across[system] = {}
        for column in ["eer"] + [f"fnmr_at_fmr_{float(t):g}" for t in settings["fmr_targets"]]:
            mean, std, n = common.mean_std(s["metrics"][system].get(column) for s in summaries)
            across[system][column] = {"mean": mean, "std": std, "n": n}

    aggregated: dict[str, dict] = {}
    for protected_system, _reference in COMPARISONS:
        aggregated[protected_system] = {}
        loaded = [_load_bootstrap(fold_dir(cfg, fold) / "bootstrap.npz")[protected_system] for fold in folds]
        for mode in settings["aggregate_modes"]:
            if mode == "independent":
                result = aggregate_repetitions(loaded, float(settings["ci_level"]), mode="independent") \
                    if len(loaded) > 1 else None
            elif mode == "joint":
                result = _joint(cfg, folds, settings, protected_system) if len(folds) > 1 else None
            else:
                raise ValueError(f"modo de agregação desconhecido em e2.aggregate_modes: {mode!r}")
            if result is None:
                continue
            entry = {
                "mode": mode,
                "diff": {name: result.diff[name].to_dict() for name in names},
                "a": {name: result.a[name].to_dict() for name in names},
                "b": {name: result.b[name].to_dict() for name in names},
                "across": result.across,
                "meta": result.meta,
                "decision": noninferiority_from_estimate(result.diff["eer"], float(settings["delta2_eer_pp"])),
            }
            entry["decision"]["conclusion_e2"] = decision_text(entry["decision"], protected_system)
            aggregated[protected_system][mode] = entry
            diff = result.diff["eer"]
            log.info(
                "agregado (%s, modo %s): ΔEER médio = %+.4f, IC [%+.4f, %+.4f]; %s",
                SYSTEM_LABELS[protected_system], mode, diff.estimate, diff.ci_low, diff.ci_high,
                entry["decision"]["conclusion_e2"],
            )

    sweep_rows = [row for s in summaries for row in s["sweep"]]
    sweep_summary = []
    for n_bits in sorted({int(r["n_bits"]) for r in sweep_rows}):
        for system in (SECRET, STOLEN):
            selected = [r for r in sweep_rows if int(r["n_bits"]) == n_bits and r["system"] == system]
            mean, std, n = common.mean_std(r["eer"] for r in selected)
            dmean, dstd, _ = common.mean_std(r["eer_diff_vs_unprotected"] for r in selected)
            sweep_summary.append({
                "n_bits": n_bits, "template_bytes": (n_bits + 7) // 8, "system": system,
                "eer_mean": mean, "eer_std": std, "eer_diff_mean": dmean, "eer_diff_std": dstd, "n_folds": n,
            })

    result = {
        "folds": folds,
        "n_bits": int(settings["biohash_bits"]),
        "delta2_eer_pp": float(settings["delta2_eer_pp"]),
        "across": across,
        "aggregate": aggregated,
        "sweep": sweep_summary,
        "seconds": watch.seconds,
        "finished_at": common.now_iso(),
    }
    common.write_json(out_path, result)
    common.mark_step(p, "desempenho_agregado", inputs, None, watch.seconds)
    return common.read_json(out_path)
