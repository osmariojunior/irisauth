"""Medição de tempo e memória do bootstrap pareado em dados SIMULADOS.

Uso::

    python -m irisauth.metrics.benchmark --config configs/full.yaml

Simula um conjunto de pares com o mesmo formato do bloco de teste de um fold
do E1 (por padrão, o número de indivíduos de teste do primeiro fold de
``protocol.folds``, lido da partição gravada, x 2 olhos x 10 imagens; sem
partição gravada, 200 indivíduos, o bloco do perfil completo: 1.000 indivíduos
em 5 folds. Com 200 indivíduos são 18.000 pares genuínos e 7.960.000
impostores),
com escores gaussianos de dois sistemas correlacionados (o sistema B com 1%
de imagens sem template, isto é, escores ``NaN``), e mede o tempo e o pico de
memória de :func:`irisauth.metrics.bootstrap.paired_bootstrap` com os
parâmetros da seção ``e1`` da configuração. Também confere algumas réplicas
contra o cálculo ponderado direto de :mod:`irisauth.metrics.biometric`.

Os números impressos NÃO são resultados experimentais: os escores são
sorteados. O comando serve para dimensionar o tempo da análise e verificar a
instalação. Nada é gravado em disco, a menos que ``--output`` seja informado.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.metrics import biometric as bio
from irisauth.metrics import bootstrap as bs

__all__ = ["simulate_pairs", "run_benchmark", "default_test_subjects", "DEFAULT_TEST_SUBJECTS", "main"]


# Bloco de teste de um fold no perfil completo (1.000 indivíduos / 5 folds); usado quando não há partição.
DEFAULT_TEST_SUBJECTS = 200


def default_test_subjects(cfg) -> tuple[int, str]:
    """Indivíduos de teste de um fold, para dimensionar a simulação: ``(número, origem)``.

    Lê a partição gravada do primeiro fold de ``protocol.folds``
    (``irisauth.data.layout.load_split``); se ela não existir, usa
    :data:`DEFAULT_TEST_SUBJECTS`. Nunca lê dados de imagem nem escores.
    """
    from irisauth.data import layout

    fold = layout.folds(cfg)[0]
    try:
        split = layout.load_split(cfg, fold)
    except FileNotFoundError:
        return DEFAULT_TEST_SUBJECTS, "padrão (partição ausente)"
    return len(split["test_subjects"]), f"partição do {layout.rep_tag(fold)}"


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS informa bytes; Linux informa kilobytes.
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def simulate_pairs(
    n_subjects: int = 200, eyes: int = 2, images_per_class: int = 10, seed: int = 0
) -> dict[str, Any]:
    """Conjunto de pares completo no protocolo do projeto, com escores simulados.

    Genuínos: todos os pares da mesma classe (olho). Impostores: todos os pares
    entre indivíduos diferentes. Devolve ``score_a``, ``score_b`` (float32),
    ``label``, ``subj_a``, ``subj_b`` e ``n_subjects``.
    """
    rng = np.random.default_rng(seed)
    subj = np.repeat(np.arange(n_subjects), eyes * images_per_class)
    cls = np.repeat(np.arange(n_subjects * eyes), images_per_class)
    n = subj.size
    ia, ib = np.triu_indices(n, 1)
    same_class = cls[ia] == cls[ib]
    keep = same_class | (subj[ia] != subj[ib])
    ia, ib = ia[keep].astype(np.int32), ib[keep].astype(np.int32)
    label = same_class[keep].astype(np.int8)
    del same_class, keep
    sa, sb = subj[ia].astype(np.int32), subj[ib].astype(np.int32)
    quality = rng.normal(0, 0.35, n).astype(np.float32)  # efeito por imagem, comum a A e B
    subj_eff = rng.normal(0, 0.35, n_subjects).astype(np.float32)
    common = quality[ia] + quality[ib] + subj_eff[sa] + subj_eff[sb]
    score_a = (np.where(label == 1, 3.6, 0.0) + common + rng.normal(0, 1, ia.size)).astype(np.float32)
    score_b = (np.where(label == 1, 3.8, 0.0) + common + rng.normal(0, 1, ia.size)).astype(np.float32)
    failed = rng.random(n) < 0.01  # imagens sem template no sistema B
    score_b[failed[ia] | failed[ib]] = np.nan
    return {
        "score_a": score_a, "score_b": score_b, "label": label,
        "subj_a": sa, "subj_b": sb, "n_subjects": int(n_subjects),
    }


def run_benchmark(
    n_subjects: int = 200,
    eyes: int = 2,
    images_per_class: int = 10,
    n_boot: int = 1000,
    seed: int = 20261215,
    fmr_targets: Any = (0.01, 0.001),
    nan_policy: str = "reject",
    ci_level: float = 0.95,
    check_replicates: int = 3,
) -> dict[str, Any]:
    """Executa a simulação e devolve um dicionário com tempos, memória e conferência."""
    t0 = time.perf_counter()
    data = simulate_pairs(n_subjects, eyes, images_per_class, seed)
    label = data["label"]
    t_sim = time.perf_counter() - t0
    rss_before = _peak_rss_mb()
    metrics = ("eer",) + tuple(bs.fnmr_at_fmr_name(t) for t in fmr_targets)

    t1 = time.perf_counter()
    c1 = time.process_time()
    result = bs.paired_bootstrap(
        data["score_a"], data["score_b"], label, data["subj_a"], data["subj_b"],
        metrics=metrics, n_boot=n_boot, seed=seed, ci_level=ci_level,
        nan_policy=nan_policy, n_subjects=n_subjects,
    )
    t_boot = time.perf_counter() - t1
    cpu_boot = time.process_time() - c1
    rss_after = _peak_rss_mb()

    # Conferência: algumas réplicas pelo caminho ponderado direto (lento).
    mult = bs.draw_multiplicities(n_subjects, n_boot, seed)
    gen, imp = label == 1, label == 0
    max_abs_diff = 0.0
    t2 = time.perf_counter()
    rows = sorted({0, n_boot // 2, n_boot - 1})[:check_replicates]
    for key, estimates in (("score_a", result.a), ("score_b", result.b)):
        genuine, impostor = bio.split_scores(data[key], label)
        for r in rows:
            kw = dict(
                genuine_weights=mult[r][data["subj_a"][gen]],
                impostor_weights=mult[r][data["subj_a"][imp]] * mult[r][data["subj_b"][imp]],
            )
            ref = bio.eer(genuine, impostor, nan_policy, **kw)
            max_abs_diff = max(max_abs_diff, abs(ref - estimates["eer"].samples[r]))
            for target in fmr_targets:
                ref = bio.fnmr_at_fmr(genuine, impostor, target, nan_policy, **kw)
                got = estimates[bs.fnmr_at_fmr_name(target)].samples[r]
                max_abs_diff = max(max_abs_diff, abs(ref - got))
    t_check = time.perf_counter() - t2

    return {
        "simulated": True,
        "note": "escores simulados; não são resultados experimentais",
        "n_subjects": n_subjects,
        "n_images": n_subjects * eyes * images_per_class,
        "n_pairs": int(label.size),
        "n_genuine": int(gen.sum()),
        "n_impostor": int(imp.sum()),
        "n_boot": n_boot,
        "seed": seed,
        "metrics": list(metrics),
        "nan_policy": nan_policy,
        "seconds_simulation": t_sim,
        "seconds_paired_bootstrap": t_boot,
        "cpu_seconds_paired_bootstrap": cpu_boot,
        "seconds_reference_check": t_check,
        "peak_rss_mb_before_bootstrap": rss_before,
        "peak_rss_mb": rss_after,
        "checked_replicates": rows,
        "max_abs_diff_vs_reference": max_abs_diff,
        "result": result.to_dict(),
    }


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mede tempo e memória do bootstrap pareado em dados simulados "
        "(não produz resultados experimentais)."
    )
    add_config_argument(parser)
    parser.add_argument("--subjects", type=int, default=None,
                        help="indivíduos simulados (padrão: indivíduos de teste de um fold, lidos da partição "
                             "gravada; 200 sem partição)")
    parser.add_argument("--eyes", type=int, default=2, help="olhos (classes) por indivíduo")
    parser.add_argument("--images", type=int, default=10, help="imagens por classe")
    parser.add_argument("--n-boot", type=int, default=None, help="reamostragens (padrão: e1.n_boot)")
    parser.add_argument("--check-replicates", type=int, default=3,
                        help="réplicas conferidas contra o cálculo de referência (0 a 3)")
    parser.add_argument("--output", type=Path, default=None,
                        help="grava o relatório em JSON neste arquivo (opcional)")
    args = parser.parse_args(argv)
    log = setup_logging()
    cfg = load_config(args.config)
    if args.subjects:
        n_subjects, origin = int(args.subjects), "--subjects"
    else:
        n_subjects, origin = default_test_subjects(cfg)
    n_boot = args.n_boot or int(cfg.e1.n_boot)
    log.info("simulando %d indivíduos (%s) x %d olhos x %d imagens; %d reamostragens",
             n_subjects, origin, args.eyes, args.images, n_boot)
    report = run_benchmark(
        n_subjects=n_subjects, eyes=args.eyes, images_per_class=args.images, n_boot=n_boot,
        seed=int(cfg.e1.bootstrap_seed), fmr_targets=tuple(cfg.e1.fmr_targets),
        nan_policy=str(cfg.e1.nan_policy), ci_level=float(cfg.e1.ci_level),
        check_replicates=max(0, min(3, args.check_replicates)),
    )
    print("DADOS SIMULADOS — os valores abaixo não são resultados experimentais.")
    print(f"pares: {report['n_pairs']:,} (genuínos {report['n_genuine']:,}, "
          f"impostores {report['n_impostor']:,}); imagens: {report['n_images']:,}; "
          f"indivíduos: {report['n_subjects']}")
    print(f"bootstrap pareado: {report['n_boot']} reamostragens, {len(report['metrics'])} métricas, "
          f"2 sistemas: {report['seconds_paired_bootstrap']:.1f} s de relógio, "
          f"{report['cpu_seconds_paired_bootstrap']:.1f} s de CPU")
    print(f"pico de memória (RSS): {report['peak_rss_mb']:.0f} MB "
          f"(dos quais {report['peak_rss_mb_before_bootstrap']:.0f} MB já na simulação dos dados)")
    print(f"conferência de {len(report['checked_replicates'])} réplicas x 2 sistemas contra o cálculo "
          f"ponderado direto: maior diferença absoluta = {report['max_abs_diff_vs_reference']:.2e} "
          f"({report['seconds_reference_check']:.1f} s)")
    for name, est in report["result"]["diff"].items():
        print(f"  A - B em {name}: {est['estimate']:+.5f} "
              f"[{est['ci_low']:+.5f}, {est['ci_high']:+.5f}] ({est['n_valid']} réplicas válidas)")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"relatório gravado em {args.output}")
    if report["max_abs_diff_vs_reference"] > 1e-9:
        raise RuntimeError("o motor rápido divergiu do cálculo de referência")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
