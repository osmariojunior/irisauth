"""Experimento E2: template cancelável (BioHashing) e MVP em blockchain, de ponta a ponta.

Uso:
    python -m irisauth.experiments.e2_run --config configs/smoke.yaml
    python -m irisauth.experiments.e2_run --config configs/full.yaml --folds 0 1 --steps scores unlinkability
    python -m irisauth.experiments.e2_run --config configs/full.yaml --steps report
    python -m irisauth.experiments.e2_run --config configs/full.yaml --force

Etapas (``--steps``; por padrão todas, nesta ordem):

    thresholds     calibra o limiar do template protegido nos dados de validação de cada fold
    scores         (i) EER, FNMR@FMR, DET, varredura de bits e hipótese de não inferioridade
    unlinkability  (ii) desvinculação D↔sys
    lifecycle      (iii) renovabilidade, (iv) latência e (v) gás, com o MVP em um nó Hardhat local
    throughput     (vi) vazão sob carga sintética no nó Hardhat local
    report         tabelas (CSV, Markdown, LaTeX), figuras-resumo, metas e e2_summary.json

A repetição é o FOLD da validação cruzada por indivíduo (``--folds``: índices de 0 a
``n_folds - 1``, padrão ``protocol.folds``; não são as sementes dos folds). Mesmos conjuntos de
pares do E1 (``thousand_val_fold<K>`` para os limiares, ``thousand_test_fold<K>`` para os escores).

Pré-requisitos por fold: modelo treinado (``irisauth.models.train``) e embeddings do Thousand
(``irisauth.models.embed``) em ``<artifacts>/e1/fold<K>``. O modelo é conferido contra a
configuração, a partição e os pares atuais antes de qualquer etapa do fold
(``assert_model_matches_partition``): divergência é ERRO. Saídas do esquema antigo (nomes
``seed<SEED>``) também são recusadas, com a lista do que apagar. As etapas
``lifecycle`` e ``throughput`` exigem o Hardhat instalado (``npm ci`` em blockchain/) e a
porta ``e2.node_port`` livre; o nó é iniciado e encerrado pelo próprio experimento.

A execução é RETOMÁVEL: cada etapa (e cada fold dentro dela) grava um marcador com a
impressão digital das entradas e é pulada se nada mudou. ``--force`` refaz as etapas
pedidas. O progresso vai para o console e para ``<results>/e2/e2_run.log``.

Medições de tempo (lifecycle, throughput) devem ser feitas com a máquina ociosa; a carga
média do sistema é gravada junto de cada medição.
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Sequence

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.experiments import e2_common as common
from irisauth.mvp.settings import SMOKE_NOTICE, e2_settings, experiment_port, is_smoke

__all__ = ["STEPS", "run", "main"]

log = logging.getLogger(__name__)

STEPS: tuple[str, ...] = ("thresholds", "scores", "unlinkability", "lifecycle", "throughput", "report")
_CHAIN_STEPS = ("lifecycle", "throughput")


def _check_chain(cfg) -> None:
    """Falha cedo, com instrução clara, se o Hardhat não está instalado ou a porta está ocupada."""
    from irisauth.chain.node import port_in_use
    from irisauth.mvp import runtime

    if not runtime.chain_available():
        raise RuntimeError(
            "as etapas lifecycle e throughput exigem o Hardhat: rode `npm ci` dentro de blockchain/ "
            "(ou execute apenas as outras etapas com --steps)"
        )
    port = experiment_port(cfg)
    if port_in_use("127.0.0.1", port):
        raise RuntimeError(
            f"a porta {port} (e2.node_port) está ocupada; encerre o processo que a usa ou mude e2.node_port"
        )


def run(cfg, folds: Sequence[int] | None = None, steps: Sequence[str] | None = None, force: bool = False,
        embedder_factory=None) -> dict:
    """Executa as etapas pedidas do E2 e devolve um resumo por etapa.

    Args:
        cfg: configuração carregada.
        folds: índices dos folds (padrão: ``protocol.folds``); devem pertencer a ``protocol.folds``.
        steps: etapas, em qualquer ordem (padrão: todas); são executadas na ordem de ``STEPS``.
        force: refaz as etapas pedidas mesmo que as saídas existam.
        embedder_factory: ``callable(cfg, fold) -> extrator`` usado na etapa ``lifecycle`` em vez de
            carregar ``model.keras`` (modelos provisórios e testes).
    """
    folds = common.check_folds(cfg, folds)
    wanted = list(steps) if steps else list(STEPS)
    invalid = [s for s in wanted if s not in STEPS]
    if invalid:
        raise ValueError(f"etapas desconhecidas: {invalid} (válidas: {list(STEPS)})")
    ordered = [s for s in STEPS if s in wanted]
    common.refuse_old_scheme(cfg)
    if any(s in _CHAIN_STEPS for s in ordered):
        _check_chain(cfg)

    settings = e2_settings(cfg)
    log.info("E2 | perfil %s | folds %s | etapas %s | %d bits | carga do sistema %s",
             cfg.profile, folds, ordered, settings["biohash_bits"], common.load_average())
    if is_smoke(cfg):
        log.warning(SMOKE_NOTICE)
    done: dict[str, object] = {}

    if "thresholds" in ordered:
        from irisauth.mvp import thresholds

        for fold in folds:
            document = thresholds.calibrate(cfg, fold, force=force)
            block = document["by_bits"][str(int(settings["biohash_bits"]))]["scenarios"]
            scenario = str(settings["mvp"]["threshold_scenario"])
            done.setdefault("thresholds", {})[fold] = block[scenario]["thresholds"]

    if "scores" in ordered:
        from irisauth.experiments import e2_performance

        for fold in folds:
            summary = e2_performance.run_fold(cfg, fold, force=force)
            done.setdefault("scores", {})[fold] = {s: m["eer"] for s, m in summary["metrics"].items()}
        e2_performance.aggregate(cfg, folds, force=force)

    if "unlinkability" in ordered:
        from irisauth.experiments import e2_unlinkability

        for fold in folds:
            summary = e2_unlinkability.run_fold(cfg, fold, force=force)
            done.setdefault("unlinkability", {})[fold] = summary["rows"][0]["d_sys"]

    if "lifecycle" in ordered:
        from irisauth.experiments import e2_lifecycle

        for fold in folds:
            embedder = embedder_factory(cfg, fold) if embedder_factory is not None else None
            summary = e2_lifecycle.run_fold(cfg, fold, force=force, embedder=embedder)
            done.setdefault("lifecycle", {})[fold] = {k: v["rate"] for k, v in summary["rates"].items()}

    if "throughput" in ordered:
        from irisauth.experiments import e2_throughput

        result = e2_throughput.run(cfg, force=force)
        done["throughput"] = {f"{r['mining']}/{r['operation']}/{r['sending']}": r["tps_mean"] for r in result["summary"]}

    if "report" in ordered:
        from irisauth.experiments import e2_report

        summary = e2_report.build(cfg, folds)
        done["report"] = {"summary": str(common.paths(cfg).root / "e2_summary.json"),
                          "report": summary["report"], "pending_steps": summary["pending_steps"]}
        log.info("relatório do E2 em %s", summary["report"])
    return done


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m irisauth.experiments.e2_run",
        description="Experimento E2: desempenho protegido x não protegido (token secreto e comprometido), "
                    "desvinculação, renovabilidade, latência, gás e vazão do MVP em blockchain local.",
    )
    add_config_argument(parser)
    parser.add_argument("--folds", type=int, nargs="+",
                        help="índices dos folds (padrão: protocol.folds); NÃO são as sementes dos folds")
    parser.add_argument("--steps", nargs="+", choices=STEPS, metavar="ETAPA",
                        help=f"etapas a executar (padrão: todas): {', '.join(STEPS)}")
    parser.add_argument("--force", action="store_true", help="refaz as etapas pedidas mesmo que as saídas existam")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    p = common.paths(cfg)
    setup_logging(logfile=p.root / "e2_run.log")
    for noisy in ("fontTools", "matplotlib", "web3", "urllib3"):  # detalhes de bibliotecas não interessam ao log
        logging.getLogger(noisy).setLevel(logging.WARNING)
    done = run(cfg, folds=args.folds, steps=args.steps, force=args.force)
    if is_smoke(cfg):
        print(f"[{SMOKE_NOTICE}]", file=sys.stderr)
    print(f"E2 concluído (perfil {cfg.profile}): etapas {', '.join(done) or 'nenhuma'}. Saídas em {p.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
