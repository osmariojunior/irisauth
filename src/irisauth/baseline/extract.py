"""Extração dos iris codes do sistema B (open-iris) a partir do ambiente principal.

Este módulo NÃO importa o open-iris: ele lança o script autônomo
``openiris_extract.py`` com o interpretador de ``.venv-openiris`` e os caminhos
da configuração, e depois atualiza o relatório de falhas agregado.

    python -m irisauth.baseline.extract --config configs/full.yaml --dataset thousand
    python -m irisauth.baseline.extract --config configs/full.yaml --dataset all

Saída: ``<artifacts>/openiris/<dataset>/codes.npz`` (+ ``failure_report.json``,
``failures.csv``, ``shards/`` e ``extract.log`` no mesmo diretório) e
``<results>/baseline/falhas_openiris.csv``. A extração é retomável: rodar de
novo reaproveita os shards concluídos; ``--force`` refaz tudo.

Processos: ``--workers`` (padrão ``baseline.workers``, fixado em 4 para esta máquina; 2 se rodar ao
lado de um treino). SIGTERM e SIGINT recebidos por este processo são repassados ao script, que
encerra os seus trabalhadores antes de sair: nenhum processo fica órfão.
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

from irisauth.baseline.codes import (
    baseline_setting,
    codes_file,
    extract_script,
    load_codes,
    openiris_python,
    system_name,
    write_failure_summary,
)
from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data.layout import DATASETS, manifest_path

LOG = logging.getLogger("irisauth.baseline.extract")

__all__ = ["build_command", "extract_dataset", "run_child", "main"]


def run_child(command: list[str], env: dict | None = None, cwd: str | None = None, grace_s: float = 60.0) -> int:
    """Roda o script de extração e devolve o código de saída, repassando SIGTERM/SIGINT a ele.

    Se este processo recebe SIGTERM (ou Ctrl-C) enquanto o script roda, o script recebe SIGTERM (que
    encerra o pool de trabalhadores dele), é esperado por até ``grace_s`` segundos e, se ainda estiver
    vivo, é morto; então a interrupção é propagada (``KeyboardInterrupt``). Nenhum filho fica órfão.
    """
    process = subprocess.Popen(command, env=env, cwd=cwd)
    previous = None
    in_main = threading.current_thread() is threading.main_thread()
    if in_main:
        def handler(signum, _frame):
            raise KeyboardInterrupt(f"sinal {signal.Signals(signum).name}")

        previous = signal.signal(signal.SIGTERM, handler)
    try:
        return process.wait()
    except KeyboardInterrupt:
        LOG.warning("interrupção recebida: encerrando a extração (PID %d) e os trabalhadores dela", process.pid)
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    finally:
        if in_main and previous is not None:
            signal.signal(signal.SIGTERM, previous)


def build_command(
    cfg,
    dataset: str,
    *,
    limit: int | None = None,
    workers: int | None = None,
    force: bool = False,
    quality_gates: bool | None = None,
    out: Path | None = None,
) -> list[str]:
    """Monta a linha de comando do script autônomo para um subconjunto."""
    if dataset not in DATASETS:
        raise ValueError(f"subconjunto desconhecido: {dataset!r} (opções: {', '.join(DATASETS)})")
    manifest = manifest_path(cfg, dataset)
    if not manifest.is_file():
        raise FileNotFoundError(
            f"manifesto não encontrado: {manifest}. Execute: python -m irisauth.data.prepare --config <yaml>"
        )
    if quality_gates is None:
        quality_gates = bool(baseline_setting(cfg, "quality_gates"))
    system = system_name(quality_gates)
    out_path = Path(out) if out is not None else codes_file(cfg, dataset, system)
    n_workers = workers or baseline_setting(cfg, "workers") or os.cpu_count() or 1
    command = [
        str(openiris_python(cfg)), str(extract_script()),
        "--manifest", str(manifest),
        "--raw-root", str(cfg.paths.raw),
        "--out", str(out_path),
        "--dataset", dataset,
        "--workers", str(int(n_workers)),
        "--ort-threads", str(int(baseline_setting(cfg, "ort_threads"))),
        "--shard-size", str(int(baseline_setting(cfg, "shard_size"))),
        "--log", str(out_path.parent / "extract.log"),
    ]
    version = baseline_setting(cfg, "openiris_version")
    if version:
        command += ["--expect-version", str(version)]
    if limit is not None:
        command += ["--limit", str(int(limit))]
    if force:
        command.append("--force")
    if not quality_gates:
        command.append("--disable-quality-gates")
    return command


def extract_dataset(
    cfg,
    dataset: str,
    *,
    limit: int | None = None,
    workers: int | None = None,
    force: bool = False,
    quality_gates: bool | None = None,
) -> Path:
    """Extrai os iris codes de um subconjunto e devolve o caminho de ``codes.npz``.

    Lança ``RuntimeError`` se o script terminar com erro.
    """
    if quality_gates is None:
        quality_gates = bool(baseline_setting(cfg, "quality_gates"))
    system = system_name(quality_gates)
    out_path = codes_file(cfg, dataset, system)
    command = build_command(cfg, dataset, limit=limit, workers=workers, force=force, quality_gates=quality_gates)
    LOG.info("executando: %s", " ".join(command))
    env = dict(os.environ)
    # O ambiente do open-iris não deve herdar caminhos do ambiente principal.
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(name, None)
    env["PYTHONUNBUFFERED"] = "1"
    returncode = run_child(command, env=env, cwd=str(cfg.project_root))
    if returncode != 0:
        raise RuntimeError(f"a extração de {dataset!r} terminou com código {returncode} (ver mensagens acima)")
    codes = load_codes(out_path)
    LOG.info("%s: %d imagens, %d com template, %d falhas (%.2f%%)", dataset, len(codes), codes.n_ok,
             codes.n_failed, 100 * codes.failure_rate)
    summary = write_failure_summary(cfg, DATASETS, system)
    if summary is not None:
        LOG.info("relatório de falhas agregado: %s", summary)
    return out_path


@cli_errors
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Extrai os iris codes do sistema B (open-iris) para um subconjunto, usando .venv-openiris.",
    )
    add_config_argument(parser)
    parser.add_argument("--dataset", required=True, choices=[*DATASETS, "all"],
                        help="subconjunto a processar (all = thousand, interval e lamp)")
    parser.add_argument("--limit", type=int, default=None,
                        help="processa apenas as N primeiras imagens do manifesto (piloto/fumaça)")
    parser.add_argument("--workers", type=int, default=None,
                        help="processos (padrão: baseline.workers; nesta máquina 4 sozinho, 2 ao lado de um treino)")
    parser.add_argument("--force", action="store_true", help="refaz tudo, descartando shards e saída existentes")
    parser.add_argument("--no-quality-gates", action="store_true",
                        help="variante de sensibilidade sem os validadores de qualidade (sistema openiris_noqa)")
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)
    quality_gates = False if args.no_quality_gates else None
    datasets = ["thousand", "interval", "lamp"] if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        extract_dataset(cfg, dataset, limit=args.limit, workers=args.workers, force=args.force,
                        quality_gates=quality_gates)
    return 0


if __name__ == "__main__":
    sys.exit(main())
