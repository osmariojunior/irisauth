"""Lançador da aplicação de demonstração.

Uso:
    python -m irisauth.app --config configs/smoke.yaml                # abre o navegador
    python -m irisauth.app --config configs/smoke.yaml --start-node   # sobe também o nó local
    python -m irisauth.app --config configs/smoke.yaml --headless     # sem abrir o navegador
    python -m irisauth.app --config configs/smoke.yaml --check        # só confere os pré-requisitos
    python -m irisauth.app --config configs/full.yaml --fold 2        # modelo de outro fold (0 a n_folds - 1)

O lançador inicia o servidor do Streamlit como processo filho, somente na máquina local
(``app.host``, ``app.port``), com a telemetria desligada, espera o servidor responder em
``/_stcore/health`` e fica em primeiro plano até Ctrl+C ou SIGTERM. Com ``--start-node``
ele sobe o nó Hardhat da demonstração (``app.node_port``) com o contrato implantado e o
ENCERRA ao sair, se foi este processo que o iniciou.

Para o roteiro completo (dados, modelo, calibração, nó e aplicação) use
``scripts/run_demo.sh``. A interface também tem um botão para subir o nó.

A aplicação carrega o modelo do fold ``--fold`` (padrão ``app.fold`` = 0; índice do fold, não a
semente) e sugere usuários de demonstração do bloco de TESTE desse fold.
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

from irisauth.app.options import MAIN_SCRIPT, AppOptions, add_runtime_arguments, refuse_old_seed
from irisauth.app.settings import app_fold, app_settings
from irisauth.config import cli_errors, load_config, setup_logging

__all__ = ["HEALTH_PATH", "LOCAL_HOSTS", "build_parser", "streamlit_command", "health_url", "wait_for_health", "main"]

log = logging.getLogger("irisauth.app.launcher")

#: Rota de saúde do servidor do Streamlit.
HEALTH_PATH = "/_stcore/health"
#: A aplicação só escuta em interfaces locais: ela mostra imagens de íris e opera o nó.
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")

#: Tema sóbrio e claro (os mesmos valores estão em .streamlit/config.toml).
_THEME = {
    "theme.base": "light",
    "theme.primaryColor": "#2f5d8a",
    "theme.backgroundColor": "#ffffff",
    "theme.secondaryBackgroundColor": "#f3f5f8",
    "theme.textColor": "#1f2933",
    "theme.font": "sans-serif",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m irisauth.app",
        description="Aplicação de demonstração do MVP: cadastro, verificação, revogação, reemissão e auditoria "
                    "de autenticação por íris com template cancelável e blockchain local.",
    )
    add_runtime_arguments(parser, config_required=True)
    parser.add_argument("--host", help="endereço local de escuta (padrão: app.host)")
    parser.add_argument("--port", type=int, help="porta HTTP da aplicação (padrão: app.port)")
    parser.add_argument("--headless", action="store_true", help="não abre o navegador")
    parser.add_argument(
        "--start-node", action="store_true",
        help="sobe o nó Hardhat local com o contrato implantado e o encerra ao sair",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="apenas confere os pré-requisitos (dados, modelo, limiar, nó, contrato) e sai com código 0 ou 1",
    )
    parser.add_argument(
        "--streamlit-option", action="append", default=[], metavar="CHAVE=VALOR",
        help="opção extra do Streamlit, por exemplo server.maxUploadSize=20 (pode repetir)",
    )
    return parser


def streamlit_command(
    options: AppOptions, host: str, port: int, headless: bool, max_upload_mb: int = 10,
    extra: Sequence[str] = (),
) -> list[str]:
    """Linha de comando do ``streamlit run`` usada pelo lançador."""
    flags = {
        "server.address": host,
        "server.port": str(int(port)),
        "server.headless": "true" if headless else "false",
        "server.showEmailPrompt": "false",   # sem pergunta interativa na primeira execução
        "server.fileWatcherType": "none",
        "server.runOnSave": "false",
        "server.maxUploadSize": str(int(max_upload_mb)),
        "browser.gatherUsageStats": "false",  # sem telemetria
        "browser.serverAddress": host,
        "client.toolbarMode": "minimal",
        **_THEME,
    }
    for item in extra:
        key, separator, value = str(item).partition("=")
        if not separator or not key.strip():
            raise ValueError(f"opção do Streamlit inválida: {item!r} (use CHAVE=VALOR)")
        flags[key.strip().lstrip("-")] = value.strip()
    command = [sys.executable, "-m", "streamlit", "run", str(MAIN_SCRIPT)]
    for key, value in flags.items():
        command += [f"--{key}", value]
    return command + ["--", *options.to_script_args()]


def health_url(host: str, port: int) -> str:
    """URL da rota de saúde do servidor."""
    shown = f"[{host}]" if ":" in host else host
    return f"http://{shown}:{int(port)}{HEALTH_PATH}"


def _healthy(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200 and response.read().strip() == b"ok"
    except (urllib.error.URLError, OSError, ValueError):
        return False


def wait_for_health(url: str, timeout_s: float, process: subprocess.Popen | None = None) -> bool:
    """Espera a rota de saúde responder ``ok``; devolve ``False`` no tempo limite ou se o processo terminar."""
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            return False
        if _healthy(url):
            return True
        time.sleep(0.2)
    return False


def _check(options: AppOptions) -> int:
    """Imprime os pré-requisitos da demonstração; código 0 se todos estiverem atendidos."""
    from irisauth.app.backend import Backend

    backend = Backend(options)
    items = backend.readiness()
    print(f"Perfil {backend.profile} ({backend.fold_label}, semente do fold {backend.fold_seed}); "
          f"nó em {backend.rpc_url}")
    for item in items:
        print(f"  [{'ok' if item['ok'] else 'FALTA'}] {item['item']}: {item['detail']}")
        if item["fix"]:
            print(f"         como resolver: {item['fix']}")
    warning = backend.model_info().partition_warning
    if warning:
        print(f"  [AVISO] {warning}")
    backend.close()
    return 0 if all(item["ok"] for item in items) else 1


def _terminate(process: subprocess.Popen, timeout_s: float = 15.0) -> None:
    """Encerra o servidor do Streamlit (SIGTERM e, se preciso, SIGKILL)."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        log.warning("o servidor (pid %s) não encerrou com SIGTERM; enviando SIGKILL", process.pid)
        process.kill()
        process.wait(timeout=timeout_s)


@cli_errors
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging("INFO")
    refuse_old_seed(args.old_seed)
    cfg = load_config(args.config)
    settings = app_settings(cfg)
    if args.fold is not None:
        app_fold(cfg, args.fold)  # recusa na partida um fold fora do protocolo
    options = AppOptions(
        config_path=Path(cfg.config_path), fold=args.fold, node_port=args.node_port, device=args.device,
        operating_point=args.operating_point,
    )
    if args.check:
        return _check(options)

    from irisauth.chain.node import port_in_use
    from irisauth.mvp import runtime

    host = str(args.host or settings["host"])
    port = int(args.port if args.port is not None else settings["port"])
    if host not in LOCAL_HOSTS:
        raise ValueError(
            f"host {host!r} não é local: a aplicação mostra imagens de íris e opera o nó, por isso só "
            f"escuta em {', '.join(LOCAL_HOSTS)}"
        )
    if port_in_use(host, port):
        raise RuntimeError(
            f"a porta {port} já está em uso; encerre o processo que a ocupa ou escolha outra com --port"
        )
    node_port = int(args.node_port if args.node_port is not None else settings["node_port"])
    timeout_s = float(settings["startup_timeout_s"])

    def _interrupt(signum, frame):  # SIGTERM segue o mesmo caminho do Ctrl+C
        raise KeyboardInterrupt

    started_node = False
    process: subprocess.Popen | None = None
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        if args.start_node:
            started_node = runtime.background_node_state(cfg, node_port) is None
            state = runtime.start_background_node(cfg, node_port, timeout_s=timeout_s)
            log.info("nó local em %s; contrato IrisRegistry em %s", state["rpc_url"], state["contract"])
        command = streamlit_command(
            options, host, port, headless=args.headless, max_upload_mb=int(settings["max_upload_mb"]),
            extra=args.streamlit_option,
        )
        env = dict(os.environ, **options.to_env())
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        process = subprocess.Popen(command, cwd=str(cfg.project_root), env=env, stdin=subprocess.DEVNULL)
        url = health_url(host, port)
        if not wait_for_health(url, timeout_s, process):
            code = process.poll()
            _terminate(process)
            raise RuntimeError(
                f"o servidor da aplicação terminou na partida (código {code})" if code is not None
                else f"o servidor da aplicação não respondeu em {url} após {timeout_s:.0f} s"
            )
        print(f"Aplicação no ar em http://{host}:{port} (perfil {cfg.profile}). Ctrl+C para encerrar.", flush=True)
        return int(process.wait() or 0)
    except KeyboardInterrupt:
        print("\nEncerrando a aplicação.", flush=True)
        return 0
    finally:
        if process is not None:
            _terminate(process)
        if started_node:
            runtime.stop_background_node(cfg, node_port)
            log.info("nó local encerrado")
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
