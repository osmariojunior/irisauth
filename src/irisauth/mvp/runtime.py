"""Nó EVM local e implantação do contrato para o MVP e para o experimento E2.

O estado de um nó Hardhat vive só na memória: a cada partida do nó o contrato
precisa ser implantado de novo. Este módulo reúne o que o CLI e o experimento
precisam para isso:

* :func:`local_chain`: gerenciador de contexto que sobe um nó em uma porta, implanta o
  ``IrisRegistry`` e SEMPRE encerra o nó ao sair (uso: experimento, testes, ``demo``);
* :func:`run_node_foreground`: nó + implantação em primeiro plano até Ctrl+C/SIGTERM;
* :func:`start_background_node` / :func:`stop_background_node`: o mesmo em segundo
  plano, com arquivo de estado (PID) em ``<artifacts>/e2/mvp``;
* :func:`connect`: cliente apontado para a implantação atual de uma porta.

Somente rede local (127.0.0.1). A porta padrão do MVP é a de ``chain.rpc_url``; o
experimento usa ``e2.node_port`` para não interferir em um nó do MVP que esteja no ar.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

from irisauth.mvp.settings import mvp_dir

__all__ = [
    "config_port",
    "rpc_url_for",
    "deployment_file",
    "node_state_file",
    "chain_available",
    "local_chain",
    "connect",
    "run_node_foreground",
    "start_background_node",
    "stop_background_node",
    "background_node_state",
]

log = logging.getLogger(__name__)

_HOST = "127.0.0.1"


def config_port(cfg) -> int:
    """Porta do nó definida em ``chain.rpc_url``."""
    parsed = urlparse(str(cfg.chain.rpc_url))
    return int(parsed.port or 8545)


def rpc_url_for(cfg, port: int | None = None) -> str:
    """URL do JSON-RPC local na porta dada (padrão: a de ``chain.rpc_url``)."""
    return f"http://{_HOST}:{int(port) if port is not None else config_port(cfg)}"


def deployment_file(cfg, port: int | None = None) -> Path:
    """Arquivo de implantação usado para a porta.

    Na porta de ``chain.rpc_url`` é o próprio ``chain.deployment`` (compartilhado com
    ``irisauth.chain.client`` e com a aplicação); em outras portas fica em
    ``<artifacts>/e2/mvp/deployment_<porta>.json``.
    """
    from irisauth.chain.client import deployment_path_from_config

    if port is None or int(port) == config_port(cfg):
        return deployment_path_from_config(cfg)
    return mvp_dir(cfg) / f"deployment_{int(port)}.json"


def node_state_file(cfg, port: int | None = None) -> Path:
    """Arquivo de estado (PID, URL, contrato) do nó em segundo plano da porta."""
    return mvp_dir(cfg) / f"node_{int(port) if port is not None else config_port(cfg)}.json"


def chain_available() -> bool:
    """Indica se o Hardhat está instalado (``npm ci`` em blockchain/) e há ``node`` no PATH."""
    from irisauth.chain.node import node_modules_available

    return node_modules_available()


def _client_for(cfg, port: int | None, **overrides: Any):
    from irisauth.chain.client import DEFAULT_GAS_LIMIT, IrisRegistryClient
    from irisauth.config import resolve_path

    chain = cfg.chain
    params: dict[str, Any] = {
        "project_dir": resolve_path(cfg, chain.get("project_dir", "blockchain")),
        "gas_limit": int(chain.get("gas_limit", DEFAULT_GAS_LIMIT)),
        "receipt_timeout_s": float(chain.get("receipt_timeout_s", 60.0)),
        "receipt_poll_ms": float(chain.get("receipt_poll_ms", 2.0)),
        "chain_id": int(chain.get("chain_id", 31337)),
    }
    params.update(overrides)
    return IrisRegistryClient(rpc_url_for(cfg, port), **params)


def connect(cfg, port: int | None = None):
    """Cliente do contrato implantado no nó da porta (lê o arquivo de implantação).

    Raises:
        RuntimeError: se o nó não responde ou não há implantação válida nele, com a
            instrução de como subir o nó.
    """
    from irisauth.chain.client import ChainError
    from irisauth.chain.node import rpc_alive

    url = rpc_url_for(cfg, port)
    hint = (
        f"suba o nó local com: python -m irisauth.mvp.cli --config {cfg.config_path} up"
        + (f" --port {int(port)}" if port is not None and int(port) != config_port(cfg) else "")
    )
    if not rpc_alive(url):
        raise RuntimeError(f"nenhum nó EVM respondendo em {url}; {hint}")
    client = _client_for(cfg, port)
    client.check_connection()
    path = deployment_file(cfg, port)
    if not path.is_file():
        raise RuntimeError(f"não há implantação registrada para {url} ({path}); {hint}")
    try:
        client.attach_deployment(path)
    except ChainError as exc:
        raise RuntimeError(f"implantação de {path} inválida para o nó em {url}: {exc}; {hint}") from exc
    return client


def _node(cfg, port: int | None, mining: str | None, block_time_ms: int | None, log_path=None, **extra: Any):
    from irisauth.chain.node import node_from_config

    overrides: dict[str, Any] = {"host": _HOST, "port": int(port) if port is not None else config_port(cfg)}
    if mining is not None:
        overrides["mining"] = mining
    if block_time_ms is not None:
        overrides["block_time_ms"] = int(block_time_ms)
    if log_path is not None:
        overrides["log_path"] = log_path
    overrides.update(extra)
    return node_from_config(cfg, **overrides)


@contextmanager
def local_chain(
    cfg,
    port: int | None = None,
    *,
    mining: str | None = None,
    block_time_ms: int | None = None,
    n_operators: int | None = None,
    save_deployment: bool = False,
    log_path: str | os.PathLike | None = None,
) -> Iterator[tuple[Any, Any]]:
    """Sobe um nó Hardhat NOVO na porta, implanta o contrato e encerra o nó ao sair.

    Yields:
        ``(node, client)``: o ``HardhatNode`` e um ``IrisRegistryClient`` com o contrato
        recém-implantado e ``n_operators`` contas operadoras (padrão: ``chain.n_operators``).

    A porta precisa estar livre: um nó já no ar não é reaproveitado, para que cada
    medição parta de uma cadeia vazia e de um modo de mineração conhecido.
    """
    node = _node(cfg, port, mining, block_time_ms, log_path=log_path)
    node.start()
    try:
        client = _client_for(cfg, node.port)
        operators = int(n_operators if n_operators is not None else cfg.chain.get("n_operators", 1))
        target = deployment_file(cfg, node.port) if save_deployment else None
        client.deploy(n_operators=operators, save_to=target)
        yield node, client
    finally:
        node.stop()
        if save_deployment:
            deployment_file(cfg, node.port).unlink(missing_ok=True)


# ---------------------------------------------------------------------------- nó persistente (CLI)
def run_node_foreground(
    cfg, port: int | None = None, mining: str | None = None, block_time_ms: int | None = None
) -> int:
    """Nó + implantação em primeiro plano; bloqueia até Ctrl+C ou SIGTERM e encerra o nó.

    Grava o arquivo de implantação e o arquivo de estado da porta, e os remove ao sair.
    """
    from irisauth.chain.node import NodeError

    def _terminate(signum, frame):  # SIGTERM segue o mesmo caminho do Ctrl+C
        raise KeyboardInterrupt

    state_path = node_state_file(cfg, port)
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        with local_chain(cfg, port, mining=mining, block_time_ms=block_time_ms, save_deployment=True) as (node, client):
            state = {
                "pid": os.getpid(),
                "node_pid": node.pid,
                "rpc_url": node.rpc_url,
                "port": node.port,
                "mining": node.mining,
                "contract": client.address,
                "owner": client.owner,
                "operators": list(client.operators),
                "deployment": str(deployment_file(cfg, node.port)),
                "node_log": str(node.log_path),
                "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            print(f"Nó Hardhat em {node.rpc_url} (mineração {node.mining}); contrato em {client.address}.", flush=True)
            print("O estado da cadeia existe só enquanto este processo estiver no ar. Ctrl+C para encerrar.", flush=True)
            while node._process is not None and node._process.poll() is None:
                time.sleep(0.5)
            raise NodeError(f"o nó terminou sozinho. Log em {node.log_path}:\n{node.log_tail()}")
    except KeyboardInterrupt:
        print("\nNó encerrado.", flush=True)
        return 0
    finally:
        state_path.unlink(missing_ok=True)
        signal.signal(signal.SIGTERM, previous)


def _process_alive(pid: int) -> bool:
    """Indica se o processo existe (um filho já terminado é recolhido e conta como morto)."""
    try:
        finished, _status = os.waitpid(pid, os.WNOHANG)
        if finished == pid:
            return False
    except ChildProcessError:
        pass  # não é filho deste processo: vale o teste com o sinal 0
    except OSError:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def background_node_state(cfg, port: int | None = None) -> dict | None:
    """Estado do nó em segundo plano da porta, se o processo ainda existir (senão ``None``)."""
    path = node_state_file(cfg, port)
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        alive = _process_alive(int(state["pid"]))
    except (OSError, ValueError, KeyError):
        return None
    return state if alive else None


def start_background_node(
    cfg, port: int | None = None, mining: str | None = None, block_time_ms: int | None = None,
    timeout_s: float = 90.0,
) -> dict:
    """Sobe o nó (com o contrato implantado) em segundo plano e devolve o seu estado.

    O processo filho executa ``python -m irisauth.mvp.cli ... node`` em sessão própria e
    continua no ar depois que este processo termina; encerre com
    :func:`stop_background_node` (``python -m irisauth.mvp.cli --config <yaml> down``).
    Se já houver um nó deste MVP no ar na porta, ele é reaproveitado.
    """
    from irisauth.chain.node import port_in_use

    state = background_node_state(cfg, port)
    if state is not None:
        return state
    actual = int(port) if port is not None else config_port(cfg)
    if port_in_use(_HOST, actual):
        raise RuntimeError(
            f"a porta {actual} já está em uso por outro processo que não é o nó deste MVP; "
            "encerre-o ou escolha outra porta com --port"
        )
    directory = mvp_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / f"node_{actual}.out"
    command = [sys.executable, "-m", "irisauth.mvp.cli", "--config", str(cfg.config_path), "--port", str(actual), "node"]
    if mining is not None:
        command += ["--mining", mining]
    if block_time_ms is not None:
        command += ["--block-time-ms", str(int(block_time_ms))]
    with open(log_path, "w", encoding="utf-8") as out:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
        )
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        state = background_node_state(cfg, actual)
        if state is not None and int(state.get("pid", -1)) == process.pid:
            return state
        if process.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"o nó em segundo plano terminou na partida (código {process.returncode}):\n{tail}")
        time.sleep(0.1)
    process.terminate()
    raise RuntimeError(f"o nó em segundo plano não ficou pronto em {timeout_s:.0f} s (log em {log_path})")


def stop_background_node(cfg, port: int | None = None, timeout_s: float = 30.0) -> bool:
    """Encerra o nó em segundo plano da porta; devolve ``False`` se não havia nenhum."""
    from irisauth.chain.node import port_in_use

    state = background_node_state(cfg, port)
    if state is None:
        node_state_file(cfg, port).unlink(missing_ok=True)
        return False
    pid = int(state["pid"])
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if not _process_alive(pid):
            break
        time.sleep(0.1)
    else:
        log.warning("o processo %d não encerrou com SIGTERM; enviando SIGKILL", pid)
        # O nó Hardhat roda em um grupo de processos próprio: encerrar os dois.
        for target in (pid, state.get("node_pid")):
            if target is None:
                continue
            try:
                os.killpg(os.getpgid(int(target)), signal.SIGKILL)
            except OSError:
                pass
    actual = int(state.get("port", port if port is not None else config_port(cfg)))
    waited = time.monotonic() + 5.0
    while port_in_use(_HOST, actual, timeout=0.2) and time.monotonic() < waited:
        time.sleep(0.05)
    node_state_file(cfg, actual).unlink(missing_ok=True)
    return True
