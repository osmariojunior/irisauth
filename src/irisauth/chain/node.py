"""Nó EVM local do Hardhat controlado a partir do Python.

``HardhatNode`` é um gerenciador de contexto que inicia ``npx hardhat node`` (o
binário local ``blockchain/node_modules/.bin/hardhat``) em uma porta, espera o
JSON-RPC responder e SEMPRE encerra o processo ao sair, inclusive em caso de
exceção ou de Ctrl+C. Somente rede local: não há testnet nem mainnet.

Exemplo:
    from irisauth.chain.node import HardhatNode
    with HardhatNode(port=8545) as node:          # automine: um bloco por transação
        print(node.rpc_url)
    with HardhatNode(mining="interval", block_time_ms=1000) as node:
        ...                                       # blocos a cada 1 s (experimentos de vazão)

Uso em linha de comando (fica em primeiro plano até Ctrl+C):
    python -m irisauth.chain.node --config configs/smoke.yaml
    python -m irisauth.chain.node --config configs/smoke.yaml --mining interval --block-time-ms 500
"""
from __future__ import annotations

import argparse
import atexit
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

from irisauth.config import PROJECT_ROOT, add_config_argument, cli_errors, load_config, resolve_path, setup_logging

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_CHAIN_ID",
    "MINING_MODES",
    "NodeError",
    "HardhatNode",
    "node_from_config",
    "default_project_dir",
    "node_modules_available",
    "rpc_request",
    "rpc_alive",
    "port_in_use",
    "set_automine",
    "set_interval_mining",
    "mine_blocks",
]

log = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8545
DEFAULT_CHAIN_ID = 31337
MINING_MODES = ("auto", "interval")
_LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


class NodeError(RuntimeError):
    """Falha ao iniciar, consultar ou encerrar o nó local."""


def default_project_dir() -> Path:
    """Pasta do projeto Hardhat (``<raiz do repositório>/blockchain``)."""
    return PROJECT_ROOT / "blockchain"


def hardhat_binary(project_dir: str | os.PathLike | None = None) -> Path:
    """Caminho do executável local do Hardhat (o mesmo que ``npx hardhat`` resolve)."""
    return Path(project_dir or default_project_dir()) / "node_modules" / ".bin" / "hardhat"


def node_modules_available(project_dir: str | os.PathLike | None = None) -> bool:
    """Indica se as dependências do Hardhat estão instaladas (``npm ci`` em blockchain/)."""
    return hardhat_binary(project_dir).exists() and shutil.which("node") is not None


def rpc_request(url: str, method: str, params: Sequence[Any] = (), timeout: float = 5.0) -> Any:
    """Faz uma chamada JSON-RPC simples (biblioteca padrão) e devolve o campo ``result``.

    Raises:
        NodeError: se o nó não responder ou devolver um erro JSON-RPC.
    """
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": list(params)}).encode("utf-8")
    request = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise NodeError(f"o nó em {url} não respondeu a {method}: {exc}") from exc
    if "error" in body:
        raise NodeError(f"erro JSON-RPC em {method}: {body['error']}")
    return body.get("result")


def rpc_alive(url: str, timeout: float = 1.0) -> bool:
    """Indica se há um nó respondendo ``eth_chainId`` em ``url``."""
    try:
        rpc_request(url, "eth_chainId", timeout=timeout)
    except NodeError:
        return False
    return True


def port_in_use(host: str, port: int, timeout: float = 0.5) -> bool:
    """Indica se alguma coisa aceita conexões TCP em ``host:port``."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def set_automine(url: str, enabled: bool) -> None:
    """Liga ou desliga a mineração automática (um bloco por transação) em um nó no ar."""
    rpc_request(url, "evm_setAutomine", [bool(enabled)])


def set_interval_mining(url: str, block_time_ms: int) -> None:
    """Define a mineração por intervalo em um nó no ar (0 desliga)."""
    if block_time_ms < 0:
        raise ValueError("block_time_ms deve ser >= 0")
    rpc_request(url, "evm_setIntervalMining", [int(block_time_ms)])


def mine_blocks(url: str, count: int = 1) -> None:
    """Minera ``count`` blocos imediatamente (útil com a mineração automática desligada)."""
    if count < 1:
        raise ValueError("count deve ser >= 1")
    rpc_request(url, "hardhat_mine", [hex(int(count))])


class HardhatNode:
    """Processo ``hardhat node`` com ciclo de vida controlado.

    Args:
        port: porta TCP do JSON-RPC (padrão 8545).
        host: endereço de escuta; somente interfaces locais são aceitas.
        project_dir: pasta do projeto Hardhat (padrão ``<repo>/blockchain``).
        mining: ``"auto"`` (um bloco por transação) ou ``"interval"`` (blocos a cada
            ``block_time_ms``, as transações aguardam na mempool).
        block_time_ms: intervalo entre blocos no modo ``interval``.
        block_gas_limit: limite de gás por bloco (``None`` = padrão do hardhat.config.ts).
        chain_id: chainId esperado do nó (conferido após a partida).
        startup_timeout_s: tempo máximo de espera até o RPC responder.
        log_path: arquivo que recebe a saída do nó (padrão ``blockchain/cache/node-<porta>.log``).
        rpc_logging: se ``False`` (padrão), desliga o log de cada chamada RPC no console do
            nó, que é verboso e atrasa as medições de vazão.
        reuse_existing: se já houver um nó Hardhat respondendo na porta, usa-o em vez de
            falhar; nesse caso o nó NÃO é encerrado na saída (não foi iniciado aqui).
    """

    def __init__(
        self,
        port: int = DEFAULT_PORT,
        host: str = DEFAULT_HOST,
        project_dir: str | os.PathLike | None = None,
        mining: str = "auto",
        block_time_ms: int = 1000,
        block_gas_limit: int | None = None,
        chain_id: int = DEFAULT_CHAIN_ID,
        startup_timeout_s: float = 60.0,
        log_path: str | os.PathLike | None = None,
        rpc_logging: bool = False,
        reuse_existing: bool = False,
    ) -> None:
        if mining not in MINING_MODES:
            raise ValueError(f"mining deve ser um de {MINING_MODES} (recebido: {mining!r})")
        if host not in _LOCAL_HOSTS:
            raise ValueError(f"somente rede local é permitida (host {host!r} não é local)")
        if not 1 <= int(port) <= 65535:
            raise ValueError(f"porta inválida: {port}")
        if int(block_time_ms) <= 0:
            raise ValueError("block_time_ms deve ser > 0")
        if block_gas_limit is not None and int(block_gas_limit) <= 0:
            raise ValueError("block_gas_limit deve ser > 0")
        self.port = int(port)
        self.host = host
        self.project_dir = Path(project_dir) if project_dir is not None else default_project_dir()
        self.mining = mining
        self.block_time_ms = int(block_time_ms)
        self.block_gas_limit = int(block_gas_limit) if block_gas_limit is not None else None
        self.chain_id = int(chain_id)
        self.startup_timeout_s = float(startup_timeout_s)
        self.log_path = Path(log_path) if log_path is not None else self.project_dir / "cache" / f"node-{self.port}.log"
        self.rpc_logging = bool(rpc_logging)
        self.reuse_existing = bool(reuse_existing)
        self.owned = False
        self.client_version: str | None = None
        self.startup_ms: float | None = None
        self._process: subprocess.Popen | None = None
        self._log_file = None
        self._atexit_registered = False

    # ------------------------------------------------------------------ propriedades
    @property
    def rpc_url(self) -> str:
        """URL HTTP do JSON-RPC."""
        return f"http://{self.host}:{self.port}"

    @property
    def pid(self) -> int | None:
        """PID do processo iniciado aqui (``None`` se o nó não é nosso ou não está no ar)."""
        return self._process.pid if self._process is not None else None

    @property
    def running(self) -> bool:
        """Indica se o RPC está respondendo."""
        return rpc_alive(self.rpc_url)

    # ------------------------------------------------------------------ ciclo de vida
    def start(self) -> "HardhatNode":
        """Inicia o nó e bloqueia até o RPC responder."""
        if self._process is not None:
            raise NodeError("este nó já foi iniciado")
        if port_in_use(self.host, self.port):
            if not self.reuse_existing:
                raise NodeError(
                    f"a porta {self.port} já está em uso; encerre o processo que a ocupa "
                    "ou use reuse_existing=True para aproveitar um nó Hardhat já no ar"
                )
            self._check_identity()
            self.owned = False
            log.info("usando o nó Hardhat já em execução em %s (%s)", self.rpc_url, self.client_version)
            return self

        if not node_modules_available(self.project_dir):
            raise NodeError(
                f"Hardhat não instalado em {self.project_dir} (ou `node` fora do PATH); "
                f"rode `npm ci` dentro de {self.project_dir}"
            )
        command = [str(hardhat_binary(self.project_dir)), "node", "--hostname", self.host, "--port", str(self.port)]
        env = dict(os.environ)
        env["HARDHAT_DISABLE_TELEMETRY"] = "true"
        env["IRIS_MINING"] = self.mining
        env["IRIS_BLOCK_TIME_MS"] = str(self.block_time_ms)
        if self.block_gas_limit is not None:
            env["IRIS_BLOCK_GAS_LIMIT"] = str(self.block_gas_limit)
        else:
            env.pop("IRIS_BLOCK_GAS_LIMIT", None)

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        started = time.perf_counter()
        self._process = subprocess.Popen(
            command,
            cwd=self.project_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # grupo de processos próprio: encerramos o grupo inteiro
        )
        self.owned = True
        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True
        try:
            self._wait_until_ready()
            self._check_identity()
            if not self.rpc_logging:
                rpc_request(self.rpc_url, "hardhat_setLoggingEnabled", [False])
        except BaseException:
            self.stop()
            raise
        self.startup_ms = (time.perf_counter() - started) * 1000.0
        log.info(
            "nó Hardhat no ar em %s (pid %s, mineração %s%s, %.0f ms)",
            self.rpc_url,
            self.pid,
            self.mining,
            f" a cada {self.block_time_ms} ms" if self.mining == "interval" else "",
            self.startup_ms,
        )
        return self

    def stop(self) -> None:
        """Encerra o nó iniciado aqui (idempotente). Um nó reaproveitado não é tocado."""
        process, self._process = self._process, None
        if process is not None:
            if process.poll() is None:
                self._signal_group(process, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    log.warning("o nó (pid %s) não encerrou com SIGTERM; enviando SIGKILL", process.pid)
                    self._signal_group(process, signal.SIGKILL)
                    process.wait(timeout=10)
            deadline = time.monotonic() + 5.0
            while port_in_use(self.host, self.port, timeout=0.2) and time.monotonic() < deadline:
                time.sleep(0.05)
            log.info("nó Hardhat encerrado (pid %s)", process.pid)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        self.owned = False

    def __enter__(self) -> "HardhatNode":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------ controle em tempo de execução
    def rpc(self, method: str, params: Sequence[Any] = (), timeout: float = 5.0) -> Any:
        """Chamada JSON-RPC direta ao nó."""
        return rpc_request(self.rpc_url, method, params, timeout=timeout)

    def set_automine(self, enabled: bool) -> None:
        """Liga ou desliga a mineração automática sem reiniciar o nó."""
        set_automine(self.rpc_url, enabled)

    def set_interval_mining(self, block_time_ms: int) -> None:
        """Define a mineração por intervalo sem reiniciar o nó (0 desliga)."""
        set_interval_mining(self.rpc_url, block_time_ms)

    def mine(self, count: int = 1) -> None:
        """Minera ``count`` blocos imediatamente."""
        mine_blocks(self.rpc_url, count)

    def log_tail(self, lines: int = 20) -> str:
        """Últimas linhas do log do nó (para diagnosticar falhas de partida)."""
        try:
            content = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(content[-lines:])

    # ------------------------------------------------------------------ internos
    @staticmethod
    def _signal_group(process: subprocess.Popen, sig: int) -> None:
        try:
            os.killpg(os.getpgid(process.pid), sig)
        except (ProcessLookupError, PermissionError):
            try:
                process.send_signal(sig)
            except ProcessLookupError:
                pass

    def _wait_until_ready(self) -> None:
        assert self._process is not None
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            code = self._process.poll()
            if code is not None:
                if self._log_file is not None:
                    self._log_file.flush()
                raise NodeError(
                    f"`hardhat node` terminou durante a partida (código {code}). Log em {self.log_path}:\n"
                    f"{self.log_tail()}"
                )
            if rpc_alive(self.rpc_url, timeout=0.5):
                return
            time.sleep(0.05)
        raise NodeError(
            f"o nó não respondeu em {self.rpc_url} após {self.startup_timeout_s:.0f} s. Log em {self.log_path}:\n"
            f"{self.log_tail()}"
        )

    def _check_identity(self) -> None:
        """Confere que quem responde na porta é um nó Hardhat com o chainId esperado."""
        version = rpc_request(self.rpc_url, "web3_clientVersion")
        if not isinstance(version, str) or not version.startswith("HardhatNetwork"):
            raise NodeError(f"o serviço em {self.rpc_url} não é um nó Hardhat (clientVersion={version!r})")
        chain_id = int(rpc_request(self.rpc_url, "eth_chainId"), 16)
        if chain_id != self.chain_id:
            raise NodeError(f"chainId inesperado em {self.rpc_url}: {chain_id} (esperado {self.chain_id})")
        self.client_version = version


def _host_port_from_url(rpc_url: str) -> tuple[str, int]:
    parsed = urlparse(rpc_url)
    if parsed.scheme != "http" or parsed.hostname is None:
        raise ValueError(f"chain.rpc_url deve ser http://<host local>:<porta> (recebido: {rpc_url!r})")
    return parsed.hostname, parsed.port or DEFAULT_PORT


def node_from_config(cfg, **overrides: Any) -> HardhatNode:
    """Cria um ``HardhatNode`` a partir da seção ``chain`` da configuração.

    Chaves lidas: ``rpc_url`` (host e porta), ``chain_id``, ``project_dir``, ``mining``,
    ``block_time_ms``, ``block_gas_limit`` e ``startup_timeout_s``. Qualquer argumento de
    ``HardhatNode`` pode ser sobreposto por palavra-chave.
    """
    chain = cfg.chain
    host, port = _host_port_from_url(str(chain.rpc_url))
    params: dict[str, Any] = {
        "host": host,
        "port": port,
        "chain_id": int(chain.get("chain_id", DEFAULT_CHAIN_ID)),
        "project_dir": resolve_path(cfg, chain.get("project_dir", "blockchain")),
        "mining": chain.get("mining", "auto"),
        "block_time_ms": int(chain.get("block_time_ms", 1000)),
        "block_gas_limit": chain.get("block_gas_limit"),
        "startup_timeout_s": float(chain.get("startup_timeout_s", 60.0)),
    }
    params.update(overrides)
    return HardhatNode(**params)


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inicia o nó EVM local do Hardhat e o mantém em primeiro plano até Ctrl+C."
    )
    add_config_argument(parser)
    parser.add_argument("--mining", choices=MINING_MODES, help="modo de mineração (padrão: chain.mining)")
    parser.add_argument("--block-time-ms", type=int, help="intervalo entre blocos no modo interval")
    parser.add_argument("--port", type=int, help="porta do JSON-RPC (padrão: a de chain.rpc_url)")
    parser.add_argument("--rpc-logging", action="store_true", help="mantém o log de cada chamada RPC no arquivo de log")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    overrides: dict[str, Any] = {"rpc_logging": args.rpc_logging}
    if args.mining:
        overrides["mining"] = args.mining
    if args.block_time_ms is not None:
        overrides["block_time_ms"] = args.block_time_ms
    if args.port is not None:
        overrides["port"] = args.port
    node = node_from_config(cfg, **overrides)

    def _terminate(signum, frame):  # SIGTERM vira KeyboardInterrupt para passar pelo finally
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        with node:
            print(
                f"Nó Hardhat em {node.rpc_url} (pid {node.pid}, mineração {node.mining}). Ctrl+C para encerrar.",
                flush=True,
            )
            print(f"Log do nó: {node.log_path}", flush=True)
            while node._process is not None and node._process.poll() is None:
                time.sleep(0.5)
            raise NodeError(f"o nó terminou sozinho. Log em {node.log_path}:\n{node.log_tail()}")
    except KeyboardInterrupt:
        # O `with` já encerrou o nó (também quando a interrupção chega durante a partida).
        print("\nNó encerrado.", flush=True)
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
