"""Testes do gerenciador do nó Hardhat (irisauth.chain.node).

Os testes que sobem um nó usam a porta 8545 e são pulados (com o motivo) se o Hardhat
não estiver instalado ou se a porta estiver ocupada. Os de validação de parâmetros não
dependem de nada externo.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from irisauth.chain import node as chain_node
from irisauth.chain.node import HardhatNode, NodeError

REPO_ROOT = Path(__file__).resolve().parents[1]
PORT = 8545
HOST = chain_node.DEFAULT_HOST

needs_hardhat = pytest.mark.skipif(
    not chain_node.node_modules_available(),
    reason="Hardhat não instalado: rode `npm ci` em blockchain/",
)


@pytest.fixture()
def free_port():
    """Garante a porta 8545 livre antes e depois do teste."""
    if chain_node.port_in_use(HOST, PORT):
        pytest.skip(f"porta {PORT} ocupada por outro processo")
    yield PORT
    deadline = time.monotonic() + 10
    while chain_node.port_in_use(HOST, PORT) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not chain_node.port_in_use(HOST, PORT), "o teste deixou um nó rodando na porta 8545"


# ---------------------------------------------------------------------------- sem nó
def test_parameter_validation():
    with pytest.raises(ValueError, match="mining"):
        HardhatNode(mining="pow")
    with pytest.raises(ValueError, match="rede local"):
        HardhatNode(host="0.0.0.0")
    with pytest.raises(ValueError, match="porta"):
        HardhatNode(port=0)
    with pytest.raises(ValueError, match="block_time_ms"):
        HardhatNode(mining="interval", block_time_ms=0)
    with pytest.raises(ValueError, match="block_gas_limit"):
        HardhatNode(block_gas_limit=-5)
    node = HardhatNode(port=PORT)
    assert node.rpc_url == f"http://127.0.0.1:{PORT}"
    assert node.pid is None and node.owned is False
    assert node.project_dir == REPO_ROOT / "blockchain"
    assert node.log_path == REPO_ROOT / "blockchain" / "cache" / f"node-{PORT}.log"
    node.stop()  # idempotente mesmo sem ter iniciado


def test_node_from_config_reads_chain_section(tmp_path):
    from irisauth.config import load_config

    profile = tmp_path / "chain.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "_base_": str(REPO_ROOT / "configs" / "smoke.yaml"),
                "chain": {"mining": "interval", "block_time_ms": 250, "block_gas_limit": 12_000_000},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(profile)
    node = chain_node.node_from_config(cfg)
    assert (node.host, node.port, node.chain_id) == ("127.0.0.1", 8545, 31337)
    assert (node.mining, node.block_time_ms, node.block_gas_limit) == ("interval", 250, 12_000_000)
    assert node.project_dir == REPO_ROOT / "blockchain"
    assert node.startup_timeout_s == 60.0
    overridden = chain_node.node_from_config(cfg, mining="auto", reuse_existing=True)
    assert overridden.mining == "auto" and overridden.reuse_existing is True

    base = chain_node.node_from_config(load_config(REPO_ROOT / "configs" / "full.yaml"))
    assert (base.mining, base.port) == ("auto", 8545)

    with pytest.raises(ValueError, match="rpc_url"):
        chain_node._host_port_from_url("ws://127.0.0.1:8545")
    with pytest.raises(ValueError, match="rede local"):
        chain_node.node_from_config(load_config(profile, overrides={"chain": {"rpc_url": "http://example.org:8545"}}))


def test_rpc_helpers_report_absent_node():
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        unused = probe.getsockname()[1]
    url = f"http://{HOST}:{unused}"
    assert chain_node.rpc_alive(url, timeout=0.3) is False
    assert chain_node.port_in_use(HOST, unused) is False
    with pytest.raises(NodeError, match="não respondeu"):
        chain_node.rpc_request(url, "eth_chainId", timeout=0.3)
    with pytest.raises(ValueError):
        chain_node.set_interval_mining(url, -1)
    with pytest.raises(ValueError):
        chain_node.mine_blocks(url, 0)


def test_refuses_port_taken_by_something_that_is_not_hardhat(free_port):
    """Uma porta ocupada por outro serviço nunca é confundida com um nó Hardhat."""
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((HOST, free_port))
        listener.listen(1)
        with pytest.raises(NodeError, match="já está em uso"):
            HardhatNode(port=free_port).start()
        reusing = HardhatNode(port=free_port, reuse_existing=True)
        with pytest.raises(NodeError):
            reusing.start()  # não responde JSON-RPC: não é um nó Hardhat
        assert reusing.owned is False


def test_missing_node_modules_is_reported(tmp_path, free_port):
    assert chain_node.node_modules_available(tmp_path) is False
    with pytest.raises(NodeError, match="npm ci"):
        HardhatNode(port=free_port, project_dir=tmp_path).start()


# ---------------------------------------------------------------------------- com nó
@needs_hardhat
def test_start_and_stop_automine(free_port):
    node = HardhatNode(port=free_port)
    with node as running:
        assert running is node
        assert node.owned is True and isinstance(node.pid, int)
        assert node.running
        assert node.client_version.startswith("HardhatNetwork")
        assert node.startup_ms > 0
        assert int(node.rpc("eth_chainId"), 16) == 31337
        assert node.rpc("hardhat_getAutomine") is True
        assert len(node.rpc("eth_accounts")) == 20
        assert int(node.rpc("eth_getBlockByNumber", ["latest", False])["gasLimit"], 16) == 30_000_000
        with pytest.raises(NodeError, match="já foi iniciado"):
            node.start()
        pid = node.pid
        # Controle da mineração em tempo de execução.
        before = int(node.rpc("eth_blockNumber"), 16)
        node.mine(3)
        assert int(node.rpc("eth_blockNumber"), 16) == before + 3
        node.set_automine(False)
        assert node.rpc("hardhat_getAutomine") is False
        node.set_automine(True)
    assert node.pid is None and node.owned is False
    assert not node.running
    assert not chain_node.port_in_use(HOST, free_port)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # o processo realmente terminou
    node.stop()  # idempotente
    assert node.log_path.is_file()


@needs_hardhat
def test_interval_mining_from_startup(free_port):
    with HardhatNode(port=free_port, mining="interval", block_time_ms=200, block_gas_limit=12_000_000) as node:
        assert node.rpc("hardhat_getAutomine") is False
        first = int(node.rpc("eth_blockNumber"), 16)
        deadline = time.monotonic() + 10
        while int(node.rpc("eth_blockNumber"), 16) < first + 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert int(node.rpc("eth_blockNumber"), 16) >= first + 2  # blocos minerados sem transações
        assert int(node.rpc("eth_getBlockByNumber", ["latest", False])["gasLimit"], 16) == 12_000_000


@needs_hardhat
def test_node_is_stopped_when_the_body_raises(free_port):
    node = HardhatNode(port=free_port)
    with pytest.raises(RuntimeError, match="falha simulada"):
        with node:
            pid = node.pid
            raise RuntimeError("falha simulada")
    assert not chain_node.port_in_use(HOST, free_port)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@needs_hardhat
def test_startup_failure_is_reported_with_log(free_port, tmp_path):
    """Se o `hardhat node` morre na partida, o erro traz o final do log e nada fica rodando."""
    # Projeto sem hardhat.config.ts: o Hardhat instalado sai com erro imediatamente.
    broken = tmp_path / "projeto-sem-config"
    broken.mkdir()
    (broken / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    (broken / "node_modules").symlink_to(REPO_ROOT / "blockchain" / "node_modules", target_is_directory=True)
    node = HardhatNode(port=free_port, project_dir=broken, log_path=tmp_path / "node.log")
    with pytest.raises(NodeError, match="terminou durante a partida") as err:
        node.start()
    assert "HHE3" in str(err.value) or "config" in str(err.value).lower()
    assert node.pid is None and node.owned is False
    assert not chain_node.port_in_use(HOST, free_port)


@needs_hardhat
def test_cli_runs_in_foreground_until_sigint(free_port, tmp_path):
    process = subprocess.Popen(
        [sys.executable, "-m", "irisauth.chain.node", "--config", str(REPO_ROOT / "configs" / "smoke.yaml"),
         "--mining", "interval", "--block-time-ms", "500"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=tmp_path,
    )
    url = f"http://{HOST}:{free_port}"
    lines: list[str] = []
    try:
        # A CLI imprime a linha "Nó Hardhat em ..." só depois de o nó estar pronto.
        while True:
            line = process.stdout.readline()
            assert line, "a CLI terminou antes de o nó subir:\n" + "".join(lines)
            lines.append(line)
            if "Nó Hardhat em" in line:
                break
        assert chain_node.rpc_alive(url, timeout=2.0)
        assert chain_node.rpc_request(url, "hardhat_getAutomine") is False
        process.send_signal(signal.SIGINT)
        rest, _ = process.communicate(timeout=60)
        output = "".join(lines) + rest
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    assert process.returncode == 0, output
    assert f"Nó Hardhat em {url}" in output
    assert not chain_node.rpc_alive(url, timeout=0.5)
