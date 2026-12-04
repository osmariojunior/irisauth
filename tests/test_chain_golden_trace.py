"""Rastro dourado do caminho local do cliente (``IrisRegistryClient`` sobre o nó Hardhat).

A região cronometrada do E2 local vai do instante anterior a ``eth_sendTransaction`` até o
recibo em mãos. Qualquer requisição nova nesse trecho (uma estimativa de gás, uma consulta
de nonce, um ``eth_chainId``) mudaria a latência medida sem mudar o contrato. Este teste
põe um intermediário HTTP entre o cliente e o nó, grava os métodos JSON-RPC de ``deploy``,
``register``, ``log_verification``, ``revoke``, ``reissue`` e ``get_record`` e exige a
sequência registrada ANTES da mudança "o titular também revoga": ``eth_sendTransaction``
seguido de um único ``eth_getTransactionReceipt`` por operação, e um único ``eth_call``
por leitura (entre os dois ``eth_chainId`` que o web3.py já fazia).

Roda no nó local da porta 8545 (automine). É pulado, com o motivo, se o Hardhat não
estiver instalado ou se alguma porta de 8545 a 8549 estiver ocupada (um nó por vez); com
``IRISAUTH_REQUIRE_NODE=1`` o pulo vira falha, porque pulo não conta como aprovado.

``IRISAUTH_GOLDEN_TRACE_OUT=<arquivo>`` grava o rastro observado em JSON (usado para
guardar a execução de antes e a de depois da mudança do contrato).
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from irisauth.chain import node as chain_node

PORT = 8545
#: Portas dos nós locais do projeto: só um nó por vez nesta máquina.
NODE_PORTS = range(8545, 8550)

USER = bytes([0x11]) * 32
OTHER = bytes([0x12]) * 32
H1, H2, H3 = bytes([0x21]) * 32, bytes([0x22]) * 32, bytes([0x23]) * 32

SEND = "eth_sendTransaction[data,from,gas,to]"
RECEIPT = "eth_getTransactionReceipt"
#: Uma leitura pelo contrato do web3.py: o ``eth_call`` vem entre dois ``eth_chainId`` que a
#: própria biblioteca faz (fora da região cronometrada; já era assim antes da mudança).
READ = ["eth_chainId", "eth_call[data,to]@latest", "eth_chainId"]

#: Sequência de requisições por operação, gravada com o contrato e o cliente anteriores à
#: mudança do titular (11/11/2026). ``deploy`` com uma operadora: a primeira leitura da
#: proprietária lista as contas do nó; depois vêm a criação e um ``setOperator``.
GOLDEN: dict[str, list[str]] = {
    "deploy": ["eth_accounts", "eth_sendTransaction[data,from,gas]", RECEIPT, SEND, RECEIPT],
    "register": [SEND, RECEIPT],
    "log_verification": [SEND, RECEIPT],
    "get_record": READ,
    "revoke": [SEND, RECEIPT],
    "reissue": [SEND, RECEIPT],
    "get_record_after": READ,
}
#: Limite de gás enviado em cada ``eth_sendTransaction`` (fixo no caminho local).
GOLDEN_GAS: dict[str, list[int]] = {
    "deploy": [2_000_000, 200_000],
    "register": [200_000],
    "log_verification": [200_000],
    "revoke": [200_000],
    "reissue": [200_000],
}


def _node_unavailable(reason: str) -> None:
    """Pula com o motivo; com ``IRISAUTH_REQUIRE_NODE=1`` o pulo vira falha."""
    if os.environ.get("IRISAUTH_REQUIRE_NODE") == "1":
        pytest.fail(f"IRISAUTH_REQUIRE_NODE=1 e o nó local não pode subir: {reason}", pytrace=False)
    pytest.skip(reason)


def _listener_pid(port: int) -> str | None:
    """PID de quem escuta na porta (``lsof``), ou ``None`` se não for possível descobrir."""
    try:
        done = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    pids = done.stdout.split()
    return pids[0] if pids else None


def _node_skip_reason() -> str | None:
    if not chain_node.node_modules_available():
        return "Hardhat não instalado: rode `npm ci` em blockchain/"
    for port in NODE_PORTS:
        if chain_node.port_in_use(chain_node.DEFAULT_HOST, port):
            pid = _listener_pid(port)
            owner = f" pelo PID {pid}" if pid else " por outro processo"
            return f"porta {port} ocupada{owner}; os testes de cadeia rodam com um nó por vez (8545 a 8549 livres)"
    return None


class _Recorder:
    """Guarda, em ordem, cada requisição JSON-RPC que passou pelo intermediário."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: list[dict] = []

    def add(self, item: dict) -> None:
        with self._lock:
            self._calls.append({"method": item.get("method"), "params": item.get("params", [])})

    def take(self) -> list[dict]:
        """Devolve o que foi gravado desde a última chamada e esvazia o registro."""
        with self._lock:
            calls, self._calls = self._calls, []
        return calls


def _make_handler(upstream: str, recorder: _Recorder) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802 - nome fixado pelo http.server
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = json.loads(body)
            for item in payload if isinstance(payload, list) else [payload]:
                recorder.add(item)
            request = urllib.request.Request(upstream, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    status, answer = response.status, response.read()
            except urllib.error.HTTPError as exc:
                status, answer = exc.code, exc.read()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args) -> None:  # silencia o registro de acessos
            return

    return Handler


def _shape(call: dict) -> str:
    """Forma de uma requisição: método e, para envio e leitura, os campos presentes."""
    method, params = call["method"], call["params"]
    if method == "eth_sendTransaction":
        return f"{method}[{','.join(sorted(params[0]))}]"
    if method == "eth_call":
        return f"{method}[{','.join(sorted(params[0]))}]@{params[1]}"
    return str(method)


def _gas(calls: list[dict]) -> list[int]:
    return [int(c["params"][0]["gas"], 16) for c in calls if c["method"] == "eth_sendTransaction"]


@pytest.fixture(scope="module")
def node():
    """Nó Hardhat local (automine) na porta 8545; sempre encerrado."""
    reason = _node_skip_reason()
    if reason is not None:
        _node_unavailable(reason)
    instance = chain_node.HardhatNode(port=PORT)
    instance.start()
    try:
        yield instance
    finally:
        instance.stop()
    assert not chain_node.port_in_use(chain_node.DEFAULT_HOST, PORT), "o nó não liberou a porta ao encerrar"


@pytest.fixture()
def traced(node):
    """Cliente padrão apontado para um intermediário que grava as requisições e as repassa ao nó."""
    from irisauth.chain import IrisRegistryClient

    recorder = _Recorder()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(node.rpc_url, recorder))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, name="rastro-dourado", daemon=True)
    thread.start()
    try:
        yield IrisRegistryClient(f"http://127.0.0.1:{server.server_address[1]}"), recorder
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _run(recorder: _Recorder, steps: list[tuple[str, object]]) -> dict[str, list[dict]]:
    trace: dict[str, list[dict]] = {}
    for name, action in steps:
        recorder.take()
        action()
        trace[name] = recorder.take()
    return trace


def _dump(name: str, observed: dict[str, list[str]], gas: dict[str, list[int]]) -> None:
    target = os.environ.get("IRISAUTH_GOLDEN_TRACE_OUT")
    if not target:
        return
    path = Path(target)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[name] = {"trace": observed, "gas": gas}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def test_local_path_trace_is_the_one_recorded_before_the_holder_change(traced):
    client, recorder = traced
    trace = _run(recorder, [
        ("deploy", lambda: client.deploy(n_operators=1)),
        ("register", lambda: client.register(USER, H1)),
        ("log_verification", lambda: client.log_verification(USER, H1, True)),
        ("get_record", lambda: client.get_record(USER)),
        ("revoke", lambda: client.revoke(USER)),
        ("reissue", lambda: client.reissue(USER, H2)),
        ("get_record_after", lambda: client.get_record(USER)),
    ])
    observed = {name: [_shape(c) for c in calls] for name, calls in trace.items()}
    gas = {name: _gas(calls) for name, calls in trace.items() if _gas(calls)}
    _dump("local", observed, gas)

    assert observed == GOLDEN
    assert gas == GOLDEN_GAS
    # Região cronometrada das quatro operações: começa no envio e termina no primeiro recibo,
    # sem nenhuma outra requisição antes, no meio ou depois.
    for name in ("register", "log_verification", "revoke", "reissue"):
        assert [c["method"] for c in trace[name]] == ["eth_sendTransaction", "eth_getTransactionReceipt"]
        sent = trace[name][0]["params"][0]
        assert "nonce" not in sent and "gasPrice" not in sent and "maxFeePerGas" not in sent
    # As operações deixaram o estado esperado (o intermediário não alterou nada).
    record = client.get_record(USER)
    assert (record.status, record.version, record.template_hash) == ("Active", 2, "0x" + H2.hex())


def test_holder_path_adds_no_request_to_the_timed_region(traced):
    """Cadastro com titular e revogação pelo titular fazem as mesmas duas requisições por operação."""
    client, recorder = traced
    client.deploy(n_operators=1)
    holder = client.accounts[5]
    trace = _run(recorder, [
        ("register_with_holder", lambda: client.register(OTHER, H3, holder=holder)),
        ("get_record", lambda: client.get_record(OTHER)),
        ("revoke_by_holder", lambda: client.revoke(OTHER, sender=holder)),
    ])
    observed = {name: [_shape(c) for c in calls] for name, calls in trace.items()}
    gas = {name: _gas(calls) for name, calls in trace.items() if _gas(calls)}
    _dump("holder", observed, gas)

    assert observed == {
        "register_with_holder": GOLDEN["register"],
        "get_record": GOLDEN["get_record"],
        "revoke_by_holder": GOLDEN["revoke"],
    }
    assert gas == {"register_with_holder": [200_000], "revoke_by_holder": [200_000]}
    assert trace["revoke_by_holder"][0]["params"][0]["from"].lower() == holder.lower()
    record = client.get_record(OTHER)
    assert (record.status, record.holder) == ("Revoked", holder)
