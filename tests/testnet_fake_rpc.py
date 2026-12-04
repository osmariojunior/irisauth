"""Servidor JSON-RPC falso para os testes da etapa em testnet (não contém testes).

``FakeRpc`` é um servidor HTTP da biblioteca padrão em ``127.0.0.1``, porta efêmera, que
simula UM operador de uma rede. Vários operadores são várias instâncias: instâncias do
mesmo chain ID devolvem os mesmos hashes de bloco, e por isso concordam em ``finalized``
até um teste mandar o contrário. Ele fala HTTP puro em loopback, o que a regra de URL de
produção aceita (``irisauth.chain.networks.assert_endpoint_url``); não há desvio de trava:
para um comando passar, o servidor tem de responder o chain ID e os marcos fixados da rede,
e é isso que ele faz por padrão.

A interface é FIXA (seção 7 do projeto da testnet): as outras unidades só registram roteiros
nos próprios arquivos de teste, com ``on(...)``, e ninguém reabre este arquivo.

Respostas embutidas: ``eth_chainId``, ``web3_clientVersion``, ``eth_blockNumber``,
``eth_getBlockByNumber`` (``latest``, ``finalized`` e por número), ``eth_getBalance``,
``eth_getTransactionCount``, ``eth_getCode``, ``eth_feeHistory``, ``eth_getTransactionByHash``
e ``eth_getTransactionReceipt`` (do que ``accept_raw`` guardou). Todo outro método devolve
-32601 até um teste registrar o roteiro: ``eth_estimateGas``, ``eth_call``, ``eth_getLogs`` e
recibos com logs do ABI são escritos por quem precisa deles.

Exemplo:
    from testnet_fake_rpc import FakeRpc, FakeRpcError

    with FakeRpc(560048, operator="Allnodes") as send, FakeRpc(560048, operator="ethPandaOps") as witness:
        send.set_account("0xf39F...2266", balance=10**18)
        send.on("eth_estimateGas", "0x5208")
        send.fail("eth_getBalance", http=429, headers={"Retry-After": "1"})   # a próxima falha
        send.accept_raw()                                                      # passa a aceitar brutos
        ...                                                                    # código sob teste usa send.url
        assert [r["method"] for r in send.requests][-2:] == ["eth_chainId", "eth_sendRawTransaction"]

Roteiros (``on``): o manipulador recebe a lista ``params`` e devolve o ``result``; para
devolver erro JSON-RPC levanta ``FakeRpcError(código, mensagem, data)``; para falha HTTP,
``FakeHttpError(status, corpo, cabeçalhos)``; para cair na resposta embutida devolve
``FakeRpc.DEFAULT``. Um valor que não é função é devolvido como ``result`` fixo.
"""
from __future__ import annotations

import itertools
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping, Sequence

from eth_account import Account
from eth_account.typed_transactions import TypedTransaction
from eth_utils import keccak, to_checksum_address
from hexbytes import HexBytes
from web3.utils.address import get_create_address

from irisauth.chain.networks import PINNED_CHECKPOINTS

__all__ = ["DEFAULT", "FakeHttpError", "FakeRpc", "FakeRpcError"]

#: Devolvido por um manipulador de ``on`` para cair na resposta embutida do servidor.
DEFAULT = object()
#: Contador global: a chave ``"n"`` dos registros ordena as requisições entre instâncias.
_SEQUENCE = itertools.count(1)
_ZERO_BLOOM = "0x" + "00" * 256
_ZERO_HASH = "0x" + "00" * 32


class FakeRpcError(Exception):
    """Erro JSON-RPC que um manipulador de ``on`` quer devolver (``code``, ``message``, ``data``)."""

    def __init__(self, code: int, message: str = "", data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class FakeHttpError(Exception):
    """Falha HTTP que um manipulador de ``on`` quer devolver (``status``, ``body``, ``headers``)."""

    def __init__(self, status: int, body: str = "falha simulada", headers: Mapping[str, str] | None = None) -> None:
        super().__init__(body)
        self.status = status
        self.body = body
        self.headers = dict(headers or {})


class _DropConnection(Exception):
    """Fecha a conexão sem responder (uso interno)."""


def _to_int(value: Any) -> int:
    if isinstance(value, str):
        return int(value, 16) if value.lower().startswith("0x") else int(value)
    return int(value)


def _reserve_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], fake: "FakeRpc") -> None:
        self.fake = fake
        self.connections: set[socket.socket] = set()
        self.connections_lock = threading.Lock()
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # conexão persistente, como a de um provedor real
    server: _Server

    def setup(self) -> None:
        super().setup()
        with self.server.connections_lock:
            self.server.connections.add(self.connection)

    def finish(self) -> None:
        with self.server.connections_lock:
            self.server.connections.discard(self.connection)
        try:
            super().finish()
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - assinatura da biblioteca padrão
        return

    def do_POST(self) -> None:  # noqa: N802 - nome exigido pela biblioteca padrão
        fake = self.server.fake
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"null")
        except (ValueError, OSError):
            self._reply(400, "corpo inválido", {}, json_body=False)
            return
        fake._note_path(self.path)
        try:
            if isinstance(payload, list):
                body = [fake._dispatch(item) for item in payload]
            else:
                body = fake._dispatch(payload)
        except _DropConnection:
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return
        except FakeHttpError as exc:
            self._reply(exc.status, exc.body, exc.headers, json_body=False)
            return
        status, headers = 200, {}
        if isinstance(body, dict) and "_http" in body:
            status, headers = body.pop("_http")
        self._reply(status, body, headers, json_body=True)

    def _reply(self, status: int, body: Any, headers: Mapping[str, str], *, json_body: bool) -> None:
        data = json.dumps(body).encode("utf-8") if json_body else str(body).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json" if json_body else "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            for name, value in headers.items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            self.close_connection = True


class FakeRpc:
    """Um operador simulado de uma rede; contexto (``with``) ou ``start()``/``stop()``.

    Args:
        chain_id: chain ID que o servidor responde (pode mudar com ``set_chain_id``).
        checkpoints: mapa altura -> hash dos blocos de marco que o servidor serve. ``None``
            (padrão) usa os marcos fixados da rede em ``irisauth.chain.networks``; um mapa
            vazio não serve marco algum com o hash fixado (as alturas pedidas ganham hash
            sintético, o que um guarda vê como marco divergente).
        operator: nome do operador simulado (aparece em ``web3_clientVersion``).

    Attributes:
        url: ``"http://127.0.0.1:<porta efêmera>"``, válida desde a construção.
        requests: registro em ordem, um por chamada JSON-RPC: ``{"n", "t", "method", "params"}``
            (``n`` cresce entre todas as instâncias; ``t`` é ``time.perf_counter()``).
        paths: caminho HTTP de cada requisição recebida (para testes de sigilo da URL).
        base_fee_wei, priority_fee_wei, gas_limit, client_version, rules: valores que as
            respostas embutidas usam; podem ser trocados pelo teste. ``rules`` é ``"osaka"``
            ou ``"amsterdam"`` (o cabeçalho ganha ``blockAccessListHash`` e ``slotNumber``).
    """

    DEFAULT = DEFAULT

    def __init__(
        self,
        chain_id: int = 560048,
        *,
        checkpoints: Mapping[int, str] | None = None,
        operator: str = "falso",
    ) -> None:
        self.chain_id = int(chain_id)
        self.operator = operator
        self.client_version = f"FakeRpc/{operator}/v1"
        self.rules = "amsterdam" if self.chain_id == 11155111 else "osaka"
        self.base_fee_wei = 1_000_000_000
        self.priority_fee_wei = 1_000_000_000
        self.gas_limit = 60_000_000
        self.requests: list[dict] = []
        self.paths: list[str] = []

        self._lock = threading.RLock()
        self._port = _reserve_port()
        self.url = f"http://127.0.0.1:{self._port}"
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None

        marks = dict(PINNED_CHECKPOINTS.get(self.chain_id, ())) if checkpoints is None else dict(checkpoints)
        self._blocks: dict[int, dict] = {}
        for number, block_hash in marks.items():
            self._blocks[int(number)] = {"number": int(number), "hash": str(block_hash)}
        self._head = max(self._blocks, default=0) + 256
        self._finalized = self._head - 64
        self._accounts: dict[str, dict] = {}
        self._txs: dict[str, dict] = {}
        self._receipts: dict[str, dict] = {}
        self._outcomes: dict[str, dict] = {}
        self._pending: list[str] = []
        self._raw_policy: dict | None = None
        self._failures: list[dict] = []
        self._timed_handlers: dict[str, list[list]] = {}
        self._handlers: dict[str, Any] = {}

    # ------------------------------------------------------------------ ciclo de vida
    def start(self) -> "FakeRpc":
        """Sobe o servidor (sem efeito se já estiver no ar). Depois de ``stop`` volta na mesma porta."""
        with self._lock:
            if self._server is not None:
                return self
            self._server = _Server(("127.0.0.1", self._port), self)
            self._thread = threading.Thread(
                target=self._server.serve_forever, kwargs={"poll_interval": 0.02},
                name=f"fake-rpc-{self._port}", daemon=True,
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        """Derruba o servidor e fecha as conexões abertas (simula o ponto fora do ar)."""
        with self._lock:
            server, thread = self._server, self._thread
            self._server = self._thread = None
        if server is None:
            return
        server.shutdown()
        with server.connections_lock:
            connections = list(server.connections)
        for connection in connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        server.server_close()
        if thread is not None:
            thread.join(timeout=5)

    def __enter__(self) -> "FakeRpc":
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------ roteiros
    def on(self, method: str, handler: Callable[[list], Any] | Any, *, times: int | None = None) -> None:
        """Registra a resposta de ``method``: função de ``params`` ou valor fixo.

        Com ``times``, o roteiro vale para as próximas ``times`` chamadas (em fila, na ordem de
        registro) e tem precedência sobre o roteiro permanente; sem ``times`` é permanente e
        substitui o permanente anterior. Roteiros têm precedência sobre as respostas embutidas.
        """
        with self._lock:
            if times is None:
                self._handlers[method] = handler
            elif times > 0:
                self._timed_handlers.setdefault(method, []).append([handler, int(times)])

    def fail(
        self,
        method: str,
        *,
        http: int | None = None,
        code: int | None = None,
        message: str = "",
        headers: Mapping[str, str] | None = None,
        times: int = 1,
    ) -> None:
        """Faz as próximas ``times`` chamadas de ``method`` falharem (``"*"`` vale para qualquer método).

        - ``code``: erro JSON-RPC com esse código e ``message`` (HTTP ``http``, ou 200);
        - só ``http``: resposta HTTP com esse código e ``message`` como corpo de texto (com
          ``http=200`` é um corpo que não é JSON);
        - nem ``http`` nem ``code``: o servidor fecha a conexão sem responder.

        Falhas têm precedência sobre roteiros e respostas embutidas, na ordem de registro.
        """
        with self._lock:
            self._failures.append(
                {"method": method, "http": http, "code": code, "message": message,
                 "headers": dict(headers or {}), "remaining": int(times)}
            )

    def set_chain_id(self, chain_id: int) -> None:
        """O nó "muda de rede" no meio do teste: passa a responder outro chain ID."""
        with self._lock:
            self.chain_id = int(chain_id)

    def add_block(self, header: Mapping[str, Any]) -> None:
        """Acrescenta (ou troca) um cabeçalho; ``number`` é obrigatório, o resto ganha valor padrão."""
        number = _to_int(header["number"])
        with self._lock:
            self._blocks[number] = {**dict(header), "number": number}
            self._head = max(self._head, number)

    def set_head(self, number: int) -> None:
        """Define a altura de ``latest`` (blocos sem cabeçalho dado ganham um sintético)."""
        with self._lock:
            self._head = int(number)
            self._finalized = min(self._finalized, self._head)

    def set_finalized(self, number: int, block_hash: str | None = None) -> None:
        """Define a altura de ``finalized``; com ``block_hash``, troca o hash desse bloco (divergência)."""
        with self._lock:
            self._finalized = int(number)
            self._head = max(self._head, self._finalized)
            if block_hash is not None:
                self._blocks[self._finalized] = {
                    **self._blocks.get(self._finalized, {}), "number": self._finalized, "hash": block_hash,
                }

    def set_account(self, address: str, *, balance: int = 0, nonce: int = 0, code: str = "0x") -> None:
        """Define saldo (wei), nonce e código de uma conta; contas nunca definidas valem zero."""
        with self._lock:
            self._accounts[address.lower()] = {"balance": int(balance), "nonce": int(nonce), "code": code}

    def accept_raw(
        self,
        *,
        status: int = 1,
        gas_used: int = 21000,
        logs: Sequence[Mapping] = (),
        mine: bool = True,
    ) -> None:
        """Passa a aceitar ``eth_sendRawTransaction`` (até aqui o método devolve -32601).

        Cada bruto é decodificado e conferido: tem de ser tipo ``0x02`` com o chain ID atual do
        servidor, nonce igual ao da conta e saldo para ``gás * maxFeePerGas + valor``. A
        transação e o recibo (``status``, ``gas_used``, ``logs``) ficam guardados para
        ``eth_getTransactionByHash`` e ``eth_getTransactionReceipt``. Com ``mine=False`` a
        transação fica pendente (sem recibo) até ``mine()``. Vale para todos os brutos seguintes,
        até a próxima chamada de ``accept_raw``; para um desfecho por transação, registre um
        roteiro com ``on("eth_sendRawTransaction", ...)`` que chame ``process_raw``.
        """
        with self._lock:
            self._raw_policy = {
                "status": int(status), "gas_used": int(gas_used), "logs": [dict(item) for item in logs],
                "mine": bool(mine),
            }

    # ------------------------------------------------------------------ extras para roteiros
    def process_raw(
        self,
        raw_hex: str,
        *,
        status: int = 1,
        gas_used: int = 21000,
        logs: Sequence[Mapping] = (),
        mine: bool = True,
    ) -> str:
        """Confere e guarda um bruto, como ``accept_raw`` faz; devolve o hash. Levanta ``FakeRpcError``."""
        try:
            raw = bytes(HexBytes(raw_hex))
        except Exception:  # noqa: BLE001 - qualquer entrada ilegível vira erro JSON-RPC
            raise FakeRpcError(-32602, "invalid argument 0: hex string expected") from None
        if not raw or raw[0] != 0x02:
            raise FakeRpcError(-32000, "transaction type not supported")
        try:
            tx = TypedTransaction.from_bytes(HexBytes(raw)).as_dict()
            sender = Account.recover_transaction(raw)
        except Exception:  # noqa: BLE001
            raise FakeRpcError(-32000, "rlp: could not decode transaction") from None
        with self._lock:
            if int(tx["chainId"]) != self.chain_id:
                raise FakeRpcError(-32000, f"invalid chain id for signer: have {int(tx['chainId'])} want {self.chain_id}")
            tx_hash = "0x" + keccak(raw).hex()
            if tx_hash in self._txs:
                raise FakeRpcError(-32000, "already known")
            account = self._accounts.setdefault(sender.lower(), {"balance": 0, "nonce": 0, "code": "0x"})
            nonce = int(tx["nonce"])
            same_slot = [h for h in self._pending if self._txs[h]["from"].lower() == sender.lower()
                         and _to_int(self._txs[h]["nonce"]) == nonce]
            ahead = sum(1 for h in self._pending if self._txs[h]["from"].lower() == sender.lower())
            if nonce < account["nonce"]:
                raise FakeRpcError(-32000, "nonce too low")
            if nonce > account["nonce"] + ahead:
                raise FakeRpcError(-32000, f"Nonce too high. Expected nonce to be {account['nonce'] + ahead} but got {nonce}.")
            max_fee, tip = int(tx["maxFeePerGas"]), int(tx["maxPriorityFeePerGas"])
            for old_hash in same_slot:
                old = self._txs[old_hash]
                if max_fee * 10 < _to_int(old["maxFeePerGas"]) * 11 or tip * 10 < _to_int(old["maxPriorityFeePerGas"]) * 11:
                    raise FakeRpcError(-32000, "replacement transaction underpriced")
            if account["balance"] < int(tx["gas"]) * max_fee + int(tx["value"]):
                raise FakeRpcError(-32000, "insufficient funds for gas * price + value")
            for old_hash in same_slot:
                self._forget(old_hash)
            to = tx.get("to")
            to_address = to_checksum_address(bytes(to)) if to else None
            self._txs[tx_hash] = {
                "hash": tx_hash, "type": "0x2", "chainId": hex(self.chain_id), "from": sender, "to": to_address,
                "nonce": hex(nonce), "value": hex(int(tx["value"])), "input": "0x" + bytes(tx["data"]).hex(),
                "gas": hex(int(tx["gas"])), "maxFeePerGas": hex(max_fee), "maxPriorityFeePerGas": hex(tip),
                "accessList": [], "blockHash": None, "blockNumber": None, "transactionIndex": None,
            }
            self._outcomes[tx_hash] = {"status": int(status), "gas_used": int(gas_used), "logs": [dict(i) for i in logs]}
            self._pending.append(tx_hash)
            if mine:
                self.mine()
            return tx_hash

    def mine(self) -> int:
        """Minera um bloco com as transações pendentes (pode ser vazio); devolve a altura nova."""
        with self._lock:
            number = self._head + 1
            block_hash = self._synthetic_hash(number)
            self._blocks[number] = {
                "number": number, "hash": block_hash, "timestamp": int(time.time()),
                "baseFeePerGas": self.base_fee_wei, "transactions": list(self._pending),
            }
            self._head = number
            cumulative = 0
            for index, tx_hash in enumerate(self._pending):
                tx, outcome = self._txs[tx_hash], self._outcomes[tx_hash]
                sender = self._accounts.setdefault(tx["from"].lower(), {"balance": 0, "nonce": 0, "code": "0x"})
                price = min(_to_int(tx["maxFeePerGas"]), self.base_fee_wei + _to_int(tx["maxPriorityFeePerGas"]))
                value = _to_int(tx["value"]) if outcome["status"] == 1 else 0
                created = None
                if tx["to"] is None:
                    created = get_create_address(tx["from"], _to_int(tx["nonce"]))
                    if outcome["status"] == 1:
                        target = self._accounts.setdefault(created.lower(), {"balance": 0, "nonce": 1, "code": "0x"})
                        if target["code"] in ("0x", ""):
                            target["code"] = "0xfe"  # o teste que precisar do código real usa set_account
                elif value:
                    self._accounts.setdefault(tx["to"].lower(), {"balance": 0, "nonce": 0, "code": "0x"})["balance"] += value
                sender["nonce"] = _to_int(tx["nonce"]) + 1
                sender["balance"] = max(0, sender["balance"] - outcome["gas_used"] * price - value)
                cumulative += outcome["gas_used"]
                tx.update({"blockHash": block_hash, "blockNumber": hex(number), "transactionIndex": hex(index)})
                logs = []
                for log_index, item in enumerate(outcome["logs"]):
                    logs.append({
                        "address": tx["to"] or created, "topics": [], "data": "0x", **item,
                        "blockHash": block_hash, "blockNumber": hex(number), "transactionHash": tx_hash,
                        "transactionIndex": hex(index), "logIndex": hex(log_index), "removed": False,
                    })
                self._receipts[tx_hash] = {
                    "transactionHash": tx_hash, "transactionIndex": hex(index), "blockHash": block_hash,
                    "blockNumber": hex(number), "from": tx["from"], "to": tx["to"], "contractAddress": created,
                    "cumulativeGasUsed": hex(cumulative), "gasUsed": hex(outcome["gas_used"]),
                    "effectiveGasPrice": hex(price), "status": hex(outcome["status"]), "type": "0x2",
                    "logs": logs, "logsBloom": _ZERO_BLOOM,
                }
            self._pending = []
            return number

    def drop_transaction(self, tx_hash: str) -> bool:
        """Esquece uma transação pendente (simula a saída da mempool); ``True`` se ela existia."""
        with self._lock:
            if tx_hash not in self._pending:
                return False
            self._forget(tx_hash)
            return True

    def count(self, method: str) -> int:
        """Quantas chamadas de ``method`` o servidor recebeu."""
        with self._lock:
            return sum(1 for item in self.requests if item["method"] == method)

    def methods(self) -> list[str]:
        """Métodos recebidos, em ordem."""
        with self._lock:
            return [item["method"] for item in self.requests]

    def account(self, address: str) -> dict:
        """Cópia do estado de uma conta (``balance``, ``nonce``, ``code``)."""
        with self._lock:
            return dict(self._accounts.get(address.lower(), {"balance": 0, "nonce": 0, "code": "0x"}))

    def header(self, number: int | str) -> dict | None:
        """Cabeçalho que o servidor devolveria para a altura ou etiqueta dada (``None`` se não existe)."""
        with self._lock:
            return self._block_by_tag(number if isinstance(number, str) else hex(int(number)))

    # ------------------------------------------------------------------ internos
    def _note_path(self, path: str) -> None:
        with self._lock:
            self.paths.append(path)

    def _forget(self, tx_hash: str) -> None:
        self._pending = [h for h in self._pending if h != tx_hash]
        self._txs.pop(tx_hash, None)
        self._outcomes.pop(tx_hash, None)

    def _synthetic_hash(self, number: int) -> str:
        # depende só do chain ID e da altura: instâncias da mesma rede concordam entre si
        return "0x" + keccak(f"irisauth-fake-rpc:{self.chain_id}:{number}".encode()).hex()

    def _full_header(self, number: int) -> dict:
        given = self._blocks.get(number, {})
        header = {
            "number": hex(number),
            "hash": self._synthetic_hash(number),
            "parentHash": self._blocks.get(number - 1, {}).get("hash") or (
                self._synthetic_hash(number - 1) if number > 0 else _ZERO_HASH
            ),
            "timestamp": hex(max(0, int(time.time()) - 12 * (self._head - number))),
            "gasLimit": hex(self.gas_limit),
            "gasUsed": hex(self.gas_limit // 2),
            "baseFeePerGas": hex(self.base_fee_wei),
            "miner": "0x" + "00" * 20,
            "logsBloom": _ZERO_BLOOM,
            "transactions": [],
        }
        if self.rules == "amsterdam":
            header["blockAccessListHash"] = "0x" + keccak(f"bal:{number}".encode()).hex()
            header["slotNumber"] = hex(number + 1_000_000)
        for key, value in given.items():
            if key == "number":
                continue
            header[key] = hex(value) if isinstance(value, int) and not isinstance(value, bool) else value
        return header

    def _block_by_tag(self, tag: Any) -> dict | None:
        if tag in ("latest", "pending"):
            number = self._head
        elif tag in ("finalized", "safe"):
            number = self._finalized
        elif tag == "earliest":
            number = 0
        else:
            try:
                number = _to_int(tag)
            except (TypeError, ValueError):
                raise FakeRpcError(-32602, "invalid argument 0: block number or tag expected") from None
        if number < 0 or number > self._head:
            return None
        return self._full_header(number)

    def _dispatch(self, call: Any) -> dict:
        if not isinstance(call, dict) or "method" not in call:
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        method, params, call_id = str(call["method"]), call.get("params") or [], call.get("id")
        with self._lock:
            self.requests.append({"n": next(_SEQUENCE), "t": time.perf_counter(), "method": method, "params": params})
            failure = self._take_failure(method)
            handler = self._take_handler(method) if failure is None else DEFAULT
        envelope: dict[str, Any] = {"jsonrpc": "2.0", "id": call_id}
        if failure is not None:
            if failure["code"] is None:
                if failure["http"] is None:
                    raise _DropConnection()
                raise FakeHttpError(failure["http"], failure["message"] or "falha simulada", failure["headers"])
            envelope["error"] = {"code": failure["code"], "message": failure["message"]}
            if failure["http"] is not None or failure["headers"]:
                envelope["_http"] = (failure["http"] or 200, failure["headers"])
            return envelope
        try:
            result = DEFAULT
            if handler is not DEFAULT:
                result = handler(params) if callable(handler) else handler
            if result is DEFAULT:
                with self._lock:
                    result = self._builtin(method, params)
        except FakeRpcError as exc:
            envelope["error"] = {"code": exc.code, "message": exc.message}
            if exc.data is not None:
                envelope["error"]["data"] = exc.data
            return envelope
        envelope["result"] = result
        return envelope

    def _take_failure(self, method: str) -> dict | None:
        for failure in self._failures:
            if failure["remaining"] > 0 and failure["method"] in (method, "*"):
                failure["remaining"] -= 1
                return failure
        return None

    def _take_handler(self, method: str) -> Any:
        queue = self._timed_handlers.get(method) or []
        while queue:
            entry = queue[0]
            if entry[1] > 0:
                entry[1] -= 1
                if entry[1] == 0:
                    queue.pop(0)
                return entry[0]
            queue.pop(0)
        return self._handlers.get(method, DEFAULT)

    def _builtin(self, method: str, params: list) -> Any:
        if method == "eth_chainId":
            return hex(self.chain_id)
        if method == "web3_clientVersion":
            return self.client_version
        if method == "eth_blockNumber":
            return hex(self._head)
        if method == "eth_getBlockByNumber":
            return self._block_by_tag(params[0] if params else "latest")
        if method in ("eth_getBalance", "eth_getTransactionCount", "eth_getCode"):
            if not params or not isinstance(params[0], str):
                raise FakeRpcError(-32602, "invalid argument 0: address expected")
            account = self._accounts.get(params[0].lower(), {"balance": 0, "nonce": 0, "code": "0x"})
            if method == "eth_getBalance":
                return hex(account["balance"])
            if method == "eth_getCode":
                return account["code"]
            pending = 0
            if len(params) > 1 and params[1] == "pending":
                pending = sum(1 for h in self._pending if self._txs[h]["from"].lower() == params[0].lower())
            return hex(account["nonce"] + pending)
        if method == "eth_feeHistory":
            count = max(1, _to_int(params[0])) if params else 1
            percentiles = params[2] if len(params) > 2 and isinstance(params[2], list) else []
            return {
                "oldestBlock": hex(max(0, self._head - count + 1)),
                "baseFeePerGas": [hex(self.base_fee_wei)] * (count + 1),
                "gasUsedRatio": [0.5] * count,
                "reward": [[hex(self.priority_fee_wei)] * len(percentiles) for _ in range(count)],
            }
        if method == "eth_getTransactionByHash":
            found = self._txs.get(params[0]) if params else None
            return dict(found) if found is not None else None
        if method == "eth_getTransactionReceipt":
            found = self._receipts.get(params[0]) if params else None
            return dict(found) if found is not None else None
        if method == "eth_sendRawTransaction" and self._raw_policy is not None:
            if not params or not isinstance(params[0], str):
                raise FakeRpcError(-32602, "invalid argument 0: hex string expected")
            return self.process_raw(params[0], **self._raw_policy)
        raise FakeRpcError(-32601, f"the method {method} does not exist/is not available")
