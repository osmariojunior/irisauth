"""Testes do remetente assinado (``irisauth.chain.sender.SignedSender``) no nó Hardhat local da porta 8548.

Um intermediário HTTP fica entre o guarda e o nó e grava, em ordem, cada requisição JSON-RPC: é
assim que se confere que todo ``eth_sendRawTransaction`` (primeiro envio, retransmissão,
substituição, retomada e queima) vem logo depois de um ``eth_chainId`` no mesmo ponto, que o
ensaio não envia nada e que a linha ``SIGNED`` já está no disco quando o bruto chega ao nó.

Só contas públicas do Hardhat (``Wallet.for_local_dev``), em rede local; a chave da dona no modo
chave própria é sorteada no teste e nunca abastecida fora do nó local. Cada teste usa índices de
derivação próprios para não disputar nonce com os outros. Um nó por vez: o teste só sobe se as
portas de 8545 a 8549 estiverem livres; com ``IRISAUTH_REQUIRE_NODE=1`` o pulo vira falha.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from web3 import Web3

from irisauth.chain.client import ContractRevert, IrisRegistryClient, load_artifact
from irisauth.chain.journal import Journal, JournalConflict, SpendLedger, read_journal
from irisauth.chain.networks import (
    BudgetExceeded,
    ContractStateMismatch,
    FeeCapExceeded,
    FeePolicy,
    SafetyRefusal,
    calldata_cost,
)
from irisauth.chain.node import HardhatNode, rpc_request
from irisauth.chain.rpcguard import Endpoint, RpcGuard
from irisauth.chain.sender import (
    GasPolicy,
    InsufficientFunds,
    NonceSyncError,
    OutOfGas,
    SignedSender,
    SpendCaps,
    TxIntent,
)
from irisauth.chain.wallet import SigningPolicy, Wallet
from testnet_guard import TEST_NODE_PORT, loopback_only, no_real_secrets, require_free_node_ports  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

GWEI = 10**9
LOCAL = 31337
CEILINGS = {"deploy": 1_500_000, "setOperator": 80_000, "registerTemplate": 150_000, "logVerification": 60_000,
            "revokeTemplate": 60_000, "reissueTemplate": 100_000, "transfer": 30_000}
EXPECTED = {"deploy": 790_000, "setOperator": 45_748, "registerTemplate": 95_000, "logVerification": 32_991,
            "revokeTemplate": 34_400, "reissueTemplate": 60_500, "transfer": 21_000}
ZERO = "0x" + "00" * 20


# ---------------------------------------------------------------------------- intermediário HTTP
class Proxy:
    """Intermediário JSON-RPC entre o guarda e o nó: grava, derruba respostas e troca o chain ID."""

    def __init__(self, upstream: str) -> None:
        self.upstream = upstream
        self.calls: list[dict] = []
        self.lock = threading.Lock()
        self.drop_response: set[str] = set()  # repassa ao nó e devolve HTTP 502 ao cliente (uma vez)
        self.chain_id_override: int | None = None
        self.override: dict[str, object] = {}  # método -> resultado devolvido sem passar pelo nó
        self.on_send = None  # chamado com o bruto antes de repassar eth_sendRawTransaction
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802 - nome fixado pelo http.server
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                payload = json.loads(body)
                method = payload.get("method")
                with proxy.lock:
                    proxy.calls.append({"method": method, "params": payload.get("params", [])})
                if method == "eth_chainId" and proxy.chain_id_override is not None:
                    answer = json.dumps({"jsonrpc": "2.0", "id": payload.get("id"),
                                         "result": hex(proxy.chain_id_override)}).encode()
                    return self._reply(200, answer)
                if method in proxy.override:
                    answer = json.dumps({"jsonrpc": "2.0", "id": payload.get("id"),
                                         "result": proxy.override[method]}).encode()
                    return self._reply(200, answer)
                if method == "eth_sendRawTransaction" and proxy.on_send is not None:
                    proxy.on_send(payload["params"][0])
                request = urllib.request.Request(proxy.upstream, data=body, headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(request, timeout=30) as response:
                        status, answer = response.status, response.read()
                except urllib.error.HTTPError as exc:
                    status, answer = exc.code, exc.read()
                with proxy.lock:
                    drop = method in proxy.drop_response
                    proxy.drop_response.discard(method)
                if drop:
                    return self._reply(502, b"resposta derrubada pelo teste", json_body=False)
                self._reply(status, answer)

            def _reply(self, status: int, answer: bytes, json_body: bool = True) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "application/json" if json_body else "text/plain")
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def methods(self) -> list[str]:
        with self.lock:
            return [call["method"] for call in self.calls]

    def count(self, method: str) -> int:
        return self.methods().count(method)

    def mark(self) -> int:
        return len(self.methods())

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def assert_chain_id_before_each_raw(methods: list[str]) -> int:
    """Cada ``eth_sendRawTransaction`` vem logo depois de um ``eth_chainId`` (sem outro envio no meio)."""
    sends = [i for i, name in enumerate(methods) if name == "eth_sendRawTransaction"]
    for index in sends:
        assert index > 0 and methods[index - 1] == "eth_chainId", (index, methods[max(0, index - 4): index + 1])
    return len(sends)


class FastClock:
    """Relógio monotônico acelerado: prazos de 60 s e 600 s viram frações de segundo."""

    def __init__(self, factor: float) -> None:
        self.factor = factor
        self.base = time.monotonic()

    def __call__(self) -> float:
        return self.base + (time.monotonic() - self.base) * self.factor


# ---------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def node():
    reason = require_free_node_ports()
    if reason:
        pytest.skip(reason)
    hardhat = HardhatNode(port=TEST_NODE_PORT).start()
    try:
        yield hardhat
    finally:
        hardhat.stop()


@pytest.fixture(scope="module")
def artifact():
    return load_artifact()


@pytest.fixture()
def proxy(node):
    made = Proxy(node.rpc_url)
    yield made
    made.close()


def rpc(node, method, params=()):
    return rpc_request(node.rpc_url, method, list(params), timeout=30)


def local_wallet(base: int, *, owner_key: str | None = None) -> Wallet:
    """Carteira pública do Hardhat com índices próprios do teste (dona ``base``, operadoras e titulares seguintes)."""
    return Wallet.for_local_dev(owner_index=base, operator_indices=(base + 1,), holder_indices=(base + 2,),
                                owner_key=owner_key)


def _error_decoder():
    """Decodificador dos erros do ABI (o cliente assinado entrega o mesmo ao remetente); sem rede."""
    return IrisRegistryClient("http://127.0.0.1:9", artifact=load_artifact(compile_if_needed=False))._decode_error


def make_env(tmp_path: Path, proxy: Proxy, wallet, *, execute: bool = True, journal: Journal | None = None,
             gas: GasPolicy | None = None, **kwargs) -> SimpleNamespace:
    guard = RpcGuard([Endpoint("hardhat", "send", "Hardhat", proxy.url)], LOCAL, allow_send=execute,
                     requests_per_second=10_000, request_timeout_s=30)
    journal = journal or Journal(tmp_path / "sessao", tmp_path / "wal", "t-sessao", secret_check=wallet.secret_check)
    ledger = SpendLedger(wallet_addresses=wallet.addresses)
    policy = SigningPolicy(chain_id=LOCAL, contract=kwargs.pop("contract", None), allow_deploy=True,
                           funding_recipients=frozenset(wallet.addresses), max_gas_limit=3_000_000,
                           max_fee_per_gas_wei=100 * GWEI, max_fee_per_tx_wei=10**18, max_value_wei=10**18)
    fees = FeePolicy.from_gwei(priority_gwei=1, untimed_priority_gwei=0.5, max_fee_cap_gwei=100)
    kwargs.setdefault("decode_error", _error_decoder())
    sender = SignedSender(wallet=wallet, guard=guard, policy=policy, fees=fees,
                          gas=gas or GasPolicy(ceilings=CEILINGS, expected=EXPECTED), ledger=ledger, journal=journal,
                          execute=execute, receipt_poll_ms=kwargs.pop("receipt_poll_ms", 5), **kwargs)
    return SimpleNamespace(sender=sender, wallet=wallet, guard=guard, journal=journal, ledger=ledger)


def events(journal: Journal, name: str | None = None) -> list[dict]:
    rows = read_journal(journal.path)
    return [row for row in rows if name is None or row["event"] == name]


def codec(artifact):
    return Web3().eth.contract(abi=artifact["abi"])


def deploy(env, artifact, *, op_id: str = "deploy") -> str:
    """Implanta pelo remetente (dona) e autoriza a operadora; devolve o endereço."""
    pending = env.sender.submit(env.sender.prepare(TxIntent(op_id=op_id, operation="deploy", sender=env.wallet.owner,
                                                            to=None, data=artifact["bytecode"], timed=False)))
    result, receipt = env.sender.wait(pending, timeout_s=60)
    address = Web3.to_checksum_address(receipt["contractAddress"])
    env.sender.bind_contract(address)
    data = codec(artifact).encode_abi("setOperator", args=[env.wallet.operators[0], True])
    pending = env.sender.submit(env.sender.prepare(TxIntent(op_id=f"{op_id}:op1", operation="setOperator",
                                                            sender=env.wallet.owner, to=address, data=data, timed=False)))
    env.sender.wait(pending, timeout_s=60)
    return address


def register_intent(artifact, address: str, sender: str, op_id: str, **kwargs) -> TxIntent:
    data = codec(artifact).encode_abi("registerTemplate", args=[secrets.token_bytes(32), secrets.token_bytes(32), ZERO])
    return TxIntent(op_id=op_id, operation="registerTemplate", sender=sender, to=address, data=data, **kwargs)


def transfer_intent(env, op_id: str, *, sender: str | None = None, to: str | None = None, value: int = 0) -> TxIntent:
    who = sender or env.wallet.owner
    return TxIntent(op_id=op_id, operation="transfer", sender=who, to=to or who, data="0x", value_wei=value, timed=False)


@pytest.fixture()
def automine_off(node):
    rpc(node, "evm_setAutomine", [False])
    try:
        yield
    finally:
        rpc(node, "evm_setIntervalMining", [0])
        rpc(node, "evm_mine")
        rpc(node, "evm_setAutomine", [True])


def mine_when(predicate, node, *, timeout_s: float = 30.0) -> threading.Thread:
    """Minera um bloco assim que ``predicate()`` for verdadeiro (thread de apoio do teste)."""

    def run() -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                rpc(node, "evm_mine")
                return
            time.sleep(0.02)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


# ---------------------------------------------------------------------------- ensaio
def test_dry_run_sends_nothing_and_uses_the_table_when_estimation_fails(tmp_path, proxy, artifact):
    wallet = local_wallet(0)
    address = deploy(make_env(tmp_path / "implantacao", proxy, wallet), artifact)
    sends = proxy.count("eth_sendRawTransaction")

    public = wallet.public()
    env = make_env(tmp_path, proxy, public, execute=False, contract=address)
    deploy_prep = env.sender.prepare(TxIntent(op_id="d0:deploy", operation="deploy", sender=public.owner, to=None,
                                              data=artifact["bytecode"], timed=False))
    assert deploy_prep.dry_run and deploy_prep.gas_source == "no"
    assert deploy_prep.gas_limit == -(-deploy_prep.gas_estimate * 5 // 4)
    assert deploy_prep.predicted_address is not None
    # passo de usuário ainda não cadastrado: a estimativa reverteria (NotRegistered); vale a tabela
    data = codec(artifact).encode_abi("revokeTemplate", args=[secrets.token_bytes(32)])
    revoke = env.sender.prepare(TxIntent(op_id="d0:u1:09", operation="revokeTemplate", sender=public.operators[0],
                                         to=address, data=data))
    assert revoke.gas_source == "tabela" and revoke.gas_estimate == EXPECTED["revokeTemplate"]
    assert revoke.estimate_error == "NotRegistered"
    assert revoke.gas_limit == -(-EXPECTED["revokeTemplate"] * 5 // 4)

    poor = Wallet.for_local_dev(owner_index=25, operator_indices=(26,), holder_indices=(27,)).public()
    env_poor = make_env(tmp_path / "pobre", proxy, poor, execute=False)
    prep = env_poor.sender.prepare(transfer_intent(env_poor, "d0:fund", to=poor.operators[0], value=10**15))
    assert prep.balance_wei == 0

    with pytest.raises(SafetyRefusal):
        env.sender.submit(deploy_prep)
    assert proxy.count("eth_sendRawTransaction") == sends
    dry = events(env.journal, "DRY_RUN") + events(env_poor.journal, "DRY_RUN")
    assert [row["op_id"] for row in dry] == ["d0:deploy", "d0:u1:09", "d0:fund"]
    assert dry[1]["gas_source"] == "tabela" and dry[2]["balance_ok"] is False
    assert not events(env.journal, "SIGNED") and not list((tmp_path / "wal").glob("*.json"))
    assert env.ledger.totals()["fees_reserved_wei"] == 0


# ---------------------------------------------------------------------------- fluxo normal
def test_signed_line_reaches_disk_before_the_raw_reaches_the_node(tmp_path, proxy, artifact):
    env = make_env(tmp_path, proxy, local_wallet(0))
    seen: list[bool] = []

    def check_journal(raw_hex: str) -> None:
        tx_hash = "0x" + Web3.keccak(hexstr=raw_hex).hex().removeprefix("0x")
        lines = [json.loads(line) for line in env.journal.path.read_text().splitlines()]
        seen.append(any(row["event"] == "SIGNED" and row["tx_hash"] == tx_hash for row in lines))

    proxy.on_send = check_journal
    address = deploy(env, artifact)
    prepared = env.sender.prepare(register_intent(artifact, address, env.wallet.operators[0], "s0:u1:01",
                                                  meta={"step": 1, "role": "operator1"}))
    assert prepared.gas_limit == -(-prepared.gas_estimate * 5 // 4) <= CEILINGS["registerTemplate"]
    result, receipt = env.sender.wait(env.sender.submit(prepared), timeout_s=60)
    assert result.ok and result.latency_ms > 0 and result.submit_ms > 0 and result.gas_limit == prepared.gas_limit
    assert seen == [True, True, True]
    assert assert_chain_id_before_each_raw(proxy.methods()) == 3

    rows = [row for row in events(env.journal) if row["op_id"] == "s0:u1:01"]
    assert [row["event"] for row in rows] == ["SIGNED", "SENT", "RECEIPT", "RPC_FLOOR"]
    signed, sent, rec = rows[0], rows[1], rows[2]
    zeros, nonzeros, _ = calldata_cost(prepared.intent.data)
    assert signed["step"] == 1 and signed["role"] == "operator1" and signed["function"] == "registerTemplate"
    assert (signed["calldata_bytes"], signed["calldata_zero_bytes"]) == (zeros + nonzeros, zeros)
    assert signed["gas_source"] == "no" and signed["limit_source"] == "estimate" and signed["sign_ms"] > 0
    assert sent["t0_wall_ns"] > 0 and sent["endpoint"].startswith("127.0.0.1:")
    assert rec["status"] == 1 and rec["inc_ms"] == pytest.approx(result.latency_ms)
    assert rec["block_number"] == result.block_number and env.sender.anchor_block >= result.block_number
    assert not list((tmp_path / "wal").glob("*.json"))  # o bruto foi promovido com o recibo
    raw_txs = (tmp_path / "sessao" / "raw" / "txs.jsonl").read_text().splitlines()
    assert len(raw_txs) == 3
    totals = env.ledger.totals()
    assert totals["fees_reserved_wei"] == 0 and totals["fees_confirmed_wei"] > 0 and totals["external_out_wei"] == 0


def test_estimate_above_the_ceiling_is_refused(tmp_path, proxy, artifact):
    env = make_env(tmp_path, proxy, local_wallet(0))
    address = deploy(env, artifact)
    tight = make_env(tmp_path / "apertado", proxy, local_wallet(0), contract=address,
                     gas=GasPolicy(ceilings={**CEILINGS, "registerTemplate": 50_000}))
    before = proxy.count("eth_sendRawTransaction")
    with pytest.raises(SafetyRefusal, match="teto"):
        tight.sender.prepare(register_intent(artifact, address, tight.wallet.operators[0], "s0:u2:01"))
    assert proxy.count("eth_sendRawTransaction") == before
    assert not events(tight.journal, "SIGNED")


def test_revert_in_the_estimate_signs_nothing(tmp_path, proxy, artifact):
    env = make_env(tmp_path, proxy, local_wallet(0))
    address = deploy(env, artifact)
    with pytest.raises(ContractRevert) as caught:
        env.sender.prepare(register_intent(artifact, address, env.wallet.holders[0], "s0:u3:01"))
    assert caught.value.error_name == "NotAuthorized"
    assert not [row for row in events(env.journal, "SIGNED") if row["op_id"] == "s0:u3:01"]


def test_local_nonce_and_repeated_pair_or_op_id_refused(tmp_path, proxy, node, automine_off):
    env = make_env(tmp_path, proxy, local_wallet(3))
    owner = env.wallet.owner
    first = env.sender.prepare(transfer_intent(env, "n:1"))
    second = env.sender.prepare(transfer_intent(env, "n:2"))
    assert second.nonce == first.nonce + 1 and env.sender.next_nonce(owner) == first.nonce + 2
    with pytest.raises(JournalConflict):
        env.sender.prepare(transfer_intent(env, "n:1"))  # op_id repetido
    # contador local apagado e diário "esquecido": o nonce da cadeia (latest) já é de n:1 no diário
    env.sender._nonces.clear()
    original = env.journal.index.max_signed_nonce
    env.journal.index.max_signed_nonce = lambda sender: None
    try:
        with pytest.raises(JournalConflict, match="já usado"):
            env.sender.prepare(transfer_intent(env, "n:3"))
    finally:
        env.journal.index.max_signed_nonce = original
    assert len(events(env.journal, "SIGNED")) == 2


def test_base_fee_above_the_cap_waits_then_signs_nothing(tmp_path, proxy, node):
    waits: list[float] = []
    env = make_env(tmp_path, proxy, local_wallet(0), fee_wait_slots=3, sleep=waits.append)
    rpc(node, "hardhat_setNextBlockBaseFeePerGas", [hex(500 * GWEI)])
    rpc(node, "hardhat_mine", ["0x1"])
    try:
        mark = proxy.mark()
        with pytest.raises(FeeCapExceeded):
            env.sender.prepare(transfer_intent(env, "f:1"))
        assert len(waits) == 3
        assert proxy.methods()[mark:].count("eth_getBlockByNumber") == 4
        assert not events(env.journal, "SIGNED") and proxy.count("eth_sendRawTransaction") == 0
    finally:
        rpc(node, "hardhat_setNextBlockBaseFeePerGas", [hex(GWEI)])
        rpc(node, "hardhat_mine", ["0x1"])


def test_cumulative_fee_cap_stops_before_signing(tmp_path, proxy):
    probe = make_env(tmp_path / "sonda", proxy, local_wallet(0), execute=False)
    first_reserve = probe.sender.prepare(transfer_intent(probe, "c:0")).reserve_wei
    env = make_env(tmp_path, proxy, local_wallet(0),
                   caps=SpendCaps(max_total_fee_wei=first_reserve * 11 // 10, max_tx_fee_wei=10**18, max_funding_wei=0))
    result, _ = env.sender.wait(env.sender.submit(env.sender.prepare(transfer_intent(env, "c:1"))), timeout_s=60)
    assert result.ok
    with pytest.raises(BudgetExceeded):
        env.sender.prepare(transfer_intent(env, "c:2"))
    assert [row["op_id"] for row in events(env.journal, "SIGNED")] == ["c:1"]
    no_funding = make_env(tmp_path / "sem_abastecimento", proxy, local_wallet(0),
                          caps=SpendCaps(max_total_fee_wei=10**18, max_tx_fee_wei=10**18, max_funding_wei=0))
    with pytest.raises(BudgetExceeded, match="abastecimento"):
        no_funding.sender.prepare(transfer_intent(no_funding, "c:3", to=no_funding.wallet.operators[0], value=1))
    assert not events(no_funding.journal, "SIGNED")


def test_insufficient_balance_signs_nothing(tmp_path, proxy, node):
    wallet = local_wallet(8)
    rpc(node, "hardhat_setBalance", [wallet.holders[0], hex(10**9)])
    env = make_env(tmp_path, proxy, wallet)
    with pytest.raises(InsufficientFunds):
        env.sender.prepare(transfer_intent(env, "b:1", sender=wallet.holders[0]))
    assert not events(env.journal, "SIGNED") and env.ledger.totals()["fees_reserved_wei"] == 0


# ---------------------------------------------------------------------------- erros no envio
def test_lost_send_response_is_decided_by_the_local_hash(tmp_path, proxy):
    env = make_env(tmp_path, proxy, local_wallet(0))
    proxy.drop_response.add("eth_sendRawTransaction")
    result, _ = env.sender.wait(env.sender.submit(env.sender.prepare(transfer_intent(env, "e:1"))), timeout_s=60)
    assert result.ok and proxy.count("eth_sendRawTransaction") == 1  # o mesmo bruto não foi reenviado
    sent = events(env.journal, "SENT")
    assert sent[0]["rpc_error"] == "RpcTransportError" and not events(env.journal, "SEND_ERROR")
    # 5.7: erro de RPC no envio resolvido pelo mesmo bruto é X2 (mantida e marcada)
    assert "X2" in events(env.journal, "RECEIPT")[0]["marks"]


def test_reverted_and_mined_in_automine_is_decided_by_the_local_hash(tmp_path, proxy, artifact):
    env = make_env(tmp_path, proxy, local_wallet(0))
    address = deploy(env, artifact)
    probe = register_intent(artifact, address, env.wallet.holders[0], "p:1", timed=False,
                            expect_revert="NotAuthorized", gas_limit=60_000)
    prepared = env.sender.prepare(probe)
    assert prepared.gas_limit == 60_000 and prepared.gas_source == "plano"
    result, receipt = env.sender.wait(env.sender.submit(prepared), timeout_s=60)
    assert result.status == 0 and 21_000 < result.gas_used < 60_000 and not result.out_of_gas
    signed = [row for row in events(env.journal, "SIGNED") if row["op_id"] == "p:1"][0]
    assert signed["expect_revert"] == "NotAuthorized"
    assert [row["status"] for row in events(env.journal, "RECEIPT") if row["op_id"] == "p:1"] == [0]
    # o Hardhat em automine devolve erro para a transação revertida e a minera: decidido pelo hash local
    sent = [row for row in events(env.journal, "SENT") if row["op_id"] == "p:1"]
    assert len(sent) == 1 and sent[0]["rpc_error"] == "RpcResponseError" and not events(env.journal, "SEND_ERROR")
    assert "X2" in [row for row in events(env.journal, "RECEIPT") if row["op_id"] == "p:1"][0]["marks"]


def test_probe_that_would_not_revert_is_refused(tmp_path, proxy, artifact):
    env = make_env(tmp_path, proxy, local_wallet(0))
    address = deploy(env, artifact)
    with pytest.raises(SafetyRefusal, match="não reverteria"):
        env.sender.prepare(register_intent(artifact, address, env.wallet.operators[0], "p:2",
                                           expect_revert="NotAuthorized", gas_limit=60_000))
    with pytest.raises(SafetyRefusal, match="gas_limit"):
        env.sender.prepare(register_intent(artifact, address, env.wallet.operators[0], "p:3", gas_limit=60_000))


def test_out_of_gas_is_classified(tmp_path, proxy, artifact):
    env = make_env(tmp_path, proxy, local_wallet(0))
    address = deploy(env, artifact)
    intent = register_intent(artifact, address, env.wallet.holders[0], "g:1", timed=False,
                             expect_revert="NotAuthorized", gas_limit=60_000)
    zeros, nonzeros, cost = calldata_cost(intent.data)
    floor = 21_000 + 10 * (zeros + 4 * nonzeros)  # EIP-7623
    tiny = TxIntent(**{**intent.__dict__, "gas_limit": max(21_000 + cost, floor) + 50})
    with pytest.raises(OutOfGas) as caught:
        env.sender.wait(env.sender.submit(env.sender.prepare(tiny)), timeout_s=60)
    assert caught.value.gas_used == tiny.gas_limit and caught.value.tx_hash
    receipt = [row for row in events(env.journal, "RECEIPT") if row["op_id"] == "g:1"][0]
    assert receipt["status"] == 0 and receipt["out_of_gas"] is True and receipt["revert_reason"] == "OutOfGas"


def test_chain_id_answer_changed_before_send_nothing_reaches_the_node(tmp_path, proxy):
    env = make_env(tmp_path, proxy, local_wallet(0))
    prepared = env.sender.prepare(transfer_intent(env, "x:1"))
    proxy.chain_id_override = 1
    with pytest.raises(SafetyRefusal):
        env.sender.submit(prepared)
    assert proxy.count("eth_sendRawTransaction") == 0
    assert [row["op_id"] for row in env.journal.open_ops()] == ["x:1"]


# ---------------------------------------------------------------------------- espera, retransmissão e substituição
def test_vanished_transaction_is_rebroadcast(tmp_path, proxy, node, automine_off):
    env = make_env(tmp_path, proxy, local_wallet(3), clock=FastClock(100.0))  # 60 s viram 0,6 s
    pending = env.sender.submit(env.sender.prepare(transfer_intent(env, "r:1")))
    rpc(node, "hardhat_dropTransaction", [pending.tx_hash])
    mine_when(lambda: proxy.count("eth_sendRawTransaction") >= 2, node)
    result, _ = env.sender.wait(pending, timeout_s=600)
    assert result.ok and result.tx_hash == pending.tx_hashes[0]
    assert [row["reason"] for row in events(env.journal, "REBROADCAST")] == ["o nó não conhece a transação"]
    assert [row["attempt"] for row in events(env.journal, "SENT")] == [1, 2]
    assert assert_chain_id_before_each_raw(proxy.methods()) == 2


def test_one_manual_replacement_with_automine_off(tmp_path, proxy, node, automine_off):
    env = make_env(tmp_path, proxy, local_wallet(3))
    pending = env.sender.submit(env.sender.prepare(transfer_intent(env, "rep:1")))
    original_fee, original_tip = pending.max_fee_per_gas_wei, pending.max_priority_fee_per_gas_wei
    env.sender.replace(pending, reason="teste")
    assert len(pending.tx_hashes) == 2 and pending.max_fee_per_gas_wei >= original_fee * 1.125
    assert pending.max_priority_fee_per_gas_wei >= original_tip * 1.125
    rpc(node, "evm_mine")
    result, _ = env.sender.wait(pending, timeout_s=60)
    assert result.ok and result.tx_hash == pending.tx_hashes[1] and result.replaced
    replaced = events(env.journal, "REPLACED")
    assert replaced[0]["replaces"] == pending.tx_hashes[0] and replaced[0]["nonce"] == pending.nonce
    assert not list((tmp_path / "wal").glob("*.json"))  # o bruto substituído saiu da área de pendentes
    assert assert_chain_id_before_each_raw(proxy.methods()) == 2


def test_censorship_triggers_one_automatic_replacement(tmp_path, proxy, node, automine_off):
    env = make_env(tmp_path, proxy, local_wallet(3), clock=FastClock(200.0))  # 600 s viram 3 s
    pending = env.sender.submit(env.sender.prepare(transfer_intent(env, "cens:1")))

    def replacement_in_mempool() -> bool:
        try:  # o diário é lido enquanto a thread principal escreve nele
            replaced = [row for row in events(env.journal) if row["event"] == "REPLACED"]
            return bool(replaced) and rpc(node, "eth_getTransactionByHash", [replaced[0]["tx_hash"]]) is not None
        except Exception:  # noqa: BLE001 - linha ainda incompleta: tenta de novo
            return False

    mine_when(replacement_in_mempool, node)
    result, _ = env.sender.wait(pending, timeout_s=600)
    assert result.ok and result.replaced and result.censored
    names = [row["event"] for row in events(env.journal) if row["op_id"] == "cens:1"]
    assert names.index("CENSORED") < names.index("REPLACED") < names.index("RECEIPT")
    receipt = events(env.journal, "RECEIPT")[-1]
    assert "X1" in receipt["marks"] and receipt["replaced"] is True
    assert assert_chain_id_before_each_raw(proxy.methods()) == 2


# ---------------------------------------------------------------------------- trava A15
def test_nonce_ahead_of_the_journal_stops_a_mnemonic_account(tmp_path, proxy, node):
    wallet = local_wallet(10)
    current = int(rpc(node, "eth_getTransactionCount", [wallet.operators[0], "latest"]), 16)
    rpc(node, "hardhat_setNonce", [wallet.operators[0], hex(current + 5)])
    env = make_env(tmp_path, proxy, wallet, strict_nonce=True)
    with pytest.raises(ContractStateMismatch):
        env.sender.prepare(transfer_intent(env, "a15:1", sender=wallet.operators[0]))
    assert not events(env.journal, "SIGNED")


def test_owner_with_own_key_is_resynced_without_open_ops_and_stopped_with_one(tmp_path, proxy, node):
    key = "0x" + secrets.token_hex(32)
    wallet = local_wallet(13, owner_key=key)
    assert wallet.owner_source == "private_key"
    rpc(node, "hardhat_setBalance", [wallet.owner, hex(10**18)])
    rpc(node, "hardhat_setNonce", [wallet.owner, hex(3)])
    env = make_env(tmp_path, proxy, wallet, strict_nonce=True)
    prepared = env.sender.prepare(transfer_intent(env, "own:1"))  # assinada e nunca enviada: fica em aberto
    assert prepared.nonce == 3
    assert events(env.journal, "OWNER_EXTERNAL_USE")[0]["chain_nonce"] == 3
    rpc(node, "hardhat_setNonce", [wallet.owner, hex(9)])
    again = make_env(tmp_path, proxy, wallet, strict_nonce=True, journal=env.journal)
    with pytest.raises(ContractStateMismatch, match="em aberto"):
        again.sender.prepare(transfer_intent(again, "own:2"))
    assert key[2:] not in env.journal.path.read_text().lower()


# ---------------------------------------------------------------------------- retomada e queima
def test_reconcile_reports_without_sending_and_resends_with_execute(tmp_path, proxy, node):
    env = make_env(tmp_path, proxy, local_wallet(16))
    mined = env.sender.submit(env.sender.prepare(transfer_intent(env, "rc:1")))  # minerada, sem recibo no diário
    unsent = env.sender.prepare(transfer_intent(env, "rc:2"))  # assinada e nunca enviada
    assert unsent.nonce == mined.nonce + 1
    lines_before = len(events(env.journal))

    resumed = make_env(tmp_path, proxy, env.wallet, journal=env.journal)
    sends = proxy.count("eth_sendRawTransaction")
    report = resumed.sender.reconcile(execute=False)
    assert {item["op_id"]: item["action"] for item in report["actions"]} == {"rc:1": "gravar_recibo", "rc:2": "retransmitir"}
    assert proxy.count("eth_sendRawTransaction") == sends and len(events(env.journal)) == lines_before

    mark = proxy.mark()
    report = resumed.sender.reconcile(execute=True)
    assert proxy.count("eth_sendRawTransaction") == sends + 1
    assert assert_chain_id_before_each_raw(proxy.methods()[mark:]) == 1
    result, _ = resumed.sender.wait(report["pending"]["rc:2"], timeout_s=60)
    assert result.ok and result.resumed
    receipts = {row["op_id"]: row for row in events(env.journal, "RECEIPT")}
    assert receipts["rc:1"]["resumed"] is True and receipts["rc:1"]["marks"] == ["X9"]
    assert "X9" in receipts["rc:2"]["marks"]
    assert not env.journal.open_ops()


def test_reconcile_stops_on_a_nonce_consumed_outside_the_journal(tmp_path, proxy, node):
    wallet = local_wallet(16)
    env = make_env(tmp_path, proxy, wallet)
    prepared = env.sender.prepare(transfer_intent(env, "rc:x", sender=wallet.holders[0]))
    rpc(node, "hardhat_setNonce", [wallet.holders[0], hex(prepared.nonce + 1)])
    report = env.sender.reconcile(execute=False)
    assert [item["kind"] for item in report["anomalies"]] == ["nonce_consumido"]
    sends = proxy.count("eth_sendRawTransaction")
    with pytest.raises(ContractStateMismatch):
        env.sender.reconcile(execute=True)
    assert proxy.count("eth_sendRawTransaction") == sends


def test_burn_open_consumes_a_nonce_signed_and_never_sent(tmp_path, proxy, node, automine_off):
    wallet = local_wallet(13)
    env = make_env(tmp_path, proxy, wallet)
    stale = env.sender.prepare(transfer_intent(env, "bo:1", sender=wallet.operators[0]))
    raw_hex = env.journal.wal_get(stale.tx_hash)
    assert raw_hex is not None
    rpc(node, "evm_setIntervalMining", [100])
    mark = proxy.mark()
    results = env.sender.burn_open()
    assert len(results) == 1 and results[0].ok and results[0].nonce == stale.nonce
    assert assert_chain_id_before_each_raw(proxy.methods()[mark:]) == 1
    burned = events(env.journal, "BURNED")
    assert burned[0]["op_id"] == "bo:1" and burned[0]["burn_op_id"] == f"burn:{wallet.operators[0]}:{stale.nonce}"
    burn_signed = [row for row in events(env.journal, "SIGNED") if row["op_id"].startswith("burn:")][0]
    assert burn_signed["burns"] == "bo:1" and burn_signed["value_wei"] == 0
    assert burn_signed["max_fee_per_gas_wei"] > stale.max_fee_per_gas_wei
    assert env.journal.wal_get(stale.tx_hash) is None and not env.journal.open_ops()
    with pytest.raises(Exception, match="(?i)nonce"):
        rpc(node, "eth_sendRawTransaction", [raw_hex])  # o bruto antigo é rejeitado por nonce baixo


# ---------------------------------------------------------------------------- construção e testemunha
def _hoodi_parts(env_file: Path):
    """Carteira de segredos SORTEADOS (arquivo sintético, nunca abastecida) e guarda da Hoodi sem rede."""
    from eth_account import Account

    Account.enable_unaudited_hdwallet_features()
    _, mnemonic = Account.create_with_mnemonic()
    env_file.write_text(f"IRISAUTH_TESTNET_MNEMONIC={mnemonic}\n", encoding="utf-8")
    env_file.chmod(0o600)
    wallet = Wallet.from_env_file(env_file, chain_id=560048)
    guard = RpcGuard([Endpoint("falso", "send", "Falso", "http://127.0.0.1:9")], 560048, allow_send=True)
    policy = SigningPolicy(chain_id=560048, contract=None, allow_deploy=True,
                           funding_recipients=frozenset(wallet.addresses), max_gas_limit=1_500_000,
                           max_fee_per_gas_wei=5 * GWEI, max_fee_per_tx_wei=10**16, max_value_wei=10**17)
    fees = FeePolicy.from_gwei(priority_gwei=1, untimed_priority_gwei=0.3, max_fee_cap_gwei=5, chain_id=560048)
    return wallet, guard, policy, fees


def test_public_execute_requires_the_mainnet_probe_and_a_signing_wallet(tmp_path, no_real_secrets):
    wallet, guard, policy, fees = _hoodi_parts(no_real_secrets)
    common = dict(guard=guard, policy=policy, fees=fees, gas=GasPolicy(ceilings=CEILINGS),
                  ledger=SpendLedger(wallet_addresses=wallet.addresses),
                  journal=Journal(tmp_path / "s", tmp_path / "w", "t-hoodi", secret_check=wallet.secret_check))
    with pytest.raises(SafetyRefusal, match="mainnet"):
        SignedSender(wallet=wallet, execute=True, **common)
    checked: list[list[str]] = []
    sender = SignedSender(wallet=wallet, execute=True, mainnet_check=checked.append, **common)
    assert checked == [wallet.addresses] and sender.head_max_age_s == 60.0 and sender.strict_nonce
    assert sender.caps.max_total_fee_wei == 10**18 and sender.caps.max_tx_fee_wei == 10**16
    with pytest.raises(SafetyRefusal, match="PublicWallet"):
        SignedSender(wallet=wallet.public(), execute=True, mainnet_check=checked.append, **common)
    dry_guard = RpcGuard([Endpoint("falso", "send", "Falso", "http://127.0.0.1:9")], 560048, allow_send=False)
    with pytest.raises(SafetyRefusal, match="ensaio"):
        SignedSender(wallet=wallet, execute=True, mainnet_check=checked.append, **{**common, "guard": dry_guard})
    local_guard = RpcGuard([Endpoint("falso", "send", "Falso", "http://127.0.0.1:9")], LOCAL, allow_send=True)
    with pytest.raises(SafetyRefusal, match="chain ID"):
        SignedSender(wallet=wallet, execute=True, mainnet_check=checked.append, **{**common, "guard": local_guard})


def test_send_and_witness_must_agree_on_the_nonce(tmp_path, node):
    send, witness = Proxy(node.rpc_url), Proxy(node.rpc_url)
    try:
        wallet = local_wallet(0)
        guard = RpcGuard([Endpoint("hardhat", "send", "Hardhat", send.url),
                          Endpoint("testemunha", "witness", "Outro", witness.url)], LOCAL, allow_send=True,
                         requests_per_second=10_000, request_timeout_s=30)
        env = make_env(tmp_path, send, wallet, head_max_waits=2, sleep=lambda seconds: None)
        env.sender.guard = guard
        witness.override["eth_getTransactionCount"] = "0x999"
        with pytest.raises(NonceSyncError):
            env.sender.prepare(transfer_intent(env, "w:1"))
        assert witness.count("eth_getTransactionCount") == 3 and not events(env.journal, "SIGNED")
        witness.override.clear()
        prepared = env.sender.prepare(transfer_intent(env, "w:2"))
        assert prepared.nonce == int(rpc(node, "eth_getTransactionCount", [wallet.owner, "latest"]), 16)
    finally:
        send.close()
        witness.close()
