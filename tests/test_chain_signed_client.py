"""Testes do cliente público assinado (``irisauth.chain.signed_client.SignedIrisRegistryClient``) no nó da 8548.

Mesmas operações do cliente local (implantação, quatro operações, revogação pelo titular,
leituras e trilha de auditoria) pelo caminho assinado: carteira pública do Hardhat, ``RpcGuard``,
``SignedSender``, diário e razão de gastos. Confere também o contexto ``intent`` (interface com a
campanha): o ``op_id`` chega à linha ``SIGNED``, não há envio sem contexto, um contexto autoriza uma
só transação, ``op_id`` repetido é recusado e a sonda negativa passa por ``client.register`` e
devolve ``ContractRevert`` minerada. O gás líquido de calldata é comparado com o do cliente local
(``eth_sendTransaction``, contas desbloqueadas) no mesmo nó.

As contas do caminho assinado usam índices de derivação próprios (10 a 17) para não disputar nonce
com as contas 0 e 1 do cliente local. Um nó por vez: portas de 8545 a 8549 livres; com
``IRISAUTH_REQUIRE_NODE=1`` o pulo vira falha.
"""
from __future__ import annotations

import json
import secrets
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from eth_utils import to_checksum_address

from irisauth.chain.client import ContractRevert, IrisRegistryClient, load_artifact
from irisauth.chain.journal import Journal, SpendLedger, read_journal
from irisauth.chain.networks import FeePolicy, SafetyRefusal, calldata_cost
from irisauth.chain.node import HardhatNode
from irisauth.chain.rpcguard import Endpoint, RpcGuard
from irisauth.chain.sender import GasPolicy, SignedSender, SignedTxResult as SenderResult
from irisauth.chain.signed_client import DryRunStop, SignedIrisRegistryClient, SignedModeError, SignedTxResult
from irisauth.chain.wallet import SigningPolicy, SigningRefused, Wallet
from testnet_guard import TEST_NODE_PORT, loopback_only, no_real_secrets, require_free_node_ports  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

GWEI = 10**9
LOCAL = 31337
CEILINGS = {"deploy": 1_500_000, "setOperator": 80_000, "registerTemplate": 150_000, "logVerification": 60_000,
            "revokeTemplate": 60_000, "reissueTemplate": 100_000, "transfer": 30_000}


# ---------------------------------------------------------------------------- intermediário HTTP
class Proxy:
    """Intermediário JSON-RPC que grava, em ordem, o método e os parâmetros de cada requisição."""

    def __init__(self, upstream: str) -> None:
        self.calls: list[dict] = []
        self.lock = threading.Lock()
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802 - nome fixado pelo http.server
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                payload = json.loads(body)
                with proxy.lock:
                    proxy.calls.append({"method": payload.get("method"), "params": payload.get("params", [])})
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

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def methods(self) -> list[str]:
        with self.lock:
            return [call["method"] for call in self.calls]

    def since(self, mark: int) -> list[dict]:
        with self.lock:
            return list(self.calls[mark:])

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def assert_chain_id_before_each_raw(methods: list[str]) -> int:
    sends = [i for i, name in enumerate(methods) if name == "eth_sendRawTransaction"]
    for index in sends:
        assert index > 0 and methods[index - 1] == "eth_chainId", methods[max(0, index - 4): index + 1]
    return len(sends)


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


WALLET_BASE = 10  # dona 10, operadoras 11 a 14, titulares 15 a 17


def make_client(tmp_path: Path, proxy: Proxy, artifact, *, execute: bool = True, address: str | None = None,
                journal: Journal | None = None) -> SimpleNamespace:
    wallet = Wallet.for_local_dev(owner_index=WALLET_BASE, operator_indices=range(WALLET_BASE + 1, WALLET_BASE + 5),
                                  holder_indices=range(WALLET_BASE + 5, WALLET_BASE + 8))
    signer = wallet if execute else wallet.public()
    guard = RpcGuard([Endpoint("hardhat", "send", "Hardhat", proxy.url)], LOCAL, allow_send=execute,
                     requests_per_second=10_000, request_timeout_s=30)
    journal = journal or Journal(tmp_path / "sessao", tmp_path / "wal", "t-cliente", secret_check=signer.secret_check)
    policy = SigningPolicy(chain_id=LOCAL, contract=None, allow_deploy=True,
                           funding_recipients=frozenset(wallet.addresses), max_gas_limit=3_000_000,
                           max_fee_per_gas_wei=100 * GWEI, max_fee_per_tx_wei=10**18, max_value_wei=10**18)
    sender = SignedSender(
        wallet=signer, guard=guard, policy=policy,
        fees=FeePolicy.from_gwei(priority_gwei=1, untimed_priority_gwei=0.5, max_fee_cap_gwei=100),
        gas=GasPolicy(ceilings=CEILINGS), ledger=SpendLedger(wallet_addresses=wallet.addresses),
        journal=journal, execute=execute, receipt_poll_ms=2,
    )
    client = SignedIrisRegistryClient(guard, sender, artifact=artifact, chain_id=LOCAL, address=address,
                                      receipt_timeout_s=60, receipt_poll_ms=2)
    return SimpleNamespace(client=client, sender=sender, wallet=wallet, journal=journal, guard=guard)


def rows(journal: Journal, event: str | None = None, op_id: str | None = None) -> list[dict]:
    return [row for row in read_journal(journal.path)
            if (event is None or row["event"] == event) and (op_id is None or row["op_id"] == op_id)]


def deploy_signed(env) -> str:
    with env.client.intent(op_id="deploy", timed=False):
        result = env.client.deploy_contract()
    for k, operator in enumerate(env.wallet.operators, start=1):
        with env.client.intent(op_id=f"deploy:setOperator:{k}", timed=False):
            env.client.set_operator(operator, True)
    return result.contract_address


@pytest.fixture()
def deployed(tmp_path, proxy, artifact):
    env = make_client(tmp_path, proxy, artifact)
    deploy_signed(env)
    return env


def uid() -> bytes:
    return secrets.token_bytes(32)


# ---------------------------------------------------------------------------- implantação
def test_inherited_deploy_is_refused_and_deploy_contract_plus_set_operator_deploys(tmp_path, proxy, artifact):
    env = make_client(tmp_path, proxy, artifact)
    with pytest.raises(SignedModeError):
        env.client.deploy(n_operators=1)
    with env.client.intent(op_id="deploy", timed=False):
        result = env.client.deploy_contract()
    assert isinstance(result, SignedTxResult) and result.ok and result.contract_address == env.client.address
    signed = rows(env.journal, "SIGNED", "deploy")[0]
    assert signed["to"] is None and signed["predicted_address"] == env.client.address
    assert signed["gas_limit"] <= CEILINGS["deploy"] and signed["gas_source"] == "no"
    assert env.sender.policy.contract == env.client.address and env.sender.policy.allow_deploy is False
    for k, operator in enumerate(env.wallet.operators, start=1):
        with env.client.intent(op_id=f"deploy:setOperator:{k}", timed=False):
            env.client.set_operator(operator, True)
    assert env.client.contract_owner() == env.wallet.owner
    assert all(env.client.is_operator(account) for account in env.wallet.operators)
    assert not env.client.is_operator(env.wallet.holders[0])
    assert assert_chain_id_before_each_raw(proxy.methods()) == 5
    assert "eth_sendTransaction" not in proxy.methods() and "eth_accounts" not in proxy.methods()
    with pytest.raises(SafetyRefusal), env.client.intent(op_id="deploy:2", timed=False):
        env.client.deploy_contract()  # o cliente já tem contrato: nova implantação é outro cliente


def test_local_only_entry_points_raise_in_signed_mode(tmp_path, proxy, artifact):
    env = make_client(tmp_path, proxy, artifact)
    for attribute in ("w3", "contract"):
        with pytest.raises(SignedModeError):
            getattr(env.client, attribute)
    with pytest.raises(SignedModeError):
        env.client.send_many([("logVerification", uid(), uid(), True)])
    with pytest.raises(SignedModeError):
        env.client.save_deployment(tmp_path / "x.json")
    with pytest.raises(SignedModeError):
        SignedIrisRegistryClient.from_config(None)
    with pytest.raises(SignedModeError):
        SignedIrisRegistryClient.from_deployment(tmp_path / "x.json")
    assert env.client.accounts == env.wallet.addresses and env.client.owner == env.wallet.owner
    assert env.client.check_connection()["chain_id"] == LOCAL
    assert "127.0.0.1" in env.client.rpc_url


# ---------------------------------------------------------------------------- operações
def test_lifecycle_with_holder_revocation_by_the_signed_path(deployed, proxy):
    env = deployed
    client, holder = env.client, env.wallet.holders[0]
    user, h1, h2 = uid(), uid(), uid()
    with client.intent(op_id="u1:01", meta={"step": 1, "role": "operator1"}):
        registered = client.register(user, h1, holder=holder)
    with client.intent(op_id="u1:02"):
        accepted = client.log_verification(user, h1, True)
    with client.intent(op_id="u1:03"):
        rejected = client.log_verification(user, h1, False)
    with client.intent(op_id="u1:04", meta={"step": 4, "role": "holder1"}):
        revoked = client.revoke(user, sender=holder)
    record = client.get_record(user)
    assert record.status == "Revoked" and record.holder == holder and record.version == 1
    with client.intent(op_id="u1:05"):
        client.reissue(user, h2)
    record = client.get_record(user)
    assert record.active and record.template_hash == "0x" + h2.hex() and record.version == 2
    assert client.is_current_template(user, h2) and client.template_hash_used(h1)

    assert registered.sender == env.wallet.operators[0] and accepted.accepted is True and rejected.accepted is False
    assert [e["event"] for e in revoked.events] == ["Revoked"] and revoked.events[0]["by_holder"] is True
    assert revoked.events[0]["operator"] == holder
    trail = client.events(user)
    assert [e["event"] for e in trail] == ["Registered", "VerificationLogged", "VerificationLogged", "Revoked", "Reissued"]
    assert trail[0]["holder"] == holder

    receipts = {row["op_id"]: row for row in rows(env.journal, "RECEIPT")}
    assert receipts["u1:02"]["decision"] is True and receipts["u1:03"]["decision"] is False
    signed = rows(env.journal, "SIGNED", "u1:04")[0]
    assert signed["sender"] == holder and signed["role"] == "holder1" and signed["step"] == 4
    assert signed["function"] == "revokeTemplate"


def test_reads_are_raw_eth_call_at_the_anchor_block(deployed, proxy):
    client = deployed.client
    user = uid()
    with client.intent(op_id="r:01"):
        result = client.register(user, uid())
    mark = len(proxy.methods())
    record = client.get_record(user)
    assert record.active and not record.has_holder
    calls = proxy.since(mark)
    assert [call["method"] for call in calls] == ["eth_call"]
    assert calls[0]["params"][1] == hex(deployed.sender.anchor_block)
    assert deployed.sender.anchor_block >= result.block_number


def test_net_gas_equals_the_local_client(deployed, node, artifact):
    env = deployed
    local = IrisRegistryClient(node.rpc_url, artifact=artifact)
    local.deploy(n_operators=1)
    holder_local = local.accounts[5]
    signed_client, holder = env.client, env.wallet.holders[0]

    def net(result, data_args) -> int:
        operation, args = data_args
        data = signed_client._encode(operation, signed_client._normalize_args(operation, args))
        return result.gas_used - calldata_cost(data)[2]

    pairs = []
    for scenario in range(2):
        u_local, u_signed = uid(), uid()
        ha, hb, hc, hd = uid(), uid(), uid(), uid()
        with_holder = scenario == 1
        steps_local = [
            (lambda: local.register(u_local, ha, holder=holder_local if with_holder else None),
             ("registerTemplate", (u_local, ha, holder_local if with_holder else None))),
            (lambda: local.log_verification(u_local, ha, True), ("logVerification", (u_local, ha, True))),
            (lambda: local.revoke(u_local, sender=holder_local if with_holder else None), ("revokeTemplate", (u_local,))),
            (lambda: local.reissue(u_local, hb), ("reissueTemplate", (u_local, hb))),
        ]
        steps_signed = [
            (lambda: signed_client.register(u_signed, hc, holder=holder if with_holder else None),
             ("registerTemplate", (u_signed, hc, holder if with_holder else None))),
            (lambda: signed_client.log_verification(u_signed, hc, True), ("logVerification", (u_signed, hc, True))),
            (lambda: signed_client.revoke(u_signed, sender=holder if with_holder else None), ("revokeTemplate", (u_signed,))),
            (lambda: signed_client.reissue(u_signed, hd), ("reissueTemplate", (u_signed, hd))),
        ]
        for k, ((run_local, args_local), (run_signed, args_signed)) in enumerate(zip(steps_local, steps_signed)):
            result_local = run_local()
            with signed_client.intent(op_id=f"g{scenario}:{k}"):
                result_signed = run_signed()
            pairs.append((args_local[0], net(result_local, args_local), net(result_signed, args_signed)))
    assert [(op, a) for op, a, _ in pairs] == [(op, b) for op, _, b in pairs]


def test_mined_revert_is_decoded_and_the_negative_probe_goes_through_register(deployed):
    env = deployed
    user = uid()
    with env.client.intent(op_id="neg:01", timed=False, expect_revert="NotAuthorized", gas_limit=60_000):
        with pytest.raises(ContractRevert) as caught:
            env.client.register(user, uid(), sender=env.wallet.holders[2])
    error = caught.value
    assert error.error_name == "NotAuthorized" and error.tx_hash and 21_000 < error.gas_used < 60_000
    assert env.wallet.holders[2] in error.error_args.values()
    signed = rows(env.journal, "SIGNED", "neg:01")[0]
    receipt = rows(env.journal, "RECEIPT", "neg:01")[0]
    assert signed["gas_limit"] == 60_000 and signed["expect_revert"] == "NotAuthorized"
    assert receipt["status"] == 0 and receipt["revert_reason"] == "NotAuthorized"
    assert not env.client.get_record(user).exists


# ---------------------------------------------------------------------------- contexto intent
def test_op_id_given_to_intent_reaches_the_signed_line(deployed):
    env = deployed
    with env.client.intent(op_id="hoodi-s00:u07:03", timed=True, meta={"user": "0x" + "ab" * 32}):
        env.client.register(uid(), uid())
    signed = rows(env.journal, "SIGNED", "hoodi-s00:u07:03")
    assert len(signed) == 1 and signed[0]["timed"] is True and signed[0]["user"] == "0x" + "ab" * 32
    assert [row["event"] for row in rows(env.journal, op_id="hoodi-s00:u07:03")][:3] == ["SIGNED", "SENT", "RECEIPT"]


def test_no_send_without_an_active_intent(deployed, proxy):
    env = deployed
    before = proxy.methods().count("eth_sendRawTransaction")
    lines = len(rows(env.journal))
    with pytest.raises(SafetyRefusal, match="sem op_id"):
        env.client.register(uid(), uid())
    with pytest.raises(SafetyRefusal, match="sem op_id"):
        env.client.transfer(env.wallet.operators[0], 1)
    assert proxy.methods().count("eth_sendRawTransaction") == before and len(rows(env.journal)) == lines


def test_one_transaction_per_context_and_repeated_op_id_refused(deployed, proxy):
    env = deployed
    with pytest.raises(SafetyRefusal, match="uma por contexto"):
        with env.client.intent(op_id="dup:01"):
            env.client.register(uid(), uid())
            env.client.register(uid(), uid())
    assert len(rows(env.journal, "SIGNED", "dup:01")) == 1
    with pytest.raises(SafetyRefusal, match="já tem linha SIGNED"):
        with env.client.intent(op_id="dup:01"):
            env.client.register(uid(), uid())
    with pytest.raises(SafetyRefusal, match="sem transação"):
        with env.client.intent(op_id="dup:02"):
            pass
    with pytest.raises(SafetyRefusal, match="aninhado"):
        with env.client.intent(op_id="dup:03"):
            with env.client.intent(op_id="dup:04"):
                pass
    with pytest.raises(ValueError, match="corpo"):
        with env.client.intent(op_id="dup:05"):
            raise ValueError("o corpo levantou antes do envio")  # não é mascarado pelo contexto
    assert not rows(env.journal, "SIGNED", "dup:02") and not rows(env.journal, "SIGNED", "dup:05")


def test_gas_limit_without_expect_revert_is_refused(deployed):
    with pytest.raises(SafetyRefusal, match="gas_limit"):
        with deployed.client.intent(op_id="gl:01", gas_limit=60_000):
            deployed.client.register(uid(), uid())
    assert not rows(deployed.journal, "SIGNED", "gl:01")


def test_transfer_needs_intent_and_only_reaches_wallet_accounts(deployed, node):
    env = deployed
    target = env.wallet.holders[1]
    before = int(node.rpc("eth_getBalance", [target, "latest"]), 16)
    with env.client.intent(op_id="fund:holder2", timed=False):
        result = env.client.transfer(target, 10**15)
    assert isinstance(result, SenderResult) and result.ok
    assert int(node.rpc("eth_getBalance", [target, "latest"]), 16) == before + 10**15
    assert env.sender.ledger.totals()["funded_wei"] == 10**15
    outsider = to_checksum_address("0x" + secrets.token_hex(20))
    with pytest.raises(SigningRefused):
        with env.client.intent(op_id="fund:outsider", timed=False):
            env.client.transfer(outsider, 10**15)
    assert not rows(env.journal, "SIGNED", "fund:outsider")
    assert env.sender.ledger.totals()["external_out_wei"] == 0


def test_dry_run_client_stops_before_signing(tmp_path, proxy, artifact, deployed):
    dry = make_client(tmp_path / "ensaio", proxy, artifact, execute=False, address=deployed.client.address)
    before = proxy.methods().count("eth_sendRawTransaction")
    with pytest.raises(DryRunStop) as caught:
        with dry.client.intent(op_id="dry:u1:01"):
            dry.client.register(uid(), uid())
    assert caught.value.prepared.gas_source == "no" and caught.value.prepared.dry_run
    assert proxy.methods().count("eth_sendRawTransaction") == before
    assert [row["event"] for row in rows(dry.journal)] == ["DRY_RUN"]
