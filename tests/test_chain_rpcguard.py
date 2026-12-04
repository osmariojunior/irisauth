"""Testes de ``irisauth.chain.rpcguard`` contra o servidor falso (``tests/testnet_fake_rpc.py``).

Nenhum teste usa a internet nem um nó Hardhat: cada operador é um ``FakeRpc`` em
``127.0.0.1``, porta efêmera, e o vigia de ``tests/testnet_guard.py`` derruba qualquer saída
do loopback e qualquer abertura do arquivo real de segredos. As transações assinadas usam só
a conta pública de desenvolvimento do Hardhat (mnemônico "test test ... junk") e nunca saem
do processo de teste.

O arquivo também cobre o próprio servidor falso (a interface dele é fixa e serve às outras
unidades) e o vigia.
"""
from __future__ import annotations

import inspect
import json
import logging
import os
import random
import socket
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from eth_account import Account
from eth_utils import keccak

import testnet_guard
from irisauth.chain import client as chain_client
from irisauth.chain.networks import PINNED_CHECKPOINTS, SafetyRefusal
from irisauth.chain.rpcguard import (
    READ_METHODS,
    SEND_METHODS,
    Endpoint,
    OperatorQuorumError,
    RpcCapabilityError,
    RpcEndpointsExhausted,
    RpcGuard,
    RpcNotYetAvailable,
    RpcRateLimited,
    RpcResponseError,
    RpcTransportError,
    classify_rpc_error,
)
from testnet_fake_rpc import FakeHttpError, FakeRpc, FakeRpcError
from testnet_guard import GuardViolation, loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

HOODI = 560048
SEPOLIA = 11155111
LOCAL = 31337
OPERATORS = {"send": ("publicnode", "Allnodes"), "witness": ("ethpandaops", "ethPandaOps"), "fallback": ("tenderly", "Tenderly")}
HARDHAT_MNEMONIC = "test test test test test test test test test test test junk"  # público, do Hardhat
FAKE_KEY = "CHAVEfalsa0123456789abcdefXYZ"
FAKE_QUERY_KEY = "segredoDeConsulta987654321"

Account.enable_unaudited_hdwallet_features()
DEV = Account.from_mnemonic(HARDHAT_MNEMONIC, account_path="m/44'/60'/0'/0/0")


# ---------------------------------------------------------------------------- apoio
class FakeClock:
    """Relógio monotônico falso: ``sleep`` avança o tempo na hora e anota a espera."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds)


def signed_raw(nonce: int = 0, chain_id: int = HOODI, *, to: str | None = None, gas: int = 21000) -> bytes:
    """Autotransferência de valor zero, tipo 2, assinada pela conta pública de desenvolvimento."""
    tx = {
        "type": 2, "chainId": chain_id, "nonce": nonce, "maxPriorityFeePerGas": 10**9, "maxFeePerGas": 3 * 10**9,
        "gas": gas, "to": to or DEV.address, "value": 0, "data": "0x", "accessList": [],
    }
    return bytes(DEV.sign_transaction(tx).raw_transaction)


def tx_hash_of(raw: bytes) -> str:
    return "0x" + keccak(raw).hex()


def endpoint(fake: FakeRpc, role: str = "send", *, suffix: str = "", operator: str | None = None) -> Endpoint:
    name, default_operator = OPERATORS[role]
    return Endpoint(name, role, operator or default_operator, fake.url + suffix)  # type: ignore[arg-type]


@pytest.fixture()
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture()
def fakes():
    """Fábrica de servidores falsos, todos derrubados no fim do teste."""
    started: list[FakeRpc] = []

    def make(chain_id: int = HOODI, **kwargs) -> FakeRpc:
        fake = FakeRpc(chain_id, **kwargs).start()
        started.append(fake)
        return fake

    yield make
    for fake in started:
        fake.stop()


@pytest.fixture()
def guards(clock):
    """Fábrica de guardas com relógio falso (o recuo e o limitador não gastam tempo real)."""
    made: list[RpcGuard] = []

    def make(endpoints, chain_id: int = HOODI, **kwargs) -> RpcGuard:
        kwargs.setdefault("sleep", clock.sleep)
        kwargs.setdefault("clock", clock.time)
        kwargs.setdefault("rng", random.Random(20261112))
        kwargs.setdefault("request_timeout_s", 5.0)
        guard = RpcGuard(list(endpoints), chain_id, **kwargs)
        made.append(guard)
        return guard

    yield make
    for guard in made:
        guard.close()


@pytest.fixture()
def trio(fakes):
    """Três operadores da Hoodi: envio, testemunha e reserva."""
    return fakes(operator="Allnodes"), fakes(operator="ethPandaOps"), fakes(operator="Tenderly")


def trio_endpoints(trio) -> list[Endpoint]:
    send, witness, fallback = trio
    return [endpoint(send, "send"), endpoint(witness, "witness"), endpoint(fallback, "fallback")]


def cleared(guard: RpcGuard) -> RpcGuard:
    """Passa o guarda pelas duas conferências que o envio em rede pública exige."""
    guard.verify(PINNED_CHECKPOINTS[guard.chain_id])
    guard.finalized_agreement()
    return guard


def events(guard: RpcGuard) -> list[str]:
    return [event["event"] for event in guard.stats()["events"]]


def assert_every_send_follows_a_chain_id(fake: FakeRpc) -> int:
    """Em todo o registro do servidor, cada envio vem logo depois de um ``eth_chainId`` no mesmo ponto."""
    methods = fake.methods()
    sends = [index for index, method in enumerate(methods) if method == "eth_sendRawTransaction"]
    for index in sends:
        assert index > 0 and methods[index - 1] == "eth_chainId", (index, methods)
    return len(sends)


# ---------------------------------------------------------------------------- lista de métodos
def test_read_and_send_method_lists():
    assert READ_METHODS == frozenset({
        "eth_chainId", "eth_blockNumber", "eth_getBlockByNumber", "eth_feeHistory", "eth_getBalance", "eth_getCode",
        "eth_getTransactionCount", "eth_getTransactionByHash", "eth_getTransactionReceipt", "eth_call",
        "eth_estimateGas", "eth_getLogs", "web3_clientVersion", "eth_config",
    })
    assert SEND_METHODS == frozenset({"eth_sendRawTransaction"})
    assert not (READ_METHODS & SEND_METHODS)


@pytest.mark.parametrize(
    "method",
    [
        "eth_sendTransaction", "eth_accounts", "eth_sign", "eth_signTransaction", "eth_signTypedData_v4",
        "personal_sign", "personal_unlockAccount", "personal_sendTransaction", "eth_sendRawTransaction",
        "hardhat_setBalance", "evm_mine", "debug_traceTransaction", "admin_peers", "eth_newFilter", "", "ETH_CHAINID",
    ],
)
def test_call_refuses_methods_outside_the_read_list(fakes, guards, method):
    fake = fakes()
    for allow_send in (False, True):
        guard = guards([endpoint(fake)], allow_send=allow_send)
        with pytest.raises(SafetyRefusal):
            guard.call(method, [{}])
    assert fake.requests == []  # a recusa é local: nada chega ao ponto


def test_call_refuses_send_method_and_points_to_send_raw(fakes, guards):
    fake = fakes()
    fake.accept_raw()
    guard = guards([endpoint(fake)], allow_send=True)
    with pytest.raises(SafetyRefusal, match="send_raw"):
        guard.call("eth_sendRawTransaction", ["0x" + signed_raw().hex()])
    assert fake.count("eth_sendRawTransaction") == 0
    with pytest.raises(SafetyRefusal):
        guard.call(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        guard.call("eth_blockNumber", "0x1")  # params tem de ser sequência, não texto
    with pytest.raises(ValueError):
        guard.call("eth_blockNumber", role="observe")


def test_dry_run_guard_never_sends(trio, guards):
    send, witness, fallback = trio
    send.accept_raw()
    send.set_account(DEV.address, balance=10**18)
    guard = cleared(guards(trio_endpoints(trio)))  # allow_send=False é o padrão
    assert guard.allow_send is False
    with pytest.raises(SafetyRefusal, match="ensaio"):
        guard.send_raw(signed_raw())
    for fake in trio:
        assert fake.count("eth_sendRawTransaction") == 0


def test_guard_with_send_only_for_allowed_chains(fakes, guards):
    fake = fakes(1)
    for chain_id in (1, 137, 8453, 17000):
        with pytest.raises(SafetyRefusal):
            RpcGuard([endpoint(fake)], chain_id, allow_send=True)
    for bad in (0, -1, True, "560048"):
        with pytest.raises(SafetyRefusal):
            RpcGuard([endpoint(fake)], bad)  # type: ignore[arg-type]
    # a sonda de mainnet é um guarda só de leitura: lê, e não tem como enviar
    probe = guards([Endpoint("mainnet-a", "send", "Allnodes", fake.url)], chain_id=1)
    fake.set_account(DEV.address, balance=5, nonce=3)
    assert int(probe.call("eth_getBalance", [DEV.address, "latest"]), 16) == 5
    assert int(probe.call("eth_getTransactionCount", [DEV.address, "latest"]), 16) == 3
    with pytest.raises(SafetyRefusal):
        probe.send_raw(signed_raw(chain_id=1))
    with pytest.raises(SafetyRefusal, match="nenhum marco"):
        probe.verify(())
    assert fake.count("eth_sendRawTransaction") == 0


def test_guard_construction_is_validated(fakes):
    fake = fakes()
    with pytest.raises(ValueError, match="pelo menos um"):
        RpcGuard([], HOODI)
    with pytest.raises(ValueError, match='papel "send"'):
        RpcGuard([endpoint(fake, "witness")], HOODI)
    with pytest.raises(ValueError, match="um ponto por papel"):
        RpcGuard([endpoint(fake, "send"), Endpoint("outro", "send", "Outro", fake.url)], HOODI)
    with pytest.raises(ValueError, match="repetidos"):
        RpcGuard([endpoint(fake, "send"), Endpoint("publicnode", "witness", "Outro", fake.url)], HOODI)
    with pytest.raises(ValueError):
        RpcGuard([endpoint(fake)], HOODI, requests_per_second=0)
    with pytest.raises(ValueError):
        RpcGuard([endpoint(fake)], HOODI, attempts=0)
    with pytest.raises(ValueError):
        RpcGuard(["http://127.0.0.1:1"], HOODI)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        Endpoint("x", "observe", "Op", fake.url)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Endpoint("", "send", "Op", fake.url)
    # a regra de URL de produção vale na construção do ponto
    for url in ("http://localhost:8545", "http://exemplo.org", "https://u:senha@rpc.exemplo.org", "ws://127.0.0.1:8545"):
        with pytest.raises(SafetyRefusal):
            Endpoint("x", "send", "Op", url)
    Endpoint("x", "send", "Op", "https://rpc.exemplo.org")
    Endpoint("x", "send", "Op", "http://[::1]:8549")


# ---------------------------------------------------------------------------- repetição e classes de erro
def test_rate_limit_429_respects_retry_after(fakes, guards, clock):
    fake = fakes()
    guard = guards([endpoint(fake)])
    assert guard.call("eth_blockNumber") == fake.header("latest")["number"]
    clock.sleeps.clear()
    fake.fail("eth_blockNumber", http=429, headers={"Retry-After": "7"})
    assert guard.call("eth_blockNumber") == fake.header("latest")["number"]
    assert fake.count("eth_blockNumber") == 3
    assert [round(s, 3) for s in clock.sleeps if s >= 7.0] == [7.0]  # esperou o que o provedor pediu
    stats = guard.stats()["per_endpoint"]["publicnode"]
    assert stats["rate_limited"] == 1 and stats["failures"] == 1 and stats["consecutive_failures"] == 0


def test_rate_limit_without_retries_raises_the_class(fakes, guards):
    fake = fakes()
    guard = guards([endpoint(fake)])
    fake.fail("eth_blockNumber", http=429, headers={"Retry-After": "2"})
    with pytest.raises(RpcRateLimited) as info:
        guard.call("eth_blockNumber", retry=False)
    assert info.value.http_status == 429 and info.value.retry_after_s == 2.0
    assert info.value.endpoint == "publicnode" and info.value.method == "eth_blockNumber"
    assert isinstance(info.value, RpcTransportError) and isinstance(info.value, chain_client.ChainError)
    assert info.value.exit_code == 75
    fake.fail("eth_blockNumber", http=408)
    with pytest.raises(RpcRateLimited):
        guard.call("eth_blockNumber", retry=False)


@pytest.mark.parametrize(
    "failure",
    [
        {"http": 500}, {"http": 502}, {"http": 503}, {"http": 504},
        {"http": 200, "message": "<html>manutenção</html>"},  # corpo que não é JSON
        {"http": 200, "message": ""},
        {},  # conexão fechada sem resposta
        {"code": -32005, "message": "limit exceeded"},
        {"code": -32029, "message": "Too Many Requests"},
        {"code": -32011, "message": "capacity"},
        {"code": 30, "message": "Request timeout on the free plan"},
        {"code": -32000, "message": "rate limit reached"},
    ],
)
def test_transient_failures_are_retried_with_backoff(fakes, guards, clock, failure):
    fake = fakes()
    guard = guards([endpoint(fake)], max_consecutive_failures=10)
    guard.call("eth_chainId")
    clock.sleeps.clear()
    fake.fail("eth_blockNumber", times=2, **failure)
    assert guard.call("eth_blockNumber") == fake.header("latest")["number"]
    assert fake.count("eth_blockNumber") == 3
    # recuo exponencial com sorteio: base 0,5 s e fator 2, cada espera entre a metade e o teto do degrau
    assert len(clock.sleeps) == 2
    assert 0.25 <= clock.sleeps[0] <= 0.5 and 0.5 <= clock.sleeps[1] <= 1.0


def test_transient_failure_gives_up_after_all_attempts(fakes, guards, clock):
    fake = fakes()
    guard = guards([endpoint(fake)], max_consecutive_failures=99, backoff_max_s=3.0)
    guard.call("eth_chainId")
    clock.sleeps.clear()
    fake.fail("eth_blockNumber", http=503, times=50)
    with pytest.raises(RpcTransportError) as info:
        guard.call("eth_blockNumber")
    assert not isinstance(info.value, RpcRateLimited)
    assert info.value.http_status == 503
    assert fake.count("eth_blockNumber") == 6  # 6 tentativas
    assert len(clock.sleeps) == 5 and max(clock.sleeps) <= 3.0  # teto do recuo
    with pytest.raises(RpcTransportError):
        guard.call("eth_blockNumber", retry=False)
    assert fake.count("eth_blockNumber") == 7


@pytest.mark.parametrize(
    ("code", "message", "http"),
    [
        (-32601, "the method eth_config does not exist/is not available", None),
        (4444, "pruned history unavailable: requested 0, earliest available 1000000", None),
        (-32602, "Archive data is not available on the free plan", None),
        (-32000, "missing trie node 0xabc (path ) state 0xdef is not available", None),
        (-32601, "method not found", 404),
    ],
)
def test_capability_errors_are_not_retried(fakes, guards, clock, code, message, http):
    fake = fakes()
    guard = guards([endpoint(fake)])
    guard.call("eth_chainId")
    clock.sleeps.clear()
    fake.fail("eth_getBlockByNumber", code=code, message=message, http=http, times=5)
    with pytest.raises(RpcCapabilityError) as info:
        guard.call("eth_getBlockByNumber", ["0x0", False])
    assert fake.count("eth_getBlockByNumber") == 1  # uma tentativa só
    assert clock.sleeps == []
    assert info.value.code == code and info.value.method == "eth_getBlockByNumber"
    assert isinstance(info.value, chain_client.ChainError) and not isinstance(info.value, RpcTransportError)
    assert guard.stats()["per_endpoint"]["publicnode"]["capability_errors"] == 1


def test_http_block_without_json_body_is_a_capability_error(fakes, guards):
    fake = fakes()
    guard = guards([endpoint(fake)])
    guard.call("eth_chainId")
    fake.fail("eth_getLogs", http=403, message="cadastre-se para usar este método", times=5)
    with pytest.raises(RpcCapabilityError) as info:
        guard.call("eth_getLogs", [{}])
    assert info.value.http_status == 403 and fake.count("eth_getLogs") == 1


@pytest.mark.parametrize("message", ["header not found", "Unknown block", "block not found: 0x1234", "could not find block"])
def test_unknown_block_is_retried(fakes, guards, clock, message):
    fake = fakes()
    fake.on("eth_call", "0x" + "00" * 31 + "01")
    guard = guards([endpoint(fake)])
    guard.call("eth_chainId")
    clock.sleeps.clear()
    fake.fail("eth_call", code=-32000, message=message, times=2)  # o servidor sorteado ainda não viu o bloco
    assert guard.call("eth_call", [{"to": DEV.address, "data": "0x"}, "0x3b8261"]) == "0x" + "00" * 31 + "01"
    assert fake.count("eth_call") == 3 and len(clock.sleeps) == 2
    # não é falha do ponto: não conta para a quarentena
    stats = guard.stats()["per_endpoint"]["publicnode"]
    assert stats["not_yet_available"] == 2 and stats["failures"] == 0

    fake.fail("eth_call", code=-32000, message=message, times=50)
    with pytest.raises(RpcNotYetAvailable):
        guard.call("eth_call", [{"to": DEV.address, "data": "0x"}, "0x3b8261"])
    assert fake.count("eth_call") == 3 + 6


def test_node_errors_reach_the_caller_as_the_client_rpc_error(fakes, guards, clock):
    """Reversão e erros do nó não são repetidos e chegam com código, mensagem e dados (como no cliente local)."""
    fake = fakes()
    revert_data = "0x82b42900"  # seletor de um erro customizado qualquer

    def reverting(params):
        raise FakeRpcError(3, "execution reverted", revert_data)

    fake.on("eth_estimateGas", reverting)
    guard = guards([endpoint(fake)])
    guard.call("eth_chainId")
    clock.sleeps.clear()
    with pytest.raises(RpcResponseError) as info:
        guard.call("eth_estimateGas", [{"to": DEV.address, "data": "0x"}])
    error = info.value
    assert (error.code, error.rpc_message, error.rpc_data, error.method) == (3, "execution reverted", revert_data, "eth_estimateGas")
    assert error.endpoint == "publicnode"
    assert isinstance(error, chain_client._RpcError) and isinstance(error, chain_client.ChainError)
    assert chain_client._revert_data(error.rpc_data) == revert_data  # o tratamento herdado do cliente serve
    assert fake.count("eth_estimateGas") == 1 and clock.sleeps == []
    stats = guard.stats()["per_endpoint"]["publicnode"]
    assert stats["response_errors"] == 1 and stats["failures"] == 0


@pytest.mark.parametrize(
    ("code", "message", "expected"),
    [
        (-32601, "method not found", "capability"),
        (4444, "pruned history unavailable", "capability"),
        (-32602, "Archive requests are not supported", "capability"),
        (-32000, "historical state is not available", "capability"),
        (-32005, "limit exceeded", "rate_limited"),
        (-32029, "", "rate_limited"),
        (-32011, "", "rate_limited"),
        (30, "Request timeout on the free plan", "rate_limited"),
        (429, "Too many requests", "rate_limited"),
        (-32000, "header not found", "not_yet"),
        (-32001, "Unknown block", "not_yet"),
        (-32000, "nonce too low", "response"),
        (-32000, "already known", "response"),
        (-32000, "replacement transaction underpriced", "response"),
        (-32000, "insufficient funds for gas * price + value", "response"),
        (3, "execution reverted", "response"),
        (None, "", "response"),
        ("-32601", "", "response"),  # código que não é inteiro não é confiável
        (True, "", "response"),
    ],
)
def test_classify_rpc_error_by_class(code, message, expected):
    assert classify_rpc_error(code, message) == expected


# ---------------------------------------------------------------------------- chain ID
def test_node_that_lies_about_the_chain_id_is_refused(fakes, guards):
    liar = fakes(1)  # responde como mainnet em uma URL que a configuração diz ser Hoodi
    guard = guards([endpoint(liar)])
    with pytest.raises(SafetyRefusal, match="MAINNET"):
        guard.call("eth_blockNumber")
    assert liar.methods() == ["eth_chainId"]  # a primeira requisição a cada ponto é o chain ID; nada mais saiu
    with pytest.raises(SafetyRefusal):
        guard.call("eth_getBalance", [DEV.address, "latest"])  # o ponto fica recusado
    with pytest.raises(SafetyRefusal):
        guard.verify(())
    assert liar.methods() == ["eth_chainId"]
    assert "CHAIN_ID_MISMATCH" in events(guard)
    assert guard.stats()["per_endpoint"]["publicnode"]["refused"] is True

    other = fakes(SEPOLIA)
    guard = guards([endpoint(other)])
    with pytest.raises(SafetyRefusal, match=str(SEPOLIA)):
        guard.call("eth_blockNumber")


def test_verify_refuses_when_any_endpoint_answers_another_chain(fakes, guards):
    send, witness = fakes(operator="Allnodes"), fakes(SEPOLIA, operator="ethPandaOps")
    guard = guards([endpoint(send, "send"), endpoint(witness, "witness")])
    with pytest.raises(SafetyRefusal, match="chain ID"):
        guard.verify(PINNED_CHECKPOINTS[HOODI])


def test_unreadable_chain_id_is_a_transport_failure(fakes, guards):
    fake = fakes()
    fake.on("eth_chainId", "hoodi")
    guard = guards([endpoint(fake)], max_consecutive_failures=99)
    with pytest.raises(RpcTransportError):
        guard.call("eth_blockNumber", retry=False)
    assert fake.count("eth_blockNumber") == 0


# ---------------------------------------------------------------------------- marcos
def test_verify_reports_chain_checkpoints_client_and_head(trio, guards):
    guard = guards(trio_endpoints(trio))
    report = guard.verify(PINNED_CHECKPOINTS[HOODI])
    assert report["chain_id"] == HOODI
    assert report["checkpoints"] == [list(item) for item in PINNED_CHECKPOINTS[HOODI]]
    assert list(report["endpoints"]) == ["publicnode", "ethpandaops", "tenderly"]
    for name, fake in zip(report["endpoints"], trio):
        entry = report["endpoints"][name]
        assert entry["status"] == "ok" and entry["chain_id"] == HOODI
        assert entry["client_version"] == fake.client_version
        assert [item["status"] for item in entry["checkpoints"]] == ["ok", "ok"]
        assert entry["head"]["number"] == int(fake.header("latest")["number"], 16)
        assert entry["head"]["rules_name"] == "osaka"
        assert entry["head"]["base_fee_wei"] == fake.base_fee_wei
        assert entry["host"] == fake.url and "url" not in entry
    assert json.dumps(report)  # serializável para preflight.json
    assert all(item["verified"] for item in guard.stats()["per_endpoint"].values())
    # sem argumento valem os marcos fixados no código
    assert guard.verify()["checkpoints"] == report["checkpoints"]


def test_divergent_checkpoint_is_refused(fakes, guards):
    pinned = dict(PINNED_CHECKPOINTS[HOODI])
    wrong = fakes(checkpoints={0: pinned[0], 3_900_000: "0x" + "12" * 32})
    guard = guards([endpoint(wrong)])
    with pytest.raises(SafetyRefusal, match="marco divergente"):
        guard.verify(PINNED_CHECKPOINTS[HOODI])
    assert "CHECKPOINT_MISMATCH" in events(guard)
    with pytest.raises(SafetyRefusal):  # o ponto fica recusado para qualquer uso
        guard.call("eth_blockNumber")

    # divergência em um ponto que não é o de envio também é recusa
    good, bad = fakes(operator="Allnodes"), fakes(checkpoints={}, operator="ethPandaOps")
    guard = guards([endpoint(good, "send"), endpoint(bad, "witness")])
    with pytest.raises(SafetyRefusal, match="marco divergente"):
        guard.verify(PINNED_CHECKPOINTS[HOODI])


def test_caller_cannot_weaken_the_pinned_checkpoints(fakes, guards):
    fake = fakes(checkpoints={})  # serve as alturas dos marcos com outro hash
    guard = guards([endpoint(fake)])
    with pytest.raises(SafetyRefusal, match="contradiz"):
        guard.verify([(0, "0x" + "34" * 32)])
    assert fake.count("eth_getBlockByNumber") == 0
    with pytest.raises(SafetyRefusal, match="marco divergente"):
        guard.verify(())  # lista vazia não desliga os marcos fixados
    for bad in ([(0,)], [("x", "0x" + "34" * 32)], [(-1, "0x" + "34" * 32)], [(5, "0x1234")], [(5, None)]):
        with pytest.raises(SafetyRefusal, match="malformado"):
            guards([endpoint(fakes())]).verify(bad)  # type: ignore[arg-type]


def test_extra_checkpoints_are_checked_too(fakes, guards):
    fake = fakes()
    height = 3_900_100
    guard = guards([endpoint(fake)])
    report = guard.verify([(height, fake.header(height)["hash"])])
    assert [item["number"] for item in report["endpoints"]["publicnode"]["checkpoints"]] == [0, 3_900_000, height]
    guard = guards([endpoint(fakes())])
    with pytest.raises(SafetyRefusal, match="marco divergente"):
        guard.verify([(height, "0x" + "56" * 32)])


@pytest.mark.parametrize("how", ["null", "pruned"])
def test_unavailable_checkpoint_is_tolerated_only_with_another_verified(fakes, guards, how):
    fake = fakes()

    def block_zero_unavailable(params):
        if params[0] == "0x0":
            if how == "pruned":
                raise FakeRpcError(4444, "pruned history unavailable: requested 0, earliest available 1000000")
            return None
        return FakeRpc.DEFAULT

    fake.on("eth_getBlockByNumber", block_zero_unavailable)
    guard = guards([endpoint(fake)])
    report = guard.verify(PINNED_CHECKPOINTS[HOODI])
    marks = report["endpoints"]["publicnode"]["checkpoints"]
    assert [(item["number"], item["status"]) for item in marks] == [(0, "indisponivel"), (3_900_000, "ok")]
    assert report["endpoints"]["publicnode"]["status"] == "ok"


def test_no_checkpoint_verified_is_refused(fakes, guards):
    send, witness = fakes(operator="Allnodes"), fakes(operator="ethPandaOps")
    pinned_heights = {hex(number) for number, _ in PINNED_CHECKPOINTS[HOODI]}

    def pruned(params):
        if params[0] in pinned_heights:
            raise FakeRpcError(-32602, "Archive data is not available")
        return FakeRpc.DEFAULT

    send.on("eth_getBlockByNumber", pruned)
    guard = guards([endpoint(send, "send"), endpoint(witness, "witness")])
    with pytest.raises(SafetyRefusal, match="nenhum marco"):
        guard.verify(PINNED_CHECKPOINTS[HOODI])

    # na testemunha, nenhum marco conferido não é recusa do comando, mas o ponto não fica conferido
    send2, witness2 = fakes(operator="Allnodes"), fakes(operator="ethPandaOps")
    witness2.on("eth_getBlockByNumber", pruned)
    guard = guards([endpoint(send2, "send"), endpoint(witness2, "witness")])
    report = guard.verify(PINNED_CHECKPOINTS[HOODI])
    assert report["endpoints"]["publicnode"]["status"] == "ok"
    assert report["endpoints"]["ethpandaops"]["status"] == "sem_marco"
    per_endpoint = guard.stats()["per_endpoint"]
    assert per_endpoint["publicnode"]["verified"] is True and per_endpoint["ethpandaops"]["verified"] is False


def test_verify_tolerates_an_offline_witness_but_not_an_offline_send(trio, guards):
    send, witness, fallback = trio
    witness.stop()
    guard = guards(trio_endpoints(trio))
    report = guard.verify(PINNED_CHECKPOINTS[HOODI])
    assert report["endpoints"]["ethpandaops"]["status"] == "indisponivel"
    assert report["endpoints"]["publicnode"]["status"] == report["endpoints"]["tenderly"]["status"] == "ok"

    send.stop()
    guard = guards(trio_endpoints(trio))
    with pytest.raises(RpcTransportError):
        guard.verify(PINNED_CHECKPOINTS[HOODI])


def test_local_chain_has_no_pinned_checkpoint(fakes, guards):
    node = fakes(LOCAL)
    guard = guards([Endpoint("hardhat", "send", "local", node.url)], chain_id=LOCAL)
    report = guard.verify(())
    assert report["checkpoints"] == [] and report["endpoints"]["hardhat"]["status"] == "ok"
    assert report["endpoints"]["hardhat"]["checkpoints"] == []


# ---------------------------------------------------------------------------- finalized em dois operadores
def test_finalized_agreement_between_send_and_witness(trio, guards):
    send, witness, fallback = trio
    low = int(send.header("finalized")["number"], 16) - 7
    witness.set_finalized(low)  # a testemunha está alguns blocos atrás: vale a altura mínima
    guard = guards(trio_endpoints(trio))
    result = guard.finalized_agreement()
    assert result["number"] == low
    assert result["hash"] == send.header(low)["hash"] == witness.header(low)["hash"]
    assert result["operators"] == ["Allnodes", "ethPandaOps"]
    assert result["endpoints"] == ["publicnode", "ethpandaops"] and result["roles"] == ["send", "witness"]
    assert result["substituted"] is None and result["failed"] == {}
    assert result["finalized"] == {"publicnode": low + 7, "ethpandaops": low}
    assert guard.conference_role() == "witness"
    assert fallback.requests == []  # o terceiro operador só entra por falha
    assert "WITNESS_SUBSTITUTED" not in events(guard)


def test_divergent_finalized_between_two_endpoints_is_refused(trio, guards):
    send, witness, fallback = trio
    height = int(send.header("finalized")["number"], 16)
    witness.set_finalized(height, "0x" + "ee" * 32)  # mesma altura, outro bloco: fork da própria rede
    guard = guards(trio_endpoints(trio))
    with pytest.raises(SafetyRefusal, match="finalized divergente") as info:
        guard.finalized_agreement()
    assert not isinstance(info.value, OperatorQuorumError)
    assert "FINALIZED_MISMATCH" in events(guard)
    assert not any(item["finalized_agreed"] for item in guard.stats()["per_endpoint"].values())


def test_offline_witness_is_replaced_by_the_third_operator(trio, guards):
    send, witness, fallback = trio
    recorded: list[dict] = []
    witness.stop()
    guard = guards(trio_endpoints(trio), recorder=recorded.append)
    result = guard.finalized_agreement()
    assert result["operators"] == ["Allnodes", "Tenderly"]
    assert result["endpoints"] == ["publicnode", "tenderly"]
    assert result["substituted"]["role"] == "witness" and result["substituted"]["by"] == "fallback"
    assert result["substituted"]["reason"] in ("RpcTransportError", "RpcEndpointsExhausted")
    assert "ethpandaops" in result["failed"]
    # o evento foi gravado e o papel de conferência passou ao substituto
    substitutions = [item for item in recorded if item.get("event") == "WITNESS_SUBSTITUTED"]
    assert len(substitutions) == 1
    assert substitutions[0]["from"] == "ethpandaops" and substitutions[0]["to"] == "tenderly"
    assert substitutions[0]["kind"] == "event" and substitutions[0]["operator"] == "Tenderly"
    assert guard.conference_role() == "fallback"
    assert guard.endpoint_for("witness").name == "tenderly"
    assert guard.stats()["substitutions"] == 1
    # as leituras de conferência passam a ir ao terceiro operador, pelos dois nomes de papel
    before = fallback.count("eth_blockNumber")
    guard.call("eth_blockNumber", role="witness")
    guard.call("eth_blockNumber", role=guard.conference_role())
    assert fallback.count("eth_blockNumber") == before + 2
    # repetir a conferência não grava o evento de novo
    guard.finalized_agreement()
    assert [item.get("event") for item in recorded].count("WITNESS_SUBSTITUTED") == 1


def test_offline_send_is_reported_and_witness_keeps_its_role(trio, guards):
    send, witness, fallback = trio
    send.stop()
    guard = guards(trio_endpoints(trio))
    result = guard.finalized_agreement()
    assert result["endpoints"] == ["ethpandaops", "tenderly"]
    assert result["substituted"]["role"] == "send" and result["substituted"]["by"] == "fallback"
    assert guard.conference_role() == "witness"


def test_two_of_three_operators_down_is_refused(trio, guards):
    send, witness, fallback = trio
    witness.stop()
    fallback.stop()
    guard = guards(trio_endpoints(trio))
    with pytest.raises(OperatorQuorumError, match="menos de dois operadores") as info:
        guard.finalized_agreement()
    assert isinstance(info.value, SafetyRefusal) and info.value.exit_code == 2
    assert "FINALIZED_QUORUM_FAILED" in events(guard)


def test_finalized_agreement_needs_two_distinct_operators(fakes, guards):
    alone = fakes()
    guard = guards([endpoint(alone)])
    with pytest.raises(OperatorQuorumError):
        guard.finalized_agreement()
    with pytest.raises(SafetyRefusal):
        guard.conference_role()
    # dois pontos do MESMO operador não valem como dois operadores
    a, b = fakes(), fakes()
    guard = guards([endpoint(a, "send", operator="Allnodes"), endpoint(b, "witness", operator="allnodes ")])
    with pytest.raises(OperatorQuorumError):
        guard.finalized_agreement()
    # com um terceiro de outro operador, vale a dupla distinta
    c = fakes()
    guard = guards([
        endpoint(a, "send", operator="Allnodes"), endpoint(b, "witness", operator="Allnodes"), endpoint(c, "fallback"),
    ])
    result = guard.finalized_agreement()
    assert result["operators"] == ["Allnodes", "Tenderly"] and result["substituted"]["role"] == "witness"


def test_witness_capability_error_moves_conference_reads_to_the_third_operator(trio, guards):
    send, witness, fallback = trio
    guard = cleared(guards(trio_endpoints(trio)))
    witness.fail("eth_getTransactionReceipt", code=4444, message="pruned history unavailable", times=5)
    assert guard.call("eth_getTransactionReceipt", ["0x" + "ab" * 32], role="witness") is None
    assert witness.count("eth_getTransactionReceipt") == 1 and fallback.count("eth_getTransactionReceipt") == 1
    assert guard.conference_role() == "fallback"
    assert events(guard).count("WITNESS_SUBSTITUTED") == 1
    # no ponto de envio o erro de capacidade só é devolvido: não há substituição
    send.fail("eth_getLogs", code=-32601, message="method not found")
    with pytest.raises(RpcCapabilityError):
        guard.call("eth_getLogs", [{}])
    assert guard.endpoint_for("send").name == "publicnode"


# ---------------------------------------------------------------------------- limitador
def test_token_bucket_spaces_requests(fakes, guards, clock):
    fake = fakes()
    recorded: list[dict] = []
    guard = guards([endpoint(fake)], requests_per_second=4.0, recorder=recorded.append)
    for _ in range(13):
        guard.call("eth_blockNumber")
    # 14 requisições (uma é o eth_chainId do primeiro uso); o balde começa com 4 fichas e repõe 4 por segundo
    assert len(fake.requests) == 14
    assert sum(clock.sleeps) == pytest.approx((14 - 4) / 4.0)
    assert all(s == pytest.approx(0.25) for s in clock.sleeps)
    stats = guard.stats()
    assert stats["limiter_wait_s"] == pytest.approx(2.5)
    assert sum(item["wait_ms"] for item in recorded if item["kind"] == "request") == pytest.approx(2500.0)
    # depois de uma pausa o balde enche de novo, mas só até a capacidade
    clock.now += 60.0
    clock.sleeps.clear()
    for _ in range(6):
        guard.call("eth_blockNumber")
    assert sum(clock.sleeps) == pytest.approx(0.5)


def test_token_bucket_in_real_time(fakes):
    fake = fakes()
    rate = 20.0
    with RpcGuard([endpoint(fake)], HOODI, requests_per_second=rate) as guard:
        started = time.perf_counter()
        for _ in range(30):
            guard.call("eth_blockNumber")
        elapsed = time.perf_counter() - started
    assert len(fake.requests) == 31
    assert elapsed >= (31 - rate) / rate - 0.05  # 11 requisições além do balde, a 20 por segundo
    times = [item["t"] for item in fake.requests]
    # esgotado o balde, as 10 requisições seguintes chegam ao servidor espaçadas de cerca de 1/20 s
    assert times[30] - times[20] >= 0.9 * 10 / rate


def test_reserve_moves_the_limiter_wait_out_of_the_timed_region(fakes, guards, clock):
    fake = fakes()
    recorded: list[dict] = []
    guard = guards([endpoint(fake)], requests_per_second=4.0, recorder=recorded.append)
    for _ in range(4):
        guard.call("eth_blockNumber")  # esvazia o balde (5 requisições com o eth_chainId)
    clock.sleeps.clear()
    waited = guard.reserve(2)
    assert waited == pytest.approx(0.5) and sum(clock.sleeps) == pytest.approx(0.5)
    clock.sleeps.clear()
    recorded.clear()
    guard.call("eth_blockNumber")
    guard.call("eth_blockNumber")
    assert clock.sleeps == []  # as duas requisições seguintes desta thread não esperam
    assert [item["wait_ms"] for item in recorded] == [0.0, 0.0]
    guard.call("eth_blockNumber")
    assert sum(clock.sleeps) == pytest.approx(0.25)  # a terceira volta a esperar a ficha
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            guard.reserve(bad)  # type: ignore[arg-type]


def test_rate_can_be_raised_for_a_burst_window(fakes, guards, clock):
    fake = fakes()
    guard = guards([endpoint(fake)], requests_per_second=4.0)
    guard.set_requests_per_second(12.0)
    clock.now += 10.0
    for _ in range(13):
        guard.call("eth_blockNumber")
    assert sum(clock.sleeps) == pytest.approx((14 - 12) / 12.0)
    with pytest.raises(ValueError):
        guard.set_requests_per_second(0)


# ---------------------------------------------------------------------------- quarentena e rodízio
def test_rotation_to_fallback_after_three_consecutive_failures(trio, guards, clock):
    send, witness, fallback = trio
    recorded: list[dict] = []
    guard = cleared(guards(trio_endpoints(trio), recorder=recorded.append))
    assert guard.endpoint_for("send").name == "publicnode"
    fallback_before = len(fallback.requests)
    send.fail("*", http=503, times=1000)
    assert guard.call("eth_blockNumber") == fallback.header("latest")["number"]
    assert send.count("eth_blockNumber") == 3  # três falhas seguidas e o ponto sai de uso
    assert fallback.count("eth_blockNumber") == 1
    assert guard.endpoint_for("send").name == "tenderly"
    stats = guard.stats()
    assert stats["rotations"] == 1 and stats["send_endpoint"] == "tenderly"
    assert stats["per_endpoint"]["publicnode"]["quarantined"] is True
    names = [item["event"] for item in recorded if item["kind"] == "event"]
    assert names.index("ENDPOINT_QUARANTINED") < names.index("ENDPOINT_ROTATED")
    rotated = next(item for item in recorded if item.get("event") == "ENDPOINT_ROTATED")
    assert (rotated["from"], rotated["to"]) == ("publicnode", "tenderly")
    # antes de servir como ponto de envio, o reserva teve chain ID, marcos e finalized conferidos
    checks = [item["method"] for item in fallback.requests[fallback_before:]]
    first_use = checks.index("eth_blockNumber")
    assert checks[0] == "eth_chainId"
    asked = [item["params"][0] for item in fallback.requests[fallback_before:][:first_use] if item["method"] == "eth_getBlockByNumber"]
    assert {hex(number) for number, _ in PINNED_CHECKPOINTS[HOODI]} <= set(asked) and "finalized" in asked
    # as chamadas seguintes seguem no reserva, sem tocar o ponto em quarentena
    guard.call("eth_blockNumber")
    assert send.count("eth_blockNumber") == 3 and fallback.count("eth_blockNumber") == 2


def test_rotation_back_after_the_quarantine_expires(trio, guards, clock):
    send, witness, fallback = trio
    guard = cleared(guards(trio_endpoints(trio)))
    send.fail("eth_blockNumber", http=503, times=3)
    guard.call("eth_blockNumber")
    assert guard.endpoint_for("send").name == "tenderly"
    clock.now += 61.0  # a quarentena de 60 s do ponto original acabou
    fallback.fail("*", http=502, times=1000)
    assert guard.call("eth_blockNumber") == send.header("latest")["number"]
    assert guard.endpoint_for("send").name == "publicnode"
    assert guard.stats()["rotations"] == 2


def test_rotation_with_nowhere_to_go_exits_with_code_75(trio, guards, clock):
    send, witness, fallback = trio
    guard = cleared(guards(trio_endpoints(trio)))
    fallback.stop()
    send.fail("*", http=503, times=1000)
    with pytest.raises(RpcEndpointsExhausted) as info:
        guard.call("eth_blockNumber")
    assert info.value.exit_code == 75 and isinstance(info.value, RpcTransportError)
    assert send.count("eth_blockNumber") == 3
    assert "ENDPOINTS_EXHAUSTED" in events(guard)
    # guarda de um ponto só: depois de três falhas não há para onde rodar
    alone = guards([endpoint(send)])
    with pytest.raises(RpcEndpointsExhausted):
        alone.call("eth_blockNumber")
    assert alone.stats()["rotations"] == 0


def test_rotation_refuses_a_fallback_that_fails_the_checks(trio, guards, fakes):
    send, witness, fallback = trio
    # reserva com finalized diferente do da testemunha: rodízio recusado
    guard = cleared(guards(trio_endpoints(trio)))
    height = int(fallback.header("finalized")["number"], 16)
    fallback.set_finalized(height, "0x" + "dd" * 32)
    with pytest.raises(SafetyRefusal, match="finalized divergente"):
        guard.rotate("teste")
    assert guard.endpoint_for("send").name == "publicnode"

    # reserva que passa a responder outro chain ID
    send2, witness2, fallback2 = fakes(operator="Allnodes"), fakes(operator="ethPandaOps"), fakes(operator="Tenderly")
    guard = cleared(guards([endpoint(send2, "send"), endpoint(witness2, "witness"), endpoint(fallback2, "fallback")]))
    fallback2.set_chain_id(1)
    with pytest.raises(SafetyRefusal, match="chain ID"):
        guard.rotate("teste")
    assert guard.endpoint_for("send").name == "publicnode"

    # sem testemunha viva não há segundo operador para conferir o reserva
    send3, witness3, fallback3 = fakes(operator="Allnodes"), fakes(operator="ethPandaOps"), fakes(operator="Tenderly")
    guard = cleared(guards([endpoint(send3, "send"), endpoint(witness3, "witness"), endpoint(fallback3, "fallback")]))
    witness3.stop()
    with pytest.raises(RpcEndpointsExhausted):
        guard.rotate("teste")


def test_explicit_rotate_returns_the_new_endpoint_name(trio, guards):
    guard = cleared(guards(trio_endpoints(trio)))
    assert guard.rotate("troca pedida pelo teste") == "tenderly"
    assert guard.endpoint_for("send").name == "tenderly" and guard.endpoint_for("fallback").name == "tenderly"
    assert guard.rotate("volta") == "publicnode"
    reasons = [event["reason"] for event in guard.stats()["events"] if event["event"] == "ENDPOINT_ROTATED"]
    assert reasons == ["troca pedida pelo teste", "volta"]


def test_long_retry_after_quarantines_at_once(trio, guards, clock):
    send, witness, fallback = trio
    guard = cleared(guards(trio_endpoints(trio)))
    clock.sleeps.clear()
    send.fail("eth_blockNumber", http=429, headers={"Retry-After": "900"})
    assert guard.call("eth_blockNumber") == fallback.header("latest")["number"]
    assert send.count("eth_blockNumber") == 1 and guard.endpoint_for("send").name == "tenderly"
    assert max(clock.sleeps, default=0.0) < 60.0  # ninguém dorme 15 min: o ponto vai direto para a quarentena


# ---------------------------------------------------------------------------- sigilo da URL
def _exception_texts(exc: BaseException) -> str:
    seen, parts, stack = set(), [], [exc]
    while stack:
        item = stack.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        parts += [str(item), repr(item), repr(item.args), repr(getattr(item, "__dict__", {}))]
        parts += traceback.format_exception(type(item), item, item.__traceback__)
        stack += [item.__cause__, item.__context__]
    return "\n".join(parts)


def test_url_with_access_key_never_leaks(fakes, clock, caplog):
    caplog.set_level(logging.DEBUG)
    send, witness = fakes(operator="Allnodes"), fakes(operator="ethPandaOps")
    suffix = f"/v3/{FAKE_KEY}?apikey={FAKE_QUERY_KEY}"
    secret_url = send.url + suffix
    recorded: list[dict] = []
    endpoints = [endpoint(send, "send", suffix=suffix), endpoint(witness, "witness", suffix=suffix)]
    guard = RpcGuard(
        endpoints, HOODI, allow_send=True, recorder=recorded.append, sleep=clock.sleep, clock=clock.time,
        max_consecutive_failures=99, attempts=2,
    )
    leaks: list[str] = [repr(endpoints[0]), str(endpoints[0]), repr(endpoints), json.dumps(endpoints[0].describe())]
    leaks += [repr(guard), str(guard)]

    def failing(action) -> None:
        try:
            action()
        except Exception as exc:  # noqa: BLE001 - o teste inspeciona qualquer exceção do guarda
            leaks.append(_exception_texts(exc))
        else:
            raise AssertionError("a ação deveria ter falhado")

    cleared(guard)
    guard.call("eth_blockNumber")
    send.fail("eth_blockNumber", http=503, times=2)
    failing(lambda: guard.call("eth_blockNumber"))
    send.fail("eth_blockNumber", http=429, headers={"Retry-After": "1"}, times=2)
    failing(lambda: guard.call("eth_blockNumber"))
    send.fail("eth_blockNumber", http=200, message=f"<html>erro ao chamar {secret_url}</html>", times=2)
    failing(lambda: guard.call("eth_blockNumber"))
    send.fail("eth_blockNumber", times=2)  # conexão derrubada
    failing(lambda: guard.call("eth_blockNumber"))
    send.fail("eth_blockNumber", http=403, message=f"sem acesso a {secret_url}")
    failing(lambda: guard.call("eth_blockNumber"))
    # o próprio nó ecoa a URL e a chave na mensagem de erro JSON-RPC
    send.fail("eth_call", code=-32000, message=f"upstream {secret_url} falhou; chave {FAKE_KEY}")
    failing(lambda: guard.call("eth_call", [{}, "latest"]))
    send.fail("eth_call", code=-32601, message=f"method not found at /v3/{FAKE_KEY}")
    failing(lambda: guard.call("eth_call", [{}, "latest"]))
    send.fail("eth_call", code=-32000, message=f"header not found ({FAKE_QUERY_KEY})", times=2)
    failing(lambda: guard.call("eth_call", [{}, "latest"]))
    # envio recusado pelo nó, depois nó fora do ar, depois nó em outra rede
    send.set_account(DEV.address, balance=10**18, nonce=5)
    send.accept_raw()
    failing(lambda: guard.send_raw(signed_raw(nonce=0)))  # "nonce too low"
    failing(lambda: guard.rotate(f"troca por causa de {secret_url}"))  # sem reserva: esgotado
    witness.stop()
    failing(lambda: guard.call("eth_blockNumber", role="witness"))
    failing(lambda: guard.finalized_agreement())
    send.set_chain_id(1)
    failing(lambda: guard.send_raw(signed_raw(nonce=5)))
    send.stop()
    failing(lambda: guard.call("eth_blockNumber"))
    failing(lambda: guard.verify(()))
    # URL recusada na construção
    failing(lambda: Endpoint("x", "send", "Op", f"http://localhost:8545/v3/{FAKE_KEY}"))
    failing(lambda: Endpoint("x", "send", "Op", f"https://u:{FAKE_KEY}@rpc.exemplo.org/"))

    leaks.append(json.dumps(recorded, default=str))
    leaks.append(json.dumps(guard.stats(), default=str))
    leaks.append(caplog.text)
    leaks += [record.getMessage() for record in caplog.records]
    guard.close()

    everything = "\n".join(leaks)
    for secret in (FAKE_KEY, FAKE_QUERY_KEY, secret_url, suffix):
        assert secret not in everything
    # o teste só vale se a chave realmente trafegou e se o transporte realmente registrou em DEBUG
    assert any(FAKE_KEY in path and FAKE_QUERY_KEY in path for path in send.paths)
    assert "<oculto>" in caplog.text and "POST" in caplog.text
    assert send.url in everything  # o host aparece; é a única forma pública da URL
    assert len([item for item in recorded if item["kind"] == "request"]) >= 20
    for item in recorded:
        assert "url" not in item and "params" not in item


def test_request_records_have_no_url_and_feed_the_error_rate(fakes, guards, clock):
    fake = fakes()
    recorded: list[dict] = []
    guard = guards([endpoint(fake)], recorder=recorded.append, max_consecutive_failures=99)
    guard.call("eth_blockNumber")
    fake.fail("eth_blockNumber", http=503)
    guard.call("eth_blockNumber")
    requests_seen = [item for item in recorded if item["kind"] == "request"]
    assert [item["method"] for item in requests_seen] == ["eth_chainId", "eth_blockNumber", "eth_blockNumber", "eth_blockNumber"]
    assert [item["outcome"] for item in requests_seen] == ["ok", "ok", "RpcTransportError", "ok"]
    assert [item["attempt"] for item in requests_seen] == [1, 1, 1, 2]
    assert requests_seen[2]["http"] == 503
    assert set(requests_seen[0]) == {
        "kind", "t", "endpoint", "role", "as", "operator", "host", "method", "attempt", "wait_ms", "ms", "outcome", "http", "code",
    }
    assert requests_seen[0]["host"] == fake.url and requests_seen[0]["endpoint"] == "publicnode"
    stats = guard.stats()
    assert stats["requests"] == 4 and stats["failures"] == 1 and stats["error_rate"] == pytest.approx(0.25)
    assert stats["per_method"] == {"eth_chainId": 1, "eth_blockNumber": 3}


def test_recorder_failure_does_not_break_the_call(fakes, guards):
    fake = fakes()

    def broken(record: dict) -> None:
        raise OSError("disco cheio")

    guard = guards([endpoint(fake)], recorder=broken)
    assert guard.call("eth_blockNumber") == fake.header("latest")["number"]
    assert guard.stats()["recorder_errors"] == 2


# ---------------------------------------------------------------------------- send_raw
def test_every_send_is_preceded_by_a_chain_id_on_the_same_endpoint(trio, guards):
    """Primeiro envio, repetição depois de erro e envio depois de ``rotate``: sempre ``eth_chainId`` antes."""
    send, witness, fallback = trio
    for fake in (send, fallback):
        fake.accept_raw()
    send.set_account(DEV.address, balance=10**18)
    fallback.set_account(DEV.address, balance=10**18, nonce=2)
    guard = cleared(guards(trio_endpoints(trio), allow_send=True))
    raws = [signed_raw(nonce) for nonce in range(3)]

    # 1. primeiro envio
    assert guard.send_raw(raws[0]) == tx_hash_of(raws[0])
    # 2. erro no envio e repetição do MESMO bruto: a conferência se repete junto
    send.fail("eth_sendRawTransaction", http=503)
    with pytest.raises(RpcTransportError):
        guard.send_raw(raws[1])
    assert guard.send_raw(raws[1]) == tx_hash_of(raws[1])
    # 3. erro no próprio eth_chainId: nada é enviado, e a repetição confere de novo
    send.fail("eth_chainId", http=503)
    sends_before = send.count("eth_sendRawTransaction")
    with pytest.raises(RpcTransportError):
        guard.send_raw(raws[2])
    assert send.count("eth_sendRawTransaction") == sends_before
    # 4. troca de ponto: o envio seguinte sai pelo reserva, também depois de um eth_chainId nele
    assert guard.rotate("teste de rodízio") == "tenderly"
    assert guard.send_raw(raws[2]) == tx_hash_of(raws[2])
    # 5. retransmissão de um bruto já conhecido: o nó responde "already known" e a conferência veio antes
    with pytest.raises(RpcResponseError, match="already known"):
        guard.send_raw(raws[2])

    assert assert_every_send_follows_a_chain_id(send) == 3
    assert assert_every_send_follows_a_chain_id(fallback) == 2
    assert assert_every_send_follows_a_chain_id(witness) == 0  # a testemunha nunca recebe transação
    # cada envio tem o seu próprio eth_chainId: nenhum eth_chainId serve a dois envios
    for fake in (send, fallback):
        methods = fake.methods()
        for index, method in enumerate(methods):
            if method == "eth_sendRawTransaction" and index + 1 < len(methods):
                assert methods[index + 1] != "eth_sendRawTransaction"
    assert send.account(DEV.address)["nonce"] == 2 and fallback.account(DEV.address)["nonce"] == 3


def test_before_send_runs_after_the_chain_id_answer_and_before_the_send(trio, guards):
    send, witness, fallback = trio
    send.accept_raw()
    send.set_account(DEV.address, balance=10**18)
    guard = cleared(guards(trio_endpoints(trio), allow_send=True))
    seen: list[list[str]] = []
    raw = signed_raw(0)
    start = len(send.requests)
    tx_hash = guard.send_raw(raw, before_send=lambda: seen.append(send.methods()[start:]))
    assert seen == [["eth_chainId"]]  # no instante de t0 o chain ID já voltou e o bruto ainda não saiu
    assert send.methods()[start:] == ["eth_chainId", "eth_sendRawTransaction"]
    assert tx_hash == tx_hash_of(raw)
    assert send.requests[-1]["params"] == ["0x" + raw.hex()]

    def refuse() -> None:
        raise RuntimeError("diário não gravou")

    with pytest.raises(RuntimeError, match="diário"):
        guard.send_raw(signed_raw(1), before_send=refuse)
    assert send.count("eth_sendRawTransaction") == 1  # se before_send levanta, nada é enviado


def test_node_switching_to_mainnet_between_two_sends_is_refused(trio, guards):
    send, witness, fallback = trio
    send.accept_raw()
    send.set_account(DEV.address, balance=10**18)
    guard = cleared(guards(trio_endpoints(trio), allow_send=True))
    assert guard.send_raw(signed_raw(0)) == tx_hash_of(signed_raw(0))

    send.set_chain_id(1)  # o nó foi trocado ou desviado entre o prepare e o reenvio
    called: list[str] = []
    with pytest.raises(SafetyRefusal, match="MAINNET"):
        guard.send_raw(signed_raw(1), before_send=lambda: called.append("t0"))
    assert called == []
    assert send.count("eth_sendRawTransaction") == 1  # o servidor não recebeu o segundo bruto
    assert send.methods()[-1] == "eth_chainId"
    assert "CHAIN_ID_MISMATCH" in events(guard)
    # o ponto fica recusado: nem leitura nem nova tentativa de envio saem por ele
    seen = len(send.requests)
    with pytest.raises(SafetyRefusal):
        guard.send_raw(signed_raw(1))
    with pytest.raises(SafetyRefusal):
        guard.call("eth_blockNumber")
    assert len(send.requests) == seen
    # e o guarda não roda sozinho para o reserva: a decisão é humana
    assert guard.endpoint_for("send").name == "publicnode" and fallback.count("eth_sendRawTransaction") == 0


def test_send_raw_refuses_raw_of_another_type_or_chain(trio, guards):
    send, witness, fallback = trio
    send.accept_raw()
    send.set_account(DEV.address, balance=10**18)
    guard = cleared(guards(trio_endpoints(trio), allow_send=True))
    seen = len(send.requests)
    legacy = bytes(DEV.sign_transaction(
        {"nonce": 0, "gasPrice": 10**9, "gas": 21000, "to": DEV.address, "value": 0, "data": b"", "chainId": HOODI}
    ).raw_transaction)
    access_list = bytes(DEV.sign_transaction(
        {"type": 1, "chainId": HOODI, "nonce": 0, "gasPrice": 10**9, "gas": 21000, "to": DEV.address, "value": 0,
         "data": "0x", "accessList": []}
    ).raw_transaction)
    assert legacy[0] >= 0xC0 and access_list[0] == 0x01
    bad_raws = [
        legacy,  # legada
        access_list,  # tipo 1
        signed_raw(0, SEPOLIA),  # tipo 2 de outra testnet
        signed_raw(0, 1),  # tipo 2 de mainnet
        signed_raw(0, LOCAL),
        b"\x02" + b"\x00" * 40,  # tipo 2 ilegível
        b"\x02",
        b"",
    ]
    for raw in bad_raws:
        with pytest.raises(SafetyRefusal) as info:
            guard.send_raw(raw)
        assert raw.hex() not in str(info.value) or raw == b""
    for not_bytes in ("0x" + signed_raw(0).hex(), None, 123, [2, 0]):
        with pytest.raises(SafetyRefusal):
            guard.send_raw(not_bytes)  # type: ignore[arg-type]
    assert len(send.requests) == seen  # a recusa é anterior a qualquer requisição
    assert guard.send_raw(bytearray(signed_raw(0))) == tx_hash_of(signed_raw(0))


def test_public_send_requires_verify_and_finalized_agreement(trio, guards):
    send, witness, fallback = trio
    send.accept_raw()
    send.set_account(DEV.address, balance=10**18)
    guard = guards(trio_endpoints(trio), allow_send=True)
    with pytest.raises(SafetyRefusal, match="ainda não conferido"):
        guard.send_raw(signed_raw(0))
    guard.verify(PINNED_CHECKPOINTS[HOODI])
    with pytest.raises(SafetyRefusal, match="ainda não conferido"):
        guard.send_raw(signed_raw(0))  # marcos conferidos, mas falta finalized em dois operadores
    assert send.count("eth_sendRawTransaction") == 0
    guard.finalized_agreement()
    assert guard.send_raw(signed_raw(0)) == tx_hash_of(signed_raw(0))
    # a testemunha nunca é ponto de envio, e o reserva só depois das conferências dele (aqui, já feitas)
    with pytest.raises(SafetyRefusal):
        guard.send_raw(signed_raw(1), role="witness")
    assert witness.count("eth_sendRawTransaction") == 0


def test_fallback_smoke_send_goes_through_the_same_checks(trio, guards):
    send, witness, fallback = trio
    fallback.accept_raw()
    fallback.set_account(DEV.address, balance=10**18)
    guard = guards(trio_endpoints(trio), allow_send=True)
    guard.verify(PINNED_CHECKPOINTS[HOODI])
    guard.finalized_agreement()  # send e witness concordam; o reserva ainda não participou
    with pytest.raises(SafetyRefusal, match="ainda não conferido"):
        guard.send_raw(signed_raw(0), role="fallback")
    assert guard.rotate("fumaça do reserva") == "tenderly"  # o rodízio confere o reserva
    assert guard.rotate("volta") == "publicnode"
    assert guard.send_raw(signed_raw(0), role="fallback") == tx_hash_of(signed_raw(0))
    assert assert_every_send_follows_a_chain_id(fallback) == 1 and send.count("eth_sendRawTransaction") == 0


def test_local_chain_send_needs_no_checkpoint(fakes, guards):
    node = fakes(LOCAL)
    node.accept_raw()
    node.set_account(DEV.address, balance=10**18)
    guard = guards([Endpoint("hardhat", "send", "local", node.url)], chain_id=LOCAL, allow_send=True)
    raw = signed_raw(0, LOCAL)
    assert guard.send_raw(raw) == tx_hash_of(raw)
    assert node.methods() == ["eth_chainId", "eth_chainId", "eth_sendRawTransaction"]  # primeiro uso, depois o do envio
    with pytest.raises(SafetyRefusal):
        guard.send_raw(signed_raw(1, HOODI))


def test_send_raw_single_attempt_and_node_rejection(trio, guards, clock):
    send, witness, fallback = trio
    send.accept_raw()
    send.set_account(DEV.address, balance=10**18, nonce=4)
    guard = cleared(guards(trio_endpoints(trio), allow_send=True))
    clock.now += 10.0  # balde do limitador cheio de novo
    clock.sleeps.clear()
    # erro temporário: UMA tentativa, sem recuo; quem repete é o remetente
    send.fail("eth_sendRawTransaction", http=502)
    with pytest.raises(RpcTransportError):
        guard.send_raw(signed_raw(4))
    assert send.count("eth_sendRawTransaction") == 1 and clock.sleeps == []
    # recusa do nó chega como erro JSON-RPC, com a mensagem para o remetente classificar
    with pytest.raises(RpcResponseError, match="nonce too low") as info:
        guard.send_raw(signed_raw(3))
    assert info.value.code == -32000 and info.value.method == "eth_sendRawTransaction"
    # resposta que não é um hash de 32 bytes não é devolvida como sucesso
    send.on("eth_sendRawTransaction", "ok", times=1)
    with pytest.raises(RpcTransportError, match="não é um hash"):
        guard.send_raw(signed_raw(4))


def test_send_record_is_deferred_out_of_the_timed_region(trio, guards):
    send, witness, fallback = trio
    send.accept_raw()
    send.set_account(DEV.address, balance=10**18)
    recorded: list[dict] = []
    guard = cleared(guards(trio_endpoints(trio), allow_send=True, recorder=recorded.append))
    recorded.clear()
    guard.send_raw(signed_raw(0))
    # ao voltar de send_raw só o registro do eth_chainId foi gravado; o do envio espera a próxima atividade
    assert [item["method"] for item in recorded] == ["eth_chainId"]
    guard.flush_records()
    assert [item["method"] for item in recorded] == ["eth_chainId", "eth_sendRawTransaction"]
    assert recorded[-1]["outcome"] == "ok" and recorded[-1]["as"] == "send"
    recorded.clear()
    guard.send_raw(signed_raw(1))
    guard.call("eth_blockNumber")  # qualquer chamada seguinte entrega o registro adiado, na ordem
    assert [item["method"] for item in recorded] == ["eth_chainId", "eth_sendRawTransaction", "eth_blockNumber"]


# ---------------------------------------------------------------------------- servidor falso (interface fixa)
def rpc(fake: FakeRpc, method: str, params: list | None = None, *, path: str = "/") -> dict:
    """Chamada JSON-RPC crua ao servidor falso, pela biblioteca padrão e sem proxy."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    request = urllib.request.Request(fake.url + path, data=body, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=5) as response:
        return json.loads(response.read())


def test_fake_rpc_interface_is_the_fixed_one():
    init = inspect.signature(FakeRpc.__init__)
    assert list(init.parameters) == ["self", "chain_id", "checkpoints", "operator"]
    assert init.parameters["chain_id"].default == 560048
    assert init.parameters["checkpoints"].kind is inspect.Parameter.KEYWORD_ONLY
    assert init.parameters["operator"].default == "falso"
    expected = {
        "on": ["self", "method", "handler", "times"],
        "fail": ["self", "method", "http", "code", "message", "headers", "times"],
        "set_chain_id": ["self", "chain_id"],
        "add_block": ["self", "header"],
        "set_head": ["self", "number"],
        "set_finalized": ["self", "number", "block_hash"],
        "set_account": ["self", "address", "balance", "nonce", "code"],
        "accept_raw": ["self", "status", "gas_used", "logs", "mine"],
    }
    for name, parameters in expected.items():
        assert list(inspect.signature(getattr(FakeRpc, name)).parameters) == parameters, name
    assert inspect.signature(FakeRpc.fail).parameters["times"].default == 1
    assert inspect.signature(FakeRpc.accept_raw).parameters["gas_used"].default == 21000
    for name in ("start", "stop", "__enter__", "__exit__"):
        assert callable(getattr(FakeRpc, name))


def test_fake_rpc_builtin_answers(fakes):
    fake = fakes()
    assert fake.url.startswith("http://127.0.0.1:")
    assert rpc(fake, "eth_chainId")["result"] == hex(HOODI)
    assert rpc(fake, "web3_clientVersion")["result"] == fake.client_version
    head = int(rpc(fake, "eth_blockNumber")["result"], 16)
    latest = rpc(fake, "eth_getBlockByNumber", ["latest", False])["result"]
    finalized = rpc(fake, "eth_getBlockByNumber", ["finalized", False])["result"]
    assert int(latest["number"], 16) == head > int(finalized["number"], 16)
    assert abs(int(latest["timestamp"], 16) - time.time()) < 60  # cabeça fresca
    assert "blockAccessListHash" not in latest and "slotNumber" not in latest  # Hoodi: regras de Osaka
    for number, block_hash in PINNED_CHECKPOINTS[HOODI]:  # serve os marcos fixados
        assert rpc(fake, "eth_getBlockByNumber", [hex(number), False])["result"]["hash"] == block_hash
    assert rpc(fake, "eth_getBlockByNumber", [hex(head + 1), False])["result"] is None
    assert rpc(fake, "eth_getBalance", [DEV.address, "latest"])["result"] == "0x0"
    assert rpc(fake, "eth_getTransactionCount", [DEV.address, "latest"])["result"] == "0x0"
    assert rpc(fake, "eth_getCode", [DEV.address, "latest"])["result"] == "0x"
    history = rpc(fake, "eth_feeHistory", ["0x4", "latest", [10, 50, 90]])["result"]
    assert len(history["baseFeePerGas"]) == 5 and len(history["reward"]) == 4 and len(history["reward"][0]) == 3
    assert rpc(fake, "eth_getTransactionByHash", ["0x" + "00" * 32])["result"] is None
    assert rpc(fake, "eth_getTransactionReceipt", ["0x" + "00" * 32])["result"] is None
    # todo outro método devolve -32601 até um teste registrar o roteiro
    for method in ("eth_estimateGas", "eth_call", "eth_getLogs", "eth_sendRawTransaction", "eth_sendTransaction"):
        assert rpc(fake, method, [{}])["error"]["code"] == -32601
    # registro em ordem, com as quatro chaves fixas
    assert [set(item) for item in fake.requests][0] == {"n", "t", "method", "params"}
    numbers = [item["n"] for item in fake.requests]
    assert numbers == sorted(numbers) and len(set(numbers)) == len(numbers)
    assert fake.requests[0]["method"] == "eth_chainId" and fake.requests[3]["params"] == ["latest", False]

    sepolia = fakes(SEPOLIA)
    header = rpc(sepolia, "eth_getBlockByNumber", ["latest", False])["result"]
    assert "blockAccessListHash" in header and "slotNumber" in header  # Sepolia: regras de Amsterdam
    for number, block_hash in PINNED_CHECKPOINTS[SEPOLIA]:
        assert rpc(sepolia, "eth_getBlockByNumber", [hex(number), False])["result"]["hash"] == block_hash


def test_fake_rpc_instances_of_the_same_chain_agree(fakes):
    a, b, other = fakes(operator="A"), fakes(operator="B"), fakes(SEPOLIA)
    for tag in ("finalized", "latest", hex(3_900_123)):
        assert a.header(tag)["hash"] == b.header(tag)["hash"]
    assert a.header(100)["hash"] != other.header(100)["hash"]
    b.set_finalized(int(a.header("finalized")["number"], 16), "0x" + "ab" * 32)
    assert a.header("finalized")["hash"] != b.header("finalized")["hash"] == "0x" + "ab" * 32
    a.set_head(4_000_000)
    assert int(a.header("latest")["number"], 16) == 4_000_000
    a.add_block({"number": 4_000_001, "hash": "0x" + "cd" * 32, "baseFeePerGas": 7})
    assert a.header("latest")["hash"] == "0x" + "cd" * 32 and a.header("latest")["baseFeePerGas"] == "0x7"
    assert FakeRpc(HOODI, checkpoints={}).header(0)["hash"] != PINNED_CHECKPOINTS[HOODI][0][1]
    assert FakeRpc(HOODI, checkpoints={5: "0x" + "99" * 32}).header(5)["hash"] == "0x" + "99" * 32


def test_fake_rpc_scripts_and_failures(fakes):
    fake = fakes()
    fake.on("eth_estimateGas", "0x5208")
    fake.on("eth_call", lambda params: params[0]["data"])
    assert rpc(fake, "eth_estimateGas", [{}])["result"] == "0x5208"
    assert rpc(fake, "eth_call", [{"data": "0xabcd"}, "latest"])["result"] == "0xabcd"
    # roteiro com prazo tem precedência e depois some
    fake.on("eth_estimateGas", "0x1", times=2)
    assert [rpc(fake, "eth_estimateGas", [{}])["result"] for _ in range(3)] == ["0x1", "0x1", "0x5208"]

    def revert(params):
        raise FakeRpcError(3, "execution reverted", "0x82b42900")

    fake.on("eth_call", revert, times=1)
    error = rpc(fake, "eth_call", [{"data": "0x"}, "latest"])["error"]
    assert error == {"code": 3, "message": "execution reverted", "data": "0x82b42900"}
    # DEFAULT cai na resposta embutida; roteiro também vale para método embutido
    fake.on("eth_blockNumber", lambda params: FakeRpc.DEFAULT)
    assert rpc(fake, "eth_blockNumber")["result"] == fake.header("latest")["number"]
    fake.on("eth_blockNumber", "0x7")
    assert rpc(fake, "eth_blockNumber")["result"] == "0x7"

    # falhas: erro JSON-RPC, erro HTTP com cabeçalho, corpo que não é JSON, conexão derrubada
    fake.fail("eth_blockNumber", code=-32005, message="limit exceeded")
    assert rpc(fake, "eth_blockNumber")["error"] == {"code": -32005, "message": "limit exceeded"}
    assert rpc(fake, "eth_blockNumber")["result"] == "0x7"  # times=1: só a próxima
    fake.fail("eth_blockNumber", http=429, headers={"Retry-After": "3"}, times=2)
    for _ in range(2):
        with pytest.raises(urllib.error.HTTPError) as info:
            rpc(fake, "eth_blockNumber")
        assert info.value.code == 429 and info.value.headers["Retry-After"] == "3"
    fake.fail("eth_blockNumber", http=200, message="<html>")
    with pytest.raises(json.JSONDecodeError):
        rpc(fake, "eth_blockNumber")
    fake.fail("*")
    with pytest.raises((urllib.error.URLError, ConnectionError, OSError)):
        rpc(fake, "eth_chainId")
    fake.on("eth_getLogs", lambda params: (_ for _ in ()).throw(FakeHttpError(503, "fora do ar", {"X-Teste": "1"})))
    with pytest.raises(urllib.error.HTTPError) as info:
        rpc(fake, "eth_getLogs", [{}])
    assert info.value.code == 503
    assert rpc(fake, "eth_blockNumber")["result"] == "0x7"  # o servidor segue de pé
    assert fake.count("eth_blockNumber") == len([m for m in fake.methods() if m == "eth_blockNumber"]) == 8
    # o servidor aceita qualquer caminho (URL com chave) e anota os caminhos
    rpc(fake, "eth_chainId", path="/v3/abc")
    assert fake.paths[-1] == "/v3/abc"


def test_fake_rpc_accept_raw_checks_type_chain_nonce_and_balance(fakes):
    fake = fakes()
    raw = signed_raw(0)
    assert rpc(fake, "eth_sendRawTransaction", ["0x" + raw.hex()])["error"]["code"] == -32601  # antes de accept_raw
    fake.accept_raw(gas_used=21_000)
    assert "insufficient funds" in rpc(fake, "eth_sendRawTransaction", ["0x" + raw.hex()])["error"]["message"]
    fake.set_account(DEV.address, balance=10**18)
    assert "invalid chain id" in rpc(fake, "eth_sendRawTransaction", ["0x" + signed_raw(0, SEPOLIA).hex()])["error"]["message"]
    assert "Nonce too high" in rpc(fake, "eth_sendRawTransaction", ["0x" + signed_raw(1).hex()])["error"]["message"]
    legacy = bytes(DEV.sign_transaction(
        {"nonce": 0, "gasPrice": 10**9, "gas": 21000, "to": DEV.address, "value": 0, "data": b"", "chainId": HOODI}
    ).raw_transaction)
    assert "type not supported" in rpc(fake, "eth_sendRawTransaction", ["0x" + legacy.hex()])["error"]["message"]

    head = int(fake.header("latest")["number"], 16)
    assert rpc(fake, "eth_sendRawTransaction", ["0x" + raw.hex()])["result"] == tx_hash_of(raw)
    receipt = rpc(fake, "eth_getTransactionReceipt", [tx_hash_of(raw)])["result"]
    assert receipt["status"] == "0x1" and receipt["gasUsed"] == hex(21_000) and receipt["type"] == "0x2"
    assert int(receipt["blockNumber"], 16) == head + 1 == int(rpc(fake, "eth_blockNumber")["result"], 16)
    assert receipt["effectiveGasPrice"] == hex(2 * 10**9)  # min(maxFee, taxa base + gorjeta)
    stored = rpc(fake, "eth_getTransactionByHash", [tx_hash_of(raw)])["result"]
    assert stored["from"] == DEV.address and stored["chainId"] == hex(HOODI) and stored["blockNumber"] == receipt["blockNumber"]
    assert fake.account(DEV.address) == {"balance": 10**18 - 21_000 * 2 * 10**9, "nonce": 1, "code": "0x"}
    assert rpc(fake, "eth_getTransactionCount", [DEV.address, "latest"])["result"] == "0x1"
    assert "already known" in rpc(fake, "eth_sendRawTransaction", ["0x" + raw.hex()])["error"]["message"]
    assert "nonce too low" in rpc(fake, "eth_sendRawTransaction", ["0x" + signed_raw(0, gas=30_000).hex()])["error"]["message"]

    # reversão minerada, com logs, e transação pendente até mine()
    fake.accept_raw(status=0, gas_used=60_000, logs=[{"topics": ["0x" + "11" * 32], "data": "0x01"}], mine=False)
    pending = signed_raw(1, gas=60_000)
    assert rpc(fake, "eth_sendRawTransaction", ["0x" + pending.hex()])["result"] == tx_hash_of(pending)
    assert rpc(fake, "eth_getTransactionReceipt", [tx_hash_of(pending)])["result"] is None
    assert rpc(fake, "eth_getTransactionByHash", [tx_hash_of(pending)])["result"]["blockNumber"] is None
    assert rpc(fake, "eth_getTransactionCount", [DEV.address, "latest"])["result"] == "0x1"
    assert rpc(fake, "eth_getTransactionCount", [DEV.address, "pending"])["result"] == "0x2"
    fake.mine()
    reverted = rpc(fake, "eth_getTransactionReceipt", [tx_hash_of(pending)])["result"]
    assert reverted["status"] == "0x0" and reverted["gasUsed"] == hex(60_000)
    assert reverted["logs"][0]["topics"] == ["0x" + "11" * 32] and reverted["logs"][0]["transactionHash"] == tx_hash_of(pending)
    # transação que some da mempool
    fake.accept_raw(mine=False)
    lost = signed_raw(2)
    rpc(fake, "eth_sendRawTransaction", ["0x" + lost.hex()])
    assert fake.drop_transaction(tx_hash_of(lost)) is True and fake.drop_transaction(tx_hash_of(lost)) is False
    assert rpc(fake, "eth_getTransactionByHash", [tx_hash_of(lost)])["result"] is None
    # o nó "muda de rede": o mesmo bruto passa a ser recusado
    fake.set_chain_id(1)
    assert rpc(fake, "eth_chainId")["result"] == "0x1"
    assert "invalid chain id" in rpc(fake, "eth_sendRawTransaction", ["0x" + lost.hex()])["error"]["message"]


def test_fake_rpc_stop_and_restart_on_the_same_port():
    fake = FakeRpc()
    with pytest.raises((urllib.error.URLError, OSError)):
        rpc(fake, "eth_chainId")  # ainda não subiu
    with fake:
        url = fake.url
        assert rpc(fake, "eth_chainId")["result"] == hex(HOODI)
    with pytest.raises((urllib.error.URLError, OSError)):
        rpc(fake, "eth_chainId")
    fake.start()
    try:
        assert fake.url == url and rpc(fake, "eth_chainId")["result"] == hex(HOODI)
        assert fake.start() is fake  # sem efeito se já está no ar
    finally:
        fake.stop()
    fake.stop()  # idempotente


# ---------------------------------------------------------------------------- vigia
def test_guard_fixture_points_env_file_to_a_temporary_place(no_real_secrets):
    env_file = Path(os.environ["IRISAUTH_TESTNET_ENV_FILE"])
    assert env_file == no_real_secrets and env_file.name == "testnet.env"
    assert testnet_guard.REPO_ROOT not in env_file.parents
    assert not env_file.exists()
    for name in testnet_guard.SECRET_ENV_NAMES:
        assert name not in os.environ
    assert testnet_guard.REAL_ENV_FILE == testnet_guard.REPO_ROOT / "secrets" / "testnet.env"


def test_guard_recognises_the_real_secrets_file_by_any_path():
    """Só a função de decisão é exercitada com o caminho real: o arquivo verdadeiro nunca é aberto."""
    real = testnet_guard.REAL_ENV_FILE
    assert testnet_guard._is_real_env_file(real)
    assert testnet_guard._is_real_env_file(str(real))
    assert testnet_guard._is_real_env_file(os.fsencode(real))
    assert testnet_guard._is_real_env_file(str(real.parent / ".." / "secrets" / "testnet.env"))
    assert testnet_guard._is_real_env_file(os.path.relpath(real))
    assert not testnet_guard._is_real_env_file(real.parent / "testnet_addresses.json")
    assert not testnet_guard._is_real_env_file(real.with_name("testnet.env.exemplo"))
    assert not testnet_guard._is_real_env_file(3)  # descritor de arquivo
    assert not testnet_guard._is_real_env_file(None)


def test_guard_hook_blocks_opening_the_protected_file(tmp_path, monkeypatch):
    """O gancho de auditoria é exercitado de ponta a ponta com um arquivo substituto no lugar do real."""
    stand_in = tmp_path / "pasta" / "testnet.env"
    stand_in.parent.mkdir()
    stand_in.write_text("CONTEUDO=sintetico\n", encoding="utf-8")
    link = tmp_path / "atalho.env"
    link.symlink_to(stand_in)
    other = tmp_path / "outro.env"
    other.write_text("x", encoding="utf-8")
    monkeypatch.setattr(testnet_guard, "_REAL_ENV_PATH", os.path.realpath(stand_in))
    start = len(testnet_guard._violations)
    try:
        for attempt in (
            lambda: open(stand_in, encoding="utf-8"),
            lambda: stand_in.read_text(encoding="utf-8"),
            lambda: open(link, "rb"),  # ligação simbólica para o arquivo
            lambda: os.open(stand_in, os.O_RDONLY),
            lambda: open(str(stand_in.parent / ".." / "pasta" / "testnet.env")),
        ):
            with pytest.raises(GuardViolation, match="barrada pelo vigia"):
                attempt()
        assert len(testnet_guard._violations) == start + 5
        assert other.read_text(encoding="utf-8") == "x"  # outros arquivos seguem abrindo
        # a violação não é engolida por "except Exception"
        assert not issubclass(GuardViolation, Exception)
        with pytest.raises(GuardViolation):
            try:
                open(stand_in)
            except Exception:  # noqa: BLE001 - é o ponto do teste
                pytest.fail("GuardViolation não pode ser capturada como Exception")
    finally:
        del testnet_guard._violations[start:]  # violações esperadas: não reprovam o encerramento da fixture


def test_guard_blocks_connections_outside_loopback(fakes):
    start = len(testnet_guard._violations)
    try:
        with pytest.raises(GuardViolation):
            socket.create_connection(("192.0.2.1", 9), timeout=0.2)  # TEST-NET-1: nem o SYN sai
        with pytest.raises(GuardViolation):
            socket.getaddrinfo("exemplo.invalid", 443)  # nem a consulta de DNS sai
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            with pytest.raises(GuardViolation):
                sock.connect(("192.0.2.1", 9))
            with pytest.raises(GuardViolation):
                sock.connect_ex(("203.0.113.5", 80))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
            with pytest.raises(GuardViolation):
                udp.sendto(b"x", ("192.0.2.1", 123))  # SNTP e DNS diretos também são barrados
        assert len(testnet_guard._violations) == start + 5
    finally:
        del testnet_guard._violations[start:]
    # loopback continua valendo: o servidor falso responde, por IPv4 literal
    fake = fakes()
    assert rpc(fake, "eth_chainId")["result"] == hex(HOODI)
    for host in ("127.0.0.1", "127.0.0.53", "::1", "[::1]", "localhost", None, b"127.0.0.1"):
        assert testnet_guard._is_loopback_host(host)
    for host in ("192.168.0.1", "10.0.0.1", "exemplo.org", "0.0.0.0", "8.8.8.8", "::ffff:8.8.8.8", 5):
        assert not testnet_guard._is_loopback_host(host)


def test_guard_fixture_fails_the_test_when_a_violation_was_swallowed():
    """A violação anotada reprova o teste no encerramento, mesmo que o código a tenha engolido."""
    start = len(testnet_guard._violations)
    testnet_guard._violations.append("violação fabricada")
    try:
        with pytest.raises(pytest.fail.Exception, match="violação fabricada"):
            testnet_guard._fail_on_new_violations(start)
        testnet_guard._fail_on_new_violations(start + 1)  # sem violação nova: nada acontece
    finally:
        del testnet_guard._violations[start:]


def test_require_free_node_ports(monkeypatch):
    from irisauth.chain import node as chain_node

    assert testnet_guard.NODE_PORTS == (8545, 8546, 8547, 8548, 8549) and testnet_guard.TEST_NODE_PORT == 8548
    monkeypatch.delenv("IRISAUTH_REQUIRE_NODE", raising=False)
    monkeypatch.setattr(chain_node, "node_modules_available", lambda *a, **k: True)
    probed: list[int] = []

    def all_free(port: int) -> bool:
        probed.append(port)
        return False

    monkeypatch.setattr(testnet_guard, "_port_busy", all_free)
    assert testnet_guard.require_free_node_ports() is None
    assert probed == [8545, 8546, 8547, 8548, 8549]  # todas as cinco, não só a do teste

    monkeypatch.setattr(testnet_guard, "_port_busy", lambda port: port == 8546)
    monkeypatch.setattr(testnet_guard, "_listener_pids", lambda port: "4242")
    reason = testnet_guard.require_free_node_ports()
    assert reason is not None and "8546 (PID 4242)" in reason and "8545 a 8549" in reason
    monkeypatch.setattr(chain_node, "node_modules_available", lambda *a, **k: False)
    assert "npm ci" in testnet_guard.require_free_node_ports()

    # com IRISAUTH_REQUIRE_NODE=1 o pulo vira falha, com o motivo e o PID
    monkeypatch.setenv("IRISAUTH_REQUIRE_NODE", "1")
    with pytest.raises(pytest.fail.Exception, match="npm ci"):
        testnet_guard.require_free_node_ports()
    monkeypatch.setattr(chain_node, "node_modules_available", lambda *a, **k: True)
    with pytest.raises(pytest.fail.Exception, match=r"8546 \(PID 4242\)"):
        testnet_guard.require_free_node_ports()
    monkeypatch.setattr(testnet_guard, "_port_busy", lambda port: False)
    assert testnet_guard.require_free_node_ports() is None


def test_port_probe_sees_a_listening_socket():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        assert testnet_guard._port_busy(port) is True
    assert testnet_guard._port_busy(port) is False
