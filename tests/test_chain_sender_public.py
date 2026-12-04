"""Testes do remetente assinado em rede pública FALSA (Hoodi, chain ID 560048), sem nó Hardhat.

Os testes de ``tests/test_chain_sender.py`` rodam no nó local 31337, onde não há SNTP, idade de
cabeça nem ``k_slot``. Aqui o guarda fala com servidores ``FakeRpc`` em loopback que respondem o
chain ID e os marcos fixados da Hoodi; a carteira é de mnemônico SORTEADO no teste (nunca
abastecida em rede alguma) e nada sai do loopback. Cobre:

- ``Δ_cadeia``, ``d_obs`` e ``k_slot`` no relógio corrigido por um desvio SNTP falso, com
  ``clock_offset_ms`` no ``RECEIPT`` e ``phase_s`` da linha ``SENT`` (gancho ``sent_fields`` do
  cliente da campanha) concordando com eles; sem desvio, nada de ``clock_offset_ms``;
- retransmissão marcada X2 quando o guarda troca o ponto de envio durante a espera (rodízio para
  o ``fallback``), com ``k_slot`` no ``RECEIPT``;
- resposta "already known" no envio: decidida pelo hash local e marcada X2;
- idade da cabeça (``head_max_age_s``): espera um slot e repete; cabeça velha demais é ``HeadStale``
  sem nada assinado;
- corrida da retomada: o recibo aparece depois da primeira consulta (antes da leitura do nonce, ou
  durante o oráculo) e a ação vira ``gravar_recibo`` em vez de anomalia;
- ``annotate`` na retomada: ``decision`` vale no esboço sem bruto; a reprodução do motivo da
  reversão só roda com o bruto real.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from irisauth.chain.client import load_artifact
from irisauth.chain.journal import Journal, SpendLedger, read_journal
from irisauth.chain.networks import FeePolicy
from irisauth.chain.rpcguard import Endpoint, RpcGuard
from irisauth.chain.sender import GasPolicy, HeadStale, SignedSender, TxIntent
from irisauth.chain.wallet import SigningPolicy, Wallet
from irisauth.testnet.session import _CampaignClient
from irisauth.testnet.timing import slot_phase_s
from testnet_fake_rpc import DEFAULT, FakeRpc, FakeRpcError
from testnet_guard import loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

HOODI = 560048
GWEI = 10**9
CEILINGS = {"deploy": 1_500_000, "setOperator": 80_000, "registerTemplate": 150_000, "logVerification": 60_000,
            "revokeTemplate": 60_000, "reissueTemplate": 100_000, "transfer": 30_000}
OFFSET_MS = 6_000.0  # desvio SNTP falso: o relógio corrigido está 6 s à frente do local


# ---------------------------------------------------------------------------- montagem
@pytest.fixture()
def wallet(no_real_secrets):  # noqa: F811 - fixture do vigia
    """Carteira de mnemônico sorteado (arquivo sintético com permissão 600; nunca abastecida)."""
    from eth_account import Account

    Account.enable_unaudited_hdwallet_features()
    _, mnemonic = Account.create_with_mnemonic()
    no_real_secrets.write_text(f"IRISAUTH_TESTNET_MNEMONIC={mnemonic}\n", encoding="utf-8")
    no_real_secrets.chmod(0o600)
    return Wallet.from_env_file(no_real_secrets, chain_id=HOODI)


@pytest.fixture()
def fakes():
    """Três operadores distintos da Hoodi falsa: envio, testemunha e reserva."""
    made = [FakeRpc(HOODI, operator=name) for name in ("OperadoraA", "OperadoraB", "OperadoraC")]
    for fake in made:
        fake.start()
        fake.on("eth_estimateGas", "0x5208")
    try:
        yield SimpleNamespace(send=made[0], witness=made[1], fallback=made[2])
    finally:
        for fake in made:
            fake.stop()


def make_env(tmp_path: Path, fakes, wallet, *, fallback: bool = False, journal: Journal | None = None,
             **kwargs) -> SimpleNamespace:
    for fake in (fakes.send, fakes.witness, fakes.fallback):
        for address in wallet.addresses:
            if fake.account(address)["balance"] == 0:
                fake.set_account(address, balance=10**18)
    endpoints = [Endpoint("op-a", "send", "OperadoraA", fakes.send.url),
                 Endpoint("op-b", "witness", "OperadoraB", fakes.witness.url)]
    if fallback:
        endpoints.append(Endpoint("op-c", "fallback", "OperadoraC", fakes.fallback.url))
    guard = RpcGuard(endpoints, HOODI, allow_send=True, requests_per_second=10_000, request_timeout_s=5,
                     backoff_base_s=0.0, backoff_max_s=0.0)
    guard.verify()
    guard.finalized_agreement()
    journal = journal or Journal(tmp_path / "sessao", tmp_path / "wal", "t-hoodi", secret_check=wallet.secret_check)
    policy = SigningPolicy(chain_id=HOODI, contract=None, allow_deploy=True,
                           funding_recipients=frozenset(wallet.addresses), max_gas_limit=1_500_000,
                           max_fee_per_gas_wei=5 * GWEI, max_fee_per_tx_wei=10**16, max_value_wei=10**17)
    fees = FeePolicy.from_gwei(priority_gwei=1, untimed_priority_gwei=0.3, max_fee_cap_gwei=5, chain_id=HOODI)
    kwargs.setdefault("sleep", lambda seconds: None)
    sender = SignedSender(wallet=wallet, guard=guard, policy=policy, fees=fees, gas=GasPolicy(ceilings=CEILINGS),
                          ledger=SpendLedger(wallet_addresses=wallet.addresses), journal=journal, execute=True,
                          mainnet_check=lambda addresses: None, receipt_poll_ms=kwargs.pop("receipt_poll_ms", 5),
                          **kwargs)
    return SimpleNamespace(sender=sender, guard=guard, journal=journal, wallet=wallet)


def transfer(env, op_id: str) -> TxIntent:
    owner = env.wallet.owner
    return TxIntent(op_id=op_id, operation="transfer", sender=owner, to=owner, data="0x", timed=False)


def rows(journal: Journal, event: str | None = None, op_id: str | None = None) -> list[dict]:
    return [row for row in read_journal(journal.path)
            if (event is None or row["event"] == event) and (op_id is None or row["op_id"] == op_id)]


def mine_at_next_slot(fake: FakeRpc, offset_ms: float):
    """Roteiro de ``eth_sendRawTransaction``: aceita, minera e põe o bloco no próximo limite de slot corrigido."""

    def handler(params):
        tx_hash = fake.process_raw(params[0], mine=False)
        number = fake.mine()
        corrected = time.time() + offset_ms / 1000.0
        fake.add_block({"number": number, "timestamp": (int(corrected // 12) + 1) * 12,
                        "baseFeePerGas": fake.base_fee_wei})
        return tx_hash

    return handler


# ---------------------------------------------------------------------------- Δ_cadeia, d_obs, k_slot e phase_s
def test_chain_timing_uses_the_sntp_corrected_clock_and_agrees_with_phase_s(tmp_path, fakes, wallet):
    env = make_env(tmp_path, fakes, wallet)
    fakes.send.on("eth_sendRawTransaction", mine_at_next_slot(fakes.send, OFFSET_MS))
    executor = SimpleNamespace(offset_ms=OFFSET_MS, slot_seconds=12.0, suspend_ms=12_000.0)
    env.sender.set_clock_offset(lambda: OFFSET_MS)  # o que Executor instala (clock_offset_for_sender)
    client = _CampaignClient(env.guard, env.sender, artifact=load_artifact(compile_if_needed=False), chain_id=HOODI,
                             receipt_timeout_s=30, receipt_poll_ms=5, executor=executor)
    client.sent_extra = {"pause_s": 0.0, "load_1m": 1.5, "heartbeat_ms": 0.25}
    with client.intent(op_id="t:1", timed=False):
        result = client.transfer(wallet.owner, 0)
    assert result.ok

    [sent] = rows(env.journal, "SENT", "t:1")
    [rec] = rows(env.journal, "RECEIPT", "t:1")
    # gancho sent_fields: os mesmos campos que a campanha gravava mexendo em pending.deferred
    assert (sent["pause_s"], sent["load_1m"], sent["heartbeat_ms"]) == (0.0, 1.5, 0.25)
    assert sent["phase_s"] == round(slot_phase_s(sent["t0_wall_ns"], offset_ms=OFFSET_MS), 4)

    block_ts = rec["block_timestamp"]
    t0_ms = sent["t0_wall_ns"] / 1e6
    t0_corrected_s = (t0_ms + OFFSET_MS) / 1000.0
    assert rec["clock_offset_ms"] == OFFSET_MS
    assert rec["chain_delta_ms"] == pytest.approx(block_ts * 1000.0 - (t0_ms + OFFSET_MS), abs=1e-3)
    # d_obs = (observação corrigida) − bloco; a observação é t0 + L_inc (o mesmo desvio dos dois lados)
    assert rec["d_obs_ms"] == pytest.approx(t0_ms + rec["inc_ms"] + OFFSET_MS - block_ts * 1000.0, abs=250)
    # k_slot conta do slot de t0 corrigido, o mesmo de phase_s
    slot_start = t0_corrected_s - sent["phase_s"]
    assert rec["k_slot"] == round((block_ts - slot_start) / 12.0) >= 1
    assert block_ts % 12 == 0 and 0 < rec["chain_delta_ms"] <= 24_000


def test_without_sntp_offset_the_receipt_has_no_clock_offset(tmp_path, fakes, wallet):
    env = make_env(tmp_path, fakes, wallet)
    fakes.send.on("eth_sendRawTransaction", mine_at_next_slot(fakes.send, 0.0))
    env.sender.set_clock_offset(lambda: None)  # SNTP sem medida: sem correção
    result, _ = env.sender.wait(env.sender.submit(env.sender.prepare(transfer(env, "t:2"))), timeout_s=30)
    assert result.ok
    [sent] = rows(env.journal, "SENT", "t:2")
    [rec] = rows(env.journal, "RECEIPT", "t:2")
    assert "clock_offset_ms" not in rec and "phase_s" not in sent
    assert rec["chain_delta_ms"] == pytest.approx(rec["block_timestamp"] * 1000.0 - sent["t0_wall_ns"] / 1e6, abs=1e-3)
    assert rec["k_slot"] >= 1


def test_failing_clock_offset_hook_does_not_stop_the_transaction(tmp_path, fakes, wallet):
    env = make_env(tmp_path, fakes, wallet)
    fakes.send.accept_raw()

    def broken() -> float:
        raise RuntimeError("SNTP quebrado")

    env.sender.set_clock_offset(broken)
    result, _ = env.sender.wait(env.sender.submit(env.sender.prepare(transfer(env, "t:3"))), timeout_s=30)
    assert result.ok and "clock_offset_ms" not in rows(env.journal, "RECEIPT", "t:3")[0]
    with pytest.raises(TypeError):
        env.sender.set_clock_offset(12.5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- X2
def test_rotation_of_the_send_endpoint_during_wait_rebroadcasts_and_marks_x2(tmp_path, fakes, wallet):
    fakes.send.accept_raw(mine=False)  # o ponto original recebe e nunca minera
    fakes.fallback.accept_raw(mine=True)
    rotated: list[str] = []

    def sleep(_seconds: float) -> None:
        if pending_box and not rotated:
            rotated.append(env.guard.rotate("teste: ponto de envio em quarentena"))

    pending_box: list = []
    env = make_env(tmp_path, fakes, wallet, fallback=True, sleep=sleep)
    pending = env.sender.submit(env.sender.prepare(transfer(env, "x2:1")))
    pending_box.append(pending)
    result, _ = env.sender.wait(pending, timeout_s=30)

    assert rotated == ["op-c"] and result.ok and result.tx_hash == pending.tx_hashes[0]
    [rec] = rows(env.journal, "RECEIPT", "x2:1")
    assert "X2" in rec["marks"] and isinstance(rec["k_slot"], int)
    assert [row["reason"] for row in rows(env.journal, "REBROADCAST", "x2:1")] == ["troca de ponto de envio"]
    sent = rows(env.journal, "SENT", "x2:1")
    assert [row["attempt"] for row in sent] == [1, 2]
    assert sent[0]["endpoint"] == fakes.send.url.split("://")[1]
    assert sent[1]["endpoint"] == fakes.fallback.url.split("://")[1] and sent[1]["reason"] == "retransmissão"
    for fake in (fakes.send, fakes.fallback):  # o mesmo bruto, cada envio logo depois de eth_chainId no mesmo ponto
        methods = fake.methods()
        sends = [i for i, name in enumerate(methods) if name == "eth_sendRawTransaction"]
        assert len(sends) == 1 and methods[sends[0] - 1] == "eth_chainId"
    assert fakes.witness.count("eth_sendRawTransaction") == 0


def test_already_known_answer_is_decided_by_the_local_hash_and_marked_x2(tmp_path, fakes, wallet):
    env = make_env(tmp_path, fakes, wallet)

    def known(params):
        fakes.send.process_raw(params[0])  # o nó guarda e minera, mas responde "already known"
        raise FakeRpcError(-32000, "already known")

    fakes.send.on("eth_sendRawTransaction", known)
    result, _ = env.sender.wait(env.sender.submit(env.sender.prepare(transfer(env, "x2:2"))), timeout_s=30)
    assert result.ok and fakes.send.count("eth_sendRawTransaction") == 1
    [sent] = rows(env.journal, "SENT", "x2:2")
    [rec] = rows(env.journal, "RECEIPT", "x2:2")
    assert sent["rpc_error"] == "RpcResponseError" and "X2" in rec["marks"] and not rows(env.journal, "SEND_ERROR")


# ---------------------------------------------------------------------------- idade da cabeça
def _stale_latest(fake: FakeRpc, age_s: float, *, times: int | None):
    calls = {"n": 0}

    def handler(params):
        if not params or params[0] != "latest":
            return DEFAULT
        if times is not None and calls["n"] >= times:
            return DEFAULT
        calls["n"] += 1
        header = fake.header("latest")
        header["timestamp"] = hex(int(time.time() - age_s))
        return header

    return handler, calls


def test_head_older_than_the_limit_waits_a_slot_and_retries(tmp_path, fakes, wallet):
    waits: list[float] = []
    env = make_env(tmp_path, fakes, wallet, sleep=waits.append, head_max_waits=3)
    assert env.sender.head_max_age_s == 60.0  # padrão de rede pública
    handler, calls = _stale_latest(fakes.send, 120.0, times=2)
    fakes.send.on("eth_getBlockByNumber", handler)
    prepared = env.sender.prepare(transfer(env, "h:1"))
    assert not prepared.dry_run and calls["n"] == 2 and waits == [12.0, 12.0]


def test_head_still_stale_after_the_waits_is_head_stale_and_signs_nothing(tmp_path, fakes, wallet):
    waits: list[float] = []
    env = make_env(tmp_path, fakes, wallet, sleep=waits.append, head_max_waits=2)
    handler, calls = _stale_latest(fakes.send, 120.0, times=None)
    fakes.send.on("eth_getBlockByNumber", handler)
    with pytest.raises(HeadStale):
        env.sender.prepare(transfer(env, "h:2"))
    assert calls["n"] == 3 and waits == [12.0, 12.0]
    assert not rows(env.journal, "SIGNED") and fakes.send.count("eth_sendRawTransaction") == 0
    assert env.sender.ledger.totals()["fees_reserved_wei"] == 0


def test_head_age_check_can_be_disabled(tmp_path, fakes, wallet):
    env = make_env(tmp_path, fakes, wallet, head_max_age_s=None)
    handler, calls = _stale_latest(fakes.send, 3_600.0, times=None)
    fakes.send.on("eth_getBlockByNumber", handler)
    assert not env.sender.prepare(transfer(env, "h:3")).dry_run and calls["n"] == 1


# ---------------------------------------------------------------------------- corrida da retomada
def _null_receipt_once(fake: FakeRpc) -> None:
    fake.on("eth_getTransactionReceipt", None, times=1)


def test_reconcile_requeries_the_receipt_before_a_nonce_consumed_anomaly(tmp_path, fakes, wallet):
    env = make_env(tmp_path, fakes, wallet)
    fakes.send.accept_raw(mine=True)
    pending = env.sender.submit(env.sender.prepare(transfer(env, "rc:1")))  # minerada; queda antes do RECEIPT
    resumed = make_env(tmp_path, fakes, wallet, journal=env.journal)

    _null_receipt_once(fakes.send)  # a primeira consulta não vê a inclusão; o nonce já está consumido
    report = resumed.sender.reconcile(execute=False)
    assert report["anomalies"] == []
    assert [(a["op_id"], a["action"]) for a in report["actions"]] == [("rc:1", "gravar_recibo")]

    _null_receipt_once(fakes.send)
    calls: list[str] = []

    def annotate(receipt, item):
        calls.append(item.op_id)
        return {"decision": True}

    done = resumed.sender.reconcile(execute=True, annotate=annotate)
    assert done["anomalies"] == [] and calls == ["rc:1"]
    [rec] = rows(env.journal, "RECEIPT", "rc:1")
    assert rec["tx_hash"] == pending.tx_hash and rec["marks"] == ["X9"] and rec["decision"] is True
    assert not env.journal.open_ops()


def test_reconcile_requeries_the_receipt_before_an_oracle_positive_anomaly(tmp_path, fakes, wallet):
    env = make_env(tmp_path, fakes, wallet)
    fakes.send.accept_raw(mine=False)
    env.sender.submit(env.sender.prepare(transfer(env, "rc:2")))  # pendente: sem recibo, nonce livre
    resumed = make_env(tmp_path, fakes, wallet, journal=env.journal)

    def oracle(record):
        fakes.send.mine()  # a transação entra em bloco entre a leitura do nonce e o oráculo
        return True

    report = resumed.sender.reconcile(execute=False, oracle=oracle)
    assert report["anomalies"] == []
    assert [(a["op_id"], a["action"]) for a in report["actions"]] == [("rc:2", "gravar_recibo")]
    done = resumed.sender.reconcile(execute=True, oracle=oracle)
    assert done["anomalies"] == [] and rows(env.journal, "RECEIPT", "rc:2")[0]["resumed"] is True


def test_reconcile_still_reports_a_real_nonce_consumed_anomaly(tmp_path, fakes, wallet):
    env = make_env(tmp_path, fakes, wallet)
    prepared = env.sender.prepare(transfer(env, "rc:3"))  # assinada, nunca enviada
    fakes.send.set_account(wallet.owner, balance=10**18, nonce=prepared.nonce + 1)  # nonce usado por fora
    fakes.witness.set_account(wallet.owner, balance=10**18, nonce=prepared.nonce + 1)
    report = env.sender.reconcile(execute=False)
    assert [item["kind"] for item in report["anomalies"]] == ["nonce_consumido"]
    assert fakes.send.count("eth_getTransactionReceipt") == 2  # a primeira consulta e a de confirmação


# ---------------------------------------------------------------------------- annotate na retomada
def test_resumed_receipt_annotation_on_the_stub_never_replays_a_revert(tmp_path, fakes, wallet):
    env = make_env(tmp_path, fakes, wallet)
    hashes = {}
    for op_id, status in (("an:ok", 1), ("an:rev", 0), ("an:rev-bruto", 0)):
        fakes.send.accept_raw(status=status, gas_used=21_000)
        hashes[op_id] = env.sender.submit(env.sender.prepare(transfer(env, op_id))).tx_hash
    # queda depois de promover (bruto fora da área de pendentes), antes do RECEIPT, em duas delas
    for op_id in ("an:ok", "an:rev"):
        receipt = env.guard.call("eth_getTransactionReceipt", [hashes[op_id]])
        header = env.guard.call("eth_getBlockByNumber", [receipt["blockNumber"], False])
        env.journal.promote(hashes[op_id], receipt, header)
        assert env.journal.wal_get(hashes[op_id]) is None
    calls: list[tuple[str, str, bool]] = []

    def annotate(receipt, item):
        calls.append((item.op_id, item.data, bool(item.raws)))
        return {"decision": True} if item.op_id == "an:ok" else {"revert_reason": "Simulado"}

    resumed = make_env(tmp_path, fakes, wallet, journal=env.journal)
    resumed.sender.reconcile(execute=True, annotate=annotate)
    receipts = {row["op_id"]: row for row in rows(env.journal, "RECEIPT")}
    assert receipts["an:ok"]["decision"] is True  # o evento decide mesmo sem o bruto
    assert "revert_reason" not in receipts["an:rev"]  # esboço com calldata 0x: nada de motivo inventado
    assert receipts["an:rev-bruto"]["revert_reason"] == "Simulado"  # bruto real: a reprodução roda
    assert [c[0] for c in calls] == ["an:ok", "an:rev-bruto"] and calls[1][2] is True
    assert all(row["marks"] == ["X9"] and row["resumed"] is True for row in receipts.values())
