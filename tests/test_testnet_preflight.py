"""Testes do pré-voo e do invariante de saldo (``irisauth.testnet.preflight``, U7), contra a rede pública falsa.

Cada conferência do pré-voo falha quando deve (chain ID, marco, ``finalized`` divergente, distância
até ``finalized``, cabeças, regras, taxa base, contrato, nonce à frente do diário, operação em
aberto, carga) e as transitórias são repetidas dentro da tolerância. Invariante de saldo (A16):
reposição externa gera ``EXTERNAL_IN`` e não recusa; queda sem taxa correspondente no diário recusa
com código 2; queda explicada por recibo do diário passa; pasta de resultados nova não zera o
histórico (a âncora fica em ``deployments/``); no modo chave própria, queda na dona é só aviso.
Trava A15 pelo nonce: conta do mnemônico à frente do diário para; a dona em modo chave própria
ressincroniza (``OWNER_EXTERNAL_USE``) sem operação aberta e para com operação aberta.

A rede falsa e o cenário vêm de ``tests/test_testnet_cli.py``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from irisauth.chain.journal import Journal, read_journal
from irisauth.testnet import ops
from irisauth.testnet.ops import open_context
from irisauth.testnet.preflight import (
    BalanceInvariantRefusal,
    PreflightFailed,
    PreflightTransient,
    check_balance_invariant,
    interval_flows,
    read_anchors,
    run_preflight,
)
from test_testnet_cli import ETH, GWEI, HOODI, Scenario
from testnet_guard import loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")


@pytest.fixture()
def scenario(tmp_path, monkeypatch, no_real_secrets):  # noqa: F811 - fixture do vigia
    made = Scenario(tmp_path, monkeypatch, no_real_secrets)
    made.prepared()
    try:
        yield made
    finally:
        made.close()


def context(scenario: Scenario, **kwargs):
    kwargs.setdefault("mainnet_guards", None)
    return open_context(scenario.cfg(), "hoodi", out=lambda text: None, **kwargs)


def names(report) -> dict[str, object]:
    return {check.name: check for check in report.checks}


def anchor_file(scenario: Scenario) -> Path:
    return scenario.root / "area" / "deployments" / "hoodi.anchor.jsonl"


def deploy(scenario: Scenario) -> None:
    code, out, err = scenario.execute("deploy", "--confirm-owner", scenario.wallet.owner)
    assert code == 0, (out, err)


# ---------------------------------------------------------------------------- conferências
def test_clean_preflight_passes_and_records_the_first_balance_observation(scenario):
    with context(scenario) as ctx:
        report = run_preflight(ctx)
    assert report.ok, report.summary_lines()
    assert {"rede", "finalidade", "atraso_finalidade", "cabecas", "regras", "taxas", "slots", "contrato", "nonces",
            "pendencias", "protocolo", "carga", "invariante"} <= set(names(report))
    lines = read_anchors(anchor_file(scenario))
    assert len(lines) == 1 and lines[0]["status"] == "primeira"
    assert lines[0]["accounts"][0] == scenario.wallet.owner  # modo mnemônico: a dona está em S
    assert lines[0]["confirmed_by"] == "ethpandaops"  # saldo conferido no segundo operador, no mesmo bloco
    assert scenario.net.sent() == 0


def _wrong_finalized(scenario):
    send = scenario.net.send

    def handler(params):
        header = send.header(params[0])
        if params[0] == "finalized" and header is not None:
            header["hash"] = "0x" + "ee" * 32
        return header

    scenario.net.witness.on("eth_getBlockByNumber", handler)


def _lagging_witness(scenario):
    send = scenario.net.send

    def handler(params):
        if params[0] == "latest":
            return send.header(hex(int(send.header("latest")["number"], 16) - 10))
        return send.header(params[0])

    scenario.net.witness.on("eth_getBlockByNumber", handler)


def _old_head(scenario):
    send = scenario.net.send
    head = int(send.header("latest")["number"], 16)
    send.add_block({"number": head, "timestamp": int(time.time()) - 600})


FAILURES = {
    "chain_id": (lambda s: s.net.send.set_chain_id(1), "rede", False),
    "marco": (lambda s: s.net.send.add_block({"number": 3_900_000, "hash": "0x" + "ab" * 32}), "rede", False),
    "finalized_divergente": (_wrong_finalized, "finalidade", False),
    "distancia_finalized": (lambda s: s.net.send.set_finalized(int(s.net.send.header("latest")["number"], 16) - 200),
                            "atraso_finalidade", True),
    "cabecas_distantes": (_lagging_witness, "cabecas", True),
    "cabeca_velha": (_old_head, "cabecas", True),
    "regras": (lambda s: setattr(s.net.send, "rules", "amsterdam"), "regras", False),
    "taxa_base": (lambda s: setattr(s.net.send, "base_fee_wei", 10 * GWEI), "taxas", True),
    "nonce_a_frente": (lambda s: s.net.send.set_account(s.wallet.operators[0], nonce=5), "nonces", False),
}


@pytest.mark.parametrize("case", sorted(FAILURES))
def test_each_check_fails_when_it_should(scenario, case):
    mutate, check_name, transient = FAILURES[case]
    mutate(scenario)
    with context(scenario) as ctx:
        report = run_preflight(ctx)
        assert not report.ok
        failed = names(report)[check_name]
        assert not failed.ok and failed.transient is transient, report.summary_lines()
        assert report.refused_attempts and report.refused_attempts[-1]["reasons"]
        error = PreflightTransient if transient else PreflightFailed
        with pytest.raises(error) as caught:
            run_preflight(ctx, raise_on_failure=True, invariant=False)
    assert caught.value.exit_code == (75 if transient else 2)
    assert not anchor_file(scenario).exists()  # pré-voo recusado não grava observação de saldo
    assert scenario.net.sent() == 0


def test_contract_checks_after_deployment(scenario):
    deploy(scenario)
    net = scenario.net
    with context(scenario) as ctx:
        assert run_preflight(ctx).ok
        net.owner_override = scenario.wallet.operators[1]
        assert "owner()" in names(run_preflight(ctx))["contrato"].message
        net.owner_override = None
        removed = scenario.wallet.operators[2]
        net.operators.discard(removed)
        assert removed in names(run_preflight(ctx))["contrato"].message
        net.operators.add(removed)
        net.send.set_account(net.contract, code="0xfe")
        assert "artefato fixado" in names(run_preflight(ctx))["contrato"].message


def test_open_operation_fails_or_is_reported(scenario):
    cfg = scenario.cfg()
    journal = Journal.open_session(cfg.network_dir("hoodi"), cfg.wal_dir("hoodi"), "teste-aberta",
                                   secret_check=lambda text: False)
    journal.append("SIGNED", "x:1", operation="logVerification", sender=scenario.wallet.operators[0], nonce=0,
                   tx_hash="0x" + "aa" * 32, to=None, value_wei=0, gas_limit=50_000, max_fee_per_gas_wei=GWEI,
                   max_priority_fee_per_gas_wei=GWEI, chain_id=HOODI)
    journal.close()
    with context(scenario) as ctx:
        check = names(run_preflight(ctx, invariant=False))["pendencias"]
        assert not check.ok and "reconcile" in check.message
        check = names(run_preflight(ctx, invariant=False, open_ops="report"))["pendencias"]
        assert check.ok and check.warning


def test_machine_load_is_transient(scenario):
    with context(scenario) as ctx:
        check = names(run_preflight(ctx, max_load=-1.0, invariant=False))["carga"]
    assert not check.ok and check.transient


def test_transient_conditions_are_retried_within_the_tolerance(scenario):
    scenario.net.send.base_fee_wei = 10 * GWEI
    clock = {"t": 0.0}
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock["t"] += seconds
        scenario.net.send.base_fee_wei = GWEI  # a taxa base cai durante a espera

    with context(scenario) as ctx:
        report = run_preflight(ctx, tolerance_s=60, retry_interval_s=12, sleep=sleep, clock=lambda: clock["t"])
    assert report.ok and report.attempts == 2 and sleeps == [12]
    assert len(report.refused_attempts) == 1 and "taxas" in report.refused_attempts[0]["reasons"][0]


def test_transient_beyond_tolerance_is_counted_and_refused(scenario):
    scenario.net.send.base_fee_wei = 10 * GWEI
    clock = {"t": 0.0}

    def sleep(seconds):
        clock["t"] += seconds

    with context(scenario) as ctx, pytest.raises(PreflightTransient) as caught:
        run_preflight(ctx, tolerance_s=30, retry_interval_s=12, sleep=sleep, clock=lambda: clock["t"],
                      raise_on_failure=True)
    report = caught.value.report
    assert report.attempts == 4 and len(report.refused_attempts) == 4


# ---------------------------------------------------------------------------- invariante de saldo (A16)
def test_external_refill_is_external_in_and_does_not_refuse(scenario):
    with context(scenario) as ctx:
        assert run_preflight(ctx).ok
    holder = scenario.wallet.holders[0]
    scenario.net.send.set_account(holder, balance=ETH // 10)  # torneira ou depósito do autor
    cfg = scenario.cfg()
    with context(scenario) as ctx:
        ctx.journal = Journal.open_session(cfg.network_dir("hoodi"), cfg.wal_dir("hoodi"), "teste-entrada",
                                           secret_check=lambda text: False)
        report = run_preflight(ctx)
        entries = ctx.journal.entries()
    assert report.ok
    check = names(report)["invariante"]
    assert check.warning and "EXTERNAL_IN" in check.message
    assert report.invariant["delta_wei"] == ETH // 10
    assert [e for e in entries if e["event"] == "EXTERNAL_IN"][0]["delta_wei"] == ETH // 10
    assert [line["status"] for line in read_anchors(anchor_file(scenario))] == ["primeira", "entrada_externa"]


def test_unexplained_drop_is_refused_with_code_2_and_stays_refused(scenario):
    with context(scenario) as ctx:
        assert run_preflight(ctx).ok
    scenario.net.send.set_account(scenario.wallet.owner, balance=ETH // 2)  # meio ETH some sem recibo no diário
    for _ in range(2):
        with context(scenario) as ctx, pytest.raises(PreflightFailed) as caught:
            run_preflight(ctx, raise_on_failure=True)
        assert caught.value.exit_code == 2 and "invariante" in str(caught.value)
    statuses = [line["status"] for line in read_anchors(anchor_file(scenario))]
    assert statuses == ["primeira", "recusa", "recusa"]  # a recusa não vira base


def test_drop_explained_by_journal_fees_passes(scenario):
    with context(scenario) as ctx:
        assert run_preflight(ctx).ok
    code, out, err = scenario.execute("smoke-send")  # a dona paga as taxas (e grava outra observação)
    assert code == 0, (out, err)
    owner_now = scenario.net.send.account(scenario.wallet.owner)["balance"]
    assert owner_now < ETH
    with context(scenario) as ctx:
        report = run_preflight(ctx)
    assert report.ok and names(report)["invariante"].message.startswith("soma")
    lines = read_anchors(anchor_file(scenario))
    assert [line["status"] for line in lines] == ["primeira", "ok", "ok"]
    assert lines[1]["delta_wei"] == 0  # observação do --execute depois de... nada: a fumaça veio depois dela
    flows = interval_flows(
        [e for p in (scenario.root / "area" / "results" / "hoodi" / "sessoes").glob("*/journal.jsonl")
         for e in read_journal(p)],
        accounts=lines[0]["accounts"], owner=scenario.wallet.owner, after_block=lines[1]["block"],
        upto_block=lines[2]["block"])
    assert flows["fees_wei"] == ETH - owner_now and flows["receipts"] == 2


def test_new_results_folder_does_not_reset_the_history(scenario, tmp_path):
    with context(scenario) as ctx:
        assert run_preflight(ctx).ok
    scenario.net.send.set_account(scenario.wallet.operators[0], balance=0)
    scenario.net.send.set_account(scenario.wallet.owner, balance=ETH - 10**16)
    fresh = tmp_path / "resultados_novos" / "hoodi"
    fresh.mkdir(parents=True)
    with context(scenario, network_dir=fresh) as ctx:
        report = run_preflight(ctx)
    assert not names(report)["invariante"].ok
    with context(scenario, network_dir=fresh) as ctx, pytest.raises(BalanceInvariantRefusal) as caught:
        check_balance_invariant(anchor_file=ctx.anchor_path, network="hoodi", wallet=ctx.wallet, guard=ctx.guard,
                                entries=[], record=False)
    assert caught.value.exit_code == 2


def test_own_key_owner_drop_is_only_a_warning(tmp_path, monkeypatch, no_real_secrets):  # noqa: F811
    made = Scenario(tmp_path, monkeypatch, no_real_secrets, own_key=True)
    try:
        made.prepared()
        public = made.wallet.public()
        assert public.owner_source == "private_key"
        with open_context(made.cfg(), "hoodi", wallet=public, out=lambda t: None) as ctx:
            first = run_preflight(ctx)
            assert first.ok and public.owner not in first.invariant["accounts"]
            made.net.send.set_account(public.owner, balance=ETH // 4)  # o autor usou a conta por fora
            report = run_preflight(ctx)
        check = names(report)["invariante"]
        assert report.ok and check.warning and "só aviso" in check.message
    finally:
        made.close()


# ---------------------------------------------------------------------------- nonce (A15)
def test_mnemonic_account_with_nonce_ahead_stops_execute(scenario):
    deploy(scenario)
    scenario.net.send.set_account(scenario.wallet.operators[0], nonce=3)
    code, _out, err = scenario.execute("fund", "--stage", "d0")
    assert code == 2 and "nonces" in err
    assert scenario.net.sent() == 5  # só a implantação e os quatro setOperator


def test_own_key_owner_resyncs_without_open_ops_and_stops_with_one(tmp_path, monkeypatch, no_real_secrets):  # noqa: F811
    made = Scenario(tmp_path, monkeypatch, no_real_secrets, own_key=True)
    try:
        made.prepared()
        monkeypatch.setattr(ops, "_terminal_confirm", lambda text: True)
        made.ok("wallet", "--network", "hoodi", "--read-secrets", "--write-addresses")
        owner = made.wallet.owner
        made.net.send.set_account(owner, balance=ETH, nonce=3)  # três transações do autor por fora
        code, out, err = made.execute("smoke-send")
        assert code == 0, (out, err)
        journal = made.root / "area" / "results" / "hoodi" / "sessoes" / "d0-smoke-send" / "journal.jsonl"
        events = read_journal(journal)
        used = [e for e in events if e["event"] == "OWNER_EXTERNAL_USE"]
        assert used and used[0]["chain_nonce"] == 3 and used[0]["journal_nonce"] == 0
        assert [e["nonce"] for e in events if e["event"] == "SIGNED"] == [3, 4]
        # agora uma operação da dona fica em aberto e a conta volta a ser usada por fora: parada
        cfg = made.cfg()
        side = Journal.open_session(cfg.network_dir("hoodi"), cfg.wal_dir("hoodi"), "teste-aberta",
                                    secret_check=lambda text: False)
        side.append("SIGNED", "x:dona", operation="transfer", sender=owner, nonce=5, tx_hash="0x" + "cd" * 32,
                    to=owner, value_wei=0, gas_limit=30_000, max_fee_per_gas_wei=GWEI,
                    max_priority_fee_per_gas_wei=GWEI, chain_id=HOODI)
        side.close()
        account = made.net.send.account(owner)
        made.net.send.set_account(owner, balance=account["balance"], nonce=account["nonce"] + 2)
        code, _out, err = made.execute("deploy", "--confirm-owner", owner)
        assert code == 2 and ("x:dona" in err or "dona" in err), err
        assert made.net.sent() == 2
    finally:
        made.close()


def test_preflight_report_is_serializable_and_hides_url_secrets(scenario):
    from irisauth.chain.rpcguard import Endpoint

    net = scenario.net
    endpoints = [Endpoint("publicnode", "send", "Allnodes", f"{net.send.url}/v3/segredo-da-url"),
                 Endpoint("ethpandaops", "witness", "ethPandaOps", f"{net.witness.url}/chave/segredo-da-url"),
                 Endpoint("tenderly", "fallback", "Tenderly", net.fallback.url)]
    with context(scenario, endpoints=endpoints) as ctx:
        report = run_preflight(ctx)
    assert report.ok, report.summary_lines()
    text = json.dumps(report.to_dict()) + "\n".join(report.summary_lines())
    assert "segredo-da-url" not in text and "/v3/" not in text
    assert "segredo-da-url" not in anchor_file(scenario).read_text(encoding="utf-8")
