"""Cada trava de gasto (A1 a A19, seção 4.5) barra SOZINHA, de ponta a ponta pela linha de comando (U7).

Cada teste parte do cenário permissivo de ``tests/test_testnet_cli.py`` (rede pública falsa que
responde o chain ID e os marcos da Hoodi, protocolo congelado, área de ensaio, segredos sorteados),
troca UMA condição e confere que o comando recusa com o código previsto e que NENHUM
``eth_sendRawTransaction`` chegou a qualquer ponto. O cenário sem troca passa (é o controle).

Travas cobertas aqui: nó com chain ID 1 (A3) ou de outra rede, marco errado e nó que muda de chain ID
entre o pré-voo e o envio (A5); chain ID fora da lista no YAML (A2); conta pública do Hardhat em rede
pública (A4); método de envio pelo caminho de leitura (A6); destino desconhecido e valor em chamada de
contrato (A7); taxa base acima do teto (A8); teto de taxas acumulado (A9); teto do código acima do YAML
(A10); estimativa acima do teto da operação (A11); simulação que reverte (A12); dona digitada errada
(A13); conta com uso, ou uso desconhecido, em mainnet sem a flag (A14); nonce à frente do diário (A15);
queda de saldo não explicada (A16); dona do contrato diferente da carteira (A17); falha ao gravar o
diário antes do envio (A18); YAML diferente do congelado, adendo com chave proibida, adendo (ou
``ADENDO.sha256``) apagado depois de criado e registro de implantação alterado depois do adendo (A19). A1 é
conferida no bruto que saiu: tipo 2 com o ``chainId`` da Hoodi.
"""
from __future__ import annotations

import json
import os

import pytest
from eth_account.typed_transactions import TypedTransaction
from hexbytes import HexBytes

from irisauth.chain import journal as J
from irisauth.chain import wallet as W
from irisauth.chain.networks import SafetyRefusal
from irisauth.testnet import ops
from irisauth.testnet.protocol import freeze_network
from test_testnet_cli import ETH, GWEI, HOODI, Scenario
from testnet_fake_rpc import FakeRpcError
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


def refused(scenario: Scenario, code: int, *argv: str, contains: str | None = None) -> str:
    result, out, err = scenario.execute(*argv)
    assert result == code, (result, out, err)
    assert scenario.net.sent() == 0, "nada pode chegar a eth_sendRawTransaction"
    if contains is not None:
        assert contains in err, err
    return err


def deploy(scenario: Scenario) -> int:
    code, out, err = scenario.execute("deploy", "--confirm-owner", scenario.wallet.owner)
    assert code == 0, (out, err)
    return scenario.net.sent()


# ---------------------------------------------------------------------------- controle e A1
def test_control_scenario_sends_and_every_raw_is_type2_with_the_campaign_chain_id(scenario):
    code, out, err = scenario.execute("smoke-send")
    assert code == 0, (out, err)
    assert scenario.net.sent() == 2
    raw_file = scenario.root / "area" / "results" / "hoodi" / "sessoes" / "d0-smoke-send" / "raw" / "txs.jsonl"
    raws = [json.loads(line)["raw"] for line in raw_file.read_text(encoding="utf-8").splitlines()]
    assert len(raws) == 2
    for raw in raws:
        data = bytes(HexBytes(raw))
        assert data[0] == 0x02  # A1: tipo 2 (EIP-1559) ...
        assert TypedTransaction.from_bytes(HexBytes(data)).as_dict()["chainId"] == HOODI  # ... com chainId assinado


# ---------------------------------------------------------------------------- rede (A2, A3, A5)
def test_a3_node_answering_mainnet_chain_id(scenario):
    scenario.net.send.set_chain_id(1)
    refused(scenario, 2, "smoke-send", contains="MAINNET")


def test_a5_node_of_another_allowed_network(scenario):
    scenario.net.send.set_chain_id(11155111)
    refused(scenario, 2, "smoke-send", contains="11155111")


def test_a5_wrong_checkpoint(scenario):
    scenario.net.send.add_block({"number": 3_900_000, "hash": "0x" + "ab" * 32})
    refused(scenario, 2, "smoke-send", contains="marco")


def test_a5_node_switching_chain_between_preflight_and_send(scenario):
    net = scenario.net
    original = net._estimate  # noqa: SLF001 - roteiro do próprio teste

    def switch(params):
        net.send.set_chain_id(1)  # o nó troca de rede depois das conferências e antes do envio
        return original(params)

    net.send.on("eth_estimateGas", switch)
    refused(scenario, 2, "smoke-send")
    assert net.send.methods()[-1] != "eth_sendRawTransaction"


def test_a2_chain_id_outside_the_list_in_the_yaml(scenario):
    scenario.doc["networks"]["hoodi"]["chain_id"] = 1337
    scenario.write_config()
    refused(scenario, 2, "smoke-send")


# ---------------------------------------------------------------------------- carteira (A4, A6, A7)
def test_a4_public_hardhat_accounts_on_a_public_network(scenario):
    scenario.env_file.write_text(f"{W.MNEMONIC_VAR}={W.HARDHAT_MNEMONIC}\n{W.OWNER_KEY_VAR}=\n{W.RPC_URL_VAR}=\n",
                                 encoding="utf-8")
    os.chmod(scenario.env_file, 0o600)
    refused(scenario, 2, "smoke-send")
    with pytest.raises(W.WalletError):
        W.Wallet.for_local_dev(chain_id=HOODI)


def test_a6_send_methods_do_not_exist_on_the_read_path(scenario):
    with ops.open_context(scenario.cfg(), "hoodi", out=lambda t: None) as ctx:
        for method in ("eth_sendTransaction", "eth_sendRawTransaction", "eth_accounts", "eth_sign",
                       "personal_sign"):
            with pytest.raises(SafetyRefusal):
                ctx.guard.call(method, [])
        with pytest.raises(SafetyRefusal):
            ctx.guard.send_raw(b"\x02")  # guarda de ensaio
    assert scenario.net.sent() == 0


def test_a7_unknown_destination_and_value_in_a_contract_call(scenario):
    wallet = scenario.wallet
    contract = "0x" + "12" * 20
    policy = W.SigningPolicy(chain_id=HOODI, contract=contract, allow_deploy=False,
                             funding_recipients=frozenset(wallet.addresses), max_gas_limit=100_000,
                             max_fee_per_gas_wei=5 * GWEI, max_fee_per_tx_wei=10**16, max_value_wei=10**17)
    common = dict(gas=50_000, nonce=0, max_fee_per_gas_wei=2 * GWEI, max_priority_fee_per_gas_wei=GWEI, policy=policy)
    with pytest.raises(SafetyRefusal):
        wallet.sign(wallet.owner, to="0x" + "34" * 20, data="0x", value_wei=1, **common)
    with pytest.raises(SafetyRefusal):
        wallet.sign(wallet.operators[0], to=W.to_checksum_address(contract), data="0x12345678", value_wei=1, **common)


# ---------------------------------------------------------------------------- taxas e gasto (A8 a A12)
def test_a8_base_fee_above_the_fee_cap(scenario):
    scenario.net.send.base_fee_wei = 10 * GWEI
    refused(scenario, 75, "smoke-send", contains="taxa")


def test_a9_accumulated_fee_cap(tmp_path, monkeypatch, no_real_secrets):  # noqa: F811
    made = Scenario(tmp_path, monkeypatch, no_real_secrets)
    try:
        made.doc["networks"]["hoodi"]["caps"].update(max_total_fee_eth=0.0075, max_tx_fee_eth=0.0075)  # 1,5 M × 5 gwei
        made.write_config()
        made.prepared()
        cfg = made.cfg()
        side = J.Journal.open_session(cfg.network_dir("hoodi"), cfg.wal_dir("hoodi"), "historico",
                                      secret_check=lambda text: False)
        owner = made.wallet.owner
        side.append("SIGNED", "historico:1", operation="deploy", sender=owner, nonce=0, tx_hash="0x" + "ab" * 32,
                    to=None, value_wei=0, gas_limit=1_500_000, max_fee_per_gas_wei=5 * GWEI,
                    max_priority_fee_per_gas_wei=GWEI, chain_id=HOODI)
        side.append("RECEIPT", "historico:1", tx_hash="0x" + "ab" * 32, status=1, gas_used=1_500_000,
                    effective_gas_price_wei=5 * GWEI, block_number=1, block_hash="0x" + "cd" * 32)
        side.close()
        made.net.send.set_account(owner, balance=ETH, nonce=1)
        refused(made, 2, "smoke-send", contains="teto")
    finally:
        made.close()


def test_a10_yaml_above_the_code_hard_cap(scenario):
    scenario.doc["networks"]["hoodi"]["fees"]["max_fee_cap_gwei"] = 25.0
    scenario.write_config()
    refused(scenario, 2, "smoke-send", contains="teto")


def test_a11_estimate_above_the_operation_ceiling(scenario):
    scenario.net.estimates["transfer"] = 40_000  # × 1,05 = 42.000 > 30.000 (teto de transfer)
    refused(scenario, 2, "smoke-send", contains="A11")


def test_a12_simulation_that_reverts(scenario):
    scenario.net.estimate_error = FakeRpcError(3, "execution reverted", "0x")
    code, out, err = scenario.execute("deploy", "--confirm-owner", scenario.wallet.owner)
    assert code != 0, (out, err)
    assert scenario.net.sent() == 0
    assert "ContractRevert" in err


# ---------------------------------------------------------------------------- intenção humana e mainnet (A13, A14)
def test_a13_mistyped_owner(scenario):
    refused(scenario, 2, "deploy", "--confirm-owner", scenario.wallet.holders[0], contains="dona efetiva")


def test_a14_account_used_on_mainnet_needs_the_flag(scenario):
    scenario.net.mainnet[1].set_account(scenario.wallet.operators[2], balance=1)
    refused(scenario, 3, "smoke-send", contains="mainnet")
    code, out, err = scenario.run("smoke-send", "--network", "hoodi", "--allow-mainnet-history", "--execute",
                                  "--confirm-chain-id", str(HOODI), "--scratch-area")
    assert code == 0, (out, err)


def test_a14_unknown_mainnet_usage_needs_the_flag(scenario):
    for fake in scenario.net.mainnet:
        fake.stop()
    refused(scenario, 3, "smoke-send", contains="desconhecido")
    code, out, err = scenario.execute("smoke-send", "--allow-mainnet-unknown")
    assert code == 0, (out, err)


# ---------------------------------------------------------------------------- nonce, saldo e contrato (A15 a A17)
def test_a15_nonce_ahead_of_the_journal(scenario):
    scenario.net.send.set_account(scenario.wallet.owner, balance=ETH, nonce=2)
    refused(scenario, 2, "smoke-send", contains="A15")


def test_a16_unexplained_balance_drop(scenario):
    assert scenario.ok("preflight", "--network", "hoodi")
    scenario.net.send.set_account(scenario.wallet.holders[1], balance=0)
    scenario.net.send.set_account(scenario.wallet.owner, balance=ETH // 2)
    refused(scenario, 2, "smoke-send", contains="invariante")


def test_a17_contract_owner_differs_from_the_wallet(scenario):
    before = deploy(scenario)
    scenario.net.owner_override = scenario.wallet.operators[0]
    code, out, err = scenario.execute("fund", "--stage", "d0")
    assert code == 2 and "owner()" in err, (out, err)
    assert scenario.net.sent() == before


# ---------------------------------------------------------------------------- diário e configuração (A18, A19)
def test_a18_journal_failure_stops_before_sending(scenario, monkeypatch):
    original = J.Journal.append

    def broken(self, event, op_id=None, **data):
        if event == "SIGNED":
            raise J.JournalError("disco cheio (simulado)")
        return original(self, event, op_id, **data)

    monkeypatch.setattr(J.Journal, "append", broken)
    refused(scenario, 1, "smoke-send", contains="disco cheio")
    wal = scenario.root / "area" / "wal" / "hoodi" / "wal"
    assert not wal.exists() or not any(wal.iterdir())  # o bruto assinado não fica para trás


def test_a19_yaml_different_from_the_frozen_one(scenario):
    scenario.doc["campaign"]["read_samples"] = 31
    scenario.write_config()
    refused(scenario, 2, "smoke-send", contains="configSha256")


def test_a19_addendum_with_a_forbidden_key(scenario):
    cfg = scenario.cfg()
    result = freeze_network(cfg, "hoodi", overrides={"gas.limit_source": "ceiling"},
                            justifications={"gas.limit_source": "teste"}, use_measured_gas=False)
    document = json.loads(result.path.read_text(encoding="utf-8"))
    document["overrides"]["rpc.requests_per_second"] = 1000
    document["justifications"]["rpc.requests_per_second"] = "chave fora da lista fechada"
    result.path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    from irisauth.testnet.config import canonical_json, sha256_file

    digest = sha256_file(result.path)
    result.path.with_name("ADENDO.sha256").write_text(f"{digest}  ADENDO.json\n", encoding="utf-8")
    with open(result.path.with_name("congelamento.jsonl"), "a", encoding="utf-8") as handle:
        handle.write(canonical_json({"event": "ADDENDUM", "file": "ADENDO.json", "sha256": digest}) + "\n")
    refused(scenario, 2, "smoke-send", contains="rpc.requests_per_second")


def _deployed_and_frozen(scenario: Scenario) -> tuple[int, object]:
    """Implanta (degrau 0) e grava o adendo com ``record.deploymentSha256``; devolve (envios, resultado)."""
    before = deploy(scenario)
    result = freeze_network(scenario.cfg(), "hoodi", overrides={"gas.limit_source": "ceiling"},
                            justifications={"gas.limit_source": "teste da trava A19"}, use_measured_gas=False)
    assert result.document["record"].get("deploymentSha256")
    return before, result


@pytest.mark.parametrize("deleted", ["ADENDO.json", "ADENDO.sha256"])
def test_a19_addendum_deleted_after_creation(scenario, deleted):
    # fund não exige adendo: sem a trava, rodaria com o YAML puro
    before, result = _deployed_and_frozen(scenario)
    result.path.with_name(deleted).unlink()
    code, out, err = scenario.execute("fund", "--stage", "d0")
    assert code == 2 and "ausente" in err, (out, err)
    assert scenario.net.sent() == before


def test_a19_deployment_record_changed_after_the_addendum(scenario):
    before, _result = _deployed_and_frozen(scenario)
    record = scenario.cfg().path("deployments") / "hoodi.json"
    record.write_bytes(record.read_bytes() + b"\n")
    code, out, err = scenario.execute("smoke-send")
    assert code == 2 and "deploymentSha256" in err, (out, err)
    assert scenario.net.sent() == before
