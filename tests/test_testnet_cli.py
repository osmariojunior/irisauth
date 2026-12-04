"""Testes da linha de comando ``python -m irisauth.testnet`` (U7), contra uma rede pública FALSA em loopback.

A rede falsa (:class:`PublicNet`) são três instâncias de ``FakeRpc`` do chain ID 560048 (``send``,
``witness`` e ``fallback``, operadores distintos, com os marcos fixados da Hoodi) que compartilham
o estado do ponto de envio (contas, blocos, recibos), mais duas instâncias do chain ID 1 para a sonda
de mainnet. O ponto de envio imita o contrato no que o executor consulta (``owner()``,
``isOperator``, código implantado igual ao artefato fixado) e responde ``eth_estimateGas``. A
configuração é ``configs/testnet.yaml`` com os caminhos numa pasta temporária (área de ensaio), só a
rede ``hoodi``, os pontos apontando para os servidores falsos e uma campanha pequena. Os segredos são
sorteados no teste e gravados num arquivo sintético (``IRISAUTH_TESTNET_ENV_FILE``); nenhum teste lê
``secrets/`` nem sai do loopback.

Este arquivo também é o apoio dos outros testes da U7 (``from test_testnet_cli import Scenario``).

Cobre: todos os subcomandos da seção 2.6 registrados; ``--execute`` sem ``--confirm-chain-id`` (ou com
outro chain ID) sai com 2; ``--confirm-chain-id`` sem ``--execute`` sai com 2; comandos de envio
delegados sem ``--execute`` recusam; sem ``--execute`` nada é enviado (contado nos servidores) e o
comando funciona sem segredos; ``--execute`` sem ``PROTOCOLO.json``, com YAML editado depois do
``freeze`` ou em área de ensaio sem ``--scratch-area`` é recusado; antes do registro de implantação só
``smoke-send`` e ``deploy`` passam; subcomando de módulo inexistente sai com erro claro; o módulo
delegado recebe ``cfg``, ``frozen`` e a saída; trava de arquivo; ``STOP``.
"""
from __future__ import annotations

import contextlib
import importlib.machinery
import io
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml
from eth_account import Account
from eth_account.hdaccount import Language, generate_mnemonic
from eth_account.typed_transactions import TypedTransaction
from eth_utils import keccak, to_checksum_address
from hexbytes import HexBytes
from web3.utils.address import get_create_address

from irisauth.chain import wallet as W
from irisauth.testnet import cli, ops
from testnet_fake_rpc import FakeRpc, FakeRpcError
from testnet_guard import REPO_ROOT, loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

Account.enable_unaudited_hdwallet_features()

HOODI = 560048
GWEI = 10**9
ETH = 10**18
SUBCOMMANDS_26 = (
    "wallet", "secrets-scan", "pin-artifact", "plan", "freeze", "preflight", "dry-run", "smoke-send", "deploy", "fund",
    "smoke", "gas-variants", "session", "finalize", "status", "verify-evidence", "backup", "reconcile", "unstick",
    "local-control", "report", "extras", "e2e", "sweep",
)
_SEL_OWNER = "0x" + keccak(text="owner()").hex()[:8]
_SEL_IS_OPERATOR = "0x" + keccak(text="isOperator(address)").hex()[:8]
_SEL_SET_OPERATOR = "0x" + keccak(text="setOperator(address,bool)").hex()[:8]
_SEL_TEMPLATE_USED = "0x" + keccak(text="templateHashUsed(bytes32)").hex()[:8]


def _word(value: int | str | bool) -> str:
    if isinstance(value, bool):
        return "0x" + f"{int(value):064x}"
    if isinstance(value, str):
        return "0x" + "00" * 12 + value[2:].lower()
    return "0x" + f"{value:064x}"


def pinned_document() -> dict:
    """O artefato vivo do contrato (só leitura) no formato que o executor lê do artefato fixado."""
    path = REPO_ROOT / "blockchain" / "artifacts" / "contracts" / "IrisRegistry.sol" / "IrisRegistry.json"
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------- rede falsa
class PublicNet:
    """Três operadores falsos da Hoodi com estado compartilhado e duas sondas de mainnet."""

    def __init__(self, chain_id: int = HOODI) -> None:
        self.chain_id = chain_id
        self.send = FakeRpc(chain_id, operator="Allnodes")
        self.witness = FakeRpc(chain_id, operator="ethPandaOps")
        self.fallback = FakeRpc(chain_id, operator="Tenderly")
        self.mainnet = [FakeRpc(1, checkpoints={}, operator="SondaA"), FakeRpc(1, checkpoints={}, operator="SondaB")]
        self.contract: str | None = None
        self.owner: str | None = None
        self.owner_override: str | None = None
        self.operators: set[str] = set()
        self.deployed_code = pinned_document()["deployedBytecode"]
        self.estimates = {"deploy": 800_000, "call": 50_000, "transfer": 21_000}
        self.estimate_error: FakeRpcError | None = None
        for fake in (self.send, self.fallback):
            fake.on("eth_sendRawTransaction", self._raw)
        self.send.on("eth_estimateGas", self._estimate)
        self.send.on("eth_call", self._call)
        for fake in (self.witness, self.fallback):
            for method in ("eth_getBalance", "eth_getTransactionCount", "eth_getCode", "eth_getTransactionReceipt",
                           "eth_getTransactionByHash", "eth_blockNumber", "eth_getBlockByNumber"):
                fake.on(method, self._delegate(method))
            fake.on("eth_call", self._call)
            fake.on("eth_estimateGas", self._estimate)

    # ------------------------------------------------------------------ ciclo de vida
    def start(self) -> "PublicNet":
        for fake in self.all:
            fake.start()
        return self

    def stop(self) -> None:
        for fake in self.all:
            fake.stop()

    @property
    def all(self) -> list[FakeRpc]:
        return [self.send, self.witness, self.fallback, *self.mainnet]

    def sent(self) -> int:
        return sum(fake.count("eth_sendRawTransaction") for fake in (self.send, self.witness, self.fallback))

    # ------------------------------------------------------------------ roteiros
    def _delegate(self, method: str):
        def handler(params):
            with self.send._lock:  # noqa: SLF001 - estado compartilhado do operador simulado
                return self.send._builtin(method, list(params))  # noqa: SLF001
        return handler

    def _raw(self, params):
        raw = bytes(HexBytes(params[0]))
        tx = TypedTransaction.from_bytes(HexBytes(raw)).as_dict()
        sender = Account.recover_transaction(raw)
        to = tx.get("to")
        data = "0x" + bytes(tx["data"]).hex()
        created = None
        if not to:
            created = get_create_address(sender, int(tx["nonce"]))
            if self.send.account(created)["code"] in ("0x", ""):
                self.send.set_account(created, code=self.deployed_code)
        tx_hash = self.send.process_raw(params[0])
        if created is not None:
            self.contract, self.owner = to_checksum_address(created), sender
        elif self.contract and to_checksum_address(bytes(to)) == self.contract and data.startswith(_SEL_SET_OPERATOR):
            target = to_checksum_address("0x" + data[10 + 24: 10 + 64])
            if int(data[10 + 64: 10 + 128], 16):
                self.operators.add(target)
            else:
                self.operators.discard(target)
        return tx_hash

    def _estimate(self, params):
        if self.estimate_error is not None:
            raise self.estimate_error
        call = params[0]
        if not call.get("to"):
            return hex(self.estimates["deploy"])
        if self.contract and to_checksum_address(call["to"]) == self.contract:
            return hex(self.estimates["call"])
        data = call.get("data") or "0x"
        return hex(self.estimates["transfer"] + 16 * max(0, (len(data) - 2) // 2))

    def _call(self, params):
        data = str(params[0].get("data") or "0x")
        if data.startswith(_SEL_OWNER):
            return _word(self.owner_override or self.owner or "0x" + "00" * 20)
        if data.startswith(_SEL_IS_OPERATOR):
            target = to_checksum_address("0x" + data[10 + 24: 10 + 64])
            return _word(target in self.operators)
        if data.startswith(_SEL_TEMPLATE_USED):
            return _word(False)
        raise FakeRpcError(-32601, "eth_call sem roteiro no teste")


# ---------------------------------------------------------------------------- cenário
def scenario_config_doc(tmp_root: Path, net: PublicNet) -> dict:
    """YAML da área de ensaio (só a rede hoodi, pontos falsos, campanha pequena)."""
    doc = yaml.safe_load((REPO_ROOT / "configs" / "testnet.yaml").read_text(encoding="utf-8"))
    area = tmp_root / "area"
    for key in ("results", "wal", "deployments", "pinned"):
        doc["paths"][key] = str(area / key)
    doc["paths"]["public_addresses"] = "sintetico/testnet_addresses.json"
    doc["paths"]["secrets_env"] = "sintetico/testnet.env"
    doc["mainnet_probe_urls"] = [fake.url for fake in net.mainnet]
    doc["rpc"].update(requests_per_second=2000, burst_requests_per_second=2000, request_timeout_s=10,
                      quarantine_s=1, backoff={"base_s": 0.01, "factor": 2.0, "max_s": 0.05, "attempts": 2})
    hoodi = doc["networks"]["hoodi"]
    hoodi["endpoints"] = [
        {"name": "publicnode", "role": "send", "operator": "Allnodes", "url": net.send.url},
        {"name": "ethpandaops", "role": "witness", "operator": "ethPandaOps", "url": net.witness.url},
        {"name": "tenderly", "role": "fallback", "operator": "Tenderly", "url": net.fallback.url},
    ]
    del doc["networks"]["sepolia"]
    doc["campaign"].update(users_per_session=2, warmup_users=1, session_times_utc=["12:00"], session_days=2,
                           spare_sessions=1)
    doc["campaign"]["gas_variants"] = {"samples": 1}
    return doc





class Scenario:
    """Raiz temporária (``IRISAUTH_ROOT``), rede falsa, segredos sintéticos e a linha de comando em processo."""

    __test__ = False

    def __init__(self, tmp_path: Path, monkeypatch, env_file: Path, *, own_key: bool = False,
                 rpc_url_key: str | None = None) -> None:
        self.root = tmp_path / "raiz"
        self.root.mkdir()
        (self.root / "blockchain").symlink_to(REPO_ROOT / "blockchain")  # só leitura do artefato
        monkeypatch.setenv("IRISAUTH_ROOT", str(self.root))
        monkeypatch.delenv("IRISAUTH_CODE_ID", raising=False)
        self.monkeypatch = monkeypatch
        self.net = PublicNet().start()
        self.mnemonic = generate_mnemonic(12, Language.ENGLISH)
        self.owner_key = ("0x" + os.urandom(32).hex()) if own_key else ""
        self.url_key = rpc_url_key
        rpc_url = f"{self.net.send.url}/v3/{rpc_url_key}" if rpc_url_key else ""
        self.env_file = env_file
        env_file.parent.mkdir(parents=True, exist_ok=True)
        env_file.write_text(
            f"# sintético\n{W.MNEMONIC_VAR}={self.mnemonic}\n{W.OWNER_KEY_VAR}={self.owner_key}\n{W.RPC_URL_VAR}={rpc_url}\n",
            encoding="utf-8")
        os.chmod(env_file, 0o600)
        self.doc = scenario_config_doc(self.root, self.net)
        if rpc_url_key:
            self.doc["private_rpc_network"] = "hoodi"
        self.config = self.root / "testnet_u7.yaml"
        self.write_config()
        self.wallet = W.Wallet.from_env_file(chain_id=HOODI)
        addresses = self.root / "sintetico" / "testnet_addresses.json"
        addresses.parent.mkdir(parents=True, exist_ok=True)
        # o arquivo público começa com a i=0 do mnemônico (como hoje); no modo chave própria ele é regravado
        mnemonic_wallet = self.wallet
        if own_key:
            path = self.root / "env_i0"
            path.write_text(f"{W.MNEMONIC_VAR}={self.mnemonic}\n{W.OWNER_KEY_VAR}=\n{W.RPC_URL_VAR}=\n", encoding="utf-8")
            os.chmod(path, 0o600)
            monkeypatch.setenv("IRISAUTH_TESTNET_ENV_FILE", str(path))
            mnemonic_wallet = W.Wallet.from_env_file(chain_id=HOODI)
            monkeypatch.setenv("IRISAUTH_TESTNET_ENV_FILE", str(env_file))
            path.unlink()
        addresses.write_text(json.dumps(mnemonic_wallet.public().describe(), indent=2) + "\n", encoding="utf-8")
        self.addresses_file = addresses
        self.net.send.set_account(self.wallet.owner, balance=1 * ETH)

    def write_config(self) -> None:
        self.config.write_text(yaml.safe_dump(self.doc, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def cfg(self):
        from irisauth.testnet.config import load_config

        return load_config(self.config, root=self.root)

    def run(self, *argv: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(["--config", str(self.config), *argv])
        return code, stdout.getvalue(), stderr.getvalue()

    def ok(self, *argv: str) -> str:
        code, out, err = self.run(*argv)
        assert code == 0, f"{argv}: código {code}\n{out}\n{err}"
        return out

    def prepared(self, *, freeze: bool = True) -> "Scenario":
        """``pin-artifact``, ``plan`` e (opcional) ``freeze`` na área de ensaio."""
        self.ok("pin-artifact")
        self.ok("plan", "--network", "hoodi")
        if freeze:
            self.ok("freeze")
        return self

    def execute(self, command: str, *extra: str) -> tuple[int, str, str]:
        return self.run(command, "--network", "hoodi", *extra, "--execute", "--confirm-chain-id", str(HOODI),
                        "--scratch-area")

    def close(self) -> None:
        self.net.stop()


@pytest.fixture()
def scenario(tmp_path, monkeypatch, no_real_secrets):  # noqa: F811 - fixture do vigia
    made = Scenario(tmp_path, monkeypatch, no_real_secrets)
    try:
        yield made
    finally:
        made.close()


# ---------------------------------------------------------------------------- registro dos subcomandos
def test_help_lists_every_subcommand_of_section_2_6():
    parser = cli.build_parser()
    choices = next(a for a in parser._actions if isinstance(a, __import__("argparse")._SubParsersAction)).choices  # noqa: SLF001
    assert set(SUBCOMMANDS_26) <= set(choices)
    for name, (module, unit) in cli.DELEGATED.items():
        assert name in choices and module.startswith("irisauth.testnet.") and unit.startswith("U")
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout), pytest.raises(SystemExit) as done:
        cli.main(["--help"])
    assert done.value.code == 0
    for name in SUBCOMMANDS_26:
        assert name in stdout.getvalue()


def test_global_options_work_before_and_after_the_subcommand(scenario):
    code_a, out_a, _ = scenario.run("pin-artifact")
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code_b = cli.main(["pin-artifact", "--config", str(scenario.config)])
    assert code_a == code_b == 0
    assert out_a.splitlines()[0].startswith("ÁREA DE ENSAIO: ")
    assert "já fixado" in stdout.getvalue()


# ---------------------------------------------------------------------------- portão de envio
@pytest.mark.parametrize("command,extra", [
    ("smoke-send", []), ("deploy", ["--confirm-owner", "0x" + "11" * 20]), ("fund", ["--stage", "d0"]),
    ("sweep", []), ("smoke", []), ("gas-variants", []), ("session", ["--index", "0"]), ("unstick", []),
    ("reconcile", []), ("extras", ["--block", "burst"]),
])
def test_execute_without_confirm_chain_id_exits_2(scenario, command, extra):
    scenario.prepared()
    code, out, err = scenario.run(command, "--network", "hoodi", *extra, "--execute", "--scratch-area")
    assert code == 2, (out, err)
    assert "--confirm-chain-id" in err
    assert scenario.net.sent() == 0


def test_wrong_or_unrequested_confirm_chain_id_exits_2(scenario):
    scenario.prepared()
    code, _out, err = scenario.run("smoke-send", "--network", "hoodi", "--execute", "--confirm-chain-id", "11155111",
                                   "--scratch-area")
    assert code == 2 and "diferente do chain ID" in err
    code, _out, err = scenario.run("fund", "--network", "hoodi", "--confirm-chain-id", str(HOODI))
    assert code == 2 and "sem --execute" in err
    assert scenario.net.sent() == 0


@pytest.mark.parametrize("command,extra", [("smoke", []), ("gas-variants", []), ("session", ["--index", "0"]),
                                           ("unstick", ["--burn-open"]), ("extras", ["--block", "tip-arms"])])
def test_delegated_send_commands_refuse_without_execute(scenario, command, extra):
    code, _out, err = scenario.run(command, "--network", "hoodi", *extra)
    assert code == 2 and "exige --execute" in err


def test_without_execute_nothing_is_sent_and_no_secret_is_needed(scenario):
    scenario.env_file.unlink()  # sem arquivo de segredos: o ensaio só usa o arquivo público
    scenario.prepared(freeze=False)
    out = scenario.ok("dry-run", "--network", "hoodi")
    assert out.splitlines()[0].startswith("ÁREA DE ENSAIO: ")
    assert "transações enviadas: 0" in out
    group_lines = [line for line in out.splitlines() if line.strip().split(" ")[0] in ("no", "tabela", "teto", "plano")]
    assert group_lines, out
    for command, extra in (("smoke-send", []), ("deploy", ["--confirm-owner", scenario.wallet.owner]),
                           ("preflight", []), ("wallet", [])):
        code, out, err = scenario.run(command, "--network", "hoodi", *extra)
        assert code == 0, (command, out, err)
    code, _out, err = scenario.run("fund", "--network", "hoodi")
    assert code == 2 and "registro de implantação" in err  # antes do deploy nem o ensaio do fund faz sentido
    assert scenario.net.sent() == 0
    assert not (scenario.root / "area" / "wal").exists() or not any((scenario.root / "area" / "wal").rglob("*.json"))


def test_execute_requires_the_frozen_protocol(scenario):
    scenario.prepared(freeze=False)
    code, _out, err = scenario.execute("smoke-send")
    assert code == 2 and "PROTOCOLO.json" in err
    assert scenario.net.sent() == 0


def test_execute_in_scratch_area_requires_scratch_flag(scenario):
    scenario.prepared()
    code, _out, err = scenario.run("smoke-send", "--network", "hoodi", "--execute", "--confirm-chain-id", str(HOODI))
    assert code == 2 and "--scratch-area" in err
    assert scenario.net.sent() == 0


def test_yaml_edited_after_freeze_is_refused(scenario):
    scenario.prepared()
    scenario.doc["networks"]["hoodi"]["fees"]["priority_gwei"] = 0.9
    scenario.write_config()
    code, _out, err = scenario.execute("smoke-send")
    assert code == 2 and "configSha256" in err
    assert scenario.net.sent() == 0


def test_only_smoke_send_and_deploy_before_the_deployment_record(scenario):
    scenario.prepared()
    for command, extra in (("fund", ["--stage", "d0"]), ("sweep", []), ("smoke", []), ("reconcile", [])):
        code, _out, err = scenario.execute(command, *extra)
        assert code == 2 and "registro de implantação" in err, (command, err)
    code, out, err = scenario.execute("smoke-send")
    assert code == 0, (out, err)
    assert scenario.net.sent() == 2  # um envio por ponto de envio (send e fallback)
    code, out, err = scenario.execute("deploy", "--confirm-owner", scenario.wallet.owner)
    assert code == 0, (out, err)
    assert (scenario.root / "area" / "deployments" / "hoodi.json").is_file()


def test_deploy_requires_the_effective_owner(scenario):
    scenario.prepared()
    code, _out, err = scenario.execute("deploy")
    assert code == 2 and "--confirm-owner" in err
    code, _out, err = scenario.execute("deploy", "--confirm-owner", scenario.wallet.operators[0])
    assert code == 2 and "diferente da dona efetiva" in err
    assert scenario.net.sent() == 0


def test_lock_held_by_another_execution_is_refused(scenario):
    scenario.prepared()
    lock = ops.NetworkLock(scenario.root / "area" / "wal" / "hoodi" / "lock.pid").acquire()
    try:
        code, _out, err = scenario.execute("smoke-send")
    finally:
        lock.release()
    assert code == 2 and "trava" in err
    assert scenario.net.sent() == 0


def test_stop_file_stops_before_the_next_transaction(scenario):
    scenario.prepared()
    stop = scenario.root / "area" / "results" / "hoodi" / "STOP"
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text("parar\n", encoding="utf-8")
    code, _out, err = scenario.execute("smoke-send")
    assert code == 4 and "STOP" in err
    assert scenario.net.sent() == 0
    journal = scenario.root / "area" / "results" / "hoodi" / "sessoes" / "d0-smoke-send" / "journal.jsonl"
    events = [json.loads(line)["event"] for line in journal.read_text(encoding="utf-8").splitlines()]
    assert "STOP" in events and events[-1] == "SESSION_END"


# ---------------------------------------------------------------------------- subcomandos delegados
def test_missing_module_gives_a_clear_error(scenario, monkeypatch):
    monkeypatch.setitem(cli.DELEGATED, "status", ("irisauth.testnet._modulo_que_nao_existe", "U8"))
    code, _out, err = scenario.run("status", "--network", "hoodi")
    assert code == 1 and "unidade U8" in err and "ainda não existe" in err


def test_delegated_module_receives_cfg_frozen_and_output(scenario, monkeypatch):
    scenario.prepared()
    seen: dict[str, Any] = {}
    module = types.ModuleType("modulo_falso_u8")
    module.__spec__ = importlib.machinery.ModuleSpec("modulo_falso_u8", None)

    def command(args):
        seen.update(command=args.command, cfg=args.cfg, frozen=args.frozen, out=args.out_fn)
        args.out_fn("saída do módulo")
        return 4

    module.command = command
    monkeypatch.setitem(sys.modules, "modulo_falso_u8", module)
    monkeypatch.setitem(cli.DELEGATED, "session", ("modulo_falso_u8", "U8"))
    # sem registro de implantação, session --execute é recusada antes de chegar ao módulo
    code, _out, err = scenario.execute("session", "--index", "0")
    assert code == 2 and not seen
    record = scenario.root / "area" / "deployments" / "hoodi.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"address": "0x" + "22" * 20, "owner": scenario.wallet.owner}), encoding="utf-8")
    code, _out, err = scenario.execute("session", "--index", "0")
    assert code == 2 and "ADENDO" in err and not seen  # session exige o adendo da rede
    monkeypatch.setitem(cli.DELEGATED, "status", ("modulo_falso_u8", "U8"))
    code, out, _err = scenario.run("status", "--network", "hoodi")
    assert code == 4 and "saída do módulo" in out
    assert seen["command"] == "status" and seen["frozen"] is None and seen["cfg"].scratch_area


def test_report_is_delegated_to_the_report_module(scenario):
    code, out, err = scenario.run("report", "--networks", "hoodi", "--results", str(scenario.root / "area" / "results"),
                                  "--no-figures", "--out", str(scenario.root / "relatorio"))
    assert code in (0, 1), (out, err)  # sem diários o relatório avisa e sai com 1; o importante é ter chegado lá
    assert "nenhum ambiente pedido tem diário" in err or "relatório gravado" in out


def test_library_messages_never_reach_the_output(scenario, monkeypatch):
    class Boom(Exception):
        pass

    def explode(*_args, **_kwargs):
        raise Boom(f"falha em {scenario.net.send.url}/v3/chave-secreta-de-teste")

    monkeypatch.setattr(ops, "pin_artifact", explode)
    code, out, err = scenario.run("pin-artifact")
    assert code == 1
    assert "chave-secreta-de-teste" not in out + err and scenario.net.send.url not in out + err
    assert "Boom" in err
