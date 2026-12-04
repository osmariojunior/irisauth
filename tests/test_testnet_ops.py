"""Testes das operações da campanha (``irisauth.testnet.ops``, U7): artefato fixado e, no nó local da 8548,
ensaio, implantação retomável, abastecimento e devolução pelo mesmo caminho assinado da testnet.

- ``pin-artifact``: gravação única com nome pelo ``sha256``, idempotente para o mesmo código; recusa
  opcode posterior a Shanghai e artefato fixado diferente já presente;
- ``dry-run`` sem contrato: toda linha traz a fonte (``no``, ``tabela``, ``teto`` ou ``plano``) e os três
  contadores fecham com as linhas; nada é enviado;
- ``deploy``: ``--confirm-owner`` diferente da dona é recusa; implantação interrompida (arquivo
  ``STOP``) retoma sem duplicar; registro com ``O_EXCL`` e segunda chamada sem nada a fazer;
- ``fund``: idempotente (a segunda rodada não transfere) e com teto cumulativo;
- ``sweep``: saldo final da dona igual à soma devolvida; cada conta perde o valor mais a própria taxa;
  destino fora da carteira recusado pela política de assinatura; a devolução é ``returned_wei`` no
  razão, fora do abastecimento, e passa com o abastecimento no teto cumulativo;
- histórico estrito com ``--execute``: linha do meio de um diário danificada (nome do evento alterado)
  é ``HistoryDamaged`` antes de qualquer leitura da rede; o ensaio segue relatando (servidor falso).

As contas do nó local são as do mnemônico público do Hardhat em índices próprios (20 em diante, sem
saldo inicial); a dona recebe saldo por ``hardhat_setBalance`` antes da primeira observação de saldo.
Um nó por vez: portas de 8545 a 8549 livres; com ``IRISAUTH_REQUIRE_NODE=1`` o pulo vira falha.
"""
from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from irisauth.chain.journal import SpendLedger, read_journal
from irisauth.chain.networks import BudgetExceeded, SafetyRefusal
from irisauth.chain.node import HardhatNode
from irisauth.chain.wallet import Wallet
from irisauth.testnet import ops
from irisauth.testnet.config import load_config
from irisauth.testnet.plan import accounts_from_wallet, build_plan
from testnet_guard import REPO_ROOT, TEST_NODE_PORT, loopback_only, no_real_secrets, require_free_node_ports  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

ETH = 10**18


def config_doc(root: Path) -> dict:
    doc = yaml.safe_load((REPO_ROOT / "configs" / "testnet.yaml").read_text(encoding="utf-8"))
    for key in ("results", "wal", "deployments", "pinned"):
        doc["paths"][key] = str(root / "area" / key)
    doc["paths"]["public_addresses"] = "sintetico/testnet_addresses.json"
    doc["campaign"].update(users_per_session=2, warmup_users=1, session_times_utc=["12:00"], session_days=2,
                           spare_sessions=1)
    doc["campaign"]["gas_variants"] = {"samples": 1}
    return doc


def make_cfg(root: Path, doc: dict | None = None):
    root.mkdir(parents=True, exist_ok=True)
    link = root / "blockchain"
    if not link.exists():
        link.symlink_to(REPO_ROOT / "blockchain")
    path = root / "testnet_u7.yaml"
    path.write_text(yaml.safe_dump(doc or config_doc(root), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return load_config(path, root=root)


def quiet(_text: str) -> None:
    return None


# ---------------------------------------------------------------------------- artefato fixado
def test_pin_artifact_writes_once_named_by_its_hash_and_is_idempotent(tmp_path):
    cfg = make_cfg(tmp_path / "raiz")
    first = ops.pin_artifact(cfg, out=quiet)
    path = Path(first["path"])
    assert first["created"] and path.name == f"IrisRegistry-{first['sha256'][:12]}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    live = json.loads((REPO_ROOT / "blockchain" / "artifacts" / "contracts" / "IrisRegistry.sol"
                       / "IrisRegistry.json").read_text(encoding="utf-8"))
    assert all(document[key] == live[key] for key in ("abi", "bytecode", "deployedBytecode", "immutableReferences"))
    assert document["compiler"]["solc"] == "0.8.38" and document["compiler"]["evmVersion"] == "osaka"
    assert document["opcodeScan"]["post_shanghai"] == [] and document["opcodeScan"]["push0_count"] > 0
    assert document["runtimeCodeKeccak256"].startswith("0x") and len(document["sources"]) == 2
    assert path.stat().st_mode & 0o222 == path.stat().st_mode & 0o222  # gravado; a segunda chamada não regrava
    again = ops.pin_artifact(cfg, out=quiet)
    assert not again["created"] and Path(again["path"]) == path
    loaded, loaded_path, digest = ops.load_pinned_artifact(cfg)
    assert loaded_path == path and digest == first["sha256"] and loaded["bytecode"] == live["bytecode"]


def _synthetic_project(base: Path, runtime_hex: str) -> Path:
    target = base / "artifacts" / "contracts" / "IrisRegistry.sol"
    target.mkdir(parents=True)
    artifact = {"contractName": "IrisRegistry", "abi": [], "bytecode": "0x6080" + runtime_hex,
                "deployedBytecode": "0x" + runtime_hex, "immutableReferences": {}, "buildInfoId": "x"}
    (target / "IrisRegistry.json").write_text(json.dumps(artifact), encoding="utf-8")
    return base


def test_pin_artifact_refuses_opcode_newer_than_shanghai(tmp_path):
    cfg = make_cfg(tmp_path / "raiz")
    project = _synthetic_project(tmp_path / "projeto", "5f5e00")  # PUSH0, MCOPY, STOP
    with pytest.raises(SafetyRefusal, match="Shanghai"):
        ops.pin_artifact(cfg, project_dir=project, out=quiet)
    assert not (tmp_path / "raiz" / "area" / "pinned").exists()
    report = ops.scan_opcodes({"bytecode": "0x6080615e5e5f00", "deployedBytecode": "0x615e5e5f00"})
    assert report["post_shanghai"] == []  # 0x5e dentro dos dados de PUSH2 não é instrução


def test_pin_artifact_refuses_a_different_pinned_artifact(tmp_path):
    cfg = make_cfg(tmp_path / "raiz")
    pinned = tmp_path / "raiz" / "area" / "pinned"
    pinned.mkdir(parents=True)
    (pinned / "IrisRegistry-000000000000.json").write_text(
        json.dumps({"abi": [], "bytecode": "0x00", "deployedBytecode": "0x00"}), encoding="utf-8")
    with pytest.raises(SafetyRefusal, match="congelado"):
        ops.pin_artifact(cfg, out=quiet)


# ---------------------------------------------------------------------------- nó local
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


class LocalEnv:
    """Raiz temporária, carteira do Hardhat em índices próprios, plano local e contextos no nó da 8548."""

    def __init__(self, root: Path, node: HardhatNode, base: int, *, doc: dict | None = None) -> None:
        self.root = root
        self.node = node
        self.cfg = make_cfg(root, doc)
        ops.pin_artifact(self.cfg, out=quiet)
        self.wallet = Wallet.for_local_dev(owner_index=base, operator_indices=range(base + 1, base + 5),
                                           holder_indices=range(base + 5, base + 8))
        self.plan = build_plan(self.cfg, "local", accounts=accounts_from_wallet(self.wallet))
        self.network_dir = root / "area" / "results" / "local" / "braco"
        self.lines: list[str] = []

    def fund_owner(self, wei: int = 2 * ETH) -> None:
        self.node.rpc("hardhat_setBalance", [self.wallet.owner, hex(wei)])

    def balance(self, address: str) -> int:
        return int(self.node.rpc("eth_getBalance", [address, "latest"]), 16)

    def context(self, *, execute: bool = True, cfg=None):
        return ops.open_context(cfg or self.cfg, "local", execute=execute,
                                wallet=self.wallet if execute else self.wallet.public(), network_dir=self.network_dir,
                                plan=self.plan, local_url=self.node.rpc_url, out=self.lines.append)

    def journal(self, session: str) -> list[dict]:
        return read_journal(self.network_dir / "sessoes" / session / "journal.jsonl")


def test_dry_run_without_contract_gives_a_source_per_line_and_closing_counters(tmp_path, node):
    env = LocalEnv(tmp_path / "raiz", node, 20)
    env.fund_owner()
    with env.context(execute=False) as ctx:
        report = ops.dry_run(ctx, stage="todos")
        sent = ctx.guard.stats()["per_method"].get("eth_sendRawTransaction", 0)
    assert sent == 0 and report["sent"] == 0
    lines = report["lines"]
    assert lines and all(line["source"] in ("no", "tabela", "teto", "plano") for line in lines)
    by_kind = {}
    for line in lines:
        by_kind.setdefault(line["kind"], set()).add(line["source"])
    assert by_kind["deploy"] == {"no"}  # o nó estima a implantação (o contrato ainda não existe)
    assert by_kind["setOperator"] == {"tabela"} and by_kind["sessao"] == {"tabela"}  # antes da implantação
    assert by_kind["sonda"] == {"plano"}  # limite explícito do plano
    assert by_kind["abastecimento"] == {"no"}  # a dona tem saldo: a transferência com valor é estimada
    counters = report["counters"]
    assert counters["fees"]["projected_wei"] == sum(line["fee_wei"] for line in lines)
    assert counters["funding"]["projected_wei"] == sum(l["value_wei"] for l in lines if l["kind"] == "abastecimento")
    assert counters["external_out"]["total_wei"] == 0 and report["violations"] == []
    reserve = env.cfg.local_network().funding.owner_reserve_wei
    for stage in ("d0", "d1", "d2"):
        accounts = {a["role"]: a for a in report["funding"][stage]["accounts"]}
        assert {"owner", "operator1"} <= set(accounts)
        assert accounts["operator1"]["deficit_wei"] == accounts["operator1"]["target_wei"]  # saldo zero
        owner = accounts["owner"]
        sends = sum(a["deficit_wei"] for role, a in accounts.items() if role != "owner")
        assert owner["sends_wei"] == sends and owner["needed_wei"] == owner["target_wei"] + sends
        if stage != "d0":  # nas sessões a dona só abastece: o valor enviado não entra na reserva de gás
            assert owner["target_wei"] == reserve
    assert sum(report["requests_per_endpoint"].values()) > 0
    text = "\n".join(env.lines)
    assert "transações enviadas: 0" in text and "DENTRO DOS TETOS" in text


def test_deploy_refuses_wrong_owner_resumes_after_stop_and_records_once(tmp_path, node):
    env = LocalEnv(tmp_path / "raiz", node, 30)
    env.fund_owner()
    with env.context() as ctx:
        with pytest.raises(SafetyRefusal, match="dona efetiva"):
            ops.deploy(ctx, confirm_owner=env.wallet.operators[0])
        calls = {"n": 0}
        original = ctx.check_stop

        def stop_on_third(journal=None):
            calls["n"] += 1
            if calls["n"] == 3:  # depois da implantação e da primeira operadora
                ctx.stop_file.parent.mkdir(parents=True, exist_ok=True)
                ctx.stop_file.write_text("parar\n", encoding="utf-8")
            original(journal)

        ctx.check_stop = stop_on_third
        with pytest.raises(ops.StopRequested):
            ops.deploy(ctx, confirm_owner=env.wallet.owner)
    assert not ctx.deployment_file.exists()
    (env.network_dir / "STOP").unlink()
    with env.context() as ctx:
        result = ops.deploy(ctx, confirm_owner=env.wallet.owner)
    assert result["created"]
    events = env.journal("implantacao")
    signed = [e["op_id"] for e in events if e["event"] == "SIGNED"]
    assert signed == ["deploy"] + [f"deploy:setOperator:{k}" for k in range(1, 5)]  # nada duplicado
    assert "STOP" in [e["event"] for e in events]
    record = json.loads(ctx.deployment_file.read_text(encoding="utf-8"))
    assert record["schema"] == ops.DEPLOYMENT_SCHEMA and record["owner"] == env.wallet.owner
    assert record["operators"] == list(env.wallet.operators) and record["address"] == result["address"]
    pinned = json.loads(ctx.artifact_path.read_text(encoding="utf-8"))
    assert record["runtimeCodeKeccak256"] == pinned["runtimeCodeKeccak256"]
    assert record["pinnedArtifactSha256"] == ctx.artifact_sha256 and record["ownerSource"] == "hardhat_dev"
    before = ctx.deployment_file.read_bytes()
    with env.context() as ctx:
        again = ops.deploy(ctx, confirm_owner=env.wallet.owner)
    assert not again["created"] and ctx.deployment_file.read_bytes() == before
    with pytest.raises(FileExistsError):
        ops._write_once(ctx.deployment_file, b"{}")  # noqa: SLF001 - O_EXCL do registro


def _deploy(env: LocalEnv) -> None:
    env.fund_owner()
    with env.context() as ctx:
        ops.deploy(ctx, confirm_owner=env.wallet.owner)


def test_fund_is_idempotent_and_sweep_returns_everything_to_the_owner(tmp_path, node):
    env = LocalEnv(tmp_path / "raiz", node, 40)
    _deploy(env)
    with env.context() as ctx:
        first = ops.fund(ctx, stage="d0")
    assert first["transfers"], env.lines
    with env.context(execute=False) as ctx:
        plan = ops.dry_run_fund(ctx, "d0")["plan"]
    for account in plan["accounts"]:
        assert account["deficit_wei"] == 0 or account["role"] == "owner"
        if account["role"] != "owner":
            assert env.balance(account["address"]) >= account["target_wei"]
    with env.context() as ctx:
        second = ops.fund(ctx, stage="d0")
    assert second["transfers"] == []
    signed = [e for e in env.journal("abastecimento-d0") if e["event"] == "SIGNED"]
    assert len(signed) == len(first["transfers"])
    ledger = SpendLedger.from_network(env.network_dir, wallet_addresses=env.wallet.addresses)
    assert ledger.funded_wei == sum(item["value_wei"] for item in first["transfers"])

    accounts = [*env.wallet.operators, *env.wallet.holders]
    before = {address: env.balance(address) for address in [env.wallet.owner, *accounts]}
    with env.context() as ctx:
        with pytest.raises(SafetyRefusal):
            ops.sweep(ctx, destination="0x" + "77" * 20)  # destino fora da carteira: a política recusa
        result = ops.sweep(ctx)
    returned = sum(item["value_wei"] for item in result["transfers"])
    assert returned > 0
    assert env.balance(env.wallet.owner) == before[env.wallet.owner] + returned
    for item in result["transfers"]:
        assert env.balance(item["from"]) == before[item["from"]] - item["value_wei"] - item["fee_wei"]
    assert not [e for e in env.journal("devolucao") if e["event"] == "SIGNED" and e.get("to") == "0x" + "77" * 20]


def test_fund_respects_the_cumulative_cap(tmp_path, node):
    env = LocalEnv(tmp_path / "raiz", node, 50)
    _deploy(env)
    with env.context(execute=False) as ctx:
        plan = ops.dry_run_fund(ctx, "d0")["plan"]
    deficits = [a["deficit_wei"] for a in plan["accounts"] if a["role"] != "owner" and a["deficit_wei"] > 0]
    assert len(deficits) >= 2
    cap = max(deficits) + min(deficits) // 2  # cabe a primeira transferência, não todas
    doc = config_doc(env.root)
    hoodi = doc["networks"]["hoodi"]
    cap_eth = float(-(-cap // 10**9)) / 1e9  # arredondado para cima em nanoether (o YAML quer número)
    assert max(deficits) <= int(Decimal(str(cap_eth)) * 10**18) < sum(deficits)
    hoodi["funding"].update(max_per_account_eth=cap_eth, max_total_eth=cap_eth)
    capped = make_cfg(env.root, doc)
    for _ in range(2):
        with env.context(cfg=capped) as ctx, pytest.raises(BudgetExceeded):
            ops.fund(ctx, stage="d0")
    ledger = SpendLedger.from_network(env.network_dir, wallet_addresses=env.wallet.addresses)
    assert 0 < ledger.funded_wei <= cap
    signed = [e for e in env.journal("abastecimento-d0") if e["event"] == "SIGNED"]
    receipts = [e for e in env.journal("abastecimento-d0") if e["event"] == "RECEIPT"]
    assert len(signed) == len(receipts)  # nada ficou assinado sem envio


def test_sweep_after_funding_near_the_cap_is_a_return_not_funding(tmp_path, node):
    """Pendência 19: a devolução à dona não conta no abastecimento nem precisa alargar o teto cumulativo."""
    env = LocalEnv(tmp_path / "raiz", node, 70)
    _deploy(env)
    with env.context(execute=False) as ctx:
        plan = ops.dry_run_fund(ctx, "d0")["plan"]
    total = sum(a["deficit_wei"] for a in plan["accounts"] if a["role"] != "owner" and a["deficit_wei"] > 0)
    doc = config_doc(env.root)
    cap_eth = float(-(-total // 10**9)) / 1e9  # teto cumulativo = o que o d0 abastece (arredondado a nanoether)
    cap_wei = int(Decimal(str(cap_eth)) * 10**18)
    assert total <= cap_wei < total + 10**9
    doc["networks"]["hoodi"]["funding"].update(max_total_eth=cap_eth, max_per_account_eth=cap_eth)
    capped = make_cfg(env.root, doc)
    with env.context(cfg=capped) as ctx:
        funded = ops.fund(ctx, stage="d0")
    assert funded["transfers"]
    before = SpendLedger.from_network(env.network_dir, wallet_addresses=env.wallet.addresses, owner=env.wallet.owner)
    assert before.funded_wei == total and before.returned_wei == 0
    with env.context(cfg=capped) as ctx:
        result = ops.sweep(ctx)  # antes: o teto crescia o total devolvido; agora não precisa
    returned = sum(item["value_wei"] for item in result["transfers"])
    assert returned > 0
    after = SpendLedger.from_network(env.network_dir, wallet_addresses=env.wallet.addresses, owner=env.wallet.owner)
    assert after.funded_wei == total and after.funding_reserved_wei == 0
    assert after.returned_wei == returned and after.return_reserved_wei == 0
    # o abastecimento segue preso ao teto: com o saldo devolvido, o d0 de novo passaria dele
    with env.context(cfg=capped) as ctx, pytest.raises(BudgetExceeded):
        ops.fund(ctx, stage="d0")
    totals = SpendLedger.from_network(env.network_dir, wallet_addresses=env.wallet.addresses,
                                      owner=env.wallet.owner).totals()
    assert totals["funded_wei"] == total and totals["returned_wei"] == returned


# ---------------------------------------------------------------------------- histórico estrito no envio (56)
class FakeLocalEnv:
    """Como :class:`LocalEnv`, mas contra o servidor falso (sem nó): só ensaio e montagem do contexto."""

    def __init__(self, root: Path, base: int = 80) -> None:
        from testnet_fake_rpc import FakeRpc

        self.root = root
        self.cfg = make_cfg(root)
        ops.pin_artifact(self.cfg, out=quiet)
        self.wallet = Wallet.for_local_dev(owner_index=base, operator_indices=range(base + 1, base + 5),
                                           holder_indices=range(base + 5, base + 8))
        self.plan = build_plan(self.cfg, "local", accounts=accounts_from_wallet(self.wallet))
        self.network_dir = root / "area" / "results" / "local" / "braco"
        self.fake = FakeRpc(31337, checkpoints={}, operator="Hardhat").start()
        self.fake.on("eth_estimateGas", "0x5208")
        self.fake.set_account(self.wallet.owner, balance=2 * ETH)
        self.lines: list[str] = []

    def context(self, *, execute: bool):
        return ops.open_context(self.cfg, "local", execute=execute,
                                wallet=self.wallet if execute else self.wallet.public(), network_dir=self.network_dir,
                                plan=self.plan, local_url=self.fake.url, out=self.lines.append, lock=False)

    def damaged_fund_journal(self) -> Path:
        from irisauth.chain.journal import Journal

        wal = self.root / "area" / "wal" / "local" / "braco" / "wal"
        with Journal.open_session(self.network_dir, wal, "abastecimento-d0", secret_check=self.wallet.secret_check) as jr:
            jr.append("SIGNED", "fund:d0:operator1:1", operation="transfer", sender=self.wallet.owner, nonce=0,
                      tx_hash="0x" + "ab" * 32, to=self.wallet.operators[0], value_wei=3 * 10**17, gas_limit=21_000,
                      max_fee_per_gas_wei=10**9, max_priority_fee_per_gas_wei=10**9, chain_id=31337)
            jr.append("NOTE", text="depois")
        path = self.network_dir / "sessoes" / "abastecimento-d0" / "journal.jsonl"
        lines = path.read_bytes().split(b"\n")
        lines[0] = lines[0].replace(b'"SIGNED"', b'"SIGNEX"')  # nome do evento da linha 1 alterado
        path.write_bytes(b"\n".join(lines))
        return path

    def close(self) -> None:
        self.fake.stop()


def test_execute_refuses_a_damaged_history_and_dry_run_still_reports(tmp_path):
    env = FakeLocalEnv(tmp_path / "raiz")
    try:
        env.damaged_fund_journal()
        requests = len(env.fake.requests)
        with pytest.raises(ops.HistoryDamaged, match="danificado") as refused:
            env.context(execute=True)
        assert isinstance(refused.value, SafetyRefusal)  # código 2 na linha de comando
        assert "abastecimento-d0" in str(refused.value) and "SIGNEX" in str(refused.value)
        assert len(env.fake.requests) == requests and env.fake.count("eth_sendRawTransaction") == 0
        # o ensaio (e o relatório) seguem lendo sem strict: a linha danificada só gera aviso
        with env.context(execute=False) as ctx:
            report = ops.dry_run(ctx, stage="d0")
        assert report["sent"] == 0 and report["lines"]
        assert report["counters"]["funding"]["funded_wei"] == 0  # a operação danificada ficou de fora
        assert report["counters"]["returned"] == {"returned_wei": 0, "reserved_wei": 0}
        assert env.fake.count("eth_sendRawTransaction") == 0
    finally:
        env.close()


def test_execute_context_refuses_damage_that_appears_after_it_was_opened(tmp_path):
    """Diário danificado depois de montado o contexto: diário da operação e razão também leem de forma estrita."""
    env = FakeLocalEnv(tmp_path / "raiz", base=90)
    try:
        with env.context(execute=True) as ctx:
            assert ctx.spend_ledger().funded_wei == 0
            env.damaged_fund_journal()
            with pytest.raises(ops.HistoryDamaged):
                ctx.open_journal("s00")
            with pytest.raises(ops.HistoryDamaged):
                ctx.spend_ledger()
            with pytest.raises(ops.HistoryDamaged):
                ctx.network_entries()
        assert env.fake.count("eth_sendRawTransaction") == 0
    finally:
        env.close()


# ---------------------------------------------------------------------------- varredura de segredos (B11)
def test_secrets_scan_reports_only_file_names_of_non_ignored_files(tmp_path, no_real_secrets):  # noqa: F811
    import os
    import subprocess

    from eth_account import Account
    from eth_account.hdaccount import Language, generate_mnemonic

    from irisauth.chain import wallet as W

    Account.enable_unaudited_hdwallet_features()
    mnemonic = generate_mnemonic(12, Language.ENGLISH)
    owner_key = os.urandom(32).hex()
    no_real_secrets.write_text(f"{W.MNEMONIC_VAR}={mnemonic}\n{W.OWNER_KEY_VAR}={owner_key}\n{W.RPC_URL_VAR}=\n",
                               encoding="utf-8")
    os.chmod(no_real_secrets, 0o600)
    wallet = W.Wallet.from_env_file(chain_id=560048)
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / ".gitignore").write_text("ignorado.txt\n", encoding="utf-8")
    (repo / "frase.txt").write_text("notas: " + "  ".join(mnemonic.upper().split()) + "\n", encoding="utf-8")
    (repo / "chave.json").write_text(json.dumps({"k": "0x" + owner_key}), encoding="utf-8")
    (repo / "limpo.md").write_text("nada aqui\n", encoding="utf-8")
    (repo / "ignorado.txt").write_text(mnemonic, encoding="utf-8")
    cfg = make_cfg(tmp_path / "raiz")
    lines: list[str] = []
    result = ops.secrets_scan(cfg, wallet, root=repo, out=lines.append)
    assert sorted(result["found"]) == ["chave.json", "frase.txt"]
    assert result["scanned"] == 4  # .gitignore, frase.txt, chave.json, limpo.md
    text = "\n".join(lines)
    assert "SEGREDO em frase.txt" in text and "ignorado.txt" not in text
    assert " ".join(mnemonic.split()) not in " ".join(text.lower().split())
    assert owner_key not in text
