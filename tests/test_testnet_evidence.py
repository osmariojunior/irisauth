"""Testes do fechamento, do estado, da conferência da evidência e da cópia de segurança (``finalize.py``, U8).

Sem nó Hardhat: a evidência vem de transações reais assinadas (contas públicas do Hardhat, chain ID
31337) contra um servidor JSON-RPC falso em loopback (``FakeRpc``), ou da linha de comando contra a
rede pública FALSA de ``tests/test_testnet_cli.py`` (três operadores do chain ID 560048), onde
``smoke-send`` produz evidência de verdade e ``finalize``, ``verify-evidence``, ``status`` e
``backup`` rodam como no runbook, sem carteira.

Cobre: ``verify-evidence`` sai com código diferente de 0 quando um byte de ``raw/receipts.jsonl`` é
trocado; quando falta um cabeçalho em ``raw/blocks.jsonl`` (mesmo com o manifesto refeito); quando,
com ``--recheck``, a testemunha devolve recibo com ``blockHash`` diferente; e quando o bruto de uma
transação não reproduz o hash gravado (mesmo com o manifesto refeito); sai com 0 na evidência
íntegra. ``finalize`` grava ``FINALIZED`` com ``fin_ms``, ``slots.csv`` e ``fechamento.json``, sela o
manifesto, reorganização vira ``REORGED`` e entrada em aberto dá código 4. ``status`` mostra
estágio, entradas em aberto e o estado da cópia de segurança. ``backup``: o ``.tar`` não contém
``secrets/`` nem a área de pendentes; SHA-256 conferido na cópia; manifesto das sessões conferido
dentro do ``.tar``; destino no mesmo volume gera o aviso; a linha de ``backups.jsonl`` não tem caminho.
Retomada depois de queda entre ``promote`` e a linha ``RECEIPT`` (pendência 61 do lote B): o diário
``x-retomada-...`` grava recibo e cabeçalho sem repetir o bruto, e ``verify-evidence`` segue íntegra.
"""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from irisauth.chain.journal import read_journal, write_manifest
from irisauth.chain.rpcguard import Endpoint, RpcGuard
from irisauth.chain.sender import TxIntent
from irisauth.chain.wallet import Wallet
from irisauth.testnet import finalize as F
from irisauth.testnet import ops
from test_testnet_cli import Scenario
from test_testnet_ops import make_cfg
from testnet_fake_rpc import FakeRpc
from testnet_guard import loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

LOCAL = 31337


def quiet(_text: str) -> None:
    return None


# ---------------------------------------------------------------------------- evidência no servidor falso (31337)
class LocalEvidence:
    """Três autotransferências assinadas e mineradas pelo ``FakeRpc``, num diário ``s00``, fechadas por ``finalize``."""

    def __init__(self, root: Path) -> None:
        self.cfg = make_cfg(root)
        self.fake = FakeRpc(LOCAL, checkpoints={}, operator="Hardhat").start()
        self.fake.on("eth_estimateGas", "0x5208")
        self.fake.accept_raw()
        self.wallet = Wallet.for_local_dev(owner_index=60, operator_indices=range(61, 65), holder_indices=range(65, 68))
        self.fake.set_account(self.wallet.owner, balance=10**18)
        self.network_dir = root / "area" / "results" / "local" / "braco"
        self.lines: list[str] = []

    def context(self, *, execute: bool, endpoints=None):
        return ops.open_context(self.cfg, "local", execute=execute,
                                wallet=self.wallet if execute else self.wallet.public(),
                                network_dir=self.network_dir, local_url=self.fake.url, endpoints=endpoints,
                                out=self.lines.append, lock=False)

    def produce(self, n: int = 3, *, finalize: bool = True) -> list[str]:
        hashes = []
        with self.context(execute=True) as ctx:
            journal = ctx.open_journal("s00")
            ctx.session_start(journal, "teste", kind="sessao", index=0)
            sender = ctx.build_sender(journal)
            for k in range(n):
                prepared = sender.prepare(TxIntent(op_id=f"s00:t{k}", operation="transfer", sender=self.wallet.owner,
                                                   to=self.wallet.owner, data="0x", timed=False))
                result, _receipt = sender.wait(sender.submit(prepared), timeout_s=10)
                hashes.append(result.tx_hash)
            journal.append("SESSION_END", None, reason="fim")
        if finalize:
            head = int(self.fake.header("latest")["number"], 16)
            with self.context(execute=False) as ctx:
                F.finalize(ctx, finalized_fn=lambda: {"number": head, "hash": self.fake.header(head)["hash"]},
                           out=self.lines.append)
        return hashes

    @property
    def session_dir(self) -> Path:
        return self.network_dir / "sessoes" / "s00"

    def verify(self, **kwargs) -> F.EvidenceReport:
        return F.verify_evidence(self.network_dir, chain_id=LOCAL, **kwargs)

    def close(self) -> None:
        self.fake.stop()


@pytest.fixture()
def evidence(tmp_path):
    made = LocalEvidence(tmp_path / "raiz")
    try:
        yield made
    finally:
        made.close()


def test_finalize_writes_finalized_slots_closing_summary_and_seals(evidence):
    hashes = evidence.produce()
    entries = read_journal(evidence.session_dir / "journal.jsonl")
    finalized = [e for e in entries if e["event"] == "FINALIZED"]
    assert sorted(e["tx_hash"] for e in finalized) == sorted(hashes)
    sent = {e["op_id"]: e for e in entries if e["event"] == "SENT"}
    receipts = {e["op_id"]: e for e in entries if e["event"] == "RECEIPT"}
    for item in finalized:
        assert item["fin_ms"] >= receipts[item["op_id"]]["inc_ms"] > 0 and sent[item["op_id"]]["t0_wall_ns"] > 0
        assert item["block_hash"] == receipts[item["op_id"]]["block_hash"]
    slots = (evidence.session_dir / F.SLOTS_NAME).read_text(encoding="utf-8").splitlines()
    assert slots[0] == "number,timestamp" and len(slots) >= 2
    closing = json.loads((evidence.session_dir / F.FINALIZE_NAME).read_text(encoding="utf-8"))
    assert closing["finalized"] == 3 and closing["pending"] == [] and closing["ledger"]["fees_confirmed_wei"] > 0
    assert (evidence.session_dir / "MANIFEST.sha256").is_file()
    report = evidence.verify()
    assert report.ok, report.problems
    assert report.sealed == ["s00"] and report.checked["transactions"] == 3 and report.checked["receipts"] == 3


def test_finalize_marks_a_reorganized_receipt_and_takes_the_new_inclusion(evidence):
    evidence.produce(finalize=False)
    target = evidence
    receipts = {e["op_id"]: e for e in read_journal(evidence.session_dir / "journal.jsonl") if e["event"] == "RECEIPT"}
    moved = receipts["s00:t1"]
    witness = FakeRpc(LOCAL, checkpoints={}, operator="Outro").start()
    try:
        new_number = int(evidence.fake.header("latest")["number"], 16)

        def receipt(params):
            answer = evidence.fake._receipts.get(params[0])  # noqa: SLF001 - estado do operador simulado
            if answer is None:
                return None
            answer = dict(answer)
            if params[0] == moved["tx_hash"]:
                answer["blockHash"] = evidence.fake.header(new_number)["hash"]
                answer["blockNumber"] = hex(new_number)
            return answer

        witness.on("eth_getTransactionReceipt", receipt)
        witness.on("eth_getBlockByNumber", lambda params: evidence.fake.header(params[0]))
        endpoints = [Endpoint("hardhat", "send", "Hardhat", evidence.fake.url),
                     Endpoint("testemunha", "witness", "Outro", witness.url)]
        with target.context(execute=False, endpoints=endpoints) as ctx:
            result = F.finalize(ctx, finalized_fn=lambda: {"number": new_number, "hash": "0x" + "00" * 32}, out=quiet)
    finally:
        witness.stop()
    assert result["sessions"]["s00"]["reorged"] == 1 and result["sessions"]["s00"]["finalized"] == 3
    entries = read_journal(evidence.session_dir / "journal.jsonl")
    reorg = [e for e in entries if e["event"] == "REORGED"]
    assert len(reorg) == 1 and reorg[0]["op_id"] == "s00:t1" and reorg[0]["new_block_number"] == new_number
    final = [e for e in entries if e["event"] == "FINALIZED" and e["op_id"] == "s00:t1"]
    assert final[0]["block_number"] == new_number
    assert evidence.verify().ok, evidence.verify().problems  # o recibo e o cabeçalho novos entraram na evidência


def test_intact_evidence_passes_and_recheck_against_a_faithful_witness_passes(evidence):
    evidence.produce()
    guard = RpcGuard([Endpoint("hardhat", "send", "Hardhat", evidence.fake.url)], LOCAL, allow_send=False,
                     requests_per_second=1000)
    try:
        report = evidence.verify(recheck=True, guard=guard)
    finally:
        guard.close()
    assert report.ok, report.problems
    assert report.checked["rechecked"] == 3


def test_verify_fails_when_one_byte_of_the_receipts_file_changes(evidence):
    evidence.produce()
    path = evidence.session_dir / "raw" / "receipts.jsonl"
    data = bytearray(path.read_bytes())
    position = data.index(b'"gasUsed":"0x') + len(b'"gasUsed":"0x')
    data[position] = ord("7") if data[position] != ord("7") else ord("6")
    path.write_bytes(bytes(data))
    report = evidence.verify()
    assert not report.ok
    assert any("alterado: raw/receipts.jsonl" in p for p in report.problems)
    assert any("gasUsed diferente" in p for p in report.problems)


def test_verify_fails_when_a_header_is_missing_even_with_a_new_manifest(evidence):
    evidence.produce()
    path = evidence.session_dir / "raw" / "blocks.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[1:]), encoding="utf-8")
    assert not evidence.verify().ok
    write_manifest(evidence.session_dir)  # quem danificou refez o selo: a conferência semântica ainda acusa
    report = evidence.verify()
    assert not report.ok and any("falta o cabeçalho" in p for p in report.problems)


def test_verify_recheck_fails_when_the_witness_returns_another_block_hash(evidence):
    evidence.produce()
    witness = FakeRpc(LOCAL, checkpoints={}, operator="Outro").start()

    def receipt(params):
        answer = dict(evidence.fake._receipts[params[0]])  # noqa: SLF001
        answer["blockHash"] = "0x" + "ab" * 32
        return answer

    witness.on("eth_getTransactionReceipt", receipt)
    guard = RpcGuard([Endpoint("hardhat", "send", "Hardhat", evidence.fake.url),
                      Endpoint("testemunha", "witness", "Outro", witness.url)], LOCAL, allow_send=False,
                     requests_per_second=1000)
    try:
        assert evidence.verify().ok
        report = evidence.verify(recheck=True, guard=guard)
    finally:
        guard.close()
        witness.stop()
    assert not report.ok and any("blockHash diferente" in p for p in report.problems)


def test_verify_fails_when_a_raw_transaction_does_not_reproduce_its_hash(evidence):
    evidence.produce()
    path = evidence.session_dir / "raw" / "txs.jsonl"
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    raw = items[0]["raw"]
    items[0]["raw"] = raw[:-2] + ("00" if raw[-2:] != "00" else "01")
    path.write_text("".join(json.dumps(item, separators=(",", ":")) + "\n" for item in items), encoding="utf-8")
    write_manifest(evidence.session_dir)
    report = evidence.verify()
    assert not report.ok
    assert any("não reproduz o hash" in p or "ilegível" in p for p in report.problems)
    assert any("bruto ausente" in p for p in report.problems)  # o RECEIPT ficou sem bruto válido


def test_finalize_reports_open_entries(evidence):
    evidence.produce(finalize=False)
    with evidence.context(execute=True) as ctx:
        journal = ctx.open_journal("s01")
        sender = ctx.build_sender(journal)
        sender.prepare(TxIntent(op_id="s01:t0", operation="transfer", sender=evidence.wallet.owner,
                                to=evidence.wallet.owner, data="0x", timed=False))  # assinada e nunca enviada
    head = int(evidence.fake.header("latest")["number"], 16)
    with evidence.context(execute=False) as ctx:
        result = F.finalize(ctx, finalized_fn=lambda: {"number": head, "hash": "0x" + "00" * 32}, out=quiet)
    assert result["open"] == ["s01:t0"]
    state = F.status(evidence.network_dir, results_dir=evidence.cfg.results_dir,
                     wal_dir=evidence.cfg.path("wal") / "local" / "braco" / "wal", out=quiet)
    assert state["open"] == ["s01:t0"] and state["backup"]["count"] == 0


def test_finalize_refuses_a_context_with_a_wallet(evidence):
    evidence.produce(finalize=False)
    with evidence.context(execute=True) as ctx, pytest.raises(Exception, match="sem carteira"):
        F.finalize(ctx, out=quiet)


class _CrashBeforeReceipt(BaseException):
    """Queda simulada entre ``Journal.promote`` (bruto já em ``raw/``, pendente apagado) e a linha ``RECEIPT``."""


def test_reconcile_after_a_crash_between_promote_and_receipt_keeps_the_evidence_whole(evidence, monkeypatch):
    """Pendência 61: a retomada avulsa grava recibo e cabeçalho sem o bruto, e ``verify-evidence`` segue íntegra."""
    with evidence.context(execute=True) as ctx:
        journal = ctx.open_journal("s00")
        ctx.session_start(journal, "teste", kind="sessao", index=0)
        sender = ctx.build_sender(journal)
        original = journal.append

        def crash(event, op_id=None, **data):
            if event == "RECEIPT":
                raise _CrashBeforeReceipt()
            return original(event, op_id, **data)

        monkeypatch.setattr(journal, "append", crash)
        prepared = sender.prepare(TxIntent(op_id="s00:t0", operation="transfer", sender=evidence.wallet.owner,
                                           to=evidence.wallet.owner, data="0x", timed=False))
        with pytest.raises(_CrashBeforeReceipt):
            sender.wait(sender.submit(prepared), timeout_s=10)
        tx_hash = prepared.signed.tx_hash.lower()
        assert journal.wal_get(tx_hash) is None  # o promote terminou: pendente apagado
    raw = [json.loads(line) for line in (evidence.session_dir / "raw" / "txs.jsonl").read_text().splitlines()]
    assert [item["tx_hash"] for item in raw] == [tx_hash]
    with evidence.context(execute=True) as ctx:
        journal = ctx.open_journal("x-retomada-20261116T000000Z")
        sender = ctx.build_sender(journal)
        report = sender.reconcile(execute=True, oracle=lambda op: None)
        journal.append("SESSION_END", None, reason="fim", command="reconcile")
    assert [a["action"] for a in report["actions"]] == ["gravar_recibo"] and report["anomalies"] == []
    resumed = evidence.network_dir / "sessoes" / "x-retomada-20261116T000000Z"
    receipts = [e for e in read_journal(resumed / "journal.jsonl") if e["event"] == "RECEIPT"]
    assert [e["op_id"] for e in receipts] == ["s00:t0"] and receipts[0]["tx_hash"] == tx_hash
    assert not (resumed / "raw" / "txs.jsonl").exists()  # o bruto fica só onde já estava
    assert (resumed / "raw" / "receipts.jsonl").is_file() and (resumed / "raw" / "blocks.jsonl").is_file()
    result = evidence.verify()
    assert result.ok, result.problems
    assert result.checked["transactions"] == 1 and result.checked["receipts"] == 1


# ---------------------------------------------------------------------------- linha de comando (rede pública falsa)
@pytest.fixture()
def scenario(tmp_path, monkeypatch, no_real_secrets):  # noqa: F811 - fixture do vigia
    made = Scenario(tmp_path, monkeypatch, no_real_secrets)
    try:
        yield made
    finally:
        made.close()


def _smoke_evidence(scenario: Scenario) -> Path:
    scenario.prepared()
    code, out, err = scenario.execute("smoke-send")
    assert code == 0, (out, err)
    head = int(scenario.net.send.header("latest")["number"], 16)
    scenario.net.send.set_finalized(head)
    return scenario.root / "area" / "results" / "hoodi"


def test_cli_finalize_verify_status_and_backup_on_a_public_network(scenario, tmp_path):
    network_dir = _smoke_evidence(scenario)
    out = scenario.ok("finalize", "--network", "hoodi")
    assert "manifesto selado" in out and "nenhuma entrada assinada sem recibo" in out
    session = network_dir / "sessoes" / "d0-smoke-send"
    events = [e["event"] for e in read_journal(session / "journal.jsonl")]
    assert events.count("FINALIZED") == 2 and (session / "MANIFEST.sha256").is_file()
    assert "ÍNTEGRA" in scenario.ok("verify-evidence", "--network", "hoodi", "--recheck")

    code, out, _err = scenario.run("status", "--network", "hoodi")
    assert code == 0
    assert "d0-smoke-send" in out and "selada" in out and "estágio d0" in out
    assert "entradas em aberto: 0" in out and "cópia de segurança: NENHUMA" in out

    destination = tmp_path / "segundo_meio"
    out = scenario.ok("backup", "--to", str(destination))
    assert "CÓPIA SÓ NO MESMO DISCO" in out  # mesmo volume do repositório (pasta temporária)
    tars = sorted(destination.glob("irisauth-testnet-*.tar"))
    assert len(tars) == 1 and (destination / f"{tars[0].name}.sha256").is_file()
    digest = (destination / f"{tars[0].name}.sha256").read_text(encoding="utf-8").split()[0]
    assert digest == F._sha256_file(tars[0])  # noqa: SLF001
    with tarfile.open(tars[0]) as tar:
        names = tar.getnames()
    assert any(n.startswith("results/testnet/hoodi/sessoes/d0-smoke-send/") for n in names)
    assert any(n.startswith("blockchain/deployments/pinned/") for n in names)
    assert not any("secrets" in n.split("/") for n in names)
    assert not any(n.startswith("wal") or "/wal/" in n or n.startswith("artifacts") for n in names)
    assert F.verify_backup_tar(tars[0])["sealed"] == 1
    lines = (scenario.root / "area" / "results" / F.BACKUPS_NAME).read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    assert record["medium"] == "mesmo disco" and record["sha256"] == digest and record["file"] == tars[0].name
    assert str(tmp_path) not in lines[-1] and "/" not in record["file"]
    code, out, _err = scenario.run("status", "--network", "hoodi")
    assert "CÓPIA SÓ NO MESMO DISCO" in out and "última cópia de segurança" in out


def test_cli_verify_evidence_exits_nonzero_on_damage_and_on_recheck_divergence(scenario):
    network_dir = _smoke_evidence(scenario)
    scenario.ok("finalize", "--network", "hoodi")
    scenario.ok("verify-evidence", "--network", "hoodi")
    original = scenario.net.witness._handlers["eth_getTransactionReceipt"]  # noqa: SLF001

    def moved(params):
        answer = original(params)
        if answer is not None:
            answer = dict(answer, blockHash="0x" + "cd" * 32)
        return answer

    scenario.net.witness.on("eth_getTransactionReceipt", moved)
    code, out, _err = scenario.run("verify-evidence", "--network", "hoodi", "--recheck")
    assert code != 0 and "blockHash diferente" in out
    scenario.net.witness.on("eth_getTransactionReceipt", original)
    path = network_dir / "sessoes" / "d0-smoke-send" / "raw" / "receipts.jsonl"
    data = bytearray(path.read_bytes())
    data[data.index(b'"status":"0x1"') + len(b'"status":"0x')] = ord("0")
    path.write_bytes(bytes(data))
    code, out, _err = scenario.run("verify-evidence", "--network", "hoodi")
    assert code != 0 and "PROBLEMA" in out


class _Crash(BaseException):
    """Queda simulada do processo entre a linha SIGNED e o envio."""


def test_cli_finalize_exits_4_with_open_entries_and_status_lists_them(scenario, monkeypatch):
    _smoke_evidence(scenario)

    def crash(self, raw, **_kwargs):
        raise _Crash()

    with monkeypatch.context() as patch:
        patch.setattr(RpcGuard, "send_raw", crash)
        code, _out, _err = scenario.execute("deploy", "--confirm-owner", scenario.wallet.owner)
    assert code != 0  # a implantação ficou assinada e sem recibo
    assert not (scenario.root / "area" / "deployments" / "hoodi.json").exists()
    code, out, _err = scenario.run("finalize", "--network", "hoodi")
    assert code == 4 and "ENTRADAS EM ABERTO" in out and "deploy" in out
    code, out, _err = scenario.run("status", "--network", "hoodi")
    assert code == 4 and "EM ABERTO: deploy" in out


def test_backup_refuses_a_destination_inside_the_evidence(scenario):
    cfg = scenario.prepared(freeze=False).cfg()
    with pytest.raises(F.BackupError, match="dentro da própria evidência"):
        F.backup(cfg, cfg.results_dir / "copia", out=quiet)


def test_status_and_verify_need_no_secrets(scenario, monkeypatch):
    _smoke_evidence(scenario)
    scenario.ok("finalize", "--network", "hoodi")
    scenario.env_file.unlink()  # sem o arquivo de segredos: os comandos sem carteira seguem
    assert "ÍNTEGRA" in scenario.ok("verify-evidence", "--network", "hoodi")
    code, _out, _err = scenario.run("status", "--network", "hoodi")
    assert code == 0
