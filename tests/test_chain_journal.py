"""Testes de ``irisauth.chain.journal``: diário, área de pendentes, evidência bruta, razão e manifesto.

São testes puros, em ``tmp_path``: nenhum usa rede, nó ou arquivo de segredos (o vigia de
``tests/testnet_guard.py`` fica ligado). A sincronização física é conferida com dublês de
``fcntl`` e ``os.fsync`` e também de verdade, no sistema desta máquina.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from eth_utils import keccak, to_checksum_address

from irisauth.chain import journal as J
from irisauth.chain.journal import (
    EVENT_FIELDS,
    OP_EVENTS,
    Journal,
    JournalConflict,
    JournalError,
    JournalSecretRefusal,
    OpIndex,
    SpendLedger,
    load_network_entries,
    read_journal,
    scan_journal,
    validate_entry,
    verify_manifest,
    write_manifest,
)
from irisauth.chain.networks import BudgetExceeded, SafetyRefusal
from irisauth.chain.wallet import HARDHAT_MNEMONIC, SigningPolicy, Wallet
from testnet_guard import REPO_ROOT, loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

EXAMPLE = REPO_ROOT / "tests" / "data" / "testnet_journal_exemplo.jsonl"
CANARY = "canario-segredo-7f3a91"
GWEI = 10**9
CHAIN = 560048


def no_secret(text: str) -> bool:
    return CANARY in text


def addr(label: str) -> str:
    return to_checksum_address(keccak(text="teste:" + label)[-20:])


def fake_raw(label: str) -> tuple[str, str]:
    """Bruto sintético tipo 2 e o hash que ele reproduz (``keccak256`` do bruto)."""
    raw = b"\x02" + keccak(text="bruto:" + label) * 3
    return "0x" + keccak(raw).hex(), "0x" + raw.hex()


def h(label: str) -> str:
    return "0x" + keccak(text="hash:" + label).hex()


OP1, OWNER, HOLDER = addr("operadora1"), addr("dona"), addr("titular1")
CONTRACT = addr("contrato")


def signed_fields(tx_hash: str, *, sender: str = OP1, nonce: int = 0, **over) -> dict:
    fields = dict(
        operation="log_verification", sender=sender, nonce=nonce, tx_hash=tx_hash, to=CONTRACT, value_wei=0,
        gas_limit=50_000, max_fee_per_gas_wei=3 * GWEI, max_priority_fee_per_gas_wei=GWEI, chain_id=CHAIN,
    )
    fields.update(over)
    return fields


def receipt_fields(tx_hash: str, *, status: int = 1, gas_used: int = 30_000, price: int = 2 * GWEI) -> dict:
    return dict(tx_hash=tx_hash, status=status, gas_used=gas_used, effective_gas_price_wei=price,
                block_number=100, block_hash=h("bloco-100"))


def rpc_receipt(tx_hash: str, number: int = 100, block_hash: str | None = None) -> dict:
    return {"transactionHash": tx_hash, "blockHash": block_hash or h(f"bloco-{number}"),
            "blockNumber": hex(number), "status": "0x1", "gasUsed": hex(30_000), "logs": []}


def rpc_header(number: int = 100, block_hash: str | None = None) -> dict:
    return {"number": hex(number), "hash": block_hash or h(f"bloco-{number}"), "timestamp": hex(1_795_521_600),
            "baseFeePerGas": hex(GWEI), "transactions": [h("alheia-1"), h("alheia-2")], "uncles": [],
            "withdrawals": [{"index": "0x0"}]}


@pytest.fixture()
def journal(tmp_path):
    with Journal(tmp_path / "rede" / "sessoes" / "s00", tmp_path / "wal", "s00", secret_check=no_secret) as jr:
        yield jr


def lines_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------- escrita antecipada
def test_line_is_on_disk_before_append_returns(journal):
    entry = journal.append("SESSION_START", network="hoodi", chain_id=CHAIN)
    # leitura por outro descritor, com o diário ainda aberto: a linha já está no arquivo
    with open(journal.path, "rb") as handle:
        on_disk = handle.read()
    assert on_disk.endswith(b"\n")
    assert json.loads(on_disk.decode("utf-8").splitlines()[-1]) == entry
    assert entry["seq"] == 1 and entry["v"] == J.SCHEMA_VERSION and entry["session"] == "s00"
    assert entry["ts"].endswith("Z") and isinstance(entry["wall_ns"], int) and isinstance(entry["mono_ns"], int)
    assert journal.sync_mode == (J.SYNC_FULL if sys.platform == "darwin" else J.SYNC_FSYNC)
    assert journal.sync_degraded is False


def test_every_append_is_synced_once(journal, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(J, "durable_sync", lambda fd: calls.append(fd) or J.SYNC_FSYNC)
    for index in range(3):
        journal.append("NOTE", text=f"linha {index}")
    assert len(calls) == 3


def test_concurrent_appends_from_four_threads(journal):
    per_thread = 40
    errors: list[BaseException] = []

    def worker(name: str) -> None:
        try:
            for index in range(per_thread):
                journal.append("NOTE", text=f"{name}-{index}", payload="x" * 300)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"t{n}",)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    entries, problems = scan_journal(journal.path)
    assert problems == []
    assert [entry["seq"] for entry in entries] == list(range(1, 4 * per_thread + 1))
    texts = sorted(entry["text"] for entry in entries)
    assert texts == sorted(f"t{n}-{i}" for n in range(4) for i in range(per_thread))


def test_reopening_continues_sequence_and_rebuilds_index(tmp_path):
    directory, wal = tmp_path / "s01", tmp_path / "wal"
    with Journal(directory, wal, "s01", secret_check=no_secret) as first:
        first.append("SESSION_START", network="hoodi", chain_id=CHAIN)
        first.append("SIGNED", "s01:a", **signed_fields(h("a"), nonce=5))
    with Journal(directory, wal, "s01", secret_check=no_secret) as second:
        assert second.index.signed("s01:a")
        assert second.index.max_signed_nonce(OP1) == 5
        entry = second.append("SENT", "s01:a", tx_hash=h("a"))
        assert entry["seq"] == 3
        with pytest.raises(JournalConflict):
            second.append("SIGNED", "s01:a", **signed_fields(h("a2"), nonce=6))
    assert [e["seq"] for e in read_journal(directory / J.JOURNAL_NAME)] == [1, 2, 3]


def test_other_session_in_same_directory_is_refused(tmp_path):
    with Journal(tmp_path / "s", tmp_path / "wal", "s-a", secret_check=no_secret) as jr:
        jr.append("NOTE", text="a")
    with pytest.raises(JournalError, match="sessão"):
        Journal(tmp_path / "s", tmp_path / "wal", "s-b", secret_check=no_secret)


def test_torn_last_line_is_marked_and_kept_out(tmp_path):
    directory, wal = tmp_path / "s02", tmp_path / "wal"
    with Journal(directory, wal, "s02", secret_check=no_secret) as jr:
        jr.append("NOTE", text="antes da queda")
    with open(directory / J.JOURNAL_NAME, "ab") as handle:  # queda no meio da escrita
        handle.write(b'{"v":1,"seq":2,"session":"s02","event":"SIG')
    with Journal(directory, wal, "s02", secret_check=no_secret) as jr:
        entry = jr.append("NOTE", text="depois da queda")
        assert entry["seq"] == 3  # 2 é a marca TORN_LINE
    entries, problems = scan_journal(directory / J.JOURNAL_NAME)
    assert problems == []
    assert [e["event"] for e in entries] == ["NOTE", "TORN_LINE", "NOTE"]
    assert entries[1]["line"] == 2
    read_journal(directory / J.JOURNAL_NAME)  # estrito: a linha marcada não reprova


def test_complete_line_without_newline_is_kept(tmp_path):
    directory, wal = tmp_path / "s03", tmp_path / "wal"
    with Journal(directory, wal, "s03", secret_check=no_secret) as jr:
        jr.append("SIGNED", "s03:a", **signed_fields(h("a")))
    path = directory / J.JOURNAL_NAME
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    with Journal(directory, wal, "s03", secret_check=no_secret) as jr:
        assert [op["op_id"] for op in jr.open_ops()] == ["s03:a"]
        assert jr.append("NOTE", text="segue")["seq"] == 2
    assert [e["event"] for e in read_journal(path)] == ["SIGNED", "NOTE"]


def test_damaged_journal_is_not_resumed(tmp_path):
    directory, wal = tmp_path / "s04", tmp_path / "wal"
    with Journal(directory, wal, "s04", secret_check=no_secret) as jr:
        jr.append("NOTE", text="a")
        jr.append("NOTE", text="b")
    path = directory / J.JOURNAL_NAME
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], "lixo no meio", lines[1]]) + "\n")
    with pytest.raises(JournalError, match="danificado"):
        Journal(directory, wal, "s04", secret_check=no_secret)
    with pytest.raises(JournalError):
        read_journal(path)
    entries, problems = scan_journal(path)
    assert len(entries) == 2 and len(problems) == 1


def test_write_failure_stops_the_journal(journal, monkeypatch):
    journal.append("NOTE", text="ok")

    def broken(data: bytes) -> str:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(journal._file, "write", broken)
    with pytest.raises(JournalError, match="falha ao gravar"):
        journal.append("SIGNED", "s00:x", **signed_fields(h("x")))
    assert not journal.index.signed("s00:x")
    monkeypatch.undo()
    with pytest.raises(JournalError, match="inutilizado"):
        journal.append("NOTE", text="depois da falha")


# ---------------------------------------------------------------------------- F_FULLFSYNC
class FakeFcntl:
    """Dublê de ``fcntl``: grava as chamadas e confere que a linha já saiu do buffer (``flush`` antes)."""

    F_FULLFSYNC = 51

    def __init__(self, path: Path, *, fail: bool = False) -> None:
        self.path = path
        self.fail = fail
        self.calls: list[tuple[int, int, int]] = []

    def fcntl(self, fd: int, cmd: int, *args):
        self.calls.append((fd, cmd, self.path.read_bytes().count(b"\n")))
        if self.fail:
            raise OSError(45, "Operation not supported")
        return 0


def test_darwin_append_calls_full_fsync_after_flush(journal, monkeypatch):
    fake = FakeFcntl(journal.path)
    fsyncs: list[int] = []
    monkeypatch.setattr(J.sys, "platform", "darwin")
    monkeypatch.setattr(J, "fcntl", fake)
    monkeypatch.setattr(J.os, "fsync", lambda fd: fsyncs.append(fd))
    journal.append("NOTE", text="primeira")
    journal.append("NOTE", text="segunda")
    assert [cmd for _, cmd, _ in fake.calls] == [FakeFcntl.F_FULLFSYNC] * 2
    assert all(fd == journal._file._fh.fileno() for fd, _, _ in fake.calls)
    # no momento da chamada a linha já estava no arquivo: o flush veio antes
    assert [lines for _, _, lines in fake.calls] == [1, 2]
    assert fsyncs == []
    assert journal.sync_mode == J.SYNC_FULL and not journal.sync_degraded


def test_darwin_falls_back_to_fsync_when_full_fsync_fails(journal, monkeypatch):
    fake = FakeFcntl(journal.path, fail=True)
    fsyncs: list[int] = []
    monkeypatch.setattr(J.sys, "platform", "darwin")
    monkeypatch.setattr(J, "fcntl", fake)
    monkeypatch.setattr(J.os, "fsync", lambda fd: fsyncs.append(fd))
    journal.append("NOTE", text="primeira")
    journal.append("NOTE", text="segunda")
    assert journal.sync_degraded is True and journal.sync_mode == J.SYNC_FALLBACK
    assert len(fsyncs) == len(fake.calls) == 3  # duas notas e a marca SYNC_FALLBACK
    events = [e["event"] for e in lines_of(journal.path)]
    assert events == ["NOTE", "SYNC_FALLBACK", "NOTE"]  # a marca é gravada uma vez só


def test_other_platforms_use_fsync(journal, monkeypatch):
    fake = FakeFcntl(journal.path)
    fsyncs: list[int] = []
    monkeypatch.setattr(J.sys, "platform", "linux")
    monkeypatch.setattr(J, "fcntl", fake)
    monkeypatch.setattr(J.os, "fsync", lambda fd: fsyncs.append(fd))
    journal.append("NOTE", text="linux")
    assert fake.calls == [] and len(fsyncs) == 1 and journal.sync_mode == J.SYNC_FSYNC


def test_durable_sync_works_on_this_machine(tmp_path):
    path = tmp_path / "f.bin"
    with open(path, "wb") as handle:
        handle.write(b"x")
        handle.flush()
        mode = J.durable_sync(handle.fileno())
    assert mode == (J.SYNC_FULL if sys.platform == "darwin" else J.SYNC_FSYNC)
    J.sync_directory(tmp_path)


# ---------------------------------------------------------------------------- esquema
def test_schema_refusals_write_nothing(journal):
    cases = [
        (("SIGNED", "s00:a"), {k: v for k, v in signed_fields(h("a")).items() if k != "nonce"}, "nonce"),
        (("SIGNED", None), signed_fields(h("a")), "op_id"),
        (("SIGNED", "s00:a"), signed_fields("0x1234"), "tx_hash"),
        (("SIGNED", "s00:a"), signed_fields(h("a"), sender="nao-e-endereco"), "sender"),
        (("RECEIPT", "s00:a"), receipt_fields(h("a"), status=2), "status"),
        (("NOTE", None), {"text": "x", "seq": 99}, "reservado"),
        (("nota", None), {"text": "x"}, "maiúsculas"),
        (("NOTE", None), {"text": float("nan")}, "não finito"),
        (("NOTE", None), {"text": object()}, "não serializável"),
        (("SESSION_START", None), {"network": "hoodi"}, "chain_id"),
    ]
    for (event, op_id), data, fragment in cases:
        with pytest.raises(JournalError, match=fragment):
            journal.append(event, op_id, **data)
    assert journal.path.read_bytes() == b""


def test_unknown_uppercase_event_and_bytes_are_accepted(journal):
    entry = journal.append("HEARTBEAT", excess_ms=0.3, raw_bytes=b"\x01\xff", nested={"a": (1, 2)})
    assert entry["raw_bytes"] == "0x01ff" and entry["nested"] == {"a": [1, 2]}
    assert validate_entry(entry) == []
    assert validate_entry({"v": 1}) and validate_entry("texto") == ["linha não é um objeto JSON"]


def test_secret_check_is_mandatory(tmp_path):
    with pytest.raises(TypeError, match="secret_check"):
        Journal(tmp_path / "s", tmp_path / "wal", "s", secret_check=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Journal(tmp_path / "s", tmp_path / "wal", "s")  # type: ignore[call-arg]
    with pytest.raises(JournalError, match="sessão"):
        Journal(tmp_path / "s", tmp_path / "wal", "../fora", secret_check=no_secret)


# ---------------------------------------------------------------------------- segredos
def test_line_with_secret_is_refused_without_echo(journal):
    journal.append("NOTE", text="limpa")
    before = journal.path.read_bytes()
    with pytest.raises(JournalSecretRefusal) as info:
        journal.append("NOTE", text=f"vazou {CANARY} aqui")
    assert CANARY not in str(info.value)
    assert isinstance(info.value, SafetyRefusal)
    with pytest.raises(JournalSecretRefusal):
        journal.append("SIGNED", "s00:a", **signed_fields(h("a"), memo=CANARY.upper().lower()))
    assert journal.path.read_bytes() == before
    assert not journal.index.signed("s00:a")


def test_secret_check_failure_refuses(tmp_path):
    def broken(text: str) -> bool:
        raise RuntimeError("falhou")

    with Journal(tmp_path / "s", tmp_path / "wal", "s", secret_check=broken) as jr:
        with pytest.raises(JournalSecretRefusal):
            jr.append("NOTE", text="qualquer")
        assert jr.path.read_bytes() == b""


def test_wallet_secret_check_integration(tmp_path):
    wallet = Wallet.for_local_dev()
    with Journal(tmp_path / "s", tmp_path / "wal", "s", secret_check=wallet.secret_check) as jr:
        jr.append("NOTE", text="só endereços: " + ", ".join(wallet.addresses))
        with pytest.raises(JournalSecretRefusal):
            jr.append("NOTE", text=HARDHAT_MNEMONIC.upper().replace(" ", "  "))
        record = jr.rpc_recorder()
        with pytest.raises(JournalSecretRefusal):
            record({"kind": "request", "method": "eth_chainId", "note": HARDHAT_MNEMONIC})
        record({"kind": "request", "method": "eth_chainId", "ms": 180.0})
    rpc_lines = lines_of(tmp_path / "s" / J.RPC_LOG_NAME)
    assert rpc_lines == [{"kind": "request", "method": "eth_chainId", "ms": 180.0}]
    assert "test test" not in (tmp_path / "s" / J.JOURNAL_NAME).read_text()


# ---------------------------------------------------------------------------- índice de operações
def test_op_conflicts_are_refused_and_nothing_written(journal):
    journal.append("SIGNED", "s00:a", **signed_fields(h("a"), nonce=7))
    size = journal.path.stat().st_size
    with pytest.raises(JournalConflict, match="já tem linha SIGNED"):
        journal.append("SIGNED", "s00:a", **signed_fields(h("a-bis"), nonce=8))
    with pytest.raises(JournalConflict, match="nonce 7"):
        journal.append("SIGNED", "s00:b", **signed_fields(h("b"), nonce=7))
    with pytest.raises(JournalConflict, match="hash"):
        journal.append("SIGNED", "s00:c", **signed_fields(h("a"), nonce=9))
    with pytest.raises(JournalError, match="SIGNED"):
        journal.append("SENT", "s00:nunca", tx_hash=h("nunca"))
    with pytest.raises(JournalError, match="hash que não é da operação"):
        journal.append("RECEIPT", "s00:a", **receipt_fields(h("outra")))
    with pytest.raises(JournalConflict, match="remetente ou nonce"):
        journal.append("REPLACED", "s00:a", tx_hash=h("a-r"), replaces=h("a"), sender=OP1, nonce=8, gas_limit=50_000,
                       max_fee_per_gas_wei=4 * GWEI, max_priority_fee_per_gas_wei=GWEI, reason="x")
    assert journal.path.stat().st_size == size
    # o mesmo nonce em OUTRO remetente é outro par
    journal.append("SIGNED", "s00:d", **signed_fields(h("d"), sender=HOLDER, nonce=7))


def test_open_ops_lifecycle(journal):
    journal.append("SIGNED", "s00:a", **signed_fields(h("a"), nonce=1))
    journal.append("SIGNED", "s00:b", **signed_fields(h("b"), nonce=2))
    journal.append("SENT", "s00:b", tx_hash=h("b"))
    journal.append("CENSORED", "s00:b", tx_hash=h("b"), waited_s=600.0)
    journal.append("REPLACED", "s00:b", tx_hash=h("b-r"), replaces=h("b"), sender=OP1, nonce=2, gas_limit=50_000,
                   max_fee_per_gas_wei=4 * GWEI, max_priority_fee_per_gas_wei=2 * GWEI, reason="sem recibo em 600 s")
    journal.append("SIGNED", "s00:c", **signed_fields(h("c"), nonce=3))
    journal.append("RECEIPT", "s00:c", **receipt_fields(h("c")))
    opened = {op["op_id"]: op for op in journal.open_ops()}
    assert set(opened) == {"s00:a", "s00:b"}
    assert opened["s00:a"]["sent"] is False and opened["s00:a"]["wal"] is False
    assert opened["s00:b"]["tx_hashes"] == [h("b"), h("b-r")] and opened["s00:b"]["last_tx_hash"] == h("b-r")
    assert opened["s00:b"]["censored"] is True
    # uma só inclusão por operação: o recibo de outro hash, depois de fechada, é conflito
    journal.append("RECEIPT", "s00:b", **receipt_fields(h("b-r")))
    with pytest.raises(JournalConflict, match="duas transações"):
        journal.append("RECEIPT", "s00:b", **receipt_fields(h("b")))
    journal.append("RECEIPT", "s00:b", **receipt_fields(h("b-r")))  # repetição do mesmo recibo (retomada)
    assert [op["op_id"] for op in journal.open_ops()] == ["s00:a"]
    # reorganização com a transação sumida reabre; com nova inclusão, continua fechada
    journal.append("REORGED", "s00:c", tx_hash=h("c"), old_block_hash=h("bloco-100"), new_block_hash=None)
    assert {op["op_id"] for op in journal.open_ops()} == {"s00:a", "s00:c"}
    journal.append("RECEIPT", "s00:c", **receipt_fields(h("c")))
    journal.append("REORGED", "s00:c", tx_hash=h("c"), old_block_hash=h("bloco-100"), new_block_hash=h("bloco-100b"))
    journal.append("FINALIZED", "s00:c", tx_hash=h("c"), block_number=101, block_hash=h("bloco-100b"))
    op_c = journal.index.op("s00:c")
    assert op_c["closed"] and op_c["finalized"] and op_c["reorged"] and op_c["block_hash"] == h("bloco-100b")


def test_burn_consumes_nonce_of_open_op_only(journal):
    journal.append("SIGNED", "s00:a", **signed_fields(h("a"), nonce=4))
    burn = f"burn:{OP1}:4"
    with pytest.raises(JournalConflict):  # sem burns, o par está ocupado
        journal.append("SIGNED", burn, **signed_fields(h("burn"), nonce=4, to=OP1, operation="burn"))
    with pytest.raises(JournalError, match="burns"):
        journal.append("SIGNED", burn, **signed_fields(h("burn"), nonce=5, to=OP1, operation="burn", burns="s00:a"))
    journal.append("SIGNED", burn, **signed_fields(h("burn"), nonce=4, to=OP1, operation="burn", burns="s00:a"))
    journal.append("RECEIPT", burn, **receipt_fields(h("burn"), gas_used=21_000))
    with pytest.raises(JournalError, match="não queima"):
        journal.append("BURNED", "s00:a", sender=OP1, nonce=4, burn_op_id="s00:outra", burn_tx_hash=h("burn"))
    journal.append("BURNED", "s00:a", sender=OP1, nonce=4, burn_op_id=burn, burn_tx_hash=h("burn"))
    assert journal.open_ops() == []
    assert journal.index.nonce_owner(OP1, 4) == "s00:a"
    with pytest.raises(JournalConflict, match="encerrada"):
        journal.append("SIGNED", f"burn:{OP1}:4:bis", **signed_fields(h("burn2"), nonce=4, to=OP1,
                                                                       operation="burn", burns="s00:a"))


def test_history_from_other_sessions_is_checked(tmp_path):
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    with Journal.open_session(network, wal, "s00", secret_check=no_secret) as first:
        first.append("SIGNED", "s00:a", **signed_fields(h("a"), nonce=10))
        first.append("SIGNED", "s00:b", **signed_fields(h("b"), nonce=11))
        first.append("RECEIPT", "s00:b", **receipt_fields(h("b")))
    with Journal.open_session(network, wal, "s01", secret_check=no_secret) as second:
        assert second.directory == network / J.SESSIONS_DIR / "s01"
        assert second.index.max_signed_nonce(OP1) == 11
        with pytest.raises(JournalConflict):
            second.append("SIGNED", "s01:x", **signed_fields(h("x"), nonce=10))
        with pytest.raises(JournalConflict):
            second.append("SIGNED", "s00:a", **signed_fields(h("a2"), nonce=12))
        assert [(op["op_id"], op["session"]) for op in second.open_ops()] == [("s00:a", "s00")]
        second.append("SIGNED", "s01:x", **signed_fields(h("x"), nonce=12))
    entries = load_network_entries(network)
    assert [e["session"] for e in entries] == ["s00", "s00", "s00", "s01"]
    assert OpIndex.from_entries(entries).max_signed_nonce(OP1) == 12


# ---------------------------------------------------------------------------- área de pendentes e evidência
def test_raw_goes_to_results_only_with_receipt(tmp_path):
    results, wal = tmp_path / "results" / "hoodi" / "sessoes" / "s00", tmp_path / "artifacts" / "wal"
    tx_hash, raw = fake_raw("a")
    with Journal(results, wal, "s00", secret_check=no_secret) as jr:
        path = jr.wal_put(tx_hash, raw, op_id="s00:a")
        jr.append("SIGNED", "s00:a", **signed_fields(tx_hash))
        assert path.parent == wal and stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(wal.stat().st_mode) == 0o700
        assert jr.wal_get(tx_hash) == raw and jr.wal_hashes() == [tx_hash]
        assert jr.open_ops()[0]["wal"] is True

        def results_text() -> str:
            return "".join(p.read_text() for p in (tmp_path / "results").rglob("*") if p.is_file())

        assert raw[2:] not in results_text()  # assinado e sem recibo: fora de results/
        with pytest.raises(JournalError, match="outra transação"):
            jr.promote(tx_hash, rpc_receipt(h("outra")), rpc_header())
        with pytest.raises(JournalError, match="hash diferente"):
            jr.promote(tx_hash, rpc_receipt(tx_hash), rpc_header(block_hash=h("bloco-errado")))
        with pytest.raises(JournalError, match="número diferente"):
            jr.promote(tx_hash, rpc_receipt(tx_hash), rpc_header(number=101, block_hash=h("bloco-100")))
        assert raw[2:] not in results_text() and jr.wal_get(tx_hash) == raw

        written = jr.promote(tx_hash, rpc_receipt(tx_hash), rpc_header())
        assert written == {"tx": True, "receipt": True, "block": True}
        assert jr.wal_get(tx_hash) is None and not path.exists()
        assert jr.promote(tx_hash, rpc_receipt(tx_hash), rpc_header()) == {"tx": False, "receipt": False, "block": False}
        jr.append("RECEIPT", "s00:a", **receipt_fields(tx_hash))
        # recibo e cabeçalho da testemunha, no fechamento
        assert jr.record_receipt(rpc_receipt(tx_hash), source="witness") is True
        assert jr.record_receipt(rpc_receipt(tx_hash), source="witness") is False
        assert jr.record_block(rpc_header(), source="witness") is True
        assert jr.record_block(rpc_header(), source="witness") is False
    raw_dir = results / J.RAW_DIR
    txs = lines_of(raw_dir / J.RAW_TXS)
    assert txs == [{"tx_hash": tx_hash, "raw": raw, "op_id": "s00:a", "session": "s00"}]
    assert "0x" + keccak(bytes.fromhex(txs[0]["raw"][2:])).hex() == txs[0]["tx_hash"]  # o bruto se autentica
    receipts = lines_of(raw_dir / J.RAW_RECEIPTS)
    assert [(r["source"], r["tx_hash"]) for r in receipts] == [("send", tx_hash), ("witness", tx_hash)]
    blocks = lines_of(raw_dir / J.RAW_BLOCKS)
    assert [(b["source"], b["number"]) for b in blocks] == [("send", 100), ("witness", 100)]
    for block in blocks:
        assert not set(J.HEADER_LIST_FIELDS) & set(block["header"])
        assert block["header"]["baseFeePerGas"] == hex(GWEI)
    # reaberta, a sessão não duplica a evidência
    with Journal(results, wal, "s00", secret_check=no_secret) as jr:
        assert jr.record_receipt(rpc_receipt(tx_hash), source="witness") is False


def test_wal_put_checks_the_raw(journal):
    tx_hash, raw = fake_raw("b")
    with pytest.raises(JournalError, match="keccak256"):
        journal.wal_put(h("outro"), raw)
    legacy = "0xf8" + raw[4:]
    with pytest.raises(JournalError, match="tipo 2"):
        journal.wal_put("0x" + keccak(bytes.fromhex(legacy[2:])).hex(), legacy)
    with pytest.raises(JournalError, match="tx_hash"):
        journal.wal_put("0x12", raw)
    journal.wal_put(tx_hash, raw)
    journal.wal_put(tx_hash.upper().replace("0X", "0x"), raw.upper().replace("0X", "0x"))  # idempotente
    assert journal.wal_hashes() == [tx_hash]
    other_hash, _ = fake_raw("c")
    (journal.wal_dir / f"{other_hash}.json").write_text(json.dumps({"raw": "0x02aa"}))
    with pytest.raises(JournalError, match="já existe outro bruto"):
        journal.wal_put(other_hash, fake_raw("c")[1])
    with pytest.raises(JournalError, match="ausente"):
        journal.promote(fake_raw("d")[0], rpc_receipt(fake_raw("d")[0]), rpc_header())
    assert journal.wal_drop(tx_hash) is True and journal.wal_drop(tx_hash) is False


def test_wal_and_evidence_refuse_secrets(tmp_path):
    tx_hash, raw = fake_raw("s")
    with Journal(tmp_path / "s", tmp_path / "wal", "s", secret_check=no_secret) as jr:
        with pytest.raises(JournalSecretRefusal):
            jr.wal_put(tx_hash, raw, op_id=CANARY)
        assert jr.wal_hashes() == []
        jr.wal_put(tx_hash, raw)
        receipt = rpc_receipt(tx_hash)
        receipt["logs"] = [{"data": CANARY}]
        with pytest.raises(JournalSecretRefusal):
            jr.promote(tx_hash, receipt, rpc_header())
        assert jr.wal_get(tx_hash) == raw  # nada saiu da área de pendentes
        assert not (tmp_path / "s" / J.RAW_DIR / J.RAW_TXS).exists()


def test_real_signed_transaction_round_trip(tmp_path):
    wallet = Wallet.for_local_dev()
    policy = SigningPolicy(chain_id=31337, contract=None, allow_deploy=False,
                           funding_recipients=frozenset(wallet.addresses), max_gas_limit=30_000,
                           max_fee_per_gas_wei=10**10, max_fee_per_tx_wei=10**15, max_value_wei=10**18)
    signed = wallet.sign(wallet.owner, to=wallet.operators[0], data="0x", value_wei=10**16, gas=21_000, nonce=0,
                         max_fee_per_gas_wei=2 * GWEI, max_priority_fee_per_gas_wei=GWEI, policy=policy)
    raw_hex = "0x" + bytes(signed.raw).hex()
    with Journal(tmp_path / "s", tmp_path / "wal", "s", secret_check=wallet.secret_check) as jr:
        jr.wal_put(signed.tx_hash, raw_hex, op_id="s:fund")
        jr.append("SIGNED", "s:fund", **signed_fields(signed.tx_hash, sender=wallet.owner, to=wallet.operators[0],
                                                       value_wei=10**16, operation="transfer", chain_id=31337,
                                                       gas_limit=21_000))
        jr.promote(signed.tx_hash, rpc_receipt(signed.tx_hash), rpc_header())
    assert lines_of(tmp_path / "s" / J.RAW_DIR / J.RAW_TXS)[0]["raw"] == raw_hex.lower()


# ---------------------------------------------------------------------------- razão de gastos
def test_ledger_three_counters_and_internal_transfer_outside_fee_cap():
    ledger = SpendLedger(wallet_addresses=[OWNER, OP1])
    ledger.reserve("fund", gas_limit=21_000, max_fee_wei=GWEI, funding_wei=4 * 10**17)
    ledger.settle("fund", gas_used=21_000, effective_gas_price_wei=GWEI)
    ledger.reserve("op", gas_limit=50_000, max_fee_wei=3 * GWEI)
    totals = ledger.totals()
    assert totals["fees_confirmed_wei"] == 21_000 * GWEI
    assert totals["fees_reserved_wei"] == 150_000 * GWEI
    assert totals["funded_wei"] == 4 * 10**17 and totals["external_out_wei"] == 0
    # a transferência de 0,4 ETH não conta no teto de taxas (muito menor que ela)
    ledger.assert_within(max_total_fee_wei=10**15, max_tx_fee_wei=10**15, max_funding_wei=5 * 10**17, chain_id=CHAIN)
    with pytest.raises(BudgetExceeded, match="abastecimento"):
        ledger.assert_within(max_total_fee_wei=10**15, max_tx_fee_wei=10**15, max_funding_wei=3 * 10**17)
    with pytest.raises(BudgetExceeded, match="taxas"):
        ledger.assert_within(max_total_fee_wei=100_000 * GWEI, max_tx_fee_wei=10**15, max_funding_wei=10**18)
    with pytest.raises(BudgetExceeded, match="por transação"):
        ledger.assert_within(max_total_fee_wei=10**15, max_tx_fee_wei=100_000 * GWEI, max_funding_wei=10**18)
    # settle repetido (retomada) não soma duas vezes; status 0 não transfere
    ledger.settle("fund", gas_used=21_000, effective_gas_price_wei=GWEI)
    assert ledger.fees_confirmed_wei == 21_000 * GWEI
    ledger.reserve("fund2", gas_limit=21_000, max_fee_wei=GWEI, funding_wei=10**17)
    ledger.settle("fund2", gas_used=21_000, effective_gas_price_wei=GWEI, status=0)
    assert ledger.funded_wei == 4 * 10**17 and ledger.funding_reserved_wei == 0
    ledger.release("op")
    assert ledger.fees_reserved_wei == 0
    with pytest.raises(JournalError):
        ledger.reserve("fund", gas_limit=21_000, max_fee_wei=GWEI)
    with pytest.raises(JournalError):
        ledger.reserve("neg", gas_limit=-1, max_fee_wei=GWEI)


def test_ledger_external_out_has_zero_cap_and_hard_caps_apply():
    ledger = SpendLedger(wallet_addresses=[OWNER])
    ledger.add_external_out("fora", 1)
    with pytest.raises(BudgetExceeded, match="teto é zero"):
        ledger.assert_within(max_total_fee_wei=10**18, max_tx_fee_wei=10**18, max_funding_wei=10**18)
    big = SpendLedger()
    big.add_funding("f", 2 * 10**18)  # acima do teto de código da Hoodi (1,0 ETH)
    big.assert_within(max_total_fee_wei=10**19, max_tx_fee_wei=10**19, max_funding_wei=10**19)
    with pytest.raises(BudgetExceeded, match="teto máximo"):
        big.assert_within(max_total_fee_wei=10**19, max_tx_fee_wei=10**19, max_funding_wei=10**19, chain_id=CHAIN)


def test_ledger_try_reserve_rolls_back():
    ledger = SpendLedger()
    caps = dict(max_total_fee_wei=200_000 * GWEI, max_tx_fee_wei=160_000 * GWEI, max_funding_wei=0)
    ledger.try_reserve("a", gas_limit=50_000, max_fee_wei=3 * GWEI, **caps)
    with pytest.raises(BudgetExceeded):
        ledger.try_reserve("b", gas_limit=50_000, max_fee_wei=3 * GWEI, **caps)
    assert ledger.totals()["fees_reserved_wei"] == 150_000 * GWEI and ledger.totals()["ops_reserved"] == 1
    with pytest.raises(BudgetExceeded):  # substituição de "a" acima do teto: volta à reserva anterior
        ledger.try_reserve("a", gas_limit=50_000, max_fee_wei=4 * GWEI, **caps)
    assert ledger.fees_reserved_wei == 150_000 * GWEI


def test_ledger_rebuilt_from_all_journals_of_the_network(tmp_path):
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    with Journal.open_session(network, wal, "d0-fund", secret_check=no_secret) as jr:
        jr.append("SIGNED", "fund:op1", **signed_fields(h("f"), sender=OWNER, to=OP1, value_wei=10**17,
                                                         operation="transfer", gas_limit=21_000, nonce=0))
        jr.append("RECEIPT", "fund:op1", **receipt_fields(h("f"), gas_used=21_000, price=GWEI))
        jr.append("SIGNED", "self", **signed_fields(h("self"), sender=OWNER, to=OWNER, value_wei=5,
                                                     operation="transfer", gas_limit=21_000, nonce=1))
    with Journal.open_session(network, wal, "s00", secret_check=no_secret) as jr:
        jr.append("SIGNED", "s00:a", **signed_fields(h("a"), nonce=0))
        jr.append("REPLACED", "s00:a", tx_hash=h("a-r"), replaces=h("a"), sender=OP1, nonce=0, gas_limit=50_000,
                  max_fee_per_gas_wei=4 * GWEI, max_priority_fee_per_gas_wei=2 * GWEI, reason="x")
        jr.append("SIGNED", "s00:b", **signed_fields(h("b"), nonce=1))
        jr.append("RECEIPT", "s00:b", **receipt_fields(h("b"), status=0))
        jr.append("SIGNED", "s00:c", **signed_fields(h("c"), nonce=2))
        jr.append("SIGNED", f"burn:{OP1}:2", **signed_fields(h("burn"), nonce=2, to=OP1, operation="burn",
                                                              burns="s00:c", gas_limit=21_000))
        jr.append("RECEIPT", f"burn:{OP1}:2", **receipt_fields(h("burn"), gas_used=21_000, price=GWEI))
        jr.append("BURNED", "s00:c", sender=OP1, nonce=2, burn_op_id=f"burn:{OP1}:2", burn_tx_hash=h("burn"))
        jr.append("SIGNED", "s00:d", **signed_fields(h("d"), nonce=3))
        jr.append("RECEIPT", "s00:d", **receipt_fields(h("d")))
        jr.append("REORGED", "s00:d", tx_hash=h("d"), old_block_hash=h("bloco-100"), new_block_hash=None)
    ledger = SpendLedger.from_network(network, wallet_addresses=[OWNER, OP1])
    totals = ledger.totals()
    assert totals["fees_confirmed_wei"] == 21_000 * GWEI + 30_000 * 2 * GWEI + 21_000 * GWEI
    # "self" (21.000 × 3), "s00:a" no pico da substituta (50.000 × 4) e "s00:d" reaberta (50.000 × 3)
    assert totals["fees_reserved_wei"] == 21_000 * 3 * GWEI + 50_000 * 4 * GWEI + 50_000 * 3 * GWEI
    assert totals["funded_wei"] == 10**17 and totals["external_out_wei"] == 0
    # sem a lista de contas, a transferência vai para o lado seguro: saída
    assert SpendLedger.from_network(network).external_out_wei == 10**17


# ---------------------------------------------------------------------------- manifesto
def make_tree(root: Path) -> None:
    (root / "sessoes" / "s00" / "raw").mkdir(parents=True)
    (root / "plano.json").write_text('{"a": 1}\n')
    (root / "sessoes" / "s00" / "journal.jsonl").write_text('{"x": 1}\n')
    (root / "sessoes" / "s00" / "raw" / "txs.jsonl").write_bytes(b"bruto\n")
    (root / ".manifesto.tmp").write_text("temporario")


def test_manifest_detects_changed_extra_and_missing(tmp_path):
    root = tmp_path / "testnet"
    make_tree(root)
    manifest = write_manifest(root)
    assert manifest == root.resolve() / J.MANIFEST_NAME
    lines = manifest.read_text().splitlines()
    assert [line.split("  ", 1)[1] for line in lines] == ["plano.json", "sessoes/s00/journal.jsonl", "sessoes/s00/raw/txs.jsonl"]
    assert lines[0].split("  ")[0] == hashlib.sha256(b'{"a": 1}\n').hexdigest()
    assert verify_manifest(root) == []

    target = root / "sessoes" / "s00" / "raw" / "txs.jsonl"
    data = bytearray(target.read_bytes())
    data[0] ^= 0x01  # um byte
    target.write_bytes(bytes(data))
    assert verify_manifest(root) == ["alterado: sessoes/s00/raw/txs.jsonl"]
    target.write_bytes(b"bruto\n")
    (root / "sessoes" / "s00" / "extra.csv").write_text("a\n")
    assert verify_manifest(root) == ["a mais: sessoes/s00/extra.csv"]
    (root / "sessoes" / "s00" / "extra.csv").unlink()
    (root / "plano.json").unlink()
    assert verify_manifest(root) == ["faltando: plano.json"]
    with open(manifest, "a") as handle:
        handle.write("linha torta\n")
    assert "linha 4 do manifesto malformada" in verify_manifest(root)
    manifest.unlink()
    assert verify_manifest(root) == [f"manifesto ausente: {J.MANIFEST_NAME}"]


def test_manifest_with_base_exclude_and_shasum(tmp_path):
    root = tmp_path / "testnet"
    make_tree(root)
    (root / "sessoes" / "s00" / "trava.lock").write_text("123")
    write_manifest(root / "sessoes" / "s00", base=root, exclude=("*.lock",))
    session_manifest = root / "sessoes" / "s00" / J.MANIFEST_NAME
    assert [l.split("  ")[1] for l in session_manifest.read_text().splitlines()] == [
        "sessoes/s00/journal.jsonl", "sessoes/s00/raw/txs.jsonl"]
    assert verify_manifest(root / "sessoes" / "s00", base=root, exclude=("*.lock",)) == []
    with pytest.raises(JournalError, match="base"):
        write_manifest(root, base=root / "sessoes")
    # o manifesto da raiz cobre o da sessão (que é arquivo como outro qualquer)
    write_manifest(root)
    assert verify_manifest(root) == []
    tool = shutil.which("shasum")
    if tool:  # formato compatível com `shasum -a 256 -c`, rodado de dentro da pasta
        done = subprocess.run([tool, "-a", "256", "-c", J.MANIFEST_NAME], cwd=root, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
    (root / "link").symlink_to(root / "plano.json")
    with pytest.raises(JournalError, match="simbólica"):
        write_manifest(root)


# ---------------------------------------------------------------------------- exemplo de esquema
def test_example_journal_follows_the_schema(tmp_path):
    entries, problems = scan_journal(EXAMPLE)
    assert problems == []
    assert {entry["session"] for entry in entries} == {"hoodi-s00"}
    events = {entry["event"] for entry in entries}
    assert set(OP_EVENTS) <= events  # todo evento de operação aparece no exemplo
    for name in ("SESSION_START", "SESSION_END", "PREFLIGHT", "RPC_SWITCH", "WITNESS_SUBSTITUTED", "EXTERNAL_IN",
                 "OWNER_EXTERNAL_USE", "CODE_CHANGE", "STOP", "READ", "RPC_FLOOR", "CLOCK", "ANOMALY"):
        assert name in events
    assert set(events) <= set(EVENT_FIELDS)
    marks = {mark for entry in entries for mark in entry.get("marks", [])}
    assert {"X1", "X2", "X4", "X5", "X9"} <= marks
    # o exemplo é um diário de verdade: abre como sessão, sem operação em aberto
    session = tmp_path / "hoodi" / "sessoes" / "hoodi-s00"
    session.mkdir(parents=True)
    shutil.copy(EXAMPLE, session / J.JOURNAL_NAME)
    with Journal(session, tmp_path / "wal", "hoodi-s00", secret_check=no_secret) as jr:
        assert jr.open_ops() == []
        assert len(jr.index.ops()) == 9
    signed = {e["op_id"]: e for e in entries if e["event"] == "SIGNED"}
    receipts = [e for e in entries if e["event"] == "RECEIPT"]
    wallet = {signed["hoodi-fund:d1:operator1"]["sender"], signed["hoodi-fund:d1:operator1"]["to"],
              signed["hoodi-s00:u01:04"]["sender"]}
    ledger = SpendLedger.from_network(tmp_path / "hoodi", wallet_addresses=wallet)
    assert ledger.fees_confirmed_wei == sum(r["gas_used"] * r["effective_gas_price_wei"] for r in receipts)
    assert ledger.fees_reserved_wei == 0 and ledger.external_out_wei == 0
    assert ledger.funded_wei == signed["hoodi-fund:d1:operator1"]["value_wei"]
    text = EXAMPLE.read_text()
    assert "http" not in text  # pontos RPC só como host (B5)
    assert not Wallet.for_local_dev().secret_check(text)


def test_module_does_not_import_config_or_wallet():
    code = ("import sys, irisauth.chain.journal; "
            "bad = [m for m in ('irisauth.config', 'irisauth.chain.wallet', 'irisauth.chain.client') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT,
                          env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")})
    assert done.returncode == 0, done.stdout + done.stderr


# ---------------------------------------------------------------------------- lote C (G2): pendências do lote B
#: Separadores que o JSON escapa (\n, \t, \r): sem desfazer o escape, a letra cola na palavra seguinte.
ESCAPED_SEPARATORS = ["\n", ",\n", "\t", "\r\n"]


def _promote_ready(jr: Journal, label: str) -> tuple[str, dict, dict]:
    tx_hash, raw = fake_raw(label)
    jr.wal_put(tx_hash, raw, op_id=f"{jr.session_id}:{label}")
    return tx_hash, rpc_receipt(tx_hash), rpc_header()


@pytest.mark.parametrize("separator", ESCAPED_SEPARATORS, ids=["lf", "virgula_lf", "tab", "crlf"])
def test_mnemonic_split_by_json_escaped_separators_is_refused_by_every_writer(tmp_path, separator):
    """Trava B4: diário, evidência bruta (promote) e ``rpc.jsonl`` recusam a frase com quebra de linha ou tabulação."""
    wallet = Wallet.for_local_dev()
    joined = separator.join(HARDHAT_MNEMONIC.split())
    with Journal(tmp_path / "rede" / "sessoes" / "s", tmp_path / "wal", "s", secret_check=wallet.secret_check) as jr:
        with pytest.raises(JournalSecretRefusal):
            jr.append("NOTE", text=f"erro {joined} fim")
        assert jr.path.read_bytes() == b""
        tx_hash, receipt, header = _promote_ready(jr, "b4")
        with pytest.raises(JournalSecretRefusal):
            jr.promote(tx_hash, dict(receipt, nota=joined), header)
        with pytest.raises(JournalSecretRefusal):
            jr.promote(tx_hash, receipt, dict(header, extraData=f"x {joined}"))
        assert not (jr.directory / J.RAW_DIR / J.RAW_TXS).exists() and jr.wal_get(tx_hash) is not None
        with pytest.raises(JournalSecretRefusal):
            jr.record_receipt(dict(receipt, nota=joined), source="testemunha")
        record = jr.rpc_recorder()
        with pytest.raises(JournalSecretRefusal):
            record({"kind": "error", "method": "eth_call", "message": joined})
        assert not (jr.directory / J.RPC_LOG_NAME).exists()
        # o caminho limpo segue gravando
        jr.append("NOTE", text="linha\nlimpa")
        assert jr.promote(tx_hash, receipt, header) == {"tx": True, "receipt": True, "block": True}
    data = b"".join(p.read_bytes() for p in (tmp_path / "rede").rglob("*.jsonl"))
    assert b"junk" not in data and b"test\\n" not in data and b"test\\t" not in data


def test_journal_checks_decoded_strings_even_with_a_naive_secret_check(tmp_path):
    """A conferência no diário não depende de ``secret_check`` desfazer escapes: os textos decodificados também passam."""
    secret = "frase\nsecreta\tcom\r\nescapes"
    naive = lambda text: secret in text  # noqa: E731 - procura só o texto cru
    with Journal(tmp_path / "s", tmp_path / "wal", "s", secret_check=naive) as jr:
        with pytest.raises(JournalSecretRefusal):
            jr.append("NOTE", text=f"antes {secret} depois")
        with pytest.raises(JournalSecretRefusal):
            jr.append("NOTE", text="ok", nested={"lista": ["a", secret]})
        record = jr.rpc_recorder()
        with pytest.raises(JournalSecretRefusal):
            record({"kind": "error", "detail": [secret]})
        assert jr.path.read_bytes() == b""
        jr.append("NOTE", text="frase secreta sem os separadores")


def _journal_with_damage(network: Path, wal: Path, damage: bytes | None) -> Path:
    with Journal.open_session(network, wal, "abastecimento-d0", secret_check=no_secret) as jr:
        jr.append("SIGNED", "fund:d0:a", **signed_fields(h("fund-a"), sender=OWNER, to=OP1, value_wei=3 * 10**17))
        jr.append("NOTE", text="depois")
    path = network / "sessoes" / "abastecimento-d0" / J.JOURNAL_NAME
    if damage is not None:
        lines = path.read_bytes().split(b"\n")
        lines[0] = lines[0].replace(b'"SIGNED"', damage) if damage.startswith(b'"') else damage
        path.write_bytes(b"\n".join(lines))
    return path


@pytest.mark.parametrize("damage", [b'"SIGNEX"', b'"signed"', b"{linha que nao e json"],
                         ids=["evento_alterado", "evento_minusculo", "nao_json"])
def test_strict_history_refuses_a_damaged_middle_line(tmp_path, caplog, damage):
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    _journal_with_damage(network, wal, damage)
    with pytest.raises(JournalError, match="danificado"):
        load_network_entries(network, strict=True)
    with pytest.raises(JournalError, match="danificado"):
        Journal.open_session(network, wal, "s00", secret_check=no_secret, strict=True)
    with pytest.raises(JournalError, match="danificado"):
        SpendLedger.from_network(network, wallet_addresses=[OWNER, OP1], strict=True)
    # sem strict (relatório, ensaio): a linha é pulada com aviso, como antes
    with Journal.open_session(network, wal, "s00", secret_check=no_secret) as jr:
        assert not jr.index.signed("fund:d0:a")
    assert SpendLedger.from_network(network, wallet_addresses=[OWNER, OP1]).funded_wei == 0
    assert "ignorada" in caplog.text


def test_strict_history_reads_an_intact_network(tmp_path):
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    _journal_with_damage(network, wal, None)
    with Journal.open_session(network, wal, "s00", secret_check=no_secret, strict=True) as jr:
        assert jr.index.signed("fund:d0:a")
    ledger = SpendLedger.from_network(network, wallet_addresses=[OWNER, OP1], strict=True)
    assert ledger.funding_reserved_wei == 3 * 10**17


def test_unknown_event_with_op_id_is_a_schema_problem():
    entry = {"v": 1, "seq": 1, "session": "s", "event": "SIGNEX", "op_id": "s:a", "ts": "x", "wall_ns": 1, "mono_ns": 1}
    assert any("desconhecido com op_id" in p for p in validate_entry(entry))
    assert validate_entry(dict(entry, op_id=None)) == []


def test_unknown_event_with_op_id_is_not_written(journal):
    with pytest.raises(JournalError, match="desconhecido com op_id"):
        journal.append("SIGNEX", "s00:a", **signed_fields(h("a")))
    assert journal.path.read_bytes() == b""


def test_strict_history_accepts_torn_tails_marked_or_not(tmp_path):
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    with Journal.open_session(network, wal, "s01", secret_check=no_secret) as jr:
        jr.append("NOTE", text="antes da queda")
    torn = network / "sessoes" / "s01" / J.JOURNAL_NAME
    with open(torn, "ab") as handle:  # queda no meio da escrita, ainda sem a marca TORN_LINE
        handle.write(b'{"v":1,"seq":2,"session":"s01","event":"SIG')
    assert [e["event"] for e in load_network_entries(network, strict=True)] == ["NOTE"]
    # a retomada da própria sessão segue: o diário repara a cauda e grava a marca
    with Journal.open_session(network, wal, "s01", secret_check=no_secret, strict=True) as jr:
        jr.append("NOTE", text="depois da queda")
    assert [e["event"] for e in load_network_entries(network, strict=True)] == ["NOTE", "TORN_LINE", "NOTE"]
    # linha inteira sem a quebra final (só faltou o \n): vale, como na reabertura
    with Journal.open_session(network, wal, "s02", secret_check=no_secret) as jr:
        jr.append("SIGNED", "s02:a", **signed_fields(h("s02-a")))
    whole = network / "sessoes" / "s02" / J.JOURNAL_NAME
    whole.write_bytes(whole.read_bytes().rstrip(b"\n"))
    strict = load_network_entries(network, strict=True)
    assert [e["op_id"] for e in strict if e["event"] == "SIGNED"] == ["s02:a"]
    with Journal.open_session(network, wal, "s03", secret_check=no_secret, strict=True) as jr:
        assert jr.index.signed("s02:a")


def test_receipt_journal_sorting_first_by_name_still_follows_its_signed_line(tmp_path):
    """Pendência 29: o diário de retomada cujo nome vem antes na ordem de caminho não põe o RECEIPT antes do SIGNED."""
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    with Journal.open_session(network, wal, "s00", secret_check=no_secret) as jr:
        jr.append("SIGNED", "s00:a", **signed_fields(h("a"), nonce=4))
    with Journal.open_session(network, wal, "a-retomada", secret_check=no_secret) as jr:  # nome antes de "s00"
        jr.append("RECEIPT", "s00:a", **receipt_fields(h("a")))
    assert [p.parent.name for p in J.journal_paths(network)] == ["a-retomada", "s00"]
    entries = load_network_entries(network, strict=True)
    assert [e["event"] for e in entries] == ["SIGNED", "RECEIPT"]
    ledger = SpendLedger.from_network(network, wallet_addresses=[OP1], strict=True)
    assert ledger.fees_confirmed_wei == 30_000 * 2 * GWEI and ledger.fees_reserved_wei == 0
    with Journal.open_session(network, wal, "s01", secret_check=no_secret, strict=True) as jr:
        assert jr.open_ops() == []


def test_network_merge_never_reorders_lines_of_one_file(tmp_path):
    """Junção pelo relógio de parede: com o relógio voltando dentro de um arquivo, a ordem dele (seq) fica."""
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    walls = {"a": [100, 50, 300], "b": [60, 200]}
    for name, values in walls.items():
        with Journal.open_session(network, wal, name, secret_check=no_secret) as jr:
            for index in range(len(values)):
                jr.append("NOTE", text=f"{name}{index}")
        path = network / "sessoes" / name / J.JOURNAL_NAME
        rows = lines_of(path)
        for row, wall in zip(rows, values):
            row["wall_ns"] = wall
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    texts = [e["text"] for e in load_network_entries(network, strict=True)]
    assert texts == ["b0", "a0", "a1", "b1", "a2"]
    assert [t for t in texts if t.startswith("a")] == ["a0", "a1", "a2"]
    # empate no relógio: fica a ordem de caminho
    for name in ("a", "b"):
        path = network / "sessoes" / name / J.JOURNAL_NAME
        rows = lines_of(path)
        for row in rows:
            row["wall_ns"] = 7
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert [e["text"] for e in load_network_entries(network)] == ["a0", "a1", "a2", "b0", "b1"]


# ------------------------------------------------------------------ devolução à dona fora do abastecimento (19)
def _transfer(tx_label: str, *, sender: str, to: str, value: int, nonce: int = 0) -> dict:
    return signed_fields(h(tx_label), sender=sender, to=to, value_wei=value, nonce=nonce, gas_limit=21_000,
                         operation="transfer")


def test_return_to_owner_has_its_own_counter_outside_funding_and_hard_caps(tmp_path):
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    from irisauth.chain.networks import HARD_CAPS

    hard = HARD_CAPS[CHAIN].max_funding_wei
    near = hard - 10**15  # abastecimento perto do teto máximo do código
    with Journal.open_session(network, wal, "abastecimento-d0", secret_check=no_secret) as jr:
        jr.append("SIGNED", "fund:d0:op1", **_transfer("f1", sender=OWNER, to=OP1, value=near))
        jr.append("RECEIPT", "fund:d0:op1", **receipt_fields(h("f1"), gas_used=21_000))
    with Journal.open_session(network, wal, "devolucao", secret_check=no_secret) as jr:
        jr.append("SIGNED", "sweep:operator1:1", **_transfer("s1", sender=OP1, to=OWNER, value=near - 10**14))
        jr.append("RECEIPT", "sweep:operator1:1", **receipt_fields(h("s1"), gas_used=21_000))
        jr.append("SIGNED", "sweep:holder1:1", **_transfer("s2", sender=HOLDER, to=OWNER, value=5 * 10**14))
    wallet = [OWNER, OP1, HOLDER]
    ledger = SpendLedger.from_network(network, wallet_addresses=wallet, owner=OWNER, strict=True)
    totals = ledger.totals()
    assert totals["funded_wei"] == near and totals["funding_reserved_wei"] == 0
    assert totals["returned_wei"] == near - 10**14 and totals["return_reserved_wei"] == 5 * 10**14
    assert totals["external_out_wei"] == 0
    assert {"fees_confirmed_wei", "fees_reserved_wei", "fees_total_wei", "funded_wei", "funding_reserved_wei",
            "external_out_wei", "ops_settled", "ops_reserved"} <= set(totals)
    ledger.assert_within(max_total_fee_wei=10**16, max_tx_fee_wei=10**15, max_funding_wei=near, chain_id=CHAIN)
    # sem a dona (comportamento anterior), a devolução conta como abastecimento e passa do teto
    old = SpendLedger.from_network(network, wallet_addresses=wallet)
    assert old.funded_wei == near + near - 10**14 and old.returned_wei == 0
    with pytest.raises(BudgetExceeded):
        old.assert_within(max_total_fee_wei=10**16, max_tx_fee_wei=10**15, max_funding_wei=near, chain_id=CHAIN)
    # a dona mandando a outra conta continua abastecimento; de uma conta a outra que não é a dona, também
    assert ledger._classify(OWNER, OP1, 1) == "funding"  # noqa: SLF001
    assert ledger._classify(OP1, HOLDER, 1) == "funding"  # noqa: SLF001
    assert ledger._classify(OP1, OWNER, 1) == "return"  # noqa: SLF001
    assert ledger._classify(addr("fora"), OWNER, 1) == "funding"  # noqa: SLF001 - remetente fora da carteira
    assert ledger._classify(OP1, addr("fora"), 1) == "external"  # noqa: SLF001


def test_try_reserve_of_a_noted_return_is_not_refused_by_the_funding_cap():
    wallet = [OWNER, OP1, HOLDER]
    caps = dict(max_total_fee_wei=10**16, max_tx_fee_wei=10**15, max_funding_wei=10**17, chain_id=CHAIN)
    ledger = SpendLedger(wallet_addresses=wallet, owner=OWNER)
    ledger.try_reserve("fund:a", gas_limit=21_000, max_fee_wei=GWEI, funding_wei=10**17 - 10**12, **caps)
    ledger.settle("fund:a", gas_used=21_000, effective_gas_price_wei=GWEI)
    # sem anotação, a reserva antes da assinatura não vê os endereços: vale como abastecimento (lado seguro)
    with pytest.raises(BudgetExceeded, match="abastecimento"):
        ledger.try_reserve("sweep:x:1", gas_limit=21_000, max_fee_wei=GWEI, funding_wei=9 * 10**16, **caps)
    assert ledger.funding_reserved_wei == 0 and ledger.fees_reserved_wei == 0  # desfeita
    ledger.note_transfer("sweep:x:1", sender=OP1, to=OWNER)
    ledger.try_reserve("sweep:x:1", gas_limit=21_000, max_fee_wei=GWEI, funding_wei=9 * 10**16, **caps)
    assert ledger.return_reserved_wei == 9 * 10**16 and ledger.funding_reserved_wei == 0
    # o remetente também pode informar os endereços direto
    ledger.try_reserve("sweep:y:1", gas_limit=21_000, max_fee_wei=GWEI, funding_wei=10**16, sender=HOLDER, to=OWNER,
                       **caps)
    ledger.settle("sweep:x:1", gas_used=21_000, effective_gas_price_wei=GWEI)
    ledger.settle("sweep:y:1", gas_used=21_000, effective_gas_price_wei=GWEI, status=0)  # revertida: nada voltou
    assert ledger.returned_wei == 9 * 10**16 and ledger.return_reserved_wei == 0
    assert ledger.funded_wei == 10**17 - 10**12
    # o abastecimento segue preso ao teto
    with pytest.raises(BudgetExceeded, match="abastecimento"):
        ledger.try_reserve("fund:b", gas_limit=21_000, max_fee_wei=GWEI, funding_wei=10**12 + 1, **caps)


def test_signed_line_reclassifies_a_reserved_return_and_reorg_reopens_it():
    ledger = SpendLedger(wallet_addresses=[OWNER, OP1], owner=OWNER)
    ledger.reserve("sweep:a", gas_limit=21_000, max_fee_wei=GWEI, funding_wei=10**16)  # antes da assinatura
    assert ledger.funding_reserved_wei == 10**16
    entry = dict(event="SIGNED", op_id="sweep:a", **_transfer("sa", sender=OP1, to=OWNER, value=10**16))
    ledger.apply(entry)
    assert ledger.funding_reserved_wei == 0 and ledger.return_reserved_wei == 10**16
    ledger.apply(dict(event="RECEIPT", op_id="sweep:a", **receipt_fields(h("sa"), gas_used=21_000)))
    assert ledger.returned_wei == 10**16
    ledger.apply(dict(event="REORGED", op_id="sweep:a", tx_hash=h("sa"), old_block_hash=h("bloco-100"),
                      new_block_hash=None))
    assert ledger.returned_wei == 0 and ledger.return_reserved_wei == 10**16 and ledger.funding_reserved_wei == 0


# ------------------------------------------------------------------ promote sem o pendente (61)
def test_promote_after_a_crash_uses_the_raw_already_in_another_session(tmp_path):
    """Queda entre ``promote`` (bruto em ``raw/`` da sessão, pendente apagado) e a linha RECEIPT: a retomada avulsa fecha."""
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    with Journal.open_session(network, wal, "s00", secret_check=no_secret) as jr:
        tx_hash, receipt, header = _promote_ready(jr, "queda")
        jr.append("SIGNED", "s00:queda", **signed_fields(tx_hash))
        jr.append("SENT", "s00:queda", tx_hash=tx_hash)
        assert jr.promote(tx_hash, receipt, header)["tx"] is True  # e aqui o processo cai, antes do RECEIPT
    assert jr.wal_get(tx_hash) is None
    with Journal.open_session(network, wal, "x-retomada-20261116T000000Z", secret_check=no_secret, strict=True) as rx:
        assert [op["op_id"] for op in rx.open_ops()] == ["s00:queda"]
        written = rx.promote(tx_hash, receipt, header, source="retomada")
        assert written == {"tx": False, "receipt": True, "block": True}
        rx.append("RECEIPT", "s00:queda", **receipt_fields(tx_hash), resumed=True)
        assert not (rx.directory / J.RAW_DIR / J.RAW_TXS).exists()  # o bruto não se repete
        assert rx.open_ops() == []
        # idempotente
        assert rx.promote(tx_hash, receipt, header, source="retomada") == {"tx": False, "receipt": False, "block": False}
    ledger = SpendLedger.from_network(network, wallet_addresses=[OP1], strict=True)
    assert ledger.fees_reserved_wei == 0 and ledger.fees_confirmed_wei > 0


def test_promote_without_the_raw_anywhere_still_refuses(tmp_path):
    network, wal = tmp_path / "hoodi", tmp_path / "wal"
    with Journal.open_session(network, wal, "s00", secret_check=no_secret) as jr:
        tx_hash, raw = fake_raw("sumido")
        jr.append("SIGNED", "s00:sumido", **signed_fields(tx_hash))
    # outra sessão tem uma linha com o mesmo hash, mas um bruto que não o reproduz: não vale
    other = network / "sessoes" / "s01" / J.RAW_DIR
    other.mkdir(parents=True)
    (other / J.RAW_TXS).write_text(json.dumps({"tx_hash": tx_hash, "raw": fake_raw("outro")[1]}) + "\n{ruim\n",
                                   encoding="utf-8")
    (network / "sessoes" / "s01" / J.JOURNAL_NAME).write_bytes(b"")
    with Journal.open_session(network, wal, "x-retomada-1", secret_check=no_secret) as rx:
        with pytest.raises(JournalError, match="ausente da área de pendentes"):
            rx.promote(tx_hash, rpc_receipt(tx_hash), rpc_header())
    # fora de <rede>/sessoes/<id> não há rede onde procurar: segue a recusa
    with Journal(tmp_path / "solta", wal, "solta", secret_check=no_secret) as loose:
        with pytest.raises(JournalError, match="ausente"):
            loose.promote(tx_hash, rpc_receipt(tx_hash), rpc_header())
