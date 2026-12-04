"""Fechamento, estado, conferência da evidência e cópia de segurança da campanha em testnet (SEM carteira).

Nada aqui carrega chave nem assina: o contexto da rede é aberto em ensaio (``PublicWallet``, guarda
com ``allow_send=False``), e ``backup`` nem abre rede (travas B6 e B7). Comandos (seção 2.6):

- ``finalize --network <rede> [--session N]`` (:func:`finalize`): para cada sessão, amostra
  ``finalized`` uma vez por slot (o mesmo hash em ``send`` e na testemunha, ``RpcGuard.finalized_agreement``)
  até cobrir a última transação ou até ``timing.finality_wait_s``; pede à testemunha o recibo de
  cada transação e compara ``blockHash``, ``status`` e ``gasUsed``: igual vira ``FINALIZED`` (com
  ``fin_ms``, de ``t0`` à amostra que cobriu o bloco); ``blockHash`` diferente vira ``REORGED`` (X6)
  e a inclusão nova é a definitiva; transação sumida vira ``REORGED`` com ``new_block_hash: null``
  (reabre a operação para ``reconcile``). Grava ``slots.csv`` (carimbos dos blocos da janela, lidos
  da testemunha), ``fechamento.json`` (saldos, razão de gastos, piso do RPC, finalidade) e sela o
  manifesto ``MANIFEST.sha256`` da sessão. Lista as entradas assinadas ainda sem recibo em toda a
  rede e sai com código 4 se houver (quem as resolve é ``reconcile`` ou ``unstick --burn-open``,
  com carteira);
- ``status --network <rede>`` (:func:`status`): estágio de cada sessão (encerrada, finalizada,
  selada), estágios fechados, entradas em aberto, brutos órfãos na área de pendentes e o estado da
  cópia de segurança (``CÓPIA SÓ NO MESMO DISCO`` até haver cópia em outro volume). Sai com 4 se
  houver entrada em aberto (padrão adotado: o mesmo código do fechamento);
- ``verify-evidence --network <rede> [--recheck]`` (:func:`verify_evidence`): diários pelo esquema,
  manifesto de cada sessão selada, ``PROTOCOLO.sha256`` e ``ADENDO.sha256``; todo bruto de
  ``raw/txs.jsonl`` reproduz o hash e traz o chain ID, o remetente e o nonce do diário; todo
  ``RECEIPT`` tem bruto, recibo (mesmo ``blockHash``, ``status`` e ``gasUsed``) e cabeçalho do bloco
  na evidência; com ``--recheck``, relê cada recibo definitivo na testemunha. Qualquer problema: código 1;
- ``backup --to <dir>`` (:func:`backup`): ``irisauth-testnet-<AAAAMMDDThhmmssZ>.tar`` sem compressão
  com ``results/testnet/``, ``blockchain/deployments/`` e as cópias congeladas ``execucoes/*_testnet*``
  (fora: ``secrets/`` e a área de brutos pendentes), mais ``<nome>.tar.sha256``; copia os dois para
  ``<dir>``, relê a cópia, confere o SHA-256 e, dentro do ``.tar`` copiado, o manifesto de cada
  sessão selada; acrescenta uma linha a ``results/testnet/backups.jsonl`` (hora, nome, SHA-256 e
  "outro volume" ou "mesmo disco", sem caminho).

Exemplo:
    from irisauth.testnet.config import load_config
    from irisauth.testnet.finalize import backup, verify_evidence
    cfg = load_config()
    report = verify_evidence(cfg.network_dir("hoodi"), chain_id=560048)
    backup(cfg, "/Volumes/Externo/irisauth")
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import statistics
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Sequence

from eth_utils import keccak, to_checksum_address

from irisauth.chain.journal import (
    JOURNAL_NAME,
    MANIFEST_NAME,
    RAW_BLOCKS,
    RAW_DIR,
    RAW_RECEIPTS,
    RAW_TXS,
    SESSIONS_DIR,
    Journal,
    OpIndex,
    durable_sync,
    load_network_entries,
    scan_journal,
    sync_directory,
    verify_manifest,
    write_manifest,
)
from irisauth.chain.networks import LOCAL_CHAIN_ID, SafetyRefusal

__all__ = [
    "BACKUPS_NAME",
    "FINALIZE_NAME",
    "SLOTS_NAME",
    "BackupError",
    "EvidenceReport",
    "backup",
    "command",
    "finalize",
    "open_operations",
    "session_dirs",
    "status",
    "verify_backup_tar",
    "verify_evidence",
    "write_json_atomic",
]

#: Registro das cópias de segurança (uma linha por cópia, sem caminho).
BACKUPS_NAME: Final[str] = "backups.jsonl"
#: Resumo do fechamento de uma sessão.
FINALIZE_NAME: Final[str] = "fechamento.json"
#: Registro de slots da janela da sessão (``number``, ``timestamp``).
SLOTS_NAME: Final[str] = "slots.csv"
#: Cabeçalhos por segundo pedidos à testemunha no registro de slots (5.4: cerca de 600 a 2 por segundo).
_HEADER_RATE_PUBLIC: Final[float] = 2.0
#: Maior janela de slots lida num fechamento (a sessão inteira cabe com folga).
_MAX_SLOT_HEADERS: Final[int] = 3_000
_EXIT_OK: Final[int] = 0
_EXIT_ERROR: Final[int] = 1
_EXIT_OPEN: Final[int] = 4

OutFn = Callable[[str], None]


class BackupError(SafetyRefusal):
    """Cópia de segurança recusada ou não conferida (destino dentro da evidência, SHA-256 diferente...)."""


def _utc(ts: float | None = None) -> str:
    moment = datetime.fromtimestamp(ts, tz=timezone.utc) if ts is not None else datetime.now(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _hex_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 16) if value.lower().startswith("0x") else int(value)
        except ValueError:
            return None
    return None


def write_json_atomic(path: str | os.PathLike[str], document: Any) -> Path:
    """Grava JSON por arquivo temporário na mesma pasta, sincroniza e troca com ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(document, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n").encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            durable_sync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    sync_directory(target.parent)
    return target


def _write_text_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            durable_sync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    sync_directory(path.parent)


def _append_line(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
        durable_sync(fd)
    finally:
        os.close(fd)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[int]]:
    """Linhas JSON de um arquivo da evidência bruta e os números das linhas ilegíveis."""
    if not path.exists():
        return [], []
    good, bad = [], []
    for number, raw in enumerate(path.read_bytes().split(b"\n"), start=1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            bad.append(number)
            continue
        if isinstance(item, dict):
            good.append(item)
        else:
            bad.append(number)
    return good, bad


def session_dirs(network_dir: str | os.PathLike[str]) -> list[Path]:
    """Pastas de sessão (``<rede>/sessoes/<id>``) que têm diário, em ordem de nome."""
    base = Path(network_dir) / SESSIONS_DIR
    if not base.is_dir():
        return []
    return sorted(path for path in base.iterdir() if path.is_dir() and (path / JOURNAL_NAME).is_file())


def open_operations(network_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Operações assinadas ou enviadas sem recibo (nem nonce consumido) em todos os diários da rede."""
    index = OpIndex.from_entries(load_network_entries(network_dir))
    return index.open_ops()


def _session_id_for(plan: Mapping[str, Any] | None, index: int) -> str:
    for session in (plan or {}).get("sessions", []):
        if int(session.get("index", -1)) == int(index):
            return str(session["id"])
    return f"s{int(index):02d}"


# ---------------------------------------------------------------------------- fechamento
@dataclass
class _Sample:
    number: int
    hash: str
    wall_ns: int
    operators: tuple[str, ...] = ()


def _conference_role(guard: Any) -> str:
    try:
        return guard.conference_role()
    except SafetyRefusal:
        return "send"  # nó local (um ponto só): a conferência é no próprio ponto


def _sample_finalized(ctx: Any) -> _Sample:
    """Uma amostra de ``finalized``: dois operadores com o mesmo hash (rede pública) ou o nó local."""
    if ctx.network.chain_id != LOCAL_CHAIN_ID:
        agreement = ctx.guard.finalized_agreement()
        return _Sample(int(agreement["number"]), str(agreement["hash"]).lower(), time.time_ns(),
                       tuple(agreement.get("operators") or ()))
    header = None
    try:
        header = ctx.guard.call("eth_getBlockByNumber", ["finalized", False])
    except Exception:  # noqa: BLE001 - nó local sem a etiqueta: finalidade imediata
        header = None
    if not isinstance(header, Mapping):
        header = ctx.guard.call("eth_getBlockByNumber", ["latest", False])
    return _Sample(int(_hex_int(header["number"]) or 0), str(header["hash"]).lower(), time.time_ns(), ("local",))


def _first_t0(entries: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for entry in entries:
        if entry.get("event") == "SENT" and entry.get("op_id") and entry.get("t0_wall_ns") is not None:
            out.setdefault(str(entry["op_id"]), int(entry["t0_wall_ns"]))
    return out


def _receipts_to_finalize(journal: Journal) -> list[dict[str, Any]]:
    """Última linha ``RECEIPT`` de cada operação deste diário ainda não finalizada (inclusão vigente)."""
    latest: dict[str, dict[str, Any]] = {}
    for entry in journal.entries():
        op_id = str(entry.get("op_id"))
        if entry.get("event") == "RECEIPT":
            latest[op_id] = dict(entry)
        elif entry.get("event") == "REORGED" and op_id in latest:
            if entry.get("new_block_hash") is None:
                latest.pop(op_id, None)  # transação sumida: a operação volta a ficar em aberto
            else:
                latest[op_id]["block_hash"] = entry["new_block_hash"]
                if entry.get("new_block_number") is not None:
                    latest[op_id]["block_number"] = entry["new_block_number"]
    targets = []
    for op_id, entry in latest.items():
        record = journal.index.op(op_id) or {}
        if record.get("finalized") or record.get("close_event") != "RECEIPT":
            continue
        targets.append(entry)
    return targets


def _slot_window(entries: Sequence[Mapping[str, Any]], receipts: Sequence[Mapping[str, Any]]) -> tuple[int, int] | None:
    blocks = [int(e["block_number"]) for e in entries if e.get("event") == "RECEIPT" and e.get("block_number") is not None]
    if not blocks:
        return None
    start = None
    for entry in entries:
        if entry.get("event") == "SESSION_START" and _hex_int(entry.get("head_number")) is not None:
            start = int(entry["head_number"])
            break
    first = min(blocks) if start is None else min(start, min(blocks))
    last = max(blocks)
    first = max(first, last - _MAX_SLOT_HEADERS + 1)
    return first, last


def _write_slots(ctx: Any, session_dir: Path, window: tuple[int, int], role: str, *, rate: float | None,
                 sleep: Callable[[float], None]) -> int:
    rows = []
    pause = 1.0 / rate if rate else 0.0
    for number in range(window[0], window[1] + 1):
        header = ctx.guard.call("eth_getBlockByNumber", [hex(number), False], role=role)
        if isinstance(header, Mapping):
            rows.append((number, _hex_int(header.get("timestamp"))))
        if pause:
            sleep(pause)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["number", "timestamp"])
    writer.writerows(rows)
    _write_text_atomic(session_dir / SLOTS_NAME, buffer.getvalue())
    return len(rows)


def finalize(
    ctx: Any,
    *,
    sessions: Sequence[str] | None = None,
    finalized_fn: Callable[[], Mapping[str, Any]] | None = None,
    wait_s: float | None = None,
    poll_s: float | None = None,
    header_rate: float | None = None,
    slots: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    out: OutFn | None = None,
) -> dict[str, Any]:
    """Fechamento de sessões (ver o docstring do módulo); não assina nem envia nada.

    Args:
        ctx: contexto da rede em ensaio (``open_context(..., execute=False)``).
        sessions: identificadores de sessão (padrão: todas as pastas de ``sessoes/``).
        finalized_fn: fonte de ``finalized`` (testes: "finalidade injetada"); devolve
            ``{"number", "hash"}``. Padrão: ``finalized_agreement`` (rede pública) ou o nó local.
        wait_s: espera máxima por ``finalized`` (padrão: ``timing.finality_wait_s``; 30 s no nó local).
        poll_s: intervalo entre amostras (padrão: um slot; 0,2 s no nó local).
        header_rate: cabeçalhos por segundo no registro de slots (padrão: 2 em rede pública).

    Returns:
        ``{"network", "sessions": {id: resumo}, "open": [op_id...]}``.
    """
    out = out or getattr(ctx, "out", print)
    if getattr(ctx, "execute", False):
        raise SafetyRefusal("finalize roda sem carteira: abra o contexto sem --execute")
    local = ctx.network.chain_id == LOCAL_CHAIN_ID
    network_dir = Path(ctx.network_dir)
    wanted = list(sessions) if sessions is not None else [p.name for p in session_dirs(network_dir)]
    wait = float(wait_s if wait_s is not None else (30.0 if local else ctx.network.timing.finality_wait_s))
    poll = float(poll_s if poll_s is not None else (0.2 if local else ctx.network.slot_seconds))
    rate = header_rate if header_rate is not None else (None if local else _HEADER_RATE_PUBLIC)
    role = _conference_role(ctx.guard)

    def sample() -> _Sample:
        if finalized_fn is not None:
            given = dict(finalized_fn())
            return _Sample(int(given["number"]), str(given.get("hash") or "").lower(), time.time_ns(), ("injetada",))
        return _sample_finalized(ctx)

    summaries: dict[str, Any] = {}
    for sid in wanted:
        directory = network_dir / SESSIONS_DIR / sid
        if not (directory / JOURNAL_NAME).is_file():
            raise SafetyRefusal(f"sessão {sid} sem diário em {network_dir.name}/{SESSIONS_DIR}")
        history = load_network_entries(network_dir)
        journal = Journal(directory, ctx.wal_dir, sid, secret_check=ctx.wallet.secret_check, history=history)
        try:
            summaries[sid] = _finalize_session(ctx, journal, sample=sample, wait=wait, poll=poll, rate=rate, role=role,
                                               slots=slots, sleep=sleep, out=out)
        finally:
            journal.close()
        write_manifest(directory)
        out(f"  sessão {sid}: {summaries[sid]['finalized']} finalizada(s), {summaries[sid]['reorged']} reorganizada(s), "
            f"{len(summaries[sid]['pending'])} à espera de finalized; manifesto selado")
    still_open = [op["op_id"] for op in open_operations(network_dir)]
    if still_open:
        out(f"ENTRADAS EM ABERTO ({len(still_open)}): {', '.join(still_open[:10])}"
            + (" ..." if len(still_open) > 10 else "")
            + " -> reconcile --execute e, se sobrar nonce assinado e não enviado, unstick --burn-open --execute")
    else:
        out("nenhuma entrada assinada sem recibo na rede")
    return {"network": ctx.name, "sessions": summaries, "open": still_open}


def _finalize_session(ctx: Any, journal: Journal, *, sample: Callable[[], _Sample], wait: float, poll: float,
                      rate: float | None, role: str, slots: bool, sleep: Callable[[float], None],
                      out: OutFn) -> dict[str, Any]:
    entries = journal.entries()
    targets = _receipts_to_finalize(journal)
    t0 = _first_t0(load_network_entries(ctx.network_dir))
    samples: list[_Sample] = []
    if targets:
        needed = max(int(e["block_number"]) for e in targets)
        deadline = time.monotonic() + wait
        while True:
            try:
                current = sample()
            except SafetyRefusal:
                raise
            except Exception as exc:  # noqa: BLE001 - falha temporária na amostra: tenta no slot seguinte
                current = None
                out(f"  amostra de finalized falhou ({type(exc).__name__}); nova tentativa no próximo slot")
            if current is not None:
                samples.append(current)
                if current.number >= needed:
                    break
            if time.monotonic() >= deadline:
                break
            sleep(poll)
    finalized_n = max((s.number for s in samples), default=None)
    done, reorged, pending, anomalies = 0, 0, [], []
    for entry in targets:
        op_id, tx_hash, block = str(entry["op_id"]), str(entry["tx_hash"]).lower(), int(entry["block_number"])
        if finalized_n is None or block > finalized_n:
            pending.append(op_id)
            continue
        witness = ctx.guard.call("eth_getTransactionReceipt", [tx_hash], role=role)
        if not isinstance(witness, Mapping):
            journal.append("REORGED", op_id, tx_hash=tx_hash, old_block_hash=str(entry["block_hash"]).lower(),
                           new_block_hash=None, source=role)
            reorged += 1
            continue
        new_hash = str(witness.get("blockHash") or "").lower()
        new_block = _hex_int(witness.get("blockNumber"))
        if new_hash != str(entry["block_hash"]).lower():
            header = ctx.guard.call("eth_getBlockByNumber", [hex(int(new_block)), False], role=role)
            journal.record_receipt(dict(witness), source=role)
            if isinstance(header, Mapping):
                journal.record_block(dict(header), source=role)
            journal.append("REORGED", op_id, tx_hash=tx_hash, old_block_hash=str(entry["block_hash"]).lower(),
                           new_block_hash=new_hash, new_block_number=new_block, source=role)
            reorged += 1
            block = int(new_block)
            if block > finalized_n:
                pending.append(op_id)
                continue
        else:
            journal.record_receipt(dict(witness), source=role)
        status = _hex_int(witness.get("status"))
        gas_used = _hex_int(witness.get("gasUsed"))
        if status != entry.get("status") or gas_used != entry.get("gas_used"):
            journal.append("ANOMALY", op_id, kind="recibo_divergente_na_testemunha", status_send=entry.get("status"),
                           status_witness=status, gas_send=entry.get("gas_used"), gas_witness=gas_used)
            anomalies.append(op_id)
        covering = next((s for s in samples if s.number >= block), samples[-1])
        fields: dict[str, Any] = {"tx_hash": tx_hash, "block_number": block, "block_hash": new_hash,
                                  "finalized_number": covering.number, "source": role}
        if op_id in t0:
            fields["fin_ms"] = round((covering.wall_ns - t0[op_id]) / 1e6, 3)
        journal.append("FINALIZED", op_id, **fields)
        done += 1
    slot_rows = 0
    window = _slot_window(entries, targets)
    if slots and window is not None:
        try:
            slot_rows = _write_slots(ctx, journal.directory, window, role, rate=rate, sleep=sleep)
        except Exception as exc:  # noqa: BLE001 - covariável: sem registro de slots o fechamento segue, marcado
            out(f"  registro de slots incompleto ({type(exc).__name__})")
    balances: dict[str, Any] = {}
    try:
        from irisauth.testnet.preflight import read_balances

        balances = read_balances(ctx.guard, list(ctx.wallet.addresses), confirm=ctx.network.chain_id != LOCAL_CHAIN_ID)
    except Exception as exc:  # noqa: BLE001 - saldos são covariável do fechamento
        balances = {"error": type(exc).__name__}
    from irisauth.chain.journal import SpendLedger

    # com a dona, a devolução (sweep) sai do abastecimento e vem em returned_wei / return_reserved_wei
    ledger = SpendLedger.from_network(ctx.network_dir, wallet_addresses=ctx.wallet.addresses,
                                      owner=getattr(ctx.wallet, "owner", None)).totals()
    floors = [float(e["ms"]) for e in entries if e.get("event") == "RPC_FLOOR" and e.get("ms") is not None]
    summary = {
        "session": journal.session_id, "network": ctx.name, "chain_id": ctx.network.chain_id, "finalized_at": _utc(),
        "finalized_sample": None if not samples else {"number": samples[-1].number, "hash": samples[-1].hash,
                                                      "operators": list(samples[-1].operators)},
        "samples": len(samples), "receipts": len(targets), "finalized": done, "reorged": reorged, "pending": pending,
        "anomalies": anomalies, "witness_role": role, "slots": slot_rows, "slot_window": list(window) if window else None,
        "balances": balances, "ledger": ledger,
        "rpc_floor_ms": {"n": len(floors), "median": statistics.median(floors) if floors else None},
    }
    journal.append("NOTE", None, text="fechamento", finalized=done, reorged=reorged, pending=len(pending))
    write_json_atomic(journal.directory / FINALIZE_NAME, summary)
    return summary


# ---------------------------------------------------------------------------- conferência da evidência
@dataclass
class EvidenceReport:
    """Resultado de :func:`verify_evidence` (``ok`` sem problema)."""

    network_dir: str
    sessions: list[str] = field(default_factory=list)
    sealed: list[str] = field(default_factory=list)
    unsealed: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    checked: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "sessions": self.sessions, "sealed": self.sealed, "unsealed": self.unsealed,
                "problems": self.problems, "checked": self.checked}


def _decode_raw(raw_hex: str) -> dict[str, Any]:
    from eth_account import Account
    from eth_account.typed_transactions import TypedTransaction
    from hexbytes import HexBytes

    raw = bytes(HexBytes(raw_hex))
    if raw[:1] != b"\x02":
        raise ValueError("não é transação tipo 2")
    tx = TypedTransaction.from_bytes(HexBytes(raw)).as_dict()
    return {"hash": "0x" + keccak(raw).hex(), "chain_id": int(tx["chainId"]), "nonce": int(tx["nonce"]),
            "sender": to_checksum_address(Account.recover_transaction(raw))}


def _check_sha_file(path: Path, problems: list[str], label: str) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            problems.append(f"{label}: linha malformada")
            continue
        digest, name = parts[0], parts[1].lstrip("*").strip()
        target = path.parent / name
        if not target.is_file():
            problems.append(f"{label}: {name} ausente")
        elif _sha256_file(target) != digest:
            problems.append(f"{label}: {name} com SHA-256 diferente do registrado")


def verify_evidence(
    network_dir: str | os.PathLike[str],
    *,
    chain_id: int,
    results_dir: str | os.PathLike[str] | None = None,
    recheck: bool = False,
    guard: Any = None,
    role: str | None = None,
    out: OutFn | None = None,
) -> EvidenceReport:
    """Confere a evidência de uma rede (ver o docstring do módulo); devolve o relato, sem levantar.

    Args:
        network_dir: ``<results>/<rede>`` (ou a pasta de um braço local).
        chain_id: chain ID esperado nos brutos.
        results_dir: ``<results>`` (para ``PROTOCOLO.sha256``; padrão: a pasta acima de ``network_dir``).
        recheck: relê cada recibo definitivo em ``guard`` (papel ``role``; padrão: a testemunha).
    """
    out = out or (lambda _text: None)
    base = Path(network_dir)
    report = EvidenceReport(network_dir=base.name)
    problems = report.problems
    results = Path(results_dir) if results_dir is not None else base.parent
    _check_sha_file(results / "PROTOCOLO.sha256", problems, "PROTOCOLO.sha256")
    _check_sha_file(base / "ADENDO.sha256", problems, "ADENDO.sha256")

    entries: list[dict[str, Any]] = []
    txs: dict[str, dict[str, Any]] = {}
    receipts: dict[str, list[dict[str, Any]]] = {}
    blocks: dict[str, dict[str, Any]] = {}
    for directory in session_dirs(base):
        sid = directory.name
        report.sessions.append(sid)
        found, issues = scan_journal(directory / JOURNAL_NAME)
        problems.extend(f"{sid}: diário: {text}" for text in issues)
        entries.extend(found)
        if (directory / MANIFEST_NAME).exists():
            report.sealed.append(sid)
            problems.extend(f"{sid}: manifesto: {text}" for text in verify_manifest(directory))
        elif any(e.get("event") == "SESSION_END" for e in found):
            report.unsealed.append(sid)
        for name, sink in ((RAW_TXS, "tx"), (RAW_RECEIPTS, "receipt"), (RAW_BLOCKS, "block")):
            items, bad = _read_jsonl(directory / RAW_DIR / name)
            problems.extend(f"{sid}: {RAW_DIR}/{name}: linha {n} ilegível" for n in bad)
            for item in items:
                if sink == "tx":
                    tx_hash = str(item.get("tx_hash", "")).lower()
                    try:
                        decoded = _decode_raw(str(item.get("raw", "")))
                    except Exception:  # noqa: BLE001 - bruto ilegível é problema da evidência
                        problems.append(f"{sid}: bruto {tx_hash[:12]}... ilegível")
                        continue
                    if decoded["hash"] != tx_hash:
                        problems.append(f"{sid}: o bruto de {tx_hash[:12]}... não reproduz o hash gravado")
                        continue
                    if decoded["chain_id"] != int(chain_id):
                        problems.append(f"{sid}: bruto {tx_hash[:12]}... com chain ID {decoded['chain_id']}")
                    txs[tx_hash] = decoded
                elif sink == "receipt":
                    receipt = item.get("receipt") or {}
                    receipts.setdefault(str(item.get("tx_hash", "")).lower(), []).append(receipt)
                else:
                    blocks[str(item.get("hash", "")).lower()] = item
    signed: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        if entry.get("event") in ("SIGNED", "REPLACED"):
            signed[str(entry["tx_hash"]).lower()] = entry
    for tx_hash, decoded in txs.items():
        line = signed.get(tx_hash)
        if line is None:
            problems.append(f"bruto {tx_hash[:12]}... sem linha SIGNED/REPLACED nos diários")
            continue
        if decoded["sender"].lower() != str(line.get("sender", "")).lower() or decoded["nonce"] != line.get("nonce"):
            problems.append(f"bruto {tx_hash[:12]}... com remetente ou nonce diferente do diário")
    definitive: dict[str, dict[str, Any]] = {}
    for entry in sorted(entries, key=lambda e: (e.get("wall_ns", 0), e.get("seq", 0))):
        op_id = entry.get("op_id")
        if entry.get("event") == "RECEIPT":
            definitive[str(op_id)] = {"op_id": op_id, "tx_hash": str(entry["tx_hash"]).lower(),
                                      "block_hash": str(entry["block_hash"]).lower(),
                                      "block_number": entry.get("block_number"), "status": entry.get("status"),
                                      "gas_used": entry.get("gas_used"), "session": entry.get("session")}
        elif entry.get("event") == "REORGED" and str(op_id) in definitive:
            if entry.get("new_block_hash") is None:
                definitive.pop(str(op_id), None)
            else:
                item = definitive[str(op_id)]
                item["block_hash"] = str(entry["new_block_hash"]).lower()
                item["block_number"] = entry.get("new_block_number", item["block_number"])
    for item in definitive.values():
        label = f"{item['op_id']} ({item['session']})"
        if item["tx_hash"] not in txs:
            problems.append(f"{label}: bruto ausente de raw/{RAW_TXS}")
        found = [r for r in receipts.get(item["tx_hash"], []) if str(r.get("blockHash", "")).lower() == item["block_hash"]]
        if not found:
            problems.append(f"{label}: recibo do bloco {item['block_hash'][:12]}... ausente de raw/{RAW_RECEIPTS}")
        elif any(_hex_int(r.get("status")) != item["status"] or _hex_int(r.get("gasUsed")) != item["gas_used"]
                 for r in found):
            problems.append(f"{label}: recibo gravado com status ou gasUsed diferente do diário")
        header = blocks.get(item["block_hash"])
        if header is None:
            problems.append(f"{label}: falta o cabeçalho do bloco {item['block_hash'][:12]}... em raw/{RAW_BLOCKS}")
        elif item["block_number"] is not None and int(header.get("number", -1)) != int(item["block_number"]):
            problems.append(f"{label}: cabeçalho com número diferente do recibo")
    report.checked = {"transactions": len(txs), "receipts": len(definitive), "blocks": len(blocks),
                      "sessions": len(report.sessions)}
    if recheck:
        if guard is None:
            problems.append("--recheck sem guarda de leitura")
        else:
            use = role or _conference_role(guard)
            rechecked = 0
            for item in definitive.values():
                try:
                    answer = guard.call("eth_getTransactionReceipt", [item["tx_hash"]], role=use)
                except Exception as exc:  # noqa: BLE001 - conferência que não conclui é problema
                    problems.append(f"{item['op_id']}: releitura falhou ({type(exc).__name__})")
                    continue
                rechecked += 1
                if not isinstance(answer, Mapping):
                    problems.append(f"{item['op_id']}: a testemunha não conhece o recibo")
                    continue
                if str(answer.get("blockHash", "")).lower() != item["block_hash"]:
                    problems.append(f"{item['op_id']}: a testemunha devolveu o recibo em outro bloco (blockHash diferente)")
                if _hex_int(answer.get("status")) != item["status"] or _hex_int(answer.get("gasUsed")) != item["gas_used"]:
                    problems.append(f"{item['op_id']}: a testemunha devolveu status ou gasUsed diferente")
            report.checked["rechecked"] = rechecked
    for text in problems[:50]:
        out(f"PROBLEMA: {text}")
    out(f"verify-evidence {base.name}: {len(report.sessions)} sessão(ões), {len(report.sealed)} selada(s), "
        f"{report.checked.get('transactions', 0)} bruto(s), {report.checked.get('receipts', 0)} recibo(s)"
        + (f", {report.checked.get('rechecked', 0)} relido(s) na testemunha" if recheck else "")
        + (": ÍNTEGRA" if report.ok else f": {len(problems)} PROBLEMA(S)"))
    return report


# ---------------------------------------------------------------------------- estado
def _read_backups(results_dir: Path) -> list[dict[str, Any]]:
    items, _bad = _read_jsonl(results_dir / BACKUPS_NAME)
    return items


def status(
    network_dir: str | os.PathLike[str],
    *,
    results_dir: str | os.PathLike[str],
    wal_dir: str | os.PathLike[str] | None = None,
    plan: Mapping[str, Any] | None = None,
    out: OutFn | None = None,
) -> dict[str, Any]:
    """Estado da rede a partir dos arquivos (sem rede e sem carteira); ver o docstring do módulo."""
    out = out or print
    base = Path(network_dir)
    results = Path(results_dir)
    rows = []
    last_finalize = None
    for directory in session_dirs(base):
        found, issues = scan_journal(directory / JOURNAL_NAME)
        start = next((e for e in found if e.get("event") == "SESSION_START"), {})
        end = next((e for e in reversed(found) if e.get("event") == "SESSION_END"), None)
        receipts = {e["op_id"] for e in found if e.get("event") == "RECEIPT"}
        finalized = {e["op_id"] for e in found if e.get("event") == "FINALIZED"}
        closing = directory / FINALIZE_NAME
        manifest = directory / MANIFEST_NAME
        sealed = manifest.exists()
        stale = sealed and (directory / JOURNAL_NAME).stat().st_mtime > manifest.stat().st_mtime + 1e-6
        if closing.exists():
            try:
                stamp = json.loads(closing.read_text(encoding="utf-8")).get("finalized_at")
            except ValueError:
                stamp = None
            if stamp and (last_finalize is None or stamp > last_finalize):
                last_finalize = stamp
        row = {"session": directory.name, "kind": start.get("kind"), "stage": start.get("stage"),
               "index": start.get("index"), "ended": end is not None,
               "end_reason": (end or {}).get("reason"), "degraded": bool((end or {}).get("degraded")),
               "receipts": len(receipts), "finalized": len(receipts & finalized), "sealed": sealed,
               "seal_stale": bool(stale), "journal_problems": len(issues)}
        rows.append(row)
        state = ("selada" if sealed and not stale else "selo desatualizado" if stale else "não selada")
        out(f"  {row['session']:<22} {str(row['kind'] or '-'):<10} {str(row['stage'] or '-'):<4} "
            f"{'encerrada (' + str(row['end_reason']) + ')' if row['ended'] else 'SEM SESSION_END'}"
            f"{' DEGRADADA' if row['degraded'] else ''}; recibos {row['receipts']}, finalizados {row['finalized']}; {state}")
    stages: dict[str, dict[str, int]] = {}
    by_id = {row["session"]: row for row in rows}
    expected: dict[str, list[str]] = {"d0": ["d0-fumaca", "d0-variantes"]}
    for session in (plan or {}).get("sessions", []):
        if session.get("kind") == "regular" and session.get("stage"):
            expected.setdefault(str(session["stage"]), []).append(str(session["id"]))
    for stage, ids in sorted(expected.items()):
        closed = [sid for sid in ids if sid in by_id and by_id[sid]["ended"] and by_id[sid]["sealed"]
                  and by_id[sid]["finalized"] == by_id[sid]["receipts"] and not by_id[sid]["seal_stale"]]
        stages[stage] = {"expected": len(ids), "closed": len(closed)}
        mark = "FECHADO" if len(closed) == len(ids) else "aberto"
        out(f"  estágio {stage}: {len(closed)}/{len(ids)} sessão(ões) encerradas, finalizadas e seladas ({mark})")
    open_ops = open_operations(base) if base.is_dir() else []
    for op in open_ops:
        out(f"  EM ABERTO: {op['op_id']} (sessão {op['session']}, nonce {op['nonce']})")
    orphans: list[str] = []
    if wal_dir is not None and Path(wal_dir).is_dir():
        open_hashes = {h for op in open_ops for h in op["tx_hashes"]}
        orphans = [path.stem for path in sorted(Path(wal_dir).glob("0x*.json")) if path.stem.lower() not in open_hashes]
        if orphans:
            out(f"  área de pendentes com {len(orphans)} bruto(s) fora das entradas em aberto (conferir com reconcile)")
    backups = _read_backups(results)
    other = [b for b in backups if b.get("medium") == "outro volume"]
    last = backups[-1] if backups else None
    backup_state = {"count": len(backups), "other_volume": len(other), "last": last, "after_last_finalize": None}
    if not backups:
        out("  cópia de segurança: NENHUMA")
    else:
        if not other:
            out("  CÓPIA SÓ NO MESMO DISCO")
        after = last_finalize is None or str(last.get("ts", "")) >= str(last_finalize)
        backup_state["after_last_finalize"] = after
        out(f"  última cópia de segurança: {last.get('ts')} ({last.get('medium')})"
            + ("" if after else "; ANTERIOR ao último finalize"))
    out(f"  entradas em aberto: {len(open_ops)}")
    return {"sessions": rows, "stages": stages, "open": [op["op_id"] for op in open_ops], "wal_outside_open": orphans,
            "backup": backup_state, "last_finalize": last_finalize}


# ---------------------------------------------------------------------------- cópia de segurança
def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _backup_sources(cfg: Any) -> list[tuple[Path, str]]:
    root = Path(cfg.root)
    deployments = Path(cfg.path("deployments"))
    sources = [(Path(cfg.results_dir), "results/testnet"), (deployments, "blockchain/deployments")]
    pinned = Path(cfg.path("pinned"))
    if not _inside(pinned, deployments):  # área de ensaio: o artefato fixado pode morar fora de deployments/
        sources.append((pinned, "blockchain/deployments/pinned"))
    frozen = root / "execucoes"
    if frozen.is_dir():
        for item in sorted(frozen.glob("*_testnet*")):
            if item.is_dir() and not item.is_symlink():
                sources.append((item, f"execucoes/{item.name}"))
    return sources


def _excluded(cfg: Any) -> list[Path]:
    return [Path(cfg.root) / "secrets", Path(cfg.path("wal"))]


def _build_tar(cfg: Any, target: Path) -> dict[str, Any]:
    excluded = _excluded(cfg)
    files = 0
    with tarfile.open(target, "w", format=tarfile.PAX_FORMAT) as tar:
        for source, arc_base in _backup_sources(cfg):
            if not source.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(source, followlinks=False):
                here = Path(dirpath)
                dirnames[:] = sorted(d for d in dirnames if not any(_inside(here / d, ex) for ex in excluded)
                                     and d != "secrets" and not (here / d).is_symlink())
                for name in sorted(filenames):
                    path = here / name
                    if path.is_symlink() or any(_inside(path, ex) for ex in excluded) or _inside(path, target.parent):
                        continue
                    arcname = f"{arc_base}/{path.relative_to(source).as_posix()}"
                    tar.add(str(path), arcname=arcname, recursive=False)
                    files += 1
    return {"files": files}


def verify_backup_tar(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Confere, dentro do ``.tar``, o manifesto de cada sessão selada; devolve ``{"sealed", "problems", "members"}``."""
    problems: list[str] = []
    sealed = 0
    with tarfile.open(path, "r") as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        names = sorted(members)
        if any("/secrets/" in f"/{n}" or n.startswith("secrets/") for n in names):
            problems.append("o .tar contém secrets/")
        for name in names:
            if not name.endswith(f"/{MANIFEST_NAME}") or f"/{SESSIONS_DIR}/" not in name:
                continue
            sealed += 1
            prefix = name[: -len(MANIFEST_NAME)]
            listed: dict[str, str] = {}
            for line in tar.extractfile(members[name]).read().decode("utf-8").splitlines():
                if line.strip():
                    digest, rel = line.split(None, 1)
                    listed[rel.lstrip("*").strip()] = digest
            present = {n[len(prefix):] for n in names if n.startswith(prefix) and n != name
                       and not any(part.startswith(".") for part in n[len(prefix):].split("/"))}
            for rel, digest in listed.items():
                member = members.get(prefix + rel)
                if member is None:
                    problems.append(f"{prefix}{rel}: faltando no .tar")
                    continue
                if hashlib.sha256(tar.extractfile(member).read()).hexdigest() != digest:
                    problems.append(f"{prefix}{rel}: SHA-256 diferente do manifesto")
            for rel in sorted(present - set(listed)):
                problems.append(f"{prefix}{rel}: a mais no .tar (fora do manifesto)")
    return {"sealed": sealed, "problems": problems, "members": len(names)}


def backup(cfg: Any, to: str | os.PathLike[str], *, now: datetime | None = None, out: OutFn | None = None) -> dict[str, Any]:
    """Cópia de segurança conferida (ver o docstring do módulo); levanta ``BackupError`` se não conferir."""
    out = out or print
    destination = Path(to).expanduser()
    for source, _arc in _backup_sources(cfg):
        if _inside(destination, source):
            raise BackupError("o destino da cópia está dentro da própria evidência: escolha outra pasta")
    if _inside(destination, Path(cfg.root) / "secrets"):
        raise BackupError("o destino da cópia não pode ficar em secrets/")
    destination.mkdir(parents=True, exist_ok=True)
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    name = f"irisauth-testnet-{moment.strftime('%Y%m%dT%H%M%SZ')}.tar"
    if (destination / name).exists():
        raise BackupError(f"{name} já existe no destino: nada foi sobrescrito")
    with tempfile.TemporaryDirectory(prefix="irisauth-backup-") as workdir:
        local = Path(workdir) / name
        built = _build_tar(cfg, local)
        digest = _sha256_file(local)
        sha_line = f"{digest}  {name}\n"
        (Path(workdir) / f"{name}.sha256").write_text(sha_line, encoding="utf-8")
        copy = destination / name
        shutil.copyfile(local, copy)
        shutil.copyfile(Path(workdir) / f"{name}.sha256", destination / f"{name}.sha256")
        for path in (copy, destination / f"{name}.sha256"):
            fd = os.open(path, os.O_RDONLY)
            try:
                durable_sync(fd)
            finally:
                os.close(fd)
        sync_directory(destination)
    copied = _sha256_file(copy)
    if copied != digest:
        raise BackupError(f"SHA-256 da cópia em {destination.name} diferente do original: cópia não conferida")
    if (destination / f"{name}.sha256").read_text(encoding="utf-8") != sha_line:
        raise BackupError("arquivo .sha256 da cópia diferente do original")
    inner = verify_backup_tar(copy)
    if inner["problems"]:
        raise BackupError("manifesto de sessão não confere dentro do .tar copiado: " + "; ".join(inner["problems"][:3]))
    reference = Path(cfg.results_dir) if Path(cfg.results_dir).exists() else Path(cfg.root)
    same = os.stat(destination).st_dev == os.stat(reference).st_dev
    medium = "mesmo disco" if same else "outro volume"
    line = {"ts": _utc(moment.timestamp()), "file": name, "sha256": digest, "bytes": copy.stat().st_size,
            "medium": medium, "sealed_sessions": inner["sealed"], "files": built["files"], "verified": True}
    _append_line(Path(cfg.results_dir) / BACKUPS_NAME, line)
    out(f"cópia de segurança: {name} (sha256 {digest}), {built['files']} arquivo(s), {inner['sealed']} sessão(ões) "
        f"selada(s) conferida(s) dentro do .tar; {medium}")
    if same:
        out("AVISO: destino no mesmo volume do repositório (CÓPIA SÓ NO MESMO DISCO): protege contra sobrescrita, "
            "não contra perda do disco")
    return {"file": name, "sha256": digest, "path": copy, "medium": medium, "sealed": inner["sealed"],
            "files": built["files"]}


# ---------------------------------------------------------------------------- linha de comando
def command(args: Any) -> int:
    """Entrada dos subcomandos ``finalize``, ``status``, ``verify-evidence`` e ``backup`` (sem carteira)."""
    cfg = args.cfg
    out = getattr(args, "out_fn", None) or print
    name = args.command
    if name == "backup":
        backup(cfg, args.to, out=out)
        return _EXIT_OK
    from irisauth.testnet.ops import open_context
    from irisauth.testnet.plan import load_plan, plan_path

    network = args.network
    cfg.network(network)
    if name == "status":
        plan = load_plan(cfg, network) if plan_path(cfg, network).exists() else None
        out(f"estado de {network}:")
        result = status(cfg.network_dir(network), results_dir=cfg.results_dir, wal_dir=cfg.wal_dir(network), plan=plan,
                        out=out)
        return _EXIT_OPEN if result["open"] else _EXIT_OK
    lock = name == "finalize"
    with open_context(cfg, network, execute=False, out=out, lock=lock,
                      allow_mainnet_history=bool(getattr(args, "allow_mainnet_history", False)),
                      allow_mainnet_unknown=bool(getattr(args, "allow_mainnet_unknown", False))) as ctx:
        if hasattr(out, "add_secret_check"):
            out.add_secret_check(ctx.wallet.secret_check)
        if name == "finalize":
            sessions = None
            if getattr(args, "session", None) is not None:
                sessions = [_session_id_for(ctx.plan, int(args.session))]
            result = finalize(ctx, sessions=sessions, out=out)
            return _EXIT_OPEN if result["open"] else _EXIT_OK
        if name == "verify-evidence":
            report = verify_evidence(ctx.network_dir, chain_id=ctx.chain_id, results_dir=cfg.results_dir,
                                     recheck=bool(getattr(args, "recheck", False)), guard=ctx.guard, out=out)
            return _EXIT_OK if report.ok else _EXIT_ERROR
    raise ValueError(f"subcomando desconhecido para finalize.py: {name}")  # pragma: no cover
