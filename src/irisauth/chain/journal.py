"""Diário de escrita antecipada, área de brutos pendentes, evidência bruta, razão de gastos e manifesto.

Este módulo guarda, em disco, tudo o que a campanha em testnet faz com transações, na ordem em
que faz, e é a base da retomada idempotente (seção 6.9 do projeto) e do relatório:

- ``Journal``: diário de UMA sessão (``<rede>/sessoes/<id>/journal.jsonl``), uma linha JSON por
  evento, com trava. ``append`` só devolve depois de ``flush`` e de sincronização física: no
  macOS, ``fcntl.fcntl(fd, fcntl.F_FULLFSYNC)`` (o ``os.fsync`` do macOS entrega os dados ao disco,
  mas não manda o disco esvaziar o próprio cache); se o sistema de arquivos recusar a chamada
  (``OSError``), cai para ``os.fsync``, grava ``SYNC_FALLBACK`` e marca ``sync_degraded``. Em outro
  sistema, ``os.fsync``. A linha ``SIGNED`` é gravada antes de ``t0``, portanto fora do cronômetro.
- **Área de brutos pendentes** (``wal_put``, ``wal_get``, ``wal_drop``): o bruto assinado ainda sem
  recibo fica em ``artifacts/testnet/<rede>/wal/`` (ignorado pelo Git e fora da cópia de
  segurança, trava B7), um arquivo por transação, com permissão 600. ``promote`` copia bruto,
  recibo e cabeçalho para ``raw/txs.jsonl``, ``raw/receipts.jsonl`` e ``raw/blocks.jsonl`` da
  sessão (versionados) e só então apaga o pendente: bruto sem recibo nunca vai para ``results/``.
- ``OpIndex``: estado de cada operação (``op_id``) reconstruído das linhas. O diário recusa, sem
  gravar nada, uma segunda linha ``SIGNED`` para o mesmo ``op_id`` e outro ``op_id`` com o mesmo
  par (remetente, nonce) (salvo a autotransferência que consome o nonce de uma operação aberta,
  ``burns``), e ``open_ops`` lista as operações assinadas ou enviadas sem recibo.
- ``SpendLedger``: razão de gastos com três contadores separados (trava A9): taxas (confirmadas e
  reservadas), abastecimento interno cumulativo e saída para fora da carteira (teto zero). A
  transferência interna NÃO consome o teto de taxas. Reconstruída de todos os diários da rede
  (``SpendLedger.from_network``), nunca de um arquivo próprio que uma pasta nova zeraria.
- ``write_manifest`` e ``verify_manifest``: ``MANIFEST.sha256`` no formato de ``shasum -a 256``
  (caminhos relativos à pasta do manifesto, ou a ``base``); a conferência acusa byte alterado,
  arquivo a mais e arquivo a menos.

Toda linha de diário, de evidência bruta e de ``rpc.jsonl`` passa antes por ``secret_check``
(``Wallet.secret_check``, trava B4), parâmetro obrigatório: linha com segredo é recusada com
``JournalSecretRefusal`` e nada é gravado; a mensagem nunca repete o texto recusado. A conferência
roda no texto serializado e também nos textos decodificados do documento (sem os escapes do JSON).

**Esquema das linhas (versão 1).** Envelope gravado pelo próprio diário: ``v`` (versão do
esquema), ``seq`` (1, 2, ... sem lacuna dentro do arquivo), ``session``, ``event``, ``op_id``
(``null`` em evento de sessão), ``ts`` (UTC, ISO 8601 com microssegundos), ``wall_ns``
(``time.time_ns``) e ``mono_ns`` (``time.monotonic_ns``). Os demais campos vêm do chamador; os
obrigatórios de cada evento conhecido estão em ``EVENT_FIELDS``. Evento desconhecido, em
maiúsculas, é aceito só com o envelope e sem ``op_id`` (para eventos novos de sessão das unidades
seguintes; com ``op_id`` seria uma linha de operação com o nome alterado, que sumiria do índice);
evento conhecido sem campo obrigatório, ou com campo de tipo errado, é recusado. Exemplo completo, com
todos os eventos e os campos opcionais que o relatório usa: ``tests/data/testnet_journal_exemplo.jsonl``.

Ciclo de uma operação: ``DRY_RUN`` (ensaio, nada assinado) | ``SIGNED`` -> ``SENT`` (uma linha por
tentativa; ``SEND_ERROR`` entre elas) -> ``REBROADCAST`` / ``CENSORED`` / ``REPLACED`` (substituta,
mesmo nonce, hash novo) -> ``RECEIPT`` (fecha a operação) -> ``REORGED`` / ``FINALIZED`` no
fechamento. ``REORGED`` com ``new_block_hash: null`` (transação sumida) reabre a operação.
``BURNED`` fecha uma operação assinada e nunca minerada cujo nonce foi consumido pela
autotransferência ``burn:<remetente>:<nonce>`` (linha ``SIGNED`` dela com ``burns: <op_id>``).

Depende só da biblioteca padrão, de ``eth_utils.keccak`` (para conferir que o bruto reproduz o
hash) e de ``irisauth.chain.networks``. Não importa ``irisauth.config`` nem a carteira.

Exemplo:
    from irisauth.chain.journal import Journal, SpendLedger
    journal = Journal.open_session(network_dir, wal_dir, "s00", secret_check=wallet.secret_check)
    journal.append("SESSION_START", network="hoodi", chain_id=560048)
    journal.wal_put(signed.tx_hash, "0x" + signed.raw.hex(), op_id="s00:u01:01")
    journal.append("SIGNED", "s00:u01:01", operation="register", sender=..., nonce=7, ...)
    ...
    journal.promote(tx_hash, receipt, header)
    journal.append("RECEIPT", "s00:u01:01", tx_hash=tx_hash, status=1, gas_used=..., ...)
    ledger = SpendLedger.from_network(network_dir, wallet_addresses=wallet.addresses)
"""
from __future__ import annotations

import fnmatch
import hashlib
import heapq
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, ClassVar, Final, Iterable, Mapping, Sequence

try:  # o projeto roda em macOS e Linux; sem fcntl (Windows) a sincronização usa só os.fsync
    import fcntl
except ImportError:  # pragma: no cover - plataforma fora do alvo
    fcntl = None  # type: ignore[assignment]

from eth_utils import keccak

from irisauth.chain.networks import BudgetExceeded, SafetyRefusal, assert_within_hard_caps

__all__ = [
    "SCHEMA_VERSION",
    "JOURNAL_NAME",
    "RAW_DIR",
    "RAW_TXS",
    "RAW_RECEIPTS",
    "RAW_BLOCKS",
    "RPC_LOG_NAME",
    "SESSIONS_DIR",
    "MANIFEST_NAME",
    "HEADER_LIST_FIELDS",
    "ENVELOPE_FIELDS",
    "OP_EVENTS",
    "SESSION_EVENTS",
    "EVENT_FIELDS",
    "SYNC_FULL",
    "SYNC_FSYNC",
    "SYNC_FALLBACK",
    "JournalError",
    "JournalConflict",
    "JournalSecretRefusal",
    "Journal",
    "OpIndex",
    "SpendLedger",
    "durable_sync",
    "journal_paths",
    "load_network_entries",
    "read_journal",
    "scan_journal",
    "strip_header",
    "sync_directory",
    "validate_entry",
    "verify_manifest",
    "write_manifest",
]

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------- constantes
#: Versão do esquema das linhas do diário (campo ``v``).
SCHEMA_VERSION: Final[int] = 1
#: Nome do diário dentro da pasta da sessão.
JOURNAL_NAME: Final[str] = "journal.jsonl"
#: Subpasta da evidência bruta e os três arquivos dela.
RAW_DIR: Final[str] = "raw"
RAW_TXS: Final[str] = "txs.jsonl"
RAW_RECEIPTS: Final[str] = "receipts.jsonl"
RAW_BLOCKS: Final[str] = "blocks.jsonl"
#: Registro por requisição do guarda de RPC (sem URL), na pasta da sessão.
RPC_LOG_NAME: Final[str] = "rpc.jsonl"
#: Subpasta das sessões dentro da pasta da rede (``results/testnet/<rede>/sessoes/<id>/``).
SESSIONS_DIR: Final[str] = "sessoes"
#: Nome do manifesto (formato de ``shasum -a 256``).
MANIFEST_NAME: Final[str] = "MANIFEST.sha256"
#: Listas tiradas do cabeçalho gravado em ``raw/blocks.jsonl`` (o arquivo não cresce com as
#: transações de terceiros; os demais campos, que entram no hash do bloco, ficam).
HEADER_LIST_FIELDS: Final[tuple[str, ...]] = ("transactions", "uncles", "withdrawals")
#: Campos que o próprio diário grava em toda linha; o chamador não os sobrepõe.
ENVELOPE_FIELDS: Final[tuple[str, ...]] = ("v", "seq", "session", "event", "op_id", "ts", "wall_ns", "mono_ns")

#: Eventos de operação (exigem ``op_id``) e os campos obrigatórios de cada um.
OP_EVENTS: Final[Mapping[str, tuple[str, ...]]] = {
    "DRY_RUN": ("operation", "sender"),
    "SIGNED": (
        "operation", "sender", "nonce", "tx_hash", "to", "value_wei", "gas_limit",
        "max_fee_per_gas_wei", "max_priority_fee_per_gas_wei", "chain_id",
    ),
    "SENT": ("tx_hash",),
    "SEND_ERROR": ("tx_hash", "error"),
    "REBROADCAST": ("tx_hash", "reason"),
    "CENSORED": ("tx_hash", "waited_s"),
    "REPLACED": (
        "tx_hash", "replaces", "sender", "nonce", "gas_limit", "max_fee_per_gas_wei",
        "max_priority_fee_per_gas_wei", "reason",
    ),
    "RECEIPT": ("tx_hash", "status", "gas_used", "effective_gas_price_wei", "block_number", "block_hash"),
    "BURNED": ("sender", "nonce", "burn_op_id", "burn_tx_hash"),
    "REORGED": ("tx_hash", "old_block_hash", "new_block_hash"),
    "FINALIZED": ("tx_hash", "block_number", "block_hash"),
}
#: Eventos de sessão (``op_id`` opcional: ``READ`` ou ``ANOMALY`` podem citar a operação) e os
#: campos obrigatórios de cada um.
SESSION_EVENTS: Final[Mapping[str, tuple[str, ...]]] = {
    "SESSION_START": ("network", "chain_id"),
    "SESSION_END": ("reason",),
    "PREFLIGHT": ("ok",),
    "RPC_SWITCH": ("role", "from_endpoint", "to_endpoint", "reason"),
    "WITNESS_SUBSTITUTED": ("substitute",),
    "EXTERNAL_IN": ("delta_wei",),
    "OWNER_EXTERNAL_USE": ("owner", "chain_nonce", "journal_nonce"),
    "CODE_CHANGE": ("old_code_id", "new_code_id", "reason"),
    "STOP": ("source",),
    "READ": ("ms",),
    "RPC_FLOOR": ("ms",),
    "CLOCK": ("source",),
    "SYNC_FALLBACK": ("error",),
    "TORN_LINE": ("line",),
    "NOTE": ("text",),
    "ANOMALY": ("kind",),
}
#: Todos os eventos conhecidos e os campos obrigatórios.
EVENT_FIELDS: Final[Mapping[str, tuple[str, ...]]] = {**OP_EVENTS, **SESSION_EVENTS}

#: Eventos que referem uma transação da própria operação pelo ``tx_hash``.
_TX_EVENTS: Final[frozenset[str]] = frozenset(
    {"SENT", "SEND_ERROR", "REBROADCAST", "CENSORED", "RECEIPT", "REORGED", "FINALIZED"}
)

#: Modos de sincronização física devolvidos por ``durable_sync``.
SYNC_FULL: Final[str] = "F_FULLFSYNC"
SYNC_FSYNC: Final[str] = "fsync"
SYNC_FALLBACK: Final[str] = "fsync_fallback"

_EVENT_RE: Final = re.compile(r"^[A-Z][A-Z0-9_]*$")
_SESSION_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_HASH_RE: Final = re.compile(r"^0x[0-9a-fA-F]{64}$")
_ADDRESS_RE: Final = re.compile(r"^0x[0-9a-fA-F]{40}$")
_HEX_RE: Final = re.compile(r"^0x(?:[0-9a-fA-F]{2})+$")
_MANIFEST_LINE_RE: Final = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")

_HASH_FIELDS: Final[frozenset[str]] = frozenset(
    {"tx_hash", "replaces", "block_hash", "old_block_hash", "burn_tx_hash"}
)
_NULLABLE_HASH_FIELDS: Final[frozenset[str]] = frozenset({"new_block_hash"})
_ADDRESS_FIELDS: Final[frozenset[str]] = frozenset({"sender", "owner"})
_NULLABLE_ADDRESS_FIELDS: Final[frozenset[str]] = frozenset({"to"})
_NONNEG_INT_FIELDS: Final[frozenset[str]] = frozenset({
    "nonce", "gas_limit", "gas_used", "value_wei", "max_fee_per_gas_wei", "max_priority_fee_per_gas_wei",
    "effective_gas_price_wei", "block_number", "chain_id", "gas_estimate", "base_fee_wei",
    "calldata_bytes", "calldata_zero_bytes", "attempt", "polls", "chain_nonce", "journal_nonce", "line",
})
_INT_FIELDS: Final[frozenset[str]] = frozenset({"delta_wei"})
_BOOL_FIELDS: Final[frozenset[str]] = frozenset({"ok", "timed", "warmup", "resumed"})


# ---------------------------------------------------------------------------- erros
class JournalError(RuntimeError):
    """Erro do diário, da evidência ou do manifesto: linha inválida, arquivo danificado, falha de gravação.

    Falha ao gravar o diário interrompe o chamador ANTES do envio (trava A18): quem assina não
    envia sem a linha ``SIGNED`` sincronizada em disco. Código de saída 1.
    """

    exit_code: ClassVar[int] = 1


class JournalConflict(SafetyRefusal):
    """A linha contradiz o diário (``op_id`` já assinado, par remetente e nonce reutilizado): nada é gravado."""


class JournalSecretRefusal(SafetyRefusal):
    """A linha contém segredo segundo ``secret_check`` (trava B4): nada é gravado; o texto não é repetido."""


# ---------------------------------------------------------------------------- sincronização física
def durable_sync(fd: int) -> str:
    """Sincroniza fisicamente o descritor e devolve o modo usado.

    No macOS (``sys.platform == "darwin"``) chama ``fcntl.fcntl(fd, fcntl.F_FULLFSYNC)``, que
    manda o disco esvaziar o próprio cache; se a chamada levantar ``OSError`` (sistema de arquivos
    que não a aceita), cai para ``os.fsync`` e devolve ``SYNC_FALLBACK``. Nos demais sistemas,
    ``os.fsync`` (``SYNC_FSYNC``). Erro do ``os.fsync`` propaga: o chamador decide.
    """
    if sys.platform == "darwin":
        full = getattr(fcntl, "F_FULLFSYNC", None) if fcntl is not None else None
        if full is not None:
            try:
                fcntl.fcntl(fd, full)
                return SYNC_FULL
            except OSError:
                os.fsync(fd)
                return SYNC_FALLBACK
        os.fsync(fd)
        return SYNC_FALLBACK
    os.fsync(fd)
    return SYNC_FSYNC


def sync_directory(path: str | os.PathLike[str]) -> None:
    """Sincroniza a entrada de diretório (arquivo criado ou renomeado sobrevive à queda da máquina).

    Sistema de arquivos que recusa sincronizar diretório não é erro: a gravação do arquivo em si
    já foi sincronizada.
    """
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
    except OSError:
        return
    try:
        durable_sync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class _AppendFile:
    """Arquivo só de acréscimo: cada linha é escrita inteira, com ``flush`` e, se durável, sincronização física."""

    def __init__(self, path: Path, *, durable: bool, mode: int = 0o644) -> None:
        self.path = path
        self.durable = durable
        created = not path.exists()
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, mode)
        self._fh = os.fdopen(fd, "ab")
        if created:
            sync_directory(path.parent)

    def write(self, data: bytes) -> str:
        self._fh.write(data)
        self._fh.flush()
        if not self.durable:
            return "flush"
        return durable_sync(self._fh.fileno())

    def close(self) -> None:
        try:
            self._fh.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------- serialização e validação
def _jsonable(value: Any, label: str) -> Any:
    """Converte para tipos de JSON: bytes viram ``0x`` + hexadecimal; mapas e sequências recursivamente."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JournalError(f"campo {label}: número não finito não vai para o diário")
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "0x" + bytes(value).hex()
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise JournalError(f"campo {label}: chave de tipo {type(key).__name__} (esperado texto)")
            out[key] = _jsonable(item, f"{label}.{key}")
        return out
    if isinstance(value, (list, tuple)):
        return [_jsonable(item, f"{label}[{index}]") for index, item in enumerate(value)]
    raise JournalError(f"campo {label}: tipo {type(value).__name__} não serializável no diário")


def _dumps(document: Mapping[str, Any]) -> str:
    return json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _strings(value: Any) -> Iterable[str]:
    """Todos os textos de um objeto já convertido por ``_jsonable`` (chaves e valores, recursivamente)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_field(name: str, value: Any) -> str | None:
    if name in _HASH_FIELDS:
        return None if isinstance(value, str) and _HASH_RE.match(value) else f"{name}: esperado hash 0x + 64 hexadecimais"
    if name in _NULLABLE_HASH_FIELDS:
        if value is None or (isinstance(value, str) and _HASH_RE.match(value)):
            return None
        return f"{name}: esperado hash 0x + 64 hexadecimais, ou null"
    if name in _ADDRESS_FIELDS:
        return None if isinstance(value, str) and _ADDRESS_RE.match(value) else f"{name}: esperado endereço 0x + 40 hexadecimais"
    if name in _NULLABLE_ADDRESS_FIELDS:
        if value is None or (isinstance(value, str) and _ADDRESS_RE.match(value)):
            return None
        return f"{name}: esperado endereço 0x + 40 hexadecimais, ou null (implantação)"
    if name in _NONNEG_INT_FIELDS:
        return None if _is_int(value) and value >= 0 else f"{name}: esperado inteiro não negativo"
    if name in _INT_FIELDS:
        return None if _is_int(value) else f"{name}: esperado inteiro"
    if name in _BOOL_FIELDS:
        return None if isinstance(value, bool) else f"{name}: esperado booleano"
    if name == "status":
        return None if _is_int(value) and value in (0, 1) else "status: esperado 0 ou 1"
    if name in ("operation", "error", "reason", "kind", "burn_op_id", "network", "source"):
        return None if isinstance(value, str) and value else f"{name}: esperado texto não vazio"
    return None


def validate_entry(entry: Any) -> list[str]:
    """Problemas de uma linha do diário segundo o esquema (lista vazia: linha válida).

    Confere o envelope, ``op_id`` nos eventos de operação, os campos obrigatórios de cada evento
    conhecido e o tipo dos campos de nome conhecido (hashes, endereços, inteiros em wei, ``status``).
    """
    if not isinstance(entry, Mapping):
        return ["linha não é um objeto JSON"]
    problems: list[str] = []
    for name in ENVELOPE_FIELDS:
        if name not in entry:
            problems.append(f"envelope sem {name}")
    if problems:
        return problems
    if entry["v"] != SCHEMA_VERSION or not _is_int(entry["v"]):
        problems.append(f"versão de esquema {entry['v']!r} (esperada {SCHEMA_VERSION})")
    if not _is_int(entry["seq"]) or entry["seq"] < 1:
        problems.append("seq: esperado inteiro positivo")
    session = entry["session"]
    if not isinstance(session, str) or not _SESSION_RE.match(session):
        problems.append("session: identificador inválido")
    event = entry["event"]
    if not isinstance(event, str) or not _EVENT_RE.match(event):
        return problems + ["event: esperado nome em maiúsculas (A-Z, 0-9, _)"]
    op_id = entry["op_id"]
    if op_id is not None and (not isinstance(op_id, str) or not op_id or len(op_id) > 200 or "\n" in op_id):
        problems.append("op_id: esperado texto de 1 a 200 caracteres, sem quebra de linha")
    if not isinstance(entry["ts"], str):
        problems.append("ts: esperado texto ISO 8601")
    for name in ("wall_ns", "mono_ns"):
        if not _is_int(entry[name]):
            problems.append(f"{name}: esperado inteiro")
    if event in OP_EVENTS and op_id is None:
        problems.append(f"{event}: evento de operação sem op_id")
    if event not in EVENT_FIELDS and op_id is not None:
        # evento novo é só de sessão: um SIGNED ou RECEIPT com o nome alterado (SIGNEX) não pode
        # passar por linha válida e sumir, calado, do índice e do razão de gastos
        problems.append(f"{event}: evento desconhecido com op_id (só eventos conhecidos citam operação)")
    for name in EVENT_FIELDS.get(event, ()):
        if name not in entry:
            problems.append(f"{event}: falta o campo {name}")
    for name, value in entry.items():
        if name in ENVELOPE_FIELDS:
            continue
        problem = _check_field(name, value)
        if problem:
            problems.append(f"{event}: {problem}")
    return problems


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _hex_int(value: Any) -> int | None:
    """Inteiro de campo de recibo ou cabeçalho (hexadecimal com ``0x`` ou inteiro); ``None`` se ilegível."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value, 16) if isinstance(value, str) else int(value)
    except (TypeError, ValueError):
        return None


def _hex_text(value: Any) -> str | None:
    if isinstance(value, (bytes, bytearray)):
        return "0x" + bytes(value).hex()
    if isinstance(value, str):
        return value.lower()
    return None


def _lower(text: str | None) -> str | None:
    return text.lower() if isinstance(text, str) else None


def strip_header(header: Mapping[str, Any]) -> dict[str, Any]:
    """Cabeçalho para ``raw/blocks.jsonl``: todos os campos menos as listas ``HEADER_LIST_FIELDS``."""
    return {key: value for key, value in dict(header).items() if key not in HEADER_LIST_FIELDS}


# ---------------------------------------------------------------------------- leitura
def _parse_line(raw: bytes) -> dict[str, Any] | None:
    """Linha do diário válida pelo esquema, ou ``None``."""
    try:
        entry = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return entry if not validate_entry(entry) else None


def scan_journal(path: str | os.PathLike[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Lê um diário sem levantar: devolve as linhas válidas e a lista de problemas encontrados.

    Problemas: linha que não é JSON ou não segue o esquema, ``seq`` fora de ordem, linha final
    sem quebra (gravação interrompida). Uma linha inválida seguida, mais adiante, de
    ``TORN_LINE`` que a cite (``line`` = número dela, a partir de 1) não conta como problema: é a
    marca que o diário deixa ao reabrir depois de uma queda no meio da escrita.
    """
    data = Path(path).read_bytes()
    lines = data.split(b"\n")
    torn_tail = bool(lines and lines[-1] != b"")
    if not torn_tail:
        lines = lines[:-1]
    entries: list[dict[str, Any]] = []
    bad: dict[int, str] = {}
    torn_marks: set[int] = set()
    last_seq = 0
    for number, raw in enumerate(lines, start=1):
        if torn_tail and number == len(lines):
            bad[number] = f"linha {number}: incompleta (gravação interrompida)"
            continue
        try:
            entry = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            bad[number] = f"linha {number}: não é JSON válido"
            continue
        problems = validate_entry(entry)
        if problems:
            bad[number] = f"linha {number}: " + "; ".join(problems)
            continue
        if entry["seq"] != last_seq + 1:
            bad[number] = f"linha {number}: seq {entry['seq']} depois de {last_seq}"
        last_seq = entry["seq"]
        if entry["event"] == "TORN_LINE":
            torn_marks.add(entry["line"])
        entries.append(entry)
    problems = [text for number, text in sorted(bad.items()) if number not in torn_marks]
    return entries, problems


def read_journal(path: str | os.PathLike[str], *, strict: bool = True) -> list[dict[str, Any]]:
    """Linhas de um diário. Com ``strict`` (padrão), qualquer problema de ``scan_journal`` é ``JournalError``."""
    entries, problems = scan_journal(path)
    if strict and problems:
        shown = "; ".join(problems[:3]) + ("; ..." if len(problems) > 3 else "")
        raise JournalError(f"diário danificado ({len(problems)} problema(s)): {shown}")
    return entries


def journal_paths(network_dir: str | os.PathLike[str]) -> list[Path]:
    """Todos os ``journal.jsonl`` abaixo da pasta da rede, em ordem de caminho."""
    root = Path(network_dir)
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob(JOURNAL_NAME) if path.is_file())


def _torn_tail(path: Path, entries: list[dict[str, Any]], problems: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Perdoa a linha final incompleta (queda no meio da escrita), como faz ``Journal`` ao reabrir.

    ``append`` só devolve depois da sincronização: a linha final sem quebra nunca liberou envio. Se
    ela estiver inteira (só faltou a quebra) e seguir o ``seq``, vale, como na reabertura; senão é
    descartada. Danos em qualquer outra linha continuam como problema.
    """
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return entries, problems
    torn_line = data.count(b"\n") + 1
    kept = [text for text in problems if not text.startswith(f"linha {torn_line}:")]
    tail = _parse_line(data.rsplit(b"\n", 1)[-1])
    last_seq = entries[-1]["seq"] if entries else 0
    if tail is not None and tail["seq"] == last_seq + 1:
        entries = [*entries, tail]
    return entries, kept


def load_network_entries(network_dir: str | os.PathLike[str], *, strict: bool = False) -> list[dict[str, Any]]:
    """Linhas de todos os diários da rede (sessões, implantação, abastecimento, retomada).

    Ordem: os diários são intercalados pelo relógio de parede (``wall_ns``) das linhas, sem nunca
    mudar a ordem interna de um arquivo (``seq``), mesmo que o relógio tenha voltado: a junção só
    compara a próxima linha de cada arquivo (``heapq.merge``); empate fica com a ordem de caminho.
    Assim o ``RECEIPT`` gravado por um diário de retomada vem depois do ``SIGNED`` gravado antes,
    em outro diário, qualquer que seja o nome dos dois (a ordem de caminho sozinha não garante isso).

    Sem ``strict``, linhas danificadas são puladas com aviso no log (o relatório, o ensaio e o
    razão seguem). Com ``strict`` (todo caminho de envio, com ``--execute``), qualquer dano levanta
    ``JournalError``, salvo a linha final incompleta de um diário (queda no meio da escrita, ver
    ``_torn_tail``) e as linhas já marcadas com ``TORN_LINE`` (que ``scan_journal`` não conta).
    """
    streams: list[list[tuple[int, int, dict[str, Any]]]] = []
    for order, path in enumerate(journal_paths(network_dir)):
        found, problems = scan_journal(path)
        if strict:
            found, problems = _torn_tail(path, found, problems)
        if problems:
            if strict:
                shown = "; ".join(problems[:3]) + ("; ..." if len(problems) > 3 else "")
                raise JournalError(
                    f"diário danificado em {path.parent.name} ({len(problems)} problema(s)): {shown}; "
                    "nada é enviado com histórico incompleto (confira com verify-evidence)"
                )
            log.warning("diário %s: %d linha(s) ignorada(s)", path.parent.name, len(problems))
        streams.append([(int(entry["wall_ns"]), order, entry) for entry in found])
    return [entry for _wall, _order, entry in heapq.merge(*streams, key=lambda item: (item[0], item[1]))]


class OpIndex:
    """Estado de cada operação reconstruído das linhas do diário (de uma ou de várias sessões).

    ``check`` confere uma linha nova contra o estado (sem mudar nada) e ``apply`` a incorpora.
    Regras de ``check``: ``SIGNED`` de ``op_id`` já assinado, de hash já conhecido ou de par
    (remetente, nonce) de outra operação é ``JournalConflict``, salvo ``burns`` apontando para a
    operação aberta dona daquele par; ``REPLACED`` exige operação aberta com o mesmo remetente e
    nonce; eventos de transação exigem um hash da própria operação; uma segunda inclusão
    (``RECEIPT`` de outro hash com a operação já fechada) é conflito.
    """

    def __init__(self) -> None:
        self._ops: dict[str, dict[str, Any]] = {}
        self._by_nonce: dict[tuple[str, int], str] = {}
        self._by_hash: dict[str, str] = {}
        self._order = 0

    @classmethod
    def from_entries(cls, entries: Iterable[Mapping[str, Any]]) -> "OpIndex":
        index = cls()
        for entry in entries:
            index.apply(entry)
        return index

    # ------------------------------------------------------------------ consultas
    def op(self, op_id: str) -> dict[str, Any] | None:
        record = self._ops.get(op_id)
        return self._public(record) if record else None

    def signed(self, op_id: str) -> bool:
        """``True`` se o ``op_id`` já tem linha ``SIGNED`` (``prepare`` recusa assinar de novo)."""
        record = self._ops.get(op_id)
        return bool(record and record["tx_hashes"])

    def nonce_owner(self, sender: str, nonce: int) -> str | None:
        """``op_id`` que já usou o par (remetente, nonce), ou ``None``."""
        return self._by_nonce.get((sender.lower(), int(nonce)))

    def op_for_hash(self, tx_hash: str) -> str | None:
        return self._by_hash.get(tx_hash.lower())

    def max_signed_nonce(self, sender: str) -> int | None:
        """Maior nonce ASSINADO do remetente no diário (o contador local parte dele mais 1, seção 6.2)."""
        wanted = sender.lower()
        nonces = [nonce for (who, nonce) in self._by_nonce if who == wanted]
        return max(nonces) if nonces else None

    def ops(self) -> list[dict[str, Any]]:
        """Todas as operações com linha ``SIGNED``, na ordem em que foram assinadas."""
        records = [record for record in self._ops.values() if record["tx_hashes"]]
        return [self._public(record) for record in sorted(records, key=lambda item: item["order"])]

    def open_ops(self) -> list[dict[str, Any]]:
        """Operações assinadas ou enviadas sem recibo (nem nonce consumido), na ordem de assinatura."""
        return [record for record in self.ops() if not record["closed"]]

    @staticmethod
    def _public(record: Mapping[str, Any]) -> dict[str, Any]:
        out = {key: value for key, value in record.items() if key != "order"}
        out["tx_hashes"] = list(record["tx_hashes"])
        out["last_tx_hash"] = record["tx_hashes"][-1] if record["tx_hashes"] else None
        return out

    # ------------------------------------------------------------------ conferência
    def _open(self, op_id: str) -> bool:
        record = self._ops.get(op_id)
        return bool(record and record["tx_hashes"] and not record["closed"])

    def check(self, entry: Mapping[str, Any]) -> None:
        event = entry["event"]
        op_id = entry.get("op_id")
        if event not in OP_EVENTS or event == "DRY_RUN":
            return
        record = self._ops.get(op_id) if op_id is not None else None
        if event == "SIGNED":
            if record and record["tx_hashes"]:
                raise JournalConflict(f"op_id {op_id} já tem linha SIGNED no diário: não se assina de novo")
            tx_hash = entry["tx_hash"].lower()
            if tx_hash in self._by_hash:
                raise JournalConflict(f"hash {tx_hash} já registrado para {self._by_hash[tx_hash]}")
            key = (entry["sender"].lower(), entry["nonce"])
            owner = self._by_nonce.get(key)
            burns = entry.get("burns")
            if owner is not None:
                if burns != owner:
                    raise JournalConflict(
                        f"par (remetente, nonce {entry['nonce']}) já usado por {owner}: "
                        "nunca se assina outra operação com um nonce do diário"
                    )
                if not self._open(owner):
                    raise JournalConflict(f"{op_id} queimaria o nonce de {owner}, que já está encerrada")
            elif burns is not None:
                raise JournalError(f"burns aponta para {burns}, que não tem esse par (remetente, nonce)")
            return
        if record is None or not record["tx_hashes"]:
            raise JournalError(f"{event} de {op_id}: operação sem linha SIGNED neste diário")
        if event == "REPLACED":
            if record["closed"]:
                raise JournalConflict(f"{op_id} já está encerrada: não há o que substituir")
            if entry["sender"].lower() != record["sender"].lower() or entry["nonce"] != record["nonce"]:
                raise JournalConflict(f"substituta de {op_id} com remetente ou nonce diferente da original")
            if entry["replaces"].lower() not in record["tx_hashes"]:
                raise JournalError(f"substituta de {op_id} cita hash que não é da operação")
            if entry["tx_hash"].lower() in self._by_hash:
                raise JournalConflict(f"hash da substituta de {op_id} já registrado")
            return
        if event == "BURNED":
            if record["closed"]:
                raise JournalConflict(f"{op_id} já está encerrada")
            if entry["sender"].lower() != record["sender"].lower() or entry["nonce"] != record["nonce"]:
                raise JournalConflict(f"BURNED de {op_id} com remetente ou nonce diferente da operação")
            burn = self._ops.get(entry["burn_op_id"])
            if not burn or burn.get("burns") != op_id or entry["burn_tx_hash"].lower() not in burn["tx_hashes"]:
                raise JournalError(f"BURNED de {op_id}: a autotransferência citada não queima esse nonce")
            return
        tx_hash = entry["tx_hash"].lower()
        if tx_hash not in record["tx_hashes"]:
            raise JournalError(f"{event} de {op_id} com hash que não é da operação")
        if event == "RECEIPT" and record["closed"] and record.get("receipt_tx_hash") not in (None, tx_hash):
            raise JournalConflict(f"{op_id} já tem inclusão de outro hash: duas transações com o mesmo nonce")

    # ------------------------------------------------------------------ incorporação
    def apply(self, entry: Mapping[str, Any]) -> None:
        event = entry.get("event")
        op_id = entry.get("op_id")
        if event not in OP_EVENTS or op_id is None:
            return
        record = self._ops.get(op_id)
        if record is None:
            self._order += 1
            record = {
                "op_id": op_id, "order": self._order, "session": entry.get("session"), "operation": entry.get("operation"),
                "sender": None, "nonce": None, "to": None, "value_wei": 0, "tx_hashes": [], "burns": None,
                "sent": False, "censored": False, "closed": False, "close_event": None,
                "receipt_tx_hash": None, "status": None, "block_hash": None, "finalized": False,
                "reorged": False, "signed_ts": None, "last_event": None,
            }
            self._ops[op_id] = record
        record["last_event"] = event
        if event == "SIGNED":
            tx_hash = entry["tx_hash"].lower()
            record.update(
                session=entry.get("session"), operation=entry.get("operation"), sender=entry["sender"],
                nonce=entry["nonce"], to=entry.get("to"), value_wei=entry.get("value_wei", 0),
                burns=entry.get("burns"), signed_ts=entry.get("ts"),
            )
            record["tx_hashes"].append(tx_hash)
            self._by_hash[tx_hash] = op_id
            key = (entry["sender"].lower(), entry["nonce"])
            self._by_nonce.setdefault(key, op_id)
        elif event == "REPLACED":
            tx_hash = entry["tx_hash"].lower()
            record["tx_hashes"].append(tx_hash)
            self._by_hash[tx_hash] = op_id
        elif event == "SENT":
            record["sent"] = True
        elif event == "CENSORED":
            record["censored"] = True
        elif event == "RECEIPT":
            record.update(
                closed=True, close_event="RECEIPT", receipt_tx_hash=entry["tx_hash"].lower(),
                status=entry.get("status"), block_hash=_lower(entry.get("block_hash")),
            )
        elif event == "BURNED":
            record.update(closed=True, close_event="BURNED")
        elif event == "REORGED":
            record["reorged"] = True
            if entry.get("new_block_hash") is None:  # transação sumida: volta a ficar em aberto
                record.update(closed=False, close_event=None, receipt_tx_hash=None, status=None,
                              block_hash=None, finalized=False)
            else:
                record["block_hash"] = entry["new_block_hash"].lower()
        elif event == "FINALIZED":
            record["finalized"] = True


# ---------------------------------------------------------------------------- diário
class Journal:
    """Diário de escrita antecipada de uma sessão, com a área de brutos pendentes e a evidência bruta.

    Args:
        directory: pasta da sessão (``results/testnet/<rede>/sessoes/<id>``); criada se faltar.
            Recebe ``journal.jsonl``, ``rpc.jsonl`` e ``raw/``.
        wal_dir: área de brutos pendentes (``artifacts/testnet/<rede>/wal``), fora do Git; criada
            com permissão 700.
        session_id: identificador da sessão (letras, dígitos, ``.``, ``_``, ``:``, ``-``).
        secret_check: OBRIGATÓRIO; ``Wallet.secret_check`` (ou o de ``PublicWallet``, no ensaio).
            Toda linha passa por ele antes de ir ao disco.
        history: linhas dos outros diários da rede (``load_network_entries``), só para as
            conferências de ``op_id`` e de nonce e para ``open_ops``; linhas da própria sessão
            nessa lista são ignoradas (já vêm do arquivo).

    Reabrir a mesma sessão (retomada) continua o arquivo: ``seq`` segue de onde parou e o índice
    é reconstruído. Linha final incompleta (queda no meio da escrita) ganha uma quebra de linha e
    a marca ``TORN_LINE``; qualquer outro dano é ``JournalError`` (a retomada não escreve por
    cima de diário danificado).
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        wal_dir: str | os.PathLike[str],
        session_id: str,
        *,
        secret_check: Callable[[str], bool],
        history: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        if not callable(secret_check):
            raise TypeError("secret_check é obrigatório no Journal (trava B4): passe Wallet.secret_check")
        if not isinstance(session_id, str) or not _SESSION_RE.match(session_id):
            raise JournalError("identificador de sessão inválido (letras, dígitos, '.', '_', ':' ou '-')")
        self.session_id = session_id
        self.directory = Path(directory)
        self.wal_dir = Path(wal_dir)
        self._secret_check = secret_check
        self._lock = threading.RLock()
        self._broken: str | None = None
        self._closed = False
        self.sync_mode: str | None = None
        self.sync_degraded = False
        self._fallback_reported = False

        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / RAW_DIR).mkdir(exist_ok=True)
        self.wal_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.wal_dir, 0o700)  # brutos válidos ficam aqui: só o dono lê
        except OSError:
            pass
        self.path = self.directory / JOURNAL_NAME

        self._index = OpIndex()
        for entry in history:
            if entry.get("session") != session_id:
                self._index.apply(entry)

        self._entries: list[dict[str, Any]] = []
        torn_line: int | None = None
        complete_tail = False
        if self.path.exists():
            entries, problems = scan_journal(self.path)
            data = self.path.read_bytes()
            if data and not data.endswith(b"\n"):
                torn_line = data.count(b"\n") + 1
                problems = [text for text in problems if not text.startswith(f"linha {torn_line}:")]
                tail = _parse_line(data.rsplit(b"\n", 1)[-1])
                last_seq = entries[-1]["seq"] if entries else 0
                if tail is not None and tail["seq"] == last_seq + 1:
                    # a linha inteira chegou ao disco e só faltou a quebra: ela vale (a operação
                    # dela, se houver, fica em aberto para a retomada decidir)
                    entries.append(tail)
                    complete_tail = True
            if problems:
                raise JournalError(
                    f"diário da sessão {session_id} danificado ({len(problems)} problema(s)): {problems[0]}; "
                    "confira com verify-evidence antes de retomar"
                )
            for entry in entries:
                if entry["session"] != session_id:
                    raise JournalError(f"o diário em {self.directory.name} é da sessão {entry['session']}, não de {session_id}")
                self._index.apply(entry)
            self._entries = entries
        self._seq = self._entries[-1]["seq"] if self._entries else 0

        self._file = _AppendFile(self.path, durable=True)
        self._raw_files: dict[str, _AppendFile] = {}
        self._rpc_file: _AppendFile | None = None
        self._raw_tx_hashes: set[str] = set()
        self._raw_receipt_keys: set[tuple[str, str, str]] = set()
        self._raw_block_keys: set[tuple[str, str]] = set()
        self._load_raw_keys()
        if torn_line is not None:
            with self._lock:
                self._write_bytes(b"\n")
                if not complete_tail:
                    self._append_locked("TORN_LINE", None, {"line": torn_line})

    @classmethod
    def open_session(
        cls,
        network_dir: str | os.PathLike[str],
        wal_dir: str | os.PathLike[str],
        session_id: str,
        *,
        secret_check: Callable[[str], bool],
        strict: bool = False,
    ) -> "Journal":
        """Diário de ``<network_dir>/sessoes/<session_id>``, com o histórico de todos os diários da rede.

        ``strict`` (caminho de envio com ``--execute``): diário danificado no histórico é
        ``JournalError`` em vez de linha pulada (ver ``load_network_entries``).
        """
        history = load_network_entries(network_dir, strict=strict)
        directory = Path(network_dir) / SESSIONS_DIR / session_id
        return cls(directory, wal_dir, session_id, secret_check=secret_check, history=history)

    # ------------------------------------------------------------------ contexto
    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._file.close()
            for handle in self._raw_files.values():
                handle.close()
            if self._rpc_file is not None:
                self._rpc_file.close()

    def __enter__(self) -> "Journal":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Journal(session={self.session_id!r}, linhas={self._seq}, abertas={len(self._index.open_ops())})"

    # ------------------------------------------------------------------ diário
    @property
    def index(self) -> OpIndex:
        return self._index

    def entries(self) -> list[dict[str, Any]]:
        """Linhas desta sessão (cópias), na ordem do arquivo."""
        with self._lock:
            return [dict(entry) for entry in self._entries]

    def append(self, event: str, op_id: str | None = None, **data: Any) -> dict[str, Any]:
        """Grava UMA linha e só devolve depois de ``flush`` e da sincronização física.

        Valida o esquema, confere a linha contra o índice (``JournalConflict``), passa o texto por
        ``secret_check`` (``JournalSecretRefusal``) e só então escreve. Em qualquer recusa nada é
        gravado. Falha de escrita (disco cheio, E/S) levanta ``JournalError`` e o diário passa a
        recusar novas linhas: o chamador para antes de enviar.
        """
        with self._lock:
            return self._append_locked(event, op_id, data)

    def _append_locked(self, event: str, op_id: str | None, data: Mapping[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise JournalError("diário fechado")
        if self._broken:
            raise JournalError(f"diário inutilizado por falha de gravação anterior ({self._broken}): nada mais é gravado")
        clash = sorted(set(data) & set(ENVELOPE_FIELDS))
        if clash:
            raise JournalError(f"campo(s) reservado(s) do envelope: {', '.join(clash)}")
        entry: dict[str, Any] = {
            "v": SCHEMA_VERSION, "seq": self._seq + 1, "session": self.session_id, "event": event,
            "op_id": op_id, "ts": _utc_now(), "wall_ns": time.time_ns(), "mono_ns": time.monotonic_ns(),
        }
        for key, value in data.items():
            entry[key] = _jsonable(value, key)
        problems = validate_entry(entry)
        if problems:
            raise JournalError("linha recusada pelo esquema do diário: " + "; ".join(problems))
        self._index.check(entry)
        line = _dumps(entry)
        self._refuse_secret(line, f"linha {event} do diário", entry)
        mode = self._write_bytes(line.encode("utf-8") + b"\n")
        self._seq += 1
        self._entries.append(entry)
        self._index.apply(entry)
        if mode == SYNC_FALLBACK and not self._fallback_reported:
            self._fallback_reported = True
            self._append_locked("SYNC_FALLBACK", None, {"error": "F_FULLFSYNC recusado; usando os.fsync"})
        return dict(entry)

    def _write_bytes(self, data: bytes) -> str:
        try:
            mode = self._file.write(data)
        except OSError as exc:
            self._broken = f"{type(exc).__name__} errno {exc.errno}"
            raise JournalError(f"falha ao gravar o diário da sessão {self.session_id} ({self._broken})") from None
        self.sync_mode = mode
        if mode == SYNC_FALLBACK:
            if not self.sync_degraded:
                log.warning("diário %s: F_FULLFSYNC recusado, usando os.fsync (sessão marcada)", self.session_id)
            self.sync_degraded = True
        return mode

    def _refuse_secret(self, text: str, what: str, document: Any = None) -> None:
        """Recusa (``JournalSecretRefusal``) o texto serializado com segredo; nada é gravado.

        Com ``document`` (o objeto antes da serialização), confere também os textos decodificados
        dele (chaves e valores, recursivamente, juntos por quebra de linha): a conferência não
        depende de ``secret_check`` desfazer os escapes do JSON (trava B4).
        """
        texts = [text]
        if document is not None:
            decoded = "\n".join(_strings(document))
            if decoded:
                texts.append(decoded)
        try:
            found = any(bool(self._secret_check(item)) for item in texts)
        except Exception:  # noqa: BLE001 - na dúvida, não grava
            raise JournalSecretRefusal(f"{what} recusada: a conferência de segredo falhou") from None
        if found:
            raise JournalSecretRefusal(f"{what} recusada: o texto contém segredo da carteira (nada foi gravado)")

    def open_ops(self) -> list[dict[str, Any]]:
        """Operações assinadas ou enviadas sem recibo, desta sessão e do histórico da rede.

        Cada item traz ``op_id``, ``session``, ``operation``, ``sender``, ``nonce``, ``tx_hashes``,
        ``last_tx_hash``, ``sent``, ``censored`` e ``wal`` (algum bruto da operação ainda está na
        área de pendentes).
        """
        with self._lock:
            ops = self._index.open_ops()
        for record in ops:
            record["wal"] = any(self._wal_path(tx_hash).exists() for tx_hash in record["tx_hashes"])
        return ops

    # ------------------------------------------------------------------ área de brutos pendentes
    def _wal_path(self, tx_hash: str) -> Path:
        return self.wal_dir / f"{tx_hash.lower()}.json"

    def wal_put(self, tx_hash: str, raw_hex: str, *, op_id: str | None = None) -> Path:
        """Grava o bruto assinado na área de pendentes (fora do Git), com sincronização física.

        Confere que o bruto é transação tipo 2 (primeiro byte ``0x02``) e que ``keccak256(bruto)``
        é ``tx_hash``. Repetir com o mesmo bruto não muda nada; outro bruto com o mesmo hash é erro.
        """
        if not isinstance(tx_hash, str) or not _HASH_RE.match(tx_hash):
            raise JournalError("wal_put: tx_hash inválido (esperado 0x + 64 hexadecimais)")
        if isinstance(raw_hex, (bytes, bytearray)):
            raw_hex = "0x" + bytes(raw_hex).hex()
        if not isinstance(raw_hex, str) or not _HEX_RE.match(raw_hex):
            raise JournalError("wal_put: bruto inválido (esperado 0x + bytes em hexadecimal)")
        raw = bytes.fromhex(raw_hex[2:])
        if raw[:1] != b"\x02":
            raise JournalError("wal_put: o bruto não é transação tipo 2 (EIP-1559)")
        tx_hash = tx_hash.lower()
        if "0x" + keccak(raw).hex() != tx_hash:
            raise JournalError("wal_put: keccak256 do bruto não reproduz o tx_hash informado")
        raw_hex = raw_hex.lower()
        document = {"v": SCHEMA_VERSION, "tx_hash": tx_hash, "raw": raw_hex, "op_id": op_id,
                    "session": self.session_id, "ts": _utc_now()}
        text = _dumps(document)
        self._refuse_secret(text, "bruto da área de pendentes", document)
        target = self._wal_path(tx_hash)
        with self._lock:
            if target.exists():
                existing = self._read_wal(target)
                if existing.get("raw") != raw_hex:
                    raise JournalError(f"wal_put: já existe outro bruto para {tx_hash}")
                return target
            _atomic_write_bytes(target, (text + "\n").encode("utf-8"), mode=0o600)
        return target

    @staticmethod
    def _read_wal(path: Path) -> dict[str, Any]:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raise JournalError(f"bruto pendente ilegível: {path.name}") from None
        if not isinstance(document, dict) or not isinstance(document.get("raw"), str):
            raise JournalError(f"bruto pendente sem o campo raw: {path.name}")
        return document

    def wal_get(self, tx_hash: str) -> str | None:
        """Bruto pendente (``0x`` + hexadecimal) do hash, ou ``None`` se não estiver na área."""
        path = self._wal_path(tx_hash)
        if not path.exists():
            return None
        return self._read_wal(path)["raw"]

    def wal_hashes(self) -> list[str]:
        """Hashes de todos os brutos na área de pendentes (de qualquer sessão da rede)."""
        return sorted(path.stem for path in self.wal_dir.glob("0x*.json") if _HASH_RE.match(path.stem))

    def wal_drop(self, tx_hash: str) -> bool:
        """Apaga um bruto pendente cujo nonce já foi consumido por outra transação (B7); ``True`` se apagou."""
        path = self._wal_path(tx_hash)
        with self._lock:
            try:
                path.unlink()
            except FileNotFoundError:
                return False
            sync_directory(self.wal_dir)
        return True

    # ------------------------------------------------------------------ evidência bruta
    def _raw_file(self, name: str) -> _AppendFile:
        handle = self._raw_files.get(name)
        if handle is None:
            handle = _AppendFile(self.directory / RAW_DIR / name, durable=True)
            self._raw_files[name] = handle
        return handle

    def _load_raw_keys(self) -> None:
        for name in (RAW_TXS, RAW_RECEIPTS, RAW_BLOCKS):
            path = self.directory / RAW_DIR / name
            if not path.exists():
                continue
            for line in path.read_bytes().split(b"\n"):
                if not line.strip():
                    continue
                try:
                    document = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue  # verify-evidence acusa; aqui só se evita duplicar o que já está gravado
                if name == RAW_TXS:
                    self._raw_tx_hashes.add(str(document.get("tx_hash", "")).lower())
                elif name == RAW_RECEIPTS:
                    receipt = document.get("receipt") or {}
                    self._raw_receipt_keys.add((str(document.get("source")), str(document.get("tx_hash", "")).lower(),
                                                str(_hex_text(receipt.get("blockHash")))))
                else:
                    self._raw_block_keys.add((str(document.get("source")), str(document.get("hash", "")).lower()))

    def _raw_elsewhere(self, tx_hash: str) -> Path | None:
        """``raw/txs.jsonl`` de OUTRA sessão da mesma rede que já guarda o bruto de ``tx_hash``, ou ``None``.

        A pasta da rede é a mãe de ``sessoes/`` (``<rede>/sessoes/<id>``); procura nos diários dela
        (``journal_paths``) e só aceita bruto cujo ``keccak256`` reproduz o hash. Lido só quando o
        pendente falta (retomada depois de queda), nunca no caminho comum.
        """
        if self.directory.parent.name != SESSIONS_DIR:
            return None
        own = self.directory.resolve()
        for journal in journal_paths(self.directory.parent.parent):
            folder = journal.parent
            if folder.resolve() == own:
                continue
            path = folder / RAW_DIR / RAW_TXS
            if not path.is_file():
                continue
            for line in path.read_bytes().split(b"\n"):
                if not line.strip():
                    continue
                try:
                    document = json.loads(line.decode("utf-8"))
                    raw_hex = str(document.get("raw", ""))
                    if str(document.get("tx_hash", "")).lower() != tx_hash or not _HEX_RE.match(raw_hex):
                        continue
                    if "0x" + keccak(bytes.fromhex(raw_hex[2:])).hex() == tx_hash:
                        return path
                except (UnicodeDecodeError, json.JSONDecodeError, AttributeError, ValueError):
                    continue  # linha ilegível: verify-evidence acusa
        return None

    def _receipt_line(self, receipt: Mapping[str, Any], source: str) -> tuple[tuple[str, str, str], str]:
        clean = _jsonable(dict(receipt), "receipt")
        tx_hash = _hex_text(clean.get("transactionHash"))
        block_hash = _hex_text(clean.get("blockHash"))
        if not tx_hash or not _HASH_RE.match(tx_hash) or not block_hash or not _HASH_RE.match(block_hash):
            raise JournalError("recibo sem transactionHash ou blockHash válidos")
        line = _dumps({"source": source, "tx_hash": tx_hash, "receipt": clean})
        return (source, tx_hash, block_hash), line

    def _block_line(self, header: Mapping[str, Any], source: str) -> tuple[tuple[str, str], str]:
        clean = _jsonable(strip_header(header), "header")
        block_hash = _hex_text(clean.get("hash"))
        number = _hex_int(clean.get("number"))
        if not block_hash or not _HASH_RE.match(block_hash) or number is None:
            raise JournalError("cabeçalho sem hash ou número válidos")
        line = _dumps({"source": source, "number": number, "hash": block_hash, "header": clean})
        return (source, block_hash), line

    def promote(
        self, tx_hash: str, receipt: Mapping[str, Any], header: Mapping[str, Any], *, source: str = "send"
    ) -> dict[str, bool]:
        """Leva bruto, recibo e cabeçalho da área de pendentes para ``raw/`` da sessão, e apaga o pendente.

        Confere antes de gravar: o recibo é dessa transação, o cabeçalho é o do bloco do recibo
        (hash e número) e nenhum dos três textos contém segredo. Grava ``txs.jsonl``,
        ``receipts.jsonl`` e ``blocks.jsonl`` (cabeçalho sem as listas), cada linha sincronizada, e
        só depois apaga o arquivo pendente. Idempotente: o que já está gravado não se repete.
        Sem o pendente, vale o bruto já guardado em ``raw/txs.jsonl`` de outra sessão da rede (queda
        entre o ``promote`` daquela sessão e a linha ``RECEIPT``; a retomada avulsa grava então só
        recibo e cabeçalho); se o bruto não estiver em lugar nenhum, ``JournalError``.
        Devolve o que foi escrito (``{"tx", "receipt", "block"}``). A linha ``RECEIPT`` do diário é
        do chamador, depois desta chamada.
        """
        if not isinstance(tx_hash, str) or not _HASH_RE.match(tx_hash):
            raise JournalError("promote: tx_hash inválido")
        tx_hash = tx_hash.lower()
        receipt_key, receipt_line = self._receipt_line(receipt, source)
        block_key, block_line = self._block_line(header, source)
        if receipt_key[1] != tx_hash:
            raise JournalError("promote: o recibo é de outra transação")
        if block_key[1] != receipt_key[2]:
            raise JournalError("promote: o cabeçalho não é o do bloco do recibo (hash diferente)")
        if _hex_int(receipt.get("blockNumber")) != _hex_int(header.get("number")):
            raise JournalError("promote: o cabeçalho não é o do bloco do recibo (número diferente)")
        with self._lock:
            if self._closed:
                raise JournalError("diário fechado")
            wal_path = self._wal_path(tx_hash)
            tx_line = None
            if tx_hash not in self._raw_tx_hashes:
                if wal_path.exists():
                    pending = self._read_wal(wal_path)
                    tx_line = _dumps({"tx_hash": tx_hash, "raw": pending["raw"], "op_id": pending.get("op_id"),
                                      "session": pending.get("session")})
                elif self._raw_elsewhere(tx_hash) is None:
                    raise JournalError(f"promote: bruto de {tx_hash} ausente da área de pendentes "
                                       "e de raw/ das sessões da rede")
                # senão: queda entre o promote de outra sessão (bruto já em raw/ dela, pendente apagado)
                # e a linha RECEIPT; o bruto não se repete aqui, só recibo e cabeçalho
                # (verify-evidence junta os brutos da rede inteira)
            for what, text in (("bruto", tx_line), ("recibo", receipt_line), ("cabeçalho", block_line)):
                if text is not None:
                    self._refuse_secret(text, f"{what} da evidência", json.loads(text))
            written = {"tx": False, "receipt": False, "block": False}
            try:
                if tx_line is not None:
                    self._raw_file(RAW_TXS).write(tx_line.encode("utf-8") + b"\n")
                    self._raw_tx_hashes.add(tx_hash)
                    written["tx"] = True
                if receipt_key not in self._raw_receipt_keys:
                    self._raw_file(RAW_RECEIPTS).write(receipt_line.encode("utf-8") + b"\n")
                    self._raw_receipt_keys.add(receipt_key)
                    written["receipt"] = True
                if block_key not in self._raw_block_keys:
                    self._raw_file(RAW_BLOCKS).write(block_line.encode("utf-8") + b"\n")
                    self._raw_block_keys.add(block_key)
                    written["block"] = True
            except OSError as exc:
                raise JournalError(f"falha ao gravar a evidência bruta ({type(exc).__name__} errno {exc.errno})") from None
            if wal_path.exists():
                wal_path.unlink()
                sync_directory(self.wal_dir)
        return written

    def record_receipt(self, receipt: Mapping[str, Any], *, source: str) -> bool:
        """Acrescenta um recibo a ``raw/receipts.jsonl`` (ex.: o da testemunha, no fechamento); ``True`` se gravou."""
        key, line = self._receipt_line(receipt, source)
        with self._lock:
            if key in self._raw_receipt_keys:
                return False
            self._refuse_secret(line, "recibo da evidência", json.loads(line))
            try:
                self._raw_file(RAW_RECEIPTS).write(line.encode("utf-8") + b"\n")
            except OSError as exc:
                raise JournalError(f"falha ao gravar a evidência bruta ({type(exc).__name__})") from None
            self._raw_receipt_keys.add(key)
        return True

    def record_block(self, header: Mapping[str, Any], *, source: str) -> bool:
        """Acrescenta um cabeçalho (sem as listas) a ``raw/blocks.jsonl``; ``True`` se gravou."""
        key, line = self._block_line(header, source)
        with self._lock:
            if key in self._raw_block_keys:
                return False
            self._refuse_secret(line, "cabeçalho da evidência", json.loads(line))
            try:
                self._raw_file(RAW_BLOCKS).write(line.encode("utf-8") + b"\n")
            except OSError as exc:
                raise JournalError(f"falha ao gravar a evidência bruta ({type(exc).__name__})") from None
            self._raw_block_keys.add(key)
        return True

    def rpc_recorder(self) -> Callable[[dict], None]:
        """Gravador para ``RpcGuard(recorder=...)``: uma linha por requisição em ``rpc.jsonl``.

        Com ``flush`` e sem sincronização física a cada linha (é registro de diagnóstico, não de
        escrita antecipada; o guarda entrega o registro do envio fora da região cronometrada).
        Passa por ``secret_check``; linha recusada levanta, e o guarda conta como falha do gravador.
        """

        def record(document: dict) -> None:
            clean = _jsonable(document, "rpc")
            line = _dumps(clean)
            with self._lock:
                if self._closed:
                    raise JournalError("diário fechado")
                self._refuse_secret(line, "linha de rpc.jsonl", clean)
                if self._rpc_file is None:
                    self._rpc_file = _AppendFile(self.directory / RPC_LOG_NAME, durable=False)
                self._rpc_file.write(line.encode("utf-8") + b"\n")

        return record


def _atomic_write_bytes(target: Path, content: bytes, *, mode: int) -> None:
    """Grava por arquivo temporário na mesma pasta, sincroniza, troca com ``os.replace`` e sincroniza a pasta."""
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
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


# ---------------------------------------------------------------------------- razão de gastos
class SpendLedger:
    """Razão de gastos de uma rede com contadores separados (trava A9).

    - taxas: ``fees_confirmed_wei`` (``gas_used × effective_gas_price`` dos recibos) e
      ``fees_reserved_wei`` (``gas_limit × maxFeePerGas`` das operações assinadas sem recibo,
      que ainda podem ser mineradas); tetos ``max_total_fee`` e ``max_tx_fee``;
    - abastecimento interno cumulativo: ``funded_wei`` (valor transferido a outra conta da
      carteira, confirmado) e ``funding_reserved_wei`` (transferências assinadas sem recibo); teto
      ``funding.max_total_eth``. NÃO entra no teto de taxas;
    - devolução à dona: ``returned_wei`` e ``return_reserved_wei``, valor que uma conta da carteira
      que não é a dona manda à dona (``sweep``; no modo chave própria, saída de S para a dona).
      Só existe com ``owner`` informado; não entra no abastecimento nem no teto máximo do código
      (``HARD_CAPS``), porque o valor volta a quem abasteceu;
    - saída para fora da carteira: ``external_out_wei``, com teto ZERO. Conta já na assinatura
      (bruto assinado pode ser minerado por qualquer um).

    Os valores são inteiros em wei, guardados por ``op_id``: repetir ``settle`` ou ``add_funding``
    da mesma operação (retomada) não soma duas vezes.

    A reserva feita antes da assinatura (``try_reserve``, chamado pelo remetente) não conhece os
    endereços; a transferência com valor é abastecimento, salvo se o chamador informar
    ``sender``/``to`` ou anotar a operação antes com ``note_transfer`` (é o que ``ops.sweep``
    faz). Na linha ``SIGNED`` a classificação é refeita pelos endereços gravados.
    """

    def __init__(self, *, wallet_addresses: Iterable[str] | None = None, owner: str | None = None) -> None:
        self._wallet = frozenset(address.lower() for address in wallet_addresses) if wallet_addresses is not None else None
        self._owner = owner.lower() if isinstance(owner, str) and owner else None
        self._lock = threading.RLock()
        self._reserved: dict[str, int] = {}
        self._confirmed: dict[str, int] = {}
        self._funding_reserved: dict[str, int] = {}
        self._funded: dict[str, int] = {}
        self._return_reserved: dict[str, int] = {}
        self._returned: dict[str, int] = {}
        self._external: dict[str, int] = {}
        self._notes: dict[str, tuple[str, str]] = {}  # op_id -> (remetente, destino), de note_transfer
        # maior reserva (taxa, abastecimento, devolução) já feita por operação
        self._peak: dict[str, tuple[int, int, int]] = {}

    # ------------------------------------------------------------------ contadores
    @property
    def owner(self) -> str | None:
        """Dona (minúsculas) usada para separar a devolução, ou ``None``."""
        return self._owner

    @property
    def fees_confirmed_wei(self) -> int:
        return sum(self._confirmed.values())

    @property
    def fees_reserved_wei(self) -> int:
        return sum(self._reserved.values())

    @property
    def funded_wei(self) -> int:
        return sum(self._funded.values())

    @property
    def funding_reserved_wei(self) -> int:
        return sum(self._funding_reserved.values())

    @property
    def returned_wei(self) -> int:
        return sum(self._returned.values())

    @property
    def return_reserved_wei(self) -> int:
        return sum(self._return_reserved.values())

    @property
    def external_out_wei(self) -> int:
        return sum(self._external.values())

    def totals(self) -> dict[str, int]:
        """Os contadores, para o ``dry-run`` e para o relatório (as chaves antigas ficam; a devolução vem à parte)."""
        with self._lock:
            return {
                "fees_confirmed_wei": self.fees_confirmed_wei,
                "fees_reserved_wei": self.fees_reserved_wei,
                "fees_total_wei": self.fees_confirmed_wei + self.fees_reserved_wei,
                "funded_wei": self.funded_wei,
                "funding_reserved_wei": self.funding_reserved_wei,
                "external_out_wei": self.external_out_wei,
                "ops_settled": len(self._confirmed),
                "ops_reserved": len(self._reserved),
                "returned_wei": self.returned_wei,
                "return_reserved_wei": self.return_reserved_wei,
            }

    # ------------------------------------------------------------------ movimentos
    @staticmethod
    def _amount(value: Any, label: str) -> int:
        if not _is_int(value) or value < 0:
            raise JournalError(f"razão de gastos: {label} deve ser inteiro não negativo (wei)")
        return int(value)

    def note_transfer(self, op_id: str, *, sender: str, to: str | None) -> None:
        """Anota remetente e destino de uma transferência ANTES da reserva (``try_reserve`` não os recebe).

        Só muda a classificação do valor reservado: devolução à dona em vez de abastecimento. A linha
        ``SIGNED`` reclassifica pelos endereços dela, de qualquer jeito.
        """
        with self._lock:
            self._notes[op_id] = (str(sender), "" if to is None else str(to))

    def _is_return(self, op_id: str, sender: str | None, to: str | None) -> bool:
        if sender is None and to is None and op_id in self._notes:
            sender, to = self._notes[op_id]
        return self._classify(sender, to, 1) == "return"

    def reserve(
        self,
        op_id: str,
        *,
        gas_limit: int,
        max_fee_wei: int,
        funding_wei: int = 0,
        sender: str | None = None,
        to: str | None = None,
    ) -> int:
        """Reserva ``gas_limit × max_fee_wei`` (``max_fee_wei`` é o ``maxFeePerGas``) para a operação.

        Uma substituição da mesma operação reserva o maior dos dois valores (só uma é minerada).
        ``funding_wei`` é o valor de uma transferência interna ainda sem recibo: abastecimento, ou
        devolução à dona quando ``sender``/``to`` (ou ``note_transfer``) dizem que é. Devolve a reserva.
        """
        amount = self._amount(gas_limit, "gas_limit") * self._amount(max_fee_wei, "max_fee_wei")
        funding = self._amount(funding_wei, "funding_wei")
        with self._lock:
            if op_id in self._confirmed:
                raise JournalError(f"razão de gastos: {op_id} já tem recibo; não se reserva de novo")
            self._reserved[op_id] = max(self._reserved.get(op_id, 0), amount)
            back = 0
            if funding:
                if self._is_return(op_id, sender, to):
                    back = max(self._return_reserved.get(op_id, 0), self._funding_reserved.pop(op_id, 0), funding)
                    self._return_reserved[op_id] = back
                    funding = 0
                else:
                    funding = max(self._funding_reserved.get(op_id, 0), self._return_reserved.pop(op_id, 0), funding)
                    self._funding_reserved[op_id] = funding
            peak = self._peak.get(op_id, (0, 0, 0))
            if back:  # reclassificada como devolução: o pico de abastecimento dela some
                self._peak[op_id] = (max(peak[0], amount), 0, max(peak[2], back))
            elif funding:
                self._peak[op_id] = (max(peak[0], amount), max(peak[1], funding), 0)
            else:
                self._peak[op_id] = (max(peak[0], amount), peak[1], peak[2])
            return self._reserved[op_id]

    def release(self, op_id: str) -> None:
        """Tira a reserva de uma operação que não será minerada (nonce consumido por outra transação)."""
        with self._lock:
            self._reserved.pop(op_id, None)
            self._funding_reserved.pop(op_id, None)
            self._return_reserved.pop(op_id, None)

    def settle(self, op_id: str, *, gas_used: int, effective_gas_price_wei: int, status: int = 1) -> int:
        """Troca a reserva pela taxa paga (``gas_used × effective_gas_price``); devolve a taxa.

        Com ``status == 1``, a transferência interna reservada para a operação passa a
        ``funded_wei`` (ou a ``returned_wei``, se for devolução); com ``status == 0`` (revertida) o
        valor não saiu, e a reserva some.
        """
        fee = self._amount(gas_used, "gas_used") * self._amount(effective_gas_price_wei, "effective_gas_price_wei")
        with self._lock:
            self._reserved.pop(op_id, None)
            self._confirmed[op_id] = fee
            funding = self._funding_reserved.pop(op_id, None)
            if funding and status == 1:
                self._funded[op_id] = funding
            back = self._return_reserved.pop(op_id, None)
            if back and status == 1:
                self._returned[op_id] = back
            return fee

    def add_funding(self, op_id: str, value_wei: int) -> None:
        """Registra transferência interna confirmada (idempotente por ``op_id``)."""
        value = self._amount(value_wei, "value_wei")
        with self._lock:
            self._funding_reserved.pop(op_id, None)
            self._funded[op_id] = value

    def add_external_out(self, op_id: str, value_wei: int) -> None:
        """Registra valor assinado para fora da carteira (o teto é zero: ``assert_within`` recusa)."""
        value = self._amount(value_wei, "value_wei")
        with self._lock:
            self._external[op_id] = max(self._external.get(op_id, 0), value)

    def _reopen(self, op_id: str) -> None:
        """Operação cuja inclusão sumiu numa reorganização: a taxa volta a ser reserva (pelo pico)."""
        with self._lock:
            self._confirmed.pop(op_id, None)
            reservation, funding, back = self._peak.get(op_id, (0, 0, 0))
            self._reserved[op_id] = max(self._reserved.get(op_id, 0), reservation)
            moved = self._funded.pop(op_id, None)
            if moved or funding:
                self._funding_reserved[op_id] = max(moved or 0, funding)
            returned = self._returned.pop(op_id, None)
            if returned or back:
                self._return_reserved[op_id] = max(returned or 0, back)

    # ------------------------------------------------------------------ tetos
    def assert_within(
        self,
        *,
        max_total_fee_wei: int,
        max_tx_fee_wei: int,
        max_funding_wei: int,
        chain_id: int | None = None,
    ) -> None:
        """Levanta ``BudgetExceeded`` se algum contador passa do teto.

        Confere: taxas confirmadas + reservadas ≤ ``max_total_fee_wei``; cada reserva e cada taxa
        paga ≤ ``max_tx_fee_wei``; abastecimento confirmado + reservado ≤ ``max_funding_wei``; saída
        para fora da carteira igual a zero; com ``chain_id``, também os tetos máximos do código
        (``networks.HARD_CAPS``). A devolução à dona não entra no abastecimento (nem no teto do código).
        """
        with self._lock:
            fees = self.fees_confirmed_wei + self.fees_reserved_wei
            funding = self.funded_wei + self.funding_reserved_wei
            if fees > max_total_fee_wei:
                raise BudgetExceeded(
                    f"taxas confirmadas ({self.fees_confirmed_wei} wei) + reservadas ({self.fees_reserved_wei} wei) "
                    f"= {fees} wei acima do teto de {max_total_fee_wei} wei"
                )
            for label, values in (("reserva", self._reserved), ("taxa paga", self._confirmed)):
                for op_id, value in values.items():
                    if value > max_tx_fee_wei:
                        raise BudgetExceeded(f"{label} de {op_id} ({value} wei) acima do teto por transação de {max_tx_fee_wei} wei")
            if funding > max_funding_wei:
                raise BudgetExceeded(
                    f"abastecimento cumulativo ({self.funded_wei} wei confirmados + {self.funding_reserved_wei} wei "
                    f"reservados) acima do teto de {max_funding_wei} wei"
                )
            if self.external_out_wei > 0:
                raise BudgetExceeded(
                    f"saída para fora da carteira de {self.external_out_wei} wei: o teto é zero "
                    f"({', '.join(sorted(self._external))})"
                )
            if chain_id is not None:
                assert_within_hard_caps(chain_id, total_fee_wei=fees, funding_wei=funding)

    def try_reserve(
        self,
        op_id: str,
        *,
        gas_limit: int,
        max_fee_wei: int,
        funding_wei: int = 0,
        max_total_fee_wei: int,
        max_tx_fee_wei: int,
        max_funding_wei: int,
        chain_id: int | None = None,
        sender: str | None = None,
        to: str | None = None,
    ) -> int:
        """Reserva e confere os tetos de uma vez; se algum estourar, desfaz a reserva e levanta."""
        with self._lock:
            stores = (self._reserved, self._funding_reserved, self._return_reserved)
            before = tuple(store.get(op_id) for store in stores)
            peak = self._peak.get(op_id)
            amount = self.reserve(op_id, gas_limit=gas_limit, max_fee_wei=max_fee_wei, funding_wei=funding_wei,
                                  sender=sender, to=to)
            try:
                self.assert_within(max_total_fee_wei=max_total_fee_wei, max_tx_fee_wei=max_tx_fee_wei,
                                   max_funding_wei=max_funding_wei, chain_id=chain_id)
            except BaseException:
                for store, value in zip(stores, before):
                    if value is None:
                        store.pop(op_id, None)
                    else:
                        store[op_id] = value
                if peak is None:
                    self._peak.pop(op_id, None)
                else:
                    self._peak[op_id] = peak
                raise
            return amount

    # ------------------------------------------------------------------ reconstrução
    def _classify(self, sender: str | None, to: str | None, value: int) -> str | None:
        """``"return"`` (de outra conta da carteira para a dona), ``"funding"`` (outra conta da carteira),
        ``"external"`` (fora dela) ou ``None`` (sem valor ou para si)."""
        if not value:
            return None
        if to is not None and sender is not None and to.lower() == sender.lower():
            return None
        if to is not None and self._wallet is not None and to.lower() in self._wallet:
            if (self._owner is not None and to.lower() == self._owner and sender is not None
                    and sender.lower() in self._wallet and sender.lower() != self._owner):
                return "return"
            return "funding"
        return "external"

    def apply(self, entry: Mapping[str, Any]) -> None:
        """Incorpora uma linha do diário (``SIGNED``, ``REPLACED``, ``RECEIPT``, ``BURNED``, ``REORGED``)."""
        event = entry.get("event")
        op_id = entry.get("op_id")
        if op_id is None:
            return
        if event == "SIGNED":
            value = entry.get("value_wei") or 0
            kind = self._classify(entry.get("sender"), entry.get("to"), value)
            self.reserve(op_id, gas_limit=entry["gas_limit"], max_fee_wei=entry["max_fee_per_gas_wei"],
                         funding_wei=value if kind in ("funding", "return") else 0,
                         sender=entry.get("sender"), to=entry.get("to"))
            if kind == "external":
                self.add_external_out(op_id, value)
        elif event == "REPLACED":
            if op_id not in self._confirmed:
                self.reserve(op_id, gas_limit=entry["gas_limit"], max_fee_wei=entry["max_fee_per_gas_wei"])
        elif event == "RECEIPT":
            self.settle(op_id, gas_used=entry["gas_used"], effective_gas_price_wei=entry["effective_gas_price_wei"],
                        status=entry["status"])
        elif event == "BURNED":
            self.release(op_id)
        elif event == "REORGED" and entry.get("new_block_hash") is None:
            self._reopen(op_id)

    @classmethod
    def from_entries(
        cls,
        entries: Iterable[Mapping[str, Any]],
        *,
        wallet_addresses: Iterable[str] | None = None,
        owner: str | None = None,
    ) -> "SpendLedger":
        """Razão reconstruído das linhas (de todos os diários da rede), na ordem dada.

        ``wallet_addresses`` são as contas da carteira: transferência com valor para outra delas é
        abastecimento; para qualquer outro destino, saída. Sem a lista, toda transferência com
        valor para outra conta conta como saída (o lado seguro). Com ``owner`` (a dona), o valor que
        outra conta da carteira manda à dona é devolução (``returned_wei``), fora do abastecimento.
        """
        ledger = cls(wallet_addresses=wallet_addresses, owner=owner)
        for entry in entries:
            ledger.apply(entry)
        return ledger

    @classmethod
    def from_network(
        cls,
        network_dir: str | os.PathLike[str],
        *,
        wallet_addresses: Iterable[str] | None = None,
        owner: str | None = None,
        strict: bool = False,
    ) -> "SpendLedger":
        """Razão de todos os diários abaixo de ``network_dir`` (uma pasta de sessão nova não zera o histórico).

        ``strict`` (caminho de envio com ``--execute``): diário danificado é ``JournalError``, e não
        operação sumida do razão (contadores subestimados). ``owner``: ver ``SpendLedger``.
        """
        return cls.from_entries(load_network_entries(network_dir, strict=strict),
                                wallet_addresses=wallet_addresses, owner=owner)


# ---------------------------------------------------------------------------- manifesto
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_files(directory: Path, base: Path, manifest: Path, exclude: Sequence[str]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        relative_to_dir = path.relative_to(directory)
        if any(part.startswith(".") for part in relative_to_dir.parts):
            continue  # temporários de gravação atômica e arquivos ocultos
        if path.is_symlink():
            raise JournalError(f"manifesto: ligação simbólica não é aceita ({relative_to_dir.as_posix()})")
        if not path.is_file() or path == manifest:
            continue
        name = relative_to_dir.as_posix()
        if any(fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(path.name, pattern) for pattern in exclude):
            continue
        relative = path.relative_to(base).as_posix()
        if "\n" in relative or "\\" in relative:
            raise JournalError("manifesto: nome de arquivo com quebra de linha ou barra invertida")
        files[relative] = path
    return files


def _resolve_manifest_args(directory: Any, base: Any, name: str) -> tuple[Path, Path, Path]:
    root = Path(directory).resolve()
    base_path = Path(base).resolve() if base is not None else root
    try:
        root.relative_to(base_path)
    except ValueError:
        raise JournalError("manifesto: base tem de conter a pasta do manifesto") from None
    return root, base_path, root / name


def write_manifest(
    directory: str | os.PathLike[str],
    *,
    name: str = MANIFEST_NAME,
    base: str | os.PathLike[str] | None = None,
    exclude: Sequence[str] = (),
) -> Path:
    """Grava ``<directory>/MANIFEST.sha256`` com o SHA-256 de todos os arquivos abaixo da pasta.

    Formato de ``shasum -a 256`` (``<hex>  <caminho>``), em ordem de caminho, com caminhos
    relativos a ``base`` (padrão: a própria pasta; ``shasum -a 256 -c`` roda de dentro dela).
    Ficam de fora o próprio manifesto, arquivos e pastas ocultos (temporários) e os padrões de
    ``exclude``. Ligação simbólica é erro. Gravação atômica, com sincronização física.
    """
    root, base_path, manifest = _resolve_manifest_args(directory, base, name)
    files = _manifest_files(root, base_path, manifest, exclude)
    lines = [f"{_sha256_file(path)}  {relative}\n" for relative, path in sorted(files.items())]
    _atomic_write_bytes(manifest, "".join(lines).encode("utf-8"), mode=0o644)
    return manifest


def verify_manifest(
    directory: str | os.PathLike[str],
    *,
    name: str = MANIFEST_NAME,
    base: str | os.PathLike[str] | None = None,
    exclude: Sequence[str] = (),
) -> list[str]:
    """Confere o manifesto contra a pasta; devolve os problemas (lista vazia: íntegro).

    Acusa: manifesto ausente ou com linha malformada ou repetida; arquivo ``alterado`` (SHA-256
    diferente), ``faltando`` (listado e ausente) e ``a mais`` (presente e não listado).
    """
    root, base_path, manifest = _resolve_manifest_args(directory, base, name)
    if not manifest.is_file():
        return [f"manifesto ausente: {name}"]
    problems: list[str] = []
    listed: dict[str, str] = {}
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        match = _MANIFEST_LINE_RE.match(line)
        if not match:
            problems.append(f"linha {number} do manifesto malformada")
            continue
        digest, relative = match.groups()
        if relative in listed:
            problems.append(f"repetido no manifesto: {relative}")
            continue
        listed[relative] = digest
    try:
        present = _manifest_files(root, base_path, manifest, exclude)
    except JournalError as exc:
        return problems + [str(exc)]
    for relative, digest in sorted(listed.items()):
        path = present.get(relative)
        if path is None:
            problems.append(f"faltando: {relative}")
        elif _sha256_file(path) != digest:
            problems.append(f"alterado: {relative}")
    for relative in sorted(set(present) - set(listed)):
        problems.append(f"a mais: {relative}")
    return problems
