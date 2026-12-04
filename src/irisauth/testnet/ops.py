"""Operações da campanha em testnet: contexto da rede, artefato fixado, carteira, ensaio, fumaça, implantação,
abastecimento, devolução e varredura de segredos.

Cada operação parte de um :class:`NetworkContext` (:func:`open_context`), que monta, em UM lugar, tudo
o que um comando da rede usa: configuração efetiva (YAML mais adendo), guarda de RPC
(``allow_send`` só com ``--execute``), carteira (``PublicWallet`` no ensaio; ``Wallet.from_env_file``
com ``--execute`` ou ``--read-secrets``; ``Wallet.for_local_dev`` no nó local), plano, registro de
implantação, artefato fixado, trava de arquivo com PID por rede e o arquivo ``STOP``. Ensaio por
construção: sem ``execute`` a carteira não assina e o guarda não envia.

Operações (todas devolvem um dicionário serializável e escrevem o relato pela função ``out``):

- :func:`pin_artifact`: copia o artefato do contrato para ``paths.pinned`` como
  ``IrisRegistry-<sha256[:12]>.json`` (gravação única), com a varredura de opcodes (recusa opcode
  posterior a Shanghai), os ``keccak256`` do código de criação e de execução, o compilador e o
  ``sha256`` de ``IrisRegistry.sol`` e de ``hardhat.config.ts``;
- :func:`wallet_report`: endereços, papéis, saldos e nonces na rede, sonda de mainnet (A14); com
  ``read_secrets`` e ``write_addresses``, regrava ``secrets/testnet_addresses.json`` (só endereços)
  depois de confirmação interativa;
- :func:`dry_run`: ensaio de um estágio (``d0``..``d3`` ou ``todos``): gás de cada transação
  planejada com a fonte (``no``, ``tabela``, ``teto`` ou ``plano``), os três contadores (taxas,
  abastecimento, saída externa) contra os tetos e o plano de abastecimento por conta. Lê o mínimo
  da rede (chain ID, cabeçalho ``latest``, estimativas que dependem só do que já existe, saldos das
  contas abastecidas) e não envia nada;
- :func:`smoke_send`: autotransferência de valor zero da dona em cada ponto de envio (``send`` e
  ``fallback``); com ``stamp_protocol``, os 32 bytes do hash do protocolo como dados;
- :func:`deploy`: implantação retomável pelo cliente assinado (``deploy_contract`` e um
  ``set_operator`` por operadora, cada um com o seu ``op_id``), conferência de código, dona e
  operadoras em dois operadores e registro ``<deployments>/<rede>.json`` (``O_EXCL``);
  ``confirm_owner`` tem de ser a dona efetiva da carteira;
- :func:`fund`: déficit por conta (``alvo do estágio − saldo``), com teto por conta e cumulativo, e
  conferência de saldo em ``send`` e na testemunha depois de cada transferência; idempotente;
- :func:`sweep`: devolve à dona o saldo de operadoras e titulares (opcional, depois do fechamento);
- :func:`secrets_scan`: varre os arquivos não ignorados pelo Git e imprime só os nomes dos que
  contêm segredo carregado (trava B11).

Antes de todo envio: histórico da rede lido de forma estrita (com ``execute``, diário danificado no
meio é :class:`HistoryDamaged`, código 2, já em :func:`open_context`, e de novo no diário da operação,
no razão de gastos e nas listas de operações feitas; ensaio e relatório seguem pulando a linha com
aviso), pré-voo com invariante de saldo (:mod:`irisauth.testnet.preflight`), sonda de mainnet na
construção do remetente, conferência do plano contra a carteira e do arquivo ``STOP`` antes de cada
transação. O razão recebe a dona: a devolução (``sweep``) é contador próprio, fora do abastecimento. A trava A19 (protocolo congelado) e a confirmação do chain ID ficam na
linha de comando (:mod:`irisauth.testnet.cli`), que passa o resultado em ``frozen``.

Exemplo (ensaio, só leitura):
    from irisauth.testnet.config import load_config
    from irisauth.testnet.ops import dry_run, open_context
    cfg = load_config()
    with open_context(cfg, "hoodi", execute=False) as ctx:
        report = dry_run(ctx, stage="d0")
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, ClassVar, Final, Iterable, Mapping, Sequence

from eth_utils import keccak, to_checksum_address

from irisauth.chain.networks import (
    LOCAL_CHAIN_ID,
    BudgetExceeded,
    ContractStateMismatch,
    FeeCapExceeded,
    SafetyRefusal,
    gwei_to_wei,
    redact_url,
)

__all__ = [
    "DEPLOYMENT_SCHEMA",
    "PINNED_SCHEMA",
    "POST_SHANGHAI_OPCODES",
    "STAGES",
    "LockBusy",
    "NetworkContext",
    "NetworkLock",
    "HistoryDamaged",
    "OpsRefusal",
    "PlannedTx",
    "StopRequested",
    "deploy",
    "deployment_path",
    "dry_run",
    "fund",
    "funding_plan",
    "load_pinned_artifact",
    "open_context",
    "pin_artifact",
    "planned_transactions",
    "scan_opcodes",
    "secrets_scan",
    "smoke_send",
    "sweep",
    "wallet_report",
]

#: Esquema do registro de implantação em rede pública (as chaves do esquema 1 continuam com o mesmo nome).
DEPLOYMENT_SCHEMA: Final[str] = "irisauth-deployment/2"
#: Esquema do artefato fixado.
PINNED_SCHEMA: Final[str] = "irisauth-pinned-artifact/1"
#: Estágios do plano (degraus da escada de escopo).
STAGES: Final[tuple[str, ...]] = ("d0", "d1", "d2", "d3")
#: Opcodes criados depois de Shanghai (Cancun e Osaka): o artefato fixado não pode usá-los.
POST_SHANGHAI_OPCODES: Final[Mapping[int, str]] = {
    0x1E: "CLZ", 0x49: "BLOBHASH", 0x4A: "BLOBBASEFEE", 0x5C: "TLOAD", 0x5D: "TSTORE", 0x5E: "MCOPY",
}
_PUSH0: Final[int] = 0x5F
#: Limite de código de execução (EIP-170).
_MAX_RUNTIME_BYTES: Final[int] = 24_576
#: Maior arquivo lido pela varredura de segredos (os maiores são listados como não lidos).
_SCAN_MAX_BYTES: Final[int] = 8 * 1024 * 1024
#: Pendentes por conta numa rajada (degrau 3): a reserva cobre todas.
_BURST_PENDING: Final[int] = 16

OutFn = Callable[[str], None]


# ---------------------------------------------------------------------------- erros
class OpsRefusal(SafetyRefusal):
    """Recusa de uma operação (dona não confirmada, registro ausente, plano divergente...). Código 2."""


class LockBusy(SafetyRefusal):
    """Outra execução da mesma rede segura a trava de arquivo (A13). Código 2."""


class HistoryDamaged(OpsRefusal):
    """Diário da rede danificado no caminho de envio (``--execute``): nada é assinado nem enviado. Código 2.

    Com o histórico lido de forma estrita, uma linha danificada no meio de um diário não some calada
    do índice de operações e do razão de gastos (contadores subestimados, dona ressincronizada). A
    linha final incompleta (queda no meio da escrita) e as marcadas com ``TORN_LINE`` seguem aceitas.
    """


class StopRequested(RuntimeError):
    """Arquivo ``STOP`` da rede encontrado: a operação parou antes da próxima transação. Código 4."""

    exit_code: ClassVar[int] = 4


def _strict_history(call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Roda ``call`` (leitura estrita do histórico) e troca ``JournalError`` por ``HistoryDamaged`` (código 2)."""
    from irisauth.chain.journal import JournalError

    try:
        return call(*args, **kwargs)
    except JournalError as exc:
        raise HistoryDamaged(f"histórico da rede danificado: {exc}") from None


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _eth(wei: int | None) -> str:
    if wei is None:
        return "-"
    return f"{wei / 10**18:.6f}"


def _write_once(path: Path, payload: bytes) -> None:
    from irisauth.chain.journal import durable_sync, sync_directory

    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, payload)
        durable_sync(fd)
    finally:
        os.close(fd)
    sync_directory(path.parent)


def _json_bytes(document: Mapping[str, Any]) -> bytes:
    return (json.dumps(document, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive_name(path: Path) -> Path:
    n = 1
    while True:
        candidate = path.with_name(f"{path.stem}.{n}{path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


# ---------------------------------------------------------------------------- artefato fixado
def _split_metadata(code: bytes) -> bytes:
    """Código sem o sufixo de metadados do solc (CBOR com o tamanho nos dois últimos bytes)."""
    if len(code) < 2:
        return code
    length = int.from_bytes(code[-2:], "big")
    if 0 < length < len(code) - 2:
        metadata = code[-(length + 2):-2]
        if metadata[:1] in (b"\xa1", b"\xa2", b"\xa3") and b"solc" in metadata:
            return code[: -(length + 2)]
    return code


def _opcodes(code: bytes) -> list[tuple[int, int]]:
    """Varredura linear: ``(posição, opcode)``, pulando os dados imediatos de PUSH1..PUSH32."""
    found, position = [], 0
    while position < len(code):
        opcode = code[position]
        found.append((position, opcode))
        position += 1 + (opcode - 0x5F if 0x60 <= opcode <= 0x7F else 0)
    return found


def scan_opcodes(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Varredura do construtor e do código de execução (sem metadados): opcodes posteriores a Shanghai."""
    runtime = bytes.fromhex(str(artifact["deployedBytecode"])[2:])
    creation = bytes.fromhex(str(artifact["bytecode"])[2:])
    if not creation.endswith(runtime):
        raise OpsRefusal("o código de criação não termina com o código de execução: artefato inesperado")
    constructor = creation[: len(creation) - len(runtime)]
    runtime_code = _split_metadata(runtime)
    offenders: list[dict[str, Any]] = []
    for label, code in (("execucao", runtime_code), ("construtor", constructor)):
        for position, opcode in _opcodes(code):
            if opcode in POST_SHANGHAI_OPCODES:
                offenders.append({"part": label, "position": position, "opcode": POST_SHANGHAI_OPCODES[opcode]})
    push0 = sum(1 for _pos, op in _opcodes(runtime_code) if op == _PUSH0)
    return {"post_shanghai": offenders, "push0_count": push0, "runtime_bytes": len(runtime),
            "creation_bytes": len(creation), "max_opcode_fork": "shanghai" if not offenders else "posterior"}


def _blockchain_dir(cfg: Any) -> Path:
    return Path(cfg.root) / "blockchain"


def pin_artifact(cfg: Any, *, project_dir: str | os.PathLike[str] | None = None, out: OutFn = print,
                 created_at: str | None = None) -> dict[str, Any]:
    """Fixa o artefato do contrato em ``paths.pinned`` (gravação única; idempotente para o mesmo código).

    Não compila: artefato ausente ou mais velho que ``IrisRegistry.sol``/``hardhat.config.ts`` é
    recusa (rode ``npm run compile`` em ``blockchain/``). Opcode posterior a Shanghai é recusa.
    Um artefato fixado DIFERENTE já presente é recusa (o contrato fica congelado depois do primeiro).
    """
    from irisauth.chain.client import ARTIFACT_REL_PATH

    project = Path(project_dir) if project_dir is not None else _blockchain_dir(cfg)
    artifact_file = project / ARTIFACT_REL_PATH
    source = project / "contracts" / "IrisRegistry.sol"
    config = project / "hardhat.config.ts"
    if not artifact_file.is_file():
        raise OpsRefusal(f"artefato do contrato ausente ({ARTIFACT_REL_PATH}): rode `npm run compile` em blockchain/")
    stale = [p.name for p in (source, config) if p.exists() and p.stat().st_mtime > artifact_file.stat().st_mtime]
    if stale:
        raise OpsRefusal(f"artefato mais velho que {', '.join(stale)}: rode `npm run compile` em blockchain/ antes")
    artifact = json.loads(artifact_file.read_text(encoding="utf-8"))
    for key in ("abi", "bytecode", "deployedBytecode", "immutableReferences"):
        if key not in artifact:
            raise OpsRefusal(f"artefato sem a chave {key!r}")
    scan = scan_opcodes(artifact)
    if scan["post_shanghai"]:
        raise OpsRefusal(f"opcode posterior a Shanghai no artefato: {scan['post_shanghai'][:3]}; nada foi fixado")
    if scan["runtime_bytes"] > _MAX_RUNTIME_BYTES:
        raise OpsRefusal("código de execução acima do limite do EIP-170")
    build_id = artifact.get("buildInfoId")
    build_file = project / "artifacts" / "build-info" / f"{build_id}.json"
    if not build_id or not build_file.is_file():
        raise OpsRefusal("build-info do artefato ausente: parâmetros do compilador não conferíveis")
    build = json.loads(build_file.read_text(encoding="utf-8"))
    settings = (build.get("input") or {}).get("settings") or {}
    optimizer = settings.get("optimizer") or {}
    compiler = {
        "solc": build.get("solcVersion"), "solcLongVersion": build.get("solcLongVersion"),
        "optimizer": {"enabled": bool(optimizer.get("enabled")), "runs": optimizer.get("runs")},
        "evmVersion": settings.get("evmVersion"), "viaIR": bool(settings.get("viaIR", False)),
    }
    pinned_dir = Path(cfg.path("pinned"))
    for existing in sorted(pinned_dir.glob("IrisRegistry-*.json")) if pinned_dir.is_dir() else []:
        data = json.loads(existing.read_text(encoding="utf-8"))
        if all(data.get(k) == artifact[k] for k in ("abi", "bytecode", "deployedBytecode")):
            digest = _sha256_file(existing)
            out(f"artefato já fixado: {existing.name} (sha256 {digest}); nada a fazer")
            return {"path": existing, "sha256": digest, "created": False, "scan": data.get("opcodeScan")}
        raise OpsRefusal(f"já existe artefato fixado diferente ({existing.name}): o contrato está congelado")
    document = {
        "schema": PINNED_SCHEMA, "contractName": artifact.get("contractName", "IrisRegistry"),
        "sourceName": artifact.get("sourceName"), "abi": artifact["abi"], "bytecode": artifact["bytecode"],
        "deployedBytecode": artifact["deployedBytecode"], "immutableReferences": artifact["immutableReferences"],
        "linkReferences": artifact.get("linkReferences", {}),
        "deployedLinkReferences": artifact.get("deployedLinkReferences", {}),
        "compiler": compiler, "buildInfoId": build_id,
        "creationCodeKeccak256": "0x" + keccak(hexstr=artifact["bytecode"]).hex(),
        "runtimeCodeKeccak256": "0x" + keccak(hexstr=artifact["deployedBytecode"]).hex(),
        "runtimeCodeMasked": "posições de immutableReferences zeradas (como no artefato)",
        "creationCodeBytes": scan["creation_bytes"], "runtimeCodeBytes": scan["runtime_bytes"],
        "opcodeScan": scan,
        "sources": {"contracts/IrisRegistry.sol": _sha256_file(source) if source.exists() else None,
                    "hardhat.config.ts": _sha256_file(config) if config.exists() else None},
        "pinnedAt": created_at or _now(), "pinnedBy": "irisauth.testnet.ops",
    }
    payload = _json_bytes(document)
    digest = _sha256_bytes(payload)
    target = pinned_dir / f"IrisRegistry-{digest[:12]}.json"
    _write_once(target, payload)
    out(f"artefato fixado: {target.name} (sha256 {digest})")
    out(f"  solc {compiler['solc']}, otimizador {compiler['optimizer']}, evmVersion {compiler['evmVersion']}, "
        f"viaIR {compiler['viaIR']}; opcodes até Shanghai (PUSH0 {scan['push0_count']}x); "
        f"execução {scan['runtime_bytes']} bytes")
    return {"path": target, "sha256": digest, "created": True, "scan": scan}


def load_pinned_artifact(cfg: Any) -> tuple[dict[str, Any], Path, str]:
    """O artefato fixado (único em ``paths.pinned``), o caminho e o ``sha256`` (que tem de bater com o nome)."""
    from irisauth.testnet.protocol import pinned_artifact

    path, digest = pinned_artifact(cfg)
    if not path.name.startswith(f"IrisRegistry-{digest[:12]}"):
        raise OpsRefusal(f"artefato fixado {path.name} com sha256 que não corresponde ao nome: arquivo alterado")
    document = json.loads(path.read_text(encoding="utf-8"))
    return document, path, digest


# ---------------------------------------------------------------------------- trava de arquivo
class NetworkLock:
    """Trava exclusiva por rede (``fcntl.flock``) com o PID gravado; outra execução da rede é recusa (A13)."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._fd: int | None = None

    def acquire(self) -> "NetworkLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            try:
                holder = os.pread(fd, 64, 0).decode("ascii", "replace").strip() or "?"
            finally:
                os.close(fd)
            raise LockBusy(f"outra execução segura a trava da rede ({self.path.name}, PID {holder}): uma por vez") from None
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()}\n".encode("ascii"), 0)
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            os.ftruncate(self._fd, 0)
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "NetworkLock":
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()


# ---------------------------------------------------------------------------- contexto da rede
def deployment_path(cfg: Any, network: str) -> Path:
    """``<deployments>/<rede>.json`` (registro de implantação de gravação única)."""
    return Path(cfg.path("deployments")) / f"{network}.json"


@dataclass
class NetworkContext:
    """Tudo o que um comando de uma rede usa, montado por :func:`open_context` (ver o docstring do módulo)."""

    cfg: Any
    name: str
    network: Any
    resolved: Any
    network_dir: Path
    wal_dir: Path
    deployment_file: Path
    anchor_path: Path
    guard: Any
    wallet: Any
    execute: bool
    plan: dict[str, Any] | None
    deployment: dict[str, Any] | None
    artifact: dict[str, Any] | None
    artifact_path: Path | None
    artifact_sha256: str | None
    frozen: Any = None
    out: OutFn = print
    allow_mainnet_history: bool = False
    allow_mainnet_unknown: bool = False
    lock: NetworkLock | None = None
    journal: Any = None
    sleep: Callable[[float], None] = time.sleep
    mainnet_guards: Callable[[], list] | None = None
    _rpc_sink: Callable[[dict], None] | None = field(default=None, repr=False)
    _mainnet_usage: dict[tuple, dict] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ ciclo de vida
    def __enter__(self) -> "NetworkContext":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.journal is not None:
            try:
                self.journal.close()
            except Exception:  # noqa: BLE001 - fechamento não esconde o erro original
                pass
            self.journal = None
        try:
            self.guard.close()
        finally:
            if self.lock is not None:
                self.lock.release()
                self.lock = None

    @property
    def chain_id(self) -> int:
        return int(self.network.chain_id)

    @property
    def local(self) -> bool:
        return self.chain_id == LOCAL_CHAIN_ID

    @property
    def stop_file(self) -> Path:
        return self.network_dir / "STOP"

    def check_stop(self, journal: Any = None) -> None:
        """Arquivo ``STOP`` da rede: para antes da próxima transação (código 4)."""
        if self.stop_file.exists():
            target = journal or self.journal
            if target is not None:
                target.append("STOP", None, source="arquivo")
            raise StopRequested(f"arquivo STOP em {self.stop_file}: parada antes da próxima transação")

    def confirm_chain(self, chain_id: int) -> None:
        """``--confirm-chain-id``: tem de ser o que o ponto de envio responde (A13)."""
        answer = _hex_int(self.guard.call("eth_chainId"))
        if answer != int(chain_id) or answer != self.chain_id:
            raise OpsRefusal(f"--confirm-chain-id {chain_id}, mas o ponto de envio respondeu {answer}: nada é enviado")

    def mainnet_check(self, addresses: Sequence[str]) -> None:
        """Trava A14: uso em mainnet das contas, em três estados (só leitura, pontos de ``mainnet_probe_urls``).

        A sonda roda uma vez por contexto e por conjunto de endereços (cada remetente construído
        chama esta função; a decisão das flags é refeita a cada chamada).
        """
        from irisauth.chain.wallet import assert_mainnet_usage_allowed, mainnet_usage, read_only_guards

        key = tuple(sorted(a.lower() for a in addresses))
        usage = self._mainnet_usage.get(key)
        if usage is None:
            guards = self.mainnet_guards() if self.mainnet_guards is not None else read_only_guards(
                list(self.cfg.mainnet_probe_urls), 1, request_timeout_s=float(self.cfg.rpc.request_timeout_s))
            try:
                usage = mainnet_usage(list(addresses), guards)
            finally:
                for guard in guards:
                    guard.close()
            self._mainnet_usage[key] = usage
        assert_mainnet_usage_allowed(usage, allow_history=self.allow_mainnet_history,
                                     allow_unknown=self.allow_mainnet_unknown)

    # ------------------------------------------------------------------ diário, remetente e cliente
    def open_journal(self, session_id: str) -> Any:
        """Diário da operação (``<rede>/sessoes/<id>/journal.jsonl``), com o histórico da rede; grava ``rpc.jsonl``."""
        from irisauth.chain.journal import Journal

        if self.journal is not None:
            self.journal.close()
        # com --execute o histórico é lido de forma estrita: linha danificada é recusa, não operação sumida
        self.journal = _strict_history(Journal.open_session, self.network_dir, self.wal_dir, session_id,
                                       secret_check=self.wallet.secret_check, strict=self.execute)
        self._rpc_sink = self.journal.rpc_recorder()
        return self.journal

    def record_rpc(self, record: dict) -> None:
        sink = self._rpc_sink
        if sink is not None:
            sink(record)

    def signing_policy(self, *, contract: str | None = None, allow_deploy: bool | None = None) -> Any:
        from irisauth.chain.wallet import SigningPolicy

        net = self.network
        address = contract if contract is not None else (self.deployment or {}).get("address")
        return SigningPolicy(
            chain_id=self.chain_id, contract=address,
            allow_deploy=(address is None) if allow_deploy is None else allow_deploy,
            funding_recipients=frozenset(self.wallet.addresses),
            max_gas_limit=max(int(v) for v in net.gas.ceilings.values()),
            max_fee_per_gas_wei=net.fees.max_fee_cap_wei, max_fee_per_tx_wei=net.caps.max_tx_fee_wei,
            max_value_wei=net.funding.max_per_account_wei,
        )

    def spend_ledger(self) -> Any:
        """Razão de gastos da rede (todos os diários), com a dona para separar a devolução do abastecimento.

        Com ``--execute`` a leitura é estrita (``HistoryDamaged`` se algum diário estiver danificado).
        """
        from irisauth.chain.journal import SpendLedger

        return _strict_history(SpendLedger.from_network, self.network_dir, wallet_addresses=self.wallet.addresses,
                               owner=self.wallet.owner, strict=self.execute)

    def network_entries(self) -> list[dict[str, Any]]:
        """Linhas de todos os diários da rede (estrito com ``--execute``)."""
        from irisauth.chain.journal import load_network_entries

        return _strict_history(load_network_entries, self.network_dir, strict=self.execute)

    def build_sender(self, journal: Any, *, guard: Any = None, caps: Any = None, policy: Any = None) -> Any:
        """``SignedSender`` da rede: política, taxas, gás e tetos da configuração efetiva; razão dos diários."""
        from irisauth.chain.sender import SignedSender

        net = self.network
        guard = guard or self.guard
        ledger = self.spend_ledger()
        return SignedSender(
            wallet=self.wallet, guard=guard, policy=policy or self.signing_policy(), fees=net.fee_policy(),
            gas=net.gas_policy(), ledger=ledger, journal=journal, execute=self.execute,
            caps=caps or net.spend_caps(), slot_seconds=None if self.local else float(net.slot_seconds),
            receipt_poll_ms=20.0 if self.local else float(net.timing.receipt_poll_ms),
            rebroadcast_after_s=float(net.timing.rebroadcast_after_s),
            replacement_auto=int(net.replacement.auto), bump_percent=float(net.replacement.bump_percent),
            mainnet_check=None if self.local else self.mainnet_check, sleep=self.sleep,
        )

    def build_client(self, sender: Any) -> Any:
        """Cliente assinado sobre o remetente, com o artefato fixado e o contrato do registro (se houver)."""
        from irisauth.chain.signed_client import SignedIrisRegistryClient

        if self.artifact is None:
            raise OpsRefusal("sem artefato fixado em paths.pinned: rode `pin-artifact` antes")
        net = self.network
        return SignedIrisRegistryClient(
            sender.guard, sender, artifact=self.artifact, chain_id=self.chain_id,
            address=(self.deployment or {}).get("address"),
            receipt_timeout_s=60.0 if self.local else float(net.timing.receipt_timeout_s),
            receipt_poll_ms=20.0 if self.local else float(net.timing.receipt_poll_ms),
        )

    def session_start(self, journal: Any, command: str, **extra: Any) -> None:
        """Linha ``SESSION_START`` da operação, com os hashes do protocolo e do adendo (A19)."""
        frozen = self.frozen
        fields: dict[str, Any] = {
            "network": self.name, "chain_id": self.chain_id, "kind": "operacao", "command": command,
            "owner": self.wallet.owner, "owner_source": getattr(self.wallet, "owner_source", None),
            "send_endpoint": self.guard.endpoint_for("send").name,
        }
        if frozen is not None:
            fields.update(protocol_sha256=frozen.protocol_sha256, config_sha256=frozen.config_sha256,
                          addendum_sha256=frozen.addendum_sha256, code_id=frozen.code_id)
        fields.update(extra)
        journal.append("SESSION_START", None, **fields)
        change = getattr(frozen, "code_change", None) if frozen is not None else None
        if change:
            data = change.get("data", change)
            journal.append("CODE_CHANGE", None, old_code_id=str(data.get("old_code_id")),
                           new_code_id=str(data.get("new_code_id")), reason=str(change.get("reason", "")))


def _wallet_for(cfg: Any, network: str, chain_id: int, *, execute: bool, read_secrets: bool,
                expected_owner: str | None) -> Any:
    from irisauth.chain.wallet import PublicWallet, Wallet

    if network == "local":
        dev = Wallet.for_local_dev(operator_indices=cfg.wallet.operator_indices, holder_indices=cfg.wallet.holder_indices,
                                   owner_index=cfg.wallet.owner_index)
        return dev if execute else dev.public()
    if execute or read_secrets:
        # com --execute os endereços derivados têm de ser os do arquivo público; com --read-secrets
        # sozinho, não (é assim que `wallet --read-secrets --write-addresses` regrava o arquivo)
        addresses = Path(cfg.path("public_addresses"))
        return Wallet.from_env_file(
            cfg.path("secrets_env"), chain_id=chain_id, owner_index=cfg.wallet.owner_index,
            operator_indices=cfg.wallet.operator_indices, holder_indices=cfg.wallet.holder_indices,
            expected_owner=expected_owner, addresses_file=addresses if (execute and addresses.exists()) else None,
        )
    return PublicWallet.from_addresses_file(cfg.path("public_addresses"))


def _endpoints(cfg: Any, network: str, net: Any, wallet: Any) -> list:
    from irisauth.chain.rpcguard import Endpoint

    endpoints = net.guard_endpoints()
    private = getattr(wallet, "private_rpc_url", None)
    url = private() if callable(private) else None
    if url and cfg.private_rpc_network == network:
        # ponto com chave do autor (R3): assume o papel de envio; a testemunha e a reserva continuam
        endpoints = [e for e in endpoints if e.role != "send"]
        endpoints.insert(0, Endpoint(name="privado", role="send", operator="privado", url=url))
    return endpoints


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise OpsRefusal(f"{path.name}: JSON inválido") from None


def open_context(
    cfg: Any,
    network: str,
    *,
    execute: bool = False,
    read_secrets: bool = False,
    wallet: Any = None,
    frozen: Any = None,
    out: OutFn = print,
    allow_mainnet_history: bool = False,
    allow_mainnet_unknown: bool = False,
    lock: bool | None = None,
    endpoints: Sequence[Any] | None = None,
    guard_options: Mapping[str, Any] | None = None,
    network_dir: str | os.PathLike[str] | None = None,
    wal_dir: str | os.PathLike[str] | None = None,
    plan: Mapping[str, Any] | None = None,
    deployment_file: str | os.PathLike[str] | None = None,
    anchor_file: str | os.PathLike[str] | None = None,
    local_url: str | None = None,
    mainnet_guards: Callable[[], list] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> NetworkContext:
    """Monta o :class:`NetworkContext` de uma rede (``"hoodi"``, ``"sepolia"`` ou ``"local"``).

    Args:
        execute: carteira que assina e guarda que envia; sem isso, ensaio por construção.
        read_secrets: carteira de segredos mesmo sem ``execute`` (``wallet --read-secrets``).
        wallet: carteira já montada (testes; o nó local usa ``Wallet.for_local_dev``).
        frozen: resultado da trava A19 (``protocol.check_frozen``), passado pela linha de comando.
        lock: segura a trava de arquivo da rede (padrão: só com ``execute``).
        endpoints, guard_options, local_url: pontos e opções do guarda (padrão: os da configuração).
        network_dir, wal_dir, plan, deployment_file, anchor_file: caminhos e plano (padrão: os da
            configuração; o nó local exige ``network_dir``).
        mainnet_guards: fábrica dos guardas da sonda de mainnet (testes).
    """
    from irisauth.chain.rpcguard import Endpoint, RpcGuard
    from irisauth.testnet.config import resolve
    from irisauth.testnet.plan import load_plan, plan_path

    if network == "local":
        if network_dir is None:
            raise OpsRefusal("rede local exige network_dir (pasta do braço em results/testnet/local/)")
        net = cfg.local_network()
        resolved = None
        base_dir = Path(network_dir)
        default_deployment = base_dir / "implantacao.json"
        default_anchor = base_dir / "local.anchor.jsonl"
        default_wal = Path(cfg.path("wal")) / "local" / base_dir.name / "wal"
    else:
        resolved = frozen.resolved if frozen is not None else resolve(cfg, network)
        net = resolved.network
        base_dir = Path(network_dir) if network_dir is not None else cfg.network_dir(network)
        default_deployment = deployment_path(cfg, network)
        default_anchor = Path(cfg.path("deployments")) / f"{network}.anchor.jsonl"
        default_wal = cfg.wal_dir(network)
    if execute:
        # caminho de envio: histórico estrito ANTES de montar carteira e guarda (nada é lido da rede)
        from irisauth.chain.journal import load_network_entries

        _strict_history(load_network_entries, base_dir, strict=True)
    record_file = Path(deployment_file) if deployment_file is not None else default_deployment
    deployment = _read_json(record_file)
    if wallet is None:
        wallet = _wallet_for(cfg, network, net.chain_id, execute=execute, read_secrets=read_secrets,
                             expected_owner=(deployment or {}).get("owner"))
    if execute and not getattr(wallet, "can_sign", False):
        raise OpsRefusal("--execute com carteira que não assina")
    if deployment is not None and deployment.get("owner") and wallet.owner.lower() != str(deployment["owner"]).lower():
        raise ContractStateMismatch(
            f"dona da carteira ({wallet.owner}) diferente da dona do registro de implantação ({deployment['owner']})"
        )
    if plan is None and network != "local" and plan_path(cfg, network).exists():
        plan = load_plan(cfg, network)
    artifact = artifact_path = artifact_sha = None
    try:
        artifact, artifact_path, artifact_sha = load_pinned_artifact(cfg)
    except SafetyRefusal:
        artifact = None
    holder: dict[str, Any] = {}

    def recorder(record: dict) -> None:
        sink = holder.get("ctx")
        if sink is not None:
            sink.record_rpc(record)

    if endpoints is None:
        if network == "local" and local_url is not None:
            endpoints = [Endpoint("hardhat", "send", "Hardhat", local_url)]
        else:
            endpoints = _endpoints(cfg, network, net, wallet)
    options = dict(cfg.rpc.guard_options())
    if network == "local":
        options.update(requests_per_second=10_000.0, request_timeout_s=30.0)
    options.update(dict(guard_options or {}))
    guard = RpcGuard(list(endpoints), net.chain_id, allow_send=bool(execute), recorder=recorder, **options)
    held = None
    if (execute if lock is None else lock):
        try:
            held = NetworkLock(Path(cfg.path("wal")) / (network if network != "local" else f"local-{base_dir.name}")
                               / "lock.pid").acquire()
        except BaseException:
            guard.close()
            raise
    ctx = NetworkContext(
        cfg=cfg, name=network, network=net, resolved=resolved, network_dir=base_dir,
        wal_dir=Path(wal_dir) if wal_dir is not None else default_wal, deployment_file=record_file,
        anchor_path=Path(anchor_file) if anchor_file is not None else default_anchor, guard=guard, wallet=wallet,
        execute=bool(execute), plan=dict(plan) if plan is not None else None, deployment=deployment,
        artifact=artifact, artifact_path=artifact_path, artifact_sha256=artifact_sha, frozen=frozen, out=out,
        allow_mainnet_history=allow_mainnet_history, allow_mainnet_unknown=allow_mainnet_unknown, lock=held,
        sleep=sleep, mainnet_guards=mainnet_guards,
    )
    holder["ctx"] = ctx
    return ctx


def _require_plan_match(ctx: NetworkContext) -> None:
    from irisauth.testnet.plan import check_wallet_matches

    if ctx.plan is None:
        raise OpsRefusal(f"plano ausente em {ctx.network_dir}: rode `plan --network {ctx.name}` antes")
    check_wallet_matches(ctx.plan, ctx.wallet)


def _execute_preflight(ctx: NetworkContext, command: str) -> Any:
    """Pré-voo de todo ``--execute``: rede, finalidade, contrato (A17), nonces, invariante de saldo (A16).

    Roda com o diário da operação já aberto: ``EXTERNAL_IN`` e ``PREFLIGHT`` vão para ele.
    """
    from irisauth.testnet.preflight import run_preflight

    report = run_preflight(ctx, open_ops="report", reason=command)
    for line in report.summary_lines():
        ctx.out(line)
    if ctx.journal is not None:
        ctx.journal.append("PREFLIGHT", None, ok=report.ok, attempts=report.attempts,
                           failures=[f"{c.name}: {c.message}"[:300] for c in report.failures()])
    if not report.ok:
        from irisauth.testnet.preflight import PreflightFailed, PreflightTransient

        failed = report.failures()
        text = "; ".join(f"{c.name}: {c.message}" for c in failed)
        if all(c.transient for c in failed):
            raise PreflightTransient(f"pré-voo adiado: {text}", report)
        raise PreflightFailed(f"pré-voo recusado: {text}", report)
    return report


def _begin(ctx: NetworkContext, session_id: str, command: str, **extra: Any) -> Any:
    """Abre o diário da operação, grava ``SESSION_START`` e roda o pré-voo de execução."""
    journal = ctx.open_journal(session_id)
    ctx.session_start(journal, command, **extra)
    try:
        _execute_preflight(ctx, command)
    except BaseException as exc:
        journal.append("SESSION_END", None, reason="recusa_preflight", command=command, error=type(exc).__name__)
        raise
    return journal


# ---------------------------------------------------------------------------- transações planejadas
@dataclass
class PlannedTx:
    """Uma transação do plano (ou das operações) vista pelo ensaio e pelo abastecimento."""

    op_id: str
    stage: str
    kind: str
    function: str
    role: str
    sender: str
    to: str | None
    data: str = "0x"
    value_wei: int = 0
    timed: bool = False
    tip_wei: int | None = None
    gas_limit: int | None = None
    holder: bool = False
    pending: int = 1


def _role_address(ctx: NetworkContext, role: str) -> str:
    wallet = ctx.wallet
    if role == "owner":
        return wallet.owner
    if role.startswith("operator"):
        return wallet.operators[int(role[len("operator"):]) - 1]
    if role.startswith("holder"):
        return wallet.holders[int(role[len("holder"):]) - 1]
    raise OpsRefusal(f"papel desconhecido no plano: {role!r}")


def _contract(ctx: NetworkContext) -> str | None:
    return (ctx.deployment or {}).get("address")


def _stamp_data(ctx: NetworkContext, stamp_protocol: bool) -> str:
    if not stamp_protocol:
        return "0x"
    frozen = ctx.frozen
    if frozen is None:
        from irisauth.testnet.protocol import load_protocol

        _doc, digest = load_protocol(ctx.cfg)
    else:
        digest = frozen.protocol_sha256
    return "0x" + digest


def _send_roles(ctx: NetworkContext) -> list[Any]:
    return [e for e in ctx.guard.endpoints if e.role in ("send", "fallback")]


def _smoke_txs(ctx: NetworkContext, data: str) -> list["PlannedTx"]:
    """Uma autotransferência de valor zero da dona por ponto de envio (``send`` e ``fallback``)."""
    return [PlannedTx(op_id=f"d0:smoke-send:{endpoint.name}", stage="d0", kind="smoke-send", function="transfer",
                      role="owner", sender=ctx.wallet.owner, to=ctx.wallet.owner, data=data)
            for endpoint in _send_roles(ctx)]


def _contract_step(ctx: NetworkContext, stage: str, kind: str, step: Mapping[str, Any], *, contract: str | None,
                   tip_wei: int | None = None, pending: int = 1) -> PlannedTx:
    role = str(step["sender"])
    args = step.get("args") or []
    holder = step["function"] == "registerTemplate" and len(args) > 2 and str(args[2]).lower() != "0x" + "00" * 20
    return PlannedTx(
        op_id=str(step["op_id"]), stage=stage, kind=kind, function=str(step["function"]), role=role,
        sender=_role_address(ctx, role), to=contract, data=str(step["calldata"]), timed=bool(step.get("timed", False)),
        tip_wei=tip_wei, gas_limit=step.get("gas_limit"), holder=holder, pending=pending,
    )


def planned_transactions(ctx: NetworkContext, stage: str, *, stamp_protocol: bool = False) -> list[PlannedTx]:
    """Transações planejadas de um estágio, sem o abastecimento (que depende dos saldos).

    - ``d0``: fumaça de envio em cada ponto de envio; implantação e um ``setOperator`` por operadora
      (se ainda não há registro); usuário de fumaça; sondas negativas; variantes de gás;
    - ``d1``/``d2``: as sessões regulares do dia (aquecimento e usuários cronometrados);
    - ``d3``: braços de gorjeta e rajadas não sobressalentes (mesmo com o degrau 3 desligado no
      YAML, para o ensaio mostrar o custo).
    """
    if stage not in STAGES:
        raise OpsRefusal(f"estágio desconhecido {stage!r} (use {', '.join(STAGES)})")
    plan = ctx.plan
    if plan is None:
        raise OpsRefusal(f"plano ausente em {ctx.network_dir}: rode `plan --network {ctx.name}` antes")
    contract = _contract(ctx)
    out: list[PlannedTx] = []
    if stage == "d0":
        out.extend(_smoke_txs(ctx, _stamp_data(ctx, stamp_protocol)))
        if contract is None:
            out.append(PlannedTx(op_id="deploy", stage=stage, kind="deploy", function="deploy", role="owner",
                                 sender=ctx.wallet.owner, to=None,
                                 data=str((ctx.artifact or {}).get("bytecode") or "0x")))
            for k in range(1, len(ctx.wallet.operators) + 1):
                out.append(PlannedTx(op_id=f"deploy:setOperator:{k}", stage=stage, kind="setOperator",
                                     function="setOperator", role="owner", sender=ctx.wallet.owner, to=None))
        degree0 = plan["degree0"]
        for step in degree0["smoke"]["steps"]:
            out.append(_contract_step(ctx, stage, "fumaca", step, contract=contract))
        for probe in degree0["negative_probes"]:
            out.append(_contract_step(ctx, stage, "sonda", probe, contract=contract))
        for sample in degree0["gas_variants"]:
            for step in sample["steps"]:
                out.append(_contract_step(ctx, stage, "variante", step, contract=contract))
        return out
    if stage in ("d1", "d2"):
        for session in plan["sessions"]:
            if session.get("stage") != stage:
                continue
            for user in session["warmup"]:
                out.extend(_contract_step(ctx, stage, "aquecimento", s, contract=contract) for s in user["steps"])
            for user in session["users"]:
                out.extend(_contract_step(ctx, stage, "sessao", s, contract=contract) for s in user["steps"])
        return out
    for item in plan.get("tip_arms", {}).get("items", []):
        out.append(_contract_step(ctx, stage, "gorjeta", item, contract=contract, tip_wei=gwei_to_wei(item["tip_gwei"])))
    for burst in plan.get("bursts", {}).get("items", []):
        if burst.get("spare"):
            continue
        out.extend(_contract_step(ctx, stage, "rajada", e, contract=contract, pending=_BURST_PENDING)
                   for e in burst["entries"])
    return out


@dataclass
class _GasLine:
    tx: PlannedTx
    expected: int
    limit: int
    source: str
    note: str | None
    price_wei: int
    max_fee_wei: int
    above_ceiling: bool = False

    @property
    def fee_wei(self) -> int:
        return self.expected * self.price_wei

    @property
    def reserve_wei(self) -> int:
        """Reserva de gás que a mempool exige da transação em voo (``limite × maxFeePerGas``).

        O valor de uma transferência fica fora: ele já entra no que a dona envia (``sends_wei``).
        """
        return self.limit * self.max_fee_wei


class _GasOracle:
    """Fonte do gás de cada transação planejada (``no``, ``tabela``, ``teto`` ou ``plano``), com cache.

    Consulta o nó só para o que depende do que já existe: a implantação (antes do registro), a
    autotransferência da fumaça, as transferências com valor quando a dona tem saldo e, depois da
    implantação, um ``registerTemplate`` por grupo (remetente, com ou sem titular).
    """

    def __init__(self, ctx: NetworkContext, *, base_fee_wei: int, balances: Mapping[str, int] | None) -> None:
        self.ctx = ctx
        self.base = int(base_fee_wei)
        self.balances = dict(balances or {})
        self.gas = ctx.network.gas_policy()
        self.fees = ctx.network.fee_policy()
        self._cache: dict[Any, tuple[int | None, str | None]] = {}
        self.requests = 0

    def _estimate(self, key: Any, call: Mapping[str, Any]) -> tuple[int | None, str | None]:
        from irisauth.chain.rpcguard import RpcResponseError

        if key in self._cache:
            return self._cache[key]
        self.requests += 1
        try:
            value = _hex_int(self.ctx.guard.call("eth_estimateGas", [dict(call), "latest"]))
            result: tuple[int | None, str | None] = (value, None if value is not None else "resposta ilegível")
        except RpcResponseError as exc:
            message = (getattr(exc, "rpc_message", "") or "").lower()
            reason = "saldo insuficiente" if "insufficient" in message or "funds" in message else "reverteria"
            result = (None, reason)
        self._cache[key] = result
        return result

    def _node(self, tx: PlannedTx) -> tuple[int | None, str | None]:
        ctx = self.ctx
        if tx.function == "deploy":
            if not tx.data or tx.data == "0x":
                return None, "sem artefato fixado"
            return self._estimate(("deploy",), {"from": tx.sender, "data": tx.data, "value": "0x0"})
        if tx.function == "transfer":
            if tx.value_wei:
                balance = self.balances.get(tx.sender)
                if balance is None or balance < tx.value_wei:
                    return None, "saldo zero: estimativa de transferência com valor falharia"
            key = ("transfer", tx.sender.lower(), (tx.to or "").lower(), bool(tx.value_wei), len(tx.data))
            return self._estimate(key, {"from": tx.sender, "to": tx.to, "data": tx.data,
                                        "value": hex(int(tx.value_wei))})
        if _contract(ctx) is None:
            return None, "antes da implantação"
        if tx.function == "registerTemplate" and tx.kind in ("fumaca", "variante", "sessao", "aquecimento"):
            key = ("registerTemplate", tx.sender.lower(), tx.holder)
            return self._estimate(key, {"from": tx.sender, "to": tx.to, "data": tx.data, "value": "0x0"})
        return None, "estado suposto ainda não existe"

    def line(self, tx: PlannedTx) -> _GasLine:
        gas = self.gas
        ceiling = gas.ceiling(tx.function)
        note = None
        if tx.gas_limit is not None:
            expected, limit, source = int(tx.gas_limit), int(tx.gas_limit), "plano"
        else:
            estimate, note = self._node(tx)
            if estimate is not None:
                expected, source = estimate, "no"
            elif tx.function in gas.expected:
                expected, source = int(gas.expected[tx.function]), "tabela"
            else:
                expected, source = ceiling, "teto"
            limit = ceiling if (gas.limit_source == "ceiling" or source == "teto") else gas.limit_for(tx.function, expected)
        tip = tx.tip_wei if tx.tip_wei is not None else (self.fees.priority_wei if tx.timed else self.fees.untimed_priority_wei)
        try:
            max_fee, tip = self.fees.fees(self.base, timed=tx.timed, tip_wei=tx.tip_wei)
        except FeeCapExceeded:
            max_fee = self.fees.max_fee_cap_wei
            note = (note + "; " if note else "") + "taxa base acima do teto agora"
        return _GasLine(tx=tx, expected=expected, limit=limit, source=source, note=note,
                        price_wei=self.base + tip, max_fee_wei=max_fee, above_ceiling=limit > ceiling)


def _base_fee(ctx: NetworkContext) -> tuple[int, int | None]:
    header = ctx.guard.call("eth_getBlockByNumber", ["latest", False])
    if not isinstance(header, Mapping):
        raise ContractStateMismatch("o ponto de envio não devolveu o cabeçalho latest")
    base = _hex_int(header.get("baseFeePerGas"))
    if base is None:
        raise OpsRefusal("cabeçalho sem baseFeePerGas: a rede não é EIP-1559")
    return base, _hex_int(header.get("number"))


def _ceil_mul(value: int, factor: float) -> int:
    return math.ceil(Fraction(str(factor)) * int(value))


def funding_plan(ctx: NetworkContext, lines: Sequence[_GasLine], *, balances: Mapping[str, int]) -> dict[str, Any]:
    """Alvo e déficit por conta abastecida: ``alvo = fator × Σ(gás esperado × preço) + reserva de pendentes``.

    A reserva é ``limite × maxFeePerGas`` da maior transação da conta (uma em voo), ou das
    ``16`` maiores numa rajada. A dona não é abastecida: o relato mostra o que ela precisa ter.
    """
    funding = ctx.network.funding
    per_account: dict[str, dict[str, Any]] = {}
    for line in lines:
        role = line.tx.role
        item = per_account.setdefault(role, {"role": role, "address": line.tx.sender, "fees_wei": 0, "n": 0,
                                             "reserves": []})
        item["fees_wei"] += line.fee_wei
        item["n"] += 1
        item["reserves"].append((line.reserve_wei, line.tx.pending))
    accounts: list[dict[str, Any]] = []
    for role, item in sorted(per_account.items(), key=lambda kv: (kv[0] != "owner", kv[0])):
        reserves = sorted((r for r, _ in item["reserves"]), reverse=True)
        depth = max(p for _, p in item["reserves"])
        reserve = sum(reserves[:depth])
        target = _ceil_mul(item["fees_wei"], funding.safety_factor) + reserve
        balance = int(balances.get(item["address"], 0))
        entry = {"role": role, "address": item["address"], "transactions": item["n"], "fees_wei": item["fees_wei"],
                 "reserve_wei": reserve, "target_wei": target, "balance_wei": balance,
                 "deficit_wei": max(0, target - balance), "cap_wei": funding.max_per_account_wei,
                 "within_cap": target <= funding.max_per_account_wei}
        if role == "owner":
            entry["target_wei"] = max(funding.owner_reserve_wei, target)
            entry["deficit_wei"] = 0
            entry["within_cap"] = True
        accounts.append(entry)
    return {"accounts": accounts, "safety_factor": funding.safety_factor,
            "total_deficit_wei": sum(a["deficit_wei"] for a in accounts if a["role"] != "owner")}


def _fund_transfers(ctx: NetworkContext, stage: str, plan_accounts: Sequence[Mapping[str, Any]]) -> list[PlannedTx]:
    done = {str(e.get("op_id")) for e in ctx.network_entries() if e.get("event") == "SIGNED"}
    out = []
    for account in plan_accounts:
        if account["role"] == "owner" or account["deficit_wei"] <= 0:
            continue
        n = 1
        while f"fund:{stage}:{account['role']}:{n}" in done:
            n += 1
        out.append(PlannedTx(op_id=f"fund:{stage}:{account['role']}:{n}", stage=stage, kind="abastecimento",
                             function="transfer", role="owner", sender=ctx.wallet.owner, to=account["address"],
                             value_wei=int(account["deficit_wei"])))
    return out


def _stage_lines(ctx: NetworkContext, stage: str, oracle: _GasOracle, balances: Mapping[str, int], *,
                 stamp_protocol: bool) -> tuple[list[_GasLine], dict[str, Any], list[_GasLine]]:
    txs = planned_transactions(ctx, stage, stamp_protocol=stamp_protocol)
    lines = [oracle.line(tx) for tx in txs]
    plan = funding_plan(ctx, [line for line in lines if line.tx.role != "owner"], balances=balances)
    owner_lines = [line for line in lines if line.tx.role == "owner"]
    transfers = [oracle.line(tx) for tx in _fund_transfers(ctx, stage, plan["accounts"])]
    owner_plan = funding_plan(ctx, owner_lines + transfers, balances=balances) if (owner_lines or transfers) else None
    if owner_plan is not None:
        plan["accounts"] = [a for a in owner_plan["accounts"] if a["role"] == "owner"] + plan["accounts"]
        owner = plan["accounts"][0]
        owner["sends_wei"] = sum(t.tx.value_wei for t in transfers)
        owner["needed_wei"] = owner["target_wei"] + owner["sends_wei"]
    return lines + transfers, plan, transfers


def _group_key(line: _GasLine) -> tuple:
    tx = line.tx
    return (tx.stage, tx.kind, tx.function, tx.role, line.source, line.note or "")


def dry_run(ctx: NetworkContext, *, stage: str = "todos", stamp_protocol: bool = False, detail: bool = False,
            out_file: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Ensaio: gás e fonte de cada transação do estágio, os três contadores e o plano de abastecimento.

    Nada é assinado nem enviado (o guarda é de ensaio). Os contadores somam o que os diários da rede
    já registram (taxas confirmadas e reservadas, abastecimento) ao projetado. Levanta
    ``BudgetExceeded`` (código 2) se o projetado passar de um teto, depois de escrever o relato.
    """
    if ctx.execute:
        raise OpsRefusal("dry-run não aceita --execute")
    stages = ["d0", "d1", "d2"] if stage == "todos" else [stage]
    out = ctx.out
    net = ctx.network
    base, head = _base_fee(ctx)
    accounts_to_read: list[str] = [ctx.wallet.owner]
    roles_seen: set[str] = set()
    for name in stages:
        for tx in planned_transactions(ctx, name, stamp_protocol=stamp_protocol):
            roles_seen.add(tx.role)
    for role in sorted(roles_seen - {"owner"}):
        accounts_to_read.append(_role_address(ctx, role))
    balances = {}
    for address in accounts_to_read:
        balances[address] = _hex_int(ctx.guard.call("eth_getBalance", [address, "latest"])) or 0
    oracle = _GasOracle(ctx, base_fee_wei=base, balances=balances)
    all_lines: list[_GasLine] = []
    stage_plans: dict[str, Any] = {}
    for name in stages:
        lines, plan, _transfers = _stage_lines(ctx, name, oracle, balances, stamp_protocol=stamp_protocol)
        all_lines.extend(lines)
        stage_plans[name] = plan
    ledger = ctx.spend_ledger()  # ensaio: leitura não estrita (linha danificada só gera aviso)
    totals = ledger.totals()
    projected_fees = sum(line.fee_wei for line in all_lines)
    projected_funding = sum(line.tx.value_wei for line in all_lines if line.tx.kind == "abastecimento")
    caps = net.caps
    counters = {
        "fees": {"confirmed_wei": totals["fees_confirmed_wei"], "reserved_wei": totals["fees_reserved_wei"],
                 "projected_wei": projected_fees,
                 "total_wei": totals["fees_total_wei"] + projected_fees, "cap_wei": caps.max_total_fee_wei},
        "funding": {"funded_wei": totals["funded_wei"], "reserved_wei": totals["funding_reserved_wei"],
                    "projected_wei": projected_funding,
                    "total_wei": totals["funded_wei"] + totals["funding_reserved_wei"] + projected_funding,
                    "cap_wei": net.funding.max_total_wei},
        "external_out": {"total_wei": totals["external_out_wei"], "cap_wei": 0},
        # devolução à dona (sweep): contador próprio, fora do abastecimento e do teto dele
        "returned": {"returned_wei": totals["returned_wei"], "reserved_wei": totals["return_reserved_wei"]},
    }
    per_tx_cap = caps.max_tx_fee_wei
    violations: list[str] = []
    if counters["fees"]["total_wei"] > counters["fees"]["cap_wei"]:
        violations.append("taxas projetadas acima de caps.max_total_fee_eth")
    if counters["funding"]["total_wei"] > counters["funding"]["cap_wei"]:
        violations.append("abastecimento cumulativo acima de funding.max_total_eth")
    if counters["external_out"]["total_wei"] > 0:
        violations.append("saída para fora da carteira (teto zero)")
    for line in all_lines:
        if line.above_ceiling:
            violations.append(f"{line.tx.op_id}: limite {line.limit} acima do teto de {line.tx.function} (A11)")
        if line.limit * line.max_fee_wei > per_tx_cap:
            violations.append(f"{line.tx.op_id}: limite × maxFee acima de caps.max_tx_fee_eth")
    for name, plan in stage_plans.items():
        for account in plan["accounts"]:
            if not account["within_cap"]:
                violations.append(f"{name}: alvo de {account['role']} acima de funding.max_per_account_eth")

    out(f"ensaio {ctx.name} (chain ID {ctx.chain_id}), estágio(s) {', '.join(stages)}: taxa base {base} wei "
        f"no bloco {head}; nada é assinado nem enviado")
    if ctx.resolved is not None:
        for text in ctx.resolved.describe():
            out(f"  {text}")
    out("  fonte  estágio grupo           função            papel       n    gás esperado  limite   taxas (ETH)")
    groups: dict[tuple, list[_GasLine]] = {}
    for line in all_lines:
        groups.setdefault(_group_key(line), []).append(line)
    for key, items in groups.items():
        stage_name, kind, function, role, source, note = key
        gas_values = sorted({line.expected for line in items})
        gas_text = str(gas_values[0]) if len(gas_values) == 1 else f"{gas_values[0]}-{gas_values[-1]}"
        out(f"  {source:<6} {stage_name:<7} {kind:<15} {function:<17} {role:<10} {len(items):>4}  {gas_text:>12}  "
            f"{max(line.limit for line in items):>7}  {_eth(sum(line.fee_wei for line in items))}"
            + (f"  ({note})" if note else ""))
        if detail:
            for line in items:
                out(f"      {line.tx.op_id}: fonte {line.source}, gás {line.expected}, limite {line.limit}")
    for name, plan in stage_plans.items():
        out(f"  abastecimento {name} (fator {plan['safety_factor']}):")
        for account in plan["accounts"]:
            if account["role"] == "owner":
                out(f"    dona {account['address']}: gasto próprio e reserva {_eth(account['target_wei'])}, envia "
                    f"{_eth(account.get('sends_wei', 0))}, precisa ter {_eth(account.get('needed_wei'))}; saldo "
                    f"{_eth(account['balance_wei'])}")
            else:
                out(f"    {account['role']:<10} {account['address']}: alvo {_eth(account['target_wei'])} (teto "
                    f"{_eth(account['cap_wei'])}), saldo {_eth(account['balance_wei'])}, déficit "
                    f"{_eth(account['deficit_wei'])}")
    fees, funding = counters["fees"], counters["funding"]
    out(f"  contadores: taxas {_eth(fees['confirmed_wei'])} confirmadas + {_eth(fees['reserved_wei'])} reservadas + "
        f"{_eth(fees['projected_wei'])} projetadas = {_eth(fees['total_wei'])} (teto {_eth(fees['cap_wei'])}); "
        f"abastecimento {_eth(funding['total_wei'])} (teto {_eth(funding['cap_wei'])}); saída externa "
        f"{_eth(counters['external_out']['total_wei'])} (teto 0); devolvido à dona "
        f"{_eth(counters['returned']['returned_wei'] + counters['returned']['reserved_wei'])} (fora do abastecimento)")
    stats = ctx.guard.stats()
    sent = int(stats["per_method"].get("eth_sendRawTransaction", 0))
    per_endpoint = {name: int(item["requests"]) for name, item in stats["per_endpoint"].items()}
    out(f"  transações enviadas: {sent} (ensaio); requisições de estimativa ao nó: {oracle.requests}; "
        f"requisições por ponto: {per_endpoint}")
    sources = sorted({line.source for line in all_lines})
    out(f"  fontes do gás usadas: {', '.join(sources)}; {'DENTRO DOS TETOS' if not violations else 'ACIMA DOS TETOS'}")
    for text in violations[:20]:
        out(f"  ATENÇÃO: {text}")
    report = {
        "network": ctx.name, "chain_id": ctx.chain_id, "stages": stages, "base_fee_wei": base, "head": head,
        "sent": sent, "requests_per_endpoint": per_endpoint, "counters": counters, "funding": stage_plans,
        "violations": violations, "sources": sources,
        "lines": [{"op_id": l.tx.op_id, "stage": l.tx.stage, "kind": l.tx.kind, "function": l.tx.function,
                   "role": l.tx.role, "source": l.source, "note": l.note, "expected_gas": l.expected,
                   "gas_limit": l.limit, "price_wei": l.price_wei, "max_fee_wei": l.max_fee_wei,
                   "fee_wei": l.fee_wei, "value_wei": l.tx.value_wei} for l in all_lines],
    }
    if out_file is not None:
        target = Path(out_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        out(f"  relato completo: {target}")
    if violations:
        raise BudgetExceeded("o ensaio passa dos tetos: " + "; ".join(violations[:3]))
    return report


# ---------------------------------------------------------------------------- envio: utilitários
def _receipt_ok(journal: Any, op_id: str) -> dict[str, Any] | None:
    record = journal.index.op(op_id)
    if record and record.get("close_event") == "RECEIPT" and record.get("status") == 1:
        return record
    return None


def _entry(journal: Any, event: str, op_id: str) -> dict[str, Any] | None:
    found = None
    for entry in journal.entries():
        if entry.get("event") == event and entry.get("op_id") == op_id:
            found = entry
    if found is None:
        from irisauth.chain.journal import load_network_entries

        for entry in load_network_entries(journal.directory.parent.parent):
            if entry.get("event") == event and entry.get("op_id") == op_id:
                found = entry
    return found


def _resume_open(ctx: NetworkContext, sender: Any, oracle: Callable[[Mapping[str, Any]], bool | None]) -> None:
    """Retomada das operações em aberto desta carteira antes de seguir (6.9): recibo, retransmissão ou parada."""
    report = sender.reconcile(execute=False, oracle=oracle)
    if not report["actions"] and not report["anomalies"]:
        return
    for action in report["actions"]:
        ctx.out(f"  retomada: {action['op_id']} -> {action['action']}")
    done = sender.reconcile(execute=True, oracle=oracle)
    for op_id, pending in done["pending"].items():
        result, _ = sender.wait(pending, timeout_s=60.0 if ctx.local else float(ctx.network.timing.receipt_timeout_s))
        ctx.out(f"  retomada: {op_id} incluída no bloco {result.block_number} (status {result.status})")


# ---------------------------------------------------------------------------- fumaça de envio
def smoke_send(ctx: NetworkContext, *, stamp_protocol: bool = False) -> dict[str, Any]:
    """Autotransferência de valor zero da dona em cada ponto de envio (``send`` e ``fallback``).

    Sem ``execute``: ensaio (estimativa e taxas). Com: um guarda por ponto, em que o ponto testado faz o
    papel de envio e a testemunha confere (marcos e ``finalized`` em dois operadores antes do envio).
    ``op_id`` ``d0:smoke-send:<ponto>``; operação já com recibo é pulada (idempotente).
    """
    from irisauth.chain.rpcguard import Endpoint, RpcGuard
    from irisauth.chain.sender import TxIntent

    data = _stamp_data(ctx, stamp_protocol)
    if not ctx.execute:
        return dry_run_ops(ctx, _smoke_txs(ctx, data), title="fumaça de envio")
    _require_plan_match(ctx)
    journal = _begin(ctx, "d0-smoke-send", "smoke-send", stamp=bool(stamp_protocol))
    results = []
    witness = next((e for e in ctx.guard.endpoints if e.role == "witness"), None)
    try:
        for endpoint in _send_roles(ctx):
            op_id = f"d0:smoke-send:{endpoint.name}"
            if _receipt_ok(journal, op_id):
                ctx.out(f"  {op_id}: já incluída; nada a fazer")
                continue
            if endpoint.role == "send":
                guard, own = ctx.guard, False
            else:
                points = [Endpoint(endpoint.name, "send", endpoint.operator, endpoint.url)]
                if witness is not None:
                    points.append(witness)
                options = dict(ctx.cfg.rpc.guard_options())
                guard, own = RpcGuard(points, ctx.chain_id, allow_send=True, recorder=ctx.record_rpc, **options), True
            try:
                if not ctx.local:
                    guard.verify()
                    guard.finalized_agreement()
                sender = ctx.build_sender(journal, guard=guard)
                _resume_open(ctx, sender, lambda op: None)
                if _receipt_ok(journal, op_id):
                    continue
                ctx.check_stop(journal)
                prepared = sender.prepare(TxIntent(op_id=op_id, operation="transfer", sender=ctx.wallet.owner,
                                                   to=ctx.wallet.owner, data=data, timed=False,
                                                   meta={"role": "owner", "endpoint": endpoint.name}))
                pending = sender.submit(prepared)
                result, _ = sender.wait(pending, timeout_s=60.0 if ctx.local else float(ctx.network.timing.receipt_timeout_s))
                ctx.out(f"  {op_id}: incluída no bloco {result.block_number}, gás {result.gas_used}, status {result.status}")
                results.append({"op_id": op_id, "tx_hash": result.tx_hash, "status": result.status,
                                "block_number": result.block_number, "gas_used": result.gas_used})
            finally:
                if own:
                    guard.close()
    finally:
        journal.append("SESSION_END", None, reason="fim", command="smoke-send")
    return {"network": ctx.name, "results": results}


def dry_run_ops(ctx: NetworkContext, txs: Sequence[PlannedTx], *, title: str) -> dict[str, Any]:
    """Ensaio de um conjunto pequeno de transações (fumaça, implantação, devolução): gás, fonte e taxa."""
    base, head = _base_fee(ctx)
    balances = {ctx.wallet.owner: _hex_int(ctx.guard.call("eth_getBalance", [ctx.wallet.owner, "latest"])) or 0}
    oracle = _GasOracle(ctx, base_fee_wei=base, balances=balances)
    lines = [oracle.line(tx) for tx in txs]
    ctx.out(f"ensaio de {title} em {ctx.name} (chain ID {ctx.chain_id}), taxa base {base} wei no bloco {head}:")
    for line in lines:
        ctx.out(f"  {line.tx.op_id}: fonte {line.source}, gás {line.expected}, limite {line.limit}, "
                f"taxa {_eth(line.fee_wei)} ETH" + (f" ({line.note})" if line.note else ""))
    sent = int(ctx.guard.stats()["per_method"].get("eth_sendRawTransaction", 0))
    ctx.out(f"  transações enviadas: {sent} (ensaio: sem --execute nada é assinado nem enviado)")
    return {"network": ctx.name, "dry_run": True, "sent": sent,
            "lines": [{"op_id": l.tx.op_id, "source": l.source, "expected_gas": l.expected, "gas_limit": l.limit}
                      for l in lines]}


# ---------------------------------------------------------------------------- implantação
def _masked_keccak(code: str, artifact: Mapping[str, Any]) -> str:
    data = bytearray.fromhex(code[2:])
    for references in (artifact.get("immutableReferences") or {}).values():
        for ref in references:
            start, length = int(ref["start"]), int(ref["length"])
            data[start:start + length] = bytes(length)
    return "0x" + keccak(bytes(data)).hex()


def _generation(ctx: NetworkContext) -> int:
    path = ctx.deployment_file
    n = 1
    while path.with_name(f"{path.stem}.{n}{path.suffix}").exists():
        n += 1
    return n


def deploy(ctx: NetworkContext, *, confirm_owner: str | None, supersede: str | None = None) -> dict[str, Any]:
    """Implantação retomável (3.5): contrato, um ``setOperator`` por operadora, conferência e registro.

    ``confirm_owner`` tem de ser a dona efetiva da carteira (A13; recusa com código 2). Registro já
    gravado: nada a fazer, salvo ``supersede="motivo"``, que arquiva o anterior (``<rede>.<n>.json``)
    e implanta de novo com ``op_id`` novos. Sem ``execute``: ensaio (estimativas e taxas).
    """
    if not confirm_owner:
        raise OpsRefusal("deploy exige --confirm-owner <endereço da dona> (o que `wallet` mostra)")
    try:
        typed = to_checksum_address(confirm_owner)
    except (TypeError, ValueError):
        raise OpsRefusal("--confirm-owner não é um endereço válido") from None
    if typed != ctx.wallet.owner:
        raise OpsRefusal(f"--confirm-owner {typed} diferente da dona efetiva da carteira ({ctx.wallet.owner}): "
                         "nada é implantado")
    if ctx.deployment is not None and not supersede:
        ctx.out(f"implantação já registrada em {ctx.deployment_file.name} (contrato {ctx.deployment.get('address')}); "
                "nada a fazer. Reimplantar exige --supersede \"motivo\"")
        return {"network": ctx.name, "address": ctx.deployment.get("address"), "created": False}
    if ctx.artifact is None:
        raise OpsRefusal("sem artefato fixado em paths.pinned: rode `pin-artifact` antes do deploy")
    if not ctx.execute:
        txs = [tx for tx in planned_transactions(ctx, "d0") if tx.kind in ("deploy", "setOperator")] if ctx.plan else [
            PlannedTx(op_id="deploy", stage="d0", kind="deploy", function="deploy", role="owner",
                      sender=ctx.wallet.owner, to=None, data=str(ctx.artifact["bytecode"]))]
        return dry_run_ops(ctx, txs, title="implantação")
    _require_plan_match(ctx)
    superseded = None
    generation = 1
    if ctx.deployment is not None:
        generation = _generation(ctx) + 1
        superseded = ctx.deployment
    deploy_op = "deploy" if generation == 1 else f"deploy{generation}"
    session = "implantacao" if generation == 1 else f"implantacao-{generation}"
    journal = _begin(ctx, session, "deploy", generation=generation)
    if superseded is not None:
        # o registro anterior sai da política: esta implantação é outra, com op_id novos
        ctx.deployment = None
    sender = ctx.build_sender(journal)
    client = ctx.build_client(sender)
    operators = list(ctx.wallet.operators)

    def oracle(op: Mapping[str, Any]) -> bool | None:
        op_id = str(op.get("op_id"))
        if op_id == deploy_op:
            signed = _entry(journal, "SIGNED", op_id) or {}
            predicted = signed.get("predicted_address")
            if predicted:
                code = ctx.guard.call("eth_getCode", [predicted, "latest"])
                return bool(code) and code != "0x"
            return None
        if op_id.startswith(f"{deploy_op}:setOperator:") and client.address is not None:
            k = int(op_id.rsplit(":", 1)[1])
            return client.is_operator(operators[k - 1])
        return None

    try:
        _resume_open(ctx, sender, oracle)
        done = _receipt_ok(journal, deploy_op)
        if done is None:
            if journal.index.signed(deploy_op):
                raise ContractStateMismatch(f"{deploy_op} assinada e sem recibo de sucesso: decisão humana (reconcile)")
            ctx.check_stop(journal)
            with client.intent(op_id=deploy_op, timed=False, meta={"role": "owner", "step": "deploy"}):
                result = client.deploy_contract()
            ctx.out(f"  contrato implantado em {client.address} (bloco {result.block_number}, gás {result.gas_used})")
        else:
            signed = _entry(journal, "SIGNED", deploy_op) or {}
            client.address = to_checksum_address(signed["predicted_address"])
            sender.bind_contract(client.address)
            ctx.out(f"  {deploy_op}: já incluída; contrato {client.address}")
        for k, operator in enumerate(operators, start=1):
            op_id = f"{deploy_op}:setOperator:{k}"
            if _receipt_ok(journal, op_id):
                continue
            if journal.index.signed(op_id):
                raise ContractStateMismatch(f"{op_id} assinada e sem recibo de sucesso: decisão humana (reconcile)")
            if client.is_operator(operator):
                raise ContractStateMismatch(f"operadora {k} já autorizada sem entrada no diário (oráculo positivo): parada")
            ctx.check_stop(journal)
            with client.intent(op_id=op_id, timed=False, meta={"role": "owner", "step": "setOperator", "operator": k}):
                client.set_operator(operator, True)
            ctx.out(f"  operadora {k} autorizada ({operator})")
        record = _verify_and_record(ctx, journal, client, deploy_op=deploy_op, generation=generation,
                                    superseded=superseded, reason=supersede)
    finally:
        journal.append("SESSION_END", None, reason="fim", command="deploy")
    return {"network": ctx.name, "address": record["address"], "created": True, "record": record}


def _verify_and_record(ctx: NetworkContext, journal: Any, client: Any, *, deploy_op: str, generation: int,
                       superseded: Mapping[str, Any] | None, reason: str | None) -> dict[str, Any]:
    from irisauth.chain.client import _same_runtime_code

    address = client.address
    roles = ["send"]
    try:
        ctx.guard.conference_role()
        roles.append("witness")
    except SafetyRefusal:
        pass
    code = None
    for role in roles:
        found = ctx.guard.call("eth_getCode", [address, "latest"], role=role)
        if not isinstance(found, str) or not _same_runtime_code(found, ctx.artifact):
            raise ContractStateMismatch(f"código em {address} ({role}) diferente do artefato fixado: registro não gravado")
        code = code or found
    owner = client.contract_owner()
    if owner != ctx.wallet.owner:
        raise ContractStateMismatch(f"owner() do contrato ({owner}) diferente da dona da carteira: registro não gravado")
    missing = [op for op in ctx.wallet.operators if not client.is_operator(op)]
    if missing:
        raise ContractStateMismatch(f"operadoras sem autorização depois da implantação: {missing}")
    receipt = _entry(journal, "RECEIPT", deploy_op) or {}
    checkpoint = None
    if not ctx.local:
        agreement = ctx.guard.finalized_agreement()
        checkpoint = {"number": agreement["number"], "hash": agreement["hash"],
                      "source": ctx.guard.conference_role()}
    head = ctx.guard.call("eth_getBlockByNumber", ["latest", False]) or {}
    from irisauth.chain.networks import rule_fingerprint

    artifact = ctx.artifact or {}
    frozen = ctx.frozen
    pinned_name = ctx.artifact_path.name if ctx.artifact_path is not None else None
    record = {
        "schema": DEPLOYMENT_SCHEMA, "contract": "IrisRegistry", "network": ctx.name, "chainId": ctx.chain_id,
        "checkpoint": checkpoint, "address": address, "owner": ctx.wallet.owner,
        "ownerSource": getattr(ctx.wallet, "owner_source", None), "operators": list(ctx.wallet.operators),
        "holders": list(ctx.wallet.holders), "txHash": receipt.get("tx_hash"),
        "blockNumber": receipt.get("block_number"), "blockHash": receipt.get("block_hash"),
        "blockTimestamp": receipt.get("block_timestamp"), "gasUsed": receipt.get("gas_used"),
        "effectiveGasPrice": str(receipt.get("effective_gas_price_wei")),
        "runtimeCodeKeccak256": _masked_keccak(code, artifact),
        "creationCodeKeccak256": artifact.get("creationCodeKeccak256") or "0x" + keccak(hexstr=artifact["bytecode"]).hex(),
        "pinnedArtifact": f"pinned/{pinned_name}" if pinned_name else None, "pinnedArtifactSha256": ctx.artifact_sha256,
        "compiler": artifact.get("compiler"), "rulesAtDeploy": rule_fingerprint(head),
        "rpcHost": redact_url(getattr(ctx.guard.endpoint_for("send"), "url", "")).split("://", 1)[-1],
        "codeId": getattr(frozen, "code_id", None) if frozen is not None else None, "sourceVerified": False,
        "deployedBy": "irisauth.testnet.ops", "deployedAt": _now(), "journalSession": journal.session_id,
        "generation": generation,
        "setOperatorTxs": [(_entry(journal, "RECEIPT", f"{deploy_op}:setOperator:{k}") or {}).get("tx_hash")
                           for k in range(1, len(ctx.wallet.operators) + 1)],
        "supersedes": None,
    }
    path = ctx.deployment_file
    if superseded is not None:
        archived = _archive_name(path)
        record["supersedes"] = {"file": archived.name, "sha256": _sha256_file(path), "reason": " ".join(str(reason).split())}
        os.rename(path, archived)
        if not ctx.local:
            from irisauth.testnet.protocol import append_deviation

            append_deviation(ctx.cfg, "reimplantacao", str(reason), data={"network": ctx.name, "archived": archived.name,
                                                                        "new_address": address})
    payload = _json_bytes(record)
    _write_once(path, payload)
    copy = ctx.network_dir / "implantacao.json"
    if copy != path:
        if copy.exists():
            os.rename(copy, _archive_name(copy))
        _write_once(copy, payload)
    ctx.deployment = record
    journal.append("NOTE", None, text=f"registro de implantação gravado: {path.name}", address=address)
    ctx.out(f"  registro gravado: {path.name} (contrato {address}, dona {record['owner']}, {record['ownerSource']})")
    return record


# ---------------------------------------------------------------------------- abastecimento
def _require_deployment(ctx: NetworkContext, command: str) -> None:
    if ctx.deployment is None:
        raise OpsRefusal(f"{command}: sem registro de implantação ({ctx.deployment_file.name}); antes dele só "
                         "smoke-send e deploy são aceitos")


def _confirm_balance(ctx: NetworkContext, address: str, minimum: int) -> int:
    from irisauth.testnet.preflight import read_balances

    read = read_balances(ctx.guard, [address], confirm=not ctx.local)
    value = read["balances"][address]
    if value < minimum:
        raise ContractStateMismatch(f"saldo de {address} ({value} wei) abaixo do esperado depois da transferência")
    return value


def fund(ctx: NetworkContext, *, stage: str) -> dict[str, Any]:
    """Abastece, a partir da dona, o déficit de cada conta para o estágio (``alvo − saldo``); idempotente.

    Tetos: alvo por conta até ``funding.max_per_account_eth``; abastecimento cumulativo da rede (todos
    os diários) até ``funding.max_total_eth`` (conferido no razão antes de assinar). Cada
    transferência é seguida de conferência do saldo em ``send`` e na testemunha.
    """
    if stage not in STAGES:
        raise OpsRefusal(f"estágio desconhecido {stage!r}")
    _require_deployment(ctx, "fund")
    if not ctx.execute:
        report = dry_run_fund(ctx, stage)
        return report
    _require_plan_match(ctx)
    journal = _begin(ctx, f"abastecimento-{stage}", "fund", stage=stage)
    results = []
    try:
        sender = ctx.build_sender(journal)
        client = ctx.build_client(sender)
        _resume_open(ctx, sender, lambda op: None)
        plan, transfers = _fund_plan_now(ctx, stage, sender)
        over = [a for a in plan["accounts"] if a["role"] != "owner" and not a["within_cap"]]
        if over:
            raise BudgetExceeded(f"alvo de {over[0]['role']} ({over[0]['target_wei']} wei) acima de "
                                 f"funding.max_per_account_eth: nada é enviado")
        if not transfers:
            ctx.out(f"  abastecimento {stage}: nenhuma conta com déficit; nada a fazer")
        for tx in transfers:
            ctx.check_stop(journal)
            before = _hex_int(ctx.guard.call("eth_getBalance", [tx.to, "latest"])) or 0
            with client.intent(op_id=tx.op_id, timed=False, meta={"role": "owner", "recipient": tx.to, "stage": stage}):
                result = client.transfer(tx.to, tx.value_wei)
            after = _confirm_balance(ctx, tx.to, before + tx.value_wei)
            ctx.out(f"  {tx.op_id}: {_eth(tx.value_wei)} ETH para {tx.to} (saldo {_eth(after)}; bloco "
                    f"{result.block_number})")
            results.append({"op_id": tx.op_id, "to": tx.to, "value_wei": tx.value_wei, "tx_hash": result.tx_hash})
    finally:
        journal.append("SESSION_END", None, reason="fim", command="fund")
    return {"network": ctx.name, "stage": stage, "transfers": results}


def _fund_plan_now(ctx: NetworkContext, stage: str, sender: Any = None) -> tuple[dict[str, Any], list[PlannedTx]]:
    base, _head = _base_fee(ctx)
    txs = planned_transactions(ctx, stage)
    roles = sorted({tx.role for tx in txs} - {"owner"})
    addresses = [ctx.wallet.owner] + [_role_address(ctx, r) for r in roles]
    balances = {a: _hex_int(ctx.guard.call("eth_getBalance", [a, "latest"])) or 0 for a in addresses}
    oracle = _GasOracle(ctx, base_fee_wei=base, balances=balances)
    lines = [oracle.line(tx) for tx in txs if tx.role != "owner"]
    plan = funding_plan(ctx, lines, balances=balances)
    return plan, _fund_transfers(ctx, stage, plan["accounts"])


def dry_run_fund(ctx: NetworkContext, stage: str) -> dict[str, Any]:
    plan, transfers = _fund_plan_now(ctx, stage)
    ctx.out(f"ensaio do abastecimento {stage} em {ctx.name} (fator {plan['safety_factor']}):")
    for account in plan["accounts"]:
        ctx.out(f"  {account['role']:<10} {account['address']}: alvo {_eth(account['target_wei'])}, saldo "
                f"{_eth(account['balance_wei'])}, déficit {_eth(account['deficit_wei'])}"
                + ("" if account["within_cap"] else " (ACIMA do teto por conta)"))
    ctx.out(f"  transferências que o --execute faria: {len(transfers)}; transações enviadas: "
            f"{int(ctx.guard.stats()['per_method'].get('eth_sendRawTransaction', 0))}")
    return {"network": ctx.name, "stage": stage, "dry_run": True, "plan": plan,
            "transfers": [{"op_id": t.op_id, "to": t.to, "value_wei": t.value_wei} for t in transfers]}


# ---------------------------------------------------------------------------- devolução
def sweep(ctx: NetworkContext, *, destination: str | None = None) -> dict[str, Any]:
    """Devolve à dona (a do registro de implantação) o saldo de operadoras e titulares.

    Opcional, desligado por padrão, só depois do fechamento. O valor de cada conta é
    ``saldo − limite × maxFeePerGas`` (a taxa sai da própria conta). ``destination`` existe só para os
    testes: qualquer destino que não seja conta da carteira é recusado pela política de assinatura.

    O valor devolvido é contado pelo razão como devolução (``returned_wei``), fora do abastecimento:
    não consome ``funding.max_total_eth`` nem o teto máximo do código, e a devolução não alarga teto.
    """
    _require_deployment(ctx, "sweep")
    target = to_checksum_address(destination) if destination else to_checksum_address(ctx.deployment["owner"])
    accounts = [*ctx.wallet.operators, *ctx.wallet.holders]
    base, _head = _base_fee(ctx)
    fees = ctx.network.fee_policy()
    gas = ctx.network.gas_policy()
    max_fee, _tip = fees.fees(base, timed=False)
    plan = []
    for k, account in enumerate(accounts):
        balance = _hex_int(ctx.guard.call("eth_getBalance", [account, "latest"])) or 0
        if balance <= 0:
            continue
        try:
            estimate = _hex_int(ctx.guard.call("eth_estimateGas", [{"from": account, "to": target, "value": "0x1"},
                                                                    "latest"])) or 21_000
        except Exception:  # noqa: BLE001 - estimativa impossível: gás intrínseco da transferência
            estimate = 21_000
        limit = gas.limit_for("transfer", estimate)
        value = balance - limit * max_fee
        role = ctx.wallet.roles.get(account, f"conta {k}")
        if value <= 0:
            ctx.out(f"  {role} {account}: saldo {_eth(balance)} não paga a taxa; fica")
            continue
        plan.append({"account": account, "role": role, "value_wei": value, "balance_wei": balance})
    if not ctx.execute:
        for item in plan:
            ctx.out(f"  ensaio: {item['role']} {item['account']} devolveria {_eth(item['value_wei'])} ETH a {target}")
        ctx.out(f"  transações enviadas: {int(ctx.guard.stats()['per_method'].get('eth_sendRawTransaction', 0))} (ensaio)")
        return {"network": ctx.name, "dry_run": True, "plan": plan, "destination": target}
    journal = _begin(ctx, "devolucao", "sweep", destination=target)
    total = sum(item["value_wei"] for item in plan)
    # a devolução à dona não é abastecimento: o razão (com a dona) a conta em returned_wei, fora do
    # teto cumulativo de abastecimento e do teto máximo do código; os tetos são os da configuração
    policy = ctx.signing_policy()
    if total:
        import dataclasses

        policy = dataclasses.replace(policy, max_value_wei=max(policy.max_value_wei,
                                                               max(item["value_wei"] for item in plan)))
    results = []
    try:
        sender = ctx.build_sender(journal, policy=policy)
        client = ctx.build_client(sender)
        _resume_open(ctx, sender, lambda op: None)
        signed = {str(e.get("op_id")) for e in ctx.network_entries() if e.get("event") == "SIGNED"}
        for item in plan:
            ctx.check_stop(journal)
            role_key = item["role"].replace(" ", "")
            n = 1
            while f"sweep:{role_key}:{n}" in signed:
                n += 1
            op_id = f"sweep:{role_key}:{n}"
            # a reserva antes da assinatura não vê os endereços: a anotação a faz devolução, não abastecimento
            sender.ledger.note_transfer(op_id, sender=item["account"], to=target)
            with client.intent(op_id=op_id, timed=False, meta={"role": item["role"], "recipient": target}):
                result = client.transfer(target, item["value_wei"], sender=item["account"])
            ctx.out(f"  {op_id}: {_eth(item['value_wei'])} ETH de {item['account']} para {target} "
                    f"(gás {result.gas_used})")
            results.append({"op_id": op_id, "from": item["account"], "value_wei": item["value_wei"],
                            "fee_wei": result.fee_wei, "tx_hash": result.tx_hash})
    finally:
        journal.append("SESSION_END", None, reason="fim", command="sweep")
    return {"network": ctx.name, "destination": target, "transfers": results}


# ---------------------------------------------------------------------------- carteira
def wallet_report(ctx: NetworkContext, *, write_addresses: bool = False, probe_mainnet: bool = True,
                  confirm: Callable[[str], bool] | None = None) -> dict[str, Any]:
    """Endereços, papéis, saldos e nonces na rede e uso em mainnet (só leitura).

    Com ``write_addresses`` (exige a carteira de segredos) regrava ``secrets/testnet_addresses.json``
    com os endereços efetivos, mostrando antes e depois e pedindo confirmação (``confirm``; padrão:
    pergunta no terminal, recusa sem terminal). Conta com uso em mainnet sem a flag: código 3.
    """
    from irisauth.chain.wallet import (
        Wallet,
        assert_mainnet_usage_allowed,
        mainnet_usage,
        read_only_guards,
        write_addresses_file,
    )

    wallet = ctx.wallet
    out = ctx.out
    out(f"carteira de {ctx.name} (chain ID {ctx.chain_id}); dona: {wallet.owner} ({wallet.owner_source})")
    roles = wallet.roles
    rows = []
    for address in wallet.addresses:
        balance = _hex_int(ctx.guard.call("eth_getBalance", [address, "latest"]))
        nonce = _hex_int(ctx.guard.call("eth_getTransactionCount", [address, "latest"]))
        rows.append({"role": roles.get(address), "address": address, "index": wallet.index_of(address),
                     "balance_wei": balance, "nonce": nonce})
        out(f"  {roles.get(address, '?'):<18} {address}  saldo {_eth(balance)}  nonce {nonce}")
    usage: dict[str, str] = {}
    if probe_mainnet and not ctx.local:
        guards = ctx.mainnet_guards() if ctx.mainnet_guards is not None else read_only_guards(
            list(ctx.cfg.mainnet_probe_urls), 1, request_timeout_s=float(ctx.cfg.rpc.request_timeout_s))
        try:
            usage = mainnet_usage(wallet.addresses, guards)
        finally:
            for guard in guards:
                guard.close()
        for address, state in usage.items():
            mark = "" if state == "sem_uso" else "   <<< ATENÇÃO"
            out(f"  mainnet {roles.get(address, '?'):<18} {address}: {state}{mark}")
    written = None
    if write_addresses:
        if not isinstance(wallet, Wallet):
            raise OpsRefusal("--write-addresses exige --read-secrets (endereços efetivos da carteira de segredos)")
        written = write_addresses_file(wallet, ctx.cfg.path("public_addresses"), confirm=confirm or _terminal_confirm)
        out(f"  arquivo de endereços regravado: {written.name}")
    result = {"network": ctx.name, "accounts": rows, "mainnet": usage, "written": str(written) if written else None}
    if usage:
        assert_mainnet_usage_allowed(usage, allow_history=ctx.allow_mainnet_history,
                                     allow_unknown=ctx.allow_mainnet_unknown)
    return result


def _terminal_confirm(text: str) -> bool:
    if not sys.stdin.isatty():
        return False
    print(text)
    answer = input("Gravar o arquivo de endereços? Digite 'sim' para confirmar: ")
    return answer.strip().lower() == "sim"


# ---------------------------------------------------------------------------- varredura de segredos
def _tracked_and_untracked(root: Path) -> list[Path]:
    done = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root,
                          capture_output=True, timeout=120, check=False)
    if done.returncode != 0:
        raise OpsRefusal("secrets-scan: `git ls-files` falhou; a varredura precisa do Git para saber o que é ignorado")
    return [root / os.fsdecode(name) for name in done.stdout.split(b"\0") if name]


def secrets_scan(cfg: Any, wallet: Any, *, root: str | os.PathLike[str] | None = None, out: OutFn = print,
                 files: Iterable[Path] | None = None) -> dict[str, Any]:
    """Procura, em todo arquivo não ignorado pelo Git, segredo carregado na carteira (B11); só nomes saem.

    Arquivos acima de 8 MB não são lidos (listados à parte). Devolve ``{"found", "skipped", "scanned"}``.
    """
    base = Path(root) if root is not None else Path(cfg.root)
    targets = list(files) if files is not None else _tracked_and_untracked(base)
    found: list[str] = []
    skipped: list[str] = []
    scanned = 0
    for path in targets:
        try:
            if not path.is_file() or path.is_symlink():
                continue
            size = path.stat().st_size
        except OSError:
            continue
        rel = os.path.relpath(path, base)
        if size > _SCAN_MAX_BYTES:
            skipped.append(rel)
            continue
        try:
            text = path.read_bytes().decode("utf-8", "replace")
        except OSError:
            skipped.append(rel)
            continue
        scanned += 1
        if wallet.secret_check(text):
            found.append(rel)
    for rel in found:
        out(f"SEGREDO em {rel}")
    for rel in skipped:
        out(f"não lido (grande ou ilegível): {rel}")
    out(f"secrets-scan: {scanned} arquivo(s) lido(s), {len(found)} com segredo")
    return {"found": found, "skipped": skipped, "scanned": scanned}
