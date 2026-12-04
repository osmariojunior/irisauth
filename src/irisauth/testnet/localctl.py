"""Controles locais da campanha em testnet, pelo mesmo executor (seção 5.9 do projeto, unidade U10).

``local-control --arm <braço> [--chunk K]`` sobe um nó Hardhat PRÓPRIO na porta
``local_control.port`` (8549), roda um braço de ``local_control.arms`` e derruba o nó no fim. Só nó
local: a carteira é a pública do Hardhat (``Wallet.for_local_dev``, contas 0 a 7, que o nó novo
abastece com 10.000 ETH cada) e ``secrets/`` nunca é lido. O contrato é o do artefato fixado
(``paths.pinned``).

Braços (``configs/testnet.yaml``):

- ``signer: signed`` (``local-auto``, ``local-12s``, ``local-1s``): o MESMO caminho das testnets.
  Contexto de :func:`irisauth.testnet.ops.open_context` na rede ``"local"``, cuja configuração
  herda ``gas``, ``fees``, ``caps``, ``funding``, ``timing`` e ``replacement`` de
  ``local_control.inherit`` (Hoodi): margem de 1,25 sobre a estimativa, tetos por operação,
  gorjeta de 1 gwei nas cronometradas e 0,3 gwei nas outras, teto de taxa por transação.
  Implantação por :func:`irisauth.testnet.ops.deploy` (contrato e um ``setOperator`` por operadora,
  registro ``implantacao.json``); cada transação do plano por :class:`irisauth.testnet.session.Executor`
  (``SignedIrisRegistryClient`` dentro de ``client.intent``, diário de escrita antecipada,
  pré-voo, invariante de saldo).
- ``signer: unlocked`` (``local-auto-unlocked``): a mesma sequência de 12 passos pelo
  ``IrisRegistryClient`` de hoje (conta desbloqueada no nó, ``eth_sendTransaction``, limites de
  gás fixos, recibo a 2 ms), a ponte com o roteiro do E2. Nada é assinado aqui: as linhas
  ``SIGNED``, ``SENT`` e ``RECEIPT`` são gravadas DEPOIS do recibo, com ``signer: "no"`` (quem
  assinou foi o nó), para que o relatório leia este braço pela mesma estrutura de diário.

**O que cada braço roda.** ``users`` usuários cronometrados (mais o aquecimento de cada sessão do
plano), em sessões de ``campaign.users_per_session``: 100 usuários são as sessões 0 a 3 do plano
local. O braço de referência (``local-auto``, com ``local_control.degree0: true``) roda antes o
MESMO bloco do degrau 0 das testnets: usuário de fumaça, as duas sondas negativas e as 15
variantes de gás × ``campaign.gas_variants.samples``, que dão a referência de H1 por (variante,
papel). Mineração: ``auto`` (um bloco por transação) ou ``interval`` (``block_time_ms``; a
implantação roda antes em automine, fora da medição). Pausa sorteada do plano ([0, 12 s)) só nos
braços com bloco igual ao slot (``local-12s``); nos demais, nenhuma. Sondagem do recibo:
``receipt_poll_ms`` do braço.

**Rodadas.** O nó local não guarda estado entre processos: cada execução é uma RODADA nova, com
nó novo, implantação nova e plano novo, em ``<results>/local/<braço>/rNN[-blocoK]/`` (plano
``plano.json``, ``implantacao.json``, ``sessoes/<id>/journal.jsonl`` e ``rodada.json``). Os
``op_id`` e os identificadores de sessão do plano levam o prefixo da rodada (``r01:s00:u01:01``,
sessão ``r01-s00``), para que o relatório, que junta todos os diários do braço, não misture duas
rodadas. Rodada interrompida não retoma (o contrato sumiu com o nó): fica como está, com
``SESSION_END`` de erro ou de parada e ``rodada.json`` com o estado, e uma nova rodada é rodada.
``--chunk K`` roda só a sessão ``K`` do plano (``local-12s``: 4 blocos de 25 usuários, cerca de
65 min cada); sem ``--chunk``, todas as sessões do braço em uma rodada.

Parada limpa: arquivo ``STOP`` na pasta da rodada (antes de cada transação), em
``<results>/local/<braço>/STOP`` ou em ``<results>/local/STOP`` (entre usuários), e os sinais
``SIGINT``, ``SIGTERM`` e ``SIGHUP``: a transação em voo termina, ``SESSION_END`` é gravado e o
código de saída é 4. Uma execução de controle local por vez (trava ``<wal>/local/lock.pid``; o nó
também recusa porta ocupada).

Exemplo (da cópia congelada):
    scripts/run_frozen.sh execucoes/<cópia> -m irisauth.testnet local-control --arm local-auto
    scripts/run_frozen.sh execucoes/<cópia> -m irisauth.testnet local-control --arm local-12s --chunk 0
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Sequence

from eth_utils import keccak, to_checksum_address

from irisauth.chain.networks import LOCAL_CHAIN_ID, ContractStateMismatch, SafetyRefusal, rule_fingerprint, rules_name

__all__ = [
    "LOCAL_DIR",
    "REFERENCE_ARM",
    "RUN_NAME",
    "LocalControlError",
    "LocalRunOptions",
    "arm_dir",
    "arm_policy",
    "arm_sessions",
    "command",
    "local_plan",
    "local_wallet",
    "next_run_id",
    "run_arm",
]

#: Subpasta dos braços dentro de ``paths.results`` (``results/testnet/local/<braço>/``).
LOCAL_DIR: Final[str] = "local"
#: Braço de referência de H1: só ele roda o bloco do degrau 0 (5.9).
REFERENCE_ARM: Final[str] = "local-auto"
#: Resumo de cada rodada, na pasta dela.
RUN_NAME: Final[str] = "rodada.json"
RUN_SCHEMA: Final[str] = "irisauth-local-run/1"
#: Comando gravado nas linhas ``SESSION_START``.
COMMAND: Final[str] = "local-control"
#: Espera máxima por um recibo no nó local (bloco de 12 s com folga).
RECEIPT_TIMEOUT_S: Final[float] = 120.0
_WAIT_CHUNK_S: Final[float] = 0.25


class LocalControlError(SafetyRefusal):
    """Recusa do controle local (braço sem sessões suficientes no plano, bloco inexistente...). Código 2."""


@dataclass
class LocalRunOptions:
    """Opções de uma rodada (os padrões são os da execução E1).

    Attributes:
        limit_transactions: miniatura: para depois de N transações do plano nas sessões (o degrau 0
            não conta); ``SESSION_END`` com ``reason: "limite"``. Só testes e conferência rápida.
        users: usuários cronometrados (padrão: ``users`` do braço).
        install_signals: tratadores de ``SIGINT``, ``SIGTERM`` e ``SIGHUP`` (desligados nos testes).
        reads: leituras ``getRecord`` por sessão (padrão: ``campaign.read_samples``).
        out: saída das linhas de progresso.
    """

    limit_transactions: int | None = None
    users: int | None = None
    install_signals: bool = True
    reads: int | None = None
    out: Callable[[str], None] = print


# ---------------------------------------------------------------------------- caminhos, carteira, plano
def arm_dir(cfg: Any, arm: str) -> Path:
    """``<results>/local/<braço>`` (o que o relatório lê como ambiente ``<braço>``)."""
    cfg.local_control.arm(arm)
    return Path(cfg.results_dir) / LOCAL_DIR / arm


def next_run_id(directory: Path, chunk: int | None = None) -> str:
    """Próximo identificador livre: ``r01``, ``r02``... (``-bloco<K>`` com ``--chunk``)."""
    used = set()
    if directory.is_dir():
        for child in directory.iterdir():
            name = child.name
            if child.is_dir() and len(name) >= 3 and name[0] == "r" and name[1:3].isdigit():
                used.add(int(name[1:3]))
    n = 1
    while n in used:
        n += 1
    if n > 99:
        raise LocalControlError(f"{directory}: 99 rodadas já gravadas; mova as antigas para outro lugar")
    return f"r{n:02d}" + (f"-bloco{int(chunk)}" if chunk is not None else "")


def local_wallet(cfg: Any) -> Any:
    """Carteira pública do Hardhat nos índices de ``wallet`` (0, 1 a 4, 5 a 7): só 31337, nunca ``secrets/``."""
    from irisauth.chain.wallet import Wallet

    return Wallet.for_local_dev(operator_indices=cfg.wallet.operator_indices, holder_indices=cfg.wallet.holder_indices,
                                owner_index=cfg.wallet.owner_index)


def arm_sessions(cfg: Any, arm: Any, *, chunk: int | None = None, users: int | None = None) -> list[tuple[int, int]]:
    """Sessões do plano que a rodada usa: ``[(índice, usuários cronometrados), ...]``.

    ``users`` usuários em sessões de ``campaign.users_per_session`` (100 → sessões 0 a 3 com 25);
    a última pode ficar parcial. ``chunk`` escolhe uma só.
    """
    per = int(cfg.campaign.users_per_session)
    total = int(arm.users if users is None else users)
    if total < 1:
        raise LocalControlError(f"{arm.name}: users tem de ser pelo menos 1")
    n = math.ceil(total / per)
    available = int(cfg.campaign.regular_sessions) + int(cfg.campaign.spare_sessions)
    if n > available:
        raise LocalControlError(f"{arm.name}: {total} usuários pedem {n} sessões de {per}, e o plano tem {available}")
    sessions = [(i, min(per, total - i * per)) for i in range(n)]
    if chunk is None:
        return sessions
    if not 0 <= int(chunk) < n:
        raise LocalControlError(f"{arm.name}: --chunk {chunk} fora de 0..{n - 1} ({n} bloco(s) de até {per} usuários)")
    return [sessions[int(chunk)]]


def _prefix_ids(node: Any, prefix: str) -> Any:
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key in ("op_id", "after") and isinstance(value, str):
                out[key] = f"{prefix}:{value}"
            else:
                out[key] = _prefix_ids(value, prefix)
        return out
    if isinstance(node, list):
        return [_prefix_ids(item, prefix) for item in node]
    return node


def local_plan(cfg: Any, wallet: Any, *, run_id: str, sessions: Sequence[int], degree0: bool,
               token_bytes: Callable[[int], bytes] | None = None) -> dict[str, Any]:
    """Plano da rodada: ``plan.build_plan(cfg, "local")`` com só as sessões usadas e ``op_id`` prefixados.

    O degrau 0 fica no plano sempre (é pequeno e o pré-voo confere os alvos de ``setOperator``
    dele); rajadas e braços de gorjeta saem (o controle local não os roda). ``sessionPrefix`` e
    ``runId`` ficam registrados no próprio plano.
    """
    from irisauth.testnet.config import current_code_id
    from irisauth.testnet.plan import accounts_from_wallet, build_plan

    kwargs = {"token_bytes": token_bytes} if token_bytes is not None else {}
    plan = build_plan(cfg, "local", accounts=accounts_from_wallet(wallet), code_id=current_code_id(), **kwargs)
    wanted = {int(i) for i in sessions}
    plan["sessions"] = [s for s in plan["sessions"] if int(s["index"]) in wanted]
    plan["bursts"] = {**plan.get("bursts", {}), "enabled": False, "items": []}
    plan["tip_arms"] = {**plan.get("tip_arms", {}), "arms_gwei": [], "items": []}
    plan = _prefix_ids(plan, run_id)
    plan.update(runId=run_id, degree0Run=bool(degree0))
    return plan


def arm_policy(cfg: Any) -> dict[str, Any]:
    """``gas``, ``fees`` e ``caps`` herdados de ``local_control.inherit`` (o que os braços assinados usam)."""
    data = cfg.local_network().data
    return {"inherit": cfg.local_control.inherit, "gas": dict(data["gas"]), "fees": dict(data["fees"]),
            "caps": dict(data["caps"])}


def _write_once(path: Path, document: Any) -> str:
    data = (json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _load_1m() -> float | None:
    try:
        return round(os.getloadavg()[0], 3)
    except OSError:
        return None


def _pauses(cfg: Any, arm: Any) -> bool:
    """Pausa sorteada do plano só quando o bloco é igual ao slot (``local-12s``): a fase fica sorteada."""
    if arm.mining != "interval" or arm.block_time_ms is None:
        return False
    return int(arm.block_time_ms) >= int(round(float(cfg.local_network().slot_seconds) * 1000.0))


# ---------------------------------------------------------------------------- parada pelos arquivos externos
class _OuterStop:
    """``STOP`` do braço e da pasta ``local/`` (conferidos entre usuários; o da rodada, antes de cada transação)."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = [Path(p) for p in paths]

    def found(self) -> Path | None:
        return next((p for p in self.paths if p.exists()), None)

    def check(self, journal: Any) -> None:
        from irisauth.testnet.session import SessionStopped

        found = self.found()
        if found is not None:
            journal.append("STOP", None, source=f"arquivo:{found.parent.name}/{found.name}")
            raise SessionStopped(f"arquivo STOP em {found}: parada antes do próximo usuário")


# ---------------------------------------------------------------------------- rodada
@dataclass
class _Run:
    cfg: Any
    arm: Any
    run_id: str
    chunk: int | None
    directory: Path
    wal_dir: Path
    plan: dict[str, Any]
    plan_sha256: str
    sessions: list[tuple[int, int]]
    degree0: bool
    options: LocalRunOptions
    url: str
    node_info: dict[str, Any] = field(default_factory=dict)
    summaries: list[dict[str, Any]] = field(default_factory=list)
    transactions: int = 0
    limited: bool = False
    registered: list[str] = field(default_factory=list)

    @property
    def out(self) -> Callable[[str], None]:
        return self.options.out

    def start_fields(self, **extra: Any) -> dict[str, Any]:
        from irisauth.testnet.config import current_code_id

        arm = self.arm
        fields = {"arm": arm.name, "run": self.run_id, "chunk": self.chunk, "signer": arm.signer,
                  "mining": arm.mining, "block_time_ms": arm.block_time_ms, "inherit": self.cfg.local_control.inherit,
                  "code_id": current_code_id(), "config_sha256": self.cfg.config_sha256(),
                  "plan_sha256": self.plan_sha256, "load_1m_start": _load_1m()}
        fields.update(extra)
        return fields

    def budget_left(self) -> int | None:
        limit = self.options.limit_transactions
        if limit is None:
            return None
        return max(0, int(limit) - self.transactions)


def _session_id(run: _Run, sid: str) -> str:
    return f"{run.run_id}-{sid}"


def _read_pool(run: _Run) -> list[str]:
    """Usuários cadastrados NESTA rodada (o contrato é novo a cada rodada), na ordem do cadastro."""
    return list(dict.fromkeys(run.registered))


# ---------------------------------------------------------------------------- braço assinado
def _context(run: _Run, *, execute: bool = True) -> Any:
    from irisauth.testnet.ops import open_context

    return open_context(run.cfg, "local", execute=execute, wallet=local_wallet(run.cfg), network_dir=run.directory,
                        wal_dir=run.wal_dir, plan=run.plan, local_url=run.url, out=run.out, lock=False)


def _run_options(run: _Run) -> Any:
    from irisauth.testnet.session import RunOptions

    return RunOptions(pauses=_pauses(run.cfg, run.arm), heartbeat=True, receipt_poll_ms=float(run.arm.receipt_poll_ms),
                      sntp_servers=(), max_load=None, preflight_tolerance_s=0.0, reads=run.options.reads,
                      install_signals=run.options.install_signals, receipt_timeout_s=RECEIPT_TIMEOUT_S)


def _signed_user(executor: Any, user: Mapping[str, Any], *, kind: str, run: _Run, outer: _OuterStop,
                 budget: bool) -> dict[str, Any]:
    """``Executor.run_user`` com o limite de transações da miniatura (mesmas regras de parada do usuário)."""
    outer.check(executor.journal)
    steps = list(user["steps"])
    outcomes = []
    status = "completo"
    for step in steps:
        if budget and run.budget_left() == 0:
            status = "limite"
            run.limited = True
            break
        outcome = executor.run_step(step, kind=kind, user=user, siblings=steps)
        outcomes.append(outcome)
        if budget:
            run.transactions += 1
        if step.get("function") == "registerTemplate" and outcome.status in ("ok", "feito"):
            run.registered.append(str(user.get("user_id")))
        if outcome.status in ("x4", "anomalia", "abandonada"):
            status = {"x4": "abandonado_x4", "anomalia": "pulado_anomalia", "abandonada": "abandonado"}[outcome.status]
            break
    item = {"user": user.get("user"), "status": status, "steps": len(outcomes),
            "decisions": [o.decision for o in outcomes if o.decision is not None]}
    executor.users.append(item)
    if status == "pulado_anomalia":
        executor.degraded = True
    run.out(f"  {user.get('user')}: {status} ({len(outcomes)}/{len(steps)} passos)")
    return item


def _signed_degree0(run: _Run, outer: _OuterStop) -> None:
    """O bloco do degrau 0 das testnets (fumaça, sondas, variantes), pelo mesmo executor."""
    from irisauth.testnet.session import Executor

    degree0 = run.plan["degree0"]
    with _context(run) as ctx:
        executor = Executor(ctx, _session_id(run, "d0-fumaca"), command=COMMAND, kind="fumaca", options=_run_options(run))
        executor.begin(**run.start_fields(stage="d0", block="fumaca"))

        def smoke_body() -> dict[str, Any]:
            _signed_user(executor, degree0["smoke"], kind="fumaca", run=run, outer=outer, budget=False)
            probes = []
            for probe in degree0.get("negative_probes", []):
                after = probe.get("after")
                if after and not executor._done(str(after)):  # noqa: SLF001 - mesma regra de run_smoke
                    executor.journal.append("NOTE", probe["op_id"], text=f"sonda pulada: {after} sem recibo de sucesso")
                    continue
                outcome = executor.run_step(probe, kind="sonda", siblings=[probe])
                probes.append({"op_id": outcome.op_id, "status": outcome.status, "error": outcome.error})
                run.out(f"  {probe['op_id']} ({probe.get('name')}): {outcome.status} {outcome.error or ''}")
            summary = executor.finish()
            summary["probes"] = probes
            return summary

        run.summaries.append(executor.guarded(smoke_body))
    with _context(run) as ctx:
        executor = Executor(ctx, _session_id(run, "d0-variantes"), command=COMMAND, kind="variante",
                            options=_run_options(run))
        executor.begin(**run.start_fields(stage="d0", block="variantes"))

        def variants_body() -> dict[str, Any]:
            results = []
            for sample in degree0.get("gas_variants", []):
                outer.check(executor.journal)
                steps = list(sample["steps"])
                status = "completa"
                for step in steps:
                    outcome = executor.run_step(step, kind="variante", sample=int(sample["sample"]), siblings=steps)
                    if outcome.status in ("x4", "anomalia", "abandonada"):
                        status = outcome.status
                        break
                if status == "anomalia":
                    executor.degraded = True
                results.append({"sample": sample["sample"], "status": status})
                run.out(f"  amostra {sample['sample']} das variantes: {status}")
            summary = executor.finish()
            summary["samples"] = results
            return summary

        run.summaries.append(executor.guarded(variants_body))


def _signed_sessions(run: _Run, outer: _OuterStop) -> None:
    from irisauth.testnet.session import Executor

    by_index = {int(s["index"]): s for s in run.plan["sessions"]}
    for index, n_users in run.sessions:
        if run.limited:
            break
        session = by_index[index]
        sid = _session_id(run, str(session["id"]))
        with _context(run) as ctx:
            executor = Executor(ctx, sid, command=COMMAND, kind="sessao", options=_run_options(run))
            executor.begin(**run.start_fields(index=index, stage=None, session_kind=session.get("kind"),
                                              users_planned=n_users))

            def body(session: Mapping[str, Any] = session, n_users: int = n_users) -> dict[str, Any]:
                warm = list(session.get("warmup", []))
                for user in warm:
                    if run.budget_left() == 0:
                        break
                    _signed_user(executor, user, kind="aquecimento", run=run, outer=outer, budget=True)
                if warm and not run.limited:
                    executor.check_rules()
                for user in list(session.get("users", []))[:n_users]:
                    if run.budget_left() == 0:
                        run.limited = True
                        break
                    _signed_user(executor, user, kind="sessao", run=run, outer=outer, budget=True)
                executor.run_reads(_read_pool(run), count=run.options.reads)
                return executor.finish("limite" if run.limited else "fim")

            run.summaries.append(executor.guarded(body))


def _run_signed(run: _Run, node: Any) -> None:
    from irisauth.testnet import ops

    outer = _OuterStop([run.directory.parent / "STOP", run.directory.parent.parent / "STOP"])
    with _context(run) as ctx:
        ops.deploy(ctx, confirm_owner=ctx.wallet.owner)
    if run.arm.mining == "interval":
        node.set_automine(False)
        node.set_interval_mining(int(run.arm.block_time_ms))
        run.out(f"  mineração por intervalo: um bloco a cada {int(run.arm.block_time_ms)} ms")
    if run.degree0:
        _signed_degree0(run, outer)
    _signed_sessions(run, outer)


# ---------------------------------------------------------------------------- braço desbloqueado
class _StopShim:
    """Ponte para ``StopControl``: os três arquivos ``STOP`` (rodada, braço, ``local/``)."""

    def __init__(self, run: _Run) -> None:
        self.outer = _OuterStop([run.directory / "STOP", run.directory.parent / "STOP",
                                 run.directory.parent.parent / "STOP"])

    def check_stop(self, journal: Any = None) -> None:
        from irisauth.testnet.ops import StopRequested

        found = self.outer.found()
        if found is not None:
            if journal is not None:
                journal.append("STOP", None, source=f"arquivo:{found.parent.name}/{found.name}")
            raise StopRequested(f"arquivo STOP em {found}: parada antes da próxima transação")


def _masked_runtime_keccak(code: str, artifact: Mapping[str, Any]) -> str:
    data = bytearray.fromhex(code[2:])
    for references in (artifact.get("immutableReferences") or {}).values():
        for ref in references:
            start, length = int(ref["start"]), int(ref["length"])
            data[start:start + length] = bytes(length)
    return "0x" + keccak(bytes(data)).hex()


def _hex_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        return int(value, 16)
    return int(value)


class _UnlockedArm:
    """A sequência de 12 passos pelo ``IrisRegistryClient`` de hoje (conta desbloqueada do nó)."""

    def __init__(self, run: _Run, artifact: Mapping[str, Any], artifact_sha256: str, pinned_name: str) -> None:
        from irisauth.chain.client import IrisRegistryClient
        from irisauth.testnet.session import StopControl

        self.run = run
        self.artifact = dict(artifact)
        self.artifact_sha256 = artifact_sha256
        self.pinned_name = pinned_name
        self.wallet = local_wallet(run.cfg)
        self.client = IrisRegistryClient(run.url, artifact=self.artifact, owner=self.wallet.owner,
                                         receipt_poll_ms=float(run.arm.receipt_poll_ms),
                                         receipt_timeout_s=RECEIPT_TIMEOUT_S, chain_id=LOCAL_CHAIN_ID)
        self.stop = StopControl(_StopShim(run), install=run.options.install_signals)
        self.journal: Any = None
        self.pauses = _pauses(run.cfg, run.arm)
        self.deployment: dict[str, Any] | None = None

    # ------------------------------------------------------------------ auxiliares
    def _open(self, session_id: str, **fields: Any) -> Any:
        from irisauth.chain.journal import Journal

        if self.journal is not None:
            self.journal.close()
        self.journal = Journal.open_session(self.run.directory, self.run.wal_dir, session_id,
                                            secret_check=self.wallet.secret_check)
        head = self.client._rpc("eth_getBlockByNumber", ["latest", False]) or {}  # noqa: SLF001 - mesma conexão do cliente
        fingerprint = rule_fingerprint(head)
        start = {"network": "local", "chain_id": LOCAL_CHAIN_ID, "command": COMMAND, "owner": self.wallet.owner,
                 "owner_source": "hardhat_unlocked", "send_endpoint": "hardhat", "rules": rules_name(fingerprint),
                 "rule_fields": dict(fingerprint), "head_number": _hex_int(head.get("number")),
                 "receipt_poll_ms": float(self.run.arm.receipt_poll_ms), "resume": False,
                 "code_keccak256": (self.deployment or {}).get("runtimeCodeKeccak256"),
                 "contract": (self.deployment or {}).get("address")}
        start.update(self.run.start_fields(**fields))
        self.journal.append("SESSION_START", None, **start)
        self.journal.append("NOTE", None, text="braço desbloqueado: o nó assina (eth_sendTransaction); SIGNED, SENT e "
                                               "RECEIPT são gravadas depois do recibo, com signer 'no'")
        return self.journal

    def _check_stop(self) -> None:
        self.stop.check(self.journal)

    def _wait(self, seconds: float) -> None:
        remaining = max(0.0, float(seconds))
        while remaining > 0:
            chunk = min(_WAIT_CHUNK_S, remaining)
            time.sleep(chunk)
            remaining -= chunk
            self._check_stop()

    def _record(self, op_id: str, function: str, result: Any, *, t0_wall_ns: int, meta: Mapping[str, Any],
                data: str, status: int = 1, revert_reason: str | None = None, decision: bool | None = None,
                pause_s: float = 0.0) -> None:
        """``SIGNED``, ``SENT`` e ``RECEIPT`` de uma transação já minerada (dados lidos do nó, fora da medição)."""
        tx_hash = result.tx_hash
        tx = self.client._rpc("eth_getTransactionByHash", [tx_hash]) or {}  # noqa: SLF001
        receipt = self.client._rpc("eth_getTransactionReceipt", [tx_hash]) or {}  # noqa: SLF001
        block = self.client._rpc("eth_getBlockByHash", [receipt.get("blockHash"), False]) or {}  # noqa: SLF001
        sent_data = str(tx.get("input") or tx.get("data") or "0x")
        if sent_data.lower() != str(data).lower():
            raise ContractStateMismatch(f"{op_id}: o nó registrou calldata diferente do plano")
        raw = bytes.fromhex(sent_data[2:])
        gas_price = _hex_int(tx.get("gasPrice"))
        max_fee = _hex_int(tx.get("maxFeePerGas"))
        tip = _hex_int(tx.get("maxPriorityFeePerGas"))
        self.journal.append(
            "SIGNED", op_id, operation=function, function=function, sender=to_checksum_address(tx["from"]),
            nonce=_hex_int(tx["nonce"]), tx_hash=tx_hash, to=to_checksum_address(tx["to"]) if tx.get("to") else None,
            value_wei=_hex_int(tx.get("value")) or 0, gas_limit=_hex_int(tx["gas"]),
            max_fee_per_gas_wei=max_fee if max_fee is not None else gas_price,
            max_priority_fee_per_gas_wei=tip if tip is not None else gas_price, chain_id=LOCAL_CHAIN_ID,
            calldata_bytes=len(raw), calldata_zero_bytes=raw.count(0), signer="no", gas_source="fixo",
            **dict(meta),
        )
        self.journal.append("SENT", op_id, tx_hash=tx_hash, attempt=1, t0_wall_ns=int(t0_wall_ns),
                            sub_ms=round(float(result.submit_ms), 3) if result.submit_ms is not None else None,
                            pause_s=float(pause_s), load_1m=_load_1m(), endpoint=self.run.url.split("://", 1)[-1])
        fields: dict[str, Any] = {
            "tx_hash": tx_hash, "status": int(status), "gas_used": _hex_int(receipt["gasUsed"]),
            "effective_gas_price_wei": _hex_int(receipt.get("effectiveGasPrice")) or 0,
            "block_number": _hex_int(receipt["blockNumber"]), "block_hash": receipt["blockHash"],
            "block_timestamp": _hex_int(block.get("timestamp")), "transaction_index": _hex_int(receipt.get("transactionIndex")),
            "inc_ms": round(float(result.latency_ms), 3) if result.latency_ms is not None else None,
            "first_hit_ms": round(float(result.latency_ms), 3) if result.latency_ms is not None else None,
        }
        if revert_reason is not None:
            fields["revert_reason"] = revert_reason
        if decision is not None:
            fields["decision"] = bool(decision)
        self.journal.append("RECEIPT", op_id, **fields)

    # ------------------------------------------------------------------ implantação
    def deploy(self) -> dict[str, Any]:
        from irisauth.chain.client import _same_runtime_code

        run, client, wallet = self.run, self.client, self.wallet
        self._open(_session_id(run, "implantacao"), kind="operacao", stage="d0")
        try:
            t0 = time.time_ns()
            result = client.deploy(operators=[])
            deploy_op = f"{run.run_id}:deploy"
            self._record(deploy_op, "deploy", result, t0_wall_ns=t0, data=str(self.artifact["bytecode"]),
                         meta={"role": "owner", "step": "deploy", "timed": False, "warmup": False, "kind": "operacao"})
            set_ops = []
            for k, operator in enumerate(wallet.operators, start=1):
                t0 = time.time_ns()
                step_result = client.set_operator(operator, True)
                data = client._encode("setOperator", [to_checksum_address(operator), True])  # noqa: SLF001
                op_id = f"{deploy_op}:setOperator:{k}"
                self._record(op_id, "setOperator", step_result, t0_wall_ns=t0, data=data,
                             meta={"role": "owner", "step": "setOperator", "operator": k, "timed": False,
                                   "warmup": False, "kind": "operacao"})
                set_ops.append(step_result.tx_hash)
            client.operators = list(wallet.operators)
            code = client._rpc("eth_getCode", [client.address, "latest"])  # noqa: SLF001
            if not isinstance(code, str) or not _same_runtime_code(code, self.artifact):
                raise ContractStateMismatch(f"código em {client.address} diferente do artefato fixado")
            missing = [op for op in wallet.operators if not client.is_operator(op)]
            if missing or client.contract_owner() != wallet.owner:
                raise ContractStateMismatch("dona ou operadoras do contrato diferentes da carteira depois da implantação")
            record = {
                "schema": "irisauth-deployment/2", "contract": "IrisRegistry", "network": "local",
                "chainId": LOCAL_CHAIN_ID, "checkpoint": None, "address": client.address, "owner": wallet.owner,
                "ownerSource": "hardhat_unlocked", "operators": list(wallet.operators), "holders": list(wallet.holders),
                "txHash": result.tx_hash, "blockNumber": result.block_number, "gasUsed": result.gas_used,
                "runtimeCodeKeccak256": _masked_runtime_keccak(code, self.artifact),
                "creationCodeKeccak256": self.artifact.get("creationCodeKeccak256"),
                "pinnedArtifact": f"pinned/{self.pinned_name}", "pinnedArtifactSha256": self.artifact_sha256,
                "compiler": self.artifact.get("compiler"), "rpcHost": run.url.split("://", 1)[-1],
                "deployedBy": "irisauth.testnet.localctl", "deployedAt": _utc_now(),
                "journalSession": self.journal.session_id, "generation": 1, "setOperatorTxs": set_ops,
                "signer": "unlocked",
            }
            _write_once(run.directory / "implantacao.json", record)
            self.deployment = record
            self.journal.append("NOTE", None, text="registro de implantação gravado: implantacao.json",
                                address=client.address)
            run.out(f"  contrato implantado em {client.address} (desbloqueado, {len(set_ops)} operadoras)")
            self.journal.append("SESSION_END", None, reason="fim", command=COMMAND)
        except BaseException as exc:
            self.journal.append("SESSION_END", None, reason="erro", command=COMMAND, error=type(exc).__name__)
            raise
        return record

    # ------------------------------------------------------------------ passos
    def _call(self, step: Mapping[str, Any], sender: str) -> Any:
        client = self.client
        function, args = step["function"], list(step["args"])
        if function == "registerTemplate":
            holder = args[2] if len(args) > 2 else None
            if holder is not None and int(str(holder), 16) == 0:
                holder = None
            return client.register(args[0], args[1], sender=sender, holder=holder)
        if function == "logVerification":
            return client.log_verification(args[0], args[1], bool(args[2]), sender=sender)
        if function == "revokeTemplate":
            return client.revoke(args[0], sender=sender)
        if function == "reissueTemplate":
            return client.reissue(args[0], args[1], sender=sender)
        if function == "setOperator":
            if sender != client.owner:
                raise LocalControlError(f"{step['op_id']}: setOperator só pela dona")
            return client.set_operator(args[0], bool(args[1]))
        raise LocalControlError(f"{step['op_id']}: função {function!r} fora da sequência")

    def _role(self, role: str) -> str:
        wallet = self.wallet
        if role == "owner":
            return wallet.owner
        if role.startswith("operator"):
            return wallet.operators[int(role[len("operator"):]) - 1]
        if role.startswith("holder"):
            return wallet.holders[int(role[len("holder"):]) - 1]
        raise LocalControlError(f"papel desconhecido no plano: {role!r}")

    def run_step(self, step: Mapping[str, Any], *, kind: str, user: Mapping[str, Any]) -> tuple[str, bool | None]:
        from irisauth.chain.client import ContractRevert

        client, op_id = self.client, str(step["op_id"])
        self._check_stop()
        timed = bool(step.get("timed"))
        pause = float(step.get("pause_s") or 0.0) if (self.pauses and timed) else 0.0
        self._wait(pause)
        function, args = step["function"], list(step["args"])
        normalized = ([to_checksum_address(args[0]), bool(args[1])] if function == "setOperator"
                      else client._normalize_args(function, args))  # noqa: SLF001 - mesma codificação do envio
        data = client._encode(function, normalized)  # noqa: SLF001
        if str(data).lower() != str(step["calldata"]).lower():
            raise LocalControlError(f"{op_id}: o cliente codifica calldata diferente do plano; nada é enviado")
        meta: dict[str, Any] = {"kind": kind, "role": str(step["sender"]), "timed": timed,
                                "user": user.get("user_id"), "user_label": user.get("user"),
                                "warmup": bool(user.get("warmup", False))}
        for key in ("step", "name", "expected_decision"):
            if key in step:
                meta[key] = step[key]
        sender = self._role(str(step["sender"]))
        t0 = time.time_ns()
        try:
            result = self._call(step, sender)
        except ContractRevert as exc:
            if exc.tx_hash is None:
                self.journal.append("ANOMALY", op_id, kind="reversao_no_envio", error=str(exc.error_name),
                                    user=user.get("user_id"))
                return "x4", None
            failed = SimpleNamespace(tx_hash=exc.tx_hash, submit_ms=None, latency_ms=None)
            self._record(op_id, function, failed, t0_wall_ns=t0, meta=meta, data=data, status=0,
                         revert_reason=exc.error_name, pause_s=pause)
            self.journal.append("ANOMALY", op_id, kind="x4_usuario_abandonado", error=str(exc.error_name),
                                user=user.get("user_id"))
            return "x4", None
        decision = result.accepted if function == "logVerification" else None
        if function == "registerTemplate":
            self.run.registered.append(str(user.get("user_id")))
        self._record(op_id, function, result, t0_wall_ns=t0, meta=meta, data=data, decision=decision, pause_s=pause)
        expected = step.get("expected_decision")
        if expected is not None and decision is not None and bool(decision) != bool(expected):
            self.journal.append("ANOMALY", op_id, kind="decisao_divergente", expected=bool(expected), got=bool(decision))
        return "ok", decision

    def run_sessions(self) -> None:
        from irisauth.chain.journal import load_network_entries
        from irisauth.testnet.finalize import write_json_atomic
        from irisauth.testnet.ops import StopRequested
        from irisauth.testnet.session import SessionStopped, rule_vector

        run = self.run
        by_index = {int(s["index"]): s for s in run.plan["sessions"]}
        self.stop.install()
        try:
            for index, n_users in run.sessions:
                if run.limited:
                    break
                session = by_index[index]
                sid = _session_id(run, str(session["id"]))
                self._open(sid, kind="sessao", index=index, stage=None, session_kind=session.get("kind"),
                           users_planned=n_users)
                users: list[dict[str, Any]] = []
                reads = 0
                rule = None
                mismatches = 0
                reason = "fim"
                try:
                    warm = list(session.get("warmup", []))
                    timed_users = list(session.get("users", []))[:n_users]
                    for position, user in enumerate([*warm, *timed_users]):
                        if position == len(warm) and warm and not run.limited:
                            entries = load_network_entries(run.directory)
                            vector = rule_vector(entries, sid)
                            previous = [e for e in entries if e.get("event") == "RULE_CHECK" and e.get("session") != sid]
                            previous.sort(key=lambda e: e.get("wall_ns", 0))
                            last = previous[-1] if previous else None
                            outcome = ("primeira" if last is None else
                                       "igual" if [list(v) for v in last.get("vector") or []] == vector else "mudou")
                            rule = {"outcome": outcome, "vector": vector,
                                    "previous_session": None if last is None else last.get("session")}
                            self.journal.append("RULE_CHECK", None, **rule)
                        if run.budget_left() == 0:
                            run.limited = True
                            break
                        kind = "aquecimento" if position < len(warm) else "sessao"
                        status, count, decisions = "completo", 0, []
                        for step in user["steps"]:
                            if run.budget_left() == 0:
                                status, run.limited = "limite", True
                                break
                            outcome, decision = self.run_step(step, kind=kind, user=user)
                            run.transactions += 1
                            count += 1
                            if decision is not None:
                                decisions.append(decision)
                                if step.get("expected_decision") is not None and decision != step["expected_decision"]:
                                    mismatches += 1
                            if outcome == "x4":
                                status = "abandonado_x4"
                                break
                        users.append({"user": user.get("user"), "status": status, "steps": count, "decisions": decisions})
                        run.out(f"  {user.get('user')}: {status} ({count}/{len(user['steps'])} passos)")
                    pool = _read_pool(run)
                    wanted = run.options.reads if run.options.reads is not None else int(run.cfg.campaign.read_samples)
                    for k, user_id in enumerate(list(dict.fromkeys(pool))[:wanted], start=1):
                        self._check_stop()
                        block = _hex_int(self.client._rpc("eth_blockNumber", []))  # noqa: SLF001 - fora da medição
                        started = time.perf_counter()
                        record = self.client.get_record(user_id)
                        ms = (time.perf_counter() - started) * 1000.0
                        self.journal.append("READ", f"{sid}:leitura:{k:02d}", ms=round(ms, 3), function="getRecord",
                                            user=user_id, block_number=block, record_status=record.status,
                                            version=int(record.version))
                        reads += 1
                    reason = "limite" if run.limited else "fim"
                except (StopRequested, SessionStopped):
                    reason = "parada"
                    raise
                except BaseException:
                    reason = "erro"
                    raise
                finally:
                    end = {"reason": reason, "degraded": False, "sync_mode": self.journal.sync_mode,
                           "users": len(users), "users_completed": sum(1 for u in users if u["status"] == "completo"),
                           "decision_mismatches": mismatches, "reads": reads, "stop_source": self.stop.requested,
                           "load_1m_end": _load_1m()}
                    self.journal.append("SESSION_END", None, **end)
                    summary = {"session": sid, "network": "local", "chain_id": LOCAL_CHAIN_ID, "command": COMMAND,
                               "kind": "sessao", "reason": reason, "degraded": False, "users": users,
                               "decision_mismatches": mismatches, "reads": reads, "rule_check": rule,
                               "finished_at": _utc_now()}
                    write_json_atomic(self.journal.directory / "sessao.json", summary)
                    run.summaries.append(summary)
        finally:
            self.stop.restore()
            if self.journal is not None:
                self.journal.close()
                self.journal = None


def _run_unlocked(run: _Run, node: Any) -> None:
    from irisauth.testnet.ops import load_pinned_artifact

    artifact, path, digest = load_pinned_artifact(run.cfg)
    arm = _UnlockedArm(run, artifact, digest, path.name)
    arm.deploy()
    if run.arm.mining == "interval":
        node.set_automine(False)
        node.set_interval_mining(int(run.arm.block_time_ms))
    arm.run_sessions()


# ---------------------------------------------------------------------------- entrada
def run_arm(cfg: Any, arm_name: str, *, chunk: int | None = None, options: LocalRunOptions | None = None) -> dict[str, Any]:
    """Uma rodada de um braço local (ver o docstring do módulo); devolve o conteúdo de ``rodada.json``."""
    from irisauth.chain.node import HardhatNode
    from irisauth.testnet.finalize import write_json_atomic
    from irisauth.testnet.ops import NetworkLock, load_pinned_artifact
    from irisauth.testnet.session import SessionDegraded

    options = options or LocalRunOptions()
    out = options.out
    cfg.require_code_id(COMMAND)  # na área do repositório, só com IRISAUTH_CODE_ID (cópia congelada); a de ensaio dispensa
    arm = cfg.local_control.arm(arm_name)
    sessions = arm_sessions(cfg, arm, chunk=chunk, users=options.users)
    degree0 = bool(cfg.local_control.degree0 and arm.name == REFERENCE_ARM and arm.signer == "signed"
                   and (chunk is None or int(chunk) == 0))
    _artifact, pinned_path, pinned_sha = load_pinned_artifact(cfg)  # recusa cedo sem artefato fixado
    base = arm_dir(cfg, arm.name)
    lock = NetworkLock(Path(cfg.path("wal")) / LOCAL_DIR / "lock.pid").acquire()
    try:
        run_id = next_run_id(base, chunk)
        directory = base / run_id
        directory.mkdir(parents=True, exist_ok=False)
        wallet = local_wallet(cfg)
        plan = local_plan(cfg, wallet, run_id=run_id, sessions=[i for i, _ in sessions], degree0=degree0)
        from irisauth.testnet.plan import PLAN_NAME

        plan_sha = _write_once(directory / PLAN_NAME, plan)
        run = _Run(cfg=cfg, arm=arm, run_id=run_id, chunk=chunk, directory=directory,
                   wal_dir=Path(cfg.path("wal")) / LOCAL_DIR / arm.name / run_id / "wal", plan=plan,
                   plan_sha256=plan_sha, sessions=sessions, degree0=degree0, options=options,
                   url=f"http://127.0.0.1:{int(cfg.local_control.port)}")
        record: dict[str, Any] = {
            "schema": RUN_SCHEMA, "arm": {"name": arm.name, "signer": arm.signer, "mining": arm.mining,
                                          "block_time_ms": arm.block_time_ms, "receipt_poll_ms": arm.receipt_poll_ms,
                                          "users": arm.users, "optional": arm.optional},
            "run": run_id, "chunk": chunk, "sessions": [{"index": i, "users": n} for i, n in sessions],
            "degree0": degree0, "pauses": _pauses(cfg, arm), "policy": arm_policy(cfg) if arm.signer == "signed" else None,
            "code_id": run.start_fields()["code_id"], "config_sha256": cfg.config_sha256(), "plan_sha256": plan_sha,
            "pinned_artifact": pinned_path.name, "pinned_artifact_sha256": pinned_sha,
            "limit_transactions": options.limit_transactions, "started_at": _utc_now(), "load_1m_start": _load_1m(),
            "status": "em_andamento",
        }
        write_json_atomic(directory / RUN_NAME, record)
        out(f"controle local {arm.name}, rodada {run_id}: {', '.join(f's{i:02d} ({n} usuários)' for i, n in sessions)}"
            f"{'; com o bloco do degrau 0' if degree0 else ''}; pasta {directory}")
        out(f"  para parar: arquivo STOP em {directory} (ou em {base}); SIGINT, SIGTERM e SIGHUP param limpo")
        status = "erro"
        error = None
        project = Path(cfg.root) / "blockchain"
        node = HardhatNode(port=int(cfg.local_control.port), mining="auto",
                           project_dir=project if (project / "node_modules").is_dir() else None)
        try:
            node.start()
            run.node_info = {"port": node.port, "client_version": node.client_version,
                             "startup_ms": round(node.startup_ms or 0.0, 1)}
            if arm.signer == "signed":
                _run_signed(run, node)
            else:
                _run_unlocked(run, node)
            status = "limite" if run.limited else "completa"
        except BaseException as exc:
            from irisauth.testnet.ops import StopRequested

            status = "parada" if isinstance(exc, StopRequested) else (
                "degradada" if isinstance(exc, SessionDegraded) else "erro")
            error = type(exc).__name__
            raise
        finally:
            node.stop()
            degraded = any(bool(s.get("degraded")) for s in run.summaries)
            record.update(status=status if not (degraded and status == "completa") else "degradada", error=error,
                          node=run.node_info, transactions_measured=run.transactions, finished_at=_utc_now(),
                          load_1m_end=_load_1m(), summaries=[
                              {k: s.get(k) for k in ("session", "kind", "reason", "degraded", "users", "probes",
                                                     "samples", "decision_mismatches", "reads", "rule_check")}
                              for s in run.summaries])
            write_json_atomic(directory / RUN_NAME, record)
        out(f"controle local {arm.name}, rodada {run_id}: {record['status']}; {len(run.summaries)} diário(s) de medição")
        return record
    finally:
        lock.release()


def command(args: Any) -> int:
    """Entrada do subcomando ``local-control --arm <braço> [--chunk K]`` (chamada pela linha de comando)."""
    cfg = args.cfg
    out = getattr(args, "out_fn", None) or print
    record = run_arm(cfg, args.arm, chunk=getattr(args, "chunk", None), options=LocalRunOptions(out=out))
    return 4 if record.get("status") == "degradada" else 0
