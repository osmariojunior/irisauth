"""Executor da campanha em testnet: usuário de fumaça, sondas negativas, variantes de gás, sessões, retomada.

Este módulo é a parte COM carteira da campanha (seção 2.2 do projeto). Todo envio passa pelo cliente
assinado (``SignedIrisRegistryClient``) dentro de ``client.intent(op_id=...)``, com o ``op_id`` do
plano: nenhum envio sai daqui por fora do cliente, e a premissa "mesmo cliente" vale para os 12
passos, as 15 variantes, as sondas e (em ``reconcile``) a retomada. Subcomandos (2.6):

- ``smoke`` (:func:`run_smoke`): usuário de fumaça (12 passos, com titular) e as duas sondas
  negativas (``NotAuthorized`` minerada, com limite de gás explícito); diário ``d0-fumaca``;
- ``gas-variants`` (:func:`run_gas_variants`): 15 variantes × amostras do plano; diário ``d0-variantes``;
- ``session --index N --start-at HH:MM`` (:func:`run_session`): pré-voo (com tolerância de 30 min às
  condições transitórias), espera pela hora marcada, aquecimento (detector de mudança de regra pelo
  gás líquido dos recibos), 25 usuários cronometrados em sequência (uma transação em voo; pausa
  sorteada em [0, 12 s) antes de cada envio), 30 leituras ``getRecord`` no bloco âncora, e o fim;
  ``--resume`` reabre o mesmo diário, reconcilia o que estava em voo e segue do ponto em que parou;
- ``reconcile [--execute]`` (:func:`reconcile`): retomada idempotente (6.9); sem ``--execute`` só
  relata (nada é gravado em ``results/`` nem enviado);
- ``unstick [--burn-open]`` (:func:`unstick`): substitui a transação presa; ``--burn-open`` consome,
  com autotransferência de valor zero e o mesmo nonce, as entradas assinadas e nunca mineradas (B7).

**O que vai para o diário além do que o remetente grava.** Na linha ``SIGNED`` (por ``meta``):
``kind``, ``role`` (papel simbólico do plano), ``step``, ``name``, ``user``, ``warmup``,
``expected_decision`` e, nas variantes, ``variant``, ``sample`` e ``position``. Na primeira ``SENT``:
``pause_s``, ``phase_s`` (fase de ``t0`` no slot, com o relógio corrigido pelo SNTP), ``load_1m`` e
``heartbeat_ms`` (batimento sem E/S durante a pausa), pelo gancho ``sent_fields`` do remetente. No
``RECEIPT``: ``decision`` (do evento, também na retomada), ``clock_jump_ms`` (salto parede − monotônico
durante a espera) e ``suspended``; o remetente grava ``clock_offset_ms`` (o desvio SNTP do executor,
instalado por ``set_clock_offset``) quando ``chain_delta_ms``, ``d_obs_ms`` e ``k_slot`` já estão corrigidos. Eventos de sessão:
``SESSION_START`` (índice, estágio, ``start_at``, ``start_delay_s``, pontos, regras,
``code_keccak256``, ``receipt_poll_ms``, hashes do protocolo e do adendo), ``PREFLIGHT`` (com
``finality_gap_blocks``, ``missed_slot_baseline`` e ``load_1m``), ``CLOCK`` (âncora e SNTP),
``RULE_CHECK`` (vetor de gás líquido do aquecimento), ``READ``, ``ANOMALY``, ``STOP`` e
``SESSION_END`` (``degraded``, ``sync_mode``). A sessão grava ainda ``preflight.json`` e ``sessao.json``.

**Parada limpa.** O arquivo ``<results>/<rede>/STOP`` é conferido antes de cada transação e durante
as pausas; os sinais ``SIGINT``, ``SIGTERM`` e ``SIGHUP`` têm tratadores EXPLÍCITOS com o mesmo efeito
(um processo lançado com ``&`` por shell não interativo herda ``SIGINT`` ignorado, e ``nohup`` deixa
``SIGHUP`` ignorado). A transação em voo termina, ``STOP`` e ``SESSION_END`` são gravados e o código
de saída é 4. ``SIGKILL`` e queda da máquina caem na retomada.

**Retomada (6.9).** Antes do primeiro envio de toda execução, as operações em aberto desta carteira
passam por ``SignedSender.reconcile`` com o oráculo na cadeia (``templateHashUsed`` para cadastro e
reemissão, ``getRecord`` revogado na versão esperada para revogação, ``isOperator`` para
``setOperator``); depois, passo já com recibo é pulado e, na retomada, passo nunca assinado com
oráculo positivo é anomalia: o usuário inteiro é pulado (o oráculo sozinho não reconstrói a posição
no ciclo). Reversão minerada fora das sondas é X4: o usuário é abandonado e os passos restantes
ficam como não executados.

Códigos de saída: 0; 2 recusa (pré-voo, largada fora da janela, sonda que não reverteu, anomalia de
retomada); 4 parada (``STOP``, sinal) ou sessão degradada (censura depois da substituição, usuários
pulados por anomalia); 75 falha temporária de RPC (repetir com ``--resume``).

Exemplo (nó local, contas públicas do Hardhat):
    from irisauth.testnet.ops import open_context
    from irisauth.testnet.session import RunOptions, run_smoke, run_session
    with open_context(cfg, "local", execute=True, wallet=dev, network_dir=braco, plan=plano, local_url=url) as ctx:
        run_smoke(ctx)
        run_session(ctx, 0, options=RunOptions(pauses=False))
"""
from __future__ import annotations

import os
import signal
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, ClassVar, Final, Iterable, Mapping, Sequence

from eth_utils import to_checksum_address

from irisauth.chain.client import ContractRevert, TransactionTimeout
from irisauth.chain.journal import JOURNAL_NAME, SESSIONS_DIR, Journal, load_network_entries
from irisauth.chain.networks import (
    LOCAL_CHAIN_ID,
    ContractStateMismatch,
    SafetyRefusal,
    redact_url,
    rule_fingerprint,
    rules_name,
)
from irisauth.chain.sender import OutOfGas
from irisauth.chain.signed_client import SignedIrisRegistryClient
from irisauth.testnet.finalize import write_json_atomic
from irisauth.testnet.ops import OpsRefusal, StopRequested
from irisauth.testnet.timing import (
    DEFAULT_SNTP_SERVERS,
    ClockAnchor,
    SntpMonitor,
    SystemClock,
    clock_jump_ms,
    heartbeat,
    slot_phase_s,
    start_decision,
)

__all__ = [
    "SESSION_SIGNALS",
    "Executor",
    "ProbeFailed",
    "RunOptions",
    "SessionDegraded",
    "SessionRefusal",
    "SessionStopped",
    "StartWindowMissed",
    "StepOutcome",
    "StopControl",
    "command",
    "plan_step_index",
    "reconcile",
    "role_address",
    "rule_vector",
    "run_gas_variants",
    "run_session",
    "run_smoke",
    "step_oracle",
    "unstick",
]

#: Sinais com tratador explícito no executor (2.6): o mesmo efeito do arquivo ``STOP``.
SESSION_SIGNALS: Final[tuple[str, ...]] = ("SIGINT", "SIGTERM", "SIGHUP")
#: Sessões do degrau 0 (diários próprios).
SMOKE_SESSION: Final[str] = "d0-fumaca"
VARIANTS_SESSION: Final[str] = "d0-variantes"
#: Diários das operações avulsas de retomada e desbloqueio. O prefixo ``x-`` os põe DEPOIS das sessões
#: na ordem de caminho em que ``load_network_entries`` junta os diários: o recibo que a retomada grava
#: para uma operação assinada em ``sNN`` tem de vir depois da linha ``SIGNED`` dela (o razão de gastos
#: recusa recibo antes da reserva).
RECONCILE_PREFIX: Final[str] = "x-retomada-"
UNSTICK_PREFIX: Final[str] = "x-desbloqueio-"
#: Pedaço máximo de uma espera (pausa, largada) entre duas conferências de ``STOP`` e de sinal.
_WAIT_CHUNK_S: Final[float] = 0.25


# ---------------------------------------------------------------------------- erros
class SessionRefusal(SafetyRefusal):
    """Recusa do executor antes de assinar (sessão já iniciada, plano sem a sessão...). Código 2."""


class StartWindowMissed(SessionRefusal):
    """``--start-at`` fora da janela (mais de 30 min antes, ou além da tolerância depois). Código 2."""


class ProbeFailed(ContractStateMismatch):
    """Sonda negativa com desfecho diferente de ``NotAuthorized`` minerada (o contrato aceitou?). Código 2."""


class SessionStopped(StopRequested):
    """Parada limpa por ``STOP`` ou sinal: a transação em voo terminou; ``SESSION_END`` gravado. Código 4."""


class SessionDegraded(RuntimeError):
    """A sessão terminou degradada (censura depois da substituição, usuários pulados). Código 4."""

    exit_code: ClassVar[int] = 4


# ---------------------------------------------------------------------------- opções
@dataclass
class RunOptions:
    """Opções do executor (os padrões são os da campanha em rede pública).

    Attributes:
        pauses: dorme a pausa sorteada do plano antes de cada envio cronometrado (5.6).
        heartbeat: mede o batimento (até 100 ms) dentro da pausa.
        receipt_poll_ms: sondagem do recibo (padrão: ``timing.receipt_poll_ms``; 20 ms no nó local).
        sntp_servers: servidores SNTP (padrão: ``DEFAULT_SNTP_SERVERS`` em rede pública; nenhum no nó local).
        max_load: carga de 1 min acima da qual o pré-voo adia (padrão: 4,0 em rede pública; sem limite no local).
        preflight_tolerance_s: repetição das conferências transitórias (padrão: ``start_tolerance_min``).
        reads: leituras ``getRecord`` no fim da sessão (padrão: ``campaign.read_samples``).
        clock: relógio das esperas (testes: ``ManualClock``); as medidas de latência são do remetente.
        install_signals: instala os tratadores de ``SIGINT``, ``SIGTERM`` e ``SIGHUP``.
        receipt_timeout_s: espera pelo recibo (padrão: ``timing.receipt_timeout_s``; 60 s no nó local).
    """

    pauses: bool = True
    heartbeat: bool = True
    receipt_poll_ms: float | None = None
    sntp_servers: Sequence[str] | None = None
    max_load: float | None | str = "auto"
    preflight_tolerance_s: float | None = None
    reads: int | None = None
    clock: Any = field(default_factory=SystemClock)
    install_signals: bool = True
    receipt_timeout_s: float | None = None
    sntp_query: Callable[..., dict] | None = None


@dataclass
class StepOutcome:
    """Desfecho de um passo: ``ok``, ``feito`` (recibo já no diário), ``sonda_ok``, ``x4``, ``anomalia`` ou ``abandonada``."""

    op_id: str
    status: str
    decision: bool | None = None
    error: str | None = None
    result: Any = None


# ---------------------------------------------------------------------------- parada: STOP e sinais
class StopControl:
    """Arquivo ``STOP`` e tratadores explícitos de ``SIGINT``, ``SIGTERM`` e ``SIGHUP`` (só marcam o pedido)."""

    def __init__(self, ctx: Any, *, install: bool = True) -> None:
        self.ctx = ctx
        self.enabled = bool(install)
        self.requested: str | None = None
        self._previous: dict[int, Any] = {}

    def install(self) -> None:
        if not self.enabled or threading.current_thread() is not threading.main_thread():
            return
        for name in SESSION_SIGNALS:
            number = getattr(signal, name, None)
            if number is None:
                continue
            self._previous[number] = signal.signal(number, self._handler)

    def _handler(self, signum: int, _frame: Any) -> None:
        if self.requested is None:
            self.requested = signal.Signals(signum).name

    def restore(self) -> None:
        for number, previous in self._previous.items():
            try:
                signal.signal(number, previous if previous is not None else signal.SIG_DFL)
            except (ValueError, TypeError, OSError):
                pass
        self._previous.clear()

    def check(self, journal: Any) -> None:
        """Antes de cada transação e durante as esperas: sinal ou arquivo ``STOP`` param (código 4)."""
        if self.requested is not None:
            journal.append("STOP", None, source=f"sinal:{self.requested}")
            raise SessionStopped(f"sinal {self.requested}: parada antes da próxima transação")
        try:
            self.ctx.check_stop(journal)
        except StopRequested as exc:
            raise SessionStopped(str(exc)) from None


# ---------------------------------------------------------------------------- papéis, oráculo e vetor de regra
def role_address(ctx: Any, role: str) -> str:
    """Endereço de um papel simbólico do plano (``owner``, ``operatorN``, ``holderN``) na carteira em uso."""
    wallet = ctx.wallet
    if role == "owner":
        return wallet.owner
    if role.startswith("operator"):
        return wallet.operators[int(role[len("operator"):]) - 1]
    if role.startswith("holder"):
        return wallet.holders[int(role[len("holder"):]) - 1]
    raise SessionRefusal(f"papel desconhecido no plano: {role!r}")


def plan_step_index(plan: Mapping[str, Any] | None) -> dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]:
    """``op_id`` -> (passo, passos do mesmo bloco: usuário ou amostra de variantes) para o oráculo."""
    index: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    if not plan:
        return index
    d0 = plan.get("degree0") or {}
    groups: list[list[dict[str, Any]]] = []
    if d0.get("smoke"):
        groups.append(list(d0["smoke"]["steps"]))
    groups.extend([[probe] for probe in d0.get("negative_probes", [])])
    groups.extend(list(sample["steps"]) for sample in d0.get("gas_variants", []))
    for session in plan.get("sessions", []):
        for user in (*session.get("warmup", []), *session.get("users", [])):
            groups.append(list(user["steps"]))
    for group in groups:
        for step in group:
            index[str(step["op_id"])] = (step, group)
    return index


def step_oracle(client: Any, step: Mapping[str, Any], siblings: Sequence[Mapping[str, Any]] = (),
                *, done: Callable[[str], bool] | None = None) -> bool | None:
    """Oráculo na cadeia (6.9, item 4): ``True`` se o efeito do passo já está aplicado; ``None`` se não há oráculo.

    Cadastro e reemissão: ``templateHashUsed(h)`` (o hash é exclusivo da operação). Revogação:
    ``getRecord(u)`` revogado na versão que o plano espera (cadastros e reemissões do mesmo usuário
    antes do passo). ``setOperator``: autorizar está aplicado se ``isOperator(alvo)``; desautorizar,
    se a autorização anterior já tem recibo (``done``) e o alvo não é mais operadora.
    ``logVerification`` não tem estado: vale só o par (remetente, nonce).
    """
    function = step.get("function")
    args = list(step.get("args") or [])
    if function in ("registerTemplate", "reissueTemplate"):
        return bool(client.template_hash_used(args[1]))
    if function == "revokeTemplate":
        user = str(args[0]).lower()
        version = 0
        for other in siblings:
            if other is step or other.get("op_id") == step.get("op_id"):
                break
            if other.get("function") in ("registerTemplate", "reissueTemplate") and str(other["args"][0]).lower() == user:
                version += 1
        record = client.get_record(args[0])
        return record.status == "Revoked" and int(record.version) == max(1, version)
    if function == "setOperator":
        target, enabled = args[0], bool(args[1])
        current = bool(client.is_operator(target))
        if enabled:
            return current
        before = [o for o in siblings if o.get("function") == "setOperator" and bool(o["args"][1])
                  and str(o["args"][0]).lower() == str(target).lower()]
        authorized_done = bool(before) and done is not None and all(done(str(o["op_id"])) for o in before)
        return authorized_done and not current
    return None


def rule_vector(entries: Iterable[Mapping[str, Any]], session_id: str) -> list[list[Any]]:
    """Vetor de gás líquido do aquecimento de uma sessão: ``[[passo, papel, gás líquido], ...]`` ordenado.

    Gás líquido = ``gasUsed − (4·z + 16·nz)`` com os bytes de calldata da linha ``SIGNED``; só recibos
    com ``status 1`` de passos ``warmup``.
    """
    signed: dict[str, Mapping[str, Any]] = {}
    vector = []
    items = [e for e in entries if e.get("session") == session_id]
    for entry in items:
        if entry.get("event") == "SIGNED" and entry.get("warmup") is True:
            signed[str(entry["op_id"])] = entry
    for entry in items:
        if entry.get("event") != "RECEIPT" or entry.get("status") != 1:
            continue
        line = signed.get(str(entry["op_id"]))
        if line is None or line.get("calldata_bytes") is None:
            continue
        zeros = int(line.get("calldata_zero_bytes") or 0)
        nonzeros = int(line["calldata_bytes"]) - zeros
        vector.append([line.get("step"), line.get("role"), int(entry["gas_used"]) - (4 * zeros + 16 * nonzeros)])
    return sorted(vector, key=lambda item: (int(item[0] or 0), str(item[1])))


def _previous_rule_check(entries: Iterable[Mapping[str, Any]], session_id: str) -> Mapping[str, Any] | None:
    found = None
    for entry in sorted((e for e in entries if e.get("event") == "RULE_CHECK" and e.get("session") != session_id),
                        key=lambda e: e.get("wall_ns", 0)):
        found = entry
    return found


# ---------------------------------------------------------------------------- cliente da campanha
class _CampaignClient(SignedIrisRegistryClient):
    """Cliente assinado com os campos de medição da campanha (``SENT`` e ``RECEIPT``); nada muda no envio."""

    def __init__(self, *args: Any, executor: "Executor | None" = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._executor = executor
        self.sent_extra: dict[str, Any] | None = None
        self.last_annotation: dict[str, Any] = {}

    def _sent_fields(self, prepared: Any) -> Callable[[Any], dict[str, Any]] | None:  # type: ignore[override]
        """Campos da primeira ``SENT`` pelo gancho do remetente: ``pause_s``, ``load_1m``, ``heartbeat_ms`` e ``phase_s``.

        ``phase_s`` é a fase de ``t0`` no slot com o relógio corrigido pelo desvio SNTP do executor
        (o mesmo desvio que o remetente usa em ``Δ_cadeia``, ``d_obs`` e ``k_slot``).
        """
        if self.sent_extra is None:
            return None
        extra = dict(self.sent_extra)
        executor = self._executor

        def fields(attempt: Any) -> dict[str, Any]:
            out = dict(extra)
            if executor is not None and getattr(attempt, "t0_wall_ns", None) is not None:
                out["phase_s"] = round(slot_phase_s(int(attempt.t0_wall_ns), offset_ms=executor.offset_ms,
                                                    slot_seconds=executor.slot_seconds), 4)
            return out

        return fields

    def _annotate(self, receipt: Mapping[str, Any], pending: Any) -> dict[str, Any]:  # type: ignore[override]
        out = dict(super()._annotate(receipt, pending) or {})
        attempt = pending.first_attempt
        if attempt is not None:
            # mesmo par de relógios do remetente (reais): parede − monotônico desde t0
            jump = clock_jump_ms(attempt.t0_wall_ns, attempt.t0_mono_ns, SystemClock())
            out["clock_jump_ms"] = round(jump, 3)
            executor = self._executor
            if executor is not None and abs(jump) > executor.suspend_ms:
                out["suspended"] = True
        self.last_annotation = out
        return out


# ---------------------------------------------------------------------------- executor
class Executor:
    """Executor de um bloco de passos do plano em UM diário (ver o docstring do módulo).

    Uso: ``begin`` (diário, ``SESSION_START``, pré-voo, remetente, cliente e retomada), depois
    ``run_user``/``run_step`` e ``run_reads``, e ``finish`` (``SESSION_END`` e ``sessao.json``).
    :func:`run_smoke`, :func:`run_gas_variants` e :func:`run_session` são as composições da campanha;
    os controles locais (U10) usam a mesma classe.
    """

    def __init__(self, ctx: Any, session_id: str, *, command: str, kind: str, options: RunOptions | None = None,
                 resume: bool | None = None) -> None:
        if not getattr(ctx, "execute", False):
            raise SessionRefusal(f"{command} envia transações: exige --execute (o ensaio é dry-run)")
        self.ctx = ctx
        self.session_id = session_id
        self.command = command
        self.kind = kind
        self.options = options or RunOptions()
        self.clock = self.options.clock
        self.local = ctx.chain_id == LOCAL_CHAIN_ID
        self.slot_seconds = float(ctx.network.slot_seconds)
        self.suspend_ms = float(ctx.cfg.exclusions.get("X7_gap_exclude_s", 12.0)) * 1000.0
        directory = Path(ctx.network_dir) / SESSIONS_DIR / session_id
        self.existed = (directory / JOURNAL_NAME).is_file()
        self.resume = self.existed if resume is None else bool(resume)
        servers = self.options.sntp_servers
        if servers is None:
            servers = () if self.local else DEFAULT_SNTP_SERVERS
        kwargs = {"query": self.options.sntp_query} if self.options.sntp_query is not None else {}
        self.sntp = SntpMonitor(servers, clock=self.clock, **kwargs)
        self.stop = StopControl(ctx, install=self.options.install_signals)
        self.journal: Journal | None = None
        self.sender: Any = None
        self.client: _CampaignClient | None = None
        self.anchor: ClockAnchor | None = None
        self.marks: set[str] = set()
        self.users: list[dict[str, Any]] = []
        self.anomalies: list[dict[str, Any]] = []
        self.decision_mismatches: list[str] = []
        self.reads: list[dict[str, Any]] = []
        self.rule_check: dict[str, Any] | None = None
        self.preflight: Any = None
        self.degraded = False
        self.start_fields: dict[str, Any] = {}

    # ------------------------------------------------------------------ propriedades
    @property
    def offset_ms(self) -> float:
        """Desvio SNTP vigente (ms, somado ao relógio local); 0 antes da primeira medida bem-sucedida."""
        return self.sntp.offset_ms

    def clock_offset_for_sender(self) -> float | None:
        """Gancho de ``SignedSender.set_clock_offset``: o desvio SNTP conhecido, ou ``None`` sem medida.

        Com ``None`` (nó local, SNTP indisponível desde o início) o ``RECEIPT`` não traz
        ``clock_offset_ms`` e ``Δ_cadeia``, ``d_obs`` e ``k_slot`` ficam no relógio local, como ``phase_s``
        (que usa desvio 0 nesse caso).
        """
        return float(self.sntp.offset_ms) if self.sntp.known else None

    def _out(self, text: str) -> None:
        self.ctx.out(text)

    def _check_stop(self) -> None:
        self.stop.check(self.journal)

    def _wait(self, seconds: float) -> None:
        """Espera interrompível: confere ``STOP`` e sinal a cada pedaço."""
        remaining = max(0.0, float(seconds))
        while remaining > 0:
            chunk = min(_WAIT_CHUNK_S, remaining)
            self.clock.sleep(chunk)
            remaining -= chunk
            self._check_stop()

    # ------------------------------------------------------------------ início
    def begin(self, *, preflight: bool = True, accept_rule_change: bool = False, **start_fields: Any) -> "Executor":
        """Abre o diário, grava ``SESSION_START``, roda o pré-voo e monta remetente e cliente; retoma o que estava em voo."""
        ctx = self.ctx
        from irisauth.testnet.plan import check_wallet_matches

        if ctx.plan is None:
            raise SessionRefusal(f"plano ausente em {ctx.network_dir}: rode `plan` antes")
        check_wallet_matches(ctx.plan, ctx.wallet)
        if ctx.deployment is None or not ctx.deployment.get("address"):
            raise OpsRefusal(f"{self.command}: sem registro de implantação; rode `deploy` antes")
        if ctx.artifact is None:
            raise OpsRefusal("sem artefato fixado em paths.pinned: rode `pin-artifact` antes")
        self.journal = ctx.open_journal(self.session_id)
        self.stop.install()
        try:
            self._start(start_fields, preflight=preflight, accept_rule_change=accept_rule_change)
        except BaseException as exc:
            self._end_on_error(exc)
            raise
        return self

    def _start(self, start_fields: Mapping[str, Any], *, preflight: bool, accept_rule_change: bool) -> None:
        ctx, journal = self.ctx, self.journal
        self.anchor = ClockAnchor(self.clock)
        head = ctx.guard.call("eth_getBlockByNumber", ["latest", False]) or {}
        fingerprint = rule_fingerprint(head)
        poll = self.options.receipt_poll_ms
        if poll is None:
            poll = 20.0 if self.local else float(ctx.network.timing.receipt_poll_ms)
        self.receipt_poll_ms = float(poll)
        endpoints = {"send": redact_url(ctx.guard.endpoint_for("send").url).split("://", 1)[-1]}
        try:
            endpoints["witness"] = redact_url(ctx.guard.endpoint_for("witness").url).split("://", 1)[-1]
        except SafetyRefusal:
            endpoints["witness"] = None
        fields: dict[str, Any] = {
            "kind": self.kind, "rules": rules_name(fingerprint), "rule_fields": dict(fingerprint),
            "head_number": int(head["number"], 16) if isinstance(head.get("number"), str) else head.get("number"),
            "endpoints": endpoints, "code_keccak256": (ctx.deployment or {}).get("runtimeCodeKeccak256"),
            "contract": (ctx.deployment or {}).get("address"), "receipt_poll_ms": self.receipt_poll_ms,
            "resume": bool(self.existed), "sntp_servers": len(self.sntp.servers),
        }
        fields.update(start_fields)
        self.start_fields = dict(fields)
        ctx.session_start(journal, self.command, **fields)
        journal.append("CLOCK", None, source="ancora", anchor_wall_ns=self.anchor.wall_ns, anchor_mono_ns=self.anchor.mono_ns)
        self._check_stop()
        self._sntp_tick(force=True)
        if preflight:
            self._preflight(accept_rule_change=accept_rule_change)
        self.sender = ctx.build_sender(journal)
        self.sender.set_clock_offset(self.clock_offset_for_sender)  # antes da retomada: os reenvios também
        timeout = self.options.receipt_timeout_s
        if timeout is None:
            timeout = 60.0 if self.local else float(ctx.network.timing.receipt_timeout_s)
        self.receipt_timeout_s = float(timeout)
        self.client = _CampaignClient(
            self.sender.guard, self.sender, artifact=ctx.artifact, chain_id=ctx.chain_id,
            address=ctx.deployment["address"], receipt_timeout_s=self.receipt_timeout_s,
            receipt_poll_ms=self.receipt_poll_ms, executor=self,
        )
        self._reconcile_open()

    def _preflight(self, *, accept_rule_change: bool) -> None:
        from irisauth.testnet.preflight import MAX_LOAD_1MIN, PreflightFailed, PreflightTransient, run_preflight

        ctx = self.ctx
        max_load = self.options.max_load
        if max_load == "auto":
            max_load = None if self.local else MAX_LOAD_1MIN
        tolerance = self.options.preflight_tolerance_s
        if tolerance is None:
            tolerance = 0.0 if self.local else float(ctx.cfg.campaign.start_tolerance_min) * 60.0
        report = run_preflight(ctx, open_ops="report", tolerance_s=tolerance, max_load=max_load, reason=self.command,
                               sleep=self.clock.sleep)
        self.preflight = report
        for line in report.summary_lines():
            self._out(line)
        failures = report.failures()
        gap = (report.check("atraso_finalidade").detail.get("gap") if report.check("atraso_finalidade") else None)
        slots = report.check("slots")
        load = report.check("carga")
        checks: dict[str, Any] = {c.name: c.ok for c in report.checks}
        checks.update(finality_gap_blocks=gap, missed_slot_baseline=(slots.detail.get("rate") if slots else None),
                      load_1m=(load.detail.get("load_1") if load else None))
        accepted = bool(failures) and accept_rule_change and {c.name for c in failures} == {"regras"}
        self.journal.append("PREFLIGHT", None, ok=report.ok or accepted, attempts=report.attempts, checks=checks,
                            refused=[item["reasons"] for item in report.refused_attempts],
                            failures=[f"{c.name}: {c.message}"[:300] for c in failures],
                            rule_change_accepted=accepted)
        directory = self.journal.directory
        target = directory / "preflight.json"
        n = 1
        while target.exists():
            n += 1
            target = directory / f"preflight.{n}.json"
        write_json_atomic(target, report.to_dict())
        if accepted:
            self.journal.append("NOTE", None, text="mudança de regra aceita com --accept-rule-change: estrato novo")
            self.marks.add("regra_aceita")
            return
        if failures:
            text = "; ".join(f"{c.name}: {c.message}" for c in failures)
            if "regras" in {c.name for c in failures}:
                text += " (a sessão só começa com --accept-rule-change)"
            if all(c.transient for c in failures):
                raise PreflightTransient(f"pré-voo adiado além da tolerância: {text}", report)
            raise PreflightFailed(f"pré-voo recusado: {text}", report)

    # ------------------------------------------------------------------ retomada
    def _done(self, op_id: str) -> bool:
        record = self.journal.index.op(op_id)
        return bool(record and record.get("close_event") == "RECEIPT" and record.get("status") == 1)

    def oracle_for_record(self, record: Mapping[str, Any]) -> bool | None:
        """Oráculo de uma operação em aberto do diário (para ``SignedSender.reconcile``)."""
        found = plan_step_index(self.ctx.plan).get(str(record.get("op_id")))
        if found is None:
            return None
        step, siblings = found
        return step_oracle(self.client, step, siblings, done=self._done)

    def _reconcile_open(self) -> None:
        report = self.sender.reconcile(execute=False, oracle=self.oracle_for_record)
        if not report["actions"] and not report["anomalies"]:
            return
        for action in report["actions"]:
            self._out(f"  retomada: {action['op_id']} -> {action['action']}")
        for anomaly in report["anomalies"]:
            self._out(f"  retomada: ANOMALIA {anomaly['op_id']} ({anomaly['kind']})")
        annotate = self.client._annotate  # noqa: SLF001 - decision e revert_reason também no RECEIPT da retomada
        done = self.sender.reconcile(execute=True, oracle=self.oracle_for_record, annotate=annotate)
        for op_id, pending in done["pending"].items():
            result, _ = self.sender.wait(pending, timeout_s=self.receipt_timeout_s, poll_ms=self.receipt_poll_ms,
                                         annotate=annotate)
            self._out(f"  retomada: {op_id} incluída no bloco {result.block_number} (status {result.status})")

    # ------------------------------------------------------------------ relógios
    def _sntp_tick(self, *, force: bool = False) -> None:
        if not self.sntp.enabled:
            if force:
                self.journal.append("CLOCK", None, source="sntp", available=False, reason="sem servidores (nó local)")
            return
        if not (force or self.sntp.due()):
            return
        result = self.sntp.measure()
        self.journal.append("CLOCK", None, source="sntp", available=result["available"], offset_ms=result["offset_ms"],
                            servers=result["servers"], answered=result["answered"], errors=result["errors"],
                            jump_ms=round(self.anchor.jump_ms(), 3) if self.anchor else None)
        if not result["available"]:
            self.marks.add("sntp_indisponivel")

    def _pause(self, seconds: float) -> float | None:
        """Pausa sorteada do plano; o batimento (até 100 ms) é medido dentro dela."""
        if seconds <= 0:
            return None
        beat = None
        spent = 0.0
        if self.options.heartbeat:
            spent = min(0.1, seconds)
            beat = round(heartbeat(self.clock, duration_s=spent), 3)
            self._check_stop()
        self._wait(seconds - spent)
        return beat

    # ------------------------------------------------------------------ passos
    def _calldata_matches(self, step: Mapping[str, Any]) -> None:
        function, args = step["function"], list(step["args"])
        client = self.client
        if function == "setOperator":
            normalized = [to_checksum_address(args[0]), bool(args[1])]
        else:
            normalized = client._normalize_args(function, args)  # noqa: SLF001 - mesma codificação do envio
        encoded = client._encode(function, normalized)  # noqa: SLF001
        if str(encoded).lower() != str(step["calldata"]).lower():
            raise SessionRefusal(f"{step['op_id']}: o cliente codifica calldata diferente do plano; nada é enviado")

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
                raise SessionRefusal(f"{step['op_id']}: setOperator só pela dona")
            return client.set_operator(args[0], bool(args[1]))
        raise SessionRefusal(f"{step['op_id']}: função {function!r} fora do executor")

    def run_step(self, step: Mapping[str, Any], *, kind: str, user: Mapping[str, Any] | None = None,
                 sample: int | None = None, siblings: Sequence[Mapping[str, Any]] = ()) -> StepOutcome:
        """Um passo do plano dentro de ``client.intent`` (ver o docstring do módulo)."""
        journal, op_id = self.journal, str(step["op_id"])
        expect = step.get("expect_revert")
        record = journal.index.op(op_id)
        if record and record.get("tx_hashes"):
            if record.get("close_event") == "RECEIPT":
                if record.get("status") == 1:
                    return StepOutcome(op_id, "feito")
                return StepOutcome(op_id, "sonda_ok" if expect else "x4")
            return StepOutcome(op_id, "abandonada", error=str(record.get("close_event") or "em aberto"))
        if self.resume and step["function"] != "logVerification":
            applied = step_oracle(self.client, step, siblings, done=self._done)
            if applied:
                journal.append("ANOMALY", op_id, kind="oraculo_positivo_sem_diario",
                               user=(user or {}).get("user_id"))
                self.anomalies.append({"op_id": op_id, "kind": "oraculo_positivo_sem_diario"})
                return StepOutcome(op_id, "anomalia", error="oraculo_positivo_sem_diario")
        self._check_stop()
        timed = bool(step.get("timed"))
        pause = float(step.get("pause_s") or 0.0) if (self.options.pauses and timed) else 0.0
        beat = self._pause(pause)
        self._sntp_tick()
        self._check_stop()
        self._calldata_matches(step)
        sender = role_address(self.ctx, str(step["sender"]))
        meta: dict[str, Any] = {"kind": kind, "role": str(step["sender"])}
        for key in ("step", "name", "variant", "position", "expected_decision"):
            if key in step:
                meta[key] = step[key]
        if user is not None:
            meta.update(user=user.get("user_id"), user_label=user.get("user"), warmup=bool(user.get("warmup", False)))
        else:
            meta["warmup"] = False
        if sample is not None:
            meta["sample"] = sample
        if expect:
            meta["probe"] = step.get("name")
        try:
            load = round(os.getloadavg()[0], 3)
        except OSError:
            load = None
        extra: dict[str, Any] = {"pause_s": pause, "load_1m": load}
        if beat is not None:
            extra["heartbeat_ms"] = beat
        client = self.client
        client.sent_extra = extra
        client.last_annotation = {}
        try:
            with client.intent(op_id=op_id, timed=timed, expect_revert=expect,
                               gas_limit=step.get("gas_limit") if expect else None, meta=meta):
                result = self._call(step, sender)
        except OutOfGas:
            raise
        except ContractRevert as exc:
            if exc.tx_hash is None:
                raise  # reversão na estimativa: nada foi assinado; parar (6.8)
            if expect:
                if exc.error_name == expect:
                    return StepOutcome(op_id, "sonda_ok", error=exc.error_name)
                raise ProbeFailed(f"sonda {op_id} reverteu com {exc.error_name!r}, e o plano espera {expect!r}") from None
            journal.append("ANOMALY", op_id, kind="x4_usuario_abandonado", error=str(exc.error_name),
                           user=(user or {}).get("user_id"))
            self.anomalies.append({"op_id": op_id, "kind": "x4", "error": exc.error_name})
            return StepOutcome(op_id, "x4", error=exc.error_name)
        finally:
            client.sent_extra = None
        if expect:
            raise ProbeFailed(f"sonda {op_id} foi aceita pelo contrato (esperado {expect}): parada")
        decision = None
        if step["function"] == "logVerification":
            decision = client.last_annotation.get("decision")
            if decision is None:
                decision = getattr(result, "accepted", None)
            expected = step.get("expected_decision")
            if expected is not None and decision is not None and bool(decision) != bool(expected):
                journal.append("ANOMALY", op_id, kind="decisao_divergente", expected=bool(expected), got=bool(decision))
                self.decision_mismatches.append(op_id)
        return StepOutcome(op_id, "ok", decision=decision, result=result)

    def run_user(self, user: Mapping[str, Any], *, kind: str) -> dict[str, Any]:
        """Os passos de um usuário, em sequência; X4, anomalia ou operação abandonada param o usuário."""
        steps = list(user["steps"])
        outcomes = []
        status = "completo"
        for step in steps:
            outcome = self.run_step(step, kind=kind, user=user, siblings=steps)
            outcomes.append(outcome)
            if outcome.status in ("x4", "anomalia", "abandonada"):
                status = {"x4": "abandonado_x4", "anomalia": "pulado_anomalia", "abandonada": "abandonado"}[outcome.status]
                break
        item = {"user": user.get("user"), "status": status, "steps": len(outcomes),
                "decisions": [o.decision for o in outcomes if o.decision is not None]}
        self.users.append(item)
        if status == "pulado_anomalia":
            self.degraded = True
        self._out(f"  {user.get('user')}: {status} ({len(outcomes)}/{len(steps)} passos)")
        return item

    def run_reads(self, user_ids: Sequence[str], *, count: int | None = None) -> list[dict[str, Any]]:
        """``eth_call getRecord`` no bloco âncora para usuários distintos (``L_read``, linhas ``READ``)."""
        wanted = int(count if count is not None else (self.options.reads if self.options.reads is not None
                                                      else self.ctx.cfg.campaign.read_samples))
        distinct = list(dict.fromkeys(str(u) for u in user_ids))[:wanted]
        client = self.client
        for k, user_id in enumerate(distinct, start=1):
            self._check_stop()
            tag = self.sender.read_block_tag()
            started = time.perf_counter()
            record = client.get_record(user_id)
            ms = (time.perf_counter() - started) * 1000.0
            block = int(tag, 16) if isinstance(tag, str) and tag.startswith("0x") else None
            self.journal.append("READ", f"{self.session_id}:leitura:{k:02d}", ms=round(ms, 3), function="getRecord",
                                user=user_id, block_number=block, record_status=record.status, version=int(record.version))
            self.reads.append({"user": user_id, "ms": ms, "status": record.status})
        return self.reads

    def check_rules(self) -> dict[str, Any]:
        """Detector de mudança de regra por recibo (5.6): o vetor do aquecimento contra o da sessão anterior."""
        entries = load_network_entries(self.ctx.network_dir)
        vector = rule_vector(entries, self.session_id)
        previous = _previous_rule_check(entries, self.session_id)
        if previous is None:
            outcome = "primeira"
        elif [list(v) for v in previous.get("vector") or []] == vector:
            outcome = "igual"
        else:
            outcome = "mudou"
        self.rule_check = {"outcome": outcome, "vector": vector,
                           "previous_session": None if previous is None else previous.get("session")}
        self.journal.append("RULE_CHECK", None, **self.rule_check)
        if outcome == "mudou":
            self.marks.add("estrato_novo")
            self._out("  ATENÇÃO: gás líquido do aquecimento diferente do da sessão anterior: estrato novo "
                      "(nada é agregado entre estratos; repetir o bloco de variantes de gás)")
        return self.rule_check

    # ------------------------------------------------------------------ fim
    def _end_fields(self, reason: str) -> dict[str, Any]:
        journal = self.journal
        return {"reason": reason, "degraded": bool(self.degraded), "sync_mode": journal.sync_mode,
                "sync_degraded": bool(journal.sync_degraded), "users": len(self.users),
                "users_completed": sum(1 for u in self.users if u["status"] == "completo"),
                "anomalies": len(self.anomalies), "decision_mismatches": len(self.decision_mismatches),
                "reads": len(self.reads), "marks": sorted(self.marks), "stop_source": self.stop.requested,
                "sntp": self.sntp.summary(), "jump_ms": round(self.anchor.jump_ms(), 3) if self.anchor else None}

    def _summary(self, reason: str) -> dict[str, Any]:
        preflight = self.preflight
        return {
            "session": self.session_id, "network": self.ctx.name, "chain_id": self.ctx.chain_id, "command": self.command,
            "kind": self.kind, "reason": reason, "degraded": self.degraded, "start": {
                k: v for k, v in self.start_fields.items() if k not in ("rule_fields",)},
            "preflight_ok": None if preflight is None else preflight.ok, "users": self.users, "anomalies": self.anomalies,
            "decision_mismatches": self.decision_mismatches, "reads": len(self.reads), "rule_check": self.rule_check,
            "marks": sorted(self.marks), "sntp": self.sntp.summary(), "finished_at": _utc_now(),
        }

    def _end_on_error(self, exc: BaseException) -> None:
        journal = self.journal
        if journal is None:
            return
        reason = "parada" if isinstance(exc, StopRequested) else "erro"
        if isinstance(exc, TransactionTimeout):
            self.degraded = True
            reason = "censura"
        try:
            journal.append("SESSION_END", None, error=type(exc).__name__, **self._end_fields(reason))
            write_json_atomic(journal.directory / "sessao.json", {**self._summary(reason), "error": type(exc).__name__})
        except Exception:  # noqa: BLE001 - o erro original é o que importa
            pass
        finally:
            self.stop.restore()

    def finish(self, reason: str = "fim") -> dict[str, Any]:
        """``SESSION_END`` e ``sessao.json``; restaura os tratadores de sinal."""
        try:
            self.journal.append("SESSION_END", None, **self._end_fields(reason))
            summary = self._summary(reason)
            write_json_atomic(self.journal.directory / "sessao.json", summary)
            return summary
        finally:
            self.stop.restore()

    def guarded(self, body: Callable[[], Any]) -> Any:
        """Roda ``body`` gravando ``SESSION_END`` em qualquer saída por exceção (e restaurando os sinais)."""
        try:
            return body()
        except TransactionTimeout as exc:
            self._end_on_error(exc)
            raise SessionDegraded(f"sessão degradada: {exc}") from None
        except BaseException as exc:
            self._end_on_error(exc)
            raise


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------- composições
def run_smoke(ctx: Any, *, options: RunOptions | None = None) -> dict[str, Any]:
    """Degrau 0: usuário de fumaça (12 passos) e as duas sondas negativas, no diário ``d0-fumaca``."""
    plan = ctx.plan or {}
    degree0 = plan.get("degree0") or {}
    executor = Executor(ctx, SMOKE_SESSION, command="smoke", kind="fumaca", options=options)
    executor.begin(stage="d0")

    def body() -> dict[str, Any]:
        smoke = degree0["smoke"]
        executor.run_user(smoke, kind="fumaca")
        probes = []
        for probe in degree0.get("negative_probes", []):
            after = probe.get("after")
            if after and not executor._done(str(after)):  # noqa: SLF001
                executor.journal.append("NOTE", probe["op_id"], text=f"sonda pulada: {after} sem recibo de sucesso")
                continue
            outcome = executor.run_step(probe, kind="sonda", siblings=[probe])
            probes.append({"op_id": outcome.op_id, "status": outcome.status, "error": outcome.error})
            executor._out(f"  {probe['op_id']} ({probe.get('name')}): {outcome.status} {outcome.error or ''}")  # noqa: SLF001
        summary = executor.finish()
        summary["probes"] = probes
        return summary

    return executor.guarded(body)


def run_gas_variants(ctx: Any, *, options: RunOptions | None = None) -> dict[str, Any]:
    """Degrau 0: as 15 variantes de gás × amostras do plano, no diário ``d0-variantes``."""
    samples = ((ctx.plan or {}).get("degree0") or {}).get("gas_variants", [])
    executor = Executor(ctx, VARIANTS_SESSION, command="gas-variants", kind="variante", options=options)
    executor.begin(stage="d0")

    def body() -> dict[str, Any]:
        results = []
        for sample in samples:
            steps = list(sample["steps"])
            status = "completa"
            for step in steps:
                outcome = executor.run_step(step, kind="variante", sample=int(sample["sample"]), siblings=steps)
                if outcome.status in ("x4", "anomalia", "abandonada"):
                    status = outcome.status
                    break
            if status != "completa" and status == "anomalia":
                executor.degraded = True
            results.append({"sample": sample["sample"], "status": status})
            executor._out(f"  amostra {sample['sample']} das variantes: {status}")  # noqa: SLF001
        summary = executor.finish()
        summary["samples"] = results
        return summary

    return executor.guarded(body)


def _find_session(plan: Mapping[str, Any] | None, index: int) -> dict[str, Any]:
    for session in (plan or {}).get("sessions", []):
        if int(session.get("index", -1)) == int(index):
            return dict(session)
    raise SessionRefusal(f"o plano não tem a sessão de índice {index}")


def _read_pool(plan: Mapping[str, Any], session: Mapping[str, Any]) -> list[str]:
    pool = [u["user_id"] for u in (*session.get("warmup", []), *session.get("users", []))]
    smoke = ((plan.get("degree0") or {}).get("smoke") or {}).get("user_id")
    if smoke:
        pool.append(smoke)
    for other in plan.get("sessions", []):
        if int(other.get("index", -1)) < int(session["index"]):
            pool.extend(u["user_id"] for u in (*other.get("warmup", []), *other.get("users", [])))
    return pool


def run_session(ctx: Any, index: int, *, start_at: str | None = None, resume: bool = False,
                accept_rule_change: bool = False, options: RunOptions | None = None) -> dict[str, Any]:
    """Uma sessão do plano (ver o docstring do módulo); devolve o resumo (``sessao.json``).

    Em rede pública, ``start_at`` (``HH:MM`` UTC) é obrigatório e fora da janela é recusa
    (:class:`StartWindowMissed`), com linha em ``DESVIOS.md``. Sessão já iniciada só com ``resume``.
    """
    options = options or RunOptions()
    plan = ctx.plan
    session = _find_session(plan, index)
    sid = str(session["id"])
    local = ctx.chain_id == LOCAL_CHAIN_ID
    if start_at is None and not local:
        raise SessionRefusal("sessão cronometrada não larga sem --start-at HH:MM (UTC)")
    decision = None
    if start_at is not None:
        decision = start_decision(start_at, options.clock.utcnow(), tolerance_min=float(ctx.cfg.campaign.start_tolerance_min))
        ctx.out(f"sessão {sid} ({ctx.name}): {decision.describe()}")
        if decision.action == "recusar":
            if not local:
                from irisauth.testnet.protocol import append_deviation

                append_deviation(ctx.cfg, "largada_fora_da_janela", f"sessão {sid} de {ctx.name} não largou: "
                                 f"{decision.describe()}; vai para a sessão sobressalente",
                                 data={"network": ctx.name, "index": int(index), "start_at": start_at,
                                       "now_utc": decision.now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")})
            raise StartWindowMissed(f"--start-at {start_at}: {decision.describe()}; a sessão vai para a sobressalente")
    journal_file = Path(ctx.network_dir) / SESSIONS_DIR / sid / JOURNAL_NAME
    if journal_file.exists() and not resume:
        raise SessionRefusal(f"sessão {sid} já iniciada ({journal_file.parent.name}): para continuar, --resume")
    executor = Executor(ctx, sid, command="session", kind="sessao", options=options, resume=resume)
    fields: dict[str, Any] = {"index": int(index), "stage": session.get("stage"), "session_kind": session.get("kind"),
                              "start_at": start_at, "planned_start_utc": session.get("start_utc")}
    if decision is not None:
        fields["start_target_utc"] = decision.target_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        fields["start_delay_s"] = round(max(0.0, decision.delay_s), 3) if decision.action == "largar" else 0.0
    executor.begin(accept_rule_change=accept_rule_change, **fields)

    def body() -> dict[str, Any]:
        if decision is not None and decision.action == "esperar":
            remaining = (decision.target_utc - options.clock.utcnow()).total_seconds()
            executor._out(f"  pré-voo feito; esperando {max(0.0, remaining):.0f} s até {decision.target_utc:%H:%M} UTC")  # noqa: SLF001
            executor._wait(max(0.0, remaining))  # noqa: SLF001
            delay = (options.clock.utcnow() - decision.target_utc).total_seconds()
            executor.journal.append("NOTE", None, text="largada", start_delay_s=round(delay, 3))
        warm = list(session.get("warmup", []))
        for user in warm:
            executor.run_user(user, kind="aquecimento")
        if warm:
            executor.check_rules()
        for user in session.get("users", []):
            executor.run_user(user, kind="sessao")
        executor.run_reads(_read_pool(plan, session))
        return executor.finish()

    return executor.guarded(body)


# ---------------------------------------------------------------------------- retomada avulsa e desbloqueio
def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _deploy_oracle(ctx: Any, record: Mapping[str, Any]) -> bool | None:
    op_id = str(record.get("op_id"))
    if not op_id.startswith("deploy") or ":" in op_id:
        return None
    for entry in load_network_entries(ctx.network_dir):
        if entry.get("event") == "SIGNED" and entry.get("op_id") == op_id and entry.get("predicted_address"):
            code = ctx.guard.call("eth_getCode", [entry["predicted_address"], "latest"])
            return bool(code) and code != "0x"
    return None


def _oracle(ctx: Any, client: Any) -> Callable[[Mapping[str, Any]], bool | None]:
    index = plan_step_index(ctx.plan)

    def done(op_id: str) -> bool:
        record = client.sender.journal.index.op(op_id)
        return bool(record and record.get("close_event") == "RECEIPT" and record.get("status") == 1)

    def oracle(record: Mapping[str, Any]) -> bool | None:
        found = index.get(str(record.get("op_id")))
        if found is not None:
            step, siblings = found
            return step_oracle(client, step, siblings, done=done)
        return _deploy_oracle(ctx, record)

    return oracle


def _client_for(ctx: Any, sender: Any) -> _CampaignClient:
    local = ctx.chain_id == LOCAL_CHAIN_ID
    return _CampaignClient(
        sender.guard, sender, artifact=ctx.artifact, chain_id=ctx.chain_id, address=(ctx.deployment or {}).get("address"),
        receipt_timeout_s=60.0 if local else float(ctx.network.timing.receipt_timeout_s),
        receipt_poll_ms=20.0 if local else float(ctx.network.timing.receipt_poll_ms),
    )


def _begin_operation(ctx: Any, session_id: str, command: str, **extra: Any) -> Journal:
    from irisauth.testnet.preflight import PreflightFailed, PreflightTransient, run_preflight

    journal = ctx.open_journal(session_id)
    ctx.session_start(journal, command, **extra)
    try:
        report = run_preflight(ctx, open_ops="report", reason=command)
        for line in report.summary_lines():
            ctx.out(line)
        journal.append("PREFLIGHT", None, ok=report.ok, attempts=report.attempts,
                       failures=[f"{c.name}: {c.message}"[:300] for c in report.failures()])
        if not report.ok:
            failed = report.failures()
            text = "; ".join(f"{c.name}: {c.message}" for c in failed)
            if all(c.transient for c in failed):
                raise PreflightTransient(f"pré-voo adiado: {text}", report)
            raise PreflightFailed(f"pré-voo recusado: {text}", report)
    except BaseException as exc:
        journal.append("SESSION_END", None, reason="recusa_preflight", command=command, error=type(exc).__name__)
        raise
    return journal


def reconcile(ctx: Any, *, execute: bool) -> dict[str, Any]:
    """Retomada avulsa (6.9): sem ``execute`` só relata (diário temporário, nada enviado); com, age.

    Com ``execute``: diário ``x-retomada-<AAAAMMDDThhmmssZ>``, pré-voo, ``SignedSender.reconcile`` com o
    oráculo do plano (recibos achados são gravados com X9; brutos com nonce livre e oráculo negativo
    são retransmitidos, ou substituídos se tiverem mais de 10 min) e espera pelos reenviados.
    """
    if ctx.deployment is None:
        raise OpsRefusal("reconcile: sem registro de implantação (antes dele, deploy retoma sozinho)")
    if not execute:
        with tempfile.TemporaryDirectory(prefix="irisauth-reconcile-") as tmp:
            journal = Journal(Path(tmp) / "relato", ctx.wal_dir, "reconcile-relato", secret_check=ctx.wallet.secret_check,
                              history=load_network_entries(ctx.network_dir))
            try:
                sender = ctx.build_sender(journal)
                client = _client_for(ctx, sender)
                report = sender.reconcile(execute=False, oracle=_oracle(ctx, client))
            finally:
                journal.close()
        _print_reconcile(ctx, report, execute=False)
        report.pop("pending", None)
        return report
    if not getattr(ctx, "execute", False):
        raise SessionRefusal("reconcile --execute exige a carteira que assina")
    journal = _begin_operation(ctx, f"{RECONCILE_PREFIX}{_stamp()}", "reconcile")
    try:
        sender = ctx.build_sender(journal)
        client = _client_for(ctx, sender)
        annotate = client._annotate  # noqa: SLF001 - decision e revert_reason também no RECEIPT da retomada
        report = sender.reconcile(execute=True, oracle=_oracle(ctx, client), annotate=annotate)
        _print_reconcile(ctx, report, execute=True)
        waited = []
        for op_id, pending in report.pop("pending").items():
            result, _ = sender.wait(pending, timeout_s=client.receipt_timeout_s, poll_ms=client.receipt_poll_ms,
                                    annotate=annotate)
            ctx.out(f"  {op_id}: incluída no bloco {result.block_number} (status {result.status})")
            waited.append({"op_id": op_id, "tx_hash": result.tx_hash, "status": result.status})
        report["waited"] = waited
    except BaseException as exc:
        journal.append("SESSION_END", None, reason="erro", command="reconcile", error=type(exc).__name__)
        raise
    journal.append("SESSION_END", None, reason="fim", command="reconcile")
    return report


def _print_reconcile(ctx: Any, report: Mapping[str, Any], *, execute: bool) -> None:
    mode = "executa" if execute else "só relata (sem --execute nada é enviado)"
    ctx.out(f"reconcile {ctx.name}: {mode}; {len(report['actions'])} ação(ões), {len(report['anomalies'])} anomalia(s)")
    for action in report["actions"]:
        ctx.out(f"  {action['op_id']}: {action['action']}")
    for anomaly in report["anomalies"]:
        ctx.out(f"  ANOMALIA {anomaly['op_id']}: {anomaly['kind']}")


def unstick(ctx: Any, *, burn_open: bool = False, timeout_s: float | None = None) -> dict[str, Any]:
    """Desbloqueio manual (com carteira): substitui a transação presa, ou consome nonces (``burn_open``).

    Sem ``burn_open``: cada operação em aberto desta carteira que segue pendente recebe UMA
    substituição (mesmo nonce e calldata, taxas acima das anteriores) e a espera pelo recibo. Com
    ``burn_open``: ``SignedSender.burn_open`` (autotransferência de valor zero com o mesmo nonce,
    ``op_id`` ``burn:<remetente>:<nonce>``); confirmada, o bruto antigo sai da área de pendentes.
    """
    if not getattr(ctx, "execute", False):
        raise SessionRefusal("unstick envia transações: exige --execute")
    if ctx.deployment is None:
        raise OpsRefusal("unstick: sem registro de implantação")
    journal = _begin_operation(ctx, f"{UNSTICK_PREFIX}{_stamp()}", "unstick", burn_open=bool(burn_open))
    results: list[dict[str, Any]] = []
    try:
        sender = ctx.build_sender(journal)
        client = _client_for(ctx, sender)
        wait = float(timeout_s if timeout_s is not None else client.receipt_timeout_s)
        if burn_open:
            for result in sender.burn_open(timeout_s=wait):
                ctx.out(f"  {result.op_id}: nonce {result.nonce} de {result.sender} consumido no bloco {result.block_number}")
                results.append({"op_id": result.op_id, "nonce": result.nonce, "status": result.status,
                                "tx_hash": result.tx_hash})
        else:
            for record in journal.open_ops():
                if not record.get("sender") or not ctx.wallet.has(record["sender"]):
                    continue
                if any(ctx.guard.call("eth_getTransactionReceipt", [h]) is not None for h in record["tx_hashes"]):
                    ctx.out(f"  {record['op_id']}: já minerada; use reconcile")
                    continue
                pending = sender.pending_from_journal(record)
                if pending is None:
                    ctx.out(f"  {record['op_id']}: bruto ausente da área de pendentes; use unstick --burn-open")
                    continue
                sender.replace(pending, reason="unstick: substituição manual")
                result, _ = sender.wait(pending, timeout_s=wait, poll_ms=client.receipt_poll_ms,
                                        annotate=client._annotate)  # noqa: SLF001 - decision e revert_reason
                ctx.out(f"  {record['op_id']}: substituta incluída no bloco {result.block_number}")
                results.append({"op_id": record["op_id"], "status": result.status, "tx_hash": result.tx_hash})
        if not results:
            ctx.out("  nada a desbloquear")
    except BaseException as exc:
        journal.append("SESSION_END", None, reason="erro", command="unstick", error=type(exc).__name__)
        raise
    journal.append("SESSION_END", None, reason="fim", command="unstick")
    return {"network": ctx.name, "burn_open": bool(burn_open), "results": results}


# ---------------------------------------------------------------------------- linha de comando
def command(args: Any) -> int:
    """Entrada dos subcomandos ``session``, ``smoke``, ``gas-variants``, ``reconcile`` e ``unstick``."""
    from irisauth.testnet.ops import open_context

    cfg = args.cfg
    out = getattr(args, "out_fn", None) or print
    name = args.command
    execute = bool(getattr(args, "execute", False))
    if name != "reconcile" and not execute:
        raise SessionRefusal(f"{name} envia transações: exige --execute --confirm-chain-id")
    options = RunOptions()
    if name == "session" and getattr(args, "start_at", None) is not None:
        # recusa cedo, antes de abrir a rede, se a largada está fora da janela (a linha de DESVIOS.md é gravada)
        decision = start_decision(args.start_at, options.clock.utcnow(), tolerance_min=float(cfg.campaign.start_tolerance_min))
        if decision.action == "recusar":
            from irisauth.testnet.protocol import append_deviation

            append_deviation(cfg, "largada_fora_da_janela", f"sessão {int(args.index):02d} de {args.network} não largou: "
                             f"{decision.describe()}; vai para a sessão sobressalente",
                             data={"network": args.network, "index": int(args.index), "start_at": args.start_at,
                                   "now_utc": decision.now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")})
            raise StartWindowMissed(f"--start-at {args.start_at}: {decision.describe()}; a sessão vai para a sobressalente")
    with open_context(cfg, args.network, execute=execute, frozen=getattr(args, "frozen", None), out=out,
                      allow_mainnet_history=bool(getattr(args, "allow_mainnet_history", False)),
                      allow_mainnet_unknown=bool(getattr(args, "allow_mainnet_unknown", False))) as ctx:
        if hasattr(out, "add_secret_check"):
            out.add_secret_check(ctx.wallet.secret_check)
        if execute:
            ctx.confirm_chain(args.confirm_chain_id)
        if name == "smoke":
            summary = run_smoke(ctx, options=options)
        elif name == "gas-variants":
            summary = run_gas_variants(ctx, options=options)
        elif name == "session":
            summary = run_session(ctx, int(args.index), start_at=args.start_at, resume=bool(args.resume),
                                  accept_rule_change=bool(args.accept_rule_change), options=options)
        elif name == "reconcile":
            report = reconcile(ctx, execute=execute)
            return 2 if (report["anomalies"] and not execute) else 0
        elif name == "unstick":
            unstick(ctx, burn_open=bool(getattr(args, "burn_open", False)))
            return 0
        else:  # pragma: no cover - a tabela de subcomandos garante
            raise ValueError(name)
    if summary.get("degraded"):
        out(f"sessão {summary['session']} DEGRADADA: {summary.get('marks')}")
        return 4
    return 0
