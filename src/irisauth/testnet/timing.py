"""Relógios da campanha em testnet: parede e monotônico, salto entre os dois, batimento, SNTP e largada.

Definições da seção 5.2 do projeto: durações são medidas com relógio monotônico e o relógio de
parede é gravado ao lado. No macOS o relógio monotônico do Python para durante a suspensão da
máquina, por isso o **salto** entre os dois (quanto a parede andou a mais que o monotônico desde
uma âncora) é o detector de suspensão (X7). O que este módulo oferece:

- :class:`SystemClock` (relógios reais) e :class:`ManualClock` (relógio falso dos testes, que só
  anda quando ``sleep`` ou ``advance`` mandam). O executor recebe um deles e nunca chama ``time``
  diretamente nas esperas;
- :func:`clock_jump_ms` e :class:`ClockAnchor`: salto parede − monotônico, em ms, desde um par
  ``(t0_wall_ns, t0_mono_ns)``;
- :func:`heartbeat`: travamento local sem E/S (dorme um intervalo curto e mede o excesso);
- SNTP pela biblioteca padrão (:func:`sntp_query`, :func:`sntp_offset`, :class:`SntpMonitor`):
  desvio do relógio de parede contra três servidores, mediana, medido a cada 10 min. SNTP
  indisponível vira MARCA na sessão (``CLOCK`` com ``available: false``), nunca recusa;
- :func:`slot_phase_s` e :func:`chain_delta_ms`: fase de ``t0`` no slot de 12 s, com o relógio
  corrigido pelo desvio, e ``Δ_cadeia`` (pode ser negativo e não é truncado);
- :func:`start_decision`: ``session --start-at HH:MM`` (UTC). Faltando até 30 min, espera; passada a
  hora há até ``start_tolerance_min``, larga e grava o atraso; fora disso, recusa.

Servidores SNTP padrão (decisão deixada ao autor; padrão adotado aqui): ``time.google.com``,
``time.cloudflare.com`` e ``time.apple.com``, três operadores distintos. Só as sessões em rede
pública consultam SNTP; o nó local e os testes passam a lista vazia ou servidores em loopback.

Exemplo:
    from irisauth.testnet.timing import SystemClock, SntpMonitor, heartbeat, start_decision
    clock = SystemClock()
    decision = start_decision("12:00", clock.utcnow(), tolerance_min=30)
    excess_ms = heartbeat(clock)
"""
from __future__ import annotations

import socket
import statistics
import struct
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Final, Protocol, Sequence

__all__ = [
    "DEFAULT_SNTP_SERVERS",
    "HEARTBEAT_S",
    "NTP_EPOCH_OFFSET_S",
    "SNTP_INTERVAL_S",
    "START_LEAD_MIN",
    "Clock",
    "ClockAnchor",
    "ManualClock",
    "SntpMonitor",
    "StartDecision",
    "SystemClock",
    "chain_delta_ms",
    "clock_jump_ms",
    "heartbeat",
    "parse_hhmm",
    "slot_phase_s",
    "sntp_offset",
    "sntp_query",
    "start_decision",
]

#: Servidores SNTP padrão (três operadores distintos; só nas sessões em rede pública).
DEFAULT_SNTP_SERVERS: Final[tuple[str, ...]] = ("time.google.com", "time.cloudflare.com", "time.apple.com")
#: Intervalo entre medidas de SNTP numa sessão (5.2: a cada 10 min).
SNTP_INTERVAL_S: Final[float] = 600.0
#: Diferença entre a época do NTP (1900) e a do Unix (1970), em segundos.
NTP_EPOCH_OFFSET_S: Final[int] = 2_208_988_800
#: Duração do batimento: dorme 100 ms e mede o excesso (5.7, X7).
HEARTBEAT_S: Final[float] = 0.1
#: Antecedência máxima de ``--start-at``: faltando até 30 min, o comando faz o pré-voo e espera (2.6).
START_LEAD_MIN: Final[float] = 30.0


# ---------------------------------------------------------------------------- relógios
class Clock(Protocol):
    """O que o executor usa de relógio (real ou falso)."""

    def wall_ns(self) -> int: ...
    def mono_ns(self) -> int: ...
    def perf(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...
    def utcnow(self) -> datetime: ...


class SystemClock:
    """Relógios reais: ``time.time_ns``, ``time.monotonic_ns``, ``time.perf_counter`` e ``time.sleep``."""

    def wall_ns(self) -> int:
        return time.time_ns()

    def mono_ns(self) -> int:
        return time.monotonic_ns()

    def perf(self) -> float:
        return time.perf_counter()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

    def utcnow(self) -> datetime:
        return datetime.now(timezone.utc)


class ManualClock:
    """Relógio falso: parede e monotônico só andam com ``sleep``/``advance``; ``suspend`` simula suspensão.

    Args:
        start: instante de parede inicial (UTC).
        mono_ns: valor inicial do relógio monotônico.
    """

    def __init__(self, start: datetime | None = None, *, mono_ns: int = 10**12) -> None:
        start = start or datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
        self._wall = int(start.timestamp() * 1e9)
        self._mono = int(mono_ns)
        self.sleeps: list[float] = []

    def wall_ns(self) -> int:
        return self._wall

    def mono_ns(self) -> int:
        return self._mono

    def perf(self) -> float:
        return self._mono / 1e9

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        delta = int(max(0.0, float(seconds)) * 1e9)
        self._wall += delta
        self._mono += delta

    def suspend(self, seconds: float) -> None:
        """A parede anda e o monotônico não (como no macOS durante a suspensão)."""
        self._wall += int(max(0.0, float(seconds)) * 1e9)

    def step_wall(self, seconds: float) -> None:
        """Ajuste do relógio de parede (positivo ou negativo), sem mexer no monotônico."""
        self._wall += int(float(seconds) * 1e9)

    def utcnow(self) -> datetime:
        return datetime.fromtimestamp(self._wall / 1e9, tz=timezone.utc)


def clock_jump_ms(t0_wall_ns: int, t0_mono_ns: int, clock: Clock | None = None) -> float:
    """Quanto o relógio de parede andou a mais que o monotônico desde ``(t0_wall_ns, t0_mono_ns)``, em ms.

    Positivo depois de suspensão (o monotônico parou) ou de ajuste do relógio para a frente;
    negativo depois de ajuste para trás. ``|salto| > X7_clock_jump_s`` marca X7.
    """
    clock = clock or SystemClock()
    return ((clock.wall_ns() - int(t0_wall_ns)) - (clock.mono_ns() - int(t0_mono_ns))) / 1e6


@dataclass
class ClockAnchor:
    """Âncora de uma sessão: o par (parede, monotônico) do início; :meth:`jump_ms` mede o salto acumulado."""

    clock: Any = field(default_factory=SystemClock)
    wall_ns: int = 0
    mono_ns: int = 0

    def __post_init__(self) -> None:
        if not self.wall_ns:
            self.wall_ns = self.clock.wall_ns()
        if not self.mono_ns:
            self.mono_ns = self.clock.mono_ns()

    def jump_ms(self) -> float:
        return clock_jump_ms(self.wall_ns, self.mono_ns, self.clock)

    def to_dict(self) -> dict[str, int]:
        return {"wall_ns": self.wall_ns, "mono_ns": self.mono_ns}


def heartbeat(clock: Clock | None = None, *, duration_s: float = HEARTBEAT_S) -> float:
    """Batimento sem E/S: dorme ``duration_s`` e devolve o excesso em ms (``≥ 0``).

    Excesso grande indica máquina travada (carga, troca de memória, suspensão curta); acima de
    ``X7_gap_flag_s`` a operação seguinte é marcada X7 pelo relatório.
    """
    clock = clock or SystemClock()
    duration_s = max(0.0, float(duration_s))
    started = clock.mono_ns()
    clock.sleep(duration_s)
    elapsed_ms = (clock.mono_ns() - started) / 1e6
    return max(0.0, elapsed_ms - duration_s * 1000.0)


# ---------------------------------------------------------------------------- SNTP
def _split_server(server: str, default_port: int = 123) -> tuple[str, int]:
    text = str(server).strip()
    if text.startswith("["):  # [::1]:porta
        host, _, rest = text[1:].partition("]")
        return host, int(rest[1:]) if rest.startswith(":") else default_port
    if text.count(":") == 1:
        host, port = text.split(":")
        return host, int(port)
    return text, default_port


def _ntp_to_unix(seconds: int, fraction: int) -> float:
    return seconds - NTP_EPOCH_OFFSET_S + fraction / 2**32


def sntp_query(server: str, *, timeout_s: float = 2.0, clock: Clock | None = None,
               socket_factory: Callable[..., Any] = socket.socket) -> dict[str, Any]:
    """Uma consulta SNTP (RFC 4330, modo cliente, versão 3) a ``host[:porta]``.

    Devolve ``{"server", "offset_ms", "delay_ms", "stratum"}``; ``offset_ms`` é quanto somar ao
    relógio de parede local para chegar ao do servidor. Levanta ``OSError``/``ValueError`` em
    falha (o chamador transforma em marca).
    """
    clock = clock or SystemClock()
    host, port = _split_server(server)
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    packet = bytearray(48)
    packet[0] = 0x1B  # LI 0, versão 3, modo 3 (cliente)
    with socket_factory(family, socket.SOCK_DGRAM) as sock:
        sock.settimeout(float(timeout_s))
        t1 = clock.wall_ns() / 1e9
        sec = int(t1) + NTP_EPOCH_OFFSET_S
        packet[40:48] = struct.pack("!II", sec, int((t1 % 1) * 2**32))
        sock.sendto(bytes(packet), (host, port))
        data, _addr = sock.recvfrom(512)
        t4 = clock.wall_ns() / 1e9
    if len(data) < 48:
        raise ValueError("resposta SNTP curta")
    mode = data[0] & 0x07
    stratum = data[1]
    if mode not in (4, 5) or stratum == 0:
        raise ValueError("resposta SNTP inválida (modo ou estrato)")
    t2 = _ntp_to_unix(*struct.unpack("!II", data[32:40]))
    t3 = _ntp_to_unix(*struct.unpack("!II", data[40:48]))
    offset = ((t2 - t1) + (t3 - t4)) / 2.0
    delay = (t4 - t1) - (t3 - t2)
    return {"server": host, "offset_ms": offset * 1000.0, "delay_ms": delay * 1000.0, "stratum": int(stratum)}


def sntp_offset(servers: Sequence[str], *, timeout_s: float = 2.0, clock: Clock | None = None,
                query: Callable[..., dict[str, Any]] = sntp_query) -> dict[str, Any]:
    """Desvio do relógio local pela MEDIANA dos servidores que responderem.

    Devolve ``{"available", "offset_ms", "servers", "answered", "offsets_ms", "errors"}``. Sem
    nenhuma resposta (ou lista vazia): ``available: False`` e ``offset_ms: None`` (marca, não recusa).
    Os nomes dos servidores entram no resultado; nada mais sai da máquina além da consulta.
    """
    offsets: list[float] = []
    errors: list[str] = []
    for server in servers:
        try:
            answer = query(server, timeout_s=timeout_s, clock=clock)
        except (OSError, ValueError, struct.error) as exc:
            errors.append(f"{_split_server(server)[0]}: {type(exc).__name__}")
            continue
        offsets.append(float(answer["offset_ms"]))
    available = bool(offsets)
    return {
        "available": available, "offset_ms": statistics.median(offsets) if available else None,
        "servers": len(list(servers)), "answered": len(offsets), "offsets_ms": [round(v, 3) for v in offsets],
        "errors": errors,
    }


class SntpMonitor:
    """Mede o desvio SNTP no início e a cada ``interval_s`` (10 min); guarda o último desvio conhecido.

    ``offset_ms`` é 0 até a primeira medida bem-sucedida (relógio local tomado como certo, e a
    sessão marcada). ``unavailable`` conta as medidas sem resposta.
    """

    def __init__(self, servers: Sequence[str], *, clock: Clock | None = None, interval_s: float = SNTP_INTERVAL_S,
                 timeout_s: float = 2.0, query: Callable[..., dict[str, Any]] = sntp_query) -> None:
        self.servers = tuple(servers)
        self.clock = clock or SystemClock()
        self.interval_s = float(interval_s)
        self.timeout_s = float(timeout_s)
        self._query = query
        self._last_mono: int | None = None
        self.offset_ms: float = 0.0
        self.known = False
        self.measures = 0
        self.unavailable = 0

    @property
    def enabled(self) -> bool:
        return bool(self.servers)

    def due(self) -> bool:
        if not self.enabled:
            return False
        if self._last_mono is None:
            return True
        return (self.clock.mono_ns() - self._last_mono) / 1e9 >= self.interval_s

    def measure(self) -> dict[str, Any]:
        """Uma medida (sempre devolve; ``available: False`` quando nenhum servidor respondeu)."""
        self._last_mono = self.clock.mono_ns()
        result = sntp_offset(self.servers, timeout_s=self.timeout_s, clock=self.clock, query=self._query)
        self.measures += 1
        if result["available"]:
            self.offset_ms = float(result["offset_ms"])
            self.known = True
        else:
            self.unavailable += 1
        return result

    def summary(self) -> dict[str, Any]:
        return {"servers": len(self.servers), "measures": self.measures, "unavailable": self.unavailable,
                "offset_ms": self.offset_ms if self.known else None, "enabled": self.enabled}


# ---------------------------------------------------------------------------- fase, Δ_cadeia e largada
def slot_phase_s(t0_wall_ns: int, *, offset_ms: float = 0.0, slot_seconds: float = 12.0) -> float:
    """Fase de ``t0`` no slot: ``(t0 corrigido pelo desvio SNTP) mod slot`` (as gêneses de Hoodi e Sepolia são múltiplos de 12 s)."""
    corrected = int(t0_wall_ns) / 1e9 + float(offset_ms) / 1000.0
    return corrected % float(slot_seconds)


def chain_delta_ms(block_timestamp_s: int, t0_wall_ns: int, *, offset_ms: float = 0.0) -> float:
    """``Δ_cadeia``: carimbo do bloco de inclusão menos ``t0`` no relógio corrigido; negativo é preservado."""
    return int(block_timestamp_s) * 1000.0 - (int(t0_wall_ns) / 1e6 + float(offset_ms))


def parse_hhmm(text: str) -> tuple[int, int]:
    """``"HH:MM"`` (UTC) em ``(hora, minuto)``; formato inválido levanta ``ValueError``."""
    parts = str(text).strip().split(":")
    if len(parts) != 2 or not all(p.isdigit() and len(p) == 2 for p in parts):
        raise ValueError(f"--start-at {text!r}: esperado HH:MM em UTC")
    hour, minute = int(parts[0]), int(parts[1])
    if hour > 23 or minute > 59:
        raise ValueError(f"--start-at {text!r}: hora fora de 00:00 a 23:59")
    return hour, minute


@dataclass(frozen=True)
class StartDecision:
    """Decisão de largada de ``session --start-at`` (ver :func:`start_decision`)."""

    action: str            # "esperar" | "largar" | "recusar"
    target_utc: datetime   # horário marcado mais próximo do agora
    now_utc: datetime
    wait_s: float          # quanto falta (só em "esperar")
    delay_s: float         # atraso em relação ao horário (negativo enquanto falta)
    tolerance_min: float
    lead_min: float

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "target_utc": self.target_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "now_utc": self.now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "wait_s": round(self.wait_s, 3),
                "delay_s": round(self.delay_s, 3), "tolerance_min": self.tolerance_min, "lead_min": self.lead_min}

    def describe(self) -> str:
        target = self.target_utc.strftime("%H:%M")
        if self.action == "esperar":
            return f"largada às {target} UTC: faltam {self.wait_s / 60:.1f} min (pré-voo e espera)"
        if self.action == "largar":
            return f"largada às {target} UTC: atraso de {self.delay_s:.0f} s (dentro da tolerância)"
        side = "faltam" if self.delay_s < 0 else "passaram"
        return (f"largada às {target} UTC fora da janela: {side} {abs(self.delay_s) / 60:.1f} min "
                f"(espera até {self.lead_min:.0f} min, tolerância de {self.tolerance_min:.0f} min)")


def start_decision(start_at: str, now: datetime, *, tolerance_min: float, lead_min: float = START_LEAD_MIN) -> StartDecision:
    """Largada de uma sessão marcada para ``start_at`` (``HH:MM`` UTC), vista em ``now`` (UTC).

    O horário considerado é o de ontem, hoje ou amanhã mais próximo de ``now`` (sessão das 00:00
    pedida às 23:50 é a de amanhã). Faltando até ``lead_min``: ``esperar``; passada a hora há até
    ``tolerance_min``: ``largar`` (com o atraso); fora disso: ``recusar``.
    """
    hour, minute = parse_hhmm(start_at)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    base = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    candidates = [base + timedelta(days=d) for d in (-1, 0, 1)]
    target = min(candidates, key=lambda t: abs((now - t).total_seconds()))
    delay = (now - target).total_seconds()
    if delay < 0 and -delay <= lead_min * 60.0:
        action, wait = "esperar", -delay
    elif 0 <= delay <= tolerance_min * 60.0:
        action, wait = "largar", 0.0
    else:
        action, wait = "recusar", 0.0
    return StartDecision(action=action, target_utc=target, now_utc=now, wait_s=wait, delay_s=delay,
                         tolerance_min=float(tolerance_min), lead_min=float(lead_min))
