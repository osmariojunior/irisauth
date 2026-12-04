"""Testes dos relógios da campanha em testnet (``irisauth.testnet.timing``, U8), com relógios falsos.

Cobre: salto entre relógio de parede e monotônico marcado (suspensão e ajuste); batimento local
(excesso medido sobre a duração pedida); SNTP indisponível vira marca, não erro; SNTP contra um
servidor falso em loopback (mediana, desvio com sinal); ``Δ_cadeia`` negativo preservado; fase de
``t0`` no slot; largada de ``--start-at`` dentro e fora da janela, inclusive a virada do dia. O salto
gravado no ``RECEIPT`` pelo executor é conferido em ``tests/test_testnet_session_local.py``.
"""
from __future__ import annotations

import socket
import struct
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from irisauth.testnet import timing
from irisauth.testnet.timing import (
    ClockAnchor,
    ManualClock,
    SntpMonitor,
    chain_delta_ms,
    clock_jump_ms,
    heartbeat,
    slot_phase_s,
    sntp_offset,
    sntp_query,
    start_decision,
)
from testnet_guard import loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

UTC = timezone.utc


# ---------------------------------------------------------------------------- salto entre relógios
def test_clock_jump_is_zero_while_both_clocks_advance_together():
    clock = ManualClock()
    t0_wall, t0_mono = clock.wall_ns(), clock.mono_ns()
    clock.advance(42.0)
    assert clock_jump_ms(t0_wall, t0_mono, clock) == pytest.approx(0.0)


def test_suspension_shows_up_as_a_positive_jump_and_a_wall_step_back_as_negative():
    clock = ManualClock()
    anchor = ClockAnchor(clock)
    clock.advance(5.0)
    clock.suspend(30.0)  # a parede anda 30 s, o monotônico não (macOS suspenso)
    assert anchor.jump_ms() == pytest.approx(30_000.0)
    clock.step_wall(-31.5)
    assert anchor.jump_ms() == pytest.approx(-1_500.0)
    assert set(anchor.to_dict()) == {"wall_ns", "mono_ns"}


def test_real_clocks_give_a_small_jump():
    wall, mono = time.time_ns(), time.monotonic_ns()
    time.sleep(0.01)
    assert abs(clock_jump_ms(wall, mono)) < 50.0


# ---------------------------------------------------------------------------- batimento
class _SlowSleepClock(ManualClock):
    """Relógio falso em que cada ``sleep`` demora ``extra`` a mais (máquina travada)."""

    def __init__(self, extra: float) -> None:
        super().__init__()
        self.extra = extra

    def sleep(self, seconds: float) -> None:
        super().sleep(seconds + self.extra)


def test_heartbeat_measures_the_excess_over_the_requested_sleep():
    assert heartbeat(ManualClock()) == pytest.approx(0.0)
    assert heartbeat(_SlowSleepClock(2.5)) == pytest.approx(2_500.0)
    assert heartbeat(ManualClock(), duration_s=0.0) == pytest.approx(0.0)


def test_heartbeat_with_the_real_clock_is_never_negative():
    assert heartbeat(duration_s=0.01) >= 0.0


# ---------------------------------------------------------------------------- SNTP
def test_sntp_unavailable_is_a_mark_not_an_error():
    def offline(server, *, timeout_s, clock):
        raise OSError("sem rede")

    result = sntp_offset(["a.exemplo", "b.exemplo", "c.exemplo"], query=offline)
    assert result["available"] is False and result["offset_ms"] is None and result["answered"] == 0
    assert len(result["errors"]) == 3 and all("OSError" in e for e in result["errors"])
    monitor = SntpMonitor(["a.exemplo"], clock=ManualClock(), query=offline)
    assert monitor.due()
    measured = monitor.measure()
    assert measured["available"] is False and monitor.unavailable == 1 and monitor.offset_ms == 0.0
    assert not monitor.due()  # só de novo depois do intervalo
    monitor.clock.advance(timing.SNTP_INTERVAL_S)
    assert monitor.due()
    assert not SntpMonitor([]).enabled and not SntpMonitor([]).due()


def test_sntp_offset_is_the_median_of_the_answers():
    answers = iter([10.0, -4.0, 250.0])

    def fake(server, *, timeout_s, clock):
        return {"server": server, "offset_ms": next(answers), "delay_ms": 1.0, "stratum": 2}

    result = sntp_offset(["x", "y", "z"], query=fake)
    assert result["available"] and result["offset_ms"] == pytest.approx(10.0) and result["answered"] == 3


class _FakeSntpServer:
    """Servidor SNTP em loopback cujo relógio está ``skew_s`` à frente do local."""

    def __init__(self, skew_s: float) -> None:
        self.skew_s = skew_s
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(5)
        self.port = self.sock.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        try:
            data, address = self.sock.recvfrom(512)
        except OSError:
            return
        now = time.time() + self.skew_s + timing.NTP_EPOCH_OFFSET_S
        stamp = struct.pack("!II", int(now), int((now % 1) * 2**32))
        reply = bytearray(48)
        reply[0] = 0x1C  # LI 0, versão 3, modo 4 (servidor)
        reply[1] = 2
        reply[24:32] = data[40:48]
        reply[32:40] = stamp
        reply[40:48] = stamp
        self.sock.sendto(bytes(reply), address)

    def close(self) -> None:
        self.sock.close()


def test_sntp_query_against_a_loopback_server_measures_the_skew():
    server = _FakeSntpServer(skew_s=1.75)
    try:
        answer = sntp_query(f"127.0.0.1:{server.port}", timeout_s=3)
    finally:
        server.close()
    assert answer["offset_ms"] == pytest.approx(1_750.0, abs=150.0)
    assert answer["stratum"] == 2 and answer["delay_ms"] < 1_000


# ---------------------------------------------------------------------------- Δ_cadeia e fase
def test_chain_delta_keeps_negative_values():
    t0_ns = 1_795_521_612_400_000_000  # t0 400 ms depois do carimbo do bloco
    assert chain_delta_ms(1_795_521_612, t0_ns) == pytest.approx(-400.0)
    assert chain_delta_ms(1_795_521_612, t0_ns, offset_ms=-1_000.0) == pytest.approx(600.0)  # relógio adiantado 1 s


def test_slot_phase_uses_the_corrected_clock():
    t0_ns = (1_795_521_600 + 5) * 10**9  # 5 s depois de um múltiplo de 12
    assert slot_phase_s(t0_ns) == pytest.approx(5.0)
    assert slot_phase_s(t0_ns, offset_ms=8_000.0) == pytest.approx(1.0)


def test_executor_gives_the_sender_the_known_sntp_offset_or_none():
    """O gancho que o executor instala no remetente (``set_clock_offset``): ``None`` até a primeira medida."""
    from irisauth.testnet.session import Executor

    answers = iter([{"offset_ms": 2_500.0}, OSError("sem rede")])

    def query(server, **_kwargs):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return {"server": server, "delay_ms": 1.0, "stratum": 2, **answer}

    executor = Executor.__new__(Executor)  # só o monitor SNTP: o gancho não usa o resto do executor
    executor.sntp = SntpMonitor(["a.exemplo"], clock=ManualClock(), query=query)
    assert executor.clock_offset_for_sender() is None and executor.offset_ms == 0.0  # sem medida: sem correção
    executor.sntp.measure()
    assert executor.clock_offset_for_sender() == 2_500.0 == executor.offset_ms
    executor.sntp.measure()  # medida sem resposta: vale o último desvio conhecido
    assert executor.clock_offset_for_sender() == 2_500.0
    # mesma convenção de slot_phase_s e chain_delta_ms: o desvio é SOMADO ao relógio local
    t0_ns = 1_795_521_600 * 10**9
    assert chain_delta_ms(1_795_521_603, t0_ns, offset_ms=executor.clock_offset_for_sender()) == pytest.approx(500.0)


# ---------------------------------------------------------------------------- --start-at
@pytest.mark.parametrize(
    ("now", "action", "wait", "delay"),
    [
        (datetime(2026, 11, 24, 11, 40, tzinfo=UTC), "esperar", 20 * 60, -20 * 60),
        (datetime(2026, 11, 24, 11, 30, tzinfo=UTC), "esperar", 30 * 60, -30 * 60),
        (datetime(2026, 11, 24, 11, 29, tzinfo=UTC), "recusar", 0, -31 * 60),
        (datetime(2026, 11, 24, 12, 0, 4, tzinfo=UTC), "largar", 0, 4),
        (datetime(2026, 11, 24, 12, 30, tzinfo=UTC), "largar", 0, 30 * 60),
        (datetime(2026, 11, 24, 12, 31, tzinfo=UTC), "recusar", 0, 31 * 60),
    ],
)
def test_start_at_waits_up_to_30_min_starts_within_tolerance_and_refuses_outside(now, action, wait, delay):
    decision = start_decision("12:00", now, tolerance_min=30)
    assert decision.action == action
    assert decision.wait_s == pytest.approx(wait) and decision.delay_s == pytest.approx(delay)
    assert decision.target_utc == datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
    assert decision.describe()


def test_start_at_crosses_midnight():
    decision = start_decision("00:00", datetime(2026, 11, 24, 23, 50, tzinfo=UTC), tolerance_min=30)
    assert decision.action == "esperar" and decision.target_utc == datetime(2026, 11, 25, tzinfo=UTC)
    late = start_decision("23:50", datetime(2026, 11, 25, 0, 10, tzinfo=UTC), tolerance_min=30)
    assert late.action == "largar" and late.delay_s == pytest.approx(20 * 60)


@pytest.mark.parametrize("text", ["12", "1200", "24:00", "12:60", "ab:cd", "1:00"])
def test_start_at_rejects_bad_formats(text):
    with pytest.raises(ValueError):
        start_decision(text, datetime(2026, 11, 24, tzinfo=UTC), tolerance_min=30)


def test_manual_clock_records_sleeps_and_utcnow_follows_the_wall():
    clock = ManualClock(datetime(2026, 11, 24, 12, 0, tzinfo=UTC))
    clock.sleep(1.5)
    clock.sleep(0.25)
    assert clock.sleeps == [1.5, 0.25]
    assert clock.utcnow() == datetime(2026, 11, 24, 12, 0, 1, 750000, tzinfo=UTC)
    assert clock.utcnow() - timedelta(seconds=1.75) == datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
