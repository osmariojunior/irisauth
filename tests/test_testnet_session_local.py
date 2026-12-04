"""Testes do executor da campanha (``irisauth.testnet.session``, U8) no nó Hardhat local da 8548.

- **Campanha miniatura** (lenta, ``IRISAUTH_TESTNET_SLOW=1``), nos dois modos da dona
  (``Wallet.for_local_dev`` sem e com ``owner_key`` sorteada no teste e abastecida por
  ``hardhat_setBalance``): plano, implantação, abastecimento, usuário de fumaça, as duas sondas
  negativas, as 15 variantes de gás, 2 sessões de 3 usuários (mais 1 de aquecimento) com bloco de
  1 s, leituras, fechamento com finalidade injetada e conferência da evidência; os 12 passos com as
  decisões esperadas; titular revoga o próprio registro; detector de mudança de regra pelo gás
  líquido dos recibos; campos de medição em ``SENT`` e ``RECEIPT``.
- ``--start-at`` dentro e fora da janela de 30 min, com relógio falso (``ManualClock``).
- Executor lançado com ``SIGINT`` ignorado (como ``&`` em shell não interativo) termina limpo com
  ``SIGTERM``, ``SIGHUP``, ``SIGINT`` e com o arquivo ``STOP``: ``STOP`` e ``SESSION_END`` gravados,
  código 4, nada assinado.
- Pela linha de comando, contra a rede pública FALSA de ``tests/test_testnet_cli.py``: sessão com
  ``IRISAUTH_CODE_ID`` diferente do protocolo exige ``--code-change`` e escreve a linha em
  ``DESVIOS.md`` (e ``CODE_CHANGE`` no diário); largada fora da janela é recusa com linha em ``DESVIOS.md``.

As contas do nó são as do mnemônico público do Hardhat em índices próprios (200 em diante), sem
saldo até ``hardhat_setBalance``. Um nó por vez: portas de 8545 a 8549 livres; com
``IRISAUTH_REQUIRE_NODE=1`` o pulo vira falha.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from irisauth.chain.journal import load_network_entries, read_journal
from irisauth.chain.node import HardhatNode
from irisauth.chain.wallet import Wallet
from irisauth.testnet import finalize as F
from irisauth.testnet import ops
from irisauth.testnet.plan import accounts_from_wallet, build_plan
from irisauth.testnet.session import (
    RunOptions,
    SessionRefusal,
    StartWindowMissed,
    rule_vector,
    run_gas_variants,
    run_session,
    run_smoke,
)
from irisauth.testnet.timing import ManualClock
from test_testnet_cli import HOODI, Scenario
from test_testnet_ops import config_doc, make_cfg
from testnet_guard import (  # noqa: F401 - fixtures do vigia
    REPO_ROOT,
    TEST_NODE_PORT,
    loopback_only,
    no_real_secrets,
    require_free_node_ports,
    requires_slow,
)

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

ETH = 10**18
UTC = timezone.utc
LOCAL = 31337


def quiet(_text: str) -> None:
    return None


def campaign_doc(root: Path, **campaign) -> dict:
    """``configs/testnet.yaml`` com caminhos na pasta temporária e uma campanha pequena."""
    doc = config_doc(root)
    doc["campaign"].update(users_per_session=3, warmup_users=1, session_times_utc=["12:00"], session_days=2,
                           spare_sessions=1, read_samples=4)
    doc["campaign"]["pause"] = {"low_s": 0.0, "high_s": 0.2}
    doc["campaign"]["gas_variants"] = {"samples": 1}
    pause = campaign.pop("pause", None)
    if pause is not None:
        doc["campaign"]["pause"] = pause
    doc["campaign"].update(campaign)
    return doc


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


class CampaignEnv:
    """Raiz temporária, carteira do Hardhat em índices próprios, plano local e contextos no nó (ou num intermediário)."""

    def __init__(self, root: Path, node: HardhatNode, base: int, *, owner_key: str | None = None,
                 doc: dict | None = None, url: str | None = None) -> None:
        self.root = root
        self.node = node
        self.cfg = make_cfg(root, doc or campaign_doc(root))
        ops.pin_artifact(self.cfg, out=quiet)
        self.wallet = Wallet.for_local_dev(owner_index=base, operator_indices=range(base + 1, base + 5),
                                           holder_indices=range(base + 5, base + 8), owner_key=owner_key)
        self.plan = build_plan(self.cfg, "local", accounts=accounts_from_wallet(self.wallet))
        self.network_dir = root / "area" / "results" / "local" / "braco"
        self.url = url or node.rpc_url
        self.lines: list[str] = []

    def context(self, *, execute: bool = True, url: str | None = None, **kwargs):
        return ops.open_context(self.cfg, "local", execute=execute,
                                wallet=self.wallet if execute else self.wallet.public(), network_dir=self.network_dir,
                                plan=self.plan, local_url=url or self.url, out=self.lines.append, **kwargs)

    def set_balance(self, address: str, wei: int = 50 * ETH) -> None:
        self.node.rpc("hardhat_setBalance", [address, hex(wei)])

    def deploy(self, *, fund_stages: tuple[str, ...] = ("d0",), set_balances: bool = False) -> dict:
        self.set_balance(self.wallet.owner)
        if set_balances:
            for address in self.wallet.addresses:
                self.set_balance(address)
        with self.context() as ctx:
            result = ops.deploy(ctx, confirm_owner=self.wallet.owner)
            for stage in fund_stages:
                ops.fund(ctx, stage=stage)
        return result

    @property
    def deployment(self) -> dict:
        return json.loads((self.network_dir / "implantacao.json").read_text(encoding="utf-8"))

    def journal(self, session: str) -> list[dict]:
        return read_journal(self.network_dir / "sessoes" / session / "journal.jsonl")

    def entries(self) -> list[dict]:
        return load_network_entries(self.network_dir, strict=True)

    def plan_steps(self, *, sessions: tuple[int, ...] = ()) -> list[dict]:
        steps = list(self.plan["degree0"]["smoke"]["steps"])
        for sample in self.plan["degree0"]["gas_variants"]:
            steps.extend(sample["steps"])
        for session in self.plan["sessions"]:
            if session["index"] in sessions:
                for user in (*session["warmup"], *session["users"]):
                    steps.extend(user["steps"])
        return steps


OPTS = dict(install_signals=False)


# ---------------------------------------------------------------------------- campanha miniatura (lenta)
@requires_slow
@pytest.mark.parametrize("own_key", [False, True], ids=["dona_mnemonico", "dona_chave_propria"])
def test_miniature_campaign_in_both_owner_modes(tmp_path, node, own_key):
    base = 220 if own_key else 200
    owner_key = os.urandom(32).hex() if own_key else None
    env = CampaignEnv(tmp_path / "raiz", node, base, owner_key=owner_key)
    env.deploy(fund_stages=("d0",))
    record = env.deployment
    assert record["owner"] == env.wallet.owner
    assert record["ownerSource"] == ("private_key" if own_key else "hardhat_dev")
    if own_key:
        assert env.wallet.owner not in Wallet.for_local_dev().addresses  # a dona sorteada não é conta pública

    with env.context() as ctx:
        smoke = run_smoke(ctx, options=RunOptions(**OPTS))
    assert [p["status"] for p in smoke["probes"]] == ["sonda_ok", "sonda_ok"]
    assert {p["error"] for p in smoke["probes"]} == {"NotAuthorized"}
    with env.context() as ctx:
        variants = run_gas_variants(ctx, options=RunOptions(**OPTS))
    assert [s["status"] for s in variants["samples"]] == ["completa"]

    node.set_automine(False)
    node.set_interval_mining(1000)
    try:
        summaries = []
        for index, stage in ((0, "d1"), (1, "d2")):
            with env.context() as ctx:
                ops.fund(ctx, stage=stage)  # abastecimento do degrau, na véspera da sessão
                summaries.append(run_session(ctx, index, options=RunOptions(**OPTS)))
    finally:
        node.set_interval_mining(0)
        node.set_automine(True)
    for summary in summaries:
        assert not summary["degraded"] and summary["decision_mismatches"] == []
        assert [u["status"] for u in summary["users"]] == ["completo"] * 4
    assert summaries[0]["rule_check"]["outcome"] == "primeira"
    assert summaries[1]["rule_check"]["outcome"] == "igual"

    head = node.rpc("eth_getBlockByNumber", ["latest", False])
    with env.context(execute=False, lock=False) as ctx:
        closing = F.finalize(ctx, finalized_fn=lambda: {"number": int(head["number"], 16), "hash": head["hash"]},
                             out=quiet)
    assert closing["open"] == []
    report = F.verify_evidence(env.network_dir, chain_id=LOCAL)
    assert report.ok, report.problems

    entries = env.entries()
    signed = {}
    for entry in entries:
        if entry["event"] == "SIGNED":
            assert entry["op_id"] not in signed, f"op_id assinado duas vezes: {entry['op_id']}"
            signed[entry["op_id"]] = entry
    receipts = {e["op_id"]: e for e in entries if e["event"] == "RECEIPT"}
    finalized = {e["op_id"] for e in entries if e["event"] == "FINALIZED"}
    for step in env.plan_steps(sessions=(0, 1)):
        op_id = step["op_id"]
        assert receipts[op_id]["status"] == 1, op_id
        assert op_id in finalized
        line = signed[op_id]
        assert line["role"] == step["sender"] and line["function"] == step["function"]
        if step["function"] == "logVerification" and step.get("expected_decision") is not None:
            assert receipts[op_id]["decision"] is step["expected_decision"], op_id
        assert "clock_jump_ms" in receipts[op_id]
    for probe in env.plan["degree0"]["negative_probes"]:
        assert receipts[probe["op_id"]]["status"] == 0 and receipts[probe["op_id"]]["revert_reason"] == "NotAuthorized"
        assert signed[probe["op_id"]]["gas_limit"] == probe["gas_limit"]
    # passo 4 de usuário com titular parte do titular; sem titular, da operadora
    for session in env.plan["sessions"][:2]:
        for user in session["users"]:
            step4 = signed[f"{user['user']}:04"]
            expected = env.wallet.holders[int(user["holder"][-1]) - 1] if user["holder"] else env.wallet.operators[0]
            assert step4["sender"] == expected
    variants_signed = [signed[s["op_id"]] for s in env.plan["degree0"]["gas_variants"][0]["steps"]]
    assert len(variants_signed) == 15 and len({v["variant"] for v in variants_signed}) == 13
    assert all(v["sample"] == 1 for v in variants_signed)
    first_sent = {}
    for entry in entries:
        if entry["event"] == "SENT":
            first_sent.setdefault(entry["op_id"], entry)
    timed = [first_sent[s["op_id"]] for s in env.plan_steps(sessions=(0,))]
    assert all("pause_s" in s and "phase_s" in s and "load_1m" in s for s in timed)
    assert any("heartbeat_ms" in s for s in timed)
    starts = {e["session"]: e for e in entries if e["event"] == "SESSION_START"}
    assert starts["s00"]["stage"] == "d1" and starts["s01"]["stage"] == "d2" and starts["s00"]["index"] == 0
    assert starts["s00"]["code_keccak256"] == record["runtimeCodeKeccak256"] and starts["s00"]["kind"] == "sessao"
    reads = [e for e in entries if e["event"] == "READ"]
    assert len([r for r in reads if r["session"] == "s00"]) == 4 and all(r["record_status"] == "Active" for r in reads)

    # detector de regra por recibo: um passo do aquecimento com 1 de gás a mais muda o vetor
    vector = rule_vector(entries, "s01")
    assert vector == rule_vector(entries, "s00") and len(vector) == 12
    warm_op = env.plan["sessions"][1]["warmup"][0]["steps"][0]["op_id"]
    tampered = [dict(e, gas_used=e["gas_used"] + 1) if e["event"] == "RECEIPT" and e["op_id"] == warm_op else e
                for e in entries]
    assert rule_vector(tampered, "s01") != rule_vector(entries, "s00")
    assert (env.network_dir / "sessoes" / "s00" / "sessao.json").is_file()
    assert (env.network_dir / "sessoes" / "s00" / "preflight.json").is_file()


# ---------------------------------------------------------------------------- --start-at com relógio falso
def _small_doc(root: Path, **extra) -> dict:
    return campaign_doc(root, users_per_session=1, session_times_utc=["12:00", "16:00", "20:00"], session_days=1,
                        spare_sessions=0, read_samples=1, **extra)


def test_start_at_waits_inside_the_window_starts_late_within_tolerance_and_refuses_outside(tmp_path, node):
    env = CampaignEnv(tmp_path / "raiz", node, 240, doc=_small_doc(tmp_path / "raiz"))
    env.deploy(set_balances=True, fund_stages=())
    early = ManualClock(datetime(2026, 11, 24, 11, 50, tzinfo=UTC))
    with env.context() as ctx:
        summary = run_session(ctx, 0, start_at="12:00", options=RunOptions(clock=early, pauses=False, **OPTS))
    assert not summary["degraded"]
    assert sum(early.sleeps) >= 600.0 and early.utcnow() >= datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
    journal = env.journal("s00")
    start = next(e for e in journal if e["event"] == "SESSION_START")
    assert start["start_at"] == "12:00" and start["start_target_utc"] == "2026-11-24T12:00:00Z"
    assert start["start_delay_s"] == 0.0
    note = next(e for e in journal if e["event"] == "NOTE" and e["text"] == "largada")
    assert 0.0 <= note["start_delay_s"] < 1.0
    order = [e["event"] for e in journal]
    assert order.index("PREFLIGHT") < journal.index(note) < order.index("SIGNED")  # pré-voo, espera, envios

    late = ManualClock(datetime(2026, 11, 24, 16, 10, tzinfo=UTC))
    with env.context() as ctx:
        run_session(ctx, 1, start_at="16:00", options=RunOptions(clock=late, pauses=False, **OPTS))
    start = next(e for e in env.journal("s01") if e["event"] == "SESSION_START")
    assert start["start_delay_s"] == pytest.approx(600.0) and late.sleeps == []

    for now in (datetime(2026, 11, 24, 20, 31, tzinfo=UTC), datetime(2026, 11, 24, 19, 29, tzinfo=UTC)):
        with env.context() as ctx, pytest.raises(StartWindowMissed):
            run_session(ctx, 2, start_at="20:00", options=RunOptions(clock=ManualClock(now), **OPTS))
    assert not (env.network_dir / "sessoes" / "s02").exists()  # nada gravado: a sessão vai para a sobressalente
    with env.context() as ctx, pytest.raises(SessionRefusal, match="--resume"):
        run_session(ctx, 0, options=RunOptions(**OPTS))  # sessão já iniciada sem --resume


# ---------------------------------------------------------------------------- sinais e STOP (processo filho)
_CHILD = r"""
import json, sys
from pathlib import Path
from irisauth.chain.wallet import Wallet
from irisauth.testnet import ops
from irisauth.testnet.config import load_config
from irisauth.testnet.session import SessionStopped, run_session

p = json.loads(sys.argv[1])
cfg = load_config(Path(p["config"]), root=Path(p["root"]))
base = p["base"]
wallet = Wallet.for_local_dev(owner_index=base, operator_indices=range(base + 1, base + 5),
                              holder_indices=range(base + 5, base + 8))
plan = json.loads(Path(p["plan"]).read_text(encoding="utf-8"))
code = 0
with ops.open_context(cfg, "local", execute=True, wallet=wallet, network_dir=Path(p["network_dir"]), plan=plan,
                      local_url=p["url"], out=lambda text: print(text, flush=True)) as ctx:
    try:
        run_session(ctx, p["index"])
    except SessionStopped as exc:
        print("PARADO:", exc, flush=True)
        code = 4
sys.exit(code)
"""


@pytest.fixture(scope="module")
def signal_env(tmp_path_factory, node):
    root = tmp_path_factory.mktemp("sinais") / "raiz"
    doc = campaign_doc(root, users_per_session=1, session_times_utc=["00:00", "06:00", "12:00", "18:00"], session_days=1,
                       spare_sessions=0, read_samples=1, pause={"low_s": 20.0, "high_s": 20.001})
    env = CampaignEnv(root, node, 260, doc=doc)
    env.deploy(set_balances=True, fund_stages=())
    plan_file = root / "plano_local.json"
    plan_file.write_text(json.dumps(env.plan), encoding="utf-8")
    env.plan_file = plan_file
    return env


@pytest.mark.parametrize(("index", "how"), [(0, "SIGTERM"), (1, "SIGHUP"), (2, "SIGINT"), (3, "STOP")])
def test_executor_launched_with_sigint_ignored_stops_cleanly(signal_env, index, how):
    env = signal_env
    params = {"config": str(env.root / "testnet_u7.yaml"), "root": str(env.root), "base": 260,
              "plan": str(env.plan_file), "network_dir": str(env.network_dir), "url": env.url, "index": index}
    child_env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"), IRISAUTH_ROOT=str(env.root))
    proc = subprocess.Popen([sys.executable, "-c", _CHILD, json.dumps(params)], cwd=str(env.root), env=child_env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
    journal = env.network_dir / "sessoes" / f"s{index:02d}" / "journal.jsonl"
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if journal.exists() and any(json.loads(line).get("event") == "PREFLIGHT"
                                        for line in journal.read_text(encoding="utf-8").splitlines() if line.strip()):
                break
            assert proc.poll() is None, proc.stdout.read()
            time.sleep(0.2)
        else:
            pytest.fail("o executor não chegou ao pré-voo")
        time.sleep(1.5)  # dentro da pausa de 20 s do primeiro passo
        if how == "STOP":
            (env.network_dir / "STOP").write_text("parar\n", encoding="utf-8")
        else:
            proc.send_signal(getattr(signal, how))
        output, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        (env.network_dir / "STOP").unlink(missing_ok=True)
    assert proc.returncode == 4, output
    events = read_journal(journal)
    stops = [e for e in events if e["event"] == "STOP"]
    assert len(stops) == 1 and stops[0]["source"] == ("arquivo" if how == "STOP" else f"sinal:{how}")
    assert events[-1]["event"] == "SESSION_END" and events[-1]["reason"] == "parada"
    assert not [e for e in events if e["event"] == "SIGNED"]  # parou antes da próxima transação
    assert "PARADO" in output


# ---------------------------------------------------------------------------- linha de comando: código e largada
@pytest.fixture()
def scenario(tmp_path, monkeypatch, no_real_secrets):  # noqa: F811 - fixture do vigia
    made = Scenario(tmp_path, monkeypatch, no_real_secrets)
    try:
        yield made
    finally:
        made.close()


def _frozen_with_addendum(scenario: Scenario, monkeypatch) -> Path:
    scenario.prepared(freeze=False)
    monkeypatch.setenv("IRISAUTH_CODE_ID", "codigo-a")
    scenario.ok("freeze")
    record = scenario.root / "area" / "deployments" / "hoodi.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"address": "0x" + "22" * 20, "owner": scenario.wallet.owner}), encoding="utf-8")
    scenario.ok("freeze", "--network", "hoodi")
    return scenario.root / "area" / "results"


def _hhmm(delta_min: float = 0.0) -> str:
    return (datetime.now(UTC) + timedelta(minutes=delta_min)).strftime("%H:%M")


def test_session_with_another_code_id_requires_code_change_and_writes_the_deviation(scenario, monkeypatch):
    results = _frozen_with_addendum(scenario, monkeypatch)
    monkeypatch.setenv("IRISAUTH_CODE_ID", "codigo-b")
    stop = results / "hoodi" / "STOP"
    stop.write_text("parar antes de enviar\n", encoding="utf-8")
    deviations = results / "DESVIOS.md"
    before = deviations.read_text(encoding="utf-8") if deviations.exists() else ""
    code, _out, err = scenario.execute("session", "--index", "0", "--start-at", _hhmm())
    assert code == 2 and "--code-change" in err
    assert (deviations.read_text(encoding="utf-8") if deviations.exists() else "") == before
    code, out, err = scenario.execute("session", "--index", "0", "--start-at", _hhmm(), "--code-change",
                                      "correção do executor depois do congelamento")
    assert code == 4, (out, err)  # passou a trava A19; parou no arquivo STOP antes de qualquer envio
    text = deviations.read_text(encoding="utf-8")
    assert "[code_change] correção do executor depois do congelamento" in text
    assert "codigo-a" in text and "codigo-b" in text
    events = read_journal(results / "hoodi" / "sessoes" / "s00" / "journal.jsonl")
    names = [e["event"] for e in events]
    assert names[:2] == ["SESSION_START", "CODE_CHANGE"] and "STOP" in names and names[-1] == "SESSION_END"
    change = events[1]
    assert change["old_code_id"] == "codigo-a" and change["new_code_id"] == "codigo-b"
    assert events[0]["code_id"] == "codigo-b" and events[0]["kind"] == "sessao"
    assert scenario.net.sent() == 0


def test_session_outside_the_start_window_is_refused_with_a_deviation_line(scenario, monkeypatch):
    results = _frozen_with_addendum(scenario, monkeypatch)
    code, _out, err = scenario.execute("session", "--index", "0", "--start-at", _hhmm(120))
    assert code == 2 and "sobressalente" in err
    text = (results / "DESVIOS.md").read_text(encoding="utf-8")
    assert "[largada_fora_da_janela]" in text
    assert not (results / "hoodi" / "sessoes" / "s00").exists() and scenario.net.sent() == 0
    code, _out, err = scenario.execute("session", "--index", "0")
    assert code == 2 and "--start-at" in err  # sessão cronometrada não larga sem a hora marcada
    assert HOODI == scenario.cfg().network("hoodi").chain_id
