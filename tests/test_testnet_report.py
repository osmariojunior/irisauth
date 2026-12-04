"""Testes do relatório da testnet (``irisauth.testnet.report``): puros, sem rede e sem nó.

Cobrem (seção 7.2 do projeto): linhas a partir de ``tests/data/testnet_journal_exemplo.jsonl``;
cada marca X1 a X9; censura; bootstrap reprodutível; H1 verdadeiro, falso e indeterminado, por
(passo ou variante, papel), com as 15 variantes; gás líquido (dos campos do diário e do bruto
assinado); espera de chegada aleatória; tabelas em Markdown e LaTeX; nenhuma coluna ``tps``;
conferência cruzada com ``gas.json`` recalculando o calldata pela receita ``idRecipe``; importar o
módulo não carrega ``irisauth.mvp`` nem ``irisauth.experiments``. Lote C: H1 dos braços locais sem
o bloco de variantes; agrupamento por (rodada, identificador); sessões de operação fora das
estatísticas de sessão e de X3; X2 por ``SENT.rpc_error``; desvio SNTP das linhas ``CLOCK``; fase
na grade do minerador local; decisão tirada do recibo bruto ou indeterminada.

As campanhas sintéticas são escritas em ``tmp_path`` com linhas que passam pelo validador do
diário (``validate_entry``); nada é lido de ``results/`` nem de ``secrets/``.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from eth_utils import keccak

from irisauth.chain.journal import scan_journal, validate_entry
from irisauth.testnet import report as R
from testnet_guard import REPO_ROOT, loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

EXAMPLE = REPO_ROOT / "tests" / "data" / "testnet_journal_exemplo.jsonl"
GAS_JSON = REPO_ROOT / "blockchain" / "reports" / "gas.json"

OPERATOR = "0x" + "a1" * 20
OWNER = "0x" + "b2" * 20
HOLDER = "0x" + "c3" * 20
CONTRACT = "0x" + "d4" * 20
CODE = "0x" + "ee" * 32
CALLDATA_BYTES = {"registerTemplate": 100, "logVerification": 100, "revokeTemplate": 36,
                  "reissueTemplate": 68, "setOperator": 68}
STEP_NET = {1: 73_000, 2: 10_800, 3: 8_650, 4: 13_000, 5: 8_700, 6: 8_700, 7: 39_000, 8: 10_800,
            9: 8_650, 10: 10_800, 11: 39_000, 12: 10_800}
HOLDER_REVOKE_NET = 11_000
OPERATIONS = {"registerTemplate": "register", "logVerification": "log_verification", "revokeTemplate": "revoke",
              "reissueTemplate": "reissue", "setOperator": "set_operator"}
BASE_WALL = 1_795_521_600_000_000_000


# ---------------------------------------------------------------------------- campanha sintética
def _tx_hash(text: str) -> str:
    return "0x" + keccak(text=text).hex()


def _cost(n_bytes: int, zeros: int) -> int:
    return 4 * zeros + 16 * (n_bytes - zeros)


class _Journal:
    """Escreve linhas válidas pelo esquema do diário (envelope completo, ``seq`` sem lacuna)."""

    def __init__(self, session: str, wall0: int) -> None:
        self.session, self.seq, self.wall = session, 0, wall0
        self.entries: list[dict] = []

    def add(self, event: str, op_id: str | None = None, *, advance_s: float = 1.0, **data) -> dict:
        self.seq += 1
        self.wall += int(advance_s * 1e9)
        entry = {"v": 1, "seq": self.seq, "session": self.session, "event": event, "op_id": op_id,
                 "ts": datetime.fromtimestamp(self.wall / 1e9, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
                 "wall_ns": self.wall, "mono_ns": self.seq * 10**9, **data}
        assert validate_entry(entry) == [], validate_entry(entry)
        self.entries.append(entry)
        return entry

    def write(self, env_dir: Path) -> Path:
        directory = env_dir / "sessoes" / self.session
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "journal.jsonl"
        path.write_text("".join(json.dumps(e) + "\n" for e in self.entries), encoding="utf-8")
        return directory


def _op(j: _Journal, op_id: str, *, function: str, role: str, sender: str, nonce: int, net: int, timed: bool,
        rng: random.Random, local: bool, step: int | None = None, variant: str | None = None, sample: int | None = None,
        warmup: bool = False, expected: bool | None = None, block: int = 1000, expect_revert: str | None = None,
        marks: list | None = None, max_gap_ms: float = 600.0, extra_receipt: dict | None = None,
        decision: bool | None = None, fin: bool = True, extra_sent: dict | None = None) -> int:
    n_bytes = CALLDATA_BYTES[function]
    zeros = 4 + nonce % 5
    tx = _tx_hash(op_id)
    signed = dict(operation=OPERATIONS[function], sender=sender, nonce=nonce, tx_hash=tx, to=CONTRACT, value_wei=0,
                  gas_limit=net + 60_000, max_fee_per_gas_wei=3_000_000_000, max_priority_fee_per_gas_wei=10**9,
                  chain_id=31337 if local else 560048, function=function, role=role, timed=timed, warmup=warmup,
                  calldata_bytes=n_bytes, calldata_zero_bytes=zeros, sign_ms=1.5, base_fee_wei=10**9)
    for name, value in (("step", step), ("variant", variant), ("sample", sample), ("expect_revert", expect_revert),
                        ("expected_decision", expected), ("user", "0x" + keccak(text=op_id.split(":")[1]).hex())):
        if value is not None:
            signed[name] = value
    j.add("SIGNED", op_id, **signed)
    phase = rng.uniform(0.0, 12.0)
    if local:
        inc, k = rng.uniform(5.0, 40.0), 1
    else:
        k = 2 if rng.random() < 0.15 else 1
        inc = (12.0 - phase) * 1000.0 + (k - 1) * 12_000.0 + rng.uniform(300.0, 900.0)
    t0 = j.wall + 10**8
    j.add("SENT", op_id, tx_hash=tx, attempt=1, endpoint="127.0.0.1" if local else "ethereum-hoodi-rpc.publicnode.com",
          t0_wall_ns=t0, sub_ms=2.0 if local else 185.0, pause_s=0.0 if local else phase, phase_s=phase,
          **(extra_sent or {}))
    status = 0 if expect_revert else 1
    receipt = dict(tx_hash=tx, status=status, gas_used=net + _cost(n_bytes, zeros) if status else 27_000,
                   effective_gas_price_wei=2 * 10**9, block_number=block, block_hash=_tx_hash(f"bloco:{block}"),
                   block_timestamp=int(t0 / 1e9 + inc / 1000.0), inc_ms=inc, k_slot=k, chain_delta_ms=inc - 400.0,
                   d_obs_ms=400.0, polls=3, max_poll_gap_ms=max_gap_ms,
                   decision=decision if decision is not None else expected, marks=marks or [])
    if expect_revert:
        receipt["revert_reason"] = expect_revert
    receipt.update(extra_receipt or {})
    j.add("RECEIPT", op_id, advance_s=max(0.001, inc / 1000.0), **receipt)
    if fin and not local and timed:
        j.add("FINALIZED", op_id, tx_hash=tx, block_number=block, block_hash=_tx_hash(f"bloco:{block}"),
              finalized_number=(block // 32 + 2) * 32, fin_ms=900_000.0 + rng.uniform(0, 60_000))
    return block + 1


def write_campaign(results: Path, name: str, *, sessions: int = 2, users: int = 4, seed: int = 1,
                   variants: dict | None = None, gas_offsets: dict | None = None, rules: str = "osaka",
                   warmup_net_changes_in: int | None = None, code: str = CODE, degraded_session: int | None = None,
                   drop_variant: tuple | None = None, degree0_variants: bool = True) -> Path:
    """Campanha miniatura: sessão d0 (implantação, 15 variantes x 2, 2 sondas) e ``sessions`` sessões de ``users``.

    Com ``degree0_variants=False`` a sessão d0 fica sem o bloco de variantes (como os braços locais
    além de ``local-auto``, por desenho).
    """
    local = name.startswith("local-")
    env_dir = results / "local" / name if local else results / name
    rng = random.Random(seed)
    offsets = gas_offsets or {}
    variants = variants if variants is not None else {}
    wall = BASE_WALL
    block = 1_000
    nonce = 0
    # Sessão do degrau 0.
    j = _Journal(f"{name}-d0", wall)
    j.add("SESSION_START", network=name, chain_id=31337 if local else 560048, rules=rules, code_keccak256=code,
          receipt_poll_ms=2.0 if local else 500.0, stage="d0", code_id="c0de")
    j.add("PREFLIGHT", ok=True, checks={"missed_slot_baseline": 0.1})
    j.add("SIGNED", "deploy", operation="deploy", sender=OWNER, nonce=0, tx_hash=_tx_hash(name + "deploy"), to=None,
          value_wei=0, gas_limit=1_500_000, max_fee_per_gas_wei=3 * 10**9, max_priority_fee_per_gas_wei=10**9,
          chain_id=31337 if local else 560048, role="owner", timed=False, calldata_bytes=3383, calldata_zero_bytes=383)
    j.add("RECEIPT", "deploy", tx_hash=_tx_hash(name + "deploy"), status=1, gas_used=764_669,
          effective_gas_price_wei=2 * 10**9, block_number=block, block_hash=_tx_hash(f"bloco:{block}"))
    block += 1
    for (variant, function, role) in (R.GAS_VARIANTS if degree0_variants else ()):
        if drop_variant == (variant, role):
            continue
        net = variants[(variant, role)] + offsets.get(("variante", variant, role), 0)
        for sample in range(2):
            nonce += 1
            sender = {"owner": OWNER, "holder": HOLDER}.get(role, OPERATOR)
            block = _op(j, f"{name}-d0:v{variant}:{role}:{sample}", function=function, role=role if role != "operator" else "operator1",
                        sender=sender, nonce=nonce, net=net, timed=False, rng=rng, local=local, variant=variant,
                        sample=sample, block=block)
    for probe in range(2):
        nonce += 1
        block = _op(j, f"{name}-d0:probe:{probe}", function="registerTemplate", role="holder3", sender=HOLDER,
                    nonce=nonce, net=0, timed=False, rng=rng, local=local, expect_revert="NotAuthorized", block=block)
    j.add("SESSION_END", reason="ok")
    j.write(env_dir)
    wall = j.wall + 3_600 * 10**9
    for s in range(sessions):
        sid = f"{name}-s{s:02d}"
        j = _Journal(sid, wall)
        j.add("SESSION_START", network=name, chain_id=31337 if local else 560048, rules=rules, code_keccak256=code,
              receipt_poll_ms=2.0 if local else 500.0, stage="d1", index=s, code_id="c0de",
              config_sha256="ab" * 32, endpoints={"send": "127.0.0.1" if local else "ethereum-hoodi-rpc.publicnode.com"})
        j.add("PREFLIGHT", ok=True, checks={"missed_slot_baseline": 0.1})
        for u in range(users + 1):
            warm = u == 0
            with_holder = u % 2 == 1
            for step, _n, function, expected in R.LIFECYCLE_STEPS:
                nonce += 1
                role = "holder1" if (step == 4 and with_holder) else "operator1"
                net = HOLDER_REVOKE_NET if role == "holder1" else STEP_NET[step]
                net += offsets.get(("passo", step, R.role_class(role)), 0)
                if warm and warmup_net_changes_in == s and step == 1:
                    net += 100
                block = _op(j, f"{sid}:u{u:02d}:{step:02d}", function=function, role=role,
                            sender=HOLDER if role == "holder1" else OPERATOR, nonce=nonce, net=net, timed=not warm,
                            rng=rng, local=local, step=step, warmup=warm, expected=expected, block=block)
        j.add("RPC_FLOOR", ms=180.0 if not local else 1.0, endpoint="127.0.0.1")
        j.add("READ", f"{sid}:u01:read", ms=210.0, block_number=block, user="0x" + "77" * 32, function="getRecord")
        j.add("SESSION_END", reason="ok", degraded=degraded_session == s)
        directory = j.write(env_dir)
        if not local:
            stamps = [1_795_000_000 + 12 * i for i in range(30) if i != 10]
            with open(directory / "slots.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["number", "timestamp"])
                for i, stamp in enumerate(stamps):
                    writer.writerow([5000 + i, stamp])
            (directory / "rpc.jsonl").write_text(
                "".join(json.dumps({"kind": "request", "host": "h", "method": "eth_chainId", "outcome": "ok"}) + "\n"
                        for _ in range(20)), encoding="utf-8")
        wall = j.wall + 3_600 * 10**9
    deployment = {"address": CONTRACT, "runtimeCodeKeccak256": code, "chainId": 31337 if local else 560048}
    (env_dir / "implantacao.json").write_text(json.dumps(deployment), encoding="utf-8")
    return env_dir


@pytest.fixture(scope="module")
def gas_report() -> dict:
    return json.loads(GAS_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def variant_net(gas_report) -> dict:
    """Gás líquido das 15 variantes, tirado do próprio ``gas.json`` (a conferência cruzada fecha)."""
    computed = R.gas_json_net(gas_report)
    return {(v, role): computed[("variante", v, role)]["net"][0] for v, _f, role in R.GAS_VARIANTS}


def _example_rows() -> dict[str, dict]:
    entries, problems = scan_journal(EXAMPLE)
    assert problems == []
    return {row["op_id"]: row for row in R.build_operations(entries, environment="hoodi")}


# ---------------------------------------------------------------------------- importação
def test_import_does_not_load_mvp_experiments_or_matplotlib():
    code = ("import sys; import irisauth.testnet.report; "
            "bad = sorted(m for m in sys.modules if m.startswith(('irisauth.mvp', 'irisauth.experiments', "
            "'irisauth.config', 'matplotlib', 'web3', 'tensorflow'))); print(repr(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=REPO_ROOT)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_only_describe_latency_comes_from_outside_the_chain_layer():
    source = Path(R.__file__).read_text(encoding="utf-8")
    imports = re.findall(r"^from (irisauth\.\S+) import (.+)$", source, flags=re.MULTILINE)
    outside = [(mod, names) for mod, names in imports if not mod.startswith(("irisauth.chain.", "irisauth.testnet."))]
    assert outside == [("irisauth.metrics.stats", "describe_latency")]
    assert "e2_common" not in "".join(m for m, _ in imports)


# ---------------------------------------------------------------------------- linhas do exemplo
def test_rows_from_example_journal_and_marks():
    rows = _example_rows()
    assert set(rows) == {
        "hoodi-s00:w00:01", "hoodi-s00:u01:02", "hoodi-s00:u01:03", "hoodi-s00:u01:04", "hoodi-s00:u02:01",
        "hoodi-s00:u03:02", "hoodi-fund:d1:operator1", "hoodi-s00:u04:01",
        "burn:0xbb9c99959d8d491ABD4fffB39D61123eE88088F2:45",
    }
    assert rows["hoodi-s00:w00:01"]["marks"] == ["X5"]
    assert rows["hoodi-s00:w00:01"]["gas_net"] == 94_811 - (4 * 33 + 16 * 67)
    assert rows["hoodi-s00:u01:02"]["marks"] == ["X6"]
    assert rows["hoodi-s00:u01:02"]["block_number"] == 1_532_010          # inclusão definitiva (FINALIZED)
    assert rows["hoodi-s00:u01:02"]["fin_ms"] == 930_000.0
    assert rows["hoodi-s00:u01:03"]["marks"] == ["X2"] and rows["hoodi-s00:u01:03"]["attempts"] == 2
    assert rows["hoodi-s00:u01:04"]["marks"] == ["X1"]
    assert rows["hoodi-s00:u01:04"]["replaced"] and rows["hoodi-s00:u01:04"]["censored"]
    assert math.isinf(rows["hoodi-s00:u01:04"]["latency_ms"])           # a substituta não entra na amostra
    assert rows["hoodi-s00:u01:04"]["tx_hash"].startswith("0xfac96e")   # recibo da substituta
    assert rows["hoodi-s00:u02:01"]["marks"] == ["X4"] and rows["hoodi-s00:u02:01"]["in_latency"]  # mantida na latência
    assert rows["hoodi-s00:u03:02"]["marks"] == ["X9"] and not rows["hoodi-s00:u03:02"]["in_latency"]
    assert rows["hoodi-s00:u04:01"]["burned"] and not rows["hoodi-s00:u04:01"]["in_latency"]
    assert rows["hoodi-fund:d1:operator1"]["fee_wei"] == 21_000 * 900_000_000
    assert rows["hoodi-s00:u01:02"]["t0_utc"].endswith("Z")
    in_latency = sorted(op for op, row in rows.items() if row["in_latency"])
    assert in_latency == ["hoodi-s00:u01:02", "hoodi-s00:u01:03", "hoodi-s00:u01:04", "hoodi-s00:u02:01"]


def test_example_decisions_conform():
    rows = _example_rows()
    assert rows["hoodi-s00:u01:02"]["conforme"] is True        # passo 2: aceita, esperada aceita
    assert rows["hoodi-s00:u01:03"]["conforme"] is True        # passo 3: rejeitada, esperada rejeitada
    assert rows["hoodi-s00:u02:01"]["conforme"] is False       # status 0 fora de sonda (X4)
    assert rows["hoodi-s00:u04:01"]["conforme"] is None        # nunca minerada


# ---------------------------------------------------------------------------- marcas de sessão e de estrato
def _session_env(tmp_path: Path, entries: list[dict], sid: str) -> R.Environment:
    directory = tmp_path / "hoodi" / "sessoes" / sid
    directory.mkdir(parents=True, exist_ok=True)
    return R.Environment(name="hoodi", directory=tmp_path / "hoodi", kind="publica", entries=entries,
                         session_dirs={sid: directory})


def _one_session(sid: str = "hoodi-s00", *, end: dict | None = None, preflight_checks: dict | None = None,
                 gap_s: float = 1.0) -> list[dict]:
    j = _Journal(sid, BASE_WALL)
    j.add("SESSION_START", network="hoodi", chain_id=560048, rules="osaka")
    j.add("PREFLIGHT", ok=True, checks=preflight_checks or {})
    rng = random.Random(3)
    block = _op(j, f"{sid}:u01:02", function="logVerification", role="operator1", sender=OPERATOR, nonce=1, net=10_800,
                timed=True, rng=rng, local=False, step=2, expected=True)
    j.add("NOTE", text="pausa", advance_s=gap_s)
    _op(j, f"{sid}:u01:03", function="logVerification", role="operator1", sender=OPERATOR, nonce=2, net=8_650,
        timed=True, rng=rng, local=False, step=3, expected=False, block=block)
    j.add("SESSION_END", reason="ok", **(end or {}))
    return j.entries


@pytest.mark.parametrize("case", ["executor", "rpc", "interrupcao", "finalidade", "slots", "sa"])
def test_x3_degraded_session(tmp_path, case):
    sid = "hoodi-s00"
    entries = _one_session(
        sid,
        end={"degraded": True} if case == "executor" else None,
        preflight_checks={"finality_gap_blocks": 200} if case == "finalidade" else (
            {"missed_slot_baseline": 0.01} if case == "slots" else {}),
        gap_s=2_000.0 if case == "interrupcao" else 1.0,
    )
    env = _session_env(tmp_path, entries, sid)
    directory = env.session_dirs[sid]
    errors = 2 if case == "rpc" else 0
    (directory / "rpc.jsonl").write_text("".join(
        json.dumps({"kind": "request", "outcome": "RpcTransportError" if i < errors else "ok"}) + "\n"
        for i in range(20)), encoding="utf-8")
    stamps = [1_795_000_000 + 12 * i for i in range(20) if case != "slots" or i not in (3, 7, 11)]
    with open(directory / "slots.csv", "w", newline="", encoding="utf-8") as handle:
        handle.write("number,timestamp\n" + "".join(f"{100 + i},{s}\n" for i, s in enumerate(stamps)))
    rows = R.build_operations(env.entries, environment="hoodi")
    sessions = R.summarize_sessions(env, rows)
    assert len(sessions) == 1
    if case == "sa":
        assert not sessions[0]["degradada"] and not any(r["X3"] for r in rows)
    else:
        assert sessions[0]["degradada"], sessions[0]["motivos_degradacao"]
        assert all(r["X3"] for r in rows) and all("X3" in r["marks"] for r in rows)
        assert all(r["in_latency"] for r in rows)                   # X3 fica na análise primária
        assert R.latency_rows(rows, sensitivity="sessoes_sas") == []


def test_x7_flag_and_exclusion():
    rng = random.Random(5)
    j = _Journal("hoodi-s00", BASE_WALL)
    _op(j, "hoodi-s00:u01:02", function="logVerification", role="operator1", sender=OPERATOR, nonce=1, net=10_800,
        timed=True, rng=rng, local=False, step=2, expected=True, max_gap_ms=3_000.0)
    _op(j, "hoodi-s00:u01:03", function="logVerification", role="operator1", sender=OPERATOR, nonce=2, net=8_650,
        timed=True, rng=rng, local=False, step=3, expected=False, max_gap_ms=13_000.0)
    _op(j, "hoodi-s00:u01:05", function="logVerification", role="operator1", sender=OPERATOR, nonce=3, net=8_700,
        timed=True, rng=rng, local=False, step=5, expected=False, extra_receipt={"clock_jump_ms": 1_500.0})
    _op(j, "hoodi-s00:u01:06", function="logVerification", role="operator1", sender=OPERATOR, nonce=4, net=8_700,
        timed=True, rng=rng, local=False, step=6, expected=False, extra_receipt={"suspended": True})
    rows = {r["op_id"]: r for r in R.build_operations(j.entries, environment="hoodi")}
    flagged, excluded = rows["hoodi-s00:u01:02"], rows["hoodi-s00:u01:03"]
    assert flagged["X7"] and flagged["in_latency"]                    # marcada e mantida (limite superior)
    assert excluded["X7"] and not excluded["in_latency"] and "X7" in excluded["latency_exclusion"]
    assert excluded["gas_net"] == 8_650                               # mantida no gás
    assert rows["hoodi-s00:u01:05"]["X7"] and rows["hoodi-s00:u01:05"]["in_latency"]
    assert rows["hoodi-s00:u01:06"]["X7"] and not rows["hoodi-s00:u01:06"]["in_latency"]
    assert [r["op_id"] for r in R.latency_rows(list(rows.values()), sensitivity="sem_X7")] == []
    groups = R.gas_groups(list(rows.values()))
    assert groups[("passo", 3, "operator")] == [8_650]


def test_x8_new_stratum_when_warmup_gas_changes(tmp_path, variant_net):
    write_campaign(tmp_path, "hoodi", sessions=3, users=2, variants=variant_net, warmup_net_changes_in=2)
    env = R.load_environment(tmp_path, "hoodi")
    result = R.analyze_environment(env, exclusions=R.Exclusions(), analysis=R.Analysis(n_boot=50))
    by_session = {s["sessao"]: s["estrato"] for s in result["sessions"]}
    assert by_session == {"hoodi-d0": 1, "hoodi-s00": 1, "hoodi-s01": 1, "hoodi-s02": 2}
    assert len(result["strata"]) == 2 and set(result["stats"]) == {1, 2}
    for row in result["rows"]:
        assert row["X8"] == (row["sessao"] == "hoodi-s02")
    assert all(r["estrato"] == 2 for r in R.latency_rows(result["rows"], stratum=2))


def test_x8_rules_or_code_change_opens_stratum(tmp_path, variant_net):
    write_campaign(tmp_path, "hoodi", sessions=1, users=1, variants=variant_net)
    env = R.load_environment(tmp_path, "hoodi")
    rows = R.build_operations(env.entries, environment="hoodi")
    sessions = R.summarize_sessions(env, rows)
    sessions[-1]["regras"] = "amsterdam"
    strata = R.assign_strata(sessions, rows)
    assert [s["id"] for s in strata] == [1, 2]
    sessions = R.summarize_sessions(env, rows)
    sessions[-1]["code_keccak256"] = "0x" + "01" * 32
    assert len(R.assign_strata(sessions)) == 2


# ---------------------------------------------------------------------------- censura e bootstrap
def test_censoring_in_quantiles_and_formatting():
    values = [1000.0 * i for i in range(1, 10)] + [math.inf]
    summary = R.latency_summary(values)
    assert summary["n"] == 10 and summary["censored"] == 1
    assert summary["median"] == pytest.approx(5_500.0)
    assert math.isinf(summary["p95"]) and math.isinf(summary["max"])
    assert summary["mean_uncensored"] == pytest.approx(5_000.0)       # complemento, só das não censuradas
    assert R.fmt_seconds(summary["p95"]) == "> 600"
    assert R.fmt_seconds(summary["median"]) == "5,50"
    assert R.quantile([math.inf, math.inf], 0.5) == math.inf
    assert R.quantile([1.0, 3.0], 0.5) == pytest.approx(2.0)
    assert math.isnan(R.quantile([], 0.5))


def test_bootstrap_is_reproducible_and_stratified():
    rng = random.Random(9)
    groups = {f"s{i}": [rng.uniform(2_000, 14_000) for _ in range(25)] + ([math.inf] if i == 0 else [])
              for i in range(4)}
    first = R.bootstrap_quantile_ci(groups, n_boot=1_234, seed=7, chunk=500)
    again = R.bootstrap_quantile_ci(groups, n_boot=1_234, seed=7, chunk=500)
    other = R.bootstrap_quantile_ci(groups, n_boot=1_234, seed=8, chunk=500)
    assert first == again and first != other
    pooled = [v for g in groups.values() for v in g]
    lo, hi = first[0.5]
    assert lo <= R.quantile(pooled, 0.5) <= hi
    assert first[0.95][0] <= first[0.95][1]
    cluster = R.bootstrap_quantile_ci(groups, n_boot=300, seed=7, mode="cluster")
    assert cluster == R.bootstrap_quantile_ci(groups, n_boot=300, seed=7, mode="cluster")
    with pytest.raises(ValueError):
        R.bootstrap_quantile_ci(groups, n_boot=10, mode="outro")
    empty = R.bootstrap_quantile_ci({}, n_boot=10)
    assert all(math.isnan(v) for pair in empty.values() for v in pair)


# ---------------------------------------------------------------------------- gás líquido e H1
def test_net_gas_from_journal_fields_and_from_raw():
    assert R.net_gas(32_991, calldata_bytes=100, calldata_zero_bytes=35) == (32_991 - (4 * 35 + 16 * 65), 4 * 35 + 16 * 65)
    data = "0x" + "00" * 3 + "ff" * 5
    assert R.net_gas(21_100, calldata_hex=data) == (21_100 - (12 + 80), 92)
    assert R.net_gas(None, calldata_bytes=4, calldata_zero_bytes=0) == (None, 64)

    import rlp

    payload = bytes.fromhex("12345678" + "00" * 31 + "01")
    fields = [560048, 7, 10**9, 3 * 10**9, 50_000, bytes.fromhex("d4" * 20), 0, payload, [], 1, 2, 3]
    raw = "0x02" + rlp.encode(fields).hex()
    assert R.calldata_from_raw(raw) == "0x" + payload.hex()
    assert R.calldata_from_raw("0x01abcd") is None and R.calldata_from_raw("0xzz") is None

    j = _Journal("hoodi-s00", BASE_WALL)
    tx = _tx_hash("raw")
    j.add("SIGNED", "hoodi-s00:u01:02", operation="log_verification", sender=OPERATOR, nonce=7, tx_hash=tx, to=CONTRACT,
          value_wei=0, gas_limit=50_000, max_fee_per_gas_wei=3 * 10**9, max_priority_fee_per_gas_wei=10**9,
          chain_id=560048, function="logVerification", role="operator1", step=2, timed=True)
    j.add("RECEIPT", "hoodi-s00:u01:02", tx_hash=tx, status=1, gas_used=40_000, effective_gas_price_wei=10**9,
          block_number=1, block_hash=_tx_hash("b"))
    (row,) = R.build_operations(j.entries, environment="hoodi", raw_txs={tx: raw})
    zeros = payload.count(0)
    assert row["calldata_bytes"] == len(payload) and row["calldata_zero_bytes"] == zeros
    assert row["gas_net"] == 40_000 - (4 * zeros + 16 * (len(payload) - zeros))


def test_role_class():
    assert R.role_class("operator1") == "operator"
    assert R.role_class("holder3") == "holder"
    assert R.role_class("owner") == "owner"
    assert R.role_class(None) is None


def _groups(variant_net, *, offset: dict | None = None, drop: tuple | None = None) -> dict:
    groups = {("passo", step, "operator"): [net] * 3 for step, net in STEP_NET.items()}
    groups[("passo", 4, "holder")] = [HOLDER_REVOKE_NET] * 2
    for (variant, role), net in variant_net.items():
        if drop == (variant, role):
            continue
        groups[("variante", variant, role)] = [net] * 3
    for key, delta in (offset or {}).items():
        groups[key] = [v + delta for v in groups[key]]
    return groups


def test_h1_requires_the_15_variants(variant_net):
    keys = R.required_variant_keys()
    assert len(keys) == 15 and len(set(keys)) == 15
    assert {k[2] for k in keys} == {"operator", "owner", "holder"}
    reference = _groups(variant_net)
    result = R.h1_test(_groups(variant_net), reference)
    assert result["verdict"] is True
    assert result["n_pairs"] == 12 + 1 + 15 and result["n_equal"] == result["n_pairs"]


def test_h1_false_on_any_difference(variant_net):
    reference = _groups(variant_net)
    target = _groups(variant_net, offset={("variante", "revokeTemplate_by_holder", "holder"): 1})
    result = R.h1_test(target, reference)
    assert result["verdict"] is False and result["n_different"] == 1
    (diff,) = [p for p in result["pairs"] if p["equal"] is False]
    assert (diff["kind"], diff["key"], diff["role"], diff["difference"]) == ("variante", "revokeTemplate_by_holder", "holder", 1)
    # dois valores distintos onde a referência tem um também é diferença
    target = _groups(variant_net)
    target[("passo", 2, "operator")] = [10_800, 10_812]
    assert R.h1_test(target, reference)["verdict"] is False


def test_h1_undetermined_when_a_pair_is_missing(variant_net):
    reference = _groups(variant_net)
    result = R.h1_test(_groups(variant_net, drop=("setOperator_deauthorize", "owner")), reference)
    assert result["verdict"] is None and result["n_missing"] == 1
    assert R.h1_test({}, {})["verdict"] is None


def test_gas_groups_leave_out_probes_x4_transfers(variant_net, tmp_path):
    write_campaign(tmp_path, "local-auto", sessions=1, users=2, variants=variant_net)
    env = R.load_environment(tmp_path, "local-auto")
    rows = R.build_operations(env.entries, environment="local-auto")
    groups = R.gas_groups(rows)
    assert ("implantacao", "deploy", "owner") in groups
    assert not any(k[1] == "registerTemplate" and k[2] == "holder" for k in groups)      # sondas fora
    for (variant, role), net in variant_net.items():
        assert set(groups[("variante", variant, role)]) == {net}
    assert set(groups[("passo", 1, "operator")]) == {STEP_NET[1]}                       # aquecimento entra no gás
    assert set(groups[("passo", 4, "holder")]) == {HOLDER_REVOKE_NET}


# ---------------------------------------------------------------------------- gas.json
def test_gas_json_net_is_constant_per_scenario(gas_report):
    computed = R.gas_json_net(gas_report)
    assert len(computed) >= 23
    assert all(item["constant"] for item in computed.values()), [k for k, v in computed.items() if not v["constant"]]
    keys = {(k[1], k[2]) for k in computed}
    for variant, _function, role in R.GAS_VARIANTS:
        assert (variant, role) in keys
    calldata = R._gas_json_calldata("registerTemplate_with_holder", "operator", 0, gas_report["accounts"]["holder"])
    assert len(bytes.fromhex(calldata[2:])) == 100
    assert calldata[2:10] == keccak(text="registerTemplate(bytes32,bytes32,address)")[:4].hex()


def test_gas_json_cross_check_against_local_auto(gas_report):
    computed = R.gas_json_net(gas_report)
    reference = {key: list(item["net"]) * 3 for key, item in computed.items()}
    agree = R.cross_check_gas_json(gas_report, reference)
    assert agree["all_constant"] and agree["agrees"] is True and agree["n_compared"] == len(computed)
    key = ("variante", "logVerification_accepted", "operator")
    reference[key] = [reference[key][0] + 4]
    disagree = R.cross_check_gas_json(gas_report, reference)
    assert disagree["agrees"] is False
    assert [r["scenario"] for r in disagree["rows"] if r["equal"] is False] == ["logVerification_accepted"]
    assert R.cross_check_gas_json(gas_report)["agrees"] is None          # sem local-auto: só a constância


def test_gas_json_detects_a_sample_that_is_not_calldata(gas_report):
    tampered = copy.deepcopy(gas_report)
    tampered["operations"]["revokeTemplate"]["samples"][3] += 7
    computed = R.gas_json_net(tampered)
    assert computed[("variante", "revokeTemplate", "operator")]["constant"] is False
    assert R.cross_check_gas_json(tampered)["all_constant"] is False
    with pytest.raises(R.ReportError):
        R.gas_json_net({"schema": "outro"})


def test_hardhat_accounts_order_matches_wallet_and_gas_json(gas_report):
    from irisauth.chain.wallet import hardhat_dev_addresses

    assert set(R._HARDHAT_ACCOUNTS) == set(hardhat_dev_addresses()) and len(R._HARDHAT_ACCOUNTS) == 20
    assert R._HARDHAT_ACCOUNTS[0] == gas_report["accounts"]["owner"]
    assert R._HARDHAT_ACCOUNTS[1] == gas_report["accounts"]["operator"]
    assert R._HARDHAT_ACCOUNTS[gas_report["accounts"]["holderAccountIndex"]] == gas_report["accounts"]["holder"]


# ---------------------------------------------------------------------------- slots, k_slot, finalização, decisões
def test_arrival_wait_from_slot_registry():
    regular = R.arrival_wait([12.0] * 10)
    assert regular["mean_s"] == pytest.approx(6.0) and regular["median_s"] == pytest.approx(6.0, abs=1e-9)
    assert regular["p95_s"] == pytest.approx(11.4, abs=1e-9) and regular["missed_slots"] == 0
    missed = R.arrival_wait([12.0, 24.0, 12.0])
    assert missed["mean_s"] == pytest.approx(9.0)                 # Σ g² / (2 Σ g) = 864 / 96
    assert missed["median_s"] == pytest.approx(8.0, abs=1e-9)
    assert missed["p95_s"] == pytest.approx(21.6, abs=1e-9)
    assert missed["missed_slots"] == 1 and missed["slots"] == 4
    assert R.arrival_wait([])["mean_s"] is None


def test_kslot_finality_and_decisions(tmp_path, variant_net):
    write_campaign(tmp_path, "hoodi", sessions=2, users=3, variants=variant_net, seed=4)
    env = R.load_environment(tmp_path, "hoodi")
    result = R.analyze_environment(env, exclusions=R.Exclusions(), analysis=R.Analysis(n_boot=50))
    rows = R.latency_rows(result["rows"], stratum=1)
    assert len(rows) == 2 * 3 * 12
    ks = R.kslot_summary(rows)
    assert ks["n"] == len(rows) and ks["ge2"] == sum(1 for r in rows if r["k_slot"] >= 2)
    assert set(ks["by_function"]) == {"registerTemplate", "logVerification", "revokeTemplate", "reissueTemplate"}
    assert sum(b["n"] for b in ks["by_gas_band"].values()) == len(rows)
    fin = R.finality_summary([r for r in result["rows"] if r["timed"] and not r["warmup"]])
    assert fin["n"] == len(rows) and 1 <= fin["epochs"] < fin["n"]
    assert 900_000 <= fin["min_ms"] <= fin["median_ms"] <= fin["max_ms"] <= 960_000
    decisions = result["stats"][1]["decisions"]
    assert decisions["all_conform"] and decisions["n"] == 2 * 4 * 12     # aquecimento conta nas decisões
    assert decisions["probes"] == {"NotAuthorized": {"k": 2, "n": 2}}
    arrival = result["stats"][1]["arrival"]
    assert arrival["missed_slots"] == 2 and arrival["n_gaps"] == 2 * 28
    # uma decisão trocada aparece como k < n
    tampered = [dict(r) for r in result["rows"]]
    victim = next(r for r in tampered if r["passo"] == 8 and r["timed"])
    victim["conforme"] = False
    assert R.decisions_summary(tampered)["by_step"][8]["k"] == R.decisions_summary(tampered)["by_step"][8]["n"] - 1


def test_exclusions_and_analysis_are_strict():
    assert R.Exclusions.from_mapping({"X1_censor_s": 300}).X1_censor_s == 300.0
    with pytest.raises(R.ReportError):
        R.Exclusions.from_mapping({"X0_qualquer": 1})
    assert R.Analysis.from_mapping({"n_boot": 99}).n_boot == 99
    with pytest.raises(R.ReportError):
        R.Analysis.from_mapping({"semente": 1})


# ---------------------------------------------------------------------------- relatório completo
def _all_text(directory: Path) -> dict[Path, str]:
    return {p: p.read_text(encoding="utf-8") for p in directory.rglob("*")
            if p.is_file() and p.suffix in (".md", ".tex", ".csv", ".json")}


def test_full_report_tables_figures_and_h1(tmp_path, variant_net):
    results = tmp_path / "results" / "testnet"
    for name, seed in (("local-auto", 1), ("local-12s", 2), ("hoodi", 3)):
        write_campaign(results, name, sessions=2, users=3, seed=seed, variants=variant_net)
    sepolia_net = {k: int(v * 3.5) for k, v in variant_net.items()}
    write_campaign(results, "sepolia", sessions=1, users=2, seed=5, variants=sepolia_net, rules="amsterdam")
    out = tmp_path / "results" / "testnet" / "relatorio"
    summary = R.run_report(["local-auto", "local-12s", "hoodi", "sepolia", "local-1s"], root=tmp_path,
                           results_dir=results, out_dir=out, gas_json=GAS_JSON, pinned_dir=tmp_path / "pinned",
                           analysis=R.Analysis(n_boot=200), figures=True)
    assert summary["missing_environments"] == ["local-1s"]
    assert summary["h1"]["hoodi"]["verdict"] is True
    assert summary["h1"]["local-12s"]["verdict"] is True              # H1 entre os braços assinados
    assert summary["h1"]["sepolia"]["verdict"] is False               # regras diferentes: só descritivo
    assert summary["gas_json"]["all_constant"] and summary["gas_json"]["agrees"] is True
    assert summary["code_identity"]["divergent"] is False

    tables = out / "tabelas"
    for name in ("t1_condicoes", "t2_gas", "t2b_gas_json", "t3_linc", "t4_decomposicao", "t5_finalizacao",
                 "t6_decisoes", "t7_contabilidade"):
        md = (tables / f"{name}.md").read_text(encoding="utf-8")
        tex = (tables / f"{name}.tex").read_text(encoding="utf-8")
        assert md.startswith("**T") and "| --- |" in md
        assert tex.startswith(r"\begin{table}") and r"\toprule" in tex and r"\end{table}" in tex
        assert f"tab:testnet-{name.replace('_', '-')}" in tex
    assert not (tables / "t8_custo_cenarios.md").exists() and not (tables / "t9_degrau3.md").exists()
    for stem in R.FIGURE_NAMES:
        for ext in ("pdf", "png"):
            assert (out / "figuras" / f"{stem}.{ext}").stat().st_size > 0
    t2b = (tables / "t2b_gas_json.md").read_text(encoding="utf-8")
    assert "em setOperator, que o idRecipe não cobre" in t2b
    t1 = (tables / "t1_condicoes.md").read_text(encoding="utf-8")
    assert f"| {CONTRACT} | {CODE[:18]} |" in t1                      # contrato e keccak256 da implantação
    t2 = (tables / "t2_gas.md").read_text(encoding="utf-8")
    assert "Sepolia (regras de Amsterdam, em revisão)" in t2 and "Resultado de H1 (Hoodi contra local-auto): verdadeira" in t2
    assert "3,500" in t2                                              # razão Sepolia/Hoodi
    for variant, _function, role in R.GAS_VARIANTS:
        assert f"| {variant}, {role} |" in t2
    t6 = (tables / "t6_decisoes.md").read_text(encoding="utf-8")
    assert "| 2 verify_genuine | logVerification | aceita | 8 de 8 | 8 de 8 | 8 de 8 | 3 de 3 |" in t6
    assert "sonda negativa (NotAuthorized)" in t6
    t3 = (tables / "t3_linc.md").read_text(encoding="utf-8")
    assert "hoodi (estrato 1) | 72 | 0 |" in t3 and "0,7 a 1,0 s" in t3 and "2 ms" in t3

    for env_name in ("local-auto", "local-12s", "hoodi", "sepolia"):
        data = R.environment_dir(results, env_name) / "dados"
        for stem in ("operacoes", "gas_variantes", "leituras", "sessoes", "rajadas", "eventos_rpc"):
            assert (data / f"{stem}.csv").is_file()
        with open(data / "operacoes.csv", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle))
        assert tuple(header) == R.OPERATION_COLUMNS
    texts = _all_text(tmp_path / "results")
    for path, text in texts.items():
        assert not re.search(r"\btps\b", text, flags=re.IGNORECASE), path
        assert str(tmp_path) not in text, path                        # caminhos relativos à raiz
    report_md = (out / "relatorio_testnet.md").read_text(encoding="utf-8")
    assert "results/testnet/relatorio/tabelas/t2_gas.md" in report_md
    assert "H1 verdadeira" in report_md
    resumo = json.loads((out / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["schema"] == "irisauth-testnet-report/1"
    assert "results/testnet/local/local-auto/dados/operacoes.csv" in resumo["files"]


def test_full_report_h1_false_and_code_divergence(tmp_path, variant_net):
    results = tmp_path / "results"
    write_campaign(results, "local-auto", sessions=1, users=2, variants=variant_net)
    write_campaign(results, "hoodi", sessions=1, users=2, variants=variant_net, code="0x" + "01" * 32,
                   gas_offsets={("variante", "reissueTemplate_from_revoked", "operator"): 12})
    summary = R.run_report(["local-auto", "hoodi"], root=tmp_path, results_dir=results, out_dir=tmp_path / "rel",
                           gas_json=GAS_JSON, analysis=R.Analysis(n_boot=50), figures=False)
    assert summary["h1"]["hoodi"]["verdict"] is False
    assert summary["h1"]["hoodi"]["different"] == ["variante reissueTemplate_from_revoked operator"]
    assert summary["code_identity"]["divergent"] is True
    t1 = (tmp_path / "rel" / "tabelas" / "t1_condicoes.md").read_text(encoding="utf-8")
    assert "ERRO: o keccak256 do código diverge" in t1
    t2 = (tmp_path / "rel" / "tabelas" / "t2_gas.md").read_text(encoding="utf-8")
    assert "| reissueTemplate_from_revoked, operator |" in t2 and "| não |" in t2


def test_degree3_tables_and_cost_scenarios(tmp_path, variant_net):
    results = tmp_path / "results"
    env_dir = write_campaign(results, "hoodi", sessions=1, users=1, variants=variant_net)
    rng = random.Random(11)
    j = _Journal("hoodi-d3", BASE_WALL + 10**15)
    block = 9_000
    for i in range(6):
        block_for = block + i // 3
        tx_op = f"hoodi-d3:burst0:{i}"
        _op(j, tx_op, function="logVerification", role=f"operator{1 + i % 4}", sender=OPERATOR, nonce=500 + i,
            net=10_800, timed=False, rng=rng, local=False, block=block_for, fin=False)
    j.write(env_dir)
    # marca a rajada nas linhas SIGNED (campo opcional burst)
    path = env_dir / "sessoes" / "hoodi-d3" / "journal.jsonl"
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for entry in lines:
        if entry["event"] == "SIGNED":
            entry["burst"] = "b0"
    path.write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
    summary = R.run_report(["hoodi"], root=tmp_path, results_dir=results, out_dir=tmp_path / "rel",
                           gas_json=GAS_JSON, analysis=R.Analysis(n_boot=20), figures=False,
                           cost_scenarios=[{"name": "cenário A", "date": "2026-11-12", "gas_price_gwei": 1.0}])
    assert summary["environments"]["hoodi"]["present"]
    t9 = (tmp_path / "rel" / "tabelas" / "t9_degrau3.md").read_text(encoding="utf-8")
    assert "rajada b0" in t9 and "2 blocos, até 3 por bloco" in t9
    t8 = (tmp_path / "rel" / "tabelas" / "t8_custo_cenarios.md").read_text(encoding="utf-8")
    assert "cenário A" in t8 and "2026-11-12" in t8
    with open(env_dir / "dados" / "rajadas.csv", encoding="utf-8", newline="") as handle:
        (burst,) = list(csv.DictReader(handle))
    assert burst["transacoes"] == "6" and burst["blocos_ate_escoar"] == "2" and burst["max_por_bloco"] == "3"


def test_cli_main(tmp_path, variant_net, capsys):
    results = tmp_path / "results"
    write_campaign(results, "local-auto", sessions=1, users=1, variants=variant_net)
    write_campaign(results, "hoodi", sessions=1, users=1, variants=variant_net)
    out = tmp_path / "rel"
    code = R.main(["--networks", "local-auto", "hoodi", "sepolia", "--results", str(results), "--out", str(out),
                   "--gas-json", str(GAS_JSON), "--pinned-dir", str(tmp_path / "pinned"), "--n-boot", "30",
                   "--no-figures", "--config", str(tmp_path / "sem_config.yaml")])
    printed = capsys.readouterr()
    assert code == 0, printed.err
    assert "aviso: sepolia sem diário" in printed.out and "H1 hoodi: verdadeira" in printed.out
    assert (out / "relatorio_testnet.md").is_file() and not (out / "figuras").exists()
    assert R.main(["--networks", "sepolia", "--results", str(results), "--out", str(tmp_path / "vazio"),
                   "--gas-json", str(GAS_JSON), "--pinned-dir", str(tmp_path / "pinned"), "--n-boot", "10",
                   "--no-figures", "--config", str(tmp_path / "sem_config.yaml")]) == 1
    assert R.main(["--networks", "hoodi", "hoodi", "--results", str(results), "--out", str(tmp_path / "x"),
                   "--config", str(tmp_path / "sem_config.yaml")]) == 1


def test_damaged_journal_line_is_skipped_and_counted(tmp_path, variant_net):
    results = tmp_path / "results"
    env_dir = write_campaign(results, "hoodi", sessions=1, users=1, variants=variant_net)
    path = env_dir / "sessoes" / "hoodi-s00" / "journal.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[5] = lines[5][:20]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = R.load_environment(results, "hoodi")
    assert env.problems and env.has_data
    with pytest.raises(R.ReportError):
        R.load_environment(results, "hoodi", strict=True)


# ---------------------------------------------------------------------------- lote C
def _patch(entries: list[dict], op_id: str, event: str, *, pop: tuple = (), **values) -> dict:
    """Altera a linha ``event`` de ``op_id`` (simula diários antigos e recibos de retomada)."""
    (entry,) = [e for e in entries if e["op_id"] == op_id and e["event"] == event]
    for key in pop:
        entry.pop(key, None)
    entry.update(values)
    return entry


def test_h1_local_arm_without_variants_is_true_and_public_stays_null(tmp_path, variant_net):
    """#39: local-12s sem o bloco de variantes (por desenho) dá H1 verdadeiro; rede pública sem elas, nulo."""
    results = tmp_path / "results"
    write_campaign(results, "local-auto", sessions=1, users=2, seed=1, variants=variant_net)
    write_campaign(results, "local-12s", sessions=1, users=2, seed=2, variants=variant_net, degree0_variants=False)
    write_campaign(results, "hoodi", sessions=1, users=2, seed=3, variants=variant_net, degree0_variants=False)
    summary = R.run_report(["local-auto", "local-12s", "hoodi"], root=tmp_path, results_dir=results,
                           out_dir=tmp_path / "rel", gas_json=GAS_JSON, analysis=R.Analysis(n_boot=20), figures=False)
    local = summary["h1"]["local-12s"]
    assert local["verdict"] is True and local["n_different"] == 0 and local["n_missing"] == 0
    assert local["note"] == R.H1_NO_VARIANTS_NOTE == "sem pares de variante (por desenho)"
    assert local["variants_required"] is False and local["n_pairs"] == 12 + 1      # 12 passos + revoke do holder
    public = summary["h1"]["hoodi"]
    assert public["verdict"] is None and public["n_missing"] == 15 and public["note"] is None
    report_md = (tmp_path / "rel" / "relatorio_testnet.md").read_text(encoding="utf-8")
    assert "- local-12s: H1 verdadeira (sem pares de variante (por desenho))" in report_md
    t2 = (tmp_path / "rel" / "tabelas" / "t2_gas.md").read_text(encoding="utf-8")
    assert "H1 de local-12s contra local-auto: verdadeira, sem pares de variante (por desenho)" in t2
    # diferença em um passo continua derrubando H1 do braço local
    target = {("passo", 2, "operator"): [10_801]}
    assert R.h1_test(target, {("passo", 2, "operator"): [10_800]}, require_variants=False)["verdict"] is False


def _run_journals(env_dir: Path, run: str, wall0: int, *, kind: str | None = None) -> None:
    """Uma rodada local: sessão ``implantacao`` (deploy e setOperator) e sessão ``s00`` com dois passos."""
    rng = random.Random(len(run))
    j = _Journal("implantacao", wall0)
    j.add("SESSION_START", network="local-12s", chain_id=31337, **({"kind": kind} if kind else {}))
    j.add("SIGNED", "deploy", operation="deploy", sender=OWNER, nonce=0, tx_hash=_tx_hash(run + "deploy"), to=None,
          value_wei=0, gas_limit=1_500_000, max_fee_per_gas_wei=3 * 10**9, max_priority_fee_per_gas_wei=10**9,
          chain_id=31337, role="owner", timed=False, calldata_bytes=3383, calldata_zero_bytes=383)
    j.add("RECEIPT", "deploy", tx_hash=_tx_hash(run + "deploy"), status=1, gas_used=764_669,
          effective_gas_price_wei=2 * 10**9, block_number=1, block_hash=_tx_hash(run + "b1"))
    _op(j, "deploy:setOperator:1", function="setOperator", role="owner", sender=OWNER, nonce=1, net=24_000,
        timed=False, rng=rng, local=True, block=2)
    j.add("SESSION_END", reason="ok")
    j.write(env_dir / run)
    j = _Journal("s00", wall0 + 60 * 10**9)
    j.add("SESSION_START", network="local-12s", chain_id=31337, rules="osaka", index=0)
    block = _op(j, "s00:u01:02", function="logVerification", role="operator1", sender=OPERATOR, nonce=2, net=10_800,
                timed=True, rng=rng, local=True, step=2, expected=True, block=3)
    _op(j, "s00:u01:03", function="logVerification", role="operator1", sender=OPERATOR, nonce=3, net=8_650,
        timed=True, rng=rng, local=True, step=3, expected=False, block=block)
    j.add("SESSION_END", reason="ok")
    j.write(env_dir / run)


def test_rows_and_sessions_are_keyed_by_run(tmp_path):
    """#40: duas rodadas com ``deploy``, ``implantacao`` e ``s00`` não se misturam (nem viram X3 falso)."""
    results = tmp_path / "results"
    env_dir = results / "local" / "local-12s"
    _run_journals(env_dir, "r01-bloco0", BASE_WALL)
    _run_journals(env_dir, "r02-bloco1", BASE_WALL + 7_200 * 10**9)          # duas horas depois
    env = R.load_environment(results, "local-12s")
    assert set(env.session_dirs) == {(run, sid) for run in ("r01-bloco0", "r02-bloco1") for sid in ("implantacao", "s00")}
    rows = R.build_operations(env.entries, environment="local-12s")
    deploys = sorted(r["sessao"] for r in rows if r["op_id"] == "deploy")
    assert deploys == ["r01-bloco0/implantacao", "r02-bloco1/implantacao"]
    assert sorted(r["sessao"] for r in rows if r["op_id"] == "deploy:setOperator:1") == deploys
    assert len(rows) == 2 * 4
    sessions = R.summarize_sessions(env, rows)
    assert sorted(s["sessao"] for s in sessions) == sorted(
        f"{run}/{sid}" for run in ("r01-bloco0", "r02-bloco1") for sid in ("implantacao", "s00"))
    assert not any(s["degradada"] for s in sessions) and not any(r["X3"] for r in rows)
    assert all(s["operacoes"] == 2 and s["maior_interrupcao_s"] < 1_800 for s in sessions)
    result = R.analyze_environment(env, exclusions=R.Exclusions(), analysis=R.Analysis(n_boot=20))
    R.write_environment_data(result, env_dir)
    with open(env_dir / "dados" / "sessoes.csv", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == R.SESSION_COLUMNS
        assert sorted(item["sessao"] for item in reader) == sorted(s["sessao"] for s in sessions)
    # identificadores já prefixados pela rodada (localctl) ficam como estão
    assert R.session_label("r01", "r01-s00") == "r01-s00" and R.session_label("", "hoodi-s00") == "hoodi-s00"


def _write_run_deployment(env_dir: Path, run: str, *, address: str = CONTRACT, code: str = CODE) -> None:
    (env_dir / run / "implantacao.json").write_text(
        json.dumps({"address": address, "runtimeCodeKeccak256": code, "chainId": 31337}), encoding="utf-8")


def test_local_deployments_are_read_from_each_run(tmp_path):
    """O ``local-control`` grava ``implantacao.json`` na pasta da rodada: T1 e a identidade do código o leem lá."""
    results = tmp_path / "results"
    env_dir = results / "local" / "local-12s"
    for k, run in enumerate(("r01-bloco0", "r02-bloco1")):
        _run_journals(env_dir, run, BASE_WALL + k * 7_200 * 10**9)
        _write_run_deployment(env_dir, run)
    (env_dir / "dados").mkdir(parents=True)
    (env_dir / "dados" / "implantacao.json").write_text("{}", encoding="utf-8")   # sem sessoes/: não é rodada
    env = R.load_environment(results, "local-12s")
    assert set(env.deployments) == {"r01-bloco0", "r02-bloco1"} and not env.problems
    assert env.deployment is not None and env.deployment["address"] == CONTRACT
    identity = R.code_identity([env])
    assert set(identity["sources"]) == {"local-12s: implantação (r01-bloco0)", "local-12s: implantação (r02-bloco1)"}
    assert identity["divergent"] is False
    assert R._deployment_cell(env, "address") == CONTRACT
    assert R._deployment_cell(env, "runtimeCodeKeccak256", 18) == CODE[:18]
    assert R._local_chains(env) == 2
    rows = R.build_operations(env.entries, environment="local-12s")
    assert R._block_range(rows, chains=R._local_chains(env)) == "1 a 4 (2 cadeias, uma por rodada)"
    assert R._block_range(rows) == "1 a 4"

    # rodadas que discordam: nenhum registro comum, os dois aparecem e a identidade acusa a divergência
    _write_run_deployment(env_dir, "r02-bloco1", address="0x" + "d5" * 20, code="0x" + "01" * 32)
    env = R.load_environment(results, "local-12s")
    assert env.deployment is None
    assert R._deployment_cell(env, "address") == ", ".join(sorted([CONTRACT, "0x" + "d5" * 20]))
    assert R.code_identity([env])["divergent"] is True

    # só o endereço ou só o código divergem: também não há registro comum
    for kwargs, divergent in (({"address": "0x" + "d5" * 20}, False), ({"code": "0x" + "01" * 32}, True)):
        _write_run_deployment(env_dir, "r02-bloco1", **kwargs)
        env = R.load_environment(results, "local-12s")
        assert env.deployment is None and R.code_identity([env])["divergent"] is divergent

    # registro danificado, ilegível como texto ou que não é objeto vira problema, não exceção
    _write_run_deployment(env_dir, "r02-bloco1")
    for content in (b"{", b"\xff\xfe{"):
        (env_dir / "r01-bloco0" / "implantacao.json").write_bytes(content)
        env = R.load_environment(results, "local-12s")
        assert "r01-bloco0/implantacao.json: não é JSON válido" in env.problems and set(env.deployments) == {"r02-bloco1"}
        assert env.deployment is not None                            # a rodada restante vira o registro comum
    (env_dir / "r01-bloco0" / "implantacao.json").write_text("[]", encoding="utf-8")
    env = R.load_environment(results, "local-12s")
    assert "r01-bloco0/implantacao.json: não é um objeto JSON" in env.problems and set(env.deployments) == {"r02-bloco1"}


def test_t1_reads_the_deployment_of_each_local_run(tmp_path):
    """Ponta a ponta: sem ``implantacao.json`` na pasta do braço, T1 tira contrato e código das rodadas."""
    results = tmp_path / "results"
    env_dir = results / "local" / "local-12s"
    for k, run in enumerate(("r01-bloco0", "r02-bloco1")):
        _run_journals(env_dir, run, BASE_WALL + k * 7_200 * 10**9)
        _write_run_deployment(env_dir, run)
    assert not (env_dir / "implantacao.json").exists()
    out = tmp_path / "rel"
    summary = R.run_report(["local-12s"], root=tmp_path, results_dir=results, out_dir=out, gas_json=GAS_JSON,
                           analysis=R.Analysis(n_boot=20), figures=False)
    assert {"local-12s: implantação (r01-bloco0)", "local-12s: implantação (r02-bloco1)"} <= set(
        summary["code_identity"]["sources"])
    t1 = (out / "tabelas" / "t1_condicoes.md").read_text(encoding="utf-8")
    line = next(row for row in t1.splitlines() if row.startswith("| local-12s |"))
    assert f"| {CONTRACT} | {CODE[:18]} |" in line and "| 1 a 4 (2 cadeias, uma por rodada) |" in line


def test_public_network_deployment_stays_at_the_environment_folder(tmp_path, variant_net):
    results = tmp_path / "results"
    write_campaign(results, "hoodi", sessions=1, users=1, variants=variant_net)
    env = R.load_environment(results, "hoodi")
    assert set(env.deployments) == {""} and env.deployment["address"] == CONTRACT
    assert set(R.code_identity([env])["sources"]) >= {"hoodi: implantação"}
    assert R._local_chains(env) == 1


def test_operation_sessions_stay_out_of_session_statistics(tmp_path):
    """#21: sessão ``kind = operacao`` fica fora das estatísticas de sessão e de X3; o gás dela fica."""
    results = tmp_path / "results"
    env_dir = results / "local" / "local-12s"
    _run_journals(env_dir, "r01", BASE_WALL, kind="operacao")
    path = env_dir / "r01" / "sessoes" / "implantacao" / "journal.jsonl"
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    entries[-1]["degraded"] = True                                         # degradada e com interrupção longa
    entries[-1]["wall_ns"] += 3_600 * 10**9
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    env = R.load_environment(results, "local-12s")
    result = R.analyze_environment(env, exclusions=R.Exclusions(), analysis=R.Analysis(n_boot=20))
    assert [s["sessao"] for s in result["sessions"]] == ["r01/s00"]
    assert [s["sessao"] for s in result["operation_sessions"]] == ["r01/implantacao"]
    assert not any(r["X3"] for r in result["rows"])
    assert result["accounting"]["sessions"] == 1 and result["accounting"]["degraded_sessions"] == 0
    assert result["accounting"]["operation_sessions"] == 1
    assert ("implantacao", "deploy", "owner") in result["stats"][1]["gas"]  # o gás da implantação continua
    rows = R.build_operations(env.entries, environment="local-12s")
    assert [s["sessao"] for s in R.summarize_sessions(env, rows)] == ["r01/s00"]
    assert len(R.summarize_sessions(env, rows, include_operations=True)) == 2


def test_x2_from_sent_rpc_error():
    """#59: SENT com rpc_error (resposta perdida, achada pelo hash) marca X2 e continua na latência."""
    rng = random.Random(2)
    j = _Journal("hoodi-s00", BASE_WALL)
    _op(j, "hoodi-s00:u01:02", function="logVerification", role="operator1", sender=OPERATOR, nonce=1, net=10_800,
        timed=True, rng=rng, local=False, step=2, expected=True, extra_sent={"rpc_error": "RpcTransportError"})
    _op(j, "hoodi-s00:u01:03", function="logVerification", role="operator1", sender=OPERATOR, nonce=2, net=8_650,
        timed=True, rng=rng, local=False, step=3, expected=False)
    rows = {r["op_id"]: r for r in R.build_operations(j.entries, environment="hoodi")}
    assert rows["hoodi-s00:u01:02"]["X2"] and rows["hoodi-s00:u01:02"]["marks"] == ["X2"]
    assert rows["hoodi-s00:u01:02"]["in_latency"]
    assert not rows["hoodi-s00:u01:03"]["X2"]
    assert [r["op_id"] for r in R.latency_rows(list(rows.values()), sensitivity="sem_X2")] == ["hoodi-s00:u01:03"]


def test_clock_offset_applied_when_receipt_has_none():
    """#60: sem RECEIPT.clock_offset_ms, o desvio da CLOCK mais próxima corrige Δ_cadeia, d_obs e k_slot."""
    rng = random.Random(8)
    j = _Journal("hoodi-s00", BASE_WALL)
    j.add("CLOCK", source="sntp", available=True, offset_ms=999.0)
    j.add("NOTE", text="pausa", advance_s=5_000.0)
    j.add("CLOCK", source="sntp", available=True, offset_ms=250.0)            # a mais próxima dos envios
    j.add("CLOCK", source="sntp", available=False, offset_ms=None)            # sem medida: ignorada
    ops = [f"hoodi-s00:u01:{k:02d}" for k in (2, 3, 5)]
    block = 1_000
    for nonce, op_id in enumerate(ops, start=1):
        block = _op(j, op_id, function="logVerification", role="operator1", sender=OPERATOR, nonce=nonce,
                    net=10_800, timed=True, rng=rng, local=False, step=int(op_id[-2:]), expected=False, block=block)
    old = _patch(j.entries, ops[0], "RECEIPT")                                 # diário antigo: campos no relógio local
    resumed = _patch(j.entries, ops[1], "RECEIPT", pop=("chain_delta_ms", "d_obs_ms", "k_slot"))
    corrected = _patch(j.entries, ops[2], "RECEIPT", clock_offset_ms=40.0)    # já corrigido pelo remetente
    rows = {r["op_id"]: r for r in R.build_operations(j.entries, environment="hoodi")}
    assert rows[ops[0]]["chain_delta_ms"] == pytest.approx(old["chain_delta_ms"] - 250.0)
    assert rows[ops[0]]["d_obs_ms"] == pytest.approx(old["d_obs_ms"] + 250.0)
    assert rows[ops[0]]["k_slot"] == old["k_slot"] and rows[ops[0]]["clock_correction"] == "clock"
    sent = _patch(j.entries, ops[1], "SENT")
    t0_s = sent["t0_wall_ns"] / 1e9 + 0.25
    block_ts = resumed["block_timestamp"]
    assert rows[ops[1]]["chain_delta_ms"] == pytest.approx(block_ts * 1000.0 - sent["t0_wall_ns"] / 1e6 - 250.0)
    assert rows[ops[1]]["k_slot"] == int(round((block_ts - (t0_s - ((t0_s - block_ts) % 12.0))) / 12.0))
    assert rows[ops[1]]["d_obs_ms"] is None and rows[ops[1]]["clock_offset_ms"] == 250.0
    assert rows[ops[2]]["chain_delta_ms"] == corrected["chain_delta_ms"]
    assert rows[ops[2]]["d_obs_ms"] == corrected["d_obs_ms"] and rows[ops[2]]["clock_correction"] == "recibo"
    # sem CLOCK com desvio (nó local, 31337): valores como gravados
    k = _Journal("local-auto-s00", BASE_WALL)
    k.add("CLOCK", source="sntp", available=False, reason="sem servidores (nó local)")
    _op(k, "local-auto-s00:u01:02", function="logVerification", role="operator1", sender=OPERATOR, nonce=1,
        net=10_800, timed=True, rng=rng, local=True, step=2, expected=True)
    receipt = _patch(k.entries, "local-auto-s00:u01:02", "RECEIPT")
    (row,) = R.build_operations(k.entries, environment="local-auto")
    assert row["chain_delta_ms"] == receipt["chain_delta_ms"] and row["d_obs_ms"] == receipt["d_obs_ms"]
    assert row["clock_correction"] == "nenhuma"


def test_clock_convention_recorded_in_summary(tmp_path, variant_net):
    results = tmp_path / "results"
    write_campaign(results, "hoodi", sessions=1, users=1, variants=variant_net)
    summary = R.run_report(["hoodi"], root=tmp_path, results_dir=results, out_dir=tmp_path / "rel",
                           gas_json=GAS_JSON, analysis=R.Analysis(n_boot=10), figures=False)
    assert summary["timing_convention"] == R.TIMING_CONVENTION and "somado ao relógio local" in R.TIMING_CONVENTION
    timing = summary["environments"]["hoodi"]["timing"]
    assert timing["receipts_by_correction"]["nenhuma"] == summary["environments"]["hoodi"]["accounting"]["with_receipt"]
    assert timing["phase_grid"] == "slot de 12 s"


def test_phase_on_local_arms_follows_block_grid(tmp_path, variant_net):
    """#43: fase na grade do minerador por intervalo; sem fase no automine; redes públicas como antes."""
    results = tmp_path / "results"
    for name in ("local-12s", "local-1s", "local-auto", "hoodi"):
        write_campaign(results, name, sessions=1, users=1, variants=variant_net)
    for name, interval in (("local-12s", 12.0), ("local-1s", 1.0)):
        env = R.load_environment(results, name)
        result = R.analyze_environment(env, exclusions=R.Exclusions(), analysis=R.Analysis(n_boot=10))
        timed = [r for r in result["rows"] if r["timed"]]
        assert timed and all(r["phase_s"] == pytest.approx((r["t0_wall_ns"] / 1e9 - r["block_timestamp"]) % interval)
                             for r in timed)
        sent_phase = {e["op_id"]: e["phase_s"] for e in env.entries if e["event"] == "SENT"}
        assert any(r["phase_s"] != pytest.approx(sent_phase[r["op_id"]]) for r in timed)   # não é a do SENT
    auto = R.analyze_environment(R.load_environment(results, "local-auto"), exclusions=R.Exclusions(),
                                 analysis=R.Analysis(n_boot=10))
    assert all(r["phase_s"] is None for r in auto["rows"])
    assert auto["timing"]["phase_grid"] == "sem fase (automine)"
    hoodi_env = R.load_environment(results, "hoodi")
    hoodi = R.analyze_environment(hoodi_env, exclusions=R.Exclusions(), analysis=R.Analysis(n_boot=10))
    sent_phase = {e["op_id"]: e["phase_s"] for e in hoodi_env.entries if e["event"] == "SENT"}
    assert all(r["phase_s"] == sent_phase[r["op_id"]] for r in hoodi["rows"] if r["op_id"] in sent_phase)
    # o SESSION_START do braço manda: block_time_ms vale sobre o padrão pelo nome
    j = _Journal("x-s00", BASE_WALL)
    j.add("SESSION_START", network="local-12s", chain_id=31337, mining="interval", block_time_ms=3000)
    _op(j, "x-s00:u01:02", function="logVerification", role="operator1", sender=OPERATOR, nonce=1, net=10_800,
        timed=True, rng=random.Random(1), local=True, step=2, expected=True)
    (row,) = R.build_operations(j.entries, environment="local-12s", phase_grid="local", block_interval_s=12.0)
    assert row["phase_s"] == pytest.approx((row["t0_wall_ns"] / 1e9 - row["block_timestamp"]) % 3.0)
    with pytest.raises(ValueError):
        R.build_operations(j.entries, environment="local-12s", phase_grid="outra")


def _verification_log(address: str, accepted: bool) -> dict:
    data = (1).to_bytes(32, "big") + int(accepted).to_bytes(32, "big") + bytes(96)
    return {"address": address, "topics": [R._VERIFICATION_LOGGED_TOPIC, "0x" + "11" * 32, "0x" + "22" * 32,
                                           "0x" + "00" * 12 + OPERATOR[2:]], "data": "0x" + data.hex()}


def test_decision_from_raw_receipt_or_indeterminate(tmp_path):
    """#58: RECEIPT sem decision usa o VerificationLogged do bruto; sem ele, indeterminada (nunca False)."""
    results = tmp_path / "results"
    rng = random.Random(4)
    j = _Journal("hoodi-s00", BASE_WALL)
    j.add("SESSION_START", network="hoodi", chain_id=560048, rules="osaka")
    cases = {"hoodi-s00:u01:02": (2, True), "hoodi-s00:u01:03": (3, False), "hoodi-s00:u01:05": (5, False),
             "hoodi-s00:u01:08": (8, True)}
    block = 1_000
    for nonce, (op_id, (step, expected)) in enumerate(cases.items(), start=1):
        block = _op(j, op_id, function="logVerification", role="operator1", sender=OPERATOR, nonce=nonce,
                    net=10_800, timed=True, rng=rng, local=False, step=step, expected=expected, block=block, fin=False)
    _patch(j.entries, "hoodi-s00:u01:02", "RECEIPT", pop=("decision",), resumed=True)       # retomada
    _patch(j.entries, "hoodi-s00:u01:03", "RECEIPT", pop=("decision",), annotate_error="RpcTransportError")
    _patch(j.entries, "hoodi-s00:u01:05", "RECEIPT", pop=("decision",))                     # bruto de outro contrato
    _patch(j.entries, "hoodi-s00:u01:08", "RECEIPT", pop=("decision",))                     # sem bruto
    directory = j.write(results / "hoodi")
    raw = [("hoodi-s00:u01:02", CONTRACT, True), ("hoodi-s00:u01:03", CONTRACT, False),
           ("hoodi-s00:u01:05", "0x" + "99" * 20, False)]
    (directory / "raw").mkdir()
    (directory / "raw" / "receipts.jsonl").write_text("".join(
        json.dumps({"source": "send", "tx_hash": _tx_hash(op), "receipt": {
            "transactionHash": _tx_hash(op), "blockHash": _tx_hash("b"), "status": "0x1",
            "logs": [_verification_log(address, accepted)]}}) + "\n" for op, address, accepted in raw), encoding="utf-8")
    env = R.load_environment(results, "hoodi")
    result = R.analyze_environment(env, exclusions=R.Exclusions(), analysis=R.Analysis(n_boot=10))
    rows = {r["op_id"]: r for r in result["rows"]}
    assert rows["hoodi-s00:u01:02"]["conforme"] is True and rows["hoodi-s00:u01:02"]["decision"] is True
    assert rows["hoodi-s00:u01:02"]["decision_source"] == "bruto"
    assert rows["hoodi-s00:u01:03"]["conforme"] is True and rows["hoodi-s00:u01:03"]["decision"] is False
    for op in ("hoodi-s00:u01:05", "hoodi-s00:u01:08"):
        assert rows[op]["conforme"] is None and rows[op]["decisao_indeterminada"] and rows[op]["decision"] is None
    decisions = result["stats"][1]["decisions"]
    assert decisions["by_step"][2] == {"k": 1, "n": 1} and decisions["by_step"][5] == {"k": 0, "n": 0, "u": 1}
    assert decisions["k"] == decisions["n"] == 2 and decisions["indeterminate"] == 2
    assert decisions["all_conform"] is None                                   # nenhuma não conforme, duas indeterminadas
    assert R._decision_cell(decisions["by_step"][8]) == "0 de 0 (+1 indeterminada)"
    assert result["accounting"]["indeterminate_decisions"] == 2
    assert R.decision_from_receipt({"logs": [_verification_log(CONTRACT, True)] * 2}, CONTRACT) is None
    assert R.decision_from_receipt({"logs": [_verification_log(CONTRACT, True)]}, None) is None
