"""Testes dos controles locais (``irisauth.testnet.localctl``, U10).

- Sem nó: os braços assinados resolvem ``gas``, ``fees`` e ``caps`` herdados da Hoodi
  (``local_control.inherit``); sessões e blocos de cada braço (100 usuários = 4 blocos de 25);
  plano da rodada com ``op_id`` prefixados; numeração das rodadas; braço desconhecido pela linha de
  comando sai com código 2 sem subir nó.
- Lentos (``IRISAUTH_TESTNET_SLOW=1``), cada braço com o PRÓPRIO nó Hardhat na 8549, subido e
  derrubado pelo ``localctl`` (as portas de 8545 a 8549 têm de estar livres):
  ``local-auto`` em miniatura com o bloco do degrau 0 (fumaça, 2 sondas negativas, 15 variantes),
  que produz gás líquido por (variante, papel) e por (passo, papel); ``local-auto-unlocked`` em
  miniatura pelo cliente de hoje, com gás líquido idêntico ao do braço assinado nos 12 passos;
  uma segunda rodada pela linha de comando, que se soma à primeira sem misturar ``op_id``;
  ``local-12s`` com 3 transações em blocos de 12 s; parada pelo arquivo ``STOP`` do braço.

Com ``IRISAUTH_REQUIRE_NODE=1`` o pulo por porta ocupada vira falha. Nenhum teste lê ``secrets/``:
a carteira é a pública do Hardhat.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from irisauth.chain.journal import load_network_entries
from irisauth.chain.networks import SafetyRefusal
from irisauth.testnet import cli, ops
from irisauth.testnet.config import load_config
from irisauth.testnet.localctl import (
    LocalControlError,
    LocalRunOptions,
    arm_dir,
    arm_policy,
    arm_sessions,
    local_plan,
    local_wallet,
    next_run_id,
    run_arm,
)
from irisauth.testnet.ops import StopRequested
from irisauth.testnet.plan import iter_steps
from irisauth.testnet.report import (
    build_operations,
    gas_groups,
    h1_test,
    load_environment,
    required_variant_keys,
)
from test_testnet_ops import config_doc, make_cfg
from testnet_guard import (  # noqa: F401 - fixtures do vigia
    REPO_ROOT,
    loopback_only,
    no_real_secrets,
    require_free_node_ports,
    requires_slow,
)

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

LOCAL = 31337


def quiet(_text: str) -> None:
    return None


def local_doc(root: Path, *, users: int = 3, warmup: int = 1, pause_high: float = 0.3) -> dict:
    """``configs/testnet.yaml`` com caminhos na pasta temporária e braços em miniatura (3 usuários)."""
    doc = config_doc(root)
    doc["campaign"].update(users_per_session=3, warmup_users=warmup, session_times_utc=["12:00"], session_days=2,
                           spare_sessions=1, read_samples=3)
    doc["campaign"]["pause"] = {"low_s": 0.0, "high_s": pause_high}
    doc["campaign"]["gas_variants"] = {"samples": 1}
    for arm in doc["local_control"]["arms"]:
        arm["users"] = users
    return doc


def write_cfg(root: Path, doc: dict):
    cfg = make_cfg(root, doc)
    ops.pin_artifact(cfg, out=quiet)
    return cfg


def run_dirs(cfg, arm: str) -> list[Path]:
    return sorted(p for p in arm_dir(cfg, arm).iterdir() if p.is_dir())


def signed_lines(entries: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for entry in entries:
        if entry["event"] == "SIGNED":
            assert entry["op_id"] not in out, f"op_id assinado duas vezes: {entry['op_id']}"
            out[entry["op_id"]] = entry
    return out


def receipts(entries: list[dict]) -> dict[str, dict]:
    return {e["op_id"]: e for e in entries if e["event"] == "RECEIPT"}


# ---------------------------------------------------------------------------- sem nó
def test_signed_arms_inherit_gas_fees_and_caps_from_hoodi():
    cfg = load_config(REPO_ROOT / "configs" / "testnet.yaml", root=REPO_ROOT)
    hoodi = cfg.network("hoodi")
    local = cfg.local_network()
    assert cfg.local_control.inherit == "hoodi" and cfg.local_control.port == 8549
    assert local.chain_id == LOCAL and local.endpoints[0].url == "http://127.0.0.1:8549"
    assert local.gas == hoodi.gas and local.fees == hoodi.fees and local.caps == hoodi.caps
    assert local.gas_policy() == hoodi.gas_policy() and local.fee_policy() == hoodi.fee_policy()
    assert local.spend_caps() == hoodi.spend_caps()
    policy = arm_policy(cfg)
    assert policy["inherit"] == "hoodi"
    assert policy["gas"] == dict(hoodi.data["gas"]) and policy["fees"] == dict(hoodi.data["fees"])
    assert policy["caps"] == dict(hoodi.data["caps"])
    # 100 usuários em blocos de 25: as sessões 0 a 3 do plano local
    assert arm_sessions(cfg, cfg.local_control.arm("local-12s")) == [(0, 25), (1, 25), (2, 25), (3, 25)]
    assert arm_sessions(cfg, cfg.local_control.arm("local-12s"), chunk=2) == [(2, 25)]
    assert arm_sessions(cfg, cfg.local_control.arm("local-auto"), users=30) == [(0, 25), (1, 5)]
    with pytest.raises(LocalControlError, match="--chunk 4 fora de 0..3"):
        arm_sessions(cfg, cfg.local_control.arm("local-12s"), chunk=4)
    with pytest.raises(LocalControlError, match="sessões"):
        arm_sessions(cfg, cfg.local_control.arm("local-auto"), users=25 * 11)
    wallet = local_wallet(cfg)
    assert wallet.owner_source == "hardhat_dev" and len(wallet.operators) == 4 and len(wallet.holders) == 3


def test_run_plan_keeps_only_its_sessions_with_prefixed_op_ids(tmp_path):
    cfg = make_cfg(tmp_path / "raiz", local_doc(tmp_path / "raiz"))
    wallet = local_wallet(cfg)
    plan = local_plan(cfg, wallet, run_id="r03-bloco1", sessions=[1], degree0=False)
    assert plan["network"] == "local" and plan["chainId"] == LOCAL and plan["runId"] == "r03-bloco1"
    assert [s["index"] for s in plan["sessions"]] == [1]
    assert plan["bursts"]["items"] == [] and plan["tip_arms"]["items"] == []
    op_ids = [step["op_id"] for step in iter_steps(plan)]
    assert op_ids and all(o.startswith("r03-bloco1:") for o in op_ids) and len(set(op_ids)) == len(op_ids)
    afters = [p["after"] for p in plan["degree0"]["negative_probes"] if p["after"] is not None]
    assert afters and all(a.startswith("r03-bloco1:d0:") for a in afters)
    assert set(afters) <= set(op_ids)  # a sonda continua apontando para um passo do próprio plano
    # a calldata não muda com o prefixo: o plano é o mesmo que build_plan monta
    assert all(step["calldata"].startswith("0x") for step in plan["sessions"][0]["users"][0]["steps"])
    base = tmp_path / "braco"
    assert next_run_id(base) == "r01"
    (base / "r01").mkdir(parents=True)
    (base / "r02-bloco0").mkdir()
    (base / "STOP").write_text("")
    assert next_run_id(base) == "r03" and next_run_id(base, 3) == "r03-bloco3"


def test_unknown_arm_by_command_line_is_refused_without_starting_a_node(tmp_path, capsys):
    root = tmp_path / "raiz"
    cfg = make_cfg(root, local_doc(root))
    code = cli.main(["local-control", "--arm", "local-99s", "--config", str(cfg.source)])
    captured = capsys.readouterr()
    assert code == 2
    assert "braço desconhecido" in captured.err + captured.out
    assert not (Path(cfg.results_dir) / "local").exists()


def test_repository_area_without_code_id_is_refused_before_anything(monkeypatch):
    monkeypatch.delenv("IRISAUTH_CODE_ID", raising=False)
    cfg = load_config(REPO_ROOT / "configs" / "testnet.yaml", root=REPO_ROOT)
    assert not cfg.scratch_area
    before = (REPO_ROOT / "results" / "testnet" / "local").exists()
    with pytest.raises(SafetyRefusal, match="IRISAUTH_CODE_ID ausente"):
        run_arm(cfg, "local-auto", options=LocalRunOptions(install_signals=False, out=quiet))
    assert (REPO_ROOT / "results" / "testnet" / "local").exists() == before


# ---------------------------------------------------------------------------- com nó (lentos)
@pytest.fixture()
def free_ports():
    reason = require_free_node_ports()
    if reason:
        pytest.skip(reason)


@pytest.fixture(scope="module")
def miniature(tmp_path_factory):
    """``local-auto`` (com o degrau 0) e ``local-auto-unlocked`` em miniatura, cada um no próprio nó da 8549."""
    reason = require_free_node_ports()
    if reason:
        pytest.skip(reason)
    root = tmp_path_factory.mktemp("u10") / "raiz"
    cfg = write_cfg(root, local_doc(root))
    lines: list[str] = []
    options = LocalRunOptions(install_signals=False, out=lines.append)
    auto = run_arm(cfg, "local-auto", options=options)
    unlocked = run_arm(cfg, "local-auto-unlocked", options=options)
    return {"cfg": cfg, "auto": auto, "unlocked": unlocked, "lines": lines}


@requires_slow
def test_local_auto_runs_the_degree0_block_and_yields_net_gas_per_variant_and_role(miniature):
    cfg, record = miniature["cfg"], miniature["auto"]
    assert record["status"] == "completa" and record["run"] == "r01" and record["degree0"] is True
    assert record["policy"]["inherit"] == "hoodi" and record["pauses"] is False
    run = arm_dir(cfg, "local-auto") / "r01"
    for name in ("plano.json", "implantacao.json", "rodada.json", "local.anchor.jsonl"):
        assert (run / name).is_file(), name
    sessions = sorted(p.name for p in (run / "sessoes").iterdir())
    assert sessions == ["implantacao", "r01-d0-fumaca", "r01-d0-variantes", "r01-s00"]
    deployment = json.loads((run / "implantacao.json").read_text(encoding="utf-8"))
    pinned, _path, _sha = ops.load_pinned_artifact(cfg)
    assert deployment["chainId"] == LOCAL and deployment["ownerSource"] == "hardhat_dev"
    assert deployment["runtimeCodeKeccak256"] == pinned["runtimeCodeKeccak256"]

    entries = load_network_entries(run, strict=True)
    signed = signed_lines(entries)
    got = receipts(entries)
    plan = json.loads((run / "plano.json").read_text(encoding="utf-8"))
    planned = [step for step in iter_steps(plan) if not step["op_id"].split(":", 1)[1].startswith("s01")]
    for step in planned:
        op_id = step["op_id"]
        assert op_id.startswith("r01:") and op_id in signed, op_id
        if step.get("expect_revert"):
            assert got[op_id]["status"] == 0 and got[op_id]["revert_reason"] == "NotAuthorized"
            assert signed[op_id]["gas_limit"] == step["gas_limit"]
        else:
            assert got[op_id]["status"] == 1, op_id
        if step["function"] == "logVerification" and step.get("expected_decision") is not None:
            assert got[op_id]["decision"] is step["expected_decision"], op_id
    # gás, taxas e tetos da Hoodi pelo mesmo remetente: limite = estimativa × 1,25 até o teto
    hoodi = cfg.network("hoodi")
    fees = hoodi.fee_policy()
    for op_id, line in signed.items():
        if not op_id.startswith("r01:"):
            continue
        function = line["function"]
        assert line["chain_id"] == LOCAL
        assert line["gas_limit"] <= hoodi.gas.ceilings[function]
        assert got[op_id]["gas_used"] <= line["gas_limit"]
        tip = fees.priority_wei if line["timed"] else fees.untimed_priority_wei
        assert line["max_priority_fee_per_gas_wei"] == tip
        assert line["max_fee_per_gas_wei"] <= fees.max_fee_cap_wei
        assert line["gas_limit"] * line["max_fee_per_gas_wei"] <= hoodi.caps.max_tx_fee_wei
    starts = {e["session"]: e for e in entries if e["event"] == "SESSION_START"}
    s00 = starts["r01-s00"]
    assert s00["arm"] == "local-auto" and s00["inherit"] == "hoodi" and s00["signer"] == "signed"
    assert s00["receipt_poll_ms"] == 2.0 and s00["code_keccak256"] == deployment["runtimeCodeKeccak256"]
    timed = [got[s["op_id"]] for s in plan["sessions"][0]["users"][0]["steps"]]
    assert all(r.get("inc_ms") is not None for r in timed)
    reads = [e for e in entries if e["event"] == "READ"]
    assert len(reads) == 3 and all(r["record_status"] in ("Active", "Revoked") for r in reads)

    # o relatório (U9) lê o braço e acha o gás líquido de H1: 15 pares de variante e os 12 passos
    env = load_environment(cfg.results_dir, "local-auto", strict=True)
    rows = build_operations(env.entries, environment="local-auto", raw_txs=env.raw_txs)
    groups = gas_groups(rows)
    for key in required_variant_keys():
        assert len(groups.get(key, [])) == 1, key
    steps = {key[1] for key in groups if key[0] == "passo"}
    assert steps == set(range(1, 13))
    assert all(r["conforme"] for r in rows if r.get("expected_decision") is not None or r.get("expect_revert"))


@requires_slow
def test_local_auto_unlocked_runs_the_same_sequence_with_the_same_net_gas(miniature):
    cfg, record = miniature["cfg"], miniature["unlocked"]
    assert record["status"] == "completa" and record["degree0"] is False and record["policy"] is None
    run = arm_dir(cfg, "local-auto-unlocked") / "r01"
    entries = load_network_entries(run, strict=True)
    signed = signed_lines(entries)
    got = receipts(entries)
    assert signed and all(line["signer"] == "no" for line in signed.values())
    assert signed["r01:deploy"]["function"] == "deploy" and got["r01:deploy"]["status"] == 1
    wallet = local_wallet(cfg)
    plan = json.loads((run / "plano.json").read_text(encoding="utf-8"))
    session = plan["sessions"][0]
    for user in (*session["warmup"], *session["users"]):
        for step in user["steps"]:
            line = signed[step["op_id"]]
            assert line["gas_limit"] == 200_000  # limite fixo do cliente de hoje
            assert line["role"] == step["sender"] and got[step["op_id"]]["inc_ms"] is not None
            if step["sender"].startswith("operator"):
                assert line["sender"] == wallet.operators[int(step["sender"][-1]) - 1]
            if step["function"] == "logVerification" and step.get("expected_decision") is not None:
                assert got[step["op_id"]]["decision"] is step["expected_decision"]
    deployment = json.loads((run / "implantacao.json").read_text(encoding="utf-8"))
    pinned, _path, _sha = ops.load_pinned_artifact(cfg)
    assert deployment["signer"] == "unlocked" and deployment["runtimeCodeKeccak256"] == pinned["runtimeCodeKeccak256"]
    starts = [e for e in entries if e["event"] == "SESSION_START"]
    assert {s["signer"] for s in starts} == {"unlocked"} and {s["receipt_poll_ms"] for s in starts} == {2.0}
    assert [e for e in entries if e["event"] == "RULE_CHECK"][0]["outcome"] == "primeira"

    # mesma sequência, mesmo contrato: gás líquido idêntico ao do braço assinado nos 12 passos, por papel
    auto_env = load_environment(cfg.results_dir, "local-auto", strict=True)
    unlocked_env = load_environment(cfg.results_dir, "local-auto-unlocked", strict=True)
    auto = gas_groups(build_operations(auto_env.entries, environment="local-auto"))
    unlocked = gas_groups(build_operations(unlocked_env.entries, environment="local-auto-unlocked"))
    steps_auto = {k: v for k, v in auto.items() if k[0] == "passo"}
    steps_unlocked = {k: v for k, v in unlocked.items() if k[0] == "passo"}
    assert set(steps_unlocked) == set(steps_auto)
    # o registro de implantação fica na pasta da rodada e o relatório o encontra lá (T1, identidade)
    assert set(unlocked_env.deployments) == {"r01"} and unlocked_env.deployment == deployment
    # o envio é do mesmo nó dos braços assinados: o host, não um rótulo
    host = f"127.0.0.1:{int(cfg.local_control.port)}"
    assert deployment["rpcHost"] == host
    assert {e["endpoint"] for e in entries if e["event"] == "SENT"} == {host}
    verdict = h1_test(steps_unlocked, steps_auto, require_variants=False)
    assert verdict["verdict"] is True, [p for p in verdict["pairs"] if not p["equal"]]


@requires_slow
def test_second_run_by_command_line_adds_a_run_without_mixing_op_ids(miniature, capsys):
    cfg = miniature["cfg"]
    code = cli.main(["local-control", "--arm", "local-auto-unlocked", "--config", str(cfg.source)])
    output = capsys.readouterr().out
    assert code == 0, output
    assert output.splitlines()[0].startswith("ÁREA DE ENSAIO:")
    assert [p.name for p in run_dirs(cfg, "local-auto-unlocked")] == ["r01", "r02"]
    second = json.loads((arm_dir(cfg, "local-auto-unlocked") / "r02" / "rodada.json").read_text(encoding="utf-8"))
    assert second["status"] == "completa" and second["run"] == "r02"
    env = load_environment(cfg.results_dir, "local-auto-unlocked", strict=True)
    rows = build_operations(env.entries, environment="local-auto-unlocked")
    step_rows = [r for r in rows if r.get("passo") is not None and r.get("funcao") != "deploy"]
    assert len(step_rows) == 2 * 4 * 12  # 2 rodadas × (1 aquecimento + 3 usuários) × 12 passos
    assert len({r["op_id"] for r in step_rows}) == len(step_rows)
    assert {r["sessao"] for r in step_rows} == {"r01-s00", "r02-s00"}


@requires_slow
def test_local_12s_with_three_transactions(tmp_path, free_ports):
    root = tmp_path / "raiz"
    cfg = write_cfg(root, local_doc(root, warmup=0, pause_high=2.0))
    record = run_arm(cfg, "local-12s", chunk=0, options=LocalRunOptions(install_signals=False, out=quiet,
                                                                        limit_transactions=3))
    assert record["status"] == "limite" and record["run"] == "r01-bloco0" and record["transactions_measured"] == 3
    assert record["pauses"] is True and record["arm"]["block_time_ms"] == 12000 and record["degree0"] is False
    run = arm_dir(cfg, "local-12s") / "r01-bloco0"
    entries = load_network_entries(run, strict=True)
    session = [e for e in entries if e.get("session") == "r01-bloco0-s00"]
    signed = [e for e in session if e["event"] == "SIGNED"]
    assert len(signed) == 3 and all(e["op_id"].startswith("r01-bloco0:s00:") for e in signed)
    got = receipts(session)
    blocks = [got[e["op_id"]]["block_number"] for e in signed]
    stamps = [got[e["op_id"]]["block_timestamp"] for e in signed]
    assert blocks == sorted(set(blocks))  # uma transação em voo: cada uma no seu bloco
    assert all((b - a) % 12 == 0 and b - a >= 12 for a, b in zip(stamps, stamps[1:]))
    assert all(0 < got[e["op_id"]]["inc_ms"] < 2 * 12_000 + 2_000 for e in signed)
    sent = {e["op_id"]: e for e in session if e["event"] == "SENT"}
    assert all(0.0 <= sent[e["op_id"]]["pause_s"] <= 2.0 for e in signed)
    start = next(e for e in session if e["event"] == "SESSION_START")
    end = next(e for e in session if e["event"] == "SESSION_END")
    assert start["mining"] == "interval" and start["block_time_ms"] == 12000 and start["receipt_poll_ms"] == 500.0
    assert start["chunk"] == 0 and end["reason"] == "limite"
    # a implantação rodou em automine, antes da medição
    deploy = [e for e in entries if e["event"] == "RECEIPT" and e["session"] == "implantacao"]
    assert len(deploy) == 5 and max(e["block_number"] for e in deploy) < min(blocks)


@requires_slow
def test_stop_file_of_the_arm_stops_before_the_first_user(tmp_path, free_ports):
    root = tmp_path / "raiz"
    cfg = write_cfg(root, local_doc(root))
    base = arm_dir(cfg, "local-auto")
    base.mkdir(parents=True)
    (base / "STOP").write_text("parar\n", encoding="utf-8")
    with pytest.raises(StopRequested):
        run_arm(cfg, "local-auto", options=LocalRunOptions(install_signals=False, out=quiet))
    record = json.loads((base / "r01" / "rodada.json").read_text(encoding="utf-8"))
    assert record["status"] == "parada" and record["error"] == "SessionStopped"
    entries = load_network_entries(base / "r01", strict=True)
    smoke = [e for e in entries if e.get("session") == "r01-d0-fumaca"]
    assert [e["event"] for e in smoke if e["event"] in ("STOP", "SESSION_END")] == ["STOP", "SESSION_END"]
    assert next(e for e in smoke if e["event"] == "SESSION_END")["reason"] == "parada"
    assert not [e for e in smoke if e["event"] == "SIGNED"]


def test_config_doc_round_trip_keeps_local_control(tmp_path):
    """A configuração dos testes mantém o bloco ``local_control`` do YAML real (porta 8549, herança da Hoodi)."""
    doc = local_doc(tmp_path)
    real = yaml.safe_load((REPO_ROOT / "configs" / "testnet.yaml").read_text(encoding="utf-8"))
    assert doc["local_control"]["port"] == real["local_control"]["port"] == 8549
    assert [a["name"] for a in doc["local_control"]["arms"]] == [a["name"] for a in real["local_control"]["arms"]]
