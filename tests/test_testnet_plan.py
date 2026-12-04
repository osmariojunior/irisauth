"""Testes do plano (``irisauth.testnet.plan``) e do registro prévio (``irisauth.testnet.protocol``): puros.

Cobrem (seção 7.2 do projeto, U6): plano gravado uma vez (``O_EXCL``) e ``--supersede`` só antes do
protocolo; ordem, pausas e papéis determinísticos pela semente (identificadores e hashes ficam fora
da asserção: vêm de ``secrets.token_bytes``); sessões e identificadores sobressalentes; papéis
simbólicos, sem endereço de dona; alvo de ``setOperator`` fora da carteira; **todo calldata do
plano é o seletor de 4 bytes mais palavras de 32 bytes que são valor aleatório do plano, booleano,
endereço i=5..7 (ou zero) ou alvo aleatório do plano**; a sequência de cada usuário e das 15
variantes, simulada contra um modelo do contrato, dá as decisões esperadas sem reverter; seletores
iguais aos do ABI compilado. Protocolo: hash cobre só a configuração da testnet; sem endereço de
conta; **YAML editado depois do ``freeze`` é recusado** em ``--execute``; adendo com hash conferido
em ``ADENDO.sha256`` e em ``congelamento.jsonl``; adendo (ou ``ADENDO.sha256``) apagado depois de criado e
registro de implantação diferente de ``record.deploymentSha256`` recusados mesmo sem exigir adendo;
sessão sem adendo recusada; troca de
``IRISAUTH_CODE_ID`` só com ``--code-change``, com a linha em ``DESVIOS.md``.

Tudo em ``tmp_path``; nada é lido de ``secrets/`` nem de ``results/``.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest
import yaml
from eth_utils import keccak, to_checksum_address

from irisauth.chain.wallet import hardhat_dev_addresses
from irisauth.testnet import config as C
from irisauth.testnet import plan as P
from irisauth.testnet import protocol as R
from testnet_guard import REPO_ROOT, loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

YAML_PATH = REPO_ROOT / "configs" / "testnet.yaml"
EXAMPLE_JOURNAL = REPO_ROOT / "tests" / "data" / "testnet_journal_exemplo.jsonl"
ARTIFACT = REPO_ROOT / "blockchain" / "artifacts" / "contracts" / "IrisRegistry.sol" / "IrisRegistry.json"

ACCOUNTS = {
    **{f"operator{i}": to_checksum_address("0x" + f"{0x10 + i:02x}" * 20) for i in range(1, 5)},
    **{f"holder{i}": to_checksum_address("0x" + f"{0x50 + i:02x}" * 20) for i in range(1, 4)},
}
#: Uma dona hipotética (endereço fabricado): o plano nunca a contém.
OWNER = "0x0B0b0b0b0B0B0B0B0b0b0b0b0B0B0B0B0B0b0B0b"
ZERO_WORD = "0x" + "00" * 32


def tokens(label: str):
    counter = {"k": 0}

    def take(n: int) -> bytes:
        counter["k"] += 1
        return hashlib.sha256(f"{label}:{counter['k']}".encode()).digest()[:n]

    return take


def scratch_cfg(tmp_path: Path, mutate=None) -> C.TestnetConfig:
    doc = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    for key in ("results", "wal", "deployments", "pinned"):
        doc["paths"][key] = str(tmp_path / "area" / key)
    if mutate:
        mutate(doc)
    path = tmp_path / "testnet.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return C.load_config(path, root=tmp_path)


def repo_cfg(root: Path, mutate=None) -> C.TestnetConfig:
    """Configuração com os caminhos relativos da raiz falsa ``root`` (área "do repositório")."""
    doc = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    if mutate:
        mutate(doc)
    path = root / "configs" / "testnet.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return C.load_config(path, root=root)


def pin(cfg: C.TestnetConfig) -> Path:
    path = cfg.path("pinned") / "IrisRegistry-abcdef012345.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"abi": []}\n', encoding="utf-8")
    return path


def word(value) -> str:
    if isinstance(value, bool):
        return "0x" + ("00" * 31) + ("01" if value else "00")
    text = value[2:].lower()
    return "0x" + text.rjust(64, "0")


# ---------------------------------------------------------------------------- estrutura
@pytest.fixture(scope="module")
def shipped():
    return C.load_config(YAML_PATH)


@pytest.fixture(scope="module")
def hoodi_plan(shipped):
    return P.build_plan(shipped, "hoodi", accounts=ACCOUNTS, token_bytes=tokens("a"), created_at="2026-11-16T00:00:00Z")


def test_sessions_spares_and_users(shipped, hoodi_plan):
    camp = shipped.campaign
    sessions = hoodi_plan["sessions"]
    assert len(sessions) == camp.regular_sessions + camp.spare_sessions == 10
    regular = [s for s in sessions if s["kind"] == "regular"]
    spare = [s for s in sessions if s["kind"] == "sobressalente"]
    assert len(regular) == 8 and len(spare) == 2
    assert [s["start_utc"] for s in regular] == list(camp.session_times_utc) * 2
    assert [s["day"] for s in regular] == [1] * 4 + [2] * 4 and [s["stage"] for s in regular] == ["d1"] * 4 + ["d2"] * 4
    assert all(s["start_utc"] is None and s["day"] is None for s in spare)
    assert [s["index"] for s in sessions] == list(range(10)) and [s["seed"] for s in sessions] == [camp.seed + i for i in range(10)]
    for s in sessions:
        assert len(s["warmup"]) == camp.warmup_users and len(s["users"]) == camp.users_per_session
        assert all(u["warmup"] for u in s["warmup"]) and not any(u["warmup"] for u in s["users"])
        assert all(u["holder"] == "holder1" for u in s["warmup"])  # vetor de gás do aquecimento comparável entre sessões
        assert sum(u["holder"] is not None for u in s["users"]) == 13  # metade de 25, arredondada
        for user in (*s["warmup"], *s["users"]):
            assert [st["step"] for st in user["steps"]] == list(range(1, 13))
            assert user["steps"][3]["sender"] == (user["holder"] or "operator1")
            assert all(st["sender"] == "operator1" for st in user["steps"] if st["step"] != 4)
            assert all(0.0 <= st["pause_s"] < 12.0 for st in user["steps"])
    ids = [st["op_id"] for st in P.iter_steps(hoodi_plan)]
    assert len(ids) == len(set(ids)) == 12 + 2 + 45 + 10 * 26 * 12 + 3 * 64
    assert hoodi_plan["bursts"]["items"][-1]["spare"] is True and len(hoodi_plan["bursts"]["items"]) == 3
    assert hoodi_plan["tip_arms"]["items"] == []


def _skeleton(plan: dict) -> list:
    out = []
    for st in P.iter_steps(plan):
        out.append((st["op_id"], st["function"], st["sender"], st.get("pause_s"), st.get("expected_decision"),
                    st.get("variant"), st.get("expect_revert"), st.get("gas_limit"), st.get("tip_gwei"),
                    tuple(a for a in st["args"] if isinstance(a, bool))))
    holders = [[u["holder"] for u in (*s["warmup"], *s["users"])] for s in plan["sessions"]]
    holders.append([s["holder"] for s in plan["degree0"]["gas_variants"]])
    return [out, holders]


def test_order_pauses_and_roles_are_deterministic_ids_are_not(shipped, hoodi_plan):
    other = P.build_plan(shipped, "hoodi", accounts=ACCOUNTS, token_bytes=tokens("b"))
    assert _skeleton(other) == _skeleton(hoodi_plan)
    assert other["sessions"][0]["users"][0]["user_id"] != hoodi_plan["sessions"][0]["users"][0]["user_id"]
    # sementes diferentes por sessão: as pausas não se repetem entre sessões
    first = [st["pause_s"] for st in hoodi_plan["sessions"][0]["users"][0]["steps"]]
    second = [st["pause_s"] for st in hoodi_plan["sessions"][1]["users"][0]["steps"]]
    assert first != second
    # a mesma semente nas duas redes: sessões pareadas
    sep = P.build_plan(shipped, "sepolia", accounts=ACCOUNTS, token_bytes=tokens("c"))
    assert [st.get("pause_s") for st in P.iter_steps(sep)] == [st.get("pause_s") for st in P.iter_steps(hoodi_plan)]


def test_roles_are_symbolic_and_owner_never_appears(hoodi_plan):
    assert hoodi_plan["accounts"]["owner"]["address"] is None
    assert {k: v["address"] for k, v in hoodi_plan["accounts"].items() if k != "owner"} == ACCOUNTS
    assert [hoodi_plan["accounts"][f"operator{i}"]["index"] for i in range(1, 5)] == [1, 2, 3, 4]
    assert [hoodi_plan["accounts"][f"holder{i}"]["index"] for i in range(1, 4)] == [5, 6, 7]
    text = json.dumps(hoodi_plan)
    assert OWNER.lower() not in text.lower()
    addresses = {a.lower() for a in re.findall(r"(?<![0-9a-fA-Fx])0x[0-9a-fA-F]{40}(?![0-9a-fA-F])", text)}
    targets = {s["set_operator_target"].lower() for s in hoodi_plan["degree0"]["gas_variants"]}
    assert addresses <= {a.lower() for a in ACCOUNTS.values()} | targets | {P.ZERO_ADDRESS}
    senders = {st["sender"] for st in P.iter_steps(hoodi_plan)}
    assert senders <= set(ACCOUNTS) | {"owner"}


def test_set_operator_targets_are_random_and_outside_the_wallet(hoodi_plan):
    samples = hoodi_plan["degree0"]["gas_variants"]
    targets = [s["set_operator_target"] for s in samples]
    assert len(set(targets)) == len(targets) == 3
    forbidden = {a.lower() for a in ACCOUNTS.values()} | {a.lower() for a in hardhat_dev_addresses()} | {OWNER.lower()}
    assert not {t.lower() for t in targets} & forbidden
    for sample in samples:
        ops = [st for st in sample["steps"] if st["function"] == "setOperator"]
        assert [st["variant"] for st in ops] == ["setOperator_authorize", "setOperator_deauthorize"]
        assert [st["args"] for st in ops] == [[sample["set_operator_target"], True], [sample["set_operator_target"], False]]
        assert all(st["sender"] == "owner" for st in ops)


def _random_values(plan: dict) -> set[str]:
    values: set[str] = set()
    users = [plan["degree0"]["smoke"]]
    for s in plan["sessions"]:
        users += [*s["warmup"], *s["users"]]
    for u in users:
        values.update(word(u[k]) for k in ("user_id", "h1", "h2", "h3"))
    for sample in plan["degree0"]["gas_variants"]:
        for u in sample["users"].values():
            values.update(word(u[k]) for k in ("user_id", "h1", "h2", "h3"))
        values.add(word(sample["unregistered_user_id"]))
        values.update(word(x) for x in sample["extra_hashes"])
        values.add(word(sample["set_operator_target"]))
    for probe in plan["degree0"]["negative_probes"]:
        if probe["function"] == "registerTemplate":
            values.update(word(x) for x in probe["args"][:2])
    for burst in plan["bursts"]["items"]:
        for entry in burst["entries"]:
            values.update(word(x) for x in entry["args"][:2])
    for item in plan["tip_arms"]["items"]:
        values.update(word(x) for x in item["args"][:2])
    return values


def test_every_calldata_word_is_plan_random_bool_holder_or_target(shipped):
    plan = P.build_plan(scratch_cfg_for_tips(shipped), "sepolia", accounts=ACCOUNTS, token_bytes=tokens("d"))
    random_words = _random_values(plan)
    holders = {word(ACCOUNTS[f"holder{i}"]) for i in range(1, 4)}
    operators = {word(ACCOUNTS[f"operator{i}"]) for i in range(1, 5)}
    allowed = random_words | holders | {word(True), word(False), ZERO_WORD}
    assert not operators & allowed and word(OWNER) not in allowed
    count = 0
    for st in P.iter_steps(plan):
        selector, words = P.decode_words(st["calldata"])
        assert selector == P.SELECTORS[st["function"]]
        assert len(words) == len(P.FUNCTION_SIGNATURES[st["function"]][1])
        for w in words:
            assert w in allowed, (st["op_id"], w)
        assert st["calldata"] == P.encode_call(st["function"], st["args"])
        count += 1
    assert count == 12 + 2 + 45 + 10 * 26 * 12 + 3 * 64 + 180


def scratch_cfg_for_tips(shipped: C.TestnetConfig) -> C.TestnetConfig:
    doc = shipped.to_dict()
    doc["campaign"]["tip_arms_gwei"] = [0.001, 0.1, 1.0]
    return C.parse_config(doc, root=shipped.root)


def test_tip_arms_and_bursts(shipped):
    cfg = scratch_cfg_for_tips(shipped)
    plan = P.build_plan(cfg, "sepolia", accounts=ACCOUNTS, token_bytes=tokens("e"))
    items = plan["tip_arms"]["items"]
    assert len(items) == 180 and sorted({i["tip_gwei"] for i in items}) == [0.001, 0.1, 1.0]
    assert all(sum(i["tip_gwei"] == arm for i in items) == P.TIP_ARM_SAMPLES for arm in (0.001, 0.1, 1.0))
    assert [i["tip_gwei"] for i in items][:10] != [0.001] * 10  # intercaladas ao acaso
    again = P.build_plan(cfg, "sepolia", accounts=ACCOUNTS, token_bytes=tokens("f"))
    assert [i["tip_gwei"] for i in again["tip_arms"]["items"]] == [i["tip_gwei"] for i in items]
    bursts = plan["bursts"]
    assert bursts["enabled"] is False and bursts["senders"] == ["operator1", "operator2", "operator3", "operator4"]
    for burst in bursts["items"]:
        assert len(burst["entries"]) == 64 and {e["function"] for e in burst["entries"]} == {"logVerification"}


def test_negative_probes(shipped, hoodi_plan):
    probes = hoodi_plan["degree0"]["negative_probes"]
    smoke = hoodi_plan["degree0"]["smoke"]
    assert smoke["holder"] == "holder1" and smoke["steps"][3]["sender"] == "holder1"
    assert [p["op_id"] for p in probes] == ["d0:sonda:1", "d0:sonda:2"]
    first, second = probes
    assert first["function"] == "registerTemplate" and first["sender"] == "holder3"
    assert second["function"] == "revokeTemplate" and second["sender"] == "holder2"
    assert second["args"] == [smoke["user_id"]] and second["after"] == smoke["steps"][-1]["op_id"]
    assert all(p["expect_revert"] == "NotAuthorized" and p["timed"] is False for p in probes)
    assert all(p["gas_limit"] == 60_000 for p in probes)
    sep = P.build_plan(shipped, "sepolia", accounts=ACCOUNTS, token_bytes=tokens("g"))
    assert all(p["gas_limit"] == 100_000 for p in sep["degree0"]["negative_probes"])
    # controles locais: mesmo plano, limites herdados da Hoodi (local_control.inherit)
    local = P.build_plan(shipped, "local", accounts=ACCOUNTS, token_bytes=tokens("h"))
    assert local["chainId"] == 31337 and all(p["gas_limit"] == 60_000 for p in local["degree0"]["negative_probes"])
    assert _skeleton(local)[0][:59] == _skeleton(hoodi_plan)[0][:59]  # bloco do degrau 0 idêntico ao da Hoodi


# ---------------------------------------------------------------------------- semântica (modelo do contrato)
class Model:
    """Modelo mínimo do IrisRegistry com titular (seção 3.1), para conferir a sequência do plano."""

    def __init__(self, accounts: dict[str, str]):
        self.addresses = {**accounts, "owner": OWNER}
        self.operators = {accounts[f"operator{i}"] for i in range(1, 5)}
        self.records: dict[str, dict] = {}
        self.used: set[str] = set()

    def authorized(self, sender: str) -> bool:
        return sender == OWNER or sender in self.operators

    def run(self, st: dict):
        sender = self.addresses[st["sender"]]
        fn, args = st["function"], st["args"]
        if fn == "setOperator":
            if sender != OWNER:
                return ("revert", "NotAuthorized")
            target, flag = args
            (self.operators.add if flag else self.operators.discard)(target)
            return ("ok", None)
        if fn == "revokeTemplate":
            rec = self.records.get(args[0], {"status": None, "holder": P.ZERO_ADDRESS})
            by_holder = sender == rec["holder"]
            if not by_holder and not self.authorized(sender):
                return ("revert", "NotAuthorized")
            if rec["status"] is None:
                return ("revert", "NotRegistered")
            if rec["status"] == "Revoked":
                return ("revert", "AlreadyRevoked")
            rec["status"] = "Revoked"
            return ("ok", None)
        if not self.authorized(sender):
            return ("revert", "NotAuthorized")
        if fn == "registerTemplate":
            uid, h, holder = args
            if uid in self.records:
                return ("revert", "AlreadyRegistered")
            if h in self.used:
                return ("revert", "TemplateHashAlreadyUsed")
            self.used.add(h)
            self.records[uid] = {"hash": h, "status": "Active", "holder": holder}
            return ("ok", None)
        if fn == "reissueTemplate":
            uid, h = args
            if uid not in self.records:
                return ("revert", "NotRegistered")
            if h in self.used:
                return ("revert", "TemplateHashAlreadyUsed")
            self.used.add(h)
            self.records[uid].update(hash=h, status="Active")
            return ("ok", None)
        uid, h, matched = args  # logVerification: nunca reverte
        rec = self.records.get(uid)
        accepted = bool(rec and rec["status"] == "Active" and rec["hash"] == h and matched)
        return ("ok", accepted)


def test_every_planned_sequence_gives_the_expected_decisions(hoodi_plan):
    model = Model(ACCOUNTS)
    d0 = hoodi_plan["degree0"]
    for st in d0["smoke"]["steps"]:
        outcome, decision = model.run(st)
        assert outcome == "ok" and (st["expected_decision"] is None or decision == st["expected_decision"]), st["op_id"]
    for probe in d0["negative_probes"]:
        assert model.run(probe) == ("revert", probe["expect_revert"])
    for sample in d0["gas_variants"]:
        for st in sample["steps"]:
            outcome, decision = model.run(st)
            assert outcome == "ok", (st["op_id"], decision)
            if st["expected_decision"] is not None:
                assert decision == st["expected_decision"], st["op_id"]
        assert sample["set_operator_target"] not in model.operators  # nenhuma conta estranha termina autorizada
    for session in hoodi_plan["sessions"]:
        for user in (*session["warmup"], *session["users"]):
            for st in user["steps"]:
                outcome, decision = model.run(st)
                assert outcome == "ok", st["op_id"]
                if st["expected_decision"] is not None:
                    assert decision == st["expected_decision"], st["op_id"]


def test_gas_variants_cover_the_fifteen_report_pairs():
    from irisauth.testnet.report import GAS_VARIANTS, LIFECYCLE_STEPS

    pairs = [(v, f, r) for _pos, v, f, r, _args, _d in P.GAS_VARIANT_SEQUENCE]
    assert len(pairs) == 15 and set(pairs) == set(GAS_VARIANTS)
    assert [(s, n, f, d) for s, n, f, _a, d in P.LIFECYCLE] == list(LIFECYCLE_STEPS)


def test_selectors_and_encoding_match_the_compiled_abi(hoodi_plan):
    from web3 import Web3

    artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    abi = artifact["abi"]
    by_name = {}
    for item in abi:
        if item.get("type") == "function" and item["name"] in P.FUNCTION_SIGNATURES:
            types = ",".join(i["type"] for i in item["inputs"])
            by_name[item["name"]] = "0x" + keccak(text=f"{item['name']}({types})").hex()[:8]
    assert by_name == dict(P.SELECTORS)
    codec = Web3().eth.contract(abi=abi)
    sample = [*hoodi_plan["degree0"]["smoke"]["steps"], *hoodi_plan["degree0"]["gas_variants"][0]["steps"]]
    for st in sample:
        args = [bytes.fromhex(a[2:]) if isinstance(a, str) and len(a) == 66 else a for a in st["args"]]
        assert codec.encode_abi(st["function"], args=args) == st["calldata"], st["op_id"]


# ---------------------------------------------------------------------------- contas
def test_accounts_must_match_the_configured_roles(shipped):
    with pytest.raises(P.PlanError, match="papéis"):
        P.build_plan(shipped, "hoodi", accounts={k: v for k, v in ACCOUNTS.items() if k != "holder3"})
    bad = dict(ACCOUNTS, holder1="0x" + "ab" * 20)  # minúsculas: sem checksum
    with pytest.raises(P.PlanError, match="checksum"):
        P.build_plan(shipped, "hoodi", accounts=bad)
    dup = dict(ACCOUNTS, holder2=ACCOUNTS["holder1"])
    with pytest.raises(P.PlanError, match="repetido"):
        P.build_plan(shipped, "hoodi", accounts=dup)


class FakeWallet:
    def __init__(self, operators, holders):
        self.operators, self.holders = tuple(operators), tuple(holders)


def test_wallet_must_match_the_plan(hoodi_plan):
    ops = [ACCOUNTS[f"operator{i}"] for i in range(1, 5)]
    holders = [ACCOUNTS[f"holder{i}"] for i in range(1, 4)]
    P.check_wallet_matches(hoodi_plan, FakeWallet(ops, holders))
    assert P.accounts_from_wallet(FakeWallet(ops, holders)) == ACCOUNTS
    with pytest.raises(P.PlanError, match="holder2"):
        P.check_wallet_matches(hoodi_plan, FakeWallet(ops, [holders[0], ops[0], holders[2]]))


# ---------------------------------------------------------------------------- gravação única
def test_plan_written_once_and_supersede_only_before_protocol(tmp_path):
    cfg = scratch_cfg(tmp_path)
    first = P.write_plan(cfg, "hoodi", accounts=ACCOUNTS, environ={})
    assert first.path == cfg.network_dir("hoodi") / "plano.json"
    assert first.sha256 == hashlib.sha256(first.path.read_bytes()).hexdigest()
    loaded = P.load_plan(cfg, "hoodi")
    assert loaded["configSha256"] == cfg.config_sha256() and loaded["codeId"] is None
    with pytest.raises(P.PlanError, match="já gravado"):
        P.write_plan(cfg, "hoodi", accounts=ACCOUNTS, environ={})
    again = P.write_plan(cfg, "hoodi", accounts=ACCOUNTS, supersede=True, environ={})
    assert again.archived == cfg.network_dir("hoodi") / "plano.1.json" and again.archived.exists()
    assert again.plan["supersedes"] == {"file": "plano.1.json", "sha256": first.sha256}
    R.protocol_path(cfg).write_text("{}", encoding="utf-8")
    with pytest.raises(P.PlanError, match="PROTOCOLO"):
        P.write_plan(cfg, "hoodi", accounts=ACCOUNTS, supersede=True, environ={})
    assert P.load_plan(cfg, "hoodi")["createdAt"] == again.plan["createdAt"]


def test_write_plan_in_repo_area_requires_code_id(tmp_path):
    cfg = repo_cfg(tmp_path)
    with pytest.raises(C.ConfigError, match="IRISAUTH_CODE_ID"):
        P.write_plan(cfg, "sepolia", accounts=ACCOUNTS, environ={})
    assert not P.plan_path(cfg, "sepolia").exists()
    result = P.write_plan(cfg, "sepolia", accounts=ACCOUNTS, environ={"IRISAUTH_CODE_ID": "c0de"})
    assert result.plan["codeId"] == "c0de" and result.path == tmp_path.resolve() / "results" / "testnet" / "sepolia" / "plano.json"


def test_load_plan_rejects_tampered_plans(tmp_path):
    cfg = scratch_cfg(tmp_path)
    path = P.write_plan(cfg, "hoodi", accounts=ACCOUNTS, environ={}).path
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["accounts"]["owner"]["address"] = OWNER
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(P.PlanError, match="dona"):
        P.load_plan(cfg, "hoodi")
    doc["accounts"]["owner"]["address"] = None
    doc["network"] = "sepolia"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(P.PlanError, match="outra rede"):
        P.load_plan(cfg, "hoodi")
    with pytest.raises(P.PlanError, match="ausente"):
        P.load_plan(cfg, "sepolia")


# ---------------------------------------------------------------------------- protocolo
def frozen_scratch(tmp_path: Path, mutate=None) -> C.TestnetConfig:
    cfg = scratch_cfg(tmp_path, mutate)
    for network in cfg.networks:
        P.write_plan(cfg, network, accounts=ACCOUNTS, environ={})
    pin(cfg)
    R.freeze_protocol(cfg, environ={})
    return cfg


def test_freeze_protocol_requires_plans_and_pinned_artifact(tmp_path):
    cfg = scratch_cfg(tmp_path)
    with pytest.raises(R.ProtocolError, match="plano ausente"):
        R.freeze_protocol(cfg, environ={})
    for network in cfg.networks:
        P.write_plan(cfg, network, accounts=ACCOUNTS, environ={})
    with pytest.raises(R.ProtocolError, match="artefato fixado"):
        R.freeze_protocol(cfg, environ={})
    pinned = pin(cfg)
    result = R.freeze_protocol(cfg, environ={})
    doc = json.loads(result.path.read_text(encoding="utf-8"))
    assert doc["configSha256"] == cfg.config_sha256()
    assert doc["plans"]["hoodi"] == {"file": "hoodi/plano.json",
                                     "sha256": hashlib.sha256(P.plan_path(cfg, "hoodi").read_bytes()).hexdigest()}
    assert doc["pinnedArtifact"] == {"file": "IrisRegistry-abcdef012345.json", "dir": "paths.pinned",
                                     "sha256": hashlib.sha256(pinned.read_bytes()).hexdigest()}
    assert doc["hypothesis"]["id"] == "H1" and doc["cutOrder"][0] == "degrau 3" and len(doc["cutOrder"]) == 6
    assert set(doc["exclusions"]["rules"]) >= {f"X{i}" for i in range(1, 10)}
    assert [item["degree"] for item in doc["ladder"]] == [0, 1, 2, 3]
    # PROTOCOLO.sha256 no formato de `shasum -a 256 -c`
    line = (cfg.results_dir / "PROTOCOLO.sha256").read_text(encoding="utf-8")
    assert line == f"{hashlib.sha256(result.path.read_bytes()).hexdigest()}  PROTOCOLO.json\n"
    # nenhum endereço de conta (nem a dona) no protocolo
    text = result.path.read_text(encoding="utf-8")
    assert not re.search(r"(?<![0-9a-fA-F])0x[0-9a-fA-F]{40}(?![0-9a-fA-F])", text)
    assert (cfg.results_dir / "DESVIOS.md").exists()
    with pytest.raises(R.ProtocolError, match="já existe"):
        R.freeze_protocol(cfg, environ={})


def test_freeze_refuses_plan_made_with_another_config(tmp_path):
    cfg = scratch_cfg(tmp_path)
    for network in cfg.networks:
        P.write_plan(cfg, network, accounts=ACCOUNTS, environ={})
    pin(cfg)
    edited = scratch_cfg(tmp_path, lambda d: d["campaign"].update(read_samples=31))
    with pytest.raises(R.ProtocolError, match="outra configuração"):
        R.freeze_protocol(edited, environ={})


def test_protocol_hash_covers_only_the_testnet_config(tmp_path):
    cfg = frozen_scratch(tmp_path)
    doc, _sha = R.load_protocol(cfg)
    assert doc["configSha256"] == cfg.config_sha256() == hashlib.sha256(
        C.canonical_json(cfg.to_dict()).encode("utf-8")).hexdigest()
    assert doc["configFile"] == "configs/testnet.yaml"


def test_check_frozen_accepts_the_frozen_state(tmp_path):
    cfg = frozen_scratch(tmp_path)
    state = R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={})
    assert state.protocol_sha256 == hashlib.sha256(R.protocol_path(cfg).read_bytes()).hexdigest()
    assert state.config_sha256 == cfg.config_sha256() and state.addendum_sha256 is None
    assert state.scratch_area is True and state.code_change is None and state.resolved.overridden == ()


def test_execute_in_scratch_area_requires_scratch_flag(tmp_path):
    cfg = frozen_scratch(tmp_path)
    with pytest.raises(R.ProtocolError, match="--scratch-area"):
        R.check_frozen(cfg, "hoodi", environ={})


def test_yaml_edited_after_freeze_is_refused(tmp_path):
    frozen_scratch(tmp_path)
    edited = scratch_cfg(tmp_path, lambda d: d["networks"]["hoodi"]["fees"].update(priority_gwei=0.5))
    with pytest.raises(R.ProtocolError, match="editado depois do freeze"):
        R.check_frozen(edited, "hoodi", scratch_flag=True, environ={})
    with pytest.raises(R.ProtocolError, match="difere da configuração congelada"):
        R.freeze_network(edited, "hoodi", environ={})


def test_protocol_plan_or_artifact_changed_is_refused(tmp_path):
    cfg = frozen_scratch(tmp_path)
    plan_file = P.plan_path(cfg, "sepolia")
    original = plan_file.read_bytes()
    plan_file.write_bytes(original.replace(b'"seed"', b'"seed" ', 1))
    with pytest.raises(R.ProtocolError, match="plano de sepolia"):
        R.check_frozen(cfg, "sepolia", scratch_flag=True, environ={})
    plan_file.write_bytes(original)
    pinned = next(cfg.path("pinned").glob("IrisRegistry-*.json"))
    pinned.write_text('{"abi": [1]}', encoding="utf-8")
    with pytest.raises(R.ProtocolError, match="artefato fixado"):
        R.check_frozen(cfg, "sepolia", scratch_flag=True, environ={})
    path = R.protocol_path(cfg)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(R.ProtocolError, match="PROTOCOLO.sha256"):
        R.check_frozen(cfg, "sepolia", scratch_flag=True, environ={})
    path.unlink()
    with pytest.raises(R.ProtocolError, match="ausente"):
        R.check_frozen(cfg, "sepolia", scratch_flag=True, environ={})


def _degree0_journal(cfg: C.TestnetConfig, network: str) -> None:
    target = cfg.network_dir(network) / "sessoes" / "d0" / "journal.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(EXAMPLE_JOURNAL, target)


def test_measured_gas_from_journals(tmp_path):
    cfg = scratch_cfg(tmp_path)
    _degree0_journal(cfg, "hoodi")
    gas = R.measured_gas(cfg.network_dir("hoodi"))
    assert gas["registerTemplate"] == {"max": 94811, "min": 94811, "n": 1, "values": [94811]}  # status 0 fora
    assert gas["logVerification"]["max"] == 32991 and gas["logVerification"]["n"] == 3
    assert gas["revokeTemplate"]["max"] == 32211 and gas["transfer"]["max"] == 21000


def test_session_requires_addendum_and_freeze_network_writes_it(tmp_path):
    cfg = frozen_scratch(tmp_path)
    with pytest.raises(R.ProtocolError, match="sem ADENDO.json"):
        R.check_frozen(cfg, "hoodi", require_addendum=True, scratch_flag=True, environ={})
    deployments = cfg.path("deployments")
    deployments.mkdir(parents=True, exist_ok=True)
    (deployments / "hoodi.json").write_text(json.dumps({
        "schema": "irisauth-deployment/2", "address": "0x5FbDB2315678afecb367f032d93F642f64180aa3",
        "owner": OWNER, "ownerSource": "mnemonic"}), encoding="utf-8")
    _degree0_journal(cfg, "hoodi")
    result = R.freeze_network(cfg, "hoodi", overrides={"gas.limit_source": "ceiling"},
                              justifications={"gas.limit_source": "falta de gás com limite estimado no degrau 0"},
                              environ={})
    doc = result.document
    assert doc["overrides"]["gas.expected.registerTemplate"] == 94811
    assert doc["overrides"]["gas.expected.logVerification"] == 32991
    assert "gas.expected.transfer" not in doc["overrides"]  # medido igual ao YAML
    assert doc["record"]["owner"] == OWNER and doc["record"]["contract"].startswith("0x5FbDB")
    assert doc["record"]["deploymentSha256"] == hashlib.sha256((deployments / "hoodi.json").read_bytes()).hexdigest()
    assert all(doc["justifications"][k].strip() for k in doc["overrides"])
    assert (cfg.network_dir("hoodi") / "ADENDO.sha256").read_text(encoding="utf-8") == f"{result.sha256}  ADENDO.json\n"
    log = [json.loads(x) for x in (cfg.network_dir("hoodi") / "congelamento.jsonl").read_text().splitlines()]
    assert log[-1]["sha256"] == result.sha256 and log[-1]["event"] == "ADDENDUM"
    state = R.check_frozen(cfg, "hoodi", require_addendum=True, scratch_flag=True, environ={})
    assert state.addendum_sha256 == result.sha256
    assert "gas.limit_source" in state.resolved.overridden
    assert state.resolved.network.gas.expected["revokeTemplate"] == 32211
    with pytest.raises(R.ProtocolError, match="gravação única"):
        R.freeze_network(cfg, "hoodi", environ={})


def test_second_addendum_needs_supersede_and_writes_deviation(tmp_path):
    cfg = frozen_scratch(tmp_path)
    first = R.freeze_network(cfg, "sepolia", environ={})
    second = R.freeze_network(cfg, "sepolia", overrides={"fees.priority_gwei": 1.0},
                              justifications={"fees.priority_gwei": "regra da gorjeta do degrau 0 disparou"},
                              supersede="regra da gorjeta da Sepolia", environ={})
    assert second.archived == cfg.network_dir("sepolia") / "ADENDO.1.json"
    assert (cfg.network_dir("sepolia") / "ADENDO.1.sha256").exists()
    assert second.document["supersedes"]["sha256"] == first.sha256
    deviations = R.read_deviations(cfg)
    assert deviations[-1]["kind"] == "adendo_substituido" and deviations[-1]["network"] == "sepolia"
    state = R.check_frozen(cfg, "sepolia", require_addendum=True, scratch_flag=True, environ={})
    assert state.addendum_sha256 == second.sha256 and state.resolved.network.fees.priority_gwei == 1.0


def test_addendum_registry_must_match(tmp_path):
    cfg = frozen_scratch(tmp_path)
    result = R.freeze_network(cfg, "hoodi", environ={})
    log = cfg.network_dir("hoodi") / "congelamento.jsonl"
    entry = json.loads(log.read_text().splitlines()[-1])
    entry["sha256"] = "f" * 64
    log.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    with pytest.raises(R.ProtocolError, match="registrado quando foi criado"):
        R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={})
    log.unlink()
    with pytest.raises(R.ProtocolError, match="sem registro"):
        R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={})
    # adendo trocado junto com o ADENDO.sha256: o registro do congelamento ainda pega
    log.write_text(json.dumps({"event": "ADDENDUM", "file": "ADENDO.json", "sha256": result.sha256}) + "\n")
    path = cfg.network_dir("hoodi") / "ADENDO.json"
    doc = json.loads(path.read_text())
    doc["record"]["notes"] = "trocado"
    path.write_text(json.dumps(doc))
    (cfg.network_dir("hoodi") / "ADENDO.sha256").write_text(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ADENDO.json\n")
    with pytest.raises(R.ProtocolError, match="registrado quando foi criado"):
        R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={})


def _frozen_with_addendum(tmp_path: Path) -> tuple[C.TestnetConfig, Path]:
    """Protocolo congelado, registro de implantação e adendo com sobreposição na Hoodi."""
    cfg = frozen_scratch(tmp_path)
    deployments = cfg.path("deployments")
    deployments.mkdir(parents=True, exist_ok=True)
    (deployments / "hoodi.json").write_text(json.dumps({
        "schema": "irisauth-deployment/2", "address": "0x5FbDB2315678afecb367f032d93F642f64180aa3",
        "owner": OWNER, "ownerSource": "mnemonic"}), encoding="utf-8")
    result = R.freeze_network(cfg, "hoodi", overrides={"gas.limit_source": "ceiling"},
                              justifications={"gas.limit_source": "teste da trava A19"},
                              use_measured_gas=False, environ={})
    assert R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={}).addendum_sha256 == result.sha256
    return cfg, result.path


@pytest.mark.parametrize("require_addendum", [False, True])
def test_deleted_addendum_is_refused_even_without_require_addendum(tmp_path, require_addendum):
    # Sem a conferência, fund/smoke/sweep/deploy etc. rodariam com o YAML puro (sem gas.limit_source=ceiling).
    cfg, path = _frozen_with_addendum(tmp_path)
    path.unlink()
    with pytest.raises(R.ProtocolError, match="registrado em congelamento.jsonl e ausente"):
        R.check_frozen(cfg, "hoodi", require_addendum=require_addendum, scratch_flag=True, environ={})
    # apagar também o ADENDO.sha256 não muda nada: o diário do congelamento ainda o registra
    path.with_name("ADENDO.sha256").unlink()
    with pytest.raises(R.ProtocolError, match="registrado em congelamento.jsonl e ausente"):
        R.check_frozen(cfg, "hoodi", require_addendum=require_addendum, scratch_flag=True, environ={})


def test_refreezing_a_deleted_addendum_needs_supersede_and_writes_deviation(tmp_path):
    # apagar e regravar sem desvio apagaria o rastro: o novo adendo exige --supersede e vai para DESVIOS.md
    cfg, path = _frozen_with_addendum(tmp_path)
    old_sha = R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={}).addendum_sha256
    path.unlink()
    with pytest.raises(R.ProtocolError, match="exige --supersede"):
        R.freeze_network(cfg, "hoodi", use_measured_gas=False, environ={})
    assert not path.exists()
    result = R.freeze_network(cfg, "hoodi", use_measured_gas=False, supersede="adendo apagado por engano",
                              environ={})
    assert result.document["supersedes"] == {"file": None, "sha256": old_sha, "reason": "adendo apagado por engano"}
    assert (cfg.network_dir("hoodi") / "ADENDO.1.sha256").exists()  # o ADENDO.sha256 órfão foi arquivado
    deviations = R.read_deviations(cfg)
    assert deviations[-1]["kind"] == "adendo_ausente_substituido" and deviations[-1]["network"] == "hoodi"
    state = R.check_frozen(cfg, "hoodi", require_addendum=True, scratch_flag=True, environ={})
    assert state.addendum_sha256 == result.sha256 and state.resolved.overridden == ()


def test_deleted_addendum_sha_is_refused(tmp_path):
    cfg, path = _frozen_with_addendum(tmp_path)
    path.with_name("ADENDO.sha256").unlink()
    with pytest.raises(R.ProtocolError, match="ADENDO.sha256 ausente"):
        R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={})


def test_addendum_sha_without_addendum_is_refused(tmp_path):
    # ADENDO.json e congelamento.jsonl apagados juntos: o ADENDO.sha256 que ficou denuncia
    cfg, path = _frozen_with_addendum(tmp_path)
    path.unlink()
    (cfg.network_dir("hoodi") / "congelamento.jsonl").unlink()
    with pytest.raises(R.ProtocolError, match="ADENDO.sha256 sem ADENDO.json"):
        R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={})


def test_deployment_record_must_match_the_addendum(tmp_path):
    cfg, _path = _frozen_with_addendum(tmp_path)
    record = cfg.path("deployments") / "hoodi.json"
    original = record.read_bytes()
    doc = json.loads(original)
    doc["address"] = "0x" + "ab" * 20  # alvo de contrato trocado depois do adendo
    record.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(R.ProtocolError, match="deploymentSha256"):
        R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={})
    record.unlink()
    with pytest.raises(R.ProtocolError, match="ausente"):
        R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={})
    record.write_bytes(original)
    assert R.check_frozen(cfg, "hoodi", scratch_flag=True, environ={}).addendum_sha256 is not None


def test_addendum_without_deployment_sha_does_not_need_the_record(tmp_path):
    # adendo gravado sem registro de implantação (não traz deploymentSha256): nada a conferir
    cfg = frozen_scratch(tmp_path)
    result = R.freeze_network(cfg, "sepolia", environ={})
    assert "deploymentSha256" not in result.document["record"]
    assert R.check_frozen(cfg, "sepolia", scratch_flag=True, environ={}).addendum_sha256 == result.sha256


def test_freeze_network_refuses_forbidden_key_and_writes_nothing(tmp_path):
    cfg = frozen_scratch(tmp_path)
    with pytest.raises(C.ConfigError, match="lista fechada"):
        R.freeze_network(cfg, "hoodi", overrides={"rpc.requests_per_second": 99},
                         justifications={"rpc.requests_per_second": "mais rápido"}, environ={})
    assert not (cfg.network_dir("hoodi") / "ADENDO.json").exists()
    assert not (cfg.network_dir("hoodi") / "congelamento.jsonl").exists()


def _manifest(root: Path, name: str, files: dict[str, str]) -> Path:
    folder = root / "execucoes" / name
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"{hashlib.sha256(v.encode()).hexdigest()}  ./{k}" for k, v in sorted(files.items())]
    (folder / "MANIFESTO_SHA256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def test_code_change_needs_flag_and_writes_deviation(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    old_dir = _manifest(root, "2026-11-18_1000_testnet", {"src/a.py": "1", "src/b.py": "2"})
    new_dir = _manifest(root, "2026-11-19_1000_testnet-2", {"src/a.py": "1", "src/b.py": "3", "src/report.py": "4"})
    id_a, id_b = "a" * 64, "b" * 64
    env_a = {"IRISAUTH_CODE_ID": id_a, "IRISAUTH_CODE_DIR": str(old_dir)}
    env_b = {"IRISAUTH_CODE_ID": id_b, "IRISAUTH_CODE_DIR": str(new_dir)}
    cfg = repo_cfg(root)
    assert cfg.scratch_area is False
    for network in cfg.networks:
        P.write_plan(cfg, network, accounts=ACCOUNTS, environ=env_a)
    pin(cfg)
    with pytest.raises(C.ConfigError, match="IRISAUTH_CODE_ID"):
        R.freeze_protocol(cfg, environ={})
    doc = R.freeze_protocol(cfg, environ=env_a).document
    assert doc["codeId"] == id_a and doc["frozenCopy"] == old_dir.name and doc["scratchArea"] is False
    with pytest.raises(C.ConfigError, match="IRISAUTH_CODE_ID"):
        R.check_frozen(cfg, "hoodi", environ={})
    assert R.check_frozen(cfg, "hoodi", environ=env_a).code_change is None
    with pytest.raises(R.ProtocolError, match="--code-change"):
        R.check_frozen(cfg, "hoodi", environ=env_b)
    state = R.check_frozen(cfg, "hoodi", code_change="relatório e controles locais", environ=env_b)
    change = state.code_change
    assert change["old_code_id"] == id_a and change["new_code_id"] == id_b and change["kind"] == "code_change"
    assert change["files"] == {"available": True, "added": ["src/report.py"], "removed": [], "changed": ["src/b.py"]}
    text = (cfg.results_dir / "DESVIOS.md").read_text(encoding="utf-8")
    assert "[code_change] relatório e controles locais" in text
    # o novo identificador passa a ser o último aceito: sem a flag de novo
    assert R.check_frozen(cfg, "sepolia", environ=env_b).code_change is None
    with pytest.raises(R.ProtocolError, match="--code-change"):
        R.check_frozen(cfg, "sepolia", environ=env_a)
    assert [e["code_id"] for e in R.accepted_code_ids(cfg, R.load_protocol(cfg)[0])] == [id_a, id_b]


def test_deviation_text_rules(tmp_path):
    cfg = scratch_cfg(tmp_path)
    entry = R.append_deviation(cfg, "sessao_sobressalente", "sessão 3\nfora da janela --> repetida", data={"index": 3},
                               now="2026-11-21T12:00:00Z")
    assert entry["reason"] == "sessão 3 fora da janela --> repetida"
    assert R.read_deviations(cfg) == [entry]
    with pytest.raises(R.ProtocolError, match="64 hexadecimais"):
        R.append_deviation(cfg, "nota", "chave " + "ab" * 32)
    with pytest.raises(R.ProtocolError, match="tipo"):
        R.append_deviation(cfg, "Tipo Ruim", "x")
    assert len(R.read_deviations(cfg)) == 1
