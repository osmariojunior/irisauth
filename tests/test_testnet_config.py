"""Testes do leitor estrito ``irisauth.testnet.config`` e de ``configs/testnet.yaml``: puros, sem rede.

Cobrem (seção 7.2 do projeto, U6): chave desconhecida, repetida ou ausente é erro; teto de rede
pública sem padrão; ``http`` e URL com credencial recusados (os quatro casos da regra de URL);
chain ID fora da lista recusado; caminhos resolvidos por ``IRISAUTH_ROOT``; área de ensaio; para
cada operação e rede, ``ceilings ≥ ceil(margem × 1,015 × expected)`` e ``deploy ≤ 16.777.216``;
``expected`` da Hoodi igual aos máximos de ``blockchain/reports/gas.json``; ``limit_source:
ceiling`` só pelo adendo; adendo de lista fechada (chave proibida, teto acima de ``HARD_CAPS``,
``ADENDO.sha256`` divergente, gorjeta fora dos dois casos registrados); ``resolve`` aplica o adendo
por cima e lista as chaves sobrepostas; braços locais herdam ``gas``, ``fees`` e ``caps`` da Hoodi.

Os YAML alterados são escritos em ``tmp_path``; nada é lido de ``secrets/`` nem de ``results/``.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from irisauth.chain.networks import HARD_CAPS, TX_GAS_LIMIT_CAP, SafetyRefusal
from irisauth.testnet import config as C
from testnet_guard import REPO_ROOT, loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

YAML_PATH = REPO_ROOT / "configs" / "testnet.yaml"
GAS_JSON = REPO_ROOT / "blockchain" / "reports" / "gas.json"


def base_doc() -> dict:
    return yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))


def write_yaml(tmp_path: Path, doc: dict, name: str = "testnet.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def scratch_doc(tmp_path: Path) -> dict:
    doc = base_doc()
    for key in ("results", "wal", "deployments", "pinned"):
        doc["paths"][key] = str(tmp_path / "area" / key)
    return doc


def load(tmp_path: Path, doc: dict) -> C.TestnetConfig:
    return C.load_config(write_yaml(tmp_path, doc), root=tmp_path)


# ---------------------------------------------------------------------------- arquivo versionado
def test_shipped_yaml_loads_and_is_strict_schema():
    cfg = C.load_config(YAML_PATH)
    assert cfg.schema == C.CONFIG_SCHEMA
    assert set(cfg.networks) == {"hoodi", "sepolia"}
    assert cfg.network("hoodi").chain_id == 560048 and cfg.network("hoodi").role == "principal"
    assert cfg.network("sepolia").chain_id == 11155111 and cfg.network("sepolia").role == "secundaria"
    assert cfg.network("hoodi").expected_rules == "osaka" and cfg.network("sepolia").expected_rules == "amsterdam"
    raw = base_doc()
    assert "_base_" not in raw and "protocol" not in raw  # independente: não herda perfil nem usa protocol.seeds
    assert not C._HEX64_RE.search(YAML_PATH.read_text(encoding="utf-8"))


def test_default_config_path_is_the_code_tree_yaml():
    assert C.default_config_path() == YAML_PATH
    assert C.load_config().config_sha256() == C.load_config(YAML_PATH).config_sha256()


def test_operations_match_sender():
    from irisauth.chain.sender import OPERATION_NAMES

    assert tuple(C.OPERATIONS) == tuple(OPERATION_NAMES)


@pytest.mark.parametrize("network", ["hoodi", "sepolia"])
def test_ceilings_cover_expected_with_margin_and_eip7825(network):
    net = C.load_config(YAML_PATH).network(network)
    for op in C.OPERATIONS:
        margin = Fraction(str(net.gas.transfer_margin if op == "transfer" else net.gas.margin))
        need = math.ceil(margin * Fraction(1015, 1000) * net.gas.expected[op])
        assert net.gas.ceilings[op] >= need, (network, op, net.gas.ceilings[op], need)
        assert net.gas.ceilings[op] <= TX_GAS_LIMIT_CAP
        # o limite de cada transação é conferido à parte: teto x max_fee_cap <= max_tx_fee
        assert net.gas.ceilings[op] * net.fees.max_fee_cap_wei <= net.caps.max_tx_fee_wei
    assert net.gas.ceilings["deploy"] <= 16_777_216


def test_design_values_of_the_ceiling_check():
    # conferência da seção 2.5 com os valores de hoje
    sep = C.load_config(YAML_PATH).network("sepolia")
    assert sep.gas.min_ceiling("registerTemplate") == 447_869
    assert sep.gas.min_ceiling("deploy") == 6_978_125
    assert sep.gas.min_ceiling("transfer") == 218_053


def test_hoodi_expected_equals_gas_json_maxima():
    report = json.loads(GAS_JSON.read_text(encoding="utf-8"))
    assert report["network"]["hardfork"] == "osaka"
    maxima: dict[str, int] = {"deploy": int(report["deployment"]["gasUsed"]), "transfer": 21_000}
    for block in ("operations", "operationsSentByOwner", "administration"):
        for scenario in report[block].values():
            op = scenario["operation"]
            maxima[op] = max(maxima.get(op, 0), int(scenario["max"]), *map(int, scenario["samples"]))
    hoodi = C.load_config(YAML_PATH).network("hoodi")
    assert dict(hoodi.gas.expected) == maxima
    assert set(maxima) == set(C.OPERATIONS)


def test_caps_and_funding_within_hard_caps():
    cfg = C.load_config(YAML_PATH)
    for net in cfg.networks.values():
        hard = HARD_CAPS[net.chain_id]
        assert net.caps.max_total_fee_wei <= hard.max_total_fee_wei
        assert net.funding.max_total_wei <= hard.max_funding_wei
        assert net.fees.max_fee_cap_wei <= hard.max_fee_per_gas_wei
        policy = net.fee_policy()
        assert policy.max_fee_cap_wei == net.fees.max_fee_cap_wei
        caps = net.spend_caps()
        assert caps.max_total_fee_wei == net.caps.max_total_fee_wei and caps.max_funding_wei == net.funding.max_total_wei
        gas = net.gas_policy()
        assert gas.limit_source == "estimate" and dict(gas.expected) == dict(net.gas.expected)


def test_endpoints_build_guard_endpoints_and_guard_options():
    from irisauth.chain.rpcguard import Endpoint, RpcGuard

    cfg = C.load_config(YAML_PATH)
    eps = cfg.network("hoodi").guard_endpoints()
    assert [e.role for e in eps] == ["send", "witness", "fallback"] and all(isinstance(e, Endpoint) for e in eps)
    assert "url" not in repr(cfg.network("hoodi").endpoints[0])
    params = set(inspect.signature(RpcGuard.__init__).parameters)
    assert set(cfg.rpc.guard_options()) <= params
    assert cfg.rpc.guard_options(burst=True)["requests_per_second"] == 12
    assert cfg.network("hoodi").checkpoints and cfg.network("sepolia").checkpoints


def test_local_arms_inherit_hoodi_gas_fees_caps():
    cfg = C.load_config(YAML_PATH)
    local, hoodi = cfg.local_network(), cfg.network("hoodi")
    assert local.chain_id == 31337 and local.name == "local"
    assert local.gas == hoodi.gas and local.fees == hoodi.fees and local.caps == hoodi.caps
    assert local.funding == hoodi.funding
    assert [e.url for e in local.endpoints] == ["http://127.0.0.1:8549"]
    assert local.fee_policy().max_fee_cap_wei == hoodi.fee_policy().max_fee_cap_wei
    assert cfg.local_control.arm("local-12s").block_time_ms == 12_000
    assert cfg.local_control.arm("local-1s").optional is True
    with pytest.raises(C.ConfigError):
        cfg.local_control.arm("local-99s")


# ---------------------------------------------------------------------------- estrito
def test_config_error_is_a_safety_refusal():
    assert issubclass(C.ConfigError, SafetyRefusal) and C.ConfigError.exit_code == 2


@pytest.mark.parametrize("where", ["top", "rpc", "network", "fees", "campaign", "arm"])
def test_unknown_key_is_an_error(tmp_path, where):
    doc = base_doc()
    target = {"top": doc, "rpc": doc["rpc"], "network": doc["networks"]["hoodi"],
              "fees": doc["networks"]["hoodi"]["fees"], "campaign": doc["campaign"],
              "arm": doc["local_control"]["arms"][0]}[where]
    target["disable_safety"] = True
    with pytest.raises(C.ConfigError, match="desconhecida"):
        load(tmp_path, doc)


def test_duplicate_key_is_an_error(tmp_path):
    text = YAML_PATH.read_text(encoding="utf-8").replace(
        "  max_consecutive_failures: 3\n", "  max_consecutive_failures: 3\n  max_consecutive_failures: 99\n")
    path = tmp_path / "dup.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(C.ConfigError, match="repetida"):
        C.load_config(path, root=tmp_path)


@pytest.mark.parametrize("section,key", [("caps", "max_total_fee_eth"), ("caps", "max_tx_fee_eth"),
                                         ("funding", "max_total_eth"), ("fees", "max_fee_cap_gwei")])
def test_public_network_caps_have_no_default(tmp_path, section, key):
    doc = base_doc()
    del doc["networks"]["sepolia"][section][key]
    with pytest.raises(C.ConfigError, match="ausente"):
        load(tmp_path, doc)


def test_missing_section_is_an_error(tmp_path):
    doc = base_doc()
    del doc["networks"]["hoodi"]["caps"]
    with pytest.raises(C.ConfigError, match="ausente"):
        load(tmp_path, doc)


def test_type_errors(tmp_path):
    doc = base_doc()
    doc["networks"]["hoodi"]["gas"]["ceilings"]["deploy"] = True
    with pytest.raises(C.ConfigError, match="inteiro"):
        load(tmp_path, doc)
    doc = base_doc()
    doc["campaign"]["negative_probes"] = "sim"
    with pytest.raises(C.ConfigError, match="true ou false"):
        load(tmp_path, doc)


def test_hex64_string_is_refused(tmp_path):
    text = YAML_PATH.read_text(encoding="utf-8").replace("explorer: https://hoodi.etherscan.io",
                                                         "explorer: https://hoodi.etherscan.io # " + "ab" * 32)
    path = tmp_path / "hex.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(C.ConfigError, match="64 hexadecimais"):
        C.load_config(path, root=tmp_path)


def test_yaml_syntax_error_is_config_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("schema: [irisauth\n", encoding="utf-8")
    with pytest.raises(C.ConfigError, match="YAML inválido"):
        C.load_config(path, root=tmp_path)
    with pytest.raises(C.ConfigError, match="não encontrada"):
        C.load_config(tmp_path / "nada.yaml", root=tmp_path)


# ---------------------------------------------------------------------------- redes e URLs
@pytest.mark.parametrize("chain_id,match", [(1, "mainnet"), (5, "fora da lista"), (31337, "não é o chain ID"),
                                            (11155111, "não é o chain ID")])
def test_chain_id_outside_list_or_mismatch_is_refused(tmp_path, chain_id, match):
    doc = base_doc()
    doc["networks"]["hoodi"]["chain_id"] = chain_id
    with pytest.raises(C.ConfigError, match=match):
        load(tmp_path, doc)


def test_unknown_network_name_is_refused(tmp_path):
    doc = base_doc()
    doc["networks"]["holesky"] = copy.deepcopy(doc["networks"]["sepolia"])
    with pytest.raises(C.ConfigError, match="rede desconhecida"):
        load(tmp_path, doc)


@pytest.mark.parametrize("url,ok", [
    ("http://exemplo.org", False),            # sem TLS fora do loopback
    ("http://localhost:8545", False),         # nome resolvível com http
    ("http://127.0.0.1:18545", True),         # loopback literal (servidor falso dos testes, controles locais)
    ("http://[::1]:18545", True),
    ("https://user:senha@rpc.exemplo.org", False),  # credencial embutida
    ("https://rpc.exemplo.org/v3/0123456789abcdef0123", False),  # caminho longo (chave) em arquivo versionado
    ("https://rpc.exemplo.org/?apikey=x", False),
    ("ftp://rpc.exemplo.org", False),
])
def test_url_rule_in_reader(tmp_path, url, ok):
    doc = base_doc()
    doc["networks"]["hoodi"]["endpoints"][2]["url"] = url
    if ok:
        assert load(tmp_path, doc).network("hoodi").endpoint("fallback").url == url
    else:
        with pytest.raises(C.ConfigError) as info:
            load(tmp_path, doc)
        assert "senha" not in str(info.value) and "0123456789abcdef0123" not in str(info.value)


def test_mainnet_probe_urls_need_two_distinct_https(tmp_path):
    doc = base_doc()
    doc["mainnet_probe_urls"] = doc["mainnet_probe_urls"][:1]
    with pytest.raises(C.ConfigError, match="dois pontos"):
        load(tmp_path, doc)
    doc = base_doc()
    doc["mainnet_probe_urls"][1] = "http://mainnet.exemplo.org"
    with pytest.raises(C.ConfigError, match="sem TLS"):
        load(tmp_path, doc)


def test_endpoint_roles_and_distinct_operators(tmp_path):
    doc = base_doc()
    doc["networks"]["hoodi"]["endpoints"][1]["role"] = "send"
    with pytest.raises(C.ConfigError, match="exatamente um ponto"):
        load(tmp_path, doc)
    doc = base_doc()
    doc["networks"]["hoodi"]["endpoints"][1]["operator"] = "Allnodes"
    with pytest.raises(C.ConfigError, match="operadores distintos"):
        load(tmp_path, doc)


def test_private_rpc_network_must_be_configured(tmp_path):
    doc = base_doc()
    doc["private_rpc_network"] = "holesky"
    with pytest.raises(C.ConfigError, match="private_rpc_network"):
        load(tmp_path, doc)
    doc["private_rpc_network"] = "sepolia"
    assert load(tmp_path, doc).private_rpc_network == "sepolia"


# ---------------------------------------------------------------------------- gás e tetos
def test_limit_source_ceiling_only_through_addendum(tmp_path):
    doc = base_doc()
    doc["networks"]["sepolia"]["gas"]["limit_source"] = "ceiling"
    with pytest.raises(C.ConfigError, match="só entra pelo adendo"):
        load(tmp_path, doc)


def test_ceiling_below_margin_is_refused(tmp_path):
    doc = base_doc()
    doc["networks"]["hoodi"]["gas"]["ceilings"]["registerTemplate"] = 120_000  # < ceil(1,25 x 1,015 x 94.920)
    with pytest.raises(C.ConfigError, match="abaixo de ceil"):
        load(tmp_path, doc)


def test_ceiling_above_eip7825_is_refused(tmp_path):
    doc = base_doc()
    doc["networks"]["sepolia"]["gas"]["ceilings"]["deploy"] = 16_777_217
    with pytest.raises(C.ConfigError, match="EIP-7825"):
        load(tmp_path, doc)


def test_ceiling_times_fee_cap_above_tx_fee_is_refused(tmp_path):
    doc = base_doc()
    doc["networks"]["hoodi"]["caps"]["max_tx_fee_eth"] = 0.005  # 1.500.000 x 5 gwei = 0,0075
    with pytest.raises(C.ConfigError, match="max_tx_fee_eth"):
        load(tmp_path, doc)


@pytest.mark.parametrize("section,key,value,match", [
    ("caps", "max_total_fee_eth", 1.5, "teto máximo do código"),
    ("funding", "max_total_eth", 1.01, "teto máximo do código"),
    ("fees", "max_fee_cap_gwei", 25.0, "teto máximo"),
    ("funding", "max_per_account_eth", 0.5, "maior que funding.max_total_eth"),
])
def test_values_above_hard_caps_are_refused(tmp_path, section, key, value, match):
    doc = base_doc()
    doc["networks"]["hoodi"][section][key] = value
    with pytest.raises(C.ConfigError, match=match):
        load(tmp_path, doc)


def test_replacement_bump_below_ten_percent_is_refused(tmp_path):
    doc = base_doc()
    doc["networks"]["hoodi"]["replacement"]["bump_percent"] = 5
    with pytest.raises(C.ConfigError, match="bump_percent"):
        load(tmp_path, doc)


def test_campaign_rules(tmp_path):
    doc = base_doc()
    doc["campaign"]["session_times_utc"] = ["12:00", "25:00"]
    with pytest.raises(C.ConfigError, match="HH:MM"):
        load(tmp_path, doc)
    doc = base_doc()
    doc["campaign"]["bursts"]["per_sender"] = 17
    with pytest.raises(C.ConfigError, match="no máximo 16"):
        load(tmp_path, doc)
    doc = base_doc()
    doc["campaign"]["pause"] = {"low_s": 5.0, "high_s": 5.0}
    with pytest.raises(C.ConfigError, match="high_s"):
        load(tmp_path, doc)


def test_wallet_derivation_is_fixed_in_code(tmp_path):
    doc = base_doc()
    doc["wallet"]["derivation"] = "m/44'/60'/1'/0/{index}"
    with pytest.raises(C.ConfigError, match="derivation"):
        load(tmp_path, doc)
    doc = base_doc()
    doc["wallet"]["holder_indices"] = [4, 5, 6]
    with pytest.raises(C.ConfigError, match="repetidos"):
        load(tmp_path, doc)


# ---------------------------------------------------------------------------- caminhos
def test_paths_resolved_by_irisauth_root(tmp_path, monkeypatch):
    root, elsewhere = tmp_path / "raiz", tmp_path / "outro"
    root.mkdir()
    elsewhere.mkdir()
    monkeypatch.setenv("IRISAUTH_ROOT", str(root))
    monkeypatch.chdir(elsewhere)  # o diretório corrente nunca entra na resolução
    cfg = C.load_config(YAML_PATH)
    assert cfg.root == root.resolve()
    assert cfg.results_dir == root.resolve() / "results" / "testnet"
    assert cfg.path("secrets_env") == root.resolve() / "secrets" / "testnet.env"
    assert cfg.path("pinned") == root.resolve() / "blockchain" / "deployments" / "pinned"
    assert cfg.wal_dir("hoodi") == root.resolve() / "artifacts" / "testnet" / "hoodi" / "wal"
    assert cfg.network_dir("sepolia") == root.resolve() / "results" / "testnet" / "sepolia"
    assert cfg.scratch_area is False and cfg.scratch_banner() is None
    with pytest.raises(C.ConfigError):
        cfg.path("nada")


def test_scratch_area_accepts_absolute_data_paths(tmp_path):
    cfg = load(tmp_path, scratch_doc(tmp_path))
    assert cfg.results_dir == tmp_path / "area" / "results"
    assert cfg.scratch_area is True
    assert cfg.scratch_banner() == f"ÁREA DE ENSAIO: {tmp_path / 'area' / 'results'}"
    assert cfg.require_code_id("plan", environ={}) is None  # dispensado em área de ensaio


def test_repo_area_requires_code_id(tmp_path):
    cfg = C.load_config(YAML_PATH, root=tmp_path)
    assert cfg.scratch_area is False
    with pytest.raises(C.ConfigError, match="IRISAUTH_CODE_ID"):
        cfg.require_code_id("plan", environ={})
    assert cfg.require_code_id("plan", environ={"IRISAUTH_CODE_ID": "abc"}) == "abc"


@pytest.mark.parametrize("key,value,match", [
    ("secrets_env", "/tmp/testnet.env", "relativo"),
    ("public_addresses", "/tmp/addresses.json", "relativo"),
    ("results", "../fora/results", "subir"),
])
def test_path_rules(tmp_path, key, value, match):
    doc = base_doc()
    doc["paths"][key] = value
    with pytest.raises(C.ConfigError, match=match):
        load(tmp_path, doc)


# ---------------------------------------------------------------------------- hash
def test_config_hash_is_canonical_and_covers_only_this_config(tmp_path):
    cfg = C.load_config(YAML_PATH)
    expected = hashlib.sha256(C.canonical_json(cfg.to_dict()).encode("utf-8")).hexdigest()
    assert cfg.config_sha256() == expected
    # mesma configuração em outra raiz e reformatada: mesmo hash (só o conteúdo da testnet conta)
    copy_path = write_yaml(tmp_path, base_doc(), "reformatado.yaml")
    assert C.load_config(copy_path, root=tmp_path).config_sha256() == cfg.config_sha256()
    assert set(cfg.to_dict()) == set(C._TOP_KEYS)
    # qualquer valor editado muda o hash
    doc = base_doc()
    doc["campaign"]["users_per_session"] = 24
    assert load(tmp_path, doc).config_sha256() != cfg.config_sha256()
    # o documento hasheado não traz URL com segredo nem caminho absoluto da máquina
    assert str(REPO_ROOT) not in C.canonical_json(cfg.to_dict())


# ---------------------------------------------------------------------------- adendo e resolve
def write_addendum(cfg: C.TestnetConfig, network: str, overrides: dict, *, justifications: dict | None = None,
                   record: dict | None = None, extra: dict | None = None, sha: str | None = None) -> Path:
    doc = {"schema": C.ADDENDUM_SCHEMA, "network": network, "chainId": cfg.network(network).chain_id,
           "createdAt": "2026-11-20T12:00:00Z", "configSha256": cfg.config_sha256(), "protocolSha256": None,
           "codeId": None, "overrides": overrides,
           "justifications": justifications if justifications is not None else {k: "medido" for k in overrides},
           "record": record or {}, "supersedes": None}
    doc.update(extra or {})
    path = C.addendum_path(cfg, network)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    digest = sha or hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_name(C.ADDENDUM_SHA_NAME).write_text(f"{digest}  {C.ADDENDUM_NAME}\n", encoding="utf-8")
    return path


def test_resolve_without_addendum_is_the_yaml(tmp_path):
    cfg = load(tmp_path, scratch_doc(tmp_path))
    resolved = C.resolve(cfg, "sepolia")
    assert resolved.network == resolved.base and resolved.overridden == () and resolved.addendum_sha256 is None
    assert "sem adendo" in resolved.describe()[0]


def test_resolve_applies_addendum_on_top_and_lists_overridden_keys(tmp_path):
    cfg = load(tmp_path, scratch_doc(tmp_path))
    overrides = {"gas.expected.registerTemplate": 361_000, "gas.limit_source": "ceiling",
                 "gas.ceilings.deploy": 9_000_000, "caps.max_total_fee_eth": 0.12, "caps.max_tx_fee_eth": 0.025,
                 "funding.max_total_eth": 0.12, "funding.max_per_account_eth": 0.11,
                 "gas.expected.transfer": 204_600}  # igual ao YAML: não conta como sobreposta
    write_addendum(cfg, "sepolia", overrides, record={
        "owner": "0x0B0b0b0b0B0B0B0B0b0b0b0b0B0B0B0B0B0b0B0b", "ownerSource": "mnemonic",
        "gasMeasured": {"registerTemplate": {"max": 361000, "n": 4}}})
    resolved = C.resolve(cfg, "sepolia")
    net = resolved.network
    assert net.gas.expected["registerTemplate"] == 361_000 and net.gas.limit_source == "ceiling"
    assert net.gas_policy().limit_source == "ceiling"
    assert net.gas.ceilings["deploy"] == 9_000_000 and net.caps.max_total_fee_eth == 0.12
    assert resolved.base.gas.expected["registerTemplate"] == 353_000  # o YAML continua o mesmo
    assert set(resolved.overridden) == set(overrides) - {"gas.expected.transfer"}
    assert resolved.record["owner"].startswith("0x0B0b0b0b")
    lines = "\n".join(resolved.describe())
    assert "gas.limit_source: 'estimate' -> 'ceiling'" in lines
    # a configuração do YAML (e o hash do protocolo) não muda com o adendo
    assert cfg.config_sha256() == load(tmp_path, scratch_doc(tmp_path)).config_sha256()


@pytest.mark.parametrize("overrides,match", [
    ({"rpc.requests_per_second": 50}, "fora da lista fechada"),
    ({"networks.hoodi.chain_id": 1}, "fora da lista fechada"),
    ({"fees.max_fee_cap_gwei": 4.0}, "fora da lista fechada"),
    ({"campaign.users_per_session": 30}, "fora da lista fechada"),
    ({"caps.max_total_fee_eth": 1.5}, "teto máximo do código"),
    ({"funding.max_total_eth": 0.31, "funding.max_per_account_eth": 0.2}, "teto máximo do código"),
    ({"gas.ceilings.deploy": 16_777_217}, "no máximo"),
    ({"gas.expected.registerTemplate": 500_000}, "abaixo de ceil"),
    ({"gas.limit_source": "palpite"}, "fora de"),
])
def test_addendum_out_of_closed_list_or_hard_caps_is_refused(tmp_path, overrides, match):
    cfg = load(tmp_path, scratch_doc(tmp_path))
    write_addendum(cfg, "sepolia", overrides)
    with pytest.raises(C.ConfigError, match=match):
        C.resolve(cfg, "sepolia")


def test_addendum_sha256_divergent_or_missing_is_refused(tmp_path):
    cfg = load(tmp_path, scratch_doc(tmp_path))
    path = write_addendum(cfg, "hoodi", {"gas.expected.logVerification": 32_991}, sha="0" * 64)
    with pytest.raises(C.ConfigError, match="sha256 diferente"):
        C.resolve(cfg, "hoodi")
    path.with_name(C.ADDENDUM_SHA_NAME).unlink()
    with pytest.raises(C.ConfigError, match="sem ADENDO.sha256"):
        C.resolve(cfg, "hoodi")


def test_addendum_rules_on_justification_network_and_config(tmp_path):
    cfg = load(tmp_path, scratch_doc(tmp_path))
    write_addendum(cfg, "hoodi", {"gas.expected.logVerification": 32_991}, justifications={})
    with pytest.raises(C.ConfigError, match="sem justificativa"):
        C.resolve(cfg, "hoodi")
    write_addendum(cfg, "hoodi", {}, extra={"network": "sepolia"})
    with pytest.raises(C.ConfigError, match="outra rede"):
        C.resolve(cfg, "hoodi")
    write_addendum(cfg, "hoodi", {}, extra={"configSha256": "1" * 64})
    with pytest.raises(C.ConfigError, match="configSha256"):
        C.resolve(cfg, "hoodi")
    write_addendum(cfg, "hoodi", {}, extra={"disable_checks": True})
    with pytest.raises(C.ConfigError, match="desconhecida"):
        C.resolve(cfg, "hoodi")
    write_addendum(cfg, "hoodi", {}, record={"rpcUrl": "https://x"})
    with pytest.raises(C.ConfigError, match="desconhecida"):
        C.resolve(cfg, "hoodi")
    write_addendum(cfg, "hoodi", {}, record={"owner": "0x0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b"})
    with pytest.raises(C.ConfigError, match="checksum"):
        C.resolve(cfg, "hoodi")


@pytest.mark.parametrize("network,value,ok", [
    ("hoodi", 0.3, True),      # item 2 da ordem de corte
    ("sepolia", 1.0, True),    # regra da gorjeta do degrau 0
    ("hoodi", 2.0, False),
    ("sepolia", 0.5, False),
])
def test_priority_override_only_in_the_two_registered_cases(tmp_path, network, value, ok):
    cfg = load(tmp_path, scratch_doc(tmp_path))
    write_addendum(cfg, network, {"fees.priority_gwei": value})
    if ok:
        resolved = C.resolve(cfg, network)
        assert resolved.network.fees.priority_gwei == value
        assert resolved.network.fee_policy().priority_wei == int(round(value * 10**9))
        assert resolved.overridden == ("fees.priority_gwei",)
    else:
        with pytest.raises(C.ConfigError, match="dois casos registrados"):
            C.resolve(cfg, network)


def test_apply_overrides_revalidates_everything():
    cfg = C.load_config(YAML_PATH)
    hoodi = cfg.network("hoodi")
    effective, changed = C.apply_overrides(hoodi, {"gas.ceilings.registerTemplate": 200_000})
    assert changed == ("gas.ceilings.registerTemplate",) and effective.gas.ceilings["registerTemplate"] == 200_000
    with pytest.raises(C.ConfigError, match="max_tx_fee_eth"):
        C.apply_overrides(hoodi, {"gas.ceilings.deploy": 2_500_000})  # 2,5 M x 5 gwei > 0,01
