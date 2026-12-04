"""Testes unitários do cliente da cadeia que não precisam de um nó em execução."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from eth_abi import encode as abi_encode
from eth_utils import keccak

from irisauth.chain import client as chain_client
from irisauth.chain import node as chain_node
from irisauth.chain.client import (
    IrisRegistryClient,
    make_template_hash,
    make_user_id,
    to_bytes32,
    to_hex32,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ZERO_ADDRESS = "0x" + "00" * 20
HOLDER = "0x9965507D1a55bcC2695C58ba16FB37d819B0A4dc"  # conta 5 de desenvolvimento do Hardhat
#: Pasta dos artefatos fixados para rede pública (gravados por ``pin-artifact``).
PINNED_DIR = REPO_ROOT / "blockchain" / "deployments" / "pinned"
#: Opcodes criados depois de Shanghai (Cancun e Osaka). O contrato não pode depender deles:
#: o mesmo bytecode tem de valer em qualquer rede que já tenha ``PUSH0``.
POST_SHANGHAI_OPCODES = {
    0x1E: "CLZ",
    0x49: "BLOBHASH",
    0x4A: "BLOBBASEFEE",
    0x5C: "TLOAD",
    0x5D: "TSTORE",
    0x5E: "MCOPY",
}
PUSH0 = 0x5F


@pytest.fixture(scope="module")
def artifact() -> dict:
    """Artefato do contrato (compila se preciso; pula se não houver artefato nem Hardhat)."""
    if not chain_client.artifact_path().exists() and not chain_node.node_modules_available():
        pytest.skip("artefato do contrato ausente e Hardhat não instalado: rode `npm ci` em blockchain/")
    return chain_client.load_artifact()


@pytest.fixture()
def offline_client(artifact) -> IrisRegistryClient:
    """Cliente sem nó: só codificação e decodificação (nenhuma requisição é feita)."""
    return IrisRegistryClient(
        "http://127.0.0.1:8545",
        address="0x5FbDB2315678afecb367f032d93F642f64180aa3",
        artifact=artifact,
    )


# ---------------------------------------------------------------------------- bytes32 e hashes
def test_to_bytes32_is_strict():
    raw = bytes(range(32))
    assert to_bytes32(raw) == raw
    assert to_bytes32(bytearray(raw)) == raw
    assert to_bytes32("0x" + raw.hex()) == raw
    assert to_bytes32(raw.hex().upper()) == raw
    assert to_hex32(raw) == "0x" + raw.hex()
    for bad in (b"curto", raw + b"\x00", "0x1234", "0x" + "zz" * 32, 123, None):
        with pytest.raises(ValueError):
            to_bytes32(bad)


def test_user_id_and_template_hash_helpers():
    a = make_user_id("participante-001", salt=b"sal")
    assert len(a) == 32
    assert a == make_user_id(b"participante-001", salt="sal")  # str e bytes equivalentes
    assert a != make_user_id("participante-002", salt=b"sal")
    assert a != make_user_id("participante-001", salt=b"outro-sal")
    assert a != make_user_id("participante-001")
    # O comprimento do sal entra no hash: mover bytes entre sal e identificador muda o resultado.
    assert make_user_id("b", salt=b"a") != make_user_id("ab", salt=b"")
    # O identificador em claro não aparece no pseudônimo.
    assert b"participante" not in a

    salt = bytes(range(16))
    template = bytes([0b10101010] * 16)
    h = make_template_hash(template, salt)
    assert len(h) == 32
    assert h == make_template_hash(bytearray(template), bytearray(salt))
    assert h != make_template_hash(template, bytes(range(1, 17)))  # mesmo template, sal novo: hash novo
    assert h != make_template_hash(template[:-1] + b"\x00", salt)
    assert make_template_hash(b"\x01\x02", salt + b"\x03") != make_template_hash(b"\x03\x01\x02", salt)
    # Separação de domínio entre pseudônimos e hashes de template.
    assert make_user_id(template, salt=salt) != h
    with pytest.raises(ValueError, match="16 bytes"):
        make_template_hash(template, b"curto")
    with pytest.raises(ValueError, match="não vazios"):
        make_template_hash(b"", salt)
    with pytest.raises(ValueError):
        make_template_hash("texto", salt)


# ---------------------------------------------------------------------------- artefato e ABI
def test_artifact_exposes_exactly_the_planned_surface(artifact):
    abi = artifact["abi"]
    mutating = sorted(i["name"] for i in abi if i["type"] == "function" and i["stateMutability"] == "nonpayable")
    views = sorted(i["name"] for i in abi if i["type"] == "function" and i["stateMutability"] == "view")
    events = sorted(i["name"] for i in abi if i["type"] == "event")
    assert mutating == sorted([*chain_client.OPERATIONS, "setOperator"])
    assert views == sorted(
        ["getRecord", "isActive", "isAuthorized", "isCurrentTemplate", "isOperator", "owner", "templateHashUsed"]
    )
    assert events == sorted(["OperatorSet", "Registered", "Reissued", "Revoked", "VerificationLogged"])
    assert not [i for i in abi if i.get("stateMutability") == "payable"]
    assert not [i for i in abi if i["type"] in ("fallback", "receive")]
    # userId é o primeiro argumento indexado dos quatro eventos de usuário.
    for item in abi:
        if item["type"] == "event" and item["name"] != "OperatorSet":
            assert (item["inputs"][0]["name"], item["inputs"][0]["indexed"]) == ("userId", True)
    # Tudo o que vai para a cadeia tem tipo de tamanho fixo: não há string nem bytes dinâmicos
    # por onde um dado biométrico ou pessoal pudesse ser gravado.
    types = {inp["type"] for item in abi for inp in item.get("inputs", [])}
    assert types <= {"bytes32", "bool", "address", "uint32", "uint64", "uint8"}
    outputs = {out["type"] for item in abi for out in item.get("outputs", [])}
    assert outputs <= {"bytes32", "bool", "address", "uint32", "uint64", "uint8"}


def test_holder_enters_only_where_planned(artifact):
    """O titular entra em ``registerTemplate``, ``getRecord``, ``Registered`` e ``Revoked``; o resto não muda."""
    abi = artifact["abi"]

    def signature(kind: str, name: str) -> str:
        (item,) = [i for i in abi if i["type"] == kind and i["name"] == name]
        return f"{name}({','.join(i['type'] for i in item['inputs'])})"

    def fields(kind: str, name: str, key: str = "inputs") -> list[tuple]:
        (item,) = [i for i in abi if i["type"] == kind and i["name"] == name]
        return [(i["name"], i["type"]) + ((i["indexed"],) if kind == "event" else ()) for i in item[key]]

    # Só registerTemplate mudou de assinatura; as outras três operações mantêm o seletor.
    assert signature("function", "registerTemplate") == "registerTemplate(bytes32,bytes32,address)"
    assert signature("function", "logVerification") == "logVerification(bytes32,bytes32,bool)"
    assert signature("function", "revokeTemplate") == "revokeTemplate(bytes32)"
    assert signature("function", "reissueTemplate") == "reissueTemplate(bytes32,bytes32)"
    assert signature("function", "setOperator") == "setOperator(address,bool)"
    assert fields("function", "registerTemplate")[-1] == ("holder", "address")
    assert fields("function", "getRecord", "outputs") == [
        ("templateHash", "bytes32"), ("status", "uint8"), ("version", "uint32"),
        ("registeredAt", "uint64"), ("updatedAt", "uint64"), ("holder", "address"),
    ]
    assert fields("event", "Registered") == [
        ("userId", "bytes32", True), ("templateHash", "bytes32", True), ("version", "uint32", False),
        ("operator", "address", True), ("timestamp", "uint64", False), ("holder", "address", False),
    ]
    assert fields("event", "Revoked") == [
        ("userId", "bytes32", True), ("templateHash", "bytes32", True), ("version", "uint32", False),
        ("operator", "address", True), ("timestamp", "uint64", False), ("byHolder", "bool", False),
    ]
    assert signature("event", "Reissued") == "Reissued(bytes32,bytes32,bytes32,uint32,address,uint64)"
    assert signature("event", "VerificationLogged") == (
        "VerificationLogged(bytes32,bytes32,bool,bool,uint8,uint32,address,uint64)"
    )
    # Nenhum erro novo: os três que a revogação pelo titular usa já existiam.
    errors = sorted(i["name"] for i in abi if i["type"] == "error")
    assert errors == sorted([
        "AlreadyRegistered", "AlreadyRevoked", "NotAuthorized", "NotOwner", "NotRegistered",
        "TemplateHashAlreadyUsed", "ZeroAddress", "ZeroTemplateHash", "ZeroUserId",
    ])


def test_contract_source_carries_no_author_identification():
    """A linha ``@author`` é neutra: o texto-fonte entra no hash de metadados do bytecode implantado."""
    source = (REPO_ROOT / "blockchain" / "contracts" / "IrisRegistry.sol").read_text(encoding="utf-8")
    (author,) = [line for line in source.splitlines() if "@author" in line]
    for fragment in ("Dissertação", "UFS", "PROCC", "Universidade", "@", "http"):
        assert fragment not in author.replace("@author", "")
    assert "pragma solidity 0.8.38;" in source


# ---------------------------------------------------------------------------- bytecode
def _split_metadata(code: bytes) -> tuple[bytes, bytes]:
    """Separa o código do sufixo de metadados CBOR que o solc anexa (tamanho nos 2 últimos bytes)."""
    length = int.from_bytes(code[-2:], "big")
    assert 0 < length < len(code) - 2, "sufixo de metadados ausente"
    metadata = code[-(length + 2) : -2]
    assert metadata[0] in (0xA1, 0xA2, 0xA3) and b"solc" in metadata, "sufixo não parece metadados do solc"
    return code[: -(length + 2)], metadata


def _opcodes(code: bytes) -> list[tuple[int, int]]:
    """Varredura linear: ``(posição, opcode)``, pulando os dados imediatos de PUSH1..PUSH32."""
    found, position = [], 0
    while position < len(code):
        opcode = code[position]
        found.append((position, opcode))
        position += 1 + (opcode - 0x5F if 0x60 <= opcode <= 0x7F else 0)
    return found


def test_opcode_scanner_skips_push_data():
    # PUSH2 0x5c5e (dados, não instruções), PUSH0, STOP.
    assert _opcodes(bytes.fromhex("615c5e5f00")) == [(0, 0x61), (3, 0x5F), (4, 0x00)]
    # MCOPY fora de dados de PUSH é encontrado.
    assert (1, 0x5E) in _opcodes(bytes.fromhex("5f5e00"))
    # PUSH32 no fim, com dados truncados, não derruba a varredura.
    assert _opcodes(bytes.fromhex("7f0102")) == [(0, 0x7F)]


def test_bytecode_uses_no_opcode_newer_than_shanghai(artifact):
    """Varredura do código de execução e do de criação: nada de Cancun nem de Osaka, só até PUSH0."""
    runtime = bytes.fromhex(artifact["deployedBytecode"][2:])
    creation = bytes.fromhex(artifact["bytecode"][2:])
    # O código de criação é o construtor seguido do código de execução (com os immutables zerados).
    assert creation.endswith(runtime)
    constructor = creation[: len(creation) - len(runtime)]
    runtime_code, _metadata = _split_metadata(runtime)
    assert len(runtime) <= 24_576, "código de execução acima do limite do EIP-170"

    for label, code in (("execução", runtime_code), ("construtor", constructor)):
        offenders = [(pos, POST_SHANGHAI_OPCODES[op]) for pos, op in _opcodes(code) if op in POST_SHANGHAI_OPCODES]
        assert not offenders, f"opcode posterior a Shanghai no código de {label}: {offenders[:5]}"
    # O compilador mira ``osaka`` e de fato usa PUSH0 (Shanghai): redes anteriores não servem.
    assert sum(1 for _pos, op in _opcodes(runtime_code) if op == PUSH0) > 0


def test_live_artifact_matches_pinned_artifact(artifact):
    """Depois de ``pin-artifact`` o contrato fica congelado: o artefato vivo tem de ser o fixado.

    Enquanto não houver artefato fixado em ``blockchain/deployments/pinned/`` o teste passa
    (não pula) e registra isso na mensagem impressa (visível com ``-s`` ou ``-rA``). Se houver
    mais de um, basta coincidir com um deles.
    """
    pinned = sorted(PINNED_DIR.glob("IrisRegistry-*.json")) if PINNED_DIR.is_dir() else []
    if not pinned:
        print("nenhum artefato fixado em blockchain/deployments/pinned/ (pin-artifact ainda não rodou): nada a comparar")
        return
    matches = []
    for path in pinned:
        data = json.loads(path.read_text(encoding="utf-8"))
        missing = [key for key in ("abi", "bytecode", "deployedBytecode") if key not in data]
        assert not missing, f"artefato fixado {path.name} sem as chaves {missing}"
        if all(data[key] == artifact[key] for key in ("abi", "bytecode", "deployedBytecode")):
            matches.append(path.name)
    print(f"artefato vivo igual ao fixado: {', '.join(matches) or 'nenhum (divergente)'}")
    assert matches, (
        "o artefato vivo (blockchain/artifacts) diverge de todos os fixados "
        f"({[p.name for p in pinned]}): IrisRegistry.sol ou hardhat.config.ts mudou depois de pin-artifact"
    )


def test_gas_report_is_current_and_register_with_holder_meets_target(artifact):
    """O relatório de gás versionado é o do bytecode atual e o cadastro com titular cabe em 100.000."""
    report_path = REPO_ROOT / "blockchain" / "reports" / "gas.json"
    assert report_path.is_file(), "relatório de gás ausente: rode `npm run gas` em blockchain/"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    current = "0x" + keccak(hexstr=artifact["deployedBytecode"]).hex()
    assert report["bytecode"]["deployedKeccak256"] == current, "relatório de gás desatualizado: rode `npm run gas`"
    assert report["bytecode"]["deployedBytes"] == (len(artifact["deployedBytecode"]) - 2) // 2
    assert (report["compiler"]["solc"], report["compiler"]["evmVersion"]) == ("0.8.38", "osaka")
    assert report["accounts"]["holder"] == HOLDER

    operations = report["operations"]
    assert {"registerTemplate", "registerTemplate_with_holder", "revokeTemplate", "revokeTemplate_by_holder"} <= set(operations)
    assert operations["registerTemplate_with_holder"]["max"] <= 100_000
    assert operations["registerTemplate"]["max"] < operations["registerTemplate_with_holder"]["min"]
    assert operations["revokeTemplate_by_holder"]["max"] < operations["revokeTemplate"]["min"]
    # O cenário enviado pelo titular é medido uma vez só, no bloco da operadora.
    assert set(report["operationsSentByOwner"]) == set(operations) - {"revokeTemplate_by_holder"}


def test_ensure_compiled_does_not_recompile_when_up_to_date(artifact, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("não deveria recompilar um artefato em dia")

    monkeypatch.setattr(chain_client.subprocess, "run", forbidden)
    assert chain_client.ensure_compiled() == chain_client.artifact_path()
    assert chain_client.artifact_path() == REPO_ROOT / "blockchain" / chain_client.ARTIFACT_REL_PATH


def test_load_artifact_reports_missing_project(tmp_path):
    with pytest.raises(chain_client.ChainError, match="npm ci"):
        chain_client.load_artifact(tmp_path)
    with pytest.raises(chain_client.ChainError, match="não encontrado"):
        chain_client.load_artifact(tmp_path, compile_if_needed=False)


def test_runtime_code_comparison_masks_only_immutables(artifact):
    deployed = bytearray.fromhex(artifact["deployedBytecode"][2:])
    references = [ref for refs in artifact["immutableReferences"].values() for ref in refs]
    assert references, "o contrato tem um immutable (owner)"
    owner_word = bytes(12) + bytes.fromhex("f39Fd6e51aad88F6F4ce6aB8827279cffFb92266")
    onchain = bytearray(deployed)
    for ref in references:
        assert ref["length"] == 32
        assert deployed[ref["start"] : ref["start"] + 32] == bytes(32)  # zeros no artefato
        onchain[ref["start"] : ref["start"] + 32] = owner_word
    same = chain_client._same_runtime_code
    assert same("0x" + onchain.hex(), artifact)
    assert same("0x" + deployed.hex(), artifact)
    # Qualquer diferença fora das posições dos immutables é detectada.
    masked = {pos for ref in references for pos in range(ref["start"], ref["start"] + ref["length"])}
    position = next(i for i in range(len(onchain)) if i not in masked)
    tampered = bytearray(onchain)
    tampered[position] ^= 0x01
    assert not same("0x" + tampered.hex(), artifact)
    assert not same("0x" + onchain.hex() + "00", artifact)
    assert not same("0x6000", artifact)


# ---------------------------------------------------------------------------- codificação e decodificação
def test_calldata_encoding(offline_client):
    user, template = bytes([1]) * 32, bytes([2]) * 32
    data = offline_client._encode("logVerification", offline_client._normalize_args("logVerification", [user, template, 1]))
    assert data.startswith("0x" + keccak(text="logVerification(bytes32,bytes32,bool)")[:4].hex())
    assert data[10:] == (user + template + bytes(31) + b"\x01").hex()
    data = offline_client._encode("revokeTemplate", offline_client._normalize_args("revokeTemplate", ["0x" + user.hex()]))
    assert data == "0x" + keccak(text="revokeTemplate(bytes32)")[:4].hex() + user.hex()

    # registerTemplate: dois argumentos (titular zero) ou três (titular dado); sempre 4 + 96 bytes.
    selector = "0x" + keccak(text="registerTemplate(bytes32,bytes32,address)")[:4].hex()
    holder_word = bytes(12) + bytes.fromhex(HOLDER[2:])
    two = offline_client._encode("registerTemplate", offline_client._normalize_args("registerTemplate", [user, template]))
    assert two == selector + (user + template + bytes(32)).hex()
    assert offline_client._normalize_args("registerTemplate", [user, template]) == [user, template, ZERO_ADDRESS]
    for none_like in ([user, template, None], [user, template, ZERO_ADDRESS]):
        assert offline_client._encode("registerTemplate", offline_client._normalize_args("registerTemplate", none_like)) == two
    for given in (HOLDER, HOLDER.lower(), bytes.fromhex(HOLDER[2:])):
        args = offline_client._normalize_args("registerTemplate", [user, template, given])
        assert args == [user, template, HOLDER]
        assert offline_client._encode("registerTemplate", args) == selector + (user + template + holder_word).hex()
    # reissueTemplate continua com dois argumentos e o seletor de antes.
    data = offline_client._encode("reissueTemplate", offline_client._normalize_args("reissueTemplate", [user, template]))
    assert data == "0x" + keccak(text="reissueTemplate(bytes32,bytes32)")[:4].hex() + (user + template).hex()

    for operation, args in (
        ("registerTemplate", [user]),
        ("registerTemplate", [user, template, HOLDER, True]),
        ("registerTemplate", [user, template, "0x1234"]),
        ("registerTemplate", [user, template, True]),
        ("reissueTemplate", [user, template, True]),
        ("reissueTemplate", [user, template, HOLDER]),
        ("logVerification", [user, template]),
        ("revokeTemplate", []),
        ("registerTemplate", [user, b"curto"]),
        ("setOperator", [user]),
        ("selfdestruct", []),
    ):
        with pytest.raises(ValueError):
            offline_client._normalize_args(operation, args)


def test_record_carries_holder_and_reads_go_through_call_view(offline_client, monkeypatch):
    """``Record.holder`` vem do sexto valor de ``getRecord``; toda consulta passa por ``_call_view``."""
    assert chain_client.ZERO_ADDRESS == ZERO_ADDRESS
    legacy = chain_client.Record("0x" + "00" * 32, "None", 0, 0, 0, 0)  # construção de antes da mudança
    assert legacy.holder == ZERO_ADDRESS and not legacy.has_holder and not legacy.exists
    assert list(legacy.to_dict()) == [
        "template_hash", "status", "status_code", "version", "registered_at", "updated_at", "holder",
    ]

    user, template = bytes([5]) * 32, bytes([6]) * 32
    answers = {
        "getRecord": [template, 1, 3, 1_800_000_000, 1_800_000_500, HOLDER.lower()],
        "isActive": True,
        "isCurrentTemplate": False,
        "templateHashUsed": True,
        "isOperator": False,
        "isAuthorized": True,
        "owner": "0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266",
    }
    calls: list[tuple[str, list]] = []

    def fake_call_view(name, args=()):
        calls.append((name, list(args)))
        return answers[name]

    monkeypatch.setattr(offline_client, "_call_view", fake_call_view)
    record = offline_client.get_record(user)
    assert record == chain_client.Record("0x" + template.hex(), "Active", 1, 3, 1_800_000_000, 1_800_000_500, HOLDER)
    assert record.has_holder and record.active and record.to_dict()["holder"] == HOLDER
    assert offline_client.is_active(user) is True
    assert offline_client.is_current_template(user, template) is False
    assert offline_client.template_hash_used(template) is True
    assert offline_client.is_operator(HOLDER.lower()) is False
    assert offline_client.is_authorized(HOLDER) is True
    assert offline_client.contract_owner() == "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"
    assert calls == [
        ("getRecord", [user]),
        ("isActive", [user]),
        ("isCurrentTemplate", [user, template]),
        ("templateHashUsed", [template]),
        ("isOperator", [HOLDER]),
        ("isAuthorized", [HOLDER]),
        ("owner", []),
    ]

    # Registro sem titular: o contrato devolve o endereço zero.
    answers["getRecord"] = [template, 2, 1, 10, 20, ZERO_ADDRESS]
    record = offline_client.get_record(user)
    assert (record.status, record.holder, record.has_holder) == ("Revoked", ZERO_ADDRESS, False)


def test_revert_data_decoding(offline_client):
    decode = offline_client._decode_error
    account = "0x70997970C51812dc3A010C7d01b50e0d17dc79C8"
    data = "0x" + (keccak(text="NotAuthorized(address)")[:4] + abi_encode(["address"], [account])).hex()
    assert decode(data) == ("NotAuthorized", {"caller": account})
    user = bytes([7]) * 32
    data = "0x" + (keccak(text="AlreadyRegistered(bytes32)")[:4] + user).hex()
    assert decode(data) == ("AlreadyRegistered", {"userId": "0x" + user.hex()})
    assert decode("0x" + keccak(text="ZeroUserId()")[:4].hex()) == ("ZeroUserId", {})
    data = "0x08c379a0" + abi_encode(["string"], ["motivo"]).hex()
    assert decode(data) == ("Error", {"message": "motivo"})
    data = "0x4e487b71" + abi_encode(["uint256"], [0x11]).hex()
    assert decode(data) == ("Panic", {"code": 0x11})
    for unknown in ("0x", "0xdeadbeef", "0x12", "não-hex", "0x" + keccak(text="NotAuthorized(address)")[:4].hex() + "00"):
        assert decode(unknown) == (None, {})

    assert chain_client._revert_data("0xabcd") == "0xabcd"
    assert chain_client._revert_data({"message": "x", "data": "0xabcd"}) == "0xabcd"
    assert chain_client._revert_data({"message": "x"}) is None
    assert chain_client._revert_data(None) is None

    error = chain_client.ContractRevert("revokeTemplate", "NotRegistered", {"userId": "0x01"}, "0x")
    assert isinstance(error, chain_client.ChainError) and isinstance(error, RuntimeError)
    assert "revokeTemplate" in str(error) and "NotRegistered" in str(error)


def test_log_decoding_from_raw_json_rpc(offline_client):
    user, template = bytes([3]) * 32, bytes([4]) * 32
    operator = "0x70997970C51812dc3A010C7d01b50e0d17dc79C8"
    topic0 = keccak(text="VerificationLogged(bytes32,bytes32,bool,bool,uint8,uint32,address,uint64)")
    raw = {
        "address": offline_client.address.lower(),
        "topics": ["0x" + topic0.hex(), "0x" + user.hex(), "0x" + template.hex(), "0x" + (bytes(12) + bytes.fromhex(operator[2:])).hex()],
        "data": "0x" + abi_encode(["bool", "bool", "uint8", "uint32", "uint64"], [True, False, 2, 5, 1_800_000_000]).hex(),
        "blockNumber": "0x2a",
        "logIndex": "0x1",
        "transactionHash": "0x" + "ab" * 32,
    }
    assert offline_client._decode_log(raw) == {
        "event": "VerificationLogged",
        "block_number": 42,
        "log_index": 1,
        "tx_hash": "0x" + "ab" * 32,
        "user_id": "0x" + user.hex(),
        "template_hash": "0x" + template.hex(),
        "matched": True,
        "accepted": False,
        "status": "Revoked",
        "status_code": 2,
        "version": 5,
        "operator": operator,
        "timestamp": 1_800_000_000,
    }
    # Evento desconhecido ou com número errado de tópicos é ignorado, não inventado.
    assert offline_client._decode_log({**raw, "topics": ["0x" + "11" * 32]}) is None
    assert offline_client._decode_log({**raw, "topics": raw["topics"][:2]}) is None

    # Registered traz o titular e Revoked traz byHolder (chaves ``holder`` e ``by_holder``).
    operator_topic = "0x" + (bytes(12) + bytes.fromhex(operator[2:])).hex()
    registered = {
        **raw,
        "topics": [
            "0x" + keccak(text="Registered(bytes32,bytes32,uint32,address,uint64,address)").hex(),
            "0x" + user.hex(), "0x" + template.hex(), operator_topic,
        ],
        "data": "0x" + abi_encode(["uint32", "uint64", "address"], [1, 1_800_000_000, HOLDER]).hex(),
    }
    assert offline_client._decode_log(registered) == {
        "event": "Registered", "block_number": 42, "log_index": 1, "tx_hash": "0x" + "ab" * 32,
        "user_id": "0x" + user.hex(), "template_hash": "0x" + template.hex(), "version": 1,
        "operator": operator, "timestamp": 1_800_000_000, "holder": HOLDER,
    }
    revoked = {
        **raw,
        "topics": [
            "0x" + keccak(text="Revoked(bytes32,bytes32,uint32,address,uint64,bool)").hex(),
            "0x" + user.hex(), "0x" + template.hex(), operator_topic,
        ],
        "data": "0x" + abi_encode(["uint32", "uint64", "bool"], [4, 1_800_000_001, True]).hex(),
    }
    assert offline_client._decode_log(revoked) == {
        "event": "Revoked", "block_number": 42, "log_index": 1, "tx_hash": "0x" + "ab" * 32,
        "user_id": "0x" + user.hex(), "template_hash": "0x" + template.hex(), "version": 4,
        "operator": operator, "timestamp": 1_800_000_001, "by_holder": True,
    }
    # O evento Revoked de antes da mudança (sem byHolder) tem outro tópico e não é reconhecido.
    old_topic = "0x" + keccak(text="Revoked(bytes32,bytes32,uint32,address,uint64)").hex()
    assert offline_client._decode_log({**revoked, "topics": [old_topic, *revoked["topics"][1:]]}) is None

    result = chain_client.TxResult("logVerification", "0x" + "ab" * 32, 42, 30_000, 1.0, 0.5, 1, operator)
    offline_client._attach_events(result, [raw, {**raw, "address": "0x" + "00" * 20}])
    assert len(result.events) == 1 and result.accepted is False
    empty = chain_client.TxResult("logVerification", "0x" + "ab" * 32, 42, 30_000, 1.0, 0.5, 1, operator)
    with pytest.raises(chain_client.ChainError, match="exatamente um"):
        offline_client._attach_events(empty, [])


def test_client_without_address_refuses_to_operate(artifact):
    client = IrisRegistryClient("http://127.0.0.1:8545", artifact=artifact)
    assert client.address is None
    with pytest.raises(chain_client.ChainError, match="ainda não implantado"):
        client.register(bytes([1]) * 32, bytes([2]) * 32)
    with pytest.raises(chain_client.ChainError, match="ainda não implantado"):
        client.register(bytes([1]) * 32, bytes([2]) * 32, holder=HOLDER)
    with pytest.raises(chain_client.ChainError, match="ainda não implantado"):
        client.get_record(bytes([1]) * 32)
    with pytest.raises(chain_client.ChainError, match="ainda não implantado"):
        client.events(bytes([1]) * 32)
    assert chain_client.STATUS_NAMES == ("None", "Active", "Revoked")
    assert chain_client.OPERATIONS == ("registerTemplate", "logVerification", "revokeTemplate", "reissueTemplate")


def test_from_config_reads_chain_section(artifact, tmp_path):
    import yaml

    from irisauth.config import load_config

    profile = tmp_path / "chain.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "_base_": str(REPO_ROOT / "configs" / "smoke.yaml"),
                "chain": {"deployment": str(tmp_path / "nenhum.json"), "gas_limit": 150_000, "receipt_poll_ms": 5},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(profile)
    client = IrisRegistryClient.from_config(cfg)  # arquivo de implantação inexistente: nenhuma requisição
    assert client.rpc_url == "http://127.0.0.1:8545"
    assert (client.gas_limit, client.receipt_poll_ms, client.chain_id) == (150_000, 5.0, 31337)
    assert client.address is None
    assert chain_client.deployment_path_from_config(cfg) == tmp_path / "nenhum.json"
    default = chain_client.deployment_path_from_config(load_config(REPO_ROOT / "configs" / "full.yaml"))
    assert default == REPO_ROOT / "blockchain" / "deployments" / "localhost.json"
