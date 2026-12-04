"""Teste de integração do cliente Python do IrisRegistry.

Sobe um nó Hardhat na porta 8545, implanta o contrato e exercita todas as operações
(inclusive o cadastro com titular e a revogação pelo titular) e a trilha de auditoria
pelo cliente web3.py. É pulado (com o motivo) se as dependências do Hardhat não
estiverem instaladas (``npm ci`` em blockchain/) ou se alguma porta de 8545 a 8549 já
estiver ocupada por outro processo (um nó por vez nesta máquina).

Pulo não conta como aprovado: com ``IRISAUTH_REQUIRE_NODE=1`` no ambiente, todo pulo
deste arquivo vira falha, com o motivo e, se houver, o PID que ocupa a porta.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from irisauth.chain import node as chain_node

REPO_ROOT = Path(__file__).resolve().parents[1]
PORT = 8545
#: Portas dos nós locais do projeto: só um nó por vez nesta máquina.
NODE_PORTS = range(8545, 8550)
ZERO_ADDRESS = "0x" + "00" * 20


def _skip_or_fail(reason: str) -> None:
    """Pula com o motivo; com ``IRISAUTH_REQUIRE_NODE=1`` o pulo vira falha."""
    if os.environ.get("IRISAUTH_REQUIRE_NODE") == "1":
        pytest.fail(f"IRISAUTH_REQUIRE_NODE=1 e o teste não pode rodar: {reason}", pytrace=False)
    pytest.skip(reason)


def _listener_pid(port: int) -> str | None:
    """PID de quem escuta na porta (``lsof``), ou ``None`` se não for possível descobrir."""
    try:
        done = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    pids = done.stdout.split()
    return pids[0] if pids else None


def _node_skip_reason() -> str | None:
    """Motivo para não subir o nó (``None`` se pode subir)."""
    if not chain_node.node_modules_available():
        return "Hardhat não instalado: rode `npm ci` em blockchain/"
    for port in NODE_PORTS:
        if chain_node.port_in_use(chain_node.DEFAULT_HOST, port):
            pid = _listener_pid(port)
            owner = f" pelo PID {pid}" if pid else " por outro processo"
            return f"porta {port} ocupada{owner}; os testes de cadeia rodam com um nó por vez (8545 a 8549 livres)"
    return None


def uid(label: str) -> bytes:
    from irisauth.chain import make_user_id

    return make_user_id(f"participante:{label}", salt=b"sal-de-teste")


def tpl(label: str) -> bytes:
    from irisauth.chain import make_template_hash

    return make_template_hash(f"template:{label}".encode(), salt=b"sal-de-teste-16b")


@pytest.fixture(scope="module")
def node():
    """Nó Hardhat local (automine) compartilhado pelos testes do módulo; sempre encerrado."""
    reason = _node_skip_reason()
    if reason is not None:
        _skip_or_fail(reason)
    instance = chain_node.HardhatNode(port=PORT)
    instance.start()
    try:
        yield instance
    finally:
        instance.stop()
    assert not chain_node.port_in_use(chain_node.DEFAULT_HOST, PORT), "o nó não liberou a porta ao encerrar"


@pytest.fixture()
def client(node):
    """Cliente com um contrato recém-implantado e três operadoras (isolamento entre testes)."""
    from irisauth.chain import IrisRegistryClient

    instance = IrisRegistryClient(node.rpc_url)
    instance.deploy(n_operators=3)
    return instance


# ---------------------------------------------------------------------------- pulo não é aprovação
def test_node_fixture_fails_instead_of_skipping_when_node_is_required(monkeypatch):
    """Com ``IRISAUTH_REQUIRE_NODE=1``, porta ocupada ou Hardhat ausente é falha, não pulo."""
    busy = 8547
    monkeypatch.setattr(chain_node, "node_modules_available", lambda *a, **k: True)
    monkeypatch.setattr(chain_node, "port_in_use", lambda host, port, *a, **k: port == busy)
    monkeypatch.setattr(sys.modules[__name__], "_listener_pid", lambda port: "4242")
    reason = _node_skip_reason()
    assert reason is not None and "8547" in reason and "PID 4242" in reason

    monkeypatch.delenv("IRISAUTH_REQUIRE_NODE", raising=False)
    with pytest.raises(pytest.skip.Exception, match="8547"):
        _skip_or_fail(reason)
    monkeypatch.setenv("IRISAUTH_REQUIRE_NODE", "0")
    with pytest.raises(pytest.skip.Exception):
        _skip_or_fail(reason)
    monkeypatch.setenv("IRISAUTH_REQUIRE_NODE", "1")
    with pytest.raises(pytest.fail.Exception, match="IRISAUTH_REQUIRE_NODE=1.*8547.*PID 4242"):
        _skip_or_fail(reason)

    # Sem o PID (lsof indisponível) o motivo continua dizendo a porta.
    monkeypatch.setattr(sys.modules[__name__], "_listener_pid", lambda port: None)
    assert "porta 8547 ocupada por outro processo" in _node_skip_reason()
    # Hardhat ausente tem o próprio motivo; tudo livre não dá motivo algum.
    monkeypatch.setattr(chain_node, "node_modules_available", lambda *a, **k: False)
    assert "npm ci" in _node_skip_reason()
    monkeypatch.setattr(chain_node, "node_modules_available", lambda *a, **k: True)
    monkeypatch.setattr(chain_node, "port_in_use", lambda *a, **k: False)
    assert _node_skip_reason() is None


# ---------------------------------------------------------------------------- implantação
def test_deploy_sets_owner_and_operators(node, tmp_path):
    from irisauth.chain import ChainError, IrisRegistryClient

    client = IrisRegistryClient(node.rpc_url)
    info = client.check_connection()
    assert info["chain_id"] == 31337
    assert info["client_version"].startswith("HardhatNetwork")
    assert info["automine"] is True

    with pytest.raises(ChainError, match="ainda não implantado"):
        client.is_active(uid("a"))

    target = tmp_path / "deployments" / "localhost.json"
    result = client.deploy(n_operators=2, save_to=target)
    assert result.operation == "deploy"
    assert result.contract_address == client.address
    assert result.tx_hash.startswith("0x") and len(result.tx_hash) == 66
    assert result.gas_used > 500_000
    assert result.block_number >= 1
    assert client.owner == client.accounts[0]
    assert client.contract_owner() == client.owner
    assert client.operators == client.accounts[1:3]
    assert client.operator == client.accounts[1]
    assert all(client.is_operator(a) and client.is_authorized(a) for a in client.operators)
    assert client.is_authorized(client.owner) and not client.is_operator(client.owner)
    assert not client.is_authorized(client.accounts[3])

    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved["address"] == client.address
    assert saved["operators"] == client.operators
    assert saved["abiPath"] == "artifacts/contracts/IrisRegistry.sol/IrisRegistry.json"
    assert (REPO_ROOT / "blockchain" / saved["abiPath"]).is_file()

    again = IrisRegistryClient.from_deployment(target)
    assert again.address == client.address
    assert again.operators == client.operators
    assert again.deploy_block == result.block_number

    # Arquivo de implantação apontando para um endereço sem contrato (nó reiniciado) é recusado.
    saved["address"] = "0x000000000000000000000000000000000000dEaD"
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ChainError, match="não há contrato"):
        IrisRegistryClient.from_deployment(stale)
    # Endereço com código que não é o IrisRegistry também é recusado... (não há outro contrato
    # no nó; o caso é coberto pelo teste unitário de comparação de bytecode).


# ---------------------------------------------------------------------------- ciclo de vida
def test_full_lifecycle_through_python_client(client):
    user, h1, h2 = uid("a"), tpl("a1"), tpl("a2")

    before = client.get_record(user)
    assert (before.status, before.version, before.exists, before.active) == ("None", 0, False, False)
    assert before.template_hash == "0x" + "00" * 32
    assert before.holder == ZERO_ADDRESS and not before.has_holder

    registered = client.register(user, h1)
    assert registered.operation == "registerTemplate"
    assert registered.ok and registered.status == 1
    assert registered.sender == client.operator
    assert registered.tx_hash.startswith("0x") and len(registered.tx_hash) == 66
    assert registered.gas_used > 21_000
    assert registered.block_number > client.deploy_block
    assert 0 < registered.submit_ms <= registered.latency_ms
    assert registered.accepted is None
    record = client.get_record(user)
    assert (record.status, record.status_code, record.version) == ("Active", 1, 1)
    assert record.template_hash == "0x" + h1.hex()
    assert record.registered_at == record.updated_at > 0
    assert record.holder == ZERO_ADDRESS and not record.has_holder  # holder=None: registro sem titular
    assert record.to_dict()["holder"] == ZERO_ADDRESS
    assert client.is_active(user)
    assert client.is_current_template(user, h1) and not client.is_current_template(user, h2)
    assert client.template_hash_used(h1) and not client.template_hash_used(h2)

    accepted = client.log_verification(user, h1, matched=True)
    assert accepted.accepted is True
    assert accepted.block_number == registered.block_number + 1  # automine: um bloco por transação
    assert client.log_verification(user, h1, matched=False).accepted is False
    assert client.log_verification(user, h2, matched=True).accepted is False  # hash diferente do vigente
    assert client.get_record(user) == record  # verificações não alteram o registro

    revoked = client.revoke(user)
    assert revoked.ok
    record = client.get_record(user)
    assert (record.status, record.version, record.active, record.exists) == ("Revoked", 1, False, True)
    assert record.template_hash == "0x" + h1.hex()
    assert not client.is_active(user)
    # Renovabilidade (ISO/IEC 24745): o template revogado é rejeitado pela cadeia mesmo com matched=True...
    rejected = client.log_verification(user, h1, matched=True)
    assert rejected.accepted is False
    assert rejected.events[0]["status"] == "Revoked"

    reissued = client.reissue(user, h2)
    assert reissued.ok
    record = client.get_record(user)
    assert (record.status, record.version) == ("Active", 2)
    assert record.template_hash == "0x" + h2.hex()
    # ...e o novo template do mesmo usuário é aceito, enquanto o antigo continua rejeitado.
    assert client.log_verification(user, h2, matched=True).accepted is True
    assert client.log_verification(user, h1, matched=True).accepted is False

    # Reemissão direta a partir de Active também incrementa a versão.
    h3 = tpl("a3")
    client.reissue(user, h3)
    assert client.get_record(user).version == 3
    assert client.is_current_template(user, h3) and not client.is_current_template(user, h2)


def test_any_authorized_sender_can_operate_and_owner_too(client):
    user = uid("b")
    client.register(user, tpl("b1"), sender=client.operators[1])
    assert client.log_verification(user, tpl("b1"), True, sender=client.operators[2]).accepted is True
    result = client.revoke(user, sender=client.owner)
    assert result.sender == client.owner
    assert client.get_record(user).status == "Revoked"


# ---------------------------------------------------------------------------- titular
def test_holder_revokes_only_its_own_record(client):
    """O titular revoga o próprio registro, e só ele; a reemissão preserva o titular."""
    from irisauth.chain import ContractRevert

    holder, other_holder, stranger = client.accounts[5], client.accounts[6], client.accounts[7]
    mine, theirs, nobody = uid("t:a"), uid("t:b"), uid("t:c")
    registered = client.register(mine, tpl("t:a1"), holder=holder)
    client.register(theirs, tpl("t:b1"), holder=other_holder.lower())  # caixa do endereço é indiferente
    client.register(nobody, tpl("t:c1"))  # sem titular

    assert registered.events[0]["event"] == "Registered" and registered.events[0]["holder"] == holder
    record = client.get_record(mine)
    assert (record.holder, record.has_holder, record.status, record.version) == (holder, True, "Active", 1)
    assert client.get_record(theirs).holder == other_holder
    assert client.get_record(nobody).holder == ZERO_ADDRESS
    # Ser titular não é ser operadora.
    assert not client.is_authorized(holder) and not client.is_operator(holder)

    # Não revoga registro alheio nem registro sem titular; não cadastra, não reemite, não verifica.
    for call in (
        lambda: client.revoke(theirs, sender=holder),
        lambda: client.revoke(nobody, sender=holder),
        lambda: client.register(uid("t:d"), tpl("t:d1"), sender=holder, holder=holder),
        lambda: client.reissue(mine, tpl("t:a2"), sender=holder),
        lambda: client.log_verification(mine, tpl("t:a1"), True, sender=holder),
    ):
        with pytest.raises(ContractRevert) as err:
            call()
        assert err.value.error_name == "NotAuthorized"
        assert err.value.error_args == {"caller": holder}
    # Usuário inexistente: estranho recebe NotAuthorized, operadora recebe NotRegistered.
    with pytest.raises(ContractRevert) as err:
        client.revoke(uid("t:fantasma"), sender=stranger)
    assert err.value.error_name == "NotAuthorized"
    with pytest.raises(ContractRevert) as err:
        client.revoke(uid("t:fantasma"))
    assert err.value.error_name == "NotRegistered"
    assert all(client.is_active(u) for u in (mine, theirs, nobody))

    # Revoga o seu: remetente = titular, by_holder verdadeiro, e a cadeia passa a rejeitar o template.
    revoked = client.revoke(mine, sender=holder)
    assert revoked.ok and revoked.sender == holder
    (event,) = revoked.events
    assert (event["event"], event["operator"], event["by_holder"], event["version"]) == ("Revoked", holder, True, 1)
    assert client.get_record(mine).status == "Revoked"
    assert client.log_verification(mine, tpl("t:a1"), True).accepted is False
    with pytest.raises(ContractRevert) as err:
        client.revoke(mine, sender=holder)
    assert err.value.error_name == "AlreadyRevoked"

    # A operadora reemite; o titular é preservado e pode revogar de novo.
    client.reissue(mine, tpl("t:a2"))
    record = client.get_record(mine)
    assert (record.holder, record.status, record.version) == (holder, "Active", 2)
    again = client.revoke(mine, sender=holder)
    assert (again.events[0]["by_holder"], again.events[0]["version"]) == (True, 2)

    # Revogação pela operadora de um registro com titular: by_holder falso.
    by_operator = client.revoke(theirs)
    assert (by_operator.events[0]["operator"], by_operator.events[0]["by_holder"]) == (client.operator, False)
    assert [(e["event"], e.get("by_holder")) for e in client.events(mine)] == [
        ("Registered", None), ("Revoked", True), ("VerificationLogged", None), ("Reissued", None), ("Revoked", True),
    ]

    with pytest.raises(ValueError, match="titular inválido"):
        client.register(uid("t:e"), tpl("t:e1"), holder="0x1234")
    assert not client.template_hash_used(tpl("t:e1"))


def test_unauthorized_account_cannot_register(client):
    """Conta que não é proprietária nem operadora não registra, com ou sem titular."""
    from irisauth.chain import ContractRevert

    stranger = client.accounts[8]
    for label, holder in (("n:a", None), ("n:b", stranger), ("n:c", client.operator)):
        with pytest.raises(ContractRevert) as err:
            client.register(uid(label), tpl(label), sender=stranger, holder=holder)
        assert err.value.error_name == "NotAuthorized"
        assert err.value.error_args == {"caller": stranger}
        assert err.value.operation == "registerTemplate"
        assert client.get_record(uid(label)).status == "None"
        assert not client.template_hash_used(tpl(label))
    # Em lote, com dois e com três argumentos, a reversão aparece com status 0.
    batch = client.send_many(
        [("registerTemplate", uid("n:d"), tpl("n:d")), ("registerTemplate", uid("n:e"), tpl("n:e"), stranger)],
        senders=[stranger],
    )
    assert [r.status for r in batch.results] == [0, 0]
    assert all("NotAuthorized" in r.error for r in batch.results)
    # A mesma chamada por uma operadora funciona nas duas formas e grava o titular pedido.
    batch = client.send_many(
        [("registerTemplate", uid("n:d"), tpl("n:d")), ("registerTemplate", uid("n:e"), tpl("n:e"), stranger)]
    )
    assert [r.status for r in batch.results] == [1, 1]
    assert client.get_record(uid("n:d")).holder == ZERO_ADDRESS
    assert client.get_record(uid("n:e")).holder == stranger
    assert [r.events[0]["holder"] for r in batch.results] == [ZERO_ADDRESS, stranger]


# ---------------------------------------------------------------------------- reversões
def test_reverts_are_decoded_as_custom_errors(client):
    from irisauth.chain import ContractRevert

    user, h1 = uid("a"), tpl("a1")
    client.register(user, h1)

    with pytest.raises(ContractRevert) as err:
        client.register(user, tpl("a2"))
    assert err.value.error_name == "AlreadyRegistered"
    assert err.value.error_args == {"userId": "0x" + user.hex()}
    assert err.value.operation == "registerTemplate"

    with pytest.raises(ContractRevert) as err:
        client.register(uid("b"), h1)
    assert err.value.error_name == "TemplateHashAlreadyUsed"
    assert err.value.error_args == {"templateHash": "0x" + h1.hex()}

    stranger = client.accounts[7]
    for call in (
        lambda: client.register(uid("c"), tpl("c1"), sender=stranger),
        lambda: client.log_verification(user, h1, True, sender=stranger),
        lambda: client.revoke(user, sender=stranger),
        lambda: client.reissue(user, tpl("a2"), sender=stranger),
    ):
        with pytest.raises(ContractRevert) as err:
            call()
        assert err.value.error_name == "NotAuthorized"
        assert err.value.error_args == {"caller": stranger}

    with pytest.raises(ContractRevert) as err:
        client.revoke(uid("fantasma"))
    assert err.value.error_name == "NotRegistered"
    with pytest.raises(ContractRevert) as err:
        client.reissue(uid("fantasma"), tpl("x"))
    assert err.value.error_name == "NotRegistered"

    client.revoke(user)
    with pytest.raises(ContractRevert) as err:
        client.revoke(user)
    assert err.value.error_name == "AlreadyRevoked"

    zero = b"\x00" * 32
    with pytest.raises(ContractRevert) as err:
        client.register(zero, tpl("z"))
    assert err.value.error_name == "ZeroUserId"
    with pytest.raises(ContractRevert) as err:
        client.register(uid("z"), zero)
    assert err.value.error_name == "ZeroTemplateHash"
    with pytest.raises(ContractRevert) as err:
        client.log_verification(zero, h1, True)
    assert err.value.error_name == "ZeroUserId"

    # Gestão de operadores só pela proprietária; operadora desautorizada perde o acesso.
    victim = client.operators[2]
    client.set_operator(victim, False)
    assert not client.is_operator(victim)
    with pytest.raises(ContractRevert) as err:
        client.log_verification(user, h1, True, sender=victim)
    assert err.value.error_name == "NotAuthorized"

    # O estado não foi afetado pelas tentativas revertidas.
    assert client.get_record(user).status == "Revoked"
    assert client.get_record(uid("c")).status == "None"


def test_template_hash_can_never_be_reused(client):
    from irisauth.chain import ContractRevert

    user, other = uid("a"), uid("b")
    h1, h2, h3 = tpl("a1"), tpl("a2"), tpl("a3")
    client.register(user, h1)
    client.revoke(user)
    # Um template revogado não ressuscita: nem pelo próprio usuário, nem por outro.
    for call in (lambda: client.reissue(user, h1), lambda: client.register(other, h1)):
        with pytest.raises(ContractRevert) as err:
            call()
        assert err.value.error_name == "TemplateHashAlreadyUsed"
    client.reissue(user, h2)
    client.reissue(user, h3)
    for old in (h1, h2, h3):
        with pytest.raises(ContractRevert) as err:
            client.reissue(user, old)
        assert err.value.error_name == "TemplateHashAlreadyUsed"
        assert client.template_hash_used(old)
    assert client.get_record(user).version == 3
    assert client.is_current_template(user, h3)


# ---------------------------------------------------------------------------- auditoria
def test_audit_trail_events(client):
    user, other = uid("a"), uid("b")
    h1, h2 = tpl("a1"), tpl("a2")
    sent = [
        client.register(user, h1),
        client.register(other, tpl("b1")),
        client.log_verification(user, h1, True),
        client.log_verification(user, h1, False),
        client.revoke(user),
        client.log_verification(user, h1, True),
        client.reissue(user, h2),
        client.log_verification(user, h1, True),
        client.log_verification(user, h2, True),
        client.log_verification(uid("fantasma"), h2, True),
    ]

    trail = client.events(user)
    assert [(e["event"], e.get("accepted")) for e in trail] == [
        ("Registered", None),
        ("VerificationLogged", True),
        ("VerificationLogged", False),
        ("Revoked", None),
        ("VerificationLogged", False),
        ("Reissued", None),
        ("VerificationLogged", False),
        ("VerificationLogged", True),
    ]
    assert all(e["user_id"] == "0x" + user.hex() for e in trail)
    assert [e["block_number"] for e in trail] == sorted(e["block_number"] for e in trail)
    user_txs = [r.tx_hash for i, r in enumerate(sent) if i not in (1, 9)]
    assert [e["tx_hash"] for e in trail] == user_txs

    first, v_ok, v_nomatch, revoked, v_revoked, reissued, v_old, v_new = trail
    assert first == {
        "event": "Registered",
        "block_number": sent[0].block_number,
        "log_index": 0,
        "tx_hash": sent[0].tx_hash,
        "user_id": "0x" + user.hex(),
        "template_hash": "0x" + h1.hex(),
        "version": 1,
        "operator": client.operator,
        "timestamp": client.get_record(user).registered_at,
        "holder": ZERO_ADDRESS,
    }
    assert (v_ok["matched"], v_ok["accepted"], v_ok["status"], v_ok["status_code"], v_ok["version"]) == (True, True, "Active", 1, 1)
    assert (v_nomatch["matched"], v_nomatch["accepted"]) == (False, False)
    assert (revoked["template_hash"], revoked["version"]) == ("0x" + h1.hex(), 1)
    assert (revoked["operator"], revoked["by_holder"]) == (client.operator, False)
    assert (v_revoked["matched"], v_revoked["accepted"], v_revoked["status"]) == (True, False, "Revoked")
    assert (reissued["old_template_hash"], reissued["new_template_hash"], reissued["version"]) == (
        "0x" + h1.hex(), "0x" + h2.hex(), 2,
    )
    assert (v_old["template_hash"], v_old["accepted"], v_old["status"], v_old["version"]) == (
        "0x" + h1.hex(), False, "Active", 2,
    )
    assert (v_new["template_hash"], v_new["accepted"]) == ("0x" + h2.hex(), True)
    assert reissued["timestamp"] == client.get_record(user).updated_at
    # Os eventos devolvidos por cada operação são os mesmos da trilha.
    assert sent[0].events == [first] and sent[6].events == [reissued]

    # Trilhas isoladas por usuário; tentativa contra usuário desconhecido também fica registrada.
    assert [e["event"] for e in client.events(other)] == ["Registered"]
    ghost = client.events(uid("fantasma"))
    assert [(e["event"], e["accepted"], e["status"], e["version"]) for e in ghost] == [
        ("VerificationLogged", False, "None", 0)
    ]

    everything = client.all_events()
    assert [e["event"] for e in everything[:3]] == ["OperatorSet"] * 3
    assert [e["operator"] for e in everything[:3]] == client.operators
    assert all(e["authorized"] is True for e in everything[:3])
    assert len(everything) == 3 + len(sent)
    keys = [(e["block_number"], e["log_index"]) for e in everything]
    assert keys == sorted(keys)
    # Janela de blocos.
    window = client.all_events(from_block=sent[4].block_number, to_block=sent[6].block_number)
    assert [e["event"] for e in window] == ["Revoked", "VerificationLogged", "Reissued"]

    # Conferência cruzada com a decodificação de eventos do próprio web3.py.
    receipt = client.w3.eth.get_transaction_receipt(sent[2].tx_hash)
    (decoded,) = client.contract.events.VerificationLogged().process_receipt(receipt)
    assert "0x" + bytes(decoded["args"]["userId"]).hex() == v_ok["user_id"]
    assert "0x" + bytes(decoded["args"]["templateHash"]).hex() == v_ok["template_hash"]
    assert decoded["args"]["matched"] is True and decoded["args"]["accepted"] is True
    assert decoded["args"]["status"] == v_ok["status_code"]
    assert decoded["args"]["version"] == v_ok["version"]
    assert decoded["args"]["operator"] == v_ok["operator"]
    assert decoded["args"]["timestamp"] == v_ok["timestamp"]
    assert receipt["gasUsed"] == sent[2].gas_used and receipt["blockNumber"] == sent[2].block_number

    # Nada além de hashes, estado e contas aparece nos eventos (sem dados biométricos/pessoais).
    allowed = {
        "event", "block_number", "log_index", "tx_hash", "user_id", "template_hash", "old_template_hash",
        "new_template_hash", "matched", "accepted", "status", "status_code", "version", "operator",
        "authorized", "timestamp", "holder", "by_holder",
    }
    assert set().union(*(e.keys() for e in everything)) <= allowed


# ---------------------------------------------------------------------------- gás
def test_gas_matches_hardhat_report(client):
    """O gás medido pelo cliente Python (via RPC) é igual ao do relatório do Hardhat (rede em processo).

    Reproduz a amostra 0 de cada cenário de blockchain/reports/gas.json com os mesmos
    identificadores e o mesmo titular; como o gás é determinístico, os valores têm de
    coincidir exatamente. O conjunto de cenários tem de ser o do relatório, inclusive o
    cadastro com titular e a revogação pelo titular.
    """
    from eth_utils import keccak

    report_path = REPO_ROOT / "blockchain" / "reports" / "gas.json"
    if not report_path.exists():
        _skip_or_fail("relatório de gás ausente: rode `npm run gas` em blockchain/")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    current = "0x" + keccak(hexstr=client._artifact["deployedBytecode"]).hex()
    if report["bytecode"]["deployedKeccak256"] != current:
        _skip_or_fail("relatório de gás desatualizado em relação ao contrato: rode `npm run gas`")
    # O titular dos cenários é a conta de desenvolvimento que o relatório registra.
    holder = client.accounts[report["accounts"]["holderAccountIndex"]]
    assert holder == report["accounts"]["holder"]
    assert (client.owner, client.operator) == (report["accounts"]["owner"], report["accounts"]["operator"])

    def ids(scenario: str):
        user = keccak(text=f"gas:{scenario}:operator:user:0")
        return user, (lambda k: keccak(text=f"gas:{scenario}:operator:template:0:{k}"))

    measured = {}
    user, template = ids("registerTemplate")
    measured["registerTemplate"] = client.register(user, template(0)).gas_used

    user, template = ids("registerTemplate_with_holder")
    measured["registerTemplate_with_holder"] = client.register(user, template(0), holder=holder).gas_used

    user, template = ids("logVerification_accepted")
    client.register(user, template(0))
    measured["logVerification_accepted"] = client.log_verification(user, template(0), True).gas_used

    user, template = ids("logVerification_rejected_no_match")
    client.register(user, template(0))
    measured["logVerification_rejected_no_match"] = client.log_verification(user, template(0), False).gas_used

    user, template = ids("logVerification_rejected_hash_mismatch")
    client.register(user, template(0))
    measured["logVerification_rejected_hash_mismatch"] = client.log_verification(user, template(1), True).gas_used

    user, template = ids("logVerification_rejected_revoked")
    client.register(user, template(0))
    client.revoke(user)
    measured["logVerification_rejected_revoked"] = client.log_verification(user, template(0), True).gas_used

    user, template = ids("logVerification_rejected_unregistered")
    measured["logVerification_rejected_unregistered"] = client.log_verification(user, template(0), True).gas_used

    user, template = ids("revokeTemplate")
    client.register(user, template(0))
    measured["revokeTemplate"] = client.revoke(user).gas_used

    user, template = ids("revokeTemplate_by_holder")
    client.register(user, template(0), holder=holder)
    measured["revokeTemplate_by_holder"] = client.revoke(user, sender=holder).gas_used

    user, template = ids("reissueTemplate_from_active")
    client.register(user, template(0))
    measured["reissueTemplate_from_active"] = client.reissue(user, template(1)).gas_used

    user, template = ids("reissueTemplate_from_revoked")
    client.register(user, template(0))
    client.revoke(user)
    measured["reissueTemplate_from_revoked"] = client.reissue(user, template(1)).gas_used

    expected = {name: entry["samples"][0] for name, entry in report["operations"].items()}
    assert set(measured) == set(expected)
    assert measured == expected
    # Meta do cadastro (com e sem titular) e a revogação pelo titular mais barata que pela operadora.
    assert measured["registerTemplate"] < measured["registerTemplate_with_holder"] <= 100_000
    assert measured["revokeTemplate_by_holder"] < measured["revokeTemplate"]


# ---------------------------------------------------------------------------- carga
def _independent_calls(n: int, prefix: str):
    """n registros de usuários distintos (independentes entre si)."""
    return [("registerTemplate", uid(f"{prefix}:{i}"), tpl(f"{prefix}:{i}")) for i in range(n)]


def test_send_many_sequential(client):
    batch = client.send_many(_independent_calls(12, "seq"), mode="sequential")
    assert (batch.mode, batch.workers, batch.pipeline) == ("sequential", 1, False)
    assert (batch.n_submitted, batch.n_ok, batch.n_failed) == (12, 12, 0)
    assert batch.senders == [client.operator]
    assert batch.wall_ms > 0 and batch.tps > 0
    assert batch.tps == pytest.approx(12 / (batch.wall_ms / 1000.0))
    assert batch.n_blocks == 12  # automine
    assert batch.last_block - batch.first_block == 11
    nonces = [r.nonce for r in batch.results]
    assert nonces == list(range(nonces[0], nonces[0] + 12))
    assert [r.block_number for r in batch.results] == sorted(r.block_number for r in batch.results)
    assert batch.gas_used_total == sum(r.gas_used for r in batch.results)
    assert len(batch.latencies_ms) == 12 and all(v > 0 for v in batch.latencies_ms)
    assert all(r.events and r.events[0]["event"] == "Registered" for r in batch.results)
    assert all(client.is_active(uid(f"seq:{i}")) for i in range(12))
    data = batch.to_dict()
    json.dumps(data)  # serializável
    assert len(data["results"]) == 12 and "results" not in batch.to_dict(include_results=False)


@pytest.mark.parametrize("pipeline", [False, True])
def test_send_many_concurrent_with_explicit_nonces(client, pipeline):
    prefix = f"conc:{pipeline}"
    batch = client.send_many(_independent_calls(30, prefix), mode="concurrent", pipeline=pipeline)
    assert (batch.mode, batch.workers, batch.pipeline) == ("concurrent", 3, pipeline)
    assert (batch.n_ok, batch.n_failed) == (30, 0)
    assert batch.senders == client.operators
    # Rodízio: a chamada i vai para a conta i % 3, e cada conta usa nonces consecutivos sem lacunas.
    for w, sender in enumerate(client.operators):
        mine = batch.results[w::3]
        assert all(r.sender == sender for r in mine)
        nonces = [r.nonce for r in mine]
        assert nonces == list(range(nonces[0], nonces[0] + 10))
    assert len({r.tx_hash for r in batch.results}) == 30
    assert all(r.latency_ms > 0 for r in batch.results)
    assert all(client.is_active(uid(f"{prefix}:{i}")) for i in range(30))

    # Verificações concorrentes: a decisão da cadeia vem em cada resultado, na ordem de entrada.
    calls = [("logVerification", uid(f"{prefix}:{i}"), tpl(f"{prefix}:{i}"), i % 2 == 0) for i in range(30)]
    verified = client.send_many(calls, mode="concurrent", workers=2, pipeline=pipeline)
    assert verified.workers == 2 and verified.senders == client.operators[:2]
    assert [r.accepted for r in verified.results] == [i % 2 == 0 for i in range(30)]


def test_send_many_reports_failures_without_stopping(client):
    used = tpl("ja-usado")
    client.register(uid("dono"), used)
    calls = [
        ("registerTemplate", uid("lote:0"), tpl("lote:0")),
        ("registerTemplate", uid("lote:1"), used),  # reverte: hash já usado
        ("revokeTemplate", uid("lote:inexistente")),  # reverte: não registrado
        ("registerTemplate", uid("lote:3"), tpl("lote:3")),
        ("logVerification", uid("lote:0"), tpl("lote:0"), True),
        ("reissueTemplate", uid("dono"), tpl("dono:2")),
    ]
    batch = client.send_many(calls, mode="concurrent", workers=2)
    assert [r.status for r in batch.results] == [1, 0, 0, 1, 1, 1]
    assert (batch.n_ok, batch.n_failed) == (4, 2)
    assert "TemplateHashAlreadyUsed" in batch.results[1].error
    assert "NotRegistered" in batch.results[2].error
    assert batch.results[1].events == [] and batch.results[1].accepted is None
    assert batch.results[4].accepted is True
    assert batch.tps == pytest.approx(4 / (batch.wall_ms / 1000.0))
    # As contas continuam utilizáveis depois das reversões (nonce ressincronizado).
    again = client.send_many(_independent_calls(6, "depois"), mode="concurrent", workers=2)
    assert again.n_ok == 6

    with pytest.raises(ValueError, match="workers"):
        client.send_many(calls, mode="concurrent", workers=4)  # só há 3 operadoras
    with pytest.raises(ValueError, match="operação desconhecida"):
        client.send_many([("setOperator", client.accounts[5], True)])
    with pytest.raises(ValueError, match="nenhuma chamada"):
        client.send_many([])


def test_interval_mining_batches_transactions_per_block(node, client):
    """Com mineração por intervalo, várias transações caem no mesmo bloco e as reversões vêm no recibo."""
    from irisauth.chain import ContractRevert

    user = uid("int")
    node.set_automine(False)
    node.set_interval_mining(200)
    try:
        assert client.check_connection()["automine"] is False
        registered = client.register(user, tpl("int:1"))
        assert registered.ok and registered.latency_ms >= registered.submit_ms

        batch = client.send_many(_independent_calls(40, "int-lote"), mode="concurrent", pipeline=True)
        assert (batch.n_ok, batch.n_failed) == (40, 0)
        assert batch.n_blocks < 40  # várias transações por bloco
        assert all(r.latency_ms >= r.submit_ms for r in batch.results)

        single = client.send_many(
            [("logVerification", user, tpl("int:1"), True)] * 20, mode="sequential", pipeline=True
        )
        assert single.n_ok == 20 and single.workers == 1
        nonces = [r.nonce for r in single.results]
        assert nonces == list(range(nonces[0], nonces[0] + 20))  # uma conta, nonces explícitos em fila
        assert single.n_blocks < 20
        assert all(r.accepted is True for r in single.results)

        # Reversão minerada: o motivo é recuperado e o hash/gás da transação ficam disponíveis.
        with pytest.raises(ContractRevert) as err:
            client.register(user, tpl("int:2"))
        assert err.value.error_name == "AlreadyRegistered"
        assert err.value.tx_hash is not None and err.value.gas_used > 21_000
        assert err.value.block_number > registered.block_number

        # Em lote, a transação revertida aparece com status 0, bloco e gás, sem interromper as demais.
        mixed = client.send_many(
            [
                ("registerTemplate", uid("int-misto:0"), tpl("int-misto:0")),
                ("registerTemplate", user, tpl("int:3")),  # reverte: usuário já registrado
                ("registerTemplate", uid("int-misto:2"), tpl("int-misto:2")),
            ],
            mode="sequential",
            pipeline=True,
        )
        assert [r.status for r in mixed.results] == [1, 0, 1]
        failed = mixed.results[1]
        assert "AlreadyRegistered" in failed.error and failed.tx_hash is not None
        assert failed.block_number is not None and failed.gas_used > 21_000
        assert [r.nonce for r in mixed.results] == list(range(mixed.results[0].nonce, mixed.results[0].nonce + 3))
    finally:
        node.set_interval_mining(0)
        node.set_automine(True)
    assert client.check_connection()["automine"] is True
    assert client.log_verification(user, tpl("int:1"), True).accepted is True


def test_rpc_roundtrip_measurement(client):
    stats = client.rpc_roundtrip_ms(n=20)
    assert stats["n"] == 20
    assert 0 < stats["min_ms"] <= stats["median_ms"] <= stats["p95_ms"] <= stats["max_ms"]


# ---------------------------------------------------------------------------- nó já em execução
def test_second_node_on_same_port_is_refused_or_reused(node):
    from irisauth.chain import HardhatNode, NodeError

    with pytest.raises(NodeError, match="já está em uso"):
        HardhatNode(port=PORT).start()
    assert node.running  # a tentativa recusada não derruba o nó existente

    with HardhatNode(port=PORT, reuse_existing=True) as reused:
        assert reused.owned is False and reused.pid is None
        assert reused.client_version.startswith("HardhatNetwork")
    assert node.running  # um nó reaproveitado não é encerrado por quem não o iniciou


# ---------------------------------------------------------------------------- CLI
def test_cli_deploy_info_events(node, tmp_path):
    from irisauth.chain import IrisRegistryClient

    deployment = tmp_path / "deployments" / "localhost.json"
    profile = tmp_path / "chain_test.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "_base_": str(REPO_ROOT / "configs" / "smoke.yaml"),
                "chain": {"deployment": str(deployment), "n_operators": 2},
            }
        ),
        encoding="utf-8",
    )

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "irisauth.chain.client", "--config", str(profile), *args],
            capture_output=True, text=True, timeout=120, cwd=tmp_path, env=dict(os.environ),
        )

    missing = run("info")
    assert missing.returncode == 1 and "Nenhuma implantação válida" in missing.stdout

    deployed = run("deploy")
    assert deployed.returncode == 0, deployed.stderr
    assert "IrisRegistry implantado em 0x" in deployed.stdout
    info = json.loads(deployment.read_text(encoding="utf-8"))
    assert len(info["operators"]) == 2

    client = IrisRegistryClient.from_deployment(deployment)
    client.register(uid("cli"), tpl("cli"))
    client.log_verification(uid("cli"), tpl("cli"), True)

    shown = run("info")
    assert shown.returncode == 0, shown.stderr
    assert info["address"] in shown.stdout and "autorizada: True" in shown.stdout

    events = run("events")
    assert events.returncode == 0, events.stderr
    lines = [json.loads(line) for line in events.stdout.splitlines() if line.startswith("{")]
    assert [e["event"] for e in lines] == ["OperatorSet", "OperatorSet", "Registered", "VerificationLogged"]

    filtered = run("events", "--user", "0x" + uid("cli").hex())
    assert filtered.returncode == 0, filtered.stderr
    lines = [json.loads(line) for line in filtered.stdout.splitlines() if line.startswith("{")]
    assert [e["event"] for e in lines] == ["Registered", "VerificationLogged"]
