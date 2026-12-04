"""Testes do serviço do MVP contra um nó Hardhat local REAL (porta 8546).

O extrator de embeddings é fabricado (``test_e2_support.FakeEmbedder``), de modo que o
teste exercita BioHashing, cifragem, repositório e contrato sem carregar o TensorFlow.
São pulados, com o motivo, se o Hardhat não estiver instalado ou a porta estiver ocupada.
"""
from __future__ import annotations

import sqlite3

import pytest

from test_e2_support import PORT, FakeEmbedder, chain_skip_reason

THRESHOLD = 0.75
N_BITS = 64


@pytest.fixture(scope="module")
def node():
    """Nó Hardhat local (automine) compartilhado pelo módulo; sempre encerrado."""
    reason = chain_skip_reason()
    if reason:
        pytest.skip(reason)
    from irisauth.chain import node as chain_node

    instance = chain_node.HardhatNode(port=PORT)
    instance.start()
    try:
        yield instance
    finally:
        instance.stop()
    assert not chain_node.port_in_use(chain_node.DEFAULT_HOST, PORT), "o nó não liberou a porta ao encerrar"


@pytest.fixture()
def client(node):
    """Cliente com um contrato recém-implantado (isolamento entre testes)."""
    from irisauth.chain import IrisRegistryClient

    instance = IrisRegistryClient(node.rpc_url)
    instance.deploy(n_operators=2)
    return instance


@pytest.fixture()
def store(tmp_path):
    from irisauth.protection.crypto import TemplateCipher, generate_key
    from irisauth.protection.store import TemplateStore

    instance = TemplateStore(tmp_path / "templates.sqlite", TemplateCipher(generate_key()))
    yield instance
    instance.close()


@pytest.fixture()
def service(client, store):
    from irisauth.mvp.service import IrisAuthService

    return IrisAuthService(FakeEmbedder(), store, client, threshold=THRESHOLD, n_bits=N_BITS, model_id="fake:1")


def img(identity: str, capture: int):
    return (identity, f"captura-{capture}")


# ---------------------------------------------------------------------------- fluxo completo
def test_full_lifecycle_enroll_verify_revoke_reissue_audit(service, client, store):
    from irisauth.protection.commitment import from_hex, generate_user_id

    user = generate_user_id()
    enrolled = service.enroll(user, img("ana", 0))
    assert enrolled.operation == "enroll" and enrolled.version == 1 and enrolled.previous_version is None
    assert len(enrolled.token) == 32 and enrolled.n_bits == N_BITS and enrolled.template_bytes == 8
    assert enrolled.chain["gas_used"] > 21000 and enrolled.chain["tx_hash"].startswith("0x")
    assert enrolled.chain["block_number"] >= 1 and enrolled.chain["operation"] == "registerTemplate"
    for key in ("preprocess_ms", "embedding_ms", "biohash_ms", "store_ms", "chain_read_ms", "chain_tx_ms",
                "chain_ms", "other_ms", "total_ms"):
        assert enrolled.timings[key] >= 0.0
    parts = sum(enrolled.timings[f"{s}_ms"] for s in ("preprocess", "embedding", "biohash", "store", "chain"))
    assert parts <= enrolled.timings["total_ms"] + 1e-6
    assert "token" not in enrolled.to_dict() and enrolled.to_dict(include_token=True)["token"] == enrolled.token.hex()
    assert enrolled.token.hex() not in repr(enrolled)
    uid = from_hex(enrolled.user_id_hash)
    assert client.is_current_template(uid, enrolled.template_hash)
    assert store.versions(uid) == [1]

    genuine = service.verify(user, img("ana", 1), enrolled.token)
    assert genuine.accepted and genuine.matched and genuine.reason == "accepted" and genuine.integrity_ok is True
    assert genuine.score >= THRESHOLD and genuine.logged and genuine.chain["operation"] == "logVerification"
    assert genuine.template_hash == enrolled.template_hash and genuine.status == "Active" and genuine.version == 1

    impostor = service.verify(user, img("bruno", 0), enrolled.token)  # token roubado, outra íris
    assert not impostor.accepted and not impostor.matched and impostor.reason == "biometric_mismatch"
    assert impostor.score < THRESHOLD and impostor.logged

    wrong_token = service.verify(user, img("ana", 1), bytes(32))  # íris certa, token errado
    assert not wrong_token.accepted and wrong_token.reason == "biometric_mismatch"

    revoked = service.revoke(user)
    assert revoked.version == 1 and revoked.deleted_templates == 1 and revoked.chain["operation"] == "revokeTemplate"
    assert store.versions(uid) == [] and not client.is_active(uid)

    after = service.verify(user, img("ana", 1), enrolled.token)
    assert not after.accepted and after.reason == "revoked" and after.status == "Revoked"
    assert after.score is None and after.logged  # tentativa registrada, sem comparação
    assert after.timings["embedding_ms"] == 0.0

    reissued = service.reissue(user, img("ana", 2))
    assert reissued.operation == "reissue" and reissued.version == 2 and reissued.previous_version == 1
    assert reissued.token != enrolled.token and reissued.template_hash != enrolled.template_hash
    assert store.versions(uid) == [2] and client.is_active(uid)

    new = service.verify(user, img("ana", 1), reissued.token)
    assert new.accepted and new.version == 2
    old = service.verify(user, img("ana", 1), enrolled.token)
    assert not old.accepted and old.reason == "biometric_mismatch" and old.score < THRESHOLD
    # O contrato recusa o hash antigo mesmo que um operador afirme que a comparação casou.
    stale = client.log_verification(uid, from_hex(enrolled.template_hash), True)
    assert stale.accepted is False

    trail = service.audit(user)
    names = [event["event"] for event in trail.events]
    assert names == ["Registered", "VerificationLogged", "VerificationLogged", "VerificationLogged", "Revoked",
                     "VerificationLogged", "Reissued", "VerificationLogged", "VerificationLogged", "VerificationLogged"]
    accepted = [event["accepted"] for event in trail.events if event["event"] == "VerificationLogged"]
    assert accepted == [True, False, False, False, True, False, False]
    assert trail.record["status"] == "Active" and trail.record["version"] == 2 and trail.stored_versions == [2]


def test_rotation_from_active_invalidates_previous_token(service):
    first = service.enroll("usuario-rotacao", img("carla", 0))
    second = service.reissue("usuario-rotacao", img("carla", 1))
    assert second.version == 2 and second.chain["operation"] == "reissueTemplate"
    assert service.verify("usuario-rotacao", img("carla", 2), second.token).accepted
    assert not service.verify("usuario-rotacao", img("carla", 2), first.token).accepted


# ---------------------------------------------------------------------------- regras e erros
def test_enroll_twice_is_refused_and_keeps_the_first_template(service, store):
    from irisauth.mvp.service import AlreadyEnrolledError
    from irisauth.protection.commitment import user_id_hash

    first = service.enroll("duplicado", img("davi", 0))
    with pytest.raises(AlreadyEnrolledError, match="reissue"):
        service.enroll("duplicado", img("davi", 1))
    assert store.versions(user_id_hash("duplicado")) == [1]
    assert service.verify("duplicado", img("davi", 2), first.token).accepted


def test_operations_on_unknown_or_revoked_users(service):
    from irisauth.mvp.service import NotActiveError, NotEnrolledError

    unknown = service.verify("ninguem", img("eva", 0), bytes(32))
    assert not unknown.accepted and unknown.reason == "not_registered" and not unknown.logged and unknown.chain is None
    with pytest.raises(NotEnrolledError):
        service.revoke("ninguem")
    with pytest.raises(NotEnrolledError):
        service.reissue("ninguem", img("eva", 0))
    service.enroll("eva-id", img("eva", 0))
    service.revoke("eva-id")
    with pytest.raises(NotActiveError):
        service.revoke("eva-id")
    assert service.audit("ninguem").events == []


def test_invalid_token_is_an_error_not_a_rejection(service):
    service.enroll("token-ruim", img("fabio", 0))
    with pytest.raises(ValueError, match="32 bytes"):
        service.verify("token-ruim", img("fabio", 1), b"curto")


def test_revoked_template_kept_offchain_is_rejected_by_the_contract(service, store):
    """Réplica desatualizada: a comparação casa fora da cadeia, mas quem decide é o contrato."""
    from irisauth.protection.commitment import user_id_hash

    enrolled = service.enroll("replica", img("gabi", 0))
    service.revoke("replica", keep_template=True)
    assert store.versions(user_id_hash("replica")) == [1]
    result = service.verify("replica", img("gabi", 1), enrolled.token)
    assert result.matched is True and result.integrity_ok is True and result.score >= THRESHOLD
    assert result.accepted is False and result.reason == "revoked"


def test_enroll_rolls_back_the_store_when_the_contract_refuses(service, store, monkeypatch):
    from irisauth.chain.client import ContractRevert
    from irisauth.protection.commitment import user_id_hash

    def fail(*args, **kwargs):
        raise ContractRevert("registerTemplate", "AlreadyRegistered")

    monkeypatch.setattr(service.client, "register", fail)
    with pytest.raises(ContractRevert):
        service.enroll("sem-cadeia", img("hugo", 0))
    assert store.versions(user_id_hash("sem-cadeia")) == []


def test_enroll_keeps_the_template_when_the_chain_outcome_is_uncertain(service, store, client, monkeypatch):
    """Tempo limite do recibo: a transação pode ter sido minerada; o template NÃO é apagado."""
    from irisauth.chain.client import TransactionTimeout
    from irisauth.protection.commitment import user_id_hash

    real_register = client.register

    def mined_but_timed_out(*args, **kwargs):
        real_register(*args, **kwargs)  # a transação entra na cadeia...
        raise TransactionTimeout("recibo não apareceu (simulado)")  # ...mas o cliente não viu o recibo

    monkeypatch.setattr(service.client, "register", mined_but_timed_out)
    with pytest.raises(TransactionTimeout):
        service.enroll("incerto", img("hugo", 1))
    uid = user_id_hash("incerto")
    assert store.versions(uid) == [1] and client.get_record(uid).active  # cadeia e repositório coerentes

    # Sem registro na cadeia (falha antes do envio), a sobra é limpa no próximo cadastro.
    monkeypatch.setattr(service.client, "register", lambda *a, **k: (_ for _ in ()).throw(
        TransactionTimeout("simulado")))
    with pytest.raises(TransactionTimeout):
        service.enroll("sobra", img("hugo", 2))
    assert store.versions(user_id_hash("sobra")) == [1]
    monkeypatch.setattr(service.client, "register", real_register)
    again = service.enroll("sobra", img("hugo", 2))
    assert store.versions(user_id_hash("sobra")) == [1] and service.verify("sobra", img("hugo", 3), again.token).accepted


def test_reissue_rolls_back_the_new_version_when_the_contract_refuses(service, store, monkeypatch):
    from irisauth.chain.client import ContractRevert, TransactionTimeout
    from irisauth.protection.commitment import user_id_hash

    enrolled = service.enroll("reemissao-falha", img("iara", 0))
    monkeypatch.setattr(service.client, "reissue",
                        lambda *a, **k: (_ for _ in ()).throw(ContractRevert("reissueTemplate", "TemplateHashUsed")))
    with pytest.raises(ContractRevert):
        service.reissue("reemissao-falha", img("iara", 1))
    assert store.versions(user_id_hash("reemissao-falha")) == [1]
    assert service.verify("reemissao-falha", img("iara", 2), enrolled.token).accepted
    # Resultado incerto (tempo limite): a nova versão fica guardada; a vigente continua valendo.
    monkeypatch.setattr(service.client, "reissue",
                        lambda *a, **k: (_ for _ in ()).throw(TransactionTimeout("simulado")))
    with pytest.raises(TransactionTimeout):
        service.reissue("reemissao-falha", img("iara", 1))
    assert store.versions(user_id_hash("reemissao-falha")) == [1, 2]
    assert service.verify("reemissao-falha", img("iara", 2), enrolled.token).accepted


def test_enroll_with_holder_and_revocation_by_the_holder(service, client, store):
    """Titular opcional: gravado no registro e no evento Registered; ele mesmo pode revogar."""
    from irisauth.protection.commitment import from_hex

    holder = client.accounts[5]
    enrolled = service.enroll("com-titular", img("paula", 0), holder=holder)
    uid = from_hex(enrolled.user_id_hash)
    assert enrolled.holder == holder and client.get_record(uid).holder == holder
    plain = service.enroll("sem-titular", img("quintino", 0))
    assert plain.holder is None and not client.get_record(from_hex(plain.user_id_hash)).has_holder

    revoked = service.revoke("com-titular", sender=holder)
    assert revoked.by_holder is True and not client.is_active(uid) and store.versions(uid) == []
    assert service.revoke("sem-titular").by_holder is False
    events = service.audit("com-titular").events
    assert [e["event"] for e in events] == ["Registered", "Revoked"]
    assert events[0]["holder"] == holder and events[1]["by_holder"] is True
    reissued = service.reissue("com-titular", img("paula", 1))
    assert reissued.holder == holder  # o titular não muda na reemissão


# ---------------------------------------------------------------------------- adulteração do repositório
def _flip_ciphertext_byte(path, uid: bytes) -> None:
    with sqlite3.connect(path) as conn:
        (blob,) = conn.execute("SELECT ciphertext FROM templates WHERE user_id_hash = ?", (uid,)).fetchone()
        tampered = bytes([blob[0] ^ 0x01]) + bytes(blob[1:])
        conn.execute("UPDATE templates SET ciphertext = ? WHERE user_id_hash = ?", (tampered, uid))


def test_tampered_ciphertext_fails_integrity_and_is_logged(service, store):
    from irisauth.protection.commitment import user_id_hash

    enrolled = service.enroll("adulterado", img("joao", 0))
    assert service.verify("adulterado", img("joao", 1), enrolled.token).accepted
    _flip_ciphertext_byte(store.path, user_id_hash("adulterado"))
    result = service.verify("adulterado", img("joao", 1), enrolled.token)
    assert result.accepted is False and result.matched is False and result.reason == "integrity_failed"
    assert result.integrity_ok is False and result.score is None and result.logged


def test_substituted_template_is_rejected_even_with_a_valid_ciphertext(service, store, client):
    """Atacante com acesso ao repositório e à chave troca o template pelo seu próprio."""
    from irisauth.protection import biohash as bh
    from irisauth.protection.commitment import generate_salt, template_commitment, user_id_hash

    victim = service.enroll("vitima", img("karen", 0))
    uid = user_id_hash("vitima")
    attacker_token = bh.generate_token()
    attacker_template = bh.biohash_bytes(service.embedder.embed(img("mallory", 0)), attacker_token, N_BITS)
    salt = generate_salt()
    store.put(uid, 1, attacker_template, salt=salt, n_bits=N_BITS, model_id=service.model_id, overwrite=True)

    result = service.verify("vitima", img("mallory", 1), attacker_token)
    assert result.accepted is False and result.integrity_ok is False and result.reason == "integrity_failed"
    assert result.matched is False  # a comparação nem é feita com um template não confiável
    assert result.template_hash == "0x" + template_commitment(attacker_template, salt).hex()
    assert result.template_hash != victim.template_hash
    logged = [e for e in client.events(uid) if e["event"] == "VerificationLogged"][-1]
    assert logged["template_hash"] == result.template_hash and logged["accepted"] is False
    # O usuário legítimo também deixa de ser aceito até uma reemissão: o dano é detectável.
    assert not service.verify("vitima", img("karen", 1), victim.token).accepted


def test_record_copied_from_another_user_fails_authentication(service, store):
    from irisauth.protection.commitment import user_id_hash

    alice = service.enroll("alice", img("alice", 0))
    service.enroll("bob", img("bob", 0))
    uid_a, uid_b = user_id_hash("alice"), user_id_hash("bob")
    with sqlite3.connect(store.path) as conn:
        row = conn.execute("SELECT ciphertext, nonce, salt FROM templates WHERE user_id_hash = ?", (uid_b,)).fetchone()
        conn.execute("UPDATE templates SET ciphertext = ?, nonce = ?, salt = ? WHERE user_id_hash = ?", (*row, uid_a))
    result = service.verify("alice", img("alice", 1), alice.token)
    assert not result.accepted and result.reason == "integrity_failed" and result.integrity_ok is False


def test_template_from_another_model_is_not_compared(service, store, client):
    from irisauth.mvp.service import IrisAuthService

    enrolled = service.enroll("outro-modelo", img("lia", 0))
    other = IrisAuthService(FakeEmbedder(), store, client, threshold=THRESHOLD, n_bits=N_BITS, model_id="fake:2")
    result = other.verify("outro-modelo", img("lia", 1), enrolled.token)
    assert not result.accepted and result.reason == "model_mismatch" and result.score is None


def test_missing_offchain_template_is_reported(service, store):
    from irisauth.protection.commitment import user_id_hash

    enrolled = service.enroll("sem-template", img("nina", 0))
    store.delete(user_id_hash("sem-template"))
    result = service.verify("sem-template", img("nina", 1), enrolled.token)
    assert not result.accepted and result.reason == "template_missing" and result.logged


# ---------------------------------------------------------------------------- o que NÃO é guardado
def test_nothing_sensitive_reaches_the_store_or_the_chain(service, store, client):
    from irisauth.protection import biohash as bh

    user = "pseudonimo-olivia-0001"
    enrolled = service.enroll(user, img("olivia", 0))
    service.verify(user, img("olivia", 1), enrolled.token)
    template = bh.biohash_bytes(service.embedder.embed(img("olivia", 0)), enrolled.token, N_BITS)
    store._conn.commit()  # noqa: SLF001
    blobs = b"".join(p.read_bytes() for p in store.path.parent.glob(store.path.name + "*"))
    for secret in (enrolled.token, enrolled.token.hex().encode(), user.encode(), template):
        assert secret not in blobs
    # Na cadeia só há valores de 32 bytes derivados por hash.
    payload = repr(client.all_events())
    assert enrolled.token.hex() not in payload and user not in payload and template.hex() not in payload


def test_service_validates_its_configuration(client, store):
    from irisauth.mvp.service import IrisAuthService
    from irisauth.protection.store import TemplateStore

    with pytest.raises(ValueError, match="n_bits"):
        IrisAuthService(FakeEmbedder(dim=32), store, client, threshold=0.7, n_bits=64)
    with pytest.raises(ValueError, match="limiar"):
        IrisAuthService(FakeEmbedder(), store, client, threshold=float("nan"), n_bits=64)
    keyless = TemplateStore(store.path)
    try:
        with pytest.raises(ValueError, match="chave"):
            IrisAuthService(FakeEmbedder(), keyless, client, threshold=0.7, n_bits=64)
    finally:
        keyless.close()
    described = IrisAuthService(FakeEmbedder(), store, client, threshold=0.7, n_bits=64).describe()
    assert described["n_bits"] == 64 and described["template_bytes"] == 8 and described["contract"] == client.address
    # Sem URL completa nem caminho absoluto no resumo gravado junto dos resultados.
    assert described["rpc_endpoint"] == f"http://127.0.0.1:{PORT}" and "rpc_url" not in described
    assert described["store"] == store.path.name and described["partition_warning"] is None
