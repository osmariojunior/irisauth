"""Testes do repositório de templates fora da cadeia (SQLite cifrado)."""
from __future__ import annotations

import sqlite3
import stat
import threading

import numpy as np
import pytest

from irisauth.protection import biohash as bh
from irisauth.protection import commitment as cm
from irisauth.protection import crypto
from irisauth.protection.store import (
    TemplateExistsError,
    TemplateNotFoundError,
    TemplateRecord,
    TemplateStore,
)

MODEL_ID = "poc_cnn-arcface/fold0"
N_BITS = 128


@pytest.fixture()
def store(tmp_path):
    with TemplateStore(tmp_path / "store" / "templates.sqlite", crypto.TemplateCipher(crypto.generate_key())) as s:
        yield s


def enroll(store, pseudonym, version=1, seed=0, n_bits=N_BITS):
    """Cadastro completo de um usuário simulado; devolve tudo o que NÃO pode ir para o disco."""
    rng = np.random.default_rng(seed)
    embedding = rng.standard_normal(128).astype(np.float32)
    embedding /= np.linalg.norm(embedding)
    token = bh.generate_token()
    template = bh.biohash_bytes(embedding, token, n_bits)
    salt = cm.generate_salt()
    uid = cm.user_id_hash(pseudonym)
    record = store.put(uid, version, template, salt=salt, n_bits=n_bits, model_id=MODEL_ID)
    return {"uid": uid, "pseudonym": pseudonym, "embedding": embedding, "token": token,
            "template": template, "salt": salt, "record": record}


def test_round_trip(store):
    user = enroll(store, "usuario-a")
    record = user["record"]
    assert isinstance(record, TemplateRecord)
    assert record.user_id_hash == user["uid"] and record.version == 1 and record.n_bits == N_BITS
    assert record.model_id == MODEL_ID and record.salt == user["salt"]
    assert len(record.nonce) == 12 and len(record.ciphertext) == 16 + 16
    assert record.key_id == store.cipher.key_id
    assert record.created_at == record.updated_at and record.created_at.endswith("+00:00")
    assert len(store) == 1

    assert store.get(user["uid"], 1) == record == store.get(user["uid"])
    template, loaded = store.load_template(user["uid"], 1)
    assert template == user["template"] and loaded == record
    assert store.decrypt(record) == user["template"]
    # O compromisso registrado na cadeia é reconstruído a partir do que o repositório devolve.
    commitment = cm.template_commitment(user["template"], user["salt"])
    assert cm.verify_commitment(template, loaded.salt, commitment)


def test_missing_records(store):
    uid = cm.user_id_hash("ninguem")
    assert store.get(uid) is None and store.get(uid, 3) is None
    assert store.list(uid) == [] and store.versions(uid) == [] and store.delete(uid) == 0
    with pytest.raises(TemplateNotFoundError):
        store.load_template(uid)
    with pytest.raises(TemplateNotFoundError):
        store.load_template(uid, 2)


def test_versions_list_and_delete(store):
    a1 = enroll(store, "usuario-a", version=1, seed=1)
    a2 = enroll(store, "usuario-a", version=2, seed=2)
    b1 = enroll(store, "usuario-b", version=1, seed=3)
    assert len(store) == 3
    assert store.versions(a1["uid"]) == [1, 2]
    assert store.get(a1["uid"]).version == 2  # sem versão: a mais alta
    assert store.load_template(a1["uid"])[0] == a2["template"]
    assert store.load_template(a1["uid"], 1)[0] == a1["template"]
    assert [r.version for r in store.list(a1["uid"])] == [1, 2]
    everything = store.list()
    assert len(everything) == 3
    assert {(r.user_id_hash, r.version) for r in everything} == {(a1["uid"], 1), (a1["uid"], 2), (b1["uid"], 1)}

    # Revogação: a versão antiga sai do repositório; a nova continua.
    assert store.delete(a1["uid"], 1) == 1
    assert store.versions(a1["uid"]) == [2]
    with pytest.raises(TemplateNotFoundError):
        store.load_template(a1["uid"], 1)
    assert store.delete(a1["uid"], 1) == 0
    assert store.delete(a1["uid"]) == 1 and store.delete(b1["uid"]) == 1
    assert len(store) == 0


def test_put_refuses_silent_overwrite(store):
    user = enroll(store, "usuario-a")
    other_template = bytes(16)
    with pytest.raises(TemplateExistsError):
        store.put(user["uid"], 1, other_template, salt=user["salt"], n_bits=N_BITS, model_id=MODEL_ID)
    assert store.load_template(user["uid"])[0] == user["template"]
    replaced = store.put(user["uid"], 1, other_template, salt=user["salt"], n_bits=N_BITS, model_id=MODEL_ID,
                         overwrite=True)
    assert replaced.created_at == user["record"].created_at and replaced.updated_at >= replaced.created_at
    assert store.load_template(user["uid"])[0] == other_template and len(store) == 1


def test_put_validation(store):
    uid, salt = cm.user_id_hash("usuario"), cm.generate_salt()
    good = dict(salt=salt, n_bits=N_BITS, model_id=MODEL_ID)
    with pytest.raises(ValueError):
        store.put(b"curto", 1, bytes(16), **good)
    with pytest.raises(ValueError):
        store.put(uid, -1, bytes(16), **good)
    with pytest.raises(ValueError):
        store.put(uid, 1, bytes(15), **good)  # tamanho incompatível com n_bits
    with pytest.raises(ValueError):
        store.put(uid, 1, bytes(16), salt=b"x" * 8, n_bits=N_BITS, model_id=MODEL_ID)
    with pytest.raises(ValueError):
        store.put(uid, 1, np.zeros(128, dtype=np.uint8), **good)  # bits não empacotados
    with pytest.raises(TypeError):
        store.put(uid, 1, bytes(16), salt=salt, n_bits=N_BITS, model_id=MODEL_ID, token=b"t" * 32)
    assert len(store) == 0
    # n_bits que não é múltiplo de 8.
    template = bh.bits_to_bytes(np.ones(100, dtype=np.uint8))
    store.put(uid, 1, template, salt=salt, n_bits=100, model_id=MODEL_ID)
    assert store.load_template(uid)[0] == template


def test_persistence_and_wrong_key(tmp_path):
    path = tmp_path / "templates.sqlite"
    key = crypto.generate_key()
    with TemplateStore(path, crypto.TemplateCipher(key)) as first:
        user = enroll(first, "usuario-a")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with TemplateStore(path, crypto.TemplateCipher(key)) as again:
        assert again.load_template(user["uid"])[0] == user["template"]
    with TemplateStore(path, crypto.TemplateCipher(crypto.generate_key())) as wrong:
        assert wrong.get(user["uid"]).ciphertext == user["record"].ciphertext
        with pytest.raises(crypto.TemplateDecryptionError):
            wrong.load_template(user["uid"])
    with TemplateStore(path) as keyless:  # sem chave: lista e apaga, não decifra nem cifra
        assert len(keyless.list()) == 1
        with pytest.raises(RuntimeError):
            keyless.load_template(user["uid"])
        with pytest.raises(RuntimeError):
            keyless.put(user["uid"], 2, bytes(16), salt=user["salt"], n_bits=N_BITS, model_id=MODEL_ID)


@pytest.mark.parametrize("column,value", [
    ("version", 9),
    ("n_bits", 64),
    ("model_id", "outro-modelo"),
    ("salt", bytes(32)),
    ("nonce", bytes(12)),
    ("ciphertext", bytes(32)),
])
def test_tampered_record_fails_authentication(tmp_path, column, value):
    path = tmp_path / "templates.sqlite"
    cipher = crypto.TemplateCipher(crypto.generate_key())
    with TemplateStore(path, cipher) as store:
        user = enroll(store, "usuario-a")
    raw = sqlite3.connect(path)
    raw.execute(f"UPDATE templates SET {column} = ?", (value,))
    raw.commit()
    raw.close()
    with TemplateStore(path, cipher) as store:
        with pytest.raises(crypto.TemplateDecryptionError):
            store.load_template(user["uid"])


def test_record_cannot_be_moved_to_another_user(tmp_path):
    path = tmp_path / "templates.sqlite"
    cipher = crypto.TemplateCipher(crypto.generate_key())
    with TemplateStore(path, cipher) as store:
        victim = enroll(store, "vitima", seed=1)
        attacker = enroll(store, "atacante", seed=2)
    raw = sqlite3.connect(path)
    row = raw.execute("SELECT ciphertext, nonce, salt FROM templates WHERE user_id_hash = ?",
                      (attacker["uid"],)).fetchone()
    raw.execute("UPDATE templates SET ciphertext = ?, nonce = ?, salt = ? WHERE user_id_hash = ?",
                (*row, victim["uid"]))
    raw.commit()
    raw.close()
    with TemplateStore(path, cipher) as store:
        assert store.load_template(attacker["uid"])[0] == attacker["template"]
        with pytest.raises(crypto.TemplateDecryptionError):
            store.load_template(victim["uid"])


def test_nothing_sensitive_is_written_to_disk(tmp_path):
    """Varre os bytes de todos os arquivos do repositório atrás de qualquer dado em claro."""
    directory = tmp_path / "store"
    key_path = tmp_path / "secrets" / "k.bin"
    key = crypto.load_key(key_file=key_path)
    users = []
    with TemplateStore(directory / "templates.sqlite", crypto.TemplateCipher(key)) as store:
        for i in range(20):
            users.append(enroll(store, cm.generate_user_id(), version=1, seed=i))
        for i in range(5):  # reemissões e remoções também não podem deixar rastro em claro
            users.append(enroll(store, users[i]["pseudonym"], version=2, seed=100 + i))
            store.delete(users[i]["uid"], 1)

        def scan():
            files = [p for p in directory.rglob("*") if p.is_file()]
            assert files and key_path not in files
            blob = b"".join(p.read_bytes() for p in files)
            for user in users:
                assert user["template"] not in blob, "template em claro no disco"
                assert user["token"] not in blob, "token no disco"
                assert user["pseudonym"].encode() not in blob, "identificador pseudônimo em claro no disco"
                assert user["embedding"].tobytes() not in blob, "embedding no disco"
                assert user["embedding"].astype(np.float64).tobytes() not in blob
                assert user["embedding"][:8].tobytes() not in blob
            assert key not in blob, "chave de cifragem no repositório"
            return blob

        blob = scan()  # com o banco aberto (inclui eventuais arquivos de journal)
        # O que DEVE estar lá: hash do usuário, salt e texto cifrado dos registros vigentes.
        current = users[5:]
        for user in current:
            assert user["uid"] in blob and user["salt"] in blob and user["record"].ciphertext in blob
    scan()  # depois de fechado

    raw = sqlite3.connect(directory / "templates.sqlite")
    columns = {row[1] for row in raw.execute("PRAGMA table_info(templates)")}
    tables = {row[0] for row in raw.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    raw.close()
    assert columns == {"user_id_hash", "version", "ciphertext", "nonce", "salt", "n_bits", "model_id",
                       "key_id", "created_at", "updated_at"}
    assert tables == {"templates", "store_meta"}


def test_public_interface_has_no_sensitive_fields():
    import inspect

    forbidden = {"token", "embedding", "image", "plaintext", "pseudonymous_id", "user_id"}
    assert not forbidden & set(TemplateRecord.__dataclass_fields__)
    assert not forbidden & set(inspect.signature(TemplateStore.put).parameters)


def test_store_is_usable_from_several_threads(store):
    errors = []

    def work(worker):
        try:
            for i in range(20):
                uid = cm.user_id_hash(f"w{worker}-u{i}")
                template = bytes([worker, i]) * 8
                store.put(uid, 1, template, salt=cm.generate_salt(), n_bits=N_BITS, model_id=MODEL_ID)
                assert store.load_template(uid)[0] == template
        except Exception as exc:  # noqa: BLE001 - o teste reporta qualquer falha das threads
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(store) == 80


def test_from_config(smoke_cfg_path, tmp_path):
    from irisauth.config import load_config
    from irisauth.protection.settings import store_path

    cfg = load_config(smoke_cfg_path, overrides={
        "paths": {"artifacts": str(tmp_path / "artifacts")},
        "e2": {"protection": {"key_file": str(tmp_path / "secrets" / "k.bin")}},
    })
    assert store_path(cfg) == tmp_path / "artifacts" / "e2" / "template_store.sqlite"
    with TemplateStore.from_config(cfg) as store:
        user = enroll(store, "usuario-a")
    assert (tmp_path / "secrets" / "k.bin").is_file() and store_path(cfg).is_file()
    with TemplateStore.from_config(cfg, create_key=False) as store:
        assert store.load_template(user["uid"])[0] == user["template"]
