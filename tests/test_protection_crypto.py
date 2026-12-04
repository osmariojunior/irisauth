"""Testes da cifragem AES-256-GCM do template e da gestão da chave."""
from __future__ import annotations

import base64
import os
import stat

import pytest

from irisauth.protection import crypto
from irisauth.protection.commitment import user_id_hash

UID = user_id_hash("usuario-teste")
OTHER_UID = user_id_hash("outro-usuario")
SALT = bytes(range(32))
TEMPLATE = bytes(range(200, 216))


def aad(**changes):
    params = dict(user_id_hash=UID, version=1, n_bits=128, model_id="poc_cnn/fold0", salt=SALT)
    params.update(changes)
    return crypto.build_aad(**params)


def test_round_trip_and_ciphertext_shape():
    cipher = crypto.TemplateCipher(crypto.generate_key())
    nonce, ciphertext = cipher.encrypt(TEMPLATE, aad())
    assert len(nonce) == crypto.NONCE_BYTES == 12
    assert len(ciphertext) == len(TEMPLATE) + crypto.TAG_BYTES
    assert TEMPLATE not in ciphertext
    assert cipher.decrypt(nonce, ciphertext, aad()) == TEMPLATE
    assert "key_id" in repr(cipher) and len(cipher.key_id) == 16


def test_fresh_nonce_per_encryption():
    cipher = crypto.TemplateCipher(crypto.generate_key())
    results = [cipher.encrypt(TEMPLATE, aad()) for _ in range(500)]
    assert len({nonce for nonce, _ in results}) == 500
    assert len({ciphertext for _, ciphertext in results}) == 500


def test_tampering_is_detected():
    cipher = crypto.TemplateCipher(crypto.generate_key())
    nonce, ciphertext = cipher.encrypt(TEMPLATE, aad())
    for position in range(len(ciphertext)):  # corpo e etiqueta
        tampered = bytearray(ciphertext)
        tampered[position] ^= 0x01
        with pytest.raises(crypto.TemplateDecryptionError):
            cipher.decrypt(nonce, bytes(tampered), aad())
    bad_nonce = bytes([nonce[0] ^ 0x80]) + nonce[1:]
    with pytest.raises(crypto.TemplateDecryptionError):
        cipher.decrypt(bad_nonce, ciphertext, aad())
    with pytest.raises(crypto.TemplateDecryptionError):
        cipher.decrypt(nonce[:-1], ciphertext, aad())
    with pytest.raises(crypto.TemplateDecryptionError):
        cipher.decrypt(nonce, ciphertext[:-1], aad())
    with pytest.raises(crypto.TemplateDecryptionError):
        cipher.decrypt(nonce, b"", aad())


def test_wrong_key_is_rejected():
    key_a, key_b = crypto.generate_key(), crypto.generate_key()
    nonce, ciphertext = crypto.TemplateCipher(key_a).encrypt(TEMPLATE, aad())
    with pytest.raises(crypto.TemplateDecryptionError):
        crypto.TemplateCipher(key_b).decrypt(nonce, ciphertext, aad())
    assert crypto.key_id(key_a) != crypto.key_id(key_b)
    assert key_a.hex() not in crypto.key_id(key_a) and len(crypto.key_id(key_a)) == 16


@pytest.mark.parametrize("changes", [
    {"user_id_hash": OTHER_UID},
    {"version": 2},
    {"n_bits": 64},
    {"model_id": "poc_cnn/fold1"},
    {"salt": bytes(32)},
])
def test_wrong_associated_data_is_rejected(changes):
    cipher = crypto.TemplateCipher(crypto.generate_key())
    nonce, ciphertext = cipher.encrypt(TEMPLATE, aad())
    with pytest.raises(crypto.TemplateDecryptionError):
        cipher.decrypt(nonce, ciphertext, aad(**changes))


def test_aad_encoding_is_unambiguous():
    assert aad() == aad()
    assert aad(model_id="ab", salt=b"c" * 32) != aad(model_id="a", salt=b"b" + b"c" * 31)
    assert UID in aad() and SALT in aad()
    with pytest.raises(ValueError):
        crypto.build_aad(b"curto", 1)
    with pytest.raises(ValueError):
        crypto.build_aad(UID, -1)


def test_invalid_keys_and_plaintexts():
    for bad in (b"", b"k" * 16, b"k" * 31, "k" * 32, None):
        with pytest.raises(ValueError):
            crypto.TemplateCipher(bad)
    cipher = crypto.TemplateCipher(crypto.generate_key())
    with pytest.raises(ValueError):
        cipher.encrypt(b"", aad())
    with pytest.raises(ValueError):
        cipher.encrypt("texto", aad())


# ----------------------------------------------------------------------------
# Gestão da chave
# ----------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(crypto.DEFAULT_KEY_ENV, raising=False)
    monkeypatch.delenv("IRISAUTH_OUTRA_CHAVE", raising=False)


def test_key_file_is_created_on_first_use_and_reused(tmp_path):
    path = tmp_path / "secrets" / "template_key.bin"
    with pytest.raises(FileNotFoundError):
        crypto.load_key(key_file=path, create=False)
    assert not path.exists()
    key = crypto.load_key(key_file=path)
    assert len(key) == crypto.KEY_BYTES == 32
    assert path.read_bytes() == key
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert (path.parent / ".gitignore").read_text() == "*\n"
    assert crypto.load_key(key_file=path) == key
    assert crypto.load_key(key_file=path, create=False) == key
    other = crypto.load_key(key_file=tmp_path / "outro" / "chave.bin")
    assert other != key


def test_key_directory_with_content_is_not_gitignored(tmp_path):
    (tmp_path / "existente.txt").write_text("conteúdo")
    crypto.load_key(key_file=tmp_path / "chave.bin")
    assert not (tmp_path / ".gitignore").exists()


def test_corrupt_key_file_is_rejected(tmp_path):
    path = tmp_path / "chave.bin"
    path.write_bytes(b"curta")
    with pytest.raises(ValueError):
        crypto.load_key(key_file=path)


def test_environment_variable_takes_precedence(tmp_path, monkeypatch):
    path = tmp_path / "secrets" / "template_key.bin"
    file_key = crypto.load_key(key_file=path)
    env_key = os.urandom(32)
    monkeypatch.setenv(crypto.DEFAULT_KEY_ENV, env_key.hex())
    assert crypto.load_key(key_file=path) == env_key != file_key
    monkeypatch.setenv(crypto.DEFAULT_KEY_ENV, base64.b64encode(env_key).decode())
    assert crypto.load_key(key_file=path) == env_key
    monkeypatch.setenv(crypto.DEFAULT_KEY_ENV, base64.urlsafe_b64encode(env_key).decode().rstrip("="))
    assert crypto.load_key(key_file=path) == env_key
    # Com a variável definida, nenhum arquivo é criado.
    assert crypto.load_key(key_file=tmp_path / "nao_criar" / "k.bin") == env_key
    assert not (tmp_path / "nao_criar").exists()
    for bad in ("abc", "zz" * 32, base64.b64encode(b"k" * 16).decode()):
        monkeypatch.setenv(crypto.DEFAULT_KEY_ENV, bad)
        with pytest.raises(ValueError):
            crypto.load_key(key_file=path)
    monkeypatch.delenv(crypto.DEFAULT_KEY_ENV)
    monkeypatch.setenv("IRISAUTH_OUTRA_CHAVE", env_key.hex())
    assert crypto.load_key(key_file=path, env_var="IRISAUTH_OUTRA_CHAVE") == env_key
    with pytest.raises(ValueError):
        crypto.load_key()  # sem cfg, sem arquivo e sem variável


def test_key_from_config(smoke_cfg_path, tmp_path):
    from irisauth.config import load_config
    from irisauth.protection.settings import key_file_path, protection_settings

    key_path = tmp_path / "segredos" / "k.bin"
    cfg = load_config(smoke_cfg_path, overrides={"e2": {"protection": {"key_file": str(key_path)}}})
    assert key_file_path(cfg) == key_path
    settings = protection_settings(cfg)
    assert settings["key_env"] == "IRISAUTH_TEMPLATE_KEY" and settings["token_seed"] == 20261215
    cipher = crypto.cipher_from_config(cfg)
    assert key_path.is_file() and cipher.key_id == crypto.key_id(key_path.read_bytes())
    # O caminho padrão do perfil fica em secrets/ (ignorado pelo Git), na raiz do projeto.
    default_cfg = load_config(smoke_cfg_path)
    assert key_file_path(default_cfg) == default_cfg.project_root / "secrets" / "template_key.bin"


def test_no_key_material_in_repository_sources(repo_root):
    """Nenhuma cadeia de 64 hexadecimais (possível chave) nos YAML nem no código de proteção; secrets/ no .gitignore."""
    assert "secrets/" in (repo_root / ".gitignore").read_text().split()
    import re

    pattern = re.compile(r"\b[0-9a-fA-F]{64}\b")
    # Exceção única: o SHA-256 publicado de um arquivo de pesos, sob uma chave cujo nome contém "sha256".
    hash_key = re.compile(r"^\s*-?\s*[\w.-]*sha256[\w]*\s*:", re.IGNORECASE)
    for path in list((repo_root / "configs").rglob("*.yaml")) + list((repo_root / "src/irisauth/protection").glob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) and not hash_key.match(line):
                raise AssertionError(f"possível chave em {path}, linha {number}")
