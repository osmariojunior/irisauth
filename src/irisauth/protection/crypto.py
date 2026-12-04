"""Cifragem do template protegido em repouso: AES-256-GCM.

* Chave de 256 bits; nonce de 96 bits sorteado a cada cifragem (``os.urandom``);
  etiqueta de autenticação de 128 bits anexada ao texto cifrado.
* Dados associados (AAD) autenticados e não cifrados: hash do identificador do
  usuário, versão do template, número de bits, identificador do modelo e salt do
  compromisso. Um registro copiado para outro usuário ou versão, ou com
  metadados alterados, falha na decifragem.
* Gestão de chave adequada a um MVP: a chave vem da variável de ambiente
  (``IRISAUTH_TEMPLATE_KEY``, 64 dígitos hexadecimais ou base64) ou de um arquivo
  criado no primeiro uso em ``secrets/`` (ignorado pelo Git), com permissão 0600.
  Nunca há chave no código nem nos YAML. Rotação de chave e cofre de segredos
  (HSM/KMS) ficam fora do escopo do protótipo.

Com nonces aleatórios de 96 bits, uma mesma chave suporta com folga o volume do
MVP (o limite recomendado é da ordem de 2^32 cifragens por chave).
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import os
import stat
import struct
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .settings import key_file_path, protection_settings

logger = logging.getLogger("irisauth.protection.crypto")

KEY_BYTES = 32
NONCE_BYTES = 12
TAG_BYTES = 16
DEFAULT_KEY_ENV = "IRISAUTH_TEMPLATE_KEY"

_AAD_DOMAIN = b"irisauth/template/v1\x00"
_KEY_ID_DOMAIN = b"irisauth/template-key-id/v1\x00"


class TemplateDecryptionError(ValueError):
    """Falha de autenticação ao decifrar: chave errada, dados adulterados ou AAD diferente."""


def generate_key() -> bytes:
    """Sorteia uma chave AES-256 (32 bytes do gerador criptográfico do sistema)."""
    return AESGCM.generate_key(bit_length=256)


def key_id(key: bytes) -> str:
    """Impressão digital curta da chave (16 dígitos hex de um SHA-256 com domínio próprio).

    Serve só para dar uma mensagem clara quando o repositório foi cifrado com
    outra chave; não permite recuperar a chave.
    """
    return hashlib.sha256(_KEY_ID_DOMAIN + _check_key(key)).hexdigest()[:16]


def _check_key(key) -> bytes:
    if not isinstance(key, (bytes, bytearray, memoryview)) or len(key) != KEY_BYTES:
        raise ValueError(f"a chave AES-256 deve ter {KEY_BYTES} bytes")
    return bytes(key)


def build_aad(
    user_id_hash: bytes, version: int, n_bits: int = 0, model_id: str = "", salt: bytes = b"",
) -> bytes:
    """Monta os dados associados que amarram o texto cifrado ao seu registro.

    ``domínio || user_id_hash (32) || versão (uint64) || n_bits (uint32) ||
    len(model_id) (uint16) || model_id (UTF-8) || len(salt) (uint16) || salt``,
    inteiros em big-endian.
    """
    if not isinstance(user_id_hash, (bytes, bytearray, memoryview)) or len(user_id_hash) != 32:
        raise ValueError("user_id_hash deve ter 32 bytes")
    version, n_bits = int(version), int(n_bits)
    if version < 0 or n_bits < 0:
        raise ValueError("versão e n_bits devem ser não negativos")
    model = str(model_id).encode("utf-8")
    salt = bytes(salt)
    if len(model) > 0xFFFF or len(salt) > 0xFFFF:
        raise ValueError("model_id ou salt longos demais")
    return b"".join([
        _AAD_DOMAIN,
        bytes(user_id_hash),
        struct.pack(">QI", version, n_bits),
        struct.pack(">H", len(model)), model,
        struct.pack(">H", len(salt)), salt,
    ])


class TemplateCipher:
    """AES-256-GCM com nonce novo a cada cifragem."""

    def __init__(self, key: bytes):
        self._aead = AESGCM(_check_key(key))
        self.key_id = key_id(key)

    def __repr__(self) -> str:  # nunca expõe a chave
        return f"TemplateCipher(key_id={self.key_id!r})"

    def encrypt(self, plaintext: bytes, aad: bytes) -> tuple[bytes, bytes]:
        """Cifra ``plaintext``; devolve ``(nonce, texto cifrado || etiqueta)``."""
        if not isinstance(plaintext, (bytes, bytearray, memoryview)) or len(plaintext) == 0:
            raise ValueError("o template a cifrar deve ser um objeto bytes não vazio")
        nonce = os.urandom(NONCE_BYTES)
        return nonce, self._aead.encrypt(nonce, bytes(plaintext), bytes(aad))

    def decrypt(self, nonce: bytes, ciphertext: bytes, aad: bytes) -> bytes:
        """Decifra e autentica; levanta ``TemplateDecryptionError`` se algo não confere."""
        if len(nonce) != NONCE_BYTES:
            raise TemplateDecryptionError(f"nonce inválido: esperado {NONCE_BYTES} bytes")
        try:
            return self._aead.decrypt(bytes(nonce), bytes(ciphertext), bytes(aad))
        except InvalidTag as exc:
            raise TemplateDecryptionError(
                "falha de autenticação ao decifrar o template: chave errada, registro adulterado "
                "ou metadados diferentes dos usados na cifragem"
            ) from exc


# ----------------------------------------------------------------------------
# Gestão da chave
# ----------------------------------------------------------------------------

def parse_key(text: str) -> bytes:
    """Interpreta uma chave em texto: 64 dígitos hexadecimais ou base64 (padrão ou URL-safe)."""
    text = text.strip()
    try:
        if len(text) == 2 * KEY_BYTES:
            return _check_key(bytes.fromhex(text))
        padded = text + "=" * (-len(text) % 4)
        return _check_key(base64.urlsafe_b64decode(padded.replace("+", "-").replace("/", "_")))
    except (ValueError, binascii.Error) as exc:
        raise ValueError(
            "chave inválida: informe 32 bytes em hexadecimal (64 dígitos) ou em base64"
        ) from exc


def _create_key_file(path: Path) -> bytes:
    fresh = not path.parent.exists()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    guard = path.parent / ".gitignore"
    if (fresh or not any(path.parent.iterdir())) and not guard.exists():
        # Segunda barreira: um diretório criado para a chave nunca é versionado,
        # mesmo que fique fora de secrets/. Diretórios que já tinham conteúdo
        # não são alterados.
        guard.write_text("*\n", encoding="utf-8")
    key = generate_key()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
    logger.info("chave de cifragem criada em %s (key_id %s)", path, key_id(key))
    return key


def load_key(
    cfg=None, *, key_file: str | os.PathLike | None = None, env_var: str | None = None, create: bool = True,
) -> bytes:
    """Obtém a chave AES-256 de cifragem dos templates.

    Ordem: (1) variável de ambiente (``env_var``, ``cfg.e2.protection.key_env`` ou
    ``IRISAUTH_TEMPLATE_KEY``), se definida; (2) arquivo da chave (``key_file`` ou
    ``cfg.e2.protection.key_file``); (3) se o arquivo não existe e ``create`` é
    verdadeiro, uma chave nova é sorteada e gravada nele com permissão 0600.

    Raises:
        FileNotFoundError: sem variável, sem arquivo e ``create=False``.
        ValueError: chave malformada.
    """
    settings = protection_settings(cfg) if cfg is not None else {}
    env_name = env_var or settings.get("key_env") or DEFAULT_KEY_ENV
    from_env = os.environ.get(env_name)
    if from_env:
        return parse_key(from_env)

    if key_file is not None:
        path = Path(key_file).expanduser()
    elif cfg is not None:
        path = key_file_path(cfg)
    else:
        raise ValueError(f"informe cfg ou key_file, ou defina a variável de ambiente {env_name}")

    if path.is_file():
        key = path.read_bytes()
        if len(key) != KEY_BYTES:
            raise ValueError(f"arquivo de chave inválido ({path}): esperado {KEY_BYTES} bytes, lidos {len(key)}")
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            logger.warning("o arquivo da chave %s está acessível a outros usuários (modo %o); use chmod 600",
                           path, mode)
        return key
    if not create:
        raise FileNotFoundError(
            f"chave de cifragem não encontrada: {path} (e a variável {env_name} não está definida)"
        )
    try:
        return _create_key_file(path)
    except FileExistsError:
        # Outro processo criou o arquivo entre a verificação e a criação.
        return load_key(cfg, key_file=path, env_var=env_name, create=False)


def cipher_from_config(cfg, create: bool = True) -> TemplateCipher:
    """``TemplateCipher`` com a chave do perfil (ver ``load_key``)."""
    return TemplateCipher(load_key(cfg, create=create))
