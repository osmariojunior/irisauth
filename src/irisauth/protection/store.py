"""Repositório de templates FORA da cadeia (arquivo SQLite).

Cada registro, identificado por ``(user_id_hash, version)``, guarda apenas:

    texto cifrado (AES-256-GCM, com a etiqueta), nonce, salt do compromisso,
    n_bits, identificador do modelo, impressão digital da chave e as datas de
    criação e atualização (UTC).

O repositório NUNCA grava o template em claro, o embedding, a imagem, o token
do usuário nem o identificador pseudônimo (só o seu hash). A interface nem
sequer recebe embedding, imagem ou token. O template em claro passa por ``put``
apenas para ser cifrado em memória.

Revogação/reemissão: o estado (ativo/revogado) é do contrato inteligente. Aqui,
reemitir é gravar uma nova versão; o registro antigo pode ser apagado com
``delete`` (o SQLite é aberto com ``secure_delete`` para sobrescrever as páginas
liberadas).
"""
from __future__ import annotations

import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .commitment import SALT_BYTES
from .crypto import NONCE_BYTES, TemplateCipher, build_aad, cipher_from_config
from .settings import store_path

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS templates (
    user_id_hash BLOB    NOT NULL CHECK (length(user_id_hash) = 32),
    version      INTEGER NOT NULL CHECK (version >= 0),
    ciphertext   BLOB    NOT NULL,
    nonce        BLOB    NOT NULL CHECK (length(nonce) = 12),
    salt         BLOB    NOT NULL CHECK (length(salt) = 32),
    n_bits       INTEGER NOT NULL CHECK (n_bits > 0),
    model_id     TEXT    NOT NULL,
    key_id       TEXT    NOT NULL,
    created_at   TEXT    NOT NULL,
    updated_at   TEXT    NOT NULL,
    PRIMARY KEY (user_id_hash, version)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS store_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;
"""
_COLUMNS = "user_id_hash, version, ciphertext, nonce, salt, n_bits, model_id, key_id, created_at, updated_at"


class TemplateNotFoundError(LookupError):
    """Não há registro para o usuário/versão pedidos."""


class TemplateExistsError(ValueError):
    """Já existe registro para o usuário/versão (use ``overwrite=True`` ou outra versão)."""


@dataclass(frozen=True)
class TemplateRecord:
    """Registro do repositório (somente dados cifrados e metadados)."""

    user_id_hash: bytes
    version: int
    ciphertext: bytes
    nonce: bytes
    salt: bytes
    n_bits: int
    model_id: str
    key_id: str
    created_at: str
    updated_at: str

    @property
    def aad(self) -> bytes:
        """Dados associados com que o texto cifrado foi autenticado."""
        return build_aad(self.user_id_hash, self.version, self.n_bits, self.model_id, self.salt)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _check_uid(user_id_hash) -> bytes:
    if not isinstance(user_id_hash, (bytes, bytearray, memoryview)) or len(user_id_hash) != 32:
        raise ValueError("user_id_hash deve ter 32 bytes (use commitment.user_id_hash)")
    return bytes(user_id_hash)


class TemplateStore:
    """Repositório de templates cifrados em um arquivo SQLite.

    Args:
        path: arquivo do banco (criado se não existir, com permissão 0600).
        cipher: ``TemplateCipher`` usado para cifrar em ``put`` e decifrar em
            ``load_template``. Sem ele o repositório só lista, lê registros
            cifrados e apaga.

    A instância pode ser usada por várias threads (as operações são serializadas).
    """

    def __init__(self, path: str | os.PathLike, cipher: TemplateCipher | None = None):
        self.path = Path(path).expanduser()
        self.cipher = cipher
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existed = self.path.exists()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        if not existed:
            os.chmod(self.path, 0o600)
        with self._lock, self._conn:
            self._conn.execute("PRAGMA secure_delete = ON")
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT OR IGNORE INTO store_meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
        found = self._conn.execute("SELECT value FROM store_meta WHERE key = 'schema_version'").fetchone()[0]
        if int(found) != SCHEMA_VERSION:
            self._conn.close()
            raise RuntimeError(f"{self.path}: esquema {found} incompatível com o esperado ({SCHEMA_VERSION})")

    @classmethod
    def from_config(cls, cfg, create_key: bool = True) -> "TemplateStore":
        """Abre o repositório do perfil (``cfg.e2.protection.store``) com a chave do perfil."""
        return cls(store_path(cfg), cipher_from_config(cfg, create=create_key))

    # -- ciclo de vida ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "TemplateStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __len__(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM templates").fetchone()[0])

    # -- escrita ---------------------------------------------------------------

    def put(
        self,
        user_id_hash: bytes,
        version: int,
        template: bytes,
        *,
        salt: bytes,
        n_bits: int,
        model_id: str,
        overwrite: bool = False,
    ) -> TemplateRecord:
        """Cifra e grava o template protegido de ``(user_id_hash, version)``.

        Args:
            user_id_hash: 32 bytes (``commitment.user_id_hash``).
            version: versão do template (a mesma registrada no contrato).
            template: template protegido empacotado (``biohash_bytes``); só é
                usado em memória, para cifrar.
            salt: salt de 32 bytes do compromisso registrado na cadeia.
            n_bits: número de bits do template.
            model_id: identificador do modelo que gerou o embedding.
            overwrite: permite substituir um registro existente (mantém ``created_at``).

        Returns:
            O registro gravado (sem o template em claro).
        """
        if self.cipher is None:
            raise RuntimeError("repositório aberto sem chave: não é possível cifrar")
        uid = _check_uid(user_id_hash)
        version, n_bits = int(version), int(n_bits)
        if version < 0:
            raise ValueError("a versão deve ser >= 0")
        if not isinstance(salt, (bytes, bytearray, memoryview)) or len(salt) != SALT_BYTES:
            raise ValueError(f"o salt deve ter {SALT_BYTES} bytes")
        if not isinstance(template, (bytes, bytearray, memoryview)):
            raise ValueError("o template deve ser um objeto bytes (bits empacotados)")
        if n_bits < 1 or len(template) != (n_bits + 7) // 8:
            raise ValueError(
                f"template com {len(template)} bytes incompatível com n_bits={n_bits} "
                f"(esperado {(max(n_bits, 1) + 7) // 8})"
            )
        model_id = str(model_id)
        salt = bytes(salt)
        nonce, ciphertext = self.cipher.encrypt(bytes(template), build_aad(uid, version, n_bits, model_id, salt))
        now = _now()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT created_at FROM templates WHERE user_id_hash = ? AND version = ?", (uid, version),
            ).fetchone()
            if row is not None and not overwrite:
                raise TemplateExistsError(
                    f"já existe template para o usuário {uid.hex()[:12]}... na versão {version}"
                )
            created = row[0] if row is not None else now
            self._conn.execute(
                f"INSERT OR REPLACE INTO templates ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (uid, version, ciphertext, nonce, salt, n_bits, model_id, self.cipher.key_id, created, now),
            )
        return TemplateRecord(uid, version, ciphertext, nonce, salt, n_bits, model_id,
                              self.cipher.key_id, created, now)

    def delete(self, user_id_hash: bytes, version: int | None = None) -> int:
        """Apaga uma versão (ou todas, se ``version`` é None) de um usuário; devolve quantos registros saíram."""
        uid = _check_uid(user_id_hash)
        with self._lock, self._conn:
            if version is None:
                cursor = self._conn.execute("DELETE FROM templates WHERE user_id_hash = ?", (uid,))
            else:
                cursor = self._conn.execute(
                    "DELETE FROM templates WHERE user_id_hash = ? AND version = ?", (uid, int(version)),
                )
            return int(cursor.rowcount)

    # -- leitura ---------------------------------------------------------------

    def get(self, user_id_hash: bytes, version: int | None = None) -> TemplateRecord | None:
        """Registro cifrado de ``(user_id_hash, version)``; sem ``version``, a mais alta. ``None`` se não existe."""
        uid = _check_uid(user_id_hash)
        with self._lock:
            if version is None:
                row = self._conn.execute(
                    f"SELECT {_COLUMNS} FROM templates WHERE user_id_hash = ? ORDER BY version DESC LIMIT 1",
                    (uid,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    f"SELECT {_COLUMNS} FROM templates WHERE user_id_hash = ? AND version = ?",
                    (uid, int(version)),
                ).fetchone()
        return self._record(row) if row is not None else None

    def list(self, user_id_hash: bytes | None = None) -> list[TemplateRecord]:
        """Registros (de um usuário, ou todos), ordenados por usuário e versão."""
        with self._lock:
            if user_id_hash is None:
                rows = self._conn.execute(
                    f"SELECT {_COLUMNS} FROM templates ORDER BY user_id_hash, version"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT {_COLUMNS} FROM templates WHERE user_id_hash = ? ORDER BY version",
                    (_check_uid(user_id_hash),),
                ).fetchall()
        return [self._record(row) for row in rows]

    def versions(self, user_id_hash: bytes) -> list[int]:
        """Versões gravadas de um usuário, em ordem crescente."""
        return [record.version for record in self.list(user_id_hash)]

    def decrypt(self, record: TemplateRecord) -> bytes:
        """Decifra um registro; levanta ``TemplateDecryptionError`` se a autenticação falhar."""
        if self.cipher is None:
            raise RuntimeError("repositório aberto sem chave: não é possível decifrar")
        return self.cipher.decrypt(record.nonce, record.ciphertext, record.aad)

    def load_template(self, user_id_hash: bytes, version: int | None = None) -> tuple[bytes, TemplateRecord]:
        """Devolve ``(template em claro, registro)``; o template só existe em memória.

        Raises:
            TemplateNotFoundError: não há registro.
            TemplateDecryptionError: chave errada ou registro adulterado.
        """
        record = self.get(user_id_hash, version)
        if record is None:
            which = "mais recente" if version is None else f"versão {int(version)}"
            raise TemplateNotFoundError(
                f"template não encontrado para o usuário {bytes(user_id_hash).hex()[:12]}... ({which})"
            )
        return self.decrypt(record), record

    @staticmethod
    def _record(row) -> TemplateRecord:
        return TemplateRecord(
            user_id_hash=bytes(row[0]), version=int(row[1]), ciphertext=bytes(row[2]), nonce=bytes(row[3]),
            salt=bytes(row[4]), n_bits=int(row[5]), model_id=str(row[6]), key_id=str(row[7]),
            created_at=str(row[8]), updated_at=str(row[9]),
        )
