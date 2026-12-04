"""Compromissos registrados na blockchain: hash do template e identificador do usuário.

Na cadeia ficam apenas valores de 32 bytes que não revelam dado pessoal:

* ``template_commitment = keccak256(salt || template)``: mesma primitiva do
  Solidity, equivalente a ``keccak256(abi.encodePacked(bytes32 salt, bytes template))``.
  O ``salt`` (32 bytes aleatórios, um por template emitido) fica FORA da cadeia,
  junto do template cifrado. Sem ele, quem lê a cadeia não consegue testar
  palpites do template offline.
* ``user_id_hash = keccak256(utf8(id))``, equivalente a ``keccak256(bytes(id))``
  no Solidity. O ``id`` deve ser um identificador PSEUDÔNIMO sorteado no
  cadastro (``generate_user_id``); nunca nome, CPF, e-mail ou outro dado pessoal,
  porque o hash de um valor previsível pode ser adivinhado.
"""
from __future__ import annotations

import hmac
import secrets

SALT_BYTES = 32
HASH_BYTES = 32


def keccak256(data: bytes) -> bytes:
    """Keccak-256 (o ``keccak256`` do Solidity/EVM; não é o SHA3-256 do NIST)."""
    from eth_hash.auto import keccak

    return bytes(keccak(bytes(data)))


def generate_salt() -> bytes:
    """Sorteia o salt de um template: 32 bytes do gerador criptográfico do sistema."""
    return secrets.token_bytes(SALT_BYTES)


def generate_user_id() -> str:
    """Sorteia um identificador pseudônimo de usuário (128 bits aleatórios em hexadecimal)."""
    return secrets.token_hex(16)


def template_commitment(template_bytes: bytes, salt: bytes) -> bytes:
    """Compromisso de 32 bytes do template protegido: ``keccak256(salt || template_bytes)``.

    Args:
        template_bytes: template protegido empacotado (``biohash_bytes``).
        salt: 32 bytes aleatórios (``generate_salt``), guardados fora da cadeia.
    """
    if not isinstance(template_bytes, (bytes, bytearray, memoryview)) or len(template_bytes) == 0:
        raise ValueError("template_bytes deve ser um objeto bytes não vazio")
    if not isinstance(salt, (bytes, bytearray, memoryview)) or len(salt) != SALT_BYTES:
        raise ValueError(f"o salt deve ter {SALT_BYTES} bytes")
    return keccak256(bytes(salt) + bytes(template_bytes))


def verify_commitment(template_bytes: bytes, salt: bytes, commitment: bytes) -> bool:
    """Confere, em tempo constante, se ``commitment`` corresponde a (template, salt)."""
    if not isinstance(commitment, (bytes, bytearray, memoryview)) or len(commitment) != HASH_BYTES:
        raise ValueError(f"o compromisso deve ter {HASH_BYTES} bytes")
    return hmac.compare_digest(template_commitment(template_bytes, salt), bytes(commitment))


def user_id_hash(pseudonymous_id: str) -> bytes:
    """Identificador de 32 bytes do usuário na cadeia: ``keccak256(utf8(id pseudônimo))``."""
    if not isinstance(pseudonymous_id, str) or not pseudonymous_id:
        raise ValueError("o identificador pseudônimo deve ser um texto não vazio")
    return keccak256(pseudonymous_id.encode("utf-8"))


def to_hex(value: bytes) -> str:
    """Bytes -> ``0x...`` (formato usado por web3.py e pelos exploradores de blocos)."""
    return "0x" + bytes(value).hex()


def from_hex(value: str) -> bytes:
    """``0x...`` (ou hexadecimal sem prefixo) -> bytes."""
    text = value[2:] if value.startswith(("0x", "0X")) else value
    return bytes.fromhex(text)
