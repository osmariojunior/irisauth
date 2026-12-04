"""Testes dos compromissos keccak256 (hash do template e do identificador do usuário)."""
from __future__ import annotations

import pytest

from irisauth.protection import commitment as cm


def test_keccak256_known_vectors():
    # Vetores do Keccak-256 da EVM (diferem do SHA3-256 do NIST).
    assert cm.keccak256(b"").hex() == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    assert cm.keccak256(b"abc").hex() == "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"
    import hashlib

    assert cm.keccak256(b"abc") != hashlib.sha3_256(b"abc").digest()


def test_template_commitment_matches_solidity_packed_encoding():
    from web3 import Web3

    template = bytes(range(16))
    salt = bytes(range(100, 132))
    commitment = cm.template_commitment(template, salt)
    assert isinstance(commitment, bytes) and len(commitment) == 32
    assert commitment == cm.keccak256(salt + template)
    # keccak256(abi.encodePacked(bytes32 salt, bytes template)) no Solidity.
    assert commitment == bytes(Web3.solidity_keccak(["bytes32", "bytes"], [salt, template]))
    assert cm.verify_commitment(template, salt, commitment)
    assert not cm.verify_commitment(template[:-1] + b"\x00", salt, commitment)
    assert not cm.verify_commitment(template, bytes(32), commitment)


def test_salt_hides_the_template():
    template = b"\x5a" * 16
    salts = [cm.generate_salt() for _ in range(20)]
    assert all(len(s) == cm.SALT_BYTES == 32 for s in salts) and len(set(salts)) == 20
    commitments = {cm.template_commitment(template, s) for s in salts}
    assert len(commitments) == 20
    assert cm.keccak256(template) not in commitments


@pytest.mark.parametrize("salt", [b"", b"x" * 31, b"x" * 33, "s" * 32, None])
def test_commitment_rejects_bad_salt(salt):
    with pytest.raises(ValueError):
        cm.template_commitment(b"\x01" * 16, salt)


def test_commitment_rejects_bad_inputs():
    with pytest.raises(ValueError):
        cm.template_commitment(b"", bytes(32))
    with pytest.raises(ValueError):
        cm.template_commitment("texto", bytes(32))
    with pytest.raises(ValueError):
        cm.verify_commitment(b"\x01", bytes(32), b"curto")


def test_user_id_hash():
    from web3 import Web3

    uid = cm.user_id_hash("usuario-7f3a")
    assert isinstance(uid, bytes) and len(uid) == 32
    assert uid == bytes(Web3.keccak(text="usuario-7f3a"))
    assert uid != cm.user_id_hash("usuario-7f3b")
    assert cm.user_id_hash("íris") == cm.keccak256("íris".encode("utf-8"))
    for bad in ("", None, b"bytes", 123):
        with pytest.raises(ValueError):
            cm.user_id_hash(bad)


def test_generated_user_ids_are_random_pseudonyms():
    ids = {cm.generate_user_id() for _ in range(100)}
    assert len(ids) == 100
    assert all(len(i) == 32 and int(i, 16) >= 0 for i in ids)


def test_hex_helpers_round_trip():
    value = cm.keccak256(b"x")
    text = cm.to_hex(value)
    assert text.startswith("0x") and len(text) == 66
    assert cm.from_hex(text) == value == cm.from_hex(text[2:])
