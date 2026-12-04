"""Testes de ``irisauth.chain.wallet`` e da casca ``scripts/testnet_owner_key.py``.

Nenhum teste lê ``secrets/testnet.env`` nem usa a internet: o vigia de ``tests/testnet_guard.py``
derruba a abertura do arquivo real e qualquer conexão fora do loopback. Os segredos dos testes de
rede pública são SORTEADOS aqui (mnemônico e chave da dona, nunca abastecidos) e gravados em
arquivos sintéticos de pasta temporária, com permissão 600; com as chaves públicas do Hardhat a
recusa de contas de desenvolvimento não deixaria testar o modo chave própria. Nada é enviado: as
assinaturas ficam no processo, e a sonda de mainnet fala só com o servidor falso
(``tests/testnet_fake_rpc.py``).
"""
from __future__ import annotations

import copy
import importlib.util
import inspect
import io
import json
import os
import pickle
import re
import secrets
import stat
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
from eth_account import Account
from eth_account.hdaccount import generate_mnemonic
from eth_account.typed_transactions import TypedTransaction
from eth_account.types import Language
from eth_utils import keccak, to_checksum_address
from hexbytes import HexBytes

from irisauth.chain import wallet as W
from irisauth.chain.networks import (
    HARD_CAPS,
    HOODI_CHAIN_ID,
    LOCAL_CHAIN_ID,
    SEPOLIA_CHAIN_ID,
    TX_GAS_LIMIT_CAP,
    BudgetExceeded,
    FeeCapExceeded,
    SafetyRefusal,
)
from irisauth.chain.rpcguard import Endpoint, RpcGuard
from irisauth.chain.wallet import (
    PublicWallet,
    SigningPolicy,
    SigningRefused,
    Wallet,
    WalletError,
)
from testnet_fake_rpc import FakeRpc
from testnet_guard import REPO_ROOT, loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

HOODI = HOODI_CHAIN_ID
SEPOLIA = SEPOLIA_CHAIN_ID
LOCAL = LOCAL_CHAIN_ID
HARDHAT_MNEMONIC = "test test test test test test test test test test test junk"  # público, do Hardhat
HARDHAT_KEY0 = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"  # pública, conta i=0 do Hardhat
SCRIPT = REPO_ROOT / "scripts" / "testnet_owner_key.py"
GWEI = 10**9

Account.enable_unaudited_hdwallet_features()


# ---------------------------------------------------------------------------- apoio
class FakeClock:
    """Relógio monotônico falso para os guardas: o recuo e o limitador não gastam tempo real."""

    def __init__(self) -> None:
        self.now = 1000.0

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)


def fresh_mnemonic() -> str:
    return generate_mnemonic(12, Language.ENGLISH)


def fresh_key() -> str:
    return "0x" + secrets.token_hex(32)


def derived(mnemonic: str, index: int) -> str:
    return Account.from_mnemonic(mnemonic, account_path=f"m/44'/60'/0'/0/{index}").address


def derived_key(mnemonic: str, index: int) -> str:
    return Account.from_mnemonic(mnemonic, account_path=f"m/44'/60'/0'/0/{index}").key.hex()


def write_env(path: Path, *, mnemonic: str = "", owner: str = "", rpc: str = "", extra: str = "", mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# arquivo sintético de teste\n"
        f"{W.MNEMONIC_VAR}={mnemonic}\n{W.OWNER_KEY_VAR}={owner}\n{W.RPC_URL_VAR}={rpc}\n{extra}",
        encoding="utf-8",
    )
    os.chmod(path, mode)
    return path


@pytest.fixture()
def env_file(no_real_secrets) -> Path:  # noqa: F811 - fixture do vigia
    """Caminho apontado por ``IRISAUTH_TESTNET_ENV_FILE`` (o arquivo ainda não existe)."""
    return no_real_secrets


@pytest.fixture()
def mnemonic() -> str:
    return fresh_mnemonic()


def policy_for(wallet, *, chain_id: int | None = None, contract: str | None = None, allow_deploy: bool = False,
               recipients=None, max_gas: int = 200_000, max_fee: int = 5 * GWEI, per_tx: int = 10**16,
               max_value: int = 10**17) -> SigningPolicy:
    return SigningPolicy(
        chain_id=wallet.chain_id if chain_id is None else chain_id,
        contract=contract,
        allow_deploy=allow_deploy,
        funding_recipients=frozenset(wallet.addresses if recipients is None else recipients),
        max_gas_limit=max_gas,
        max_fee_per_gas_wei=max_fee,
        max_fee_per_tx_wei=per_tx,
        max_value_wei=max_value,
    )


def sign(wallet, policy, *, sender=None, to="__owner__", data="0x", value=0, gas=21_000, nonce=0,
         max_fee=2 * GWEI, tip=GWEI):
    target = wallet.operators[0] if to == "__owner__" else to
    return wallet.sign(
        sender or wallet.owner, to=target, data=data, value_wei=value, gas=gas, nonce=nonce,
        max_fee_per_gas_wei=max_fee, max_priority_fee_per_gas_wei=tip, policy=policy,
    )


CONTRACT = "0x" + "c0" * 20
CALL = "0x" + "12345678" + "00" * 32


@pytest.fixture()
def hoodi_wallet(env_file, mnemonic) -> Wallet:
    write_env(env_file, mnemonic=mnemonic)
    return Wallet.from_env_file(chain_id=HOODI)


# ---------------------------------------------------------------------------- derivação e dona
def test_local_dev_owner_is_hardhat_account_zero():
    wallet = Wallet.for_local_dev()
    assert wallet.owner == "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"
    assert wallet.owner_source == "hardhat_dev"
    assert wallet.chain_id == LOCAL
    assert wallet.operators == tuple(derived(HARDHAT_MNEMONIC, i) for i in (1, 2, 3, 4))
    assert wallet.holders == tuple(derived(HARDHAT_MNEMONIC, i) for i in (5, 6, 7))
    assert wallet.addresses == [wallet.owner, *wallet.operators, *wallet.holders]


def test_hardhat_dev_addresses_match_the_public_mnemonic():
    assert W.hardhat_dev_addresses() == frozenset(derived(HARDHAT_MNEMONIC, i) for i in range(20))
    assert W.is_dev_address("0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266")
    assert not W.is_dev_address("0x" + "11" * 20)
    assert not W.is_dev_address("nao e endereco")


def test_from_env_file_mnemonic_mode(env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic)
    wallet = Wallet.from_env_file(chain_id=HOODI)
    assert wallet.owner == derived(mnemonic, 0)
    assert wallet.owner_source == "mnemonic"
    assert wallet.operators == tuple(derived(mnemonic, i) for i in (1, 2, 3, 4))
    assert wallet.holders == tuple(derived(mnemonic, i) for i in (5, 6, 7))
    assert wallet.index_of(wallet.owner) == 0 and wallet.index_of(wallet.holders[-1]) == 7
    assert wallet.can_sign and wallet.has(wallet.operators[2]) and not wallet.has("0x" + "11" * 20)


def test_from_env_file_own_key_mode(env_file, mnemonic):
    key = fresh_key()
    write_env(env_file, mnemonic=mnemonic, owner=key)
    wallet = Wallet.from_env_file(chain_id=SEPOLIA)
    assert wallet.owner == Account.from_key(key).address
    assert wallet.owner_source == "private_key"
    assert wallet.index_of(wallet.owner) is None
    # operadoras e titulares continuam do mnemônico
    assert wallet.operators[0] == derived(mnemonic, 1)
    assert derived(mnemonic, 0) not in wallet.addresses


@pytest.mark.parametrize("form", ["sem_0x", "maiusculas", "aspas", "espacos"])
def test_own_key_accepted_forms(env_file, mnemonic, form):
    key = secrets.token_hex(32)
    stored = {"sem_0x": key, "maiusculas": "0X" + key.upper(), "aspas": f'"0x{key}"', "espacos": f"  0x{key}  "}[form]
    write_env(env_file, mnemonic=mnemonic, owner=stored)
    assert Wallet.from_env_file(chain_id=HOODI).owner == Account.from_key("0x" + key).address


def test_expected_owner_three_cases(env_file, mnemonic):
    key = fresh_key()
    write_env(env_file, mnemonic=mnemonic, owner=key)
    own = Account.from_key(key).address
    i0 = derived(mnemonic, 0)
    # 1) a dona do registro é a conta do autor: devolve a chave do campo
    wallet = Wallet.from_env_file(chain_id=HOODI, expected_owner=own.lower())
    assert (wallet.owner, wallet.owner_source) == (own, "private_key")
    # 2) a dona do registro é a i=0 (implantada antes de o autor colar a chave): devolve a i=0
    wallet = Wallet.from_env_file(chain_id=HOODI, expected_owner=i0)
    assert (wallet.owner, wallet.owner_source) == (i0, "mnemonic")
    assert wallet.secret_check(key)  # a chave do campo continua sendo segredo
    # 3) qualquer outra: recusa, dizendo o que fazer
    other = Account.create().address
    with pytest.raises(WalletError) as caught:
        Wallet.from_env_file(chain_id=HOODI, expected_owner=other)
    message = str(caught.value)
    assert other in message and own in message and i0 in message and W.OWNER_KEY_VAR in message
    assert key[2:] not in message.lower()
    # sem chave no campo, esperado = i=0 passa e esperado = outra recusa
    write_env(env_file, mnemonic=mnemonic)
    assert Wallet.from_env_file(chain_id=HOODI, expected_owner=i0).owner == i0
    with pytest.raises(WalletError):
        Wallet.from_env_file(chain_id=HOODI, expected_owner=own)


@pytest.mark.parametrize(
    "value",
    [
        "gato sapato chapeu",                                  # frase
        " ".join(["abandon"] * 11 + ["about"]),               # frase-semente válida no campo da chave
        "0x" + "ab" * 31,                                      # 62 hexadecimais
        "0x" + "zz" * 32,                                      # 64 caracteres, não hexadecimais
        "0x" + "ab" * 33,                                      # 66 hexadecimais
    ],
)
def test_invalid_owner_field_is_refused_without_echo(env_file, mnemonic, value):
    write_env(env_file, mnemonic=mnemonic, owner=value)
    with pytest.raises(WalletError) as caught:
        Wallet.from_env_file(chain_id=HOODI)
    message = str(caught.value)
    assert W.describe_shape(value) in message
    for piece in set(value.split()):
        assert piece.lower() not in message.lower()
    assert caught.value.__cause__ is None and caught.value.__context__ is None


def test_owner_key_out_of_curve_is_refused(env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic, owner="0x" + "f" * 64)
    with pytest.raises(WalletError, match="fora do intervalo da curva"):
        Wallet.from_env_file(chain_id=HOODI)


def test_normalize_and_shape_helpers():
    key = secrets.token_hex(32)
    assert W.normalize_owner_key("0x" + key.upper()) == key
    assert W.normalize_owner_key(key) == key
    assert W.normalize_owner_key("abc") is None and W.normalize_owner_key(None) is None  # type: ignore[arg-type]
    assert W.describe_shape("uma duas tres") == "13 caracteres, 3 palavra(s)"
    assert W.address_from_key("0x" + "f" * 64) is None
    assert W.address_from_key(HARDHAT_KEY0) == "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"


# ---------------------------------------------------------------------------- arquivo de segredos
def test_export_line_is_refused_citing_only_the_name(env_file, mnemonic):
    env_file.write_text(f"export {W.MNEMONIC_VAR}={mnemonic}\n", encoding="utf-8")
    os.chmod(env_file, 0o600)
    with pytest.raises(WalletError) as caught:
        Wallet.from_env_file(chain_id=HOODI)
    message = str(caught.value)
    assert W.MNEMONIC_VAR in message and "export" in message
    assert not any(word in message.split() for word in mnemonic.split())
    with pytest.raises(WalletError):
        W.read_env_value(env_file, W.OWNER_KEY_VAR)


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o400, 0o700])
def test_permission_other_than_600_is_refused(env_file, mnemonic, mode):
    write_env(env_file, mnemonic=mnemonic, mode=mode)
    with pytest.raises(WalletError, match="600"):
        Wallet.from_env_file(chain_id=HOODI)


def test_duplicate_name_is_refused(env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic, extra=f"{W.OWNER_KEY_VAR}={fresh_key()}\n")
    with pytest.raises(WalletError, match="mais de uma vez"):
        W.read_env_value(env_file, W.OWNER_KEY_VAR)


def test_read_env_value_reads_one_key(env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic, owner="'0xabc'", extra="OUTRA = valor # sem comentário\n")
    assert W.read_env_value(env_file, W.MNEMONIC_VAR) == mnemonic
    assert W.read_env_value(env_file, W.OWNER_KEY_VAR) == "0xabc"  # um par de aspas é tirado
    assert W.read_env_value(env_file, "OUTRA") == "valor # sem comentário"
    assert W.read_env_value(env_file, "AUSENTE") is None
    with pytest.raises(ValueError):
        W.read_env_value(env_file, "nome inválido")


def test_missing_env_file_is_refused(env_file):
    with pytest.raises(WalletError, match="não encontrado"):
        Wallet.from_env_file(chain_id=HOODI)


def test_update_env_value_is_atomic_and_keeps_other_lines(env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic, owner="", extra="# fim\n")
    key = fresh_key()
    W.update_env_value(env_file, W.OWNER_KEY_VAR, key)
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    text = env_file.read_text(encoding="utf-8")
    assert f"{W.OWNER_KEY_VAR}={key}" in text and "# fim" in text and mnemonic in text
    W.update_env_value(env_file, "NOVA", "1")
    assert env_file.read_text(encoding="utf-8").splitlines()[-1] == "NOVA=1"
    assert [p.name for p in env_file.parent.iterdir()] == [env_file.name]  # nenhum temporário deixado
    with pytest.raises(WalletError):
        W.update_env_value(env_file, "NOVA", "a\nb")


def test_env_path_is_resolved_at_call_time(monkeypatch, tmp_path, env_file):
    assert W.resolve_env_path() == env_file
    other = tmp_path / "outro.env"
    monkeypatch.setenv(W.ENV_FILE_VAR, str(other))
    assert W.resolve_env_path() == other
    assert W.resolve_env_path(tmp_path / "ignorado.env") == other  # a variável prevalece
    monkeypatch.delenv(W.ENV_FILE_VAR)
    assert W.resolve_env_path(tmp_path / "dado.env") == tmp_path / "dado.env"
    monkeypatch.setenv("IRISAUTH_ROOT", str(tmp_path))
    assert W.resolve_env_path() == tmp_path.resolve() / "secrets" / "testnet.env"


def test_exported_secret_is_refused(monkeypatch, env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic)
    W.refuse_exported_secrets()
    for name in W.SECRET_ENV_NAMES:
        monkeypatch.setenv(name, "valor-canario-123")
        with pytest.raises(WalletError) as caught:
            Wallet.from_env_file(chain_id=HOODI)
        assert name in str(caught.value) and "valor-canario-123" not in str(caught.value)
        assert caught.value.exit_code == 2
        monkeypatch.delenv(name)
    monkeypatch.setenv(W.OWNER_KEY_VAR, "   ")  # vazio não vaza nada
    W.refuse_exported_secrets()
    with pytest.raises(WalletError):
        W.refuse_exported_secrets({W.RPC_URL_VAR: "https://x"})


def _all_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) + repr(exc) + str(exc.args)


def _bad_checksum(words: list[str]) -> str:
    """Mesmas 11 primeiras palavras e uma última da lista que deixa a soma de verificação errada."""
    from eth_account.hdaccount.mnemonic import Mnemonic

    checker = Mnemonic(Language.ENGLISH)
    for candidate in checker.wordlist:
        phrase = " ".join(words[:-1] + [candidate])
        if not checker.is_mnemonic_valid(phrase):
            return phrase
    raise AssertionError("nenhuma troca invalidou a soma")  # pragma: no cover


@pytest.mark.parametrize("damage", ["espaco_duplo", "aspa", "palavra_errada", "soma_errada", "maiuscula", "curto"])
@pytest.mark.parametrize("debug", ["0", "1"])
def test_bad_mnemonic_raises_wallet_error_without_any_word(monkeypatch, env_file, mnemonic, damage, debug):
    monkeypatch.setenv("IRISAUTH_DEBUG", debug)
    words = mnemonic.split()
    bad = {
        "espaco_duplo": "  ".join(words),
        "aspa": '"' + " ".join(words),
        "palavra_errada": " ".join(words[:-1] + ["zzzzqx"]),
        "soma_errada": _bad_checksum(words),
        "maiuscula": " ".join(w.upper() for w in words),
        "curto": " ".join(words[:5]),
    }[damage]
    write_env(env_file, mnemonic=bad)
    with pytest.raises(WalletError) as caught:
        Wallet.from_env_file(chain_id=HOODI)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    message_tokens = set(re.findall(r"[a-z]+", str(caught.value).lower()))
    assert not message_tokens & (set(words) | {"zzzzqx"})
    full = re.sub(r"[^a-z]+", " ", _all_text(caught.value).lower())
    for first, second in zip(words, words[1:]):  # nenhum par de palavras seguidas, nem no rastro
        assert f" {first} {second} " not in f" {full} "


def test_hardhat_mnemonic_is_refused_on_public_network(env_file):
    write_env(env_file, mnemonic=HARDHAT_MNEMONIC)
    with pytest.raises(WalletError, match="desenvolvimento"):
        Wallet.from_env_file(chain_id=HOODI)


@pytest.mark.parametrize("index", [0, 5, 19])
def test_hardhat_owner_key_is_refused_on_public_network(env_file, mnemonic, index):
    key = Account.from_mnemonic(HARDHAT_MNEMONIC, account_path=f"m/44'/60'/0'/0/{index}").key.hex()
    write_env(env_file, mnemonic=mnemonic, owner=key)
    with pytest.raises(WalletError, match="desenvolvimento") as caught:
        Wallet.from_env_file(chain_id=SEPOLIA)
    assert key.removeprefix("0x") not in str(caught.value)
    # mesmo com expected_owner apontando a i=0 do mnemônico: chave pública no campo é recusa
    with pytest.raises(WalletError):
        Wallet.from_env_file(chain_id=SEPOLIA, expected_owner=derived(mnemonic, 0))


def test_dev_account_refused_for_each_of_the_eight_addresses():
    for address in sorted(W.hardhat_dev_addresses())[:8]:
        with pytest.raises(WalletError):
            W.assert_no_dev_accounts(["0x" + "11" * 20, address])
    W.assert_no_dev_accounts(["0x" + "11" * 20])


@pytest.mark.parametrize("chain_id", [LOCAL, 1, 5, 137])
def test_secrets_wallet_refuses_local_and_unknown_chains(env_file, mnemonic, chain_id):
    write_env(env_file, mnemonic=mnemonic)
    with pytest.raises((WalletError, SafetyRefusal)):
        Wallet.from_env_file(chain_id=chain_id)


def test_index_validation(env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic)
    with pytest.raises(WalletError, match="repetidos"):
        Wallet.from_env_file(chain_id=HOODI, operator_indices=(1, 2), holder_indices=(2, 3))
    with pytest.raises(WalletError):
        Wallet.from_env_file(chain_id=HOODI, operator_indices=(-1,))
    with pytest.raises(WalletError):
        Wallet.from_env_file(chain_id=HOODI, operator_indices=())


def test_owner_key_equal_to_an_operator_is_refused(env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic, owner=derived_key(mnemonic, 1))
    with pytest.raises(WalletError, match="distintas"):
        Wallet.from_env_file(chain_id=HOODI)


def test_rpc_url_rule_and_secrecy(env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic, rpc="http://provedor.exemplo.org/v2/CHAVEsecretaDoProvedor123")
    with pytest.raises(WalletError) as caught:
        Wallet.from_env_file(chain_id=HOODI)
    assert "CHAVEsecreta" not in str(caught.value) and "provedor.exemplo.org" in str(caught.value)
    url = "https://provedor.exemplo.org/v2/CHAVEsecretaDoProvedor123?token=outroSegredoDeConsulta99"
    write_env(env_file, mnemonic=mnemonic, rpc=url)
    wallet = Wallet.from_env_file(chain_id=HOODI)
    assert wallet.private_rpc_url() == url
    assert wallet.secret_check("erro em CHAVEsecretaDoProvedor123")
    assert wallet.secret_check("consulta outroSegredoDeConsulta99")
    assert not wallet.secret_check("https://provedor.exemplo.org")
    assert url not in repr(wallet)


# ---------------------------------------------------------------------------- sob pytest
def test_real_secrets_path_is_refused_under_pytest(monkeypatch, tmp_path):
    real = REPO_ROOT / "secrets" / "testnet.env"
    with pytest.raises(WalletError, match="secrets/"):
        W.read_env_value(real, W.MNEMONIC_VAR)
    monkeypatch.delenv(W.ENV_FILE_VAR)
    assert W.resolve_env_path() == REPO_ROOT / "secrets" / "testnet.env"
    with pytest.raises(WalletError, match="secrets/"):
        Wallet.from_env_file(chain_id=HOODI)
    with pytest.raises(WalletError, match="secrets/"):
        PublicWallet.from_addresses_file(REPO_ROOT / "secrets" / "testnet_addresses.json")
    with pytest.raises(WalletError, match="secrets/"):
        W.update_env_value(real, W.OWNER_KEY_VAR, "")
    # outra raiz (IRISAUTH_ROOT): qualquer arquivo em <raiz>/secrets/ também é recusado
    root = tmp_path / "raiz"
    fake = write_env(root / "secrets" / "testnet.env", mnemonic=fresh_mnemonic())
    monkeypatch.setenv("IRISAUTH_ROOT", str(root))
    with pytest.raises(WalletError, match="secrets/"):
        W.read_env_value(fake, W.MNEMONIC_VAR)
    with pytest.raises(WalletError, match="secrets/"):
        Wallet.from_env_file(chain_id=HOODI)


# ---------------------------------------------------------------------------- política de assinatura
def test_policy_rejects_bad_construction():
    base = dict(chain_id=HOODI, contract=None, allow_deploy=False, funding_recipients=frozenset(),
                max_gas_limit=100_000, max_fee_per_gas_wei=5 * GWEI, max_fee_per_tx_wei=10**16, max_value_wei=10**17)
    SigningPolicy(**base)
    for change, error in [
        ({"chain_id": 1}, SafetyRefusal),
        ({"chain_id": 5}, SafetyRefusal),
        ({"max_gas_limit": TX_GAS_LIMIT_CAP + 1}, SigningRefused),
        ({"max_gas_limit": 20_999}, SigningRefused),
        ({"max_fee_per_gas_wei": HARD_CAPS[HOODI].max_fee_per_gas_wei + 1}, FeeCapExceeded),
        ({"max_fee_per_tx_wei": HARD_CAPS[HOODI].max_total_fee_wei + 1}, BudgetExceeded),
        ({"max_value_wei": HARD_CAPS[HOODI].max_funding_wei + 1}, BudgetExceeded),
        ({"contract": "0x1234"}, SigningRefused),
        ({"funding_recipients": "0x" + "11" * 20}, SigningRefused),
        ({"contract": CONTRACT, "funding_recipients": frozenset({CONTRACT})}, SigningRefused),
        ({"max_value_wei": True}, SigningRefused),
        ({"allow_deploy": 1}, SigningRefused),
    ]:
        with pytest.raises(error):
            SigningPolicy(**(base | change))
    policy = SigningPolicy(**(base | {"contract": CONTRACT.lower(), "funding_recipients": {("0x" + "ab" * 20)}}))
    assert policy.contract == to_checksum_address(CONTRACT)
    assert policy.funding_recipients == frozenset({to_checksum_address("0x" + "ab" * 20)})


def _decoded(signed) -> dict:
    return dict(TypedTransaction.from_bytes(HexBytes(signed.raw)).as_dict())


def test_signed_raw_is_type2_with_chain_id(hoodi_wallet):
    wallet = hoodi_wallet
    policy = policy_for(wallet, contract=CONTRACT)
    signed = sign(wallet, policy, to=CONTRACT, data=CALL, gas=60_000, nonce=7)
    assert signed.raw[0] == 0x02
    decoded = _decoded(signed)
    assert decoded["chainId"] == HOODI and decoded["nonce"] == 7 and decoded["gas"] == 60_000
    assert signed.tx_hash == "0x" + keccak(signed.raw).hex()
    assert Account.recover_transaction(signed.raw) == wallet.owner == signed.sender
    assert signed.chain_id == HOODI and signed.sign_ns > 0
    assert signed.raw.hex() not in repr(signed)


def test_policy_matrix_chain_id(hoodi_wallet):
    wallet = hoodi_wallet
    with pytest.raises(SigningRefused, match="chain ID"):
        sign(wallet, policy_for(wallet, chain_id=SEPOLIA))
    with pytest.raises(SigningRefused, match="chain ID"):
        sign(wallet, policy_for(wallet, chain_id=LOCAL))
    local = Wallet.for_local_dev()
    with pytest.raises(SigningRefused, match="chain ID"):
        sign(local, policy_for(local, chain_id=HOODI))
    sign(wallet, policy_for(wallet))
    sign(local, policy_for(local))


def test_policy_matrix_destination(hoodi_wallet):
    wallet = hoodi_wallet
    stranger = Account.create().address
    policy = policy_for(wallet, contract=CONTRACT)
    sign(wallet, policy, to=CONTRACT, data=CALL, gas=60_000)                        # contrato
    sign(wallet, policy, to=wallet.holders[0], value=10**15)                        # conta própria
    sign(wallet, policy, sender=wallet.operators[0], to=wallet.owner, value=10**15)  # devolução à dona
    with pytest.raises(SigningRefused, match="destino"):
        sign(wallet, policy, to=stranger)
    with pytest.raises(SigningRefused, match="destino"):
        sign(wallet, policy_for(wallet, contract=CONTRACT, recipients=[*wallet.addresses, stranger]), to=stranger,
             value=1)
    with pytest.raises(SigningRefused, match="destino"):  # conta da carteira fora de funding_recipients
        sign(wallet, policy_for(wallet, recipients=[wallet.owner]), to=wallet.holders[0], value=1)
    with pytest.raises(SigningRefused, match="criação"):
        sign(wallet, policy, to=None, data="0x6080", gas=100_000)
    deploy = policy_for(wallet, allow_deploy=True)
    signed = sign(wallet, deploy, to=None, data="0x6080604052", gas=100_000)
    assert _decoded(signed)["to"] in (b"", None)
    with pytest.raises(SigningRefused, match="dona"):
        sign(wallet, deploy, sender=wallet.operators[0], to=None, data="0x6080", gas=100_000)
    with pytest.raises(SigningRefused):
        sign(wallet, deploy, to=None, data="0x", gas=100_000)
    with pytest.raises(SigningRefused, match="não é conta"):
        sign(wallet, policy, sender=stranger)
    with pytest.raises(SigningRefused):
        sign(wallet, policy, to="0x1234")


def test_policy_matrix_value(hoodi_wallet):
    wallet = hoodi_wallet
    policy = policy_for(wallet, contract=CONTRACT, max_value=10**16)
    with pytest.raises(SigningRefused, match="valor"):
        sign(wallet, policy, to=CONTRACT, data=CALL, value=1, gas=60_000)
    with pytest.raises(BudgetExceeded):
        sign(wallet, policy, to=wallet.operators[0], value=10**16 + 1)
    sign(wallet, policy, to=wallet.operators[0], value=10**16)
    with pytest.raises(SigningRefused, match="valor"):
        sign(wallet, policy_for(wallet, allow_deploy=True), to=None, data="0x6080", value=1, gas=100_000)
    with pytest.raises(SigningRefused):
        sign(wallet, policy, to=wallet.operators[0], value=-1)
    with pytest.raises(SigningRefused):
        sign(wallet, policy, to=wallet.operators[0], value=True)


def test_policy_matrix_data(hoodi_wallet):
    wallet = hoodi_wallet
    policy = policy_for(wallet, contract=CONTRACT)
    stamp = "0x" + "ab" * W.STAMP_MAX_DATA_BYTES
    signed = sign(wallet, policy, to=wallet.owner, data=stamp, gas=30_000)           # carimbo do protocolo
    assert bytes(_decoded(signed)["data"]) == bytes.fromhex(stamp[2:])
    with pytest.raises(SigningRefused, match="dados"):
        sign(wallet, policy, to=wallet.owner, data=stamp + "cd", gas=30_000)          # 33 bytes
    with pytest.raises(SigningRefused, match="dados"):
        sign(wallet, policy, to=wallet.owner, data="0xab", value=1, gas=30_000)       # carimbo com valor
    with pytest.raises(SigningRefused, match="dados"):
        sign(wallet, policy, to=wallet.operators[0], data="0xab", gas=30_000)         # transferência a outra conta
    with pytest.raises(SigningRefused, match="seletor"):
        sign(wallet, policy, to=CONTRACT, data="0x1234", gas=60_000)
    for bad in ("1234", "0x123", "0xzz", b"\x12\x34\x56\x78"):
        with pytest.raises(SigningRefused, match="hexadecimal"):
            sign(wallet, policy, to=CONTRACT, data=bad, gas=60_000)


def test_policy_matrix_gas_and_fees(hoodi_wallet):
    wallet = hoodi_wallet
    policy = policy_for(wallet, contract=CONTRACT, max_gas=100_000, max_fee=5 * GWEI, per_tx=100_000 * 4 * GWEI)
    with pytest.raises(SigningRefused, match="gás"):
        sign(wallet, policy, to=CONTRACT, data=CALL, gas=100_001)
    with pytest.raises(SigningRefused):
        sign(wallet, policy, to=CONTRACT, data=CALL, gas=20_999)
    with pytest.raises(FeeCapExceeded):
        sign(wallet, policy, to=CONTRACT, data=CALL, gas=60_000, max_fee=5 * GWEI + 1)
    with pytest.raises(FeeCapExceeded, match="gorjeta"):
        sign(wallet, policy, to=CONTRACT, data=CALL, gas=60_000, max_fee=GWEI, tip=GWEI + 1)
    with pytest.raises(BudgetExceeded, match="por transação"):
        sign(wallet, policy, to=CONTRACT, data=CALL, gas=100_000, max_fee=4 * GWEI + 1)
    sign(wallet, policy, to=CONTRACT, data=CALL, gas=100_000, max_fee=4 * GWEI)
    with pytest.raises(SigningRefused):
        sign(wallet, policy, to=CONTRACT, data=CALL, gas=60_000, nonce=-1)
    with pytest.raises(SigningRefused):
        sign(wallet, policy, to=CONTRACT, data=CALL, gas=60_000, max_fee=0)
    # o teto do código vale mesmo com política mais frouxa no nó local? (31337 não tem teto)
    local = Wallet.for_local_dev()
    sign(local, policy_for(local, max_fee=10**12, per_tx=10**18), max_fee=10**12, tip=1)


def test_hard_cap_is_checked_at_sign_time(hoodi_wallet, monkeypatch):
    wallet = hoodi_wallet
    policy = policy_for(wallet, contract=CONTRACT, max_fee=20 * GWEI, per_tx=10**17)
    sign(wallet, policy, to=CONTRACT, data=CALL, gas=60_000, max_fee=20 * GWEI)
    # política montada por fora do construtor (dublê permissivo) não passa do teto do código
    loose = object.__new__(SigningPolicy)
    for name, value in {**policy.__dict__, "max_fee_per_gas_wei": 10**12}.items():
        object.__setattr__(loose, name, value)
    with pytest.raises(FeeCapExceeded):
        sign(wallet, loose, to=CONTRACT, data=CALL, gas=60_000, max_fee=21 * GWEI)


@pytest.mark.parametrize(
    "change",
    [
        {"gasPrice": GWEI},
        {"authorizationList": []},
        {"blobVersionedHashes": []},
        {"maxFeePerBlobGas": 1},
        {"type": 0},
        {"type": 1},
        {"type": 3},
        {"type": 4},
        {"type": "0x2"},
        {"chainId": None},
        {"chainId": 1},
        {"chainId": SEPOLIA},
        {"accessList": [{"address": CONTRACT, "storageKeys": []}]},
        {"extra": 1},
    ],
)
def test_type2_dictionary_guard_refuses(change):
    tx = {"type": 2, "chainId": HOODI, "nonce": 0, "maxPriorityFeePerGas": 1, "maxFeePerGas": 2, "gas": 21_000,
          "to": CONTRACT, "value": 0, "data": "0x", "accessList": []}
    W.assert_type2_transaction(tx, chain_id=HOODI)
    bad = dict(tx) | change
    if change == {"chainId": None}:
        del bad["chainId"]
    with pytest.raises(SafetyRefusal):
        W.assert_type2_transaction(bad, chain_id=HOODI)


def test_wallet_exposes_no_generic_signing(hoodi_wallet):
    forbidden = ("sign_message", "unsafe_sign_hash", "sign_typed_data", "sign_authorization", "sign_transaction",
                 "signHash", "key", "private_key", "_private_key", "account", "local_account")
    for target in (hoodi_wallet, Wallet, hoodi_wallet.public(), PublicWallet):
        for name in forbidden:
            assert not hasattr(target, name), name
    for signer in hoodi_wallet._signers.values():  # noqa: SLF001 - conferência do embrulho das contas
        for name in forbidden:
            assert not hasattr(signer, name), name
    parameters = inspect.signature(Wallet.sign).parameters
    assert set(parameters) == {"self", "sender", "to", "data", "value_wei", "gas", "nonce", "max_fee_per_gas_wei",
                               "max_priority_fee_per_gas_wei", "policy"}
    with pytest.raises(TypeError):
        hoodi_wallet.sign(hoodi_wallet.owner, to=CONTRACT, data=CALL, value_wei=0, gas=60_000, nonce=0,  # type: ignore
                          max_fee_per_gas_wei=GWEI, max_priority_fee_per_gas_wei=1,
                          policy=policy_for(hoodi_wallet, contract=CONTRACT), gasPrice=GWEI)
    with pytest.raises(TypeError):
        Wallet()


def test_repr_str_pickle_and_copy_without_secrets(env_file, mnemonic):
    key = fresh_key()
    write_env(env_file, mnemonic=mnemonic, owner=key, rpc="https://rpc.exemplo.org/v3/segredoDaUrlDoProvedor42")
    wallet = Wallet.from_env_file(chain_id=HOODI)
    texts = [repr(wallet), str(wallet), json.dumps(wallet.describe())]
    for signer in wallet._signers.values():  # noqa: SLF001
        texts += [repr(signer), str(signer)]
        with pytest.raises(TypeError):
            pickle.dumps(signer)
        with pytest.raises(TypeError):
            copy.copy(signer)
        with pytest.raises(TypeError):
            copy.deepcopy(signer)
    for action in (lambda: pickle.dumps(wallet), lambda: copy.copy(wallet), lambda: copy.deepcopy(wallet)):
        with pytest.raises(TypeError):
            action()
    with pytest.raises(TypeError):
        vars(wallet)  # sem __dict__: nada a despejar por acidente
    joined = "\n".join(texts)
    assert not wallet.secret_check(joined)
    assert key[2:] not in joined.lower()
    assert "segredoDaUrl" not in joined


def test_secret_check(env_file, mnemonic):
    key = fresh_key()
    url = "https://rpc.exemplo.org/v3/segredoDaUrlDoProvedor42"
    write_env(env_file, mnemonic=mnemonic, owner=key, rpc=url)
    wallet = Wallet.from_env_file(chain_id=HOODI)
    words = mnemonic.split()
    assert wallet.secret_check(f"chave {key}")
    assert wallet.secret_check(f"chave {key[2:].upper()}")
    assert wallet.secret_check(b"x" + bytes.fromhex(key[2:]).hex().encode())
    assert wallet.secret_check(derived_key(mnemonic, 3))                      # chave derivada de uma operadora
    assert wallet.secret_check("  ".join(w.upper() for w in words))           # espaços e caixa normalizados
    assert wallet.secret_check(json.dumps(words))                             # ["w1", "w2", ...]
    assert wallet.secret_check("frase:\n" + "\n".join(words))
    assert wallet.secret_check(url)
    assert not wallet.secret_check(" ".join(words[:11]))                      # frase incompleta não é a frase
    assert not wallet.secret_check(json.dumps(wallet.describe()))
    assert not wallet.secret_check("0x" + "00" * 32)
    assert not PublicWallet.from_addresses_file(
        W.write_addresses_file(wallet, env_file.parent / "enderecos.json", confirm=lambda text: True)
    ).secret_check(key)


@pytest.mark.parametrize("separator", ["\n", ",\n", "\t", "\r\n", "\r", " \n\t "])
def test_secret_check_sees_mnemonic_inside_json_escapes(hoodi_wallet, mnemonic, separator):
    """Trava B4: o diário confere o texto JÁ serializado; o escape \\n não pode colar o ``n`` na palavra."""
    joined = separator.join(mnemonic.split())
    assert hoodi_wallet.secret_check(joined)  # texto cru
    for document in ({"text": f"erro {joined} fim"}, [joined], {"aninhado": {"lista": [joined]}}):
        for ensure_ascii in (True, False):
            assert hoodi_wallet.secret_check(json.dumps(document, ensure_ascii=ensure_ascii)), (separator, document)
    # escape \uXXXX de letra e de espaço, e barra invertida literal entre as palavras
    words = mnemonic.split()
    assert hoodi_wallet.secret_check('"' + "\\u0020".join(words) + '"')
    assert hoodi_wallet.secret_check(json.dumps("\\".join(words)))
    spelled = '"' + " ".join(words[:-1]) + " " + "".join(f"\\u{ord(c):04x}" for c in words[-1]) + '"'
    assert hoodi_wallet.secret_check(spelled)  # última palavra escrita só com \uXXXX
    # sem o mnemônico, os escapes não inventam segredo
    assert not hoodi_wallet.secret_check(json.dumps({"text": "linha\nnormal\tcom\r\nescapes"}))
    assert not hoodi_wallet.secret_check(json.dumps(separator.join(words[:11])))


def test_secret_check_refuses_the_eight_verification_variants(env_file, mnemonic):
    """As oito variantes da verificação (chave em quatro grafias, frase em três, chave da URL), cruas e em JSON."""
    key = fresh_key()
    url_key = "segredoDaUrlDoProvedor" + secrets.token_hex(8)
    write_env(env_file, mnemonic=mnemonic, owner=key, rpc=f"https://rpc.exemplo.org/v3/{url_key}")
    wallet = Wallet.from_env_file(chain_id=HOODI)
    bare = key[2:]
    variants = [bare, bare.upper(), "0x" + bare, "0X" + bare.upper(), mnemonic.upper(),
                "  ".join(mnemonic.split()), mnemonic.replace(" ", ",\n"), url_key]
    for index, variant in enumerate(variants):
        assert wallet.secret_check(f"erro {variant}"), index
        assert wallet.secret_check(json.dumps({"event": "NOTE", "text": f"erro {variant}"},
                                              ensure_ascii=False, separators=(",", ":"))), index


# ---------------------------------------------------------------------------- carteira local
def test_for_local_dev_with_owner_key():
    key = fresh_key()
    wallet = Wallet.for_local_dev(owner_key=key)
    assert wallet.owner_source == "private_key"
    assert wallet.owner == Account.from_key(key).address
    assert wallet.operators[0] == derived(HARDHAT_MNEMONIC, 1)
    assert wallet.secret_check(key)
    sign(wallet, policy_for(wallet))
    with pytest.raises(SigningRefused, match="chain ID"):
        sign(wallet, policy_for(wallet, chain_id=HOODI))
    with pytest.raises(WalletError):
        Wallet.for_local_dev(chain_id=HOODI)
    with pytest.raises(WalletError):
        Wallet.for_local_dev(owner_key="frase qualquer")
    with pytest.raises(WalletError):
        Wallet.for_local_dev(owner_key="0x" + "f" * 64)


def test_for_local_dev_never_reads_secrets(monkeypatch, env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic, owner=fresh_key())
    wallet = Wallet.for_local_dev()
    assert wallet.owner == "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"
    assert derived(mnemonic, 1) not in wallet.addresses


# ---------------------------------------------------------------------------- arquivo de endereços
def test_write_addresses_file_only_public_data_and_confirmation(env_file, mnemonic, tmp_path):
    target = tmp_path / "testnet_addresses.json"
    old = {
        "derivation": "m/44'/60'/0'/0/i",
        "accounts": [{"index": 0, "role": "dono/implantador", "address": derived(mnemonic, 0)}]
        + [{"index": i, "role": f"operadora {i}", "address": derived(mnemonic, i)} for i in (1, 2, 3, 4)]
        + [{"index": i, "role": f"titular {i - 4}", "address": derived(mnemonic, i)} for i in (5, 6, 7)],
    }
    target.write_text(json.dumps(old, indent=2), encoding="utf-8")
    before = PublicWallet.from_addresses_file(target)  # formato atual do repositório (sem owner_source)
    assert before.owner == derived(mnemonic, 0) and before.owner_source == "mnemonic"
    assert before.holders == tuple(derived(mnemonic, i) for i in (5, 6, 7))

    key = fresh_key()
    write_env(env_file, mnemonic=mnemonic, owner=key)
    wallet = Wallet.from_env_file(chain_id=HOODI)
    shown: list[str] = []

    with pytest.raises(WalletError, match="nada foi gravado"):
        W.write_addresses_file(wallet, target, confirm=lambda text: shown.append(text) or False)
    assert json.loads(target.read_text(encoding="utf-8")) == old
    with pytest.raises(WalletError, match="nada foi gravado"):
        W.write_addresses_file(wallet, target)
    with pytest.raises(WalletError):
        W.write_addresses_file(wallet, target, confirm=lambda text: "sim")  # type: ignore[arg-type,return-value]
    assert json.loads(target.read_text(encoding="utf-8")) == old
    assert "Antes:" in shown[0] and "Depois:" in shown[0]
    assert derived(mnemonic, 0) in shown[0] and wallet.owner in shown[0]

    assert W.write_addresses_file(wallet, target, confirm=lambda text: True) == target
    content = target.read_text(encoding="utf-8")
    assert not wallet.secret_check(content)
    document = json.loads(content)
    assert set(document) == {"derivation", "owner_source", "accounts"}
    assert all(set(entry) == {"index", "role", "address"} for entry in document["accounts"])
    assert document["owner_source"] == "private_key"
    after = PublicWallet.from_addresses_file(target)
    assert after.addresses == wallet.addresses and after.roles == wallet.roles
    assert after.owner_source == "private_key" and after.index_of(wallet.owner) is None
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    with pytest.raises(WalletError):
        W.write_addresses_file(wallet.public(), target, confirm=lambda text: True)  # type: ignore[arg-type]


def test_from_env_file_checks_addresses_file(env_file, mnemonic, tmp_path):
    write_env(env_file, mnemonic=mnemonic)
    wallet = Wallet.from_env_file(chain_id=HOODI)
    target = W.write_addresses_file(wallet, tmp_path / "enderecos.json", confirm=lambda text: True)
    Wallet.from_env_file(chain_id=HOODI, addresses_file=target)
    write_env(env_file, mnemonic=mnemonic, owner=fresh_key())  # o autor colou a chave e não regravou o arquivo
    with pytest.raises(WalletError, match="--write-addresses"):
        Wallet.from_env_file(chain_id=HOODI, addresses_file=target)


def test_public_wallet_cannot_sign_and_rejects_bad_files(tmp_path, hoodi_wallet):
    public = hoodi_wallet.public()
    assert not public.can_sign and public.chain_id is None
    with pytest.raises(WalletError, match="nada é assinado"):
        public.sign(public.owner, to=CONTRACT, data=CALL)
    bad = tmp_path / "ruim.json"
    for document in ({}, {"accounts": [{"role": "operadora 1", "address": "0x" + "11" * 20}]},
                     {"accounts": [{"role": "dono/implantador", "address": "0x12"},
                                   {"role": "operadora 1", "address": "0x" + "11" * 20}]},
                     {"accounts": [{"role": "dono/implantador", "index": 0, "address": "0x" + "22" * 20},
                                   {"role": "operadora 2", "address": "0x" + "11" * 20}]},
                     {"accounts": [{"role": "chefe", "address": "0x" + "11" * 20}]}):
        bad.write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(WalletError):
            PublicWallet.from_addresses_file(bad)
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(WalletError):
        PublicWallet.from_addresses_file(bad)
    with pytest.raises(WalletError, match="não encontrado"):
        PublicWallet.from_addresses_file(tmp_path / "nada.json")


# ---------------------------------------------------------------------------- sonda de mainnet
@pytest.fixture()
def probe():
    """Fábrica de guardas de sonda contra servidores falsos, com relógio falso."""
    clock = FakeClock()
    made: list[RpcGuard] = []

    def make(urls, chain_id: int = 1):
        guards = W.read_only_guards(urls, chain_id, sleep=clock.sleep, clock=clock.time, request_timeout_s=3.0)
        made.extend(guards)
        return guards

    yield make
    for guard in made:
        guard.close()


ADDRESSES = ["0x" + "1a" * 20, "0x" + "2b" * 20, "0x" + "3c" * 20]


def test_mainnet_usage_three_states(probe):
    with FakeRpc(1, operator="A") as first, FakeRpc(1, operator="B") as second:
        first.set_account(ADDRESSES[1], balance=1)
        second.set_account(ADDRESSES[2], nonce=3)  # só o segundo vê: basta um para "com_uso"
        usage = W.mainnet_usage(ADDRESSES, probe([first.url, second.url]))
    assert list(usage) == [to_checksum_address(a) for a in ADDRESSES]
    assert list(usage.values()) == ["sem_uso", "com_uso", "com_uso"]
    down_a, down_b = FakeRpc(1, operator="A"), FakeRpc(1, operator="B")  # nunca ligados
    assert set(W.mainnet_usage(ADDRESSES, probe([down_a.url, down_b.url])).values()) == {"desconhecido"}


def test_mainnet_usage_first_down_second_up_is_known(probe):
    down = FakeRpc(1, operator="A")
    with FakeRpc(1, operator="B") as up:
        up.set_account(ADDRESSES[0], balance=10**18)
        details = W.probe_accounts(ADDRESSES, probe([down.url, up.url]))
        assert up.count("eth_getBalance") == 3
    first = details[next(iter(details))]
    assert first["state"] == "com_uso" and first["balance_wei"] == 10**18
    assert first["answered"] == ["sonda2"] and first["failed"] == ["sonda1"]
    assert all(entry["state"] in ("sem_uso", "com_uso") for entry in details.values())
    assert "127.0.0.1" not in json.dumps(details)  # só nomes e classes de erro, nunca a URL


def test_mainnet_usage_wrong_chain_counts_as_failure(probe):
    with FakeRpc(560048, operator="A") as liar, FakeRpc(1, operator="B") as honest:
        usage = W.mainnet_usage(ADDRESSES, probe([liar.url, honest.url]))
        assert set(usage.values()) == {"sem_uso"}
        assert liar.count("eth_getBalance") == 0  # o chain ID errado barra antes da consulta
    with FakeRpc(560048, operator="A") as liar:
        down = FakeRpc(1, operator="B")
        assert set(W.mainnet_usage(ADDRESSES, probe([liar.url, down.url])).values()) == {"desconhecido"}


def test_mainnet_usage_requires_read_only_mainnet_guards(probe):
    with FakeRpc(560048, operator="A") as hoodi:
        with pytest.raises(SafetyRefusal, match="chain ID 1"):
            W.mainnet_usage(ADDRESSES, probe([hoodi.url], chain_id=560048))
        sender = RpcGuard([Endpoint("x", "send", "A", hoodi.url)], 560048, allow_send=True)
        try:
            with pytest.raises(SafetyRefusal, match="sem envio"):
                W.probe_accounts(ADDRESSES, [sender])
        finally:
            sender.close()
    with pytest.raises(SafetyRefusal):
        W.mainnet_usage(ADDRESSES, [])
    with pytest.raises(ValueError, match="distintos"):
        W.read_only_guards(["https://a.exemplo.org", "https://a.exemplo.org/"], 1)


def test_assert_mainnet_usage_allowed():
    W.assert_mainnet_usage_allowed({"a": "sem_uso"})
    with pytest.raises(W.MainnetUsageRefusal) as caught:
        W.assert_mainnet_usage_allowed({"a": "com_uso", "b": "sem_uso"})
    assert caught.value.exit_code == 3
    W.assert_mainnet_usage_allowed({"a": "com_uso"}, allow_history=True)
    with pytest.raises(W.MainnetUsageRefusal):
        W.assert_mainnet_usage_allowed({"a": "desconhecido"}, allow_history=True)
    W.assert_mainnet_usage_allowed({"a": "desconhecido"}, allow_unknown=True)


# ---------------------------------------------------------------------------- casca do script
@pytest.fixture()
def script():
    spec = importlib.util.spec_from_file_location("testnet_owner_key_sob_teste", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def run_script(module, monkeypatch, capsys, args, stdin: str = ""):
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    code = module.main(args)
    return code, capsys.readouterr().out


def test_script_check_codes_without_network(script, monkeypatch, capsys, env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic)
    assert run_script(script, monkeypatch, capsys, ["--check"])[0] == 1
    write_env(env_file, mnemonic=mnemonic, owner="gato sapato chapeu")
    code, out = run_script(script, monkeypatch, capsys, ["--check"])
    assert code == 2 and "sapato" not in out and "18 caracteres, 3 palavra(s)" in out
    write_env(env_file, mnemonic=mnemonic, owner=HARDHAT_KEY0)
    code, out = run_script(script, monkeypatch, capsys, ["--check"])
    assert code == 2 and "RECUSADA" in out and HARDHAT_KEY0[2:] not in out
    write_env(env_file, mnemonic=mnemonic, owner="0x" + "f" * 64)
    assert run_script(script, monkeypatch, capsys, ["--check"])[0] == 2
    write_env(env_file, mnemonic=mnemonic, mode=0o644)
    code, out = run_script(script, monkeypatch, capsys, ["--check"])
    assert code == 2 and "600" in out
    env_file.unlink()
    with pytest.raises(SystemExit) as caught:
        run_script(script, monkeypatch, capsys, ["--check"])
    assert "não encontrado" in str(caught.value.code)


def test_script_refuses_exported_secret(script, monkeypatch, capsys, env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic)
    monkeypatch.setenv(W.OWNER_KEY_VAR, "valor-canario-456")
    code, out = run_script(script, monkeypatch, capsys, ["--check"])
    assert code == 2 and W.OWNER_KEY_VAR in out and "valor-canario-456" not in out


def test_script_write_needs_stdin_flag_and_validates(script, monkeypatch, capsys, env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic)
    original = env_file.read_text(encoding="utf-8")
    key = fresh_key()
    code, out = run_script(script, monkeypatch, capsys, [], stdin=key + "\n")
    assert code == 2 and "--stdin" in out and env_file.read_text(encoding="utf-8") == original
    code, out = run_script(script, monkeypatch, capsys, ["--stdin"], stdin="gato sapato chapeu\n")
    assert code == 2 and "sapato" not in out and "18 caracteres, 3 palavra(s)" in out
    assert env_file.read_text(encoding="utf-8") == original
    code, out = run_script(script, monkeypatch, capsys, ["--stdin"], stdin=HARDHAT_KEY0 + "\n")
    assert code == 2 and env_file.read_text(encoding="utf-8") == original
    code, out = run_script(script, monkeypatch, capsys, ["--stdin"], stdin="\n")
    assert code == 1 and env_file.read_text(encoding="utf-8") == original


def test_script_write_check_and_clear_against_fake_networks(script, monkeypatch, capsys, env_file, mnemonic):
    write_env(env_file, mnemonic=mnemonic)
    key = fresh_key()
    owner = Account.from_key(key).address
    clock = FakeClock()
    monkeypatch.setattr(script, "GUARD_OPTIONS", {"attempts": 2, "sleep": clock.sleep, "clock": clock.time})
    with FakeRpc(SEPOLIA, operator="S") as sep, FakeRpc(HOODI, operator="H") as hoodi, \
            FakeRpc(1, operator="M1") as m1, FakeRpc(1, operator="M2") as m2:
        sep.set_account(owner, balance=5 * 10**16)
        monkeypatch.setattr(script, "NETWORKS", (
            ("Sepolia (teste)", SEPOLIA, (sep.url,)),
            ("Hoodi (teste)", HOODI, (hoodi.url,)),
            ("Ethereum mainnet", 1, (m1.url, m2.url)),
        ))
        code, out = run_script(script, monkeypatch, capsys, ["--stdin", "--yes"], stdin=key + "\n")
        assert code == 0, out
        assert owner in out and "0.050000 ETH" in out and key[2:] not in out.lower()
        assert W.read_env_value(env_file, W.OWNER_KEY_VAR) == "0x" + key[2:].lower()
        assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
        assert Wallet.from_env_file(chain_id=HOODI).owner == owner

        m2.set_account(owner, nonce=1)  # uso em mainnet visto por um dos dois operadores
        code, out = run_script(script, monkeypatch, capsys, ["--check"])
        assert code == 3 and "ATENÇÃO" in out

        m1.stop()
        m2.stop()
        code, out = run_script(script, monkeypatch, capsys, ["--check"])
        assert code == 0 and "DESCONHECIDO" in out

        write_env(env_file, mnemonic=mnemonic, owner=derived_key(mnemonic, 0))
        code, out = run_script(script, monkeypatch, capsys, ["--check"])
        assert "i=0 da própria carteira" in out

    code, out = run_script(script, monkeypatch, capsys, ["--clear"])
    assert code == 0 and W.read_env_value(env_file, W.OWNER_KEY_VAR) == ""
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert run_script(script, monkeypatch, capsys, ["--check"])[0] == 1


def test_script_runs_standalone_with_synthetic_file(env_file, mnemonic):
    """O script como processo próprio (caminho sem rede): campo vazio sai com 1."""
    write_env(env_file, mnemonic=mnemonic)
    environment = {key: value for key, value in os.environ.items() if key not in W.SECRET_ENV_NAMES}
    environment[W.ENV_FILE_VAR] = str(env_file)
    done = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, timeout=60,
                          env=environment, stdin=subprocess.DEVNULL, check=False)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "VAZIO" in done.stdout and mnemonic not in done.stdout + done.stderr
