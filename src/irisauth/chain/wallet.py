"""Carteira da etapa em testnet: segredos, resolução da dona, política de assinatura e sonda de mainnet.

Este módulo é o ÚNICO lugar do projeto que toca chave privada ou mnemônico. Ele concentra:

- **leitura de ``secrets/testnet.env``** direto para a memória: permissão diferente de 600 é
  recusa; linha ``export NOME=valor`` é recusa (citando só o nome); nome repetido é recusa;
  o caminho é resolvido na chamada (``IRISAUTH_TESTNET_ENV_FILE``, quando definida,
  prevalece), nunca na importação. Segredo exportado no ambiente é recusa
  (``refuse_exported_secrets``). Sob pytest, nenhum arquivo dentro de ``<raiz>/secrets/`` é
  aberto;
- **resolução dos assinantes em um único ponto** (``Wallet.from_env_file``): a dona é a chave de
  ``IRISAUTH_TESTNET_OWNER_PRIVATE_KEY`` se o campo estiver preenchido, senão a conta i=0 do
  mnemônico; operadoras e titulares vêm sempre do mnemônico. Campo preenchido e inválido é
  recusa, nunca queda silenciosa para a i=0. Com ``expected_owner`` (a dona do registro de
  implantação) a carteira devolve a conta que tem esse endereço, ou recusa;
- **política de assinatura** (``SigningPolicy`` e ``Wallet.sign``): só transação tipo 2 com
  ``chainId`` explícito, para a rede da campanha, para o contrato, para a implantação ou para
  conta da própria carteira, com tetos de gás, de taxa e de valor (travas A1, A4, A7, A8, A10);
- **sonda de mainnet** (``mainnet_usage``): saldo e número de transações das contas em
  mainnet, só leitura, por guardas de RPC sem envio, em três estados (trava A14);
- **sigilo**: nenhuma mensagem de exceção traz valor lido do arquivo; exceções da biblioteca
  são trocadas por ``WalletError`` sem contexto (a do eth-account põe as palavras do mnemônico
  na mensagem); ``repr``, ``str`` e ``pickle`` das contas e da carteira não mostram segredo;
  ``secret_check`` diz se um texto contém algum segredo carregado (trava B4).

A classe ``Wallet`` não expõe ``LocalAccount`` nem nenhum método de assinatura genérico
(``sign_message``, ``unsafe_sign_hash``, ``sign_typed_data``, ``sign_authorization``): a
biblioteca instalada assina transação legada sem ``chainId`` e autorização EIP-7702 com
``chainId`` 0, e o tipo 2 sem ``chainId`` no dicionário assume 0. ``Wallet.sign`` monta ela
mesma o dicionário da transação e o confere antes e depois de assinar.

Depende só da biblioteca padrão, do eth-account (e das bibliotecas que vêm com ele) e de
``irisauth.chain.networks``; ``irisauth.chain.rpcguard`` é importado só pela sonda de
mainnet. Não importa ``irisauth.config``.

Exemplo (nó local, contas públicas do Hardhat):
    from irisauth.chain.wallet import SigningPolicy, Wallet
    wallet = Wallet.for_local_dev()
    policy = SigningPolicy(chain_id=31337, contract=None, allow_deploy=False,
                           funding_recipients=frozenset(wallet.addresses), max_gas_limit=30_000,
                           max_fee_per_gas_wei=10**10, max_fee_per_tx_wei=10**15, max_value_wei=10**18)
    signed = wallet.sign(wallet.owner, to=wallet.operators[0], data="0x", value_wei=10**16, gas=21_000,
                         nonce=0, max_fee_per_gas_wei=2 * 10**9, max_priority_fee_per_gas_wei=10**9,
                         policy=policy)
"""
from __future__ import annotations

import json
import os
import re
import stat
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Final, Iterable, Literal, Mapping, Sequence
from urllib.parse import parse_qsl, urlsplit

from eth_account import Account
from eth_account.hdaccount import key_from_seed, seed_from_mnemonic
from eth_account.typed_transactions import TypedTransaction
from eth_utils import keccak, to_checksum_address
from hexbytes import HexBytes

from irisauth.chain.networks import (
    LOCAL_CHAIN_ID,
    TX_GAS_LIMIT_CAP,
    BudgetExceeded,
    FeeCapExceeded,
    SafetyRefusal,
    assert_chain_allowed,
    assert_endpoint_url,
    assert_within_hard_caps,
    redact_url,
)

if TYPE_CHECKING:  # só para as anotações; a sonda importa o guarda na hora do uso
    from irisauth.chain.rpcguard import RpcGuard

__all__ = [
    "ENV_FILE_VAR",
    "MNEMONIC_VAR",
    "OWNER_KEY_VAR",
    "RPC_URL_VAR",
    "SECRET_ENV_NAMES",
    "HARDHAT_MNEMONIC",
    "DERIVATION",
    "DEFAULT_OWNER_INDEX",
    "DEFAULT_OPERATOR_INDICES",
    "DEFAULT_HOLDER_INDICES",
    "ETHEREUM_MAINNET_CHAIN_ID",
    "STAMP_MAX_DATA_BYTES",
    "MIN_TX_GAS",
    "WalletError",
    "SigningRefused",
    "MainnetUsageRefusal",
    "SigningPolicy",
    "SignedTx",
    "Wallet",
    "PublicWallet",
    "address_from_key",
    "assert_mainnet_usage_allowed",
    "assert_no_dev_accounts",
    "assert_type2_transaction",
    "describe_shape",
    "experiment_index",
    "hardhat_dev_addresses",
    "is_dev_address",
    "mainnet_usage",
    "normalize_owner_key",
    "probe_accounts",
    "read_env_value",
    "read_only_guards",
    "refuse_exported_secrets",
    "repo_root",
    "resolve_env_path",
    "update_env_value",
    "write_addresses_file",
]

# ---------------------------------------------------------------------------- constantes
#: Única variável de ambiente aceita: caminho de outro arquivo de segredos (testes, ensaio).
ENV_FILE_VAR: Final[str] = "IRISAUTH_TESTNET_ENV_FILE"
MNEMONIC_VAR: Final[str] = "IRISAUTH_TESTNET_MNEMONIC"
OWNER_KEY_VAR: Final[str] = "IRISAUTH_TESTNET_OWNER_PRIVATE_KEY"
RPC_URL_VAR: Final[str] = "IRISAUTH_TESTNET_RPC_URL"
#: Nomes que só podem existir dentro de ``secrets/testnet.env``, nunca no ambiente.
SECRET_ENV_NAMES: Final[tuple[str, ...]] = (MNEMONIC_VAR, OWNER_KEY_VAR, RPC_URL_VAR)

#: Mnemônico público de desenvolvimento do Hardhat e do Anvil (só para o nó local).
HARDHAT_MNEMONIC: Final[str] = "test test test test test test test test test test test junk"
#: Caminho BIP-44 das contas (o mesmo de ``configs/testnet.yaml``).
DERIVATION: Final[str] = "m/44'/60'/0'/0/{index}"
DEFAULT_OWNER_INDEX: Final[int] = 0
DEFAULT_OPERATOR_INDICES: Final[tuple[int, ...]] = (1, 2, 3, 4)
DEFAULT_HOLDER_INDICES: Final[tuple[int, ...]] = (5, 6, 7)

ETHEREUM_MAINNET_CHAIN_ID: Final[int] = 1
#: Dados aceitos na autotransferência de valor zero (carimbo do protocolo).
STAMP_MAX_DATA_BYTES: Final[int] = 32
#: Gás intrínseco de uma transação: menos que isso nunca é incluído.
MIN_TX_GAS: Final[int] = 21_000

#: As 20 contas do mnemônico público do Hardhat/Anvil (m/44'/60'/0'/0/0 a 19). Robôs esvaziam
#: essas contas em redes públicas: nenhuma delas assina fora do nó local. O teste da carteira
#: confere a lista derivando o mnemônico.
_HARDHAT_DEV_ADDRESSES: Final[frozenset[str]] = frozenset(
    {
        "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266",
        "0x70997970C51812dc3A010C7d01b50e0d17dc79C8",
        "0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC",
        "0x90F79bf6EB2c4f870365E785982E1f101E93b906",
        "0x15d34AAf54267DB7D7c367839AAf71A00a2C6A65",
        "0x9965507D1a55bcC2695C58ba16FB37d819B0A4dc",
        "0x976EA74026E726554dB657fA54763abd0C3a0aa9",
        "0x14dC79964da2C08b23698B3D3cc7Ca32193d9955",
        "0x23618e81E3f5cdF7f54C3d65f7FBc0aBf5B21E8f",
        "0xa0Ee7A142d267C1f36714E4a8F75612F20a79720",
        "0xBcd4042DE499D14e55001CcbB24a551F3b954096",
        "0x71bE63f3384f5fb98995898A86B02Fb2426c5788",
        "0xFABB0ac9d68B0B445fB7357272Ff202C5651694a",
        "0x1CBd3b2770909D4e10f157cABC84C7264073C9Ec",
        "0xdF3e18d64BC6A983f673Ab319CCaE4f1a57C7097",
        "0xcd3B766CCDd6AE721141F452C550Ca635964ce71",
        "0x2546BcD3c84621e976D8185a91A922aE77ECEc30",
        "0xbDA5747bFD65F08deb54cb465eB87D40e51B197E",
        "0xdD2FD4581271e230360230F9337D5c0430Bf44C0",
        "0x8626f6940E2eb28930eFb4CeF49B2d1F2C9C1199",
    }
)

_MNEMONIC_LENGTHS: Final[frozenset[int]] = frozenset({12, 15, 18, 21, 24})
_WORD_RE: Final = re.compile(r"[a-z]+")
_HEX64_RE: Final = re.compile(r"[0-9a-fA-F]{64}")
_NAME_RE: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGN_RE: Final = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_EXPORT_RE: Final = re.compile(r"^export\s+([A-Za-z_][A-Za-z0-9_]*)\s*=")
_HEX_DATA_RE: Final = re.compile(r"0x(?:[0-9a-fA-F]{2})*")
_ADDRESS_RE: Final = re.compile(r"0x[0-9a-fA-F]{40}")

#: Campos do dicionário de transação tipo 2 que ``Wallet.sign`` monta (``to`` só fora da implantação).
_TYPE2_FIELDS: Final[frozenset[str]] = frozenset(
    {"type", "chainId", "nonce", "maxPriorityFeePerGas", "maxFeePerGas", "gas", "to", "value", "data", "accessList"}
)
_TYPE2_REQUIRED: Final[frozenset[str]] = _TYPE2_FIELDS - {"to"}
#: Campos que mudariam o tipo ou o alcance da transação: recusados com nome próprio.
_FORBIDDEN_FIELDS: Final[tuple[str, ...]] = (
    "gasPrice", "authorizationList", "blobVersionedHashes", "maxFeePerBlobGas", "blobs",
)
#: Tamanho mínimo de um trecho de URL tratado como segredo (chave de acesso de provedor).
_URL_SECRET_MIN: Final[int] = 16

OwnerSource = Literal["private_key", "mnemonic", "hardhat_dev"]
UsageState = Literal["sem_uso", "com_uso", "desconhecido"]


# ---------------------------------------------------------------------------- erros
class WalletError(RuntimeError):
    """Erro ou recusa da carteira. A mensagem NUNCA contém valor lido do arquivo de segredos.

    Código de saída 2 na linha de comando: em todos os casos nada é assinado nem enviado.
    """

    exit_code: ClassVar[int] = 2


class SigningRefused(SafetyRefusal):
    """A transação pedida viola a política de assinatura: nada é assinado (código de saída 2)."""


class MainnetUsageRefusal(SafetyRefusal):
    """Conta com uso em mainnet (ou uso desconhecido) sem a flag explícita (código de saída 3)."""

    exit_code: ClassVar[int] = 3


# ---------------------------------------------------------------------------- caminhos
def repo_root() -> Path:
    """Raiz do repositório: ``IRISAUTH_ROOT`` se definida, senão a pasta acima de ``src/``.

    Resolvida a cada chamada: a cópia congelada do código não contém ``secrets/`` e é
    lançada com ``IRISAUTH_ROOT`` apontando para o repositório.
    """
    configured = os.environ.get("IRISAUTH_ROOT", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


def resolve_env_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Caminho do arquivo de segredos, resolvido NA CHAMADA (nunca na importação).

    Ordem: ``IRISAUTH_TESTNET_ENV_FILE`` (quando definida, prevalece: é assim que os testes e o
    ensaio apontam para um arquivo sintético), depois ``path``, depois
    ``<raiz>/secrets/testnet.env``.
    """
    override = os.environ.get(ENV_FILE_VAR, "").strip()
    if override:
        return Path(override).expanduser()
    if path is not None:
        return Path(path).expanduser()
    return repo_root() / "secrets" / "testnet.env"


def _under_pytest() -> bool:
    return "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ


def _secret_dirs() -> set[str]:
    dirs = {os.path.realpath(Path(__file__).resolve().parents[3] / "secrets")}
    configured = os.environ.get("IRISAUTH_ROOT", "").strip()
    if configured:
        dirs.add(os.path.realpath(Path(configured).expanduser() / "secrets"))
    return dirs


def _guard_path(path: Path) -> None:
    """Sob pytest, recusa qualquer arquivo dentro de ``<raiz>/secrets/`` ANTES de abri-lo (trava B9)."""
    if not _under_pytest():
        return
    target = os.path.realpath(path)
    for directory in _secret_dirs():
        try:
            inside = os.path.commonpath([target, directory]) == directory
        except ValueError:  # volumes diferentes no Windows; aqui, só por garantia
            inside = False
        if inside:
            raise WalletError(
                "sob pytest a carteira não abre arquivo dentro de secrets/: use um arquivo sintético "
                f"em pasta temporária ({ENV_FILE_VAR})"
            )


def _shown(path: Path) -> str:
    """Caminho para mensagens: relativo à raiz quando estiver dentro dela (sem nome de usuário)."""
    try:
        return str(Path(os.path.abspath(path)).relative_to(repo_root()))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------- arquivo de segredos
def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _read_text_checked(path: Path) -> str:
    """Lê o arquivo de segredos inteiro, conferindo antes a permissão 600 no próprio descritor."""
    _guard_path(path)
    if not path.exists():
        raise WalletError(f"arquivo de segredos não encontrado: {_shown(path)}")
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError as exc:
        raise WalletError(f"não foi possível abrir {_shown(path)} ({type(exc).__name__})") from None
    try:
        mode = stat.S_IMODE(os.fstat(fd).st_mode)
        if mode != 0o600:
            raise WalletError(
                f"permissão {mode:03o} em {_shown(path)}: o arquivo de segredos exige 600 "
                f"(corrija com: chmod 600 {_shown(path)})"
            )
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _parse_env(text: str, shown: str) -> tuple[list[str], dict[str, tuple[int, str]]]:
    """Linhas do arquivo e mapa ``nome -> (número da linha, valor)``; recusa ``export`` e nome repetido."""
    lines = text.splitlines()
    values: dict[str, tuple[int, str]] = {}
    for number, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        exported = _EXPORT_RE.match(stripped)
        if exported:
            raise WalletError(
                f"linha 'export {exported.group(1)}=…' em {shown}: tire o 'export' (com ele o valor vazaria "
                "para o ambiente a um 'source' de distância); o valor não é mostrado"
            )
        assigned = _ASSIGN_RE.match(stripped)
        if not assigned:
            continue
        name = assigned.group(1)
        if name in values:
            raise WalletError(f"{name} aparece mais de uma vez em {shown}: deixe uma linha só (o valor não é mostrado)")
        values[name] = (number, _unquote(assigned.group(2).strip()))
    return lines, values


def _read_env(path: Path) -> dict[str, str]:
    _, values = _parse_env(_read_text_checked(path), _shown(path))
    return {name: value for name, (_, value) in values.items()}


def read_env_value(path: str | os.PathLike[str], name: str) -> str | None:
    """Lê UMA chave do arquivo de segredos pelo nome; ``None`` se ela não estiver no arquivo.

    Aplica as travas de leitura (permissão 600, ``export`` recusado, nome repetido recusado e,
    sob pytest, nada dentro de ``secrets/``). O caminho é usado como dado: quem quer a regra de
    ``IRISAUTH_TESTNET_ENV_FILE`` passa ``resolve_env_path()``.
    """
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError("nome de variável inválido")
    return _read_env(Path(path)).get(name)


def update_env_value(path: str | os.PathLike[str], name: str, value: str) -> None:
    """Regrava UMA chave do arquivo de segredos de forma atômica, com permissão 600.

    As demais linhas ficam como estão; se a chave não existir, entra no fim. As travas de
    leitura valem antes de gravar.
    """
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError("nome de variável inválido")
    if not isinstance(value, str) or "\n" in value or "\r" in value:
        raise WalletError(f"valor de {name} inválido (quebra de linha); nada foi gravado")
    target = Path(path)
    lines, values = _parse_env(_read_text_checked(target), _shown(target))
    entry = f"{name}={value}"
    if name in values:
        lines[values[name][0]] = entry
    else:
        lines.append(entry)
    _atomic_write(target, "\n".join(lines) + "\n", mode=0o600)


def _atomic_write(target: Path, content: str, *, mode: int) -> None:
    _guard_path(target)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.chmod(target, mode)


def refuse_exported_secrets(environ: Mapping[str, str] | None = None) -> None:
    """Recusa (``WalletError``, código 2) se algum segredo estiver exportado no ambiente.

    ``IRISAUTH_TESTNET_MNEMONIC``, ``_OWNER_PRIVATE_KEY`` e ``_RPC_URL`` só existem dentro de
    ``secrets/testnet.env``. Limpar só o próprio processo deixaria a variável no terminal, de
    onde o treino e o nó Hardhat a herdariam; por isso a regra é recusar e dizer os NOMES.
    """
    env = os.environ if environ is None else environ
    names = [name for name in SECRET_ENV_NAMES if str(env.get(name, "")).strip()]
    if names:
        raise WalletError(
            "segredo exportado no ambiente: " + ", ".join(names)
            + ". Tire do terminal (unset " + " ".join(names) + ") e deixe só em secrets/testnet.env"
        )


# ---------------------------------------------------------------------------- formatos e contas
def normalize_owner_key(raw: str) -> str | None:
    """Chave em 64 hexadecimais minúsculos (sem ``0x``), ou ``None`` se o formato não for de chave privada."""
    if not isinstance(raw, str):
        return None
    compact = "".join(raw.split())
    key = compact[2:] if compact.lower().startswith("0x") else compact
    return key.lower() if _HEX64_RE.fullmatch(key) else None


def describe_shape(raw: str) -> str:
    """Formato de um valor sem revelar o conteúdo: ``"N caracteres, M palavra(s)"``."""
    text = raw if isinstance(raw, str) else ""
    return f"{len(text.strip())} caracteres, {len(text.split())} palavra(s)"


def hardhat_dev_addresses() -> frozenset[str]:
    """As 20 contas públicas do mnemônico de desenvolvimento do Hardhat/Anvil."""
    return _HARDHAT_DEV_ADDRESSES


def is_dev_address(address: str) -> bool:
    """Indica se o endereço é uma das 20 contas públicas do Hardhat/Anvil (qualquer caixa)."""
    try:
        return to_checksum_address(address) in _HARDHAT_DEV_ADDRESSES
    except (TypeError, ValueError):
        return False


def assert_no_dev_accounts(addresses: Iterable[str]) -> None:
    """Recusa (``WalletError``) se alguma conta for pública de desenvolvimento (rede pública, trava A14)."""
    found = [address for address in addresses if is_dev_address(address)]
    if found:
        raise WalletError(
            "conta(s) pública(s) de desenvolvimento do Hardhat/Anvil em rede pública: " + ", ".join(found)
            + ". Robôs esvaziam essas contas; use o mnemônico e a chave do experimento"
        )


def _key_address(key: bytes) -> str | None:
    failed = False
    address = None
    try:
        address = Account.from_key(key).address
    except Exception:  # noqa: BLE001 - a mensagem da biblioteca não é mostrada
        failed = True
    return None if failed else address


def address_from_key(key_hex: str) -> str | None:
    """Endereço público da chave (64 hexadecimais, com ou sem ``0x``); ``None`` se não for chave válida."""
    normalized = normalize_owner_key(key_hex)
    if normalized is None:
        return None
    return _key_address(bytes.fromhex(normalized))


def _check_mnemonic_shape(mnemonic: str) -> None:
    words = mnemonic.split(" ") if isinstance(mnemonic, str) else []
    if (
        not isinstance(mnemonic, str)
        or len(words) not in _MNEMONIC_LENGTHS
        or not all(_WORD_RE.fullmatch(word) for word in words)
    ):
        raise WalletError(
            f"{MNEMONIC_VAR} não é uma frase-semente BIP-39 válida ({describe_shape(mnemonic)}): esperadas 12 a 24 "
            "palavras em minúsculas, separadas por um espaço; o conteúdo não é mostrado"
        )


def _derive_keys(mnemonic: str, indices: Iterable[int]) -> dict[int, bytes]:
    """Chaves BIP-44 do mnemônico; qualquer falha vira ``WalletError`` SEM contexto nem palavras."""
    _check_mnemonic_shape(mnemonic)
    wanted = sorted(set(indices))
    keys: dict[int, bytes] = {}
    failed = False
    try:
        seed = seed_from_mnemonic(mnemonic, "")
        for index in wanted:
            keys[index] = bytes(key_from_seed(seed, DERIVATION.format(index=index)))
    except Exception:  # noqa: BLE001 - a mensagem do eth-account contém as palavras
        failed = True
        keys = {}
    if failed:  # levantada fora do except: a exceção original não fica nem como contexto
        raise WalletError(
            f"{MNEMONIC_VAR} não passou na conferência BIP-39 (palavra fora da lista ou soma de verificação "
            f"errada; {describe_shape(mnemonic)}); o conteúdo não é mostrado"
        )
    return keys


def experiment_index(mnemonic: str, address: str, count: int = 8) -> int | None:
    """Índice ``i`` (de 0 a ``count - 1``) da conta do mnemônico com esse endereço, ou ``None``."""
    try:
        wanted = to_checksum_address(address)
        keys = _derive_keys(mnemonic, range(count))
    except (WalletError, TypeError, ValueError):
        return None
    for index, key in keys.items():
        if _key_address(key) == wanted:
            return index
    return None


def _checksum(address: Any, label: str) -> str:
    if not isinstance(address, str) or not _ADDRESS_RE.fullmatch(address):
        raise SigningRefused(f"{label}: endereço inválido (esperado 0x seguido de 40 hexadecimais)")
    return to_checksum_address(address)


def _int(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SigningRefused(f"{label}: esperado inteiro, veio {type(value).__name__}")
    if value < minimum:
        raise SigningRefused(f"{label}: valor abaixo do mínimo ({minimum})")
    return value


def _indices(values: Sequence[int], label: str) -> tuple[int, ...]:
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 2**31 - 1:
            raise WalletError(f"{label}: índice de derivação inválido")
        out.append(value)
    return tuple(out)


def _role_labels(operators: Sequence[str], holders: Sequence[str], owner: str) -> dict[str, str]:
    labels = {owner: "dono/implantador"}
    for position, address in enumerate(operators, start=1):
        labels[address] = f"operadora {position}"
    for position, address in enumerate(holders, start=1):
        labels[address] = f"titular {position}"
    return labels


# ---------------------------------------------------------------------------- política e resultado
@dataclass(frozen=True)
class SigningPolicy:
    """O que uma carteira pode assinar em uma campanha (conferido em cada ``Wallet.sign``).

    Attributes:
        chain_id: única rede da campanha (da lista permitida; mainnet é recusada).
        contract: único destino de chamada de contrato (``None`` antes da implantação).
        allow_deploy: ``to`` ausente (criação de contrato) só com ``True``, e só pela dona.
        funding_recipients: contas da própria carteira que podem receber transferência.
        max_gas_limit: maior limite de gás por transação (até 2^24, EIP-7825).
        max_fee_per_gas_wei: maior ``maxFeePerGas`` (e nunca acima de ``HARD_CAPS``).
        max_fee_per_tx_wei: maior ``gás × maxFeePerGas`` de uma transação.
        max_value_wei: maior valor de uma transferência (0 em chamada de contrato, sempre).
    """

    chain_id: int
    contract: str | None
    allow_deploy: bool
    funding_recipients: frozenset[str]
    max_gas_limit: int
    max_fee_per_gas_wei: int
    max_fee_per_tx_wei: int
    max_value_wei: int

    def __post_init__(self) -> None:
        assert_chain_allowed(self.chain_id)
        if not isinstance(self.allow_deploy, bool):
            raise SigningRefused("allow_deploy deve ser booleano")
        contract = None if self.contract is None else _checksum(self.contract, "contrato da política")
        if isinstance(self.funding_recipients, (str, bytes)):
            raise SigningRefused("funding_recipients deve ser um conjunto de endereços")
        recipients = frozenset(_checksum(item, "destino de abastecimento") for item in self.funding_recipients)
        if contract is not None and contract in recipients:
            raise SigningRefused("o contrato não pode ser destino de transferência")
        gas = _int(self.max_gas_limit, "max_gas_limit", minimum=MIN_TX_GAS)
        if gas > TX_GAS_LIMIT_CAP:
            raise SigningRefused(f"max_gas_limit acima do limite por transação de {TX_GAS_LIMIT_CAP} (EIP-7825)")
        fee = _int(self.max_fee_per_gas_wei, "max_fee_per_gas_wei", minimum=1)
        per_tx = _int(self.max_fee_per_tx_wei, "max_fee_per_tx_wei", minimum=1)
        value = _int(self.max_value_wei, "max_value_wei")
        assert_within_hard_caps(self.chain_id, max_fee_per_gas_wei=fee, total_fee_wei=per_tx, funding_wei=value)
        object.__setattr__(self, "contract", contract)
        object.__setattr__(self, "funding_recipients", recipients)


@dataclass(frozen=True)
class SignedTx:
    """Transação tipo 2 assinada (o bruto não aparece em ``repr``: só vai ao disco pelo diário).

    Attributes:
        raw: bytes da transação assinada (``0x02 || rlp(...)``).
        tx_hash: ``keccak256(raw)`` em hexadecimal com ``0x``.
        sender: remetente (endereço com checksum, conferido pela recuperação da assinatura).
        nonce: nonce assinado.
        sign_ns: duração da assinatura em nanossegundos (``L_sign``).
        chain_id: chain ID assinado.
    """

    raw: bytes = field(repr=False)
    tx_hash: str
    sender: str
    nonce: int
    sign_ns: int
    chain_id: int = 0


def assert_type2_transaction(tx: Mapping[str, Any], *, chain_id: int) -> None:
    """Confere o dicionário de transação ANTES de assinar: só tipo 2, com ``chainId`` explícito.

    Recusa (``SigningRefused``): ``gasPrice``, ``authorizationList``, ``blobVersionedHashes`` e
    qualquer campo fora dos dez do tipo 2; ``type`` diferente de 2; ``chainId`` ausente ou
    diferente de ``chain_id``; lista de acesso não vazia. É a guarda contra a biblioteca, que
    assume ``chainId`` 0 no tipo 2 sem o campo e assina legada sem ``chainId``.
    """
    if not isinstance(tx, Mapping):
        raise SigningRefused("transação deve ser um dicionário")
    keys = set(tx)
    for name in _FORBIDDEN_FIELDS:
        if name in keys:
            raise SigningRefused(f"campo {name} recusado: só transação tipo 2 (EIP-1559) é assinada")
    extra = sorted(keys - _TYPE2_FIELDS)
    if extra:
        raise SigningRefused(f"campo(s) fora do tipo 2 recusado(s): {', '.join(extra)[:120]}")
    missing = sorted(_TYPE2_REQUIRED - keys)
    if missing:
        raise SigningRefused(f"campo(s) obrigatório(s) ausente(s): {', '.join(missing)}")
    if isinstance(tx["type"], bool) or tx["type"] != 2:
        raise SigningRefused("só transação tipo 2 (EIP-1559) é assinada")
    signed_chain = tx["chainId"]
    if isinstance(signed_chain, bool) or not isinstance(signed_chain, int):
        raise SigningRefused("chainId da transação deve ser inteiro explícito")
    assert_chain_allowed(signed_chain, expected=chain_id)
    if list(tx["accessList"]) != []:
        raise SigningRefused("lista de acesso não vazia recusada")


# ---------------------------------------------------------------------------- contas
class _Signer:
    """Uma conta com chave: ``repr`` neutro e serialização proibida (``PrivateKey.__repr__`` mostra a chave)."""

    __slots__ = ("_key", "address", "source", "index")

    def __init__(self, key: bytes, address: str, source: str, index: int | None) -> None:
        self._key = key
        self.address = address
        self.source = source
        self.index = index

    def __repr__(self) -> str:
        return f"<conta {self.address} ({self.source})>"

    __str__ = __repr__

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise TypeError("conta da carteira não pode ser serializada nem copiada")

    def __reduce__(self) -> Any:
        raise TypeError("conta da carteira não pode ser serializada nem copiada")

    def __copy__(self) -> Any:
        raise TypeError("conta da carteira não pode ser serializada nem copiada")

    def __deepcopy__(self, memo: Any) -> Any:
        raise TypeError("conta da carteira não pode ser serializada nem copiada")


def _url_secret_parts(url: str) -> set[str]:
    parts = urlsplit(url)
    found = {url}
    if parts.username:
        found.add(parts.username)
    if parts.password:
        found.add(parts.password)
    host = parts.hostname or ""
    first_label = host.split(".", 1)[0]
    if len(first_label) >= _URL_SECRET_MIN:
        found.add(first_label)
    for segment in parts.path.split("/"):
        if len(segment) >= _URL_SECRET_MIN:
            found.add(segment)
    for _, value in parse_qsl(parts.query, keep_blank_values=True):
        if len(value) >= _URL_SECRET_MIN:
            found.add(value)
    if len(parts.fragment) >= _URL_SECRET_MIN:
        found.add(parts.fragment)
    return found


def _normalize_words(text: str) -> str:
    return " " + " ".join(re.findall(r"[a-z]+", text.lower())) + " "


#: Sequências de escape do JSON (\n, \t, \r, \b, \f, \/, \", \\ e \uXXXX). O diário, a evidência
#: bruta e ``rpc.jsonl`` passam a ``secret_check`` o texto JÁ serializado; sem desfazer o escape, o
#: \n do JSON cola a letra ``n`` na palavra seguinte do mnemônico.
_JSON_ESCAPE_RE: Final = re.compile(r'\\(?:u[0-9a-fA-F]{4}|[ntrbf/"\\])')
_JSON_SIMPLE_ESCAPES: Final[Mapping[str, str]] = {
    "n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "/": "/", '"': '"', "\\": "\\",
}


def _json_unescaped(match: "re.Match[str]") -> str:
    code = match.group(0)[1:]
    if code[0] == "u":
        return chr(int(code[1:], 16))
    return _JSON_SIMPLE_ESCAPES[code]


def _text_variants(text: str) -> list[str]:
    """O texto e, se houver barra invertida, as leituras sem escape de JSON (trava B4).

    Duas leituras extras: escapes trocados por espaço (separador de palavras do mnemônico) e escapes
    decodificados (``\\/`` volta a ``/`` na URL, ``\\u0061`` volta a ``a``). Conferir as três é barato e
    cobre texto cru e texto serializado pelo mesmo caminho.
    """
    if "\\" not in text:
        return [text]
    return [text, _JSON_ESCAPE_RE.sub(" ", text), _JSON_ESCAPE_RE.sub(_json_unescaped, text)]


class Wallet:
    """Carteira que assina: dona, operadoras e titulares, com a política conferida em cada assinatura.

    Construção só por ``from_env_file`` (redes públicas, segredos do experimento) ou
    ``for_local_dev`` (nó local, contas públicas do Hardhat). A carteira de segredos não assina
    para 31337, e a de desenvolvimento só assina para 31337 (trava A4).

    Attributes:
        chain_id: única rede para a qual a carteira assina.
        owner: endereço da dona efetiva.
        operators, holders: endereços das operadoras e dos titulares, na ordem dos índices.
        addresses: ``[owner, *operators, *holders]``.
        owner_source: ``"private_key"`` (campo da chave preenchido, ou ``owner_key`` local),
            ``"mnemonic"`` (i=0 do mnemônico) ou ``"hardhat_dev"`` (conta pública do nó local).
    """

    __slots__ = ("_chain_id", "_signers", "_owner", "_operators", "_holders", "_owner_source",
                 "_indices", "_secrets", "_mnemonic_norm", "_rpc_url", "_url_parts")

    can_sign: ClassVar[bool] = True

    def __init__(self, *_: Any, **__: Any) -> None:  # noqa: D401 - construção só pelos métodos de classe
        raise TypeError("use Wallet.from_env_file(...) ou Wallet.for_local_dev(...)")

    @classmethod
    def _build(
        cls,
        *,
        chain_id: int,
        owner: _Signer,
        operators: Sequence[_Signer],
        holders: Sequence[_Signer],
        mnemonic: str,
        rpc_url: str | None,
    ) -> "Wallet":
        signers = [owner, *operators, *holders]
        addresses = [item.address for item in signers]
        if len(set(addresses)) != len(addresses):
            raise WalletError("a dona, as operadoras e os titulares têm de ser contas distintas")
        self = object.__new__(cls)
        self._chain_id = chain_id
        self._signers = {item.address: item for item in signers}
        self._owner = owner.address
        self._operators = tuple(item.address for item in operators)
        self._holders = tuple(item.address for item in holders)
        self._owner_source = owner.source
        self._indices = {item.address: item.index for item in signers}
        secrets: set[str] = set()
        for item in signers:
            secrets.add(item._key.hex())
        self._secrets = frozenset(secrets)
        self._mnemonic_norm = _normalize_words(mnemonic)
        self._rpc_url = rpc_url
        self._url_parts = None if rpc_url is None else frozenset(part.lower() for part in _url_secret_parts(rpc_url))
        return self

    # ------------------------------------------------------------------ construção
    @classmethod
    def from_env_file(
        cls,
        path: str | os.PathLike[str] | None = None,
        *,
        chain_id: int,
        owner_index: int = DEFAULT_OWNER_INDEX,
        operator_indices: Sequence[int] = DEFAULT_OPERATOR_INDICES,
        holder_indices: Sequence[int] = DEFAULT_HOLDER_INDICES,
        expected_owner: str | None = None,
        addresses_file: str | os.PathLike[str] | None = None,
    ) -> "Wallet":
        """Carteira do experimento a partir de ``secrets/testnet.env`` (único ponto de resolução da dona).

        Args:
            path: arquivo de segredos; ``IRISAUTH_TESTNET_ENV_FILE``, quando definida, prevalece
                (``resolve_env_path``).
            chain_id: rede da campanha: Hoodi ou Sepolia (31337 e mainnet são recusados).
            owner_index: índice da dona no mnemônico, quando o campo da chave estiver vazio.
            operator_indices, holder_indices: índices das operadoras e dos titulares.
            expected_owner: dona do registro de implantação. Devolve a chave do campo se o
                endereço dela for o esperado, a i=``owner_index`` se for ela, e recusa nos
                demais casos (``owner`` é ``immutable`` no contrato).
            addresses_file: ``secrets/testnet_addresses.json``; se dado, os endereços derivados
                têm de ser os do arquivo (papel por papel).

        Raises:
            WalletError: arquivo ausente, permissão diferente de 600, linha ``export``, nome
                repetido, segredo exportado no ambiente, mnemônico ou chave inválidos (a
                mensagem diz só o formato), conta pública do Hardhat, dona diferente da
                esperada, endereços diferentes dos do arquivo.
            SafetyRefusal: chain ID fora da lista permitida.
        """
        refuse_exported_secrets()
        assert_chain_allowed(chain_id)
        if chain_id == LOCAL_CHAIN_ID:
            raise WalletError("a carteira de segredos não assina para o nó local (31337): use Wallet.for_local_dev")
        owner_i = _indices([owner_index], "owner_index")[0]
        operator_i = _indices(operator_indices, "operator_indices")
        holder_i = _indices(holder_indices, "holder_indices")
        all_indices = (owner_i, *operator_i, *holder_i)
        if not operator_i:
            raise WalletError("a carteira precisa de pelo menos uma operadora")
        if len(set(all_indices)) != len(all_indices):
            raise WalletError("índices de derivação repetidos entre dona, operadoras e titulares")

        env_path = resolve_env_path(path)
        values = _read_env(env_path)
        mnemonic = values.get(MNEMONIC_VAR, "").strip()
        if not mnemonic:
            raise WalletError(f"{MNEMONIC_VAR} vazio ou ausente em {_shown(env_path)}")
        keys = _derive_keys(mnemonic, all_indices)
        derived = {index: _Signer(key, _key_address(key) or "", "mnemonic", index) for index, key in keys.items()}
        if any(not item.address for item in derived.values()):
            raise WalletError(f"{MNEMONIC_VAR} gerou chave inválida; o conteúdo não é mostrado")

        raw_owner = values.get(OWNER_KEY_VAR, "")
        own_key: _Signer | None = None
        if raw_owner.strip():
            normalized = normalize_owner_key(raw_owner)
            if normalized is None:
                raise WalletError(
                    f"{OWNER_KEY_VAR} preenchido, mas o formato não é de chave privada ({describe_shape(raw_owner)}): "
                    "esperados 64 hexadecimais, com ou sem 0x; frase-semente não é aceita. Esvazie o campo para usar a "
                    "i=0 (scripts/testnet_owner_key.py --clear)"
                )
            key = bytes.fromhex(normalized)
            address = _key_address(key)
            if address is None:
                raise WalletError(f"{OWNER_KEY_VAR} não é chave privada válida (fora do intervalo da curva)")
            own_key = _Signer(key, address, "private_key", None)

        mnemonic_owner = derived[owner_i]
        owner = own_key if own_key is not None else mnemonic_owner
        if expected_owner is not None:
            wanted = _checksum(expected_owner, "expected_owner")
            if own_key is not None and own_key.address == wanted:
                owner = own_key
            elif mnemonic_owner.address == wanted:
                owner = mnemonic_owner
            else:
                available = [f"i={owner_i} {mnemonic_owner.address}"]
                if own_key is not None:
                    available.insert(0, f"chave de {OWNER_KEY_VAR} {own_key.address}")
                raise WalletError(
                    f"a dona esperada (registro de implantação) é {wanted}, e a carteira oferece "
                    + " e ".join(available)
                    + f": confira {OWNER_KEY_VAR} em secrets/testnet.env (cole a chave da dona do registro, ou "
                    "esvazie o campo se a dona é a i=0) ou o registro de implantação da rede"
                )

        assert_no_dev_accounts(
            [owner.address, *(derived[i].address for i in (*operator_i, *holder_i))]
            + ([own_key.address] if own_key is not None else [])
        )
        rpc_url = values.get(RPC_URL_VAR, "").strip() or None
        if rpc_url is not None:
            try:
                assert_endpoint_url(rpc_url)
            except SafetyRefusal as exc:
                raise WalletError(f"{RPC_URL_VAR}: {exc}") from None
        wallet = cls._build(
            chain_id=chain_id,
            owner=owner,
            operators=[derived[i] for i in operator_i],
            holders=[derived[i] for i in holder_i],
            mnemonic=mnemonic,
            rpc_url=rpc_url,
        )
        if own_key is not None:  # a chave do campo é segredo mesmo quando a dona efetiva é a i=0
            wallet._secrets = wallet._secrets | {own_key._key.hex()}
        if addresses_file is not None:
            listed = PublicWallet.from_addresses_file(addresses_file)
            mine = wallet.roles
            theirs = listed.roles
            if mine != theirs:
                differing = sorted({mine.get(a) or theirs.get(a) for a in set(mine) ^ set(theirs)} - {None})
                raise WalletError(
                    f"endereços da carteira diferentes dos de {_shown(Path(addresses_file))} (papéis: "
                    + ", ".join(differing)
                    + "): regrave o arquivo com 'wallet --read-secrets --write-addresses'"
                )
        return wallet

    @classmethod
    def for_local_dev(
        cls,
        *,
        operator_indices: Sequence[int] = DEFAULT_OPERATOR_INDICES,
        holder_indices: Sequence[int] = DEFAULT_HOLDER_INDICES,
        owner_key: str | None = None,
        owner_index: int = DEFAULT_OWNER_INDEX,
        chain_id: int = LOCAL_CHAIN_ID,
    ) -> "Wallet":
        """Carteira do nó local: contas públicas do Hardhat (mnemônico "test test ... junk"); só 31337.

        ``owner_key`` (sorteada no teste, nunca lida de arquivo) exercita o modo chave própria no
        nó local: ``owner_source`` vira ``"private_key"``. Nunca lê ``secrets/``.
        """
        if chain_id != LOCAL_CHAIN_ID:
            raise WalletError("a carteira de desenvolvimento só assina para o nó local (chain ID 31337)")
        owner_i = _indices([owner_index], "owner_index")[0]
        operator_i = _indices(operator_indices, "operator_indices")
        holder_i = _indices(holder_indices, "holder_indices")
        all_indices = (owner_i, *operator_i, *holder_i)
        if len(set(all_indices)) != len(all_indices):
            raise WalletError("índices de derivação repetidos entre dona, operadoras e titulares")
        keys = _derive_keys(HARDHAT_MNEMONIC, all_indices)
        derived = {index: _Signer(key, _key_address(key) or "", "hardhat_dev", index) for index, key in keys.items()}
        owner = derived[owner_i]
        if owner_key is not None:
            normalized = normalize_owner_key(owner_key)
            if normalized is None:
                raise WalletError(f"owner_key com formato que não é de chave privada ({describe_shape(owner_key)})")
            key = bytes.fromhex(normalized)
            address = _key_address(key)
            if address is None:
                raise WalletError("owner_key não é chave privada válida (fora do intervalo da curva)")
            owner = _Signer(key, address, "private_key", None)
        return cls._build(
            chain_id=LOCAL_CHAIN_ID,
            owner=owner,
            operators=[derived[i] for i in operator_i],
            holders=[derived[i] for i in holder_i],
            mnemonic=HARDHAT_MNEMONIC,
            rpc_url=None,
        )

    # ------------------------------------------------------------------ consulta
    @property
    def chain_id(self) -> int:
        return self._chain_id

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def operators(self) -> tuple[str, ...]:
        return self._operators

    @property
    def holders(self) -> tuple[str, ...]:
        return self._holders

    @property
    def addresses(self) -> list[str]:
        return [self._owner, *self._operators, *self._holders]

    @property
    def owner_source(self) -> OwnerSource:
        return self._owner_source  # type: ignore[return-value]

    @property
    def roles(self) -> dict[str, str]:
        """Mapa endereço -> papel (``"dono/implantador"``, ``"operadora 1"``, ``"titular 1"``...)."""
        return _role_labels(self._operators, self._holders, self._owner)

    def index_of(self, address: str) -> int | None:
        """Índice de derivação da conta (``None`` para a dona em modo chave própria)."""
        return self._indices.get(to_checksum_address(address))

    def has(self, address: str) -> bool:
        """Indica se o endereço é uma conta desta carteira."""
        try:
            return to_checksum_address(address) in self._signers
        except (TypeError, ValueError):
            return False

    def private_rpc_url(self) -> str | None:
        """URL de ``IRISAUTH_TESTNET_RPC_URL`` (segredo: só para montar um ``Endpoint``, que não a mostra)."""
        return self._rpc_url

    def public(self) -> "PublicWallet":
        """Os mesmos endereços e papéis, sem chave (para ensaio e para gravar o arquivo de endereços)."""
        return PublicWallet._from_parts(
            owner=self._owner, operators=self._operators, holders=self._holders,
            owner_source=self._owner_source, indices=dict(self._indices),
        )

    def describe(self) -> dict[str, Any]:
        """Descrição pública (só endereços, papéis e índices)."""
        return self.public().describe() | {"chainId": self._chain_id}

    def __repr__(self) -> str:
        return (
            f"Wallet(chain_id={self._chain_id}, owner={self._owner}, owner_source={self._owner_source}, "
            f"operators={len(self._operators)}, holders={len(self._holders)})"
        )

    __str__ = __repr__

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise TypeError("a carteira não pode ser serializada nem copiada")

    def __reduce__(self) -> Any:
        raise TypeError("a carteira não pode ser serializada nem copiada")

    def __copy__(self) -> Any:
        raise TypeError("a carteira não pode ser serializada nem copiada")

    def __deepcopy__(self, memo: Any) -> Any:
        raise TypeError("a carteira não pode ser serializada nem copiada")

    # ------------------------------------------------------------------ sigilo
    def secret_check(self, text: str) -> bool:
        """``True`` se o texto contém algum segredo carregado (trava B4 do diário e da evidência).

        Procura: as chaves de todas as contas (e a do campo da dona) em hexadecimal, com e sem
        ``0x`` e em qualquer caixa; o mnemônico com espaços, pontuação e caixa normalizados; a
        URL de ``IRISAUTH_TESTNET_RPC_URL`` e os trechos longos dela (credencial, caminho,
        consulta). Bytes são lidos como latin-1.

        O texto pode chegar serializado em JSON (diário, evidência bruta, ``rpc.jsonl``): as
        conferências valem também para as leituras sem escape (``\\n``, ``\\t``, ``\\r``, ``\\uXXXX``
        etc. trocados por espaço e decodificados), e um mnemônico separado por quebra de linha,
        tabulação ou ``\\r\\n`` é achado do mesmo jeito que separado por espaço.
        """
        if isinstance(text, (bytes, bytearray)):
            text = bytes(text).decode("latin-1")
        if not isinstance(text, str):
            text = str(text)
        for variant in _text_variants(text):
            lowered = variant.lower()
            if any(secret in lowered for secret in self._secrets):
                return True
            if self._mnemonic_norm.strip() and self._mnemonic_norm in _normalize_words(variant):
                return True
            if self._url_parts and any(part in lowered for part in self._url_parts):
                return True
        return False

    # ------------------------------------------------------------------ assinatura
    def sign(
        self,
        sender: str,
        *,
        to: str | None,
        data: str,
        value_wei: int,
        gas: int,
        nonce: int,
        max_fee_per_gas_wei: int,
        max_priority_fee_per_gas_wei: int,
        policy: SigningPolicy,
    ) -> SignedTx:
        """Assina UMA transação tipo 2 depois de conferir a política; confere o bruto depois.

        Recusa (``SigningRefused``, ``FeeCapExceeded`` ou ``BudgetExceeded``; nada é assinado):
        chain ID fora da lista, de mainnet ou diferente da política e da carteira; remetente
        fora da carteira; ``to`` fora de {contrato} ∪ ``funding_recipients`` ∪ contas da
        carteira, ou ausente sem ``allow_deploy`` (implantação só pela dona); valor diferente de
        zero fora de transferência a conta própria ou acima de ``max_value_wei``; dados em
        transferência (exceto até 32 bytes na autotransferência de valor zero, o carimbo do
        protocolo); gás abaixo de 21.000 ou acima do teto; taxa por gás, gorjeta e
        ``gás × taxa`` acima dos tetos da política e de ``HARD_CAPS``.
        """
        if not isinstance(policy, SigningPolicy):
            raise SigningRefused("política de assinatura ausente ou de tipo inválido")
        assert_chain_allowed(policy.chain_id)
        if policy.chain_id != self._chain_id:
            raise SigningRefused(
                f"a carteira assina só para o chain ID {self._chain_id}, e a política é do chain ID {policy.chain_id}"
            )
        source = _checksum(sender, "remetente")
        signer = self._signers.get(source)
        if signer is None:
            raise SigningRefused(f"remetente {source} não é conta desta carteira")

        if not isinstance(data, str) or not _HEX_DATA_RE.fullmatch(data):
            raise SigningRefused("dados da transação devem ser hexadecimal com 0x e comprimento par")
        payload = bytes.fromhex(data[2:])
        value = _int(value_wei, "value_wei")
        gas_limit = _int(gas, "gas", minimum=MIN_TX_GAS)
        tx_nonce = _int(nonce, "nonce")
        max_fee = _int(max_fee_per_gas_wei, "max_fee_per_gas_wei", minimum=1)
        tip = _int(max_priority_fee_per_gas_wei, "max_priority_fee_per_gas_wei")

        target: str | None
        if to is None:
            if not policy.allow_deploy:
                raise SigningRefused("transação sem destino (criação de contrato) fora da implantação")
            if source != self._owner:
                raise SigningRefused("a implantação só sai da dona")
            if value != 0:
                raise SigningRefused("implantação com valor recusada")
            if not payload:
                raise SigningRefused("implantação sem código")
            target = None
        else:
            target = _checksum(to, "destino")
            if policy.contract is not None and target == policy.contract:
                if value != 0:
                    raise SigningRefused("valor diferente de zero em chamada de contrato recusado")
                if len(payload) < 4:
                    raise SigningRefused("chamada de contrato sem seletor de função")
            elif target in policy.funding_recipients and target in self._signers:
                if payload and not (target == source and value == 0 and len(payload) <= STAMP_MAX_DATA_BYTES):
                    raise SigningRefused(
                        "dados em transferência recusados (só a autotransferência de valor zero leva até "
                        f"{STAMP_MAX_DATA_BYTES} bytes de carimbo)"
                    )
                if value > policy.max_value_wei:
                    raise BudgetExceeded(
                        f"transferência de {value} wei acima do teto de {policy.max_value_wei} wei da política"
                    )
            else:
                raise SigningRefused(
                    f"destino {target} recusado: só o contrato da campanha ou conta da própria carteira"
                )

        if gas_limit > policy.max_gas_limit or gas_limit > TX_GAS_LIMIT_CAP:
            raise SigningRefused(f"limite de gás {gas_limit} acima do teto de {min(policy.max_gas_limit, TX_GAS_LIMIT_CAP)}")
        if tip > max_fee:
            raise FeeCapExceeded("gorjeta acima de maxFeePerGas")
        if max_fee > policy.max_fee_per_gas_wei:
            raise FeeCapExceeded(
                f"maxFeePerGas de {max_fee} wei acima do teto de {policy.max_fee_per_gas_wei} wei da política"
            )
        worst = gas_limit * max_fee
        assert_within_hard_caps(policy.chain_id, max_fee_per_gas_wei=max_fee, total_fee_wei=worst, funding_wei=value)
        if worst > policy.max_fee_per_tx_wei:
            raise BudgetExceeded(
                f"taxa máxima da transação ({worst} wei) acima do teto de {policy.max_fee_per_tx_wei} wei por transação"
            )

        tx: dict[str, Any] = {
            "type": 2,
            "chainId": policy.chain_id,
            "nonce": tx_nonce,
            "maxPriorityFeePerGas": tip,
            "maxFeePerGas": max_fee,
            "gas": gas_limit,
            "value": value,
            "data": "0x" + payload.hex(),
            "accessList": [],
        }
        if target is not None:
            tx["to"] = target
        assert_type2_transaction(tx, chain_id=policy.chain_id)

        failed = False
        raw = b""
        started = time.perf_counter_ns()
        try:
            signed = Account.sign_transaction(tx, signer._key)
            raw = bytes(signed.raw_transaction)
        except Exception:  # noqa: BLE001 - a mensagem da biblioteca não é mostrada
            failed = True
        elapsed = time.perf_counter_ns() - started
        if failed:
            raise WalletError("falha ao assinar a transação (a mensagem da biblioteca não é mostrada)")
        self._check_signed(raw, tx, source)
        return SignedTx(
            raw=raw, tx_hash="0x" + keccak(raw).hex(), sender=source, nonce=tx_nonce,
            sign_ns=int(elapsed), chain_id=policy.chain_id,
        )

    @staticmethod
    def _check_signed(raw: bytes, tx: Mapping[str, Any], sender: str) -> None:
        """Decodifica o bruto e confere tipo, chain ID, campos e remetente recuperado."""
        if not raw or raw[0] != 0x02:
            raise SigningRefused("bruto assinado não é tipo 2: descartado")
        decoded: dict[str, Any] | None = None
        recovered = None
        try:
            decoded = dict(TypedTransaction.from_bytes(HexBytes(raw)).as_dict())
            recovered = Account.recover_transaction(raw)
        except Exception:  # noqa: BLE001
            decoded = None
        if decoded is None or recovered is None:
            raise SigningRefused("não foi possível decodificar o bruto assinado: descartado")
        if int(decoded.get("chainId", -1)) != tx["chainId"]:
            raise SigningRefused("o bruto assinado não traz o chain ID pedido: descartado")
        for name in ("nonce", "gas", "maxFeePerGas", "maxPriorityFeePerGas", "value"):
            if int(decoded.get(name, -1)) != tx[name]:
                raise SigningRefused(f"o bruto assinado diverge no campo {name}: descartado")
        if bytes(decoded.get("data") or b"") != bytes.fromhex(str(tx["data"])[2:]):
            raise SigningRefused("o bruto assinado diverge nos dados: descartado")
        signed_to = decoded.get("to") or b""
        signed_to = to_checksum_address(bytes(signed_to)) if len(bytes(signed_to)) == 20 else None
        if signed_to != tx.get("to"):
            raise SigningRefused("o bruto assinado diverge no destino: descartado")
        if to_checksum_address(recovered) != sender:
            raise SigningRefused("o remetente recuperado do bruto não é o pedido: descartado")


class PublicWallet:
    """Carteira de ensaio: só endereços e papéis. ``sign`` levanta ``WalletError``.

    É o que ``dry-run``, ``preflight`` e ``wallet`` usam sem ``--read-secrets``: os endereços vêm
    de ``secrets/testnet_addresses.json`` (só endereços públicos).
    """

    can_sign: ClassVar[bool] = False
    chain_id: ClassVar[None] = None

    def __init__(self, *_: Any, **__: Any) -> None:
        raise TypeError("use PublicWallet.from_addresses_file(...) ou Wallet.public()")

    @classmethod
    def _from_parts(
        cls,
        *,
        owner: str,
        operators: Sequence[str],
        holders: Sequence[str],
        owner_source: str,
        indices: Mapping[str, int | None],
    ) -> "PublicWallet":
        self = object.__new__(cls)
        self._owner = owner
        self._operators = tuple(operators)
        self._holders = tuple(holders)
        self._owner_source = owner_source
        self._indices = dict(indices)
        addresses = self.addresses
        if len(set(addresses)) != len(addresses):
            raise WalletError("endereços repetidos entre dona, operadoras e titulares")
        return self

    @classmethod
    def from_addresses_file(cls, path: str | os.PathLike[str]) -> "PublicWallet":
        """Lê ``secrets/testnet_addresses.json`` (formato ``{"derivation", "accounts": [...]}``).

        Cada conta tem ``index``, ``role`` (``"dono/implantador"``, ``"operadora N"`` ou
        ``"titular N"``) e ``address``; ``owner_source`` (raiz) diz o modo da dona e, ausente,
        vale ``"mnemonic"`` se a dona tiver índice.
        """
        target = Path(path)
        _guard_path(target)
        try:
            document = json.loads(target.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise WalletError(f"arquivo de endereços não encontrado: {_shown(target)}") from None
        except (OSError, ValueError) as exc:
            raise WalletError(f"arquivo de endereços ilegível: {_shown(target)} ({type(exc).__name__})") from None
        accounts = document.get("accounts") if isinstance(document, Mapping) else None
        if not isinstance(accounts, list):
            raise WalletError(f"arquivo de endereços sem a lista 'accounts': {_shown(target)}")
        owner: tuple[str, int | None] | None = None
        operators: dict[int, tuple[str, int | None]] = {}
        holders: dict[int, tuple[str, int | None]] = {}
        for entry in accounts:
            if not isinstance(entry, Mapping):
                raise WalletError("entrada inválida no arquivo de endereços")
            role = str(entry.get("role", "")).strip()
            index = entry.get("index")
            if index is not None and (isinstance(index, bool) or not isinstance(index, int) or index < 0):
                raise WalletError(f"índice inválido para o papel {role!r} no arquivo de endereços")
            try:
                address = _checksum(entry.get("address"), f"endereço do papel {role!r}")
            except SigningRefused as exc:
                raise WalletError(str(exc)) from None
            matched = re.fullmatch(r"(operadora|titular) (\d+)", role)
            if role.startswith("dono"):
                if owner is not None:
                    raise WalletError("arquivo de endereços com mais de uma dona")
                owner = (address, index)
            elif matched:
                bucket = operators if matched.group(1) == "operadora" else holders
                position = int(matched.group(2))
                if position in bucket:
                    raise WalletError(f"papel repetido no arquivo de endereços: {role}")
                bucket[position] = (address, index)
            else:
                raise WalletError(f"papel desconhecido no arquivo de endereços: {role[:40]!r}")
        if owner is None or not operators:
            raise WalletError("arquivo de endereços sem dona ou sem operadora")
        for bucket, label in ((operators, "operadora"), (holders, "titular")):
            if sorted(bucket) != list(range(1, len(bucket) + 1)):
                raise WalletError(f"numeração de '{label} N' com lacuna no arquivo de endereços")
        source = document.get("owner_source")
        if source is None:
            source = "mnemonic" if owner[1] is not None else "private_key"
        if source not in ("mnemonic", "private_key", "hardhat_dev"):
            raise WalletError("owner_source inválido no arquivo de endereços")
        ordered_ops = [operators[k] for k in sorted(operators)]
        ordered_holders = [holders[k] for k in sorted(holders)]
        indices = {owner[0]: owner[1], **{a: i for a, i in ordered_ops}, **{a: i for a, i in ordered_holders}}
        return cls._from_parts(
            owner=owner[0], operators=[a for a, _ in ordered_ops], holders=[a for a, _ in ordered_holders],
            owner_source=source, indices=indices,
        )

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def operators(self) -> tuple[str, ...]:
        return self._operators

    @property
    def holders(self) -> tuple[str, ...]:
        return self._holders

    @property
    def addresses(self) -> list[str]:
        return [self._owner, *self._operators, *self._holders]

    @property
    def owner_source(self) -> str:
        return self._owner_source

    @property
    def roles(self) -> dict[str, str]:
        return _role_labels(self._operators, self._holders, self._owner)

    def index_of(self, address: str) -> int | None:
        return self._indices.get(to_checksum_address(address))

    def has(self, address: str) -> bool:
        try:
            return to_checksum_address(address) in set(self.addresses)
        except (TypeError, ValueError):
            return False

    def describe(self) -> dict[str, Any]:
        """Documento do arquivo de endereços: derivação, modo da dona e contas (só dados públicos)."""
        roles = self.roles
        return {
            "derivation": DERIVATION.replace("{index}", "i"),
            "owner_source": self._owner_source,
            "accounts": [
                {"index": self._indices.get(address), "role": roles[address], "address": address}
                for address in self.addresses
            ],
        }

    def sign(self, *_: Any, **__: Any) -> SignedTx:
        raise WalletError("carteira pública (ensaio): só endereços; nada é assinado")

    def secret_check(self, text: str) -> bool:
        """A carteira pública não carrega segredo: nada a procurar."""
        return False

    def __repr__(self) -> str:
        return f"PublicWallet(owner={self._owner}, owner_source={self._owner_source}, contas={len(self.addresses)})"


# ---------------------------------------------------------------------------- arquivo de endereços
def _format_roles(document: Mapping[str, Any] | None) -> list[str]:
    if not document:
        return ["  (arquivo ausente)"]
    lines = []
    for entry in document.get("accounts", []):
        index = entry.get("index")
        where = f"i={index}" if index is not None else "chave própria"
        lines.append(f"  {str(entry.get('role', '?')):<18} {entry.get('address', '?')}  ({where})")
    if document.get("owner_source"):
        lines.append(f"  modo da dona: {document['owner_source']}")
    return lines or ["  (sem contas)"]


def write_addresses_file(
    wallet: Wallet,
    path: str | os.PathLike[str],
    *,
    confirm: Callable[[str], bool] | None = None,
) -> Path:
    """Grava ``secrets/testnet_addresses.json`` com os endereços EFETIVOS da carteira (só públicos).

    Monta o texto com o conteúdo de antes e o de depois (papéis e endereços) e o passa a
    ``confirm``; só grava se ``confirm(texto)`` devolver ``True``. ``confirm`` ausente ou falso:
    nada é gravado e a função levanta ``WalletError``. A gravação é atômica (permissão 644).
    """
    if not isinstance(wallet, Wallet):
        raise WalletError("write_addresses_file exige a carteira com segredos (endereços efetivos)")
    target = Path(path)
    _guard_path(target)
    document = wallet.public().describe()
    content = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    if wallet.secret_check(content):  # não deveria acontecer: o documento só tem endereços
        raise WalletError("o arquivo de endereços conteria segredo: nada foi gravado")
    before: Mapping[str, Any] | None = None
    if target.exists():
        try:
            before = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            before = {"accounts": [{"role": "(ilegível)", "address": "?"}]}
    text = "\n".join(
        [f"Arquivo de endereços: {_shown(target)}", "Antes:", *_format_roles(before), "Depois:", *_format_roles(document)]
    )
    if confirm is None or confirm(text) is not True:
        raise WalletError("gravação do arquivo de endereços não confirmada: nada foi gravado")
    target.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(target, content, mode=0o644)
    return target


# ---------------------------------------------------------------------------- sonda (só leitura)
def read_only_guards(
    urls: Sequence[str],
    chain_id: int,
    *,
    attempts: int = 3,
    requests_per_second: float = 4.0,
    request_timeout_s: float = 15.0,
    **guard_kwargs: Any,
) -> list["RpcGuard"]:
    """Um guarda de RPC só de leitura (``allow_send=False``) por URL, para a sonda de contas.

    ``chain_id`` é o que cada ponto tem de responder (1 na sonda de mainnet); ponto que
    responde outro chain ID conta como falha da sonda. URLs repetidas (mesmo host) são recusadas:
    a sonda quer operadores distintos.
    """
    from irisauth.chain.rpcguard import Endpoint, RpcGuard

    hosts = [redact_url(url) for url in urls]
    if len(set(hosts)) != len(hosts):
        raise ValueError("pontos repetidos na sonda: use operadores distintos")
    guards = []
    for position, url in enumerate(urls, start=1):
        host = urlsplit(url).hostname or f"ponto{position}"
        endpoint = Endpoint(f"sonda{position}", "send", host, url)
        guards.append(
            RpcGuard(
                [endpoint], chain_id, allow_send=False, attempts=attempts,
                requests_per_second=requests_per_second, request_timeout_s=request_timeout_s, **guard_kwargs,
            )
        )
    return guards


def _hex_int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.lower().startswith("0x"):
        return int(value, 16)
    raise ValueError


def probe_accounts(addresses: Sequence[str], guards: Sequence["RpcGuard"]) -> dict[str, dict[str, Any]]:
    """Saldo e número de transações das contas, só leitura, em cada guarda (``eth_getBalance`` e
    ``eth_getTransactionCount`` em ``latest``).

    Devolve, por endereço: ``state`` (``"com_uso"`` se algum ponto que respondeu viu saldo ou
    transação; ``"sem_uso"`` se pelo menos um respondeu e nenhum viu; ``"desconhecido"`` se
    nenhum respondeu), ``balance_wei`` e ``nonce`` (os maiores vistos, ou ``None``),
    ``answered`` e ``failed`` (nomes dos pontos) e ``errors`` (ponto -> nome da classe do erro;
    nunca o texto, que pode trazer a URL). Um ponto que falha uma vez não é mais consultado.
    """
    from irisauth.chain.rpcguard import RpcGuard

    checked = [to_checksum_address(address) for address in addresses]
    for guard in guards:
        if not isinstance(guard, RpcGuard):
            raise SafetyRefusal("a sonda de contas só usa RpcGuard")
        if guard.allow_send:
            raise SafetyRefusal("a sonda de contas só usa guarda sem envio (allow_send=False)")
    result: dict[str, dict[str, Any]] = {
        address: {"state": "desconhecido", "balance_wei": None, "nonce": None, "answered": [], "failed": [], "errors": {}}
        for address in checked
    }
    for guard in guards:
        name = guard.endpoint_for("send").name
        broken: str | None = None
        for address in checked:
            entry = result[address]
            if broken is not None:
                entry["failed"].append(name)
                entry["errors"][name] = broken
                continue
            try:
                balance = _hex_int(guard.call("eth_getBalance", [address, "latest"]))
                nonce = _hex_int(guard.call("eth_getTransactionCount", [address, "latest"]))
                if balance < 0 or nonce < 0:
                    raise ValueError
            except Exception as exc:  # noqa: BLE001 - qualquer falha do ponto é "não respondeu"
                broken = type(exc).__name__
                entry["failed"].append(name)
                entry["errors"][name] = broken
                continue
            entry["answered"].append(name)
            entry["balance_wei"] = max(balance, entry["balance_wei"] or 0)
            entry["nonce"] = max(nonce, entry["nonce"] or 0)
    for entry in result.values():
        if entry["answered"]:
            entry["state"] = "com_uso" if (entry["balance_wei"] or entry["nonce"]) else "sem_uso"
    return result


def mainnet_usage(addresses: Sequence[str], guards: Sequence["RpcGuard"]) -> dict[str, UsageState]:
    """Uso das contas na mainnet do Ethereum, em três estados (trava A14).

    ``guards``: um guarda sem envio por operador de ``mainnet_probe_urls``, todos do chain ID 1
    (``read_only_guards(urls, 1)``). ``"desconhecido"`` só se TODOS falharem para a conta
    (tempo esgotado, erro, ou ponto que responde chain ID diferente de 1); basta um responder
    para o estado ser conhecido, e basta um ver saldo ou transação para ``"com_uso"``.
    """
    if not guards:
        raise SafetyRefusal("sonda de mainnet sem nenhum ponto")
    for guard in guards:
        if getattr(guard, "chain_id", None) != ETHEREUM_MAINNET_CHAIN_ID:
            raise SafetyRefusal("a sonda de mainnet só usa guardas do chain ID 1")
    return {address: entry["state"] for address, entry in probe_accounts(addresses, guards).items()}


def assert_mainnet_usage_allowed(
    usage: Mapping[str, str], *, allow_history: bool = False, allow_unknown: bool = False
) -> None:
    """Recusa (``MainnetUsageRefusal``, código 3) conta com uso, ou uso desconhecido, sem a flag.

    ``"com_uso"`` exige ``--allow-mainnet-history``; ``"desconhecido"`` exige
    ``--allow-mainnet-unknown``. As flags nunca vêm do YAML.
    """
    used = [address for address, state in usage.items() if state == "com_uso"]
    unknown = [address for address, state in usage.items() if state not in ("com_uso", "sem_uso")]
    if used and not allow_history:
        raise MainnetUsageRefusal(
            "conta(s) com saldo ou transações na mainnet: " + ", ".join(used)
            + ". O endereço é o mesmo em todas as redes EVM; use conta nova só de teste, ou rode com "
            "--allow-mainnet-history se a decisão foi tomada por escrito"
        )
    if unknown and not allow_unknown:
        raise MainnetUsageRefusal(
            "uso na mainnet desconhecido (nenhum ponto da sonda respondeu) para: " + ", ".join(unknown)
            + ". Repita mais tarde ou rode com --allow-mainnet-unknown"
        )

