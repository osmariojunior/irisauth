"""Leitor estrito de ``configs/testnet.yaml`` e configuração efetiva por rede (YAML mais adendo).

A configuração da campanha em testnet é um arquivo independente, lido só por este módulo (nunca
por :func:`irisauth.config.load_config`, que exige ``protocol.seeds`` e pertence ao fluxo do 5-fold).
O leitor é **estrito e só restringe** (seção 2.5 do projeto):

- chave desconhecida, chave repetida ou chave ausente é erro (``ConfigError``, código 2); nenhum
  teto tem valor padrão, e nenhuma chave desliga trava;
- chain IDs, marcos de bloco e tetos máximos ficam no código (:mod:`irisauth.chain.networks`): o
  nome da rede tem de corresponder ao chain ID, e taxas, tetos de taxa e de abastecimento passam
  por ``HARD_CAPS``;
- URLs seguem a regra de produção de ``assert_endpoint_url`` (``https``; ``http`` só para o host
  literal ``127.0.0.1`` ou ``::1``; sem credencial, consulta ou caminho longo);
- ``gas.expected`` e ``gas.ceilings`` trazem as sete operações; para cada uma,
  ``ceilings ≥ ceil(margem × 1,015 × expected)`` (1,015 é a superestimativa que o Geth admite em
  ``eth_estimateGas``), ``ceilings ≤ 16.777.216`` (EIP-7825) e ``ceilings × max_fee_cap ≤ max_tx_fee``;
- ``gas.limit_source: ceiling`` só entra pelo adendo;
- o arquivo não pode conter cadeia de 64 hexadecimais (``tests/test_protection_crypto.py`` varre
  ``configs/*.yaml`` atrás de chaves; os marcos ficam no código).

**Caminhos.** Relativos à raiz do repositório (``IRISAUTH_ROOT``, resolvida na chamada por
:func:`irisauth.chain.wallet.repo_root`), nunca ao diretório corrente: a cópia congelada do código
não contém ``secrets/``, ``blockchain/`` nem ``results/``. ``paths.results``, ``paths.wal``,
``paths.deployments`` e ``paths.pinned`` aceitam caminho absoluto (área de ensaio dos testes e do
critério da U7); ``secrets_env`` e ``public_addresses`` não. Nenhum caminho relativo pode subir
(``..``). Se ``paths.results`` resolvido não for ``<raiz>/results/testnet``, a configuração está em
**área de ensaio**: todo comando imprime ``ÁREA DE ENSAIO: <dir>`` na primeira linha
(:meth:`TestnetConfig.scratch_banner`), ``IRISAUTH_CODE_ID`` é dispensado e ``--execute`` exige também
``--scratch-area`` (conferido em :mod:`irisauth.testnet.protocol`).

**Configuração efetiva** (:func:`resolve`): o YAML com o adendo da rede por cima
(``<results>/<rede>/ADENDO.json``), calculada em um só lugar. O adendo só pode sobrepor a lista
fechada ``ADDENDUM_KEYS`` (gás esperado e tetos de gás, ``limit_source``, tetos de taxa e de
abastecimento, todos dentro de ``HARD_CAPS``) e ``fees.priority_gwei`` só nos dois casos
registrados antes (Sepolia de 0,1 para 1,0; Hoodi de 0,3 no item 2 da ordem de corte). Chave
fora da lista, valor que viola as regras acima ou ``ADENDO.sha256`` divergente é recusa. Onde os
dois falam, vale o adendo, e ``ResolvedNetwork.overridden`` lista as chaves sobrepostas.

O hash que vai para ``PROTOCOLO.json`` (:meth:`TestnetConfig.config_sha256`) cobre só esta
configuração, já normalizada (JSON canônico, chaves ordenadas, caminhos como escritos), e nunca o
adendo.

Exemplo:
    from irisauth.testnet.config import load_config, resolve
    cfg = load_config()                       # configs/testnet.yaml da árvore de código
    hoodi = resolve(cfg, "hoodi")             # YAML + adendo, se houver
    fees = hoodi.network.fee_policy()         # FeePolicy conferida contra HARD_CAPS
    gas = hoodi.network.gas_policy()          # GasPolicy (margem, tetos, expected, limit_source)
    print(cfg.scratch_banner() or "área do repositório")
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Mapping, Sequence

import yaml

from irisauth.chain.networks import (
    HARD_CAPS,
    LOCAL_CHAIN_ID,
    NETWORK_NAMES,
    PINNED_CHECKPOINTS,
    TX_GAS_LIMIT_CAP,
    SafetyRefusal,
    assert_chain_allowed,
    assert_endpoint_url,
    eth_to_wei,
    gwei_to_wei,
    redact_url,
)

__all__ = [
    "ADDENDUM_KEYS",
    "ADDENDUM_NAME",
    "ADDENDUM_RECORD_KEYS",
    "ADDENDUM_SCHEMA",
    "ADDENDUM_SHA_NAME",
    "CONFIG_SCHEMA",
    "ESTIMATE_OVERSHOOT",
    "OPERATIONS",
    "PRIORITY_OVERRIDE_RULES",
    "AnalysisConfig",
    "CampaignConfig",
    "CapsConfig",
    "ConfigError",
    "EndpointConfig",
    "FeesConfig",
    "FundingConfig",
    "GasConfig",
    "LocalArm",
    "LocalControlConfig",
    "NetworkConfig",
    "PathsConfig",
    "ReplacementConfig",
    "ResolvedNetwork",
    "RpcConfig",
    "TestnetConfig",
    "TimingConfig",
    "WalletConfig",
    "addendum_path",
    "apply_overrides",
    "canonical_json",
    "check_gas_table",
    "current_code_id",
    "default_config_path",
    "load_addendum",
    "load_config",
    "parse_config",
    "resolve",
    "sha256_file",
    "validate_addendum",
]

# ---------------------------------------------------------------------------- constantes
CONFIG_SCHEMA: Final[str] = "irisauth-testnet/1"
ADDENDUM_SCHEMA: Final[str] = "irisauth-testnet-addendum/1"
ADDENDUM_NAME: Final[str] = "ADENDO.json"
ADDENDUM_SHA_NAME: Final[str] = "ADENDO.sha256"

#: As sete operações que ``gas.expected`` e ``gas.ceilings`` têm de trazer (as mesmas chaves de
#: ``irisauth.chain.sender.OPERATION_NAMES``; um teste confere a igualdade).
OPERATIONS: Final[tuple[str, ...]] = (
    "deploy", "setOperator", "registerTemplate", "logVerification", "revokeTemplate", "reissueTemplate", "transfer",
)
#: Superestimativa que o Geth admite em ``eth_estimateGas`` (1,5%).
ESTIMATE_OVERSHOOT: Final[Fraction] = Fraction(1015, 1000)

#: Chaves que o adendo pode sobrepor (lista fechada, seção 2.5), em notação com pontos.
ADDENDUM_KEYS: Final[frozenset[str]] = frozenset(
    {f"gas.expected.{op}" for op in OPERATIONS}
    | {f"gas.ceilings.{op}" for op in OPERATIONS}
    | {"gas.limit_source", "caps.max_total_fee_eth", "caps.max_tx_fee_eth",
       "funding.max_per_account_eth", "funding.max_total_eth", "fees.priority_gwei"}
)
#: ``fees.priority_gwei`` só nos dois casos previstos antes: (valor do YAML, valor do adendo).
#: Sepolia: regra da gorjeta do degrau 0 (5.10). Hoodi: item 2 da ordem de corte (5.10).
PRIORITY_OVERRIDE_RULES: Final[Mapping[str, tuple[Decimal, Decimal]]] = MappingProxyType(
    {"sepolia": (Decimal("0.1"), Decimal("1.0")), "hoodi": (Decimal("1.0"), Decimal("0.3"))}
)
#: Campos que o adendo registra sem efeito de configuração.
ADDENDUM_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {"owner", "ownerSource", "contract", "deploymentSha256", "gasMeasured", "notes"}
)
_ADDENDUM_TOP_KEYS: Final[frozenset[str]] = frozenset(
    {"schema", "network", "chainId", "createdAt", "configSha256", "protocolSha256", "codeId",
     "overrides", "justifications", "record", "supersedes"}
)

_ABSOLUTE_OK: Final[frozenset[str]] = frozenset({"results", "wal", "deployments", "pinned"})
_PATH_KEYS: Final[tuple[str, ...]] = ("results", "wal", "deployments", "pinned", "secrets_env", "public_addresses")
_PUBLIC_NETWORKS: Final[Mapping[str, int]] = MappingProxyType(
    {name: cid for cid, name in NETWORK_NAMES.items() if cid != LOCAL_CHAIN_ID}
)
_NETWORK_ROLES: Final[frozenset[str]] = frozenset({"principal", "secundaria"})
_RULES: Final[frozenset[str]] = frozenset({"osaka", "amsterdam"})
_HEX64_RE: Final = re.compile(r"[0-9a-fA-F]{64}")
_TIME_RE: Final = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_NAME_RE: Final = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_ADDRESS_RE: Final = re.compile(r"^0x[0-9a-fA-F]{40}$")
_SHA256_RE: Final = re.compile(r"^[0-9a-f]{64}$")
#: Pior gorjeta de Geth/reth para substituir: 10%; menos que isso a substituta é recusada pelo nó.
_MIN_BUMP_PERCENT: Final[float] = 10.0
#: Pendentes executáveis garantidas por conta no Geth e no reth (rajada de 16 nonces).
_MAX_PENDING_PER_ACCOUNT: Final[int] = 16


class ConfigError(SafetyRefusal):
    """Configuração (ou adendo) inválida: nada roda. Código de saída 2.

    A mensagem diz a chave em notação com pontos e o motivo; nunca repete uma URL inteira (só
    ``redact_url``) nem um valor que pareça segredo.
    """


# ---------------------------------------------------------------------------- YAML estrito
class _StrictLoader(yaml.SafeLoader):
    """``SafeLoader`` que recusa chave repetida (o PyYAML padrão fica com a última, em silêncio)."""


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    loader.flatten_mapping(node)
    out: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in out:
            raise ConfigError(f"chave repetida no YAML: {key!r} (linha {key_node.start_mark.line + 1})")
        out[key] = loader.construct_object(value_node, deep=deep)
    return out


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def canonical_json(document: Any) -> str:
    """JSON canônico: chaves ordenadas, sem espaços, UTF-8 (base dos hashes de configuração)."""
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_file(path: str | os.PathLike[str]) -> str:
    """SHA-256 (hexadecimal) dos bytes de um arquivo."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def current_code_id(environ: Mapping[str, str] | None = None) -> str | None:
    """``IRISAUTH_CODE_ID`` do ambiente (exportado por ``scripts/run_frozen.sh``), ou ``None``."""
    env = os.environ if environ is None else environ
    value = str(env.get("IRISAUTH_CODE_ID", "")).strip()
    return value or None


def _code_root() -> Path:
    """Raiz da árvore de CÓDIGO (repositório ou cópia congelada): a pasta acima de ``src/``."""
    return Path(__file__).resolve().parents[3]


def default_config_path() -> Path:
    """``configs/testnet.yaml`` da árvore de código em uso.

    Rodando de uma cópia congelada (``scripts/run_frozen.sh``), é o YAML congelado da cópia, e
    não o do repositório: a configuração faz parte do código identificado por ``IRISAUTH_CODE_ID``.
    """
    return _code_root() / "configs" / "testnet.yaml"


def _repo_root() -> Path:
    from irisauth.chain.wallet import repo_root

    return repo_root()


# ---------------------------------------------------------------------------- leitura de valores
class _Ctx:
    """Contexto de leitura: só guarda se o documento vem do adendo (que libera ``limit_source``)."""

    def __init__(self, *, from_addendum: bool = False) -> None:
        self.from_addendum = from_addendum


def _mapping(value: Any, label: str, *, required: Sequence[str], optional: Sequence[str] = ()) -> dict:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{label}: esperado um mapeamento (chave: valor)")
    keys = set(value)
    bad = sorted(str(k) for k in keys if not isinstance(k, str))
    if bad:
        raise ConfigError(f"{label}: chave que não é texto: {bad}")
    unknown = sorted(keys - set(required) - set(optional))
    if unknown:
        raise ConfigError(f"{label}: chave desconhecida {unknown} (o leitor é estrito)")
    missing = [k for k in required if k not in keys]
    if missing:
        raise ConfigError(f"{label}: chave obrigatória ausente {missing} (nenhum valor tem padrão)")
    return dict(value)


def _int(value: Any, label: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label}: esperado inteiro")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{label}: deve ser pelo menos {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{label}: deve ser no máximo {maximum}")
    return int(value)


def _number(value: Any, label: str, *, minimum: float | None = None, positive: bool = False,
            maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label}: esperado número")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"{label}: deve ser finito")
    if positive and number <= 0:
        raise ConfigError(f"{label}: deve ser positivo")
    if minimum is not None and number < minimum:
        raise ConfigError(f"{label}: deve ser pelo menos {minimum}")
    if maximum is not None and number > maximum:
        raise ConfigError(f"{label}: deve ser no máximo {maximum}")
    return number


def _decimal(value: Any, label: str) -> Decimal:
    number = _number(value, label, minimum=0.0)
    try:
        return Decimal(str(value)) if not isinstance(value, float) else Decimal(repr(number))
    except InvalidOperation:  # pragma: no cover - _number já recusou o inválido
        raise ConfigError(f"{label}: número inválido") from None


def _str(value: Any, label: str, *, choices: Sequence[str] | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label}: esperado texto não vazio")
    if choices is not None and value not in choices:
        raise ConfigError(f"{label}: valor {value!r} fora de {sorted(choices)}")
    return value


def _bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{label}: esperado true ou false")
    return value


def _list(value: Any, label: str) -> list:
    if not isinstance(value, list):
        raise ConfigError(f"{label}: esperada uma lista")
    return list(value)


def _gwei(value: Any, label: str) -> int:
    _number(value, label, minimum=0.0)
    try:
        return gwei_to_wei(value)
    except ValueError as exc:
        raise ConfigError(f"{label}: {exc}") from None


def _eth(value: Any, label: str) -> int:
    _number(value, label, minimum=0.0)
    try:
        return eth_to_wei(value)
    except ValueError as exc:
        raise ConfigError(f"{label}: {exc}") from None


def _url(value: Any, label: str) -> str:
    text = _str(value, label)
    try:
        assert_endpoint_url(text, versioned=True)
    except SafetyRefusal as exc:
        raise ConfigError(f"{label}: {exc}") from None
    return text


def _plain(value: Any) -> Any:
    """Cópia profunda só com tipos de JSON (para o documento normalizado e o hash)."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


# ---------------------------------------------------------------------------- seções
@dataclass(frozen=True)
class PathsConfig:
    """Caminhos como escritos no YAML (relativos à raiz, ou absolutos nos quatro que o permitem)."""

    results: str
    wal: str
    deployments: str
    pinned: str
    secrets_env: str
    public_addresses: str

    def resolve(self, name: str, root: Path) -> Path:
        """Caminho absoluto de ``paths.<name>``, relativo a ``root`` quando não for absoluto."""
        raw = Path(getattr(self, name)).expanduser()
        return raw if raw.is_absolute() else (root / raw)


@dataclass(frozen=True)
class WalletConfig:
    derivation: str
    owner_index: int
    operator_indices: tuple[int, ...]
    holder_indices: tuple[int, ...]

    @property
    def roles(self) -> dict[str, int]:
        """Papéis simbólicos do plano e o índice de cada um (a dona não entra: é vinculada no ``deploy``)."""
        out = {f"operator{i}": idx for i, idx in enumerate(self.operator_indices, start=1)}
        out.update({f"holder{i}": idx for i, idx in enumerate(self.holder_indices, start=1)})
        return out


@dataclass(frozen=True)
class RpcConfig:
    request_timeout_s: float
    requests_per_second: float
    burst_requests_per_second: float
    backoff_base_s: float
    backoff_factor: float
    backoff_max_s: float
    backoff_attempts: int
    max_consecutive_failures: int
    quarantine_s: float
    head_max_age_s: float
    head_max_lag_blocks: int

    def guard_options(self, *, burst: bool = False) -> dict[str, Any]:
        """Argumentos nomeados de ``RpcGuard`` (sem ``endpoints``, ``chain_id`` e ``allow_send``)."""
        return {
            "requests_per_second": self.burst_requests_per_second if burst else self.requests_per_second,
            "request_timeout_s": self.request_timeout_s,
            "backoff_base_s": self.backoff_base_s,
            "backoff_factor": self.backoff_factor,
            "backoff_max_s": self.backoff_max_s,
            "attempts": self.backoff_attempts,
            "max_consecutive_failures": self.max_consecutive_failures,
            "quarantine_s": self.quarantine_s,
        }


@dataclass(frozen=True)
class EndpointConfig:
    name: str
    role: str
    operator: str
    url: str = field(repr=False)

    @property
    def host(self) -> str:
        return redact_url(self.url)

    def to_endpoint(self) -> Any:
        """``irisauth.chain.rpcguard.Endpoint`` (importação tardia: o guarda carrega o web3)."""
        from irisauth.chain.rpcguard import Endpoint

        return Endpoint(name=self.name, role=self.role, operator=self.operator, url=self.url)  # type: ignore[arg-type]


@dataclass(frozen=True)
class FeesConfig:
    priority_gwei: float
    untimed_priority_gwei: float
    max_fee_cap_gwei: float
    base_fee_multiplier: float

    @property
    def max_fee_cap_wei(self) -> int:
        return gwei_to_wei(self.max_fee_cap_gwei)


@dataclass(frozen=True)
class GasConfig:
    margin: float
    transfer_margin: float
    limit_source: str
    expected: Mapping[str, int]
    ceilings: Mapping[str, int]

    def margin_for(self, operation: str) -> float:
        return self.transfer_margin if operation == "transfer" else self.margin

    def min_ceiling(self, operation: str) -> int:
        """``ceil(margem × 1,015 × expected)``: o menor teto que não recusaria uma estimativa honesta."""
        margin = Fraction(str(self.margin_for(operation)))
        return math.ceil(margin * ESTIMATE_OVERSHOOT * int(self.expected[operation]))


@dataclass(frozen=True)
class CapsConfig:
    max_total_fee_eth: float
    max_tx_fee_eth: float

    @property
    def max_total_fee_wei(self) -> int:
        return eth_to_wei(self.max_total_fee_eth)

    @property
    def max_tx_fee_wei(self) -> int:
        return eth_to_wei(self.max_tx_fee_eth)


@dataclass(frozen=True)
class FundingConfig:
    safety_factor: float
    owner_reserve_eth: float
    max_per_account_eth: float
    max_total_eth: float

    @property
    def owner_reserve_wei(self) -> int:
        return eth_to_wei(self.owner_reserve_eth)

    @property
    def max_per_account_wei(self) -> int:
        return eth_to_wei(self.max_per_account_eth)

    @property
    def max_total_wei(self) -> int:
        return eth_to_wei(self.max_total_eth)


@dataclass(frozen=True)
class TimingConfig:
    receipt_poll_ms: float
    receipt_timeout_s: float
    rebroadcast_after_s: float
    finality_wait_s: float


@dataclass(frozen=True)
class ReplacementConfig:
    auto: int
    bump_percent: float


@dataclass(frozen=True)
class NetworkConfig:
    """Configuração de uma rede (do YAML, ou já com o adendo por cima em ``ResolvedNetwork``).

    ``data`` é o documento normalizado desta rede (só tipos de JSON), base de ``apply_overrides``.
    """

    name: str
    role: str
    chain_id: int
    slot_seconds: int
    expected_rules: str
    explorer: str | None
    endpoints: tuple[EndpointConfig, ...]
    fees: FeesConfig
    gas: GasConfig
    caps: CapsConfig
    funding: FundingConfig
    timing: TimingConfig
    replacement: ReplacementConfig
    data: Mapping[str, Any] = field(repr=False, compare=False)

    @property
    def checkpoints(self) -> tuple[tuple[int, str], ...]:
        """Marcos fixados no código para a rede (o YAML não os traz)."""
        return PINNED_CHECKPOINTS[self.chain_id]

    def endpoint(self, role: str) -> EndpointConfig | None:
        return next((item for item in self.endpoints if item.role == role), None)

    def guard_endpoints(self) -> list[Any]:
        """Os pontos como ``rpcguard.Endpoint``, na ordem do YAML (``send``, ``witness``, ``fallback``)."""
        return [item.to_endpoint() for item in self.endpoints]

    def fee_policy(self) -> Any:
        """``FeePolicy`` da rede, conferida contra ``HARD_CAPS``."""
        from irisauth.chain.networks import FeePolicy

        return FeePolicy.from_gwei(
            priority_gwei=self.fees.priority_gwei,
            untimed_priority_gwei=self.fees.untimed_priority_gwei,
            max_fee_cap_gwei=self.fees.max_fee_cap_gwei,
            base_fee_multiplier=self.fees.base_fee_multiplier,
            chain_id=self.chain_id,
        )

    def gas_policy(self) -> Any:
        """``irisauth.chain.sender.GasPolicy`` (importação tardia: o remetente carrega o web3)."""
        from irisauth.chain.sender import GasPolicy

        return GasPolicy(
            ceilings=dict(self.gas.ceilings),
            margin=self.gas.margin,
            transfer_margin=self.gas.transfer_margin,
            limit_source=self.gas.limit_source,  # type: ignore[arg-type]
            expected=dict(self.gas.expected),
        )

    def spend_caps(self) -> Any:
        """``irisauth.chain.sender.SpendCaps``: taxas totais, taxa por transação e abastecimento cumulativo."""
        from irisauth.chain.sender import SpendCaps

        return SpendCaps(
            max_total_fee_wei=self.caps.max_total_fee_wei,
            max_tx_fee_wei=self.caps.max_tx_fee_wei,
            max_funding_wei=self.funding.max_total_wei,
        )

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(dict(self.data))


@dataclass(frozen=True)
class CampaignConfig:
    seed: int
    users_per_session: int
    warmup_users: int
    session_times_utc: tuple[str, ...]
    start_tolerance_min: int
    session_days: int
    spare_sessions: int
    holder_fraction: float
    pause_low_s: float
    pause_high_s: float
    read_samples: int
    gas_variant_samples: int
    negative_probes: bool
    tip_arms_gwei: tuple[float, ...]
    bursts_enabled: bool
    burst_senders: int
    burst_per_sender: int
    burst_operation: str
    burst_max_per_network: int

    @property
    def regular_sessions(self) -> int:
        return self.session_days * len(self.session_times_utc)


@dataclass(frozen=True)
class AnalysisConfig:
    n_boot: int
    ci_level: float
    bootstrap_seed: int


@dataclass(frozen=True)
class LocalArm:
    name: str
    signer: str
    mining: str
    receipt_poll_ms: float
    users: int
    block_time_ms: int | None = None
    optional: bool = False


@dataclass(frozen=True)
class LocalControlConfig:
    port: int
    inherit: str
    degree0: bool
    arms: tuple[LocalArm, ...]

    def arm(self, name: str) -> LocalArm:
        for item in self.arms:
            if item.name == name:
                return item
        raise ConfigError(f"local_control.arms: braço desconhecido {name!r} (há {[a.name for a in self.arms]})")


@dataclass(frozen=True)
class ResolvedNetwork:
    """Configuração efetiva de uma rede: YAML com o adendo por cima (:func:`resolve`).

    Attributes:
        network: a configuração efetiva (use esta).
        base: a da rede só do YAML.
        overridden: chaves sobrepostas pelo adendo, em notação com pontos (vazio sem adendo).
        addendum: o adendo lido (``None`` se não existe).
        addendum_path: caminho de ``ADENDO.json`` (exista ou não).
        addendum_sha256: hash do adendo (``None`` se não existe).
        record: campos registrados pelo adendo sem efeito (dona, modo, contrato, gás medido).
    """

    network: NetworkConfig
    base: NetworkConfig
    overridden: tuple[str, ...]
    addendum: Mapping[str, Any] | None
    addendum_path: Path
    addendum_sha256: str | None
    record: Mapping[str, Any]

    def describe(self) -> list[str]:
        """Linhas para a saída de todo comando: as chaves sobrepostas, com o valor do YAML e o efetivo."""
        if not self.overridden:
            return [f"{self.network.name}: configuração só do YAML (sem adendo)"]
        lines = [f"{self.network.name}: adendo {ADDENDUM_NAME} (sha256 {self.addendum_sha256}) sobrepõe "
                 f"{len(self.overridden)} chave(s):"]
        for key in self.overridden:
            lines.append(f"  {key}: {_dotted_get(self.base.data, key)!r} -> {_dotted_get(self.network.data, key)!r}")
        return lines


@dataclass(frozen=True)
class TestnetConfig:
    """Configuração da campanha lida de ``configs/testnet.yaml`` (já validada).

    Attributes:
        source: arquivo lido (``None`` se veio de :func:`parse_config` sem caminho).
        root: raiz do repositório usada para resolver os caminhos (``IRISAUTH_ROOT``).
        data: documento normalizado (só tipos de JSON), base de :meth:`config_sha256`.
    """

    __test__ = False  # o nome começa com "Test": o pytest não deve tentar coletá-la

    schema: str
    paths: PathsConfig
    wallet: WalletConfig
    mainnet_probe_urls: tuple[str, ...]
    private_rpc_network: str | None
    rpc: RpcConfig
    networks: Mapping[str, NetworkConfig]
    campaign: CampaignConfig
    exclusions: Mapping[str, float]
    analysis: AnalysisConfig
    local_control: LocalControlConfig
    data: Mapping[str, Any] = field(repr=False, compare=False)
    source: Path | None = None
    root: Path = field(default_factory=Path)

    # ------------------------------------------------------------------ caminhos
    def path(self, name: str) -> Path:
        """Caminho absoluto de ``paths.<name>`` (``results``, ``wal``, ``deployments``, ``pinned``, ...)."""
        if name not in _PATH_KEYS:
            raise ConfigError(f"paths.{name}: chave desconhecida")
        return self.paths.resolve(name, self.root)

    @property
    def results_dir(self) -> Path:
        return self.path("results")

    def network_dir(self, network: str) -> Path:
        """``<results>/<rede>`` (``plano.json``, ``ADENDO.json``, sessões)."""
        self.network(network)
        return self.results_dir / network

    def wal_dir(self, network: str) -> Path:
        """Área de brutos pendentes da rede: ``<wal>/<rede>/wal`` (fora do Git, trava B7)."""
        self.network(network)
        return self.path("wal") / network / "wal"

    @property
    def scratch_area(self) -> bool:
        """``True`` se ``paths.results`` não for ``<raiz>/results/testnet`` (área de ensaio)."""
        expected = (self.root / "results" / "testnet").resolve()
        return self.results_dir.resolve() != expected

    def scratch_banner(self) -> str | None:
        """``"ÁREA DE ENSAIO: <dir>"`` (primeira linha de todo comando em área de ensaio), ou ``None``."""
        return f"ÁREA DE ENSAIO: {self.results_dir}" if self.scratch_area else None

    def require_code_id(self, command: str, environ: Mapping[str, str] | None = None) -> str | None:
        """Devolve ``IRISAUTH_CODE_ID``; na área do repositório, ausente é recusa (código 2).

        ``plan``, ``freeze``, ``local-control`` e todo ``--execute`` rodam só de cópia congelada
        (``scripts/run_frozen.sh``) quando gravam na área do repositório. Em área de ensaio o
        identificador é dispensado (devolve o que houver, ou ``None``).
        """
        code_id = current_code_id(environ)
        if code_id is None and not self.scratch_area:
            raise ConfigError(
                f"{command}: IRISAUTH_CODE_ID ausente. Na área do repositório este comando só roda de cópia "
                "congelada: scripts/freeze_code.sh testnet e scripts/run_frozen.sh <cópia> -m irisauth.testnet ..."
            )
        return code_id

    # ------------------------------------------------------------------ redes
    def network(self, name: str) -> NetworkConfig:
        try:
            return self.networks[name]
        except KeyError:
            raise ConfigError(f"rede {name!r} não configurada (há {sorted(self.networks)})") from None

    def network_by_chain_id(self, chain_id: int) -> NetworkConfig:
        for item in self.networks.values():
            if item.chain_id == chain_id:
                return item
        raise ConfigError(f"nenhuma rede configurada com chain ID {chain_id}")

    def resolve(self, network: str) -> ResolvedNetwork:
        return resolve(self, network)

    def local_network(self) -> NetworkConfig:
        """Rede do nó local (31337) para os braços assinados: ``gas``, ``fees``, ``caps``, ``funding``,
        ``timing`` e ``replacement`` herdados de ``local_control.inherit`` (do YAML, sem adendo).

        O leitor estrito não tem valores próprios para 31337: margem, tetos e política de taxas
        passam pelo mesmo código nos dois ambientes. O único ponto é ``http://127.0.0.1:<port>``.
        """
        parent = self.network(self.local_control.inherit)
        url = f"http://127.0.0.1:{self.local_control.port}"
        data = copy.deepcopy(dict(parent.data))
        data.update({"role": "controle", "chain_id": LOCAL_CHAIN_ID, "explorer": None,
                     "endpoints": [{"name": "hardhat", "role": "send", "operator": "Hardhat", "url": url}]})
        return NetworkConfig(
            name="local", role="controle", chain_id=LOCAL_CHAIN_ID, slot_seconds=parent.slot_seconds,
            expected_rules="osaka", explorer=None,
            endpoints=(EndpointConfig(name="hardhat", role="send", operator="Hardhat", url=url),),
            fees=parent.fees, gas=parent.gas, caps=parent.caps, funding=parent.funding,
            timing=parent.timing, replacement=parent.replacement, data=MappingProxyType(data),
        )

    # ------------------------------------------------------------------ hash
    def to_dict(self) -> dict[str, Any]:
        """Documento normalizado (só tipos de JSON): o que :meth:`config_sha256` cobre."""
        return copy.deepcopy(dict(self.data))

    def config_sha256(self) -> str:
        """SHA-256 do JSON canônico da configuração resolvida SÓ do YAML (sem adendo; trava A19)."""
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------- análise
def _parse_paths(value: Any) -> tuple[PathsConfig, dict]:
    doc = _mapping(value, "paths", required=_PATH_KEYS)
    out = {}
    for key in _PATH_KEYS:
        text = _str(doc[key], f"paths.{key}")
        raw = Path(text)
        if raw.is_absolute() or text.startswith("~"):
            if key not in _ABSOLUTE_OK:
                raise ConfigError(f"paths.{key}: tem de ser relativo à raiz do repositório")
        elif ".." in raw.parts:
            raise ConfigError(f"paths.{key}: caminho relativo não pode subir com '..'")
        out[key] = text
    return PathsConfig(**out), out


def _indices(value: Any, label: str) -> tuple[int, ...]:
    items = _list(value, label)
    if not items:
        raise ConfigError(f"{label}: lista vazia")
    out = tuple(_int(item, f"{label}[{i}]", minimum=0, maximum=2**31 - 1) for i, item in enumerate(items))
    if len(set(out)) != len(out):
        raise ConfigError(f"{label}: índice repetido")
    return out


def _parse_wallet(value: Any) -> tuple[WalletConfig, dict]:
    from irisauth.chain.wallet import DERIVATION

    doc = _mapping(value, "wallet", required=("derivation", "owner_index", "operator_indices", "holder_indices"))
    derivation = _str(doc["derivation"], "wallet.derivation")
    if derivation != DERIVATION:
        raise ConfigError(f"wallet.derivation: só {DERIVATION!r} é aceito (o caminho é fixado no código da carteira)")
    owner = _int(doc["owner_index"], "wallet.owner_index", minimum=0, maximum=2**31 - 1)
    operators = _indices(doc["operator_indices"], "wallet.operator_indices")
    holders = _indices(doc["holder_indices"], "wallet.holder_indices")
    every = (owner, *operators, *holders)
    if len(set(every)) != len(every):
        raise ConfigError("wallet: índices repetidos entre dona, operadoras e titulares")
    out = {"derivation": derivation, "owner_index": owner, "operator_indices": list(operators),
           "holder_indices": list(holders)}
    return WalletConfig(derivation, owner, operators, holders), out


def _parse_probe_urls(value: Any) -> tuple[tuple[str, ...], list]:
    items = _list(value, "mainnet_probe_urls")
    if len(items) < 2:
        raise ConfigError("mainnet_probe_urls: são precisos pelo menos dois pontos de operadores distintos (A14)")
    urls = tuple(_url(item, f"mainnet_probe_urls[{i}]") for i, item in enumerate(items))
    hosts = [redact_url(url) for url in urls]
    if len(set(hosts)) != len(hosts):
        raise ConfigError("mainnet_probe_urls: pontos repetidos")
    return urls, list(urls)


def _parse_rpc(value: Any) -> tuple[RpcConfig, dict]:
    doc = _mapping(value, "rpc", required=(
        "request_timeout_s", "requests_per_second", "burst_requests_per_second", "backoff",
        "max_consecutive_failures", "quarantine_s", "head_max_age_s", "head_max_lag_blocks"))
    backoff = _mapping(doc["backoff"], "rpc.backoff", required=("base_s", "factor", "max_s", "attempts"))
    cfg = RpcConfig(
        request_timeout_s=_number(doc["request_timeout_s"], "rpc.request_timeout_s", positive=True),
        requests_per_second=_number(doc["requests_per_second"], "rpc.requests_per_second", positive=True),
        burst_requests_per_second=_number(doc["burst_requests_per_second"], "rpc.burst_requests_per_second",
                                          positive=True),
        backoff_base_s=_number(backoff["base_s"], "rpc.backoff.base_s", positive=True),
        backoff_factor=_number(backoff["factor"], "rpc.backoff.factor", minimum=1.0),
        backoff_max_s=_number(backoff["max_s"], "rpc.backoff.max_s", positive=True),
        backoff_attempts=_int(backoff["attempts"], "rpc.backoff.attempts", minimum=1),
        max_consecutive_failures=_int(doc["max_consecutive_failures"], "rpc.max_consecutive_failures", minimum=1),
        quarantine_s=_number(doc["quarantine_s"], "rpc.quarantine_s", minimum=0.0),
        head_max_age_s=_number(doc["head_max_age_s"], "rpc.head_max_age_s", positive=True),
        head_max_lag_blocks=_int(doc["head_max_lag_blocks"], "rpc.head_max_lag_blocks", minimum=0),
    )
    if cfg.burst_requests_per_second < cfg.requests_per_second:
        raise ConfigError("rpc.burst_requests_per_second: não pode ser menor que rpc.requests_per_second")
    if cfg.backoff_max_s < cfg.backoff_base_s:
        raise ConfigError("rpc.backoff.max_s: não pode ser menor que rpc.backoff.base_s")
    return cfg, _plain(doc)


def _parse_endpoints(value: Any, label: str) -> tuple[tuple[EndpointConfig, ...], list]:
    items = _list(value, label)
    endpoints: list[EndpointConfig] = []
    for i, item in enumerate(items):
        where = f"{label}[{i}]"
        doc = _mapping(item, where, required=("name", "role", "operator", "url"))
        name = _str(doc["name"], f"{where}.name")
        if not _NAME_RE.match(name):
            raise ConfigError(f"{where}.name: use letras minúsculas, dígitos, '_' ou '-'")
        role = _str(doc["role"], f"{where}.role", choices=("send", "witness", "fallback"))
        operator = _str(doc["operator"], f"{where}.operator")
        url = _url(doc["url"], f"{where}.url")
        endpoints.append(EndpointConfig(name=name, role=role, operator=operator, url=url))
    roles = [item.role for item in endpoints]
    if roles.count("send") != 1 or roles.count("witness") != 1 or roles.count("fallback") > 1:
        raise ConfigError(f"{label}: são precisos exatamente um ponto 'send', um 'witness' e no máximo um 'fallback'")
    if len({item.name for item in endpoints}) != len(endpoints):
        raise ConfigError(f"{label}: nomes de ponto repetidos")
    if len({item.host for item in endpoints}) != len(endpoints):
        raise ConfigError(f"{label}: o mesmo ponto aparece duas vezes")
    send = next(item for item in endpoints if item.role == "send")
    witness = next(item for item in endpoints if item.role == "witness")
    if send.operator.strip().lower() == witness.operator.strip().lower():
        raise ConfigError(f"{label}: 'send' e 'witness' têm de ser de operadores distintos (conferência por dois operadores)")
    data = [{"name": e.name, "role": e.role, "operator": e.operator, "url": e.url} for e in endpoints]
    return tuple(endpoints), data


def _op_table(value: Any, label: str) -> dict[str, int]:
    doc = _mapping(value, label, required=OPERATIONS)
    out = {op: _int(doc[op], f"{label}.{op}", minimum=1) for op in OPERATIONS}
    return out


def check_gas_table(name: str, gas: GasConfig, fees: FeesConfig, caps: CapsConfig) -> None:
    """Confere as regras do gás de uma rede (YAML ou já com o adendo); levanta ``ConfigError``.

    Para cada operação: ``ceilings ≥ ceil(margem × 1,015 × expected)`` e ``ceilings ≤ 16.777.216``
    (EIP-7825); e ``ceilings × max_fee_cap ≤ max_tx_fee`` (o limite de cada transação é conferido
    à parte do orçamento, que usa o gás esperado).
    """
    cap_wei = fees.max_fee_cap_wei
    for op in OPERATIONS:
        ceiling = int(gas.ceilings[op])
        if ceiling > TX_GAS_LIMIT_CAP:
            raise ConfigError(
                f"networks.{name}.gas.ceilings.{op}: {ceiling} acima do limite por transação de {TX_GAS_LIMIT_CAP} (EIP-7825)")
        need = gas.min_ceiling(op)
        if ceiling < need:
            raise ConfigError(
                f"networks.{name}.gas.ceilings.{op}: {ceiling} abaixo de ceil(margem x 1,015 x expected) = {need}: "
                "uma estimativa honesta seria recusada")
        if ceiling * cap_wei > caps.max_tx_fee_wei:
            raise ConfigError(
                f"networks.{name}: gas.ceilings.{op} x fees.max_fee_cap_gwei = {ceiling * cap_wei} wei acima de "
                f"caps.max_tx_fee_eth ({caps.max_tx_fee_wei} wei)")


def _parse_network(name: str, value: Any, ctx: _Ctx) -> NetworkConfig:
    label = f"networks.{name}"
    if name not in _PUBLIC_NETWORKS:
        raise ConfigError(f"{label}: rede desconhecida (só {sorted(_PUBLIC_NETWORKS)}; a configuração só restringe)")
    doc = _mapping(value, label, required=(
        "role", "chain_id", "slot_seconds", "expected_rules", "explorer", "endpoints", "fees", "gas", "caps",
        "funding", "timing", "replacement"))
    chain_id = _int(doc["chain_id"], f"{label}.chain_id")
    try:
        assert_chain_allowed(chain_id)
    except SafetyRefusal as exc:
        raise ConfigError(f"{label}.chain_id: {exc}") from None
    if chain_id != _PUBLIC_NETWORKS[name]:
        raise ConfigError(f"{label}.chain_id: {chain_id} não é o chain ID de {name} ({_PUBLIC_NETWORKS[name]})")
    role = _str(doc["role"], f"{label}.role", choices=sorted(_NETWORK_ROLES))
    slot = _int(doc["slot_seconds"], f"{label}.slot_seconds", minimum=1, maximum=120)
    rules = _str(doc["expected_rules"], f"{label}.expected_rules", choices=sorted(_RULES))
    explorer = _str(doc["explorer"], f"{label}.explorer")
    if not explorer.startswith("https://"):
        raise ConfigError(f"{label}.explorer: use https")
    endpoints, endpoints_data = _parse_endpoints(doc["endpoints"], f"{label}.endpoints")

    fees_doc = _mapping(doc["fees"], f"{label}.fees",
                        required=("priority_gwei", "untimed_priority_gwei", "max_fee_cap_gwei", "base_fee_multiplier"))
    fees = FeesConfig(
        priority_gwei=_number(fees_doc["priority_gwei"], f"{label}.fees.priority_gwei", minimum=0.0),
        untimed_priority_gwei=_number(fees_doc["untimed_priority_gwei"], f"{label}.fees.untimed_priority_gwei",
                                      minimum=0.0),
        max_fee_cap_gwei=_number(fees_doc["max_fee_cap_gwei"], f"{label}.fees.max_fee_cap_gwei", positive=True),
        base_fee_multiplier=_number(fees_doc["base_fee_multiplier"], f"{label}.fees.base_fee_multiplier", minimum=1.0),
    )
    for key in ("priority_gwei", "untimed_priority_gwei", "max_fee_cap_gwei"):
        _gwei(fees_doc[key], f"{label}.fees.{key}")
    try:
        from irisauth.chain.networks import FeePolicy

        FeePolicy.from_gwei(priority_gwei=fees_doc["priority_gwei"], untimed_priority_gwei=fees_doc["untimed_priority_gwei"],
                            max_fee_cap_gwei=fees_doc["max_fee_cap_gwei"],
                            base_fee_multiplier=float(fees_doc["base_fee_multiplier"]), chain_id=chain_id)
    except (SafetyRefusal, ValueError) as exc:
        raise ConfigError(f"{label}.fees: {exc}") from None

    gas_doc = _mapping(doc["gas"], f"{label}.gas",
                       required=("margin", "transfer_margin", "limit_source", "expected", "ceilings"))
    limit_source = _str(gas_doc["limit_source"], f"{label}.gas.limit_source", choices=("estimate", "ceiling"))
    if limit_source == "ceiling" and not ctx.from_addendum:
        raise ConfigError(f"{label}.gas.limit_source: 'ceiling' só entra pelo adendo da rede (2.5), nunca pelo YAML")
    gas = GasConfig(
        margin=_number(gas_doc["margin"], f"{label}.gas.margin", minimum=1.0, maximum=3.0),
        transfer_margin=_number(gas_doc["transfer_margin"], f"{label}.gas.transfer_margin", minimum=1.0, maximum=3.0),
        limit_source=limit_source,
        expected=MappingProxyType(_op_table(gas_doc["expected"], f"{label}.gas.expected")),
        ceilings=MappingProxyType(_op_table(gas_doc["ceilings"], f"{label}.gas.ceilings")),
    )

    caps_doc = _mapping(doc["caps"], f"{label}.caps", required=("max_total_fee_eth", "max_tx_fee_eth"))
    caps = CapsConfig(
        max_total_fee_eth=_number(caps_doc["max_total_fee_eth"], f"{label}.caps.max_total_fee_eth", positive=True),
        max_tx_fee_eth=_number(caps_doc["max_tx_fee_eth"], f"{label}.caps.max_tx_fee_eth", positive=True),
    )
    total_fee = _eth(caps_doc["max_total_fee_eth"], f"{label}.caps.max_total_fee_eth")
    tx_fee = _eth(caps_doc["max_tx_fee_eth"], f"{label}.caps.max_tx_fee_eth")
    hard = HARD_CAPS[chain_id]
    if hard.max_total_fee_wei is not None and total_fee > hard.max_total_fee_wei:
        raise ConfigError(f"{label}.caps.max_total_fee_eth: acima do teto máximo do código ({hard.max_total_fee_wei} wei)")
    if tx_fee > total_fee:
        raise ConfigError(f"{label}.caps.max_tx_fee_eth: maior que caps.max_total_fee_eth")

    funding_doc = _mapping(doc["funding"], f"{label}.funding",
                           required=("safety_factor", "owner_reserve_eth", "max_per_account_eth", "max_total_eth"))
    funding = FundingConfig(
        safety_factor=_number(funding_doc["safety_factor"], f"{label}.funding.safety_factor", minimum=1.0, maximum=10.0),
        owner_reserve_eth=_number(funding_doc["owner_reserve_eth"], f"{label}.funding.owner_reserve_eth", minimum=0.0),
        max_per_account_eth=_number(funding_doc["max_per_account_eth"], f"{label}.funding.max_per_account_eth",
                                    positive=True),
        max_total_eth=_number(funding_doc["max_total_eth"], f"{label}.funding.max_total_eth", positive=True),
    )
    for key in ("owner_reserve_eth", "max_per_account_eth", "max_total_eth"):
        _eth(funding_doc[key], f"{label}.funding.{key}")
    if hard.max_funding_wei is not None and funding.max_total_wei > hard.max_funding_wei:
        raise ConfigError(f"{label}.funding.max_total_eth: acima do teto máximo do código ({hard.max_funding_wei} wei)")
    if funding.max_per_account_wei > funding.max_total_wei:
        raise ConfigError(f"{label}.funding.max_per_account_eth: maior que funding.max_total_eth")

    timing_doc = _mapping(doc["timing"], f"{label}.timing",
                          required=("receipt_poll_ms", "receipt_timeout_s", "rebroadcast_after_s", "finality_wait_s"))
    timing = TimingConfig(
        receipt_poll_ms=_number(timing_doc["receipt_poll_ms"], f"{label}.timing.receipt_poll_ms", positive=True),
        receipt_timeout_s=_number(timing_doc["receipt_timeout_s"], f"{label}.timing.receipt_timeout_s", positive=True),
        rebroadcast_after_s=_number(timing_doc["rebroadcast_after_s"], f"{label}.timing.rebroadcast_after_s",
                                    positive=True),
        finality_wait_s=_number(timing_doc["finality_wait_s"], f"{label}.timing.finality_wait_s", positive=True),
    )
    replacement_doc = _mapping(doc["replacement"], f"{label}.replacement", required=("auto", "bump_percent"))
    replacement = ReplacementConfig(
        auto=_int(replacement_doc["auto"], f"{label}.replacement.auto", minimum=0, maximum=1),
        bump_percent=_number(replacement_doc["bump_percent"], f"{label}.replacement.bump_percent",
                             minimum=_MIN_BUMP_PERCENT, maximum=100.0),
    )
    check_gas_table(name, gas, fees, caps)
    data = {
        "role": role, "chain_id": chain_id, "slot_seconds": slot, "expected_rules": rules, "explorer": explorer,
        "endpoints": endpoints_data, "fees": _plain(fees_doc),
        "gas": {"margin": gas_doc["margin"], "transfer_margin": gas_doc["transfer_margin"],
                "limit_source": limit_source, "expected": dict(gas.expected), "ceilings": dict(gas.ceilings)},
        "caps": _plain(caps_doc), "funding": _plain(funding_doc), "timing": _plain(timing_doc),
        "replacement": _plain(replacement_doc),
    }
    return NetworkConfig(
        name=name, role=role, chain_id=chain_id, slot_seconds=slot, expected_rules=rules, explorer=explorer,
        endpoints=endpoints, fees=fees, gas=gas, caps=caps, funding=funding, timing=timing,
        replacement=replacement, data=MappingProxyType(data),
    )


def _parse_campaign(value: Any, wallet: WalletConfig) -> tuple[CampaignConfig, dict]:
    label = "campaign"
    doc = _mapping(value, label, required=(
        "seed", "users_per_session", "warmup_users", "session_times_utc", "start_tolerance_min", "session_days",
        "spare_sessions", "holder_fraction", "pause", "read_samples", "gas_variants", "negative_probes",
        "tip_arms_gwei", "bursts"))
    times = tuple(_str(item, f"{label}.session_times_utc[{i}]")
                  for i, item in enumerate(_list(doc["session_times_utc"], f"{label}.session_times_utc")))
    if not times:
        raise ConfigError(f"{label}.session_times_utc: lista vazia")
    for i, text in enumerate(times):
        if not _TIME_RE.match(text):
            raise ConfigError(f"{label}.session_times_utc[{i}]: use HH:MM (UTC)")
    if len(set(times)) != len(times):
        raise ConfigError(f"{label}.session_times_utc: horário repetido")
    pause = _mapping(doc["pause"], f"{label}.pause", required=("low_s", "high_s"))
    low = _number(pause["low_s"], f"{label}.pause.low_s", minimum=0.0)
    high = _number(pause["high_s"], f"{label}.pause.high_s", minimum=0.0, maximum=600.0)
    if high <= low:
        raise ConfigError(f"{label}.pause: high_s tem de ser maior que low_s")
    variants = _mapping(doc["gas_variants"], f"{label}.gas_variants", required=("samples",))
    arms = tuple(_number(item, f"{label}.tip_arms_gwei[{i}]", positive=True)
                 for i, item in enumerate(_list(doc["tip_arms_gwei"], f"{label}.tip_arms_gwei")))
    for i, item in enumerate(doc["tip_arms_gwei"]):
        _gwei(item, f"{label}.tip_arms_gwei[{i}]")
    if len(set(arms)) != len(arms):
        raise ConfigError(f"{label}.tip_arms_gwei: braço repetido")
    bursts = _mapping(doc["bursts"], f"{label}.bursts",
                      required=("enabled", "senders", "per_sender", "operation", "max_per_network"))
    cfg = CampaignConfig(
        seed=_int(doc["seed"], f"{label}.seed", minimum=0, maximum=2**63 - 1),
        users_per_session=_int(doc["users_per_session"], f"{label}.users_per_session", minimum=1, maximum=1000),
        warmup_users=_int(doc["warmup_users"], f"{label}.warmup_users", minimum=0, maximum=10),
        session_times_utc=times,
        start_tolerance_min=_int(doc["start_tolerance_min"], f"{label}.start_tolerance_min", minimum=0, maximum=180),
        session_days=_int(doc["session_days"], f"{label}.session_days", minimum=1, maximum=30),
        spare_sessions=_int(doc["spare_sessions"], f"{label}.spare_sessions", minimum=0, maximum=20),
        holder_fraction=_number(doc["holder_fraction"], f"{label}.holder_fraction", minimum=0.0, maximum=1.0),
        pause_low_s=low,
        pause_high_s=high,
        read_samples=_int(doc["read_samples"], f"{label}.read_samples", minimum=0, maximum=10_000),
        gas_variant_samples=_int(variants["samples"], f"{label}.gas_variants.samples", minimum=1, maximum=100),
        negative_probes=_bool(doc["negative_probes"], f"{label}.negative_probes"),
        tip_arms_gwei=arms,
        bursts_enabled=_bool(bursts["enabled"], f"{label}.bursts.enabled"),
        burst_senders=_int(bursts["senders"], f"{label}.bursts.senders", minimum=1, maximum=len(wallet.operator_indices)),
        burst_per_sender=_int(bursts["per_sender"], f"{label}.bursts.per_sender", minimum=1,
                              maximum=_MAX_PENDING_PER_ACCOUNT),
        burst_operation=_str(bursts["operation"], f"{label}.bursts.operation", choices=("logVerification",)),
        burst_max_per_network=_int(bursts["max_per_network"], f"{label}.bursts.max_per_network", minimum=0, maximum=10),
    )
    return cfg, _plain(doc)


_EXCLUSION_KEYS: Final[tuple[str, ...]] = (
    "X1_censor_s", "X3_finality_gap_blocks", "X3_missed_slot_factor", "X3_rpc_error_rate", "X3_resume_gap_s",
    "X7_gap_flag_s", "X7_gap_exclude_s", "X7_clock_jump_s",
)


def _parse_exclusions(value: Any) -> tuple[Mapping[str, float], dict]:
    doc = _mapping(value, "exclusions", required=_EXCLUSION_KEYS)
    out = {key: _number(doc[key], f"exclusions.{key}", positive=True) for key in _EXCLUSION_KEYS}
    if out["X3_rpc_error_rate"] >= 1.0:
        raise ConfigError("exclusions.X3_rpc_error_rate: deve ser uma fração menor que 1")
    if out["X7_gap_exclude_s"] < out["X7_gap_flag_s"]:
        raise ConfigError("exclusions.X7_gap_exclude_s: não pode ser menor que X7_gap_flag_s")
    return MappingProxyType(out), _plain(doc)


def _parse_analysis(value: Any) -> tuple[AnalysisConfig, dict]:
    doc = _mapping(value, "analysis", required=("n_boot", "ci_level", "bootstrap_seed"))
    level = _number(doc["ci_level"], "analysis.ci_level", positive=True)
    if level >= 1.0:
        raise ConfigError("analysis.ci_level: deve estar entre 0 e 1")
    cfg = AnalysisConfig(
        n_boot=_int(doc["n_boot"], "analysis.n_boot", minimum=100, maximum=10_000_000),
        ci_level=level,
        bootstrap_seed=_int(doc["bootstrap_seed"], "analysis.bootstrap_seed", minimum=0),
    )
    return cfg, _plain(doc)


def _parse_local(value: Any, networks: Mapping[str, NetworkConfig]) -> tuple[LocalControlConfig, dict]:
    doc = _mapping(value, "local_control", required=("port", "inherit", "degree0", "arms"))
    port = _int(doc["port"], "local_control.port", minimum=1024, maximum=65535)
    if port in (8545, 8546, 8547):
        raise ConfigError("local_control.port: 8545 a 8547 são do MVP, do E2 e da aplicação (use 8549)")
    inherit = _str(doc["inherit"], "local_control.inherit")
    if inherit not in networks:
        raise ConfigError(f"local_control.inherit: rede {inherit!r} não configurada")
    arms: list[LocalArm] = []
    for i, item in enumerate(_list(doc["arms"], "local_control.arms")):
        where = f"local_control.arms[{i}]"
        arm = _mapping(item, where, required=("name", "signer", "mining", "receipt_poll_ms", "users"),
                       optional=("block_time_ms", "optional"))
        name = _str(arm["name"], f"{where}.name")
        if not _NAME_RE.match(name):
            raise ConfigError(f"{where}.name: use letras minúsculas, dígitos, '_' ou '-'")
        mining = _str(arm["mining"], f"{where}.mining", choices=("auto", "interval"))
        block_time = arm.get("block_time_ms")
        if mining == "interval":
            if block_time is None:
                raise ConfigError(f"{where}.block_time_ms: obrigatório com mining: interval")
            block_time = _int(block_time, f"{where}.block_time_ms", minimum=1, maximum=600_000)
        elif block_time is not None:
            raise ConfigError(f"{where}.block_time_ms: só com mining: interval")
        arms.append(LocalArm(
            name=name,
            signer=_str(arm["signer"], f"{where}.signer", choices=("signed", "unlocked")),
            mining=mining,
            receipt_poll_ms=_number(arm["receipt_poll_ms"], f"{where}.receipt_poll_ms", positive=True),
            users=_int(arm["users"], f"{where}.users", minimum=1, maximum=10_000),
            block_time_ms=block_time,
            optional=_bool(arm.get("optional", False), f"{where}.optional"),
        ))
    if not arms:
        raise ConfigError("local_control.arms: lista vazia")
    if len({a.name for a in arms}) != len(arms):
        raise ConfigError("local_control.arms: nome de braço repetido")
    cfg = LocalControlConfig(port=port, inherit=inherit, degree0=_bool(doc["degree0"], "local_control.degree0"),
                             arms=tuple(arms))
    return cfg, _plain(doc)


_TOP_KEYS: Final[tuple[str, ...]] = (
    "schema", "paths", "wallet", "mainnet_probe_urls", "private_rpc_network", "rpc", "networks", "campaign",
    "exclusions", "analysis", "local_control",
)


def parse_config(document: Any, *, source: Path | None = None, root: Path | str | None = None) -> TestnetConfig:
    """Valida um documento já carregado (mapeamento) e devolve a configuração.

    ``root`` é a raiz do repositório para resolver os caminhos; sem ela, ``IRISAUTH_ROOT`` (ou a
    pasta acima de ``src/``), resolvida nesta chamada.
    """
    doc = _mapping(document, "configuração", required=_TOP_KEYS)
    if doc["schema"] != CONFIG_SCHEMA:
        raise ConfigError(f"schema: esperado {CONFIG_SCHEMA!r}")
    paths, paths_data = _parse_paths(doc["paths"])
    wallet, wallet_data = _parse_wallet(doc["wallet"])
    probes, probes_data = _parse_probe_urls(doc["mainnet_probe_urls"])
    rpc, rpc_data = _parse_rpc(doc["rpc"])
    networks_doc = doc["networks"]
    if not isinstance(networks_doc, Mapping) or not networks_doc:
        raise ConfigError("networks: esperado um mapeamento com pelo menos uma rede")
    ctx = _Ctx()
    networks = {str(name): _parse_network(str(name), value, ctx) for name, value in networks_doc.items()}
    principals = [n.name for n in networks.values() if n.role == "principal"]
    if len(principals) > 1:
        raise ConfigError(f"networks: mais de uma rede principal ({principals})")
    private = doc["private_rpc_network"]
    if private is not None:
        private = _str(private, "private_rpc_network")
        if private not in networks:
            raise ConfigError(f"private_rpc_network: rede {private!r} não configurada")
    campaign, campaign_data = _parse_campaign(doc["campaign"], wallet)
    exclusions, exclusions_data = _parse_exclusions(doc["exclusions"])
    analysis, analysis_data = _parse_analysis(doc["analysis"])
    local, local_data = _parse_local(doc["local_control"], networks)
    data = {
        "schema": CONFIG_SCHEMA, "paths": paths_data, "wallet": wallet_data, "mainnet_probe_urls": probes_data,
        "private_rpc_network": private, "rpc": rpc_data,
        "networks": {name: dict(net.data) for name, net in networks.items()},
        "campaign": campaign_data, "exclusions": exclusions_data, "analysis": analysis_data, "local_control": local_data,
    }
    data = json.loads(canonical_json(data))  # só tipos de JSON, cópia independente
    resolved_root = Path(root).expanduser().resolve() if root is not None else _repo_root()
    return TestnetConfig(
        schema=CONFIG_SCHEMA, paths=paths, wallet=wallet, mainnet_probe_urls=probes, private_rpc_network=private,
        rpc=rpc, networks=MappingProxyType(networks), campaign=campaign, exclusions=exclusions, analysis=analysis,
        local_control=local, data=MappingProxyType(data), source=source, root=resolved_root,
    )


def load_config(path: str | os.PathLike[str] | None = None, *, root: Path | str | None = None) -> TestnetConfig:
    """Lê e valida ``configs/testnet.yaml`` (ou ``path``); levanta ``ConfigError`` se algo estiver fora.

    Sem ``path``, lê :func:`default_config_path` (a árvore de código em uso, que na cópia congelada
    é a cópia). Os caminhos de dados são resolvidos pela raiz do repositório (``root`` ou
    ``IRISAUTH_ROOT``), nunca pelo diretório corrente.
    """
    target = Path(path).expanduser() if path is not None else default_config_path()
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"configuração não encontrada: {target}") from None
    except OSError as exc:
        raise ConfigError(f"configuração ilegível: {target} ({type(exc).__name__})") from None
    if _HEX64_RE.search(text):
        raise ConfigError(
            f"{target.name}: contém cadeia de 64 hexadecimais (parece chave ou hash); marcos ficam no código "
            "e segredos só em secrets/testnet.env")
    try:
        document = yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - SafeLoader estrito
    except ConfigError:
        raise
    except yaml.YAMLError as exc:
        raise ConfigError(f"{target.name}: YAML inválido ({type(exc).__name__})") from None
    return parse_config(document, source=target.resolve(), root=root)


# ---------------------------------------------------------------------------- adendo
def _dotted_get(data: Mapping[str, Any], key: str) -> Any:
    node: Any = data
    for part in key.split("."):
        node = node[part]
    return node


def _dotted_set(data: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    node = data
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def addendum_path(cfg: TestnetConfig, network: str) -> Path:
    """``<results>/<rede>/ADENDO.json``."""
    return cfg.network_dir(network) / ADDENDUM_NAME


def _check_override_value(network: NetworkConfig, key: str, value: Any) -> Any:
    label = f"adendo de {network.name}: {key}"
    if key == "gas.limit_source":
        return _str(value, label, choices=("estimate", "ceiling"))
    if key.startswith("gas.expected.") or key.startswith("gas.ceilings."):
        return _int(value, label, minimum=1, maximum=TX_GAS_LIMIT_CAP)
    if key == "fees.priority_gwei":
        rule = PRIORITY_OVERRIDE_RULES.get(network.name)
        new = _decimal(value, label)
        base = _decimal(network.fees.priority_gwei, label)
        if rule is None or base != rule[0] or new != rule[1]:
            allowed = {name: f"{a} -> {b}" for name, (a, b) in PRIORITY_OVERRIDE_RULES.items()}
            raise ConfigError(
                f"{label}: a gorjeta só muda nos dois casos registrados antes ({allowed}); aqui seria {base} -> {new}")
        return _number(value, label, minimum=0.0)
    # caps.* e funding.*: ETH, positivo
    _eth(value, label)
    return _number(value, label, positive=True)


def apply_overrides(base: NetworkConfig, overrides: Mapping[str, Any]) -> tuple[NetworkConfig, tuple[str, ...]]:
    """Aplica sobreposições da lista fechada sobre a rede do YAML e revalida tudo.

    Devolve a rede efetiva e as chaves que de fato mudaram (em ordem alfabética). Chave fora de
    ``ADDENDUM_KEYS``, valor de tipo errado, teto acima de ``HARD_CAPS`` ou tabela de gás que viole
    :func:`check_gas_table` é ``ConfigError``.
    """
    if not isinstance(overrides, Mapping):
        raise ConfigError(f"adendo de {base.name}: 'overrides' deve ser um mapeamento")
    unknown = sorted(str(k) for k in overrides if k not in ADDENDUM_KEYS)
    if unknown:
        raise ConfigError(f"adendo de {base.name}: chave fora da lista fechada {unknown} (2.5)")
    data = copy.deepcopy(dict(base.data))
    changed = []
    for key in sorted(overrides):
        value = _check_override_value(base, key, overrides[key])
        if _dotted_get(data, key) != value:
            changed.append(key)
        _dotted_set(data, key, value)
    effective = _parse_network(base.name, data, _Ctx(from_addendum=True))
    return effective, tuple(changed)


def _check_record(record: Any, label: str) -> dict[str, Any]:
    from eth_utils import is_checksum_address

    doc = _mapping(record, f"{label}.record", required=(), optional=sorted(ADDENDUM_RECORD_KEYS))
    for key in ("owner", "contract"):
        if key in doc and doc[key] is not None:
            value = doc[key]
            if not isinstance(value, str) or not _ADDRESS_RE.match(value) or not is_checksum_address(value):
                raise ConfigError(f"{label}.record.{key}: esperado endereço com checksum")
    if "ownerSource" in doc and doc["ownerSource"] is not None:
        _str(doc["ownerSource"], f"{label}.record.ownerSource", choices=("private_key", "mnemonic"))
    if "deploymentSha256" in doc and doc["deploymentSha256"] is not None:
        value = doc["deploymentSha256"]
        if not isinstance(value, str) or not _SHA256_RE.match(value):
            raise ConfigError(f"{label}.record.deploymentSha256: esperado SHA-256 em hexadecimal minúsculo")
    if "gasMeasured" in doc:
        measured = doc["gasMeasured"]
        if not isinstance(measured, Mapping):
            raise ConfigError(f"{label}.record.gasMeasured: esperado mapeamento")
        for name, item in measured.items():
            item_doc = _mapping(item, f"{label}.record.gasMeasured.{name}", required=("max", "n"),
                                optional=("min", "values"))
            for sub in ("max", "n", "min"):
                if sub in item_doc:
                    _int(item_doc[sub], f"{label}.record.gasMeasured.{name}.{sub}", minimum=0)
            for i, v in enumerate(item_doc.get("values", [])):
                _int(v, f"{label}.record.gasMeasured.{name}.values[{i}]", minimum=0)
    if "notes" in doc and doc["notes"] is not None:
        _str(doc["notes"], f"{label}.record.notes")
    return _plain(doc)


def validate_addendum(document: Any, cfg: TestnetConfig, network: str) -> tuple[NetworkConfig, tuple[str, ...], dict]:
    """Confere um adendo (já lido) contra a configuração; devolve (rede efetiva, chaves mudadas, registro).

    Regras: esquema e chaves de topo fechados; ``network`` e ``chainId`` da própria rede;
    ``configSha256`` igual ao da configuração do YAML em uso (adendo feito para outra configuração
    é recusa); cada sobreposição na lista fechada, com justificativa não vazia; registro só com
    os campos de ``ADDENDUM_RECORD_KEYS``.
    """
    base = cfg.network(network)
    label = f"adendo de {network}"
    doc = _mapping(document, label, required=("schema", "network", "chainId", "configSha256", "overrides",
                                              "justifications", "record"),
                   optional=sorted(_ADDENDUM_TOP_KEYS - {"schema", "network", "chainId", "configSha256", "overrides",
                                                         "justifications", "record"}))
    if doc["schema"] != ADDENDUM_SCHEMA:
        raise ConfigError(f"{label}: schema diferente de {ADDENDUM_SCHEMA!r}")
    if doc["network"] != network or doc["chainId"] != base.chain_id:
        raise ConfigError(f"{label}: o adendo é de outra rede ({doc['network']!r}, chain ID {doc['chainId']!r})")
    if doc["configSha256"] != cfg.config_sha256():
        raise ConfigError(
            f"{label}: configSha256 do adendo diferente da configuração do YAML em uso (YAML editado depois do "
            "adendo?): a configuração só muda pelo adendo")
    overrides = doc["overrides"]
    justifications = doc["justifications"]
    if not isinstance(justifications, Mapping):
        raise ConfigError(f"{label}: 'justifications' deve ser um mapeamento")
    extra = sorted(set(justifications) - set(overrides if isinstance(overrides, Mapping) else {}))
    if extra:
        raise ConfigError(f"{label}: justificativa para chave não sobreposta {extra}")
    for key in (overrides if isinstance(overrides, Mapping) else {}):
        text = justifications.get(key)
        if not isinstance(text, str) or not text.strip():
            raise ConfigError(f"{label}: sobreposição {key!r} sem justificativa")
    effective, changed = apply_overrides(base, overrides)
    record = _check_record(doc["record"], label)
    return effective, changed, record


def load_addendum(path: str | os.PathLike[str]) -> tuple[dict[str, Any], str]:
    """Lê ``ADENDO.json`` e confere ``ADENDO.sha256`` ao lado; devolve (documento, sha256).

    Adendo sem ``ADENDO.sha256``, ou com hash divergente, é ``ConfigError``.
    """
    target = Path(path)
    sha_path = target.with_name(ADDENDUM_SHA_NAME)
    digest = sha256_file(target)
    try:
        recorded = sha_path.read_text(encoding="utf-8").split()
    except FileNotFoundError:
        raise ConfigError(f"{target.name} sem {ADDENDUM_SHA_NAME} ao lado: adendo não conferível") from None
    if not recorded or recorded[0] != digest:
        raise ConfigError(f"{target.name}: sha256 diferente do gravado em {ADDENDUM_SHA_NAME} (arquivo alterado)")
    try:
        document = json.loads(target.read_text(encoding="utf-8"))
    except ValueError:
        raise ConfigError(f"{target.name}: JSON inválido") from None
    return document, digest


def resolve(cfg: TestnetConfig, network: str) -> ResolvedNetwork:
    """Configuração efetiva da rede: o YAML com ``<results>/<rede>/ADENDO.json`` por cima, se existir.

    É o único lugar em que o adendo é aplicado. Adendo com chave fora da lista fechada, valor que
    viole as regras do leitor ou ``HARD_CAPS``, ``ADENDO.sha256`` divergente ou ``configSha256``
    de outra configuração é ``ConfigError`` (código 2).
    """
    base = cfg.network(network)
    path = addendum_path(cfg, network)
    if not path.exists():
        return ResolvedNetwork(network=base, base=base, overridden=(), addendum=None, addendum_path=path,
                               addendum_sha256=None, record=MappingProxyType({}))
    document, digest = load_addendum(path)
    effective, changed, record = validate_addendum(document, cfg, network)
    return ResolvedNetwork(network=effective, base=base, overridden=changed,
                           addendum=MappingProxyType(dict(document)), addendum_path=path,
                           addendum_sha256=digest, record=MappingProxyType(record))
