"""Redes permitidas, travas de rede e política de taxas da etapa em testnet pública.

Este módulo é a parte "que só restringe" da camada blockchain em rede pública: tudo o que
decide ONDE uma transação pode ir e QUANTO ela pode custar fica aqui, em constantes do
código, e a configuração (``configs/testnet.yaml``) nunca passa delas.

- ``ALLOWED_CHAIN_IDS``: as três únicas cadeias em que o projeto envia transações
  (Hardhat local, Hoodi e Sepolia). ``MAINNET_CHAIN_IDS`` são recusadas com mensagem própria.
- ``PINNED_CHECKPOINTS``: marcos de bloco (altura, hash) conferidos em três operadores em
  12/11/2026; pegam cadeia sem relação com a rede e erro de configuração.
- ``HARD_CAPS``: tetos máximos por rede para taxa por gás, total de taxas e abastecimento.
- ``assert_endpoint_url``: regra de URL de produção (``https`` obrigatório; ``http`` só para
  o host literal ``127.0.0.1`` ou ``::1``).
- ``FeePolicy``: taxas EIP-1559 com gorjeta fixa de configuração e teto por gás.
- ``rule_fingerprint`` e ``rules_name``: campos de REGRA do cabeçalho (Osaka ou Amsterdam),
  usados para estratificar as medições; limite de gás do bloco não entra.

O módulo é puro (só biblioteca padrão), não lê arquivo nem variável de ambiente e não importa
``irisauth.config``. Nenhuma mensagem de erro contém a URL completa de um ponto RPC: só o que
``redact_url`` devolve (esquema, host e porta).

Exemplo:
    from irisauth.chain.networks import FeePolicy, assert_chain_allowed, assert_endpoint_url
    assert_chain_allowed(560048, expected=560048)
    assert_endpoint_url("https://ethereum-hoodi-rpc.publicnode.com")
    policy = FeePolicy.from_gwei(priority_gwei=1.0, untimed_priority_gwei=0.3, max_fee_cap_gwei=5.0)
    max_fee, tip = policy.fees(base_fee_wei=1_050_000_000)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from types import MappingProxyType
from typing import Any, ClassVar, Final, Mapping, NamedTuple
from urllib.parse import urlsplit

__all__ = [
    "LOCAL_CHAIN_ID",
    "HOODI_CHAIN_ID",
    "SEPOLIA_CHAIN_ID",
    "ALLOWED_CHAIN_IDS",
    "MAINNET_CHAIN_IDS",
    "NETWORK_NAMES",
    "PINNED_CHECKPOINTS",
    "HARD_CAPS",
    "TX_GAS_LIMIT_CAP",
    "WEI_PER_GWEI",
    "WEI_PER_ETH",
    "HardCap",
    "SafetyRefusal",
    "FeeCapExceeded",
    "BudgetExceeded",
    "ContractStateMismatch",
    "Fees",
    "FeePolicy",
    "assert_chain_allowed",
    "assert_endpoint_url",
    "assert_within_hard_caps",
    "calldata_cost",
    "eth_to_wei",
    "gwei_to_wei",
    "hard_cap",
    "network_name",
    "next_base_fee_bound",
    "redact_url",
    "rule_fingerprint",
    "rules_name",
]

WEI_PER_GWEI: Final[int] = 10**9
WEI_PER_ETH: Final[int] = 10**18

#: Nó Hardhat local (controles e testes).
LOCAL_CHAIN_ID: Final[int] = 31337
#: Hoodi, rede principal da campanha (regras de gás de Osaka em 12/11/2026).
HOODI_CHAIN_ID: Final[int] = 560048
#: Sepolia, rede secundária (regras de Amsterdam desde 06/10/2026).
SEPOLIA_CHAIN_ID: Final[int] = 11155111

#: Únicas cadeias em que o projeto envia transações. A configuração só restringe: nenhuma
#: chave de YAML, variável de ambiente ou argumento acrescenta um chain ID a esta lista.
ALLOWED_CHAIN_IDS: Final[frozenset[int]] = frozenset({LOCAL_CHAIN_ID, HOODI_CHAIN_ID, SEPOLIA_CHAIN_ID})

#: Redes com valor real, recusadas com mensagem própria antes da lista de permitidas:
#: Ethereum, OP Mainnet, BNB, Gnosis, Polygon, Fantom, zkSync Era, Polygon zkEVM, Mantle, Base,
#: Arbitrum One, Arbitrum Nova, Avalanche C, Linea, Blast e Scroll.
MAINNET_CHAIN_IDS: Final[frozenset[int]] = frozenset(
    {1, 10, 56, 100, 137, 250, 324, 1101, 5000, 8453, 42161, 42170, 43114, 59144, 81457, 534352}
)

#: Nome curto de cada rede permitida (o mesmo usado em ``configs/testnet.yaml`` e nas pastas).
NETWORK_NAMES: Final[Mapping[int, str]] = MappingProxyType(
    {LOCAL_CHAIN_ID: "local", HOODI_CHAIN_ID: "hoodi", SEPOLIA_CHAIN_ID: "sepolia"}
)

#: Marcos fixados (altura, hash do bloco), idênticos em PublicNode, ethPandaOps e Tenderly em
#: 12/11/2026, 01:29 UTC. O bloco 0 da Sepolia não entra: o ponto de envio alterna servidores
#: e parte deles não serve o histórico antigo. O nó local não tem marco (o gênese do Hardhat
#: depende da configuração do nó).
PINNED_CHECKPOINTS: Final[Mapping[int, tuple[tuple[int, str], ...]]] = MappingProxyType(
    {
        HOODI_CHAIN_ID: (
            (0, "0xbbe312868b376a3001692a646dd2d7d1e4406380dfd86b98aa8a34d1557c971b"),
            (3_900_000, "0xdad132ca11e06ec392fc248059b7029851e807333bddc4c74136e074d9ac4675"),
        ),
        SEPOLIA_CHAIN_ID: (
            (11_856_337, "0xa03f956aeb69d3fa234d9894c4309f4bb089cca9b6440cb45066c9ba39222588"),
            (12_000_000, "0x71fb284b7df5f012bf6a9092457694c344a0f150098f122b4180fa452107bfcf"),
        ),
        LOCAL_CHAIN_ID: (),
    }
)

#: Limite de gás por transação desde Osaka (EIP-7825): 2^24.
TX_GAS_LIMIT_CAP: Final[int] = 16_777_216

_LOOPBACK_LITERALS: Final[frozenset[str]] = frozenset({"127.0.0.1", "::1"})
#: Tamanho máximo do caminho de uma URL versionada (YAML): acima disso parece chave de acesso.
_VERSIONED_PATH_MAX: Final[int] = 16


# ---------------------------------------------------------------------------- erros
class SafetyRefusal(RuntimeError):
    """Recusa de segurança: nada é assinado nem enviado. Código de saída 2 na linha de comando."""

    exit_code: ClassVar[int] = 2


class FeeCapExceeded(SafetyRefusal):
    """A taxa por gás necessária passa do teto (da política ou do código)."""


class BudgetExceeded(SafetyRefusal):
    """O gasto (taxas ou abastecimento) passa do teto (da configuração ou do código)."""


class ContractStateMismatch(SafetyRefusal):
    """Nonce, dona ou estado do contrato divergem do diário ou do registro de implantação."""


# ---------------------------------------------------------------------------- tetos máximos
@dataclass(frozen=True)
class HardCap:
    """Tetos máximos de uma rede, fixados no código (``None`` = sem teto, só no nó local).

    Attributes:
        max_fee_per_gas_wei: maior ``maxFeePerGas`` que qualquer transação pode levar.
        max_total_fee_wei: maior soma de taxas (confirmadas mais reservadas) da campanha.
        max_funding_wei: maior soma de transferências internas (abastecimento) da campanha.
    """

    max_fee_per_gas_wei: int | None
    max_total_fee_wei: int | None
    max_funding_wei: int | None


#: Tetos máximos por rede. Hoodi: 20 gwei por gás, 1,0 ETH de taxas e 1,0 ETH de abastecimento.
#: Sepolia: 5 gwei, 0,3 ETH e 0,3 ETH. Nó local: sem teto. O YAML e o adendo não passam deles.
HARD_CAPS: Final[Mapping[int, HardCap]] = MappingProxyType(
    {
        HOODI_CHAIN_ID: HardCap(20 * WEI_PER_GWEI, 1 * WEI_PER_ETH, 1 * WEI_PER_ETH),
        SEPOLIA_CHAIN_ID: HardCap(5 * WEI_PER_GWEI, 3 * WEI_PER_ETH // 10, 3 * WEI_PER_ETH // 10),
        LOCAL_CHAIN_ID: HardCap(None, None, None),
    }
)


def _as_chain_id(chain_id: Any) -> int:
    if isinstance(chain_id, bool) or not isinstance(chain_id, int):
        raise SafetyRefusal(f"chain ID inválido (esperado inteiro, veio {type(chain_id).__name__})")
    return chain_id


def assert_chain_allowed(chain_id: int, *, expected: int | None = None) -> None:
    """Levanta ``SafetyRefusal`` se ``chain_id`` não for uma das três cadeias permitidas.

    Mainnets conhecidas são recusadas primeiro, com mensagem própria. Com ``expected``, o chain
    ID também tem de ser exatamente o esperado (o da campanha, ou o que o operador confirmou).
    ``expected`` nunca amplia a lista: um valor esperado fora dela é recusado do mesmo jeito.
    """
    value = _as_chain_id(chain_id)
    if value in MAINNET_CHAIN_IDS:
        raise SafetyRefusal(
            f"chain ID {value} é de uma rede com valor real (mainnet): o projeto nunca assina nem envia para ela"
        )
    if value not in ALLOWED_CHAIN_IDS:
        raise SafetyRefusal(
            f"chain ID {value} fora da lista permitida {sorted(ALLOWED_CHAIN_IDS)}; a configuração só restringe"
        )
    if expected is not None:
        wanted = _as_chain_id(expected)
        if wanted != value:
            raise SafetyRefusal(f"chain ID {value} diferente do esperado ({wanted})")


def network_name(chain_id: int) -> str:
    """Nome curto da rede (``"hoodi"``, ``"sepolia"`` ou ``"local"``); recusa chain ID fora da lista."""
    assert_chain_allowed(chain_id)
    return NETWORK_NAMES[chain_id]


def hard_cap(chain_id: int) -> HardCap:
    """Tetos máximos da rede; recusa chain ID fora da lista permitida."""
    assert_chain_allowed(chain_id)
    return HARD_CAPS[chain_id]


def assert_within_hard_caps(
    chain_id: int,
    *,
    max_fee_per_gas_wei: int | None = None,
    total_fee_wei: int | None = None,
    funding_wei: int | None = None,
) -> None:
    """Confere valores (da configuração, do adendo ou de uma transação) contra ``HARD_CAPS``.

    Levanta ``FeeCapExceeded`` para a taxa por gás e ``BudgetExceeded`` para os outros dois.
    Valores negativos são recusados. ``None`` significa "não conferir este item".
    """
    cap = hard_cap(chain_id)
    checks = (
        ("taxa por gás", max_fee_per_gas_wei, cap.max_fee_per_gas_wei, FeeCapExceeded),
        ("total de taxas", total_fee_wei, cap.max_total_fee_wei, BudgetExceeded),
        ("abastecimento", funding_wei, cap.max_funding_wei, BudgetExceeded),
    )
    for label, value, limit, error in checks:
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SafetyRefusal(f"{label}: valor inválido (esperado inteiro não negativo, em wei)")
        if limit is not None and value > limit:
            raise error(
                f"{label} de {value} wei acima do teto máximo de {limit} wei da rede {NETWORK_NAMES[chain_id]} "
                "(fixado no código; a configuração não passa dele)"
            )


# ---------------------------------------------------------------------------- URLs
def redact_url(url: str) -> str:
    """Devolve só ``esquema://host[:porta]``: sem credencial, caminho, consulta nem fragmento.

    É a única forma em que uma URL de ponto RPC pode aparecer em log, diário, exceção ou saída
    (a chave de acesso de um provedor costuma ir no caminho). URL ilegível vira ``<url inválida>``.
    """
    try:
        parts = urlsplit(str(url).strip())
        host = parts.hostname
        port = parts.port
    except ValueError:
        return "<url inválida>"
    if not parts.scheme or not host:
        return "<url inválida>"
    shown = f"[{host}]" if ":" in host else host
    return f"{parts.scheme.lower()}://{shown}" + (f":{port}" if port is not None else "")


def assert_endpoint_url(url: str, *, versioned: bool = False) -> None:
    """Regra de URL de produção para pontos RPC; levanta ``SafetyRefusal`` se a URL não servir.

    - ``https`` é obrigatório;
    - ``http`` só é aceito quando o host é o literal ``127.0.0.1`` ou ``::1`` (controles locais e
      servidor falso dos testes). ``http://localhost`` é recusado, como qualquer nome resolvível:
      o arquivo de hosts ou o DNS podem desviá-lo;
    - credencial na URL (``usuário:senha@``) é recusada em qualquer esquema.

    Um ponto em loopback não ganha confiança por isso: tem de responder o chain ID da rede e os
    marcos fixados, e a carteira continua assinando só para esse chain ID.

    Com ``versioned=True`` (URL escrita em arquivo versionado, como o YAML) valem ainda: sem
    consulta, sem fragmento e caminho de até 16 caracteres. URL com chave de acesso só pode vir
    de ``secrets/testnet.env``. A mensagem de erro nunca traz a URL, só ``redact_url``.
    """
    if not isinstance(url, str) or not url:
        raise SafetyRefusal("URL de ponto RPC vazia ou de tipo inválido")
    if url != url.strip() or any(ch.isspace() or ord(ch) < 0x20 or ch == "\\" for ch in url):
        raise SafetyRefusal("URL de ponto RPC com espaço, caractere de controle ou barra invertida")
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # noqa: B018 - a leitura valida a porta (levanta ValueError se não for número)
    except ValueError:
        raise SafetyRefusal("URL de ponto RPC ilegível") from None
    shown = redact_url(url)
    scheme = parts.scheme.lower()
    if "@" in parts.netloc:
        raise SafetyRefusal(f"URL de ponto RPC com credencial embutida ({shown}): recusada")
    if not host:
        raise SafetyRefusal("URL de ponto RPC sem host")
    if scheme == "http":
        if host not in _LOOPBACK_LITERALS:
            raise SafetyRefusal(
                f"URL de ponto RPC sem TLS ({shown}): http só é aceito para o host literal 127.0.0.1 ou ::1"
            )
    elif scheme != "https":
        raise SafetyRefusal(f"URL de ponto RPC com esquema não aceito ({shown}): use https")
    if versioned:
        if parts.query or parts.fragment:
            raise SafetyRefusal(f"URL versionada com consulta ou fragmento ({shown}): chave de acesso só em secrets/")
        if len(parts.path) > _VERSIONED_PATH_MAX:
            raise SafetyRefusal(f"URL versionada com caminho longo ({shown}): chave de acesso só em secrets/")


# ---------------------------------------------------------------------------- regras de gás
def rule_fingerprint(header: Mapping[str, Any]) -> dict[str, bool]:
    """Campos de REGRA de um cabeçalho de bloco, para estratificar medições.

    Só entram a presença de ``blockAccessListHash`` e de ``slotNumber`` (ausentes em Osaka,
    presentes em Amsterdam). Limite de gás do bloco, versão do cliente e taxa base são
    covariáveis e nunca entram: o limite da Sepolia teve vários valores no mesmo dia.
    """
    return {
        "has_block_access_list_hash": header.get("blockAccessListHash") is not None,
        "has_slot_number": header.get("slotNumber") is not None,
    }


def rules_name(fingerprint: Mapping[str, bool]) -> str:
    """Nome das regras de gás: ``"osaka"``, ``"amsterdam"`` ou ``"desconhecida"`` (combinação mista)."""
    has_bal = bool(fingerprint.get("has_block_access_list_hash"))
    has_slot = bool(fingerprint.get("has_slot_number"))
    if has_bal and has_slot:
        return "amsterdam"
    if not has_bal and not has_slot:
        return "osaka"
    return "desconhecida"


def calldata_cost(data_hex: str) -> tuple[int, int, int]:
    """Custo intrínseco do calldata: ``(bytes zero, bytes não zero, 4 * zero + 16 * não zero)``."""
    if not isinstance(data_hex, str):
        raise ValueError("calldata deve ser texto hexadecimal")
    text = data_hex[2:] if data_hex[:2] in ("0x", "0X") else data_hex
    try:
        data = bytes.fromhex(text)
    except ValueError:
        raise ValueError("calldata não é hexadecimal de comprimento par") from None
    zeros = data.count(0)
    nonzeros = len(data) - zeros
    return zeros, nonzeros, 4 * zeros + 16 * nonzeros


def next_base_fee_bound(base_fee_wei: int) -> int:
    """Maior taxa base possível no bloco seguinte: ``ceil(base * 9 / 8)`` (EIP-1559, +12,5%)."""
    base = int(base_fee_wei)
    if base < 0:
        raise ValueError("taxa base negativa")
    return (base * 9 + 7) // 8


# ---------------------------------------------------------------------------- unidades
def _to_wei(value: Any, unit: int, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"valor em {label} inválido")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"valor em {label} inválido") from None
    if not number.is_finite() or number < 0:
        raise ValueError(f"valor em {label} deve ser finito e não negativo")
    wei = number * unit
    if wei != wei.to_integral_value():
        raise ValueError(f"valor em {label} com mais casas do que o wei comporta")
    return int(wei)


def gwei_to_wei(value: int | float | str | Decimal) -> int:
    """Converte gwei em wei sem erro de ponto flutuante (``0.3`` vira ``300_000_000``)."""
    return _to_wei(value, WEI_PER_GWEI, "gwei")


def eth_to_wei(value: int | float | str | Decimal) -> int:
    """Converte ETH em wei sem erro de ponto flutuante (``0.45`` vira ``450_000_000_000_000_000``)."""
    return _to_wei(value, WEI_PER_ETH, "ETH")


# ---------------------------------------------------------------------------- taxas
class Fees(NamedTuple):
    """Taxas EIP-1559 de uma transação, na ordem dos parâmetros de ``Wallet.sign``."""

    max_fee_per_gas_wei: int
    max_priority_fee_per_gas_wei: int


@dataclass(frozen=True)
class FeePolicy:
    """Política de taxas de uma rede: gorjeta fixa de configuração e teto por gás.

    A gorjeta nunca é copiada do provedor (os percentis de ``eth_feeHistory`` mudam com o
    cliente). ``maxFeePerGas = min(teto, multiplicador * ceil(base * 9/8) + gorjeta)``.

    Attributes:
        priority_wei: gorjeta das transações cronometradas.
        untimed_priority_wei: gorjeta das demais (implantação, abastecimento, variantes).
        max_fee_cap_wei: teto de ``maxFeePerGas`` (``max_fee_cap_gwei`` do YAML).
        base_fee_multiplier: folga sobre a taxa base do bloco seguinte (2.0 no projeto).
    """

    priority_wei: int
    untimed_priority_wei: int
    max_fee_cap_wei: int
    base_fee_multiplier: float = 2.0

    def __post_init__(self) -> None:
        for name in ("priority_wei", "untimed_priority_wei", "max_fee_cap_wei"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} deve ser inteiro não negativo (wei)")
        if self.max_fee_cap_wei <= 0:
            raise ValueError("max_fee_cap_wei deve ser positivo")
        multiplier = float(self.base_fee_multiplier)
        if not math.isfinite(multiplier) or multiplier < 1.0:
            raise ValueError("base_fee_multiplier deve ser finito e pelo menos 1.0")
        if max(self.priority_wei, self.untimed_priority_wei) > self.max_fee_cap_wei:
            raise FeeCapExceeded("gorjeta de configuração acima do teto de taxa por gás da própria política")

    @classmethod
    def from_gwei(
        cls,
        *,
        priority_gwei: Any,
        untimed_priority_gwei: Any,
        max_fee_cap_gwei: Any,
        base_fee_multiplier: float = 2.0,
        chain_id: int | None = None,
    ) -> "FeePolicy":
        """Monta a política a partir dos valores em gwei do YAML; com ``chain_id``, confere ``HARD_CAPS``."""
        policy = cls(
            priority_wei=gwei_to_wei(priority_gwei),
            untimed_priority_wei=gwei_to_wei(untimed_priority_gwei),
            max_fee_cap_wei=gwei_to_wei(max_fee_cap_gwei),
            base_fee_multiplier=float(base_fee_multiplier),
        )
        if chain_id is not None:
            policy.assert_within_hard_cap(chain_id)
        return policy

    def assert_within_hard_cap(self, chain_id: int) -> None:
        """Levanta ``FeeCapExceeded`` se o teto da política passar do teto máximo da rede."""
        assert_within_hard_caps(chain_id, max_fee_per_gas_wei=self.max_fee_cap_wei)

    def fees(self, base_fee_wei: int, *, timed: bool = True, tip_wei: int | None = None) -> Fees:
        """Taxas de uma transação a partir da taxa base do cabeçalho ``latest``.

        Args:
            base_fee_wei: ``baseFeePerGas`` do último bloco visto.
            timed: transação cronometrada (usa ``priority_wei``) ou não (``untimed_priority_wei``).
            tip_wei: gorjeta de um braço do plano (degrau 3); quando dada, substitui a da classe.

        Returns:
            ``Fees(max_fee_per_gas_wei, max_priority_fee_per_gas_wei)``.

        Raises:
            FeeCapExceeded: se ``ceil(base * 9/8) + gorjeta`` passar do teto. Nada deve ser
                assinado nesse caso: o remetente espera um bloco e consulta de novo.
        """
        base = int(base_fee_wei)
        if base < 0:
            raise ValueError("taxa base negativa")
        if tip_wei is None:
            tip = self.priority_wei if timed else self.untimed_priority_wei
        else:
            if isinstance(tip_wei, bool) or not isinstance(tip_wei, int) or tip_wei < 0:
                raise ValueError("tip_wei deve ser inteiro não negativo (wei)")
            tip = tip_wei
        bound = next_base_fee_bound(base)
        if bound + tip > self.max_fee_cap_wei:
            raise FeeCapExceeded(
                f"taxa base do próximo bloco (até {bound} wei) mais gorjeta ({tip} wei) acima do teto "
                f"de {self.max_fee_cap_wei} wei por gás: nada é assinado"
            )
        padded = math.ceil(Fraction(str(float(self.base_fee_multiplier))) * bound)
        return Fees(min(self.max_fee_cap_wei, padded + tip), tip)
