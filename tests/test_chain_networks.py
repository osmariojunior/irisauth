"""Testes de ``irisauth.chain.networks``: redes permitidas, regra de URL, tetos e taxas.

São testes puros: nenhum usa rede, nó ou arquivo de segredos (o vigia de
``tests/testnet_guard.py`` fica ligado para garantir isso).
"""
from __future__ import annotations

import subprocess
import sys

import pytest

from irisauth.chain import networks
from irisauth.chain.networks import (
    ALLOWED_CHAIN_IDS,
    HARD_CAPS,
    MAINNET_CHAIN_IDS,
    PINNED_CHECKPOINTS,
    TX_GAS_LIMIT_CAP,
    WEI_PER_ETH,
    WEI_PER_GWEI,
    BudgetExceeded,
    ContractStateMismatch,
    FeeCapExceeded,
    FeePolicy,
    Fees,
    SafetyRefusal,
    assert_chain_allowed,
    assert_endpoint_url,
    assert_within_hard_caps,
    calldata_cost,
    eth_to_wei,
    gwei_to_wei,
    hard_cap,
    network_name,
    next_base_fee_bound,
    redact_url,
    rule_fingerprint,
    rules_name,
)
from testnet_guard import loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

FAKE_KEY = "chaveFalsa0123456789abcdef"


# ---------------------------------------------------------------------------- chain IDs
def test_allowed_chain_ids_are_exactly_the_three_networks():
    assert ALLOWED_CHAIN_IDS == frozenset({31337, 560048, 11155111})
    assert isinstance(ALLOWED_CHAIN_IDS, frozenset)  # imutável: nada acrescenta um chain ID em tempo de execução
    assert not (ALLOWED_CHAIN_IDS & MAINNET_CHAIN_IDS)
    for chain_id in (31337, 560048, 11155111):
        assert_chain_allowed(chain_id)
        assert_chain_allowed(chain_id, expected=chain_id)
    assert network_name(560048) == "hoodi"
    assert network_name(11155111) == "sepolia"
    assert network_name(31337) == "local"


def test_mainnets_are_refused_with_their_own_message():
    assert {1, 10, 56, 100, 137, 8453, 42161, 43114} <= MAINNET_CHAIN_IDS
    for chain_id in sorted(MAINNET_CHAIN_IDS):
        with pytest.raises(SafetyRefusal, match="mainnet"):
            assert_chain_allowed(chain_id)
        with pytest.raises(SafetyRefusal, match="mainnet"):  # a recusa de mainnet vem antes da lista
            assert_chain_allowed(chain_id, expected=chain_id)


@pytest.mark.parametrize("chain_id", [0, 2, 5, 17000, 84532, 421614, 11155420, 560049, 31338, -1])
def test_unknown_chain_ids_are_refused(chain_id):
    with pytest.raises(SafetyRefusal, match="fora da lista permitida"):
        assert_chain_allowed(chain_id)
    with pytest.raises(SafetyRefusal):
        network_name(chain_id)
    with pytest.raises(SafetyRefusal):
        hard_cap(chain_id)


def test_expected_only_restricts_and_never_adds_a_chain_id():
    with pytest.raises(SafetyRefusal, match="diferente do esperado"):
        assert_chain_allowed(560048, expected=11155111)
    with pytest.raises(SafetyRefusal, match="diferente do esperado"):
        assert_chain_allowed(31337, expected=560048)
    # um "esperado" fora da lista não a amplia
    with pytest.raises(SafetyRefusal, match="fora da lista permitida"):
        assert_chain_allowed(17000, expected=17000)
    with pytest.raises(SafetyRefusal, match="mainnet"):
        assert_chain_allowed(1, expected=1)


@pytest.mark.parametrize("bad", [True, False, "560048", "0x88bb0", 560048.0, None])
def test_chain_id_must_be_a_plain_integer(bad):
    with pytest.raises(SafetyRefusal, match="inválido"):
        assert_chain_allowed(bad)
    with pytest.raises(SafetyRefusal):
        assert_chain_allowed(560048, expected=bad if bad is not None else "x")


def test_configuration_cannot_add_a_chain_id():
    """Nem variável de ambiente muda a lista, e não existe função pública que acrescente um chain ID."""
    code = (
        "import sys, irisauth.chain.networks as n\n"
        "assert n.ALLOWED_CHAIN_IDS == frozenset({31337, 560048, 11155111}), n.ALLOWED_CHAIN_IDS\n"
        "for chain_id in (1, 17000):\n"
        "    try:\n"
        "        n.assert_chain_allowed(chain_id, expected=chain_id)\n"
        "    except n.SafetyRefusal:\n"
        "        continue\n"
        "    sys.exit(3)\n"
    )
    env = {"PATH": "/usr/bin:/bin", "IRISAUTH_ALLOWED_CHAIN_IDS": "1,17000", "IRISAUTH_TESTNET_CHAIN_ID": "1",
           "ALLOWED_CHAIN_IDS": "1", "CHAIN_ID": "1"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False, env=env)
    assert done.returncode == 0, done.stdout + done.stderr

    with pytest.raises(AttributeError):
        ALLOWED_CHAIN_IDS.add(1)  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        HARD_CAPS[1] = networks.HardCap(None, None, None)  # type: ignore[index]
    with pytest.raises(TypeError):
        PINNED_CHECKPOINTS[1] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        networks.NETWORK_NAMES[1] = "mainnet"  # type: ignore[index]
    functions = [name for name in networks.__all__ if callable(getattr(networks, name)) and name == name.lower()]
    widening = [name for name in functions if any(word in name for word in ("allow", "add", "register", "extend"))]
    assert widening == ["assert_chain_allowed"]  # a única função com "allow" no nome só recusa


def test_safety_refusal_hierarchy_and_exit_code():
    assert SafetyRefusal.exit_code == 2
    for cls in (FeeCapExceeded, BudgetExceeded, ContractStateMismatch):
        assert issubclass(cls, SafetyRefusal)
        assert cls("x").exit_code == 2
    assert issubclass(SafetyRefusal, RuntimeError)


def test_module_is_pure():
    """Importar o módulo não carrega web3, eth_account nem a configuração do projeto."""
    code = (
        "import sys, irisauth.chain.networks as n; "
        "bad = [m for m in ('web3', 'eth_account', 'requests', 'irisauth.config', 'irisauth.chain.client') "
        "if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stdout + done.stderr


# ---------------------------------------------------------------------------- marcos e tetos
def test_pinned_checkpoints_are_the_ones_measured():
    assert PINNED_CHECKPOINTS[560048] == (
        (0, "0xbbe312868b376a3001692a646dd2d7d1e4406380dfd86b98aa8a34d1557c971b"),
        (3_900_000, "0xdad132ca11e06ec392fc248059b7029851e807333bddc4c74136e074d9ac4675"),
    )
    assert PINNED_CHECKPOINTS[11155111] == (
        (11_856_337, "0xa03f956aeb69d3fa234d9894c4309f4bb089cca9b6440cb45066c9ba39222588"),
        (12_000_000, "0x71fb284b7df5f012bf6a9092457694c344a0f150098f122b4180fa452107bfcf"),
    )
    assert PINNED_CHECKPOINTS[31337] == ()
    assert set(PINNED_CHECKPOINTS) == set(ALLOWED_CHAIN_IDS)
    for chain_id in (560048, 11155111):
        assert len(PINNED_CHECKPOINTS[chain_id]) >= 2  # um indisponível ainda deixa outro para conferir
        for number, block_hash in PINNED_CHECKPOINTS[chain_id]:
            assert isinstance(number, int) and number >= 0
            assert block_hash.startswith("0x") and len(block_hash) == 66
            int(block_hash, 16)


def test_hard_caps_values():
    hoodi, sepolia, local = HARD_CAPS[560048], HARD_CAPS[11155111], HARD_CAPS[31337]
    assert hoodi.max_fee_per_gas_wei == 20 * WEI_PER_GWEI
    assert hoodi.max_total_fee_wei == WEI_PER_ETH
    assert hoodi.max_funding_wei == WEI_PER_ETH
    assert sepolia.max_fee_per_gas_wei == 5 * WEI_PER_GWEI
    assert sepolia.max_total_fee_wei == 300_000_000_000_000_000
    assert sepolia.max_funding_wei == 300_000_000_000_000_000
    assert (local.max_fee_per_gas_wei, local.max_total_fee_wei, local.max_funding_wei) == (None, None, None)
    assert set(HARD_CAPS) == set(ALLOWED_CHAIN_IDS)
    assert hard_cap(560048) is hoodi
    assert TX_GAS_LIMIT_CAP == 2**24 == 16_777_216


def test_hard_caps_bound_the_configuration():
    # os valores de configs/testnet.yaml do projeto cabem
    assert_within_hard_caps(
        560048, max_fee_per_gas_wei=gwei_to_wei(5.0), total_fee_wei=eth_to_wei(0.45), funding_wei=eth_to_wei(0.45)
    )
    assert_within_hard_caps(
        11155111, max_fee_per_gas_wei=gwei_to_wei(2.0), total_fee_wei=eth_to_wei(0.04), funding_wei=eth_to_wei(0.035)
    )
    # no limite passa; um wei acima, não
    assert_within_hard_caps(560048, max_fee_per_gas_wei=20 * WEI_PER_GWEI, total_fee_wei=WEI_PER_ETH)
    with pytest.raises(FeeCapExceeded, match="teto máximo"):
        assert_within_hard_caps(560048, max_fee_per_gas_wei=20 * WEI_PER_GWEI + 1)
    with pytest.raises(FeeCapExceeded):
        assert_within_hard_caps(11155111, max_fee_per_gas_wei=6 * WEI_PER_GWEI)
    with pytest.raises(BudgetExceeded, match="total de taxas"):
        assert_within_hard_caps(560048, total_fee_wei=WEI_PER_ETH + 1)
    with pytest.raises(BudgetExceeded, match="abastecimento"):
        assert_within_hard_caps(11155111, funding_wei=eth_to_wei(0.3) + 1)
    # nó local: sem teto
    assert_within_hard_caps(31337, max_fee_per_gas_wei=10**15, total_fee_wei=10**24, funding_wei=10**24)
    # rede fora da lista e valores inválidos são recusa
    with pytest.raises(SafetyRefusal):
        assert_within_hard_caps(1, max_fee_per_gas_wei=1)
    with pytest.raises(SafetyRefusal):
        assert_within_hard_caps(560048, total_fee_wei=-1)
    with pytest.raises(SafetyRefusal):
        assert_within_hard_caps(560048, funding_wei=1.5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- URLs
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://ethereum-hoodi-rpc.publicnode.com", "https://ethereum-hoodi-rpc.publicnode.com"),
        (f"https://rpc.exemplo.org/v3/{FAKE_KEY}", "https://rpc.exemplo.org"),
        (f"https://rpc.exemplo.org:8443/v3/{FAKE_KEY}?apikey={FAKE_KEY}#frag", "https://rpc.exemplo.org:8443"),
        (f"https://usuario:{FAKE_KEY}@rpc.exemplo.org/caminho", "https://rpc.exemplo.org"),
        ("http://127.0.0.1:8549", "http://127.0.0.1:8549"),
        ("http://[::1]:8548/x", "http://[::1]:8548"),
        ("HTTPS://RPC.Exemplo.ORG/abc", "https://rpc.exemplo.org"),
        ("  https://rpc.exemplo.org/abc  ", "https://rpc.exemplo.org"),
    ],
)
def test_redact_url_keeps_only_scheme_host_and_port(url, expected):
    shown = redact_url(url)
    assert shown == expected
    assert FAKE_KEY not in shown


@pytest.mark.parametrize("url", ["", "sem-esquema.org/abc", f"{FAKE_KEY}", "https://", "http://[::1", "https://host:porta/x"])
def test_redact_url_never_echoes_an_unreadable_url(url):
    assert redact_url(url) == "<url inválida>"


def test_endpoint_url_rule_the_four_cases_and_credentials():
    # os quatro casos do projeto
    with pytest.raises(SafetyRefusal, match="http só é aceito"):
        assert_endpoint_url("http://exemplo.org")
    with pytest.raises(SafetyRefusal, match="http só é aceito"):
        assert_endpoint_url("http://localhost:8545")  # nome resolvível: hosts ou DNS podem desviá-lo
    assert_endpoint_url("http://127.0.0.1:8549")
    assert_endpoint_url("http://[::1]:8549")
    # https com credencial
    with pytest.raises(SafetyRefusal, match="credencial") as info:
        assert_endpoint_url(f"https://usuario:{FAKE_KEY}@rpc.exemplo.org")
    assert FAKE_KEY not in str(info.value)
    with pytest.raises(SafetyRefusal, match="credencial"):
        assert_endpoint_url(f"http://{FAKE_KEY}@127.0.0.1:8545")


@pytest.mark.parametrize(
    "url",
    [
        "https://ethereum-hoodi-rpc.publicnode.com",
        "https://rpc.hoodi.ethpandaops.io",
        "https://hoodi.gateway.tenderly.co",
        "https://ethereum-sepolia-rpc.publicnode.com",
        "https://localhost:8545",  # com TLS o nome é aceito
        f"https://rpc.exemplo.org/v3/{FAKE_KEY}",  # URL privada (de secrets/testnet.env): chave no caminho
        "http://127.0.0.1",
        "http://[::1]",
        "HTTP://127.0.0.1:8545",
    ],
)
def test_endpoint_url_accepted(url):
    assert_endpoint_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.2:8545",  # loopback, mas não o literal aceito
        "http://127.1:8545",
        "http://0.0.0.0:8545",
        "http://[::ffff:127.0.0.1]:8545",
        "http://[0:0:0:0:0:0:0:1]:8545",
        "http://127.0.0.1.exemplo.org:8545",
        "http://192.168.0.10:8545",
        "http://LOCALHOST:8545",
        "ws://127.0.0.1:8545",
        "wss://rpc.exemplo.org",
        "ftp://rpc.exemplo.org",
        "file:///etc/hosts",
        "rpc.exemplo.org",
        "https://",
        "https:///caminho",
        "https://rpc.exemplo.org:porta",
        "https://rpc.exemplo.org /x",
        " https://rpc.exemplo.org",
        "https://rpc.exemplo.org\n",
        "http://127.0.0.1\\@exemplo.org",
        "",
    ],
)
def test_endpoint_url_refused(url):
    with pytest.raises(SafetyRefusal):
        assert_endpoint_url(url)


@pytest.mark.parametrize("bad", [None, 123, b"https://rpc.exemplo.org"])
def test_endpoint_url_refuses_non_text(bad):
    with pytest.raises(SafetyRefusal):
        assert_endpoint_url(bad)  # type: ignore[arg-type]


def test_endpoint_url_refusal_never_echoes_the_secret_part():
    secret_urls = [
        f"http://rpc.exemplo.org/v3/{FAKE_KEY}",
        f"ftp://rpc.exemplo.org/{FAKE_KEY}",
        f"https://u:{FAKE_KEY}@rpc.exemplo.org/",
        f"http://localhost:8545/{FAKE_KEY}?k={FAKE_KEY}",
    ]
    for url in secret_urls:
        with pytest.raises(SafetyRefusal) as info:
            assert_endpoint_url(url)
        assert FAKE_KEY not in str(info.value)
        assert FAKE_KEY not in repr(info.value)
        assert info.value.__cause__ is None
    with pytest.raises(SafetyRefusal) as info:
        assert_endpoint_url(f"https://rpc.exemplo.org/v3/{FAKE_KEY}", versioned=True)
    assert FAKE_KEY not in str(info.value)


def test_versioned_urls_cannot_carry_an_access_key():
    for url in ("https://rpc.hoodi.ethpandaops.io", "https://rpc.exemplo.org/", "https://rpc.exemplo.org/rpc/v1", "http://127.0.0.1:8549"):
        assert_endpoint_url(url, versioned=True)
    for url in (
        f"https://rpc.exemplo.org/v3/{FAKE_KEY}",
        "https://rpc.exemplo.org/?apikey=abc",
        "https://rpc.exemplo.org/#abc",
        "https://rpc.exemplo.org/um/caminho/longo/demais",
    ):
        with pytest.raises(SafetyRefusal, match="versionada"):
            assert_endpoint_url(url, versioned=True)
        assert_endpoint_url(url)  # fora de arquivo versionado a mesma URL é aceita


# ---------------------------------------------------------------------------- taxas
def test_next_base_fee_bound_is_the_ceiling_of_nine_eighths():
    assert next_base_fee_bound(0) == 0
    assert next_base_fee_bound(1) == 2
    assert next_base_fee_bound(7) == 8
    assert next_base_fee_bound(8) == 9
    assert next_base_fee_bound(19) == 22  # Sepolia em 12/11: 19 wei
    assert next_base_fee_bound(1_071_000_000) == 1_204_875_000  # Hoodi em 12/11: 1,071 gwei
    for base in (3, 10, 999_999_999, 123_456_789_123):
        bound = next_base_fee_bound(base)
        assert bound * 8 >= base * 9 > (bound - 1) * 8
    with pytest.raises(ValueError):
        next_base_fee_bound(-1)


def test_fee_policy_formula_and_classes():
    hoodi = FeePolicy(priority_wei=1 * WEI_PER_GWEI, untimed_priority_wei=300_000_000, max_fee_cap_wei=5 * WEI_PER_GWEI)
    base = 1_071_000_000
    bound = next_base_fee_bound(base)
    fees = hoodi.fees(base)
    assert isinstance(fees, Fees) and isinstance(fees, tuple)
    max_fee, tip = fees
    assert tip == 1 * WEI_PER_GWEI
    assert max_fee == 2 * bound + tip == 3_409_750_000
    assert fees.max_fee_per_gas_wei == max_fee and fees.max_priority_fee_per_gas_wei == tip
    # não cronometrada: gorjeta menor
    assert hoodi.fees(base, timed=False) == (2 * bound + 300_000_000, 300_000_000)
    # gorjeta de um braço do plano substitui a da classe, cronometrada ou não
    assert hoodi.fees(base, tip_wei=1_000_000) == (2 * bound + 1_000_000, 1_000_000)
    assert hoodi.fees(base, timed=False, tip_wei=0) == (2 * bound, 0)
    # maxFeePerGas nunca abaixo de taxa base do próximo bloco + gorjeta, nem acima do teto
    for b in (0, 19, 10**8, 10**9, 2 * 10**9, 3 * 10**9):
        mf, t = hoodi.fees(b)
        assert next_base_fee_bound(b) + t <= mf <= hoodi.max_fee_cap_wei
        assert t <= mf


def test_fee_policy_clamps_at_the_cap_and_refuses_above_it():
    policy = FeePolicy(priority_wei=1 * WEI_PER_GWEI, untimed_priority_wei=300_000_000, max_fee_cap_wei=5 * WEI_PER_GWEI)
    # 2 * ceil(base * 9/8) + gorjeta passaria do teto: fica no teto
    base = 2 * WEI_PER_GWEI
    assert policy.fees(base) == (5 * WEI_PER_GWEI, 1 * WEI_PER_GWEI)
    # limite exato: ceil(base * 9/8) + gorjeta == teto ainda assina
    edge = 3_555_555_555  # ceil(edge * 9/8) == 4_000_000_000
    assert next_base_fee_bound(edge) == 4_000_000_000
    assert policy.fees(edge) == (5 * WEI_PER_GWEI, 1 * WEI_PER_GWEI)
    # um wei acima: nada é assinado
    with pytest.raises(FeeCapExceeded, match="nada é assinado"):
        policy.fees(edge + 1)
    with pytest.raises(FeeCapExceeded):
        policy.fees(10 * WEI_PER_GWEI)
    # a mesma taxa base passa na classe não cronometrada (gorjeta menor)
    assert policy.fees(edge + 1, timed=False)[1] == 300_000_000
    # gorjeta de braço acima do teto também é recusa
    with pytest.raises(FeeCapExceeded):
        policy.fees(0, tip_wei=5 * WEI_PER_GWEI + 1)
    assert issubclass(FeeCapExceeded, SafetyRefusal)


def test_fee_policy_sepolia_near_zero_base_fee():
    sepolia = FeePolicy.from_gwei(priority_gwei=0.1, untimed_priority_gwei=0.1, max_fee_cap_gwei=2.0, chain_id=11155111)
    assert sepolia.priority_wei == 100_000_000
    assert sepolia.fees(19) == (2 * 22 + 100_000_000, 100_000_000)
    assert sepolia.fees(19, tip_wei=gwei_to_wei("0.001")) == (44 + 1_000_000, 1_000_000)


def test_fee_policy_multiplier_and_validation():
    policy = FeePolicy(priority_wei=10, untimed_priority_wei=5, max_fee_cap_wei=10_000, base_fee_multiplier=1.5)
    assert policy.fees(800) == (1350 + 10, 10)  # 1,5 * 900
    assert policy.fees(801) == (1353 + 10, 10)  # ceil(1,5 * 902)
    with pytest.raises(ValueError):
        FeePolicy(priority_wei=-1, untimed_priority_wei=0, max_fee_cap_wei=10)
    with pytest.raises(ValueError):
        FeePolicy(priority_wei=1, untimed_priority_wei=0, max_fee_cap_wei=0)
    with pytest.raises(ValueError):
        FeePolicy(priority_wei=1, untimed_priority_wei=0, max_fee_cap_wei=10, base_fee_multiplier=0.5)
    with pytest.raises(ValueError):
        FeePolicy(priority_wei=1.5, untimed_priority_wei=0, max_fee_cap_wei=10)  # type: ignore[arg-type]
    with pytest.raises(FeeCapExceeded):
        FeePolicy(priority_wei=11, untimed_priority_wei=0, max_fee_cap_wei=10)
    with pytest.raises(ValueError):
        policy.fees(-1)
    with pytest.raises(ValueError):
        policy.fees(1, tip_wei=-1)
    with pytest.raises(Exception):  # dataclass congelada
        policy.priority_wei = 0  # type: ignore[misc]


def test_fee_policy_respects_the_hard_cap_of_the_network():
    FeePolicy.from_gwei(priority_gwei=1.0, untimed_priority_gwei=0.3, max_fee_cap_gwei=5.0, chain_id=560048)
    FeePolicy.from_gwei(priority_gwei=1.0, untimed_priority_gwei=0.3, max_fee_cap_gwei=20.0, chain_id=560048)
    with pytest.raises(FeeCapExceeded, match="teto máximo"):
        FeePolicy.from_gwei(priority_gwei=1.0, untimed_priority_gwei=0.3, max_fee_cap_gwei=20.000000001, chain_id=560048)
    with pytest.raises(FeeCapExceeded):
        FeePolicy.from_gwei(priority_gwei=0.1, untimed_priority_gwei=0.1, max_fee_cap_gwei=5.5, chain_id=11155111)
    with pytest.raises(SafetyRefusal):
        FeePolicy.from_gwei(priority_gwei=1.0, untimed_priority_gwei=0.3, max_fee_cap_gwei=5.0, chain_id=1)
    # sem chain_id a política é montada, e a conferência fica explícita
    loose = FeePolicy.from_gwei(priority_gwei=1.0, untimed_priority_gwei=0.3, max_fee_cap_gwei=50.0)
    loose.assert_within_hard_cap(31337)
    with pytest.raises(FeeCapExceeded):
        loose.assert_within_hard_cap(560048)


def test_unit_conversions_are_exact():
    assert gwei_to_wei(0.3) == 300_000_000
    assert gwei_to_wei("0.001") == 1_000_000
    assert gwei_to_wei(1) == WEI_PER_GWEI
    assert gwei_to_wei(12.5) == 12_500_000_000
    assert eth_to_wei(0.45) == 450_000_000_000_000_000
    assert eth_to_wei("0.012") == 12_000_000_000_000_000
    assert eth_to_wei(0.1) + eth_to_wei(0.2) == eth_to_wei(0.3)  # sem erro de ponto flutuante
    for bad in (-1, "abc", float("nan"), float("inf"), True, None, "0.0000000001"):
        with pytest.raises(ValueError):
            gwei_to_wei(bad)


# ---------------------------------------------------------------------------- regras de gás
def _sepolia_header(gas_limit: int, number: int) -> dict:
    """Cabeçalho no formato de Amsterdam (Sepolia desde 06/10/2026) com o limite de gás observado."""
    return {
        "number": hex(number),
        "hash": "0x" + f"{number:064x}",
        "parentHash": "0x" + f"{number - 1:064x}",
        "timestamp": hex(1_793_041_896 + 12 * (number - 12_000_000)),
        "gasLimit": hex(gas_limit),
        "gasUsed": hex(gas_limit * 39 // 100),
        "baseFeePerGas": hex(19),
        "blobGasUsed": "0x0",
        "excessBlobGas": "0x0",
        "requestsHash": "0x" + "e3" * 32,
        "blockAccessListHash": "0x" + f"{number + 7:064x}",
        "slotNumber": hex(number + 1_300_000),
    }


def _hoodi_header(gas_limit: int = 60_000_000) -> dict:
    """Cabeçalho no formato de Osaka (Hoodi e mainnet em 12/11/2026): sem os dois campos de Amsterdam."""
    return {
        "number": hex(3_998_020),
        "hash": "0x" + "ab" * 32,
        "timestamp": hex(1_794_000_000),
        "gasLimit": hex(gas_limit),
        "gasUsed": hex(gas_limit * 8 // 10),
        "baseFeePerGas": hex(1_071_000_000),
        "blobGasUsed": "0x0",
        "excessBlobGas": "0x0",
        "requestsHash": "0x" + "e3" * 32,
    }


#: Limites de gás de bloco observados na Sepolia em 11 e 12/11/2026 (seis valores em dois dias).
SEPOLIA_GAS_LIMITS = (199_999_429, 199_414_639, 199_999_618, 199_804_117, 200_000_000, 199_804_498)


def test_rule_fingerprint_ignores_the_block_gas_limit():
    """Seis cabeçalhos da Sepolia com limites diferentes caem no MESMO estrato; a Hoodi, em outro."""
    headers = [_sepolia_header(limit, 12_115_000 + i * 97) for i, limit in enumerate(SEPOLIA_GAS_LIMITS)]
    assert len({h["gasLimit"] for h in headers}) == 6
    fingerprints = [rule_fingerprint(h) for h in headers]
    assert all(fp == {"has_block_access_list_hash": True, "has_slot_number": True} for fp in fingerprints)
    assert len({tuple(sorted(fp.items())) for fp in fingerprints}) == 1
    assert {rules_name(fp) for fp in fingerprints} == {"amsterdam"}

    hoodi = rule_fingerprint(_hoodi_header())
    assert hoodi == {"has_block_access_list_hash": False, "has_slot_number": False}
    assert rules_name(hoodi) == "osaka"
    assert hoodi != fingerprints[0]
    # o limite de gás também não muda o estrato da Hoodi
    assert rule_fingerprint(_hoodi_header(36_000_000)) == hoodi
    # só os dois campos de regra entram na impressão digital
    assert set(hoodi) == {"has_block_access_list_hash", "has_slot_number"}


def test_rule_fingerprint_edge_cases():
    assert rules_name(rule_fingerprint({})) == "osaka"
    assert rule_fingerprint({"blockAccessListHash": None, "slotNumber": None}) == rule_fingerprint({})
    mixed = rule_fingerprint({"blockAccessListHash": "0x" + "11" * 32})
    assert mixed == {"has_block_access_list_hash": True, "has_slot_number": False}
    assert rules_name(mixed) == "desconhecida"
    assert rules_name({"has_block_access_list_hash": False, "has_slot_number": True}) == "desconhecida"
    assert rules_name({}) == "osaka"
    # slotNumber zero é um valor presente
    assert rule_fingerprint({"blockAccessListHash": "0x0", "slotNumber": "0x0"})["has_slot_number"] is True


def test_calldata_cost():
    assert calldata_cost("0x") == (0, 0, 0)
    assert calldata_cost("") == (0, 0, 0)
    assert calldata_cost("0x00") == (1, 0, 4)
    assert calldata_cost("0xff") == (0, 1, 16)
    assert calldata_cost("0x00ff0001") == (2, 2, 40)
    assert calldata_cost("00FF0001") == (2, 2, 40)
    # seletor de 4 bytes mais uma palavra de 32 bytes com um endereço de 20 bytes
    data = "0x" + "a1b2c3d4" + "00" * 12 + "11" * 20
    assert calldata_cost(data) == (12, 24, 12 * 4 + 24 * 16)
    for bad in ("0x0", "0xzz", "xyz"):
        with pytest.raises(ValueError):
            calldata_cost(bad)
    with pytest.raises(ValueError):
        calldata_cost(b"\x00")  # type: ignore[arg-type]
