"""Plano de gravação única da campanha em testnet (``results/testnet/<rede>/plano.json``).

O plano é gravado ANTES de qualquer transação e nunca é sorteado de novo (retomada idempotente,
seção 6.9): sessões, usuários sintéticos, identificadores e hashes, pausas, papéis e alvos
aleatórios de ``setOperator``. Ele não depende da conta dona (seção 4.2): usa **papéis
simbólicos** (``owner``, ``operator1`` a ``operator4``, ``holder1`` a ``holder3``) e fixa só os sete
endereços do mnemônico (i=1..7), que entram como remetentes e, no caso dos titulares, em calldata.
Nenhum calldata do plano contém o endereço da dona; por isso o plano e o ``PROTOCOLO.json`` podem
ser gravados antes de o autor decidir a dona, e mudar o modo da dona antes do ``deploy`` não
invalida nenhum dos dois.

Conteúdo (esquema ``irisauth-testnet-plan/1``):

- ``accounts``: os papéis i=1..7 com índice e endereço; ``owner`` só simbólico (``address: null``);
- ``degree0`` (degrau 0, dia D): o usuário de fumaça (12 passos, com titular), as duas sondas
  negativas (titular 3 cadastra; titular 2 revoga registro alheio; ``NotAuthorized``, com limite
  de gás explícito) e as 15 variantes de gás × ``campaign.gas_variants.samples``, encadeadas em 3
  usuários por amostra, sem transação de preparação, com um alvo aleatório de ``setOperator`` por
  amostra (20 bytes sem chave conhecida; autorizar e depois desautorizar o mesmo alvo);
- ``sessions``: ``session_days × len(session_times_utc)`` sessões regulares mais
  ``spare_sessions`` sobressalentes, cada uma com ``warmup_users`` de aquecimento e
  ``users_per_session`` cronometrados, todos com a sequência de 12 chamadas do ciclo de vida
  local (5.3); metade dos usuários (``holder_fraction``) com titular, sorteado entre os três, e o
  passo 4 deles parte do titular;
- ``bursts`` (degrau 3): identificadores das rajadas de ``logVerification``, com uma rajada
  sobressalente; ``tip_arms`` (degrau 3, só se ``tip_arms_gwei`` não for vazio): 60 transações por
  braço, intercaladas ao acaso.

**O que vem da semente e o que vem de ``secrets.token_bytes``.** Ordem, pausas, papéis (quem
tem titular e qual) e a ordem dos braços de gorjeta vêm de geradores com semente
(``campaign.seed + índice da sessão`` nas sessões, como pede 5.6; deslocamentos fixos no degrau 0,
nas rajadas e nos braços): são reprodutíveis. ``userId``, os três hashes de cada usuário e os
alvos de ``setOperator`` vêm de ``secrets.token_bytes`` e só existem no plano gravado.

**Calldata.** Cada passo traz o calldata ABI (seletor de 4 bytes mais palavras de 32 bytes). Toda
palavra é um valor aleatório do próprio plano, um booleano, um endereço de titular (i=5..7), o
endereço zero (cadastro sem titular) ou um alvo aleatório de ``setOperator`` do plano: nada mais
vai a público (teste em ``tests/test_testnet_plan.py``). O executor confere que o cliente codifica
o mesmo calldata.

Gravação única (``O_EXCL``, trava A18): um segundo ``plan`` só com ``supersede=True`` e só enquanto
``PROTOCOLO.json`` não existir; o anterior é arquivado como ``plano.<n>.json``. Depois do
protocolo, a única folga são as sessões sobressalentes.

Exemplo:
    from irisauth.chain.wallet import PublicWallet
    from irisauth.testnet.config import load_config
    from irisauth.testnet.plan import accounts_from_wallet, write_plan
    cfg = load_config()
    wallet = PublicWallet.from_addresses_file(cfg.path("public_addresses"))
    result = write_plan(cfg, "hoodi", accounts=accounts_from_wallet(wallet))
    print(result.path, result.sha256)
"""
from __future__ import annotations

import json
import math
import os
import random
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final, Iterator, Mapping, Sequence

from eth_abi import encode as abi_encode
from eth_utils import is_checksum_address, keccak, to_checksum_address

from irisauth.chain.networks import LOCAL_CHAIN_ID, SafetyRefusal
from irisauth.testnet.config import TestnetConfig, sha256_file

__all__ = [
    "BURST_SEED_OFFSET",
    "DEGREE0_SEED_OFFSET",
    "FUNCTION_SIGNATURES",
    "GAS_VARIANT_SEQUENCE",
    "LIFECYCLE",
    "PLAN_NAME",
    "PLAN_SCHEMA",
    "SELECTORS",
    "TIP_ARM_SAMPLES",
    "TIP_SEED_OFFSET",
    "ZERO_ADDRESS",
    "PlanError",
    "PlanWriteResult",
    "accounts_from_wallet",
    "build_plan",
    "check_wallet_matches",
    "decode_words",
    "encode_call",
    "iter_steps",
    "load_plan",
    "plan_path",
    "write_plan",
]

PLAN_SCHEMA: Final[str] = "irisauth-testnet-plan/1"
PLAN_NAME: Final[str] = "plano.json"
ZERO_ADDRESS: Final[str] = "0x0000000000000000000000000000000000000000"

#: Assinaturas das funções do contrato chamadas pelo plano (as mesmas do ABI de ``IrisRegistry``).
FUNCTION_SIGNATURES: Final[Mapping[str, tuple[str, tuple[str, ...]]]] = {
    "registerTemplate": ("registerTemplate(bytes32,bytes32,address)", ("bytes32", "bytes32", "address")),
    "logVerification": ("logVerification(bytes32,bytes32,bool)", ("bytes32", "bytes32", "bool")),
    "revokeTemplate": ("revokeTemplate(bytes32)", ("bytes32",)),
    "reissueTemplate": ("reissueTemplate(bytes32,bytes32)", ("bytes32", "bytes32")),
    "setOperator": ("setOperator(address,bool)", ("address", "bool")),
}
SELECTORS: Final[Mapping[str, str]] = {
    name: "0x" + keccak(text=signature).hex()[:8] for name, (signature, _types) in FUNCTION_SIGNATURES.items()
}

#: Sequência de 12 chamadas do ciclo de vida local (5.3): (passo, nome, função, argumentos, decisão).
#: Argumentos simbólicos: ``u`` (userId), ``h1``..``h3`` (hashes), ``holder`` (titular ou zero),
#: ``True``/``False`` (``matched``). O remetente é ``operator1``, salvo o passo 4 de usuário com
#: titular, que parte do titular.
LIFECYCLE: Final[tuple[tuple[int, str, str, tuple[Any, ...], bool | None], ...]] = (
    (1, "enroll", "registerTemplate", ("u", "h1", "holder"), None),
    (2, "verify_genuine", "logVerification", ("u", "h1", True), True),
    (3, "verify_impostor_stolen_token", "logVerification", ("u", "h1", False), False),
    (4, "revoke", "revokeTemplate", ("u",), None),
    (5, "verify_after_revoke", "logVerification", ("u", "h1", False), False),
    (6, "contract_stale_revoked", "logVerification", ("u", "h1", True), False),
    (7, "reissue_from_revoked", "reissueTemplate", ("u", "h2"), None),
    (8, "verify_new_token", "logVerification", ("u", "h2", True), True),
    (9, "verify_old_token", "logVerification", ("u", "h2", False), False),
    (10, "contract_stale_replaced", "logVerification", ("u", "h1", True), False),
    (11, "reissue_from_active", "reissueTemplate", ("u", "h3"), None),
    (12, "verify_after_rotation", "logVerification", ("u", "h3", True), True),
)

#: As 15 variantes de gás (5.3), na ordem de execução de uma amostra, encadeadas em 3 usuários
#: (A com titular, B e C sem titular) sem transação de preparação:
#: (posição, variante, função, papel do remetente, argumentos simbólicos, decisão esperada).
#: Os nomes das variantes são os cenários de ``blockchain/reports/gas.json`` (os mesmos de
#: ``irisauth.testnet.report.GAS_VARIANTS``); ``x`` é um hash aleatório nunca cadastrado, ``z`` um
#: usuário nunca cadastrado e ``t`` o alvo aleatório de ``setOperator`` da amostra.
GAS_VARIANT_SEQUENCE: Final[tuple[tuple[int, str, str, str, tuple[Any, ...], bool | None], ...]] = (
    (1, "registerTemplate_with_holder", "registerTemplate", "operator", ("A", "A1", "holderA"), None),
    (2, "registerTemplate", "registerTemplate", "operator", ("B", "B1", "zero"), None),
    (3, "registerTemplate", "registerTemplate", "owner", ("C", "C1", "zero"), None),
    (4, "logVerification_accepted", "logVerification", "operator", ("B", "B1", True), True),
    (5, "logVerification_rejected_no_match", "logVerification", "operator", ("B", "B1", False), False),
    (6, "logVerification_rejected_hash_mismatch", "logVerification", "operator", ("B", "x", True), False),
    (7, "reissueTemplate_from_active", "reissueTemplate", "operator", ("B", "B2"), None),
    (8, "revokeTemplate", "revokeTemplate", "operator", ("B",), None),
    (9, "logVerification_rejected_revoked", "logVerification", "operator", ("B", "B2", True), False),
    (10, "reissueTemplate_from_revoked", "reissueTemplate", "operator", ("B", "B3"), None),
    (11, "revokeTemplate", "revokeTemplate", "owner", ("C",), None),
    (12, "revokeTemplate_by_holder", "revokeTemplate", "holder", ("A",), None),
    (13, "logVerification_rejected_unregistered", "logVerification", "operator", ("z", "x2", True), False),
    (14, "setOperator_authorize", "setOperator", "owner", ("t", True), None),
    (15, "setOperator_deauthorize", "setOperator", "owner", ("t", False), None),
)

#: Deslocamentos das sementes fora das sessões (as sessões usam ``seed + índice``, 5.6).
DEGREE0_SEED_OFFSET: Final[int] = 1_000_000
BURST_SEED_OFFSET: Final[int] = 2_000_000
TIP_SEED_OFFSET: Final[int] = 3_000_000
#: Transações por braço de gorjeta (degrau 3, 5.3).
TIP_ARM_SAMPLES: Final[int] = 60
#: Rajadas sobressalentes além de ``bursts.max_per_network`` (identificadores já no plano).
_SPARE_BURSTS: Final[int] = 1


class PlanError(SafetyRefusal):
    """Plano inválido, ausente, já gravado ou incompatível com a carteira (código 2)."""


@dataclass(frozen=True)
class PlanWriteResult:
    path: Path
    sha256: str
    archived: Path | None
    plan: Mapping[str, Any]


# ---------------------------------------------------------------------------- codificação
def encode_call(function: str, args: Sequence[Any]) -> str:
    """Calldata ABI de uma chamada do contrato (``0x`` + seletor + palavras de 32 bytes)."""
    try:
        _signature, types = FUNCTION_SIGNATURES[function]
    except KeyError:
        raise PlanError(f"função desconhecida no plano: {function!r}") from None
    values = []
    for kind, value in zip(types, args, strict=True):
        if kind == "bytes32":
            raw = bytes.fromhex(value[2:]) if isinstance(value, str) else bytes(value)
            if len(raw) != 32:
                raise PlanError("bytes32 com tamanho diferente de 32")
            values.append(raw)
        elif kind == "address":
            values.append(to_checksum_address(value))
        else:
            values.append(bool(value))
    return SELECTORS[function] + abi_encode(list(types), values).hex()


def decode_words(calldata: str) -> tuple[str, list[str]]:
    """Separa o calldata em seletor (``0x`` + 8 hexadecimais) e palavras de 32 bytes (``0x`` + 64)."""
    body = calldata[2:] if calldata.startswith("0x") else calldata
    if len(body) < 8 or (len(body) - 8) % 64:
        raise PlanError("calldata que não é seletor mais palavras de 32 bytes")
    return "0x" + body[:8], ["0x" + body[8 + 64 * i: 8 + 64 * (i + 1)] for i in range((len(body) - 8) // 64)]


# ---------------------------------------------------------------------------- contas
def accounts_from_wallet(wallet: Any) -> dict[str, str]:
    """Papéis i=1..7 (``operatorN`` e ``holderN``) a partir de ``Wallet`` ou ``PublicWallet``.

    A dona não entra: o plano não depende dela.
    """
    out = {f"operator{i}": to_checksum_address(a) for i, a in enumerate(wallet.operators, start=1)}
    out.update({f"holder{i}": to_checksum_address(a) for i, a in enumerate(wallet.holders, start=1)})
    return out


def _check_accounts(cfg: TestnetConfig, accounts: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    roles = cfg.wallet.roles
    if set(accounts) != set(roles):
        raise PlanError(f"contas do plano: esperados os papéis {sorted(roles)}, vieram {sorted(accounts)}")
    out: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for role, index in roles.items():
        address = accounts[role]
        if not isinstance(address, str) or not is_checksum_address(address):
            raise PlanError(f"contas do plano: endereço de {role} sem checksum")
        if address.lower() in seen or address.lower() == ZERO_ADDRESS:
            raise PlanError(f"contas do plano: endereço repetido ou zero em {role}")
        seen.add(address.lower())
        out[role] = {"index": index, "address": address}
    return out


def check_wallet_matches(plan: Mapping[str, Any], wallet: Any) -> None:
    """Recusa (``PlanError``, código 2) se os endereços i=1..7 da carteira diferirem dos do plano.

    Vale para todo ``--execute``: o plano fixa remetentes e titulares em calldata.
    """
    expected = {role: item["address"] for role, item in plan["accounts"].items() if role != "owner"}
    got = accounts_from_wallet(wallet)
    if {k: v.lower() for k, v in got.items()} != {k: str(v).lower() for k, v in expected.items()}:
        differing = sorted(k for k in set(got) | set(expected)
                           if str(got.get(k, "")).lower() != str(expected.get(k, "")).lower())
        raise PlanError(f"a carteira não corresponde ao plano nos papéis {differing}: nada é enviado")


# ---------------------------------------------------------------------------- sorteios
class _Tokens:
    """Valores aleatórios de 32 (ou 20) bytes, todos distintos dentro do plano."""

    def __init__(self, token_bytes: Callable[[int], bytes], forbidden: set[str]) -> None:
        self._token_bytes = token_bytes
        self._seen: set[str] = set(forbidden)

    def take(self, size: int = 32) -> str:
        for _ in range(16):
            raw = bytes(self._token_bytes(size))
            if len(raw) != size:
                raise PlanError("gerador de bytes devolveu tamanho errado")
            text = "0x" + raw.hex()
            if text not in self._seen and any(raw):
                self._seen.add(text)
                return text
        raise PlanError("gerador de bytes repetiu valores: plano não gravado")

    def address(self) -> str:
        return to_checksum_address(self.take(20))


def _pause(rng: random.Random, low: float, high: float) -> float:
    return round(rng.uniform(low, high), 3) if high > low else round(low, 3)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------- blocos
def _user(tokens: _Tokens, label: str, holder: str | None, *, warmup: bool) -> dict[str, Any]:
    return {"user": label, "user_id": tokens.take(), "h1": tokens.take(), "h2": tokens.take(),
            "h3": tokens.take(), "holder": holder, "warmup": warmup}


def _lifecycle_steps(user: Mapping[str, Any], accounts: Mapping[str, Mapping[str, Any]], prefix: str,
                     rng: random.Random, low: float, high: float, *, timed: bool) -> list[dict[str, Any]]:
    holder = user["holder"]
    holder_address = accounts[holder]["address"] if holder else ZERO_ADDRESS
    values = {"u": user["user_id"], "h1": user["h1"], "h2": user["h2"], "h3": user["h3"], "holder": holder_address}
    steps = []
    for step, name, function, recipe, decision in LIFECYCLE:
        args = [values[item] if isinstance(item, str) else item for item in recipe]
        sender = holder if (step == 4 and holder) else "operator1"
        steps.append({
            "op_id": f"{prefix}:{step:02d}", "step": step, "name": name, "function": function, "sender": sender,
            "args": args, "calldata": encode_call(function, args), "expected_decision": decision,
            "pause_s": _pause(rng, low, high), "timed": timed,
        })
    return steps


def _lifecycle_user(tokens: _Tokens, accounts: Mapping[str, Mapping[str, Any]], label: str, holder: str | None,
                    rng: random.Random, low: float, high: float, *, warmup: bool, timed: bool) -> dict[str, Any]:
    user = _user(tokens, label, holder, warmup=warmup)
    user["steps"] = _lifecycle_steps(user, accounts, label, rng, low, high, timed=timed)
    return user


def _holders(cfg: TestnetConfig) -> list[str]:
    return [f"holder{i}" for i in range(1, len(cfg.wallet.holder_indices) + 1)]


def _gas_variant_sample(tokens: _Tokens, accounts: Mapping[str, Mapping[str, Any]], sample: int, holder: str,
                        rng: random.Random, low: float, high: float) -> dict[str, Any]:
    users = {name: {"user_id": tokens.take(), "h1": tokens.take(), "h2": tokens.take(), "h3": tokens.take()}
             for name in ("A", "B", "C")}
    target = tokens.address()
    values = {
        "A": users["A"]["user_id"], "A1": users["A"]["h1"],
        "B": users["B"]["user_id"], "B1": users["B"]["h1"], "B2": users["B"]["h2"], "B3": users["B"]["h3"],
        "C": users["C"]["user_id"], "C1": users["C"]["h1"],
        "x": tokens.take(), "z": tokens.take(), "x2": tokens.take(), "t": target,
        "holderA": accounts[holder]["address"], "zero": ZERO_ADDRESS,
    }
    steps = []
    for position, variant, function, role, recipe, decision in GAS_VARIANT_SEQUENCE:
        args = [values[item] if isinstance(item, str) else item for item in recipe]
        sender = {"operator": "operator1", "owner": "owner", "holder": holder}[role]
        steps.append({
            "op_id": f"d0:var:{sample}:{position:02d}", "position": position, "variant": variant,
            "function": function, "sender": sender, "role": role, "args": args,
            "calldata": encode_call(function, args), "expected_decision": decision,
            "pause_s": _pause(rng, low, high), "timed": True,
        })
    return {"sample": sample, "holder": holder, "set_operator_target": target,
            "users": {name: dict(item, holder=(holder if name == "A" else None)) for name, item in users.items()},
            "unregistered_user_id": values["z"], "extra_hashes": [values["x"], values["x2"]], "steps": steps}


def _degree0(cfg: TestnetConfig, network_ceilings: Mapping[str, int], tokens: _Tokens,
             accounts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    camp = cfg.campaign
    seed = camp.seed + DEGREE0_SEED_OFFSET
    rng = random.Random(seed)
    holders = _holders(cfg)
    smoke = _lifecycle_user(tokens, accounts, "d0:fumaca", holders[0], rng, camp.pause_low_s, camp.pause_high_s,
                            warmup=False, timed=True)
    probes: list[dict[str, Any]] = []
    if camp.negative_probes:
        probe_limit = int(network_ceilings["logVerification"])
        intruder = holders[-1]
        other = holders[1] if len(holders) > 1 else holders[0]
        if other == smoke["holder"]:
            raise PlanError("a segunda sonda negativa precisa de um titular diferente do titular do usuário de fumaça")
        probe_user, probe_hash = tokens.take(), tokens.take()
        reg_args = [probe_user, probe_hash, ZERO_ADDRESS]
        probes.append({
            "op_id": "d0:sonda:1", "name": "titular_cadastra", "function": "registerTemplate", "sender": intruder,
            "args": reg_args, "calldata": encode_call("registerTemplate", reg_args),
            "expect_revert": "NotAuthorized", "gas_limit": probe_limit, "timed": False, "after": None,
        })
        rev_args = [smoke["user_id"]]
        probes.append({
            "op_id": "d0:sonda:2", "name": "titular_revoga_registro_alheio", "function": "revokeTemplate",
            "sender": other, "args": rev_args, "calldata": encode_call("revokeTemplate", rev_args),
            "expect_revert": "NotAuthorized", "gas_limit": probe_limit, "timed": False,
            "after": smoke["steps"][-1]["op_id"],
        })
    samples = [
        _gas_variant_sample(tokens, accounts, sample, rng.choice(holders), rng, camp.pause_low_s, camp.pause_high_s)
        for sample in range(1, camp.gas_variant_samples + 1)
    ]
    return {"seed": seed, "smoke": smoke, "negative_probes": probes,
            "probe_gas_limit_source": "gas.ceilings.logVerification da rede", "gas_variants": samples}


def _session(cfg: TestnetConfig, index: int, tokens: _Tokens, accounts: Mapping[str, Mapping[str, Any]],
             *, spare: bool) -> dict[str, Any]:
    camp = cfg.campaign
    seed = camp.seed + index
    rng = random.Random(seed)
    holders = _holders(cfg)
    n_users = camp.users_per_session
    n_holders = math.floor(camp.holder_fraction * n_users + 0.5)
    with_holder = set(rng.sample(range(n_users), n_holders))
    assigned = [rng.choice(holders) if k in with_holder else None for k in range(n_users)]
    prefix = f"s{index:02d}"
    warmups = [
        _lifecycle_user(tokens, accounts, f"{prefix}:w{k:02d}", holders[0], rng, camp.pause_low_s, camp.pause_high_s,
                        warmup=True, timed=True)
        for k in range(1, camp.warmup_users + 1)
    ]
    users = [
        _lifecycle_user(tokens, accounts, f"{prefix}:u{k + 1:02d}", assigned[k], rng, camp.pause_low_s,
                        camp.pause_high_s, warmup=False, timed=True)
        for k in range(n_users)
    ]
    times = camp.session_times_utc
    if spare:
        day, stage, start = None, None, None
    else:
        day = index // len(times) + 1
        stage = f"d{day}"  # dia 1 = degrau 1, dia 2 = degrau 2
        start = times[index % len(times)]
    return {"index": index, "id": prefix, "kind": "sobressalente" if spare else "regular", "day": day,
            "stage": stage, "start_utc": start, "seed": seed, "warmup": warmups, "users": users}


def _bursts(cfg: TestnetConfig, tokens: _Tokens) -> dict[str, Any]:
    camp = cfg.campaign
    rng = random.Random(camp.seed + BURST_SEED_OFFSET)
    senders = [f"operator{i}" for i in range(1, camp.burst_senders + 1)]
    bursts = []
    for b in range(1, camp.burst_max_per_network + _SPARE_BURSTS + 1):
        entries = []
        for sender in senders:
            for k in range(1, camp.burst_per_sender + 1):
                args = [tokens.take(), tokens.take(), rng.random() < 0.5]
                entries.append({"op_id": f"r{b}:{sender}:{k:02d}", "function": camp.burst_operation, "sender": sender,
                                "args": args, "calldata": encode_call(camp.burst_operation, args), "timed": False})
        bursts.append({"burst": b, "spare": b > camp.burst_max_per_network, "entries": entries})
    return {"enabled": camp.bursts_enabled, "seed": camp.seed + BURST_SEED_OFFSET, "senders": senders,
            "per_sender": camp.burst_per_sender, "items": bursts}


def _tip_arms(cfg: TestnetConfig, tokens: _Tokens) -> dict[str, Any]:
    camp = cfg.campaign
    if not camp.tip_arms_gwei:
        return {"arms_gwei": [], "items": []}
    rng = random.Random(camp.seed + TIP_SEED_OFFSET)
    order = [arm for arm in camp.tip_arms_gwei for _ in range(TIP_ARM_SAMPLES)]
    rng.shuffle(order)
    items = []
    for k, arm in enumerate(order, start=1):
        args = [tokens.take(), tokens.take(), True]
        items.append({"op_id": f"g:{k:03d}", "function": "logVerification", "sender": "operator1", "tip_gwei": arm,
                      "args": args, "calldata": encode_call("logVerification", args),
                      "pause_s": _pause(rng, camp.pause_low_s, camp.pause_high_s), "timed": True})
    return {"arms_gwei": list(camp.tip_arms_gwei), "seed": camp.seed + TIP_SEED_OFFSET,
            "per_arm": TIP_ARM_SAMPLES, "items": items}


def build_plan(cfg: TestnetConfig, network: str, *, accounts: Mapping[str, str],
               token_bytes: Callable[[int], bytes] = secrets.token_bytes, created_at: str | None = None,
               code_id: str | None = None) -> dict[str, Any]:
    """Monta o plano de uma rede (sem gravar). Ver a docstring do módulo para o conteúdo.

    Args:
        accounts: papéis i=1..7 -> endereço (:func:`accounts_from_wallet`). A dona não entra.
        token_bytes: fonte dos valores aleatórios (padrão ``secrets.token_bytes``).
    """
    if network == "local":
        chain_id, ceilings = LOCAL_CHAIN_ID, cfg.local_network().gas.ceilings
    else:
        net = cfg.network(network)
        chain_id, ceilings = net.chain_id, net.gas.ceilings
    checked = _check_accounts(cfg, accounts)
    forbidden = {item["address"].lower() for item in checked.values()}
    tokens = _Tokens(token_bytes, {"0x" + "00" * 32})
    camp = cfg.campaign
    regular = camp.regular_sessions
    sessions = [_session(cfg, i, tokens, checked, spare=False) for i in range(regular)]
    sessions += [_session(cfg, regular + j, tokens, checked, spare=True) for j in range(camp.spare_sessions)]
    degree0 = _degree0(cfg, ceilings, tokens, checked)
    plan = {
        "schema": PLAN_SCHEMA,
        "network": network,
        "chainId": chain_id,
        "createdAt": created_at or _now(),
        "configSha256": cfg.config_sha256(),
        "codeId": code_id,
        "seed": camp.seed,
        "accounts": {"owner": {"index": None, "address": None,
                               "note": "papel simbólico: a dona é vinculada no deploy (--confirm-owner)"}, **checked},
        "degree0": degree0,
        "sessions": sessions,
        "bursts": _bursts(cfg, tokens),
        "tip_arms": _tip_arms(cfg, tokens),
    }
    targets = {s["set_operator_target"].lower() for s in degree0["gas_variants"]}
    if targets & forbidden:
        raise PlanError("alvo aleatório de setOperator coincide com conta da carteira: plano não gravado")
    return plan


# ---------------------------------------------------------------------------- leitura e gravação
def plan_path(cfg: TestnetConfig, network: str) -> Path:
    """``<results>/<rede>/plano.json``."""
    return cfg.network_dir(network) / PLAN_NAME


def iter_steps(plan: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Todas as transações do plano (degrau 0, sessões, rajadas e braços), na ordem do arquivo."""
    d0 = plan["degree0"]
    yield from d0["smoke"]["steps"]
    yield from d0["negative_probes"]
    for sample in d0["gas_variants"]:
        yield from sample["steps"]
    for session in plan["sessions"]:
        for user in (*session["warmup"], *session["users"]):
            yield from user["steps"]
    for burst in plan["bursts"]["items"]:
        yield from burst["entries"]
    yield from plan["tip_arms"]["items"]


def _validate_plan(plan: Any, network: str, chain_id: int | None) -> dict[str, Any]:
    if not isinstance(plan, Mapping) or plan.get("schema") != PLAN_SCHEMA:
        raise PlanError(f"plano com esquema diferente de {PLAN_SCHEMA!r}")
    if plan.get("network") != network or (chain_id is not None and plan.get("chainId") != chain_id):
        raise PlanError(f"o plano é de outra rede ({plan.get('network')!r})")
    owner = plan.get("accounts", {}).get("owner", {})
    if owner.get("address") is not None:
        raise PlanError("o plano não pode fixar o endereço da dona")
    op_ids = [step["op_id"] for step in iter_steps(plan)]
    if len(set(op_ids)) != len(op_ids):
        raise PlanError("op_id repetido no plano")
    return dict(plan)


def load_plan(cfg: TestnetConfig, network: str) -> dict[str, Any]:
    """Lê e confere ``plano.json`` da rede (esquema, rede, ``op_id`` únicos, sem dona)."""
    path = plan_path(cfg, network)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PlanError(f"plano ausente: {path} (rode `plan --network {network}`)") from None
    except ValueError:
        raise PlanError(f"plano ilegível: {path}") from None
    chain_id = LOCAL_CHAIN_ID if network == "local" else cfg.network(network).chain_id
    return _validate_plan(document, network, chain_id)


def _write_once(path: Path, payload: bytes) -> None:
    from irisauth.chain.journal import durable_sync, sync_directory

    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, payload)
        durable_sync(fd)
    finally:
        os.close(fd)
    sync_directory(path.parent)


def _archive_name(path: Path) -> Path:
    n = 1
    while True:
        candidate = path.with_name(f"{path.stem}.{n}{path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


def write_plan(cfg: TestnetConfig, network: str, *, accounts: Mapping[str, str], supersede: bool = False,
               token_bytes: Callable[[int], bytes] = secrets.token_bytes, environ: Mapping[str, str] | None = None,
               created_at: str | None = None) -> PlanWriteResult:
    """Grava ``plano.json`` da rede uma única vez (``O_EXCL``, trava A18).

    Na área do repositório exige ``IRISAUTH_CODE_ID`` (cópia congelada). Com o plano já gravado,
    recusa, salvo ``supersede=True`` e só enquanto ``PROTOCOLO.json`` não existir: o anterior é
    arquivado como ``plano.<n>.json`` (nunca apagado).
    """
    from irisauth.testnet.protocol import protocol_path

    code_id = cfg.require_code_id("plan", environ)
    path = plan_path(cfg, network)
    if supersede and protocol_path(cfg).exists():
        raise PlanError("PROTOCOLO.json já existe: o plano não pode mais ser refeito (use as sessões sobressalentes)")
    if path.exists() and not supersede:
        raise PlanError(f"plano já gravado: {path} (gravação única; --supersede só antes do protocolo)")
    plan = build_plan(cfg, network, accounts=accounts, token_bytes=token_bytes, created_at=created_at,
                      code_id=code_id)
    archived: Path | None = None
    if path.exists():
        archived = _archive_name(path)
        plan["supersedes"] = {"file": archived.name, "sha256": sha256_file(path)}
        os.rename(path, archived)
    payload = (json.dumps(plan, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")
    _write_once(path, payload)
    return PlanWriteResult(path=path, sha256=sha256_file(path), archived=archived, plan=plan)
