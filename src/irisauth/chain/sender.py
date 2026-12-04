"""Remetente assinado da etapa em testnet: taxas, nonce local, gás por estimativa, tetos, envio e espera.

``SignedSender`` é o único caminho do projeto entre uma intenção de transação (``TxIntent``) e a
rede pública. Ele não fala com a rede por conta própria: toda leitura passa por ``RpcGuard.call``
e todo envio por ``RpcGuard.send_raw`` (que faz ``eth_chainId`` no mesmo ponto imediatamente
antes de cada ``eth_sendRawTransaction``); toda assinatura passa por ``Wallet.sign`` (que confere
a ``SigningPolicy``); nada é enviado sem a linha ``SIGNED`` sincronizada no ``Journal``; e o
gasto é conferido no ``SpendLedger`` antes de assinar.

Fluxo de ``prepare`` e ``submit`` (seção 2.3 do projeto, passos 1 a 9):

1. o remetente pertence à carteira e ela pode assinar (com ``execute``);
2. conferência prévia de ``eth_chainId`` no ponto de envio, para falhar cedo;
3. cabeçalho ``latest``: em rede pública a cabeça tem de ter até ``head_max_age_s`` (se passar,
   espera um slot e repete; não é recusa) e dá a taxa base;
4. taxas pela ``FeePolicy``: ``maxFeePerGas = min(teto, 2 × ceil(base × 9/8) + gorjeta)``; se
   ``ceil(base × 9/8) + gorjeta`` passa do teto, nada é assinado: espera um slot, até 50;
5. gás: ``eth_estimateGas`` no bloco âncora (o maior bloco de recibo já visto), vezes a margem,
   limitado pelo teto da operação; estimativa acima do teto é recusa (trava A11); reversão na
   estimativa vira ``ContractRevert`` e nada é assinado (A12), salvo a sonda negativa marcada
   (``expect_revert``, com ``gas_limit`` explícito). Com ``limit_source: ceiling`` o limite é o
   teto e a estimativa fica só como simulação;
6. tetos: ``gás × maxFee ≤ max_tx_fee``; taxas confirmadas + reservadas + esta ``≤ max_total_fee``;
   abastecimento cumulativo; o saldo do remetente cobre a reserva;
7. nonce local (``max(eth_getTransactionCount(latest)`` em ``send`` e ``witness``, maior nonce
   assinado no diário ``+ 1)``; nunca ``pending``); conta do mnemônico com nonce na cadeia à
   frente do diário é parada (``ContractStateMismatch``, trava A15); a dona em modo chave
   própria é ressincronizada (evento ``OWNER_EXTERNAL_USE``) se não tiver operação em aberto;
8. sem ``execute``: grava ``DRY_RUN`` e para. Com: ``Wallet.sign`` (mede ``L_sign``), bruto na
   área de pendentes, linha ``SIGNED`` com sincronização física;
9. ``submit``: ``guard.reserve(2)`` (a espera pelas fichas fica fora do cronômetro) e
   ``guard.send_raw(bruto, before_send=marca_t0)``. Depois de erro no envio, consulta a
   transação e o recibo pelo hash calculado localmente por até 2 slots antes de classificar
   (o Hardhat em automine devolve erro para transação revertida que foi minerada).

``wait`` sonda o recibo no ponto de envio (``L_inc`` vai de ``t0`` à primeira resposta não nula),
retransmite o mesmo bruto a cada ``rebroadcast_after_s`` se o nó não conhece a transação, marca
``CENSORED`` (X1) sem recibo em ``timeout_s`` e faz no máximo uma substituição automática.
As linhas ``SENT`` são gravadas depois do recibo, junto com ``RECEIPT``: nenhuma sincronização
física cai dentro da região cronometrada. ``Δ_cadeia``, ``d_obs`` e ``k_slot`` do ``RECEIPT`` usam o
relógio de parede corrigido pelo desvio SNTP do gancho ``set_clock_offset`` (5.2), e erro de RPC no
envio resolvido pelo mesmo bruto marca X2. ``reconcile`` é a retomada idempotente (seção 6.9) e
``burn_open`` consome, com uma autotransferência de valor zero, o nonce de uma operação assinada
e nunca minerada (trava B7).

Exemplo (nó local, contas públicas do Hardhat):
    from irisauth.chain.sender import GasPolicy, SignedSender, TxIntent
    sender = SignedSender(wallet=wallet, guard=guard, policy=policy, fees=fees, gas=GasPolicy(ceilings=...),
                          ledger=ledger, journal=journal, execute=True)
    prepared = sender.prepare(TxIntent(op_id="s00:u01:01", operation="registerTemplate",
                                       sender=wallet.operators[0], to=contract, data=calldata))
    pending = sender.submit(prepared)
    result, receipt = sender.wait(pending, timeout_s=600)

O caminho local do roteiro (``IrisRegistryClient`` com contas desbloqueadas) não passa por aqui.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from typing import Any, Callable, Final, Literal, Mapping, Sequence

from eth_account.typed_transactions import TypedTransaction
from eth_utils import to_checksum_address
from hexbytes import HexBytes
from web3.utils.address import get_create_address

from irisauth.chain.client import ChainError, ContractRevert, TransactionTimeout, TxResult, _revert_data
from irisauth.chain.journal import JournalConflict
from irisauth.chain.networks import (
    HARD_CAPS,
    LOCAL_CHAIN_ID,
    TX_GAS_LIMIT_CAP,
    BudgetExceeded,
    ContractStateMismatch,
    FeeCapExceeded,
    FeePolicy,
    SafetyRefusal,
    assert_chain_allowed,
    calldata_cost,
    redact_url,
)
from irisauth.chain.rpcguard import RpcGuard, RpcResponseError, RpcTransportError
from irisauth.testnet.timing import chain_delta_ms as _chain_delta_ms  # só biblioteca padrão: sem ciclo de importação

__all__ = [
    "OPERATION_NAMES",
    "GasPolicy",
    "SpendCaps",
    "TxIntent",
    "PreparedTx",
    "SendAttempt",
    "Pending",
    "SignedTxResult",
    "SignedSender",
    "InsufficientFunds",
    "OutOfGas",
    "NonceSyncError",
    "HeadStale",
]

log = logging.getLogger(__name__)

#: Operações que o remetente conhece (as mesmas chaves de ``gas.ceilings`` em ``configs/testnet.yaml``).
OPERATION_NAMES: Final[tuple[str, ...]] = (
    "deploy", "setOperator", "registerTemplate", "logVerification", "revokeTemplate", "reissueTemplate", "transfer",
)
#: Teto "infinito" para os contadores sem teto (só no nó local).
_UNLIMITED: Final[int] = 10**40
#: Campos que o próprio remetente grava nas linhas do diário; ``TxIntent.meta`` não os sobrepõe.
_RESERVED_META: Final[frozenset[str]] = frozenset({
    "v", "seq", "session", "event", "op_id", "ts", "wall_ns", "mono_ns",
    "operation", "function", "sender", "nonce", "tx_hash", "to", "value_wei", "gas_limit", "gas_estimate",
    "gas_source", "limit_source", "max_fee_per_gas_wei", "max_priority_fee_per_gas_wei", "base_fee_wei",
    "calldata_bytes", "calldata_zero_bytes", "sign_ms", "timed", "chain_id", "head_number", "expect_revert",
    "at_block", "predicted_address", "burns", "tip_wei", "balance_ok", "reserve_wei", "estimate_error",
})
#: "Já conhecida": o nó já tem a transação (retransmissão ou resposta perdida). É sucesso.
_ALREADY_KNOWN = ("already known", "known transaction", "already imported", "alreadyknown")
#: Idade máxima de um bruto pendente na retomada antes de ir direto à substituição (6.4).
_RESUME_REPLACE_AFTER_S: Final[float] = 600.0


# ---------------------------------------------------------------------------- erros
class InsufficientFunds(BudgetExceeded):
    """O saldo do remetente não cobre ``gás × maxFeePerGas + valor``: nada é assinado (código 2)."""


class OutOfGas(ContractRevert):
    """Transação minerada com ``status 0`` e ``gasUsed`` igual ao limite: erro de configuração de gás; parar."""


class NonceSyncError(ChainError):
    """``send`` e ``witness`` não concordaram sobre o nonce da conta depois das esperas: tentar de novo."""


class HeadStale(RpcTransportError):
    """A cabeça da cadeia no ponto de envio passou da idade máxima depois das esperas (falha temporária)."""


# ---------------------------------------------------------------------------- políticas
def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} deve ser inteiro positivo")
    return value


@dataclass(frozen=True)
class GasPolicy:
    """Limite de gás por estimativa com margem e teto por operação (seção 2.5, chave ``gas``).

    Attributes:
        ceilings: teto de gás por operação (as chaves de ``OPERATION_NAMES``). Operação sem teto é
            recusa: nada é assinado sem um teto conhecido.
        margin: margem sobre a estimativa das chamadas de contrato e da implantação (1,25).
        transfer_margin: margem das transferências (1,05).
        limit_source: ``"estimate"`` (padrão) ou ``"ceiling"`` (só pelo adendo: o limite é o teto
            da operação e a estimativa fica apenas como simulação).
        expected: gás esperado por operação (``gas.expected``); só para o ensaio, quando a
            estimativa no nó não é possível (fonte ``tabela``).
    """

    ceilings: Mapping[str, int]
    margin: float = 1.25
    transfer_margin: float = 1.05
    limit_source: Literal["estimate", "ceiling"] = "estimate"
    expected: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.ceilings, Mapping) or not self.ceilings:
            raise ValueError("gas.ceilings deve mapear operação -> teto de gás")
        ceilings = {}
        for name, value in self.ceilings.items():
            ceilings[str(name)] = _positive_int(value, f"gas.ceilings.{name}")
            if ceilings[str(name)] > TX_GAS_LIMIT_CAP:
                raise ValueError(f"gas.ceilings.{name} acima do limite por transação de {TX_GAS_LIMIT_CAP} (EIP-7825)")
        expected = {str(name): _positive_int(value, f"gas.expected.{name}") for name, value in dict(self.expected).items()}
        for label in ("margin", "transfer_margin"):
            value = float(getattr(self, label))
            if not math.isfinite(value) or value < 1.0:
                raise ValueError(f"gas.{label} deve ser finita e pelo menos 1,0")
        if self.limit_source not in ("estimate", "ceiling"):
            raise ValueError('gas.limit_source deve ser "estimate" ou "ceiling"')
        object.__setattr__(self, "ceilings", dict(ceilings))
        object.__setattr__(self, "expected", dict(expected))

    def ceiling(self, operation: str) -> int:
        """Teto de gás da operação; operação sem teto é ``SafetyRefusal``."""
        try:
            return self.ceilings[operation]
        except KeyError:
            raise SafetyRefusal(f"operação {operation!r} sem teto de gás na configuração: nada é assinado") from None

    def margin_for(self, operation: str) -> float:
        return float(self.transfer_margin if operation == "transfer" else self.margin)

    def limit_for(self, operation: str, estimate: int) -> int:
        """``ceil(estimativa × margem)`` em aritmética exata (sem erro de ponto flutuante)."""
        return math.ceil(Fraction(str(self.margin_for(operation))) * int(estimate))


@dataclass(frozen=True)
class SpendCaps:
    """Tetos de gasto que o remetente confere no ``SpendLedger`` antes de assinar (trava A9).

    ``None`` significa sem teto (só no nó local); em rede pública valem no mínimo os tetos do
    código (``HARD_CAPS``), que o ``SpendLedger`` também confere.
    """

    max_total_fee_wei: int | None
    max_tx_fee_wei: int | None
    max_funding_wei: int | None

    @classmethod
    def for_chain(cls, chain_id: int, *, max_tx_fee_wei: int | None = None) -> "SpendCaps":
        """Tetos máximos do código para a rede (``HARD_CAPS``), com o teto por transação dado."""
        cap = HARD_CAPS[chain_id]
        return cls(cap.max_total_fee_wei, max_tx_fee_wei, cap.max_funding_wei)


# ---------------------------------------------------------------------------- intenção e estados
@dataclass(frozen=True)
class TxIntent:
    """O que o plano quer enviar (montado pelo cliente assinado a partir do contexto ``intent``).

    Attributes:
        op_id: identificador da operação no plano; uma linha ``SIGNED`` por ``op_id``, para sempre.
        operation: função do contrato, ``"deploy"`` ou ``"transfer"`` (chave de ``gas.ceilings``).
        sender, to, data, value_wei: a transação (``to=None`` só na implantação).
        timed: cronometrada (gorjeta ``priority``) ou não (``untimed_priority``).
        tip_wei: gorjeta de um braço do plano (degrau 3), no lugar da gorjeta da classe.
        at_block: bloco mínimo para estimar (ler o que acabou de escrever).
        expect_revert: só nas sondas negativas marcadas no plano: nome do erro esperado.
        gas_limit: só com ``expect_revert`` (a estimativa reverteria).
        meta: campos extras para a linha ``SIGNED`` (passo, papel, usuário...), sem sobrepor os do remetente.
    """

    op_id: str
    operation: str
    sender: str
    to: str | None
    data: str
    value_wei: int = 0
    timed: bool = True
    tip_wei: int | None = None
    at_block: int | None = None
    expect_revert: str | None = None
    gas_limit: int | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class PreparedTx:
    """Resultado de ``prepare``: a transação conferida e, com ``execute``, assinada (o bruto não vai a ``repr``)."""

    intent: TxIntent
    chain_id: int
    sender: str
    nonce: int
    gas_limit: int
    gas_estimate: int | None
    gas_source: str
    limit_source: str
    max_fee_per_gas_wei: int
    max_priority_fee_per_gas_wei: int
    base_fee_wei: int
    head_number: int | None
    calldata_bytes: int
    calldata_zero_bytes: int
    reserve_wei: int
    balance_wei: int | None
    predicted_address: str | None = None
    estimate_error: str | None = None
    signed: Any = field(default=None, repr=False)
    sign_ms: float | None = None

    @property
    def dry_run(self) -> bool:
        """Verdadeiro quando nada foi assinado (ensaio)."""
        return self.signed is None

    @property
    def tx_hash(self) -> str | None:
        return None if self.signed is None else self.signed.tx_hash

    @property
    def op_id(self) -> str:
        return self.intent.op_id


@dataclass
class SendAttempt:
    """Uma chamada de ``send_raw`` que o nó aceitou (ou cuja transação foi achada pelo hash local)."""

    attempt: int
    tx_hash: str
    endpoint: str
    t0_perf: float
    t0_wall_ns: int
    t0_mono_ns: int
    sub_ms: float
    limiter_wait_ms: float
    rpc_error: str | None = None
    #: desvio SNTP (ms, o que se SOMA ao relógio local) vigente em ``t0``; ``None`` sem correção conhecida.
    clock_offset_ms: float | None = None


@dataclass
class Pending:
    """Transação em voo de uma operação (original e substitutas têm o mesmo remetente e nonce).

    ``t_start`` (``t0`` no relógio de alta resolução) e ``t_submitted`` têm os mesmos nomes do
    ``_Pending`` do cliente local; ``sender``, ``to`` e ``data`` servem a ``_replay_revert``.
    """

    op_id: str
    operation: str
    sender: str
    to: str | None
    data: str
    value_wei: int
    nonce: int
    chain_id: int
    gas_limit: int
    max_fee_per_gas_wei: int
    max_priority_fee_per_gas_wei: int
    tx_hash: str
    tx_hashes: list[str]
    raws: dict[str, bytes] = field(default_factory=dict, repr=False)
    prepared: PreparedTx | None = field(default=None, repr=False)
    t_start: float | None = None
    t_submitted: float | None = None
    attempts: list[SendAttempt] = field(default_factory=list)
    deferred: list[tuple[str, dict]] = field(default_factory=list, repr=False)
    replaced: bool = False
    resumed: bool = False
    censored: bool = False
    rebroadcasts: int = 0
    replacements: int = 0
    marks: set[str] = field(default_factory=set)
    revert_info: tuple[str | None, dict, str] | None = None

    @property
    def first_attempt(self) -> SendAttempt | None:
        return self.attempts[0] if self.attempts else None


@dataclass
class SignedTxResult(TxResult):
    """``TxResult`` do caminho público, com os campos que o cliente local não tem.

    Os campos extras ficam aqui, e não em ``TxResult``, para que ``TxResult.to_dict()`` dos
    resultados locais não ganhe chaves. ``latency_ms`` é ``L_inc`` (de ``t0`` à primeira resposta
    não nula de ``eth_getTransactionReceipt``) e ``submit_ms`` é ``L_sub``.
    """

    op_id: str | None = None
    chain_id: int | None = None
    gas_limit: int | None = None
    gas_estimate: int | None = None
    effective_gas_price_wei: int | None = None
    fee_wei: int | None = None
    block_hash: str | None = None
    block_timestamp: int | None = None
    max_fee_per_gas_wei: int | None = None
    max_priority_fee_per_gas_wei: int | None = None
    base_fee_wei: int | None = None
    sign_ms: float | None = None
    t0_wall_ns: int | None = None
    t0_mono_ns: int | None = None
    endpoint: str | None = None
    replaced: bool = False
    resumed: bool = False
    censored: bool = False
    out_of_gas: bool = False
    revert_reason: str | None = None


# ---------------------------------------------------------------------------- utilitários
def _hex_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value, 16) if isinstance(value, str) else int(value)
    except (TypeError, ValueError):
        return None


def _host_label(guard: RpcGuard, role: str = "send") -> str:
    """``host[:porta]`` do ponto vigente (sem esquema, sem caminho): é o que vai para o diário."""
    shown = redact_url(guard.endpoint_for(role).url)
    return shown.split("://", 1)[-1]


def _bump(value: int, percent: float) -> int:
    """``ceil(valor × (1 + percent/100)) + 1``: a regra de substituição (6.4)."""
    return math.ceil(Fraction(str(1.0 + float(percent) / 100.0)) * int(value)) + 1


def _parse_ts(text: Any) -> float | None:
    if not isinstance(text, str):
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _decode_raw(raw: bytes) -> dict[str, Any]:
    """Campos de um bruto tipo 2 (para reconstruir uma operação pendente na retomada)."""
    decoded = dict(TypedTransaction.from_bytes(HexBytes(raw)).as_dict())
    to = decoded.get("to") or b""
    to_bytes = bytes(to) if not isinstance(to, str) else bytes.fromhex(to[2:])
    return {
        "nonce": int(decoded["nonce"]),
        "gas": int(decoded["gas"]),
        "max_fee": int(decoded["maxFeePerGas"]),
        "tip": int(decoded["maxPriorityFeePerGas"]),
        "value": int(decoded.get("value", 0)),
        "data": "0x" + bytes(decoded.get("data") or b"").hex(),
        "to": to_checksum_address(to_bytes) if len(to_bytes) == 20 else None,
        "chain_id": int(decoded["chainId"]),
    }


def _is_revert(exc: RpcResponseError) -> bool:
    return exc.code == 3 or _revert_data(exc.rpc_data) is not None or "revert" in exc.rpc_message.lower()


def _no_decoder(data: str) -> tuple[str | None, dict]:
    return None, {}


# ---------------------------------------------------------------------------- remetente
class SignedSender:
    """Remetente assinado de uma rede: prepara, assina, envia, espera, substitui, retoma e consome nonces.

    Args:
        wallet: ``Wallet`` (assina) ou ``PublicWallet`` (ensaio: só endereços).
        guard: ``RpcGuard`` da rede; com ``execute``, ``allow_send=True``.
        policy: ``SigningPolicy`` da campanha (destinos, valores e tetos de assinatura).
        fees: ``FeePolicy`` da rede.
        gas: ``GasPolicy`` da rede.
        ledger: ``SpendLedger`` reconstruído dos diários da rede.
        journal: ``Journal`` da sessão (com o histórico da rede).
        execute: ``False`` (padrão) grava ``DRY_RUN`` e nunca assina nem envia.
        caps: tetos de gasto (padrão: ``HARD_CAPS`` da rede e ``policy.max_fee_per_tx_wei``).
        slot_seconds: duração do slot, para as esperas (12 em rede pública; 1 no nó local).
        head_max_age_s: idade máxima da cabeça (60 em rede pública; ``None`` desliga, padrão local).
        receipt_poll_ms, rebroadcast_after_s: sondagem do recibo e retransmissão (6.3).
        replacement_auto, bump_percent: substituições automáticas por censura e aumento das taxas (6.4).
        strict_nonce: trava A15 (padrão: ligada em rede pública, desligada no nó local, onde as
            contas públicas do Hardhat são compartilhadas entre clientes).
        mainnet_check: chamada com os endereços da carteira na construção; obrigatória com
            ``execute`` em rede pública (trava A14: ``wallet.mainnet_usage`` mais a decisão das flags).
        send_attempts: tentativas de envio do mesmo bruto depois de falha de transporte.
        rpc_floor: grava ``RPC_FLOOR`` (uma ida e volta nula) depois de cada recibo, fora do cronômetro.
        clock_offset: gancho do desvio SNTP (ver ``set_clock_offset``); ``None`` (padrão) não corrige.
        sleep, clock: pontos de injeção dos testes (esperas e prazos; o cronômetro é ``perf_counter``).
    """

    def __init__(
        self,
        *,
        wallet: Any,
        guard: RpcGuard,
        policy: Any,
        fees: FeePolicy,
        gas: GasPolicy,
        ledger: Any,
        journal: Any,
        execute: bool = False,
        caps: SpendCaps | None = None,
        slot_seconds: float | None = None,
        head_max_age_s: float | None | Literal["auto"] = "auto",
        head_max_waits: int = 10,
        fee_wait_slots: int = 50,
        receipt_poll_ms: float = 500.0,
        rebroadcast_after_s: float = 60.0,
        replacement_auto: int = 1,
        bump_percent: float = 12.5,
        strict_nonce: bool | None = None,
        mainnet_check: Callable[[Sequence[str]], None] | None = None,
        send_attempts: int = 3,
        rpc_floor: bool = True,
        decode_error: Callable[[str], tuple[str | None, dict]] | None = None,
        clock_offset: Callable[[], float | None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(guard, RpcGuard):
            raise TypeError("guard deve ser um RpcGuard")
        if not isinstance(fees, FeePolicy) or not isinstance(gas, GasPolicy):
            raise TypeError("fees deve ser FeePolicy e gas deve ser GasPolicy")
        if journal is None or ledger is None:
            raise TypeError("journal e ledger são obrigatórios: nada é assinado sem diário e razão de gastos")
        chain_id = int(policy.chain_id)
        assert_chain_allowed(chain_id)
        if guard.chain_id != chain_id:
            raise SafetyRefusal(f"guarda do chain ID {guard.chain_id} e política do chain ID {chain_id}")
        wallet_chain = getattr(wallet, "chain_id", None)
        if wallet_chain is not None and wallet_chain != chain_id:
            raise SafetyRefusal(f"carteira do chain ID {wallet_chain} e política do chain ID {chain_id}")
        fees.assert_within_hard_cap(chain_id)
        if fees.max_fee_cap_wei > policy.max_fee_per_gas_wei:
            raise SafetyRefusal("teto de taxa por gás da FeePolicy acima do teto da política de assinatura")
        self.execute = bool(execute)
        if self.execute:
            if not getattr(wallet, "can_sign", False):
                raise SafetyRefusal("execução pedida com carteira que não assina (PublicWallet): use o ensaio")
            if not guard.allow_send:
                raise SafetyRefusal("execução pedida com guarda de ensaio (allow_send=False)")
            if chain_id != LOCAL_CHAIN_ID:
                if mainnet_check is None:
                    raise SafetyRefusal("execução em rede pública sem a sonda de mainnet das contas (trava A14)")
                mainnet_check(list(wallet.addresses))
        if send_attempts < 1 or replacement_auto < 0 or fee_wait_slots < 0 or head_max_waits < 0:
            raise ValueError("send_attempts, replacement_auto, fee_wait_slots e head_max_waits inválidos")
        self.wallet = wallet
        self.guard = guard
        self.policy = policy
        self.fees = fees
        self.gas = gas
        self.ledger = ledger
        self.journal = journal
        self.chain_id = chain_id
        self.local = chain_id == LOCAL_CHAIN_ID
        self.caps = caps if caps is not None else SpendCaps.for_chain(chain_id, max_tx_fee_wei=policy.max_fee_per_tx_wei)
        self.slot_seconds = float(slot_seconds if slot_seconds is not None else (1.0 if self.local else 12.0))
        if head_max_age_s == "auto":
            head_max_age_s = None if self.local else 60.0
        self.head_max_age_s = None if head_max_age_s is None else float(head_max_age_s)
        self.head_max_waits = int(head_max_waits)
        self.fee_wait_slots = int(fee_wait_slots)
        self.receipt_poll_ms = float(receipt_poll_ms)
        self.rebroadcast_after_s = float(rebroadcast_after_s)
        self.replacement_auto = int(replacement_auto)
        self.bump_percent = float(bump_percent)
        self.strict_nonce = (not self.local) if strict_nonce is None else bool(strict_nonce)
        self.send_attempts = int(send_attempts)
        self.rpc_floor = bool(rpc_floor)
        self.decode_error = decode_error or _no_decoder
        self._clock_offset: Callable[[], float | None] | None = None
        if clock_offset is not None:
            self.set_clock_offset(clock_offset)
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.RLock()
        self._nonces: dict[str, int] = {}
        self._dry_nonces: dict[str, int] = {}
        self.anchor_block: int | None = None
        self.addresses: list[str] = list(wallet.addresses)

    def __repr__(self) -> str:
        return (f"SignedSender(chain_id={self.chain_id}, execute={self.execute}, contas={len(self.addresses)}, "
                f"ancora={self.anchor_block})")

    # ------------------------------------------------------------------ configuração em uso
    def set_error_decoder(self, decode_error: Callable[[str], tuple[str | None, dict]]) -> None:
        """Decodificador de dados de reversão (o cliente assinado passa o ``_decode_error`` do ABI)."""
        self.decode_error = decode_error

    def set_clock_offset(self, clock_offset: Callable[[], float | None] | None) -> None:
        """Gancho do desvio SNTP para ``Δ_cadeia``, ``d_obs`` e ``k_slot`` (seção 5.2 do projeto).

        ``clock_offset()`` devolve o desvio vigente em ms, na convenção de ``timing.slot_phase_s`` e
        ``timing.chain_delta_ms``: o desvio é o que se SOMA ao relógio local para obter o relógio
        corrigido. ``None`` (sem medida SNTP, como no nó local) não corrige. O gancho é chamado logo
        depois de cada envio aceito, fora da região cronometrada, e o valor fica na tentativa
        (``SendAttempt.clock_offset_ms``); com valor numérico, o ``RECEIPT`` traz ``clock_offset_ms`` e
        os três campos já corrigidos. ``None`` aqui remove o gancho.
        """
        if clock_offset is not None and not callable(clock_offset):
            raise TypeError("clock_offset deve ser uma função sem argumentos que devolve ms ou None")
        self._clock_offset = clock_offset

    def _offset_now(self) -> float | None:
        """Desvio SNTP vigente pelo gancho; falha ou valor não finito vira ``None`` (sem correção, com aviso)."""
        hook = self._clock_offset
        if hook is None:
            return None
        try:
            value = hook()
        except Exception as exc:  # noqa: BLE001 - o gancho nunca derruba uma transação em voo
            log.warning("gancho do desvio SNTP falhou (%s): medida sem correção", type(exc).__name__)
            return None
        if value is None or isinstance(value, bool):
            return None
        try:
            offset = float(value)
        except (TypeError, ValueError):
            return None
        return offset if math.isfinite(offset) else None

    def bind_contract(self, address: str) -> None:
        """Fixa o contrato da campanha na política (depois da implantação ou ao ler o registro).

        Só vale se a política ainda não tem contrato, ou se já é o mesmo; depois disso a
        política não aceita mais implantação.
        """
        target = to_checksum_address(address)
        with self._lock:
            current = self.policy.contract
            if current is not None and current != target:
                raise SafetyRefusal(f"a política já é do contrato {current}; recusado trocar para {target}")
            if current is None:
                self.policy = dataclasses.replace(self.policy, contract=target, allow_deploy=False)

    def read_block_tag(self) -> str:
        """Bloco das leituras (``eth_call``): o âncora (maior bloco de recibo já visto) ou ``latest``."""
        return hex(self.anchor_block) if self.anchor_block is not None else "latest"

    def note_block(self, number: int | None) -> None:
        """Avança o bloco âncora (nunca recua)."""
        if number is None:
            return
        with self._lock:
            self.anchor_block = number if self.anchor_block is None else max(self.anchor_block, int(number))

    # ------------------------------------------------------------------ nonce
    def next_nonce(self, sender: str) -> int:
        """Próximo nonce do remetente pelo contador local (sincronizado com a cadeia só no primeiro uso)."""
        account = to_checksum_address(sender)
        with self._lock:
            return self._nonce_for(account)

    def _chain_nonce(self, sender: str, role: str = "send") -> int:
        value = _hex_int(self.guard.call("eth_getTransactionCount", [sender, "latest"], role=role))
        if value is None:
            raise ChainError("resposta de eth_getTransactionCount ilegível")
        return value

    def _conference_role(self) -> str | None:
        try:
            return self.guard.conference_role()
        except SafetyRefusal:
            return None

    def _agreed_chain_nonce(self, sender: str) -> int:
        """``eth_getTransactionCount(latest)`` em ``send`` e na testemunha; os dois têm de concordar (6.2)."""
        role = self._conference_role()
        for attempt in range(self.head_max_waits + 1):
            send_value = self._chain_nonce(sender)
            if role is None:
                return send_value
            witness_value = self._chain_nonce(sender, role="witness")
            if send_value == witness_value:
                return send_value
            if attempt < self.head_max_waits:
                self._sleep(self.slot_seconds)
        raise NonceSyncError(f"send e witness discordam do nonce de {sender} depois de {self.head_max_waits} slots")

    def _nonce_for(self, sender: str) -> int:
        journal_max = self.journal.index.max_signed_nonce(sender)
        journal_next = journal_max + 1 if journal_max is not None else 0
        if sender not in self._nonces:
            chain = self._agreed_chain_nonce(sender)
            if chain > journal_next:
                self._nonce_ahead(sender, chain, journal_next)
            self._nonces[sender] = max(chain, journal_next)
        return max(self._nonces[sender], journal_next)

    def _nonce_ahead(self, sender: str, chain: int, journal_next: int) -> None:
        """Nonce na cadeia à frente do diário, sem transação conhecida (trava A15)."""
        if not self.strict_nonce:
            return
        owner_own_key = sender == self.wallet.owner and getattr(self.wallet, "owner_source", None) == "private_key"
        if owner_own_key:
            open_ops = [op for op in self.journal.open_ops() if str(op.get("sender", "")).lower() == sender.lower()]
            if open_ops:
                raise ContractStateMismatch(
                    f"dona {sender} usada por fora (nonce {chain} na cadeia, {journal_next} pelo diário) com "
                    f"{len(open_ops)} operação(ões) em aberto: parada; decisão humana"
                )
            self.journal.append("OWNER_EXTERNAL_USE", None, owner=sender, chain_nonce=chain, journal_nonce=journal_next)
            log.warning("dona %s usada por fora da campanha: contador ressincronizado", sender)
            return
        raise ContractStateMismatch(
            f"nonce de {sender} na cadeia ({chain}) à frente do diário ({journal_next}) sem transação conhecida: "
            "chave usada fora da campanha? parada; decisão humana"
        )

    # ------------------------------------------------------------------ leitura da cadeia
    def _check_chain(self) -> None:
        answer = _hex_int(self.guard.call("eth_chainId"))
        if answer != self.chain_id:
            raise SafetyRefusal(f"o ponto de envio respondeu chain ID {answer}, e a campanha é do {self.chain_id}")

    def _fresh_head(self) -> dict:
        """Cabeçalho ``latest`` com idade dentro do limite (espera um slot e repete; não é recusa)."""
        for attempt in range(self.head_max_waits + 1):
            header = self.guard.call("eth_getBlockByNumber", ["latest", False])
            if not isinstance(header, Mapping):
                raise ChainError("o ponto de envio não devolveu o cabeçalho latest")
            if self.head_max_age_s is None:
                return dict(header)
            age = time.time() - (_hex_int(header.get("timestamp")) or 0)
            if age <= self.head_max_age_s:
                return dict(header)
            if attempt < self.head_max_waits:
                self._sleep(self.slot_seconds)
        raise HeadStale(f"cabeça do ponto de envio com mais de {self.head_max_age_s:.0f} s depois de {self.head_max_waits} esperas")

    def _quote(self, *, timed: bool, tip_wei: int | None) -> tuple[dict, int, int, int]:
        """Cabeçalho, taxa base e taxas; espera até ``fee_wait_slots`` slots se a taxa base passar do teto."""
        last: FeeCapExceeded | None = None
        for attempt in range(self.fee_wait_slots + 1):
            header = self._fresh_head()
            base = _hex_int(header.get("baseFeePerGas"))
            if base is None:
                raise SafetyRefusal("cabeçalho sem baseFeePerGas: a rede não é EIP-1559; nada é assinado")
            try:
                max_fee, tip = self.fees.fees(base, timed=timed, tip_wei=tip_wei)
                return header, base, max_fee, tip
            except FeeCapExceeded as exc:
                last = exc
            if attempt < self.fee_wait_slots:
                self._sleep(self.slot_seconds)
        assert last is not None
        raise FeeCapExceeded(f"{last} (depois de {self.fee_wait_slots} slots de espera)")

    def _balance(self, sender: str) -> int:
        value = _hex_int(self.guard.call("eth_getBalance", [sender, "latest"]))
        if value is None:
            raise ChainError("resposta de eth_getBalance ilegível")
        return value

    def _estimate(self, intent: TxIntent, sender: str) -> int:
        call: dict[str, Any] = {"from": sender, "data": intent.data, "value": hex(int(intent.value_wei))}
        if intent.to is not None:
            call["to"] = intent.to
        blocks = [b for b in (self.anchor_block, intent.at_block) if b is not None]
        tag = hex(max(blocks)) if blocks else "latest"
        value = _hex_int(self.guard.call("eth_estimateGas", [call, tag]))
        if value is None:
            raise ChainError("resposta de eth_estimateGas ilegível")
        return value

    def _revert(self, operation: str, exc: RpcResponseError) -> ContractRevert:
        data = _revert_data(exc.rpc_data) or "0x"
        name, args = self.decode_error(data)
        return ContractRevert(operation, name, args, data, message=exc.rpc_message[:200])

    # ------------------------------------------------------------------ preparação
    def _check_intent(self, intent: TxIntent) -> str:
        if not isinstance(intent, TxIntent):
            raise TypeError("prepare espera um TxIntent")
        if not isinstance(intent.op_id, str) or not intent.op_id or len(intent.op_id) > 200 or "\n" in intent.op_id:
            raise SafetyRefusal("operação sem op_id válido: não existe envio público sem identificador do plano")
        if intent.gas_limit is not None and intent.expect_revert is None:
            raise SafetyRefusal("gas_limit explícito só nas sondas negativas (com expect_revert)")
        if intent.expect_revert is not None and intent.gas_limit is None:
            raise SafetyRefusal("sonda negativa (expect_revert) exige gas_limit explícito: a estimativa reverteria")
        if not isinstance(intent.value_wei, int) or isinstance(intent.value_wei, bool) or intent.value_wei < 0:
            raise SafetyRefusal("value_wei deve ser inteiro não negativo")
        clash = sorted(set(intent.meta) & _RESERVED_META)
        if clash:
            raise SafetyRefusal(f"campo(s) de meta reservado(s) pelo remetente: {', '.join(clash)}")
        sender = to_checksum_address(intent.sender)
        if not self.wallet.has(sender):
            raise SafetyRefusal(f"remetente {sender} não é conta da carteira")
        if self.journal.index.signed(intent.op_id):
            raise JournalConflict(f"op_id {intent.op_id} já tem linha SIGNED no diário: não se assina de novo")
        return sender

    def _gas(self, intent: TxIntent, sender: str) -> tuple[int, int | None, str, str, str | None]:
        """``(limite, estimativa, fonte da estimativa, fonte do limite, erro da estimativa)``."""
        ceiling = self.gas.ceiling(intent.operation)
        if intent.expect_revert is not None:
            limit = _positive_int(intent.gas_limit, "gas_limit")
            if limit > ceiling:
                raise SafetyRefusal(f"gas_limit {limit} da sonda negativa acima do teto de {ceiling} de {intent.operation}")
            try:
                self._estimate(intent, sender)
            except RpcResponseError as exc:
                if not _is_revert(exc):
                    raise
                revert = self._revert(intent.operation, exc)
                if revert.error_name != intent.expect_revert:
                    raise revert from None
                return limit, None, "plano", "plan", None
            raise SafetyRefusal(
                f"sonda negativa {intent.op_id} não reverteria (esperado {intent.expect_revert}): nada é assinado"
            )
        estimate: int | None
        source = "no"
        error: str | None = None
        try:
            estimate = self._estimate(intent, sender)
        except RpcResponseError as exc:
            revert = self._revert(intent.operation, exc) if _is_revert(exc) else None
            if self.execute:
                if revert is not None:
                    raise revert from None  # A12: a simulação reverteu; nada é assinado
                raise
            # ensaio: a estimativa no nó não é possível (contrato ou estado ainda inexistentes)
            error = (revert.error_name or "revert") if revert is not None else type(exc).__name__
            if intent.operation in self.gas.expected:
                estimate, source = self.gas.expected[intent.operation], "tabela"
            else:
                estimate, source = ceiling, "teto"
        if self.gas.limit_source == "ceiling":
            if estimate is not None and estimate > ceiling:
                raise SafetyRefusal(f"estimativa {estimate} de {intent.operation} acima do teto de {ceiling} (A11)")
            return ceiling, estimate, source, "ceiling", error
        limit = self.gas.limit_for(intent.operation, estimate) if source != "teto" else ceiling
        if limit > ceiling:
            raise SafetyRefusal(
                f"estimativa de {intent.operation} ({estimate} × {self.gas.margin_for(intent.operation)} = {limit}) "
                f"acima do teto de {ceiling}: sinal de regra mudada; nada é assinado (A11)"
            )
        return limit, estimate, source, "estimate", error

    def _funding_value(self, sender: str, to: str | None, value: int) -> int:
        if value and to is not None and to_checksum_address(to) != sender and self.wallet.has(to):
            return value
        return 0

    def _try_reserve(self, op_id: str, *, gas_limit: int, max_fee: int, funding: int) -> int:
        caps = self.caps
        worst = gas_limit * max_fee
        if caps.max_tx_fee_wei is not None and worst > caps.max_tx_fee_wei:
            raise BudgetExceeded(f"taxa máxima da transação ({worst} wei) acima do teto de {caps.max_tx_fee_wei} wei")
        return self.ledger.try_reserve(
            op_id, gas_limit=gas_limit, max_fee_wei=max_fee, funding_wei=funding,
            max_total_fee_wei=caps.max_total_fee_wei if caps.max_total_fee_wei is not None else _UNLIMITED,
            max_tx_fee_wei=caps.max_tx_fee_wei if caps.max_tx_fee_wei is not None else _UNLIMITED,
            max_funding_wei=caps.max_funding_wei if caps.max_funding_wei is not None else _UNLIMITED,
            chain_id=None if self.local else self.chain_id,
        )

    def prepare(self, intent: TxIntent) -> PreparedTx:
        """Passos 1 a 8: confere, estima, reserva, escolhe o nonce e (com ``execute``) assina e grava ``SIGNED``."""
        sender = self._check_intent(intent)
        to = None if intent.to is None else to_checksum_address(intent.to)
        self._check_chain()
        header, base, max_fee, tip = self._quote(timed=intent.timed, tip_wei=intent.tip_wei)
        gas_limit, estimate, gas_source, limit_source, estimate_error = self._gas(intent, sender)
        if gas_limit > self.policy.max_gas_limit:
            raise SafetyRefusal(f"limite de gás {gas_limit} acima do teto da política ({self.policy.max_gas_limit})")
        zeros, nonzeros, _ = calldata_cost(intent.data)
        funding = self._funding_value(sender, to, intent.value_wei)

        with self._lock:
            reserve = self._try_reserve(intent.op_id, gas_limit=gas_limit, max_fee=max_fee, funding=funding)
            try:
                balance = self._balance(sender)
                balance_ok = balance >= gas_limit * max_fee + intent.value_wei
                if self.execute and not balance_ok:
                    raise InsufficientFunds(
                        f"saldo de {sender} ({balance} wei) não cobre a reserva de {gas_limit * max_fee + intent.value_wei} "
                        "wei (gás × maxFeePerGas + valor): nada é assinado"
                    )
                if self.execute:
                    nonce = self._nonce_for(sender)
                    owner = self.journal.index.nonce_owner(sender, nonce)
                    if owner is not None:
                        raise JournalConflict(f"par (remetente, nonce {nonce}) já usado por {owner} no diário")
                else:
                    nonce = max(self._dry_nonces.get(sender, 0), self._nonce_for(sender))
            except BaseException:
                self.ledger.release(intent.op_id)
                raise
            predicted = get_create_address(sender, nonce) if to is None else None
            prepared = PreparedTx(
                intent=intent, chain_id=self.chain_id, sender=sender, nonce=nonce, gas_limit=gas_limit,
                gas_estimate=estimate, gas_source=gas_source, limit_source=limit_source,
                max_fee_per_gas_wei=max_fee, max_priority_fee_per_gas_wei=tip, base_fee_wei=base,
                head_number=_hex_int(header.get("number")), calldata_bytes=zeros + nonzeros,
                calldata_zero_bytes=zeros, reserve_wei=reserve, balance_wei=balance,
                predicted_address=predicted, estimate_error=estimate_error,
            )
            if not self.execute:
                self.ledger.release(intent.op_id)
                self._dry_nonces[sender] = nonce + 1
                self.journal.append("DRY_RUN", intent.op_id, **self._line_fields(prepared, dry=True),
                                    balance_ok=balance_ok, reserve_wei=reserve,
                                    **({"estimate_error": estimate_error} if estimate_error else {}))
                return prepared
            self._sign_and_record(prepared)
            return prepared

    def _line_fields(self, prepared: PreparedTx, *, dry: bool = False) -> dict[str, Any]:
        intent = prepared.intent
        fields: dict[str, Any] = {
            "operation": intent.operation, "function": intent.operation, "sender": prepared.sender,
            "nonce": prepared.nonce, "to": None if intent.to is None else to_checksum_address(intent.to),
            "value_wei": int(intent.value_wei), "gas_limit": prepared.gas_limit,
            "gas_source": prepared.gas_source, "limit_source": prepared.limit_source,
            "max_fee_per_gas_wei": prepared.max_fee_per_gas_wei,
            "max_priority_fee_per_gas_wei": prepared.max_priority_fee_per_gas_wei,
            "base_fee_wei": prepared.base_fee_wei, "calldata_bytes": prepared.calldata_bytes,
            "calldata_zero_bytes": prepared.calldata_zero_bytes, "timed": bool(intent.timed),
            "chain_id": self.chain_id,
        }
        if prepared.gas_estimate is not None:
            fields["gas_estimate"] = prepared.gas_estimate
        if prepared.head_number is not None:
            fields["head_number"] = prepared.head_number
        if intent.expect_revert is not None:
            fields["expect_revert"] = intent.expect_revert
        if intent.at_block is not None:
            fields["at_block"] = int(intent.at_block)
        if intent.tip_wei is not None:
            fields["tip_wei"] = int(intent.tip_wei)
        if prepared.predicted_address is not None:
            fields["predicted_address"] = prepared.predicted_address
        fields.update(dict(intent.meta))
        return fields

    def _sign_and_record(self, prepared: PreparedTx, *, burns: str | None = None, policy: Any = None) -> None:
        """Assina, grava o bruto na área de pendentes e a linha ``SIGNED`` (sincronizada) antes de ``t0``."""
        intent = prepared.intent
        wal_written = None
        try:
            signed = self.wallet.sign(
                prepared.sender, to=intent.to, data=intent.data, value_wei=int(intent.value_wei),
                gas=prepared.gas_limit, nonce=prepared.nonce, max_fee_per_gas_wei=prepared.max_fee_per_gas_wei,
                max_priority_fee_per_gas_wei=prepared.max_priority_fee_per_gas_wei, policy=policy or self.policy,
            )
            prepared.sign_ms = signed.sign_ns / 1e6
            wal_written = signed.tx_hash
            self.journal.wal_put(signed.tx_hash, "0x" + signed.raw.hex(), op_id=intent.op_id)
            fields = self._line_fields(prepared)
            if burns is not None:
                fields["burns"] = burns
            entry = self.journal.append("SIGNED", intent.op_id, tx_hash=signed.tx_hash, sign_ms=prepared.sign_ms, **fields)
        except BaseException:
            self.ledger.release(intent.op_id)
            if wal_written is not None and not self.journal.index.signed(intent.op_id):
                self.journal.wal_drop(wal_written)
            raise
        self.ledger.apply(entry)
        prepared.signed = signed
        self._nonces[prepared.sender] = max(self._nonces.get(prepared.sender, 0), prepared.nonce + 1)

    # ------------------------------------------------------------------ envio
    def submit(
        self,
        prepared: PreparedTx,
        *,
        sent_fields: Callable[[SendAttempt], Mapping[str, Any] | None] | None = None,
    ) -> Pending:
        """Passo 9: envia o bruto assinado (``t0`` imediatamente antes de ``eth_sendRawTransaction``).

        ``sent_fields(tentativa)`` (opcional) devolve campos extras para a linha ``SENT`` deste
        envio (a campanha grava ``pause_s``, ``load_1m``, ``heartbeat_ms`` e ``phase_s``). É
        chamado depois da resposta do nó, fora da região cronometrada, e não sobrepõe os campos
        do remetente; retransmissões e substituições posteriores não o recebem.
        """
        if prepared.signed is None:
            raise SafetyRefusal("transação do ensaio (DRY_RUN): nada foi assinado e nada é enviado")
        if not self.execute:
            raise SafetyRefusal("remetente de ensaio: nada é enviado")
        signed = prepared.signed
        intent = prepared.intent
        pending = Pending(
            op_id=intent.op_id, operation=intent.operation, sender=prepared.sender, to=intent.to,
            data=intent.data, value_wei=int(intent.value_wei), nonce=prepared.nonce, chain_id=self.chain_id,
            gas_limit=prepared.gas_limit, max_fee_per_gas_wei=prepared.max_fee_per_gas_wei,
            max_priority_fee_per_gas_wei=prepared.max_priority_fee_per_gas_wei, tx_hash=signed.tx_hash,
            tx_hashes=[signed.tx_hash], raws={signed.tx_hash: signed.raw}, prepared=prepared,
        )
        self._send(pending, signed.tx_hash, sent_fields=sent_fields)
        return pending

    def _lookup(self, tx_hash: str, *, seconds: float) -> bool:
        """Procura a transação (recibo ou mempool) pelo hash local por até ``seconds``."""
        deadline = self._clock() + seconds
        poll = max(0.05, min(1.0, self.slot_seconds / 4))
        while True:
            try:
                if self.guard.call("eth_getTransactionReceipt", [tx_hash]) is not None:
                    return True
                if self.guard.call("eth_getTransactionByHash", [tx_hash]) is not None:
                    return True
            except (RpcTransportError, ChainError):
                pass
            if self._clock() >= deadline:
                return False
            self._sleep(poll)

    def _send(
        self,
        pending: Pending,
        tx_hash: str,
        *,
        reason: str | None = None,
        sent_fields: Callable[[SendAttempt], Mapping[str, Any] | None] | None = None,
    ) -> SendAttempt:
        """Envia o bruto ``tx_hash`` da operação, com repetição do MESMO bruto depois de falha de transporte.

        Cada tentativa é uma chamada de ``send_raw`` (que refaz ``eth_chainId`` no ponto que vai
        receber). Depois de qualquer erro, procura pelo hash local por até 2 slots antes de classificar;
        erro resolvido pelo mesmo bruto (resposta perdida, "já conhecida", reversão minerada) marca X2.
        """
        raw = pending.raws[tx_hash]
        last: BaseException | None = None
        for attempt_no in range(1, self.send_attempts + 1):
            number = len(pending.attempts) + attempt_no
            marks: dict[str, Any] = {}

            def mark_t0() -> None:
                marks["perf"] = time.perf_counter()
                marks["wall"] = time.time_ns()
                marks["mono"] = time.monotonic_ns()

            waited = self.guard.reserve(2)
            endpoint = _host_label(self.guard)
            rpc_error: str | None = None
            try:
                answer = self.guard.send_raw(raw, before_send=mark_t0)
                if str(answer).lower() != tx_hash.lower():
                    raise SafetyRefusal("o nó devolveu um hash diferente do calculado para o bruto: nada mais é enviado")
            except SafetyRefusal:
                raise
            except (RpcResponseError, RpcTransportError, ChainError) as exc:
                if "perf" not in marks:  # falhou antes do envio (no eth_chainId): nada saiu
                    last = exc
                    self.journal.append("SEND_ERROR", pending.op_id, tx_hash=tx_hash, error=type(exc).__name__,
                                        kind="antes_do_envio", attempt=number, endpoint=endpoint)
                    if attempt_no < self.send_attempts:
                        self._sleep(min(30.0, 0.5 * 2 ** (attempt_no - 1)))
                    continue
                message = getattr(exc, "rpc_message", "") or ""
                known = isinstance(exc, RpcResponseError) and any(text in message.lower() for text in _ALREADY_KNOWN)
                if not known and not self._lookup(tx_hash, seconds=2 * self.slot_seconds):
                    last = exc
                    kind = "transporte" if isinstance(exc, RpcTransportError) else "resposta"
                    self.journal.append("SEND_ERROR", pending.op_id, tx_hash=tx_hash, error=type(exc).__name__,
                                        kind=kind, attempt=number, endpoint=endpoint,
                                        **({"rpc_message": message[:200]} if message else {}))
                    if isinstance(exc, RpcTransportError) and attempt_no < self.send_attempts:
                        self._sleep(min(30.0, 0.5 * 2 ** (attempt_no - 1)))
                        continue
                    raise
                rpc_error = type(exc).__name__  # o nó aceitou (ou já conhecia) a transação
                pending.marks.add("X2")  # 5.7: erro de RPC no envio, resolvido pelo mesmo bruto
            done = time.perf_counter()
            attempt = SendAttempt(
                attempt=number, tx_hash=tx_hash, endpoint=endpoint, t0_perf=marks["perf"],
                t0_wall_ns=marks["wall"], t0_mono_ns=marks["mono"], sub_ms=(done - marks["perf"]) * 1000.0,
                limiter_wait_ms=waited * 1000.0, rpc_error=rpc_error, clock_offset_ms=self._offset_now(),
            )
            pending.attempts.append(attempt)
            if pending.t_start is None:
                pending.t_start = attempt.t0_perf
                pending.t_submitted = done
            line = {"tx_hash": tx_hash, "attempt": number, "endpoint": endpoint, "t0_wall_ns": attempt.t0_wall_ns,
                    "t0_mono_ns": attempt.t0_mono_ns, "sub_ms": attempt.sub_ms,
                    "limiter_wait_ms": attempt.limiter_wait_ms}
            if rpc_error is not None:
                line["rpc_error"] = rpc_error
            if reason is not None:
                line["reason"] = reason
            if sent_fields is not None:
                self._apply_sent_fields(line, sent_fields, attempt)
            pending.deferred.append(("SENT", line))
            return attempt
        assert last is not None
        raise last

    @staticmethod
    def _apply_sent_fields(
        line: dict[str, Any], sent_fields: Callable[[SendAttempt], Mapping[str, Any] | None], attempt: SendAttempt
    ) -> None:
        """Acrescenta os campos do gancho à linha ``SENT`` sem sobrepor os do remetente (a transação já saiu)."""
        try:
            extra = dict(sent_fields(attempt) or {})
        except Exception as exc:  # noqa: BLE001 - o gancho nunca derruba uma transação em voo
            log.warning("gancho de campos da linha SENT falhou (%s)", type(exc).__name__)
            line["sent_fields_error"] = type(exc).__name__
            return
        clash = sorted(key for key in extra if key in line)
        if clash:
            log.warning("campos reservados da linha SENT ignorados no gancho: %s", ", ".join(clash))
        for key, value in extra.items():
            if key not in line:
                line[key] = value

    def _flush_deferred(self, pending: Pending) -> None:
        while pending.deferred:
            event, fields = pending.deferred.pop(0)
            self.journal.append(event, pending.op_id, **fields)

    # ------------------------------------------------------------------ espera
    def wait(
        self,
        pending: Pending,
        *,
        timeout_s: float,
        poll_ms: float | None = None,
        annotate: Callable[[Mapping[str, Any], Pending], Mapping[str, Any]] | None = None,
    ) -> tuple[SignedTxResult, dict]:
        """Espera o recibo; grava ``SENT``, promove a evidência e grava ``RECEIPT``.

        Devolve ``(SignedTxResult, recibo)`` também para ``status 0`` (quem chama decide; o cliente
        assinado levanta ``ContractRevert``). ``status 0`` com ``gasUsed`` igual ao limite levanta
        ``OutOfGas`` depois de gravar o recibo. Sem recibo em ``timeout_s``: ``CENSORED`` e no
        máximo ``replacement_auto`` substituições; depois, ``TransactionTimeout``.
        """
        poll_s = max(0.0, (self.receipt_poll_ms if poll_ms is None else float(poll_ms)) / 1000.0)
        if pending.t_start is None:
            raise ChainError("operação sem envio registrado: nada a esperar")
        while True:
            receipt, timing = self._poll_receipt(pending, timeout_s=timeout_s, poll_s=poll_s)
            if receipt is not None:
                return self._finish(pending, receipt, timing, annotate)
            waited = timing["waited_s"]
            pending.censored = True
            pending.marks.add("X1")
            self._flush_deferred(pending)
            self.journal.append("CENSORED", pending.op_id, tx_hash=pending.tx_hash, waited_s=round(waited, 3))
            still_pending = self._tx_known(pending.tx_hash)
            if still_pending and pending.replacements < self.replacement_auto:
                self.replace(pending, reason=f"sem recibo em {timeout_s:.0f} s (censura, X1)")
                continue
            raise TransactionTimeout(
                f"recibo de {pending.operation} ({pending.op_id}, {pending.tx_hash}) não apareceu em {timeout_s:.0f} s"
                + (" depois da substituição: remetente bloqueado até unstick" if pending.replacements else "")
            )

    def _tx_known(self, tx_hash: str) -> bool:
        try:
            found = self.guard.call("eth_getTransactionByHash", [tx_hash])
        except (RpcTransportError, ChainError):
            return True  # na dúvida, trata como ainda pendente
        if not isinstance(found, Mapping):
            return bool(found)
        return found.get("blockNumber") in (None, "0x")  # conhecida e ainda fora de bloco

    def _poll_receipt(self, pending: Pending, *, timeout_s: float, poll_s: float) -> tuple[dict | None, dict]:
        started = self._clock()
        deadline = started + float(timeout_s)
        next_check = started + self.rebroadcast_after_s
        t0 = pending.t_start
        endpoint_name = self.guard.endpoint_for("send").name
        polls = 0
        last_null: float | None = None
        last_answer: float | None = None
        max_gap = 0.0
        while True:
            receipt = None
            for tx_hash in reversed(pending.tx_hashes):
                receipt = self.guard.call("eth_getTransactionReceipt", [tx_hash])
                if receipt is not None:
                    break
            now = time.perf_counter()
            polls += 1
            if last_answer is not None:
                max_gap = max(max_gap, now - last_answer)
            last_answer = now
            if receipt is not None:
                return dict(receipt), {
                    "t_done": now, "polls": polls, "first_hit_ms": (now - t0) * 1000.0,
                    "last_null_ms": None if last_null is None else (last_null - t0) * 1000.0,
                    "max_poll_gap_ms": max_gap * 1000.0, "wall_ns": time.time_ns(),
                }
            last_null = now
            moment = self._clock()
            if moment >= deadline:
                return None, {"waited_s": moment - started}
            current = self.guard.endpoint_for("send").name
            if current != endpoint_name:
                # o guarda trocou o ponto de envio (quarentena e rodízio): o bruto em voo vai ao ponto novo (6.4, 6.7)
                endpoint_name = current
                pending.marks.add("X2")
                self._rebroadcast(pending, "troca de ponto de envio")
            elif moment >= next_check:
                next_check = moment + self.rebroadcast_after_s
                if self.guard.call("eth_getTransactionByHash", [pending.tx_hash]) is None:
                    self._rebroadcast(pending, "o nó não conhece a transação")
            if poll_s:
                self._sleep(poll_s)

    def _rebroadcast(self, pending: Pending, reason: str) -> None:
        """Retransmite o MESMO bruto por ``send_raw`` (linhas adiadas gravadas antes, para manter a ordem)."""
        self._flush_deferred(pending)
        self.journal.append("REBROADCAST", pending.op_id, tx_hash=pending.tx_hash, reason=reason)
        pending.rebroadcasts += 1
        self._send(pending, pending.tx_hash, reason="retransmissão")

    def _finish(
        self,
        pending: Pending,
        receipt: dict,
        timing: Mapping[str, Any],
        annotate: Callable[[Mapping[str, Any], Pending], Mapping[str, Any]] | None,
    ) -> tuple[SignedTxResult, dict]:
        """Fora do cronômetro: ``SENT`` adiadas, cabeçalho, evidência, ``RECEIPT``, razão e piso do RPC."""
        self.guard.flush_records()
        self._flush_deferred(pending)
        tx_hash = str(receipt.get("transactionHash", "")).lower()
        if tx_hash not in [h.lower() for h in pending.tx_hashes]:
            raise ChainError("o recibo devolvido é de outra transação")
        block_number = _hex_int(receipt.get("blockNumber"))
        header = self.guard.call("eth_getBlockByNumber", [hex(block_number), False])
        if not isinstance(header, Mapping):
            raise ChainError(f"cabeçalho do bloco {block_number} indisponível no ponto de envio")
        header = dict(header)
        self.journal.promote(tx_hash, receipt, header)
        for other in pending.tx_hashes:
            if other.lower() != tx_hash:
                self.journal.wal_drop(other)
        status = _hex_int(receipt.get("status"))
        gas_used = _hex_int(receipt.get("gasUsed")) or 0
        price = _hex_int(receipt.get("effectiveGasPrice"))
        gas_limit = pending.gas_limit
        out_of_gas = status == 0 and gas_used == gas_limit
        extra: dict[str, Any] = {}
        if out_of_gas:
            extra["revert_reason"] = "OutOfGas"
            extra["out_of_gas"] = True
        elif annotate is not None:
            try:
                extra.update(dict(annotate(receipt, pending) or {}))
            except (RpcTransportError, ChainError) as exc:  # o recibo vale mesmo sem o motivo decodificado
                extra["annotate_error"] = type(exc).__name__
        block_ts = _hex_int(header.get("timestamp"))
        attempt = pending.first_attempt
        fields: dict[str, Any] = {
            "tx_hash": tx_hash, "status": int(status or 0), "gas_used": gas_used,
            "effective_gas_price_wei": int(price or 0), "block_number": block_number,
            "block_hash": str(receipt.get("blockHash")).lower(),
            "transaction_index": _hex_int(receipt.get("transactionIndex")),
            "polls": int(timing["polls"]), "first_hit_ms": timing["first_hit_ms"], "inc_ms": timing["first_hit_ms"],
            "max_poll_gap_ms": timing["max_poll_gap_ms"],
        }
        if timing.get("last_null_ms") is not None:
            fields["last_null_ms"] = timing["last_null_ms"]
        if block_ts is not None:
            fields["block_timestamp"] = block_ts
            if attempt is not None:
                fields.update(self._chain_timing(block_ts, attempt, timing["wall_ns"]))
        if pending.replaced and tx_hash != pending.tx_hashes[0].lower():
            fields["replaced"] = True
        if pending.resumed:
            fields["resumed"] = True
            pending.marks.add("X9")
        if pending.marks:
            fields["marks"] = sorted(pending.marks, key=lambda mark: int(mark[1:]) if mark[1:].isdigit() else 99)
        for key, value in extra.items():
            if key not in fields:
                fields[key] = value
        if self.journal.index.op(pending.op_id) and self.journal.index.op(pending.op_id).get("closed"):
            entry = None  # retomada: o recibo já estava no diário
        else:
            entry = self.journal.append("RECEIPT", pending.op_id, **fields)
            self.ledger.apply(entry)
        self.note_block(block_number)
        if self.rpc_floor:
            started = time.perf_counter()
            try:
                self.guard.call("eth_chainId", retry=False)
                self.journal.append("RPC_FLOOR", pending.op_id, ms=(time.perf_counter() - started) * 1000.0,
                                    endpoint=_host_label(self.guard))
            except (RpcTransportError, ChainError):
                pass
        prepared = pending.prepared
        result = SignedTxResult(
            operation=pending.operation, tx_hash=tx_hash, block_number=block_number, gas_used=gas_used,
            latency_ms=timing["first_hit_ms"], submit_ms=attempt.sub_ms if attempt else None,
            status=int(status or 0), sender=pending.sender, nonce=pending.nonce,
            contract_address=receipt.get("contractAddress"), op_id=pending.op_id, chain_id=self.chain_id,
            gas_limit=gas_limit, gas_estimate=prepared.gas_estimate if prepared else None,
            effective_gas_price_wei=price, fee_wei=gas_used * price if price is not None else None,
            block_hash=fields["block_hash"], block_timestamp=block_ts,
            max_fee_per_gas_wei=pending.max_fee_per_gas_wei,
            max_priority_fee_per_gas_wei=pending.max_priority_fee_per_gas_wei,
            base_fee_wei=prepared.base_fee_wei if prepared else None,
            sign_ms=prepared.sign_ms if prepared else None,
            t0_wall_ns=attempt.t0_wall_ns if attempt else None, t0_mono_ns=attempt.t0_mono_ns if attempt else None,
            endpoint=attempt.endpoint if attempt else None, replaced=bool(fields.get("replaced")),
            resumed=pending.resumed, censored=pending.censored, out_of_gas=out_of_gas,
            revert_reason=extra.get("revert_reason"),
        )
        if status != 1:
            result.error = f"{pending.operation} revertida ({result.revert_reason or 'sem motivo decodificado'})"
        if out_of_gas:
            raise OutOfGas(
                pending.operation, "OutOfGas", {"gas_limit": gas_limit}, "0x", tx_hash=tx_hash, gas_used=gas_used,
                block_number=block_number,
                message=f"falta de gás: gasUsed igual ao limite ({gas_limit}); erro de configuração de gás",
            )
        return result, receipt

    def _chain_timing(self, block_ts: int, attempt: SendAttempt, observed_wall_ns: int) -> dict[str, Any]:
        """``Δ_cadeia``, ``d_obs`` e ``k_slot`` no relógio de parede corrigido pelo desvio SNTP (5.2).

        Convenção de ``timing``: o desvio é SOMADO ao relógio local. Sem desvio conhecido
        (``clock_offset_ms`` nulo) a correção é zero e o campo ``clock_offset_ms`` não é gravado;
        com desvio numérico ele vai no ``RECEIPT`` e indica que os três campos já estão corrigidos.
        """
        offset = attempt.clock_offset_ms
        correction = 0.0 if offset is None else float(offset)
        out: dict[str, Any] = {
            "chain_delta_ms": _chain_delta_ms(block_ts, attempt.t0_wall_ns, offset_ms=correction),
            "d_obs_ms": (observed_wall_ns / 1e6 + correction) - block_ts * 1000.0,
        }
        if not self.local:
            t0_s = attempt.t0_wall_ns / 1e9 + correction / 1000.0
            slot_start = t0_s - ((t0_s - block_ts) % self.slot_seconds)
            out["k_slot"] = int(round((block_ts - slot_start) / self.slot_seconds))
        if offset is not None:
            out["clock_offset_ms"] = float(offset)
        return out

    # ------------------------------------------------------------------ substituição
    def replace(self, pending: Pending, *, reason: str) -> Pending:
        """Uma substituição: mesmo nonce e calldata, taxas = máximo entre a cotação atual e a anterior + 12,5% + 1 wei.

        A substituta é assinada, gravada na área de pendentes e na linha ``REPLACED`` antes de ser
        enviada (por ``send_raw``). A latência dela não entra na amostra.
        """
        if not self.execute:
            raise SafetyRefusal("remetente de ensaio: nada é substituído")
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason é obrigatório")
        self._flush_deferred(pending)
        prepared = self._replacement(pending)
        signed = prepared.signed
        pending.tx_hashes.append(signed.tx_hash)
        pending.raws[signed.tx_hash] = signed.raw
        pending.tx_hash = signed.tx_hash
        pending.max_fee_per_gas_wei = prepared.max_fee_per_gas_wei
        pending.max_priority_fee_per_gas_wei = prepared.max_priority_fee_per_gas_wei
        pending.replaced = True
        pending.replacements += 1
        self._record_replacement(pending, prepared, reason)
        self._send(pending, signed.tx_hash, reason="substituição")
        return pending

    def _replacement(self, pending: Pending) -> PreparedTx:
        header, base, quote_fee, quote_tip = self._quote(timed=False, tip_wei=None)
        tip = max(quote_tip, _bump(pending.max_priority_fee_per_gas_wei, self.bump_percent))
        max_fee = max(quote_fee, _bump(pending.max_fee_per_gas_wei, self.bump_percent), tip)
        if max_fee > self.fees.max_fee_cap_wei:
            raise FeeCapExceeded(
                f"substituta de {pending.op_id} precisaria de {max_fee} wei por gás, acima do teto de "
                f"{self.fees.max_fee_cap_wei}: nada é assinado"
            )
        self._try_reserve(pending.op_id, gas_limit=pending.gas_limit, max_fee=max_fee, funding=0)
        intent = TxIntent(op_id=pending.op_id, operation=pending.operation, sender=pending.sender, to=pending.to,
                          data=pending.data, value_wei=pending.value_wei, timed=False)
        zeros, nonzeros, _ = calldata_cost(pending.data)
        prepared = PreparedTx(
            intent=intent, chain_id=self.chain_id, sender=pending.sender, nonce=pending.nonce,
            gas_limit=pending.gas_limit, gas_estimate=None, gas_source="substituta", limit_source="original",
            max_fee_per_gas_wei=max_fee, max_priority_fee_per_gas_wei=tip, base_fee_wei=base,
            head_number=_hex_int(header.get("number")), calldata_bytes=zeros + nonzeros, calldata_zero_bytes=zeros,
            reserve_wei=pending.gas_limit * max_fee, balance_wei=None,
        )
        signed = self.wallet.sign(
            pending.sender, to=pending.to, data=pending.data, value_wei=pending.value_wei, gas=pending.gas_limit,
            nonce=pending.nonce, max_fee_per_gas_wei=max_fee, max_priority_fee_per_gas_wei=tip, policy=self.policy,
        )
        prepared.signed = signed
        prepared.sign_ms = signed.sign_ns / 1e6
        return prepared

    def _record_replacement(self, pending: Pending, prepared: PreparedTx, reason: str) -> None:
        signed = prepared.signed
        self.journal.wal_put(signed.tx_hash, "0x" + signed.raw.hex(), op_id=pending.op_id)
        entry = self.journal.append(
            "REPLACED", pending.op_id, tx_hash=signed.tx_hash, replaces=pending.tx_hashes[-2], sender=pending.sender,
            nonce=pending.nonce, gas_limit=pending.gas_limit, max_fee_per_gas_wei=prepared.max_fee_per_gas_wei,
            max_priority_fee_per_gas_wei=prepared.max_priority_fee_per_gas_wei, reason=reason,
            base_fee_wei=prepared.base_fee_wei,
        )
        self.ledger.apply(entry)

    # ------------------------------------------------------------------ retomada
    def pending_from_journal(self, record: Mapping[str, Any]) -> Pending | None:
        """Reconstrói a operação em voo a partir do diário e dos brutos da área de pendentes.

        ``record`` é uma entrada de ``journal.open_ops()``. Devolve ``None`` se o último bruto da
        operação não estiver na área de pendentes (já promovido, ou nunca gravado); bruto de outra
        rede ou de outro nonce é ``ContractStateMismatch``. É o que ``unstick`` usa para a
        substituição manual.
        """
        raws: dict[str, bytes] = {}
        for tx_hash in record["tx_hashes"]:
            raw_hex = self.journal.wal_get(tx_hash)
            if raw_hex is not None:
                raws[tx_hash] = bytes.fromhex(raw_hex[2:])
        last = record["tx_hashes"][-1]
        if last not in raws:
            return None
        fields = _decode_raw(raws[last])
        if fields["chain_id"] != self.chain_id or fields["nonce"] != record["nonce"]:
            raise ContractStateMismatch(f"bruto pendente de {record['op_id']} não confere com o diário")
        return Pending(
            op_id=record["op_id"], operation=str(record.get("operation") or "transfer"),
            sender=to_checksum_address(record["sender"]), to=fields["to"], data=fields["data"],
            value_wei=fields["value"], nonce=fields["nonce"], chain_id=self.chain_id, gas_limit=fields["gas"],
            max_fee_per_gas_wei=fields["max_fee"], max_priority_fee_per_gas_wei=fields["tip"], tx_hash=last,
            tx_hashes=list(record["tx_hashes"]), raws=raws, resumed=True, replaced=len(record["tx_hashes"]) > 1,
        )

    #: Nome antigo, mantido para quem ainda o chama.
    _pending_from_journal = pending_from_journal

    def _receipt_for(self, record: Mapping[str, Any]) -> dict | None:
        """Primeiro recibo não nulo entre os hashes da operação, no ponto de envio."""
        for tx_hash in record["tx_hashes"]:
            receipt = self.guard.call("eth_getTransactionReceipt", [tx_hash])
            if receipt is not None:
                return dict(receipt)
        return None

    def reconcile(
        self,
        *,
        execute: bool,
        oracle: Callable[[Mapping[str, Any]], bool | None] | None = None,
        annotate: Callable[[Mapping[str, Any], Pending], Mapping[str, Any]] | None = None,
    ) -> dict:
        """Retomada idempotente (6.9) das operações em aberto das contas desta carteira.

        Sem ``execute`` só relata o que faria (nada é gravado nem enviado). Com ``execute`` (exige
        remetente com ``execute``): grava o recibo das que já foram mineradas (``resumed``, X9);
        retransmite o mesmo bruto (ou substitui, se tiver mais de 10 min) das que seguem com nonce
        livre e oráculo negativo; e para com ``ContractStateMismatch`` se houver anomalia (nonce
        consumido por outra transação, oráculo positivo sem recibo, bruto ausente) ANTES de enviar
        qualquer coisa. ``oracle(op)`` devolve ``True`` se a operação já está aplicada na cadeia.
        Antes de declarar ``nonce_consumido`` ou ``oraculo_positivo_sem_recibo`` o recibo é consultado
        de novo: a transação pode ter sido incluída entre a primeira consulta e a leitura do nonce ou
        do oráculo, e então a ação é ``gravar_recibo``. ``annotate`` é o mesmo gancho de ``wait``
        (o cliente assinado passa o seu ``_annotate``): o ``RECEIPT`` gravado na retomada ganha
        ``decision`` (evento ``VerificationLogged``) e, se houver o bruto real, ``revert_reason``.

        Returns:
            ``{"execute", "actions": [...], "anomalies": [...], "pending": {op_id: Pending}}``; as
            ações e anomalias são serializáveis; ``pending`` traz as operações reenviadas, para ``wait``.
        """
        if execute and not self.execute:
            raise SafetyRefusal("reconcile com execute exige o remetente com execute (carteira que assina)")
        report: dict[str, Any] = {"execute": bool(execute), "actions": [], "anomalies": [], "pending": {}}
        plan: list[tuple[str, Mapping[str, Any], Any]] = []
        chain_nonces: dict[str, int] = {}
        now = time.time()
        for record in self.journal.open_ops():
            sender = record.get("sender")
            if not sender or not self.wallet.has(sender):
                report["actions"].append({"op_id": record["op_id"], "action": "ignorada", "why": "outra carteira"})
                continue
            found = self._receipt_for(record)
            anomaly: dict[str, Any] | None = None
            if found is None:
                account = to_checksum_address(sender)
                if account not in chain_nonces:
                    chain_nonces[account] = self._chain_nonce(account)
                n = chain_nonces[account]
                if record["nonce"] < n:
                    anomaly = {"op_id": record["op_id"], "kind": "nonce_consumido", "nonce": record["nonce"],
                               "chain_nonce": n}
                elif oracle is not None and oracle(record):
                    anomaly = {"op_id": record["op_id"], "kind": "oraculo_positivo_sem_recibo"}
                if anomaly is not None:
                    # corrida: a transação pode ter entrado em bloco depois da primeira consulta do recibo
                    found = self._receipt_for(record)
            if found is not None:
                plan.append(("receipt", record, found))
                report["actions"].append({"op_id": record["op_id"], "action": "gravar_recibo", "tx_hash": found["transactionHash"]})
                continue
            if anomaly is not None:
                report["anomalies"].append(anomaly)
                continue
            if not any(self.journal.wal_get(h) for h in record["tx_hashes"]):
                report["anomalies"].append({"op_id": record["op_id"], "kind": "bruto_ausente"})
                continue
            signed_at = _parse_ts(record.get("signed_ts"))
            old = signed_at is not None and now - signed_at > _RESUME_REPLACE_AFTER_S
            action = "substituir" if old else "retransmitir"
            plan.append((action, record, None))
            report["actions"].append({"op_id": record["op_id"], "action": action, "nonce": record["nonce"]})
        if not execute:
            return report
        if report["anomalies"]:
            raise ContractStateMismatch(
                "retomada parada por anomalia: "
                + "; ".join(f"{item['op_id']} ({item['kind']})" for item in report["anomalies"])
            )
        for action, record, receipt in plan:
            if action == "receipt":
                pending = self.pending_from_journal(record) or self._pending_stub(record, receipt)
                self._record_resumed_receipt(pending, receipt, annotate=annotate)
                continue
            pending = self.pending_from_journal(record)
            if pending is None:
                raise ContractStateMismatch(f"bruto ausente para {record['op_id']}")
            if action == "substituir":
                self.replace(pending, reason="retomada: bruto com mais de 10 min")
            else:
                self.journal.append("REBROADCAST", pending.op_id, tx_hash=pending.tx_hash, reason="retomada")
                pending.rebroadcasts += 1
                self._send(pending, pending.tx_hash, reason="retomada")
            report["pending"][record["op_id"]] = pending
        for sender in chain_nonces:
            self._nonces.pop(sender, None)  # ressincroniza na próxima preparação
        return report

    def _pending_stub(self, record: Mapping[str, Any], receipt: Mapping[str, Any]) -> Pending:
        tx_hash = str(receipt.get("transactionHash")).lower()
        return Pending(
            op_id=record["op_id"], operation=str(record.get("operation") or "transfer"),
            sender=to_checksum_address(record["sender"]), to=record.get("to"), data="0x", value_wei=0,
            nonce=record["nonce"], chain_id=self.chain_id, gas_limit=0, max_fee_per_gas_wei=0,
            max_priority_fee_per_gas_wei=0, tx_hash=tx_hash, tx_hashes=list(record["tx_hashes"]), resumed=True,
        )

    def _record_resumed_receipt(
        self,
        pending: Pending,
        receipt: Mapping[str, Any],
        *,
        annotate: Callable[[Mapping[str, Any], Pending], Mapping[str, Any]] | None = None,
    ) -> None:
        """``RECEIPT`` (X9) de uma operação minerada antes da queda, com os campos do gancho ``annotate``.

        ``decision`` sai do evento do recibo e vale também para a operação reconstruída sem bruto
        (``_pending_stub``). A reprodução do motivo da reversão (``eth_call`` com remetente, destino e
        calldata) só roda com o bruto real: no esboço o calldata é ``0x`` e o motivo seria falso.
        """
        tx_hash = str(receipt.get("transactionHash")).lower()
        block_number = _hex_int(receipt.get("blockNumber"))
        header = self.guard.call("eth_getBlockByNumber", [hex(block_number), False])
        if not isinstance(header, Mapping):
            raise ChainError(f"cabeçalho do bloco {block_number} indisponível no ponto de envio")
        header = dict(header)
        self.journal.promote(tx_hash, receipt, header)
        for other in pending.tx_hashes:
            if other.lower() != tx_hash:
                self.journal.wal_drop(other)
        status = int(_hex_int(receipt.get("status")) or 0)
        gas_used = _hex_int(receipt.get("gasUsed")) or 0
        has_raw = bool(pending.raws)
        fields: dict[str, Any] = {
            "tx_hash": tx_hash, "status": status, "gas_used": gas_used,
            "effective_gas_price_wei": _hex_int(receipt.get("effectiveGasPrice")) or 0, "block_number": block_number,
            "block_hash": str(receipt.get("blockHash")).lower(), "block_timestamp": _hex_int(header.get("timestamp")),
            "resumed": True, "marks": ["X9"],
        }
        extra: dict[str, Any] = {}
        if status != 1 and has_raw and gas_used == pending.gas_limit:
            extra = {"revert_reason": "OutOfGas", "out_of_gas": True}
        elif annotate is not None and (status == 1 or has_raw):
            try:
                extra = dict(annotate(receipt, pending) or {})
            except (RpcTransportError, ChainError) as exc:  # o recibo vale mesmo sem o motivo decodificado
                extra = {"annotate_error": type(exc).__name__}
        for key, value in extra.items():
            if key not in fields:
                fields[key] = value
        entry = self.journal.append("RECEIPT", pending.op_id, **fields)
        self.ledger.apply(entry)
        self.note_block(block_number)

    # ------------------------------------------------------------------ nonce assinado e nunca enviado
    def burn_open(self, op_ids: Sequence[str] | None = None, *, timeout_s: float = 600.0) -> list[SignedTxResult]:
        """Consome o nonce de operações assinadas e nunca mineradas (trava B7).

        Para cada operação em aberto das contas da carteira (ou só as de ``op_ids``), sem recibo e
        com nonce ainda livre, envia por ``send_raw`` uma autotransferência de valor zero com o
        MESMO nonce (``op_id`` ``burn:<remetente>:<nonce>``, linha ``SIGNED`` com ``burns``) e taxas
        acima das do bruto antigo; confirmada, grava ``BURNED`` e apaga o bruto antigo da área de
        pendentes (o nó passa a rejeitá-lo por nonce baixo). Nonce já consumido por transação fora
        do diário é ``ContractStateMismatch``.
        """
        if not self.execute:
            raise SafetyRefusal("burn_open envia transações: exige o remetente com execute")
        wanted = None if op_ids is None else set(op_ids)
        records = [r for r in self.journal.open_ops()
                   if r.get("sender") and self.wallet.has(r["sender"]) and not r.get("burns")
                   and (wanted is None or r["op_id"] in wanted)]
        records.sort(key=lambda r: (str(r["sender"]).lower(), r["nonce"]))
        results: list[SignedTxResult] = []
        for record in records:
            sender = to_checksum_address(record["sender"])
            if any(self.guard.call("eth_getTransactionReceipt", [h]) is not None for h in record["tx_hashes"]):
                continue  # minerada: é caso de reconcile, não de queima
            chain = self._chain_nonce(sender)
            if record["nonce"] < chain:
                raise ContractStateMismatch(
                    f"nonce {record['nonce']} de {sender} ({record['op_id']}) já consumido por transação fora do diário"
                )
            results.append(self._burn(record, sender, timeout_s=timeout_s))
        return results

    def _burn(self, record: Mapping[str, Any], sender: str, *, timeout_s: float) -> SignedTxResult:
        nonce = int(record["nonce"])
        burn_id = f"burn:{sender}:{nonce}"
        old_fee, old_tip = 0, 0
        for tx_hash in record["tx_hashes"]:
            raw_hex = self.journal.wal_get(tx_hash)
            if raw_hex is not None:
                fields = _decode_raw(bytes.fromhex(raw_hex[2:]))
                old_fee, old_tip = max(old_fee, fields["max_fee"]), max(old_tip, fields["tip"])
        header, base, quote_fee, quote_tip = self._quote(timed=False, tip_wei=None)
        tip = max(quote_tip, _bump(old_tip, self.bump_percent) if old_tip else 0)
        max_fee = max(quote_fee, _bump(old_fee, self.bump_percent) if old_fee else 0, tip)
        if max_fee > self.fees.max_fee_cap_wei:
            raise FeeCapExceeded(f"queima do nonce {nonce} de {sender} acima do teto de taxa por gás: nada é assinado")
        intent = TxIntent(op_id=burn_id, operation="transfer", sender=sender, to=sender, data="0x", timed=False,
                          meta={"role": "burn", "burned_op_id": record["op_id"]})
        ceiling = self.gas.ceiling("transfer")
        try:
            estimate = self._estimate(intent, sender)
        except RpcResponseError:
            estimate = 21_000
        gas_limit = min(ceiling, self.gas.limit_for("transfer", estimate))
        policy = self.policy
        if sender not in policy.funding_recipients:
            # autotransferência de valor zero: o único destino acrescentado é o próprio remetente
            policy = dataclasses.replace(policy, funding_recipients=frozenset(policy.funding_recipients | {sender}))
        with self._lock:
            reserve = self._try_reserve(burn_id, gas_limit=gas_limit, max_fee=max_fee, funding=0)
            prepared = PreparedTx(
                intent=intent, chain_id=self.chain_id, sender=sender, nonce=nonce, gas_limit=gas_limit,
                gas_estimate=estimate, gas_source="no", limit_source="estimate", max_fee_per_gas_wei=max_fee,
                max_priority_fee_per_gas_wei=tip, base_fee_wei=base, head_number=_hex_int(header.get("number")),
                calldata_bytes=0, calldata_zero_bytes=0, reserve_wei=reserve, balance_wei=None,
            )
            self._sign_and_record(prepared, burns=record["op_id"], policy=policy)
        pending = self.submit(prepared)
        result, _ = self.wait(pending, timeout_s=timeout_s)
        if result.status == 1:
            entry = self.journal.append("BURNED", record["op_id"], sender=sender, nonce=nonce, burn_op_id=burn_id,
                                        burn_tx_hash=result.tx_hash)
            self.ledger.apply(entry)
            for tx_hash in record["tx_hashes"]:
                self.journal.wal_drop(tx_hash)
        return result
