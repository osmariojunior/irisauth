"""Variante pública do cliente do IrisRegistry: mesmas operações, transporte e assinatura do ``SignedSender``.

``SignedIrisRegistryClient`` é uma SUBCLASSE de ``IrisRegistryClient`` em arquivo próprio, para que o
caminho local do roteiro (``client.py``) não seja reaberto. Ela troca só transporte, assinatura,
nonce, gás e espera; continuam idênticos ``_encode``, ``_normalize_args``, ``_attach_events``,
``_decode_error``, ``_decode_log``, ``register``, ``log_verification``, ``revoke``, ``reissue``,
``set_operator``, ``get_record`` e o artefato (seção 2.7 do projeto).

**Contexto ``intent`` (interface com a campanha).** As operações públicas do cliente chamam
``_transact``, que chama ``_submit(operation, to, data, account, gas, None)``: não há onde levar o
``op_id`` do plano. O gerenciador de contexto ``intent`` guarda ``op_id``, ``timed``, ``tip_wei``,
``expect_revert``, ``gas_limit``, ``at_block`` (e ``meta``, os campos extras da linha ``SIGNED``)
em uma ``ContextVar`` deste módulo, e o ``_submit`` sobrescrito a consome para montar o
``TxIntent``. O gás fixo de 200.000 que vem de ``_transact`` é ignorado. Regras:

1. ``_submit`` sem contexto ativo levanta ``SafetyRefusal`` ("operação sem op_id");
2. um contexto autoriza exatamente uma transação: segundo ``_submit`` no mesmo contexto é erro, e
   sair do ``with`` sem ter consumido o contexto também, salvo se o corpo levantou exceção antes;
3. ``op_id`` que já tem linha ``SIGNED`` no diário é recusado (na entrada do contexto e em ``prepare``);
4. ``deploy_contract`` e ``transfer`` exigem o mesmo contexto; ``gas_limit`` só com ``expect_revert``.

Exemplo:
    with client.intent(op_id="deploy", timed=False):
        client.deploy_contract()
    for k, operator in enumerate(client.operators, start=1):
        with client.intent(op_id=f"deploy:setOperator:{k}", timed=False):
            client.set_operator(operator, True)
    with client.intent(op_id=step.op_id, timed=True):
        result = client.log_verification(step.user_id, step.template_hash, step.matched, sender=step.sender)
    with client.intent(op_id=probe.op_id, timed=False, expect_revert="NotAuthorized", gas_limit=60_000):
        client.register(probe.user_id, probe.template_hash, sender=holder3)   # levanta ContractRevert minerada

No modo assinado ``w3``, ``contract``, ``from_config``, ``from_deployment``, ``deploy``,
``send_many`` e ``save_deployment`` levantam erro: a implantação pública é a sequência retomável
``deploy_contract`` mais um ``set_operator`` por operadora, cada transação com o seu ``op_id``.
As leituras vão por ``eth_call`` cru no bloco âncora, pelo guarda (lista de métodos e limitador).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence

from eth_abi import decode as abi_decode
from eth_utils import to_checksum_address
from hexbytes import HexBytes

from irisauth.chain.client import (
    ChainError,
    ContractRevert,
    IrisRegistryClient,
    TxResult,
    _revert_data,
    _RpcError,
    _same_runtime_code,
)
from irisauth.chain.networks import SafetyRefusal
from irisauth.chain.rpcguard import RpcCapabilityError, RpcGuard
from irisauth.chain.sender import Pending, PreparedTx, SendAttempt, SignedSender, SignedTxResult, TxIntent

__all__ = [
    "SignedIrisRegistryClient",
    "SignedTxResult",
    "SignedModeError",
    "DryRunStop",
    "LOG_WINDOW_BLOCKS",
]

#: Tamanho da janela de ``eth_getLogs`` (pontos públicos limitam o intervalo de blocos por pedido).
LOG_WINDOW_BLOCKS = 2_000


class SignedModeError(ChainError):
    """Método do cliente local que não existe no modo assinado (``w3``, ``deploy``, ``send_many``...)."""


class DryRunStop(ChainError):
    """Ensaio: a operação foi preparada e gravada como ``DRY_RUN``; nada foi assinado nem enviado.

    ``prepared`` traz o que seria assinado (limite de gás, taxas, fonte da estimativa, nonce).
    """

    def __init__(self, prepared: PreparedTx) -> None:
        self.prepared = prepared
        super().__init__(f"ensaio: {prepared.intent.operation} ({prepared.op_id}) gravada como DRY_RUN; nada foi enviado")


@dataclass
class _IntentState:
    client_id: int
    op_id: str
    timed: bool
    tip_wei: int | None
    expect_revert: str | None
    gas_limit: int | None
    at_block: int | None
    meta: Mapping[str, Any] = field(default_factory=dict)
    consumed: bool = False
    prepared: PreparedTx | None = None


_INTENT: ContextVar[_IntentState | None] = ContextVar("irisauth_signed_intent", default=None)


class SignedIrisRegistryClient(IrisRegistryClient):
    """Cliente do IrisRegistry em rede pública (ou nos controles locais assinados).

    Args:
        guard: ``RpcGuard`` da rede (o mesmo do ``sender``).
        sender: ``SignedSender`` da rede.
        artifact: artefato do contrato (o fixado, em rede pública).
        chain_id: chain ID da campanha (igual ao do guarda e do remetente).
        address: contrato já implantado (``None`` antes de ``deploy_contract``).
        receipt_timeout_s, receipt_poll_ms: espera do recibo (600 s e 500 ms em rede pública).
    """

    def __init__(
        self,
        guard: RpcGuard,
        sender: SignedSender,
        *,
        artifact: Mapping[str, Any],
        chain_id: int,
        address: str | None = None,
        receipt_timeout_s: float = 600.0,
        receipt_poll_ms: float = 500.0,
    ) -> None:
        if not isinstance(guard, RpcGuard) or not isinstance(sender, SignedSender):
            raise TypeError("guard deve ser RpcGuard e sender deve ser SignedSender")
        if sender.guard is not guard:
            raise SafetyRefusal("o remetente usa outro guarda: um só ponto de passagem por rede")
        if not (int(chain_id) == guard.chain_id == sender.chain_id):
            raise SafetyRefusal(
                f"chain ID do cliente ({chain_id}), do guarda ({guard.chain_id}) e do remetente ({sender.chain_id}) divergem"
            )
        if artifact is None:
            raise ValueError("artifact é obrigatório no modo assinado (o artefato fixado)")
        self.guard = guard
        self.sender = sender
        wallet = sender.wallet
        super().__init__(
            guard.endpoint_for("send").host,  # só esquema e host: a URL completa nunca fica no cliente
            None,
            artifact=artifact,
            owner=wallet.owner,
            operators=list(wallet.operators),
            receipt_timeout_s=receipt_timeout_s,
            receipt_poll_ms=receipt_poll_ms,
            chain_id=int(chain_id),
        )
        sender.set_error_decoder(self._decode_error)
        if address is not None:
            self.address = to_checksum_address(address)
            sender.bind_contract(self.address)

    def __repr__(self) -> str:
        return f"SignedIrisRegistryClient(chain_id={self.chain_id}, address={self.address}, endpoint={self.rpc_url})"

    # ------------------------------------------------------------------ construção que não existe aqui
    @classmethod
    def from_config(cls, *args: Any, **kwargs: Any) -> "SignedIrisRegistryClient":
        raise SignedModeError("from_config não existe no modo assinado: monte guarda, carteira e remetente (testnet.ops)")

    @classmethod
    def from_deployment(cls, *args: Any, **kwargs: Any) -> "SignedIrisRegistryClient":
        raise SignedModeError("from_deployment não existe no modo assinado: use address= e attach_deployment")

    @property
    def w3(self):  # type: ignore[override]
        raise SignedModeError("w3 não existe no modo assinado: leituras e envios passam pelo RpcGuard")

    @property
    def contract(self):  # type: ignore[override]
        raise SignedModeError("contract (web3) não existe no modo assinado: as leituras são eth_call cru (_call_view)")

    def deploy(self, *args: Any, **kwargs: Any) -> TxResult:  # type: ignore[override]
        raise SignedModeError(
            "deploy() (implantação e operadoras em uma chamada, limite fixo) não existe no modo assinado: "
            "use deploy_contract() e um set_operator por operadora, cada um sob client.intent(op_id=...)"
        )

    def send_many(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        raise SignedModeError("send_many não existe no modo assinado (rajadas: testnet.extras, uma intenção por transação)")

    def save_deployment(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        raise SignedModeError("save_deployment não existe no modo assinado: o registro público é de testnet.ops (O_EXCL)")

    # ------------------------------------------------------------------ contas e conexão
    @property
    def accounts(self) -> list[str]:  # type: ignore[override]
        """Contas da carteira (dona, operadoras, titulares); nunca ``eth_accounts``."""
        return list(self.sender.addresses)

    @property
    def owner(self) -> str:  # type: ignore[override]
        return self._owner or self.sender.wallet.owner

    @property
    def holders(self) -> list[str]:
        """Titulares da carteira (revogam só o próprio registro)."""
        return list(self.sender.wallet.holders)

    def check_connection(self) -> dict:
        """Chain ID, versão do cliente e cabeça no ponto de envio (sem URL); chain ID errado é recusa."""
        chain_id = int(self._rpc("eth_chainId", []), 16)
        if chain_id != self.chain_id:
            raise SafetyRefusal(f"chain ID {chain_id} no ponto de envio, e o cliente é do {self.chain_id}")
        return {
            "endpoint": self.rpc_url,
            "chain_id": chain_id,
            "client_version": self._rpc("web3_clientVersion", []),
            "block_number": int(self._rpc("eth_blockNumber", []), 16),
            "accounts": len(self.accounts),
        }

    def attach_deployment(self, path) -> dict:
        """Lê o registro de implantação, confere o código no ponto de envio e fixa o contrato na política."""
        info = super().attach_deployment(path)
        self.sender.bind_contract(self.address)
        if info.get("blockNumber") is not None:
            self.sender.note_block(int(info["blockNumber"]))
        return info

    # ------------------------------------------------------------------ contexto da intenção
    @contextmanager
    def intent(
        self,
        *,
        op_id: str,
        timed: bool = True,
        tip_wei: int | None = None,
        expect_revert: str | None = None,
        gas_limit: int | None = None,
        at_block: int | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Iterator[None]:
        """Autoriza exatamente UMA transação, com o ``op_id`` do plano (ver o docstring do módulo)."""
        if not isinstance(op_id, str) or not op_id.strip():
            raise SafetyRefusal("client.intent exige op_id não vazio")
        if gas_limit is not None and expect_revert is None:
            raise SafetyRefusal("gas_limit explícito só nas sondas negativas (com expect_revert)")
        active = _INTENT.get()
        if active is not None and active.client_id == id(self):
            raise SafetyRefusal("client.intent aninhado: um contexto autoriza uma única transação")
        if self.sender.journal.index.signed(op_id):
            raise SafetyRefusal(f"op_id {op_id} já tem linha SIGNED no diário: não se assina de novo")
        state = _IntentState(
            client_id=id(self), op_id=op_id, timed=bool(timed), tip_wei=tip_wei, expect_revert=expect_revert,
            gas_limit=gas_limit, at_block=at_block, meta=dict(meta or {}),
        )
        token = _INTENT.set(state)
        try:
            yield
        finally:
            _INTENT.reset(token)
        if not state.consumed:
            raise SafetyRefusal(f"contexto intent {op_id} encerrado sem transação: a operação não foi enviada")

    def _take_intent(self) -> _IntentState:
        state = _INTENT.get()
        if state is None or state.client_id != id(self):
            raise SafetyRefusal(
                "operação sem op_id: no modo assinado todo envio passa por client.intent(op_id=...)"
            )
        if state.consumed:
            raise SafetyRefusal(f"o contexto intent {state.op_id} já autorizou uma transação: uma por contexto")
        state.consumed = True
        return state

    # ------------------------------------------------------------------ envio e espera
    def _submit(  # type: ignore[override]
        self, operation: str, to: str | None, data: str, sender: str, gas: int, nonce: int | None
    ) -> Pending:
        """Monta o ``TxIntent`` a partir do contexto ``intent``; o ``gas`` fixo de ``_transact`` é ignorado."""
        if nonce is not None:
            raise SafetyRefusal("nonce explícito não é aceito no modo assinado: o contador é do remetente")
        return self._submit_value(operation, to, data, sender, 0)

    def _submit_value(self, operation: str, to: str | None, data: str, sender: str, value_wei: int) -> Pending:
        state = self._take_intent()
        intent = TxIntent(
            op_id=state.op_id, operation=operation, sender=to_checksum_address(sender),
            to=None if to is None else to_checksum_address(to), data=data, value_wei=int(value_wei),
            timed=state.timed, tip_wei=state.tip_wei, at_block=state.at_block, expect_revert=state.expect_revert,
            gas_limit=state.gas_limit, meta=state.meta,
        )
        prepared = self.sender.prepare(intent)
        state.prepared = prepared
        if prepared.dry_run:
            raise DryRunStop(prepared)
        return self.sender.submit(prepared, sent_fields=self._sent_fields(prepared))

    def _sent_fields(self, prepared: PreparedTx) -> Callable[[SendAttempt], Mapping[str, Any] | None] | None:
        """Gancho dos campos extras da primeira linha ``SENT`` (``SignedSender.submit``); aqui, nenhum.

        Subclasses (o cliente da campanha) devolvem uma função que recebe a tentativa aceita
        (com ``t0_wall_ns``) e devolve os campos de medição; ela roda fora da região cronometrada.
        """
        return None

    def _wait(self, pending: Pending) -> tuple[SignedTxResult, dict]:  # type: ignore[override]
        """Espera pelo remetente; reversão minerada vira ``ContractRevert`` com ``tx_hash`` e ``gas_used``."""
        result, receipt = self.sender.wait(
            pending, timeout_s=self.receipt_timeout_s, poll_ms=self.receipt_poll_ms, annotate=self._annotate
        )
        if result.status != 1:
            name, error_args, data = pending.revert_info or (result.revert_reason, {}, "0x")
            raise ContractRevert(
                pending.operation, name, error_args, data,
                tx_hash=result.tx_hash, gas_used=result.gas_used, block_number=result.block_number,
            )
        return result, receipt

    def _annotate(self, receipt: Mapping[str, Any], pending: Pending) -> dict[str, Any]:
        """Campos do recibo para a linha ``RECEIPT``: motivo da reversão ou decisão do ``logVerification``."""
        status = int(receipt.get("status", "0x0"), 16) if isinstance(receipt.get("status"), str) else int(receipt.get("status") or 0)
        if status != 1:
            block_number = int(receipt["blockNumber"], 16) if isinstance(receipt["blockNumber"], str) else int(receipt["blockNumber"])
            name, error_args, data = self._replay_revert(pending, block_number)
            pending.revert_info = (name, error_args, data)
            return {"revert_reason": name} if name else {}
        if pending.operation == "logVerification":
            address = (self.address or "").lower()
            for raw in receipt.get("logs") or []:
                if str(raw.get("address", "")).lower() != address:
                    continue
                event = self._decode_log(raw)
                if event is not None and event["event"] == "VerificationLogged":
                    return {"decision": bool(event["accepted"])}
        return {}

    def _replay_revert(self, pending, block_number: int) -> tuple[str | None, dict, str]:  # type: ignore[override]
        """Motivo da reversão pelo ``eth_call`` no bloco anterior; histórico podado não é erro."""
        try:
            return super()._replay_revert(pending, block_number)
        except RpcCapabilityError:
            return None, {}, "0x"

    def _next_nonce(self, sender: str) -> int:  # type: ignore[override]
        return self.sender.next_nonce(sender)

    # ------------------------------------------------------------------ implantação e transferência
    def deploy_contract(self) -> SignedTxResult:
        """Só a transação de criação, do artefato dado, pela dona (exige ``client.intent``).

        O endereço previsto (remetente e nonce) vai na linha ``SIGNED`` antes do envio; o recibo
        tem de trazer esse endereço e o código implantado tem de ser o do artefato. Depois, a
        política do remetente passa a ter este contrato como único destino de chamada.
        """
        if self.address is not None:
            raise SafetyRefusal(f"o cliente já aponta para o contrato {self.address}: nova implantação é outro cliente")
        pending = self._submit_value("deploy", None, str(self._artifact["bytecode"]), self.owner, 0)
        result, receipt = self._wait(pending)
        address = receipt.get("contractAddress")
        if not address:
            raise ChainError("o recibo da implantação não traz o endereço do contrato")
        address = to_checksum_address(address)
        predicted = pending.prepared.predicted_address if pending.prepared is not None else None
        if predicted is not None and predicted != address:
            raise ChainError(f"endereço implantado {address} diferente do previsto {predicted}")
        code = self._rpc("eth_getCode", [address, hex(result.block_number)])
        if code in (None, "0x") or not _same_runtime_code(code, self._artifact):
            raise ChainError(f"o código em {address} não corresponde ao artefato")
        self.address = address
        self.deploy_block = result.block_number
        result.contract_address = address
        self.sender.bind_contract(address)
        return result

    def transfer(self, to: str, value_wei: int, sender: str | None = None) -> SignedTxResult:
        """Transferência a conta da própria carteira (abastecimento, devolução ou carimbo); exige ``client.intent``."""
        account = to_checksum_address(sender) if sender else self.owner
        pending = self._submit_value("transfer", to_checksum_address(to), "0x", account, int(value_wei))
        result, _ = self._wait(pending)
        return result

    # ------------------------------------------------------------------ leituras e eventos
    def _rpc(self, method: str, params: Sequence[Any]) -> Any:  # type: ignore[override]
        """Leitura pelo guarda (só ``READ_METHODS``; envio aqui é ``SafetyRefusal``)."""
        return self.guard.call(method, list(params))

    def _rpc_optional(self, method: str) -> Any:  # type: ignore[override]
        try:
            return self._rpc(method, [])
        except (ChainError, SafetyRefusal):
            return None

    def _function_outputs(self, name: str) -> list[str]:
        for item in self.abi:
            if item.get("type") == "function" and item.get("name") == name:
                return [output["type"] for output in item.get("outputs", [])]
        raise ChainError(f"função {name} ausente do ABI")

    def _call_view(self, name: str, args: Sequence[Any] = ()) -> Any:  # type: ignore[override]
        """``eth_call`` cru no bloco âncora, decodificado com ``abi_decode`` (não passa pelo ``w3``)."""
        address = self._require_address()
        data = self._encode(name, list(args))
        try:
            answer = self._rpc("eth_call", [{"to": address, "data": data}, self.sender.read_block_tag()])
        except _RpcError as exc:
            revert = _revert_data(exc.rpc_data)
            if exc.code == 3 or revert is not None:
                error_name, error_args = self._decode_error(revert or "0x")
                raise ContractRevert(name, error_name, error_args, revert or "0x", message=exc.rpc_message) from None
            raise
        types = self._function_outputs(name)
        values = abi_decode(types, bytes(HexBytes(answer)))
        return values[0] if len(types) == 1 else tuple(values)

    def _get_events(self, topics: list, from_block: int | None, to_block: int | str) -> list[dict]:  # type: ignore[override]
        """``eth_getLogs`` em janelas de ``LOG_WINDOW_BLOCKS``, sempre com ``toBlock`` numérico."""
        address = self._require_address()
        start = int(from_block if from_block is not None else (self.deploy_block or 0))
        if isinstance(to_block, str):
            if to_block != "latest":
                raise ValueError('to_block deve ser número ou "latest"')
            end = int(self._rpc("eth_blockNumber", []), 16)
        else:
            end = int(to_block)
        logs: list = []
        cursor = start
        while cursor <= end:
            stop = min(end, cursor + LOG_WINDOW_BLOCKS - 1)
            params: dict[str, Any] = {"address": address, "fromBlock": hex(cursor), "toBlock": hex(stop)}
            if topics:
                params["topics"] = topics
            logs.extend(self._rpc("eth_getLogs", [params]) or [])
            cursor = stop + 1
        events = [e for e in (self._decode_log(raw) for raw in logs) if e is not None]
        events.sort(key=lambda e: (e["block_number"], e["log_index"]))
        return events
