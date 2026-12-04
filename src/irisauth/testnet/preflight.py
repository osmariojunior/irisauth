"""Pré-voo de uma rede e invariante de saldo das contas do mnemônico (travas A16 e A17).

O pré-voo é a lista de conferências que roda, SEM GASTAR, antes de toda sessão e de todo
``--execute`` (seção 5.4, passo 1, do projeto). Cada conferência vira um :class:`Check` com o
nome, o resultado, se é **transitória** (repetida dentro da tolerância: cabeça atrasada,
``finalized`` distante, taxa base acima do teto, carga da máquina) e o detalhe:

- ``rede``: chain ID em todos os pontos, marcos fixados (``RpcGuard.verify``);
- ``finalidade``: hash de ``finalized`` igual em dois operadores distintos
  (``RpcGuard.finalized_agreement``; no nó local não se aplica);
- ``atraso_finalidade``: ``latest − finalized`` até ``exclusions.X3_finality_gap_blocks``;
- ``cabecas``: cabeças a até ``rpc.head_max_lag_blocks`` uma da outra e com até ``rpc.head_max_age_s``;
- ``regras``: campos de regra do cabeçalho iguais a ``expected_rules`` da rede;
- ``taxas``: ``ceil(base × 9/8) + gorjeta`` abaixo do teto de taxa por gás;
- ``slots``: linha de base de slots sem bloco nos últimos 7.200 blocos (dois cabeçalhos);
  covariável, nunca recusa;
- ``contrato`` (A17, só depois do registro de implantação): código igual ao artefato fixado
  (posições do ``immutable`` mascaradas) em ``send`` e na testemunha, ``owner()`` igual à dona da
  carteira, ``isOperator`` das operadoras e ``isOperator(alvo) == false`` para os alvos aleatórios
  de ``setOperator`` já usados;
- ``nonces`` (A15): nonce em ``latest`` de cada conta contra o maior nonce assinado no diário;
- ``pendencias``: operações assinadas sem recibo nos diários da rede (resolvidas por ``reconcile``);
- ``protocolo`` (A19): hashes do protocolo e do adendo, quando a trava já rodou;
- ``carga``: carga média de 1 min da máquina (e o uso de swap, como covariável);
- ``invariante`` (A16): ver abaixo.

**Invariante de saldo (A16).** Conjunto S = contas i=1..7 do mnemônico, mais a dona só no modo
mnemônico. A soma dos saldos de S em um bloco fixo (lida em ``send`` e conferida, no mesmo bloco,
em um segundo operador) é comparada com a última observação, gravada em arquivo SÓ DE ACRÉSCIMO
fora de ``results/``: ``<deployments>/<rede>.anchor.jsonl``. O esperado é

    soma anterior − taxas pagas por contas de S + entradas da dona em S − devoluções de S à dona

contando só os recibos dos diários com bloco depois do da observação anterior (até o bloco lido
agora). ``soma atual − esperado`` acima da tolerância é ``EXTERNAL_IN`` (torneira, depósito do
autor) e o comando segue; abaixo de menos a tolerância é recusa (:class:`BalanceInvariantRefusal`,
código 2): saída não explicada, sinal de chave usada fora da campanha. Tolerância: o maior entre
2% das taxas do intervalo e 10^14 wei. No modo chave própria a dona fica fora de S e queda no
saldo dela é só aviso. Uma pasta de resultados nova não zera o histórico: o arquivo de âncora fica
em ``deployments/``, e sem diários o esperado é a própria soma anterior. Uma observação recusada é
gravada com ``status: "recusa"`` e não vira base: a recusa se repete até decisão humana.

Este módulo não importa :mod:`irisauth.testnet.ops`: recebe o contexto da rede por duck typing
(``cfg``, ``name``, ``network``, ``guard``, ``wallet``, ``deployment``, ``artifact``, ``plan``,
``network_dir``, ``anchor_path`` e, opcionalmente, ``journal`` e ``frozen``), o que
:class:`irisauth.testnet.ops.NetworkContext` oferece.

Exemplo:
    from irisauth.testnet.ops import open_context
    from irisauth.testnet.preflight import run_preflight
    with open_context(cfg, "hoodi", execute=False) as ctx:
        report = run_preflight(ctx)
        print(report.summary_lines())
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, ClassVar, Final, Iterable, Mapping, Sequence

from irisauth.chain.networks import (
    LOCAL_CHAIN_ID,
    ContractStateMismatch,
    FeeCapExceeded,
    SafetyRefusal,
    next_base_fee_bound,
    rule_fingerprint,
    rules_name,
)

__all__ = [
    "ANCHOR_SCHEMA",
    "TOLERANCE_FLOOR_WEI",
    "SLOT_BASELINE_BLOCKS",
    "MAX_LOAD_1MIN",
    "BalanceInvariantRefusal",
    "Check",
    "PreflightFailed",
    "PreflightReport",
    "PreflightTransient",
    "anchor_path",
    "check_balance_invariant",
    "interval_flows",
    "invariant_set",
    "machine_load",
    "read_anchors",
    "read_balances",
    "run_preflight",
]

#: Esquema das linhas de ``<rede>.anchor.jsonl``.
ANCHOR_SCHEMA: Final[str] = "irisauth-anchor/1"
#: Piso da tolerância do invariante de saldo (10^14 wei = 0,0001 ETH).
TOLERANCE_FLOOR_WEI: Final[int] = 10**14
#: Fração das taxas do intervalo que entra na tolerância (2%).
TOLERANCE_FRACTION: Final[Fraction] = Fraction(2, 100)
#: Janela da linha de base de slots sem bloco (cerca de 24 h de slots de 12 s).
SLOT_BASELINE_BLOCKS: Final[int] = 7_200
#: Carga média de 1 min acima da qual o pré-voo adia (condição transitória; seção 5.4).
MAX_LOAD_1MIN: Final[float] = 4.0

_SELECTOR_OWNER: Final[str] = "0x8da5cb5b"       # owner()
_SELECTOR_IS_OPERATOR: Final[str] = "0x6d70f7ae"  # isOperator(address)


# ---------------------------------------------------------------------------- erros
class BalanceInvariantRefusal(ContractStateMismatch):
    """Saída de saldo não explicada pelos diários (trava A16): nada é assinado. Código 2."""


class PreflightFailed(SafetyRefusal):
    """Pré-voo recusado por conferência permanente (chain ID, marco, regra, contrato, nonce...). Código 2."""

    exit_code: ClassVar[int] = 2

    def __init__(self, message: str, report: "PreflightReport | None" = None) -> None:
        super().__init__(message)
        self.report = report


class PreflightTransient(PreflightFailed):
    """Pré-voo recusado só por condições transitórias, depois da tolerância. Código 75 (repetir depois)."""

    exit_code: ClassVar[int] = 75


# ---------------------------------------------------------------------------- relato
@dataclass
class Check:
    """Uma conferência do pré-voo."""

    name: str
    ok: bool
    transient: bool = False
    message: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    warning: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "transient": self.transient, "warning": self.warning,
                "message": self.message, "detail": self.detail}


@dataclass
class PreflightReport:
    """Resultado do pré-voo (serializável por :meth:`to_dict`, sem URL nem segredo)."""

    network: str
    chain_id: int
    started_at: str
    checks: list[Check] = field(default_factory=list)
    attempts: int = 0
    refused_attempts: list[dict[str, Any]] = field(default_factory=list)
    finished_at: str | None = None
    invariant: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def failures(self) -> list[Check]:
        return [check for check in self.checks if not check.ok]

    def check(self, name: str) -> Check | None:
        return next((item for item in self.checks if item.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "network": self.network, "chain_id": self.chain_id, "ok": self.ok, "started_at": self.started_at,
            "finished_at": self.finished_at, "attempts": self.attempts, "refused_attempts": self.refused_attempts,
            "checks": [check.to_dict() for check in self.checks], "invariant": self.invariant,
        }

    def summary_lines(self) -> list[str]:
        lines = [f"pré-voo {self.network} (chain ID {self.chain_id}): {'ok' if self.ok else 'RECUSADO'} "
                 f"em {self.attempts} tentativa(s)"]
        for check in self.checks:
            mark = "ok " if check.ok else ("ADIA" if check.transient else "FALHA")
            if check.ok and check.warning:
                mark = "AVISO"
            lines.append(f"  [{mark}] {check.name}: {check.message}")
        for item in self.refused_attempts:
            lines.append(f"  tentativa {item['attempt']} recusada: {', '.join(item['reasons'])}")
        return lines


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _hex_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 16) if value.lower().startswith("0x") else int(value)
        except ValueError:
            return None
    return None


def _lower(address: Any) -> str:
    return str(address or "").lower()


# ---------------------------------------------------------------------------- âncora (A16)
def anchor_path(cfg: Any, network: str) -> Path:
    """``<deployments>/<rede>.anchor.jsonl``: observações de saldo, só de acréscimo, fora de ``results/``."""
    return Path(cfg.path("deployments")) / f"{network}.anchor.jsonl"


def read_anchors(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Linhas do arquivo de âncora (linha ilegível é ``ContractStateMismatch``: o histórico não se reconstrói)."""
    target = Path(path)
    if not target.exists():
        return []
    out: list[dict[str, Any]] = []
    for number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            raise ContractStateMismatch(f"{target.name}: linha {number} ilegível; o histórico de saldos não confere") from None
        if not isinstance(item, dict) or item.get("schema") != ANCHOR_SCHEMA:
            raise ContractStateMismatch(f"{target.name}: linha {number} com esquema desconhecido")
        out.append(item)
    return out


def _append_anchor(path: Path, line: Mapping[str, Any]) -> None:
    from irisauth.chain.journal import durable_sync, sync_directory

    path.parent.mkdir(parents=True, exist_ok=True)
    created = not path.exists()
    text = json.dumps(dict(line), sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, text.encode("utf-8"))
        durable_sync(fd)
    finally:
        os.close(fd)
    if created:
        sync_directory(path.parent)


def invariant_set(wallet: Any) -> list[str]:
    """Contas do invariante: operadoras e titulares, mais a dona só se ela vier do mnemônico."""
    accounts = [*wallet.operators, *wallet.holders]
    if getattr(wallet, "owner_source", "mnemonic") != "private_key":
        accounts.insert(0, wallet.owner)
    return list(accounts)


def read_balances(guard: Any, addresses: Sequence[str], *, confirm: bool = True,
                  block: int | None = None) -> dict[str, Any]:
    """Saldos das contas em UM bloco (o ``latest`` do ponto de envio), conferidos no segundo operador.

    Devolve ``{"block", "balances": {endereço: wei}, "confirmed_by"}``. Saldo diferente no segundo
    operador, no mesmo bloco, é ``ContractStateMismatch`` (os dois operadores não contam a mesma
    história). Sem segundo operador (nó local), ``confirmed_by`` é ``None``.
    """
    if block is None:
        number = _hex_int(guard.call("eth_blockNumber"))
        if number is None:
            raise ContractStateMismatch("eth_blockNumber ilegível no ponto de envio")
        block = number
    tag = hex(block)
    balances: dict[str, int] = {}
    for address in addresses:
        value = _hex_int(guard.call("eth_getBalance", [address, tag]))
        if value is None or value < 0:
            raise ContractStateMismatch(f"saldo ilegível de {address}")
        balances[address] = value
    confirmed_by = None
    role = None
    if confirm:
        try:
            role = guard.conference_role()
        except SafetyRefusal:
            role = None
    if role is not None:
        for address in addresses:
            other = _hex_int(guard.call("eth_getBalance", [address, tag], role="witness"))
            if other != balances[address]:
                raise ContractStateMismatch(
                    f"saldo de {address} no bloco {block} diverge entre o ponto de envio e o de conferência"
                )
        confirmed_by = guard.endpoint_for("witness").name
    return {"block": block, "balances": balances, "confirmed_by": confirmed_by}


def interval_flows(entries: Iterable[Mapping[str, Any]], *, accounts: Sequence[str], owner: str,
                   after_block: int, upto_block: int) -> dict[str, int]:
    """Movimentos de saldo explicados pelos diários entre dois blocos (``after_block`` exclusivo).

    Conta os recibos com ``after_block < bloco ≤ upto_block``. Para cada um, a operação (linha
    ``SIGNED``) diz o remetente, o destino e o valor:

    - remetente em S: a taxa paga (``gas_used × effective_gas_price``) sai de S; com ``status 1``, o
      valor enviado a conta fora de S também sai (``out_wei``; devolução à dona no modo chave própria);
    - remetente fora de S (a dona no modo chave própria) com ``status 1`` e destino em S: entrada (``in_wei``).

    Também devolve os movimentos da dona (``owner_fees_wei``, ``owner_out_wei``, ``owner_in_wei``),
    usados só para o aviso do modo chave própria.
    """
    members = {_lower(a) for a in accounts}
    owner_l = _lower(owner)
    signed: dict[str, Mapping[str, Any]] = {}
    receipts: list[Mapping[str, Any]] = []
    for entry in entries:
        event = entry.get("event")
        if event == "SIGNED" and entry.get("op_id"):
            signed.setdefault(str(entry["op_id"]), entry)
        elif event == "RECEIPT":
            receipts.append(entry)
    flows = {"fees_wei": 0, "in_wei": 0, "out_wei": 0, "receipts": 0,
             "owner_fees_wei": 0, "owner_in_wei": 0, "owner_out_wei": 0}
    seen: set[str] = set()
    for receipt in receipts:
        block = _hex_int(receipt.get("block_number"))
        op_id = str(receipt.get("op_id") or "")
        if block is None or not (after_block < block <= upto_block) or op_id in seen:
            continue
        origin = signed.get(op_id)
        if origin is None:
            continue
        seen.add(op_id)
        sender, to = _lower(origin.get("sender")), _lower(origin.get("to"))
        value = int(origin.get("value_wei") or 0) if receipt.get("status") == 1 else 0
        fee = int(receipt.get("gas_used") or 0) * int(receipt.get("effective_gas_price_wei") or 0)
        flows["receipts"] += 1
        if sender in members:
            flows["fees_wei"] += fee
            if value and to and to not in members:
                flows["out_wei"] += value
        elif value and to in members:
            flows["in_wei"] += value
        if sender == owner_l:
            flows["owner_fees_wei"] += fee
            if value and to and to != owner_l:
                flows["owner_out_wei"] += value
        elif value and to == owner_l:
            flows["owner_in_wei"] += value
    return flows


def _cumulative_fees(entries: Iterable[Mapping[str, Any]], accounts: Sequence[str]) -> int:
    members = {_lower(a) for a in accounts}
    senders: dict[str, str] = {}
    total = 0
    items = list(entries)
    for entry in items:
        if entry.get("event") == "SIGNED" and entry.get("op_id"):
            senders.setdefault(str(entry["op_id"]), _lower(entry.get("sender")))
    for entry in items:
        if entry.get("event") == "RECEIPT" and senders.get(str(entry.get("op_id"))) in members:
            total += int(entry.get("gas_used") or 0) * int(entry.get("effective_gas_price_wei") or 0)
    return total


def check_balance_invariant(
    *,
    anchor_file: str | os.PathLike[str],
    network: str,
    wallet: Any,
    guard: Any,
    entries: Sequence[Mapping[str, Any]],
    journal: Any = None,
    record: bool = True,
    reason: str = "preflight",
    confirm: bool = True,
    now: str | None = None,
) -> dict[str, Any]:
    """Trava A16: compara a soma dos saldos de S com a última observação e grava a nova.

    Returns:
        ``{"status", "block", "sum_wei", "expected_wei", "delta_wei", "tolerance_wei", "flows",
        "owner_warning", "line"}``; ``status`` é ``"primeira"``, ``"ok"`` ou ``"entrada_externa"``.

    Raises:
        BalanceInvariantRefusal: queda não explicada maior que a tolerância (a linha é gravada
            com ``status: "recusa"`` e não vira base).
    """
    path = Path(anchor_file)
    accounts = invariant_set(wallet)
    own_key = getattr(wallet, "owner_source", "mnemonic") == "private_key"
    watched = [*accounts] + ([wallet.owner] if own_key else [])
    read = read_balances(guard, watched, confirm=confirm)
    block = read["block"]
    balances = read["balances"]
    total = sum(balances[a] for a in accounts)
    history = read_anchors(path)
    base = next((item for item in reversed(history) if item.get("status") != "recusa"), None)
    result: dict[str, Any] = {"status": "primeira", "block": block, "sum_wei": total, "expected_wei": None,
                              "delta_wei": None, "tolerance_wei": None, "flows": None, "owner_warning": None,
                              "accounts": accounts, "confirmed_by": read["confirmed_by"]}
    if base is not None:
        base_block = int(base["block"])
        base_accounts = [_lower(a) for a in base.get("accounts", [])]
        if sorted(base_accounts) != sorted(_lower(a) for a in accounts):
            # a dona mudou de modo (ou a carteira mudou): o conjunto S é outro, a série recomeça
            result["status"] = "conjunto_novo"
        elif block < base_block:
            raise ContractStateMismatch(
                f"bloco lido ({block}) anterior ao da última observação de saldo ({base_block}): ponto atrasado?"
            )
        else:
            flows = interval_flows(entries, accounts=accounts, owner=wallet.owner, after_block=base_block,
                                   upto_block=block)
            expected = int(base["sum_wei"]) - flows["fees_wei"] + flows["in_wei"] - flows["out_wei"]
            delta = total - expected
            tolerance = max(TOLERANCE_FLOOR_WEI, int(TOLERANCE_FRACTION * flows["fees_wei"]))
            result.update(expected_wei=expected, delta_wei=delta, tolerance_wei=tolerance, flows=flows)
            if delta > tolerance:
                result["status"] = "entrada_externa"
            elif delta < -tolerance:
                result["status"] = "recusa"
            else:
                result["status"] = "ok"
            if own_key and base.get("owner_balance_wei") is not None:
                owner_expected = (int(base["owner_balance_wei"]) - flows["owner_fees_wei"] - flows["owner_out_wei"]
                                  + flows["owner_in_wei"])
                owner_delta = balances[wallet.owner] - owner_expected
                if owner_delta < -tolerance:
                    result["owner_warning"] = (
                        f"saldo da dona {wallet.owner} {-owner_delta} wei abaixo do esperado (modo chave própria: "
                        "só aviso; o autor pode usar a conta por fora)"
                    )
    line = {
        "schema": ANCHOR_SCHEMA, "ts": now or _now(), "network": network, "block": block, "reason": reason,
        "status": result["status"], "accounts": accounts, "balances": {a: balances[a] for a in accounts},
        "sum_wei": total, "owner": wallet.owner, "owner_source": getattr(wallet, "owner_source", None),
        "owner_balance_wei": balances.get(wallet.owner) if own_key else None,
        "expected_wei": result["expected_wei"], "delta_wei": result["delta_wei"],
        "tolerance_wei": result["tolerance_wei"], "fees_cumulative_wei": _cumulative_fees(entries, accounts),
        "confirmed_by": read["confirmed_by"],
    }
    result["line"] = line
    if record:
        _append_anchor(path, line)
    if result["status"] == "entrada_externa" and journal is not None:
        journal.append("EXTERNAL_IN", None, delta_wei=int(result["delta_wei"]), block=block, network=network)
    if result["status"] == "recusa":
        raise BalanceInvariantRefusal(
            f"invariante de saldo (A16): a soma das contas do mnemônico caiu {-result['delta_wei']} wei além do "
            f"explicado pelos diários desde o bloco {base['block']} (tolerância {result['tolerance_wei']} wei): "
            "saída não explicada, chave usada fora da campanha? parada; decisão humana"
        )
    return result


# ---------------------------------------------------------------------------- máquina
def machine_load() -> dict[str, Any]:
    """Carga média de 1, 5 e 15 min e uso de swap (macOS, ``sysctl vm.swapusage``), como covariáveis."""
    try:
        load = os.getloadavg()
    except OSError:
        load = (float("nan"),) * 3
    swap = None
    if sys.platform == "darwin":
        try:
            done = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5, check=False)
            swap = done.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            swap = None
    return {"load_1": load[0], "load_5": load[1], "load_15": load[2], "swap": swap}


# ---------------------------------------------------------------------------- conferências
def _eth_call(guard: Any, to: str, data: str, *, role: str = "send") -> str:
    answer = guard.call("eth_call", [{"to": to, "data": data}, "latest"], role=role)
    if not isinstance(answer, str):
        raise ContractStateMismatch("resposta de eth_call ilegível")
    return answer


def _word_address(answer: str) -> str:
    from eth_utils import to_checksum_address

    body = answer[2:] if answer.startswith("0x") else answer
    if len(body) < 64:
        raise ContractStateMismatch("resposta de owner() ilegível")
    return to_checksum_address("0x" + body[24:64])


def _word_bool(answer: str) -> bool:
    body = answer[2:] if answer.startswith("0x") else answer
    if len(body) < 64:
        raise ContractStateMismatch("resposta de isOperator() ilegível")
    return int(body[:64], 16) != 0


def _is_operator(guard: Any, contract: str, account: str) -> bool:
    data = _SELECTOR_IS_OPERATOR + "00" * 12 + account[2:].lower()
    return _word_bool(_eth_call(guard, contract, data))


def contract_checks(ctx: Any) -> Check:
    """A17: código igual ao fixado em ``send`` e na testemunha, ``owner()`` e ``isOperator`` conferidos."""
    from irisauth.chain.client import _same_runtime_code

    deployment = ctx.deployment
    if not deployment:
        return Check("contrato", True, message="sem registro de implantação: só smoke-send e deploy são aceitos",
                     detail={"deployed": False})
    if ctx.artifact is None:
        return Check("contrato", False, message="registro de implantação sem artefato fixado para conferir")
    address = deployment["address"]
    guard = ctx.guard
    detail: dict[str, Any] = {"deployed": True, "address": address}
    roles = ["send"]
    try:
        guard.conference_role()
        roles.append("witness")
    except SafetyRefusal:
        pass
    for role in roles:
        code = guard.call("eth_getCode", [address, "latest"], role=role)
        if not isinstance(code, str) or code in ("0x", "") or not _same_runtime_code(code, ctx.artifact):
            return Check("contrato", False, message=f"código em {address} ({role}) diferente do artefato fixado",
                         detail=detail)
    detail["code_roles"] = roles
    owner = _word_address(_eth_call(guard, address, _SELECTOR_OWNER))
    detail["owner"] = owner
    if owner.lower() != ctx.wallet.owner.lower():
        return Check("contrato", False, message=f"owner() do contrato é {owner}, e a dona da carteira é {ctx.wallet.owner}",
                     detail=detail)
    missing = [op for op in ctx.wallet.operators if not _is_operator(guard, address, op)]
    if missing:
        return Check("contrato", False, message=f"operadora(s) sem autorização no contrato: {', '.join(missing)}",
                     detail=detail)
    used_targets = _used_set_operator_targets(ctx)
    still = [target for target in used_targets if _is_operator(guard, address, target)]
    if still:
        return Check("contrato", False, message=f"alvo aleatório de setOperator ainda autorizado: {', '.join(still)}",
                     detail=detail)
    detail["targets_checked"] = len(used_targets)
    return Check("contrato", True, message=f"código, owner() e {len(ctx.wallet.operators)} operadoras conferidos",
                 detail=detail)


def _used_set_operator_targets(ctx: Any) -> list[str]:
    plan = getattr(ctx, "plan", None)
    if not plan:
        return []
    from irisauth.chain.journal import load_network_entries

    done = {str(e.get("op_id")) for e in load_network_entries(ctx.network_dir) if e.get("event") == "RECEIPT"}
    targets = []
    for sample in plan.get("degree0", {}).get("gas_variants", []):
        ops = [s["op_id"] for s in sample.get("steps", []) if s.get("function") == "setOperator"]
        if any(op in done for op in ops):
            targets.append(sample["set_operator_target"])
    return targets


def _nonce_check(ctx: Any, entries: Sequence[Mapping[str, Any]]) -> Check:
    from irisauth.chain.journal import OpIndex

    index = OpIndex.from_entries(entries)
    detail: dict[str, Any] = {}
    ahead: list[str] = []
    warnings: list[str] = []
    own_key = getattr(ctx.wallet, "owner_source", "mnemonic") == "private_key"
    for address in ctx.wallet.addresses:
        chain = _hex_int(ctx.guard.call("eth_getTransactionCount", [address, "latest"]))
        journal_max = index.max_signed_nonce(address)
        journal_next = journal_max + 1 if journal_max is not None else 0
        detail[address] = {"chain": chain, "journal_next": journal_next}
        if chain is not None and chain > journal_next:
            if own_key and address == ctx.wallet.owner:
                warnings.append(address)
            elif ctx.network.chain_id != LOCAL_CHAIN_ID:
                ahead.append(address)
    if ahead:
        return Check("nonces", False, message="nonce na cadeia à frente do diário (A15): " + ", ".join(ahead),
                     detail=detail)
    if warnings:
        return Check("nonces", True, warning=True, detail=detail,
                     message="dona em modo chave própria com nonce à frente do diário (uso por fora; ressincroniza)")
    return Check("nonces", True, message="nonces da cadeia de acordo com os diários", detail=detail)


def _rules_and_fees(ctx: Any, head: Mapping[str, Any]) -> list[Check]:
    checks = []
    fingerprint = head.get("rules") or rule_fingerprint({})
    name = head.get("rules_name") or rules_name(fingerprint)
    expected = ctx.network.expected_rules
    checks.append(Check("regras", name == expected, message=f"regras {name} (esperado {expected})",
                        detail={"rules": dict(fingerprint), "gas_limit": head.get("gas_limit")}))
    base = head.get("base_fee_wei")
    if base is None:
        checks.append(Check("taxas", False, message="cabeçalho sem baseFeePerGas (rede sem EIP-1559)"))
        return checks
    policy = ctx.network.fee_policy()
    try:
        max_fee, tip = policy.fees(int(base), timed=True)
        checks.append(Check("taxas", True, message=f"taxa base {base} wei; maxFee cronometrado {max_fee} wei",
                            detail={"base_fee_wei": base, "max_fee_wei": max_fee, "tip_wei": tip,
                                    "bound_wei": next_base_fee_bound(int(base))}))
    except FeeCapExceeded as exc:
        checks.append(Check("taxas", False, transient=True, message=str(exc), detail={"base_fee_wei": base}))
    return checks


def _slot_baseline(ctx: Any, head: Mapping[str, Any]) -> Check:
    if ctx.network.chain_id == LOCAL_CHAIN_ID:
        return Check("slots", True, message="nó local: sem linha de base de slots")
    number, stamp = head.get("number"), head.get("timestamp")
    if number is None or stamp is None or number < SLOT_BASELINE_BLOCKS:
        return Check("slots", True, warning=True, message="cabeça sem altura ou carimbo para a linha de base")
    try:
        old = ctx.guard.call("eth_getBlockByNumber", [hex(number - SLOT_BASELINE_BLOCKS), False])
    except Exception as exc:  # noqa: BLE001 - covariável: falha vira aviso, nunca recusa
        return Check("slots", True, warning=True, message=f"linha de base indisponível ({type(exc).__name__})")
    old_stamp = _hex_int((old or {}).get("timestamp"))
    if old_stamp is None:
        return Check("slots", True, warning=True, message="linha de base indisponível (cabeçalho antigo sem carimbo)")
    slots = (stamp - old_stamp) / float(ctx.network.slot_seconds)
    missed = max(0.0, slots - SLOT_BASELINE_BLOCKS)
    rate = missed / slots if slots > 0 else 0.0
    return Check("slots", True, message=f"{missed:.0f} slots sem bloco nos últimos {SLOT_BASELINE_BLOCKS} blocos "
                 f"({100 * rate:.2f}%)", detail={"slots": slots, "missed": missed, "rate": rate})


def _heads(ctx: Any, verified: Mapping[str, Any], finalized: Mapping[str, Any] | None) -> list[Check]:
    rpc = ctx.cfg.rpc
    heads = {name: entry.get("head") for name, entry in (verified.get("endpoints") or {}).items()
             if entry.get("status") == "ok" and entry.get("head")}
    checks = []
    numbers = [h["number"] for h in heads.values() if h.get("number") is not None]
    detail = {name: {"number": h.get("number"), "timestamp": h.get("timestamp")} for name, h in heads.items()}
    if ctx.network.chain_id == LOCAL_CHAIN_ID:
        checks.append(Check("cabecas", True, message="nó local", detail=detail))
        return checks
    now = time.time()
    lag = (max(numbers) - min(numbers)) if numbers else 0
    ages = [now - h["timestamp"] for h in heads.values() if h.get("timestamp") is not None]
    oldest = max(ages) if ages else 0.0
    ok = lag <= rpc.head_max_lag_blocks and oldest <= rpc.head_max_age_s
    checks.append(Check("cabecas", ok, transient=not ok, detail=detail,
                        message=f"diferença de {lag} bloco(s) entre os pontos; cabeça mais velha com {oldest:.0f} s"))
    if finalized is not None and numbers:
        gap_limit = int(ctx.cfg.exclusions.get("X3_finality_gap_blocks", 128))
        gap = max(numbers) - int(finalized["number"])
        checks.append(Check("atraso_finalidade", gap <= gap_limit, transient=gap > gap_limit,
                            message=f"latest − finalized = {gap} blocos (limite {gap_limit})",
                            detail={"gap": gap, "limit": gap_limit}))
    return checks


def _network_checks(ctx: Any) -> tuple[list[Check], dict[str, Any] | None]:
    from irisauth.chain.rpcguard import OperatorQuorumError, RpcCapabilityError, RpcNotYetAvailable, RpcTransportError

    checks: list[Check] = []
    transport = (RpcTransportError, RpcNotYetAvailable, RpcCapabilityError)
    try:
        verified = ctx.guard.verify()
    except SafetyRefusal as exc:
        return [Check("rede", False, message=str(exc))], None
    except transport as exc:
        return [Check("rede", False, transient=True, message=f"ponto de envio sem resposta ({type(exc).__name__})")], None
    states = {name: entry.get("status") for name, entry in verified["endpoints"].items()}
    checks.append(Check("rede", True, message=f"chain ID {ctx.network.chain_id} e marcos conferidos: {states}",
                        detail={"endpoints": {n: {k: v for k, v in e.items() if k != "head"}
                                              for n, e in verified["endpoints"].items()}}))
    finalized = None
    if ctx.network.chain_id == LOCAL_CHAIN_ID:
        checks.append(Check("finalidade", True, message="nó local: sem finalidade a conferir"))
    else:
        try:
            agreement = ctx.guard.finalized_agreement()
            finalized = agreement
            message = f"finalized {agreement['number']} igual em {', '.join(agreement['operators'])}"
            if agreement.get("substituted"):
                message += f" (substituição: {agreement['substituted']})"
                journal = getattr(ctx, "journal", None)
                if journal is not None and agreement["substituted"].get("role") == "witness":
                    journal.append("WITNESS_SUBSTITUTED", None, substitute=agreement["substituted"]["by"],
                                   reason=str(agreement["substituted"].get("reason")))
            checks.append(Check("finalidade", True, message=message,
                                detail={k: agreement[k] for k in ("number", "hash", "operators", "endpoints", "substituted")}))
        except OperatorQuorumError as exc:
            checks.append(Check("finalidade", False, transient=True, message=str(exc)))
        except SafetyRefusal as exc:
            checks.append(Check("finalidade", False, message=str(exc)))
        except transport as exc:
            checks.append(Check("finalidade", False, transient=True, message=type(exc).__name__))
    checks.extend(_heads(ctx, verified, finalized))
    send_name = ctx.guard.endpoint_for("send").name
    head = (verified["endpoints"].get(send_name) or {}).get("head") or {}
    checks.extend(_rules_and_fees(ctx, head))
    checks.append(_slot_baseline(ctx, head))
    return checks, verified


def _protocol_check(ctx: Any) -> Check:
    frozen = getattr(ctx, "frozen", None)
    if frozen is not None:
        return Check("protocolo", True, message=f"protocolo {frozen.protocol_sha256[:12]}; adendo "
                     f"{(frozen.addendum_sha256 or 'nenhum')[:12]}",
                     detail={"protocol_sha256": frozen.protocol_sha256, "addendum_sha256": frozen.addendum_sha256,
                             "config_sha256": frozen.config_sha256, "code_id": frozen.code_id})
    from irisauth.testnet.protocol import load_protocol, protocol_path

    if ctx.network.chain_id == LOCAL_CHAIN_ID or not protocol_path(ctx.cfg).exists():
        return Check("protocolo", True, warning=ctx.network.chain_id != LOCAL_CHAIN_ID,
                     message="protocolo ainda não congelado (exigido só em --execute de rede pública)")
    try:
        document, digest = load_protocol(ctx.cfg)
    except SafetyRefusal as exc:
        return Check("protocolo", False, message=str(exc))
    same = document.get("configSha256") == ctx.cfg.config_sha256()
    return Check("protocolo", same, message=(f"protocolo {digest[:12]} confere com o YAML" if same else
                                             "YAML diferente do congelado no protocolo (A19)"),
                 detail={"protocol_sha256": digest})


def _pending_check(ctx: Any, entries: Sequence[Mapping[str, Any]], mode: str) -> Check:
    from irisauth.chain.journal import OpIndex

    mine = {a.lower() for a in ctx.wallet.addresses}
    open_ops = [op for op in OpIndex.from_entries(entries).open_ops() if str(op.get("sender", "")).lower() in mine]
    if not open_ops:
        return Check("pendencias", True, message="nenhuma operação assinada sem recibo")
    names = ", ".join(op["op_id"] for op in open_ops[:5]) + (" ..." if len(open_ops) > 5 else "")
    if mode == "report":
        return Check("pendencias", True, warning=True, message=f"{len(open_ops)} em aberto ({names}): o comando reconcilia",
                     detail={"open": [op["op_id"] for op in open_ops]})
    return Check("pendencias", False, message=f"{len(open_ops)} operação(ões) em aberto ({names}): rode reconcile",
                 detail={"open": [op["op_id"] for op in open_ops]})


def _load_check(max_load: float | None) -> Check:
    load = machine_load()
    if max_load is None:
        return Check("carga", True, message=f"carga de 1 min {load['load_1']:.2f} (não conferida)", detail=load)
    ok = not (load["load_1"] > max_load)
    return Check("carga", ok, transient=not ok, detail=load,
                 message=f"carga de 1 min {load['load_1']:.2f} (limite {max_load:.1f})")


def run_preflight(
    ctx: Any,
    *,
    invariant: bool = True,
    record_anchor: bool = True,
    open_ops: str = "fail",
    tolerance_s: float = 0.0,
    retry_interval_s: float | None = None,
    max_load: float | None = None,
    reason: str = "preflight",
    raise_on_failure: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> PreflightReport:
    """Roda o pré-voo; as conferências transitórias são repetidas dentro de ``tolerance_s``.

    Args:
        invariant: roda o invariante de saldo (A16) e grava a observação (``record_anchor``).
        open_ops: ``"fail"`` (operação em aberto recusa) ou ``"report"`` (o comando reconcilia).
        tolerance_s, retry_interval_s: repetição das transitórias (sessão: 30 min; padrão: uma tentativa).
        max_load: carga de 1 min acima da qual adia (``MAX_LOAD_1MIN`` nas sessões; ``None`` só registra).
        raise_on_failure: levanta :class:`PreflightFailed` (permanente) ou :class:`PreflightTransient`.

    Cada tentativa recusada vai para ``refused_attempts`` com os motivos.
    """
    from irisauth.chain.journal import load_network_entries

    report = PreflightReport(network=ctx.name, chain_id=ctx.network.chain_id, started_at=_now())
    interval = float(retry_interval_s if retry_interval_s is not None else ctx.network.slot_seconds)
    deadline = clock() + max(0.0, float(tolerance_s))
    while True:
        report.attempts += 1
        checks, _verified = _network_checks(ctx)
        if all(check.ok for check in checks):
            entries = load_network_entries(ctx.network_dir)
            checks.append(contract_checks(ctx))
            checks.append(_nonce_check(ctx, entries))
            checks.append(_pending_check(ctx, entries, open_ops))
            checks.append(_protocol_check(ctx))
        checks.append(_load_check(max_load))
        failures = [check for check in checks if not check.ok]
        if failures and all(check.transient for check in failures) and clock() < deadline:
            report.refused_attempts.append({"attempt": report.attempts, "at": _now(),
                                            "reasons": [f"{c.name}: {c.message}" for c in failures]})
            sleep(interval)
            continue
        break
    if failures:
        report.refused_attempts.append({"attempt": report.attempts, "at": _now(),
                                        "reasons": [f"{c.name}: {c.message}" for c in failures]})
    elif invariant:
        try:
            outcome = check_balance_invariant(
                anchor_file=ctx.anchor_path, network=ctx.name, wallet=ctx.wallet, guard=ctx.guard,
                entries=load_network_entries(ctx.network_dir), journal=getattr(ctx, "journal", None),
                record=record_anchor, reason=reason, confirm=ctx.network.chain_id != LOCAL_CHAIN_ID,
            )
        except SafetyRefusal as exc:
            checks.append(Check("invariante", False, message=str(exc)))
            report.refused_attempts.append({"attempt": report.attempts, "at": _now(), "reasons": [f"invariante: {exc}"]})
        else:
            report.invariant = {k: v for k, v in outcome.items() if k != "line"}
            status = outcome["status"]
            message = {"primeira": "primeira observação de saldo gravada",
                       "conjunto_novo": "conjunto S mudou (modo da dona): série recomeça",
                       "ok": f"soma {outcome['sum_wei']} wei de acordo com os diários (Δ {outcome['delta_wei']} wei)",
                       "entrada_externa": f"entrada externa de {outcome['delta_wei']} wei (EXTERNAL_IN); segue"}[status]
            warning = status in ("entrada_externa", "conjunto_novo") or bool(outcome.get("owner_warning"))
            if outcome.get("owner_warning"):
                message += f"; AVISO: {outcome['owner_warning']}"
            checks.append(Check("invariante", True, warning=warning, message=message,
                                detail={"block": outcome["block"], "sum_wei": outcome["sum_wei"]}))
    report.checks = checks
    report.finished_at = _now()
    if raise_on_failure and not report.ok:
        failed = report.failures()
        text = "; ".join(f"{c.name}: {c.message}" for c in failed)
        if all(c.transient for c in failed):
            raise PreflightTransient(f"pré-voo adiado além da tolerância: {text}", report)
        raise PreflightFailed(f"pré-voo recusado: {text}", report)
    return report
