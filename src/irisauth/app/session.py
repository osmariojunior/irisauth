"""Estado de UMA sessão do navegador: usuários da demonstração, carteira e medições.

As funções recebem o ``st.session_state`` (ou qualquer dicionário) e não dependem do
Streamlit, para que possam ser testadas isoladamente. Nada aqui é gravado em disco: ao
fechar ou recarregar a aba, tudo se perde.

Segredos: o ÚNICO lugar em que um token fica guardado é a "carteira" da sessão
(``state["wallet"]``), que simula o dispositivo do usuário e só é preenchida se a pessoa
que opera a demonstração marcar essa opção. O registro de operações (``state["ops"]``)
guarda apenas dados públicos ou de medição: nunca token, embedding ou template.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, MutableMapping

import pandas as pd

from irisauth.app.formatting import CONTRACT_FUNCTION, OPERATION_PT, STAGE_LABELS

__all__ = [
    "OPS",
    "USERS",
    "WALLET",
    "init_state",
    "remember_user",
    "session_users",
    "user_info",
    "wallet_put",
    "wallet_versions",
    "wallet_token",
    "wallet_clear",
    "record_operation",
    "operations",
    "clear_operations",
    "operations_frame",
    "operations_summary",
    "stage_means",
]

OPS = "ops"
USERS = "users"
WALLET = "wallet"


def init_state(state: MutableMapping[str, Any]) -> None:
    """Cria as estruturas da sessão na primeira execução do script."""
    state.setdefault(OPS, [])
    state.setdefault(USERS, {})
    state.setdefault(WALLET, {})


# ---------------------------------------------------------------------------- usuários
def remember_user(
    state: MutableMapping[str, Any], pid: str, user_hash: str, source: dict | None = None, version: int | None = None
) -> dict:
    """Registra (ou atualiza) um usuário cadastrado nesta sessão.

    Args:
        pid: identificador pseudônimo (fica só com o usuário e nesta sessão).
        user_hash: ``keccak256`` do pseudônimo, que é o que vai para a cadeia.
        source: de onde veio a imagem do cadastro (``dataset``, ``subject``, ``eye``,
            ``image_id``, ``label``), para sugerir outra captura na verificação.
        version: versão vigente do template.
    """
    init_state(state)
    entry = state[USERS].get(pid) or {"pid": pid, "user_hash": user_hash, "source": None, "version": None}
    entry["user_hash"] = user_hash
    if source is not None:
        entry["source"] = dict(source)
    if version is not None:
        entry["version"] = int(version)
    # Reinsere no fim: o usuário mais recente aparece primeiro nas listas.
    state[USERS].pop(pid, None)
    state[USERS][pid] = entry
    return entry


def session_users(state: MutableMapping[str, Any]) -> list[str]:
    """Pseudônimos cadastrados nesta sessão, do mais recente para o mais antigo."""
    return list(reversed(list(state.get(USERS, {}))))


def user_info(state: MutableMapping[str, Any], pid: str) -> dict | None:
    """Dados de sessão de um usuário (``None`` se não foi cadastrado nesta sessão)."""
    return state.get(USERS, {}).get(pid)


# ---------------------------------------------------------------------------- carteira
def wallet_put(state: MutableMapping[str, Any], pid: str, version: int, token: bytes) -> None:
    """Guarda o token de uma versão na carteira da sessão (simula o dispositivo do usuário)."""
    init_state(state)
    if not isinstance(token, (bytes, bytearray)) or len(token) != 32:
        raise ValueError("o token deve ter 32 bytes")
    state[WALLET].setdefault(pid, {})[int(version)] = bytes(token).hex()


def wallet_versions(state: MutableMapping[str, Any], pid: str) -> list[int]:
    """Versões com token na carteira para o usuário, da mais nova para a mais antiga."""
    return sorted(state.get(WALLET, {}).get(pid, {}), reverse=True)


def wallet_token(state: MutableMapping[str, Any], pid: str, version: int) -> bytes | None:
    """Token da versão pedida (``None`` se não está na carteira)."""
    text = state.get(WALLET, {}).get(pid, {}).get(int(version))
    return bytes.fromhex(text) if text else None


def wallet_clear(state: MutableMapping[str, Any], pid: str | None = None) -> int:
    """Apaga os tokens da carteira (de um usuário ou de todos); devolve quantos saíram."""
    wallet = state.get(WALLET, {})
    if pid is None:
        removed = sum(len(tokens) for tokens in wallet.values())
        wallet.clear()
        return removed
    return len(wallet.pop(pid, {}))


# ---------------------------------------------------------------------------- operações
def _outcome(kind: str, data: dict) -> str:
    if kind in ("verify", "stale_hash"):
        return "ACEITA" if data.get("accepted") else "REJEITADA"
    if kind == "enroll":
        return f"registrado (versão {data.get('version')})"
    if kind == "reissue":
        return f"reemitido (versão {data.get('previous_version')} → {data.get('version')})"
    if kind == "revoke":
        by = " pelo titular" if data.get("by_holder") else ""
        return f"revogado{by} (versão {data.get('version')})"
    return "ok"


def record_operation(
    state: MutableMapping[str, Any], kind: str, pid: str, result: Any, note: str = ""
) -> dict:
    """Acrescenta ao registro da sessão uma operação concluída e devolve a linha gravada.

    Args:
        kind: ``enroll``, ``verify``, ``revoke``, ``reissue`` ou ``stale_hash``.
        pid: identificador pseudônimo do usuário.
        result: resultado do serviço (``to_dict()`` sem token) ou um dicionário equivalente.
        note: observação curta (por exemplo, qual token foi apresentado).
    """
    init_state(state)
    data = dict(result.to_dict() if hasattr(result, "to_dict") else result)
    timings = dict(data.get("timings") or {})
    chain = dict(data.get("chain") or {})
    # Lista FECHADA de campos: só entra o que está abaixo (dados públicos da cadeia e medições).
    # ``template_hash`` é o compromisso já publicado na cadeia, não o template.
    row = {
        "n": len(state[OPS]) + 1,
        "when": datetime.now().strftime("%H:%M:%S"),
        "operation": kind,
        "function": CONTRACT_FUNCTION.get(kind, ""),
        "user": pid,
        "user_id_hash": data.get("user_id_hash"),
        "outcome": _outcome(kind, data),
        "accepted": data.get("accepted"),
        "matched": data.get("matched"),
        "reason": data.get("reason"),
        "score": data.get("score"),
        "threshold": data.get("threshold"),
        "version": data.get("version"),
        "template_hash": data.get("template_hash"),
        "gas_used": chain.get("gas_used"),
        "tx_hash": chain.get("tx_hash"),
        "block_number": chain.get("block_number"),
        "chain_latency_ms": chain.get("latency_ms"),
        "total_ms": timings.get("total_ms"),
        "note": note,
    }
    for key in STAGE_LABELS:
        row[key] = timings.get(key)
    state[OPS].append(row)
    return row


def operations(state: MutableMapping[str, Any]) -> list[dict]:
    """Operações desta sessão, na ordem em que foram feitas."""
    return list(state.get(OPS, []))


def clear_operations(state: MutableMapping[str, Any]) -> None:
    """Esvazia o registro de operações da sessão (não toca na cadeia nem na carteira)."""
    state[OPS] = []


def operations_frame(state: MutableMapping[str, Any]) -> pd.DataFrame:
    """Tabela das operações da sessão com colunas em português (uma linha por operação)."""
    rows = []
    for op in operations(state):
        row = {
            "nº": op["n"],
            "Hora": op["when"],
            "Operação": OPERATION_PT.get(op["operation"], op["operation"]),
            "Função do contrato": op["function"],
            "Usuário (pseudônimo)": op["user"],
            "Resultado": op["outcome"],
            "Similaridade": op["score"],
            "Limiar": op["threshold"] if op["operation"] == "verify" else None,
            "Gás": op["gas_used"],
            "Bloco": op["block_number"],
            "Total (ms)": op["total_ms"],
        }
        for key, label in STAGE_LABELS.items():
            row[f"{label} (ms)"] = op.get(key)
        row["Transação"] = op["tx_hash"]
        row["Observação"] = op["note"]
        rows.append(row)
    return pd.DataFrame(rows)


def operations_summary(state: MutableMapping[str, Any]) -> pd.DataFrame:
    """Resumo por operação: quantidade, latência (mediana, mínimo, máximo) e gás (mediana, mínimo, máximo)."""
    ops = [op for op in operations(state) if op.get("total_ms") is not None]
    if not ops:
        return pd.DataFrame()
    frame = pd.DataFrame(ops)
    rows = []
    for kind, group in frame.groupby("operation", sort=False):
        gas = group["gas_used"].dropna()
        rows.append({
            "Operação": OPERATION_PT.get(kind, kind),
            "Função do contrato": CONTRACT_FUNCTION.get(kind, ""),
            "n": int(len(group)),
            "Latência mediana (ms)": float(group["total_ms"].median()),
            "Latência mín. (ms)": float(group["total_ms"].min()),
            "Latência máx. (ms)": float(group["total_ms"].max()),
            "Gás mediano": float(gas.median()) if len(gas) else None,
            "Gás mín.": int(gas.min()) if len(gas) else None,
            "Gás máx.": int(gas.max()) if len(gas) else None,
        })
    return pd.DataFrame(rows)


def stage_means(state: MutableMapping[str, Any]) -> pd.DataFrame:
    """Tempo médio por etapa (colunas) para cada operação (linhas), em milissegundos."""
    ops = [op for op in operations(state) if op.get("total_ms") is not None]
    if not ops:
        return pd.DataFrame()
    frame = pd.DataFrame(ops)
    stages = list(STAGE_LABELS)
    means = frame.groupby("operation", sort=False)[stages].mean().fillna(0.0)
    means.index = [OPERATION_PT.get(kind, kind) for kind in means.index]
    means.columns = [STAGE_LABELS[key] for key in stages]
    means.index.name = "Operação"
    return means
