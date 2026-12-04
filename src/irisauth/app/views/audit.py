"""Página 4: trilha de auditoria gravada no contrato, com filtro por usuário."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from irisauth.app import session
from irisauth.app.backend import Backend
from irisauth.app.formatting import (
    EVENT_PT,
    fmt_int,
    fmt_timestamp,
    holder_address,
    revoked_by_text,
    short_hex,
    status_pt,
    yes_no,
)
from irisauth.app.views.common import keyed_select, user_label
from irisauth.app.views.overview import NEVER_STORED_ITEMS, OFF_CHAIN_ITEMS, ON_CHAIN_ITEMS

__all__ = ["render", "events_frame"]

_ALL = "__todos__"
_OTHER = "__outro__"
_USER_EVENTS = ("Registered", "VerificationLogged", "Revoked", "Reissued")


def events_frame(events: list[dict], names: dict[str, str] | None = None) -> pd.DataFrame:
    """Tabela da trilha de auditoria: uma linha por evento do contrato, em ordem cronológica.

    Args:
        events: eventos decodificados (``IrisRegistryClient.all_events`` ou ``events``).
        names: ``{hash do usuário: rótulo}`` para marcar os usuários desta sessão.

    Só há dados públicos da cadeia: nenhum campo vem do repositório fora da cadeia. O titular
    do registro (``holder`` do evento ``Registered``; vazio sem titular) e quem enviou a
    revogação (``by_holder`` do evento ``Revoked``) aparecem quando o evento traz o campo.
    """
    names = names or {}
    rows = []
    for event in events:
        uid = event.get("user_id")
        name = event["event"]
        template_hash = event.get("new_template_hash") or event.get("template_hash")
        rows.append({
            "Bloco": event["block_number"],
            "Evento": EVENT_PT.get(name, name),
            "Usuário desta sessão": names.get(uid, "") if uid else "",
            "Versão": event.get("version"),
            "Estado": status_pt(event["status"]) if "status" in event else (
                {"Registered": "ativo", "Reissued": "ativo", "Revoked": "revogado"}.get(name, "")
            ),
            "Revogação": revoked_by_text(event["by_holder"]) if name == "Revoked" and "by_holder" in event else "",
            "Comparação casou": yes_no(event["matched"]) if "matched" in event else "",
            "Aceita pelo contrato": yes_no(event["accepted"]) if "accepted" in event else "",
            "Data e hora": fmt_timestamp(event.get("timestamp")),
            "Usuário (hash)": uid or "",
            "Hash do template": template_hash or "",
            "Hash anterior": event.get("old_template_hash") or "",
            "Titular": (holder_address(event.get("holder")) or "") if name == "Registered" else "",
            "Conta operadora": event.get("operator") or "",
            "Transação": event.get("tx_hash") or "",
            "Índice no bloco": event["log_index"],
        })
    frame = pd.DataFrame(rows)
    if not names and "Usuário desta sessão" in frame.columns:
        frame = frame.drop(columns=["Usuário desta sessão"])
    return frame


def _what_is_stored() -> None:
    st.markdown("**O que a trilha contém, e o que não contém**")
    left, middle, right = st.columns(3, gap="medium")
    with left:
        st.markdown("Está na cadeia (público para quem lê o contrato):")
        st.markdown("\n".join(f"- {item}" for item in ON_CHAIN_ITEMS))
    with middle:
        st.markdown("Fica fora da cadeia (cifrado, no repositório do serviço):")
        st.markdown("\n".join(f"- {item}" for item in OFF_CHAIN_ITEMS))
    with right:
        st.markdown("Não é armazenado em lugar nenhum:")
        st.markdown("\n".join(f"- {item}" for item in NEVER_STORED_ITEMS))
    st.caption(
        "Limites a declarar: o contrato não enxerga a comparação biométrica (o campo 'comparação casou' é uma "
        "afirmação da conta operadora); o que ele garante é que um template revogado ou substituído nunca é "
        "aceito e que toda tentativa fica registrada com a conta que a enviou. O identificador na cadeia é um "
        "pseudônimo estável: ele liga entre si os eventos de um mesmo usuário. A ordem dos eventos é a de "
        "(bloco, índice); vários blocos podem ter o mesmo segundo no carimbo de tempo."
    )


def render(backend: Backend) -> None:
    """Desenha a página de auditoria."""
    st.subheader("4. Auditoria")
    st.markdown(
        "Tudo o que aparece nesta página é lido **do contrato**, pelos eventos que ele emitiu: cadastro, cada "
        "tentativa de verificação (aceita ou não), revogação e reemissão. É a trilha de auditoria do roteiro."
    )
    try:
        registry = backend.registry()
    except Exception as exc:  # noqa: BLE001 - nó fora do ar ou contrato ausente
        st.error(f"Não foi possível ler a trilha de auditoria: {exc}")
        _what_is_stored()
        return

    users = session.session_users(st.session_state)
    names = {backend.user_hash(pid): user_label(pid) for pid in users}
    left, right = st.columns([2, 3], gap="medium")
    with left:
        # Rótulos calculados agora: a função de formatação não pode depender do estado da sessão.
        labels = {pid: user_label(pid) for pid in users}
        labels.update({_ALL: "todos os usuários", _OTHER: "outro (digitar identificador ou hash)"})
        choice = keyed_select(
            "Filtrar por usuário", [_ALL, *users, _OTHER], key="aud_usuario",
            format_func=lambda value: labels.get(value, str(value)),
        )
        selected: str | None = None
        if choice == _OTHER:
            typed = st.text_input(
                "Identificador pseudônimo ou hash (0x…)", key="aud_usuario_texto", persist_state="session",
                placeholder="pseudônimo do cadastro ou 0x + 64 dígitos",
            )
            selected = backend.user_hash(typed) if (typed or "").strip() else None
        elif choice != _ALL:
            selected = backend.user_hash(choice)
    with right:
        kinds = st.multiselect(
            "Eventos", list(EVENT_PT), default=list(_USER_EVENTS), key="aud_eventos",
            format_func=lambda name: EVENT_PT.get(name, name), persist_state="session",
        )

    events = [e for e in registry.events if e["event"] in kinds]
    if selected is not None:
        events = [e for e in events if e.get("user_id") == selected]

    cols = st.columns(4)
    cols[0].metric("Eventos exibidos", fmt_int(len(events)))
    cols[1].metric("Usuários na cadeia", fmt_int(registry.n_users))
    cols[2].metric("Verificações registradas", fmt_int(registry.n_verifications))
    cols[3].metric("Verificações aceitas", fmt_int(registry.n_accepted))

    if selected is not None:
        user = registry.users.get(selected)
        st.caption("Identificador do usuário na cadeia: keccak256(pseudônimo)")
        st.code(selected, language=None, wrap_lines=True)
        if user is None:
            st.warning("Este identificador não tem registro no contrato.")
        else:
            revoked_by = ""
            if user["status"] == "Revoked" and user.get("revoked_by_holder") is not None:
                revoked_by = f" ({revoked_by_text(user['revoked_by_holder'])})"
            holder = user.get("holder")
            st.markdown(
                f"Registro atual: estado **{status_pt(user['status'])}**{revoked_by}, versão **{user['version']}**, "
                f"{user['verifications']} verificação(ões), {user['accepted']} aceita(s). "
                f"Compromisso vigente: `{short_hex(user['template_hash'], 18, 8)}`. "
                + (f"Titular do registro: `{short_hex(holder)}` (pode revogar o próprio registro)." if holder
                   else "Sem titular: só a operadora ou a proprietária revogam.")
            )

    if not events:
        st.info("Nenhum evento para este filtro. Faça um cadastro na aba 1 para começar a trilha.")
    else:
        frame = events_frame(events, names)
        hash_column = st.column_config.TextColumn(width="medium")
        st.dataframe(
            frame, hide_index=True, width="stretch",
            column_config={
                "Usuário (hash)": hash_column, "Hash do template": hash_column, "Hash anterior": hash_column,
                "Conta operadora": hash_column, "Titular": hash_column, "Transação": hash_column,
            },
        )
        st.download_button(
            "Baixar a trilha exibida (CSV)", data=frame.to_csv(index=False).encode("utf-8"),
            file_name="trilha_auditoria.csv", mime="text/csv", key="aud_baixar", on_click="ignore",
        )
        st.caption("O arquivo contém apenas dados públicos da cadeia (os mesmos da tabela, com os valores completos).")
    _what_is_stored()
