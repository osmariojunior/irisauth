"""Página 2: verificação de uma amostra contra o template de um usuário."""
from __future__ import annotations

from typing import Collection

import streamlit as st

from irisauth.app import actions, session
from irisauth.app.backend import Backend
from irisauth.app.views.common import (
    TYPED_TOKEN,
    current_operating_point,
    forget_typed_token,
    last_outcome,
    pick_image,
    pick_user,
    preset_image,
    show_verify_result,
    store_outcome,
    take_error,
    token_input,
    user_label,
)

__all__ = ["render", "suggest_capture", "describe_sample"]

_PREFIX = "ver"


def suggest_capture(
    backend: Backend, prefix: str, pid: str | None, same_capture: bool = False, also_avoid: Collection[str] = (),
) -> None:
    """Ao trocar de usuário, pré-seleciona no seletor uma captura da classe em que ele foi cadastrado.

    Por padrão sugere uma captura DIFERENTE da que gerou o template vigente (a do cadastro ou
    a da última reemissão) e, se possível, das de ``also_avoid``: é o caso de interesse de uma
    verificação genuína. Só vale para usuários cadastrados nesta sessão a partir do navegador
    de imagens; precisa ser chamada antes de o seletor ser desenhado. Para refazer a sugestão
    (por exemplo, depois de uma reemissão), apague ``<prefix>_sugestao_para`` da sessão.
    """
    marker = f"{prefix}_sugestao_para"
    if not pid or st.session_state.get(marker) == pid:
        return
    st.session_state[marker] = pid
    info = session.user_info(st.session_state, pid)
    source = (info or {}).get("source")
    if source:
        preset_image(
            backend, prefix, source, avoid_image_id=None if same_capture else source.get("image_id"),
            also_avoid=also_avoid,
        )


def describe_sample(pid: str | None, picked) -> str | None:
    """Explica o que a amostra escolhida representa frente ao cadastro do usuário (se conhecido)."""
    info = session.user_info(st.session_state, pid) if pid else None
    enrolled = (info or {}).get("source")
    if picked is None or not picked.source or not enrolled:
        return None
    if any(picked.source[k] != enrolled[k] for k in ("dataset", "subject", "eye")):
        return "Esta amostra é de OUTRA íris: junto com o token do usuário, simula um impostor que roubou o token."
    if picked.source["image_id"] == enrolled["image_id"]:
        return (
            "Esta é a mesma captura que gerou o template vigente (no cadastro ou na última reemissão): o escore sai "
            "inflado. Para uma verificação realista, escolha outra captura."
        )
    return "Outra captura do mesmo olho usado no cadastro: tentativa genuína."


def render(backend: Backend) -> None:
    """Desenha a página de verificação."""
    st.subheader("2. Verificação")
    st.markdown(
        "O usuário apresenta o identificador, uma amostra da íris e o seu token. O serviço confere que o "
        "template guardado fora da cadeia ainda corresponde ao compromisso registrado, recalcula o BioHash da "
        "amostra com o token apresentado e compara por similaridade de Hamming. A tentativa é sempre gravada "
        "na cadeia, e **a decisão final é a do contrato**."
    )
    pid = pick_user(_PREFIX, "Usuário que alega a identidade")
    suggest_capture(backend, _PREFIX, pid)
    picked = pick_image(backend, _PREFIX, "Amostra apresentada")
    hint = describe_sample(pid, picked)
    if hint:
        st.caption(hint)

    with st.container(border=True):
        token, note, token_error = token_input(_PREFIX, pid)
        if token_error:
            st.error(token_error)
        ready = bool(pid) and picked is not None and token is not None
        clicked = st.button("Verificar", key="ver_enviar", type="primary", disabled=not ready)
        if not ready:
            missing = [name for name, ok in (("o usuário", bool(pid)), ("a imagem", picked is not None),
                                             ("o token", token is not None)) if not ok]
            st.caption("Para verificar, informe " + ", ".join(missing) + ".")

    if clicked and ready:
        with st.spinner("Verificando: CNN, BioHashing, comparação e registro na cadeia…"):
            outcome = actions.verify(
                backend, st.session_state, pid, picked, token, note=note,
                operating_point=current_operating_point(backend),
            )
        store_outcome(_PREFIX, outcome)
        if note == TYPED_TOKEN:
            forget_typed_token(_PREFIX)
        st.rerun()

    error = take_error(_PREFIX)
    if error:
        st.error(error)
    last = last_outcome(_PREFIX)
    if last is not None:
        st.markdown(f"**Resultado da última verificação** ({last['when']}; usuário {user_label(last['pid'])})")
        if last.get("note"):
            st.caption(f"Apresentado: {last['note']}.")
        show_verify_result(last["data"])
