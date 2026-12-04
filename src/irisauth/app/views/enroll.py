"""Página 1: cadastro de um usuário a partir de uma imagem de íris."""
from __future__ import annotations

import re

import streamlit as st

from irisauth.app import actions
from irisauth.app.backend import Backend
from irisauth.app.views.common import (
    current_operating_point,
    goto_page,
    last_outcome,
    pick_image,
    show_issue_result,
    store_outcome,
    take_error,
    take_token,
)

__all__ = ["render", "pseudonym_problem"]

_PREFIX = "cad"
_CPF = re.compile(r"^\d{3}\.?\d{3}\.?\d{3}-?\d{2}$")
_MAX_PID = 64


def pseudonym_problem(pid: str) -> str | None:
    """Motivo para recusar um identificador digitado (``None`` se pode ser usado).

    A cadeia guarda o hash do identificador; o hash de um valor previsível (e-mail, CPF,
    nome) pode ser adivinhado, por isso o identificador precisa ser um pseudônimo.
    """
    text = pid.strip()
    if not text:
        return None
    if len(text) > _MAX_PID:
        return f"Identificador longo demais (máximo de {_MAX_PID} caracteres)."
    if "@" in text or _CPF.match(text):
        return "Isso parece um dado pessoal (e-mail ou CPF). Use um pseudônimo ou deixe em branco para sortear um."
    if any(ch.isspace() for ch in text):
        return "O identificador não pode conter espaços. Use um pseudônimo ou deixe em branco para sortear um."
    return None


def render(backend: Backend, pages: dict[str, str]) -> None:
    """Desenha a página de cadastro."""
    st.subheader("1. Cadastro")
    st.markdown(
        "A imagem passa pela CNN (sem segmentação) e vira um embedding; o **BioHashing** projeta esse embedding "
        "com um **token sorteado para o usuário** e o binariza, gerando o template cancelável. O template é "
        "cifrado e guardado fora da cadeia; o contrato recebe apenas o compromisso (hash com salt)."
    )
    picked = pick_image(backend, _PREFIX, "Imagem de íris do cadastro")

    with st.container(border=True):
        pid_text = st.text_input(
            "Identificador pseudônimo (opcional)", key="cad_pid", max_chars=_MAX_PID,
            placeholder="em branco = sortear um pseudônimo", persist_state="session",
            help="A cadeia guarda apenas o hash deste identificador. Nunca use nome, CPF ou e-mail.",
        )
        keep = st.checkbox(
            "Guardar o token na carteira desta sessão (simula o dispositivo do usuário)",
            value=bool(backend.settings["wallet_default"]), key="cad_carteira", persist_state="session",
            help="A carteira fica só na memória desta sessão do navegador. O serviço nunca guarda o token.",
        )
        problem = pseudonym_problem(pid_text or "")
        if problem:
            st.error(problem)
        clicked = st.button(
            "Cadastrar", key="cad_enviar", type="primary", disabled=picked is None or problem is not None,
        )
        if picked is None:
            st.caption("Escolha ou envie uma imagem para habilitar o cadastro.")

    if clicked and picked is not None:
        with st.spinner("Cadastrando: CNN, BioHashing, cifragem e registro na cadeia…"):
            outcome = actions.enroll(
                backend, st.session_state, pid_text, picked, keep_token=keep,
                operating_point=current_operating_point(backend),
            )
        store_outcome(_PREFIX, outcome)
        st.rerun()

    error = take_error(_PREFIX)
    if error:
        st.error(error)
    last = last_outcome(_PREFIX)
    if last is None:
        return
    fresh = take_token(_PREFIX, last["pid"])
    if fresh is None:
        st.markdown("**Último cadastro desta sessão**")
    show_issue_result(
        last["data"], last["pid"], "enroll", _PREFIX,
        token_hex=fresh["token_hex"] if fresh else None, in_wallet=bool(fresh and fresh["in_wallet"]),
    )
    st.button("Ir para a verificação", key="cad_ir_verificacao", on_click=goto_page, args=(pages["verify"],))
