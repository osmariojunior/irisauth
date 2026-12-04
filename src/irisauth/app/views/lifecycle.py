"""Página 3: revogação e reemissão, com a conferência de que o template e o token antigos param de funcionar."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from irisauth.app import actions, session
from irisauth.app.backend import Backend
from irisauth.app.formatting import (
    OPERATION_PT,
    REASON_HINTS,
    REASON_SHORT,
    fmt_int,
    fmt_score,
    fmt_timestamp,
    holder_address,
    revoked_by_text,
    short_hex,
    status_pt,
)
from irisauth.app.views.common import (
    TYPED_TOKEN,
    current_operating_point,
    forget_typed_token,
    keyed_select,
    last_outcome,
    pick_image,
    pick_user,
    show_chain,
    show_issue_result,
    show_revoke_result,
    show_timings,
    show_verify_result,
    store_outcome,
    take_error,
    take_token,
    token_input,
)
from irisauth.app.views.verify import describe_sample, suggest_capture

__all__ = ["render"]

_REVOKE, _REISSUE, _CHECK, _HASH = "rev1", "rev2", "rev3", "rev4"
#: Prefixo do seletor de imagem do passo 3 (conferências), separado do da reemissão (``rev``).
CHECK_IMAGE = "rev_conf"
#: Por usuário: de que imagem saiu o template da última reemissão desta sessão e que capturas
#: a sugestão do passo 3 deve evitar (a da reemissão e a do template anterior).
_REISSUED_FROM = "rev_conf_base"


def _holder_line(backend: Backend, pid: str, record: dict) -> str:
    """Titular do registro e, se revogado, quem enviou a revogação (``byHolder`` do evento ``Revoked``)."""
    holder = holder_address(record.get("holder"))
    text = (
        f"Titular do registro: {short_hex(holder)} (pode revogar o próprio registro)." if holder
        else "Sem titular: só a operadora ou a proprietária revogam."
    )
    if record.get("status") == "Revoked":
        try:
            last = backend.last_revocation(pid)
        except Exception:  # noqa: BLE001 - a trilha é complemento; o estado já foi lido
            last = None
        if last is not None and last.get("by_holder") is not None:
            text += f" Última revogação enviada {revoked_by_text(last['by_holder'])} (bloco {last['block_number']})."
    return text


def _status_strip(backend: Backend, pid: str, uid: str, record: dict) -> None:
    """Estado atual do usuário: na cadeia, no repositório fora da cadeia e na carteira da sessão."""
    stored = backend.store().versions(bytes.fromhex(uid[2:]))
    wallet = session.wallet_versions(st.session_state, pid)
    cols = st.columns(4)
    cols[0].metric("Estado na cadeia", status_pt(record["status"]))
    cols[1].metric("Versão vigente", fmt_int(record["version"]) if record["status_code"] else "n/d")
    cols[2].metric(
        "Template fora da cadeia", f"versão {stored[-1]}" if stored else "nenhum",
        help="Versões do template cifrado presentes no repositório fora da cadeia.",
    )
    cols[3].metric(
        "Tokens na carteira", ", ".join(f"v{v}" for v in sorted(wallet)) if wallet else "nenhum",
        help="Tokens que esta sessão guardou (simula o dispositivo do usuário).",
    )
    if record["status_code"]:
        st.caption(
            f"Compromisso vigente: {short_hex(record['template_hash'], 18, 8)} · registrado em "
            f"{fmt_timestamp(record['registered_at'])} · atualizado em {fmt_timestamp(record['updated_at'])}"
        )
        st.caption(_holder_line(backend, pid, record))


def _capture_name(source: dict | None) -> str | None:
    """``indivíduo/olho, captura X`` de uma imagem do navegador da base (``None`` se não houver)."""
    if not source:
        return None
    return f"{source['subject']}/{source['eye']}, captura {str(source['image_id']).rsplit('/', 1)[-1]}"


def _reissue_base(pid: str, record: dict) -> dict:
    """O que :func:`_remember_reissue` guardou, se ainda descreve a versão vigente na cadeia."""
    base = st.session_state.get(_REISSUED_FROM, {}).get(pid) or {}
    return base if base and base.get("version") == record.get("version") and record.get("status_code") else {}


def _remember_reissue(pid: str, version: int | None, before: dict | None, picked) -> None:
    """Depois de uma reemissão: guarda de onde saiu o novo template e refaz a sugestão do passo 3.

    A sugestão passa a evitar a captura usada na reemissão e a do template anterior, para que a
    conferência com o token novo compare OUTRA captura do mesmo olho (e não a própria imagem
    que gerou o template, o que inflaria o escore).
    """
    avoid = [src["image_id"] for src in (picked.source, before) if src and src.get("image_id")]
    bases = dict(st.session_state.get(_REISSUED_FROM, {}))
    bases[pid] = {
        "version": version, "label": picked.label, "source": dict(picked.source) if picked.source else None,
        "avoid": avoid,
    }
    st.session_state[_REISSUED_FROM] = bases
    st.session_state.pop(f"{CHECK_IMAGE}_sugestao_para", None)


def _check_capture_line(pid: str, record: dict, picked) -> str | None:
    """Diz qual captura a conferência usa e de qual imagem saiu o template vigente."""
    if picked is None:
        return None
    base = _reissue_base(pid, record)
    version = f"versão {record['version']}" if record.get("status_code") else "sem versão vigente"
    if base:
        origin = f"da reemissão ({_capture_name(base['source']) or base['label']})"
    else:
        info = session.user_info(st.session_state, pid) or {}
        name = _capture_name(info.get("source"))
        origin = f"do cadastro ({name})" if name else "de uma imagem que esta sessão não conhece"
    return f"Conferência com: **{picked.label}**. Template vigente ({version}) gerado a partir da imagem {origin}."


def _history(pid: str) -> None:
    """Tentativas e operações deste usuário nesta sessão (a mais recente primeiro)."""
    rows = [
        {
            "Hora": op["when"],
            "Operação": OPERATION_PT.get(op["operation"], op["operation"]),
            "Resultado": op["outcome"],
            "Motivo": REASON_SHORT.get(op["reason"], str(op["reason"])) if op.get("reason") else "",
            "Similaridade": fmt_score(op["score"]) if op.get("score") is not None else "",
            "Apresentado": op["note"],
            "Bloco": op["block_number"],
            "Gás": op["gas_used"],
        }
        for op in reversed(session.operations(st.session_state)) if op["user"] == pid
    ]
    if rows:
        st.markdown("**Histórico deste usuário nesta sessão**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render(backend: Backend) -> None:
    """Desenha a página de revogação e reemissão."""
    st.subheader("3. Revogação e reemissão")
    st.markdown(
        "Uma íris não pode ser trocada como uma senha, mas o **template cancelável** pode: revoga-se o registro "
        "na cadeia e emite-se um novo template da mesma íris com **outro token**. A projeção do BioHash muda com "
        "o token, então o template antigo, o hash antigo e o token antigo deixam de funcionar."
    )
    pid = pick_user("rev", "Usuário")
    if not pid:
        st.info("Cadastre um usuário na aba 1 (ou informe um identificador já registrado) para continuar.")
        return
    try:
        uid, record = backend.user_record(pid)
    except Exception as exc:  # noqa: BLE001 - nó fora do ar ou contrato ausente
        st.error(f"Não foi possível consultar a cadeia: {exc}")
        return
    registered, active = bool(record["status_code"]), record["status_code"] == 1
    _status_strip(backend, pid, uid, record)
    if not registered:
        st.warning("Este identificador não tem registro no contrato. Faça o cadastro na aba 1.")
        return

    # ---------------------------------------------------------------- passo 1
    with st.container(border=True):
        st.markdown("**Passo 1. Revogar o template vigente**")
        st.caption(
            "Chama `revokeTemplate` no contrato e apaga o template cifrado fora da cadeia. A partir daí o "
            "contrato rejeita qualquer verificação deste usuário, mesmo com a íris e o token corretos."
        )
        if st.button("Revogar template", key="rev_revogar", type="primary", disabled=not active):
            with st.spinner("Revogando na cadeia…"):
                outcome = actions.revoke(backend, st.session_state, pid)
            store_outcome(_REVOKE, outcome)
            st.rerun()
        if not active:
            st.caption("O template já está revogado: siga para o passo 2.")
        error = take_error(_REVOKE)
        if error:
            st.error(error)
        last = last_outcome(_REVOKE, pid)
        if last is not None:
            show_revoke_result(last["data"], compact=True)

    # ---------------------------------------------------------------- passo 2
    with st.container(border=True):
        st.markdown("**Passo 2. Reemitir com um novo token**")
        st.caption(
            "Chama `reissueTemplate`: sorteia outro token, gera um novo template da mesma íris e registra o novo "
            "compromisso (a versão aumenta). Funciona a partir de um template ativo (rotação) ou revogado."
        )
        suggest_capture(backend, "rev", pid, same_capture=True)
        picked = pick_image(backend, "rev", "Imagem de íris para a reemissão (gera o novo template)")
        st.caption(
            "Sugestão: a captura que gerou o template vigente. As conferências do passo 3 têm um seletor "
            "próprio, que depois da reemissão passa para OUTRA captura do mesmo olho."
        )
        keep = st.checkbox(
            "Guardar o novo token na carteira desta sessão (simula o dispositivo do usuário)",
            value=bool(backend.settings["wallet_default"]), key="rev_carteira", persist_state="session",
        )
        if st.button("Reemitir template", key="rev_reemitir", type="primary", disabled=picked is None):
            before = (session.user_info(st.session_state, pid) or {}).get("source")
            with st.spinner("Reemitindo: CNN, BioHashing com novo token, cifragem e registro na cadeia…"):
                outcome = actions.reissue(
                    backend, st.session_state, pid, picked, keep_token=keep,
                    operating_point=current_operating_point(backend),
                )
            if outcome.ok:
                _remember_reissue(pid, (outcome.data or {}).get("version"), before, picked)
            store_outcome(_REISSUE, outcome)
            st.rerun()
        error = take_error(_REISSUE)
        if error:
            st.error(error)
        last = last_outcome(_REISSUE, pid)
        if last is not None:
            fresh = take_token(_REISSUE, pid)
            show_issue_result(
                last["data"], pid, "reissue", "rev", token_hex=fresh["token_hex"] if fresh else None,
                in_wallet=bool(fresh and fresh["in_wallet"]), compact=True,
            )

    # ---------------------------------------------------------------- passo 3
    with st.container(border=True):
        st.markdown("**Passo 3. Conferir o que deixou de funcionar**")
        st.caption(
            "As conferências abaixo são verificações reais, gravadas na trilha de auditoria. A amostra tem "
            "seletor próprio: por padrão, outra captura do mesmo olho, diferente da que gerou o template vigente."
        )
        suggest_capture(backend, CHECK_IMAGE, pid, also_avoid=_reissue_base(pid, record).get("avoid", ()))
        sample = pick_image(backend, CHECK_IMAGE, "Amostra apresentada nas conferências")
        line = _check_capture_line(pid, record, sample)
        if line:
            st.caption(line)
        hint = describe_sample(pid, sample)
        if hint:
            st.caption(hint)
        token, note, token_error = token_input("rev", pid)
        if token_error:
            st.error(token_error)
        ready = sample is not None and token is not None
        if st.button("Verificar com este token", key="rev_verificar", disabled=not ready):
            with st.spinner("Verificando…"):
                outcome = actions.verify(
                    backend, st.session_state, pid, sample, token, note=note,
                    operating_point=current_operating_point(backend),
                )
            store_outcome(_CHECK, outcome)
            if note == TYPED_TOKEN:
                forget_typed_token("rev")
            st.rerun()
        error = take_error(_CHECK)
        if error:
            st.error(error)
        last = last_outcome(_CHECK, pid)
        if last is not None:
            st.markdown(f"**Resultado da conferência** ({last['when']}; {last.get('note') or 'token apresentado'})")
            show_verify_result(last["data"], compact=True)

        st.divider()
        st.markdown("**Hash antigo direto ao contrato**")
        st.caption(
            "Simula um operador que apresenta ao contrato um compromisso já substituído ou revogado AFIRMANDO "
            "que a comparação casou (`matched = true`). Não há comparação biométrica: quem decide é o contrato."
        )
        try:
            previous = backend.previous_hashes(pid)
        except Exception as exc:  # noqa: BLE001
            previous = []
            st.error(f"Não foi possível ler a trilha do usuário: {exc}")
        if not previous:
            st.caption("Ainda não há compromisso antigo deste usuário (revogue ou reemita primeiro).")
        else:
            labels = {item["template_hash"]: f"versão {item['version']} · {short_hex(item['template_hash'], 18, 8)}"
                      for item in previous}
            chosen = keyed_select("Compromisso antigo", list(labels), key="rev_hash_antigo", format_func=labels.get)
            if st.button("Enviar ao contrato com matched = true", key="rev_hash_enviar"):
                with st.spinner("Enviando ao contrato…"):
                    outcome = actions.claim_match(backend, st.session_state, pid, chosen)
                store_outcome(_HASH, outcome)
                st.rerun()
        error = take_error(_HASH)
        if error:
            st.error(error)
        last = last_outcome(_HASH, pid)
        if last is not None:
            data = last["data"]
            if data.get("accepted"):
                st.error("O contrato ACEITOU este hash: ele é o compromisso vigente e ativo do usuário.")
            else:
                st.success(
                    "O contrato REJEITOU o hash antigo (accepted = false), embora o operador tenha afirmado que a "
                    "comparação casou. " + REASON_HINTS.get(str(data.get("reason")), "")
                )
            with st.expander("Detalhes: transação e latência"):
                show_chain(data.get("chain"), "stale_hash")
                show_timings(data.get("timings"), title="Latência (somente cadeia)")

    _history(pid)
