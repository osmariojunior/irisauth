"""Barra lateral: estado do sistema (perfil, modelo, limiar, nó, contrato, usuários)."""
from __future__ import annotations

import streamlit as st

from irisauth.app import session
from irisauth.app.backend import Backend, BackendError, ChainStatus
from irisauth.app.formatting import fmt_int, fmt_pct, fmt_score, point_label, short_hex
from irisauth.app.views.common import OPERATING_POINT_KEY, keyed_select

__all__ = ["render", "UNPROTECTED_EER_LABEL", "PROTECTED_EER_LABEL"]

#: Rótulos das duas EER de validação da barra lateral: a do embedding (cosseno, sem proteção) e a
#: do template protegido (BioHash, token comprometido), que é a que acompanha o limiar de operação.
UNPROTECTED_EER_LABEL = "EER de validação sem proteção"
PROTECTED_EER_LABEL = "EER de validação protegida"


def _profile(backend: Backend) -> None:
    if backend.synthetic_profile:
        st.warning(
            f"Perfil **{backend.profile}**: dados SINTÉTICOS de fumaça. Nada do que aparece aqui é resultado "
            "experimental."
        )
    else:
        st.info(f"Perfil **{backend.profile}**: dados reais (CASIA-IrisV4).")
    try:
        shown = backend.cfg.config_path.relative_to(backend.cfg.project_root)
    except ValueError:
        shown = backend.cfg.config_path
    st.caption(f"Configuração: `{shown}`")


def _model(backend: Backend) -> None:
    st.markdown("**Modelo carregado (sistema A, CNN + ArcFace)**")
    info = backend.model_info()
    if not info.available:
        st.error(info.problem or "Modelo indisponível.")
        return
    st.markdown(
        f"Fold **{info.fold}** ({info.fold + 1}º de {info.n_folds}; semente do fold {info.fold_seed}) · "
        f"`{info.model_id}`"
    )
    st.caption(
        "Validação cruzada por indivíduo: os usuários de demonstração vêm do bloco de teste deste fold, que o "
        "modelo nunca viu."
    )
    if info.partition_warning:
        st.warning(
            "O modelo NÃO confere com a configuração, a partição e os pares de validação atuais deste fold. "
            "Detalhes no topo da página."
        )
    st.metric(
        UNPROTECTED_EER_LABEL, fmt_pct(info.val_eer),
        help="EER em conjunto aberto no conjunto de validação do fold, com o cosseno entre embeddings, ANTES do "
             "BioHashing. Não é a taxa do sistema protegido: essa aparece abaixo, junto do limiar de operação.",
    )
    origin = "dados sintéticos" if info.synthetic else "dados reais"
    st.caption(
        f"Embedding de {info.embedding_dim} dimensões; treinado no perfil {info.trained_profile or '?'} ({origin})"
        + (f", {info.epochs_run} épocas" if info.epochs_run else "")
        + "."
    )
    state = backend.model_state
    if state == "loaded":
        st.caption(f"Rede em memória (dispositivo: {backend.device_info.get('device', '?')}).")
    elif state == "loading":
        st.caption("Carregando a rede em segundo plano; a primeira operação com imagem espera a carga terminar.")
    elif state == "failed":
        st.error(f"A rede não pôde ser carregada: {backend.model_error}")
    elif backend.settings["preload_model"]:
        st.caption("Rede ainda não carregada: a carga em segundo plano começa logo após a abertura da página.")
    else:
        st.caption("Rede ainda não carregada: isso acontece na primeira operação com imagem.")
    if info.synthetic and not backend.synthetic_profile:
        st.error("O modelo carregado foi treinado com dados sintéticos, embora o perfil seja o completo.")


def _threshold(backend: Backend) -> None:
    st.markdown("**Limiar de operação (template protegido)**")
    try:
        points = backend.operating_points()
        block = backend.calibration()
    except BackendError as exc:
        st.error(str(exc))
        return
    names = [point.name for point in points]
    if OPERATING_POINT_KEY not in st.session_state and backend.default_operating_point in names:
        st.session_state[OPERATING_POINT_KEY] = backend.default_operating_point
    chosen = keyed_select(
        "Ponto de operação", names, key=OPERATING_POINT_KEY, format_func=point_label,
        help="Aceitar se a similaridade de Hamming for maior ou igual ao limiar. Os limiares vêm da "
             "calibração no conjunto de validação, no cenário de token comprometido.",
    )
    point = next(p for p in points if p.name == chosen)
    st.metric(
        PROTECTED_EER_LABEL, fmt_pct(block.get("val_eer")),
        help="EER de validação do template protegido (similaridade de Hamming entre BioHashes) no cenário de token "
             "comprometido, que é o cenário em que o limiar é calibrado.",
    )
    st.caption(
        f"Limiar {fmt_score(point.threshold)} ({backend.n_bits} bits). Na validação: FMR {fmt_pct(point.fmr)}, "
        f"FNMR {fmt_pct(point.fnmr)}. EER de validação com BioHash e token comprometido: {fmt_pct(block.get('val_eer'))}; "
        "a EER sem proteção, acima, é a do embedding antes do BioHashing."
    )


def _chain(backend: Backend, status: ChainStatus) -> None:
    st.markdown("**Nó RPC e contrato (EVM local)**")
    if status.alive:
        mining = {True: "um bloco por transação", False: "por intervalo"}.get(status.automine, "?")
        st.markdown(f"Nó **no ar** em `{status.rpc_url}`")
        st.caption(
            f"{status.client_version or 'Hardhat'} · bloco atual {fmt_int(status.block_number)} · mineração {mining}"
        )
    else:
        st.markdown(f"Nó **fora do ar** em `{status.rpc_url}`")
    if status.connected:
        st.caption("Contrato IrisRegistry")
        st.code(str(status.contract), language=None, wrap_lines=True)
        st.caption(f"{len(status.operators)} conta(s) operadora(s); proprietária {short_hex(status.owner)}")
    elif status.problem:
        st.error(status.problem)

    if not status.alive and status.toolchain:
        if st.button("Iniciar nó local e implantar o contrato", key="sb_iniciar_no", type="primary"):
            with st.spinner("Subindo o nó Hardhat e implantando o contrato…"):
                try:
                    backend.start_node()
                except BackendError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
    elif status.alive and status.managed:
        with st.expander("Reiniciar a cadeia"):
            st.caption(
                "O nó guarda a cadeia em memória. Reiniciar apaga TODOS os registros e eventos e implanta um "
                "contrato novo; os templates fora da cadeia que ficarem sem registro também são apagados."
            )
            # A chave muda a cada reinício para que a confirmação volte desmarcada.
            generation = int(st.session_state.get("sb_reinicios", 0))
            confirmed = st.checkbox(
                "Entendi: quero começar com a cadeia vazia", key=f"sb_confirmar_reinicio_{generation}",
            )
            if st.button("Reiniciar cadeia", key="sb_reiniciar", disabled=not confirmed):
                with st.spinner("Reiniciando o nó…"):
                    try:
                        backend.restart_chain()
                    except BackendError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state["sb_reinicios"] = generation + 1
                        st.rerun()


def _users(backend: Backend, status: ChainStatus) -> None:
    st.markdown("**Usuários cadastrados (na cadeia)**")
    if not status.connected:
        st.caption("Indisponível sem o contrato.")
        return
    try:
        registry = backend.registry()
        stored = backend.stored_templates()
    except Exception as exc:  # noqa: BLE001 - a barra lateral nunca derruba a página
        st.error(f"Não foi possível ler a trilha de auditoria: {exc}")
        return
    left, right = st.columns(2)
    left.metric("Usuários", fmt_int(registry.n_users))
    right.metric("Verificações", fmt_int(registry.n_verifications))
    by_holder = (
        f" ({fmt_int(registry.n_revoked_by_holder)} revogação(ões) pelo titular)" if registry.n_revoked_by_holder
        else ""
    )
    st.caption(
        f"{fmt_int(registry.n_active)} ativo(s), {fmt_int(registry.n_revoked)} revogado(s){by_holder}; "
        f"{fmt_int(registry.n_accepted)} verificação(ões) aceita(s). "
        f"Templates cifrados fora da cadeia: {fmt_int(stored)}."
    )
    if backend.orphans_removed:
        st.caption(
            f"{backend.orphans_removed} template(s) de uma cadeia anterior, sem registro na atual, foram apagados."
        )


def _session() -> None:
    st.markdown("**Esta sessão do navegador**")
    users = session.session_users(st.session_state)
    wallet = st.session_state.get(session.WALLET, {})
    tokens = sum(len(session.wallet_versions(st.session_state, pid)) for pid in wallet)
    st.caption(
        f"{len(users)} usuário(s) cadastrado(s) aqui; {tokens} token(s) na carteira (memória da sessão, "
        "some ao fechar ou recarregar a aba)."
    )
    if tokens and st.button("Esvaziar a carteira", key="sb_esvaziar_carteira"):
        session.wallet_clear(st.session_state)
        st.rerun()


def render(backend: Backend) -> ChainStatus:
    """Desenha a barra lateral e devolve o estado da cadeia lido nesta execução."""
    with st.sidebar:
        st.markdown("### Estado do sistema")
        _profile(backend)
        st.divider()
        _model(backend)
        st.divider()
        _threshold(backend)
        st.divider()
        status = backend.chain_status()
        _chain(backend, status)
        st.divider()
        _users(backend, status)
        st.divider()
        _session()
        st.button("Atualizar estado", key="sb_atualizar")
    return status
