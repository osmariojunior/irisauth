"""Montagem da interface: cabeçalho, aviso de dados sintéticos, barra lateral e abas.

``run()`` é chamado pelo script ``main.py`` a cada execução do Streamlit. As abas são
desenhadas sob demanda (só a aba ativa executa), e a aba ativa fica em
``st.session_state["pagina"]``.
"""
from __future__ import annotations

import logging

import streamlit as st

from irisauth.app import session
from irisauth.app.backend import Backend
from irisauth.app.options import AppOptions, OptionsError, resolve_options
from irisauth.app.views import audit, enroll, lifecycle, measurements, overview, sidebar, verify
from irisauth.app.views.common import PAGE_KEY

__all__ = ["PAGES", "PAGE_LABELS", "PARTITION_NOTICE", "SYNTHETIC_MODEL_NOTICE", "get_backend", "run"]

log = logging.getLogger(__name__)

#: Abas da aplicação: chave interna -> rótulo exibido.
PAGES: dict[str, str] = {
    "overview": "Visão geral",
    "enroll": "1. Cadastro",
    "verify": "2. Verificação",
    "lifecycle": "3. Revogação e reemissão",
    "audit": "4. Auditoria",
    "measure": "5. Medições",
}
PAGE_LABELS: tuple[str, ...] = tuple(PAGES.values())

PARTITION_NOTICE = "ATENÇÃO: modelo divergente da partição do fold."

SYNTHETIC_MODEL_NOTICE = (
    "ATENÇÃO: o modelo carregado foi treinado com dados SINTÉTICOS. As decisões e os números desta sessão "
    "verificam apenas o encanamento do código e NÃO são resultados experimentais."
)

_DISSERTATION = (
    "Dissertação “Segurança e Descentralização na Autenticação por Íris: Uma Arquitetura Baseada em "
    "Aprendizagem Profunda e Blockchain” (UFS/PROCC). Protótipo do experimento E2: template cancelável e "
    "contrato inteligente em rede EVM local."
)


@st.cache_resource(show_spinner="Carregando a configuração do perfil…")
def get_backend(
    config_path: str, fold: int | None, node_port: int | None, device: str | None, operating_point: str | None
) -> Backend:
    """Camada de apoio compartilhada por todas as sessões (uma por combinação de opções)."""
    from pathlib import Path

    return Backend(AppOptions(Path(config_path), fold, node_port, device, operating_point))


def _banner(backend: Backend) -> None:
    """Avisos obrigatórios: dados ou modelo sintéticos e modelo que não confere com a partição do fold."""
    from irisauth.mvp.settings import SMOKE_NOTICE

    if backend.synthetic_profile:
        st.warning(SMOKE_NOTICE)
    elif backend.synthetic:
        st.error(SYNTHETIC_MODEL_NOTICE)
    warning = backend.model_info().partition_warning
    if warning:
        st.warning(f"{PARTITION_NOTICE} {warning}")


def run() -> None:
    """Executa a aplicação (uma passada do script do Streamlit)."""
    st.set_page_config(
        page_title="Autenticação por íris: protótipo", layout="wide", initial_sidebar_state="expanded",
    )
    try:
        options = resolve_options()
        backend = get_backend(
            str(options.config_path), options.fold, options.node_port, options.device, options.operating_point,
        )
    except (OptionsError, FileNotFoundError, ValueError) as exc:
        st.title("Autenticação por íris: protótipo (MVP)")
        st.error(str(exc))
        st.stop()

    session.init_state(st.session_state)
    st.title(backend.title)
    st.caption(_DISSERTATION)
    _banner(backend)

    chain = sidebar.render(backend)

    tabs = st.tabs(PAGE_LABELS, key=PAGE_KEY, on_change="rerun")
    renderers = {
        "overview": lambda: overview.render(backend, chain, PAGES),
        "enroll": lambda: enroll.render(backend, PAGES),
        "verify": lambda: verify.render(backend),
        "lifecycle": lambda: lifecycle.render(backend),
        "audit": lambda: audit.render(backend),
        "measure": lambda: measurements.render(backend),
    }
    for (key, _label), tab in zip(PAGES.items(), tabs):
        if tab.open:
            with tab:
                renderers[key]()

    # Só depois de a página estar desenhada: a carga da rede em segundo plano não deve
    # atrasar a primeira exibição (as importações pesadas disputariam o processador).
    if backend.settings["preload_model"]:
        backend.preload_model()
