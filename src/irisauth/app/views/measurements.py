"""Página 5: medições desta sessão (latência e gás) e resultados já gerados pelos experimentos."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from irisauth.app import session
from irisauth.app.backend import Backend
from irisauth.app.formatting import STAGE_COLORS, fmt_int, fmt_number
from irisauth.app.results import ExperimentResults, discover_results
from irisauth.app.views.common import keyed_select

__all__ = ["render"]


def _session_measurements(backend: Backend) -> None:
    st.markdown("### Operações desta sessão")
    st.caption(
        "Latência ponta a ponta e gás de cada operação feita nesta sessão de demonstração. São medições "
        "interativas, com poucas amostras e com a interface no mesmo processo: servem para ilustrar o custo de "
        "cada etapa, não para substituir as medições do experimento E2 (feitas em lote, com a máquina ociosa)."
    )
    frame = session.operations_frame(st.session_state)
    if frame.empty:
        st.info("Nenhuma operação nesta sessão ainda. Faça um cadastro e uma verificação para ver as medições.")
        return

    summary = session.operations_summary(st.session_state)
    shown = summary.copy()
    for column in ("Latência mediana (ms)", "Latência mín. (ms)", "Latência máx. (ms)"):
        shown[column] = shown[column].map(lambda v: fmt_number(v, 1))
    for column in ("Gás mediano", "Gás mín.", "Gás máx."):
        shown[column] = shown[column].map(lambda v: fmt_int(round(v)) if v is not None and v == v else "n/d")
    st.markdown("**Resumo por operação**")
    st.dataframe(shown, hide_index=True, width="stretch")

    stages = session.stage_means(st.session_state)
    if not stages.empty:
        st.markdown("**Tempo médio por etapa (ms)**")
        st.altair_chart(_stage_chart(stages), width="stretch", alt="Tempo médio por etapa de cada operação")
        st.caption(
            "Etapas cronometradas pelo serviço. 'Cadeia' inclui a pilha HTTP do web3.py; o nó Hardhat local é um "
            "processo único, sem consenso nem rede, de modo que esses tempos não estimam uma rede permissionada "
            "ou pública (apenas o gás é transferível, e só sob a mesma tabela de gás: o mesmo fork da EVM)."
        )

    st.markdown("**Todas as operações**")
    detail = frame.copy()
    for column in detail.columns:
        if column.endswith("(ms)"):
            detail[column] = detail[column].map(lambda v: fmt_number(v, 2) if v is not None and v == v else "")
    for column in ("Similaridade", "Limiar"):
        detail[column] = detail[column].map(lambda v: fmt_number(v, 4) if v is not None and v == v else "")
    st.dataframe(
        detail, hide_index=True, width="stretch",
        column_config={"Transação": st.column_config.TextColumn(width="medium")},
    )
    left, right = st.columns([1, 1])
    with left:
        st.download_button(
            "Baixar as medições da sessão (CSV)", data=frame.to_csv(index=False).encode("utf-8"),
            file_name=f"medicoes_sessao_{backend.profile}.csv", mime="text/csv", key="med_baixar", on_click="ignore",
        )
    with right:
        if st.button("Limpar as medições da sessão", key="med_limpar"):
            session.clear_operations(st.session_state)
            st.rerun()
    st.caption("O arquivo não contém token, embedding nem template: só identificadores públicos, tempos e gás.")


def _stage_chart(stages):
    """Barras horizontais empilhadas: uma por operação, um segmento por etapa.

    O gráfico é estático (sem zoom nem arraste), para que a rolagem da página não seja
    capturada por ele durante a apresentação.
    """
    import altair as alt

    order = list(STAGE_COLORS)
    data = stages.reset_index().melt(id_vars="Operação", var_name="Etapa", value_name="Tempo (ms)")
    data["ordem"] = data["Etapa"].map(order.index)
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("Tempo (ms):Q", stack="zero", title="Tempo médio (ms)"),
            y=alt.Y("Operação:N", sort=list(stages.index), title=None),
            color=alt.Color(
                "Etapa:N", sort=order, scale=alt.Scale(domain=order, range=[STAGE_COLORS[k] for k in order]),
                legend=alt.Legend(orient="bottom", title=None, columns=4),
            ),
            order=alt.Order("ordem:Q"),
            tooltip=["Operação:N", "Etapa:N", alt.Tooltip("Tempo (ms):Q", format=".2f")],
        )
        .properties(height=alt.Step(30))
    )


#: Largura, em pixels, das figuras dos experimentos (cabem inteiras na tela de projeção).
_FIGURE_WIDTH = 680


def _shown(backend: Backend, path) -> str:
    """Caminho relativo à raiz do projeto, quando possível (não expõe a pasta pessoal na tela)."""
    try:
        return str(Path(path).resolve().relative_to(Path(backend.cfg.project_root).resolve()))
    except ValueError:
        return str(path)


def _experiment(backend: Backend, item: ExperimentResults) -> None:
    st.markdown(f"**{item.title}**")
    st.caption(f"Arquivos em `{_shown(backend, item.directory)}` (atualizados em {item.updated_at}).")
    names = []
    if item.tables:
        names.append("Tabelas")
    if item.figures:
        names.append("Figuras")
    if item.report is not None:
        names.append("Relatório")
    for name, tab in zip(names, st.tabs(names)):
        with tab:
            if name == "Tabelas":
                labels = {str(t.path): t.label for t in item.tables}
                chosen = keyed_select("Tabela", list(labels), key=f"med_{item.key}_tabela", format_func=labels.get)
                st.markdown(_read(chosen))
            elif name == "Figuras":
                labels = {str(f.path): f.label for f in item.figures}
                chosen = keyed_select("Figura", list(labels), key=f"med_{item.key}_figura", format_func=labels.get)
                st.image(chosen, width=_FIGURE_WIDTH)
            else:
                st.markdown(_read(str(item.report)))


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError as exc:
        return f"Não foi possível ler `{path}`: {exc}"


def _experiment_results(backend: Backend) -> None:
    st.markdown("### Resultados dos experimentos no perfil ativo")
    found = discover_results(backend.results_dir)
    if not found:
        st.info(
            f"Ainda não há tabelas nem figuras em `{_shown(backend, backend.results_dir)}`. Elas aparecem aqui "
            "depois de executar "
            f"`python -m irisauth.experiments.e1_run --config {backend.cfg.config_path}` e "
            f"`python -m irisauth.experiments.e2_run --config {backend.cfg.config_path}`."
        )
        return
    if backend.synthetic_profile:
        st.warning(
            "As tabelas e figuras abaixo foram geradas no perfil de fumaça, com dados SINTÉTICOS: verificam o "
            "encanamento do código e NÃO são resultados experimentais."
        )
    else:
        st.caption("Tabelas e figuras gravadas pelos experimentos; a aplicação apenas as exibe, sem recalcular.")
    labels = {item.key: item.title for item in found}
    chosen = keyed_select("Experimento", list(labels), key="med_experimento", format_func=labels.get)
    _experiment(backend, next(item for item in found if item.key == chosen))


def render(backend: Backend) -> None:
    """Desenha a página de medições."""
    st.subheader("5. Medições")
    _session_measurements(backend)
    st.divider()
    _experiment_results(backend)
