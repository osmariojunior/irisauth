"""Página inicial: o fluxo do MVP (Figura 1 do roteiro) e o que fica dentro e fora da cadeia."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from irisauth.app.backend import Backend, ChainStatus
from irisauth.app.diagram import FLOW_ALT, FLOW_CAPTION, flow_svg
from irisauth.app.views.common import goto_page

__all__ = ["render", "OFF_CHAIN_ITEMS", "ON_CHAIN_ITEMS", "NEVER_STORED_ITEMS"]

#: O que o protótipo guarda fora da cadeia.
OFF_CHAIN_ITEMS = (
    "template protegido (BioHash), cifrado com AES-256-GCM;",
    "o salt do compromisso e os metadados do registro (versão, número de bits, modelo);",
    "toda a computação pesada: pré-processamento, CNN, BioHashing e comparação.",
)

#: O que o protótipo grava na cadeia.
ON_CHAIN_ITEMS = (
    "identificador do usuário: keccak256 de um pseudônimo sorteado;",
    "compromisso do template: keccak256(salt ‖ template);",
    "estado (ativo ou revogado), versão e datas do registro;",
    "eventos de cadastro, verificação (casou, aceita), revogação e reemissão, com a conta que enviou.",
)

#: O que não é guardado em lugar nenhum pelo serviço.
NEVER_STORED_ITEMS = (
    "a imagem da íris e o embedding (existem só em memória, durante a operação);",
    "o token do usuário (entregue uma única vez; é o segundo fator);",
    "o identificador pseudônimo em claro, o escore e o limiar de cada comparação.",
)

_OPERATIONS = pd.DataFrame(
    [
        ["1. Cadastro", "registerTemplate", "registrar()",
         "imagem → CNN → BioHash(token novo) → template cifrado fora da cadeia; compromisso na cadeia"],
        ["2. Verificação", "logVerification", "registrarVerificação()",
         "amostra + token → BioHash → comparação com o template; o contrato decide e grava a tentativa"],
        ["3. Revogação", "revokeTemplate", "revogar()",
         "estado passa a revogado na cadeia; o template fora da cadeia é apagado"],
        ["3. Reemissão", "reissueTemplate", "reemitir()",
         "token novo → template novo da mesma íris; hash e versão novos na cadeia"],
    ],
    columns=["Aba", "Função do contrato", "Na Figura 1", "O que acontece"],
)


def _readiness(backend: Backend, chain: ChainStatus) -> None:
    pending = [item for item in backend.readiness(chain) if not item["ok"]]
    if not pending:
        st.success("Pronto para demonstrar: dados, modelo, limiar calibrado, nó local e contrato estão disponíveis.")
        return
    lines = ["**Pendências antes da demonstração**", ""]
    for item in pending:
        line = f"- {item['item']}: {item['detail']}"
        if item["fix"]:
            line += f"  \n  Como resolver: `{item['fix']}`"
        lines.append(line)
    if not chain.alive and chain.toolchain:
        lines.append("")
        lines.append("O nó também pode ser iniciado pelo botão da barra lateral.")
    st.error("\n".join(lines))


def render(backend: Backend, chain: ChainStatus, pages: dict[str, str]) -> None:
    """Desenha a página inicial.

    Args:
        backend: camada de apoio da aplicação.
        chain: estado da cadeia lido nesta execução.
        pages: rótulos das abas (``enroll``, ``verify``, ``lifecycle``, ``audit``, ``measure``).
    """
    st.subheader("Visão geral")
    st.markdown(
        "Este protótipo executa, de ponta a ponta, o MVP do experimento E2: autenticação por íris "
        "**sem segmentação** (CNN com cabeça ArcFace), com **template cancelável** (BioHashing com um token do "
        "usuário) guardado cifrado fora da cadeia, e um **contrato inteligente** em rede EVM local que guarda "
        "apenas o hash do template, o estado e a trilha de auditoria."
    )
    _readiness(backend, chain)

    st.image(flow_svg(), width="stretch", alt=FLOW_ALT)
    st.caption(FLOW_CAPTION + " Sob cada operação da cadeia aparece o nome da função do contrato IrisRegistry.")

    left, middle, right = st.columns(3, gap="medium")
    with left:
        st.markdown("**Fora da cadeia (off-chain)**")
        st.markdown("\n".join(f"- {item}" for item in OFF_CHAIN_ITEMS))
    with middle:
        st.markdown("**Na cadeia (on-chain)**")
        st.markdown("\n".join(f"- {item}" for item in ON_CHAIN_ITEMS))
    with right:
        st.markdown("**Não é armazenado**")
        st.markdown("\n".join(f"- {item}" for item in NEVER_STORED_ITEMS))

    st.markdown("**As quatro operações do contrato e onde demonstrá-las**")
    st.table(_OPERATIONS, hide_index=True)

    st.markdown("**Sequência sugerida da demonstração**")
    st.markdown(
        f"- **{pages['enroll']}**: escolher uma imagem de um indivíduo de teste e cadastrar; guardar o token.\n"
        f"- **{pages['verify']}**: outra captura do mesmo olho com o token (aceita); token errado (rejeitada); "
        "íris de outra pessoa com o token da vítima (rejeitada).\n"
        f"- **{pages['lifecycle']}**: revogar, mostrar a rejeição, reemitir com novo token e conferir que o "
        "token e o hash antigos não funcionam mais.\n"
        f"- **{pages['audit']}**: a trilha de eventos gravada no contrato.\n"
        f"- **{pages['measure']}**: latência e gás das operações da sessão e as tabelas dos experimentos."
    )
    st.button("Começar pelo cadastro", key="vg_ir_cadastro", type="primary", on_click=goto_page, args=(pages["enroll"],))
