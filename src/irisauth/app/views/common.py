"""Componentes compartilhados pelas páginas da aplicação (Streamlit).

Convenções:

* todo componente interativo recebe uma ``key`` estável (prefixo da página + nome), o que
  mantém a escolha ao trocar de aba (``persist_state="session"``) e permite dirigi-lo
  nos testes com ``AppTest``;
* números aparecem com vírgula decimal; hashes longos ficam em ``st.code`` (copiáveis);
* nenhum componente mostra embedding ou template: só o que o serviço devolve como
  resultado público (compromisso, transação, gás, tempos, similaridade e limiar).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Collection, Iterator, Sequence

import pandas as pd
import streamlit as st

from irisauth.app import session
from irisauth.app.actions import Outcome, PickedImage, decode_upload, parse_token
from irisauth.app.backend import DATASET_TITLES, PARTITION_LABELS, Backend
from irisauth.app.diagram import score_svg
from irisauth.app.formatting import (
    CONTRACT_FUNCTION,
    REASON_HINTS,
    STAGE_LABELS,
    fmt_int,
    fmt_ms,
    fmt_number,
    fmt_score,
    point_label,
    revoked_by_text,
    status_pt,
)

__all__ = [
    "PAGE_KEY",
    "OPERATING_POINT_KEY",
    "store_outcome",
    "take_error",
    "last_outcome",
    "take_token",
    "dataset_title",
    "keyed_select",
    "pick_image",
    "preset_image",
    "pick_user",
    "TYPED_TOKEN",
    "forget_typed_token",
    "token_input",
    "current_operating_point",
    "show_issue_result",
    "show_verify_result",
    "show_revoke_result",
    "show_chain",
    "show_timings",
    "user_label",
    "goto_page",
]

#: Chave de sessão da aba ativa.
PAGE_KEY = "pagina"
#: Chave de sessão do ponto de operação escolhido na barra lateral.
OPERATING_POINT_KEY = "ponto_operacao"

_ORIGIN_DATASET = "Base de dados"
_ORIGIN_UPLOAD = "Enviar arquivo"
_OTHER_USER = "__outro__"
_PASTE_TOKEN = "__colar__"
_EYE_LABELS = {"L": "esquerdo (L)", "R": "direito (R)", "S": "sintético (S)"}
_UPLOAD_TYPES = ["jpg", "jpeg", "png", "bmp", "tif", "tiff"]


# ---------------------------------------------------------------------------- resultado entre execuções
# Depois de cada ação a página é redesenhada por inteiro (``st.rerun``), para que o estado da
# cadeia, os botões e a barra lateral reflitam a operação. O resultado público fica na sessão
# para reexibição; o token recém-emitido atravessa UMA execução e é removido ao ser mostrado.
def store_outcome(prefix: str, outcome: Outcome) -> None:
    """Guarda o resultado de uma ação para a próxima execução do script."""
    if not outcome.ok:
        st.session_state[f"{prefix}_erro"] = outcome.error
        return
    st.session_state.pop(f"{prefix}_erro", None)
    st.session_state[f"{prefix}_ultimo"] = {
        "kind": outcome.kind, "pid": outcome.pid, "data": outcome.data,
        "note": (outcome.row or {}).get("note", ""), "when": (outcome.row or {}).get("when", ""),
    }
    if outcome.token_hex:
        st.session_state[f"{prefix}_token_unico"] = {
            "pid": outcome.pid, "token_hex": outcome.token_hex, "in_wallet": outcome.in_wallet,
        }


def take_error(prefix: str) -> str | None:
    """Mensagem de erro da última ação (mostrada uma vez)."""
    return st.session_state.pop(f"{prefix}_erro", None)


def last_outcome(prefix: str, pid: str | None = None) -> dict | None:
    """Último resultado guardado da página (opcionalmente só se for do usuário ``pid``)."""
    last = st.session_state.get(f"{prefix}_ultimo")
    if last is None or (pid is not None and last.get("pid") != pid):
        return None
    return last


def take_token(prefix: str, pid: str | None = None) -> dict | None:
    """Retira da sessão o token recém-emitido: quem chama o exibe uma única vez."""
    flash = st.session_state.pop(f"{prefix}_token_unico", None)
    if flash is None or (pid is not None and flash.get("pid") != pid):
        return None
    return flash


# ---------------------------------------------------------------------------- utilidades
def dataset_title(backend: Backend, dataset: str) -> str:
    """Nome de exibição do subconjunto; no perfil de fumaça, marcado como imitação sintética."""
    title = DATASET_TITLES.get(dataset, dataset)
    return f"{title} (imitação sintética)" if backend.synthetic_profile else title


def keyed_select(
    label: str, options: Sequence[Any], key: str, format_func: Callable[[Any], str] = str,
    help: str | None = None, disabled: bool = False,
) -> Any:
    """``st.selectbox`` cuja escolha persiste na sessão e volta à primeira opção se sair das opções.

    A troca é feita atribuindo o novo valor ao estado da sessão (e não só apagando a chave):
    é isso que faz o navegador atualizar o texto exibido quando as opções mudam.
    """
    options = list(options)
    if key in st.session_state and st.session_state[key] not in options:
        if options:
            st.session_state[key] = options[0]
        else:
            del st.session_state[key]
    return st.selectbox(
        label, options, key=key, format_func=format_func, help=help, disabled=disabled, persist_state="session",
    )


def goto_page(label: str) -> None:
    """Callback de botão: troca a aba ativa (só pode ser chamado em ``on_click``)."""
    st.session_state[PAGE_KEY] = label


def current_operating_point(backend: Backend) -> str:
    """Ponto de operação em uso nesta sessão (o da barra lateral, ou o inicial)."""
    return str(st.session_state.get(OPERATING_POINT_KEY) or backend.default_operating_point)


def user_label(pid: str) -> str:
    """Rótulo de um usuário da sessão: pseudônimo abreviado e origem da imagem do cadastro.

    O rótulo não muda ao longo da sessão (não inclui estado nem versão), para que a escolha
    feita em uma lista continue valendo depois de uma revogação ou reemissão.
    """
    info = session.user_info(st.session_state, pid) or {}
    parts = [pid if len(pid) <= 14 else f"{pid[:12]}…"]
    source = info.get("source")
    if source:
        parts.append(f"{str(source['dataset']).capitalize()} {source['subject']}/{source['eye']}")
    elif info:
        parts.append("imagem enviada")
    return " · ".join(parts)


# ---------------------------------------------------------------------------- escolha da imagem
def preset_image(
    backend: Backend, prefix: str, source: dict | None, avoid_image_id: str | None = None,
    also_avoid: Collection[str] = (),
) -> bool:
    """Pré-seleciona no seletor ``prefix`` a classe (indivíduo e olho) de ``source``.

    Com ``avoid_image_id`` escolhe a primeira captura DIFERENTE dessa (sugestão para uma
    verificação genuína) e, se possível, também diferente das de ``also_avoid`` (por exemplo,
    a captura do cadastro depois de uma reemissão com outra captura); sem ``avoid_image_id``,
    escolhe a própria captura de ``source`` (sugestão para a reemissão). Precisa ser chamado
    antes de o seletor ser desenhado na execução corrente.

    Returns:
        ``True`` se a pré-seleção foi aplicada.
    """
    if not source or source.get("dataset") not in backend.datasets():
        return False
    dataset, subject, eye = source["dataset"], source["subject"], source["eye"]
    images = backend.images(dataset, subject, eye)
    if not images:
        return False
    names = {item["image_id"]: item["name"] for item in images}
    if avoid_image_id is None:
        chosen = names.get(source.get("image_id"), images[0]["name"])
    else:
        avoid = {avoid_image_id, *also_avoid}
        chosen = next(
            (name for image_id, name in names.items() if image_id not in avoid),
            next((name for image_id, name in names.items() if image_id != avoid_image_id), images[0]["name"]),
        )
    st.session_state[f"{prefix}_origem"] = _ORIGIN_DATASET
    st.session_state[f"{prefix}_dataset"] = dataset
    if dataset == "thousand":
        st.session_state[f"{prefix}_particao"] = backend.partitions().get(subject, "all")
    st.session_state[f"{prefix}_individuo"] = subject
    st.session_state[f"{prefix}_olho"] = eye
    st.session_state[f"{prefix}_imagem"] = chosen
    return True


def pick_image(backend: Backend, prefix: str, heading: str, allow_upload: bool = True) -> PickedImage | None:
    """Seletor de imagem: navegador da base (indivíduo, olho, captura) ou envio de arquivo.

    Returns:
        A imagem escolhida, ou ``None`` enquanto não houver uma imagem válida.
    """
    st.markdown(f"**{heading}**")
    origin = _ORIGIN_DATASET
    if allow_upload:
        origin = st.radio(
            "Origem da imagem", [_ORIGIN_DATASET, _ORIGIN_UPLOAD], horizontal=True, key=f"{prefix}_origem",
            label_visibility="collapsed", persist_state="session",
        )
    if origin == _ORIGIN_UPLOAD:
        return _pick_upload(backend, prefix)
    return _pick_dataset(backend, prefix)


def _pick_upload(backend: Backend, prefix: str) -> PickedImage | None:
    uploaded = st.file_uploader(
        "Imagem de íris (infravermelho próximo)", type=_UPLOAD_TYPES, key=f"{prefix}_arquivo",
        max_upload_size=int(backend.settings["max_upload_mb"]),
        help="O arquivo é decodificado em memória e não é gravado em disco pela aplicação.",
    )
    if uploaded is None:
        st.caption("Envie uma imagem em tons de cinza (JPEG, PNG, BMP ou TIFF). Ela é processada só em memória.")
        return None
    try:
        array = decode_upload(uploaded.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return None
    size = f"{array.shape[1]}×{array.shape[0]}"
    st.image(array, width=260, caption=f"{uploaded.name} ({size} pixels)")
    return PickedImage(origin="upload", payload=array, label=f"imagem enviada ({size})", source=None)


def _pick_dataset(backend: Backend, prefix: str) -> PickedImage | None:
    datasets = backend.datasets()
    if not datasets:
        st.error(
            f"Nenhum manifesto encontrado em {backend.cfg.paths.manifests}. Prepare os dados com: "
            f"`python -m irisauth.data.prepare --config {backend.cfg.config_path}`"
        )
        return None
    left, right = st.columns([3, 2], gap="medium")
    with left:
        dataset = keyed_select(
            "Subconjunto", datasets, key=f"{prefix}_dataset", format_func=lambda d: dataset_title(backend, d),
        )
        partitions = backend.partitions() if dataset == "thousand" else {}
        partition = "all"
        if partitions:
            partition = keyed_select(
                f"Partição no fold {backend.fold}", ["test", "val", "train", "all"], key=f"{prefix}_particao",
                format_func=lambda p: PARTITION_LABELS.get(p, p),
                help="Para demonstrar verificação em conjunto aberto, use indivíduos de teste: são o bloco de teste "
                     "do fold do modelo carregado, que a rede nunca viu.",
            )
        subjects = backend.subjects(dataset, partition)
        if not subjects:
            st.warning("Não há indivíduos nesta seleção.")
            return None
        col_subject, col_eye, col_image = st.columns(3)
        with col_subject:
            subject = keyed_select("Indivíduo", subjects, key=f"{prefix}_individuo")
        with col_eye:
            eye = keyed_select(
                "Olho", backend.eyes(dataset, subject), key=f"{prefix}_olho", format_func=lambda e: _EYE_LABELS.get(e, e),
            )
        images = backend.images(dataset, subject, eye)
        with col_image:
            name = keyed_select("Captura", [item["name"] for item in images], key=f"{prefix}_imagem")
        item = next(i for i in images if i["name"] == name)
        actual = partitions.get(subject)
        if dataset != "thousand":
            st.caption("Outro sensor (teste entre sensores): o limiar de operação foi calibrado no Thousand.")
        elif actual == "train":
            st.caption("Atenção: este indivíduo foi visto pela rede no treino. Prefira os de teste.")
        elif actual == "val":
            st.caption("Este indivíduo foi usado para calibrar o limiar de operação (validação).")
    path = backend.image_file(item["rel_path"])
    with right:
        if not path.is_file():
            st.error(f"Arquivo de imagem não encontrado: {path}")
            return None
        st.image(str(path), width=260, caption=f"{item['image_id']} ({item['width']}×{item['height']} pixels)")
    label = f"{dataset_title(backend, dataset)} {subject}/{eye}, captura {name}"
    source = {
        "dataset": dataset, "subject": subject, "eye": eye, "image_id": item["image_id"],
        "rel_path": item["rel_path"], "partition": actual,
    }
    return PickedImage(origin="dataset", payload=path, label=label, source=source)


# ---------------------------------------------------------------------------- usuário e token
def pick_user(prefix: str, label: str = "Usuário") -> str | None:
    """Escolhe um usuário cadastrado nesta sessão ou digita outro identificador pseudônimo."""
    users = session.session_users(st.session_state)
    if users:
        # Rótulos calculados agora: a função de formatação não pode depender do estado da sessão.
        labels = {pid: user_label(pid) for pid in users}
        labels[_OTHER_USER] = "outro identificador (digitar)"
        choice = keyed_select(
            label, [*users, _OTHER_USER], key=f"{prefix}_usuario", format_func=lambda pid: labels.get(pid, str(pid)),
            help="Usuários cadastrados nesta sessão do navegador. O identificador é um pseudônimo sorteado.",
        )
        if choice != _OTHER_USER:
            return choice
    typed = st.text_input(
        "Identificador pseudônimo", key=f"{prefix}_usuario_texto", persist_state="session",
        placeholder="identificador informado no cadastro",
        help="A cadeia guarda apenas o hash deste identificador. Nunca use nome, CPF ou e-mail.",
    )
    return (typed or "").strip() or None


#: Descrição de um token digitado (em oposição a um token da carteira da sessão).
TYPED_TOKEN = "token digitado"


def forget_typed_token(prefix: str) -> None:
    """Marca o campo de token digitado para ser esvaziado na próxima execução.

    Chamado depois de uma verificação feita com um token digitado: como um campo de senha, o
    valor não fica no formulário (nem no estado da sessão) depois de usado.
    """
    st.session_state[f"{prefix}_token_limpar"] = True


def token_input(prefix: str, pid: str | None) -> tuple[bytes | None, str, str | None]:
    """Token apresentado pelo usuário: da carteira da sessão ou digitado.

    Returns:
        ``(token, descrição, erro)``; ``token`` é ``None`` enquanto não houver um token válido
        e ``erro`` traz o motivo quando o texto digitado é inválido. A descrição é
        ``TYPED_TOKEN`` quando o token foi digitado.
    """
    if st.session_state.pop(f"{prefix}_token_limpar", False):
        st.session_state[f"{prefix}_token_texto"] = ""
    versions = session.wallet_versions(st.session_state, pid) if pid else []
    choice: Any = _PASTE_TOKEN
    if versions:
        newest = versions[0]

        def describe(option: Any) -> str:
            if option == _PASTE_TOKEN:
                return "digitar ou colar outro token"
            suffix = " (emitido por último)" if option == newest else " (anterior)"
            return f"carteira da sessão: token da versão {option}{suffix}"

        # Quando um token novo entra na carteira (cadastro ou reemissão), ele passa a ser o
        # pré-selecionado; fora isso, vale a escolha de quem opera a demonstração.
        key, marker = f"{prefix}_token_origem", f"{prefix}_token_mais_novo"
        if st.session_state.get(marker) != (pid, newest):
            st.session_state[marker] = (pid, newest)
            st.session_state[key] = newest
        choice = keyed_select(
            "Token apresentado (segundo fator)", [*versions, _PASTE_TOKEN], key=key, format_func=describe,
            help="A carteira simula o dispositivo do usuário e existe só nesta sessão do navegador.",
        )
    if choice != _PASTE_TOKEN:
        return session.wallet_token(st.session_state, pid, int(choice)), f"token da carteira (versão {choice})", None
    text = st.text_input(
        "Token do usuário (64 dígitos hexadecimais)", type="password", key=f"{prefix}_token_texto",
        placeholder="valor entregue no cadastro ou na reemissão", autocomplete="off",
        help="O token não é guardado pelo serviço nem enviado à cadeia: ele só define a projeção do BioHash.",
    )
    if not (text or "").strip():
        return None, TYPED_TOKEN, None
    try:
        return parse_token(text), TYPED_TOKEN, None
    except ValueError as exc:
        return None, TYPED_TOKEN, str(exc)


# ---------------------------------------------------------------------------- resultados
@contextmanager
def _details(compact: bool, label: str) -> Iterator[None]:
    """No modo compacto, o detalhe fica recolhido em um expansor; no modo normal, fica à vista."""
    if compact:
        with st.expander(label):
            yield
    else:
        yield


def _cost_line(data: dict) -> str:
    """Resumo de custo em uma linha: bloco, gás, latência da transação e latência total."""
    chain, timings = data.get("chain") or {}, data.get("timings") or {}
    parts = []
    if chain:
        parts += [
            f"bloco {fmt_int(chain.get('block_number'))}",
            f"gás {fmt_int(chain.get('gas_used'))}",
            f"transação em {fmt_ms(chain.get('latency_ms'))}",
        ]
    parts.append(f"total de {fmt_ms(timings.get('total_ms'))}")
    return " · ".join(parts)


def show_timings(timings: dict | None, title: str = "Latência por etapa") -> None:
    """Tabela dos tempos por etapa de uma operação (o total vem na última linha)."""
    if not timings:
        return
    total = float(timings.get("total_ms") or 0.0)
    rows = []
    for key, label in STAGE_LABELS.items():
        value = float(timings.get(key) or 0.0)
        rows.append({
            "Etapa": label,
            "Tempo (ms)": fmt_number(value, 2),
            "Parcela (%)": round(100.0 * value / total, 1) if total > 0 else 0.0,
        })
    rows.append({"Etapa": "Total (ponta a ponta)", "Tempo (ms)": fmt_number(total, 2), "Parcela (%)": 100.0})
    st.markdown(f"**{title}**")
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={
            "Tempo (ms)": st.column_config.TextColumn(alignment="right"),
            "Parcela (%)": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
        },
    )


def show_chain(chain: dict | None, kind: str) -> None:
    """Dados da transação que registrou a operação na cadeia (hash, bloco, gás, latência)."""
    if not chain:
        st.info("Nenhuma transação foi enviada: nada foi gravado na cadeia nesta operação.")
        return
    function = chain.get("operation") or CONTRACT_FUNCTION.get(kind, "")
    st.markdown(f"**Registro na cadeia** (função `{function}` do contrato)")
    cols = st.columns(3)
    cols[0].metric("Bloco", fmt_int(chain.get("block_number")))
    cols[1].metric("Gás consumido", fmt_int(chain.get("gas_used")))
    cols[2].metric("Latência da transação", fmt_ms(chain.get("latency_ms")))
    st.caption("Hash da transação")
    st.code(str(chain.get("tx_hash")), language=None, wrap_lines=True)
    st.caption(f"Conta operadora que enviou: {chain.get('sender')}")


def show_issue_result(
    data: dict, pid: str, kind: str, prefix: str, token_hex: str | None = None, in_wallet: bool = False,
    compact: bool = False,
) -> None:
    """Resultado de um cadastro ou de uma reemissão.

    ``token_hex`` só chega na execução em que o template foi emitido: é a única vez em que o
    token aparece. Nas reexibições seguintes mostra-se apenas o aviso de que ele já foi entregue.
    Com ``compact=True`` os identificadores, a transação e os tempos ficam em um expansor.
    """
    version = data.get("version")
    if kind == "enroll":
        st.success(
            f"Usuário cadastrado: template protegido emitido (versão {version}) e compromisso registrado na cadeia."
        )
    else:
        st.success(
            f"Template reemitido: versão {data.get('previous_version')} → {version}. "
            "O token anterior e o hash anterior deixaram de valer."
        )
    with st.container(border=True):
        st.markdown("**Token do usuário (segundo fator)**")
        if token_hex:
            st.warning(
                "Guarde este token AGORA. Ele é o segundo fator do usuário, é exibido uma única vez e "
                "não é armazenado pelo serviço nem enviado à cadeia. Sem ele, o template não pode ser verificado."
            )
            st.code(token_hex, language=None, wrap_lines=True)
            st.download_button(
                "Baixar o token (.token)", data=token_hex + "\n", file_name=f"usuario_{pid[:12]}_v{version}.token",
                mime="text/plain", on_click="ignore", key=f"{prefix}_baixar_token",
            )
            if in_wallet:
                st.caption("Também foi guardado na carteira desta sessão, que simula o dispositivo do usuário.")
        else:
            wallet = version in session.wallet_versions(st.session_state, pid)
            st.info(
                "O token desta emissão já foi exibido uma única vez e não será mostrado de novo. "
                + ("Ele está na carteira desta sessão." if wallet else "Ele não foi guardado nesta sessão.")
            )
    if compact:
        st.caption(f"Função `{CONTRACT_FUNCTION[kind]}`: {_cost_line(data)}.")
    with _details(compact, "Detalhes: identificadores, transação e latência por etapa"):
        cols = st.columns(3)
        cols[0].metric("Versão do template", fmt_int(version))
        cols[1].metric(
            "Template protegido", f"{data.get('n_bits')} bits",
            help=f"{data.get('template_bytes')} bytes; o embedding sem proteção ocupa 512 bytes (128 valores float32).",
        )
        cols[2].metric("Latência total (ponta a ponta)", fmt_ms((data.get("timings") or {}).get("total_ms")))
        left, right = st.columns(2, gap="medium")
        with left:
            st.caption("Identificador pseudônimo (fica com o usuário)")
            st.code(pid, language=None, wrap_lines=True)
            st.caption("Compromisso do template na cadeia: keccak256(salt ‖ template)")
            st.code(str(data.get("template_hash")), language=None, wrap_lines=True)
            st.caption("Identificador na cadeia: keccak256(pseudônimo)")
            st.code(str(data.get("user_id_hash")), language=None, wrap_lines=True)
            st.caption(
                "Fora da cadeia ficou só o template cifrado (AES-256-GCM) com o seu salt. "
                f"Modelo: {data.get('model_id')}."
            )
        with right:
            show_chain(data.get("chain"), kind)
        show_timings(data.get("timings"))


def show_verify_result(data: dict, compact: bool = False) -> None:
    """Resultado de uma verificação: decisão, similaridade x limiar, estado na cadeia e auditoria.

    Com ``compact=True`` a explicação, a transação e os tempos ficam em um expansor.
    """
    reason = str(data.get("reason"))
    message = REASON_HINTS.get(reason, reason)
    if data.get("accepted"):
        st.success(f"VERIFICAÇÃO ACEITA. {message}")
    else:
        st.error(f"VERIFICAÇÃO REJEITADA. {message}")
    score, threshold = data.get("score"), data.get("threshold")
    if threshold is not None:
        st.image(
            score_svg(score, float(threshold), bool(data.get("accepted"))),
            alt="Similaridade da amostra em relação ao limiar de operação",
        )
    cols = st.columns(4)
    cols[0].metric("Similaridade", fmt_score(score) if score is not None else "não calculada")
    cols[1].metric("Limiar de operação", fmt_score(threshold) if threshold is not None else "n/d")
    cols[2].metric("Estado na cadeia", status_pt(data.get("status")))
    cols[3].metric("Versão vigente", fmt_int(data.get("version")))
    if compact and data.get("logged"):
        st.caption(f"Tentativa gravada na cadeia (`logVerification`): {_cost_line(data)}.")
    with _details(compact, "Detalhes: decisão, transação e latência por etapa"):
        integrity = {True: "confere com o compromisso da cadeia", False: "NÃO confere com o compromisso da cadeia",
                     None: "não verificada (não havia template para conferir)"}[data.get("integrity_ok")]
        st.markdown(
            f"- Comparação biométrica fora da cadeia: **{'casou' if data.get('matched') else 'não casou'}** "
            f"(aceitar se similaridade ≥ limiar).\n"
            f"- Integridade do template guardado fora da cadeia: **{integrity}**.\n"
            f"- Decisão final, calculada pelo contrato: **{'aceita' if data.get('accepted') else 'rejeitada'}** "
            "(exige comparação casada, template ativo e hash vigente)."
        )
        if data.get("operating_point") and threshold is not None:
            st.caption(
                f"Ponto de operação do limiar: {point_label(str(data['operating_point']))}. Na validação, este "
                f"limiar deu FMR {fmt_number(float(data.get('val_fmr', float('nan'))) * 100, 2)}% e "
                f"FNMR {fmt_number(float(data.get('val_fnmr', float('nan'))) * 100, 2)}%."
            )
        if data.get("logged"):
            show_chain(data.get("chain"), "verify")
            st.caption("A tentativa ficou gravada na trilha de auditoria (evento VerificationLogged), aceita ou não.")
        else:
            st.info("Nada foi gravado na cadeia: o identificador não tem registro no contrato.")
        show_timings(data.get("timings"))


def show_revoke_result(data: dict, compact: bool = False) -> None:
    """Resultado de uma revogação (com ``compact=True``, o detalhe fica em um expansor).

    Se o evento ``Revoked`` trouxe ``by_holder``, diz quem enviou a revogação (o titular do
    registro ou a operadora/proprietária).
    """
    st.success(
        f"Template revogado (versão {data.get('version')}). O contrato passou a rejeitar qualquer verificação "
        f"deste usuário; {data.get('deleted_templates')} registro(s) cifrado(s) apagado(s) do repositório fora da cadeia."
    )
    if data.get("by_holder") is not None:
        st.caption(f"Revogação enviada {revoked_by_text(data['by_holder'])} (campo byHolder do evento Revoked).")
    if compact:
        st.caption(f"Função `revokeTemplate`: {_cost_line(data)}.")
    with _details(compact, "Detalhes: compromisso revogado, transação e latência por etapa"):
        st.caption("Compromisso revogado")
        st.code(str(data.get("template_hash")), language=None, wrap_lines=True)
        show_chain(data.get("chain"), "revoke")
        show_timings(data.get("timings"))
