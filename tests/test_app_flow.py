"""Fluxo principal da aplicação de demonstração, dirigido com ``AppTest``.

A aplicação roda de verdade (script ``src/irisauth/app/main.py``) contra um nó Hardhat
local REAL na porta 8547, iniciado pelo próprio botão da barra lateral. O extrator de
embeddings é fabricado (sem TensorFlow) e o perfil é o miniatura do ``conftest``, de modo
que o teste exercita interface, serviço, BioHashing, cifragem, repositório e contrato.
É pulado, com o motivo, se o Hardhat não estiver instalado ou a porta estiver ocupada.

Os tokens "sorteados" pelo serviço são substituídos por uma sequência fixa por teste. Com o
extrator fabricado, o limiar vem de apenas 64 pares impostores de validação; um token
realmente aleatório faria um impostor passar do limiar em cerca de 1 a 2% das execuções, o
que tornaria o teste instável sem dizer nada sobre o código. O sorteio real do token é
exercitado em ``test_app_real_model`` (modelo de fumaça, folga de vários desvios padrão).
"""
from __future__ import annotations

import hashlib
import itertools

import pytest

from test_app_support import (
    APP_SCRIPT,
    NODE_PORT,
    assert_no_exception,
    click,
    fake_loader,
    goto,
    node_skip_reason,
    shown_tokens,
    svg_images,
    texts,
    write_app_profile,
)

TIMEOUT = 240  # a partida do nó e a carga da máquina variam muito

OVERVIEW, ENROLL, VERIFY, LIFECYCLE, AUDIT, MEASURE = (
    "Visão geral", "1. Cadastro", "2. Verificação", "3. Revogação e reemissão", "4. Auditoria", "5. Medições",
)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory, smoke_cfg_path):
    """Perfil fabricado, ambiente da aplicação e limpeza do nó ao fim do módulo."""
    reason = node_skip_reason()
    if reason:
        pytest.skip(reason)
    import streamlit as st

    from irisauth.app import backend as app_backend
    from irisauth.app.options import ENV_CONFIG, ENV_NODE_PORT
    from irisauth.chain import node as chain_node
    from irisauth.config import load_config
    from irisauth.mvp import runtime

    config = load_config(write_app_profile(tmp_path_factory.mktemp("app_flow"), smoke_cfg_path))
    patch = pytest.MonkeyPatch()
    patch.setenv(ENV_CONFIG, str(config.config_path))
    patch.setenv(ENV_NODE_PORT, str(NODE_PORT))
    patch.setattr(app_backend, "_load_embedder", fake_loader)
    patch.setattr("irisauth.protection.biohash.generate_token", _next_token)
    try:
        yield config
    finally:
        runtime.stop_background_node(config, NODE_PORT)
        st.cache_resource.clear()
        patch.undo()
    assert not chain_node.port_in_use(chain_node.DEFAULT_HOST, NODE_PORT), "o nó continuou no ar depois dos testes"


_token_counter = itertools.count()


def _next_token() -> bytes:
    """Token determinístico (32 bytes) no lugar de ``generate_token`` durante este módulo."""
    return hashlib.sha256(f"token de teste da aplicação {next(_token_counter)}".encode()).digest()


@pytest.fixture(autouse=True)
def fixed_token_sequence():
    """Cada teste começa a sequência de tokens do zero (resultado independe da ordem dos testes)."""
    global _token_counter
    _token_counter = itertools.count()


def new_app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_SCRIPT), default_timeout=TIMEOUT).run()
    assert_no_exception(at)
    return at


def ensure_node(at):
    """Sobe o nó pelo botão da barra lateral, se ele ainda não estiver no ar."""
    if any(button.key == "sb_iniciar_no" for button in at.button):
        click(at, "sb_iniciar_no")
    assert any("Nó **no ar**" in text for text in texts(at.sidebar.markdown))
    return at


def sidebar_metric(at, label: str) -> str:
    return next(metric.value for metric in at.sidebar.metric if metric.label == label)


def page_metric(at, label: str) -> str:
    return next(metric.value for metric in at.main.metric if metric.label == label)


def backend_of(cfg):
    """A mesma instância de ``Backend`` que a aplicação usa (cache do Streamlit)."""
    from irisauth.app.ui import get_backend

    return get_backend(str(cfg.config_path), None, NODE_PORT, None, None)


# ---------------------------------------------------------------------------- sem o nó
def test_overview_without_node_shows_flow_warning_and_how_to_fix(cfg):
    at = new_app()
    assert texts(at.title) == ["Autenticação por íris: protótipo (MVP)"]
    # Aviso de dados sintéticos sempre visível, no topo e na barra lateral.
    assert any("SINTÉTICOS" in text and "NÃO são resultados experimentais" in text for text in texts(at.main.warning))
    assert any("SINTÉTICOS" in text for text in texts(at.sidebar.warning))
    # Fluxo da Figura 1: blocos fora da cadeia, na cadeia e as funções reais do contrato.
    (svg,) = svg_images(at)
    for piece in ("FORA DA CADEIA (off-chain)", "NA CADEIA (on-chain)", "Imagem de íris", "CNN (E1)", "BioHashing",
                  "Comparação", "Decisão", "Repositório", "registrar()", "revogar() / reemitir()",
                  "registrarVerificação()", "registerTemplate", "logVerification", ">hash<", ">evento<"):
        assert piece in svg, piece
    # Estado do sistema: modelo, EER de validação, limiar, nó fora do ar e como resolver.
    side = " ".join(texts(at.sidebar.markdown) + texts(at.sidebar.caption))
    assert "Fold **0** (1º de 5; semente do fold 11)" in side and "Nó **fora do ar**" in side and f":{NODE_PORT}" in side
    assert "bloco de teste deste fold" in side
    assert not any("divergente da partição" in text for text in texts(at.main.warning))  # o modelo confere
    # o "modelo" fabricado não traz EER; os rótulos dizem qual EER é qual (embedding x template protegido)
    assert sidebar_metric(at, "EER de validação sem proteção") == "n/d"
    assert any(metric.label == "EER de validação protegida" for metric in at.sidebar.metric)
    assert not any(metric.label == "EER de validação" for metric in at.sidebar.metric)
    pending = " ".join(texts(at.main.error))
    assert "Pendências antes da demonstração" in pending and "irisauth.mvp.cli" in pending and " up" in pending
    assert [tab.label for tab in at.tabs] == [OVERVIEW, ENROLL, VERIFY, LIFECYCLE, AUDIT, MEASURE]


def test_pages_explain_the_missing_node_instead_of_crashing(cfg):
    at = new_app()
    for page in (ENROLL, VERIFY, LIFECYCLE, AUDIT, MEASURE):
        goto(at, page)
    goto(at, ENROLL)
    click(at, "cad_enviar")  # tenta cadastrar sem nó: mensagem clara, nenhuma exceção
    assert any("Nenhum nó EVM respondendo" in text for text in texts(at.main.error))
    assert backend_of(cfg).stored_templates() == 0


# ---------------------------------------------------------------------------- fluxo completo
def test_main_flow_enroll_verify_revoke_reissue_audit(cfg):
    from irisauth.protection.settings import key_file_path

    backend = backend_of(cfg)
    at = ensure_node(new_app())
    assert sidebar_metric(at, "Usuários") == "0"
    assert any(text.startswith("0x") and len(text) == 42 for text in texts(at.sidebar.code))  # contrato
    assert any("Pronto para demonstrar" in text for text in texts(at.main.success))

    # ---- 1. cadastro (indivíduo de teste, pseudônimo sorteado, token na carteira da sessão)
    click(at, "vg_ir_cadastro")
    assert texts(at.subheader) == ["1. Cadastro"]
    assert at.selectbox(key="cad_particao").value == "test"
    subject = at.selectbox(key="cad_individuo").value
    captures = [item["name"] for item in backend.images("thousand", subject, at.selectbox(key="cad_olho").value)]
    enrolled_image = captures[2]  # não a primeira: assim as sugestões de captura das outras abas são conferidas
    at.selectbox(key="cad_imagem").select(enrolled_image).run()
    assert any(enrolled_image in caption for image in at.main.image for caption in image.captions)  # miniatura
    click(at, "cad_enviar")
    assert any("Usuário cadastrado" in text for text in texts(at.main.success))
    tokens = shown_tokens(at)
    assert len(tokens) == 1, "o token do cadastro deve aparecer exatamente uma vez"
    token_v1 = tokens[0]
    assert any("Guarde este token AGORA" in text for text in texts(at.main.warning))
    assert [button.key for button in at.download_button] == ["cad_baixar_token"]
    assert sidebar_metric(at, "Usuários") == "1"  # a barra lateral já reflete o cadastro
    assert page_metric(at, "Versão do template") == "1"
    gas_enroll = int(page_metric(at, "Gás consumido").replace(".", ""))
    assert 60_000 < gas_enroll < 120_000
    users = at.session_state["users"]
    (pid,) = users
    assert len(pid) == 32 and users[pid]["source"]["subject"] == subject
    stage_table = at.main.dataframe[0].value
    assert list(stage_table["Etapa"])[-1] == "Total (ponta a ponta)" and "Embedding (CNN)" in list(stage_table["Etapa"])

    at.run()  # qualquer nova execução: o token não é mais exibido
    assert shown_tokens(at) == [] and not at.download_button
    assert any("já foi exibido uma única vez" in text for text in texts(at.main.info))
    assert token_v1 not in repr(dict(at.session_state["cad_ultimo"]))

    # ---- 2. verificação genuína: outra captura do mesmo olho, token da carteira
    click(at, "cad_ir_verificacao")
    assert texts(at.subheader) == ["2. Verificação"]
    assert at.selectbox(key="ver_usuario").value == pid
    assert at.selectbox(key="ver_individuo").value == subject
    assert at.selectbox(key="ver_imagem").value == captures[0] != enrolled_image  # sugere uma captura diferente
    assert any("tentativa genuína" in text for text in texts(at.main.caption))
    click(at, "ver_enviar")
    assert any(text.startswith("VERIFICAÇÃO ACEITA") for text in texts(at.main.success))
    assert page_metric(at, "Estado na cadeia") == "ativo"
    assert any("similaridade" in svg and "limiar" in svg for svg in svg_images(at))  # barra escore x limiar
    score = float(page_metric(at, "Similaridade").replace(",", "."))
    threshold = float(page_metric(at, "Limiar de operação").replace(",", "."))
    assert score >= threshold
    assert sidebar_metric(at, "Verificações") == "1"

    # ---- token errado (digitado): rejeitada por comparação, nunca por erro
    at.selectbox(key="ver_token_origem").select("__colar__").run()
    at.text_input(key="ver_token_texto").set_value("ab" * 32).run()
    click(at, "ver_enviar")
    assert any(text.startswith("VERIFICAÇÃO REJEITADA") for text in texts(at.main.error))
    assert float(page_metric(at, "Similaridade").replace(",", ".")) < threshold
    assert at.text_input(key="ver_token_texto").value == ""  # como um campo de senha: esvaziado depois do uso
    assert "ab" * 32 not in repr(at.session_state.to_dict())
    at.text_input(key="ver_token_texto").set_value("xyz").run()  # token malformado: mensagem, botão desabilitado
    assert any("Token inválido" in text for text in texts(at.main.error))
    assert at.button(key="ver_enviar").disabled

    # ---- íris de outra pessoa com o token da vítima (token roubado): rejeitada
    at.selectbox(key="ver_token_origem").select(1).run()
    others = [s for s in backend.subjects("thousand", "test") if s != subject]
    at.selectbox(key="ver_individuo").select(others[0]).run()
    assert any("OUTRA íris" in text for text in texts(at.main.caption))
    click(at, "ver_enviar")
    assert any(text.startswith("VERIFICAÇÃO REJEITADA") for text in texts(at.main.error))
    assert float(page_metric(at, "Similaridade").replace(",", ".")) < threshold
    assert sidebar_metric(at, "Verificações") == "3"

    # ---- 3. revogação
    goto(at, LIFECYCLE)
    assert at.selectbox(key="rev_usuario").value == pid
    assert page_metric(at, "Estado na cadeia") == "ativo" and page_metric(at, "Tokens na carteira") == "v1"
    click(at, "rev_revogar")
    assert any("Template revogado (versão 1)" in text for text in texts(at.main.success))
    assert page_metric(at, "Estado na cadeia") == "revogado" and page_metric(at, "Template fora da cadeia") == "nenhum"
    assert at.button(key="rev_revogar").disabled
    assert backend.stored_templates() == 0

    # verificação depois de revogar: mesma íris, mesmo token -> rejeitada pelo contrato
    assert at.selectbox(key="rev_individuo").value == subject
    assert at.selectbox(key="rev_imagem").value == enrolled_image  # sugere a captura do cadastro para reemitir
    # as conferências têm seletor próprio, que sugere OUTRA captura do mesmo olho
    assert at.selectbox(key="rev_conf_individuo").value == subject
    assert at.selectbox(key="rev_conf_imagem").value == captures[0] != enrolled_image
    click(at, "rev_verificar")
    rejected = " ".join(texts(at.main.error))
    assert "VERIFICAÇÃO REJEITADA" in rejected and "revogado" in rejected

    # ---- reemissão com novo token
    click(at, "rev_reemitir")
    assert any("Template reemitido: versão 1 → 2" in text for text in texts(at.main.success))
    tokens = shown_tokens(at)
    assert len(tokens) == 1 and tokens[0] != token_v1
    token_v2 = tokens[0]
    assert page_metric(at, "Estado na cadeia") == "ativo" and page_metric(at, "Versão vigente") == "2"
    assert page_metric(at, "Tokens na carteira") == "v1, v2"

    # token novo aceita; token antigo e hash antigo deixam de funcionar. A conferência usa OUTRA captura
    # do mesmo olho, não a imagem que gerou o template v2 (a reemissão usou a captura do cadastro): comparar
    # a própria imagem do template inflaria o escore. A tela diz qual captura é usada e de onde veio o template.
    assert at.selectbox(key="rev_imagem").value == enrolled_image
    assert at.selectbox(key="rev_conf_imagem").value == captures[0] != enrolled_image
    used = " ".join(texts(at.main.caption))
    assert "Conferência com: **" in used and f"captura {captures[0]}**" in used
    assert f"Template vigente (versão 2) gerado a partir da imagem da reemissão ({subject}/" in used
    assert f"captura {enrolled_image})" in used
    assert at.selectbox(key="rev_token_origem").value == 2
    click(at, "rev_verificar")
    assert shown_tokens(at) == []  # o token novo também só apareceu uma vez
    assert any(text.startswith("VERIFICAÇÃO ACEITA") for text in texts(at.main.success))
    after_reissue = at.session_state["ops"][-1]
    assert after_reissue["operation"] == "verify" and after_reissue["version"] == 2
    assert f"captura {captures[0]}" in after_reissue["note"] and enrolled_image not in after_reissue["note"]
    at.selectbox(key="rev_token_origem").select(1).run()
    click(at, "rev_verificar")
    assert any(text.startswith("VERIFICAÇÃO REJEITADA") for text in texts(at.main.error))
    click(at, "rev_hash_enviar")
    assert any("O contrato REJEITOU o hash antigo" in text for text in texts(at.main.success))
    history = next(frame.value for frame in at.main.dataframe if "Apresentado" in frame.value.columns)
    assert list(history["Resultado"])[:3] == ["REJEITADA", "REJEITADA", "ACEITA"]

    # ---- 4. auditoria: a trilha vem do contrato, na ordem dos eventos
    goto(at, AUDIT)
    trail = next(frame.value for frame in at.main.dataframe if "Evento" in frame.value.columns)
    events = [name.split(" (")[1].rstrip(")") for name in trail["Evento"]]
    assert events == [
        "Registered", "VerificationLogged", "VerificationLogged", "VerificationLogged", "Revoked",
        "VerificationLogged", "Reissued", "VerificationLogged", "VerificationLogged", "VerificationLogged",
    ]
    accepted = [value for value in trail["Aceita pelo contrato"] if value]
    assert accepted == ["sim", "não", "não", "não", "sim", "não", "não"]
    assert set(trail["Usuário (hash)"]) == {backend.user_hash(pid)} and list(trail["Bloco"]) == sorted(trail["Bloco"])
    notes = " ".join(texts(at.main.markdown) + texts(at.main.caption))
    assert "Está na cadeia" in notes and "Não é armazenado em lugar nenhum" in notes and "o token do usuário" in notes
    at.selectbox(key="aud_usuario").select(pid).run()
    assert_no_exception(at)
    assert backend.user_hash(pid) in texts(at.main.code)
    assert any("estado **ativo**, versão **2**" in text for text in texts(at.main.markdown))
    at.selectbox(key="aud_usuario").select("__outro__").run()
    at.text_input(key="aud_usuario_texto").set_value("ninguem").run()
    assert any("não tem registro no contrato" in text for text in texts(at.main.warning))

    # ---- 5. medições da sessão
    goto(at, MEASURE)
    summary = next(frame.value for frame in at.main.dataframe if "Latência mediana (ms)" in frame.value.columns)
    counts = dict(zip(summary["Operação"], summary["n"]))
    assert counts == {"Cadastro": 1, "Verificação": 6, "Revogação": 1, "Reemissão": 1,
                      "Hash antigo direto ao contrato": 1}
    detail = next(frame.value for frame in at.main.dataframe if "Transação" in frame.value.columns)
    assert len(detail) == 10 and all(str(tx).startswith("0x") for tx in detail["Transação"])
    assert any("não substituir as medições do experimento E2" in text.replace("\n", " ")
               or "não para substituir as medições do experimento E2" in text for text in texts(at.main.caption))

    # ---- segredos: token só na carteira da sessão; nada de token/pseudônimo em disco
    state = dict(at.session_state.to_dict())
    wallet = state.pop("wallet")
    assert wallet == {pid: {1: token_v1, 2: token_v2}}
    leftovers = repr(state)
    assert token_v1 not in leftovers and token_v2 not in leftovers
    assert not any("embedding" in str(key).lower() for key in state)
    for path in (backend.store_path, key_file_path(cfg)):
        assert path.is_file() and str(path).startswith(str(cfg.config_path.parent))
    blob = backend.store_path.read_bytes()
    for secret in (token_v1, token_v2, pid):
        assert secret.encode() not in blob and (len(secret) != 64 or bytes.fromhex(secret) not in blob)
    csv = at.session_state["ops"]
    assert token_v1 not in repr(csv) and token_v2 not in repr(csv)


def test_lifecycle_check_capture_avoids_the_reissue_and_enrollment_captures(cfg):
    """Reemissão com outra captura: a conferência sugere uma terceira, nem a do cadastro nem a da reemissão."""
    backend = backend_of(cfg)
    at = ensure_node(new_app())
    goto(at, ENROLL)
    subject = at.selectbox(key="cad_individuo").value
    captures = [item["name"] for item in backend.images("thousand", subject, at.selectbox(key="cad_olho").value)]
    assert len(captures) >= 3
    at.selectbox(key="cad_imagem").select(captures[2]).run()
    click(at, "cad_enviar")
    (pid,) = at.session_state["users"]

    goto(at, LIFECYCLE)
    assert at.selectbox(key="rev_imagem").value == captures[2]  # reemissão: a captura do template vigente
    assert at.selectbox(key="rev_conf_imagem").value == captures[0]  # conferência: outra captura
    at.selectbox(key="rev_imagem").select(captures[0]).run()  # rotação com outra captura (template ativo)
    assert at.selectbox(key="rev_conf_imagem").value == captures[0]  # trocar a reemissão não mexe na conferência
    click(at, "rev_reemitir")
    assert any("Template reemitido: versão 1 → 2" in text for text in texts(at.main.success))
    assert at.selectbox(key="rev_conf_imagem").value == captures[1]  # nem a 0 (reemissão) nem a 2 (cadastro)
    used = " ".join(texts(at.main.caption))
    assert f"captura {captures[1]}**" in used and f"da reemissão ({subject}/" in used and f"captura {captures[0]})" in used
    assert any("tentativa genuína" in text for text in texts(at.main.caption))
    click(at, "rev_verificar")
    assert any(text.startswith("VERIFICAÇÃO ACEITA") for text in texts(at.main.success))
    note = at.session_state["ops"][-1]["note"]
    assert f"captura {captures[1]}" in note and captures[0] not in note and captures[2] not in note

    # escolher de propósito a imagem que gerou o template: a tela avisa que o escore sai inflado
    at.selectbox(key="rev_conf_imagem").select(captures[0]).run()
    assert any("mesma captura que gerou o template vigente" in text for text in texts(at.main.caption))
    assert pid in at.session_state["users"]


def test_upload_enroll_and_verify_in_memory_only(cfg, tmp_path):
    """Imagem enviada pelo navegador: cadastro e verificação sem gravar o arquivo em disco."""
    from irisauth.data import image_path, load_manifest

    manifest = load_manifest(cfg, "thousand")
    first = image_path(cfg, manifest["rel_path"].iloc[0]).read_bytes()
    second = image_path(cfg, manifest["rel_path"].iloc[-1]).read_bytes()

    at = ensure_node(new_app())
    goto(at, ENROLL)
    at.radio(key="cad_origem").set_value("Enviar arquivo").run()
    assert at.button(key="cad_enviar").disabled  # sem arquivo, não há o que cadastrar
    at.file_uploader(key="cad_arquivo").upload("olho.jpg", first, "image/jpeg").run()
    assert_no_exception(at)
    at.text_input(key="cad_pid").set_value("participante-demo-01").run()
    at.checkbox(key="cad_carteira").uncheck().run()  # sem carteira: o token precisa ser digitado depois
    click(at, "cad_enviar")
    assert any("Usuário cadastrado" in text for text in texts(at.main.success))
    (token,) = shown_tokens(at)
    assert at.session_state["wallet"] == {}
    assert "participante-demo-01" in texts(at.main.code)

    click(at, "cad_enviar")  # mesmo identificador de novo: recusado com orientação
    assert any("já está registrado" in text for text in texts(at.main.error))

    goto(at, VERIFY)
    at.radio(key="ver_origem").set_value("Enviar arquivo").run()
    at.file_uploader(key="ver_arquivo").upload("olho.jpg", first, "image/jpeg").run()
    at.text_input(key="ver_token_texto").set_value("0x" + token.upper()).run()
    click(at, "ver_enviar")
    assert any(text.startswith("VERIFICAÇÃO ACEITA") for text in texts(at.main.success))
    at.file_uploader(key="ver_arquivo").set_value(("outro.jpg", second, "image/jpeg")).run()
    at.text_input(key="ver_token_texto").set_value(token).run()
    click(at, "ver_enviar")
    assert any(text.startswith("VERIFICAÇÃO REJEITADA") for text in texts(at.main.error))
    # Sem carteira, o token digitado não fica em lugar nenhum do estado da sessão depois de usado.
    assert token not in repr(at.session_state.to_dict()) and at.session_state["wallet"] == {}
    at.file_uploader(key="ver_arquivo").set_value(("nota.jpg", b"isto nao e uma imagem", "image/jpeg")).run()
    assert any("não é uma imagem legível" in text for text in texts(at.main.error))
    assert at.button(key="ver_enviar").disabled


def test_personal_data_is_refused_as_identifier(cfg):
    at = ensure_node(new_app())
    goto(at, ENROLL)
    for value in ("fulano@exemplo.org", "123.456.789-09", "nome com espaco"):
        at.text_input(key="cad_pid").set_value(value).run()
        assert at.button(key="cad_enviar").disabled, value
        assert any("pseudônimo" in text for text in texts(at.main.error)), value


def test_audit_and_lifecycle_show_the_holder_and_a_revocation_by_the_holder(cfg):
    """Registro com titular (``holder``) e revogação enviada pelo próprio titular (``byHolder``).

    O cadastro com titular e a revogação pelo titular são feitos direto pelo cliente do contrato
    (a interface não tem esses botões); a aplicação só precisa MOSTRAR os campos novos dos eventos
    ``Registered`` e ``Revoked`` e do registro.
    """
    backend = backend_of(cfg)
    at = ensure_node(new_app())
    client = backend.client()
    holder = client.accounts[-1]
    pid = "titular-demo-01"
    uid = backend.user_hash(pid)
    client.register(uid, "0x" + "cd" * 32, holder=holder)

    goto(at, LIFECYCLE)
    at.text_input(key="rev_usuario_texto").set_value(pid).run()
    assert_no_exception(at)
    assert page_metric(at, "Estado na cadeia") == "ativo"
    captions = " ".join(texts(at.main.caption))
    assert "Titular do registro: 0x" in captions and "pode revogar o próprio registro" in captions

    tx = client.revoke(uid, sender=holder)  # o titular revoga o próprio registro
    assert [e["by_holder"] for e in tx.events if e["event"] == "Revoked"] == [True]
    at.run()
    assert_no_exception(at)
    assert page_metric(at, "Estado na cadeia") == "revogado"
    assert any("Última revogação enviada pelo titular" in text for text in texts(at.main.caption))
    assert any("revogação(ões) pelo titular" in text for text in texts(at.sidebar.caption))

    goto(at, AUDIT)
    at.selectbox(key="aud_usuario").select("__outro__").run()
    at.text_input(key="aud_usuario_texto").set_value(pid).run()
    assert_no_exception(at)
    trail = next(frame.value for frame in at.main.dataframe if "Evento" in frame.value.columns)
    rows = {name.split(" (")[1].rstrip(")"): row for name, row in zip(trail["Evento"], trail.to_dict("records"))}
    assert set(rows) == {"Registered", "Revoked"}
    assert rows["Registered"]["Titular"].lower() == holder.lower() and rows["Registered"]["Revogação"] == ""
    assert rows["Revoked"]["Revogação"] == "pelo titular" and rows["Revoked"]["Titular"] == ""
    assert any("estado **revogado** (pelo titular)" in text and "Titular do registro" in text
               for text in texts(at.main.markdown))
    # Um usuário sem titular continua aparecendo como antes (endereço zero = sem titular).
    at.selectbox(key="aud_usuario").select("__todos__").run()
    trail = next(frame.value for frame in at.main.dataframe if "Evento" in frame.value.columns)
    registered = trail[trail["Evento"] == "Cadastro (Registered)"]
    assert (registered["Titular"] == "").sum() == len(registered) - 1


def test_restarting_the_chain_empties_registry_and_orphan_templates(cfg):
    backend = backend_of(cfg)
    at = ensure_node(new_app())
    assert int(sidebar_metric(at, "Usuários")) >= 2 and backend.stored_templates() >= 2
    assert at.button(key="sb_reiniciar").disabled  # exige confirmação explícita
    at.checkbox(key="sb_confirmar_reinicio_0").check().run()
    click(at, "sb_reiniciar")
    assert sidebar_metric(at, "Usuários") == "0" and sidebar_metric(at, "Verificações") == "0"
    assert backend.stored_templates() == 0  # templates sem registro na nova cadeia foram apagados
    assert any("de uma cadeia anterior" in text for text in texts(at.sidebar.caption))
    assert not at.checkbox(key="sb_confirmar_reinicio_1").value
    goto(at, AUDIT)
    assert any("Nenhum evento para este filtro" in text for text in texts(at.main.info))
