"""Testes das partes da aplicação que não dependem de nó, de servidor nem do TensorFlow.

Cobrem opções de partida, formatação, diagramas, descoberta de resultados, estado da
sessão (carteira e medições), entradas da interface, lançador, preparação dos
pré-requisitos e a camada de apoio (``Backend``) com o nó fora do ar.
"""
from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

from test_app_support import NODE_PORT, REPO_ROOT, write_app_profile


@pytest.fixture(scope="module")
def cfg(tmp_path_factory, smoke_cfg_path):
    """Perfil fabricado (modelo e embeddings de mentira), sem nó."""
    from irisauth.config import load_config

    return load_config(write_app_profile(tmp_path_factory.mktemp("app_units"), smoke_cfg_path))


@pytest.fixture()
def backend(cfg):
    from irisauth.app.backend import Backend
    from irisauth.app.options import AppOptions

    instance = Backend(AppOptions(cfg.config_path, node_port=NODE_PORT))
    yield instance
    instance.close()


# ---------------------------------------------------------------------------- pacote
def test_importing_the_package_is_light():
    """``import irisauth.app`` (e os módulos sem interface) não carrega Streamlit, web3 nem TensorFlow."""
    code = (
        "import sys, irisauth.app, irisauth.app.options, irisauth.app.settings, irisauth.app.formatting, "
        "irisauth.app.diagram, irisauth.app.results, irisauth.app.session, irisauth.app.backend, "
        "irisauth.app.actions, irisauth.app.launcher, irisauth.app.bootstrap; "
        "print([m for m in ('streamlit', 'web3', 'tensorflow', 'keras') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


# ---------------------------------------------------------------------------- opções
def test_options_come_from_script_arguments_only_under_streamlit(tmp_path):
    from irisauth.app.options import ENV_CONFIG, ENV_FOLD, ENV_OLD_SEED, MAIN_SCRIPT, OptionsError, resolve_options

    config = tmp_path / "perfil.yaml"
    config.write_text("profile: x\n", encoding="utf-8")
    other = tmp_path / "outro.yaml"
    other.write_text("profile: y\n", encoding="utf-8")

    # Iniciado pelo ``streamlit run main.py -- ...``: os argumentos valem e vencem o ambiente.
    options = resolve_options(
        [str(MAIN_SCRIPT), "--config", str(config), "--fold", "1", "--node-port", "8547", "--device", "cpu"],
        {ENV_CONFIG: str(other), ENV_FOLD: "0"},
    )
    assert options.config_path == config.resolve() and options.fold == 1
    assert options.node_port == 8547 and options.device == "cpu" and options.operating_point is None
    assert options.to_script_args() == ["--config", str(config.resolve()), "--fold", "1", "--node-port", "8547",
                                        "--device", "cpu"]
    assert options.to_env()[ENV_CONFIG] == str(config.resolve()) and options.to_env()[ENV_FOLD] == "1"

    # Sob o pytest (ou qualquer outro programa) o argv é ignorado: só o ambiente conta.
    options = resolve_options(["pytest", "--config", str(config), "--co"], {ENV_CONFIG: str(other), ENV_FOLD: "0"})
    assert options.config_path == other.resolve() and options.fold == 0
    assert resolve_options(["pytest"], {ENV_CONFIG: str(config)}).fold is None  # padrão: app.fold

    # Esquema antigo (repetição por semente): recusado com orientação, nunca ignorado em silêncio.
    with pytest.raises(OptionsError, match="esquema antigo.*--fold"):
        resolve_options([str(MAIN_SCRIPT), "--config", str(config), "--seed", "11"], {})
    with pytest.raises(OptionsError, match=f"{ENV_OLD_SEED} é do esquema antigo"):
        resolve_options(["pytest"], {ENV_CONFIG: str(config), ENV_OLD_SEED: "11"})
    with pytest.raises(OptionsError, match="fold inválido"):
        resolve_options(["pytest"], {ENV_CONFIG: str(config), ENV_FOLD: "-1"})

    with pytest.raises(OptionsError, match="Nenhum perfil informado"):
        resolve_options(["pytest"], {})
    with pytest.raises(OptionsError, match="não encontrado"):
        resolve_options(["pytest"], {ENV_CONFIG: str(tmp_path / "nao_existe.yaml")})
    with pytest.raises(OptionsError, match="número inteiro"):
        resolve_options(["pytest"], {ENV_CONFIG: str(config), ENV_FOLD: "zero"})
    with pytest.raises(OptionsError, match="dispositivo inválido"):
        resolve_options(["pytest"], {ENV_CONFIG: str(config), "IRISAUTH_APP_DEVICE": "tpu"})
    with pytest.raises(OptionsError, match="porta do nó inválida"):
        resolve_options(["pytest"], {ENV_CONFIG: str(config), "IRISAUTH_APP_NODE_PORT": "99999"})


def test_app_settings_defaults_and_overrides(cfg):
    from irisauth.app.settings import DEFAULTS, app_dir, app_fold, app_settings, app_store_path
    from irisauth.config import load_config

    settings = app_settings(cfg)
    assert settings["node_port"] == 8547 and settings["port"] == 8501 and settings["host"] == "127.0.0.1"
    assert settings["fold"] == 0 and settings["device"] is None and settings["wallet_default"] is True
    assert "seed" not in settings and app_fold(cfg) == 0 and app_fold(cfg, 1) == 1
    assert set(DEFAULTS) <= set(settings)
    assert app_store_path(cfg) == Path(cfg.paths.artifacts) / "app" / "template_store.sqlite"
    assert app_dir(cfg) == Path(cfg.paths.artifacts) / "app"
    # O repositório da aplicação é separado do repositório do experimento E2.
    from irisauth.protection.settings import store_path

    assert app_store_path(cfg) != store_path(cfg)
    changed = load_config(cfg.config_path, overrides={"app": {"port": 8600, "fold": 1, "store": "/tmp/x.sqlite",
                                                              "max_upload_mb": None}})
    settings = app_settings(changed)
    assert settings["port"] == 8600 and settings["fold"] == 1 and settings["max_upload_mb"] == 10
    assert app_store_path(changed) == Path("/tmp/x.sqlite") and app_fold(changed) == 1
    # O fold é o ÍNDICE (0 a n_folds - 1), nunca a semente do fold.
    for wrong in (11, 5, -1):
        with pytest.raises(ValueError, match="fold"):
            app_fold(cfg, wrong)
    # A chave do esquema antigo é recusada com orientação.
    old = load_config(cfg.config_path, overrides={"app": {"seed": 11}})
    with pytest.raises(ValueError, match="app.seed é do esquema antigo.*app.fold"):
        app_settings(old)
    # Os perfis do repositório trazem a seção completa, com o fold 0 por padrão.
    for name in ("smoke", "full"):
        section = load_config(REPO_ROOT / "configs" / f"{name}.yaml").app
        assert section.node_port == 8547 and section.port == 8501 and section.host == "127.0.0.1"
        assert section.fold == 0 and "seed" not in section


# ---------------------------------------------------------------------------- formatação
def test_formatting_uses_brazilian_conventions():
    from irisauth.app import formatting as fmt

    assert fmt.fmt_number(1234.5678, 2) == "1.234,57" and fmt.fmt_number(None) == "n/d"
    assert fmt.fmt_number(float("nan")) == "n/d" and fmt.fmt_number("abc") == "abc"
    assert fmt.fmt_ms(12.345) == "12,3 ms" and fmt.fmt_ms(None) == "n/d"
    assert fmt.fmt_int(94120) == "94.120" and fmt.fmt_int(None) == "n/d"
    assert fmt.fmt_pct(0.025) == "2,50%" and fmt.fmt_pct(None) == "n/d"
    assert fmt.fmt_score(0.8125) == "0,8125"
    assert fmt.short_hex("0x" + "ab" * 32) == "0xabababab…ababab" and fmt.short_hex("0x12") == "0x12"
    assert fmt.status_pt("Active") == "ativo" and fmt.status_pt("Revoked") == "revogado"
    assert fmt.status_pt("None") == "sem registro"
    assert fmt.point_label("fmr_0.001") == "FMR = 0,1% na validação" and fmt.point_label("fmr_0.05").startswith("FMR = 5%")
    assert fmt.point_label("eer").startswith("EER") and fmt.point_label("outro") == "outro"
    assert fmt.yes_no(True) == "sim" and fmt.yes_no(False) == "não" and fmt.yes_no(None) == "n/d"
    # Titular do registro (contrato com holder): endereço zero ou ausente = sem titular.
    assert fmt.holder_address(None) is None and fmt.holder_address("0x" + "0" * 40) is None
    assert fmt.holder_address("0x" + "Ab" * 20) == "0x" + "Ab" * 20
    assert fmt.revoked_by_text(True) == "pelo titular" and fmt.revoked_by_text(None) == "não informado"
    assert fmt.revoked_by_text(False) == "pela operadora/proprietária"
    assert fmt.fmt_timestamp(0) == "n/d" and fmt.fmt_timestamp("x") == "n/d"
    assert len(fmt.fmt_timestamp(1_794_000_000)) == len("11/11/2026 14:02:07")
    # Toda operação do serviço tem rótulo e função do contrato; toda etapa tem cor.
    assert set(fmt.OPERATION_PT) == set(fmt.CONTRACT_FUNCTION)
    assert list(fmt.STAGE_LABELS.values()) == list(fmt.STAGE_COLORS)
    from irisauth.mvp.service import REASONS, STAGES

    assert set(REASONS) <= set(fmt.REASON_HINTS) and set(REASONS) <= set(fmt.REASON_SHORT)
    assert {f"{stage}_ms" for stage in STAGES} <= set(fmt.STAGE_LABELS)


# ---------------------------------------------------------------------------- diagramas
def _svg_texts(svg: str) -> list[str]:
    root = ET.fromstring(svg)
    return [node.text or "" for node in root.iter("{http://www.w3.org/2000/svg}text")]


def test_flow_diagram_matches_figure_1_of_the_plan():
    from irisauth.app.diagram import FLOW_ALT, FLOW_CAPTION, flow_svg

    svg = flow_svg()
    texts = _svg_texts(svg)  # também garante que o SVG é XML bem formado
    for label in (
        "FORA DA CADEIA (off-chain)", "Imagem de íris", "NIR, sem", "segmentação", "CNN (E1)", "embedding via",
        "cabeça ArcFace", "BioHashing", "token do usuário →", "template cancelável", "Comparação", "distância de",
        "Hamming", "Decisão", "aceita /", "rejeita", "Repositório", "cifrado", "hash", "evento",
        "registrar()", "hash do template,", "ID do usuário, status ativo", "revogar() / reemitir()",
        "troca de token →", "novo template", "registrarVerificação()", "evento de autenticação",
        "(trilha de auditoria)",
    ):
        assert label in texts, label
    assert any(text.startswith("NA CADEIA (on-chain)") and "contrato inteligente em rede EVM local" in text
               for text in texts)
    # Nomes reais das funções do contrato sob cada operação da cadeia.
    assert {"registerTemplate", "revokeTemplate / reissueTemplate", "logVerification"} <= set(texts)
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    assert len(root.findall(f"{ns}rect")) == 2 + 6 + 3  # dois painéis, seis blocos fora e três na cadeia
    dashed = [p for p in root.findall(f"{ns}path") if p.get("stroke-dasharray")]
    assert len(dashed) == 2  # as duas ligações fora da cadeia -> cadeia (hash e evento)
    assert root.get("width") == "1750" and root.get("height") == "822"
    assert "Figura 1" in FLOW_CAPTION and "Fora da cadeia" in FLOW_ALT


def test_score_bar_marks_threshold_and_decision():
    from irisauth.app.diagram import score_svg

    accepted = score_svg(0.8359, 0.7969, True)
    rejected = score_svg(0.5, 0.7969, False)
    missing = score_svg(None, 0.7969, False)
    for svg in (accepted, rejected, missing):
        ET.fromstring(svg)
    assert "similaridade 0,8359" in accepted and "limiar 0,7969" in accepted and "#1b7f5a" in accepted
    assert "similaridade 0,5000" in rejected and "#b3261e" in rejected and "#1b7f5a" not in rejected
    assert "comparação não realizada" in missing and "similaridade 0" not in missing
    # Limiar acima de 1 (nenhum ponto atinge o alvo) e escores fora da faixa não quebram o desenho.
    ET.fromstring(score_svg(1.2, 1.0000001, False))
    ET.fromstring(score_svg(-0.1, 0.0, True))


# ---------------------------------------------------------------------------- resultados dos experimentos
def test_discover_results_lists_tables_figures_and_report(tmp_path):
    from irisauth.app.results import discover_results, humanize

    assert discover_results(tmp_path / "nao_existe") == []
    (tmp_path / "e1" / "tabelas").mkdir(parents=True)
    (tmp_path / "e1" / "figuras").mkdir()
    (tmp_path / "e1" / "tabelas" / "tab_e1_nao_inferioridade.md").write_text("**t**", encoding="utf-8")
    (tmp_path / "e1" / "tabelas" / "tab_e1_desempenho.tex").write_text("x", encoding="utf-8")  # ignorado
    (tmp_path / "e1" / "figuras" / "fig_e1_det_thousand_fold0.png").write_bytes(b"png")
    (tmp_path / "e1" / "figuras" / "fig_e1_det_thousand_fold0.pdf").write_bytes(b"pdf")  # ignorado
    (tmp_path / "e1" / "e1_relatorio.md").write_text("# r", encoding="utf-8")
    (tmp_path / "e2").mkdir()  # vazio: omitido
    (tmp_path / "e3" / "fig").mkdir(parents=True)
    (tmp_path / "e3" / "e3_tabelas.md").write_text("t", encoding="utf-8")
    (tmp_path / "e3" / "fig" / "e3_det.png").write_bytes(b"png")

    found = discover_results(tmp_path)
    assert [item.key for item in found] == ["e1", "e3"]
    e1, e3 = found
    assert [t.label for t in e1.tables] == ["Não inferioridade"]
    assert [f.label for f in e1.figures] == ["DET thousand (fold 1)"]  # índice 0 no arquivo, fold 1 no texto
    assert e1.report == tmp_path / "e1" / "e1_relatorio.md" and e1.updated_at
    assert [t.path.name for t in e3.tables] == ["e3_tabelas.md"] and e3.report is None
    assert [f.path.name for f in e3.figures] == ["e3_det.png"]
    assert humanize("latencia_transacoes") == "Latência transações" and humanize("gas") == "Gás"
    assert humanize("fig_e2_escores_stolen_fold4") == "Escores stolen (fold 5)"


def test_discover_results_reads_the_smoke_results_of_the_repo_if_present():
    """Os resultados de fumaça já gerados (se existirem) são encontrados sem alterar nenhum arquivo."""
    from irisauth.app.results import discover_results

    root = REPO_ROOT / "results" / "smoke"
    if not (root / "e2" / "tabelas").is_dir():
        pytest.skip("results/smoke/e2 ainda não foi gerado")
    before = sorted((p, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file())
    found = {item.key: item for item in discover_results(root)}
    assert "e2" in found and found["e2"].tables and found["e2"].figures
    assert all(t.path.suffix == ".md" for t in found["e2"].tables)
    assert all(f.path.suffix == ".png" for f in found["e2"].figures)
    assert before == sorted((p, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file())


# ---------------------------------------------------------------------------- estado da sessão
def test_session_wallet_users_and_measurements_never_keep_secrets():
    from irisauth.app import session

    state: dict = {}
    session.init_state(state)
    token_1, token_2 = bytes(range(32)), bytes(range(32, 64))
    session.remember_user(state, "ana", "0x" + "11" * 32, source={"dataset": "thousand", "subject": "001", "eye": "L",
                                                                 "image_id": "thousand/001/L/a"}, version=1)
    session.remember_user(state, "bia", "0x" + "22" * 32, version=1)
    assert session.session_users(state) == ["bia", "ana"]
    session.remember_user(state, "ana", "0x" + "11" * 32, version=2)  # atualiza e volta ao topo, mantendo a origem
    assert session.session_users(state) == ["ana", "bia"]
    assert session.user_info(state, "ana")["source"]["subject"] == "001" and session.user_info(state, "ana")["version"] == 2
    assert session.user_info(state, "zeca") is None

    session.wallet_put(state, "ana", 1, token_1)
    session.wallet_put(state, "ana", 2, token_2)
    assert session.wallet_versions(state, "ana") == [2, 1] and session.wallet_versions(state, "bia") == []
    assert session.wallet_token(state, "ana", 1) == token_1 and session.wallet_token(state, "ana", 3) is None
    with pytest.raises(ValueError, match="32 bytes"):
        session.wallet_put(state, "ana", 3, b"curto")

    # Mesmo que um resultado traga campos sensíveis, o registro só guarda a lista fechada de campos.
    leaky = {
        "user_id_hash": "0x" + "11" * 32, "version": 1, "template_hash": "0x" + "aa" * 32,
        "token": token_1.hex(), "embedding": [0.1, 0.2], "template": "ff" * 16, "salt": "ee" * 32,
        "timings": {"total_ms": 80.0, "embedding_ms": 20.0, "chain_tx_ms": 10.0},
        "chain": {"gas_used": 94120, "tx_hash": "0x" + "bb" * 32, "block_number": 3, "latency_ms": 9.0},
    }
    row = session.record_operation(state, "enroll", "ana", leaky, note="Thousand 001/L")
    assert row["n"] == 1 and row["outcome"] == "registrado (versão 1)" and row["function"] == "registerTemplate"
    assert row["gas_used"] == 94120 and row["total_ms"] == 80.0 and row["embedding_ms"] == 20.0
    dumped = json.dumps(session.operations(state), default=str)
    for secret in (token_1.hex(), "ff" * 16, "ee" * 32, "0.1, 0.2"):
        assert secret not in dumped
    assert not {"token", "embedding", "template", "salt"} & set(row)

    verify = {"user_id_hash": "0x" + "11" * 32, "accepted": False, "matched": False, "score": 0.51,
              "threshold": 0.79, "reason": "biometric_mismatch", "version": 1,
              "timings": {"total_ms": 60.0}, "chain": {"gas_used": 30829, "tx_hash": "0x1", "block_number": 4}}
    session.record_operation(state, "verify", "ana", verify, note="token digitado")
    session.record_operation(state, "verify", "ana", dict(verify, accepted=True, timings={"total_ms": 40.0}))
    frame = session.operations_frame(state)
    assert list(frame["Operação"]) == ["Cadastro", "Verificação", "Verificação"]
    assert list(frame["Resultado"]) == ["registrado (versão 1)", "REJEITADA", "ACEITA"]
    assert "Transação" in frame.columns and not any("token" in str(c).lower() for c in frame.columns)
    summary = session.operations_summary(state).set_index("Operação")
    assert summary.loc["Verificação", "n"] == 2 and summary.loc["Verificação", "Latência mediana (ms)"] == 50.0
    assert summary.loc["Cadastro", "Gás mediano"] == 94120
    stages = session.stage_means(state)
    assert list(stages.index) == ["Cadastro", "Verificação"] and stages.loc["Cadastro", "Embedding (CNN)"] == 20.0

    assert session.wallet_clear(state, "ana") == 2 and session.wallet_versions(state, "ana") == []
    session.wallet_put(state, "bia", 1, token_1)
    assert session.wallet_clear(state) == 1 and state[session.WALLET] == {}
    session.clear_operations(state)
    assert session.operations(state) == [] and session.operations_frame(state).empty
    assert session.operations_summary(state).empty and session.stage_means(state).empty


# ---------------------------------------------------------------------------- entradas da interface
def test_token_parsing_accepts_only_32_bytes_in_hex():
    from irisauth.app.actions import parse_token

    token = bytes(range(32))
    for text in (token.hex(), "0x" + token.hex(), "  0X" + token.hex().upper() + " \n", token.hex()[:32] + " " + token.hex()[32:]):
        assert parse_token(text) == token
    for bad, message in (("", "Informe o token"), ("abcd", "64 dígitos"), ("zz" * 32, "hexadecimais"), (None, "Informe")):
        with pytest.raises(ValueError, match=message):
            parse_token(bad)


def test_uploaded_images_are_decoded_in_memory_as_grayscale():
    import cv2

    from irisauth.app.actions import decode_upload

    rng = np.random.default_rng(3)
    color = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    ok, png = cv2.imencode(".png", color)
    assert ok
    image = decode_upload(png.tobytes())
    assert image.shape == (120, 160) and image.dtype == np.uint8 and image.flags["C_CONTIGUOUS"]
    for bad, message in ((b"", "vazio"), (b"nao sou uma imagem", "não é uma imagem legível")):
        with pytest.raises(ValueError, match=message):
            decode_upload(bad)
    ok, tiny = cv2.imencode(".png", color[:16, :16])
    with pytest.raises(ValueError, match="pequena demais"):
        decode_upload(tiny.tobytes())


def test_identifiers_that_look_like_personal_data_are_refused():
    from irisauth.app.views.enroll import pseudonym_problem

    for good in ("", "   ", "participante-demo-01", "a3f9c0b7e2d14455aa10", "usuario_23"):
        assert pseudonym_problem(good) is None, good
    for bad in ("fulano@exemplo.org", "123.456.789-09", "12345678909", "nome com espaco", "x" * 65):
        assert pseudonym_problem(bad), bad


def test_audit_table_has_only_public_chain_fields():
    from irisauth.app.views.audit import events_frame

    uid = "0x" + "11" * 32
    zero = "0x" + "0" * 40
    events = [
        {"event": "Registered", "block_number": 2, "log_index": 0, "tx_hash": "0xa", "user_id": uid,
         "template_hash": "0x" + "aa" * 32, "version": 1, "operator": "0xOp", "timestamp": 1_794_000_000,
         "holder": zero},
        {"event": "VerificationLogged", "block_number": 3, "log_index": 0, "tx_hash": "0xb", "user_id": uid,
         "template_hash": "0x" + "aa" * 32, "matched": True, "accepted": True, "status": "Active", "status_code": 1,
         "version": 1, "operator": "0xOp", "timestamp": 1_794_000_001},
        {"event": "Revoked", "block_number": 4, "log_index": 0, "tx_hash": "0xc", "user_id": uid,
         "template_hash": "0x" + "aa" * 32, "version": 1, "operator": "0xOp", "timestamp": 1_794_000_002,
         "by_holder": False},
        {"event": "Reissued", "block_number": 5, "log_index": 0, "tx_hash": "0xd", "user_id": uid,
         "old_template_hash": "0x" + "aa" * 32, "new_template_hash": "0x" + "bb" * 32, "version": 2,
         "operator": "0xOp", "timestamp": 1_794_000_003},
        {"event": "OperatorSet", "block_number": 1, "log_index": 0, "tx_hash": "0xe", "operator": "0xOp",
         "authorized": True},
    ]
    frame = events_frame(events, {uid: "ana"})
    assert list(frame["Evento"]) == ["Cadastro (Registered)", "Verificação (VerificationLogged)", "Revogação (Revoked)",
                                     "Reemissão (Reissued)", "Operadora autorizada (OperatorSet)"]
    assert list(frame["Estado"]) == ["ativo", "ativo", "revogado", "ativo", ""]
    assert list(frame["Aceita pelo contrato"]) == ["", "sim", "", "", ""]
    assert frame.loc[3, "Hash do template"] == "0x" + "bb" * 32 and frame.loc[3, "Hash anterior"] == "0x" + "aa" * 32
    assert list(frame["Usuário desta sessão"]) == ["ana", "ana", "ana", "ana", ""]
    assert "Usuário desta sessão" not in events_frame(events).columns
    # Contrato com titular: endereço zero = sem titular; byHolder diz quem revogou.
    assert list(frame["Titular"]) == ["", "", "", "", ""]
    assert list(frame["Revogação"]) == ["", "", "pela operadora/proprietária", "", ""]
    holder = "0x" + "Ab" * 20
    with_holder = [dict(events[0], holder=holder), dict(events[2], by_holder=True)]
    shown = events_frame(with_holder)
    assert list(shown["Titular"]) == [holder, ""] and list(shown["Revogação"]) == ["", "pelo titular"]
    # Eventos de um cliente anterior (sem holder nem by_holder) continuam legíveis.
    old = [{k: v for k, v in event.items() if k not in ("holder", "by_holder")} for event in events]
    shown = events_frame(old)
    assert list(shown["Titular"]) == [""] * 5 and list(shown["Revogação"]) == [""] * 5
    forbidden = ("token", "embedding", "escore", "similaridade", "limiar", "salt", "pseudônimo")
    assert not any(word in column.lower() for column in frame.columns for word in forbidden)
    assert events_frame([]).empty


# ---------------------------------------------------------------------------- lançador
def test_streamlit_command_is_local_headless_and_without_telemetry(cfg):
    from irisauth.app.launcher import HEALTH_PATH, health_url, streamlit_command
    from irisauth.app.options import MAIN_SCRIPT, AppOptions

    options = AppOptions(cfg.config_path, fold=1, node_port=8547)
    command = streamlit_command(options, "127.0.0.1", 8501, headless=True, max_upload_mb=10,
                                extra=["server.scriptHealthCheckEnabled=true"])
    assert command[:5] == [sys.executable, "-m", "streamlit", "run", str(MAIN_SCRIPT)] and MAIN_SCRIPT.is_file()
    flags = dict(zip(command[5:command.index("--")][0::2], command[5:command.index("--")][1::2]))
    assert flags["--server.address"] == "127.0.0.1" and flags["--server.port"] == "8501"
    assert flags["--server.headless"] == "true" and flags["--browser.gatherUsageStats"] == "false"
    assert flags["--server.showEmailPrompt"] == "false" and flags["--server.maxUploadSize"] == "10"
    assert flags["--theme.base"] == "light" and flags["--server.scriptHealthCheckEnabled"] == "true"
    assert command[command.index("--") + 1:] == ["--config", str(cfg.config_path), "--fold", "1", "--node-port", "8547"]
    visible = streamlit_command(options, "127.0.0.1", 8501, headless=False)
    assert visible[visible.index("--server.headless") + 1] == "false"
    with pytest.raises(ValueError, match="CHAVE=VALOR"):
        streamlit_command(options, "127.0.0.1", 8501, headless=True, extra=["sem-valor"])
    assert health_url("127.0.0.1", 8501) == "http://127.0.0.1:8501" + HEALTH_PATH
    assert health_url("::1", 8501) == "http://[::1]:8501" + HEALTH_PATH
    # O tema do arquivo .streamlit/config.toml é o mesmo passado pelo lançador.
    import tomllib

    path = REPO_ROOT / ".streamlit" / "config.toml"
    if path.is_file():
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        assert config["server"]["address"] == "127.0.0.1" and config["browser"]["gatherUsageStats"] is False
        for key, value in config["theme"].items():
            assert flags[f"--theme.{key}"] == value, key


def test_launcher_refuses_remote_hosts_and_reports_missing_prerequisites(cfg, capsys):
    from irisauth.app import launcher
    from irisauth.chain import node as chain_node

    assert launcher.main(["--config", str(cfg.config_path), "--host", "0.0.0.0", "--headless"]) == 1
    assert "não é local" in capsys.readouterr().err
    assert launcher.main(["--config", str(cfg.config_path.with_name("nao_existe.yaml"))]) == 1
    assert "não encontrado" in capsys.readouterr().err
    assert launcher.main(["--config", str(cfg.config_path), "--seed", "11", "--check"]) == 1
    assert "esquema antigo" in capsys.readouterr().err
    assert launcher.main(["--config", str(cfg.config_path), "--fold", "11", "--check"]) == 1  # a semente, não o fold
    assert "não a semente do fold" in capsys.readouterr().err

    if chain_node.port_in_use(chain_node.DEFAULT_HOST, NODE_PORT):
        pytest.skip(f"porta {NODE_PORT} ocupada: o nó precisa estar fora do ar para este trecho")
    assert launcher.main(["--config", str(cfg.config_path), "--check"]) == 1  # falta o nó
    out = capsys.readouterr().out
    assert "[ok] Dados preparados" in out and "[ok] Modelo treinado do fold 0 (1º de 5)" in out
    assert "(fold 0 (1º de 5), semente do fold 11)" in out and "[AVISO]" not in out
    assert "[ok] Limiar protegido calibrado na validação" in out
    assert f"[FALTA] Nó EVM local em http://127.0.0.1:{NODE_PORT}" in out and "irisauth.mvp.cli" in out
    assert "[FALTA] Contrato IrisRegistry implantado" in out


# ---------------------------------------------------------------------------- pré-requisitos (bootstrap)
def _profile_copy(cfg, base_dir: Path, paths: dict | None = None, **changes) -> Path:
    """Cópia do perfil fabricado com artefatos próprios (para poder apagar arquivos)."""
    import shutil

    shutil.copytree(cfg.paths.artifacts, base_dir / "artifacts")
    profile = yaml.safe_load(Path(cfg.config_path).read_text(encoding="utf-8"))
    profile["paths"] = dict(profile["paths"], artifacts=str(base_dir / "artifacts"), results=str(base_dir / "results"))
    profile["paths"].update(paths or {})
    profile.update(changes)
    path = base_dir / "perfil.yaml"
    path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    return path


def test_bootstrap_reuses_what_exists_and_regenerates_what_is_missing(cfg, tmp_path, monkeypatch):
    from irisauth.app import bootstrap
    from irisauth.config import load_config
    from irisauth.data import e1_dir, embeddings_path
    from irisauth.mvp.thresholds import thresholds_path

    monkeypatch.setattr(bootstrap, "_ensure_toolchain", lambda cfg: "Hardhat instalado e contrato compilado")
    config = load_config(_profile_copy(cfg, tmp_path))
    calls: list[list[str]] = []

    # 1) Tudo presente: nenhum subprocesso; só a calibração (que não usa o TensorFlow). Padrão: fold 0.
    steps = dict(bootstrap.ensure_ready(config, run=lambda arguments: calls.append(list(arguments))))
    assert calls == [] and steps["Dados"] == "dados já preparados" and steps["Modelo"].startswith("modelo já treinado")
    assert thresholds_path(e1_dir(config, 0)).is_file()

    # 2) Modelo do fold 1 ausente em perfil de fumaça: treina e refaz os embeddings.
    model_dir = e1_dir(config, 1)
    source = np.load(embeddings_path(config, 0, "thousand"), allow_pickle=False)
    (model_dir / "model.keras").unlink()
    (model_dir / "model_meta.json").unlink()
    fake_run = _fake_training(config, 1, source, calls)

    steps = dict(bootstrap.ensure_ready(config, fold=1, device="cpu", run=fake_run))
    assert [call[0] for call in calls] == ["irisauth.models.train", "irisauth.models.embed"]
    assert calls[0][1:] == ["--config", str(config.config_path), "--fold", "1", "--device", "cpu"]
    assert calls[1][-2:] == ["--device", "cpu"] and "--dataset" in calls[1] and "thousand" in calls[1]
    assert calls[1][calls[1].index("--fold") + 1] == "1"
    assert steps["Modelo"] == "modelo treinado agora" and "embeddings do Thousand extraídos" in steps["Limiar"]
    assert thresholds_path(model_dir).is_file()

    # 3) Modelo de fumaça que não confere com a partição atual: treinado de novo com --force.
    calls.clear()
    meta = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
    meta["fingerprint_payload"]["fold_seed"] = 999
    (model_dir / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    steps = dict(bootstrap.ensure_ready(config, fold=1, run=fake_run))
    assert calls[0] == ["irisauth.models.train", "--config", str(config.config_path), "--fold", "1", "--force"]
    assert "não conferia com a partição" in steps["Modelo"]

    # O fold é o índice (0 a n_folds - 1), nunca a semente do fold.
    with pytest.raises(ValueError, match="não a semente do fold"):
        bootstrap.ensure_ready(config, fold=23, run=fake_run)


def _fake_training(config, fold: int, source, calls: list):
    """Substituto dos subprocessos de treino e extração: "modelo" que confere com a partição do fold."""
    import hashlib

    from irisauth.data import e1_dir, embeddings_path, layout
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload

    model_dir = e1_dir(config, fold)

    def fake_run(arguments):
        calls.append(list(arguments))
        if arguments[0] == "irisauth.models.train":
            (model_dir / "model.keras").write_bytes(b"modelo novo de mentira")
            sha = hashlib.sha256(b"modelo novo de mentira").hexdigest()
            payload = training_fingerprint_payload(config, fold)
            (model_dir / "model_meta.json").write_text(json.dumps({
                "fold": fold, "fold_seed": layout.fold_seed(config, fold), "synthetic_data": True,
                "model_sha256": sha, "embedding_dim": 64, "thresholds": {},
                "preprocess": {"height": 8, "width": 8, "pad_value": 255},
                "fingerprint": fingerprint_of(payload), "fingerprint_payload": payload}), encoding="utf-8")
        elif arguments[0] == "irisauth.models.embed":
            sha = hashlib.sha256((model_dir / "model.keras").read_bytes()).hexdigest()
            np.savez_compressed(embeddings_path(config, fold, "thousand"), image_ids=source["image_ids"],
                                embeddings=source["embeddings"],
                                meta=np.asarray(json.dumps({"fold": fold, "model_sha256": sha})))

    return fake_run


def test_bootstrap_never_trains_on_real_data_without_being_asked(cfg, tmp_path, monkeypatch):
    from irisauth.app import bootstrap
    from irisauth.config import load_config
    from irisauth.data import e1_dir

    monkeypatch.setattr(bootstrap, "_ensure_toolchain", lambda cfg: "ok")
    # Sem a seção ``synthetic`` o perfil é tratado como o de dados reais.
    config = load_config(_profile_copy(cfg, tmp_path, synthetic=None))
    (e1_dir(config, 0) / "model.keras").unlink()
    calls: list[list[str]] = []
    with pytest.raises(FileNotFoundError, match="não é disparado automaticamente") as excinfo:
        bootstrap.ensure_ready(config, fold=0, run=lambda arguments: calls.append(list(arguments)))
    assert calls == [] and "irisauth.models.train" in str(excinfo.value) and "--train" in str(excinfo.value)
    assert "--fold 0" in str(excinfo.value) and "treino_fold0.out" in str(excinfo.value)
    assert bootstrap.main(["--config", str(config.config_path), "--fold", "0"]) == 1
    assert bootstrap.main(["--config", str(config.config_path), "--seed", "11"]) == 1  # esquema antigo: recusado

    # Modelo de dados reais que não confere com a partição: nunca retreinado daqui, nem com --train.
    meta_path = e1_dir(config, 1) / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["fingerprint_payload"]["fold_seed"] = 999
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="não retreina modelos") as excinfo:
        bootstrap.ensure_ready(config, fold=1, train=True, run=lambda arguments: calls.append(list(arguments)))
    assert calls == [] and "fold_seed" in str(excinfo.value)

    # Dados reais não preparados (sem manifesto): orienta, não gera nada.
    empty = tmp_path / "vazio"
    empty.mkdir()
    unprepared = load_config(_profile_copy(cfg, tmp_path / "sem_dados", synthetic=None,
                                           paths={"raw": str(empty), "manifests": str(empty)}))
    with pytest.raises(FileNotFoundError, match="irisauth.data.prepare"):
        bootstrap.ensure_ready(unprepared, fold=0, run=lambda arguments: calls.append(list(arguments)))
    assert calls == []


# ---------------------------------------------------------------------------- camada de apoio sem nó
def test_backend_describes_model_threshold_and_data_without_loading_the_network(backend, cfg):
    from irisauth.app.backend import ModelUnavailable

    assert backend.profile == "smoke" and backend.synthetic and backend.fold == 0 and backend.node_port == NODE_PORT
    assert backend.fold_seed == 11 and backend.n_folds == 5 and backend.fold_label == "fold 0 (1º de 5)"
    assert backend.rpc_url == f"http://127.0.0.1:{NODE_PORT}" and backend.n_bits == 64
    info = backend.model_info()
    assert info.available and info.model_id.startswith("A:") and info.embedding_dim == 64 and info.synthetic
    assert info.fold == 0 and info.fold_seed == 11 and info.partition_warning is None  # o modelo confere
    assert not backend.model_loaded and backend.model_state == "idle"

    points = {point.name: point for point in backend.operating_points()}
    assert set(points) == {"eer", "fmr_0.01", "fmr_0.001"} and backend.default_operating_point == "fmr_0.001"
    assert all(0.0 < point.threshold <= 1.0001 and 0.0 <= point.fmr <= 1.0 for point in points.values())
    assert points["fmr_0.001"].fmr <= 0.001 and points["fmr_0.01"].fmr <= 0.01
    assert backend.operating_point().name == "fmr_0.001" and backend.operating_point("eer").fmr >= 0.0
    with pytest.raises(ModelUnavailable, match="indisponível"):
        backend.operating_point("fmr_0.5")
    assert backend.calibration()["pairset"] == "thousand_val_fold0"

    assert backend.datasets()[0] == "thousand" and set(backend.datasets()) >= {"thousand", "interval", "lamp"}
    parts = backend.partitions()
    assert sorted(set(parts.values())) == ["test", "train", "val"]
    test_subjects = backend.subjects("thousand", "test")
    assert test_subjects and all(parts[s] == "test" for s in test_subjects)
    # Os usuários de demonstração são o bloco de TESTE do fold do modelo (indivíduos nunca vistos).
    from irisauth.data import load_split

    assert test_subjects == sorted(load_split(backend.cfg, 0)["test_subjects"])
    assert len(backend.subjects("thousand", "all")) == len(parts)
    assert backend.eyes("thousand", test_subjects[0]) == ["L", "R"]
    images = backend.images("thousand", test_subjects[0], "L")
    assert len(images) == 4 and backend.image_file(images[0]["rel_path"]).is_file()
    assert images[0]["class_id"] == f"thousand:{test_subjects[0]}:L" and images[0]["name"] in images[0]["image_id"]

    assert backend.user_hash("ana") == backend.user_hash(backend.user_hash("ana")) and len(backend.user_hash("ana")) == 66
    assert backend.user_hash("ana") != backend.user_hash("bia")


def test_backend_reports_the_missing_node_without_raising(backend):
    from irisauth.app.backend import ChainUnavailable
    from irisauth.chain import node as chain_node

    if chain_node.port_in_use(chain_node.DEFAULT_HOST, NODE_PORT):
        pytest.skip(f"porta {NODE_PORT} ocupada: o nó precisa estar fora do ar para este teste")
    status = backend.chain_status()
    assert not status.alive and not status.connected and status.contract is None and status.problem
    with pytest.raises(ChainUnavailable, match="Nenhum nó EVM respondendo"):
        backend.client()
    with pytest.raises(ChainUnavailable):
        backend.service(need_model=False)
    readiness = {item["item"]: item for item in backend.readiness(status)}
    assert readiness["Dados preparados (manifestos)"]["ok"] and readiness["Modelo treinado do fold 0 (1º de 5)"]["ok"]
    assert readiness["Limiar protegido calibrado na validação"]["ok"]
    node = readiness[f"Nó EVM local em http://127.0.0.1:{NODE_PORT}"]
    assert not node["ok"] and f"--port {NODE_PORT} up" in node["fix"]
    assert not readiness["Contrato IrisRegistry implantado"]["ok"]


def test_backend_explains_a_missing_model(cfg, tmp_path):
    from irisauth.app.backend import Backend, ModelUnavailable
    from irisauth.app.options import AppOptions
    from irisauth.config import load_config

    config = load_config(_profile_copy(cfg, tmp_path))
    from irisauth.data import e1_dir

    (e1_dir(config, 1) / "model.keras").unlink()
    backend = Backend(AppOptions(config.config_path, fold=1, node_port=NODE_PORT))
    try:
        info = backend.model_info()
        assert not info.available and "irisauth.models.train" in info.problem and "--fold 1" in info.problem
        with pytest.raises(ModelUnavailable):
            backend.embedder()
        with pytest.raises(ModelUnavailable):
            backend.thresholds()
        assert backend.preload_model() is False and backend.model_state == "idle"
        item = {i["item"]: i for i in backend.readiness()}["Modelo treinado do fold 1 (2º de 5)"]
        assert not item["ok"] and "irisauth.models.train" in item["fix"] and "--fold 1" in item["fix"]
    finally:
        backend.close()
    with pytest.raises(ValueError, match="não a semente do fold"):
        Backend(AppOptions(config.config_path, fold=23))  # a semente do fold 1, não o índice
    with pytest.raises(ValueError, match="fora do protocolo"):
        Backend(AppOptions(config.config_path, fold=5))


def test_backend_warns_when_the_model_does_not_match_the_partition(cfg, tmp_path, caplog, app_env):
    """Modelo divergente da partição (F1): AVISO na interface e no log, não erro; a calibração já gravada vale."""
    import logging

    from irisauth.app.backend import Backend, ModelUnavailable
    from irisauth.app.options import AppOptions
    from irisauth.config import load_config
    from irisauth.data import e1_dir
    from irisauth.mvp.thresholds import thresholds_path
    from test_app_support import texts

    config = load_config(_profile_copy(cfg, tmp_path, app={"preload_model": False}))
    backend = Backend(AppOptions(config.config_path, node_port=NODE_PORT))
    try:
        assert backend.model_info().partition_warning is None
        before = {point.name: point.threshold for point in backend.operating_points()}  # calibra e grava
    finally:
        backend.close()
    assert thresholds_path(e1_dir(config, 0)).is_file()

    meta_path = e1_dir(config, 0) / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["fingerprint_payload"]["fold_seed"] = 999  # "treinado" com outra semente do fold
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    caplog.set_level(logging.WARNING, logger="irisauth.app.backend")
    backend = Backend(AppOptions(config.config_path, node_port=NODE_PORT))
    try:
        warning = backend.model_info().partition_warning
        assert warning and "não confere" in warning and "fold_seed: 999 -> 11" in warning
        assert any("não confere" in record.getMessage() for record in caplog.records)
        assert backend.model_info().partition_warning == warning  # calculado uma vez (cache)
        # A calibração recusa o modelo divergente; a demonstração usa a calibração já gravada DESTE modelo.
        assert {point.name: point.threshold for point in backend.operating_points()} == before
        assert any("usando a calibração já gravada" in record.getMessage() for record in caplog.records)
        item = {i["item"]: i for i in backend.readiness()}["Modelo treinado do fold 0 (1º de 5)"]
        assert item["ok"] and "não confere com a partição" in item["detail"]
    finally:
        backend.close()

    app_env(config.config_path)
    at = _run_app()
    assert any("divergente da partição" in text and "fold_seed" in text for text in texts(at.main.warning))
    assert any("NÃO confere" in text for text in texts(at.sidebar.warning))

    # Sem calibração anterior deste modelo, não há como operar: erro com as duas causas.
    thresholds_path(e1_dir(config, 0)).unlink()
    backend = Backend(AppOptions(config.config_path, node_port=NODE_PORT))
    try:
        with pytest.raises(ModelUnavailable, match="Também não há calibração anterior"):
            backend.thresholds()
    finally:
        backend.close()


def test_backend_loads_the_network_once_and_reports_load_failures(cfg, monkeypatch):
    import threading

    from irisauth.app import backend as app_backend
    from irisauth.app.options import AppOptions
    from test_app_support import fake_loader

    calls = []
    started, release = threading.Event(), threading.Event()

    def slow_loader(cfg, model_dir, device):
        calls.append(device)
        started.set()
        release.wait(timeout=30)
        return fake_loader(cfg, model_dir, device)

    monkeypatch.setattr(app_backend, "_load_embedder", slow_loader)
    backend = app_backend.Backend(AppOptions(cfg.config_path, node_port=NODE_PORT, device="cpu"))
    try:
        assert backend.preload_model() is True and backend.preload_model() is False  # só uma carga em segundo plano
        assert started.wait(timeout=30) and backend.model_state == "loading" and not backend.model_loaded
        release.set()
        embedder = backend.embedder()  # espera a carga em andamento em vez de carregar de novo
        assert backend.model_loaded and backend.model_state == "loaded" and backend.embedder() is embedder
        assert calls == ["cpu"] and backend.device_info["device"] == "fabricado"
    finally:
        release.set()
        backend.close()

    def broken_loader(cfg, model_dir, device):
        raise OSError("arquivo corrompido")

    monkeypatch.setattr(app_backend, "_load_embedder", broken_loader)
    backend = app_backend.Backend(AppOptions(cfg.config_path, node_port=NODE_PORT))
    try:
        with pytest.raises(app_backend.ModelUnavailable, match="arquivo corrompido"):
            backend.embedder()
        assert backend.model_state == "failed" and "arquivo corrompido" in backend.model_error
    finally:
        backend.close()


# ---------------------------------------------------------------------------- páginas sem nó (AppTest)
@pytest.fixture()
def app_env(monkeypatch):
    """Prepara o ambiente da aplicação para um perfil e limpa o cache do Streamlit ao final."""
    import streamlit as st

    from irisauth.app.options import ENV_CONFIG, ENV_NODE_PORT

    def use(config_path) -> None:
        monkeypatch.setenv(ENV_CONFIG, str(config_path))
        monkeypatch.setenv(ENV_NODE_PORT, str(NODE_PORT))

    yield use
    st.cache_resource.clear()


def _run_app(page: str | None = None):
    from streamlit.testing.v1 import AppTest

    from test_app_support import APP_SCRIPT, assert_no_exception

    at = AppTest.from_file(str(APP_SCRIPT), default_timeout=240)
    if page is not None:
        at.session_state["pagina"] = page
    at.run()
    assert_no_exception(at)
    return at


def test_app_without_a_profile_explains_how_to_start(monkeypatch):
    from irisauth.app.options import ENV_CONFIG
    from test_app_support import texts

    monkeypatch.delenv(ENV_CONFIG, raising=False)
    at = _run_app()
    assert any("Nenhum perfil informado" in text and "python -m irisauth.app" in text for text in texts(at.error))
    assert not at.tabs  # nada além da orientação é desenhado


def test_synthetic_model_under_the_full_profile_raises_a_visible_alarm(cfg, tmp_path, app_env):
    """Perfil completo com modelo treinado em dados sintéticos: o aviso vira erro, no topo e na barra lateral."""
    from irisauth.app.backend import Backend
    from irisauth.app.options import AppOptions
    from irisauth.config import load_config
    from test_app_support import texts

    config = load_config(_profile_copy(cfg, tmp_path, profile="full", app={"preload_model": False}))
    backend = Backend(AppOptions(config.config_path, node_port=NODE_PORT))
    assert not backend.synthetic_profile and backend.model_info().synthetic and backend.synthetic
    backend.close()

    app_env(config.config_path)
    at = _run_app()
    assert any("treinado com dados SINTÉTICOS" in text and "NÃO são resultados experimentais" in text
               for text in texts(at.main.error))
    assert any("treinado com dados sintéticos" in text for text in texts(at.sidebar.error))
    assert any("Perfil **full**" in text for text in texts(at.sidebar.info))
    assert not any("perfil de fumaça" in text for text in texts(at.main.warning))


def test_measurements_page_shows_the_result_files_of_the_active_profile(cfg, tmp_path, app_env):
    import cv2

    from irisauth.config import load_config
    from test_app_support import texts

    config = load_config(_profile_copy(cfg, tmp_path, app={"preload_model": False}))
    results = Path(config.paths.results)
    (results / "e2" / "tabelas").mkdir(parents=True)
    (results / "e2" / "figuras").mkdir()
    (results / "e2" / "tabelas" / "gas.md").write_text(
        "**Tabela de teste do gás**\n\n| Função | Média |\n| --- | --- |\n| registerTemplate | 94.120 |\n",
        encoding="utf-8",
    )
    ok, png = cv2.imencode(".png", np.full((40, 60), 128, dtype=np.uint8))
    assert ok
    (results / "e2" / "figuras" / "det_fold0.png").write_bytes(png.tobytes())
    (results / "e2" / "relatorio_e2.md").write_text("# Relatório de teste\n", encoding="utf-8")

    app_env(config.config_path)
    at = _run_app("5. Medições")
    assert texts(at.subheader) == ["5. Medições"]
    assert any("Nenhuma operação nesta sessão ainda" in text for text in texts(at.main.info))
    assert any("SINTÉTICOS" in text and "NÃO são resultados experimentais" in text for text in texts(at.main.warning))
    shown = " ".join(texts(at.main.markdown))
    assert "E2: template cancelável e MVP em blockchain" in shown and "Tabela de teste do gás" in shown
    assert "registerTemplate | 94.120" in shown and "Relatório de teste" in shown
    assert at.selectbox(key="med_experimento").value == "e2"
    assert [tab.label for tab in at.main.tabs][-3:] == ["Tabelas", "Figuras", "Relatório"]
    assert len(at.main.image) == 1  # a figura do experimento
    # O caminho mostrado é relativo quando possível e nunca altera os arquivos de resultado.
    assert (results / "e2" / "tabelas" / "gas.md").read_text(encoding="utf-8").startswith("**Tabela de teste do gás**")

    # Sem resultados: a página orienta como gerá-los.
    import shutil

    shutil.rmtree(results)
    at.run()
    assert any("Ainda não há tabelas nem figuras" in text and "irisauth.experiments.e2_run" in text
               for text in texts(at.main.info))


def test_audit_and_lifecycle_pages_degrade_without_a_node(cfg, tmp_path, app_env):
    from irisauth.chain import node as chain_node
    from irisauth.config import load_config
    from test_app_support import texts

    if chain_node.port_in_use(chain_node.DEFAULT_HOST, NODE_PORT):
        pytest.skip(f"porta {NODE_PORT} ocupada: o nó precisa estar fora do ar para este teste")
    config = load_config(_profile_copy(cfg, tmp_path, app={"preload_model": False}))
    app_env(config.config_path)
    at = _run_app("4. Auditoria")
    assert any("Não foi possível ler a trilha de auditoria" in text for text in texts(at.main.error))
    assert any("O que a trilha contém, e o que não contém" in text for text in texts(at.main.markdown))  # a nota fica
    at.session_state["pagina"] = "3. Revogação e reemissão"
    at.run()
    assert any("Cadastre um usuário na aba 1" in text for text in texts(at.main.info))
    at.text_input(key="rev_usuario_texto").set_value("alguem").run()
    assert any("Não foi possível consultar a cadeia" in text for text in texts(at.main.error))
    assert not at.exception
