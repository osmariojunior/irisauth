"""Fluxo da aplicação com o MODELO DE FUMAÇA REAL (CNN treinada nos dados sintéticos).

Diferente de ``test_app_flow`` (extrator fabricado), aqui a aplicação carrega a rede Keras
do fold 0 do perfil de fumaça e processa as imagens sintéticas de verdade:
pré-processamento, CNN, BioHashing, cifragem, repositório e contrato em um nó Hardhat
local (porta 8547). Os dados e o modelo são LIDOS do repositório; tudo o que é escrito
(calibração, repositório de templates, chave, implantação) vai para um diretório
temporário. É pulado, com o motivo, se o modelo de fumaça ainda não foi treinado, se o
Hardhat não está instalado ou se a porta está ocupada. O modelo copiado tem de conferir com a
partição do fold (impressão digital do treino): a aplicação não pode mostrar o aviso de modelo
divergente.

As imagens são escolhidas pelos embeddings já extraídos: o par genuíno de maior cosseno e o
impostor de menor cosseno entre os indivíduos de teste. Com isso o resultado esperado tem
folga de vários desvios padrão frente à variação do BioHash com o token sorteado. Usa-se o
ponto de operação ``eer``: no ponto padrão (FMR = 0,1%) o modelo de fumaça rejeita boa parte
das tentativas genuínas, o que é uma limitação conhecida dos dados sintéticos e não do código.
Nada aqui é resultado experimental.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from test_app_support import (
    APP_SCRIPT,
    NODE_PORT,
    REPO_ROOT,
    assert_no_exception,
    click,
    goto,
    node_skip_reason,
    shown_tokens,
    texts,
)

FOLD = 0
TIMEOUT = 600  # carga do TensorFlow, partida do nó e máquina possivelmente carregada
ENROLL, VERIFY, LIFECYCLE, AUDIT = "1. Cadastro", "2. Verificação", "3. Revogação e reemissão", "4. Auditoria"
MODEL_FILES = ("model.keras", "model_meta.json", "embeddings_thousand.npz")


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    """Perfil de fumaça do repositório com artefatos, resultados e segredos em diretório temporário."""
    from irisauth.config import load_config
    from irisauth.data import e1_dir

    source = e1_dir(load_config(REPO_ROOT / "configs" / "smoke.yaml"), FOLD)
    missing = [name for name in MODEL_FILES if not (source / name).is_file()]
    if missing:
        pytest.skip(f"modelo de fumaça ausente ({source / missing[0]}): rode scripts/run_demo.sh smoke uma vez")
    if not (REPO_ROOT / "data" / "smoke" / "manifests" / "thousand.csv").is_file():
        pytest.skip("dados de fumaça ausentes: rode python -m irisauth.data.prepare --config configs/smoke.yaml")
    reason = node_skip_reason()
    if reason:
        pytest.skip(reason)
    import streamlit as st

    from irisauth.app.options import ENV_CONFIG, ENV_DEVICE, ENV_FOLD, ENV_NODE_PORT, ENV_OPERATING_POINT
    from irisauth.chain import node as chain_node
    from irisauth.mvp import runtime

    base = tmp_path_factory.mktemp("app_real")
    profile = {
        "_base_": str(REPO_ROOT / "configs" / "smoke.yaml"),
        "paths": {"artifacts": str(base / "artifacts"), "results": str(base / "results")},
        "e2": {"protection": {"key_file": str(base / "secrets" / "template_key.bin")}},
        "app": {"preload_model": False},
    }
    path = base / "fumaca_real.yaml"
    path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    config = load_config(path)
    model_dir = e1_dir(config, FOLD)
    assert str(model_dir).startswith(str(base))
    model_dir.mkdir(parents=True)
    for name in MODEL_FILES:
        shutil.copy2(source / name, model_dir / name)

    patch = pytest.MonkeyPatch()
    patch.setenv(ENV_CONFIG, str(path))
    patch.setenv(ENV_FOLD, str(FOLD))
    patch.setenv(ENV_NODE_PORT, str(NODE_PORT))
    patch.setenv(ENV_DEVICE, "cpu")  # CPU: estável e sem disputar a GPU com outros trabalhos
    patch.setenv(ENV_OPERATING_POINT, "eer")
    patch.setenv("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        yield config
    finally:
        runtime.stop_background_node(config, NODE_PORT)
        st.cache_resource.clear()
        patch.undo()
    assert not chain_node.port_in_use(chain_node.DEFAULT_HOST, NODE_PORT), "o nó continuou no ar depois do teste"


def pick_images(cfg) -> dict:
    """Par genuíno de maior cosseno e impostor de menor cosseno entre os indivíduos de teste."""
    from irisauth.data import load_manifest, load_split
    from irisauth.models.embed import load_embeddings

    ids, embeddings, _meta = load_embeddings(cfg, FOLD, "thousand")
    position = {str(image_id): row for row, image_id in enumerate(ids)}
    manifest = load_manifest(cfg, "thousand")
    test = manifest[manifest["subject_id"].isin(load_split(cfg, FOLD)["test_subjects"])]
    embeddings = np.asarray(embeddings, dtype=np.float64)
    best = (-2.0, None, None)
    # No macOS arm64 o produto de matrizes do numpy emite avisos espúrios de ponto flutuante
    # com dados finitos; os resultados são conferidos logo abaixo.
    with np.errstate(all="ignore"):
        for _class_id, rows in test.groupby("class_id"):
            vectors = embeddings[[position[i] for i in rows["image_id"]]]
            cosine = vectors @ vectors.T
            np.fill_diagonal(cosine, -2.0)
            a, b = np.unravel_index(int(np.argmax(cosine)), cosine.shape)
            if cosine[a, b] > best[0]:
                best = (float(cosine[a, b]), rows.iloc[a], rows.iloc[b])
        cosine_genuine, enrolled, probe = best
        others = test[test["subject_id"] != enrolled["subject_id"]]
        scores = embeddings[[position[i] for i in others["image_id"]]] @ embeddings[position[enrolled["image_id"]]]
    assert np.all(np.isfinite(scores)) and np.isfinite(cosine_genuine)
    impostor = others.iloc[int(np.argmin(scores))]
    return {"enrolled": enrolled, "probe": probe, "impostor": impostor,
            "cosine_genuine": cosine_genuine, "cosine_impostor": float(scores.min())}


def select_image(at, prefix: str, row) -> None:
    """Escolhe no navegador de imagens da página a imagem da linha do manifesto."""
    for key, value in (("particao", "test"), ("individuo", row["subject_id"]), ("olho", row["eye"]),
                       ("imagem", str(row["image_id"]).rsplit("/", 1)[-1])):
        if at.selectbox(key=f"{prefix}_{key}").value != value:
            at.selectbox(key=f"{prefix}_{key}").select(value).run()
            assert_no_exception(at)


def page_metric(at, label: str) -> str:
    return next(metric.value for metric in at.main.metric if metric.label == label)


def score_of(at) -> float:
    return float(page_metric(at, "Similaridade").replace(",", "."))


def test_real_smoke_model_full_cycle_through_the_app(cfg):
    from streamlit.testing.v1 import AppTest

    images = pick_images(cfg)
    assert images["cosine_genuine"] > 0.85 and images["cosine_impostor"] < 0.5, images

    at = AppTest.from_file(str(APP_SCRIPT), default_timeout=TIMEOUT).run()
    assert_no_exception(at)
    assert any("SINTÉTICOS" in text for text in texts(at.main.warning))  # aviso de fumaça sempre presente
    assert any("Fold **0** (1º de 5; semente do fold 11)" in text for text in texts(at.sidebar.markdown))
    assert not any("divergente da partição" in text for text in texts(at.main.warning))  # o modelo confere
    assert next(m.value for m in at.sidebar.metric if m.label == "EER de validação sem proteção").endswith("%")
    assert next(m.value for m in at.sidebar.metric if m.label == "EER de validação protegida").endswith("%")
    assert at.selectbox(key="ponto_operacao").value == "eer"
    click(at, "sb_iniciar_no")
    assert any("Nó **no ar**" in text for text in texts(at.sidebar.markdown))

    # ---- cadastro com a rede real (a primeira operação carrega o TensorFlow)
    goto(at, ENROLL)
    select_image(at, "cad", images["enrolled"])
    click(at, "cad_enviar")
    assert any("Usuário cadastrado" in text for text in texts(at.main.success)), texts(at.main.error)
    (token_v1,) = shown_tokens(at)
    (pid,) = at.session_state["users"]
    assert any("Rede em memória" in text for text in texts(at.sidebar.caption))
    stages = at.main.dataframe[0].value.set_index("Etapa")["Tempo (ms)"]
    assert float(stages["Embedding (CNN)"].replace(".", "").replace(",", ".")) > 0.0  # a CNN rodou de fato

    # ---- genuína: outra captura do mesmo olho, token correto -> aceita
    goto(at, VERIFY)
    select_image(at, "ver", images["probe"])
    click(at, "ver_enviar")
    assert any(text.startswith("VERIFICAÇÃO ACEITA") for text in texts(at.main.success)), texts(at.main.error)
    threshold = float(page_metric(at, "Limiar de operação").replace(",", "."))
    genuine = score_of(at)
    assert genuine >= threshold and genuine < 1.0  # outra captura: parecida, não idêntica

    # ---- token errado -> rejeitada
    at.selectbox(key="ver_token_origem").select("__colar__").run()
    at.text_input(key="ver_token_texto").set_value("5a" * 32).run()
    click(at, "ver_enviar")
    assert any(text.startswith("VERIFICAÇÃO REJEITADA") for text in texts(at.main.error))
    wrong_token = score_of(at)
    assert wrong_token < threshold

    # ---- íris de outra pessoa com o token da vítima -> rejeitada
    at.selectbox(key="ver_token_origem").select(1).run()
    select_image(at, "ver", images["impostor"])
    click(at, "ver_enviar")
    assert any(text.startswith("VERIFICAÇÃO REJEITADA") for text in texts(at.main.error))
    impostor = score_of(at)
    assert impostor < threshold

    # ---- revogação -> a mesma íris e o mesmo token passam a ser rejeitados pelo contrato
    goto(at, LIFECYCLE)
    click(at, "rev_revogar")
    assert any("Template revogado (versão 1)" in text for text in texts(at.main.success))
    select_image(at, "rev_conf", images["probe"])  # as conferências têm seletor próprio
    click(at, "rev_verificar")
    rejected = " ".join(texts(at.main.error))
    assert "VERIFICAÇÃO REJEITADA" in rejected and "revogado" in rejected

    # ---- reemissão -> novo token aceita; token antigo e hash antigo não funcionam
    select_image(at, "rev", images["enrolled"])
    click(at, "rev_reemitir")
    assert any("Template reemitido: versão 1 → 2" in text for text in texts(at.main.success))
    (token_v2,) = shown_tokens(at)
    assert token_v2 != token_v1
    select_image(at, "rev_conf", images["probe"])
    click(at, "rev_verificar")
    assert any(text.startswith("VERIFICAÇÃO ACEITA") for text in texts(at.main.success)), texts(at.main.error)
    reissued = score_of(at)
    at.selectbox(key="rev_token_origem").select(1).run()
    click(at, "rev_verificar")
    assert any(text.startswith("VERIFICAÇÃO REJEITADA") for text in texts(at.main.error))
    old_token = score_of(at)
    assert old_token < threshold
    click(at, "rev_hash_enviar")
    assert any("O contrato REJEITOU o hash antigo" in text for text in texts(at.main.success))

    # ---- trilha de auditoria gravada no contrato
    goto(at, AUDIT)
    trail = next(frame.value for frame in at.main.dataframe if "Evento" in frame.value.columns)
    assert [name.split(" (")[1].rstrip(")") for name in trail["Evento"]] == [
        "Registered", "VerificationLogged", "VerificationLogged", "VerificationLogged", "Revoked",
        "VerificationLogged", "Reissued", "VerificationLogged", "VerificationLogged", "VerificationLogged",
    ]
    assert [v for v in trail["Aceita pelo contrato"] if v] == ["sim", "não", "não", "não", "sim", "não", "não"]

    # ---- nada foi escrito no repositório: tudo ficou no diretório temporário
    base = Path(cfg.config_path).parent
    from irisauth.app.settings import app_store_path
    from irisauth.protection.settings import key_file_path

    assert str(app_store_path(cfg)).startswith(str(base)) and app_store_path(cfg).is_file()
    assert str(key_file_path(cfg)).startswith(str(base)) and key_file_path(cfg).is_file()
    blob = app_store_path(cfg).read_bytes()
    for secret in (token_v1, token_v2):
        assert secret.encode() not in blob and bytes.fromhex(secret) not in blob
    assert pid.encode() not in blob

    print(
        f"\n[fumaça, não é resultado] limiar eer={threshold:.4f}; genuína={genuine:.4f}; token errado={wrong_token:.4f}; "
        f"impostor={impostor:.4f}; após reemissão={reissued:.4f}; token antigo={old_token:.4f}; "
        f"cosseno genuíno={images['cosine_genuine']:.3f}; cosseno impostor={images['cosine_impostor']:.3f}"
    )
