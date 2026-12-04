"""Apoio aos testes da aplicação de demonstração (não contém testes).

Reúne o perfil miniatura fabricado (dados sintéticos do ``conftest``, "modelo" e embeddings
fabricados de ``test_e2_support``), um extrator fabricado que também aceita imagens
enviadas e utilidades para dirigir a aplicação com ``streamlit.testing.v1.AppTest``.
Nada aqui é resultado experimental.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from test_e2_support import FakeEmbedder, write_fabricated_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_SCRIPT = REPO_ROOT / "src" / "irisauth" / "app" / "main.py"

#: Porta do nó Hardhat reservada à aplicação de demonstração e aos seus testes.
NODE_PORT = 8547
#: Porta HTTP da aplicação.
APP_PORT = 8501

TOKEN_RE = re.compile(r"^[0-9a-f]{64}$")


def node_skip_reason(port: int = NODE_PORT) -> str | None:
    """Motivo para pular os testes que precisam de um nó local (``None`` se podem rodar)."""
    from irisauth.chain import node as chain_node

    if not chain_node.node_modules_available():
        return "Hardhat não instalado: rode `npm ci` em blockchain/"
    if chain_node.port_in_use(chain_node.DEFAULT_HOST, port):
        return f"porta {port} ocupada por outro processo"
    return None


class UploadAwareEmbedder(FakeEmbedder):
    """Extrator fabricado que aceita também matrizes (imagens enviadas pelo navegador).

    Um arquivo enviado vira uma "identidade" derivada do seu conteúdo: o mesmo arquivo dá
    sempre o mesmo embedding; arquivos diferentes dão embeddings quase ortogonais.
    """

    def _key(self, image) -> tuple[str, str]:  # type: ignore[override]
        if isinstance(image, np.ndarray):
            digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
            return f"envio/{digest[:20]}", "0"
        return FakeEmbedder._key(image)


def write_app_profile(base_dir: Path, source_yaml: Path, port: int = NODE_PORT, app: dict | None = None) -> Path:
    """Perfil fabricado para a aplicação: nó na porta ``port`` e artefatos em ``base_dir``.

    Os "modelos" dos folds 0 e 1 conferem com a partição atual (impressão digital do treino
    calculada sobre a configuração e os dados do perfil miniatura).

    ``app`` sobrepõe chaves da seção ``app`` (por exemplo ``{"preload_model": False}``).
    """
    import yaml

    path = write_fabricated_profile(base_dir, source_yaml, folds=(0, 1), port=port)
    if app:
        profile = yaml.safe_load(path.read_text(encoding="utf-8"))
        profile["app"] = dict(profile.get("app") or {}, **app)
        path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    return path


def fake_loader(cfg, model_dir, device):
    """Substituto de ``irisauth.app.backend._load_embedder`` (sem TensorFlow)."""
    import json

    meta = json.loads((Path(model_dir) / "model_meta.json").read_text(encoding="utf-8"))
    return UploadAwareEmbedder(dim=int(meta["embedding_dim"]), model_sha256=meta["model_sha256"]), {
        "device": "fabricado", "device_requested": device or "auto",
    }


# ---------------------------------------------------------------------------- AppTest
def texts(elements) -> list[str]:
    """Valores de uma lista de elementos do AppTest."""
    return [str(element.value) for element in elements]


def shown_tokens(at) -> list[str]:
    """Tokens (64 dígitos hexadecimais) visíveis em blocos de código na página."""
    return [value for value in texts(at.code) if TOKEN_RE.match(value)]


def svg_images(at) -> list[str]:
    """Código-fonte dos SVG exibidos com ``st.image`` (enviados ao navegador como URI de dados)."""
    import base64

    prefix = "data:image/svg+xml;base64,"
    return [
        base64.b64decode(url[len(prefix):]).decode("utf-8")
        for image in at.image for url in image.value if url.startswith(prefix)
    ]


def assert_no_exception(at) -> None:
    """Falha com o traceback se o script levantou exceção."""
    assert not at.exception, "\n".join(str(e.value) for e in at.exception)


def goto(at, label: str):
    """Troca de aba (o mesmo que clicar na aba) e executa o script."""
    at.session_state["pagina"] = label
    at.run()
    assert_no_exception(at)
    return at


def click(at, key: str):
    """Clica no botão ``key`` (na página ou na barra lateral) e executa o script."""
    at.button(key=key).click().run()
    assert_no_exception(at)
    return at


__all__ = [
    "APP_PORT", "APP_SCRIPT", "NODE_PORT", "REPO_ROOT", "TOKEN_RE", "UploadAwareEmbedder", "assert_no_exception",
    "click", "fake_loader", "goto", "node_skip_reason", "shown_tokens", "svg_images", "texts", "write_app_profile",
]
