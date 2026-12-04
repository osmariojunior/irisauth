"""Conferência do arquivo de pesos pré-treinados do braço exploratório ResNet50 (sem TensorFlow).

O código NUNCA baixa pesos. O arquivo da ImageNet já está na máquina
(``~/.keras/models/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5``, 94.765.736 bytes) e a
configuração da variante traz o caminho, o tamanho e o SHA-256 esperados::

    model:
      backbone: resnet50
      pretrained:
        weights: imagenet
        file: ~/.keras/models/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5
        bytes: 94765736
        sha256: 66c8b43daff3fcc15bc4f30e3d2a167e21a14d9c9598a5394e5516471f4af504

``check_pretrained_weights`` é chamada pelo treino (e pelo ``--dry-run``) ANTES de qualquer
alteração em disco; o resultado vai para ``model_meta.json`` (``pretrained_weights``). O SHA-256
esperado entra na impressão digital do treino (``ModelSpec.pretrained_sha256``); o caminho não.
"""
from __future__ import annotations

import time
from pathlib import Path

from irisauth.data import layout

__all__ = ["check_pretrained_weights", "pretrained_section", "DOWNLOAD_HINT"]

DOWNLOAD_HINT = (
    "O código não baixa pesos. Copie o arquivo da ImageNet sem o topo "
    "(resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5, o que keras.applications.ResNet50("
    "include_top=False, weights='imagenet') grava em ~/.keras/models/ quando baixa) para o caminho de "
    "model.pretrained.file, confira o SHA-256 (shasum -a 256 <arquivo>) e repita o comando."
)


def pretrained_section(cfg) -> dict | None:
    """``cfg.model.pretrained`` como dicionário simples (``None`` sem pesos pré-treinados)."""
    section = cfg.model.get("pretrained")
    if section is None or section.get("weights") is None:
        return None
    return {k: section.get(k) for k in ("weights", "file", "bytes", "sha256")}


def check_pretrained_weights(cfg) -> dict | None:
    """Confere o arquivo de pesos pré-treinados da configuração e devolve o registro da conferência.

    ``None`` quando o modelo não parte de pesos pré-treinados (CNN da prova de conceito, ou
    ``model.pretrained: null`` nos testes). Caso contrário, devolve ``{"weights", "file", "bytes",
    "sha256", "checked_at"}``. Falhas:

    * ``FileNotFoundError``: arquivo ausente (com a instrução de como obtê-lo; nada é baixado);
    * ``RuntimeError``: tamanho ou SHA-256 diferentes dos da configuração;
    * ``ValueError``: seção ``model.pretrained`` incompleta.
    """
    section = pretrained_section(cfg)
    if section is None:
        return None
    if section["weights"] != "imagenet":
        raise ValueError(f"model.pretrained.weights suportado: imagenet; recebido {section['weights']!r}")
    if not section.get("file"):
        raise ValueError("model.pretrained.file ausente: informe o caminho do arquivo de pesos")
    expected_sha = str(section.get("sha256") or "").lower()
    if len(expected_sha) != 64:
        raise ValueError("model.pretrained.sha256 ausente ou inválido: informe o SHA-256 do arquivo de pesos")
    path = Path(str(section["file"])).expanduser()
    if not path.is_absolute():
        path = (Path(cfg.project_root) / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"arquivo de pesos pré-treinados não encontrado: {path}. {DOWNLOAD_HINT}")
    size = path.stat().st_size
    if section.get("bytes") is not None and int(section["bytes"]) != size:
        raise RuntimeError(
            f"{path} tem {size} bytes, mas model.pretrained.bytes = {section['bytes']}: não é o arquivo de pesos "
            f"esperado (download incompleto ou outro arquivo). {DOWNLOAD_HINT}"
        )
    found = layout.file_sha256(path)
    if found != expected_sha:
        raise RuntimeError(
            f"{path}: SHA-256 {found} diferente do esperado em model.pretrained.sha256 ({expected_sha}). O treino não "
            f"começa com pesos que não são os registrados. {DOWNLOAD_HINT}"
        )
    return {
        "weights": section["weights"],
        "file": str(path),
        "bytes": int(size),
        "sha256": found,
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
