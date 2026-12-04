"""Sistema A: CNN livre de segmentação com cabeça ArcFace (experimento E1, tratamento A).

Módulos:
    modelspec  parâmetros da arquitetura (sem TensorFlow)
    backbone   arquitetura da prova de conceito terminando em embedding
    arcface    cabeça/perda ArcFace e aquecimento da margem
    augment    aumento de dados (sem espelhamento horizontal)
    scoring    escores de cosseno por conjunto de pares e limiares de decisão
    train      CLI de treino por fold (impressão digital, retomada, trava, --dry-run)
    embed      CLI de extração de embeddings por fold e subconjunto
    embedder   carregamento do modelo treinado para inferência (MVP, latência)
    pretrained conferência do arquivo de pesos pré-treinados (braço ResNet50; nada é baixado)
    variants   variantes do sistema A (configs/variants/; ver docs/variantes.md)

As importações são feitas sob demanda para que ``import irisauth.models`` não
carregue o TensorFlow (ele precisa ser configurado antes, com
``irisauth.config.configure_tensorflow``).
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    "ArcFace": "irisauth.models.arcface",
    "margin_schedule": "irisauth.models.arcface",
    "ModelSpec": "irisauth.models.modelspec",
    "model_spec_from_config": "irisauth.models.modelspec",
    "build_backbone": "irisauth.models.backbone",
    "build_inference_model": "irisauth.models.backbone",
    "build_training_model": "irisauth.models.backbone",
    "build_models": "irisauth.models.backbone",
    "AugmentConfig": "irisauth.models.augment",
    "augment_batch": "irisauth.models.augment",
    "augment_image": "irisauth.models.augment",
    "cosine_pair_scores": "irisauth.models.scoring",
    "impostor_threshold_at_fmr": "irisauth.models.scoring",
    "rates_at_threshold": "irisauth.models.scoring",
    "fmr_key": "irisauth.models.scoring",
    "IrisEmbedder": "irisauth.models.embedder",
    "load_embedder": "irisauth.models.embedder",
    "set_pretrained_trainable": "irisauth.models.backbone",
    "check_pretrained_weights": "irisauth.models.pretrained",
    "load_variant_config": "irisauth.models.variants",
    "variant_config_path": "irisauth.models.variants",
    "check_variant_compatible": "irisauth.models.variants",
    "load_embeddings": "irisauth.models.embed",
    "embed_dataset": "irisauth.models.embed",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
