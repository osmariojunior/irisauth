"""Leitura das chaves de proteção de template em ``cfg.e2.protection``.

Os valores padrão abaixo são os de ``configs/base.yaml``; existem aqui apenas
para que o módulo funcione com perfis antigos que ainda não tenham a seção.

A repetição do experimento é o FOLD da validação cruzada por indivíduo; nomes e
caminhos derivados dela saem de ``irisauth.data.layout`` (``rep_tag``, ``check_fold``).
"""
from __future__ import annotations

from pathlib import Path

DEFAULTS: dict = {
    # Semente dos tokens de EXPERIMENTO (derive_token); nunca usada para usuários do MVP.
    "token_seed": 20261215,
    # Arquivo da chave AES-256 (relativo à raiz do projeto; secrets/ é ignorado pelo Git).
    "key_file": "secrets/template_key.bin",
    # Variável de ambiente que, se definida, fornece a chave (tem precedência sobre o arquivo).
    "key_env": "IRISAUTH_TEMPLATE_KEY",
    # Repositório de templates fora da cadeia (relativo a paths.artifacts).
    "store": "e2/template_store.sqlite",
}


def protection_settings(cfg) -> dict:
    """Devolve as chaves de ``cfg.e2.protection`` completadas com os padrões."""
    settings = dict(DEFAULTS)
    section = cfg.get("e2", {}) if cfg is not None else {}
    protection = section.get("protection", {}) if section else {}
    for key, value in dict(protection or {}).items():
        if value is not None:
            settings[key] = value
    return settings


def biohash_bits(cfg) -> int:
    """Número de bits do template (``cfg.e2.biohash_bits``)."""
    return int(cfg.e2.biohash_bits)


def key_file_path(cfg) -> Path:
    """Caminho absoluto do arquivo da chave de cifragem."""
    value = Path(str(protection_settings(cfg)["key_file"])).expanduser()
    return value if value.is_absolute() else (Path(cfg.project_root) / value).resolve()


def store_path(cfg) -> Path:
    """Caminho absoluto do repositório de templates (SQLite) do perfil."""
    value = Path(str(protection_settings(cfg)["store"])).expanduser()
    return value if value.is_absolute() else Path(cfg.paths.artifacts) / value


def protected_scores_dir(cfg, fold: int) -> Path:
    """Escores protegidos do fold: ``<artifacts>/e2/fold<K>``.

    Com variante do sistema A (``cfg.variant``), ``<artifacts>/e2_variantes/<variante>/fold<K>``:
    os embeddings de uma variante são outros e os escores não podem se misturar com os do
    tratamento principal. O nome da repetição sai de ``irisauth.data.layout.rep_tag``.
    """
    from irisauth.data import layout

    tag = layout.rep_tag(layout.check_fold(cfg, fold))
    name = layout.variant(cfg)
    base = Path(cfg.paths.artifacts) / "e2" if name is None else Path(cfg.paths.artifacts) / "e2_variantes" / name
    return base / tag


def protected_scores_path(cfg, fold: int, scenario: str, pairset: str) -> Path:
    """``<artifacts>/e2/fold<K>/scores_biohash_<cenário>_<pairset>.npz``."""
    return protected_scores_dir(cfg, fold) / f"scores_biohash_{scenario}_{pairset}.npz"
