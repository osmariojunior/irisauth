"""Leitura da seção ``app`` da configuração e caminhos derivados da aplicação.

Os valores padrão abaixo espelham ``configs/base.yaml``; existem aqui para que a
aplicação funcione com perfis que ainda não tenham todas as chaves.

A repetição do experimento é o FOLD da validação cruzada por indivíduo: a aplicação carrega o
modelo do fold ``app.fold`` (padrão 0) e os usuários de demonstração vêm do bloco de TESTE
desse fold. A chave antiga ``app.seed`` (esquema de repetições por semente) é recusada com
mensagem clara.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["DEFAULTS", "OLD_SEED_KEY", "app_settings", "app_fold", "app_dir", "app_store_path"]

DEFAULTS: dict[str, Any] = {
    "title": "Autenticação por íris: protótipo (MVP)",
    # Somente a máquina local: a aplicação mostra imagens de íris e opera o nó.
    "host": "127.0.0.1",
    "port": 8501,
    # Nó Hardhat da demonstração (8545 = MVP por linha de comando; 8546 = experimento E2).
    "node_port": 8547,
    # Índice do fold cujo modelo é carregado (0 a n_folds - 1; NÃO é a semente do fold).
    "fold": 0,
    # Ponto de operação inicial do limiar (None = e2.mvp.operating_point).
    "operating_point": None,
    # Dispositivo do TensorFlow na aplicação (None = runtime.device / IRISAUTH_DEVICE).
    "device": None,
    # Repositório de templates da demonstração, relativo a paths.artifacts.
    "store": "app/template_store.sqlite",
    "max_upload_mb": 10,
    # Carrega a rede em segundo plano na partida, para a primeira operação não esperar a carga.
    "preload_model": True,
    # A "carteira" da sessão (simula o dispositivo do usuário) vem marcada por padrão.
    "wallet_default": True,
    "startup_timeout_s": 90,
}

#: Chave do esquema antigo (repetição por semente), substituída por ``app.fold``.
OLD_SEED_KEY = "seed"


def app_settings(cfg) -> dict:
    """Seção ``app`` completa (padrões + valores do perfil), como dicionário comum.

    Raises:
        ValueError: o perfil ainda traz ``app.seed`` (esquema antigo de repetições por semente).
    """
    settings = dict(DEFAULTS)
    section = dict((cfg.get("app", {}) if cfg is not None else {}) or {})
    if OLD_SEED_KEY in section:
        raise ValueError(
            "a chave app.seed é do esquema antigo (repetições por semente) e foi substituída por app.fold: o "
            "índice do fold cujo modelo a aplicação carrega (0 a n_folds - 1; padrão 0), que não é a semente "
            "do fold. Troque 'seed' por 'fold' na seção app do perfil."
        )
    for key, value in section.items():
        # ``None`` no YAML significa "usar o padrão", exceto nas chaves cujo padrão já é None.
        if value is not None or DEFAULTS.get(key) is None:
            settings[key] = value
    return settings


def app_fold(cfg, fold: int | None = None) -> int:
    """Fold cujo modelo a aplicação carrega: ``fold`` (opção de partida) ou ``app.fold`` (padrão 0).

    Confere com ``irisauth.data.layout.check_fold`` que o valor é um índice de fold do protocolo
    (0 a ``n_folds - 1``), e não a semente do fold.

    Raises:
        ValueError: valor fora de ``range(n_folds)`` ou que não é inteiro.
    """
    from irisauth.data import layout

    value = app_settings(cfg)["fold"] if fold is None else fold
    return layout.check_fold(cfg, value)


def app_dir(cfg) -> Path:
    """``<artifacts>/app``: arquivos de trabalho da aplicação (repositório de templates)."""
    return Path(cfg.paths.artifacts) / "app"


def app_store_path(cfg) -> Path:
    """Caminho absoluto do repositório de templates usado pela aplicação.

    É separado do repositório do perfil (``e2.protection.store``) para que a
    demonstração nunca interfira nos arquivos do experimento E2.
    """
    value = Path(str(app_settings(cfg)["store"])).expanduser()
    return value if value.is_absolute() else Path(cfg.paths.artifacts) / value
