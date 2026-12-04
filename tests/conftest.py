"""Fixtures compartilhadas pelos testes.

``smoke_cfg`` entrega um perfil de fumaça MINIATURA, gerado em um diretório
temporário (dados sintéticos + manifestos + partições + pares), para que os
testes não dependam de data/smoke nem escrevam no repositório. Qualquer módulo
pode usá-la; ``smoke_cfg_path`` dá o caminho do YAML para testar CLIs
(``python -m irisauth.<módulo> --config <smoke_cfg_path>``).

A repetição é o FOLD: o perfil miniatura tem 5 folds (10 indivíduos: 6 de treino, 2 de
validação e 2 de teste por fold) e executa os folds 0 e 1. As sementes dos folds
(``protocol.fold_seeds`` = 11, 23, 37, 53, 71) diferem dos índices dos folds de propósito.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

from testnet_guard import no_real_secrets  # noqa: E402,F401 - fixture do vigia (pedido da etapa em testnet)


@pytest.fixture(autouse=True)
def _sem_segredos_reais(no_real_secrets):
    """Vale para a suíte inteira: nenhum teste lê ``secrets/testnet.env`` (ver ``tests/testnet_guard.py``)."""
    yield no_real_secrets


def write_tiny_profile(base_dir: Path) -> Path:
    """Escreve um YAML de fumaça miniatura com todos os caminhos dentro de ``base_dir``."""
    profile = {
        "_base_": str(REPO_ROOT / "configs" / "smoke.yaml"),
        "profile": "smoke",
        "paths": {
            "raw": str(base_dir / "data" / "raw"),
            "manifests": str(base_dir / "data" / "manifests"),
            "splits": str(base_dir / "data" / "splits"),
            "pairs": str(base_dir / "data" / "pairs"),
            "artifacts": str(base_dir / "artifacts"),
            "results": str(base_dir / "results"),
        },
        # 10 indivíduos em 5 folds: por fold 2 de teste, 2 de validação e 6 de treino. Dois folds
        # são executados. As sementes dos folds (herdadas da base: 11, 23, ...) diferem dos índices
        # dos folds de propósito: um código que use o fold como semente (ou o contrário) falha.
        "protocol": {
            "cv": {"n_folds": 5, "val_subjects": 2},
            "folds": [0, 1],
            "max_impostor_pairs": {
                "thousand_test": None, "thousand_val": None, "interval_all": 100, "lamp_all": None,
            },
        },
        "synthetic": {
            "seed": 20260928,
            "jpeg_quality": 90,
            "thousand": {"subjects": 10, "first_subject": 0, "images_per_class": 4, "width": 640, "height": 480},
            "interval": {"subjects": 4, "first_subject": 1, "images_per_class": 3, "width": 320, "height": 280},
            "lamp": {"subjects": 4, "first_subject": 1, "images_per_class": 3, "width": 640, "height": 480},
            "syn": {"classes": 4, "first_subject": 0, "images_per_class": 3, "width": 640, "height": 480},
        },
    }
    path = base_dir / "smoke_tiny.yaml"
    path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Raiz do repositório."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def smoke_cfg_path(tmp_path_factory) -> Path:
    """YAML do perfil de fumaça miniatura, já com dados sintéticos e preparação feitos."""
    from irisauth.config import load_config
    from irisauth.data import prepare

    base_dir = tmp_path_factory.mktemp("irisauth_smoke")
    path = write_tiny_profile(base_dir)
    prepare.prepare(load_config(path))
    return path


@pytest.fixture(scope="session")
def smoke_cfg(smoke_cfg_path):
    """Configuração carregada do perfil de fumaça miniatura (somente leitura)."""
    from irisauth.config import load_config

    return load_config(smoke_cfg_path)


@pytest.fixture()
def fresh_smoke_cfg(tmp_path):
    """Perfil de fumaça miniatura PRÓPRIO do teste (dados sintéticos e preparação em ``tmp_path``).

    Para testes que alteram dados brutos, manifestos, partições ou pares: ``smoke_cfg`` é
    compartilhado pela sessão inteira e é somente leitura.
    """
    from irisauth.config import load_config
    from irisauth.data import prepare

    path = write_tiny_profile(tmp_path)
    cfg = load_config(path)
    prepare.prepare(cfg)
    return cfg
