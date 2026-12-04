"""Leitura da seção ``e2`` da configuração (MVP e experimento E2) e caminhos derivados.

Os valores padrão abaixo espelham ``configs/base.yaml``; existem aqui para que o
MVP e o experimento funcionem com perfis que ainda não tenham todas as chaves.
As chaves de ``e2.protection`` pertencem a ``irisauth.protection.settings``.

As METAS (``e2.targets``) são PROPOSTAS a confirmar antes da
execução no perfil completo (seção 4.4 do roteiro: "métricas descritivas, com
metas fixadas antes da execução").
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "DEFAULTS",
    "e2_settings",
    "mvp_fold",
    "results_dir",
    "work_dir",
    "mvp_dir",
    "experiment_port",
    "is_smoke",
    "SMOKE_NOTICE",
]

#: Aviso obrigatório em toda saída gerada fora do perfil completo.
SMOKE_NOTICE = (
    "ATENÇÃO: perfil de fumaça (dados SINTÉTICOS). Estes números verificam apenas o "
    "encanamento do código e NÃO são resultados experimentais."
)

DEFAULTS: dict[str, Any] = {
    "biohash_bits": 128,
    "delta2_eer_pp": 1.0,
    # (i) desempenho protegido x não protegido
    "n_boot": 1000,
    "ci_level": 0.95,
    "bootstrap_seed": 20261215,
    "fmr_targets": [0.01, 0.001],
    "nan_policy": "reject",
    "aggregate_modes": ["independent", "joint"],
    "bits_sweep": [16, 32, 64, 96, 128],
    "det_max_points": 4000,
    # (ii) desvinculação
    "unlinkability": {"omega": 1.0, "n_bins": None},
    # MVP: ponto de operação do limiar protegido e fold cujo modelo o MVP carrega por padrão
    "mvp": {"operating_point": "fmr_0.001", "threshold_scenario": "stolen", "fold": 0},
    # nó EVM local exclusivo do experimento (o MVP interativo usa chain.rpc_url)
    "node_port": 8546,
    # (iii), (iv) e (v): ciclo de vida pela cadeia (seed é somada à semente do fold)
    "lifecycle": {"n_users": 200, "warmup_users": 5, "seed": 20261215},
    # (vi) vazão sob carga sintética
    "throughput": {
        "n_tx": 1000,
        "repetitions": 3,
        "workers": 4,
        "interval": True,
        "interval_block_time_ms": 1000,
        "operations": ["registerTemplate", "logVerification"],
    },
    # METAS PROPOSTAS (a confirmar antes da execução completa)
    "targets": {
        "status": "proposta",
        "d_sys_max": 0.10,
        "revoked_rejected_rate_min": 1.0,
        "contract_rejects_stale_rate_min": 1.0,
        "old_token_rejected_rate_min": 0.99,
        "reissued_accept_rate_min": 0.95,
        "verify_median_ms_max": 200.0,
        "verify_p95_ms_max": 500.0,
        "enroll_p95_ms_max": 500.0,
        "gas_max": {
            "registerTemplate": 100000,
            "logVerification": 40000,
            "revokeTemplate": 40000,
            "reissueTemplate": 70000,
        },
        "throughput_sequential_tps_min": 50.0,
    },
}


def _merge(base: dict, override: Mapping[str, Any]) -> dict:
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value) if isinstance(value, (dict, list)) else value
    return base


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def e2_settings(cfg) -> dict:
    """Seção ``e2`` completa (padrões + valores do perfil), como dicionário comum."""
    settings = copy.deepcopy(DEFAULTS)
    section = cfg.get("e2", {}) if cfg is not None else {}
    _merge(settings, _plain(section or {}))
    return settings


def is_smoke(cfg) -> bool:
    """Indica se o perfil NÃO é o completo (qualquer número gerado é só verificação)."""
    return str(cfg.get("profile", "")) != "full"


def mvp_fold(cfg) -> int:
    """Fold cujo modelo o MVP (linha de comando e calibração avulsa) usa por padrão: ``e2.mvp.fold``.

    O padrão é o fold 0; os usuários de demonstração vêm do bloco de TESTE desse fold
    (indivíduos que o modelo nunca viu). Confere que o valor é um índice de fold válido
    (``irisauth.data.layout.check_fold``), não uma semente.
    """
    from irisauth.data import layout

    value = e2_settings(cfg)["mvp"].get("fold", 0)
    return layout.check_fold(cfg, 0 if value is None else value)


def results_dir(cfg) -> Path:
    """``<results>/e2``: tabelas, figuras e relatórios do experimento.

    Com variante do sistema A (``cfg.variant``): ``<results>/e2_variantes/<variante>``, para que
    os resultados de uma variante nunca se misturem com os do tratamento principal.
    """
    from irisauth.data import layout

    name = layout.variant(cfg)
    return Path(cfg.paths.results) / "e2" if name is None else Path(cfg.paths.results) / "e2_variantes" / name


def work_dir(cfg) -> Path:
    """``<artifacts>/e2``: repositórios temporários do experimento e estado do MVP.

    Os escores protegidos ficam em ``irisauth.protection.settings.protected_scores_dir``.
    """
    return Path(cfg.paths.artifacts) / "e2"


def mvp_dir(cfg) -> Path:
    """``<artifacts>/e2/mvp``: estado do nó local e implantações usadas pelo MVP."""
    return work_dir(cfg) / "mvp"


def experiment_port(cfg) -> int:
    """Porta do nó EVM local usado SOMENTE pelo experimento E2 (``e2.node_port``)."""
    return int(e2_settings(cfg)["node_port"])
