"""Blockchain como núcleo de confiança e auditoria do MVP (experimento E2).

- ``irisauth.chain.node``: nó EVM local do Hardhat com ciclo de vida controlado.
- ``irisauth.chain.client``: cliente web3.py do contrato ``IrisRegistry``.

O contrato (``blockchain/contracts/IrisRegistry.sol``) guarda somente hash do template,
estado, versão e eventos; nenhum dado biométrico ou pessoal vai para a cadeia.
Ver ``docs/contrato.md``.

Os nomes abaixo são reexportados sob demanda (``from irisauth.chain import HardhatNode,
IrisRegistryClient``): o web3.py só é importado quando algo do cliente é usado.
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    # irisauth.chain.client
    "OPERATIONS": "client",
    "STATUS_NAMES": "client",
    "BatchResult": "client",
    "ChainError": "client",
    "ContractRevert": "client",
    "IrisRegistryClient": "client",
    "Record": "client",
    "TransactionTimeout": "client",
    "TxResult": "client",
    "deployment_path_from_config": "client",
    "ensure_compiled": "client",
    "load_artifact": "client",
    "make_template_hash": "client",
    "make_user_id": "client",
    "to_bytes32": "client",
    "to_hex32": "client",
    # irisauth.chain.node
    "HardhatNode": "node",
    "NodeError": "node",
    "mine_blocks": "node",
    "node_from_config": "node",
    "node_modules_available": "node",
    "rpc_alive": "node",
    "set_automine": "node",
    "set_interval_mining": "node",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    """Importa o submódulo dono de ``name`` na primeira vez em que ele é pedido."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])
