"""MVP do experimento E2: autenticação por íris com template cancelável e blockchain.

Fluxo: imagem -> CNN (embedding) -> BioHashing com o token do usuário -> template
protegido, cifrado e guardado FORA da cadeia; na cadeia, apenas o compromisso
(hash com salt), o estado (ativo/revogado), a versão e a trilha de auditoria.

Módulos:
    service     ``IrisAuthService``: enroll, verify, revoke, reissue e audit.
    thresholds  limiar do escore protegido, calibrado nos dados de validação.
    runtime     nó Hardhat local e implantação do contrato (efêmero ou em segundo plano).
    cli         linha de comando (``python -m irisauth.mvp.cli --config <yaml> <comando>``).
    settings    leitura da seção ``e2`` da configuração e caminhos derivados.

Os nomes abaixo são importados sob demanda, para que ``import irisauth.mvp`` não
carregue web3 nem TensorFlow. Ver ``README.md`` nesta pasta.
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    "IrisAuthService": "service",
    "EnrollResult": "service",
    "VerifyResult": "service",
    "RevokeResult": "service",
    "AuditResult": "service",
    "MvpError": "service",
    "AlreadyEnrolledError": "service",
    "NotEnrolledError": "service",
    "NotActiveError": "service",
    "REASONS": "service",
    "calibrate": "thresholds",
    "operating_threshold": "thresholds",
    "local_chain": "runtime",
    "e2_settings": "settings",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])
