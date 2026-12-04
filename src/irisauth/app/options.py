"""Opções de partida da aplicação (perfil, fold, porta do nó, dispositivo).

A aplicação é um script do Streamlit e pode ser iniciada de três formas; as opções
chegam por argumentos do script ou por variáveis de ambiente:

    python -m irisauth.app --config configs/smoke.yaml                 # lançador (recomendado)
    streamlit run src/irisauth/app/main.py -- --config configs/smoke.yaml
    IRISAUTH_APP_CONFIG=configs/smoke.yaml streamlit run src/irisauth/app/main.py

Precedência: argumentos do script > variáveis de ambiente > seção ``app`` do perfil.
Os argumentos só são lidos quando o processo foi iniciado pelo ``streamlit run``
deste script (em testes com ``AppTest`` o ``sys.argv`` pertence ao pytest).

A repetição é o FOLD da validação cruzada por indivíduo (``--fold K`` ou
``IRISAUTH_APP_FOLD``, com ``K`` de 0 a ``n_folds - 1``; não é a semente do fold). As formas
do esquema antigo (``--seed`` e ``IRISAUTH_APP_SEED``) são recusadas com mensagem clara.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

__all__ = [
    "ENV_CONFIG",
    "ENV_FOLD",
    "ENV_OLD_SEED",
    "ENV_NODE_PORT",
    "ENV_DEVICE",
    "ENV_OPERATING_POINT",
    "DEVICES",
    "MAIN_SCRIPT",
    "AppOptions",
    "OptionsError",
    "refuse_old_seed",
    "add_runtime_arguments",
    "resolve_options",
]

ENV_CONFIG = "IRISAUTH_APP_CONFIG"
ENV_FOLD = "IRISAUTH_APP_FOLD"
#: Variável do esquema antigo (repetição por semente): recusada.
ENV_OLD_SEED = "IRISAUTH_APP_SEED"
ENV_NODE_PORT = "IRISAUTH_APP_NODE_PORT"
ENV_DEVICE = "IRISAUTH_APP_DEVICE"
ENV_OPERATING_POINT = "IRISAUTH_APP_OPERATING_POINT"

DEVICES = ("auto", "cpu", "gpu")

#: Script executado pelo ``streamlit run``.
MAIN_SCRIPT = Path(__file__).resolve().with_name("main.py")


class OptionsError(ValueError):
    """Opções de partida ausentes ou inválidas (mensagem pronta para a interface)."""


@dataclass(frozen=True)
class AppOptions:
    """Opções de partida já validadas.

    Attributes:
        config_path: arquivo YAML do perfil (absoluto).
        fold: índice do fold cujo modelo é carregado (``None`` = ``app.fold``, padrão 0).
        node_port: porta do nó Hardhat (``None`` = ``app.node_port``).
        device: dispositivo do TensorFlow (``None`` = ``app.device`` ou ``runtime.device``).
        operating_point: ponto de operação inicial (``None`` = ``app.operating_point``).
    """

    config_path: Path
    fold: int | None = None
    node_port: int | None = None
    device: str | None = None
    operating_point: str | None = None

    def to_env(self) -> dict[str, str]:
        """Variáveis de ambiente equivalentes (usadas pelo lançador)."""
        env = {ENV_CONFIG: str(self.config_path)}
        if self.fold is not None:
            env[ENV_FOLD] = str(self.fold)
        if self.node_port is not None:
            env[ENV_NODE_PORT] = str(self.node_port)
        if self.device is not None:
            env[ENV_DEVICE] = self.device
        if self.operating_point is not None:
            env[ENV_OPERATING_POINT] = self.operating_point
        return env

    def to_script_args(self) -> list[str]:
        """Argumentos equivalentes para ``streamlit run main.py -- <argumentos>``."""
        args = ["--config", str(self.config_path)]
        if self.fold is not None:
            args += ["--fold", str(self.fold)]
        if self.node_port is not None:
            args += ["--node-port", str(self.node_port)]
        if self.device is not None:
            args += ["--device", self.device]
        if self.operating_point is not None:
            args += ["--operating-point", self.operating_point]
        return args


def add_runtime_arguments(parser: argparse.ArgumentParser, config_required: bool = False) -> None:
    """Acrescenta ao parser as opções comuns ao script e ao lançador."""
    parser.add_argument(
        "--config", required=config_required, type=Path,
        help="arquivo YAML do perfil (configs/smoke.yaml ou configs/full.yaml)",
    )
    parser.add_argument(
        "--fold", type=int,
        help="índice do fold cujo modelo será carregado (0 a n_folds - 1; padrão: app.fold = 0); NÃO é a semente "
             "do fold. Os usuários de demonstração vêm do bloco de teste desse fold",
    )
    # Opção do esquema antigo: aceita só para ser recusada com uma mensagem clara.
    parser.add_argument("--seed", dest="old_seed", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--node-port", type=int, help="porta do nó Hardhat local (padrão: app.node_port)")
    parser.add_argument(
        "--device", choices=DEVICES, help="dispositivo do TensorFlow (padrão: app.device ou runtime.device)",
    )
    parser.add_argument(
        "--operating-point",
        help="ponto de operação inicial do limiar: eer, fmr_0.01 ou fmr_0.001 (padrão: e2.mvp.operating_point)",
    )


def _started_by_streamlit(argv: Sequence[str]) -> bool:
    """Indica se ``argv`` é o do ``streamlit run`` deste script (e não o do pytest, por exemplo)."""
    if not argv:
        return False
    try:
        return Path(argv[0]).resolve() == MAIN_SCRIPT
    except OSError:
        return False


def _integer(value: str | None, name: str) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(str(value).strip())
    except ValueError as exc:
        raise OptionsError(f"{name} deve ser um número inteiro (recebido: {value!r})") from exc


def refuse_old_seed(old_seed: object | None, environ: Mapping[str, str] | None = None) -> None:
    """Recusa a forma antiga de escolher a repetição (``--seed`` / ``IRISAUTH_APP_SEED``).

    A repetição agora é o fold; a semente do fold é derivada do protocolo
    (``protocol.fold_seeds``) e nunca escolhida na partida.

    Raises:
        OptionsError: se a opção ou a variável antiga foi dada.
    """
    environ = os.environ if environ is None else environ
    given = None
    if old_seed is not None:
        given = "--seed"
    elif str(environ.get(ENV_OLD_SEED) or "").strip():
        given = ENV_OLD_SEED
    if given:
        raise OptionsError(
            f"{given} é do esquema antigo (repetições por semente). A repetição agora é o fold: use --fold K "
            f"(ou {ENV_FOLD}), com K de 0 a n_folds - 1 (padrão: app.fold = 0). K é o índice do fold, não a "
            "semente."
        )


def resolve_options(
    argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None
) -> AppOptions:
    """Determina as opções de partida a partir dos argumentos do script e do ambiente.

    Args:
        argv: lista no formato de ``sys.argv`` (padrão: o próprio ``sys.argv``). Só é lida
            se o primeiro item for este script (processo iniciado pelo ``streamlit run``).
        environ: variáveis de ambiente (padrão: ``os.environ``).

    Raises:
        OptionsError: sem perfil definido, perfil inexistente ou valor inválido.
    """
    argv = list(sys.argv if argv is None else argv)
    environ = os.environ if environ is None else environ

    parsed = argparse.Namespace(
        config=None, fold=None, old_seed=None, node_port=None, device=None, operating_point=None,
    )
    if _started_by_streamlit(argv):
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        add_runtime_arguments(parser)
        parsed, _unknown = parser.parse_known_args(argv[1:])

    config = parsed.config or environ.get(ENV_CONFIG)
    if not config:
        raise OptionsError(
            "Nenhum perfil informado. Inicie a aplicação com "
            "`python -m irisauth.app --config configs/smoke.yaml` (ou defina a variável "
            f"{ENV_CONFIG})."
        )
    config_path = Path(str(config)).expanduser().resolve()
    if not config_path.is_file():
        raise OptionsError(f"arquivo de configuração não encontrado: {config_path}")

    refuse_old_seed(parsed.old_seed, environ)
    fold = parsed.fold if parsed.fold is not None else _integer(environ.get(ENV_FOLD), ENV_FOLD)
    if fold is not None and fold < 0:
        raise OptionsError(f"fold inválido: {fold} (esperado o índice do fold, de 0 a n_folds - 1)")
    node_port = (
        parsed.node_port if parsed.node_port is not None else _integer(environ.get(ENV_NODE_PORT), ENV_NODE_PORT)
    )
    if node_port is not None and not 1 <= node_port <= 65535:
        raise OptionsError(f"porta do nó inválida: {node_port}")
    device = parsed.device or environ.get(ENV_DEVICE) or None
    if device is not None:
        device = device.strip().lower()
        if device not in DEVICES:
            raise OptionsError(f"dispositivo inválido: {device!r} (use {', '.join(DEVICES)})")
    operating_point = parsed.operating_point or environ.get(ENV_OPERATING_POINT) or None
    return AppOptions(
        config_path=config_path, fold=fold, node_port=node_port, device=device,
        operating_point=operating_point.strip() if operating_point else None,
    )
