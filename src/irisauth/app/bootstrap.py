"""Garante os pré-requisitos da demonstração: dados, modelo treinado, embeddings e calibração.

Uso:
    python -m irisauth.app.bootstrap --config configs/smoke.yaml [--fold 0] [--train] [--device cpu]

A repetição é o FOLD da validação cruzada por indivíduo (``--fold K``, ``K`` de 0 a
``n_folds - 1``; padrão ``app.fold`` = 0). ``K`` é o índice do fold, não a semente do fold.

Etapas (cada uma é pulada se a saída já existe e confere):

1. dados preparados (manifesto do Thousand, partição e pares de validação do fold);
2. modelo treinado do fold (``model.keras`` e ``model_meta.json``), conferido contra a
   configuração, a partição e os pares atuais (``assert_model_matches_partition``);
3. embeddings do Thousand (necessários para calibrar o limiar);
4. limiar protegido calibrado na validação (``protected_thresholds.json``);
5. Hardhat instalado e contrato compilado.

No perfil de FUMAÇA (o que tem a seção ``synthetic``), o que faltar é gerado aqui: dados
sintéticos, treino rápido do modelo (cerca de dez minutos nesta máquina) e embeddings; um
modelo de fumaça que não confere com a partição atual é treinado de novo (``--force``). No
perfil COMPLETO nada demorado é disparado sem pedido: se o modelo não existe, o comando
termina com a instrução de treino, a menos que ``--train`` seja dado; um modelo que não
confere com a partição NUNCA é retreinado daqui (o comando termina com a explicação). A
preparação dos dados reais também é só indicada (``python -m irisauth.data.prepare``).

Os passos demorados rodam como subprocessos dos CLIs dos próprios módulos, com a saída no
terminal; nada aqui duplica a lógica deles.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import Callable, Sequence

from irisauth.app.options import DEVICES, refuse_old_seed
from irisauth.app.settings import app_fold
from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging

__all__ = ["ensure_ready", "main", "run_module"]

log = logging.getLogger("irisauth.app.bootstrap")

Runner = Callable[[Sequence[str]], None]


def run_module(arguments: Sequence[str], cwd: Path | None = None) -> None:
    """Executa ``python -m <argumentos>`` com a saída no terminal; falha se o código não for 0."""
    command = [sys.executable, "-m", *arguments]
    print("+ " + " ".join(command), flush=True)
    done = subprocess.run(command, cwd=str(cwd) if cwd else None, stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        raise RuntimeError(f"o comando `{' '.join(command)}` terminou com o código {done.returncode}")


def _is_synthetic_profile(cfg) -> bool:
    """Perfil de fumaça: tem a seção ``synthetic`` (os dados podem ser gerados aqui)."""
    return "synthetic" in cfg and bool(cfg.get("synthetic"))


def _ensure_data(cfg, fold: int, run: Runner) -> str:
    from irisauth.data import manifest_path, pairs_path, split_path, thousand_pairset_name

    needed = [
        manifest_path(cfg, "thousand"),
        split_path(cfg, fold),
        pairs_path(cfg, thousand_pairset_name("val", fold)),
    ]
    missing = [path for path in needed if not path.is_file()]
    if not missing:
        return "dados já preparados"
    if not _is_synthetic_profile(cfg):
        raise FileNotFoundError(
            f"dados não preparados (falta {missing[0]}). Coloque o CASIA-IrisV4 em {cfg.paths.raw} "
            f"(ver data/README.md) e rode: python -m irisauth.data.prepare --config {cfg.config_path} --cache"
        )
    run(["irisauth.data.prepare", "--config", str(cfg.config_path), "--cache"])
    still = [path for path in needed if not path.is_file()]
    if still:
        raise RuntimeError(f"a preparação terminou, mas {still[0]} não foi gerado")
    return "dados sintéticos gerados e preparados"


def _partition_problem(cfg, fold: int) -> str | None:
    """``None`` se o modelo pronto do fold confere com a configuração, a partição e os pares atuais."""
    from irisauth.models.train import assert_model_matches_partition

    try:
        assert_model_matches_partition(cfg, fold)
    except (RuntimeError, ValueError, OSError) as exc:
        return str(exc)
    return None


def _ensure_model(cfg, fold: int, train: bool, device: str | None, run: Runner) -> str:
    from irisauth.data import e1_dir, rep_tag

    model_dir = e1_dir(cfg, fold)
    command = ["irisauth.models.train", "--config", str(cfg.config_path), "--fold", str(fold)]
    if device:
        command += ["--device", device]
    synthetic = _is_synthetic_profile(cfg)
    retrain = False
    if (model_dir / "model.keras").is_file() and (model_dir / "model_meta.json").is_file():
        problem = _partition_problem(cfg, fold)
        if problem is None:
            return f"modelo já treinado em {model_dir}"
        if not synthetic:
            # Dados reais: nunca retreinar (nem arquivar a tentativa anterior) a partir daqui.
            raise RuntimeError(
                f"o modelo do fold {fold} em {model_dir} não confere com a configuração e a partição atuais: "
                f"{problem}\nNo perfil completo a demonstração não retreina modelos. A aplicação ainda abre "
                "(com aviso) se a calibração do limiar já existir para este modelo."
            )
        log.warning("modelo de fumaça do fold %d não confere com a partição atual; treinando de novo: %s",
                    fold, problem)
        retrain = True
    elif not (train or synthetic):
        raise FileNotFoundError(
            f"modelo do fold {fold} não encontrado em {model_dir}. No perfil completo o treino leva "
            f"horas e não é disparado automaticamente. Treine com:\n"
            f"  nohup {sys.executable} -m {' '.join(command)} > treino_{rep_tag(fold)}.out 2>&1 &\n"
            "ou repita este comando com --train (em scripts/run_demo.sh: IRISAUTH_DEMO_TRAIN=1)."
        )
    if synthetic:
        print("Treinando o modelo de fumaça (dados sintéticos; cerca de dez minutos nesta máquina)...", flush=True)
    run(command + (["--force"] if retrain else []))
    if not (model_dir / "model.keras").is_file():
        raise RuntimeError(f"o treino terminou, mas {model_dir / 'model.keras'} não foi gerado")
    return "modelo de fumaça treinado de novo (não conferia com a partição)" if retrain else "modelo treinado agora"


def _ensure_calibration(cfg, fold: int, device: str | None, run: Runner) -> str:
    from irisauth.data import e1_dir
    from irisauth.mvp.thresholds import calibrate, thresholds_path

    try:
        calibrate(cfg, fold)
        return f"limiar calibrado ({thresholds_path(e1_dir(cfg, fold)).name})"
    except (FileNotFoundError, RuntimeError) as exc:
        # Embeddings ausentes ou de outro modelo: o CLI de extração os refaz quando não conferem.
        log.info("embeddings do Thousand precisam ser (re)gerados: %s", exc)
    command = ["irisauth.models.embed", "--config", str(cfg.config_path), "--fold", str(fold), "--dataset", "thousand"]
    if device:
        command += ["--device", device]
    run(command)
    calibrate(cfg, fold)
    return "embeddings do Thousand extraídos e limiar calibrado"


def _ensure_toolchain(cfg) -> str:
    from irisauth.chain.client import ChainError, ensure_compiled
    from irisauth.config import resolve_path
    from irisauth.mvp import runtime

    project = resolve_path(cfg, cfg.chain.get("project_dir", "blockchain"))
    if not runtime.chain_available():
        raise RuntimeError(
            f"Hardhat não instalado (ou `node` fora do PATH). Instale com: cd {project} && npm ci"
        )
    try:
        ensure_compiled(project)
    except ChainError as exc:
        raise RuntimeError(str(exc)) from exc
    return "Hardhat instalado e contrato compilado"


def ensure_ready(
    cfg, fold: int | None = None, train: bool = False, device: str | None = None, run: Runner | None = None,
) -> list[tuple[str, str]]:
    """Garante os pré-requisitos e devolve ``[(etapa, o que foi feito)]``.

    Args:
        cfg: configuração carregada.
        fold: índice do fold do modelo (padrão: ``app.fold`` = 0). Não é a semente do fold.
        train: permite treinar o modelo se ele faltar também no perfil completo.
        device: dispositivo do TensorFlow para treino e extração (``auto``, ``cpu``, ``gpu``).
        run: executor dos subprocessos (substituível em testes).

    Raises:
        FileNotFoundError, RuntimeError: pré-requisito ausente que não pode (ou não deve)
            ser resolvido automaticamente; a mensagem traz o comando a executar.
        ValueError: fold fora do protocolo.
    """
    chosen = app_fold(cfg, fold)
    runner: Runner = run if run is not None else (lambda arguments: run_module(arguments, Path(cfg.project_root)))
    return [
        ("Dados", _ensure_data(cfg, chosen, runner)),
        ("Modelo", _ensure_model(cfg, chosen, train, device, runner)),
        ("Limiar", _ensure_calibration(cfg, chosen, device, runner)),
        ("Cadeia", _ensure_toolchain(cfg)),
    ]


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m irisauth.app.bootstrap",
        description="Garante os pré-requisitos da demonstração: dados, modelo treinado, embeddings, limiar "
                    "calibrado e contrato compilado.",
    )
    add_config_argument(parser)
    parser.add_argument(
        "--fold", type=int,
        help="índice do fold cujo modelo a demonstração usa (0 a n_folds - 1; padrão: app.fold = 0); NÃO é a "
             "semente do fold",
    )
    # Opção do esquema antigo: aceita só para ser recusada com uma mensagem clara.
    parser.add_argument("--seed", dest="old_seed", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--train", action="store_true",
        help="treina o modelo se ele não existir, também no perfil completo (leva horas com dados reais)",
    )
    parser.add_argument("--device", choices=DEVICES, help="dispositivo do TensorFlow para treino e extração")
    args = parser.parse_args(argv)
    setup_logging("INFO")
    refuse_old_seed(args.old_seed)
    cfg = load_config(args.config)
    if _is_synthetic_profile(cfg):
        from irisauth.mvp.settings import SMOKE_NOTICE

        print(f"[{SMOKE_NOTICE}]", file=sys.stderr)
    steps = ensure_ready(cfg, fold=args.fold, train=args.train, device=args.device)
    for name, done in steps:
        print(f"{name}: {done}")
    print("Pré-requisitos da demonstração atendidos.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
