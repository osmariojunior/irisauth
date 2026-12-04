"""Carregamento da configuração e preparação do ambiente de execução.

Todos os módulos recebem ``--config <yaml>`` e obtêm caminhos e parâmetros
exclusivamente daqui. Um arquivo de perfil (``configs/smoke.yaml`` ou
``configs/full.yaml``) declara ``_base_: base.yaml`` e sobrepõe apenas o que muda.

Exemplo:
    from irisauth.config import load_config
    cfg = load_config("configs/smoke.yaml")
    cfg.paths.raw            # Path absoluto
    cfg.protocol.folds       # [0, 1, 2, 3, 4]  (folds a executar)
    cfg.protocol.cv.n_folds  # 5
    cfg.e1.delta_eer_pp      # 1.0
"""
from __future__ import annotations

import copy
import importlib.util
import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

__all__ = [
    "Config",
    "load_config",
    "resolve_path",
    "setup_logging",
    "configure_tensorflow",
    "environment_report",
    "add_config_argument",
    "cli_errors",
    "PROJECT_ROOT",
]

BASE_KEY = "_base_"
REQUIRED_SECTIONS = (
    "paths", "datasets", "protocol", "preprocess", "runtime",
    "model", "train", "arcface", "e1", "e2", "e3", "chain", "app",
)
REQUIRED_PATHS = ("raw", "manifests", "splits", "pairs", "artifacts", "results")
# Nome de variante (chave de topo opcional ``variant``): só minúsculas, dígitos e sublinhado.
VARIANT_RE = re.compile(r"[a-z0-9_]+")
# Nomes de sistema que uma variante não pode usar: o do tratamento principal e os do open-iris
# (os escores do sistema B nunca se duplicam por variante; ver irisauth.data.layout.scores_path).
RESERVED_VARIANT_NAMES = ("cnn", "openiris")


def _find_project_root(start: Path) -> Path | None:
    """Sobe a partir de `start` até encontrar um diretório com pyproject.toml."""
    for parent in [start, *start.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    return None


# Raiz do repositório inferida a partir da localização do pacote (src/irisauth/).
PROJECT_ROOT: Path = _find_project_root(Path(__file__).resolve().parent) or Path(__file__).resolve().parents[2]


class Config(dict):
    """Dicionário com acesso por atributo (``cfg.paths.raw``) e por chave.

    Dicionários aninhados também viram ``Config``. Chaves inexistentes geram
    ``AttributeError`` com o caminho completo, para que um erro de digitação no
    YAML não passe despercebido.
    """

    def __init__(self, data: Mapping[str, Any] | None = None, _name: str = "cfg"):
        super().__init__()
        object.__setattr__(self, "_name", _name)
        for key, value in (data or {}).items():
            self[key] = value

    @staticmethod
    def _wrap(value: Any, name: str) -> Any:
        if isinstance(value, Config):
            return value
        if isinstance(value, Mapping):
            return Config(value, _name=name)
        return value

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, self._wrap(value, f"{self._name}.{key}"))

    def __getattr__(self, key: str) -> Any:
        if key.startswith("__"):
            raise AttributeError(key)
        try:
            return self[key]
        except KeyError:
            raise AttributeError(
                f"chave de configuração inexistente: {self._name}.{key} "
                f"(disponíveis: {', '.join(map(str, self.keys()))})"
            ) from None

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __deepcopy__(self, memo: dict) -> "Config":
        return Config(copy.deepcopy(dict(self), memo), _name=self._name)

    def __reduce__(self):
        return (Config, (self.to_dict(), self._name))

    def to_dict(self, stringify_paths: bool = False) -> dict:
        """Converte para dicionário simples (opcionalmente com Paths como str)."""
        out: dict = {}
        for key, value in self.items():
            if isinstance(value, Config):
                out[key] = value.to_dict(stringify_paths)
            elif isinstance(value, Path) and stringify_paths:
                out[key] = str(value)
            else:
                out[key] = copy.deepcopy(value)
        return out


def _deep_merge(base: dict, override: Mapping[str, Any]) -> dict:
    """Mescla `override` sobre `base` (dicionários recursivamente; o resto substitui)."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(dict(out[key]), value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml_with_bases(path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"ciclo de herança de configuração em {path}")
    if not path.is_file():
        raise FileNotFoundError(f"arquivo de configuração não encontrado: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a raiz do YAML deve ser um mapeamento")
    bases = data.pop(BASE_KEY, None)
    if bases is None:
        return data
    if isinstance(bases, (str, os.PathLike)):
        bases = [bases]
    merged: dict = {}
    for base in bases:
        base_path = Path(base)
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        merged = _deep_merge(merged, _read_yaml_with_bases(base_path, _seen + (path,)))
    return _deep_merge(merged, data)


def _is_int(value: Any) -> bool:
    """Inteiro de verdade (``bool`` é subclasse de ``int`` no Python e não serve)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_protocol(proto: Any, path: Path) -> None:
    """Valida a validação cruzada por indivíduo: ``protocol.cv``, ``protocol.folds`` e ``protocol.fold_seeds``.

    A repetição do experimento é o FOLD (inteiro de 0 a ``n_folds - 1``). As chaves do esquema
    antigo (``protocol.seeds`` e ``protocol.split``) são recusadas com mensagem clara, em vez de
    ignoradas: um perfil que ainda as traz descreve outro protocolo.
    """
    if not isinstance(proto, Mapping):
        raise ValueError(f"{path}: a seção protocol deve ser um mapeamento")
    old = [key for key in ("seeds", "split") if key in proto]
    if old:
        raise ValueError(
            f"{path}: protocol.{' e protocol.'.join(old)} pertence(m) ao esquema antigo (repetições por semente). "
            "A repetição agora é o fold: use protocol.cv {dataset, n_folds, partition_seed, val_subjects}, "
            "protocol.folds e protocol.fold_seeds (ver configs/base.yaml)."
        )
    cv = proto.get("cv")
    if not isinstance(cv, Mapping):
        raise ValueError(
            f"{path}: protocol.cv ausente; esperado {{dataset, n_folds, partition_seed, val_subjects}}"
        )
    if cv.get("dataset") != "thousand":
        raise ValueError(f"{path}: protocol.cv.dataset suportado: thousand")
    n_folds = cv.get("n_folds")
    if not _is_int(n_folds) or n_folds < 2:
        raise ValueError(f"{path}: protocol.cv.n_folds deve ser um inteiro >= 2")
    if not _is_int(cv.get("partition_seed")) or cv["partition_seed"] < 0:
        raise ValueError(f"{path}: protocol.cv.partition_seed deve ser um inteiro >= 0")
    # O limite superior (menor que o desenvolvimento de cada fold) depende do número de indivíduos
    # do manifesto e é conferido em irisauth.data.splits.make_folds.
    if not _is_int(cv.get("val_subjects")) or cv["val_subjects"] < 1:
        raise ValueError(f"{path}: protocol.cv.val_subjects deve ser um inteiro positivo")
    folds = proto.get("folds")
    if not isinstance(folds, list) or not folds or not all(_is_int(f) for f in folds):
        raise ValueError(f"{path}: protocol.folds deve ser uma lista não vazia de inteiros (folds a executar)")
    if len(set(folds)) != len(folds):
        raise ValueError(f"{path}: protocol.folds tem folds repetidos: {folds}")
    outside = [f for f in folds if not 0 <= f < n_folds]
    if outside:
        raise ValueError(
            f"{path}: protocol.folds tem folds fora de 0..{n_folds - 1} (protocol.cv.n_folds = {n_folds}): {outside}"
        )
    fold_seeds = proto.get("fold_seeds")
    if not isinstance(fold_seeds, list) or not all(_is_int(s) and s >= 0 for s in fold_seeds):
        raise ValueError(f"{path}: protocol.fold_seeds deve ser uma lista de inteiros >= 0 (uma semente por fold)")
    if len(fold_seeds) != n_folds:
        raise ValueError(
            f"{path}: protocol.fold_seeds tem {len(fold_seeds)} sementes, mas protocol.cv.n_folds = {n_folds} "
            "(o fold k usa fold_seeds[k])"
        )
    if len(set(fold_seeds)) != len(fold_seeds):
        raise ValueError(f"{path}: protocol.fold_seeds deve ter sementes distintas: {fold_seeds}")


def _validate_variant(variant: Any, path: Path) -> None:
    """Valida a chave de topo opcional ``variant`` (ausente ou ``null`` = tratamento principal)."""
    if variant is None:
        return
    if not isinstance(variant, str) or VARIANT_RE.fullmatch(variant) is None:
        raise ValueError(f"{path}: variant deve ser texto no padrão [a-z0-9_]+ (ou null); recebido {variant!r}")
    if variant in RESERVED_VARIANT_NAMES or variant.startswith("openiris"):
        raise ValueError(
            f"{path}: variant {variant!r} é um nome reservado (sistema principal 'cnn' e sistemas do open-iris)"
        )


def _validate(data: dict, path: Path) -> None:
    missing = [s for s in REQUIRED_SECTIONS if s not in data]
    if missing:
        raise ValueError(f"{path}: seções obrigatórias ausentes: {missing}")
    missing_paths = [p for p in REQUIRED_PATHS if p not in data["paths"]]
    if missing_paths:
        raise ValueError(f"{path}: caminhos obrigatórios ausentes em paths: {missing_paths}")
    _validate_protocol(data["protocol"], path)
    _validate_variant(data.get("variant"), path)
    proto = data["protocol"]
    if proto.get("impostor_rule") != "exclude_same_subject":
        raise ValueError(f"{path}: protocol.impostor_rule suportado: exclude_same_subject")
    pre = data["preprocess"]
    for key in ("height", "width"):
        if not isinstance(pre.get(key), int) or pre[key] <= 0:
            raise ValueError(f"{path}: preprocess.{key} deve ser um inteiro positivo")
    if not 0 <= int(pre.get("pad_value", -1)) <= 255:
        raise ValueError(f"{path}: preprocess.pad_value deve estar em [0, 255]")


def load_config(path: str | os.PathLike, overrides: Mapping[str, Any] | None = None) -> Config:
    """Carrega um YAML de configuração (com herança ``_base_``) e resolve os caminhos.

    Args:
        path: arquivo do perfil (ex.: ``configs/smoke.yaml``).
        overrides: dicionário aninhado aplicado por cima do YAML (útil em testes).

    Returns:
        ``Config`` com acesso por atributo. Todas as entradas de ``paths`` são
        ``Path`` absolutos, resolvidos a partir da raiz do projeto. Chaves extras:
        ``project_root`` (Path), ``config_path`` (Path), ``profile`` (str) e
        ``variant`` (``None`` no tratamento principal; ver ``irisauth.data.layout.variant``).

    A raiz do projeto é, nesta ordem: a chave ``project_root`` do YAML, a variável
    de ambiente ``IRISAUTH_ROOT``, o ancestral do arquivo de configuração que
    contém ``pyproject.toml`` ou a raiz inferida a partir do pacote instalado.
    """
    cfg_path = Path(path).expanduser().resolve()
    data = _read_yaml_with_bases(cfg_path)
    if overrides:
        data = _deep_merge(data, overrides)
    _validate(data, cfg_path)

    root_value = data.get("project_root") or os.environ.get("IRISAUTH_ROOT")
    if root_value:
        root = Path(root_value).expanduser().resolve()
    else:
        root = _find_project_root(cfg_path.parent) or PROJECT_ROOT

    data["paths"] = {
        key: (Path(value).expanduser() if Path(value).expanduser().is_absolute() else root / value).resolve()
        for key, value in data["paths"].items()
    }
    data["project_root"] = root
    data["config_path"] = cfg_path
    data.setdefault("profile", cfg_path.stem)
    data.setdefault("variant", None)
    return Config(data)


def resolve_path(cfg: Config, value: str | os.PathLike) -> Path:
    """Resolve um caminho relativo à raiz do projeto (absolutos ficam como estão)."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else (Path(cfg.project_root) / p).resolve()


def add_config_argument(parser) -> None:
    """Adiciona o argumento padrão ``--config`` a um ``argparse.ArgumentParser``."""
    parser.add_argument(
        "--config", required=True, type=Path,
        help="arquivo YAML do perfil (configs/smoke.yaml ou configs/full.yaml)",
    )


def cli_errors(main):
    """Decorador para ``main(argv)`` de CLIs: erros esperados viram mensagem curta e código 1.

    Erros de dados/protocolo (arquivo ausente, configuração inconsistente, recusa
    de sobrescrever) são reportados sem traceback; defina ``IRISAUTH_DEBUG=1``
    para ver o traceback completo.
    """
    import functools
    import sys

    @functools.wraps(main)
    def wrapper(argv=None):
        try:
            return main(argv)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            if os.environ.get("IRISAUTH_DEBUG"):
                raise
            print(f"ERRO: {exc}", file=sys.stderr)
            return 1

    return wrapper


def setup_logging(level: str | int = "INFO", logfile: str | os.PathLike | None = None) -> logging.Logger:
    """Configura o log (console e, opcionalmente, arquivo) e devolve o logger ``irisauth``."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if logfile is not None:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("irisauth")


def configure_tensorflow(
    cfg: Config | None = None,
    device: str | None = None,
    mixed_precision: bool | None = None,
    seed: int | None = None,
) -> dict:
    """Seleciona o dispositivo do TensorFlow, a política de precisão e a semente.

    DEVE ser chamada antes de qualquer operação do TensorFlow no processo (a
    visibilidade da GPU não pode mudar depois que o runtime é inicializado).

    Precedência do dispositivo: argumento ``device`` > variável de ambiente
    ``IRISAUTH_DEVICE`` > ``cfg.runtime.device`` > ``"auto"``.
        "auto": usa a GPU (Metal) se existir, senão CPU;
        "gpu":  exige a GPU e falha se não houver;
        "cpu":  esconde a GPU.

    Returns:
        dicionário com ``device`` ("gpu" ou "cpu"), ``gpus``, ``mixed_precision``,
        ``policy``, ``seed`` e versões, pronto para ser gravado junto aos resultados.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    import keras

    runtime = cfg.runtime if cfg is not None and "runtime" in cfg else {}
    choice = (device or os.environ.get("IRISAUTH_DEVICE") or runtime.get("device") or "auto").lower()
    if choice not in {"auto", "cpu", "gpu"}:
        raise ValueError(f"dispositivo inválido: {choice!r} (use auto, cpu ou gpu)")

    gpus = tf.config.list_physical_devices("GPU")
    if choice == "gpu" and not gpus:
        raise RuntimeError("device=gpu, mas o TensorFlow não enxerga nenhuma GPU (tensorflow-metal instalado?)")
    if choice == "cpu" or not gpus:
        tf.config.set_visible_devices([], "GPU")
        used = "cpu"
    else:
        used = "gpu"
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except (RuntimeError, ValueError):
                pass

    if mixed_precision is None:
        mixed_precision = bool(runtime.get("mixed_precision", False))
    keras.mixed_precision.set_global_policy("mixed_float16" if mixed_precision else "float32")
    if seed is not None:
        keras.utils.set_random_seed(int(seed))

    return {
        "device": used,
        "device_requested": choice,
        "gpus": [g.name for g in gpus],
        "mixed_precision": bool(mixed_precision),
        "policy": keras.mixed_precision.global_policy().name,
        "seed": seed,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
    }


def environment_report(output: str | os.PathLike | None = None, include_tensorflow: bool = True) -> dict:
    """Devolve (e opcionalmente grava em JSON) o relatório de ambiente.

    Atalho para ``scripts/env_report.py``; os experimentos chamam esta função
    para guardar hardware, SO e versões das bibliotecas ao lado dos resultados.
    """
    import json

    # Numa cópia congelada (scripts/run_frozen.sh), usa o script da própria cópia, não o do repositório.
    code_dir = os.environ.get("IRISAUTH_CODE_DIR")
    script = (Path(code_dir) if code_dir else PROJECT_ROOT) / "scripts" / "env_report.py"
    if not script.is_file():
        script = PROJECT_ROOT / "scripts" / "env_report.py"
    spec = importlib.util.spec_from_file_location("irisauth_env_report", script)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"não foi possível carregar {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.collect(include_tensorflow=include_tensorflow)
    if output is not None:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def iter_sections(cfg: Config) -> Iterable[str]:
    """Nomes das seções de primeiro nível (auxiliar para depuração)."""
    return list(cfg.keys())


def _main(argv: list[str] | None = None) -> int:
    """CLI de inspeção: imprime a configuração efetiva de um perfil."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Imprime a configuração efetiva (após herança) de um perfil.")
    add_config_argument(parser)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    print(json.dumps(cfg.to_dict(stringify_paths=True), indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
