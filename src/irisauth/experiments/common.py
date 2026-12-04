"""Utilidades compartilhadas pelos experimentos (E1 e seguintes).

Reúne o que a execução (``e1_run``) e a análise (``e1_analysis``) precisam em
comum, para que os dois usem exatamente as mesmas definições:

* nomes dos sistemas e rótulos em português;
* parâmetros da seção ``e1`` da configuração, com valores padrão;
* identificação do perfil (fumaça x completo) e a trava que impede misturar
  saídas de perfis diferentes no mesmo diretório;
* leitura e gravação dos arquivos de escores (formato das convenções);
* cálculo das métricas de um conjunto de pares nas duas políticas de ``NaN``;
* gravação atômica de JSON/CSV e formatação de números e tabelas (Markdown e
  LaTeX) no padrão brasileiro (vírgula decimal).

Convenções do projeto (ver ``irisauth.metrics.biometric``): todo escore é uma
SIMILARIDADE (maior = mais provável ser a mesma íris), a decisão é ``aceitar se
escore >= limiar`` e ``NaN`` significa que a comparação não pôde ser feita.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from irisauth.data import layout

log = logging.getLogger(__name__)

__all__ = [
    "SYSTEM_A", "SYSTEM_B", "SYSTEMS", "SYSTEM_LABELS", "SYSTEM_SHORT", "DATASET_LABELS", "E1_DATASETS",
    "E1_DEFAULTS", "e1_settings", "e1_pairsets", "e1_results_dir", "fold_results_dir",
    "profile_info", "ensure_profile_marker", "ProfileMismatchError",
    "project_relative", "project_path", "project_command", "recorded_root", "recorded_project_root",
    "to_jsonable", "write_json", "read_json", "write_csv", "atomic_write_text",
    "save_scores", "load_scores", "scores_file",
    "evaluate_scores", "metric_keys", "metric_label", "metric_value",
    "load_average", "run_command", "now_iso",
    "fmt_num", "fmt_pct", "fmt_int", "markdown_table", "latex_table", "latex_escape",
]

# ----------------------------------------------------------------------------
# Sistemas, subconjuntos e rótulos
# ----------------------------------------------------------------------------

# Nomes dos sistemas nos arquivos de escores (definidos em irisauth.data.layout).
SYSTEM_A = layout.SYSTEM_A_DEFAULT   # "cnn": tratamento A principal, CNN livre de segmentação + ArcFace
                                     # (escore = cosseno); uma variante usa layout.system_a_name(cfg)
SYSTEM_B = layout.SYSTEM_B           # "openiris": tratamento B, open-iris (segmentação + iris code + Hamming)
SYSTEMS: tuple[str, ...] = (SYSTEM_A, SYSTEM_B)

SYSTEM_LABELS: dict[str, str] = {
    SYSTEM_A: "A: CNN sem segmentação (ArcFace)",
    SYSTEM_B: "B: open-iris (segmentado)",
}
SYSTEM_SHORT: dict[str, str] = {SYSTEM_A: "A (CNN)", SYSTEM_B: "B (open-iris)"}

# Subconjuntos avaliados no E1, na ordem das tabelas.
E1_DATASETS: tuple[str, ...] = ("thousand", "interval", "lamp")
DATASET_LABELS: dict[str, str] = {
    "thousand": "Thousand (teste)",
    "interval": "Interval",
    "lamp": "Lamp",
}

# ----------------------------------------------------------------------------
# Configuração da seção e1
# ----------------------------------------------------------------------------

E1_DEFAULTS: dict[str, Any] = {
    "delta_eer_pp": 1.0,
    "n_boot": 1000,
    "ci_level": 0.95,
    "bootstrap_seed": 20261215,
    "fmr_targets": [0.01, 0.001],
    "nan_policy": "reject",
    # Regra do agregado entre repetições (folds) usada na decisão principal:
    #   independent = reamostra indivíduos dentro de cada fold (previsto no roteiro);
    #   joint       = reamostra uma vez na união dos indivíduos (análise de sensibilidade).
    "aggregate_mode": "independent",
    "det_max_points": 2000,
    "latency": {
        "n_probes": 200,          # verificações medidas por fold
        "warmup": 10,             # verificações de aquecimento (fora da medição)
        "seed": 20261215,         # sorteio das verificações (o mesmo para A e B)
        "devices": ["cpu", "auto"],   # dispositivos em que o sistema A é medido
        "primary_device": "cpu",  # dispositivo do sistema A na comparação principal com B (B só roda em CPU)
        "max_load_fraction": 0.5,  # máquina "ociosa" = carga média de 1 min <= fração x nº de CPUs
        "idle_wait_s": 300,        # espera máxima pela máquina ociosa antes de cada medição
    },
}


def _merge_defaults(defaults: Mapping[str, Any], section: Mapping[str, Any] | None) -> dict:
    out: dict[str, Any] = {}
    section = section or {}
    for key, default in defaults.items():
        value = section.get(key, default)
        if isinstance(default, Mapping):
            out[key] = _merge_defaults(default, value if isinstance(value, Mapping) else {})
        else:
            out[key] = value
    for key, value in section.items():
        if key not in out:
            out[key] = dict(value) if isinstance(value, Mapping) else value
    return out


def e1_settings(cfg) -> dict:
    """Seção ``e1`` da configuração completada com :data:`E1_DEFAULTS` (dicionário simples)."""
    settings = _merge_defaults(E1_DEFAULTS, cfg.get("e1") or {})
    if settings["nan_policy"] not in ("reject", "omit"):
        raise ValueError(f"e1.nan_policy inválida: {settings['nan_policy']!r}")
    if settings["aggregate_mode"] not in ("independent", "joint"):
        raise ValueError(f"e1.aggregate_mode inválido: {settings['aggregate_mode']!r} (use independent ou joint)")
    if not float(settings["delta_eer_pp"]) > 0:
        raise ValueError("e1.delta_eer_pp deve ser positivo")
    lat = settings["latency"]
    devices = [str(d).lower() for d in lat["devices"]]
    if not devices or any(d not in ("cpu", "gpu", "auto") for d in devices):
        raise ValueError(f"e1.latency.devices inválido: {lat['devices']!r} (use cpu, gpu e/ou auto)")
    if len(set(devices)) != len(devices):
        raise ValueError("e1.latency.devices contém dispositivos repetidos")
    lat["devices"] = devices
    lat["primary_device"] = str(lat["primary_device"]).lower()
    if lat["primary_device"] not in devices:
        raise ValueError(
            f"e1.latency.primary_device ({lat['primary_device']!r}) deve ser um dos dispositivos de "
            f"e1.latency.devices ({devices})"
        )
    return settings


def e1_pairsets(cfg, fold: int) -> list[str]:
    """Conjuntos de pares avaliados no E1 em um fold: teste do Thousand do fold + Interval + Lamp."""
    return [layout.thousand_pairset_name("test", layout.check_fold(cfg, fold)), *layout.CROSS_SENSOR_PAIRSETS]


def e1_results_dir(cfg) -> Path:
    """``<results>/e1`` ou, com variante, ``<results>/e1_variantes/<variante>`` (``layout.e1_results_dir``)."""
    return layout.e1_results_dir(cfg)


def fold_results_dir(cfg, fold: int) -> Path:
    """``<e1_results_dir>/fold<K>`` (métricas e latências do fold)."""
    return e1_results_dir(cfg) / layout.rep_tag(layout.check_fold(cfg, fold))


def scores_file(cfg, fold: int, system: str, pairset: str) -> Path:
    """``scores_<system>_<pairset>.npz`` do fold (``layout.scores_path``).

    Sistema A: em ``layout.e1_dir`` (``<artifacts>/e1/fold<K>`` sem variante). Sistemas do
    open-iris: sempre em ``layout.e1_primary_dir``, mesmo com variante.
    """
    return layout.scores_path(cfg, fold, system, pairset)


# ----------------------------------------------------------------------------
# Perfil (fumaça x completo)
# ----------------------------------------------------------------------------

class ProfileMismatchError(RuntimeError):
    """Tentativa de gravar/ler saídas de um perfil no diretório de outro."""


def profile_info(cfg) -> dict:
    """Identifica o perfil e diz se os números podem ser tratados como resultado experimental.

    ``synthetic`` é verdadeiro se o perfil tem a seção ``synthetic`` (gerador de
    fumaça) ou se o resumo de integridade do Thousand marca os dados como
    sintéticos. Só o perfil ``full`` com dados reais é ``is_result``.
    """
    synthetic = "synthetic" in cfg
    summary_file = layout.summary_path(cfg, "thousand")
    if summary_file.is_file():
        try:
            synthetic = synthetic or bool(json.loads(summary_file.read_text(encoding="utf-8")).get("synthetic"))
        except (OSError, ValueError):
            pass
    profile = str(cfg.get("profile", "?"))
    is_result = profile == "full" and not synthetic
    if is_result:
        warning = caption_suffix = figure_tag = ""
    elif synthetic:
        warning = (
            f"PERFIL '{profile}': DADOS SINTÉTICOS. Estes números verificam apenas o encanamento "
            "e NÃO são resultados experimentais."
        )
        caption_suffix = " [PERFIL DE FUMAÇA, DADOS SINTÉTICOS: NÃO É RESULTADO EXPERIMENTAL]"
        figure_tag = "[FUMAÇA: dados sintéticos]"
    else:
        warning = f"PERFIL '{profile}': não é o perfil completo; NÃO reporte estes números como resultado experimental."
        caption_suffix = f" [PERFIL '{profile}': NÃO É RESULTADO EXPERIMENTAL]"
        figure_tag = f"[perfil {profile}: não é resultado experimental]"
    return {
        "profile": profile, "synthetic": bool(synthetic), "is_result": bool(is_result), "warning": warning,
        "caption_suffix": caption_suffix,   # acrescentado às legendas das tabelas
        "figure_tag": figure_tag,           # acrescentado aos títulos das figuras
    }


#: Campos de ``PERFIL.json`` que guardam caminhos (comparados pela posição na árvore do projeto).
_MARKER_PATH_KEYS = ("artifacts", "raw")


def ensure_profile_marker(directory: Path, cfg) -> dict:
    """Garante que ``directory`` só receba saídas de um perfil.

    Na primeira execução grava ``PERFIL.json``; nas seguintes confere. Se o
    diretório já pertence a outro perfil (ou a dados de outra natureza), lança
    :class:`ProfileMismatchError` em vez de misturar os arquivos.

    Os caminhos ``artifacts`` e ``raw`` são comparados pela posição relativa à raiz
    do projeto (:func:`recorded_root`), e não pelo caminho absoluto: a mesma árvore
    copiada ou movida para outra pasta ou máquina continua aceita, desde que os dois
    caminhos gravados venham da mesma raiz. Fumaça (``artifacts/smoke``) e perfil
    completo (``artifacts/full``) continuam separados. O marcador novo continua
    gravado com caminhos absolutos, como antes (19/11/2026; nenhum cálculo muda).
    """
    info = profile_info(cfg)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "PERFIL.json"
    current = {
        "profile": info["profile"],
        "synthetic": info["synthetic"],
        "is_result": info["is_result"],
        "artifacts": str(cfg.paths.artifacts),
        "raw": str(cfg.paths.raw),
    }
    if marker.is_file():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        roots: set[Path] = set()
        for key in ("profile", "synthetic", *_MARKER_PATH_KEYS):
            if key in _MARKER_PATH_KEYS:
                old_root = recorded_root(saved.get(key), current[key], _cfg_root(cfg))
                if old_root is not None:
                    roots.add(old_root)
                    continue
            if saved.get(key) != current[key]:
                raise ProfileMismatchError(
                    f"{directory} contém saídas de outro perfil/origem ({key}: {saved.get(key)!r} != "
                    f"{current[key]!r}). Saídas de fumaça e do perfil completo não podem ser misturadas; "
                    "use o diretório de resultados do próprio perfil ou remova o diretório antigo."
                )
        if len(roots) > 1:
            raise ProfileMismatchError(
                f"{directory} contém saídas de outra origem: em PERFIL.json, os caminhos de artefatos "
                f"({saved.get('artifacts')!r}) e de dados ({saved.get('raw')!r}) vêm de raízes de projeto "
                f"diferentes ({', '.join(sorted(str(r) for r in roots))}). Use o diretório de resultados do "
                "próprio perfil ou remova o diretório antigo."
            )
    else:
        payload = dict(current, aviso=info["warning"], created_at=now_iso())
        atomic_write_text(marker, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return info


# ----------------------------------------------------------------------------
# Caminhos relativos à raiz do projeto
# ----------------------------------------------------------------------------
# As conferências de procedência e os caminhos gravados pelos geradores de relatório
# não dependem da pasta nem da máquina em que o projeto está (19/11/2026; revisão
# de 19/11/2026, lente de reprodutibilidade). Nada aqui muda um cálculo.

def _cfg_root(cfg) -> Path | None:
    """Raiz do projeto da configuração (``cfg.project_root``) ou ``None`` se ausente."""
    getter = getattr(cfg, "get", None)
    root = getter("project_root") if callable(getter) else getattr(cfg, "project_root", None)
    return None if root is None else Path(root)


def project_relative(path: Any, root: Any) -> Any:
    """``path`` relativo a ``root``, em notação POSIX, quando fica dentro dela; senão, ``str(path)``.

    Caminho já relativo fica como está; ``None`` continua ``None``.
    """
    if path is None:
        return None
    candidate = Path(path)
    if not candidate.is_absolute():
        return candidate.as_posix()
    if root is None:
        return str(path)
    try:
        return candidate.resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


def project_path(path: Any, cfg) -> Any:
    """:func:`project_relative` com a raiz do projeto de ``cfg``."""
    return project_relative(path, _cfg_root(cfg))


def project_command(argv: Sequence[str], cfg) -> str:
    """Linha de comando com os argumentos que são caminhos absolutos dentro do projeto escritos de forma relativa."""
    return " ".join(project_path(arg, cfg) if Path(arg).is_absolute() else arg for arg in argv)


def recorded_root(recorded: Any, current: Any, root: Any) -> Path | None:
    """Raiz do projeto em que o caminho gravado ``recorded`` ocupa o lugar que ``current`` ocupa em ``root``.

    * Caminho gravado relativo: lido a partir de ``root``; devolve ``root`` se designa ``current``.
    * Caminho gravado absoluto igual a ``current``: devolve ``root``.
    * Caminho gravado absoluto que termina pelo caminho de ``current`` relativo a ``root`` (a mesma
      árvore do projeto, copiada ou movida para outra pasta ou máquina): devolve a raiz antiga.
    * Qualquer outro caso, ou ``current`` fora de ``root`` (ou igual a ela): ``None``. Nesse caso só
      a igualdade exata dos caminhos vale, como antes.

    Só compara caminhos; nada é lido do disco além da resolução de ligações simbólicas.
    """
    if recorded is None or current is None or root is None:
        return None
    root_path = Path(root).resolve()
    current_path = Path(current).resolve()
    try:
        relative = current_path.relative_to(root_path).parts
    except ValueError:
        return None
    if not relative:
        return None
    saved = Path(str(recorded))
    if not saved.is_absolute():
        return root_path if (root_path / saved).resolve() == current_path else None
    if saved == current_path or saved.resolve() == current_path:
        return root_path
    parts = saved.parts
    if len(parts) > len(relative) and parts[-len(relative):] == relative:
        return Path(*parts[:-len(relative)])
    return None


def recorded_project_root(directory: Path, cfg) -> Path | None:
    """Raiz do projeto em que as saídas de ``directory`` foram geradas, segundo o seu ``PERFIL.json``.

    Lê o campo ``artifacts`` do marcador e devolve :func:`recorded_root` desse caminho contra
    ``cfg.paths.artifacts``: a raiz atual, se o marcador é desta árvore; a raiz antiga, se veio da
    mesma árvore em outra pasta ou máquina; ``None`` sem marcador legível ou sem correspondência.
    """
    marker = Path(directory) / "PERFIL.json"
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, Mapping):
        return None
    return recorded_root(saved.get("artifacts"), cfg.paths.artifacts, _cfg_root(cfg))


# ----------------------------------------------------------------------------
# Arquivos: JSON, CSV e escores
# ----------------------------------------------------------------------------

def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def to_jsonable(value: Any) -> Any:
    """Converte tipos do numpy/Path e troca NaN/inf por ``None`` (JSON estrito)."""
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (Path, np.str_)):
        return str(value)
    return value


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json(path: Path, payload: Any) -> Path:
    """Grava JSON estrito (sem NaN) de forma atômica."""
    text = json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(Path(path), text)
    return Path(path)


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> Path:
    """Grava uma tabela "tidy" em CSV (ponto decimal, campos vazios para NaN/None)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = []
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(key)

    def cell(value: Any) -> Any:
        if value is None:
            return ""
        if isinstance(value, (float, np.floating)):
            value = float(value)
            if math.isnan(value):
                return ""
            return repr(value)
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (bool, np.bool_)):
            return "true" if value else "false"
        return value

    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(columns))
        for row in rows:
            writer.writerow([cell(row.get(col)) for col in columns])
    tmp.replace(path)
    return path


def save_scores(path: Path, score: np.ndarray, meta: Mapping[str, Any]) -> Path:
    """Grava um NPZ de escores no formato das convenções (``score``, ``system``, ``pairset``, ``meta``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        score=np.asarray(score, dtype=np.float32),
        system=np.asarray(str(meta["system"])),
        pairset=np.asarray(str(meta["pairset"])),
        meta=np.asarray(json.dumps(to_jsonable(meta), ensure_ascii=False, sort_keys=True)),
    )
    tmp.replace(path)
    return path


def load_scores(path: Path) -> tuple[np.ndarray, dict]:
    """Lê um NPZ de escores: ``(score float32, meta)``. ``meta`` inclui ``system`` e ``pairset``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"escores não encontrados: {path}")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        meta.setdefault("system", str(data["system"]) if "system" in data.files else None)
        meta.setdefault("pairset", str(data["pairset"]) if "pairset" in data.files else None)
        return np.asarray(data["score"], dtype=np.float32), meta


# ----------------------------------------------------------------------------
# Métricas de um conjunto de pares
# ----------------------------------------------------------------------------

def metric_keys(fmr_targets: Iterable[float]) -> list[str]:
    """Nomes canônicos das métricas do E1: ``eer`` e ``fnmr@fmr=<alvo>`` para cada alvo."""
    from irisauth.metrics.bootstrap import fnmr_at_fmr_name

    return ["eer", *[fnmr_at_fmr_name(t) for t in fmr_targets]]


def metric_label(name: str) -> str:
    """Rótulo de uma métrica para tabelas (``EER``, ``FNMR@FMR=0,1%``)."""
    if name == "eer":
        return "EER"
    if name.startswith("fnmr@fmr="):
        target = float(name.split("=", 1)[1])
        return f"FNMR@FMR={fmt_num(100 * target, 3).rstrip('0').rstrip(',')}%"
    return name


def evaluate_scores(
    score: np.ndarray,
    label: np.ndarray,
    fmr_targets: Sequence[float] = (0.01, 0.001),
    policies: Sequence[str] = ("reject", "omit"),
) -> dict:
    """Métricas de UM sistema em UM conjunto de pares, nas políticas de ``NaN`` pedidas.

    Devolve ``{"n_pairs", "n_genuine", "n_impostor", "n_nan_genuine", "n_nan_impostor",
    "policies": {política: saída de biometric.summarize_scores}}``. As taxas são
    frações em [0, 1].
    """
    from irisauth.metrics import biometric

    genuine, impostor = biometric.split_scores(np.asarray(score), np.asarray(label))
    out: dict[str, Any] = {
        "n_pairs": int(genuine.size + impostor.size),
        "n_genuine": int(genuine.size),
        "n_impostor": int(impostor.size),
        "n_nan_genuine": int(np.isnan(genuine).sum()),
        "n_nan_impostor": int(np.isnan(impostor).sum()),
        "policies": {},
    }
    for policy in policies:
        out["policies"][policy] = biometric.summarize_scores(genuine, impostor, tuple(fmr_targets), policy)
    return out


def metric_value(evaluation: Mapping[str, Any], policy: str, name: str) -> float:
    """Extrai uma métrica (``eer`` ou ``fnmr@fmr=<alvo>``) da saída de :func:`evaluate_scores`."""
    summary = evaluation["policies"][policy]
    if name == "eer":
        value = summary["eer"]
    elif name.startswith("fnmr@fmr="):
        target = float(name.split("=", 1)[1])
        matches = [p for p in summary["fnmr_at_fmr"] if math.isclose(p["fmr_target"], target, rel_tol=1e-9)]
        if not matches:
            raise KeyError(f"alvo de FMR {target} não calculado")
        value = matches[0]["fnmr"]
    else:
        raise KeyError(f"métrica desconhecida: {name!r}")
    return float("nan") if value is None else float(value)


# ----------------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------------

def load_average() -> list[float] | None:
    """Carga média do sistema (1, 5 e 15 minutos), ou ``None`` se indisponível."""
    try:
        return [round(float(x), 2) for x in os.getloadavg()]
    except (OSError, AttributeError):
        return None


def run_command(command: Sequence[str], cwd: Path | None = None, env: Mapping[str, str] | None = None) -> None:
    """Executa um subprocesso herdando a saída padrão; lança ``RuntimeError`` se falhar."""
    log.info("executando: %s", " ".join(str(c) for c in command))
    result = subprocess.run([str(c) for c in command], cwd=str(cwd) if cwd else None,
                            env=dict(env) if env is not None else None)
    if result.returncode != 0:
        raise RuntimeError(f"comando terminou com código {result.returncode}: {' '.join(str(c) for c in command)}")


# ----------------------------------------------------------------------------
# Formatação (pt-BR) e tabelas
# ----------------------------------------------------------------------------

MISSING = "n/d"


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, (float, np.floating)) and not math.isfinite(float(value)))


def fmt_num(value: Any, digits: int = 2) -> str:
    """Número com vírgula decimal (``1,23``); ``n/d`` para ausente/NaN."""
    if _is_missing(value):
        return MISSING
    text = f"{float(value):.{int(digits)}f}"
    if text.startswith("-") and not text.strip("-0."):
        text = text[1:]  # evita "-0,00"
    return text.replace(".", ",")


def fmt_pct(rate: Any, digits: int = 2) -> str:
    """Taxa em fração -> percentual sem o símbolo (``0,0123`` -> ``1,23``)."""
    if _is_missing(rate):
        return MISSING
    return fmt_num(100.0 * float(rate), digits)


def fmt_int(value: Any) -> str:
    """Inteiro com separador de milhar brasileiro (``7.960.000``)."""
    if _is_missing(value):
        return MISSING
    return f"{int(value):,}".replace(",", ".")


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], caption: str | None = None,
                   align: Sequence[str] | None = None) -> str:
    """Tabela em Markdown (GFM). ``align``: uma letra por coluna (``l``, ``c`` ou ``r``)."""
    align = list(align) if align is not None else ["l"] + ["r"] * (len(headers) - 1)
    marks = {"l": ":---", "c": ":---:", "r": "---:"}
    lines = []
    if caption:
        lines += [f"**{caption}**", ""]
    lines.append("| " + " | ".join(str(h).replace("|", "\\|") for h in headers) + " |")
    lines.append("| " + " | ".join(marks[a] for a in align) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(lines) + "\n"


_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "−": "$-$", "δ": r"$\delta$", "≥": r"$\geq$", "≤": r"$\leq$", "±": r"$\pm$", "↔": r"$\leftrightarrow$",
    "×": r"$\times$", "→": r"$\rightarrow$", "Δ": r"$\Delta$", "√": r"$\surd$", "|": r"$|$",
    "<": r"$<$", ">": r"$>$",
    # 19/11/2026: travessão e união saíam crus nas tabelas .tex (revisão de 19/11/2026, REP-13)
    "—": "---", "∪": r"$\cup$",
}
_NEGATIVE_NUMBER = re.compile(r"(?<![\w,.])-(?=\d)")


def latex_escape(text: Any) -> str:
    """Escapa texto simples para LaTeX (inclui alguns símbolos Unicode usados nas tabelas).

    O hífen que antecede um número (``-1,23``) vira o sinal de menos matemático.
    """
    text = _NEGATIVE_NUMBER.sub("−", str(text))
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def latex_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], caption: str, label: str,
                align: Sequence[str] | None = None, note: str | None = None,
                source: str | None = "Fonte: elaborado pelo autor.") -> str:
    """Tabela LaTeX (``table`` + ``tabular`` com booktabs), pronta para colar na dissertação.

    Requer ``\\usepackage{booktabs}``. Abaixo da tabela vai a linha de fonte (padrão ABNT) seguida da
    nota, se houver; ``source=None`` omite a fonte.
    """
    align = list(align) if align is not None else ["l"] + ["r"] * (len(headers) - 1)
    lines = [
        r"% Requer \usepackage{booktabs}. Se exceder a largura do texto, envolva o tabular em",
        r"% \resizebox{\textwidth}{!}{...} (pacote graphicx) ou use \small antes dele.",
        r"\begin{table}[htb]",
        r"  \centering",
        f"  \\caption{{{latex_escape(caption)}}}",
        f"  \\label{{{label}}}",
        f"  \\begin{{tabular}}{{{''.join(align)}}}",
        r"    \toprule",
        "    " + " & ".join(latex_escape(h) for h in headers) + r" \\",
        r"    \midrule",
    ]
    for row in rows:
        lines.append("    " + " & ".join(latex_escape(c) for c in row) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}"]
    footer = " ".join(text.strip() for text in (source, f"Nota: {note.strip()}" if note and note.strip() else None)
                      if text)
    if footer:
        lines.append(f"  \\par\\smallskip\\footnotesize {latex_escape(footer)}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"
