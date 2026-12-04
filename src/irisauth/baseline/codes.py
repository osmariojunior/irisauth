"""Leitura dos iris codes do sistema B e utilidades comuns do baseline (ambiente principal).

O arquivo ``codes.npz`` é produzido por ``openiris_extract.py`` dentro de
``.venv-openiris``; aqui ele só é lido (numpy puro). Este módulo também resolve
os caminhos e parâmetros da seção ``baseline`` da configuração e monta o
relatório de falhas agregado por subconjunto.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from irisauth.config import PROJECT_ROOT
from irisauth.data.layout import codes_path as _default_codes_path

__all__ = [
    "SYSTEM", "SYSTEM_NO_QA", "SYSTEMS", "BASELINE_DEFAULTS", "IrisCodes",
    "baseline_setting", "matcher_settings", "openiris_python", "extract_script",
    "system_name", "system_quality_gates", "codes_file", "load_codes",
    "failure_rows", "write_failure_summary",
]

SYSTEM = "openiris"            # pipeline padrão do open-iris (resultado principal do sistema B)
SYSTEM_NO_QA = "openiris_noqa"  # mesma coisa sem os validadores de qualidade (sensibilidade)
SYSTEMS = (SYSTEM, SYSTEM_NO_QA)

# Valores usados quando a chave não está na seção ``baseline`` do YAML.
BASELINE_DEFAULTS: dict = {
    "python": ".venv-openiris/bin/python",
    "openiris_version": "1.11.2",
    "workers": None,            # None = número de CPUs
    "ort_threads": 1,
    "shard_size": 200,
    "quality_gates": True,
    "matcher": {
        "rotation_shift": 15,
        "normalise": True,
        "norm_mean": 0.45,
        "norm_gradient": 0.00005,
        "separate_half_matching": True,
    },
    "score_chunk": 4096,        # pares por tarefa (unidade de progresso e de paralelismo)
    "score_block": 128,         # pares por bloco dentro da tarefa (operações longas, fora do GIL)
    "score_threads": None,      # None = número de CPUs (até 8)
    "latency": {"n_pairs": 200, "warmup": 5, "ort_threads": 0, "seed": 20261215},
}


def baseline_setting(cfg, key: str):
    """Valor de ``cfg.baseline.<key>`` com queda para :data:`BASELINE_DEFAULTS`."""
    section = cfg.get("baseline") or {}
    default = BASELINE_DEFAULTS[key]
    value = section.get(key, default)
    if isinstance(default, dict):
        merged = dict(default)
        merged.update(dict(value or {}))
        return merged
    return value


def matcher_settings(cfg) -> dict:
    """Parâmetros do casador (``cfg.baseline.matcher``), completos."""
    return baseline_setting(cfg, "matcher")


def openiris_python(cfg) -> Path:
    """Interpretador do ambiente ``.venv-openiris``.

    Precedência: variável ``IRISAUTH_OPENIRIS_PYTHON`` > ``cfg.baseline.python``.
    O caminho NÃO é resolvido (um venv aponta para o Python base por link simbólico).
    """
    value = os.environ.get("IRISAUTH_OPENIRIS_PYTHON") or baseline_setting(cfg, "python")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(cfg.get("project_root", PROJECT_ROOT)) / path
    if not path.is_file():
        raise FileNotFoundError(
            f"interpretador do open-iris não encontrado: {path}. Crie o ambiente com `make setup-openiris`"
        )
    return path


def extract_script() -> Path:
    """Caminho do script autônomo de extração (roda em ``.venv-openiris``)."""
    return Path(__file__).resolve().with_name("openiris_extract.py")


def system_name(quality_gates: bool = True) -> str:
    return SYSTEM if quality_gates else SYSTEM_NO_QA


def system_quality_gates(system: str) -> bool:
    if system not in SYSTEMS:
        raise ValueError(f"sistema desconhecido: {system!r} (opções: {', '.join(SYSTEMS)})")
    return system == SYSTEM


def codes_file(cfg, dataset: str, system: str = SYSTEM) -> Path:
    """``<artifacts>/openiris/<dataset>/codes.npz`` (ou ``openiris_noqa`` na variante)."""
    system_quality_gates(system)
    default = _default_codes_path(cfg, dataset)
    if system == SYSTEM:
        return default
    return Path(cfg.paths.artifacts) / system / dataset / "codes.npz"


@dataclass(frozen=True)
class IrisCodes:
    """Conteúdo de ``codes.npz``.

    Atributos:
        image_ids:  (N,) str, na ordem do manifesto.
        ok:         (N,) bool, True se há template.
        iris_codes, mask_codes: (N, B) uint8, bits empacotados com ``np.packbits``
            sobre o array bool de forma ``code_shape``.
        code_shape: (linhas, colunas, wavelets, 2).
        error, error_type, error_stage, error_kind: (N,) str, motivo das falhas.
        extract_ms: (N,) float32, tempo do pipeline por imagem.
        extra:      demais arrays do arquivo (read_ms, métricas de qualidade...).
        meta:       dicionário de proveniência (versões, parâmetros, contagens).
    """

    path: Path
    image_ids: np.ndarray
    ok: np.ndarray
    iris_codes: np.ndarray
    mask_codes: np.ndarray
    code_shape: tuple[int, ...]
    error: np.ndarray
    error_type: np.ndarray
    error_stage: np.ndarray
    error_kind: np.ndarray
    extract_ms: np.ndarray
    extra: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.ok.shape[0])

    @property
    def n_ok(self) -> int:
        return int(np.count_nonzero(self.ok))

    @property
    def n_failed(self) -> int:
        return len(self) - self.n_ok

    @property
    def failure_rate(self) -> float:
        return self.n_failed / len(self) if len(self) else float("nan")

    @property
    def template_bytes(self) -> int:
        """Tamanho de um template em bytes (iris code + máscara, empacotados)."""
        return int(self.iris_codes.shape[1] + self.mask_codes.shape[1])


def load_codes(path: Path) -> IrisCodes:
    """Lê um ``codes.npz`` (sem pickle)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"iris codes não encontrados: {path}. Execute: python -m irisauth.baseline.extract --config <yaml> "
            "--dataset <subconjunto>"
        )
    known = {"image_ids", "ok", "iris_codes", "mask_codes", "code_shape", "error", "error_type", "error_stage",
             "error_kind", "extract_ms", "meta"}
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in ("image_ids", "ok", "iris_codes", "mask_codes", "code_shape", "error", "extract_ms")
                   if k not in data.files]
        if missing:
            raise ValueError(f"{path}: arrays ausentes: {missing}")
        n = data["ok"].shape[0]
        blank = np.full(n, "", dtype=np.str_)
        codes = IrisCodes(
            path=path,
            image_ids=data["image_ids"],
            ok=data["ok"].astype(bool),
            iris_codes=data["iris_codes"],
            mask_codes=data["mask_codes"],
            code_shape=tuple(int(v) for v in data["code_shape"]),
            error=data["error"],
            error_type=data["error_type"] if "error_type" in data.files else blank,
            error_stage=data["error_stage"] if "error_stage" in data.files else blank,
            error_kind=data["error_kind"] if "error_kind" in data.files else blank,
            extract_ms=data["extract_ms"],
            extra={k: data[k] for k in data.files if k not in known},
            meta=json.loads(str(data["meta"])) if "meta" in data.files else {},
        )
    if not (len(codes.image_ids) == n == codes.iris_codes.shape[0] == codes.mask_codes.shape[0]):
        raise ValueError(f"{path}: arrays com comprimentos diferentes")
    return codes


# ----------------------------------------------------------------------------
# Relatório de falhas agregado (por subconjunto e por motivo)
# ----------------------------------------------------------------------------

def failure_rows(codes: IrisCodes, dataset: str, system: str = SYSTEM) -> list[dict]:
    """Linhas do relatório de falhas de um subconjunto.

    A primeira linha (``reason == "TOTAL"``) traz o total de falhas; as demais,
    uma por motivo (tipo de erro, nó do pipeline e origem validador/algoritmo).
    ``rate`` é sempre relativa ao número de imagens do subconjunto.
    """
    n = len(codes)
    failed = ~codes.ok
    rows = [{
        "system": system, "dataset": dataset, "reason": "TOTAL", "kind": "", "stage": "",
        "n_images": n, "count": int(failed.sum()), "rate": float(failed.mean()) if n else float("nan"),
    }]
    counts: dict[tuple[str, str, str], int] = {}
    for kind, stage, error_type in zip(codes.error_kind[failed], codes.error_stage[failed],
                                       codes.error_type[failed]):
        key = (str(error_type), str(kind), str(stage))
        counts[key] = counts.get(key, 0) + 1
    for (error_type, kind, stage), count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        rows.append({
            "system": system, "dataset": dataset, "reason": error_type, "kind": kind, "stage": stage,
            "n_images": n, "count": count, "rate": count / n,
        })
    return rows


def write_failure_summary(cfg, datasets: Iterable[str], system: str = SYSTEM) -> Path | None:
    """Grava ``<results>/baseline/falhas_<sistema>.csv`` (e ``.json``) com todos os subconjuntos já extraídos.

    Subconjuntos ainda sem ``codes.npz`` são ignorados. Devolve o caminho do CSV
    (ou None se nenhum subconjunto foi extraído).
    """
    rows: list[dict] = []
    details: dict = {}
    for dataset in datasets:
        path = codes_file(cfg, dataset, system)
        if not path.is_file():
            continue
        codes = load_codes(path)
        rows.extend(failure_rows(codes, dataset, system))
        finite = codes.extract_ms[np.isfinite(codes.extract_ms)].astype(np.float64)
        details[dataset] = {
            "codes": str(path),
            "n_images": len(codes),
            "n_ok": codes.n_ok,
            "n_failed": codes.n_failed,
            "failure_rate": codes.failure_rate,
            "limit": codes.meta.get("limit"),
            "complete": codes.meta.get("limit") is None,
            "extract_ms_mean": float(finite.mean()) if finite.size else None,
            "extract_ms_median": float(np.median(finite)) if finite.size else None,
            "template_bytes": codes.template_bytes,
            "versions": codes.meta.get("versions", {}),
            "quality_gates": codes.meta.get("quality_gates"),
        }
    if not rows:
        return None
    out_dir = Path(cfg.paths.results) / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"falhas_{system}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    payload = {"system": system, "profile": cfg.get("profile"), "datasets": details, "rows": rows}
    (out_dir / f"falhas_{system}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    return csv_path
