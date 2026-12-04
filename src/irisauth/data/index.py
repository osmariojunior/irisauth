"""Índice (manifesto) e verificação de integridade dos subconjuntos do CASIA-IrisV4.

Layout oficial (um diretório por subconjunto dentro de ``paths.raw``):
    CASIA-Iris-Thousand/YYY/E/S5YYYENN.jpg   (640x480)
    CASIA-Iris-Interval/YYY/E/S1YYYENN.jpg   (320x280)
    CASIA-Iris-Lamp/YYY/E/S2YYYENN.jpg       (640x480)
    CASIA-Iris-Syn/YYY/S6YYYSNN.jpg          (640x480)
onde YYY é o indivíduo (ou a classe, no Syn), E é o olho (L/R) e NN o índice da imagem.

O índice é tolerante a espelhos públicos: pasta aninhada duas vezes
(``CASIA-Iris-Thousand/CASIA-Iris-Thousand/...``), lixo (Thumbs.db, .DS_Store),
extensões .jpg/.jpeg/.bmp/.png/.tif e maiúsculas/minúsculas. Indivíduo e olho vêm
do NOME DO ARQUIVO; os nomes dos diretórios só são usados quando o nome do arquivo
não segue o padrão. Toda imagem é decodificada para confirmar que é legível.

Uso:
    python -m irisauth.data.index --config configs/full.yaml [--datasets thousand lamp] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data import layout

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff"}
SYNTHETIC_MARKER = "LEIA-ME.txt"
SENSOR_CODES = {"thousand": "5", "interval": "1", "lamp": "2", "syn": "6"}

# Contagens de referência. As do Interval divergem entre fontes: o roteiro cita
# 7.576 imagens / 249 indivíduos e a descrição usual do V4 cita 2.639 imagens /
# 249 indivíduos / 395 classes; por isso o Interval só é relatado, sem alerta de
# divergência quando bate com qualquer uma das duas.
OFFICIAL_COUNTS: dict[str, dict] = {
    "thousand": {"images": 20000, "subjects": 1000, "classes": 2000, "resolution": "640x480"},
    "lamp": {"images": 16212, "subjects": 411, "classes": 819, "resolution": "640x480"},
    "syn": {"images": 10000, "subjects": None, "classes": 1000, "resolution": "640x480"},
    "interval": {
        "images": 2639, "subjects": 249, "classes": 395, "resolution": "320x280",
        "alt_images": 7576,
        "note": "o roteiro cita 7.576 imagens/249 indivíduos; o V4 costuma ser descrito com 2.639 imagens",
    },
}

_NAME_RE = re.compile(r"^S(\d)(\d{3})([LRS])(\d{1,3})$", re.IGNORECASE)


def parse_filename(stem: str) -> dict | None:
    """Extrai sensor, indivíduo, olho e índice de um nome ``S<d>YYYENN``.

    Returns:
        dict(sensor, subject_id, eye, index) ou ``None`` se o nome não segue o padrão.
        No Syn o "olho" é ``S`` (``S6YYYSNN``).
    """
    match = _NAME_RE.match(stem.strip())
    if match is None:
        return None
    sensor, subject, eye, index = match.groups()
    return {"sensor": sensor, "subject_id": subject, "eye": eye.upper(), "index": int(index)}


def parse_directories(parts: tuple[str, ...], dataset: str) -> dict | None:
    """Recupera indivíduo/olho a partir dos diretórios (``.../YYY/E/arquivo``).

    Usado apenas como plano B quando o nome do arquivo não segue o padrão.
    """
    dirs = list(parts[:-1])
    if dataset == "syn":
        for name in reversed(dirs):
            if name.isdigit():
                return {"subject_id": name.zfill(3), "eye": "S"}
        return None
    for pos in range(len(dirs) - 1, 0, -1):
        if dirs[pos].upper() in {"L", "R"} and dirs[pos - 1].isdigit():
            return {"subject_id": dirs[pos - 1].zfill(3), "eye": dirs[pos].upper()}
    return None


def find_dataset_dir(raw_dir: Path, dirname: str) -> Path | None:
    """Localiza o diretório do subconjunto em ``raw_dir`` (sem diferenciar maiúsculas).

    Devolve o nome como está gravado no disco (importante em sistemas de arquivos
    que não diferenciam maiúsculas, como o padrão do macOS).
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        return None
    children = sorted(child for child in raw_dir.iterdir() if child.is_dir())
    for child in children:
        if child.name == dirname:
            return child
    for child in children:
        if child.name.lower() == dirname.lower():
            return child
    return None


def is_synthetic_dir(dataset_dir: Path) -> bool:
    """True se o diretório foi gerado por irisauth.data.synthetic (marcador LEIA-ME)."""
    marker = dataset_dir / SYNTHETIC_MARKER
    if not marker.is_file():
        return False
    try:
        return "SINTETIC" in marker.read_text(encoding="utf-8", errors="ignore").upper().replace("É", "E")
    except OSError:
        return False


def _probe(path: Path) -> tuple[int, int, str] | None:
    """Decodifica a imagem; devolve (largura, altura, SHA-256 dos bytes do arquivo) ou None se ilegível."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None or img.ndim != 2 or img.size == 0:
        return None
    return int(img.shape[1]), int(img.shape[0]), hashlib.sha256(raw).hexdigest()


def scan_dataset(raw_dir: Path, dataset: str, dirname: str, workers: int = 8) -> tuple[pd.DataFrame, dict]:
    """Varre um subconjunto e devolve (manifesto, resumo de integridade).

    Args:
        raw_dir: diretório ``paths.raw``.
        dataset: chave do subconjunto (thousand, interval, lamp, syn).
        dirname: nome do diretório do subconjunto dentro de ``raw_dir``.
        workers: threads usadas para decodificar as imagens.

    O manifesto fica ordenado por ``image_id`` (independe da ordem do sistema de
    arquivos). ``rel_path`` é relativo a ``raw_dir``, em formato POSIX.
    """
    if dataset not in layout.DATASETS:
        raise ValueError(f"dataset desconhecido: {dataset!r}")
    raw_dir = Path(raw_dir)
    root = find_dataset_dir(raw_dir, dirname)
    if root is None:
        raise FileNotFoundError(f"diretório do subconjunto não encontrado: {raw_dir / dirname}")

    candidates: list[tuple[Path, tuple[str, ...]]] = []
    ignored: Counter = Counter()
    n_files = 0
    for current, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for filename in sorted(filenames):
            n_files += 1
            path = Path(current) / filename
            ext = path.suffix.lower()
            if filename.startswith(".") or ext not in IMAGE_EXTENSIONS:
                ignored[ext or filename.lower()] += 1
                continue
            candidates.append((path, path.relative_to(root).parts))

    expected_sensor = SENSOR_CODES[dataset]
    records: list[dict] = []
    unparsed: list[str] = []
    name_dir_mismatch: list[str] = []
    wrong_sensor: list[str] = []
    parsed_from_dirs = 0
    for path, parts in candidates:
        rel = path.relative_to(raw_dir).as_posix()
        from_name = parse_filename(path.stem)
        from_dirs = parse_directories(parts, dataset)
        if from_name is not None:
            info = from_name
            if from_name["sensor"] != expected_sensor:
                wrong_sensor.append(rel)
            if from_dirs is not None and (
                from_dirs["subject_id"] != from_name["subject_id"] or from_dirs["eye"] != from_name["eye"]
            ):
                name_dir_mismatch.append(rel)
        elif from_dirs is not None:
            info = from_dirs
            parsed_from_dirs += 1
        else:
            unparsed.append(rel)
            continue
        eye = "S" if dataset == "syn" else info["eye"]
        if dataset != "syn" and eye not in {"L", "R"}:
            unparsed.append(rel)
            continue
        subject = info["subject_id"]
        records.append(
            {
                "image_id": layout.make_image_id(dataset, subject, eye, path.stem),
                "dataset": dataset,
                "subject_id": subject,
                "eye": eye,
                "class_id": layout.make_class_id(dataset, subject, eye),
                "rel_path": rel,
                "_abs": path,
            }
        )

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        probes = list(pool.map(_probe, [r["_abs"] for r in records]))

    unreadable: list[str] = []
    readable: list[dict] = []
    for record, probe in zip(records, probes):
        if probe is None:
            unreadable.append(record["rel_path"])
            continue
        record["width"], record["height"], record["content_sha256"] = probe
        readable.append(record)

    # Duplicatas de identificador (ex.: pasta espelhada duas vezes): mantém o
    # primeiro caminho em ordem alfabética e relata os demais.
    readable.sort(key=lambda r: (r["image_id"].upper(), r["rel_path"]))
    kept: list[dict] = []
    duplicate_ids: list[dict] = []
    seen: dict[str, str] = {}
    for record in readable:
        key = record["image_id"].upper()
        if key in seen:
            duplicate_ids.append({"image_id": record["image_id"], "kept": seen[key], "dropped": record["rel_path"]})
            continue
        seen[key] = record["rel_path"]
        kept.append(record)

    # Duplicatas de conteúdo (arquivos idênticos byte a byte com ids diferentes): são apenas
    # relatadas aqui e continuam no manifesto (e no treino). A coluna ``content_sha256`` permite
    # ao construtor de pares excluir todo par de arquivos idênticos (irisauth.data.pairs).
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for record in kept:
        by_hash[record["content_sha256"]].append(record)
    groups = sorted(
        (sorted(members, key=lambda r: r["image_id"]) for members in by_hash.values() if len(members) > 1),
        key=lambda members: members[0]["image_id"],
    )
    duplicate_content = [[r["image_id"] for r in members] for members in groups]
    # Um grupo que cruza classes (ou indivíduos) seria erro de rótulo na base: relatar, não corrigir.
    cross_class = [[r["image_id"] for r in m] for m in groups if len({r["class_id"] for r in m}) > 1]
    cross_subject = [[r["image_id"] for r in m] for m in groups if len({r["subject_id"] for r in m}) > 1]
    duplicate_stats = {
        "groups": len(groups),
        "images": sum(len(m) for m in groups),
        "pairs": sum(len(m) * (len(m) - 1) // 2 for m in groups),
        "subjects": len({r["subject_id"] for m in groups for r in m}),
        "classes": len({r["class_id"] for m in groups for r in m}),
        "group_sizes": {str(k): int(v) for k, v in sorted(Counter(len(m) for m in groups).items())},
        "cross_class_groups": len(cross_class),
        "cross_subject_groups": len(cross_subject),
    }

    kept.sort(key=lambda r: r["image_id"])
    df = pd.DataFrame(kept, columns=[*layout.MANIFEST_COLUMNS, "_abs"])[layout.MANIFEST_COLUMNS]
    if len(df):
        df["width"] = df["width"].astype("int32")
        df["height"] = df["height"].astype("int32")

    summary = _summarise(df, dataset, root, raw_dir)
    summary.update(
        {
            "files_scanned": n_files,
            "ignored_files": dict(sorted(ignored.items())),
            "parsed_from_directories": parsed_from_dirs,
            "unparsed_files": unparsed,
            "unreadable_files": unreadable,
            "duplicate_ids": duplicate_ids,
            "duplicate_content": duplicate_content,
            "duplicate_content_stats": duplicate_stats,
            "duplicate_content_cross_class": cross_class,
            "duplicate_content_cross_subject": cross_subject,
            "name_directory_mismatch": name_dir_mismatch,
            "unexpected_sensor_code": wrong_sensor,
        }
    )
    summary["warnings"] = _warnings(summary, dataset)
    return df, summary


def _summarise(df: pd.DataFrame, dataset: str, root: Path, raw_dir: Path) -> dict:
    per_class = df.groupby("class_id").size() if len(df) else pd.Series(dtype="int64")
    resolutions = Counter(f"{w}x{h}" for w, h in zip(df["width"], df["height"])) if len(df) else Counter()
    eyes = Counter(df["eye"]) if len(df) else Counter()
    try:
        root_rel = root.relative_to(raw_dir).as_posix()
    except ValueError:
        root_rel = str(root)
    official = OFFICIAL_COUNTS.get(dataset, {})
    found = {
        "images": int(len(df)),
        "subjects": int(df["subject_id"].nunique()) if len(df) else 0,
        "classes": int(df["class_id"].nunique()) if len(df) else 0,
    }
    return {
        "dataset": dataset,
        "directory": root_rel,
        "synthetic": is_synthetic_dir(root),
        **found,
        "images_per_eye": dict(sorted(eyes.items())),
        "images_per_class": {
            "min": int(per_class.min()) if len(per_class) else 0,
            "max": int(per_class.max()) if len(per_class) else 0,
            "mean": round(float(per_class.mean()), 3) if len(per_class) else 0.0,
            "histogram": {str(k): int(v) for k, v in sorted(Counter(per_class.tolist()).items())},
        },
        "resolutions": dict(sorted(resolutions.items(), key=lambda kv: -kv[1])),
        "official": official,
        "matches_official": {
            key: (found[key] == official[key]) if official.get(key) is not None else None
            for key in ("images", "subjects", "classes")
        },
    }


def _warnings(summary: dict, dataset: str) -> list[str]:
    warnings: list[str] = []
    official = summary["official"]
    if summary["synthetic"]:
        warnings.append("DADOS SINTÉTICOS (perfil de fumaça): não são imagens do CASIA; contagens oficiais não se aplicam.")
    else:
        for key, label in (("images", "imagens"), ("subjects", "indivíduos"), ("classes", "classes")):
            expected = official.get(key)
            if expected is None or summary[key] == expected:
                continue
            if dataset == "interval" and key == "images" and summary[key] == official.get("alt_images"):
                continue
            extra = f" ({official['note']})" if dataset == "interval" and "note" in official else ""
            warnings.append(f"{label}: encontrado {summary[key]}, referência oficial {expected}{extra}")
        expected_res = official.get("resolution")
        other = {res: n for res, n in summary["resolutions"].items() if res != expected_res}
        if expected_res and other:
            warnings.append(f"resoluções diferentes da oficial ({expected_res}): {other}")
    for key, label in (
        ("unreadable_files", "arquivos de imagem ilegíveis"),
        ("unparsed_files", "imagens sem indivíduo/olho identificável"),
        ("duplicate_ids", "identificadores duplicados (descartados)"),
        ("duplicate_content", "grupos de arquivos com conteúdo idêntico (mantidos no manifesto; os pares "
                              "de arquivos idênticos são excluídos dos conjuntos de pares)"),
        ("duplicate_content_cross_class", "ATENÇÃO: grupos de conteúdo idêntico que CRUZAM CLASSES "
                                          "(possível erro de rótulo na base; apenas relatado)"),
        ("duplicate_content_cross_subject", "ATENÇÃO: grupos de conteúdo idêntico que CRUZAM INDIVÍDUOS "
                                            "(possível erro de rótulo na base; apenas relatado)"),
        ("name_directory_mismatch", "imagens cujo nome diverge do diretório (vale o nome)"),
        ("unexpected_sensor_code", "imagens com código de sensor inesperado no nome"),
    ):
        if summary[key]:
            warnings.append(f"{label}: {len(summary[key])}")
    if summary["images"] == 0:
        warnings.append("nenhuma imagem válida encontrada")
    return warnings


def format_summary(summary: dict) -> str:
    """Texto curto com o resumo de integridade (para o console)."""
    ipc = summary["images_per_class"]
    lines = [
        f"[{summary['dataset']}] {summary['directory']}"
        + ("  ** SINTÉTICO **" if summary["synthetic"] else ""),
        f"  imagens={summary['images']}  indivíduos={summary['subjects']}  classes={summary['classes']}"
        f"  imagens/classe: min={ipc['min']} máx={ipc['max']} média={ipc['mean']}",
        f"  resoluções: {summary['resolutions']}",
        f"  arquivos varridos={summary['files_scanned']}  ignorados={summary['ignored_files']}",
    ]
    official = summary["official"]
    if official and not summary["synthetic"]:
        lines.append(
            f"  referência oficial: imagens={official.get('images')} indivíduos={official.get('subjects')}"
            f" classes={official.get('classes')}"
        )
    stats = summary.get("duplicate_content_stats")
    if stats is not None:
        lines.append(
            f"  arquivos idênticos (mesmo content_sha256): grupos={stats['groups']} imagens={stats['images']} "
            f"pares={stats['pairs']} indivíduos={stats['subjects']} tamanhos={stats['group_sizes']} "
            f"cruzam classe={stats['cross_class_groups']} cruzam indivíduo={stats['cross_subject_groups']}"
        )
    for warning in summary["warnings"]:
        lines.append(f"  AVISO: {warning}")
    return "\n".join(lines)


def build_manifest(cfg, dataset: str, force: bool = False, workers: int | None = None) -> dict:
    """Gera ``manifests/<dataset>.csv`` e ``<dataset>_summary.json`` (pula se já existem)."""
    out_csv = layout.manifest_path(cfg, dataset)
    out_json = layout.summary_path(cfg, dataset)
    if out_csv.is_file() and out_json.is_file() and not force:
        with out_csv.open("r", encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
        missing = [c for c in layout.MANIFEST_COLUMNS if c not in header]
        if missing:
            raise RuntimeError(
                f"{out_csv} é um manifesto do esquema antigo (colunas ausentes: {missing}; sem o hash do "
                "conteúdo das imagens). Use --force para refazer o índice."
            )
        with out_json.open("r", encoding="utf-8") as fh:
            summary = json.load(fh)
        if summary.get("manifest_sha256") != layout.file_sha256(out_csv):
            raise RuntimeError(
                f"{out_csv} não confere com o resumo {out_json.name} (manifest_sha256 diferente): o manifesto "
                "foi alterado depois de gerado. Use --force para refazer o índice."
            )
        log.info("manifesto de %s já existe (%s); use --force para refazer", dataset, out_csv)
        return summary
    if workers is None:
        workers = int(cfg.runtime.get("num_workers", 8))
    log.info("indexando %s em %s ...", dataset, Path(cfg.paths.raw) / cfg.datasets[dataset])
    df, summary = scan_dataset(Path(cfg.paths.raw), dataset, cfg.datasets[dataset], workers=workers)
    layout.save_manifest(df, out_csv)
    summary["manifest_sha256"] = layout.file_sha256(out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    tmp.replace(out_json)
    for warning in summary["warnings"]:
        log.warning("[%s] %s", dataset, warning)
    return summary


def build_all_manifests(cfg, datasets: list[str] | None = None, force: bool = False) -> dict[str, dict]:
    """Indexa os subconjuntos presentes em ``paths.raw``; ausentes geram apenas aviso."""
    summaries: dict[str, dict] = {}
    for dataset in datasets or list(layout.DATASETS):
        if find_dataset_dir(Path(cfg.paths.raw), cfg.datasets[dataset]) is None and not (
            layout.manifest_path(cfg, dataset).is_file() and not force
        ):
            log.warning(
                "subconjunto %s ausente: %s não existe (ver data/README.md)",
                dataset, Path(cfg.paths.raw) / cfg.datasets[dataset],
            )
            continue
        summaries[dataset] = build_manifest(cfg, dataset, force=force)
    return summaries


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera o manifesto e o resumo de integridade de cada subconjunto.")
    add_config_argument(parser)
    parser.add_argument("--datasets", nargs="+", choices=layout.DATASETS, default=None,
                        help="subconjuntos a indexar (padrão: todos os presentes)")
    parser.add_argument("--force", action="store_true", help="refaz mesmo que o manifesto já exista")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    summaries = build_all_manifests(cfg, args.datasets, force=args.force)
    for summary in summaries.values():
        print(format_summary(summary))
    if not summaries:
        log.error("nenhum subconjunto encontrado em %s", cfg.paths.raw)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
