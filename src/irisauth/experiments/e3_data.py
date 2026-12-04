"""E3 (opcional): parâmetros, partições e dados da detecção de íris sintéticas.

Classes do problema binário:

* genuínas (*bona fide*, rótulo 1): imagens do CASIA-Iris-Thousand;
* ataques (rótulo 0): imagens sintéticas do CASIA-Iris-Syn.

A repetição é o FOLD da validação cruzada por indivíduo do E1 (inteiro de 0 a
``n_folds - 1``). Partições (treino / validação / teste) do fold ``k``, disjuntas
por agrupamento:

* Thousand: a partição POR INDIVÍDUO do fold ``k``, a mesma do E1
  (``layout.split_path(cfg, k)``, ``splits/thousand_fold<K>.json``), conferida
  contra o manifesto (``layout.validate_split``);
* Syn: as classes sintéticas recebem a MESMA construção do E1
  (``irisauth.data.splits.make_folds``), aplicada à lista de ``class_id`` do Syn
  com os mesmos ``protocol.cv.n_folds`` e ``protocol.cv.partition_seed``::

      n_val_syn = max(1, round(n_classes * val_subjects / n_indivíduos_thousand))
      folds_syn = make_folds(classes, n_folds, partition_seed, n_val_syn)
      ataques do fold k = folds_syn[k]

  Assim o bloco ``k`` das classes sintéticas é o teste do fold ``k``, cada classe
  sintética é teste em exatamente um fold, e treino/validação/teste ficam nas
  mesmas proporções do Thousand (720/80/200 em 1.000 no perfil completo). Nada é
  sorteado fora de ``make_folds``; a partição depende só da lista de classes e de
  ``protocol.cv`` (nunca da semente do fold). Com 1.000 classes e 1.000
  indivíduos, a permutação sobre as listas ordenadas é a mesma nas duas bases;
  isso é inofensivo, porque não há relação entre a classe sintética de posição
  ``i`` e o indivíduo de posição ``i``.

Teste de generalização: todas as imagens genuínas de outro sensor
(``e3.generalization_datasets``, por padrão o CASIA-Iris-Interval), que nunca
entram no treino nem na validação.

O pré-processamento é o do sistema A (``irisauth.data.preprocess``, via cache).
Este módulo também calcula, para o controle de artefatos, estatísticas triviais
de cada imagem (:func:`image_statistics`) e uma auditoria das propriedades dos
arquivos de cada base (:func:`artifact_audit`).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from irisauth.data import layout
from irisauth.data.preprocess import load_cache
from irisauth.data.splits import make_folds
from irisauth.experiments.e3_metrics import ATTACK, BONA_FIDE, EER_RULE, PLACEMENTS, apcer_rule_name
from irisauth.models.augment import content_box

log = logging.getLogger(__name__)

__all__ = [
    "PARTS",
    "PARTITION_RULE",
    "E3Settings",
    "settings_from_config",
    "e3_dir",
    "results_dir",
    "old_scheme_outputs",
    "syn_val_size",
    "attack_folds",
    "build_partition",
    "partition_sha256",
    "ImageSet",
    "E3Data",
    "load_data",
    "image_statistics",
    "STATISTICS",
    "artifact_audit",
]

PARTS = ("train", "val", "test")
STATISTICS = ("mean", "std", "laplacian_var", "file_bytes")
PARTITION_RULE = (
    "Thousand: partição por indivíduo do fold (protocol.cv; irisauth.data.splits.make_folds, a mesma do E1); "
    "Syn: make_folds(class_id, n_folds, partition_seed, n_val = max(1, round(n_classes * val_subjects / "
    "n_indivíduos))), bloco k = teste do fold k"
)
# Saídas do esquema antigo (repetições por semente): recusadas, nunca usadas.
_OLD_DIR_RE = re.compile(r"^seed\d+$")
_OLD_RESULT_RE = re.compile(r"(^e3_metricas_por_semente\.csv$)|(_seed\d+\.(?:pdf|png)$)")

_DEFAULTS: dict[str, Any] = {
    "bona_fide_dataset": "thousand",
    "attack_dataset": "syn",
    "generalization_datasets": ["interval"],
    "epochs": 20,
    "batch_size": 32,
    "learning_rate": 0.001,
    "early_stopping_patience": 5,
    "augment": True,
    "balance_classes": True,
    "eval_batch_size": 64,
    "log_every_steps": 50,
    "primary_threshold": EER_RULE,
    "threshold_placement": "midpoint",
    "apcer_targets": [0.1, 0.05, 0.01],
    "n_boot": 1000,
    "ci_level": 0.95,
    "bootstrap_seed": 20261215,
    "nan_policy": "reject",
    "audit_sample": 200,
}


@dataclass(frozen=True)
class E3Settings:
    """Parâmetros do E3 (seção ``e3`` da configuração; ausentes usam os padrões deste módulo)."""

    enabled: bool
    bona_fide_dataset: str
    attack_dataset: str
    generalization_datasets: tuple[str, ...]
    epochs: int
    batch_size: int
    learning_rate: float
    early_stopping_patience: int
    augment: bool
    balance_classes: bool
    eval_batch_size: int
    log_every_steps: int
    primary_threshold: str
    threshold_placement: str
    apcer_targets: tuple[float, ...]
    n_boot: int
    ci_level: float
    bootstrap_seed: int
    nan_policy: str
    audit_sample: int

    def to_dict(self) -> dict:
        out = dict(self.__dict__)
        out["generalization_datasets"] = list(self.generalization_datasets)
        out["apcer_targets"] = list(self.apcer_targets)
        return out

    def training_dict(self) -> dict:
        """Só o que altera o modelo treinado (entra na impressão digital do treino)."""
        keys = ("bona_fide_dataset", "attack_dataset", "epochs", "batch_size", "learning_rate",
                "early_stopping_patience", "augment", "balance_classes", "nan_policy")
        return {k: getattr(self, k) for k in keys}


def settings_from_config(cfg, epochs: int | None = None) -> E3Settings:
    """Lê e valida a seção ``e3``. ``epochs`` (opção ``--epochs`` da CLI) sobrepõe ``e3.epochs``."""
    section = dict(cfg.e3)
    unknown = sorted(set(section) - set(_DEFAULTS) - {"enabled"})
    if unknown:
        raise ValueError(f"e3: chaves desconhecidas {unknown} (aceitas: {sorted(_DEFAULTS) + ['enabled']})")
    values = {**_DEFAULTS, **section}
    targets = tuple(float(t) for t in values["apcer_targets"])
    settings = E3Settings(
        enabled=bool(values.get("enabled", False)),
        bona_fide_dataset=str(values["bona_fide_dataset"]),
        attack_dataset=str(values["attack_dataset"]),
        generalization_datasets=tuple(str(d) for d in (values["generalization_datasets"] or [])),
        epochs=int(epochs if epochs is not None else values["epochs"]),
        batch_size=int(values["batch_size"]),
        learning_rate=float(values["learning_rate"]),
        early_stopping_patience=int(values["early_stopping_patience"]),
        augment=bool(values["augment"]),
        balance_classes=bool(values["balance_classes"]),
        eval_batch_size=int(values["eval_batch_size"]),
        log_every_steps=int(values["log_every_steps"]),
        primary_threshold=str(values["primary_threshold"]),
        threshold_placement=str(values["threshold_placement"]),
        apcer_targets=targets,
        n_boot=int(values["n_boot"]),
        ci_level=float(values["ci_level"]),
        bootstrap_seed=int(values["bootstrap_seed"]),
        nan_policy=str(values["nan_policy"]),
        audit_sample=int(values["audit_sample"]),
    )
    if settings.bona_fide_dataset != "thousand":
        raise ValueError("e3.bona_fide_dataset: só 'thousand' é suportado (a partição por indivíduo é a do Thousand)")
    datasets = {settings.bona_fide_dataset, settings.attack_dataset, *settings.generalization_datasets}
    bad = sorted(d for d in datasets if d not in layout.DATASETS)
    if bad:
        raise ValueError(f"e3: subconjuntos desconhecidos {bad} (disponíveis: {list(layout.DATASETS)})")
    if settings.attack_dataset in (settings.bona_fide_dataset, *settings.generalization_datasets):
        raise ValueError("e3.attack_dataset não pode ser também uma base de genuínas")
    if settings.bona_fide_dataset in settings.generalization_datasets:
        raise ValueError("e3.generalization_datasets não pode conter a base de treino das genuínas")
    if settings.epochs < 1 or settings.batch_size < 2 or settings.learning_rate <= 0:
        raise ValueError("e3: exige epochs >= 1, batch_size >= 2 e learning_rate > 0")
    if settings.early_stopping_patience < 1:
        raise ValueError("e3.early_stopping_patience deve ser >= 1")
    if settings.threshold_placement not in PLACEMENTS:
        raise ValueError(f"e3.threshold_placement deve ser um de {PLACEMENTS}")
    if len(set(targets)) != len(targets) or not all(0.0 < t < 1.0 for t in targets):
        raise ValueError("e3.apcer_targets deve conter valores distintos em (0, 1)")
    rules = {EER_RULE, *(apcer_rule_name(t) for t in targets)}
    if settings.primary_threshold not in rules:
        raise ValueError(f"e3.primary_threshold deve ser um de {sorted(rules)}")
    if settings.n_boot < 1 or not 0.0 < settings.ci_level < 1.0:
        raise ValueError("e3: exige n_boot >= 1 e ci_level em (0, 1)")
    if settings.nan_policy not in ("reject", "omit"):
        raise ValueError("e3.nan_policy deve ser 'reject' ou 'omit'")
    return settings


def e3_dir(cfg, fold: int) -> Path:
    """``<artifacts>/e3/fold<K>`` (modelo, partição, escores e log do fold)."""
    return Path(cfg.paths.artifacts) / "e3" / layout.rep_tag(layout.check_fold(cfg, fold))


def results_dir(cfg) -> Path:
    """``<results>/e3`` (tabelas, figuras e resumo)."""
    return Path(cfg.paths.results) / "e3"


def old_scheme_outputs(cfg) -> list[Path]:
    """Saídas do E3 com nomes do esquema antigo (repetições por semente).

    ``<artifacts>/e3/seed<SEED>/``, ``<results>/e3/e3_metricas_por_semente.csv`` e figuras
    ``<results>/e3/fig/*_seed<SEED>.*``. O E3 recusa executar enquanto existirem, para que não
    se misturem com as saídas por fold.
    """
    found: list[Path] = []
    artifacts = Path(cfg.paths.artifacts) / "e3"
    if artifacts.is_dir():
        found += [p for p in artifacts.iterdir() if p.is_dir() and _OLD_DIR_RE.match(p.name)]
    results = results_dir(cfg)
    for folder in (results, results / "fig"):
        if folder.is_dir():
            found += [p for p in folder.iterdir() if p.is_file() and _OLD_RESULT_RE.search(p.name)]
    return sorted(found)


# --------------------------------------------------------------------------- #
# Partições
# --------------------------------------------------------------------------- #
def syn_val_size(n_classes: int, n_subjects: int, n_val_subjects: int) -> int:
    """Classes sintéticas de validação por fold, na proporção da validação do Thousand.

    ``max(1, round(n_classes * n_val_subjects / n_subjects))``: 80 de 1.000 no perfil completo.
    """
    if n_subjects <= 0 or n_classes <= 0:
        raise ValueError("E3: número de indivíduos e de classes sintéticas deve ser positivo")
    return max(1, int(round(n_classes * n_val_subjects / n_subjects)))


def attack_folds(cfg, settings: E3Settings | None = None, n_subjects: int | None = None) -> list[dict]:
    """Partição das classes sintéticas em TODOS os folds (mesma construção do E1; ver o topo do módulo).

    ``n_subjects``: indivíduos do Thousand (lido do manifesto quando omitido). Devolve uma lista com
    ``n_folds`` dicionários no esquema de ``make_folds`` (listas de ``class_id``). Falha com
    ``ValueError`` se houver menos classes que folds ou se a validação não deixar treino.
    """
    settings = settings or settings_from_config(cfg)
    cv = cfg.protocol.cv
    if n_subjects is None:
        n_subjects = int(layout.load_manifest(cfg, settings.bona_fide_dataset)["subject_id"].nunique())
    classes = sorted({str(c) for c in layout.load_manifest(cfg, settings.attack_dataset)["class_id"]})
    n_val = syn_val_size(len(classes), int(n_subjects), int(cv.val_subjects))
    try:
        return make_folds(classes, layout.n_folds(cfg), int(cv.partition_seed), n_val,
                          dataset=settings.attack_dataset)
    except ValueError as exc:
        raise ValueError(
            f"E3: não é possível dividir as {len(classes)} classes de {settings.attack_dataset} em "
            f"{layout.n_folds(cfg)} folds com {n_val} de validação por fold ({exc})"
        ) from exc


def build_partition(cfg, fold: int, settings: E3Settings | None = None) -> dict:
    """Partição do E3 em um fold (determinística; nada é sorteado fora de ``make_folds``).

    Genuínas: a partição por indivíduo do fold, a mesma do E1, conferida contra o manifesto.
    Ataques: o fold ``fold`` de :func:`attack_folds`.
    """
    settings = settings or settings_from_config(cfg)
    k = layout.check_fold(cfg, fold)
    split = layout.load_split(cfg, k)
    bona_manifest = layout.load_manifest(cfg, settings.bona_fide_dataset)
    layout.validate_split(split, bona_manifest)
    bona = {part: sorted(str(s) for s in split[f"{part}_subjects"]) for part in PARTS}
    attack_split = attack_folds(cfg, settings, n_subjects=int(bona_manifest["subject_id"].nunique()))[k]
    attack = {part: list(attack_split[f"{part}_subjects"]) for part in PARTS}
    for group, parts in (("genuínas", bona), ("ataques", attack)):
        sets = [set(parts[p]) for p in PARTS]
        if not all(sets) or sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError(f"E3: partições de {group} do fold {k} vazias ou não disjuntas")
    return {
        "fold": k,
        "n_folds": layout.n_folds(cfg),
        "partition_seed": int(cfg.protocol.cv.partition_seed),
        "rule": PARTITION_RULE,
        "bona_fide": {"dataset": settings.bona_fide_dataset, "unit": "subject_id", **bona},
        "attack": {"dataset": settings.attack_dataset, "unit": "class_id",
                   "n_val": int(attack_split["n_val_subjects"]), **attack},
        "generalization": list(settings.generalization_datasets),
    }


def partition_sha256(partition: dict) -> str:
    return hashlib.sha256(json.dumps(partition, sort_keys=True).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Imagens
# --------------------------------------------------------------------------- #
@dataclass
class ImageSet:
    """Imagens pré-processadas de uma partição, com rótulo e agrupamento por imagem."""

    x: np.ndarray            # uint8 (N, H, W)
    label: np.ndarray        # int8 (N,): 1 genuína, 0 ataque
    image_ids: np.ndarray    # str (N,)
    cluster: np.ndarray      # str (N,): "<dataset>:<indivíduo>" (genuínas) ou class_id (ataques)
    dataset: np.ndarray      # str (N,)
    boxes: np.ndarray        # int32 (N, 4): área da imagem dentro do quadro (x0, y0, x1, y1)
    paths: list[Path] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.label.shape[0])

    @property
    def n_bona_fide(self) -> int:
        return int(np.count_nonzero(self.label == BONA_FIDE))

    @property
    def n_attack(self) -> int:
        return int(np.count_nonzero(self.label == ATTACK))

    def counts(self) -> dict:
        out = {}
        for name, value in (("bona_fide", BONA_FIDE), ("attack", ATTACK)):
            mask = self.label == value
            out[name] = {"images": int(mask.sum()), "clusters": int(np.unique(self.cluster[mask]).size)}
        return out


@dataclass
class E3Data:
    train: ImageSet
    val: ImageSet
    test: ImageSet
    generalization: dict[str, ImageSet]
    partition: dict
    provenance: dict


def _take(images: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Lê linhas do cache (memmap) em ordem crescente de posição e devolve na ordem pedida."""
    order = np.argsort(rows, kind="stable")
    out = np.empty((rows.shape[0],) + tuple(images.shape[1:]), dtype=np.uint8)
    out[order] = np.asarray(images[rows[order]])
    return out


def _image_set(cfg, dataset: str, frame, label: int, cluster_column: str | None) -> ImageSet:
    images, cache_ids = load_cache(cfg, dataset)
    position = {image_id: i for i, image_id in enumerate(cache_ids)}
    frame = frame.sort_values("image_id").reset_index(drop=True)
    missing = [i for i in frame["image_id"] if i not in position]
    if missing:
        raise ValueError(f"E3: {len(missing)} imagens de {dataset} não estão no cache (ex.: {missing[0]})")
    rows = np.array([position[i] for i in frame["image_id"]], dtype=np.int64)
    height, width = int(cfg.preprocess.height), int(cfg.preprocess.width)
    boxes = np.array(
        [content_box(int(w), int(h), height, width) for w, h in zip(frame["width"], frame["height"])],
        dtype=np.int32,
    ).reshape(-1, 4)
    if cluster_column is None:
        cluster = np.array([f"{dataset}:{s}" for s in frame["subject_id"]], dtype=np.str_)
    else:
        cluster = frame[cluster_column].to_numpy(dtype=np.str_)
    return ImageSet(
        x=_take(images, rows),
        label=np.full(len(frame), label, dtype=np.int8),
        image_ids=frame["image_id"].to_numpy(dtype=np.str_),
        cluster=cluster,
        dataset=np.full(len(frame), str(dataset)),  # sem dtype: np.str_ truncaria em 1 caractere
        boxes=boxes,
        paths=[layout.image_path(cfg, rel) for rel in frame["rel_path"]],
    )


def _concat(sets: Sequence[ImageSet]) -> ImageSet:
    return ImageSet(
        x=np.concatenate([s.x for s in sets]),
        label=np.concatenate([s.label for s in sets]),
        image_ids=np.concatenate([s.image_ids for s in sets]),
        cluster=np.concatenate([s.cluster for s in sets]),
        dataset=np.concatenate([s.dataset for s in sets]),
        boxes=np.concatenate([s.boxes for s in sets]),
        paths=[p for s in sets for p in s.paths],
    )


def load_data(cfg, fold: int, settings: E3Settings | None = None, parts: Sequence[str] = PARTS,
              generalization: bool = True) -> E3Data:
    """Carrega as imagens pré-processadas das partições pedidas do fold (os caches são criados se faltarem).

    ``parts`` permite não carregar o treino quando só se vai calcular escores.
    Partições não pedidas vêm vazias.
    """
    settings = settings or settings_from_config(cfg)
    fold = layout.check_fold(cfg, fold)
    partition = build_partition(cfg, fold, settings)
    bona_manifest = layout.load_manifest(cfg, settings.bona_fide_dataset)
    attack_manifest = layout.load_manifest(cfg, settings.attack_dataset)

    def part_set(part: str) -> ImageSet:
        if part not in parts:
            wanted_b, wanted_a = set(), set()
        else:
            wanted_b, wanted_a = set(partition["bona_fide"][part]), set(partition["attack"][part])
        bona = _image_set(cfg, settings.bona_fide_dataset,
                          bona_manifest[bona_manifest["subject_id"].isin(wanted_b)], BONA_FIDE, None)
        attack = _image_set(cfg, settings.attack_dataset,
                            attack_manifest[attack_manifest["class_id"].isin(wanted_a)], ATTACK, "class_id")
        return _concat([bona, attack])

    sets = {part: part_set(part) for part in PARTS}
    for part in parts:
        if sets[part].n_bona_fide == 0 or sets[part].n_attack == 0:
            raise ValueError(f"E3 (fold {fold}): a partição {part!r} ficou sem genuínas ou sem ataques")
    used = [sets[p] for p in parts]
    for i in range(len(used)):
        for j in range(i + 1, len(used)):
            if set(used[i].cluster) & set(used[j].cluster):
                raise ValueError(f"E3 (fold {fold}): agrupamentos repetidos entre partições")

    gen: dict[str, ImageSet] = {}
    if generalization:
        for dataset in settings.generalization_datasets:
            gen[dataset] = _image_set(cfg, dataset, layout.load_manifest(cfg, dataset), BONA_FIDE, None)
            if len(gen[dataset]) == 0:
                raise ValueError(f"E3: a base de generalização {dataset!r} não tem imagens")

    datasets = [settings.bona_fide_dataset, settings.attack_dataset, *settings.generalization_datasets]
    provenance = {
        "fold": fold,
        "manifest_sha256": {d: layout.file_sha256(layout.manifest_path(cfg, d)) for d in datasets},
        "split_sha256": layout.file_sha256(layout.split_path(cfg, fold)),
        "split_content_sha256": layout.split_content_sha256(layout.load_split(cfg, fold)),
        "partition_sha256": partition_sha256(partition),
        "counts": {part: sets[part].counts() for part in parts},
        "generalization_counts": {d: s.counts()["bona_fide"] for d, s in gen.items()},
    }
    return E3Data(train=sets["train"], val=sets["val"], test=sets["test"], generalization=gen,
                  partition=partition, provenance=provenance)


# --------------------------------------------------------------------------- #
# Controle de artefatos
# --------------------------------------------------------------------------- #
def image_statistics(images: ImageSet) -> dict[str, np.ndarray]:
    """Estatísticas triviais por imagem, usadas como "detectores" de controle.

    * ``mean`` e ``std``: brilho médio e contraste da área da imagem no quadro
      pré-processado (a faixa de preenchimento fica de fora);
    * ``laplacian_var``: variância do Laplaciano na mesma área (nitidez / energia
      de alta frequência, sensível a desfoque e a compressão);
    * ``file_bytes``: tamanho do arquivo original em bytes (taxa de compressão).
    """
    n = len(images)
    out = {name: np.full(n, np.nan, dtype=np.float64) for name in STATISTICS}
    for i in range(n):
        x0, y0, x1, y1 = (int(v) for v in images.boxes[i])
        crop = images.x[i, y0:y1, x0:x1].astype(np.float32)
        if crop.size:
            out["mean"][i] = float(crop.mean())
            out["std"][i] = float(crop.std())
            if min(crop.shape) >= 3:
                out["laplacian_var"][i] = float(cv2.Laplacian(crop, cv2.CV_32F)[1:-1, 1:-1].var())
        if i < len(images.paths):
            try:
                out["file_bytes"][i] = float(images.paths[i].stat().st_size)
            except OSError:
                pass
    return out


def _jpeg_signature(path: Path) -> dict[str, Any]:
    from PIL import Image

    with Image.open(path) as im:
        tables = getattr(im, "quantization", None) or {}
        flat = [int(v) for key in sorted(tables) for v in tables[key]]
        signature = hashlib.sha256(json.dumps(flat).encode("ascii")).hexdigest()[:12] if flat else "sem tabela"
        first = [int(v) for v in tables[min(tables)]] if tables else []
        return {
            "format": str(im.format), "mode": str(im.mode), "quantization": signature,
            "quantization_mean": float(np.mean(first)) if first else float("nan"),
        }


def artifact_audit(cfg, settings: E3Settings | None = None) -> dict[str, Any]:
    """Propriedades de ARQUIVO de cada base usada no E3 (independe do fold e do modelo).

    Para cada base: resoluções (manifesto), distribuição do tamanho dos arquivos
    e, em uma amostra determinística de ``e3.audit_sample`` imagens, formato,
    modo de cor e assinatura das tabelas de quantização do JPEG. Diferenças
    sistemáticas entre a base de genuínas e a de ataques (resolução, compressão)
    são atalhos que o detector pode aprender no lugar do ataque.
    """
    settings = settings or settings_from_config(cfg)
    roles = {settings.bona_fide_dataset: "genuínas (treino/validação/teste)",
             settings.attack_dataset: "ataques (treino/validação/teste)"}
    roles.update({d: "genuínas de outro sensor (só teste)" for d in settings.generalization_datasets})
    out: dict[str, Any] = {}
    for dataset, role in roles.items():
        manifest = layout.load_manifest(cfg, dataset)
        resolutions = (manifest["width"].astype(str) + "x" + manifest["height"].astype(str)).value_counts()
        paths = [layout.image_path(cfg, rel) for rel in manifest["rel_path"]]
        sizes = np.array([p.stat().st_size for p in paths if p.is_file()], dtype=np.float64)
        n_sample = min(len(paths), max(0, settings.audit_sample))
        picks = np.unique(np.linspace(0, len(paths) - 1, n_sample).round().astype(int)) if n_sample else []
        signatures: dict[str, int] = {}
        modes: dict[str, int] = {}
        formats: dict[str, int] = {}
        q_means = []
        for i in picks:
            try:
                info = _jpeg_signature(paths[int(i)])
            except Exception as exc:  # arquivo ilegível não invalida a auditoria
                info = {"format": f"erro: {type(exc).__name__}", "mode": "?", "quantization": "?",
                        "quantization_mean": float("nan")}
            signatures[info["quantization"]] = signatures.get(info["quantization"], 0) + 1
            modes[info["mode"]] = modes.get(info["mode"], 0) + 1
            formats[info["format"]] = formats.get(info["format"], 0) + 1
            q_means.append(info["quantization_mean"])
        q_means = np.asarray(q_means, dtype=np.float64)
        out[dataset] = {
            "role": role,
            "images": int(len(manifest)),
            "resolutions": {str(k): int(v) for k, v in resolutions.items()},
            # Área (x0,y0,x1,y1) ocupada pela imagem no quadro pré-processado; o resto é preenchimento.
            "content_boxes": sorted({
                ",".join(str(v) for v in content_box(int(w), int(h), int(cfg.preprocess.height), int(cfg.preprocess.width)))
                for w, h in zip(manifest["width"], manifest["height"])
            }),
            "file_bytes": {
                "n": int(sizes.size),
                "median": float(np.median(sizes)) if sizes.size else float("nan"),
                "p05": float(np.percentile(sizes, 5)) if sizes.size else float("nan"),
                "p95": float(np.percentile(sizes, 95)) if sizes.size else float("nan"),
            },
            "sample": {
                "n": int(len(picks)),
                "formats": formats,
                "modes": modes,
                "jpeg_quantization_signatures": signatures,
                "jpeg_quantization_mean": float(np.nanmean(q_means)) if np.isfinite(q_means).any() else float("nan"),
            },
        }
    return out
