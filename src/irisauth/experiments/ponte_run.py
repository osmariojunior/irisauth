"""Experimento-ponte: a prova de conceito reproduzida no código novo (identificação em conjunto FECHADO).

    python -m irisauth.experiments.ponte_run --config configs/smoke.yaml [--seeds 1190652] [--epochs N]
        [--device cpu|gpu|auto] [--force] [--dry-run] [--no-report]

Motivo (``docs/registros/spec_ml_adicoes.md``, seção 4): dos números da prova de conceito, só os
92,5% de acurácia de teste do notebook são verificáveis, e a qualificação promete acurácia,
precisão, revocação e F1. Este módulo refaz o protocolo do notebook
(``docs/referencias/Iris_recognition_poc.ipynb``, lido célula a célula) com o backbone e o
pré-processamento PORTADOS (``irisauth.models.backbone``, ``irisauth.data.preprocess``) e calcula essas
métricas. O relatório (``irisauth.experiments.ponte_report``) compara com o notebook e com o artigo.

**É identificação em conjunto fechado** (todas as identidades aparecem no treino; partição aleatória
por imagem). Não é comparável ao EER de verificação em conjunto aberto do E1 e não entra em decisão
nenhuma: é exploratório e descritivo (``CLOSED_SET_NOTE``, gravada em todas as saídas).

Protocolo do notebook reproduzido:

* dados: todas as imagens do CASIA-Iris-Thousand (20.000), uma classe por olho (2.000), rótulos na
  ordem lexicográfica das classes (a do ``LabelEncoder`` do notebook sobre ``<indivíduo>-<olho>``);
* entrada 150x150x1 com preenchimento 255 e divisão por 255 (o cache do projeto, ``cfg.preprocess``);
* partição aleatória POR IMAGEM 80/10/10 (``split_dataset`` do notebook): ``indices = arange(N)``,
  ``np.random.seed(semente)``, ``np.random.shuffle(indices)``, treino = ``int(0,8 N)`` primeiros,
  validação = ``int(0,1 N)`` seguintes, teste = o resto (``notebook_split``);
* sem aumento de dados (o ``CentralCrop`` do notebook só ilustra uma figura e não entra no ``fit``);
* modelo: a CNN da prova de conceito até ``Dense1`` (128, leaky_relu) + ``Dense(n_classes, softmax)``;
  a ``EmbeddingBN`` do porte (usada só pelo sistema A do E1) fica de fora;
* Adam com taxa 0,0010000000474974513, perda ``sparse_categorical_crossentropy``, lote 32, até 100 épocas,
  ``EarlyStopping(val_loss, patience=10)`` SEM restaurar os melhores pesos,
  ``ModelCheckpoint(val_loss, save_best_only)`` e ``ReduceLROnPlateau(val_loss, factor=0.1, patience=7,
  epsilon=1e-4)``, nessa ordem (``callback_step`` reproduz as três regras do Keras 3 por época, para
  permitir a retomada; um teste confere contra os próprios callbacks do Keras);
* o modelo avaliado no notebook é o FINAL (``model.save`` depois do ``fit``; o checkpoint do melhor
  ``val_loss`` nunca é carregado). Aqui o final é o modelo principal (``final``) e o do melhor
  ``val_loss`` é relatado ao lado (``melhor_val_loss``), como leitura descritiva.

Execuções: uma por semente de ``ponte.seeds`` (a primeira é a do notebook, 1190652; as outras duas só
medem a dispersão). A semente fixa a partição (como no notebook) e também a inicialização, o dropout,
o ruído gaussiano e a ordem dos lotes (o notebook não fixava estes últimos).

Saídas, por semente ``S``:

* ``<artifacts>/ponte/semente<S>/``: ``model_final.keras``, ``model_melhor_val_loss.keras``,
  ``history.csv``, ``train.log``, ``run_meta.json`` (impressão digital, partição, treino, ambiente) e as
  predições brutas por imagem de teste ``predicoes_teste_<modelo>.npz`` (``image_ids``, rótulo verdadeiro,
  probabilidades de todas as classes);
* ``<results>/ponte/semente<S>/``: ``metricas.json`` (métricas pontuais, IC por bootstrap de imagens,
  treino, diferenças em relação ao notebook), ``predicoes_teste_<modelo>.csv`` (top-k por imagem) e
  ``historico.csv``.

Retomada: o estado completo (pesos, otimizador, contadores dos três callbacks, histórico e o melhor
modelo) é gravado ao fim de cada época em ``checkpoint/``; o mesmo comando continua da última época
concluída. Uma execução concluída com a mesma impressão digital não é refeita; com outra, é ERRO (lista
as chaves divergentes) salvo ``--force``, que arquiva a tentativa anterior em ``tentativas/``. O treino
usa a MESMA trava do treino do sistema A (``<artifacts>/train.lock``): um treino por vez no diretório
de artefatos.

``--dry-run``: carrega manifesto e cache, monta a partição, calcula a impressão digital e mostra o plano,
sem TensorFlow e sem gravar nada.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import logging
import math
import os
import shutil
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.config import add_config_argument, cli_errors, configure_tensorflow, load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.models.modelspec import ModelSpec, model_spec_from_config
from irisauth.models.train import code_identity, fingerprint_of, lock_path, memory_status, payload_differences

log = logging.getLogger("irisauth.experiments.ponte_run")  # nome fixo: com python -m, __name__ seria "__main__" e o train.log ficaria vazio

__all__ = [
    "TASK", "NOTEBOOK_SEED", "NOTEBOOK_PATH", "PONTE_DEFAULTS", "MODEL_FINAL", "MODEL_BEST", "EVAL_MODELS",
    "MODEL_LABELS", "CLOSED_SET_NOTE", "EXPLORATORY_NOTE", "NONDETERMINISM_NOTE", "UNAVOIDABLE_DIFFERENCES",
    "NOTEBOOK_TRAINING", "NOTEBOOK_PARAMS_2000", "BOOTSTRAP_METRICS",
    "ponte_settings", "ponte_artifacts_dir", "ponte_results_dir", "seed_tag", "run_dir", "run_results_dir",
    "PonteData", "load_ponte_data", "notebook_split", "split_summary", "ponte_model_spec",
    "notebook_differences", "run_fingerprint_payload", "eval_settings", "build_ponte_model",
    "new_callback_state", "callback_step", "classification_metrics", "per_image_arrays",
    "bootstrap_classification", "train_run", "evaluate_run", "plan_run", "run_ponte", "main",
]

TASK = "ponte"
NOTEBOOK_SEED = 1190652
NOTEBOOK_PATH = "docs/referencias/Iris_recognition_poc.ipynb"
SPLIT_RULE = (
    "notebook split_dataset: indices = arange(N); np.random.seed(semente); np.random.shuffle(indices); "
    "treino = indices[:int(N*train_fraction)], validação = os int(N*val_fraction) seguintes, teste = o resto"
)
HEAD_RULE = "CNN da prova de conceito até Dense1 (porte irisauth.models.backbone, sem EmbeddingBN) + Dense(n_classes, softmax)"

# Valores de partida (os do notebook); a seção ``ponte`` da configuração sobrepõe.
PONTE_DEFAULTS: dict[str, Any] = {
    "dataset": "thousand",
    "train_fraction": 0.8,
    "val_fraction": 0.1,
    "seeds": [NOTEBOOK_SEED],
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 0.0010000000474974513,
    "early_stopping_patience": 10,
    "reduce_lr_patience": 7,
    "reduce_lr_factor": 0.1,
    "reduce_lr_min_delta": 0.0001,
    "top_k": 5,
    "eval_batch_size": 64,
    "n_boot": 1000,
    "ci_level": 0.95,
    "bootstrap_seed": 20261215,
    "expected_images": None,
    "expected_classes": None,
}
# Hiperparâmetros do notebook (células "Dataset Config", "Training Config" e split_dataset).
NOTEBOOK_TRAINING: dict[str, Any] = {
    "train_fraction": 0.8,
    "val_fraction": 0.1,
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 0.0010000000474974513,
    "early_stopping_patience": 10,
    "reduce_lr_patience": 7,
    "reduce_lr_factor": 0.1,
    "reduce_lr_min_delta": 0.0001,
}
# model.summary() do notebook com 2.000 classes: 3.702.224 parâmetros (3.698.704 treináveis).
NOTEBOOK_PARAMS_2000 = 3_702_224
NOTEBOOK_TRAINABLE_PARAMS_2000 = 3_698_704

MODEL_FINAL = "final"              # pesos ao fim do fit (o que o notebook avaliou)
MODEL_BEST = "melhor_val_loss"     # checkpoint do menor val_loss (salvo pelo notebook, nunca avaliado)
EVAL_MODELS: tuple[str, ...] = (MODEL_FINAL, MODEL_BEST)
MODEL_LABELS: dict[str, str] = {
    MODEL_FINAL: "modelo final (como no notebook)",
    MODEL_BEST: "checkpoint de menor perda de validação (descritivo)",
}
MODEL_FILES: dict[str, str] = {MODEL_FINAL: "model_final.keras", MODEL_BEST: "model_melhor_val_loss.keras"}

HISTORY_FILENAME = "history.csv"
LOG_FILENAME = "train.log"
META_FILENAME = "run_meta.json"
METRICS_FILENAME = "metricas.json"
CHECKPOINT_DIRNAME = "checkpoint"
ATTEMPTS_DIRNAME = "tentativas"
CHECKPOINT_FILES = ("last.weights.h5", "optimizer.npz", "best.keras", "state.json")
HISTORY_COLUMNS = [
    "epoch", "learning_rate", "loss", "accuracy", "val_loss", "val_accuracy",
    "es_wait", "rlr_wait", "is_best_val_loss", "lr_reduced", "train_seconds", "rss_mb", "mem_available_mb",
]
# Métricas com IC por bootstrap de imagens de teste.
BOOTSTRAP_METRICS: tuple[str, ...] = (
    "accuracy", "top_k_accuracy", "precision_macro", "recall_macro", "f1_macro",
    "precision_weighted", "recall_weighted", "f1_weighted", "log_loss",
)
# Recorte das probabilidades no cálculo da perda (o mesmo epsilon do Keras).
_LOG_EPS = 1e-7

CLOSED_SET_NOTE = (
    "Identificação em CONJUNTO FECHADO: todas as classes (olhos) aparecem no treino e a partição é aleatória "
    "por imagem, de modo que imagens do mesmo olho (inclusive quadros quase idênticos e arquivos idênticos) "
    "caem no treino e no teste. Estes números NÃO são comparáveis ao EER de verificação em conjunto aberto do "
    "E1, em que os indivíduos de teste nunca foram vistos no treino. O experimento-ponte serve para (a) validar "
    "o porte do código da prova de conceito e (b) cumprir as métricas previstas no projeto (acurácia, "
    "precisão, revocação e F1)."
)
EXPLORATORY_NOTE = (
    "Exploratório e descritivo: nada do experimento-ponte entra na decisão principal do E1 (CNN da prova de "
    "conceito + ArcFace contra o open-iris, não inferioridade nos 5 folds) e nenhum teste de hipótese é feito "
    "com ele. A dispersão entre sementes é descritiva."
)
NONDETERMINISM_NOTE = (
    "A semente da execução fixa a partição, a ordem dos lotes (permutação por época com "
    "numpy.random.default_rng([semente, época])) e a semente do Keras (inicialização, dropout e ruído "
    "gaussiano; em uma retomada, uma semente derivada dela e da época de retomada). As execuções NÃO são "
    "reprodutíveis bit a bit (GPU Metal e CPU com várias threads); repetições com a mesma semente dão modelos "
    "estatisticamente equivalentes, não idênticos."
)
# Diferenças inevitáveis em relação ao notebook (as que dependem da configuração saem de notebook_differences).
UNAVOIDABLE_DIFFERENCES: tuple[str, ...] = (
    "Ambiente: o notebook rodou no Kaggle (junho de 2024, Keras 3, GPU NVIDIA); aqui rodam as versões "
    "registradas em run_meta.json (TensorFlow, Keras, OpenCV, numpy) na GPU Metal ou na CPU. Kernels e "
    "arredondamentos diferem, e o OpenCV do cv2.resize pode diferir em alguns níveis de cinza.",
    "Ordem dos arquivos: o notebook listava as imagens com os.listdir no Kaggle (ordem do sistema de arquivos, "
    "não registrada); aqui a ordem é a do manifesto (image_id crescente). A mesma semente embaralha outra "
    "ordem: os tamanhos das partes coincidem (16.000/2.000/2.000), mas as imagens de cada parte não são as do "
    "notebook.",
    "Origem dos dados: o notebook usou a cópia do Kaggle (casia-iris-thousand); aqui é a cópia do CASIA-IrisV4 "
    "em data/raw (procedência a registrar por quem executa; ver data/README.md); conteúdo esperado igual ao da "
    "cópia do Kaggle, não conferido arquivo a arquivo.",
    "Sementes do treino: o notebook não fixava a semente do TensorFlow (pesos iniciais, dropout, ruído e ordem "
    "dos lotes não reproduzíveis); aqui a semente da execução fixa todos eles, e a ordem dos lotes é uma "
    "permutação própria por época em vez do embaralhamento interno do Keras.",
    "Entrada: o notebook mantinha as imagens em float64 na memória (o Keras converte para float32); aqui o "
    "cache uint8 é dividido por 255 em float32 no lote. Os valores coincidem em float32, salvo arredondamento "
    "duplo no último bit.",
    "Callbacks: as regras de EarlyStopping, ModelCheckpoint e ReduceLROnPlateau do Keras são aplicadas por "
    "época por código próprio (callback_step, conferido contra os callbacks do Keras em teste), para permitir "
    "retomar um treino interrompido.",
    "Métricas: o notebook usou torchmetrics Precision/Recall com a média padrão (micro), que em classificação "
    "com um rótulo por imagem é igual à acurácia (daí 0,925 = 0,925 = 0,925); aqui são calculadas com numpy, "
    "micro, macro e ponderadas. As médias macro e ponderadas cobrem as classes com imagem de teste: com a "
    "partição aleatória por imagem, parte das classes não tem nenhuma (o número sai em split.classes_without_test).",
    "Modelo avaliado: o notebook avaliou o modelo final (o melhor checkpoint de val_loss foi salvo e nunca "
    "carregado); aqui o final é o principal e o melhor checkpoint é relatado ao lado, como leitura descritiva.",
)


# ----------------------------------------------------------------------------
# Configuração e caminhos
# ----------------------------------------------------------------------------

def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def ponte_settings(cfg) -> dict:
    """Seção ``ponte`` da configuração com os valores padrão (os do notebook), validada (``ValueError``)."""
    section = cfg.get("ponte") if hasattr(cfg, "get") else None
    out = dict(PONTE_DEFAULTS)
    if section:
        if hasattr(section, "to_dict"):
            section = section.to_dict()
        out.update(section)
    if out["dataset"] != "thousand":
        raise ValueError("ponte.dataset suportado: thousand (o notebook usa o CASIA-Iris-Thousand)")
    train_f, val_f = float(out["train_fraction"]), float(out["val_fraction"])
    if not (0.0 < train_f < 1.0 and 0.0 < val_f < 1.0 and train_f + val_f < 1.0):
        raise ValueError("ponte.train_fraction e ponte.val_fraction devem estar em (0, 1) e somar menos de 1")
    out["train_fraction"], out["val_fraction"] = train_f, val_f
    seeds = out["seeds"]
    if not isinstance(seeds, (list, tuple)) or not seeds or not all(_is_int(s) and 0 <= s < 2**32 for s in seeds):
        raise ValueError("ponte.seeds deve ser uma lista não vazia de inteiros em [0, 2^32)")
    if len(set(int(s) for s in seeds)) != len(seeds):
        raise ValueError(f"ponte.seeds tem sementes repetidas: {list(seeds)}")
    out["seeds"] = [int(s) for s in seeds]
    for key in ("epochs", "batch_size", "early_stopping_patience", "reduce_lr_patience", "top_k",
                "eval_batch_size", "n_boot"):
        if not _is_int(out[key]) or int(out[key]) < 1:
            raise ValueError(f"ponte.{key} deve ser um inteiro >= 1")
        out[key] = int(out[key])
    if not float(out["learning_rate"]) > 0:
        raise ValueError("ponte.learning_rate deve ser positivo")
    out["learning_rate"] = float(out["learning_rate"])
    if not 0.0 < float(out["reduce_lr_factor"]) < 1.0:
        raise ValueError("ponte.reduce_lr_factor deve estar em (0, 1)")
    out["reduce_lr_factor"] = float(out["reduce_lr_factor"])
    if float(out["reduce_lr_min_delta"]) < 0:
        raise ValueError("ponte.reduce_lr_min_delta deve ser >= 0")
    out["reduce_lr_min_delta"] = float(out["reduce_lr_min_delta"])
    if not 0.0 < float(out["ci_level"]) < 1.0:
        raise ValueError("ponte.ci_level deve estar em (0, 1)")
    out["ci_level"] = float(out["ci_level"])
    if not _is_int(out["bootstrap_seed"]) or int(out["bootstrap_seed"]) < 0:
        raise ValueError("ponte.bootstrap_seed deve ser um inteiro >= 0")
    for key in ("expected_images", "expected_classes"):
        if out[key] is not None and (not _is_int(out[key]) or int(out[key]) < 1):
            raise ValueError(f"ponte.{key} deve ser um inteiro positivo ou null")
    return out


def ponte_artifacts_dir(cfg) -> Path:
    """``<artifacts>/ponte`` (modelos, históricos e predições brutas)."""
    return Path(cfg.paths.artifacts) / TASK


def ponte_results_dir(cfg) -> Path:
    """``<results>/ponte`` (métricas por semente e o relatório)."""
    return Path(cfg.paths.results) / TASK


def seed_tag(seed: int) -> str:
    """Rótulo de uma execução em nomes de arquivos e diretórios: ``semente<S>``."""
    if not _is_int(seed) or int(seed) < 0:
        raise ValueError(f"semente inválida: {seed!r} (esperado um inteiro >= 0)")
    return f"semente{int(seed)}"


def run_dir(cfg, seed: int) -> Path:
    return ponte_artifacts_dir(cfg) / seed_tag(seed)


def run_results_dir(cfg, seed: int) -> Path:
    return ponte_results_dir(cfg) / seed_tag(seed)


# ----------------------------------------------------------------------------
# Dados e partição
# ----------------------------------------------------------------------------

@dataclass
class PonteData:
    """Imagens do Thousand na ordem do manifesto (``image_id`` crescente) e os rótulos de classe."""

    image_ids: np.ndarray        # (N,) str
    class_ids: np.ndarray        # (N,) str, ``<dataset>:<indivíduo>:<olho>``
    classes: list[str]           # classes em ordem lexicográfica; o rótulo é a posição aqui
    labels: np.ndarray           # (N,) int32
    content_sha256: np.ndarray   # (N,) str (identifica arquivos idênticos)
    images: np.ndarray | None    # (N, H, W) uint8 (ou None sem as imagens)
    rows_sha256: str             # layout.rows_content_sha256 do manifesto
    classes_sha256: str          # layout.ids_sha256 das classes

    @property
    def n_images(self) -> int:
        return int(self.labels.shape[0])

    @property
    def n_classes(self) -> int:
        return len(self.classes)


def load_ponte_data(cfg, settings: Mapping | None = None, load_images: bool = True) -> PonteData:
    """Lê o manifesto e o cache do Thousand; confere as contagens esperadas (``ValueError``).

    O cache NUNCA é gerado aqui: se faltar, o erro diz o comando
    (``python -m irisauth.data.prepare --config <yaml> --cache``). ``load_images=False`` só confere o cache
    (mapeado em memória) e devolve ``images=None``.
    """
    from irisauth.data.preprocess import load_cache

    settings = settings or ponte_settings(cfg)
    dataset = settings["dataset"]
    manifest = layout.load_manifest(cfg, dataset).sort_values("image_id", kind="stable").reset_index(drop=True)
    if manifest["image_id"].duplicated().any():
        raise ValueError(f"manifesto de {dataset} com image_id repetido")
    classes = sorted({str(c) for c in manifest["class_id"]})
    position = {c: i for i, c in enumerate(classes)}
    labels = np.fromiter((position[str(c)] for c in manifest["class_id"]), dtype=np.int32, count=len(manifest))
    for key, found in (("expected_images", len(manifest)), ("expected_classes", len(classes))):
        expected = settings.get(key)
        if expected is not None and int(expected) != found:
            raise ValueError(
                f"o manifesto de {dataset} tem {found} {'imagens' if key == 'expected_images' else 'classes'}, "
                f"mas ponte.{key} = {expected} (o notebook usa 20.000 imagens de 2.000 classes). Confira o "
                "manifesto ou ajuste a configuração."
            )
    try:
        cache, cache_ids = load_cache(cfg, dataset, mmap=True, build=False)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{exc}. O experimento-ponte não gera o cache: execute python -m irisauth.data.prepare --config <yaml> --cache"
        ) from None
    where = {str(i): k for k, i in enumerate(cache_ids)}
    missing = [i for i in manifest["image_id"] if str(i) not in where]
    if missing:
        raise RuntimeError(f"{len(missing)} imagem(ns) do manifesto fora do cache (ex.: {missing[0]})")
    rows = np.fromiter((where[str(i)] for i in manifest["image_id"]), dtype=np.int64, count=len(manifest))
    images = None
    if load_images:
        images = np.ascontiguousarray(cache[rows]) if not np.array_equal(rows, np.arange(len(rows))) \
            else np.ascontiguousarray(cache)
    return PonteData(
        image_ids=manifest["image_id"].astype(str).to_numpy(),
        class_ids=manifest["class_id"].astype(str).to_numpy(),
        classes=classes,
        labels=labels,
        content_sha256=manifest["content_sha256"].astype(str).to_numpy(),
        images=images,
        rows_sha256=layout.rows_content_sha256(manifest),
        classes_sha256=layout.ids_sha256(classes),
    )


def notebook_split(n: int, seed: int, train_fraction: float = 0.8, val_fraction: float = 0.1) -> dict[str, np.ndarray]:
    """Partição por imagem de ``split_dataset`` do notebook: índices (em ``range(n)``) de treino, validação e teste.

    ``np.random.seed(seed); np.random.shuffle(indices)`` é exatamente ``RandomState(seed).shuffle``; usa-se o
    gerador próprio para não mexer no estado global do numpy.
    """
    if not _is_int(n) or int(n) < 3:
        raise ValueError(f"número de imagens inválido para a partição: {n!r}")
    indices = np.arange(int(n))
    np.random.RandomState(int(seed)).shuffle(indices)
    n_train = int(n * train_fraction)
    n_val = int(n * val_fraction)
    if n_train < 1 or n_val < 1 or n - n_train - n_val < 1:
        raise ValueError(f"partição vazia com {n} imagens e frações {train_fraction}/{val_fraction}")
    return {
        "train": indices[:n_train],
        "val": indices[n_train:n_train + n_val],
        "test": indices[n_train + n_val:],
    }


def split_summary(data: PonteData, split: Mapping[str, np.ndarray]) -> dict:
    """Contagens da partição: imagens e classes por parte, classes sem imagem de teste e duplicatas exatas."""
    out: dict[str, Any] = {"rule": SPLIT_RULE, "n_images": data.n_images, "n_classes": data.n_classes}
    for part in ("train", "val", "test"):
        idx = np.asarray(split[part])
        out[f"n_{part}"] = int(idx.size)
        out[f"classes_in_{part}"] = int(np.unique(data.labels[idx]).size)
        out[f"{part}_image_ids_sha256"] = layout.ids_sha256(data.image_ids[idx].tolist())
    out["classes_without_test"] = data.n_classes - out["classes_in_test"]
    out["classes_without_val"] = data.n_classes - out["classes_in_val"]
    train_hashes = set(data.content_sha256[np.asarray(split["train"])].tolist())
    for part in ("val", "test"):
        idx = np.asarray(split[part])
        out[f"{part}_identical_to_train"] = int(sum(h in train_hashes for h in data.content_sha256[idx].tolist()))
    out["note_identical"] = (
        "imagens de validação/teste cujo arquivo é idêntico (mesmo content_sha256) ao de uma imagem de treino; "
        "o notebook não as removia e aqui também não são removidas"
    )
    return out


# ----------------------------------------------------------------------------
# Modelo e impressão digital
# ----------------------------------------------------------------------------

def ponte_model_spec(cfg) -> ModelSpec:
    """:class:`ModelSpec` da configuração; o experimento-ponte exige a CNN da prova de conceito."""
    spec = model_spec_from_config(cfg)
    if spec.backbone != "poc_cnn":
        raise ValueError(
            f"o experimento-ponte reproduz a CNN da prova de conceito (model.backbone: poc_cnn); recebido {spec.backbone!r}"
        )
    return spec


def notebook_differences(spec: ModelSpec, settings: Mapping) -> list[str]:
    """Diferenças da configuração em relação ao notebook (arquitetura e hiperparâmetros); vazia no perfil completo."""
    out: list[str] = []
    reference = ModelSpec().to_dict()   # os valores padrão da ModelSpec são os do notebook
    current = spec.to_dict()
    for key in sorted(reference):
        if current.get(key) != reference[key]:
            out.append(f"model/preprocess.{key} = {current.get(key)!r} (notebook: {reference[key]!r})")
    for key, value in NOTEBOOK_TRAINING.items():
        if settings.get(key) != value:
            out.append(f"ponte.{key} = {settings.get(key)!r} (notebook: {value!r})")
    return out


def run_fingerprint_payload(cfg, settings: Mapping, seed: int, data: PonteData) -> dict:
    """O que determina o modelo de uma execução (decide reaproveitar, retomar ou recusar)."""
    spec = ponte_model_spec(cfg)
    pre = cfg.preprocess
    return {
        "task": TASK,
        "format": 1,
        "seed": int(seed),
        "dataset": str(settings["dataset"]),
        "split": {
            "rule": SPLIT_RULE,
            "train_fraction": float(settings["train_fraction"]),
            "val_fraction": float(settings["val_fraction"]),
            "n_images": data.n_images,
            "rows_content_sha256": data.rows_sha256,
        },
        "classes": {"n_classes": data.n_classes, "classes_sha256": data.classes_sha256},
        "model": spec.to_dict(),
        "head": HEAD_RULE,
        "training": {
            "epochs": int(settings["epochs"]),
            "batch_size": int(settings["batch_size"]),
            "optimizer": "adam",
            "learning_rate": float(settings["learning_rate"]),
            "loss": "sparse_categorical_crossentropy",
            "monitor": "val_loss",
            "early_stopping_patience": int(settings["early_stopping_patience"]),
            "reduce_lr_patience": int(settings["reduce_lr_patience"]),
            "reduce_lr_factor": float(settings["reduce_lr_factor"]),
            "reduce_lr_min_delta": float(settings["reduce_lr_min_delta"]),
            "augment": False,
        },
        "preprocess": {"height": int(pre.height), "width": int(pre.width), "pad_value": int(pre.pad_value)},
        "mixed_precision": bool(cfg.runtime.get("mixed_precision", False)),
    }


def eval_settings(settings: Mapping) -> dict:
    """Parâmetros da avaliação (não mudam o modelo; uma mudança só refaz as métricas)."""
    return {key: settings[key] for key in ("top_k", "n_boot", "ci_level", "bootstrap_seed")}


def build_ponte_model(spec: ModelSpec, num_classes: int, learning_rate: float = 0.0010000000474974513):
    """O ``create_model`` do notebook sobre o backbone portado: até ``Dense1`` + ``Dense(num_classes, softmax)``.

    Usa ``irisauth.models.backbone.build_backbone`` (as mesmas camadas do sistema A) e descarta a
    ``EmbeddingBN``, que não existe no notebook. Compilado com Adam, ``sparse_categorical_crossentropy`` e
    acurácia, como no notebook. Chame ``irisauth.config.configure_tensorflow`` antes.
    """
    import keras

    from irisauth.models.backbone import build_backbone

    if int(num_classes) < 2:
        raise ValueError("o experimento-ponte precisa de ao menos 2 classes")
    backbone = build_backbone(spec)
    features = backbone.get_layer("Dense1").output
    probabilities = keras.layers.Dense(int(num_classes), activation="softmax", dtype="float32",
                                       name="SoftmaxClasses")(features)
    model = keras.Model(backbone.input, probabilities, name="IRISRecognizer")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ----------------------------------------------------------------------------
# EarlyStopping, ModelCheckpoint e ReduceLROnPlateau do notebook, por época
# ----------------------------------------------------------------------------

def new_callback_state(learning_rate: float) -> dict:
    """Estado inicial dos três callbacks do notebook (``best = None`` como no Keras 3)."""
    return {
        "es_best": None, "es_wait": 0,
        "mcp_best": None, "best_epoch": None,
        "rlr_best": None, "rlr_wait": 0, "rlr_cooldown": 0,
        "learning_rate": float(learning_rate),
        "lr_reductions": [],
        "stopped_epoch": None,
    }


def callback_step(state: Mapping, epoch: int, val_loss: float, settings: Mapping) -> tuple[dict, dict]:
    """Aplica as regras do fim da época ``epoch`` (1 = primeira), na ordem do notebook: ES, checkpoint, RLR.

    Reproduz o Keras 3 (o do notebook):

    * ``EarlyStopping(monitor="val_loss", patience=P, mode="min", min_delta=0)``: ``wait += 1``; melhora se
      ``val_loss < best`` (zera ``wait``); senão para se ``wait >= P`` e a época não é a primeira;
    * ``ModelCheckpoint(save_best_only=True, mode="min")``: grava se ``val_loss < best``;
    * ``ReduceLROnPlateau(factor=f, patience=Q, min_delta=d, cooldown=0, min_lr=0)``: melhora se
      ``val_loss < best - d`` (zera ``wait``); senão ``wait += 1`` e, se ``wait >= Q``, a taxa vira
      ``float32(taxa) * f`` e ``wait`` volta a 0.

    Um ``val_loss`` não finito nunca é melhora. Devolve ``(novo estado, eventos)``, com eventos
    ``{"improved": bool, "stop": bool, "new_learning_rate": float | None}``.
    """
    s = dict(state)
    s["lr_reductions"] = list(state.get("lr_reductions", []))
    value = float(val_loss)
    epoch = int(epoch)

    def better(current: float, best, delta: float = 0.0) -> bool:
        if not math.isfinite(current):
            return False
        return best is None or current < float(best) - delta

    # EarlyStopping
    stop = False
    s["es_wait"] = int(s["es_wait"]) + 1
    if better(value, s["es_best"]):
        s["es_best"] = value
        s["es_wait"] = 0
    elif s["es_wait"] >= int(settings["early_stopping_patience"]) and epoch > 1:
        stop = True
        s["stopped_epoch"] = epoch
    # ModelCheckpoint (save_best_only)
    improved = better(value, s["mcp_best"])
    if improved:
        s["mcp_best"] = value
        s["best_epoch"] = epoch
    # ReduceLROnPlateau (cooldown 0: o contador nunca fica positivo)
    new_lr = None
    if better(value, s["rlr_best"], float(settings["reduce_lr_min_delta"])):
        s["rlr_best"] = value
        s["rlr_wait"] = 0
    else:
        s["rlr_wait"] = int(s["rlr_wait"]) + 1
        if s["rlr_wait"] >= int(settings["reduce_lr_patience"]):
            old = float(np.float32(s["learning_rate"]))
            if old > float(np.float32(0.0)):
                new_lr = old * float(settings["reduce_lr_factor"])
                s["learning_rate"] = new_lr
                s["lr_reductions"].append(epoch)
            s["rlr_wait"] = 0
    return s, {"improved": bool(improved), "stop": bool(stop), "new_learning_rate": new_lr}


# ----------------------------------------------------------------------------
# Métricas de classificação (numpy) e bootstrap de imagens
# ----------------------------------------------------------------------------

def per_image_arrays(labels: np.ndarray, probabilities: np.ndarray, top_k: int) -> dict[str, np.ndarray]:
    """Predição top-1, as ``top_k`` classes mais prováveis, acerto no top-k e probabilidade da classe verdadeira.

    Empates na top-1 seguem ``argmax`` (o primeiro índice), como o ``argmax`` do notebook.
    """
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float32)
    if p.ndim != 2 or p.shape[0] != y.shape[0]:
        raise ValueError(f"probabilidades com shape {p.shape} para {y.shape[0]} rótulos")
    k = min(int(top_k), p.shape[1])
    pred = np.argmax(p, axis=1)
    order = np.argsort(-p, axis=1, kind="stable")[:, :k]
    hit = (order == y[:, None]).any(axis=1)
    return {
        "pred": pred.astype(np.int64),
        "top_k": order.astype(np.int64),
        "top_k_prob": np.take_along_axis(p, order, axis=1),
        "top_k_hit": hit,
        "p_true": p[np.arange(y.size), y].astype(np.float64),
    }


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    top_k_hit: np.ndarray | None = None,
    p_true: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Acurácia, precisão/revocação/F1 (micro, macro e ponderadas), top-k e perda logarítmica.

    ``weights``: multiplicidade de cada imagem (bootstrap); ``None`` = 1. Médias macro e ponderadas sobre as
    classes com suporte (alguma imagem verdadeira) na amostra; precisão de uma classe nunca predita = 0
    (``zero_division=0`` do scikit-learn, que dá os mesmos números com ``labels`` = essas classes). Micro =
    acurácia (um rótulo por imagem), que é o que o torchmetrics do notebook calcula por padrão.
    """
    y = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    w = np.ones(y.size, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    n = float(w.sum())
    if n <= 0:
        raise ValueError("nenhuma imagem para avaliar")
    c = int(num_classes)
    correct = y == yp
    support = np.bincount(y, weights=w, minlength=c)
    predicted = np.bincount(yp, weights=w, minlength=c)
    tp = np.bincount(y[correct], weights=w[correct], minlength=c)
    present = support > 0
    precision = np.divide(tp, predicted, out=np.zeros(c), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(c), where=present)
    denom = support + predicted
    f1 = np.divide(2.0 * tp, denom, out=np.zeros(c), where=denom > 0)
    sup = support[present]
    accuracy = float(tp.sum() / n)
    out = {
        "n_images": int(n) if weights is None else n,
        "n_classes_evaluated": int(present.sum()),
        "accuracy": accuracy,
        "precision_micro": accuracy,
        "recall_micro": accuracy,
        "f1_micro": accuracy,
        "precision_macro": float(precision[present].mean()),
        "recall_macro": float(recall[present].mean()),
        "f1_macro": float(f1[present].mean()),
        "precision_weighted": float((precision[present] * sup).sum() / sup.sum()),
        "recall_weighted": float((recall[present] * sup).sum() / sup.sum()),
        "f1_weighted": float((f1[present] * sup).sum() / sup.sum()),
        "predicted_outside_support": float(predicted[~present].sum() / n),
    }
    if top_k_hit is not None:
        out["top_k_accuracy"] = float((w * np.asarray(top_k_hit, dtype=np.float64)).sum() / n)
    if p_true is not None:
        clipped = np.clip(np.asarray(p_true, dtype=np.float64), _LOG_EPS, 1.0 - _LOG_EPS)
        out["log_loss"] = float((w * -np.log(clipped)).sum() / n)
    return out


def bootstrap_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    top_k_hit: np.ndarray,
    p_true: np.ndarray,
    n_boot: int,
    seed: Any,
    ci_level: float = 0.95,
) -> dict[str, dict]:
    """IC percentil por bootstrap de IMAGENS de teste (reamostragem com reposição, ``n_boot`` réplicas).

    Cada réplica recalcula as métricas com as multiplicidades sorteadas (as classes da média macro são as
    presentes na réplica). Devolve ``{métrica: Estimate.to_dict()}`` (estimativa = valor nos dados originais).
    """
    from irisauth.metrics.bootstrap import Estimate

    y = np.asarray(y_true, dtype=np.int64)
    n = y.size
    rng = np.random.default_rng(seed)
    point = classification_metrics(y, y_pred, num_classes, top_k_hit, p_true)
    samples = {name: np.empty(int(n_boot), dtype=np.float64) for name in BOOTSTRAP_METRICS}
    for b in range(int(n_boot)):
        weights = np.bincount(rng.integers(0, n, size=n), minlength=n)
        rep = classification_metrics(y, y_pred, num_classes, top_k_hit, p_true, weights=weights)
        for name in BOOTSTRAP_METRICS:
            samples[name][b] = rep[name]
    return {
        name: Estimate.from_samples(name, point[name], samples[name], ci_level).to_dict()
        for name in BOOTSTRAP_METRICS
    }


# ----------------------------------------------------------------------------
# Arquivos auxiliares (descarga para o disco, trava, histórico)
# ----------------------------------------------------------------------------

def _flush(path: Path) -> None:
    """Descarrega um arquivo ou diretório para o disco (melhor esforço; ``F_FULLFSYNC`` no macOS)."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        full = getattr(fcntl, "F_FULLFSYNC", None)
        if full is not None and path.is_file():
            try:
                fcntl.fcntl(fd, full)
                return
            except OSError:
                pass
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _acquire_lock(cfg, seed: int) -> int:
    """Toma a trava do treino (``<artifacts>/train.lock``, a mesma do sistema A); falha se outro treino a detém."""
    path = lock_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            holder = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
        except OSError:
            holder = ""
        os.close(fd)
        raise RuntimeError(
            f"já há um treino em andamento neste diretório de artefatos ({holder or 'detentor desconhecido'}; "
            f"trava {path}). É um treino por vez (sistema A, variantes e experimento-ponte); nada foi alterado."
        ) from None
    except BaseException:
        os.close(fd)
        raise
    info = {"pid": os.getpid(), "started_at": common.now_iso(), "task": TASK, "seed": int(seed),
            "command": " ".join(sys.argv)}
    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (json.dumps(info, ensure_ascii=False) + "\n").encode("utf-8"))
    except OSError:
        pass
    return fd


def _release_lock(fd: int | None) -> None:
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    os.close(fd)


def _write_history(path: Path, rows: Sequence[Mapping]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in HISTORY_COLUMNS})
    tmp.replace(path)


def _archive_attempt(out_dir: Path) -> Path | None:
    """Move o conteúdo de ``out_dir`` (menos ``tentativas/``) para ``tentativas/<data UTC>/``."""
    items = [p for p in out_dir.iterdir() if p.name != ATTEMPTS_DIRNAME] if out_dir.is_dir() else []
    if not items:
        return None
    target = out_dir / ATTEMPTS_DIRNAME / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    target.mkdir(parents=True, exist_ok=False)
    for item in items:
        os.replace(item, target / item.name)
    return target


def _versions() -> dict:
    import platform

    import cv2
    import keras
    import tensorflow as tf

    return {"python": platform.python_version(), "platform": platform.platform(), "tensorflow": tf.__version__,
            "keras": keras.__version__, "numpy": np.__version__, "opencv": cv2.__version__}


# ----------------------------------------------------------------------------
# Lotes
# ----------------------------------------------------------------------------

def _batch_sequence(images: np.ndarray, rows: np.ndarray, labels: np.ndarray, batch_size: int,
                    shuffle_seed: int | None = None):
    """``keras.utils.PyDataset`` com os lotes (uint8 -> float32 / 255, canal único) de uma parte da partição.

    Com ``shuffle_seed``, ``set_epoch(e)`` sorteia a ordem da época ``e`` com
    ``numpy.random.default_rng([shuffle_seed, e])`` (determinística e retomável); sem ela, a ordem é a da parte.
    """
    import keras

    class _Batches(keras.utils.PyDataset):
        def __init__(self):
            super().__init__(workers=1, use_multiprocessing=False)
            self.rows = np.asarray(rows, dtype=np.int64)
            self.order = np.arange(self.rows.size)

        def set_epoch(self, epoch: int) -> None:
            if shuffle_seed is not None:
                self.order = np.random.default_rng([int(shuffle_seed), int(epoch)]).permutation(self.rows.size)

        def __len__(self) -> int:
            return int(math.ceil(self.rows.size / int(batch_size)))

        def __getitem__(self, index: int):
            pick = self.rows[self.order[index * int(batch_size):(index + 1) * int(batch_size)]]
            x = (np.asarray(images[pick], dtype=np.float32) / np.float32(255.0))[..., None]
            return x, np.asarray(labels[pick], dtype=np.int32)

    return _Batches()


def _predict(model, images: np.ndarray, rows: np.ndarray, batch_size: int) -> np.ndarray:
    out = []
    for start in range(0, rows.size, int(batch_size)):
        pick = rows[start:start + int(batch_size)]
        x = (np.asarray(images[pick], dtype=np.float32) / np.float32(255.0))[..., None]
        out.append(np.asarray(model.predict_on_batch(x), dtype=np.float32))
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------
# Checkpoint por época
# ----------------------------------------------------------------------------

def _save_checkpoint(out_dir: Path, model, state: dict, improved: bool) -> None:
    """Grava o estado da época em ``checkpoint.new`` e só então troca pelo anterior (queda nunca deixa os dois ruins)."""
    current = out_dir / CHECKPOINT_DIRNAME
    new = out_dir / (CHECKPOINT_DIRNAME + ".new")
    old = out_dir / (CHECKPOINT_DIRNAME + ".old")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    model.save_weights(new / "last.weights.h5")
    np.savez(new / "optimizer.npz", **{f"v{i}": np.asarray(v) for i, v in enumerate(model.optimizer.variables)})
    if improved or not (current / "best.keras").is_file():
        model.save(new / "best.keras")
    else:
        try:
            os.link(current / "best.keras", new / "best.keras")
        except OSError:
            shutil.copy2(current / "best.keras", new / "best.keras")
    (new / "state.json").write_text(json.dumps(common.to_jsonable(state), indent=1, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    for name in CHECKPOINT_FILES:
        _flush(new / name)
    _flush(new)
    shutil.rmtree(old, ignore_errors=True)
    if current.exists():
        current.rename(old)
    new.rename(current)
    _flush(out_dir)
    shutil.rmtree(old, ignore_errors=True)


def _read_checkpoint(out_dir: Path) -> tuple[Path, dict] | None:
    """Checkpoint íntegro mais recente (``checkpoint`` ou ``checkpoint.old``), ou ``None``; danificado = ERRO."""
    problems = []
    for name in (CHECKPOINT_DIRNAME, CHECKPOINT_DIRNAME + ".old"):
        directory = out_dir / name
        if not directory.exists():
            continue
        try:
            for file in CHECKPOINT_FILES:
                if not (directory / file).is_file() or (directory / file).stat().st_size == 0:
                    raise ValueError(f"{file} ausente ou vazio")
            state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
            if not isinstance(state, dict) or not _is_int(state.get("epochs_done")) or state["epochs_done"] < 1:
                raise ValueError("state.json inválido")
        except (OSError, ValueError) as exc:
            problems.append(f"{name}: {exc}")
            continue
        if problems:
            log.warning("checkpoint danificado (%s); retomando de %s", "; ".join(problems), directory)
        return directory, state
    if problems:
        raise RuntimeError(
            f"há um treino interrompido em {out_dir}, mas o checkpoint está danificado ({'; '.join(problems)}). "
            "O treino não recomeça do zero em silêncio: use --force para arquivar a tentativa e treinar do zero."
        )
    return None


def _restore_checkpoint(directory: Path, model) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
        model.load_weights(directory / "last.weights.h5")
    optimizer = model.optimizer
    optimizer.build(model.trainable_variables)
    with np.load(directory / "optimizer.npz") as saved:
        if len(saved.files) != len(optimizer.variables):
            raise RuntimeError("checkpoint incompatível com o otimizador atual; use --force para treinar do zero")
        for i, variable in enumerate(optimizer.variables):
            variable.assign(saved[f"v{i}"])


# ----------------------------------------------------------------------------
# Treino de uma execução
# ----------------------------------------------------------------------------

def _check_existing(out_dir: Path, payload: Mapping, fingerprint: str, force: bool) -> str:
    """``"done"`` (concluída e igual), ``"resume"``/``"new"``; diferente sem ``--force`` = ERRO; com ``--force``, arquiva."""
    meta_path = out_dir / META_FILENAME
    stored = common.read_json(meta_path) if meta_path.is_file() else None
    ckpt = None if stored is not None else _read_checkpoint(out_dir) if out_dir.is_dir() else None
    stored_payload = stored.get("fingerprint_payload") if stored else (ckpt[1].get("fingerprint_payload") if ckpt else None)
    stored_fp = stored.get("fingerprint") if stored else (ckpt[1].get("fingerprint") if ckpt else None)
    if force:
        archived = _archive_attempt(out_dir) if out_dir.is_dir() else None
        if archived is not None:
            log.warning("--force: tentativa anterior arquivada em %s", archived)
        return "new"
    if stored_fp is None:
        # Sobras de uma primeira época interrompida (log, histórico vazio, checkpoint.new) não impedem recomeçar.
        harmless = {ATTEMPTS_DIRNAME, LOG_FILENAME, HISTORY_FILENAME, CHECKPOINT_DIRNAME + ".new"}
        leftovers = [p.name for p in out_dir.iterdir() if p.name not in harmless] if out_dir.is_dir() else []
        if leftovers:
            raise RuntimeError(
                f"{out_dir} tem arquivos sem metadados de execução ({', '.join(sorted(leftovers)[:5])}); "
                "use --force para arquivá-los e treinar do zero"
            )
        return "new"
    if stored_fp != fingerprint:
        diffs = payload_differences(stored_payload or {}, payload)
        raise RuntimeError(
            f"a execução em {out_dir} foi feita com outra configuração/dados ({'; '.join(diffs[:8]) or 'impressão digital'}). "
            "Restaure a configuração ou use --force (a tentativa anterior vai para tentativas/)."
        )
    if stored is not None:
        missing = [name for name in MODEL_FILES.values() if not (out_dir / name).is_file()]
        if stored.get("status") == "complete" and not missing:
            return "done"
        raise RuntimeError(f"execução em {out_dir} incompleta ({', '.join(missing) or stored.get('status')}); use --force")
    return "resume"


def train_run(cfg, seed: int, settings: Mapping | None = None, data: PonteData | None = None,
              force: bool = False, tf_info: Mapping | None = None) -> dict:
    """Treina (ou retoma, ou reaproveita) a execução de uma semente; devolve o ``run_meta.json``.

    Chame ``irisauth.config.configure_tensorflow`` antes (``run_ponte`` faz isso uma vez por processo).
    """
    settings = settings or ponte_settings(cfg)
    data = data or load_ponte_data(cfg, settings)
    payload = run_fingerprint_payload(cfg, settings, seed, data)
    fingerprint = fingerprint_of(payload)
    out_dir = run_dir(cfg, seed)
    lock_fd = _acquire_lock(cfg, seed)
    handler = None
    # O train.log tem de receber as linhas INFO deste pacote mesmo quando a função é chamada como biblioteca
    # (sem setup_logging, o nível efetivo é WARNING) ou depois que outra biblioteca mudou o nível; o nível
    # anterior é restaurado no fim.
    package_logger = logging.getLogger("irisauth")
    previous_level = package_logger.level
    if package_logger.getEffectiveLevel() > logging.INFO:
        package_logger.setLevel(logging.INFO)
    try:
        status = _check_existing(out_dir, payload, fingerprint, force)
        if status == "done":
            log.info("semente %d: execução concluída com a mesma impressão digital; nada a treinar (%s)", seed, out_dir)
            return common.read_json(out_dir / META_FILENAME)
        out_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(out_dir / LOG_FILENAME, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
        package_logger.addHandler(handler)
        return _train(cfg, int(seed), settings, data, payload, fingerprint, out_dir, status, tf_info or {})
    finally:
        if handler is not None:
            package_logger.removeHandler(handler)
            handler.close()
        package_logger.setLevel(previous_level)
        _release_lock(lock_fd)


def _train(cfg, seed, settings, data, payload, fingerprint, out_dir, status, tf_info) -> dict:
    import keras

    spec = ponte_model_spec(cfg)
    split = notebook_split(data.n_images, seed, settings["train_fraction"], settings["val_fraction"])
    summary = split_summary(data, split)
    epochs = int(settings["epochs"])
    model = build_ponte_model(spec, data.n_classes, settings["learning_rate"])
    train_seq = _batch_sequence(data.images, split["train"], data.labels, settings["batch_size"], shuffle_seed=seed)
    val_seq = _batch_sequence(data.images, split["val"], data.labels, settings["batch_size"])
    resume = _read_checkpoint(out_dir) if status == "resume" else None
    if resume is not None:
        directory, saved = resume
        _restore_checkpoint(directory, model)
        state = saved["callbacks"]
        history = list(saved["history"])
        start = int(saved["epochs_done"])
        resumed = list(saved.get("resumed_at_epochs", [])) + [start]
        model.optimizer.learning_rate = float(state["learning_rate"])
        keras.utils.set_random_seed(int(np.random.default_rng([seed, start]).integers(0, 2**31 - 1)))
        log.info("semente %d: retomando depois da época %d (%s)", seed, start, directory)
    else:
        state = new_callback_state(settings["learning_rate"])
        history, start, resumed = [], 0, []
        keras.utils.set_random_seed(seed)
    log.info(
        "semente %d%s: %d classes, %d/%d/%d imagens (treino/validação/teste), %d passos por época, até %d épocas, "
        "dispositivo %s; %d classes sem imagem de teste", seed, " (a do notebook)" if seed == NOTEBOOK_SEED else "",
        data.n_classes, summary["n_train"], summary["n_val"], summary["n_test"], len(train_seq), epochs,
        tf_info.get("device", "?"), summary["classes_without_test"],
    )
    started = time.time()
    stop_reason = "max_epochs"
    if state.get("stopped_epoch") is not None:
        stop_reason = "early_stopping"
    for epoch in range(start + 1, epochs + 1):
        if state.get("stopped_epoch") is not None:
            break
        train_seq.set_epoch(epoch)
        t0 = time.time()
        fit = model.fit(train_seq, validation_data=val_seq, epochs=epoch, initial_epoch=epoch - 1, verbose=0)
        seconds = time.time() - t0
        logs = {k: float(v[-1]) for k, v in fit.history.items()}
        lr_used = float(state["learning_rate"])
        state, events = callback_step(state, epoch, logs["val_loss"], settings)
        if events["new_learning_rate"] is not None:
            model.optimizer.learning_rate = events["new_learning_rate"]
        mem = memory_status()
        history.append({
            "epoch": epoch, "learning_rate": lr_used, "loss": logs.get("loss"), "accuracy": logs.get("accuracy"),
            "val_loss": logs.get("val_loss"), "val_accuracy": logs.get("val_accuracy"),
            "es_wait": state["es_wait"], "rlr_wait": state["rlr_wait"], "is_best_val_loss": events["improved"],
            "lr_reduced": events["new_learning_rate"] is not None, "train_seconds": round(seconds, 2),
            "rss_mb": mem["rss_mb"], "mem_available_mb": mem["mem_available_mb"],
        })
        ckpt_state = {
            "task": TASK, "seed": seed, "fingerprint": fingerprint, "fingerprint_payload": payload,
            "epochs_done": epoch, "callbacks": state, "history": history, "resumed_at_epochs": resumed,
        }
        _save_checkpoint(out_dir, model, ckpt_state, events["improved"])
        _write_history(out_dir / HISTORY_FILENAME, history)
        log.info(
            "época %d/%d: loss %.4f acc %.4f val_loss %.4f val_acc %.4f lr %.3g%s%s (%.1f s)",
            epoch, epochs, logs.get("loss", float("nan")), logs.get("accuracy", float("nan")), logs["val_loss"],
            logs.get("val_accuracy", float("nan")), lr_used, " [melhor val_loss]" if events["improved"] else "",
            f" -> lr {events['new_learning_rate']:.3g}" if events["new_learning_rate"] is not None else "", seconds,
        )
        if events["stop"]:
            stop_reason = "early_stopping"
            break
    epochs_done = len(history)
    if epochs_done == 0:
        raise RuntimeError("nenhuma época foi treinada")
    model.save(out_dir / MODEL_FILES[MODEL_FINAL])
    shutil.copy2(out_dir / CHECKPOINT_DIRNAME / "best.keras", out_dir / MODEL_FILES[MODEL_BEST])
    for name in MODEL_FILES.values():
        _flush(out_dir / name)
    last = history[-1]
    meta = {
        "task": TASK,
        "status": "complete",
        "exploratory": True,
        "closed_set": True,
        "closed_set_note": CLOSED_SET_NOTE,
        "seed": seed,
        "is_notebook_seed": seed == NOTEBOOK_SEED,
        "profile": str(cfg.get("profile", "?")),
        "fingerprint": fingerprint,
        "fingerprint_payload": payload,
        "split": summary,
        "model": {
            "spec": spec.to_dict(), "head": HEAD_RULE, "params": int(model.count_params()),
            "trainable_params": int(sum(int(np.prod(v.shape)) for v in model.trainable_weights)),
            "files": dict(MODEL_FILES),
        },
        "training": {
            "epochs_limit": epochs, "epochs_done": epochs_done, "stop_reason": stop_reason,
            "best_val_loss_epoch": state["best_epoch"], "best_val_loss": state["mcp_best"],
            "lr_reduction_epochs": state["lr_reductions"], "final_learning_rate": state["learning_rate"],
            "last_train_accuracy": last["accuracy"], "last_train_loss": last["loss"],
            "last_val_accuracy": last["val_accuracy"], "last_val_loss": last["val_loss"],
            "seconds_this_segment": round(time.time() - started, 1),
            "seconds_total": round(float(sum(float(r["train_seconds"]) for r in history)), 1),
            "resumed_at_epochs": resumed,
        },
        "differences_from_notebook": notebook_differences(spec, settings),
        "unavoidable_differences": list(UNAVOIDABLE_DIFFERENCES),
        "nondeterminism_note": NONDETERMINISM_NOTE,
        "device": tf_info.get("device"),
        "tensorflow_config": dict(tf_info),
        "versions": _versions(),
        **code_identity(),
        "finished_at": common.now_iso(),
    }
    common.write_json(out_dir / META_FILENAME, meta)
    _flush(out_dir / META_FILENAME)
    shutil.rmtree(out_dir / CHECKPOINT_DIRNAME, ignore_errors=True)
    log.info("semente %d: %d épocas (%s); menor val_loss na época %s", seed, epochs_done, stop_reason,
             state["best_epoch"])
    return meta


# ----------------------------------------------------------------------------
# Avaliação de uma execução
# ----------------------------------------------------------------------------

def _prediction_rows(data: PonteData, test: np.ndarray, arrays: Mapping[str, np.ndarray]) -> list[dict]:
    rows = []
    classes = data.classes
    for j, i in enumerate(test.tolist()):
        rows.append({
            "image_id": data.image_ids[i],
            "true_class": classes[int(data.labels[i])],
            "pred_class": classes[int(arrays["pred"][j])],
            "pred_prob": float(arrays["top_k_prob"][j, 0]),
            "true_prob": float(arrays["p_true"][j]),
            "correct": bool(arrays["pred"][j] == data.labels[i]),
            "top_k_hit": bool(arrays["top_k_hit"][j]),
            "top_k_classes": ";".join(classes[int(c)] for c in arrays["top_k"][j]),
            "top_k_probs": ";".join(f"{float(p):.6g}" for p in arrays["top_k_prob"][j]),
        })
    return rows


def evaluate_run(cfg, seed: int, settings: Mapping | None = None, data: PonteData | None = None,
                 force: bool = False) -> dict:
    """Avalia os dois modelos da execução no TESTE e grava métricas, IC e predições brutas por imagem.

    Refeita só se o ``metricas.json`` faltar, se a impressão digital do modelo ou os parâmetros da avaliação
    mudarem, ou com ``force``.
    """
    import keras

    settings = settings or ponte_settings(cfg)
    data = data or load_ponte_data(cfg, settings)
    out_dir = run_dir(cfg, seed)
    meta = common.read_json(out_dir / META_FILENAME)
    if not meta or meta.get("status") != "complete":
        raise FileNotFoundError(f"execução da semente {seed} não concluída: {out_dir / META_FILENAME}")
    payload = run_fingerprint_payload(cfg, settings, seed, data)
    if meta.get("fingerprint") != fingerprint_of(payload):
        diffs = payload_differences(meta.get("fingerprint_payload") or {}, payload)
        raise RuntimeError(f"o modelo em {out_dir} é de outra configuração/dados ({'; '.join(diffs[:8])}); treine de novo")
    res_dir = run_results_dir(cfg, seed)
    info = common.ensure_profile_marker(ponte_results_dir(cfg), cfg)
    evals = eval_settings(settings)
    metrics_path = res_dir / METRICS_FILENAME
    previous = common.read_json(metrics_path)
    if (not force and previous and previous.get("fingerprint") == meta["fingerprint"]
            and previous.get("eval_settings") == evals
            and previous.get("model_finished_at") == meta.get("finished_at")):
        log.info("semente %d: métricas já calculadas para este modelo (%s)", seed, metrics_path)
        return previous
    split = notebook_split(data.n_images, seed, settings["train_fraction"], settings["val_fraction"])
    test = np.asarray(split["test"])
    y = data.labels[test].astype(np.int64)
    models: dict[str, dict] = {}
    for which in EVAL_MODELS:
        model = keras.saving.load_model(out_dir / MODEL_FILES[which], compile=False)
        probs = _predict(model, data.images, test, settings["eval_batch_size"])
        arrays = per_image_arrays(y, probs, settings["top_k"])
        npz = out_dir / f"predicoes_teste_{which}.npz"
        tmp = npz.with_name(npz.stem + ".tmp.npz")
        np.savez_compressed(
            tmp, image_ids=data.image_ids[test].astype(np.str_), labels=y.astype(np.int32),
            probabilities=probs.astype(np.float32), classes=np.asarray(data.classes, dtype=np.str_),
            meta=np.asarray(json.dumps({"task": TASK, "seed": seed, "model": which, "part": "test",
                                        "fingerprint": meta["fingerprint"], "closed_set_note": CLOSED_SET_NOTE},
                                       ensure_ascii=False)),
        )
        tmp.replace(npz)
        point = classification_metrics(y, arrays["pred"], data.n_classes, arrays["top_k_hit"], arrays["p_true"])
        boot = bootstrap_classification(
            y, arrays["pred"], data.n_classes, arrays["top_k_hit"], arrays["p_true"], settings["n_boot"],
            [int(settings["bootstrap_seed"]), int(seed)], settings["ci_level"],   # mesmas réplicas para os dois modelos
        )
        csv_path = common.write_csv(res_dir / f"predicoes_teste_{which}.csv", _prediction_rows(data, test, arrays))
        # caminhos relativos à raiz do projeto (19/11/2026); ponte_report resolve os dois formatos
        models[which] = {"label": MODEL_LABELS[which], "metrics": point, "bootstrap": boot,
                         "predictions_npz": common.project_path(npz, cfg),
                         "predictions_csv": common.project_path(csv_path, cfg)}
        del model
        keras.backend.clear_session()
    history_src = out_dir / HISTORY_FILENAME
    if history_src.is_file():
        shutil.copy2(history_src, res_dir / "historico.csv")
    result = {
        "task": TASK,
        "exploratory": True,
        "closed_set": True,
        "closed_set_note": CLOSED_SET_NOTE,
        "exploratory_note": EXPLORATORY_NOTE,
        "profile": info["profile"],
        "is_result": info["is_result"],
        "aviso": info["warning"],
        "seed": int(seed),
        "is_notebook_seed": int(seed) == NOTEBOOK_SEED,
        "fingerprint": meta["fingerprint"],
        "model_finished_at": meta.get("finished_at"),
        "eval_settings": evals,
        "primary_model": MODEL_FINAL,
        "split": meta["split"],
        "training": meta["training"],
        "model": meta["model"],
        "models": models,
        "metric_definitions": {
            "accuracy": "top-1 sobre as imagens de teste",
            "micro": "precisão = revocação = F1 = acurácia (um rótulo por imagem); é o padrão do torchmetrics usado no notebook",
            "macro": "média simples, entre as classes com imagem de teste, da precisão/revocação/F1 da classe "
                     "(precisão de classe nunca predita = 0)",
            "weighted": "média ponderada pelo número de imagens de teste da classe",
            "top_k_accuracy": f"classe verdadeira entre as {settings['top_k']} mais prováveis",
            "log_loss": "perda de entropia cruzada média no teste (probabilidades recortadas em [1e-7, 1 - 1e-7])",
            "ci": f"IC percentil de {100 * settings['ci_level']:.0f}% por bootstrap de imagens de teste "
                  f"({settings['n_boot']} réplicas)",
        },
        "differences_from_notebook": meta.get("differences_from_notebook", []),
        "unavoidable_differences": meta.get("unavoidable_differences", list(UNAVOIDABLE_DIFFERENCES)),
        "versions": meta.get("versions"),
        "device": meta.get("device"),
        "generated_at": common.now_iso(),
    }
    common.write_json(metrics_path, result)
    acc = models[MODEL_FINAL]["bootstrap"]["accuracy"]
    log.info("semente %d: acurácia de teste do modelo final %.4f (IC %.4f a %.4f); F1 macro %.4f", seed,
             acc["estimate"], acc["ci_low"], acc["ci_high"], models[MODEL_FINAL]["metrics"]["f1_macro"])
    return result


# ----------------------------------------------------------------------------
# Plano, orquestração e CLI
# ----------------------------------------------------------------------------

def plan_run(cfg, seeds: Sequence[int] | None = None, epochs: int | None = None) -> dict:
    """Plano sem TensorFlow e sem gravar nada: partição, impressão digital e o que seria feito por semente."""
    settings = ponte_settings(cfg)
    if epochs is not None:
        settings["epochs"] = int(epochs)
    chosen = list(seeds) if seeds else settings["seeds"]
    data = load_ponte_data(cfg, settings, load_images=False)
    spec = ponte_model_spec(cfg)
    runs = []
    for seed in chosen:
        payload = run_fingerprint_payload(cfg, settings, seed, data)
        fp = fingerprint_of(payload)
        out_dir = run_dir(cfg, seed)
        stored = common.read_json(out_dir / META_FILENAME)
        if stored and stored.get("fingerprint") == fp and stored.get("status") == "complete":
            action = "reaproveitar (concluída com a mesma impressão digital)"
        elif stored and stored.get("fingerprint") != fp:
            action = "RECUSAR (concluída com outra impressão digital; --force arquiva e treina de novo)"
        elif (out_dir / CHECKPOINT_DIRNAME).exists() or (out_dir / (CHECKPOINT_DIRNAME + ".old")).exists():
            action = "retomar do checkpoint (se a impressão digital conferir)"
        else:
            action = "treinar do zero"
        split = notebook_split(data.n_images, seed, settings["train_fraction"], settings["val_fraction"])
        summary = split_summary(data, split)
        runs.append({"seed": int(seed), "notebook_seed": int(seed) == NOTEBOOK_SEED, "fingerprint": fp,
                     "action": action, "out_dir": str(out_dir), "split": summary,
                     "steps_per_epoch": int(math.ceil(summary["n_train"] / settings["batch_size"]))})
    return {"profile": str(cfg.get("profile", "?")), "n_images": data.n_images, "n_classes": data.n_classes,
            "settings": settings, "differences_from_notebook": notebook_differences(spec, settings), "runs": runs,
            "lock": str(lock_path(cfg))}


def _format_plan(plan: Mapping) -> list[str]:
    lines = [
        f"experimento-ponte (conjunto FECHADO, exploratório), perfil {plan['profile']}: "
        f"{plan['n_images']} imagens, {plan['n_classes']} classes; até {plan['settings']['epochs']} épocas, "
        f"lote {plan['settings']['batch_size']}; trava {plan['lock']}",
    ]
    for diff in plan["differences_from_notebook"]:
        lines.append(f"  diferença em relação ao notebook: {diff}")
    for run in plan["runs"]:
        s = run["split"]
        lines.append(
            f"  semente {run['seed']}{' (notebook)' if run['notebook_seed'] else ''}: {run['action']}; "
            f"{s['n_train']}/{s['n_val']}/{s['n_test']} imagens, {run['steps_per_epoch']} passos por época, "
            f"{s['classes_without_test']} classes sem imagem de teste, {s['test_identical_to_train']} imagens de teste "
            f"idênticas a uma de treino; impressão digital {run['fingerprint'][:16]}; saída {run['out_dir']}"
        )
    return lines


def run_ponte(cfg, seeds: Sequence[int] | None = None, epochs: int | None = None, device: str | None = None,
              force: bool = False, report: bool = True) -> dict:
    """Treina e avalia as sementes pedidas (padrão: ``ponte.seeds``) e, com ``report``, gera o relatório."""
    settings = ponte_settings(cfg)
    if epochs is not None:
        if int(epochs) < 1:
            raise ValueError("--epochs deve ser >= 1")
        settings["epochs"] = int(epochs)
    chosen = [int(s) for s in (seeds or settings["seeds"])]
    for seed in chosen:
        seed_tag(seed)
    info = common.profile_info(cfg)
    if info["warning"]:
        log.warning(info["warning"])
    common.ensure_profile_marker(ponte_results_dir(cfg), cfg)
    data = load_ponte_data(cfg, settings)
    tf_info = configure_tensorflow(cfg, device=device)
    done = {}
    for seed in chosen:
        train_run(cfg, seed, settings, data, force=force, tf_info=tf_info)
        done[seed] = evaluate_run(cfg, seed, settings, data, force=force)
    out = {"seeds": chosen, "metrics": {s: str(run_results_dir(cfg, s) / METRICS_FILENAME) for s in chosen}}
    if report:
        from irisauth.experiments import ponte_report

        out["report"] = ponte_report.report(cfg, settings=settings)
    return out


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Experimento-ponte: reproduz a prova de conceito (identificação em conjunto FECHADO, exploratória)."
    )
    add_config_argument(parser)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="sementes a executar (padrão: ponte.seeds; a primeira é a do notebook)")
    parser.add_argument("--epochs", type=int, default=None, help="limite de épocas (padrão: ponte.epochs)")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default=None,
                        help="dispositivo do TensorFlow (padrão: IRISAUTH_DEVICE ou runtime.device)")
    parser.add_argument("--force", action="store_true",
                        help="arquiva a tentativa anterior de cada semente e treina e avalia de novo")
    parser.add_argument("--dry-run", action="store_true", help="mostra o plano sem TensorFlow e sem gravar nada")
    parser.add_argument("--no-report", action="store_true", help="não gera o relatório ao fim")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    if args.dry_run:
        for line in _format_plan(plan_run(cfg, args.seeds, args.epochs)):
            print(line)
        return 0
    out = run_ponte(cfg, seeds=args.seeds, epochs=args.epochs, device=args.device, force=args.force,
                    report=not args.no_report)
    for seed, path in out["metrics"].items():
        print(f"semente {seed}: {path}")
    if out.get("report"):
        print(f"relatório: {out['report']['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
