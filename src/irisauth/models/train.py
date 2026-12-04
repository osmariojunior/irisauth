"""Treino do sistema A (CNN livre de segmentação + cabeça ArcFace) para um fold.

Uso:
    python -m irisauth.models.train --config configs/full.yaml --fold 0 [--epochs N] [--force] [--dry-run] [--extend]

A repetição do experimento é o FOLD da validação cruzada por indivíduo (inteiro de 0 a
``n_folds - 1``). O índice do fold só entra em caminhos, nomes e conferências; a semente de
todos os geradores aleatórios é ``irisauth.data.layout.fold_seed(cfg, fold)``.

O que é feito:
    1. lê o cache pré-processado do Thousand e a partição do fold; as classes de treino são
       (indivíduo, olho) dos indivíduos de TREINO;
    2. treina a CNN da prova de conceito com cabeça ArcFace (Adam, lote 32, como no notebook),
       com aumento de dados e aquecimento da margem;
    3. ao fim de cada época calcula a EER de VALIDAÇÃO EM CONJUNTO ABERTO: embeddings das imagens
       dos indivíduos de validação (que não são classes de treino), cosseno nos pares de
       ``thousand_val_fold<K>`` e ``irisauth.metrics.biometric``. Essa EER (e não a perda) comanda
       a seleção do modelo, a redução da taxa de aprendizado e a parada antecipada;
    4. grava em ``<artifacts>/e1/fold<K>/``: ``model.keras`` (modelo de inferência da época
       escolhida), ``model_meta.json``, ``history.csv``, ``train.log``, ``warmup_best.keras`` (melhor
       época do aquecimento da margem, só para análise de sensibilidade) e ``trainer_state/``
       (últimos pesos do modelo de treino, otimizador, estado e melhor modelo).

Os indivíduos de TESTE nunca são lidos aqui.

Regra de seleção (``epoch_bookkeeping``): seja ``W = arcface.margin_hold_epochs +
arcface.margin_warmup_epochs``. O modelo do fold é a época de MARGEM CHEIA (época > W) com a
menor EER de validação; a redução da taxa de aprendizado e a parada antecipada contam só
épocas de margem cheia (as referências e os contadores são zerados no início da época W + 1).
O melhor modelo do aquecimento fica em ``warmup_best.keras``. Um treino que termina antes da
primeira época de margem cheia fica com o melhor do aquecimento (``selected_during_warmup``).

Impressão digital (``training_fingerprint_payload``): cobre só o que determina o modelo (seções
``model``, ``train`` menos ``epochs``/``log_every_steps``/``eval_batch_size``, ``arcface``,
aumento de dados, ``preprocess``, precisão mista, fold, semente do fold, ``protocol.cv``,
variante, número de classes e os hashes de CONTEÚDO da partição, das linhas de treino e
validação do manifesto e dos pares de validação). Não entram outras seções da configuração,
hashes de bytes de arquivos, caminhos, o identificador do código nem o dispositivo. A mesma
impressão digital decide (a) se um checkpoint pode ser retomado e (b) se um modelo pronto pode
ser reaproveitado; ela e o seu conteúdo ficam em ``model_meta.json``.

Reaproveitamento: com ``model.keras`` e ``model_meta.json`` presentes e sem ``--force``, a
impressão digital é recalculada. Igual: nada é refeito. Diferente (ou metadados sem
``fingerprint_payload``): ERRO que lista as chaves divergentes; o modelo nunca é reaproveitado
em silêncio. Um modelo que terminou pelo limite de épocas só é aceito com o mesmo limite (ou,
depois de uma extensão, também com o limite anterior a ela).

Extensão (``--extend``, protocolo P4): um fold que terminou pelo limite de épocas
(``stop_reason = max_epochs``) pode ter o limite elevado UMA vez (``--epochs 150 --extend``). O
treino continua do estado guardado em ``trainer_state/`` (pesos do modelo de treino, otimizador,
contadores, histórico e melhor modelo; ``best.keras`` é recriado a partir de ``model.keras`` se
faltar), sem mudar mais nada: a impressão digital não inclui o limite de épocas. Antes de
continuar, ``model.keras`` e ``model_meta.json`` da execução até o limite anterior vão para
``tentativas/<data UTC>_extensao/``; a extensão fica registrada em ``model_meta.json``
(``extensions``) e em ``resumed_at_epochs``. Uma queda no meio da extensão é retomada pelo mesmo
comando.

Retomada: o estado completo (pesos, otimizador, contadores, histórico e melhor modelo) é gravado
e descarregado para o disco ao fim de cada época em ``checkpoint/``. Se o processo for
interrompido, o mesmo comando continua da última época concluída. Um checkpoint danificado gera
ERRO (o treino nunca recomeça do zero em silêncio). Para pausar, interrompa e repita o comando;
``--epochs`` menor não é pausa (finaliza o treino).

Trava: um treino por diretório de artefatos (``<artifacts>/train.lock``, ``flock`` exclusivo);
um segundo comando falha dizendo o PID do primeiro, sem alterar nada.

``--force``: primeiro valida configuração e dados (manifesto, partição, pares de validação e o cache
de imagens); depois ARQUIVA ``history.csv``, ``train.log``,
``model_meta.json`` e o ``state.json`` da tentativa anterior em ``tentativas/<data UTC>/`` e só
então treina do zero.

``--dry-run``: carrega tudo, constrói o modelo, mostra o plano e sai sem treinar e sem gravar
nada (não cria a pasta de saída, o log nem a trava).

Ajuste fino em duas fases (só para backbones pré-treinados; braço exploratório ``resnet50``,
``docs/variantes.md``): com ``train.frozen_backbone.epochs = F > 0``, as épocas 1 a F treinam só a
cabeça (backbone congelado, Adam com ``train.frozen_backbone.learning_rate``) e, a partir da época
F + 1, tudo é destravado e o treino segue com ``train.learning_rate`` e um otimizador novo (o modelo
de treino é compilado de novo). O cronograma da margem, a seleção do modelo, a redução da taxa e a
parada antecipada são as mesmas do tratamento principal. Os pesos pré-treinados são um arquivo
local conferido pelo SHA-256 antes de qualquer alteração em disco
(``irisauth.models.pretrained.check_pretrained_weights``); nada é baixado. Sem ``frozen_backbone``
(o tratamento principal), nada disso existe e a impressão digital não muda.

Reprodutibilidade: ver ``NONDETERMINISM_NOTE`` (gravada em ``model_meta.json``).
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import logging
import math
import os
import platform
import queue
import shutil
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from irisauth.config import (
    add_config_argument,
    cli_errors,
    configure_tensorflow,
    environment_report,
    load_config,
    setup_logging,
)
from irisauth.data import layout
from irisauth.data import segcache
from irisauth.data.preprocess import cache_paths, load_cache, read_cache_meta
from irisauth.models.augment import augment_batch, augment_config_from, batch_rng, content_box
from irisauth.models.embedder import META_FILENAME, MODEL_FILENAME
from irisauth.models.scoring import cosine_pair_scores, fmr_key, impostor_threshold_at_fmr, rates_at_threshold

log = logging.getLogger(__name__)

DATASET = "thousand"
HISTORY_FILENAME = "history.csv"
LOG_FILENAME = "train.log"
CHECKPOINT_DIRNAME = "checkpoint"
TRAINER_STATE_DIRNAME = "trainer_state"     # o checkpoint final, mantido depois de concluir
WARMUP_BEST_FILENAME = "warmup_best.keras"  # melhor modelo do aquecimento da margem
ATTEMPTS_DIRNAME = "tentativas"             # tentativas anteriores arquivadas pelo --force
LOCK_FILENAME = "train.lock"                # em <artifacts>/ (uma trava por diretório de artefatos)
CHECKPOINT_FILES = ("last.weights.h5", "optimizer.npz", "best.keras", "state.json")
# Parâmetros de ``TrainParams`` que NÃO entram na impressão digital: não mudam os pesos nem a
# época escolhida de um treino que chega ao fim pelas próprias regras.
FINGERPRINT_EXCLUDED_TRAIN_KEYS = ("epochs", "log_every_steps", "eval_batch_size")
# loss / train_acc: perda ArcFace (com a margem da época) e acurácia sobre os logits com margem.
# loss_no_margin / train_acc_no_margin: as mesmas grandezas sobre s*cos(theta), sem margem;
# são comparáveis entre épocas mesmo durante o aquecimento da margem.
# val_genuine_* / val_impostor_*: média e desvio padrão do cosseno dos pares de validação.
# rss_mb / mem_available_mb / swap_used_mb: memória do processo e do sistema ao fim da época
# (só registro; não se sabe se o RSS inclui as alocações do Metal).
HISTORY_COLUMNS = [
    "epoch", "margin", "learning_rate", "loss", "train_acc", "loss_no_margin", "train_acc_no_margin",
    "val_eer", "val_eer_threshold", "is_best", "train_seconds", "val_seconds", "images_per_second",
    "val_genuine_mean", "val_genuine_std", "val_impostor_mean", "val_impostor_std",
    "rss_mb", "mem_available_mb", "swap_used_mb",
]
NONDETERMINISM_NOTE = (
    "Partição, ordem dos lotes e aumento de dados são determinísticos dada a semente do fold. "
    "Inicialização, dropout e ruído gaussiano usam a semente do Keras (a semente do fold; em uma "
    "retomada, uma semente derivada dela e da época de retomada, registrada em resumed_at_epochs). "
    "As execuções NÃO são reprodutíveis bit a bit: nem na GPU (Metal), nem na CPU com várias threads "
    "(na revisão de 11/11/2026 duas execuções idênticas na CPU só coincidiram com uma thread intra-op "
    "e uma inter-op, ao dobro do tempo), e uma execução retomada usa outra sequência de dropout/ruído. "
    "Repetições com a mesma semente dão modelos estatisticamente equivalentes, não idênticos. "
    "model_sha256 identifica um ARQUIVO, não os pesos: o arquivo .keras embute a data de gravação, e "
    "dois arquivos com pesos idênticos têm hashes diferentes."
)


# ----------------------------------------------------------------------------
# Parâmetros de treino
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainParams:
    """Hiperparâmetros lidos de ``cfg.train`` e ``cfg.arcface`` (ponto de partida: notebook da PoC)."""

    batch_size: int
    epochs: int
    learning_rate: float
    optimizer: str
    weight_decay: float
    clipnorm: float | None
    early_stopping_patience: int
    early_stopping_min_delta: float
    reduce_lr_patience: int
    reduce_lr_factor: float
    reduce_lr_min_delta: float
    min_learning_rate: float
    eval_batch_size: int
    log_every_steps: int
    scale: float
    margin: float
    margin_start: float
    margin_hold_epochs: int
    margin_warmup_epochs: int
    # Ajuste fino em duas fases (backbones pré-treinados). Acrescentados depois do treino dos modelos
    # principais: com os valores padrão (sem fase congelada) ficam FORA de to_dict e, portanto, da
    # impressão digital (ver training_fingerprint_payload).
    frozen_epochs: int = 0
    frozen_learning_rate: float | None = None
    # Réplica de treino (bloco X01 da extensão de 20/11/2026): uma semente por fold que substitui a semente do
    # fold nas três fontes aleatórias do treino. Sem a chave ``train.replica_seeds`` fica ``None`` e FORA de
    # to_dict (a impressão digital dos modelos já treinados não muda).
    replica_seeds: tuple[int, ...] | None = None

    def to_dict(self) -> dict:
        out = dict(self.__dict__)
        for key, default in TRAIN_PARAMS_LATER_DEFAULTS.items():
            if out.get(key) == default:
                out.pop(key)
        return out


# Campos de ``TrainParams`` acrescentados depois do treino dos modelos principais e o valor que
# reproduz o comportamento anterior: nesse valor eles não aparecem em ``to_dict``.
TRAIN_PARAMS_LATER_DEFAULTS: dict[str, Any] = {"frozen_epochs": 0, "frozen_learning_rate": None, "replica_seeds": None}
# Fases do ajuste fino: "frozen" (backbone congelado, só a cabeça treina) e "full" (tudo treina).
PHASE_FROZEN = "frozen"
PHASE_FULL = "full"
# Réplica de treino (``train.replica_seeds``; só em arquivo de variante). O teto deixa a semente de retomada
# (semente + 1.000.003 x época, até a época 149) dentro do limite de ``numpy.random.seed`` (2**32 - 1).
REPLICA_SEED_MAX = 2**32 - 1 - 149 * 1_000_003
REPLICA_SCOPE = "inicialização, dropout, ruído, ordem dos lotes e aumento de dados"


def _replica_seeds_from_config(cfg) -> tuple[int, ...] | None:
    """``train.replica_seeds`` conferido (``None`` sem a chave, que é o comportamento de sempre).

    Com a chave (``ValueError`` fora disto): a configuração é de uma variante (o tratamento principal nunca
    aceita semente de réplica); lista com exatamente ``protocol.cv.n_folds`` inteiros (``bool`` não serve), uma
    semente por fold na ordem dos índices; cada uma entre 1 e ``REPLICA_SEED_MAX``; todas distintas; nenhuma
    igual a uma semente de ``protocol.fold_seeds``.
    """
    raw = cfg.train.get("replica_seeds")
    if raw is None:
        return None
    if layout.variant(cfg) is None:
        raise ValueError(
            "train.replica_seeds só é aceito em um arquivo de variante (chave de topo variant): o tratamento "
            "principal usa sempre a semente do fold"
        )
    total = layout.n_folds(cfg)
    if not isinstance(raw, (list, tuple)) or len(raw) != total:
        raise ValueError(
            f"train.replica_seeds deve ser uma lista com exatamente {total} sementes (uma por fold, na ordem dos "
            f"índices, como protocol.fold_seeds); recebido {raw!r}"
        )
    bad = [s for s in raw if isinstance(s, bool) or not isinstance(s, int)]
    if bad:
        raise ValueError(f"train.replica_seeds deve conter só inteiros; recebido {bad!r}")
    outside = [s for s in raw if not 1 <= s <= REPLICA_SEED_MAX]
    if outside:
        raise ValueError(
            f"train.replica_seeds: cada semente deve estar entre 1 e {REPLICA_SEED_MAX} (a semente de uma retomada, "
            f"semente + 1.000.003 x época, tem de caber em 2**32 - 1); fora do intervalo: {outside}"
        )
    if len(set(raw)) != len(raw):
        raise ValueError(f"train.replica_seeds deve ter sementes distintas: {list(raw)}")
    fold_seeds = [int(s) for s in cfg.protocol.fold_seeds]
    clash = [s for s in raw if s in fold_seeds]
    if clash:
        raise ValueError(
            f"train.replica_seeds repete semente(s) de protocol.fold_seeds ({clash}): a réplica tem de usar outra "
            "semente em todos os folds"
        )
    return tuple(int(s) for s in raw)


def training_seed(cfg, fold: int) -> int:
    """Semente das três fontes aleatórias do treino do fold (Keras, ordem dos lotes e aumento de dados).

    Sem ``train.replica_seeds`` é a semente do fold (``layout.fold_seed``), como sempre; com a chave (réplica de
    treino, só em variante), é ``replica_seeds[fold]``. Função pura: não importa o TensorFlow e não lê dados.
    """
    fold = layout.check_fold(cfg, fold)
    seeds = _replica_seeds_from_config(cfg)
    return layout.fold_seed(cfg, fold) if seeds is None else int(seeds[fold])


def train_params_from_config(cfg, epochs: int | None = None) -> TrainParams:
    train, arc = cfg.train, cfg.arcface
    optimizer = str(train.get("optimizer", "adam")).lower()
    if optimizer != "adam":
        raise ValueError(f"train.optimizer não suportado: {optimizer!r} (disponível: adam)")
    clipnorm = train.get("clipnorm")
    frozen = train.get("frozen_backbone") or {}
    if not hasattr(frozen, "get"):
        raise ValueError("train.frozen_backbone deve ser um mapeamento {epochs, learning_rate} ou null")
    frozen_epochs = int(frozen.get("epochs") or 0)
    frozen_lr = frozen.get("learning_rate")
    params = TrainParams(
        batch_size=int(train.batch_size),
        epochs=int(epochs if epochs is not None else train.epochs),
        learning_rate=float(train.learning_rate),
        optimizer=optimizer,
        weight_decay=float(train.get("weight_decay") or 0.0),
        clipnorm=float(clipnorm) if clipnorm else None,
        early_stopping_patience=int(train.early_stopping_patience),
        early_stopping_min_delta=float(train.get("early_stopping_min_delta", 0.0)),
        reduce_lr_patience=int(train.reduce_lr_patience),
        reduce_lr_factor=float(train.reduce_lr_factor),
        reduce_lr_min_delta=float(train.get("reduce_lr_min_delta", 1e-4)),
        min_learning_rate=float(train.get("min_learning_rate", 1e-6)),
        eval_batch_size=int(train.get("eval_batch_size", 64)),
        log_every_steps=int(train.get("log_every_steps", 50)),
        scale=float(arc.scale),
        margin=float(arc.margin),
        margin_start=float(arc.get("margin_start", 0.0)),
        margin_hold_epochs=int(arc.get("margin_hold_epochs", 0)),
        margin_warmup_epochs=int(arc.get("margin_warmup_epochs", 0)),
        frozen_epochs=frozen_epochs,
        frozen_learning_rate=float(frozen_lr) if frozen_epochs > 0 and frozen_lr is not None else None,
        replica_seeds=_replica_seeds_from_config(cfg),
    )
    if params.batch_size < 2:
        raise ValueError("train.batch_size deve ser >= 2 (BatchNormalization)")
    if params.epochs < 1:
        raise ValueError("o número de épocas deve ser >= 1")
    if not 0.0 < params.reduce_lr_factor < 1.0:
        raise ValueError("train.reduce_lr_factor deve estar em (0, 1)")
    if params.learning_rate <= 0:
        raise ValueError("train.learning_rate deve ser positivo")
    if params.margin_hold_epochs < 0 or params.margin_warmup_epochs < 0:
        raise ValueError("arcface.margin_hold_epochs e arcface.margin_warmup_epochs devem ser >= 0")
    if params.frozen_epochs < 0:
        raise ValueError("train.frozen_backbone.epochs deve ser >= 0")
    if params.frozen_epochs > 0 and (params.frozen_learning_rate is None or params.frozen_learning_rate <= 0):
        raise ValueError("train.frozen_backbone.learning_rate deve ser positivo quando train.frozen_backbone.epochs > 0")
    return params


def training_phase(params, epoch: int) -> str | None:
    """Fase da época ``epoch`` (base 0): ``"frozen"``, ``"full"`` ou ``None`` sem ajuste fino em fases."""
    frozen = int(getattr(params, "frozen_epochs", 0) or 0)
    if frozen <= 0:
        return None
    return PHASE_FROZEN if int(epoch) < frozen else PHASE_FULL


def phase_learning_rate(params, epoch: int) -> float:
    """Taxa de aprendizado inicial da fase da época ``epoch`` (fase congelada: a dela; senão ``learning_rate``)."""
    if training_phase(params, epoch) == PHASE_FROZEN:
        return float(params.frozen_learning_rate)
    return float(params.learning_rate)


def check_phase_config(spec, params) -> None:
    """Recusa (``ValueError``) uma fase congelada em um modelo sem backbone que possa ser congelado."""
    if int(params.frozen_epochs) > 0 and not spec.has_frozen_part:
        raise ValueError(
            f"train.frozen_backbone.epochs = {params.frozen_epochs}, mas o backbone {spec.backbone!r} não tem parte "
            "pré-treinada para congelar (a CNN da prova de conceito é treinada do zero)"
        )


def training_phases(params) -> list[dict]:
    """Descrição das fases do treino (registro em ``model_meta.json``; vazio sem ajuste fino em fases)."""
    frozen = int(params.frozen_epochs)
    if frozen <= 0:
        return []
    return [
        {"phase": PHASE_FROZEN, "first_epoch": 1, "last_epoch": frozen, "learning_rate": float(params.frozen_learning_rate),
         "trainable": "cabeça (BN-Dropout-FC-BN) e centros ArcFace; backbone congelado, BatchNorm do backbone em modo de "
                      "inferência"},
        {"phase": PHASE_FULL, "first_epoch": frozen + 1, "last_epoch": None, "learning_rate": float(params.learning_rate),
         "trainable": "todas as camadas (otimizador novo; redução da taxa e paradas pelas regras do principal); BatchNorm do backbone em modo de treino (o Keras 3 sobrepõe o training=False do grafo)"},
    ]


def full_margin_start(params) -> int:
    """``W``: índice (base 0) da primeira época de margem cheia = ``hold + warmup`` épocas de aquecimento."""
    return int(params.margin_hold_epochs) + int(params.margin_warmup_epochs)


def steps_per_epoch(n_train: int, batch_size: int) -> int:
    """Passos por época: lotes cheios mais o resto, se ele tiver pelo menos 2 imagens (BatchNormalization)."""
    remainder = int(n_train) % int(batch_size)
    return int(n_train) // int(batch_size) + (1 if remainder >= 2 else 0)


def _model_spec(cfg):
    """``ModelSpec`` a partir da configuração, sem importar o Keras antes de configurar o dispositivo."""
    from irisauth.models import modelspec

    return modelspec.model_spec_from_config(cfg)


def _check_training_fold(cfg, fold) -> int:
    """Índice do fold conferido: dentro de ``range(n_folds)`` e entre os folds a executar."""
    k = layout.check_fold(cfg, fold)
    chosen = layout.folds(cfg)
    if k not in chosen:
        raise ValueError(
            f"fold {k} não está entre os folds a executar (protocol.folds = {chosen}): os pares de validação "
            "só são gerados para os folds listados"
        )
    return k


# ----------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------

@dataclass
class TrainTables:
    """Tabelas do treino de um fold, sem as imagens (não lê o cache nem importa o TensorFlow)."""

    fold: int
    manifest: Any                # DataFrame do manifesto do Thousand
    split: dict                  # partição do fold, já conferida contra o manifesto
    train_df: Any                # linhas do manifesto dos indivíduos de treino, por image_id
    val_df: Any                  # linhas do manifesto dos indivíduos de validação, por image_id
    class_ids: list[str]         # rótulo -> class_id (classes de treino em ordem crescente)
    pairset_name: str
    pairset: Any                 # PairSet de validação
    # Bloco X03 da extensão de 20/11/2026 (train.subset: with_geometry): o subconjunto de treino lido do arquivo
    # lateral do cache segmentado. Sem a chave fica None (o caminho de sempre).
    subset: dict | None = None


@dataclass
class TrainData:
    x_train: np.ndarray          # uint8 (N, H, W)
    y_train: np.ndarray          # int32 (N,)
    boxes: np.ndarray            # int32 (N, 4): área da imagem no quadro (x0, y0, x1, y1)
    class_ids: list[str]         # rótulo -> class_id
    x_val: np.ndarray            # uint8 (M, H, W), na ordem de pairset.image_ids
    val_ids: list[str]
    pairset: object
    provenance: dict
    # Bloco X03 (preprocess.input: iris_mask): máscaras M_rec do recorte mascarado, em bits empacotados
    # (N, 2813), que o aumento de dados usa no lugar da caixa. Sem a chave fica None (o caminho de sempre).
    masks: np.ndarray | None = None


def _rows_of(manifest, subjects) -> Any:
    wanted = set(subjects)
    return manifest[manifest["subject_id"].isin(wanted)].sort_values("image_id").reset_index(drop=True)


def load_training_tables(cfg, fold: int) -> TrainTables:
    """Manifesto, partição e pares de validação do fold, com todas as conferências de pertinência.

    Não lê o cache de imagens e não importa o TensorFlow. Conferências (``ValueError``): a
    partição confere com o manifesto (``layout.validate_split``); há imagens de treino; o
    conjunto de pares é o de validação deste fold e todas as suas imagens pertencem aos
    indivíduos de VALIDAÇÃO. Os indivíduos de teste não são lidos.
    """
    fold = layout.check_fold(cfg, fold)
    manifest = layout.load_manifest(cfg, DATASET)
    split = layout.load_split(cfg, fold)
    layout.validate_split(split, manifest)
    train_subjects, val_subjects = set(split["train_subjects"]), set(split["val_subjects"])

    train_df = _rows_of(manifest, train_subjects)
    val_df = _rows_of(manifest, val_subjects)
    if train_df.empty:
        raise ValueError("nenhuma imagem de treino encontrada para a partição")
    class_ids = sorted(train_df["class_id"].unique().tolist())

    pairset_name = layout.thousand_pairset_name("val", fold)
    pairset = layout.load_pairs(cfg, pairset_name)
    meta = pairset.meta or {}
    if meta.get("fold") not in (None, fold) or meta.get("part") not in (None, "val"):
        raise ValueError(
            f"{pairset_name}: os metadados dizem fold {meta.get('fold')!r}, parte {meta.get('part')!r}; "
            f"esperado fold {fold}, parte 'val'. Refaça com python -m irisauth.data.prepare --config <yaml> --force"
        )
    subject_of = dict(zip(manifest["image_id"], manifest["subject_id"]))
    val_ids = [str(i) for i in pairset.image_ids]
    unknown = [i for i in val_ids if i not in subject_of]
    if unknown:
        raise ValueError(f"{pairset_name}: {len(unknown)} imagens não estão no manifesto (ex.: {unknown[0]})")
    outside = [i for i in val_ids if subject_of[i] not in val_subjects]
    if outside:
        raise ValueError(
            f"{pairset_name}: {len(outside)} imagens não pertencem aos indivíduos de validação do fold {fold} "
            f"(ex.: {outside[0]}); refaça os pares com python -m irisauth.data.prepare --config <yaml> --force"
        )
    if segcache.uses_new_keys(cfg):
        # Bloco X03 da extensão de 20/11/2026 (só com preprocess.input segmentado ou train.subset).
        return _x03_training_tables(cfg, fold, manifest, split, train_df, val_df, class_ids, pairset_name, pairset)
    return TrainTables(
        fold=fold, manifest=manifest, split=split, train_df=train_df, val_df=val_df,
        class_ids=class_ids, pairset_name=pairset_name, pairset=pairset,
    )


def _x03_training_tables(cfg, fold, manifest, split, train_df, val_df, class_ids, pairset_name,
                         pairset) -> TrainTables:
    """Tabelas do treino de um braço do bloco X03 (extensão de 20/11/2026; só com as chaves novas).

    Com ``train.subset: with_geometry`` (seção 4.5 da especificação do X03), as linhas de treino e de validação ficam
    só com as imagens que têm geometria (campo ``tem_geometria`` do arquivo lateral do cache segmentado do Thousand)
    e os pares de validação, só com os pares em que as duas imagens têm geometria (``segcache.restrict_pairset``).
    Uma classe de treino sem nenhuma imagem com geometria impede o treino do braço nesse fold (``ValueError``).
    """
    segcache.check_keys(cfg)
    subset = None
    if segcache.train_subset(cfg) == segcache.SUBSET_WITH_GEOMETRY:
        subset = segcache.training_subset(cfg, DATASET)
        keep = subset["ids"]
        if manifest["image_id"].astype(str).tolist() != subset["geometry"].image_ids:
            raise ValueError(f"{subset['file']}: a lista de imagens não é a do manifesto do Thousand")
        train_df = train_df[train_df["image_id"].isin(keep)].reset_index(drop=True)
        val_df = val_df[val_df["image_id"].isin(keep)].reset_index(drop=True)
        remaining = set(train_df["class_id"].unique().tolist())
        empty = [c for c in class_ids if c not in remaining]
        if empty:
            raise ValueError(
                f"train.subset = {segcache.SUBSET_WITH_GEOMETRY}: {len(empty)} classe(s) de treino do fold {fold} ficam "
                f"sem nenhuma imagem com geometria (ex.: {empty[0]}); o treino deste braço não começa neste fold "
                "(seção 4.5 da especificação do X03)"
            )
        pairset = segcache.restrict_pairset(pairset, keep, source={"geometry_file": subset["file"],
                                                                   "geometry_sha256": subset["file_sha256"]})
    return TrainTables(
        fold=fold, manifest=manifest, split=split, train_df=train_df, val_df=val_df,
        class_ids=class_ids, pairset_name=pairset_name, pairset=pairset, subset=subset,
    )


def load_training_data(cfg, fold: int, tables: TrainTables | None = None, build_cache: bool = True) -> TrainData:
    """Carrega treino e validação do Thousand para o fold (nunca os indivíduos de teste).

    ``build_cache=False`` (usado pelo ``--dry-run``) falha se o cache não existir ou estiver
    desatualizado, em vez de reconstruí-lo.
    """
    tables = tables if tables is not None else load_training_tables(cfg, fold)
    fold = tables.fold
    if segcache.uses_new_keys(cfg):
        # Bloco X03 da extensão de 20/11/2026 (só com preprocess.input segmentado ou train.subset).
        return _x03_training_data(cfg, tables, build_cache)
    try:
        images, cache_ids = load_cache(cfg, DATASET, build=build_cache)
    except FileNotFoundError as exc:
        if build_cache:
            raise
        raise FileNotFoundError(
            f"{exc}. O --dry-run não grava nada e por isso não reconstrói o cache; gere-o antes com "
            "python -m irisauth.data.prepare --config <yaml> --cache"
        ) from None
    position = {image_id: i for i, image_id in enumerate(cache_ids)}

    train_df, class_ids, pairset = tables.train_df, tables.class_ids, tables.pairset
    missing = [i for i in train_df["image_id"] if i not in position]
    if missing:
        raise ValueError(f"{len(missing)} imagens de treino não estão no cache (ex.: {missing[0]})")
    class_index = {c: i for i, c in enumerate(class_ids)}
    train_rows = np.array([position[i] for i in train_df["image_id"]], dtype=np.int64)
    y_train = train_df["class_id"].map(class_index).to_numpy(dtype=np.int32)
    height, width = int(cfg.preprocess.height), int(cfg.preprocess.width)
    boxes = np.array(
        [content_box(int(w), int(h), height, width) for w, h in zip(train_df["width"], train_df["height"])],
        dtype=np.int32,
    )

    val_ids = [str(i) for i in pairset.image_ids]
    missing = [i for i in val_ids if i not in position]
    if missing:
        raise ValueError(f"{tables.pairset_name}: {len(missing)} imagens não estão no cache (ex.: {missing[0]})")
    val_rows = np.array([position[i] for i in val_ids], dtype=np.int64)

    # Ordena os índices para ler o memmap sequencialmente e depois restaura a ordem.
    def take(rows: np.ndarray) -> np.ndarray:
        order = np.argsort(rows, kind="stable")
        out = np.empty((rows.shape[0],) + tuple(images.shape[1:]), dtype=np.uint8)
        out[order] = np.asarray(images[rows[order]])
        return out

    npy, _ = cache_paths(cfg, DATASET)
    cache_meta = read_cache_meta(cfg, DATASET)
    pair_meta = pairset.meta or {}
    split = tables.split
    # Proveniência: hashes de BYTES de arquivos e caminhos são só registro (qual arquivo foi usado);
    # o que decide reaproveitamento e retomada são os hashes de conteúdo da impressão digital.
    provenance = {
        "dataset": DATASET,
        "fold": fold,
        "manifest_sha256": layout.file_sha256(layout.manifest_path(cfg, DATASET)),
        "split_file": str(layout.split_path(cfg, fold)),
        "split_sha256": layout.file_sha256(layout.split_path(cfg, fold)),
        "split_content_sha256": layout.split_content_sha256(split),
        "val_pairset": tables.pairset_name,
        "val_pairset_sha256": layout.file_sha256(layout.pairs_path(cfg, tables.pairset_name)),
        "val_pairs_content_sha256": layout.pairset_content_sha256(pairset),
        "cache_file": str(npy),
        "cache_sha256": cache_meta.get("npy_sha256"),
        "cache_opencv_version": cache_meta.get("opencv_version"),
        "n_train_subjects": len(split["train_subjects"]),
        "n_val_subjects": len(split["val_subjects"]),
        "n_train_images": int(train_rows.shape[0]),
        "n_val_images": int(val_rows.shape[0]),
        "n_val_genuine_pairs": int(pairset.n_genuine),
        "n_val_impostor_pairs": int(pairset.n_impostor),
        "n_val_genuine_identical_excluded": pair_meta.get("n_genuine_identical_excluded"),
        "n_val_impostor_identical_excluded": pair_meta.get("n_impostor_identical_excluded"),
        "identical_rule": pair_meta.get("identical_rule"),
        "train_class_ids_sha256": layout.ids_sha256(class_ids),
        "train_val_rows_sha256": layout.rows_content_sha256(train_df, tables.val_df),
    }
    return TrainData(
        x_train=take(train_rows), y_train=y_train, boxes=boxes, class_ids=class_ids,
        x_val=take(val_rows), val_ids=val_ids, pairset=pairset, provenance=provenance,
    )


def _x03_training_data(cfg, tables: TrainTables, build_cache: bool) -> TrainData:
    """Dados do treino de um braço do bloco X03 (extensão de 20/11/2026; só com as chaves novas).

    O mesmo que :func:`load_training_data`, com três diferenças (seção 10.2 da especificação do X03):

    * o cache vem do despacho de ``segcache`` (o cache segmentado nunca é reconstruído; sem entrada segmentada, o
      braço C, é ``preprocess.load_cache``, como sempre);
    * na entrada segmentada, a caixa de conteúdo de cada imagem é a do recorte, lida do arquivo lateral (a caixa do
      olho inteiro apagaria faixas do recorte), e no recorte mascarado vêm também as máscaras ``M_rec``;
    * a procedência registra a entrada, o subconjunto e o arquivo lateral usados.
    """
    fold = tables.fold
    kind = segcache.preprocess_input(cfg)
    try:
        images, cache_ids = segcache.load_input_cache(cfg, DATASET, build=build_cache)
    except FileNotFoundError as exc:
        if build_cache or kind != segcache.INPUT_FULL:
            raise
        raise FileNotFoundError(
            f"{exc}. O --dry-run não grava nada e por isso não reconstrói o cache; gere-o antes com "
            "python -m irisauth.data.prepare --config <yaml> --cache"
        ) from None
    position = {image_id: i for i, image_id in enumerate(cache_ids)}

    train_df, class_ids, pairset = tables.train_df, tables.class_ids, tables.pairset
    missing = [i for i in train_df["image_id"] if i not in position]
    if missing:
        raise ValueError(f"{len(missing)} imagens de treino não estão no cache (ex.: {missing[0]})")
    class_index = {c: i for i, c in enumerate(class_ids)}
    train_rows = np.array([position[i] for i in train_df["image_id"]], dtype=np.int64)
    y_train = train_df["class_id"].map(class_index).to_numpy(dtype=np.int32)
    masks = None
    geometry = (tables.subset or {}).get("geometry")
    if kind != segcache.INPUT_FULL:
        geometry = geometry if geometry is not None else segcache.load_geometry(cfg, DATASET)
        if list(geometry.image_ids) != [str(i) for i in cache_ids]:
            raise ValueError(f"{geometry.path}: a ordem das imagens difere da do cache segmentado")
        if not bool(np.all(geometry.has_geometry[train_rows])):
            raise ValueError("há imagem de treino sem geometria na entrada segmentada (o recorte dela não existe)")
        boxes = np.asarray(geometry.boxes[train_rows], dtype=np.int32)
        if kind == segcache.INPUT_MASK:
            masks = np.ascontiguousarray(geometry.masks[train_rows])
    else:
        height, width = int(cfg.preprocess.height), int(cfg.preprocess.width)
        boxes = np.array(
            [content_box(int(w), int(h), height, width) for w, h in zip(train_df["width"], train_df["height"])],
            dtype=np.int32,
        )

    val_ids = [str(i) for i in pairset.image_ids]
    missing = [i for i in val_ids if i not in position]
    if missing:
        raise ValueError(f"{tables.pairset_name}: {len(missing)} imagens não estão no cache (ex.: {missing[0]})")
    val_rows = np.array([position[i] for i in val_ids], dtype=np.int64)
    if kind != segcache.INPUT_FULL and not bool(np.all(geometry.has_geometry[val_rows])):
        raise ValueError(f"{tables.pairset_name}: há imagem de validação sem geometria na entrada segmentada")

    def take(rows: np.ndarray) -> np.ndarray:
        order = np.argsort(rows, kind="stable")
        out = np.empty((rows.shape[0],) + tuple(images.shape[1:]), dtype=np.uint8)
        out[order] = np.asarray(images[rows[order]])
        return out

    npy, cache_meta = segcache.input_cache_info(cfg, DATASET)
    pair_meta = pairset.meta or {}
    split = tables.split
    subset = tables.subset or {}
    provenance = {
        "dataset": DATASET,
        "fold": fold,
        "manifest_sha256": layout.file_sha256(layout.manifest_path(cfg, DATASET)),
        "split_file": str(layout.split_path(cfg, fold)),
        "split_sha256": layout.file_sha256(layout.split_path(cfg, fold)),
        "split_content_sha256": layout.split_content_sha256(split),
        "val_pairset": tables.pairset_name,
        "val_pairset_sha256": layout.file_sha256(layout.pairs_path(cfg, tables.pairset_name)),
        "val_pairs_content_sha256": layout.pairset_content_sha256(pairset),
        "cache_file": str(npy),
        "cache_sha256": cache_meta.get("npy_sha256"),
        "cache_opencv_version": cache_meta.get("opencv_version"),
        "n_train_subjects": len(split["train_subjects"]),
        "n_val_subjects": len(split["val_subjects"]),
        "n_train_images": int(train_rows.shape[0]),
        "n_val_images": int(val_rows.shape[0]),
        "n_val_genuine_pairs": int(pairset.n_genuine),
        "n_val_impostor_pairs": int(pairset.n_impostor),
        "n_val_genuine_identical_excluded": pair_meta.get("n_genuine_identical_excluded"),
        "n_val_impostor_identical_excluded": pair_meta.get("n_impostor_identical_excluded"),
        "identical_rule": pair_meta.get("identical_rule"),
        "train_class_ids_sha256": layout.ids_sha256(class_ids),
        "train_val_rows_sha256": layout.rows_content_sha256(train_df, tables.val_df),
        "x03": {
            "input": kind,
            "train_subset": subset.get("name"),
            "subset_sha256": subset.get("sha256"),
            "geometry_file": subset.get("file") or (str(geometry.path) if geometry is not None else None),
            "geometry_sha256": subset.get("file_sha256") or (geometry.sha256 if geometry is not None else None),
            "n_thousand_images": subset.get("n_images"),
            "n_thousand_with_geometry": subset.get("n_with_geometry"),
            "val_pairs_restricted_from": pair_meta.get("restricted_from", {}).get("content_sha256")
            if isinstance(pair_meta.get("restricted_from"), Mapping) else None,
            "boxes": "caixa de conteúdo do recorte (arquivo lateral)" if kind != segcache.INPUT_FULL
            else "content_box do olho inteiro",
            "augment_mask": "M_rec do arquivo lateral" if kind == segcache.INPUT_MASK else None,
        },
    }
    return TrainData(
        x_train=take(train_rows), y_train=y_train, boxes=boxes, class_ids=class_ids,
        x_val=take(val_rows), val_ids=val_ids, pairset=pairset, provenance=provenance, masks=masks,
    )


# ----------------------------------------------------------------------------
# Impressão digital do treino
# ----------------------------------------------------------------------------

def training_fingerprint_payload(cfg, fold: int, tables: TrainTables | None = None) -> dict:
    """Conteúdo da impressão digital do treino do fold (dicionário serializável em JSON).

    Importável e executável sem o TensorFlow e sem ler o cache de imagens. Chaves, exatamente:

    * ``model``: ``ModelSpec.to_dict()``; ``train``: ``TrainParams.to_dict()`` sem ``epochs``,
      ``log_every_steps`` e ``eval_batch_size`` (traz escala, margem e o cronograma da margem);
      ``augment``; ``preprocess``: ``{height, width, pad_value}``; ``mixed_precision``;
    * ``fold``, ``fold_seed``, ``cv``: ``{n_folds, partition_seed, n_val_subjects}``, ``variant``,
      ``num_classes``;
    * ``split_content_sha256``, ``train_class_ids_sha256``, ``train_val_rows_sha256``
      (``layout.rows_content_sha256`` das linhas de treino seguidas das de validação) e
      ``val_pairs_content_sha256``.

    Ficam de fora de propósito: ``nan_policy`` e ``fmr_targets`` (embeddings de validação não
    finitos abortam o treino, então a política não altera pesos nem a época escolhida; os limiares
    podem ser recalculados), qualquer outra seção da configuração, hashes de bytes de arquivos,
    caminhos, o identificador do código e o dispositivo.

    ``tables`` permite reaproveitar as tabelas já carregadas por ``load_training_tables``.

    Estabilidade: os modelos dos folds são treinados com o código congelado e conferidos depois
    pelo código da etapa 2 e dos acréscimos (variantes). Qualquer campo novo em ``ModelSpec``,
    ``TrainParams`` ou ``AugmentConfig``, ou qualquer chave nova aqui, muda este conteúdo e faz
    TODOS os modelos já treinados serem recusados (falha segura, mas custa retreinar os folds). Um
    campo acrescentado depois tem de ficar FORA deste conteúdo quando estiver no valor que reproduz
    o comportamento atual. É o caso de ``ModelSpec.backbone``/``head_dropout``/``pretrained``/
    ``pretrained_sha256`` (fora de ``ModelSpec.to_dict`` no ``poc_cnn``) e de
    ``TrainParams.frozen_epochs``/``frozen_learning_rate`` (fora de ``TrainParams.to_dict`` sem fase
    congelada; ``TRAIN_PARAMS_LATER_DEFAULTS``). Um teste confere a impressão digital do perfil
    completo, fold 0, contra o valor dos modelos treinados.
    """
    fold = layout.check_fold(cfg, fold)
    tables = tables if tables is not None else load_training_tables(cfg, fold)
    if tables.fold != fold:
        raise ValueError(f"tabelas do fold {tables.fold} usadas para o fold {fold}")
    params = train_params_from_config(cfg)
    spec = _model_spec(cfg)
    aug = augment_config_from(cfg.train.get("augment"))
    cv = cfg.protocol.cv
    runtime = cfg.runtime if "runtime" in cfg else {}
    payload = {
        "model": spec.to_dict(),
        "train": {k: v for k, v in params.to_dict().items() if k not in FINGERPRINT_EXCLUDED_TRAIN_KEYS},
        "augment": aug.to_dict(),
        "preprocess": {
            "height": int(cfg.preprocess.height),
            "width": int(cfg.preprocess.width),
            "pad_value": int(cfg.preprocess.pad_value),
        },
        "mixed_precision": bool(runtime.get("mixed_precision", False)),
        "fold": fold,
        "fold_seed": layout.fold_seed(cfg, fold),
        "cv": {
            "n_folds": int(cv.n_folds),
            "partition_seed": int(cv.partition_seed),
            "n_val_subjects": int(cv.val_subjects),
        },
        "variant": layout.variant(cfg),
        "num_classes": len(tables.class_ids),
        "split_content_sha256": layout.split_content_sha256(tables.split),
        "train_class_ids_sha256": layout.ids_sha256(tables.class_ids),
        "train_val_rows_sha256": layout.rows_content_sha256(tables.train_df, tables.val_df),
        "val_pairs_content_sha256": layout.pairset_content_sha256(tables.pairset),
    }
    if segcache.uses_new_keys(cfg):
        # Bloco X03 da extensão de 20/11/2026: preprocess.input, train_subset, subset_sha256 e crop_sha256 só com as
        # chaves novas (as 13 impressões digitais dos modelos já treinados não têm nenhuma delas).
        if segcache.is_segmented_input(cfg):
            payload["preprocess"] = {**payload["preprocess"], "input": segcache.preprocess_input(cfg)}
        payload.update(segcache.fingerprint_extra(cfg, tables.subset))
    return _canonical(payload)


def _canonical(payload: Mapping) -> dict:
    """Forma canônica (ida e volta pelo JSON): tuplas viram listas, chaves viram texto.

    Sem ``default=``: um valor não serializável é erro, nunca um ``str()`` silencioso.
    """
    return json.loads(json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False))


def fingerprint_of(payload: Mapping) -> str:
    """SHA-256 do JSON canônico (chaves ordenadas, separadores compactos) do conteúdo da impressão digital."""
    text = json.dumps(_canonical(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _flatten(value, prefix: str = "") -> dict:
    if isinstance(value, Mapping):
        out: dict = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def _short(value) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    if isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value):
        return value[:12] + "..."
    return text if len(text) <= 60 else text[:57] + "..."


def payload_differences(stored: Mapping, current: Mapping) -> list[str]:
    """Chaves (em notação pontuada) que diferem entre duas impressões digitais: ``chave: gravado -> atual``."""
    old, new = _flatten(_canonical(stored)), _flatten(_canonical(current))
    absent = "(ausente)"
    lines = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key, absent), new.get(key, absent)
        if a != b:
            lines.append(f"{key}: {_short(a)} -> {_short(b)}")
    return lines


_WAYS_OUT = (
    "Saídas: (1) restaure a configuração e a partição/os pares com que o modelo foi treinado; ou "
    "(2) treine de novo com --force (a tentativa anterior é arquivada em tentativas/, não apagada)."
)


def _compare_with_model(meta: Mapping, payload: Mapping, fold: int, out_dir: Path) -> None:
    """Falha (``RuntimeError``) se os metadados de um modelo pronto não conferem com a impressão digital atual."""
    stored = meta.get("fingerprint_payload")
    if not isinstance(stored, Mapping):
        raise RuntimeError(
            f"o modelo pronto do fold {fold} em {out_dir} não traz fingerprint_payload em {META_FILENAME} "
            "(gravado por uma versão anterior do código ou pelo esquema antigo de repetições por semente): "
            f"não é possível conferir se ele corresponde à configuração e aos dados atuais. {_WAYS_OUT}"
        )
    differences = payload_differences(stored, payload)
    if differences or meta.get("fingerprint") != fingerprint_of(payload):
        shown = "; ".join(differences[:12]) + (f"; ... (+{len(differences) - 12})" if len(differences) > 12 else "")
        raise RuntimeError(
            f"o modelo pronto do fold {fold} em {out_dir} foi treinado com outra configuração ou outros dados e "
            f"NÃO será reaproveitado. Diferenças (gravado -> atual): {shown or 'impressão digital divergente'}. "
            f"{_WAYS_OUT}"
        )


def assert_model_matches_partition(cfg, fold: int, meta: Mapping | None = None) -> dict:
    """Confere que o modelo pronto do fold foi treinado com a configuração, a partição e os pares atuais.

    Recalcula ``training_fingerprint_payload(cfg, fold)`` e compara com o ``fingerprint_payload``
    gravado em ``model_meta.json`` (``meta``; lido de ``e1_dir(cfg, fold)`` se omitido). Divergência
    ou metadados sem a impressão digital geram ``RuntimeError`` com as chaves que diferem e as duas
    saídas. Não importa o TensorFlow. Devolve os metadados.

    É o ajudante compartilhado pelos consumidores do modelo (escores, análise, E2, MVP): nenhum
    escore de teste deve ser calculado com um modelo que não passe aqui.
    """
    fold = layout.check_fold(cfg, fold)
    out_dir = layout.e1_dir(cfg, fold)
    if meta is None:
        meta_path = out_dir / META_FILENAME
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"modelo do fold {fold} não encontrado em {out_dir}. Execute: "
                f"python -m irisauth.models.train --config <yaml> --fold {fold}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("fold") != fold:
        raise RuntimeError(
            f"{out_dir / META_FILENAME}: os metadados são do fold {meta.get('fold')!r}, mas foi pedido o fold {fold}"
        )
    _compare_with_model(meta, training_fingerprint_payload(cfg, fold), fold, out_dir)
    return dict(meta)


def _extension_limits(meta: Mapping) -> set[int]:
    """Limites de épocas anteriores às extensões registradas em ``model_meta.json`` (vazio sem extensão)."""
    out: set[int] = set()
    for record in meta.get("extensions") or []:
        try:
            out.add(int(record["from_epochs_max"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def extension_possible(meta: Mapping, requested_epochs: int) -> bool:
    """Verdadeiro se o pedido é uma extensão (P4): o modelo terminou pelo limite e o limite pedido é maior."""
    epochs_max = meta.get("epochs_max")
    return (
        meta.get("stop_reason") == "max_epochs" and epochs_max is not None
        and int(requested_epochs) > int(epochs_max)
    )


def _check_finished_model(meta: Mapping, payload: Mapping, fold: int, out_dir: Path, requested_epochs: int) -> None:
    """Regras de reaproveitamento de um modelo pronto: impressão digital igual e limite de épocas compatível.

    Um modelo estendido (``extensions`` em ``model_meta.json``) também é aceito com o limite anterior à
    extensão: é o comando de sempre (``train.epochs`` da configuração) repetido depois do P4.
    """
    _compare_with_model(meta, payload, fold, out_dir)
    if int(requested_epochs) in _extension_limits(meta):
        return
    stop_reason, epochs_max, epochs_run = meta.get("stop_reason"), meta.get("epochs_max"), meta.get("epochs_run")
    if stop_reason == "max_epochs" and int(requested_epochs) != int(epochs_max):
        extend = (
            f"; ou (3) estenda o treino a partir de {TRAINER_STATE_DIRNAME}/ com --epochs {requested_epochs} --extend "
            "(protocolo P4: uma única vez)"
            if int(requested_epochs) > int(epochs_max) else ""
        )
        raise RuntimeError(
            f"o modelo pronto do fold {fold} em {out_dir} terminou pelo limite de {epochs_max} épocas "
            f"(stop_reason = max_epochs) e o limite pedido agora é {requested_epochs}: ele não é o resultado de um "
            "treino com o limite atual e NÃO será reaproveitado. Saídas: (1) use o mesmo limite (train.epochs ou "
            f"--epochs {epochs_max}); ou (2) treine de novo com --force{extend}."
        )
    if epochs_run is not None and int(requested_epochs) < int(epochs_run):
        raise RuntimeError(
            f"o modelo pronto do fold {fold} em {out_dir} rodou {epochs_run} épocas e o limite pedido agora é "
            f"{requested_epochs}: NÃO será reaproveitado. Saídas: (1) use um limite >= {epochs_run}; ou "
            "(2) treine de novo com --force."
        )


def check_finished_model(cfg, fold: int, epochs: int | None = None, meta: Mapping | None = None) -> dict:
    """Confere um modelo pronto como o comando de treino o conferiria, sem a trava e sem o TensorFlow.

    Impressão digital (``assert_model_matches_partition``) e regra do limite de épocas para o limite
    ``epochs`` (padrão: ``train.epochs``). ``RuntimeError`` se o comando de treino NÃO reaproveitaria o
    modelo (``extension_possible`` diz se o caso é uma extensão do P4). Usado pelo ``e1_run`` antes de
    concluir que a etapa ``train`` não tem nada a fazer. Devolve os metadados.
    """
    fold = layout.check_fold(cfg, fold)
    meta = assert_model_matches_partition(cfg, fold, meta)
    requested = train_params_from_config(cfg, epochs).epochs
    _check_finished_model(meta, meta["fingerprint_payload"], fold, layout.e1_dir(cfg, fold), requested)
    return meta


# ----------------------------------------------------------------------------
# Validação em conjunto aberto
# ----------------------------------------------------------------------------

def _biometric():
    """Módulo de métricas compartilhado (``irisauth.metrics.biometric``)."""
    from irisauth.metrics import biometric

    return biometric


def validation_scores(embedder, data: TrainData, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Escores (cosseno) genuínos e impostores do conjunto de pares de validação."""
    embeddings = embedder.embed_preprocessed(data.x_val, batch_size=batch_size)
    if not np.all(np.isfinite(embeddings)):
        raise RuntimeError("embeddings de validação com valores não finitos (treino divergiu?)")
    scores = cosine_pair_scores(embeddings, data.val_ids, data.pairset)
    return _biometric().split_scores(scores, data.pairset.label)


def validation_metrics(embedder, data: TrainData, batch_size: int, nan_policy: str) -> dict:
    """EER de validação em conjunto aberto, o limiar correspondente e a média/desvio dos cossenos."""
    genuine, impostor = validation_scores(embedder, data, batch_size)
    eer, threshold = _biometric().eer_with_threshold(genuine, impostor, nan_policy=nan_policy)
    return {
        "eer": float(eer),
        "threshold": float(threshold),
        "genuine_mean": float(np.mean(genuine, dtype=np.float64)),
        "genuine_std": float(np.std(genuine, dtype=np.float64)),
        "impostor_mean": float(np.mean(impostor, dtype=np.float64)),
        "impostor_std": float(np.std(impostor, dtype=np.float64)),
    }


def validation_eer(embedder, data: TrainData, batch_size: int, nan_policy: str) -> tuple[float, float]:
    """EER de validação em conjunto aberto e o limiar correspondente."""
    metrics = validation_metrics(embedder, data, batch_size, nan_policy)
    return metrics["eer"], metrics["threshold"]


def decision_thresholds(genuine: np.ndarray, impostor: np.ndarray, fmr_targets, nan_policy: str) -> dict:
    """Limiares de decisão na validação: ponto de EER e alvos de FMR (com as taxas observadas)."""
    bm = _biometric()
    eer, eer_threshold = bm.eer_with_threshold(genuine, impostor, nan_policy=nan_policy)
    thresholds = {"eer": float(eer_threshold)}
    details = {"eer": {**rates_at_threshold(genuine, impostor, eer_threshold), "eer": float(eer)}}
    for target in fmr_targets:
        key = fmr_key(target)
        value = impostor_threshold_at_fmr(impostor, float(target))
        thresholds[key] = value
        details[key] = {
            **rates_at_threshold(genuine, impostor, value),
            "fmr_target": float(target),
            "fnmr_at_fmr_metrics": float(bm.fnmr_at_fmr(genuine, impostor, float(target), nan_policy=nan_policy)),
        }
    return {"eer": float(eer), "thresholds": thresholds, "details": details}


# ----------------------------------------------------------------------------
# Contabilidade do fim de época (função pura: sem TensorFlow, sem arquivos)
# ----------------------------------------------------------------------------

def new_training_state(payload: Mapping, learning_rate: float) -> dict:
    """Estado inicial de um treino (o que vai para ``checkpoint/state.json``)."""
    payload = _canonical(payload)
    return {
        "fingerprint": fingerprint_of(payload),
        "fingerprint_payload": payload,
        "fold": payload.get("fold"),
        "fold_seed": payload.get("fold_seed"),
        "epochs_done": 0,
        "best_eer": None,
        "best_epoch": None,
        "best_threshold": None,
        "warmup_best_epoch": None,
        "warmup_best_val_eer": None,
        "warmup_best_threshold": None,
        "learning_rate": float(learning_rate),
        "es_best": None,
        "es_wait": 0,
        "rlr_best": None,
        "rlr_wait": 0,
        "lr_reductions": [],
        "stop_reason": None,
        "train_seconds": 0.0,
        "resumed_at_epochs": [],
        "segments": [],
        "history": [],
    }


def is_first_full_margin_epoch(params, epoch: int) -> bool:
    """Verdadeiro na época (índice base 0) em que as referências do aquecimento são descartadas."""
    start = full_margin_start(params)
    return start > 0 and int(epoch) == start


def epoch_bookkeeping(
    state: dict, epoch: int, val_eer: float, val_threshold: float, lr: float, params
) -> tuple[bool, tuple[int, float, float] | None]:
    """Contabilidade do fim de uma época: seleção do modelo, redução da taxa e parada antecipada.

    Função pura sobre o dicionário de estado (não toca em arquivos nem no TensorFlow).

    Args:
        state: estado do treino (``new_training_state``); é alterado no lugar.
        epoch: índice da época que acabou (base 0).
        val_eer, val_threshold: EER de validação da época e o limiar correspondente.
        lr: taxa de aprendizado usada na época.
        params: ``TrainParams`` (ou objeto com os mesmos atributos de paciência e de margem).

    Returns:
        ``(improved, lr_message)``: ``improved`` diz se a época passa a ser a escolhida;
        ``lr_message`` é ``(épocas sem melhora, taxa anterior, taxa nova)`` quando a taxa é
        reduzida (vale a partir da época seguinte), senão ``None``.

    Regra. Seja ``W = margin_hold_epochs + margin_warmup_epochs``. No início da contabilidade da
    época de índice ``W`` (a primeira de margem cheia), quando ``W > 0``: o melhor do aquecimento
    é guardado em ``warmup_best_epoch``/``warmup_best_val_eer``/``warmup_best_threshold`` e
    ``best_*``, ``es_best``, ``rlr_best`` e os dois contadores são zerados. Assim a época ``W + 1``
    (base 1) é sempre "melhora", o modelo escolhido é uma época de margem cheia e as paciências
    contam só épocas de margem cheia: primeira redução possível após a época ``W + 1 +
    reduce_lr_patience``, primeira parada possível na época ``W + 1 + early_stopping_patience``.
    Antes de ``W`` o melhor do aquecimento é provisório (um treino que termina ali fica com ele) e
    os contadores não andam. Com ``W = 0`` nada é zerado. ``stop_reason`` passa a
    ``"early_stopping"`` quando a paciência da parada se esgota.
    """
    epoch = int(epoch)
    val_eer, lr = float(val_eer), float(lr)
    start = full_margin_start(params)
    if is_first_full_margin_epoch(params, epoch):
        state["warmup_best_epoch"] = state["best_epoch"]
        state["warmup_best_val_eer"] = state["best_eer"]
        state["warmup_best_threshold"] = state["best_threshold"]
        state["best_eer"] = state["best_epoch"] = state["best_threshold"] = None
        state["es_best"] = state["rlr_best"] = None
        state["es_wait"] = state["rlr_wait"] = 0

    improved = state["best_eer"] is None or val_eer < state["best_eer"]
    if improved:
        state["best_eer"], state["best_epoch"], state["best_threshold"] = val_eer, epoch + 1, float(val_threshold)

    # As paciências só contam em épocas de margem cheia (antes disso o problema ainda está mudando).
    full_margin = epoch >= start
    lr_message = None
    if state["es_best"] is None or val_eer < state["es_best"] - params.early_stopping_min_delta:
        state["es_best"], state["es_wait"] = val_eer, 0
    elif full_margin:
        state["es_wait"] += 1
    if state["rlr_best"] is None or val_eer < state["rlr_best"] - params.reduce_lr_min_delta:
        state["rlr_best"], state["rlr_wait"] = val_eer, 0
    elif full_margin:
        state["rlr_wait"] += 1
        if state["rlr_wait"] >= params.reduce_lr_patience:
            new_lr = max(lr * params.reduce_lr_factor, params.min_learning_rate)
            if new_lr < lr * (1.0 - 1e-9):
                lr_message = (state["rlr_wait"], lr, new_lr)
                state["learning_rate"] = new_lr
                state["lr_reductions"].append({"after_epoch": epoch + 1, "learning_rate": new_lr})
            state["rlr_wait"] = 0
    if state["es_wait"] >= params.early_stopping_patience:
        state["stop_reason"] = "early_stopping"
    return improved, lr_message


# ----------------------------------------------------------------------------
# Checkpoint (retomada), arquivos de saída e trava
# ----------------------------------------------------------------------------

def _flush_file(path: Path) -> None:
    """Descarrega um arquivo para o disco: ``F_FULLFSYNC`` (macOS) ou, na falta dele, ``os.fsync``.

    No macOS o ``fsync`` comum não garante que os dados saíram do cache do dispositivo; só o
    ``F_FULLFSYNC`` garante. Uma falha de E/S no ``fsync`` de reserva é propagada.
    """
    fd = os.open(str(path), os.O_RDONLY)
    try:
        full = getattr(fcntl, "F_FULLFSYNC", None)
        if full is not None:
            try:
                fcntl.fcntl(fd, full)
                return
            except OSError:
                pass
        os.fsync(fd)
    finally:
        os.close(fd)


def _flush_dir(path: Path) -> None:
    """Descarrega as entradas de um diretório (melhor esforço: erros de E/S são ignorados)."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _load_checkpoint_state(directory: Path) -> dict:
    """Lê e confere ``state.json`` e a presença dos arquivos de um checkpoint (``ValueError``/``OSError``)."""
    for name in CHECKPOINT_FILES:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"{name} ausente ou vazio")
    # json.JSONDecodeError e UnicodeDecodeError (UTF-8 inválido) são ValueError.
    state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("state.json não é um objeto JSON")
    for key in ("fingerprint", "epochs_done", "history", "learning_rate"):
        if key not in state:
            raise ValueError(f"state.json sem a chave {key!r}")
    if not isinstance(state["epochs_done"], int) or state["epochs_done"] < 1:
        raise ValueError(f"state.json com epochs_done inválido: {state['epochs_done']!r}")
    return state


def _read_checkpoint_state(out_dir: Path) -> tuple[Path, dict] | None:
    """Localiza o checkpoint íntegro mais recente (``checkpoint`` ou, se a troca foi interrompida, ``checkpoint.old``).

    * nenhum dos dois existe: ``None`` (treino novo). Um ``checkpoint.new`` sozinho é a gravação
      incompleta da primeira época: também é treino novo, com um WARNING;
    * ``checkpoint`` ilegível e ``checkpoint.old`` íntegro: usa o ``.old``, com um WARNING;
    * existe checkpoint e nenhum estado pode ser lido: ``RuntimeError``. O treino NUNCA recomeça
      do zero em silêncio (seriam horas perdidas sem nenhum aviso).
    """
    problems: list[str] = []
    for name in (CHECKPOINT_DIRNAME, CHECKPOINT_DIRNAME + ".old"):
        directory = out_dir / name
        if not directory.exists():
            continue
        try:
            state = _load_checkpoint_state(directory)
        except (OSError, ValueError) as exc:
            problems.append(f"{directory.name}: {exc}")
            continue
        if problems:
            log.warning("checkpoint danificado (%s); retomando de %s", "; ".join(problems), directory)
        return directory, state
    if problems:
        raise RuntimeError(
            f"há um treino interrompido em {out_dir}, mas o checkpoint está danificado ({'; '.join(problems)}). "
            "O treino não recomeça do zero em silêncio. Saídas: (1) restaure o checkpoint; ou (2) use --force "
            f"para arquivar a tentativa em {ATTEMPTS_DIRNAME}/ e treinar do zero."
        )
    lone = out_dir / (CHECKPOINT_DIRNAME + ".new")
    if lone.exists():
        log.warning(
            "%s existe sozinho (gravação do primeiro checkpoint interrompida): nenhuma época foi concluída; "
            "começando um treino novo", lone,
        )
    return None


def _save_checkpoint(out_dir: Path, trainer, inference, state: dict, improved: bool) -> None:
    """Grava o checkpoint da época (diretório novo, descarga para o disco e só então a troca).

    Todos os arquivos de ``checkpoint.new`` são descarregados (``_flush_file``) ANTES de o
    checkpoint anterior sair do lugar; o anterior só é apagado depois que a troca foi descarregada.
    Uma queda em qualquer ponto deixa um checkpoint íntegro (``checkpoint`` ou ``checkpoint.old``).
    """
    current = out_dir / CHECKPOINT_DIRNAME
    new = out_dir / (CHECKPOINT_DIRNAME + ".new")
    old = out_dir / (CHECKPOINT_DIRNAME + ".old")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    trainer.save_weights(new / "last.weights.h5")
    np.savez(new / "optimizer.npz", **{f"v{i}": np.asarray(v) for i, v in enumerate(trainer.optimizer.variables)})
    best_new = new / "best.keras"
    if improved:
        inference.save(best_new)
    else:
        source = current / "best.keras"
        if not source.is_file():
            raise RuntimeError("checkpoint sem o melhor modelo; refaça o treino com --force")
        try:
            os.link(source, best_new)
        except OSError:
            shutil.copy2(source, best_new)
    (new / "state.json").write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name in CHECKPOINT_FILES:
        _flush_file(new / name)
    _flush_dir(new)
    _flush_dir(out_dir)
    shutil.rmtree(old, ignore_errors=True)
    if current.exists():
        current.rename(old)
    new.rename(current)
    _flush_dir(out_dir)
    shutil.rmtree(old, ignore_errors=True)


def _restore_checkpoint(directory: Path, trainer) -> None:
    """Restaura pesos (com médias móveis do BN, centros ArcFace e margem) e as variáveis do otimizador.

    O ``.weights.h5`` também contém o otimizador, mas ``load_weights`` roda antes de ele ser
    construído e o Keras avisa "Skipping variable loading for optimizer". O aviso é esperado e é
    silenciado: as variáveis do otimizador são restauradas logo abaixo, a partir do ``.npz``
    (restauração exata, coberta por teste).
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
        trainer.load_weights(directory / "last.weights.h5")
    optimizer = trainer.optimizer
    optimizer.build(trainer.trainable_variables)
    with np.load(directory / "optimizer.npz") as saved:
        if len(saved.files) != len(optimizer.variables):
            raise RuntimeError("checkpoint incompatível com o otimizador atual; refaça o treino com --force")
        for i, variable in enumerate(optimizer.variables):
            variable.assign(saved[f"v{i}"])


def _copy_durable(source: Path, target: Path) -> None:
    """Copia um arquivo de forma atômica e durável (temporário na mesma pasta, descarga, troca)."""
    tmp = target.with_name(target.name + ".tmp")
    shutil.copy2(source, tmp)
    _flush_file(tmp)
    tmp.replace(target)
    _flush_dir(target.parent)


def _write_history(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in HISTORY_COLUMNS})
    tmp.replace(path)


def _clean_outputs(out_dir: Path) -> None:
    """Apaga as saídas de treino de um fold (modelo, metadados, histórico, log, checkpoints e estado final).

    Não toca em ``tentativas/`` (arquivo das tentativas anteriores) nem em embeddings e escores.
    """
    for name in (MODEL_FILENAME, META_FILENAME, HISTORY_FILENAME, LOG_FILENAME, WARMUP_BEST_FILENAME,
                 MODEL_FILENAME + ".tmp", WARMUP_BEST_FILENAME + ".tmp", META_FILENAME + ".tmp", "history.csv.tmp"):
        (out_dir / name).unlink(missing_ok=True)
    for suffix in ("", ".new", ".old"):
        shutil.rmtree(out_dir / (CHECKPOINT_DIRNAME + suffix), ignore_errors=True)
    shutil.rmtree(out_dir / TRAINER_STATE_DIRNAME, ignore_errors=True)


def _archive_attempt(out_dir: Path) -> Path | None:
    """Move os registros da tentativa anterior para ``tentativas/<data UTC>/`` (usado pelo ``--force``).

    Arquivados: ``history.csv``, ``train.log``, ``model_meta.json`` e o ``state.json`` do checkpoint
    (de ``checkpoint/``, ``checkpoint.old/`` ou ``trainer_state/``, o primeiro que existir). Devolve a
    pasta criada, ou ``None`` se não havia nada para arquivar.
    """
    sources: list[tuple[Path, str]] = []
    for name in (HISTORY_FILENAME, LOG_FILENAME, META_FILENAME):
        if (out_dir / name).is_file():
            sources.append((out_dir / name, name))
    for name in (CHECKPOINT_DIRNAME, CHECKPOINT_DIRNAME + ".old", TRAINER_STATE_DIRNAME):
        state_path = out_dir / name / "state.json"
        if state_path.is_file():
            sources.append((state_path, "state.json"))
            break
    if not sources:
        return None
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    target = out_dir / ATTEMPTS_DIRNAME / stamp
    counter = 1
    while target.exists():
        counter += 1
        target = out_dir / ATTEMPTS_DIRNAME / f"{stamp}_{counter}"
    target.mkdir(parents=True)
    for source, name in sources:
        os.replace(source, target / name)
    _flush_dir(target)
    _flush_dir(out_dir)
    return target


def lock_path(cfg) -> Path:
    """``<artifacts>/train.lock``: uma trava por diretório de artefatos (todos os folds e variantes)."""
    return Path(cfg.paths.artifacts) / LOCK_FILENAME


def _read_lock_holder(fd: int) -> dict:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        text = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
    except OSError:
        return {}
    if not text:
        return {}
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {"pid": data}
    except ValueError:
        return {"pid": text.splitlines()[0]}


def _acquire_lock(cfg, fold: int) -> int:
    """Toma a trava exclusiva do treino (``flock`` sem espera) e devolve o descritor.

    O arquivo é aberto com ``O_RDWR | O_CREAT`` (nunca truncado na abertura, para não apagar o
    registro de quem detém a trava), o PID e o horário são gravados DEPOIS da aquisição e o
    arquivo nunca é removido. A trava some com o processo (o núcleo a libera se ele morrer).
    """
    path = lock_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        holder = _read_lock_holder(fd)
        os.close(fd)
        raise RuntimeError(
            f"já há um treino em andamento neste diretório de artefatos: PID {holder.get('pid', 'desconhecido')}"
            f"{', iniciado em ' + str(holder['started_at']) if holder.get('started_at') else ''}"
            f"{', fold ' + str(holder['fold']) if holder.get('fold') is not None else ''} (trava {path}). "
            "É um treino por vez, para todos os folds e variantes; nada foi alterado. Espere o outro terminar "
            "ou interrompa-o."
        ) from None
    except BaseException:
        os.close(fd)
        raise
    info = {
        "pid": os.getpid(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "fold": int(fold),
        "variant": layout.variant(cfg),
        "command": " ".join(sys.argv),
    }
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


def lock_status(cfg) -> dict:
    """Estado da trava sem criar nem alterar nada: ``{"exists", "held", "holder"}`` (usado pelo ``--dry-run``)."""
    path = lock_path(cfg)
    if not path.is_file():
        return {"path": str(path), "exists": False, "held": False, "holder": {}}
    fd = os.open(str(path), os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"path": str(path), "exists": True, "held": True, "holder": _read_lock_holder(fd)}
        fcntl.flock(fd, fcntl.LOCK_UN)
        return {"path": str(path), "exists": True, "held": False, "holder": {}}
    finally:
        os.close(fd)


def _library_versions() -> dict:
    import cv2
    import keras
    import tensorflow as tf

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }


def code_identity() -> dict:
    """Identificador do código em uso: ``IRISAUTH_CODE_ID`` e ``IRISAUTH_CODE_DIR`` (``scripts/run_frozen.sh``).

    Só registro: nunca entra na impressão digital do treino.
    """
    return {
        "code_id": os.environ.get("IRISAUTH_CODE_ID") or None,
        "code_dir": os.environ.get("IRISAUTH_CODE_DIR") or None,
    }


def memory_status() -> dict:
    """Memória do processo e do sistema em MiB (``None`` se o psutil não estiver disponível)."""
    out: dict[str, float | None] = {"rss_mb": None, "mem_available_mb": None, "swap_used_mb": None}
    try:
        import psutil

        out["rss_mb"] = round(psutil.Process().memory_info().rss / 2**20, 1)
        out["mem_available_mb"] = round(psutil.virtual_memory().available / 2**20, 1)
        out["swap_used_mb"] = round(psutil.swap_memory().used / 2**20, 1)
    except Exception:  # noqa: BLE001 - a medição é acessória; nunca derruba o treino
        pass
    return out


def _fmt_mb(value) -> str:
    return "n/d" if value is None else f"{value:.0f}"


# ----------------------------------------------------------------------------
# Preparação dos lotes em segundo plano
# ----------------------------------------------------------------------------

class BatchPrefetcher:
    """Prepara os lotes de uma época em uma thread auxiliar, na ordem dos passos.

    O aumento de dados roda na CPU enquanto a GPU executa o passo anterior. O
    conteúdo de cada lote depende apenas de ``make_batch(step)`` (que usa um
    gerador próprio por lote), portanto o resultado é idêntico ao da execução
    sequencial.
    """

    _END = object()

    def __init__(self, make_batch, steps: int, depth: int = 4):
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(depth)))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(make_batch, int(steps)), daemon=True)
        self._thread.start()

    def _put(self, item) -> None:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _run(self, make_batch, steps: int) -> None:
        try:
            for step in range(steps):
                if self._stop.is_set():
                    return
                self._put(make_batch(step))
            self._put(self._END)
        except BaseException as exc:  # repassa o erro para a thread principal
            self._put(exc)

    def __iter__(self):
        while True:
            item = self._queue.get()
            if item is self._END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=10.0)


# ----------------------------------------------------------------------------
# Modelo de treino
# ----------------------------------------------------------------------------

@dataclass
class Trainer:
    """Modelos e otimizador de um treino (pesos compartilhados entre ``trainer`` e ``inference``)."""

    trainer: Any        # [imagem, rótulo] -> logits ArcFace com e sem margem
    inference: Any      # imagem -> embedding com norma L2 unitária (o que é salvo)
    head: Any           # camada ArcFace (``set_margin``)
    optimizer: Any
    key_acc: str        # chaves do dicionário devolvido por ``train_on_batch``
    key_plain_loss: str
    key_plain_acc: str
    train_output: str
    monitor_output: str
    phase: str | None = None    # fase do ajuste fino em que o modelo está compilado (None = sem fases)

    def targets(self, labels) -> dict:
        return {self.train_output: labels, self.monitor_output: labels}


def _compile_trainer(trainer, params: TrainParams, learning_rate: float):
    """Cria o otimizador (Adam) e compila o modelo de treino; devolve o otimizador."""
    import keras

    from irisauth.models.backbone import MONITOR_OUTPUT, TRAIN_OUTPUT

    optimizer = keras.optimizers.Adam(
        learning_rate=float(learning_rate),
        weight_decay=params.weight_decay if params.weight_decay > 0 else None,
        clipnorm=params.clipnorm,
    )
    # A perda é calculada só na saída com margem; a saída sem margem alimenta métricas de acompanhamento.
    trainer.compile(
        optimizer=optimizer,
        loss={TRAIN_OUTPUT: keras.losses.SparseCategoricalCrossentropy(from_logits=True), MONITOR_OUTPUT: None},
        metrics={
            TRAIN_OUTPUT: [keras.metrics.SparseCategoricalAccuracy(name="acc")],
            MONITOR_OUTPUT: [
                keras.metrics.SparseCategoricalCrossentropy(from_logits=True, name="loss"),
                keras.metrics.SparseCategoricalAccuracy(name="acc"),
            ],
        },
        jit_compile=False,
    )
    return optimizer


def apply_training_phase(built: Trainer, params: TrainParams, phase: str | None) -> None:
    """Põe o modelo de treino na fase pedida: congela/destrava o backbone, otimizador novo e nova compilação.

    ``phase = None`` (sem ajuste fino em fases) não faz nada. A taxa do otimizador novo é a da fase;
    o laço de treino a ajusta a cada época a partir do estado.
    """
    if phase is None or built.phase == phase:
        return
    from irisauth.models.backbone import set_pretrained_trainable

    if not set_pretrained_trainable(built.trainer, phase == PHASE_FULL):
        raise ValueError("ajuste fino em fases pedido para um modelo sem backbone pré-treinado")
    lr = float(params.frozen_learning_rate) if phase == PHASE_FROZEN else float(params.learning_rate)
    built.optimizer = _compile_trainer(built.trainer, params, lr)
    built.phase = phase


def build_trainer(spec, params: TrainParams, num_classes: int, weights: str | None = None,
                  epoch: int = 0) -> Trainer:
    """Constrói e compila o modelo de treino exatamente como o treino real o usa.

    Chame ``irisauth.config.configure_tensorflow`` ANTES. É a única construção do modelo de
    treino no projeto: o treino, o ``--dry-run`` e ``scripts/gpu_preflight.py`` passam por aqui.

    ``weights``: arquivo local de pesos pré-treinados, já conferido por
    ``irisauth.models.pretrained.check_pretrained_weights`` (obrigatório quando ``spec`` parte de
    pesos pré-treinados). ``epoch``: o modelo sai compilado na fase dessa época (base 0); na
    retomada, a da última época concluída, para que o otimizador tenha as variáveis do checkpoint.
    """
    from irisauth.models.backbone import MONITOR_OUTPUT, TRAIN_OUTPUT, build_models

    check_phase_config(spec, params)
    if spec.is_pretrained and weights is None:
        raise ValueError(
            f"o backbone {spec.backbone!r} parte de pesos pré-treinados ({spec.pretrained}), mas nenhum arquivo de pesos "
            "conferido foi passado (irisauth.models.pretrained.check_pretrained_weights)"
        )
    trainer, inference, head = build_models(
        spec, num_classes, scale=params.scale, margin=params.margin_start, weights=weights,
    )
    built = Trainer(
        trainer=trainer, inference=inference, head=head, optimizer=None,
        key_acc=f"{TRAIN_OUTPUT}_acc", key_plain_loss=f"{MONITOR_OUTPUT}_loss", key_plain_acc=f"{MONITOR_OUTPUT}_acc",
        train_output=TRAIN_OUTPUT, monitor_output=MONITOR_OUTPUT,
    )
    phase = training_phase(params, epoch)
    if phase is None:
        built.optimizer = _compile_trainer(trainer, params, params.learning_rate)
    else:
        apply_training_phase(built, params, phase)
    return built


# ----------------------------------------------------------------------------
# Plano (--dry-run)
# ----------------------------------------------------------------------------

def plan_training(cfg, fold: int, epochs: int | None = None, force: bool = False, device: str | None = None,
                  extend: bool = False) -> dict:
    """Confere tudo o que o treino do fold precisa e devolve o plano, SEM treinar e SEM gravar nada.

    Carrega configuração, partição, pares de validação e cache (sem reconstruí-lo), calcula a
    impressão digital, decide o que o comando real faria (treinar do zero, retomar ou pular; as
    mesmas recusas do treino real são lançadas aqui) e constrói o modelo no dispositivo escolhido.
    Não cria a pasta de saída, o ``train.log`` nem a trava.
    """
    fold = _check_training_fold(cfg, fold)
    params = train_params_from_config(cfg, epochs)
    spec = _model_spec(cfg)
    check_phase_config(spec, params)
    augment_config_from(cfg.train.get("augment"))
    _biometric()
    weights_info = _pretrained_weights(cfg, spec)
    tables = load_training_tables(cfg, fold)
    payload = training_fingerprint_payload(cfg, fold, tables=tables)
    fingerprint = fingerprint_of(payload)
    out_dir = layout.e1_dir(cfg, fold)
    model_path, meta_path = out_dir / MODEL_FILENAME, out_dir / META_FILENAME

    resume_from = None
    if extend and force:
        raise ValueError("--extend e --force não podem ser usados juntos (--force treina do zero)")
    finished = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if model_path.is_file() and meta_path.is_file() and not force else None
    )
    if finished is not None and extend and extension_possible(finished, params.epochs) \
            and int(params.epochs) not in _extension_limits(finished):
        meta = finished
        _compare_with_model(meta, payload, fold, out_dir)
        _check_extension_request(meta, params.epochs, fold, out_dir)
        source = _extension_source(out_dir)
        resume_from = int(meta.get("epochs_run") or 0)
        action = "extend"
        detail = (
            f"ESTENDER (protocolo P4) de {meta.get('epochs_max')} para {params.epochs} épocas a partir de "
            f"{source.name}/, continuando da época {resume_from + 1}; {MODEL_FILENAME} e {META_FILENAME} atuais vão "
            f"para {ATTEMPTS_DIRNAME}/"
        )
    elif finished is not None:
        meta = finished
        _check_finished_model(meta, payload, fold, out_dir, params.epochs)
        action = "skip"
        detail = (
            f"PULAR: o modelo pronto confere com a impressão digital (melhor época {meta.get('best_epoch')}, "
            f"EER de validação {meta.get('val_eer', float('nan')):.4f}, {meta.get('stop_reason')})"
        )
    elif force:
        action = "fresh"
        detail = "TREINAR DO ZERO (--force: os registros da tentativa anterior, se houver, vão para tentativas/)"
    else:
        found = _read_checkpoint_state(out_dir)
        if found is None:
            _check_no_orphan_outputs(out_dir)
            action, detail = "fresh", "TREINAR DO ZERO (não há modelo pronto nem checkpoint)"
        else:
            ckpt_dir, state = found
            _check_checkpoint_fingerprint(state, payload, ckpt_dir)
            resume_from = int(state["epochs_done"])
            action = "resume"
            detail = f"RETOMAR a partir da época {resume_from + 1} (checkpoint em {ckpt_dir})"

    data = load_training_data(cfg, fold, tables=tables, build_cache=False)
    n_train = int(data.x_train.shape[0])
    steps = steps_per_epoch(n_train, params.batch_size)
    if steps < 1:
        raise ValueError(f"imagens de treino insuficientes ({n_train}) para o lote de {params.batch_size}")

    rng_seed = layout.fold_seed(cfg, fold)
    tf_info = configure_tensorflow(cfg, device=device, seed=training_seed(cfg, fold))
    built = build_trainer(spec, params, len(data.class_ids), weights=_weights_file(weights_info),
                          epoch=max(int(resume_from or 0) - 1, 0))
    pair_meta = data.pairset.meta or {}
    return {
        "profile": str(cfg.profile),
        "synthetic_data": bool("synthetic" in cfg),
        "variant": layout.variant(cfg),
        "system_name": layout.system_a_name(cfg),
        "fold": fold,
        "n_folds": layout.n_folds(cfg),
        "fold_seed": rng_seed,
        # Só numa réplica de treino (train.replica_seeds): a semente que substitui a do fold nas três fontes.
        **({"replica_seed": training_seed(cfg, fold)} if params.replica_seeds is not None else {}),
        # Só num braço do bloco X03 (preprocess.input segmentado ou train.subset): entrada, subconjunto e geometria.
        **({"x03": data.provenance.get("x03")} if segcache.uses_new_keys(cfg) else {}),
        "partition_seed": int(cfg.protocol.cv.partition_seed),
        "num_classes": len(data.class_ids),
        "n_train_subjects": data.provenance["n_train_subjects"],
        "n_train_images": n_train,
        "batch_size": params.batch_size,
        "steps_per_epoch": steps,
        "epochs_max": params.epochs,
        "first_full_margin_epoch": full_margin_start(params) + 1,
        "val_pairset": data.provenance["val_pairset"],
        "n_val_subjects": data.provenance["n_val_subjects"],
        "n_val_images": int(data.x_val.shape[0]),
        "n_val_genuine_pairs": int(data.pairset.n_genuine),
        "n_val_genuine_identical_excluded": pair_meta.get("n_genuine_identical_excluded"),
        "n_val_impostor_pairs": int(data.pairset.n_impostor),
        "n_val_impostor_identical_excluded": pair_meta.get("n_impostor_identical_excluded"),
        "cache_file": data.provenance["cache_file"],
        "cache_sha256": data.provenance["cache_sha256"],
        "model_parameters": int(built.inference.count_params()),
        "trainer_parameters": int(built.trainer.count_params()),
        "input_shape": list(spec.input_shape),
        "embedding_dim": spec.embedding_dim,
        "backbone": spec.backbone,
        "pretrained_weights": weights_info,
        "training_phases": training_phases(params),
        "device": tf_info,
        "fingerprint": fingerprint,
        "fingerprint_payload": payload,
        "out_dir": str(out_dir),
        "out_dir_exists": out_dir.exists(),
        "action": action,
        "action_detail": detail,
        "resume_from_epoch": resume_from,
        "lock": lock_status(cfg),
        **code_identity(),
    }


def format_plan(plan: Mapping) -> list[str]:
    """Linhas de texto do plano devolvido por ``plan_training``."""
    data_kind = "DADOS SINTÉTICOS: verifica só o encanamento" if plan["synthetic_data"] else "dados reais"
    excluded = plan.get("n_val_genuine_identical_excluded")
    genuine = f"{plan['n_val_genuine_pairs']} pares genuínos"
    if excluded is not None:
        genuine += (
            f" ({excluded} idênticos excluídos; {plan['n_val_genuine_pairs'] + int(excluded)} pares da mesma classe)"
        )
    lock = plan["lock"]
    if lock["held"]:
        lock_text = f"OCUPADA pelo PID {lock['holder'].get('pid', 'desconhecido')} (o treino real seria recusado agora)"
    else:
        lock_text = "livre" + ("" if lock["exists"] else " (o arquivo ainda não existe)")
    device = plan["device"]
    return [
        "PLANO DO TREINO (--dry-run: nada é treinado e nada é gravado)",
        f"perfil: {plan['profile']} ({data_kind}) | variante: {plan['variant'] or 'nenhuma (tratamento principal)'} "
        f"| sistema: {plan['system_name']}",
        f"fold: {plan['fold']} de {plan['n_folds']} (índices de 0 a {plan['n_folds'] - 1}) | semente do fold: "
        f"{plan['fold_seed']} | partition_seed: {plan['partition_seed']}",
        f"treino: {plan['num_classes']} classes, {plan['n_train_images']} imagens de {plan['n_train_subjects']} "
        f"indivíduos | lote {plan['batch_size']} | {plan['steps_per_epoch']} passos por época | até "
        f"{plan['epochs_max']} épocas | margem cheia a partir da época {plan['first_full_margin_epoch']}",
        f"validação em conjunto aberto: {plan['val_pairset']} | {plan['n_val_images']} imagens de "
        f"{plan['n_val_subjects']} indivíduos | {genuine} | {plan['n_val_impostor_pairs']} pares impostores",
        f"cache: {plan['cache_file']} (sha256 {plan['cache_sha256']})",
        f"modelo: {plan['model_parameters']} parâmetros no modelo de inferência ({plan['trainer_parameters']} com a "
        f"cabeça ArcFace) | entrada {tuple(plan['input_shape'])} | embedding {plan['embedding_dim']}"
        + (f" | backbone {plan['backbone']}" if plan.get("backbone") not in (None, "poc_cnn") else ""),
        *_plan_extra_lines(plan),
        f"dispositivo: {device['device']} (pedido: {device['device_requested']}; GPUs detectadas: "
        f"{len(device['gpus'])}; política {device['policy']})",
        f"impressão digital do treino: {plan['fingerprint']}",
        f"código: IRISAUTH_CODE_ID = {plan['code_id'] or 'não definido'}",
        f"pasta de saída: {plan['out_dir']} ({'já existe' if plan['out_dir_exists'] else 'ainda não existe'})",
        f"trava ({lock['path']}): {lock_text}",
        f"o que o comando real faria: {plan['action_detail']}",
        "nada foi criado nem alterado",
    ]


def _plan_extra_lines(plan: Mapping) -> list[str]:
    """Linhas do plano sobre pesos pré-treinados, fases e réplica de treino (vazio no tratamento principal)."""
    lines = []
    if plan.get("replica_seed") is not None:
        lines.append(f"réplica de treino: semente {plan['replica_seed']} no lugar da semente do fold "
                     f"{plan['fold_seed']} ({REPLICA_SCOPE})")
    if plan.get("x03"):
        x03 = plan["x03"]
        lines.append(f"X03: entrada {x03.get('input')} | subconjunto {x03.get('train_subset')} "
                     f"({x03.get('n_thousand_with_geometry')} de {x03.get('n_thousand_images')} imagens do Thousand com "
                     f"geometria; sha256 {x03.get('subset_sha256')}) | arquivo lateral {x03.get('geometry_file')} | "
                     f"caixas: {x03.get('boxes')}" + (f" | máscara do aumento: {x03['augment_mask']}"
                                                       if x03.get("augment_mask") else ""))
    weights = plan.get("pretrained_weights")
    if weights:
        lines.append(f"pesos pré-treinados: {weights['weights']} em {weights['file']} ({weights['bytes']} bytes, "
                     f"SHA-256 conferido {weights['sha256']}; nada é baixado)")
    for phase in plan.get("training_phases") or []:
        last = phase["last_epoch"] if phase["last_epoch"] is not None else plan.get("epochs_max")
        lines.append(f"fase {phase['phase']}: épocas {phase['first_epoch']} a {last}, Adam {phase['learning_rate']:g} "
                     f"| treina: {phase['trainable']}")
    return lines


def _pretrained_weights(cfg, spec) -> dict | None:
    """Confere o arquivo de pesos pré-treinados (``None`` se o modelo não parte deles); nada é baixado."""
    if not spec.is_pretrained:
        return None
    from irisauth.models.pretrained import check_pretrained_weights

    info = check_pretrained_weights(cfg)
    if info is None or info["sha256"] != spec.pretrained_sha256:
        raise RuntimeError("model.pretrained não confere com a especificação do modelo (SHA-256 dos pesos)")
    return info


def _weights_file(info: Mapping | None) -> str | None:
    return None if info is None else str(info["file"])


# ----------------------------------------------------------------------------
# Treino
# ----------------------------------------------------------------------------

def _check_checkpoint_fingerprint(state: Mapping, payload: Mapping, ckpt_dir: Path) -> None:
    """Falha (``RuntimeError``) se o checkpoint foi feito com outra configuração ou outros dados."""
    if state.get("fingerprint") == fingerprint_of(payload):
        return
    stored = state.get("fingerprint_payload")
    differences = payload_differences(stored, payload) if isinstance(stored, Mapping) else []
    shown = "; ".join(differences[:12]) if differences else "o checkpoint não traz o conteúdo da impressão digital"
    raise RuntimeError(
        f"há um treino interrompido em {ckpt_dir} feito com outra configuração/dados e ele NÃO será retomado. "
        f"Diferenças (gravado -> atual): {shown}. Saídas: (1) restaure a configuração e os dados daquela "
        "tentativa e repita o comando; ou (2) use --force para arquivá-la em tentativas/ e treinar do zero."
    )


ORPHAN_OUTPUTS = (MODEL_FILENAME, META_FILENAME, HISTORY_FILENAME, WARMUP_BEST_FILENAME, TRAINER_STATE_DIRNAME)


def _check_no_orphan_outputs(out_dir: Path) -> None:
    """Sem checkpoint para retomar, mas com saídas de um treino anterior na pasta: ``RuntimeError``.

    Na sequência normal isso não acontece (``history.csv`` só é gravado depois de um checkpoint,
    e um modelo pronto tem ``model.keras`` e ``model_meta.json`` juntos); é uma pasta alterada à
    mão (por exemplo ``model.keras`` ou ``checkpoint/`` apagados). Começar do zero ali apagaria em
    silêncio o histórico de um treino de horas, então o comando recusa e indica o ``--force``
    (que arquiva os registros em ``tentativas/``).
    """
    leftovers = [name for name in ORPHAN_OUTPUTS if (out_dir / name).exists()]
    if leftovers:
        raise RuntimeError(
            f"{out_dir} tem saídas de um treino anterior ({', '.join(leftovers)}), mas nem um modelo pronto completo "
            f"({MODEL_FILENAME} + {META_FILENAME}) nem um checkpoint para retomar: a pasta foi alterada à mão. O treino "
            "não recomeça do zero em silêncio. Saídas: (1) restaure os arquivos que faltam; ou (2) use --force para "
            f"arquivar os registros em {ATTEMPTS_DIRNAME}/ e treinar do zero."
        )


def _finish_leftover_checkpoint(out_dir: Path) -> None:
    """Conclui a troca ``checkpoint/`` -> ``trainer_state/`` se uma queda a deixou pela metade."""
    current, final = out_dir / CHECKPOINT_DIRNAME, out_dir / TRAINER_STATE_DIRNAME
    if current.is_dir() and not final.exists():
        current.rename(final)
        _flush_dir(out_dir)
    for suffix in (".new", ".old"):
        shutil.rmtree(out_dir / (CHECKPOINT_DIRNAME + suffix), ignore_errors=True)


# ----------------------------------------------------------------------------
# Extensão de um treino que terminou pelo limite de épocas (protocolo P4)
# ----------------------------------------------------------------------------

EXTENSION_SUFFIX = "_extensao"


def _check_extension_request(meta: Mapping, requested_epochs: int, fold: int, out_dir: Path) -> None:
    """Recusa (``RuntimeError``) uma extensão fora do P4: modelo não parou pelo limite, limite não maior, segunda vez."""
    if not extension_possible(meta, requested_epochs):
        raise RuntimeError(
            f"o modelo pronto do fold {fold} em {out_dir} não pode ser estendido para {requested_epochs} épocas: "
            f"stop_reason = {meta.get('stop_reason')!r}, limite anterior {meta.get('epochs_max')}. Só se estende um "
            "treino que terminou pelo limite (max_epochs), para um limite MAIOR."
        )
    if meta.get("extensions"):
        raise RuntimeError(
            f"o modelo do fold {fold} em {out_dir} já foi estendido uma vez ({meta['extensions']}). O protocolo (P4) "
            "eleva o limite uma única vez; para outro limite, treine de novo com --force."
        )


def _extension_source(out_dir: Path) -> Path:
    """Pasta do estado do treino concluído: ``trainer_state/`` ou, se a troca foi interrompida, ``checkpoint/``."""
    for name in (TRAINER_STATE_DIRNAME, CHECKPOINT_DIRNAME):
        if (out_dir / name).is_dir():
            return out_dir / name
    raise RuntimeError(
        f"{out_dir} não tem {TRAINER_STATE_DIRNAME}/ (estado do treino concluído): não é possível estender este "
        "fold. Saída: treine de novo com --force e o limite desejado."
    )


def _prepare_extension(out_dir: Path, meta: Mapping, payload: Mapping, requested_epochs: int) -> dict:
    """Deixa ``checkpoint/`` pronto para continuar o treino de ``meta['epochs_run']`` até ``requested_epochs``.

    Ordem (cada passo é idempotente, então uma queda no meio é retomada pelo mesmo comando):
    1. localiza o estado (``trainer_state/`` ou ``checkpoint/``) e recria ``best.keras`` a partir de
       ``model.keras`` se ele faltar (o arquivo de ``model.keras`` é conferido contra ``model_sha256``);
    2. confere o estado (arquivos, impressão digital, épocas = ``epochs_run``, sem ``stop_reason``);
    3. registra a extensão em ``state.json`` (gravação atômica e descarregada);
    4. renomeia ``trainer_state/`` para ``checkpoint/``;
    5. move ``model.keras`` e ``model_meta.json`` (e copia ``history.csv``) para
       ``tentativas/<data UTC>_extensao/``.
    Devolve o registro da extensão.
    """
    source = _extension_source(out_dir)
    best = source / "best.keras"
    model_path = out_dir / MODEL_FILENAME
    if not best.is_file() or best.stat().st_size == 0:
        if not model_path.is_file():
            raise RuntimeError(f"{source} sem best.keras e {model_path} ausente: não é possível estender")
        if meta.get("model_sha256") and layout.file_sha256(model_path) != meta["model_sha256"]:
            raise RuntimeError(f"{model_path} não confere com model_sha256 de {META_FILENAME}: não é possível estender")
        _copy_durable(model_path, best)
        log.info("extensão: %s recriado a partir de %s", best, model_path)
    try:
        state = _load_checkpoint_state(source)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"estado do treino em {source} danificado ({exc}): não é possível estender") from None
    _check_checkpoint_fingerprint(state, payload, source)
    epochs_run = int(meta.get("epochs_run") or 0)
    if int(state["epochs_done"]) != epochs_run or state.get("stop_reason"):
        raise RuntimeError(
            f"{source}/state.json (épocas {state['epochs_done']}, stop_reason {state.get('stop_reason')!r}) não "
            f"corresponde ao modelo pronto ({epochs_run} épocas, max_epochs): não é possível estender"
        )
    extensions = list(state.get("extensions") or [])
    record = next((r for r in extensions if int(r.get("to_epochs_max", -1)) == int(requested_epochs)), None)
    if record is None:
        if extensions:
            raise RuntimeError(f"{source}/state.json já registra outra extensão ({extensions}): não é possível estender")
        record = {
            "from_epochs_max": int(meta["epochs_max"]),
            "to_epochs_max": int(requested_epochs),
            "at_epoch": epochs_run,
            "previous_best_epoch": meta.get("best_epoch"),
            "previous_val_eer": meta.get("val_eer"),
            "previous_model_sha256": meta.get("model_sha256"),
            "requested_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "rule": "protocolo P4: limite elevado uma vez para um fold que terminou pelo limite de épocas",
        }
        state["extensions"] = extensions + [record]
        tmp = source / "state.json.tmp"
        tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        _flush_file(tmp)
        tmp.replace(source / "state.json")
        _flush_dir(source)
    if source.name == TRAINER_STATE_DIRNAME:
        for suffix in ("", ".new", ".old"):
            shutil.rmtree(out_dir / (CHECKPOINT_DIRNAME + suffix), ignore_errors=True)
        source.rename(out_dir / CHECKPOINT_DIRNAME)
        _flush_dir(out_dir)
    moving = [name for name in (MODEL_FILENAME, META_FILENAME) if (out_dir / name).is_file()]
    if moving:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        target = out_dir / ATTEMPTS_DIRNAME / f"{stamp}{EXTENSION_SUFFIX}"
        counter = 1
        while target.exists():
            counter += 1
            target = out_dir / ATTEMPTS_DIRNAME / f"{stamp}{EXTENSION_SUFFIX}_{counter}"
        target.mkdir(parents=True)
        if (out_dir / HISTORY_FILENAME).is_file():
            shutil.copy2(out_dir / HISTORY_FILENAME, target / HISTORY_FILENAME)
        for name in moving:
            os.replace(out_dir / name, target / name)
        _flush_dir(target)
        _flush_dir(out_dir)
        log.info("extensão: modelo e metadados até a época %d guardados em %s", epochs_run, target)
    return record


def train(cfg, fold: int, epochs: int | None = None, force: bool = False, device: str | None = None,
          extend: bool = False) -> dict:
    """Treina o sistema A para o fold ``fold`` e devolve o conteúdo de ``model_meta.json``.

    Ordem: confere o fold; toma a trava de ``<artifacts>/train.lock``; valida configuração e dados
    e calcula a impressão digital; se há modelo pronto e ``force`` é falso, confere a impressão
    digital e o limite de épocas (igual: devolve os metadados existentes; diferente:
    ``RuntimeError``); com ``force``, arquiva a tentativa anterior em ``tentativas/``; um treino
    interrompido é retomado. Nada é apagado antes de a configuração e os dados terem sido validados.

    ``extend``: com um modelo pronto que terminou pelo limite de épocas e um limite pedido maior,
    continua o treino a partir de ``trainer_state/`` (protocolo P4; ver o docstring do módulo).
    Sem ``extend``, esse caso continua sendo recusado.
    """
    fold = _check_training_fold(cfg, fold)
    if extend and force:
        raise ValueError("--extend e --force não podem ser usados juntos (--force treina do zero)")
    out_dir = layout.e1_dir(cfg, fold)
    model_path, meta_path = out_dir / MODEL_FILENAME, out_dir / META_FILENAME

    lock_fd = _acquire_lock(cfg, fold)
    logfile: logging.FileHandler | None = None
    # O train.log é o registro principal de um treino de horas: as linhas INFO deste pacote têm de
    # chegar a ele mesmo quando train() é chamada como biblioteca, sem setup_logging() (nível
    # padrão do Python: WARNING). O nível anterior é restaurado no fim.
    package_logger = logging.getLogger("irisauth")
    previous_level = package_logger.level
    if package_logger.getEffectiveLevel() > logging.INFO:
        package_logger.setLevel(logging.INFO)
    try:
        # Validação da configuração e dos dados ANTES de qualquer alteração em disco.
        params = train_params_from_config(cfg, epochs)
        spec = _model_spec(cfg)
        check_phase_config(spec, params)
        aug = augment_config_from(cfg.train.get("augment"))
        _biometric()  # falha cedo se o módulo de métricas não estiver disponível
        # Pesos pré-treinados (braço ResNet50): arquivo local conferido pelo SHA-256 antes de qualquer alteração.
        weights_info = _pretrained_weights(cfg, spec)
        tables = load_training_tables(cfg, fold)
        payload = training_fingerprint_payload(cfg, fold, tables=tables)

        data: TrainData | None = None
        if force:
            # Com --force os DADOS também são lidos e conferidos (cache, linhas de treino e de validação)
            # ANTES de arquivar a tentativa anterior e apagar os pesos dela.
            data = load_training_data(cfg, fold, tables=tables)
            archived = _archive_attempt(out_dir)
            _clean_outputs(out_dir)
            if archived is not None:
                log.info("--force: registros da tentativa anterior arquivados em %s", archived)
        elif model_path.is_file() and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if extend and extension_possible(meta, params.epochs) \
                    and int(params.epochs) not in _extension_limits(meta):
                _compare_with_model(meta, payload, fold, out_dir)
                _check_extension_request(meta, params.epochs, fold, out_dir)
                # Os dados são lidos e conferidos ANTES de qualquer arquivo do modelo pronto sair do lugar.
                data = load_training_data(cfg, fold, tables=tables)
                logfile = logging.FileHandler(out_dir / LOG_FILENAME, encoding="utf-8")
                logfile.setFormatter(
                    logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
                )
                logging.getLogger().addHandler(logfile)
                record = _prepare_extension(out_dir, meta, payload, params.epochs)
                log.info("extensão do fold %d (protocolo P4): limite de %d para %d épocas, continuando da época %d",
                         fold, record["from_epochs_max"], record["to_epochs_max"], record["at_epoch"] + 1)
                return _train(cfg, fold, params, spec, aug, tables, payload, device, out_dir, data=data,
                              weights_info=weights_info)
            _check_finished_model(meta, payload, fold, out_dir, params.epochs)
            if extend:
                log.info("--extend: o modelo do fold %d não tem o que estender (stop_reason %s, %s épocas, limite %s); "
                         "reaproveitado", fold, meta.get("stop_reason"), meta.get("epochs_run"), meta.get("epochs_max"))
            _finish_leftover_checkpoint(out_dir)
            log.info(
                "modelo do fold %d já existe em %s e confere com a impressão digital do treino (melhor época %s, "
                "EER de validação %.4f, %s épocas, %s); nada a fazer (use --force para treinar de novo)",
                fold, out_dir, meta.get("best_epoch"), meta.get("val_eer", float("nan")), meta.get("epochs_run"),
                meta.get("stop_reason"),
            )
            return meta

        out_dir.mkdir(parents=True, exist_ok=True)
        logfile = logging.FileHandler(out_dir / LOG_FILENAME, encoding="utf-8")
        logfile.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        logging.getLogger().addHandler(logfile)
        return _train(cfg, fold, params, spec, aug, tables, payload, device, out_dir, data=data,
                      weights_info=weights_info)
    finally:
        if logfile is not None:
            logging.getLogger().removeHandler(logfile)
            logfile.close()
        package_logger.setLevel(previous_level)
        _release_lock(lock_fd)


def _train(cfg, fold, params, spec, aug, tables, payload, device, out_dir, data: TrainData | None = None,
           weights_info: Mapping | None = None) -> dict:
    model_path, meta_path, history_path = out_dir / MODEL_FILENAME, out_dir / META_FILENAME, out_dir / HISTORY_FILENAME
    nan_policy = str(cfg.e1.get("nan_policy", "reject"))
    fmr_targets = [float(t) for t in cfg.e1.get("fmr_targets", [0.01, 0.001])]
    pad_value = int(cfg.preprocess.pad_value)
    real_data = "synthetic" not in cfg

    data = data if data is not None else load_training_data(cfg, fold, tables=tables)
    num_classes = len(data.class_ids)
    n_train = int(data.x_train.shape[0])
    steps = steps_per_epoch(n_train, params.batch_size)
    if steps < 1:
        raise ValueError(f"imagens de treino insuficientes ({n_train}) para o lote de {params.batch_size}")
    fingerprint = fingerprint_of(payload)

    found = _read_checkpoint_state(out_dir)
    state: dict | None = None
    ckpt_dir: Path | None = None
    if found is not None:
        ckpt_dir, state = found
        _check_checkpoint_fingerprint(state, payload, ckpt_dir)
    else:
        _check_no_orphan_outputs(out_dir)
    start_epoch = int(state["epochs_done"]) if state else 0
    extensions = list(state.get("extensions") or []) if state else []
    if extensions and int(params.epochs) < int(extensions[-1]["to_epochs_max"]):
        raise RuntimeError(
            f"o treino do fold {fold} em {out_dir} é uma extensão em andamento até {extensions[-1]['to_epochs_max']} "
            f"épocas (protocolo P4), mas o limite pedido agora é {params.epochs}. Repita o comando com --epochs "
            f"{extensions[-1]['to_epochs_max']}."
        )

    # ÚNICA semente dos geradores aleatórios do treino: a do fold. O índice do fold nunca é semente.
    rng_seed = layout.fold_seed(cfg, fold)
    # Semente das três fontes aleatórias (Keras, ordem dos lotes, aumento): a do fold ou, numa réplica de treino
    # (train.replica_seeds, só em variante), a da réplica. Sem réplica, train_seed == rng_seed.
    train_seed = training_seed(cfg, fold)
    # Na retomada usa-se uma semente derivada, para não repetir a sequência de dropout/ruído da época 0.
    keras_seed = train_seed if start_epoch == 0 else train_seed + 1_000_003 * start_epoch
    tf_info = configure_tensorflow(cfg, device=device, seed=keras_seed)

    import keras

    from irisauth.models.arcface import margin_schedule
    from irisauth.models.embedder import IrisEmbedder

    # Na retomada o modelo sai compilado na fase da última época concluída (variáveis do otimizador do
    # checkpoint); o laço troca de fase no início da época em que ela muda.
    built = build_trainer(spec, params, num_classes, weights=_weights_file(weights_info),
                          epoch=max(start_epoch - 1, 0))
    trainer, inference, head = built.trainer, built.inference, built.head
    embedder = IrisEmbedder(
        inference, spec.height, spec.width, pad_value, batch_size=params.eval_batch_size,
    )
    first_full = full_margin_start(params)

    if state is None:
        state = new_training_state(payload, phase_learning_rate(params, 0))
        log.info("treino novo: fold %d (semente do fold %d), %d classes, %d imagens, %d passos/época",
                 fold, rng_seed, num_classes, n_train, steps)
    else:
        _restore_checkpoint(ckpt_dir, trainer)
        built.optimizer.learning_rate.assign(float(state["learning_rate"]))
        state["resumed_at_epochs"] = list(state.get("resumed_at_epochs", [])) + [start_epoch]
        state.setdefault("segments", [])
        for key in ("warmup_best_epoch", "warmup_best_val_eer", "warmup_best_threshold"):
            state.setdefault(key, None)
        if ckpt_dir.name != CHECKPOINT_DIRNAME:
            shutil.rmtree(out_dir / CHECKPOINT_DIRNAME, ignore_errors=True)
            ckpt_dir.rename(out_dir / CHECKPOINT_DIRNAME)
        shutil.rmtree(out_dir / (CHECKPOINT_DIRNAME + ".new"), ignore_errors=True)
        log.info("retomando o treino do fold %d (semente do fold %d) a partir da época %d (melhor EER até aqui: %s)",
                 fold, rng_seed, start_epoch + 1, state["best_eer"])

    # ---- proveniência do segmento (cada início ou retomada é um segmento; só registro) ----
    identity = code_identity()
    libraries = _library_versions()
    segment = {
        "start_epoch": start_epoch,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pid": os.getpid(),
        "code_id": identity["code_id"],
        "code_dir": identity["code_dir"],
        "command": " ".join(sys.argv),
        "device": tf_info["device"],
        "keras_seed": keras_seed,
        "libraries": libraries,
    }
    previous = state["segments"][-1] if state["segments"] else None
    state["segments"] = list(state["segments"]) + [segment]
    log.info("segmento %d (a partir da época %d): código %s (%s) | comando: %s",
             len(state["segments"]), start_epoch + 1, identity["code_id"] or "sem IRISAUTH_CODE_ID",
             identity["code_dir"] or "código do repositório", segment["command"])
    log.info("bibliotecas: %s", ", ".join(f"{k} {v}" for k, v in libraries.items()))
    if previous is not None and previous.get("code_id") != identity["code_id"]:
        log.warning("o identificador do código mudou entre segmentos do mesmo treino: %s -> %s",
                    previous.get("code_id"), identity["code_id"])
    if identity["code_id"] is None and real_data:
        log.warning("IRISAUTH_CODE_ID não definido em um perfil com dados reais: este segmento não fica associado "
                    "a uma cópia congelada do código (use scripts/run_frozen.sh)")

    log.info("impressão digital do treino: %s", fingerprint)
    if params.replica_seeds is not None:
        log.info("réplica de treino: semente %d no lugar da semente do fold %d (%s); semente do Keras deste "
                 "segmento: %d", train_seed, rng_seed, REPLICA_SCOPE, keras_seed)
    if segcache.uses_new_keys(cfg):
        log.info("X03: entrada %s | subconjunto %s | arquivo lateral %s | caixas: %s",
                 segcache.preprocess_input(cfg), segcache.train_subset(cfg),
                 (data.provenance.get("x03") or {}).get("geometry_file"), (data.provenance.get("x03") or {}).get("boxes"))
    log.info("dispositivo: %s | parâmetros do modelo: %d | entrada: %s | embedding: %d",
             tf_info["device"], trainer.count_params(), spec.input_shape, spec.embedding_dim)
    log.info("validação em conjunto aberto: %s (%d genuínos, %d impostores, %d imagens)",
             data.provenance["val_pairset"], data.pairset.n_genuine, data.pairset.n_impostor, len(data.val_ids))

    for epoch in range(start_epoch, params.epochs):
        if state["stop_reason"]:
            break
        margin = margin_schedule(
            epoch, params.margin, params.margin_warmup_epochs, params.margin_start, params.margin_hold_epochs
        )
        head.set_margin(margin)
        phase = training_phase(params, epoch)
        if phase is not None and phase != built.phase:
            # Troca de fase (época frozen_epochs + 1): backbone destravado, otimizador novo e taxa da fase.
            apply_training_phase(built, params, phase)
            state["learning_rate"] = phase_learning_rate(params, epoch)
            state.setdefault("phase_changes", []).append({"at_epoch": epoch + 1, "phase": phase,
                                                          "learning_rate": state["learning_rate"]})
            log.info("  fase %s a partir da época %d: backbone %s, Adam %.2e (otimizador novo)", phase, epoch + 1,
                     "destravado" if phase == PHASE_FULL else "congelado", state["learning_rate"])
        lr = float(state["learning_rate"])
        built.optimizer.learning_rate.assign(lr)

        order = np.random.default_rng([train_seed, epoch]).permutation(n_train)
        t0 = time.perf_counter()
        seen = 0
        # train_on_batch devolve a perda e a acurácia DO LOTE (o Keras zera as métricas a cada
        # chamada); a média da época é acumulada aqui, ponderada pelo tamanho do lote.
        sums = {"loss": 0.0, "acc": 0.0, "loss_no_margin": 0.0, "acc_no_margin": 0.0}

        def make_batch(step: int, order=order, epoch=epoch):
            idx = np.sort(order[step * params.batch_size:(step + 1) * params.batch_size])
            if data.masks is not None:
                # Bloco X03, recorte mascarado: a máscara M_rec de cada imagem substitui a caixa no aumento de dados.
                xb = augment_batch(data.x_train[idx], batch_rng(train_seed, epoch, step), aug, data.boxes[idx], pad_value,
                                   content_masks=segcache.unpack_masks(data.masks[idx]))
                return xb, data.y_train[idx]
            xb = augment_batch(data.x_train[idx], batch_rng(train_seed, epoch, step), aug, data.boxes[idx], pad_value)
            return xb, data.y_train[idx]

        batches = BatchPrefetcher(make_batch, steps)
        try:
            for step, (xb, yb) in enumerate(batches):
                batch_logs = trainer.train_on_batch([xb, yb], built.targets(yb), return_dict=True)
                loss_now = float(batch_logs["loss"])
                if not math.isfinite(loss_now):
                    raise RuntimeError(
                        f"perda não finita na época {epoch + 1}, passo {step + 1}. Sugestões: aumentar "
                        "arcface.margin_warmup_epochs, reduzir train.learning_rate ou definir train.clipnorm"
                    )
                size = yb.shape[0]
                seen += size
                sums["loss"] += loss_now * size
                sums["acc"] += float(batch_logs[built.key_acc]) * size
                sums["loss_no_margin"] += float(batch_logs[built.key_plain_loss]) * size
                sums["acc_no_margin"] += float(batch_logs[built.key_plain_acc]) * size
                if params.log_every_steps > 0 and (step + 1) % params.log_every_steps == 0 and step + 1 < steps:
                    log.info("  época %d passo %d/%d | média da época até aqui: perda %.4f (sem margem %.4f, "
                             "acc %.4f) | %.1f img/s",
                             epoch + 1, step + 1, steps, sums["loss"] / seen, sums["loss_no_margin"] / seen,
                             sums["acc_no_margin"] / seen, seen / (time.perf_counter() - t0))
        finally:
            batches.close()
        if seen != min(n_train, steps * params.batch_size):
            raise RuntimeError(
                f"época {epoch + 1}: {seen} imagens processadas, esperadas {min(n_train, steps * params.batch_size)}"
            )
        train_seconds = time.perf_counter() - t0
        logs = {key: value / seen for key, value in sums.items()}

        t1 = time.perf_counter()
        val = validation_metrics(embedder, data, params.eval_batch_size, nan_policy)
        val_eer, val_threshold = val["eer"], val["threshold"]
        val_seconds = time.perf_counter() - t1

        if is_first_full_margin_epoch(params, epoch):
            # Primeira época de margem cheia: o melhor modelo do aquecimento (ainda em checkpoint/best.keras)
            # é guardado à parte antes de a contabilidade descartar as referências do aquecimento.
            # Idempotente: uma época refeita depois de uma queda repete a cópia a partir do mesmo checkpoint.
            warmup_source = out_dir / CHECKPOINT_DIRNAME / "best.keras"
            if not warmup_source.is_file():
                raise RuntimeError(f"melhor modelo do aquecimento não encontrado em {warmup_source}")
            _copy_durable(warmup_source, out_dir / WARMUP_BEST_FILENAME)
            log.info("  fim do aquecimento da margem: melhor época do aquecimento = %s (EER val %.4f), guardada em %s; "
                     "seleção e paciências recomeçam nesta época",
                     state["best_epoch"], state["best_eer"], WARMUP_BEST_FILENAME)
        improved, lr_message = epoch_bookkeeping(state, epoch, val_eer, val_threshold, lr, params)

        memory = memory_status()
        if phase is not None:
            state.setdefault("phase_by_epoch", {})[str(epoch + 1)] = phase
        state["history"].append({
            "epoch": epoch + 1,
            "margin": round(margin, 6),
            "learning_rate": lr,
            "loss": float(logs["loss"]),
            "train_acc": float(logs["acc"]),
            "loss_no_margin": float(logs["loss_no_margin"]),
            "train_acc_no_margin": float(logs["acc_no_margin"]),
            "val_eer": val_eer,
            "val_eer_threshold": val_threshold,
            "is_best": int(improved),
            "train_seconds": round(train_seconds, 3),
            "val_seconds": round(val_seconds, 3),
            "images_per_second": round(seen / train_seconds, 2),
            "val_genuine_mean": round(val["genuine_mean"], 6),
            "val_genuine_std": round(val["genuine_std"], 6),
            "val_impostor_mean": round(val["impostor_mean"], 6),
            "val_impostor_std": round(val["impostor_std"], 6),
            **memory,
        })
        state["epochs_done"] = epoch + 1
        state["train_seconds"] = float(state["train_seconds"]) + train_seconds + val_seconds
        log.info(
            "época %d/%d margem %.3f lr %.2e perda %.4f | sem margem: perda %.4f acc %.4f | EER val %.4f%s "
            "(limiar %.4f; cosseno genuíno %.3f±%.3f, impostor %.3f±%.3f) | %.1fs treino + %.1fs validação | "
            "RSS do processo %s MiB, memória disponível %s MiB, swap em uso %s MiB",
            epoch + 1, params.epochs, margin, lr, float(logs["loss"]), float(logs["loss_no_margin"]),
            float(logs["acc_no_margin"]), val_eer, " *" if improved else "", val_threshold,
            val["genuine_mean"], val["genuine_std"], val["impostor_mean"], val["impostor_std"],
            train_seconds, val_seconds,
            _fmt_mb(memory["rss_mb"]), _fmt_mb(memory["mem_available_mb"]), _fmt_mb(memory["swap_used_mb"]),
        )
        if lr_message is not None:
            log.info("  EER de validação sem melhora há %d épocas: taxa de aprendizado %.2e -> %.2e", *lr_message)
        _save_checkpoint(out_dir, trainer, inference, state, improved)
        _write_history(history_path, state["history"])
        if state["stop_reason"]:
            log.info("parada antecipada: EER de validação sem melhora há %d épocas", state["es_wait"])

    if state["best_epoch"] is None:
        raise RuntimeError("nenhuma época foi concluída")
    stop_reason = state["stop_reason"] or "max_epochs"

    # ---- finalização: o melhor modelo vira model.keras e é reavaliado a partir do arquivo ----
    best_ckpt = out_dir / CHECKPOINT_DIRNAME / "best.keras"
    _copy_durable(best_ckpt, model_path)
    reloaded = keras.saving.load_model(model_path, compile=False)
    final_embedder = IrisEmbedder(reloaded, spec.height, spec.width, pad_value, batch_size=params.eval_batch_size)
    genuine, impostor = validation_scores(final_embedder, data, params.eval_batch_size)
    decision = decision_thresholds(genuine, impostor, fmr_targets, nan_policy)
    if abs(decision["eer"] - float(state["best_eer"])) > 5e-3:
        log.warning("EER do modelo recarregado (%.4f) difere da registrada no treino (%.4f)",
                    decision["eer"], state["best_eer"])

    history = state["history"]
    best_epoch = int(state["best_epoch"])
    margin_at_best = float(history[best_epoch - 1]["margin"])
    selected_during_warmup = bool(first_full > 0 and best_epoch <= first_full)
    if state.get("warmup_best_epoch") is not None:
        warmup_epoch, warmup_eer = int(state["warmup_best_epoch"]), float(state["warmup_best_val_eer"])
        warmup_threshold = state.get("warmup_best_threshold")
        warmup_file = WARMUP_BEST_FILENAME if (out_dir / WARMUP_BEST_FILENAME).is_file() else None
    elif selected_during_warmup:
        # O treino terminou antes da primeira época de margem cheia: o modelo escolhido É o melhor do aquecimento.
        warmup_epoch, warmup_eer, warmup_threshold = best_epoch, float(state["best_eer"]), state["best_threshold"]
        warmup_file = MODEL_FILENAME
    else:
        warmup_epoch = warmup_eer = warmup_threshold = warmup_file = None
    if margin_at_best < params.margin - 1e-9:
        log.warning(
            "a época escolhida (%d) foi treinada com margem %.3f, abaixo da margem final %.3f: o treino terminou "
            "antes da primeira época de margem cheia (%d). Descreva o modelo como 'treinado sob a rampa até a margem "
            "%.3f', não como ArcFace com m = %.3f",
            best_epoch, margin_at_best, params.margin, first_full + 1, margin_at_best, params.margin,
        )

    epoch_seconds = [h["train_seconds"] for h in history]
    try:
        environment = environment_report(include_tensorflow=False)
    except Exception as exc:  # o relatório de ambiente é acessório; não invalida o treino
        environment = {"error": f"{type(exc).__name__}: {exc}"}
    meta = {
        "system": "A",
        "system_name": layout.system_a_name(cfg),
        "description": _model_description(spec),
        "profile": cfg.profile,
        "synthetic_data": bool("synthetic" in cfg),
        "fold": fold,
        "fold_seed": rng_seed,
        "n_folds": layout.n_folds(cfg),
        "partition_seed": int(cfg.protocol.cv.partition_seed),
        "variant": layout.variant(cfg),
        "code_id": identity["code_id"],
        "code_dir": identity["code_dir"],
        "fingerprint": fingerprint,
        "fingerprint_payload": payload,
        "score": "cosine_similarity",
        "decision_rule": "accept if score >= threshold",
        "model_file": MODEL_FILENAME,
        "model_sha256": layout.file_sha256(model_path),
        "model_parameters": int(reloaded.count_params()),
        "input_shape": list(spec.input_shape),
        "embedding_dim": spec.embedding_dim,
        "template_bytes_float32": spec.embedding_dim * 4,
        "preprocess": {"height": spec.height, "width": spec.width, "pad_value": pad_value},
        "num_classes": num_classes,
        "epochs_max": params.epochs,
        "epochs_run": int(state["epochs_done"]),
        "stop_reason": stop_reason,
        "best_epoch": best_epoch,
        "first_full_margin_epoch": first_full + 1,
        "margin_at_best_epoch": margin_at_best,
        "selected_during_warmup": selected_during_warmup,
        "selection_rule": (
            "época de margem cheia (época >= first_full_margin_epoch) com a menor EER de validação em conjunto "
            "aberto; redução da taxa de aprendizado e parada antecipada contadas só entre épocas de margem cheia; "
            "um treino que termina antes da primeira época de margem cheia fica com o melhor do aquecimento"
        ),
        "warmup_best_epoch": warmup_epoch,
        "warmup_best_val_eer": warmup_eer,
        "warmup_best_threshold": warmup_threshold,
        "warmup_best_file": warmup_file,
        "val_eer": decision["eer"],
        "val_eer_during_training": float(state["best_eer"]),
        "thresholds": decision["thresholds"],
        "threshold_details": decision["details"],
        "nan_policy": nan_policy,
        "final_learning_rate": float(state["learning_rate"]),
        "lr_reductions": state["lr_reductions"],
        "train_seconds": round(float(state["train_seconds"]), 2),
        "seconds_per_epoch_train_mean": round(float(np.mean(epoch_seconds)), 3),
        "steps_per_epoch": steps,
        "resumed_at_epochs": state["resumed_at_epochs"],
        "extensions": list(state.get("extensions") or []),
        "segments": state["segments"],
        "trainer_state_dir": TRAINER_STATE_DIRNAME,
        "device": tf_info,
        "libraries": libraries,
        "nondeterminism": NONDETERMINISM_NOTE,
        "model": spec.to_dict(),
        "train": params.to_dict(),
        "augment": aug.to_dict(),
        **_variant_meta(cfg, spec, params, state, weights_info, fold=fold),
        "data": data.provenance,
        "config": cfg.to_dict(stringify_paths=True),
        "environment": environment,
        "command": " ".join(sys.argv),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if segcache.uses_new_keys(cfg):
        # Bloco X03: o carregador do modelo precisa saber a entrada (preprocess.input só fora do padrão).
        # DESVIO DA ESPECIFICAÇÃO: além de preprocess.input (seção 10.2), o campo x03 repete a procedência da entrada
        # e do subconjunto (só com as chaves novas; não entra na impressão digital).
        if segcache.is_segmented_input(cfg):
            meta["preprocess"]["input"] = segcache.preprocess_input(cfg)
        meta["x03"] = data.provenance.get("x03")
    tmp_meta = meta_path.with_name(META_FILENAME + ".tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    _flush_file(tmp_meta)
    tmp_meta.replace(meta_path)
    _flush_dir(out_dir)
    _write_history(history_path, history)
    # O checkpoint final NÃO é apagado: vira trainer_state/ (últimos pesos do modelo de treino com a cabeça
    # ArcFace, otimizador, estado e melhor modelo), de onde um treino que parou pelo limite pode ser estendido.
    # model.keras e model_meta.json já foram descarregados para o disco antes desta troca.
    final_state = out_dir / TRAINER_STATE_DIRNAME
    shutil.rmtree(final_state, ignore_errors=True)
    (out_dir / CHECKPOINT_DIRNAME).rename(final_state)
    for suffix in (".new", ".old"):
        shutil.rmtree(out_dir / (CHECKPOINT_DIRNAME + suffix), ignore_errors=True)
    _flush_dir(out_dir)
    log.info(
        "treino concluído (%s): melhor época %d (margem %.3f), EER de validação %.4f, limiares %s; %.1f s no total; "
        "saídas em %s",
        stop_reason, meta["best_epoch"], margin_at_best, meta["val_eer"],
        {k: round(v, 4) for k, v in meta["thresholds"].items()}, meta["train_seconds"], out_dir,
    )
    return meta


def _model_description(spec) -> str:
    if spec.backbone == "resnet50":
        start = "pré-treinada na ImageNet" if spec.is_pretrained else "com inicialização aleatória (só testes)"
        return (f"ResNet50 {start} sobre a mesma entrada 150x150x1 (canal repetido 3 vezes, pré-processamento caffe "
                "no grafo) com cabeça BN-Dropout-FC-BN e a mesma camada ArcFace (braço exploratório)")
    return "CNN livre de segmentação (arquitetura da prova de conceito) com cabeça ArcFace"


def _variant_meta(cfg, spec, params, state: Mapping, weights_info: Mapping | None, fold: int | None = None) -> dict:
    """Campos de ``model_meta.json`` próprios das variantes, do ajuste fino em fases e da réplica de treino.

    Vazio no tratamento principal. Os três campos da réplica (``replica_seed``, ``replica_seeds`` e
    ``replica_scope``) só existem com ``train.replica_seeds``.
    """
    out: dict = {}
    if layout.variant(cfg) is not None:
        out["exploratory"] = True
        out["exploratory_note"] = (
            "variante exploratória do sistema A: não altera a decisão principal do E1 (cnn x openiris)"
        )
    if params.replica_seeds is not None and fold is not None:
        out["replica_seed"] = int(params.replica_seeds[int(fold)])
        out["replica_seeds"] = [int(s) for s in params.replica_seeds]
        out["replica_scope"] = REPLICA_SCOPE
    if spec.backbone != "poc_cnn":
        out["backbone"] = spec.backbone
        out["pretrained_weights"] = dict(weights_info) if weights_info else None
    phases = training_phases(params)
    if phases:
        out["training_phases"] = phases
        out["phase_changes"] = list(state.get("phase_changes") or [])
        out["phase_by_epoch"] = dict(state.get("phase_by_epoch") or {})
    return out


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Treina o sistema A (CNN livre de segmentação + ArcFace) para um fold do protocolo.",
    )
    add_config_argument(parser)
    parser.add_argument("--fold", required=True, type=int,
                        help="índice do fold (0 a protocol.cv.n_folds - 1, um de protocol.folds); NÃO é a semente")
    parser.add_argument("--epochs", type=int, default=None,
                        help="número máximo de épocas (padrão: train.epochs); não serve para pausar um treino")
    parser.add_argument("--force", action="store_true",
                        help="arquiva a tentativa anterior em tentativas/ e treina do zero")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default=None,
                        help="dispositivo (padrão: IRISAUTH_DEVICE ou runtime.device)")
    parser.add_argument("--dry-run", action="store_true",
                        help="confere configuração, dados, cache e modelo, mostra o plano e sai sem treinar e sem gravar nada")
    parser.add_argument("--extend", action="store_true",
                        help="protocolo P4: estende um fold que terminou pelo limite de épocas até o limite de --epochs, "
                             "continuando de trainer_state/ (uma única vez)")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    if args.dry_run:
        plan = plan_training(cfg, args.fold, epochs=args.epochs, force=args.force, device=args.device,
                             extend=args.extend)
        print("\n".join(format_plan(plan)))
        return 0
    meta = train(cfg, args.fold, epochs=args.epochs, force=args.force, device=args.device, extend=args.extend)
    print(
        f"{layout.rep_tag(meta['fold'])}: melhor época {meta['best_epoch']}/{meta['epochs_run']} "
        f"EER de validação {meta['val_eer']:.4f} -> {layout.e1_dir(cfg, args.fold) / MODEL_FILENAME}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
