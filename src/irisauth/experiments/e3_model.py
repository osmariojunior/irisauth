"""E3 (opcional): detector binário genuína x sintética (mesma arquitetura da CNN da prova de conceito + cabeça sigmoide).

Arquitetura: a mesma arquitetura do *backbone* do sistema A
(``irisauth.models.backbone.build_backbone``: sete blocos convolucionais do
notebook, ``Dense1`` e ``EmbeddingBN``), seguida de uma camada ``Dense(1)``. O
detector tem pesos próprios, inicializados ao acaso e treinados do zero aqui:
nenhum peso é carregado de um modelo do sistema A nem compartilhado com ele
(``build_backbone`` é chamado sem pesos; esclarecimento de 19/11/2026, revisão de
19/11/2026, PAD-7). A saída do modelo é o LOGIT; a probabilidade de
genuína é a sigmoide do logit. A perda é a entropia cruzada binária calculada
sobre o logit (equivalente à cabeça sigmoide, numericamente mais estável).

Rótulos: 1 = genuína (*bona fide*), 0 = ataque (sintética). Escore = logit:
quanto maior, mais provável que a imagem seja genuína.

Treino: Adam, lote e taxa de aprendizado de ``e3``; aumento de dados do sistema
A (``train.augment``); pesos por classe para equilibrar genuínas e ataques.
Seleção do modelo e parada antecipada pelo par (D-EER de validação, perda de
validação balanceada), comparado nessa ordem: a perda só desempata, o que
importa quando o D-EER de validação chega a zero cedo. O teste nunca é lido aqui.

Não há retomada no meio do treino (ele é curto); a unidade de retomada do E3 é
o fold/etapa, tratada em ``e3_run``.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Callable

import numpy as np

from irisauth.data.preprocess import to_model_input
from irisauth.experiments.e3_data import E3Settings, ImageSet
from irisauth.experiments.e3_metrics import ATTACK, BONA_FIDE
from irisauth.metrics import pad
from irisauth.models.augment import AugmentConfig, augment_batch, batch_rng

log = logging.getLogger(__name__)

__all__ = ["HISTORY_COLUMNS", "build_detector", "class_weights", "balanced_bce", "predict_logits", "train_detector"]

HISTORY_COLUMNS = [
    "epoch", "learning_rate", "loss", "train_acc", "val_loss", "val_d_eer", "val_threshold",
    "is_best", "train_seconds", "val_seconds", "images_per_second",
]


def build_detector(spec):
    """Detector: imagem ``(H, W, 1)`` em [0, 1] -> logit ``(1,)`` (só camadas padrão do Keras)."""
    import keras
    from keras import layers

    from irisauth.models.backbone import build_backbone

    backbone = build_backbone(spec)
    logit = layers.Dense(1, dtype="float32", name="PadLogit")(backbone.output)
    return keras.Model(backbone.input, logit, name="iris_pad_detector")


def class_weights(label: np.ndarray, balance: bool = True) -> dict[int, float]:
    """Peso de cada classe: ``N / (2 * N_classe)`` (as duas classes pesam o mesmo na perda)."""
    label = np.asarray(label)
    n_bona, n_attack = int(np.count_nonzero(label == BONA_FIDE)), int(np.count_nonzero(label == ATTACK))
    if n_bona == 0 or n_attack == 0:
        raise ValueError("o treino do E3 precisa de genuínas e de ataques")
    if not balance:
        return {BONA_FIDE: 1.0, ATTACK: 1.0}
    total = n_bona + n_attack
    return {BONA_FIDE: total / (2.0 * n_bona), ATTACK: total / (2.0 * n_attack)}


def balanced_bce(logits: np.ndarray, label: np.ndarray) -> float:
    """Entropia cruzada binária a partir dos logits, média das médias das duas classes."""
    z = np.asarray(logits, dtype=np.float64).ravel()
    label = np.asarray(label).ravel()
    loss_bona = np.logaddexp(0.0, -z[label == BONA_FIDE])
    loss_attack = np.logaddexp(0.0, z[label == ATTACK])
    if loss_bona.size == 0 or loss_attack.size == 0:
        return float("nan")
    return float((loss_bona.mean() + loss_attack.mean()) / 2.0)


def predict_logits(model, images: np.ndarray, batch_size: int = 64,
                   progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Logits (float32) de imagens pré-processadas uint8 ``(N, H, W)``, em modo de inferência."""
    n = int(images.shape[0])
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        batch = to_model_input(images[start:start + batch_size])
        out[start:start + batch.shape[0]] = np.asarray(model.predict_on_batch(batch)).reshape(-1)
        if progress is not None:
            progress(min(start + batch_size, n), n)
    if not np.all(np.isfinite(out)):
        raise RuntimeError("o detector produziu logits não finitos (treino divergiu?)")
    return out


def _validation(model, val: ImageSet, batch_size: int, nan_policy: str) -> tuple[float, float, float]:
    logits = predict_logits(model, val.x, batch_size)
    d_eer, threshold = pad.detection_eer(logits[val.label == BONA_FIDE], logits[val.label == ATTACK], nan_policy)
    return float(d_eer), float(threshold), balanced_bce(logits, val.label)


def train_detector(
    train: ImageSet,
    val: ImageSet,
    spec,
    settings: E3Settings,
    aug: AugmentConfig,
    seed: int,
    pad_value: int = 255,
):
    """Treina o detector e devolve ``(modelo com os pesos da melhor época, histórico, info)``.

    Chame ``irisauth.config.configure_tensorflow`` e ``keras.utils.set_random_seed``
    antes. ``seed`` é a semente do fold (``irisauth.data.layout.fold_seed``), nunca o
    índice do fold. Ordem dos lotes e aumento de dados dependem só de ``seed``; dropout,
    ruído gaussiano e inicialização usam a semente do Keras; as operações na GPU
    (Metal) não são determinísticas bit a bit.
    """
    import keras

    from irisauth.models.train import BatchPrefetcher

    n_train = len(train)
    batch_size = settings.batch_size
    steps = n_train // batch_size + (1 if n_train % batch_size >= 2 else 0)
    if steps < 1:
        raise ValueError(f"imagens de treino insuficientes ({n_train}) para o lote de {batch_size}")
    weights = class_weights(train.label, settings.balance_classes)
    sample_weight = np.where(train.label == BONA_FIDE, weights[BONA_FIDE], weights[ATTACK]).astype(np.float32)
    y_train = train.label.astype(np.float32).reshape(-1, 1)

    model = build_detector(spec)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=settings.learning_rate),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[keras.metrics.BinaryAccuracy(name="acc", threshold=0.0)],
        jit_compile=False,
    )
    log.info("E3 (semente do fold %d): %d imagens de treino (%d genuínas, %d ataques), %d passos/época, pesos %s, %d parâmetros",
             seed, n_train, train.n_bona_fide, train.n_attack, steps,
             {k: round(v, 4) for k, v in weights.items()}, model.count_params())

    history: list[dict] = []
    best_key: tuple[float, float] | None = None
    best_weights = None
    best_epoch = 0
    wait = 0
    stop_reason = "max_epochs"
    started = time.perf_counter()
    for epoch in range(settings.epochs):
        order = np.random.default_rng([int(seed), epoch]).permutation(n_train)

        def make_batch(step: int, order=order, epoch=epoch):
            idx = np.sort(order[step * batch_size:(step + 1) * batch_size])
            if settings.augment:
                xb = augment_batch(train.x[idx], batch_rng(seed, epoch, step), aug, train.boxes[idx], pad_value)
            else:
                xb = to_model_input(train.x[idx])
            return xb, y_train[idx], sample_weight[idx]

        t0 = time.perf_counter()
        seen, loss_sum, acc_sum = 0, 0.0, 0.0
        batches = BatchPrefetcher(make_batch, steps)
        try:
            for step, (xb, yb, wb) in enumerate(batches):
                logs = model.train_on_batch(xb, yb, sample_weight=wb, return_dict=True)
                loss_now = float(logs["loss"])
                if not math.isfinite(loss_now):
                    raise RuntimeError(f"E3: perda não finita na época {epoch + 1}, passo {step + 1}")
                size = int(yb.shape[0])
                seen += size
                loss_sum += loss_now * size
                acc_sum += float(logs["acc"]) * size
                if settings.log_every_steps > 0 and (step + 1) % settings.log_every_steps == 0 and step + 1 < steps:
                    log.info("  época %d passo %d/%d perda %.4f acc %.4f %.1f img/s", epoch + 1, step + 1, steps,
                             loss_sum / seen, acc_sum / seen, seen / (time.perf_counter() - t0))
        finally:
            batches.close()
        train_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        val_d_eer, val_threshold, val_loss = _validation(model, val, settings.eval_batch_size, settings.nan_policy)
        val_seconds = time.perf_counter() - t1

        key = (val_d_eer, val_loss)
        improved = best_key is None or key < best_key
        if improved:
            best_key, best_weights, best_epoch, wait = key, model.get_weights(), epoch + 1, 0
        else:
            wait += 1
        history.append({
            "epoch": epoch + 1,
            "learning_rate": settings.learning_rate,
            "loss": loss_sum / seen,
            "train_acc": acc_sum / seen,
            "val_loss": val_loss,
            "val_d_eer": val_d_eer,
            "val_threshold": val_threshold,
            "is_best": int(improved),
            "train_seconds": round(train_seconds, 3),
            "val_seconds": round(val_seconds, 3),
            "images_per_second": round(seen / train_seconds, 2),
        })
        log.info("E3 época %d/%d perda %.4f acc %.4f | validação: D-EER %.4f perda %.4f%s | %.1fs treino + %.1fs validação",
                 epoch + 1, settings.epochs, loss_sum / seen, acc_sum / seen, val_d_eer, val_loss,
                 " *" if improved else "", train_seconds, val_seconds)
        if wait >= settings.early_stopping_patience:
            stop_reason = "early_stopping"
            log.info("E3: parada antecipada (validação sem melhora há %d épocas)", wait)
            break

    model.set_weights(best_weights)
    info = {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "epochs_max": settings.epochs,
        "stop_reason": stop_reason,
        "val_d_eer_during_training": best_key[0],
        "val_loss_during_training": best_key[1],
        "class_weights": {"bona_fide": weights[BONA_FIDE], "attack": weights[ATTACK]},
        "steps_per_epoch": steps,
        "train_seconds": round(time.perf_counter() - started, 2),
        "model_parameters": int(model.count_params()),
    }
    return model, history, info
