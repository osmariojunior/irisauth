#!/usr/bin/env python
"""Conferência da GPU (Metal) antes do treino real do sistema A.

Uso (a partir da raiz do repositório):
    .venv/bin/python scripts/gpu_preflight.py [--config configs/full.yaml] [--fold 0]
    .venv/bin/python scripts/gpu_preflight.py --config configs/full.yaml --fold 0 --cpu-val-eer   # passo 7

Com o código congelado (o mesmo que vai treinar):
    scripts/run_frozen.sh execucoes/<cópia> scripts/gpu_preflight.py --config configs/full.yaml --fold 0

Por quê: o plug-in tensorflow-metal traz núcleos próprios para as operações aleatórias sem estado
que o dropout e o ruído gaussiano do Keras 3 usam, e a combinação TensorFlow 2.19.1 +
tensorflow-metal 1.2.0 não está na tabela de compatibilidade do plug-in. Nenhum teste da suíte
usa a GPU. Este roteiro exercita, na GPU e com o modelo do perfil construído pelo código do
projeto (``irisauth.models.train.build_trainer``), exatamente o que o treino depende:

    1. ``Dropout(0.5)`` sobre um tensor de uns, dentro de uma ``tf.function``, três chamadas:
       fração mantida entre 0,45 e 0,55 em cada uma e as três máscaras diferentes entre si;
    2. ``GaussianNoise(0.1)`` sobre zeros, três chamadas: desvio padrão entre 0,09 e 0,11 e as
       três saídas diferentes entre si;
    3. duas passagens em modo de TREINO do backbone sobre as mesmas 32 imagens reais diferem
       (dropout e ruído ativos); duas passagens em modo de INFERÊNCIA coincidem a 1e-6;
    4. vinte passos de ``train_on_batch`` em um lote fixo, com margem 0: perdas finitas e a
       última menor que a primeira.

Saída: uma linha ``PASS`` ou ``FAIL`` por conferência e o código de saída 0 (todas passaram) ou
1 (alguma falhou: NÃO treine na GPU; relate). Código 2: não foi possível executar (sem GPU, cache
ausente, um treino em andamento).

O roteiro NÃO grava nada (nenhum arquivo, nem a trava do treino, nem ``__pycache__``), não
reconstrói o cache e não treina além dos vinte passos no lote fixo; o modelo é descartado ao fim.
As 32 imagens são de indivíduos de TREINO do fold (os de teste nunca são lidos).

Modo ``--cpu-val-eer`` (passo 7 do plano de execução, DEPOIS de o fold terminar; não usa a GPU):
recalcula na CPU a EER de validação do ``model.keras`` do fold, pelo mesmo código da validação do
treino (pares ``thousand_val_fold<K>``; nenhum par de teste é pontuado), e compara com o
``val_eer`` de ``model_meta.json``: PASS se a diferença for de no máximo 3e-4. Antes, o modelo é
conferido contra a configuração, a partição e os pares atuais (impressão digital do treino) e o
arquivo contra o ``model_sha256`` dos metadados. Também não grava nada.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True   # nada é gravado, nem os .pyc dos módulos importados daqui em diante

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_IMAGES = 32          # um lote do treino
N_CLASSES_IN_BATCH = 8  # 8 classes x 4 imagens
N_STEPS = 20
TOLERANCE_INFERENCE = 1e-6
TOLERANCE_CPU_VAL_EER = 3e-4   # passo 7: |EER de validação na CPU - val_eer de model_meta.json|


def _line(ok: bool, number: int, title: str, detail: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {number}. {title}: {detail}", flush=True)
    return ok


def _pairwise_different(arrays) -> bool:
    return all(not np.array_equal(arrays[i], arrays[j]) for i in range(len(arrays)) for j in range(i + 1, len(arrays)))


def _fixed_batch(cfg, fold: int):
    """32 imagens reais do cache (8 classes de treino x 4 imagens) e os rótulos; nada é gravado."""
    from irisauth.data.preprocess import load_cache, to_model_input
    from irisauth.models.train import load_training_tables

    tables = load_training_tables(cfg, fold)
    per_class = N_IMAGES // N_CLASSES_IN_BATCH
    chosen = tables.train_df[tables.train_df["class_id"].isin(tables.class_ids[:N_CLASSES_IN_BATCH])]
    chosen = chosen.groupby("class_id", sort=True).head(per_class).sort_values("image_id")
    if len(chosen) != N_IMAGES:
        raise RuntimeError(f"esperadas {N_IMAGES} imagens de treino para o lote fixo; encontradas {len(chosen)}")
    images, cache_ids = load_cache(cfg, "thousand", build=False)     # build=False: nunca reconstrói (não grava)
    position = {image_id: i for i, image_id in enumerate(cache_ids)}
    rows = np.array(sorted(position[i] for i in chosen["image_id"]), dtype=np.int64)
    by_row = {position[i]: c for i, c in zip(chosen["image_id"], chosen["class_id"])}
    class_index = {c: i for i, c in enumerate(tables.class_ids)}
    labels = np.array([class_index[by_row[int(r)]] for r in rows], dtype=np.int32)
    batch = to_model_input(np.asarray(images[rows]))
    return tables, batch, labels, [cache_ids[int(r)] for r in rows]


def cpu_val_eer(cfg, fold: int) -> int:
    """Passo 7: EER de validação do modelo pronto do fold recalculada na CPU (0 = PASS, 1 = FAIL, 2 = não executado)."""
    from types import SimpleNamespace

    from irisauth.config import configure_tensorflow
    from irisauth.data import layout
    from irisauth.data.preprocess import load_cache
    from irisauth.models import train
    from irisauth.models.embedder import load_embedder

    started = time.perf_counter()
    print(f"EER DE VALIDAÇÃO NA CPU (passo 7) | perfil {cfg.profile} | fold {fold}", flush=True)
    try:
        # o modelo tem de ser o desta configuração, partição e pares (sem TensorFlow ainda)
        meta = train.assert_model_matches_partition(cfg, fold)
        tables = train.load_training_tables(cfg, fold)
        images, cache_ids = load_cache(cfg, "thousand", build=False)
        tf_info = configure_tensorflow(cfg, device="cpu")
        batch_size = int(cfg.train.get("eval_batch_size", 64))
        embedder = load_embedder(layout.e1_dir(cfg, fold), batch_size=batch_size, warm_up=False)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"NÃO EXECUTADO: {exc}", file=sys.stderr)
        return 2
    position = {image_id: i for i, image_id in enumerate(cache_ids)}
    val_ids = [str(i) for i in tables.pairset.image_ids]
    rows = np.array([position[i] for i in val_ids], dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    x_val = np.empty((rows.shape[0],) + tuple(images.shape[1:]), dtype=np.uint8)
    x_val[order] = np.asarray(images[rows[order]])
    data = SimpleNamespace(x_val=x_val, val_ids=val_ids, pairset=tables.pairset)
    nan_policy = str(meta.get("nan_policy") or cfg.e1.get("nan_policy", "reject"))
    val = train.validation_metrics(embedder, data, batch_size, nan_policy)
    recorded = float(meta["val_eer"])
    diff = abs(val["eer"] - recorded)
    ok = diff <= TOLERANCE_CPU_VAL_EER
    print(f"modelo: {layout.e1_dir(cfg, fold) / 'model.keras'} (melhor época {meta.get('best_epoch')}, treinado em "
          f"{(meta.get('device') or {}).get('device')}) | dispositivo agora: {tf_info['device']}", flush=True)
    print(f"{'PASS' if ok else 'FAIL'}  EER de validação ({tables.pairset_name}: {tables.pairset.n_genuine} genuínos, "
          f"{tables.pairset.n_impostor} impostores): CPU {val['eer']:.6f} | model_meta.json {recorded:.6f} | "
          f"|dif| = {diff:.2e} (aceito: <= {TOLERANCE_CPU_VAL_EER:g})", flush=True)
    print(f"RESULTADO: {'PASS' if ok else 'FAIL: não lance os demais folds; relate'} | "
          f"{time.perf_counter() - started:.1f} s | nada foi gravado", flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Conferência da GPU (Metal) antes do treino real; não grava nada.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "full.yaml",
                        help="perfil (padrão: configs/full.yaml ao lado deste roteiro)")
    parser.add_argument("--fold", type=int, default=0, help="fold de onde saem as 32 imagens de treino (padrão: 0)")
    parser.add_argument("--cpu-val-eer", action="store_true",
                        help="em vez das conferências da GPU: recalcula na CPU a EER de validação do modelo pronto do "
                             "fold e compara com model_meta.json (tolerância 3e-4; passo 7, depois do treino do fold)")
    args = parser.parse_args(argv)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    started = time.perf_counter()

    from irisauth.config import configure_tensorflow, load_config
    from irisauth.data import layout
    from irisauth.models import train

    cfg = load_config(args.config)
    try:
        fold = layout.check_fold(cfg, args.fold)
    except ValueError as exc:
        print(f"NÃO EXECUTADO: {exc}", file=sys.stderr)
        return 2
    if args.cpu_val_eer:
        lock = train.lock_status(cfg)
        if lock["held"]:
            print(f"NÃO EXECUTADO: há um treino em andamento (PID {lock['holder'].get('pid', 'desconhecido')}, trava "
                  f"{lock['path']}); espere ele terminar.", file=sys.stderr)
            return 2
        return cpu_val_eer(cfg, fold)
    print(f"CONFERÊNCIA DA GPU (Metal) | perfil {cfg.profile} | fold {fold} | código "
          f"{os.environ.get('IRISAUTH_CODE_ID') or 'do repositório (sem IRISAUTH_CODE_ID)'}", flush=True)
    lock = train.lock_status(cfg)
    if lock["held"]:
        print(f"NÃO EXECUTADO: há um treino em andamento (PID {lock['holder'].get('pid', 'desconhecido')}, trava "
              f"{lock['path']}); a conferência disputaria a GPU com ele.", file=sys.stderr)
        return 2
    try:
        params = train.train_params_from_config(cfg)
        spec = train._model_spec(cfg)
        tables, batch, labels, image_ids = _fixed_batch(cfg, fold)
        # device="gpu": exige a GPU mesmo que IRISAUTH_DEVICE diga outra coisa (o argumento tem precedência).
        tf_info = configure_tensorflow(cfg, device="gpu", seed=layout.fold_seed(cfg, fold))
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"NÃO EXECUTADO: {exc}", file=sys.stderr)
        return 2

    import keras
    import tensorflow as tf

    num_classes = len(tables.class_ids)
    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__} | dispositivo: {tf_info['device']} "
          f"{tf_info['gpus']} | política {tf_info['policy']}", flush=True)
    print(f"lote fixo: {batch.shape[0]} imagens reais do cache ({batch.shape[1]}x{batch.shape[2]}), "
          f"{len(set(labels.tolist()))} classes de treino do fold {fold} (de {image_ids[0]} a {image_ids[-1]})", flush=True)
    results: list[bool] = []

    # ---- 1. Dropout(0.5) em tf.function ----
    try:
        dropout = keras.layers.Dropout(0.5)

        @tf.function
        def run_dropout(tensor):
            return dropout(tensor, training=True)

        ones = tf.ones((256, 1024), dtype=tf.float32)
        masks = [np.asarray(run_dropout(ones)) != 0.0 for _ in range(3)]
        kept = [float(mask.mean()) for mask in masks]
        ok = all(0.45 <= k <= 0.55 for k in kept) and _pairwise_different(masks)
        results.append(_line(ok, 1, "Dropout(0.5) sobre uns, 3 chamadas em tf.function",
                             f"fração mantida {', '.join(f'{k:.4f}' for k in kept)} (aceito: 0,45 a 0,55); "
                             f"máscaras diferentes entre si: {_pairwise_different(masks)}"))
    except Exception as exc:  # noqa: BLE001 - qualquer erro é uma falha da conferência
        results.append(_line(False, 1, "Dropout(0.5) sobre uns", f"erro: {type(exc).__name__}: {exc}"))

    # ---- 2. GaussianNoise(0.1) em tf.function ----
    try:
        noise = keras.layers.GaussianNoise(0.1)

        @tf.function
        def run_noise(tensor):
            return noise(tensor, training=True)

        zeros = tf.zeros((256, 1024), dtype=tf.float32)
        outputs = [np.asarray(run_noise(zeros)) for _ in range(3)]
        stds = [float(out.std()) for out in outputs]
        means = [float(out.mean()) for out in outputs]
        ok = all(0.09 <= s <= 0.11 for s in stds) and _pairwise_different(outputs)
        results.append(_line(ok, 2, "GaussianNoise(0.1) sobre zeros, 3 chamadas em tf.function",
                             f"desvio padrão {', '.join(f'{s:.4f}' for s in stds)} (aceito: 0,09 a 0,11), média "
                             f"{', '.join(f'{m:+.5f}' for m in means)}; saídas diferentes entre si: "
                             f"{_pairwise_different(outputs)}"))
    except Exception as exc:  # noqa: BLE001
        results.append(_line(False, 2, "GaussianNoise(0.1) sobre zeros", f"erro: {type(exc).__name__}: {exc}"))

    # ---- modelo do perfil, construído pelo código do projeto ----
    try:
        built = train.build_trainer(spec, params, num_classes)
        print(f"modelo: {built.inference.count_params()} parâmetros no backbone + L2 "
              f"({built.trainer.count_params()} com a cabeça ArcFace de {num_classes} classes) | Adam "
              f"lr {params.learning_rate:g} | escala {params.scale:g}", flush=True)
    except Exception as exc:  # noqa: BLE001
        results.append(_line(False, 3, "construção do modelo", f"erro: {type(exc).__name__}: {exc}"))
        results.append(_line(False, 4, "passos de treino", "não executado (o modelo não foi construído)"))
        built = None

    if built is not None:
        # ---- 3. passagens em modo de treino diferem; em modo de inferência coincidem ----
        try:
            x = tf.constant(batch)

            @tf.function
            def forward_inference(images):
                return built.inference(images, training=False)

            @tf.function
            def forward_training(images):
                return built.inference(images, training=True)

            inference = [np.asarray(forward_inference(x)) for _ in range(2)]
            training = [np.asarray(forward_training(x)) for _ in range(2)]
            diff_inference = float(np.max(np.abs(inference[0] - inference[1])))
            diff_training = float(np.max(np.abs(training[0] - training[1])))
            finite = all(np.all(np.isfinite(a)) for a in inference + training)
            ok = finite and diff_inference <= TOLERANCE_INFERENCE and diff_training > TOLERANCE_INFERENCE
            results.append(_line(ok, 3, "backbone nas mesmas 32 imagens reais",
                                 f"modo de treino: max|dif| = {diff_training:.3e} (tem de diferir); modo de "
                                 f"inferência: max|dif| = {diff_inference:.3e} (aceito: <= 1e-6); valores finitos: "
                                 f"{finite}"))
        except Exception as exc:  # noqa: BLE001
            results.append(_line(False, 3, "backbone nas mesmas 32 imagens reais", f"erro: {type(exc).__name__}: {exc}"))

        # ---- 4. vinte passos de treino em um lote fixo, margem 0 ----
        try:
            built.head.set_margin(0.0)
            losses, plain = [], []
            for _ in range(N_STEPS):
                logs = built.trainer.train_on_batch([batch, labels], built.targets(labels), return_dict=True)
                losses.append(float(logs["loss"]))
                plain.append(float(logs[built.key_plain_loss]))
            finite = all(math.isfinite(v) for v in losses)
            ok = finite and losses[-1] < losses[0]
            results.append(_line(ok, 4, f"{N_STEPS} passos de train_on_batch em um lote fixo, margem 0",
                                 f"perda {losses[0]:.4f} -> {losses[-1]:.4f} (mínima {min(losses):.4f}); finitas: "
                                 f"{finite}; a última é menor que a primeira: {losses[-1] < losses[0]}"))
            print("    perdas: " + " ".join(f"{v:.3f}" for v in losses), flush=True)
            print(f"    (margem em uso: {built.head.get_margin():.3f}; perda sem margem do 1º passo: {plain[0]:.4f}; "
                  f"referência: ln({num_classes}) = {math.log(num_classes):.2f} é um chute uniforme)", flush=True)
        except Exception as exc:  # noqa: BLE001
            results.append(_line(False, 4, f"{N_STEPS} passos de train_on_batch", f"erro: {type(exc).__name__}: {exc}"))

    passed = sum(results)
    seconds = time.perf_counter() - started
    verdict = "TODAS AS CONFERÊNCIAS PASSARAM" if passed == len(results) == 4 else "HÁ FALHAS: NÃO TREINE NA GPU; relate"
    print(f"RESULTADO: {passed} de {len(results)} PASS | {verdict} | {seconds:.1f} s | nada foi gravado", flush=True)
    return 0 if passed == len(results) == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
