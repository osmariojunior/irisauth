"""Latência por verificação do sistema A (CNN), nas mesmas verificações medidas para o sistema B.

Uma verificação do sistema A = pré-processar a imagem de sonda (tons de cinza,
redimensionamento com preenchimento, escala) + extrair o embedding (uma imagem
por vez, lote 1) + comparar com um embedding já cadastrado (cosseno). É a mesma
definição usada para o sistema B em ``irisauth.baseline.latency``: imagem já
decodificada em memória (a leitura do arquivo é registrada à parte em
``read_ms``), template cadastrado calculado fora da medição, processo único,
uma verificação por vez, com aquecimento descartado.

O dispositivo do TensorFlow só pode ser escolhido antes da primeira operação do
processo; por isso ``e1_run`` chama este módulo em um subprocesso por
dispositivo (``cpu`` e ``auto``/``gpu``)::

    python -m irisauth.experiments.e1_latency --config CFG --fold 0 \
        --tasks tarefas.json --out latency_cnn_cpu_thousand_test_fold0.npz --device cpu

O modelo é o do fold (``layout.e1_dir``), conferido antes contra a configuração, a partição e os
pares atuais (``irisauth.models.train.assert_model_matches_partition``).

``--tasks``: JSON ``{"pairs": [{"probe": {"image_id", "path"}, "enrolled": {"image_id", "path"}}, ...]}``.

Saída (NPZ, sem pickle): ``probe_ids``, ``enrolled_ids``, ``total_ms`` (=
``preprocess_ms`` + ``embed_ms`` + ``match_ms``), ``read_ms``, ``probe_ok``,
``enrolled_ok``, ``similarity`` e ``meta`` (JSON).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from irisauth.config import add_config_argument, cli_errors, configure_tensorflow, load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments.common import load_average, now_iso

__all__ = ["measure_cnn_latency", "save_latency", "load_latency", "main"]

LATENCY_ARRAYS = ("probe_ids", "enrolled_ids", "total_ms", "read_ms", "probe_ok", "enrolled_ok", "similarity")


def save_latency(path: Path, result: dict) -> Path:
    """Grava o NPZ de latência (arrays alinhados às verificações + ``meta`` em JSON)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for key, value in result.items():
        if key == "meta":
            continue
        arr = np.asarray(value)
        if arr.dtype.kind in "OU":
            arr = arr.astype(np.str_)
        elif arr.dtype.kind == "f":
            arr = arr.astype(np.float32)
        payload[key] = arr
    payload["meta"] = np.asarray(json.dumps(result.get("meta", {}), ensure_ascii=False, sort_keys=True, default=str))
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)
    return path


def load_latency(path: Path) -> dict:
    """Lê um NPZ de latência como dicionário (``meta`` já decodificado)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"medição de latência não encontrada: {path}")
    with np.load(path, allow_pickle=False) as data:
        out = {key: data[key] for key in data.files if key != "meta"}
        out["meta"] = json.loads(str(data["meta"])) if "meta" in data.files else {}
    return out


def measure_cnn_latency(cfg, fold: int, tasks: list[dict], device: str | None = None, warmup: int = 10) -> dict:
    """Mede a latência de cada verificação de ``tasks`` com o modelo do fold ``fold``.

    DEVE ser a primeira coisa a usar o TensorFlow no processo (escolhe o dispositivo).
    """
    if not tasks:
        raise ValueError("nenhuma verificação na lista de tarefas")
    from irisauth.models.train import assert_model_matches_partition

    fold = layout.check_fold(cfg, fold)
    assert_model_matches_partition(cfg, fold)  # modelo de outra configuração/partição: erro (F1)
    load_before = load_average()
    tf_info = configure_tensorflow(cfg, device=device)
    from irisauth.data.preprocess import read_gray
    from irisauth.models.embedder import load_embedder

    embedder = load_embedder(layout.e1_dir(cfg, fold), batch_size=1, warm_up=True)

    # Imagens decodificadas em memória (a leitura do disco não entra na latência da verificação).
    images: dict[str, np.ndarray | None] = {}
    read_ms: dict[str, float] = {}
    for task in tasks:
        for side in ("probe", "enrolled"):
            item = task[side]
            if item["image_id"] in images:
                continue
            start = time.perf_counter()
            try:
                images[item["image_id"]] = read_gray(item["path"])
            except (OSError, ValueError):
                images[item["image_id"]] = None
            read_ms[item["image_id"]] = (time.perf_counter() - start) * 1000.0

    # Cadastro (fora da medição): embedding de cada imagem cadastrada.
    enrolled: dict[str, np.ndarray | None] = {}
    for task in tasks:
        image_id = task["enrolled"]["image_id"]
        if image_id in enrolled:
            continue
        image = images[image_id]
        enrolled[image_id] = None if image is None else embedder.embed_arrays([image])[0]

    def verify(image: np.ndarray, reference: np.ndarray | None) -> tuple[float, float, float, float]:
        t0 = time.perf_counter()
        prepared = embedder.preprocess(image)
        t1 = time.perf_counter()
        embedding = embedder.embed_preprocessed(prepared[None, ...])[0]
        t2 = time.perf_counter()
        score = float(embedding @ reference) if reference is not None else float("nan")
        t3 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0, score

    usable = [t for t in tasks if images[t["probe"]["image_id"]] is not None]
    n_warm = 0
    for task in usable[: max(0, int(warmup))]:
        verify(images[task["probe"]["image_id"]], enrolled[task["enrolled"]["image_id"]])
        n_warm += 1

    n = len(tasks)
    preprocess_ms = np.full(n, np.nan)
    embed_ms = np.full(n, np.nan)
    match_ms = np.full(n, np.nan)
    total_ms = np.full(n, np.nan)
    similarity = np.full(n, np.nan)
    probe_ok = np.zeros(n, dtype=bool)
    enrolled_ok = np.zeros(n, dtype=bool)
    for k, task in enumerate(tasks):
        reference = enrolled[task["enrolled"]["image_id"]]
        enrolled_ok[k] = reference is not None
        image = images[task["probe"]["image_id"]]
        if image is None:
            continue
        pre, emb, match, score = verify(image, reference)
        preprocess_ms[k], embed_ms[k], match_ms[k], similarity[k] = pre, emb, match, score
        total_ms[k] = pre + emb + match
        probe_ok[k] = True

    meta = {
        "system": layout.system_a_name(cfg),
        "fold": int(fold),
        "fold_seed": layout.fold_seed(cfg, fold),
        "profile": cfg.profile,
        "device": tf_info,
        "device_requested": device,
        "model_sha256": embedder.meta.get("model_sha256"),
        "input_shape": [embedder.height, embedder.width, 1],
        "embedding_dim": embedder.embedding_dim,
        "template_bytes": embedder.template_nbytes,
        "warmup": n_warm,
        "batch_size": 1,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "load_average_before": load_before,
        "load_average_after": load_average(),
        "definition": "total_ms = pré-processamento + extração do embedding (lote 1) + comparação por cosseno "
                      "com um embedding cadastrado; imagem já decodificada em memória; processo único",
        "created_at": now_iso(),
    }
    return {
        "probe_ids": np.asarray([t["probe"]["image_id"] for t in tasks], dtype=np.str_),
        "enrolled_ids": np.asarray([t["enrolled"]["image_id"] for t in tasks], dtype=np.str_),
        "total_ms": total_ms,
        "preprocess_ms": preprocess_ms,
        "embed_ms": embed_ms,
        "match_ms": match_ms,
        "read_ms": np.asarray([read_ms[t["probe"]["image_id"]] for t in tasks]),
        "probe_ok": probe_ok,
        "enrolled_ok": enrolled_ok,
        "similarity": similarity,
        "meta": meta,
    }


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mede a latência por verificação do sistema A (CNN) em uma lista de verificações "
                    "(usado por irisauth.experiments.e1_run).",
    )
    add_config_argument(parser)
    parser.add_argument("--fold", required=True, type=int,
                        help="índice do fold do modelo treinado (0 a protocol.cv.n_folds - 1); NÃO é a semente")
    parser.add_argument("--tasks", required=True, type=Path, help="JSON com os pares (sonda, cadastrada)")
    parser.add_argument("--out", required=True, type=Path, help="NPZ de saída")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default=None,
                        help="dispositivo do TensorFlow (padrão: IRISAUTH_DEVICE ou runtime.device)")
    parser.add_argument("--warmup", type=int, default=10, help="verificações de aquecimento antes da medição")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))["pairs"]
    result = measure_cnn_latency(cfg, args.fold, tasks, device=args.device, warmup=args.warmup)
    save_latency(args.out, result)
    finite = result["total_ms"][np.isfinite(result["total_ms"])]
    print(json.dumps({
        "n": int(len(tasks)),
        "device": result["meta"]["device"]["device"],
        "total_ms_median": float(np.median(finite)) if finite.size else None,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
