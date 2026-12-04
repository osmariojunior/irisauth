#!/usr/bin/env python
"""Latência de uma verificação do sistema B (script AUTÔNOMO, roda em ``.venv-openiris``).

Uma verificação = extrair o template da imagem de sonda com o pipeline do
open-iris + comparar com um template já cadastrado usando o casador oficial
(``iris.HammingDistanceMatcher``). A medição é feita em processo único, uma
verificação por vez, com as imagens já decodificadas em memória (o tempo de
leitura do arquivo é registrado à parte em ``read_ms``).

Entrada (``--tasks``): JSON ``{"pairs": [{"probe": {"image_id", "path", "eye"},
"enrolled": {"image_id", "path", "eye"}}, ...]}``.

Saída (``--out``, NPZ): ``probe_ids``, ``enrolled_ids``, ``extract_ms``,
``match_ms``, ``total_ms`` (= extração + casamento; só extração quando a sonda
falha), ``read_ms``, ``probe_ok``, ``enrolled_ok``, ``distance`` (NaN sem
comparação) e ``meta`` (JSON). É lançado por ``irisauth.baseline.latency``.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import openiris_extract as oe  # noqa: E402  (mesmo diretório; não depende do pacote irisauth)


def run(args: argparse.Namespace) -> int:
    import iris

    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))["pairs"]
    if not tasks:
        print("ERRO: nenhuma verificação na lista de tarefas", file=sys.stderr)
        return 1
    quality_gates = not args.disable_quality_gates
    oe.ensure_segmentation_model()
    pipeline = oe.build_pipeline(ort_threads=args.ort_threads, quality_gates=quality_gates)
    matcher = iris.HammingDistanceMatcher(**(json.loads(args.matcher) if args.matcher else {}))
    session_options = pipeline.nodes["segmentation"].params.session.get_session_options()

    # Imagens em memória (a leitura do disco não entra na latência da verificação).
    images: dict[str, np.ndarray | None] = {}
    read_ms: dict[str, float] = {}
    for task in tasks:
        for side in ("probe", "enrolled"):
            item = task[side]
            if item["image_id"] not in images:
                start = time.perf_counter()
                images[item["image_id"]] = oe.read_image(item["path"])
                read_ms[item["image_id"]] = (time.perf_counter() - start) * 1000.0

    # Cadastro (fora da medição): template de cada imagem cadastrada.
    enrolled: dict[str, object] = {}
    for task in tasks:
        item = task["enrolled"]
        if item["image_id"] in enrolled:
            continue
        image = images[item["image_id"]]
        template = None
        if image is not None:
            _, template = oe.extract_template(pipeline, image, item["image_id"], item["eye"])
        enrolled[item["image_id"]] = template

    # Aquecimento: as primeiras chamadas pagam alocações e caches.
    warm = [t["probe"] for t in tasks if images[t["probe"]["image_id"]] is not None][: max(0, args.warmup)]
    for item in warm:
        oe.extract_template(pipeline, images[item["image_id"]], item["image_id"], item["eye"])

    n = len(tasks)
    extract_ms = np.full(n, np.nan, dtype=np.float64)
    match_ms = np.full(n, np.nan, dtype=np.float64)
    total_ms = np.full(n, np.nan, dtype=np.float64)
    distance = np.full(n, np.nan, dtype=np.float64)
    probe_ok = np.zeros(n, dtype=bool)
    enrolled_ok = np.zeros(n, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, task in enumerate(tasks):
            probe = task["probe"]
            reference = enrolled[task["enrolled"]["image_id"]]
            enrolled_ok[k] = reference is not None
            image = images[probe["image_id"]]
            if image is None:
                continue
            start = time.perf_counter()
            _, template = oe.extract_template(pipeline, image, probe["image_id"], probe["eye"])
            middle = time.perf_counter()
            if template is not None and reference is not None:
                distance[k] = float(matcher.run(template, reference))
                end = time.perf_counter()
                match_ms[k] = (end - middle) * 1000.0
            else:
                end = middle
            probe_ok[k] = template is not None
            extract_ms[k] = (middle - start) * 1000.0
            total_ms[k] = (end - start) * 1000.0

    meta = {
        "versions": oe.openiris_info(),
        "quality_gates": quality_gates,
        "ort_threads_requested": args.ort_threads,
        "ort_intra_op_num_threads": session_options.intra_op_num_threads,  # 0 = padrão (todas as CPUs)
        "warmup": len(warm),
        "matcher": json.loads(json.dumps(matcher.params.dict(), default=str)),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "definition": "total_ms = extração do template da sonda + casamento com um template cadastrado; "
                      "imagem já decodificada em memória; processo único",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        probe_ids=np.asarray([t["probe"]["image_id"] for t in tasks], dtype=np.str_),
        enrolled_ids=np.asarray([t["enrolled"]["image_id"] for t in tasks], dtype=np.str_),
        extract_ms=extract_ms.astype(np.float32),
        match_ms=match_ms.astype(np.float32),
        total_ms=total_ms.astype(np.float32),
        read_ms=np.asarray([read_ms[t["probe"]["image_id"]] for t in tasks], dtype=np.float32),
        probe_ok=probe_ok,
        enrolled_ok=enrolled_ok,
        distance=distance,
        meta=np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
    )
    tmp.replace(out)
    print(json.dumps({"n": n, "probe_ok": int(probe_ok.sum()), "compared": int(np.isfinite(distance).sum()),
                      "total_ms_median": float(np.nanmedian(total_ms)) if np.isfinite(total_ms).any() else None}))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Mede a latência de verificações do sistema B (open-iris).")
    parser.add_argument("--tasks", type=Path, required=True, help="JSON com os pares (sonda, cadastrada)")
    parser.add_argument("--out", type=Path, required=True, help="NPZ de saída")
    parser.add_argument("--ort-threads", type=int, default=0,
                        help="threads ONNX (0 = padrão do onnxruntime, como o open-iris é distribuído)")
    parser.add_argument("--warmup", type=int, default=5, help="extrações de aquecimento antes da medição")
    parser.add_argument("--disable-quality-gates", action="store_true",
                        help="desliga os validadores de qualidade do open-iris")
    parser.add_argument("--matcher", default="", help="JSON com parâmetros do HammingDistanceMatcher")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
