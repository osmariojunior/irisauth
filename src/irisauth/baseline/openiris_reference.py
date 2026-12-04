#!/usr/bin/env python
"""Referência do casador OFICIAL do open-iris (script AUTÔNOMO, roda em ``.venv-openiris``).

Serve para validar ``irisauth.baseline.hamming`` (ambiente principal) contra
``iris.HammingDistanceMatcher``. Dois subcomandos:

``templates``  gera templates REAIS a partir de uma imagem NIR de exemplo, aplicando
               transformações (rotação, translação, ruído, ganho, desfoque e
               faixas de oclusão), e opcionalmente das primeiras imagens de um
               manifesto; grava no formato ``codes.npz``.
``match``      calcula, com o casador oficial, a distância de cada par
               (``idx_a`` = sonda, ``idx_b`` = galeria) de um ``codes.npz``.

Uso (normalmente feito pelo teste ``tests/test_baseline_hamming.py``)::

    .venv-openiris/bin/python src/irisauth/baseline/openiris_reference.py templates \
        --image artifacts/openiris_example/example_orb_image_1.png --out /tmp/ref_codes.npz
    .venv-openiris/bin/python src/irisauth/baseline/openiris_reference.py match \
        --codes /tmp/ref_codes.npz --pairs /tmp/pairs.npz --out /tmp/ref_dist.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import openiris_extract as oe  # noqa: E402  (mesmo diretório; não depende do pacote irisauth)


def derived_images(image: np.ndarray, n: int, seed: int) -> list[tuple[str, np.ndarray]]:
    """Variações determinísticas de uma imagem de olho (para obter templates distintos e realistas)."""
    import cv2

    rng = np.random.default_rng(seed)
    height, width = image.shape
    out: list[tuple[str, np.ndarray]] = [("original", image)]
    k = 0
    while len(out) < n:
        k += 1
        kind = k % 6
        if kind == 0:    # rotação em torno do centro (testa a compensação por deslocamento de colunas)
            angle = float(rng.uniform(-14, 14))
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
            img = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
            name = f"rot{angle:+.1f}"
        elif kind == 1:  # translação
            dx, dy = (int(v) for v in rng.integers(-60, 61, size=2))
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
            name = f"shift{dx:+d}{dy:+d}"
        elif kind == 2:  # ruído gaussiano
            sigma = float(rng.uniform(3, 14))
            img = np.clip(image.astype(np.float32) + rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)
            name = f"noise{sigma:.1f}"
        elif kind == 3:  # ganho e gama
            gain, gamma = float(rng.uniform(0.75, 1.25)), float(rng.uniform(0.8, 1.25))
            img = np.clip(255.0 * (image / 255.0) ** gamma * gain, 0, 255).astype(np.uint8)
            name = f"gain{gain:.2f}g{gamma:.2f}"
        elif kind == 4:  # desfoque leve + rotação pequena
            angle = float(rng.uniform(-6, 6))
            matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
            img = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
            img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.6, 1.4)))
            name = f"blur_rot{angle:+.1f}"
        else:            # faixa clara no alto (simula pálpebra: altera a máscara)
            img = image.copy()
            band = int(rng.uniform(0.18, 0.36) * height)
            img[:band] = np.clip(img[:band].astype(np.int32) + 70, 0, 255).astype(np.uint8)
            name = f"band{band}"
        out.append((f"{name}_{k}", img))
    return out


def cmd_templates(args: argparse.Namespace) -> int:
    oe.ensure_segmentation_model()
    pipeline = oe.build_pipeline(ort_threads=args.ort_threads, quality_gates=not args.disable_quality_gates)
    records: list[dict] = []
    if args.image is not None:
        image = oe.read_image(args.image)
        if image is None:
            print(f"ERRO: não foi possível ler {args.image}", file=sys.stderr)
            return 1
        for name, img in derived_images(image, args.n_derived, args.seed):
            for eye in ("R", "L")[: 1 if name != "original" else 2]:
                record, _ = oe.extract_template(pipeline, img, f"example/{name}/{eye}", eye)
                records.append(record)
    if args.manifest is not None:
        rows = oe.read_manifest(args.manifest, None)
        step = max(1, len(rows) // max(1, args.n_manifest))
        for row in rows[::step][: args.n_manifest]:
            image = oe.read_image(Path(args.raw_root) / row["rel_path"])
            if image is None:
                continue
            record, _ = oe.extract_template(pipeline, image, row["image_id"], row["eye"])
            records.append(record)
    if not records:
        print("ERRO: informe --image e/ou --manifest", file=sys.stderr)
        return 1
    arrays = oe.records_to_arrays(records)
    arrays["meta"] = np.asarray(json.dumps({"versions": oe.openiris_info(), "source": "openiris_reference"}))
    oe.save_npz(Path(args.out), arrays)
    print(json.dumps({"n": len(records), "n_ok": int(arrays["ok"].sum()), "out": str(args.out)}))
    return 0


def cmd_match(args: argparse.Namespace) -> int:
    import iris

    codes = oe.load_npz(Path(args.codes))
    pairs = oe.load_npz(Path(args.pairs))
    params = json.loads(args.params) if args.params else {}
    matcher = iris.HammingDistanceMatcher(**params)
    shape = tuple(int(v) for v in codes["code_shape"])
    templates: dict[int, object] = {}

    def template(i: int):
        if i not in templates:
            templates[i] = oe.unpack_template(codes["iris_codes"][i], codes["mask_codes"][i], shape)
        return templates[i]

    idx_a, idx_b = pairs["idx_a"].astype(np.int64), pairs["idx_b"].astype(np.int64)
    distance = np.full(idx_a.shape[0], np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 0/0 em metades sem bits válidos (caso-limite oficial)
        for k, (a, b) in enumerate(zip(idx_a, idx_b)):
            if codes["ok"][a] and codes["ok"][b]:
                distance[k] = float(matcher.run(template(int(a)), template(int(b))))
    np.savez(Path(args.out), distance=distance, params=np.asarray(json.dumps(matcher.params.dict(), default=str)),
             open_iris=np.asarray(iris.__version__))
    print(json.dumps({"n_pairs": int(idx_a.shape[0]), "n_scored": int(np.isfinite(distance).sum()),
                      "open_iris": iris.__version__}))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Referência do casador oficial do open-iris (validação).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_templates = sub.add_parser("templates", help="gera templates reais a partir de uma imagem de exemplo")
    p_templates.add_argument("--image", type=Path, default=None, help="imagem NIR de exemplo")
    p_templates.add_argument("--n-derived", type=int, default=30, help="número de variações da imagem de exemplo")
    p_templates.add_argument("--manifest", type=Path, default=None, help="manifesto com imagens adicionais")
    p_templates.add_argument("--raw-root", type=Path, default=Path("."), help="raiz dos dados do manifesto")
    p_templates.add_argument("--n-manifest", type=int, default=24, help="quantas imagens do manifesto usar")
    p_templates.add_argument("--out", type=Path, required=True, help="codes.npz de saída")
    p_templates.add_argument("--seed", type=int, default=0)
    p_templates.add_argument("--ort-threads", type=int, default=0, help="threads ONNX (<= 0: padrão)")
    p_templates.add_argument("--disable-quality-gates", action="store_true",
                             help="desliga os validadores de qualidade (mais templates, inclusive ruins)")
    p_templates.set_defaults(func=cmd_templates)

    p_match = sub.add_parser("match", help="distâncias do casador oficial para pares de um codes.npz")
    p_match.add_argument("--codes", type=Path, required=True)
    p_match.add_argument("--pairs", type=Path, required=True, help="NPZ com idx_a (sonda) e idx_b (galeria)")
    p_match.add_argument("--out", type=Path, required=True)
    p_match.add_argument("--params", default="", help="JSON com parâmetros do HammingDistanceMatcher")
    p_match.set_defaults(func=cmd_match)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
