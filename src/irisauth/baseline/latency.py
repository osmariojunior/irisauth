"""Latência por verificação e tamanho do template do sistema B (open-iris), para o E1.

Uma verificação do sistema B = extrair o template da imagem de sonda (pipeline do
open-iris) + comparar com um template já cadastrado (casador oficial). A medição
roda em ``.venv-openiris`` (script ``openiris_latency.py``), em processo único.

    python -m irisauth.baseline.latency --config configs/full.yaml --pairset thousand_test_fold0

Para a comparação pareada com o sistema A (Wilcoxon), use
:func:`measure_latency` com exatamente os mesmos pares (sonda, cadastrada) usados
na medição do sistema A.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from irisauth.baseline import hamming
from irisauth.baseline.codes import (
    SYSTEM,
    SYSTEMS,
    baseline_setting,
    codes_file,
    load_codes,
    matcher_settings,
    openiris_python,
    system_quality_gates,
)
from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data.layout import image_path, load_manifest, load_pairs, pairset_dataset

LOG = logging.getLogger("irisauth.baseline.latency")

__all__ = ["sample_verification_pairs", "measure_latency", "summarize_latency", "template_size", "main"]

DEFAULT_CODE_SHAPE = (16, 256, 2, 2)  # 2 wavelets de Gabor, 16 x 256 posições, parte real e imaginária


def latency_script() -> Path:
    """Caminho do script autônomo de latência (roda em ``.venv-openiris``)."""
    return Path(__file__).resolve().with_name("openiris_latency.py")


def sample_verification_pairs(cfg, pairset_name: str, n: int, seed: int) -> list[tuple[str, str]]:
    """Sorteia ``n`` verificações (sonda, cadastrada) de um conjunto de pares, metade genuínas.

    O sorteio é determinístico (``numpy.random.default_rng(seed)``), para que os
    sistemas A e B possam ser medidos nas mesmas verificações.
    """
    pairs = load_pairs(cfg, pairset_name)
    rng = np.random.default_rng(int(seed))
    genuine = np.flatnonzero(pairs.label == 1)
    impostor = np.flatnonzero(pairs.label == 0)
    n_gen = min(len(genuine), n // 2)
    n_imp = min(len(impostor), n - n_gen)
    chosen = np.concatenate([
        rng.choice(genuine, size=n_gen, replace=False) if n_gen else np.zeros(0, dtype=np.int64),
        rng.choice(impostor, size=n_imp, replace=False) if n_imp else np.zeros(0, dtype=np.int64),
    ])
    rng.shuffle(chosen)
    return [(str(pairs.image_ids[pairs.idx_a[k]]), str(pairs.image_ids[pairs.idx_b[k]])) for k in chosen]


def measure_latency(
    cfg,
    dataset: str,
    pairs: Sequence[tuple[str, str]],
    *,
    system: str = SYSTEM,
    ort_threads: int | None = None,
    warmup: int | None = None,
    out: Path | None = None,
) -> dict:
    """Mede a latência de cada verificação ``(image_id da sonda, image_id cadastrada)``.

    Args:
        cfg: configuração carregada.
        dataset: subconjunto das imagens (thousand, interval, lamp ou syn).
        pairs: verificações a medir; a primeira imagem é a sonda.
        system: ``openiris`` ou ``openiris_noqa``.
        ort_threads: threads ONNX (None = ``cfg.baseline.latency.ort_threads``; 0 = padrão da biblioteca).
        warmup: extrações de aquecimento (None = ``cfg.baseline.latency.warmup``).
        out: se informado, guarda o NPZ bruto nesse caminho.

    Returns:
        dicionário com arrays alinhados a ``pairs``: ``probe_ids``, ``enrolled_ids``,
        ``extract_ms``, ``match_ms``, ``total_ms`` (extração + casamento), ``read_ms``,
        ``probe_ok``, ``enrolled_ok``, ``similarity`` (1 - distância; NaN sem comparação)
        e ``meta`` (dict).
    """
    quality_gates = system_quality_gates(system)
    settings = baseline_setting(cfg, "latency")
    ort_threads = int(settings["ort_threads"] if ort_threads is None else ort_threads)
    warmup = int(settings["warmup"] if warmup is None else warmup)
    manifest = load_manifest(cfg, dataset).set_index("image_id")
    wanted = {image_id for pair in pairs for image_id in pair}
    unknown = sorted(wanted - set(manifest.index))
    if unknown:
        raise ValueError(f"imagens fora do manifesto de {dataset!r}: {unknown[:5]}")

    def item(image_id: str) -> dict:
        row = manifest.loc[image_id]
        return {"image_id": image_id, "path": str(image_path(cfg, row["rel_path"])), "eye": str(row["eye"])}

    tasks = {"pairs": [{"probe": item(a), "enrolled": item(b)} for a, b in pairs]}
    with tempfile.TemporaryDirectory(prefix="irisauth_latency_") as tmp:
        tasks_path = Path(tmp) / "tasks.json"
        tasks_path.write_text(json.dumps(tasks), encoding="utf-8")
        out_path = Path(out) if out is not None else Path(tmp) / "latency.npz"
        command = [
            str(openiris_python(cfg)), str(latency_script()),
            "--tasks", str(tasks_path), "--out", str(out_path),
            "--ort-threads", str(ort_threads), "--warmup", str(warmup),
            "--matcher", json.dumps(matcher_settings(cfg)),
        ]
        if not quality_gates:
            command.append("--disable-quality-gates")
        env = dict(os.environ)
        for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(name, None)
        # A medição de latência usa as threads padrão das bibliotecas (não herda limites da extração em lote).
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
            env.pop(name, None)
        result = subprocess.run(command, env=env, cwd=str(cfg.project_root), capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"a medição de latência falhou (código {result.returncode}): {result.stderr[-2000:]}")
        with np.load(out_path, allow_pickle=False) as data:
            output = {key: data[key] for key in data.files if key != "meta"}
            output["meta"] = json.loads(str(data["meta"]))
    output["similarity"] = (1.0 - output.pop("distance")).astype(np.float32)
    output["meta"].update(system=system, dataset=dataset)
    return output


def _describe(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def summarize_latency(result: dict) -> dict:
    """Resumo (média, mediana, percentis) dos tempos de :func:`measure_latency`, em ms."""
    complete = result["probe_ok"] & result["enrolled_ok"]
    return {
        "n_verifications": int(len(result["total_ms"])),
        "n_complete": int(complete.sum()),
        "n_probe_failed": int((~result["probe_ok"]).sum()),
        "total_ms_all": _describe(result["total_ms"]),
        "total_ms_complete": _describe(result["total_ms"][complete]),
        "extract_ms": _describe(result["extract_ms"]),
        "match_ms": _describe(result["match_ms"]),
        "read_ms": _describe(result["read_ms"]),
        "meta": result["meta"],
    }


def template_size(cfg=None, dataset: str | None = None, system: str = SYSTEM) -> dict:
    """Tamanho do template do sistema B em bytes (iris code + máscara).

    Com ``cfg`` e ``dataset`` a forma do código é lida de ``codes.npz``; senão usa
    a forma padrão do open-iris 1.11.2: (16, 256, 2, 2) -> 2048 + 2048 = 4096 bytes.
    """
    shape = DEFAULT_CODE_SHAPE
    if cfg is not None and dataset is not None:
        path = codes_file(cfg, dataset, system)
        if path.is_file():
            stored = load_codes(path).code_shape
            if int(np.prod(stored)) > 0:
                shape = stored
    return hamming.template_size_bytes(shape)


@cli_errors
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Mede a latência por verificação do sistema B (open-iris) em verificações sorteadas de um "
                    "conjunto de pares e informa o tamanho do template.",
    )
    add_config_argument(parser)
    parser.add_argument("--pairset", required=True, help="conjunto de pares de onde sortear as verificações")
    parser.add_argument("--n", type=int, default=None, help="número de verificações (padrão: baseline.latency.n_pairs)")
    parser.add_argument("--seed", type=int, default=None, help="semente do sorteio (padrão: baseline.latency.seed)")
    parser.add_argument("--ort-threads", type=int, default=None,
                        help="threads ONNX (padrão: baseline.latency.ort_threads; 0 = padrão da biblioteca)")
    parser.add_argument("--system", default=SYSTEM, choices=SYSTEMS)
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)
    settings = baseline_setting(cfg, "latency")
    n = int(args.n if args.n is not None else settings["n_pairs"])
    seed = int(args.seed if args.seed is not None else settings["seed"])
    dataset = pairset_dataset(args.pairset)
    pairs = sample_verification_pairs(cfg, args.pairset, n, seed)
    raw_path = Path(cfg.paths.artifacts) / args.system / dataset / f"latency_{args.pairset}.npz"
    LOG.info("medindo %d verificações de %s (sistema %s)...", len(pairs), args.pairset, args.system)
    result = measure_latency(cfg, dataset, pairs, system=args.system, ort_threads=args.ort_threads, out=raw_path)
    summary = summarize_latency(result)
    summary.update(pairset=args.pairset, sampling_seed=seed, template=template_size(cfg, dataset, args.system),
                   raw=str(raw_path))
    out_dir = Path(cfg.paths.results) / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"latencia_{args.system}_{args.pairset}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    total, extract, match = summary["total_ms_all"], summary["extract_ms"], summary["match_ms"]
    LOG.info("verificações: %d (%d completas, %d com falha na sonda)", summary["n_verifications"],
             summary["n_complete"], summary["n_probe_failed"])
    if total.get("n"):
        LOG.info("latência total (ms): mediana %.1f | média %.1f | p95 %.1f", total["median"], total["mean"],
                 total["p95"])
    if extract.get("n"):
        LOG.info("extração (ms): mediana %.1f", extract["median"])
    if match.get("n"):
        LOG.info("casamento oficial (ms): mediana %.2f", match["median"])
    LOG.info("template: %d bytes (iris code %d + máscara %d)", summary["template"]["total_bytes"],
             summary["template"]["iris_code_bytes"], summary["template"]["mask_code_bytes"])
    LOG.info("resumo: %s | dados brutos: %s", summary_path, raw_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
