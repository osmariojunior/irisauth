#!/usr/bin/env python
"""Extração de iris codes com o open-iris (sistema B do experimento E1).

SCRIPT AUTÔNOMO: roda no ambiente separado ``.venv-openiris`` (Python 3.10) e
depende apenas de numpy, OpenCV e do pacote ``iris`` (open-iris). Não importa o
restante de ``irisauth`` nem TensorFlow. É lançado por ``irisauth.baseline.extract``
(ambiente principal), mas também pode ser chamado diretamente::

    .venv-openiris/bin/python src/irisauth/baseline/openiris_extract.py \
        --manifest data/manifests/thousand.csv --raw-root data/raw \
        --out artifacts/full/openiris/thousand/codes.npz --workers 4

Para cada imagem do manifesto o pipeline padrão do open-iris é executado com o
lado do olho correto (L -> left, R -> right) e o resultado é gravado em
``codes.npz``:

    image_ids   str   (N,)      mesma ordem do manifesto
    ok          bool  (N,)      True se um template foi produzido
    iris_codes  uint8 (N, B)    bits empacotados (np.packbits) do iris code
    mask_codes  uint8 (N, B)    bits empacotados da máscara
    code_shape  int32 (4,)      forma antes do empacotamento: (linhas, colunas,
                                wavelets, 2) = formato "antigo" do open-iris,
                                o mesmo da serialização oficial do IrisTemplate
    error       str   (N,)      "" se ok; senão "<TipoDoErro>: <mensagem>"
    error_type  str   (N,)      classe da exceção (motivo da falha)
    error_stage str   (N,)      nó do pipeline em que a falha ocorreu
    error_kind  str   (N,)      "validador" (controle de qualidade do open-iris),
                                "algoritmo" (segmentação/geometria/codificação),
                                "leitura" (imagem ilegível) ou "infra"
    extract_ms  float32 (N,)    tempo da chamada do pipeline (sem ler o arquivo)
    read_ms     float32 (N,)    tempo de leitura/decodificação da imagem
    sharpness, occlusion90, occlusion30, offgaze, pupil_iris_ratio,
    mask_fraction float32 (N,)  metadados de qualidade (NaN se indisponíveis)
    meta        str             JSON com versões, parâmetros e contagens

A extração é multiprocesso (uma thread ONNX por processo), retomável por
"shards" (blocos de imagens gravados em ``<dir de --out>/shards``) e tolerante
a qualquer exceção em uma imagem isolada (a imagem vira uma falha registrada).
Ao final grava também ``failure_report.json`` e ``failures.csv`` ao lado de
``codes.npz``: a taxa de falha do pipeline segmentado é um resultado em si.

Interrupção: SIGINT (Ctrl-C) e SIGTERM (``kill``) encerram o pool de processos trabalhadores
antes de sair (nenhum trabalhador fica órfão); os shards concluídos são mantidos e o mesmo
comando retoma de onde parou. Código de saída 130 (SIGINT) ou 143 (SIGTERM).

Metadados: se ``codes.npz`` já cobre exatamente as imagens do manifesto com a mesma configuração
(impressão digital) e só o ARQUIVO do manifesto mudou (por exemplo, uma coluna acrescentada), nenhuma
imagem é reprocessada: só os metadados de ``codes.npz`` (caminho e SHA-256 do manifesto) são
reescritos, com o valor anterior guardado em ``manifest_sha256_previous``.
"""
from __future__ import annotations

import os

# Uma thread por processo nas bibliotecas numéricas: o paralelismo vem dos processos.
# Precisa ser definido antes de importar numpy/cv2. Vale quando o arquivo roda como script
# e nos processos-filho ("__mp_main__"); importar o módulo (testes, outros scripts) não muda nada.
if __name__ in ("__main__", "__mp_main__"):
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_var, "1")

import argparse
import csv
import hashlib
import json
import logging
import multiprocessing
import platform
import signal
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FutureTimeoutError  # no Python 3.10 não é o TimeoutError embutido
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

LOG = logging.getLogger("openiris_extract")

EYE_SIDES = {"L": "left", "R": "right"}
# CASIA-Iris-Syn não informa o lado do olho; no open-iris o lado só é copiado para os
# metadados de saída (não altera o template), então usa-se um valor fixo.
DEFAULT_EYE_SIDE = "left"
QUALITY_FIELDS = ("sharpness", "occlusion90", "occlusion30", "offgaze", "pupil_iris_ratio", "mask_fraction")
ERROR_MESSAGE_MAX = 300
FORMAT_VERSION = 1

_PIPELINE = None  # pipeline do processo trabalhador (criado em _worker_init)


# ----------------------------------------------------------------------------
# Pipeline do open-iris
# ----------------------------------------------------------------------------

def openiris_info() -> dict:
    """Versões e identificação da configuração padrão do pipeline instalado."""
    import cv2
    import iris
    import onnxruntime as ort
    from iris.pipelines.iris_pipeline import IRISPipeline

    cfg_path = Path(IRISPipeline.DEFAULT_PIPELINE_CFG_PATH)
    return {
        "open_iris": iris.__version__,
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "pipeline_config": cfg_path.name,
        "pipeline_config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
    }


def ensure_segmentation_model() -> Path:
    """Garante que o modelo ONNX de segmentação está no cache local e devolve o caminho.

    O open-iris baixa o modelo do Hugging Face (repositório
    ``Worldcoin/iris-semantic-segmentation``) na primeira criação do pipeline e o
    guarda em ``site-packages/iris/nodes/segmentation/assets``. Aqui o download é
    feito uma única vez no processo principal; os trabalhadores rodam com
    ``HF_HUB_OFFLINE=1`` para não depender de rede durante horas de extração.
    """
    import inspect

    from huggingface_hub import hf_hub_download
    from iris.nodes.segmentation.multilabel_segmentation_interface import (
        MultilabelSemanticSegmentationInterface as Interface,
    )
    from iris.nodes.segmentation.onnx_multilabel_segmentation import ONNXMultilabelSegmentation

    signature = inspect.signature(ONNXMultilabelSegmentation.create_from_hugging_face)
    model_name = signature.parameters["model_name"].default
    kwargs = dict(repo_id=Interface.HUGGING_FACE_REPO_ID, cache_dir=Interface.MODEL_CACHE_DIR, filename=model_name)
    try:
        return Path(hf_hub_download(local_files_only=True, **kwargs))
    except Exception:  # ainda não está no cache: baixa
        LOG.info("baixando o modelo de segmentação %s de %s", model_name, Interface.HUGGING_FACE_REPO_ID)
        return Path(hf_hub_download(**kwargs))


def _limit_onnx_threads(ort_threads: int) -> None:
    """Faz as sessões ONNX criadas a partir daqui usarem ``ort_threads`` threads.

    O open-iris cria a sessão com as opções padrão (todas as CPUs) e não expõe
    esse parâmetro; por isso a classe ``InferenceSession`` é substituída por uma
    subclasse que só fixa o número de threads. ``ort_threads <= 0`` mantém o padrão.
    """
    if ort_threads <= 0:
        return
    import onnxruntime as ort

    base = getattr(ort.InferenceSession, "_irisauth_base", ort.InferenceSession)

    class _LimitedSession(base):  # type: ignore[misc, valid-type]
        _irisauth_base = base

        def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
            options = sess_options or ort.SessionOptions()
            options.intra_op_num_threads = int(ort_threads)
            options.inter_op_num_threads = 1
            super().__init__(path_or_bytes, options, *args, **kwargs)

    ort.InferenceSession = _LimitedSession


def build_pipeline(ort_threads: int = 1, quality_gates: bool = True):
    """Cria o ``IRISPipeline`` com a configuração padrão do pacote instalado.

    Args:
        ort_threads: threads da sessão ONNX (<= 0 mantém o padrão do onnxruntime).
        quality_gates: True mantém os validadores de qualidade do pipeline padrão
            (nitidez, oclusão, razão pupila/íris, olhar desviado, máscara mínima...).
            False desliga exatamente a lista ``disabled_qa`` do ambiente de depuração
            oficial (``IRISPipeline.DEBUGGING_ENVIRONMENT``): análise de sensibilidade.
    """
    import cv2
    import iris
    from iris.callbacks.pipeline_trace import PipelineCallTraceStorage
    from iris.orchestration.environment import Environment
    from iris.orchestration.error_managers import store_error_manager
    from iris.orchestration.output_builders import build_simple_iris_pipeline_orb_output

    if ort_threads > 0:
        cv2.setNumThreads(1 if ort_threads == 1 else int(ort_threads))
    _limit_onnx_threads(ort_threads)

    disabled = [] if quality_gates else list(iris.IRISPipeline.DEBUGGING_ENVIRONMENT.disabled_qa)
    env = Environment(
        pipeline_output_builder=build_simple_iris_pipeline_orb_output,
        error_manager=store_error_manager,
        disabled_qa=disabled,
        call_trace_initialiser=PipelineCallTraceStorage.initialise,
    )
    pipeline = iris.IRISPipeline(env=env)
    if ort_threads > 0:
        options = pipeline.nodes["segmentation"].params.session.get_session_options()
        if options.intra_op_num_threads != ort_threads:
            raise RuntimeError(
                f"não foi possível fixar as threads do onnxruntime: {options.intra_op_num_threads} != {ort_threads}"
            )
    return pipeline


def read_image(path) -> np.ndarray | None:
    """Lê uma imagem em tons de cinza (uint8); devolve None se for ilegível."""
    import cv2

    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def template_to_old_format(template) -> tuple[np.ndarray, np.ndarray]:
    """Converte um ``IrisTemplate`` em dois arrays bool (linhas, colunas, wavelets, 2)."""
    shapes = {code.shape for code in list(template.iris_codes) + list(template.mask_codes)}
    if len(shapes) != 1:
        raise ValueError(f"template com wavelets de formas diferentes: {sorted(shapes)}")
    iris_bits = np.stack(template.iris_codes).transpose(1, 2, 0, 3).astype(bool)
    mask_bits = np.stack(template.mask_codes).transpose(1, 2, 0, 3).astype(bool)
    return iris_bits, mask_bits


def pack_template(template) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Empacota o template em bytes: (iris uint8[B], máscara uint8[B], forma dos bits)."""
    iris_bits, mask_bits = template_to_old_format(template)
    return np.packbits(iris_bits), np.packbits(mask_bits), tuple(int(v) for v in iris_bits.shape)


def unpack_template(iris_packed: np.ndarray, mask_packed: np.ndarray, code_shape, version: str = "v0.1"):
    """Reconstrói um ``IrisTemplate`` do open-iris a partir dos bytes de ``codes.npz``."""
    from iris.io.dataclasses import IrisTemplate

    n_bits = int(np.prod(code_shape))
    shape = tuple(int(v) for v in code_shape)
    iris_bits = np.unpackbits(np.asarray(iris_packed, dtype=np.uint8))[:n_bits].reshape(shape).astype(bool)
    mask_bits = np.unpackbits(np.asarray(mask_packed, dtype=np.uint8))[:n_bits].reshape(shape).astype(bool)
    return IrisTemplate(
        iris_codes=[iris_bits[:, :, i, :] for i in range(shape[2])],
        mask_codes=[mask_bits[:, :, i, :] for i in range(shape[2])],
        iris_code_version=version,
    )


def error_name(error: BaseException) -> str:
    """Nome do motivo da falha: a classe da exceção (qualificada se não for do open-iris, ex.: ``cv2.error``)."""
    cls = type(error)
    if cls.__module__ == "builtins" or cls.__module__.startswith("iris."):
        return cls.__name__
    return f"{cls.__module__}.{cls.__name__}"


def locate_failure(pipeline, error: BaseException) -> tuple[str, str]:
    """Identifica o nó do pipeline em que a exceção nasceu e se veio de um validador.

    Returns:
        (nome do nó, "validador" | "algoritmo").
    """
    node_names = {id(node): name for name, node in pipeline.nodes.items()}
    stage, kind = "", "algoritmo"
    tb = error.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        owner = frame.f_locals.get("self")
        if not stage and owner is not None and id(owner) in node_names:
            stage = node_names[id(owner)]
        if "/nodes/validators/" in frame.f_code.co_filename.replace("\\", "/"):
            kind = "validador"
        tb = tb.tb_next
    return stage or "desconhecido", kind


def _metadata_number(metadata: dict, key: str, sub: str | None = None) -> float:
    value = metadata.get(key) if metadata else None
    if sub is not None and isinstance(value, dict):
        value = value.get(sub)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def empty_record(image_id: str) -> dict:
    """Registro de uma imagem sem template (preenchido por quem o chama)."""
    record = {
        "image_id": image_id, "ok": False, "iris": None, "mask": None, "shape": None,
        "error": "", "error_type": "", "error_stage": "", "error_kind": "",
        "extract_ms": float("nan"), "read_ms": float("nan"), "version": "",
    }
    record.update({name: float("nan") for name in QUALITY_FIELDS})
    return record


def extract_template(pipeline, image: np.ndarray, image_id: str, eye: str) -> tuple[dict, object]:
    """Roda o pipeline em uma imagem já decodificada.

    Returns:
        (registro, template): ``template`` é o ``IrisTemplate`` ou None se falhou.
        ``registro["extract_ms"]`` cobre apenas a chamada do pipeline.
    """
    import iris

    record = empty_record(image_id)
    side = EYE_SIDES.get(str(eye).upper(), DEFAULT_EYE_SIDE)
    start = time.perf_counter()
    try:
        output = pipeline(iris.IRImage(img_data=image, image_id=image_id, eye_side=side))
        record["extract_ms"] = (time.perf_counter() - start) * 1000.0
    except Exception as exc:  # o gerenciador de erros do pipeline deveria capturar tudo
        record["extract_ms"] = (time.perf_counter() - start) * 1000.0
        stage, kind = locate_failure(pipeline, exc)
        record.update(error_type=error_name(exc), error_stage=stage, error_kind=kind,
                      error=f"{error_name(exc)}: {exc}"[:ERROR_MESSAGE_MAX])
        return record, None

    metadata = output.get("metadata") or {}
    record["sharpness"] = _metadata_number(metadata, "sharpness_score")
    record["occlusion90"] = _metadata_number(metadata, "occlusion90")
    record["occlusion30"] = _metadata_number(metadata, "occlusion30")
    record["offgaze"] = _metadata_number(metadata, "offgaze_score")
    record["pupil_iris_ratio"] = _metadata_number(metadata, "pupil_to_iris_property", "pupil_to_iris_diameter_ratio")

    template = output.get("iris_template")
    if output.get("error") is not None or template is None:
        info = output.get("error") or {}
        error = pipeline.call_trace.get_error()
        if isinstance(error, BaseException):
            stage, kind = locate_failure(pipeline, error)
            error_type = error_name(error)
        else:
            stage, kind = "desconhecido", "algoritmo"
            error_type = info.get("error_type") or "TemplateAusente"
        message = info.get("message") or "o pipeline terminou sem erro e sem template"
        record.update(error_type=error_type, error_stage=stage, error_kind=kind,
                      error=f"{error_type}: {message}"[:ERROR_MESSAGE_MAX])
        return record, None

    try:
        iris_packed, mask_packed, shape = pack_template(template)
    except Exception as exc:
        record.update(error_type=type(exc).__name__, error_stage="empacotamento", error_kind="algoritmo",
                      error=f"{type(exc).__name__}: {exc}"[:ERROR_MESSAGE_MAX])
        return record, None
    record.update(ok=True, iris=iris_packed, mask=mask_packed, shape=shape,
                  version=str(template.iris_code_version),
                  mask_fraction=float(np.mean([m.mean() for m in template.mask_codes])))
    return record, template


# ----------------------------------------------------------------------------
# Processos trabalhadores
# ----------------------------------------------------------------------------

def _worker_init(ort_threads: int, quality_gates: bool) -> None:
    global _PIPELINE
    os.environ["HF_HUB_OFFLINE"] = "1"  # o modelo já foi baixado pelo processo principal
    _PIPELINE = build_pipeline(ort_threads=ort_threads, quality_gates=quality_gates)


def _process_task(task: tuple[str, str, str]) -> dict:
    """Processa uma imagem no trabalhador; nunca propaga exceção."""
    image_id, path, eye = task
    record = empty_record(image_id)
    try:
        start = time.perf_counter()
        image = read_image(path)
        record["read_ms"] = (time.perf_counter() - start) * 1000.0
        if image is None:
            record.update(error_type="ImageReadError", error_stage="leitura", error_kind="leitura",
                          error=f"ImageReadError: não foi possível ler {path}"[:ERROR_MESSAGE_MAX])
            return record
        read_ms = record["read_ms"]
        record, _ = extract_template(_PIPELINE, image, image_id, eye)
        record["read_ms"] = read_ms
        return record
    except Exception as exc:
        record.update(ok=False, iris=None, mask=None, error_type=type(exc).__name__, error_stage="trabalhador",
                      error_kind="infra", error=f"{type(exc).__name__}: {exc}"[:ERROR_MESSAGE_MAX])
        return record


def _crash_record(image_id: str, reason: str) -> dict:
    record = empty_record(image_id)
    record.update(error_type=reason, error_stage="trabalhador", error_kind="infra",
                  error=f"{reason}: o processo trabalhador terminou ou travou nesta imagem")
    return record


class WorkerPool:
    """Pool de processos que sobrevive à morte de um trabalhador (ex.: falha nativa)."""

    MAX_CONSECUTIVE_CRASHES = 5

    def __init__(self, workers: int, ort_threads: int, quality_gates: bool, timeout: float):
        self.workers = workers
        self.init_args = (ort_threads, quality_gates)
        self.timeout = timeout
        self.executor: ProcessPoolExecutor | None = None

    def _start(self, workers: int | None = None) -> ProcessPoolExecutor:
        self.close(kill=True)
        self.executor = ProcessPoolExecutor(
            max_workers=workers or self.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
            initargs=self.init_args,
        )
        return self.executor

    def close(self, kill: bool = False) -> None:
        """Encerra o pool; com ``kill``, mata os trabalhadores na hora e espera que saiam (sem órfãos)."""
        if self.executor is None:
            return
        processes = list((getattr(self.executor, "_processes", None) or {}).values()) if kill else []
        self.executor.shutdown(wait=not kill, cancel_futures=True)
        for process in processes:
            if process.is_alive():
                process.kill()
        for process in processes:
            process.join(timeout=10.0)
        self.executor = None

    def map(self, tasks: list[tuple[str, str, str]], on_result=None) -> list[dict]:
        """Processa as tarefas e devolve os registros na mesma ordem.

        ``on_result(registro)`` é chamado a cada imagem concluída (para o log de progresso).
        """
        results: list[dict | None] = [None] * len(tasks)
        executor = self.executor or self._start()
        try:
            futures = {executor.submit(_process_task, task): i for i, task in enumerate(tasks)}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                if on_result is not None:
                    on_result(results[futures[future]])
        except BrokenProcessPool:
            pending = [i for i, r in enumerate(results) if r is None]
            LOG.warning("um processo trabalhador morreu; reprocessando %d imagens uma a uma", len(pending))
            self._isolate(tasks, results, pending)
            self._start()
        return results  # type: ignore[return-value]

    def _isolate(self, tasks, results, pending) -> None:
        """Reprocessa uma imagem por vez para descobrir qual derruba o trabalhador."""
        executor = self._start(workers=1)
        consecutive = 0
        for i in pending:
            try:
                results[i] = executor.submit(_process_task, tasks[i]).result(timeout=self.timeout)
                consecutive = 0
                continue
            except BrokenProcessPool:
                reason = "WorkerCrash"
                LOG.warning("imagem %s derruba o processo trabalhador; registrada como falha", tasks[i][0])
            except FutureTimeoutError:
                reason = "WorkerTimeout"
                LOG.warning("imagem %s excedeu %.0f s; registrada como falha", tasks[i][0], self.timeout)
            consecutive += 1
            if consecutive >= self.MAX_CONSECUTIVE_CRASHES:
                # Várias quedas seguidas indicam problema de ambiente, não de imagem:
                # melhor parar do que registrar milhares de falhas falsas.
                self.close(kill=True)
                raise RuntimeError(
                    f"{consecutive} imagens seguidas derrubaram o processo trabalhador; a extração foi abortada "
                    "sem gravar este shard (verifique o ambiente .venv-openiris e a memória disponível)"
                )
            results[i] = _crash_record(tasks[i][0], reason)
            executor = self._start(workers=1)


# ----------------------------------------------------------------------------
# Manifesto, shards e arquivo final
# ----------------------------------------------------------------------------

def read_manifest(path: Path, limit: int | None = None) -> list[dict]:
    """Lê image_id, rel_path e eye do manifesto (na ordem do arquivo).

    ``limit`` mantém apenas as N primeiras linhas (classes inteiras, na ordem do
    manifesto), o que preserva pares genuínos em execuções-piloto.
    """
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {"image_id", "rel_path", "eye"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: colunas ausentes no manifesto: {sorted(missing)}")
        rows = [{"image_id": r["image_id"], "rel_path": r["rel_path"], "eye": r["eye"],
                 "dataset": r.get("dataset", "")} for r in reader]
    if not rows:
        raise ValueError(f"{path}: manifesto vazio")
    ids = [r["image_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: image_id repetido no manifesto")
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit deve ser positivo")
        rows = rows[:limit]
    return rows


def ids_digest(ids) -> str:
    h = hashlib.sha256()
    for image_id in ids:
        h.update(str(image_id).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def settings_fingerprint(info: dict, quality_gates: bool) -> str:
    """Identifica o que torna dois resultados comparáveis (versão, config e validadores)."""
    payload = {
        "format": FORMAT_VERSION,
        "open_iris": info["open_iris"],
        "onnxruntime": info["onnxruntime"],
        "pipeline_config_sha256": info["pipeline_config_sha256"],
        "quality_gates": bool(quality_gates),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def records_to_arrays(records: list[dict]) -> dict:
    """Converte uma lista de registros nos arrays do formato ``codes.npz``."""
    n = len(records)
    shapes = {tuple(r["shape"]) for r in records if r["ok"]}
    if len(shapes) > 1:
        raise RuntimeError(f"templates com formas diferentes no mesmo conjunto: {sorted(shapes)}")
    shape = shapes.pop() if shapes else (0, 0, 0, 0)
    n_bytes = (int(np.prod(shape)) + 7) // 8
    iris_codes = np.zeros((n, n_bytes), dtype=np.uint8)
    mask_codes = np.zeros((n, n_bytes), dtype=np.uint8)
    for i, record in enumerate(records):
        if record["ok"]:
            iris_codes[i] = record["iris"]
            mask_codes[i] = record["mask"]
    versions = sorted({r["version"] for r in records if r["ok"]})
    arrays = {
        "image_ids": np.asarray([r["image_id"] for r in records], dtype=np.str_),
        "ok": np.asarray([bool(r["ok"]) for r in records], dtype=bool),
        "iris_codes": iris_codes,
        "mask_codes": mask_codes,
        "code_shape": np.asarray(shape, dtype=np.int32),
        "error": np.asarray([r["error"] for r in records], dtype=np.str_),
        "error_type": np.asarray([r["error_type"] for r in records], dtype=np.str_),
        "error_stage": np.asarray([r["error_stage"] for r in records], dtype=np.str_),
        "error_kind": np.asarray([r["error_kind"] for r in records], dtype=np.str_),
        "extract_ms": np.asarray([r["extract_ms"] for r in records], dtype=np.float32),
        "read_ms": np.asarray([r["read_ms"] for r in records], dtype=np.float32),
        "iris_code_version": np.asarray(",".join(versions)),
    }
    for name in QUALITY_FIELDS:
        arrays[name] = np.asarray([r[name] for r in records], dtype=np.float32)
    return arrays


def save_npz(path: Path, arrays: dict) -> None:
    """Grava um NPZ compactado de forma atômica (arquivo temporário + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def shard_path(shard_dir: Path, start: int, end: int) -> Path:
    return shard_dir / f"shard_{start:06d}_{end:06d}.npz"


def shard_is_valid(path: Path, expected_ids: list[str], fingerprint: str) -> bool:
    """Um shard é reaproveitado se cobre exatamente as mesmas imagens e a mesma configuração."""
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["fingerprint"]) != fingerprint:
                return False
            return [str(v) for v in data["image_ids"]] == list(expected_ids)
    except Exception:
        return False


def concatenate_shards(paths: list[Path]) -> dict:
    """Junta os shards (na ordem) nos arrays finais."""
    parts = [load_npz(p) for p in paths]
    shapes = {tuple(int(v) for v in part["code_shape"]) for part in parts if part["ok"].any()}
    if len(shapes) > 1:
        raise RuntimeError(f"shards com formas de código diferentes: {sorted(shapes)}")
    shape = shapes.pop() if shapes else (0, 0, 0, 0)
    n_bytes = (int(np.prod(shape)) + 7) // 8
    out: dict = {}
    for key in ("image_ids", "ok", "error", "error_type", "error_stage", "error_kind", "extract_ms", "read_ms",
                *QUALITY_FIELDS):
        out[key] = np.concatenate([part[key] for part in parts])
    for key in ("iris_codes", "mask_codes"):
        blocks = []
        for part in parts:
            block = part[key]
            if block.shape[1] != n_bytes:  # shard sem nenhum template: completa com zeros
                block = np.zeros((block.shape[0], n_bytes), dtype=np.uint8)
            blocks.append(block)
        out[key] = np.concatenate(blocks)
    out["code_shape"] = np.asarray(shape, dtype=np.int32)
    versions = sorted({v for part in parts for v in str(part["iris_code_version"]).split(",") if v})
    out["iris_code_version"] = np.asarray(",".join(versions))
    return out


# ----------------------------------------------------------------------------
# Relatório de falhas
# ----------------------------------------------------------------------------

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


def failure_report(arrays: dict, dataset: str = "") -> dict:
    """Contagem e taxa de falhas por motivo, por estágio e por tipo (validador x algoritmo)."""
    ok = np.asarray(arrays["ok"], dtype=bool)
    n = int(ok.size)
    failed = ~ok

    def table(values) -> list[dict]:
        counts = Counter(str(v) for v in np.asarray(values)[failed])
        return [{"name": name, "count": count, "rate": count / n} for name, count in counts.most_common()]

    reasons = Counter(
        (str(k), str(s), str(t))
        for k, s, t in zip(arrays["error_kind"][failed], arrays["error_stage"][failed], arrays["error_type"][failed])
    )
    return {
        "dataset": dataset,
        "n_images": n,
        "n_ok": int(ok.sum()),
        "n_failed": int(failed.sum()),
        "failure_rate": float(failed.mean()) if n else float("nan"),
        "by_error_type": table(arrays["error_type"]),
        "by_stage": table(arrays["error_stage"]),
        "by_kind": table(arrays["error_kind"]),
        "by_reason": [
            {"kind": kind, "stage": stage, "error_type": error_type, "count": count, "rate": count / n}
            for (kind, stage, error_type), count in reasons.most_common()
        ],
        "extract_ms_all": _describe(arrays["extract_ms"]),
        "extract_ms_ok": _describe(np.asarray(arrays["extract_ms"])[ok]),
        "read_ms": _describe(arrays["read_ms"]),
    }


def write_failures_csv(path: Path, arrays: dict) -> None:
    """Lista das imagens sem template, com o motivo."""
    failed = ~np.asarray(arrays["ok"], dtype=bool)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_id", "error_kind", "error_stage", "error_type", "error"])
        for i in np.flatnonzero(failed):
            writer.writerow([arrays["image_ids"][i], arrays["error_kind"][i], arrays["error_stage"][i],
                             arrays["error_type"][i], arrays["error"][i]])


def format_report(report: dict) -> str:
    """Resumo legível do relatório de falhas."""
    lines = [
        f"conjunto: {report['dataset'] or '(sem nome)'}",
        f"imagens: {report['n_images']}  com template: {report['n_ok']}  "
        f"falhas: {report['n_failed']} ({100 * report['failure_rate']:.2f}%)",
    ]
    for row in report["by_reason"]:
        lines.append(f"  {row['count']:7d}  {100 * row['rate']:6.2f}%  [{row['kind']}] {row['stage']}: {row['error_type']}")
    timing = report["extract_ms_all"]
    if timing.get("n"):
        lines.append(f"tempo de extração por imagem (ms): média {timing['mean']:.1f}  mediana {timing['median']:.1f}  "
                     f"p95 {timing['p95']:.1f}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------------

def run(args: argparse.Namespace) -> int:
    out_path = Path(args.out).resolve()
    out_dir = out_path.parent
    shard_dir = out_dir / "shards"
    raw_root = Path(args.raw_root).resolve()
    quality_gates = not args.disable_quality_gates

    rows = read_manifest(Path(args.manifest), args.limit)
    ids = [r["image_id"] for r in rows]
    dataset = args.dataset or (rows[0]["dataset"] if rows else "")
    info = openiris_info()
    if args.expect_version and info["open_iris"] != args.expect_version:
        raise RuntimeError(
            f"open-iris instalado é {info['open_iris']}, mas a configuração exige {args.expect_version}"
        )
    fingerprint = settings_fingerprint(info, quality_gates)

    if out_path.is_file() and not args.force:
        with np.load(out_path, allow_pickle=False) as data:
            old_ids = [str(v) for v in data["image_ids"]]
            old_meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        if old_ids == ids and old_meta.get("fingerprint") == fingerprint:
            manifest = Path(args.manifest).resolve()
            manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            if old_meta.get("manifest_sha256") != manifest_sha or old_meta.get("limit") != args.limit:
                refresh_metadata(out_path, manifest, manifest_sha, args.limit, ids,
                                 Path(args.report).resolve() if args.report else out_dir / "failure_report.json")
                return 0
            LOG.info("%s já existe com as mesmas %d imagens e a mesma configuração; nada a fazer "
                     "(use --force para refazer)", out_path, len(ids))
            return 0
        if len(old_ids) > len(ids):
            raise RuntimeError(
                f"{out_path} já contém {len(old_ids)} imagens e esta execução cobriria apenas {len(ids)}; "
                "use outro --out ou --force para substituir"
            )
        LOG.info("%s existe, mas com outras imagens ou outra configuração; será regravado", out_path)

    if args.force and shard_dir.is_dir():
        for old in shard_dir.glob("shard_*.npz"):
            old.unlink()
    shard_dir.mkdir(parents=True, exist_ok=True)

    bounds = [(s, min(s + args.shard_size, len(rows))) for s in range(0, len(rows), args.shard_size)]
    todo = [(s, e) for s, e in bounds if not shard_is_valid(shard_path(shard_dir, s, e), ids[s:e], fingerprint)]
    n_reused = sum(e - s for s, e in bounds) - sum(e - s for s, e in todo)
    workers = max(1, min(args.workers, len(rows)))
    LOG.info("open-iris %s | %d imagens | %d shards (%d a processar, %d imagens reaproveitadas) | %d processos x %d "
             "thread(s) ONNX | validadores de qualidade: %s",
             info["open_iris"], len(rows), len(bounds), len(todo), n_reused, workers, args.ort_threads,
             "ligados" if quality_gates else "DESLIGADOS")

    # O modelo de segmentação é identificado nos metadados mesmo quando todos os shards são reaproveitados.
    model_path = ensure_segmentation_model()
    info["segmentation_model"] = model_path.name
    info["segmentation_model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()

    wall_start = time.perf_counter()
    n_done = 0
    if todo:
        # Cria o pipeline uma vez aqui: se o ambiente estiver quebrado, o erro aparece
        # já, com mensagem clara, e não como "falha" de milhares de imagens.
        build_pipeline(ort_threads=args.ort_threads, quality_gates=quality_gates)
        total = sum(e - s for s, e in todo)
        progress = {"done": 0, "failed": 0, "last_log": time.perf_counter()}

        def on_result(record: dict) -> None:
            progress["done"] += 1
            progress["failed"] += not record["ok"]
            now = time.perf_counter()
            if now - progress["last_log"] >= args.progress_seconds or progress["done"] == total:
                progress["last_log"] = now
                rate = progress["done"] / (now - wall_start)
                LOG.info("%d/%d imagens (%.1f%%) | %.2f img/s | falhas até aqui: %d (%.1f%%) | restam ~%.0f min",
                         progress["done"], total, 100 * progress["done"] / total, rate, progress["failed"],
                         100 * progress["failed"] / progress["done"], (total - progress["done"]) / rate / 60)

        pool = WorkerPool(workers, args.ort_threads, quality_gates, args.timeout)
        try:
            for start, end in todo:
                tasks = [(r["image_id"], str(raw_root / r["rel_path"]), r["eye"]) for r in rows[start:end]]
                records = pool.map(tasks, on_result)
                arrays = records_to_arrays(records)
                arrays["fingerprint"] = np.asarray(fingerprint)
                save_npz(shard_path(shard_dir, start, end), arrays)
                n_done += len(records)
        except KeyboardInterrupt as exc:  # Ctrl-C ou SIGTERM (Terminated): o pool é encerrado antes de sair
            LOG.warning("interrompido; os shards concluídos ficam em %s (rode de novo para retomar)", shard_dir)
            pool.close(kill=True)
            return 143 if isinstance(exc, Terminated) else 130
        finally:
            pool.close(kill=True)
    wall = time.perf_counter() - wall_start

    arrays = concatenate_shards([shard_path(shard_dir, s, e) for s, e in bounds])
    if [str(v) for v in arrays["image_ids"]] != ids:
        raise RuntimeError("os shards não reproduzem a ordem do manifesto; rode novamente com --force")
    report = failure_report(arrays, dataset)
    meta = {
        "format_version": FORMAT_VERSION,
        "fingerprint": fingerprint,
        "dataset": dataset,
        "manifest": str(Path(args.manifest).resolve()),
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "image_ids_sha256": ids_digest(ids),
        "limit": args.limit,
        "quality_gates": quality_gates,
        "workers": workers,
        "ort_threads": args.ort_threads,
        "shard_size": args.shard_size,
        "versions": info,
        "n_images": report["n_images"],
        "n_ok": report["n_ok"],
        "n_failed": report["n_failed"],
        "failure_rate": report["failure_rate"],
        "wall_seconds_this_run": wall,
        "images_processed_this_run": n_done,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    arrays["meta"] = np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True))
    save_npz(out_path, arrays)

    report["meta"] = meta
    report_path = Path(args.report).resolve() if args.report else out_dir / "failure_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_failures_csv(out_dir / "failures.csv", arrays)

    LOG.info("gravado %s\n%s", out_path, format_report(report))
    if n_done:
        LOG.info("nesta execução: %d imagens em %.1f s (%.2f img/s com %d processos)", n_done, wall, n_done / wall,
                 workers)
    return 0


def refresh_metadata(out_path: Path, manifest: Path, manifest_sha: str, limit, ids: list[str],
                     report_path: Path | None = None) -> dict:
    """Reescreve SÓ os metadados de ``codes.npz`` (mesmas imagens, mesma configuração, outro arquivo de manifesto).

    Os arrays (templates, falhas, tempos) são mantidos byte a byte; ``manifest``, ``manifest_sha256``,
    ``limit`` e ``image_ids_sha256`` passam a descrever o manifesto atual, e o valor anterior fica em
    ``manifest_sha256_previous``. O ``failure_report.json`` ao lado, se existir, recebe os mesmos metadados.
    """
    arrays = load_npz(out_path)
    meta = json.loads(str(arrays["meta"])) if "meta" in arrays else {}
    previous = meta.get("manifest_sha256")
    meta.update(
        manifest=str(manifest),
        manifest_sha256=manifest_sha,
        manifest_sha256_previous=previous,
        limit=limit,
        image_ids_sha256=ids_digest(ids),
        metadata_refreshed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    arrays["meta"] = np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True))
    save_npz(out_path, arrays)
    if report_path is not None and Path(report_path).is_file():
        try:
            report = json.loads(Path(report_path).read_text(encoding="utf-8"))
            report["meta"] = meta
            Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, ValueError):
            LOG.warning("não foi possível atualizar os metadados de %s", report_path)
    LOG.info("%s: mesmas %d imagens e mesma configuração, mas outro arquivo de manifesto (sha256 %s -> %s): só os "
             "metadados foram reescritos, nenhuma imagem foi reprocessada", out_path, len(ids),
             str(previous)[:12], manifest_sha[:12])
    return meta


class Terminated(KeyboardInterrupt):
    """SIGTERM recebido: tratado como uma interrupção (mesmo caminho de limpeza do Ctrl-C)."""


def install_termination_handler() -> None:
    """Faz SIGTERM levantar :class:`Terminated` na thread principal (o pool é encerrado no ``except``).

    Sem isso um ``kill`` mata só o processo principal e os trabalhadores do pool ficam órfãos.
    """
    def handler(signum, _frame):
        raise Terminated(f"sinal {signal.Signals(signum).name}")

    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:  # fora da thread principal
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extrai iris codes com o open-iris para todas as imagens de um manifesto (sistema B do E1).",
    )
    parser.add_argument("--manifest", required=True, type=Path, help="manifesto CSV do subconjunto")
    parser.add_argument("--raw-root", required=True, type=Path, help="raiz dos dados brutos (prefixo de rel_path)")
    parser.add_argument("--out", required=True, type=Path, help="arquivo codes.npz de saída")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="número de processos (padrão: número de CPUs)")
    parser.add_argument("--ort-threads", type=int, default=1,
                        help="threads ONNX por processo (padrão 1; <= 0 usa o padrão do onnxruntime)")
    parser.add_argument("--limit", type=int, default=None,
                        help="processa apenas as N primeiras imagens do manifesto (piloto/fumaça)")
    parser.add_argument("--shard-size", type=int, default=200, help="imagens por shard (unidade de retomada)")
    parser.add_argument("--progress-seconds", type=float, default=30.0, help="intervalo do log de progresso")
    parser.add_argument("--resume", action="store_true",
                        help="retoma a partir dos shards existentes (é o comportamento padrão)")
    parser.add_argument("--force", action="store_true", help="descarta shards e saída existentes e refaz tudo")
    parser.add_argument("--disable-quality-gates", action="store_true",
                        help="desliga os validadores de qualidade do open-iris (análise de sensibilidade)")
    parser.add_argument("--dataset", default="", help="nome do subconjunto (só para o relatório)")
    parser.add_argument("--report", type=Path, default=None,
                        help="arquivo JSON do relatório de falhas (padrão: failure_report.json ao lado de --out)")
    parser.add_argument("--expect-version", default="", help="falha se a versão do open-iris for diferente desta")
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="segundos por imagem ao reprocessar isoladamente após a morte de um trabalhador")
    parser.add_argument("--log", type=Path, default=None, help="arquivo de log adicional")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.resume and args.force:
        print("ERRO: use --resume ou --force, não os dois", file=sys.stderr)
        return 2
    if args.shard_size <= 0 or args.workers <= 0:
        print("ERRO: --shard-size e --workers devem ser positivos", file=sys.stderr)
        return 2
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log is not None:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers)
    install_termination_handler()
    try:
        return run(args)
    except Terminated:
        LOG.warning("SIGTERM recebido; extração interrompida (rode de novo para retomar)")
        return 143
    except KeyboardInterrupt:
        LOG.warning("interrompido; rode de novo para retomar")
        return 130
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        if os.environ.get("IRISAUTH_DEBUG"):
            raise
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
