"""Pré-processamento das imagens: porta fiel do notebook da prova de conceito.

Passos (docs/referencias/Iris_recognition_poc.ipynb, funções
``resize_keep_aspect_ration`` e ``preprocess_image``):
    1. leitura em tons de cinza (``cv2.IMREAD_GRAYSCALE``);
    2. redimensionamento preservando a proporção (``cv2.resize``, interpolação
       bilinear padrão), com o novo lado truncado por ``int()``;
    3. preenchimento centralizado com ``pad_value`` (255) até ``height x width``;
    4. escala para [0, 1] (divisão por 255).

O tamanho vem de ``cfg.preprocess`` (150x150 como no notebook). O cache guarda as
imagens já redimensionadas em uint8 (passos 1 a 3); a divisão por 255 é feita na
hora de alimentar o modelo (``to_model_input``), para que o cache ocupe 1 byte
por pixel.

Uso:
    python -m irisauth.data.preprocess --config configs/full.yaml [--datasets thousand] [--force] [--verify]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data import layout

log = logging.getLogger(__name__)


def read_gray(path: str | os.PathLike) -> np.ndarray:
    """Lê uma imagem em tons de cinza (uint8, HxW), como ``cv2.imread(..., IMREAD_GRAYSCALE)``."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        # cv2.imread falha com alguns caminhos não ASCII; tenta via buffer.
        try:
            buffer = np.fromfile(str(path), dtype=np.uint8)
        except OSError as exc:
            raise FileNotFoundError(f"não foi possível ler a imagem: {path}") from exc
        img = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE) if buffer.size else None
    if img is None:
        raise ValueError(f"imagem ilegível ou formato não suportado: {path}")
    return img


def to_gray(image: np.ndarray, rgb: bool = False) -> np.ndarray:
    """Converte um array para tons de cinza uint8 (HxW).

    Arrays HxW passam direto; HxWx3/HxWx4 são convertidos (BGR por padrão, como no
    OpenCV; use ``rgb=True`` para arrays vindos do PIL/Streamlit). Valores float
    em [0, 1] são reescalados para [0, 255].
    """
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.size and float(arr.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    arr = np.ascontiguousarray(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY if rgb else cv2.COLOR_BGR2GRAY)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY if rgb else cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"formato de imagem não suportado: shape={arr.shape}")


def resize_keep_aspect(
    img: np.ndarray, target_height: int = 150, target_width: int = 150, pad_value: int = 255
) -> np.ndarray:
    """Redimensiona preservando a proporção e centraliza com preenchimento.

    Porta literal de ``resize_keep_aspect_ration`` do notebook. Entrada e saída
    em uint8; a saída tem shape ``(target_height, target_width)``.
    """
    aspect_ratio = img.shape[1] / img.shape[0]
    if aspect_ratio > target_width / target_height:
        new_width = target_width
        new_height = int(target_width / aspect_ratio)
    else:
        new_height = target_height
        new_width = int(target_height * aspect_ratio)
    new_width = max(1, new_width)
    new_height = max(1, new_height)

    resized = cv2.resize(img, (new_width, new_height))

    out = np.full((target_height, target_width), pad_value, dtype=np.uint8)
    x_offset = (target_width - new_width) // 2
    y_offset = (target_height - new_height) // 2
    out[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized
    return out


def preprocess_uint8(
    source, height: int = 150, width: int = 150, pad_value: int = 255, rgb: bool = False
) -> np.ndarray:
    """Passos 1 a 3 para uma imagem (caminho ou array): devolve uint8 ``(height, width)``."""
    if isinstance(source, (str, os.PathLike)):
        gray = read_gray(source)
    else:
        gray = to_gray(source, rgb=rgb)
    return resize_keep_aspect(gray, height, width, pad_value)


def preprocess_image(
    source, height: int = 150, width: int = 150, pad_value: int = 255, rgb: bool = False
) -> np.ndarray:
    """Pré-processa uma imagem (caminho ou array) para a entrada da CNN.

    Returns:
        float32 com shape ``(height, width, 1)`` e valores em [0, 1].
    """
    return to_model_input(preprocess_uint8(source, height, width, pad_value, rgb=rgb))


def preprocess_from_config(cfg, source, rgb: bool = False) -> np.ndarray:
    """``preprocess_image`` com o tamanho e o preenchimento de ``cfg.preprocess``."""
    pre = cfg.preprocess
    return preprocess_image(source, pre.height, pre.width, pre.pad_value, rgb=rgb)


def to_model_input(images_uint8: np.ndarray) -> np.ndarray:
    """Passo 4: uint8 ``(..., H, W)`` -> float32 ``(..., H, W, 1)`` em [0, 1]."""
    return (np.asarray(images_uint8, dtype=np.float32) / np.float32(255.0))[..., None]


# ----------------------------------------------------------------------------
# Cache por subconjunto
# ----------------------------------------------------------------------------

# Linhas conferidas a cada carga do cache (refeitas a partir dos arquivos brutos e comparadas).
CANARY_ROWS = 16
CACHE_FORMAT = 2   # 2: metadados com npy_sha256, opencv_version e canary_rows; gravação atômica


def cache_paths(cfg, dataset: str) -> tuple[Path, Path]:
    """Caminhos do cache: (matriz .npy uint8, metadados .json com a ordem dos image_id)."""
    pre = cfg.preprocess
    stem = f"{dataset}_{int(pre.height)}x{int(pre.width)}_pad{int(pre.pad_value)}"
    base = layout.cache_dir(cfg)
    return base / f"{stem}.npy", base / f"{stem}.json"


def read_cache_meta(cfg, dataset: str) -> dict:
    """Metadados do cache (``.json``): inclui ``npy_sha256``, ``opencv_version`` e ``manifest_sha256``."""
    _, meta_path = cache_paths(cfg, dataset)
    if not meta_path.is_file():
        raise FileNotFoundError(f"metadados do cache não encontrados: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _cache_problem(cfg, dataset: str, n_images: int) -> str | None:
    """Motivo pelo qual o cache não serve para o manifesto atual (``None`` se serve).

    Só entram aqui as razões que justificam REFAZER o cache: arquivo ausente, metadados ilegíveis
    ou de formato antigo, manifesto diferente. Versão do OpenCV e conteúdo divergente NÃO: nesses
    casos ``load_cache`` falha em vez de refazer (ver ``check_cache``).
    """
    npy, meta_path = cache_paths(cfg, dataset)
    if not npy.is_file():
        return f"arquivo ausente ({npy.name})"
    if not meta_path.is_file():
        return f"metadados ausentes ({meta_path.name})"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "metadados ilegíveis"
    if not isinstance(meta, dict) or "npy_sha256" not in meta or "opencv_version" not in meta:
        return "metadados de formato antigo (sem npy_sha256/opencv_version)"
    if meta.get("n_images") != n_images:
        return f"número de imagens diferente ({meta.get('n_images')} no cache, {n_images} no manifesto)"
    if meta.get("manifest_sha256") != layout.file_sha256(layout.manifest_path(cfg, dataset)):
        return "o manifesto mudou depois de o cache ser gerado"
    return None


def _cache_is_valid(cfg, dataset: str, n_images: int) -> bool:
    return _cache_problem(cfg, dataset, n_images) is None


def _fsync(path: Path) -> None:
    """Descarrega o arquivo para o disco (melhor esforço)."""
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


def _write_json_atomic(path: Path, payload: dict) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.stem + ".", suffix=".tmp.json")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)  # mkstemp cria com 0600
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def canary_rows(n_images: int, count: int = CANARY_ROWS) -> list[int]:
    """Linhas do cache conferidas a cada carga: ``count`` posições espalhadas de 0 a ``n_images - 1``."""
    if n_images <= 0:
        return []
    return sorted({int(i) for i in np.linspace(0, n_images - 1, num=min(count, n_images)).round()})


def build_cache(cfg, dataset: str, force: bool = False, workers: int | None = None) -> Path:
    """Pré-processa todas as imagens de um subconjunto e grava o cache uint8.

    Arquivos: ``<artifacts>/cache/<dataset>_<H>x<W>_pad<P>.npy`` com shape
    ``(N, H, W)`` e o ``.json`` correspondente com ``image_ids`` na mesma ordem
    do manifesto (ordenado por ``image_id``), o SHA-256 do ``.npy`` (``npy_sha256``) e a versão
    do OpenCV usada (``opencv_version``). O cache é refeito se o manifesto mudar.

    A gravação é atômica: a matriz é escrita em um temporário de NOME ÚNICO na mesma pasta (dois
    processos que refaçam o cache ao mesmo tempo não escrevem no mesmo arquivo), descarregada para
    o disco e só então renomeada; o ``.json`` segue o mesmo caminho. Em caso de falha o temporário
    é apagado e o cache anterior fica intacto.
    """
    manifest = layout.load_manifest(cfg, dataset)
    npy, meta_path = cache_paths(cfg, dataset)
    if not force and _cache_is_valid(cfg, dataset, len(manifest)):
        log.info("cache de %s já existe e confere (%s)", dataset, npy)
        return npy

    pre = cfg.preprocess
    height, width, pad_value = int(pre.height), int(pre.width), int(pre.pad_value)
    if workers is None:
        workers = int(cfg.runtime.get("num_workers", 8))
    npy.parent.mkdir(parents=True, exist_ok=True)
    paths = [layout.image_path(cfg, rel) for rel in manifest["rel_path"]]
    manifest_sha256 = layout.file_sha256(layout.manifest_path(cfg, dataset))

    fd, tmp_name = tempfile.mkstemp(dir=str(npy.parent), prefix=npy.stem + ".", suffix=".tmp.npy")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(manifest), height, width))

        def work(i: int) -> None:
            out[i] = preprocess_uint8(paths[i], height, width, pad_value)

        log.info("pré-processando %d imagens de %s para %dx%d ...", len(paths), dataset, height, width)
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            for _ in pool.map(work, range(len(paths))):
                done += 1
                if done % 2000 == 0:
                    log.info("  %s: %d/%d", dataset, done, len(paths))
        out.flush()
        del out
        _fsync(tmp)
        npy_sha256 = layout.file_sha256(tmp)
        os.chmod(tmp, 0o644)  # mkstemp cria com 0600
        os.replace(tmp, npy)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    meta = {
        "format": CACHE_FORMAT,
        "dataset": dataset,
        "n_images": int(len(manifest)),
        "height": height,
        "width": width,
        "pad_value": pad_value,
        "dtype": "uint8",
        "manifest_sha256": manifest_sha256,
        "npy_sha256": npy_sha256,
        "opencv_version": cv2.__version__,
        "canary_rows": canary_rows(len(manifest)),
        "image_ids": manifest["image_id"].tolist(),
    }
    _write_json_atomic(meta_path, meta)
    log.info("cache de %s gravado em %s (sha256 %s, OpenCV %s)", dataset, npy, npy_sha256, cv2.__version__)
    return npy


def check_cache(cfg, dataset: str, images: np.ndarray, meta: dict, manifest=None, full: bool = False) -> None:
    """Autoconferência do cache já aberto; falha com ``RuntimeError`` (NUNCA refaz em silêncio).

    * formato da matriz e número de ``image_ids`` coerentes com os metadados;
    * versão do OpenCV igual à que gerou o cache (o ``cv2.resize`` não é idêntico bit a bit entre
      versões): se diferir, é preciso refazer o cache de propósito, com ``--force``;
    * canário: as linhas de ``canary_rows`` (cerca de 16) são refeitas a partir dos arquivos brutos
      e comparadas byte a byte com o cache;
    * ``full=True``: também recalcula o SHA-256 do ``.npy`` e compara com ``npy_sha256``.
    """
    npy, _ = cache_paths(cfg, dataset)
    remedy = (
        f"Refaça de propósito: python -m irisauth.data.preprocess --config <yaml> --datasets {dataset} --force "
        "(um treino em andamento ou concluído com o cache anterior deixa de ser comparável)."
    )
    pre = cfg.preprocess
    height, width, pad_value = int(pre.height), int(pre.width), int(pre.pad_value)
    ids = meta.get("image_ids") or []
    if tuple(images.shape) != (int(meta.get("n_images", -1)), height, width) or len(ids) != images.shape[0]:
        raise RuntimeError(f"cache inconsistente com os próprios metadados: {npy} (shape {tuple(images.shape)}). {remedy}")
    if images.dtype != np.uint8:
        raise RuntimeError(f"cache com dtype {images.dtype} (esperado uint8): {npy}. {remedy}")
    if meta.get("opencv_version") != cv2.__version__:
        raise RuntimeError(
            f"o cache {npy} foi gerado com o OpenCV {meta.get('opencv_version')} e o ambiente atual tem o "
            f"{cv2.__version__}: o redimensionamento pode diferir em alguns níveis de cinza. {remedy}"
        )
    if manifest is None:
        manifest = layout.load_manifest(cfg, dataset)
    rows = [int(r) for r in (meta.get("canary_rows") or canary_rows(images.shape[0]))]
    for row in rows:
        if not 0 <= row < images.shape[0] or str(manifest["image_id"].iloc[row]) != str(ids[row]):
            raise RuntimeError(f"cache fora de ordem em relação ao manifesto na linha {row}: {npy}. {remedy}")
        source = layout.image_path(cfg, manifest["rel_path"].iloc[row])
        expected = preprocess_uint8(source, height, width, pad_value)
        if not np.array_equal(np.asarray(images[row]), expected):
            raise RuntimeError(
                f"o cache {npy} não confere com a imagem {ids[row]} (linha {row}) refeita a partir de {source}: "
                f"cache corrompido, arquivo bruto alterado ou outra versão do pré-processamento. {remedy}"
            )
    if full:
        found = layout.file_sha256(npy)
        if found != meta.get("npy_sha256"):
            raise RuntimeError(
                f"SHA-256 do cache {npy} ({found}) difere do registrado ({meta.get('npy_sha256')}). {remedy}"
            )


def load_cache(cfg, dataset: str, mmap: bool = True, build: bool = True) -> tuple[np.ndarray, list[str]]:
    """Carrega o cache de um subconjunto.

    Args:
        mmap: mapeia o arquivo em memória (somente leitura) em vez de carregar tudo.
        build: constrói o cache se ele não existir ou estiver desatualizado em relação ao
            manifesto. A reconstrução implícita é registrada com um WARNING (ela muda o que o
            treino lê; o caminho normal é ``python -m irisauth.data.prepare --cache``).

    Returns:
        (imagens uint8 ``(N, H, W)``, lista de ``image_id`` na mesma ordem).

    A cada carga roda a autoconferência de ``check_cache`` (versão do OpenCV e canário de cerca de
    16 linhas refeitas a partir dos arquivos brutos); uma divergência gera ``RuntimeError``.
    """
    npy, meta_path = cache_paths(cfg, dataset)
    manifest = layout.load_manifest(cfg, dataset)
    problem = _cache_problem(cfg, dataset, len(manifest))
    if problem is not None:
        if not build:
            raise FileNotFoundError(f"cache ausente ou desatualizado: {npy} ({problem})")
        log.warning(
            "cache de %s ausente ou desatualizado (%s): RECONSTRUINDO implicitamente em %s. "
            "O caminho normal é gerar o cache antes, com python -m irisauth.data.prepare --config <yaml> --cache",
            dataset, problem, npy,
        )
        build_cache(cfg, dataset)
    images = np.load(npy, mmap_mode="r" if mmap else None)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    check_cache(cfg, dataset, images, meta, manifest=manifest)
    return images, list(meta["image_ids"])


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera o cache de imagens pré-processadas (uint8) por subconjunto.")
    add_config_argument(parser)
    parser.add_argument("--datasets", nargs="+", choices=layout.DATASETS, default=None,
                        help="subconjuntos (padrão: todos os que têm manifesto)")
    parser.add_argument("--force", action="store_true", help="refaz o cache mesmo que exista")
    parser.add_argument("--verify", action="store_true",
                        help="recalcula o SHA-256 de cada cache e compara com o registrado nos metadados")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    datasets = args.datasets or [d for d in layout.DATASETS if layout.manifest_path(cfg, d).is_file()]
    if not datasets:
        log.error("nenhum manifesto encontrado em %s; execute irisauth.data.prepare antes", cfg.paths.manifests)
        return 1
    for dataset in datasets:
        path = build_cache(cfg, dataset, force=args.force)
        images, ids = load_cache(cfg, dataset, build=False)
        meta = read_cache_meta(cfg, dataset)
        if args.verify:
            check_cache(cfg, dataset, images, meta, full=True)
        print(
            f"{dataset}: {images.shape} {images.dtype} -> {path} ({len(ids)} image_ids; "
            f"sha256 {meta['npy_sha256']}{' conferido' if args.verify else ''}; OpenCV {meta['opencv_version']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
