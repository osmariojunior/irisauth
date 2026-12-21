"""Cache segmentado do bloco X03 da extensão experimental post hoc de 20/11/2026 [EXTENSÃO, post hoc].

Especificação fixada: ``docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md`` (seções 4.4, 4.5 e
10.1). Monta, confere e carrega a entrada dos braços S1 (``seg_recorte``, recorte da íris) e S2 (``seg_mascara``,
recorte mascarado) a partir do arquivo bruto e dos números do X02, e guarda o arquivo lateral com a geometria do
recorte, que também define o subconjunto de treino dos três braços (S1, S2 e o controle C, ``olho_inteiro_geo``).

Chaves novas da configuração (só em arquivo de variante; sem elas nada muda):

* ``preprocess.input``: ``full`` (padrão, o cache de olho inteiro do sistema A), ``iris_crop`` (S1) ou
  ``iris_mask`` (S2);
* ``train.subset``: ``with_geometry`` (S1, S2 e C): treino e pares de validação só com as imagens com geometria.

Despacho (seção 10.1): sem as chaves novas, :func:`load_input_cache` e :func:`input_cache_info` chamam exatamente
``preprocess.load_cache``, ``preprocess.cache_paths`` e ``preprocess.read_cache_meta``. O arquivo
``irisauth/data/preprocess.py`` não é alterado.

Regra do recorte (4.4.1), para uma imagem com geometria: centro (cx, cy) e raio R da caixa do polígono da íris
(calculados pelo X02 e lidos do índice dele), quadrado de meio-lado 1,25 R reamostrado para 150 x 150 com
``cv2.warpAffine`` bilinear em mapeamento inverso, passo s = R / 60, 255 fora da imagem. Máscara de S2 (4.4.2):
``masc_iris E NÃO masc_pupila E (pixel < 254)`` na resolução da imagem, levada ao recorte pela mesma transformação e
binarizada em 0,5; S2 = S1 dentro da máscara e 255 fora.

Arquivos, em ``<artifacts>/a1/x03_segcache/`` (``artifacts/full/a1/x03_segcache/`` no perfil ``configs/a1.yaml``):

* ``<base>_150x150_pad255_iris_crop.npy`` e ``<base>_150x150_pad255_iris_mask.npy``: uint8 (N, 150, 150), na ordem
  do manifesto; a linha de uma imagem sem geometria vale 255 em tudo e nunca é entregue ao treino nem à inferência;
* um ``.json`` por ``.npy``, com os campos do cache registrado e mais a entrada, os parâmetros, o SHA-256 do índice do
  X02 e as contagens;
* ``<base>_150x150_pad255_geom.npz``: ``image_ids``, ``tem_geometria``, ``recorte`` (cx, cy, R), ``caixas`` (caixa de
  conteúdo do recorte), ``mascaras`` (``M_rec`` em bits empacotados), ``decod_igual`` e ``meta``.

O cache segmentado nunca é reconstruído de forma implícita: se faltar ou não conferir, a carga falha. Nenhuma imagem é
gravada como imagem, exibida ou descrita; o módulo só lê ``data/raw`` pelo ``rel_path`` do manifesto, conferindo os
bytes contra ``content_sha256``.

Uso (cópia congelada, na tomada, sozinho na máquina)::

    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh execucoes/<cópia> \\
        -m irisauth.data.segcache --config configs/a1.yaml --entradas iris_crop iris_mask \\
        --datasets thousand interval lamp
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from irisauth.data import layout
from irisauth.data import preprocess

log = logging.getLogger(__name__)

__all__ = [
    "INPUT_FULL", "INPUT_CROP", "INPUT_MASK", "SEGMENTED_INPUTS", "INPUTS", "SUBSET_WITH_GEOMETRY",
    "CropParams", "SegGeometry", "X02Index",
    "preprocess_input", "is_segmented_input", "train_subset", "uses_new_keys", "check_keys",
    "crop_params_from", "crop_step", "crop_matrix", "crop_image", "crop_content_box", "iris_pixel_mask", "crop_mask",
    "masked_crop", "pack_masks", "unpack_masks",
    "segcache_dir", "segcache_paths", "geometry_path", "x02_dir", "x02_index_path",
    "read_x02_index", "build_segcache", "load_geometry", "check_segcache", "load_segcache",
    "load_input_cache", "input_cache_info", "restrict_pairset", "subset_sha256", "crop_sha256",
    "fingerprint_extra", "training_subset",
]

INPUT_FULL = "full"
INPUT_CROP = "iris_crop"       # braço S1 (seg_recorte)
INPUT_MASK = "iris_mask"       # braço S2 (seg_mascara)
SEGMENTED_INPUTS: tuple[str, ...] = (INPUT_CROP, INPUT_MASK)
INPUTS: tuple[str, ...] = (INPUT_FULL, *SEGMENTED_INPUTS)
SUBSET_WITH_GEOMETRY = "with_geometry"
SUBSETS: tuple[str, ...] = (SUBSET_WITH_GEOMETRY,)
SEGCACHE_FORMAT = 1
GEOMETRY_SUFFIX = "geom"
# Convenções do X02 (src/irisauth/experiments/a1/x02_geometria.py e o trabalhador dele): índice por base em
# <artifacts>/a1/x02_geometria/<base>/indice.npz e blocos em <base>/blocos/bloco_<início:06d>_<fim:06d>.npz.
# Este módulo não importa o pacote irisauth.experiments: repete aqui só o nome dos arquivos e o desempacotamento.
X02_BLOCK = "x02_geometria"
SEGCACHE_BLOCK = "x03_segcache"
# Seção 4.11: mais de 300 s numa imagem para a montagem do cache. DESVIO DA ESPECIFICAÇÃO: o tempo é conferido ao
# fim de cada imagem (uma imagem que trave não é interrompida; a montagem é de um processo só, sem trabalhador).
TIMEOUT_S = 300.0


class SegCacheError(RuntimeError):
    """Cache segmentado ausente, divergente ou geometria do X02 incoerente."""


# ----------------------------------------------------------------------------
# Chaves novas da configuração
# ----------------------------------------------------------------------------

def _section_get(section, key: str, default=None):
    if section is None:
        return default
    getter = getattr(section, "get", None)
    return getter(key, default) if getter is not None else default


def preprocess_input(cfg) -> str:
    """``preprocess.input``: ``full`` sem a chave (ou com ``full``); ``iris_crop`` ou ``iris_mask`` nos braços S."""
    value = _section_get(cfg.get("preprocess") if hasattr(cfg, "get") else None, "input")
    if value is None:
        return INPUT_FULL
    value = str(value)
    if value not in INPUTS:
        raise ValueError(f"preprocess.input inválido: {value!r} (opções: {', '.join(INPUTS)})")
    return value


def is_segmented_input(cfg) -> bool:
    """Verdadeiro só com ``preprocess.input`` igual a ``iris_crop`` ou ``iris_mask``."""
    return preprocess_input(cfg) != INPUT_FULL


def train_subset(cfg) -> str | None:
    """``train.subset`` (``None`` sem a chave, que é o comportamento de sempre)."""
    value = _section_get(cfg.get("train") if hasattr(cfg, "get") else None, "subset")
    if value is None:
        return None
    value = str(value)
    if value not in SUBSETS:
        raise ValueError(f"train.subset inválido: {value!r} (opções: {', '.join(SUBSETS)})")
    return value


def uses_new_keys(cfg) -> bool:
    """Verdadeiro se ``preprocess.input`` existe e não é ``full`` ou se ``train.subset`` existe."""
    return is_segmented_input(cfg) or train_subset(cfg) is not None


def check_keys(cfg) -> None:
    """Confere as chaves novas (``ValueError``): só em variante; entrada segmentada exige ``train.subset``; 150 x 150.

    Uma imagem sem geometria não tem recorte, por isso a entrada segmentada só treina com ``with_geometry``. O lado
    do recorte é 150 e o valor de fora é 255 (seção 4.4.1), os mesmos do pré-processamento do sistema A.
    """
    if not uses_new_keys(cfg):
        return
    if layout.variant(cfg) is None:
        raise ValueError("preprocess.input e train.subset só são aceitos em um arquivo de variante (chave de topo "
                         "variant): o tratamento principal usa sempre o olho inteiro e todas as imagens")
    if is_segmented_input(cfg):
        if train_subset(cfg) != SUBSET_WITH_GEOMETRY:
            raise ValueError(f"preprocess.input = {preprocess_input(cfg)!r} exige train.subset = "
                             f"{SUBSET_WITH_GEOMETRY!r}: uma imagem sem geometria não tem recorte")
        pre = cfg.preprocess
        if (int(pre.height), int(pre.width), int(pre.pad_value)) != (150, 150, 255):
            raise ValueError("a entrada segmentada é definida para 150 x 150 com valor de fora 255 (seção 4.4.1); "
                             f"preprocess = {int(pre.height)} x {int(pre.width)}, pad {int(pre.pad_value)}")


# ----------------------------------------------------------------------------
# Regra do recorte e da máscara (seções 4.4.1 e 4.4.2)
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class CropParams:
    """Parâmetros do recorte e da máscara (seção ``x03_segmentacao.recorte`` de ``configs/extensao_a1.yaml``)."""

    side: int = 150
    margin: float = 1.25
    outside: int = 255
    oversat_threshold: int = 254
    mask_threshold: float = 0.5

    def to_dict(self) -> dict:
        return {"side": int(self.side), "margin": float(self.margin), "outside": int(self.outside),
                "oversat_threshold": int(self.oversat_threshold), "mask_threshold": float(self.mask_threshold)}


DEFAULT_PARAMS = CropParams()


def crop_params_from(section: Mapping[str, Any] | None) -> CropParams:
    """``CropParams`` a partir de ``{lado, folga, valor_de_fora, limiar_de_saturacao, limiar_da_mascara}``."""
    if not section:
        return DEFAULT_PARAMS
    return CropParams(side=int(section.get("lado", 150)), margin=float(section.get("folga", 1.25)),
                      outside=int(section.get("valor_de_fora", 255)),
                      oversat_threshold=int(section.get("limiar_de_saturacao", 254)),
                      mask_threshold=float(section.get("limiar_da_mascara", 0.5)))


def crop_step(radius: float, params: CropParams = DEFAULT_PARAMS) -> float:
    """Passo s = 2 x folga x R / lado (pixels da imagem por pixel do recorte); R / 60 com os valores fixados."""
    radius = float(radius)
    if not (math.isfinite(radius) and radius > 0.0):
        raise SegCacheError(f"raio do recorte inválido: {radius!r}")
    return 2.0 * float(params.margin) * radius / float(params.side)


def crop_matrix(cx: float, cy: float, radius: float, params: CropParams = DEFAULT_PARAMS) -> np.ndarray:
    """M = [[s, 0, cx − c s], [0, s, cy − c s]], c = (lado − 1) / 2: o pixel (u, v) amostra (cx + (u − c) s, ...)."""
    if not (math.isfinite(float(cx)) and math.isfinite(float(cy))):
        raise SegCacheError(f"centro do recorte inválido: ({cx!r}, {cy!r})")
    s = crop_step(radius, params)
    c = (int(params.side) - 1) / 2.0
    return np.array([[s, 0.0, float(cx) - c * s], [0.0, s, float(cy) - c * s]], dtype=np.float64)


def crop_image(image: np.ndarray, cx: float, cy: float, radius: float, params: CropParams = DEFAULT_PARAMS) -> np.ndarray:
    """Recorte de S1 (definição 4.4.1): uint8 (lado, lado), bilinear sem anti-aliasing, valor de fora fora da imagem."""
    img = np.ascontiguousarray(image)
    if img.ndim != 2 or img.dtype != np.uint8:
        raise SegCacheError(f"crop_image espera uint8 (H, W); recebeu {img.dtype} {img.shape}")
    side = int(params.side)
    return cv2.warpAffine(img, crop_matrix(cx, cy, radius, params), (side, side),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=int(params.outside))


def crop_content_box(cx: float, cy: float, radius: float, width: int, height: int,
                     params: CropParams = DEFAULT_PARAMS) -> tuple[int, int, int, int]:
    """Caixa de conteúdo do recorte (4.4.1, item 7): ``(u0, v0, u1, v1)``, limites superiores exclusivos.

    u0 = max(0, teto(c − cx / s)), u1 = min(lado, piso(c + (largura − 1 − cx) / s) + 1); o mesmo para v com cy e a
    altura. É o retângulo do recorte cujo ponto amostrado cai dentro da imagem (a convenção de ``content_box``).
    """
    s = crop_step(radius, params)
    side = int(params.side)
    c = (side - 1) / 2.0
    u0 = max(0, math.ceil(c - float(cx) / s))
    u1 = min(side, math.floor(c + (int(width) - 1 - float(cx)) / s) + 1)
    v0 = max(0, math.ceil(c - float(cy) / s))
    v1 = min(side, math.floor(c + (int(height) - 1 - float(cy)) / s) + 1)
    u1, v1 = max(u1, u0), max(v1, v0)
    return int(u0), int(v0), int(u1), int(v1)


def iris_pixel_mask(masc_iris: np.ndarray, masc_pupila: np.ndarray, gray: np.ndarray,
                    params: CropParams = DEFAULT_PARAMS) -> np.ndarray:
    """``M_img = masc_iris E NÃO masc_pupila E (pixel < 254)`` na resolução da imagem (4.4.2, item 1)."""
    iris, pupila, img = np.asarray(masc_iris, dtype=bool), np.asarray(masc_pupila, dtype=bool), np.asarray(gray)
    if iris.shape != img.shape or pupila.shape != img.shape:
        raise SegCacheError(f"máscaras {iris.shape} e {pupila.shape} não têm a forma da imagem {img.shape}")
    return iris & ~pupila & (img < int(params.oversat_threshold))


def crop_mask(mask_img: np.ndarray, cx: float, cy: float, radius: float, params: CropParams = DEFAULT_PARAMS) -> np.ndarray:
    """``M_rec`` (4.4.2, item 2): ``warpAffine`` bilinear da máscara em float32, fundo 0, binarizada em 0,5."""
    side = int(params.side)
    warped = cv2.warpAffine(np.ascontiguousarray(mask_img, dtype=np.float32), crop_matrix(cx, cy, radius, params),
                            (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return warped > float(params.mask_threshold)


def masked_crop(crop: np.ndarray, mask_rec: np.ndarray, params: CropParams = DEFAULT_PARAMS) -> np.ndarray:
    """S2 = S1 onde ``M_rec`` é verdadeiro e o valor de fora (255) no resto (4.4.2, item 3)."""
    return np.where(np.asarray(mask_rec, dtype=bool), np.asarray(crop, dtype=np.uint8),
                    np.uint8(int(params.outside))).astype(np.uint8)


def pack_masks(masks: np.ndarray) -> np.ndarray:
    """(N, lado, lado) booleano -> (N, teto(lado² / 8)) uint8, linha a linha (``numpy.packbits``)."""
    m = np.asarray(masks, dtype=bool)
    if m.ndim == 2:
        m = m[None]
    return np.packbits(m.reshape(m.shape[0], -1), axis=1)


def unpack_masks(packed: np.ndarray, side: int = 150) -> np.ndarray:
    """Inverso de :func:`pack_masks`: (N, bytes) uint8 -> (N, lado, lado) booleano."""
    p = np.asarray(packed, dtype=np.uint8)
    if p.ndim == 1:
        p = p[None]
    n_bits = int(side) * int(side)
    if p.shape[1] != (n_bits + 7) // 8:
        raise SegCacheError(f"máscaras empacotadas com {p.shape[1]} bytes por linha; esperados {(n_bits + 7) // 8}")
    return np.unpackbits(p, axis=1)[:, :n_bits].reshape(p.shape[0], int(side), int(side)).astype(bool)


def _unpack_image_mask(data: np.ndarray, height: int, width: int) -> np.ndarray:
    """Máscara (altura, largura) gravada pelo trabalhador do X02 (``numpy.packbits`` da máscara achatada)."""
    n = int(height) * int(width)
    data = np.asarray(data, dtype=np.uint8)
    if data.size != (n + 7) // 8:
        raise SegCacheError(f"{data.size} bytes não correspondem a uma máscara de {height} x {width}")
    return np.unpackbits(data)[:n].reshape(int(height), int(width)).astype(bool)


# ----------------------------------------------------------------------------
# Caminhos
# ----------------------------------------------------------------------------

def segcache_dir(cfg) -> Path:
    """``<artifacts>/a1/x03_segcache``."""
    return Path(cfg.paths.artifacts) / "a1" / SEGCACHE_BLOCK


def _stem(cfg, dataset: str) -> str:
    pre = cfg.preprocess
    return f"{dataset}_{int(pre.height)}x{int(pre.width)}_pad{int(pre.pad_value)}"


def segcache_paths(cfg, dataset: str, kind: str) -> tuple[Path, Path]:
    """``(<base>_150x150_pad255_<entrada>.npy, .json)`` no diretório do cache segmentado."""
    if kind not in SEGMENTED_INPUTS:
        raise ValueError(f"entrada segmentada inválida: {kind!r} (opções: {', '.join(SEGMENTED_INPUTS)})")
    stem = f"{_stem(cfg, dataset)}_{kind}"
    return segcache_dir(cfg) / f"{stem}.npy", segcache_dir(cfg) / f"{stem}.json"


def geometry_path(cfg, dataset: str) -> Path:
    """``<base>_150x150_pad255_geom.npz`` (arquivo lateral do recorte; define o subconjunto de treino)."""
    return segcache_dir(cfg) / f"{_stem(cfg, dataset)}_{GEOMETRY_SUFFIX}.npz"


def x02_dir(cfg) -> Path:
    """``<artifacts>/a1/x02_geometria`` (pasta de artefatos do X02)."""
    return Path(cfg.paths.artifacts) / "a1" / X02_BLOCK


def x02_index_path(cfg, dataset: str, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else x02_dir(cfg)) / dataset / "indice.npz"


def _x02_block_path(root: Path, dataset: str, start: int, end: int) -> Path:
    return Path(root) / dataset / "blocos" / f"bloco_{int(start):06d}_{int(end):06d}.npz"


def _sha256_file(path: Path) -> str:
    return layout.file_sha256(Path(path))


# ----------------------------------------------------------------------------
# Leitura do X02
# ----------------------------------------------------------------------------

@dataclass
class X02Index:
    """Índice de uma base gravado pela etapa ``conferir`` do X02 (só os campos que o X03 usa)."""

    dataset: str
    path: Path
    sha256: str
    image_ids: list[str]
    has_geometry: np.ndarray        # bool (N,)
    crop: np.ndarray                # float64 (N, 3): cx, cy, R (NaN sem geometria)
    height: np.ndarray              # int (N,)
    width: np.ndarray               # int (N,)
    decod_sha256: list[str]
    block_start: np.ndarray
    block_end: np.ndarray
    meta: dict

    def __len__(self) -> int:
        return len(self.image_ids)


def read_x02_index(path: Path, dataset: str) -> X02Index:
    """Lê ``indice.npz`` do X02 e confere a coerência mínima (``SegCacheError`` se não confere)."""
    path = Path(path)
    if not path.is_file():
        raise SegCacheError(f"índice do X02 não encontrado: {path}. O X03 só começa depois da etapa conferir do X02")
    with np.load(path, allow_pickle=False) as data:
        needed = ("image_ids", "tem_geometria", "recorte", "altura", "largura", "decod_sha256", "bloco_inicio",
                  "bloco_fim", "meta")
        missing = [k for k in needed if k not in data.files]
        if missing:
            raise SegCacheError(f"{path}: faltam os campos {missing} no índice do X02")
        index = X02Index(
            dataset=dataset, path=path, sha256=_sha256_file(path),
            image_ids=[str(v) for v in data["image_ids"]],
            has_geometry=np.asarray(data["tem_geometria"], dtype=bool),
            crop=np.asarray(data["recorte"], dtype=np.float64).reshape(-1, 3),
            height=np.nan_to_num(np.asarray(data["altura"], dtype=np.float64), nan=-1).astype(np.int64),
            width=np.nan_to_num(np.asarray(data["largura"], dtype=np.float64), nan=-1).astype(np.int64),
            decod_sha256=[str(v) for v in data["decod_sha256"]],
            block_start=np.asarray(data["bloco_inicio"], dtype=np.int64),
            block_end=np.asarray(data["bloco_fim"], dtype=np.int64),
            meta=json.loads(str(data["meta"])),
        )
    n = len(index.image_ids)
    for name in ("has_geometry", "height", "width", "block_start", "block_end"):
        if getattr(index, name).shape != (n,):
            raise SegCacheError(f"{path}: campo {name} com forma {getattr(index, name).shape}; esperado ({n},)")
    if index.crop.shape != (n, 3) or len(index.decod_sha256) != n:
        raise SegCacheError(f"{path}: recorte ou decod_sha256 sem uma linha por imagem")
    rows = np.flatnonzero(index.has_geometry)
    bad = rows[~(np.isfinite(index.crop[rows]).all(axis=1) & (index.crop[rows, 2] > 0))]
    if bad.size:
        raise SegCacheError(f"{path}: {bad.size} imagens com geometria e recorte não finito ou raio <= 0 "
                            f"(primeira: {index.image_ids[int(bad[0])]})")
    return index


def _check_index_against_manifest(index: X02Index, manifest, manifest_sha256: str) -> None:
    ids = manifest["image_id"].astype(str).tolist()
    if index.image_ids != ids:
        raise SegCacheError(f"{index.path}: a lista de imagens do índice do X02 não é a do manifesto (ordem ou conteúdo)")
    recorded = index.meta.get("manifest_sha256")
    if recorded is not None and recorded != manifest_sha256:
        raise SegCacheError(f"{index.path}: o X02 foi feito com outro manifesto ({recorded} contra {manifest_sha256})")
    if index.meta.get("lista_de_linhas"):
        raise SegCacheError(f"{index.path}: índice de um rascunho reduzido (lista de linhas); o X03 usa a base inteira")
    rows = np.flatnonzero(index.has_geometry)
    shapes = list(zip(manifest["height"].astype(int).to_numpy()[rows], manifest["width"].astype(int).to_numpy()[rows]))
    got = list(zip(index.height[rows].tolist(), index.width[rows].tolist()))
    if shapes != got:
        raise SegCacheError(f"{index.path}: a forma gravada pelo X02 difere da do manifesto em alguma imagem")


class _X02Blocks:
    """Leitor dos blocos do X02 com cache de um bloco (as linhas são pedidas em ordem)."""

    def __init__(self, root: Path, index: X02Index) -> None:
        self.root = Path(root)
        self.index = index
        self._key: tuple[int, int] | None = None
        self._data: dict[str, np.ndarray] = {}
        self._pos: dict[int, int] = {}
        self.files: dict[str, str] = {}

    def _load(self, start: int, end: int) -> None:
        path = _x02_block_path(self.root, self.index.dataset, start, end)
        if not path.is_file():
            raise SegCacheError(f"bloco do X02 não encontrado: {path}")
        with np.load(path, allow_pickle=False) as data:
            keys = ("linhas", "image_ids", "tem_geometria", "altura", "largura", "masc_iris", "masc_iris_inicio",
                    "masc_pupila", "masc_pupila_inicio", "fingerprint")
            missing = [k for k in keys if k not in data.files]
            if missing:
                raise SegCacheError(f"{path}: faltam os campos {missing}")
            self._data = {k: np.asarray(data[k]) for k in keys}
        expected = self.index.meta.get("impressao_digital")
        if expected is not None and str(self._data["fingerprint"]) != str(expected):
            raise SegCacheError(f"{path}: impressão digital do bloco ({self._data['fingerprint']}) diferente da do "
                                f"índice ({expected})")
        self._pos = {int(r): i for i, r in enumerate(self._data["linhas"])}
        self._key = (start, end)
        self.files[str(path)] = _sha256_file(path)

    def masks(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """``(masc_iris, masc_pupila)`` da linha ``row`` (forma da imagem)."""
        key = (int(self.index.block_start[row]), int(self.index.block_end[row]))
        if key != self._key:
            self._load(*key)
        if row not in self._pos:
            raise SegCacheError(f"o bloco {key} do X02 não traz a linha {row}")
        i = self._pos[row]
        d = self._data
        if str(d["image_ids"][i]) != self.index.image_ids[row] or not bool(d["tem_geometria"][i]):
            raise SegCacheError(f"bloco {key} do X02, linha {row}: identificador ou geometria diferentes do índice")
        h, w = int(d["altura"][i]), int(d["largura"][i])
        out = []
        for name in ("masc_iris", "masc_pupila"):
            start, stop = int(d[f"{name}_inicio"][i]), int(d[f"{name}_inicio"][i + 1])
            out.append(_unpack_image_mask(d[name][start:stop], h, w))
        return out[0], out[1]


# ----------------------------------------------------------------------------
# Montagem
# ----------------------------------------------------------------------------

def _decoded_sha256(gray: np.ndarray) -> str:
    """SHA-256 dos bytes da matriz decodificada, como o trabalhador do X02 calcula ``decod_sha256``."""
    return hashlib.sha256(np.ascontiguousarray(gray).tobytes()).hexdigest()


def _read_checked(cfg, row: int, manifest) -> np.ndarray:
    """Confere os bytes do arquivo bruto contra ``content_sha256`` e decodifica com ``preprocess.read_gray``."""
    rel = str(manifest["rel_path"].iloc[row])
    path = layout.image_path(cfg, rel)
    data = Path(path).read_bytes()
    found = hashlib.sha256(data).hexdigest()
    del data
    expected = str(manifest["content_sha256"].iloc[row])
    if found != expected:
        raise SegCacheError(f"{manifest['image_id'].iloc[row]}: SHA-256 do arquivo ({found}) diferente do manifesto "
                            f"({expected})")
    return preprocess.read_gray(path)


def segmented_rows(gray: np.ndarray, crop_row: Sequence[float], masc_iris: np.ndarray | None,
                   masc_pupila: np.ndarray | None, params: CropParams = DEFAULT_PARAMS) -> dict[str, Any]:
    """Recorte (S1), máscara ``M_rec``, recorte mascarado (S2) e caixa de conteúdo de uma imagem com geometria."""
    cx, cy, radius = (float(v) for v in crop_row)
    crop = crop_image(gray, cx, cy, radius, params)
    out: dict[str, Any] = {"crop": crop,
                           "box": crop_content_box(cx, cy, radius, gray.shape[1], gray.shape[0], params)}
    if masc_iris is not None and masc_pupila is not None:
        m_rec = crop_mask(iris_pixel_mask(masc_iris, masc_pupila, gray, params), cx, cy, radius, params)
        out["mask"] = m_rec
        out["masked"] = masked_crop(crop, m_rec, params)
    return out


def _fsync(path: Path) -> None:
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
    tmp = path.with_name(path.stem + ".tmp.json")
    tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    _fsync(tmp)
    os.replace(tmp, path)


def _quantiles(values: np.ndarray) -> dict[str, float | None]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    names = ("p0_1", "p1", "p5", "mediana", "p95", "p99", "p99_9")
    if not x.size:
        return {"n": 0, "minimo": None, "maximo": None, **{n: None for n in names}}
    q = np.percentile(x, [0.1, 1, 5, 50, 95, 99, 99.9])
    return {"n": int(x.size), "minimo": float(x.min()), "maximo": float(x.max()),
            **{n: float(v) for n, v in zip(names, q)}}


def build_segcache(cfg, dataset: str, kinds: Sequence[str] = SEGMENTED_INPUTS, params: CropParams = DEFAULT_PARAMS,
                   x02_root: Path | None = None, force: bool = False) -> dict[str, Any]:
    """Monta o cache segmentado de ``dataset`` (seção 4.4) e devolve o resumo (contagens, SHA-256, percentis).

    Lê o manifesto, o índice e os blocos do X02 e o arquivo bruto de cada imagem com geometria. Hash divergente,
    arquivo ilegível, forma diferente da do X02 ou mais de 300 s numa imagem param a montagem; nada é gravado
    pela metade (gravação em temporário e troca no fim). Com os arquivos já presentes e ``force`` falso, recusa.
    """
    kinds = list(dict.fromkeys(kinds))
    bad = [k for k in kinds if k not in SEGMENTED_INPUTS]
    if bad or not kinds:
        raise ValueError(f"entradas inválidas: {kinds} (opções: {', '.join(SEGMENTED_INPUTS)})")
    pre = cfg.preprocess
    if (int(pre.height), int(pre.width), int(pre.pad_value)) != (int(params.side), int(params.side), int(params.outside)):
        raise ValueError("o cache segmentado usa o lado e o valor de fora do pré-processamento do sistema A")
    root = Path(x02_root) if x02_root is not None else x02_dir(cfg)
    manifest = layout.load_manifest(cfg, dataset)
    manifest_sha = _sha256_file(layout.manifest_path(cfg, dataset))
    index = read_x02_index(x02_index_path(cfg, dataset, root), dataset)
    _check_index_against_manifest(index, manifest, manifest_sha)
    out_dir = segcache_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {k: segcache_paths(cfg, dataset, k) for k in kinds}
    gpath = geometry_path(cfg, dataset)
    existing = [p for npy, meta in targets.values() for p in (npy, meta) if p.exists()] + ([gpath] if gpath.exists() else [])
    if existing and not force:
        raise SegCacheError(f"o cache segmentado de {dataset} já existe ({', '.join(p.name for p in existing)}); a "
                            "montagem não sobrescreve sem --force")

    n = len(manifest)
    side = int(params.side)
    n_bytes = (side * side + 7) // 8
    tmp_paths: dict[str, Path] = {}
    arrays: dict[str, np.ndarray] = {}
    try:
        for k, (npy, _) in targets.items():
            fd, name = tempfile.mkstemp(dir=str(out_dir), prefix=npy.stem + ".", suffix=".tmp.npy")
            os.close(fd)
            tmp_paths[k] = Path(name)
            arrays[k] = np.lib.format.open_memmap(tmp_paths[k], mode="w+", dtype=np.uint8, shape=(n, side, side))
            arrays[k][:] = np.uint8(int(params.outside))
        boxes = np.zeros((n, 4), dtype=np.int32)
        masks = np.zeros((n, n_bytes), dtype=np.uint8)
        decod_equal = np.zeros(n, dtype=bool)
        fraction = np.full(n, np.nan, dtype=np.float64)
        blocks = _X02Blocks(root, index)
        rows = np.flatnonzero(index.has_geometry)
        t0 = time.perf_counter()
        for done, row in enumerate(rows, 1):
            row = int(row)
            t_img = time.perf_counter()
            gray = _read_checked(cfg, row, manifest)
            if gray.shape != (int(index.height[row]), int(index.width[row])):
                raise SegCacheError(f"{index.image_ids[row]}: imagem decodificada com forma {gray.shape}; o X02 "
                                    f"gravou ({index.height[row]}, {index.width[row]})")
            decod_equal[row] = _decoded_sha256(gray) == index.decod_sha256[row]
            masc_iris, masc_pupila = blocks.masks(row)
            built = segmented_rows(gray, index.crop[row], masc_iris, masc_pupila, params)
            boxes[row] = built["box"]
            masks[row] = pack_masks(built["mask"])[0]
            fraction[row] = float(np.count_nonzero(built["mask"])) / float(side * side)
            if INPUT_CROP in arrays:
                arrays[INPUT_CROP][row] = built["crop"]
            if INPUT_MASK in arrays:
                arrays[INPUT_MASK][row] = built["masked"]
            if time.perf_counter() - t_img > TIMEOUT_S:
                raise SegCacheError(f"{index.image_ids[row]}: mais de {TIMEOUT_S:.0f} s numa imagem")
            if done % 2000 == 0:
                log.info("  %s: %d/%d imagens com geometria (%.1f s)", dataset, done, rows.size, time.perf_counter() - t0)
        seconds = time.perf_counter() - t0
        npy_sha = {}
        for k, arr in arrays.items():
            arr.flush()
            _fsync(tmp_paths[k])
            npy_sha[k] = _sha256_file(tmp_paths[k])
        del arrays
        geometry_meta = {
            "format": SEGCACHE_FORMAT, "dataset": dataset, "n_images": n, "n_with_geometry": int(rows.size),
            "manifest_sha256": manifest_sha, "x02_index": str(index.path), "x02_index_sha256": index.sha256,
            "x02_impressao_digital": index.meta.get("impressao_digital"),
            "x02_codigo_id": index.meta.get("codigo_id"), "params": params.to_dict(),
            "opencv_version": cv2.__version__, "n_decodificacao_diferente": int((~decod_equal[rows]).sum()),
            "x02_blocks_sha256": dict(sorted(blocks.files.items())),
            "recorte": "cx, cy e R (definição 4.4.1), lidos do índice do X02",
            "caixas": "u0, v0, u1, v1 da caixa de conteúdo do recorte (limites superiores exclusivos)",
            "mascaras": "M_rec em bits empacotados (numpy.packbits por linha, 150 x 150)",
            "decod_igual": "SHA-256 dos pixels decodificados no ambiente principal igual a decod_sha256 do X02",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(seconds, 2),
        }
        gtmp = gpath.with_name(gpath.stem + ".tmp.npz")
        np.savez_compressed(
            gtmp, image_ids=np.asarray(index.image_ids, dtype=np.str_), tem_geometria=index.has_geometry.copy(),
            recorte=index.crop.copy(), caixas=boxes, mascaras=masks, decod_igual=decod_equal,
            meta=np.asarray(json.dumps(geometry_meta, ensure_ascii=False, sort_keys=True)))
        _fsync(gtmp)
        os.replace(gtmp, gpath)
        geometry_sha = _sha256_file(gpath)
        summary = {"dataset": dataset, "n_images": n, "n_with_geometry": int(rows.size),
                   "n_decodificacao_diferente": geometry_meta["n_decodificacao_diferente"],
                   "geometry_file": str(gpath), "geometry_sha256": geometry_sha, "seconds": round(seconds, 2),
                   "fracao_valida": _quantiles(fraction[rows]), "entradas": {}}
        for k, (npy, meta_path) in targets.items():
            os.chmod(tmp_paths[k], 0o644)
            os.replace(tmp_paths[k], npy)
            meta = {
                "format": preprocess.CACHE_FORMAT, "segcache_format": SEGCACHE_FORMAT, "dataset": dataset,
                "input": k, "n_images": n, "height": side, "width": side, "pad_value": int(params.outside),
                "dtype": "uint8", "manifest_sha256": manifest_sha, "npy_sha256": npy_sha[k],
                "opencv_version": cv2.__version__, "canary_rows": preprocess.canary_rows(n),
                "image_ids": [str(v) for v in manifest["image_id"]], "params": params.to_dict(),
                "x02_index": str(index.path), "x02_index_sha256": index.sha256, "geometry_file": gpath.name,
                "geometry_sha256": geometry_sha, "n_with_geometry": int(rows.size),
                "n_without_geometry": int(n - rows.size),
                "n_decodificacao_diferente": geometry_meta["n_decodificacao_diferente"],
                "created_at": geometry_meta["created_at"],
            }
            _write_json_atomic(meta_path, meta)
            summary["entradas"][k] = {"npy": str(npy), "npy_sha256": npy_sha[k]}
            log.info("cache segmentado %s de %s gravado em %s (sha256 %s)", k, dataset, npy, npy_sha[k])
    except BaseException:
        for p in tmp_paths.values():
            p.unlink(missing_ok=True)
        raise
    return summary


# ----------------------------------------------------------------------------
# Geometria do recorte (arquivo lateral) e subconjunto de treino
# ----------------------------------------------------------------------------

@dataclass
class SegGeometry:
    """Conteúdo de ``<base>_150x150_pad255_geom.npz``."""

    dataset: str
    path: Path
    sha256: str
    image_ids: list[str]
    has_geometry: np.ndarray        # bool (N,)
    crop: np.ndarray                # float64 (N, 3)
    boxes: np.ndarray               # int32 (N, 4)
    masks: np.ndarray               # uint8 (N, 2813) empacotadas
    decod_equal: np.ndarray         # bool (N,)
    meta: dict = field(default_factory=dict)

    @property
    def rows_with_geometry(self) -> np.ndarray:
        return np.flatnonzero(self.has_geometry)


def load_geometry(cfg, dataset: str) -> SegGeometry:
    """Lê o arquivo lateral do cache segmentado e confere a ordem contra o manifesto (``SegCacheError``)."""
    path = geometry_path(cfg, dataset)
    if not path.is_file():
        raise FileNotFoundError(
            f"arquivo lateral do cache segmentado não encontrado: {path}. O cache segmentado nunca é refeito de forma "
            "implícita; monte-o com python -m irisauth.data.segcache --config <yaml> --entradas iris_crop iris_mask")
    with np.load(path, allow_pickle=False) as data:
        geo = SegGeometry(
            dataset=dataset, path=path, sha256=_sha256_file(path), image_ids=[str(v) for v in data["image_ids"]],
            has_geometry=np.asarray(data["tem_geometria"], dtype=bool),
            crop=np.asarray(data["recorte"], dtype=np.float64), boxes=np.asarray(data["caixas"], dtype=np.int32),
            masks=np.asarray(data["mascaras"], dtype=np.uint8), decod_equal=np.asarray(data["decod_igual"], dtype=bool),
            meta=json.loads(str(data["meta"])),
        )
    manifest = layout.load_manifest(cfg, dataset)
    if geo.image_ids != manifest["image_id"].astype(str).tolist():
        raise SegCacheError(f"{path}: a lista de imagens não é a do manifesto de {dataset} (ordem ou conteúdo)")
    if geo.meta.get("manifest_sha256") not in (None, _sha256_file(layout.manifest_path(cfg, dataset))):
        raise SegCacheError(f"{path}: o manifesto de {dataset} mudou depois de o cache segmentado ser montado")
    n = len(geo.image_ids)
    if geo.has_geometry.shape != (n,) or geo.crop.shape != (n, 3) or geo.boxes.shape != (n, 4) or geo.masks.shape[0] != n:
        raise SegCacheError(f"{path}: campos sem uma linha por imagem")
    return geo


def subset_sha256(image_ids: Sequence[str], has_geometry: np.ndarray) -> str:
    """SHA-256 dos identificadores e de ``tem_geometria`` (uma linha ``<id>,<0|1>`` por imagem, na ordem dada)."""
    h = hashlib.sha256()
    for image_id, flag in zip(image_ids, np.asarray(has_geometry, dtype=bool)):
        h.update(f"{image_id},{int(bool(flag))}\n".encode("utf-8"))
    return h.hexdigest()


def crop_sha256(geo: SegGeometry, kind: str) -> str:
    """SHA-256 dos parâmetros do recorte, da entrada, de ``recorte`` e das caixas (e das máscaras em S2)."""
    params = geo.meta.get("params") or DEFAULT_PARAMS.to_dict()
    h = hashlib.sha256()
    h.update(json.dumps({"input": kind, "params": params}, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    h.update(np.ascontiguousarray(geo.crop, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(geo.boxes, dtype="<i4").tobytes())
    if kind == INPUT_MASK:
        h.update(np.ascontiguousarray(geo.masks, dtype=np.uint8).tobytes())
    return h.hexdigest()


def training_subset(cfg, dataset: str = "thousand") -> dict[str, Any]:
    """Subconjunto ``with_geometry`` (seção 4.5): ``{ids, sha256, file, file_sha256, n_*}`` do arquivo lateral."""
    geo = load_geometry(cfg, dataset)
    keep = [i for i, flag in zip(geo.image_ids, geo.has_geometry) if flag]
    return {"name": SUBSET_WITH_GEOMETRY, "ids": set(keep), "sha256": subset_sha256(geo.image_ids, geo.has_geometry),
            "file": str(geo.path), "file_sha256": geo.sha256, "n_images": len(geo.image_ids),
            "n_with_geometry": len(keep), "geometry": geo}


def fingerprint_extra(cfg, subset: Mapping[str, Any] | None) -> dict[str, Any]:
    """Chaves da impressão digital acrescentadas SÓ com as chaves novas (vazio sem elas).

    ``preprocess.input`` (entrada segmentada), ``train_subset``, ``subset_sha256`` e ``crop_sha256`` (entrada
    segmentada). As 13 impressões digitais dos modelos já treinados não mudam porque nenhuma destas chaves existe
    sem ``preprocess.input``/``train.subset``.
    """
    if not uses_new_keys(cfg):
        return {}
    out: dict[str, Any] = {}
    if subset is not None:
        out["train_subset"] = str(subset["name"])
        out["subset_sha256"] = str(subset["sha256"])
    if is_segmented_input(cfg):
        geo = subset["geometry"] if subset is not None else load_geometry(cfg, "thousand")
        out["crop_sha256"] = crop_sha256(geo, preprocess_input(cfg))
    return out


# ----------------------------------------------------------------------------
# Conferência e carga
# ----------------------------------------------------------------------------

def _read_meta(meta_path: Path) -> dict:
    if not meta_path.is_file():
        raise FileNotFoundError(f"metadados do cache segmentado não encontrados: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def check_segcache(cfg, dataset: str, kind: str, images: np.ndarray, meta: Mapping[str, Any], geo: SegGeometry,
                   full: bool = False, x02_root: Path | None = None) -> dict[str, Any]:
    """Conferência do cache segmentado (``SegCacheError``; nunca refaz). É também o controle CR4.

    Sempre: forma e tipo, versão do OpenCV, manifesto, ordem dos ``image_ids``, ``tem_geometria`` idêntico ao do
    índice do X02 (SHA-256 do índice registrado no cache), e o canário: as linhas de ``canary_rows`` com geometria
    refeitas a partir do arquivo bruto (e das máscaras do X02, em S2) e comparadas byte a byte; as sem geometria
    valem 255. Com ``full``: SHA-256 do ``.npy``, toda linha sem geometria vale 255 e, em S2, todo pixel fora de
    ``M_rec`` vale 255.
    """
    npy, _ = segcache_paths(cfg, dataset, kind)
    side = int(cfg.preprocess.height)
    manifest = layout.load_manifest(cfg, dataset)
    ids = [str(v) for v in meta.get("image_ids") or []]
    params = CropParams(**{k: meta["params"][k] for k in CropParams.__dataclass_fields__}) if meta.get("params") \
        else DEFAULT_PARAMS
    if tuple(images.shape) != (int(meta.get("n_images", -1)), side, side) or len(ids) != images.shape[0]:
        raise SegCacheError(f"cache segmentado inconsistente com os próprios metadados: {npy} ({tuple(images.shape)})")
    if images.dtype != np.uint8:
        raise SegCacheError(f"cache segmentado com dtype {images.dtype}: {npy}")
    if meta.get("input") != kind:
        raise SegCacheError(f"{npy}: os metadados dizem entrada {meta.get('input')!r}, e não {kind!r}")
    if meta.get("opencv_version") != cv2.__version__:
        raise SegCacheError(f"o cache segmentado {npy} foi gerado com o OpenCV {meta.get('opencv_version')} e o ambiente "
                            f"tem o {cv2.__version__}")
    if meta.get("manifest_sha256") != _sha256_file(layout.manifest_path(cfg, dataset)):
        raise SegCacheError(f"o manifesto de {dataset} mudou depois de o cache segmentado ser montado: {npy}")
    if ids != manifest["image_id"].astype(str).tolist() or ids != geo.image_ids:
        raise SegCacheError(f"{npy}: image_ids fora da ordem do manifesto ou do arquivo lateral")
    if meta.get("geometry_sha256") != geo.sha256:
        raise SegCacheError(f"{npy}: o arquivo lateral ({geo.path.name}) não é o registrado nos metadados")
    root = Path(x02_root) if x02_root is not None else x02_dir(cfg)
    index = read_x02_index(x02_index_path(cfg, dataset, root), dataset)
    if index.sha256 != meta.get("x02_index_sha256"):
        raise SegCacheError(f"{npy}: o índice do X02 ({index.path}) não é o registrado nos metadados")
    if not np.array_equal(index.has_geometry, geo.has_geometry):
        raise SegCacheError(f"{npy}: tem_geometria do arquivo lateral difere do índice do X02")
    if not np.array_equal(np.nan_to_num(index.crop, nan=-1.0), np.nan_to_num(geo.crop, nan=-1.0)):
        raise SegCacheError(f"{npy}: recorte do arquivo lateral difere do índice do X02")
    blocks = _X02Blocks(root, index) if kind == INPUT_MASK else None
    canary = [int(r) for r in (meta.get("canary_rows") or preprocess.canary_rows(images.shape[0]))]
    rebuilt = 0
    for row in canary:
        if not 0 <= row < images.shape[0]:
            raise SegCacheError(f"{npy}: linha de canário fora do cache: {row}")
        current = np.asarray(images[row])
        if not geo.has_geometry[row]:
            if not np.all(current == int(params.outside)):
                raise SegCacheError(f"{npy}: a linha {row} (sem geometria) não vale {params.outside} em tudo")
            continue
        gray = _read_checked(cfg, row, manifest)
        if kind == INPUT_MASK:
            masc_iris, masc_pupila = blocks.masks(row)
            built = segmented_rows(gray, geo.crop[row], masc_iris, masc_pupila, params)
            expected = built["masked"]
            if not np.array_equal(pack_masks(built["mask"])[0], geo.masks[row]):
                raise SegCacheError(f"{npy}: a máscara refeita da linha {row} difere da do arquivo lateral")
        else:
            built = segmented_rows(gray, geo.crop[row], None, None, params)
            expected = built["crop"]
        if tuple(built["box"]) != tuple(int(v) for v in geo.boxes[row]):
            raise SegCacheError(f"{npy}: a caixa refeita da linha {row} difere da do arquivo lateral")
        if not np.array_equal(current, expected):
            raise SegCacheError(f"o cache segmentado {npy} não confere com a imagem {ids[row]} (linha {row}) refeita "
                                "a partir do arquivo bruto")
        rebuilt += 1
    report = {"canary_rows": canary, "canary_rebuilt": rebuilt, "full": bool(full)}
    if full:
        found = _sha256_file(npy)
        if found != meta.get("npy_sha256"):
            raise SegCacheError(f"SHA-256 do cache segmentado {npy} ({found}) difere do registrado ({meta.get('npy_sha256')})")
        without = np.flatnonzero(~geo.has_geometry)
        for start in range(0, without.size, 512):
            chunk = without[start:start + 512]
            if not np.all(np.asarray(images[chunk]) == int(params.outside)):
                raise SegCacheError(f"{npy}: há linha sem geometria com pixel diferente de {params.outside}")
        if kind == INPUT_MASK:
            rows = geo.rows_with_geometry
            for start in range(0, rows.size, 512):
                chunk = rows[start:start + 512]
                outside = ~unpack_masks(geo.masks[chunk], side)
                if not np.all(np.asarray(images[chunk])[outside] == int(params.outside)):
                    raise SegCacheError(f"{npy}: em S2 há pixel fora de M_rec diferente de {params.outside}")
        report.update(npy_sha256=found, n_without_geometry=int(without.size))
    return report


def load_segcache(cfg, dataset: str, kind: str, mmap: bool = True) -> tuple[np.ndarray, list[str]]:
    """Carrega o cache segmentado (nunca o reconstrói); a cada carga roda o canário de :func:`check_segcache`."""
    npy, meta_path = segcache_paths(cfg, dataset, kind)
    if not npy.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"cache segmentado ausente: {npy}. Ele nunca é reconstruído de forma implícita; monte-o com "
            "python -m irisauth.data.segcache --config <yaml> --entradas iris_crop iris_mask")
    meta = _read_meta(meta_path)
    images = np.load(npy, mmap_mode="r" if mmap else None)
    check_segcache(cfg, dataset, kind, images, meta, load_geometry(cfg, dataset))
    return images, [str(v) for v in meta["image_ids"]]


def load_input_cache(cfg, dataset: str, mmap: bool = True, build: bool = True) -> tuple[np.ndarray, list[str]]:
    """Despacho da carga do cache da entrada: sem ``preprocess.input`` segmentado, ``preprocess.load_cache``.

    Com entrada segmentada, :func:`load_segcache` (``build`` é ignorado: o cache segmentado nunca é reconstruído).
    """
    if not is_segmented_input(cfg):
        return preprocess.load_cache(cfg, dataset, mmap=mmap, build=build)
    return load_segcache(cfg, dataset, preprocess_input(cfg), mmap=mmap)


def input_cache_info(cfg, dataset: str) -> tuple[Path, dict]:
    """``(arquivo .npy, metadados)`` do cache da entrada: sem as chaves novas, ``preprocess.cache_paths`` e
    ``preprocess.read_cache_meta``."""
    if not is_segmented_input(cfg):
        npy, _ = preprocess.cache_paths(cfg, dataset)
        return npy, preprocess.read_cache_meta(cfg, dataset)
    npy, meta_path = segcache_paths(cfg, dataset, preprocess_input(cfg))
    return npy, _read_meta(meta_path)


# ----------------------------------------------------------------------------
# Pares restritos às imagens com geometria
# ----------------------------------------------------------------------------

def restrict_pairset(pairset: layout.PairSet, keep_ids: Iterable[str], rule: str = "pares com geometria nas duas imagens",
                     source: Mapping[str, Any] | None = None) -> layout.PairSet:
    """Só os pares em que as duas imagens estão em ``keep_ids``, com ``image_ids`` reindexado.

    ``image_ids`` passa a ter só as imagens que aparecem em algum par mantido, na ordem original; ``idx_a`` e
    ``idx_b`` são reindexados; ``subjects``, ``subj_a`` e ``subj_b`` mantêm os índices originais. Os metadados
    guardam os do conjunto original em ``restricted_from`` e trazem as contagens novas; ``fold`` e ``part`` continuam.
    """
    keep = {str(i) for i in keep_ids}
    ids = np.asarray(pairset.image_ids).astype(str)
    has = np.fromiter((i in keep for i in ids), dtype=bool, count=ids.size)
    pair_keep = has[pairset.idx_a] & has[pairset.idx_b]
    used = np.zeros(ids.size, dtype=bool)
    used[pairset.idx_a[pair_keep]] = True
    used[pairset.idx_b[pair_keep]] = True
    new_index = np.full(ids.size, -1, dtype=np.int64)
    new_index[used] = np.arange(int(used.sum()))
    original = dict(pairset.meta or {})
    label = np.asarray(pairset.label)[pair_keep]
    meta = {
        "name": pairset.name, "fold": original.get("fold"), "part": original.get("part"),
        "identical_rule": original.get("identical_rule"), "restricted": True, "restriction_rule": rule,
        "n_genuine": int(np.count_nonzero(label == 1)), "n_impostor": int(np.count_nonzero(label == 0)),
        "n_images": int(used.sum()), "n_genuine_identical_excluded": None, "n_impostor_identical_excluded": None,
        "restricted_from": {"n_genuine": pairset.n_genuine, "n_impostor": pairset.n_impostor, "n_images": int(ids.size),
                            "content_sha256": layout.pairset_content_sha256(pairset), "meta": original},
        **({"restriction_source": dict(source)} if source else {}),
    }
    return layout.PairSet(
        name=pairset.name, image_ids=ids[used], idx_a=new_index[pairset.idx_a[pair_keep]].astype(np.int32),
        idx_b=new_index[pairset.idx_b[pair_keep]].astype(np.int32), label=label.astype(np.int8),
        subjects=np.asarray(pairset.subjects), subj_a=np.asarray(pairset.subj_a)[pair_keep],
        subj_b=np.asarray(pairset.subj_b)[pair_keep], meta=meta,
    )


# ----------------------------------------------------------------------------
# Linha de comando
# ----------------------------------------------------------------------------

def _x02_gate(cfg, datasets: Sequence[str]) -> dict[str, Any]:
    """Situação do X02 para o X03 (``results/<...>/x02_geometria/resumo.json``): recusa se o X03 não pode começar."""
    resumo_path = Path(cfg.paths.results) / X02_BLOCK / "resumo.json"
    proc_path = Path(cfg.paths.results) / X02_BLOCK / "PROCEDENCIA.json"
    if not resumo_path.is_file() or not proc_path.is_file():
        raise SegCacheError(f"o X02 não terminou a etapa conferir ({resumo_path} ou {proc_path} ausente): o X03 não "
                            "começa")
    resumo = json.loads(resumo_path.read_text(encoding="utf-8"))
    proc = json.loads(proc_path.read_text(encoding="utf-8"))
    x03 = resumo.get("x03") or {}
    if not proc.get("concluida") or not x03.get("pode_comecar"):
        raise SegCacheError("pelo resumo do X02 o X03 não pode começar: " + "; ".join(x03.get("motivos") or ["?"]))
    fora = sorted(set(datasets) & set(x03.get("bases_fora_da_avaliacao") or []))
    if fora:
        raise SegCacheError(f"bases fora da avaliação do X03 pelos limites do X02: {fora}; rode com --datasets sem elas")
    # X03, AJUSTE de 21/11/2026: uma base cortada (seção 9.4, item 2; "bases_nao_executadas" do resumo do X02) também
    # é recusada aqui, com a mesma mensagem, antes de montar qualquer cache (sem isso, a montagem pararia na base
    # cortada por falta do índice do X02, depois de montar as outras).
    cortadas = sorted(set(datasets) & set(resumo.get("bases_nao_executadas") or []))
    if cortadas:
        raise SegCacheError(f"bases não executadas no X02 (corte registrado, seção 9.4): {cortadas}; rode com "
                            "--datasets sem elas")
    return {"resumo_sha256": _sha256_file(resumo_path), "procedencia_sha256": _sha256_file(proc_path),
            "oficial": bool(proc.get("oficial")), "codigo_id_do_x02": proc.get("codigo_id")}


# X03, AJUSTE de 21/11/2026: caminho adverso das seções 4.3 e 9.4, item 2 (decisão de coordenação de 21/11/2026).
# Uma base que o resumo do X02 deixa fora da avaliação do X03 (limite LP1 a LP3 não atendido) ou que não foi
# executada no X02 (corte do Lamp) fica fora e é relatada; o comando oficial dos braços S não falha por ela. Só é
# usado nos ramos de entrada segmentada (e1_run, com preprocess.input iris_crop ou iris_mask) e pela análise do X03.
def bases_fora_pelo_x02(cfg) -> dict[str, dict[str, Any]]:
    """Bases que o resumo do X02 (``<results>/x02_geometria/resumo.json``) deixa fora do X03, com o motivo.

    ``{base: {"motivo": "limite" | "corte", "limites": [linhas de plausibilidade não atendidas]}}``. Vazio sem o
    resumo e a procedência concluída do X02, ou se pelo resumo o X03 não pode começar. O Thousand nunca entra: sem
    ele o X03 não começa (seção 4.3), e a falta do cache dele continua sendo erro.
    """
    resumo_path = Path(cfg.paths.results) / X02_BLOCK / "resumo.json"
    proc_path = Path(cfg.paths.results) / X02_BLOCK / "PROCEDENCIA.json"
    if not resumo_path.is_file() or not proc_path.is_file():
        return {}
    resumo = json.loads(resumo_path.read_text(encoding="utf-8"))
    proc = json.loads(proc_path.read_text(encoding="utf-8"))
    x03 = resumo.get("x03") or {}
    if not proc.get("concluida") or not x03.get("pode_comecar"):
        return {}
    saida: dict[str, dict[str, Any]] = {}
    for nome in x03.get("bases_fora_da_avaliacao") or []:
        limites = [l for l in resumo.get("plausibilidade") or [] if l.get("base") == nome and not l.get("atendido")]
        saida[str(nome)] = {"motivo": "limite", "limites": limites}
    for nome in resumo.get("bases_nao_executadas") or []:
        saida.setdefault(str(nome), {"motivo": "corte", "limites": []})
    saida.pop("thousand", None)
    return saida


def base_fora_sem_cache(cfg, dataset: str) -> dict[str, Any] | None:
    """O motivo de :func:`bases_fora_pelo_x02` para ``dataset`` sem arquivo lateral do cache segmentado; senão ``None``.

    Uma base sem o arquivo lateral que o X02 não marca como fora (ou cortada) dá ``None``, e a carga dela continua
    falhando como antes (:func:`load_geometry`).
    """
    if dataset == "thousand" or geometry_path(cfg, dataset).is_file():
        return None
    return bases_fora_pelo_x02(cfg).get(str(dataset))


def main(argv: list[str] | None = None) -> int:
    from irisauth.config import cli_errors, load_config, setup_logging

    @cli_errors
    def _main(argv_inner):
        parser = argparse.ArgumentParser(
            prog="python -m irisauth.data.segcache",
            description="Monta e confere o cache segmentado do X03 [EXTENSÃO, post hoc].")
        parser.add_argument("--config", required=True, type=Path, help="perfil (configs/a1.yaml; configs/a1_smoke.yaml)")
        parser.add_argument("--entradas", nargs="+", default=list(SEGMENTED_INPUTS), choices=SEGMENTED_INPUTS)
        parser.add_argument("--datasets", nargs="+", default=["thousand", "interval", "lamp"],
                            choices=("thousand", "interval", "lamp"))
        # DESVIO DA ESPECIFICAÇÃO: --verificar e --force não estão na especificação (seção 9.2 lista só a montagem).
        # --verificar refaz o CR4 sem montar nada; --force remonta por cima, de propósito (nunca há reconstrução
        # implícita). Cada chamada grava PROCEDENCIA_<montagem|verificacao>_<data>.json na pasta do cache segmentado,
        # um arquivo lateral que a seção 4.4.3 não lista.
        parser.add_argument("--verificar", action="store_true",
                            help="não monta: confere os caches já montados (CR4: SHA-256, canário, 255 fora)")
        parser.add_argument("--force", action="store_true", help="remonta por cima de um cache segmentado existente")
        args = parser.parse_args(argv_inner)
        setup_logging()
        cfg = load_config(args.config)
        from irisauth.experiments import common
        from irisauth.experiments.a1 import base, x03_segmentacao as x03

        perfil = common.profile_info(cfg)
        params = x03.parametros_do_recorte(cfg)
        registro: dict[str, Any] = {"rotulo": base.ROTULO, "comando": " ".join(["segcache", *(argv_inner or [])]),
                                    "perfil": perfil["profile"], "inicio": common.now_iso()}
        if perfil["is_result"]:
            x03.conferir_travas_x03(cfg)
            if base.codigo_congelado() is None:
                raise base.ExecucaoNaoCongelada("o cache segmentado do perfil completo só é montado a partir de uma cópia "
                                                "congelada (scripts/run_frozen.sh)")
            registro["x02"] = _x02_gate(cfg, args.datasets)
        if not args.verificar:
            registro["maquina"] = x03.conferir_maquina(cfg, recusar=bool(perfil["is_result"]))
        registro["codigo"] = base.codigo_congelado()
        registro["bases"] = {}
        for dataset in args.datasets:
            if args.verificar:
                geo = load_geometry(cfg, dataset)
                registro["bases"][dataset] = {}
                for kind in args.entradas:
                    npy, meta_path = segcache_paths(cfg, dataset, kind)
                    meta = _read_meta(meta_path)
                    images = np.load(npy, mmap_mode="r")
                    registro["bases"][dataset][kind] = check_segcache(cfg, dataset, kind, images, meta, geo, full=True)
                    print(f"{dataset} {kind}: confere (SHA-256 {meta['npy_sha256']})")
            else:
                registro["bases"][dataset] = build_segcache(cfg, dataset, args.entradas, params, force=args.force)
                print(f"{dataset}: {registro['bases'][dataset]['n_with_geometry']} de "
                      f"{registro['bases'][dataset]['n_images']} imagens com geometria; "
                      f"{registro['bases'][dataset]['n_decodificacao_diferente']} com decodificação diferente")
        registro["fim"] = common.now_iso()
        nome = "verificacao" if args.verificar else "montagem"
        destino = segcache_dir(cfg) / f"PROCEDENCIA_{nome}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        destino.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(destino, json.loads(json.dumps(registro, default=str)))
        print(f"procedência: {destino}")
        return 0

    return _main(argv)


if __name__ == "__main__":
    # Executado como ``python -m irisauth.data.segcache``: usa o módulo importado pelo nome do pacote, para que o
    # bloco X03 (que importa ``irisauth.data.segcache``) e esta linha de comando vejam as mesmas classes.
    from irisauth.data import segcache as _segcache

    raise SystemExit(_segcache.main())
