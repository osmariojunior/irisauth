"""Extrator de embeddings do sistema A para uso fora do treino (MVP, latência, E1/E2).

    from irisauth.config import configure_tensorflow
    from irisauth.models.embedder import load_embedder

    configure_tensorflow(cfg)                       # antes de qualquer operação do TensorFlow
    embedder = load_embedder(e1_dir(cfg, fold))     # <artifacts>/e1/fold<K>
    emb = embedder.embed_paths(["a.jpg", "b.jpg"])  # float32 (2, D), norma L2 = 1
    score = float(emb[0] @ emb[1])                  # similaridade do cosseno
    same = score >= embedder.threshold("eer")       # ou "fmr_0.01", "fmr_0.001"

O pré-processamento é exatamente o do treino (``irisauth.data.preprocess``:
tons de cinza, redimensionamento preservando a proporção, preenchimento e escala
para [0, 1]), com o tamanho gravado em ``model_meta.json``.

Latência: a inferência usa uma ``tf.function`` com assinatura fixa (sem
retracing) e os lotes parciais são completados até a próxima potência de 2, de
modo que só existe um número pequeno de formatos de entrada. ``load_embedder``
faz uma chamada de aquecimento, para que a primeira medição não inclua a
compilação do grafo.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from irisauth.data.layout import file_sha256
from irisauth.data.preprocess import preprocess_uint8, to_model_input

__all__ = ["IrisEmbedder", "load_embedder", "MODEL_FILENAME", "META_FILENAME"]

MODEL_FILENAME = "model.keras"
META_FILENAME = "model_meta.json"


def _segmented_input(meta: dict | None) -> str | None:
    """Entrada segmentada do modelo (bloco X03: ``preprocess.input`` de ``model_meta.json``), ou ``None``."""
    value = ((meta or {}).get("preprocess") or {}).get("input")
    return None if value in (None, "full") else str(value)


def _next_power_of_two(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


class IrisEmbedder:
    """Envolve o modelo de inferência (imagem -> embedding L2-normalizado).

    Atributos:
        model: ``keras.Model`` de inferência.
        height, width, pad_value: parâmetros do pré-processamento usado no treino.
        embedding_dim: dimensão D do embedding.
        thresholds: limiares de decisão gravados no treino, por nome
            (``"eer"``, ``"fmr_0.01"``, ``"fmr_0.001"``); vazio se o modelo não tem metadados.
        meta: conteúdo de ``model_meta.json`` (dict; vazio se inexistente).
        model_dir: diretório do modelo (ou ``None``).
        batch_size: tamanho máximo do lote de inferência.
    """

    def __init__(
        self,
        model,
        height: int,
        width: int,
        pad_value: int = 255,
        thresholds: dict | None = None,
        meta: dict | None = None,
        model_dir: str | os.PathLike | None = None,
        batch_size: int = 64,
    ):
        import tensorflow as tf

        self.model = model
        self.height = int(height)
        self.width = int(width)
        self.pad_value = int(pad_value)
        self.thresholds = {str(k): float(v) for k, v in (thresholds or {}).items()}
        self.meta = dict(meta or {})
        # Bloco X03: um modelo de entrada segmentada só recebe o cache segmentado (embed_preprocessed).
        self.segmented_input = _segmented_input(self.meta)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.batch_size = max(1, int(batch_size))

        in_shape = tuple(model.input_shape)
        if in_shape[1:] != (self.height, self.width, 1):
            raise ValueError(
                f"o modelo espera entrada {in_shape[1:]}, mas o pré-processamento informado é "
                f"({self.height}, {self.width}, 1)"
            )
        self.embedding_dim = int(model.output_shape[-1])

        @tf.function(
            input_signature=[tf.TensorSpec([None, self.height, self.width, 1], tf.float32)],
            reduce_retracing=True,
        )
        def _infer(batch):
            return model(batch, training=False)

        self._infer = _infer

    # ------------------------------------------------------------------ propriedades
    @property
    def template_nbytes(self) -> int:
        """Tamanho do template não protegido em bytes (D valores float32)."""
        return self.embedding_dim * 4

    def threshold(self, name: str = "eer") -> float:
        """Limiar de decisão gravado no treino (aceitar se ``escore >= limiar``)."""
        if name not in self.thresholds:
            raise KeyError(
                f"limiar {name!r} indisponível (existentes: {sorted(self.thresholds) or 'nenhum'})"
            )
        return self.thresholds[name]

    # ------------------------------------------------------------------ pré-processamento
    def _refuse_raw_input(self, what: str) -> None:
        if self.segmented_input is not None:
            raise RuntimeError(
                f"{what}: o modelo foi treinado com a entrada segmentada {self.segmented_input!r} (bloco X03), e este "
                "caminho faz o pré-processamento de olho inteiro; use o cache segmentado (embed_preprocessed)"
            )

    def preprocess(self, image, rgb: bool = False) -> np.ndarray:
        """Pré-processa uma imagem (caminho ou array) para uint8 ``(height, width)``, como no treino."""
        if self.segmented_input is not None:
            self._refuse_raw_input("IrisEmbedder.preprocess")
        return preprocess_uint8(image, self.height, self.width, self.pad_value, rgb=rgb)

    # ------------------------------------------------------------------ inferência
    def _run(self, batch_uint8: np.ndarray) -> np.ndarray:
        """Executa um lote (<= batch_size), completando-o até a próxima potência de 2."""
        n = batch_uint8.shape[0]
        target = min(self.batch_size, _next_power_of_two(n)) if n < self.batch_size else n
        x = to_model_input(batch_uint8)
        if target > n:
            # O preenchimento não altera os demais resultados: na inferência cada imagem é independente.
            x = np.concatenate([x, np.zeros((target - n,) + x.shape[1:], dtype=np.float32)], axis=0)
        return np.asarray(self._infer(x))[:n]

    def embed_preprocessed(
        self,
        images_uint8: np.ndarray,
        batch_size: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Embeddings de imagens JÁ pré-processadas: uint8 ``(N, height, width)`` -> float32 ``(N, D)``.

        Aceita ``numpy.memmap`` (cache de ``irisauth.data.preprocess.load_cache``).
        ``progress(feitas, total)`` é chamado após cada lote.
        """
        if getattr(images_uint8, "ndim", None) != 3 or tuple(images_uint8.shape[1:]) != (self.height, self.width):
            raise ValueError(
                f"esperado uint8 (N, {self.height}, {self.width}); recebido shape="
                f"{getattr(images_uint8, 'shape', None)}"
            )
        if images_uint8.dtype != np.uint8:
            raise ValueError("embed_preprocessed espera imagens uint8 (saída de preprocess_uint8 / cache)")
        n = int(images_uint8.shape[0])
        out = np.empty((n, self.embedding_dim), dtype=np.float32)
        step = max(1, int(batch_size)) if batch_size else self.batch_size
        step = min(step, self.batch_size)
        for start in range(0, n, step):
            stop = min(start + step, n)
            out[start:stop] = self._run(np.asarray(images_uint8[start:stop]))
            if progress is not None:
                progress(stop, n)
        return out

    def embed_arrays(self, images: Sequence[np.ndarray], rgb: bool = False) -> np.ndarray:
        """Embeddings de imagens em memória (qualquer tamanho): lista de arrays -> float32 ``(N, D)``.

        Cada array pode ser ``HxW`` (tons de cinza, uint8) ou ``HxWx3``/``HxWx4``
        (BGR como no OpenCV; ``rgb=True`` para arrays vindos do PIL/Streamlit).
        """
        if self.segmented_input is not None:
            self._refuse_raw_input("IrisEmbedder.embed_arrays")
        if isinstance(images, np.ndarray) and images.ndim == 2:
            images = [images]
        if len(images) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        batch = np.stack([self.preprocess(img, rgb=rgb) for img in images], axis=0)
        return self.embed_preprocessed(batch)

    def embed_paths(self, paths: Sequence[str | os.PathLike]) -> np.ndarray:
        """Embeddings de arquivos de imagem: lista de caminhos -> float32 ``(N, D)``."""
        if self.segmented_input is not None:
            self._refuse_raw_input("IrisEmbedder.embed_paths")
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        if len(paths) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        batch = np.stack([self.preprocess(Path(p)) for p in paths], axis=0)
        return self.embed_preprocessed(batch)

    def warm_up(self, batch_sizes: Sequence[int] = (1,)) -> None:
        """Executa uma inferência descartável por formato de lote (compila o grafo antes das medições)."""
        for size in batch_sizes:
            size = min(max(1, int(size)), self.batch_size)
            self._run(np.full((size, self.height, self.width), self.pad_value, dtype=np.uint8))


def load_embedder(
    model_dir: str | os.PathLike,
    batch_size: int = 64,
    warm_up: bool = True,
) -> IrisEmbedder:
    """Carrega o modelo treinado de ``model_dir`` (``<artifacts>/e1/fold<K>``, ver ``layout.e1_dir``).

    Lê ``model.keras`` e ``model_meta.json`` (pré-processamento e limiares). O
    dispositivo é o do processo: chame ``irisauth.config.configure_tensorflow``
    ANTES (por exemplo com ``device="cpu"`` para medir latência na CPU).

    Conferências antes de carregar (``RuntimeError``):

    * os metadados são do esquema atual (têm ``fold``); um ``model_meta.json`` do esquema antigo
      (repetições por semente) é recusado, nunca usado;
    * o SHA-256 do arquivo ``model.keras`` é igual a ``model_meta["model_sha256"]``: os limiares e o
      pré-processamento dos metadados só valem para o arquivo com que foram calculados.

    Esta função NÃO confere se o modelo corresponde à partição e à configuração atuais; para isso
    existe ``irisauth.models.train.assert_model_matches_partition``.

    Args:
        model_dir: diretório com ``model.keras`` e ``model_meta.json``.
        batch_size: tamanho máximo do lote de inferência.
        warm_up: executa uma inferência de aquecimento com lote 1.
    """
    model_dir = Path(model_dir)
    model_path = model_dir / MODEL_FILENAME
    meta_path = model_dir / META_FILENAME
    if not model_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"modelo treinado não encontrado em {model_dir} (esperados {MODEL_FILENAME} e {META_FILENAME}). "
            "Execute: python -m irisauth.models.train --config <yaml> --fold <K>"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or not isinstance(meta.get("fold"), int) or isinstance(meta.get("fold"), bool):
        raise RuntimeError(
            f"{meta_path} não traz o campo fold: é um modelo do esquema antigo (repetições por semente) ou de "
            "outra origem e não será usado. Treine o fold com python -m irisauth.models.train --config <yaml> "
            "--fold <K>"
        )
    recorded = meta.get("model_sha256")
    found = file_sha256(model_path)
    if recorded != found:
        raise RuntimeError(
            f"{model_path} (sha256 {found}) não é o arquivo descrito em {META_FILENAME} (model_sha256 = "
            f"{recorded}): modelo e metadados são de treinos diferentes ou o arquivo foi alterado. Restaure o par "
            "original ou treine de novo com python -m irisauth.models.train --config <yaml> --fold <K> --force"
        )

    import keras

    model = keras.saving.load_model(model_path, compile=False)
    pre = meta["preprocess"]
    embedder = IrisEmbedder(
        model,
        height=pre["height"],
        width=pre["width"],
        pad_value=pre["pad_value"],
        thresholds=meta.get("thresholds", {}),
        meta=meta,
        model_dir=model_dir,
        batch_size=batch_size,
    )
    if warm_up:
        embedder.warm_up((1,))
    return embedder
