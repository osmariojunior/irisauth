"""Escores do sistema A (similaridade do cosseno) e limiares de decisão.

Convenção do projeto: todo escore é uma SIMILARIDADE (maior = mais provável que
seja a mesma íris) e a regra de decisão é ``aceitar se escore >= limiar``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["cosine_pair_scores", "impostor_threshold_at_fmr", "rates_at_threshold", "fmr_key"]


def fmr_key(target: float) -> str:
    """Chave usada em ``model_meta.json`` para o limiar de um alvo de FMR (ex.: ``fmr_0.001``)."""
    return f"fmr_{float(target):g}"


def cosine_pair_scores(
    embeddings: np.ndarray,
    image_ids: Sequence[str],
    pairset,
    chunk: int = 65_536,
) -> np.ndarray:
    """Escore de cada par de um :class:`irisauth.data.PairSet`: cosseno entre os embeddings.

    Args:
        embeddings: float32 ``(N, D)`` com norma L2 unitária (saída do modelo de inferência).
        image_ids: identificadores das linhas de ``embeddings``.
        pairset: conjunto de pares (``irisauth.data.load_pairs``).
        chunk: pares processados por vez. O valor só limita a memória (duas matrizes temporárias de
            ``chunk x D`` float32: cerca de 64 MiB com 65.536 pares e D = 128, contra 1,1 GiB com
            1 milhão); os escores são idênticos bit a bit para qualquer ``chunk``, porque cada par
            é um produto interno independente.

    Returns:
        float32 alinhado com o conjunto de pares; NaN quando alguma das duas
        imagens não tem embedding (não ocorre no sistema A em condições normais).
    """
    if int(chunk) < 1:
        raise ValueError("chunk deve ser >= 1")
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(image_ids):
        raise ValueError("embeddings deve ser (N, D) com uma linha por image_id")
    rows = pairset.align(image_ids)
    row_a = rows[pairset.idx_a]
    row_b = rows[pairset.idx_b]
    valid = (row_a >= 0) & (row_b >= 0)
    scores = np.full(row_a.shape[0], np.nan, dtype=np.float32)
    for start in range(0, row_a.shape[0], int(chunk)):
        stop = min(start + int(chunk), row_a.shape[0])
        ok = valid[start:stop]
        if not ok.any():
            continue
        a = emb[row_a[start:stop][ok]]
        b = emb[row_b[start:stop][ok]]
        part = scores[start:stop]
        part[ok] = np.einsum("ij,ij->i", a, b, dtype=np.float32)
        # Libera as duas matrizes antes de alocar as do bloco seguinte (senão o pico é o dobro).
        del a, b
    return scores


def impostor_threshold_at_fmr(impostor: np.ndarray, fmr_target: float) -> float:
    """Menor limiar cuja FMR (fração de impostores com escore >= limiar) não excede o alvo.

    Escores NaN (comparação impossível) nunca contam como falsa aceitação, mas
    permanecem no denominador, como na política ``reject`` das métricas.

    Com ``n`` impostores, são tolerados ``k = floor(alvo * n)`` falsos aceites; o
    limiar devolvido é o menor float32 estritamente acima do ``(k+1)``-ésimo maior
    escore impostor. Se ``k`` cobre todos os impostores válidos, devolve ``-inf``.
    """
    scores = np.asarray(impostor, dtype=np.float32).ravel()
    if scores.size == 0:
        raise ValueError("impostor_threshold_at_fmr: nenhum escore impostor")
    if not 0.0 <= float(fmr_target) <= 1.0:
        raise ValueError("fmr_target deve estar em [0, 1]")
    valid = scores[~np.isnan(scores)]
    # 1e-9 protege contra o arredondamento de alvo * n (ex.: 0.001 * 1000 = 0.99999...).
    allowed = int(np.floor(float(fmr_target) * scores.size + 1e-9))
    if allowed >= valid.size:
        return float("-inf")
    # (allowed+1)-ésimo maior escore válido.
    kth = np.partition(valid, valid.size - 1 - allowed)[valid.size - 1 - allowed]
    return float(np.nextafter(np.float32(kth), np.float32(np.inf)))


def rates_at_threshold(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> dict:
    """FMR e FNMR observadas em um limiar (regra ``escore >= limiar``; NaN = rejeição)."""
    gen = np.asarray(genuine, dtype=np.float32).ravel()
    imp = np.asarray(impostor, dtype=np.float32).ravel()
    if gen.size == 0 or imp.size == 0:
        raise ValueError("rates_at_threshold: são necessários escores genuínos e impostores")
    with np.errstate(invalid="ignore"):
        false_match = int(np.count_nonzero(imp >= threshold))      # NaN >= t é False
        true_match = int(np.count_nonzero(gen >= threshold))
    return {
        "threshold": float(threshold),
        "fmr": false_match / imp.size,
        "fnmr": (gen.size - true_match) / gen.size,
    }
