"""Casadores do bloco X07 em numpy, no ambiente principal [EXTENSÃO, post hoc].

Especificação fixada: ``docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md``, seção 4.6. É um plano
de análise fixado em cópia local com hash antes dos escores novos, sem registro externo.

**HDBIF.** Reproduz ``irisRecognition.matchCodesEfficient`` de ``methods/HDBIF/Python/modules/irisRecognition.py``
(linhas 300 a 381, commit ``90a72ff``), lida linha a linha em ``docs/registros/extensao_a1_20261120/x07/
leitura_do_codigo.md``:

* as máscaras polares de 64×512 perdem 8 linhas em cima e 8 embaixo (ficam 48×512) e são binarizadas por "> 127,5";
* para cada deslocamento par ``s`` de −16 a +16 (``range(-16, 17, 2)``), o SEGUNDO código e a SEGUNDA máscara são
  deslocados com ``numpy.roll(…, s)`` nas colunas; ``d_s`` = bits diferentes nas posições válidas nas duas máscaras,
  somados nos 5 filtros, divididos por (bits da interseção das máscaras × 5); sem bit comparado, ``d_s = inf``;
* o melhor deslocamento par é o primeiro mínimo (``argmin``); se ele for ``inf``, a distância é ``inf`` e o
  deslocamento devolvido é ``-1``, sem olhar os vizinhos;
* senão, avaliam-se ``melhor − 1`` e ``melhor + 1``, sem conferência de limite (−17 e +17 na borda); ``d`` é o menor
  dos três; o deslocamento vai para ``melhor − 1`` se a esquerda empata com o mínimo, senão para ``melhor + 1`` se a
  direita empata, senão fica no par (regra de empate da função original);
* sem normalização do escore e sem ``threshold_frac_avg_bits``.

O empacotamento é por coluna: cada coluna do código tem 5 palavras de 64 bits (uma por filtro, com os 48 bits das
linhas e 16 bits zerados), e cada coluna da máscara cortada tem uma palavra (48 bits). Deslocar colunas é deslocar
palavras; a contagem de bits usa ``numpy.bitwise_count``, como ``irisauth.baseline.hamming`` faz para o open-iris. A
divisão é de inteiros em ``float64``, a mesma da função original. A igualdade com a função original é o controle I10.

**ArcIris.** ``matchVectors`` (linhas 213 a 218 do ``irisRecognition.py`` do ArcIris) devolve ``math.acos`` do cosseno.
Aqui o cosseno é calculado em ``float64`` e limitado a [−1, 1] antes do ``arccos`` (desvio declarado na seção 4.6: a
função original lança erro fora desse intervalo); os pares atingidos são contados. Similaridade = ``1 − d/π``.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

__all__ = [
    "N_FILTROS", "LINHAS_CODIGO", "LINHAS_POLAR", "COLUNAS", "CORTE", "BYTES_CODIGO", "BYTES_MASCARA", "MAX_SHIFT",
    "empacotar_codigo", "empacotar_mascara", "desempacotar_codigo", "desempacotar_mascara", "mascara_polar_uint8",
    "PalavrasHDBIF", "palavras_hdbif", "distancias_hdbif", "similaridade_hdbif", "distancias_arciris",
    "similaridade_arciris",
]

N_FILTROS = 5
LINHAS_CODIGO = 48
LINHAS_POLAR = 64
COLUNAS = 512
CORTE = (LINHAS_POLAR - LINHAS_CODIGO) // 2  # 8 linhas em cima e 8 embaixo
BYTES_CODIGO = N_FILTROS * LINHAS_CODIGO * COLUNAS // 8  # 15.360
BYTES_MASCARA = LINHAS_POLAR * COLUNAS // 8  # 4.096
MAX_SHIFT = 16
LIMIAR_MASCARA = 127.5

if hasattr(np, "bitwise_count"):  # numpy >= 2.0
    def _popcount(words: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        return np.bitwise_count(words, out=out)
else:  # pragma: no cover - o ambiente do projeto tem numpy 2
    _TABELA = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def _popcount(words: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        r = _TABELA[words.view(np.uint8)].reshape(words.shape + (8,)).sum(axis=-1, dtype=np.uint8)
        if out is not None:
            out[...] = r
            return out
        return r


# ----------------------------------------------------------------------------
# Empacotamento dos templates (formato de templates.npz, seção 6)
# ----------------------------------------------------------------------------

def empacotar_codigo(codigo: np.ndarray) -> np.ndarray:
    """Código booleano (5, 48, 512) → 15.360 bytes (``np.packbits`` em ordem C, bit mais significativo primeiro)."""
    c = np.asarray(codigo)
    if c.shape != (N_FILTROS, LINHAS_CODIGO, COLUNAS):
        raise ValueError(f"código com forma {c.shape}; esperado {(N_FILTROS, LINHAS_CODIGO, COLUNAS)}")
    return np.packbits(c.astype(bool).reshape(-1))


def empacotar_mascara(mascara_polar: np.ndarray) -> np.ndarray:
    """Máscara polar 64×512 (``uint8`` 0/255) → 4.096 bytes dos bits ``valor > 127,5``."""
    m = np.asarray(mascara_polar)
    if m.shape != (LINHAS_POLAR, COLUNAS):
        raise ValueError(f"máscara polar com forma {m.shape}; esperado {(LINHAS_POLAR, COLUNAS)}")
    return np.packbits((m > LIMIAR_MASCARA).reshape(-1))


def desempacotar_codigo(empacotado: np.ndarray) -> np.ndarray:
    """(N, 15.360) ou (15.360,) ``uint8`` → booleano (N, 5, 48, 512) ou (5, 48, 512)."""
    e = np.asarray(empacotado, dtype=np.uint8)
    um = e.ndim == 1
    e = e.reshape(1, -1) if um else e
    if e.shape[1] != BYTES_CODIGO:
        raise ValueError(f"código empacotado com {e.shape[1]} bytes; esperado {BYTES_CODIGO}")
    bits = np.unpackbits(e, axis=1).astype(bool).reshape(e.shape[0], N_FILTROS, LINHAS_CODIGO, COLUNAS)
    return bits[0] if um else bits


def desempacotar_mascara(empacotado: np.ndarray) -> np.ndarray:
    """(N, 4.096) ou (4.096,) ``uint8`` → booleano (N, 64, 512) ou (64, 512)."""
    e = np.asarray(empacotado, dtype=np.uint8)
    um = e.ndim == 1
    e = e.reshape(1, -1) if um else e
    if e.shape[1] != BYTES_MASCARA:
        raise ValueError(f"máscara empacotada com {e.shape[1]} bytes; esperado {BYTES_MASCARA}")
    bits = np.unpackbits(e, axis=1).astype(bool).reshape(e.shape[0], LINHAS_POLAR, COLUNAS)
    return bits[0] if um else bits


def mascara_polar_uint8(bits: np.ndarray) -> np.ndarray:
    """Bits da máscara polar → ``uint8`` 0/255, o formato que a função original recebe."""
    return np.where(np.asarray(bits, dtype=bool), 255, 0).astype(np.uint8)


# ----------------------------------------------------------------------------
# Palavras por coluna
# ----------------------------------------------------------------------------

@dataclass
class PalavrasHDBIF:
    """Templates reempacotados para o casamento.

    ``codigo``: ``uint64`` (N, 5, 512): palavra da coluna ``j`` do filtro ``f`` (48 bits das linhas, 16 zerados).
    ``mascara``: ``uint64`` (N, 512): palavra da coluna ``j`` da máscara cortada (linhas 8 a 55).
    """

    codigo: np.ndarray
    mascara: np.ndarray

    def __len__(self) -> int:
        return int(self.codigo.shape[0])


def _linhas_em_palavra(bits: np.ndarray) -> np.ndarray:
    """(..., 48) booleano → (...,) ``uint64`` (48 bits seguidos de 16 zeros, empacotados em 8 bytes)."""
    forma = bits.shape[:-1]
    pad = np.zeros(forma + (64 - bits.shape[-1],), dtype=bool)
    b = np.concatenate([bits, pad], axis=-1)
    return np.ascontiguousarray(np.packbits(b, axis=-1)).view(np.uint64).reshape(forma)


def palavras_hdbif(codigos: np.ndarray, mascaras: np.ndarray, bloco: int = 1024) -> PalavrasHDBIF:
    """Converte ``codes`` (N, 15.360) e ``masks`` (N, 4.096) de ``templates.npz`` em palavras por coluna."""
    codigos = np.asarray(codigos, dtype=np.uint8)
    mascaras = np.asarray(mascaras, dtype=np.uint8)
    if codigos.ndim != 2 or mascaras.ndim != 2 or codigos.shape[0] != mascaras.shape[0]:
        raise ValueError(f"formas incompatíveis: {codigos.shape} e {mascaras.shape}")
    n = codigos.shape[0]
    cod = np.empty((n, N_FILTROS, COLUNAS), dtype=np.uint64)
    mas = np.empty((n, COLUNAS), dtype=np.uint64)
    for ini in range(0, n, max(1, int(bloco))):
        fim = min(n, ini + max(1, int(bloco)))
        c = desempacotar_codigo(codigos[ini:fim])  # (b, 5, 48, 512)
        cod[ini:fim] = _linhas_em_palavra(np.moveaxis(c, 2, 3))  # (b, 5, 512, 48) → (b, 5, 512)
        m = desempacotar_mascara(mascaras[ini:fim])[:, CORTE:LINHAS_POLAR - CORTE, :]  # (b, 48, 512)
        mas[ini:fim] = _linhas_em_palavra(np.moveaxis(m, 1, 2))  # (b, 512, 48) → (b, 512)
    return PalavrasHDBIF(codigo=cod, mascara=mas)


# ----------------------------------------------------------------------------
# Distância do HDBIF
# ----------------------------------------------------------------------------

def _janela(estendido: np.ndarray, s: int) -> np.ndarray:
    """Colunas de ``np.roll(x, s)`` a partir de ``estendido`` = [últimas 17 | x | primeiras 17] no último eixo."""
    ini = (MAX_SHIFT + 1) - int(s)
    return estendido[..., ini:ini + COLUNAS]


def _estender(x: np.ndarray) -> np.ndarray:
    p = MAX_SHIFT + 1
    return np.concatenate([x[..., -p:], x, x[..., :p]], axis=-1)


def _contagens(c1: np.ndarray, m1: np.ndarray, c2_ext: np.ndarray, m2_ext: np.ndarray, s: np.ndarray | int
               ) -> tuple[np.ndarray, np.ndarray]:
    """Bits diferentes mascarados (somados nos filtros) e bits da interseção, por par, num deslocamento.

    ``s`` é um inteiro (mesmo deslocamento para todos os pares) ou um vetor (um deslocamento por par).
    """
    if np.ndim(s) == 0:
        c2 = _janela(c2_ext, int(s))
        m2 = _janela(m2_ext, int(s))
    else:
        n = c1.shape[0]
        idx = (MAX_SHIFT + 1) - np.asarray(s, dtype=np.int64)
        cols = idx[:, None] + np.arange(COLUNAS)[None, :]  # (n, 512)
        m2 = np.take_along_axis(m2_ext, cols, axis=1)
        c2 = np.take_along_axis(c2_ext, np.broadcast_to(cols[:, None, :], (n, N_FILTROS, COLUNAS)), axis=2)
    comum = np.bitwise_and(m1, m2)
    bits = _popcount(comum).sum(axis=1, dtype=np.int64)
    dif = np.bitwise_xor(c1, c2)
    np.bitwise_and(dif, comum[:, None, :], out=dif)
    xor = _popcount(dif).sum(axis=(1, 2), dtype=np.int64)
    return xor, bits


def _razao(xor: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """``xor / (bits·5)`` em ``float64`` (divisão de inteiros, como na função original); ``inf`` sem bit comparado."""
    den = bits * N_FILTROS
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.true_divide(xor, den)
    return np.where(bits > 0, d, np.inf)


def _distancias_bloco(c1: np.ndarray, m1: np.ndarray, c2: np.ndarray, m2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = c1.shape[0]
    c2_ext = _estender(c2)
    m2_ext = _estender(m2)
    pares = list(range(-MAX_SHIFT, MAX_SHIFT + 1, 2))
    d_par = np.empty((n, len(pares)), dtype=np.float64)
    for k, s in enumerate(pares):
        xor, bits = _contagens(c1, m1, c2_ext, m2_ext, s)
        d_par[:, k] = _razao(xor, bits)
    i_melhor = np.argmin(d_par, axis=1)  # primeiro mínimo, como np.argmin na função original
    melhor = d_par[np.arange(n), i_melhor]
    s_melhor = i_melhor * 2 - MAX_SHIFT
    d = melhor.copy()
    desloc = s_melhor.astype(np.float64)
    finito = np.isfinite(melhor)
    if finito.any():
        f = np.flatnonzero(finito)
        xl, bl = _contagens(c1[f], m1[f], c2_ext[f], m2_ext[f], s_melhor[f] - 1)
        xr, br = _contagens(c1[f], m1[f], c2_ext[f], m2_ext[f], s_melhor[f] + 1)
        esq = _razao(xl, bl)
        dir_ = _razao(xr, br)
        mn = np.minimum(np.minimum(melhor[f], esq), dir_)
        d[f] = mn
        sf = s_melhor[f].astype(np.float64)
        sf = np.where(mn == esq, sf - 1, np.where(mn == dir_, sf + 1, sf))
        desloc[f] = sf
    desloc[~finito] = -1.0
    d[~finito] = np.inf
    return d, desloc


def distancias_hdbif(palavras: PalavrasHDBIF, idx_sonda: np.ndarray, idx_galeria: np.ndarray, *,
                     bloco: int = 64, threads: int = 1,
                     progresso: Callable[[int, int], None] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Distância e deslocamento de cada par (linha ``idx_sonda[i]`` contra ``idx_galeria[i]`` de ``palavras``).

    A sonda é o primeiro argumento da função original (fica parada) e a galeria o segundo (é deslocada).
    Devolve ``(d float64, deslocamento float64)``: ``d = inf`` e deslocamento ``-1`` quando não há bit comparado em
    nenhum deslocamento par.
    """
    ia = np.asarray(idx_sonda, dtype=np.int64)
    ib = np.asarray(idx_galeria, dtype=np.int64)
    if ia.shape != ib.shape:
        raise ValueError("índices de sonda e galeria com formas diferentes")
    n = int(ia.shape[0])
    d = np.empty(n, dtype=np.float64)
    s = np.empty(n, dtype=np.float64)
    bloco = max(1, int(bloco))
    inicios = list(range(0, n, bloco))
    feitos = [0]

    def faz(ini: int) -> int:
        fim = min(n, ini + bloco)
        a, b = ia[ini:fim], ib[ini:fim]
        d[ini:fim], s[ini:fim] = _distancias_bloco(palavras.codigo[a], palavras.mascara[a],
                                                    palavras.codigo[b], palavras.mascara[b])
        return fim - ini

    if int(threads) <= 1 or len(inicios) <= 1:
        for ini in inicios:
            feitos[0] += faz(ini)
            if progresso is not None:
                progresso(feitos[0], n)
    else:
        with ThreadPoolExecutor(max_workers=int(threads)) as pool:
            for k in pool.map(faz, inicios):
                feitos[0] += k
                if progresso is not None:
                    progresso(feitos[0], n)
    return d, s


def similaridade_hdbif(d: np.ndarray) -> np.ndarray:
    """Similaridade ``1 − d`` em ``float32``; ``d`` infinito vira ``NaN`` (par sem escore por máscara)."""
    d = np.asarray(d, dtype=np.float64)
    out = np.full(d.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(d)
    out[ok] = (1.0 - d[ok]).astype(np.float32)
    return out


# ----------------------------------------------------------------------------
# ArcIris
# ----------------------------------------------------------------------------

def distancias_arciris(vetores: np.ndarray, idx_sonda: np.ndarray, idx_galeria: np.ndarray, *,
                       bloco: int = 65536) -> tuple[np.ndarray, int, int]:
    """``arccos(clip(cos, −1, 1))`` em ``float64`` de cada par; devolve ``(d, n_clip, n_nao_finito)``.

    ``n_clip``: pares cujo cosseno saiu de [−1, 1] pelo arredondamento (a função original lançaria erro neles).
    ``n_nao_finito``: pares com cosseno não finito (``d = NaN``).
    """
    v = np.asarray(vetores)
    ia = np.asarray(idx_sonda, dtype=np.int64)
    ib = np.asarray(idx_galeria, dtype=np.int64)
    n = int(ia.shape[0])
    d = np.empty(n, dtype=np.float64)
    n_clip = 0
    n_nf = 0
    for ini in range(0, n, max(1, int(bloco))):
        fim = min(n, ini + max(1, int(bloco)))
        a = v[ia[ini:fim]].astype(np.float64)
        b = v[ib[ini:fim]].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos = np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        finito = np.isfinite(cos)
        n_nf += int((~finito).sum())
        fora = finito & ((cos > 1.0) | (cos < -1.0))
        n_clip += int(fora.sum())
        dd = np.full(cos.shape, np.nan)
        dd[finito] = np.arccos(np.clip(cos[finito], -1.0, 1.0))
        d[ini:fim] = dd
    return d, n_clip, n_nf


def similaridade_arciris(d: np.ndarray) -> np.ndarray:
    """Similaridade ``1 − d/π`` em ``float32``; ``NaN`` fica ``NaN``."""
    d = np.asarray(d, dtype=np.float64)
    return (1.0 - d / math.pi).astype(np.float32)


def vetores_validos(vetores: np.ndarray) -> np.ndarray:
    """Regra ``vetor_invalido`` (seção 4.5): todos os valores finitos e norma diferente de zero."""
    v = np.asarray(vetores, dtype=np.float64)
    finito = np.isfinite(v).all(axis=1)
    norma = np.zeros(v.shape[0])
    norma[finito] = np.linalg.norm(v[finito], axis=1)
    return finito & (norma > 0)


def indices_de(image_ids_conjunto: Sequence[str], image_ids_templates: Sequence[str]) -> np.ndarray:
    """Linha de ``templates.npz`` de cada imagem do conjunto (``-1`` se ausente)."""
    pos = {str(i): k for k, i in enumerate(image_ids_templates)}
    return np.asarray([pos.get(str(i), -1) for i in image_ids_conjunto], dtype=np.int64)
