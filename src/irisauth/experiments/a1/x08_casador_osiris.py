"""Casador do OSIRIS v4.1 em numpy, no ambiente principal (bloco X08) [EXTENSÃO, post hoc].

Especificação fixada: ``docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md``, seção 4.11. É um
plano de análise fixado em cópia local com hash antes dos escores (novos), sem registro externo. Escrito por um agente
de IA; não é conferência independente.

**O que o executável faz** (lido nos fontes do espelho ``5455945/Iris_Osiris``, commit ``19744a8e``, guardados fora do
repositório em ``../terceiros/osiris/codigo/``):

* ``OsiEye::match`` (``src/OsiEye.cpp``): ``temp = cvAnd(máscara normalizada 1, máscara normalizada 2)`` só onde os
  pontos de aplicação (``OsirisParam/points.txt``, matriz 64×512 com 255 nos pontos) são diferentes de zero, e zero
  fora deles; a máscara total repete ``temp`` uma vez por filtro (o código tem ``64 × F`` linhas, com ``F`` filtros de
  ``OsirisParam/filters.txt``);
* ``OsiProcessings::match`` (``src/OsiProcessings.cpp``): ``shifted = addBorders(código 1, 10)``, com borda circular;
  para cada ``s`` de −10 a +10, a janela ``cvRect(10 + s, 0, 512, 64·F)`` de ``shifted`` (coluna ``c`` igual à coluna
  ``(c + s) mod 512`` do código 1) entra em ``cvXor(janela, código 2, result, máscara total)``, que só escreve onde a
  máscara é diferente de zero (``result`` começa em zero e a máscara não muda entre os deslocamentos);
  ``mean = cvSum(result) / cvSum(máscara total)`` em ``double``, guardado em ``float``; ``score = min(score, mean)``,
  partindo de ``score = 1``. O código 1 é deslocado e a máscara não.
* Com máscara total vazia, ``mean`` é ``0/0 = NaN`` e ``std::min(1, NaN)`` devolve ``1``: a função devolve 1.

**O que este módulo faz.** Os códigos (``_code.bmp``) e as máscaras normalizadas (``_mano.bmp``) têm valores 0 e 255
(``cvThreshold(…, 0, 255, CV_THRESH_BINARY)`` no código; ``normalizeFromContour`` copia pixels de uma máscara 0/255).
Com valores só em {0, 255}, ``cvAnd`` bit a bit é o E lógico, o XOR vale 0 ou 255, e
``cvSum(result) / cvSum(máscara) = (255·bits diferentes) / (255·F·pontos válidos)``. Só os pontos de aplicação entram;
por isso cada imagem vira, por deslocamento, ``F × P`` bits (``P`` pontos), empacotados em palavras de 64 bits, e a
contagem usa ``numpy.bitwise_count``, como o casador do HDBIF do X07. Valor fora de {0, 255} num código ou numa
máscara faz o empacotamento parar (``ValueError``): a equivalência acima deixaria de valer.

A distância ``d`` devolvida aqui é a do executável (1 com máscara total vazia), em ``float32`` como ``score`` no C++.
O escore do projeto é a similaridade ``1 − d``, com ``NaN`` no par de máscara total vazia (seção 4.11:
"Par com máscara total vazia recebe NaN"). A igualdade com o executável, |diferença| ≤ 5e-6 em 2.000 pares por
conjunto, é conferida na etapa ``conferir_casador`` do módulo ``x08_osiris``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = [
    "LINHAS", "COLUNAS", "DESLOCAMENTO_MAXIMO", "pontos_de_aplicacao", "numero_de_filtros", "bits_de_0_255",
    "empacotar_codigo", "empacotar_mascara", "desempacotar_codigo", "desempacotar_mascara", "PalavrasOSIRIS",
    "palavras_osiris", "distancias_osiris", "similaridade_osiris", "pontos_validos",
]

LINHAS = 64
COLUNAS = 512
DESLOCAMENTO_MAXIMO = 10

if hasattr(np, "bitwise_count"):  # numpy >= 2.0
    def _popcount(words: np.ndarray) -> np.ndarray:
        return np.bitwise_count(words)
else:  # pragma: no cover - o ambiente do projeto tem numpy 2
    _TABELA = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def _popcount(words: np.ndarray) -> np.ndarray:
        return _TABELA[words.view(np.uint8)].reshape(words.shape + (8,)).sum(axis=-1, dtype=np.uint8)


# ----------------------------------------------------------------------------
# Arquivos de parâmetros do OSIRIS (OsirisParam/points.txt e filters.txt)
# ----------------------------------------------------------------------------

def pontos_de_aplicacao(texto: str, linhas: int = LINHAS, colunas: int = COLUNAS) -> tuple[np.ndarray, dict]:
    """Matriz booleana (``linhas`` × ``colunas``) dos pontos de ``points.txt``, como ``OsiManager::loadApplicationPoints``.

    O arquivo traz ``n`` e depois ``n`` pares ``i j`` (linha e coluna). Ponto fora da matriz é ignorado (o executável só
    imprime uma mensagem). Devolve ``(matriz, informações)``.
    """
    tokens = texto.split()
    if not tokens:
        raise ValueError("points.txt vazio")
    n = int(tokens[0])
    valores = [int(t) for t in tokens[1:1 + 2 * n]]
    if len(valores) != 2 * n:
        raise ValueError(f"points.txt anuncia {n} pontos e traz {len(valores) // 2}")
    m = np.zeros((linhas, colunas), dtype=bool)
    fora = 0
    for k in range(n):
        i, j = valores[2 * k], valores[2 * k + 1]
        if i < 0 or i > linhas - 1 or j < 0 or j > colunas - 1:
            fora += 1
            continue
        m[i, j] = True
    return m, {"anunciados": n, "fora_da_matriz": fora, "distintos": int(m.sum())}


def numero_de_filtros(texto: str) -> int:
    """Número de filtros de ``filters.txt`` (primeiro número do arquivo, como ``OsiManager::loadGaborFilters``)."""
    tokens = texto.split()
    if not tokens:
        raise ValueError("filters.txt vazio")
    return int(tokens[0])


# ----------------------------------------------------------------------------
# Empacotamento (formato de templates.npz, seção 6)
# ----------------------------------------------------------------------------

def bits_de_0_255(img: np.ndarray, nome: str = "") -> np.ndarray:
    """``uint8`` com valores 0 e 255 → booleano. Qualquer outro valor para (``ValueError``)."""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        raise ValueError(f"{nome or 'imagem'}: tipo {a.dtype}, esperado uint8")
    outros = ~((a == 0) | (a == 255))
    if outros.any():
        v = sorted(set(int(x) for x in np.unique(a[outros])[:5]))
        raise ValueError(f"{nome or 'imagem'}: valores fora de {{0, 255}} ({v}); a equivalência do casador não vale")
    return a == 255


def empacotar_codigo(codigo: np.ndarray, n_filtros: int) -> np.ndarray:
    """Código 0/255 de forma (64·F, 512) → ``np.packbits`` em ordem C (bit mais significativo primeiro)."""
    c = np.asarray(codigo)
    if c.shape != (LINHAS * int(n_filtros), COLUNAS):
        raise ValueError(f"código com forma {c.shape}; esperado {(LINHAS * int(n_filtros), COLUNAS)}")
    return np.packbits(bits_de_0_255(c, "código").reshape(-1))


def empacotar_mascara(mascara: np.ndarray) -> np.ndarray:
    """Máscara normalizada 0/255 de 64×512 → 4.096 bytes."""
    m = np.asarray(mascara)
    if m.shape != (LINHAS, COLUNAS):
        raise ValueError(f"máscara com forma {m.shape}; esperado {(LINHAS, COLUNAS)}")
    return np.packbits(bits_de_0_255(m, "máscara").reshape(-1))


def desempacotar_codigo(empacotado: np.ndarray, n_filtros: int) -> np.ndarray:
    """Inverso de :func:`empacotar_codigo`: booleano (F, 64, 512)."""
    n = int(n_filtros) * LINHAS * COLUNAS
    return np.unpackbits(np.asarray(empacotado, dtype=np.uint8))[:n].astype(bool).reshape(int(n_filtros), LINHAS, COLUNAS)


def desempacotar_mascara(empacotado: np.ndarray) -> np.ndarray:
    """Inverso de :func:`empacotar_mascara`: booleano (64, 512)."""
    n = LINHAS * COLUNAS
    return np.unpackbits(np.asarray(empacotado, dtype=np.uint8))[:n].astype(bool).reshape(LINHAS, COLUNAS)


def pontos_validos(mascaras: np.ndarray, pontos: np.ndarray) -> np.ndarray:
    """Número de pixels válidos (≠ 0) da máscara normalizada nos pontos de aplicação, por imagem (regra R-O, item b)."""
    m = np.asarray(mascaras, dtype=np.uint8)
    p = np.asarray(pontos, dtype=bool).reshape(-1)
    out = np.zeros(m.shape[0], dtype=np.int64)
    for ini in range(0, m.shape[0], 2048):  # em blocos, para não desempacotar a base inteira de uma vez
        bits = np.unpackbits(m[ini:ini + 2048], axis=1)[:, :LINHAS * COLUNAS].astype(bool)
        out[ini:ini + 2048] = bits[:, p].sum(axis=1)
    return out


# ----------------------------------------------------------------------------
# Palavras por imagem
# ----------------------------------------------------------------------------

@dataclass
class PalavrasOSIRIS:
    """Bits dos pontos de aplicação, por imagem.

    ``codigo_deslocado``: ``uint64`` (N, 2·S + 1, W); o índice ``k`` do segundo eixo é o deslocamento ``s = k − S``, e
    o bit (f, p) é o do código 1 na linha ``i_p`` do filtro ``f`` e na coluna ``(j_p + s) mod 512``.
    ``mascara_filtros``: ``uint64`` (N, W), bit (f, p) = máscara normalizada no ponto ``p`` (o mesmo para todo ``f``).
    ``mascara_pontos``: ``uint64`` (N, Wp), bit ``p`` = máscara normalizada no ponto ``p``.
    """

    codigo_deslocado: np.ndarray
    mascara_filtros: np.ndarray
    mascara_pontos: np.ndarray
    n_filtros: int
    n_pontos: int
    deslocamento_maximo: int

    @property
    def n(self) -> int:
        return int(self.codigo_deslocado.shape[0])


def _em_palavras(bits: np.ndarray) -> np.ndarray:
    """Booleano (..., nbits) → ``uint64`` (..., ceil(nbits/64)), com zeros no fim."""
    b = np.asarray(bits, dtype=bool)
    nbits = b.shape[-1]
    nw = -(-nbits // 64)
    pad = nw * 64 - nbits
    if pad:
        b = np.concatenate([b, np.zeros(b.shape[:-1] + (pad,), dtype=bool)], axis=-1)
    by = np.packbits(b, axis=-1)
    return np.ascontiguousarray(by).view(">u8").astype(np.uint64).reshape(b.shape[:-1] + (nw,))


def palavras_osiris(codigos: np.ndarray, mascaras: np.ndarray, pontos: np.ndarray, n_filtros: int,
                    deslocamento_maximo: int = DESLOCAMENTO_MAXIMO, bloco: int = 512) -> PalavrasOSIRIS:
    """Palavras de todas as imagens a partir de ``templates.npz`` (``codes`` e ``masks`` empacotados)."""
    c = np.asarray(codigos, dtype=np.uint8)
    m = np.asarray(mascaras, dtype=np.uint8)
    p = np.asarray(pontos, dtype=bool)
    if p.shape != (LINHAS, COLUNAS):
        raise ValueError("pontos de aplicação com forma errada")
    ii, jj = np.nonzero(p)
    P = int(ii.size)
    F = int(n_filtros)
    S = int(deslocamento_maximo)
    N = int(c.shape[0])
    W = -(-(F * P) // 64)
    Wp = -(-P // 64)
    cod = np.zeros((N, 2 * S + 1, W), dtype=np.uint64)
    mf = np.zeros((N, W), dtype=np.uint64)
    mp = np.zeros((N, Wp), dtype=np.uint64)
    nbits_c = F * LINHAS * COLUNAS
    for ini in range(0, N, max(1, int(bloco))):
        fim = min(N, ini + max(1, int(bloco)))
        bc = np.unpackbits(c[ini:fim], axis=1)[:, :nbits_c].astype(bool).reshape(fim - ini, F, LINHAS, COLUNAS)
        bm = np.unpackbits(m[ini:fim], axis=1)[:, :LINHAS * COLUNAS].astype(bool).reshape(fim - ini, LINHAS, COLUNAS)
        for k, s in enumerate(range(-S, S + 1)):
            col = (jj + s) % COLUNAS
            cod[ini:fim, k] = _em_palavras(bc[:, :, ii, col].reshape(fim - ini, F * P))
        mpts = bm[:, ii, jj]
        mp[ini:fim] = _em_palavras(mpts)
        mf[ini:fim] = _em_palavras(np.tile(mpts, (1, F)))
    return PalavrasOSIRIS(cod, mf, mp, F, P, S)


# ----------------------------------------------------------------------------
# Distâncias
# ----------------------------------------------------------------------------

def _bloco(pal: PalavrasOSIRIS, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    S = pal.deslocamento_maximo
    ea = pal.codigo_deslocado[a]                       # (n, 2S+1, W)
    cb = pal.codigo_deslocado[b, S]                    # (n, W): código 2 sem deslocamento
    mab = pal.mascara_filtros[a] & pal.mascara_filtros[b]
    x = (ea ^ cb[:, None, :]) & mab[:, None, :]
    dif = _popcount(x).sum(axis=2, dtype=np.int64)     # (n, 2S+1)
    nv = _popcount(pal.mascara_pontos[a] & pal.mascara_pontos[b]).sum(axis=1, dtype=np.int64)
    vazio = nv == 0
    num = 255.0 * dif.astype(np.float64)
    den = 255.0 * float(pal.n_filtros) * nv.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        media = (num / den[:, None]).astype(np.float32)   # double → float, como ``float mean`` no C++
    media[vazio] = np.float32(1.0)                         # std::min(1, NaN) = 1
    d = np.minimum(np.float32(1.0), media.min(axis=1))
    return d.astype(np.float32), vazio


def distancias_osiris(pal: PalavrasOSIRIS, idx_1: np.ndarray, idx_2: np.ndarray, *, bloco: int = 8192,
                      threads: int = 1, progresso: Callable[[int, int], None] | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Distância do executável para cada par (linha ``idx_1[i]`` = imagem 1, deslocada; ``idx_2[i]`` = imagem 2).

    Devolve ``(d float32, vazio bool)``; ``d = 1`` onde a máscara total é vazia (``vazio`` verdadeiro).
    """
    ia = np.asarray(idx_1, dtype=np.int64)
    ib = np.asarray(idx_2, dtype=np.int64)
    if ia.shape != ib.shape:
        raise ValueError("índices com formas diferentes")
    n = int(ia.shape[0])
    d = np.empty(n, dtype=np.float32)
    vz = np.empty(n, dtype=bool)
    tam = max(1, int(bloco))
    inicios = list(range(0, n, tam))
    feitos = [0]

    def faz(ini: int) -> int:
        fim = min(n, ini + tam)
        d[ini:fim], vz[ini:fim] = _bloco(pal, ia[ini:fim], ib[ini:fim])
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
    return d, vz


def similaridade_osiris(d: np.ndarray, vazio: np.ndarray) -> np.ndarray:
    """Similaridade ``1 − d`` em ``float32``; ``NaN`` no par de máscara total vazia (seção 4.11)."""
    d = np.asarray(d, dtype=np.float64)
    out = (1.0 - d).astype(np.float32)
    out[np.asarray(vazio, dtype=bool)] = np.nan
    return out
