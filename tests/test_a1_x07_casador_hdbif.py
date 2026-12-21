"""Bloco X07 da extensão de 20/11/2026: casadores do HDBIF e do ArcIris [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md``, seção 4.6 e seção 10
("casador do HDBIF contra uma implementação ingênua com numpy.roll sobre booleanos, escrita da descrição da seção 4.6").
Tudo com dados FABRICADOS; nenhum código de terceiros é importado e nenhum dado real é lido.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from irisauth.experiments.a1 import x07_casador_hdbif as cas


def ingenua(code1: np.ndarray, code2: np.ndarray, mask1: np.ndarray, mask2: np.ndarray) -> tuple[float, float]:
    """Distância do HDBIF escrita da descrição da seção 4.6 (booleanos e ``numpy.roll``), sem o casador do projeto.

    ``code*``: booleanos (5, 48, 512); ``mask*``: ``uint8`` 0/255 de 64×512. O segundo código e a segunda máscara são
    deslocados; deslocamentos pares de −16 a +16; primeiro mínimo; ``inf`` sem vizinhos; vizinhos sem limite; o
    deslocamento vai para a esquerda se ela empata com o mínimo, senão para a direita.
    """
    m1 = mask1[8:-8, :] > 127.5
    m2 = mask2[8:-8, :] > 127.5

    def d_s(s: int) -> float:
        e = np.logical_and(m1, np.roll(m2, s, axis=1))
        n = int(e.sum())
        if n == 0:
            return float("inf")
        x = np.logical_xor(code1, np.roll(code2, s, axis=2)) & e[None, :, :]
        return int(x.sum()) / (n * 5)

    pares = [d_s(s) for s in range(-16, 17, 2)]
    i = int(np.argmin(np.array(pares)))
    s = i * 2 - 16
    melhor = pares[i]
    if melhor == float("inf"):
        return float("inf"), -1.0
    esq, dir_ = d_s(s - 1), d_s(s + 1)
    d = min(melhor, esq, dir_)
    if d == esq:
        s -= 1
    elif d == dir_:
        s += 1
    return d, float(s)


def _template(rng: np.random.Generator, frac_mask: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    code = rng.random((5, 48, 512)) < 0.5
    mask = np.where(rng.random((64, 512)) < frac_mask, 255, 0).astype(np.uint8)
    return code, mask


def _palavras(codes, masks):
    cp = np.stack([cas.empacotar_codigo(c) for c in codes])
    mp = np.stack([cas.empacotar_mascara(m) for m in masks])
    return cas.palavras_hdbif(cp, mp)


def test_empacotamento_ida_e_volta_identico():
    rng = np.random.default_rng(1)
    code, mask = _template(rng)
    assert np.array_equal(cas.desempacotar_codigo(cas.empacotar_codigo(code)), code)
    bits = cas.desempacotar_mascara(cas.empacotar_mascara(mask))
    assert np.array_equal(bits, mask > 127.5)
    assert np.array_equal(cas.mascara_polar_uint8(bits), mask)
    assert cas.empacotar_codigo(code).shape == (cas.BYTES_CODIGO,) == (15360,)
    assert cas.empacotar_mascara(mask).shape == (cas.BYTES_MASCARA,) == (4096,)
    # Ordem C, bit mais significativo primeiro.
    c = np.zeros((5, 48, 512), dtype=bool)
    c[0, 0, 0] = True
    assert cas.empacotar_codigo(c)[0] == 0b10000000
    with pytest.raises(ValueError):
        cas.empacotar_codigo(np.zeros((5, 48, 511), dtype=bool))


def test_casador_igual_a_ingenua_em_pares_aleatorios_e_com_threads():
    rng = np.random.default_rng(7)
    codes, masks = [], []
    for _ in range(6):
        c, m = _template(rng, frac_mask=rng.uniform(0.2, 0.95))
        codes.append(c)
        masks.append(m)
    # um genuíno: o segundo é o primeiro girado e com ruído
    codes.append(np.roll(codes[0], -4, axis=2) ^ (rng.random((5, 48, 512)) < 0.1))
    masks.append(np.roll(masks[0], -4, axis=1))
    pal = _palavras(codes, masks)
    ia = np.array([0, 0, 1, 2, 3, 4, 5, 6, 6], dtype=np.int64)
    ib = np.array([6, 1, 2, 3, 4, 5, 0, 0, 6], dtype=np.int64)
    d1, s1 = cas.distancias_hdbif(pal, ia, ib, threads=1, bloco=2)
    d4, s4 = cas.distancias_hdbif(pal, ia, ib, threads=3, bloco=2)
    assert np.array_equal(d1, d4) and np.array_equal(s1, s4)
    for k in range(ia.size):
        d, s = ingenua(codes[ia[k]], codes[ib[k]], masks[ia[k]], masks[ib[k]])
        assert d1[k] == d and s1[k] == s, (k, d1[k], d, s1[k], s)
    assert s1[0] == 4.0  # o deslocamento do genuíno fabricado (o segundo é girado de volta por +4)


def test_mascara_vazia_da_infinito_e_deslocamento_menos_um():
    rng = np.random.default_rng(3)
    c1, m1 = _template(rng)
    c2, _m2 = _template(rng)
    vazia = np.zeros((64, 512), dtype=np.uint8)
    pal = _palavras([c1, c2], [m1, vazia])
    d, s = cas.distancias_hdbif(pal, np.array([0]), np.array([1]))
    assert math.isinf(d[0]) and s[0] == -1.0
    assert ingenua(c1, c2, m1, vazia) == (float("inf"), -1.0)
    assert np.isnan(cas.similaridade_hdbif(d)[0])
    # Máscara só nas 8 linhas de cima (cortadas): também sem bit comparado.
    so_borda = np.zeros((64, 512), dtype=np.uint8)
    so_borda[:8] = 255
    pal = _palavras([c1, c2], [m1, so_borda])
    assert math.isinf(cas.distancias_hdbif(pal, np.array([0]), np.array([1]))[0][0])


def test_codigos_identicos_dao_distancia_zero_e_deslocamento_zero():
    rng = np.random.default_rng(5)
    c, m = _template(rng)
    pal = _palavras([c, c.copy()], [m, m.copy()])
    d, s = cas.distancias_hdbif(pal, np.array([0]), np.array([1]))
    assert d[0] == 0.0 and s[0] == 0.0
    assert cas.similaridade_hdbif(d)[0] == np.float32(1.0)


def test_melhor_deslocamento_na_borda_avalia_mais_17_e_menos_17():
    """Colunas em blocos de 4 e a primeira máscara sem uma coluna de cada bloco: o melhor par fica na borda (±16, com
    distância zero) e o vizinho ±17 também dá zero. Com +16, a direita (+17) empata e é a escolhida; com −16, a
    esquerda (−17) empata e é a escolhida. A função original avalia ±17 sem conferência de limite."""
    rng = np.random.default_rng(11)
    c = np.repeat(rng.random((5, 48, 128)) < 0.5, 4, axis=2)
    for g, excluir in ((17, 3), (-17, 0)):
        c2 = np.roll(c, -g, axis=2)  # np.roll(c2, g) == c
        m1 = np.full((64, 512), 255, dtype=np.uint8)
        m1[:, np.arange(512) % 4 == excluir] = 0
        m2 = np.full((64, 512), 255, dtype=np.uint8)
        pal = _palavras([c, c2], [m1, m2])
        d, s = cas.distancias_hdbif(pal, np.array([0]), np.array([1]))
        assert (d[0], s[0]) == ingenua(c, c2, m1, m2)
        assert d[0] == 0.0 and s[0] == float(g)


def test_regra_de_empate_vai_para_a_esquerda():
    """Colunas todas iguais: todos os deslocamentos dão a mesma distância; o primeiro par é −16 e a esquerda (−17)
    empata, então o deslocamento devolvido é −17 (regra das linhas 375 a 381 da função original)."""
    rng = np.random.default_rng(13)
    col = rng.random((5, 48, 1)) < 0.5
    c1 = np.repeat(col, 512, axis=2)
    c2 = np.repeat(~col, 512, axis=2)
    m = np.full((64, 512), 255, dtype=np.uint8)
    pal = _palavras([c1, c2], [m, m])
    d, s = cas.distancias_hdbif(pal, np.array([0]), np.array([1]))
    assert (d[0], s[0]) == ingenua(c1, c2, m, m)
    assert s[0] == -17.0 and d[0] == 1.0
    # Empate só à direita: o par −16 e o −15 empatam abaixo do −17.
    c3 = np.repeat(col, 512, axis=2)
    c3_rolled = c3.copy()
    pal = _palavras([c3, c3_rolled], [m, m])
    d, s = cas.distancias_hdbif(pal, np.array([0]), np.array([1]))
    assert (d[0], s[0]) == ingenua(c3, c3_rolled, m, m)


def test_arciris_clip_vetor_nulo_e_ordem_igual_a_do_cosseno():
    rng = np.random.default_rng(17)
    v = rng.standard_normal((6, 512)).astype(np.float32)
    v[1] = v[0] * np.float32(3.0)          # paralelos: cosseno 1 (pode passar de 1 por arredondamento)
    v[2] = 0.0                             # vetor nulo
    d, n_clip, n_nf = cas.distancias_arciris(v, np.array([0, 0, 0, 3, 4]), np.array([1, 2, 3, 4, 5]))
    assert np.isnan(d[1]) and n_nf == 1
    assert d[0] == pytest.approx(0.0, abs=1e-6)
    assert n_clip in (0, 1)
    s = cas.similaridade_arciris(d)
    assert s[0] == pytest.approx(1.0, abs=1e-6) and np.isnan(s[1])
    # transformação estritamente decrescente em d: mesma ordem do cosseno
    x = v[[0, 0, 3]].astype(np.float64)
    y = v[[3, 4, 5]].astype(np.float64)
    cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    dd, _, _ = cas.distancias_arciris(v, np.array([0, 0, 3]), np.array([3, 4, 5]))
    assert np.array_equal(np.argsort(cos), np.argsort(-dd))
    assert np.allclose(cas.similaridade_arciris(dd), 1 - np.arccos(cos) / math.pi, atol=1e-6)
    # vetores válidos: finitos e com norma diferente de zero
    w = v.copy()
    w[4, 0] = np.nan
    assert cas.vetores_validos(w).tolist() == [True, True, False, True, False, True]


def test_clip_conta_pares_fora_de_menos_um_a_um():
    v = np.ones((2, 512), dtype=np.float32)
    v[1] = v[1] * np.float32(1.0000001)
    d, n_clip, _ = cas.distancias_arciris(v, np.array([0]), np.array([1]))
    assert np.isfinite(d[0]) and 0.0 <= d[0] < 1e-3
    assert n_clip in (0, 1)
