"""Testes do bloco C05 (``irisauth.experiments.complementar.e1_falhas``), só com dados FABRICADOS.

Cada teste de unidade confere uma definição numerada da especificação
(``docs/registros/plano_analises_complementares_20261119/C05_e1_falhas.md``) com um caso cujo resultado se sabe
de antemão. Os testes de ponta a ponta montam, numa pasta temporária, um projeto inteiro em miniatura (códigos
do open-iris, cache 150 × 150, pares, escores, limiares e as tabelas publicadas usadas pelos controles) e
conferem que a execução de rascunho passa nos controles, grava só na pasta do bloco e para quando um número
publicado diverge. Nenhum dado real é lido.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.baseline.codes import failure_rows, load_codes
from irisauth.data import layout
from irisauth.experiments.complementar import comum
from irisauth.experiments.complementar import e1_falhas as m
from irisauth.metrics import biometric, bootstrap

RAIZ_REAL = Path(__file__).resolve().parents[1]
REGEX = r'(?<![A-Za-z_\d.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z_\d])'


# =============================================================================
# Definições 1 a 7
# =============================================================================

def test_definicoes_1_e_2_identificacao_e_estado_de_b():
    ids = np.array(["thousand/000/L/S5000L00", "thousand/000/L/S5000L07", "thousand/001/R/S5001R09"])
    ident = m.identificar(ids)
    assert list(ident["individuo"]) == ["000", "000", "001"] and list(ident["lado"]) == ["L", "L", "R"]
    assert list(ident["indice"]) == [0, 7, 9] and list(ident["olho"]) == ["000/L", "000/L", "001/R"]
    ok, ausentes = m.ok_das_imagens(["b", "a", "c"], np.array([True, False, True]), ["a", "c", "z"])
    assert list(ok) == [False, True, False] and ausentes == 1
    estado = m.estado_b(np.array([True, False, False, True]), np.array([0, 0, 1, 0]), np.array([3, 1, 2, 1]))
    assert list(estado) == [0, 1, 2, 1]


def test_definicoes_3_e_4_decisao_e_pares_em_comum():
    s = np.array([0.5, 0.4, np.nan, 0.6])
    assert list(m.erro_genuino(s, 0.5, "reject")) == [False, True, True, False]
    assert list(m.erro_genuino(s, 0.5, "omit")) == [False, True, False, False]
    assert list(m.aceite_impostor(s, 0.5)) == [True, False, False, True]
    c = m.mascarar_pares_em_comum(np.array([1.0, 2.0, 3.0]), np.array([0.1, np.nan, 0.3]))
    assert c[0] == 1.0 and np.isnan(c[1]) and c[2] == 3.0


def test_definicao_5b_limiar_recalibrado_e_o_menor_escore_observado_com_fmr_no_alvo():
    gen = np.array([0.9, 0.8, 0.35])
    imp = np.array([0.1, 0.2, 0.3, 0.4, 0.5] * 20)  # 100 impostores, 20 em cada valor
    # FMR(0.5) = 20%, FMR(0.8) = 0: o menor escore observado com FMR <= 10% é 0.8
    assert m.limiar_recalibrado(gen, imp, 0.10, "reject") == 0.8
    assert m.limiar_recalibrado(gen, imp, 0.20, "reject") == 0.5
    assert m.limiar_recalibrado(gen, imp, 0.10, "reject") == biometric.threshold_at_fmr(gen, imp, 0.10)["threshold"]


def test_pesos_taxa_ponderada_equivale_a_biometric_com_weights():
    rng = np.random.default_rng(0)
    S = 6
    n_g = 40
    g_subj = rng.integers(0, S, n_g)
    g_s = rng.random(n_g)
    lo = rng.integers(0, S - 1, 300)
    hi = np.minimum(lo + rng.integers(1, S, 300), S - 1)
    hi = np.where(hi == lo, lo + 1, hi)
    i_s = rng.random(300)
    M = bootstrap.draw_multiplicities(S, 5, 7)
    ream = m.Reamostragem(M, bloco=2)
    t = 0.6
    err = m.erro_genuino(g_s, t)
    gr = m.taxa_ponderada(np.bincount(g_subj[err], minlength=S), np.bincount(g_subj, minlength=S), ream, n_individuos=S,
                          minimo=1)
    tri = m.indice_par_de_individuos(lo, hi, S)
    acc = m.aceite_impostor(i_s, t)
    P = S * (S - 1) // 2
    gi = m.taxa_ponderada(np.bincount(tri[acc], minlength=P), np.bincount(tri, minlength=P), ream, impostores=True,
                          n_individuos=S, minimo=1)
    assert gr.valor == biometric.fnmr_at_threshold(g_s, t)
    assert gi.valor == biometric.fmr_at_threshold(i_s, t)
    for b in range(5):
        w = M[b].astype(float)
        esperado_g = biometric.fnmr_at_threshold(g_s, t, weights=w[g_subj])
        esperado_i = biometric.fmr_at_threshold(i_s, t, weights=w[lo] * w[hi])
        assert gr.replicas[b] == pytest.approx(esperado_g, abs=1e-15)
        assert gi.replicas[b] == pytest.approx(esperado_i, abs=1e-15)
    # índice dos pares de indivíduos na ordem de triu_indices
    a, b_ = np.triu_indices(S, 1)
    assert list(m.indice_par_de_individuos(a, b_, S)) == list(range(P))


def test_definicao_7_media_dos_folds_e_razao_das_medias():
    num = [m.Grandeza(0.2, np.array([0.2, 0.1])), m.Grandeza(0.6, np.array([0.6, np.nan]))]
    den = [m.Grandeza(0.1, np.array([0.1, 0.1])), m.Grandeza(0.2, np.array([0.2, 0.2]))]
    rho = m.agregar_razao(num, den)
    assert rho.valor == pytest.approx(0.4 / 0.15)           # razão das médias, não a média das razões (2,5)
    assert rho.replicas[0] == pytest.approx(0.4 / 0.15) and np.isnan(rho.replicas[1])  # réplica inválida num fold
    med = m.agregar_media(num)
    assert med.valor == pytest.approx(0.4) and np.isnan(med.replicas[1])
    sem = m.agregar_media([m.Grandeza(0.1, np.array([0.1]), com_ic=False), m.Grandeza(0.2, np.array([0.2]))])
    assert not sem.com_ic
    d = m.diferenca(num[0], den[0])
    assert d.valor == pytest.approx(0.1) and list(d.replicas) == pytest.approx([0.1, 0.0])
    assert m.regra_dos_30(29, 30) == (False, "menos de 30 indivíduos (29)") and m.regra_dos_30(30, 30)[0]
    lo, hi, nv = m.intervalo(m.Grandeza(0.5, np.array([np.nan, 1.0, 2.0, 3.0])), 0.95)
    assert nv == 3 and lo == pytest.approx(np.quantile([1, 2, 3], 0.025)) and hi == pytest.approx(np.quantile([1, 2, 3], 0.975))
    lo, hi, nv = m.intervalo(m.Grandeza(0.5, np.array([1.0, 2.0]), com_ic=False), 0.95)
    assert np.isnan(lo) and np.isnan(hi) and nv == 2


# =============================================================================
# C05.1 (definições 8 a 11)
# =============================================================================

def test_definicao_8_mensagens_normalizadas_contagens_e_exemplo():
    ok = np.array([False, False, False, True, False])
    origem = np.array(["algoritmo", "algoritmo", "validador", "", "algoritmo"])
    etapa = np.array(["eye_orientation", "eye_orientation", "encoder", "", "eye_orientation"])
    tipo = np.array(["EyeOrientationEstimationError"] * 2 + ["MaskTooSmallError", "", "EyeOrientationEstimationError"])
    msg = np.array(["E: eccentricity: 0.25. Threshold: 0.2", "E: eccentricity: 0.125. Threshold: 0.2",
                    "M: Got 512 px, min 1024 px.", "", "E: eccentricity: 0.25. Threshold: 0.2"])
    linhas = m.tabela_mensagens("interval", ok, origem, etapa, tipo, msg, REGEX, "<n>")
    assert [r["n"] for r in linhas] == [3, 1]
    assert linhas[0]["mensagem_normalizada"] == "E: eccentricity: <n>. Threshold: <n>"
    assert linhas[0]["n_mensagens_exatas"] == 2
    assert linhas[0]["mensagem_exemplo"] == "E: eccentricity: 0.125. Threshold: 0.2"   # menor em ordem lexicográfica
    assert linhas[0]["taxa"] == 3 / 5 and linhas[1]["mensagem_normalizada"] == "M: Got <n> px, min <n> px."
    assert m.normalizar_mensagem("OpenCV(4.5.0) -1.5e-3 a1 12px", REGEX, "<n>") == "OpenCV(<n>.0) <n> a1 12px"


def test_definicao_9_por_indice_e_por_lado():
    indice = np.array([0, 0, 1, 1, 1])
    ok = np.array([True, False, False, False, True])
    origem = np.array(["", "validador", "algoritmo", "algoritmo", ""])
    lote = np.array([True, True, False, True, False])
    t = m.tabela_por_indice("thousand", indice, ok, origem, lote)
    assert t[0] == {"base": "thousand", "indice": 0, "n_imagens": 2, "n_falhas": 1, "taxa": 0.5, "n_algoritmo": 0,
                    "n_validador": 1, "n_lote_piloto": 1}
    assert t[1]["n_falhas"] == 2 and t[1]["n_algoritmo"] == 2 and t[1]["n_lote_piloto"] == 1
    assert m.tabela_por_indice("lamp", indice, ok, origem)[0]["n_lote_piloto"] is None
    lados = m.tabela_por_lado("x", np.array(["L", "R", "L", "R", "R"]), ok)
    assert lados == [{"base": "x", "lado": "L", "n_imagens": 2, "n_falhas": 1, "taxa": 0.5},
                     {"base": "x", "lado": "R", "n_imagens": 3, "n_falhas": 2, "taxa": 2 / 3}]


def test_definicao_10_histograma_concentracao_e_kappa():
    # olhos: c0 com 3 imagens (2 falhas), c1 com 3 (1 falha), c2 com 2 (2 falhas: todas)
    cod_olho = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    falha = np.array([1, 1, 0, 1, 0, 0, 1, 1], dtype=bool)
    hist = m.histograma_unidades("b", "olho", cod_olho, falha)
    contagem = {(r["n_imagens_da_unidade"], r["k"]): r["n_unidades"] for r in hist}
    assert contagem == {(2, 0): 0, (2, 1): 0, (2, 2): 1, (3, 0): 0, (3, 1): 1, (3, 2): 1}
    cod_ind = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    est = m.estatisticas_falhas(falha, cod_ind, 4, cod_olho, 3, [0.25, 0.5])
    # indivíduos (I = 4): [3, 2, 0, 0] → S(25%) = 3/5 (⌈0,25·4⌉ = 1), S(50%) = 5/5
    assert est["parcela_topo_0.25"] == pytest.approx(3 / 5) and est["parcela_topo_0.50"] == 1.0
    assert est["n50"] == 1.0 and est["olhos_com_falha"] == 3.0 and est["olhos_todas_sem_template"] == 1.0
    # κ = Σ f(f−1) / Σ f(n−1) = (2 + 0 + 2) / (2·2 + 1·2 + 2·1) = 4/8
    assert est["concordancia_no_olho"] == pytest.approx(0.5)
    assert m.parcela_topo(np.array([1, 1, 1]), 0.1) == pytest.approx(1 / 3)   # ⌈0,1·3⌉ = 1
    assert m.n50(np.array([1, 1, 1, 1])) == 2.0 and np.isnan(m.n50(np.zeros(3)))


def test_definicao_11_permutacao_estratificada_conserva_totais_e_e_reprodutivel():
    ids = np.array([f"t/{i:03d}/L/S{i:03d}L0{f}" for i in range(6) for f in range(3)])
    estrato = np.array([int(x[-1]) for x in ids])
    falha = np.zeros(ids.size)
    falha[[0, 4, 5, 8, 17]] = 1
    estratos = m.estratos_de_permutacao(ids[::-1].copy(), estrato[::-1].copy())  # ordem de image_id dentro do estrato
    assert [list(estrato[::-1][e]) for e in estratos] == [[0] * 6, [1] * 6, [2] * 6]
    a = m.permutar(falha[::-1].copy(), estratos, np.random.default_rng(3))
    b = m.permutar(falha[::-1].copy(), estratos, np.random.default_rng(3))
    assert np.array_equal(a, b)
    assert m.violacoes_de_total(falha[::-1].copy(), a, estratos) == 0
    # o mesmo algoritmo escrito à mão: em cada estrato, rótulos_do_estrato[rng.permutation(n)]
    rng = np.random.default_rng(3)
    manual = falha[::-1].copy()
    for e in estratos:
        manual[e] = falha[::-1][e][rng.permutation(e.size)]
    assert np.array_equal(a, manual)
    # sem estrato: a base inteira, em ordem de image_id
    um = m.estratos_de_permutacao(ids, None)
    assert len(um) == 1 and list(ids[um[0]]) == sorted(ids)
    perm, viol = m.referencia_permutacao_falhas(falha.astype(bool), um, np.random.default_rng(0), 20,
                                                np.arange(ids.size) // 3, 6, np.arange(ids.size) // 3, 6, 0.10)
    assert viol == 0 and perm["parcela"].shape == (20,)
    assert m.percentis_referencia(np.arange(101.0), [2.5, 50, 97.5]) == [2.5, 50.0, 97.5]
    assert m.posicao_na_faixa(5, 1, 4) == "acima" and m.posicao_na_faixa(0.5, 1, 4) == "abaixo"
    assert m.posicao_na_faixa(2, 1, 4) == "dentro" and m.posicao_na_faixa(2, None, 4) == "sem_referencia"


# =============================================================================
# C05.2 (definições 12 a 14)
# =============================================================================

def test_definicao_12_campos_de_qualidade_nas_sobreviventes():
    indice = np.array([0, 0, 0, 1, 1])
    ok = np.array([True, True, False, True, False])
    campos = {"sharpness": np.array([1.0, 3.0, 7.0, np.nan, 2.0], dtype=np.float32)}
    t = m.tabela_qualidade("thousand", indice, ok, campos, True, [0.25, 0.5, 0.75])
    assert t[0]["n_com_template"] == 2 and t[0]["n_finitos"] == 2 and t[0]["mediana"] == 2.0
    assert t[0]["q25"] == 1.5 and t[0]["q75"] == 2.5 and t[0]["n_falhas_com_valor"] == 1
    assert t[1]["n_finitos"] == 0 and np.isnan(t[1]["mediana"]) and t[1]["n_falhas_com_valor"] == 1
    t2 = m.tabela_qualidade("lamp", indice, ok, campos, False, [0.25, 0.5, 0.75])
    assert len(t2) == 1 and t2[0]["indice"] == "todos" and t2[0]["n_falhas_com_valor"] == 2


def test_definicao_13_medida_q_laplaciano_no_interior_da_caixa():
    caixa = (0, 19, 150, 131)
    # gradiente linear: laplaciano nulo → q = 0, e o preenchimento fora da caixa não entra
    lin = np.full((1, 150, 150), 255, dtype=np.uint8)
    lin[0, 19:131, :] = np.arange(150).astype(np.uint8)[None, :]
    assert m.medida_q(lin, caixa)[0] == 0.0
    lin[0, :19, :] = 0                                   # o que está fora da caixa não muda q
    lin[0, 131:, :] = 7
    assert m.medida_q(lin, caixa)[0] == 0.0
    # tabuleiro 0/2: L = ±8 em todo pixel interior → var = 64
    tab = np.full((1, 150, 150), 255, dtype=np.uint8)
    yy, xx = np.mgrid[0:112, 0:150]
    tab[0, 19:131, :] = (2 * ((yy + xx) % 2)).astype(np.uint8)
    assert m.medida_q(tab, caixa)[0] == pytest.approx(64.0)
    assert m.laplaciano_interior(np.zeros((112, 150))).shape == (110, 148)   # 16.280 pixels
    # mesma conta que cv2.Laplacian(ksize=1) restrito a [1:-1, 1:-1]
    import cv2

    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (3, 150, 150)).astype(np.uint8)
    q = m.medida_q(img, caixa)
    for n in range(3):
        rec = img[n].astype(np.float64)[19:131, 0:150]
        ref = np.var(cv2.Laplacian(rec, cv2.CV_64F, ksize=1)[1:-1, 1:-1], ddof=0)
        assert q[n] == pytest.approx(ref, rel=1e-12)
    # pixels fora da caixa (controle 9)
    img[0, 0, 0] = 3
    _, viol = m.calcular_q_cache(img, np.array([caixa] * 3), 2, 255)
    assert viol == 3   # as imagens aleatórias têm pixels ≠ 255 fora da caixa
    assert m.fora_da_caixa(150, 150, caixa).sum() == 150 * 150 - 112 * 150


def test_definicao_14_auc_estratificada_global_e_replicas():
    v = np.array([2.0, 1.0, 3.0, 5.0, 5.0, np.nan])
    falha = np.array([True, False, False, True, False, True])
    estrato = np.array([0, 0, 0, 1, 1, 1])
    ind = np.array([0, 1, 2, 0, 1, 2])
    # estrato 0: F = {2}, S = {1, 3} → 1 + 0; estrato 1: F = {5}, S = {5} → ½; a imagem sem valor sai
    auc_e, _, n_ind = m.auc_falha_sucesso(v, falha, ind, 3, estrato)
    assert auc_e == pytest.approx(1.5 / 3) and n_ind == 1
    auc_g, _, _ = m.auc_falha_sucesso(v, falha, ind, 3, None)
    assert auc_g == pytest.approx(3.5 / 6)   # 2 contra {1, 3, 5}: 1; 5 contra {1, 3, 5}: 2,5
    M = np.array([[1, 1, 1], [2, 0, 1], [0, 3, 0]])
    _, reps, _ = m.auc_falha_sucesso(v, falha, ind, 3, estrato, M)
    # réplica 1 (m = [2, 0, 1]): estrato 0 só o par (2 [ind 0], 3 [ind 2]) pesa 2·1, K = 0; estrato 1: S do ind 1 pesa 0
    assert reps[0] == pytest.approx(0.5) and reps[1] == pytest.approx(0.0) and np.isnan(reps[2])
    med = m.medianas_propriedades("thousand", "x", v, ~falha, np.array(["algoritmo", "", "", "validador", "", "algoritmo"]),
                                  estrato)
    d = {(r["estrato"], r["grupo"]): (r["n"], r["mediana"]) for r in med}
    assert d[("todos", "falha")] == (2, 3.5) and d[("todos", "sucesso")] == (3, 3.0)
    assert d[(0, "falha_algoritmo")] == (1, 2.0) and d[(1, "falha_validador")] == (1, 5.0)


# =============================================================================
# C05.3 a C05.6 (definições 19 a 31)
# =============================================================================

def test_definicao_20_e_23_celulas_blocos_e_faixas():
    cel = m.celulas(10)
    assert len(cel) == 45 and cel[0] == (0, 1) and cel[-1] == (8, 9) and cel == sorted(cel)
    i, j, cod = m.celula_dos_genuinos(np.array([3, 9, 2]), np.array([1, 0, 2]), 10)
    assert list(i) == [1, 0, 2] and list(j) == [3, 9, 2]
    assert cel[cod[0]] == (1, 3) and cel[cod[1]] == (0, 9) and cod[2] == -1
    blocos = [m.bloco_da_celula(a, b, [0, 4], [5, 9]) for a, b in cel]
    assert blocos.count("iniciais") == 10 and blocos.count("finais") == 10 and blocos.count("mistos") == 25
    faixas = [[1, 1], [2, 2], [3, 3], [4, 5], [6, 9]]
    assert list(m.faixa_de_distancia(np.arange(1, 10), faixas)) == [0, 1, 2, 3, 3, 4, 4, 4, 4]
    assert [m.nome_faixa(f) for f in faixas] == ["{1}", "{2}", "{3}", "{4, 5}", "{6 a 9}"]


def test_definicao_19_contraste_ajustado_pelo_par_de_indices():
    # 3 células × 2 indivíduos; a célula 2 não tem genuínos do estado 0 e sai da soma
    n0 = np.array([[10, 10], [5, 5], [0, 0]])
    e0 = np.array([[1, 1], [0, 1], [0, 0]])
    n1 = np.array([[2, 2], [1, 1], [3, 0]])
    e1 = np.array([[1, 1], [1, 1], [3, 0]])
    g, excl, inclui = m.contraste_ajustado(n0, e0, n1, e1, None)
    # célula 0: w = 4, 2/4 − 2/20 = 0,4; célula 1: w = 2, 2/2 − 1/10 = 0,9 → (4·0,4 + 2·0,9)/6
    assert g.valor == pytest.approx((4 * 0.4 + 2 * 0.9) / 6) and excl == 1 and list(inclui) == [True, True, False]
    M = np.array([[1, 1], [2, 0], [0, 2]])
    g, _, _ = m.contraste_ajustado(n0, e0, n1, e1, m.Reamostragem(M))
    assert g.replicas[0] == pytest.approx((4 * 0.4 + 2 * 0.9) / 6)
    # réplica 1 (só o indivíduo 0, peso 2): célula 0: w = 4, 2/4 − 2/20; célula 1: w = 2, 2/2 − 0/10
    assert g.replicas[1] == pytest.approx((4 * (0.5 - 0.1) + 2 * 1.0) / 6)
    # réplica 2 (só o indivíduo 1): célula 2 fica fora mesmo com massa (o conjunto é o observado)
    assert g.replicas[2] == pytest.approx((4 * (0.5 - 0.1) + 2 * (1.0 - 0.2)) / 6)


def test_definicoes_27_e_28_ordens_e_descarte():
    ids = np.array(["a", "b", "c", "d"])
    q = np.array([2.0, 1.0, 1.0, 3.0])
    ok = np.array([True, True, False, False])
    assert list(m.ordem_q(q, ids)) == [1, 2, 0, 3]          # empate (b, c) resolvido por image_id
    assert list(m.ordem_b(q, ids, ok)) == [2, 3, 1, 0]      # sem template primeiro, cada grupo em O_q
    pos = m.posicoes_na_ordem(m.ordem_b(q, ids, ok))
    chave = m.chave_de_descarte(pos, np.array([0, 0, 1, 2]), np.array([1, 2, 3, 3]))
    n = m.n_descartadas(0.5, 4)                             # r_B = 2/4
    assert n == 2 and list(chave >= n) == [True, False, False, False]   # só o par (a, b) tem as duas com template
    assert m.n_descartadas(285 / 4000, 4000) == 285 and m.n_descartadas(0.005, 4000) == 20
    assert m.n_descartadas(0.0025, 4000) == 10


def test_definicao_31_quartis_com_empates_nos_cortes():
    v = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    cortes, quartil = m.quartis_no_par(v, [0.25, 0.5, 0.75])
    assert list(cortes) == pytest.approx(np.quantile(v, [0.25, 0.5, 0.75]))
    assert list(quartil) == [1, 1, 1, 2, 3, 3, 4, 4]          # Q1 v ≤ c1 (1,0); Q2 ≤ 2,5; Q3 ≤ 4,25
    d = m.dif_abs_ln_q(np.array([np.e, 0.0]), np.array([1.0, 1e-12]), 1e-12)
    assert d[0] == pytest.approx(1.0) and d[1] == 0.0


# =============================================================================
# C05.8 (definições 33 a 35)
# =============================================================================

def test_definicao_33_alocacao_por_maiores_restos():
    publicadas = dict(enumerate([2, 2, 6, 19, 71, 175, 272, 312, 333, 364]))
    cotas = m.alocar_inspecao(publicadas, 50)
    assert [cotas[f] for f in range(10)] == [1, 1, 1, 1, 3, 6, 8, 9, 10, 10]   # controle 13
    # empate de resto: vai primeiro o índice menor
    assert m.alocar_inspecao({0: 2, 1: 2, 2: 1}, 4) == {0: 2, 1: 1, 2: 1}
    rng = np.random.default_rng(0)
    with pytest.raises(comum.ErroComplementar, match="passa"):
        m.sortear_por_indice({0: ["x"]}, {0: 2}, rng)
    s = m.sortear_por_indice({0: ["c", "a", "b"], 1: ["z", "y"]}, {0: 2, 1: 1}, np.random.default_rng(5))
    rng = np.random.default_rng(5)
    esperado0 = sorted(["a", "b", "c"][i] for i in rng.choice(3, size=2, replace=False))
    esperado1 = sorted(["y", "z"][i] for i in rng.choice(2, size=1, replace=False))
    assert s == {0: esperado0, 1: esperado1}


def test_definicao_34_lista_cega_e_definicao_35_extremos():
    falhas = {0: ["f0"], 3: ["f3a", "f3b"]}
    controles = {0: ["c0"], 3: ["c3a", "c3b"]}
    cega = m.lista_cega(falhas, controles, np.random.default_rng(42), "I")
    perm = np.random.default_rng(42).permutation(6)
    itens = ["f0", "f3a", "f3b", "c0", "c3a", "c3b"]
    assert [r["image_id"] for r in cega] == [itens[j] for j in perm]
    assert [r["codigo"] for r in cega] == ["I001", "I002", "I003", "I004", "I005", "I006"]
    linhas = [{"fold": 1, "image_id_a": "a", "image_id_b": "b", "margem": 0.2},
              {"fold": 0, "image_id_a": "z", "image_id_b": "b", "margem": 0.2},
              {"fold": 0, "image_id_a": "a", "image_id_b": "c", "margem": 0.2},
              {"fold": 0, "image_id_a": "a", "image_id_b": "b", "margem": 0.3}]
    ordem = m.ordenar_extremos(linhas, 3)
    assert [(r["margem"], r["fold"], r["image_id_a"], r["image_id_b"]) for r in ordem] == [
        (0.3, 0, "a", "b"), (0.2, 0, "a", "c"), (0.2, 0, "z", "b")]


# =============================================================================
# Ponta a ponta com um projeto fabricado
# =============================================================================

S_TH = 64                      # indivíduos do Thousand fabricado (2 folds de 32)
FALHAS_POR_INDICE = [1, 1, 2, 3, 5, 8, 10, 12, 14, 16]
ALOCACAO_20 = [1, 1, 1, 1, 2, 2, 3, 3, 3, 3]
CAMPOS = ["sharpness", "occlusion90", "occlusion30", "offgaze", "pupil_iris_ratio", "mask_fraction"]
MSG_VET = "VectorizationError: _find_class_contours: Number of contours must be equal to 1."


def _gravar_csv(path: Path, linhas: list[dict], colunas: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=colunas)
        w.writeheader()
        for r in linhas:
            w.writerow({c: r.get(c, "") for c in colunas})


def _base_fabricada(nome: str, prefixo: str, imagens_por_olho, rng, falhas_idx=None):
    ids = []
    for s, ns in enumerate(imagens_por_olho, start=1 if nome != "thousand" else 0):
        for lado, n in zip("LR", ns):
            inicio = 0 if nome == "thousand" else 1
            for f in range(inicio, inicio + n):
                ids.append(f"{nome}/{s:03d}/{lado}/S{prefixo}{s:03d}{lado}{f:02d}")
    ids = np.array(sorted(ids))
    n = ids.size
    ok = np.ones(n, dtype=bool)
    if falhas_idx is None:
        falhas_idx = rng.choice(n, size=max(3, n // 25), replace=False)
    ok[falhas_idx] = False
    origem = np.full(n, "", dtype=object)
    etapa = np.full(n, "", dtype=object)
    tipo = np.full(n, "", dtype=object)
    msg = np.full(n, "", dtype=object)
    for c, i in enumerate(np.flatnonzero(~ok)):
        if c % 5 == 4:
            origem[i], etapa[i], tipo[i] = "validador", "encoder", "MaskTooSmallError"
            msg[i] = f"MaskTooSmallError: Valid mask codes size is too small: Got {500 + c} px, min 1024 px."
        elif nome == "interval":
            origem[i], etapa[i], tipo[i] = "algoritmo", "eye_orientation", "EyeOrientationEstimationError"
            msg[i] = f"EyeOrientationEstimationError: Computed eccentricity: {0.01 * c:.3f}. Threshold: 0.2"
        else:
            origem[i], etapa[i], tipo[i] = "algoritmo", "vectorization", "VectorizationError"
            msg[i] = MSG_VET
    qualidade = {}
    for campo in CAMPOS:
        v = rng.random(n).astype(np.float32)
        v[~ok] = np.nan
        if campo == "sharpness":
            v[(~ok) & (tipo == "MaskTooSmallError")] = 0.5
        qualidade[campo] = v
    return ids, ok, origem.astype(str), etapa.astype(str), tipo.astype(str), msg.astype(str), qualidade


def _gravar_codes(raiz: Path, nome: str, dados, meta_extra: dict) -> Path:
    ids, ok, origem, etapa, tipo, msg, qualidade = dados
    pasta = raiz / "artifacts" / "full" / "openiris" / nome
    pasta.mkdir(parents=True, exist_ok=True)
    n = ids.size
    meta = {"n_images": int(n), "n_failed": int((~ok).sum()), "fingerprint": "f1e2d3c4b5a69788",
            "images_processed_this_run": int(n), **meta_extra}
    np.savez(pasta / "codes.npz", image_ids=ids, ok=ok, iris_codes=np.zeros((n, 2), np.uint8),
             mask_codes=np.zeros((n, 2), np.uint8), code_shape=np.array([1, 2, 1, 2], np.int32), error=msg,
             error_type=tipo, error_stage=etapa, error_kind=origem, extract_ms=np.ones(n, np.float32),
             read_ms=np.ones(n, np.float32), iris_code_version=np.array("v0.1"), meta=np.array(json.dumps(meta)),
             **qualidade)
    falha = ~ok
    _gravar_csv(pasta / "failures.csv", [{"image_id": i, "error_kind": o, "error_stage": e, "error_type": t, "error": mm}
                                         for i, o, e, t, mm in zip(ids[falha], origem[falha], etapa[falha], tipo[falha],
                                                                   msg[falha])],
                ["image_id", "error_kind", "error_stage", "error_type", "error"])
    return pasta / "codes.npz"


def _escrever_escores(path: Path, score: np.ndarray, sistema: str, pairset: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, score=score.astype(np.float32), system=np.array(sistema), pairset=np.array(pairset),
             meta=np.array(json.dumps({"system": sistema, "pairset": pairset})))


def construir_projeto(tmp_path: Path) -> tuple[Path, Path]:
    """Projeto em miniatura com todas as entradas do C05; devolve ``(raiz, configs/teste.yaml)``."""
    rng = np.random.default_rng(20261119)
    raiz = tmp_path / "proj"
    (raiz / "configs").mkdir(parents=True)
    shutil.copy(RAIZ_REAL / "configs" / "base.yaml", raiz / "configs" / "base.yaml")
    base_real = yaml.safe_load((RAIZ_REAL / "configs" / "base.yaml").read_text(encoding="utf-8"))
    sementes_fold = list(base_real["protocol"]["fold_seeds"])[:2]
    (raiz / "configs" / "teste.yaml").write_text(yaml.safe_dump({
        "_base_": "base.yaml", "profile": "teste", "project_root": str(raiz),
        "paths": {"raw": "data/raw", "manifests": "data/manifests", "splits": "data/splits", "pairs": "data/pairs",
                  "artifacts": "artifacts/full", "results": "results/full"},
        "protocol": {"cv": {**base_real["protocol"]["cv"], "n_folds": 2}, "folds": [0, 1], "fold_seeds": sementes_fold},
    }, allow_unicode=True), encoding="utf-8")
    # ---- Thousand: falhas por índice fixadas, mais mensagens do validador ----
    ids_th = np.array(sorted(f"thousand/{s:03d}/{lado}/S5{s:03d}{lado}{f:02d}" for s in range(S_TH) for lado in "LR"
                             for f in range(10)))
    indice_th = np.array([int(i[-2:]) for i in ids_th])
    falhas_idx = np.concatenate([rng.choice(np.flatnonzero(indice_th == f), size=n, replace=False)
                                 for f, n in enumerate(FALHAS_POR_INDICE)])
    dados_th = _base_fabricada("thousand", "5", [(10, 10)] * S_TH, rng, falhas_idx)
    assert np.array_equal(dados_th[0], ids_th)
    # manifesto e cache 150 × 150 (conteúdo nas linhas 19 a 130)
    man = [{"image_id": i, "dataset": "thousand", "subject_id": i.split("/")[1], "eye": i.split("/")[2],
            "class_id": "x", "rel_path": "x.jpg", "width": 640, "height": 480, "content_sha256": "0"} for i in ids_th]
    man_path = raiz / "data" / "manifests" / "thousand.csv"
    _gravar_csv(man_path, man, list(man[0]))
    sha_man = comum.sha256_arquivo(man_path)
    n_th = ids_th.size
    cache = np.full((n_th, 150, 150), 255, dtype=np.uint8)
    amp = rng.integers(2, 60, n_th)
    cache[:, 19:131, :] = (100 + rng.random((n_th, 112, 150)) * amp[:, None, None]).astype(np.uint8)
    pasta_cache = raiz / "artifacts" / "full" / "cache"
    pasta_cache.mkdir(parents=True)
    np.save(pasta_cache / "thousand_150x150_pad255.npy", cache)
    sha_npy = comum.sha256_arquivo(pasta_cache / "thousand_150x150_pad255.npy")
    (pasta_cache / "thousand_150x150_pad255.json").write_text(json.dumps({
        "format": 2, "dataset": "thousand", "n_images": int(n_th), "height": 150, "width": 150, "pad_value": 255,
        "dtype": "uint8", "npy_sha256": sha_npy, "manifest_sha256": sha_man, "opencv_version": "x", "canary_rows": [],
        "image_ids": list(ids_th)}), encoding="utf-8")
    _gravar_codes(raiz, "thousand", dados_th, {"manifest_sha256": sha_man, "images_processed_this_run": int(n_th - 200)})
    ok_th = dados_th[1]
    pasta_th = raiz / "artifacts" / "full" / "openiris" / "thousand"
    (pasta_th / "shards").mkdir()
    np.savez(pasta_th / "shards" / "shard_000000_000200.npz", image_ids=ids_th[:200], ok=ok_th[:200],
             fingerprint=np.array("f1e2d3c4b5a69788"))
    log_linhas = [f"linha {n}" for n in range(1, 31)]
    log_linhas[0] = "INFO openiris_extract: 2000 imagens | 10 shards (10 a processar, 0 imagens reaproveitadas)"
    log_linhas[15] = log_linhas[23] = "INFO openiris_extract: 20000 imagens | 100 shards (99 a processar, 200 imagens reaproveitadas)"
    (pasta_th / "extract.log").write_text("\n".join(log_linhas) + "\n", encoding="utf-8")
    # ---- Interval e Lamp ----
    ni = [(int(a), int(b)) for a, b in rng.integers(1, 9, (12, 2))]
    nl = [(int(a), int(b)) for a, b in rng.integers(8, 13, (14, 2))]
    dados_in = _base_fabricada("interval", "1", ni, rng)
    dados_la = _base_fabricada("lamp", "2", nl, rng)
    _gravar_codes(raiz, "interval", dados_in, {})
    _gravar_codes(raiz, "lamp", dados_la, {})
    todas = {"thousand": dados_th, "interval": dados_in, "lamp": dados_la}
    # ---- image_props.csv e manifesto das conferências ----
    props = []
    for b, d in todas.items():
        for i, okk, t in zip(d[0], d[1], d[4]):
            props.append({"image_id": i, "dataset": b, "subject": i.split("/")[1], "eye": i.split("/")[2],
                          "frame": int(i[-2:]), "w": 640, "h": 480, "bytes": int(rng.integers(20000, 30000)),
                          "mean": rng.random() * 100, "std": rng.random() * 30 + (0 if okk else 5),
                          "center_mean": rng.random() * 100, "sat": rng.random() * 1e-3, "dark": rng.random() * 0.02,
                          "lapvar": rng.random() * 60, "ok": "True" if okk else "False", "error_type": "" if okk else t})
    props_path = raiz / "docs" / "registros" / "conferencias" / "e1_20261117" / "image_props.csv"
    _gravar_csv(props_path, props, list(props[0]))
    sha_props = comum.sha256_arquivo(props_path)
    linhas_man = [f"{'0' * 64}  docs/registros/outro_{n}.txt" for n in range(1, 13)]
    linhas_man.append(f"{sha_props}  docs/registros/conferencias/e1_20261117/image_props.csv")
    (raiz / "docs" / "registros" / "conferencias" / "MANIFESTO_SHA256.txt").write_text("\n".join(linhas_man) + "\n",
                                                                                         encoding="utf-8")
    # ---- contouring.py (só texto, com as linhas citadas nas posições do pacote) ----
    cont = [f"# linha {n}" for n in range(1, 131)]
    cont[12] = "def filter_polygon_areas("
    cont[13] = "    polygons: List[np.ndarray], rel_tr: NonNegativeFloat = 0.03, abs_tr: NonNegativeFloat = 0.0"
    cont[31] = "        if area > abs_tr and area_factor > rel_tr"
    cont[115] = "        if len(contours) != 1:"
    cont[116] = '            raise VectorizationError("_find_class_contours: Number of contours must be equal to 1.")'
    p_cont = raiz / ".venv-openiris" / "lib" / "python3.10" / "site-packages" / "iris" / "nodes" / "vectorization"
    p_cont.mkdir(parents=True)
    (p_cont / "contouring.py").write_text("\n".join(cont) + "\n", encoding="utf-8")
    # ---- pares, escores, limiares e tabelas publicadas ----
    sujeitos = np.array([i.split("/")[1] for i in ids_th])
    met, fe, boot, vmet, vboot = [], [], [], [], []
    seeds = bootstrap.fold_bootstrap_seeds(20261215, 2)
    por_fold_f16: dict = {}
    por_fold_r50: dict = {}
    contagens = {"n_gen": [], "sem_tpl": [], "gsem": [], "isem": []}
    for k in (0, 1):
        subj = sorted(set(sujeitos))[32 * k:32 * (k + 1)]
        ids = ids_th[np.isin(sujeitos, subj)]
        ok_f = ok_th[np.isin(sujeitos, subj)]
        cls = np.array([i.rsplit("/", 1)[0] for i in ids])
        sj = np.array([i.split("/")[1] for i in ids])
        a, b = np.triu_indices(ids.size, 1)
        gen = cls[a] == cls[b]
        imp = sj[a] != sj[b]
        keep = gen | imp
        a, b, gen = a[keep], b[keep], gen[keep]
        label = gen.astype(np.int8)
        subjects = np.array(subj)
        subj_a = np.searchsorted(subjects, sj[a]).astype(np.int32)
        subj_b = np.searchsorted(subjects, sj[b]).astype(np.int32)
        nome = f"thousand_test_fold{k}"
        pasta_p = raiz / "data" / "pairs"
        pasta_p.mkdir(parents=True, exist_ok=True)
        np.savez(pasta_p / f"{nome}.npz", image_ids=ids, idx_a=a.astype(np.int32), idx_b=b.astype(np.int32), label=label,
                 subjects=subjects, subj_a=subj_a, subj_b=subj_b,
                 meta=np.array(json.dumps({"identical_rule": layout.IDENTICAL_RULE})))
        f_img = np.array([int(i[-2:]) for i in ids])
        d = np.abs(f_img[a] - f_img[b])
        falha_par = (~ok_f[a]).astype(int) + (~ok_f[b]).astype(int)
        n = label.size
        A = np.where(gen, 0.75 - 0.02 * d - 0.05 * falha_par + 0.08 * rng.standard_normal(n), 0.1 + 0.1 * rng.standard_normal(n))
        Rr = np.where(gen, 0.7 - 0.015 * d + 0.08 * rng.standard_normal(n), 0.1 + 0.1 * rng.standard_normal(n))
        B = np.where(gen, 0.8 + 0.05 * rng.standard_normal(n), 0.3 + 0.05 * rng.standard_normal(n))
        B[falha_par > 0] = np.nan
        A, Rr, B = (x.astype(np.float32).astype(np.float64) for x in (A, Rr, B))
        e1 = raiz / "artifacts" / "full" / "e1" / f"fold{k}"
        e1v = raiz / "artifacts" / "full" / "e1_variantes" / "resnet50" / f"fold{k}"
        _escrever_escores(e1 / f"scores_cnn_{nome}.npz", A, "cnn", nome)
        _escrever_escores(e1 / f"scores_openiris_{nome}.npz", B, "openiris", nome)
        _escrever_escores(e1v / f"scores_resnet50_{nome}.npz", Rr, "resnet50", nome)
        for pasta in (e1, e1v):
            (pasta / "model_meta.json").write_text(json.dumps({"thresholds": {"eer": 0.30, "fmr_0.01": 0.333,
                                                                              "fmr_0.001": 0.41}}), encoding="utf-8")
        gs, is_ = A[gen], A[~gen]
        n_gen, n_imp = int(gen.sum()), int((~gen).sum())
        for sistema, s in (("cnn", A), ("openiris", B)):
            for pol in (("reject",) if sistema == "cnn" else ("reject", "omit")):
                gsis, isis = s[gen], s[~gen]
                met.append({"fold": k, "dataset": "thousand", "system": sistema, "nan_policy": pol, "metric": "eer",
                            "value": repr(biometric.eer(gsis, isis, pol)), "n_genuine": n_gen, "n_impostor": n_imp})
                for alvo in (0.01, 0.001):
                    met.append({"fold": k, "dataset": "thousand", "system": sistema, "nan_policy": pol,
                                "metric": bootstrap.fnmr_at_fmr_name(alvo),
                                "value": repr(biometric.fnmr_at_fmr(gsis, isis, alvo, pol)), "n_genuine": n_gen,
                                "n_impostor": n_imp})
        semB = np.isnan(B)
        sem_tpl = int((~ok_f).sum())
        contagens["n_gen"].append(n_gen)
        contagens["sem_tpl"].append(sem_tpl)
        contagens["gsem"].append(int((gen & semB).sum()))
        contagens["isem"].append(int((~gen & semB).sum()))
        fe.append({"fold": k, "dataset": "thousand", "pairset": nome, "system": "cnn", "n_images": ids.size,
                   "n_images_without_template": 0, "n_genuine_not_compared": 0, "n_impostor_not_compared": 0})
        fe.append({"fold": k, "dataset": "thousand", "pairset": nome, "system": "openiris", "n_images": ids.size,
                   "n_images_without_template": sem_tpl, "n_genuine_not_compared": contagens["gsem"][-1],
                   "n_impostor_not_compared": contagens["isem"][-1]})
        kw = dict(metrics=("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001"), n_boot=40, seed=seeds[k], n_subjects=32)
        adj = gen & (d == 1)
        nadj = gen & (d >= 2)
        miss = np.isnan(B)
        ca = np.where(miss, np.nan, A)
        res = {
            "frame_gap_adjacent": bootstrap.paired_bootstrap(A[adj | ~gen], B[adj | ~gen], label[adj | ~gen],
                                                             subj_a[adj | ~gen], subj_b[adj | ~gen], nan_policy="reject", **kw),
            "frame_gap_non_adjacent": bootstrap.paired_bootstrap(A[nadj | ~gen], B[nadj | ~gen], label[nadj | ~gen],
                                                                 subj_a[nadj | ~gen], subj_b[nadj | ~gen],
                                                                 nan_policy="reject", **kw),
            "common": bootstrap.paired_bootstrap(ca, B, label, subj_a, subj_b, nan_policy="omit", **kw),
        }
        por_fold_f16[k] = res
        r50 = bootstrap.paired_bootstrap(Rr, A, label, subj_a, subj_b, nan_policy="reject", metrics=("eer",), n_boot=40,
                                         seed=seeds[k], n_subjects=32)
        por_fold_r50[k] = r50
        vmet.append({"variant": "resnet50", "fold": k, "dataset": "thousand", "nan_policy": "reject", "metric": "eer",
                     "value": repr(biometric.eer(Rr[gen], Rr[~gen]))})
        del gs, is_
    agg = {an: bootstrap.aggregate_folds({k: por_fold_f16[k][an] for k in (0, 1)}, n_folds=2)
           for an in ("frame_gap_adjacent", "frame_gap_non_adjacent", "common")}
    for an in ("frame_gap_adjacent", "frame_gap_non_adjacent", "common"):
        pol = "omit" if an == "common" else "reject"
        for escopo, fonte in [(f"fold{k}", por_fold_f16[k][an]) for k in (0, 1)] + [("aggregate", agg[an])]:
            for grupo in ("a", "b"):
                ests = (fonte.a if grupo == "a" else fonte.b) if escopo != "aggregate" else fonte.groups[grupo]
                for met_nome, est in ests.items():
                    boot.append({"scope": escopo, "dataset": "thousand", "analysis": an, "nan_policy": pol, "group": grupo,
                                 "metric": met_nome, "estimate": repr(est.estimate), "ci_low": repr(est.ci_low),
                                 "ci_high": repr(est.ci_high), "n_valid": est.n_valid,
                                 "bootstrap_seed": seeds[int(escopo[-1])] if escopo != "aggregate" else ""})
    for k in (0, 1):   # linhas do modo conjunto: a semente é a conjunta, não a do fold (o controle 7 as ignora)
        boot.append({"scope": f"fold{k}", "dataset": "thousand", "analysis": "joint", "nan_policy": "reject", "group": "a",
                     "metric": "eer", "estimate": "0.1", "ci_low": "0.0", "ci_high": "0.2", "n_valid": 40,
                     "bootstrap_seed": 999})
    agg_r = bootstrap.aggregate_folds(por_fold_r50, n_folds=2)
    for escopo, est in [(f"fold{k}", por_fold_r50[k].a["eer"]) for k in (0, 1)] + [("aggregate", agg_r.a["eer"])]:
        vboot.append({"variant": "resnet50", "scope": escopo, "dataset": "thousand", "comparison": "vs_cnn",
                      "nan_policy": "reject", "group": "a", "metric": "eer", "estimate": repr(est.estimate),
                      "ci_low": repr(est.ci_low), "ci_high": repr(est.ci_high), "n_valid": est.n_valid})
    csvs = raiz / "results" / "full" / "e1" / "csv"
    _gravar_csv(csvs / "metricas_por_fold.csv", met, ["fold", "dataset", "system", "nan_policy", "metric", "value",
                                                      "n_genuine", "n_impostor"])
    _gravar_csv(csvs / "falhas_extracao.csv", fe, ["fold", "dataset", "pairset", "system", "n_images",
                                                   "n_images_without_template", "n_genuine_not_compared",
                                                   "n_impostor_not_compared"])
    _gravar_csv(csvs / "bootstrap.csv", boot, ["scope", "dataset", "analysis", "nan_policy", "group", "metric", "estimate",
                                               "ci_low", "ci_high", "n_valid", "bootstrap_seed"])
    _gravar_csv(csvs / "exploratorio_variantes_metricas.csv", vmet, ["variant", "fold", "dataset", "nan_policy", "metric",
                                                                     "value"])
    _gravar_csv(csvs / "exploratorio_variantes_bootstrap.csv", vboot, ["variant", "scope", "dataset", "comparison",
                                                                       "nan_policy", "group", "metric", "estimate", "ci_low",
                                                                       "ci_high", "n_valid"])
    linhas_falhas = [r for b in ("thousand", "interval", "lamp")
                     for r in failure_rows(load_codes(raiz / "artifacts" / "full" / "openiris" / b / "codes.npz"), b)]
    _gravar_csv(raiz / "results" / "full" / "baseline" / "falhas_openiris.csv",
                [{**r, "rate": repr(r["rate"])} for r in linhas_falhas],
                ["system", "dataset", "reason", "kind", "stage", "n_images", "count", "rate"])
    # ---- seção e1_falhas: a real, com os valores fixados trocados pelos do projeto fabricado ----
    p = yaml.safe_load((RAIZ_REAL / "configs" / "complementar.yaml").read_text(encoding="utf-8"))["e1_falhas"]
    c = p["controles"]
    c["falhas_publicadas_linhas"] = [2, 1 + len(linhas_falhas)]
    c["cache_npy_sha256"] = sha_npy
    c["manifesto_thousand_sha256"] = sha_man
    c["image_props_sha256"] = sha_props
    c["image_props_linhas"] = len(props)
    c["n_genuinos_por_fold"] = contagens["n_gen"]
    c["n_impostores_por_fold"] = n_imp
    c["imagens_sem_template_por_fold"] = contagens["sem_tpl"]
    c["genuinos_sem_comparacao_por_fold"] = contagens["gsem"]
    c["impostores_sem_comparacao_por_fold"] = contagens["isem"]
    c["falhas_extracao_linhas"] = [3, 5]
    c["n_falhas_por_base"] = {b: int((~d[1]).sum()) for b, d in todas.items()}
    c["lote_piloto_fingerprint"] = "f1e2d3c4b5a69788"
    c["lote_piloto_imagens_processadas_na_extracao"] = int(n_th - 200)

    def estrutura(d, inicio, fim, extra=None):
        ids = d[0]
        out = {"n_imagens": int(ids.size), "n_individuos": len({i.split("/")[1] for i in ids}),
               "n_olhos": len({i.rsplit("/", 1)[0] for i in ids}), "indices": [inicio, fim]}
        out.update(extra or {})
        return out

    c["estrutura_bases"] = {
        "thousand": estrutura(dados_th, 0, 9, {"imagens_por_indice": 2 * S_TH, "imagens_por_olho": 10}),
        "interval": estrutura(dados_in, 1, int(max(int(i[-2:]) for i in dados_in[0]))),
        "lamp": estrutura(dados_la, 1, int(max(int(i[-2:]) for i in dados_la[0]))),
    }
    p["folds"] = [0, 1]
    p["bootstrap"]["n_boot"] = 40
    p["bootstrap"]["sementes_por_fold_esperadas"] = [int(s) for s in seeds]
    p["bootstrap"]["n_individuos_por_fold"] = 32
    p["taxonomia"]["n_permutacoes"] = 30
    p["concentracao_A"]["n_permutacoes"] = 30
    p["inspecao"].update(n_falhas=20, n_controles=20, alocacao_esperada=ALOCACAO_20, n_extremos_por_tipo=5)
    p["descarte"]["n_imagens_por_fold"] = 32 * 20
    (raiz / "configs" / "complementar.yaml").write_text(yaml.safe_dump({"e1_falhas": p}, allow_unicode=True),
                                                        encoding="utf-8")
    return raiz, raiz / "configs" / "teste.yaml"


def _arquivos(raiz: Path) -> set[str]:
    return {str(x.relative_to(raiz)) for x in raiz.rglob("*") if x.is_file()}


@pytest.fixture(scope="module")
def execucao_fabricada(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c05")
    raiz, cfg = construir_projeto(tmp)
    antes = _arquivos(raiz)
    rasc = tmp / "rascunho"
    mp = pytest.MonkeyPatch()
    mp.setenv("IRISAUTH_DEBUG", "1")
    try:
        assert m.main(["--config", str(cfg), "--rascunho", str(rasc)]) == 0
    finally:
        mp.undo()
    return {"raiz": raiz, "cfg": cfg, "rasc": rasc / "e1_falhas", "antes": antes, "tmp": tmp}


def _ler(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_ponta_a_ponta_controles_passam_e_saidas_existem(execucao_fabricada):
    pasta = execucao_fabricada["rasc"]
    proc = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is True and proc["oficial"] is False
    assert all(c["ok"] for c in proc["controles_de_regressao"])
    nomes = {c["nome"].split(":")[0] for c in proc["controles_de_regressao"]}
    for n in range(1, 14):
        assert f"controle {n}" in nomes, f"controle {n} não rodou"
    p = yaml.safe_load((execucao_fabricada["raiz"] / "configs" / "complementar.yaml").read_text(encoding="utf-8"))["e1_falhas"]
    for chave, nome in p["saidas"].items():
        if chave == "pasta":
            continue
        if chave == "figuras":
            for fig in nome:
                assert (pasta / fig).is_file()
        elif chave.startswith("inspecao"):
            assert (pasta / "inspecao" / nome).is_file()
        else:
            assert (pasta / nome).is_file(), nome
    assert (pasta / "artefatos" / "qualidade_q_thousand.npz").is_file()
    # rótulo em toda tabela, no relatório e no resumo
    for csv_path in pasta.rglob("*.csv"):
        linhas = _ler(csv_path)
        assert linhas and all(comum.ROTULO in r["rotulo"] for r in linhas), csv_path.name
    texto = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert comum.ROTULO in texto and "R14" in texto and m.FRASES_FIXAS["a"] in texto
    nota = (pasta / "nota_baseline_openiris_rascunho.md").read_text(encoding="utf-8")
    assert m.FRASE_OCULOS in nota.lower() or m.FRASE_OCULOS[1:] in nota
    assert m.MARCA_NAO_CONFERIDO in nota and "rel_tr: NonNegativeFloat = 0.03" in nota
    # definição 32: decomposição por índice (item 9) nas três bases
    assert all(f"{nome} (índices" in nota for nome in ("Thousand", "Interval", "Lamp"))
    resumo = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    assert sorted(resumo["resultados_principais"]) == sorted(f"R{n}" for n in range(1, 15))
    assert resumo["alocacao_inspecao"] == ALOCACAO_20 and resumo["n_intervalos"] > 0
    assert set(resumo["r_B"]["por_fold"]) == {"0", "1"}


def test_ponta_a_ponta_nada_gravado_fora_da_pasta_do_bloco(execucao_fabricada):
    raiz = execucao_fabricada["raiz"]
    assert _arquivos(raiz) == execucao_fabricada["antes"]          # nenhuma escrita no projeto
    assert not (raiz / "results" / "full" / "complementar").exists()
    assert not (raiz / "artifacts" / "full" / "complementar").exists()
    tmp = execucao_fabricada["tmp"]
    novos = {x for x in tmp.rglob("*") if x.is_file() and not str(x).startswith(str(raiz))}
    assert novos and all(str(x).startswith(str(execucao_fabricada["rasc"])) for x in novos)
    # o módulo não grava imagem
    assert not [x for x in novos if x.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]


def test_ponta_a_ponta_numeros_conferem_com_contas_independentes(execucao_fabricada):
    pasta = execucao_fabricada["rasc"]
    raiz = execucao_fabricada["raiz"]
    # definição 9: falhas por índice do Thousand = as fabricadas
    por_indice = [r for r in _ler(pasta / "falhas_por_indice.csv") if r["base"] == "thousand"]
    assert [int(r["n_falhas"]) for r in por_indice] == FALHAS_POR_INDICE
    # definição 13: q gravado = conta direta no cache fabricado
    with np.load(pasta / "artefatos" / "qualidade_q_thousand.npz", allow_pickle=False) as d:
        q = d["q"]
    cache = np.load(raiz / "artifacts" / "full" / "cache" / "thousand_150x150_pad255.npy")
    assert np.array_equal(q, m.medida_q(cache, (0, 19, 150, 131)))
    # definição 16: FNMR de A por estado no limiar a priori = conta direta nos pares do fold 0
    linhas = [r for r in _ler(pasta / "erros_A_por_estado_B.csv") if r["fold"] == "0" and r["sistema"] == "cnn"
              and r["limiar"] == "fmr_0.001" and r["tipo_par"] == "genuino"]
    with np.load(raiz / "data" / "pairs" / "thousand_test_fold0.npz", allow_pickle=False) as d:
        ids, a, b, label = d["image_ids"], d["idx_a"], d["idx_b"], d["label"]
    with np.load(raiz / "artifacts" / "full" / "e1" / "fold0" / "scores_cnn_thousand_test_fold0.npz") as d:
        A = d["score"].astype(np.float64)
    codes = load_codes(raiz / "artifacts" / "full" / "openiris" / "thousand" / "codes.npz")
    ok = dict(zip(codes.image_ids, codes.ok))
    falha = np.array([not ok[i] for i in ids])
    estado = falha[a].astype(int) + falha[b].astype(int)
    gen = label == 1
    for r in linhas:
        sel = gen if r["estado"] == "todos" else gen & (estado == int(r["estado"]))
        assert int(r["n_pares"]) == int(sel.sum())
        assert float(r["taxa"]) == pytest.approx(float(np.mean(A[sel] < 0.41)), abs=1e-15)
    # listas: alocação, grupos e cegueira
    cega = _ler(pasta / "inspecao" / "inspecao_lista_cega.csv")
    chave = _ler(pasta / "inspecao" / "inspecao_chave.csv")
    assert [r["codigo"] for r in cega] == [f"I{n:03d}" for n in range(1, 41)]
    assert set(cega[0]) == {"codigo", "image_id", "rotulo"}
    assert sum(r["grupo"] == "falha" for r in chave) == 20
    for rc, rk in zip(cega, chave):
        assert rc["codigo"] == rk["codigo"] and ok[rc["image_id"]] == (rk["grupo"] == "controle")
    # mapas: soma dos genuínos das células = genuínos do fold (controle 13), linha "media" presente
    mapa = _ler(pasta / "quadros_mapa.csv")
    cel0 = [r for r in mapa if r["fold"] == "0" and r["sistema"] == "openiris" and r["conjunto"] == "todos"]
    assert len(cel0) == 45 and sum(int(r["n_genuinos"]) for r in cel0) == int(gen.sum())
    assert any(r["fold"] == "media" for r in mapa)


def test_ponta_a_ponta_definicoes_16_a_35_contra_contas_diretas(execucao_fabricada):
    """Recalcula, sem o módulo, números das definições 16, 17, 21 a 25, 29, 30 e 35 no fold 0 fabricado."""
    import cv2

    pasta = execucao_fabricada["rasc"]
    raiz = execucao_fabricada["raiz"]
    with np.load(raiz / "data" / "pairs" / "thousand_test_fold0.npz", allow_pickle=False) as d:
        ids, a, b, label, sa, sb = (d[x] for x in ("image_ids", "idx_a", "idx_b", "label", "subj_a", "subj_b"))
    esc = {}
    for s, path in (("cnn", raiz / "artifacts/full/e1/fold0/scores_cnn_thousand_test_fold0.npz"),
                    ("openiris", raiz / "artifacts/full/e1/fold0/scores_openiris_thousand_test_fold0.npz"),
                    ("resnet50", raiz / "artifacts/full/e1_variantes/resnet50/fold0/scores_resnet50_thousand_test_fold0.npz")):
        with np.load(path) as d:
            esc[s] = d["score"].astype(np.float64)
    A, B = esc["cnn"], esc["openiris"]
    codes = load_codes(raiz / "artifacts" / "full" / "openiris" / "thousand" / "codes.npz")
    ok = dict(zip(codes.image_ids, codes.ok))
    ok_img = np.array([ok[i] for i in ids])
    estado = (~ok_img[a]).astype(int) + (~ok_img[b]).astype(int)
    gen, imp = label == 1, label == 0
    comum_ = ~np.isnan(B)
    t = 0.41                                                  # limiar a priori fmr_0.001 do model_meta fabricado
    # definição 16: FMR por estado, indivíduos distintos dos impostores = união dos dois lados
    linhas = [r for r in _ler(pasta / "erros_A_por_estado_B.csv") if r["fold"] == "0" and r["sistema"] == "cnn"
              and r["limiar"] == "fmr_0.001" and r["tipo_par"] == "impostor"]
    assert len(linhas) == 4
    for r in linhas:
        sel = imp if r["estado"] == "todos" else imp & (estado == int(r["estado"]))
        assert float(r["taxa"]) == pytest.approx(float(np.mean(A[sel] >= t)), abs=1e-15)
        assert int(r["n_erros"]) == int((A[sel] >= t).sum())
        assert int(r["n_individuos"]) == np.union1d(sa[sel], sb[sel]).size
    # definição 17: EER dos genuínos do estado contra TODOS os impostores
    for r in [r for r in _ler(pasta / "erros_A_por_estado_B_eer.csv") if r["fold"] == "0" and r["sistema"] == "cnn"]:
        sel = gen if r["estado"] == "todos" else gen & (estado == int(r["estado"]))
        assert float(r["eer"]) == pytest.approx(biometric.eer(A[sel], A[imp]), abs=1e-12)
    # definições 20 e 21: (b) A no limiar a priori; (c) B nos pares em comum, limiar recalibrado com omit
    f_img = np.array([int(i[-2:]) for i in ids])
    ci, cj = np.minimum(f_img[a], f_img[b]), np.maximum(f_img[a], f_img[b])
    tB_c = biometric.threshold_at_fmr(B[gen], B[imp], 0.001, "omit")["threshold"]
    mapa = [r for r in _ler(pasta / "quadros_mapa.csv") if r["fold"] == "0"]
    vistos = 0
    for r in mapa:
        cel = gen & (ci == int(r["i"])) & (cj == int(r["j"]))
        if r["sistema"] == "cnn" and r["conjunto"] == "todos":
            assert float(r["fnmr"]) == float(np.mean(A[cel] < t)) and float(r["valor_limiar"]) == t
            vistos += 1
        if r["sistema"] == "openiris" and r["conjunto"] == "comum" and (cel & comum_).any():
            assert float(r["valor_limiar"]) == tB_c
            assert float(r["fnmr"]) == float(np.mean(B[cel & comum_] < tB_c))
            vistos += 1
    assert vistos >= 45 + 30
    # definição 22: mistos − iniciais da FNMR de A no limiar a priori fmr_0.001
    iniciais, finais = (cj <= 4), (ci >= 5)
    mistos = ~iniciais & ~finais
    blocos = {r["bloco"]: float(r["valor"]) for r in _ler(pasta / "quadros_blocos.csv")
              if r["fold"] == "0" and r["sistema"] == "cnn" and r["grandeza"] == "b" and r["limiar"] == "fmr_0.001"}
    esperado = float(np.mean(A[gen & mistos] < t)) - float(np.mean(A[gen & iniciais] < t))
    assert blocos["mistos − iniciais"] == pytest.approx(esperado, abs=1e-15)
    # definição 23: EER por faixa de distância, A com reject e B nos pares em comum (omit)
    dd = cj - ci
    dist = {(r["faixa"], r["sistema"], r["conjunto_politica"]): r for r in _ler(pasta / "quadros_distancia.csv")
            if r["fold"] == "0"}
    for nome, sel_d in (("{1}", dd == 1), ("{4, 5}", (dd >= 4) & (dd <= 5)), ("{6 a 9}", dd >= 6)):
        g_f = gen & sel_d
        assert float(dist[(nome, "cnn", "todos_reject")]["eer"]) == pytest.approx(biometric.eer(A[g_f], A[imp]), abs=1e-12)
        assert float(dist[(nome, "openiris", "comum_omit")]["eer"]) == pytest.approx(
            biometric.eer(B[g_f], B[imp], "omit"), abs=1e-12)
        assert float(dist[(nome, "cnn", "todos_reject")]["fracao_sem_comparacao_B"]) == pytest.approx(
            float(np.mean(~comum_[g_f])), abs=1e-15)
    contr = dist[("EER({6 a 9}) − EER({1})", "cnn", "todos_reject")]
    assert float(contr["eer"]) == pytest.approx(float(dist[("{6 a 9}", "cnn", "todos_reject")]["eer"])
                                                - float(dist[("{1}", "cnn", "todos_reject")]["eer"]), abs=1e-15)
    # definição 24: FNMR por lado e L − R
    lado = np.array([i.split("/")[2] for i in ids])[a]
    olho = {r["lado"]: float(r["fnmr"]) for r in _ler(pasta / "erros_por_olho.csv")
            if r["fold"] == "0" and r["sistema"] == "cnn" and r["limiar"] == "fmr_0.001"}
    fl, fr = float(np.mean(A[gen & (lado == "L")] < t)), float(np.mean(A[gen & (lado == "R")] < t))
    assert olho["L"] == pytest.approx(fl, abs=1e-15) and olho["L−R"] == pytest.approx(fl - fr, abs=1e-15)
    # definição 25: S(10%) com ⌈0,1 · 32⌉ = 4 indivíduos, n50 e L(1) = 1
    erros_s = np.bincount(sa[gen & (A < t)], minlength=32)
    ordenado = np.sort(erros_s)[::-1]
    conc = {r["estatistica"]: float(r["observado"]) for r in _ler(pasta / "concentracao_erros_A.csv")
            if r["fold"] == "0" and r["sistema"] == "cnn" and r["limiar"] == "fmr_0.001"}
    assert conc["parcela_topo_0.10"] == pytest.approx(ordenado[:4].sum() / ordenado.sum(), abs=1e-15)
    assert conc["n50"] == float(np.flatnonzero(np.cumsum(ordenado) >= ordenado.sum() / 2)[0] + 1)
    assert conc["L(32/32)"] == pytest.approx(1.0) and conc["L(4/32)"] == pytest.approx(conc["parcela_topo_0.10"])
    # definições 27 a 29: descarte por q (cv2.Laplacian, independente do módulo) com o limiar a priori, m = 20
    cache = np.load(raiz / "artifacts" / "full" / "cache" / "thousand_150x150_pad255.npy", mmap_mode="r")
    pos_cache = {i: n for n, i in enumerate(codes.image_ids)}
    q = np.array([np.var(cv2.Laplacian(np.asarray(cache[pos_cache[i]], dtype=np.float64)[19:131, 0:150], cv2.CV_64F,
                                       ksize=1)[1:-1, 1:-1]) for i in ids])
    ordem = sorted(range(ids.size), key=lambda n: (q[n], ids[n]))
    n_desc = int(np.floor(20 / 200 * ids.size + 0.5))
    fora = np.zeros(ids.size, dtype=bool)
    fora[ordem[:n_desc]] = True
    resta = ~fora[a] & ~fora[b]
    curva = {(r["curva"], r["m"]): r for r in _ler(pasta / "erro_descarte.csv") if r["fold"] == "0" and r["alvo"] == "0.001"}
    r20 = curva[("A_q_apriori", "20")]
    assert int(r20["n_descartadas"]) == n_desc
    assert float(r20["fnmr"]) == pytest.approx(float(np.mean(A[gen & resta] < t)), abs=1e-15)
    assert float(r20["fmr_restante"]) == pytest.approx(float(np.mean(A[imp & resta] >= t)), abs=1e-15)
    assert float(r20["fracao_genuinos_restantes"]) == pytest.approx((gen & resta).sum() / gen.sum(), abs=1e-15)
    # curva de B em r = r_B: restam os pares em comum, com o limiar de r = 0 (reject) fixado
    tB_r = biometric.threshold_at_fmr(B[gen], B[imp], 0.001, "reject")["threshold"]
    rb = curva[("B_ordemB_recalibrado", "r_B")]
    assert float(rb["limiar"]) == tB_r and int(rb["n_descartadas"]) == int((~ok_img).sum())
    assert float(rb["fnmr"]) == pytest.approx(float(np.mean(B[gen & comum_] < tB_r)), abs=1e-15)
    assert float(rb["fmr_restante"]) == pytest.approx(float(np.mean(B[imp & comum_] >= tB_r)), abs=1e-15)
    # definição 30: o contraste é a diferença das curvas no mesmo ponto
    c30 = next(r for r in _ler(pasta / "erro_descarte_contrastes.csv") if r["fold"] == "0" and r["alvo"] == "0.001"
               and r["m"] == "r_B" and r["contraste"] == "A_q_recalibrado − B_ordemB_recalibrado")
    assert float(c30["valor"]) == pytest.approx(float(curva[("A_q_recalibrado", "r_B")]["fnmr"]) - float(rb["fnmr"]),
                                                abs=1e-15)
    # definição 35: os genuínos de A mais abaixo do limiar a priori fmr_0.001, com os dois folds juntos
    ext = [r for r in _ler(pasta / "inspecao" / "inspecao_pares_extremos.csv") if r["tipo"] == "genuino"]
    cand = []
    for k in (0, 1):
        with np.load(raiz / "data" / "pairs" / f"thousand_test_fold{k}.npz", allow_pickle=False) as d:
            ids_k, a_k, b_k, lab_k = d["image_ids"], d["idx_a"], d["idx_b"], d["label"]
        with np.load(raiz / f"artifacts/full/e1/fold{k}/scores_cnn_thousand_test_fold{k}.npz") as d:
            s_k = d["score"].astype(np.float64)
        cand += [(t - s_k[n], k, ids_k[a_k[n]], ids_k[b_k[n]]) for n in np.flatnonzero((lab_k == 1) & (s_k < t))]
    cand.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    assert [(int(r["fold"]), r["image_id_a"], r["image_id_b"]) for r in ext] == [(c[1], c[2], c[3]) for c in cand[:5]]


def test_ponta_a_ponta_controle_que_diverge_para_sem_gravar(tmp_path, monkeypatch):
    raiz, cfg = construir_projeto(tmp_path)
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    # controle 1: uma contagem publicada diferente
    pub = raiz / "results" / "full" / "baseline" / "falhas_openiris.csv"
    linhas = _ler(pub)
    linhas[0]["count"] = str(int(linhas[0]["count"]) + 1)
    _gravar_csv(pub, linhas, list(linhas[0]))
    rasc = tmp_path / "rasc1"
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="controle 1"):
        m.main(["--config", str(cfg), "--rascunho", str(rasc)])
    pasta = rasc / "e1_falhas"
    assert {x.name for x in pasta.rglob("*") if x.is_file()} == {"PROCEDENCIA.json"}
    assert json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))["concluida"] is False


def test_ponta_a_ponta_divergencia_no_bootstrap_para_depois_de_calcular_sem_gravar(tmp_path, monkeypatch):
    raiz, cfg = construir_projeto(tmp_path)
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    boot = raiz / "results" / "full" / "e1" / "csv" / "bootstrap.csv"
    linhas = _ler(boot)
    alvo = next(r for r in linhas if r["scope"] == "fold1" and r["analysis"] == "common" and r["metric"] == "eer")
    alvo["ci_low"] = repr(float(alvo["ci_low"]) + 1e-9)
    _gravar_csv(boot, linhas, list(linhas[0]))
    rasc = tmp_path / "rasc2"
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="controle 6"):
        m.main(["--config", str(cfg), "--rascunho", str(rasc)])
    pasta = rasc / "e1_falhas"
    assert {x.name for x in pasta.rglob("*") if x.is_file()} == {"PROCEDENCIA.json"}
    assert not (raiz / "results" / "full" / "complementar").exists()


def test_execucao_oficial_recusa_folds_parciais(tmp_path, monkeypatch):
    raiz, cfg = construir_projeto(tmp_path)
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    monkeypatch.setattr(comum, "_codigo_congelado", lambda: ("abc", str(tmp_path / "copia")))
    with pytest.raises(comum.ErroComplementar, match="cinco folds"):
        m.main(["--config", str(cfg), "--folds", "0"])
    assert not (raiz / "results" / "full" / "complementar" / "e1_falhas" / "resumo.json").exists()
