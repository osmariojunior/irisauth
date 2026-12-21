"""Testes do bloco C06 (``irisauth.experiments.complementar.e1_uso``).

Cada teste confere uma definição da especificação
(``docs/registros/plano_analises_complementares_20261119/C06_e1_uso.md``) num caso cujo resultado se sabe de
antemão, ou um controle de regressão. Tudo com dados FABRICADOS em pastas temporárias: um mini-projeto com cinco
folds de 6 indivíduos (10 quadros por olho), iris codes sintéticos (o casador real do projeto calcula os escores de
B), embeddings sintéticos (o cosseno e o BioHash do projeto calculam os escores de A e do E2) e CSV "publicados"
gerados com as mesmas funções de ``irisauth.metrics`` que o E1 e o E2 usam. Nenhum dado real é lido.
"""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.experiments import common
from irisauth.experiments.complementar import comum, e1_uso as mod
from irisauth.metrics import biometric as bio
from irisauth.metrics import bootstrap as bs

REPO = Path(__file__).resolve().parents[1]
N_FOLDS = 5
S_TESTE = 6           # indivíduos de teste por fold (12 olhos, 120 imagens, 6.000 impostores)
S_VAL = 4             # indivíduos de validação por fold
Q = 10                # quadros por olho
N_BOOT = 40
SHAPE = (4, 32, 1, 2)  # iris code sintético (256 bits)
DIM = 128
SEMENTE = 20261215


# ============================================================================
# Convenções
# ============================================================================

def _ids(sids, base="thousand", prefixo="S5", q=Q):
    return [f"{base}/{s}/{e}/{prefixo}{s}{e}{f:02d}" for s in sids for e in ("L", "R") for f in range(q)]


def test_convencao_classes_e_precondicao_dos_quadros():
    ids = _ids(["007", "073"])
    c = mod.classes_do_conjunto(ids, ["007", "073"], Q)
    assert c.n == 4 and list(c.individuo) == ["007", "007", "073", "073"] and list(c.lado) == ["L", "R", "L", "R"]
    assert list(c.sujeito) == [0, 0, 1, 1]
    np.testing.assert_array_equal(c.imagem[1], np.arange(10, 20))
    assert c.class_ids() == ["thousand:007:L", "thousand:007:R", "thousand:073:L", "thousand:073:R"]
    with pytest.raises(comum.ErroComplementar, match="pré-condição"):
        mod.classes_do_conjunto([i for i in ids if not i.endswith("R05")], ["007", "073"], Q)   # falta um quadro
    with pytest.raises(comum.ErroComplementar, match="pré-condição"):
        mod.classes_do_conjunto(ids[::-1], ["007", "073"], Q)                                  # fora de ordem


def test_convencao_ordem_por_sorteio_e_a_semente_fixada():
    # π_c = comum.gerador(6, 1, indivíduo, lado).permutation(10), "073" -> 73, L = 0, R = 1.
    esperado_l = np.random.default_rng(np.random.SeedSequence([SEMENTE, 6, 1, 73, 0])).permutation(10)
    esperado_r = np.random.default_rng(np.random.SeedSequence([SEMENTE, 6, 1, 73, 1])).permutation(10)
    np.testing.assert_array_equal(mod.permutacao_da_classe("073", "L"), esperado_l)
    np.testing.assert_array_equal(mod.permutacao_da_classe("073", "R"), esperado_r)
    c = mod.classes_do_conjunto(_ids(["073"]), ["073"], Q)
    qp = mod.quadros_por_posicao(c, "sorteio")
    np.testing.assert_array_equal(qp, np.stack([esperado_l, esperado_r]))
    np.testing.assert_array_equal(mod.quadros_por_posicao(c, "indice"), np.tile(np.arange(10), (2, 1)))
    np.testing.assert_array_equal(mod.imagens_por_posicao(c, qp)[1], 10 + esperado_r)   # a permutação é da classe


def _pares_pequenos(remover=()):
    """2 indivíduos, 4 olhos, 40 imagens: genuínos da mesma classe (menos ``remover``) e impostores entre indivíduos."""
    ids = _ids(["001", "002"])
    suj = np.repeat([0, 1], 20)
    cls = np.repeat(np.arange(4), 10)
    ia, ib = np.triu_indices(40, 1)
    keep = (cls[ia] == cls[ib]) | (suj[ia] != suj[ib])
    for i, j in remover:
        keep &= ~((ia == i) & (ib == j))
    ia, ib = ia[keep], ib[keep]
    return ids, suj, cls, ia.astype(np.int32), ib.astype(np.int32), (cls[ia] == cls[ib]).astype(np.int8)


def test_convencao_matriz_densa_existencia_e_identicos():
    ids, suj, cls, ia, ib, lab = _pares_pequenos(remover=[(0, 4), (21, 27)])
    score = np.arange(ia.size, dtype=np.float32) / 1000
    D = mod.matriz_densa(40, ia, ib, score)
    E = mod.matriz_de_existencia(40, ia, ib)
    assert D[ia[5], ib[5]] == D[ib[5], ia[5]] == score[5]
    assert np.isnan(D[0, 0]) and not E[0, 0]                       # diagonal
    assert not E[0, 10] and np.isnan(D[0, 10])                     # olho L x R do mesmo indivíduo
    assert not E[0, 4] and E[0, 3]                                 # par de arquivos idênticos fora
    c = mod.classes_do_conjunto(ids, ["001", "002"], Q)
    ident = mod.identicos_por_quadro(E, c)
    assert ident.sum() == 4                                         # dois pares, simétricos
    assert ident[0, 0, 4] and ident[0, 4, 0] and ident[2, 1, 7]
    assert int(np.triu(E, 1).sum()) == ia.size
    with pytest.raises(comum.ErroComplementar):
        mod.matriz_densa(40, ia, ib, score.astype(np.float64))


def test_convencao_populacao_fixa_de_transacoes_genuinas():
    ident = np.zeros((2, 10, 10), dtype=bool)
    ident[0, 0, 4] = ident[0, 4, 0] = True      # classe 0: posição 0 idêntica à 4
    ident[1, 2, 9] = ident[1, 9, 2] = True      # classe 1: posição 2 idêntica à 9
    S = [2, 3, 4, 5, 6, 7]
    # Item 2 (cadastro em 0 e 1, janela de 3): sai (0, s) para s em {2, 3, 4}; a classe 1 fica inteira.
    pop = mod.populacao_genuina(ident, S, [0, 1], 3)
    np.testing.assert_array_equal(pop[0], [False, False, False, True, True, True])
    assert pop[1].all()
    # Item 6 (cadastro em 0, 1 e 2; S' = 3..7): a classe 1 perde s = 7 (janela 7, 8, 9).
    pop6 = mod.populacao_genuina(ident, [3, 4, 5, 6, 7], [0, 1, 2], 3)
    np.testing.assert_array_equal(pop6[0], [False, False, True, True, True])
    np.testing.assert_array_equal(pop6[1], [True, True, True, True, False])
    with pytest.raises(comum.ErroComplementar):
        mod.populacao_genuina(ident, [8], [0, 1], 3)                # a janela não cabe nos 10 quadros


# ============================================================================
# Definição 1
# ============================================================================

def test_definicao_1_estrutura_dos_pares():
    from irisauth.data.layout import PairSet

    ids, suj, cls, ia, ib, lab = _pares_pequenos(remover=[(0, 4)])
    ps = PairSet("x", np.asarray(ids), ia, ib, lab, np.asarray(["001", "002"]), suj[ia].astype(np.int32),
                 suj[ib].astype(np.int32), {"n_genuine_identical_excluded": 1})
    e = mod.estrutura_dos_pares(ps)
    assert (e["n_imagens"], e["n_individuos"], e["n_classes"]) == (40, 2, 4)
    assert e["n_genuinos"] == 4 * 45 - 1 and e["ausentes_mesma_classe"] == 1
    assert e["n_impostores"] == 20 * 20 == e["possiveis_entre_individuos"] and e["pares_unicos"]
    assert e["n_pares_olhos_opostos_mesmo_individuo"] == 2 * 10 * 10
    assert e["n_impostores_mesmo_lado"] == 200 and e["n_impostores_lados_opostos"] == 200
    assert e["rotulos_coerentes"] and e["subj_coerentes"] and e["idx_a_menor"]
    linha = mod.linha_tentativas("x", ps, e, None)
    assert linha["b_pontuado"] is False and linha["b_n_imagens_sem_template"] == "B não pontuado"


# ============================================================================
# Definição 2
# ============================================================================

def test_definicao_2_referencias_politica_de_cadastro():
    tem = np.ones((3, 10), dtype=bool)
    tem[1, 0] = False
    tem[2, :2] = False
    np.testing.assert_array_equal(mod.referencias(tem, 1), [0, -1, -1])
    np.testing.assert_array_equal(mod.referencias(tem, 2), [0, 1, -1])      # FTE com k = 2: só a classe 2
    pos_img = np.arange(30).reshape(3, 10)
    np.testing.assert_array_equal(mod.imagem_de_referencia(pos_img, mod.referencias(tem, 2)), [0, 11, -1])


def test_definicao_2_escore_de_tentativa_e_de_transacao():
    # 2 classes de indivíduos diferentes, 10 posições; D com valores conhecidos.
    D = np.full((20, 20), np.nan, dtype=np.float32)
    rng = np.random.default_rng(1)
    vals = rng.random((20, 20)).astype(np.float32)
    D[:] = (vals + vals.T) / 2
    D[0, 13] = D[13, 0] = np.nan                       # tentativa sem escore (sem template em B)
    pos_img = np.arange(20).reshape(2, 10)
    ref_img = np.array([0, -1])                        # classe 1 sem cadastro
    G = mod.escores_de_tentativa(D, ref_img, pos_img)
    assert G.shape == (2, 2, 10) and np.isnan(G[1]).all()
    assert G[0, 1, 3] is not None and np.isnan(G[0, 1, 3]) and G[0, 1, 4] == D[0, 14]
    W = mod.janelas(G, [2, 3], 3)
    assert W[0, 1, 0] == np.nanmax(D[0, [12, 13, 14]])          # np.fmax ignora a tentativa sem escore
    assert W[0, 1, 1] == np.nanmax(D[0, [13, 14, 15]])
    W1 = mod.janelas(G, [3], 1)
    assert np.isnan(W1[0, 1, 0])                                 # nenhuma tentativa com escore -> NaN
    tr = mod.montar_transacoes(np.array([0, 1]), np.array([[True, False], [True, True]]), 2)
    assert tr.n_genuinas == 3 and tr.n_impostoras == 2 * 1 * 2 and tr.n_retiradas == 1
    np.testing.assert_array_equal(tr.label, [1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(tr.subj_a, [0, 1, 1, 0, 0, 1, 1])
    np.testing.assert_array_equal(tr.subj_b, [0, 1, 1, 1, 1, 0, 0])
    v = mod.escores_das_transacoes(W, tr)
    assert v.dtype == np.float32 and v[0] == W[0, 0, 0] and np.isnan(v[1]) and v[3] == W[0, 1, 0]
    # Aceitar com o escore de transação = alguma tentativa passa do limiar.
    t = float(W[0, 1, 0])
    assert (np.nan_to_num(G[0, 1, 2:5], nan=-1) >= t).any()


def test_definicao_2_fta_por_transacao_e_por_tentativa():
    tem = np.ones((2, 10), dtype=bool)
    tem[0, 2:4] = False                                # classe 0: posições 2 e 3 sem template
    tr = mod.montar_transacoes(np.array([0, 1]), np.ones((2, 2), dtype=bool), 2)   # inícios 2 e 3
    w, g = mod.contagens_fta_transacao(tem, tr, [2, 3], 1, 2)
    np.testing.assert_array_equal(w, [2, 0])
    np.testing.assert_array_equal(g, [2, 2])
    w2, _ = mod.contagens_fta_transacao(tem, tr, [2, 3], 2, 2)
    np.testing.assert_array_equal(w2, [1, 0])                 # janela 2-3 toda sem template; 3-4 não
    f, n = mod.contagens_fta_tentativa(tem.ravel(), np.repeat([0, 1], 10), 2)
    np.testing.assert_array_equal(f, [2, 0])
    np.testing.assert_array_equal(n, [10, 10])


@pytest.mark.parametrize("semente", [3, 4])
def test_incerteza_formulas_matriciais_iguais_a_biometric_com_pesos(semente):
    """Controle 18 em pequeno: as fórmulas exatas reproduzem fnmr_at_threshold e fmr_at_threshold com pesos."""
    rng = np.random.default_rng(semente)
    S = 5
    M = bs.draw_multiplicities(S, 30, semente)
    sg = rng.integers(0, S, 40)
    g = rng.normal(0.7, 0.2, 40)
    g[:3] = np.nan
    ia = rng.integers(0, S, 300)
    ib = (ia + rng.integers(1, S, 300)) % S
    i = rng.normal(0.2, 0.2, 300)
    t = 0.45
    with np.errstate(invalid="ignore"):
        rej = ~(g >= t)
        acc = i >= t
    frr = mod.razao_por_replica(M, np.bincount(sg[rej], minlength=S), np.bincount(sg, minlength=S))
    far = mod.far_por_replica(M, mod.contagens_por_par(ia, ib, acc, S), mod.contagens_por_par(ia, ib, np.ones(300, bool), S))
    for b in range(M.shape[0]):
        m = M[b].astype(float)
        x = bio.fnmr_at_threshold(g, t, "reject", weights=m[sg])
        y = bio.fmr_at_threshold(i, t, "reject", weights=m[ia] * m[ib])
        assert frr[b] == x or (np.isnan(frr[b]) and np.isnan(x))
        assert far[b] == y or (np.isnan(far[b]) and np.isnan(y))
    # FTA por tentativa: Σ M·f / (20·Σ M).
    f = np.array([1, 0, 3, 0, 2])
    np.testing.assert_array_equal(mod.fta_tentativa_por_replica(M, f, 20), (M @ f) / (20 * M.sum(1)))
    assert mod.fta_tentativa_por_replica(np.ones((1, S)), f, 20)[0] == f.sum() / 100


def test_incerteza_bootstrap_por_fold_igual_a_paired_bootstrap_folds():
    rng = np.random.default_rng(7)
    dados = {}
    for k in (0, 2):
        lab = np.r_[np.ones(60, np.int8), np.zeros(400, np.int8)]
        sa = np.r_[rng.integers(0, 6, 60), rng.integers(0, 6, 400)].astype(np.int32)
        sb = np.r_[sa[:60], (sa[60:] + rng.integers(1, 6, 400)) % 6].astype(np.int32)
        a = np.r_[rng.normal(0.8, 0.1, 60), rng.normal(0.2, 0.1, 400)].astype(np.float32)
        b = np.r_[rng.normal(0.7, 0.1, 60), rng.normal(0.3, 0.1, 400)].astype(np.float32)
        b[::17] = np.nan
        dados[k] = {"score_a": a, "score_b": b, "label": lab, "subj_a": sa, "subj_b": sb,
                    "subjects": np.asarray([f"{k}{s}" for s in range(6)])}
    met = ("eer", "fnmr@fmr=0.01")
    ref_folds, ref_agg = bs.paired_bootstrap_folds(dados, metrics=met, n_boot=30, seed=SEMENTE, nan_policy="reject",
                                                   mode="independent", n_folds=5)
    por_fold = {k: mod.bootstrap_do_fold(k, d, met, "reject", 30, SEMENTE, 0.95, 5) for k, d in dados.items()}
    agg = mod.agregar(por_fold, 5)
    for g in ("a", "b", "diff"):
        for m in met:
            np.testing.assert_array_equal(agg.groups[g][m].samples, ref_agg.groups[g][m].samples)
            assert agg.groups[g][m].estimate == ref_agg.groups[g][m].estimate
            np.testing.assert_array_equal(getattr(por_fold[2], g)[m].samples, getattr(ref_folds[2], g)[m].samples)
    d = mod.diferenca(agg.groups["a"]["eer"], agg.groups["b"]["eer"], 0.95)
    np.testing.assert_array_equal(d.samples, agg.groups["diff"]["eer"].samples)


# ============================================================================
# Definições 3, 4 e 5
# ============================================================================

def test_definicao_3_referencia_fixa():
    ids, suj, cls, ia, ib, lab = _pares_pequenos(remover=[(0, 4)])
    E = mod.matriz_de_existencia(40, ia, ib)
    c = mod.classes_do_conjunto(ids, ["001", "002"], Q)
    tr = mod.transacoes_referencia_fixa(c, E, 0, range(1, 10))
    assert tr.gen_c.size == 4 * 9 - 1 and tr.n_fora == 1               # o idêntico ao quadro 00 fica fora
    assert tr.imp_c.size == 4 * 2 * 9                                  # 4 olhos x 2 olhos de outro indivíduo x 9
    ref, sonda = mod.pares_da_referencia_fixa(c, tr, 0)
    assert np.all(ref % 10 == 0) and np.all(sonda % 10 != 0)
    D = mod.matriz_densa(40, ia, ib, np.ones(ia.size, np.float32))
    tem = np.ones(40, bool)
    tem[20] = False                                                    # classe 2 sem template no quadro 00
    s = mod.escores_referencia_fixa(D, tem, ref, sonda)
    assert np.isnan(s[ref == 20]).all() and not np.isnan(s[ref != 20]).any()


def test_definicao_4_mesmo_lado_e_pares_em_comum():
    lado = np.array(["L", "L", "R", "R"])
    lab = np.array([1, 0, 0, 0])
    m = mod.mascara_mesmo_lado(lab, lado, np.array([0, 0, 0, 1]), np.array([1, 1, 2, 3]))
    np.testing.assert_array_equal(m, [True, True, False, False])
    a, b = mod.pares_em_comum(np.array([0.1, 0.2, 0.3], np.float32), np.array([np.nan, 0.5, 0.6], np.float32))
    assert np.isnan(a[0]) and np.isnan(b[0]) and a[1] == np.float32(0.2) and a.dtype == np.float32


def test_definicao_5_descricao_da_assimetria():
    gravado = np.array([0.5, 0.6, 0.7, 0.2, 0.3, np.nan], dtype=np.float32)
    trocado = np.array([0.5, 0.62, 0.7, 0.2, 0.25, np.nan], dtype=np.float32)
    lab = np.array([1, 1, 1, 0, 0, 0])
    dois = ~np.isnan(gravado)
    g, i = mod.descricao_assimetria(trocado, gravado, lab, dois)
    assert g["tipo_par"] == "genuino" and g["n_pares_com_dois_templates"] == 3 and g["n_pares_diferentes"] == 1
    d = float(np.float32(0.62)) - float(np.float32(0.6))
    assert g["fracao_diferentes"] == 1 / 3 and g["max_abs"] == abs(d) and g["media_diferenca"] == d / 3
    assert g["mediana_abs"] == 0.0 and g["quantil_99_abs"] == np.quantile([0, abs(d), 0], 0.99, method="linear")
    assert i["n_pares_com_dois_templates"] == 2 and i["n_pares_diferentes"] == 1


def test_definicao_5_reescore_com_o_casador_do_projeto():
    """Com a sonda em idx_a, ``reescore_b`` é ``hamming.score_pairs`` dos escores gravados (base do controle 8)."""
    from irisauth.baseline import hamming
    from irisauth.baseline.codes import IrisCodes

    rng = np.random.default_rng(5)
    n = 8
    iris = np.stack([np.packbits(rng.random(SHAPE) < 0.5) for _ in range(n)])
    mask = np.stack([np.packbits(rng.random(SHAPE) < 0.9) for _ in range(n)])
    ok = np.array([True] * 7 + [False])
    codes = IrisCodes(path=Path("x"), image_ids=np.arange(n).astype(str), ok=ok, iris_codes=iris, mask_codes=mask,
                      code_shape=SHAPE, error=np.full(n, ""), error_type=np.full(n, ""), error_stage=np.full(n, ""),
                      error_kind=np.full(n, ""), extract_ms=np.zeros(n))
    ia, ib = np.triu_indices(n, 1)
    rows = np.arange(n)
    p = hamming.MatcherParams()
    gravado = hamming.score_pairs(iris, mask, ok, SHAPE, ia, ib, params=p, chunk=7, threads=2, block=3)
    assert mod.iguais_bit_a_bit(mod.reescore_b(codes, rows, ia, ib, p, 5, 2, 4), gravado)
    trocado = mod.reescore_b(codes, rows, ib, ia, p, 5, 2, 4)
    np.testing.assert_array_equal(np.isnan(trocado), np.isnan(gravado))     # controle 14


# ============================================================================
# Definição 6
# ============================================================================

def test_definicao_6_template_nao_protegido():
    rng = np.random.default_rng(2)
    e = rng.normal(size=(3, 16)).astype(np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    T, u = mod.template_nao_protegido(e[:1])
    np.testing.assert_array_equal(T, e[0])
    np.testing.assert_array_equal(u, e[0].astype(np.float64))
    T2, u2 = mod.template_nao_protegido(e[:2])
    esperado = (e[0].astype(np.float64) + e[1].astype(np.float64)) / 2
    esperado = esperado / np.sqrt(np.dot(esperado, esperado))
    np.testing.assert_array_equal(u2, esperado)
    np.testing.assert_array_equal(T2, esperado.astype(np.float32))
    assert T2.dtype == np.float32 and u2.dtype == np.float64


def test_definicao_6_escores_iguais_aos_do_projeto_com_m_1():
    """Controle 11 em pequeno: m = 1 reproduz ``cosine_pair_scores`` e ``protected_scores(..., ['stolen'])``."""
    from irisauth.data.layout import PairSet
    from irisauth.models.scoring import cosine_pair_scores
    from irisauth.protection.scenarios import protected_scores

    ids, suj, cls, ia, ib, lab = _pares_pequenos()
    rng = np.random.default_rng(9)
    emb = (np.repeat(rng.normal(size=(4, DIM)), 10, axis=0) + 0.8 * rng.normal(size=(40, DIM))).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ps = PairSet("x", np.asarray(ids), ia, ib, lab, np.asarray(["001", "002"]), suj[ia].astype(np.int32),
                 suj[ib].astype(np.int32), {})
    cos = cosine_pair_scores(emb, ids, ps)
    stolen = protected_scores(emb, ids, ps, DIM, token_seed=SEMENTE, scenarios=["stolen"])["stolen"]
    c = mod.classes_do_conjunto(ids, ["001", "002"], Q)
    ref_img = c.imagem[:, 0]
    T = emb[ref_img]
    att = mod.escores_nao_protegidos(T, emb)
    P = mod.matrizes_de_projecao(c.class_ids(), SEMENTE, DIM, DIM)
    prot = mod.escores_protegidos(mod.palavras_de_referencia(emb[ref_img].astype(np.float64), P),
                                  mod.palavras_das_amostras(emb.astype(np.float64), P), DIM)
    ind = mod.IndiceDePares.de(ia, ib, 40)
    for cc in range(4):
        for j in range(40):
            if cls[j] != cc and suj[j] == suj[ref_img[cc]]:
                continue                                       # olho oposto do mesmo indivíduo: não é par
            if j == ref_img[cc]:
                continue
            linha = ind.linhas(np.array([ref_img[cc]]), np.array([j]))[0]
            assert att[cc, j] == cos[linha]
            if cls[j] == cc or ref_img[cc] < j:                 # genuíno, ou token da classe de idx_a
                assert prot[cc, j] == stolen[linha]


def test_suporte_no_limiar_e_caso_sem_cruzamento():
    score = np.array([0.9, 0.8, 0.7, 0.75, 0.6, 0.2, np.nan])
    lab = np.array([1, 1, 0, 0, 0, 0, 0])
    sa = np.array([0, 1, 0, 0, 1, 2, 2])
    sb = np.array([0, 1, 1, 1, 2, 0, 1])
    assert mod.suporte_no_limiar(score, lab, sa, sb, 0.6) == (3, 2)        # pares {0,1} (2 FA) e {1,2} (1 FA)
    assert mod.suporte_no_limiar(score, lab, sa, sb, np.inf) == (0, 0)
    r = mod.pontos_e_suporte(score, lab, sa, sb, "reject", [0.25])
    assert r["alvos"][0.25]["n_fa"] == 1 and r["alvos"][0.25]["far"] == 1 / 5
    # Sem cruzamento (protocolo, seção 8.2): fração de genuínos sem escore maior que a de impostores válidos.
    s2 = np.array([np.nan, np.nan, np.nan, 0.9, 0.1, np.nan, np.nan])
    l2 = np.array([1, 1, 1, 1, 0, 0, 0])
    r2 = mod.pontos_e_suporte(s2, l2, np.zeros(7, int), np.r_[np.zeros(4, int), np.ones(3, int)], "reject", [0.01])
    g, i = bio.split_scores(s2, l2)
    assert r2["sem_cruzamento"] is True and r2["eer"] == bio.eer_details(g, i)["eer"]
    assert mod._obs("eer", True, "x") == mod.OBS_SEM_CRUZAMENTO
    assert mod._obs("fnmr@fmr=0.0001", None, "marca") == "marca"


# ============================================================================
# Leitura prevista
# ============================================================================

def _est(v, lo, hi):
    return bs.Estimate("x", v, lo, hi, 0.95, 0.0, v, 10, 10, np.zeros(10))


def test_leitura_prevista_regra_geral_e_frases():
    neg = mod.frase_regra_geral("A − B", _est(-0.02, -0.03, -0.01), "o EER", "A", "B", 200)
    assert "foi negativa: nesta leitura, o EER de A ficou abaixo da de B" in neg
    pos = mod.frase_regra_geral("A − B", _est(0.02, 0.01, 0.03), "o EER", "A", "B", 200)
    assert "foi positiva: nesta leitura, o EER de A ficou acima da de B" in pos
    zero = mod.frase_regra_geral("A − B", _est(0.001, -0.01, 0.0), "o EER", "A", "B", 200)
    assert "não se distingue de zero com os 200 indivíduos de teste por fold (IC de -1,00 a 0,00 p.p.)" in zero
    assert mod.frase_n("B", _est(0.1, 0, 0), _est(0.05, 0, 0)) == \
        "com n tentativas, a FRR generalizada em FAR de 0,1% de B passou de 10,00% (n = 1) para 5,00% (n = 3)"
    assert mod.frase_assimetria(0, 10, 0.0) == "o casador deu o mesmo escore nas duas ordens nestes pares"
    assert mod.frase_assimetria(1, 4, 0.0123).startswith("a troca muda o escore em 25,00% dos pares, em até 0,0123")
    assert mod.frase_multiplicidade("N intervalos marginais de 95%", 1234) == "1.234 intervalos marginais de 95%"
    assert mod.palavras_vetadas_no_texto("A ficou abaixo; superioridade não; sem δ") == ["δ"]
    assert mod.palavras_vetadas_no_texto("B é inferior e melhor") == ["melhor", "inferior"]
    assert mod.fmt_alvo(0.0001) == "0,01%" and mod.fmt_alvo(0.01) == "1%"


def test_folds_so_com_rascunho(tmp_path):
    from irisauth.config import Config

    cfg = Config({"protocol": {"folds": [0, 1, 2, 3, 4], "cv": {"n_folds": 5}}})
    p = {"folds": [0, 1, 2, 3, 4]}
    with pytest.raises(comum.ErroComplementar, match="--folds só é aceito com --rascunho"):
        mod._resolver_folds(p, cfg, [0], rascunho=False)
    assert mod._resolver_folds(p, cfg, None, rascunho=False) == [0, 1, 2, 3, 4]
    assert mod._resolver_folds(p, cfg, [3, 0], rascunho=True) == [0, 3]


# ============================================================================
# Ponta a ponta num mini-projeto fabricado
# ============================================================================

def _arvore(raiz: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in raiz.rglob("*") if p.is_file()}


def test_ponta_a_ponta_controles_passam_e_saidas_ficam_na_pasta_do_bloco(projeto):
    raiz = projeto["raiz"]
    antes = _arvore(raiz)
    rasc = raiz / "fora" / "rasc1"
    assert mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc)]) == 0
    saida = rasc / "e1_uso"
    depois = _arvore(raiz)
    novos = sorted(set(depois) - set(antes))
    assert novos and all(Path(x).is_relative_to(saida) for x in novos)        # nada gravado fora da pasta do bloco
    assert all(depois[x] == antes[x] for x in antes)                           # nada alterado fora dela
    proc = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is True and proc["oficial"] is False
    assert all(c["ok"] for c in proc["controles_de_regressao"])
    nomes = {c["nome"].split(" ")[0] for c in proc["controles_de_regressao"]}
    assert {f"C{i}" for i in range(1, 19)} <= nomes
    for nome in ("tentativas.csv", "tentativas_transacoes.csv", "transacao_politicas.csv", "referencia_fixa.csv",
                 "impostores_por_lado.csv", "assimetria_b.csv", "assimetria_b_metricas.csv", "varias_capturas.csv",
                 "ciclo_de_vida_referencia.csv", "e1_uso_resumo.json", "relatorio.md", "fig_transacao_politicas.png",
                 "fig_varias_capturas.png"):
        assert (saida / nome).is_file(), nome
    for k in range(N_FOLDS):
        art = saida / "artefatos" / f"fold{k}" / f"scores_openiris_trocado_thousand_test_fold{k}.npz"
        score, meta = common.load_scores(art)
        assert meta["probe"] == "idx_b" and meta["gallery"] == "idx_a" and score.dtype == np.float32
    resumo = json.loads((saida / "e1_uso_resumo.json").read_text(encoding="utf-8"))
    assert comum.ROTULO in resumo["rotulo"] and resumo["controles_nao_conferidos"] == []
    assert len(resumo["artefatos"]) == N_FOLDS
    # Toda tabela leva o rótulo; o item 6 leva também EXPLORATÓRIO.
    for nome in ("transacao_politicas.csv", "varias_capturas.csv", "tentativas.csv"):
        assert all(comum.ROTULO in r["rotulo"] for r in comum.linhas_csv(saida / nome))
    assert all("EXPLORATÓRIO" in r["rotulo"] for r in comum.linhas_csv(saida / "varias_capturas.csv"))
    # Item 1: uma linha por conjunto de pares.
    tent = comum.linhas_csv(saida / "tentativas.csv")
    assert [r["conjunto"] for r in tent] == [f"thousand_{p}_fold{k}" for k in range(N_FOLDS) for p in ("test", "val")] \
        + ["interval_all", "lamp_all"]
    t0 = tent[0]
    assert int(t0["n_pares_olhos_opostos_mesmo_individuo"]) == S_TESTE * 100
    assert int(t0["n_impostores_mesmo_lado"]) + int(t0["n_impostores_lados_opostos"]) == int(t0["n_impostores"])
    assert tent[1]["b_n_imagens_sem_template"] == "B não pontuado"
    # Item 2: FTE de B conhecida no Fold 1 (quadro 00 da classe 0 e quadros 00 e 01 da classe 3 sem template).
    tp = comum.linhas_csv(saida / "transacao_politicas.csv")
    fte = {(r["k_cadastro"], r["sistema"]): (int(r["contagem"]), int(r["denominador"])) for r in tp
           if r["escopo"] == "fold0" and r["metrica"] == "fte" and r["ordem"] == "indice" and r["tipo"] == "valor"}
    assert fte[("1", "B")] == (projeto["fte_b_k1"], 2 * S_TESTE) and fte[("2", "B")] == (projeto["fte_b_k2"], 2 * S_TESTE)
    assert fte[("1", "A")] == (0, 2 * S_TESTE)
    # A com k = 1 e k = 2 gravada nas duas linhas, com valores iguais (controle 15 visto nas saídas).
    a = {(r["k_cadastro"], r["n_verificacao"], r["metrica"]): r["estimativa"] for r in tp
         if r["escopo"] == "agregado" and r["sistema"] == "A" and r["tipo"] == "valor" and r["ordem"] == "sorteio"}
    assert a[("1", "3", "eer")] == a[("2", "3", "eer")] and a[("1", "2", "frr_far_0.001_lim_teste")] == \
        a[("2", "2", "frr_far_0.001_lim_teste")]
    marcados = [r for r in tp if r["metrica"] == "frr_far_0.0001_lim_teste" and r["tipo"] == "valor"]
    assert marcados and all("IC ilustrativo" in r["observacao"] for r in marcados)
    # As linhas do alvo 0,0001 levam sempre a marca, inclusive as da FAR realizada.
    marcados_far = [r for r in tp if r["metrica"] == "far_realizada_0.0001_lim_teste"]
    assert marcados_far and all("IC ilustrativo" in r["observacao"] for r in marcados_far)
    # Sinais das diferenças (definições 2 a 6): conferidos nas estimativas pontuais gravadas.
    def _val(linhas, **f):
        achadas = [r for r in linhas if all(r[c] == str(v) for c, v in f.items())]
        assert len(achadas) == 1, f
        return float(achadas[0]["estimativa"])
    for X in ("A", "B"):
        f = dict(escopo="fold0", k_cadastro="2", sistema=X, metrica="frr_far_0.001_lim_teste")
        assert _val(tp, **f, ordem="indice", n_verificacao="3", tipo="variacao_n") == \
            _val(tp, **f, ordem="indice", n_verificacao="3", tipo="valor") - _val(tp, **f, ordem="indice", n_verificacao="1", tipo="valor")
        assert _val(tp, **f, ordem="sorteio_menos_indice", n_verificacao="2", tipo="variacao_ordem") == \
            _val(tp, **f, ordem="sorteio", n_verificacao="2", tipo="valor") - _val(tp, **f, ordem="indice", n_verificacao="2", tipo="valor")
    f = dict(escopo="fold0", ordem="indice", k_cadastro="1", n_verificacao="1", tipo="valor", metrica="eer")
    assert _val(tp, **f, sistema="A_menos_B") == _val(tp, **f, sistema="A") - _val(tp, **f, sistema="B")
    # tentativas_transacoes: genuínas retiradas por arquivo idêntico no Fold 1, ordem por índice (classe 0, posição 4).
    tt = comum.linhas_csv(saida / "tentativas_transacoes.csv")
    g0 = next(r for r in tt if r["fold"] == "0" and r["analise"] == "grade" and r["ordem"] == "indice")
    # classe 0 (quadros 0 e 4): s = 2, 3 e 4; classe 8 (quadros 1 e 9): s = 7. A classe 5 (2 e 6) não toca o cadastro.
    assert int(g0["n_genuinas_retiradas_identicas"]) == 4 and int(g0["n_transacoes_impostoras"]) == 2 * S_TESTE * 10 * 6
    assert int(g0["n_transacoes_genuinas"]) == 2 * S_TESTE * 6 - 4
    # Item 6 (cadastro em 0, 1 e 2): a classe 5 perde s = 4, 5 e 6; a classe 0, s = 3 e 4; a classe 8, s = 7.
    v0 = next(r for r in tt if r["fold"] == "0" and r["analise"] == "varias_capturas_teste" and r["ordem"] == "indice")
    assert int(v0["n_genuinas_retiradas_identicas"]) == 6 and int(v0["n_transacoes_impostoras"]) == 2 * S_TESTE * 10 * 5
    # Item 3, item 4, item 5 e item 6.
    rf = comum.linhas_csv(saida / "referencia_fixa.csv")
    assert {r["leitura"] for r in rf} == {"reject", "pares_em_comum"} and {r["grupo"] for r in rf} == {"A", "B", "A_menos_B"}
    lados = comum.linhas_csv(saida / "impostores_por_lado.csv")
    assert {r["leitura"] for r in lados} == {"todos", "mesmo_lado", "mesmo_lado_menos_todos"}
    pub = projeto["publicado"]
    l = next(r for r in lados if r["comparacao"] == "cnn_x_openiris_reject" and r["leitura"] == "todos"
             and r["grupo"] == "diff" and r["metrica"] == "eer" and r["escopo"] == "agregado")
    assert float(l["estimativa"]) == pub["agg_diff_eer"]                       # reproduz o bootstrap.csv publicado
    for comp, grupo in (("cnn_x_openiris_reject", "a"), ("biohash_comprometido_x_nao_protegido", "diff")):
        f = dict(escopo="fold1", comparacao=comp, grupo=grupo, metrica="fnmr_fmr_0.01_lim_teste")
        assert _val(lados, **f, leitura="mesmo_lado_menos_todos") == \
            _val(lados, **f, leitura="mesmo_lado") - _val(lados, **f, leitura="todos")
    f = dict(escopo="fold2", comparacao="biohash_comprometido_x_nao_protegido", leitura="todos", metrica="eer")
    assert _val(lados, **f, grupo="diff") == _val(lados, **f, grupo="a") - _val(lados, **f, grupo="b")   # protegido − A
    am = comum.linhas_csv(saida / "assimetria_b_metricas.csv")
    f = dict(escopo="fold0", politica="reject", metrica="eer")
    assert _val(am, **f, grupo="trocado_menos_gravado") == _val(am, **f, grupo="trocado") - _val(am, **f, grupo="gravado")
    f = dict(escopo="fold3", leitura="pares_em_comum", metrica="fnmr_fmr_0.001_lim_teste")
    assert _val(rf, **f, grupo="A_menos_B") == _val(rf, **f, grupo="A") - _val(rf, **f, grupo="B")
    assert len(comum.linhas_csv(saida / "assimetria_b.csv")) == 2 * N_FOLDS
    vc = comum.linhas_csv(saida / "varias_capturas.csv")
    assert {r["grupo"] for r in vc} == {"valor", "menos_m1_v1", "protegido_menos_nao_protegido"}
    ap = next(r for r in vc if r["escopo"] == "fold0" and r["limiar_tipo"] == "a_priori_gravado" and r["m_cadastro"] == "1"
              and r["v_verificacao"] == "1" and r["protecao"] == "biohash_comprometido" and r["grupo"] == "valor")
    assert float(ap["limiar_valor"]) == projeto["limiar_stolen_fold0"]
    rc = next(r for r in vc if r["escopo"] == "fold0" and r["limiar_tipo"] == "recalibrado_validacao"
              and r["grupo"] == "valor" and r["metrica"] == "far_realizada")
    assert rc["far_validacao"] != ""
    f = dict(escopo="fold0", ordem="sorteio", limiar_tipo="recalibrado_validacao", metrica="taxa_aceitacao_genuina")
    assert _val(vc, **f, m_cadastro=3, v_verificacao=2, protecao="biohash_comprometido", grupo="menos_m1_v1") == \
        _val(vc, **f, m_cadastro=3, v_verificacao=2, protecao="biohash_comprometido", grupo="valor") \
        - _val(vc, **f, m_cadastro=1, v_verificacao=1, protecao="biohash_comprometido", grupo="valor")
    assert _val(vc, **f, m_cadastro=2, v_verificacao=3, protecao="biohash_comprometido", grupo="protegido_menos_nao_protegido") == \
        _val(vc, **f, m_cadastro=2, v_verificacao=3, protecao="biohash_comprometido", grupo="valor") \
        - _val(vc, **f, m_cadastro=2, v_verificacao=3, protecao="nao_protegido", grupo="valor")
    ciclo = comum.linhas_csv(saida / "ciclo_de_vida_referencia.csv")
    assert [int(r["sucessos"]) for r in ciclo] == [projeto["ciclo"][0], projeto["ciclo"][1]]
    # Relatório: rótulo, frases fixas e nenhuma palavra vetada.
    texto = (saida / "relatorio.md").read_text(encoding="utf-8")
    assert comum.ROTULO in texto and mod.FRASE_A_NULA in texto and mod.FRASE_SESSAO in texto
    assert "intervalos marginais de 95%, sem ajuste e sem teste" in texto and mod.ROTULO_CICLO in texto
    assert "a sonda de B é a imagem de menor índice" in texto and mod.FRASE_K2[1:] in texto
    assert mod.palavras_vetadas_no_texto(texto) == []
    assert (saida / "fig_varias_capturas.png").stat().st_size > 1000


def test_ponta_a_ponta_divergencia_no_passo_1_para_a_execucao(projeto):
    """Um número publicado alterado faz o controle falhar: a execução para e nenhum número novo é gravado."""
    raiz = projeto["raiz"]
    caminho = raiz / "results" / "teste" / "e1" / "csv" / "bootstrap.csv"
    original = caminho.read_text(encoding="utf-8")
    linhas = comum.linhas_csv(caminho)
    alvo = next(r for r in linhas if r["scope"] == "fold0" and r["analysis"] == "independent" and r["group"] == "diff"
                and r["metric"] == "eer")
    alvo["estimate"] = repr(float(alvo["estimate"]) + 1e-12)
    try:
        common.write_csv(caminho, linhas, list(linhas[0].keys()))
        rasc = raiz / "fora" / "rasc_div"
        with pytest.raises(comum.ControleDeRegressaoFalhou, match="C5 bootstrap.csv independent fold0 diff eer"):
            mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0"])
        saida = rasc / "e1_uso"
        proc = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        assert proc["concluida"] is False and proc["controles_de_regressao"][-1]["ok"] is False
        assert sorted(p.name for p in saida.iterdir()) == ["PROCEDENCIA.json"]
    finally:
        caminho.write_text(original, encoding="utf-8")


def test_ponta_a_ponta_divergencia_no_passo_2_para_a_execucao(projeto):
    """Controle 10: um limiar do ciclo de vida diferente do gravado para a execução antes de qualquer saída."""
    raiz = projeto["raiz"]
    caminho = raiz / "results" / "teste" / "e2" / "dados" / "operacoes_fold0.csv"
    original = caminho.read_text(encoding="utf-8")
    with open(caminho, newline="", encoding="utf-8") as fh:
        linhas = list(csv.DictReader(fh))
    alvo = next(r for r in linhas if r["step"] == "verify_genuine")
    alvo["threshold"] = repr(float(alvo["threshold"]) + 0.0078125)
    try:
        _gravar_operacoes(caminho, linhas)
        rasc = raiz / "fora" / "rasc_div2"
        with pytest.raises(comum.ControleDeRegressaoFalhou, match="C10 Fold 0: valores distintos de threshold"):
            mod.main(["--config", str(projeto["config"]), "--rascunho", str(rasc), "--folds", "0"])
        saida = rasc / "e1_uso"
        assert sorted(p.name for p in saida.iterdir()) == ["PROCEDENCIA.json"]
        assert not (saida / "artefatos").exists()
        proc = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        assert proc["concluida"] is False
        nomes = [c["nome"] for c in proc["controles_de_regressao"]]
        assert any(n.startswith("C8 Fold 0") for n in nomes) and any(n.startswith("C9 Fold 0") for n in nomes)
    finally:
        caminho.write_text(original, encoding="utf-8")


# ============================================================================
# Mini-projeto fabricado
# ============================================================================

def _secao_real() -> dict:
    data = yaml.safe_load((REPO / "configs" / "complementar.yaml").read_text(encoding="utf-8"))
    return copy.deepcopy(data["e1_uso"])


def _config_minima(raiz: Path):
    from irisauth.config import load_config

    (raiz / "configs").mkdir(parents=True, exist_ok=True)
    perfil = {
        "_base_": str(REPO / "configs" / "base.yaml"), "profile": "teste_c06", "project_root": str(raiz),
        "paths": {"raw": "data/raw", "manifests": "data/manifests", "splits": "data/splits", "pairs": "data/pairs",
                  "artifacts": "artifacts/teste", "results": "results/teste"},
        "synthetic": {"seed": 1},
        "e1": {"n_boot": N_BOOT},
    }
    caminho = raiz / "configs" / "teste_c06.yaml"
    caminho.write_text(yaml.safe_dump(perfil, sort_keys=False), encoding="utf-8")
    (raiz / "configs" / "complementar.yaml").write_text(yaml.safe_dump({"e1_uso": _secao_real()}, sort_keys=False),
                                                       encoding="utf-8")
    return load_config(caminho)


def _gravar_pares(cfg, nome: str, ids: list[str], sids: list[str], remover=(), impostores_amostra: float | None = None,
                  rng=None, **meta_extra):
    from irisauth.data import layout

    base = ids[0].split("/")[0]
    n_img = len(ids) // (2 * len(sids))
    suj = np.repeat(np.arange(len(sids)), 2 * n_img)
    cls = np.repeat(np.arange(2 * len(sids)), n_img)
    ia, ib = np.triu_indices(len(ids), 1)
    keep = (cls[ia] == cls[ib]) | (suj[ia] != suj[ib])
    for i, j in remover:
        keep &= ~((ia == i) & (ib == j))
    disponiveis = int(((suj[ia] != suj[ib])).sum())
    if impostores_amostra is not None:
        keep &= (cls[ia] == cls[ib]) | (rng.random(ia.size) < impostores_amostra)
    ia, ib = ia[keep], ib[keep]
    label = (cls[ia] == cls[ib]).astype(np.int8)
    meta = {"identical_rule": layout.IDENTICAL_RULE, "impostor_rule": "exclude_same_subject", "name": nome,
            "dataset": base, "n_images": len(ids), "n_subjects": len(sids), "n_classes": 2 * len(sids),
            "n_genuine": int(label.sum()), "n_genuine_identical_excluded": len(remover),
            "n_impostor": int((label == 0).sum()), "n_impostor_available": disponiveis,
            "impostor_sampled": impostores_amostra is not None, "n_impostor_identical_excluded": 0, **meta_extra}
    arrays = {"image_ids": ids, "idx_a": ia, "idx_b": ib, "label": label, "subjects": sids,
              "subj_a": suj[ia], "subj_b": suj[ib]}
    layout.save_pairset(layout.pairs_path(cfg, nome), arrays, meta)
    return layout.load_pairs(cfg, nome)


def _gravar_operacoes(caminho: Path, linhas: list[dict]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)


def _linhas_boot(escopo, analise, politica, grupos, semente):
    out = []
    for grupo, ests in grupos.items():
        for metrica, e in ests.items():
            out.append({"scope": escopo, "dataset": "thousand", "analysis": analise, "nan_policy": politica,
                        "group": grupo, "metric": metrica, "estimate": e.estimate, "ci_low": e.ci_low,
                        "ci_high": e.ci_high, "ci_level": e.ci_level, "std_error": e.std_error, "boot_mean": e.boot_mean,
                        "n_boot": e.n_boot, "n_valid": e.n_valid, "bootstrap_seed": semente, "n_subjects": S_TESTE})
    return out


@pytest.fixture(scope="module")
def projeto(tmp_path_factory):
    """Mini-projeto com cinco folds, iris codes e embeddings sintéticos e os CSV "publicados" do E1 e do E2."""
    from irisauth.baseline.score import compute_scores, save_scores
    from irisauth.data import layout
    from irisauth.models.scoring import cosine_pair_scores, impostor_threshold_at_fmr
    from irisauth.mvp.thresholds import compute_thresholds
    from irisauth.protection.scenarios import protected_scores

    raiz = tmp_path_factory.mktemp("c06")
    cfg = _config_minima(raiz)
    rng = np.random.default_rng(20261120)
    sementes = bs.fold_bootstrap_seeds(SEMENTE, N_FOLDS)
    sids_t = {k: [f"{100 + 10 * k + s:03d}" for s in range(S_TESTE)] for k in range(N_FOLDS)}
    sids_v = {k: [f"{300 + 10 * k + s:03d}" for s in range(S_VAL)] for k in range(N_FOLDS)}
    pares, pares_v = {}, {}
    for k in range(N_FOLDS):
        ids = _ids(sids_t[k])
        # Pares de arquivos idênticos: no Fold 1, classe 0 (quadros 0 e 4), classe 5 (quadros 2 e 6) e classe 8 (1 e 9).
        remover = [(0, 4), (52, 56), (81, 89)] if k == 0 else [(10 * (k + 1), 10 * (k + 1) + 3)]
        pares[k] = _gravar_pares(cfg, f"thousand_test_fold{k}", ids, sids_t[k], remover=remover, fold=k, part="test")
        pares_v[k] = _gravar_pares(cfg, f"thousand_val_fold{k}", _ids(sids_v[k]), sids_v[k], remover=[(1, 2)],
                                   fold=k, part="val")
    todas = sorted({str(i) for k in range(N_FOLDS) for p in (pares[k], pares_v[k]) for i in p.image_ids})
    # --- iris codes: falhas conhecidas no Fold 1 e 10% ao acaso no resto
    ok = rng.random(len(todas)) > 0.10
    pos = {i: n for n, i in enumerate(todas)}
    t0 = [str(i) for i in pares[0].image_ids]
    ok[pos[t0[0]]] = False                      # classe 0: quadro 00 sem template (FTE com k = 1)
    ok[pos[t0[30]]] = ok[pos[t0[31]]] = False   # classe 3: quadros 00 e 01 sem template (FTE com k = 1 e k = 2)
    for c in range(2 * S_TESTE):                # demais classes do Fold 1 com quadros 00 e 01 válidos
        if c not in (0, 3):
            ok[pos[t0[10 * c]]] = ok[pos[t0[10 * c + 1]]] = True
    base_cls: dict[str, np.ndarray] = {}
    iris, mask = [], []
    for image_id in todas:
        classe = image_id.rsplit("/", 1)[0]
        if classe not in base_cls:
            base_cls[classe] = rng.random(SHAPE) < 0.5
        iris.append(np.packbits(base_cls[classe] ^ (rng.random(SHAPE) < 0.30)))
        mask.append(np.packbits(rng.random(SHAPE) < 0.9))
    iris = np.where(ok[:, None], np.stack(iris), 0).astype(np.uint8)
    mask = np.where(ok[:, None], np.stack(mask), 0).astype(np.uint8)
    codes = layout.codes_path(cfg, "thousand")
    codes.parent.mkdir(parents=True)
    np.savez_compressed(codes, image_ids=np.asarray(todas), ok=ok, iris_codes=iris, mask_codes=mask,
                        code_shape=np.asarray(SHAPE, dtype=np.int32), error=np.asarray(["" if o else "falha" for o in ok]),
                        extract_ms=np.zeros(len(todas), dtype=np.float32),
                        meta=np.asarray(json.dumps({"fingerprint": "teste", "limit": None, "quality_gates": True})))
    with open(codes.parent / "failures.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "error_kind", "error_stage", "error_type", "error"])
        for i, o in zip(todas, ok):
            if not o:
                w.writerow([i, "algoritmo", "vectorization", "VectorizationError", "VectorizationError: x, y"])
    fte_b_k1 = sum(1 for c in range(2 * S_TESTE) if not ok[pos[t0[10 * c]]])
    fte_b_k2 = sum(1 for c in range(2 * S_TESTE) if not ok[pos[t0[10 * c]]] and not ok[pos[t0[10 * c + 1]]])
    # --- escores, embeddings e limiares por fold
    s = {"cnn": {}, "openiris": {}, "resnet50": {}, "biohash_stolen": {}}
    lim, prot_thr = {}, {}
    ops_lim = {}
    for k in range(N_FOLDS):
        p, pv = pares[k], pares_v[k]
        nome = p.name
        sha_p = layout.file_sha256(layout.pairs_path(cfg, nome))
        sb, meta_b = compute_scores(cfg, nome, progress=False)
        save_scores(layout.scores_path(cfg, k, "openiris", nome), sb, {**meta_b, "fold": k})
        s["openiris"][k] = sb
        centros = {c: rng.normal(size=DIM) for c in sorted({i.rsplit("/", 1)[0] for i in todas})}
        emb = np.stack([centros[i.rsplit("/", 1)[0]] + 2.4 * rng.normal(size=DIM) for i in todas]).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        e1 = layout.e1_primary_dir(cfg, k)
        e1.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(e1 / "embeddings_thousand.npz", image_ids=np.asarray(todas), embeddings=emb,
                            meta=np.asarray(json.dumps({"normalized": "l2", "fold": k})))
        sa = cosine_pair_scores(emb, todas, p)
        common.save_scores(layout.scores_path(cfg, k, "cnn", nome), sa,
                           {"system": "cnn", "pairset": nome, "pairs_sha256": sha_p, "fold": k})
        s["cnn"][k] = sa
        gen = p.label == 1
        sr = np.where(gen, rng.normal(0.74, 0.12, gen.size), rng.normal(0.25, 0.12, gen.size)).astype(np.float32)
        common.save_scores(Path(cfg.paths.artifacts) / "e1_variantes" / "resnet50" / f"fold{k}" / f"scores_resnet50_{nome}.npz",
                           sr, {"system": "resnet50", "pairset": nome, "pairs_sha256": sha_p})
        s["resnet50"][k] = sr
        st = protected_scores(emb, todas, p, DIM, token_seed=SEMENTE, scenarios=["stolen"])["stolen"]
        ppath = Path(cfg.paths.artifacts) / "e2" / f"fold{k}" / f"scores_biohash_stolen_{nome}.npz"
        ppath.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ppath, score=st, system=np.asarray("biohash_stolen"), pairset=np.asarray(nome),
                            n_bits=np.asarray(DIM, dtype=np.int32),
                            meta=np.asarray(json.dumps({"reference_side": "idx_a", "token_seed": str(SEMENTE),
                                                        "n_bits": DIM, "pairs_sha256": sha_p})))
        s["biohash_stolen"][k] = st
        # limiares de validação gravados (as mesmas funções do treino e do MVP)
        cos_v = cosine_pair_scores(emb, todas, pv)
        gc, ic = bio.split_scores(cos_v, pv.label)
        cos_thr = {"eer": float(bio.eer_with_threshold(gc, ic)[1]), "fmr_0.01": impostor_threshold_at_fmr(ic, 0.01),
                   "fmr_0.001": impostor_threshold_at_fmr(ic, 0.001)}
        (e1 / "model_meta.json").write_text(json.dumps({"thresholds": cos_thr}), encoding="utf-8")
        sv = protected_scores(emb, todas, pv, DIM, token_seed=SEMENTE, scenarios=["stolen"])["stolen"]
        thr = compute_thresholds(*bio.split_scores(sv, pv.label), fmr_targets=[0.01, 0.001], nan_policy="reject")["thresholds"]
        doc = {"by_bits": {str(DIM): {"scenarios": {"stolen": {"thresholds": thr}}}},
               "unprotected_val_eer": float(bio.eer(gc, ic)), "cosine_thresholds": cos_thr,
               "embeddings_sha256": comum.sha256_arquivo(e1 / "embeddings_thousand.npz"), "token_seed": str(SEMENTE)}
        (e1 / "protected_thresholds.json").write_text(json.dumps(doc), encoding="utf-8")
        lim[k], prot_thr[k] = cos_thr, {**thr, "unprotected_val_eer": doc["unprotected_val_eer"]}
        ops = [{"fold": k, "user_index": 0, "class_id": "thousand:x:L", "warmup": 1, "step": "enroll",
                "gas_variant": "primeiro registro, sem titular", "threshold": ""}]
        ops += [{"fold": k, "user_index": u, "class_id": "thousand:x:L", "warmup": int(u < 5), "step": "verify_genuine",
                 "gas_variant": "verificação, template ativo", "threshold": repr(thr["fmr_0.001"])} for u in range(205)]
        ops += [{"fold": k, "user_index": 0, "class_id": "thousand:x:L", "warmup": 0, "step": "verify_impostor",
                 "gas_variant": "verificação, impostor", "threshold": repr(thr["fmr_0.001"])}]
        _gravar_operacoes(Path(cfg.paths.results) / "e2" / "dados" / f"operacoes_fold{k}.csv", ops)
        ops_lim[k] = thr["fmr_0.001"]
    # --- conjuntos entre sensores (só para a tabela de tentativas)
    rng_s = np.random.default_rng(3)
    for nome, base, prefixo in (("interval_all", "interval", "S1"), ("lamp_all", "lamp", "S2")):
        sids = ["001", "002", "003"]
        ids = [f"{base}/{x}/{e}/{prefixo}{x}{e}{f:02d}" for x in sids for e in ("L", "R") for f in range(1, 5)]
        _gravar_pares(cfg, nome, ids, sids, impostores_amostra=0.5, rng=rng_s)
    publicado = _publicar(cfg, pares, s, sementes)
    # --- seção do bloco com os tamanhos fabricados
    secao = _secao_real()
    secao["bootstrap"]["n_boot"] = N_BOOT
    secao["bootstrap"]["n_individuos_por_fold"] = S_TESTE
    c = secao["controles"]
    n_imp = int((pares[0].label == 0).sum())
    c["pares_teste"].update(n_images=2 * S_TESTE * Q, n_subjects=S_TESTE, n_classes=2 * S_TESTE,
                            n_genuine=[int(pares[k].meta["n_genuine"]) for k in range(N_FOLDS)],
                            n_genuine_identical_excluded=[int(pares[k].meta["n_genuine_identical_excluded"]) for k in range(N_FOLDS)],
                            n_impostor=n_imp, n_impostor_available=n_imp, impostor_sampled=False,
                            n_impostor_identical_excluded=0, impostores_mesmo_lado=n_imp // 2,
                            pares_olhos_opostos_mesmo_individuo=S_TESTE * Q * Q)
    c["pares_validacao"].update(n_images=2 * S_VAL * Q, n_subjects=S_VAL, n_classes=2 * S_VAL,
                                n_genuine=[int(pares_v[k].meta["n_genuine"]) for k in range(N_FOLDS)],
                                n_genuine_identical_excluded=[1] * N_FOLDS,
                                n_impostor=int((pares_v[0].label == 0).sum()), n_impostor_identical_excluded=0)
    C, Cv = 2 * S_TESTE, 2 * S_VAL
    c["transacoes_impostoras_por_fold"] = {"grade": C * (C - 2) * 6, "referencia_fixa": C * (C - 2) * 9,
                                           "varias_capturas_teste": C * (C - 2) * 5,
                                           "varias_capturas_validacao": Cv * (Cv - 2) * 5}
    c["falhas_b_teste"].update(publicado["falhas_b"])
    c["falhas_b_teste"]["linhas_failures_csv"] = int((~ok).sum())
    c["e1_bootstrap"].update(publicado["e1_bootstrap"])
    c["resnet50_x_openiris"].update(publicado["resnet50"])
    c["e2_hipotese"].update(publicado["e2"])
    c["limiares_validacao"].update(
        stolen_eer=[prot_thr[k]["eer"] for k in range(N_FOLDS)],
        **{"stolen_fmr_0.01": [prot_thr[k]["fmr_0.01"] for k in range(N_FOLDS)],
           "stolen_fmr_0.001": [prot_thr[k]["fmr_0.001"] for k in range(N_FOLDS)],
           "cosseno_fmr_0.001": [lim[k]["fmr_0.001"] for k in range(N_FOLDS)]},
        unprotected_val_eer=[prot_thr[k]["unprotected_val_eer"] for k in range(N_FOLDS)])
    ciclo = (163 + 170 + 158 + 160 + 166, 165 + 171 + 160 + 160 + 168)
    c["ciclo_de_vida"] = {"soma_folds_0_a_4": True, "aceito_antes_da_revogacao": [ciclo[0], 1000],
                          "novo_template_aceito": [ciclo[1], 1000]}
    vcy = secao["varias_capturas"]["ciclo_de_vida"]
    vcy["aceito_antes_da_revogacao"].update(sucessos=ciclo[0], n=1000, ic95=[0.79, 0.84])
    vcy["novo_template_aceito"].update(sucessos=ciclo[1], n=1000, ic95=[0.80, 0.85])
    _gravar_renovabilidade(cfg, vcy)
    (raiz / "configs" / "complementar.yaml").write_text(yaml.safe_dump({"e1_uso": secao}, sort_keys=False),
                                                       encoding="utf-8")
    return {"raiz": raiz, "config": cfg.config_path, "cfg": cfg, "publicado": publicado, "fte_b_k1": fte_b_k1,
            "fte_b_k2": fte_b_k2, "limiar_stolen_fold0": ops_lim[0], "ciclo": ciclo}


def _gravar_renovabilidade(cfg, vcy) -> None:
    por_fold = {"Genuíno aceito antes da revogação": [163, 170, 158, 160, 166],
                "Novo template (novo token) aceito": [165, 171, 160, 160, 168]}
    linhas = []
    for desc, vals in por_fold.items():
        for k, v in enumerate(vals):
            linhas.append({"fold": k, "rate": v / 200, "description": desc, "successes": v, "n": 200,
                           "ci_low": 0.7, "ci_high": 0.9, "ci_level": 0.95})
        linhas.append({"fold": k, "rate": 1.0, "description": "Impostor com token roubado rejeitado", "successes": 200,
                       "n": 200, "ci_low": 0.98, "ci_high": 1.0, "ci_level": 0.95})
    for chave in ("aceito_antes_da_revogacao", "novo_template_aceito"):
        d = vcy[chave]
        linhas.append({"fold": "todos", "rate": d["sucessos"] / d["n"], "description": d["descricao"],
                       "successes": d["sucessos"], "n": d["n"], "ci_low": d["ic95"][0], "ci_high": d["ic95"][1],
                       "ci_level": 0.95})
    common.write_csv(Path(cfg.paths.results) / "e2" / "dados" / "renovabilidade.csv", linhas)


def _publicar(cfg, pares, s, sementes) -> dict:
    """CSV "publicados" do E1 e do E2, calculados com as mesmas funções de ``irisauth.metrics``."""
    res = Path(cfg.paths.results)
    met = ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001")
    metricas, boot, falhas, vmet, vboot, hip = [], [], [], [], [], []
    ind, com, r50, e2 = {}, {}, {}, {}
    for k in range(N_FOLDS):
        p = pares[k]
        a, b, r, st = s["cnn"][k], s["openiris"][k], s["resnet50"][k], s["biohash_stolen"][k]
        for sis, v in (("cnn", a), ("openiris", b)):
            for pol in ("reject", "omit"):
                g, i = bio.split_scores(v, p.label)
                summ = bio.summarize_scores(g, i, (0.01, 0.001), pol)
                vals = {"eer": summ["eer"], "fnmr@fmr=0.01": summ["fnmr_at_fmr"][0]["fnmr"],
                        "fnmr@fmr=0.001": summ["fnmr_at_fmr"][1]["fnmr"]}
                for m in met:
                    metricas.append({"fold": k, "dataset": "thousand", "pairset": p.name, "system": sis,
                                     "nan_policy": pol, "metric": m, "value": vals[m]})
        kw = dict(metrics=met, n_boot=N_BOOT, seed=sementes[k], n_subjects=S_TESTE)
        ind[k] = bs.paired_bootstrap(a, b, p.label, p.subj_a, p.subj_b, nan_policy="reject", **kw)
        falta = np.isnan(a) | np.isnan(b)
        com[k] = bs.paired_bootstrap(np.where(falta, np.nan, a).astype(np.float32),
                                     np.where(falta, np.nan, b).astype(np.float32), p.label, p.subj_a, p.subj_b,
                                     nan_policy="omit", **kw)
        r50[k] = bs.paired_bootstrap(r, b, p.label, p.subj_a, p.subj_b, nan_policy="reject", **kw)
        e2[k] = bs.paired_bootstrap(st, a, p.label, p.subj_a, p.subj_b, nan_policy="reject", **kw)
        for nome_a, res_k in (("independent", ind[k]), ("common", com[k])):
            boot += _linhas_boot(f"fold{k}", nome_a, "reject" if nome_a == "independent" else "omit",
                                 {"a": res_k.a, "b": res_k.b, "diff": res_k.diff}, sementes[k])
        gen = p.label == 1
        nb = int(np.isnan(b).sum())
        falhas.append({"fold": k, "dataset": "thousand", "pairset": p.name, "system": "cnn", "n_images": len(p.image_ids),
                       "n_images_without_template": 0, "rate": 0.0, "n_genuine_not_compared": 0,
                       "n_impostor_not_compared": 0})
        img_sem = len(set(p.idx_a[np.isnan(b)]) | set(p.idx_b[np.isnan(b)]))
        falhas.append({"fold": k, "dataset": "thousand", "pairset": p.name, "system": "openiris",
                       "n_images": len(p.image_ids), "n_images_without_template": _sem_template(cfg, p),
                       "rate": img_sem / len(p.image_ids), "n_genuine_not_compared": int(np.isnan(b[gen]).sum()),
                       "n_impostor_not_compared": int(nb - np.isnan(b[gen]).sum())})
        for m in met:
            vmet.append({"exploratory": "true", "variant": "resnet50", "fold": k, "dataset": "thousand",
                         "pairset": p.name, "nan_policy": "reject", "metric": m, "value": r50[k].a[m].estimate})
        for grupo in ("a", "b", "diff"):
            for m in met:
                e = getattr(r50[k], grupo)[m]
                vboot.append({"exploratory": "true", "variant": "resnet50", "scope": f"fold{k}", "dataset": "thousand",
                              "comparison": "vs_openiris", "nan_policy": "reject", "group": grupo, "metric": m,
                              "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high, "ci_level": 0.95,
                              "std_error": e.std_error, "boot_mean": e.boot_mean, "n_boot": e.n_boot,
                              "n_valid": e.n_valid, "bootstrap_seed": sementes[k]})
        for m in met:
            hip.append({"fold": k, "scope": "fold", "mode": "", "protected_system": "biohash_stolen", "metric": m,
                        "estimate_protected": e2[k].a[m].estimate, "estimate_unprotected": e2[k].b[m].estimate,
                        "diff": e2[k].diff[m].estimate, "ci_low": e2[k].diff[m].ci_low, "ci_high": e2[k].diff[m].ci_high})
    agg = {n: bs.aggregate_folds(d, mode="independent", n_folds=N_FOLDS) for n, d in
           (("ind", ind), ("com", com), ("r50", r50), ("e2", e2))}
    boot += _linhas_boot("aggregate", "independent", "reject", agg["ind"].groups, "")
    boot += _linhas_boot("aggregate", "common", "omit", agg["com"].groups, "")
    for grupo in ("a", "b", "diff"):
        for m in met:
            e = agg["r50"].groups[grupo][m]
            vboot.append({"exploratory": "true", "variant": "resnet50", "scope": "aggregate", "dataset": "thousand",
                          "comparison": "vs_openiris", "nan_policy": "reject", "group": grupo, "metric": m,
                          "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high, "ci_level": 0.95,
                          "std_error": e.std_error, "boot_mean": e.boot_mean, "n_boot": e.n_boot,
                          "n_valid": e.n_valid, "bootstrap_seed": ""})
    g = agg["e2"].groups
    for m in met:
        hip.append({"fold": "", "scope": "agregado", "mode": "independent", "protected_system": "biohash_stolen",
                    "metric": m, "estimate_protected": g["a"][m].estimate, "estimate_unprotected": g["b"][m].estimate,
                    "diff": g["diff"][m].estimate, "ci_low": g["diff"][m].ci_low, "ci_high": g["diff"][m].ci_high})
    for nome, base in (("interval_all", "interval"), ("lamp_all", "lamp")):
        for k in range(N_FOLDS):
            falhas.append({"fold": k, "dataset": base, "pairset": nome, "system": "cnn", "n_images": 24,
                           "n_images_without_template": 0, "rate": 0.0, "n_genuine_not_compared": 0,
                           "n_impostor_not_compared": 0})
            falhas.append({"fold": k, "dataset": base, "pairset": nome, "system": "openiris", "n_images": 24,
                           "n_images_without_template": 1, "rate": 1 / 24, "n_genuine_not_compared": 3,
                           "n_impostor_not_compared": 7})
    csvdir = res / "e1" / "csv"
    common.write_csv(csvdir / "metricas_por_fold.csv", metricas)
    common.write_csv(csvdir / "bootstrap.csv", boot)
    common.write_csv(csvdir / "falhas_extracao.csv", falhas)
    common.write_csv(csvdir / "exploratorio_variantes_metricas.csv", vmet)
    common.write_csv(csvdir / "exploratorio_variantes_bootstrap.csv", vboot)
    common.write_csv(res / "e2" / "dados" / "hipotese.csv", hip)
    gi = agg["ind"].groups
    fb = [r for r in falhas if r["system"] == "openiris" and r["dataset"] == "thousand"]
    return {
        "agg_diff_eer": gi["diff"]["eer"].estimate,
        "falhas_b": {"n_images_without_template": [r["n_images_without_template"] for r in fb],
                     "n_genuine_not_compared": [r["n_genuine_not_compared"] for r in fb],
                     "n_impostor_not_compared": [r["n_impostor_not_compared"] for r in fb]},
        "e1_bootstrap": {
            "diff_eer_por_fold": [[ind[k].diff["eer"].estimate, ind[k].diff["eer"].ci_low, ind[k].diff["eer"].ci_high]
                                  for k in range(N_FOLDS)],
            "agregado_a_eer": gi["a"]["eer"].estimate, "agregado_b_eer": gi["b"]["eer"].estimate,
            "agregado_diff_eer": [gi["diff"]["eer"].estimate, gi["diff"]["eer"].ci_low, gi["diff"]["eer"].ci_high],
            "agregado_diff_fnmr_fmr_0.001": [gi["diff"]["fnmr@fmr=0.001"].estimate, gi["diff"]["fnmr@fmr=0.001"].ci_low,
                                             gi["diff"]["fnmr@fmr=0.001"].ci_high],
            "pares_em_comum_agregado_diff_eer": [agg["com"].groups["diff"]["eer"].estimate,
                                                 agg["com"].groups["diff"]["eer"].ci_low,
                                                 agg["com"].groups["diff"]["eer"].ci_high]},
        "resnet50": {"agregado_a_eer": [agg["r50"].groups["a"]["eer"].estimate, agg["r50"].groups["a"]["eer"].ci_low,
                                        agg["r50"].groups["a"]["eer"].ci_high],
                     "agregado_diff_eer": [agg["r50"].groups["diff"]["eer"].estimate,
                                           agg["r50"].groups["diff"]["eer"].ci_low,
                                           agg["r50"].groups["diff"]["eer"].ci_high]},
        "e2": {"estimativa_protegido_eer": [e2[k].a["eer"].estimate for k in range(N_FOLDS)],
               "diff_eer_por_fold": [[e2[k].diff["eer"].estimate, e2[k].diff["eer"].ci_low, e2[k].diff["eer"].ci_high]
                                     for k in range(N_FOLDS)],
               "agregado_diff_eer": [g["diff"]["eer"].estimate, g["diff"]["eer"].ci_low, g["diff"]["eer"].ci_high]},
    }


def _sem_template(cfg, p) -> int:
    from irisauth.baseline.codes import load_codes
    from irisauth.data import layout

    codes = load_codes(layout.codes_path(cfg, "thousand"))
    rows = p.align(codes.image_ids)
    return int((~codes.ok[rows]).sum())
