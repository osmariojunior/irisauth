"""Bloco X03 da extensão de 20/11/2026: análise sobre escores FABRICADOS [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md``, seções 4.6 a 4.10, 5.3,
7 e 10.3. O que se testa: as três leituras contra uma conta direta; os rótulos de 7.3 (os três e o agregado parcial);
a regra 4.8 nos dois lados do limite, inclusive o valor exato 0,30 p.p.; a frase condicional de 7.4 para
|D| < 0,30 p.p. sem extensão do braço C; o ``R0`` com a média tirada só das imagens com geometria; os controles CR7 a
CR11 falhando quando um número é alterado; o intervalo t com 4 graus de liberdade; as etapas ``r0``, ``controle_c`` e
``analisar`` de ponta a ponta num perfil fabricado. Sem TensorFlow; nenhum número é resultado.

X03, AJUSTE de 21/11/2026 (adendo 7, D5 a D8): agregado parcial com um fold só (S2 só no fold de índice 0; C com a
extensão lançada e só o fold de índice 0 com modelo), frase de 7.9 de fold sem modelo de C só nos folds lançados,
frase de incerteza do agregado parcial e prazo por extenso no relatório.

X03, AJUSTE de 21/11/2026 (adendo 7, D10 a D15): rótulo de S1 − C sem parênteses aninhados, prazo por extenso dentro de
parênteses, fold de índice 0 de C sem modelo, número de folds do perfil nas frases de 7.9 e da D7, "No único fold com
modelo," com k = 1, G3 (b) sem R0 e os registros das etapas r0 e controle_c na análise; os ramos "menor" e "sem
diferença demonstrada" com k = 1 de ponta a ponta.

X03, AJUSTE de 21/11/2026 (adendo 7, D17 a D22): o registro de falha da etapa controle_c recusado pela análise final
com modelo de C no Fold 1; a frase de vários critérios não lidos (histórico curto); a frase fixa de 7.4 sem modelo de C
no Fold 1; o contraste S1 − C do Fold 1 na seção 7.7 (com e sem modelo de S1 nesse fold); a frase de extensão de 7.7
com S1 sem nenhum modelo; o número de folds do perfil nas frases de 7.4 a 7.6 com agregado completo.

X03, AJUSTE de 22/11/2026 (adendo 11, D23 e D24): o contraste sem par usado com o rótulo "não calculado" e os campos
numéricos vazios, num fold e no agregado (o fold sem par fora do agregado), e as frases de 7.4 a 7.8 que citariam o
número; um mundo fabricado em que S1 − B e S2 − B não têm par em comum no Interval (B sem escore nos pares com
geometria) e têm no Thousand; a recusa pelo resumo do X02 com ``pode_comecar`` falso num perfil que não é de resultado.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.data import layout, preprocess, segcache
from irisauth.experiments import common
from irisauth.experiments.a1 import base, x03_segmentacao as x03
from irisauth.metrics import biometric

from extensao_x03_fabricados import escrever_variantes, fabricar_segcache
from test_e1_analysis import FOLDS, build_e1, profile, simulate  # noqa: F401 - ``profile`` é a fixture do perfil sintético


# ----------------------------------------------------------------------------
# Regras puras
# ----------------------------------------------------------------------------

def test_rotulos_da_secao_7_3():
    assert x03.rotulo_agregado(-0.01, -0.02, -0.001, [-0.01, -0.02, -0.005, -0.01, -0.001]) == "menor"
    assert x03.rotulo_agregado(-0.01, -0.02, -0.001, [-0.01, -0.02, 0.0, -0.01, -0.001]) == "sem diferença demonstrada"
    assert x03.rotulo_agregado(-0.01, -0.02, 0.001, [-0.01] * 5) == "sem diferença demonstrada"
    assert x03.rotulo_agregado(0.02, 0.01, 0.03, [0.02, 0.01, 0.03, 0.02, 0.025]) == "maior"
    assert x03.rotulo_agregado(0.02, 0.01, 0.03, [0.02, 0.01, -0.001, 0.02, 0.025]) == "sem diferença demonstrada"
    assert x03.rotulo_agregado(0.0, -0.01, 0.01, [0.0] * 5) == "sem diferença demonstrada"
    # AUC: o rótulo é sobre 1 − AUC (maior AUC = erra menos)
    assert x03.rotulo_agregado(0.01, 0.005, 0.02, [0.01] * 5, metrica="auc") == "menor"
    assert x03.rotulo_agregado(-0.01, -0.02, -0.005, [-0.01] * 5, metrica="auc") == "maior"
    assert x03.rotulo_do_fold(-0.02, -0.001) == "abaixo de zero"
    assert x03.rotulo_do_fold(0.001, 0.02) == "acima de zero"
    assert x03.rotulo_do_fold(-0.001, 0.02) == "inclui zero"
    assert x03.rotulo_do_fold(0.001, 0.02, metrica="auc") == "abaixo de zero"


def test_rotulo_do_agregado_parcial():
    from irisauth.metrics.bootstrap import Estimate, PairedBootstrapResult

    est = Estimate.from_samples("eer", -0.01, np.linspace(-0.02, -0.001, 100), 0.95)
    res = PairedBootstrapResult(a={"eer": est}, b={"eer": est}, diff={"eer": est}, meta={})
    linha = x03._linha_contraste("S1-A0", "thousand", "agregado", "comum", "eer", res, n_folds=4,
                                 por_fold=[-0.01, -0.02, -0.01, -0.005], n_planejados=5)
    assert linha["rotulo"] == "menor (agregado parcial, 4 de 5 folds)"
    assert linha["n_folds_abaixo_de_zero"] == 4 and linha["n_folds_acima_de_zero"] == 0


def test_regra_4_8_nos_dois_lados_do_limite_e_no_valor_exato():
    assert x03.regra_de_extensao(0.003, 0.0) is True              # 0,30 p.p. exatos: estende
    assert x03.regra_de_extensao(0.0, -0.003) is True
    assert x03.regra_de_extensao(0.0029999, 0.0029999) is False
    assert x03.regra_de_extensao(-0.0031, 0.001) is True
    assert x03.regra_de_extensao(0.0, 0.0) is False


def test_intervalo_t_com_quatro_graus_de_liberdade():
    d = [0.01, 0.02, 0.015, 0.012, 0.018]
    lo, hi = x03.intervalo_t4(d)
    meia = 2.776 * np.std(d, ddof=1) / math.sqrt(5)
    assert lo == pytest.approx(np.mean(d) - meia, abs=1e-15) and hi == pytest.approx(np.mean(d) + meia, abs=1e-15)
    assert all(math.isnan(v) for v in x03.intervalo_t4(d[:4]))     # só com os cinco folds


def test_frases_por_rotulo_e_ordem_quando_o_braco_nao_converge():
    menor = x03.frase_74_comum("S1", "menor", 0.01, 0.015, -0.005, -0.007, -0.002, 5, 70000)
    assert "negativa nos 5 folds" in menor and "custou 0,50 p.p." in menor and "o recorte da íris" in menor
    sem = x03.frase_74_comum("S2", "sem diferença demonstrada", 0.01, 0.011, -0.001, -0.004, 0.002, 3, 70000)
    assert "negativa em 3 de 5 folds" in sem and "não demonstrou diferença" in sem
    maior = x03.frase_74_comum("S1", "maior", 0.03, 0.015, 0.015, 0.01, 0.02, 0, 70000)
    assert "localizar a íris não reduziu o erro" in maior
    nao = x03.frase_79_nao_atendeu("S1", "G2", "train_acc_no_margin de 0,050", "0,10")
    assert x03.ordenar_frases_com_convergencia(menor, "menor", nao) == [menor, nao]
    ordem = x03.ordenar_frases_com_convergencia(maior, "maior", nao)
    assert ordem[0] == nao and ordem[1].endswith(x03.FECHO_79 + ".")
    assert x03.ordenar_frases_com_convergencia(maior, "maior", None) == [maior]
    assert "0,30 p.p." in x03.frase_74_abaixo_do_limite(0.001)
    assert "estendido aos cinco folds" in x03.frase_77(0.004, 0.001, True, True,
                                                        {"diferenca": -0.002, "ic_baixo": -0.004, "ic_alto": 0.0,
                                                         "rotulo": "sem diferença demonstrada"})
    assert "não foi executada por prazo" in x03.frase_77(0.004, 0.001, False, True, None, "2026-11-29T20:00:00-0300")
    assert "abaixo do limite de 0,30 p.p." in x03.frase_77(0.001, 0.002, None, False)
    for texto in (menor, sem, maior, nao, x03.frase_75("maior", 0.01, 0.02, 0.01, 0.005, 0.015, 5)):
        x03.conferir_palavras(texto)
    with pytest.raises(base.ErroExtensao):
        x03.conferir_palavras("o resultado confirma a hipótese")


# ----------------------------------------------------------------------------
# Leituras contra uma conta direta e R0
# ----------------------------------------------------------------------------

def _conjunto_fabricado(rng, n_subj=12, por_classe=3):
    """PairSet fabricado (genuínos dentro do indivíduo, impostores entre indivíduos) e escores com NaN."""
    ids, subj = [], []
    for s in range(n_subj):
        for k in range(por_classe):
            ids.append(f"s{s:02d}_{k}")
            subj.append(s)
    subj = np.asarray(subj)
    a, b = np.triu_indices(len(ids), 1)
    label = (subj[a] == subj[b]).astype(np.int8)
    pairs = layout.PairSet(name="fabricado", image_ids=np.asarray(ids), idx_a=a.astype(np.int32), idx_b=b.astype(np.int32),
                           label=label, subjects=np.asarray([f"s{s:02d}" for s in range(n_subj)]),
                           subj_a=subj[a].astype(np.int32), subj_b=subj[b].astype(np.int32), meta={})
    geo_img = np.ones(len(ids), bool)
    geo_img[[1, 7, 20]] = False
    com = geo_img[a] & geo_img[b]
    a0 = simulate(pairs, 3.0, rng)
    s1 = np.where(com, simulate(pairs, 3.5, rng), np.nan).astype(np.float32)
    b_ = simulate(pairs, 4.0, rng)
    b_[~com | (rng.random(len(label)) < 0.05)] = np.nan
    cj = x03.Conjunto(base="thousand", fold=0, nome="fabricado", pairs=pairs, com_geometria=com,
                      scores={"A0": a0, "S1": s1, "B": b_.astype(np.float32), "C": simulate(pairs, 3.2, rng)})
    return cj


def test_tres_leituras_contra_conta_direta():
    rng = np.random.default_rng(11)
    cj = _conjunto_fabricado(rng)
    av = x03.Avaliador(cj, {"por_fold": [3224495823], "conjunta": {}, "n_boot": 50, "ci_level": 0.95})
    label = cj.pairs.label

    def eer(score, policy, keep=None):
        s = score if keep is None else score[keep]
        g, i = biometric.split_scores(s, label if keep is None else label[keep])
        return biometric.eer(g, i, policy)

    r = av.contraste("S1", "A0", "reject")
    assert r.a["eer"].estimate == pytest.approx(eer(cj.scores["S1"], "reject"), abs=1e-12)
    assert r.b["eer"].estimate == pytest.approx(eer(cj.scores["A0"], "reject"), abs=1e-12)
    o = av.contraste("S1", "A0", "omit")
    assert o.a["eer"].estimate == pytest.approx(eer(cj.scores["S1"], "omit"), abs=1e-12)
    c = av.contraste("S1", "A0", "comum")
    assert c.a["eer"].estimate == pytest.approx(eer(cj.scores["S1"], "omit", cj.com_geometria), abs=1e-12)
    assert c.b["eer"].estimate == pytest.approx(eer(cj.scores["A0"], "omit", cj.com_geometria), abs=1e-12)
    assert c.meta["n_genuinos_usados"] == int((label[cj.com_geometria] == 1).sum())
    # C e A0 têm escore em todos os pares: a leitura de pares em comum de C − A0 é a dos pares com geometria
    cc = av.contraste("C", "A0", "comum")
    assert cc.a["eer"].estimate == pytest.approx(eer(cj.scores["C"], "omit", cj.com_geometria), abs=1e-12)
    assert cc.meta["n_genuinos_usados"] == c.meta["n_genuinos_usados"]
    assert av.contraste("C", "A0", "reject").meta["n_genuinos_usados"] == int((label == 1).sum())
    cb = av.contraste("S1", "B", "comum")
    usados = ~np.isnan(cj.scores["B"]) & ~np.isnan(cj.scores["S1"])
    assert cb.a["eer"].estimate == pytest.approx(eer(cj.scores["S1"], "omit", usados), abs=1e-12)
    # é o que paired_bootstrap faz, com as mesmas multiplicidades
    from irisauth.metrics.bootstrap import paired_bootstrap

    ref = paired_bootstrap(cj.scores["S1"], cj.scores["A0"], label, cj.pairs.subj_a, cj.pairs.subj_b,
                           metrics=x03.METRICAS, n_boot=50, seed=3224495823, n_subjects=cj.n_subjects)
    for m in x03.METRICAS:
        assert r.diff[m].estimate == ref.diff[m].estimate and np.array_equal(r.diff[m].samples, ref.diff[m].samples, equal_nan=True)


def test_r0_com_a_media_so_das_imagens_com_geometria():
    rng = np.random.default_rng(5)
    cj = _conjunto_fabricado(rng)
    imgs = rng.integers(0, 256, size=(len(cj.pairs.image_ids), 6, 6), dtype=np.uint8)
    x = imgs.reshape(len(imgs), -1).astype(np.float64)
    direto_media = x.mean(axis=0)
    y = x - direto_media
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    score = np.einsum("ij,ij->i", y[cj.pairs.idx_a], y[cj.pairs.idx_b])
    g, i = biometric.split_scores(score, cj.pairs.label)
    assert x03.r0_de_pixels(imgs, cj.pairs) == pytest.approx(biometric.eer(g, i), abs=1e-12)
    # com a média de outro conjunto de imagens, o valor muda (a média entra na conta)
    outra = rng.integers(0, 256, size=(5, 6, 6), dtype=np.uint8)
    assert x03.r0_de_pixels(imgs, cj.pairs, outra) != x03.r0_de_pixels(imgs, cj.pairs)


# ----------------------------------------------------------------------------
# Controles CR7 a CR11
# ----------------------------------------------------------------------------

@pytest.fixture()
def execucao(smoke_cfg, tmp_path):
    params = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "extensao_a1.yaml").read_text(
        encoding="utf-8"))["x03_segmentacao"]
    return base.Execucao(smoke_cfg, "x03_segmentacao", parametros=params, rascunho=tmp_path / "rascunho")


def test_controles_cr7_a_cr11_falham_quando_um_numero_e_alterado(execucao, tmp_path):
    ex = execucao
    pontuais = {("A0", "thousand", 0, "reject"): {"eer": 0.02}, ("B", "thousand", 0, "reject"):
                {"eer": 0.13, "n_genuinos_sem_comparacao": 10}, ("B", "thousand", 0, "omit"): {"eer": 0.005}}
    certo = {"eer_a0": {"thousand": [0.02]}, "eer_b": {"reject": {"thousand": [0.13]}, "omit": {"thousand": [0.005]}},
             "genuinos_sem_comparacao_b": [10]}
    x03.controle_cr7_cr8(ex, pontuais, certo)
    for errado in ({**certo, "eer_a0": {"thousand": [0.0200000001]}},
                   {**certo, "eer_b": {"reject": {"thousand": [0.13]}, "omit": {"thousand": [0.0051]}}},
                   {**certo, "genuinos_sem_comparacao_b": [11]}):
        with pytest.raises(base.ControleDeRegressaoFalhou):
            x03.controle_cr7_cr8(ex, pontuais, errado)
    from irisauth.metrics.bootstrap import Estimate

    est = Estimate.from_samples("eer", -0.1, np.linspace(-0.12, -0.08, 100), 0.95)
    x03.controle_cr9(ex, {("thousand", "agregado", "reject"): est},
                     {("thousand", "agregado", "reject"): (est.estimate, est.ci_low, est.ci_high)})
    with pytest.raises(base.ControleDeRegressaoFalhou):
        x03.controle_cr9(ex, {("thousand", "agregado", "reject"): est},
                         {("thousand", "agregado", "reject"): (est.estimate, est.ci_low + 1e-15, est.ci_high)})
    com = np.array([True, True, False, True])
    s1 = np.array([0.1, 0.2, np.nan, 0.3], dtype=np.float32)
    x03.controle_cr10(ex, "x", {"S1": s1, "S2": s1.copy(), "C": np.zeros(4, np.float32)}, com)
    with pytest.raises(base.ControleDeRegressaoFalhou):
        x03.controle_cr10(ex, "x", {"S1": s1, "S2": np.array([np.nan, 0.2, 0.1, 0.3], np.float32)}, com)
    with pytest.raises(base.ControleDeRegressaoFalhou):
        x03.controle_cr10(ex, "x", {"C": np.array([np.nan, 0, 0, 0], np.float32)}, com)
    modelo, emb, pares = (tmp_path / n for n in ("m.keras", "e.npz", "p.npz"))
    for p, conteudo in ((modelo, b"m"), (emb, b"e"), (pares, b"p")):
        p.write_bytes(conteudo)
    meta = {"model_sha256": layout.file_sha256(modelo), "embeddings_sha256": layout.file_sha256(emb),
            "pairs_sha256": layout.file_sha256(pares)}
    x03.controle_cr11(ex, "x", "S1", meta, modelo, emb, pares)
    with pytest.raises(base.ControleDeRegressaoFalhou):
        x03.controle_cr11(ex, "x", "S1", {**meta, "embeddings_sha256": "0" * 64}, modelo, emb, pares)


# ----------------------------------------------------------------------------
# Etapas de ponta a ponta, num perfil fabricado
# ----------------------------------------------------------------------------

def _historico(caminho: Path, n: int = 25, bom: bool = True) -> None:
    linhas = []
    for e in range(1, n + 1):
        acc = min(0.99, 0.05 * e) if bom else 0.005
        linhas.append({"epoch": e, "loss_no_margin": max(0.5, 9.0 - 0.5 * e) if bom else 9.5, "train_acc_no_margin": acc,
                       "val_eer": max(0.02, 0.3 - 0.02 * e) if bom else 0.4})
    with caminho.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def _escrever_braco(cfg, braco: str, fold: int, rng, geos, escala: float | None, bom: bool = True) -> None:
    from irisauth.models.variants import load_variant_config

    vcfg = load_variant_config(cfg.config_path, x03.BRACOS[braco])
    pasta = layout.e1_dir(vcfg, fold)
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "model.keras").write_bytes(f"{braco}-{fold}".encode())
    meta = {"fold": fold, "fold_seed": layout.fold_seed(cfg, fold), "model_sha256": layout.file_sha256(pasta / "model.keras"),
            "fingerprint": f"fabricada-{braco}-{fold}", "num_classes": 28, "steps_per_epoch": 3, "epochs_run": 25,
            "best_epoch": 20, "stop_reason": "early_stopping", "first_full_margin_epoch": 11, "val_eer": 0.05,
            "train_seconds": 1.0, "extensions": [], "resumed_at_epochs": [], "code_id": None,
            "data": {"n_train_images": 50}, "segments": [{"started_at": "2026-11-22T10:00:00-0300"}]}
    (pasta / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _historico(pasta / "history.csv", bom=bom)
    for base_nome in ("thousand", "interval", "lamp"):
        nome = x03.nome_do_conjunto(base_nome, fold)
        pares = layout.load_pairs(cfg, nome)
        emb = layout.embeddings_path(vcfg, fold, base_nome)
        emb.write_bytes(f"emb-{braco}-{fold}-{base_nome}".encode())
        a0, _ = common.load_scores(common.scores_file(cfg, fold, "cnn", nome))
        com = x03.geometria_por_par(pares, geos[base_nome])
        if escala is None:
            score = a0.copy()
        else:
            score = simulate(pares, escala, rng)
        if braco != "C":
            score = np.where(com, score, np.nan).astype(np.float32)
        nan = np.isnan(score)
        common.save_scores(common.scores_file(vcfg, fold, x03.BRACOS[braco], nome), score.astype(np.float32), {
            "system": x03.BRACOS[braco], "pairset": nome, "fold": fold, "profile": cfg.profile,
            "pairs_sha256": layout.file_sha256(layout.pairs_path(cfg, nome)), "model_sha256": meta["model_sha256"],
            "embeddings_sha256": layout.file_sha256(emb), "n_images": len(pares.image_ids),
            "n_images_without_template": int((~np.isin(np.asarray(pares.image_ids).astype(str),
                                                       [i for i, f in zip(geos[base_nome].image_ids,
                                                                          geos[base_nome].has_geometry) if f])).sum())
            if braco != "C" else 0, "n_nan": int(nan.sum())})


@pytest.fixture(scope="module")
def fabricado(profile, tmp_path_factory):  # noqa: F811 - fixture importada
    from irisauth.config import load_config

    raiz = tmp_path_factory.mktemp("x03_fabricado")
    cfg = build_e1(profile, raiz, a_dprime=3.0, b_dprime=5.0, b_fail_fraction=0.0, latency=False)
    escrever_variantes(Path(cfg.config_path))
    cfg = load_config(cfg.config_path)
    manifest = layout.load_manifest(cfg, "thousand")
    sem = {"thousand": [int(r) for r in range(0, len(manifest), 9)], "interval": [0, 5], "lamp": [3]}
    fabricar_segcache(cfg, sem)
    for b in ("thousand", "interval", "lamp"):
        preprocess.build_cache(cfg, b)
    geos = {b: segcache.load_geometry(cfg, b) for b in ("thousand", "interval", "lamp")}
    rng = np.random.default_rng(99)
    for fold in FOLDS:
        _escrever_braco(cfg, "S1", fold, rng, geos, None)            # S1 = A0 nos pares com geometria
        _escrever_braco(cfg, "S2", fold, rng, geos, 1.5)             # S2 bem pior
    _escrever_braco(cfg, "C", 0, rng, geos, None)                    # C = A0: d = 0, a regra não manda estender
    r0 = x03.main(["--config", str(cfg.config_path), "--etapa", "r0"])
    cc = x03.main(["--config", str(cfg.config_path), "--etapa", "controle_c"])
    an = x03.main(["--config", str(cfg.config_path), "--etapa", "analisar"])
    return cfg, (r0, cc, an)


def test_etapas_de_ponta_a_ponta_no_perfil_fabricado(fabricado):
    cfg, codigos = fabricado
    assert codigos == (0, 0, 0)
    saida = Path(cfg.paths.results) / "x03_segmentacao"
    for nome in ("r0_por_braco.csv", "cache_resumo.csv", "controle_c.csv", "treino_por_braco.csv", "metricas.csv",
                 "contrastes.csv", "entre_sensores.csv", "posicao_entre_a0_e_b.csv", "resumo.json", "relatorio.md",
                 "PROCEDENCIA.json", "fig_x03_det_thousand.png", "fig_x03_contrastes.png",
                 "etapas/r0/PROCEDENCIA.json", "etapas/controle_c/PROCEDENCIA.json"):
        assert (saida / nome).is_file(), nome
    for nome, colunas in x03.COLUNAS.items():
        with (saida / nome).open(encoding="utf-8") as fh:
            assert next(csv.reader(fh)) == [*colunas, "rotulo_extensao"], nome
    procedencia = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert procedencia["concluida"] is True and procedencia["oficial"] is True
    assert procedencia["resultado_experimental"] is False                 # fumaça
    nomes = [c["nome"] for c in procedencia["controles"]]
    assert any(n.startswith("CR10") for n in nomes) and any(n.startswith("CR11") for n in nomes)
    assert any(c.get("nao_se_aplica") and c["nome"] == "CR7" for c in procedencia["controles"])
    relatorio = (saida / "relatorio.md").read_text(encoding="utf-8")
    assert "EXTENSÃO, post hoc" in relatorio and "DADOS SINTÉTICOS" in relatorio
    # seção 4.8: a decisão da regra vai ao relatório com data e hora (correção da verificação, agente de IA)
    assert "Decisão da regra 4.8 registrada em 20" in relatorio and "a regra não manda estender" in relatorio
    x03.conferir_palavras(relatorio)
    for declaracao in x03.DECLARACOES:
        assert declaracao in relatorio


def test_r0_e_cache_resumo(fabricado):
    cfg, _ = fabricado
    saida = Path(cfg.paths.results) / "x03_segmentacao"
    r0 = {l["braco"]: l for l in csv.DictReader((saida / "r0_por_braco.csv").open(encoding="utf-8"))}
    assert set(r0) == {"A0", "S1", "S2", "C"}
    # S1 e C usam os mesmos pares (com geometria); A0 usa todos
    assert int(r0["S1"]["n_genuinos"]) == int(r0["C"]["n_genuinos"]) < int(r0["A0"]["n_genuinos"])
    resumo = list(csv.DictReader((saida / "cache_resumo.csv").open(encoding="utf-8")))
    assert {(l["base"], l["entrada"]) for l in resumo} == {(b, k) for b in ("thousand", "interval", "lamp")
                                                         for k in ("iris_crop", "iris_mask")}
    assert all(float(l["diametro_recorte"]) == 120.0 for l in resumo)


def test_contrastes_rotulos_e_frase_condicional_da_secao_7_4(fabricado):
    cfg, _ = fabricado
    saida = Path(cfg.paths.results) / "x03_segmentacao"
    linhas = list(csv.DictReader((saida / "contrastes.csv").open(encoding="utf-8")))
    ag = {(l["contraste"], l["base"], l["leitura"], l["metrica"]): l for l in linhas
          if l["escopo"] in ("agregado", "media_dos_modelos")}
    s1 = ag[("S1-A0", "thousand", "comum", "eer")]
    assert float(s1["diferenca"]) == 0.0 and s1["rotulo"] == "sem diferença demonstrada"
    assert ag[("S2-A0", "thousand", "comum", "eer")]["rotulo"] == "maior"
    assert ag[("S2-S1", "thousand", "comum", "eer")]["rotulo"] == "maior"
    # C só no Fold 1: sem linha agregada (seção 7.7), com a linha do fold
    assert not any(k[0] in ("C-A0", "S1-C", "S2-C") for k in ag)
    assert any(l["contraste"] == "S1-C" and l["escopo"] == "fold 0" for l in linhas)
    # Interval e Lamp: média dos três modelos
    assert ("S1-A0", "interval", "comum", "eer") in ag and ("S2-B", "lamp", "comum", "eer") in ag
    resumo = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))
    frases = resumo["frases"]
    s1_frases = frases["comparacao_principal"]["S1"]
    assert any("menor, em módulo, que o limite de 0,30 p.p." in f for f in s1_frases)
    assert any(f.startswith("Entre os dois braços mudam") for f in s1_frases)
    assert "não foi estendido" in frases["controle_c"]
    assert any("atendeu aos critérios G1, G2 e G3" in f for f in frases["treino"])
    controle_c = list(csv.DictReader((saida / "controle_c.csv").open(encoding="utf-8")))[0]
    assert controle_c["regra_manda_estender"] == "false" and float(controle_c["d_todos"]) == 0.0
    assert controle_c["limite_de_data_e_hora"] == "2026-11-29T20:00:00-0300"


def test_cr10_conta_os_pares_sem_geometria(fabricado):
    cfg, _ = fabricado
    procedencia = json.loads((Path(cfg.paths.results) / "x03_segmentacao" / "PROCEDENCIA.json").read_text(
        encoding="utf-8"))
    cr10 = [c for c in procedencia["controles"] if c["nome"].startswith("CR10") and "pares com NaN de S1" in c["nome"]]
    assert cr10 and all(c["ok"] and c["obtido"] == c["esperado"] > 0 for c in cr10)


# ----------------------------------------------------------------------------
# Todas as frases fixadas (seção 7), em cada ramo
# ----------------------------------------------------------------------------

ROTULOS = ("menor", "sem diferença demonstrada", "maior")


@pytest.mark.parametrize("rotulo", ROTULOS)
@pytest.mark.parametrize("braco", ("S1", "S2"))
def test_frases_de_7_4_a_7_8_em_cada_rotulo(rotulo, braco):
    entrada = x03.PALAVRA_DA_ENTRADA[braco]
    textos = []
    f74 = x03.frase_74_comum(braco, rotulo, 0.012, 0.015, -0.003, -0.005, -0.001, 5, 76000)
    textos.append(f74)
    assert ("pares em que o open-iris localiza a íris nas duas imagens" in f74)
    f74r = x03.frase_74_reject(braco, rotulo, 0.13, 0.02, 0.11, 0.10, 0.12, 0.134)
    textos.append(f74r)
    assert ("esse piso era conhecido antes do treino" in f74r) == (rotulo == "maior")
    assert ("A vantagem de A0 de produzir escore para toda imagem não compensou" in f74r) == (rotulo != "maior")
    assert "13,40%" in f74r
    f75 = x03.frase_75(rotulo, 0.012, 0.016, 0.004, 0.001, 0.007, 5)
    textos.append(f75)
    assert f75.endswith("e há um treino por braço e por fold.")
    assert ("Um sistema descrito como reconhecimento pela íris deveria ser comparado com S2" in f75) == (rotulo == "maior")
    f76 = x03.frase_76(braco, rotulo, 0.012, 0.005, 0.007, 0.004, 0.01, 0.012, 0.42)
    textos.append(f76)
    # 7.6 e 7.8 usam "{o recorte | o recorte mascarado}" (correção da verificação, agente de IA, 21/11/2026)
    artigo = x03.ARTIGO_DA_ENTRADA[braco]
    assert f"a CNN sobre {artigo} " in f76 and f76.endswith("o código de íris do open-iris não é treinado.")
    assert ("o recorte da íris" in f76) is False and ("o recorte da íris" in f74) == (braco == "S1" and rotulo == "menor")
    assert ("o recorte da íris" in x03.frase_78(braco, "lamp", rotulo, 0.05, 0.17, -0.12, -0.14, -0.10, 5, 0.04, 0.15,
                                                4.0, 0.03, 0.01, 0.05)) is False
    assert entrada in f74 if rotulo == "menor" else artigo in f74
    assert ("a rede cobriu 0,42 dessa distância" in f76) == (rotulo == "maior")
    f78 = x03.frase_78(braco, "interval", rotulo, 0.05, 0.17, -0.12, -0.14, -0.10, 5, 0.04, 0.15, 4.0,
                       0.03, 0.01, 0.05)
    textos.append(f78)
    assert "No Interval" in f78 and "Os cinco modelos são avaliados nos mesmos pares" in f78
    assert ("errou menos no Interval" in f78) == (rotulo == "menor")
    assert ("A entrada localizada não reduziu o erro no Interval" in f78) == (rotulo == "maior")
    textos += [x03.frase_74_omit(braco, 0.004, 0.02), x03.segue_sempre_74(46.3)]
    for t in textos:
        x03.conferir_palavras(t)
        assert "—" not in t


def test_frases_de_7_6_7_7_7_9_e_7_2():
    assert "(13,40% e 13,50% dos genuínos)" in x03.frase_76_reject(0.134, 0.135, 0.001, -0.002, 0.004)
    lamp = x03.frase_76_lamp(9, 362, 19)
    assert "(9 contra 362)" in lamp and "estão 19 em que o open-iris acusa" in lamp
    assert "atendeu aos critérios G1, G2 e G3" in x03.frase_79_atendeu("S1", 0.2311)
    assert "0,2311" in x03.frase_79_atendeu("S1", 0.2311)
    assert "usa 4 de 5 folds" in x03.frase_79_sem_modelo("S2", 3, "perda não finita duas vezes", 4)
    assert "Fold 4" in x03.frase_79_sem_modelo("S2", 3, "perda não finita duas vezes", 4)
    assert "idênticos nas 37.281 imagens" in x03.frase_72_decodificacao(37281, 0)
    assert "Em 3 de 37.281 imagens" in x03.frase_72_decodificacao(37281, 3)
    for t in (x03.frase_77(0.001, 0.002, None, False), x03.frase_77(0.004, 0.001, False, True, None, "x"),
              x03.frase_77(0.004, 0.001, True, True, {"diferenca": -0.001, "ic_baixo": -0.003, "ic_alto": 0.001,
                                                      "rotulo": "sem diferença demonstrada"})):
        x03.conferir_palavras(t)
    for texto in (*x03.DECLARACOES, *x03.NAO_PERMITE, *x03.INCERTEZA):
        x03.conferir_palavras(texto)


def test_primeira_falha_e_criterios_com_valores():
    hist = [{"epoch": e, "loss_no_margin": 9.0, "train_acc_no_margin": 0.005, "val_eer": 0.4} for e in range(1, 22)]
    c = x03.criterios_com_valores(hist, r0=0.25, w=10)
    assert c["g1"] == "FALHA" and c["g2"] == "FALHA" and c["g3"] == "FALHA" and c["g3b"] == "FALHA"
    assert x03.primeira_falha(c)[0] == "G1"
    bom = [{"epoch": e, "loss_no_margin": max(0.5, 9.0 - 0.5 * e), "train_acc_no_margin": min(0.99, 0.05 * e),
            "val_eer": max(0.02, 0.3 - 0.02 * e)} for e in range(1, 22)]
    c = x03.criterios_com_valores(bom, r0=0.25, w=10)
    assert (c["g1"], c["g2"], c["g3"]) == ("passa", "passa", "passa") and x03.primeira_falha(c) is None
    curto = x03.criterios_com_valores(bom[:7], r0=0.25, w=10)
    assert curto["g1"] == "passa" and curto["g2"].startswith("não lido")


# ----------------------------------------------------------------------------
# Correções da verificação (agente de IA, 21/11/2026)
# ----------------------------------------------------------------------------

def test_frase_de_fold_sem_modelo_tambem_sem_o_fold_de_indice_0(smoke_cfg):
    """7.9: "O braço {b} não produziu modelo no Fold {k}" vale para qualquer fold, inclusive o de índice 0."""
    from types import SimpleNamespace

    folds = list(layout.folds(smoke_cfg))
    so_o_segundo = [{"braco": "S1", "fold": folds[-1], "g1": "passa", "g2": "passa", "g3": "passa"}]
    ex = SimpleNamespace(cfg=smoke_cfg, parametros={"limite_extensao_c": 0.003})
    frases = x03.montar_frases(ex, {}, so_o_segundo, None, [], [], {}, {}, {}, {}, [])
    s1 = [t for t in frases["treino"] if t.startswith("O braço S1 não produziu modelo")]
    s2 = [t for t in frases["treino"] if t.startswith("O braço S2 não produziu modelo")]
    # X03, AJUSTE de 21/11/2026 (adendo 7, D13): o número de folds é o do perfil (aqui, len(folds)), não 5 fixo
    assert len(s1) == len(folds) - 1 and "Fold 1" in s1[0] and f"usa 1 de {len(folds)} folds" in s1[0]
    assert len(s2) == len(folds)


def test_main_recusa_resultados_em_results_full(tmp_path, capsys):
    """6.1: nada é gravado em results/full/; a recusa vem antes de criar qualquer pasta."""
    raiz = tmp_path / "raiz"
    (raiz / "configs").mkdir(parents=True)
    perfil = raiz / "configs" / "full_falso.yaml"
    perfil.write_text(yaml.safe_dump({"_base_": str(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"),
                                      "project_root": str(raiz), "paths": {"results": str(raiz / "results" / "full")}}),
                      encoding="utf-8")
    assert x03.main(["--config", str(perfil), "--etapa", "r0"]) == 1
    assert "results/full" in capsys.readouterr().err
    assert not (raiz / "results").exists()


# ----------------------------------------------------------------------------
# X03, AJUSTE de 21/11/2026 (agente de IA): base fora pelo X02, agregado parcial, prazo da seção 7.7 e rótulo
# ----------------------------------------------------------------------------

def test_frases_do_agregado_parcial_usam_os_folds_com_modelo():
    """4.11: com o agregado parcial, as frases de 7.4 a 7.6 dizem quantos folds têm modelo; completo, o texto fixado."""
    completas = [x03.frase_74_comum("S1", r, 0.012, 0.015, -0.003, -0.005, -0.001, 2, 76000) for r in ROTULOS]
    completas += [x03.frase_75(r, 0.012, 0.016, 0.004, 0.001, 0.007, 2) for r in ROTULOS]
    completas += [x03.frase_76("S2", r, 0.012, 0.005, 0.007, 0.004, 0.01, 0.012, 0.42) for r in ("menor", "maior")]
    parciais = [x03.frase_74_comum("S1", r, 0.012, 0.015, -0.003, -0.005, -0.001, 2, 76000, n_folds=3) for r in ROTULOS]
    parciais += [x03.frase_75(r, 0.012, 0.016, 0.004, 0.001, 0.007, 2, n_folds=3) for r in ROTULOS]
    parciais += [x03.frase_76("S2", r, 0.012, 0.005, 0.007, 0.004, 0.01, 0.012, 0.42, n_folds=3)
                 for r in ("menor", "maior")]
    for c, p in zip(completas, parciais):
        assert "5 folds" in c and "5 folds" not in p and "3 folds com modelo" in p
        assert "cinco folds" not in p
        x03.conferir_palavras(p)
    assert "(76.000 genuínos nos cinco folds)" in completas[0] and "(76.000 genuínos nos 3 folds com modelo)" in parciais[0]
    assert "negativa em 2 de 5 folds." in completas[1] and "negativa em 2 de 3 folds com modelo." in parciais[1]
    assert "(2 de 5 folds com sinal positivo)" in completas[4] and "(2 de 3 folds com modelo, com sinal positivo)" in parciais[4]
    assert x03._folds_se_parcial({"rotulo": "maior (agregado parcial, 3 de 5 folds)", "n_folds": 3}) == 3
    assert x03._folds_se_parcial({"rotulo": "maior", "n_folds": 5}) is None


def _ex_falso(cfg, tmp_path, is_result=False):
    from types import SimpleNamespace

    return SimpleNamespace(cfg=cfg, parametros={"prazo_extensao_c": "2026-11-29T20:00:00-0300"},
                           perfil={"is_result": is_result},
                           json_entrada=lambda p: json.loads(Path(p).read_text(encoding="utf-8")))


def test_prazo_da_secao_7_7_recusa_a_analise_final_antes_da_hora(smoke_cfg, tmp_path, monkeypatch):
    from datetime import datetime, timezone

    ex = _ex_falso(smoke_cfg, tmp_path)
    monkeypatch.setattr(layout, "folds", lambda cfg: [0, 1, 2, 3, 4])
    antes = datetime(2026, 11, 29, 22, 59, 59, tzinfo=timezone.utc)
    na_hora = datetime(2026, 11, 29, 23, 0, 0, tzinfo=timezone.utc)      # 20h00 em UTC−3
    monkeypatch.setattr(x03, "agora_utc", lambda: antes)
    with pytest.raises(base.ErroExtensao, match="ainda não passou"):
        x03.conferir_prazo_da_extensao(ex, True, [0], False)
    assert x03.conferir_prazo_da_extensao(ex, True, [0], True) is True              # provisória, só com a opção
    assert x03.conferir_prazo_da_extensao(ex, False, [0], False) is False           # a regra não manda estender
    assert x03.conferir_prazo_da_extensao(ex, True, [0, 1, 2, 3, 4], False) is False  # extensão completa
    with pytest.raises(base.ErroExtensao, match="só vale quando"):
        x03.conferir_prazo_da_extensao(ex, True, [0, 1, 2, 3, 4], True)
    monkeypatch.setattr(x03, "agora_utc", lambda: na_hora)
    assert x03.conferir_prazo_da_extensao(ex, True, [0], False) is False            # prazo passado: "por prazo" vale
    with pytest.raises(base.ErroExtensao, match="foi lançada e não terminou"):
        x03.conferir_prazo_da_extensao(ex, True, [0, 1, 2], False)                 # lançada e incompleta
    # correção da verificação (agente de IA): fold 1 de C lançado e ainda sem modelo (só train.log) também recusa
    with pytest.raises(base.ErroExtensao, match="lançados sem modelo: \\[1\\]"):
        x03.conferir_prazo_da_extensao(ex, True, [0], False, lancados_c=[1])
    with pytest.raises(base.ErroExtensao, match="só vale quando"):
        x03.conferir_prazo_da_extensao(ex, None, [0], True)
    assert "não estão todos treinados" in x03.frase_77_provisoria(0.004, 0.001, "2026-11-29T20:00:00-0300")
    assert "não foi executada por prazo" not in x03.frase_77_provisoria(0.004, 0.001, "2026-11-29T20:00:00-0300")
    x03.conferir_palavras(x03.frase_77_provisoria(0.004, 0.001, "2026-11-29T20:00:00-0300"))


def test_analise_provisoria_so_com_rascunho_e_rotulo_em_toda_saida(smoke_cfg, tmp_path, capsys):
    import shutil

    raiz = tmp_path / "raiz"
    (raiz / "configs").mkdir(parents=True)
    perfil = raiz / "configs" / "perfil.yaml"
    perfil.write_text(yaml.safe_dump({"_base_": str(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"),
                                      "project_root": str(raiz), "paths": {"results": str(raiz / "results" / "a1")}}),
                      encoding="utf-8")
    shutil.copy2(Path(__file__).resolve().parents[1] / "configs" / "extensao_a1.yaml", raiz / "configs")
    for argv in (["--etapa", "analisar", "--analise-provisoria"], ["--etapa", "r0", "--analise-provisoria",
                                                                    "--rascunho", str(tmp_path / "r")]):
        assert x03.main(["--config", str(perfil), *argv]) == 1
        assert "--analise-provisoria só vale com --etapa analisar e --rascunho" in capsys.readouterr().err
    assert not (raiz / "results").exists() and not (tmp_path / "r").exists()
    params = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "extensao_a1.yaml").read_text(
        encoding="utf-8"))["x03_segmentacao"]
    ex = x03.ExecucaoX03(smoke_cfg, params, tmp_path / "rasc", "analisar")
    assert x03.ROTULO_PROVISORIA not in ex.rotulo
    ex.provisoria = True
    assert ex.rotulo.endswith("; ANÁLISE PROVISÓRIA") and "RASCUNHO" in ex.rotulo
    resumo = {"frases": {"bases_fora_da_avaliacao": ["O Lamp ficou fora."]}, "analise_provisoria": True,
              "parametros_efetivos": {"prazo_extensao_c": "2026-11-29T20:00:00-0300"}}
    corpo = x03.montar_relatorio(ex, resumo, [], {}, [], [])
    # X03, AJUSTE de 21/11/2026 (adendo 7, D8): o prazo sai por extenso na faixa (antes, o valor ISO da chave)
    assert corpo.startswith("**ANÁLISE PROVISÓRIA.**") and "2026-11-29T20:00:00-0300" not in corpo
    # X03, AJUSTE de 21/11/2026 (adendo 7, D11): dentro do parêntese, sem o parêntese interno
    assert "lançar a extensão: 29/11/2026, às 20h00, hora de Brasília)." in corpo and "Brasília))" not in corpo
    assert "**Bases fora da avaliação.**" in corpo and "- O Lamp ficou fora." in corpo


def test_bases_fora_pelo_x02_com_o_motivo_e_base_que_falta_sem_marca(tmp_path):
    from types import SimpleNamespace

    from extensao_x03_fabricados import gravar_resumo_do_x02

    cfg = SimpleNamespace(paths=SimpleNamespace(results=str(tmp_path / "res"), artifacts=str(tmp_path / "art")),
                          preprocess=SimpleNamespace(height=150, width=150, pad_value=255))
    ex = _ex_falso(cfg, tmp_path)
    for b in ("thousand", "interval"):
        segcache.geometry_path(cfg, b).parent.mkdir(parents=True, exist_ok=True)
        segcache.geometry_path(cfg, b).write_bytes(b"lateral fabricado")
    assert x03.frases_das_bases_fora(ex) == {} and segcache.bases_fora_pelo_x02(cfg) == {}   # sem o resumo do X02
    gravar_resumo_do_x02(cfg, fora=("lamp",))
    assert x03.bases_na_avaliacao(ex) == ["thousand", "interval"]
    frases = x03.frases_das_bases_fora(ex)
    assert frases == {"lamp": ["O limite LP2 não foi atendido no Lamp (41,5 px contra de 50 a 200 px). A base ficou "
                               "fora da avaliação do X03. Os limites não foram ajustados."]}
    gravar_resumo_do_x02(cfg, cortadas=("lamp",))
    assert x03.bases_na_avaliacao(ex) == ["thousand", "interval"]
    assert x03.frases_das_bases_fora(ex) == {"lamp": [x03.FRASE_BASE_CORTADA.format(base="Lamp")]}
    for texto in (*frases["lamp"], x03.FRASE_BASE_CORTADA):
        x03.conferir_palavras(texto)
    gravar_resumo_do_x02(cfg)                                     # o X02 põe o Lamp na avaliação, sem cache: erro
    with pytest.raises(base.ErroExtensao, match="falta o cache segmentado"):
        x03.bases_na_avaliacao(ex)
    gravar_resumo_do_x02(cfg, fora=("thousand", "lamp"))          # o Thousand nunca fica fora por esta via
    assert set(segcache.bases_fora_pelo_x02(cfg)) == {"lamp"}
    # o segcache recusa montar uma base cortada, antes de montar qualquer cache
    (Path(cfg.paths.results) / "x02_geometria").mkdir(parents=True, exist_ok=True)
    gravar_resumo_do_x02(cfg, cortadas=("lamp",))
    with pytest.raises(segcache.SegCacheError, match="corte registrado"):
        segcache._x02_gate(cfg, ["thousand", "interval", "lamp"])
    assert segcache._x02_gate(cfg, ["thousand", "interval"])["oficial"] is False


def test_base_recusa_perfil_com_resultados_em_results_full(tmp_path):
    """X03, AJUSTE de 21/11/2026: a base comum (X01, X02 e X03) recusa results/full antes de criar qualquer pasta."""
    from types import SimpleNamespace

    raiz = tmp_path / "raiz"
    for resultados in (raiz / "results" / "full", raiz / "results" / "full" / "sub"):
        cfg = SimpleNamespace(project_root=str(raiz), paths=SimpleNamespace(results=str(resultados),
                                                                             artifacts=str(raiz / "artifacts")))
        for rascunho in (None, tmp_path / "rasc"):
            with pytest.raises(base.ErroExtensao, match="results/full"):
                base.Execucao(cfg, "x03_segmentacao", parametros={}, rascunho=rascunho)
    assert not raiz.exists() and not (tmp_path / "rasc").exists()
    base.recusar_resultados_registrados(SimpleNamespace(project_root=str(raiz), paths=SimpleNamespace(
        results=str(raiz / "results" / "a1"))))
    base.recusar_resultados_registrados(SimpleNamespace(project_root=str(raiz), paths=SimpleNamespace(
        results=str(raiz / "results" / "fullx"))))


# ----------------------------------------------------------------------------
# X03, AJUSTE de 21/11/2026 (adendo 7): seção 7.8 no agregado parcial (q_A0 nos mesmos folds do braço) e singular
# com um fold só nas frases de 7.4, 7.5, 7.6 e 7.8
# ----------------------------------------------------------------------------

ARGS_78 = (0.05, 0.17, -0.12, -0.14, -0.10, 2, 0.04, 0.15, 4.0, 0.03, 0.01, 0.05)
SINGULAR_78 = (("média dos cinco modelos", "no único modelo"),
               ("Os cinco modelos são avaliados nos mesmos pares e não são réplicas independentes.",
                "Há um único modelo, sem réplica."),
               ("nos cinco modelos", "no único modelo"), ("dos cinco modelos", "de 1 modelo"))


@pytest.mark.parametrize("rotulo", ROTULOS)
@pytest.mark.parametrize("braco", ("S1", "S2"))
def test_frase_78_no_agregado_parcial_troca_so_a_contagem(rotulo, braco):
    completa = x03.frase_78(braco, "interval", rotulo, *ARGS_78)
    assert x03.frase_78(braco, "interval", rotulo, *ARGS_78, n_folds=None) == completa
    assert x03.frase_78(braco, "interval", rotulo, *ARGS_78, n_folds=5) == completa      # m = 5: texto inalterado
    assert "Os cinco modelos são avaliados nos mesmos pares" in completa and "média dos cinco modelos" in completa
    for m in (2, 3, 4):
        parcial = x03.frase_78(braco, "interval", rotulo, *ARGS_78, n_folds=m)
        assert parcial == completa.replace("cinco modelos", f"{m} modelos") and "cinco" not in parcial
        x03.conferir_palavras(parcial)
    um = x03.frase_78(braco, "lamp", rotulo, *ARGS_78, n_folds=1)
    esperado = x03.frase_78(braco, "lamp", rotulo, *ARGS_78)
    for antes, depois in SINGULAR_78:
        esperado = esperado.replace(antes, depois)
    assert um == esperado and "modelos" not in um and "cinco" not in um
    x03.conferir_palavras(um)


def test_singular_com_um_fold_nas_frases_de_7_4_7_5_7_6_e_7_8():
    n = dict(n_folds=1)
    f74 = {r: x03.frase_74_comum("S1", r, 0.012, 0.015, -0.003, -0.005, -0.001, 0, 76000, **n) for r in ROTULOS}
    f75 = {r: x03.frase_75(r, 0.012, 0.016, 0.004, 0.001, 0.007, 1, **n) for r in ROTULOS}
    f76 = {r: x03.frase_76("S2", r, 0.012, 0.005, 0.007, 0.004, 0.01, 0.012, 0.42, **n) for r in ("menor", "maior")}
    f78 = {r: x03.frase_78("S2", "interval", r, *ARGS_78[:5], 0, *ARGS_78[6:], **n) for r in ROTULOS}
    assert "(76.000 genuínos no único fold com modelo)" in f74["menor"]
    assert "p.p., negativa no único fold com modelo. Com esta" in f74["menor"]
    assert "p.p., positiva no único fold com modelo. Com esta" in f74["maior"]
    assert "p.p., negativa em 0 de 1 fold com modelo. O experimento" in f74["sem diferença demonstrada"]
    assert "p.p., positiva no único fold com modelo). Com" in f75["maior"]
    assert "p.p., negativa no único fold com modelo). Com" in f75["menor"]
    assert "(1 de 1 fold com modelo, com sinal positivo)" in f75["sem diferença demonstrada"]
    assert "p.p., positiva no único fold com modelo). A distância" in f76["maior"]
    assert "p.p., negativa no único fold com modelo). Os dois" in f76["menor"]
    assert "p.p., negativa no único modelo). Com a" in f78["menor"]
    assert "p.p., positiva no único modelo). A entrada" in f78["maior"]
    assert "p.p., negativa em 0 de 1 modelo. O experimento" in f78["sem diferença demonstrada"]
    assert all("(no único modelo, sem intervalo)" in t and t.endswith("Há um único modelo, sem réplica.")
               for t in f78.values())
    for t in (*f74.values(), *f75.values(), *f76.values(), *f78.values()):
        assert "1 folds" not in t and "nos 1 " not in t and "1 modelos" not in t and "cinco" not in t
        x03.conferir_palavras(t)
    # m de 2 a 4: o texto do ajuste D2; m = 5: o texto fixado, como sem o número de folds
    for m in (2, 4):
        assert f"positiva nos {m} folds com modelo." in x03.frase_74_comum("S1", "maior", 0.03, 0.015, 0.015, 0.01,
                                                                          0.02, 0, 70000, n_folds=m)
        assert f"(1 de {m} folds com modelo, com sinal positivo)" in x03.frase_75("sem diferença demonstrada", 0.012,
                                                                                 0.016, 0.004, -0.001, 0.007, 1,
                                                                                 n_folds=m)
    for r in ROTULOS:
        assert (x03.frase_74_comum("S1", r, 0.012, 0.015, -0.003, -0.005, -0.001, 2, 76000, n_folds=5)
                == x03.frase_74_comum("S1", r, 0.012, 0.015, -0.003, -0.005, -0.001, 2, 76000))
        assert (x03.frase_75(r, 0.012, 0.016, 0.004, 0.001, 0.007, 2, n_folds=5)
                == x03.frase_75(r, 0.012, 0.016, 0.004, 0.001, 0.007, 2))
        assert (x03.frase_76("S1", r, 0.012, 0.005, 0.007, 0.004, 0.01, 0.012, 0.42, n_folds=5)
                == x03.frase_76("S1", r, 0.012, 0.005, 0.007, 0.004, 0.01, 0.012, 0.42))


@pytest.mark.parametrize("folds_s, q_a0_pp", [([2], 3.0), ([0, 4], 5.5), ([0, 1, 2, 3], 2.5), ([0, 1, 2, 3, 4], 4.0)])
def test_secao_7_8_no_agregado_parcial_com_q_a0_nos_mesmos_folds(folds_s, q_a0_pp, monkeypatch):
    """7.8 com m = 1, 2, 4 e 5 folds com modelo: a contagem é m e q_A0 é a média de A0 só nesses folds."""
    from types import SimpleNamespace

    monkeypatch.setattr(layout, "folds", lambda cfg: [0, 1, 2, 3, 4])
    queda_a0 = {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0, 4: 10.0}               # p.p.; a média dos cinco é 4,00
    entre = []
    for k in range(5):
        for leitura, queda in (("pares com geometria", queda_a0[k]), ("reject", 50.0)):
            entre.append({"braco": "A0", "fold": k, "base": "interval", "leitura": leitura, "eer_thousand": 0.02,
                          "eer_base": 0.02 + queda / 100, "degradacao_pp": queda})
    for k in folds_s:
        entre.append({"braco": "S1", "fold": k, "base": "interval", "leitura": "pares com geometria",
                      "eer_thousand": 0.01, "eer_base": 0.01 + (20.0 + k) / 100, "degradacao_pp": 20.0 + k})
    m = len(folds_s)
    rotulo = "menor" + ("" if m == 5 else f" (agregado parcial, {m} de 5 folds)")
    agregados = {("S1-A0", "interval", "comum", "eer"): {
        "rotulo": rotulo, "n_folds": m, "estimativa_primeiro": 0.05, "estimativa_segundo": 0.17, "diferenca": -0.12,
        "ic_baixo": -0.14, "ic_alto": -0.10, "n_folds_abaixo_de_zero": m, "por_fold": {k: -0.12 for k in folds_s}}}
    treino = [{"braco": "S1", "fold": k, "g1": "passa", "g2": "passa", "g3": "passa"} for k in folds_s]
    ex = SimpleNamespace(cfg=None, parametros={"limite_extensao_c": 0.003})
    frases = x03.montar_frases(ex, agregados, treino, None, entre, [], {}, {}, {}, {}, ["thousand", "interval"])
    texto = frases["entre_sensores"]["S1|interval"]
    q_s = float(np.mean([20.0 + k for k in folds_s])) / 100
    r = float(np.mean([0.01 + (20.0 + k) / 100 for k in folds_s])) / 0.01
    esperado = x03.frase_78("S1", "interval", "menor", 0.05, 0.17, -0.12, -0.14, -0.10, m, q_s, q_a0_pp / 100, r,
                            float("nan"), float("nan"), float("nan"), n_folds=None if m == 5 else m)
    assert texto == [esperado]
    contagem = {1: "no único modelo", 2: "média dos 2 modelos", 4: "média dos 4 modelos", 5: "média dos cinco modelos"}
    assert f"de {x03._pp(q_a0_pp / 100, sinal=True)} p.p. na rede de olho inteiro ({contagem[m]}, sem intervalo)" in texto[0]
    assert f"{x03._pp(q_a0_pp / 100, sinal=True)} p.p." in texto[0] and (m == 5) == ("+4,00 p.p. na rede" in texto[0])
    if m == 5:                                                         # sem agregado parcial: o texto fixado
        assert esperado == x03.frase_78("S1", "interval", "menor", 0.05, 0.17, -0.12, -0.14, -0.10, 5, q_s, 0.04, r,
                                        float("nan"), float("nan"), float("nan"))


# ----------------------------------------------------------------------------
# X03, AJUSTE de 21/11/2026 (adendo 7, D5 a D8): agregado com um fold só, fold sem modelo de C, incerteza do agregado
# parcial e prazo por extenso
# ----------------------------------------------------------------------------

PRAZO_POR_EXTENSO = "29/11/2026, às 20h00 (hora de Brasília)"
#: X03, AJUSTE de 21/11/2026 (adendo 7, D11): o prazo por extenso dentro de parênteses
PRAZO_ENTRE_PARENTESES = "29/11/2026, às 20h00, hora de Brasília"


def test_prazo_por_extenso_derivado_da_chave_d8():
    """D8: o prazo da seção 4.8 sai por extenso nas frases, derivado do valor da chave (não fixo no código)."""
    assert x03.prazo_por_extenso("2026-11-29T20:00:00-0300") == PRAZO_POR_EXTENSO
    assert x03.prazo_por_extenso("2026-11-29T23:00:00+0000") == PRAZO_POR_EXTENSO         # o mesmo instante
    assert x03.prazo_por_extenso("2026-12-01T08:05:00-0300") == "01/12/2026, às 08h05 (hora de Brasília)"
    por_prazo = x03.frase_77(0.004, 0.001, False, True, None, x03.prazo_por_extenso("2026-11-29T20:00:00-0300"))
    assert f"até a data e a hora fixadas antes, {PRAZO_POR_EXTENSO}). Fora do Fold 1" in por_prazo
    provisoria = x03.frase_77_provisoria(0.004, 0.001, x03.prazo_por_extenso("2026-11-29T20:00:00-0300"))
    assert provisoria.endswith(f"para lançar a extensão são {PRAZO_POR_EXTENSO}.")
    for t in (por_prazo, provisoria, x03.INCERTEZA_PARCIAL):
        x03.conferir_palavras(t)


def test_relatorio_prazo_por_extenso_e_incerteza_so_com_agregado_parcial_d7_d8(smoke_cfg, tmp_path):
    """D7: a frase do agregado parcial entra na lista de incerteza só com algum agregado parcial; D8: a linha da
    decisão da regra 4.8 mostra o prazo por extenso."""
    params = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "extensao_a1.yaml").read_text(
        encoding="utf-8"))["x03_segmentacao"]
    ex = x03.ExecucaoX03(smoke_cfg, params, tmp_path / "rasc", "analisar")
    resumo = {"frases": {"controle_c": "Frase de 7.7."},
              "controle_c": {"decisao_registrada_em": "2026-11-21T08:00:00-0300", "regra_manda_estender": True,
                             "limite_de_data_e_hora": "2026-11-29T20:00:00-0300"}}
    completo = {("S1-A0", "thousand", "comum", "eer"): {"rotulo": "menor", "diferenca": -0.01, "ic_baixo": -0.02,
                                                         "ic_alto": -0.001, "n_folds_abaixo_de_zero": 5, "n_folds": 5}}
    parcial = {**completo, ("S2-A0", "thousand", "comum", "eer"): {
        "rotulo": "maior (agregado parcial, 1 de 5 folds)", "diferenca": 0.02, "ic_baixo": 0.01, "ic_alto": 0.03,
        "n_folds_abaixo_de_zero": 0, "n_folds": 1}}
    sem = x03.montar_relatorio(ex, resumo, [], completo, [], [])
    com = x03.montar_relatorio(ex, resumo, [], parcial, [], [])
    # X03, AJUSTE de 21/11/2026 (adendo 7, D11): dentro do parêntese, o prazo sem o parêntese interno
    assert (f"(a regra manda estender; data e hora limite para lançar a extensão: {PRAZO_ENTRE_PARENTESES})."
            in sem) and "2026-11-29T20:00:00-0300" not in sem
    # X03, AJUSTE de 21/11/2026 (adendo 7, D13): a frase da D7 com o número de folds do perfil
    parcial_n = x03.incerteza_parcial(len(layout.folds(smoke_cfg)))
    assert x03.INCERTEZA_PARCIAL not in sem and parcial_n not in sem
    lista = [f"- {t}" for t in x03.INCERTEZA]
    assert "\n".join(["## 9. Incerteza", "", *lista]) in sem                          # sem agregado parcial: a de antes
    assert "\n".join(["## 9. Incerteza", "", *lista[:2], f"- {parcial_n}", *lista[2:]]) in com


def test_frase_de_fold_sem_modelo_de_c_so_nos_folds_lancados_d6(monkeypatch):
    """D6: a frase de 7.9 de fold sem modelo sai para C só nos folds de índice 1 a 4 lançados e sem modelo."""
    from types import SimpleNamespace

    monkeypatch.setattr(layout, "folds", lambda cfg: [0, 1, 2, 3, 4])
    ex = SimpleNamespace(cfg=None, parametros={"limite_extensao_c": 0.003})
    treino = [{"braco": b, "fold": k, "g1": "passa", "g2": "passa", "g3": "passa"}
              for b, ks in (("S1", range(5)), ("S2", (0, 2)), ("C", (0, 1))) for k in ks]
    args = (ex, {}, treino, None, [], [], {}, {}, {}, {}, [])
    nao_lancada = x03.montar_frases(*args)["treino"]
    lancada = x03.montar_frases(*args, lancados_c=[1, 3])["treino"]   # fold 1 com modelo; 2 e 4 não lançados
    assert not any(t.startswith("O braço C não produziu modelo") for t in nao_lancada)
    assert [t for t in lancada if t.startswith("O braço C não produziu modelo")] == [
        "O braço C não produziu modelo no Fold 4 (modelo ausente na pasta do braço). O agregado do braço usa 2 de 5 "
        "folds."]
    # S1 e S2 não mudam: todo fold sem modelo
    fora_c = lambda frases: [t for t in frases if not t.startswith("O braço C")]  # noqa: E731
    assert fora_c(lancada) == fora_c(nao_lancada)
    assert sum(t.startswith("O braço S2 não produziu modelo") for t in lancada) == 3
    # sem o modelo do fold de índice 0 de C, a regra é a mesma nos folds de índice 1 a 4
    # X03, AJUSTE de 21/11/2026 (adendo 7, D12): e o fold de índice 0 de C sem modelo também recebe a frase (antes, não)
    sem_c0 = [t for t in treino if not (t["braco"] == "C" and t["fold"] == 0)]
    assert [t for t in x03.montar_frases(ex, {}, sem_c0, None, [], [], {}, {}, {}, {}, [], lancados_c=[2])["treino"]
            if t.startswith("O braço C")] == [x03.frase_79_sem_modelo("C", k, "modelo ausente na pasta do braço", 1)
                                              for k in (0, 2)]


@pytest.fixture(scope="module")
def fabricado_um_fold(profile, tmp_path_factory):  # noqa: F811 - fixture importada
    """D5 e D6: S1 nos folds todos, S2 só no fold de índice 0; C pior que A0 no fold de índice 0 (a regra 4.8 manda
    estender), o fold de índice 1 de C lançado sem modelo (só ``train.log``) e o de índice 2 não lançado. A análise
    final é recusada (extensão lançada e incompleta, seção 7.7); a provisória roda em rascunho."""
    from irisauth.config import load_config
    from irisauth.models.train import LOG_FILENAME

    raiz = tmp_path_factory.mktemp("x03_um_fold")
    cfg = build_e1(profile, raiz, a_dprime=3.0, b_dprime=5.0, b_fail_fraction=0.0, latency=False)
    escrever_variantes(Path(cfg.config_path))
    cfg = load_config(cfg.config_path)
    manifest = layout.load_manifest(cfg, "thousand")
    fabricar_segcache(cfg, {"thousand": [int(r) for r in range(0, len(manifest), 9)], "interval": [0, 5], "lamp": [3]})
    for b in ("thousand", "interval", "lamp"):
        preprocess.build_cache(cfg, b)
    geos = {b: segcache.load_geometry(cfg, b) for b in ("thousand", "interval", "lamp")}
    rng = np.random.default_rng(99)
    for fold in FOLDS:
        _escrever_braco(cfg, "S1", fold, rng, geos, None)
    _escrever_braco(cfg, "S2", 0, rng, geos, 1.5)
    _escrever_braco(cfg, "C", 0, rng, geos, 1.5)
    pasta_c1 = layout.e1_dir(x03.cfg_do_braco(cfg, "C"), 1)
    pasta_c1.mkdir(parents=True, exist_ok=True)
    (pasta_c1 / LOG_FILENAME).write_text("treino lançado (fabricado), sem modelo\n", encoding="utf-8")
    codigos = [x03.main(["--config", str(cfg.config_path), "--etapa", e]) for e in ("r0", "controle_c")]
    codigos.append(x03.main(["--config", str(cfg.config_path), "--etapa", "analisar", "--sem-figuras"]))
    rasc = raiz / "rascunho"
    codigos.append(x03.main(["--config", str(cfg.config_path), "--etapa", "analisar", "--analise-provisoria",
                             "--rascunho", str(rasc)]))             # com as figuras: o agregado com k = 1 entra nelas
    return cfg, rasc / "x03_segmentacao", codigos


def _agregados_e_folds(saida: Path) -> tuple[dict, dict]:
    linhas = list(csv.DictReader((saida / "contrastes.csv").open(encoding="utf-8")))
    chave = lambda l: (l["contraste"], l["base"], l["leitura"], l["metrica"])  # noqa: E731
    ag = {chave(l): l for l in linhas if l["escopo"] in ("agregado", "media_dos_modelos")}
    folds: dict = {}
    for l in linhas:
        if l["escopo"].startswith("fold "):
            folds.setdefault(chave(l), []).append(l)
    return ag, folds


def test_s2_com_um_fold_tem_agregado_parcial_e_frases_no_singular_d5(fabricado_um_fold):
    """D5: S2 com modelo só no fold de índice 0 ganha o agregado parcial com k = 1, que é o próprio fold (o intervalo
    do bootstrap e as estimativas), sem o intervalo t; as frases de 7.4, 7.5, 7.6 e 7.8 saem no singular e a de 7.9
    ("O agregado do braço usa 1 de 5 folds") passa a ser verdadeira."""
    _, saida, codigos = fabricado_um_fold
    assert codigos == [0, 0, 1, 0]                                   # a análise final é recusada; a provisória roda
    assert (saida / "fig_x03_det_thousand.png").is_file() and (saida / "fig_x03_contrastes.png").is_file()
    ag, folds = _agregados_e_folds(saida)
    n = len(FOLDS)
    s2 = [k for k in ag if k[0].startswith("S2-")]
    assert {(c, b) for c, b, *_ in s2} == {(c, b) for c in ("S2-A0", "S2-B", "S2-S1", "S2-C")
                                           for b in ("thousand", "interval", "lamp")}
    for k in s2:
        l, (f,) = ag[k], folds[k]
        assert l["rotulo"].endswith(f" (agregado parcial, 1 de {n} folds)") and l["n_folds"] == "1"
        assert f["escopo"] == "fold 0" and l["ic_t4_baixo"] == "" and l["ic_t4_alto"] == ""
        for c in ("estimativa_primeiro", "estimativa_segundo", "diferenca", "ic_baixo", "ic_alto", "erro_padrao",
                  "n_boot", "n_validas"):
            assert l[c] == f[c], (k, c)
    with np.load(saida / "artefatos" / "bootstrap_thousand.npz", allow_pickle=False) as z:
        _arr = z["replicas"]  # lido uma vez: z["replicas"] relê o arranjo inteiro a cada acesso
        rep = {str(nome): _arr[i] for i, nome in enumerate(z["nomes"])}
    assert np.array_equal(rep["S2-A0|comum|agregado|diferenca|eer"], rep["S2-A0|comum|fold0|diferenca|eer"],
                          equal_nan=True)
    fr = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["frases"]
    comum = ag[("S2-A0", "thousand", "comum", "eer")]
    rot = comum["rotulo"].split(" (")[0]
    assert fr["comparacao_principal"]["S2"][0] == x03.frase_74_comum(
        "S2", rot, float(comum["estimativa_primeiro"]), float(comum["estimativa_segundo"]), float(comum["diferenca"]),
        float(comum["ic_baixo"]), float(comum["ic_alto"]), int(comum["n_folds_abaixo_de_zero"]),
        int(comum["n_genuinos_usados"]), n_folds=1)
    s21 = ag[("S2-S1", "thousand", "comum", "eer")]
    assert fr["s2_menos_s1"] == x03.frase_75(
        s21["rotulo"].split(" (")[0], float(s21["estimativa_segundo"]), float(s21["estimativa_primeiro"]),
        float(s21["diferenca"]), float(s21["ic_baixo"]), float(s21["ic_alto"]), int(s21["n_folds_acima_de_zero"]),
        n_folds=1)
    textos = [*fr["comparacao_principal"]["S2"], fr["s2_menos_s1"], *fr["s_menos_b"]["S2"],
              *fr["entre_sensores"]["S2|interval"], *fr["entre_sensores"]["S2|lamp"]]
    for t in textos:
        assert "5 folds" not in t and "cinco folds" not in t and "1 folds" not in t and "nos 1 " not in t
        assert "cinco modelos" not in t and "1 modelos" not in t
    assert all(fr["entre_sensores"][f"S2|{b}"][0].endswith("Há um único modelo, sem réplica.")
               for b in ("interval", "lamp"))
    # X03, AJUSTE de 21/11/2026 (adendo 7, D13): o número de folds do perfil (aqui, 3), não 5 fixo
    assert [t for t in fr["treino"] if t.startswith("O braço S2")] == [
        f"O braço S2 não produziu modelo no {base.rotulo_fold(k)} (modelo ausente na pasta do braço). O agregado do "
        f"braço usa 1 de {len(FOLDS)} folds." for k in FOLDS[1:]]


def test_c_com_extensao_lancada_e_c_nao_estendido_d5_d6(fabricado_um_fold, fabricado):
    """D5 e D6. C com a extensão lançada e só o fold de índice 0 com modelo: agregado parcial com k = 1 de C-A0, S1-C
    e S2-C, e a frase de 7.9 só no fold lançado sem modelo. C não estendido (nenhum fold de índice 1 a 4 de C
    lançado): nenhuma frase de 7.9 de C sem modelo e nenhum agregado de C-A0, S1-C ou S2-C."""
    _, saida, _ = fabricado_um_fold
    ag, _ = _agregados_e_folds(saida)
    for nome in ("C-A0", "S1-C", "S2-C"):
        assert ag[(nome, "thousand", "comum", "eer")]["rotulo"].endswith(f"(agregado parcial, 1 de {len(FOLDS)} folds)")
    fr = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["frases"]
    # X03, AJUSTE de 21/11/2026 (adendo 7, D13): o número de folds do perfil (aqui, 3), não 5 fixo
    assert [t for t in fr["treino"] if t.startswith("O braço C não produziu modelo")] == [
        f"O braço C não produziu modelo no Fold 2 (modelo ausente na pasta do braço). O agregado do braço usa 1 de "
        f"{len(FOLDS)} folds."]
    cfg, _ = fabricado
    saida_n = Path(cfg.paths.results) / "x03_segmentacao"
    ag_n, folds_n = _agregados_e_folds(saida_n)
    assert not any(k[0] in ("C-A0", "S1-C", "S2-C") for k in ag_n)
    assert all(len(folds_n[k]) == 1 for k in folds_n if k[0] in ("C-A0", "S1-C", "S2-C"))
    fr_n = json.loads((saida_n / "resumo.json").read_text(encoding="utf-8"))["frases"]
    assert not any(t.startswith("O braço C não produziu modelo") for t in fr_n["treino"])


def test_incerteza_e_prazo_nos_relatorios_fabricados_d7_d8(fabricado_um_fold, fabricado):
    """D7: a frase do agregado parcial só no relatório que tem agregado parcial. D8: o prazo por extenso na faixa e na
    frase provisória e na linha da decisão; os CSV mantêm o valor ISO da chave."""
    _, saida, _ = fabricado_um_fold
    com = (saida / "relatorio.md").read_text(encoding="utf-8")
    cfg, _ = fabricado
    saida_n = Path(cfg.paths.results) / "x03_segmentacao"
    sem = (saida_n / "relatorio.md").read_text(encoding="utf-8")
    # X03, AJUSTE de 21/11/2026 (adendo 7, D13): a frase da D7 com o número de folds do perfil (aqui, 3)
    parcial_n = x03.incerteza_parcial(len(FOLDS))
    assert "(agregado parcial" in com and f"- {parcial_n}" in com and "(k de 3 folds)" in parcial_n
    assert "(agregado parcial" not in sem and parcial_n not in sem and x03.INCERTEZA_PARCIAL not in sem
    # X03, AJUSTE de 21/11/2026 (adendo 7, D11): dentro de parênteses, sem o parêntese interno; fora, como na D8
    assert f"(data e hora fixadas antes para lançar a extensão: {PRAZO_ENTRE_PARENTESES})." in com
    assert f"a data e a hora fixadas antes para lançar a extensão são {PRAZO_POR_EXTENSO}." in com
    for relatorio in (com, sem):
        assert f"data e hora limite para lançar a extensão: {PRAZO_ENTRE_PARENTESES})." in relatorio
        assert "Brasília))" not in relatorio
        assert "2026-11-29T20:00:00-0300" not in relatorio
        x03.conferir_palavras(relatorio)
    for pasta in (saida, saida_n):
        linha = list(csv.DictReader((pasta / "controle_c.csv").open(encoding="utf-8")))[0]
        assert linha["limite_de_data_e_hora"] == "2026-11-29T20:00:00-0300"


# ----------------------------------------------------------------------------
# X03, AJUSTE de 21/11/2026 (adendo 7, D10 a D15), agente de IA: mundos FABRICADOS; nenhum número é resultado
# ----------------------------------------------------------------------------

PRAZO_ISO = "2026-11-29T20:00:00-0300"


def _ex_frases(monkeypatch, folds=(0, 1, 2, 3, 4)):
    """``Execucao`` mínima para ``montar_frases`` num perfil fabricado de ``len(folds)`` folds."""
    from types import SimpleNamespace

    monkeypatch.setattr(layout, "folds", lambda cfg: list(folds))
    return SimpleNamespace(cfg=None, parametros={"limite_extensao_c": 0.003})


def _passa(braco: str, folds) -> list[dict]:
    return [{"braco": braco, "fold": k, "g1": "passa", "g2": "passa", "g3": "passa"} for k in folds]


def _c_linha(manda: bool = True, executada: bool | None = True) -> dict:
    return {"fold": 0, "d_todos": 0.004, "d_geo": 0.0035, "regra_manda_estender": manda,
            "extensao_executada": executada if manda else None, "limite_de_data_e_hora": PRAZO_ISO,
            "decisao_registrada_em": "2026-11-21T08:00:00-0300"}


def _linhas_csv(caminho: Path) -> list[dict]:
    with caminho.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_rotulo_de_s1_menos_c_sem_parenteses_aninhados_d10(monkeypatch):
    """D10: "({rótulo}; agregado parcial, k de n folds)" na frase de 7.7; sem agregado parcial, "({rótulo})"."""
    assert x03.rotulo_entre_parenteses("menor") == "(menor)"
    assert x03.rotulo_entre_parenteses("sem rótulo") == "(sem rótulo)"
    assert x03.rotulo_entre_parenteses("menor (agregado parcial, 4 de 5 folds)") == "(menor; agregado parcial, 4 de 5 folds)"
    assert (x03.rotulo_entre_parenteses("sem diferença demonstrada (agregado parcial, 1 de 3 folds)")
            == "(sem diferença demonstrada; agregado parcial, 1 de 3 folds)")
    s1c = {"diferenca": -0.002, "ic_baixo": -0.004, "ic_alto": -0.001}
    for rotulo, fim in (("menor", "[−0,40; −0,10] p.p. (menor)."),
                        ("menor (agregado parcial, 4 de 5 folds)", "p.p. (menor; agregado parcial, 4 de 5 folds)."),
                        ("maior (agregado parcial, 1 de 5 folds)", "p.p. (maior; agregado parcial, 1 de 5 folds).")):
        f = x03.frase_77(0.004, 0.001, True, True, {**s1c, "rotulo": rotulo})
        assert f.endswith(fim) and "((" not in f and "))" not in f, f
        x03.conferir_palavras(f)
    assert x03.frase_77(0.004, 0.001, True, True, None).endswith("p.p. (sem rótulo).")
    # pelo caminho de montar_frases: C estendido, S1 com um fold só ou com quatro
    ex = _ex_frases(monkeypatch)
    for folds_s1, rotulo in (((2,), "maior (agregado parcial, 1 de 5 folds)"),
                             ((0, 1, 3, 4), "menor (agregado parcial, 4 de 5 folds)")):
        agregados = {("S1-C", "thousand", "comum", "eer"): {**s1c, "rotulo": rotulo, "n_folds": len(folds_s1)}}
        treino = _passa("C", range(5)) + _passa("S2", range(5)) + _passa("S1", folds_s1)
        fr = x03.montar_frases(ex, agregados, treino, _c_linha(), [], [], {}, {}, {}, {}, [], lancados_c=[1, 2, 3, 4])
        assert fr["controle_c"].endswith(f"p.p. {x03.rotulo_entre_parenteses(rotulo)}.")
        assert "foi estendido aos cinco folds" in fr["controle_c"] and "((" not in fr["controle_c"]
        assert "))" not in fr["controle_c"]


def test_prazo_por_extenso_dentro_de_parenteses_d11(monkeypatch, fabricado_um_fold):
    """D11: dentro de parênteses, "29/11/2026, às 20h00, hora de Brasília" (frase "por prazo", faixa, linha da decisão,
    mensagem de recusa); fora deles, como na D8, também na frase de controle_c.json; os valores continuam ISO."""
    from datetime import datetime, timezone

    assert x03.prazo_por_extenso(PRAZO_ISO, entre_parenteses=True) == PRAZO_ENTRE_PARENTESES
    assert x03.prazo_por_extenso("2026-11-29T23:00:00+0000", entre_parenteses=True) == PRAZO_ENTRE_PARENTESES
    assert x03.prazo_por_extenso(PRAZO_ISO) == PRAZO_POR_EXTENSO                       # fora de parênteses: D8
    ex = _ex_frases(monkeypatch)
    treino = _passa("S1", range(5)) + _passa("S2", range(5)) + _passa("C", (0,))
    fr = x03.montar_frases(ex, {}, treino, _c_linha(executada=False), [], [], {}, {}, {}, {}, [])
    assert f"até a data e a hora fixadas antes, {PRAZO_ENTRE_PARENTESES}). Fora do Fold 1" in fr["controle_c"]
    assert "Brasília))" not in fr["controle_c"] and PRAZO_ISO not in fr["controle_c"]
    x03.conferir_palavras(fr["controle_c"])
    # a mensagem de recusa da análise final antes do prazo
    monkeypatch.setattr(x03, "agora_utc", lambda: datetime(2026, 11, 29, 22, 59, 59, tzinfo=timezone.utc))
    with pytest.raises(base.ErroExtensao) as erro:
        x03.conferir_prazo_da_extensao(_ex_falso(None, None), True, [0], False)
    assert f"({PRAZO_ENTRE_PARENTESES}; 29/11/2026 23:00 UTC) ainda não passou" in str(erro.value)
    assert PRAZO_ISO not in str(erro.value)
    # controle_c.json da etapa controle_c (a regra manda estender): o prazo por extenso fora de parênteses
    cfg, _, _ = fabricado_um_fold
    pasta = Path(cfg.paths.results) / "x03_segmentacao"
    cc = json.loads((pasta / "controle_c.json").read_text(encoding="utf-8"))
    assert cc["regra_manda_estender"] is True and cc["limite_de_data_e_hora"] == PRAZO_ISO
    assert cc["frase"] == ("A regra 4.8 manda estender o braço C aos folds de índice 1 a 4, se a GPU estiver livre para "
                           f"isso até {PRAZO_POR_EXTENSO}.")
    registro = json.loads((pasta / "etapas" / "controle_c" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert registro["resumo"]["frase"] == cc["frase"]
    assert _linhas_csv(pasta / "controle_c.csv")[0]["limite_de_data_e_hora"] == PRAZO_ISO


def test_c_sem_modelo_no_fold_1_frases_e_relatorio_d12(monkeypatch, smoke_cfg, tmp_path):
    """D12: sem o modelo do fold de índice 0 de C, a frase de 7.9 do Fold 1 (D13: "não tem agregado") e a frase fixa
    adversa de 7.7, sem a linha da decisão da regra 4.8."""
    ex = _ex_frases(monkeypatch)
    treino = _passa("S1", range(5)) + _passa("S2", range(5))
    fr = x03.montar_frases(ex, {}, treino, None, [], [], {}, {}, {}, {}, [])
    assert fr["controle_c"] == x03.FRASE_77_SEM_MODELO_C0
    assert [t for t in fr["treino"] if "braço C" in t] == [
        "O braço C não produziu modelo no Fold 1 (modelo ausente na pasta do braço). O braço C não tem agregado."]
    com_c0 = x03.montar_frases(ex, {}, treino + _passa("C", (0,)), None, [], [], {}, {}, {}, {}, [])
    assert "controle_c" not in com_c0 and not any(t.startswith("O braço C não produziu") for t in com_c0["treino"])
    params = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "extensao_a1.yaml").read_text(
        encoding="utf-8"))["x03_segmentacao"]
    exr = x03.ExecucaoX03(smoke_cfg, params, tmp_path / "rasc", "analisar")
    corpo = x03.montar_relatorio(exr, {"frases": {"controle_c": x03.FRASE_77_SEM_MODELO_C0}, "controle_c": None}, [],
                                 {}, [], [])
    assert f"## 7. Controle C (seção 7.7)\n\n{x03.FRASE_77_SEM_MODELO_C0}\n" in corpo
    assert "Decisão da regra 4.8" not in corpo
    x03.conferir_palavras(corpo)


@pytest.fixture(scope="module")
def fabricado_sem_c0(profile, tmp_path_factory):  # noqa: F811 - fixture importada
    """D12, D13 e os ramos "menor" e "sem diferença demonstrada" com k = 1: S1 = A0 só no fold de índice 0 (diferença
    zero), S2 muito melhor que A0 só no fold de índice 0 e C sem modelo nenhum. A etapa controle_c falha (sem os escores
    de C no Fold 1) e deixa o registro da falha; a análise final roda, com as figuras."""
    from irisauth.config import load_config

    raiz = tmp_path_factory.mktemp("x03_sem_c0")
    cfg = build_e1(profile, raiz, a_dprime=3.0, b_dprime=5.0, b_fail_fraction=0.0, latency=False)
    escrever_variantes(Path(cfg.config_path))
    cfg = load_config(cfg.config_path)
    manifest = layout.load_manifest(cfg, "thousand")
    fabricar_segcache(cfg, {"thousand": [int(r) for r in range(0, len(manifest), 9)], "interval": [0, 5], "lamp": [3]})
    for b in ("thousand", "interval", "lamp"):
        preprocess.build_cache(cfg, b)
    geos = {b: segcache.load_geometry(cfg, b) for b in ("thousand", "interval", "lamp")}
    rng = np.random.default_rng(7)
    _escrever_braco(cfg, "S1", 0, rng, geos, None)                   # S1 = A0 nos pares com geometria
    _escrever_braco(cfg, "S2", 0, rng, geos, 12.0)                   # S2 separa genuínos e impostores
    codigos = [x03.main(["--config", str(cfg.config_path), "--etapa", e]) for e in ("r0", "controle_c", "analisar")]
    return cfg, Path(cfg.paths.results) / "x03_segmentacao", codigos


def test_c_sem_modelo_no_fold_1_de_ponta_a_ponta_d12_d13(fabricado_sem_c0):
    """D12: nenhum contraste com C, a frase fixa de 7.7 e a de 7.9 do Fold 1 de C; D13: "usa 1 de 3 folds" (o perfil
    tem 3 folds) e, com m = 0, "O braço C não tem agregado."; D15: o registro da etapa controle_c que falhou basta."""
    _, saida, codigos = fabricado_sem_c0
    assert codigos == [0, 1, 0]
    registro = json.loads((saida / "etapas" / "controle_c" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert registro["concluida"] is False and "faltam os escores de C" in registro["resumo"]["erro"]
    linhas = _linhas_csv(saida / "contrastes.csv")
    assert linhas and not any(l["contraste"] in x03.CONTRASTES_COM_C for l in linhas)
    assert _linhas_csv(saida / "controle_c.csv") == []
    assert (saida / "fig_x03_det_thousand.png").is_file() and (saida / "fig_x03_contrastes.png").is_file()
    fr = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["frases"]
    assert fr["controle_c"] == x03.FRASE_77_SEM_MODELO_C0
    n = len(FOLDS)
    assert [t for t in fr["treino"] if t.startswith("O braço C")] == [
        "O braço C não produziu modelo no Fold 1 (modelo ausente na pasta do braço). O braço C não tem agregado."]
    for braco in ("S1", "S2"):
        assert [t for t in fr["treino"] if t.startswith(f"O braço {braco}")] == [
            f"O braço {braco} não produziu modelo no {base.rotulo_fold(k)} (modelo ausente na pasta do braço). O "
            f"agregado do braço usa 1 de {n} folds." for k in FOLDS[1:]]
    relatorio = (saida / "relatorio.md").read_text(encoding="utf-8")
    assert f"## 7. Controle C (seção 7.7)\n\n{x03.FRASE_77_SEM_MODELO_C0}\n" in relatorio
    assert "Decisão da regra 4.8 registrada em" not in relatorio
    assert f"- {x03.incerteza_parcial(n)}" in relatorio and f"(k de {n} folds)" in relatorio
    x03.conferir_palavras(relatorio)


def test_ramos_menor_e_sem_diferenca_com_um_fold_de_ponta_a_ponta(fabricado_sem_c0):
    """Com k = 1, os ramos "sem diferença demonstrada" (S1 = A0) e "menor" (S2 muito melhor) de 7.4, 7.5 e 7.8 saem
    no singular e iguais às frases fixadas com n_folds = 1; D14: nenhuma frase com um único fold começa por "Em média,"."""
    _, saida, _ = fabricado_sem_c0
    ag, folds = _agregados_e_folds(saida)
    suf = f" (agregado parcial, 1 de {len(FOLDS)} folds)"
    assert ag[("S1-A0", "thousand", "comum", "eer")]["rotulo"] == "sem diferença demonstrada" + suf
    assert float(ag[("S1-A0", "thousand", "comum", "eer")]["diferenca"]) == 0.0
    assert ag[("S2-A0", "thousand", "comum", "eer")]["rotulo"] == "menor" + suf
    assert ag[("S2-S1", "thousand", "comum", "eer")]["rotulo"] == "menor" + suf
    assert ag[("S1-A0", "interval", "comum", "eer")]["rotulo"] == "sem diferença demonstrada" + suf
    for k, l in ag.items():
        assert l["n_folds"] == "1" and len(folds[k]) == 1 and l["rotulo"].endswith(suf), k
    fr = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["frases"]
    for braco, rot in (("S1", "sem diferença demonstrada"), ("S2", "menor")):
        c = ag[(f"{braco}-A0", "thousand", "comum", "eer")]
        assert fr["comparacao_principal"][braco][0] == x03.frase_74_comum(
            braco, rot, float(c["estimativa_primeiro"]), float(c["estimativa_segundo"]), float(c["diferenca"]),
            float(c["ic_baixo"]), float(c["ic_alto"]), int(c["n_folds_abaixo_de_zero"]), int(c["n_genuinos_usados"]),
            n_folds=1)
    assert "p.p., negativa em 0 de 1 fold com modelo. O experimento" in fr["comparacao_principal"]["S1"][0]
    assert "genuínos no único fold com modelo), a mesma rede" in fr["comparacao_principal"]["S2"][0]
    assert "p.p., negativa no único fold com modelo. Com esta" in fr["comparacao_principal"]["S2"][0]
    s21 = ag[("S2-S1", "thousand", "comum", "eer")]
    assert fr["s2_menos_s1"] == x03.frase_75(
        "menor", float(s21["estimativa_segundo"]), float(s21["estimativa_primeiro"]), float(s21["diferenca"]),
        float(s21["ic_baixo"]), float(s21["ic_alto"]), int(s21["n_folds_acima_de_zero"]), n_folds=1)
    assert "baixou a EER" in fr["s2_menos_s1"] and "p.p., negativa no único fold com modelo). Com" in fr["s2_menos_s1"]
    assert "p.p., negativa em 0 de 1 modelo. O experimento" in fr["entre_sensores"]["S1|interval"][0]
    textos = [*fr["comparacao_principal"]["S1"], *fr["comparacao_principal"]["S2"], fr["s2_menos_s1"],
              *fr["s_menos_b"]["S1"], *fr["s_menos_b"]["S2"],
              *(t for chave, itens in fr["entre_sensores"].items() if chave[:2] in ("S1", "S2") for t in itens)]
    for t in textos:
        assert "5 folds" not in t and "cinco folds" not in t and "1 folds" not in t and "nos 1 " not in t, t
        assert "cinco modelos" not in t and "1 modelos" not in t and "Em média," not in t, t
        x03.conferir_palavras(t)
    for braco in ("S1", "S2"):                          # D14 no ramo "maior" da leitura reject, se ele saiu
        rej = [t for t in fr["comparacao_principal"][braco] if t.startswith("Como sistema de captura única")]
        assert len(rej) == 1
        assert ("esse piso era conhecido" in rej[0]) == ("No único fold com modelo, " in rej[0])


def test_numero_de_folds_do_perfil_nas_frases_de_7_9_e_da_d7_d13(monkeypatch):
    """D13: o 5 fixo das frases de 7.9 e da D7 passa a ser o número de folds do perfil; com m = 0, "não tem agregado"."""
    assert x03.frase_79_sem_modelo("S2", 3, "perda não finita duas vezes", 4).endswith("usa 4 de 5 folds.")
    assert x03.frase_79_sem_modelo("S2", 1, "x", 2, 3) == ("O braço S2 não produziu modelo no Fold 2 (x). O agregado "
                                                           "do braço usa 2 de 3 folds.")
    assert x03.frase_79_sem_modelo("S2", 1, "x", 0, 3) == ("O braço S2 não produziu modelo no Fold 2 (x). O braço S2 "
                                                           "não tem agregado.")
    assert x03.incerteza_parcial(5) == x03.INCERTEZA_PARCIAL == (
        "No agregado parcial (k de 5 folds), o intervalo t com o fold como unidade não é calculado, e a exigência de "
        "mesmo sinal vale para os k folds com modelo.")
    assert "(k de 3 folds)" in x03.incerteza_parcial(3) and "5" not in x03.incerteza_parcial(3)
    for folds in ((0, 1, 2), (0, 1, 2, 3, 4)):
        ex = _ex_frases(monkeypatch, folds)
        n = len(folds)
        sem_s2 = x03.montar_frases(ex, {}, _passa("S1", folds) + _passa("C", (0,)), None, [], [], {}, {}, {}, {}, [])
        assert [t for t in sem_s2["treino"] if t.startswith("O braço S2")] == [
            f"O braço S2 não produziu modelo no Fold {k + 1} (modelo ausente na pasta do braço). O braço S2 não tem "
            "agregado." for k in folds]
        um_s2 = x03.montar_frases(ex, {}, _passa("S1", folds) + _passa("S2", (0,)) + _passa("C", (0,)), None, [], [],
                                  {}, {}, {}, {}, [])
        assert [t for t in um_s2["treino"] if t.startswith("O braço S2")] == [
            f"O braço S2 não produziu modelo no Fold {k + 1} (modelo ausente na pasta do braço). O agregado do braço "
            f"usa 1 de {n} folds." for k in folds[1:]]
        for t in (*sem_s2["treino"], *um_s2["treino"]):
            x03.conferir_palavras(t)


def test_no_unico_fold_com_modelo_no_lugar_de_em_media_d14(monkeypatch):
    """D14: a frase que começa por "Em média," (7.4, reject, "maior") começa por "No único fold com modelo," com k = 1."""
    args = ("S2", "maior", 0.13, 0.02, 0.11, 0.10, 0.12, 0.134)
    fixada = x03.frase_74_reject(*args)
    assert "p.p.). Em média, 13,40% dos genuínos" in fixada
    for n in (None, 2, 4, 5):
        assert x03.frase_74_reject(*args, n_folds=n) == fixada
    um = x03.frase_74_reject(*args, n_folds=1)
    assert um == fixada.replace("Em média, ", "No único fold com modelo, ") and "Em média" not in um
    x03.conferir_palavras(um)
    for r in ("menor", "sem diferença demonstrada"):                 # sem "Em média,": nada muda
        assert x03.frase_74_reject("S2", r, *args[2:], n_folds=1) == x03.frase_74_reject("S2", r, *args[2:])
    # pelo caminho de montar_frases, com o agregado parcial de um fold
    ex = _ex_frases(monkeypatch)
    suf = " (agregado parcial, 1 de 5 folds)"
    comum = {"rotulo": "maior" + suf, "n_folds": 1, "estimativa_primeiro": 0.03, "estimativa_segundo": 0.015,
             "diferenca": 0.015, "ic_baixo": 0.01, "ic_alto": 0.02, "n_folds_abaixo_de_zero": 0,
             "n_genuinos_usados": 100, "por_fold": {0: 0.015}}
    rej = {**comum, "estimativa_primeiro": 0.13, "estimativa_segundo": 0.02, "diferenca": 0.11, "ic_baixo": 0.10,
           "ic_alto": 0.12, "por_fold": {0: 0.11}}
    agregados = {("S2-A0", "thousand", "comum", "eer"): comum, ("S2-A0", "thousand", "reject", "eer"): rej}
    pontuais = {("S2", "thousand", 0, "reject"): {"n_genuinos": 1000, "n_genuinos_sem_comparacao": 134}}
    treino = _passa("S1", range(5)) + _passa("S2", (0,)) + _passa("C", (0,))
    itens = x03.montar_frases(ex, agregados, treino, None, [], [], pontuais, {}, {}, {}, [])["comparacao_principal"]["S2"]
    assert um in itens and not any("Em média," in t for t in itens)
    cinco = {**rej, "rotulo": "maior", "n_folds": 5}                 # agregado completo: o texto fixado
    itens = x03.montar_frases(ex, {**agregados, ("S2-A0", "thousand", "reject", "eer"): cinco}, treino, None, [], [],
                              pontuais, {}, {}, {}, [])["comparacao_principal"]["S2"]
    assert fixada in itens


def test_g3b_sem_r0_nao_lido_e_frase_do_criterio_d15(monkeypatch):
    """D15 (i) e (ii): sem R0 finito, G3 (b) "não lido" (nunca "passa"), e no lugar de "atendeu aos critérios" sai a
    frase fixa do critério não lido; com o histórico curto, a frase de antes."""
    bom = [{"epoch": e, "loss_no_margin": max(0.5, 9.0 - 0.5 * e), "train_acc_no_margin": min(0.99, 0.05 * e),
            "val_eer": max(0.02, 0.3 - 0.02 * e)} for e in range(1, 22)]
    assert x03.criterios_com_valores(bom, r0=0.25, w=10)["g3"] == "passa"              # com R0: como antes
    for r0 in (float("nan"), float("inf")):
        c = x03.criterios_com_valores(bom, r0=r0, w=10)
        assert c["g3b"] == f"não lido ({x03.MOTIVO_R0_NAO_LIDO})" == c["g3"]
        assert (c["g1"], c["g2"], c["g3a"], c["g3c"]) == ("passa",) * 4 and x03.primeira_falha(c) is None
        assert x03.criterio_nao_lido(c) == ("G3 (b)", x03.MOTIVO_R0_NAO_LIDO)
    falha_a = x03.criterios_com_valores([{**l, "train_acc_no_margin": 0.2} for l in bom], r0=float("nan"), w=10)
    assert falha_a["g3"] == "FALHA" and x03.criterio_nao_lido(falha_a) is None and x03.primeira_falha(falha_a)[0] == "G3 (a)"
    ex = _ex_frases(monkeypatch)
    sem_r0 = x03.criterios_com_valores(bom, r0=float("nan"), w=10)
    treino = [{"braco": "S1", "fold": k, **sem_r0} for k in range(5)] + _passa("S2", range(5)) + _passa("C", (0,))
    fr = x03.montar_frases(ex, {}, treino, None, [], [], {}, {}, {}, {"S2": 0.2311, "C": 0.2311}, [])
    assert [t for t in fr["treino"] if "braço S1" in t] == [
        "No Fold 1, o critério G3 (b) do braço S1 não foi lido (R0 do braço ausente ou não finito)."]
    assert sum("atendeu aos critérios" in t for t in fr["treino"]) == 2           # S2 e C, com R0
    curto = x03.criterios_com_valores(bom[:7], r0=float("nan"), w=10)
    fr = x03.montar_frases(ex, {}, [{"braco": "S1", "fold": 0, **curto}], None, [], [], {}, {}, {}, {}, [])
    # X03, AJUSTE de 21/11/2026 (adendo 7, D18): com G2 e G3 não lidos, a frase fixa de vários critérios, sem o
    # parêntese aninhado (antes, "os critérios do braço S1 não puderam ser lidos (não lido (7 épocas)).")
    assert "No Fold 1, os critérios G2 e G3 do braço S1 não foram lidos (7 épocas)." in fr["treino"]
    assert not any("não puderam ser lidos" in t or "))" in t for t in fr["treino"])
    for t in fr["treino"]:
        x03.conferir_palavras(t)


def test_registros_das_etapas_provisoria_le_a_pasta_oficial_e_final_recusa_d15(tmp_path):
    """D15 (iii) e (iv): a provisória lê o R0 e o registro da etapa controle_c da pasta oficial quando existem (senão,
    os do rascunho, como antes); a final lê os da pasta do bloco e recusa rodar sem um deles."""
    from types import SimpleNamespace

    oficial, rasc = tmp_path / "res" / "x03_segmentacao", tmp_path / "rasc" / "x03_segmentacao"
    ex = SimpleNamespace(cfg=SimpleNamespace(paths=SimpleNamespace(results=str(tmp_path / "res"))), dir_bloco=rasc)
    nos = lambda raiz: (raiz / "r0_por_braco.csv", raiz / "etapas" / "controle_c" / "PROCEDENCIA.json")  # noqa: E731
    assert x03.registros_das_etapas(ex, True) == nos(rasc)
    with pytest.raises(base.ErroExtensao, match="não roda sem os registros das etapas anteriores") as erro:
        x03.registros_das_etapas(ex, False)
    assert all(str(p) in str(erro.value) for p in nos(rasc))
    for p in nos(oficial):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fabricado", encoding="utf-8")
    assert x03.registros_das_etapas(ex, True) == nos(oficial)
    with pytest.raises(base.ErroExtensao):
        x03.registros_das_etapas(ex, False)                         # a final não lê a pasta oficial no lugar
    nos(rasc)[0].parent.mkdir(parents=True, exist_ok=True)
    nos(rasc)[0].write_text("fabricado", encoding="utf-8")
    with pytest.raises(base.ErroExtensao) as erro:
        x03.registros_das_etapas(ex, False)
    assert str(nos(rasc)[1]) in str(erro.value) and str(nos(rasc)[0]) not in str(erro.value)
    nos(rasc)[1].parent.mkdir(parents=True, exist_ok=True)
    nos(rasc)[1].write_text("fabricado", encoding="utf-8")
    assert x03.registros_das_etapas(ex, False) == nos(rasc)
    assert x03.registros_das_etapas(ex, True) == nos(oficial)


def test_analise_provisoria_le_r0_e_registro_da_pasta_oficial_d15(fabricado_um_fold):
    """D15 (iii): na provisória em rascunho, o R0 e a decisão registrada vêm da pasta oficial (antes, "n/d"), só leitura."""
    cfg, saida, _ = fabricado_um_fold
    oficial = Path(cfg.paths.results) / "x03_segmentacao"
    r0 = {l["braco"]: float(l["r0"]) for l in _linhas_csv(oficial / "r0_por_braco.csv")}
    assert not (saida / "r0_por_braco.csv").exists() and not (saida / "etapas").exists()
    fr = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["frases"]
    assert x03.frase_79_atendeu("S1", r0["S1"]) in fr["treino"] and not any("(n/d)" in t for t in fr["treino"])
    treino = {(l["braco"], l["fold"]): l for l in _linhas_csv(saida / "treino_por_braco.csv")}
    assert float(treino[("S1", "0")]["g3b_r0"]) == r0["S1"] and treino[("S1", "0")]["g3b"] == "passa"
    registro = json.loads((oficial / "etapas" / "controle_c" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    relatorio = (saida / "relatorio.md").read_text(encoding="utf-8")
    assert (f"Decisão da regra 4.8 registrada em {registro['resumo']['decisao_registrada_em']} (a regra manda "
            "estender") in relatorio
    assert "registrada em n/d" not in relatorio
    procedencia = json.loads((saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert str(oficial / "r0_por_braco.csv") in procedencia["entradas"]
    assert not (oficial / "resumo.json").exists() and not (oficial / "relatorio.md").exists()   # só leitura


def test_analise_final_recusa_sem_os_registros_das_etapas_d15(fabricado, tmp_path, capsys):
    """D15 (iv): a análise final (aqui, em rascunho, que lê a própria pasta) recusa rodar sem r0_por_braco.csv ou sem o
    registro da etapa controle_c, antes de qualquer conta."""
    import shutil

    cfg, _ = fabricado
    oficial = Path(cfg.paths.results) / "x03_segmentacao"
    rasc = tmp_path / "rasc"
    argv = ["--config", str(cfg.config_path), "--etapa", "analisar", "--sem-figuras", "--rascunho", str(rasc)]
    assert x03.main(argv) == 1
    erro = capsys.readouterr().err
    assert "a análise final do X03 não roda sem os registros das etapas anteriores" in erro
    assert "r0_por_braco.csv e " in erro and "etapas/controle_c/PROCEDENCIA.json" in erro
    shutil.copy2(oficial / "r0_por_braco.csv", rasc / "x03_segmentacao" / "r0_por_braco.csv")
    assert x03.main(argv) == 1
    erro = capsys.readouterr().err
    assert "etapas/controle_c/PROCEDENCIA.json" in erro and "r0_por_braco.csv e " not in erro
    assert not (rasc / "x03_segmentacao" / "contrastes.csv").exists()
    procedencia = json.loads((rasc / "x03_segmentacao" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert procedencia["concluida"] is False and "registros das etapas anteriores" in procedencia["resumo"]["erro"]


# ----------------------------------------------------------------------------
# X03, AJUSTE de 21/11/2026 (adendo 7, D17 a D22), agente de IA: mundos FABRICADOS; nenhum número é resultado
# ----------------------------------------------------------------------------

#: X03, AJUSTE de 21/11/2026 (adendo 7, D21): o fim da frase de extensão de 7.7 com S1 sem nenhum modelo
FIM_D21 = "O contraste S1 − C não pôde ser calculado, porque o braço S1 não produziu modelo."
BOM_21 = [{"epoch": e, "loss_no_margin": max(0.5, 9.0 - 0.5 * e), "train_acc_no_margin": min(0.99, 0.05 * e),
           "val_eer": max(0.02, 0.3 - 0.02 * e)} for e in range(1, 22)]


def _params_x03() -> dict:
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "extensao_a1.yaml").read_text(
        encoding="utf-8"))["x03_segmentacao"]


def test_registro_de_falha_da_etapa_controle_c_com_modelo_de_c_no_fold_1_d17(fabricado, tmp_path, capsys):
    """D17, caso do V3: com modelo de C no Fold 1, a análise final recusa o registro de falha da etapa controle_c (e o
    registro concluído sem a decisão da regra 4.8), com a mensagem de rodar de novo a etapa, antes de qualquer conta;
    com o registro de sucesso, roda. A análise final roda aqui em rascunho, que lê a própria pasta."""
    import shutil

    cfg, _ = fabricado
    oficial = Path(cfg.paths.results) / "x03_segmentacao"
    assert (layout.e1_dir(x03.cfg_do_braco(cfg, "C"), 0) / "model_meta.json").is_file()
    bom = json.loads((oficial / "etapas" / "controle_c" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert bom["concluida"] is True and bom["resumo"]["regra_manda_estender"] is False
    rasc = tmp_path / "rasc"
    destino = rasc / "x03_segmentacao"
    registro = destino / "etapas" / "controle_c" / "PROCEDENCIA.json"
    registro.parent.mkdir(parents=True)
    shutil.copy2(oficial / "r0_por_braco.csv", destino / "r0_por_braco.csv")
    argv = ["--config", str(cfg.config_path), "--etapa", "analisar", "--sem-figuras", "--rascunho", str(rasc)]
    falho = {**bom, "concluida": False,
             "resumo": {"erro": "ErroExtensao: faltam os escores de C no teste do Fold 1 (falha fabricada)"}}
    sem_decisao = {**bom, "resumo": {k: v for k, v in bom["resumo"].items() if k != "regra_manda_estender"}}
    for errado, valores in ((falho, "(concluida: False; regra_manda_estender: None)"),
                            (sem_decisao, "(concluida: True; regra_manda_estender: None)")):
        registro.write_text(json.dumps(errado), encoding="utf-8")
        assert x03.main(argv) == 1
        erro = capsys.readouterr().err
        assert "a análise final do X03 não aceita o registro da etapa controle_c" in erro and valores in erro
        assert "o fold de índice 0 de C tem modelo" in erro and "Rode de novo a etapa controle_c" in erro
        assert not (destino / "contrastes.csv").exists() and not (destino / "relatorio.md").exists()
        procedencia = json.loads((destino / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        assert procedencia["concluida"] is False and "Rode de novo a etapa controle_c" in procedencia["resumo"]["erro"]
        assert not any(c["nome"].startswith("CR10") for c in procedencia["controles"])       # antes de qualquer conta
    registro.write_text(json.dumps(bom), encoding="utf-8")
    assert x03.main(argv) == 0
    assert "Decisão da regra 4.8 registrada em 20" in (destino / "relatorio.md").read_text(encoding="utf-8")


def test_registro_de_falha_basta_sem_modelo_de_c_no_fold_1_d17(fabricado_sem_c0, fabricado, tmp_path):
    """D17: o registro de falha da etapa controle_c é aceito quando o fold de índice 0 de C não tem modelo (D12); o
    mesmo registro, num mundo com esse modelo, é recusado, como o registro ilegível ou ausente."""
    from types import SimpleNamespace

    cfg0, saida0, codigos = fabricado_sem_c0
    assert codigos == [0, 1, 0]                                     # controle_c falhou; a análise final rodou
    registro0 = saida0 / "etapas" / "controle_c" / "PROCEDENCIA.json"
    assert json.loads(registro0.read_text(encoding="utf-8"))["concluida"] is False
    assert not (layout.e1_dir(x03.cfg_do_braco(cfg0, "C"), 0) / "model_meta.json").exists()
    assert x03.conferir_registro_controle_c(SimpleNamespace(cfg=cfg0), registro0) is None
    cfg, _ = fabricado
    ex = SimpleNamespace(cfg=cfg)
    with pytest.raises(base.ErroExtensao, match="Rode de novo a etapa controle_c"):
        x03.conferir_registro_controle_c(ex, registro0)
    ilegivel = tmp_path / "PROCEDENCIA.json"
    ilegivel.write_text("fabricado", encoding="utf-8")
    for caminho in (ilegivel, tmp_path / "ausente.json"):
        with pytest.raises(base.ErroExtensao, match="não aceita o registro da etapa controle_c"):
            x03.conferir_registro_controle_c(ex, caminho)
    bom = Path(cfg.paths.results) / "x03_segmentacao" / "etapas" / "controle_c" / "PROCEDENCIA.json"
    assert x03.conferir_registro_controle_c(ex, bom) is None


def test_varios_criterios_nao_lidos_uma_frase_so_d18(monkeypatch):
    """D18: com mais de um critério não lido no mesmo braço, uma frase fixa só ("G1, G2 e G3", "G2 e G3"), com o motivo
    sem parênteses internos; com um só (G3 inteiro, ou G3 (b) sem R0), a frase da D15; nenhum "))"."""
    for n, esperado in ((3, (["G1", "G2", "G3"], "3 épocas")), (7, (["G2", "G3"], "7 épocas")),
                        (15, (["G3"], "15 épocas"))):
        c = x03.criterios_com_valores(BOM_21[:n], r0=0.25, w=10)
        assert x03.criterios_nao_lidos(c) == esperado and x03.criterio_nao_lido(c) is None, n
    sem_r0 = x03.criterios_com_valores(BOM_21, r0=float("nan"), w=10)
    assert x03.criterios_nao_lidos(sem_r0) == (["G3 (b)"], x03.MOTIVO_R0_NAO_LIDO)
    assert x03.criterios_nao_lidos(x03.criterios_com_valores(BOM_21, r0=0.25, w=10)) is None        # todos lidos
    falha = x03.criterios_com_valores([{**l, "train_acc_no_margin": 0.005} for l in BOM_21[:7]], r0=0.25, w=10)
    assert falha["g1"] == "FALHA" and x03.criterios_nao_lidos(falha) is None
    assert x03.criterios_nao_lidos({}) is None                                                  # sem history.csv
    assert x03.lista_de_criterios(["G1", "G2", "G3"]) == "G1, G2 e G3"
    assert x03.lista_de_criterios(["G2", "G3"]) == "G2 e G3" and x03.lista_de_criterios(["G3"]) == "G3"
    assert (x03.frase_79_nao_lidos("S2", ["G2", "G3"], "7 épocas")
            == "No Fold 1, os critérios G2 e G3 do braço S2 não foram lidos (7 épocas).")
    ex = _ex_frases(monkeypatch)
    curto = lambda n: x03.criterios_com_valores(BOM_21[:n], r0=0.25, w=10)  # noqa: E731
    treino = ([{"braco": "S1", "fold": 0, **curto(15)}] + _passa("S1", range(1, 5))
              + [{"braco": "S2", "fold": 0, **curto(7)}] + [{"braco": "C", "fold": 0, **curto(3)}])
    fr = x03.montar_frases(ex, {}, treino, None, [], [], {}, {}, {}, {}, [])
    assert [t for t in fr["treino"] if t.startswith("No Fold 1")] == [
        "No Fold 1, o critério G3 do braço S1 não foi lido (15 épocas).",
        "No Fold 1, os critérios G2 e G3 do braço S2 não foram lidos (7 épocas).",
        "No Fold 1, os critérios G1, G2 e G3 do braço C não foram lidos (3 épocas)."]
    for t in fr["treino"]:
        assert "))" not in t and "não puderam ser lidos" not in t
        x03.conferir_palavras(t)
    # D15 sem mudança: G3 (b) sem R0 e os demais lidos
    fr = x03.montar_frases(ex, {}, [{"braco": "S1", "fold": 0, **sem_r0}], None, [], [], {}, {}, {}, {}, [])
    assert "No Fold 1, o critério G3 (b) do braço S1 não foi lido (R0 do braço ausente ou não finito)." in fr["treino"]


def test_frase_fixa_de_7_4_sem_modelo_de_c_no_fold_1_d19(monkeypatch, fabricado_sem_c0):
    """D19: com o braço C sem modelo no Fold 1, a frase fixa no lugar da condicional de 7.4 sobre o limite de 0,30 p.p.,
    nos mesmos casos (|D| < 0,30 p.p.); com C no Fold 1, a condicional como antes; com C estendido, nenhuma."""
    def comum(d):
        return {"rotulo": "sem diferença demonstrada", "n_folds": 5, "estimativa_primeiro": 0.05,
                "estimativa_segundo": 0.05 - d, "diferenca": d, "ic_baixo": d - 0.01, "ic_alto": d + 0.01,
                "n_folds_abaixo_de_zero": 2, "n_genuinos_usados": 100, "por_fold": {k: d for k in range(5)}}

    ex = _ex_frases(monkeypatch)
    agregados = {("S1-A0", "thousand", "comum", "eer"): comum(0.0029),
                 ("S2-A0", "thousand", "comum", "eer"): comum(-0.003)}          # |D| = 0,30 p.p.: não sai
    sem_c = _passa("S1", range(5)) + _passa("S2", range(5))
    itens = x03.montar_frases(ex, agregados, sem_c, None, [], [], {}, {}, {}, {}, [])["comparacao_principal"]
    assert itens["S1"][2] == x03.FRASE_74_SEM_MODELO_C0 and len(itens["S1"]) == 3
    assert len(itens["S2"]) == 2 and x03.FRASE_74_SEM_MODELO_C0 not in itens["S2"]
    assert not any("menor, em módulo, que o limite" in t for t in (*itens["S1"], *itens["S2"]))
    com_c = x03.montar_frases(ex, agregados, sem_c + _passa("C", (0,)), _c_linha(manda=False), [], [], {}, {}, {}, {},
                              [])["comparacao_principal"]
    assert com_c["S1"][2] == x03.frase_74_abaixo_do_limite(_c_linha()["d_geo"]) and len(com_c["S2"]) == 2
    assert not any(x03.FRASE_74_SEM_MODELO_C0 in t for v in com_c.values() for t in v)
    estendido = x03.montar_frases(ex, agregados, sem_c + _passa("C", range(5)), _c_linha(), [], [], {}, {}, {}, {},
                                  [])["comparacao_principal"]
    assert len(estendido["S1"]) == 2 and len(estendido["S2"]) == 2
    x03.conferir_palavras(x03.FRASE_74_SEM_MODELO_C0)
    # de ponta a ponta: S1 = A0 só no fold de índice 0 (D = 0), S2 muito melhor e C sem modelo nenhum
    _, saida, _ = fabricado_sem_c0
    fr = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["frases"]
    assert fr["comparacao_principal"]["S1"][2] == x03.FRASE_74_SEM_MODELO_C0
    assert x03.FRASE_74_SEM_MODELO_C0 not in fr["comparacao_principal"]["S2"]
    assert f"- {x03.FRASE_74_SEM_MODELO_C0}" in (saida / "relatorio.md").read_text(encoding="utf-8")


def test_contraste_s1_menos_c_do_fold_1_na_secao_7_7_d20(monkeypatch, smoke_cfg, tmp_path, fabricado):
    """D20: com modelo de C no Fold 1, a seção 7.7 mostra S1 − C do Fold 1 (pares em comum) com o intervalo desse fold
    e sem rótulo agregado, nos três ramos de 7.7; sem modelo de S1 nesse fold, a frase fixa; sem modelo de C no Fold 1,
    nenhuma das duas."""
    from types import SimpleNamespace

    assert (x03.frase_77_s1c_fold1(-0.0741, -0.1072, -0.0351)
            == "No Fold 1, S1 − C: −7,41 [−10,72; −3,51] p.p. (intervalo desse fold, sem rótulo agregado).")
    ex = _ex_frases(monkeypatch)
    res = {("S1-C", "thousand", "comum"): {0: SimpleNamespace(diff={"eer": SimpleNamespace(
        estimate=0.0012, ci_low=-0.004, ci_high=0.006)})}}
    esperado = "No Fold 1, S1 − C: +0,12 [−0,40; 0,60] p.p. (intervalo desse fold, sem rótulo agregado)."
    treino = _passa("S1", range(5)) + _passa("S2", range(5)) + _passa("C", (0,))
    for c_linha, tr in ((_c_linha(manda=False), treino), (_c_linha(executada=False), treino),
                        (_c_linha(), treino + _passa("C", range(1, 5)))):      # abaixo, por prazo e estendido
        fr = x03.montar_frases(ex, {}, tr, c_linha, [], [], {}, {}, {}, {}, [], resultados=res)
        assert fr["s1_menos_c_fold1"] == esperado and "controle_c" in fr
    sem_s1_0 = _passa("S1", (2,)) + _passa("S2", range(5)) + _passa("C", (0,))
    fr = x03.montar_frases(ex, {}, sem_s1_0, _c_linha(manda=False), [], [], {}, {}, {}, {}, [], resultados={})
    assert fr["s1_menos_c_fold1"] == x03.FRASE_77_S1C_FOLD1_SEM_S1
    fr = x03.montar_frases(ex, {}, _passa("S1", range(5)) + _passa("S2", range(5)), None, [], [], {}, {}, {}, {}, [],
                           resultados=res)
    assert "s1_menos_c_fold1" not in fr and fr["controle_c"] == x03.FRASE_77_SEM_MODELO_C0
    # relatório: depois da frase de 7.7 e antes da linha da decisão; a seção sai também só com ela
    exr = x03.ExecucaoX03(smoke_cfg, _params_x03(), tmp_path / "rasc", "analisar")
    c = {"decisao_registrada_em": "2026-11-21T08:00:00-0300", "regra_manda_estender": False,
         "limite_de_data_e_hora": PRAZO_ISO}
    corpo = x03.montar_relatorio(exr, {"frases": {"controle_c": "Frase de 7.7.", "s1_menos_c_fold1": esperado},
                                       "controle_c": c}, [], {}, [], [])
    assert (f"## 7. Controle C (seção 7.7)\n\nFrase de 7.7.\n\n{esperado}\n\nDecisão da regra 4.8 registrada em "
            "2026-11-21T08:00:00-0300") in corpo
    so = x03.montar_relatorio(exr, {"frases": {"s1_menos_c_fold1": x03.FRASE_77_S1C_FOLD1_SEM_S1}, "controle_c": None},
                              [], {}, [], [])
    assert f"## 7. Controle C (seção 7.7)\n\n{x03.FRASE_77_S1C_FOLD1_SEM_S1}\n" in so
    sem = x03.montar_relatorio(exr, {"frases": {"controle_c": "Frase de 7.7."}, "controle_c": c}, [], {}, [], [])
    assert "No Fold 1, S1 − C" not in sem and "## 7. Controle C (seção 7.7)\n\nFrase de 7.7.\n\nDecisão" in sem
    for t in (corpo, so, esperado, x03.FRASE_77_S1C_FOLD1_SEM_S1):
        x03.conferir_palavras(t)
    # de ponta a ponta (C = A0 só no Fold 1, S1 em todos os folds): os números do fold 0 de S1-C em contrastes.csv
    cfg, _ = fabricado
    saida = Path(cfg.paths.results) / "x03_segmentacao"
    l = next(l for l in _linhas_csv(saida / "contrastes.csv")
             if (l["contraste"], l["escopo"], l["leitura"], l["metrica"]) == ("S1-C", "fold 0", "comum", "eer"))
    frase = x03.frase_77_s1c_fold1(float(l["diferenca"]), float(l["ic_baixo"]), float(l["ic_alto"]))
    fr = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["frases"]
    assert fr["s1_menos_c_fold1"] == frase
    relatorio = (saida / "relatorio.md").read_text(encoding="utf-8")
    assert f"{fr['controle_c']}\n\n{frase}\n\nDecisão da regra 4.8 registrada em" in relatorio


def test_frase_de_extensao_de_7_7_com_s1_sem_nenhum_modelo_d21(monkeypatch):
    """D21: com a extensão de C feita e S1 sem nenhum modelo, a frase de extensão de 7.7 termina com a frase fixa, no
    lugar de "S1 − C: n/d [n/d; n/d] p.p. (sem rótulo)."; fora desse caso, nada muda."""
    antiga = "O contraste que compara só a entrada é S1 − C: n/d [n/d; n/d] p.p. (sem rótulo)."
    f = x03.frase_77(0.004, 0.0035, True, True, None, s1_sem_modelo=True)
    assert f == x03.frase_77(0.004, 0.0035, True, True, None).replace(antiga, FIM_D21)
    assert f.endswith("foi estendido aos cinco folds. " + FIM_D21) and "n/d" not in f
    for args in ((0.001, 0.002, None, False), (0.004, 0.001, False, True, None, "x")):
        assert x03.frase_77(*args, s1_sem_modelo=True) == x03.frase_77(*args)
    ex = _ex_frases(monkeypatch)
    treino = _passa("S2", range(5)) + _passa("C", range(5))
    fr = x03.montar_frases(ex, {}, treino, _c_linha(), [], [], {}, {}, {}, {}, [], lancados_c=[1, 2, 3, 4])
    assert fr["controle_c"] == f and fr["controle_c"].endswith(FIM_D21)            # _c_linha(): os mesmos d
    assert fr["s1_menos_c_fold1"] == x03.FRASE_77_S1C_FOLD1_SEM_S1                  # D20, S1 sem modelo no Fold 1
    com_s1 = x03.montar_frases(ex, {}, treino + _passa("S1", (3,)), _c_linha(), [], [], {}, {}, {}, {}, [],
                               lancados_c=[1, 2, 3, 4])
    assert com_s1["controle_c"].endswith(antiga) and FIM_D21 not in com_s1["controle_c"]   # S1 com modelo
    x03.conferir_palavras(f)


@pytest.fixture(scope="module")
def fabricado_c_estendido_sem_s1(profile, tmp_path_factory):  # noqa: F811 - fixture importada
    """D18, D20 e D21 de ponta a ponta: S1 sem nenhum modelo; S2 em todos os folds, com o history.csv do fold de índice
    0 encurtado para 7 épocas (G2 e G3 não lidos); C pior que A0 em todos os folds (a regra 4.8 manda estender e a
    extensão está feita), com o history.csv do fold de índice 0 encurtado para 15 épocas (G3 não lido). A análise
    final roda."""
    from irisauth.config import load_config

    raiz = tmp_path_factory.mktemp("x03_c_estendido_sem_s1")
    cfg = build_e1(profile, raiz, a_dprime=3.0, b_dprime=5.0, b_fail_fraction=0.0, latency=False)
    escrever_variantes(Path(cfg.config_path))
    cfg = load_config(cfg.config_path)
    manifest = layout.load_manifest(cfg, "thousand")
    fabricar_segcache(cfg, {"thousand": [int(r) for r in range(0, len(manifest), 9)], "interval": [0, 5], "lamp": [3]})
    for b in ("thousand", "interval", "lamp"):
        preprocess.build_cache(cfg, b)
    geos = {b: segcache.load_geometry(cfg, b) for b in ("thousand", "interval", "lamp")}
    rng = np.random.default_rng(5)
    for fold in FOLDS:
        _escrever_braco(cfg, "S2", fold, rng, geos, 1.5)
        _escrever_braco(cfg, "C", fold, rng, geos, 1.5)
    for braco, n in (("S2", 7), ("C", 15)):
        _historico(layout.e1_dir(x03.cfg_do_braco(cfg, braco), 0) / "history.csv", n=n)
    codigos = [x03.main(["--config", str(cfg.config_path), "--etapa", e]) for e in ("r0", "controle_c")]
    codigos.append(x03.main(["--config", str(cfg.config_path), "--etapa", "analisar", "--sem-figuras"]))
    return cfg, Path(cfg.paths.results) / "x03_segmentacao", codigos


def test_c_estendido_e_s1_sem_modelo_de_ponta_a_ponta_d18_d20_d21(fabricado_c_estendido_sem_s1):
    """D21 (frase de extensão com S1 sem nenhum modelo), D20 (S1 sem modelo no Fold 1 com C com modelo) e D18 (histórico
    curto) num mundo fabricado de ponta a ponta; nenhum "))" no relatório."""
    _, saida, codigos = fabricado_c_estendido_sem_s1
    assert codigos == [0, 0, 0]
    linha = _linhas_csv(saida / "controle_c.csv")[0]
    assert linha["regra_manda_estender"] == "true" and linha["extensao_executada"] == "true"
    fr = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["frases"]
    assert fr["controle_c"].endswith("foi estendido aos cinco folds. " + FIM_D21) and "n/d" not in fr["controle_c"]
    assert fr["s1_menos_c_fold1"] == x03.FRASE_77_S1C_FOLD1_SEM_S1
    relatorio = (saida / "relatorio.md").read_text(encoding="utf-8")
    assert (f"## 7. Controle C (seção 7.7)\n\n{fr['controle_c']}\n\n{x03.FRASE_77_S1C_FOLD1_SEM_S1}\n\nDecisão da regra "
            "4.8 registrada em 20") in relatorio
    assert "No Fold 1, os critérios G2 e G3 do braço S2 não foram lidos (7 épocas)." in fr["treino"]
    assert "No Fold 1, o critério G3 do braço C não foi lido (15 épocas)." in fr["treino"]
    assert [t for t in fr["treino"] if t.startswith("O braço S1")] == [
        f"O braço S1 não produziu modelo no {base.rotulo_fold(k)} (modelo ausente na pasta do braço). O braço S1 não "
        "tem agregado." for k in FOLDS]
    treino = {(l["braco"], l["fold"]): l for l in _linhas_csv(saida / "treino_por_braco.csv")}
    assert treino[("S2", "0")]["g2"] == "não lido (7 épocas)" and treino[("C", "0")]["g3"] == "não lido (15 épocas)"
    assert "))" not in relatorio and "não puderam ser lidos" not in relatorio
    assert not any(l["contraste"].startswith("S1-") or l["contraste"] == "S2-S1"
                   for l in _linhas_csv(saida / "contrastes.csv"))
    x03.conferir_palavras(relatorio)


def test_numero_de_folds_do_perfil_nas_frases_de_7_4_a_7_6_d22(fabricado):
    """D22: com agregado completo, "nos {n} folds" e "{k} de {n} folds" com o número de folds do perfil; com 5, o texto
    de antes; o "cinco folds" de 7.4 e o agregado parcial não mudam; _parcial com o número de folds do perfil."""
    f74 = lambda r, **k: x03.frase_74_comum("S1", r, 0.012, 0.015, -0.003, -0.005, -0.001, 2, 76000, **k)  # noqa: E731
    f75 = lambda r, **k: x03.frase_75(r, 0.012, 0.016, 0.004, 0.001, 0.007, 2, **k)  # noqa: E731
    f76 = lambda r, **k: x03.frase_76("S2", r, 0.012, 0.005, 0.007, 0.004, 0.01, 0.012, 0.42, **k)  # noqa: E731
    for r in ROTULOS:
        assert f74(r, n_perfil=5) == f74(r) and f75(r, n_perfil=5) == f75(r) and f76(r, n_perfil=5) == f76(r)
        for m in (1, 2):                                             # agregado parcial: o texto da seção 4.11
            assert f74(r, n_folds=m, n_perfil=3) == f74(r, n_folds=m) and f75(r, n_folds=m, n_perfil=3) == f75(
                r, n_folds=m) and f76(r, n_folds=m, n_perfil=3) == f76(r, n_folds=m)
    tres = {r: (f74(r, n_perfil=3), f75(r, n_perfil=3), f76(r, n_perfil=3)) for r in ROTULOS}
    assert "(76.000 genuínos nos cinco folds)" in tres["menor"][0] and "p.p., negativa nos 3 folds. Com" in tres["menor"][0]
    assert "p.p., positiva nos 3 folds. Com esta" in tres["maior"][0]
    assert "negativa em 2 de 3 folds. O experimento" in tres["sem diferença demonstrada"][0]
    assert "positiva nos 3 folds). Com" in tres["maior"][1] and "negativa nos 3 folds). Com" in tres["menor"][1]
    assert "(2 de 3 folds com sinal positivo)" in tres["sem diferença demonstrada"][1]
    assert "positiva nos 3 folds). A distância" in tres["maior"][2] and "negativa nos 3 folds). Os dois" in tres["menor"][2]
    for t in (t for v in tres.values() for t in v):
        assert "5 folds" not in t
        x03.conferir_palavras(t)
    assert x03._parcial(3) is True and x03._parcial(3, 3) is False and x03._parcial(5, 6) is True
    assert x03._parcial(None, 3) is False and x03._parcial(5) is False
    assert "No único fold com modelo," in x03.frase_74_reject("S2", "maior", 0.13, 0.02, 0.11, 0.10, 0.12, 0.134,
                                                             n_folds=1, n_perfil=3)
    # de ponta a ponta: o perfil fabricado tem 3 folds, e S1 e S2 têm modelo nos 3
    cfg, _ = fabricado
    fr = json.loads((Path(cfg.paths.results) / "x03_segmentacao" / "resumo.json").read_text(encoding="utf-8"))["frases"]
    n = len(FOLDS)
    textos = [*fr["comparacao_principal"]["S1"], *fr["comparacao_principal"]["S2"], fr["s2_menos_s1"],
              *fr["s_menos_b"]["S1"], *fr["s_menos_b"]["S2"]]
    assert n != 5 and not any("5 folds" in t for t in textos)
    assert any(f"negativa em 0 de {n} folds." in t for t in fr["comparacao_principal"]["S1"])   # S1 = A0
    assert any(f"positiva nos {n} folds." in t for t in fr["comparacao_principal"]["S2"])       # S2 bem pior
    assert f"positiva nos {n} folds)" in fr["s2_menos_s1"]


# ----------------------------------------------------------------------------
# X03, AJUSTE de 22/11/2026 (adendo 11, D23 e D24), agente de IA: mundos FABRICADOS; nenhum número é resultado
# ----------------------------------------------------------------------------

#: X03, AJUSTE de 22/11/2026 (adendo 11, D23): o texto fixado pela decisão, escrito aqui sem ler a constante do módulo
NAO_CALCULADA_D23 = "não pôde ser calculada: não há par em comum entre os dois sistemas nesse conjunto"
#: campos que ficam vazios no contraste "não calculado"
VAZIOS_D23 = ("estimativa_primeiro", "estimativa_segundo", "diferenca", "ic_baixo", "ic_alto", "erro_padrao",
              "n_folds_abaixo_de_zero", "n_folds_acima_de_zero", "ic_t4_baixo", "ic_t4_alto")
ROTULOS_DO_FOLD = ("abaixo de zero", "acima de zero", "inclui zero")


def _vazio(v) -> bool:
    return v is None or v == "" or (isinstance(v, float) and math.isnan(v))


def test_contraste_sem_par_usado_recebe_nao_calculado_d23():
    """D23: num fold, o contraste sem par usado (n_genuinos_usados = 0, n_impostores_usados = 0 ou n_validas = 0)
    recebe "não calculado", nunca "inclui zero", com os campos numéricos do resultado vazios; as contagens que mostram
    a falta de par ficam; com par usado, nada muda."""
    assert x03.NAO_CALCULADA == NAO_CALCULADA_D23 and x03.ROTULO_NAO_CALCULADO == "não calculado"
    assert x03.sem_par_usado(0, 10, 50) and x03.sem_par_usado(10, 0, 50) and x03.sem_par_usado(10, 10, 0)
    assert not x03.sem_par_usado(10, 10, 50) and not x03.sem_par_usado(None, None, 50)
    rng = np.random.default_rng(11)
    cj = _conjunto_fabricado(rng)
    b_original = cj.scores["B"].copy()
    cj.scores["B"] = np.where(cj.com_geometria, np.nan, b_original).astype(np.float32)   # B sem escore onde S1 tem
    av = x03.Avaliador(cj, {"por_fold": [3224495823], "conjunta": {}, "n_boot": 50, "ci_level": 0.95})
    res = av.contraste("S1", "B", "comum")
    assert res.meta["n_genuinos_usados"] == 0 and res.diff["eer"].n_valid == 0
    assert x03.rotulo_do_fold(res.diff["eer"].ci_low, res.diff["eer"].ci_high) == "inclui zero"   # o rótulo de antes
    for m in x03.METRICAS:
        assert x03._fold_sem_par(res, m)
        linha = x03._linha_contraste("S1-B", "thousand", "fold 0", "comum", m, res, semente=7, meta=res.meta)
        assert linha["rotulo"] == "não calculado" and x03.contraste_nao_calculado(linha)
        assert all(_vazio(linha[c]) for c in VAZIOS_D23), linha
        assert (linha["n_genuinos_usados"], linha["n_validas"], linha["n_boot"], linha["n_folds"],
                linha["semente_bootstrap"]) == (0, 0, 50, 1, 7)
    # omit com B sem nenhum escore: S1 usa os seus pares, mas a diferença não tem réplica válida (n_validas = 0)
    cj.scores["B"] = np.full_like(b_original, np.nan)
    av = x03.Avaliador(cj, {"por_fold": [3224495823], "conjunta": {}, "n_boot": 50, "ci_level": 0.95})
    om = av.contraste("S1", "B", "omit")
    assert om.meta["n_genuinos_usados"] > 0 and om.diff["eer"].n_valid == 0
    linha = x03._linha_contraste("S1-B", "thousand", "fold 0", "omit", "eer", om, meta=om.meta)
    assert linha["rotulo"] == "não calculado" and _vazio(linha["estimativa_primeiro"]) and linha["n_genuinos_usados"] > 0
    # com par em comum, como antes
    ok = av.contraste("S1", "A0", "comum")
    linha = x03._linha_contraste("S1-A0", "thousand", "fold 0", "comum", "eer", ok, meta=ok.meta)
    assert linha["rotulo"] in ROTULOS_DO_FOLD and not x03._fold_sem_par(ok, "eer") and not _vazio(linha["diferenca"])
    # a linha agregada sem nenhum fold com par
    ag = x03._linha_contraste_sem_folds("S1-B", "interval", "media_dos_modelos", "comum", "eer", 50, 0.004)
    assert ag["rotulo"] == "não calculado" and ag["n_folds"] == 0 and ag["n_genuinos_usados"] == 0
    assert all(_vazio(ag[c]) for c in VAZIOS_D23) and ag["desvio_entre_treinos_x01"] == 0.004
    assert set(ag) == set(x03.COLUNAS["contrastes.csv"])


@pytest.mark.parametrize("braco", ("S1", "S2"))
def test_frases_do_contraste_nao_calculado_d23(braco):
    """D23: a frase que citaria o número e o rótulo diz que a diferença "não pôde ser calculada: ..."; some "O
    experimento não demonstrou diferença..."; com o padrão dos parâmetros novos, nada muda."""
    nc, nan = "não calculado", float("nan")
    artigo, curta = x03.ARTIGO_DA_ENTRADA[braco], x03.CURTA_DA_ENTRADA[braco]
    f76 = x03.frase_76(braco, nc, nan, nan, nan, nan, nan, nan, nan)
    assert f76 == (f"Nos pares que o open-iris compara, a diferença de EER entre a CNN sobre {artigo} e o open-iris "
                   f"{NAO_CALCULADA_D23}. Os dois usam o mesmo segmentador, treinado com subconjuntos do CASIA-IrisV4. "
                   "A CNN foi treinada nesta base; o código de íris do open-iris não é treinado.")
    textos = [f76,
              x03.frase_74_comum(braco, nc, nan, nan, nan, nan, nan, 0, 0),
              x03.frase_74_reject(braco, nc, nan, nan, nan, nan, nan, nan),
              x03.frase_74_omit(braco, nan, nan, nao_calculado=True),
              x03.frase_75(nc, nan, nan, nan, nan, nan, 0),
              x03.frase_76_reject(nan, nan, nan, nan, nan, nao_calculado=True),
              x03.frase_78(braco, "interval", nc, nan, nan, nan, nan, nan, 0, 0.04, 0.15, 4.0, nan, nan, nan,
                           nao_calculado_b=True),
              x03.frase_77(0.004, 0.0035, True, True, {"rotulo": nc}),
              x03.FRASE_77_S1C_FOLD1_NAO_CALCULADO]
    for t in textos:
        assert NAO_CALCULADA_D23 in t and "n/d" not in t and "não demonstrou" not in t, t
        x03.conferir_palavras(t)
    assert textos[1] == (f"Nos pares em que o open-iris localiza a íris nas duas imagens, a diferença de EER entre a "
                         f"rede sobre {artigo} e a de olho inteiro {NAO_CALCULADA_D23}.")
    assert textos[2] == (f"Como sistema de captura única, a diferença de EER entre o braço com {curta} e o olho inteiro "
                         f"{NAO_CALCULADA_D23}.")
    assert textos[7].endswith(f"O contraste que compara só a entrada é S1 − C, e a diferença {NAO_CALCULADA_D23}.")
    assert textos[8] == f"No Fold 1, a diferença S1 − C {NAO_CALCULADA_D23}."
    # 7.8: só a frase da diferença para o open-iris troca (nao_calculado_b); o resto, igual
    for rotulo in ROTULOS:
        com_b = x03.frase_78(braco, "interval", rotulo, *ARGS_78)
        assert "A diferença para o open-iris nos pares que ele compara é de +3,00 [1,00; 5,00] p.p." in com_b
        assert x03.frase_78(braco, "interval", rotulo, *ARGS_78, nao_calculado_b=True) == com_b.replace(
            "A diferença para o open-iris nos pares que ele compara é de +3,00 [1,00; 5,00] p.p.",
            f"A diferença para o open-iris nos pares que ele compara {NAO_CALCULADA_D23}.")
        assert x03.frase_78(braco, "interval", rotulo, *ARGS_78, nao_calculado_b=False) == com_b
        sem_a0 = x03.frase_78(braco, "interval", nc, *ARGS_78)
        assert sem_a0.startswith(f"No Interval, a diferença de EER entre a rede sobre {artigo} e a rede de olho inteiro "
                                 f"{NAO_CALCULADA_D23}. A queda em relação ao teste do Thousand")
        assert sem_a0.split(" A queda em relação")[1] == com_b.split(" A queda em relação")[1]
    # 7.5: o fim fixo continua; padrão dos parâmetros novos: o texto de antes
    f75 = x03.frase_75(nc, nan, nan, nan, nan, nan, 0)
    assert f75.startswith(f"A diferença de EER entre S2 e S1 (trocar por 255 tudo o que não é íris) {NAO_CALCULADA_D23}."
                          " O contorno da máscara continua visível em S2")
    assert x03.frase_74_omit(braco, 0.004, 0.02, nao_calculado=False) == x03.frase_74_omit(braco, 0.004, 0.02)
    assert (x03.frase_76_reject(0.134, 0.135, 0.001, -0.002, 0.004, nao_calculado=False)
            == x03.frase_76_reject(0.134, 0.135, 0.001, -0.002, 0.004))
    s1c = {"diferenca": -0.002, "ic_baixo": -0.004, "ic_alto": -0.001, "rotulo": "menor"}
    assert x03.frase_77(0.004, 0.001, True, True, s1c).endswith("p.p. (menor).")


def test_montar_frases_e_relatorio_com_contrastes_nao_calculados_d23(monkeypatch, smoke_cfg, tmp_path):
    """D23 pelo caminho de montar_frases e de montar_relatorio: os contrastes "não calculado" (sem nenhum fold com par)
    saem com as frases da decisão, sem erro com as contagens vazias; as frases de 7.9 não mudam; na tabela do
    relatório, "não calculado" e "n/d"."""
    from types import SimpleNamespace

    ex = _ex_frases(monkeypatch)
    nc = lambda nome, base_nome, leitura: {  # noqa: E731
        **x03._linha_contraste_sem_folds(nome, base_nome, "agregado" if base_nome == "thousand" else "media_dos_modelos",
                                         leitura, "eer", 1000), "por_fold": {}}
    agregados = {(f"{b}-{o}", "thousand", leitura, "eer"): nc(f"{b}-{o}", "thousand", leitura)
                 for b in ("S1", "S2") for o in ("A0", "B") for leitura in ("comum", "reject", "omit")}
    agregados[("S2-S1", "thousand", "comum", "eer")] = nc("S2-S1", "thousand", "comum")
    for b in ("S1", "S2"):
        for o in ("A0", "B"):
            agregados[(f"{b}-{o}", "interval", "comum", "eer")] = nc(f"{b}-{o}", "interval", "comum")
    treino = _passa("S1", range(5)) + _passa("S2", range(5)) + _passa("C", (0,))
    sem_par = SimpleNamespace(meta={"n_genuinos_usados": 0, "n_impostores_usados": 12},
                              diff={"eer": SimpleNamespace(estimate=float("nan"), ci_low=float("nan"),
                                                           ci_high=float("nan"), n_valid=0)})
    resultados = {("S1-C", "thousand", "comum"): {0: sem_par}}
    fr = x03.montar_frases(ex, agregados, treino, _c_linha(manda=False), [], [], {}, {}, {}, {},
                           ["thousand", "interval"], resultados=resultados)
    nan = float("nan")
    for braco in ("S1", "S2"):
        assert fr["comparacao_principal"][braco] == [
            x03.frase_74_comum(braco, "não calculado", nan, nan, nan, nan, nan, 0, 0), x03.segue_sempre_74(nan),
            x03.frase_74_reject(braco, "não calculado", nan, nan, nan, nan, nan, nan),
            x03.frase_74_omit(braco, nan, nan, nao_calculado=True)]
        assert fr["s_menos_b"][braco] == [x03.frase_76(braco, "não calculado", nan, nan, nan, nan, nan, nan, nan),
                                          x03.frase_76_reject(nan, nan, nan, nan, nan, nao_calculado=True)]
        assert NAO_CALCULADA_D23 in fr["entre_sensores"][f"{braco}|interval"][0]
        assert f"A diferença para o open-iris nos pares que ele compara {NAO_CALCULADA_D23}." in (
            fr["entre_sensores"][f"{braco}|interval"][0])
    assert fr["s2_menos_s1"] == x03.frase_75("não calculado", nan, nan, nan, nan, nan, 0)
    assert fr["s1_menos_c_fold1"] == x03.FRASE_77_S1C_FOLD1_NAO_CALCULADO
    textos = [*fr["comparacao_principal"]["S1"], *fr["comparacao_principal"]["S2"], fr["s2_menos_s1"],
              *fr["s_menos_b"]["S1"], *fr["s_menos_b"]["S2"], fr["s1_menos_c_fold1"]]
    assert not any("não demonstrou" in t or "n/d [n/d" in t for t in textos)
    assert not any("menor, em módulo, que o limite" in t for t in textos)            # sem diferença, sem comparação
    # 7.9 não muda
    assert fr["treino"] == x03.montar_frases(ex, {}, treino, _c_linha(manda=False), [], [], {}, {}, {}, {}, [])["treino"]
    # 7.7 com a extensão feita e S1 − C "não calculado" no agregado
    estendido = x03.montar_frases(ex, {("S1-C", "thousand", "comum", "eer"): nc("S1-C", "thousand", "comum")},
                                  treino + _passa("C", range(1, 5)), _c_linha(), [], [], {}, {}, {}, {}, [],
                                  lancados_c=[1, 2, 3, 4])
    assert estendido["controle_c"].endswith(f"S1 − C, e a diferença {NAO_CALCULADA_D23}.")
    # relatório: a linha da tabela de contrastes
    exr = x03.ExecucaoX03(smoke_cfg, _params_x03(), tmp_path / "rasc", "analisar")
    corpo = x03.montar_relatorio(exr, {"frases": fr, "controle_c": None}, [], agregados, [], [])
    assert "| S1-B | Thousand | comum | n/d | [n/d; n/d] | não calculado | n/d |" in corpo
    assert "| S2-A0 | Interval | comum | n/d | [n/d; n/d] | não calculado | n/d |" in corpo
    celulas = [c.strip() for linha in corpo.splitlines() if linha.startswith("| ") for c in linha.split("|")]
    assert not any(c in ("None", "nan") or c.startswith(("None/", "nan/")) for c in celulas)
    x03.conferir_palavras(corpo)


@pytest.fixture(scope="module")
def fabricado_sem_par_com_b(profile, tmp_path_factory):  # noqa: F811 - fixture importada
    """D23 de ponta a ponta: S1 e S2 em todos os folds e C só no fold de índice 0 (C = A0); B sem escore nos pares com
    geometria do Interval em todos os folds (S1 − B e S2 − B sem nenhum par em comum no Interval) e do Lamp só no
    fold de índice 0 (no Lamp, o agregado sai dos outros folds); no Thousand, B com escore em todos os pares."""
    from irisauth.config import load_config

    raiz = tmp_path_factory.mktemp("x03_sem_par_com_b")
    cfg = build_e1(profile, raiz, a_dprime=3.0, b_dprime=5.0, b_fail_fraction=0.0, latency=False)
    escrever_variantes(Path(cfg.config_path))
    cfg = load_config(cfg.config_path)
    manifest = layout.load_manifest(cfg, "thousand")
    fabricar_segcache(cfg, {"thousand": [int(r) for r in range(0, len(manifest), 9)], "interval": [0, 5], "lamp": [3]})
    for b in ("thousand", "interval", "lamp"):
        preprocess.build_cache(cfg, b)
    geos = {b: segcache.load_geometry(cfg, b) for b in ("thousand", "interval", "lamp")}
    rng = np.random.default_rng(23)
    for fold in FOLDS:
        _escrever_braco(cfg, "S1", fold, rng, geos, 3.4)
        _escrever_braco(cfg, "S2", fold, rng, geos, 2.2)
    _escrever_braco(cfg, "C", 0, rng, geos, None)
    for base_nome, folds_b in (("interval", FOLDS), ("lamp", (0,))):
        nome = x03.nome_do_conjunto(base_nome, 0)
        com = x03.geometria_por_par(layout.load_pairs(cfg, nome), geos[base_nome])
        for fold in folds_b:
            caminho = common.scores_file(cfg, fold, "openiris", nome)
            score, meta = common.load_scores(caminho)
            common.save_scores(caminho, np.where(com, np.nan, score).astype(np.float32), meta)
    codigos = [x03.main(["--config", str(cfg.config_path), "--etapa", e]) for e in ("r0", "controle_c")]
    codigos.append(x03.main(["--config", str(cfg.config_path), "--etapa", "analisar", "--sem-figuras"]))
    return cfg, Path(cfg.paths.results) / "x03_segmentacao", codigos


def test_s_menos_b_sem_par_em_comum_no_interval_e_com_par_no_thousand_d23(fabricado_sem_par_com_b):
    """D23 de ponta a ponta: no Interval, S1 − B e S2 − B "não calculado" em todos os folds e no agregado (sem fold);
    no Lamp, o fold de índice 0 sem par fica fora do agregado (agregado parcial dos outros folds, nas réplicas também);
    no Thousand, nada "não calculado"; a frase de 7.8 diz que a diferença para o open-iris não pôde ser calculada;
    nenhum "n/d [n/d; n/d] p.p." no relatório."""
    cfg, saida, codigos = fabricado_sem_par_com_b
    assert codigos == [0, 0, 0]
    n = len(FOLDS)
    linhas = _linhas_csv(saida / "contrastes.csv")
    for l in linhas:                             # a regra: todo contraste sem par usado é "não calculado", e só ele
        sem = "0" in (l["n_genuinos_usados"], l["n_impostores_usados"], l["n_validas"])
        assert (l["rotulo"] == "não calculado") == sem, l
        if sem:
            assert all(l[c] == "" for c in VAZIOS_D23), l
    for braco in ("S1", "S2"):
        inter = [l for l in linhas if (l["contraste"], l["base"], l["leitura"]) == (f"{braco}-B", "interval", "comum")]
        assert len(inter) == (n + 1) * len(x03.METRICAS)
        assert all(l["rotulo"] == "não calculado" and l["n_genuinos_usados"] == "0" for l in inter)
        assert [l["n_folds"] for l in inter if l["escopo"] == "media_dos_modelos"] == ["0"] * len(x03.METRICAS)
        assert not any(l["rotulo"] == "não calculado" for l in linhas
                       if l["contraste"] == f"{braco}-B" and l["base"] == "thousand")
        assert any(l["rotulo"] != "não calculado" for l in linhas
                   if (l["contraste"], l["base"]) == (f"{braco}-B", "interval") and l["leitura"] != "comum")
        lamp = {l["escopo"]: l for l in linhas
                if (l["contraste"], l["base"], l["leitura"], l["metrica"]) == (f"{braco}-B", "lamp", "comum", "eer")}
        assert lamp["fold 0"]["rotulo"] == "não calculado"
        outros = [lamp[f"fold {k}"] for k in FOLDS[1:]]
        assert all(l["rotulo"] in ROTULOS_DO_FOLD for l in outros)
        ag = lamp["media_dos_modelos"]
        assert ag["rotulo"].endswith(f" (agregado parcial, {n - 1} de {n} folds)") and ag["n_folds"] == str(n - 1)
        assert int(ag["n_genuinos_usados"]) == sum(int(l["n_genuinos_usados"]) for l in outros) > 0
        d_outros = [float(l["diferenca"]) for l in outros]
        assert float(ag["diferenca"]) == pytest.approx(float(np.mean(d_outros)), abs=1e-15)
        assert int(ag["n_folds_abaixo_de_zero"]) == sum(d < 0 for d in d_outros)
        assert int(ag["n_folds_acima_de_zero"]) == sum(d > 0 for d in d_outros)
    artefatos = Path(cfg.paths.artifacts) / "a1" / "x03_segmentacao"
    with np.load(artefatos / "bootstrap_interval.npz", allow_pickle=False) as z:
        nomes = [str(v) for v in z["nomes"]]
    assert "S1-B|comum|fold0|diferenca|eer" in nomes and "S1-A0|comum|media_dos_modelos|diferenca|eer" in nomes
    assert not any(v.startswith(("S1-B|comum|media_dos_modelos|", "S2-B|comum|media_dos_modelos|")) for v in nomes)
    with np.load(artefatos / "bootstrap_lamp.npz", allow_pickle=False) as z:
        arr = z["replicas"]  # lido uma vez
        rep = {str(v): arr[i] for i, v in enumerate(z["nomes"])}
    for braco in ("S1", "S2"):
        esperado = np.vstack([rep[f"{braco}-B|comum|fold{k}|diferenca|eer"] for k in FOLDS[1:]]).mean(axis=0)
        assert np.array_equal(rep[f"{braco}-B|comum|media_dos_modelos|diferenca|eer"], esperado, equal_nan=True)
    fr = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["frases"]
    fim_b = f"A diferença para o open-iris nos pares que ele compara {NAO_CALCULADA_D23}."
    for braco in ("S1", "S2"):
        t_int = fr["entre_sensores"][f"{braco}|interval"][0]
        assert fim_b in t_int and "n/d" not in t_int, t_int
        t_lamp = fr["entre_sensores"][f"{braco}|lamp"][0]
        assert fim_b not in t_lamp and "A diferença para o open-iris nos pares que ele compara é de " in t_lamp
        assert not any(NAO_CALCULADA_D23 in t for t in fr["s_menos_b"][braco])         # Thousand: com par em comum
    assert not any(t.startswith(("O braço S1 não produziu", "O braço S2 não produziu")) for t in fr["treino"])
    relatorio = (saida / "relatorio.md").read_text(encoding="utf-8")
    for braco in ("S1", "S2"):
        assert f"| {braco}-B | Interval | comum | n/d | [n/d; n/d] | não calculado | n/d |" in relatorio
        assert f"| {braco}-B | Lamp | comum |" in relatorio
    assert "n/d [n/d; n/d] p.p." not in relatorio and f"- {x03.incerteza_parcial(n)}" in relatorio
    principais = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))["principais"]
    assert principais["S1-B|interval|comum"] == {"diferenca": None, "ic_baixo": None, "ic_alto": None,
                                                 "rotulo": "não calculado"}
    x03.conferir_palavras(relatorio)


def test_resumo_do_x02_que_nao_deixa_comecar_em_perfil_que_nao_e_de_resultado_d24(tmp_path, capsys):
    """D24: com o resumo do X02 presente e pode_comecar falso, bases_na_avaliacao recusa com o motivo do resumo em
    todo perfil; na etapa r0 de um perfil de fumaça, a mensagem é a do resumo, e "o cache segmentado do Thousand não
    existe" fica para o resumo que deixa começar sem o cache do Thousand."""
    import shutil
    from types import SimpleNamespace

    from irisauth.config import load_config
    from extensao_x03_fabricados import gravar_resumo_do_x02

    cfg = SimpleNamespace(paths=SimpleNamespace(results=str(tmp_path / "res"), artifacts=str(tmp_path / "art")),
                          preprocess=SimpleNamespace(height=150, width=150, pad_value=255))
    for b in ("thousand", "interval"):
        segcache.geometry_path(cfg, b).parent.mkdir(parents=True, exist_ok=True)
        segcache.geometry_path(cfg, b).write_bytes(b"lateral fabricado")
    for is_result in (False, True):
        ex = _ex_falso(cfg, tmp_path, is_result=is_result)
        gravar_resumo_do_x02(cfg, fora=("lamp",), pode_comecar=False)
        with pytest.raises(base.ErroExtensao, match=r"^pelo resumo do X02 o X03 não pode começar: fabricado$"):
            x03.bases_na_avaliacao(ex)
        gravar_resumo_do_x02(cfg, fora=("lamp",))
        assert x03.bases_na_avaliacao(ex) == ["thousand", "interval"]
    # de ponta a ponta, na etapa r0 de um perfil de fumaça sem cache segmentado
    raiz = tmp_path / "raiz"
    (raiz / "configs").mkdir(parents=True)
    perfil = raiz / "configs" / "perfil.yaml"
    perfil.write_text(yaml.safe_dump({"_base_": str(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"),
                                      "project_root": str(raiz), "paths": {"results": str(raiz / "results" / "a1")}}),
                      encoding="utf-8")
    shutil.copy2(Path(__file__).resolve().parents[1] / "configs" / "extensao_a1.yaml", raiz / "configs")
    cfg_p = load_config(perfil)
    assert not common.profile_info(cfg_p)["is_result"]
    todas = ("thousand", "interval", "lamp")
    gravar_resumo_do_x02(cfg_p, fora=todas, pode_comecar=False)
    assert x03.main(["--config", str(perfil), "--etapa", "r0"]) == 1
    erro = capsys.readouterr().err
    assert "pelo resumo do X02 o X03 não pode começar: fabricado" in erro
    assert "o cache segmentado do Thousand não existe" not in erro
    registro = Path(cfg_p.paths.results) / "x03_segmentacao" / "etapas" / "r0" / "PROCEDENCIA.json"
    assert "pelo resumo do X02 o X03 não pode começar" in json.loads(registro.read_text(encoding="utf-8"))["resumo"]["erro"]
    gravar_resumo_do_x02(cfg_p, fora=todas)                       # o resumo deixa começar e falta o cache do Thousand
    assert x03.main(["--config", str(perfil), "--etapa", "r0"]) == 1
    erro = capsys.readouterr().err
    assert "o cache segmentado do Thousand não existe: o X03 não começa" in erro and "pelo resumo do X02" not in erro
