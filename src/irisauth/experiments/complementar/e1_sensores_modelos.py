"""C14 — E1: comparação direta entre sensores, variância entre modelos, seleção e latência.

Análise COMPLEMENTAR e post hoc do bloco C14 (item M14) do plano
``docs/registros/plano_analises_complementares_20261119.md``. A especificação, que este módulo implementa
definição por definição, está em
``docs/registros/plano_analises_complementares_20261119/C14_e1_sensores_modelos.md``, e os parâmetros, na seção
``e1_sensores_modelos`` de ``configs/complementar.yaml``. Tudo aqui é descritivo: nenhuma saída é teste de
hipótese, e nenhuma decisão registrada em ``docs/protocolo.md`` muda.

Mapa das definições (o número da definição está na docstring de cada função):

* 1 — convenções, posição de intervalo e unidades: :func:`posicao_intervalo`, funções ``fmt_*``;
* 2 — cabeça a cabeça por sensor: :func:`multiplicidades_conjuntas`, :func:`mascarar_pares_em_comum`,
  :func:`pareado`, :func:`bootstrap_cabeca_a_cabeca`, :func:`linhas_cabeca`;
* 3 — teto da AUC de B com ``reject``: :func:`teto_auc`, :func:`tabela_teto_auc`;
* 4 — limiares transferidos e recalibrados: :func:`limiares_do_fold`, :func:`razao_rho`, :func:`faixa_rho`,
  :func:`resumo_limiares`;
* 5 — centragem e branqueamento não transdutivos: :func:`particao`, :func:`mascara_avaliada`,
  :func:`reindexar`, :func:`transformar`, :func:`parametros_branqueamento`, :func:`produtos_internos`,
  :func:`metricas_de_curva`, :func:`resumo_centragem`, :func:`classe_centragem`;
* 6 e 7 — dispersão entre modelos e entre folds: :func:`dispersao`;
* 8 — homogeneidade (Q, τ̂², I²): :func:`homogeneidade`;
* 9 — fold como unidade: :func:`fold_como_unidade`;
* 10 — régua das diferenças pequenas: :func:`regua`;
* 11 — validação × teste: :func:`escores_validacao`, :func:`tabela_validacao_teste`;
* 12 — ruído de época: :func:`ruido_de_epoca`;
* 13 — diagnóstico do treino: :func:`diagnostico_treino`;
* 14 — margem em modo de inferência com protótipos: :func:`margem_por_prototipos`;
* 15 a 17 — latência por fold, média geométrica, ordem e autocorrelação: :func:`razao_latencia`,
  :func:`media_geometrica`, :func:`autocorrelacao_1`, :func:`ordem_de_medicao`;
* 18 — latência por etapa e condição: :func:`por_etapa`, :func:`para_utc`;
* 19 — nota sobre o Wilcoxon: :func:`nota_wilcoxon`;
* 20 — textos fixos e termos que não aparecem: constantes ``TEXTO_*`` e :func:`conferir_termos`;
* leitura prevista: funções ``frase_*``.

Execução oficial (cópia congelada, os cinco folds)::

    scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.complementar.e1_sensores_modelos \
        --config configs/full.yaml

Rascunho (``--folds`` e ``--sorteios-rascunho`` só são aceitos com ``--rascunho``)::

    .venv/bin/python -m irisauth.experiments.complementar.e1_sensores_modelos --config configs/full.yaml \
        --rascunho <pasta> --folds 0

Com ``--folds`` parcial, só as etapas que leem os artefatos de cada fold (itens 2, 4, 5, 11, 12, 13 e 14)
ficam restritas aos folds pedidos; os agregados de cinco folds do item 2 (e os controles 4 e 5 das linhas
``aggregate``) não são calculados, e isso fica registrado em ``resumo.json``. Os itens 3, 6 a 10 e 15 a 19, que
só leem tabelas gravadas, usam sempre os cinco folds.
"""
from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.config import cli_errors, load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.complementar import comum
from irisauth.metrics import biometric, bootstrap
from irisauth.metrics import stats as mstats
from irisauth.metrics.bootstrap import Estimate, PairedBootstrapResult

MODULO = "e1_sensores_modelos"
BLOCO = 14
DESCRICAO = ("E1: comparação direta entre sensores, variância entre modelos, seleção e latência "
             "(tabelas descritivas do que já está gravado; C14)")
log = logging.getLogger("irisauth.experiments.complementar.e1_sensores_modelos")

A, B, R = "cnn", "openiris", "resnet50"
BASES = ("interval", "lamp")
NOME_BASE = {"interval": "Interval", "lamp": "Lamp", "thousand": "Thousand"}
NOME_SISTEMA = {A: "A", B: "B", R: "ResNet50"}
AUC = "auc"
DEGENERADO = "degenerado (o mesmo valor em todas as réplicas)"
NAO_SE_APLICA = "não se aplica (não é diferença)"
ND = common.MISSING
ESCOPO_AGREGADO = "agregado"
TRANSFORMACOES = ("T0", "T1", "T2", "T3")
NOME_TRANSF = {"T0": "bruto", "T1": "centragem pela metade", "T2": "branqueamento pela metade",
               "T3": "centragem pelo treino do Thousand", "B": "B (escores gravados)"}
ORIGENS_LIMIAR = {
    "a": "limiar de EER do teste do Thousand",
    "b": "limiar de FMR alvo do teste do Thousand",
    "c": "limiar de validação (a priori)",
    "d": "limiar recalibrado no sensor",
}
LATENCIA_SISTEMAS = ("cnn_cpu", "cnn_auto", "openiris")
NOME_LATENCIA = {"cnn_cpu": "A em CPU", "cnn_auto": "A em GPU", "openiris": "B"}

# ---- Definição 20: textos fixos -------------------------------------------------------------------------
TEXTO_I = ("A comparação A × B é entre sistemas e confunde ausência de segmentação, extrator, dados de treino e "
           "resolução de entrada; não sustenta atribuição causal à segmentação.")
TEXTO_II = ("O modelo de segmentação do open-iris foi treinado em outro sensor, segundo o roteiro; isso não foi "
            "conferido.")
TEXTO_III = "destas implementações nesta máquina"
TEXTO_IV = ("Todas as bases são do CASIA-IrisV4; o Thousand é de sessão única, e as taxas absolutas nele são "
            "otimistas em relação a dados de várias sessões; o CASIA informa possível sobreposição de indivíduos "
            "entre Thousand, Interval e Lamp (protocolo, linhas 82-91, 107-109 e 315-318); não se conferiu se o "
            "Interval tem capturas de mais de uma sessão.")
TEXTO_V = ("Leitura descritiva; não substitui a regra de decisão da seção 9.3, e a decisão registrada do E1 não "
           "muda. A hipótese confirmatória é definida só no teste do Thousand.")
ROTULO_CENTRAGEM = ("adaptação não supervisionada com imagens não rotuladas do sensor-alvo; cenário diferente do "
                    "'sem re-treino' do E1")
ROTULO_RESNET = ("linha exploratória; segundo sistema sem segmentação (pacote ResNet50 pré-treinada com a sua "
                 "receita), não ablação")
NOTA_LIMIARES = (
    "O limiar de (a), o de (b) e o thresholds[\"eer\"] de (c) são escores observados, na convenção das métricas "
    "(biometric.eer_with_threshold e threshold_at_fmr). Os limiares fmr_0.01 e fmr_0.001 de (c) seguem a convenção "
    "do treino (scoring.impostor_threshold_at_fmr: o menor float32 acima do (k+1)-ésimo maior impostor, extremo "
    "inferior do intervalo de limiares equivalentes). Aplicados a outro conjunto, um escore entre os dois valores é "
    "aceito pela convenção do treino e rejeitado pela das métricas (protocolo, seção 8.1).")
NOTA_Q_I = ("O Q supõe erros amostrais independentes entre folds (verdade para os blocos de teste, que são "
            "disjuntos) e um erro padrão bem estimado pelo bootstrap; a heterogeneidade que ele capta soma variação "
            "entre modelos e diferenças entre blocos de teste, e os modelos compartilham indivíduos de treino.")
NOTA_VALIDACAO = ("As validações de folds diferentes compartilham indivíduos (protocolo, seção 3.5); a contagem "
                  "\"k de 5\" não é de réplicas independentes.")
NOTA_TREINO = ("As colunas de perda e acurácia são médias da época em modo de treino, com dropout e aumento ativos; "
               "as colunas com margem não são usadas pelo protocolo (P1, linhas 570-575) e não medem saturação do "
               "objetivo; is_best = 1 marca toda época que melhorou o melhor valor até ali, e não só a escolhida.")
NOTA_MARGEM = ("Os protótipos não são os centros aprendidos da ArcFace; a validação tem 160 classes, contra 1.440 do "
               "treino, e por isso o nível de θ_alheio não se compara entre as duas populações.")
NOTA_MODELO_UNIDADE = ("a amostra de teste não muda entre folds, e esse intervalo descreve só a variação entre "
                       "modelos, sem a incerteza da amostra de indivíduos (o contrário do intervalo condicional)")
FRASE_METODO_LATENCIA = ("em cada fold mediu-se A em CPU, depois A em GPU e depois B, sem intercalar, e os cinco "
                         "folds rodaram em sequência")
THREADS_A = ("threads do TensorFlow no padrão da biblioteca; o código não as fixa, o subprocesso herda as variáveis "
             "de ambiente do e1_run e nada disso foi gravado")
THREADS_B = ("threads padrão do onnxruntime; a medição remove do ambiente os limites OMP_NUM_THREADS, "
             "OPENBLAS_NUM_THREADS, VECLIB_MAXIMUM_THREADS e MKL_NUM_THREADS (baseline/latency.py)")
DISPOSITIVO_B = "cpu (fixado pelo código; não gravado no meta)"
NOTA_MULTIPLICIDADE = ("Todos os intervalos e valores-p deste bloco são marginais e descritivos, sem ajuste para "
                       "comparações múltiplas. Nenhum deles é lido sozinho como evidência.")
CAMPOS_BOOT = ("estimate", "ci_low", "ci_high", "std_error", "boot_mean", "n_valid")


# ============================================================================
# Definição 1: convenções, posição de intervalo e unidades
# ============================================================================

def _finito(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


def posicao_intervalo(l: Any, u: Any, metrica: str, delta: float = 0.01) -> str:
    """Definição 1: posição de um intervalo [l; u] de uma diferença (descrição, não decisão).

    Em diferenças de EER usa δ (fração): "inteiro abaixo de 0" (u < 0), "contém 0" (l ≤ 0 ≤ u), "entre 0 e δ"
    (l > 0 e u < δ), "contém δ" (l > 0 e l ≤ δ ≤ u) e "inteiro acima de δ" (l > δ); nas outras métricas, só em
    relação a 0. Extremos fechados. Um intervalo com l = u é "degenerado (o mesmo valor em todas as réplicas)".
    """
    if not (_finito(l) and _finito(u)):
        return ND
    l, u = float(l), float(u)
    if l == u:
        return DEGENERADO
    if u < 0:
        return "inteiro abaixo de 0"
    if l <= 0 <= u:
        return "contém 0"
    if metrica != "eer":
        return "inteiro acima de 0"
    if u < delta:
        return "entre 0 e δ"
    if l <= delta <= u:
        return "contém δ"
    return "inteiro acima de δ"


def fmt_taxa(x: Any) -> str:
    """Definição 1: taxa (fração) em % com duas casas."""
    return common.fmt_pct(x, 2)


def fmt_pp(x: Any) -> str:
    """Definição 1: diferença (fração) em pontos percentuais com duas casas."""
    return ND if not _finito(x) else common.fmt_num(100.0 * float(x), 2)


def fmt_auc(x: Any) -> str:
    """Definição 1: AUC com quatro casas."""
    return common.fmt_num(x, 4)


def fmt_rad(x: Any) -> str:
    """Definição 1: ângulo em radianos com três casas."""
    return common.fmt_num(x, 3)


def fmt_ms(x: Any, sistema: str) -> str:
    """Definição 1: latência de A em ms com três casas e de B com uma."""
    return common.fmt_num(x, 1 if sistema == "openiris" else 3)


def fmt_razao(x: Any) -> str:
    """Definição 1: razão com uma casa."""
    return common.fmt_num(x, 1)


def fmt_corr(x: Any) -> str:
    """Definição 1: correlação, Q e I² com duas casas."""
    return common.fmt_num(x, 2)


def fmt_p(p: Any) -> str:
    """Definição 1: valor-p com três casas, ou "< 0,001"."""
    if not _finito(p):
        return ND
    return "< 0,001" if float(p) < 0.001 else common.fmt_num(p, 3)


def fmt_ic(l: Any, u: Any, fmt=fmt_pp) -> str:
    return f"[{fmt(l)}; {fmt(u)}]"


def lista(valores: Sequence[Any], fmt) -> str:
    """Valores por fold, na ordem dos folds, separados por " / "."""
    return " / ".join(fmt(v) for v in valores)


def conferir_termos(texto: str, termos: Sequence[str]) -> None:
    """Definição 20 (vi): recusa um texto que contenha algum dos termos proibidos (sem diferenciar maiúsculas)."""
    baixo = texto.lower()
    achados = [t for t in termos if t.lower() in baixo]
    if achados:
        raise comum.ErroComplementar(f"termos proibidos pela definição 20 (vi) no texto do bloco: {achados}")


def nome_metrica(m: str) -> str:
    return {"eer": "EER", "fnmr@fmr=0.01": "FNMR em FMR = 1%", "fnmr@fmr=0.001": "FNMR em FMR = 0,1%",
            AUC: "AUC"}.get(m, m)


# ============================================================================
# Definição 2: cabeça a cabeça por sensor
# ============================================================================

def multiplicidades_conjuntas(subjects_dos_folds: Sequence[Sequence[str]], n_boot: int, semente: int
                              ) -> list[np.ndarray]:
    """Definição 2 (incerteza): multiplicidades conjuntas do E1 para o Interval e o Lamp.

    união = ``numpy.unique`` dos ``subjects`` dos folds; M = ``draw_multiplicities(len(união), n_boot, semente)``;
    colunas do fold = ``M[:, numpy.searchsorted(união, subjects)]`` (como em ``e1_analysis.analyse``).
    """
    ids = [np.asarray(s).astype(str) for s in subjects_dos_folds]
    uniao = np.unique(np.concatenate(ids))
    M = bootstrap.draw_multiplicities(uniao.size, int(n_boot), int(semente))
    return [M[:, np.searchsorted(uniao, s)] for s in ids]


def mascarar_pares_em_comum(score_a: np.ndarray, score_b: np.ndarray, *outros: np.ndarray) -> list[np.ndarray]:
    """Definição 2 (c): NaN onde A ou B não tem escore, em float32 (``e1_analysis._analyse_pairset``)."""
    falta = np.isnan(score_a) | np.isnan(score_b)
    return [np.where(falta, np.nan, s).astype(np.float32) for s in (score_a, score_b, *outros)]


def pareado(est_a: Mapping[str, Estimate], est_b: Mapping[str, Estimate], ci_level: float,
            meta: Mapping[str, Any] | None = None) -> PairedBootstrapResult:
    """Definição 2 (estimador): diferença ``a − b`` réplica a réplica no mesmo conjunto reamostrado.

    ``Estimate.from_samples`` sobre a diferença das estimativas e das réplicas, como em
    ``e1_analysis._variant_pairset`` (e como ``paired_bootstrap`` faz por dentro).
    """
    diff = {m: Estimate.from_samples(m, est_a[m].estimate - est_b[m].estimate, est_a[m].samples - est_b[m].samples,
                                     ci_level) for m in est_a}
    return PairedBootstrapResult(a=dict(est_a), b=dict(est_b), diff=diff, meta=dict(meta or {}))


def bootstrap_cabeca_a_cabeca(score_a: np.ndarray, score_b: np.ndarray, score_r: np.ndarray, label: np.ndarray,
                              subj_a: np.ndarray, subj_b: np.ndarray, n_subjects: int, M: np.ndarray, semente: int,
                              metricas: Sequence[str], n_boot: int, ci_level: float) -> dict[str, Any]:
    """Definição 2, leituras (a) e (c) num fold e numa base (a leitura (b) é calculada uma vez por base).

    (a) ``reject``: ``paired_bootstrap`` A × B e ``bootstrap_metrics`` da ResNet50 com as mesmas multiplicidades
    (diferenças pelas réplicas); (c) pares em comum: escores mascarados, ``nan_policy = "omit"``, sem AUC.
    """
    m4 = (*metricas, AUC)
    comum_kw = dict(n_boot=n_boot, seed=semente, ci_level=ci_level, n_subjects=n_subjects, multiplicities=M)
    rej = bootstrap.paired_bootstrap(score_a, score_b, label, subj_a, subj_b, metrics=m4, nan_policy="reject",
                                     **comum_kw)
    res = bootstrap.bootstrap_metrics(score_r, label, subj_a, subj_b, metrics=m4, nan_policy="reject", **comum_kw)
    a_c, b_c, r_c = mascarar_pares_em_comum(score_a, score_b, score_r)
    com = bootstrap.paired_bootstrap(a_c, b_c, label, subj_a, subj_b, metrics=tuple(metricas), nan_policy="omit",
                                     **comum_kw)
    res_c = bootstrap.bootstrap_metrics(r_c, label, subj_a, subj_b, metrics=tuple(metricas), nan_policy="omit",
                                        **comum_kw)
    return {
        "reject": rej,
        "resnet50": res,
        "resnet50_vs_cnn": pareado(res.estimates, rej.a, ci_level),
        "resnet50_vs_openiris": pareado(res.estimates, rej.b, ci_level),
        "comum": com,
        "resnet50_comum": res_c,
        "resnet50_comum_vs_openiris": pareado(res_c.estimates, com.b, ci_level),
    }


def contagens_de_leitura(label: np.ndarray, score_b: np.ndarray) -> dict[str, dict[str, int]]:
    """Definição 2 (colunas extras): genuínos e impostores usados e sem escore em cada leitura.

    A e a ResNet50 não têm par sem escore; os pares sem escore de qualquer leitura são os de B.
    """
    gen = label == 1
    falta = np.isnan(score_b)
    total = {"genuinos_usados": int(gen.sum()), "impostores_usados": int((~gen).sum()),
             "genuinos_sem_escore": int((gen & falta).sum()), "impostores_sem_escore": int((~gen & falta).sum())}
    validos = {"genuinos_usados": int((gen & ~falta).sum()), "impostores_usados": int((~gen & ~falta).sum()),
               "genuinos_sem_escore": int((gen & falta).sum()), "impostores_sem_escore": int((~gen & falta).sum())}
    return {"reject": total, "reject_sem_nan": {**total, "genuinos_sem_escore": 0, "impostores_sem_escore": 0},
            "omit_b": validos, "pares_em_comum": validos}


def grupos_da_leitura(res: Mapping[str, Any], leitura: str) -> list[tuple[str, dict[str, Estimate], bool]]:
    """Definição 2: ``(sistema ou comparação, estimativas, é diferença)`` de uma leitura, num fold ou no agregado.

    ``res`` tem as chaves de :func:`bootstrap_cabeca_a_cabeca` (ou os agregados correspondentes) e ``omit_b``.
    """
    def g(x, grupo):
        return x.groups[grupo] if hasattr(x, "groups") else getattr(x, grupo)

    if leitura == "reject":
        return [(A, g(res["reject"], "a"), False), (B, g(res["reject"], "b"), False),
                (R, g(res["resnet50_vs_openiris"], "a"), False),
                (f"{A} − {B}", g(res["reject"], "diff"), True),
                (f"{R} − {B}", g(res["resnet50_vs_openiris"], "diff"), True)]
    if leitura == "omit_b":
        omit = res["omit_b"]
        return [(B, omit.groups["value"] if hasattr(omit, "groups") else omit.estimates, False)]
    return [(A, g(res["comum"], "a"), False), (B, g(res["comum"], "b"), False),
            (R, g(res["resnet50_comum_vs_openiris"], "a"), False),
            (f"{A} − {B}", g(res["comum"], "diff"), True),
            (f"{R} − {B}", g(res["resnet50_comum_vs_openiris"], "diff"), True)]


ORIGEM = {  # Definição 2: origem_estimativa e origem_ic por (leitura, sistema)
    "reject": ("publicado", "publicado"),
    "omit_b": ("publicado", "novo"),
    ("pares_em_comum", B): ("publicado", "novo"),   # igual a B com omit (controle 6)
    "pares_em_comum": ("novo", "novo"),
}


def linhas_cabeca(res: Mapping[str, Any], escopo: str, fold: int | None, base: str, contagens: Mapping[str, Mapping],
                  falha_b: Mapping[str, Any], delta: float) -> list[dict]:
    """Definição 2: linhas da tabela cabeça a cabeça de um fold (``escopo = fold<K>``) ou do agregado."""
    linhas = []
    for leitura in ("reject", "omit_b", "pares_em_comum"):
        for sistema, ests, eh_diff in grupos_da_leitura(res, leitura):
            if leitura == "reject":
                cont = contagens["reject"] if (eh_diff or sistema == B) else contagens["reject_sem_nan"]
            else:
                cont = contagens[leitura]
            origem = ORIGEM.get((leitura, sistema), ORIGEM[leitura])
            for metrica, est in ests.items():
                if eh_diff:
                    pos = posicao_intervalo(est.ci_low, est.ci_high, metrica, delta)
                else:
                    pos = DEGENERADO if est.ci_low == est.ci_high else NAO_SE_APLICA
                linhas.append({
                    "escopo": escopo, "fold": fold, "base": base, "sistema": sistema, "leitura": leitura,
                    "exploratoria": sistema.startswith(R), "metrica": metrica, "estimativa": est.estimate,
                    "ic_inf": est.ci_low, "ic_sup": est.ci_high, "erro_padrao": est.std_error,
                    "media_replicas": est.boot_mean, "n_replicas_validas": est.n_valid, **cont,
                    "posicao_intervalo": pos, "origem_estimativa": origem[0], "origem_ic": origem[1],
                    "falha_b_imagens": falha_b.get("rate"), "falha_b_genuinos": falha_b.get("rate_genuine_not_compared"),
                    "falha_b_impostores": falha_b.get("rate_impostor_not_compared"),
                })
    return linhas


# ============================================================================
# Definição 3: teto da AUC de B com reject
# ============================================================================

def teto_auc(g: float, i: float) -> float:
    """Definição 3: AUC_max = (1 − g) + g·i/2 (comparador perfeito nos pares válidos, política ``reject``)."""
    return (1.0 - float(g)) + float(g) * float(i) / 2.0


# ============================================================================
# Definição 4: limiares transferidos e recalibrados
# ============================================================================

def limiares_thousand(genuinos: np.ndarray, impostores: np.ndarray, alvos: Sequence[float]) -> list[dict]:
    """Definição 4 (a) e (b): limiar de EER e de FMR alvo do teste do Thousand (convenção das métricas)."""
    det = biometric.eer_details(genuinos, impostores, "reject")
    saida = [{"origem": "a", "alvo": "eer", "limiar": det["threshold"], "fmr_origem": det["fmr_at_threshold"],
              "convencao": "métricas (escore observado)"}]
    for alvo in alvos:
        r = biometric.threshold_at_fmr(genuinos, impostores, float(alvo), "reject")
        saida.append({"origem": "b", "alvo": f"fmr={float(alvo):g}", "limiar": r["threshold"], "fmr_origem": r["fmr"],
                      "convencao": "métricas (escore observado)"})
    return saida


def limiares_validacao(model_meta: Mapping[str, Any] | None, chaves: Sequence[str]) -> list[dict]:
    """Definição 4 (c): limiares de validação de ``model_meta.json`` (só A e ResNet50; B fica n/d)."""
    saida = []
    for chave in chaves:
        alvo = "eer" if chave == "eer" else f"fmr={chave.split('_', 1)[1]}"
        conv = "métricas (escore observado)" if chave == "eer" else "treino (extremo inferior)"
        if model_meta is None:
            saida.append({"origem": "c", "alvo": alvo, "limiar": None, "fmr_origem": None, "convencao": conv,
                          "motivo": "B não tem limiar de validação gravado"})
        else:
            saida.append({"origem": "c", "alvo": alvo, "limiar": float(model_meta["thresholds"][chave]),
                          "fmr_origem": float(model_meta["threshold_details"][chave]["fmr"]), "convencao": conv})
    return saida


def limiares_recalibrados(genuinos: np.ndarray, impostores: np.ndarray, alvos: Sequence[float]) -> list[dict]:
    """Definição 4 (d): EER do sensor e ``threshold_at_fmr`` no próprio sensor (a origem é o sensor)."""
    det = biometric.eer_details(genuinos, impostores, "reject")
    saida = [{"origem": "d", "alvo": "eer", "limiar": det["threshold"], "fmr_origem": det["fmr_at_threshold"],
              "valor_recalibrado": det["eer"], "convencao": "métricas (escore observado)"}]
    for alvo in alvos:
        r = biometric.threshold_at_fmr(genuinos, impostores, float(alvo), "reject")
        saida.append({"origem": "d", "alvo": f"fmr={float(alvo):g}", "limiar": r["threshold"], "fmr_origem": r["fmr"],
                      "valor_recalibrado": r["fnmr"], "convencao": "métricas (escore observado)"})
    return saida


def razao_rho(fmr_sensor: Any, fmr_origem: Any) -> float:
    """Definição 4: ρ = FMR no sensor / FMR na origem (NaN, gravado vazio, se a FMR na origem for 0 ou n/d)."""
    if not (_finito(fmr_sensor) and _finito(fmr_origem)) or float(fmr_origem) == 0.0:
        return float("nan")
    return float(fmr_sensor) / float(fmr_origem)


def faixa_rho(rho: float, cortes: Sequence[float]) -> str | None:
    """Leitura prevista do item 4: faixa de ρ (ρ < 0,5; 0,5 ≤ ρ ≤ 2; 2 < ρ ≤ 10; ρ > 10); ``None`` se n/d."""
    c1, c2, c3 = (float(c) for c in cortes)
    if not _finito(rho):
        return None
    if rho < c1:
        return "abaixo"
    if rho <= c2:
        return "ordem"
    if rho <= c3:
        return "ate_dez"
    return "mais_de_dez"


FRASE_FAIXA = {
    "abaixo": "a FMR no sensor fica abaixo da metade da obtida na origem",
    "ordem": "a FMR no sensor fica na ordem da obtida na origem",
    "ate_dez": "a FMR no sensor excede a da origem em até dez vezes",
    "mais_de_dez": "a FMR no sensor excede a da origem em mais de dez vezes: o limiar não se transfere sem recalibração",
}


def resumo_limiares(linhas: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Definição 4: mínimo, máximo e média entre folds da FMR e da FNMR no sensor e de ρ."""
    grupos: dict[tuple, list[Mapping]] = {}
    for l in linhas:
        grupos.setdefault((l["base"], l["sistema"], l["origem"], l["alvo"]), []).append(l)
    saida = []
    for (base, sistema, origem, alvo), ls in grupos.items():
        linha: dict[str, Any] = {"escopo": "resumo", "base": base, "sistema": sistema, "origem": origem,
                                 "descricao_origem": ORIGENS_LIMIAR[origem], "convencao": ls[0]["convencao"],
                                 "alvo": alvo, "n_folds": len(ls)}
        for campo in ("fmr_sensor", "fnmr_sensor", "rho", "valor_recalibrado"):
            v = np.array([np.nan if l.get(campo) is None else float(l[campo]) for l in ls])
            ok = np.isfinite(v)
            linha[f"{campo}_min"] = float(v[ok].min()) if ok.any() else None
            linha[f"{campo}_max"] = float(v[ok].max()) if ok.any() else None
            linha[f"{campo}_media"] = float(v[ok].mean()) if ok.any() else None
            linha[f"{campo}_n_nd"] = int((~ok).sum())
        saida.append(linha)
    return saida


def frase_limiar(base: str, sistema: str, origem: str, alvo: str, linhas: Sequence[Mapping[str, Any]],
                 y_recalibrado: float, cortes: Sequence[float]) -> str:
    """Leitura prevista do item 4, por (base, sistema, origem, alvo), com a correspondência do item 4."""
    rhos = [l["rho"] for l in linhas]
    if any(not _finito(r) for r in rhos):
        faixa = "a FMR na origem é 0; razão não definida"
    else:
        faixas = {faixa_rho(r, cortes) for r in rhos}
        if len(faixas) == 1:
            faixa = FRASE_FAIXA[faixas.pop()]
        else:
            faixa = (f"a razão entre a FMR no sensor e a da origem varia entre folds de {fmt_razao(min(rhos))} a "
                     f"{fmt_razao(max(rhos))}")
    fnmr = [float(l["fnmr_sensor"]) for l in linhas]
    return (f"{NOME_BASE[base]}, {NOME_SISTEMA[sistema]}, {ORIGENS_LIMIAR[origem]} ({alvo}): {faixa}; a FNMR no "
            f"mesmo limiar vai de {fmt_taxa(min(fnmr))} a {fmt_taxa(max(fnmr))}%, contra {fmt_taxa(y_recalibrado)}% "
            "com limiar recalibrado no sensor.")


# ============================================================================
# Definição 5: centragem e branqueamento não transdutivos
# ============================================================================

def particao(S: int, indice_base: int, sorteio: int) -> tuple[np.ndarray, np.ndarray]:
    """Definição 5: π = ``comum.gerador(14, 1, índice_da_base, r).permutation(S)``; H1 = π[0 : ⌊S/2⌋], H2 = o resto."""
    pi = comum.gerador(BLOCO, 1, int(indice_base), int(sorteio)).permutation(int(S))
    h = int(S) // 2
    return np.sort(pi[:h]), np.sort(pi[h:])


def mascara_avaliada(label: np.ndarray, subj_a: np.ndarray, subj_b: np.ndarray, na_metade: np.ndarray) -> np.ndarray:
    """Definição 5: genuínos do indivíduo da metade de avaliação e impostores com os dois indivíduos nela."""
    gen = label == 1
    return (gen & na_metade[subj_a]) | (~gen & na_metade[subj_a] & na_metade[subj_b])


def reindexar(subj_a: np.ndarray, subj_b: np.ndarray, na_metade: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Definição 5 (incerteza): índices da metade avaliada, de 0 a n_v − 1, em ordem crescente do índice original."""
    novo = np.cumsum(na_metade) - 1
    return novo[subj_a].astype(np.int32), novo[subj_b].astype(np.int32), int(na_metade.sum())


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produto de matrizes sem os avisos espúrios do BLAS do macOS (como ``bootstrap._matmul``), com resultado finito."""
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("produto de matrizes com resultado não finito")
    return out


def transformar(x: np.ndarray, mu: np.ndarray, W: np.ndarray | None = None) -> np.ndarray:
    """Definição 5: x′ = (x − μ)/‖x − μ‖ (T1, T3) ou x′ = W(x − μ)/‖W(x − μ)‖ (T2), em float64, por linha."""
    y = np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)
    if W is not None:
        y = _matmul(y, np.asarray(W, dtype=np.float64).T)
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def parametros_branqueamento(x_est: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    """Definição 5 (T2): μ, Σ (n − 1), ``eigh``, λ⁺ = max(λ, 0), W = V diag((λ⁺ + ε·média(λ⁺))^(−1/2)) Vᵀ."""
    x_est = np.asarray(x_est, dtype=np.float64)
    mu = x_est.mean(axis=0)
    sigma = np.cov(x_est, rowvar=False, ddof=1)
    lam, V = np.linalg.eigh(sigma)
    lp = np.maximum(lam, 0.0)
    d = (lp + float(epsilon) * lp.mean()) ** -0.5
    return mu, _matmul(V * d, V.T)


def produtos_internos(Y: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray, bloco: int = 65_536) -> np.ndarray:
    """Definição 5: escore transformado = produto interno de x′ em float64, arredondado para float32."""
    out = np.empty(len(idx_a), dtype=np.float64)
    for s in range(0, len(idx_a), bloco):
        e = min(s + bloco, len(idx_a))
        out[s:e] = np.einsum("ij,ij->i", Y[idx_a[s:e]], Y[idx_b[s:e]])
    return out.astype(np.float32)


def metricas_de_curva(score: np.ndarray, label: np.ndarray, metricas: Sequence[str], cosseno: bool) -> dict[str, Any]:
    """Definição 5 (grandezas): EER e FNMR em FMR alvo (``reject``), impostores aceitos no limiar de 0,1% e cosseno médio.

    O cosseno médio dos impostores é a média simples dos escores impostores avaliados (só nas transformações).
    """
    gen, imp = biometric.split_scores(np.asarray(score), np.asarray(label))
    alvos = [float(m.split("=", 1)[1]) for m in metricas if m.startswith("fnmr@fmr=")]
    s = biometric.summarize_scores(gen, imp, tuple(alvos), "reject")
    out: dict[str, Any] = {"eer": float(s["eer"])}
    imp_f = np.asarray(imp, dtype=np.float64)
    imp_f = imp_f[np.isfinite(imp_f)]
    for alvo, ponto in zip(alvos, s["fnmr_at_fmr"]):
        out[bootstrap.fnmr_at_fmr_name(alvo)] = float(ponto["fnmr"])
        out[f"aceitos_fmr={alvo:g}"] = int(np.count_nonzero(imp_f >= ponto["threshold"]))
    out["genuinos"] = int(gen.size)
    out["impostores"] = int(imp.size)
    out["cos_medio_impostores"] = float(imp_f.mean()) if cosseno else None
    return out


def indices_de_sujeito(image_ids: Sequence[str], subjects: np.ndarray) -> np.ndarray:
    """Índice em ``subjects`` (ordenado) do indivíduo de cada imagem (``comum.sujeito_e_olho``)."""
    suj = comum.sujeito_e_olho(image_ids)[0]
    subjects = np.asarray(subjects).astype(str)
    pos = np.searchsorted(subjects, suj)
    pos_ok = np.clip(pos, 0, subjects.size - 1)
    if np.any(subjects[pos_ok] != suj):
        raise comum.ErroComplementar("há imagens de indivíduos fora da lista de indivíduos do conjunto de pares")
    return pos_ok


def resumo_centragem(valores: Mapping[tuple[int, int, int], float]) -> dict[str, Any]:
    """Definição 5 (resumo): por (r, j), média dos folds; depois média, mínimo e máximo entre as combinações.

    ``valores[(fold, r, j)]``; devolve também, por fold, a média, o mínimo e o máximo das combinações.
    """
    folds = sorted({k[0] for k in valores})
    combos = sorted({(k[1], k[2]) for k in valores})
    por_combo = np.array([np.mean([valores[(f, r, j)] for f in folds]) for r, j in combos], dtype=np.float64)
    out = {"combos": por_combo, "media": float(por_combo.mean()), "min": float(por_combo.min()),
           "max": float(por_combo.max()), "n_combinacoes": len(combos), "por_fold": {}}
    for f in folds:
        v = np.array([valores[(f, r, j)] for r, j in combos], dtype=np.float64)
        out["por_fold"][f] = {"media": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    return out


def classe_centragem(d_combos: np.ndarray, i0: tuple[float, float], i1: tuple[float, float]) -> str:
    """Leitura prevista do item 5: casos (a) a (e) de Tk − T0 no EER."""
    d = np.asarray(d_combos, dtype=np.float64)

    def abaixo(i):
        return i[1] < 0

    def acima(i):
        return i[0] > 0

    def contem0(i):
        return i[0] <= 0 <= i[1]

    if np.all(d < 0):
        if abaixo(i0) and abaixo(i1):
            return "a"
        if contem0(i0) or contem0(i1):
            return "b"
    if np.all(d > 0):
        if acima(i0) and acima(i1):
            return "c"
        if contem0(i0) or contem0(i1):
            return "d"
    return "e"


def frase_centragem(classe: str, tk: str, modelo: str, d: Mapping[str, Any], y: Mapping[str, Any],
                    ib0: tuple[float, float], ib1: tuple[float, float], n_comb: int) -> str:
    """Leitura prevista do item 5 (no EER), seguida da frase da diferença para B e do rótulo de diagnóstico."""
    nome = NOME_SISTEMA[modelo]
    if classe == "a":
        # [mín] e [máx] da redução: os extremos de |Tk − T0| entre as combinações (a mesma grandeza de |D|).
        abs_c = np.abs(d["combos"])
        txt = (f"a transformação {tk} reduz o EER de {nome} em {fmt_pp(abs(d['media']))} p.p. (de "
               f"{fmt_pp(abs_c.min())} a {fmt_pp(abs_c.max())} entre as {n_comb} combinações de sorteio e direção)")
    elif classe == "b":
        txt = (f"{tk} − T0 é negativo nas {n_comb} combinações ({fmt_pp(d['media'])} p.p.), mas o intervalo do "
               "sorteio 0 contém 0 em ao menos uma direção")
    elif classe == "c":
        txt = f"a transformação {tk} aumenta o EER de {nome} em {fmt_pp(d['media'])} p.p."
    elif classe == "d":
        txt = (f"{tk} − T0 é positivo nas {n_comb} combinações ({fmt_pp(d['media'])} p.p.), mas o intervalo do "
               "sorteio 0 contém 0 em ao menos uma direção")
    else:
        txt = f"o efeito de {tk} não tem sinal estável entre sorteios e direções"
    txt = txt[0].upper() + txt[1:].rstrip(".")
    return (f"{txt}. Depois da transformação, a diferença para B nos mesmos pares é "
            f"{fmt_pp(y['media'])} p.p. em média (de {fmt_pp(y['min'])} a {fmt_pp(y['max'])} entre as {n_comb} "
            f"combinações); no sorteio 0, {fmt_ic(*ib0)} na direção 0 e {fmt_ic(*ib1)} na direção 1. Diagnóstico; "
            "adaptação não supervisionada, cenário diferente do 'sem re-treino'.")


# ============================================================================
# Definições 6 a 10: variância entre modelos
# ============================================================================

def dispersao(theta: Sequence[float], ep: Sequence[float]) -> dict[str, Any]:
    """Definições 6 e 7: DP amostral (``stats.summarize``, n − 1), amplitude, EP médio (mín., máx.) e razão DP/EP."""
    theta = np.asarray(theta, dtype=np.float64)
    ep = np.asarray(ep, dtype=np.float64)
    s = mstats.summarize(theta)
    ep_medio = float(ep.mean())
    razao = s["std"] / ep_medio if ep_medio > 0 else float("nan")
    return {"theta": [float(x) for x in theta], "ep": [float(x) for x in ep], "dp": s["std"],
            "amplitude": float(theta.max() - theta.min()), "min": float(theta.min()), "max": float(theta.max()),
            "ep_medio": ep_medio, "ep_min": float(ep.min()), "ep_max": float(ep.max()), "razao": razao,
            "motivo": "" if ep_medio > 0 else "EP médio 0: razão não definida"}


def homogeneidade(theta: Sequence[float], ep: Sequence[float], gl: int = 4) -> dict[str, Any]:
    """Definição 8: Q de Cochran com pesos 1/EP², valor-p descritivo, τ̂² (DerSimonian e Laird) e I².

    w_K = 1/EP_K²; θ̄_w = Σ w θ / Σ w; Q = Σ w (θ − θ̄_w)²; p = ``chi2.sf(Q, gl)``; C = Σ w − Σ w²/Σ w;
    τ̂² = max(0, (Q − gl)/C); I² = max(0, (Q − gl)/Q) (0 se Q = 0). Com algum EP_K nulo ou não finito, n/d.
    """
    from scipy import stats as sst

    theta = np.asarray(theta, dtype=np.float64)
    ep = np.asarray(ep, dtype=np.float64)
    nan = float("nan")
    if not np.all(np.isfinite(ep)) or np.any(ep == 0) or not np.all(np.isfinite(theta)):
        return {"theta_w": nan, "Q": nan, "gl": gl, "p": nan, "tau2": nan, "tau": nan, "I2": nan,
                "motivo": "algum EP_K é 0 ou não finito"}
    w = 1.0 / ep ** 2
    tw = float(np.sum(w * theta) / np.sum(w))
    Q = float(np.sum(w * (theta - tw) ** 2))
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - gl) / C)
    I2 = 0.0 if Q == 0 else max(0.0, (Q - gl) / Q)
    return {"theta_w": tw, "Q": Q, "gl": gl, "p": float(sst.chi2.sf(Q, gl)), "tau2": tau2,
            "tau": math.sqrt(tau2), "I2": I2, "motivo": ""}


def fold_como_unidade(d: Sequence[float], quantil: float = 0.975, gl: int = 4) -> dict[str, Any]:
    """Definição 9: d̄ = ``numpy.mean``; s (n − 1); EP_u = s/√n; intervalo d̄ ± t·EP_u, t = ``t.ppf(0,975, 4)``."""
    from scipy import stats as sst

    d = np.asarray(d, dtype=np.float64)
    dbar = float(np.mean(d))
    s = float(np.std(d, ddof=1))
    ep = s / math.sqrt(d.size)
    t = float(sst.t.ppf(quantil, gl))
    return {"d": [float(x) for x in d], "d_media": dbar, "s": s, "ep_u": ep, "t": t,
            "ic_inf": dbar - t * ep, "ic_sup": dbar + t * ep}


def regua(delta: float, escala: float) -> dict[str, Any]:
    """Definição 10: |Δ|/escala e a marca "menor que a escala" se |Δ| < escala ("não menor que a escala" se não)."""
    if not (_finito(delta) and _finito(escala)) or float(escala) <= 0:
        return {"razao": float("nan"), "marca": ND, "motivo": "escala n/d ou nula"}
    return {"razao": abs(float(delta)) / float(escala),
            "marca": "menor que a escala" if abs(float(delta)) < float(escala) else "não menor que a escala",
            "motivo": ""}


# ============================================================================
# Definições 11 a 14: seleção e diagnóstico do treino
# ============================================================================

def escores_validacao(embeddings: np.ndarray, image_ids: Sequence[str], pares) -> np.ndarray:
    """Definição 11: ``scoring.cosine_pair_scores`` sobre o ``embeddings_thousand.npz`` do modelo."""
    from irisauth.models.scoring import cosine_pair_scores

    return cosine_pair_scores(embeddings, image_ids, pares)


def tabela_validacao_teste(val: Mapping[int, Estimate], teste: Mapping[int, Mapping[str, float]]) -> dict[str, Any]:
    """Definição 11: diferença teste − validação por fold, número de folds com teste acima e média das diferenças."""
    folds = sorted(val)
    dif = {k: float(teste[k]["estimate"]) - float(val[k].estimate) for k in folds}
    return {"diferencas": dif, "n_acima": int(sum(1 for v in dif.values() if v > 0)), "n_folds": len(folds),
            "media": float(np.mean(list(dif.values())))}


def ruido_de_epoca(historico: Sequence[Mapping[str, str]], taxa: float, best_epoch: int, n: int = 10
                   ) -> dict[str, Any]:
    """Definição 12: as ``n`` maiores épocas com ``learning_rate`` exatamente igual a ``train.learning_rate``."""
    sel = sorted((int(h["epoch"]), float(h["val_eer"])) for h in historico if float(h["learning_rate"]) == float(taxa))
    janela = sel[-int(n):]
    if not janela:
        raise comum.ErroComplementar(f"nenhuma época com learning_rate == {taxa} em history.csv")
    v = np.array([x[1] for x in janela])
    escolhida = next((float(h["val_eer"]) for h in historico if int(h["epoch"]) == int(best_epoch)), float("nan"))
    epocas = [x[0] for x in janela]
    return {"n_epocas": len(janela), "primeira": epocas[0], "ultima": epocas[-1], "min": float(v.min()),
            "max": float(v.max()), "amplitude": float(v.max() - v.min()), "best_epoch": int(best_epoch),
            "val_eer_escolhida": escolhida, "escolhida_na_janela": int(best_epoch) in epocas, "taxa": float(taxa)}


def diagnostico_treino(meta: Mapping[str, Any], historico: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Definição 13: campos de ``model_meta.json`` e a linha de ``history.csv`` da época escolhida."""
    best = int(meta["best_epoch"])
    linha = next((h for h in historico if int(h["epoch"]) == best), None)
    if linha is None:
        raise comum.ErroComplementar(f"history.csv sem a época escolhida {best}")
    reducoes = meta.get("lr_reductions") or []
    return {
        "epochs_run": meta["epochs_run"], "epochs_max": meta["epochs_max"], "stop_reason": meta["stop_reason"],
        "best_epoch": best, "first_full_margin_epoch": meta.get("first_full_margin_epoch"),
        "margin_at_best_epoch": meta.get("margin_at_best_epoch"),
        "selected_during_warmup": meta.get("selected_during_warmup"),
        "lr_reductions_epocas": "; ".join(str(r["after_epoch"]) for r in reducoes),
        "lr_reductions_taxas": "; ".join(repr(float(r["learning_rate"])) for r in reducoes),
        "final_learning_rate": meta.get("final_learning_rate"), "num_classes": meta.get("num_classes"),
        "training_phases": "; ".join(f"{f['phase']}: épocas {f['first_epoch']}-{f.get('last_epoch') or 'fim'}, "
                                     f"taxa {f['learning_rate']}" for f in (meta.get("training_phases") or [])),
        "lr_na_escolhida": float(linha["learning_rate"]), "loss_no_margin": float(linha["loss_no_margin"]),
        "train_acc_no_margin": float(linha["train_acc_no_margin"]), "loss": float(linha["loss"]),
        "train_acc": float(linha["train_acc"]), "val_eer_history": float(linha["val_eer"]),
        "is_best": int(float(linha["is_best"])),
    }


def margem_por_prototipos(X: np.ndarray, classes: Sequence[str], margem: float, bloco: int = 2048) -> dict[str, Any]:
    """Definição 14: satisfação da margem em modo de inferência com protótipos de classe.

    x renormalizado em float64; protótipo próprio sem a imagem p = (S_c − x)/(n_c − 1), normalizado; protótipos
    alheios S_c′/‖S_c′‖; θ = arccos(clip(·, −1, 1)); f_0 = P(θ_próprio < θ_alheio); f_m = P(θ_próprio + m < θ_alheio)
    (desigualdade estrita).
    """
    X = np.asarray(X, dtype=np.float64)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    uniq, inv, contagem = np.unique(np.asarray(classes).astype(str), return_inverse=True, return_counts=True)
    if contagem.min() < 2:
        raise comum.ErroComplementar("classe com menos de duas imagens: protótipo sem a imagem indefinido")
    Sc = np.zeros((uniq.size, X.shape[1]))
    np.add.at(Sc, inv, X)
    propria = Sc[inv] - X
    propria /= (contagem[inv] - 1)[:, None]
    propria /= np.linalg.norm(propria, axis=1, keepdims=True)
    cos_proprio = np.einsum("ij,ij->i", X, propria)
    P = Sc / np.linalg.norm(Sc, axis=1, keepdims=True)
    cos_alheio = np.empty(X.shape[0])
    for s in range(0, X.shape[0], bloco):
        e = min(s + bloco, X.shape[0])
        G = _matmul(X[s:e], P.T)
        G[np.arange(e - s), inv[s:e]] = -np.inf
        cos_alheio[s:e] = G.max(axis=1)
    th_p = np.arccos(np.clip(cos_proprio, -1.0, 1.0))
    th_a = np.arccos(np.clip(cos_alheio, -1.0, 1.0))
    return {"n_imagens": int(X.shape[0]), "n_classes": int(uniq.size), "n_por_classe_min": int(contagem.min()),
            "n_por_classe_max": int(contagem.max()),
            "theta_proprio_mediana": float(np.quantile(th_p, 0.5)), "theta_proprio_p90": float(np.quantile(th_p, 0.9)),
            "theta_alheio_mediana": float(np.quantile(th_a, 0.5)),
            "f_0": float(np.mean(th_p < th_a)), "f_m": float(np.mean(th_p + float(margem) < th_a)),
            "margem": float(margem)}


# ============================================================================
# Definições 15 a 19: latência
# ============================================================================

def mediana(v: np.ndarray) -> float:
    """``numpy.percentile(v, 50)`` (interpolação linear, como ``describe_latency``) dos valores finitos."""
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 50)) if v.size else float("nan")


def razao_latencia(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Definição 15: R = mediana(B)/mediana(A) e mediana das razões B_k/A_k (só onde os dois são finitos)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    ma, mb = mediana(a), mediana(b)
    razoes = b[both] / a[both]
    return {"n": int(a.size), "n_nao_finitos_a": int((~fa).sum()), "n_nao_finitos_b": int((~fb).sum()),
            "mediana_a": ma, "mediana_b": mb, "razao_medianas": mb / ma if ma > 0 else float("nan"),
            "mediana_razoes": float(np.percentile(razoes, 50)) if razoes.size else float("nan"),
            "n_razoes": int(razoes.size)}


def media_geometrica(R: Sequence[float], quantil: float = 0.975, gl: int = 4) -> dict[str, Any]:
    """Definição 16: G = exp(média de ln R_K); intervalo exp(média ± t·s_ln/√n), t = ``t.ppf(0,975, 4)``."""
    from scipy import stats as sst

    ln = np.log(np.asarray(R, dtype=np.float64))
    m = float(ln.mean())
    s = float(ln.std(ddof=1))
    t = float(sst.t.ppf(quantil, gl))
    h = t * s / math.sqrt(ln.size)
    return {"G": math.exp(m), "ic_inf": math.exp(m - h), "ic_sup": math.exp(m + h), "s_ln": s, "t": t,
            "R": [float(x) for x in R]}


def autocorrelacao_1(x: np.ndarray) -> float:
    """Definição 17: r₁ = Σ_{k≥1}(x_k − x̄)(x_{k−1} − x̄) / Σ_k (x_k − x̄)²."""
    x = np.asarray(x, dtype=np.float64)
    d = x - x.mean()
    return float(np.sum(d[1:] * d[:-1]) / np.sum(d * d))


def ordem_de_medicao(k: np.ndarray, x: np.ndarray, quartos: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Definição 17: r₁, Spearman entre k e x_k (postos médios) e medianas do primeiro e do último quarto."""
    from scipy import stats as sst

    k = np.asarray(k)
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise comum.ErroComplementar("definição 17: tempo total não finito na ordem de medição")
    (a0, a1), (b0, b1) = quartos
    return {"n": int(x.size), "r1": autocorrelacao_1(x), "spearman": float(sst.spearmanr(k, x).statistic),
            "mediana_primeiro_quarto": mediana(x[(k >= a0) & (k <= a1)]),
            "mediana_ultimo_quarto": mediana(x[(k >= b0) & (k <= b1)])}


def caminhos_b(probe_ok: np.ndarray, enrolled_ok: np.ndarray) -> dict[str, np.ndarray]:
    """Definição 18: caminhos de B — completo, sonda sem template, cadastro sem template."""
    po = np.asarray(probe_ok, dtype=bool)
    eo = np.asarray(enrolled_ok, dtype=bool)
    return {"completo": po & eo, "sonda_sem_template": ~po, "cadastro_sem_template": po & ~eo}


def por_etapa(etapas: Mapping[str, np.ndarray], total: np.ndarray) -> list[dict]:
    """Definição 18: n, mediana, percentil 95 e fração do total (soma da etapa / soma do total onde os dois são finitos)."""
    total = np.asarray(total, dtype=np.float64)
    saida = []
    for nome, v in etapas.items():
        v = np.asarray(v, dtype=np.float64)
        f = v[np.isfinite(v)]
        both = np.isfinite(v) & np.isfinite(total)
        fora = nome == "read_ms"
        frac = float(v[both].sum() / total[both].sum()) if (both.any() and not fora and total[both].sum() > 0) \
            else float("nan")
        saida.append({"etapa": nome, "n": int(f.size), "mediana": float(np.percentile(f, 50)) if f.size else None,
                      "p95": float(np.percentile(f, 95)) if f.size else None, "fracao_do_total": frac,
                      "motivo": "fora do total" if fora else ("sem valores finitos" if not f.size else "")})
    return saida


def para_utc(texto: str) -> datetime:
    """Definição 18: carimbo de tempo do ``meta`` convertido para UTC (``...-0300`` ou ``...Z``)."""
    t = str(texto).strip()
    if t.endswith("Z"):
        t = t[:-1] + "+0000"
    return datetime.strptime(t, "%Y-%m-%dT%H:%M:%S%z").astimezone(timezone.utc)


def nota_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Definição 19: d = A − B (finitos); contagens de sinal e r_máx = ``wilcoxon_paired(−|d|, 0)["effect_size_r"]``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    r_max = mstats.wilcoxon_paired(-np.abs(d), np.zeros_like(d))["effect_size_r"]
    return {"n": int(d.size), "n_a_mais_rapido": int((d < 0).sum()), "n_empate": int((d == 0).sum()),
            "n_b_mais_rapido": int((d > 0).sum()), "r_max": float(r_max)}


# ============================================================================
# Leitura dos arquivos gravados
# ============================================================================

def _ler(ex: comum.Execucao, path: Path) -> list[dict[str, str]]:
    return comum.linhas_csv(ex.entrada(path))


def _indice(linhas: Sequence[Mapping[str, str]], chaves: Sequence[str]) -> dict[tuple, Mapping[str, str]]:
    out: dict[tuple, Mapping[str, str]] = {}
    for l in linhas:
        k = tuple(l[c] for c in chaves)
        if k in out:
            raise comum.ErroComplementar(f"linha repetida nas tabelas gravadas: {k}")
        out[k] = l
    return out


def ler_publicados(ex: comum.Execucao) -> dict[str, Any]:
    """Entradas do bloco: as tabelas gravadas do E1 (registradas com SHA-256 na procedência)."""
    d = Path(ex.cfg.paths.results) / "e1" / "csv"
    pub: dict[str, Any] = {"dir": d}
    pub["bootstrap"] = _indice(_ler(ex, d / "bootstrap.csv"), ("scope", "dataset", "analysis", "group", "metric"))
    pub["variantes_bootstrap"] = _indice(_ler(ex, d / "exploratorio_variantes_bootstrap.csv"),
                                         ("variant", "scope", "dataset", "comparison", "group", "metric"))
    pub["metricas"] = _indice(_ler(ex, d / "metricas_por_fold.csv"), ("fold", "dataset", "system", "nan_policy",
                                                                       "metric"))
    pub["variantes_metricas"] = _indice(_ler(ex, d / "exploratorio_variantes_metricas.csv"),
                                        ("variant", "fold", "dataset", "nan_policy", "metric"))
    pub["estabilidade"] = _indice(_ler(ex, d / "estabilidade.csv"), ("dataset", "system", "nan_policy", "metric"))
    pub["variantes_treino"] = _indice(_ler(ex, d / "exploratorio_variantes_treino.csv"), ("variant", "fold"))
    pub["treino"] = _indice(_ler(ex, d / "treino_por_fold.csv"), ("fold",))
    pub["ablacoes"] = _indice(_ler(ex, d / "exploratorio_ablacoes.csv"),
                              ("ablation", "fold", "set", "system", "nan_policy", "metric"))
    pub["falhas"] = _indice(_ler(ex, d / "falhas_extracao.csv"), ("fold", "dataset", "system"))
    pub["latencia"] = _ler(ex, d / "latencia_por_verificacao.csv")
    pub["latencia_resumo"] = _indice(_ler(ex, d / "latencia_resumo.csv"), ("scope", "system", "subset"))
    pub["wilcoxon"] = _ler(ex, d / "wilcoxon_latencia.csv")
    pub["e1_summary"] = ex.json_entrada(Path(ex.cfg.paths.results) / "e1" / "e1_summary.json")
    return pub


def _num(linha: Mapping[str, str] | None, campo: str) -> float | None:
    """Campo numérico de uma linha publicada; ``None`` se a linha não existe (o controle então falha)."""
    if linha is None:
        return None
    return comum.numero(linha.get(campo))


def _boot(pub, escopo, base, analise, grupo, metrica):
    return pub["bootstrap"].get((escopo, base, analise, grupo, metrica))


def _vboot(pub, variante, escopo, base, comparacao, grupo, metrica):
    return pub["variantes_bootstrap"].get((variante, escopo, base, comparacao, grupo, metrica))


def conferir_estimativa(ex: comum.Execucao, nome: str, est: Estimate, linha: Mapping[str, str] | None,
                        fonte: str) -> None:
    """Controles 4 e 5: ``estimate``, ``ci_low``, ``ci_high``, ``std_error``, ``boot_mean`` e ``n_valid``."""
    for campo in CAMPOS_BOOT:
        ex.controle(f"{nome} {campo}", float(getattr(est, campo)), _num(linha, campo), fonte=fonte)


def _dir_modelo(cfg, modelo: str, fold: int) -> Path:
    if modelo == A:
        return layout.e1_primary_dir(cfg, fold)
    return Path(cfg.paths.artifacts) / "e1_variantes" / modelo / layout.rep_tag(layout.check_fold(cfg, fold))


def _variante(modelo: str) -> str | None:
    return None if modelo == A else modelo


# ============================================================================
# Execução
# ============================================================================

class Contexto:
    """Parâmetros e estado de uma execução (sem estado global)."""

    def __init__(self, ex: comum.Execucao, p: Mapping[str, Any], folds: Sequence[int], n_sorteios: int):
        self.ex = ex
        self.p = p
        self.folds = list(folds)
        self.todos = [int(k) for k in p["folds"]]
        self.completo = sorted(self.folds) == sorted(self.todos)
        self.n_sorteios = int(n_sorteios)
        inc = p["incerteza"]
        self.n_boot = int(inc["n_boot"])
        self.ci = float(inc["ci_level"])
        self.metricas = tuple(p["metricas"])
        self.delta = float(p["delta_pp"]) / 100.0
        self.nao_conferidos: list[str] = []
        self.fontes = {k: f"results/{Path(ex.cfg.paths.results).name}/e1/csv/{k}" for k in (
            "bootstrap.csv", "exploratorio_variantes_bootstrap.csv", "metricas_por_fold.csv",
            "exploratorio_variantes_metricas.csv", "estabilidade.csv", "exploratorio_variantes_treino.csv",
            "treino_por_fold.csv", "exploratorio_ablacoes.csv", "falhas_extracao.csv",
            "latencia_por_verificacao.csv", "latencia_resumo.csv", "wilcoxon_latencia.csv")}


def controles_sementes(ctx: Contexto, pub) -> dict[str, Any]:
    """Controle 1: sementes do E1 (``fold_bootstrap_seeds`` e ``repetition_seeds``) iguais às publicadas."""
    ex, p = ctx.ex, ctx.p
    inc = p["incerteza"]
    pubs = inc["sementes_publicadas"]
    folds = bootstrap.fold_bootstrap_seeds(int(inc["semente_e1"]), len(ctx.todos))
    rep = bootstrap.repetition_seeds(int(inc["semente_e1"]), int(inc["n_sementes_e1"]))
    idx = inc["indice_semente_conjunta_base_zero"]
    fonte = ctx.fontes["bootstrap.csv"]
    for k, s in enumerate(folds):
        ex.controle(f"C1 fold_bootstrap_seeds[{k}]", s, int(pubs["folds"][k]), fonte="complementar.yaml")
        ex.controle(f"C1 bootstrap_seed fold{k} thousand independent", s,
                    _num(_boot(pub, f"fold{k}", "thousand", "independent", "a", "eer"), "bootstrap_seed"), fonte=fonte)
    for base, chave in (("thousand", "thousand_conjunta"), ("interval", "interval"), ("lamp", "lamp")):
        s = rep[int(idx[base])]
        ex.controle(f"C1 repetition_seeds[{idx[base]}] {base}", s, int(pubs[chave]), fonte="complementar.yaml")
        for k in ctx.todos:
            ex.controle(f"C1 bootstrap_seed fold{k} {base} joint", s,
                        _num(_boot(pub, f"fold{k}", base, "joint", "a", "eer"), "bootstrap_seed"), fonte=fonte)
    return {"folds": folds, "conjuntas": {b: rep[int(idx[b])] for b in ("thousand", "interval", "lamp")}}


# ---------------------------------------------------------------------------- itens 3, 6 a 10 (só tabelas)

def calcular_teto(ctx: Contexto, pub) -> dict[str, Any]:
    """Definição 3 e controles 6 (g e i iguais nos folds) e 7 (teto da AUC)."""
    ex = ctx.ex
    linhas = []
    fonte = ctx.fontes["metricas_por_fold.csv"]
    tol = float(ctx.p["controles"]["tolerancia_teto_auc"])
    for base in BASES:
        gs, is_ = [], []
        for k in ctx.todos:
            l = pub["metricas"].get((str(k), base, B, "reject", "eer"))
            gs.append((int(l["n_genuine_not_compared"]), int(l["n_genuine"])))
            is_.append((int(l["n_impostor_not_compared"]), int(l["n_impostor"])))
        ex.controle(f"C6 g de B igual nos cinco folds ({base})", len(set(gs)) == 1, True, fonte=fonte)
        ex.controle(f"C6 i de B igual nos cinco folds ({base})", len(set(is_)) == 1, True, fonte=fonte)
        g = gs[0][0] / gs[0][1]
        i = is_[0][0] / is_[0][1]
        amax = teto_auc(g, i)
        k0 = str(ctx.todos[0])
        auc_rej = _num(pub["metricas"].get((k0, base, B, "reject", AUC)), "value")
        auc_omit = _num(pub["metricas"].get((k0, base, B, "omit", AUC)), "value")
        agg_a = _boot(pub, "aggregate", base, "joint", "a", AUC)
        folds_a = [_num(_boot(pub, f"fold{k}", base, "joint", "a", AUC), "estimate") for k in ctx.todos]
        if auc_omit == 1.0:
            ex.controle(f"C7 AUC de B com reject = AUC_max ({base})", auc_rej, amax, tolerancia=tol, fonte=fonte)
        else:
            ex.controle(f"C7 AUC de B com reject <= AUC_max + 1e-12 ({base})", bool(auc_rej <= amax + tol), True,
                        fonte=fonte)
        linhas.append({"base": base, "g": g, "i": i, "n_genuine_not_compared": gs[0][0], "n_genuine": gs[0][1],
                       "n_impostor_not_compared": is_[0][0], "n_impostor": is_[0][1], "auc_max_b_reject": amax,
                       "auc_b_reject": auc_rej, "auc_b_omit": auc_omit,
                       "auc_a_reject_media": _num(agg_a, "estimate"), "auc_a_reject_min": min(folds_a),
                       "auc_a_reject_max": max(folds_a), "auc_max_menos_auc_b_reject": amax - auc_rej,
                       "nota": "AUC_max é um teto imposto pela política, não uma estimativa"})
    return {"linhas": linhas, "por_base": {l["base"]: l for l in linhas}}


def _theta_ep(pub, fonte_tipo: str, escopo: str, base: str, grupo: str, metrica: str, **kw) -> tuple:
    if fonte_tipo == "bootstrap.csv":
        l = _boot(pub, escopo, base, kw["analysis"], grupo, metrica)
    else:
        l = _vboot(pub, kw.get("variante", R), escopo, base, kw["comparison"], grupo, metrica)
    return _num(l, "estimate"), _num(l, "std_error"), _num(l, "ci_low"), _num(l, "ci_high")


def calcular_variancia(ctx: Contexto, pub) -> dict[str, Any]:
    """Definições 6 a 10 e controles 10, 11 e 12 (só as tabelas gravadas)."""
    ex, p = ctx.ex, ctx.p
    pv = p["variancia_modelos"]
    folds = ctx.todos
    out: dict[str, Any] = {"entre_modelos": [], "thousand": [], "homogeneidade": [], "fold_unidade": [], "regua": []}
    f_boot, f_vb = ctx.fontes["bootstrap.csv"], ctx.fontes["exploratorio_variantes_bootstrap.csv"]
    disp: dict[tuple, dict] = {}

    def theta_sistema(s, base, metrica):
        if s in (A, B):
            analise = "independent" if base == "thousand" else "joint"
            vals = [_theta_ep(pub, "bootstrap.csv", f"fold{k}", base, "a" if s == A else "b", metrica,
                              analysis=analise) for k in folds]
        else:
            vals = [_theta_ep(pub, "variantes", f"fold{k}", base, "a", metrica, comparison="vs_cnn") for k in folds]
        return [v[0] for v in vals], [v[1] for v in vals]

    for chave, bases, sistemas in (("entre_modelos", pv["dispersao_entre_modelos"]["bases"],
                                    pv["dispersao_entre_modelos"]["sistemas"]),
                                   ("thousand", ["thousand"], pv["dispersao_thousand"]["sistemas"])):
        for base in bases:
            for s in sistemas:
                for m in ctx.metricas:
                    th, ep = theta_sistema(s, base, m)
                    # Controle 10: θ_K igual às métricas por fold e DP igual ao std de estabilidade.csv.
                    for k, t in zip(folds, th):
                        if s in (A, B):
                            esp = _num(pub["metricas"].get((str(k), base, s, "reject", m)), "value")
                            fonte = ctx.fontes["metricas_por_fold.csv"]
                        else:
                            esp = _num(pub["variantes_metricas"].get((R, str(k), base, "reject", m)), "value")
                            fonte = ctx.fontes["exploratorio_variantes_metricas.csv"]
                        ex.controle(f"C10 θ {s} {base} {m} fold{k}", t, esp, fonte=fonte)
                    d = dispersao(th, ep)
                    if s in (A, B):
                        ex.controle(f"C10 DP {s} {base} {m}", d["dp"],
                                    _num(pub["estabilidade"].get((base, s, "reject", m)), "std"),
                                    fonte=ctx.fontes["estabilidade.csv"])
                    disp[(s, base, m)] = d
                    out[chave].append({"sistema": s, "base": base, "metrica": m,
                                       **{f"theta_{k}": t for k, t in zip(folds, th)},
                                       **{f"ep_{k}": e for k, e in zip(folds, ep)},
                                       "dp": d["dp"], "amplitude": d["amplitude"], "min": d["min"], "max": d["max"],
                                       "ep_medio": d["ep_medio"], "ep_min": d["ep_min"], "ep_max": d["ep_max"],
                                       "razao_dp_ep": d["razao"], "motivo": d["motivo"],
                                       "nota": ("controle: B não é treinado (DP = 0 por construção)" if s == B and
                                                base != "thousand" else "")})
    out["disp"] = disp

    # ---- Definição 8: homogeneidade (Q) no Thousand
    gl = int(pv["homogeneidade"]["graus_de_liberdade"])
    hom: dict[tuple, dict] = {}
    for item in pv["homogeneidade"]["itens"]:
        for m in ctx.metricas:
            if item["arquivo"] == "bootstrap.csv":
                vals = [_theta_ep(pub, "bootstrap.csv", f"fold{k}", "thousand", item["grupo"], m,
                                  analysis=item["analysis"]) for k in folds]
            else:
                vals = [_theta_ep(pub, "variantes", f"fold{k}", "thousand", item["grupo"], m,
                                  comparison=item["comparison"]) for k in folds]
            h = homogeneidade([v[0] for v in vals], [v[1] for v in vals], gl)
            hom[(item["id"], m)] = h
            out["homogeneidade"].append({"item": item["id"], "nome": item["nome"], "treinado": item["treinado"],
                                         "metrica": m, "theta_w": h["theta_w"], "Q": h["Q"], "gl": h["gl"],
                                         "valor_p_descritivo": h["p"], "tau2": h["tau2"], "tau": h["tau"],
                                         "tau_pp": 100.0 * h["tau"] if _finito(h["tau"]) else None,
                                         "I2": h["I2"], "motivo": h["motivo"]})
    out["hom"] = hom

    # ---- Definição 9: fold como unidade (EER)
    pf = pv["fold_como_unidade"]
    fu: dict[str, dict] = {}
    for item in pf["itens"]:
        m = pf["metrica"]
        base = item["base"]
        if item["arquivo"] == "bootstrap.csv":
            vals = [_theta_ep(pub, "bootstrap.csv", f"fold{k}", base, "diff", m, analysis=item["analysis"])
                    for k in folds]
            agg = _theta_ep(pub, "bootstrap.csv", "aggregate", base, "diff", m, analysis=item["analysis"])
            fonte = f_boot
        else:
            vals = [_theta_ep(pub, "variantes", f"fold{k}", base, "diff", m, comparison=item["comparison"])
                    for k in folds]
            agg = _theta_ep(pub, "variantes", "aggregate", base, "diff", m, comparison=item["comparison"])
            fonte = f_vb
        r = fold_como_unidade([v[0] for v in vals], float(pf["quantil_t"]), int(pf["graus_de_liberdade"]))
        ex.controle(f"C11 média dos d_K = agregado publicado ({item['id']})", r["d_media"], agg[0], fonte=fonte)
        rot = "fold" if item["rotulo"] == "fold_como_unidade" else "modelo"
        r.update(item=item["id"], base=base, rotulo=rot, ic_cond=(agg[2], agg[3]), estimativa_publicada=agg[0],
                 pos_t=posicao_intervalo(r["ic_inf"], r["ic_sup"], m, ctx.delta),
                 pos_cond=posicao_intervalo(agg[2], agg[3], m, ctx.delta))
        fu[item["id"]] = r
        out["fold_unidade"].append({"item": item["id"], "base": base, "unidade": f"{rot} como unidade", "metrica": m,
                                    **{f"d_{k}": d for k, d in zip(folds, r["d"])}, "d_media": r["d_media"],
                                    "s": r["s"], "ep_u": r["ep_u"], "t": r["t"], "ic_t_inf": r["ic_inf"],
                                    "ic_t_sup": r["ic_sup"], "estimativa_publicada": agg[0], "ic_cond_inf": agg[2],
                                    "ic_cond_sup": agg[3], "posicao_t": r["pos_t"], "posicao_condicional": r["pos_cond"],
                                    "nota": NOTA_MODELO_UNIDADE if rot == "modelo" else ""})
    out["fu"] = fu

    # ---- Controle 12: ablações (teste, Fold 1) iguais às linhas fold0/thousand/vs_cnn/diff/eer
    for abl in ("sem_aumento", "margem_zero", "entrada_128"):
        la = pub["ablacoes"].get((abl, "0", "test", f"{abl} − {A}", "reject", "eer"))
        lv = _vboot(pub, abl, "fold0", "thousand", "vs_cnn", "diff", "eer")
        for ca, cv in (("value", "estimate"), ("ci_low", "ci_low"), ("ci_high", "ci_high")):
            ex.controle(f"C12 {abl} − cnn teste Fold 1 {cv}", _num(la, ca), _num(lv, cv),
                        fonte=f"{ctx.fontes['exploratorio_ablacoes.csv']}; {f_vb}")

    # ---- Definição 10: régua
    pr = pv["regua"]
    fator = float(pr["fator_diferenca_entre_dois_treinos"])
    for item in pr["itens"]:
        m = pr["metrica"]
        base = item["base"]
        nome_dif = item["diferenca"]
        variante = nome_dif.split(" − ")[0]
        dp_sem = None
        if nome_dif.startswith("a − b"):
            delta = _theta_ep(pub, "bootstrap.csv", "aggregate", "thousand", "diff", m, analysis="common")[0]
            fonte = f"{f_boot}: aggregate/thousand/common/diff/{m}"
        elif item.get("arquivo") == "exploratorio_ablacoes.csv":
            delta = _num(pub["ablacoes"].get((variante, "0", "test", f"{variante} − {A}", "reject", m)), "value")
            fonte = f"{ctx.fontes['exploratorio_ablacoes.csv']}: {variante},0,test,{variante} − {A},reject,{m}"
        elif item["escopo"] == "fold0":
            delta = _theta_ep(pub, "variantes", "fold0", base, "diff", m, variante=variante, comparison="vs_cnn")[0]
            fonte = f"{f_vb}: {variante}/fold0/{base}/vs_cnn/diff/{m}"
        else:
            delta = _theta_ep(pub, "variantes", "aggregate", base, "diff", m, variante=variante,
                              comparison="vs_cnn")[0]
            fonte = f"{f_vb}: {variante}/aggregate/{base}/vs_cnn/diff/{m}"
        esc = item["escala"]
        if esc.startswith("ep_u_"):
            escala = fu[esc[len("ep_u_"):]]["ep_u"]
            nome_esc = f"EP_u de {esc[len('ep_u_'):]} (item 9)"
        elif esc == "dp_folds_a_thousand":
            dp_sem = disp[(A, "thousand", m)]["dp"]
            escala = fator * dp_sem
            nome_esc = "√2 × DP entre folds do EER de A no Thousand (item 7)"
        else:
            b_esc = esc.rsplit("_", 1)[1]
            dp_sem = disp[(A, b_esc, m)]["dp"]
            escala = fator * dp_sem
            nome_esc = f"√2 × DP entre modelos do EER de A no {NOME_BASE[b_esc]} (item 6)"
        rg = regua(delta, escala)
        extra = hom[("Q6", m)]["tau"] if item.get("escala_extra") == "tau_Q6" else None
        out["regua"].append({"item": item["id"], "diferenca": nome_dif, "base": base, "escopo": item["escopo"],
                             "delta": delta, "fonte": fonte, "nome_escala": nome_esc, "dp_sem_fator": dp_sem,
                             "escala": escala, "razao_abs_delta_escala": rg["razao"], "marca": rg["marca"],
                             "tau_Q6": extra, "motivo": rg["motivo"],
                             "dois_treinos": item.get("fator") == "sqrt2",
                             "entre": "folds" if esc == "dp_folds_a_thousand" else ("modelos" if dp_sem is not None
                                                                                    else "")})
    return out


# ---------------------------------------------------------------------------- itens 15 a 19 (latência)

def _bool(texto: str) -> bool:
    t = str(texto).strip().lower()
    if t not in ("true", "false"):
        raise comum.ErroComplementar(f"valor lógico inesperado: {texto!r}")
    return t == "true"


def latencia_do_csv(pub) -> dict[int, dict[str, np.ndarray]]:
    """Colunas de ``latencia_por_verificacao.csv`` por fold, na ordem de medição k."""
    por_fold: dict[int, list] = {}
    for l in pub["latencia"]:
        por_fold.setdefault(int(l["fold"]), []).append(l)
    out = {}
    for k, ls in sorted(por_fold.items()):
        ls = sorted(ls, key=lambda l: int(l["k"]))
        out[k] = {"k": np.array([int(l["k"]) for l in ls]),
                  **{s: np.array([comum.numero(l[f"{s}_total_ms"]) for l in ls]) for s in LATENCIA_SISTEMAS},
                  "probe_ok": np.array([_bool(l["openiris_probe_ok"]) for l in ls]),
                  "enrolled_ok": np.array([_bool(l["openiris_enrolled_ok"]) for l in ls]),
                  "probe_id": [l["probe_id"] for l in ls], "enrolled_id": [l["enrolled_id"] for l in ls]}
    return out


def calcular_latencia(ctx: Contexto, pub) -> dict[str, Any]:
    """Definições 15 a 19 e controles 17, 18 e 19."""
    ex, p = ctx.ex, ctx.p
    pl = p["latencia"]
    folds = ctx.todos
    csv = latencia_do_csv(pub)
    f_lat, f_res, f_wil = (ctx.fontes[k] for k in ("latencia_por_verificacao.csv", "latencia_resumo.csv",
                                                   "wilcoxon_latencia.csv"))
    if sorted(csv) != sorted(folds):
        raise comum.ErroComplementar(f"latencia_por_verificacao.csv tem os folds {sorted(csv)}, não {folds}")
    npz: dict[int, dict[str, dict]] = {}
    for k in folds:
        npz[k] = {}
        for s in LATENCIA_SISTEMAS:
            path = ex.entrada(layout.e1_primary_dir(ex.cfg, k) / f"latency_{s}_thousand_test_fold{k}.npz")
            with np.load(path, allow_pickle=False) as data:
                npz[k][s] = {c: np.asarray(data[c]) for c in data.files if c != "meta"}
                npz[k][s]["meta"] = json.loads(str(data["meta"]))
            # Controle 17: colunas do CSV iguais aos total_ms dos .npz (float64).
            ex.controle(f"C17 {s} fold{k} total_ms do CSV = .npz",
                        bool(np.array_equal(csv[k][s], npz[k][s]["total_ms"].astype(np.float64), equal_nan=True)),
                        True, fonte=f_lat)
        b = npz[k]["openiris"]
        ex.controle(f"C17 fold{k} probe_ok/enrolled_ok de B do CSV = .npz",
                    bool(np.array_equal(csv[k]["probe_ok"], b["probe_ok"]) and
                         np.array_equal(csv[k]["enrolled_ok"], b["enrolled_ok"])), True, fonte=f_lat)
        for s in ("cnn_cpu", "cnn_auto"):
            ex.controle(f"C17 fold{k} probe_ok e enrolled_ok de {s} verdadeiros",
                        bool(npz[k][s]["probe_ok"].all() and npz[k][s]["enrolled_ok"].all()), True, fonte=f_lat)
    pubs = pl["controles_publicados"]
    for k, n_esp in zip(folds, pubs["completas_em_b_por_fold"]):
        ex.controle(f"C17 verificações completas em B fold{k}", int((csv[k]["probe_ok"] & csv[k]["enrolled_ok"]).sum()),
                    int(n_esp), fonte=pubs["fonte"])

    def escopo(nome: str, k: int | None):
        if k is None:
            return {c: np.concatenate([csv[f][c] for f in folds]) for c in (*LATENCIA_SISTEMAS, "probe_ok",
                                                                             "enrolled_ok")}
        return csv[k]

    escopos = [(f"fold{k}", k) for k in folds] + [("pooled", None)]
    # Controle 17: medianas e n de latencia_resumo.csv.
    for nome, k in escopos:
        e = escopo(nome, k)
        completas = e["probe_ok"] & e["enrolled_ok"]
        for s in LATENCIA_SISTEMAS:
            for sub, mask in (("todas", np.ones_like(completas)), ("completas_em_B", completas)):
                l = pub["latencia_resumo"].get((nome, s, sub))
                v = e[s][mask]
                ex.controle(f"C17 p50 {nome} {s} {sub}", mediana(v), _num(l, "p50"), fonte=f_res)
                ex.controle(f"C17 n {nome} {s} {sub}", int(np.isfinite(v).sum()), _num(l, "n"), fonte=f_res)
    # Controle 17: Wilcoxon de cada linha.
    campos_w = ("n", "n_zero", "w_plus", "w_minus", "z", "p_value", "effect_size_r", "median_diff", "hodges_lehmann")
    notas = []
    for l in pub["wilcoxon"]:
        sa = l["comparison"].split(" x ")[0]
        k = None if l["scope"] == "pooled" else int(l["scope"].replace("fold", ""))
        e = escopo(l["scope"], k)
        mask = (e["probe_ok"] & e["enrolled_ok"]) if l["subset"] == "completas_em_B" else np.ones(e[sa].size, bool)
        w = mstats.wilcoxon_paired(e[sa][mask], e["openiris"][mask], alternative="two-sided")
        for c in campos_w:
            ex.controle(f"C17 wilcoxon {l['scope']} {l['comparison']} {l['subset']} {c}", w[c], _num(l, c), fonte=f_wil)
        nw = nota_wilcoxon(e[sa][mask], e["openiris"][mask])
        r_pub = _num(l, "effect_size_r")
        notas.append({"escopo": l["scope"], "comparacao": l["comparison"], "subconjunto": l["subset"],
                      "principal": l["primary"], **nw, "r_publicado": r_pub,
                      "r_no_maximo_possivel": bool(abs(r_pub - nw["r_max"]) <= float(pl["tolerancia_r_maximo"]))})
    principal = next(n for n in notas if n["escopo"] == "pooled" and n["comparacao"] == "cnn_cpu x openiris"
                     and n["subconjunto"] == "todas")

    # ---- Definição 15: razão por fold e agrupada
    razoes = []
    rz: dict[tuple, dict] = {}
    for sa in pl["sistemas_a"]:
        for nome, k in escopos:
            e = escopo(nome, k)
            completas = e["probe_ok"] & e["enrolled_ok"]
            for sub, mask in (("todas", np.ones_like(completas)), ("completas_em_B", completas)):
                r = razao_latencia(e[sa][mask], e["openiris"][mask])
                rz[(sa, nome, sub)] = r
                razoes.append({"escopo": "agrupado" if nome == "pooled" else nome, "fold": k, "sistema_a": sa,
                               "sistema_b": B, "subconjunto": sub, **r})
    # ---- Controle 18: razões publicadas, arredondadas a uma casa.
    casas = int(pubs["casas_decimais"])

    def arred(x):
        return float(f"{x:.{casas}f}")

    pool = rz[("cnn_cpu", "pooled", "todas")]
    por_fold = [rz[("cnn_cpu", f"fold{k}", "todas")]["razao_medianas"] for k in folds]
    ex.controle("C18 razão das medianas agrupadas", arred(pool["razao_medianas"]),
                float(pubs["razao_medianas_agrupada"]), fonte=pubs["fonte"])
    ex.controle("C18 mediana das razões por par", arred(pool["mediana_razoes"]), float(pubs["mediana_razoes_por_par"]),
                fonte=pubs["fonte"])
    ex.controle("C18 menor razão por fold", arred(min(por_fold)), float(pubs["razao_por_fold_min"]), fonte=pubs["fonte"])
    ex.controle("C18 maior razão por fold", arred(max(por_fold)), float(pubs["razao_por_fold_max"]), fonte=pubs["fonte"])
    ex.controle("C18 A mais rápido (verificações)", principal["n_a_mais_rapido"], int(pubs["a_mais_rapido"][0]),
                fonte=pubs["fonte"])
    ex.controle("C18 A mais rápido (total)", principal["n"], int(pubs["a_mais_rapido"][1]), fonte=pubs["fonte"])

    # ---- Definição 16: média geométrica
    geo = []
    gm: dict[tuple, dict] = {}
    for sa in pl["sistemas_a"]:
        for sub in pl["subconjuntos"]:
            g = media_geometrica([rz[(sa, f"fold{k}", sub)]["razao_medianas"] for k in folds],
                                 float(pl["quantil_t"]), int(pl["graus_de_liberdade"]))
            gm[(sa, sub)] = g
            geo.append({"sistema_a": sa, "sistema_b": B, "subconjunto": sub, "principal": sa == "cnn_cpu",
                        **{f"R_{k}": r for k, r in zip(folds, g["R"])}, "G": g["G"], "ic_inf": g["ic_inf"],
                        "ic_sup": g["ic_sup"], "s_ln": g["s_ln"], "t": g["t"]})

    # ---- Definição 17: ordem de medição e autocorrelação (subconjunto "todas")
    ordem = []
    od: dict[tuple, dict] = {}
    for k in folds:
        if not np.array_equal(csv[k]["k"], np.arange(csv[k]["k"].size)):
            raise comum.ErroComplementar(f"fold {k}: a ordem de medição k não vai de 0 a n − 1")
        for s in LATENCIA_SISTEMAS:
            o = ordem_de_medicao(csv[k]["k"], csv[k][s], pl["quartos_de_ordem"])
            od[(s, k)] = o
            ordem.append({"fold": k, "sistema": s, "subconjunto": "todas", **o})

    # ---- Controle 19: ordem dos carimbos de tempo (UTC).
    carimbos = {}
    for k in folds:
        carimbos[k] = {"cnn_cpu": para_utc(npz[k]["cnn_cpu"]["meta"]["created_at"]),
                       "cnn_auto": para_utc(npz[k]["cnn_auto"]["meta"]["created_at"]),
                       "openiris": para_utc(npz[k]["openiris"]["meta"]["created_utc"])}
        c = carimbos[k]
        ex.controle(f"C19 fold{k}: cnn_cpu < cnn_auto < openiris", bool(c["cnn_cpu"] < c["cnn_auto"] < c["openiris"]),
                    True, fonte="meta dos .npz de latência")
    for k0, k1 in zip(folds[:-1], folds[1:]):
        ex.controle(f"C19 openiris fold{k0} antes de cnn_cpu fold{k1}",
                    bool(carimbos[k0]["openiris"] < carimbos[k1]["cnn_cpu"]), True, fonte="meta dos .npz de latência")

    # ---- Definição 18: por etapa, caminhos de B e condição
    etapas_rows = []
    et: dict[tuple, dict] = {}

    def juntar(s, c):
        return np.concatenate([np.asarray(npz[k][s][c], dtype=np.float64) for k in folds])

    def juntar_b(s, c):
        return np.concatenate([np.asarray(npz[k][s][c], dtype=bool) for k in folds])

    for nome, k in escopos:
        rot = "agrupado" if nome == "pooled" else nome
        for s in LATENCIA_SISTEMAS:
            if s == "openiris":
                cols = ("extract_ms", "match_ms", "total_ms", "read_ms")
            else:
                cols = ("preprocess_ms", "embed_ms", "match_ms", "total_ms", "read_ms")
            if k is None:
                dados = {c: juntar(s, c) for c in cols}
                po, eo = juntar_b(s, "probe_ok"), juntar_b(s, "enrolled_ok")
            else:
                dados = {c: np.asarray(npz[k][s][c], dtype=np.float64) for c in cols}
                po, eo = npz[k][s]["probe_ok"].astype(bool), npz[k][s]["enrolled_ok"].astype(bool)
            caminhos = caminhos_b(po, eo) if s == "openiris" else {"completo": po & eo}
            n_total_nan = int(np.isnan(dados["total_ms"]).sum())
            for cam, mask in caminhos.items():
                linhas = por_etapa({c: dados[c][mask] for c in cols}, dados["total_ms"][mask])
                for l in linhas:
                    et[(rot, s, cam, l["etapa"])] = l
                    etapas_rows.append({"escopo": rot, "fold": k, "sistema": s, "caminho": cam,
                                        "n_verificacoes_no_caminho": int(mask.sum()),
                                        "n_total_nan_no_escopo": n_total_nan, **l})
    cond = []
    for k in folds:
        for s in LATENCIA_SISTEMAS:
            m = npz[k][s]["meta"]
            if s == "openiris":
                cond.append({"fold": k, "sistema": s, "dispositivo_efetivo": DISPOSITIVO_B, "dispositivo_pedido": None,
                             "tensorflow": None, "keras": None, "cpu_count": m.get("cpu_count"), "batch_size": None,
                             "warmup": m.get("warmup"), "ort_threads_requested": m.get("ort_threads_requested"),
                             "ort_intra_op_num_threads": m.get("ort_intra_op_num_threads"),
                             "versions": "; ".join(f"{a}={b}" for a, b in sorted((m.get("versions") or {}).items())),
                             "load_average_before_launch": None,
                             "load_average_before": _lista_txt(m.get("load_average_before")),
                             "load_average_after": _lista_txt(m.get("load_average_after")),
                             "criado_utc": para_utc(m["created_utc"]).isoformat(), "threads": THREADS_B})
            else:
                dv = m.get("device") or {}
                cond.append({"fold": k, "sistema": s, "dispositivo_efetivo": dv.get("device"),
                             "dispositivo_pedido": m.get("device_requested"), "tensorflow": dv.get("tensorflow"),
                             "keras": dv.get("keras"), "cpu_count": m.get("cpu_count"),
                             "batch_size": m.get("batch_size"), "warmup": m.get("warmup"),
                             "ort_threads_requested": None, "ort_intra_op_num_threads": None, "versions": None,
                             "load_average_before_launch": _lista_txt(m.get("load_average_before_launch")),
                             "load_average_before": _lista_txt(m.get("load_average_before")),
                             "load_average_after": _lista_txt(m.get("load_average_after")),
                             "criado_utc": para_utc(m["created_at"]).isoformat(), "threads": THREADS_A})
    return {"razoes": razoes, "rz": rz, "geo": geo, "gm": gm, "ordem": ordem, "od": od, "etapas": etapas_rows,
            "et": et, "condicao": cond, "wilcoxon": notas, "principal": principal, "csv": csv}


def _lista_txt(v: Any) -> str | None:
    return None if v is None else "; ".join(repr(float(x)) for x in v)


# ---------------------------------------------------------------------------- itens 2, 4, 5, 11 a 14 (por fold)

def carregar_bases(ctx: Contexto, pub) -> dict[str, dict]:
    """Pares do Interval e do Lamp e escores de B dos cinco folds (controles 2 e 3, parte de B)."""
    ex = ctx.ex
    out = {}
    for base in BASES:
        nome = ctx.p["conjuntos_de_pares"][base]
        pares = ex.pares(nome)
        subj = np.asarray(pares.subjects).astype(str)
        ex.controle(f"C2 {nome}: subjects estritamente crescente", bool(np.all(subj[1:] > subj[:-1])), True,
                    fonte=f"data/pairs/{nome}.npz")
        for k in ctx.todos:
            l = pub["metricas"].get((str(k), base, A, "reject", "eer"))
            for campo, v in (("n_genuine", pares.n_genuine), ("n_impostor", pares.n_impostor),
                             ("n_subjects", len(subj))):
                ex.controle(f"C2 {nome} {campo} = metricas_por_fold fold{k}", v, _num(l, campo),
                            fonte=ctx.fontes["metricas_por_fold.csv"])
        escores_b = {}
        for k in ctx.todos:
            s, _ = ex.escores(k, B, nome)
            escores_b[k] = s
        ref = escores_b[ctx.todos[0]]
        for k in ctx.todos[1:]:
            ex.controle(f"C3 escores de B idênticos nos folds ({base}, fold{k})",
                        bool(np.array_equal(escores_b[k], ref, equal_nan=True)), True,
                        fonte=f"scores_openiris_{nome}.npz")
        nan_b = np.isnan(ref)
        gen = pares.label == 1
        l0 = pub["metricas"].get((str(ctx.todos[0]), base, B, "reject", "eer"))
        ex.controle(f"C6 genuínos sem escore de B ({base})", int((gen & nan_b).sum()),
                    _num(l0, "n_genuine_not_compared"), fonte=ctx.fontes["metricas_por_fold.csv"])
        ex.controle(f"C6 impostores sem escore de B ({base})", int((~gen & nan_b).sum()),
                    _num(l0, "n_impostor_not_compared"), fonte=ctx.fontes["metricas_por_fold.csv"])
        out[base] = {"nome": nome, "pares": pares, "B": ref, "contagens": contagens_de_leitura(pares.label, ref)}
    return out


def _meta_modelo(ctx: Contexto, modelo: str, fold: int) -> dict:
    return ctx.ex.json_entrada(_dir_modelo(ctx.ex.cfg, modelo, fold) / "model_meta.json")


def _historico(ctx: Contexto, modelo: str, fold: int) -> list[dict[str, str]]:
    return comum.linhas_csv(ctx.ex.entrada(_dir_modelo(ctx.ex.cfg, modelo, fold) / "history.csv"))


def escores_e_embeddings_do_sensor(ctx: Contexto, modelo: str, fold: int, base: str, info: Mapping, meta: Mapping
                                   ) -> tuple[np.ndarray, np.ndarray]:
    """Escores gravados e embeddings do modelo no sensor (controles 2 e 3, parte de A e da ResNet50)."""
    ex = ctx.ex
    nome, pares = info["nome"], info["pares"]
    score, smeta = ex.escores(fold, modelo, nome, variante=_variante(modelo))
    ids, X, emeta = ex.embeddings(fold, base, variante=_variante(modelo))
    fonte = f"{_dir_modelo(ex.cfg, modelo, fold).name}/{modelo}"
    ex.controle(f"C2 {modelo} fold{fold} {base}: image_ids dos embeddings = pares",
                bool(np.array_equal(np.asarray(ids).astype(str), np.asarray(pares.image_ids).astype(str))), True,
                fonte=fonte)
    recalc = escores_validacao(X, ids, pares)
    ex.controle(f"C3 {modelo} fold{fold} {base}: cosine_pair_scores bit a bit = escores gravados",
                bool(np.array_equal(recalc, score.astype(np.float32), equal_nan=True)), True, fonte=fonte)
    for qual, m in (("embeddings", emeta), ("escores", smeta)):
        ex.controle(f"C3 {modelo} fold{fold} {base}: model_sha256 dos {qual}", str(m.get("model_sha256")),
                    str(meta.get("model_sha256")), fonte="model_meta.json")
    ex.controle(f"C3 {modelo} fold{fold} {base}: sem NaN", int(np.isnan(score).sum()), 0, fonte=fonte)
    return score, X


def calcular_limiares(ctx: Contexto, fold: int, base: str, info: Mapping, escores_sensor: Mapping[str, np.ndarray],
                      thousand: Mapping[str, tuple[np.ndarray, np.ndarray]], metas: Mapping[str, dict], pub
                      ) -> list[dict]:
    """Definição 4 num fold e numa base, com os controles 8 e 9."""
    ex = ctx.ex
    pl = ctx.p["entre_sensores"]["limiares"]
    alvos = [float(a) for a in pl["thousand_teste_fmr_alvos"]]
    label = info["pares"].label
    linhas = []
    resumo = pub["e1_summary"]["per_fold"][str(fold)][base]["score_distribution"]
    for s in (A, B, R):
        gd, idd = biometric.split_scores(escores_sensor[s], label)
        gt, it = thousand[s]
        lims = limiares_thousand(gt, it, alvos)
        lims += limiares_validacao(metas.get(s), pl["validacao_chaves_model_meta"])
        rec = limiares_recalibrados(gd, idd, [float(a) for a in pl["recalibrado_fmr_alvos"]])
        lims += rec
        thr = np.array([np.nan if l["limiar"] is None else l["limiar"] for l in lims], dtype=np.float64)
        ok = np.isfinite(thr) | np.isinf(thr)
        fmr = np.full(thr.size, np.nan)
        fnmr = np.full(thr.size, np.nan)
        if ok.any():
            fmr[ok], fnmr[ok] = biometric.rates_at_threshold(gd, idd, thr[ok], "reject")
        for l, a, b in zip(lims, fmr, fnmr):
            l.update(fold=fold, base=base, sistema=s, descricao_origem=ORIGENS_LIMIAR[l["origem"]],
                     fmr_sensor=float(a) if np.isfinite(a) else None, fnmr_sensor=float(b) if np.isfinite(b) else None)
            l["rho"] = razao_rho(l["fmr_sensor"], l["fmr_origem"])
            if l["limiar"] is not None and not _finito(l["rho"]):
                l["motivo"] = "FMR na origem é 0: ρ não definida"
            linhas.append(l)
        # Controle 8: e1_summary at_thousand_eer_threshold (A e B).
        if s in (A, B):
            ref = resumo[s]["at_thousand_eer_threshold"]
            la = next(l for l in linhas if l["sistema"] == s and l["origem"] == "a")
            for campo, v in (("threshold", la["limiar"]), ("fmr", la["fmr_sensor"]), ("fnmr", la["fnmr_sensor"])):
                ex.controle(f"C8 fold{fold} {base} {s} at_thousand_eer_threshold {campo}", v, ref[campo],
                            fonte="results/.../e1/e1_summary.json")
        # Controle 9: limiar recalibrado = números publicados.
        for l in rec:
            met = "eer" if l["alvo"] == "eer" else f"fnmr@{l['alvo']}"
            if s in (A, B):
                esp = _num(pub["metricas"].get((str(fold), base, s, "reject", met)), "value")
                fonte = ctx.fontes["metricas_por_fold.csv"]
            else:
                esp = _num(pub["variantes_metricas"].get((R, str(fold), base, "reject", met)), "value")
                fonte = ctx.fontes["exploratorio_variantes_metricas.csv"]
            ex.controle(f"C9 fold{fold} {base} {s} recalibrado {met}", l["valor_recalibrado"], esp, fonte=fonte)
    return linhas


def mu_treino_thousand(ids: Sequence[str], X: np.ndarray, train_subjects: Sequence[str]) -> tuple[np.ndarray, int]:
    """Definição 5 (T3): média dos embeddings do Thousand nas imagens dos ``train_subjects`` do fold."""
    suj = comum.sujeito_e_olho(ids)[0]
    m = np.isin(suj, np.asarray(train_subjects).astype(str))
    return np.asarray(X, dtype=np.float64)[m].mean(axis=0), int(m.sum())


def centragem_fold(ctx: Contexto, modelo: str, fold: int, base: str, info: Mapping, X: np.ndarray, ids: Sequence[str],
                   s_t0: np.ndarray, mu_t: np.ndarray, cache: dict) -> dict[str, Any]:
    """Definição 5 num (modelo, fold, base): os 20 sorteios × 2 direções, T0 a T3 e B; bootstrap no sorteio 0."""
    ex = ctx.ex
    pc = ctx.p["entre_sensores"]["centragem"]
    ib = int(pc["indice_base"][base])
    pares = info["pares"]
    S = len(pares.subjects)
    eps = float(pc["branqueamento_epsilon_relativo"])
    tol_norma = float(pc["controle_norma_tolerancia"])
    sujeito_img = indices_de_sujeito(ids, pares.subjects)
    X = np.asarray(X, dtype=np.float64)
    label, sa, sb, ia, ibx = pares.label, pares.subj_a, pares.subj_b, pares.idx_a, pares.idx_b
    # Controle 16 (identidade): μ = 0 e W = I pelo mesmo caminho de código reproduzem os escores gravados.
    ident = produtos_internos(transformar(X, np.zeros(X.shape[1]), np.eye(X.shape[1])), ia, ibx)
    ex.controle(f"C16 {modelo} fold{fold} {base}: identidade reproduz os escores gravados (max |Δ|)",
                float(np.max(np.abs(ident.astype(np.float64) - s_t0.astype(np.float64)))), 0.0,
                tolerancia=float(pc["controle_identidade_tolerancia"]), fonte="escores gravados")
    Y3 = transformar(X, mu_t)
    desvio_norma = float(np.max(np.abs(np.linalg.norm(Y3, axis=1) - 1.0)))
    s_t3 = produtos_internos(Y3, ia, ibx)
    linhas, valores, boots = [], {}, {}
    n_metr = ctx.metricas
    for r in range(ctx.n_sorteios):
        H1, H2 = particao(S, ib, r)
        for j in (0, 1):
            est, ava = (H1, H2) if j == 0 else (H2, H1)
            na_ava = np.zeros(S, dtype=bool)
            na_ava[ava] = True
            mask = mascara_avaliada(label, sa, sb, na_ava)
            lab = label[mask]
            x_est = X[~na_ava[sujeito_img]]
            mu1 = x_est.mean(axis=0)
            mu2, W = parametros_branqueamento(x_est, eps)
            Y1 = transformar(X, mu1)
            Y2 = transformar(X, mu2, W)
            for Y in (Y1, Y2):
                desvio_norma = max(desvio_norma, float(np.max(np.abs(np.linalg.norm(Y, axis=1) - 1.0))))
            sc = {"T0": s_t0[mask], "T1": produtos_internos(Y1, ia[mask], ibx[mask]),
                  "T2": produtos_internos(Y2, ia[mask], ibx[mask]), "T3": s_t3[mask]}
            chave_b = (base, r, j)
            if chave_b not in cache["metricas_b"]:
                cache["metricas_b"][chave_b] = metricas_de_curva(info["B"][mask], lab, n_metr, cosseno=False)
            met = {t: metricas_de_curva(sc[t], lab, n_metr, cosseno=True) for t in TRANSFORMACOES}
            met["B"] = cache["metricas_b"][chave_b]
            normas = {"T0": None, "T1": float(np.linalg.norm(mu1)), "T2": float(np.linalg.norm(mu2)),
                      "T3": float(np.linalg.norm(mu_t)), "B": None}
            comuns = {"modelo": modelo, "base": base, "fold": fold, "sorteio": r, "direcao": j,
                      "individuos_estimacao": int(est.size), "individuos_avaliacao": int(ava.size)}
            for t in (*TRANSFORMACOES, "B"):
                l = {**comuns, "transformacao": t, "descricao": NOME_TRANSF[t], "norma_mu": normas[t], **met[t]}
                for m in n_metr:
                    l[f"dif_T0_{m}"] = met[t][m] - met["T0"][m] if t in TRANSFORMACOES[1:] else None
                    l[f"dif_B_{m}"] = met[t][m] - met["B"][m] if t in TRANSFORMACOES else None
                    valores[(t, m, fold, r, j)] = met[t][m]
                    if l[f"dif_T0_{m}"] is not None:
                        valores[(f"{t}−T0", m, fold, r, j)] = l[f"dif_T0_{m}"]
                    if l[f"dif_B_{m}"] is not None:
                        valores[(f"{t}−B", m, fold, r, j)] = l[f"dif_B_{m}"]
                for q in ("norma_mu", "cos_medio_impostores", "aceitos_fmr=0.001"):
                    v = l.get(q)
                    if v is not None:
                        valores[(t, q, fold, r, j)] = float(v)
                linhas.append(l)
            if r in [int(x) for x in ctx.p["entre_sensores"]["centragem"]["sorteios_com_ic"]]:
                nsa, nsb, n_v = reindexar(sa[mask], sb[mask], na_ava)
                chave_m = (base, j)
                if chave_m not in cache["M"]:
                    cache["M"][chave_m] = bootstrap.draw_multiplicities(
                        n_v, ctx.n_boot, comum.semente(BLOCO, 2, ib, j))
                M = cache["M"][chave_m]
                kw = dict(metrics=n_metr, n_boot=ctx.n_boot, seed=None, ci_level=ctx.ci, nan_policy="reject",
                          n_subjects=n_v, multiplicities=M)
                if (base, r, j) not in cache["boot_b"]:
                    cache["boot_b"][(base, r, j)] = bootstrap.bootstrap_metrics(info["B"][mask], lab, nsa, nsb, **kw)
                # Cada sistema uma vez com M_j; as diferenças Tk − T0 e Tk − B saem depois pela diferença das
                # réplicas (:func:`pareado`), que é exatamente o que paired_bootstrap(Tk, ref, multiplicities=M_j)
                # calcula (conferido em tests/test_complementar_e1_sensores_modelos.py).
                bt = {t: bootstrap.bootstrap_metrics(sc[t], lab, nsa, nsb, **kw) for t in TRANSFORMACOES}
                bt["B"] = cache["boot_b"][(base, r, j)]
                boots[(r, j)] = bt
    ex.controle(f"C16 {modelo} fold{fold} {base}: |‖x′‖ − 1| máximo", desvio_norma, 0.0, tolerancia=tol_norma,
                fonte="definição 5")
    return {"linhas": linhas, "valores": valores, "boots": boots}


def controle_particoes(ctx: Contexto, base: str, S: int) -> None:
    """Controle 16 (partição): |H1| = ⌊S/2⌋, H1 ∩ H2 = ∅ e H1 ∪ H2 = todos, em todos os sorteios."""
    ib = int(ctx.p["entre_sensores"]["centragem"]["indice_base"][base])
    ok = True
    for r in range(ctx.n_sorteios):
        H1, H2 = particao(S, ib, r)
        ok = ok and H1.size == S // 2 and np.intersect1d(H1, H2).size == 0 and \
            np.array_equal(np.union1d(H1, H2), np.arange(S))
    ctx.ex.controle(f"C16 partições do {base} (|H1| = ⌊S/2⌋, disjuntas, cobrem todos)", bool(ok), True,
                    fonte="definição 5")


def validacao_fold(ctx: Contexto, modelo: str, fold: int, meta: Mapping, ids: Sequence[str], X: np.ndarray,
                   emeta: Mapping, pub, semente: int, cache_val: dict) -> dict[str, Any]:
    """Definição 11 num (modelo, fold), com o controle 13."""
    ex = ctx.ex
    nome = ctx.p["conjuntos_de_pares"]["thousand_validacao"].format(K=fold)
    if nome not in cache_val:
        path = layout.pairs_path(ex.cfg, nome)
        cache_val[nome] = (ex.pares(nome), comum.sha256_arquivo(path))
    pares, sha = cache_val[nome]
    ex.controle(f"C13 SHA-256 de {nome} = data.val_pairset_sha256 ({modelo})", sha,
                str(meta["data"]["val_pairset_sha256"]), fonte="model_meta.json")
    ex.controle(f"C13 {modelo} fold{fold}: model_sha256 de embeddings_thousand", str(emeta.get("model_sha256")),
                str(meta.get("model_sha256")), fonte="model_meta.json")
    score = escores_validacao(X, ids, pares)
    ps = ctx.p["selecao"]
    res = bootstrap.bootstrap_metrics(score, pares.label, pares.subj_a, pares.subj_b,
                                      metrics=tuple(ps["metricas_validacao"]), n_boot=ctx.n_boot, seed=int(semente),
                                      ci_level=ctx.ci, nan_policy="reject",
                                      n_subjects=int(ps["n_individuos_validacao"]))
    eer = res.estimates["eer"].estimate
    ex.controle(f"C13 {modelo} fold{fold}: EER de validação = model_meta.val_eer", eer, float(meta["val_eer"]),
                fonte="model_meta.json")
    if modelo == A:
        ex.controle(f"C13 cnn fold{fold}: EER de validação = treino_por_fold.csv", eer,
                    _num(pub["treino"].get((str(fold),)), "val_eer"), fonte=ctx.fontes["treino_por_fold.csv"])
        if fold == 0:
            ex.controle("C13 cnn fold0: EER de validação = exploratorio_ablacoes.csv", eer,
                        _num(pub["ablacoes"].get(("sem_aumento", "0", "val", A, "reject", "eer")), "value"),
                        fonte=ctx.fontes["exploratorio_ablacoes.csv"])
    else:
        ex.controle(f"C13 resnet50 fold{fold}: EER de validação = exploratorio_variantes_treino.csv", eer,
                    _num(pub["variantes_treino"].get((R, str(fold))), "val_eer"),
                    fonte=ctx.fontes["exploratorio_variantes_treino.csv"])
    return {"res": res, "score": score, "pares": pares}


def controle_ablacao_validacao(ctx: Contexto, score_a: np.ndarray, pares, pub, semente: int) -> None:
    """Controle 13 (fim): bootstrap pareado sem_aumento − cnn na validação do Fold 1 reproduz o publicado."""
    ex = ctx.ex
    meta_v = ctx.ex.json_entrada(Path(ex.cfg.paths.artifacts) / "e1_variantes" / "sem_aumento" / "fold0"
                                 / "model_meta.json")
    ids, X, emeta = ex.embeddings(0, "thousand", variante="sem_aumento")
    ex.controle("C13 sem_aumento fold0: model_sha256 de embeddings_thousand", str(emeta.get("model_sha256")),
                str(meta_v.get("model_sha256")), fonte="model_meta.json")
    score_v = escores_validacao(X, ids, pares)
    boot = bootstrap.paired_bootstrap(score_v, score_a, pares.label, pares.subj_a, pares.subj_b,
                                      metrics=(*ctx.metricas, AUC), n_boot=ctx.n_boot, seed=int(semente),
                                      ci_level=ctx.ci, nan_policy="reject", n_subjects=len(pares.subjects))
    l = pub["ablacoes"].get(("sem_aumento", "0", "val", f"sem_aumento − {A}", "reject", "eer"))
    d = boot.diff["eer"]
    for ca, v in (("value", d.estimate), ("ci_low", d.ci_low), ("ci_high", d.ci_high)):
        ex.controle(f"C13 sem_aumento − cnn validação Fold 1 {ca}", v, _num(l, ca),
                    fonte=ctx.fontes["exploratorio_ablacoes.csv"])


def controles_historico(ctx: Contexto, modelo: str, fold: int, meta: Mapping, hist: Sequence[Mapping], pub) -> None:
    """Controle 14: ``history.csv`` e as tabelas de treino coerentes com ``model_meta.json``."""
    ex = ctx.ex
    best = int(meta["best_epoch"])
    linha = next((h for h in hist if int(h["epoch"]) == best), None)
    ex.controle(f"C14 {modelo} fold{fold}: is_best = 1 na época escolhida",
                None if linha is None else int(float(linha["is_best"])), 1, fonte="history.csv")
    ex.controle(f"C14 {modelo} fold{fold}: val_eer da época escolhida = val_eer_during_training",
                None if linha is None else float(linha["val_eer"]), float(meta["val_eer_during_training"]),
                fonte="history.csv")
    if modelo == A:
        tab, fonte = pub["treino"].get((str(fold),)), ctx.fontes["treino_por_fold.csv"]
    else:
        tab, fonte = pub["variantes_treino"].get((R, str(fold))), ctx.fontes["exploratorio_variantes_treino.csv"]
    for campo in ("best_epoch", "epochs_run", "val_eer"):
        ex.controle(f"C14 {modelo} fold{fold}: {campo} da tabela = model_meta", _num(tab, campo), float(meta[campo]),
                    fonte=fonte)
    taxa = float(meta["train"]["learning_rate"])
    depois = 0
    for f in meta.get("training_phases") or []:
        if f.get("phase") == "frozen":
            depois = int(f["last_epoch"])
    primeira = next((int(h["epoch"]) for h in sorted(hist, key=lambda h: int(h["epoch"]))
                     if int(h["epoch"]) > depois and float(h["learning_rate"]) < taxa), None)
    red = meta.get("lr_reductions") or []
    ex.controle(f"C14 {modelo} fold{fold}: primeira época com taxa reduzida = lr_reductions[0].after_epoch + 1",
                primeira, (int(red[0]["after_epoch"]) + 1) if red else None, fonte="history.csv")


def margem_fold(ctx: Contexto, modelo: str, fold: int, meta: Mapping, ids: Sequence[str], X: np.ndarray,
                split: Mapping) -> list[dict]:
    """Definição 14 num (modelo, fold), com o controle 15."""
    ex = ctx.ex
    suj, olho, _ = comum.sujeito_e_olho(ids)
    classes = np.char.add(np.char.add(suj.astype(str), ":"), olho.astype(str))
    saida = []
    for pop, chave, n_img, n_cls in (("treino", "train_subjects", meta["data"]["n_train_images"], meta["num_classes"]),
                                     ("validacao", "val_subjects", meta["data"]["n_val_images"],
                                      2 * int(meta["data"]["n_val_subjects"]))):
        m = np.isin(suj, np.asarray(split[chave]).astype(str))
        r = margem_por_prototipos(np.asarray(X)[m], classes[m], float(meta["train"]["margin"]))
        ex.controle(f"C15 {modelo} fold{fold} {pop}: número de imagens", r["n_imagens"], int(n_img),
                    fonte="model_meta.json")
        ex.controle(f"C15 {modelo} fold{fold} {pop}: número de classes", r["n_classes"], int(n_cls),
                    fonte="model_meta.json")
        ex.controle(f"C15 {modelo} fold{fold} {pop}: n_c = 10 em todas as classes",
                    bool(r["n_por_classe_min"] == 10 and r["n_por_classe_max"] == 10), True, fonte="definição 14")
        saida.append({"modelo": modelo, "fold": fold, "populacao": pop, **r})
    return saida


def executar(ex: comum.Execucao, p: Mapping[str, Any], folds: Sequence[int], n_sorteios: int) -> dict[str, Any]:
    """Calcula tudo (controles antes de qualquer gravação) e grava as saídas do bloco."""
    t0 = time.time()
    ctx = Contexto(ex, p, folds, n_sorteios)
    if int(p["bloco"]) != BLOCO:
        raise comum.ErroComplementar(f"a seção {MODULO} diz bloco {p['bloco']}, não {BLOCO}")
    pub = ler_publicados(ex)
    sementes = controles_sementes(ctx, pub)
    teto = calcular_teto(ctx, pub)
    var = calcular_variancia(ctx, pub)
    lat = calcular_latencia(ctx, pub)
    log.info("tabelas gravadas conferidas (%.0f s)", time.time() - t0)
    bases = carregar_bases(ctx, pub)
    for base in BASES:
        controle_particoes(ctx, base, len(bases[base]["pares"].subjects))
    inc = p["incerteza"]
    idx_sem = inc["indice_semente_conjunta_base_zero"]
    mult = {b: multiplicidades_conjuntas([bases[b]["pares"].subjects] * len(ctx.todos), ctx.n_boot,
                                         sementes["conjuntas"][b]) for b in BASES}
    for b in BASES:
        subj = np.asarray(bases[b]["pares"].subjects).astype(str)
        ex.controle(f"C2 {b}: searchsorted dos subjects na união é a identidade",
                    bool(np.array_equal(np.searchsorted(np.unique(subj), subj), np.arange(subj.size))), True,
                    fonte="definição 2")
    # Leitura (b), B com omit: uma vez por base.
    omit_b = {}
    for b in BASES:
        pr = bases[b]["pares"]
        M = mult[b][0]
        omit_b[b] = bootstrap.bootstrap_metrics(bases[b]["B"], pr.label, pr.subj_a, pr.subj_b,
                                                metrics=(*ctx.metricas, AUC), n_boot=ctx.n_boot,
                                                seed=sementes["conjuntas"][b], ci_level=ctx.ci, nan_policy="omit",
                                                n_subjects=len(pr.subjects), multiplicities=M)
        for k in ctx.todos:
            for m in (*ctx.metricas, AUC):
                ex.controle(f"C6 B omit fold{k} {b} {m}", omit_b[b].estimates[m].estimate,
                            _num(pub["metricas"].get((str(k), b, B, "omit", m)), "value"),
                            fonte=ctx.fontes["metricas_por_fold.csv"])
    cab: dict[str, dict[int, dict]] = {b: {} for b in BASES}
    limiares: list[dict] = []
    cent: dict[tuple, dict] = {}
    cache = {"metricas_b": {}, "M": {}, "boot_b": {}}
    val: dict[tuple, dict] = {}
    ruido, treino, margem = [], [], []
    cache_val: dict = {}
    fold_seeds = sementes["folds"]
    for fold in ctx.folds:
        tf = time.time()
        metas = {A: _meta_modelo(ctx, A, fold), R: _meta_modelo(ctx, R, fold)}
        split = ex.json_entrada(layout.split_path(ex.cfg, fold))
        # Escores do teste do Thousand (definição 4).
        nome_t = ctx.p["conjuntos_de_pares"]["thousand_teste"].format(K=fold)
        pares_t = ex.pares(nome_t)
        thousand = {}
        for s in (A, B, R):
            st, _ = ex.escores(fold, s, nome_t, variante=None if s in (A, B) else R)
            thousand[s] = biometric.split_scores(st, pares_t.label)
        del pares_t
        # Embeddings do Thousand (T3, validação e margem).
        emb_t = {s: ex.embeddings(fold, "thousand", variante=_variante(s)) for s in (A, R)}
        mu_t = {}
        for s in (A, R):
            mu_t[s], n_mu = mu_treino_thousand(emb_t[s][0], emb_t[s][1], split["train_subjects"])
        for b in BASES:
            info = bases[b]
            pr = info["pares"]
            sc = {s: escores_e_embeddings_do_sensor(ctx, s, fold, b, info, metas[s]) for s in (A, R)}
            M = mult[b][ctx.todos.index(fold)]
            res = bootstrap_cabeca_a_cabeca(sc[A][0], info["B"], sc[R][0], pr.label, pr.subj_a, pr.subj_b,
                                            len(pr.subjects), M, sementes["conjuntas"][b], ctx.metricas, ctx.n_boot,
                                            ctx.ci)
            res["omit_b"] = omit_b[b]
            cab[b][fold] = res
            conferir_cabeca_fold(ctx, pub, b, fold, res)
            limiares += calcular_limiares(ctx, fold, b, info, {A: sc[A][0], B: info["B"], R: sc[R][0]}, thousand,
                                          metas, pub)
            for s in (A, R):
                cent[(s, b, fold)] = centragem_fold(ctx, s, fold, b, info, sc[s][1], pr.image_ids, sc[s][0], mu_t[s],
                                                    cache)
            del sc
        for s in (A, R):
            ids, X, emeta = emb_t[s]
            val[(s, fold)] = validacao_fold(ctx, s, fold, metas[s], ids, X, emeta, pub, fold_seeds[fold], cache_val)
            hist = _historico(ctx, s, fold)
            controles_historico(ctx, s, fold, metas[s], hist, pub)
            rr = ruido_de_epoca(hist, float(metas[s]["train"]["learning_rate"]), int(metas[s]["best_epoch"]),
                                int(p["selecao"]["ruido_de_epoca"]["n_epocas"]))
            ruido.append({"modelo": s, "fold": fold, **rr})
            dg = diagnostico_treino(metas[s], hist)
            treino.append({"modelo": s, "fold": fold, **dg})
            margem += margem_fold(ctx, s, fold, metas[s], ids, X, split)
        if fold == 0:
            controle_ablacao_validacao(ctx, val[(A, 0)]["score"], val[(A, 0)]["pares"], pub, fold_seeds[0])
        del emb_t, thousand
        log.info("[fold%d] concluído (%.0f s)", fold, time.time() - tf)
    agregados = agregar_cabeca(ctx, pub, cab)
    R_ = montar_resultados(ctx, pub, bases, cab, agregados, teto, limiares, cent, var, val, ruido, treino, margem, lat)
    return gravar(ctx, R_)


def conferir_cabeca_fold(ctx: Contexto, pub, base: str, fold: int, res: Mapping[str, Any]) -> None:
    """Controles 4, 5 e 6 nas linhas de um fold."""
    ex = ctx.ex
    esc = f"fold{fold}"
    for grupo in ("a", "b", "diff"):
        for m, est in getattr(res["reject"], grupo).items():
            conferir_estimativa(ex, f"C4 {esc}/{base}/joint/reject/{grupo}/{m}", est,
                                _boot(pub, esc, base, "joint", grupo, m), ctx.fontes["bootstrap.csv"])
    for comp in ("vs_cnn", "vs_openiris"):
        r = res[f"resnet50_{comp}"]
        for grupo in ("a", "b", "diff"):
            for m, est in getattr(r, grupo).items():
                conferir_estimativa(ex, f"C5 resnet50/{esc}/{base}/{comp}/{grupo}/{m}", est,
                                    _vboot(pub, R, esc, base, comp, grupo, m),
                                    ctx.fontes["exploratorio_variantes_bootstrap.csv"])
    for m in ctx.metricas:
        bc, bo = res["comum"].b[m], res["omit_b"].estimates[m]
        ex.controle(f"C6 {esc} {base} B pares em comum = B omit {m} (estimativa)", bc.estimate, bo.estimate,
                    fonte="definição 2")
        ex.controle(f"C6 {esc} {base} B pares em comum = B omit {m} (réplicas)",
                    bool(np.array_equal(bc.samples, bo.samples)), True, fonte="definição 2")


def agregar_cabeca(ctx: Contexto, pub, cab: Mapping[str, Mapping[int, dict]]) -> dict[str, dict] | None:
    """Definição 2 (agregado): média dos cinco folds (``aggregate_repetitions``, modo ``joint``), com os controles
    4 e 5 das linhas ``aggregate``. Só com os cinco folds."""
    ex = ctx.ex
    if not ctx.completo:
        ctx.nao_conferidos.append("C4 e C5 nas linhas aggregate (rascunho com folds parciais)")
        return None
    out = {}
    for b in BASES:
        it = [cab[b][k] for k in ctx.todos]

        def agg(chave):
            return bootstrap.aggregate_repetitions([x[chave] for x in it], ctx.ci, mode="joint")

        a = {c: agg(c) for c in ("reject", "resnet50_vs_cnn", "resnet50_vs_openiris", "comum",
                                 "resnet50_comum_vs_openiris", "omit_b")}
        for grupo in ("a", "b", "diff"):
            for m, est in a["reject"].groups[grupo].items():
                conferir_estimativa(ex, f"C4 aggregate/{b}/joint/reject/{grupo}/{m}", est,
                                    _boot(pub, "aggregate", b, "joint", grupo, m), ctx.fontes["bootstrap.csv"])
            for comp in ("vs_cnn", "vs_openiris"):
                for m, est in a[f"resnet50_{comp}"].groups[grupo].items():
                    conferir_estimativa(ex, f"C5 resnet50/aggregate/{b}/{comp}/{grupo}/{m}", est,
                                        _vboot(pub, R, "aggregate", b, comp, grupo, m),
                                        ctx.fontes["exploratorio_variantes_bootstrap.csv"])
        out[b] = a
    return out


# ============================================================================
# Montagem das tabelas e das leituras
# ============================================================================

def montar_resultados(ctx, pub, bases, cab, agregados, teto, limiares, cent, var, val, ruido, treino, margem, lat):
    """Tabelas e leituras de todas as definições (nada é gravado aqui)."""
    p = ctx.p
    R_: dict[str, Any] = {"teto": teto, "var": var, "lat": lat, "ruido": ruido, "treino": treino, "margem": margem}
    # ---- item 2
    por_fold, agg_rows = [], []
    for b in BASES:
        falhas = {k: pub["falhas"].get((str(k), b, B)) or {} for k in ctx.todos}
        for k in ctx.folds:
            fb = {c: _num(falhas.get(k), c) for c in ("rate", "rate_genuine_not_compared", "rate_impostor_not_compared")}
            por_fold += linhas_cabeca(cab[b][k], f"fold{k}", k, b, bases[b]["contagens"], fb, ctx.delta)
        if agregados is not None:
            vals = {c: {_num(falhas[k], c) for k in ctx.todos} for c in
                    ("rate", "rate_genuine_not_compared", "rate_impostor_not_compared")}
            fb = {c: (v.pop() if len(v) == 1 else None) for c, v in vals.items()}
            agg_rows += linhas_cabeca(agregados[b], ESCOPO_AGREGADO, None, b, bases[b]["contagens"], fb, ctx.delta)
    R_["cabeca_fold"], R_["cabeca_agg"] = por_fold, agg_rows
    R_["cabeca_principal"] = agg_rows if agregados is not None else \
        [l for l in por_fold if l["fold"] == ctx.folds[0]]
    R_["escopo_principal"] = ESCOPO_AGREGADO if agregados is not None else \
        f"{comum.rotulo_fold(ctx.folds[0])} (rascunho parcial)"
    # ---- item 4
    R_["limiares"] = limiares
    R_["limiares_resumo"] = resumo_limiares(limiares)
    # ---- item 5
    R_["centragem"] = montar_centragem(ctx, cent)
    # ---- item 11
    vx, vic = [], []
    for s in (A, R):
        vals = {}
        teste = {}
        for k in ctx.folds:
            if (s, k) not in val:
                continue
            res = val[(s, k)]["res"]
            for m, est in res.estimates.items():
                vic.append({"modelo": s, "fold": k, "metrica": m, "estimativa": est.estimate, "ic_inf": est.ci_low,
                            "ic_sup": est.ci_high, "erro_padrao": est.std_error, "media_replicas": est.boot_mean,
                            "n_replicas_validas": est.n_valid, "semente": res.meta.get("seed"),
                            "n_individuos": res.meta.get("n_subjects")})
            vals[k] = res.estimates["eer"]
            if s == A:
                lt = _boot(pub, f"fold{k}", "thousand", "independent", "a", "eer")
            else:
                lt = _vboot(pub, R, f"fold{k}", "thousand", "vs_cnn", "a", "eer")
            teste[k] = {"estimate": _num(lt, "estimate"), "ci_low": _num(lt, "ci_low"), "ci_high": _num(lt, "ci_high")}
        tab = tabela_validacao_teste(vals, teste)
        for k in sorted(vals):
            vx.append({"modelo": s, "escopo": f"fold{k}", "fold": k, "eer_validacao": vals[k].estimate,
                       "ic_validacao_inf": vals[k].ci_low, "ic_validacao_sup": vals[k].ci_high,
                       "eer_teste_publicado": teste[k]["estimate"], "ic_teste_inf": teste[k]["ci_low"],
                       "ic_teste_sup": teste[k]["ci_high"], "teste_menos_validacao": tab["diferencas"][k],
                       "teste_acima": tab["diferencas"][k] > 0})
        vx.append({"modelo": s, "escopo": "resumo", "n_folds": tab["n_folds"], "n_teste_acima": tab["n_acima"],
                   "media_teste_menos_validacao": tab["media"], "nota": NOTA_VALIDACAO})
        R_.setdefault("val_tab", {})[s] = tab
    R_["validacao_ic"], R_["validacao_x_teste"] = vic, vx
    for t in treino:
        lt = (_boot(pub, f"fold{t['fold']}", "thousand", "independent", "a", "eer") if t["modelo"] == A else
              _vboot(pub, R, f"fold{t['fold']}", "thousand", "vs_cnn", "a", "eer"))
        t["eer_teste"] = _num(lt, "estimate")
    return R_


def montar_centragem(ctx: Contexto, cent: Mapping[tuple, dict]) -> dict[str, Any]:
    """Definição 5: tabela por sorteio, resumo das combinações, intervalos do sorteio 0 e leituras."""
    linhas, resumo, ic_rows, leituras = [], [], [], []
    detalhe: dict[tuple, Any] = {}
    n_comb = ctx.n_sorteios * 2
    for modelo in (A, R):
        for base in BASES:
            chaves = [(modelo, base, k) for k in ctx.folds if (modelo, base, k) in cent]
            if not chaves:
                continue
            valores: dict[tuple, dict] = {}
            for c in chaves:
                linhas += cent[c]["linhas"]
                for (q, m, f, r, j), v in cent[c]["valores"].items():
                    valores.setdefault((q, m), {})[(f, r, j)] = v
            res_q = {qm: resumo_centragem(v) for qm, v in valores.items()}
            for t in (*TRANSFORMACOES, "B"):
                for escopo in ["media_dos_folds", *[f"fold{k}" for k in ctx.folds]]:
                    l = {"modelo": modelo, "base": base, "transformacao": t, "descricao": NOME_TRANSF[t],
                         "escopo": escopo, "n_combinacoes": n_comb}
                    for (q, m), rq in res_q.items():
                        if q != t and not q.startswith(f"{t}−"):
                            continue
                        nome = m if q == t else f"dif_{q.split('−')[1]}_{m}"
                        src = rq if escopo == "media_dos_folds" else rq["por_fold"][int(escopo[4:])]
                        l[f"{nome}_media"], l[f"{nome}_min"], l[f"{nome}_max"] = src["media"], src["min"], src["max"]
                    resumo.append(l)
            detalhe[(modelo, base)] = res_q
            # Intervalos do sorteio 0 (por direção), por fold e agregados entre folds (joint).
            ic: dict[tuple, Any] = {}
            for j in (0, 1):
                por_fold: dict[str, list] = {}
                for c in chaves:
                    bt = cent[c]["boots"].get((0, j))
                    if bt is None:
                        continue
                    k = c[2]
                    comps = {f"{t}": (bt[t], None) for t in (*TRANSFORMACOES, "B")}
                    for t in TRANSFORMACOES[1:]:
                        comps[f"{t} − T0"] = (bt[t], bt["T0"])
                    for t in TRANSFORMACOES:
                        comps[f"{t} − B"] = (bt[t], bt["B"])
                    for nome, (x, y) in comps.items():
                        obj = x if y is None else pareado(x.estimates, y.estimates, ctx.ci)
                        por_fold.setdefault(nome, []).append(obj)
                        ests = obj.estimates if y is None else obj.diff
                        for m, est in ests.items():
                            ic_rows.append(_linha_ic(modelo, base, j, f"fold{k}", nome, m, est, y is not None,
                                                     ctx.delta))
                for nome, objs in por_fold.items():
                    agg = bootstrap.aggregate_repetitions(objs, ctx.ci, mode="joint")
                    grupo = "diff" if " − " in nome else "value"
                    for m, est in agg.groups[grupo].items():
                        ic_rows.append(_linha_ic(modelo, base, j, ESCOPO_AGREGADO, nome, m, est, grupo == "diff",
                                                 ctx.delta, n_folds=len(objs)))
                        ic[(j, nome, m)] = (est.ci_low, est.ci_high)
            # Leituras (EER).
            classes = {}
            for tk in TRANSFORMACOES[1:]:
                d = res_q[(f"{tk}−T0", "eer")]
                y = res_q[(f"{tk}−B", "eer")]
                i0, i1 = ic.get((0, f"{tk} − T0", "eer")), ic.get((1, f"{tk} − T0", "eer"))
                ib0, ib1 = ic.get((0, f"{tk} − B", "eer")), ic.get((1, f"{tk} − B", "eer"))
                if i0 is None or i1 is None:
                    continue
                classes[tk] = classe_centragem(d["combos"], i0, i1)
                leituras.append({"modelo": modelo, "base": base, "transformacao": tk, "classe": classes[tk],
                                 "frase": f"{NOME_SISTEMA[modelo]}, {NOME_BASE[base]}, {tk} ({NOME_TRANSF[tk]}): "
                                          + frase_centragem(classes[tk], tk, modelo, d, y, ib0, ib1, d["n_combinacoes"])})
            if classes.get("T1") == "a" and classes.get("T3") != "a":
                leituras.append({"modelo": modelo, "base": base, "transformacao": "T1 e T3", "classe": "",
                                 "frase": f"{NOME_SISTEMA[modelo]}, {NOME_BASE[base]}: o deslocamento é próprio do "
                                          "sensor-alvo: centrar pela média do Thousand não reproduz o efeito."})
    return {"linhas": linhas, "resumo": resumo, "ic": ic_rows, "leituras": leituras, "detalhe": detalhe}


def _linha_ic(modelo, base, j, escopo, nome, m, est, eh_diff, delta, n_folds=None) -> dict:
    return {"modelo": modelo, "base": base, "sorteio": 0, "direcao": j, "escopo": escopo, "n_folds": n_folds,
            "comparacao": nome, "metrica": m, "estimativa": est.estimate, "ic_inf": est.ci_low, "ic_sup": est.ci_high,
            "erro_padrao": est.std_error, "media_replicas": est.boot_mean, "n_replicas_validas": est.n_valid,
            "posicao_intervalo": (posicao_intervalo(est.ci_low, est.ci_high, m, delta) if eh_diff else
                                  (DEGENERADO if est.ci_low == est.ci_high else NAO_SE_APLICA))}


# ============================================================================
# Frases (leitura prevista) e relatório
# ============================================================================

def _linha(rows, **kw):
    return next((r for r in rows if all(r.get(k) == v for k, v in kw.items())), None)


def frases_cabeca(ctx: Contexto, R_: Mapping[str, Any]) -> list[str]:
    """Leitura prevista do item 2 (cabeça a cabeça) e da AUC, no escopo principal."""
    rows = R_["cabeca_principal"]
    teto = R_["teto"]["por_base"]
    out = []
    rot_met = {"eer": "de EER", "fnmr@fmr=0.01": "de FNMR em FMR = 1%", "fnmr@fmr=0.001": "de FNMR em FMR = 0,1%"}
    for b in BASES:
        nb = NOME_BASE[b]
        for sist, comp, prefixo in ((f"{A} − {B}", "A − B", ""), (f"{R} − {B}", "ResNet50 − B",
                                                                  f"ResNet50: {ROTULO_RESNET}. ")):
            for m in ctx.metricas:
                l = _linha(rows, base=b, sistema=sist, leitura="reject", metrica=m)
                f = (f"{prefixo}No {nb}, sensor em que A não foi treinado, com a política registrada, {comp} = "
                     f"{fmt_pp(l['estimativa'])} p.p. {fmt_ic(l['ic_inf'], l['ic_sup'])} {rot_met[m]}; o intervalo "
                     f"fica {l['posicao_intervalo']}. A comparação é descritiva; a hipótese confirmatória do E1 é "
                     "definida só no Thousand.")
                if m == "eer":
                    f += " " + TEXTO_V
                out.append(f)
            lc = _linha(rows, base=b, sistema=sist, leitura="pares_em_comum", metrica="eer")
            lr = _linha(rows, base=b, sistema=sist, leitura="reject", metrica="eer")
            f = (f"{prefixo}Nos pares que B consegue comparar ({common.fmt_int(lc['genuinos_usados'])} genuínos e "
                 f"{common.fmt_int(lc['impostores_usados'])} impostores), {comp} = {fmt_pp(lc['estimativa'])} p.p. "
                 f"{fmt_ic(lc['ic_inf'], lc['ic_sup'])}; o intervalo fica {lc['posicao_intervalo']}. Nesse subconjunto "
                 "B é avaliado sem as suas falhas de extração.")
            if lc["posicao_intervalo"] != lr["posicao_intervalo"]:
                f += " As duas leituras ficam em posições diferentes em relação a δ."
            out.append(f + " " + TEXTO_V)
        lo = _linha(rows, base=b, sistema=B, leitura="omit_b", metrica="eer")
        f = (f"No {nb}, com `omit`, B tem EER de {fmt_taxa(lo['estimativa'])}% {fmt_ic(lo['ic_inf'], lo['ic_sup'], fmt_taxa)} "
             f"nos {common.fmt_int(lo['genuinos_usados'])} genuínos e {common.fmt_int(lo['impostores_usados'])} "
             "impostores que compara; A − B não é calculada nessa leitura, porque os dois sistemas ficariam em "
             "conjuntos de pares diferentes.")
        if lo["ic_inf"] == lo["ic_sup"]:
            f += " Intervalo degenerado: o mesmo valor em todas as réplicas."
        out.append(f)
        la = _linha(rows, base=b, sistema=f"{A} − {B}", leitura="reject", metrica=AUC)
        le = _linha(rows, base=b, sistema=f"{A} − {B}", leitura="reject", metrica="eer")
        tb = teto[b]
        f = (f"No {nb}, AUC A − B = {fmt_auc(la['estimativa'])} {fmt_ic(la['ic_inf'], la['ic_sup'], fmt_auc)} com "
             f"`reject`; teto da AUC de B com `reject`: {fmt_auc(tb['auc_max_b_reject'])} (AUC publicada de B: "
             f"{fmt_auc(tb['auc_b_reject'])}).")
        da, de = la["estimativa"], le["estimativa"]
        if da != 0 and de != 0 and ((da > 0 and de > 0) or (da < 0 and de < 0)):
            f += (f" As duas métricas apontam em sentidos opostos; com `reject`, a AUC de B está limitada a "
                  f"{fmt_auc(tb['auc_max_b_reject'])} pelas falhas de extração, e com `omit` ela vale "
                  f"{fmt_auc(tb['auc_b_omit'])}.")
        out.append(f)
    return out


def frases_variancia(ctx: Contexto, var: Mapping[str, Any]) -> dict[str, list[str]]:
    """Leituras previstas dos itens 6 a 10."""
    disp, hom, fu = var["disp"], var["hom"], var["fu"]
    out: dict[str, list[str]] = {"disp": [], "q": [], "fu": [], "regua": []}
    for b in BASES:
        for s in (A, R):
            d = disp[(s, b, "eer")]
            f = (f"Nos mesmos pares do {NOME_BASE[b]}, o EER de {NOME_SISTEMA[s]} tem desvio padrão de {fmt_pp(d['dp'])} "
                 f"p.p. entre os cinco modelos (de {fmt_taxa(d['min'])} a {fmt_taxa(d['max'])}%), "
                 f"{fmt_razao(d['razao'])} vezes o erro padrão condicional médio de um modelo ({fmt_pp(d['ep_medio'])} "
                 "p.p.).")
            if _finito(d["razao"]) and d["razao"] > 1:
                f += (" Esse desvio, fora do domínio e misturando composição do treino, semente e não determinismo, "
                      "excede o erro padrão que o intervalo condicional reflete; o intervalo condicional não inclui "
                      "essa variação.")
            else:
                f += (" Esse desvio não excede o erro padrão condicional médio; o intervalo condicional continua sem "
                      "incluir a variação entre treinos.")
            out["disp"].append(f)
    out["disp"].append(
        f"No teste do Thousand, o desvio padrão entre folds do EER é de {fmt_pp(disp[(A, 'thousand', 'eer')]['dp'])} "
        f"p.p. em A, de {fmt_pp(disp[(R, 'thousand', 'eer')]['dp'])} p.p. na ResNet50 e de "
        f"{fmt_pp(disp[(B, 'thousand', 'eer')]['dp'])} p.p. em B, que não é treinado; os três misturam amostra de "
        "teste e, em A e na ResNet50, modelo.")
    nomes_q = {it["id"]: it for it in ctx.p["variancia_modelos"]["homogeneidade"]["itens"]}
    rot_q = {"Q1": "A", "Q2": "B", "Q3": "A − B com reject", "Q4": "A − B nos pares em comum", "Q5": "ResNet50",
             "Q6": "ResNet50 − CNN"}
    for qid in nomes_q:
        for m in ctx.metricas:
            h = hom[(qid, m)]
            item = f"{rot_q.get(qid, qid)} ({nome_metrica(m)})"
            if not _finito(h["Q"]):
                out["q"].append(f"{qid}, {item}: n/d ({h['motivo']}).")
                continue
            treino = ("a dispersão de B entre folds reflete só as diferenças entre blocos de teste" if qid == "Q2" else
                      "neste desenho a variação entre treinos não é detectável, o que não quer dizer que seja ausente")
            if h["Q"] <= h["gl"]:
                f = (f"{qid}: Q = {fmt_corr(h['Q'])} com 4 graus de liberdade: nenhuma heterogeneidade estimada entre "
                     f"folds de {item} além do erro amostral do teste; {treino}.")
            else:
                f = (f"{qid}, {item}: Q = {fmt_corr(h['Q'])} com 4 graus de liberdade e τ̂ = {fmt_pp(h['tau'])} p.p. "
                     f"(I² = {fmt_corr(100 * h['I2'])}%): estimativa grosseira, com cinco folds e sem intervalo; sem "
                     "nenhuma heterogeneidade, Q passa de 4 em cerca de 41% dos casos, de modo que τ̂ > 0 sozinho não "
                     "indica heterogeneidade.")
            out["q"].append(f)
    rot_u = {"U1": "A − B com reject no Thousand", "U2": "A − B nos pares em comum no Thousand",
             "U3": "A − B com reject no Interval", "U4": "A − B com reject no Lamp",
             "U5": "ResNet50 − CNN no Thousand", "U6": "ResNet50 − CNN no Interval", "U7": "ResNet50 − CNN no Lamp"}
    for uid, r in fu.items():
        f = (f"Com o {r['rotulo']} como unidade, {rot_u.get(uid, uid)} = {fmt_pp(r['d_media'])} p.p. "
             f"{fmt_ic(r['ic_inf'], r['ic_sup'])} (t com 4 graus de liberdade), intervalo {r['pos_t']}; o intervalo "
             f"condicional publicado fica {r['pos_cond']}.")
        if r["pos_t"] != r["pos_cond"]:
            f += f" As duas leituras ficam em posições diferentes; a com o {r['rotulo']} como unidade é aproximada e descritiva."
        if r["rotulo"] == "modelo":
            f += " A amostra de teste é a mesma nos cinco modelos; este intervalo não inclui a incerteza da amostra de indivíduos."
        if uid == "U5" and r["ic_inf"] <= 0 <= r["ic_sup"]:
            f += " A diferença ResNet50 − CNN no Thousand não se distingue da variação entre folds."
        out["fu"].append(f + " " + TEXTO_V)
    for l in var["regua"]:
        f = (f"{l['item']} ({l['diferenca']}, {NOME_BASE.get(l['base'], l['base'])}): |Δ| = {fmt_pp(abs(l['delta']))} "
             f"p.p., {l['marca']} de {fmt_pp(l['escala'])} p.p. ({l['nome_escala']}); a comparação tem um treino por "
             "braço e nenhuma medida própria de variância de treino.")
        if l["dois_treinos"]:
            f += (f" A escala é √2 vezes o desvio entre {l['entre']} de A, teto aproximado do ruído de uma diferença "
                  "entre dois treinos.")
        if not l["diferenca"].startswith(R) and not l["diferenca"].startswith("a − b"):
            f += " Indícios em um treino."
        if l["diferenca"].startswith("a − b"):
            f += " " + TEXTO_V   # definição 20 (v): R5 é a grandeza de U2 (A − B nos pares em comum no Thousand)
        out["regua"].append(f)
    return out


def frases_selecao(ctx: Contexto, R_: Mapping[str, Any]) -> list[str]:
    """Leituras previstas dos itens 11, 12 e 14."""
    out = []
    for s in (A, R):
        tab = R_.get("val_tab", {}).get(s)
        if tab:
            out.append(f"Para {NOME_SISTEMA[s]}, o EER de teste fica acima do de validação em {tab['n_acima']} de "
                       f"{tab['n_folds']} folds (diferença média de {fmt_pp(tab['media'])} p.p.). A EER de validação do "
                       "modelo escolhido é a menor entre as épocas avaliadas e, por construção, tende a ser otimista; o "
                       "teste não participou da seleção, e os números de teste não mudam. As validações dos cinco folds "
                       "compartilham indivíduos.")
    for s in (A, R):
        rr = [r for r in R_["ruido"] if r["modelo"] == s]
        if rr:
            taxa = f"{rr[0]['taxa']:g}".replace(".", ",")
            out.append(f"Nas dez últimas épocas com a taxa inicial da fase principal ({taxa}), a EER de "
                       f"validação de {NOME_SISTEMA[s]} oscila entre {lista([r['min'] for r in rr], fmt_taxa)} e "
                       f"{lista([r['max'] for r in rr], fmt_taxa)}% (amplitude de "
                       f"{lista([r['amplitude'] for r in rr], fmt_pp)} p.p.), conforme o fold.")
    for s in (A, R):
        tr = [m for m in R_["margem"] if m["modelo"] == s and m["populacao"] == "treino"]
        va = [m for m in R_["margem"] if m["modelo"] == s and m["populacao"] == "validacao"]
        if tr:
            out.append(f"{NOME_SISTEMA[s]}: em modo de inferência, com protótipos de classe, a margem de "
                       f"{fmt_rad(tr[0]['margem'])} rad é satisfeita por {lista([m['f_m'] for m in tr], fmt_taxa)}% das "
                       f"imagens de treino ({lista([m['f_0'] for m in tr], fmt_taxa)}% sem margem) e por "
                       f"{lista([m['f_m'] for m in va], fmt_taxa)}% das de validação; a acurácia com margem em modo de "
                       "treino (`history.csv`) não mede saturação do objetivo.")
    return out


def frases_latencia(ctx: Contexto, lat: Mapping[str, Any]) -> list[str]:
    """Leituras previstas dos itens 15 a 19."""
    folds = ctx.todos
    rz, gm, od, et = lat["rz"], lat["gm"], lat["od"], lat["et"]
    pf = [rz[("cnn_cpu", f"fold{k}", "todas")]["razao_medianas"] for k in folds]
    g = gm[("cnn_cpu", "todas")]
    pr = lat["principal"]
    lim = float(ctx.p["latencia"]["limiar_leitura_dependencia_serial"])
    out = [f"Destas implementações nesta máquina, a razão das medianas B/A (A em CPU, todas as verificações) vai de "
           f"{fmt_razao(min(pf))} a {fmt_razao(max(pf))} vezes entre folds; a média geométrica é {fmt_razao(g['G'])} "
           f"vezes {fmt_ic(g['ic_inf'], g['ic_sup'], fmt_razao)} (t com 4 graus de liberdade; os cinco folds foram "
           f"medidos em sequência na mesma sessão, e o intervalo é aproximado). A foi mais rápido em "
           f"{common.fmt_int(pr['n_a_mais_rapido'])} de {common.fmt_int(pr['n'])} verificações."]
    for s in LATENCIA_SISTEMAS:
        r1 = [od[(s, k)]["r1"] for k in folds]
        rho = [od[(s, k)]["spearman"] for k in folds]
        f = (f"Em {NOME_LATENCIA[s]}, a autocorrelação de defasagem 1 vai de {fmt_corr(min(r1))} a {fmt_corr(max(r1))} "
             f"entre folds e a correlação de Spearman com a ordem, de {fmt_corr(min(rho))} a {fmt_corr(max(rho))}: ")
        f += "há dependência serial dentro do fold" if max(abs(x) for x in r1) >= lim else \
            "não há sinal forte de dependência serial"
        f += "; " + ("há deriva com a ordem de medição dentro do fold" if max(abs(x) for x in rho) >= lim else
                     "não há sinal forte de deriva com a ordem")
        out.append(f + "; em cada fold mediu-se A em CPU, depois A em GPU e depois B, sem intercalar.")
    fb = et[("agrupado", "openiris", "completo", "extract_ms")]["fracao_do_total"]
    fa = et[("agrupado", "cnn_cpu", "completo", "embed_ms")]["fracao_do_total"]
    out.append(f"Destas implementações nesta máquina, a extração responde por {fmt_taxa(fb)}% do tempo total de B no "
               f"caminho completo e a extração do embedding por {fmt_taxa(fa)}% do tempo total de A em CPU.")
    notas = lat["wilcoxon"]
    if all(n["r_no_maximo_possivel"] for n in notas):
        pares = sorted({(n["n"], n["r_max"]) for n in notas})
        txt = "; ".join(f"{fmt_corr(r)} com n = {common.fmt_int(n)}" for n, r in pares)
        out.append(f"r = |Z|/√n está no valor máximo possível para n diferenças de mesmo sinal ({txt}) e por isso não "
                   "gradua o efeito; a coluna continua no relatório porque a seção 9.5 pré-especifica tamanhos de efeito.")
    else:
        for n in notas:
            if not n["r_no_maximo_possivel"]:
                out.append(f"{n['escopo']}, {n['comparacao']}, {n['subconjunto']}: r = {fmt_corr(n['r_publicado'])}, "
                           f"abaixo do máximo de {fmt_corr(n['r_max'])} para n = {common.fmt_int(n['n'])}.")
    return out


def contar_intervalos(R_: Mapping[str, Any]) -> dict[str, int]:
    """Contagem de intervalos relatados (linhas com ic_inf e ic_sup) e de valores-p (os do item 8)."""
    def n(rows, a="ic_inf", b="ic_sup"):
        return sum(1 for r in rows if _finito(r.get(a)) and _finito(r.get(b)))

    c = {
        "cabeca_a_cabeca_agregado": n(R_["cabeca_agg"]),
        "cabeca_a_cabeca_por_fold": n(R_["cabeca_fold"]),
        "centragem_sorteio0": n(R_["centragem"]["ic"]),
        "fold_como_unidade_t": n(R_["var"]["fold_unidade"], "ic_t_inf", "ic_t_sup"),
        "fold_como_unidade_condicional_publicado": n(R_["var"]["fold_unidade"], "ic_cond_inf", "ic_cond_sup"),
        "validacao": n(R_["validacao_ic"]),
        "teste_publicado": n([r for r in R_["validacao_x_teste"] if r["escopo"] != "resumo"], "ic_teste_inf",
                             "ic_teste_sup"),
        "media_geometrica": n(R_["lat"]["geo"]),
    }
    c["total"] = sum(c.values())
    c["valores_p"] = sum(1 for r in R_["var"]["homogeneidade"] if _finito(r.get("valor_p_descritivo")))
    return c


def relatorio_md(ctx: Contexto, R_: Mapping[str, Any], frases: Mapping[str, list[str]], contagem: Mapping[str, int]
                 ) -> str:
    """Corpo do ``relatorio.md``: tabelas, leituras fixadas, textos fixos e contagem de intervalos e valores-p."""
    ex = ctx.ex
    legenda_ic = ctx.p["legenda_ic"]
    L: list[str] = []
    L += ["## Escopo e limitações (textos fixos)", "", f"- (i) {TEXTO_I}", f"- (ii) {TEXTO_II}",
          f"- (iii) Toda razão de latência deste relatório é {TEXTO_III}.", f"- (iv) {TEXTO_IV}", f"- (v) {TEXTO_V}",
          ""]
    if not ctx.completo:
        L += [f"> Rascunho com os folds {[comum.rotulo_fold(k) for k in ctx.folds]}: as leituras do item 2 usam o "
              f"escopo '{R_['escopo_principal']}', e os agregados de cinco folds do item 2 não foram calculados.", ""]
    # ---- item 2
    L += ["## 1. Cabeça a cabeça por sensor (item 2)", ""]
    for b in BASES:
        cab = [r for r in R_["cabeca_principal"] if r["base"] == b]
        linhas = []
        for r in cab:
            eh_diff = " − " in r["sistema"]
            f = (fmt_pp if eh_diff else fmt_taxa) if r["metrica"] != AUC else fmt_auc
            un = "" if r["metrica"] == AUC else (" p.p." if eh_diff else "%")
            linhas.append([r["leitura"], r["sistema"], nome_metrica(r["metrica"]), f"{f(r['estimativa'])}{un}",
                           fmt_ic(r["ic_inf"], r["ic_sup"], f), r["posicao_intervalo"],
                           f"{common.fmt_int(r['genuinos_usados'])} / {common.fmt_int(r['impostores_usados'])}",
                           f"{r['origem_estimativa']} / {r['origem_ic']}"])
        L.append(ex.tabela_md(["Leitura", "Sistema", "Métrica", "Estimativa", "IC 95%", "Posição", "Genuínos / impostores",
                               "Origem (estimativa / IC)"], linhas,
                              f"{NOME_BASE[b]}: A, B e ResNet50 ({R_['escopo_principal']}). {legenda_ic} "
                              f"{TEXTO_V}"))   # definição 20 (v): a coluna de posição usa δ
    L += ["Leituras:", ""] + [f"- {f}" for f in frases["cabeca"]] + [""]
    teto_rows = [[NOME_BASE[t["base"]], fmt_taxa(t["g"]) + "%", fmt_taxa(t["i"]) + "%", fmt_auc(t["auc_max_b_reject"]),
                  fmt_auc(t["auc_b_reject"]), fmt_auc(t["auc_b_omit"]),
                  f"{fmt_auc(t['auc_a_reject_media'])} ({fmt_auc(t['auc_a_reject_min'])} a {fmt_auc(t['auc_a_reject_max'])})",
                  fmt_auc(t["auc_max_menos_auc_b_reject"])] for t in R_["teto"]["linhas"]]
    L.append(ex.tabela_md(["Base", "g", "i", "AUC_max de B (reject)", "AUC de B (reject)", "AUC de B (omit)",
                           "AUC de A (reject): média (mín. a máx.)", "AUC_max − AUC de B"], teto_rows,
                          "Teto da AUC de B com reject (item 3). AUC_max é um teto imposto pela política, não uma "
                          "estimativa."))
    # ---- item 4
    L += ["## 2. Limiares transferidos e recalibrados (item 4)", "", NOTA_LIMIARES, ""]
    lr = [[NOME_BASE[r["base"]], NOME_SISTEMA[r["sistema"]], r["origem"], r["alvo"], r["convencao"],
           f"{fmt_taxa(r['fmr_sensor_min'])} a {fmt_taxa(r['fmr_sensor_max'])}",
           f"{fmt_taxa(r['fnmr_sensor_min'])} a {fmt_taxa(r['fnmr_sensor_max'])}",
           f"{fmt_razao(r['rho_min'])} a {fmt_razao(r['rho_max'])}"] for r in R_["limiares_resumo"]]
    L.append(ex.tabela_md(["Base", "Sistema", "Origem", "Alvo", "Convenção", "FMR no sensor (%)", "FNMR no sensor (%)",
                           "ρ"], lr, "Limiares aplicados ao Interval e ao Lamp, política reject: mínimo a máximo entre "
                                     "folds. Origem: (a) EER do teste do Thousand; (b) FMR alvo do teste do Thousand; "
                                     "(c) validação; (d) recalibrado no sensor."))
    L += ["Leituras:", ""] + [f"- {f}" for f in frases["limiares"]] + [""]
    # ---- item 5
    L += ["## 3. Centragem e branqueamento não transdutivos (item 5, diagnóstico em apêndice)", "",
          f"Rótulo: {ROTULO_CENTRAGEM}.", ""]
    cr = []
    for r in R_["centragem"]["resumo"]:
        if r["escopo"] != "media_dos_folds":
            continue
        cr.append([NOME_SISTEMA[r["modelo"]], NOME_BASE[r["base"]], f"{r['transformacao']} ({r['descricao']})",
                   f"{fmt_taxa(r.get('eer_media'))} ({fmt_taxa(r.get('eer_min'))} a {fmt_taxa(r.get('eer_max'))})",
                   fmt_pp(r.get("dif_T0_eer_media")), fmt_pp(r.get("dif_B_eer_media")),
                   common.fmt_num(r.get("aceitos_fmr=0.001_media"), 1)])
    L.append(ex.tabela_md(["Modelo", "Base", "Transformação", "EER (%): média (mín. a máx.)", "− T0 (p.p.)",
                           "− B (p.p.)", "Impostores aceitos em FMR = 0,1% (média)"], cr,
                          f"Médias das {2 * ctx.n_sorteios} combinações de sorteio e direção (média dos folds em cada "
                          f"uma); limiar recalibrado na metade avaliada. {ROTULO_CENTRAGEM}."))
    L += ["Leituras (EER):", ""] + [f"- {l['frase']}" for l in R_["centragem"]["leituras"]] + ["",
          f"Intervalos do sorteio 0 em `centragem_ic_sorteio0.csv`: {legenda_ic} O intervalo é condicional à metade de "
          "estimação e não inclui a incerteza de μ e Σ; a variação entre os sorteios aparece só como mínimo e máximo.",
          ""]
    # ---- itens 6 a 10
    var = R_["var"]
    L += ["## 4. Variância entre modelos (itens 6 a 10)", ""]
    for chave, titulo in (("entre_modelos", "Dispersão entre os cinco modelos nos mesmos pares (item 6)"),
                          ("thousand", "Dispersão entre folds no teste do Thousand (item 7)")):
        rows = [[NOME_SISTEMA[r["sistema"]], NOME_BASE[r["base"]], nome_metrica(r["metrica"]),
                 lista([r[f"theta_{k}"] for k in ctx.todos], fmt_taxa), fmt_pp(r["dp"]), fmt_pp(r["amplitude"]),
                 f"{fmt_pp(r['ep_medio'])} ({fmt_pp(r['ep_min'])} a {fmt_pp(r['ep_max'])})", fmt_razao(r["razao_dp_ep"])]
                for r in var[chave]]
        L.append(ex.tabela_md(["Sistema", "Base", "Métrica", "θ por fold (%)", "DP (p.p.)", "Amplitude (p.p.)",
                               "EP médio (mín. a máx.) (p.p.)", "DP/EP"], rows, titulo))
    L += ["Leituras:", ""] + [f"- {f}" for f in frases["var"]["disp"]] + [""]
    from scipy import stats as sst
    p_q4 = float(sst.chi2.sf(4, 4))
    qrows = [[r["item"], r["nome"], nome_metrica(r["metrica"]), fmt_taxa(r["theta_w"]) + ("%" if r["item"] in ("Q1", "Q2", "Q5") else ""),
              fmt_corr(r["Q"]), str(r["gl"]), fmt_p(r["valor_p_descritivo"]), fmt_pp(r["tau"]),
              fmt_corr(100 * r["I2"]) if _finito(r["I2"]) else ND] for r in var["homogeneidade"]]
    L.append(ex.tabela_md(["Item", "Grandeza", "Métrica", "θ̄_w", "Q", "gl", "Valor-p (descritivo)", "τ̂ (p.p.)",
                           "I² (%)"], qrows, "Homogeneidade entre folds no Thousand (item 8). Valor-p descritivo, sem "
                                             "nível de significância. θ̄_w de diferenças em p.p."))
    L += [f"- (i) {NOTA_Q_I}",
          f"- (ii) Sem nenhuma heterogeneidade, Q > 4 ocorre com probabilidade P(χ²₄ > 4) = 3e⁻² ≈ {fmt_corr(p_q4)} "
          f"(valor gravado pelo código com chi2.sf(4, 4) = {p_q4!r}). Por isso τ̂² > 0, sozinho, não indica "
          "heterogeneidade.", "", "Leituras:", ""] + [f"- {f}" for f in frases["var"]["q"]] + [""]
    urows = [[r["item"], r["unidade"], NOME_BASE[r["base"]], lista([r[f"d_{k}"] for k in ctx.todos], fmt_pp),
              fmt_pp(r["d_media"]), fmt_pp(r["ep_u"]), fmt_ic(r["ic_t_inf"], r["ic_t_sup"]), r["posicao_t"],
              fmt_ic(r["ic_cond_inf"], r["ic_cond_sup"]), r["posicao_condicional"]] for r in var["fold_unidade"]]
    L.append(ex.tabela_md(["Item", "Unidade", "Base", "d_K (p.p.)", "d̄ (p.p.)", "EP_u (p.p.)", "Intervalo t(4)",
                           "Posição", "IC condicional publicado", "Posição"], urows,
                          f"Fold (ou modelo) como unidade, EER (item 9). {legenda_ic} (coluna do IC condicional) "
                          f"{TEXTO_V}"))
    L += ["Leituras:", ""] + [f"- {f}" for f in frases["var"]["fu"]] + [""]
    rrows = [[r["item"], r["diferenca"], NOME_BASE[r["base"]], fmt_pp(r["delta"]), r["nome_escala"],
              fmt_pp(r["dp_sem_fator"]) if r["dp_sem_fator"] is not None else "—", fmt_pp(r["escala"]),
              common.fmt_num(r["razao_abs_delta_escala"], 2), r["marca"]] for r in var["regua"]]
    L.append(ex.tabela_md(["Item", "Diferença", "Base", "Δ (p.p.)", "Escala", "DP sem fator (p.p.)", "Escala (p.p.)",
                           "|Δ|/escala", "Marca"], rrows, "Régua descritiva das diferenças pequenas de EER (item 10), "
                                                          "sem intervalo; as ablações são indícios em um treino. "
                                                          f"{TEXTO_V}"))   # definição 20 (v): R5 trata de U2
    L += ["Leituras:", ""] + [f"- {f}" for f in frases["var"]["regua"]] + [""]
    # ---- itens 11 a 14
    L += ["## 5. Seleção e diagnóstico do treino (itens 11 a 14)", ""]
    vrows = [[NOME_SISTEMA[r["modelo"]], comum.rotulo_fold(r["fold"]),
              f"{fmt_taxa(r['eer_validacao'])} {fmt_ic(r['ic_validacao_inf'], r['ic_validacao_sup'], fmt_taxa)}",
              f"{fmt_taxa(r['eer_teste_publicado'])} {fmt_ic(r['ic_teste_inf'], r['ic_teste_sup'], fmt_taxa)}",
              fmt_pp(r["teste_menos_validacao"])] for r in R_["validacao_x_teste"] if r["escopo"] != "resumo"]
    L.append(ex.tabela_md(["Modelo", "Fold", "EER de validação (%) [IC]", "EER de teste publicado (%) [IC]",
                           "Teste − validação (p.p.)"], vrows,
                          f"Validação × teste (item 11). Validação: IC de 95% por bootstrap dos 80 indivíduos de "
                          f"validação. Teste: {legenda_ic} A diferença teste − validação fica sem intervalo. "
                          f"{NOTA_VALIDACAO}"))
    nrows = [[NOME_SISTEMA[r["modelo"]], comum.rotulo_fold(r["fold"]), str(r["n_epocas"]),
              f"{r['primeira']} a {r['ultima']}", f"{fmt_taxa(r['min'])} a {fmt_taxa(r['max'])}", fmt_pp(r["amplitude"]),
              f"{r['best_epoch']} ({fmt_taxa(r['val_eer_escolhida'])})", "sim" if r["escolhida_na_janela"] else "não"]
             for r in R_["ruido"]]
    L.append(ex.tabela_md(["Modelo", "Fold", "Épocas", "Janela", "val_eer (%)", "Amplitude (p.p.)",
                           "Época escolhida (val_eer %)", "Na janela"], nrows, "Ruído de época (item 12)."))
    trows = [[NOME_SISTEMA[r["modelo"]], comum.rotulo_fold(r["fold"]), f"{r['epochs_run']}/{r['epochs_max']}",
              str(r["stop_reason"]), str(r["best_epoch"]), str(r["first_full_margin_epoch"]),
              str(r["lr_reductions_epocas"]), common.fmt_num(r["loss_no_margin"], 4),
              common.fmt_num(r["train_acc_no_margin"], 4), common.fmt_num(r["loss"], 4), common.fmt_num(r["train_acc"], 4),
              fmt_taxa(r["val_eer_history"]), fmt_taxa(r.get("eer_teste"))] for r in R_["treino"]]
    L.append(ex.tabela_md(["Modelo", "Fold", "Épocas", "Parada", "Escolhida", "1ª margem cheia", "Reduções após",
                           "loss sem margem", "acc sem margem", "loss", "acc", "val_eer (%)", "EER de teste (%)"], trows,
                          f"Diagnóstico do treino (item 13). {NOTA_TREINO}"))
    mrows = [[NOME_SISTEMA[r["modelo"]], comum.rotulo_fold(r["fold"]), r["populacao"], common.fmt_int(r["n_imagens"]),
              common.fmt_int(r["n_classes"]), fmt_rad(r["theta_proprio_mediana"]), fmt_rad(r["theta_proprio_p90"]),
              fmt_rad(r["theta_alheio_mediana"]), fmt_taxa(r["f_0"]), fmt_taxa(r["f_m"])] for r in R_["margem"]]
    L.append(ex.tabela_md(["Modelo", "Fold", "População", "Imagens", "Classes", "θ próprio mediano (rad)",
                           "θ próprio p90 (rad)", "θ alheio mediano (rad)", "f_0 (%)", "f_m (%)"], mrows,
                          f"Satisfação da margem em modo de inferência com protótipos (item 14). {NOTA_MARGEM}"))
    L += ["Leituras:", ""] + [f"- {f}" for f in frases["selecao"]] + [""]
    # ---- itens 15 a 19
    lat = R_["lat"]
    L += ["## 6. Latência (itens 15 a 19)", "", f"Método: {FRASE_METODO_LATENCIA}.", "",
          f"- A: {THREADS_A}.", f"- B: {THREADS_B}.", ""]
    zrows = [[r["escopo"], NOME_LATENCIA[r["sistema_a"]], r["subconjunto"], common.fmt_int(r["n"]),
              fmt_ms(r["mediana_a"], "cnn"), fmt_ms(r["mediana_b"], "openiris"), fmt_razao(r["razao_medianas"]),
              fmt_razao(r["mediana_razoes"])] for r in lat["razoes"]]
    L.append(ex.tabela_md(["Escopo", "A", "Subconjunto", "n", "Mediana de A (ms)", "Mediana de B (ms)",
                           "Razão das medianas", "Mediana das razões"], zrows,
                          f"Razão de latência B/A por fold e agrupada (item 15), {TEXTO_III}."))
    grows = [[NOME_LATENCIA[r["sistema_a"]], r["subconjunto"], lista([r[f"R_{k}"] for k in ctx.todos], fmt_razao),
              fmt_razao(r["G"]), fmt_ic(r["ic_inf"], r["ic_sup"], fmt_razao)] for r in lat["geo"]]
    L.append(ex.tabela_md(["A", "Subconjunto", "R por fold", "G", "Intervalo t(4)"], grows,
                          f"Média geométrica das razões por fold (item 16), {TEXTO_III}; t com 4 graus de liberdade, "
                          "aproximado: os cinco folds foram medidos em sequência na mesma sessão, com resíduo térmico."))
    orows = [[comum.rotulo_fold(r["fold"]), NOME_LATENCIA[r["sistema"]], fmt_corr(r["r1"]), fmt_corr(r["spearman"]),
              fmt_ms(r["mediana_primeiro_quarto"], r["sistema"]), fmt_ms(r["mediana_ultimo_quarto"], r["sistema"])]
             for r in lat["ordem"]]
    L.append(ex.tabela_md(["Fold", "Sistema", "r₁", "Spearman (k, x_k)", "Mediana k 0-49 (ms)", "Mediana k 150-199 (ms)"],
                          orows, f"Ordem de medição e autocorrelação (item 17), {TEXTO_III}."))
    erows = [[r["sistema"], r["caminho"], r["etapa"], common.fmt_int(r["n"]), fmt_ms(r["mediana"], r["sistema"]),
              fmt_ms(r["p95"], r["sistema"]), fmt_taxa(r["fracao_do_total"]) if _finito(r["fracao_do_total"])
              else f"n/d ({r['motivo']})"] for r in lat["etapas"] if r["escopo"] == "agrupado"]
    L.append(ex.tabela_md(["Sistema", "Caminho", "Etapa", "n", "Mediana (ms)", "p95 (ms)", "Fração do total (%)"], erows,
                          f"Latência por etapa, agrupada (item 18), {TEXTO_III}. read_ms fica à parte, fora do total."))
    crows = [[comum.rotulo_fold(r["fold"]), r["sistema"], str(r["dispositivo_efetivo"]), str(r["dispositivo_pedido"]),
              str(r["cpu_count"]), str(r["ort_intra_op_num_threads"]), str(r["load_average_before"]),
              str(r["load_average_after"]), r["criado_utc"]] for r in lat["condicao"]]
    L.append(ex.tabela_md(["Fold", "Sistema", "Dispositivo", "Pedido", "CPUs", "ORT intra-op", "Carga antes",
                           "Carga depois", "Criado (UTC)"], crows, "Política de threads e condição da medição (item 18)."))
    wrows = [[r["escopo"], r["comparacao"], r["subconjunto"], common.fmt_int(r["n"]),
              f"{r['n_a_mais_rapido']} / {r['n_empate']} / {r['n_b_mais_rapido']}", fmt_corr(r["r_publicado"]),
              fmt_corr(r["r_max"]), "r no máximo possível" if r["r_no_maximo_possivel"] else ""] for r in lat["wilcoxon"]]
    L.append(ex.tabela_md(["Escopo", "Comparação", "Subconjunto", "n", "d < 0 / d = 0 / d > 0", "r publicado", "r_máx",
                           "Marca"], wrows, "Nota sobre o Wilcoxon registrado (item 19); a coluna r do relatório do E1 "
                                            "não muda."))
    L += ["Leituras:", ""] + [f"- {f}" for f in frases["latencia"]] + [""]
    # ---- contagem
    L += ["## 7. Intervalos e valores-p relatados", "", NOTA_MULTIPLICIDADE, "",
          f"- Intervalos relatados: {common.fmt_int(contagem['total'])} (cabeça a cabeça agregado: "
          f"{contagem['cabeca_a_cabeca_agregado']}; por fold: {contagem['cabeca_a_cabeca_por_fold']}; centragem, "
          f"sorteio 0: {common.fmt_int(contagem['centragem_sorteio0'])}; "
          f"fold como unidade: {contagem['fold_como_unidade_t']} intervalos t e "
          f"{contagem['fold_como_unidade_condicional_publicado']} condicionais publicados; validação: "
          f"{contagem['validacao']}; teste publicado: {contagem['teste_publicado']}; média geométrica: "
          f"{contagem['media_geometrica']}).",
          f"- Valores-p relatados: {contagem['valores_p']} (os do item 8; descritivos, sem nível de significância e "
          "fora do texto das leituras).", ""]
    return "\n".join(L)


# ============================================================================
# Figuras
# ============================================================================

def figura_cabeca(ctx: Contexto, rows: Sequence[Mapping[str, Any]], titulo: str):
    """Figura do item 2: só EER; intervalos de A − B e de ResNet50 − B (reject e pares em comum), linhas em 0 e δ."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    itens = []
    for b in BASES:
        for sist, nome in ((f"{A} − {B}", "A − B"), (f"{R} − {B}", "ResNet50 − B")):
            for leitura, rot in (("reject", "reject"), ("pares_em_comum", "pares em comum")):
                l = _linha(rows, base=b, sistema=sist, leitura=leitura, metrica="eer")
                if l is not None:
                    itens.append((f"{NOME_BASE[b]}: {nome} ({rot})", l))
    for y, (rot, l) in enumerate(itens):
        e, lo, hi = 100 * l["estimativa"], 100 * l["ic_inf"], 100 * l["ic_sup"]
        ax.errorbar([e], [y], xerr=[[e - lo], [hi - e]], fmt="o", color="#1f4e79" if "A − B" in rot else "#8c564b",
                    capsize=3, ms=4)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.axvline(100 * ctx.delta, color="#b22222", lw=0.8, ls="--", label="δ = 1 p.p.")
    ax.set_yticks(range(len(itens)))
    ax.set_yticklabels([i[0] for i in itens], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Diferença de EER (p.p.); IC de 95%")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(titulo, fontsize=8)
    fig.tight_layout()
    return fig


def figura_latencia(ctx: Contexto, csv: Mapping[int, Mapping[str, np.ndarray]], titulo: str):
    """Figura dos itens 15 a 17: tempo total contra a ordem de medição k, A em CPU e B, uma série por fold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, s in zip(axes, ("cnn_cpu", "openiris")):
        for k in ctx.todos:
            ax.plot(csv[k]["k"], csv[k][s], lw=0.7, label=comum.rotulo_fold(k))
        ax.set_xlabel("Ordem de medição k")
        ax.set_ylabel("Tempo total (ms)")
        ax.set_title(NOME_LATENCIA[s], fontsize=9)
    axes[1].legend(fontsize=7)
    fig.suptitle(titulo, fontsize=8)
    fig.tight_layout()
    return fig


# ============================================================================
# Gravação
# ============================================================================

def _saida(p: Mapping[str, Any], grupo: str, nome: str) -> str:
    if nome not in p["saidas"][grupo]:
        raise comum.ErroComplementar(f"saída {grupo}/{nome} fora da lista da seção {MODULO}")
    return nome if grupo in ("figuras", "raiz") else f"{grupo}/{nome}"


def _rotular(ex: comum.Execucao, linhas: Sequence[Mapping[str, Any]]) -> list[dict]:
    if any("rotulo" in l for l in linhas):
        raise comum.ErroComplementar("a coluna 'rotulo' é reservada ao rótulo da execução")
    return [{"rotulo": ex.rotulo, **l} for l in linhas]


def _com_texto_v(linhas: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Definição 20 (v): tabela que usa δ (posição de diferenças de EER) ou que trata de U1 e U2 leva o texto (v)."""
    return [{**l, "texto_v": TEXTO_V} for l in linhas]


def _com_legenda_ic(linhas: Sequence[Mapping[str, Any]], legenda: str) -> list[dict]:
    """Definição 1: tabela com intervalo de bootstrap da amostra de teste leva a legenda do IC condicional."""
    return [{**l, "legenda_ic": legenda} for l in linhas]


def gravar(ctx: Contexto, R_: dict[str, Any]) -> dict[str, Any]:
    """Grava as tabelas, as figuras, o relatório e o resumo (depois de todos os controles)."""
    ex, p = ctx.ex, ctx.p
    termos = p["textos"]["termos_proibidos"]
    frases = {"cabeca": frases_cabeca(ctx, R_), "var": frases_variancia(ctx, R_["var"]),
              "selecao": frases_selecao(ctx, R_), "latencia": frases_latencia(ctx, R_["lat"])}
    frases["limiares"] = []
    for r in R_["limiares_resumo"]:
        if r["origem"] == "d" or (r["origem"] == "c" and r["sistema"] == B):
            continue
        ls = [l for l in R_["limiares"] if (l["base"], l["sistema"], l["origem"], l["alvo"]) ==
              (r["base"], r["sistema"], r["origem"], r["alvo"])]
        rec = _linha(R_["limiares_resumo"], base=r["base"], sistema=r["sistema"], origem="d", alvo=r["alvo"])
        frases["limiares"].append(frase_limiar(r["base"], r["sistema"], r["origem"], r["alvo"], ls,
                                               rec["valor_recalibrado_media"], p["entre_sensores"]["faixas_razao_fmr"]))
    contagem = contar_intervalos(R_)
    corpo = relatorio_md(ctx, R_, frases, contagem)
    conferir_termos(corpo, termos)
    # ---- tabelas
    es = "entre_sensores"
    leg = p["legenda_ic"]
    ex.csv(_saida(p, es, "cabeca_a_cabeca.csv"), _rotular(ex, _com_legenda_ic(_com_texto_v(R_["cabeca_agg"]), leg)))
    ex.csv(_saida(p, es, "cabeca_a_cabeca_por_fold.csv"),
           _rotular(ex, _com_legenda_ic(_com_texto_v(R_["cabeca_fold"]), leg)))
    ex.csv(_saida(p, es, "teto_auc_b.csv"), _rotular(ex, R_["teto"]["linhas"]))
    ex.csv(_saida(p, es, "limiares_transferidos.csv"),
           _rotular(ex, [{"escopo": f"fold{l['fold']}", **l} for l in R_["limiares"]] + R_["limiares_resumo"]))
    ex.csv(_saida(p, es, "centragem_por_sorteio.csv"), _rotular(ex, R_["centragem"]["linhas"]))
    ex.csv(_saida(p, es, "centragem_resumo.csv"), _rotular(ex, R_["centragem"]["resumo"]))
    ex.csv(_saida(p, es, "centragem_ic_sorteio0.csv"),
           _rotular(ex, _com_legenda_ic(_com_texto_v(R_["centragem"]["ic"]), leg)))
    vm = "variancia_modelos"
    ex.csv(_saida(p, vm, "dispersao_entre_modelos.csv"), _rotular(ex, R_["var"]["entre_modelos"]))
    ex.csv(_saida(p, vm, "dispersao_thousand.csv"), _rotular(ex, R_["var"]["thousand"]))
    ex.csv(_saida(p, vm, "homogeneidade_thousand.csv"), _rotular(ex, R_["var"]["homogeneidade"]))
    ex.csv(_saida(p, vm, "fold_como_unidade.csv"),
           _rotular(ex, _com_legenda_ic(_com_texto_v(R_["var"]["fold_unidade"]), leg)))   # IC condicional publicado
    ex.csv(_saida(p, vm, "regua_diferencas.csv"), _rotular(ex, _com_texto_v(R_["var"]["regua"])))
    ex.csv(_saida(p, "selecao", "validacao_ic.csv"), _rotular(ex, R_["validacao_ic"]))
    ex.csv(_saida(p, "selecao", "validacao_x_teste.csv"),
           _rotular(ex, _com_legenda_ic(R_["validacao_x_teste"], f"Teste: {leg}")))   # o IC de teste é o do E1
    ex.csv(_saida(p, "selecao", "ruido_de_epoca.csv"), _rotular(ex, R_["ruido"]))
    ex.csv(_saida(p, "diagnostico_treino", "treino_por_fold.csv"),
           _rotular(ex, [{**t, "nota": NOTA_TREINO} for t in R_["treino"]]))
    ex.csv(_saida(p, "diagnostico_treino", "margem_inferencia.csv"),
           _rotular(ex, [{**m, "nota": NOTA_MARGEM} for m in R_["margem"]]))
    lat = R_["lat"]
    ex.csv(_saida(p, "latencia", "razao_por_fold.csv"), _rotular(ex, [{**r, "nota": TEXTO_III} for r in lat["razoes"]]))
    ex.csv(_saida(p, "latencia", "media_geometrica.csv"), _rotular(ex, [{**r, "nota": TEXTO_III} for r in lat["geo"]]))
    ex.csv(_saida(p, "latencia", "ordem_e_autocorrelacao.csv"),
           _rotular(ex, [{**r, "metodo": FRASE_METODO_LATENCIA} for r in lat["ordem"]]))
    ex.csv(_saida(p, "latencia", "por_etapa.csv"), _rotular(ex, lat["etapas"]))
    ex.csv(_saida(p, "latencia", "threads_e_condicao.csv"), _rotular(ex, lat["condicao"]))
    ex.csv(_saida(p, "latencia", "wilcoxon_nota.csv"), _rotular(ex, lat["wilcoxon"]))
    # ---- figuras
    import matplotlib.pyplot as plt

    fig = figura_cabeca(ctx, R_["cabeca_principal"], ex.legenda(
        f"E1, Interval e Lamp: diferenças de EER ({R_['escopo_principal']}), reject e pares em comum"))
    ex.figura(fig, _saida(p, "figuras", "fig_cabeca_a_cabeca.png"))
    plt.close(fig)
    fig = figura_latencia(ctx, lat["csv"], ex.legenda(f"E1: tempo total por ordem de medição, {TEXTO_III}"))
    ex.figura(fig, _saida(p, "figuras", "fig_latencia_por_ordem.png"))
    plt.close(fig)
    # ---- relatório e resumo
    ex.relatorio("E1: comparação entre sensores, variância entre modelos, seleção e latência (C14)", corpo,
                 nome=_saida(p, "raiz", "relatorio.md"))
    resumo = montar_resumo(ctx, R_, frases, contagem)
    ex.json(_saida(p, "raiz", "resumo.json"), resumo)
    return resumo


def montar_resumo(ctx: Contexto, R_: Mapping[str, Any], frases: Mapping[str, Any], contagem: Mapping[str, int]
                  ) -> dict[str, Any]:
    """Números principais de cada seção (para ``resumo.json`` e ``PROCEDENCIA.json``)."""
    def pick(rows, **kw):
        l = _linha(rows, **kw)
        return None if l is None else {"estimativa": l["estimativa"], "ic": [l["ic_inf"], l["ic_sup"]],
                                       "posicao": l["posicao_intervalo"]}

    cab = {b: {f"{s}|{lt}": pick(R_["cabeca_principal"], base=b, sistema=s, leitura=lt, metrica="eer")
               for s in (f"{A} − {B}", f"{R} − {B}") for lt in ("reject", "pares_em_comum")} for b in BASES}
    for b in BASES:
        cab[b]["openiris|omit_b"] = pick(R_["cabeca_principal"], base=b, sistema=B, leitura="omit_b", metrica="eer")
    var, lat = R_["var"], R_["lat"]
    return {
        "folds": ctx.folds, "folds_completos": ctx.completo, "n_sorteios": ctx.n_sorteios,
        "escopo_principal": R_["escopo_principal"], "controles_nao_conferidos": ctx.nao_conferidos,
        "cabeca_a_cabeca_eer": cab,
        "teto_auc_b": {t["base"]: {"auc_max": t["auc_max_b_reject"], "auc_b_reject": t["auc_b_reject"]}
                       for t in R_["teto"]["linhas"]},
        "centragem": [{"modelo": l["modelo"], "base": l["base"], "transformacao": l["transformacao"],
                       "classe": l["classe"]} for l in R_["centragem"]["leituras"]],
        "dispersao_eer": {f"{s}|{b}": var["disp"][(s, b, "eer")]["dp"] for (s, b, m) in var["disp"] if m == "eer"},
        "homogeneidade_eer": {qid: {"Q": h["Q"], "tau": h["tau"]} for (qid, m), h in var["hom"].items() if m == "eer"},
        "fold_como_unidade": {u: {"d_media": r["d_media"], "ic": [r["ic_inf"], r["ic_sup"]], "posicao": r["pos_t"]}
                              for u, r in var["fu"].items()},
        "regua": {l["item"]: l["marca"] for l in var["regua"]},
        "validacao_x_teste": R_.get("val_tab", {}),
        "latencia": {"G_cpu_todas": lat["gm"][("cnn_cpu", "todas")]["G"],
                     "ic_G_cpu_todas": [lat["gm"][("cnn_cpu", "todas")]["ic_inf"],
                                        lat["gm"][("cnn_cpu", "todas")]["ic_sup"]],
                     "a_mais_rapido": [lat["principal"]["n_a_mais_rapido"], lat["principal"]["n"]],
                     "r_no_maximo_em_todas": all(n["r_no_maximo_possivel"] for n in lat["wilcoxon"])},
        "contagem": contagem, "leituras": frases,
        "textos_fixos": {"i": TEXTO_I, "ii": TEXTO_II, "iii": TEXTO_III, "iv": TEXTO_IV, "v": TEXTO_V},
    }


# ============================================================================
# Linha de comando
# ============================================================================

def criar_parser():
    parser = comum.criar_parser(MODULO, DESCRICAO)
    parser.add_argument("--sorteios-rascunho", type=int, default=None,
                        help="só com --rascunho: número de sorteios da definição 5 (a execução oficial usa os 20)")
    return parser


def _resolver(p: Mapping[str, Any], cfg, args) -> tuple[list[int], int]:
    """Folds e número de sorteios; a execução oficial exige os cinco folds e os 20 sorteios."""
    todos = [int(k) for k in p["folds"]]
    rascunho = args.rascunho is not None
    if not rascunho and (args.folds or args.sorteios_rascunho is not None):
        raise comum.ErroComplementar("--folds e --sorteios-rascunho só são aceitos com --rascunho: a execução "
                                     "oficial usa os cinco folds e os 20 sorteios")
    if sorted(layout.folds(cfg)) != sorted(todos) or layout.n_folds(cfg) != len(todos):
        raise comum.ErroComplementar(f"o perfil não tem os folds {todos} da seção {MODULO}")
    folds = comum.folds_pedidos(cfg, args.folds) if args.folds else list(todos)
    fora = [k for k in folds if k not in todos]
    if fora:
        raise comum.ErroComplementar(f"folds fora da seção {MODULO}: {fora}")
    n = int(p["entre_sensores"]["centragem"]["n_sorteios"])
    if args.sorteios_rascunho is not None:
        if not (1 <= int(args.sorteios_rascunho) <= n):
            raise comum.ErroComplementar(f"--sorteios-rascunho deve ficar entre 1 e {n}")
        n = int(args.sorteios_rascunho)
    return sorted(dict.fromkeys(folds)), n


@cli_errors
def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada: ``--config``, ``--rascunho``, ``--folds`` e ``--sorteios-rascunho`` (estes dois só em rascunho)."""
    args = criar_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    p = comum.carregar_parametros(cfg, MODULO)
    folds, n_sorteios = _resolver(p, cfg, args)
    ex = comum.Execucao(cfg, MODULO, parametros=p, rascunho=args.rascunho)
    resumo = executar(ex, p, folds, n_sorteios)
    ex.finalizar({"folds": resumo["folds"], "n_sorteios": resumo["n_sorteios"],
                  "controles_nao_conferidos": resumo["controles_nao_conferidos"], "contagem": resumo["contagem"],
                  "cabeca_a_cabeca_eer": resumo["cabeca_a_cabeca_eer"]})
    print(f"[{ex.rotulo}] saídas em {ex.dir_saida}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
