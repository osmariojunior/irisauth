"""C08 — E1 e E2: robustez das decisões às escolhas em aberto, precisão, erro de Monte Carlo e ponto de operação do E2.

Análise COMPLEMENTAR e post hoc do bloco C08 (item M08) do plano
``docs/registros/plano_analises_complementares_20261119.md``. A especificação, que este módulo implementa
definição por definição, está em ``docs/registros/plano_analises_complementares_20261119/C08_decisao_robustez.md``
e os parâmetros na seção ``decisao_robustez`` de ``configs/complementar.yaml``. Tudo aqui é tabela de robustez e
descrição: nada decide, nenhum teste novo é criado e nenhuma decisão registrada em ``docs/protocolo.md`` muda.

Mapa das definições (o número está na docstring de cada função):

* 1 — convenções: :func:`decisao`, :func:`rotulo_da_decisao`, :func:`media_por_replica`, :func:`grade_de_margens`;
* 2 — vetores de réplicas: :class:`Vetor` e :func:`colecao_de_vetores`;
* 3 — grade de margem e nível: :func:`linhas_grade`, :func:`contagens_por_margem`;
* 4 — margem de virada, margem relativa e frações: :func:`margem_minima`;
* 5 — convenções de EER: :func:`convencoes_de_eer`, :func:`linha_convencao`;
* 6 — diagnóstico do E2: :func:`diagnostico_fold`, :func:`heterogeneidade`;
* 7 — curva de poder: :func:`poder`, :func:`distribuicao_da_contagem`, :func:`delta80`, :func:`grade_de_efeitos`;
* 8 — erro de Monte Carlo: :func:`intervalo_monte_carlo`, :func:`limite_no_quantil`;
* 9 — regras de combinação: :func:`linhas_regras`;
* 10 — histogramas do E2: :func:`niveis_inteiros`, :func:`indice_par`, :func:`histogramas`, :func:`massas`,
  :func:`metricas_da_replica`, :func:`replicas_protegidas`, :func:`multiplicidades_joint`;
* 11 — 10.000 réplicas: :func:`estatisticas_item_11`;
* 12 — pares em comum do E1: :func:`mascarar_pares_em_comum`, :func:`bootstrap_pares_em_comum`;
* 13 — ponto de operação: :func:`fnmr_em_fmr_igual`, :func:`ponto_de_operacao`;
* 14 — desfechos lado a lado e razões: :func:`razao_com_ic`, :func:`razao_agregada`;
* 15 — transferência do limiar: :class:`Contagens`, :func:`contagens_escores`, :func:`contagens_histograma`,
  :func:`taxas_por_replica`;
* 16 — robustez e multiverso: :func:`linhas_robustez_e1`, :func:`linhas_robustez_e2`, :func:`tabelas_robustez`;
* 17 — precisão: :func:`precisao`;
* 18 — fluxo de unidades: :func:`linha_fluxo`;
* 19 — hierarquia: :data:`HIERARQUIA` e :data:`DECLARACAO_MULTIPLICIDADE`;
* 20 — figuras: :func:`figura_nao_inferioridade`, :func:`figura_e2_limites`;
* 21 — BCa: :func:`matriz_jackknife`, :func:`influencias`, :func:`aceleracao`, :func:`bca`;
* leitura prevista: as funções ``frase_*``.

Fases dos controles de regressão (especificação, "Controles de regressão"): A (1, 2, 3, 6, 8 e 10) antes de
qualquer cálculo novo; B (4, 7 e 9) por fold, antes de gravar o artefato do fold; C (5 e 11) antes das réplicas
dos pares em comum e do jackknife. Nenhum CSV, JSON de resultado, relatório ou figura é gravado antes de as três
fases terminarem.

Execução oficial (cópia congelada, os cinco folds, álgebra linear com 2 threads)::

    VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 caffeinate -i nice -n 10 \\
        scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.complementar.decisao_robustez \\
        --config configs/full.yaml

Rascunho (``--folds`` só é aceito com ``--rascunho``). Com ``--folds`` os recálculos por fold (itens 10 a 15 e
21) só rodam nos folds pedidos, e tudo o que precisa dos cinco folds recalculados (agregados recalculados,
``joint`` do E2, 10.000 réplicas no agregado, BCa no agregado) fica de fora; as réplicas já gravadas (R1, R2 e
R4) são só lidas e entram sempre com os cinco folds, porque os controles da fase A as exigem::

    nice -n 10 .venv/bin/python -m irisauth.experiments.complementar.decisao_robustez --config configs/full.yaml \\
        --rascunho <pasta> --folds 0
"""
from __future__ import annotations

import json
import logging
import math
import os
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.config import load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common, e1_analysis
from irisauth.experiments.complementar import comum
from irisauth.metrics import biometric, bootstrap
from irisauth.metrics.bootstrap import Estimate, percentile_ci

MODULO = "decisao_robustez"
BLOCO = 8
DESCRICAO = ("E1 e E2: robustez das decisões às escolhas em aberto, precisão, erro de Monte Carlo e ponto de "
             "operação do E2 (C08)")
log = logging.getLogger("irisauth.experiments.complementar.decisao_robustez")

E1, E2 = "E1", "E2"
LEITURA_REJECT = "reject"
LEITURA_COMUM = "pares_em_comum"
LEITURA_E2 = "token_comprometido"
ESC_IND = "agregado_independent"
ESC_JOINT = "agregado_joint"
UNPROT, STOLEN, SECRET = "unprotected", "biohash_stolen", "biohash_secret"
CENARIOS = (STOLEN, SECRET)
CENARIO_DO_ARQUIVO = {STOLEN: "stolen", SECRET: "secret"}
CONVENCOES = ("interpolada", "eer_low", "eer_high", "ponto_medio")
CONV_ALTERNATIVAS = ("eer_low", "eer_high", "ponto_medio")
GRUPOS = ("a", "b", "diff")
NAO_CONFERIDO_C03 = "não conferido: saída de C03 ausente"

ROTULO_LEITURA = {LEITURA_REJECT: "reject", LEITURA_COMUM: "pares em comum", LEITURA_E2: "token comprometido"}
ROTULO_SISTEMA = {UNPROT: "não protegido (cosseno, sistema A)", STOLEN: "BioHash, token comprometido",
                  SECRET: "BioHash, token secreto"}
ROTULO_CONVENCAO = {"interpolada": "interpolada", "eer_low": "EER_low", "eer_high": "EER_high",
                    "ponto_medio": "ponto médio"}

# ---------------------------------------------------------------------------- textos fixos da especificação
# DESVIO DA ESPECIFICAÇÃO: a legenda do E2 em configs/complementar.yaml (rotulos.legenda_e2) é a forma curta da
# seção 5.2 do plano; a definição 1 da especificação fixa a forma longa, que é a usada aqui (o YAML não é editado).
LEGENDA_E2 = "A = protegido (token comprometido; ou secreto, descritivo), B = não protegido, δ = δ₂"
FRASE_FVC = ("EER_high é o extremo pessimista do intervalo FVC e EER_low o otimista; nenhum dos dois é convenção "
             "de estimativa pontual.")
FRASE_PONTO_MEDIO = "O uso do ponto médio no protocolo FVC não foi conferido na fonte."
FRASE_INDEPENDENCIA = ("Os cinco folds são tratados como independentes, condicionais aos modelos. Os folds "
                       "compartilham indivíduos de treino.")
FRASE_Q_PODER = "com cinco folds, Q tem pouco poder; o valor não demonstra homogeneidade"
FRASE_PODER_NATUREZA = "diagnóstico de desenho, post hoc"
FRASE_PRECISAO = ("Não houve cálculo prévio de tamanho de amostra; o projeto trocou a análise de poder a priori por "
                  "contagem de pares e largura do IC (docs/contexto/README.md, seção 7, linha 175 em 19/11/2026).")
FRASE_PRECISAO_RAZAO = ("A razão só compara a meia-largura com essa distância; se a margem fica dentro do "
                        "intervalo, isso se lê nos limites, porque o IC percentil não é simétrico.")
DECLARACAO_MULTIPLICIDADE = (
    "Há duas hipóteses confirmatórias, cada uma com nível unilateral de 2,5%: a do E1 tem um teste; a do E2 tem "
    "cinco testes por fold, sem regra de combinação e sem correção. Não há correção entre o E1 e o E2. As demais "
    "análises, inclusive as deste bloco, não têm correção para comparações múltiplas e não têm papel de decisão.")
AVISO_BCA = ("A EER não é estatística suave, sobretudo com o escore discreto do E2, e o BCa não tem garantia "
             "melhor de cobertura aqui.")
FRASE_MULTIVERSO = ("As combinações do multiverso não são equiprováveis nem independentes e não são contadas como "
                    "evidência.")
FRASE_REPRODUCAO = (
    "Isso confere, por outro caminho, a reamostragem do sistema protegido. A fórmula da EER e do limiar é a do "
    "projeto (irisauth.metrics.biometric), e o lado não protegido usa o mesmo código do projeto: nenhum dos dois é "
    "conferência independente, que é a do plano, seção 3")
FRASE_SECRETO = ("A FNMR do token secreto é idêntica à do token comprometido por construção (genuínos idênticos, "
                 "controle 4d); só a FMR difere.")
FRASE_UNPROT_TRANSF = "A linha não protegida é o sistema A do E1 nos limiares de model_meta.json."
FRASE_EQUIVALENCIA_C03 = ("É a mesma grandeza do limiar a priori de A (BIO-12, bloco e1_alcance), com a mesma "
                          "definição.")
FRASE_CICLO = ("A aceitação de genuínos do ciclo de vida (81,7%) é por transação, com outras imagens e tokens "
               "sorteados; não é recalculada aqui e não é comparada com a FNMR por comparação.")
FRASE_NAO_EXECUTADO = (
    "Partes não executadas nesta rodada (definição 22): (a) a simulação de cobertura e de erro tipo I do "
    "procedimento de decisão no desenho real (EST-6, COD-8), opcional e não especificada; (b) os cenários do E2 em "
    "interval_all e lamp_all, que exigem escores protegidos novos fora do Thousand. As duas só entram por adendo "
    "datado na seção 7 do plano, antes de qualquer cálculo.")
FRASE_HISTOGRAMAS_NATUREZA = ("As 10.000 réplicas são sensibilidade numérica e não produzem nova contagem oficial; "
                              "a contagem registrada continua a de 1.000 réplicas.")

HIERARQUIA: tuple[dict[str, str], ...] = (
    {"analise": "não inferioridade do E1 (média das diferenças de EER, reject, IC de 95% estratificado por fold, "
                "δ = 1 p.p.)",
     "papel": "confirmatória", "onde_especificada": "docs/protocolo.md, seções 9.2 e 9.3, item 2",
     "tem_teste": "sim", "nivel": "um teste unilateral a 2,5%"},
    {"analise": "decisões por fold do E1",
     "papel": "relatadas ao lado da principal, sem papel de decisão; Fold 1 (índice 0) em separado",
     "onde_especificada": "docs/protocolo.md, seção 9.3 (Fold 1: seção 9.3, item 6)",
     "tem_teste": "não (sem papel de decisão)", "nivel": ""},
    {"analise": "agregado joint do E1, pares em comum e as duas sensibilidades F16 (distância entre quadros; seleção "
                "entre todas as épocas)",
     "papel": "sensibilidades pré-especificadas", "onde_especificada": "docs/protocolo.md, seção 9.3",
     "tem_teste": "não (sem papel de decisão)", "nivel": ""},
    {"analise": "FNMR em FMR de 1% e 0,1%, curvas DET, estabilidade e degradação entre sensores",
     "papel": "descritivas pré-especificadas", "onde_especificada": "docs/protocolo.md, seções 9.1 e 9.4",
     "tem_teste": "não", "nivel": ""},
    {"analise": "AUC e ROC",
     "papel": "descritivas, executadas antes de entrar no protocolo (desvio de registro declarado na seção 16)",
     "onde_especificada": "docs/protocolo.md, seção 16", "tem_teste": "não", "nivel": ""},
    {"analise": "latência do E1",
     "papel": "comparação pré-especificada por Wilcoxon bilateral, fora das hipóteses de não inferioridade",
     "onde_especificada": "docs/protocolo.md, seção 9.5", "tem_teste": "sim (Wilcoxon bilateral)", "nivel": ""},
    {"analise": "variantes e ablações do E1", "papel": "exploratórias",
     "onde_especificada": "docs/protocolo.md, seção 16, e docs/variantes.md", "tem_teste": "não", "nivel": ""},
    {"analise": "hipótese do E2 por fold (token comprometido, δ₂ = 1 p.p.)", "papel": "confirmatória",
     "onde_especificada": "docs/protocolo.md, seção 10.3", "tem_teste": "sim",
     "nivel": "cinco testes unilaterais a 2,5%, sem regra de combinação"},
    {"analise": "agregados independent e joint do E2", "papel": "complementares",
     "onde_especificada": "docs/protocolo.md, seção 10.3", "tem_teste": "não", "nivel": ""},
    {"analise": "cenário de token secreto", "papel": "descritivo de dois fatores",
     "onde_especificada": "docs/protocolo.md, seção 10.2", "tem_teste": "não", "nivel": ""},
    {"analise": "FNMR em FMR fixa, DET e varredura de bits do E2", "papel": "descritivas",
     "onde_especificada": "docs/protocolo.md, seção 10.3", "tem_teste": "não", "nivel": ""},
    {"analise": "desvinculação, ciclo de vida, latência, gás e vazão", "papel": "descritivas",
     "onde_especificada": "docs/protocolo.md, seções 10.4 a 10.6", "tem_teste": "não", "nivel": ""},
    {"analise": "metas do E2", "papel": "propostas não ratificadas",
     "onde_especificada": "docs/protocolo.md, seção 10.8", "tem_teste": "não", "nivel": ""},
    {"analise": "E3 e experimento-ponte", "papel": "descritivos",
     "onde_especificada": "docs/protocolo.md, seção 11 e seção 16", "tem_teste": "não", "nivel": ""},
    {"analise": "análises deste plano", "papel": "complementares post hoc, sem teste",
     "onde_especificada": comum.PLANO, "tem_teste": "não", "nivel": ""},
)


# ============================================================================
# Utilidades e formatação (definição 1: unidades e arredondamento)
# ============================================================================

def _finito(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _nan() -> float:
    return float("nan")


def _pp(x: Any) -> float:
    """Fração -> pontos percentuais (1 p.p. = 0,01); NaN se ausente."""
    return 100.0 * float(x) if _finito(x) else _nan()


def fmt_pp(x: Any, casas: int = 3) -> str:
    """Definição 1: diferenças, limites e margens em p.p. com três casas (``x`` em fração)."""
    return common.fmt_num(100.0 * float(x), casas) if _finito(x) else common.MISSING


def fmt_pct(x: Any, casas: int = 2) -> str:
    """Definição 1: taxas em % com duas casas (a FMR realizada usa três)."""
    return common.fmt_pct(x, casas) if _finito(x) else common.MISSING


def fmt_num(x: Any, casas: int = 2) -> str:
    """Q, I² e poder com duas casas; frações de réplicas com três."""
    return common.fmt_num(x, casas) if _finito(x) else common.MISSING


def fmt_ic_pp(lo: Any, hi: Any) -> str:
    return f"[{fmt_pp(lo)}; {fmt_pp(hi)}]"


def fmt_alvo(alvo: float) -> str:
    """Alvo de FMR em percentual: 0,01 -> '1%', 0,001 -> '0,1%'."""
    texto = f"{100.0 * float(alvo):.4f}".rstrip("0").rstrip(".")
    return texto.replace(".", ",") + "%"


def chave_alvo(alvo: float) -> str:
    """Nome da chave de limiar dos JSON do projeto: ``fmr_0.01`` (``irisauth.models.scoring.fmr_key``)."""
    return f"fmr_{float(alvo):g}"


def nome_fmr_igual(alvo: float) -> str:
    """Nome da métrica da FNMR em FMR igual ao alvo (definições 13 e 14): ``fnmr_fmr_igual@0.01``."""
    return f"fnmr_fmr_igual@{float(alvo):g}"


def escopo_fold(fold: int) -> str:
    return f"fold{int(fold)}"


def fold_do_escopo(escopo: str) -> int | None:
    return int(escopo[4:]) if escopo.startswith("fold") and escopo[4:].isdigit() else None


def rotulo_escopo(escopo: str) -> str:
    """Folds 1 a 5 nos relatórios (``comum.rotulo_fold``); agregados pelo nome do modo."""
    k = fold_do_escopo(escopo)
    if k is not None:
        return comum.rotulo_fold(k)
    return {ESC_IND: "agregado (independent)", ESC_JOINT: "agregado (joint)", "folds": "folds"}.get(escopo, escopo)


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produto de matrizes sem os avisos espúrios do BLAS do macOS (como ``bootstrap._matmul``); exige resultado finito."""
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("produto de matrizes com resultado não finito")
    return out


def _finitas(x: Any) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x[np.isfinite(x)]


def desvio_padrao(x: Any) -> float:
    """SE = desvio padrão das réplicas finitas com ``ddof = 1`` (o ``std_error`` de ``Estimate.from_samples``)."""
    f = _finitas(x)
    return float(f.std(ddof=1)) if f.size > 1 else _nan()


# ============================================================================
# Definição 1 — convenções comuns
# ============================================================================

def decisao(lo: float, hi: float, delta: float, estimativa: float | None = None, nivel: float = 0.95) -> dict:
    """Definição 1: indicadores de ``noninferiority_decision`` (δ em fração) e rótulo de ``verdict_label``.

    ``non_inferior`` = ``hi < δ`` (estrita), ``superior`` = ``hi < 0``, ``inferior`` = ``lo > δ``; o rótulo segue a
    precedência inconclusivo > não inferior > A inferior a B por mais que δ > não demonstrada.
    """
    d = bootstrap.noninferiority_decision(hi, delta, ci_low=lo, estimate=estimativa, ci_level=nivel)
    d["verdict"] = e1_analysis.verdict_label(d)
    return d


def rotulo_da_decisao(d: Mapping[str, Any], leitura: str) -> str:
    """Definição 1: rótulo com o sufixo do projeto nos pares em comum do E1 (``e1_analysis._scoped_verdict``)."""
    return e1_analysis._scoped_verdict(dict(d), "common" if leitura == LEITURA_COMUM else "independent")


def media_por_replica(vetores: Sequence[Any]) -> np.ndarray:
    """Definição 1 (agregado ``independent``): réplica r = média das réplicas r dos folds, como em
    ``aggregate_repetitions`` (``numpy.vstack(...).mean(axis=0)``)."""
    return np.vstack([np.asarray(v, dtype=np.float64) for v in vetores]).mean(axis=0)


def grade_de_margens(inicio: int, fim: int, passo: int) -> list[tuple[int, float]]:
    """Definição 3: δᵢ = i/100 p.p., isto é, i/10.000 em fração, calculado a partir do inteiro i."""
    return [(int(i), int(i) / 10000.0) for i in range(int(inicio), int(fim) + 1, int(passo))]


# ============================================================================
# Definição 2 — vetores de réplicas
# ============================================================================

@dataclass
class Vetor:
    """Definição 2: réplicas da diferença de EER interpolada (fração) de um escopo, com a estimativa pontual.

    ``experimento``: E1 ou E2; ``leitura``: ``reject``, ``pares_em_comum`` ou ``token_comprometido``; ``escopo``:
    ``fold<k>``, ``agregado_independent`` ou ``agregado_joint``; ``replicas``: 1.000 ou 10.000; ``eer_ref``: EER
    pontual do comparador no mesmo escopo (definição 4); ``origem``: R1 a R6.
    """

    experimento: str
    leitura: str
    escopo: str
    replicas: int
    estimativa: float
    x: np.ndarray
    eer_ref: float = float("nan")
    origem: str = ""

    @property
    def chave(self) -> tuple[str, str, str, int]:
        return (self.experimento, self.leitura, self.escopo, int(self.replicas))

    def limites(self, nivel: float) -> tuple[float, float]:
        return percentile_ci(self.x, nivel)

    @property
    def n_validas(self) -> int:
        return int(np.isfinite(np.asarray(self.x, dtype=np.float64)).sum())


# ============================================================================
# Definições 3 e 4 — grade de margem, margem de virada e margem relativa
# ============================================================================

def linhas_grade(v: Vetor, nivel: float, grade: Sequence[tuple[int, float]]) -> list[dict]:
    """Definição 3: para cada δᵢ da grade, ``percentile_ci`` no nível e os indicadores e o rótulo da definição 1."""
    lo, hi = v.limites(nivel)
    linhas = []
    for i, delta in grade:
        d = decisao(lo, hi, delta, v.estimativa, nivel)
        linhas.append({
            "experimento": v.experimento, "leitura": v.leitura, "escopo": v.escopo, "nivel": float(nivel),
            "replicas": int(v.replicas), "delta_pp": int(i) / 100.0, "ci_low_pp": _pp(lo), "ci_high_pp": _pp(hi),
            "nao_inferior": bool(d["non_inferior"]), "superior": bool(d["superior"]), "inferior": bool(d["inferior"]),
            "rotulo": rotulo_da_decisao(d, v.leitura), "contagem_folds": None,
        })
    return linhas


def contagens_por_margem(limites_superiores: Sequence[float], grade: Sequence[tuple[int, float]]) -> dict[int, int]:
    """Definição 3 (E2): número de folds com ``non_inferior`` (limite superior < δᵢ) para cada inteiro i da grade."""
    lims = [float(h) for h in limites_superiores]
    return {int(i): int(sum(1 for h in lims if np.isfinite(h) and h < delta)) for i, delta in grade}


def faixas_da_contagem(grade: Sequence[tuple[int, float]], contagens: Mapping[int, int]) -> list[tuple[int, float, float]]:
    """Faixas contíguas da grade com a mesma contagem: ``(contagem, δ_inicial_pp, δ_final_pp)`` (leitura prevista)."""
    faixas: list[list] = []
    for i, _ in grade:
        n = int(contagens[int(i)])
        if faixas and faixas[-1][0] == n:
            faixas[-1][2] = int(i) / 100.0
        else:
            faixas.append([n, int(i) / 100.0, int(i) / 100.0])
    return [(int(a), float(b), float(c)) for a, b, c in faixas]


def margem_minima(v: Vetor, nivel: float, delta_registrada: float) -> dict:
    """Definição 4: margem de virada (``hi`` e ``lo``), distância à margem, frações de réplicas e margem relativa.

    ``frac_ge_delta`` e ``frac_le_delta`` descrevem a distribuição bootstrap; não são valor p. A margem relativa é
    ``δ_registrada / EER_ref``, descritiva.
    """
    lo, hi = v.limites(nivel)
    x = _finitas(v.x)
    n = x.size
    return {
        "experimento": v.experimento, "leitura": v.leitura, "escopo": v.escopo, "nivel": float(nivel),
        "replicas": int(v.replicas), "estimativa_pp": _pp(v.estimativa), "ci_low_pp": _pp(lo), "ci_high_pp": _pp(hi),
        "margem_virada_ni_pp": _pp(hi), "margem_virada_inferior_pp": _pp(lo),
        "distancia_limite_margem_pp": _pp(delta_registrada - hi),
        "frac_ge_delta": float((x >= delta_registrada).sum() / n) if n else _nan(),
        "frac_le_delta": float((x <= delta_registrada).sum() / n) if n else _nan(),
        "eer_ref": float(v.eer_ref),
        "margem_relativa": float(delta_registrada / v.eer_ref) if _finito(v.eer_ref) and v.eer_ref != 0 else _nan(),
    }


# ============================================================================
# Definição 5 — convenções de EER
# ============================================================================

def convencoes_de_eer(eer: float, eer_low: float, eer_high: float) -> dict[str, float]:
    """Definição 5: as quatro convenções (interpolada, extremos FVC e ponto médio = (eer_low + eer_high)/2)."""
    return {"interpolada": float(eer), "eer_low": float(eer_low), "eer_high": float(eer_high),
            "ponto_medio": (float(eer_low) + float(eer_high)) / 2.0}


def linha_convencao(experimento: str, leitura: str, escopo: str, convencao: str, aplicada_a: str, replicas: Any,
                    eer_a: float, eer_b: float, diferenca: float, diferenca_interpolada: float,
                    largura_a: float, largura_b: float, nivel: Any = None, lo: Any = None, hi: Any = None,
                    nao_inferior: Any = None) -> dict:
    """Definição 5: uma linha de ``convencoes_eer.csv``; ``deslocamento`` = Δᶜ − Δ^interpolada na estimativa pontual.

    DESVIO DA ESPECIFICAÇÃO (acréscimo de coluna): a lista de colunas de ``convencoes_eer.csv`` não tem o nível, mas
    o item 5 pede intervalos de 95% e de 90%; a coluna ``nivel`` distingue as duas linhas (vazia sem intervalo).
    """
    return {
        "experimento": experimento, "leitura": leitura, "escopo": escopo, "convencao": convencao,
        "aplicada_a": aplicada_a, "replicas": replicas, "nivel": nivel, "eer_a": float(eer_a), "eer_b": float(eer_b),
        "diferenca_pp": _pp(diferenca), "ci_low_pp": _pp(lo) if lo is not None else None,
        "ci_high_pp": _pp(hi) if hi is not None else None, "nao_inferior": nao_inferior,
        "largura_fvc_a_pp": _pp(largura_a), "largura_fvc_b_pp": _pp(largura_b),
        "deslocamento_pp": _pp(float(diferenca) - float(diferenca_interpolada)),
    }


# ============================================================================
# Definição 6 — diagnóstico de desenho do E2
# ============================================================================

def diagnostico_fold(theta: float, x: Any, delta2: float, nivel_bonferroni: float = 0.99) -> dict:
    """Definição 6, por fold: θ̂_k, SE_k (ddof = 1), limites superiores de 95%, 90% e Bonferroni, fração ≥ δ₂,
    z_k = (δ₂ − θ̂_k)/SE_k (distância em erros padrão, sem valor p) e meia-largura do IC de 95%."""
    f = _finitas(x)
    se = desvio_padrao(f)
    lo95, hi95 = percentile_ci(f, 0.95)
    return {
        "theta": float(theta), "se": se, "lim_sup_95": hi95, "lim_sup_90": percentile_ci(f, 0.90)[1],
        "lim_sup_bonferroni": percentile_ci(f, nivel_bonferroni)[1],
        "frac_ge_delta2": float((f >= delta2).sum() / f.size) if f.size else _nan(),
        "z": float((delta2 - theta) / se) if _finito(se) and se > 0 else _nan(),
        "meia_largura_95": (hi95 - lo95) / 2.0, "n_validas": int(f.size),
    }


def heterogeneidade(thetas: Sequence[float], ses: Sequence[float], graus_de_liberdade: int = 4) -> dict:
    """Definição 6: pesos 1/SE², efeito comum θ̄ e SE(θ̄), Q de Cochran com ``gl`` graus de liberdade, valor p de
    referência (``scipy.stats.chi2.sf``) e I² = max(0, (Q − gl)/Q). Descritivo: nenhum limiar de p é usado."""
    from scipy import stats

    t = np.asarray(thetas, dtype=np.float64)
    s = np.asarray(ses, dtype=np.float64)
    w = 1.0 / s ** 2
    tbar = float((w * t).sum() / w.sum())
    q = float((w * (t - tbar) ** 2).sum())
    gl = int(graus_de_liberdade)
    i2 = 0.0 if q <= gl else (q - gl) / q
    return {"pesos": w.tolist(), "efeito_comum": tbar, "se_efeito_comum": float(w.sum() ** -0.5), "Q": q,
            "graus_de_liberdade": gl, "p_referencia": float(stats.chi2.sf(q, gl)), "I2": float(max(0.0, i2))}


# ============================================================================
# Definição 7 — curva de poder (diagnóstico de desenho, post hoc)
# ============================================================================

def grade_de_efeitos(inicio_pp: float, fim_pp: float, passo_pp: float) -> list[tuple[float, float]]:
    """Definição 7: efeitos Δ = 0,50; 0,55; …; 1,00 p.p., construídos a partir de inteiros (centésimos de p.p.).
    Devolve ``(Δ_pp, Δ_fração)``."""
    a, b, p = (int(round(100 * float(v))) for v in (inicio_pp, fim_pp, passo_pp))
    return [(c / 100.0, c / 10000.0) for c in range(a, b + 1, p)]


def poder(delta2: float, efeito: float, se: float, z_alfa: float) -> float:
    """Definição 7: P(Δ) = Φ((δ₂ − Δ)/SE − z₀,₉₇₅), aproximação normal com SE do bootstrap."""
    from scipy import stats

    return float(stats.norm.cdf((float(delta2) - float(efeito)) / float(se) - float(z_alfa)))


def distribuicao_da_contagem(probabilidades: Sequence[float]) -> np.ndarray:
    """Definição 7: P(N = j), j = 0..n, por convolução exata de Bernoulli independentes."""
    dist = np.array([1.0])
    for p in probabilidades:
        dist = np.convolve(dist, np.array([1.0 - float(p), float(p)]))
    return dist


def delta80(delta: float, se: float, z_alfa: float, z_poder: float) -> float:
    """Definições 7 e 17: Δ₈₀ = δ − (z₀,₉₇₅ + z₀,₈₀)·SE."""
    return float(delta) - (float(z_alfa) + float(z_poder)) * float(se)


def quantis_normais(alfa_unilateral: float, poder_alvo: float) -> tuple[float, float]:
    """``(z₁₋α, z_poder)`` de ``scipy.stats.norm`` (z₀,₉₇₅ e z₀,₈₀ com os valores registrados)."""
    from scipy import stats

    return float(stats.norm.ppf(1.0 - float(alfa_unilateral))), float(stats.norm.ppf(float(poder_alvo)))


# ============================================================================
# Definição 8 — erro de Monte Carlo dos limites
# ============================================================================

def nivel_e_lado_do_quantil(q: float, niveis: Sequence[float], nivel_bonferroni: float) -> tuple[float, int]:
    """O nível de ``percentile_ci`` e o lado (0 inferior, 1 superior) que dão o limite no quantil ``q``.

    O limite é sempre calculado por ``percentile_ci`` (os quantis são (1 − nível)/2 e 1 − (1 − nível)/2 em ponto
    flutuante), para coincidir exatamente com os limites das outras tabelas.
    """
    for nivel in [*niveis, nivel_bonferroni]:
        a = (1.0 - float(nivel)) / 2.0
        if abs(float(q) - a) < 1e-9:
            return float(nivel), 0
        if abs(float(q) - (1.0 - a)) < 1e-9:
            return float(nivel), 1
    raise comum.ErroComplementar(f"quantil {q} não corresponde a nenhum nível de intervalo do bloco")


def limite_no_quantil(x: Any, q: float, niveis: Sequence[float] = (0.95, 0.90), nivel_bonferroni: float = 0.99) -> float:
    nivel, lado = nivel_e_lado_do_quantil(q, niveis, nivel_bonferroni)
    return percentile_ci(x, nivel)[lado]


def intervalo_monte_carlo(x: Any, q: float, delta: float, cobertura: float = 0.95,
                          niveis: Sequence[float] = (0.95, 0.90), nivel_bonferroni: float = 0.99) -> dict:
    """Definição 8: intervalo de Monte Carlo do limite no quantil ``q`` por estatísticas de ordem.

    Com n réplicas finitas ordenadas e B ~ Binomial(n, q): l = maior j em {1..n} com P(B ≤ j − 1) ≤ (1 − c)/2 e
    u = menor j com P(B ≤ j − 1) ≥ 1 − (1 − c)/2; o intervalo é [x₍ₗ₎; x₍ᵤ₎], com a cobertura
    P(B ≤ u − 1) − P(B ≤ l − 1). Se l ou u não existem, usa-se x₍₁₎ ou x₍ₙ₎ e ``no_extremo`` fica verdadeiro.
    ``margem_dentro`` = (x₍ₗ₎ ≤ δ ≤ x₍ᵤ₎). Determinístico, sem semente.
    """
    from scipy import stats

    f = np.sort(_finitas(x))
    n = int(f.size)
    if n == 0:
        return {"quantil": float(q), "limite": _nan(), "l": None, "u": None, "mc_inf": _nan(), "mc_sup": _nan(),
                "cobertura": _nan(), "no_extremo": True, "margem_dentro": False, "n": 0}
    a = (1.0 - float(cobertura)) / 2.0
    j = np.arange(1, n + 1)
    cdf = stats.binom.cdf(j - 1, n, float(q))
    cand_l = j[cdf <= a]
    cand_u = j[cdf >= 1.0 - a]
    no_extremo = cand_l.size == 0 or cand_u.size == 0
    l = int(cand_l.max()) if cand_l.size else 1
    u = int(cand_u.min()) if cand_u.size else n
    mc_inf, mc_sup = float(f[l - 1]), float(f[u - 1])
    cob = float(stats.binom.cdf(u - 1, n, float(q)) - stats.binom.cdf(l - 1, n, float(q)))
    return {"quantil": float(q), "limite": limite_no_quantil(f, q, niveis, nivel_bonferroni), "l": l, "u": u,
            "mc_inf": mc_inf, "mc_sup": mc_sup, "cobertura": cob, "no_extremo": bool(no_extremo),
            "margem_dentro": bool(mc_inf <= float(delta) <= mc_sup), "n": n}


# ============================================================================
# Definição 9 — regras de combinação dos folds do E2 (nenhuma é adotada; a escolha é a D4)
# ============================================================================

NI_TEXTO = e1_analysis.NON_INFERIOR_VERDICT
ND_TEXTO = e1_analysis.NOT_SHOWN_VERDICT
NI_ALGUM = "não inferior em algum fold"


def _todos(limites: Sequence[float], delta: float) -> str:
    return NI_TEXTO if all(np.isfinite(h) and h < delta for h in limites) else ND_TEXTO


def _algum(limites: Sequence[float], delta: float) -> str:
    return NI_ALGUM if any(np.isfinite(h) and h < delta for h in limites) else ND_TEXTO


def _contagem(limites: Sequence[float], delta: float) -> str:
    return f"{sum(1 for h in limites if np.isfinite(h) and h < delta)} de {len(limites)}"


def linhas_regras(folds: Mapping[int, Mapping[float, Mapping[str, float]]], agregado: Mapping[float, Mapping[str, float]] | None,
                  joint: Mapping[float, Mapping[str, float]] | None, replicas: int, delta: float,
                  q95: float = 0.975, q90: float = 0.95, qbonf: float = 0.995) -> list[dict]:
    """Definição 9: as três regras candidatas e a linha de contagem, com as conclusões nos extremos de MC.

    ``folds[k][q]`` e ``agregado[q]`` trazem ``limite``, ``mc_inf`` e ``mc_sup`` (definição 8) por quantil.
    "todos os folds": não inferior se os cinco limites de 95% ficam abaixo de δ₂ (margem de virada = maior limite);
    "agregado estratificado": limite de 95% do agregado ``independent`` (linha adicional com o ``joint``);
    "algum fold com Bonferroni": algum limite de quantil 0,995 abaixo de δ₂ (margem de virada = menor limite);
    "contagem": folds com limite de 95% (e de 90%) abaixo de δ₂ — não é regra e não tem taxa de erro definida.
    """
    ks = sorted(folds)
    linhas = []

    def linha(regra: str, qs: list[Mapping[str, float]], f, virada: float | None, observacao: str = "") -> dict:
        lim = [float(d["limite"]) for d in qs]
        inf = [float(d["mc_inf"]) for d in qs]
        sup = [float(d["mc_sup"]) for d in qs]
        c, ci, cs = f(lim, delta), f(inf, delta), f(sup, delta)
        return {"regra": regra, "replicas": int(replicas), "limites_usados": json.dumps([_pp(h) for h in lim]),
                "conclusao": c, "margem_virada_pp": _pp(virada) if virada is not None else None,
                "conclusao_limites_em_mc_inf": ci, "conclusao_limites_em_mc_sup": cs,
                "margem_dentro_ruido": bool(ci != cs), "observacao": observacao}

    q975 = [folds[k][q95] for k in ks]
    linhas.append(linha("todos os folds", q975, _todos, max(d["limite"] for d in q975),
                        "interseção-união; erro tipo I nominal da alegação global de 2,5%, sem correção"))
    if agregado is not None:
        linhas.append(linha("agregado estratificado", [agregado[q95]], _todos, agregado[q95]["limite"],
                            "agregado independent; estimanda = efeito médio, não o de cada fold"))
    if joint is not None:
        linhas.append(linha("agregado estratificado (joint)", [joint[q95]], _todos, joint[q95]["limite"],
                            "linha adicional com o agregado joint"))
    qb = [folds[k][qbonf] for k in ks]
    linhas.append(linha("algum fold com Bonferroni", qb, _algum, min(d["limite"] for d in qb),
                        "limite de quantil 0,995 (2,5%/5, unilateral)"))
    linhas.append(linha("contagem (95%)", q975, _contagem, None, "não é regra; sem taxa de erro definida"))
    linhas.append(linha("contagem (90%)", [folds[k][q90] for k in ks], _contagem, None,
                        "não é regra; sem taxa de erro definida"))
    return linhas


# ============================================================================
# Definição 10 — implementação por histogramas do E2
# ============================================================================

def niveis_inteiros(score: Any, fator: int) -> np.ndarray | None:
    """Definição 10 (controle 4b): j = fator × escore tem de ser inteiro exato de 0 a fator em todos os pares.

    Devolve os níveis (int64) ou ``None`` se algum produto não for inteiro exato (ou não for finito).
    """
    s = np.asarray(score, dtype=np.float64)
    j = s * float(fator)
    if j.size == 0 or not np.all(np.isfinite(j)):
        return None
    ji = np.rint(j)
    if not np.array_equal(ji, j) or ji.min() < 0 or ji.max() > fator:
        return None
    return ji.astype(np.int64)


def indice_par(lo: Any, hi: Any, n_subjects: int) -> np.ndarray:
    """Definição 10: p = lo·S − lo(lo + 1)/2 + (hi − lo − 1), a ordem de ``numpy.triu_indices(S, 1)``."""
    lo = np.asarray(lo, dtype=np.int64)
    hi = np.asarray(hi, dtype=np.int64)
    S = int(n_subjects)
    return lo * S - (lo * (lo + 1)) // 2 + (hi - lo - 1)


@dataclass
class Histogramas:
    """Definição 10: G[s, j] (genuínos do indivíduo s no nível j), I[p, j] (impostores do par de indivíduos p),
    níveis v_j = j/fator e a ordem dos pares de indivíduos (``numpy.triu_indices``)."""

    G: np.ndarray
    I: np.ndarray
    v: np.ndarray
    tri_a: np.ndarray
    tri_b: np.ndarray

    @property
    def n_subjects(self) -> int:
        return int(self.G.shape[0])


def histogramas(j: np.ndarray, label: Any, subj_a: Any, subj_b: Any, n_subjects: int, n_niveis: int,
                fator: int) -> Histogramas:
    """Definição 10: matrizes G (S × L) e I (S(S − 1)/2 × L) de contagens, em float64."""
    label = np.asarray(label)
    subj_a = np.asarray(subj_a, dtype=np.int64)
    subj_b = np.asarray(subj_b, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    S, L = int(n_subjects), int(n_niveis)
    gen = label == 1
    imp = label == 0
    if np.any(subj_a[gen] != subj_b[gen]) or np.any(subj_a[imp] == subj_b[imp]):
        raise comum.ErroComplementar("pares genuínos entre indivíduos diferentes ou impostores do mesmo indivíduo")
    G = np.bincount(subj_a[gen] * L + j[gen], minlength=S * L).reshape(S, L).astype(np.float64)
    sa, sb = subj_a[imp], subj_b[imp]
    p = indice_par(np.minimum(sa, sb), np.maximum(sa, sb), S)
    P = S * (S - 1) // 2
    I = np.bincount(p * L + j[imp], minlength=P * L).reshape(P, L).astype(np.float64)
    tri_a, tri_b = np.triu_indices(S, 1)
    return Histogramas(G=G, I=I, v=np.arange(L, dtype=np.float64) / float(fator), tri_a=tri_a, tri_b=tri_b)


def massas(H: Histogramas, M: Any) -> tuple[np.ndarray, np.ndarray]:
    """Definição 10: g_r = M_r·G e i_r = w_r·I, com w_r[p] = M_r[lo_p]·M_r[hi_p] (somas de inteiros exatas)."""
    Mf = np.ascontiguousarray(np.asarray(M, dtype=np.float64))
    g = _matmul(Mf, H.G)
    W = Mf[:, H.tri_a] * Mf[:, H.tri_b]
    i = _matmul(W, H.I)
    return g, i


def chaves_protegidas(alvos: Sequence[float]) -> list[str]:
    """Nomes das grandezas por réplica do sistema protegido (definições 10 e 13)."""
    out = ["eer", "eer_low", "eer_high"]
    for t in alvos:
        out += [bootstrap.fnmr_at_fmr_name(t), f"fmr_realizada@{float(t):g}", f"limiar@{float(t):g}",
                nome_fmr_igual(t)]
    return out


def metricas_da_replica(v: np.ndarray, g: np.ndarray, i: np.ndarray, alvos: Sequence[float]) -> dict[str, float]:
    """Definições 10 e 13: métricas de uma réplica pelas funções públicas de ``irisauth.metrics.biometric``.

    EER, eer_low e eer_high por ``eer_details(v, v, "reject", genuine_weights=g, impostor_weights=i)``; por alvo, o
    ponto conservador por ``threshold_at_fmr`` e a FNMR em FMR igual sobre a curva de ``error_rates``. Os níveis
    sem massa são descartados por ``_prepare_side``. Réplica sem massa genuína ou impostora vira NaN.
    """
    out = {k: _nan() for k in chaves_protegidas(alvos)}
    if not (float(np.sum(g)) > 0 and float(np.sum(i)) > 0):
        return out
    det = biometric.eer_details(v, v, "reject", genuine_weights=g, impostor_weights=i)
    out["eer"], out["eer_low"], out["eer_high"] = float(det["eer"]), float(det["eer_low"]), float(det["eer_high"])
    curva = biometric.error_rates(v, v, "reject", genuine_weights=g, impostor_weights=i)
    for t in alvos:
        ponto = biometric.threshold_at_fmr(v, v, float(t), "reject", genuine_weights=g, impostor_weights=i)
        fi = fnmr_em_fmr_igual(curva, ponto, float(t))
        out[bootstrap.fnmr_at_fmr_name(t)] = float(ponto["fnmr"])
        out[f"fmr_realizada@{float(t):g}"] = float(ponto["fmr"])
        out[f"limiar@{float(t):g}"] = float(ponto["threshold"])
        out[nome_fmr_igual(t)] = float(fi["fnmr_fmr_igual"])
    return out


def replicas_protegidas(H: Histogramas, M: Any, alvos: Sequence[float], bloco: int = 250) -> dict[str, np.ndarray]:
    """Definição 10: as grandezas do sistema protegido em cada réplica, em blocos de ``bloco`` réplicas."""
    M = np.asarray(M)
    R = int(M.shape[0])
    chaves = chaves_protegidas(alvos)
    out = {k: np.full(R, np.nan) for k in chaves}
    for s in range(0, R, int(bloco)):
        g, i = massas(H, M[s:s + int(bloco)])
        for r in range(g.shape[0]):
            m = metricas_da_replica(H.v, g[r], i[r], alvos)
            for k in chaves:
                out[k][s + r] = m[k]
    return out


def multiplicidades_joint(subjects_por_fold: Mapping[int, Any], n_boot: int, semente: int
                          ) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Definição 10 (``joint``): U = ``numpy.unique`` dos ``subjects`` dos folds como texto;
    Mj = ``draw_multiplicities(len(U), n_boot, semente)``; as colunas do fold k são ``searchsorted(U, subjects_k)``,
    como em ``e2_performance._joint`` (``paired_bootstrap_repetitions``)."""
    ids = {int(k): np.asarray(v).astype(str) for k, v in subjects_por_fold.items()}
    U = np.unique(np.concatenate([ids[k] for k in sorted(ids)]))
    Mj = bootstrap.draw_multiplicities(int(U.size), int(n_boot), int(semente))
    return U, Mj, {k: np.searchsorted(U, ids[k]) for k in sorted(ids)}


# ============================================================================
# Definição 11 — estatísticas com 10.000 réplicas (e as mesmas com 1.000)
# ============================================================================

def eer_na_convencao(a: Mapping[str, Any], convencao: str) -> Any:
    """EER do sistema protegido na convenção (definição 5): por réplica ou pontual."""
    if convencao == "interpolada":
        return a["eer"]
    if convencao == "ponto_medio":
        return (np.asarray(a["eer_low"], dtype=np.float64) + np.asarray(a["eer_high"], dtype=np.float64)) / 2.0
    return a[convencao]


def nomes_item_11(alvos: Sequence[float]) -> list[str]:
    return ([f"eer_{c}" for c in CONVENCOES] + [bootstrap.fnmr_at_fmr_name(t) for t in alvos]
            + [nome_fmr_igual(t) for t in alvos])


def estatisticas_item_11(a: Mapping[str, Any], b: Mapping[str, Any], alvos: Sequence[float]) -> dict[str, Any]:
    """Definição 11: ΔEER nas quatro convenções (só no protegido), ΔFNMR conservadora e ΔFNMR com o protegido em
    FMR igual e o não protegido conservador; tudo como protegido − não protegido (vale por réplica e no ponto)."""
    out = {}
    b_eer = np.asarray(b["eer"], dtype=np.float64)
    for c in CONVENCOES:
        out[f"eer_{c}"] = np.asarray(eer_na_convencao(a, c), dtype=np.float64) - b_eer
    for t in alvos:
        m = bootstrap.fnmr_at_fmr_name(t)
        out[m] = np.asarray(a[m], dtype=np.float64) - np.asarray(b[m], dtype=np.float64)
        out[nome_fmr_igual(t)] = np.asarray(a[nome_fmr_igual(t)], dtype=np.float64) - np.asarray(b[m], dtype=np.float64)
    return out


# ============================================================================
# Definição 12 — E1, pares em comum
# ============================================================================

def mascarar_pares_em_comum(a: Any, b: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Definição 12: ``missing = isnan(A) | isnan(B)``; a e b com NaN onde ``missing``, em float32."""
    a = np.asarray(a)
    b = np.asarray(b)
    missing = np.isnan(a) | np.isnan(b)
    return (np.where(missing, np.nan, a).astype(np.float32), np.where(missing, np.nan, b).astype(np.float32), missing)


def bootstrap_pares_em_comum(a32: np.ndarray, b32: np.ndarray, pares, semente: int, n_boot: int, nivel: float,
                             metricas: Sequence[str]) -> bootstrap.PairedBootstrapResult:
    """Definição 12: ``paired_bootstrap(..., nan_policy="omit")`` como em ``e1_analysis._analyse_pairset``."""
    return bootstrap.paired_bootstrap(a32, b32, pares.label, pares.subj_a, pares.subj_b, metrics=tuple(metricas),
                                      n_boot=int(n_boot), seed=int(semente), ci_level=float(nivel),
                                      nan_policy="omit", n_subjects=len(pares.subjects))


# ============================================================================
# Definição 13 — ponto de operação do E2
# ============================================================================

def fnmr_em_fmr_igual(curva: Mapping[str, np.ndarray], ponto: Mapping[str, float], alvo: float,
                      tolerancia: float = biometric.FMR_REL_TOL) -> dict[str, float]:
    """Definição 13: FNMR em FMR igual ao alvo por interpolação linear entre P₊ e o vizinho P₋.

    P₊ é o ponto conservador (``threshold_at_fmr``); P₋ é o ponto de ``error_rates`` imediatamente anterior a P₊
    na ordem crescente de limiar (FMR₋ > t). Se P₊ é o primeiro ponto, ou se FMR₊ ≥ t(1 − 1e-12), vale FNMR₊;
    senão λ = (t − FMR₊)/(FMR₋ − FMR₊) e FNMR_igual = FNMR₊ − λ(FNMR₊ − FNMR₋) (≤ FNMR₊).
    """
    thr = np.asarray(curva["thresholds"])
    fmr = np.asarray(curva["fmr"])
    fnmr = np.asarray(curva["fnmr"])
    t_mais = float(ponto["threshold"])
    out = {"limiar": t_mais, "fmr_realizada": float(ponto["fmr"]), "fnmr_conservadora": float(ponto["fnmr"]),
           "fmr_vizinho": _nan(), "fnmr_vizinho": _nan(), "lambda": _nan(), "fnmr_fmr_igual": _nan()}
    if not _finito(ponto["fmr"]):
        return out
    j = int(np.searchsorted(thr, t_mais, side="left"))
    if j >= thr.size or thr[j] != t_mais:
        raise comum.ErroComplementar(f"o limiar conservador {t_mais!r} não é ponto da curva de error_rates")
    fmr_p, fnmr_p = float(fmr[j]), float(fnmr[j])
    if j > 0:
        out["fmr_vizinho"], out["fnmr_vizinho"] = float(fmr[j - 1]), float(fnmr[j - 1])
    if j == 0 or fmr_p >= float(alvo) * (1.0 - float(tolerancia)):
        out["fnmr_fmr_igual"] = fnmr_p
        return out
    fmr_m, fnmr_m = out["fmr_vizinho"], out["fnmr_vizinho"]
    if not fmr_m > float(alvo):
        raise comum.ErroComplementar("vizinho do ponto conservador com FMR ≤ alvo (contraria a construção de P₊)")
    lam = (float(alvo) - fmr_p) / (fmr_m - fmr_p)
    out["lambda"] = lam
    out["fnmr_fmr_igual"] = fnmr_p - lam * (fnmr_p - fnmr_m)
    return out


def ponto_de_operacao(genuinos: Any, impostores: Any, alvo: float, curva: Mapping[str, np.ndarray] | None = None
                      ) -> dict[str, float]:
    """Definição 13 na amostra original: P₊ por ``threshold_at_fmr(genuínos, impostores, t, "reject")``, P₋ e a
    FNMR em FMR igual; ``desconto_discretizacao`` = FNMR conservadora − FNMR em FMR igual."""
    if curva is None:
        curva = biometric.error_rates(genuinos, impostores, "reject")
    ponto = biometric.threshold_at_fmr(genuinos, impostores, float(alvo), "reject")
    out = fnmr_em_fmr_igual(curva, ponto, float(alvo))
    out["desconto_discretizacao"] = out["fnmr_conservadora"] - out["fnmr_fmr_igual"]
    return out


# ============================================================================
# Definição 14 — razões protegido / não protegido
# ============================================================================

def razao_com_ic(est_a: float, est_b: float, rep_a: Any, rep_b: Any, nivel: float = 0.95) -> Estimate:
    """Definição 14 (fold): estimativa a/b das estimativas pontuais; réplica a_r/b_r; b_r = 0 vira NaN."""
    a = np.asarray(rep_a, dtype=np.float64)
    b = np.asarray(rep_b, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(b != 0, a / np.where(b != 0, b, 1.0), np.nan)
    est = float(est_a) / float(est_b) if float(est_b) != 0 else _nan()
    return Estimate.from_samples("razao", est, r, float(nivel))


def razao_agregada(ests_a: Sequence[float], ests_b: Sequence[float], reps_a: Sequence[Any], reps_b: Sequence[Any],
                   nivel: float = 0.95) -> Estimate:
    """Definição 14 (agregado): (média das estimativas a)/(média das b); réplica (média dos a_r)/(média dos b_r)."""
    return razao_com_ic(float(np.mean(ests_a)), float(np.mean(ests_b)), media_por_replica(reps_a),
                        media_por_replica(reps_b), nivel)


# ============================================================================
# Definição 15 — transferência do limiar da validação para o teste
# ============================================================================

@dataclass
class Contagens:
    """Definição 15: genuínos rejeitados e totais por indivíduo (R_g, N_g) e impostores aceitos e totais por par de
    indivíduos (A_i, N_i), num limiar fixo (aceita se escore ≥ t, comparação em float64)."""

    R_g: np.ndarray
    N_g: np.ndarray
    A_i: np.ndarray
    N_i: np.ndarray
    tri_a: np.ndarray
    tri_b: np.ndarray


def contagens_escores(score: Any, label: Any, subj_a: Any, subj_b: Any, n_subjects: int, t: float) -> Contagens:
    """Definição 15 (não protegido): contagens a partir dos escores; o float32 é convertido para float64 (exato) e t
    entra como lido do JSON. Política ``reject``: genuíno sem escore conta como rejeitado, impostor sem escore nunca
    é aceito."""
    s = np.asarray(score, dtype=np.float64)
    label = np.asarray(label)
    sa = np.asarray(subj_a, dtype=np.int64)
    sb = np.asarray(subj_b, dtype=np.int64)
    S = int(n_subjects)
    P = S * (S - 1) // 2
    with np.errstate(invalid="ignore"):
        aceito = s >= float(t)
    gen = label == 1
    imp = label == 0
    p = indice_par(np.minimum(sa[imp], sb[imp]), np.maximum(sa[imp], sb[imp]), S)
    tri_a, tri_b = np.triu_indices(S, 1)
    return Contagens(R_g=np.bincount(sa[gen & ~aceito], minlength=S).astype(np.float64),
                     N_g=np.bincount(sa[gen], minlength=S).astype(np.float64),
                     A_i=np.bincount(p[aceito[imp]], minlength=P).astype(np.float64),
                     N_i=np.bincount(p, minlength=P).astype(np.float64), tri_a=tri_a, tri_b=tri_b)


def contagens_histograma(H: Histogramas, t: float) -> Contagens:
    """Definição 15 (protegido): as contagens saem diretamente de G e I (níveis v_j ≥ t aceitos)."""
    aceito = H.v >= float(t)
    return Contagens(R_g=H.G[:, ~aceito].sum(axis=1), N_g=H.G.sum(axis=1), A_i=H.I[:, aceito].sum(axis=1),
                     N_i=H.I.sum(axis=1), tri_a=H.tri_a, tri_b=H.tri_b)


def taxas_por_replica(c: Contagens, M: Any, bloco: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Definição 15: FMR_r = (w_r·A_i)/(w_r·N_i) e FNMR_r = (M_r·R_g)/(M_r·N_g); denominador zero vira NaN."""
    M = np.asarray(M, dtype=np.float64)
    R = int(M.shape[0])
    fmr = np.full(R, np.nan)
    fnmr = np.full(R, np.nan)
    for s in range(0, R, int(bloco)):
        Mf = np.ascontiguousarray(M[s:s + int(bloco)])
        W = Mf[:, c.tri_a] * Mf[:, c.tri_b]
        num_i, den_i = _matmul(W, c.A_i), _matmul(W, c.N_i)
        num_g, den_g = _matmul(Mf, c.R_g), _matmul(Mf, c.N_g)
        with np.errstate(divide="ignore", invalid="ignore"):
            fmr[s:s + Mf.shape[0]] = np.where(den_i > 0, num_i / np.where(den_i > 0, den_i, 1.0), np.nan)
            fnmr[s:s + Mf.shape[0]] = np.where(den_g > 0, num_g / np.where(den_g > 0, den_g, 1.0), np.nan)
    return fmr, fnmr


# ============================================================================
# Definição 16 — o que cada opção aberta mudaria e multiverso
# ============================================================================

def _muda(registrada: str, alternativa: str) -> str:
    return "sim" if registrada != alternativa else "não"


def linhas_robustez_e1(r: Mapping[str, Any], delta_pp: float) -> list[dict]:
    """Definição 16 (E1): muda uma opção por vez a partir de ``independent``, ``reject``, IC de 95%, interpolada e δ.

    ``r`` traz o rótulo registrado, os rótulos da grade (95%), ``lo`` e ``hi`` registrados, os rótulos com 90%,
    com ``joint`` e nos pares em comum, e o deslocamento pontual de cada convenção alternativa (agregado).
    """
    reg = r["rotulo"]
    base = {"experimento": E1, "decisao_registrada": reg, "deslocamento_pp": None, "distancia_sup_pp": None,
            "distancia_inf_pp": None}
    linhas = []
    mudam = [(dpp, rot) for dpp, rot in r["grade"] if rot != reg]
    alternativa = ("nenhum valor da grade muda a decisão" if not mudam else
                   "muda com δ em " + ", ".join(f"{common.fmt_num(d, 2)}" for d, _ in mudam) + " p.p.")
    linhas.append({**base, "opcao": "margem", "valor_registrado": f"{common.fmt_num(delta_pp, 2)} p.p.",
                   "valor_alternativo": "grade de 0,01 a 2,00 p.p.", "escopo": ESC_IND,
                   "decisao_alternativa": f"{alternativa}; margem de virada {fmt_pp(r['hi'])} p.p.",
                   "muda": "sim" if mudam else "não"})
    linhas.append({**base, "opcao": "nível do IC", "valor_registrado": "95%", "valor_alternativo": "90%",
                   "escopo": ESC_IND, "decisao_alternativa": r["rotulo_90"], "muda": _muda(reg, r["rotulo_90"])})
    if r.get("rotulo_joint") is not None:
        linhas.append({**base, "opcao": "agregação", "valor_registrado": "independent", "valor_alternativo": "joint",
                       "escopo": ESC_JOINT, "decisao_alternativa": r["rotulo_joint"],
                       "muda": _muda(reg, r["rotulo_joint"])})
    if r.get("rotulo_comum") is not None:
        linhas.append({**base, "opcao": "leitura (D1)", "valor_registrado": "reject", "valor_alternativo": "pares em comum",
                       "escopo": ESC_IND, "decisao_alternativa": r["rotulo_comum"],
                       "muda": "sim" if r["rotulo_comum_base"] != reg else "não"})
    for c in CONV_ALTERNATIVAS:
        linhas.append({**base, "opcao": "convenção de EER", "valor_registrado": "interpolada",
                       "valor_alternativo": ROTULO_CONVENCAO[c], "escopo": ESC_IND, "decisao_alternativa": "sem IC",
                       "muda": "sem IC", "deslocamento_pp": _pp(r["deslocamentos"][c]),
                       "distancia_sup_pp": _pp(r["delta"] - r["hi"]), "distancia_inf_pp": _pp(r["lo"] - r["delta"])})
    return linhas


def linhas_robustez_e2(r: Mapping[str, Any], delta_pp: float) -> list[dict]:
    """Definição 16 (E2): decisão registrada "sem regra de combinação; contagem m de 5".

    DESVIO DA ESPECIFICAÇÃO (leitura de texto que não define a coluna): nas linhas das regras de combinação,
    ``muda`` = "sim" quando a regra leva a uma conclusão que o estado registrado não sustenta (alegação global de
    não inferioridade, ou nenhum fold não inferior onde o registro tem algum) e "não" caso contrário. Na linha da
    agregação ``joint``, a decisão comparada é a do agregado ``independent`` (a opção é "para o agregado").
    """
    m = int(r["contagem"])
    n_folds = int(r["n_folds"])
    reg = f"sem regra de combinação; contagem {m} de {n_folds}"
    base = {"experimento": E2, "decisao_registrada": reg, "deslocamento_pp": None, "distancia_sup_pp": None,
            "distancia_inf_pp": None}
    linhas = []
    outras = [(n, a, b) for n, a, b in r["faixas"] if n != m]
    alt = ("nenhum valor da grade muda a contagem" if not outras else
           "; ".join(f"contagem {n} de {n_folds} com δ₂ de {common.fmt_num(a, 2)} a {common.fmt_num(b, 2)} p.p."
                     for n, a, b in outras))
    linhas.append({**base, "opcao": "margem", "valor_registrado": f"{common.fmt_num(delta_pp, 2)} p.p.",
                   "valor_alternativo": "grade de 0,01 a 2,00 p.p.", "escopo": "folds", "decisao_alternativa": alt,
                   "muda": "sim" if outras else "não"})
    n90 = int(r["contagem_90"])
    linhas.append({**base, "opcao": "nível do IC", "valor_registrado": "95%", "valor_alternativo": "90%",
                   "escopo": "folds", "decisao_alternativa": f"contagem {n90} de {n_folds}", "muda": _muda(str(m), str(n90))})
    for c in CONV_ALTERNATIVAS:
        if c in r["contagem_convencao"]:
            nc = int(r["contagem_convencao"][c])
            linhas.append({**base, "opcao": "convenção de EER (só no protegido, com IC)", "valor_registrado": "interpolada",
                           "valor_alternativo": ROTULO_CONVENCAO[c], "escopo": "folds",
                           "decisao_alternativa": f"contagem {nc} de {n_folds}", "muda": _muda(str(m), str(nc))})
    if r.get("contagem_10000") is not None:
        n10 = int(r["contagem_10000"])
        linhas.append({**base, "opcao": "número de réplicas", "valor_registrado": "1.000", "valor_alternativo": "10.000",
                       "escopo": "folds", "decisao_alternativa": f"contagem {n10} de {n_folds}",
                       "muda": _muda(str(m), str(n10))})
    for regra, conclusao in r["regras"].items():
        if regra == "agregado estratificado":
            muda = "sim" if conclusao == NI_TEXTO else "não"
        elif regra == "todos os folds":
            muda = "sim" if conclusao == NI_TEXTO else "não"
        else:  # algum fold com Bonferroni
            muda = "sim" if (conclusao == NI_ALGUM) != (m > 0) else "não"
        linhas.append({**base, "opcao": "regra de combinação (D4)", "valor_registrado": "nenhuma",
                       "valor_alternativo": regra, "escopo": "folds" if regra != "agregado estratificado" else ESC_IND,
                       "decisao_alternativa": conclusao, "muda": muda})
    if r.get("rotulo_joint") is not None:
        reg_agr = f"agregado independent: {r['rotulo_independent']}"
        linhas.append({**base, "opcao": "agregação (para o agregado)", "valor_registrado": "independent",
                       "valor_alternativo": "joint", "escopo": ESC_JOINT, "decisao_registrada": reg_agr,
                       "decisao_alternativa": f"agregado joint: {r['rotulo_joint']}",
                       "muda": _muda(r["rotulo_independent"], r["rotulo_joint"])})
    return linhas


# ============================================================================
# Definição 17 — precisão
# ============================================================================

def precisao(v: Vetor, delta: float, z_alfa: float, z_poder: float) -> dict:
    """Definição 17: estimativa, SE (ddof = 1), meia-largura do IC de 95%, distâncias à margem, distância em erros
    padrão, razão meia-largura/|δ − θ̂| e Δ₈₀ com o SE da própria linha."""
    lo, hi = v.limites(0.95)
    se = desvio_padrao(v.x)
    d = float(delta) - float(v.estimativa)
    meia = (hi - lo) / 2.0
    return {"experimento": v.experimento, "leitura": v.leitura, "escopo": v.escopo, "replicas": int(v.replicas),
            "estimativa_pp": _pp(v.estimativa), "se_pp": _pp(se), "meia_largura_ic95_pp": _pp(meia),
            "dist_estimativa_margem_pp": _pp(d), "dist_limite_sup_margem_pp": _pp(float(delta) - hi),
            "dist_limite_inf_margem_pp": _pp(lo - float(delta)),
            "distancia_em_ep": d / se if _finito(se) and se > 0 else _nan(),
            "razao_meia_largura_distancia": meia / abs(d) if d != 0 else _nan(),
            "delta80_pp": _pp(delta80(delta, se, z_alfa, z_poder))}


# ============================================================================
# Definição 18 — fluxo de unidades
# ============================================================================

def linha_fluxo(fold: Any, meta: Mapping[str, Any], n_individuos: int, n_imagens: int, falhas_a: Mapping[str, Any],
                falhas_b: Mapping[str, Any], n_gen_comum: int, n_imp_comum: int, e2_n_genuine: int,
                e2_n_impostor: int, e2_n_nan: int) -> dict:
    """Definição 18: uma linha por fold, só com metadados publicados (nenhuma estatística de escore)."""
    n_gen, n_imp = int(meta["n_genuine"]), int(meta["n_impostor"])
    return {
        "fold": fold, "fold_relatorio": comum.rotulo_fold(int(fold)) if fold is not None else "total",
        "individuos": int(n_individuos), "classes": int(meta["n_classes"]), "imagens": int(n_imagens),
        "pares_genuinos_previstos": n_gen + int(meta["n_genuine_identical_excluded"]),
        "genuinos_identicos_excluidos": int(meta["n_genuine_identical_excluded"]),
        "pares_genuinos": n_gen, "pares_impostores": n_imp,
        "impostores_disponiveis": int(meta["n_impostor_available"]),
        "impostores_identicos_excluidos": int(meta["n_impostor_identical_excluded"]),
        "imagens_sem_template_a": int(falhas_a["n_images_without_template"]),
        "imagens_sem_template_b": int(falhas_b["n_images_without_template"]),
        "genuinos_sem_comparacao_b": int(falhas_b["n_genuine_not_compared"]),
        "impostores_sem_comparacao_b": int(falhas_b["n_impostor_not_compared"]),
        "e1_reject_genuinos": n_gen, "e1_reject_impostores": n_imp,
        "e1_pares_em_comum_genuinos": int(n_gen_comum), "e1_pares_em_comum_impostores": int(n_imp_comum),
        "e2_genuinos": int(e2_n_genuine), "e2_impostores": int(e2_n_impostor), "e2_pares_sem_escore": int(e2_n_nan),
    }


def linha_fluxo_total(linhas: Sequence[Mapping[str, Any]]) -> dict:
    """Definição 18: linha de total (somas)."""
    out: dict[str, Any] = {"fold": None, "fold_relatorio": "total"}
    for chave in linhas[0]:
        if chave in ("fold", "fold_relatorio"):
            continue
        out[chave] = int(sum(int(l[chave]) for l in linhas))
    return out


# ============================================================================
# Definição 21 — intervalo BCa (sensibilidade)
# ============================================================================

def matriz_jackknife(n: int) -> np.ndarray:
    """Definição 21: J = matriz n × n de uns com zero na diagonal (réplica i = indivíduo i removido)."""
    return np.ones((int(n), int(n)), dtype=np.float64) - np.eye(int(n))


def influencias(theta_i: Any) -> np.ndarray:
    """Definição 21: u_i = (n − 1)(θ̄₍.₎ − θ₍ᵢ₎), com θ̄₍.₎ e n do próprio fold."""
    t = np.asarray(theta_i, dtype=np.float64)
    return (t.size - 1) * (t.mean() - t)


def aceleracao(u: Any) -> float:
    """Definição 21: a = Σu³ / (6(Σu²)^(3/2)).

    DESVIO DA ESPECIFICAÇÃO (caso de borda não previsto): com Σu² = 0 a aceleração é indefinida e a linha fica
    "sem BCa".
    """
    u = np.asarray(u, dtype=np.float64)
    s2 = float((u ** 2).sum())
    return float((u ** 3).sum() / (6.0 * s2 ** 1.5)) if s2 > 0 else _nan()


def bca(replicas: Any, estimativa: float, u: Any, theta_i_finitos: bool, nivel: float, delta: float,
        leitura: str) -> dict:
    """Definição 21: limites BCa no nível L e comparação com o percentil.

    p₀ = (#{θ*_r < θ̂} + 0,5·#{θ*_r = θ̂})/n_válidas, z₀ = Φ⁻¹(p₀); αⱼ = Φ(z₀ + (z₀ + zⱼ)/(1 − a(z₀ + zⱼ))); os
    limites são ``numpy.quantile`` das réplicas finitas em α_inf e α_sup (interpolação linear). Sem BCa se p₀ for
    0 ou 1 ou se algum θ₍ᵢ₎ não for finito. ``no_extremo``: α fora de [1/n, 1 − 1/n].
    """
    from scipy import stats

    x = _finitas(replicas)
    n = int(x.size)
    plo, phi = percentile_ci(x, nivel)
    dp = decisao(plo, phi, delta, estimativa, nivel)
    out = {"nivel": float(nivel), "replicas_validas": n, "z0": _nan(), "aceleracao": _nan(), "alfa_inf": _nan(),
           "alfa_sup": _nan(), "no_extremo": None, "bca_low_pp": _nan(), "bca_high_pp": _nan(),
           "percentil_low_pp": _pp(plo), "percentil_high_pp": _pp(phi), "decisao_bca": None,
           "decisao_percentil": rotulo_da_decisao(dp, leitura), "igual": None, "situacao": "BCa"}
    if not theta_i_finitos:
        out["situacao"] = "sem BCa: algum θ₍ᵢ₎ não é finito"
        return out
    p0 = (float((x < estimativa).sum()) + 0.5 * float((x == estimativa).sum())) / n if n else _nan()
    a = aceleracao(u)
    if not (0.0 < p0 < 1.0):
        out["situacao"] = "sem BCa: p₀ igual a 0 ou 1"
        return out
    if not _finito(a):
        out["situacao"] = "sem BCa: aceleração indefinida"
        return out
    z0 = float(stats.norm.ppf(p0))
    zs = (float(stats.norm.ppf((1.0 - nivel) / 2.0)), float(stats.norm.ppf(1.0 - (1.0 - nivel) / 2.0)))
    alfas = [float(stats.norm.cdf(z0 + (z0 + z) / (1.0 - a * (z0 + z)))) for z in zs]
    lo, hi = (float(v) for v in np.quantile(x, alfas))
    db = decisao(lo, hi, delta, estimativa, nivel)
    out.update(z0=z0, aceleracao=a, alfa_inf=alfas[0], alfa_sup=alfas[1],
               no_extremo=bool(any(al < 1.0 / n or al > 1.0 - 1.0 / n for al in alfas)),
               bca_low_pp=_pp(lo), bca_high_pp=_pp(hi), decisao_bca=rotulo_da_decisao(db, leitura))
    out["igual"] = bool(out["decisao_bca"] == out["decisao_percentil"])
    return out


# ============================================================================
# Leitura prevista (textos da especificação, preenchidos com os números)
# ============================================================================

def _num_pp(x_pp: float) -> str:
    """Valor já em p.p. (margem registrada), sem zeros à direita: 1.0 -> '1'."""
    return f"{float(x_pp):g}".replace(".", ",")


def frase_margem_e1(nome: str, rotulo: str, lo: float, hi: float, margem_relativa: float, delta_pp: float) -> str:
    """Leitura prevista, "Margem (E1, em cada leitura)"."""
    t = (f"{nome}: com a margem registrada de {_num_pp(delta_pp)} p.p., a decisão é \"{rotulo}\". Ela seria "
         f"'não inferior' para qualquer margem acima de {fmt_pp(hi)} p.p. e não seria para margens iguais ou menores.")
    if hi < 0:
        t += " A decisão é a mesma para toda margem positiva."
    if lo > 0:
        t += f" O rótulo 'A inferior a B por mais que δ' vale para margens abaixo de {fmt_pp(lo)} p.p."
    t += f" A margem equivale a {fmt_num(margem_relativa, 2)} vezes o EER do comparador neste escopo."
    return t


def frase_margem_e2(m: int, n_folds: int, faixas: Sequence[tuple[int, float, float]], hi_agr: float | None,
                    delta_pp: float) -> str:
    """Leitura prevista, "Margem (E2)": uma frase por faixa da grade em que a contagem muda."""
    partes = [f"Com δ₂ = {_num_pp(delta_pp)} p.p., {m} folds de {n_folds} têm limite superior abaixo da margem"]
    for n, a, b in faixas:
        if n != m:
            partes.append(f"a contagem seria {n} com δ₂ entre {common.fmt_num(a, 3)} e {common.fmt_num(b, 3)} p.p.")
    t = "; ".join(partes)
    t += "" if t.endswith(".") else "."
    if hi_agr is not None:
        t += f" O limite superior do agregado ficaria abaixo da margem para δ₂ acima de {fmt_pp(hi_agr)} p.p."
    return t


def frase_nivel(e1_igual: bool, m: int, n: int) -> str:
    """Leitura prevista, "Nível"."""
    e2 = f"passa de {m} para {n} folds" if n != m else f"fica em {m}"
    return (f"Com IC de 90% (teste unilateral a 5%), a decisão do E1 é {'igual à' if e1_igual else 'diferente da'} "
            f"registrada e a contagem do E2 {e2}. O nível registrado é 95%; a escolha é o item 4 da seção 15 (D2).")


def frase_convencao_e2(convencao: str, n_c: int, m: int, w: float, n_folds: int) -> str:
    """Leitura prevista, "Convenção de EER, E2" (``w`` = largura FVC do não protegido, máximo entre os folds)."""
    return (f"Aplicando ao sistema protegido a convenção {ROTULO_CONVENCAO[convencao]}, {n_c} folds de {n_folds} ficam "
            f"com limite superior abaixo de δ₂ (contra {m} com a interpolada). Aplicada também ao não protegido, a "
            f"estimativa pontual mudaria no máximo {fmt_pp(w)} p.p., a largura FVC do não protegido.")


def frase_convencao_e1(nome: str, s: float, dist_sup: float, dist_inf: float) -> str:
    """Leitura prevista, "Convenção de EER, E1" (sem concluir sobre a decisão nas outras convenções)."""
    return (f"{nome}: a troca de convenção desloca a estimativa pontual em no máximo {fmt_pp(s)} p.p.; as distâncias "
            f"entre os limites do IC registrado e a margem são {fmt_pp(dist_sup)} p.p. (superior) e {fmt_pp(dist_inf)} "
            f"p.p. (inferior); o IC nas convenções alternativas não foi calculado.")


def frase_mc(nome: str, lado: str, limite: float, mc_inf: float, mc_sup: float, dentro: bool, margem: str,
             replicas: int = 1000) -> str:
    """Leitura prevista, "Erro de Monte Carlo" (por fold; também para o limite inferior dos pares em comum)."""
    n = common.fmt_int(replicas)
    t = (f"{nome}: o limite {lado} de 95% é {fmt_pp(limite)} p.p., com intervalo de Monte Carlo "
         f"[{fmt_pp(mc_inf)}; {fmt_pp(mc_sup)}] para {n} réplicas; {margem} fica {'dentro' if dentro else 'fora'} dele.")
    if dentro:
        t += f" Com {n} réplicas não está determinado de que lado de {margem} o limite cai."
    return t


def frase_mc_10000(limite: float, mc_inf: float, mc_sup: float, dentro: bool, delta: float) -> str:
    """Leitura prevista, "Erro de Monte Carlo" com 10.000 réplicas (sensibilidade numérica)."""
    if dentro:
        t = "Mesmo com 10.000 réplicas, não está determinado de que lado de δ₂ o limite cai."
    else:
        lado = "abaixo" if limite < delta else "acima"
        t = (f"Com 10.000 réplicas, sensibilidade numérica, o limite é {fmt_pp(limite)} "
             f"[{fmt_pp(mc_inf)}; {fmt_pp(mc_sup)}] e fica {lado} de δ₂.")
    return t + " A contagem registrada continua a de 1.000 réplicas."


def frase_fracao(nome: str, f: float) -> str:
    """Leitura prevista, "Frações de réplicas" (nenhuma comparação com 0,025)."""
    return (f"{nome}: a fração de réplicas com diferença ≥ δ₂ é {fmt_num(f, 3)}; ela descreve a distribuição bootstrap "
            f"e não é valor p.")


def frase_homogeneidade(q: float, p: float, i2: float, gl: int) -> str:
    """Leitura prevista, "Homogeneidade" (nenhuma frase usa limiar de p)."""
    t = f"Q = {fmt_num(q, 2)} com {gl} graus de liberdade (p de referência {fmt_num(p, 2)}; I² = {fmt_num(100 * i2, 2)}%)."
    if q <= gl:
        t += " A dispersão das cinco diferenças é da ordem da esperada pela amostragem de indivíduos."
    else:
        t += f" Há dispersão além da amostral, com I² = {fmt_num(100 * i2, 2)}%."
    return t + " Com cinco folds, Q tem pouco poder; o valor não demonstra homogeneidade."


def frase_poder(d80_min: float, d80_max: float, d80_agr: float | None, e_max_efeito: float, e_min_efeito: float,
                p5_max_efeito: float, p5_min_efeito: float, efeito_min_pp: float, efeito_max_pp: float) -> str:
    """Leitura prevista, "Poder" (nenhum ponto da grade é destacado)."""
    agr = f"; o agregado, com {fmt_pp(d80_agr)} p.p." if d80_agr is not None else "."
    return (f"Com os erros padrão observados, cada fold teria 80% de chance de ficar abaixo de δ₂ só se o efeito "
            f"verdadeiro fosse de no máximo {fmt_pp(d80_min)} a {fmt_pp(d80_max)} p.p.{agr} Sob um efeito comum entre "
            f"{common.fmt_num(efeito_min_pp, 2)} e {common.fmt_num(efeito_max_pp, 2)} p.p., a contagem esperada de "
            f"folds abaixo da margem vai de {fmt_num(e_max_efeito, 2)} a {fmt_num(e_min_efeito, 2)}, e a probabilidade "
            f"de todos os cinco, de {fmt_num(p5_max_efeito, 2)} a {fmt_num(p5_min_efeito, 2)}.")


def frase_regras(conclusoes: Mapping[str, str], ruido: Mapping[str, bool], depende_replicas: Mapping[str, bool]) -> str:
    """Leitura prevista, "Regras"."""
    t = (f"Sob 'todos os folds', a conclusão seria {conclusoes.get('todos os folds', common.MISSING)}; sob 'agregado "
         f"estratificado', {conclusoes.get('agregado estratificado', common.MISSING)}; sob 'algum fold com "
         f"Bonferroni', {conclusoes.get('algum fold com Bonferroni', common.MISSING)}. O protocolo não adotou nenhuma; "
         f"a escolha é a D4.")
    for regra in ("todos os folds", "agregado estratificado", "algum fold com Bonferroni"):
        if ruido.get(regra):
            t += (f" Em '{regra}': com os limites nos extremos dos seus intervalos de Monte Carlo, a conclusão desta "
                  f"regra muda.")
        if depende_replicas.get(regra):
            t += f" Em '{regra}': a conclusão desta regra depende do número de réplicas."
    return t


def frase_reproducao(diferenca_maxima: float, agregados: bool, replicas: int = 1000) -> str:
    """Leitura prevista, "Reprodução por histogramas" (quando os controles passam)."""
    d = f"{diferenca_maxima:.1e}".replace(".", ",")
    agr = (" e as estimativas, limites, erros padrão e médias dos dois agregados" if agregados else
           " (os agregados não foram recalculados neste rascunho com folds parciais)")
    return (f"O cálculo por histogramas reproduz as {common.fmt_int(replicas)} réplicas registradas de cada fold "
            f"(diferença máxima {d}){agr}. {FRASE_REPRODUCAO}.")


def frase_ponto_operacao(prot: Mapping[float, Sequence[float]], unprot: Sequence[float], media_igual: Mapping[float, float],
                         media_tabelada: Mapping[float, float], coincide: Mapping[float, bool]) -> list[str]:
    """Leitura prevista, "Ponto de operação" (``prot[t]`` = FMR realizadas do protegido por fold; ``unprot`` = as do
    não protegido no alvo de 0,1%)."""
    a1, a2 = 0.001, 0.01
    frases = [(f"No limiar conservador, a FMR realizada do sistema protegido foi de {fmt_pct(min(prot[a1]), 3)} a "
               f"{fmt_pct(max(prot[a1]), 3)}% para o alvo de 0,1% (de {fmt_pct(min(prot[a2]), 3)} a "
               f"{fmt_pct(max(prot[a2]), 3)}% para 1%); a do não protegido, de {fmt_pct(min(unprot), 3)} a "
               f"{fmt_pct(max(unprot), 3)}%.")]
    for t in (a1, a2):
        if coincide[t]:
            frases.append(f"No alvo de {fmt_alvo(t)}: a FNMR em FMR igual coincide com a tabelada.")
        else:
            g, h = media_igual[t], media_tabelada[t]
            frases.append(f"No alvo de {fmt_alvo(t)}: em FMR igual ao alvo, a FNMR protegida é {fmt_pct(g)}% em média, "
                          f"contra {fmt_pct(h)}% tabelada; o desconto de discretização (FNMR tabelada − FNMR em FMR "
                          f"igual) é de {fmt_pp(h - g)} p.p.")
    return frases


def frase_desfechos(t: float, r: Estimate, d: Mapping[str, float], d2: Estimate, r_eer: Estimate) -> str:
    """Leitura prevista, "Desfechos lado a lado" (sem juízo de aceitabilidade)."""
    return (f"Em FMR = {fmt_alvo(t)}, a FNMR com token comprometido é {fmt_num(r.estimate, 2)} vezes a do não "
            f"protegido [{fmt_num(r.ci_low, 2)}; {fmt_num(r.ci_high, 2)}]; a diferença é de {fmt_pp(d['estimate'])} p.p. "
            f"{fmt_ic_pp(d['ci_low'], d['ci_high'])} no limiar conservador e de {fmt_pp(d2.estimate)} p.p. "
            f"{fmt_ic_pp(d2.ci_low, d2.ci_high)} em FMR igual (protegido em FMR igual, não protegido conservador). Em "
            f"EER, a razão é {fmt_num(r_eer.estimate, 2)} [{fmt_num(r_eer.ci_low, 2)}; {fmt_num(r_eer.ci_high, 2)}].")


def frase_transferencia(fmr: Sequence[float], fnmr: Sequence[float], acima: int, fmr_secreto: Sequence[float]) -> list[str]:
    """Leitura prevista, "Transferência" (alvo de 0,1%, o ponto do MVP)."""
    return [
        (f"Com os limiares gravados na validação, a FMR de teste do sistema protegido com token comprometido foi de "
         f"{fmt_pct(min(fmr), 3)} a {fmt_pct(max(fmr), 3)}% (alvo de 0,1%) e a FNMR, de {fmt_pct(min(fnmr))} a "
         f"{fmt_pct(max(fnmr))}%; em {acima} folds a FMR de teste passou do alvo."),
        (f"Com o token secreto no mesmo limiar do MVP, a FMR de teste foi de {fmt_pct(min(fmr_secreto), 3)} a "
         f"{fmt_pct(max(fmr_secreto), 3)}%; a FNMR é a mesma do token comprometido, por construção."),
        "A linha não protegida é o sistema A do E1 nos limiares de model_meta.json.",
        FRASE_CICLO,
    ]


def frase_precisao(nome: str, w: float, d: float, razao: float) -> str:
    """Leitura prevista, "Precisão"."""
    return (f"{nome}: a meia-largura do IC de 95% é {fmt_pp(w)} p.p. e a distância da estimativa à margem é "
            f"{fmt_pp(d)} p.p. (razão {fmt_num(razao, 2)}).")


def frase_bca(nome: str, n: int, limite: float, igual: bool, no_extremo: bool) -> str:
    """Leitura prevista, "BCa"."""
    t = (f"{nome}: com o intervalo BCa ({common.fmt_int(n)} réplicas), o limite superior é {fmt_pp(limite)} p.p. e a "
         f"decisão seria {'igual à' if igual else 'diferente da'} do percentil; o BCa é sensibilidade e a EER não é "
         f"estatística suave.")
    if no_extremo:
        t += " O nível corrigido cai no extremo das réplicas."
    return t


def frase_sintese(e1_sim: Sequence[str], e1_nao: Sequence[str], e2_sim: Sequence[str], e2_nao: Sequence[str],
                  sem_ic: Sequence[str]) -> str:
    """Leitura prevista, "Síntese, sem veredito"."""
    def lista(xs: Sequence[str]) -> str:
        return "; ".join(xs) if xs else "nenhuma"

    return (f"A decisão registrada do E1 muda com: {lista(e1_sim)} e não muda com: {lista(e1_nao)}. A contagem "
            f"registrada do E2 muda com: {lista(e2_sim)} e não muda com: {lista(e2_nao)}. Opções sem intervalo: "
            f"{lista(sem_ic)}.")


# ============================================================================
# Contexto, controles e leitura das fontes publicadas
# ============================================================================

@dataclass
class Contexto:
    """Parâmetros resolvidos de uma execução (todos de ``configs/complementar.yaml``, seção ``decisao_robustez``)."""

    p: Mapping[str, Any]
    folds: list[int]                 # folds recalculados (itens 10 a 15 e 21)
    todos: list[int]                 # 0..n_folds − 1 (réplicas gravadas, lidas sempre)
    n_boot: int
    n_boot_sens: int
    niveis: tuple[float, ...]
    nivel_reg: float
    nivel_bonf: float
    alvos: tuple[float, ...]
    metricas: tuple[str, ...]
    delta_pp: float
    delta2_pp: float
    sementes: list[int]
    semente_joint_e2: int
    semente_joint_e1: int
    S: int
    fator: int
    n_niveis: int
    bloco: int
    tol: float
    quantis_e1: tuple[float, ...]
    quantis_e2: tuple[float, ...]
    cobertura: float
    grade: list[tuple[int, float]]
    z_alfa: float
    z_poder: float
    fixos: Mapping[str, Any] = field(default_factory=dict)

    @property
    def completo(self) -> bool:
        return sorted(self.folds) == sorted(self.todos)

    @property
    def delta(self) -> float:
        """δ do E1 em fração (δ = 1,0/100, como em ``noninferiority_from_estimate``)."""
        return float(self.delta_pp) / 100.0

    @property
    def delta2(self) -> float:
        return float(self.delta2_pp) / 100.0

    @property
    def n_folds(self) -> int:
        return len(self.todos)


def _contexto(p: Mapping[str, Any], folds: list[int], todos: list[int]) -> Contexto:
    reg = p["registrado"]
    alvos = tuple(float(a) for a in reg["fmr_alvos"])
    g = p["grade_margem"]
    poder_p = p["poder"]
    z_alfa, z_poder = quantis_normais(float(poder_p["alfa_unilateral"]), float(poder_p["poder_alvo"]))
    return Contexto(
        p=p, folds=sorted(folds), todos=sorted(todos), n_boot=int(p["replicas"]["registradas"]),
        n_boot_sens=int(p["replicas"]["sensibilidade"]), niveis=tuple(float(x) for x in p["niveis_ic"]),
        nivel_reg=float(reg["nivel_ic"]), nivel_bonf=float(p["bonferroni"]["nivel_ic"]), alvos=alvos,
        metricas=("eer", *(bootstrap.fnmr_at_fmr_name(t) for t in alvos)), delta_pp=float(reg["e1_delta_pp"]),
        delta2_pp=float(reg["e2_delta2_pp"]), sementes=[int(s) for s in reg["sementes_folds"]],
        semente_joint_e2=int(reg["semente_joint_e2"]), semente_joint_e1=int(reg["semente_joint_e1_thousand"]),
        S=int(reg["n_individuos_por_fold"]), fator=int(p["escore_protegido"]["fator_nivel"]),
        n_niveis=int(p["escore_protegido"]["n_niveis"]), bloco=int(p["linhas_por_bloco"]),
        tol=float(p["tolerancias"]["fracao_texto"]), quantis_e1=tuple(float(q) for q in p["monte_carlo"]["quantis_e1"]),
        quantis_e2=tuple(float(q) for q in p["monte_carlo"]["quantis_e2"]),
        cobertura=float(p["monte_carlo"]["cobertura"]),
        grade=grade_de_margens(g["inicio_centesimos_pp"], g["fim_centesimos_pp"], g["passo_centesimos_pp"]),
        z_alfa=z_alfa, z_poder=z_poder, fixos=dict(p.get("valores_fixados_nos_controles") or {}),
    )


class Controles:
    """Atalhos para ``Execucao.controle``. Contagens, textos e hashes: exatos; números lidos de CSV ou JSON e
    réplica a réplica: 1e-12 absoluto em fração; o cosseno do controle 4a: bit a bit."""

    def __init__(self, ex: comum.Execucao, tol: float) -> None:
        self.ex = ex
        self.tol = float(tol)
        self.nao_conferidos: list[dict[str, str]] = []
        self.max_dif_replicas = 0.0

    def num(self, nome: str, obtido: Any, esperado: Any, fonte: str, tol: float | None = None) -> None:
        self.ex.controle(nome, float(obtido), float(esperado), tolerancia=self.tol if tol is None else float(tol),
                         fonte=fonte)

    def exato(self, nome: str, obtido: Any, esperado: Any, fonte: str) -> None:
        def limpo(v: Any) -> Any:
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.str_,)):
                return str(v)
            return v

        self.ex.controle(nome, limpo(obtido), limpo(esperado), tolerancia=0.0, fonte=fonte)

    def verdade(self, nome: str, condicao: Any, fonte: str) -> None:
        self.ex.controle(nome, bool(condicao), True, fonte=fonte)

    def vetor(self, nome: str, obtido: Any, esperado: Any, fonte: str, tol: float | None = None) -> float:
        """Réplica a réplica: mesmo tamanho, NaN nas mesmas posições e diferença máxima ≤ tolerância."""
        a = np.asarray(obtido, dtype=np.float64).ravel()
        b = np.asarray(esperado, dtype=np.float64).ravel()
        self.exato(f"{nome} (número de réplicas)", int(a.size), int(b.size), fonte)
        self.verdade(f"{nome} (NaN nas mesmas réplicas)", np.array_equal(np.isnan(a), np.isnan(b)), fonte)
        ok = np.isfinite(a) & np.isfinite(b)
        d = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0
        self.ex.controle(nome, d, 0.0, tolerancia=self.tol if tol is None else float(tol), fonte=fonte)
        return d

    def nao_conferido(self, nome: str, motivo: str) -> None:
        self.nao_conferidos.append({"controle": nome, "motivo": motivo})


def _rel(ex: comum.Execucao, path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(ex.cfg.project_root).resolve()))
    except ValueError:
        return str(path)


def _linha(linhas: Sequence[Mapping[str, str]], **filtro: Any) -> Mapping[str, str]:
    achadas = [r for r in linhas if all(str(r.get(k, "")) == str(v) for k, v in filtro.items())]
    if len(achadas) != 1:
        raise comum.ErroComplementar(f"esperada uma linha publicada com {filtro}; achadas {len(achadas)}")
    return achadas[0]


def _bool_csv(texto: Any) -> bool:
    return str(texto).strip().lower() in ("true", "1", "sim")


@dataclass
class Fontes:
    """Números publicados lidos pela base comum (todos registrados com SHA-256 na procedência)."""

    ni: list[dict]
    boot_e1: list[dict]
    rep_e1: dict[str, np.ndarray]
    falhas: list[dict]
    e1: dict
    hip: list[dict]
    agr: dict
    desemp: dict[int, dict]
    r4: dict[int, dict[str, np.ndarray]]
    r4_meta: dict[int, dict]
    det: dict[int, list[dict]]
    model_meta: dict[int, dict]
    prot_thr: dict[int, dict]
    pares_meta: dict[int, dict]
    n_imagens: dict[int, int]
    subjects: dict[int, np.ndarray]
    meta_cnn: dict[int, dict]
    meta_prot: dict[tuple[int, str], dict]
    nomes: dict[str, str]


def _dir_e1(cfg) -> Path:
    return Path(cfg.paths.results) / "e1"


def _dir_e2(cfg) -> Path:
    return Path(cfg.paths.results) / "e2" / "dados"


def ler_fontes(ex: comum.Execucao, cx: Contexto) -> Fontes:
    """Lê as entradas publicadas da especificação ("Entradas") para os cinco folds, sem ler escores."""
    from irisauth.protection.settings import protected_scores_path

    cfg = ex.cfg
    e1 = _dir_e1(cfg)
    e2 = _dir_e2(cfg)
    nomes = {
        "ni": e1 / "csv" / "nao_inferioridade.csv", "boot": e1 / "csv" / "bootstrap.csv",
        "rep": e1 / "csv" / "bootstrap_replicas_diferenca_eer.csv", "falhas": e1 / "csv" / "falhas_extracao.csv",
        "e1": e1 / "e1_summary.json", "hip": e2 / "hipotese.csv", "agr": e2 / "desempenho_agregado.json",
    }
    ni = [r for r in comum.linhas_csv(ex.entrada(nomes["ni"])) if r["analysis"] in ("independent", "joint", "common")]
    boot = [r for r in comum.linhas_csv(ex.entrada(nomes["boot"]))
            if r["dataset"] == "thousand" and r["analysis"] in ("independent", "joint", "common")
            and r["group"] in GRUPOS and r["metric"] in cx.metricas]
    linhas_rep = comum.linhas_csv(ex.entrada(nomes["rep"]))
    colunas = [c for c in (linhas_rep[0].keys() if linhas_rep else []) if c != "replica"]
    rep = {c: np.array([comum.numero(r[c]) for r in linhas_rep], dtype=np.float64) for c in colunas}
    if linhas_rep:
        rep["replica"] = np.array([int(r["replica"]) for r in linhas_rep])
    falhas = [r for r in comum.linhas_csv(ex.entrada(nomes["falhas"])) if r["dataset"] == "thousand"]
    e1_sum = ex.json_entrada(nomes["e1"])
    hip = comum.linhas_csv(ex.entrada(nomes["hip"]))
    agr = ex.json_entrada(nomes["agr"])
    desemp, r4, r4_meta, det, mm, pt, pmeta, nimg, subj, mcnn, mprot = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    for k in cx.todos:
        pasta = e2 / "por_repeticao" / layout.rep_tag(k)
        desemp[k] = ex.json_entrada(pasta / "desempenho.json")
        with np.load(ex.entrada(pasta / "bootstrap.npz"), allow_pickle=False) as z:
            r4_meta[k] = json.loads(str(z["meta"]))
            r4[k] = {c: np.asarray(z[c], dtype=np.float64) for c in z.files if c != "meta"}
        det[k] = [r for r in comum.linhas_csv(ex.entrada(pasta / "det.csv")) if r["system"] in CENARIOS]
        base = layout.e1_primary_dir(cfg, k)
        mm[k] = ex.json_entrada(base / "model_meta.json")
        pt[k] = ex.json_entrada(base / "protected_thresholds.json")
        nome = layout.thousand_pairset_name("test", k)
        with np.load(ex.entrada(layout.pairs_path(cfg, nome)), allow_pickle=False) as z:
            pmeta[k] = json.loads(str(z["meta"]))
            nimg[k] = int(z["image_ids"].shape[0])
            subj[k] = np.asarray(z["subjects"]).astype(str)
        with np.load(ex.entrada(layout.scores_path(cfg, k, "cnn", nome)), allow_pickle=False) as z:
            mcnn[k] = json.loads(str(z["meta"]))
        for cen in CENARIOS:
            with np.load(ex.entrada(protected_scores_path(cfg, k, CENARIO_DO_ARQUIVO[cen], nome)), allow_pickle=False) as z:
                mprot[(k, cen)] = json.loads(str(z["meta"]))
    return Fontes(ni=ni, boot_e1=boot, rep_e1=rep, falhas=falhas, e1=e1_sum, hip=hip, agr=agr, desemp=desemp, r4=r4,
                  r4_meta=r4_meta, det=det, model_meta=mm, prot_thr=pt, pares_meta=pmeta, n_imagens=nimg,
                  subjects=subj, meta_cnn=mcnn, meta_prot=mprot, nomes={k: _rel(ex, v) for k, v in nomes.items()})


def _ni(f: Fontes, escopo: str, analise: str) -> Mapping[str, str]:
    return _linha(f.ni, scope=escopo, analysis=analise)


def _hip(f: Fontes, cen: str, metrica: str, fold: int | None = None, modo: str | None = None) -> Mapping[str, str]:
    if fold is not None:
        return _linha(f.hip, fold=fold, scope="fold", protected_system=cen, metric=metrica)
    return _linha(f.hip, scope="agregado", mode=modo, protected_system=cen, metric=metrica)


def _boot_e1(f: Fontes, escopo: str, analise: str, grupo: str, metrica: str) -> Mapping[str, str]:
    return _linha(f.boot_e1, scope=escopo, analysis=analise, group=grupo, metric=metrica)


def _hyp_fold(f: Fontes, k: int) -> Mapping[str, Any]:
    achados = [e for e in f.e1["hypothesis"]["per_fold"] if int(e["fold"]) == int(k)]
    if len(achados) != 1:
        raise comum.ErroComplementar(f"e1_summary.json: hypothesis.per_fold sem entrada única do fold {k}")
    return achados[0]


def _falha(f: Fontes, k: int, sistema: str) -> Mapping[str, str]:
    return _linha(f.falhas, fold=k, system=sistema)


def _fixo(cx: Contexto, chave: str, padrao: Any = None) -> Any:
    return cx.fixos.get(chave, padrao)


# ----------------------------------------------------------------------------
# Fase A — controles 1, 2, 3, 6, 8 (metadados) e 10, antes de qualquer cálculo novo
# ----------------------------------------------------------------------------

def controle_1(ctl: Controles, cx: Contexto, cfg) -> None:
    """Controle 1: a configuração do perfil repete a registrada (``registrado`` em ``complementar.yaml``)."""
    reg = cx.p["registrado"]
    fonte = "configs/base.yaml (via o perfil) x configs/complementar.yaml"
    e1c, e2c = cfg.e1, cfg.e2
    ctl.num("C1 e1.delta_eer_pp", e1c.delta_eer_pp, reg["e1_delta_pp"], fonte, 0.0)
    ctl.num("C1 e2.delta2_eer_pp", e2c.delta2_eer_pp, reg["e2_delta2_pp"], fonte, 0.0)
    for nome, sec in (("e1", e1c), ("e2", e2c)):
        ctl.exato(f"C1 {nome}.n_boot", int(sec.n_boot), int(reg["n_boot"]), fonte)
        ctl.num(f"C1 {nome}.ci_level", sec.ci_level, reg["nivel_ic"], fonte, 0.0)
        ctl.exato(f"C1 {nome}.bootstrap_seed", int(sec.bootstrap_seed), int(reg["semente_bootstrap"]), fonte)
        ctl.exato(f"C1 {nome}.fmr_targets", json.dumps([float(t) for t in sec.fmr_targets]),
                  json.dumps([float(t) for t in reg["fmr_alvos"]]), fonte)
    ctl.exato("C1 e1.nan_policy", str(e1c.nan_policy), str(reg["e1_politica"]), fonte)
    ctl.exato("C1 e2.nan_policy", str(e2c.nan_policy), str(reg["e2_politica"]), fonte)
    ctl.exato("C1 e1.aggregate_mode", str(e1c.aggregate_mode), str(reg["e1_agregado"]), fonte)
    modos = [str(m) for m in e2c.aggregate_modes]
    for m in reg["e2_agregados"]:
        ctl.verdade(f"C1 e2.aggregate_modes contém {m}", str(m) in modos, fonte)
    ctl.exato("C1 e2.biohash_bits", int(e2c.biohash_bits), int(reg["e2_n_bits"]), fonte)
    ctl.exato("C1 e2.protection.token_seed", str(e2c.protection.token_seed), str(reg["e2_token_seed"]), fonte)
    ctl.exato("C1 e2.mvp.operating_point", str(e2c.mvp.operating_point), str(reg["e2_mvp_operating_point"]), fonte)
    ctl.exato("C1 e2.mvp.threshold_scenario", str(e2c.mvp.threshold_scenario), str(reg["e2_mvp_threshold_scenario"]),
              fonte)
    ctl.exato("C1 número de folds", int(layout.n_folds(cfg)), int(reg["n_folds"]), fonte)
    ctl.exato("C1 fold_bootstrap_seeds(20261215, 5) = sementes_folds",
              json.dumps(bootstrap.fold_bootstrap_seeds(int(reg["semente_bootstrap"]), int(reg["n_folds"]))),
              json.dumps([int(s) for s in reg["sementes_folds"]]), fonte)
    ctl.exato("C1 repetition_seeds(20261215, 8)[5] = semente do joint do E1",
              int(bootstrap.repetition_seeds(int(reg["semente_bootstrap"]), 8)[5]), int(reg["semente_joint_e1_thousand"]),
              fonte)
    ctl.exato("C1 semente do joint do E2 = e2.bootstrap_seed", int(reg["semente_joint_e2"]), int(e2c.bootstrap_seed), fonte)
    ctl.exato("C1 réplicas registradas = n_boot", int(cx.p["replicas"]["registradas"]), int(reg["n_boot"]), fonte)


def controle_2(ctl: Controles, cx: Contexto, f: Fontes) -> None:
    """Controle 2: as réplicas gravadas do E1 ``reject`` (R1, R2) reproduzem os números publicados."""
    fr, fn, fb = f.nomes["rep"], f.nomes["ni"], f.nomes["boot"]
    n = cx.n_boot
    # ``n_valid`` = 1000 nas colunas da primeira conferência do controle 2 (fold<k>_independent e os dois agregados);
    # as colunas fold<k>_joint só entram na conferência da média por réplica.
    for col in [f"fold{k}_independent" for k in cx.todos] + ["aggregate_independent", "aggregate_joint"]:
        ctl.exato(f"C2 {col}: n_valid", int(np.isfinite(f.rep_e1[col]).sum()), n, fr)
    for k in cx.todos:
        col = f"fold{k}_independent"
        lo, hi = percentile_ci(f.rep_e1[col], cx.nivel_reg)
        r = _ni(f, escopo_fold(k), "independent")
        ctl.num(f"C2 {col}: ci_low", lo, comum.numero(r["ci_low_pp"]) / 100.0, fn)
        ctl.num(f"C2 {col}: ci_high", hi, comum.numero(r["ci_high_pp"]) / 100.0, fn)
        ctl.exato(f"C2 {col}: n_valid publicado", int(r["n_valid"]), n, fn)
    for modo in ("independent", "joint"):
        col = f"aggregate_{modo}"
        lo, hi = percentile_ci(f.rep_e1[col], cx.nivel_reg)
        r = _ni(f, "aggregate", modo)
        ctl.num(f"C2 {col}: ci_low", lo, comum.numero(r["ci_low_pp"]) / 100.0, fn)
        ctl.num(f"C2 {col}: ci_high", hi, comum.numero(r["ci_high_pp"]) / 100.0, fn)
        fixo = _fixo(cx, f"c2_{col}_ic_pp")
        if fixo is not None:
            ctl.num(f"C2 {col}: ci_low = valor da especificação", 100 * lo, fixo[0], "especificação C08", 100 * cx.tol)
            ctl.num(f"C2 {col}: ci_high = valor da especificação", 100 * hi, fixo[1], "especificação C08", 100 * cx.tol)
        media = media_por_replica([f.rep_e1[f"fold{k}_{modo}"] for k in cx.todos])
        ctl.vetor(f"C2 média dos folds ({modo}) = {col}", media, f.rep_e1[col], fr)
    for k in cx.todos:
        for modo in ("independent", "joint"):
            x = f.rep_e1[f"fold{k}_{modo}"]
            b = _boot_e1(f, escopo_fold(k), modo, "diff", "eer")
            ctl.num(f"C2 fold{k}_{modo}: std_error", desvio_padrao(x), comum.numero(b["std_error"]), fb)
            ctl.num(f"C2 fold{k}_{modo}: boot_mean", float(_finitas(x).mean()), comum.numero(b["boot_mean"]), fb)
            esperada = cx.sementes[k] if modo == "independent" else cx.semente_joint_e1
            for r in f.boot_e1:
                if r["scope"] == escopo_fold(k) and r["analysis"] == modo:
                    ctl.exato(f"C2 bootstrap_seed fold{k} {modo} {r['group']} {r['metric']}",
                              int(float(r["bootstrap_seed"])), int(esperada), fb)
    for modo in ("independent", "joint"):
        x = f.rep_e1[f"aggregate_{modo}"]
        b = _boot_e1(f, "aggregate", modo, "diff", "eer")
        ctl.num(f"C2 aggregate_{modo}: std_error", desvio_padrao(x), comum.numero(b["std_error"]), fb)
        ctl.num(f"C2 aggregate_{modo}: boot_mean", float(_finitas(x).mean()), comum.numero(b["boot_mean"]), fb)
    for r in f.ni:
        ctl.num(f"C2 {r['scope']} {r['analysis']}: eer_a − eer_b = diff_pp/100",
                comum.numero(r["eer_a"]) - comum.numero(r["eer_b"]), comum.numero(r["diff_pp"]) / 100.0, fn)


def controle_3(ctl: Controles, cx: Contexto, f: Fontes) -> None:
    """Controle 3: as réplicas gravadas do E2 (R4) reproduzem ``desempenho.json``, ``hipotese.csv`` e o agregado."""
    fh, fa = f.nomes["hip"], f.nomes["agr"]
    lim_fixos = _fixo(cx, "c3_lim_sup_eer_stolen_por_fold")
    for k in cx.todos:
        d = f.desemp[k]
        fd = f"results/e2/dados/por_repeticao/{layout.rep_tag(k)}/desempenho.json"
        fz = f"results/e2/dados/por_repeticao/{layout.rep_tag(k)}/bootstrap.npz"
        for cen in CENARIOS:
            for g in GRUPOS:
                for m in cx.metricas:
                    x = f.r4[k][f"{cen}__{g}__{m}"]
                    pub = d["bootstrap"][cen][g][m]
                    lo, hi = percentile_ci(x, cx.nivel_reg)
                    nome = f"C3 Fold {k + 1} {cen} {g} {m}"
                    ctl.exato(f"{nome}: réplicas", int(x.size), cx.n_boot, fz)
                    ctl.num(f"{nome}: ci_low", lo, pub["ci_low"], fd)
                    ctl.num(f"{nome}: ci_high", hi, pub["ci_high"], fd)
                    ctl.num(f"{nome}: std_error", desvio_padrao(x), pub["std_error"], fd)
                    ctl.num(f"{nome}: boot_mean", float(_finitas(x).mean()), pub["boot_mean"], fd)
            for m in cx.metricas:
                h = _hip(f, cen, m, fold=k)
                lo, hi = percentile_ci(f.r4[k][f"{cen}__diff__{m}"], cx.nivel_reg)
                nome = f"C3 Fold {k + 1} {cen} diff {m}"
                ctl.num(f"{nome}: ci_low = hipotese.csv", lo, comum.numero(h["ci_low"]), fh)
                ctl.num(f"{nome}: ci_high = hipotese.csv", hi, comum.numero(h["ci_high"]), fh)
                est = f.r4_meta[k]["estimates"]
                ctl.num(f"{nome}: meta.estimates diff", est[f"{cen}__diff__{m}"]["estimate"], comum.numero(h["diff"]), fh)
                ctl.num(f"{nome}: meta.estimates a", est[f"{cen}__a__{m}"]["estimate"],
                        comum.numero(h["estimate_protected"]), fh)
                ctl.num(f"{nome}: meta.estimates b", est[f"{cen}__b__{m}"]["estimate"],
                        comum.numero(h["estimate_unprotected"]), fh)
            meta = f.r4_meta[k][cen]
            ctl.exato(f"C3 Fold {k + 1} {cen}: meta.seed = inputs.bootstrap_seed", int(meta["seed"]),
                      int(d["inputs"]["bootstrap_seed"]), fz)
            ctl.exato(f"C3 Fold {k + 1} {cen}: meta.seed = s_k", int(meta["seed"]), int(cx.sementes[k]), fz)
            for chave in ("n_nan_genuine_a", "n_nan_impostor_a", "n_nan_genuine_b", "n_nan_impostor_b"):
                ctl.exato(f"C3 Fold {k + 1} {cen}: {chave}", int(meta[chave]), 0, fz)
        if lim_fixos is not None:
            ctl.num(f"C3 Fold {k + 1}: limite superior de EER (stolen) = valor da especificação",
                    percentile_ci(f.r4[k][f"{STOLEN}__diff__eer"], cx.nivel_reg)[1], lim_fixos[k], "especificação C08")
    sd0 = _fixo(cx, "c3_desvio_padrao_eer_stolen_fold0")
    if sd0 is not None and 0 in f.r4:
        ctl.num("C3 Fold 1: desvio padrão da diferença de EER (stolen) = valor da especificação",
                desvio_padrao(f.r4[0][f"{STOLEN}__diff__eer"]), sd0, "especificação C08")
    for cen in CENARIOS:
        for g in GRUPOS:
            for m in cx.metricas:
                x = media_por_replica([f.r4[k][f"{cen}__{g}__{m}"] for k in cx.todos])
                est = float(np.mean([f.r4_meta[k]["estimates"][f"{cen}__{g}__{m}"]["estimate"] for k in cx.todos]))
                e = Estimate.from_samples(m, est, x, cx.nivel_reg)
                pub = f.agr["aggregate"][cen]["independent"][g][m]
                nome = f"C3 agregado independent {cen} {g} {m}"
                for atr in ("estimate", "ci_low", "ci_high", "std_error", "boot_mean"):
                    ctl.num(f"{nome}: {atr}", getattr(e, atr), pub[atr], fa)
                h = _hip(f, cen, m, modo="independent")
                col = {"a": "estimate_protected", "b": "estimate_unprotected", "diff": "diff"}[g]
                ctl.num(f"{nome}: estimativa = hipotese.csv", e.estimate, comum.numero(h[col]), fh)
                if g == "diff":
                    ctl.num(f"{nome}: ci_low = hipotese.csv", e.ci_low, comum.numero(h["ci_low"]), fh)
                    ctl.num(f"{nome}: ci_high = hipotese.csv", e.ci_high, comum.numero(h["ci_high"]), fh)
                    fixo = _fixo(cx, "c3_agregado_independent_eer_stolen_ic")
                    if fixo is not None and cen == STOLEN and m == "eer":
                        ctl.num(f"{nome}: IC = valor da especificação (inferior)", e.ci_low, fixo[0], "especificação C08")
                        ctl.num(f"{nome}: IC = valor da especificação (superior)", e.ci_high, fixo[1], "especificação C08")


def controle_6a(ctl: Controles, cx: Contexto, f: Fontes) -> None:
    """Controle 6 (primeira parte): EER ``reject`` de ``e1_summary.json`` = ``eer_a`` e ``eer_b`` publicados."""
    for k in cx.todos:
        r = _ni(f, escopo_fold(k), "independent")
        sist = f.e1["per_fold"][str(k)]["thousand"]["systems"]
        ctl.num(f"C6 Fold {k + 1}: e1_summary cnn reject eer = eer_a", sist["cnn"]["metrics"]["reject"]["eer"],
                comum.numero(r["eer_a"]), f.nomes["ni"])
        ctl.num(f"C6 Fold {k + 1}: e1_summary openiris reject eer = eer_b", sist["openiris"]["metrics"]["reject"]["eer"],
                comum.numero(r["eer_b"]), f.nomes["ni"])


def controle_8_metadados(ctl: Controles, cx: Contexto, f: Fontes) -> None:
    """Controle 8 (itens de metadados): limiares de cosseno, model_sha256, embeddings_sha256, token_seed e algoritmo."""
    fixos = _fixo(cx, "c8_limiares_cosseno_fold0")
    for k in cx.todos:
        mm, pt = f.model_meta[k], f.prot_thr[k]
        fonte = f"artifacts/e1/{layout.rep_tag(k)}/model_meta.json x protected_thresholds.json"
        ctl.exato(f"C8 Fold {k + 1}: chaves dos limiares", json.dumps(sorted(mm["thresholds"])),
                  json.dumps(sorted(pt["cosine_thresholds"])), fonte)
        for chave in mm["thresholds"]:
            ctl.num(f"C8 Fold {k + 1}: thresholds[{chave}] = cosine_thresholds[{chave}]", mm["thresholds"][chave],
                    pt["cosine_thresholds"][chave], fonte)
        if fixos is not None and k == 0:
            for t, valor in zip(cx.alvos, fixos):
                ctl.num(f"C8 Fold 1: limiar de cosseno {chave_alvo(t)} = valor da especificação",
                        mm["thresholds"][chave_alvo(t)], valor, "especificação C08")
        ctl.exato(f"C8 Fold {k + 1}: model_sha256 (model_meta x protected_thresholds)", str(mm["model_sha256"]),
                  str(pt["model_sha256"]), fonte)
        ctl.exato(f"C8 Fold {k + 1}: model_sha256 (model_meta x escores cnn)", str(mm["model_sha256"]),
                  str(f.meta_cnn[k].get("model_sha256")), fonte)
        ctl.exato(f"C8 Fold {k + 1}: embeddings_sha256 (protected_thresholds x desempenho.json)",
                  str(pt["embeddings_sha256"]), str(f.desemp[k]["inputs"]["embeddings_sha256"]), fonte)
        for cen in CENARIOS:
            mp = f.meta_prot[(k, cen)]
            ctl.exato(f"C8 Fold {k + 1} {cen}: token_seed", str(pt["token_seed"]), str(mp.get("token_seed")), fonte)
            ctl.exato(f"C8 Fold {k + 1} {cen}: algorithm", str(pt["algorithm"]), str(mp.get("algorithm")), fonte)


def controle_10(ctl: Controles, cx: Contexto, f: Fontes) -> None:
    """Controle 10: fluxo de unidades (genuínos e impostores usados + sem comparação = totais; 48; 4.000; 200)."""
    total_ident = 0
    for k in cx.todos:
        meta = f.pares_meta[k]
        cp = _hyp_fold(f, k)["common_pairs"]
        fb = _falha(f, k, "openiris")
        fonte = f"{f.nomes['e1']} x {f.nomes['falhas']} x data/pairs/{layout.thousand_pairset_name('test', k)}.npz"
        ctl.exato(f"C10 Fold {k + 1}: genuínos usados + sem comparação de B = n_genuine",
                  int(cp["n_genuine_used"]) + int(fb["n_genuine_not_compared"]), int(meta["n_genuine"]), fonte)
        ctl.exato(f"C10 Fold {k + 1}: impostores usados + sem comparação de B = n_impostor",
                  int(cp["n_impostor_used"]) + int(fb["n_impostor_not_compared"]), int(meta["n_impostor"]), fonte)
        ctl.exato(f"C10 Fold {k + 1}: imagens", int(f.n_imagens[k]), int(_fixo(cx, "c10_imagens_por_fold", f.n_imagens[k])),
                  fonte)
        ctl.exato(f"C10 Fold {k + 1}: indivíduos", int(f.subjects[k].size), int(cx.S), fonte)
        total_ident += int(meta["n_genuine_identical_excluded"])
    fixo = _fixo(cx, "c10_soma_genuinos_identicos_excluidos")
    if fixo is not None:
        ctl.exato("C10 soma de n_genuine_identical_excluded dos cinco folds", total_ident, int(fixo),
                  "docs/protocolo.md, seção 15, item 9")


def controle_6b_fold(ex: comum.Execucao, ctl: Controles, cx: Contexto, f: Fontes, k: int) -> dict:
    """Controle 6 (segunda parte), por fold recalculado: ``eer_details(...).eer`` nos pares em comum (``omit``) =
    ``eer_a`` e ``eer_b`` das linhas ``common`` e de ``hypothesis.per_fold[i].common_pairs``. Devolve os detalhes
    (EER, eer_low, eer_high) usados pela definição 5."""
    nome = layout.thousand_pairset_name("test", k)
    pares = ex.pares(nome)
    a, _ = ex.escores(k, "cnn", nome)
    b, _ = ex.escores(k, "openiris", nome)
    a32, b32, missing = mascarar_pares_em_comum(a, b)
    del a, b
    out = {}
    r = _ni(f, escopo_fold(k), "common")
    cp = _hyp_fold(f, k)["common_pairs"]
    for lado, s, col in (("a", a32, "eer_a"), ("b", b32, "eer_b")):
        g, i = biometric.split_scores(s, pares.label)
        det = biometric.eer_details(g, i, "omit")
        ctl.num(f"C6 Fold {k + 1}: eer_details nos pares em comum ({lado}) = {col} (common)", det["eer"],
                comum.numero(r[col]), f.nomes["ni"])
        ctl.num(f"C6 Fold {k + 1}: eer_details nos pares em comum ({lado}) = common_pairs.{col}", det["eer"], cp[col],
                f.nomes["e1"])
        out[lado] = {"eer": float(det["eer"]), "eer_low": float(det["eer_low"]), "eer_high": float(det["eer_high"])}
    gen = pares.label == 1
    out["n_genuine_used"] = int((gen & ~missing).sum())
    out["n_impostor_used"] = int((~gen & ~missing).sum())
    return out


def fase_a(ex: comum.Execucao, ctl: Controles, cx: Contexto, f: Fontes) -> dict[int, dict]:
    """Fase A: controles 1, 2, 3, 6, 8 (metadados) e 10, antes de qualquer cálculo novo."""
    controle_1(ctl, cx, ex.cfg)
    controle_2(ctl, cx, f)
    controle_3(ctl, cx, f)
    controle_6a(ctl, cx, f)
    controle_8_metadados(ctl, cx, f)
    controle_10(ctl, cx, f)
    return {k: controle_6b_fold(ex, ctl, cx, f, k) for k in cx.folds}


# ============================================================================
# Fases B e C — recálculo por fold
# ============================================================================

@dataclass
class FoldE2:
    """Resultados recalculados do E2 num fold (itens 10, 11, 13, 15 e o jackknife do item 21)."""

    k: int
    orig: dict[str, dict[str, float]]
    pu: dict[str, float]
    a: dict[str, dict[str, np.ndarray]]
    b: dict[str, np.ndarray]
    aj: dict[str, dict[str, np.ndarray]] | None
    bj: dict[str, np.ndarray] | None
    a10: dict[str, np.ndarray]
    b10: dict[str, np.ndarray]
    op: dict[tuple[str, float], dict]
    transf: dict[tuple[str, float], dict]
    jack_e2: np.ndarray
    jack_cnn: np.ndarray
    max_dif: float
    entradas: dict[str, Path] = field(default_factory=dict)
    reaproveitado_10000: bool = False


@dataclass
class FoldE1:
    """Resultados recalculados do E1 num fold (itens 5, 12 e o jackknife do item 21)."""

    k: int
    comum: bootstrap.PairedBootstrapResult
    det_comum: dict
    jack_reject: np.ndarray
    jack_comum: np.ndarray


def _gravar_npz(path: Path, arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> Path:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, meta=np.asarray(json.dumps(common.to_jsonable(dict(meta)), ensure_ascii=False)),
                        **{k: np.asarray(v) for k, v in arrays.items()})
    tmp.replace(path)
    return path


def _meta_artefato(ex: comum.Execucao, fold: Any, entradas: Mapping[str, Path], semente: Any, n_boot: int,
                   extra: Mapping[str, Any] | None = None) -> dict:
    """``meta`` obrigatório dos artefatos: CODIGO_ID, SHA-256 das entradas, semente, ``n_boot`` e fold."""
    return {"rotulo": ex.rotulo, "modulo": MODULO, "plano": comum.PLANO, "codigo_id": ex.codigo_id, "fold": fold,
            "semente": semente, "n_boot": int(n_boot),
            "entradas_sha256": {_rel(ex, p): comum.sha256_arquivo(p) for _, p in sorted(entradas.items())},
            **dict(extra or {})}


def _arrays_do_cenario(cen: str, a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray], cx: Contexto,
                       prefixo: str = "") -> dict[str, np.ndarray]:
    """Chaves no formato de ``bootstrap.npz`` (``<comparação>__<grupo>__<métrica>``), mais ``__a__eer_low``,
    ``__a__eer_high`` e ``__a__fnmr_fmr_igual@<t>``."""
    out = {}
    for m in cx.metricas:
        out[f"{prefixo}{cen}__a__{m}"] = a[m]
        out[f"{prefixo}{cen}__b__{m}"] = b[m]
        out[f"{prefixo}{cen}__diff__{m}"] = np.asarray(a[m]) - np.asarray(b[m])
    out[f"{prefixo}{cen}__a__eer_low"] = a["eer_low"]
    out[f"{prefixo}{cen}__a__eer_high"] = a["eer_high"]
    for t in cx.alvos:
        out[f"{prefixo}{cen}__a__{nome_fmr_igual(t)}"] = a[nome_fmr_igual(t)]
    return out


def _linha_det(f: Fontes, k: int, cen: str, limiar: float) -> Mapping[str, str]:
    achadas = []
    for r in f.det[k]:
        if r["system"] != cen:
            continue
        t = comum.numero(r["threshold"])
        if (math.isinf(limiar) and not np.isfinite(t)) or t == limiar:
            achadas.append(r)
    if len(achadas) != 1:
        raise comum.ErroComplementar(f"det.csv do Fold {k + 1}: {len(achadas)} linhas de {cen} com limiar {limiar!r}")
    return achadas[0]


def _limiares_transferencia(cx: Contexto, f: Fontes, k: int) -> dict[str, dict[float, float]]:
    """Definição 15: limiares gravados na validação (nunca recalibrados no teste)."""
    bits = str(int(cx.p["registrado"]["e2_n_bits"]))
    prot = f.prot_thr[k]["by_bits"][bits]["scenarios"]["stolen"]["thresholds"]
    return {UNPROT: {t: float(f.model_meta[k]["thresholds"][chave_alvo(t)]) for t in cx.alvos},
            STOLEN: {t: float(prot[chave_alvo(t)]) for t in cx.alvos},
            SECRET: {t: float(prot[chave_alvo(t)]) for t in cx.alvos}}


def processar_fold_e2(ex: comum.Execucao, ctl: Controles, cx: Contexto, f: Fontes, k: int, pares,
                      joint: Mapping[str, Any] | None) -> tuple[FoldE2, np.ndarray]:
    """Fase B no fold k: controles 4 (a a h), 7, 8 (contagens) e 9, réplicas por histogramas (1.000, ``joint`` e
    10.000), ponto de operação, transferência e jackknife do E2. Devolve também os escores do não protegido."""
    from irisauth.models.scoring import cosine_pair_scores
    from irisauth.protection.settings import protected_scores_path

    t0 = time.time()
    nome = pares.name
    rk = comum.rotulo_fold(k)
    d = f.desemp[k]
    inputs = d["inputs"]
    fd = f"results/e2/dados/por_repeticao/{layout.rep_tag(k)}/desempenho.json"
    fz = f"results/e2/dados/por_repeticao/{layout.rep_tag(k)}/bootstrap.npz"
    label, sa, sb = np.asarray(pares.label), np.asarray(pares.subj_a), np.asarray(pares.subj_b)
    S = len(pares.subjects)
    if S != cx.S:
        raise comum.ErroComplementar(f"{rk}: {S} indivíduos; esperado {cx.S}")
    entradas = {"pares": layout.pairs_path(ex.cfg, nome), "cnn": layout.scores_path(ex.cfg, k, "cnn", nome),
                "embeddings": layout.e1_primary_dir(ex.cfg, k) / "embeddings_thousand.npz"}
    ids, emb, emb_meta = ex.embeddings(k, "thousand")
    s_cnn, meta_cnn = ex.escores(k, "cnn", nome)
    prot, meta_p = {}, {}
    for cen in CENARIOS:
        caminho = ex.entrada(protected_scores_path(ex.cfg, k, CENARIO_DO_ARQUIVO[cen], nome))
        entradas[cen] = caminho
        prot[cen], meta_p[cen] = common.load_scores(caminho)
    # (a) cosseno recalculado, bit a bit, e origem dos embeddings
    cos = cosine_pair_scores(emb, ids, pares)
    ctl.verdade(f"C4a {rk}: cosine_pair_scores(embeddings, image_ids, pares) = score gravado (bit a bit)",
                np.array_equal(cos, s_cnn.astype(np.float32)), _rel(ex, entradas["cnn"]))
    del cos, emb, ids
    ctl.exato(f"C4a {rk}: embeddings meta.fold", int(emb_meta.get("fold", -1)), int(k), _rel(ex, entradas["embeddings"]))
    ctl.exato(f"C4a {rk}: embeddings meta.model_sha256 = model_meta.json", str(emb_meta.get("model_sha256")),
              str(f.model_meta[k]["model_sha256"]), _rel(ex, entradas["embeddings"]))
    # (c) nenhum par sem escore nos três sistemas
    for sistema, s in ((UNPROT, s_cnn), (STOLEN, prot[STOLEN]), (SECRET, prot[SECRET])):
        ctl.exato(f"C4c {rk} {sistema}: pares sem escore", int(np.isnan(s).sum()), 0, fd)
        for chave in ("n_nan_genuine", "n_nan_impostor"):
            ctl.exato(f"C4c {rk} {sistema}: {chave} (desempenho.json)", int(d["metrics"][sistema][chave]), 0, fd)
    # (b) níveis inteiros e (d) genuínos idênticos
    niveis = {}
    for cen in CENARIOS:
        niveis[cen] = niveis_inteiros(prot[cen], cx.fator)
        ctl.verdade(f"C4b {rk} {cen}: {cx.fator} × escore é inteiro em todos os pares", niveis[cen] is not None,
                    _rel(ex, entradas[cen]))
    gen = label == 1
    ctl.verdade(f"C4d {rk}: genuínos idênticos nos cenários secreto e comprometido",
                np.array_equal(prot[SECRET][gen], prot[STOLEN][gen]), _rel(ex, entradas[STOLEN]))
    # (f) procedência dos três arquivos de escores
    for sistema, meta in ((UNPROT, meta_cnn), (STOLEN, meta_p[STOLEN]), (SECRET, meta_p[SECRET])):
        for chave in ("pairs_sha256", "embeddings_sha256"):
            ctl.exato(f"C4f {rk} {sistema}: meta.{chave} = inputs.{chave}", str(meta.get(chave)), str(inputs[chave]), fd)
    for cen in CENARIOS:
        mp = meta_p[cen]
        ctl.exato(f"C4f {rk} {cen}: meta.algorithm", str(mp.get("algorithm")), str(inputs["algorithm"]), fd)
        ctl.exato(f"C4f {rk} {cen}: meta.token_seed", str(mp.get("token_seed")), str(cx.p["registrado"]["e2_token_seed"]),
                  "configs/complementar.yaml")
        ctl.exato(f"C4f {rk} {cen}: meta.reference_side", str(mp.get("reference_side")), "idx_a", "especificação C08")
        ctl.exato(f"C4f {rk} {cen}: meta.scenario", str(mp.get("scenario")), CENARIO_DO_ARQUIVO[cen], "especificação C08")
    H = {cen: histogramas(niveis[cen], label, sa, sb, S, cx.n_niveis, cx.fator) for cen in CENARIOS}
    del niveis
    # (e) massas totais
    for cen in CENARIOS:
        ctl.exato(f"C4e {rk} {cen}: soma de G = n_genuine", int(H[cen].G.sum()), int(d["n_genuine"]), fd)
        ctl.exato(f"C4e {rk} {cen}: soma de I = n_impostor", int(H[cen].I.sum()), int(d["n_impostor"]), fd)
    fixo = _fixo(cx, "c4e_fold0_n_genuine_n_impostor")
    if fixo is not None and k == 0:
        ctl.exato("C4e Fold 1: n_genuine = valor da especificação", int(H[STOLEN].G.sum()), int(fixo[0]), "especificação C08")
        ctl.exato("C4e Fold 1: n_impostor = valor da especificação", int(H[STOLEN].I.sum()), int(fixo[1]), "especificação C08")
    # (g) amostra original
    um = np.ones((1, S))
    orig = {cen: {c: float(v[0]) for c, v in replicas_protegidas(H[cen], um, cx.alvos, cx.bloco).items()}
            for cen in CENARIOS}
    for cen in CENARIOS:
        pub = d["metrics"][cen]
        for c in ("eer", "eer_low", "eer_high"):
            ctl.num(f"C4g {rk} {cen}: {c} (amostra original)", orig[cen][c], pub[c], fd)
        for t in cx.alvos:
            ctl.num(f"C4g {rk} {cen}: limiar em FMR {fmt_alvo(t)}", orig[cen][f"limiar@{t:g}"],
                    pub[f"threshold_at_fmr_{t:g}"], fd)
            ctl.num(f"C4g {rk} {cen}: FNMR em FMR {fmt_alvo(t)}", orig[cen][bootstrap.fnmr_at_fmr_name(t)],
                    pub[f"fnmr_at_fmr_{t:g}"], fd)
    fixo = _fixo(cx, "c4g_fold0_stolen")
    if fixo is not None and k == 0:
        for c in ("eer", "eer_low", "eer_high"):
            ctl.num(f"C4g Fold 1 {STOLEN}: {c} = valor da especificação", orig[STOLEN][c], fixo[c], "especificação C08")
        ctl.num(f"C4g Fold 1 {STOLEN}: limiar de 0,1% = valor da especificação", orig[STOLEN]["limiar@0.001"],
                fixo["limiar_fmr_0.001"], "especificação C08")
    ps_u = bootstrap.PairScoreSet(s_cnn, label, sa, sb, n_subjects=S, nan_policy="reject")
    pu = ps_u.point(cx.metricas)
    ctl.num(f"C4g {rk} {UNPROT}: eer (PairScoreSet.point)", pu["eer"], d["metrics"][UNPROT]["eer"], fd)
    for t in cx.alvos:
        ctl.num(f"C4g {rk} {UNPROT}: FNMR em FMR {fmt_alvo(t)} (PairScoreSet.point)", pu[bootstrap.fnmr_at_fmr_name(t)],
                d["metrics"][UNPROT][f"fnmr_at_fmr_{t:g}"], fd)
    # (h) réplicas registradas, réplica a réplica
    M = bootstrap.draw_multiplicities(S, cx.n_boot, cx.sementes[k])
    b = ps_u.evaluate(M, cx.metricas)
    a = {cen: replicas_protegidas(H[cen], M, cx.alvos, cx.bloco) for cen in CENARIOS}
    max_dif = 0.0
    for cen in CENARIOS:
        for m in cx.metricas:
            for g, x in (("a", a[cen][m]), ("b", b[m]), ("diff", a[cen][m] - b[m])):
                max_dif = max(max_dif, ctl.vetor(f"C4h {rk} {cen} {g} {m}: réplicas = bootstrap.npz", x,
                                                 f.r4[k][f"{cen}__{g}__{m}"], fz))
    log.info("%s: réplicas registradas reproduzidas (diferença máxima %.1e; %.0f s)", rk, max_dif, time.time() - t0)
    # Definição 13 na amostra original e controle 7
    op: dict[tuple[str, float], dict] = {}
    for sistema, s in ((UNPROT, s_cnn), (STOLEN, prot[STOLEN]), (SECRET, prot[SECRET])):
        g_, i_ = biometric.split_scores(s, label)
        curva = biometric.error_rates(g_, i_, "reject")
        for t in cx.alvos:
            op[(sistema, t)] = ponto_de_operacao(g_, i_, t, curva)
            ctl.num(f"C7 {rk} {sistema}: limiar conservador em FMR {fmt_alvo(t)}", op[(sistema, t)]["limiar"],
                    d["metrics"][sistema][f"threshold_at_fmr_{t:g}"], fd)
            ctl.num(f"C7 {rk} {sistema}: FNMR conservadora em FMR {fmt_alvo(t)}", op[(sistema, t)]["fnmr_conservadora"],
                    d["metrics"][sistema][f"fnmr_at_fmr_{t:g}"], fd)
            if sistema in CENARIOS:
                r = _linha_det(f, k, sistema, op[(sistema, t)]["limiar"])
                ctl.num(f"C7 {rk} {sistema}: FMR realizada em FMR {fmt_alvo(t)} = det.csv", op[(sistema, t)]["fmr_realizada"],
                        comum.numero(r["fmr"]), f"results/e2/dados/por_repeticao/{layout.rep_tag(k)}/det.csv")
        del curva, g_, i_
    for cen in CENARIOS:
        for t in cx.alvos:
            m = bootstrap.fnmr_at_fmr_name(t)
            ctl.vetor(f"C7 {rk} {cen}: FNMR₊ das réplicas = {cen}__a__{m}", a[cen][m], f.r4[k][f"{cen}__a__{m}"], fz)
    # joint (colunas do fold nas multiplicidades conjuntas)
    aj = bj = None
    if joint is not None:
        Mk = joint["Mj"][:, joint["colunas"][k]]
        bj = ps_u.evaluate(Mk, cx.metricas)
        aj = {cen: replicas_protegidas(H[cen], Mk, cx.alvos, cx.bloco) for cen in CENARIOS}
    # 10.000 réplicas (item 11): retomável por fold
    M10 = bootstrap.draw_multiplicities(S, cx.n_boot_sens, cx.sementes[k])
    ctl.verdade(f"C9 {rk}: as {cx.n_boot} primeiras linhas de draw_multiplicities(200, {cx.n_boot_sens}, s_k) = R4",
                np.array_equal(M10[:cx.n_boot], M), "irisauth.metrics.bootstrap.draw_multiplicities")
    caminho10 = ex.caminho_artefato(cx.p["artefatos"]["e2_replicas_10000"].format(k=k))
    meta10 = _meta_artefato(ex, k, entradas, cx.sementes[k], cx.n_boot_sens)
    a10 = b10 = None
    reaproveitado = False
    antigos = _artefato_reaproveitavel(caminho10, meta10)
    if antigos is not None:
        a_old = {c: antigos[f"{STOLEN}__a__{c}"] for c in chaves_protegidas(cx.alvos)
                 if f"{STOLEN}__a__{c}" in antigos}
        b_old = {m: antigos[f"{STOLEN}__b__{m}"] for m in cx.metricas}
        if len(a_old) == len(chaves_protegidas(cx.alvos)) and _prefixo_igual(a_old, b_old, f.r4[k], cx):
            a10, b10, reaproveitado = a_old, b_old, True
            log.info("%s: 10.000 réplicas reaproveitadas de %s", rk, caminho10.name)
    if a10 is None:
        a10 = replicas_protegidas(H[STOLEN], M10, cx.alvos, cx.bloco)
        b10 = ps_u.evaluate(M10, cx.metricas)
    for m in cx.metricas:
        for g, x in (("a", a10[m]), ("b", b10[m]), ("diff", np.asarray(a10[m]) - np.asarray(b10[m]))):
            ctl.vetor(f"C9 {rk} {STOLEN} {g} {m}: {cx.n_boot} primeiras de {cx.n_boot_sens} réplicas = R4",
                      np.asarray(x)[:cx.n_boot], f.r4[k][f"{STOLEN}__{g}__{m}"], fz)
    # Os artefatos do fold só são gravados depois dos controles 4, 7 e 9 da fase B (especificação, "Controles").
    arrays = {}
    for cen in CENARIOS:
        arrays.update(_arrays_do_cenario(cen, a[cen], b, cx))
    _gravar_npz(ex.caminho_artefato(cx.p["artefatos"]["e2_replicas_1000"].format(k=k)), arrays,
                _meta_artefato(ex, k, entradas, cx.sementes[k], cx.n_boot))
    arrays10 = _arrays_do_cenario(STOLEN, a10, b10, cx)
    for c in chaves_protegidas(cx.alvos):
        arrays10.setdefault(f"{STOLEN}__a__{c}", a10[c])
    if not reaproveitado:
        _gravar_npz(caminho10, arrays10, meta10)
    del M10
    log.info("%s: %d réplicas de sensibilidade prontas (%.0f s)", rk, cx.n_boot_sens, time.time() - t0)
    # Definição 15 e controle 8 (contagens com M = 1).
    # DESVIO DA ESPECIFICAÇÃO (ordem): a especificação põe o controle 8 inteiro na fase A, mas o último item (taxas por
    # contagens com M = 1 = rates_at_threshold) usa, no protegido, as matrizes G e I, que só existem depois do
    # controle 4b. Os itens de metadados do controle 8 rodam na fase A; este item roda aqui, por fold, antes de qualquer
    # réplica da transferência ser calculada. Nenhum número muda.
    limiares = _limiares_transferencia(cx, f, k)
    transf: dict[tuple[str, float], dict] = {}
    for sistema in (UNPROT, STOLEN, SECRET):
        s = s_cnn if sistema == UNPROT else prot[sistema]
        g_, i_ = biometric.split_scores(s, label)
        for t in cx.alvos:
            lim = limiares[sistema][t]
            c = (contagens_escores(s_cnn, label, sa, sb, S, lim) if sistema == UNPROT else contagens_histograma(H[sistema], lim))
            fmr1, fnmr1 = taxas_por_replica(c, um, cx.bloco)
            fmr_ref, fnmr_ref = biometric.rates_at_threshold(g_, i_, lim, "reject")
            ctl.num(f"C8 {rk} {sistema} {chave_alvo(t)}: FMR por contagens (M = 1) = rates_at_threshold", fmr1[0], fmr_ref,
                    "irisauth.metrics.biometric.rates_at_threshold")
            ctl.num(f"C8 {rk} {sistema} {chave_alvo(t)}: FNMR por contagens (M = 1) = rates_at_threshold", fnmr1[0],
                    fnmr_ref, "irisauth.metrics.biometric.rates_at_threshold")
            fmr_r, fnmr_r = taxas_por_replica(c, M, cx.bloco)
            transf[(sistema, t)] = {"limiar": lim, "fmr": float(fmr_ref), "fnmr": float(fnmr_ref), "fmr_rep": fmr_r,
                                    "fnmr_rep": fnmr_r}
        del g_, i_
    # Controle 11 (E2) e jackknife do E2 e do sistema A com reject
    ps_p = bootstrap.PairScoreSet(prot[STOLEN], label, sa, sb, n_subjects=S, nan_policy="reject")
    h = _hip(f, STOLEN, "eer", fold=k)
    ctl.num(f"C11 {rk}: PairScoreSet.point do protegido = estimate_protected", ps_p.point(("eer",))["eer"],
            comum.numero(h["estimate_protected"]), f.nomes["hip"])
    del ps_p
    ctl.num(f"C11 {rk}: PairScoreSet.point do não protegido = estimate_unprotected", pu["eer"],
            comum.numero(h["estimate_unprotected"]), f.nomes["hip"])
    # Controle 11 (E1 reject, sistema A): o mesmo PairScoreSet do não protegido; conferido antes do jackknife de A.
    ctl.num(f"C11 {rk}: PairScoreSet.point de A (reject) = eer_a", pu["eer"],
            comum.numero(_ni(f, escopo_fold(k), "independent")["eer_a"]), f.nomes["ni"])
    J = matriz_jackknife(S)
    jack_cnn = np.asarray(ps_u.evaluate(J, ("eer",))["eer"], dtype=np.float64)
    jack_p = replicas_protegidas(H[STOLEN], J, cx.alvos, cx.bloco)["eer"]
    del ps_u, H, prot
    log.info("%s: E2 concluído (%.0f s)", rk, time.time() - t0)
    return FoldE2(k=k, orig=orig, pu=pu, a=a, b=b, aj=aj, bj=bj, a10=a10, b10=b10, op=op, transf=transf,
                  jack_e2=np.asarray(jack_p) - jack_cnn, jack_cnn=jack_cnn, max_dif=max_dif, entradas=entradas,
                  reaproveitado_10000=reaproveitado), s_cnn


def _artefato_reaproveitavel(path: Path, meta_esperado: Mapping[str, Any]) -> dict[str, np.ndarray] | None:
    """Retomada: um artefato só é reaproveitado se o ``meta`` registrar o mesmo CODIGO_ID, os mesmos SHA-256 de
    entrada, a mesma semente, o mesmo ``n_boot`` e o mesmo fold (o prefixo é conferido depois)."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            arrays = {c: np.asarray(z[c]) for c in z.files if c != "meta"}
    except (OSError, ValueError, KeyError):
        return None
    for chave in ("codigo_id", "entradas_sha256", "semente", "n_boot", "fold"):
        if meta.get(chave) != meta_esperado.get(chave):
            return None
    return arrays


def _prefixo_igual(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray], r4: Mapping[str, np.ndarray],
                   cx: Contexto) -> bool:
    """As 1.000 primeiras réplicas de um artefato de 10.000 passam de novo no controle 9 (sem registrar)."""
    for m in cx.metricas:
        for g, x in (("a", a[m]), ("b", b[m]), ("diff", np.asarray(a[m]) - np.asarray(b[m]))):
            y = np.asarray(x, dtype=np.float64)[:cx.n_boot]
            ref = r4[f"{STOLEN}__{g}__{m}"]
            if y.size != ref.size or not np.array_equal(np.isnan(y), np.isnan(ref)):
                return False
            ok = np.isfinite(y)
            if ok.any() and float(np.max(np.abs(y[ok] - ref[ok]))) > cx.tol:
                return False
    return True


def processar_fold_e1(ex: comum.Execucao, ctl: Controles, cx: Contexto, f: Fontes, k: int, pares, s_cnn: np.ndarray,
                      jack_cnn: np.ndarray, det_comum: dict) -> FoldE1:
    """Fase C no fold k: controle 5 (pares em comum, item 12), controle 11 e jackknife do E1 (item 21).

    O controle 11 de A com ``reject`` roda em :func:`processar_fold_e2`, antes do jackknife de A (o mesmo
    ``PairScoreSet`` do não protegido)."""
    t0 = time.time()
    rk = comum.rotulo_fold(k)
    nome = pares.name
    S = len(pares.subjects)
    label, sa, sb = np.asarray(pares.label), np.asarray(pares.subj_a), np.asarray(pares.subj_b)
    s_oi, _ = ex.escores(k, "openiris", nome)
    r_ind = _ni(f, escopo_fold(k), "independent")
    J = matriz_jackknife(S)
    # Controle 11 (E1 reject): PairScoreSet.point de B (o de A já foi conferido em processar_fold_e2)
    ps_b = bootstrap.PairScoreSet(s_oi, label, sa, sb, n_subjects=S, nan_policy="reject")
    ctl.num(f"C11 {rk}: PairScoreSet.point de B (reject) = eer_b", ps_b.point(("eer",))["eer"], comum.numero(r_ind["eer_b"]),
            f.nomes["ni"])
    jack_b = np.asarray(ps_b.evaluate(J, ("eer",))["eer"], dtype=np.float64)
    del ps_b
    # Item 12: réplicas recalculadas dos pares em comum, e controle 5 (por fold)
    a32, b32, missing = mascarar_pares_em_comum(s_cnn, s_oi)
    del s_oi
    res = bootstrap_pares_em_comum(a32, b32, pares, cx.sementes[k], cx.n_boot, cx.nivel_reg, cx.metricas)
    fb = f.nomes["boot"]
    for g, ests in (("a", res.a), ("b", res.b), ("diff", res.diff)):
        for m in cx.metricas:
            row = _boot_e1(f, escopo_fold(k), "common", g, m)
            e = ests[m]
            for atr in ("estimate", "ci_low", "ci_high", "std_error", "boot_mean"):
                ctl.num(f"C5 {rk} {g} {m}: {atr}", getattr(e, atr), comum.numero(row[atr]), fb)
            ctl.exato(f"C5 {rk} {g} {m}: n_valid", int(e.n_valid), int(row["n_valid"]), fb)
            ctl.exato(f"C5 {rk} {g} {m}: bootstrap_seed = s_k", int(float(row["bootstrap_seed"])), int(cx.sementes[k]), fb)
    ctl.exato(f"C5 {rk}: semente do bootstrap recalculado = s_k", int(res.meta["seed"]), int(cx.sementes[k]),
              "especificação C08")
    cp = _hyp_fold(f, k)["common_pairs"]
    gen = label == 1
    ctl.exato(f"C5 {rk}: n_genuine_used", int((gen & ~missing).sum()), int(cp["n_genuine_used"]), f.nomes["e1"])
    ctl.exato(f"C5 {rk}: n_impostor_used", int((~gen & ~missing).sum()), int(cp["n_impostor_used"]), f.nomes["e1"])
    fixo = _fixo(cx, "c5_fold0_usados")
    if fixo is not None and k == 0:
        ctl.exato("C5 Fold 1: n_genuine_used = valor da especificação", int((gen & ~missing).sum()), int(fixo[0]),
                  "especificação C08")
        ctl.exato("C5 Fold 1: n_impostor_used = valor da especificação", int((~gen & ~missing).sum()), int(fixo[1]),
                  "especificação C08")
    fixo = _fixo(cx, "c5_fold2_diff_eer")
    if fixo is not None and k == 2:
        for atr in ("estimate", "ci_low", "ci_high", "std_error"):
            ctl.num(f"C5 Fold 3: diferença de EER {atr} = valor da especificação", getattr(res.diff["eer"], atr),
                    fixo[atr], "especificação C08")
    # Controle 11 (pares em comum) e jackknife
    r_com = _ni(f, escopo_fold(k), "common")
    ps_ca = bootstrap.PairScoreSet(a32, label, sa, sb, n_subjects=S, nan_policy="omit")
    ctl.num(f"C11 {rk}: PairScoreSet.point de A (pares em comum) = eer_a", ps_ca.point(("eer",))["eer"],
            comum.numero(r_com["eer_a"]), f.nomes["ni"])
    jack_ca = np.asarray(ps_ca.evaluate(J, ("eer",))["eer"], dtype=np.float64)
    del ps_ca
    ps_cb = bootstrap.PairScoreSet(b32, label, sa, sb, n_subjects=S, nan_policy="omit")
    ctl.num(f"C11 {rk}: PairScoreSet.point de B (pares em comum) = eer_b", ps_cb.point(("eer",))["eer"],
            comum.numero(r_com["eer_b"]), f.nomes["ni"])
    jack_cb = np.asarray(ps_cb.evaluate(J, ("eer",))["eer"], dtype=np.float64)
    del ps_cb, a32, b32
    log.info("%s: E1 concluído (%.0f s)", rk, time.time() - t0)
    return FoldE1(k=k, comum=res, det_comum=det_comum, jack_reject=jack_cnn - jack_b, jack_comum=jack_ca - jack_cb)


# ============================================================================
# Agregados recalculados (exigem os cinco folds) e controles 4i e 5 (agregado)
# ============================================================================

@dataclass
class Agregados:
    """R3, R5, R6 e R7 agregados; vazios num rascunho com folds parciais."""

    comum: bootstrap.RepetitionsResult | None = None
    joint: dict[str, dict[str, dict[str, Any]]] | None = None   # cenário -> {"a": {...}, "b": {...}, "est_a", "est_b"}
    ind1000: dict[str, dict[str, Any]] | None = None             # cenário -> {"a": {...}, "b": {...}}
    ind10000: dict[str, Any] | None = None
    U_tamanho: int | None = None


def agregar(ex: comum.Execucao, ctl: Controles, cx: Contexto, f: Fontes, e2: Mapping[int, FoldE2],
            e1: Mapping[int, FoldE1], U: np.ndarray | None) -> Agregados:
    """Agregados ``independent`` (média por réplica) e ``joint`` recalculados; controles 4i e 5 (agregado)."""
    out = Agregados()
    if not cx.completo:
        ctl.nao_conferido("C4i (joint do E2) e C5 (agregado dos pares em comum)",
                          "rascunho com folds parciais: os agregados recalculados exigem os cinco folds")
        return out
    ks = cx.todos
    # R3 agregado e controle 5
    out.comum = bootstrap.aggregate_repetitions([e1[k].comum for k in ks], cx.nivel_reg, mode="independent")
    fb = f.nomes["boot"]
    for g in GRUPOS:
        for m in cx.metricas:
            row = _boot_e1(f, "aggregate", "common", g, m)
            e = out.comum.groups[g][m]
            for atr in ("estimate", "ci_low", "ci_high", "std_error", "boot_mean"):
                ctl.num(f"C5 agregado {g} {m}: {atr}", getattr(e, atr), comum.numero(row[atr]), fb)
            ctl.exato(f"C5 agregado {g} {m}: n_valid", int(e.n_valid), int(row["n_valid"]), fb)
    r = _ni(f, "aggregate", "common")
    dc = out.comum.groups["diff"]["eer"]
    for atr, col in (("estimate", "diff_pp"), ("ci_low", "ci_low_pp"), ("ci_high", "ci_high_pp")):
        ctl.num(f"C5 agregado common (nao_inferioridade.csv): {col}", 100 * getattr(dc, atr), comum.numero(r[col]),
                f.nomes["ni"], 100 * cx.tol)
    fixo = _fixo(cx, "c5_agregado_common_pp")
    if fixo is not None:
        for atr, col in (("estimate", "diff_pp"), ("ci_low", "ci_low_pp"), ("ci_high", "ci_high_pp")):
            ctl.num(f"C5 agregado common: {col} = valor da especificação", 100 * getattr(dc, atr), fixo[col],
                    "especificação C08", 100 * cx.tol)
    # R5 (joint) e controle 4i
    out.U_tamanho = int(U.size) if U is not None else None
    for cen in CENARIOS:  # controle 4i: "para os dois cenários"
        pub_meta = f.agr["aggregate"][cen]["joint"]["meta"]
        ctl.exato(f"C4i {cen}: U = n_union_subjects", int(U.size), int(pub_meta["n_union_subjects"]), f.nomes["agr"])
    ctl.exato("C4i U = indivíduos da união (especificação)", int(U.size), int(cx.p["registrado"]["n_individuos_uniao"]),
              "configs/complementar.yaml")
    out.joint, out.ind1000 = {}, {}
    for cen in CENARIOS:
        est_a = {c: float(np.mean([e2[k].orig[cen][c] for k in ks])) for c in chaves_protegidas(cx.alvos)}
        est_b = {m: float(np.mean([e2[k].pu[m] for k in ks])) for m in cx.metricas}
        # Estimativa da diferença: média das cinco estimativas por fold (definição 1), como em aggregate_repetitions.
        est_d = {m: float(np.mean([e2[k].orig[cen][m] - e2[k].pu[m] for k in ks])) for m in cx.metricas}
        aj = {c: media_por_replica([e2[k].aj[cen][c] for k in ks]) for c in chaves_protegidas(cx.alvos)}
        bj = {m: media_por_replica([e2[k].bj[m] for k in ks]) for m in cx.metricas}
        a1 = {c: media_por_replica([e2[k].a[cen][c] for k in ks]) for c in chaves_protegidas(cx.alvos)}
        b1 = {m: media_por_replica([e2[k].b[m] for k in ks]) for m in cx.metricas}
        out.joint[cen] = {"a": aj, "b": bj, "est_a": est_a, "est_b": est_b, "est_d": est_d}
        out.ind1000[cen] = {"a": a1, "b": b1, "est_a": est_a, "est_b": est_b, "est_d": est_d}
        pub = f.agr["aggregate"][cen]["joint"]
        for m in cx.metricas:
            h = _hip(f, cen, m, modo="joint")
            ed = Estimate.from_samples(m, est_d[m], aj[m] - bj[m], cx.nivel_reg)
            nome = f"C4i joint {cen} {m}"
            ctl.num(f"{nome}: diff estimate = hipotese.csv", ed.estimate, comum.numero(h["diff"]), f.nomes["hip"])
            ctl.num(f"{nome}: diff ci_low = hipotese.csv", ed.ci_low, comum.numero(h["ci_low"]), f.nomes["hip"])
            ctl.num(f"{nome}: diff ci_high = hipotese.csv", ed.ci_high, comum.numero(h["ci_high"]), f.nomes["hip"])
            ctl.num(f"{nome}: a estimate = hipotese.csv", est_a[m], comum.numero(h["estimate_protected"]), f.nomes["hip"])
            ctl.num(f"{nome}: b estimate = hipotese.csv", est_b[m], comum.numero(h["estimate_unprotected"]), f.nomes["hip"])
            for g, x in (("a", aj[m]), ("b", bj[m]), ("diff", aj[m] - bj[m])):
                for atr, valor in (("std_error", desvio_padrao(x)), ("boot_mean", float(_finitas(x).mean()))):
                    ctl.num(f"{nome} {g}: {atr} = desempenho_agregado.json", valor, pub[g][m][atr], f.nomes["agr"])
            if cen == STOLEN and m == "eer":
                fixo = _fixo(cx, "c4i_joint_eer_stolen_ic")
                if fixo is not None:
                    ctl.num("C4i joint stolen eer: ci_low = valor da especificação", ed.ci_low, fixo[0], "especificação C08")
                    ctl.num("C4i joint stolen eer: ci_high = valor da especificação", ed.ci_high, fixo[1], "especificação C08")
    out.ind10000 = {"a": {c: media_por_replica([e2[k].a10[c] for k in ks]) for c in chaves_protegidas(cx.alvos)},
                    "b": {m: media_por_replica([e2[k].b10[m] for k in ks]) for m in cx.metricas},
                    "est_a": out.ind1000[STOLEN]["est_a"], "est_b": out.ind1000[STOLEN]["est_b"],
                    "est_d": out.ind1000[STOLEN]["est_d"]}
    arrays = {}
    for cen in CENARIOS:
        for k in ks:
            arrays.update(_arrays_do_cenario(cen, e2[k].aj[cen], e2[k].bj, cx, prefixo=f"{escopo_fold(k)}__"))
        arrays.update(_arrays_do_cenario(cen, out.joint[cen]["a"], out.joint[cen]["b"], cx, prefixo="agregado__"))
    entradas = {f"{k}_{n}": p for k in ks for n, p in e2[k].entradas.items()}
    _gravar_npz(ex.caminho_artefato(cx.p["artefatos"]["e2_replicas_joint_1000"]), arrays,
                _meta_artefato(ex, "todos", entradas, cx.semente_joint_e2, cx.n_boot,
                               {"n_union_subjects": int(U.size)}))
    return out


# ============================================================================
# Montagem das tabelas (depois das três fases)
# ============================================================================

def colecao_de_vetores(cx: Contexto, f: Fontes, e1: Mapping[int, FoldE1], e2: Mapping[int, FoldE2],
                       agr: Agregados) -> dict[tuple[str, str, str, int], Vetor]:
    """Definição 2: R1 e R2 (lidos), R3 (recalculado), R4 (lido), R5 e R6 (recalculados), com a EER de referência
    da definição 4 (``eer_b`` de ``nao_inferioridade.csv`` no E1; ``estimate_unprotected`` de ``hipotese.csv`` no E2)."""
    V: dict[tuple[str, str, str, int], Vetor] = {}

    def por(v: Vetor) -> None:
        V[v.chave] = v

    n = cx.n_boot
    ests = []
    for k in cx.todos:
        r = _ni(f, escopo_fold(k), "independent")
        est = comum.numero(r["eer_a"]) - comum.numero(r["eer_b"])
        ests.append(est)
        por(Vetor(E1, LEITURA_REJECT, escopo_fold(k), n, est, f.rep_e1[f"fold{k}_independent"], comum.numero(r["eer_b"]), "R1"))
    ref = comum.numero(_ni(f, "aggregate", "independent")["eer_b"])
    por(Vetor(E1, LEITURA_REJECT, ESC_IND, n, float(np.mean(ests)), f.rep_e1["aggregate_independent"], ref, "R2"))
    por(Vetor(E1, LEITURA_REJECT, ESC_JOINT, n, float(np.mean(ests)), f.rep_e1["aggregate_joint"], ref, "R2"))
    for k in cx.folds:
        d = e1[k].comum.diff["eer"]
        por(Vetor(E1, LEITURA_COMUM, escopo_fold(k), n, d.estimate, d.samples,
                  comum.numero(_ni(f, escopo_fold(k), "common")["eer_b"]), "R3"))
    if agr.comum is not None:
        d = agr.comum.groups["diff"]["eer"]
        por(Vetor(E1, LEITURA_COMUM, ESC_IND, n, d.estimate, d.samples, comum.numero(_ni(f, "aggregate", "common")["eer_b"]),
                  "R3"))
    thetas = {}
    for k in cx.todos:
        h = _hip(f, STOLEN, "eer", fold=k)
        thetas[k] = comum.numero(h["diff"])
        por(Vetor(E2, LEITURA_E2, escopo_fold(k), n, thetas[k], f.r4[k][f"{STOLEN}__diff__eer"],
                  comum.numero(h["estimate_unprotected"]), "R4"))
    est_agr = float(np.mean([thetas[k] for k in cx.todos]))
    h_ind = _hip(f, STOLEN, "eer", modo="independent")
    por(Vetor(E2, LEITURA_E2, ESC_IND, n, est_agr, media_por_replica([f.r4[k][f"{STOLEN}__diff__eer"] for k in cx.todos]),
              comum.numero(h_ind["estimate_unprotected"]), "R4"))
    if agr.joint is not None:
        j = agr.joint[STOLEN]
        por(Vetor(E2, LEITURA_E2, ESC_JOINT, n, est_agr, j["a"]["eer"] - j["b"]["eer"],
                  comum.numero(_hip(f, STOLEN, "eer", modo="joint")["estimate_unprotected"]), "R5"))
    n10 = cx.n_boot_sens
    for k in cx.folds:
        por(Vetor(E2, LEITURA_E2, escopo_fold(k), n10, thetas[k], np.asarray(e2[k].a10["eer"]) - np.asarray(e2[k].b10["eer"]),
                  V[(E2, LEITURA_E2, escopo_fold(k), n)].eer_ref, "R6"))
    if agr.ind10000 is not None:
        por(Vetor(E2, LEITURA_E2, ESC_IND, n10, est_agr, agr.ind10000["a"]["eer"] - agr.ind10000["b"]["eer"],
                  comum.numero(h_ind["estimate_unprotected"]), "R6"))
    return V


def _delta_de(cx: Contexto, experimento: str) -> float:
    return cx.delta if experimento == E1 else cx.delta2


def tabelas_margem(cx: Contexto, V: Mapping[tuple, Vetor]) -> tuple[list[dict], list[dict], dict]:
    """Definições 3 e 4: ``margem_grade.csv`` (com a contagem de folds do E2) e ``margem_minima.csv``."""
    contagens: dict[tuple[float, int], dict[int, int]] = {}
    for nivel in cx.niveis:
        for rep in (cx.n_boot, cx.n_boot_sens):
            his = [V[(E2, LEITURA_E2, escopo_fold(k), rep)].limites(nivel)[1] for k in cx.todos
                   if (E2, LEITURA_E2, escopo_fold(k), rep) in V]
            if his:
                contagens[(nivel, rep)] = contagens_por_margem(his, cx.grade)
    grade, minima = [], []
    for v in V.values():
        for nivel in cx.niveis:
            linhas = linhas_grade(v, nivel, cx.grade)
            if v.experimento == E2:
                cont = contagens.get((nivel, int(v.replicas)))
                if cont is not None:
                    for r, (i, _) in zip(linhas, cx.grade):
                        r["contagem_folds"] = cont[int(i)]
            grade += linhas
            minima.append(margem_minima(v, nivel, _delta_de(cx, v.experimento)))
    return grade, minima, contagens


@dataclass
class Convencoes:
    linhas: list[dict]
    vetores: dict[tuple[str, int, str], Vetor]        # (escopo, réplicas, convenção) -> ΔEERᶜ_prot (E2)
    larguras_unprot: dict[str, float]                 # escopo -> largura FVC do não protegido
    deslocamentos_e1: dict[str, dict[str, float]]     # leitura -> convenção -> deslocamento no agregado
    dif_max_dois_vs_prot: float


def tabela_convencoes(cx: Contexto, f: Fontes, e1: Mapping[int, FoldE1], e2: Mapping[int, FoldE2], agr: Agregados,
                      V: Mapping[tuple, Vetor]) -> Convencoes:
    """Definição 5: E1 ``reject`` e pares em comum (pontual, dois sistemas), E2 pontual com a convenção nos dois
    sistemas e E2 com intervalo e a convenção só no protegido (ΔEERᶜ_prot)."""
    linhas: list[dict] = []
    deslocamentos: dict[str, dict[str, float]] = {}

    def pontual(experimento: str, leitura: str, por_fold: Mapping[int, tuple[Mapping, Mapping]], agregado: bool) -> None:
        difs = {c: [] for c in CONVENCOES}
        larg_a, larg_b, ea, eb = [], [], {c: [] for c in CONVENCOES}, {c: [] for c in CONVENCOES}
        for k, (A, B) in sorted(por_fold.items()):
            ca = convencoes_de_eer(A["eer"], A["eer_low"], A["eer_high"])
            cb = convencoes_de_eer(B["eer"], B["eer_low"], B["eer_high"])
            la, lb = A["eer_high"] - A["eer_low"], B["eer_high"] - B["eer_low"]
            larg_a.append(la)
            larg_b.append(lb)
            for c in CONVENCOES:
                difs[c].append(ca[c] - cb[c])
                ea[c].append(ca[c])
                eb[c].append(cb[c])
                linhas.append(linha_convencao(experimento, leitura, escopo_fold(k), c, "dois_sistemas", None, ca[c], cb[c],
                                              ca[c] - cb[c], ca["interpolada"] - cb["interpolada"], la, lb))
        if agregado:
            D = {c: float(np.mean(difs[c])) for c in CONVENCOES}
            deslocamentos[leitura] = {c: D[c] - D["interpolada"] for c in CONVENCOES}
            for c in CONVENCOES:
                linhas.append(linha_convencao(experimento, leitura, ESC_IND, c, "dois_sistemas", None, float(np.mean(ea[c])),
                                              float(np.mean(eb[c])), D[c], D["interpolada"], float(np.mean(larg_a)),
                                              float(np.mean(larg_b))))

    rej = {k: (f.e1["per_fold"][str(k)]["thousand"]["systems"]["cnn"]["metrics"]["reject"],
               f.e1["per_fold"][str(k)]["thousand"]["systems"]["openiris"]["metrics"]["reject"]) for k in cx.todos}
    pontual(E1, LEITURA_REJECT, rej, True)
    pontual(E1, LEITURA_COMUM, {k: (e1[k].det_comum["a"], e1[k].det_comum["b"]) for k in cx.folds}, cx.completo)
    dois = {k: (f.desemp[k]["metrics"][STOLEN], f.desemp[k]["metrics"][UNPROT]) for k in cx.todos}
    pontual(E2, LEITURA_E2, dois, True)
    # E2 com intervalo, convenção só no protegido
    larg_u = {escopo_fold(k): f.desemp[k]["metrics"][UNPROT]["eer_high"] - f.desemp[k]["metrics"][UNPROT]["eer_low"]
              for k in cx.todos}
    larg_u[ESC_IND] = larg_u[ESC_JOINT] = float(np.mean([larg_u[escopo_fold(k)] for k in cx.todos]))
    vetores: dict[tuple[str, int, str], Vetor] = {}
    escopos: list[tuple[str, int, dict, dict, float, float, float]] = []
    for k in cx.folds:
        o, pu = e2[k].orig[STOLEN], e2[k].pu
        lp = o["eer_high"] - o["eer_low"]
        escopos.append((escopo_fold(k), cx.n_boot, e2[k].a[STOLEN], e2[k].b, o, pu, lp))
        escopos.append((escopo_fold(k), cx.n_boot_sens, e2[k].a10, e2[k].b10, o, pu, lp))
    if agr.ind1000 is not None:
        o = agr.ind1000[STOLEN]["est_a"]
        pu = agr.ind1000[STOLEN]["est_b"]
        lp = float(np.mean([e2[k].orig[STOLEN]["eer_high"] - e2[k].orig[STOLEN]["eer_low"] for k in cx.todos]))
        escopos.append((ESC_IND, cx.n_boot, agr.ind1000[STOLEN]["a"], agr.ind1000[STOLEN]["b"], o, pu, lp))
        escopos.append((ESC_IND, cx.n_boot_sens, agr.ind10000["a"], agr.ind10000["b"], o, pu, lp))
        escopos.append((ESC_JOINT, cx.n_boot, agr.joint[STOLEN]["a"], agr.joint[STOLEN]["b"], o, pu, lp))
    for escopo, rep, a, b, o, pu, lp in escopos:
        fold = fold_do_escopo(escopo)
        if fold is not None:
            ponto = {c: float(eer_na_convencao(o, c)) - float(pu["eer"]) for c in CONVENCOES}
        else:  # média das cinco estimativas por fold (definição 1)
            ponto = {c: float(np.mean([float(eer_na_convencao(e2[k].orig[STOLEN], c)) - float(e2[k].pu["eer"])
                                       for k in cx.todos])) for c in CONVENCOES}
        for c in CONVENCOES:
            chave = (E2, LEITURA_E2, escopo, int(rep))
            if c == "interpolada" and chave in V:
                x = V[chave].x  # R4 é sempre o vetor gravado; R5 e R6 são os recalculados
            else:
                x = np.asarray(eer_na_convencao(a, c), dtype=np.float64) - np.asarray(b["eer"], dtype=np.float64)
            v = Vetor(E2, LEITURA_E2, escopo, int(rep), ponto[c], x, origem="R7" if c != "interpolada" else "")
            vetores[(escopo, int(rep), c)] = v
            for nivel in cx.niveis:
                lo, hi = v.limites(nivel)
                dd = decisao(lo, hi, cx.delta2, ponto[c], nivel)
                linhas.append(linha_convencao(E2, LEITURA_E2, escopo, c, "protegido", int(rep),
                                              float(eer_na_convencao(o, c)), float(pu["eer"]), ponto[c],
                                              ponto["interpolada"], lp, larg_u[escopo], nivel, lo, hi,
                                              bool(dd["non_inferior"])))
    dif_max = 0.0
    for k in cx.folds:
        pt = f.desemp[k]["metrics"]
        cu = convencoes_de_eer(pt[UNPROT]["eer"], pt[UNPROT]["eer_low"], pt[UNPROT]["eer_high"])
        for c in CONVENCOES:
            dois_c = float(eer_na_convencao(pt[STOLEN], c)) - cu[c]
            prot_c = float(eer_na_convencao(pt[STOLEN], c)) - pt[UNPROT]["eer"]
            dif_max = max(dif_max, abs(dois_c - prot_c))
    return Convencoes(linhas=linhas, vetores=vetores, larguras_unprot=larg_u, deslocamentos_e1=deslocamentos,
                      dif_max_dois_vs_prot=dif_max)


def tabela_diagnostico(cx: Contexto, V: Mapping[tuple, Vetor]) -> tuple[list[dict], dict, dict[int, dict]]:
    """Definição 6: ``diagnostico_folds_e2.csv`` e ``heterogeneidade_e2.json`` (R4, token comprometido, EER)."""
    linhas, por_fold = [], {}
    for k in cx.todos:
        v = V[(E2, LEITURA_E2, escopo_fold(k), cx.n_boot)]
        d = diagnostico_fold(v.estimativa, v.x, cx.delta2, cx.nivel_bonf)
        por_fold[k] = d
        linhas.append({"escopo": escopo_fold(k), "fold_relatorio": comum.rotulo_fold(k), "theta_pp": _pp(d["theta"]),
                       "se_pp": _pp(d["se"]), "lim_sup_95_pp": _pp(d["lim_sup_95"]), "lim_sup_90_pp": _pp(d["lim_sup_90"]),
                       "lim_sup_bonferroni_pp": _pp(d["lim_sup_bonferroni"]), "frac_ge_delta2": d["frac_ge_delta2"],
                       "z": d["z"], "meia_largura_ic95_pp": _pp(d["meia_largura_95"]), "n_validas": d["n_validas"]})
    het = heterogeneidade([por_fold[k]["theta"] for k in cx.todos], [por_fold[k]["se"] for k in cx.todos],
                          int(cx.p["heterogeneidade"]["graus_de_liberdade"]))
    het.update({"efeito_comum_pp": _pp(het["efeito_comum"]), "se_efeito_comum_pp": _pp(het["se_efeito_comum"]),
                "uso": "descritivo: nenhum limiar de p é usado e nada é decidido; θ̄ não é comparado com δ₂ e não "
                       "recebe intervalo", "aviso": FRASE_Q_PODER, "independencia": FRASE_INDEPENDENCIA,
                "folds": [comum.rotulo_fold(k) for k in cx.todos]})
    return linhas, het, por_fold


def tabela_poder(cx: Contexto, diag: Mapping[int, dict], V: Mapping[tuple, Vetor]) -> tuple[list[dict], dict]:
    """Definição 7: poder por fold e do agregado na grade de efeitos, Δ₈₀ e a distribuição da contagem."""
    pp = cx.p["poder"]
    efeitos = grade_de_efeitos(pp["efeito_inicio_pp"], pp["efeito_fim_pp"], pp["efeito_passo_pp"])
    linhas = []
    ses = {escopo_fold(k): diag[k]["se"] for k in cx.todos}
    ses[ESC_IND] = desvio_padrao(V[(E2, LEITURA_E2, ESC_IND, cx.n_boot)].x)
    for escopo, se in ses.items():
        for epp, e in efeitos:
            linhas.append({"escopo": escopo, "efeito_pp": epp, "poder": poder(cx.delta2, e, se, cx.z_alfa),
                           "delta80_pp": _pp(delta80(cx.delta2, se, cx.z_alfa, cx.z_poder)), "natureza": FRASE_PODER_NATUREZA})
    contagem = {}
    for epp, e in efeitos:
        ps = [poder(cx.delta2, e, diag[k]["se"], cx.z_alfa) for k in cx.todos]
        dist = distribuicao_da_contagem(ps)
        contagem[epp] = {"n_esperado": float(sum(ps)), "p_todos": float(dist[-1])}
        linha = {"escopo": "contagem", "efeito_pp": epp, "n_esperado": float(sum(ps)), "natureza": FRASE_PODER_NATUREZA}
        for j, pj in enumerate(dist):
            linha[f"p_n_{j}"] = float(pj)
        linhas.append(linha)
    d80 = {escopo: delta80(cx.delta2, se, cx.z_alfa, cx.z_poder) for escopo, se in ses.items()}
    return linhas, {"efeitos": efeitos, "contagem": contagem, "delta80": d80}


def tabela_monte_carlo(cx: Contexto, V: Mapping[tuple, Vetor]) -> tuple[list[dict], dict[tuple, dict]]:
    """Definição 8: ``erro_monte_carlo.csv`` (limites e intervalos em fração)."""
    linhas, idx = [], {}
    for v in V.values():
        qs = cx.quantis_e1 if v.experimento == E1 else cx.quantis_e2
        for q in qs:
            mc = intervalo_monte_carlo(v.x, q, _delta_de(cx, v.experimento), cx.cobertura, cx.niveis, cx.nivel_bonf)
            idx[(*v.chave, float(q))] = mc
            linhas.append({"experimento": v.experimento, "leitura": v.leitura, "escopo": v.escopo, "replicas": int(v.replicas),
                           "quantil": float(q), "limite": mc["limite"], "l": mc["l"], "u": mc["u"], "mc_inf": mc["mc_inf"],
                           "mc_sup": mc["mc_sup"], "cobertura": mc["cobertura"], "no_extremo": mc["no_extremo"],
                           "margem_dentro": mc["margem_dentro"]})
    return linhas, idx


def _q(cx: Contexto, lado: str) -> float:
    """Quantis usados pelas regras: 0,975 (95%), 0,95 (90%) e 0,995 (Bonferroni), tirados dos níveis do bloco."""
    if lado == "95":
        return 1.0 - (1.0 - cx.nivel_reg) / 2.0
    if lado == "90":
        return 1.0 - (1.0 - min(cx.niveis)) / 2.0
    return 1.0 - (1.0 - cx.nivel_bonf) / 2.0


def _mc_por_q(idx: Mapping[tuple, dict], chave: tuple, q: float) -> dict | None:
    for (e, l, s, r, qq), mc in idx.items():
        if (e, l, s, r) == chave and abs(qq - q) < 1e-9:
            return mc
    return None


def tabela_regras(cx: Contexto, idx: Mapping[tuple, dict]) -> tuple[list[dict], dict[int, dict[str, str]]]:
    """Definição 9: ``regras.csv`` com R4 e com R6 (só com os cinco folds)."""
    linhas, conclusoes = [], {}
    q95, q90, qb = _q(cx, "95"), _q(cx, "90"), _q(cx, "bonf")
    for rep in (cx.n_boot, cx.n_boot_sens):
        folds = {}
        for k in cx.todos:
            chave = (E2, LEITURA_E2, escopo_fold(k), rep)
            mcs = {q: _mc_por_q(idx, chave, q) for q in (q95, q90, qb)}
            if all(v is not None for v in mcs.values()):
                folds[k] = mcs
        if len(folds) != cx.n_folds:
            continue
        agr = _mc_por_q(idx, (E2, LEITURA_E2, ESC_IND, rep), q95)
        joint = _mc_por_q(idx, (E2, LEITURA_E2, ESC_JOINT, rep), q95) if rep == cx.n_boot else None
        ls = linhas_regras(folds, {q95: agr} if agr else None, {q95: joint} if joint else None, rep, cx.delta2, q95, q90, qb)
        linhas += ls
        conclusoes[rep] = {l["regra"]: l["conclusao"] for l in ls}
        conclusoes[f"ruido_{rep}"] = {l["regra"]: l["margem_dentro_ruido"] for l in ls}
    return linhas, conclusoes


def tabela_limites_10000(cx: Contexto, e2: Mapping[int, FoldE2], agr: Agregados, f: Fontes) -> list[dict]:
    """Definição 11: ``limites_10000.csv``, lado a lado com 1.000 réplicas (token comprometido)."""
    nomes = nomes_item_11(cx.alvos)
    escopos: list[tuple[str, dict, dict, dict, dict, dict]] = []
    for k in cx.folds:
        escopos.append((escopo_fold(k), e2[k].a[STOLEN], e2[k].b, e2[k].a10, e2[k].b10,
                        {"a": e2[k].orig[STOLEN], "b": e2[k].pu}))
    if agr.ind1000 is not None:
        escopos.append((ESC_IND, agr.ind1000[STOLEN]["a"], agr.ind1000[STOLEN]["b"], agr.ind10000["a"], agr.ind10000["b"], None))
    qs = cx.quantis_e2
    linhas = []
    for escopo, a1, b1, a10, b10, pontos in escopos:
        s1 = estatisticas_item_11(a1, b1, cx.alvos)
        s10 = estatisticas_item_11(a10, b10, cx.alvos)
        if pontos is not None:
            p = estatisticas_item_11(pontos["a"], pontos["b"], cx.alvos)
        else:
            por_k = [estatisticas_item_11(e2[k].orig[STOLEN], e2[k].pu, cx.alvos) for k in cx.todos]
            p = {n: float(np.mean([float(d[n]) for d in por_k])) for n in nomes}
        for n in nomes:
            eh_eer = n.startswith("eer_")
            linha: dict[str, Any] = {"estatistica": n, "escopo": escopo, "estimativa_pp": _pp(float(p[n]))}
            for rep, s in ((cx.n_boot, s1), (cx.n_boot_sens, s10)):
                x = s[n]
                suf = f"_{rep}"
                lo95, hi95 = percentile_ci(x, cx.nivel_reg)
                lo90, hi90 = percentile_ci(x, min(cx.niveis))
                fx = _finitas(x)
                linha.update({f"se_pp{suf}": _pp(desvio_padrao(x)), f"ci95_low_pp{suf}": _pp(lo95), f"ci95_high_pp{suf}": _pp(hi95),
                              f"ci90_low_pp{suf}": _pp(lo90), f"ci90_high_pp{suf}": _pp(hi90),
                              f"q995_pp{suf}": _pp(percentile_ci(x, cx.nivel_bonf)[1]),
                              f"frac_ge_delta2{suf}": float((fx >= cx.delta2).sum() / fx.size) if eh_eer and fx.size else None,
                              f"n_validas{suf}": int(fx.size)})
                for q in qs:
                    mc = intervalo_monte_carlo(x, q, cx.delta2, cx.cobertura, cx.niveis, cx.nivel_bonf)
                    linha[f"mc_inf_q{q:g}_pp{suf}"] = _pp(mc["mc_inf"])
                    linha[f"mc_sup_q{q:g}_pp{suf}"] = _pp(mc["mc_sup"])
            linhas.append(linha)
    return linhas


def contagem_convencoes(cx: Contexto, conv: Convencoes) -> dict[str, int]:
    """Contagem de folds (recalculados) com limite superior de 95% abaixo de δ₂ em cada convenção (1.000 réplicas)."""
    out = {}
    for c in CONVENCOES:
        his = [conv.vetores[(escopo_fold(k), cx.n_boot, c)].limites(cx.nivel_reg)[1] for k in cx.folds
               if (escopo_fold(k), cx.n_boot, c) in conv.vetores]
        out[c] = int(sum(1 for h in his if h < cx.delta2))
    return out


def tabelas_robustez(cx: Contexto, V: Mapping[tuple, Vetor], conv: Convencoes, contagens: Mapping, regras: Mapping,
                     ) -> tuple[list[dict], list[dict], dict]:
    """Definição 16: ``robustez_escolhas.csv`` (uma opção por vez) e ``multiverso.csv`` (produto das opções com IC)."""
    # E1
    v = V[(E1, LEITURA_REJECT, ESC_IND, cx.n_boot)]
    lo, hi = v.limites(cx.nivel_reg)
    rot = rotulo_da_decisao(decisao(lo, hi, cx.delta, v.estimativa, cx.nivel_reg), LEITURA_REJECT)
    grade = []
    for i, delta in cx.grade:
        grade.append((int(i) / 100.0, rotulo_da_decisao(decisao(lo, hi, delta, v.estimativa, cx.nivel_reg), LEITURA_REJECT)))
    lo90, hi90 = v.limites(min(cx.niveis))
    r1: dict[str, Any] = {"rotulo": rot, "grade": grade, "lo": lo, "hi": hi, "delta": cx.delta,
                          "rotulo_90": rotulo_da_decisao(decisao(lo90, hi90, cx.delta, v.estimativa, min(cx.niveis)), LEITURA_REJECT),
                          "deslocamentos": conv.deslocamentos_e1[LEITURA_REJECT]}
    vj = V[(E1, LEITURA_REJECT, ESC_JOINT, cx.n_boot)]
    lj, hj = vj.limites(cx.nivel_reg)
    r1["rotulo_joint"] = rotulo_da_decisao(decisao(lj, hj, cx.delta, vj.estimativa, cx.nivel_reg), LEITURA_REJECT)
    vc = V.get((E1, LEITURA_COMUM, ESC_IND, cx.n_boot))
    if vc is not None:
        lc, hc = vc.limites(cx.nivel_reg)
        dc = decisao(lc, hc, cx.delta, vc.estimativa, cx.nivel_reg)
        r1["rotulo_comum"] = rotulo_da_decisao(dc, LEITURA_COMUM)
        r1["rotulo_comum_base"] = dc["verdict"]
    linhas = linhas_robustez_e1(r1, cx.delta_pp)
    # E2
    cont95 = contagens[(cx.nivel_reg, cx.n_boot)]
    i_reg = int(round(cx.delta2_pp * 100))
    m = int(cont95[i_reg])
    r2: dict[str, Any] = {"contagem": m, "n_folds": cx.n_folds, "faixas": faixas_da_contagem(cx.grade, cont95),
                          "contagem_90": int(contagens[(min(cx.niveis), cx.n_boot)][i_reg])}
    cc = contagem_convencoes(cx, conv)
    r2["contagem_convencao"] = {c: cc[c] for c in CONV_ALTERNATIVAS} if cx.folds else {}
    c10 = contagens.get((cx.nivel_reg, cx.n_boot_sens))
    r2["contagem_10000"] = int(c10[i_reg]) if c10 is not None and cx.completo else None
    r2["regras"] = {k: v for k, v in regras.get(cx.n_boot, {}).items()
                    if k in ("todos os folds", "agregado estratificado", "algum fold com Bonferroni")}
    va = V[(E2, LEITURA_E2, ESC_IND, cx.n_boot)]
    la, ha = va.limites(cx.nivel_reg)
    r2["rotulo_independent"] = rotulo_da_decisao(decisao(la, ha, cx.delta2, va.estimativa, cx.nivel_reg), LEITURA_E2)
    vj2 = V.get((E2, LEITURA_E2, ESC_JOINT, cx.n_boot))
    if vj2 is not None:
        l2, h2 = vj2.limites(cx.nivel_reg)
        r2["rotulo_joint"] = rotulo_da_decisao(decisao(l2, h2, cx.delta2, vj2.estimativa, cx.nivel_reg), LEITURA_E2)
    linhas += linhas_robustez_e2(r2, cx.delta2_pp)
    # multiverso (margem registrada)
    multi = []
    for (exp, leitura, escopo, rep), vv in V.items():
        if exp != E1:
            continue
        for nivel in cx.niveis:
            l_, h_ = vv.limites(nivel)
            d = decisao(l_, h_, cx.delta, vv.estimativa, nivel)
            multi.append({"experimento": E1, "leitura": leitura, "escopo": escopo, "nivel": nivel, "replicas": rep,
                          "convencao": "interpolada", "ci_low_pp": _pp(l_), "ci_high_pp": _pp(h_),
                          "nao_inferior": bool(d["non_inferior"]), "superior": bool(d["superior"]),
                          "inferior": bool(d["inferior"]), "rotulo": rotulo_da_decisao(d, leitura)})
    chaves_e2 = set(conv.vetores)
    for k in cx.todos:  # interpolada com R4 nos folds que não foram recalculados (rascunho)
        for rep in (cx.n_boot,):
            if (escopo_fold(k), rep, "interpolada") not in chaves_e2 and (E2, LEITURA_E2, escopo_fold(k), rep) in V:
                conv.vetores[(escopo_fold(k), rep, "interpolada")] = V[(E2, LEITURA_E2, escopo_fold(k), rep)]
    if (ESC_IND, cx.n_boot, "interpolada") not in conv.vetores:
        conv.vetores[(ESC_IND, cx.n_boot, "interpolada")] = V[(E2, LEITURA_E2, ESC_IND, cx.n_boot)]
    for (escopo, rep, c), vv in sorted(conv.vetores.items(), key=lambda kv: (kv[0][0], kv[0][1], CONVENCOES.index(kv[0][2]))):
        for nivel in cx.niveis:
            l_, h_ = vv.limites(nivel)
            d = decisao(l_, h_, cx.delta2, vv.estimativa, nivel)
            multi.append({"experimento": E2, "leitura": LEITURA_E2, "escopo": escopo, "nivel": nivel, "replicas": rep,
                          "convencao": c, "ci_low_pp": _pp(l_), "ci_high_pp": _pp(h_),
                          "nao_inferior": bool(d["non_inferior"]), "superior": bool(d["superior"]),
                          "inferior": bool(d["inferior"]), "rotulo": rotulo_da_decisao(d, LEITURA_E2)})
    return linhas, multi, {"e1": r1, "e2": r2, "contagem_convencoes": cc}


def tabela_ponto_de_operacao(cx: Contexto, e2: Mapping[int, FoldE2]) -> list[dict]:
    """Definição 13: ``e2_ponto_de_operacao.csv`` (amostra original) e linhas de agregado (média descritiva)."""
    cols = ("limiar", "fmr_realizada", "fnmr_conservadora", "fmr_vizinho", "fnmr_vizinho", "lambda", "fnmr_fmr_igual",
            "desconto_discretizacao")
    linhas = []
    for sistema in (UNPROT, STOLEN, SECRET):
        for t in cx.alvos:
            for k in cx.folds:
                op = e2[k].op[(sistema, t)]
                linhas.append({"escopo": escopo_fold(k), "fold_relatorio": comum.rotulo_fold(k), "sistema": sistema,
                               "alvo": t, **{c: op[c] for c in cols}})
            if cx.completo:
                ag = {c: float(np.mean([e2[k].op[(sistema, t)][c] for k in cx.todos]))
                      for c in ("fmr_realizada", "fnmr_conservadora", "fnmr_fmr_igual", "desconto_discretizacao")}
                linhas.append({"escopo": "agregado", "fold_relatorio": "média dos cinco folds", "sistema": sistema, "alvo": t,
                               **{c: ag.get(c) for c in cols}})
    return linhas


def tabela_desfechos(cx: Contexto, f: Fontes, e2: Mapping[int, FoldE2], agr: Agregados) -> list[dict]:
    """Definição 14: ``e2_desfechos_lado_a_lado.csv``."""
    linhas = []
    rotulo = {STOLEN: "hipótese (token comprometido)", SECRET: "descritiva de dois fatores"}

    def linha(cen, escopo, metrica, va, vb, dif: Mapping[str, float], razao: Estimate | None, pont_igual=None) -> dict:
        out = {"comparacao": cen, "rotulo": rotulo[cen], "escopo": escopo, "metrica": metrica,
               "valor_protegido": float(va), "valor_nao_protegido": float(vb), "diferenca_pp": _pp(dif["estimate"]),
               "diferenca_ic_low_pp": _pp(dif["ci_low"]), "diferenca_ic_high_pp": _pp(dif["ci_high"]),
               "razao": None, "razao_ic_low": None, "razao_ic_high": None, "piora_relativa": None,
               "piora_relativa_ic_low": None, "piora_relativa_ic_high": None, "n_validas_razao": None,
               "diferenca_pontual_fmr_igual_nos_dois_pp": _pp(pont_igual) if pont_igual is not None else None}
        if razao is not None:
            out.update(razao=razao.estimate, razao_ic_low=razao.ci_low, razao_ic_high=razao.ci_high,
                       piora_relativa=razao.estimate - 1.0, piora_relativa_ic_low=razao.ci_low - 1.0,
                       piora_relativa_ic_high=razao.ci_high - 1.0, n_validas_razao=razao.n_valid)
        return out

    for cen in CENARIOS:
        for m in cx.metricas:  # três primeiras métricas: diferença lida de hipotese.csv, sem recálculo
            for k in cx.todos:
                h = _hip(f, cen, m, fold=k)
                ea, eb = comum.numero(h["estimate_protected"]), comum.numero(h["estimate_unprotected"])
                r = razao_com_ic(ea, eb, f.r4[k][f"{cen}__a__{m}"], f.r4[k][f"{cen}__b__{m}"], cx.nivel_reg)
                linhas.append(linha(cen, escopo_fold(k), m, ea, eb, {"estimate": comum.numero(h["diff"]),
                                    "ci_low": comum.numero(h["ci_low"]), "ci_high": comum.numero(h["ci_high"])}, r))
            h = _hip(f, cen, m, modo="independent")
            ests_a = [comum.numero(_hip(f, cen, m, fold=k)["estimate_protected"]) for k in cx.todos]
            ests_b = [comum.numero(_hip(f, cen, m, fold=k)["estimate_unprotected"]) for k in cx.todos]
            r = razao_agregada(ests_a, ests_b, [f.r4[k][f"{cen}__a__{m}"] for k in cx.todos],
                               [f.r4[k][f"{cen}__b__{m}"] for k in cx.todos], cx.nivel_reg)
            linhas.append(linha(cen, ESC_IND, m, comum.numero(h["estimate_protected"]), comum.numero(h["estimate_unprotected"]),
                                {"estimate": comum.numero(h["diff"]), "ci_low": comum.numero(h["ci_low"]),
                                 "ci_high": comum.numero(h["ci_high"])}, r))
            if agr.joint is not None:
                h = _hip(f, cen, m, modo="joint")
                j = agr.joint[cen]
                r = razao_com_ic(float(np.mean(ests_a)), float(np.mean(ests_b)), j["a"][m], j["b"][m], cx.nivel_reg)
                linhas.append(linha(cen, ESC_JOINT, m, comum.numero(h["estimate_protected"]),
                                    comum.numero(h["estimate_unprotected"]),
                                    {"estimate": comum.numero(h["diff"]), "ci_low": comum.numero(h["ci_low"]),
                                     "ci_high": comum.numero(h["ci_high"])}, r))
        for t in cx.alvos:  # FMR igual: FNMR_igual(protegido) − FNMR_conservadora(não protegido), com IC
            mi, mc = nome_fmr_igual(t), bootstrap.fnmr_at_fmr_name(t)
            pa, pb, reps_a, reps_b, pont = [], [], [], [], []
            for k in cx.folds:
                a_pt, b_pt = e2[k].orig[cen][mi], e2[k].pu[mc]
                xa, xb = e2[k].a[cen][mi], e2[k].b[mc]
                dif = Estimate.from_samples(mi, a_pt - b_pt, np.asarray(xa) - np.asarray(xb), cx.nivel_reg)
                igual_u = e2[k].op[(UNPROT, t)]["fnmr_fmr_igual"]
                linhas.append(linha(cen, escopo_fold(k), mi, a_pt, b_pt, dif.to_dict(), razao_com_ic(a_pt, b_pt, xa, xb, cx.nivel_reg),
                                    a_pt - igual_u))
                pa.append(a_pt)
                pb.append(b_pt)
                reps_a.append(xa)
                reps_b.append(xb)
                pont.append(a_pt - igual_u)
            if cx.completo:
                est = float(np.mean([x - y for x, y in zip(pa, pb)]))
                dif = Estimate.from_samples(mi, est, media_por_replica([np.asarray(x) - np.asarray(y) for x, y in zip(reps_a, reps_b)]),
                                            cx.nivel_reg)
                linhas.append(linha(cen, ESC_IND, mi, float(np.mean(pa)), float(np.mean(pb)), dif.to_dict(),
                                    razao_agregada(pa, pb, reps_a, reps_b, cx.nivel_reg), float(np.mean(pont))))
    return linhas


def tabela_transferencia(cx: Contexto, e2: Mapping[int, FoldE2]) -> list[dict]:
    """Definição 15: ``e2_transferencia_limiar.csv`` (limiares da validação; IC percentil de 95%)."""
    rot = cx.p["transferencia"]["limiares"]
    linhas = []

    def linha(sistema, t, escopo, limiar, fmr: Estimate, fnmr: Estimate, dif: Estimate | None) -> dict:
        return {"sistema": sistema, "rotulo": rot.get(sistema, {}).get("rotulo", ROTULO_SISTEMA[sistema]),
                "chave": chave_alvo(t), "alvo": t, "escopo": escopo, "limiar": limiar,
                "fmr_teste": fmr.estimate, "fmr_ic_low": fmr.ci_low, "fmr_ic_high": fmr.ci_high,
                "fnmr_teste": fnmr.estimate, "fnmr_ic_low": fnmr.ci_low, "fnmr_ic_high": fnmr.ci_high,
                "dif_fnmr_pp": _pp(dif.estimate) if dif else None, "dif_fnmr_ic_low_pp": _pp(dif.ci_low) if dif else None,
                "dif_fnmr_ic_high_pp": _pp(dif.ci_high) if dif else None,
                "fmr_teste_acima_do_alvo": bool(fmr.estimate > t), "n_replicas_validas": int(min(fmr.n_valid, fnmr.n_valid))}

    for sistema in (UNPROT, STOLEN, SECRET):
        for t in cx.alvos:
            for k in cx.folds:
                tr, tu = e2[k].transf[(sistema, t)], e2[k].transf[(UNPROT, t)]
                fe = Estimate.from_samples("fmr", tr["fmr"], tr["fmr_rep"], cx.nivel_reg)
                ne = Estimate.from_samples("fnmr", tr["fnmr"], tr["fnmr_rep"], cx.nivel_reg)
                de = (Estimate.from_samples("dif", tr["fnmr"] - tu["fnmr"], tr["fnmr_rep"] - tu["fnmr_rep"], cx.nivel_reg)
                      if sistema != UNPROT else None)
                linhas.append(linha(sistema, t, escopo_fold(k), tr["limiar"], fe, ne, de))
            if cx.completo:
                trs = [e2[k].transf[(sistema, t)] for k in cx.todos]
                tus = [e2[k].transf[(UNPROT, t)] for k in cx.todos]
                fe = Estimate.from_samples("fmr", float(np.mean([r["fmr"] for r in trs])),
                                           media_por_replica([r["fmr_rep"] for r in trs]), cx.nivel_reg)
                ne = Estimate.from_samples("fnmr", float(np.mean([r["fnmr"] for r in trs])),
                                           media_por_replica([r["fnmr_rep"] for r in trs]), cx.nivel_reg)
                de = None
                if sistema != UNPROT:
                    de = Estimate.from_samples("dif", float(np.mean([r["fnmr"] - u["fnmr"] for r, u in zip(trs, tus)])),
                                               media_por_replica([r["fnmr_rep"] - u["fnmr_rep"] for r, u in zip(trs, tus)]),
                                               cx.nivel_reg)
                linhas.append(linha(sistema, t, ESC_IND, None, fe, ne, de))
    return linhas


def conferir_c03(ex: comum.Execucao, ctl: Controles, cx: Contexto, linhas: Sequence[Mapping[str, Any]]) -> str:
    """Coordenação 5.1, regra 2: as linhas ``unprotected`` da transferência têm de ser iguais (1e-12) às do bloco
    C03 (``limiar_a_priori.csv``, sistema ``cnn``, linha L1). Só roda quando a saída OFICIAL de C03 existe
    (``PROCEDENCIA.json`` com ``oficial`` e ``concluida`` verdadeiros); senão registra "não conferido"."""
    pasta = Path(ex.cfg.paths.results) / comum.SUBPASTA / "e1_alcance"
    csv_c03 = pasta / "limiar_a_priori.csv"
    proc = pasta / "PROCEDENCIA.json"
    ok = False
    if csv_c03.is_file() and proc.is_file():
        try:
            p = json.loads(proc.read_text(encoding="utf-8"))
            ok = bool(p.get("oficial")) and bool(p.get("concluida"))
        except (OSError, ValueError):
            ok = False
    if not ok:
        ctl.nao_conferido("C03 x C08: transferência do limiar do sistema A sem proteção", NAO_CONFERIDO_C03)
        return NAO_CONFERIDO_C03
    ex.entrada(proc)
    c03 = comum.linhas_csv(ex.entrada(csv_c03))
    fonte = _rel(ex, csv_c03)
    n = 0
    for r in linhas:
        if r["sistema"] != UNPROT:
            continue
        escopo = r["escopo"] if r["escopo"] != ESC_IND else "agregado"
        alvo = _linha(c03, sistema="cnn", linha="L1", chave=r["chave"], escopo=escopo)
        pares = [("fmr_teste", "fmr_teste"), ("fmr_ic_low", "fmr_ic_inferior"), ("fmr_ic_high", "fmr_ic_superior"),
                 ("fnmr_teste", "fnmr_teste"), ("fnmr_ic_low", "fnmr_ic_inferior"), ("fnmr_ic_high", "fnmr_ic_superior")]
        if r["limiar"] is not None:
            pares.append(("limiar", "limiar"))
        for meu, deles in pares:
            ctl.num(f"C03 x C08 {r['escopo']} {r['chave']}: {meu}", r[meu], comum.numero(alvo[deles]), fonte, 1e-12)
            n += 1
    return f"conferido com a saída oficial de C03 ({n} números iguais com tolerância de 1e-12)"


def tabela_precisao(cx: Contexto, V: Mapping[tuple, Vetor]) -> list[dict]:
    """Definição 17: E1 ``reject`` (folds, ``independent`` e ``joint``), pares em comum e E2 (1.000 réplicas)."""
    return [precisao(v, _delta_de(cx, v.experimento), cx.z_alfa, cx.z_poder) for v in V.values() if v.replicas == cx.n_boot]


def tabela_fluxo(cx: Contexto, f: Fontes) -> list[dict]:
    """Definição 18: ``fluxo_unidades.csv`` (cinco folds e total), só com metadados publicados."""
    linhas = []
    for k in cx.todos:
        cp = _hyp_fold(f, k)["common_pairs"]
        m = f.desemp[k]["metrics"]
        n_nan = sum(int(m[s]["n_nan_genuine"]) + int(m[s]["n_nan_impostor"]) for s in (UNPROT, STOLEN, SECRET))
        linhas.append(linha_fluxo(k, f.pares_meta[k], int(f.subjects[k].size), f.n_imagens[k], _falha(f, k, "cnn"),
                                  _falha(f, k, "openiris"), int(cp["n_genuine_used"]), int(cp["n_impostor_used"]),
                                  int(f.desemp[k]["n_genuine"]), int(f.desemp[k]["n_impostor"]), n_nan))
    return linhas + [linha_fluxo_total(linhas)]


def tabela_bca(cx: Contexto, V: Mapping[tuple, Vetor], e1: Mapping[int, FoldE1], e2: Mapping[int, FoldE2]
               ) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Definição 21: ``bca.csv`` e as séries do jackknife (artefato ``jackknife.npz``)."""
    linhas: list[dict] = []
    jack: dict[str, np.ndarray] = {}
    fontes = {
        (E1, LEITURA_REJECT): {k: e1[k].jack_reject for k in cx.folds},
        (E1, LEITURA_COMUM): {k: e1[k].jack_comum for k in cx.folds},
        (E2, LEITURA_E2): {k: e2[k].jack_e2 for k in cx.folds},
    }
    for k in cx.folds:
        jack[f"cnn_reject__{escopo_fold(k)}__eer"] = e2[k].jack_cnn
    for (exp, leitura), thetas in fontes.items():
        for k, th in thetas.items():
            jack[f"{exp}_{leitura}__{escopo_fold(k)}__theta"] = th
        reps = (cx.n_boot, cx.n_boot_sens) if exp == E2 else (cx.n_boot,)
        delta = _delta_de(cx, exp)
        escopos = [(escopo_fold(k), influencias(thetas[k]), bool(np.all(np.isfinite(thetas[k])))) for k in sorted(thetas)]
        if cx.completo and len(thetas) == cx.n_folds:
            u = np.concatenate([influencias(thetas[k]) / float(cx.n_folds) for k in sorted(thetas)])
            escopos.append((ESC_IND, u, bool(all(np.all(np.isfinite(thetas[k])) for k in thetas))))
        for escopo, u, finitos in escopos:
            for rep in reps:
                v = V.get((exp, leitura, escopo, rep))
                if v is None:
                    continue
                for nivel in cx.niveis:
                    b = bca(v.x, v.estimativa, u, finitos, nivel, delta, leitura)
                    linhas.append({"experimento": exp, "leitura": leitura, "escopo": escopo, "replicas": rep, **b})
    return linhas, jack


def tabela_reproducao(ctl: Controles, cx: Contexto, f: Fontes, e2: Mapping[int, FoldE2], agr: Agregados) -> list[dict]:
    """Definição 10: ``reproducao_hipotese_e2.csv`` (publicado x reproduzido por histogramas), com ``ok``."""
    linhas = []
    atrs = ("estimate", "ci_low", "ci_high", "std_error", "boot_mean")

    def comparar(escopo, cen, g, m, e_rep: Estimate, pub: Mapping[str, float], max_dif: float) -> None:
        ok = True
        for atr in atrs:
            if abs(getattr(e_rep, atr) - float(pub[atr])) > cx.tol:
                ok = False
        if _finito(max_dif) and max_dif > cx.tol:
            ok = False
        for atr in atrs:
            ctl.num(f"C4h/C4i reprodução {escopo} {cen} {g} {m}: {atr}", getattr(e_rep, atr), pub[atr],
                    "reproducao_hipotese_e2.csv (publicado)")
        linha = {"escopo": escopo, "cenario": cen, "grupo": g, "metrica": m}
        for atr in atrs:
            linha[f"{atr}_pub"] = float(pub[atr])
            linha[f"{atr}_rep"] = float(getattr(e_rep, atr))
        linha["max_dif_replicas"] = max_dif
        linha["ok"] = ok
        linhas.append(linha)

    def publicado(cen, g, m, fold=None, modo=None) -> dict:
        h = _hip(f, cen, m, fold=fold, modo=modo)
        fonte = f.desemp[fold]["bootstrap"][cen][g][m] if fold is not None else f.agr["aggregate"][cen][modo][g][m]
        est = {"a": "estimate_protected", "b": "estimate_unprotected", "diff": "diff"}[g]
        out = {"estimate": comum.numero(h[est]), "ci_low": fonte["ci_low"], "ci_high": fonte["ci_high"],
               "std_error": fonte["std_error"], "boot_mean": fonte["boot_mean"]}
        if g == "diff":
            out["ci_low"], out["ci_high"] = comum.numero(h["ci_low"]), comum.numero(h["ci_high"])
        return out

    for k in cx.folds:
        for cen in CENARIOS:
            for m in cx.metricas:
                a, b = e2[k].a[cen][m], e2[k].b[m]
                for g, x, est in (("a", a, e2[k].orig[cen][m]), ("b", b, e2[k].pu[m]),
                                  ("diff", np.asarray(a) - np.asarray(b), e2[k].orig[cen][m] - e2[k].pu[m])):
                    e = Estimate.from_samples(m, est, x, cx.nivel_reg)
                    ref = f.r4[k][f"{cen}__{g}__{m}"]
                    md = float(np.nanmax(np.abs(np.asarray(x) - ref)))
                    comparar(escopo_fold(k), cen, g, m, e, publicado(cen, g, m, fold=k), md)
    if agr.ind1000 is not None:
        for modo, fonte, escopo in (("independent", agr.ind1000, ESC_IND), ("joint", agr.joint, ESC_JOINT)):
            for cen in CENARIOS:
                for m in cx.metricas:
                    a, b = fonte[cen]["a"][m], fonte[cen]["b"][m]
                    for g, x, est in (("a", a, fonte[cen]["est_a"][m]), ("b", b, fonte[cen]["est_b"][m]),
                                      ("diff", np.asarray(a) - np.asarray(b), fonte[cen]["est_d"][m])):
                        e = Estimate.from_samples(m, est, x, cx.nivel_reg)
                        if modo == "independent":
                            ref = media_por_replica([f.r4[k][f"{cen}__{g}__{m}"] for k in cx.todos])
                            md = float(np.nanmax(np.abs(np.asarray(x) - ref)))
                        else:
                            md = _nan()
                        comparar(escopo, cen, g, m, e, publicado(cen, g, m, modo=modo), md)
    return linhas


# ============================================================================
# Definição 20 — figuras
# ============================================================================

def figura_nao_inferioridade(ex: comum.Execucao, cx: Contexto, f: Fontes, nome: str) -> Path:
    """Definição 20: dois painéis (``reject`` e pares em comum), números lidos só de ``nao_inferioridade.csv``."""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from irisauth.metrics import plots

    esquerda = [(comum.rotulo_fold(k), _ni(f, escopo_fold(k), "independent")) for k in cx.todos]
    esquerda += [("agregado (independent)", _ni(f, "aggregate", "independent")),
                 ("agregado (joint)", _ni(f, "aggregate", "joint"))]
    direita = [(comum.rotulo_fold(k), _ni(f, escopo_fold(k), "common")) for k in cx.todos]
    direita += [("agregado", _ni(f, "aggregate", "common"))]
    with matplotlib.rc_context(plots._RC):
        fig = Figure(figsize=(9.2, 4.4), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2)
        for ax, linhas, titulo in ((axes[0], esquerda, "Política registrada (reject)"),
                                   (axes[1], direita, "Pares em comum (omit)")):
            y = np.arange(len(linhas))[::-1].astype(float)
            est = np.array([comum.numero(r["diff_pp"]) for _, r in linhas])
            lo = np.array([comum.numero(r["ci_low_pp"]) for _, r in linhas])
            hi = np.array([comum.numero(r["ci_high_pp"]) for _, r in linhas])
            delta_pp = comum.numero(linhas[0][1]["delta_pp"])
            ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt="o", color="black", ecolor="black", capsize=3,
                        markersize=4, linewidth=1.0)
            ax.axvline(0.0, color="0.25", linestyle="-", linewidth=0.8)
            ax.axvline(delta_pp, color="0.25", linestyle="--", linewidth=0.8, label=f"δ = {_num_pp(delta_pp)} p.p.")
            ax.set_yticks(y)
            ax.set_yticklabels([r for r, _ in linhas], fontsize=8)
            ax.set_xlabel("Diferença de EER A − B (p.p.)")
            ax.set_title(titulo, fontsize=9)
            ax.grid(True, axis="x", alpha=0.4)
            ax.legend(fontsize=7, loc="best")
        fig.suptitle(textwrap.fill(ex.legenda("E1: não inferioridade nas duas leituras (A = CNN, B = open-iris; ponto = "
                                              "estimativa, barra = IC de 95%; linha contínua em 0, tracejada em δ; eixos "
                                              "independentes)"), 120),
                     fontsize=8)
    return ex.figura(fig, nome)


def figura_e2_limites(ex: comum.Execucao, cx: Contexto, f: Fontes, V: Mapping[tuple, Vetor], idx: Mapping[tuple, dict],
                      nome: str) -> Path:
    """Definição 20: folds e agregados do E2 com estimativa e IC de 95% (``hipotese.csv``), intervalo de Monte Carlo
    do limite superior (definição 8) e a marca do limite com 10.000 réplicas."""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from irisauth.metrics import plots

    q95 = _q(cx, "95")
    itens = [(escopo_fold(k), comum.rotulo_fold(k), _hip(f, STOLEN, "eer", fold=k)) for k in cx.todos]
    itens += [(ESC_IND, "agregado (independent)", _hip(f, STOLEN, "eer", modo="independent")),
              (ESC_JOINT, "agregado (joint)", _hip(f, STOLEN, "eer", modo="joint"))]
    with matplotlib.rc_context(plots._RC):
        fig = Figure(figsize=(7.6, 4.6), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots(1, 1)
        y = np.arange(len(itens))[::-1].astype(float)
        primeiro_mc = primeiro_10 = True
        for yi, (escopo, _rot, h) in zip(y, itens):
            est, lo, hi = (100 * comum.numero(h[c]) for c in ("diff", "ci_low", "ci_high"))
            ax.errorbar([est], [yi], xerr=[[est - lo], [hi - est]], fmt="o", color="black", capsize=3, markersize=4,
                        linewidth=1.0, label="estimativa e IC de 95% (1.000 réplicas)" if yi == y[0] else None)
            mc = _mc_por_q(idx, (E2, LEITURA_E2, escopo, cx.n_boot), q95)
            if mc is not None:
                ax.plot([100 * mc["mc_inf"], 100 * mc["mc_sup"]], [yi + 0.18, yi + 0.18], color="tab:blue", linewidth=3,
                        label="intervalo de Monte Carlo do limite superior" if primeiro_mc else None)
                primeiro_mc = False
            v10 = V.get((E2, LEITURA_E2, escopo, cx.n_boot_sens))
            if v10 is not None:
                ax.plot([100 * v10.limites(cx.nivel_reg)[1]], [yi - 0.18], marker="x", color="tab:red", linestyle="none",
                        label="limite superior com 10.000 réplicas" if primeiro_10 else None)
                primeiro_10 = False
        delta_pp = comum.numero(_hip(f, STOLEN, "eer", fold=cx.todos[0])["delta_pp"])
        ax.axvline(delta_pp, color="0.25", linestyle="--", linewidth=0.8, label=f"δ₂ = {_num_pp(delta_pp)} p.p.")
        ax.set_yticks(y)
        ax.set_yticklabels([r for _, r, _ in itens], fontsize=8)
        ax.set_xlabel("Diferença de EER protegido − não protegido (p.p.), token comprometido")
        ax.grid(True, axis="x", alpha=0.4)
        plots._legend_below(fig, ax, ncols=2)
        fig.suptitle(textwrap.fill(ex.legenda(f"E2: limites por fold e agregados ({LEGENDA_E2})"), 110), fontsize=8)
    return ex.figura(fig, nome)


# ============================================================================
# Relatório
# ============================================================================

def _lista(itens: Sequence[str]) -> str:
    return "\n".join(f"- {t}" for t in itens) + "\n"


def montar_relatorio(ex: comum.Execucao, cx: Contexto, f: Fontes, T: Mapping[str, Any], resumo: dict) -> str:
    """Corpo do ``relatorio.md``: as leituras previstas da especificação, preenchidas, e as tabelas principais."""
    V = T["V"]
    s: list[str] = []
    s.append("## Situação desta execução\n")
    situ = [f"Folds recalculados (itens 10 a 15 e 21): {', '.join(comum.rotulo_fold(k) for k in cx.folds)}."
            + ("" if cx.completo else " Rascunho com folds parciais: os agregados recalculados, o joint do E2 e as "
                                     "regras com 10.000 réplicas ficam de fora."),
            "As réplicas já gravadas (R1, R2 e R4) são lidas para os cinco folds.",
            f"Conferência com o bloco C03 (seção 5.1, regra 2): {T['c03']}."]
    for nc in T["nao_conferidos"]:
        situ.append(f"Não conferido — {nc['controle']}: {nc['motivo']}.")
    s.append(_lista(situ))
    s.append(f"Legenda do E2: {LEGENDA_E2}. Diferenças, limites e margens em p.p. (três casas); taxas em % (duas; FMR "
             "realizada com três). Os CSV e JSON guardam o valor completo em float64.\n")

    # --- reprodução
    s.append("## Reprodução por histogramas do E2 (definição 10)\n")
    s.append(frase_reproducao(T["max_dif"], cx.completo, cx.n_boot) + "\n")
    s.append(f"{FRASE_HISTOGRAMAS_NATUREZA}\n")

    # --- margem
    s.append("## Margem (definições 3 e 4)\n")
    frases = []
    for leitura, nome in ((LEITURA_REJECT, "E1, reject, agregado independent"), (LEITURA_COMUM, "E1, pares em comum, agregado")):
        v = V.get((E1, leitura, ESC_IND, cx.n_boot))
        if v is None:
            continue
        lo, hi = v.limites(cx.nivel_reg)
        rot = rotulo_da_decisao(decisao(lo, hi, cx.delta, v.estimativa, cx.nivel_reg), leitura)
        mr = cx.delta / v.eer_ref
        frases.append(frase_margem_e1(nome, rot, lo, hi, mr, cx.delta_pp))
        resumo["margem_e1"][leitura] = {"rotulo": rot, "lo_pp": _pp(lo), "hi_pp": _pp(hi), "margem_relativa": mr}
    rr = T["rob_res"]["e2"]
    va = V[(E2, LEITURA_E2, ESC_IND, cx.n_boot)]
    hi_agr = va.limites(cx.nivel_reg)[1]
    frases.append(frase_margem_e2(rr["contagem"], cx.n_folds, rr["faixas"], hi_agr, cx.delta2_pp))
    frases.append(f"E2: a margem δ₂ equivale a {fmt_num(cx.delta2 / va.eer_ref, 2)} vezes o EER do comparador no agregado "
                  f"independent.")
    resumo["margem_e2"] = {"contagem": rr["contagem"], "faixas": rr["faixas"], "hi_agregado_pp": _pp(hi_agr),
                           "margem_relativa_agregado": cx.delta2 / va.eer_ref}
    s.append(_lista(frases))
    linhas = []
    for r in T["minima"]:
        if r["nivel"] == cx.nivel_reg:
            linhas.append([r["experimento"], ROTULO_LEITURA[r["leitura"]], rotulo_escopo(r["escopo"]),
                           common.fmt_int(r["replicas"]), common.fmt_num(r["estimativa_pp"], 3),
                           f"[{common.fmt_num(r['ci_low_pp'], 3)}; {common.fmt_num(r['ci_high_pp'], 3)}]",
                           common.fmt_num(r["distancia_limite_margem_pp"], 3), fmt_num(r["frac_ge_delta"], 3),
                           fmt_num(r["margem_relativa"], 2)])
    s.append(ex.tabela_md(["Exp.", "Leitura", "Escopo", "Réplicas", "Estimativa (p.p.)", "IC 95% (p.p.)",
                           "δ − hi (p.p.)", "Fração ≥ δ", "Margem relativa"], linhas,
                          "Margem de virada (= limite do IC), distância à margem, fração de réplicas ≥ δ (descreve a "
                          "distribuição bootstrap; não é valor p) e margem relativa δ/EER do comparador",
                          alinhamento="lllrrrrrr"))

    # --- nível
    s.append("## Nível (opção aberta, D2)\n")
    v = V[(E1, LEITURA_REJECT, ESC_IND, cx.n_boot)]
    l95, h95 = v.limites(cx.nivel_reg)
    l90, h90 = v.limites(min(cx.niveis))
    igual = (rotulo_da_decisao(decisao(l95, h95, cx.delta, v.estimativa, cx.nivel_reg), LEITURA_REJECT)
             == rotulo_da_decisao(decisao(l90, h90, cx.delta, v.estimativa, min(cx.niveis)), LEITURA_REJECT))
    s.append(frase_nivel(igual, rr["contagem"], rr["contagem_90"]) + "\n")
    resumo["nivel"] = {"e1_igual": igual, "contagem_95": rr["contagem"], "contagem_90": rr["contagem_90"]}

    # --- convenções
    s.append("## Convenções de EER (definição 5)\n")
    conv: Convencoes = T["conv"]
    fr = []
    for leitura, nome in ((LEITURA_REJECT, "E1, reject"), (LEITURA_COMUM, "E1, pares em comum")):
        if leitura not in conv.deslocamentos_e1:
            continue
        vv = V[(E1, leitura, ESC_IND, cx.n_boot)]
        lo, hi = vv.limites(cx.nivel_reg)
        smax = max(abs(conv.deslocamentos_e1[leitura][c]) for c in CONV_ALTERNATIVAS)
        fr.append(frase_convencao_e1(nome, smax, cx.delta - hi, lo - cx.delta))
        resumo["convencao_e1"][leitura] = {"deslocamento_max_pp": _pp(smax), "dist_sup_pp": _pp(cx.delta - hi),
                                           "dist_inf_pp": _pp(lo - cx.delta)}
    cc = T["rob_res"]["contagem_convencoes"]
    w = max(conv.larguras_unprot[escopo_fold(k)] for k in cx.todos)
    for c in CONV_ALTERNATIVAS:
        fr.append(frase_convencao_e2(c, cc[c], rr["contagem"], w, len(cx.folds)))
    resumo["convencao_e2"] = {"contagens": cc, "largura_fvc_max_nao_protegido_pp": _pp(w),
                              "folds_com_intervalo": [comum.rotulo_fold(k) for k in cx.folds],
                              "diferenca_max_dois_sistemas_x_protegido_pp": _pp(conv.dif_max_dois_vs_prot)}
    s.append(_lista(fr))
    s.append(f"{FRASE_FVC} {FRASE_PONTO_MEDIO} No E1 e na versão \"dois sistemas\" do E2 não há intervalo nas convenções "
             "alternativas: PairScoreSet.evaluate devolve só a EER interpolada, e os extremos FVC por réplica num escore "
             "contínuo com cerca de 8 milhões de impostores por fold exigiriam um avaliador novo.\n")
    linhas = []
    for r in conv.linhas:
        if r["experimento"] == E2 and r["aplicada_a"] == "protegido" and r["nivel"] == cx.nivel_reg:
            linhas.append([rotulo_escopo(r["escopo"]), common.fmt_int(r["replicas"]), ROTULO_CONVENCAO[r["convencao"]],
                           common.fmt_num(r["diferenca_pp"], 3), f"[{common.fmt_num(r['ci_low_pp'], 3)}; "
                           f"{common.fmt_num(r['ci_high_pp'], 3)}]", "sim" if r["nao_inferior"] else "não",
                           common.fmt_num(r["largura_fvc_a_pp"], 3), common.fmt_num(r["largura_fvc_b_pp"], 3)])
    s.append(ex.tabela_md(["Escopo", "Réplicas", "Convenção (só no protegido)", "ΔEERᶜ_prot (p.p.)", "IC 95% (p.p.)",
                           "Limite < δ₂", "Largura FVC prot. (p.p.)", "Largura FVC não prot. (p.p.)"], linhas,
                          f"E2: ΔEERᶜ_prot = EERᶜ(protegido) − EER interpolada(não protegido) ({LEGENDA_E2})",
                          alinhamento="lrlrrlrr"))

    # --- diagnóstico, homogeneidade e poder
    s.append("## Diagnóstico de desenho do E2 (definições 6 e 7)\n")
    linhas = [[r["fold_relatorio"], common.fmt_num(r["theta_pp"], 3), common.fmt_num(r["se_pp"], 3),
               common.fmt_num(r["lim_sup_95_pp"], 3), common.fmt_num(r["lim_sup_90_pp"], 3),
               common.fmt_num(r["lim_sup_bonferroni_pp"], 3), fmt_num(r["frac_ge_delta2"], 3), fmt_num(r["z"], 2)]
              for r in T["diag"]]
    s.append(ex.tabela_md(["Fold", "θ̂ (p.p.)", "SE (p.p.)", "Lim. sup. 95%", "Lim. sup. 90%", "Lim. sup. Bonferroni",
                           "Fração ≥ δ₂", "z_k"], linhas,
                          "E2, token comprometido, EER (R4). z_k é distância em erros padrão, sem valor p. "
                          + FRASE_INDEPENDENCIA))
    s.append(_lista([frase_fracao(r["fold_relatorio"], r["frac_ge_delta2"]) for r in T["diag"]]))
    het = T["het"]
    s.append(frase_homogeneidade(het["Q"], het["p_referencia"], het["I2"], het["graus_de_liberdade"]) + "\n")
    s.append(f"Efeito comum θ̄ = {fmt_pp(het['efeito_comum'])} p.p. (SE {fmt_pp(het['se_efeito_comum'])} p.p.), "
             "descritivo: não é comparado com δ₂ e não recebe intervalo.\n")
    pr = T["poder_res"]
    d80f = [pr["delta80"][escopo_fold(k)] for k in cx.todos]
    efs = [e for e, _ in pr["efeitos"]]
    s.append(f"Curva de poder ({FRASE_PODER_NATUREZA}; aproximação normal com SE do bootstrap). "
             + frase_poder(min(d80f), max(d80f), pr["delta80"].get(ESC_IND), pr["contagem"][max(efs)]["n_esperado"],
                           pr["contagem"][min(efs)]["n_esperado"], pr["contagem"][max(efs)]["p_todos"],
                           pr["contagem"][min(efs)]["p_todos"], min(efs), max(efs)) + "\n")
    resumo["diagnostico"] = {"Q": het["Q"], "p_referencia": het["p_referencia"], "I2": het["I2"],
                             "efeito_comum_pp": _pp(het["efeito_comum"]),
                             "delta80_pp": {k: _pp(v) for k, v in pr["delta80"].items()},
                             "contagem": {str(k): v for k, v in pr["contagem"].items()}}

    # --- erro de Monte Carlo
    s.append("## Erro de Monte Carlo dos limites (definições 8 e 11)\n")
    idx = T["mcidx"]
    q95, q025 = _q(cx, "95"), (1.0 - cx.nivel_reg) / 2.0
    fr = []
    for escopo in [escopo_fold(k) for k in cx.todos] + [ESC_IND, ESC_JOINT]:
        mc = _mc_por_q(idx, (E2, LEITURA_E2, escopo, cx.n_boot), q95)
        if mc is None:
            continue
        t = frase_mc(f"E2, {rotulo_escopo(escopo)}", "superior", mc["limite"], mc["mc_inf"], mc["mc_sup"],
                     mc["margem_dentro"], "δ₂")
        m10 = _mc_por_q(idx, (E2, LEITURA_E2, escopo, cx.n_boot_sens), q95)
        if m10 is not None:
            t += " " + frase_mc_10000(m10["limite"], m10["mc_inf"], m10["mc_sup"], m10["margem_dentro"], cx.delta2)
        fr.append(t)
        resumo["monte_carlo"][escopo] = {"limite_pp": _pp(mc["limite"]), "mc_pp": [_pp(mc["mc_inf"]), _pp(mc["mc_sup"])],
                                         "dentro": mc["margem_dentro"],
                                         **({"limite_10000_pp": _pp(m10["limite"]),
                                             "mc_10000_pp": [_pp(m10["mc_inf"]), _pp(m10["mc_sup"])],
                                             "dentro_10000": m10["margem_dentro"]} if m10 else {})}
    for escopo in ([ESC_IND] if (E1, LEITURA_COMUM, ESC_IND, cx.n_boot) in V else []) + [escopo_fold(k) for k in cx.folds]:
        mc = _mc_por_q(idx, (E1, LEITURA_COMUM, escopo, cx.n_boot), q025)
        if mc is not None:
            fr.append(frase_mc(f"E1, pares em comum, {rotulo_escopo(escopo)}", "inferior", mc["limite"], mc["mc_inf"],
                               mc["mc_sup"], mc["margem_dentro"], "δ"))
    s.append(_lista(fr))
    linhas = []
    for r in T["mc"]:
        if abs(r["quantil"] - q95) < 1e-9 or (r["leitura"] == LEITURA_COMUM and abs(r["quantil"] - q025) < 1e-9):
            linhas.append([r["experimento"], ROTULO_LEITURA[r["leitura"]], rotulo_escopo(r["escopo"]),
                           common.fmt_int(r["replicas"]), common.fmt_num(r["quantil"], 3), fmt_pp(r["limite"]),
                           fmt_ic_pp(r["mc_inf"], r["mc_sup"]), fmt_num(r["cobertura"], 3),
                           "sim" if r["margem_dentro"] else "não"])
    s.append(ex.tabela_md(["Exp.", "Leitura", "Escopo", "Réplicas", "Quantil", "Limite (p.p.)", "Intervalo de MC (p.p.)",
                           "Cobertura", "Margem dentro"], linhas,
                          "Intervalo de Monte Carlo por estatísticas de ordem (binomial exata, cobertura ≥ 0,95), sem "
                          "semente; demais quantis em erro_monte_carlo.csv", alinhamento="lllrrrrrl"))

    # --- regras
    s.append("## Regras de combinação dos folds do E2 (definição 9; a escolha é a D4)\n")
    reg = T["regras"]
    c1000 = reg.get(cx.n_boot, {})
    c10 = reg.get(cx.n_boot_sens, {})
    ruido = reg.get(f"ruido_{cx.n_boot}", {})
    depende = {r: (r in c10 and c10[r] != c1000.get(r)) for r in c1000}
    s.append(frase_regras(c1000, ruido, depende) + "\n")
    linhas = [[r["regra"], common.fmt_int(r["replicas"]), r["conclusao"], common.fmt_num(r["margem_virada_pp"], 3)
               if r["margem_virada_pp"] is not None else "", r["conclusao_limites_em_mc_inf"],
               r["conclusao_limites_em_mc_sup"], "sim" if r["margem_dentro_ruido"] else "não"] for r in T["regras_rows"]]
    s.append(ex.tabela_md(["Regra", "Réplicas", "Conclusão", "Margem de virada (p.p.)", "Com mc_inf", "Com mc_sup",
                           "Muda dentro do ruído"], linhas,
                          f"Regras candidatas, lado a lado, sem eleger nenhuma ({LEGENDA_E2})", alinhamento="lrlrlll"))
    resumo["regras"] = {str(k): v for k, v in reg.items()}

    # --- ponto de operação
    s.append("## Ponto de operação do E2 (definição 13)\n")
    op = T["op"]
    if cx.folds:
        prot = {t: [r["fmr_realizada"] for r in op if r["sistema"] == STOLEN and r["alvo"] == t and r["escopo"] != "agregado"]
                for t in cx.alvos}
        unp = [r["fmr_realizada"] for r in op if r["sistema"] == UNPROT and r["alvo"] == 0.001 and r["escopo"] != "agregado"]
        media_i = {t: float(np.mean([r["fnmr_fmr_igual"] for r in op if r["sistema"] == STOLEN and r["alvo"] == t
                                     and r["escopo"] != "agregado"])) for t in cx.alvos}
        media_t = {t: float(np.mean([r["fnmr_conservadora"] for r in op if r["sistema"] == STOLEN and r["alvo"] == t
                                     and r["escopo"] != "agregado"])) for t in cx.alvos}
        coinc = {t: all(r["fnmr_fmr_igual"] == r["fnmr_conservadora"] for r in op if r["sistema"] == STOLEN
                        and r["alvo"] == t and r["escopo"] != "agregado") for t in cx.alvos}
        s.append(_lista(frase_ponto_operacao(prot, unp, media_i, media_t, coinc)))
        resumo["ponto_de_operacao"] = {"fmr_realizada_protegido": {str(t): v for t, v in prot.items()},
                                       "fmr_realizada_nao_protegido_0.001": unp,
                                       "fnmr_igual_media": {str(t): v for t, v in media_i.items()},
                                       "fnmr_tabelada_media": {str(t): v for t, v in media_t.items()}}
        linhas = [[r["fold_relatorio"], ROTULO_SISTEMA[r["sistema"]], fmt_alvo(r["alvo"]), fmt_pct(r["fmr_realizada"], 3),
                   fmt_pct(r["fnmr_conservadora"]), fmt_pct(r["fnmr_fmr_igual"]), fmt_pp(r["desconto_discretizacao"])]
                  for r in op]
        s.append(ex.tabela_md(["Escopo", "Sistema", "Alvo", "FMR realizada (%)", "FNMR conservadora (%)",
                               "FNMR em FMR igual (%)", "Desconto (p.p.)"], linhas,
                              "Ponto conservador (threshold_at_fmr) e FNMR em FMR igual ao alvo por interpolação linear "
                              "no plano (FMR, FNMR), amostra original", alinhamento="lllrrrr"))

    # --- desfechos lado a lado
    s.append("## Desfechos lado a lado e razões (definição 14)\n")
    desf = T["desfechos"]

    def acha(cen, escopo, metrica):
        for r in desf:
            if r["comparacao"] == cen and r["escopo"] == escopo and r["metrica"] == metrica:
                return r
        return None

    fr = []
    escopo_frase = ESC_IND if cx.completo else (escopo_fold(cx.folds[0]) if cx.folds else None)
    for t in cx.alvos if escopo_frase else ():
        rc = acha(STOLEN, escopo_frase, bootstrap.fnmr_at_fmr_name(t))
        ri = acha(STOLEN, escopo_frase, nome_fmr_igual(t))
        re_ = acha(STOLEN, escopo_frase, "eer")
        if rc and ri and re_:
            def est(r, pref, unid=1.0):
                return Estimate(name="", estimate=r[pref] * unid, ci_low=r[f"{pref}_ic_low"] * unid,
                                ci_high=r[f"{pref}_ic_high"] * unid, ci_level=0.95, std_error=_nan(), boot_mean=_nan(),
                                n_boot=0, n_valid=0, samples=np.array([]))
            d = {"estimate": rc["diferenca_pp"] / 100, "ci_low": rc["diferenca_ic_low_pp"] / 100,
                 "ci_high": rc["diferenca_ic_high_pp"] / 100}
            d2 = Estimate(name="", estimate=ri["diferenca_pp"] / 100, ci_low=ri["diferenca_ic_low_pp"] / 100,
                          ci_high=ri["diferenca_ic_high_pp"] / 100, ci_level=0.95, std_error=_nan(), boot_mean=_nan(),
                          n_boot=0, n_valid=0, samples=np.array([]))
            fr.append(f"{rotulo_escopo(escopo_frase)}: " + frase_desfechos(t, est(rc, "razao"), d, d2, est(re_, "razao")))
    s.append(_lista(fr) if fr else "Sem linhas recalculadas de FMR igual neste rascunho.\n")
    linhas = [[r["comparacao"], rotulo_escopo(r["escopo"]), r["metrica"], fmt_pct(r["valor_protegido"]),
               fmt_pct(r["valor_nao_protegido"]), common.fmt_num(r["diferenca_pp"], 3),
               f"[{common.fmt_num(r['diferenca_ic_low_pp'], 3)}; {common.fmt_num(r['diferenca_ic_high_pp'], 3)}]",
               fmt_num(r["razao"], 2), f"[{fmt_num(r['razao_ic_low'], 2)}; {fmt_num(r['razao_ic_high'], 2)}]"]
              for r in desf if r["escopo"] in (ESC_IND, ESC_JOINT) or (not cx.completo)]
    s.append(ex.tabela_md(["Comparação", "Escopo", "Métrica", "Protegido (%)", "Não protegido (%)", "Diferença (p.p.)",
                           "IC 95% (p.p.)", "Razão", "IC 95%"], linhas,
                          "Protegido contra não protegido; em FMR igual, o protegido em FMR igual e o não protegido no "
                          "limiar conservador (token secreto: descritiva de dois fatores); por fold em "
                          "e2_desfechos_lado_a_lado.csv", alinhamento="lllrrrrrr"))

    # --- transferência
    s.append("## Transferência do limiar da validação para o teste (definição 15)\n")
    tr = T["transf"]
    folds_tr = [r for r in tr if r["escopo"] != ESC_IND]
    if folds_tr:
        fmr_s = [r["fmr_teste"] for r in folds_tr if r["sistema"] == STOLEN and r["alvo"] == 0.001]
        fnmr_s = [r["fnmr_teste"] for r in folds_tr if r["sistema"] == STOLEN and r["alvo"] == 0.001]
        acima = sum(1 for r in folds_tr if r["sistema"] == STOLEN and r["alvo"] == 0.001 and r["fmr_teste_acima_do_alvo"])
        fmr_sec = [r["fmr_teste"] for r in folds_tr if r["sistema"] == SECRET and r["alvo"] == 0.001]
        s.append(_lista(frase_transferencia(fmr_s, fnmr_s, acima, fmr_sec) + [FRASE_SECRETO, FRASE_EQUIVALENCIA_C03]))
        resumo["transferencia"] = {"fmr_stolen_0.001": fmr_s, "fnmr_stolen_0.001": fnmr_s, "folds_acima": acima,
                                   "fmr_secreto_0.001": fmr_sec, "c03": T["c03"]}
    linhas = [[rotulo_escopo(r["escopo"]), r["rotulo"], r["chave"], common.fmt_num(r["limiar"], 6) if r["limiar"] is not None
               else "", fmt_pct(r["fmr_teste"], 3), f"[{fmt_pct(r['fmr_ic_low'], 3)}; {fmt_pct(r['fmr_ic_high'], 3)}]",
               fmt_pct(r["fnmr_teste"]), f"[{fmt_pct(r['fnmr_ic_low'])}; {fmt_pct(r['fnmr_ic_high'])}]",
               "sim" if r["fmr_teste_acima_do_alvo"] else "não"] for r in tr]
    s.append(ex.tabela_md(["Escopo", "Sistema e limiar", "Alvo", "Limiar", "FMR de teste (%)", "IC 95%", "FNMR de teste (%)",
                           "IC 95%", "FMR > alvo"], linhas,
                          "Limiares gravados na validação (aceita se escore ≥ limiar, em float64); multiplicidades do "
                          "bootstrap registrado", alinhamento="lllrrrrrl"))

    # --- precisão
    s.append("## Precisão (definição 17)\n")
    fr = []
    for r in T["precisao"]:
        fr.append(frase_precisao(f"{r['experimento']}, {ROTULO_LEITURA[r['leitura']]}, {rotulo_escopo(r['escopo'])}",
                                 r["meia_largura_ic95_pp"] / 100, r["dist_estimativa_margem_pp"] / 100,
                                 r["razao_meia_largura_distancia"]))
    s.append(_lista(fr))
    s.append(f"{FRASE_PRECISAO_RAZAO} {FRASE_PRECISAO}\n")
    linhas = [[r["experimento"], ROTULO_LEITURA[r["leitura"]], rotulo_escopo(r["escopo"]), common.fmt_num(r["se_pp"], 3),
               common.fmt_num(r["meia_largura_ic95_pp"], 3), common.fmt_num(r["dist_estimativa_margem_pp"], 3),
               fmt_num(r["distancia_em_ep"], 2), common.fmt_num(r["delta80_pp"], 3)] for r in T["precisao"]]
    s.append(ex.tabela_md(["Exp.", "Leitura", "Escopo", "SE (p.p.)", "Meia-largura (p.p.)", "δ − θ̂ (p.p.)",
                           "(δ − θ̂)/SE", "Δ₈₀ (p.p.)"], linhas,
                          f"Tabela de precisão ({common.fmt_int(cx.n_boot)} réplicas)", alinhamento="lllrrrrr"))

    # --- BCa
    s.append("## Intervalo BCa, sensibilidade (definição 21)\n")
    fr = []
    for r in T["bca"]:
        if r["nivel"] != cx.nivel_reg:
            continue
        nome = f"{r['experimento']}, {ROTULO_LEITURA[r['leitura']]}, {rotulo_escopo(r['escopo'])}"
        if r["situacao"] != "BCa":
            fr.append(f"{nome} ({common.fmt_int(r['replicas'])} réplicas): {r['situacao']}.")
        else:
            fr.append(frase_bca(nome, r["replicas"], r["bca_high_pp"] / 100, bool(r["igual"]), bool(r["no_extremo"])))
    s.append(_lista(fr) if fr else "Sem BCa neste rascunho.\n")
    s.append(f"{AVISO_BCA}\n")

    # --- robustez e multiverso
    s.append("## O que cada opção aberta mudaria (definição 16)\n")
    rob = T["robustez"]
    linhas = [[r["experimento"], r["opcao"], r["valor_registrado"], r["valor_alternativo"], rotulo_escopo(r["escopo"]),
               r["decisao_registrada"], r["decisao_alternativa"], r["muda"]] for r in rob]
    s.append(ex.tabela_md(["Exp.", "Opção", "Registrado", "Alternativa", "Escopo", "Decisão registrada",
                           "Decisão alternativa", "Muda"], linhas,
                          "Uma opção por vez a partir da configuração registrada; nas linhas 'sem IC', o deslocamento "
                          "pontual e as distâncias à margem estão em robustez_escolhas.csv", alinhamento="llllllll"))
    e1_sim = [f"{r['opcao']} ({r['valor_alternativo']})" for r in rob if r["experimento"] == E1 and r["muda"] == "sim"]
    e1_nao = [f"{r['opcao']} ({r['valor_alternativo']})" for r in rob if r["experimento"] == E1 and r["muda"] == "não"]
    e2_sim = [f"{r['opcao']} ({r['valor_alternativo']})" for r in rob if r["experimento"] == E2 and r["muda"] == "sim"]
    e2_nao = [f"{r['opcao']} ({r['valor_alternativo']})" for r in rob if r["experimento"] == E2 and r["muda"] == "não"]
    sem = [f"{r['experimento']}: {r['opcao']} ({r['valor_alternativo']})" for r in rob if r["muda"] == "sem IC"]
    s.append(frase_sintese(e1_sim, e1_nao, e2_sim, e2_nao, sem) + "\n")
    s.append(f"{FRASE_MULTIVERSO} O produto completo das opções com intervalo está em multiverso.csv.\n")
    resumo["sintese"] = {"e1_muda": e1_sim, "e1_nao_muda": e1_nao, "e2_muda": e2_sim, "e2_nao_muda": e2_nao, "sem_ic": sem}

    # --- fluxo e hierarquia
    s.append("## Fluxo de unidades (definição 18)\n")
    cols = ["fold_relatorio", "individuos", "imagens", "pares_genuinos", "pares_impostores", "imagens_sem_template_b",
            "genuinos_sem_comparacao_b", "e1_pares_em_comum_genuinos", "e1_pares_em_comum_impostores", "e2_pares_sem_escore"]
    linhas = [[str(r[c]) if c == "fold_relatorio" else common.fmt_int(r[c]) for c in cols] for r in T["fluxo"]]
    s.append(ex.tabela_md(["Fold", "Indivíduos", "Imagens", "Genuínos", "Impostores", "Imagens sem template (B)",
                           "Genuínos sem comparação (B)", "Genuínos (pares em comum)", "Impostores (pares em comum)",
                           "Pares do E2 sem escore"], linhas, "Fluxo de unidades, só metadados publicados"))
    s.append("## Hierarquia das análises (definição 19)\n")
    linhas = [[h["analise"], h["papel"], h["onde_especificada"], h["tem_teste"], h["nivel"]] for h in HIERARQUIA]
    s.append(ex.tabela_md(["Análise", "Papel", "Onde está especificada", "Tem teste", "Nível"], linhas,
                          "Hierarquia das análises (repete o protocolo, sem promover nem rebaixar nada)",
                          alinhamento="lllll"))
    s.append(f"{DECLARACAO_MULTIPLICIDADE}\n")
    s.append("## Figuras e partes não executadas\n")
    s.append(_lista([f"`{cx.p['saidas']['figura_e1']}`: não inferioridade do E1 em dois painéis.",
                     f"`{cx.p['saidas']['figura_e2']}`: limites do E2 por fold, intervalo de Monte Carlo do limite "
                     "superior e marca do limite com 10.000 réplicas."]))
    s.append(f"{FRASE_NAO_EXECUTADO}\n")
    s.append("Nada aqui cria teste nem muda decisão: a decisão do E1 continua a do agregado independent com reject, IC de "
             "95% e 1.000 réplicas; a do E2 continua \"sem regra de combinação\", com a contagem por fold de 1.000 "
             "réplicas. Margem, nível, convenção de EER, política de par sem escore e regra de combinação ficam com "
             "os autores (D1, D2, D4 e D7).\n")
    return "\n".join(s)


def relatorio_de_falha(ex: comum.Execucao, exc: Exception) -> Path:
    """Leitura prevista: se um controle falha, o relatório diz só isso, com o controle e o valor."""
    ultimo = ex.controles[-1] if ex.controles else {}
    corpo = ("## Controle de regressão falhou\n\n"
             f"- Controle: {ultimo.get('nome', 'n/d')}\n- Obtido: {ultimo.get('obtido')!r}\n"
             f"- Esperado: {ultimo.get('esperado')!r} (tolerância {ultimo.get('tolerancia')}; fonte: "
             f"{ultimo.get('fonte') or 'n/d'})\n\nNenhum número novo foi gravado.\n")
    return ex.relatorio(f"C08 — {DESCRICAO}", corpo)


# ============================================================================
# Execução
# ============================================================================

def _resolver_folds(params: Mapping[str, Any], cfg, folds_arg: Sequence[int] | None, rascunho: bool) -> list[int]:
    """A execução oficial processa os cinco folds; ``--folds`` só é aceito com ``--rascunho``."""
    todos = [int(k) for k in params["execucao"]["folds_oficial"]]
    if folds_arg is not None and len(folds_arg) and not rascunho:
        raise comum.ErroComplementar("--folds só é aceito com --rascunho: a execução oficial usa os cinco folds")
    if sorted(layout.folds(cfg)) != sorted(todos):
        raise comum.ErroComplementar(f"o bloco exige os folds {todos}; protocol.folds = {layout.folds(cfg)}")
    if not rascunho or not folds_arg:
        return todos
    pedidos = comum.folds_pedidos(cfg, folds_arg)
    fora = [k for k in pedidos if k not in todos]
    if fora:
        raise comum.ErroComplementar(f"folds fora de {todos}: {fora}")
    return sorted(dict.fromkeys(pedidos))


def _colunas(linhas: Sequence[Mapping[str, Any]]) -> list[str]:
    cols: list[str] = []
    for r in linhas:
        for c in r:
            if c not in cols:
                cols.append(c)
    return cols


COLUNA_ROTULO = "rotulo_execucao"


def _csv(ex: comum.Execucao, nome: str, linhas: Sequence[Mapping[str, Any]], colunas: Sequence[str] | None = None) -> Path:
    """Grava um CSV do bloco com o rótulo da execução numa última coluna (regra 3 do plano: rótulo em toda tabela).

    A coluna se chama ``rotulo_execucao`` porque ``rotulo`` já é coluna da especificação em várias tabelas (o rótulo
    da decisão em ``margem_grade.csv`` e ``multiverso.csv``, o do sistema na transferência)."""
    linhas = [{**dict(r), COLUNA_ROTULO: ex.rotulo} for r in linhas]
    cols = _colunas(linhas) if colunas is None else [c for c in colunas if c != COLUNA_ROTULO] + [COLUNA_ROTULO]
    return ex.csv(nome, linhas, cols)


def executar(ex: comum.Execucao, cx: Contexto) -> dict:
    """Fases A, B e C, agregados, tabelas, figuras, relatório e procedência."""
    t0 = time.time()
    ctl = Controles(ex, cx.tol)
    f = ler_fontes(ex, cx)
    det_comum = fase_a(ex, ctl, cx, f)
    log.info("fase A concluída (%.0f s)", time.time() - t0)
    U = joint = None
    if cx.completo:
        U, Mj, cols = multiplicidades_joint(f.subjects, cx.n_boot, cx.semente_joint_e2)
        joint = {"Mj": Mj, "colunas": cols}
    e2r: dict[int, FoldE2] = {}
    e1r: dict[int, FoldE1] = {}
    for k in cx.folds:
        pares = ex.pares(layout.thousand_pairset_name("test", k))
        e2r[k], s_cnn = processar_fold_e2(ex, ctl, cx, f, k, pares, joint)
        e1r[k] = processar_fold_e1(ex, ctl, cx, f, k, pares, s_cnn, e2r[k].jack_cnn, det_comum[k])
        del pares, s_cnn
    agr = agregar(ex, ctl, cx, f, e2r, e1r, U)
    # Artefato das réplicas dos pares em comum (depois do controle 5)
    arrays = {}
    for k in cx.folds:
        for g, ests in (("a", e1r[k].comum.a), ("b", e1r[k].comum.b), ("diff", e1r[k].comum.diff)):
            for m in cx.metricas:
                arrays[f"{escopo_fold(k)}__{g}__{m}"] = ests[m].samples
    if agr.comum is not None:
        for g in GRUPOS:
            for m in cx.metricas:
                arrays[f"agregado__{g}__{m}"] = agr.comum.groups[g][m].samples
    entradas_e1 = {f"{k}_{n}": p for k in cx.folds for n, p in
                   (("pares", layout.pairs_path(ex.cfg, layout.thousand_pairset_name("test", k))),
                    ("cnn", layout.scores_path(ex.cfg, k, "cnn", layout.thousand_pairset_name("test", k))),
                    ("openiris", layout.scores_path(ex.cfg, k, "openiris", layout.thousand_pairset_name("test", k))))}
    if cx.folds:
        _gravar_npz(ex.caminho_artefato(cx.p["artefatos"]["e1_pares_em_comum"]), arrays,
                    _meta_artefato(ex, cx.folds if not cx.completo else "todos", entradas_e1, cx.sementes, cx.n_boot))
    # Tabelas (as conferências que ainda faltam — C03 e a tabela de reprodução — rodam antes de qualquer gravação)
    V = colecao_de_vetores(cx, f, e1r, e2r, agr)
    grade, minima, contagens = tabelas_margem(cx, V)
    conv = tabela_convencoes(cx, f, e1r, e2r, agr, V)
    diag_rows, het, diag = tabela_diagnostico(cx, V)
    poder_rows, poder_res = tabela_poder(cx, diag, V)
    mc_rows, mcidx = tabela_monte_carlo(cx, V)
    regras_rows, regras = tabela_regras(cx, mcidx)
    lim10 = tabela_limites_10000(cx, e2r, agr, f)
    rob, multi, rob_res = tabelas_robustez(cx, V, conv, contagens, regras)
    op_rows = tabela_ponto_de_operacao(cx, e2r)
    desf = tabela_desfechos(cx, f, e2r, agr)
    transf = tabela_transferencia(cx, e2r)
    c03 = conferir_c03(ex, ctl, cx, transf)
    prec = tabela_precisao(cx, V)
    fluxo = tabela_fluxo(cx, f)
    bca_rows, jack = tabela_bca(cx, V, e1r, e2r)
    repro = tabela_reproducao(ctl, cx, f, e2r, agr)
    if jack:
        _gravar_npz(ex.caminho_artefato(cx.p["artefatos"]["jackknife"]), jack,
                    _meta_artefato(ex, cx.folds if not cx.completo else "todos", entradas_e1, None, cx.S,
                                   {"descricao": "θ₍ᵢ₎ = diferença de EER com o indivíduo i removido (J = uns com zero "
                                                 "na diagonal)"}))
    # --- gravação (as três fases terminaram)
    sa = cx.p["saidas"]
    _csv(ex, sa["reproducao_hipotese_e2"], repro, _colunas(repro) if repro else None)
    _csv(ex, sa["margem_grade"], grade, ["experimento", "leitura", "escopo", "nivel", "replicas", "delta_pp", "ci_low_pp",
                                       "ci_high_pp", "nao_inferior", "superior", "inferior", "rotulo", "contagem_folds"])
    _csv(ex, sa["margem_minima"], minima, ["experimento", "leitura", "escopo", "nivel", "replicas", "estimativa_pp",
                                         "ci_low_pp", "ci_high_pp", "margem_virada_ni_pp", "margem_virada_inferior_pp",
                                         "distancia_limite_margem_pp", "frac_ge_delta", "frac_le_delta", "eer_ref",
                                         "margem_relativa"])
    _csv(ex, sa["convencoes_eer"], conv.linhas, ["experimento", "leitura", "escopo", "convencao", "aplicada_a", "replicas",
                                               "nivel", "eer_a", "eer_b", "diferenca_pp", "ci_low_pp", "ci_high_pp",
                                               "nao_inferior", "largura_fvc_a_pp", "largura_fvc_b_pp", "deslocamento_pp"])
    _csv(ex, sa["diagnostico_folds_e2"], diag_rows)
    ex.json(sa["heterogeneidade_e2"], het)
    _csv(ex, sa["poder_e2"], poder_rows, ["escopo", "efeito_pp", "poder", "delta80_pp", "n_esperado"]
           + [f"p_n_{j}" for j in range(cx.n_folds + 1)] + ["natureza"])
    _csv(ex, sa["erro_monte_carlo"], mc_rows, ["experimento", "leitura", "escopo", "replicas", "quantil", "limite", "l", "u",
                                             "mc_inf", "mc_sup", "cobertura", "no_extremo", "margem_dentro"])
    if lim10:
        _csv(ex, sa["limites_10000"], lim10, _colunas(lim10))
    _csv(ex, sa["regras"], regras_rows, ["regra", "replicas", "limites_usados", "conclusao", "margem_virada_pp",
                                       "conclusao_limites_em_mc_inf", "conclusao_limites_em_mc_sup", "margem_dentro_ruido",
                                       "observacao"])
    _csv(ex, sa["robustez_escolhas"], rob, ["experimento", "opcao", "valor_registrado", "valor_alternativo", "escopo",
                                          "decisao_registrada", "decisao_alternativa", "muda", "deslocamento_pp",
                                          "distancia_sup_pp", "distancia_inf_pp"])
    _csv(ex, sa["multiverso"], multi)
    if cx.folds:
        rep_rows = []
        for r in range(cx.n_boot):
            linha = {"replica": r}
            for k in cx.folds:
                linha[escopo_fold(k)] = float(e1r[k].comum.diff["eer"].samples[r])
            if agr.comum is not None:
                linha["aggregate_independent"] = float(agr.comum.groups["diff"]["eer"].samples[r])
            rep_rows.append(linha)
        _csv(ex, sa["replicas_pares_em_comum"], rep_rows)
        _csv(ex, sa["e2_ponto_de_operacao"], op_rows)
        _csv(ex, sa["e2_transferencia_limiar"], transf)
    _csv(ex, sa["e2_desfechos_lado_a_lado"], desf, _colunas(desf))
    _csv(ex, sa["precisao"], prec)
    _csv(ex, sa["fluxo_unidades"], fluxo)
    _csv(ex, sa["hierarquia_analises"], list(HIERARQUIA), ["analise", "papel", "onde_especificada", "tem_teste", "nivel"])
    if bca_rows:
        _csv(ex, sa["bca"], bca_rows, _colunas(bca_rows))
    figura_nao_inferioridade(ex, cx, f, sa["figura_e1"])
    figura_e2_limites(ex, cx, f, V, mcidx, sa["figura_e2"])
    resumo: dict[str, Any] = {"folds_recalculados": cx.folds, "completo": cx.completo, "c03": c03,
                              "nao_conferidos": ctl.nao_conferidos, "max_dif_replicas": max((e2r[k].max_dif for k in e2r),
                                                                                         default=None),
                              "margem_e1": {}, "convencao_e1": {}, "monte_carlo": {},
                              "threads_blas": {v: os.environ.get(v) for v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                                                                              "OPENBLAS_NUM_THREADS")},
                              "reaproveitado_10000": [comum.rotulo_fold(k) for k in e2r if e2r[k].reaproveitado_10000]}
    T = {"V": V, "minima": minima, "conv": conv, "diag": diag_rows, "het": het, "poder_res": poder_res, "mc": mc_rows,
         "mcidx": mcidx, "regras": regras, "regras_rows": regras_rows, "rob_res": rob_res, "robustez": rob, "op": op_rows,
         "desfechos": desf, "transf": transf, "c03": c03, "precisao": prec, "bca": bca_rows, "fluxo": fluxo,
         "nao_conferidos": ctl.nao_conferidos, "max_dif": resumo["max_dif_replicas"] or 0.0}
    corpo = montar_relatorio(ex, cx, f, T, resumo)
    ex.json(sa["resumo"], resumo)
    ex.relatorio(f"C08 — {DESCRICAO}", corpo, nome=sa["relatorio"])
    resumo["segundos"] = round(time.time() - t0, 1)
    ex.finalizar(resumo)
    return resumo


def criar_parser():
    return comum.criar_parser(MODULO, DESCRICAO)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada: ``--config``, ``--rascunho`` e ``--folds`` (este só com ``--rascunho``)."""
    args = criar_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    params = comum.carregar_parametros(cfg, MODULO)
    folds = _resolver_folds(params, cfg, args.folds, rascunho=args.rascunho is not None)
    ex = comum.Execucao(cfg, MODULO, parametros=params, rascunho=args.rascunho)
    cx = _contexto(params, folds, [int(k) for k in params["execucao"]["folds_oficial"]])
    try:
        resumo = executar(ex, cx)
    except comum.ControleDeRegressaoFalhou as exc:
        relatorio_de_falha(ex, exc)
        raise
    print(f"[{ex.rotulo}] saídas em {ex.dir_saida}; {len(ex.controles)} controles; C03: {resumo['c03']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
