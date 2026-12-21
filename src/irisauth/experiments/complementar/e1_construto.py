"""C07 — E1: o que o embedding codifica — sondas de validade de construto sem inferência.

Análise COMPLEMENTAR e post hoc do bloco C07 (item M07) do plano
``docs/registros/plano_analises_complementares_20261119.md``. A especificação, implementada definição por
definição, está em ``docs/registros/plano_analises_complementares_20261119/C07_e1_construto.md``; os
parâmetros, na seção ``e1_construto`` de ``configs/complementar.yaml``. O bloco é só descritivo: nenhuma saída
é teste de hipótese nem muda decisão registrada em ``docs/protocolo.md``.

O módulo lê embeddings, escores, iris codes e conjuntos de pares já gravados. Os escores novos saem só das
funções puras do projeto (``irisauth.models.scoring.cosine_pair_scores`` e ``irisauth.baseline.hamming``); os
escores e os limiares de validação de B vêm do módulo compartilhado
:mod:`irisauth.experiments.complementar.validacao_b` (seção 5.1, regra 1, do plano). Nenhuma imagem é aberta,
``data/raw`` não é lido e nenhum modelo é executado.

Mapa das definições (o número está na docstring de cada função):

* 1 — fold, indivíduos e imagens: :func:`imagens_do_fold`, :func:`conferir_imagens_por_olho`, :func:`resolver_folds`;
* 2 — pares de olhos opostos: :func:`pares_olhos_opostos`;
* 3 — impostores por lado: :func:`lado_dos_impostores`;
* 4 — genuínos em comum: :func:`genuinos_em_comum`;
* 5 — escores: :func:`escores_cosseno`, :func:`escores_hamming`, :func:`escores_hamming_linhas`;
* 6 — par sem escore (B em ``omit``): :func:`somas` (só entram pares com escore);
* 7 — limiares: :func:`limiares_gravados`, :func:`limiares_validacao_b`, :func:`limiares_recalibrados`;
* 8 — forma das estatísticas com intervalo: :func:`indice_par`, :func:`pesos_de_pares`, :func:`somas`,
  :func:`ponderar`, :func:`media`, :func:`desvio`, :func:`fracao`;
* 9 — sonda dos olhos opostos: :func:`estatisticas_sonda`, :func:`estatisticas_sonda_limiar`, :func:`suporte_sonda`;
* 10 — impostores por lado: :func:`estatisticas_por_lado`, :func:`estatisticas_por_lado_limiar`;
* 11 — concentração dos falsos aceites: :func:`concentracao`;
* 12 — olhos opostos por distância de quadro: :func:`distancia_de_quadro`, :func:`estatisticas_quadro`;
* 13 — dimensionalidade efetiva: :func:`dimensionalidade`;
* 14 — associações nos genuínos em comum: :func:`postos_ponderados`, :func:`pearson_ponderado`, :func:`spearman`,
  :func:`spearman_replicas`, :func:`rotulo_magnitude`;
* 15 — agregado entre folds: :func:`agregar_linhas`, :func:`agregar_largo`;
* 16 — unidades e arredondamento: funções ``fmt_*``;
* 17 — parágrafo de ameaça de construto: :func:`paragrafo_ameaca`, :func:`linhas_do_protocolo`;
* leitura prevista (regras 1 a 7): funções ``frase_*`` e :func:`conferir_vocabulario`;
* controles de regressão 1 a 7: :func:`processar_fold`; controle 8: :func:`conferencia_cruzada`.

Execução oficial (cópia congelada, os cinco folds)::

    OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 nice -n 10 scripts/run_frozen.sh execucoes/<cópia> \
        -m irisauth.experiments.complementar.e1_construto --config configs/full.yaml

Rascunho (``--folds`` só é aceito com ``--rascunho``)::

    nice -n 10 .venv/bin/python -m irisauth.experiments.complementar.e1_construto --config configs/full.yaml \
        --rascunho <pasta> --folds 0
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from irisauth.config import load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.complementar import comum, validacao_b
from irisauth.metrics import biometric, bootstrap
from irisauth.metrics.bootstrap import BootstrapResult, Estimate
from irisauth.models import scoring

MODULO = "e1_construto"
DESCRICAO = "E1: o que o embedding codifica — sondas de validade de construto sem inferência (C07)"
log = logging.getLogger("irisauth.experiments.complementar.e1_construto")

SISTEMAS = ("cnn", "resnet50", "openiris")
SISTEMAS_EMBEDDING = ("cnn", "resnet50")
NOME_NO_TEXTO = {"cnn": "A", "resnet50": "ResNet50", "openiris": "B"}
LINHA_E1_ALCANCE = {"cnn": "L1", "resnet50": "L6", "openiris": "L3"}   # linhas de C03 com a mesma política

NENHUM = "nenhum"
VAL_GRAVADO = "validacao_gravado"
VAL_CALCULADO = "validacao_calculado"
RECALIBRADO = "recalibrado_no_teste"
ORIGENS_COM_IC = (VAL_GRAVADO, VAL_CALCULADO)

TODOS = "todos"
COMUNS = "comuns_com_openiris"

ESCOPO_FOLD = "fold"
ESCOPO_MEDIA = "media_dos_folds"
ESCOPO_MIN = "minimo_dos_folds"
ESCOPO_MAX = "maximo_dos_folds"
ROTULO_ESCOPO = {ESCOPO_MEDIA: "Média dos folds", ESCOPO_MIN: "Mínimo dos folds", ESCOPO_MAX: "Máximo dos folds"}

CONTAGENS_SONDA = ("n_lr_aceitos", "n_individuos_com_lr_aceito", "n_fa_imp_opostos",
                   "n_pares_individuos_com_fa_opostos")
CONTAGENS_LADO = ("n_mesmo", "n_oposto", "fa_mesmo", "fa_oposto")
COLUNAS_FIXAS_SONDA = ("n_pares_lr", "n_pares_lr_sem_escore", "n_lr_excluidos_conteudo_identico", "n_imp_opostos",
                       "n_imp_opostos_sem_escore")
QUALIDADE = (("pupil_iris_ratio", "dif_pupil_iris_ratio"), ("sharpness", "dif_sharpness"),
             ("occlusion90", "dif_occlusion90"))
ROTULO_VARIAVEL = {"s_cnn": "s_cnn", "s_resnet50": "s_resnet50", "s_openiris": "s_openiris",
                   "distancia_quadro": "dq", "dif_pupil_iris_ratio": "Δpir", "dif_sharpness": "Δnit",
                   "dif_occlusion90": "Δocl"}

# DESVIO DA ESPECIFICAÇÃO: as listas de colunas da especificação não têm coluna de rótulo; a coluna "rotulo"
# ("COMPLEMENTAR, post hoc", seção 3 do plano) vai no fim de cada CSV, como em e1_alcance.
COLUNAS = {
    "olhos_opostos": ["escopo", "fold", "fold_rotulo", "sistema", "exploratorio", "politica_nan", "populacao",
                      "grandeza", "limiar_origem", "limiar_nome", "limiar_valor", "estimativa", "ic_inf", "ic_sup",
                      "n_replicas_validas", *COLUNAS_FIXAS_SONDA, "rotulo"],
    "impostores_por_lado": ["escopo", "fold", "fold_rotulo", "sistema", "exploratorio", "politica_nan",
                            "limiar_origem", "limiar_nome", "limiar_valor", "grandeza", "estimativa", "ic_inf",
                            "ic_sup", "n_replicas_validas", "rotulo"],
    "concentracao_fa": ["escopo", "fold", "fold_rotulo", "sistema", "limiar_origem", "limiar_nome", "limiar_valor",
                        "n_fa", "n_fa_mesmo_lado", "n_fa_lado_oposto", "n_pares_individuos",
                        "n_pares_individuos_comparaveis", "n_pares_com_fa", "n_pares_com_fa_mesmo_lado",
                        "n_pares_com_fa_lado_oposto", "fracao_top10", "n_pares_50pct", "rotulo"],
    "olhos_opostos_por_quadro": ["escopo", "fold", "fold_rotulo", "sistema", "grandeza", "distancia_quadro",
                                 "n_pares", "estimativa", "ic_inf", "ic_sup", "n_replicas_validas", "rotulo"],
    "embedding_dim": ["escopo", "fold", "fold_rotulo", "sistema", "n_imagens", "dimensao_nominal",
                      "razao_participacao", "k90", "k99", "fracao_lambda1", "menor_autovalor_antes_do_corte",
                      "rotulo"],
    "embedding_espectro": ["fold", "sistema", "componente", "autovalor", "fracao_variancia", "fracao_acumulada",
                           "rotulo"],
    "associacao_genuinos": ["escopo", "fold", "fold_rotulo", "var_x", "var_y", "n_pares", "n_excluidos_por_falta",
                            "rho_spearman", "ic_inf", "ic_sup", "n_replicas_validas", "magnitude", "rotulo"],
    "genuinos_por_quadro": ["escopo", "fold", "fold_rotulo", "sistema", "distancia_quadro", "n_pares", "media",
                            "ic_inf", "ic_sup", "rotulo"],
    "limiares_usados": ["fold", "sistema", "origem", "nome", "valor", "arquivo", "campo_ou_regra", "politica_nan",
                        "conjunto", "fmr_no_conjunto", "fnmr_no_conjunto", "n_genuinos", "n_impostores", "rotulo"],
}
COLUNAS_CONCENTRACAO = ("n_fa", "n_fa_mesmo_lado", "n_fa_lado_oposto", "n_pares_individuos",
                        "n_pares_individuos_comparaveis", "n_pares_com_fa", "n_pares_com_fa_mesmo_lado",
                        "n_pares_com_fa_lado_oposto", "fracao_top10", "n_pares_50pct")
COLUNAS_DIM = ("n_imagens", "dimensao_nominal", "razao_participacao", "k90", "k99", "fracao_lambda1",
               "menor_autovalor_antes_do_corte")


def _finito(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produto de matrizes sem os avisos espúrios do BLAS do macOS (a mesma ideia de ``bootstrap._matmul``)."""
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("produto de matrizes com resultado não finito")
    return out


def _dividir(a: Any, b: Any) -> np.ndarray:
    """``a / b`` elemento a elemento; indefinido (NaN) onde o denominador é zero ou não finito."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = a / b
    return np.where(np.isfinite(b) & (b != 0), out, np.nan)


# ============================================================================
# Definição 1 — fold, indivíduos e imagens
# ============================================================================

def imagens_do_fold(image_ids: Sequence[str], subjects: Sequence[str]) -> dict[str, np.ndarray]:
    """Definição 1: índice do indivíduo (posição em ``subjects``), olho (``L``/``R``) e quadro de cada imagem.

    O olho e o quadro saem de ``comum.sujeito_e_olho`` e ``comum.indice_de_quadro``. ``subjects`` tem de estar
    em ordem crescente de texto (é a ordem de ``subj_a`` e ``subj_b``); um indivíduo fora da lista interrompe.
    """
    sid, olho, _ = comum.sujeito_e_olho(image_ids)
    quadro = comum.indice_de_quadro(image_ids)
    subj = np.asarray(subjects).astype(str)
    if subj.size == 0 or (subj.size > 1 and np.any(subj[1:] <= subj[:-1])):
        raise comum.ErroComplementar("subjects dos pares de teste fora da ordem crescente de texto (definição 1)")
    pos = np.minimum(np.searchsorted(subj, sid), subj.size - 1)
    if np.any(subj[pos] != sid):
        raise comum.ErroComplementar("imagem de um indivíduo que não está em subjects (definição 1)")
    return {"indice": pos.astype(np.int64), "olho": np.asarray(olho).astype(str), "quadro": quadro.astype(np.int64)}


def conferir_imagens_por_olho(indice: np.ndarray, olho: np.ndarray, quadro: np.ndarray, n_individuos: int,
                              n_por_olho: int) -> bool:
    """Definição 1 e controle 1: cada indivíduo tem exatamente ``n_por_olho`` imagens L e ``n_por_olho`` R, com
    os índices de quadro {0, …, n_por_olho − 1} em cada olho."""
    if not set(np.unique(olho).tolist()) <= {"L", "R"}:
        return False
    esperado = list(range(int(n_por_olho)))
    for s in range(int(n_individuos)):
        for o in ("L", "R"):
            if sorted(quadro[(indice == s) & (olho == o)].tolist()) != esperado:
                return False
    return True


def resolver_folds(params: Mapping[str, Any], cfg, folds_arg: Sequence[int] | None, rascunho: bool) -> list[int]:
    """Definição 1: a execução oficial usa os folds 0 a 4; ``--folds`` parcial só vale com ``--rascunho``."""
    todos = [int(k) for k in params["folds_oficiais"]]
    if folds_arg is not None and len(folds_arg) and not rascunho:
        raise comum.ErroComplementar(
            "--folds só é aceito com --rascunho: a execução oficial usa os folds 0 a 4 (definição 1)")
    if not rascunho:
        if sorted(layout.folds(cfg)) != sorted(todos):
            raise comum.ErroComplementar(f"a execução oficial exige os folds {todos}; protocol.folds = {layout.folds(cfg)}")
        return todos
    pedidos = comum.folds_pedidos(cfg, folds_arg) if folds_arg else list(todos)
    fora = [k for k in pedidos if k not in todos]
    if fora:
        raise comum.ErroComplementar(f"folds fora de {todos}: {fora}")
    return sorted(dict.fromkeys(int(k) for k in pedidos))


# ============================================================================
# Definições 2 a 5 — pares, lados, genuínos em comum e escores
# ============================================================================

def pares_olhos_opostos(image_ids: Sequence[str], subjects: Sequence[str], imagens: Mapping[str, np.ndarray],
                        conteudo: Sequence[str], nome: str) -> tuple[layout.PairSet, int]:
    """Definição 2: os pares de olhos opostos do mesmo indivíduo (``PairSet`` em memória) e o número de excluídos.

    Para cada indivíduo, um par por combinação de uma imagem do olho esquerdo com uma do direito (na ordem do
    indivíduo, da imagem esquerda e da direita). Sai todo par cujas duas imagens têm o mesmo ``content_sha256``
    (regra da seção 4.3 do protocolo). ``idx_a`` é a imagem esquerda e ``idx_b`` a direita, com ``idx_a < idx_b``;
    ``label = 1`` serve só à AUC: o par não é genuíno. O conjunto nunca é gravado em ``data/pairs`` nem somado
    aos impostores.
    """
    indice = np.asarray(imagens["indice"])
    olho = np.asarray(imagens["olho"])
    conteudo = np.asarray(conteudo).astype(str)
    if conteudo.shape[0] != len(image_ids):
        raise comum.ErroComplementar("conteudo deve ter um content_sha256 por imagem")
    pos = np.arange(len(image_ids), dtype=np.int64)
    blocos_a, blocos_b = [], []
    for s in range(len(subjects)):
        esq = pos[(indice == s) & (olho == "L")]
        dire = pos[(indice == s) & (olho == "R")]
        a, b = np.meshgrid(esq, dire, indexing="ij")
        blocos_a.append(a.ravel())
        blocos_b.append(b.ravel())
    ia = np.concatenate(blocos_a) if blocos_a else np.zeros(0, dtype=np.int64)
    ib = np.concatenate(blocos_b) if blocos_b else np.zeros(0, dtype=np.int64)
    identico = conteudo[ia] == conteudo[ib]
    n_excluidos = int(identico.sum())
    ia, ib = ia[~identico], ib[~identico]
    if np.any(ia >= ib):
        raise comum.ErroComplementar("par de olhos opostos com idx_a >= idx_b: L deveria vir antes de R (definição 2)")
    subj = indice[ia].astype(np.int32)
    meta = {"name": nome, "regra": "olho esquerdo x olho direito do mesmo indivíduo (todas as combinações)",
            "label": "1 só para a AUC; o par não é genuíno", "orientacao": "idx_a = imagem esquerda (L), idx_b = direita (R)",
            "identical_rule": layout.IDENTICAL_RULE, "n_excluidos_conteudo_identico": n_excluidos}
    ps = layout.PairSet(name=nome, image_ids=np.asarray(image_ids), idx_a=ia.astype(np.int32), idx_b=ib.astype(np.int32),
                        label=np.ones(ia.size, dtype=np.int8), subjects=np.asarray(subjects), subj_a=subj,
                        subj_b=subj.copy(), meta=meta)
    return ps, n_excluidos


def lado_dos_impostores(idx_a: np.ndarray, idx_b: np.ndarray, label: np.ndarray, olho: np.ndarray) -> np.ndarray:
    """Definição 3: para cada impostor (``label = 0``, na ordem dos impostores), ``True`` se é "do mesmo lado"
    (as duas imagens do mesmo olho) e ``False`` se é "de lados opostos"."""
    imp = np.asarray(label) == 0
    return np.asarray(olho)[np.asarray(idx_a)[imp]] == np.asarray(olho)[np.asarray(idx_b)[imp]]


def genuinos_em_comum(label: np.ndarray, score_b: np.ndarray) -> np.ndarray:
    """Definição 4: máscara (sobre todos os pares) dos genuínos de teste cujo escore de B é finito."""
    return (np.asarray(label) == 1) & np.isfinite(np.asarray(score_b, dtype=np.float64))


def escores_cosseno(embeddings: np.ndarray, image_ids: Sequence[str], pairset) -> np.ndarray:
    """Definição 5: ``scoring.cosine_pair_scores(E32, image_ids, pairset)`` com ``chunk`` no padrão.

    ``E32`` é a matriz de ``Execucao.embeddings`` convertida de volta a float32 (a volta float32 → float64 →
    float32 é exata; não há renormalização). É o caminho de ``e1_run.py`` que o controle 2 confere.
    """
    return scoring.cosine_pair_scores(np.asarray(embeddings, dtype=np.float32), image_ids, pairset)


def parametros_casador(cfg):
    """``MatcherParams.from_mapping(irisauth.baseline.codes.matcher_settings(cfg))``."""
    from irisauth.baseline.codes import matcher_settings
    from irisauth.baseline.hamming import MatcherParams

    return MatcherParams.from_mapping(matcher_settings(cfg))


def escores_hamming_linhas(codes, rows_a: np.ndarray, rows_b: np.ndarray, params, chunk: int, threads: int,
                           block: int) -> np.ndarray:
    """Definição 5: ``hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape,
    rows_a, rows_b, params=..., chunk=..., threads=..., block=...)``; a sonda é ``rows_a``."""
    from irisauth.baseline import hamming

    return hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape,
                               np.asarray(rows_a), np.asarray(rows_b), params=params, chunk=int(chunk),
                               threads=int(threads), block=int(block))


def escores_hamming(codes, pairset, params, chunk: int, threads: int, block: int) -> np.ndarray:
    """Definição 5 (B nos pares de olhos opostos): ``rows = pairset.align(codes.image_ids)`` e a chamada de
    :func:`escores_hamming_linhas` com ``rows[pairset.idx_a]`` (sonda; a imagem esquerda) e ``rows[pairset.idx_b]``."""
    rows = pairset.align(codes.image_ids)
    return escores_hamming_linhas(codes, rows[pairset.idx_a], rows[pairset.idx_b], params, chunk, threads, block)


def iguais_bit_a_bit(a: np.ndarray, b: np.ndarray) -> bool:
    """Controles 2 e 3: mesmos NaN nas mesmas posições e os demais valores float32 idênticos bit a bit."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    b = np.ascontiguousarray(np.asarray(b, dtype=np.float32))
    if a.shape != b.shape:
        return False
    na, nb = np.isnan(a), np.isnan(b)
    if not np.array_equal(na, nb):
        return False
    return bool(np.array_equal(a[~na].view(np.uint32), b[~nb].view(np.uint32)))


# ============================================================================
# Definição 7 — limiares
# ============================================================================

@dataclass(frozen=True)
class Limiar:
    """Um limiar usado (linha de ``limiares_usados.csv``). A regra de decisão é ``escore >= limiar``."""

    sistema: str
    origem: str
    nome: str
    valor: float
    arquivo: str
    campo_ou_regra: str
    politica_nan: str
    conjunto: str
    fmr: float
    fnmr: float
    n_genuinos: int
    n_impostores: int

    @property
    def com_ic(self) -> bool:
        """Limiares de 7(a) e 7(b) têm IC; os de 7(c) não."""
        return self.origem in ORIGENS_COM_IC


def nome_do_alvo(alvo: float) -> str:
    """Nome do limiar de FMR alvo, o mesmo de ``model_meta.json``: ``fmr_0.01``, ``fmr_0.001``, ``fmr_0.0001``."""
    return scoring.fmr_key(float(alvo))


def limiares_gravados(sistema: str, model_meta: Mapping[str, Any], arquivo: str, chaves: Sequence[str],
                      n_genuinos: int, n_impostores: int) -> list[Limiar]:
    """Definição 7(a): ``thresholds[c]`` do ``model_meta.json`` do fold, sem recálculo; a FMR e a FNMR na validação
    são as de ``threshold_details[c]``."""
    out = []
    for c in chaves:
        det = model_meta["threshold_details"][c]
        out.append(Limiar(sistema, VAL_GRAVADO, str(c), float(model_meta["thresholds"][c]), arquivo,
                          f'thresholds["{c}"]; taxas de threshold_details["{c}"]', str(model_meta["nan_policy"]),
                          "validacao", float(det["fmr"]), float(det["fnmr"]), int(n_genuinos), int(n_impostores)))
    return out


def limiares_validacao_b(gv: np.ndarray, iv: np.ndarray, alvos: Sequence[float], arquivo: str) -> list[Limiar]:
    """Definição 7(b): limiares de validação de B com ``omit``, por :func:`validacao_b.limiares`.

    EER: ``biometric.eer_with_threshold(gen_v, imp_v, nan_policy="omit")[1]``; FMR alvo:
    ``scoring.impostor_threshold_at_fmr(imp_v_finitos, alvo)`` (k = ⌊alvo·n_finitos + 1e-9⌋). FMR e FNMR na
    validação: ``biometric.rates_at_threshold(gen_v, imp_v, t, "omit")`` (:func:`validacao_b.taxas_na_validacao`).
    """
    lim = validacao_b.limiares(gv, iv, "omit", alvos)
    cont = validacao_b.contagens(gv, iv)
    out = []
    for nome, t in lim.items():
        tx = validacao_b.taxas_na_validacao(gv, iv, t, "omit")
        if nome == "eer":
            regra = "biometric.eer_with_threshold(gen_v, imp_v, nan_policy='omit')[1]"
        else:
            regra = f"scoring.impostor_threshold_at_fmr(imp_v_finitos, {float(nome.split('_', 1)[1]):g})"
        out.append(Limiar("openiris", VAL_CALCULADO, nome, float(t), arquivo, regra, "omit", "validacao",
                          tx["fmr"], tx["fnmr"], cont["genuinos_com_escore"], cont["impostores_com_escore"]))
    return out


def limiares_recalibrados(sistema: str, gen: np.ndarray, imp: np.ndarray, politica: str, alvos: Sequence[float],
                          inclui_eer: bool, arquivo: str) -> list[Limiar]:
    """Definição 7(c): limiares recalibrados no teste, com todos os impostores (os dois lados).

    EER: ``biometric.eer_with_threshold(gen_t, imp_t, politica)[1]`` (FMR e FNMR por ``rates_at_threshold``);
    FMR alvo: ``biometric.threshold_at_fmr(gen_t, imp_t, alvo, politica)``, de onde saem também a FMR e a FNMR.
    """
    g = np.asarray(gen, dtype=np.float64)
    i = np.asarray(imp, dtype=np.float64)
    n_g = int(np.isfinite(g).sum()) if politica == "omit" else int(g.size)
    n_i = int(np.isfinite(i).sum()) if politica == "omit" else int(i.size)
    out = []
    if inclui_eer:
        t = float(biometric.eer_with_threshold(g, i, nan_policy=politica)[1])
        fmr, fnmr = biometric.rates_at_threshold(g, i, t, politica)
        out.append(Limiar(sistema, RECALIBRADO, "eer", t, arquivo,
                          f"biometric.eer_with_threshold(gen_t, imp_t, '{politica}')[1]", politica, "teste",
                          float(fmr), float(fnmr), n_g, n_i))
    for alvo in alvos:
        r = biometric.threshold_at_fmr(g, i, float(alvo), politica)
        out.append(Limiar(sistema, RECALIBRADO, nome_do_alvo(alvo), float(r["threshold"]), arquivo,
                          f"biometric.threshold_at_fmr(gen_t, imp_t, {float(alvo):g}, '{politica}')['threshold']",
                          politica, "teste", float(r["fmr"]), float(r["fnmr"]), n_g, n_i))
    return out


# ============================================================================
# Definição 8 — forma das estatísticas com intervalo
# ============================================================================

def indice_par(lo: np.ndarray, hi: np.ndarray, n: int) -> np.ndarray:
    """Definição 8: índice do par de indivíduos {lo, hi} (lo < hi) na ordem de ``numpy.triu_indices(n, 1)``."""
    lo = np.asarray(lo, dtype=np.int64)
    hi = np.asarray(hi, dtype=np.int64)
    if np.any(lo >= hi):
        raise ValueError("indice_par exige lo < hi")
    return lo * int(n) - (lo * (lo + 1)) // 2 + (hi - lo - 1)


def pesos_de_pares(M: np.ndarray) -> np.ndarray:
    """Definição 8: peso de cada par de indivíduos {s, t} em cada réplica, ``m_b[s]·m_b[t]`` (R × S(S−1)/2)."""
    M = np.asarray(M, dtype=np.float64)
    ta, tb = np.triu_indices(M.shape[1], 1)
    return M[:, ta] * M[:, tb]


@dataclass
class Somas:
    """Definição 8: somas por unidade (indivíduo, ou par de indivíduos) de um grupo de pares com escore.

    ``s1`` e ``s2`` são Σ(x − c) e Σ(x − c)², com ``c`` = ``centro`` fixo do grupo (a média com w = 1). A média
    e o desvio da definição 8 não dependem de ``c`` (são invariantes por translação); o centro só evita a perda
    de dígitos de Σw·x² − N·média² quando a média é grande diante do desvio (escores de B).
    """

    n: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    aceitos: np.ndarray
    centro: float


def somas(unidade: np.ndarray, x: np.ndarray, n_unidades: int, limiares: Sequence[float] = (),
          centro: float | None = None) -> Somas:
    """Definições 6 e 8: somas por unidade dos pares COM escore (o par sem escore sai do numerador e do
    denominador, a política ``omit`` de B; A e a ResNet50 não têm NaN) e as contagens ``1[x >= t]`` por limiar."""
    u = np.asarray(unidade, dtype=np.int64).ravel()
    x = np.asarray(x, dtype=np.float64).ravel()
    if u.shape != x.shape:
        raise ValueError("unidade e x devem ter o mesmo tamanho")
    U = int(n_unidades)
    if u.size and (u.min() < 0 or u.max() >= U):
        raise ValueError("índice de unidade fora de 0..n_unidades-1")
    fin = np.isfinite(x)
    u, v = u[fin], x[fin]
    c = (float(np.mean(v)) if v.size else 0.0) if centro is None else float(centro)
    d = v - c
    n = np.bincount(u, minlength=U).astype(np.float64)
    s1 = np.bincount(u, weights=d, minlength=U)
    s2 = np.bincount(u, weights=d * d, minlength=U)
    ac = np.zeros((len(limiares), U), dtype=np.float64)
    for j, t in enumerate(limiares):
        ac[j] = np.bincount(u, weights=(v >= float(t)).astype(np.float64), minlength=U)
    return Somas(n=n, s1=s1, s2=s2, aceitos=ac, centro=c)


@dataclass
class Ponderadas:
    """Definição 8: N = Σw, Σw·(x − c), Σw·(x − c)² e Σw·1[x >= t], uma posição por réplica (ou uma só no ponto)."""

    N: np.ndarray
    S1: np.ndarray
    S2: np.ndarray
    A: np.ndarray
    centro: float


def ponderar(s: Somas, W: np.ndarray) -> Ponderadas:
    """Definição 8: as somas do grupo com os pesos ``W`` (R × unidades): ``m_b[s]`` por indivíduo, ou
    ``m_b[s]·m_b[t]`` por par de indivíduos (:func:`pesos_de_pares`); na estimativa pontual, ``W`` = 1."""
    W = np.asarray(W, dtype=np.float64)
    A = _matmul(W, s.aceitos.T) if s.aceitos.shape[0] else np.zeros((W.shape[0], 0))
    return Ponderadas(N=_matmul(W, s.n), S1=_matmul(W, s.s1), S2=_matmul(W, s.s2), A=A, centro=s.centro)


def media(p: Ponderadas) -> np.ndarray:
    """Definição 8: média = Σw·x / N (indefinida com N = 0)."""
    return p.centro + _dividir(p.S1, p.N)


def desvio(p: Ponderadas) -> np.ndarray:
    """Definição 8: desvio padrão = √((Σw·x² − N·média²)/(N − 1)), calculado sobre x − c (indefinido com N ≤ 1).

    Com w = 1 coincide com o ``std(ddof=1)`` de ``e1_analysis.score_distribution`` (controle 5).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (p.S2 - _dividir(p.S1 ** 2, p.N)) / (p.N - 1.0)
    var = np.where(p.N > 1, np.maximum(var, 0.0), np.nan)
    return np.sqrt(var)


def fracao(p: Ponderadas, j: int) -> np.ndarray:
    """Definição 8: fração aceita no limiar ``j`` = Σw·1[x >= t] / N."""
    return _dividir(p.A[:, j], p.N)


# ============================================================================
# Definições 9 a 12 — sonda, lado, concentração e distância de quadro
# ============================================================================

def estatisticas_sonda(lr: Ponderadas, io: Ponderadas) -> dict[str, np.ndarray]:
    """Definição 9 (grandezas sem limiar, menos a AUC): ``media_lr``, ``dp_lr``, ``media_imp_opostos``,
    ``dp_imp_opostos``, ``diferenca_medias = media_lr − media_imp_opostos`` e
    ``dprime = diferenca_medias / √((dp_lr² + dp_imp_opostos²)/2)`` (com sinal)."""
    m_lr, d_lr = media(lr), desvio(lr)
    m_io, d_io = media(io), desvio(io)
    dif = m_lr - m_io
    with np.errstate(invalid="ignore"):
        conjunto = np.sqrt((d_lr ** 2 + d_io ** 2) / 2.0)
    return {"media_lr": m_lr, "dp_lr": d_lr, "media_imp_opostos": m_io, "dp_imp_opostos": d_io,
            "diferenca_medias": dif, "dprime": _dividir(dif, conjunto)}


def estatisticas_sonda_limiar(lr: Ponderadas, io: Ponderadas, j: int) -> dict[str, np.ndarray]:
    """Definição 9 (por limiar): ``aceitos_lr``, ``fmr_imp_opostos``, ``diferenca_aceitos`` e ``razao_aceitos``
    (indefinida com denominador zero)."""
    a = fracao(lr, j)
    f = fracao(io, j)
    return {"aceitos_lr": a, "fmr_imp_opostos": f, "diferenca_aceitos": a - f, "razao_aceitos": _dividir(a, f)}


def suporte_sonda(s_lr: Somas, s_io: Somas, j: int) -> dict[str, float]:
    """Definição 9 (contagens de suporte, sem IC): pares de olhos opostos aceitos, indivíduos com ao menos um par
    aceito, impostores de lados opostos aceitos e pares de indivíduos com ao menos um desses falsos aceites."""
    return {"n_lr_aceitos": float(s_lr.aceitos[j].sum()),
            "n_individuos_com_lr_aceito": float(np.count_nonzero(s_lr.aceitos[j] > 0)),
            "n_fa_imp_opostos": float(s_io.aceitos[j].sum()),
            "n_pares_individuos_com_fa_opostos": float(np.count_nonzero(s_io.aceitos[j] > 0))}


def estatisticas_por_lado(m: Ponderadas, o: Ponderadas) -> dict[str, np.ndarray]:
    """Definição 10 (linhas sem limiar): ``proporcao_mesmo_lado = n_mesmo/(n_mesmo + n_oposto)``, ``media_mesmo``
    e ``media_oposto`` (pesos da definição 8)."""
    return {"proporcao_mesmo_lado": _dividir(m.N, m.N + o.N), "media_mesmo": media(m), "media_oposto": media(o)}


def estatisticas_por_lado_limiar(m: Ponderadas, o: Ponderadas, j: int) -> dict[str, np.ndarray]:
    """Definição 10 (por limiar): ``fmr_mesmo``, ``fmr_oposto``, ``fmr_todos``, ``diferenca_fmr``, ``razao_fmr``
    (indefinida com ``fa_oposto = 0``) e ``fracao_fa_mesmo_lado`` (indefinida sem falso aceite)."""
    fm = fracao(m, j)
    fo = fracao(o, j)
    fa_m, fa_o = m.A[:, j], o.A[:, j]
    return {"fmr_mesmo": fm, "fmr_oposto": fo, "fmr_todos": _dividir(fa_m + fa_o, m.N + o.N),
            "diferenca_fmr": fm - fo, "razao_fmr": np.where(fa_o > 0, _dividir(fm, fo), np.nan),
            "fracao_fa_mesmo_lado": _dividir(fa_m, fa_m + fa_o)}


def concentracao(fa_mesmo: np.ndarray, fa_oposto: np.ndarray, comparaveis: np.ndarray, n_pares_nominal: int,
                 top_n: int = 10, cobertura: float = 0.5) -> dict[str, float]:
    """Definição 11: concentração dos falsos aceites por par de indivíduos {subj_a, subj_b}, sem ordem.

    ``fa_mesmo`` e ``fa_oposto`` são os falsos aceites de cada lado por par de indivíduos; ``comparaveis``, os
    impostores com escore por par. ``fracao_top10`` = soma das ``top_n`` maiores contagens / ``n_fa`` (empates não
    mudam a soma); ``n_pares_50pct`` = menor k com as k maiores contagens somando ≥ ``cobertura``·``n_fa``. Sem
    falso aceite, os dois ficam vazios (NaN).
    """
    m = np.asarray(fa_mesmo, dtype=np.float64)
    o = np.asarray(fa_oposto, dtype=np.float64)
    fa = m + o
    n_fa = float(fa.sum())
    out: dict[str, Any] = {
        "n_fa": int(n_fa), "n_fa_mesmo_lado": int(m.sum()), "n_fa_lado_oposto": int(o.sum()),
        "n_pares_individuos": int(n_pares_nominal),
        "n_pares_individuos_comparaveis": int(np.count_nonzero(np.asarray(comparaveis) > 0)),
        "n_pares_com_fa": int(np.count_nonzero(fa > 0)), "n_pares_com_fa_mesmo_lado": int(np.count_nonzero(m > 0)),
        "n_pares_com_fa_lado_oposto": int(np.count_nonzero(o > 0)),
        "fracao_top10": float("nan"), "n_pares_50pct": float("nan")}
    if n_fa > 0:
        ordem = np.sort(fa)[::-1]
        out["fracao_top10"] = float(ordem[: int(top_n)].sum() / n_fa)
        acum = np.cumsum(ordem)
        out["n_pares_50pct"] = int(np.searchsorted(acum, float(cobertura) * n_fa, side="left") + 1)
    return out


def distancia_de_quadro(quadro_a: np.ndarray, quadro_b: np.ndarray) -> np.ndarray:
    """Definições 12 e 14: d = |quadro da imagem a − quadro da imagem b|."""
    return np.abs(np.asarray(quadro_a, dtype=np.int64) - np.asarray(quadro_b, dtype=np.int64))


def estatisticas_quadro(perto: Ponderadas, longe: Ponderadas, diferenca_medias: np.ndarray) -> dict[str, np.ndarray]:
    """Definição 12: contraste de proximidade c = M(d ∈ próximos) − M(d ∈ distantes), com M a média AGRUPADA sobre
    os pares do grupo (pesos da definição 8, não a média das médias por d), e o contraste relativo
    c / ``diferenca_medias`` (definição 9, população ``todos``)."""
    c = media(perto) - media(longe)
    return {"contraste_proximidade": c, "contraste_relativo": _dividir(c, diferenca_medias)}


# ============================================================================
# Definição 13 — dimensionalidade efetiva
# ============================================================================

def dimensionalidade(X: np.ndarray, fracoes: Sequence[float] = (0.90, 0.99)) -> dict[str, Any]:
    """Definição 13: espectro da covariância dos embeddings de teste.

    C = ``numpy.cov(X, rowvar=False)`` (centrada, ddof = 1); λ = ``numpy.linalg.eigvalsh(C)`` em ordem
    decrescente; o menor autovalor é gravado antes de os negativos irem a zero. PR = (Σλ)²/Σλ²; k_f = menor k com
    a soma dos k primeiros λ ≥ f·Σλ; ``fracao_lambda1`` = λ₁/Σλ.
    """
    X = np.asarray(X, dtype=np.float64)
    C = np.cov(X, rowvar=False)
    lam = np.linalg.eigvalsh(C)[::-1].copy()
    menor = float(lam.min())
    lam = np.clip(lam, 0.0, None)
    total = float(lam.sum())
    acum = np.cumsum(lam)
    out: dict[str, Any] = {
        "n_imagens": int(X.shape[0]), "dimensao_nominal": int(X.shape[1]),
        "razao_participacao": total ** 2 / float(np.sum(lam ** 2)),
        "fracao_lambda1": float(lam[0] / total), "menor_autovalor_antes_do_corte": menor,
        "autovalores": lam, "fracao_variancia": lam / total, "fracao_acumulada": acum / total,
    }
    for f in fracoes:
        out[f"k{int(round(100 * float(f)))}"] = int(np.searchsorted(acum, float(f) * total, side="left") + 1)
    return out


# ============================================================================
# Definição 14 — postos ponderados e correlação de Spearman
# ============================================================================

def postos_ponderados(v: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Definição 14: posto médio de cada item quando o item i aparece ``W[r, i]`` vezes na réplica r.

    Com cópias, o grupo de empate j ocupa as posições C_j + 1 a C_j + T_j (T_j = massa do grupo, C_j = massa
    abaixo dele) e o posto médio é C_j + (T_j + 1)/2: é exatamente o ``rankdata(method="average")`` do conjunto
    replicado. Com ``W`` = 1 reproduz ``scipy.stats.rankdata``.
    """
    v = np.asarray(v, dtype=np.float64).ravel()
    W = np.asarray(W, dtype=np.float64)
    ordem = np.argsort(v, kind="stable")
    vs = v[ordem]
    novo = np.empty(vs.size, dtype=bool)
    if vs.size:
        novo[0] = True
        np.not_equal(vs[1:], vs[:-1], out=novo[1:])
    inicios = np.flatnonzero(novo)
    grupo = np.empty(v.size, dtype=np.int64)
    grupo[ordem] = np.cumsum(novo) - 1
    T = np.add.reduceat(W[:, ordem], inicios, axis=1)
    C = np.cumsum(T, axis=1) - T
    return (C + (T + 1.0) / 2.0)[:, grupo]


def pearson_ponderado(rx: np.ndarray, ry: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Definição 14: correlação de Pearson com pesos de frequência (uma por linha); indefinida sem variância."""
    rx, ry, W = (np.asarray(a, dtype=np.float64) for a in (rx, ry, W))
    tot = W.sum(axis=1)
    mx = _dividir((W * rx).sum(axis=1), tot)
    my = _dividir((W * ry).sum(axis=1), tot)
    dx = rx - mx[:, None]
    dy = ry - my[:, None]
    sxy = (W * dx * dy).sum(axis=1)
    sxx = (W * dx * dx).sum(axis=1)
    syy = (W * dy * dy).sum(axis=1)
    with np.errstate(invalid="ignore"):
        den = np.sqrt(sxx * syy)
    return np.where((tot > 0) & (sxx > 0) & (syy > 0), _dividir(sxy, den), np.nan)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Definição 14: ρ de Spearman = Pearson entre os postos médios (``scipy.stats.rankdata``, ``method="average"``)."""
    from scipy.stats import rankdata

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    rx = rankdata(x, method="average")[None, :]
    ry = rankdata(y, method="average")[None, :]
    return float(pearson_ponderado(rx, ry, np.ones_like(rx))[0])


def spearman_replicas(x: np.ndarray, y: np.ndarray, individuo: np.ndarray, M: np.ndarray,
                      bloco: int = 200) -> np.ndarray:
    """Definição 14 (incerteza): ρ em cada réplica, com os genuínos do indivíduo s repetidos ``M[b, s]`` vezes
    (postos ponderados equivalentes à replicação explícita; o controle 6 confere as duas formas)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g = np.asarray(individuo, dtype=np.int64)
    M = np.asarray(M, dtype=np.float64)
    out = np.full(M.shape[0], np.nan)
    if x.size == 0:
        return out
    for r0 in range(0, M.shape[0], int(bloco)):
        W = M[r0:r0 + int(bloco)][:, g]
        out[r0:r0 + W.shape[0]] = pearson_ponderado(postos_ponderados(x, W), postos_ponderados(y, W), W)
    return out


def rotulo_magnitude(rho: float, limites: Sequence[float] = (0.10, 0.30, 0.50),
                     rotulos: Sequence[str] = ("praticamente nula", "fraca", "moderada", "forte")) -> str:
    """Definição 14: rótulo pela estimativa pontual de |ρ| sem arredondar: [0; 0,10) "praticamente nula",
    [0,10; 0,30) "fraca", [0,30; 0,50) "moderada" e [0,50; 1] "forte"."""
    if not _finito(rho):
        return ""
    return str(rotulos[int(np.searchsorted(np.asarray(limites, dtype=np.float64), abs(float(rho)), side="right"))])


# ============================================================================
# Definição 15 — valores, intervalos e agregado entre folds
# ============================================================================

@dataclass
class Valor:
    """Uma grandeza num nível: estimativa pontual e, se tiver IC, as réplicas do bootstrap."""

    estimativa: float
    amostras: np.ndarray | None = None


def valor(ponto: Any, replicas: Any = None) -> Valor:
    """``Valor`` a partir do vetor da estimativa pontual (uma posição) e das réplicas (ou ``None``: sem IC)."""
    return Valor(float(np.asarray(ponto, dtype=np.float64).ravel()[0]),
                 None if replicas is None else np.asarray(replicas, dtype=np.float64).ravel())


def campos_ic(v: Valor, ci_level: float) -> dict[str, Any]:
    """Estimativa, IC percentil de 95% (``Estimate.from_samples``) e ``n_replicas_validas``.

    Regra das réplicas indefinidas: se alguma das réplicas for indefinida, a grandeza fica "sem IC" naquele
    nível (``percentile_ci`` as ignoraria em silêncio); ``n_replicas_validas`` é sempre gravado. ``n_replicas``
    (o total de réplicas) acompanha a linha para o texto e não é coluna dos CSV.
    """
    if v.amostras is None:
        return {"estimativa": v.estimativa, "ic_inf": None, "ic_sup": None, "n_replicas_validas": None,
                "n_replicas": None}
    est = Estimate.from_samples("grandeza", v.estimativa, v.amostras, float(ci_level))
    tem_ic = _finito(v.estimativa) and est.n_valid == est.n_boot
    return {"estimativa": v.estimativa, "ic_inf": est.ci_low if tem_ic else None,
            "ic_sup": est.ci_high if tem_ic else None, "n_replicas_validas": int(est.n_valid),
            "n_replicas": int(est.n_boot)}


def agregar_linhas(por_fold: Mapping[int, Sequence[dict]], chave: Sequence[str], sementes: Mapping[int, int],
                   n_individuos: int, ci_level: float, n_folds: int,
                   contagem: Callable[[Mapping[str, Any]], bool] = lambda r: False,
                   colunas_contagem: Sequence[str] = ()) -> list[dict]:
    """Definição 15: linhas de agregado de uma tabela "longa" (uma grandeza por linha, com ``_v``: :class:`Valor`).

    A "Média dos folds" é a média dos valores por fold (inclusive nas razões); indefinida num fold, indefinida
    na média. Com IC, a réplica b do agregado é a média das réplicas b dos folds (``Estimate.from_samples``,
    ``BootstrapResult`` com ``meta = {"seed": s_k, "n_subjects": 200}`` e
    ``aggregate_folds(mode="independent", n_folds=5)``). Contagens (``contagem(linha)``) trazem também o mínimo e
    o máximo. ``colunas_contagem`` são colunas de apoio, levadas com a mesma estatística do escopo. As linhas de
    agregado não têm ``limiar_valor``.
    """
    folds = sorted(int(k) for k in por_fold)
    indices = {k: {tuple(r[c] for c in chave): r for r in por_fold[k]} for k in folds}
    ordem = [tuple(r[c] for c in chave) for r in por_fold[folds[0]]]
    for k in folds:
        if set(indices[k]) != set(ordem) or len(indices[k]) != len(por_fold[k]):
            raise comum.ErroComplementar(f"as linhas do Fold {k + 1} não correspondem às do Fold {folds[0] + 1}")
    com_ic = [key for key in ordem if all(indices[k][key]["_v"].amostras is not None for k in folds)]
    agregados: dict[tuple, Valor] = {}
    if com_ic:
        nomes = {key: f"g{i}" for i, key in enumerate(com_ic)}
        resultados = {
            k: BootstrapResult(
                estimates={nomes[key]: Estimate.from_samples(nomes[key], indices[k][key]["_v"].estimativa,
                                                             indices[k][key]["_v"].amostras, float(ci_level))
                           for key in com_ic},
                meta={"seed": int(sementes[k]), "n_subjects": int(n_individuos)})
            for k in folds}
        agg = bootstrap.aggregate_folds(resultados, mode="independent", n_folds=int(n_folds))
        for key in com_ic:
            e = agg.groups["value"][nomes[key]]
            agregados[key] = Valor(float(e.estimate), np.asarray(e.samples, dtype=np.float64))
    saida = []
    for key in ordem:
        linhas_k = [indices[k][key] for k in folds]
        pontos = np.array([r["_v"].estimativa for r in linhas_k], dtype=np.float64)
        escopos: list[tuple[str, Valor, Callable]] = [
            (ESCOPO_MEDIA, agregados.get(key, Valor(float(np.mean(pontos)))), np.mean)]
        if contagem(linhas_k[0]):
            escopos += [(ESCOPO_MIN, Valor(float(np.min(pontos))), np.min),
                        (ESCOPO_MAX, Valor(float(np.max(pontos))), np.max)]
        for escopo, v, f in escopos:
            linha = {c: val for c, val in zip(chave, key)}
            linha.update(escopo=escopo, fold=None, fold_rotulo=ROTULO_ESCOPO[escopo], _v=v)
            if "limiar_valor" in linhas_k[0]:
                linha["limiar_valor"] = None
            for c in colunas_contagem:
                linha[c] = float(f(np.array([r[c] for r in linhas_k], dtype=np.float64)))
            saida.append(linha)
    return saida


def agregar_largo(por_fold: Mapping[int, Sequence[dict]], chave: Sequence[str],
                  colunas: Sequence[str]) -> list[dict]:
    """Definição 15 para tabelas "largas" sem IC (concentração e dimensionalidade): média, mínimo e máximo de
    cada coluna entre os folds (indefinida num fold, indefinida no agregado); sem ``limiar_valor``."""
    folds = sorted(int(k) for k in por_fold)
    indices = {k: {tuple(r[c] for c in chave): r for r in por_fold[k]} for k in folds}
    ordem = [tuple(r[c] for c in chave) for r in por_fold[folds[0]]]
    saida = []
    for key in ordem:
        linhas_k = [indices[k][key] for k in folds]
        for escopo, f in ((ESCOPO_MEDIA, np.mean), (ESCOPO_MIN, np.min), (ESCOPO_MAX, np.max)):
            linha = {c: val for c, val in zip(chave, key)}
            linha.update(escopo=escopo, fold=None, fold_rotulo=ROTULO_ESCOPO[escopo])
            if "limiar_valor" in linhas_k[0]:
                linha["limiar_valor"] = None
            for c in colunas:
                linha[c] = float(f(np.array([r[c] for r in linhas_k], dtype=np.float64)))
            saida.append(linha)
    return saida


# ============================================================================
# Definição 16 — unidades e arredondamento
# ============================================================================

def casas_taxa(ref: Any) -> int:
    """Definição 16: taxas em % com 2 casas, ou 3 quando a estimativa pontual for menor que 0,1%."""
    return 3 if _finito(ref) and abs(float(ref)) < 0.001 else 2


def fmt_taxa(x: Any, ref: Any = None) -> str:
    """Definição 16: taxa em percentual (casas decididas pela estimativa pontual ``ref``)."""
    if not _finito(x):
        return common.MISSING
    return common.fmt_num(100.0 * float(x), casas_taxa(x if ref is None else ref)) + "%"


def fmt_pp(x: Any) -> str:
    """Definição 16: diferença em pontos percentuais, com 2 casas."""
    return common.fmt_num(100.0 * float(x), 2) if _finito(x) else common.MISSING


def fmt3(x: Any) -> str:
    """Definição 16: médias, desvios, d′, AUC e ρ com 3 casas."""
    return common.fmt_num(float(x), 3) if _finito(x) else common.MISSING


def fmt1(x: Any) -> str:
    """Definição 16: razão de participação e razões com 1 casa."""
    return common.fmt_num(float(x), 1) if _finito(x) else common.MISSING


def fmt_int(x: Any) -> str:
    """Definição 16: k90, k99 e contagens como inteiros (separador de milhar brasileiro)."""
    return common.fmt_int(int(round(float(x)))) if _finito(x) else common.MISSING


def fmt_fracao_pct1(x: Any) -> str:
    """Contraste relativo como percentual do excesso, com 1 casa (a casa das razões da definição 16).

    DESVIO DA ESPECIFICAÇÃO: a regra 5 da leitura e a definição 16 não fixam se r é escrito como razão ou como
    percentual; no relatório vai em percentual com 1 casa, e no CSV fica a fração sem arredondar.
    """
    return common.fmt_num(100.0 * float(x), 1) + "%" if _finito(x) else common.MISSING


def fmt_alvo(alvo: float) -> str:
    """Alvo de FMR em percentual: 0,01 → "1%", 0,001 → "0,1%", 0,0001 → "0,01%"."""
    return f"{100.0 * float(alvo):g}".replace(".", ",") + "%"


def nome_limiar(nome: str) -> str:
    """Nome do limiar no texto: "de EER" ou "de FMR de x"."""
    return "de EER" if nome == "eer" else f"de FMR de {fmt_alvo(float(nome.split('_', 1)[1]))}"


def com_ic(linha: Mapping[str, Any], fmt: Callable[[Any], str], taxa: bool = False) -> str:
    """Valor com o IC entre colchetes, com as casas decididas pela estimativa pontual; ou "sem IC" (com o número de
    réplicas indefinidas, quando é esse o motivo)."""
    est = linha.get("estimativa")
    f = (lambda x: fmt_taxa(x, est)) if taxa else fmt
    if _finito(linha.get("ic_inf")) and _finito(linha.get("ic_sup")):
        return f"{f(est)} [{f(linha['ic_inf'])}; {f(linha['ic_sup'])}]"
    n, total = linha.get("n_replicas_validas"), linha.get("n_replicas")
    if _finito(n) and _finito(total) and _finito(est) and int(n) < int(total):
        return f"{f(est)} (sem IC: {int(total) - int(n)} réplicas indefinidas)"
    return f"{f(est)} (sem IC)"


def posicao_ic(linha: Mapping[str, Any] | None, referencia: float) -> str | None:
    """"acima", "contem" ou "abaixo" do IC em relação à referência; ``None`` sem IC."""
    if linha is None or not (_finito(linha.get("ic_inf")) and _finito(linha.get("ic_sup"))):
        return None
    lo, hi = float(linha["ic_inf"]), float(linha["ic_sup"])
    if lo > referencia:
        return "acima"
    if hi < referencia:
        return "abaixo"
    return "contem"


# ============================================================================
# Definição 17 e leitura prevista
# ============================================================================

# Linha citada pela especificação (versão do protocolo do commit 95369d7, de 19/11/2026) -> trecho que a
# identifica. As linhas são procuradas no protocolo lido nesta execução (DESVIO DA ESPECIFICAÇÃO: os números de
# linha do texto fixo passaram a apontar para outro trecho depois do registro da seção 19 no protocolo; ver
# linhas_do_protocolo).
TRECHOS_DO_PROTOCOLO = {
    71: "Olho esquerdo × direito do mesmo indivíduo é excluído",
    290: "`idx_a` é a sonda (a que é rotacionada)",
    317: "natureza de sessão única do Thousand deve ser",
    356: "vira 150×112 e ocupa as linhas 19 a 130 do quadro",
    993: "32% no Thousand (estimativa grosseira",
    1664: "redução bilinear de cerca de 4,27 vezes sem filtro anti-",
}
TRECHO_PREPROCESSAMENTO = (164, "cerca de um quinto no Thousand")
ARQUIVO_PREPROCESSAMENTO = "docs/registros/revisao_ml/preprocessamento.md"
ARQUIVO_PROTOCOLO = "docs/protocolo.md"

FRASE_LADO_SEMPRE = ("Os impostores do protocolo misturam os dois lados (linha {l71}); o efeito sobre EER e FNMR "
                     "com impostores só do mesmo lado está no bloco e1_uso.")
FRASE_CONCENTRACAO_ENTRE = "o número de pares distintos cresce com o número de falsos aceites"
FRASE_DIM_REMISSAO = ("O efeito no template protegido está em e2_seguranca (graus de liberdade dos impostores do "
                      "BioHash).")
FRASE_QUADRO_SEMPRE = ("O índice de quadro não diz se as capturas dos dois olhos foram simultâneas; a partição dos "
                       "quadros foi fixada depois de uma prévia da CNN por distância.")
FRASE_FINAL_AMEACA = ("A escolha entre 'íris', 'olho inteiro' e 'região ocular' no título e nas conclusões é do "
                      "autor; este bloco só registra as opções.")
FRASE_ASSOC_LEMBRETE = ("As medidas de qualidade são do próprio open-iris e não existem para as imagens sem template; "
                        "para B, a associação fica dentro do mesmo pipeline.")
FRASES_FIXAS_LIBERADAS = (FRASE_FINAL_AMEACA,)   # textos fixos da especificação com "só", fora de grandeza


def linhas_do_protocolo(texto: str | None) -> dict[int, tuple[int, bool]]:
    """Definição 17: linha atual de cada trecho citado (``(linha, localizado)``); sem o trecho, a linha da
    especificação com ``localizado = False``.

    DESVIO DA ESPECIFICAÇÃO: o texto fixo cita "protocolo, linha 356" e outras linhas da versão do protocolo do
    commit 95369d7; no protocolo atual os mesmos trechos estão em outras linhas. O relatório cita a linha onde o
    trecho está no protocolo lido (registrado com SHA-256 na procedência).
    """
    linhas = texto.splitlines() if texto else []
    out = {}
    for n, trecho in TRECHOS_DO_PROTOCOLO.items():
        achadas = [i + 1 for i, linha in enumerate(linhas) if trecho in linha]
        out[n] = (achadas[0], True) if achadas else (n, False)
    return out


def _ref(linhas: Mapping[int, tuple[int, bool]], n: int) -> str:
    atual, achada = linhas[n]
    return str(atual) if achada else f"{n} da versão de 19/11/2026"


def paragrafo_ameaca(linhas_prot: Mapping[int, tuple[int, bool]], linha_prep: tuple[int, bool],
                     frases: Sequence[str]) -> str:
    """Definição 17 e regra 7 da leitura: o parágrafo de ameaça de construto, com os fatos fixos, as frases 1, 2,
    4 e 5 da leitura prevista, as opções de vocabulário e a frase final."""
    l_sessao, achada = linhas_prot[317]
    sessao = f"linhas {l_sessao - 1} a {l_sessao + 1}" if achada else "linhas 316 a 318 da versão de 19/11/2026"
    lp, achada_p = linha_prep
    prep = f"linhas {lp - 1} a {lp + 1}" if achada_p else "linhas 163 a 165"
    partes = [
        "**Ameaça de construto.** O sistema A recebe o olho inteiro reduzido para 150×112 pixels úteis, nas linhas "
        f"19 a 130 do quadro de 150×150 (protocolo, linha {_ref(linhas_prot, 356)}), por redução bilinear de cerca de "
        f"4,27 vezes sem filtro anti-aliasing (protocolo, linha {_ref(linhas_prot, 1664)}). A íris ocupa cerca de 32% "
        f"da largura do quadro pela \"estimativa grosseira\" do protocolo (linha {_ref(linhas_prot, 993)}) e cerca de "
        f"um quinto pela inspeção de duas imagens (`{ARQUIVO_PREPROCESSAMENTO}`, {prep}); isso dá algo entre 30 e 48 "
        "pixels de diâmetro, sem medição. O protocolo trata o Thousand como base de sessão única, a citar da "
        f"documentação da base ({sessao}); por isso, este desenho não separa informação do indivíduo de informação "
        "da sessão.",
        *frases,
        "Para o título e as conclusões, ficam registradas as opções de vocabulário \"olho inteiro\" e "
        "\"região ocular\", que são do autor.",
        FRASE_FINAL_AMEACA,
    ]
    return " ".join(p.strip() for p in partes if p and p.strip())


def _prefixo(sistema: str, params: Mapping[str, Any]) -> str:
    return f"{params['leitura']['prefixo_resnet50']} " if sistema == "resnet50" else ""


def frase_sonda_auc(sistema: str, auc: Mapping[str, Any], params: Mapping[str, Any]) -> str:
    """Leitura, regra 1: a sonda conforme o IC da AUC em relação a 0,5."""
    X = NOME_NO_TEXTO[sistema]
    pos = posicao_ic(auc, 0.5)
    txt_auc = com_ic(auc, fmt3)
    if pos == "acima":
        if sistema == "openiris":
            texto = (f"No sistema B, um par de olhos opostos do mesmo indivíduo tem escore maior que um impostor de "
                     f"lados opostos com probabilidade {txt_auc}; este desenho não identifica a origem dessa "
                     "semelhança no comparador de textura.")
        else:
            texto = (f"No sistema {X}, um par de olhos opostos do mesmo indivíduo tem escore maior que um impostor de "
                     f"lados opostos com probabilidade {txt_auc}. O escore de {X} carrega informação comum aos dois "
                     "olhos do mesmo indivíduo, de origem que este desenho não identifica (região ao redor do olho, "
                     "pele, óculos, iluminação ou condições da captura), e o desenho não separa a íris da região "
                     "periocular do mesmo olho (bloco e1_oclusao).")
    elif pos == "contem":
        texto = (f"Nesta amostra, o escore de {X} não distingue pares de olhos opostos do mesmo indivíduo de "
                 f"impostores de lados opostos (AUC {txt_auc})")
        if sistema == "openiris":
            texto += (", como se espera de um comparador de textura se as íris esquerda e direita forem "
                      "independentes (hipótese da literatura, a citar pelo autor)")
        texto += "."
    elif pos == "abaixo":
        inv = {"estimativa": 1.0 - float(auc["estimativa"])}
        texto = (f"No sistema {X}, um par de olhos opostos do mesmo indivíduo tem escore menor que um impostor de "
                 f"lados opostos com probabilidade 1 − AUC = {fmt3(inv['estimativa'])} "
                 f"[{fmt3(1.0 - float(auc['ic_sup']))}; {fmt3(1.0 - float(auc['ic_inf']))}]; este desenho não "
                 "identifica a origem dessa diferença.")
    else:
        texto = f"No sistema {X}, a AUC dos pares de olhos opostos contra os impostores de lados opostos é {txt_auc}."
    return _prefixo(sistema, params) + texto


def _texto_razao(linha: Mapping[str, Any] | None, n_boot: int) -> str:
    if linha is None or not _finito(linha.get("estimativa")):
        return "razão indefinida (nenhum impostor de lados opostos aceito)"
    if _finito(linha.get("ic_inf")) and _finito(linha.get("ic_sup")):
        return f"razão {com_ic(linha, fmt1)}"
    n_val = linha.get("n_replicas_validas")
    faltam = int(n_boot) - int(n_val) if _finito(n_val) else int(n_boot)
    return f"razão {fmt1(linha['estimativa'])}, sem IC: {faltam} réplicas sem denominador"


def frase_sonda_limiar(sistema: str, nome: str, aceitos: Mapping[str, Any], fmr: Mapping[str, Any],
                       dif: Mapping[str, Any], razao: Mapping[str, Any] | None, params: Mapping[str, Any]) -> str:
    """Leitura, regra 1 ("sempre a seguir"): uma frase por limiar de validação, na ordem EER, FMR de 1% e de 0,1%."""
    n_boot = int(params["bootstrap"]["n_boot"])
    return (f"{_prefixo(sistema, params)}No limiar {nome_limiar(nome)} fixado na validação, "
            f"{com_ic(aceitos, fmt_taxa, taxa=True)} desses pares seriam aceitos, contra "
            f"{com_ic(fmr, fmt_taxa, taxa=True)} dos impostores de lados opostos (diferença de "
            f"{_pp_com_ic(dif)}; {_texto_razao(razao, n_boot)}).")


def _pp_com_ic(linha: Mapping[str, Any]) -> str:
    """"Δ pontos percentuais [IC]"."""
    if _finito(linha.get("ic_inf")) and _finito(linha.get("ic_sup")):
        return f"{fmt_pp(linha['estimativa'])} pontos percentuais [{fmt_pp(linha['ic_inf'])}; {fmt_pp(linha['ic_sup'])}]"
    return f"{fmt_pp(linha.get('estimativa'))} pontos percentuais (sem IC)"


def frase_lado(sistema: str, nome: str, l: Mapping[str, Mapping[str, Any]], params: Mapping[str, Any]) -> str:
    """Leitura, regra 2: lado do olho conforme o IC de ``diferenca_fmr``; ``l`` traz as linhas de
    ``fracao_fa_mesmo_lado``, ``proporcao_mesmo_lado``, ``fmr_mesmo``, ``fmr_oposto`` e ``diferenca_fmr``."""
    S = NOME_NO_TEXTO[sistema]
    pos = posicao_ic(l["diferenca_fmr"], 0.0)
    f = (com_ic(l["fracao_fa_mesmo_lado"], fmt_taxa, taxa=True) if _finito(l["fracao_fa_mesmo_lado"].get("estimativa"))
         else "uma fração indefinida (sem falso aceite)")
    p = fmt_taxa(l["proporcao_mesmo_lado"]["estimativa"])
    fm = com_ic(l["fmr_mesmo"], fmt_taxa, taxa=True)
    fo = com_ic(l["fmr_oposto"], fmt_taxa, taxa=True)
    dif = _pp_com_ic(l["diferenca_fmr"])
    if pos is None:
        # DESVIO DA ESPECIFICAÇÃO: caso que a regra 2 não cobre (diferenca_fmr sem IC); texto neutro, só com os
        # números, sem a leitura do caso "contém 0".
        texto = (f"No limiar {nome_limiar(nome)} fixado na validação, a FMR de {S} é {fm} no mesmo lado e {fo} em lados "
                 f"opostos (diferença de {dif}); {f} dos falsos aceites vêm do mesmo lado, que é {p} dos impostores "
                 "comparados.")
    elif pos == "contem":
        texto = (f"No limiar {nome_limiar(nome)} fixado na validação, a FMR de {S} no mesmo lado ({fm}) não se "
                 f"distingue da FMR em lados opostos ({fo}) nesta amostra (diferença de {dif}); {f} dos falsos "
                 f"aceites vêm do mesmo lado, que é {p} dos impostores comparados.")
    else:
        texto = (f"No limiar {nome_limiar(nome)} fixado na validação, {f} dos falsos aceites de {S} vêm de impostores "
                 f"do mesmo lado, que são {p} dos impostores comparados; a FMR é {fm} no mesmo lado e {fo} em lados "
                 f"opostos (diferença de {dif}).")
        texto += (f" Nesta amostra, os falsos aceites de {S} dependem do lado do olho." if pos == "acima" else
                  f" Nesta amostra, os falsos aceites de {S} dependem do lado do olho, com FMR menor no mesmo lado.")
    return _prefixo(sistema, params) + texto


def frase_concentracao(sistema: str, alvo: float, media_: Mapping[str, Any], minimo: Mapping[str, Any],
                       maximo: Mapping[str, Any], params: Mapping[str, Any], nivel: str) -> str:
    """Leitura, regra 3: só números, no limiar recalibrado no teste para cada alvo de FMR."""
    S = NOME_NO_TEXTO[sistema]
    top = int(params["concentracao"]["top_n"])
    total = fmt_int(params["concentracao"]["pares_de_individuos_por_fold"])
    if not _finito(media_["fracao_top10"]):
        fr = "uma fração indefinida (sem falso aceite em algum fold)"
    else:
        fr = (f"{fmt_taxa(media_['fracao_top10'])} deles (de {fmt_taxa(minimo['fracao_top10'], media_['fracao_top10'])} "
              f"a {fmt_taxa(maximo['fracao_top10'], media_['fracao_top10'])})")
    return (f"{_prefixo(sistema, params)}No limiar recalibrado no teste para FMR de {fmt_alvo(alvo)}, os "
            f"{fmt_int(media_['n_fa'])} falsos aceites de {S} ({nivel}; de {fmt_int(minimo['n_fa'])} a "
            f"{fmt_int(maximo['n_fa'])}) vêm de {fmt_int(media_['n_pares_com_fa'])} (de "
            f"{fmt_int(minimo['n_pares_com_fa'])} a {fmt_int(maximo['n_pares_com_fa'])}) dos {total} pares de "
            f"indivíduos; os {top} pares com mais falsos aceites somam {fr}.")


def frase_dimensionalidade(sistema: str, media_: Mapping[str, Any], minimo: Mapping[str, Any],
                           maximo: Mapping[str, Any], params: Mapping[str, Any], nivel: str) -> str:
    """Leitura, regra 4: razão de participação e componentes para 90% e 99% da variância, com a remissão fixa."""
    S = NOME_NO_TEXTO[sistema]
    return (f"{_prefixo(sistema, params)}Nos {fmt_int(media_['n_imagens'])} embeddings de teste de cada fold, a razão "
            f"de participação de {S} é {fmt1(media_['razao_participacao'])} na {nivel} (de "
            f"{fmt1(minimo['razao_participacao'])} a {fmt1(maximo['razao_participacao'])}), de "
            f"{fmt_int(media_['dimensao_nominal'])} dimensões nominais; o número de componentes para 90% da variância "
            f"vai de {fmt_int(minimo['k90'])} a {fmt_int(maximo['k90'])} entre os folds, e para 99%, de "
            f"{fmt_int(minimo['k99'])} a {fmt_int(maximo['k99'])}. {FRASE_DIM_REMISSAO}")


def frase_quadro(sistema: str, c: Mapping[str, Any], r: Mapping[str, Any] | None, dif: Mapping[str, Any] | None,
                 params: Mapping[str, Any]) -> str:
    """Leitura, regra 5: semelhança entre olhos opostos por distância de quadro, conforme o IC do contraste c.

    O contraste relativo r só aparece quando o IC de ``diferenca_medias`` (definição 9) está inteiro acima de 0.
    """
    S = NOME_NO_TEXTO[sistema]
    pos = posicao_ic(c, 0.0)
    txt_c = com_ic(c, fmt3)
    if pos is None:
        # DESVIO DA ESPECIFICAÇÃO: caso que a regra 5 não cobre (c sem IC); texto neutro, só com o número.
        texto = f"No sistema {S}, o contraste de proximidade entre olhos opostos é {txt_c}."
    elif pos == "contem":
        texto = (f"No sistema {S}, a semelhança entre olhos opostos não varia entre quadros de índice próximo e "
                 f"distante nesta amostra ({txt_c}).")
    else:
        palavra = "maior" if pos == "acima" else "menor"
        texto = f"No sistema {S}, a semelhança entre olhos opostos é {palavra} entre quadros de índice próximo: {txt_c}"
        if posicao_ic(dif, 0.0) == "acima" and r is not None and _finito(r.get("ic_inf")):
            texto += (f", ou {fmt_fracao_pct1(r['estimativa'])} [{fmt_fracao_pct1(r['ic_inf'])}; "
                      f"{fmt_fracao_pct1(r['ic_sup'])}] do excesso sobre os impostores de lados opostos")
        texto += "."
    return _prefixo(sistema, params) + texto


def frase_associacao(var_x: str, var_y: str, linha: Mapping[str, Any], prefixo: str = "") -> str:
    """Leitura, regra 6: "ρ [IC], magnitude <rótulo>"; "positiva"/"negativa" só com o IC excluindo 0. ``prefixo``
    é o "Exploratório: " das correlações que envolvem a ResNet50."""
    pos = posicao_ic({"ic_inf": linha.get("ic_inf"), "ic_sup": linha.get("ic_sup")}, 0.0)
    rho = {"estimativa": linha["rho_spearman"], "ic_inf": linha.get("ic_inf"), "ic_sup": linha.get("ic_sup"),
           "n_replicas_validas": linha.get("n_replicas_validas"), "n_replicas": linha.get("n_replicas")}
    base = (f"{prefixo}Entre {ROTULO_VARIAVEL[var_x]} e {ROTULO_VARIAVEL[var_y]}, nos genuínos em comum: ρ {com_ic(rho, fmt3)}, "
            f"magnitude {linha['magnitude']}")
    if pos == "acima":
        return base + ", associação de postos positiva."
    if pos == "abaixo":
        return base + ", associação de postos negativa."
    if pos is None:
        # DESVIO DA ESPECIFICAÇÃO: caso que a regra 6 não cobre (ρ sem IC); só o número e o rótulo de magnitude.
        return base + "."
    return base + "; sem associação de postos distinguível de zero nesta amostra."


def conferir_vocabulario(texto: str, params: Mapping[str, Any], liberadas: Sequence[str] = FRASES_FIXAS_LIBERADAS) -> None:
    """Leitura prevista: recusa o relatório (``ErroComplementar``) se aparecer palavra, frase ou qualificador
    proibido. Os textos fixos da própria especificação que contêm "só" fora de grandeza são liberados."""
    for frase in liberadas:
        texto = texto.replace(frase, " ")
    texto = re.sub(r"`[^`]*`", " ", texto)   # caminhos e nomes de arquivo citados
    proibidas = list(params["leitura"]["palavras_proibidas"]) + list(params["leitura"]["qualificadores_proibidos"])
    achadas = [p for p in proibidas if re.search(rf"(?<!\w){re.escape(p)}(?!\w)", texto, flags=re.IGNORECASE)]
    if achadas:
        raise comum.ErroComplementar(f"relatório com vocabulário proibido pela leitura prevista: {achadas}")


# ============================================================================
# Execução: entradas, controles e cálculos de um fold
# ============================================================================

@dataclass
class Contexto:
    """Entradas comuns aos folds."""

    params: dict
    codes: Any
    codes_sha256: str
    conteudo: dict[str, str]
    casador: Any
    publicados: dict
    sementes: list[int]


@dataclass
class ResultadoFold:
    """Tudo o que um fold produz (nada é gravado antes de os controles dos folds passarem)."""

    fold: int
    sonda: list[dict] = field(default_factory=list)
    lado: list[dict] = field(default_factory=list)
    concentracao: list[dict] = field(default_factory=list)
    quadro: list[dict] = field(default_factory=list)
    dim: list[dict] = field(default_factory=list)
    espectro: list[dict] = field(default_factory=list)
    assoc: list[dict] = field(default_factory=list)
    gen_quadro: list[dict] = field(default_factory=list)
    limiares: dict[str, list[Limiar]] = field(default_factory=dict)
    histogramas: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    espectros: dict[str, np.ndarray] = field(default_factory=dict)
    artefato_lr: dict[str, Any] = field(default_factory=dict)
    artefato_lr_existente: bool = False
    validacao_b: tuple[np.ndarray, dict, bool] | None = None
    contagens: dict[str, Any] = field(default_factory=dict)
    n_controle_b: int = 0


def caminho_publicado(cfg, fonte: str) -> Path:
    """Arquivo já publicado: ``results/full/<resto>`` vira ``<cfg.paths.results>/<resto>`` (no perfil completo,
    o mesmo arquivo); outro caminho é relativo à raiz do projeto."""
    partes = Path(fonte).parts
    if len(partes) > 2 and partes[0] == "results":
        return Path(cfg.paths.results).joinpath(*partes[2:])
    return Path(cfg.project_root) / fonte


def _relativo(cfg, p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(Path(cfg.project_root).resolve()))
    except ValueError:
        return str(p)


def _dir_sistema(cfg, fold: int, variante: str | None) -> Path:
    if variante is None:
        return layout.e1_primary_dir(cfg, fold)
    return Path(cfg.paths.artifacts) / "e1_variantes" / variante / layout.rep_tag(fold)


def ler_publicados(ex: comum.Execucao, params: Mapping[str, Any]) -> dict:
    """Controles 4, 5 e 7: valores já publicados, lidos no momento da execução (e registrados como entradas)."""
    cfg = ex.cfg
    fontes = params["regressao"]["fontes"]
    metricas, variantes = {}, {}
    for r in comum.linhas_csv(ex.entrada(caminho_publicado(cfg, fontes["metricas"]))):
        if r["dataset"] == "thousand":
            metricas[(int(r["fold"]), r["system"], r["nan_policy"], r["metric"])] = comum.numero(r["value"])
    for r in comum.linhas_csv(ex.entrada(caminho_publicado(cfg, fontes["variantes"]))):
        if r["dataset"] == "thousand":
            variantes[(int(r["fold"]), r["variant"], r["nan_policy"], r["metric"])] = comum.numero(r["value"])
    arquivo_momentos = str(fontes["momentos"]).split(":", 1)[0]
    resumo = ex.json_entrada(caminho_publicado(cfg, arquivo_momentos))
    momentos = {int(k): v["thousand"]["score_distribution"] for k, v in resumo["per_fold"].items()
                if "thousand" in v and "score_distribution" in v["thousand"]}
    replicas = comum.linhas_csv(ex.entrada(caminho_publicado(cfg, params["regressao"]["replicas_e1"]["arquivo"])))
    return {"metricas": metricas, "variantes": variantes, "momentos": momentos, "replicas": replicas,
            "fontes": {"metricas": fontes["metricas"], "variantes": fontes["variantes"], "momentos": fontes["momentos"],
                       "replicas": params["regressao"]["replicas_e1"]["arquivo"]}}


def _conferir_parametros(params: Mapping[str, Any], cfg) -> None:
    """O bootstrap do bloco é o do E1: ``e1.bootstrap_seed``, ``e1.n_boot`` e ``e1.ci_level`` da configuração."""
    e1 = cfg.get("e1") or {}
    boot = params["bootstrap"]
    for nome, bloco, e1v in (("semente", boot["semente"], e1.get("bootstrap_seed")),
                             ("n_boot", boot["n_boot"], e1.get("n_boot")),
                             ("ci_level", boot["ci_level"], e1.get("ci_level"))):
        if e1v is not None and float(bloco) != float(e1v):
            raise comum.ErroComplementar(f"parâmetro de bootstrap {nome} = {bloco} difere do E1 ({e1v})")
    if len(params["sementes_novas"] or []) != 0:
        raise comum.ErroComplementar("o bloco não sorteia nada: sementes_novas tem de ficar vazia")


def _linha(base: Mapping[str, Any], **campos) -> dict:
    out = dict(base)
    out.update(campos)
    return out


def processar_fold(ex: comum.Execucao, ctx: Contexto, k: int) -> ResultadoFold:
    """Um fold: entradas, controles de regressão 1 a 7 e as grandezas das definições 2 a 14 (nada é gravado)."""
    cfg, params = ex.cfg, ctx.params
    reg = params["regressao"]
    rot = comum.rotulo_fold(k)
    S = int(params["bootstrap"]["n_individuos_por_fold"])
    P = S * (S - 1) // 2
    n_img = int(reg["imagens_por_olho_por_individuo"])
    n_boot = int(params["bootstrap"]["n_boot"])
    ci = float(params["bootstrap"]["ci_level"])
    tol_taxas = float(reg["tolerancia_taxas"])
    tol_mom = float(reg["tolerancia_momentos"])
    tol_pesos = float(reg["tolerancia_pesos"])
    hp = params["hamming"]
    seed_k = int(ctx.sementes[k])
    res = ResultadoFold(fold=k)
    t0 = time.perf_counter()

    def verdade(nome: str, cond: Any, fonte: str = "") -> None:
        ex.controle(nome, bool(cond), True, fonte=fonte)

    nome_t = params["conjuntos"]["teste"].format(k=k)
    nome_v = params["conjuntos"]["validacao"].format(k=k)
    pares = ex.pares(nome_t)
    pares_v = ex.pares(nome_v)
    split = ex.json_entrada(layout.split_path(cfg, k))
    arq_pares = layout.pairs_path(cfg, nome_t)
    sha_pares = comum.sha256_arquivo(arq_pares)
    fonte_pares = _relativo(cfg, arq_pares)
    label = np.asarray(pares.label)
    gen = label == 1
    imp = label == 0

    # ---------------------------------------------------------------- controle 1: indivíduos, imagens e pares
    subjects = np.asarray(pares.subjects).astype(str)
    verdade(f"C1 {rot}: indivíduos dos pares de teste = test_subjects da partição",
            sorted(subjects.tolist()) == sorted(str(s) for s in split["test_subjects"]), _relativo(cfg, layout.split_path(cfg, k)))
    verdade(f"C1 {rot}: {S} indivíduos de teste em ordem crescente de texto",
            subjects.size == S and bool(np.all(subjects[1:] > subjects[:-1])), fonte_pares)
    imagens = imagens_do_fold(pares.image_ids, subjects)
    verdade(f"C1 {rot}: subj_a e subj_b = índice do indivíduo de cada imagem",
            np.array_equal(pares.subj_a, imagens["indice"][pares.idx_a])
            and np.array_equal(pares.subj_b, imagens["indice"][pares.idx_b]), fonte_pares)
    verdade(f"C1 {rot}: {n_img} imagens L e {n_img} R por indivíduo, quadros 0 a {n_img - 1} em cada olho",
            conferir_imagens_por_olho(imagens["indice"], imagens["olho"], imagens["quadro"], S, n_img), fonte_pares)
    n_gen = int(gen.sum())
    verdade(f"C1 {rot}: genuínos primeiro no conjunto de teste", bool(np.all(gen[:n_gen])), fonte_pares)
    ex.controle(f"C1 {rot}: genuínos de teste", n_gen, int(reg["contagens_teste_genuinos"][k]), fonte="protocolo, seção 4.1")
    ex.controle(f"C1 {rot}: impostores de teste", int(imp.sum()), int(reg["contagens_teste_impostores"]),
                fonte="protocolo, seção 4.1")
    ex.controle(f"C1 {rot}: genuínos de validação", int(pares_v.n_genuine), int(reg["contagens_validacao_genuinos"][k]),
                fonte="protocolo, seção 4.1")
    ex.controle(f"C1 {rot}: impostores de validação", int(pares_v.n_impostor),
                int(reg["contagens_validacao_impostores"]), fonte="protocolo, seção 4.1")
    mesmo = lado_dos_impostores(pares.idx_a, pares.idx_b, label, imagens["olho"])
    ex.controle(f"C1 {rot}: impostores do mesmo lado (A)", int(mesmo.sum()), int(reg["impostores_por_lado_cnn"]),
                fonte="definição 3")
    ex.controle(f"C1 {rot}: impostores de lados opostos (A)", int((~mesmo).sum()), int(reg["impostores_por_lado_cnn"]),
                fonte="definição 3")

    # ---------------------------------------------------------------- A e ResNet50: controles 1 e 2
    E, ids_e, teste, mm, sha_emb = {}, {}, {}, {}, {}
    arq_escores, arq_mm = {}, {}
    sha_val_conteudo = layout.pairset_content_sha256(pares_v)
    for s in SISTEMAS_EMBEDDING:
        var = params["sistemas"][s]["variante"]
        base = _dir_sistema(cfg, k, var)
        ids, emb, meta_e = ex.embeddings(k, "thousand", variante=var)
        arq_emb = base / "embeddings_thousand.npz"
        arq_mm[s] = base / "model_meta.json"
        m = ex.json_entrada(arq_mm[s])
        sc, meta_s = ex.escores(k, s, nome_t, variante=var)
        arq_escores[s] = (layout.scores_path(cfg, k, s, nome_t) if var is None
                          else base / f"scores_{s}_{nome_t}.npz")
        sha_emb[s] = comum.sha256_arquivo(arq_emb)
        fonte_mm = _relativo(cfg, arq_mm[s])
        ex.controle(f"C1 {rot} {s}: model_sha256 dos embeddings = model_meta.json", str(meta_e.get("model_sha256")),
                    str(m.get("model_sha256")), fonte=fonte_mm)
        ex.controle(f"C1 {rot} {s}: model_sha256 dos escores de teste = model_meta.json", str(meta_s.get("model_sha256")),
                    str(m.get("model_sha256")), fonte=fonte_mm)
        ex.controle(f"C1 {rot} {s}: embeddings_sha256 dos escores = SHA-256 dos embeddings",
                    str(meta_s.get("embeddings_sha256")), sha_emb[s], fonte=_relativo(cfg, arq_emb))
        ex.controle(f"C1 {rot} {s}: embeddings normalizados", str(meta_e.get("normalized")), "l2", fonte=_relativo(cfg, arq_emb))
        ex.controle(f"C1 {rot} {s}: decision_rule", str(m.get("decision_rule")), "accept if score >= threshold",
                    fonte=fonte_mm)
        ex.controle(f"C1 {rot} {s}: nan_policy de model_meta.json", str(m.get("nan_policy")),
                    str(reg["integridade"]["politica_model_meta"]), fonte=fonte_mm)
        verdade(f"C1 {rot} {s}: escores de teste sem NaN", not np.isnan(sc).any(), _relativo(cfg, arq_escores[s]))
        ex.controle(f"C1 {rot} {s}: val_pairs_content_sha256 = pairset_content_sha256({nome_v})",
                    str((m.get("data") or {}).get("val_pairs_content_sha256")), sha_val_conteudo, fonte=fonte_mm)
        ex.controle(f"C1 {rot} {s}: pairs_sha256 dos escores de teste", str(meta_s.get("pairs_sha256")), sha_pares,
                    fonte=fonte_pares)
        verdade(f"C1 {rot} {s}: nenhuma imagem de teste ou de validação falta nos embeddings",
                np.all(pares.align(ids) >= 0) and np.all(pares_v.align(ids) >= 0), _relativo(cfg, arq_emb))
        recalc = escores_cosseno(emb, ids, pares)
        verdade(f"C2 {rot} {s}: cosine_pair_scores(E32) idêntico bit a bit aos escores de teste gravados",
                iguais_bit_a_bit(recalc, sc), _relativo(cfg, arq_escores[s]))
        del recalc
        E[s], ids_e[s], teste[s], mm[s] = emb, ids, sc.astype(np.float32), m

    # ---------------------------------------------------------------- B: controles 1 e 3
    codes = ctx.codes
    sb, meta_b = ex.escores(k, "openiris", nome_t)
    sb = sb.astype(np.float32)
    teste["openiris"] = sb
    arq_escores["openiris"] = layout.scores_path(cfg, k, "openiris", nome_t)
    fonte_b = _relativo(cfg, arq_escores["openiris"])
    ex.controle(f"C1 {rot} openiris: codes_sha256 dos escores = SHA-256 de codes.npz", str(meta_b.get("codes_sha256")),
                ctx.codes_sha256, fonte=fonte_b)
    verdade(f"C1 {rot} openiris: matcher dos escores = MatcherParams(matcher_settings(cfg))",
            meta_b.get("matcher") == ctx.casador.to_dict(), fonte_b)
    ex.controle(f"C1 {rot} openiris: probe", str(meta_b.get("probe")), "idx_a", fonte=fonte_b)
    ex.controle(f"C1 {rot} openiris: gallery", str(meta_b.get("gallery")), "idx_b", fonte=fonte_b)
    ex.controle(f"C1 {rot} openiris: pairs_sha256 dos escores de teste", str(meta_b.get("pairs_sha256")), sha_pares,
                fonte=fonte_pares)
    rows_t = pares.align(codes.image_ids)
    verdade(f"C1 {rot} openiris: nenhuma imagem de teste ou de validação falta em codes.npz",
            np.all(rows_t >= 0) and np.all(pares_v.align(codes.image_ids) >= 0), "codes.npz")
    passo = int(reg["passo_impostores_openiris"])
    n_ctl = int(reg["impostores_controle_openiris_por_fold"])
    pos_imp = n_gen + passo * np.arange(n_ctl, dtype=np.int64)
    verdade(f"C3 {rot}: posições de controle n_genuínos + {passo}·i são impostores",
            pos_imp.size == 0 or (pos_imp[-1] < label.size and bool(np.all(imp[pos_imp]))), fonte_pares)
    pos = np.concatenate([np.flatnonzero(gen), pos_imp])
    rec_b = escores_hamming_linhas(codes, rows_t[pares.idx_a[pos]], rows_t[pares.idx_b[pos]], ctx.casador,
                                   hp["chunk"], hp["threads"], hp["block"])
    verdade(f"C3 {rot}: casador de B ({pos.size} pares) idêntico bit a bit aos escores gravados, com NaN nas mesmas "
            "posições", iguais_bit_a_bit(rec_b, sb[pos]), fonte_b)
    res.n_controle_b = int(pos.size)
    del rec_b

    # ---------------------------------------------------------------- definição 2 e escores dos olhos opostos
    conteudo = np.array([ctx.conteudo.get(str(i), "") for i in pares.image_ids])
    verdade(f"C1 {rot}: content_sha256 de todas as imagens de teste no manifesto", bool(np.all(conteudo != "")),
            "data/manifests/thousand.csv")
    lr, n_excl = pares_olhos_opostos(pares.image_ids, subjects, imagens, conteudo, f"olhos_opostos_fold{k}")
    por_ind = int(params["olhos_opostos"]["pares_por_individuo_completo"])
    ex.controle(f"C1 {rot}: pares de olhos opostos antes da exclusão de idênticos", lr.n_pairs + n_excl, S * por_ind,
                fonte="definição 2")
    s_lr: dict[str, np.ndarray] = {}
    for s in SISTEMAS_EMBEDDING:
        s_lr[s] = escores_cosseno(E[s], ids_e[s], lr)
        verdade(f"C1 {rot} {s}: escores dos pares de olhos opostos sem NaN", not np.isnan(s_lr[s]).any(), "definição 6")
    s_lr["openiris"] = escores_hamming(codes, lr, ctx.casador, hp["chunk"], hp["threads"], hp["block"])

    # ---------------------------------------------------------------- escores e limiares de validação de B
    # DESVIO DA ESPECIFICAÇÃO: a definição 5 pede score_pairs(..., threads=4) também nos pares de validação; a
    # seção 5.1, regra 1, do plano manda importar validacao_b (C03), que chama compute_scores com a configuração
    # registrada do casador (score_threads nulo, até 8 threads). O escore de cada par não depende de threads
    # (controles 3 e 8).
    s_val, meta_val = validacao_b.calcular_escores(cfg, nome_v, progress=False)
    ex.controle(f"C1 {rot} openiris: codes_sha256 da validação = do teste", str(meta_val.get("codes_sha256")),
                ctx.codes_sha256, fonte="validacao_b.calcular_escores")
    verdade(f"C1 {rot} openiris: matcher da validação = do teste", meta_val.get("matcher") == meta_b.get("matcher"),
            "validacao_b.calcular_escores")
    nome_art_val = params["artefatos"]["escores_validacao_openiris"].format(k=k)
    meta_art = validacao_b.meta_do_artefato(meta_val, k, ex.rotulo)
    conf = validacao_b.comparar_com_artefato(ex.dir_artefatos / nome_art_val, s_val, meta_art)
    if conf is not None:
        for chave_c, ok in conf.items():
            verdade(f"Artefato {rot}: {nome_art_val} já gravado, {chave_c}", ok, nome_art_val)
    res.validacao_b = (s_val, meta_art, conf is None)
    gv, iv = biometric.split_scores(s_val, pares_v.label)

    # ---------------------------------------------------------------- definição 7: limiares
    alvos_val = [float(a) for a in params["limiares"]["validacao_openiris"]["alvos_fmr"]]
    alvos_rec = [float(a) for a in params["limiares"]["recalibrados_no_teste"]["alvos_fmr"]]
    inclui_eer = bool(params["limiares"]["recalibrados_no_teste"]["inclui_eer"])
    chaves_val = validacao_b.chaves(alvos_val)
    arq_art_val = _relativo(cfg, ex.dir_artefatos / nome_art_val)
    lim: dict[str, list[Limiar]] = {}
    for s in SISTEMAS_EMBEDDING:
        lim[s] = limiares_gravados(s, mm[s], _relativo(cfg, arq_mm[s]), chaves_val, pares_v.n_genuine, pares_v.n_impostor)
    lim["openiris"] = limiares_validacao_b(gv, iv, alvos_val, arq_art_val)
    for s in SISTEMAS:
        pol = params["sistemas"][s]["politica_nan"]
        g_t, i_t = biometric.split_scores(teste[s], label)
        lim[s] = lim[s] + limiares_recalibrados(s, g_t, i_t, pol, alvos_rec, inclui_eer,
                                                _relativo(cfg, arq_escores[s]))
    res.limiares = lim
    log.info("%s: entradas e controles 1 a 3 em %.0f s", rot, time.perf_counter() - t0)

    # ---------------------------------------------------------------- controle 4: taxas publicadas
    pub = ctx.publicados
    casos_c4 = [("cnn", "reject", "eer", "metricas"), ("cnn", "reject", "auc", "metricas"),
                ("openiris", "reject", "eer", "metricas"), ("openiris", "omit", "eer", "metricas"),
                ("openiris", "omit", "auc", "metricas"), ("resnet50", "reject", "eer", "variantes"),
                ("resnet50", "reject", "auc", "variantes")]
    for s, pol, met, fonte in casos_c4:
        g_t, i_t = biometric.split_scores(teste[s], label)
        obtido = biometric.eer(g_t, i_t, pol) if met == "eer" else biometric.auc(g_t, i_t, pol)
        esperado = (pub["metricas"].get((k, s, pol, met)) if fonte == "metricas"
                    else pub["variantes"].get((k, s, pol, met)))
        ex.controle(f"C4 {rot}: {met} {s} {pol}", float(obtido), esperado, tolerancia=tol_taxas,
                    fonte=pub["fontes"][fonte])

    # ---------------------------------------------------------------- índices de unidade e controle 5
    sa_imp = np.asarray(pares.subj_a)[imp].astype(np.int64)
    sb_imp = np.asarray(pares.subj_b)[imp].astype(np.int64)
    p_imp = indice_par(np.minimum(sa_imp, sb_imp), np.maximum(sa_imp, sb_imp), S)
    subj_gen = np.asarray(pares.subj_a)[gen].astype(np.int64)
    um_S, um_P = np.ones((1, S)), np.ones((1, P))
    genuine_n_b = None
    for s in ("cnn", "openiris"):
        pg = ponderar(somas(subj_gen, teste[s][gen], S), um_S)
        pi = ponderar(somas(p_imp, teste[s][imp], P), um_P)
        mg, dg, mi, di = media(pg)[0], desvio(pg)[0], media(pi)[0], desvio(pi)[0]
        dprime = (mg - mi) / math.sqrt((dg ** 2 + di ** 2) / 2.0)
        esperado = pub["momentos"].get(k, {}).get(s, {})
        fonte = pub["fontes"]["momentos"]
        ex.controle(f"C5 {rot} {s}: genuine_n", int(pg.N[0]), esperado.get("genuine_n"), fonte=fonte)
        ex.controle(f"C5 {rot} {s}: impostor_n", int(pi.N[0]), esperado.get("impostor_n"), fonte=fonte)
        for campo, v in (("genuine_mean", mg), ("genuine_std", dg), ("impostor_mean", mi), ("impostor_std", di),
                         ("dprime", dprime)):
            ex.controle(f"C5 {rot} {s}: {campo}", float(v), esperado.get(campo), tolerancia=tol_mom, fonte=fonte)
        if s == "openiris":
            genuine_n_b = int(pg.N[0])

    # ---------------------------------------------------------------- multiplicidades e controle 7
    M = bootstrap.draw_multiplicities(S, n_boot, seed_k)
    reps_e1 = [int(b) for b in reg["replicas_e1"]["replicas"]]
    r7 = bootstrap.paired_bootstrap(teste["cnn"], sb, label, pares.subj_a, pares.subj_b, metrics=("eer",),
                                    multiplicities=M[: len(reps_e1)], seed=seed_k, nan_policy="reject", n_subjects=S)
    coluna = str(reg["replicas_e1"]["coluna"]).format(k=k)
    for b in reps_e1:
        esperado = comum.numero(pub["replicas"][b][coluna]) if b < len(pub["replicas"]) and coluna in pub["replicas"][b] else None
        ex.controle(f"C7 {rot}: réplica {b} de A − B (EER) com as multiplicidades M_k", float(r7.diff["eer"].samples[b]),
                    esperado, tolerancia=float(reg["replicas_e1"]["tolerancia"]), fonte=pub["fontes"]["replicas"])
    del r7
    log.info("%s: controles 4, 5 e 7 em %.0f s", rot, time.perf_counter() - t0)

    # ---------------------------------------------------------------- definições 8 a 12
    Mf = M.astype(np.float64)
    Wp = pesos_de_pares(Mf)
    subj_lr = np.asarray(lr.subj_a).astype(np.int64)
    fin_b_lr = np.isfinite(s_lr["openiris"])
    fin_b_imp = np.isfinite(sb[imp])
    oposto = ~mesmo
    d_lr = distancia_de_quadro(imagens["quadro"][lr.idx_a], imagens["quadro"][lr.idx_b])
    proximos = [int(d) for d in params["quadros"]["proximos"]]
    distantes = [int(d) for d in params["quadros"]["distantes"]]
    n_pares_nominal = int(params["concentracao"]["pares_de_individuos_por_fold"])
    top_n = int(params["concentracao"]["top_n"])
    cobertura = float(params["concentracao"]["cobertura"])
    com_ic_lado = set(params["impostores_por_lado"]["grandezas_com_ic"])
    pops_comuns = set(params["olhos_opostos"]["populacoes"][COMUNS])
    res.contagens = {"n_pares_lr": int(lr.n_pairs), "n_lr_excluidos_conteudo_identico": n_excl,
                     "n_imp_opostos": int(oposto.sum()), "n_imp_mesmo_lado": int(mesmo.sum()),
                     "n_lr_sem_escore_openiris": int((~fin_b_lr).sum()), "n_genuinos_em_comum": None}
    res.histogramas = {}
    dif_medias_todos: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s in SISTEMAS:
        sist = params["sistemas"][s]
        pol = str(sist["politica_nan"])
        base_s = {"fold": k, "fold_rotulo": rot, "sistema": s, "exploratorio": bool(sist["exploratorio"]),
                  "politica_nan": pol}
        x_imp = teste[s][imp].astype(np.float64)
        x_lr = s_lr[s].astype(np.float64)
        # Definição 6: pares excluídos por falta de escore, por grupo (DESVIO DA ESPECIFICAÇÃO: o arquivo não é
        # fixado; vão para resumo.json, em contagens_por_fold).
        res.contagens[f"sem_escore_{s}"] = {
            "olhos_opostos": int(np.isnan(x_lr).sum()), "impostores_mesmo_lado": int(np.isnan(x_imp[mesmo]).sum()),
            "impostores_lados_opostos": int(np.isnan(x_imp[oposto]).sum()),
            "genuinos": int(np.isnan(teste[s][gen]).sum())}
        L = lim[s]
        tv = [l.valor for l in L]
        pops = [TODOS] + ([COMUNS] if s in pops_comuns else [])
        somas_todos = {}
        for pop in pops:
            m_lr = np.ones(x_lr.size, dtype=bool) if pop == TODOS else fin_b_lr
            m_io = oposto if pop == TODOS else (oposto & fin_b_imp)
            S_lr = somas(subj_lr[m_lr], x_lr[m_lr], S, tv)
            S_io = somas(p_imp[m_io], x_imp[m_io], P, tv)
            pl, rl = ponderar(S_lr, um_S), ponderar(S_lr, Mf)
            pio, rio = ponderar(S_io, um_P), ponderar(S_io, Wp)
            # DESVIO DA ESPECIFICAÇÃO: a definição 9 não diz o que é "sem escore" para A na população comuns; aqui
            # são os pares que ficam fora da população (os sem escore de B), e n_pares_lr é o total do fold.
            fixas = {"n_pares_lr": float(lr.n_pairs), "n_pares_lr_sem_escore": float(lr.n_pairs - pl.N[0]),
                     "n_lr_excluidos_conteudo_identico": float(n_excl), "n_imp_opostos": float(oposto.sum()),
                     "n_imp_opostos_sem_escore": float(oposto.sum() - pio.N[0])}
            b0 = _linha(base_s, populacao=pop, **fixas)
            ponto, reps = estatisticas_sonda(pl, pio), estatisticas_sonda(rl, rio)
            for g_nome in ("media_lr", "dp_lr", "media_imp_opostos", "dp_imp_opostos", "diferenca_medias", "dprime"):
                res.sonda.append(_linha(b0, grandeza=g_nome, limiar_origem=NENHUM, limiar_nome=None, limiar_valor=None,
                                        _v=valor(ponto[g_nome], reps[g_nome])))
            # AUC: bootstrap_metrics com as multiplicidades do E1 (label 1 = olhos opostos, 0 = lados opostos).
            sc_auc = np.concatenate([x_lr[m_lr], x_imp[m_io]])
            lab_auc = np.concatenate([np.ones(int(m_lr.sum()), dtype=np.int8), np.zeros(int(m_io.sum()), dtype=np.int8)])
            sa_auc = np.concatenate([subj_lr[m_lr], sa_imp[m_io]])
            sb_auc = np.concatenate([subj_lr[m_lr], sb_imp[m_io]])
            br = bootstrap.bootstrap_metrics(sc_auc, lab_auc, sa_auc, sb_auc, metrics=("auc",), multiplicities=M,
                                             seed=seed_k, nan_policy=pol, n_subjects=S, ci_level=ci)
            auc_ponto = biometric.auc(x_lr[m_lr], x_imp[m_io], pol)
            res.sonda.append(_linha(b0, grandeza="auc", limiar_origem=NENHUM, limiar_nome=None, limiar_valor=None,
                                    _v=Valor(float(auc_ponto), np.asarray(br["auc"].samples, dtype=np.float64))))
            for j, l in enumerate(L):
                pt, rp = estatisticas_sonda_limiar(pl, pio, j), estatisticas_sonda_limiar(rl, rio, j)
                bl = _linha(b0, limiar_origem=l.origem, limiar_nome=l.nome, limiar_valor=l.valor)
                for g_nome in ("aceitos_lr", "fmr_imp_opostos", "diferenca_aceitos", "razao_aceitos"):
                    res.sonda.append(_linha(bl, grandeza=g_nome, _v=valor(pt[g_nome], rp[g_nome] if l.com_ic else None)))
                for g_nome, v in suporte_sonda(S_lr, S_io, j).items():
                    res.sonda.append(_linha(bl, grandeza=g_nome, _v=Valor(v)))
            if pop == TODOS:
                somas_todos = {"lr": S_lr, "io": S_io, "pl": pl, "rl": rl, "pio": pio, "rio": rio, "br": br}
                dif_medias_todos[s] = (ponto["diferenca_medias"], reps["diferenca_medias"])
            del sc_auc, lab_auc, sa_auc, sb_auc

        # Controle 6: réplicas 0, 1 e 2 contra o cálculo ponderado direto par a par.
        j_eer = next(j for j, l in enumerate(L) if l.com_ic and l.nome == "eer")
        t_eer = L[j_eer].valor
        rl, rio, br = somas_todos["rl"], somas_todos["rio"], somas_todos["br"]
        x_io = x_imp[oposto]
        sa_io, sb_io = sa_imp[oposto], sb_imp[oposto]
        for b in [int(r) for r in reg["replicas_conferidas_pesos"]]:
            w_lr = Mf[b, subj_lr]
            w_io = Mf[b, sa_io] * Mf[b, sb_io]
            for grupo, x, w, p_ in (("olhos opostos", x_lr, w_lr, rl), ("impostores de lados opostos", x_io, w_io, rio)):
                fin = np.isfinite(x)
                xf, wf = x[fin], w[fin]
                tot = float(wf.sum())
                mu = float(np.sum(wf * xf) / tot)
                sd = math.sqrt(float(np.sum(wf * (xf - mu) ** 2)) / (tot - 1.0))
                fr = float(np.sum(wf * (xf >= t_eer)) / tot)
                fonte6 = "cálculo direto ponderado"
                ex.controle(f"C6 {rot} {s} réplica {b}: média, {grupo}", float(media(p_)[b]), mu, tol_pesos, fonte6)
                ex.controle(f"C6 {rot} {s} réplica {b}: desvio padrão, {grupo}", float(desvio(p_)[b]), sd, tol_pesos, fonte6)
                ex.controle(f"C6 {rot} {s} réplica {b}: fração aceita no limiar de EER de validação, {grupo}",
                            float(fracao(p_, j_eer)[b]), fr, tol_pesos, fonte6)
            auc_direto = biometric.auc(x_lr, x_io, pol, genuine_weights=w_lr, impostor_weights=w_io)
            ex.controle(f"C6 {rot} {s} réplica {b}: AUC de bootstrap_metrics", float(br["auc"].samples[b]),
                        float(auc_direto), tol_pesos, "cálculo direto ponderado")

        # Definição 10: impostores por lado (população todos).
        S_m = somas(p_imp[mesmo], x_imp[mesmo], P, tv)
        S_o = somas_todos["io"]
        pm, rm = ponderar(S_m, um_P), ponderar(S_m, Wp)
        po, ro = somas_todos["pio"], somas_todos["rio"]
        bl0 = _linha(base_s, limiar_origem=NENHUM, limiar_nome=None, limiar_valor=None)
        res.lado.append(_linha(bl0, grandeza="n_mesmo", _v=Valor(float(pm.N[0]))))
        res.lado.append(_linha(bl0, grandeza="n_oposto", _v=Valor(float(po.N[0]))))
        pt, rp = estatisticas_por_lado(pm, po), estatisticas_por_lado(rm, ro)
        # DESVIO DA ESPECIFICAÇÃO: a definição 10 só dá IC às médias nas linhas sem limiar; grandezas_com_ic, na
        # seção do bloco em configs/complementar.yaml, inclui também proporcao_mesmo_lado.
        for g_nome in ("proporcao_mesmo_lado", "media_mesmo", "media_oposto"):
            res.lado.append(_linha(bl0, grandeza=g_nome, _v=valor(pt[g_nome], rp[g_nome] if g_nome in com_ic_lado else None)))
        for j, l in enumerate(L):
            bl = _linha(base_s, limiar_origem=l.origem, limiar_nome=l.nome, limiar_valor=l.valor)
            res.lado.append(_linha(bl, grandeza="fa_mesmo", _v=Valor(float(S_m.aceitos[j].sum()))))
            res.lado.append(_linha(bl, grandeza="fa_oposto", _v=Valor(float(S_o.aceitos[j].sum()))))
            pt, rp = estatisticas_por_lado_limiar(pm, po, j), estatisticas_por_lado_limiar(rm, ro, j)
            for g_nome in ("fmr_mesmo", "fmr_oposto", "fmr_todos", "diferenca_fmr", "razao_fmr", "fracao_fa_mesmo_lado"):
                tem_ic = l.com_ic and g_nome in com_ic_lado
                res.lado.append(_linha(bl, grandeza=g_nome, _v=valor(pt[g_nome], rp[g_nome] if tem_ic else None)))
            # Definição 11: concentração dos falsos aceites.
            conc = concentracao(S_m.aceitos[j], S_o.aceitos[j], S_m.n + S_o.n, n_pares_nominal, top_n, cobertura)
            res.concentracao.append({"fold": k, "fold_rotulo": rot, "sistema": s, "limiar_origem": l.origem,
                                     "limiar_nome": l.nome, "limiar_valor": l.valor, **conc})

        # Definição 12: olhos opostos por distância de quadro.
        bq = {"fold": k, "fold_rotulo": rot, "sistema": s}
        for d in range(n_img):
            md = d_lr == d
            S_d = somas(subj_lr[md], x_lr[md], S)
            pd_, rd_ = ponderar(S_d, um_S), ponderar(S_d, Mf)
            res.quadro.append(_linha(bq, grandeza="media_por_distancia", distancia_quadro=str(d),
                                     n_pares=float(pd_.N[0]), _v=valor(media(pd_), media(rd_))))
        m_perto, m_longe = np.isin(d_lr, proximos), np.isin(d_lr, distantes)
        S_p = somas(subj_lr[m_perto], x_lr[m_perto], S)
        S_l = somas(subj_lr[m_longe], x_lr[m_longe], S)
        pp_, rp_ = ponderar(S_p, um_S), ponderar(S_p, Mf)
        pl_, rl_ = ponderar(S_l, um_S), ponderar(S_l, Mf)
        dif_p, dif_r = dif_medias_todos[s]
        pt, rp = estatisticas_quadro(pp_, pl_, dif_p), estatisticas_quadro(rp_, rl_, dif_r)
        # DESVIO DA ESPECIFICAÇÃO: distancia_quadro é numérica; nas linhas de contraste leva o rótulo dos dois grupos,
        # e n_pares é a soma dos pares dos dois grupos.
        rotulo_d = f"{{{','.join(map(str, proximos))}}} - {{{','.join(map(str, distantes))}}}"
        n_pq = float(pp_.N[0] + pl_.N[0])
        for g_nome in ("contraste_proximidade", "contraste_relativo"):
            res.quadro.append(_linha(bq, grandeza=g_nome, distancia_quadro=rotulo_d, n_pares=n_pq,
                                     _v=valor(pt[g_nome], rp[g_nome])))

        # Histogramas da figura (os cinco folds são juntados só para exibição).
        faixa = params["figuras"]["faixa_openiris" if s == "openiris" else "faixa_cosseno"]
        bordas = np.linspace(float(faixa[0]), float(faixa[1]), int(params["figuras"]["bins"]) + 1)
        x_gen = teste[s][gen].astype(np.float64)
        grupos = {"olhos_opostos": x_lr, "impostores_lados_opostos": x_io, "impostores_mesmo_lado": x_imp[mesmo],
                  "genuinos": x_gen}
        res.histogramas[s] = {g_nome: np.histogram(np.clip(v[np.isfinite(v)], bordas[0], bordas[-1]), bins=bordas)[0]
                              for g_nome, v in grupos.items()}
        res.histogramas[s]["_bordas"] = bordas
        del somas_todos, S_m, S_o, pm, po, ro, x_imp
    del Wp

    # ---------------------------------------------------------------- definição 13: dimensionalidade
    n_imagens = int(params["dimensionalidade"]["n_imagens"])
    fracoes = [float(f) for f in params["dimensionalidade"]["fracoes_de_variancia"]]
    for s in params["dimensionalidade"]["sistemas"]:
        rows = pares.align(ids_e[s])
        X = np.asarray(E[s], dtype=np.float64)[rows]
        ex.controle(f"C1 {rot} {s}: embeddings de teste da definição 13", int(X.shape[0]), n_imagens, fonte="definição 13")
        dm = dimensionalidade(X, fracoes)
        res.dim.append({"fold": k, "fold_rotulo": rot, "sistema": s,
                        **{c: (int(dm[c]) if c in ("n_imagens", "dimensao_nominal", "k90", "k99") else float(dm[c]))
                           for c in COLUNAS_DIM}})
        res.espectros[s] = dm["fracao_variancia"]
        for i, (lam, fv, fa) in enumerate(zip(dm["autovalores"], dm["fracao_variancia"], dm["fracao_acumulada"])):
            res.espectro.append({"fold": k, "sistema": s, "componente": i + 1, "autovalor": float(lam),
                                 "fracao_variancia": float(fv), "fracao_acumulada": float(fa)})

    # ---------------------------------------------------------------- definição 14: genuínos em comum
    gc = genuinos_em_comum(label, sb)
    n_gc = int(gc.sum())
    ex.controle(f"C5 {rot}: genuínos em comum (definição 14) = genuine_n de B", n_gc, genuine_n_b,
                fonte=pub["fontes"]["momentos"])
    res.contagens["n_genuinos_em_comum"] = n_gc
    subj_g = np.asarray(pares.subj_a)[gc].astype(np.int64)
    ia_g, ib_g = np.asarray(pares.idx_a)[gc], np.asarray(pares.idx_b)[gc]
    variaveis = {f"s_{s}": teste[s][gc].astype(np.float64) for s in SISTEMAS}
    variaveis["distancia_quadro"] = distancia_de_quadro(imagens["quadro"][ia_g], imagens["quadro"][ib_g]).astype(np.float64)
    for campo, nome_var in QUALIDADE:
        if campo not in params["associacao_genuinos"]["qualidade_codes_npz"]:
            continue
        q = np.asarray(codes.extra[campo], dtype=np.float64)[rows_t]
        variaveis[nome_var] = np.abs(q[ia_g] - q[ib_g])
    covs = list(params["associacao_genuinos"]["covariaveis_por_sistema"])
    pares_corr = [(f"s_{a}", f"s_{b}") for a, b in params["associacao_genuinos"]["pares_de_escores"]]
    pares_corr += [(f"s_{s}", c) for s in SISTEMAS for c in covs]
    ex.controle(f"C1 {rot}: correlações por fold (definição 14)", len(pares_corr),
                int(params["associacao_genuinos"]["correlacoes_por_fold"]), fonte="definição 14")
    for vx, vy in pares_corr:
        x, y = variaveis[vx], variaveis[vy]
        ok = np.isfinite(x) & np.isfinite(y)
        rho = spearman(x[ok], y[ok])
        reps = spearman_replicas(x[ok], y[ok], subj_g[ok], Mf)
        res.assoc.append({"fold": k, "fold_rotulo": rot, "var_x": vx, "var_y": vy, "n_pares": float(ok.sum()),
                          "n_excluidos_por_falta": float((~ok).sum()), "_v": Valor(rho, reps)})
        if (vx, vy) == ("s_cnn", "s_openiris"):
            from scipy.stats import rankdata

            for b in [int(r) for r in reg["replicas_conferidas_pesos"]]:
                w = Mf[b, subj_g[ok]].astype(np.int64)
                xr, yr = np.repeat(x[ok], w), np.repeat(y[ok], w)
                direto = float(np.corrcoef(rankdata(xr, method="average"), rankdata(yr, method="average"))[0, 1])
                ex.controle(f"C6 {rot} réplica {b}: ρ(s_cnn, s_openiris) com postos ponderados", float(reps[b]),
                            direto, tol_pesos, "numpy.repeat com scipy.stats.rankdata")
    dq_g = variaveis["distancia_quadro"]
    for s in SISTEMAS:
        for d in range(1, n_img):
            md = dq_g == d
            S_d = somas(subj_g[md], variaveis[f"s_{s}"][md], S)
            pd_, rd_ = ponderar(S_d, um_S), ponderar(S_d, Mf)
            res.gen_quadro.append({"fold": k, "fold_rotulo": rot, "sistema": s, "distancia_quadro": d,
                                   "n_pares": float(pd_.N[0]), "_v": valor(media(pd_), media(rd_))})

    # ---------------------------------------------------------------- artefato dos olhos opostos
    res.artefato_lr = {
        "image_id_a": np.asarray(pares.image_ids)[lr.idx_a].astype(str),
        "image_id_b": np.asarray(pares.image_ids)[lr.idx_b].astype(str),
        "subj": subjects[lr.subj_a].astype(str),
        "quadro_a": imagens["quadro"][lr.idx_a].astype(np.int8),
        "quadro_b": imagens["quadro"][lr.idx_b].astype(np.int8),
        "score_cnn": s_lr["cnn"].astype(np.float32), "score_resnet50": s_lr["resnet50"].astype(np.float32),
        "score_openiris": s_lr["openiris"].astype(np.float32),
        "meta": {
            "name": lr.name, "fold": k, "rotulo": ex.rotulo, "regra": lr.meta["regra"],
            "exclusoes": {"regra": "mesmo content_sha256 no manifesto (protocolo, seção 4.3)",
                          "n_excluidos_conteudo_identico": n_excl},
            "orientacao": "image_id_a = olho esquerdo (L), image_id_b = olho direito (R); em B, a esquerda é a sonda",
            "label": lr.meta["label"],
            "casador": ctx.casador.to_dict(), "hamming": {c: int(hp[c]) for c in ("chunk", "threads", "block")},
            "cosseno": "irisauth.models.scoring.cosine_pair_scores(E32, image_ids, pairset), chunk padrão",
            "entradas_sha256": {"pares_teste": sha_pares, "codes": ctx.codes_sha256,
                                "embeddings_cnn": sha_emb["cnn"], "embeddings_resnet50": sha_emb["resnet50"]},
        },
    }
    caminho_lr = ex.dir_artefatos / params["artefatos"]["olhos_opostos"].format(k=k)
    if caminho_lr.is_file():
        with np.load(caminho_lr, allow_pickle=False) as data:
            igual = all(np.array_equal(np.asarray(data[c]), res.artefato_lr[c]) if not c.startswith("score")
                        else iguais_bit_a_bit(data[c], res.artefato_lr[c])
                        for c in res.artefato_lr if c != "meta")
        verdade(f"Artefato {rot}: {caminho_lr.name} já gravado é idêntico ao recalculado", igual, caminho_lr.name)
        res.artefato_lr_existente = True
    log.info("%s: concluído em %.0f s", rot, time.perf_counter() - t0)
    return res


# ============================================================================
# Controle 8 — conferência cruzada com e1_alcance
# ============================================================================

def conferencia_cruzada(ex: comum.Execucao, params: Mapping[str, Any], resultados: Mapping[int, ResultadoFold],
                        linhas_lado: Sequence[dict], linhas_conc: Sequence[dict]) -> dict:
    """Controle 8: se a saída oficial de ``e1_alcance`` existir, os limiares de validação de B com ``omit``
    (tolerância 0), as FMR de teste nesses limiares (1e-12) e as contagens de suporte nos alvos comuns de 7(c)
    (tolerância 0) têm de coincidir; senão, "não conferido".

    DESVIO DA ESPECIFICAÇÃO: os nomes de arquivo ficaram "para o orquestrador"; o módulo usa os que ``e1_alcance``
    grava (``limiares_b_validacao.csv``, ``limiar_a_priori.csv`` e ``suporte_fmr.csv``, colunas da sua seção de
    ``configs/complementar.yaml``) e exige a ``PROCEDENCIA.json`` oficial e concluída.
    """
    base = Path(ex.cfg.paths.results) / comum.SUBPASTA / "e1_alcance"
    proc_path = base / "PROCEDENCIA.json"
    rel = _relativo(ex.cfg, base)
    if not proc_path.is_file():
        return {"estado": "não conferido", "motivo": f"saída oficial de e1_alcance ausente em {rel}"}
    proc = json.loads(proc_path.read_text(encoding="utf-8"))
    if not (proc.get("oficial") and proc.get("concluida")):
        return {"estado": "não conferido", "motivo": f"{rel}/PROCEDENCIA.json não é de execução oficial concluída"}
    ex.entrada(proc_path)
    lb = comum.linhas_csv(ex.entrada(base / "limiares_b_validacao.csv"))
    ap = comum.linhas_csv(ex.entrada(base / "limiar_a_priori.csv"))
    sp = comum.linhas_csv(ex.entrada(base / "suporte_fmr.csv"))
    tol = params["regressao"]["conferencia_cruzada_e1_alcance"]["tolerancias"]
    # Alvos da grade de suporte de e1_alcance (os "alvos comuns" são os de 7(c) que estão nela).
    alvos_alcance = {float(x["alvo"]) for x in sp if _finito(x.get("alvo"))}
    n = 0

    def achar(linhas, **filtro):
        return next((r for r in linhas if all(str(r.get(c)) == str(v) for c, v in filtro.items())), None)

    for k, res in sorted(resultados.items()):
        rot = comum.rotulo_fold(k)
        for l in res.limiares["openiris"]:
            if l.origem != VAL_CALCULADO:
                continue
            r = achar(lb, fold=k, politica="omit", chave=l.nome)
            ex.controle(f"C8 {rot}: limiar de validação de B {l.nome} (omit) = e1_alcance", l.valor,
                        comum.numero(r["limiar"]) if r else None, float(tol["limiares"]), f"{rel}/limiares_b_validacao.csv")
            n += 1
        for s in SISTEMAS:
            for l in res.limiares[s]:
                if not l.com_ic:
                    continue
                mine = next(x for x in linhas_lado if x["escopo"] == ESCOPO_FOLD and x["fold"] == k and x["sistema"] == s
                            and x["limiar_origem"] == l.origem and x["limiar_nome"] == l.nome and x["grandeza"] == "fmr_todos")
                r = achar(ap, sistema=s, linha=LINHA_E1_ALCANCE[s], chave=l.nome, escopo=f"fold{k}")
                ex.controle(f"C8 {rot} {s}: FMR de teste no limiar de validação {l.nome} = e1_alcance",
                            float(mine["estimativa"]), comum.numero(r["fmr_teste"]) if r else None, float(tol["taxas"]),
                            f"{rel}/limiar_a_priori.csv")
                n += 1
            for l in res.limiares[s]:
                if l.origem != RECALIBRADO or l.nome == "eer":
                    continue
                alvo = float(l.nome.split("_", 1)[1])
                if alvo not in alvos_alcance:
                    continue   # alvo fora da grade de e1_alcance: não é comum aos dois blocos
                r = next((x for x in sp if x.get("linha") == LINHA_E1_ALCANCE[s] and x.get("escopo") == f"fold{k}"
                          and _finito(x.get("alvo")) and float(x["alvo"]) == alvo), None)
                mine = next(x for x in linhas_conc if x["fold"] == k and x["sistema"] == s
                            and x["limiar_origem"] == RECALIBRADO and x["limiar_nome"] == l.nome)
                for campo_m, campo_c in (("n_fa", "falsos_aceites"), ("n_pares_com_fa", "pares_individuos_fa"),
                                         ("fracao_top10", "fracao_10_maiores")):
                    # Linha ausente em e1_alcance num alvo da grade: esperado ausente, e o controle falha.
                    ex.controle(f"C8 {rot} {s}: {campo_m} no limiar recalibrado {l.nome} = e1_alcance",
                                float(mine[campo_m]), comum.numero(r[campo_c]) if r else None, float(tol["contagens"]),
                                f"{rel}/suporte_fmr.csv")
                    n += 1
    return {"estado": "conferido", "pasta": rel, "valores_conferidos": n}


# ============================================================================
# Tabelas finais (CSV)
# ============================================================================

CAMPOS_DE_CONTAGEM = (*COLUNAS_FIXAS_SONDA, "n_pares", "n_excluidos_por_falta")


def linhas_csv_longas(linhas: Sequence[dict], ci_level: float, rotulo: str) -> list[dict]:
    """Converte linhas com ``_v`` em linhas de CSV (estimativa, IC, réplicas válidas e rótulo); nas linhas por fold,
    as contagens são gravadas como inteiros (as médias de contagens entre folds ficam com a fração)."""
    out = []
    for r in linhas:
        linha = {c: v for c, v in r.items() if not c.startswith("_")}
        if "escopo" not in linha:
            linha["escopo"] = ESCOPO_FOLD
        linha.update(campos_ic(r["_v"], ci_level))
        if linha["escopo"] == ESCOPO_FOLD:
            campos = [c for c in CAMPOS_DE_CONTAGEM if c in linha]
            if linha.get("grandeza") in (*CONTAGENS_SONDA, *CONTAGENS_LADO):
                campos.append("estimativa")
            for c in campos:
                if _finito(linha[c]) and float(linha[c]).is_integer():
                    linha[c] = int(linha[c])
        linha["rotulo"] = rotulo
        out.append(linha)
    return out


def aplicar_regra_contraste_relativo(quadro: list[dict], sonda: Sequence[dict]) -> None:
    """Definição 12: o IC do contraste relativo só é relatado quando o IC de ``diferenca_medias`` (definição 9,
    população ``todos``) do mesmo nível está inteiro acima de 0; nos outros casos fica "sem IC"."""
    for r in quadro:
        if r["grandeza"] != "contraste_relativo":
            continue
        d = next((x for x in sonda if x["sistema"] == r["sistema"] and x["populacao"] == TODOS
                  and x["grandeza"] == "diferenca_medias" and x["escopo"] == r["escopo"] and x["fold"] == r["fold"]), None)
        if d is None or posicao_ic(d, 0.0) != "acima":
            r["ic_inf"] = r["ic_sup"] = None


# ============================================================================
# Figuras
# ============================================================================

def figura_olhos_opostos(ex: comum.Execucao, params: Mapping[str, Any], hist: Mapping[str, Mapping[str, np.ndarray]],
                         nome: str) -> Path:
    """Saída ``fig_olhos_opostos.png``: um painel por sistema (ResNet50 marcada "Exploratório"), histogramas de
    densidade em 100 classes de largura igual dos quatro grupos; os folds são juntados só para exibição."""
    import matplotlib

    from irisauth.metrics import plots

    rotulos = {"olhos_opostos": "pares de olhos opostos", "impostores_lados_opostos": "impostores de lados opostos",
               "impostores_mesmo_lado": "impostores do mesmo lado", "genuinos": "genuínos"}
    fig, axes = plots._new_figure((6.4, 9.0), nrows=len(SISTEMAS))
    with matplotlib.rc_context(plots._RC):
        for ax, s, estilo in zip(np.atleast_1d(axes), SISTEMAS, plots.SERIES_STYLES):
            bordas = hist[s]["_bordas"]
            largura = np.diff(bordas)
            centros = (bordas[:-1] + bordas[1:]) / 2.0
            for (g, txt), est in zip(rotulos.items(), plots.SERIES_STYLES):
                c = np.asarray(hist[s][g], dtype=np.float64)
                if c.sum() > 0:
                    ax.step(centros, c / (c.sum() * largura), where="mid", color=est["color"],
                            linestyle=est["linestyle"], linewidth=1.2, label=txt)
            titulo = f"{NOME_NO_TEXTO[s]} ({s})" + (" — Exploratório" if params["sistemas"][s]["exploratorio"] else "")
            ax.set_title(titulo, fontsize=8)
            ax.set_xlabel("escore (cosseno)" if s != "openiris" else "escore (1 − distância de Hamming)")
            ax.set_ylabel("densidade")
            ax.grid(True)
        np.atleast_1d(axes)[0].legend(fontsize=7)
        fig.suptitle(ex.legenda("E1: escores dos olhos opostos e dos grupos de referência, folds juntados para "
                                "exibição"), fontsize=8)
    return ex.figura(fig, nome)


def figura_espectro(ex: comum.Execucao, params: Mapping[str, Any], espectros: Mapping[int, Mapping[str, np.ndarray]],
                    nome: str) -> Path:
    """Saída ``fig_espectro.png``: fração da variância por componente, em escala logarítmica, uma linha por fold,
    em dois painéis (cnn e resnet50)."""
    import matplotlib

    from irisauth.metrics import plots

    sistemas = list(params["dimensionalidade"]["sistemas"])
    fig, axes = plots._new_figure((6.4, 6.4), nrows=len(sistemas))
    with matplotlib.rc_context(plots._RC):
        for ax, s in zip(np.atleast_1d(axes), sistemas):
            for (k, esp), est in zip(sorted(espectros.items()), plots.SERIES_STYLES):
                f = np.asarray(esp[s], dtype=np.float64)
                comp = np.arange(1, f.size + 1)
                ok = f > 0
                ax.plot(comp[ok], f[ok], color=est["color"], linestyle=est["linestyle"], linewidth=1.1,
                        label=comum.rotulo_fold(k))
            ax.set_yscale("log")
            titulo = f"{NOME_NO_TEXTO[s]} ({s})" + (" — Exploratório" if params["sistemas"][s]["exploratorio"] else "")
            ax.set_title(titulo, fontsize=8)
            ax.set_xlabel("componente")
            ax.set_ylabel("fração da variância")
            ax.grid(True)
            ax.legend(fontsize=7)
        fig.suptitle(ex.legenda("E1: espectro dos embeddings de teste (4.000 por fold)"), fontsize=8)
    return ex.figura(fig, nome)


# ============================================================================
# Relatório
# ============================================================================

@dataclass(frozen=True)
class Nivel:
    """Nível das frases: a média dos folds (execução com os cinco folds) ou, num rascunho parcial, o primeiro fold."""

    escopo: str
    fold: int | None
    texto: str

    def filtro(self) -> dict:
        return {"escopo": self.escopo, "fold": self.fold}


def _achar(linhas: Sequence[Mapping[str, Any]], **filtro) -> dict | None:
    return next((dict(r) for r in linhas if all(r.get(c) == v for c, v in filtro.items())), None)


def montar_relatorio(ex: comum.Execucao, params: Mapping[str, Any], tab: Mapping[str, list[dict]], nivel: Nivel,
                     folds: Sequence[int], conferencia: Mapping[str, Any], linhas_prot: Mapping[int, tuple[int, bool]],
                     linha_prep: tuple[int, bool], controles: Sequence[Mapping[str, Any]]) -> tuple[str, dict]:
    """Relatório: tabelas, frases da leitura prevista, parágrafo da definição 17, o que já foi visto, a
    declaração de multiplicidade e as remissões. Devolve ``(markdown, frases)``."""
    F = nivel.filtro()
    chaves_val = validacao_b.chaves([float(a) for a in params["limiares"]["validacao_openiris"]["alvos_fmr"]])
    alvos_rec = [float(a) for a in params["limiares"]["recalibrados_no_teste"]["alvos_fmr"]]
    origem_val = {"cnn": VAL_GRAVADO, "resnet50": VAL_GRAVADO, "openiris": VAL_CALCULADO}
    sonda, lado, conc = tab["olhos_opostos"], tab["impostores_por_lado"], tab["concentracao_fa"]
    quadro, dim, assoc, genq = (tab["olhos_opostos_por_quadro"], tab["embedding_dim"], tab["associacao_genuinos"],
                                tab["genuinos_por_quadro"])
    frases: dict[str, list[str]] = {f"regra_{i}": [] for i in range(1, 8)}

    def g(sist, grandeza, origem=NENHUM, nome=None, pop=TODOS):
        return _achar(sonda, sistema=sist, grandeza=grandeza, limiar_origem=origem, limiar_nome=nome, populacao=pop, **F)

    def gl(sist, grandeza, origem=NENHUM, nome=None):
        return _achar(lado, sistema=sist, grandeza=grandeza, limiar_origem=origem, limiar_nome=nome, **F)

    # Regra 1.
    for s in SISTEMAS:
        frases["regra_1"].append(frase_sonda_auc(s, g(s, "auc"), params))
        for nome in chaves_val:
            o = origem_val[s]
            frases["regra_1"].append(frase_sonda_limiar(s, nome, g(s, "aceitos_lr", o, nome), g(s, "fmr_imp_opostos", o, nome),
                                                        g(s, "diferenca_aceitos", o, nome), g(s, "razao_aceitos", o, nome),
                                                        params))
    # Regra 2.
    for s in SISTEMAS:
        for nome in chaves_val:
            o = origem_val[s]
            linhas = {c: gl(s, c, o, nome) for c in ("fracao_fa_mesmo_lado", "fmr_mesmo", "fmr_oposto", "diferenca_fmr")}
            linhas["proporcao_mesmo_lado"] = gl(s, "proporcao_mesmo_lado")
            frases["regra_2"].append(frase_lado(s, nome, linhas, params))
    frases["regra_2"].append(FRASE_LADO_SEMPRE.format(l71=_ref(linhas_prot, 71)))
    # Regra 3.
    escopos_conc = ((ESCOPO_MEDIA, ESCOPO_MIN, ESCOPO_MAX) if nivel.escopo == ESCOPO_MEDIA
                    else (ESCOPO_FOLD, ESCOPO_FOLD, ESCOPO_FOLD))
    fold_conc = None if nivel.escopo == ESCOPO_MEDIA else nivel.fold
    for alvo in alvos_rec:
        nome = nome_do_alvo(alvo)
        for s in SISTEMAS:
            linhas_c = [_achar(conc, sistema=s, limiar_origem=RECALIBRADO, limiar_nome=nome, escopo=e, fold=fold_conc)
                        for e in escopos_conc]
            frases["regra_3"].append(frase_concentracao(s, alvo, *linhas_c, params, nivel.texto))
        frases["regra_3"].append(f"No mesmo alvo de FMR de {fmt_alvo(alvo)}, entre sistemas: {FRASE_CONCENTRACAO_ENTRE}.")
    # Regra 4.
    for s in params["dimensionalidade"]["sistemas"]:
        linhas_d = [_achar(dim, sistema=s, escopo=e, fold=fold_conc) for e in escopos_conc]
        frases["regra_4"].append(frase_dimensionalidade(s, *linhas_d, params, nivel.texto))
    # Regra 5.
    for s in SISTEMAS:
        c = _achar(quadro, sistema=s, grandeza="contraste_proximidade", **F)
        r = _achar(quadro, sistema=s, grandeza="contraste_relativo", **F)
        frases["regra_5"].append(frase_quadro(s, c, r, g(s, "diferenca_medias"), params))
    frases["regra_5"].append(FRASE_QUADRO_SEMPRE)
    # Regra 6.
    for r in assoc:
        if r["escopo"] == nivel.escopo and r["fold"] == nivel.fold:
            expl = "s_resnet50" in (r["var_x"], r["var_y"])
            frases["regra_6"].append(frase_associacao(r["var_x"], r["var_y"], r, _prefixo("resnet50", params) if expl else ""))
    frases["regra_6"].append(FRASE_ASSOC_LEMBRETE)
    # Regra 7.
    frases["regra_7"].append(paragrafo_ameaca(linhas_prot, linha_prep, frases["regra_1"] + frases["regra_2"]
                                              + frases["regra_4"] + frases["regra_5"]))

    corpo: list[str] = []
    aviso_nivel = ("" if nivel.escopo == ESCOPO_MEDIA else
                   f"\n> **Rascunho parcial ({', '.join(comum.rotulo_fold(k) for k in folds)}):** sem linhas de média; "
                   f"as frases e tabelas abaixo usam o {nivel.texto}.\n")
    corpo += [
        "## O que o bloco calcula", "",
        "Sondas de validade de construto do E1, descritivas: (i) o escore dos pares de olhos opostos do mesmo "
        "indivíduo, que têm íris diferentes, contra o dos impostores de lados opostos; (ii) a dependência dos falsos "
        "aceites em relação ao lado do olho e a sua concentração por par de indivíduos; (iii) a semelhança entre "
        "olhos opostos por distância de quadro; (iv) a dimensionalidade efetiva dos embeddings; (v) as associações de "
        "postos nos genuínos que A e B comparam. Sistema A = CNN (cnn), sistema B = open-iris (openiris), ResNet50 = "
        "linha exploratória. B usa a política `omit` em todas as grandezas deste bloco (o par sem escore sai do "
        "numerador e do denominador); a escolha vale para este bloco e não antecipa a D1.",
        aviso_nivel, "",
    ]

    # ---- tabelas
    def linha_ic(r, fmt=fmt3, taxa=False):
        return com_ic(r, fmt, taxa=taxa) if r is not None else common.MISSING

    corpo += ["## Tabelas", ""]
    cab = ["Sistema", "Média lr", "Média imp. opostos", "Diferença de médias", "d′", "AUC"]
    lin = []
    for s in SISTEMAS:
        lin.append([_nome_tabela(s, params), linha_ic(g(s, "media_lr")), linha_ic(g(s, "media_imp_opostos")),
                    linha_ic(g(s, "diferenca_medias")), linha_ic(g(s, "dprime")), linha_ic(g(s, "auc"))])
    corpo.append(ex.tabela_md(cab, lin, f"Tabela 1. Sonda dos olhos opostos (definição 9, população todos; {nivel.texto}). "
                                        "lr = pares de olhos opostos do mesmo indivíduo; base = impostores de lados opostos"))
    cab = ["Sistema", "Fold", "Diferença de médias", "AUC"]
    lin = []
    for s in SISTEMAS:
        for k in folds:
            dk = _achar(sonda, sistema=s, grandeza="diferenca_medias", limiar_origem=NENHUM, populacao=TODOS,
                        escopo=ESCOPO_FOLD, fold=k)
            ak = _achar(sonda, sistema=s, grandeza="auc", limiar_origem=NENHUM, populacao=TODOS, escopo=ESCOPO_FOLD, fold=k)
            lin.append([_nome_tabela(s, params), comum.rotulo_fold(k), linha_ic(dk), linha_ic(ak)])
    corpo.append(ex.tabela_md(cab, lin, "Tabela 2. Sonda dos olhos opostos por fold (definição 9, população todos)"))
    cab = ["Sistema", "Limiar", "Origem", "Aceitos lr", "FMR imp. opostos", "Diferença (p.p.)", "Razão"]
    lin = []
    for s in SISTEMAS:
        for o, nomes in ((origem_val[s], chaves_val), (RECALIBRADO, ["eer", *map(nome_do_alvo, alvos_rec)])):
            for nome in nomes:
                a, f_, d, r = (g(s, x, o, nome) for x in ("aceitos_lr", "fmr_imp_opostos", "diferenca_aceitos", "razao_aceitos"))
                if a is None:
                    continue
                lin.append([_nome_tabela(s, params), nome_limiar(nome)[3:], _origem_texto(o), linha_ic(a, taxa=True),
                            linha_ic(f_, taxa=True), linha_ic(d, fmt_pp), linha_ic(r, fmt1)])
    corpo.append(ex.tabela_md(cab, lin, f"Tabela 3. Aceitos por limiar (definição 9, população todos; {nivel.texto}); "
                                        "limiar recalibrado no teste sem IC (definição 7c)"))
    cab = ["Sistema", "Grandeza", "Limiar", "Estimativa"]
    lin = []
    for s in sorted(set(params["olhos_opostos"]["populacoes"][COMUNS]), key=SISTEMAS.index):
        for grandeza, o, nome in [("auc", NENHUM, None), ("diferenca_medias", NENHUM, None)] + [
                ("aceitos_lr", VAL_GRAVADO, n) for n in chaves_val]:
            r = g(s, grandeza, o, nome, pop=COMUNS)
            taxa = grandeza == "aceitos_lr"
            lin.append([_nome_tabela(s, params), grandeza, nome_limiar(nome)[3:] if nome else "", linha_ic(r, taxa=taxa)])
    corpo.append(ex.tabela_md(cab, lin, "Tabela 4. Sensibilidade: população comuns_com_openiris, restrita aos pares "
                                        f"em que B tem escore (tabela, sem frase; {nivel.texto})"))
    cab = ["Sistema", "Limiar", "FMR mesmo lado", "FMR lados opostos", "Diferença (p.p.)", "Razão", "Fração dos FA do mesmo lado"]
    lin = []
    for s in SISTEMAS:
        for o, nomes in ((origem_val[s], chaves_val), (RECALIBRADO, ["eer", *map(nome_do_alvo, alvos_rec)])):
            for nome in nomes:
                fm, fo, d, r, fr = (gl(s, x, o, nome) for x in ("fmr_mesmo", "fmr_oposto", "diferenca_fmr", "razao_fmr",
                                                                 "fracao_fa_mesmo_lado"))
                if fm is None:
                    continue
                lin.append([_nome_tabela(s, params), f"{nome_limiar(nome)[3:]} ({_origem_texto(o)})", linha_ic(fm, taxa=True),
                            linha_ic(fo, taxa=True), linha_ic(d, fmt_pp), linha_ic(r, fmt1), linha_ic(fr, taxa=True)])
    corpo.append(ex.tabela_md(cab, lin, f"Tabela 5. Impostores por lado (definição 10; {nivel.texto})"))
    cab = ["Sistema", "Proporção do mesmo lado", "Média mesmo lado", "Média lados opostos"]
    lin = [[_nome_tabela(s, params), linha_ic(gl(s, "proporcao_mesmo_lado"), taxa=True), linha_ic(gl(s, "media_mesmo")),
            linha_ic(gl(s, "media_oposto"))] for s in SISTEMAS]
    corpo.append(ex.tabela_md(cab, lin, f"Tabela 6. Impostores por lado, sem limiar (definição 10; {nivel.texto})"))
    cab = ["Sistema", "Limiar", "FA", "FA mesmo lado", "FA lados opostos", "Pares com FA", "Fração dos 10 maiores",
           "Pares para 50%"]
    lin = []
    for s in SISTEMAS:
        for o, nomes in ((origem_val[s], chaves_val), (RECALIBRADO, ["eer", *map(nome_do_alvo, alvos_rec)])):
            for nome in nomes:
                linhas_c = [_achar(conc, sistema=s, limiar_origem=o, limiar_nome=nome, escopo=e, fold=fold_conc)
                            for e in escopos_conc]
                if linhas_c[0] is None:
                    continue
                m_, mi_, ma_ = linhas_c
                faixa = lambda c, fmt=fmt_int: f"{fmt(m_[c])} ({fmt(mi_[c])}–{fmt(ma_[c])})"  # noqa: E731
                lin.append([_nome_tabela(s, params), f"{nome_limiar(nome)[3:]} ({_origem_texto(o)})", faixa("n_fa"),
                            faixa("n_fa_mesmo_lado"), faixa("n_fa_lado_oposto"), faixa("n_pares_com_fa"),
                            faixa("fracao_top10", lambda x: fmt_taxa(x, m_["fracao_top10"])), faixa("n_pares_50pct")])
    corpo.append(ex.tabela_md(cab, lin, f"Tabela 7. Concentração dos falsos aceites (definição 11; {nivel.texto}, com mínimo "
                                        "e máximo entre os folds; sem IC)"))
    n_img = int(params["regressao"]["imagens_por_olho_por_individuo"])
    cab = ["Sistema", *[f"d = {d}" for d in range(n_img)], "Contraste c", "Contraste relativo"]
    lin = []
    for s in SISTEMAS:
        cel = [fmt3(_achar(quadro, sistema=s, grandeza="media_por_distancia", distancia_quadro=str(d), **F)["estimativa"])
               for d in range(n_img)]
        c = _achar(quadro, sistema=s, grandeza="contraste_proximidade", **F)
        r = _achar(quadro, sistema=s, grandeza="contraste_relativo", **F)
        lin.append([_nome_tabela(s, params), *cel, linha_ic(c), linha_ic(r, fmt_fracao_pct1)])
    corpo.append(ex.tabela_md(cab, lin, f"Tabela 8. Olhos opostos por distância de quadro (definição 12; {nivel.texto}); "
                                        "médias por d sem IC nesta tabela (IC no CSV)"))
    cab = ["Sistema", "Razão de participação", "k90", "k99", "Fração de λ₁", "Menor autovalor antes do corte"]
    lin = []
    for s in params["dimensionalidade"]["sistemas"]:
        m_, mi_, ma_ = [_achar(dim, sistema=s, escopo=e, fold=fold_conc) for e in escopos_conc]
        lin.append([_nome_tabela(s, params), f"{fmt1(m_['razao_participacao'])} ({fmt1(mi_['razao_participacao'])}–"
                    f"{fmt1(ma_['razao_participacao'])})", f"{fmt_int(mi_['k90'])}–{fmt_int(ma_['k90'])}",
                    f"{fmt_int(mi_['k99'])}–{fmt_int(ma_['k99'])}", fmt_taxa(m_["fracao_lambda1"]),
                    f"{m_['menor_autovalor_antes_do_corte']:.2e}".replace(".", ",")])
    corpo.append(ex.tabela_md(cab, lin, f"Tabela 9. Dimensionalidade efetiva dos embeddings de teste (definição 13; "
                                        f"{nivel.texto}, com mínimo e máximo; sem IC). Referência isotrópica: "
                                        f"{params['dimensionalidade']['referencia_isotropica']}"))
    cab = ["x", "y", "Pares", "ρ de Spearman", "Magnitude"]
    lin = [[ROTULO_VARIAVEL[r["var_x"]], ROTULO_VARIAVEL[r["var_y"]], fmt_int(r["n_pares"]),
            com_ic({"estimativa": r["rho_spearman"], "ic_inf": r["ic_inf"], "ic_sup": r["ic_sup"],
                    "n_replicas_validas": r["n_replicas_validas"], "n_replicas": r.get("n_replicas")}, fmt3),
            r["magnitude"]]
           for r in assoc if r["escopo"] == nivel.escopo and r["fold"] == nivel.fold]
    corpo.append(ex.tabela_md(cab, lin, f"Tabela 10. Associações de postos nos genuínos em comum (definição 14; "
                                        f"{nivel.texto})"))
    cab = ["Sistema", *[f"dq = {d}" for d in range(1, n_img)]]
    lin = []
    for s in SISTEMAS:
        cel = []
        for d in range(1, n_img):
            r = _achar(genq, sistema=s, distancia_quadro=d, **F)
            cel.append(com_ic({"estimativa": r["media"], "ic_inf": r["ic_inf"], "ic_sup": r["ic_sup"]}, fmt3) if r else "")
        lin.append([_nome_tabela(s, params), *cel])
    corpo.append(ex.tabela_md(cab, lin, f"Tabela 11. Média do escore dos genuínos em comum por distância de quadro "
                                        f"(definição 14; {nivel.texto})"))
    cab = ["Fold", "Sistema", "Origem", "Limiar", "Valor", "FMR no conjunto", "FNMR no conjunto", "Conjunto"]
    lin = [[comum.rotulo_fold(r["fold"]), _nome_tabela(r["sistema"], params), _origem_texto(r["origem"]),
            nome_limiar(r["nome"])[3:], f"{r['valor']:.6f}".replace(".", ","), fmt_taxa(r["fmr_no_conjunto"]),
            fmt_taxa(r["fnmr_no_conjunto"]), r["conjunto"]] for r in tab["limiares_usados"]]
    corpo.append(ex.tabela_md(cab, lin, "Tabela 12. Limiares usados (definição 7), aceita-se o par se escore ≥ limiar"))

    # ---- frases
    corpo += ["## Leitura prevista", "",
              "Frases montadas pelas regras fixadas na especificação, " + (f"na {nivel.texto}" if nivel.escopo == ESCOPO_MEDIA
                                                                         else f"no {nivel.texto}")
              + ", sempre com estimativa e intervalo. As linhas por fold, as de limiar recalibrado no teste e a "
              "população comuns_com_openiris ficam nas tabelas. Nenhuma frase compara as grandezas da sonda entre "
              "sistemas, nem trata estas grandezas como alternativa à análise confirmatória do E1 ou como leitura dela.", ""]
    titulos = {1: "Sonda dos olhos opostos", 2: "Lado do olho", 3: "Concentração", 4: "Dimensionalidade",
               5: "Distância de quadro", 6: "Associações"}
    for i in range(1, 7):
        corpo += [f"### {i}. {titulos[i]}", ""] + [f"- {f}" for f in frases[f"regra_{i}"]] + [""]
    corpo += ["### 7. Parágrafo de ameaça de construto", "", frases["regra_7"][0], ""]

    # ---- declarações
    corpo += _declaracoes(params, linhas_prot, conferencia, controles)
    texto = "\n".join(corpo)
    conferir_vocabulario(texto, params, liberadas=(FRASE_FINAL_AMEACA, FRASE_LADO_SEMPRE.format(l71=_ref(linhas_prot, 71))))
    return texto, frases


def _nome_tabela(s: str, params: Mapping[str, Any]) -> str:
    return f"{NOME_NO_TEXTO[s]} ({s})" + (" — Exploratório" if params["sistemas"][s]["exploratorio"] else "")


def _origem_texto(o: str) -> str:
    return {VAL_GRAVADO: "validação, gravado", VAL_CALCULADO: "validação, calculado neste bloco",
            RECALIBRADO: "recalibrado no teste", NENHUM: ""}[o]


def _declaracoes(params: Mapping[str, Any], linhas_prot: Mapping[int, tuple[int, bool]], conferencia: Mapping[str, Any],
                 controles: Sequence[Mapping[str, Any]]) -> list[str]:
    n_ctl = len(controles)
    ok = sum(1 for c in controles if c.get("ok"))
    return [
        "## O que já foi visto e as diferenças de convenção", "",
        "Prévias de uma passada, sem intervalo de confiança, em `docs/registros/revisao_a1_20261119/previas/` (a lista "
        "completa, com os valores, está na seção \"O que já foi visto\" da especificação C07): os olhos opostos de A e "
        "de B contra todos os impostores e contra os de lados opostos, em limiares de FMR calculados no teste; a AUC e "
        "o d′ contra os impostores de lados opostos; A nos limiares de validação gravados e a FMR de teste de A nesses "
        "limiares; B com um Hamming simplificado próprio no Fold 1; a curva por distância de quadro da CNN; a "
        "composição por lado e a concentração dos falsos aceites em limiares calculados no teste; a razão de "
        "participação com os embeddings renormalizados; e os genuínos por distância de quadro e qualidade.", "",
        "- **Limiares recalibrados no teste (7c).** Este bloco usa `biometric.threshold_at_fmr` (o menor escore "
        "observado com FMR ≤ alvo, extremo superior do intervalo de limiares equivalentes); as prévias usaram a "
        "convenção do treino (`verif_bio/v2.py`: o menor float32 acima do (k+1)-ésimo maior impostor, extremo "
        "inferior). No próprio teste as duas dão a mesma FMR; aplicado aos pares de olhos opostos, que são outro "
        "conjunto, um escore que caia entre os dois valores é classificado de modo diferente.",
        "- **Base de comparação.** As frases usam os impostores de lados opostos; parte das prévias usou todos os "
        "impostores.",
        "- **B.** Aqui sempre `omit`. As prévias de B tomaram k sobre os impostores válidos ou sobre todos, com os "
        "NaN no denominador da FMR por lado.",
        "- **Limiares de validação de B (7b).** A regra de `irisauth.models.train.decision_thresholds` aplicada aos "
        "pares comparáveis, pelo módulo compartilhado `validacao_b`: o treino mantém os NaN no denominador "
        "(protocolo, seção 8.1), e aqui eles saem, de forma coerente com `omit`. A escolha vale para este bloco e não "
        "decide a D2.",
        "- **Dimensionalidade.** Sem renormalizar os embeddings; a prévia renormalizou em float64.",
        "- **Distância de quadro.** A partição {0, 1} contra {5, …, 9} foi fixada depois de a curva por distância da "
        "CNN ter sido impressa numa prévia; a tabela completa por d está no CSV.",
        "- **Assimetria do casador de B.** Nos pares de olhos opostos a sonda é sempre a imagem esquerda (`idx_a`, "
        f"protocolo, linha {_ref(linhas_prot, 290)}); nos impostores de lados opostos, metade tem sonda esquerda e "
        "metade direita. A assimetria não é controlada aqui (bloco e1_uso).", "",
        "## Incerteza e multiplicidade", "",
        "Bootstrap por indivíduo do bloco de teste do fold, com 1.000 réplicas e as multiplicidades do bootstrap "
        "confirmatório do E1 no fold (controle 7), as mesmas para cnn, resnet50 e openiris; IC percentil de 95%; "
        "agregado estratificado por fold. Uma grandeza indefinida em alguma réplica fica \"sem IC\" naquele nível. "
        "Todo intervalo é condicional aos modelos treinados e aos limiares fixados e não inclui a variação entre "
        "treinos; os indivíduos de validação não são reamostrados, e o IC não inclui a incerteza do limiar de "
        "validação. Não têm IC: as linhas de limiar recalibrado no teste, as contagens, a concentração dos falsos "
        "aceites e a dimensionalidade.", "",
        "Os intervalos são marginais, de 95%, e não simultâneos. Cerca de "
        f"{int(params['leitura']['intervalos_que_decidem_frases'])} deles decidem a forma de frases na leitura "
        "prevista: 3 AUC, 9 diferenças de FMR por lado, 3 contrastes, 3 diferenças de médias e 14 correlações. Cada "
        "decisão equivale a um teste bilateral de 5% sem correção, e por isso nenhuma frase usa linguagem de decisão.", "",
        "## O que esta análise não faz e remissões", "",
        "- Não cria teste de hipótese nem muda decisão confirmatória: a EER com `reject`, δ = 1 ponto percentual, a "
        "política para par sem escore e a regra de impostores do protocolo ficam como estão. Os pares de olhos opostos "
        "nunca são somados aos impostores, e `data/pairs` não é regenerado.",
        "- Não decide a D1 nem a D2.",
        "- Não separa a íris da região periocular do mesmo olho: bloco **e1_oclusao** (oclusão e inferência).",
        "- Não separa indivíduo de sessão, porque a base é tratada como de sessão única, e não testa a independência "
        "das texturas das íris esquerda e direita.",
        "- EER e FNMR com impostores do mesmo lado e a assimetria do casador de B: bloco **e1_uso**.",
        "- FMR de teste nos limiares de validação e suporte das taxas em FMR baixa: bloco **e1_alcance** (as duas "
        "coincidem por definição com grandezas deste bloco; conferência cruzada, controle 8: "
        f"{conferencia.get('estado')}{'' if conferencia.get('estado') == 'conferido' else ' — ' + str(conferencia.get('motivo'))}).",
        "- Graus de liberdade do BioHash: bloco **e2_seguranca**. Falhas de B por quadro: bloco **e1_falhas**.",
        "- Não mede a resolução da íris (o parágrafo cita as estimativas); não avalia Interval nem Lamp; não discute a "
        "ativação antes da normalização do embedding. O vocabulário do título e das conclusões e a entrada na "
        "dissertação (D3) são dos autores.", "",
        f"Controles de regressão: {ok} de {n_ctl} conferidos sem divergência (lista completa em `PROCEDENCIA.json`).",
    ]


# ============================================================================
# Execução completa
# ============================================================================

def executar(ex: comum.Execucao, folds: Sequence[int]) -> dict:
    """Roda o bloco C07: entradas e controles de cada fold, agregados, controle 8 e só então as saídas."""
    cfg = ex.cfg
    params = ex.parametros
    _conferir_parametros(params, cfg)
    t0 = time.perf_counter()
    from irisauth.baseline.codes import load_codes

    folds = [int(k) for k in folds]
    oficiais = [int(k) for k in params["folds_oficiais"]]
    todos = sorted(folds) == sorted(oficiais)
    n_folds = len(oficiais)
    sementes = bootstrap.fold_bootstrap_seeds(int(params["bootstrap"]["semente"]), n_folds)
    S = int(params["bootstrap"]["n_individuos_por_fold"])
    ci = float(params["bootstrap"]["ci_level"])
    arq_codes = ex.entrada(validacao_b.arquivo_de_codigos(cfg))
    codes = load_codes(arq_codes)
    ex.controle("C1: limit de codes.npz é nulo", codes.meta.get("limit"), None, fonte=_relativo(cfg, arq_codes))
    ex.entrada(layout.manifest_path(cfg, "thousand"))
    manifesto = layout.load_manifest(cfg, "thousand")
    conteudo = dict(zip(manifesto["image_id"].astype(str), manifesto["content_sha256"].astype(str)))
    ctx = Contexto(params=dict(params), codes=codes, codes_sha256=comum.sha256_arquivo(arq_codes), conteudo=conteudo,
                   casador=parametros_casador(cfg), publicados=ler_publicados(ex, params), sementes=sementes)
    resultados: dict[int, ResultadoFold] = {}
    for k in folds:
        resultados[k] = processar_fold(ex, ctx, k)
    if todos and "pares_controle_openiris_total" in params["regressao"]:
        ex.controle("C3: pares do subconjunto do casador de B nos cinco folds",
                    sum(r.n_controle_b for r in resultados.values()),
                    int(params["regressao"]["pares_controle_openiris_total"]), fonte="controle 3")

    # ---- definição 15: tabelas por fold e agregados
    def por_fold(attr):
        return {k: getattr(r, attr) for k, r in resultados.items()}

    eh_contagem_sonda = lambda r: r["grandeza"] in CONTAGENS_SONDA  # noqa: E731
    eh_contagem_lado = lambda r: r["grandeza"] in CONTAGENS_LADO  # noqa: E731
    longas = {
        "olhos_opostos": (por_fold("sonda"), ("sistema", "exploratorio", "politica_nan", "populacao", "grandeza",
                                              "limiar_origem", "limiar_nome"), eh_contagem_sonda, COLUNAS_FIXAS_SONDA),
        "impostores_por_lado": (por_fold("lado"), ("sistema", "exploratorio", "politica_nan", "limiar_origem",
                                                    "limiar_nome", "grandeza"), eh_contagem_lado, ()),
        "olhos_opostos_por_quadro": (por_fold("quadro"), ("sistema", "grandeza", "distancia_quadro"),
                                     lambda r: False, ("n_pares",)),
        "associacao_genuinos": (por_fold("assoc"), ("var_x", "var_y"), lambda r: False,
                                ("n_pares", "n_excluidos_por_falta")),
        "genuinos_por_quadro": (por_fold("gen_quadro"), ("sistema", "distancia_quadro"), lambda r: False, ("n_pares",)),
    }
    tab_v: dict[str, list[dict]] = {}
    for nome, (pf, chave, contagem, extras) in longas.items():
        linhas = [r for k in sorted(pf) for r in pf[k]]
        if todos:
            linhas += agregar_linhas(pf, chave, {k: sementes[k] for k in pf}, S, ci, n_folds, contagem, extras)
        tab_v[nome] = linhas
    tab: dict[str, list[dict]] = {}
    for nome in longas:
        tab[nome] = linhas_csv_longas(tab_v[nome], ci, ex.rotulo)
    aplicar_regra_contraste_relativo(tab["olhos_opostos_por_quadro"], tab["olhos_opostos"])
    for r in tab["associacao_genuinos"]:
        r["rho_spearman"] = r.pop("estimativa")
        r["magnitude"] = rotulo_magnitude(r["rho_spearman"], params["associacao_genuinos"]["limites_magnitude_abs_rho"],
                                          params["associacao_genuinos"]["rotulos_magnitude"])
    for r in tab["genuinos_por_quadro"]:
        r["media"] = r.pop("estimativa")
        r.pop("n_replicas_validas", None)
    for nome, attr, chave, colunas in (("concentracao_fa", "concentracao", ("sistema", "limiar_origem", "limiar_nome"),
                                        COLUNAS_CONCENTRACAO),
                                       ("embedding_dim", "dim", ("sistema",), COLUNAS_DIM)):
        pf = por_fold(attr)
        linhas = [dict(r, escopo=ESCOPO_FOLD) for k in sorted(pf) for r in pf[k]]
        if todos:
            linhas += agregar_largo(pf, chave, colunas)
        tab[nome] = [dict(r, rotulo=ex.rotulo) for r in linhas]
    tab["embedding_espectro"] = [dict(r, rotulo=ex.rotulo) for k in sorted(resultados) for r in resultados[k].espectro]
    tab["limiares_usados"] = [
        {"fold": k, "sistema": l.sistema, "origem": l.origem, "nome": l.nome, "valor": l.valor, "arquivo": l.arquivo,
         "campo_ou_regra": l.campo_ou_regra, "politica_nan": l.politica_nan, "conjunto": l.conjunto,
         "fmr_no_conjunto": l.fmr, "fnmr_no_conjunto": l.fnmr, "n_genuinos": l.n_genuinos,
         "n_impostores": l.n_impostores, "rotulo": ex.rotulo}
        for k in sorted(resultados) for s in SISTEMAS for l in resultados[k].limiares[s]]

    # ---- controle 8 (antes de gravar qualquer número novo)
    linhas_conc_fold = [r for r in tab["concentracao_fa"] if r["escopo"] == ESCOPO_FOLD]
    conferencia = conferencia_cruzada(ex, params, resultados, tab["impostores_por_lado"], linhas_conc_fold)

    # ---- relatório (montado e conferido antes de gravar)
    nivel = (Nivel(ESCOPO_MEDIA, None, "média dos folds") if todos
             else Nivel(ESCOPO_FOLD, folds[0], f"{comum.rotulo_fold(folds[0])} deste rascunho"))
    texto_prot = _ler_texto(cfg, ARQUIVO_PROTOCOLO, ex)
    linhas_prot = linhas_do_protocolo(texto_prot)
    texto_prep = _ler_texto(cfg, ARQUIVO_PREPROCESSAMENTO, ex)
    linha_prep = _linha_de(texto_prep, TRECHO_PREPROCESSAMENTO)
    corpo, frases = montar_relatorio(ex, params, tab, nivel, folds, conferencia, linhas_prot, linha_prep, ex.controles)

    # ---- saídas
    nomes = params["saidas"]
    for chave_t, colunas in COLUNAS.items():
        ex.csv(nomes[chave_t], tab[chave_t], colunas)
    artefatos = gravar_artefatos(ex, params, resultados)
    figura_olhos_opostos(ex, params, _somar_histogramas(resultados), nomes["figura_olhos_opostos"])
    figura_espectro(ex, params, {k: r.espectros for k, r in resultados.items()}, nomes["figura_espectro"])
    ex.relatorio(f"C07 — E1: o que o embedding codifica ({nivel.texto})", corpo, nomes["relatorio"])
    resumo = montar_resumo(params, tab, nivel, folds, resultados, conferencia, artefatos, frases, ex.controles)
    resumo["segundos"] = round(time.perf_counter() - t0, 1)
    ex.json(nomes["resumo"], resumo)
    ex.finalizar(resumo={"nivel": nivel.texto, "conferencia_cruzada_e1_alcance": conferencia,
                         "artefatos_novos": artefatos})
    return resumo


def _ler_texto(cfg, relativo: str, ex: comum.Execucao) -> str | None:
    p = Path(cfg.project_root) / relativo
    if not p.is_file():
        return None
    ex.entrada(p)
    return p.read_text(encoding="utf-8")


def _linha_de(texto: str | None, trecho: tuple[int, str]) -> tuple[int, bool]:
    n, alvo = trecho
    if texto:
        for i, linha in enumerate(texto.splitlines()):
            if alvo in linha:
                return i + 1, True
    return n, False


def _somar_histogramas(resultados: Mapping[int, ResultadoFold]) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for r in resultados.values():
        for s, grupos in r.histogramas.items():
            alvo = out.setdefault(s, {"_bordas": grupos["_bordas"]})
            for g_nome, c in grupos.items():
                if g_nome != "_bordas":
                    alvo[g_nome] = alvo.get(g_nome, 0) + np.asarray(c)
    return out


def gravar_artefatos(ex: comum.Execucao, params: Mapping[str, Any], resultados: Mapping[int, ResultadoFold]) -> dict:
    """Artefatos novos: ``olhos_opostos_fold{k}.npz`` e ``scores_openiris_thousand_val_fold{k}.npz`` (este por
    :func:`validacao_b.gravar_artefato`); um arquivo já existente nunca é sobrescrito (foi conferido antes).
    Caminho e SHA-256 vão para ``resumo.json`` (dependências: ``comum.py`` não registra artefatos)."""
    out = {}
    for k, r in sorted(resultados.items()):
        s_val, meta_art, novo = r.validacao_b
        caminho = ex.caminho_artefato(params["artefatos"]["escores_validacao_openiris"].format(k=k))
        if novo:
            validacao_b.gravar_artefato(caminho, s_val, meta_art)
        out[_relativo(ex.cfg, caminho)] = {"sha256": comum.sha256_arquivo(caminho), "gravado_nesta_execucao": bool(novo)}
        caminho = ex.caminho_artefato(params["artefatos"]["olhos_opostos"].format(k=k))
        if not r.artefato_lr_existente:
            dados = {c: v for c, v in r.artefato_lr.items() if c != "meta"}
            dados["meta"] = np.asarray(json.dumps(common.to_jsonable(r.artefato_lr["meta"]), ensure_ascii=False,
                                                  sort_keys=True))
            tmp = caminho.with_name(caminho.stem + ".tmp.npz")
            np.savez_compressed(tmp, **dados)
            tmp.replace(caminho)
        out[_relativo(ex.cfg, caminho)] = {"sha256": comum.sha256_arquivo(caminho),
                                          "gravado_nesta_execucao": not r.artefato_lr_existente}
    return out


def _resumo_linha(r: Mapping[str, Any] | None, campo: str = "estimativa") -> dict | None:
    if r is None:
        return None
    return {"estimativa": r.get(campo), "ic_inf": r.get("ic_inf"), "ic_sup": r.get("ic_sup"),
            "n_replicas_validas": r.get("n_replicas_validas")}


def montar_resumo(params: Mapping[str, Any], tab: Mapping[str, list[dict]], nivel: Nivel, folds: Sequence[int],
                  resultados: Mapping[int, ResultadoFold], conferencia: Mapping[str, Any], artefatos: Mapping[str, Any],
                  frases: Mapping[str, list[str]], controles: Sequence[Mapping[str, Any]]) -> dict:
    """``resumo.json``: grandezas principais no nível das frases, com IC, contagens, controles, conferência cruzada
    e artefatos novos."""
    F = nivel.filtro()
    chaves_val = validacao_b.chaves([float(a) for a in params["limiares"]["validacao_openiris"]["alvos_fmr"]])
    origem_val = {"cnn": VAL_GRAVADO, "resnet50": VAL_GRAVADO, "openiris": VAL_CALCULADO}
    sonda, lado, quadro = tab["olhos_opostos"], tab["impostores_por_lado"], tab["olhos_opostos_por_quadro"]
    out: dict[str, Any] = {"folds": list(folds), "nivel": nivel.texto, "sonda": {}, "impostores_por_lado": {},
                           "quadros": {}, "dimensionalidade": {}, "associacoes": [], "concentracao": {}}
    for s in SISTEMAS:
        o = origem_val[s]
        out["sonda"][s] = {g_: _resumo_linha(_achar(sonda, sistema=s, grandeza=g_, limiar_origem=NENHUM, populacao=TODOS, **F))
                           for g_ in ("auc", "diferenca_medias", "dprime", "media_lr", "media_imp_opostos")}
        out["sonda"][s]["limiares_de_validacao"] = {
            n: {g_: _resumo_linha(_achar(sonda, sistema=s, grandeza=g_, limiar_origem=o, limiar_nome=n, populacao=TODOS, **F))
                for g_ in ("aceitos_lr", "fmr_imp_opostos", "diferenca_aceitos", "razao_aceitos")} for n in chaves_val}
        out["impostores_por_lado"][s] = {
            n: {g_: _resumo_linha(_achar(lado, sistema=s, grandeza=g_, limiar_origem=o, limiar_nome=n, **F))
                for g_ in ("fmr_mesmo", "fmr_oposto", "fmr_todos", "diferenca_fmr", "razao_fmr", "fracao_fa_mesmo_lado")}
            for n in chaves_val}
        out["quadros"][s] = {g_: _resumo_linha(_achar(quadro, sistema=s, grandeza=g_, **F))
                             for g_ in ("contraste_proximidade", "contraste_relativo")}
        out["concentracao"][s] = [{c: r[c] for c in ("escopo", "fold", "limiar_origem", "limiar_nome", "n_fa",
                                                     "n_pares_com_fa", "fracao_top10", "n_pares_50pct")}
                                  for r in tab["concentracao_fa"] if r["sistema"] == s
                                  and r["escopo"] in (nivel.escopo, ESCOPO_MIN, ESCOPO_MAX)]
    for r in tab["embedding_dim"]:
        if r["escopo"] != ESCOPO_FOLD or nivel.escopo == ESCOPO_FOLD:
            out["dimensionalidade"].setdefault(r["sistema"], []).append(
                {c: r[c] for c in ("escopo", "fold", "razao_participacao", "k90", "k99", "fracao_lambda1")})
    for r in tab["associacao_genuinos"]:
        if r["escopo"] == nivel.escopo and r["fold"] == nivel.fold:
            out["associacoes"].append({"var_x": r["var_x"], "var_y": r["var_y"], **_resumo_linha(r, "rho_spearman"),
                                       "magnitude": r["magnitude"]})
    out["contagens_por_fold"] = {comum.rotulo_fold(k): r.contagens for k, r in sorted(resultados.items())}
    por_numero: dict[str, int] = {}
    for c in controles:
        chave = c["nome"].split(" ")[0]
        por_numero[chave] = por_numero.get(chave, 0) + 1
    out["controles"] = {"n": len(controles), "todos_ok": all(c.get("ok") for c in controles), "por_numero": por_numero}
    out["conferencia_cruzada_e1_alcance"] = dict(conferencia)
    out["artefatos_novos"] = dict(artefatos)
    out["frases"] = dict(frases)
    return out


# ============================================================================
# Linha de comando
# ============================================================================

def criar_parser():
    return comum.criar_parser(MODULO, DESCRICAO)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada: ``--config``, ``--rascunho`` e ``--folds`` (este só com ``--rascunho``)."""
    args = criar_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    params = comum.carregar_parametros(cfg, MODULO)
    folds = resolver_folds(params, cfg, args.folds, rascunho=args.rascunho is not None)
    ex = comum.Execucao(cfg, MODULO, parametros=params, rascunho=args.rascunho)
    resumo = executar(ex, folds)
    print(f"[{ex.rotulo}] saídas em {ex.dir_saida}")
    print(f"Controles: {resumo['controles']['n']} conferidos; conferência cruzada com e1_alcance: "
          f"{resumo['conferencia_cruzada_e1_alcance']['estado']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
