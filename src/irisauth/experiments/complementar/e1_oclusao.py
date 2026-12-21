"""C16 — E1: oclusão por região, robustez a perturbações e geometria casada entre sensores.

Análise COMPLEMENTAR e post hoc do bloco C16 (item M16) do plano
``docs/registros/plano_analises_complementares_20261119.md``. A especificação, que este módulo implementa definição
por definição, está em ``docs/registros/plano_analises_complementares_20261119/C16_e1_oclusao.md``; os parâmetros, na
seção ``e1_oclusao`` de ``configs/complementar.yaml``. Só há inferência dos modelos gravados, em CPU: nada é treinado,
nenhum ``model.keras`` é regravado e nenhuma decisão registrada em ``docs/protocolo.md`` muda.

Partes (dependência 7 e definição 11), um processo por parte, modelo e fold:

* ``reproducao`` (C16.1): controles 1 a 6 e os embeddings íntegros recalculados em CPU;
* ``localizador`` (C16.2): pupila e íris localizadas só no cache, discos de controle;
* ``oclusao`` (C16.3), ``robustez`` (C16.4), ``geometria`` (C16.5) e ``ultima_epoca`` (C16.6);
* ``consolidar``: validação do localizador, agregados, contrastes, mapas, tabelas, figuras, relatório e a procedência
  em ``results/``.

Cada processo grava a sua procedência em ``<artefatos>/parciais/<parte>/<modelo>/fold<K>/PROCEDENCIA.json`` e as suas
réplicas em ``resultados.npz`` ao lado. Só ``consolidar`` grava ``PROCEDENCIA.json`` na pasta do bloco em ``results/``,
com os parciais registrados como entradas (SHA-256).

Mapa das definições (o número está na docstring de cada função):

* 1 a 3 — escore, decisão e taxas: :func:`metricas_conjunto`, :class:`SomasPorIndividuo` (dependência 4),
  :func:`escore_cruzado` (dependência 3), :func:`embutir`;
* 4 — modelos e dispositivo: :func:`preparar_ambiente_tf`, :func:`configurar_tf`, :meth:`Contexto.embedder`;
* 5 a 8 — imagem, caixa de conteúdo, cinza médio e filtros: :func:`quantizar`, :func:`caixa_conteudo`,
  :func:`cinza_medio`, :func:`ksize_gaussiano`, :func:`desfoque_gaussiano`;
* 9 e 10 — amostra50 e lado do olho: :func:`amostra50`, :class:`Conjunto`;
* 11 — ordem de execução: :func:`exigir_parcial`;
* 12 — reprodução da inferência: :func:`parte_reproducao`;
* 13 a 16 — localizador e discos de controle: :func:`localizar_pupila`, :func:`raio_iris`, :func:`discos_controle`,
  :func:`localizar`, :func:`na_populacao_regioes`;
* 17 — validação do localizador: :func:`validar_localizador`, :func:`sorteio_auditoria`, :func:`folhas_auditoria`;
* 18 a 20 — preenchimentos, condições e aplicação: :func:`condicoes_oclusao`, :func:`mascara_condicao`,
  :func:`imagens_condicao`;
* 21 — grandezas por condição: :func:`metricas_conjunto`, :func:`deslocamento`;
* 22 — contrastes: :func:`contrastes_regiao`;
* 23 e 24 — mapas: :func:`mapa_grade`, :func:`mapa_pupila`;
* 25 a 28 — robustez: :func:`condicoes_robustez`, :func:`perturbar`;
* 29 a 31 — geometria casada e AdaBN: :func:`reduzir`, :func:`moldura_cinza`, :func:`fotometria`,
  :func:`combinar_chan`, :func:`adabn`, :func:`fracao_recuperada`;
* 32 — última época: :func:`modelo_ultima_epoca`, :func:`remontar_arquitetura`;
* 33 — agregação e arredondamento: :func:`agregar`, funções ``fmt_*``;
* leitura prevista: funções ``frase_*`` e :func:`tabela_redacoes`.

Execução oficial (cópia congelada; uma parte, um modelo e um fold por processo; consolidar por último)::

    scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.complementar.e1_oclusao \
        --config configs/full.yaml --parte reproducao --modelo cnn --folds 0

Rascunho (``--n-imagens-rascunho`` só com ``--rascunho``; restringe cada conjunto às N primeiras imagens)::

    .venv/bin/python -m irisauth.experiments.complementar.e1_oclusao --config configs/full.yaml \
        --rascunho <pasta> --folds 0 --parte reproducao --modelo cnn --n-imagens-rascunho 64
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage, stats

from irisauth.config import cli_errors, load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.complementar import comum
from irisauth.metrics import biometric, bootstrap
from irisauth.models.augment import content_box
from irisauth.models.scoring import cosine_pair_scores

MODULO = "e1_oclusao"
BLOCO = 16
DESCRICAO = ("E1: oclusão por região, robustez a perturbações e geometria casada entre sensores, só com inferência "
             "dos modelos gravados (C16)")
log = logging.getLogger("irisauth.experiments.complementar.e1_oclusao")

PARTES = ("reproducao", "localizador", "oclusao", "robustez", "geometria", "ultima_epoca", "consolidar")
CNN, RESNET = "cnn", "resnet50"
SEM_MODELO = "sem_modelo"
MODELOS_DA_PARTE = {
    "reproducao": (CNN, RESNET), "localizador": (), "oclusao": (CNN, RESNET), "robustez": (CNN, RESNET),
    "geometria": (CNN,), "ultima_epoca": (CNN,), "consolidar": (),
}
PARTES_COM_TF = ("reproducao", "oclusao", "robustez", "geometria", "ultima_epoca")
NOME_MODELO = {CNN: "CNN", RESNET: "ResNet50"}
LADO = 150
N_MAX_RASCUNHO = 64
AGREGADO = "agregado"
POP_AMOSTRA, POP_REGIOES, POP_BLOCO = "amostra50", "regioes", "bloco_teste"
POP_INTERVAL, POP_THOUSAND = "interval", "thousand_teste"
CATEGORIAS = ("acima", "inclui_zero", "abaixo")
ND = common.MISSING

# Nomes das grandezas.
EER, EER_MESMO = "eer", "eer_mesmo_lado"
F1, F01 = "fnmr@fmr=0.01", "fnmr@fmr=0.001"
COS_G, COS_I, COS_IM, COS_IO = "cos_genuino", "cos_impostor", "cos_impostor_mesmo_lado", "cos_impostor_lado_oposto"
DESLOC, NORMA = "deslocamento_embedding", "norma_embedding_medio"
LIMIARES = ("eer", "fmr_0.01", "fmr_0.001")


def taxa_no_limiar(tipo: str, limiar: str) -> str:
    """Nome da taxa em limiar fixo (``fmr@limiar=eer``, ``fnmr@limiar=fmr_0.01`` ...)."""
    return f"{tipo}@limiar={limiar}"


def metricas_em_limiares(limiares: Sequence[str] = LIMIARES) -> list[str]:
    return [taxa_no_limiar(t, l) for l in limiares for t in ("fmr", "fnmr")]


# ---- Textos fixos da leitura prevista ---------------------------------------------------------------------------
FRASE_OCLUSAO = ("As entradas mascaradas não existem no treino; as diferenças medem a reação dos modelos gravados a "
                 "essas entradas, e não a informação que um modelo treinado só com a região usaria.")
FRASE_AUDITORIA = "a auditoria visual de 200 imagens, a cargo do autor, ainda não foi feita"
FRASE_ADAPTACAO = ("cenário de adaptação não supervisionada (usa imagens não rotuladas do Interval), transdutivo no caso "
                   "do AdaBN; não substitui o resultado sem re-treino da QP5.1, que fica como está")
FRASE_LADO_SONDA = ("Em cada par, só a imagem idx_b é perturbada. Como idx_a < idx_b e image_ids está em ordem "
                    "crescente, nos genuínos a sonda perturbada é sempre a captura posterior da sequência e a referência, "
                    "a anterior; os quadros de índice alto têm mais falhas de B e pupila mais dilatada.")
FRASE_DECLARACAO_ROBUSTEZ = ("Desfoque e ruído são aplicados depois da redução de 4,27 vezes. As perturbações geométricas "
                             "vão ao conteúdo com borda refletida, e não ao quadro preenchido; o aumento de treino gira e "
                             "desloca também as faixas brancas, preenche com 255 e desfoca o quadro inteiro com "
                             "BORDER_REPLICATE.")
FRASE_SOBREPOSICAO_105 = "o controle se sobrepõe em cerca de 78% ao quadrado central e não separa posição de área"
FRASE_RESSALVA = ("Com 50 indivíduos por fold, o intervalo de cada fold é largo, e a validade do bootstrap percentil para "
                  "diferenças de EER só foi conferida para um sistema (COD-8); a leitura principal é a do agregado. "
                  "Todos os intervalos são condicionais aos modelos treinados e não incluem a variação entre treinos.")
FRASE_MULTIPLICIDADE = ("Cada modelo tem dezenas de intervalos; sem efeito algum, cerca de 5% deles excluiriam zero por "
                        "acaso. Nada é decidido, não há correção, e as contagens de intervalos acima de zero são "
                        "descritivas.")
TERMOS_PROIBIDOS = ("significativo", "prova", "demonstra", "robusto", "sensível", "o sistema reconhece a íris",
                    "não reconhece")
REDACOES = (
    "reconhecimento de íris sem segmentação",
    "reconhecimento ocular (íris e região periocular) em infravermelho próximo sem segmentação",
    "reconhecimento pela imagem do olho inteiro",
)


# ============================================================================
# Formatação (definição 33)
# ============================================================================

def _finito(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


def fmt_taxa(x: Any) -> str:
    """Definição 33: taxa em porcentagem com duas casas."""
    return common.fmt_pct(x, 2)


def fmt_pp(x: Any) -> str:
    """Definição 33: diferença em pontos percentuais com duas casas."""
    return ND if not _finito(x) else common.fmt_num(100.0 * float(x), 2)


def fmt_cos(x: Any) -> str:
    """Definição 33: cossenos e normas com três casas."""
    return common.fmt_num(x, 3)


def fmt_fracao(x: Any) -> str:
    """Definição 33: frações recuperadas com duas casas."""
    return common.fmt_num(x, 2)


def fmt_ic(l: Any, u: Any, fmt: Callable[[Any], str] = fmt_pp) -> str:
    return f"[{fmt(l)}; {fmt(u)}]"


def conferir_termos(texto: str, termos: Sequence[str] = TERMOS_PROIBIDOS) -> None:
    """Leitura prevista: recusa texto com termo proibido (palavra inteira, sem diferenciar maiúsculas)."""
    import re

    baixo = texto.lower()
    achados = [t for t in termos if re.search(r"(?<![\wà-ú])" + re.escape(t.lower()) + r"(?![\wà-ú])", baixo)]
    if achados:
        raise comum.ErroComplementar(f"termos proibidos pela leitura prevista no texto do bloco: {achados}")


# ============================================================================
# Definições 5 a 8: imagens, caixa de conteúdo, cinza médio e filtros
# ============================================================================

def quantizar(x: Any) -> np.ndarray:
    """Definição 5: ``numpy.rint`` (empate para o par), corte em [0, 255] e uint8."""
    return np.clip(np.rint(np.asarray(x, dtype=np.float64)), 0, 255).astype(np.uint8)


def caixa_conteudo(largura: int, altura: int) -> tuple[int, int, int, int]:
    """Definição 6: ``(x0, y0, x1, y1)`` da área da imagem no quadro 150×150 (``augment.content_box``)."""
    return content_box(int(largura), int(altura), LADO, LADO)


def mascara_conteudo(caixa: Sequence[int]) -> np.ndarray:
    """Definição 6: máscara booleana 150×150 dos pixels de conteúdo."""
    x0, y0, x1, y1 = caixa
    m = np.zeros((LADO, LADO), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def conteudo(img: np.ndarray, caixa: Sequence[int]) -> np.ndarray:
    x0, y0, x1, y1 = caixa
    return np.asarray(img)[y0:y1, x0:x1]


def cinza_medio(img: np.ndarray, caixa: Sequence[int]) -> int:
    """Definição 7: média aritmética (float64) dos pixels de conteúdo, arredondada como no item 5."""
    return int(quantizar(np.mean(conteudo(img, caixa), dtype=np.float64)))


def ksize_gaussiano(sigma: float) -> int:
    """Definição 8: lado do núcleo, ``2·round(4σ) + 1`` (5, 9, 17, 25 e 33 px para σ = 0,5; 1; 2; 3 e 4)."""
    return 2 * int(round(4.0 * float(sigma))) + 1


def desfoque_gaussiano(recorte: np.ndarray, sigma: float) -> np.ndarray:
    """Definição 8: ``cv2.GaussianBlur`` sobre o recorte de conteúdo em float32, núcleo fixo, ``BORDER_REFLECT_101``."""
    k = ksize_gaussiano(sigma)
    return cv2.GaussianBlur(np.ascontiguousarray(recorte, dtype=np.float32), (k, k), sigmaX=float(sigma),
                            sigmaY=float(sigma), borderType=cv2.BORDER_REFLECT_101)


def com_conteudo(img: np.ndarray, caixa: Sequence[int], novo: np.ndarray) -> np.ndarray:
    """Devolve uma cópia do quadro com o conteúdo trocado por ``novo`` (já uint8); as faixas continuam 255."""
    x0, y0, x1, y1 = caixa
    out = np.array(img, dtype=np.uint8, copy=True)
    out[y0:y1, x0:x1] = novo
    return out


def imagem_borrada(img: np.ndarray, caixa: Sequence[int], sigma: float = 4.0) -> np.ndarray:
    """Definição 18: o conteúdo íntegro filtrado com σ = 4 px (núcleo de 33 px), arredondado."""
    return com_conteudo(img, caixa, quantizar(desfoque_gaussiano(conteudo(img, caixa), sigma)))


# ============================================================================
# Definições 9 e 10: conjuntos de pares, amostra50 e lado do olho
# ============================================================================

@dataclass
class Conjunto:
    """Imagens e pares de um conjunto avaliado (bloco de teste, amostra50, "regiões", Interval, validação).

    ``subjects`` dá a ordem das colunas das multiplicidades; ``subj_a``/``subj_b`` indexam ``subjects``;
    ``pares_origem`` é a posição de cada par no conjunto de pares de origem.
    """

    nome: str
    image_ids: np.ndarray
    idx_a: np.ndarray
    idx_b: np.ndarray
    label: np.ndarray
    subj_a: np.ndarray
    subj_b: np.ndarray
    subjects: np.ndarray
    pares_origem: np.ndarray

    @classmethod
    def do_pairset(cls, ps) -> "Conjunto":
        return cls(str(ps.name), np.asarray(ps.image_ids), np.asarray(ps.idx_a, dtype=np.int64),
                   np.asarray(ps.idx_b, dtype=np.int64), np.asarray(ps.label, dtype=np.int8),
                   np.asarray(ps.subj_a, dtype=np.int64), np.asarray(ps.subj_b, dtype=np.int64),
                   np.asarray(ps.subjects), np.arange(len(ps.label), dtype=np.int64))

    @property
    def n_sujeitos(self) -> int:
        return int(len(self.subjects))

    @property
    def n_genuinos(self) -> int:
        return int(np.count_nonzero(self.label == 1))

    @property
    def n_impostores(self) -> int:
        return int(np.count_nonzero(self.label == 0))

    def align(self, available_ids: Sequence[str]) -> np.ndarray:
        """Mesmo contrato de ``PairSet.align`` (para ``cosine_pair_scores``)."""
        pos = {str(i): k for k, i in enumerate(available_ids)}
        return np.fromiter((pos.get(str(i), -1) for i in self.image_ids), dtype=np.int64, count=len(self.image_ids))

    def lados(self) -> np.ndarray:
        """Definição 10: lado do olho (``L``/``R``) de cada imagem, por ``comum.sujeito_e_olho``."""
        return comum.sujeito_e_olho(self.image_ids)[1]

    def mesmo_lado(self) -> np.ndarray:
        """Definição 10: par com dois olhos do mesmo lado (nos impostores, "impostor do mesmo lado")."""
        lado = self.lados()
        return lado[self.idx_a] == lado[self.idx_b]

    def sujeito_da_imagem(self) -> np.ndarray:
        """Índice em ``subjects`` do indivíduo de cada imagem."""
        pos = {str(s): k for k, s in enumerate(self.subjects)}
        sujeitos = comum.sujeito_e_olho(self.image_ids)[0]
        out = np.fromiter((pos.get(str(s), -1) for s in sujeitos), dtype=np.int64, count=len(sujeitos))
        if np.any(out < 0):
            raise comum.ErroComplementar(f"{self.nome}: imagem de indivíduo fora de subjects")
        return out

    def restringir(self, manter: np.ndarray, nome: str | None = None) -> "Conjunto":
        """Só as imagens com ``manter`` verdadeiro e os pares com as duas nelas; a numeração dos indivíduos fica."""
        manter = np.asarray(manter, dtype=bool)
        novo = np.full(len(self.image_ids), -1, dtype=np.int64)
        novo[manter] = np.arange(int(manter.sum()))
        ok = manter[self.idx_a] & manter[self.idx_b]
        return Conjunto(nome or self.nome, self.image_ids[manter], novo[self.idx_a[ok]], novo[self.idx_b[ok]],
                        self.label[ok], self.subj_a[ok], self.subj_b[ok], self.subjects, self.pares_origem[ok])

    def primeiras(self, n: int | None) -> "Conjunto":
        """Rascunho: só as ``n`` primeiras imagens (na ordem de ``image_ids``) e os pares entre elas."""
        if n is None:
            return self
        manter = np.zeros(len(self.image_ids), dtype=bool)
        manter[: int(n)] = True
        return self.restringir(manter)


def posicoes_dos_pares(origem_conjunto: np.ndarray, origem_sub: np.ndarray) -> np.ndarray:
    """Posição, no conjunto, de cada par de um subconjunto (as duas listas de origem em ordem crescente).

    Definição 28: as linhas da amostra50 da CNN saem dos escores do bloco, sem inferência nova.
    """
    o = np.asarray(origem_conjunto, dtype=np.int64)
    s = np.asarray(origem_sub, dtype=np.int64)
    pos = np.searchsorted(o, s)
    if np.any(pos >= o.size) or np.any(o[np.minimum(pos, o.size - 1)] != s):
        raise comum.ErroComplementar("par da amostra50 ausente do bloco de teste")
    return pos


def amostra50(ps, fold: int, n: int = 50) -> Conjunto:
    """Definição 9: 50 indivíduos do bloco de teste sorteados por ``comum.gerador(16, 0, K).choice(200, 50)``.

    Os índices sorteados são postos em ordem crescente; o indivíduo j da amostra é o j-ésimo dessa lista, e
    ``subj_a``/``subj_b`` são renumerados nessa ordem (a das colunas das multiplicidades). Entram as imagens desses
    indivíduos e todos os pares do bloco cujos dois indivíduos estão na amostra.
    """
    base = Conjunto.do_pairset(ps)
    S = base.n_sujeitos
    escolha = np.sort(comum.gerador(BLOCO, 0, int(fold)).choice(S, int(n), replace=False))
    novo = np.full(S, -1, dtype=np.int64)
    novo[escolha] = np.arange(int(n))
    manter = novo[base.sujeito_da_imagem()] >= 0
    sub = base.restringir(manter, nome=f"amostra50_fold{int(fold)}")
    return Conjunto(sub.nome, sub.image_ids, sub.idx_a, sub.idx_b, sub.label, novo[sub.subj_a], novo[sub.subj_b],
                    base.subjects[escolha], sub.pares_origem)


# ============================================================================
# Dependências 3 e 4, definições 1 a 3 e 21: escores, taxas e médias ponderadas
# ============================================================================

def _produto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produto de matrizes sem os avisos espúrios do BLAS do macOS (o resultado é conferido finito)."""
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("produto de matrizes com resultado não finito")
    return out


def _razao(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Razão réplica a réplica; denominador zero vira NaN (ignorado por ``percentile_ci``)."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def indice_par(lo: np.ndarray, hi: np.ndarray, S: int) -> np.ndarray:
    """Índice do par não ordenado (lo < hi) na ordem de ``numpy.triu_indices(S, 1)``."""
    lo = np.asarray(lo, dtype=np.int64)
    hi = np.asarray(hi, dtype=np.int64)
    return lo * S - (lo * (lo + 1)) // 2 + (hi - lo - 1)


def escore_cruzado(E_ref: np.ndarray, E_cond: np.ndarray, linha_a: np.ndarray, linha_b: np.ndarray,
                   bloco: int = 65_536) -> np.ndarray:
    """Dependência 3: ``einsum("ij,ij->i", E_ref[linha_a], E_cond[linha_b], dtype=float32)`` em blocos de 65.536 pares."""
    E_ref = np.asarray(E_ref, dtype=np.float32)
    E_cond = np.asarray(E_cond, dtype=np.float32)
    linha_a = np.asarray(linha_a, dtype=np.int64)
    linha_b = np.asarray(linha_b, dtype=np.int64)
    out = np.empty(linha_a.shape[0], dtype=np.float32)
    for ini in range(0, linha_a.shape[0], int(bloco)):
        fim = min(ini + int(bloco), linha_a.shape[0])
        a = E_ref[linha_a[ini:fim]]
        b = E_cond[linha_b[ini:fim]]
        out[ini:fim] = np.einsum("ij,ij->i", a, b, dtype=np.float32)
        del a, b
    return out


class SomasPorIndividuo:
    """Dependência 4: somas por indivíduo e por par não ordenado de indivíduos, e as médias ponderadas por réplica.

    * Indivíduo s: ``n_s`` genuínos, ``f_s(t)`` genuínos com escore < t e a soma ``g_s`` dos cossenos.
    * Par (s, u): ``N_su`` impostores, ``c_su(t)`` com escore ≥ t e a soma ``h_su``; as mesmas somas restritas ao
      mesmo lado do olho e a lados opostos.
    * Réplica b (multiplicidades ``M_b``): FNMR_b(t) = Σ M_bs f_s / Σ M_bs n_s; FMR_b(t) = Σ M_bs M_bu c_su /
      Σ M_bs M_bu N_su; μ_G,b = Σ M_bs g_s / Σ M_bs n_s; μ_I,b = Σ M_bs M_bu h_su / Σ M_bs M_bu N_su.

    A estimativa pontual usa M = 1; denominador zero vira NaN. Os escores float32 são promovidos sem arredondamento a
    float64 e comparados com os limiares (aceita se escore ≥ limiar; definição 1).
    """

    def __init__(self, score: np.ndarray, label: np.ndarray, subj_a: np.ndarray, subj_b: np.ndarray, S: int,
                 mesmo_lado: np.ndarray, limiares: Mapping[str, float]) -> None:
        s = np.asarray(score, dtype=np.float32).astype(np.float64)
        label = np.asarray(label)
        subj_a = np.asarray(subj_a, dtype=np.int64)
        subj_b = np.asarray(subj_b, dtype=np.int64)
        mesmo_lado = np.asarray(mesmo_lado, dtype=bool)
        self.S = int(S)
        self.limiares = {str(k): float(v) for k, v in limiares.items()}
        gen = label == 1
        imp = label == 0
        gs = subj_a[gen]
        sg = s[gen]
        self.n = np.bincount(gs, minlength=self.S).astype(np.float64)
        self.g = np.bincount(gs, weights=sg, minlength=self.S)
        self.f = {k: np.bincount(gs, weights=(sg < t).astype(np.float64), minlength=self.S)
                  for k, t in self.limiares.items()}
        P = self.S * (self.S - 1) // 2
        si = s[imp]
        idx = indice_par(np.minimum(subj_a[imp], subj_b[imp]), np.maximum(subj_a[imp], subj_b[imp]), self.S)
        ml = mesmo_lado[imp]
        self.N, self.h = {}, {}
        for grupo, sel in (("todos", slice(None)), ("mesmo_lado", ml), ("lado_oposto", ~ml)):
            self.N[grupo] = np.bincount(idx[sel], minlength=P).astype(np.float64)
            self.h[grupo] = np.bincount(idx[sel], weights=si[sel], minlength=P)
        self.c = {k: np.bincount(idx, weights=(si >= t).astype(np.float64), minlength=P)
                  for k, t in self.limiares.items()}
        self.tri_a, self.tri_b = np.triu_indices(self.S, k=1)

    def _blocos(self, M: np.ndarray, medias: Sequence[str]) -> dict[str, np.ndarray]:
        Mf = np.asarray(M, dtype=np.float64)
        if Mf.ndim != 2 or Mf.shape[1] != self.S:
            raise ValueError(f"multiplicidades com formato {Mf.shape}; esperado (R, {self.S})")
        nomes = metricas_em_limiares(tuple(self.limiares)) + list(medias)
        out = {n: np.empty(Mf.shape[0]) for n in nomes}
        for ini in range(0, Mf.shape[0], 128):
            m = Mf[ini:ini + 128]
            W = m[:, self.tri_a] * m[:, self.tri_b]
            den_g = _produto(m, self.n)
            den_i = _produto(W, self.N["todos"])
            sl = slice(ini, ini + m.shape[0])
            for k in self.limiares:
                out[taxa_no_limiar("fnmr", k)][sl] = _razao(_produto(m, self.f[k]), den_g)
                out[taxa_no_limiar("fmr", k)][sl] = _razao(_produto(W, self.c[k]), den_i)
            for nome in medias:
                if nome == COS_G:
                    out[nome][sl] = _razao(_produto(m, self.g), den_g)
                elif nome == COS_I:
                    out[nome][sl] = _razao(_produto(W, self.h["todos"]), den_i)
                elif nome == COS_IM:
                    out[nome][sl] = _razao(_produto(W, self.h["mesmo_lado"]), _produto(W, self.N["mesmo_lado"]))
                elif nome == COS_IO:
                    out[nome][sl] = _razao(_produto(W, self.h["lado_oposto"]), _produto(W, self.N["lado_oposto"]))
                else:
                    raise ValueError(f"média desconhecida: {nome}")
            del W
        return out

    def estimativas(self, M: np.ndarray, medias: Sequence[str] = (COS_G, COS_IM)) -> dict[str, tuple[float, np.ndarray]]:
        """``{grandeza: (estimativa pontual, réplicas)}`` para as taxas nos limiares e as médias pedidas."""
        ponto = self._blocos(np.ones((1, self.S)), medias)
        reps = self._blocos(M, medias)
        return {k: (float(ponto[k][0]), reps[k]) for k in ponto}


def deslocamento(E_c: np.ndarray, E_0: np.ndarray, sujeito_img: np.ndarray, S: int, M: np.ndarray
                 ) -> tuple[float, np.ndarray, np.ndarray]:
    """Definição 21 e dependência 4: deslocamento médio do embedding, a média de 1 − ⟨e_c(i), e_0(i)⟩.

    Por indivíduo s, D_s é a soma dos deslocamentos das suas imagens e k_s o número delas; na réplica b,
    d_b = Σ M_bs D_s / Σ M_bs k_s. Devolve ``(pontual, réplicas, deslocamento por imagem)``.
    """
    dot = np.einsum("ij,ij->i", np.asarray(E_c, dtype=np.float32), np.asarray(E_0, dtype=np.float32),
                    dtype=np.float32).astype(np.float64)
    d = 1.0 - dot
    sujeito_img = np.asarray(sujeito_img, dtype=np.int64)
    D = np.bincount(sujeito_img, weights=d, minlength=int(S))
    k = np.bincount(sujeito_img, minlength=int(S)).astype(np.float64)
    Mf = np.asarray(M, dtype=np.float64)
    return float(_razao(D.sum(), k.sum())), _razao(_produto(Mf, D), _produto(Mf, k)), d


def norma_embedding_medio(E: np.ndarray) -> float:
    """Definição 31: ‖(1/N)·Σ e_i‖ sobre as imagens avaliadas (descritiva, sem intervalo)."""
    return float(np.linalg.norm(np.asarray(E, dtype=np.float64).mean(axis=0)))


def metricas_conjunto(score: np.ndarray, label: np.ndarray, subj_a: np.ndarray, subj_b: np.ndarray, S: int,
                      mesmo_lado: np.ndarray, limiares: Mapping[str, float], M: np.ndarray, *,
                      curva: Sequence[str] = (EER, F1, F01), eer_mesmo_lado: bool = False,
                      medias: Sequence[str] = (COS_G, COS_IM)) -> dict[str, tuple[float, np.ndarray]]:
    """Definições 1, 21, 28 e 31: as grandezas de um conjunto de escores, pontual e por réplica.

    EER, EER= e FNMR em FMR fixa saem de ``PairScoreSet`` (política ``reject``, limiar conservador recalculado no
    próprio conjunto); taxas em limiar fixo e cossenos médios, de :class:`SomasPorIndividuo`. EER= usa todos os
    genuínos e só os impostores do mesmo lado do olho (definição 1).
    """
    score = np.asarray(score, dtype=np.float32)
    if not np.all(np.isfinite(score)):
        raise comum.ErroComplementar("escore não finito: o sistema A não tem par sem escore (definição 3)")
    label = np.asarray(label)
    out: dict[str, tuple[float, np.ndarray]] = {}
    if curva:
        ps = bootstrap.PairScoreSet(score, label, subj_a, subj_b, n_subjects=int(S), nan_policy="reject")
        pt, rep = ps.point(list(curva)), ps.evaluate(M, list(curva))
        out.update({m: (float(pt[m]), np.asarray(rep[m], dtype=np.float64)) for m in curva})
        del ps
    if eer_mesmo_lado:
        manter = (label == 1) | np.asarray(mesmo_lado, dtype=bool)
        ps = bootstrap.PairScoreSet(score[manter], label[manter], np.asarray(subj_a)[manter],
                                    np.asarray(subj_b)[manter], n_subjects=int(S), nan_policy="reject")
        out[EER_MESMO] = (float(ps.point(["eer"])["eer"]), np.asarray(ps.evaluate(M, ["eer"])["eer"], dtype=np.float64))
        del ps
    somas = SomasPorIndividuo(score, label, subj_a, subj_b, S, mesmo_lado, limiares)
    out.update(somas.estimativas(M, medias))
    return out


def conferir_embeddings(E: np.ndarray, tol: float = 0.001) -> None:
    """Definição 3: todo embedding recalculado é finito e tem |norma − 1| ≤ 0,001; senão a execução para."""
    E = np.asarray(E)
    if not np.all(np.isfinite(E)):
        raise comum.ErroComplementar("embedding recalculado não finito (definição 3): a execução para")
    normas = np.linalg.norm(E.astype(np.float64), axis=1)
    if normas.size and float(np.max(np.abs(normas - 1.0))) > float(tol):
        raise comum.ErroComplementar(
            f"embedding recalculado com norma fora de 1 ± {tol} (entre {normas.min():.6f} e {normas.max():.6f}; "
            "definição 3): a execução para")


def embutir(embedder, imagens: np.ndarray, tol: float = 0.001) -> np.ndarray:
    """Definições 3 a 5: embeddings de imagens uint8 pelo caminho da inferência gravada, com a conferência da norma."""
    imagens = np.asarray(imagens)
    if imagens.dtype != np.uint8:
        raise comum.ErroComplementar("toda entrada passa por uint8 (definição 5)")
    if imagens.shape[0] == 0:
        return np.empty((0, int(embedder.embedding_dim)), dtype=np.float32)
    E = embedder.embed_preprocessed(imagens)
    conferir_embeddings(E, tol)
    return E


# ============================================================================
# Definições 13 a 17: localizador de pupila e de íris, discos de controle e validação
# ============================================================================

def localizar_pupila(C: np.ndarray, origem: Sequence[int], par: Mapping[str, Any]) -> dict[str, Any]:
    """Definição 13: pupila como o maior componente escuro do conteúdo íntegro C (uint8).

    (a) mediana 5; (b) limiar no percentil 3; (c) abertura elíptica 3×3; (d) preenchimento de buracos;
    (e) componentes 8-conexos; (f) descartes (borda, raio equivalente, razão de lados e extensão); (g) o de maior
    área, com desempate pelo menor rótulo. Centro em coordenadas do quadro (soma da origem do conteúdo).
    """
    C = np.ascontiguousarray(C, dtype=np.uint8)
    H, W = C.shape
    F = cv2.medianBlur(C, int(par["mediana_px"]))
    T = np.percentile(F, float(par["percentil_limiar"]))
    B = (F <= T).astype(np.uint8)
    k = int(par["abertura_elipse_px"])
    B = cv2.morphologyEx(B, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)
    if par.get("preencher_buracos", True):
        B = ndimage.binary_fill_holes(B.astype(bool)).astype(np.uint8)
    n, _, est, centros = cv2.connectedComponentsWithStats(B, connectivity=int(par["conectividade"]))
    rmin, rmax = (float(v) for v in par["raio_equivalente_px"])
    melhor, area_melhor = None, -1
    for rot in range(1, int(n)):
        x, y, w, h, area = (int(v) for v in est[rot])
        if par.get("descartar_tocando_borda", True) and (x == 0 or y == 0 or x + w == W or y + h == H):
            continue
        r = math.sqrt(area / math.pi)
        if not (rmin <= r <= rmax):
            continue
        if min(w, h) / max(w, h) < float(par["razao_lados_caixa_min"]):
            continue
        if area / float(w * h) < float(par["extensao_min"]):
            continue
        if area > area_melhor:      # estritamente maior: no empate fica o menor rótulo
            melhor, area_melhor = rot, area
    if melhor is None:
        return {"ok": False, "motivo": "nenhum componente escuro restante depois dos descartes"}
    return {"ok": True, "cx": float(centros[melhor, 0]) + origem[0], "cy": float(centros[melhor, 1]) + origem[1],
            "r_pupila": math.sqrt(area_melhor / math.pi), "area": int(area_melhor)}


def angulos_iris(par: Mapping[str, Any]) -> np.ndarray:
    """Definição 14: θ ∈ {−44, −42, …, 44} ∪ {136, 138, …, 224} graus (90 ângulos), em radianos."""
    passo = int(par["passo_angulo_graus"])
    graus = np.concatenate([np.arange(int(a), int(b) + 1, passo) for a, b in par["setores_graus"]])
    if graus.size != int(par["n_angulos"]):
        raise comum.ErroComplementar(f"o localizador tem {graus.size} ângulos, e a especificação fixa {par['n_angulos']}")
    return np.deg2rad(graus.astype(np.float64))


def raio_iris(C: np.ndarray, cx: float, cy: float, r_p: float, origem: Sequence[int], par: Mapping[str, Any]
              ) -> dict[str, Any]:
    """Definição 14: raio da borda íris–esclera, o r_k de maior D(r_k) = m(r_{k+1}) − m(r_{k−1}).

    S é o conteúdo suavizado (gaussiano 9×9, σ = 1); r_k = r_min + 0,5k até r_max; m(r_k) é a média bilinear dos
    pontos válidos (pelo menos 45); falha se menos de 5 raios têm D, se max D < 2 ou se R é o primeiro ou o último raio
    com D definido.
    """
    H, W = C.shape
    k = int(par["ksize_suavizacao_px"])
    S = cv2.GaussianBlur(np.asarray(C, dtype=np.float32), (k, k), float(par["sigma_suavizacao_px"]),
                         borderType=cv2.BORDER_REFLECT_101)
    r_min = max(float(par["raio_min_fator_pupila"]) * r_p, r_p + float(par["raio_min_soma_pupila_px"]))
    r_max = min(float(par["raio_max_fator_pupila"]) * r_p, float(par["raio_max_teto_px"]))
    passo = float(par["passo_raio_px"])
    raios = []
    while r_min + passo * len(raios) <= r_max:
        raios.append(r_min + passo * len(raios))
    ang = angulos_iris(par)
    m = np.full(len(raios), np.nan)
    for i, r in enumerate(raios):
        x = cx + r * np.cos(ang) - origem[0]
        y = cy + r * np.sin(ang) - origem[1]
        valido = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
        if int(valido.sum()) >= int(par["angulos_validos_min"]):
            v = ndimage.map_coordinates(S, [y[valido], x[valido]], order=1)
            m[i] = float(np.mean(v, dtype=np.float64))
    D = np.full(len(raios), np.nan)
    for i in range(1, len(raios) - 1):
        if np.isfinite(m[i + 1]) and np.isfinite(m[i - 1]):
            D[i] = m[i + 1] - m[i - 1]
    definidos = np.flatnonzero(np.isfinite(D))
    if definidos.size < int(par["n_raios_validos_min"]):
        return {"ok": False, "motivo": f"só {definidos.size} raios com D definido"}
    melhor = int(definidos[np.argmax(D[definidos])])       # argmax devolve o primeiro: o menor raio no empate
    if D[melhor] < float(par["contraste_min_por_px"]):
        return {"ok": False, "motivo": f"contraste máximo {D[melhor]:.3f} abaixo de {par['contraste_min_por_px']}"}
    if melhor in (int(definidos[0]), int(definidos[-1])):
        return {"ok": False, "motivo": "o raio de maior contraste é o primeiro ou o último com D definido"}
    return {"ok": True, "r_iris": float(raios[melhor]), "contraste": float(D[melhor])}


def disco(cx: float, cy: float, raio: float, caixa: Sequence[int] | None = None) -> np.ndarray:
    """Definição 15: pixels (x, y) do quadro com (x − u_x)² + (y − u_y)² ≤ ρ², restritos ao conteúdo se há caixa."""
    yy, xx = np.mgrid[0:LADO, 0:LADO]
    m = (xx - float(cx)) ** 2 + (yy - float(cy)) ** 2 <= float(raio) ** 2
    if caixa is not None:
        m &= mascara_conteudo(caixa)
    return m


def centros_controle(cx: float, cy: float, R: float) -> dict[str, tuple[float, float]]:
    """Definição 15: centros dos discos de controle, u_e = (cx − (2R + 2), cy) e u_d = (cx + (2R + 2), cy)."""
    d = 2.0 * float(R) + 2.0
    return {"esq": (float(cx) - d, float(cy)), "dir": (float(cx) + d, float(cy))}


def discos_controle(cx: float, cy: float, R: float, caixa: Sequence[int], par: Mapping[str, Any]) -> dict[str, Any]:
    """Definição 15: razões a_e/A e a_d/A (pixels de conteúdo) e a marca do controle."""
    A = int(disco(cx, cy, R, caixa).sum())
    u = centros_controle(cx, cy, R)
    a_e = int(disco(*u["esq"], R, caixa).sum())
    a_d = int(disco(*u["dir"], R, caixa).sum())
    re_, rd_ = (a_e / A, a_d / A) if A > 0 else (float("nan"), float("nan"))
    menor = min(re_, rd_) if A > 0 else float("nan")
    if not (menor >= float(par["fracao_area_min_inclusao"])):
        marca = "sem_controle"
    elif menor < float(par["fracao_area_reduzida"]):
        marca = "controle_area_reduzida"
    else:
        marca = "ok"
    return {"area_iris": A, "area_esq": a_e, "area_dir": a_d, "razao_esq": re_, "razao_dir": rd_, "marca": marca}


def localizar(img: np.ndarray, caixa: Sequence[int], p_loc: Mapping[str, Any]) -> dict[str, Any]:
    """Definições 13 a 15: localização de uma imagem íntegra do cache (só o conteúdo, sem ``data/raw``).

    ``status``: ``falha_pupila``, ``falha_iris``, ``sem_controle``, ``controle_area_reduzida`` ou ``ok``.
    """
    C = conteudo(img, caixa)
    origem = (caixa[0], caixa[1])
    reg: dict[str, Any] = {"cx": float("nan"), "cy": float("nan"), "r_pupila": float("nan"), "r_iris": float("nan"),
                           "razao_area_controle_esq": float("nan"), "razao_area_controle_dir": float("nan")}
    pup = localizar_pupila(C, origem, p_loc["pupila"])
    if not pup["ok"]:
        return {**reg, "status": "falha_pupila", "motivo": pup["motivo"]}
    reg.update(cx=pup["cx"], cy=pup["cy"], r_pupila=pup["r_pupila"])
    iris = raio_iris(C, pup["cx"], pup["cy"], pup["r_pupila"], origem, p_loc["iris"])
    if not iris["ok"]:
        return {**reg, "status": "falha_iris", "motivo": iris["motivo"]}
    reg["r_iris"] = iris["r_iris"]
    ctl = discos_controle(pup["cx"], pup["cy"], iris["r_iris"], caixa, p_loc["controle_disco"])
    reg.update(razao_area_controle_esq=ctl["razao_esq"], razao_area_controle_dir=ctl["razao_dir"])
    return {**reg, "status": ctl["marca"], "motivo": ""}


def localizada(status: str) -> bool:
    """Imagem com pupila e íris localizadas (com ou sem controle)."""
    return status in ("ok", "controle_area_reduzida", "sem_controle")


def na_populacao_regioes(status: str) -> bool:
    """Definição 16: pupila e íris localizadas e a imagem não está "sem controle"."""
    return status in ("ok", "controle_area_reduzida")


def contagens_localizador(status: Sequence[str]) -> dict[str, int]:
    """Definição 16: contagens exatas de falhas, "sem controle" e "controle com área reduzida"."""
    s = list(status)
    return {"n_imagens": len(s), "falha_pupila": s.count("falha_pupila"), "falha_iris": s.count("falha_iris"),
            "sem_controle": s.count("sem_controle"), "controle_area_reduzida": s.count("controle_area_reduzida"),
            "n_regioes": sum(na_populacao_regioes(x) for x in s)}


def validar_localizador(image_ids: Sequence[str], rho_cache: np.ndarray, rho_b: np.ndarray, tol: float,
                        escopos: Mapping[str, np.ndarray] | None = None) -> dict[str, dict[str, Any]]:
    """Definição 17(a): concordância de ρ_cache = r_p/R com ρ_B (open-iris) e a nula por permutação.

    As imagens (localizadas, ``ok = True`` e ρ_B finito) são postas em ordem crescente de ``image_id``; a nula permuta
    ρ_B por ``comum.gerador(16, 6).permutation(n)``. Por escopo: n, fração concordante p, fração nula p0, Spearman,
    mediana de ρ_cache − ρ_B e medianas de |ρ_cache − ρ_B| observada e nula. Contagens exatas, sem intervalo.
    """
    ids = np.asarray(image_ids).astype(str)
    ordem = np.argsort(ids, kind="stable")
    ids, rc, rb = ids[ordem], np.asarray(rho_cache, dtype=np.float64)[ordem], np.asarray(rho_b, dtype=np.float64)[ordem]
    n = ids.size
    rb_nulo = rb[comum.gerador(BLOCO, 6).permutation(n)] if n else rb
    escopos = {"total": np.ones(n, dtype=bool)} if escopos is None else {
        k: np.asarray(v, dtype=bool)[ordem] for k, v in escopos.items()}
    out = {}
    for nome, sel in escopos.items():
        a, b, b0 = rc[sel], rb[sel], rb_nulo[sel]
        m = int(a.size)
        dif, dif0 = a - b, a - b0
        conc = int(np.count_nonzero(np.abs(dif) <= tol))
        out[nome] = {
            "n_com_openiris": m, "n_concordantes": conc,
            "fracao_concordante": conc / m if m else float("nan"),
            "fracao_concordante_nula": (int(np.count_nonzero(np.abs(dif0) <= tol)) / m) if m else float("nan"),
            "spearman": float(stats.spearmanr(a, b).statistic) if m > 2 else float("nan"),
            "mediana_dif_razao": float(np.median(dif)) if m else float("nan"),
            "mediana_abs_dif_razao": float(np.median(np.abs(dif))) if m else float("nan"),
            "mediana_abs_dif_razao_nula": float(np.median(np.abs(dif0))) if m else float("nan"),
        }
    return out


def sorteio_auditoria(image_ids: Sequence[str], n: int = 200) -> np.ndarray:
    """Definição 17(b): ``comum.gerador(16, 1).choice(5000, 200)`` sobre as imagens em ordem crescente de image_id.

    Devolve os image_id sorteados, em ordem crescente.
    """
    ids = np.sort(np.asarray(image_ids).astype(str))
    escolha = np.sort(comum.gerador(BLOCO, 1).choice(ids.size, min(int(n), ids.size), replace=False))
    return ids[escolha]


def folhas_auditoria(imagens: Sequence[np.ndarray], registros: Sequence[Mapping[str, Any]], destino: Path,
                     por_folha: int = 20, colunas: int = 5) -> list[Path]:
    """Definição 17(b): folhas PNG com os círculos da pupila e da íris e os dois discos de controle.

    Só são gravadas em ``artifacts/full/complementar/e1_oclusao/validacao_localizador/`` (fora do controle de versão,
    porque mostram olhos do CASIA); acompanha uma planilha CSV em branco para o autor marcar cada imagem. O módulo não lê
    essa planilha.
    """
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    folhas: list[Path] = []
    linhas_planilha = []
    for f0 in range(0, len(imagens), por_folha):
        bloco = list(range(f0, min(f0 + por_folha, len(imagens))))
        lin = int(math.ceil(len(bloco) / colunas))
        folha = np.full((lin * (LADO + 14), colunas * LADO, 3), 255, dtype=np.uint8)
        for pos, i in enumerate(bloco):
            img = cv2.cvtColor(np.asarray(imagens[i], dtype=np.uint8), cv2.COLOR_GRAY2BGR)
            r = registros[i]
            if _finito(r.get("cx")) and _finito(r.get("r_pupila")):
                c = (int(round(r["cx"])), int(round(r["cy"])))
                cv2.circle(img, c, max(1, int(round(r["r_pupila"]))), (0, 0, 255), 1)
                if _finito(r.get("r_iris")):
                    R = float(r["r_iris"])
                    cv2.circle(img, c, max(1, int(round(R))), (0, 200, 0), 1)
                    for u in centros_controle(r["cx"], r["cy"], R).values():
                        cv2.circle(img, (int(round(u[0])), int(round(u[1]))), max(1, int(round(R))), (255, 0, 0), 1)
            y, x = (pos // colunas) * (LADO + 14), (pos % colunas) * LADO
            folha[y:y + LADO, x:x + LADO] = img
            cv2.putText(folha, str(i + 1), (x + 2, y + LADO + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
            linhas_planilha.append({"numero": i + 1, "folha": len(folhas) + 1, "image_id": r.get("image_id", ""),
                                    "pupila_correta": "", "iris_correta": "", "controles_corretos": "", "observacao": ""})
        p = destino / f"folha_{len(folhas) + 1:02d}.png"
        cv2.imwrite(str(p), folha)
        folhas.append(p)
    common.write_csv(destino / "planilha_auditoria.csv", linhas_planilha,
                     ["numero", "folha", "image_id", "pupila_correta", "iris_correta", "controles_corretos", "observacao"])
    return folhas


# ============================================================================
# Definições 18 a 20: condições de oclusão
# ============================================================================

@dataclass(frozen=True)
class CondicaoOclusao:
    """Uma condição de oclusão (definição 19): a máscara M e o preenchimento."""

    nome: str
    familia: str
    forma: str                     # nenhuma, janela, quadrado ou disco
    tipo: str | None               # cob (M = região) ou man (M = conteúdo fora da região)
    preenchimento: str | None      # cinza ou desfoque
    parametros: dict = field(default_factory=dict, hash=False, compare=False)
    fator_raio: float | None = None
    lado_controle: str | None = None
    populacao: str = POP_AMOSTRA
    modelos: tuple[str, ...] = (CNN,)


def _sufixo_preenchimento(preench: str) -> str:
    return {"cinza": "c", "desfoque": "d"}[preench]


def condicoes_oclusao(p: Mapping[str, Any]) -> list[CondicaoOclusao]:
    """Definição 19: as 91 condições da CNN (25 delas também na ResNet50), na ordem da especificação."""
    o = p["oclusao"]
    ambos = (CNN, RESNET)
    out = [CondicaoOclusao("O00", "integra", "nenhuma", None, None, modelos=ambos)]
    n = int(o["grade"]["n"])
    jan = int(o["grade"]["janela_px"])
    for preench in o["grade"]["preenchimentos"]:
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                out.append(CondicaoOclusao(f"G_{_sufixo_preenchimento(preench)}_{i}{j}", "grade", "janela", "cob",
                                           preench, {"linha": i, "coluna": j, "y0": jan * (i - 1), "x0": jan * (j - 1),
                                                     "lado": jan}))
    for s in o["quadrado_central"]["lado_px"]:
        s = int(s)
        c0 = (LADO - s) // 2
        for tipo in ("cob", "man"):
            for preench in o["quadrado_central"]["preenchimentos"]:
                out.append(CondicaoOclusao(f"Q{s}_{tipo}_{_sufixo_preenchimento(preench)}", "quadrado_central",
                                           "quadrado", tipo, preench, {"lado": s, "x0": c0, "y0": c0}, modelos=ambos))
    for s in o["quadrado_central"]["lado_px"]:
        s = int(s)
        y0 = (LADO - s) // 2
        for tipo in ("cob", "man"):
            for lado, x0 in (("e", 0), ("d", LADO - s)):
                out.append(CondicaoOclusao(f"QS{lado}{s}_{tipo}_c", "controle_quadrado", "quadrado", tipo, "cinza",
                                           {"lado": s, "x0": x0, "y0": y0}, lado_controle={"e": "esq", "d": "dir"}[lado]))
    for tipo in ("cob", "man"):
        for preench in o["disco_iris"]["preenchimentos"]:
            out.append(CondicaoOclusao(f"R_{tipo}_{_sufixo_preenchimento(preench)}", "disco_iris", "disco", tipo, preench,
                                       fator_raio=1.0, populacao=POP_REGIOES, modelos=ambos))
    for k in o["disco_iris"]["sensibilidade_fator_raio"]:
        rotulo = {0.8: "R08", 1.25: "R125"}[float(k)]
        for tipo in ("cob", "man"):
            out.append(CondicaoOclusao(f"{rotulo}_{tipo}_c", "disco_iris_sensibilidade", "disco", tipo, "cinza",
                                       fator_raio=float(k), populacao=POP_REGIOES))
    for lado in ("e", "d"):
        for tipo in ("cob", "man"):
            for preench in o["controle_disco"]["preenchimentos"]:
                out.append(CondicaoOclusao(f"RS{lado}_{tipo}_{_sufixo_preenchimento(preench)}", "controle_disco", "disco",
                                           tipo, preench, fator_raio=1.0, lado_controle={"e": "esq", "d": "dir"}[lado],
                                           populacao=POP_REGIOES, modelos=ambos))
    n_cnn = sum(CNN in c.modelos for c in out)
    n_res = sum(RESNET in c.modelos for c in out)
    if n_cnn != int(o["n_condicoes_cnn"]) or n_res != int(o["n_condicoes_resnet50"]):
        raise comum.ErroComplementar(f"a grade de oclusão tem {n_cnn}/{n_res} condições, e a especificação fixa "
                                     f"{o['n_condicoes_cnn']}/{o['n_condicoes_resnet50']}")
    return out


def mascara_condicao(cond: CondicaoOclusao, caixa: Sequence[int], loc: Mapping[str, Any] | None = None) -> np.ndarray:
    """Definição 19: M, o conjunto de pixels de conteúdo alterados pela condição (as faixas nunca mudam)."""
    cont = mascara_conteudo(caixa)
    if cond.forma == "nenhuma":
        return np.zeros_like(cont)
    if cond.forma in ("janela", "quadrado"):
        q = np.zeros_like(cont)
        x0, y0, s = int(cond.parametros["x0"]), int(cond.parametros["y0"]), int(cond.parametros["lado"])
        q[y0:y0 + s, x0:x0 + s] = True
    elif cond.forma == "disco":
        if loc is None:
            raise comum.ErroComplementar(f"{cond.nome}: a máscara do disco exige o localizador")
        R = float(loc["r_iris"])
        centro = (float(loc["cx"]), float(loc["cy"]))
        if cond.lado_controle is not None:
            centro = centros_controle(centro[0], centro[1], R)[cond.lado_controle]
        q = disco(centro[0], centro[1], float(cond.fator_raio) * R)
    else:
        raise ValueError(cond.forma)
    return (q & cont) if cond.tipo == "cob" else (cont & ~q)


def sobreposicao_quadrado(s: int, x0_controle: int) -> float:
    """Definição 19: fração do quadrado de controle sobreposta ao central (fixa; 25%, 58,5% e 79,0%/78,1%)."""
    c0 = (LADO - int(s)) // 2
    inter = max(0, min(c0 + s, x0_controle + s) - max(c0, x0_controle))
    return inter / float(s)


def aplicar_preenchimento(img: np.ndarray, M: np.ndarray, preenchimento: str, g: int, borrada: np.ndarray | None
                          ) -> np.ndarray:
    """Definição 18: pixels de M recebem o cinza médio g ou o valor da imagem borrada (bordas abruptas)."""
    out = np.array(img, dtype=np.uint8, copy=True)
    if preenchimento == "cinza":
        out[M] = np.uint8(g)
    elif preenchimento == "desfoque":
        out[M] = borrada[M]
    else:
        raise ValueError(preenchimento)
    return out


def imagens_condicao(cond: CondicaoOclusao, imagens: np.ndarray, caixa: Sequence[int], cinzas: np.ndarray,
                     borradas: np.ndarray | None, locs: Sequence[Mapping[str, Any]] | None = None
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Definição 20: a condição aplicada a cada imagem com a sua máscara. Devolve ``(imagens, área de M por imagem)``."""
    out = np.empty_like(imagens)
    areas = np.empty(imagens.shape[0], dtype=np.int64)
    fixa = None if cond.forma == "disco" else mascara_condicao(cond, caixa)
    for i in range(imagens.shape[0]):
        M = fixa if fixa is not None else mascara_condicao(cond, caixa, locs[i])
        areas[i] = int(M.sum())
        if cond.forma == "nenhuma":
            out[i] = imagens[i]
        else:
            out[i] = aplicar_preenchimento(imagens[i], M, cond.preenchimento,
                                           int(cinzas[i]), None if borradas is None else borradas[i])
    return out, areas


# ============================================================================
# Definições 25 a 27: robustez a perturbações da sonda
# ============================================================================

@dataclass(frozen=True)
class CondicaoRobustez:
    nome: str
    familia: str
    nivel: float
    dentro_do_aumento: bool


FAMILIAS_ROBUSTEZ = ("rotacao", "translacao_x", "translacao_y", "escala", "desfoque", "ruido", "brilho", "contraste",
                     "jpeg", "faixa_superior")
FAMILIA_LIMPA = "limpa"


def _nome_nivel(v: float) -> str:
    return f"{float(v):g}"


def _nivel_txt(v: float) -> str:
    """Nível no texto do relatório, com vírgula decimal."""
    return _nome_nivel(v).replace(".", ",")


def condicoes_robustez(p: Mapping[str, Any]) -> list[CondicaoRobustez]:
    """Definição 26: as 44 condições da robustez (sem a limpa ``P00``), com a marca "dentro do aumento"."""
    r = p["robustez"]
    fx = r["faixas_do_aumento_de_treino"]
    niveis = {
        "rotacao": (r["rotacao_graus"], lambda v: abs(v) <= float(fx["rotacao_max_graus"])),
        "translacao_x": (r["translacao_x_px"], lambda v: abs(v) <= float(fx["translacao_max_px"])),
        "translacao_y": (r["translacao_y_px"], lambda v: abs(v) <= float(fx["translacao_max_px"])),
        "escala": (r["escala"], lambda v: float(fx["escala"][0]) <= v <= float(fx["escala"][1])),
        "desfoque": (r["desfoque_sigma_px"], lambda v: v <= float(fx["desfoque_sigma_max_px"])),
        "ruido": (r["ruido_sigma"], lambda v: v <= float(fx["ruido_sigma_max"])),
        "brilho": (r["brilho"], lambda v: abs(v) <= float(fx["brilho_max"])),
        "contraste": (r["contraste"], lambda v: float(fx["contraste"][0]) <= v <= float(fx["contraste"][1])),
        "jpeg": (r["jpeg_qualidade"], lambda v: False),
        "faixa_superior": (r["faixa_superior_fracao"], lambda v: False),
    }
    out = [CondicaoRobustez(f"{fam}_{_nome_nivel(v)}", fam, float(v), bool(dentro(float(v))))
           for fam, (vals, dentro) in niveis.items() for v in vals]
    if len(out) != int(r["n_condicoes"]):
        raise comum.ErroComplementar(f"a grade da robustez tem {len(out)} condições, e a especificação fixa {r['n_condicoes']}")
    linhas = [int(math.floor(float(f) * 112 + 0.5)) for f in r["faixa_superior_fracao"]]
    if linhas != [int(x) for x in r["faixa_superior_linhas"]]:
        raise comum.ErroComplementar(f"faixa superior: {linhas} linhas, e a especificação fixa {r['faixa_superior_linhas']}")
    return out


def campo_ruido(linha_cache: int, forma: tuple[int, int] = (112, 150)) -> np.ndarray:
    """Definição 27: z = ``comum.gerador(16, 5, r).standard_normal((112, 150), float32)``, um por imagem e o mesmo em
    todos os níveis e nos dois modelos."""
    return comum.gerador(BLOCO, 5, int(linha_cache)).standard_normal(forma, dtype=np.float32)


def perturbar(img: np.ndarray, caixa: Sequence[int], cond: CondicaoRobustez, linha_cache: int | None = None) -> np.ndarray:
    """Definição 27: uma única perturbação no conteúdo (float32), seguida de corte e arredondamento (item 5).

    Rotação e escala por ``getRotationMatrix2D`` em torno do centro do conteúdo; translação inteira; as três com
    ``warpAffine`` (``INTER_LINEAR``, ``BORDER_REFLECT_101``); desfoque pelo item 8; brilho x + 255·b; contraste
    (x − μ)·c + μ; ruído x + 255·σ·z; JPEG por ``imencode``/``imdecode``; faixa superior em cinza médio.
    """
    C8 = np.ascontiguousarray(conteudo(img, caixa), dtype=np.uint8)
    H, W = C8.shape
    x = C8.astype(np.float32)
    fam, v = cond.familia, float(cond.nivel)
    if fam in ("rotacao", "escala", "translacao_x", "translacao_y"):
        if fam == "rotacao":
            A = cv2.getRotationMatrix2D(((W - 1) / 2.0, (H - 1) / 2.0), v, 1.0)
        elif fam == "escala":
            A = cv2.getRotationMatrix2D(((W - 1) / 2.0, (H - 1) / 2.0), 0.0, v)
        elif fam == "translacao_x":
            A = np.array([[1.0, 0.0, v], [0.0, 1.0, 0.0]], dtype=np.float64)
        else:
            A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, v]], dtype=np.float64)
        y = cv2.warpAffine(x, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    elif fam == "desfoque":
        y = desfoque_gaussiano(x, v)
    elif fam == "ruido":
        if linha_cache is None:
            raise comum.ErroComplementar("o ruído exige a linha do cache da imagem")
        y = x + 255.0 * v * campo_ruido(linha_cache, (H, W))
    elif fam == "brilho":
        y = x + 255.0 * v
    elif fam == "contraste":
        mu = float(np.mean(x, dtype=np.float64))
        y = (x - mu) * v + mu
    elif fam == "jpeg":
        ok, buf = cv2.imencode(".jpg", C8, [cv2.IMWRITE_JPEG_QUALITY, int(v)])
        if not ok:
            raise comum.ErroComplementar("falha do cv2.imencode")
        y = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    elif fam == "faixa_superior":
        n = int(math.floor(v * H + 0.5))
        y = x.copy()
        y[:n] = float(cinza_medio(img, caixa))
    else:
        raise ValueError(fam)
    return com_conteudo(img, caixa, quantizar(y))


# ============================================================================
# Definições 29 a 31: geometria casada, fotometria e AdaBN
# ============================================================================

def tamanho_reduzido(f: float, w: int = 150, h: int = 131) -> tuple[int, int]:
    """Definição 29: lados ⌊150f + 0,5⌋ × ⌊131f + 0,5⌋ (60×52, 75×66 e 90×79)."""
    return int(math.floor(w * float(f) + 0.5)), int(math.floor(h * float(f) + 0.5))


def reduzir(img: np.ndarray, caixa: Sequence[int], f: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Definição 29 (G1 a G3): conteúdo reduzido por ``INTER_AREA`` e centrado num quadro 150×150 de 255.

    O conteúdo vai em float32 ao ``cv2.resize`` e volta a uint8 por ``numpy.rint`` (item 5). Devolve o quadro e a nova
    caixa ``(x0, y0, x1, y1)`` do conteúdo reduzido.
    """
    C = conteudo(img, caixa).astype(np.float32)
    H, W = C.shape
    w, h = tamanho_reduzido(f, W, H)
    R = quantizar(cv2.resize(C, (w, h), interpolation=cv2.INTER_AREA))
    out = np.full((LADO, LADO), 255, dtype=np.uint8)
    ox, oy = (LADO - w) // 2, (LADO - h) // 2
    out[oy:oy + h, ox:ox + w] = R
    return out, (ox, oy, ox + w, oy + h)


def moldura_cinza(img_reduzida: np.ndarray, caixa_reduzida: Sequence[int], linhas: Sequence[int]) -> np.ndarray:
    """Definição 29 (G4): as linhas 19 a 130 fora do conteúdo reduzido recebem o cinza médio dele (arredondado)."""
    g = cinza_medio(img_reduzida, caixa_reduzida)
    out = np.full((LADO, LADO), 255, dtype=np.uint8)
    out[int(linhas[0]):int(linhas[1]) + 1, :] = np.uint8(g)
    x0, y0, x1, y1 = caixa_reduzida
    out[y0:y1, x0:x1] = img_reduzida[y0:y1, x0:x1]
    return out


def media_desvio(imagens: Any, linhas: Sequence[int], indices: Sequence[int] | None = None, lote: int = 256
                 ) -> tuple[float, float, int]:
    """Definição 29 (G5): média e desvio padrão populacional (ddof = 0, acumulação em float64) dos pixels de conteúdo.

    ``linhas`` = (primeira, última) linha de conteúdo, inclusive. Duas passadas em blocos (média, depois soma dos
    quadrados dos desvios). Devolve ``(μ, σ, número de pixels)``.
    """
    idx = np.arange(imagens.shape[0]) if indices is None else np.asarray(indices, dtype=np.int64)
    a, b = int(linhas[0]), int(linhas[1]) + 1
    soma, n = 0.0, 0
    for i in range(0, idx.size, lote):
        bloco = np.asarray(imagens[idx[i:i + lote]])[:, a:b, :]
        soma += float(np.sum(bloco, dtype=np.float64))
        n += int(bloco.size)
    mu = soma / n
    ssd = 0.0
    for i in range(0, idx.size, lote):
        bloco = np.asarray(imagens[idx[i:i + lote]])[:, a:b, :].astype(np.float64)
        ssd += float(np.sum((bloco - mu) ** 2))
    return mu, math.sqrt(ssd / n), n


def fotometria(img: np.ndarray, caixa: Sequence[int], mu_o: float, sd_o: float, mu_t: float, sd_t: float) -> np.ndarray:
    """Definição 29 (G5): x' = (x − μ_I)·(σ_T/σ_I) + μ_T nos pixels de conteúdo, seguida de corte e arredondamento."""
    x = conteudo(img, caixa).astype(np.float64)
    return com_conteudo(img, caixa, quantizar((x - mu_o) * (sd_t / sd_o) + mu_t))


def combinar_chan(acc: tuple[int, np.ndarray, np.ndarray] | None, n_b: int, media_b: np.ndarray, M2_b: np.ndarray
                  ) -> tuple[int, np.ndarray, np.ndarray]:
    """Definição 30: combinação de (n, média, soma dos quadrados dos desvios) de dois lotes (Chan et al.), em float64."""
    media_b = np.asarray(media_b, dtype=np.float64)
    M2_b = np.asarray(M2_b, dtype=np.float64)
    if acc is None or acc[0] == 0:
        return int(n_b), media_b.copy(), M2_b.copy()
    n_a, media_a, M2_a = acc
    n = n_a + int(n_b)
    delta = media_b - media_a
    media = media_a + delta * (n_b / n)
    M2 = M2_a + M2_b + delta * delta * (n_a * n_b / n)
    return n, media, M2


def estatisticas_lote(a: np.ndarray, sub: int = 262_144) -> tuple[int, np.ndarray, np.ndarray]:
    """Definição 30: média e soma dos quadrados dos desvios de um lote, por canal, sobre o lote e as dimensões espaciais.

    Duas passadas em float64 dentro do lote (em fatias de linhas, para limitar a memória).
    """
    x = np.asarray(a).reshape(-1, np.asarray(a).shape[-1])
    n = x.shape[0]
    soma = np.zeros(x.shape[1])
    for i in range(0, n, sub):
        soma += x[i:i + sub].sum(axis=0, dtype=np.float64)
    media = soma / n
    M2 = np.zeros(x.shape[1])
    for i in range(0, n, sub):
        d = x[i:i + sub].astype(np.float64) - media
        M2 += np.einsum("ij,ij->j", d, d)
    return n, media, M2


def camadas_bn(modelo) -> list[str]:
    """Nomes das camadas ``BatchNormalization`` do modelo, em ordem topológica."""
    import keras

    return [l.name for l in modelo.layers if isinstance(l, keras.layers.BatchNormalization)]


def adabn(modelo, imagens: np.ndarray, camadas: Sequence[str], lote: int = 64, verificar_clone: Callable | None = None):
    """Definição 30: AdaBN numa cópia em memória do modelo de inferência.

    ``keras.models.clone_model`` + ``set_weights``; para cada camada BN, em ordem, a sua entrada é calculada sobre todas
    as imagens da condição (submodelo, ``training=False``, lotes de 64, camadas anteriores já atualizadas); média e
    variância populacional por canal (Chan, float64) viram float32 e substituem ``moving_mean`` e ``moving_variance``.
    Ganho, viés e ε não mudam. ``verificar_clone(clone)`` é chamado antes de qualquer mudança (controle 11). Devolve
    ``(clone, estatísticas por camada)``.
    """
    import keras
    import tensorflow as tf

    from irisauth.data.preprocess import to_model_input

    clone = keras.models.clone_model(modelo)
    clone.set_weights(modelo.get_weights())
    if verificar_clone is not None:
        verificar_clone(clone)
    resumo = {}
    for nome in camadas:
        camada = clone.get_layer(nome)
        sub = keras.Model(clone.inputs, camada.input)
        fn = tf.function(lambda b, _s=sub: _s(b, training=False),
                         input_signature=[tf.TensorSpec([None, *clone.input_shape[1:]], tf.float32)],
                         reduce_retracing=True)
        acc = None
        for ini in range(0, imagens.shape[0], int(lote)):
            a = np.asarray(fn(to_model_input(np.asarray(imagens[ini:ini + int(lote)]))))
            acc = combinar_chan(acc, *estatisticas_lote(a))
        n, media, M2 = acc
        var = M2 / n
        camada.moving_mean.assign(media.astype(np.float32))
        camada.moving_variance.assign(var.astype(np.float32))
        resumo[nome] = {"n_valores_por_canal": int(n), "canais": int(media.size)}
    return clone, resumo


def fracao_recuperada(eer_g0: float, eer_x: float, eer_t: float) -> float:
    """Definição 31: F_x = (EER_G0 − EER_x)/(EER_G0 − EER_T); NaN se o denominador é zero."""
    den = float(eer_g0) - float(eer_t)
    return (float(eer_g0) - float(eer_x)) / den if den != 0 else float("nan")


# ============================================================================
# Definição 32: modelo da última época
# ============================================================================

def modelo_ultima_epoca(cfg, meta: Mapping[str, Any], pesos: Path, classes: int, escala: float, margem: float):
    """Definição 32: ``build_models(spec, 1440, scale=30, margin=0.5)`` com ``trainer.load_weights(last.weights.h5)``.

    A ``ModelSpec`` vem de ``model_spec_from_config(cfg)`` e tem de ser igual a ``model_meta.json: model``; o otimizador
    não é restaurado e o aviso "Skipping variable loading for optimizer" é silenciado. Devolve o modelo de inferência.
    """
    from irisauth.models.backbone import build_models
    from irisauth.models.modelspec import model_spec_from_config

    spec = model_spec_from_config(cfg)
    if spec.to_dict() != dict(meta["model"]):
        raise comum.ErroComplementar("model_spec_from_config(cfg) difere de model_meta.json: model (definição 32)")
    trainer, inference, _ = build_models(spec, int(classes), scale=float(escala), margin=float(margem))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
        trainer.load_weights(str(pesos))
    return inference


def nomes_e_formatos(modelo) -> list[tuple[str, tuple[int, ...]]]:
    return [(str(getattr(v, "path", v.name)), tuple(int(d) for d in v.shape)) for v in modelo.weights]


def remontar_arquitetura(cfg, meta: Mapping[str, Any], carregado, classes: int, escala: float, margem: float, ex=None):
    """Controle 9: o modelo de inferência de ``build_models`` recebe, por ``set_weights``, os pesos de ``model.keras``.

    Nomes e formatos são conferidos na mesma ordem antes (``ex.controle``, que para a execução se divergirem).
    Devolve o modelo remontado.
    """
    from irisauth.models.backbone import build_models
    from irisauth.models.modelspec import model_spec_from_config

    spec = model_spec_from_config(cfg)
    if spec.to_dict() != dict(meta["model"]):
        raise comum.ErroComplementar("model_spec_from_config(cfg) difere de model_meta.json: model (definição 32)")
    _, inference, _ = build_models(spec, int(classes), scale=float(escala), margin=float(margem))
    iguais = nomes_e_formatos(inference) == nomes_e_formatos(carregado)
    if ex is not None:
        ex.controle("C9: nomes e formatos dos pesos remontados iguais aos de model.keras, na mesma ordem", iguais, True,
                    fonte="model.keras")
    elif not iguais:
        raise comum.ControleDeRegressaoFalhou("controle 9: nomes ou formatos dos pesos remontados diferem de model.keras")
    inference.set_weights(carregado.get_weights())
    return inference


# ============================================================================
# Definições 22 a 24 e 33: incerteza, categorias, contrastes, agregação e mapas
# ============================================================================

def categoria(l: Any, u: Any) -> str | None:
    """Leitura prevista: "acima" (IC inteiramente acima de zero), "abaixo" (inteiramente abaixo) ou "inclui_zero"."""
    if not (_finito(l) and _finito(u)):
        return None
    if float(l) > 0:
        return "acima"
    if float(u) < 0:
        return "abaixo"
    return "inclui_zero"


def ic(reps: np.ndarray, nivel: float = 0.95) -> tuple[float, float]:
    """IC percentil de 95% das réplicas (``percentile_ci``, que ignora réplicas NaN)."""
    return bootstrap.percentile_ci(np.asarray(reps, dtype=np.float64), nivel)


@dataclass
class Valor:
    """Uma grandeza: estimativa pontual e réplicas (NaN onde a réplica não existe)."""

    ponto: float
    reps: np.ndarray

    def __sub__(self, outro: "Valor") -> "Valor":
        return Valor(self.ponto - outro.ponto, self.reps - outro.reps)

    def __add__(self, outro: "Valor") -> "Valor":
        return Valor(self.ponto + outro.ponto, self.reps + outro.reps)

    def escalar(self, k: float) -> "Valor":
        return Valor(self.ponto * k, self.reps * k)


def agregar(valores: Sequence[Valor]) -> Valor:
    """Definição 33 e incerteza: o agregado é a média dos folds; a réplica b é a média das réplicas b (``aggregate_folds``)."""
    return Valor(float(np.mean([v.ponto for v in valores])), np.vstack([v.reps for v in valores]).mean(axis=0))


CONTRASTES = ("K1", "K2", "K3", "K4", "K5", "K5_08", "K5_125")
DEF_CONTRASTES = {"K1": ("R_cob_c", "cob_c"), "K2": ("R_cob_d", "cob_d"), "K3": ("R_man_c", "man_c"),
                  "K4": ("R_man_d", "man_d")}


def contrastes_regiao(v: Mapping[str, Valor], modelo: str) -> dict[str, Valor]:
    """Definição 22: K1 a K5 (e K5_08, K5_125 na CNN) e os auxiliares por lado; RS_x = ½(RSe_x + RSd_x) réplica a réplica.

    ``v``: grandeza (uma métrica) por condição.
    """
    out: dict[str, Valor] = {}
    for k, (cond, x) in DEF_CONTRASTES.items():
        rs = (v[f"RSe_{x}"] + v[f"RSd_{x}"]).escalar(0.5)
        out[k] = v[cond] - rs
        out[f"{k}_esq"] = v[cond] - v[f"RSe_{x}"]
        out[f"{k}_dir"] = v[cond] - v[f"RSd_{x}"]
    out["K5"] = v["R_man_c"] - v["R_cob_c"]
    if modelo == CNN:
        out["K5_08"] = v["R08_man_c"] - v["R08_cob_c"]
        out["K5_125"] = v["R125_man_c"] - v["R125_cob_c"]
    return out


def mapa_pupila(dx: np.ndarray, dy: np.ndarray, d: np.ndarray, bordas_x: Sequence[float], bordas_y: Sequence[float],
                passo: float, n_min: int) -> dict[str, Any]:
    """Definição 24: média simples do deslocamento por classe de 10 px de (dx, dy), semiaberta [a, a + 10) com a última
    fechada; desvios fora das bordas são descartados e contados; classes com menos de ``n_min`` entradas ficam em branco.
    """
    dx, dy, d = (np.asarray(a, dtype=np.float64) for a in (dx, dy, d))
    x0, x1 = float(bordas_x[0]), float(bordas_x[1])
    y0, y1 = float(bordas_y[0]), float(bordas_y[1])
    nx, ny = int(round((x1 - x0) / passo)), int(round((y1 - y0) / passo))
    dentro = (dx >= x0) & (dx <= x1) & (dy >= y0) & (dy <= y1)
    ix = np.minimum(np.floor((dx[dentro] - x0) / passo).astype(np.int64), nx - 1)
    iy = np.minimum(np.floor((dy[dentro] - y0) / passo).astype(np.int64), ny - 1)
    n = np.zeros((ny, nx), dtype=np.int64)
    s = np.zeros((ny, nx))
    np.add.at(n, (iy, ix), 1)
    np.add.at(s, (iy, ix), d[dentro])
    with np.errstate(invalid="ignore", divide="ignore"):
        media = np.where(n >= int(n_min), s / np.maximum(n, 1), np.nan)
    return {"n": n, "media": media, "descartadas": int(np.count_nonzero(~dentro)),
            "centros_x": x0 + passo * (np.arange(nx) + 0.5), "centros_y": y0 + passo * (np.arange(ny) + 0.5)}


def janelas_mapa_pupila(linhas: Sequence[int], n: int = 5, lado: int = 30) -> list[tuple[int, int, float, float]]:
    """Definição 24: janelas das linhas 2 a 4 da grade e o centro (30(j−1) + 14,5; 30(i−1) + 14,5)."""
    return [(i, j, lado * (j - 1) + (lado - 1) / 2.0, lado * (i - 1) + (lado - 1) / 2.0)
            for i in linhas for j in range(1, n + 1)]


def janela_contem(i: int, j: int, x: float, y: float, lado: int = 30) -> bool:
    """Leitura 5: a janela (i, j) contém o ponto, com os limites incluídos."""
    return lado * (j - 1) <= x <= lado * j - 1 and lado * (i - 1) <= y <= lado * i - 1


# ============================================================================
# Resultados parciais (dependência 7)
# ============================================================================

def dir_parcial(dir_artefatos: Path, parte: str, modelo: str, fold: int, familias: Sequence[str] | None = None) -> Path:
    """``<artefatos>/parciais/<parte>/<modelo>/fold<K>/`` (com ``familias_<a>+<b>`` se a robustez foi dividida)."""
    # DESVIO DA ESPECIFICAÇÃO: o molde parciais/<parte>/<modelo>/fold<K>/ (dependência 7) não prevê parte sem modelo
    # nem a robustez dividida por família (definição 11). O localizador usa o modelo "sem_modelo"; um processo da
    # robustez dividida grava em fold<K>/familias_<a>+<b>/, e a consolidação junta as famílias e exige todas.
    p = Path(dir_artefatos) / "parciais" / parte / modelo / f"fold{int(fold)}"
    return p / ("familias_" + "+".join(familias)) if familias else p


class ExecucaoParte(comum.Execucao):
    """Execução de uma parte (dependência 7): a procedência vai para ``parciais/<parte>/<modelo>/fold<K>/``.

    ``Execucao`` grava um único ``PROCEDENCIA.json`` na pasta do módulo; aqui a gravação (inclusive a de um controle
    que falha) é redirecionada para a pasta parcial do processo, e só a parte ``consolidar`` grava a procedência na
    pasta do bloco em ``results/``.
    """

    def __init__(self, cfg, parametros: Mapping[str, Any], rascunho: Path | None, parte: str, modelo: str, fold: int,
                 familias: Sequence[str] | None = None) -> None:
        super().__init__(cfg, MODULO, parametros=parametros, rascunho=rascunho)
        self.parte, self.modelo, self.fold = parte, modelo, int(fold)
        self.familias = list(familias) if familias else None
        self.dir_parcial = dir_parcial(self.dir_artefatos, parte, modelo, fold, self.familias)
        self.dir_parcial.mkdir(parents=True, exist_ok=True)
        #: Conferência chamada por :func:`gravar_resultados` antes de gravar as réplicas (o controle 12), para que um
        #: controle reprovado pare o processo sem gravar número novo.
        self.antes_de_gravar: Callable[[], None] | None = None

    def anotar_artefato(self, p: Path) -> None:
        rel = str(Path(p).resolve().relative_to(self.dir_artefatos.resolve()))
        if rel not in self._saidas:
            self._saidas.append(rel)

    def _gravar_procedencia(self, concluida: bool, resumo: Any = None) -> Path:
        principal = self.dir_saida
        self.dir_saida = self.dir_parcial
        try:
            return super()._gravar_procedencia(concluida, resumo)
        finally:
            self.dir_saida = principal


def gravar_resultados(ex: ExecucaoParte, resultados: Mapping[tuple[str, str, str], tuple[float, np.ndarray]],
                      info: Mapping[str, Any], extras: Mapping[str, np.ndarray] | None = None) -> Path:
    """Grava as réplicas de um processo em ``resultados.npz`` (chaves população|condição|grandeza) na pasta parcial.

    Antes de gravar, chama ``ex.antes_de_gravar`` (o controle 12, quando há modelo): se ele falha, nada é gravado.
    """
    if getattr(ex, "antes_de_gravar", None) is not None:
        ex.antes_de_gravar()
    chaves = list(resultados)
    R = max([np.asarray(r).size for _, r in resultados.values()] + [1])
    pontos = np.array([float(resultados[k][0]) for k in chaves], dtype=np.float64)
    reps = np.full((len(chaves), R), np.nan)
    for i, k in enumerate(chaves):
        r = np.asarray(resultados[k][1], dtype=np.float64).ravel()
        if r.size:
            reps[i, : r.size] = r
    p = ex.dir_parcial / "resultados.npz"
    carga = {"chaves": np.asarray(json.dumps([list(k) for k in chaves], ensure_ascii=False)), "pontos": pontos,
             "replicas": reps, "info": np.asarray(json.dumps(common.to_jsonable(info), ensure_ascii=False))}
    for k, v in (extras or {}).items():
        carga[f"extra_{k}"] = np.asarray(v)
    tmp = p.with_name("resultados.tmp.npz")
    np.savez_compressed(tmp, **carga)
    tmp.replace(p)
    ex.anotar_artefato(p)
    return p


def ler_resultados(path: Path) -> tuple[dict[tuple[str, str, str], Valor], dict, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as d:
        chaves = [tuple(k) for k in json.loads(str(d["chaves"]))]
        pontos, reps = d["pontos"], d["replicas"]
        info = json.loads(str(d["info"]))
        extras = {k[len("extra_"):]: d[k] for k in d.files if k.startswith("extra_")}
        return {k: Valor(float(pontos[i]), reps[i].copy()) for i, k in enumerate(chaves)}, info, extras


def estado_parcial(pasta: Path) -> tuple[bool, str]:
    """Definição 11: a procedência parcial existe, está concluída e não tem controle reprovado?"""
    proc = Path(pasta) / "PROCEDENCIA.json"
    if not proc.is_file():
        return False, f"procedência parcial ausente: {proc}"
    dados = json.loads(proc.read_text(encoding="utf-8"))
    if not dados.get("concluida"):
        return False, f"procedência parcial não concluída: {proc}"
    falhos = [c["nome"] for c in dados.get("controles_de_regressao", []) if not c.get("ok")]
    if falhos:
        return False, f"procedência parcial com controle reprovado ({falhos[0]}): {proc}"
    return True, ""


def exigir_parcial(ex: comum.Execucao, parte: str, modelo: str, fold: int, familias: Sequence[str] | None = None) -> Path:
    """Definição 11: para se a parte anterior do modelo e fold não existe, não terminou ou tem controle reprovado."""
    pasta = dir_parcial(ex.dir_artefatos, parte, modelo, fold, familias)
    ok, motivo = estado_parcial(pasta)
    if not ok:
        raise comum.ErroComplementar(f"a parte {parte} ({modelo}, fold {fold}) tem de rodar antes: {motivo}")
    ex.entrada(pasta / "PROCEDENCIA.json")
    return pasta


# ============================================================================
# Contexto de um processo (entradas, controles 1, 5, 7 e 12, inferência)
# ============================================================================

def preparar_ambiente_tf(p: Mapping[str, Any]) -> None:
    """Dependência 2: ``TF_NUM_INTRAOP_THREADS``, ``TF_NUM_INTEROP_THREADS`` e ``OMP_NUM_THREADS`` antes do TensorFlow."""
    if "tensorflow" in sys.modules:
        raise comum.ErroComplementar("o TensorFlow já foi importado: as threads da dependência 2 não seriam aplicadas")
    for k, v in p["execucao"]["variaveis_antes_do_tensorflow"].items():
        os.environ[str(k)] = str(v)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def configurar_tf(cfg, p: Mapping[str, Any]) -> dict[str, Any]:
    """Dependência 2 e definição 4: TensorFlow só em CPU, com 4 threads intra-op e 1 inter-op, conferidas.

    DESVIO DA ESPECIFICAÇÃO: as variáveis ``TF_NUM_INTRAOP_THREADS``/``TF_NUM_INTEROP_THREADS`` sozinhas não mudam o
    que ``tf.config.threading.get_intra_op_parallelism_threads()`` devolve (0 no TensorFlow 2.19.1 instalado, conferido
    em 19/11/2026), e a conferência da dependência 2 falharia sempre. Os mesmos valores são, por isso, também fixados
    por ``tf.config.threading.set_intra_op_parallelism_threads(4)`` e ``set_inter_op_parallelism_threads(1)`` antes de
    qualquer operação do TensorFlow; a conferência e a gravação dos dois valores ficam como na especificação.
    """
    import tensorflow as tf

    from irisauth.config import configure_tensorflow

    ex_ = p["execucao"]
    tf.config.threading.set_intra_op_parallelism_threads(int(ex_["tf_threads_intra"]))
    tf.config.threading.set_inter_op_parallelism_threads(int(ex_["tf_threads_inter"]))
    info = configure_tensorflow(cfg, device=str(ex_["dispositivo"]))
    info["intra_op"] = int(tf.config.threading.get_intra_op_parallelism_threads())
    info["inter_op"] = int(tf.config.threading.get_inter_op_parallelism_threads())
    info["variaveis"] = {k: os.environ.get(k) for k in ex_["variaveis_antes_do_tensorflow"]}
    return info


class Contexto:
    """Um processo de uma parte: entradas registradas, controles comuns e inferência."""

    def __init__(self, ex: ExecucaoParte, p: Mapping[str, Any], n_rascunho: int | None = None) -> None:
        self.ex, self.p, self.cfg = ex, p, ex.cfg
        self.parte, self.modelo, self.fold = ex.parte, ex.modelo, ex.fold
        self.n_rascunho = n_rascunho
        self.n_boot = int(p["bootstrap"]["n_boot"])
        self.nivel = float(p["bootstrap"]["nivel"])
        self.raiz = Path(self.cfg.project_root)
        self._caches: dict[str, tuple] = {}
        self._pares: dict[str, Any] = {}
        self._embedder = None
        self.tf_info: dict[str, Any] | None = None
        self._sha_inicio: dict[str, str] = {}
        self.integridade_conferida = False
        self.nao_conferidos: list[str] = []

    # -- modelos ---------------------------------------------------------------------------------------------------
    def dir_modelo(self, modelo: str | None = None) -> Path:
        m = modelo or self.modelo
        return self.raiz / self.p["modelos"][m]["dir"] / f"fold{self.fold}"

    def meta_modelo(self, modelo: str | None = None) -> dict:
        return self.ex.json_entrada(self.dir_modelo(modelo) / "model_meta.json")

    def limiares(self, modelo: str | None = None) -> dict[str, float]:
        """Definição 2: limiares de validação gravados no ``model_meta.json`` do próprio modelo."""
        th = self.meta_modelo(modelo)["thresholds"]
        return {k: float(th[k]) for k in self.p["metricas"]["limiares_validacao"]}

    def arquivos_integridade(self) -> list[Path]:
        d = self.dir_modelo()
        arqs = [d / "model.keras", d / "model_meta.json"]
        if self.parte == "ultima_epoca":
            arqs.append(d / "trainer_state" / "last.weights.h5")
        return arqs

    def registrar_integridade_inicio(self) -> None:
        """Controle 12 (início): SHA-256 de ``model.keras``, ``model_meta.json`` e ``last.weights.h5`` usados."""
        for a in self.arquivos_integridade():
            self._sha_inicio[str(a)] = comum.sha256_arquivo(self.ex.entrada(a))

    def conferir_integridade_fim(self) -> None:
        """Controle 12 (fim): os mesmos SHA-256 ao fim da execução."""
        for a, sha in self._sha_inicio.items():
            self.ex.controle(f"C12: {Path(a).relative_to(self.raiz)} inalterado", comum.sha256_arquivo(Path(a)), sha,
                             fonte="SHA-256 no início do processo")
        self.integridade_conferida = True

    def embedder(self):
        """Definição 4: o modelo do fold por ``load_embedder`` (confere ``fold`` e SHA-256), em CPU, lotes de 64."""
        if self._embedder is None:
            from irisauth.models.embedder import load_embedder

            if self.tf_info is None:
                self.tf_info = configurar_tf(self.cfg, self.p)
            e = self.p["execucao"]
            self.ex.controle("dep. 2: threads intra-op do TensorFlow", self.tf_info["intra_op"], int(e["tf_threads_intra"]),
                             fonte="especificação C16, dependência 2")
            self.ex.controle("dep. 2: threads inter-op do TensorFlow", self.tf_info["inter_op"], int(e["tf_threads_inter"]),
                             fonte="especificação C16, dependência 2")
            self.ex.controle("def. 4: dispositivo", self.tf_info["device"], str(e["dispositivo"]), fonte="definição 4")
            self._embedder = load_embedder(self.dir_modelo(), batch_size=int(e["lote_inferencia"]), warm_up=True)
        return self._embedder

    # -- entradas ----------------------------------------------------------------------------------------------------
    def pares(self, nome: str):
        if nome not in self._pares:
            self._pares[nome] = self.ex.pares(nome)
        return self._pares[nome]

    def conjuntos_thousand(self) -> tuple[Conjunto, Conjunto]:
        """``(bloco de teste, amostra50)`` do fold (definição 9).

        No rascunho com ``--n-imagens-rascunho N``, a amostra50 fica com as N primeiras imagens e o bloco, com as mesmas
        imagens, para que todas as partes usem o mesmo subconjunto (a opção é recusada na execução oficial).
        """
        ps_t = self.pares(f"thousand_test_fold{self.fold}")
        bloco = Conjunto.do_pairset(ps_t)
        a50 = amostra50(ps_t, self.fold, int(self.p["amostra"]["n_individuos"]))
        if self.n_rascunho is None:
            if a50.n_impostores != int(self.p["amostra"]["impostores_esperados"]):
                raise comum.ErroComplementar(f"amostra50 com {a50.n_impostores} impostores; a especificação fixa "
                                             f"{self.p['amostra']['impostores_esperados']} (definição 9)")
            return bloco, a50
        a50 = a50.primeiras(self.n_rascunho)
        return bloco.restringir(np.isin(bloco.image_ids, a50.image_ids)), a50

    def cache(self, base: str) -> tuple[np.ndarray, list[str], dict[str, int], tuple[int, int, int, int]]:
        """Dependência 1 e controle 1: o cache como memmap, com SHA-256, formato, versão do OpenCV e manifesto.

        Devolve ``(imagens, image_ids, linha do cache por image_id, caixa de conteúdo)``.
        """
        if base in self._caches:
            return self._caches[base]
        c = self.p["cache"][base]
        ex = self.ex
        npy = ex.entrada(c["npy"])
        meta = ex.json_entrada(c["json"])
        sha = comum.sha256_arquivo(npy)
        ex.controle(f"C1: SHA-256 de {npy.name} igual ao fixado", sha, str(c["sha256"]), fonte="especificação C16")
        ex.controle(f"C1: SHA-256 de {npy.name} igual a npy_sha256 do .json", sha, str(meta["npy_sha256"]),
                    fonte=str(c["json"]))
        imagens = np.load(npy, mmap_mode="r")
        ex.controle(f"C1: formato de {npy.name}", str(tuple(int(x) for x in imagens.shape)),
                    str(tuple(int(x) for x in c["forma"])), fonte="especificação C16")
        ex.controle(f"C1: dtype de {npy.name}", str(imagens.dtype), "uint8", fonte="definição 5")
        ex.controle(f"C1: opencv_version de {Path(c['json']).name}", str(meta["opencv_version"]),
                    str(self.p["cache"]["opencv_versao"]), fonte=str(c["json"]))
        ex.controle("C1: cv2.__version__", str(cv2.__version__), str(self.p["cache"]["opencv_versao"]),
                    fonte="especificação C16")
        ids = [str(i) for i in meta["image_ids"]]
        ex.controle(f"C1: image_ids de {Path(c['json']).name} em ordem crescente", ids == sorted(ids), True,
                    fonte=str(c["json"]))
        # Manifesto: só a caixa de conteúdo (definição 6).
        man_path = ex.entrada(layout.manifest_path(self.cfg, base))
        larg, alt = (int(v) for v in c["dimensao_original"])
        with open(man_path, newline="", encoding="utf-8") as f:
            dims = {(int(r["width"]), int(r["height"])) for r in csv.DictReader(f)}
        ex.controle(f"C1/def. 6: dimensões das imagens do manifesto de {base}", str(sorted(dims)), str([(larg, alt)]),
                    fonte=str(man_path.relative_to(self.raiz)))
        caixa = caixa_conteudo(larg, alt)
        ex.controle(f"def. 6: caixa de conteúdo de {base}", str(list(caixa)), str([int(v) for v in c["caixa_conteudo_x0_y0_x1_y1"]]),
                    fonte="especificação C16, definição 6")
        # Embeddings gravados do modelo e fold (mesmas image_ids, mesmo manifesto).
        modelos = [self.modelo] if self.modelo in (CNN, RESNET) else []
        for m in modelos:
            if base == "interval" and m == RESNET:
                continue
            emb = self.dir_modelo(m) / f"embeddings_{base}.npz"
            ex.entrada(emb)
            with np.load(emb, allow_pickle=False) as d:
                emb_ids = [str(i) for i in d["image_ids"]]
                emb_meta = json.loads(str(d["meta"]))
            ex.controle(f"C1: image_ids de {base} iguais aos de embeddings_{base}.npz ({m})", emb_ids == ids, True,
                        fonte=str(emb.relative_to(self.raiz)))
            ex.controle(f"C1: manifest_sha256 de {base} ({m}, embeddings)", str(meta["manifest_sha256"]),
                        str(emb_meta["manifest_sha256"]), fonte=str(emb.relative_to(self.raiz)))
            if base == "thousand":
                mm = self.meta_modelo(m)
                ex.controle(f"C1: SHA-256 do cache igual a data.cache_sha256 ({m})", sha, str(mm["data"]["cache_sha256"]),
                            fonte="model_meta.json")
                ex.controle(f"C1: manifest_sha256 igual a data.manifest_sha256 ({m})", str(meta["manifest_sha256"]),
                            str(mm["data"]["manifest_sha256"]), fonte="model_meta.json")
        linha = {i: k for k, i in enumerate(ids)}
        self._caches[base] = (imagens, ids, linha, caixa)
        return self._caches[base]

    def conferir_ids_no_cache(self, base: str, conj: Conjunto) -> np.ndarray:
        """Controle 1: o cache contém todos os image_ids do conjunto de pares. Devolve as linhas do cache."""
        _, _, linha, _ = self.cache(base)
        faltam = [i for i in conj.image_ids if str(i) not in linha]
        self.ex.controle(f"C1: image_ids de {conj.nome} contidos no cache de {base}", len(faltam), 0,
                         fonte="cache .json")
        return np.asarray([linha[str(i)] for i in conj.image_ids], dtype=np.int64)

    def imagens(self, base: str, conj: Conjunto) -> np.ndarray:
        imgs, _, _, _ = self.cache(base)
        linhas = self.conferir_ids_no_cache(base, conj)
        return np.ascontiguousarray(imgs[linhas], dtype=np.uint8)

    def conferir_identidade(self, ultima_epoca: bool = False) -> dict[str, Any]:
        """Controle 5: identidade do modelo (SHA-256, fold, classes) e, para a última época, o estado do treino."""
        ex, m, K = self.ex, self.modelo, self.fold
        d = self.dir_modelo()
        meta = self.meta_modelo()
        sha = comum.sha256_arquivo(ex.entrada(d / "model.keras"))
        ex.controle(f"C5: SHA-256 de model.keras ({m}, fold {K}) = model_sha256", sha, str(meta["model_sha256"]),
                    fonte="model_meta.json")
        bases = ["thousand"] + (["interval"] if m == CNN else [])
        for b in bases:
            with np.load(ex.entrada(d / f"embeddings_{b}.npz"), allow_pickle=False) as z:
                ex.controle(f"C5: model_sha256 de embeddings_{b}.npz", sha, str(json.loads(str(z["meta"]))["model_sha256"]),
                            fonte=f"embeddings_{b}.npz")
        for nome in self.arquivos_escores():
            _, meta_s = common.load_scores(ex.entrada(d / nome))
            ex.controle(f"C5: model_sha256 de {nome}", sha, str(meta_s["model_sha256"]), fonte=nome)
        if m == CNN:
            ex.controle("C5: SHA-256 de trainer_state/best.keras = model.keras",
                        comum.sha256_arquivo(ex.entrada(d / "trainer_state" / "best.keras")), sha,
                        fonte="trainer_state/best.keras")
        ex.controle(f"C5: model_meta.json fold ({m})", int(meta["fold"]), K, fonte="model_meta.json")
        ex.controle(f"C5: model_meta.json num_classes ({m})", int(meta["num_classes"]),
                    int(self.p["reproducao"]["esperado"]["num_classes"]), fonte="especificação C16")
        out: dict[str, Any] = {"model_sha256": sha}
        if ultima_epoca:
            estado = ex.json_entrada(d / "trainer_state" / "state.json")
            hist = comum.linhas_csv(ex.entrada(d / "history.csv"))
            esperado = int(self.p["reproducao"]["esperado"]["epoca_ultima"][K])
            ex.controle("C5: state.json fingerprint = model_meta.json fingerprint", str(estado["fingerprint"]),
                        str(meta["fingerprint"]), fonte="trainer_state/state.json")
            ex.controle("C5: state.json epochs_done = model_meta.json epochs_run", int(estado["epochs_done"]),
                        int(meta["epochs_run"]), fonte="trainer_state/state.json")
            ex.controle("C5: epochs_done = época da última linha de history.csv", int(estado["epochs_done"]),
                        int(hist[-1]["epoch"]), fonte="history.csv")
            ex.controle("C5: epochs_done = valor esperado", int(estado["epochs_done"]), esperado, fonte="especificação C16")
            ex.controle("C5: best_epoch = época escolhida esperada", int(meta["best_epoch"]),
                        int(self.p["reproducao"]["esperado"]["epoca_escolhida"][K]), fonte="especificação C16")
            out.update(estado=estado, historico=hist)
        return out

    def arquivos_escores(self) -> list[str]:
        K = self.fold
        if self.modelo == CNN:
            return [f"scores_cnn_thousand_test_fold{K}.npz", "scores_cnn_interval_all.npz"]
        return [f"scores_resnet50_thousand_test_fold{K}.npz"]

    def embeddings_gravados(self, base: str) -> tuple[list[str], np.ndarray, dict, Path]:
        path = self.ex.entrada(self.dir_modelo() / f"embeddings_{base}.npz")
        with np.load(path, allow_pickle=False) as d:
            return [str(i) for i in d["image_ids"]], np.asarray(d["embeddings"], dtype=np.float32), \
                json.loads(str(d["meta"])), path

    # -- C16.1: artefato íntegro e controle 7 ------------------------------------------------------------------------
    def integra(self, base: str) -> tuple[np.ndarray, np.ndarray]:
        """Embeddings íntegros recalculados em CPU pelo C16.1 (``image_ids``, ``embeddings``)."""
        exigir_parcial(self.ex, "reproducao", self.modelo, self.fold)
        path = self.ex.entrada(self.ex.dir_artefatos / "reproducao" / self.modelo / f"fold{self.fold}"
                               / f"integra_{base}.npz")
        with np.load(path, allow_pickle=False) as d:
            return np.asarray(d["image_ids"]).astype(str), np.asarray(d["embeddings"], dtype=np.float32)

    def conferir_determinismo(self, base: str, conj: Conjunto, E0: np.ndarray) -> None:
        """Controle 7: as 64 primeiras imagens da íntegra, reembutidas, reproduzem o C16.1 (≤ 1e−6); as threads também."""
        n = min(int(self.p["reproducao"]["n_imagens_determinismo"]), len(conj.image_ids))
        sub = conj.primeiras(n)
        E = embutir(self.embedder(), self.imagens(base, sub))
        dif = float(np.max(np.abs(E - E0[:n]))) if n else 0.0
        self.ex.controle(f"C7: determinismo entre processos ({base}, {n} imagens)", dif, 0.0,
                         tolerancia=float(self.p["reproducao"]["tol_determinismo_entre_processos"]),
                         fonte="artefato do C16.1")

    def salvar_embeddings(self, nome_rel: str, image_ids: Sequence[str], E: np.ndarray, meta: Mapping[str, Any]) -> Path:
        """Embeddings de uma condição: ``<parte>/<modelo>/fold<K>/<condição>.npz`` (``image_ids``, ``embeddings``, ``meta``)."""
        path = self.ex.caminho_artefato(nome_rel)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, image_ids=np.asarray(image_ids, dtype=np.str_), embeddings=np.asarray(E, dtype=np.float32),
                 meta=np.asarray(json.dumps(common.to_jsonable({"rotulo": self.ex.rotulo, **meta}), ensure_ascii=False)))
        tmp.replace(path)
        self.ex.anotar_artefato(path)
        return path

    def multiplicidades(self, tipo: str, S: int) -> tuple[np.ndarray, Any]:
        """Incerteza: multiplicidades do bloco de teste, da amostra50 ou do Interval, e a semente gravada."""
        b = self.p["bootstrap"]
        base = int(self.p["semente_base"])
        if tipo == POP_BLOCO:
            semente = bootstrap.fold_bootstrap_seeds(base, int(b["bloco_teste"]["n_folds"]))[self.fold]
            return bootstrap.draw_multiplicities(int(S), self.n_boot, semente), int(semente)
        if tipo == POP_AMOSTRA:
            return (bootstrap.draw_multiplicities(int(S), self.n_boot, comum.semente(BLOCO, 2, self.fold)),
                    [base, BLOCO, 2, self.fold])
        if tipo == POP_INTERVAL:
            semente = bootstrap.repetition_seeds(base, int(b["interval"]["n"]))[int(b["interval"]["indice"])]
            return bootstrap.draw_multiplicities(int(S), self.n_boot, semente), int(semente)
        raise ValueError(tipo)

    def lado_e_sujeito(self, conj: Conjunto) -> tuple[np.ndarray, np.ndarray]:
        return conj.mesmo_lado(), conj.sujeito_da_imagem()


def _chaves(res: dict, pop: str, cond: str, valores: Mapping[str, tuple[float, np.ndarray]]) -> None:
    for m, v in valores.items():
        res[(pop, cond, m)] = v


def _info_conj(conj: Conjunto) -> dict[str, int]:
    return {"n_genuinos": conj.n_genuinos, "n_impostores": conj.n_impostores, "n_individuos": conj.n_sujeitos,
            "n_imagens": int(len(conj.image_ids)),
            "n_individuos_com_imagens": int(np.unique(conj.sujeito_da_imagem()).size) if len(conj.image_ids) else 0}


# ============================================================================
# C16.1 — reprodução da inferência (definição 12; controles 1 a 6)
# ============================================================================

def _linhas_publicadas(ex: comum.Execucao, rel: str) -> list[dict[str, str]]:
    return comum.linhas_csv(ex.entrada(Path(ex.cfg.paths.results) / rel))


def conferir_escores_gravados(ctx: Contexto, nome_escores: str, base: str, ps) -> tuple[np.ndarray, float]:
    """Controle 2: SHA-256 de embeddings e pares iguais aos do ``meta`` dos escores; cosseno dos gravados ≤ 1e−6."""
    ex = ctx.ex
    d = ctx.dir_modelo()
    sc, meta = common.load_scores(ex.entrada(d / nome_escores))
    ids, E, _, emb_path = ctx.embeddings_gravados(base)
    ex.controle(f"C2: embeddings_sha256 de {nome_escores}", comum.sha256_arquivo(emb_path), str(meta["embeddings_sha256"]),
                fonte=nome_escores)
    ex.controle(f"C2: pairs_sha256 de {nome_escores}", comum.sha256_arquivo(layout.pairs_path(ctx.cfg, ps.name)),
                str(meta["pairs_sha256"]), fonte=nome_escores)
    rec = cosine_pair_scores(E, ids, ps)
    dif = float(np.max(np.abs(rec.astype(np.float64) - sc.astype(np.float64)))) if sc.size else 0.0
    ex.controle(f"C2: cosseno dos embeddings gravados reproduz {nome_escores}", dif, 0.0,
                tolerancia=float(ctx.p["reproducao"]["tol_escores_gravados"]), fonte=nome_escores)
    return sc, dif


def eer_dos_escores(score: np.ndarray, label: np.ndarray) -> dict[str, float]:
    g, i = biometric.split_scores(np.asarray(score), np.asarray(label))
    return {EER: biometric.eer(g, i, "reject"), F1: biometric.fnmr_at_fmr(g, i, 0.01, "reject"),
            F01: biometric.fnmr_at_fmr(g, i, 0.001, "reject")}


def _ic_publicado(linhas: Sequence[Mapping[str, str]], escopo: str, base: str, analise: str) -> dict[str, str] | None:
    for l in linhas:
        if (l["scope"], l["dataset"], l["analysis"], l["nan_policy"], l["group"], l["metric"]) == \
                (escopo, base, analise, "reject", "a", "eer"):
            return l
    return None


def parte_reproducao(ctx: Contexto) -> dict[str, Any]:
    """Definição 12 (C16.1): embeddings íntegros recalculados em CPU e conferidos contra os gravados (controles 1 a 6)."""
    ex, p, K, m = ctx.ex, ctx.p, ctx.fold, ctx.modelo
    esp = p["reproducao"]["esperado"]
    tol_pub = float(p["reproducao"]["tol_publicado"])
    ctx.registrar_integridade_inicio()
    ctx.cache("thousand")
    if m == CNN:
        ctx.cache("interval")
    ctx.conferir_identidade()
    ps_t = ctx.pares(f"thousand_test_fold{K}")
    linhas: list[dict[str, Any]] = []
    publicados = _linhas_publicadas(ex, "e1/csv/metricas_por_fold.csv")
    extras: dict[str, np.ndarray] = {}
    resumo: dict[str, Any] = {"controles_nao_conferidos": ctx.nao_conferidos}
    # ---- controles 2 a 4 (escores gravados, EER publicado, sementes e intervalos do E1)
    bases = [("thousand", ps_t)]
    if m == CNN:
        bases.append(("interval", ctx.pares("interval_all")))
    gravados: dict[str, dict[str, float]] = {}
    for base, ps in bases:
        nome = f"scores_{m}_{ps.name}.npz"
        sc, dif = conferir_escores_gravados(ctx, nome, base, ps)
        resumo[f"dif_max_escores_gravados_{base}"] = dif
        ev = eer_dos_escores(sc, ps.label)
        gravados[base] = ev
        if m == CNN:
            pub = {l["metric"]: float(l["value"]) for l in publicados
                   if (int(l["fold"]), l["dataset"], l["system"], l["nan_policy"]) == (K, base, "cnn", "reject")}
            ex.controle(f"C3: EER publicado da CNN, {base}, fold {K} (CSV)", pub.get(EER), float(esp[f"eer_cnn_{base}"][K]),
                        tolerancia=tol_pub, fonte="results/full/e1/csv/metricas_por_fold.csv")
            ex.controle(f"C3: EER dos escores gravados, CNN, {base}, fold {K}", ev[EER], float(esp[f"eer_cnn_{base}"][K]),
                        tolerancia=tol_pub, fonte="results/full/e1/csv/metricas_por_fold.csv")
            if base == "thousand":
                ex.controle(f"C3: FNMR em FMR 1% dos escores gravados, CNN, fold {K}", ev[F1],
                            float(esp["fnmr_fmr_0_01_cnn_thousand"][K]), tolerancia=tol_pub,
                            fonte="results/full/e1/csv/metricas_por_fold.csv")
        else:
            var = _linhas_publicadas(ex, "e1/csv/exploratorio_variantes_metricas.csv")
            pubv = [float(l["value"]) for l in var if (l["variant"], int(l["fold"]), l["dataset"], l["nan_policy"],
                                                       l["metric"]) == ("resnet50", K, "thousand", "reject", "eer")]
            ex.controle(f"C3: EER publicado da ResNet50, fold {K} (CSV)", pubv[0] if pubv else None,
                        float(esp["eer_resnet50_thousand"][K]), tolerancia=tol_pub,
                        fonte="results/full/e1/csv/exploratorio_variantes_metricas.csv")
            ex.controle(f"C3: EER dos escores gravados, ResNet50, fold {K}", ev[EER], float(esp["eer_resnet50_thousand"][K]),
                        tolerancia=tol_pub, fonte="results/full/e1/csv/exploratorio_variantes_metricas.csv")
    if m == CNN:
        boot = _linhas_publicadas(ex, "e1/csv/bootstrap.csv")
        base_s = int(p["semente_base"])
        sementes = bootstrap.fold_bootstrap_seeds(base_s, 5)
        ex.controle("C4: fold_bootstrap_seeds(20261215, 5)", str(sementes), str([int(s) for s in esp["sementes_folds"]]),
                    fonte="results/full/e1/csv/bootstrap.csv")
        s_int = bootstrap.repetition_seeds(base_s, 8)[6]
        ex.controle("C4: repetition_seeds(20261215, 8)[6]", int(s_int), int(esp["semente_interval"]),
                    fonte="results/full/e1/csv/bootstrap.csv")
        for base, ps in bases:
            sc, _ = common.load_scores(ctx.dir_modelo() / f"scores_cnn_{ps.name}.npz")
            S = len(ps.subjects)
            semente = sementes[K] if base == "thousand" else s_int
            M = bootstrap.draw_multiplicities(S, ctx.n_boot, semente)
            r = bootstrap.bootstrap_metrics(sc, ps.label, ps.subj_a, ps.subj_b, metrics=["eer"], n_subjects=S,
                                            multiplicities=M, seed=semente, nan_policy="reject")["eer"]
            analise = "independent" if base == "thousand" else "joint"
            linha = _ic_publicado(boot, f"fold{K}", base, analise)
            esperado = esp["ic_eer_cnn_thousand" if base == "thousand" else "ic_eer_cnn_interval"][K]
            for lado, obtido, e, col in (("inferior", r.ci_low, esperado[0], "ci_low"), ("superior", r.ci_high, esperado[1], "ci_high")):
                ex.controle(f"C4: limite {lado} do IC do EER da CNN, {base}, fold {K}", obtido, float(e), tolerancia=tol_pub,
                            fonte="results/full/e1/csv/bootstrap.csv")
                ex.controle(f"C4: limite {lado} do IC do EER da CNN, {base}, fold {K} (CSV)",
                            float(linha[col]) if linha else None, float(e), tolerancia=tol_pub,
                            fonte="results/full/e1/csv/bootstrap.csv")
            if base == "thousand":
                extras["e1_eer_replicas_thousand"] = r.samples
                extras["e1_eer_ponto_thousand"] = np.asarray([r.estimate])
    # ---- definição 12: inferência em CPU
    emb = ctx.embedder()
    tol_cos = float(p["reproducao"]["cos_min_por_imagem"])
    tol_eer = float(p["reproducao"]["tol_eer_cpu"])
    bloco, a50 = ctx.conjuntos_thousand()
    conjuntos = []
    if m == CNN:
        conjuntos.append(("thousand", POP_BLOCO, bloco))
        conjuntos.append(("interval", POP_INTERVAL, Conjunto.do_pairset(ctx.pares("interval_all")).primeiras(ctx.n_rascunho)))
    else:
        conjuntos.append(("thousand", POP_AMOSTRA, a50))
    vazao_total = []
    for base, pop, conj_r in conjuntos:
        imgs = ctx.imagens(base, conj_r)
        t0 = time.perf_counter()
        E = embutir(emb, imgs)
        seg = time.perf_counter() - t0
        ids_g, E_g, _, _ = ctx.embeddings_gravados(base)
        pos = {i: k for k, i in enumerate(ids_g)}
        G = E_g[[pos[str(i)] for i in conj_r.image_ids]]
        num = np.sum(E.astype(np.float64) * G.astype(np.float64), axis=1)
        cos = num / (np.linalg.norm(E.astype(np.float64), axis=1) * np.linalg.norm(G.astype(np.float64), axis=1))
        cos_min = float(cos.min()) if cos.size else float("nan")
        dif_comp = float(np.max(np.abs(E - G))) if E.size else float("nan")
        ex.controle(f"C6: cosseno mínimo recalculado × gravado ({m}, {base}, fold {K})", cos_min >= tol_cos, True,
                    fonte=f"embeddings_{base}.npz (GPU)")
        eer_cpu = eer_dos_escores(cosine_pair_scores(E, conj_r.image_ids, conj_r), conj_r.label)[EER]
        if m == CNN and ctx.n_rascunho is None:
            eer_ref, rotulo_ref = float(esp[f"eer_cnn_{base}"][K]), "EER publicado"
            eer_pub = eer_ref
        else:
            # ResNet50 (amostra50) e rascunho com amostra: a referência é o EER dos embeddings gravados nos mesmos pares.
            eer_ref = eer_dos_escores(cosine_pair_scores(G, conj_r.image_ids, conj_r), conj_r.label)[EER]
            rotulo_ref, eer_pub = "EER dos embeddings gravados nos mesmos pares", None
        ex.controle(f"C6: |EER em CPU − {rotulo_ref}| ({m}, {base}, fold {K})", eer_cpu, eer_ref, tolerancia=tol_eer,
                    fonte=f"embeddings_{base}.npz / results/full/e1")
        vazao = len(conj_r.image_ids) / seg if seg > 0 else float("nan")
        vazao_total.append(vazao)
        linhas.append({"modelo": m, "fold": K, "base": base, "populacao": pop, "n_imagens": len(conj_r.image_ids),
                       "cos_min": cos_min, "dif_max_componente": dif_comp, "eer_publicado": eer_pub,
                       "eer_gravado": gravados[base][EER] if (m == CNN and ctx.n_rascunho is None) else eer_ref,
                       "eer_cpu": eer_cpu, "dif_eer": eer_cpu - eer_ref, "tolerancia": tol_eer,
                       "imagens_por_segundo": vazao, "ok": True})
        ctx.salvar_embeddings(f"reproducao/{m}/fold{K}/integra_{base}.npz", conj_r.image_ids, E,
                              {"parte": "reproducao", "modelo": m, "fold": K, "base": base, "populacao": pop,
                               "dispositivo": "cpu", "model_sha256": comum.sha256_arquivo(ctx.dir_modelo() / "model.keras"),
                               "segundos": seg, "imagens_por_segundo": vazao, "n_rascunho": ctx.n_rascunho})
    info = {"linhas_reproducao": linhas, "tf": ctx.tf_info, "n_rascunho": ctx.n_rascunho}
    gravar_resultados(ctx.ex, {}, info, extras)
    resumo.update(linhas=linhas, imagens_por_segundo=vazao_total, tf=ctx.tf_info)
    return resumo


# ============================================================================
# C16.2 — localizador (definições 13 a 16)
# ============================================================================

COLUNAS_LOCALIZADOR = ["image_id", "linha_cache", "cx", "cy", "r_pupila", "r_iris", "status", "motivo",
                       "razao_area_controle_esq", "razao_area_controle_dir"]


def parte_localizador(ctx: Contexto) -> dict[str, Any]:
    """Definições 13 a 16 (C16.2): localização nas 1.000 imagens da amostra50 do fold, só com o cache."""
    K = ctx.fold
    imgs, _, linha, caixa = ctx.cache("thousand")
    _, conj = ctx.conjuntos_thousand()
    linhas_cache = ctx.conferir_ids_no_cache("thousand", conj)
    regs = []
    for i, r in zip(conj.image_ids, linhas_cache):
        loc = localizar(np.asarray(imgs[r]), caixa, ctx.p["localizador"])
        regs.append({"image_id": str(i), "linha_cache": int(r), **loc})
    path = ctx.ex.caminho_artefato(f"localizador/fold{K}.csv")
    common.write_csv(path, regs, COLUNAS_LOCALIZADOR)
    ctx.ex.anotar_artefato(path)
    cont = contagens_localizador([r["status"] for r in regs])
    gravar_resultados(ctx.ex, {}, {"contagens": cont, "n_rascunho": ctx.n_rascunho})
    return {"contagens": cont, "arquivo": str(path)}


def ler_localizador(ex: comum.Execucao, fold: int) -> list[dict[str, Any]]:
    """A geometria do localizador por imagem (``localizador/fold<K>.csv``), com a parte do C16.2 concluída."""
    pasta = exigir_parcial(ex, "localizador", SEM_MODELO, fold)
    ex.entrada(pasta / "resultados.npz")
    path = ex.entrada(ex.dir_artefatos / "localizador" / f"fold{int(fold)}.csv")
    out = []
    for r in comum.linhas_csv(path):
        out.append({**r, "linha_cache": int(r["linha_cache"]),
                    **{k: comum.numero(r[k]) for k in ("cx", "cy", "r_pupila", "r_iris", "razao_area_controle_esq",
                                                         "razao_area_controle_dir")}})
    return out


# ============================================================================
# C16.3 — oclusão (definições 18 a 24)
# ============================================================================

def parte_oclusao(ctx: Contexto) -> dict[str, Any]:
    """Definições 18 a 21 (C16.3): cada condição aplicada às duas imagens de cada par, cada uma com a sua máscara."""
    ex, p, K, m = ctx.ex, ctx.p, ctx.fold, ctx.modelo
    ctx.registrar_integridade_inicio()
    _, _, _, caixa = ctx.cache("thousand")
    ctx.conferir_identidade()
    bloco, amostra = ctx.conjuntos_thousand()
    ids0, E0_todos = ctx.integra("thousand")
    pos0 = {i: k for k, i in enumerate(ids0)}
    E0 = E0_todos[[pos0[str(i)] for i in amostra.image_ids]]
    det = bloco if m == CNN else amostra       # a ordem de image_ids do conjunto de pares do artefato do C16.1
    ctx.conferir_determinismo("thousand", det, E0_todos[[pos0[str(i)] for i in det.image_ids]])
    locs = ler_localizador(ex, K)
    por_id = {r["image_id"]: r for r in locs}
    faltam = [i for i in amostra.image_ids if str(i) not in por_id]
    if faltam:
        raise comum.ErroComplementar(f"o localizador do fold {K} não cobre {len(faltam)} imagens da amostra50")
    locs_a = [por_id[str(i)] for i in amostra.image_ids]
    em_regioes = np.array([na_populacao_regioes(r["status"]) for r in locs_a], dtype=bool)
    regioes = amostra.restringir(em_regioes, nome=f"regioes_fold{K}")
    imgs = ctx.imagens("thousand", amostra)
    cinzas = np.array([cinza_medio(im, caixa) for im in imgs], dtype=np.int64)
    borradas = np.stack([imagem_borrada(im, caixa, float(p["oclusao"]["preenchimento"]["desfoque_sigma_px"]))
                         for im in imgs]) if len(imgs) else imgs.copy()
    M, semente = ctx.multiplicidades(POP_AMOSTRA, amostra.n_sujeitos)
    limiares = ctx.limiares()
    emb = ctx.embedder()
    pops = {POP_AMOSTRA: (amostra, np.ones(len(amostra.image_ids), dtype=bool)), POP_REGIOES: (regioes, em_regioes)}
    res: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    info: dict[str, Any] = {"populacoes": {k: _info_conj(c) for k, (c, _) in pops.items()}, "condicoes": {},
                            "semente_bootstrap": semente, "limiares": limiares, "n_rascunho": ctx.n_rascunho}
    mapa: dict[str, list] = {"dx": [], "dy": [], "d": []}
    linhas_mapa = [int(x) for x in p["oclusao"]["mapa_pupila"]["linhas_da_grade"]]
    centros_mapa = {(i, j): (x, y) for i, j, x, y in janelas_mapa_pupila(linhas_mapa)}
    loc_ok = np.array([localizada(r["status"]) for r in locs_a], dtype=bool)
    for cond in condicoes_oclusao(p):
        if m not in cond.modelos:
            continue
        pop_nomes = [POP_AMOSTRA, POP_REGIOES] if cond.nome == "O00" else [cond.populacao]
        for pop in pop_nomes:
            conj, sel = pops[pop]
            idx = np.flatnonzero(sel)
            if cond.nome == "O00":
                Ec, areas = E0[idx], np.zeros(idx.size, dtype=np.int64)
            else:
                alt, areas = imagens_condicao(cond, imgs[idx], caixa, cinzas[idx], borradas[idx],
                                              [locs_a[i] for i in idx])
                Ec = embutir(emb, alt)
                del alt
                ctx.salvar_embeddings(f"oclusao/{m}/fold{K}/{cond.nome}.npz", conj.image_ids, Ec,
                                      {"parte": "oclusao", "modelo": m, "fold": K, "condicao": cond.nome, "populacao": pop})
            score = cosine_pair_scores(Ec, conj.image_ids, conj)
            vals = metricas_conjunto(score, conj.label, conj.subj_a, conj.subj_b, conj.n_sujeitos, conj.mesmo_lado(),
                                     limiares, M, eer_mesmo_lado=True, medias=(COS_G, COS_IM, COS_IO))
            d_pt, d_rep, d_img = deslocamento(Ec, E0[idx], conj.sujeito_da_imagem(), conj.n_sujeitos, M)
            vals[DESLOC] = (d_pt, d_rep)
            _chaves(res, pop, cond.nome, vals)
            info["condicoes"][f"{pop}|{cond.nome}"] = {"area_media_px": float(np.mean(areas)) if areas.size else float("nan"),
                                                       "n_imagens": int(idx.size)}
            if m == CNN and cond.familia == "grade" and cond.preenchimento == "cinza" and \
                    int(cond.parametros["linha"]) in linhas_mapa:
                x_c, y_c = centros_mapa[(int(cond.parametros["linha"]), int(cond.parametros["coluna"]))]
                ok = loc_ok[idx]
                cx = np.array([locs_a[i]["cx"] for i in idx])[ok]
                cy = np.array([locs_a[i]["cy"] for i in idx])[ok]
                mapa["dx"].append(x_c - cx)
                mapa["dy"].append(y_c - cy)
                mapa["d"].append(d_img[ok])
        log.info("oclusão %s fold %d: %s", m, K, cond.nome)
    extras = {k: (np.concatenate(v) if v else np.empty(0)) for k, v in mapa.items()} if m == CNN else {}
    gravar_resultados(ex, res, info, {f"mapa_{k}": v for k, v in extras.items()})
    return {"populacoes": info["populacoes"], "n_condicoes": len({k[1] for k in res})}


# ============================================================================
# C16.4 — robustez (definições 25 a 28)
# ============================================================================

def parte_robustez(ctx: Contexto) -> dict[str, Any]:
    """Definições 25 a 28 (C16.4): só a imagem ``idx_b`` de cada par é perturbada; escore ⟨e_0(idx_a), e_c(idx_b)⟩."""
    ex, p, K, m = ctx.ex, ctx.p, ctx.fold, ctx.modelo
    familias = ex.familias
    ctx.registrar_integridade_inicio()
    _, _, _, caixa = ctx.cache("thousand")
    ctx.conferir_identidade()
    ids0, E0_todos = ctx.integra("thousand")
    pos0 = {i: k for k, i in enumerate(ids0)}
    bloco, a50_completa = ctx.conjuntos_thousand()
    conj, pop = (bloco, POP_BLOCO) if m == CNN else (a50_completa, POP_AMOSTRA)
    E0 = E0_todos[[pos0[str(i)] for i in conj.image_ids]]
    ctx.conferir_determinismo("thousand", conj, E0)
    # Controle 8: escore cruzado com E_cond = E_0 reproduz cosine_pair_scores sem tolerância (uma vez por fold).
    ref = cosine_pair_scores(E0, conj.image_ids, conj)
    p00 = escore_cruzado(E0, E0, conj.idx_a, conj.idx_b)
    iguais = bool(np.array_equal(ref.view(np.uint32), p00.view(np.uint32))) if ref.size else True
    ex.controle(f"C8: escore cruzado com E_cond = E_0 igual a cosine_pair_scores ({m}, fold {K})", iguais, True,
                fonte="irisauth.models.scoring.cosine_pair_scores")
    del ref
    # População amostra50 dentro do bloco (CNN, folds de índice 0 e 1): pares do bloco cujos dois indivíduos estão nela.
    sub_a50 = None
    if m == CNN and K in [int(f) for f in p["robustez"]["populacao"]["cnn_tambem_amostra50_nos_folds"]]:
        sel_pares = posicoes_dos_pares(conj.pares_origem, a50_completa.pares_origem)
        sub_a50 = (sel_pares, a50_completa.label, a50_completa.subj_a, a50_completa.subj_b,
                   a50_completa.mesmo_lado(), a50_completa.n_sujeitos)
    limiares = ctx.limiares()
    M, semente = ctx.multiplicidades(pop, conj.n_sujeitos)
    M50, semente50 = ctx.multiplicidades(POP_AMOSTRA, a50_completa.n_sujeitos) if sub_a50 is not None else (None, None)
    mesmo = conj.mesmo_lado()
    imgs = ctx.imagens("thousand", conj)
    linhas_c = ctx.conferir_ids_no_cache("thousand", conj)
    emb = ctx.embedder()
    conds = condicoes_robustez(p)
    pedidas = set(familias) if familias else set(FAMILIAS_ROBUSTEZ) | {FAMILIA_LIMPA}
    lista = ([None] if FAMILIA_LIMPA in pedidas else []) + [c for c in conds if c.familia in pedidas]
    res: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    for cond in lista:
        nome = "P00" if cond is None else cond.nome
        if cond is None:
            score = p00
        else:
            alt = np.stack([perturbar(im, caixa, cond, int(r)) for im, r in zip(imgs, linhas_c)]) if len(imgs) else imgs
            Ec = embutir(emb, alt)
            del alt
            ctx.salvar_embeddings(f"robustez/{m}/fold{K}/{nome}.npz", conj.image_ids, Ec,
                                  {"parte": "robustez", "modelo": m, "fold": K, "condicao": nome,
                                   "familia": cond.familia, "nivel": cond.nivel})
            score = escore_cruzado(E0, Ec, conj.idx_a, conj.idx_b)
        vals = metricas_conjunto(score, conj.label, conj.subj_a, conj.subj_b, conj.n_sujeitos, mesmo, limiares, M,
                                 medias=(COS_G, COS_IM))
        _chaves(res, pop, nome, vals)
        if sub_a50 is not None:
            sel, lab, sa, sb, ml, S50 = sub_a50
            vals = metricas_conjunto(score[sel], lab, sa, sb, S50, ml, limiares, M50, medias=(COS_G, COS_IM))
            _chaves(res, POP_AMOSTRA, nome, vals)
        log.info("robustez %s fold %d: %s", m, K, nome)
    info = {"populacoes": {pop: _info_conj(conj)}, "semente_bootstrap": {pop: semente, POP_AMOSTRA: semente50},
            "familias": sorted(pedidas), "limiares": limiares, "n_rascunho": ctx.n_rascunho}
    if sub_a50 is not None:
        info["populacoes"][POP_AMOSTRA] = _info_conj(a50_completa)
    gravar_resultados(ex, res, info)
    return {"populacoes": info["populacoes"], "familias": info["familias"]}


# ============================================================================
# C16.5 — geometria casada e AdaBN no Interval (definições 29 a 31)
# ============================================================================

def parte_geometria(ctx: Contexto) -> dict[str, Any]:
    """Definições 29 a 31 (C16.5): G0 a G9 no Interval e GT no Thousand, com o AdaBN numa cópia em memória."""
    import keras

    ex, p, K = ctx.ex, ctx.p, ctx.fold
    g = p["geometria"]
    ctx.registrar_integridade_inicio()
    imgs_t, ids_t, _, caixa_t = ctx.cache("thousand")
    imgs_i, _, _, caixa_i = ctx.cache("interval")
    ctx.conferir_identidade()
    conj_i = Conjunto.do_pairset(ctx.pares("interval_all")).primeiras(ctx.n_rascunho)
    conj_t, _ = ctx.conjuntos_thousand()
    idi, Ei_todos = ctx.integra("interval")
    idt, Et_todos = ctx.integra("thousand")
    E0_i = Ei_todos[[{i: k for k, i in enumerate(idi)}[str(x)] for x in conj_i.image_ids]]
    E0_t = Et_todos[[{i: k for k, i in enumerate(idt)}[str(x)] for x in conj_t.image_ids]]
    ctx.conferir_determinismo("interval", conj_i, E0_i)
    ctx.conferir_determinismo("thousand", conj_t, E0_t)
    # ---- fotometria: origem (todas as imagens do Interval) e alvo (treino do fold no Thousand)
    lin_i = [int(caixa_i[1]), int(caixa_i[3]) - 1]
    lin_t = [int(caixa_t[1]), int(caixa_t[3]) - 1]
    if lin_i != [int(v) for v in g["fotometria"]["linhas_origem"]] or lin_t != [int(v) for v in g["fotometria"]["linhas_alvo"]]:
        raise comum.ErroComplementar("linhas de conteúdo da fotometria diferentes das da especificação")
    mu_i, sd_i, n_px_i = media_desvio(imgs_i, lin_i)
    split = ex.json_entrada(layout.split_path(ctx.cfg, K))
    treino = set(str(s) for s in split["train_subjects"])
    idx_treino = [k for k, i in enumerate(ids_t) if i.split("/")[1] in treino]
    if len(idx_treino) != int(g["fotometria"]["n_imagens_alvo"]):
        raise comum.ErroComplementar(f"{len(idx_treino)} imagens de treino no fold {K}; a especificação fixa "
                                     f"{g['fotometria']['n_imagens_alvo']}")
    mu_t, sd_t, n_px_t = media_desvio(imgs_t, lin_t, idx_treino)
    # ---- condições G1 a G6 (definição 29); só G2 e G6 ficam em memória, para o AdaBN
    base_i = ctx.imagens("interval", conj_i)
    f_pr = float(g["fator_principal"])
    tamanhos = {}
    for nome, f in zip(("G1", "G2", "G3"), g["fatores_escala"]):
        w, h = tamanho_reduzido(f, caixa_i[2] - caixa_i[0], caixa_i[3] - caixa_i[1])
        if [w, h] != [int(v) for v in g["tamanhos_px_largura_altura"][f"{float(f):.2f}"]]:
            raise comum.ErroComplementar(f"tamanho reduzido {w}x{h} diferente do da especificação para f = {f}")
        tamanhos[nome] = {"fator": float(f), "largura": w, "altura": h,
                          "deslocamento": [(LADO - w) // 2, (LADO - h) // 2]}
    pilha = lambda imgs: np.stack(imgs) if len(imgs) else np.empty((0, LADO, LADO), dtype=np.uint8)  # noqa: E731
    geradores: dict[str, Callable[[], np.ndarray]] = {
        "G1": lambda: pilha([reduzir(im, caixa_i, tamanhos["G1"]["fator"])[0] for im in base_i]),
        "G2": lambda: pilha([reduzir(im, caixa_i, tamanhos["G2"]["fator"])[0] for im in base_i]),
        "G3": lambda: pilha([reduzir(im, caixa_i, tamanhos["G3"]["fator"])[0] for im in base_i]),
        "G4": lambda: pilha([moldura_cinza(*reduzir(im, caixa_i, f_pr), g["moldura_cinza"]["linhas"]) for im in base_i]),
        "G5": lambda: pilha([fotometria(im, caixa_i, mu_i, sd_i, mu_t, sd_t) for im in base_i]),
    }
    emb = ctx.embedder()
    Econd: dict[str, np.ndarray] = {"G0": E0_i}
    guardadas: dict[str, np.ndarray] = {}
    for nome in ("G1", "G2", "G3", "G4", "G5", "G6"):
        imgs_c = pilha([reduzir(im, caixa_i, f_pr)[0] for im in guardadas.pop("G5")]) if nome == "G6" else geradores[nome]()
        Econd[nome] = embutir(emb, imgs_c)
        if nome in ("G2", "G5", "G6"):
            guardadas[nome] = imgs_c
        del imgs_c
        ctx.salvar_embeddings(f"geometria/cnn/fold{K}/{nome}.npz", conj_i.image_ids, Econd[nome],
                              {"parte": "geometria", "modelo": CNN, "fold": K, "condicao": nome})
    cond_imgs = guardadas
    # ---- AdaBN (G7 a G9 e GT; controle 11)
    camadas = [str(c) for c in g["adabn"]["camadas"]]
    ex.controle("C11: camadas BatchNormalization da CNN", str(camadas_bn(emb.model)), str(camadas),
                fonte="especificação C16, definição 30")
    pesos_orig = [np.array(w, copy=True) for w in emb.model.get_weights()]
    from irisauth.models.embedder import IrisEmbedder

    base_t = ctx.imagens("thousand", conj_t)
    fontes = {"G7": ("G0", base_i), "G8": ("G2", cond_imgs["G2"]), "G9": ("G6", cond_imgs["G6"]), "GT": ("thousand", base_t)}
    adabn_resumo = {}
    for nome, (origem, entradas) in fontes.items():
        n_ctl = min(int(p["reproducao"]["n_imagens_determinismo"]), entradas.shape[0])

        def verificar(clone, _e=entradas, _n=n_ctl, _nome=nome):
            ref = embutir(emb, _e[:_n])
            got = embutir(IrisEmbedder(clone, emb.height, emb.width, emb.pad_value, batch_size=emb.batch_size), _e[:_n])
            ex.controle(f"C11: clone antes do AdaBN reproduz load_embedder ({_nome})",
                        float(np.max(np.abs(got - ref))) if _n else 0.0, 0.0,
                        tolerancia=float(p["reproducao"]["tol_clone_adabn"]), fonte="load_embedder")

        clone, est = adabn(emb.model, entradas, camadas, int(p["execucao"]["lote_inferencia"]), verificar)
        Econd[nome] = embutir(IrisEmbedder(clone, emb.height, emb.width, emb.pad_value, batch_size=emb.batch_size), entradas)
        iguais = all(np.array_equal(a, b) for a, b in zip(pesos_orig, emb.model.get_weights()))
        ex.controle(f"C11: pesos do modelo original inalterados depois do AdaBN ({nome})", iguais, True, fonte="get_weights")
        adabn_resumo[nome] = {"sobre": origem, "camadas": est}
        ids_c = conj_t.image_ids if nome == "GT" else conj_i.image_ids
        ctx.salvar_embeddings(f"geometria/cnn/fold{K}/{nome}.npz", ids_c, Econd[nome],
                              {"parte": "geometria", "modelo": CNN, "fold": K, "condicao": nome, "adabn_sobre": origem})
        del clone   # a cópia é descartada; nada é gravado sobre o modelo (definição 30)
    # ---- grandezas (definição 31)
    lim = ctx.limiares()
    Mi, sem_i = ctx.multiplicidades(POP_INTERVAL, conj_i.n_sujeitos)
    Mt, sem_t = ctx.multiplicidades(POP_BLOCO, conj_t.n_sujeitos)
    res: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    medias = (COS_G, COS_I, COS_IM)
    for nome in ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9"):
        vals = metricas_conjunto(cosine_pair_scores(Econd[nome], conj_i.image_ids, conj_i), conj_i.label, conj_i.subj_a,
                                 conj_i.subj_b, conj_i.n_sujeitos, conj_i.mesmo_lado(), lim, Mi, medias=medias)
        vals[NORMA] = (norma_embedding_medio(Econd[nome]), np.full(ctx.n_boot, np.nan))
        _chaves(res, POP_INTERVAL, nome, vals)
    for nome, E in (("T", E0_t), ("GT", Econd["GT"])):
        vals = metricas_conjunto(cosine_pair_scores(E, conj_t.image_ids, conj_t), conj_t.label, conj_t.subj_a,
                                 conj_t.subj_b, conj_t.n_sujeitos, conj_t.mesmo_lado(), lim, Mt, medias=medias)
        vals[NORMA] = (norma_embedding_medio(E), np.full(ctx.n_boot, np.nan))
        _chaves(res, POP_THOUSAND, nome, vals)
    parametros = {"fatores": [float(f) for f in g["fatores_escala"]], "fator_principal": f_pr, "tamanhos": tamanhos,
                  "moldura_cinza_linhas": [int(v) for v in g["moldura_cinza"]["linhas"]],
                  "fotometria": {"mu_origem": mu_i, "sigma_origem": sd_i, "n_pixels_origem": n_px_i,
                                 "mu_alvo": mu_t, "sigma_alvo": sd_t, "n_pixels_alvo": n_px_t,
                                 "n_imagens_alvo": len(idx_treino), "linhas_origem": lin_i, "linhas_alvo": lin_t},
                  "adabn": {"camadas": camadas, "condicoes": adabn_resumo}}
    info = {"populacoes": {POP_INTERVAL: _info_conj(conj_i), POP_THOUSAND: _info_conj(conj_t)},
            "semente_bootstrap": {POP_INTERVAL: sem_i, POP_THOUSAND: sem_t}, "parametros": parametros,
            "limiares": lim, "n_rascunho": ctx.n_rascunho}
    gravar_resultados(ex, res, info)
    return {"parametros": parametros}


# ============================================================================
# C16.6 — última época contra época escolhida (definição 32; controles 9 e 10)
# ============================================================================

def parte_ultima_epoca(ctx: Contexto) -> dict[str, Any]:
    """Definição 32 (C16.6): o modelo da última época de treino contra o escolhido pela validação."""
    import keras

    from irisauth.models.embedder import IrisEmbedder

    ex, p, K = ctx.ex, ctx.p, ctx.fold
    u = p["ultima_epoca"]
    ctx.registrar_integridade_inicio()
    ctx.cache("thousand")
    ident = ctx.conferir_identidade(ultima_epoca=True)
    meta = ctx.meta_modelo()
    hist = ident["historico"]
    conj_t, _ = ctx.conjuntos_thousand()
    conj_v = Conjunto.do_pairset(ctx.pares(f"thousand_val_fold{K}")).primeiras(ctx.n_rascunho)
    idt, Et = ctx.integra("thousand")
    E_esc = Et[[{i: k for k, i in enumerate(idt)}[str(x)] for x in conj_t.image_ids]]
    ctx.conferir_determinismo("thousand", conj_t, E_esc)
    emb = ctx.embedder()
    # ---- controle 9: arquitetura remontada
    carregado = keras.saving.load_model(ctx.dir_modelo() / "model.keras", compile=False)
    remontado = remontar_arquitetura(ctx.cfg, meta, carregado, int(u["classes"]), float(u["arcface_escala"]),
                                     float(u["arcface_margem"]), ex)
    n_ctl = min(int(p["reproducao"]["n_imagens_arquitetura"]), len(conj_t.image_ids))
    x64 = ctx.imagens("thousand", conj_t.primeiras(n_ctl))
    e_ref = embutir(emb, x64)
    e_rem = embutir(IrisEmbedder(remontado, emb.height, emb.width, emb.pad_value, batch_size=emb.batch_size), x64)
    ex.controle("C9: arquitetura remontada reproduz load_embedder", float(np.max(np.abs(e_rem - e_ref))) if n_ctl else 0.0,
                0.0, tolerancia=float(p["reproducao"]["tol_arquitetura_remontada"]), fonte="load_embedder")
    del carregado, remontado
    # ---- modelo da última época
    ultimo = modelo_ultima_epoca(ctx.cfg, meta, ctx.dir_modelo() / u["pesos"], int(u["classes"]),
                                 float(u["arcface_escala"]), float(u["arcface_margem"]))
    emb_u = IrisEmbedder(ultimo, emb.height, emb.width, emb.pad_value, batch_size=emb.batch_size)
    E_ult = embutir(emb_u, ctx.imagens("thousand", conj_t))
    img_v = ctx.imagens("thousand", conj_v)
    Ev_ult = embutir(emb_u, img_v)
    Ev_esc = embutir(emb, img_v)
    ctx.salvar_embeddings(f"ultima_epoca/cnn/fold{K}/ultima_teste.npz", conj_t.image_ids, E_ult,
                          {"parte": "ultima_epoca", "fold": K, "epoca": int(ident["estado"]["epochs_done"])})
    ctx.salvar_embeddings(f"ultima_epoca/cnn/fold{K}/ultima_validacao.npz", conj_v.image_ids, Ev_ult,
                          {"parte": "ultima_epoca", "fold": K, "epoca": int(ident["estado"]["epochs_done"])})
    ctx.salvar_embeddings(f"ultima_epoca/cnn/fold{K}/escolhida_validacao.npz", conj_v.image_ids, Ev_esc,
                          {"parte": "ultima_epoca", "fold": K, "epoca": int(meta["best_epoch"])})
    val_cpu_ult = eer_dos_escores(cosine_pair_scores(Ev_ult, conj_v.image_ids, conj_v), conj_v.label)[EER]
    val_cpu_esc = eer_dos_escores(cosine_pair_scores(Ev_esc, conj_v.image_ids, conj_v), conj_v.label)[EER]
    val_hist_ult = float(hist[-1]["val_eer"])
    tol = float(u["controle_val_eer"]["tolerancia"])
    if ctx.n_rascunho is None:
        ex.controle("C10: EER de validação em CPU da última época × history.csv", val_cpu_ult, val_hist_ult,
                    tolerancia=tol, fonte="history.csv")
        ex.controle("C10: EER de validação em CPU da escolhida × model_meta.json: val_eer", val_cpu_esc,
                    float(meta["val_eer"]), tolerancia=tol, fonte="model_meta.json")
    else:
        ctx.nao_conferidos.append("C10 (EER de validação de 1.600 imagens): não conferido com a amostra de rascunho")
    # ---- grandezas
    M, semente = ctx.multiplicidades(POP_BLOCO, conj_t.n_sujeitos)
    lim_esc = {"eer": float(meta["thresholds"]["eer"])}
    lim_ult = {"eer": float(hist[-1]["val_eer_threshold"])}
    res: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    for nome, E, lim in (("escolhida", E_esc, lim_esc), ("ultima", E_ult, lim_ult)):
        vals = metricas_conjunto(cosine_pair_scores(E, conj_t.image_ids, conj_t), conj_t.label, conj_t.subj_a,
                                 conj_t.subj_b, conj_t.n_sujeitos, conj_t.mesmo_lado(), lim, M, medias=())
        _chaves(res, POP_BLOCO, nome, vals)
    info = {"populacoes": {POP_BLOCO: _info_conj(conj_t)}, "semente_bootstrap": semente,
            "epoca_escolhida": int(meta["best_epoch"]), "ultima_epoca": int(ident["estado"]["epochs_done"]),
            "val_eer_escolhida": float(meta["val_eer"]), "val_eer_ultima": val_hist_ult,
            "val_eer_cpu_escolhida": val_cpu_esc, "val_eer_cpu_ultima": val_cpu_ult,
            "limiar_eer_escolhida": lim_esc["eer"], "limiar_eer_ultima": lim_ult["eer"], "n_rascunho": ctx.n_rascunho}
    gravar_resultados(ex, res, info)
    return {k: info[k] for k in ("epoca_escolhida", "ultima_epoca", "val_eer_cpu_escolhida", "val_eer_cpu_ultima")}


EXECUTORES = {"reproducao": parte_reproducao, "localizador": parte_localizador, "oclusao": parte_oclusao,
              "robustez": parte_robustez, "geometria": parte_geometria, "ultima_epoca": parte_ultima_epoca}


# ============================================================================
# Consolidação: tabelas, contrastes, mapas, leitura, figuras e relatório
# ============================================================================

@dataclass
class Parcial:
    resultados: dict[tuple[str, str, str], Valor]
    info: dict
    extras: dict[str, np.ndarray]
    procedencias: list[dict] = field(default_factory=list)


def carregar_parcial(ex: comum.Execucao, parte: str, modelo: str, fold: int) -> Parcial:
    """Lê os resultados de um processo (procedência concluída, controles aprovados), registrados como entradas."""
    base = dir_parcial(ex.dir_artefatos, parte, modelo, fold)
    pastas = [base]
    if parte == "robustez" and not (base / "PROCEDENCIA.json").is_file() and base.is_dir():
        pastas = sorted(q for q in base.iterdir() if q.is_dir() and q.name.startswith("familias_"))
    if not pastas or not all((q / "PROCEDENCIA.json").is_file() for q in pastas):
        raise comum.ErroComplementar(f"falta a parte {parte} ({modelo}, fold {fold}) para consolidar")
    res: dict = {}
    info: dict = {}
    extras: dict = {}
    familias: list[str] = []
    procs: list[dict] = []
    for q in pastas:
        ok, motivo = estado_parcial(q)
        if not ok:
            raise comum.ErroComplementar(motivo)
        proc = json.loads(ex.entrada(q / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        procs.append({"pasta": str(q.relative_to(ex.dir_artefatos)), "n_controles": len(proc["controles_de_regressao"]),
                      "todos_ok": all(c["ok"] for c in proc["controles_de_regressao"]),
                      "nao_conferidos": (proc.get("resumo") or {}).get("controles_nao_conferidos", []),
                      "codigo_id": proc.get("codigo_id")})
        r, i, e = ler_resultados(ex.entrada(q / "resultados.npz"))
        dup = set(r) & set(res)
        if dup:
            raise comum.ErroComplementar(f"{parte} ({modelo}, fold {fold}): resultados repetidos entre processos")
        res.update(r)
        familias += i.get("familias", [])
        if info:
            for k, v in i.get("populacoes", {}).items():
                info.setdefault("populacoes", {}).setdefault(k, v)
        else:
            info = dict(i)
        extras.update(e)
    if parte == "robustez":
        if sorted(familias) != sorted(set(FAMILIAS_ROBUSTEZ) | {FAMILIA_LIMPA}):
            raise comum.ErroComplementar(f"robustez ({modelo}, fold {fold}): famílias incompletas ou repetidas")
        info["familias"] = sorted(familias)
    return Parcial(res, info, extras, procs)


def _v(parcial: Parcial, pop: str, cond: str, met: str) -> Valor | None:
    return parcial.resultados.get((pop, cond, met))


def linha_grandeza(valor: Valor | None, ref: Valor | None, sem_ic: bool, nivel: float) -> dict[str, Any]:
    """Valor, IC, Δ para a referência (réplica a réplica), IC do Δ e a categoria do Δ."""
    out: dict[str, Any] = {"valor": None, "ic_inf": None, "ic_sup": None, "delta": None, "delta_ic_inf": None,
                           "delta_ic_sup": None, "categoria_delta": None}
    if valor is None:
        return out
    out["valor"] = valor.ponto
    if not sem_ic and np.isfinite(valor.reps).any():
        out["ic_inf"], out["ic_sup"] = ic(valor.reps, nivel)
    if ref is not None:
        d = valor - ref
        out["delta"] = d.ponto
        if not sem_ic and np.isfinite(d.reps).any():
            out["delta_ic_inf"], out["delta_ic_sup"] = ic(d.reps, nivel)
            out["categoria_delta"] = categoria(out["delta_ic_inf"], out["delta_ic_sup"])
    return out


class Consolidacao:
    """Estado da consolidação: parâmetros, folds e os parciais lidos."""

    def __init__(self, ex: comum.Execucao, p: Mapping[str, Any], folds: Sequence[int]) -> None:
        self.ex, self.p = ex, p
        self.nivel = float(p["bootstrap"]["nivel"])
        self.n_boot = int(p["bootstrap"]["n_boot"])
        self.folds = {CNN: [int(k) for k in folds if int(k) in [int(f) for f in p["modelos"][CNN]["folds"]]],
                      RESNET: [int(k) for k in folds if int(k) in [int(f) for f in p["modelos"][RESNET]["folds"]]]}
        self.completo = sorted(self.folds[CNN]) == sorted(int(f) for f in p["modelos"][CNN]["folds"])
        self.sem_ic_a50 = set(p["bootstrap"]["sem_ic_na_amostra50"])
        self.nao_conferidos: list[str] = []
        self.parciais: dict[tuple[str, str, int], Parcial] = {}

    def parcial(self, parte: str, modelo: str, fold: int) -> Parcial:
        chave = (parte, modelo, int(fold))
        if chave not in self.parciais:
            self.parciais[chave] = carregar_parcial(self.ex, parte, modelo, fold)
        return self.parciais[chave]

    def escopos(self, modelo: str) -> list[str]:
        return [f"fold{k}" for k in self.folds[modelo]] + [AGREGADO]

    def valor(self, parte: str, modelo: str, escopo: str, pop: str, cond: str, met: str) -> Valor | None:
        """Grandeza de um fold, ou o agregado (média dos folds em que existe; definição 33)."""
        if escopo == AGREGADO:
            vals = [self.valor(parte, modelo, f"fold{k}", pop, cond, met) for k in self.folds[modelo]]
            vals = [v for v in vals if v is not None]
            return agregar(vals) if vals else None
        return _v(self.parcial(parte, modelo, int(escopo[4:])), pop, cond, met)

    def sem_ic(self, pop: str, met: str) -> bool:
        return pop in (POP_AMOSTRA, POP_REGIOES) and met in self.sem_ic_a50


def tabela_reproducao(c: Consolidacao) -> list[dict[str, Any]]:
    """Definição 12: as linhas de ``reproducao_inferencia.csv``; no agregado, o controle 4 (IC do EER agregado)."""
    linhas = []
    for m in (CNN, RESNET):
        for k in c.folds[m]:
            linhas += c.parcial("reproducao", m, k).info["linhas_reproducao"]
    if c.completo:
        reps = [c.parcial("reproducao", CNN, k).extras["e1_eer_replicas_thousand"] for k in c.folds[CNN]]
        pts = [float(c.parcial("reproducao", CNN, k).extras["e1_eer_ponto_thousand"][0]) for k in c.folds[CNN]]
        agg = Valor(float(np.mean(pts)), np.vstack(reps).mean(axis=0))
        l, u = ic(agg.reps, c.nivel)
        esp = c.p["reproducao"]["esperado"]["agregado_eer_cnn_thousand"]
        tol = float(c.p["reproducao"]["tol_publicado"])
        fonte = "results/full/e1/csv/bootstrap.csv"
        c.ex.controle("C4: EER agregado da CNN no Thousand", agg.ponto, float(esp[0]), tolerancia=tol, fonte=fonte)
        c.ex.controle("C4: limite inferior do IC do EER agregado da CNN", l, float(esp[1]), tolerancia=tol, fonte=fonte)
        c.ex.controle("C4: limite superior do IC do EER agregado da CNN", u, float(esp[2]), tolerancia=tol, fonte=fonte)
    else:
        c.nao_conferidos.append("C4 (IC do EER agregado da CNN): não conferido, folds incompletos")
    return linhas


def consolidar_localizador(c: Consolidacao) -> dict[str, Any]:
    """Definições 16 e 17: contagens por fold e no total, validação automática e o sorteio da auditoria visual."""
    p = c.p
    regs_por_fold = {k: ler_localizador(c.ex, k) for k in c.folds[CNN]}
    codes = c.ex.entrada(layout.codes_path(c.ex.cfg, "thousand"))
    with np.load(codes, allow_pickle=False) as z:
        ids_b = [str(i) for i in z["image_ids"]]
        ok_b = np.asarray(z["ok"], dtype=bool)
        rho_b = np.asarray(z["pupil_iris_ratio"], dtype=np.float64)
    pos_b = {i: k for k, i in enumerate(ids_b)}
    ids, rc, rb, fold_de = [], [], [], []
    for k, regs in regs_por_fold.items():
        for r in regs:
            j = pos_b.get(r["image_id"])
            if localizada(r["status"]) and j is not None and ok_b[j] and np.isfinite(rho_b[j]):
                ids.append(r["image_id"])
                rc.append(r["r_pupila"] / r["r_iris"])
                rb.append(rho_b[j])
                fold_de.append(k)
    fold_de = np.asarray(fold_de)
    escopos = {f"fold{k}": fold_de == k for k in regs_por_fold}
    escopos["total"] = np.ones(len(ids), dtype=bool)
    val = validar_localizador(ids, np.asarray(rc), np.asarray(rb), float(p["localizador"]["validacao"]["tol_razao_openiris"]),
                              escopos)
    linhas = []
    todos: list[dict] = []
    for nome in [f"fold{k}" for k in regs_por_fold] + ["total"]:
        regs = regs_por_fold[int(nome[4:])] if nome != "total" else todos
        if nome != "total":
            todos += regs
        cont = contagens_localizador([r["status"] for r in regs])
        loc = [r for r in regs if localizada(r["status"])]
        med = (lambda chave: float(np.median([r[chave] for r in loc])) if loc else float("nan"))
        ctl = [r for r in loc if np.isfinite(r["razao_area_controle_esq"])]
        linhas.append({"escopo": nome, **cont, **val[nome], "mediana_cx": med("cx"), "mediana_cy": med("cy"),
                       "mediana_r_pupila": med("r_pupila"), "mediana_r_iris": med("r_iris"),
                       "razao_area_controle_esq_media": float(np.mean([r["razao_area_controle_esq"] for r in ctl])) if ctl else float("nan"),
                       "razao_area_controle_dir_media": float(np.mean([r["razao_area_controle_dir"] for r in ctl])) if ctl else float("nan")})
    sorteados = sorteio_auditoria([r["image_id"] for r in todos], int(p["localizador"]["validacao"]["auditoria_visual_n"]))
    return {"linhas": linhas, "registros": regs_por_fold, "auditoria": [str(s) for s in sorteados]}


def gravar_auditoria(c: Consolidacao, loc: Mapping[str, Any]) -> dict[str, Any]:
    """Definição 17(b): folhas PNG só na execução oficial (fora do controle de versão); no rascunho, só a lista.

    No rascunho a pasta fica dentro de ``docs/`` (versionada); desenhar ali olhos do CASIA contrariaria a própria
    definição 17(b), e por isso o rascunho grava só a lista dos image_id sorteados.
    """
    destino = c.ex.dir_artefatos / "validacao_localizador"
    destino.mkdir(parents=True, exist_ok=True)
    por_id = {r["image_id"]: r for regs in loc["registros"].values() for r in regs}
    regs = [{"image_id": i, **por_id[i]} for i in loc["auditoria"]]
    common.write_csv(destino / "sorteio_auditoria.csv", [{"numero": n + 1, "image_id": r["image_id"]} for n, r in enumerate(regs)])
    if not c.ex.oficial:
        return {"folhas": [], "nota": "rascunho: folhas não desenhadas (pasta versionada)"}
    imgs = np.load(c.ex.entrada(c.p["cache"]["thousand"]["npy"]), mmap_mode="r")
    folhas = folhas_auditoria([np.asarray(imgs[int(r["linha_cache"])]) for r in regs], regs, destino)
    return {"folhas": [str(f.relative_to(c.ex.dir_artefatos)) for f in folhas]}


def tabela_condicoes_oclusao(c: Consolidacao) -> list[dict[str, Any]]:
    """Saída ``oclusao_condicoes.csv``: a definição de cada condição, com a área média e a sobreposição."""
    linhas = []
    for cond in condicoes_oclusao(c.p):
        pops = [POP_AMOSTRA, POP_REGIOES] if cond.nome == "O00" else [cond.populacao]
        for pop in pops:
            area, n = 0.0, 0
            for k in c.folds[CNN]:
                inf = c.parcial("oclusao", CNN, k).info["condicoes"].get(f"{pop}|{cond.nome}")
                if inf and inf["n_imagens"]:
                    area += inf["area_media_px"] * inf["n_imagens"]
                    n += inf["n_imagens"]
            sob = None
            if cond.familia == "controle_quadrado":
                sob = sobreposicao_quadrado(int(cond.parametros["lado"]), int(cond.parametros["x0"]))
            elif cond.familia == "controle_disco":
                sob = 0.0
            linhas.append({"condicao": cond.nome, "familia": cond.familia, "forma": cond.forma,
                           "parametros": json.dumps({**cond.parametros, **({"tipo": cond.tipo} if cond.tipo else {})},
                                                    sort_keys=True),
                           "preenchimento": cond.preenchimento, "fator_raio": cond.fator_raio,
                           "lado_controle": cond.lado_controle, "populacao": pop,
                           "area_media_px": area / n if n else None, "sobreposicao_media": sob,
                           "modelos": "+".join(cond.modelos)})
    return linhas


METRICAS_OCLUSAO = [EER, EER_MESMO, F1, F01] + metricas_em_limiares() + [COS_G, COS_IM, COS_IO, DESLOC]
METRICAS_ROBUSTEZ = [EER, F1, F01] + metricas_em_limiares() + [COS_G, COS_IM]
METRICAS_GEOMETRIA = [EER, F1, F01] + metricas_em_limiares() + [COS_G, COS_I, COS_IM, NORMA]
METRICAS_ULTIMA = [EER, F1, F01, taxa_no_limiar("fmr", "eer"), taxa_no_limiar("fnmr", "eer")]


def _contagens_escopo(c: Consolidacao, parte: str, modelo: str, escopo: str, pop: str) -> dict[str, Any]:
    """Pares genuínos, impostores e indivíduos com imagens na população (somados no agregado)."""
    folds = c.folds[modelo] if escopo == AGREGADO else [int(escopo[4:])]
    tot = {"n_genuinos": 0, "n_impostores": 0, "n_individuos": 0}
    for k in folds:
        inf = c.parcial(parte, modelo, k).info["populacoes"].get(pop, {})
        tot["n_genuinos"] += int(inf.get("n_genuinos", 0))
        tot["n_impostores"] += int(inf.get("n_impostores", 0))
        tot["n_individuos"] += int(inf.get("n_individuos_com_imagens", inf.get("n_individuos", 0)))
    return tot


def _semente(c: Consolidacao, parte: str, modelo: str, escopo: str, pop: str) -> str:
    folds = c.folds[modelo] if escopo == AGREGADO else [int(escopo[4:])]
    out = []
    for k in folds:
        s = c.parcial(parte, modelo, k).info["semente_bootstrap"]
        out.append(s.get(pop) if isinstance(s, dict) else s)
    return json.dumps(out[0] if len(out) == 1 else out)


def tabela_oclusao(c: Consolidacao) -> tuple[list[dict[str, Any]], dict]:
    """Definição 21: todas as grandezas por condição, modelo, escopo e população, com Δ para ``O00``."""
    linhas = []
    vals: dict = {}
    for m in (CNN, RESNET):
        if not c.folds[m]:
            continue
        for esc in c.escopos(m):
            for cond in condicoes_oclusao(c.p):
                if m not in cond.modelos:
                    continue
                for pop in ([POP_AMOSTRA, POP_REGIOES] if cond.nome == "O00" else [cond.populacao]):
                    cont = _contagens_escopo(c, "oclusao", m, esc, pop)
                    for met in METRICAS_OCLUSAO:
                        v = c.valor("oclusao", m, esc, pop, cond.nome, met)
                        ref = None if cond.nome == "O00" else c.valor("oclusao", m, esc, pop, "O00", met)
                        vals[(m, esc, pop, cond.nome, met)] = v
                        linhas.append({"modelo": m, "escopo": esc, "populacao": pop, "condicao": cond.nome, "metrica": met,
                                       **linha_grandeza(v, ref, c.sem_ic(pop, met), c.nivel), **cont,
                                       "n_boot": c.n_boot, "semente_bootstrap": _semente(c, "oclusao", m, esc, pop)})
    return linhas, vals


def tabela_contrastes(c: Consolidacao) -> list[dict[str, Any]]:
    """Definição 22: contrastes de região na população "regiões", com o IC e a categoria."""
    linhas = []
    for m in (CNN, RESNET):
        if not c.folds[m]:
            continue
        for esc in c.escopos(m):
            for met in c.p["oclusao"]["contrastes_metricas"]:
                v = {cond.nome: c.valor("oclusao", m, esc, POP_REGIOES, cond.nome, met)
                     for cond in condicoes_oclusao(c.p) if cond.populacao == POP_REGIOES and m in cond.modelos}
                for nome, k in contrastes_regiao(v, m).items():
                    l, u = ic(k.reps, c.nivel)
                    linhas.append({"modelo": m, "escopo": esc, "contraste": nome, "metrica": met, "valor": k.ponto,
                                   "ic_inf": l, "ic_sup": u, "categoria": categoria(l, u)})
    return linhas


def tabela_mapa(c: Consolidacao) -> list[dict[str, Any]]:
    """Definição 23: matrizes 5×5 de ΔEER, Δμ_G e Δμ_I= por preenchimento, por fold e no agregado (CNN)."""
    linhas = []
    nomes = {"delta_eer": EER, "delta_cos_genuino": COS_G, "delta_cos_impostor_mesmo_lado": COS_IM}
    conds = [cd for cd in condicoes_oclusao(c.p) if cd.familia == "grade"]
    cont = mascara_conteudo([int(v) for v in c.p["cache"]["thousand"]["caixa_conteudo_x0_y0_x1_y1"]])
    for esc in c.escopos(CNN):
        for cd in conds:
            q = np.zeros_like(cont)
            q[cd.parametros["y0"]:cd.parametros["y0"] + 30, cd.parametros["x0"]:cd.parametros["x0"] + 30] = True
            for rot, met in nomes.items():
                v = c.valor("oclusao", CNN, esc, POP_AMOSTRA, cd.nome, met)
                ref = c.valor("oclusao", CNN, esc, POP_AMOSTRA, "O00", met)
                lg = linha_grandeza(v, ref, False, c.nivel)
                linhas.append({"escopo": esc, "preenchimento": cd.preenchimento, "linha": cd.parametros["linha"],
                               "coluna": cd.parametros["coluna"], "area_conteudo_px": int((q & cont).sum()),
                               "metrica": rot, "valor": lg["delta"], "ic_inf": lg["delta_ic_inf"],
                               "ic_sup": lg["delta_ic_sup"]})
    return linhas


def tabela_mapa_pupila(c: Consolidacao) -> tuple[list[dict[str, Any]], dict]:
    """Definição 24: mapa alinhado à pupila por fold e no agregado (entradas juntas); descritivo, sem intervalo."""
    mp = c.p["oclusao"]["mapa_pupila"]
    linhas, mapas = [], {}
    entradas = {f"fold{k}": c.parcial("oclusao", CNN, k).extras for k in c.folds[CNN]}
    entradas[AGREGADO] = {chave: np.concatenate([e[chave] for e in list(entradas.values())]) if entradas else np.empty(0)
                          for chave in ("mapa_dx", "mapa_dy", "mapa_d")}
    for esc, e in entradas.items():
        mpa = mapa_pupila(e["mapa_dx"], e["mapa_dy"], e["mapa_d"], mp["bordas_x_px"], mp["bordas_y_px"],
                          float(mp["passo_px"]), int(mp["n_min"]))
        mapas[esc] = mpa
        for iy, y in enumerate(mpa["centros_y"]):
            for ix, x in enumerate(mpa["centros_x"]):
                linhas.append({"escopo": esc, "dx_px": float(x), "dy_px": float(y), "n": int(mpa["n"][iy, ix]),
                               "deslocamento_medio": float(mpa["media"][iy, ix]), "descartadas_no_escopo": mpa["descartadas"]})
    return linhas, mapas


def tabela_robustez(c: Consolidacao) -> list[dict[str, Any]]:
    """Definição 28: grandezas por condição, modelo, escopo e população, com Δ para ``P00``."""
    linhas = []
    conds = [None] + condicoes_robustez(c.p)
    for m in (CNN, RESNET):
        if not c.folds[m]:
            continue
        pops = [POP_BLOCO, POP_AMOSTRA] if m == CNN else [POP_AMOSTRA]
        for pop in pops:
            folds_pop = c.folds[m]
            if m == CNN and pop == POP_AMOSTRA:
                folds_pop = [k for k in c.folds[m] if k in [int(f) for f in c.p["robustez"]["populacao"]["cnn_tambem_amostra50_nos_folds"]]]
                if not folds_pop:
                    continue
            original = c.folds[m]
            c.folds[m] = folds_pop
            try:
                for esc in c.escopos(m):
                    cont = _contagens_escopo(c, "robustez", m, esc, pop)
                    for cond in conds:
                        nome = "P00" if cond is None else cond.nome
                        for met in METRICAS_ROBUSTEZ:
                            v = c.valor("robustez", m, esc, pop, nome, met)
                            if v is None:
                                continue
                            ref = None if cond is None else c.valor("robustez", m, esc, pop, "P00", met)
                            linhas.append({"modelo": m, "escopo": esc, "populacao": pop,
                                           "familia": FAMILIA_LIMPA if cond is None else cond.familia,
                                           "nivel": None if cond is None else cond.nivel,
                                           "dentro_do_aumento": None if cond is None else cond.dentro_do_aumento,
                                           "condicao": nome, "metrica": met,
                                           **linha_grandeza(v, ref, c.sem_ic(pop, met), c.nivel),
                                           "n_genuinos": cont["n_genuinos"], "n_impostores": cont["n_impostores"],
                                           "n_individuos": cont["n_individuos"], "n_boot": c.n_boot,
                                           "semente_bootstrap": _semente(c, "robustez", m, esc, pop)})
            finally:
                c.folds[m] = original
    return linhas


GEOMETRIAS = ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "GT")


def tabela_geometria(c: Consolidacao) -> tuple[list[dict[str, Any]], dict]:
    """Definição 31: grandezas por condição e fold, Δ para G0 (GT: para a íntegra do Thousand) e a fração recuperada."""
    linhas = []
    fr: dict = {}
    for esc in c.escopos(CNN):
        for cond in GEOMETRIAS:
            pop = POP_THOUSAND if cond == "GT" else POP_INTERVAL
            refc = "T" if cond == "GT" else "G0"
            for met in METRICAS_GEOMETRIA:
                v = c.valor("geometria", CNN, esc, pop, cond, met)
                ref = None if cond == "G0" else c.valor("geometria", CNN, esc, pop, refc, met)
                lg = linha_grandeza(v, ref, met == NORMA, c.nivel)
                f = None
                if met == EER and cond not in ("G0", "GT"):
                    f = fracao_geometria(c, esc, cond)
                    fr[(esc, cond)] = f
                linhas.append({"escopo": esc, "condicao": cond, "metrica": met, **lg, "fracao_recuperada": f})
    return linhas, fr


def fracao_geometria(c: Consolidacao, escopo: str, cond: str) -> float:
    """Definição 31: F_x por fold; no agregado, a razão entre a média dos numeradores e a média dos denominadores."""
    folds = c.folds[CNN] if escopo == AGREGADO else [int(escopo[4:])]
    nums, dens = [], []
    for k in folds:
        par = c.parcial("geometria", CNN, k)
        g0 = _v(par, POP_INTERVAL, "G0", EER).ponto
        x = _v(par, POP_INTERVAL, cond, EER).ponto
        t = _v(par, POP_THOUSAND, "T", EER).ponto
        nums.append(g0 - x)
        dens.append(g0 - t)
    return razao_das_medias(nums, dens)


def razao_das_medias(numeradores: Sequence[float], denominadores: Sequence[float]) -> float:
    """Definição 31: no agregado, F é a razão entre a média dos numeradores e a média dos denominadores."""
    den = float(np.mean(denominadores))
    return float(np.mean(numeradores)) / den if den != 0 else float("nan")


def tabela_ultima_epoca(c: Consolidacao) -> list[dict[str, Any]]:
    """Definição 32: grandezas do modelo escolhido e do da última época, a diferença última − escolhida e o seu IC."""
    linhas = []
    for esc in c.escopos(CNN):
        folds = c.folds[CNN] if esc == AGREGADO else [int(esc[4:])]
        infos = [c.parcial("ultima_epoca", CNN, k).info for k in folds]
        media = (lambda ch: float(np.mean([i[ch] for i in infos])))
        for met in METRICAS_ULTIMA:
            ve = c.valor("ultima_epoca", CNN, esc, POP_BLOCO, "escolhida", met)
            vu = c.valor("ultima_epoca", CNN, esc, POP_BLOCO, "ultima", met)
            lg = linha_grandeza(vu, ve, False, c.nivel)
            linhas.append({"fold": esc if esc == AGREGADO else int(esc[4:]),
                           "epoca_escolhida": infos[0]["epoca_escolhida"] if len(infos) == 1 else None,
                           "ultima_epoca": infos[0]["ultima_epoca"] if len(infos) == 1 else None,
                           "val_eer_escolhida": media("val_eer_escolhida"), "val_eer_ultima": media("val_eer_ultima"),
                           "val_eer_cpu_escolhida": media("val_eer_cpu_escolhida"),
                           "val_eer_cpu_ultima": media("val_eer_cpu_ultima"), "metrica": met,
                           "valor_escolhida": ve.ponto if ve else None, "valor_ultima": vu.ponto if vu else None,
                           "delta": lg["delta"], "delta_ic_inf": lg["delta_ic_inf"], "delta_ic_sup": lg["delta_ic_sup"],
                           "categoria_delta": lg["categoria_delta"]})
    return linhas


# ---- Leitura prevista ---------------------------------------------------------------------------------------------

def frase_reproducao(linhas: Sequence[Mapping[str, Any]]) -> str:
    """Leitura 1: reprodução aprovada (a reprovada para a execução antes de qualquer número novo)."""
    cos_min = min(float(l["cos_min"]) for l in linhas)
    dif = max(abs(float(l["dif_eer"])) for l in linhas)
    return (f"a inferência em CPU reproduziu os embeddings gravados (cosseno mínimo {fmt_cos(cos_min)}; diferença de "
            f"EER de até {fmt_pp(dif)} p.p.)")


def frases_localizador(total: Mapping[str, Any], faixas_falha: Sequence[float], faixas_conc: Sequence[float],
                       margens: Sequence[float]) -> list[str]:
    """Leitura 2: falha total f e concordância com o open-iris (regras na ordem da especificação)."""
    N = int(total["n_imagens"])
    X = int(total["falha_pupila"]) + int(total["falha_iris"]) + int(total["sem_controle"])
    f = X / N if N else float("nan")
    out = [f"o localizador falhou ou ficou sem controle em {X} de {N} imagens ({fmt_taxa(f)}%); a análise por região "
           "usa as demais"]
    if float(faixas_falha[0]) < f <= float(faixas_falha[1]):
        out.append("a exclusão é relevante; a íntegra é mostrada nas duas populações")
    elif f > float(faixas_falha[1]):
        out.append("a análise por região descreve um subconjunto selecionado de imagens, e não a amostra")
    p_, p0 = float(total["fracao_concordante"]), float(total["fracao_concordante_nula"])
    if not (p_ - p0 >= float(margens[0])):
        out.append("a razão pupila/íris estimada no cache não concorda com a do open-iris mais do que pareando imagens "
                   "ao acaso; a validação automática não sustenta o localizador, e a leitura por região fica condicionada "
                   "à auditoria visual")
    elif p_ >= float(faixas_conc[1]) and p_ - p0 >= float(margens[1]):
        out.append("o raio estimado no cache concorda com o do open-iris na maior parte das imagens")
    elif p_ >= float(faixas_conc[0]):
        out.append("o raio estimado no cache concorda com o do open-iris em parte")
    else:
        out.append("o raio estimado no cache não concorda com o do open-iris na maioria; os discos são aproximações "
                   "grosseiras e a leitura por região fica condicionada a isso")
    out.append(FRASE_AUDITORIA)
    return out


FRASES_K = {
    "K1": {"acima": "cobrir a íris com cinza piorou o EER mais do que cobrir com cinza discos de mesma área ao lado dela",
           "inclui_zero": "cobrir a íris com cinza não se distinguiu de cobrir discos de mesma área ao lado dela",
           "abaixo": "cobrir a íris com cinza piorou o EER menos do que cobrir discos de mesma área ao lado dela"},
    "K2": {"acima": "borrar a íris piorou o EER mais do que borrar discos de mesma área ao lado dela",
           "inclui_zero": "borrar a íris não se distinguiu de borrar discos de mesma área ao lado dela",
           "abaixo": "borrar a íris piorou o EER menos do que borrar discos de mesma área ao lado dela"},
    "K3": {"abaixo": "manter só a íris preservou mais desempenho do que manter só discos de mesma área ao lado dela",
           "inclui_zero": "manter só a íris não se distinguiu de manter só discos de mesma área ao lado dela",
           "acima": "manter só a íris preservou menos desempenho do que manter só discos de mesma área ao lado dela"},
    "K4": {"abaixo": "manter só a íris, com o entorno borrado, preservou mais desempenho do que manter só discos de "
                     "mesma área ao lado dela",
           "inclui_zero": "manter só a íris, com o entorno borrado, não se distinguiu de manter só discos de mesma área "
                          "ao lado dela",
           "acima": "manter só a íris, com o entorno borrado, preservou menos desempenho do que manter só discos de "
                    "mesma área ao lado dela"},
    "K5": {"abaixo": "só a íris visível teve EER menor que só o entorno visível",
           "inclui_zero": "os dois não se distinguiram",
           "acima": "só o entorno visível teve EER menor"},
}
NOME_METRICA = {EER: "EER", F1: "FNMR em FMR 1%", EER_MESMO: "EER="}


def frase_combinada_k1_k2(k1: str | None, k2: str | None) -> str | None:
    """Leitura 3: a frase combinada, mutuamente exclusiva."""
    if k1 == "acima" and k2 == "acima":
        return ("nesta medida, a região da íris carrega parte da informação que o modelo usa, inclusive quando só a "
                "textura fina é removida")
    if k1 == "acima" and k2 != "acima":
        return ("a piora ao cobrir a íris com cinza não aparece quando a íris é só borrada; ela pode vir do contraste do "
                "disco cinza, e não da textura fina")
    if k1 != "acima" and k2 == "acima":
        return "borrar a íris piorou mais que borrar os controles, mas cobri-la com cinza não; a leitura depende do preenchimento"
    return None


def frases_contrastes(cat: Mapping[tuple[str, str], str | None], modelo: str) -> list[str]:
    """Leituras 3 e 4 para um modelo: ``cat[(contraste, métrica)]`` com as categorias do agregado."""
    out = []
    for k in ("K1", "K2", "K3", "K4", "K5"):
        c = cat.get((k, EER))
        if c is None:
            continue
        frase = f"{k}: {FRASES_K[k][c]}"
        extras = []
        if k in ("K1", "K2", "K3", "K4"):
            ce, cd = cat.get((f"{k}_esq", EER)), cat.get((f"{k}_dir", EER))
            if {ce, cd} == {"acima", "abaixo"}:
                extras.append("o resultado depende do lado do controle")
        for met in (F1, EER_MESMO):
            cm = cat.get((k, met))
            if cm is not None and cm != c:
                extras.append(f"em {NOME_METRICA[met]}, o contraste fica em {cm}")
        out.append(frase + ("; " + "; ".join(extras) if extras else "") + ".")
    comb = frase_combinada_k1_k2(cat.get(("K1", EER)), cat.get(("K2", EER)))
    if comb:
        out.append(comb[0].upper() + comb[1:] + ".")
    if modelo == CNN:
        c5 = cat.get(("K5", EER))
        if any(cat.get((k, EER)) is not None and cat.get((k, EER)) != c5 for k in ("K5_08", "K5_125")):
            out.append("Sensibilidade do raio: a leitura depende do tamanho do disco e não deve ser generalizada.")
    return out


def frase_geometria(acao: str, g0: float, x: float, delta: float | None, l: Any, u: Any, cat: str | None, F: float,
                    reducao: bool) -> str:
    """Leitura 8: a frase de uma condição da geometria casada.

    Nas reduções (G1 a G3) a frase é a da especificação ("mudou o EER de X para Y%"); na fotometria, na combinação, na
    moldura cinza e no AdaBN, o verbo é um dos três desfechos, pela categoria do Δ ("reduziu", "não se distinguiu",
    "aumentou"). Com F < 0 acrescenta-se "afastou-se do EER do Thousand"; com F > 1, "ultrapassou o EER do Thousand".
    """
    numeros = (f"de {fmt_taxa(g0)} para {fmt_taxa(x)}% (Δ {fmt_pp(delta)} p.p. {fmt_ic(l, u)}), cobrindo a fração "
               f"{fmt_fracao(F)} da distância até o EER do Thousand")
    if reducao:
        frase = f"{acao} mudou o EER {numeros}"
    else:
        verbo = {"abaixo": "reduziu o EER", "inclui_zero": "não se distinguiu de G0 no EER",
                 "acima": "aumentou o EER"}.get(cat or "", "teve EER sem categoria")
        frase = f"{acao} {verbo}, {numeros}"
    if _finito(F) and F < 0:
        frase += "; afastou-se do EER do Thousand"
    elif _finito(F) and F > 1:
        frase += "; ultrapassou o EER do Thousand"
    return frase + "."


def frase_ultima_epoca(x: float, y: float, d: float, l: Any, u: Any, cat: str | None) -> str:
    """Leitura 9: última época contra a escolhida."""
    desf = {"acima": "maior", "inclui_zero": "não se distinguiu", "abaixo": "menor"}.get(cat or "", ND)
    return (f"O modelo da última época, dez épocas depois da escolhida, teve EER de teste {fmt_taxa(x)}% contra "
            f"{fmt_taxa(y)}% do escolhido (Δ {fmt_pp(d)} p.p. {fmt_ic(l, u)}; desfecho: {desf}). Nenhuma leitura muda a "
            "regra de seleção.")


def frase_fmr_realizada(fmr: float, nominal: float, cortes: Mapping[str, float]) -> str:
    """Leitura 7: FMR realizada no limiar de validação contra a nominal."""
    if not _finito(fmr):
        return ND
    if fmr > float(cortes["acima"]):
        return "a FMR realizada passou do dobro da nominal"
    if fmr < float(cortes["abaixo"]):
        return "ficou abaixo da metade da nominal"
    return "ficou entre a metade e o dobro da nominal"


#: Leitura 10: para cada redação, as grandezas e as categorias "a favor" e "contra"; as demais ficam "sem indicação".
CRITERIOS_REDACOES = (
    (REDACOES[0], [("K1", ["acima"], ["abaixo"]), ("K2", ["acima"], ["abaixo"]), ("K3", ["abaixo"], ["acima"]),
                   ("K4", ["abaixo"], ["acima"]), ("K5", ["abaixo"], ["acima"])]),
    (REDACOES[1], [("dR_cob_c", ["acima"], ["inclui_zero", "abaixo"]), ("dR_man_c", ["acima"], ["inclui_zero", "abaixo"])]),
    (REDACOES[2], [("K5", ["acima"], ["abaixo"]), ("dR_cob_c", ["inclui_zero"], ["acima"])]),
)
_NOME_GRANDEZA_REDACAO = {"dR_cob_c": "ΔEER de R_cob_c", "dR_man_c": "ΔEER de R_man_c"}
_NOME_CATEGORIA = {"acima": "acima", "abaixo": "abaixo", "inclui_zero": "inclui zero"}


def tabela_redacoes(cat: Mapping[str, str | None]) -> list[list[str]]:
    """Leitura 10: a tabela fixa das redações, preenchida com as categorias do agregado da CNN em EER (sem escolher).

    ``cat``: categorias de K1 a K5 e dos ΔEER de ``R_cob_c`` e ``R_man_c`` (chaves ``dR_cob_c`` e ``dR_man_c``). Cada
    grandeza entra na coluna "a favor" ou "contra" se a sua categoria observada está na lista da especificação; senão,
    em "demais" ("sem indicação").
    """
    out = []
    for red, criterios in CRITERIOS_REDACOES:
        favor, contra, demais = [], [], []
        for chave, a_favor, contra_ in criterios:
            c = cat.get(chave)
            rotulo = f"{_NOME_GRANDEZA_REDACAO.get(chave, chave)} {_NOME_CATEGORIA.get(c, ND) if c else ND}"
            (favor if c in a_favor else contra if c in contra_ else demais).append(rotulo)
        out.append([f"\"{red}\"", "; ".join(favor) or "nenhum", "; ".join(contra) or "nenhum",
                    ("sem indicação: " + "; ".join(demais)) if demais else "nenhum"])
    return out


# ---- Figuras (nenhuma contém pixels de imagem de olho) -------------------------------------------------------------

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figura_mapa(c: Consolidacao, mapa_linhas: Sequence[Mapping[str, Any]], pupila: tuple[float, float], titulo: str):
    plt = _plt()
    fig, eixos = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, preench in zip(eixos, ("cinza", "desfoque")):
        Z = np.full((5, 5), np.nan)
        for l in mapa_linhas:
            if l["escopo"] == AGREGADO and l["preenchimento"] == preench and l["metrica"] == "delta_eer" and _finito(l["valor"]):
                Z[int(l["linha"]) - 1, int(l["coluna"]) - 1] = 100.0 * float(l["valor"])
        im = ax.imshow(Z, extent=(0, 150, 150, 0), cmap="viridis")
        ax.plot([pupila[0]], [pupila[1]], marker="+", color="red", markersize=12)
        ax.set_title(f"ΔEER (p.p.), preenchimento {preench}", fontsize=9)
        ax.set_xlabel("coluna (px)")
        ax.set_ylabel("linha (px)")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(titulo, fontsize=9)
    fig.tight_layout()
    return fig


def figura_mapa_pupila(mpa: Mapping[str, Any], titulo: str):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4.6))
    cx, cy = mpa["centros_x"], mpa["centros_y"]
    passo = float(cx[1] - cx[0]) if len(cx) > 1 else 10.0
    im = ax.imshow(mpa["media"], extent=(cx[0] - passo / 2, cx[-1] + passo / 2, cy[-1] + passo / 2, cy[0] - passo / 2),
                   cmap="viridis")
    ax.plot([0], [0], marker="+", color="red", markersize=12)
    ax.set_xlabel("dx = centro da janela − centro da pupila (px)")
    ax.set_ylabel("dy (px)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="deslocamento médio do embedding")
    ax.set_title(titulo, fontsize=8)
    fig.tight_layout()
    return fig


def figura_barras(itens: Sequence[tuple[str, Any, Any, Any]], titulo: str, rotulo_y: str = "EER (%)"):
    """Barras de EER (ou outra taxa) com o IC de 95%."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(itens) + 2), 4))
    x = np.arange(len(itens))
    v = np.array([100.0 * float(i[1]) if _finito(i[1]) else np.nan for i in itens])
    lo = np.array([100.0 * float(i[2]) if _finito(i[2]) else np.nan for i in itens])
    hi = np.array([100.0 * float(i[3]) if _finito(i[3]) else np.nan for i in itens])
    ax.bar(x, v, color="#4C78A8")
    err = np.vstack([np.where(np.isfinite(lo), v - lo, 0), np.where(np.isfinite(hi), hi - v, 0)])
    ax.errorbar(x, v, yerr=err, fmt="none", ecolor="black", capsize=2, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([i[0] for i in itens], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel(rotulo_y)
    ax.set_title(titulo, fontsize=8)
    fig.tight_layout()
    return fig


def figura_robustez(linhas: Sequence[Mapping[str, Any]], modelo: str, pop: str, titulo: str):
    plt = _plt()
    fams = list(FAMILIAS_ROBUSTEZ)
    fig, eixos = plt.subplots(2, 5, figsize=(14, 5.5))
    p00 = [l for l in linhas if l["modelo"] == modelo and l["populacao"] == pop and l["escopo"] == AGREGADO and
           l["condicao"] == "P00" and l["metrica"] == EER]
    for ax, fam in zip(eixos.ravel(), fams):
        ls = sorted([l for l in linhas if l["modelo"] == modelo and l["populacao"] == pop and l["escopo"] == AGREGADO and
                     l["familia"] == fam and l["metrica"] == EER], key=lambda l: float(l["nivel"]))
        if not ls:
            ax.set_visible(False)
            continue
        x = [float(l["nivel"]) for l in ls]
        y = [100.0 * float(l["valor"]) for l in ls]
        lo = [100.0 * float(l["ic_inf"]) if _finito(l["ic_inf"]) else np.nan for l in ls]
        hi = [100.0 * float(l["ic_sup"]) if _finito(l["ic_sup"]) else np.nan for l in ls]
        ax.fill_between(x, lo, hi, color="#9ecae1", alpha=0.6)
        ax.plot(x, y, marker="o", color="#08519c", linewidth=1)
        for l in ls:
            if l["dentro_do_aumento"]:
                ax.axvline(float(l["nivel"]), color="#cccccc", linewidth=0.6, zorder=0)
        if p00:
            ax.axhline(100.0 * float(p00[0]["valor"]), color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(fam, fontsize=8)
        ax.tick_params(labelsize=7)
    eixos[0, 0].set_ylabel("EER (%)")
    eixos[1, 0].set_ylabel("EER (%)")
    fig.suptitle(titulo, fontsize=9)
    fig.tight_layout()
    return fig


# ---- Relatório ----------------------------------------------------------------------------------------------------

def _linha(rows: Sequence[Mapping[str, Any]], **kw) -> Mapping[str, Any] | None:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def consolidar(ex: comum.Execucao, p: Mapping[str, Any], folds: Sequence[int]) -> dict[str, Any]:
    """Parte ``consolidar``: lê todos os parciais e grava as saídas do bloco em ``results/`` (definições 16 a 33)."""
    c = Consolidacao(ex, p, folds)
    # ---- C16.1
    rep = tabela_reproducao(c)
    # ---- C16.2
    loc = consolidar_localizador(c)
    aud = gravar_auditoria(c, loc)
    # ---- C16.3
    cond_csv = tabela_condicoes_oclusao(c)
    ocl, _ = tabela_oclusao(c)
    con = tabela_contrastes(c)
    mapa = tabela_mapa(c)
    mapa_p, mapas_p = tabela_mapa_pupila(c)
    # ---- C16.4 a C16.6
    rob = tabela_robustez(c)
    geo, fr = tabela_geometria(c)
    ult = tabela_ultima_epoca(c)
    geo_par = {f"fold{k}": c.parcial("geometria", CNN, k).info["parametros"] for k in c.folds[CNN]}
    for k in c.folds[CNN]:
        g = c.parcial("geometria", CNN, k)
        geo_par[f"fold{k}"]["eer_thousand_integra_cpu"] = _v(g, POP_THOUSAND, "T", EER).ponto
    frases, cats = montar_leitura(c, rep, loc, ocl, con, mapa, rob, geo, fr, ult)
    corpo = relatorio_md(c, rep, loc, ocl, con, rob, geo, fr, ult, frases, cats, aud)
    conferir_termos(corpo)
    # ---- gravação
    leg = ex.legenda("")
    rot = lambda ls: [{"rotulo": ex.rotulo, **l} for l in ls]   # noqa: E731
    ex.csv("reproducao_inferencia.csv", rot(rep))
    ex.csv("localizador.csv", rot(loc["linhas"]))
    ex.csv("oclusao_condicoes.csv", rot(cond_csv))
    ex.csv("oclusao_metricas.csv", rot(ocl))
    ex.csv("oclusao_contrastes.csv", rot(con))
    ex.csv("oclusao_mapa.csv", rot(mapa))
    ex.csv("oclusao_mapa_pupila.csv", rot(mapa_p))
    ex.csv("robustez_metricas.csv", rot(rob))
    ex.csv("geometria_interval.csv", rot(geo))
    ex.json("geometria_parametros.json", {"por_fold": geo_par})
    ex.csv("ultima_epoca.csv", rot(ult))
    gravar_figuras(c, loc, ocl, mapa, mapas_p, rob, geo, ult)
    ex.relatorio("E1: oclusão por região, robustez a perturbações e geometria casada entre sensores (C16)", corpo)
    resumo = {"folds": c.folds, "folds_completos": c.completo, "controles_nao_conferidos": c.nao_conferidos,
              "controles_dos_parciais": resumo_controles(c), "controles_da_consolidacao": ex.controles,
              "localizador_total": _linha(loc["linhas"], escopo="total"), "categorias_contrastes": cats["contrastes"],
              "categorias_redacoes": cats["redacoes"], "principais": grandezas_principais(c, ocl, rob, geo, ult),
              "frases": frases, "auditoria": aud, "rotulo_legendas": leg}
    ex.json("resumo.json", resumo)
    return {"folds": c.folds, "folds_completos": c.completo, "controles_nao_conferidos": c.nao_conferidos,
            "n_parciais": len(c.parciais)}


def resumo_controles(c: Consolidacao) -> list[dict[str, Any]]:
    """Para ``resumo.json``: número de controles de cada procedência parcial e se todos passaram."""
    out = []
    for (parte, modelo, fold), par in sorted(c.parciais.items()):
        for proc in par.procedencias:
            out.append({"parte": parte, "modelo": modelo, "fold": fold, **proc})
    for k in c.folds[CNN]:
        q = dir_parcial(c.ex.dir_artefatos, "localizador", SEM_MODELO, k)
        proc = json.loads((q / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        out.append({"parte": "localizador", "modelo": SEM_MODELO, "fold": k,
                    "pasta": str(q.relative_to(c.ex.dir_artefatos)), "n_controles": len(proc["controles_de_regressao"]),
                    "todos_ok": all(x["ok"] for x in proc["controles_de_regressao"]), "nao_conferidos": [],
                    "codigo_id": proc.get("codigo_id")})
    return out


def grandezas_principais(c: Consolidacao, ocl, rob, geo, ult) -> dict[str, Any]:
    """Para ``resumo.json``: os EER agregados principais (com IC e categoria do Δ) de cada parte."""
    def pick(rows, **kw):
        l = _linha(rows, escopo=AGREGADO, metrica=EER, **kw)
        return None if l is None else {k: l.get(k) for k in ("valor", "ic_inf", "ic_sup", "delta", "delta_ic_inf",
                                                             "delta_ic_sup", "categoria_delta")}

    out: dict[str, Any] = {}
    for m in (CNN, RESNET):
        if not c.folds[m]:
            continue
        out[f"oclusao_{m}"] = {f"{pop}|{cn}": pick(ocl, modelo=m, populacao=pop, condicao=cn)
                               for pop, cn in ((POP_AMOSTRA, "O00"), (POP_REGIOES, "O00"), (POP_REGIOES, "R_cob_c"),
                                               (POP_REGIOES, "R_cob_d"), (POP_REGIOES, "R_man_c"), (POP_REGIOES, "R_man_d"))}
        out[f"robustez_{m}_P00"] = pick(rob, modelo=m, populacao=POP_BLOCO if m == CNN else POP_AMOSTRA, condicao="P00")
    out["geometria"] = {g: pick(geo, condicao=g) for g in GEOMETRIAS}
    l = _linha(ult, fold=AGREGADO, metrica=EER)
    out["ultima_epoca"] = None if l is None else {k: l[k] for k in ("valor_escolhida", "valor_ultima", "delta",
                                                                    "delta_ic_inf", "delta_ic_sup", "categoria_delta")}
    return out


def montar_leitura(c, rep, loc, ocl, con, mapa, rob, geo, fr, ult) -> tuple[dict[str, Any], dict[str, Any]]:
    """Leitura prevista 1 a 10, mecanicamente, a partir das categorias."""
    p = c.p
    lp = p["localizador"]["leitura"]
    frases: dict[str, Any] = {"oclusao_fixa": FRASE_OCLUSAO, "reproducao": frase_reproducao(rep)}
    frases["localizador"] = frases_localizador(_linha(loc["linhas"], escopo="total"), lp["faixas_falha"],
                                               lp["faixas_concordancia"], lp["margens_sobre_nula"])
    cats: dict[str, Any] = {"contrastes": {}}
    por_modelo = {}
    for m in (CNN, RESNET):
        if not c.folds[m]:
            continue
        cat = {(l["contraste"], l["metrica"]): l["categoria"] for l in con if l["modelo"] == m and l["escopo"] == AGREGADO}
        cats["contrastes"][m] = {f"{k}|{met}": v for (k, met), v in cat.items()}
        por_modelo[m] = cat
        absol = {cn: _linha(ocl, modelo=m, escopo=AGREGADO, populacao=POP_REGIOES, condicao=cn, metrica=EER)
                 for cn in ("O00", "R_cob_c", "R_cob_d")}
        frases[f"contrastes_{m}"] = frases_contrastes(cat, m) + [
            "EER na população regiões (agregado): " + "; ".join(
                f"{cn} {fmt_taxa(l['valor'])}% {fmt_ic(l['ic_inf'], l['ic_sup'], fmt_taxa)}" for cn, l in absol.items() if l)]
    if CNN in por_modelo and RESNET in por_modelo:
        dif = [k for k in ("K1", "K2", "K3", "K4", "K5") if por_modelo[CNN].get((k, EER)) != por_modelo[RESNET].get((k, EER))]
        frases["modelos"] = [f"{k}: os dois modelos reagiram de forma diferente" for k in dif]
    # ---- leitura 5: mapa e quadrados
    frases["mapa"] = frases_mapa(c, loc, mapa)
    frases["quadrados"] = frases_quadrados(c, ocl)
    # ---- leitura 7: robustez
    frases["robustez"] = {m: frases_robustez(c, rob, m) for m in (CNN, RESNET) if c.folds[m]}
    # ---- leitura 8: geometria
    frases["geometria"] = frases_geometria(c, geo, fr)
    # ---- leitura 9: última época
    l = _linha(ult, fold=AGREGADO, metrica=EER)
    frases["ultima_epoca"] = frase_ultima_epoca(l["valor_ultima"], l["valor_escolhida"], l["delta"], l["delta_ic_inf"],
                                                l["delta_ic_sup"], l["categoria_delta"]) if l else ND
    # ---- leitura 10: redações
    cr = {k: por_modelo.get(CNN, {}).get((k, EER)) for k in ("K1", "K2", "K3", "K4", "K5")}
    for cn in ("R_cob_c", "R_man_c"):
        l = _linha(ocl, modelo=CNN, escopo=AGREGADO, populacao=POP_REGIOES, condicao=cn, metrica=EER)
        cr[f"d{cn}"] = l["categoria_delta"] if l else None
    cats["redacoes"] = cr
    frases["redacoes"] = tabela_redacoes(cr)
    # ---- contagens descritivas de intervalos acima de zero
    frases["contagens"] = {m: sum(1 for l in ocl if l["modelo"] == m and l["escopo"] == AGREGADO and l["categoria_delta"] == "acima")
                           for m in (CNN, RESNET)}
    return frases, cats


def frases_mapa(c: Consolidacao, loc: Mapping[str, Any], mapa: Sequence[Mapping[str, Any]]) -> list[str]:
    """Leitura 5 (mapa): janela de maior ΔEER e de Δμ_G mais negativo por preenchimento, e a posição da pupila."""
    tot = _linha(loc["linhas"], escopo="total")
    mx, my = float(tot["mediana_cx"]), float(tot["mediana_cy"])
    out, escolhas = [], {}
    for preench in ("cinza", "desfoque"):
        def janela(met: str, maior: bool):
            ls = [l for l in mapa if l["escopo"] == AGREGADO and l["preenchimento"] == preench and l["metrica"] == met
                  and _finito(l["valor"])]
            ls.sort(key=lambda l: (int(l["linha"]), int(l["coluna"])))
            if not ls:
                return None
            alvo = max(l["valor"] for l in ls) if maior else min(l["valor"] for l in ls)
            return next(l for l in ls if l["valor"] == alvo)
        a, b = janela("delta_eer", True), janela("delta_cos_genuino", False)
        if a is None or b is None:
            continue
        escolhas[preench] = ((a["linha"], a["coluna"]), (b["linha"], b["coluna"]))
        for rot, l in (("maior ΔEER", a), ("Δμ_G mais negativo", b)):
            contem = janela_contem(int(l["linha"]), int(l["coluna"]), mx, my)
            out.append(f"Preenchimento {preench}: a janela de {rot} é a da linha {l['linha']} e coluna {l['coluna']} "
                       f"({fmt_pp(l['valor']) if rot == 'maior ΔEER' else fmt_cos(l['valor'])}); ela "
                       f"{'contém' if contem else 'não contém'} a posição mediana da pupila ({common.fmt_num(mx, 1)}; {common.fmt_num(my, 1)} px).")
    if len(escolhas) == 2:
        for i, rot in enumerate(("maior ΔEER", "Δμ_G mais negativo")):
            if escolhas["cinza"][i] != escolhas["desfoque"][i]:
                out.append(f"Cinza e desfoque apontam janelas diferentes para o {rot}.")
    return out


def frases_quadrados(c: Consolidacao, ocl: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Leitura 5 (quadrados): EER íntegro, com o centro coberto e só com ele visível; controles com a sobreposição."""
    out = {}
    for m in (CNN, RESNET):
        if not c.folds[m]:
            continue
        fr = []
        o = _linha(ocl, modelo=m, escopo=AGREGADO, populacao=POP_AMOSTRA, condicao="O00", metrica=EER)
        for s in c.p["oclusao"]["quadrado_central"]["lado_px"]:
            s = int(s)
            for suf, preench in (("c", "cinza"), ("d", "desfoque")):
                cob = _linha(ocl, modelo=m, escopo=AGREGADO, populacao=POP_AMOSTRA, condicao=f"Q{s}_cob_{suf}", metrica=EER)
                man = _linha(ocl, modelo=m, escopo=AGREGADO, populacao=POP_AMOSTRA, condicao=f"Q{s}_man_{suf}", metrica=EER)
                if o and cob and man:
                    fr.append(f"Preenchimento {preench}: o EER passou de {fmt_taxa(o['valor'])} para "
                              f"{fmt_taxa(cob['valor'])}% quando o centro de lado {s} foi coberto, e para "
                              f"{fmt_taxa(man['valor'])}% quando só ele ficou visível.")
            if m == CNN:
                ctl = []
                for lado, x0 in (("e", 0), ("d", LADO - s)):
                    for tipo in ("cob", "man"):
                        l = _linha(ocl, modelo=m, escopo=AGREGADO, populacao=POP_AMOSTRA, condicao=f"QS{lado}{s}_{tipo}_c",
                                   metrica=EER)
                        if l:
                            ctl.append(f"QS{lado}{s}_{tipo}_c {fmt_taxa(l['valor'])}%")
                sob = [sobreposicao_quadrado(s, 0), sobreposicao_quadrado(s, LADO - s)]
                fr.append(f"Controles laterais de lado {s} (cinza): {'; '.join(ctl)}; sobreposição fixa com o central de "
                          f"{fmt_taxa(sob[0])}% (esquerda) e {fmt_taxa(sob[1])}% (direita).")
                if s == 105:
                    fr.append(FRASE_SOBREPOSICAO_105[0].upper() + FRASE_SOBREPOSICAO_105[1:] + ".")
        out[m] = fr
    return out


def frases_robustez(c: Consolidacao, rob: Sequence[Mapping[str, Any]], modelo: str) -> list[str]:
    """Leitura 7: por família, o EER dentro e fora das faixas do aumento, os Δ acima de zero e a FMR realizada."""
    pop = POP_BLOCO if modelo == CNN else POP_AMOSTRA
    cortes = c.p["robustez"]["leitura_fmr_realizada"]
    out = []
    for fam in FAMILIAS_ROBUSTEZ:
        ls = sorted([l for l in rob if l["modelo"] == modelo and l["populacao"] == pop and l["escopo"] == AGREGADO and
                     l["familia"] == fam and l["metrica"] == EER], key=lambda l: float(l["nivel"]))
        if not ls:
            continue
        dentro = [l for l in ls if l["dentro_do_aumento"]]
        fora = [l for l in ls if not l["dentro_do_aumento"]]
        if dentro:
            vs = [l["valor"] for l in dentro]
            ds = [l["delta"] for l in dentro]
            pior = max(fora, key=lambda l: l["valor"]) if fora else None
            frase = (f"{fam}: dentro das faixas do aumento de treino, o EER agregado ficou entre {fmt_taxa(min(vs))} e "
                     f"{fmt_taxa(max(vs))}% (Δ de {fmt_pp(min(ds))} a {fmt_pp(max(ds))} p.p.)")
            if pior:
                frase += f"; fora delas, chegou a {fmt_taxa(pior['valor'])}% no nível {_nivel_txt(pior['nivel'])}"
        else:
            vs = [l["valor"] for l in ls]
            frase = (f"{fam}: todos os níveis desta família estão fora das faixas do aumento; o EER agregado foi de "
                     f"{fmt_taxa(min(vs))} a {fmt_taxa(max(vs))}%")
        na = sum(1 for l in dentro if l["categoria_delta"] == "acima")
        nf = sum(1 for l in fora if l["categoria_delta"] == "acima")
        frase += f". Níveis com o intervalo do Δ acima de zero: {na} de {len(dentro)} dentro e {nf} de {len(fora)} fora do aumento."
        for lim, nominal in (("fmr_0.01", 0.01), ("fmr_0.001", 0.001)):
            partes = []
            for l in ls:
                f = _linha(rob, modelo=modelo, populacao=pop, escopo=AGREGADO, condicao=l["condicao"],
                           metrica=taxa_no_limiar("fmr", lim))
                if f:
                    partes.append(f"nível {_nivel_txt(l['nivel'])}: {fmt_taxa(f['valor'])}%, "
                                  f"{frase_fmr_realizada(f['valor'], nominal, cortes[lim])}")
            frase += f" No limiar {lim}: " + "; ".join(partes) + "."
        out.append(frase)
    return out


ACOES_GEOMETRIA = {
    "G1": "Reduzir o conteúdo do Interval pelo fator 0,4", "G2": "Reduzir o conteúdo do Interval pelo fator 0,5",
    "G3": "Reduzir o conteúdo do Interval pelo fator 0,6",
    "G4": "Reduzir o conteúdo pelo fator 0,5 com a moldura cinza do leiaute do Thousand",
    "G5": "Igualar a fotometria do Interval à do treino do Thousand",
    "G6": "Igualar a fotometria e reduzir pelo fator 0,5 (combinação)",
    "G7": "O AdaBN sobre a original", "G8": "O AdaBN sobre a reduzida pelo fator 0,5",
    "G9": "O AdaBN sobre a combinação",
}


def frases_geometria(c: Consolidacao, geo: Sequence[Mapping[str, Any]], fr: Mapping) -> list[str]:
    """Leitura 8: frases da geometria casada no agregado."""
    out = []
    g0 = _linha(geo, escopo=AGREGADO, condicao="G0", metrica=EER)
    if g0 is None:
        return out
    gt = _linha(geo, escopo=AGREGADO, condicao="GT", metrica=EER)
    gt_muda = gt is not None and gt["categoria_delta"] in ("acima", "abaixo")
    cats = {}
    for cond, acao in ACOES_GEOMETRIA.items():
        l = _linha(geo, escopo=AGREGADO, condicao=cond, metrica=EER)
        if l is None:
            continue
        cats[cond] = l["categoria_delta"]
        frase = frase_geometria(acao, g0["valor"], l["valor"], l["delta"], l["delta_ic_inf"], l["delta_ic_sup"],
                                l["categoria_delta"], fr.get((AGREGADO, cond), float("nan")), cond in ("G1", "G2", "G3"))
        if cond in ("G7", "G8", "G9") and gt_muda:
            frase = frase[:-1] + "; a própria reestimação muda o desempenho no domínio de treino."
        out.append(frase)
    if len({cats.get("G1"), cats.get("G2"), cats.get("G3")}) > 1:
        out.append("O efeito depende do fator de redução.")
    if gt is not None:
        out.append(f"No próprio domínio (GT), o AdaBN levou o EER do Thousand a {fmt_taxa(gt['valor'])}% (Δ "
                   f"{fmt_pp(gt['delta'])} p.p. {fmt_ic(gt['delta_ic_inf'], gt['delta_ic_sup'])}; "
                   f"categoria {gt['categoria_delta'] or ND}).")
    out.append(FRASE_ADAPTACAO[0].upper() + FRASE_ADAPTACAO[1:] + ".")
    return out


def _tab_metricas(c: Consolidacao, rows: Sequence[Mapping[str, Any]], legenda: str, conds: Sequence[str], modelo: str,
                  pop: str, metricas: Sequence[str] = (EER, EER_MESMO, F1)) -> str:
    cab = ["Condição"] + [f"{NOME_METRICA.get(m, m)} (%)" for m in metricas] + ["ΔEER (p.p.) [IC]", "categoria"]
    ref = _linha(rows, modelo=modelo, escopo=AGREGADO, populacao=pop, metrica=metricas[0])
    if ref is not None:
        legenda += (f"; população {pop}: {ref['n_individuos']} indivíduos com imagens, {common.fmt_int(ref['n_genuinos'])} "
                    f"genuínos e {common.fmt_int(ref['n_impostores'])} impostores (somados nos folds); IC de 95%")
    linhas = []
    for cn in conds:
        vals = [_linha(rows, modelo=modelo, escopo=AGREGADO, populacao=pop, condicao=cn, metrica=m) for m in metricas]
        if vals[0] is None:
            continue
        linhas.append([cn] + [f"{fmt_taxa(v['valor'])} {fmt_ic(v['ic_inf'], v['ic_sup'], fmt_taxa)}" if v else ND
                              for v in vals]
                      + [f"{fmt_pp(vals[0]['delta'])} {fmt_ic(vals[0]['delta_ic_inf'], vals[0]['delta_ic_sup'])}",
                         vals[0]["categoria_delta"] or ND])
    return c.ex.tabela_md(cab, linhas, legenda)


def relatorio_md(c: Consolidacao, rep, loc, ocl, con, rob, geo, fr, ult, frases, cats, aud) -> str:
    """O relatório do bloco: tabelas, a leitura mecânica e a tabela fixa das redações."""
    ex = c.ex
    L: list[str] = []
    L += ["Todas as tabelas e figuras deste relatório são COMPLEMENTAR, post hoc. Folds numerados de 1 a 5 (índices 0 a 4).",
          f"Folds consolidados: CNN {[comum.rotulo_fold(k) for k in c.folds[CNN]]}; ResNet50 "
          f"{[comum.rotulo_fold(k) for k in c.folds[RESNET]]}." + ("" if c.completo else " **Consolidação parcial.**"), ""]
    if c.nao_conferidos:
        L += ["Controles não conferidos nesta consolidação: " + "; ".join(c.nao_conferidos) + ".", ""]
    # ---- C16.1
    L += ["## C16.1 — Reprodução da inferência", "", frases["reproducao"][0].upper() + frases["reproducao"][1:] + ".", ""]
    L.append(ex.tabela_md(["Modelo", "Fold", "Base", "Imagens", "1 − cos mín.", "EER CPU (%)", "EER ref. (%)",
                           "Dif. (p.p.)", "Imagens/s"],
                          [[NOME_MODELO[r["modelo"]], comum.rotulo_fold(int(r["fold"])), r["base"], r["n_imagens"],
                            f"{1.0 - float(r['cos_min']):.2e}".replace(".", ","), fmt_taxa(r["eer_cpu"]),
                            fmt_taxa(r["eer_publicado"] if r["eer_publicado"] is not None else r["eer_gravado"]),
                            fmt_pp(r["dif_eer"]), common.fmt_num(r["imagens_por_segundo"], 1)] for r in rep],
                          "C16.1: inferência em CPU contra os embeddings gravados (GPU)"))
    # ---- C16.2
    L += ["## C16.2 — Localizador", ""] + [f"- {s[0].upper() + s[1:]}." for s in frases["localizador"]] + [""]
    cab = ["Escopo", "Imagens", "Falha pupila", "Falha íris", "Sem controle", "Área reduzida", "Regiões",
           "Com open-iris", "p", "p0", "Spearman", "Mediana ρ_cache − ρ_B"]
    L.append(ex.tabela_md(cab, [[r["escopo"], r["n_imagens"], r["falha_pupila"], r["falha_iris"], r["sem_controle"],
                                 r["controle_area_reduzida"], r["n_regioes"], r["n_com_openiris"],
                                 common.fmt_num(r["fracao_concordante"], 3), common.fmt_num(r["fracao_concordante_nula"], 3),
                                 common.fmt_num(r["spearman"], 3), common.fmt_num(r["mediana_dif_razao"], 3)]
                                for r in loc["linhas"]],
                          "C16.2: localizador no cache e concordância com o open-iris (contagens exatas, sem intervalo)"))
    L += [f"Auditoria visual: {len(loc['auditoria'])} imagens sorteadas; " +
          ("folhas gravadas fora do controle de versão." if aud.get("folhas") else str(aud.get("nota", ""))), ""]
    # ---- C16.3
    L += ["## C16.3 — Oclusão", "", FRASE_OCLUSAO, "", FRASE_RESSALVA, ""]
    for m in (CNN, RESNET):
        if not c.folds[m]:
            continue
        conds_r = [cd.nome for cd in condicoes_oclusao(c.p) if cd.populacao == POP_REGIOES and m in cd.modelos]
        L.append(_tab_metricas(c, ocl, f"{NOME_MODELO[m]}: população regiões, agregado", ["O00"] + conds_r, m, POP_REGIOES))
        conds_q = [cd.nome for cd in condicoes_oclusao(c.p) if cd.familia in ("integra", "quadrado_central",
                                                                             "controle_quadrado") and m in cd.modelos]
        L.append(_tab_metricas(c, ocl, f"{NOME_MODELO[m]}: quadrados, amostra50, agregado", conds_q, m, POP_AMOSTRA))
        cab = ["Contraste", "EER (p.p.) [IC]", "cat.", "FNMR em FMR 1% (p.p.) [IC]", "cat.", "EER= (p.p.) [IC]", "cat."]
        linhas = []
        for k in sorted({l["contraste"] for l in con if l["modelo"] == m}, key=lambda s: (s[:2], s)):
            cel = []
            for met in (EER, F1, EER_MESMO):
                l = _linha(con, modelo=m, escopo=AGREGADO, contraste=k, metrica=met)
                cel += [f"{fmt_pp(l['valor'])} {fmt_ic(l['ic_inf'], l['ic_sup'])}" if l else ND, (l or {}).get("categoria") or ND]
            linhas.append([k] + cel)
        L.append(ex.tabela_md(cab, linhas, f"{NOME_MODELO[m]}: contrastes de região (agregado)"))
        L += [f"- {s}" for s in frases.get(f"contrastes_{m}", [])] + [""]
        L += [f"- {s}" for s in frases["quadrados"].get(m, [])] + [""]
    if frases.get("modelos"):
        L += [f"- {s}." for s in frases["modelos"]] + [""]
    L += ["Mapa da grade (CNN, agregado):", ""] + [f"- {s}" for s in frases["mapa"]] + [""]
    L += ["O mapa alinhado à pupila (fig_oclusao_mapa_pupila.png) é um reagrupamento descritivo da grade, sem intervalo; "
          "em oclusao_mapa_pupila.csv, dx_px e dy_px são os centros das classes de 10 px, e classes com menos de "
          f"{c.p['oclusao']['mapa_pupila']['n_min']} entradas ficam em branco.", ""]
    L += [f"Intervalos de Δ acima de zero (descritivo): CNN {frases['contagens'].get(CNN, 0)}, ResNet50 "
          f"{frases['contagens'].get(RESNET, 0)}. {FRASE_MULTIPLICIDADE}", ""]
    # ---- C16.4
    L += ["## C16.4 — Robustez a perturbações da sonda", "", FRASE_LADO_SONDA, "", FRASE_DECLARACAO_ROBUSTEZ, ""]
    for m, fs in frases["robustez"].items():
        L += [f"**{NOME_MODELO[m]}** ({'bloco de teste inteiro' if m == CNN else 'amostra50'}):", ""] + [f"- {s}" for s in fs] + [""]
    # ---- C16.5
    L += ["## C16.5 — Geometria casada e AdaBN no Interval", ""] + [f"- {s}" for s in frases["geometria"]] + [""]
    cab = ["Condição", "EER (%) [IC]", "ΔEER (p.p.) [IC]", "cat.", "F", "μ_I", "Norma do embedding médio"]
    linhas = []
    for cond in GEOMETRIAS:
        l = _linha(geo, escopo=AGREGADO, condicao=cond, metrica=EER)
        mi = _linha(geo, escopo=AGREGADO, condicao=cond, metrica=COS_I)
        nm = _linha(geo, escopo=AGREGADO, condicao=cond, metrica=NORMA)
        if l:
            linhas.append([cond, f"{fmt_taxa(l['valor'])} {fmt_ic(l['ic_inf'], l['ic_sup'], fmt_taxa)}",
                           f"{fmt_pp(l['delta'])} {fmt_ic(l['delta_ic_inf'], l['delta_ic_sup'])}" if l["delta"] is not None else ND,
                           l["categoria_delta"] or ND, fmt_fracao(l["fracao_recuperada"]),
                           fmt_cos(mi["valor"]) if mi else ND, fmt_cos(nm["valor"]) if nm else ND])
    L.append(ex.tabela_md(cab, linhas, "C16.5: Interval com geometria e fotometria casadas e AdaBN (agregado; GT no Thousand)"))
    # ---- C16.6
    L += ["## C16.6 — Última época contra época escolhida", "", frases["ultima_epoca"], ""]
    linhas = [[str(r["fold"]) if r["fold"] == AGREGADO else comum.rotulo_fold(int(r["fold"])), r["metrica"],
               fmt_taxa(r["valor_escolhida"]), fmt_taxa(r["valor_ultima"]),
               f"{fmt_pp(r['delta'])} {fmt_ic(r['delta_ic_inf'], r['delta_ic_sup'])}", r["categoria_delta"] or ND,
               fmt_taxa(r["val_eer_escolhida"]), fmt_taxa(r["val_eer_ultima"])] for r in ult if r["metrica"] == EER]
    L.append(ex.tabela_md(["Escopo", "Métrica", "Escolhida (%)", "Última (%)", "Δ (p.p.) [IC]", "cat.",
                           "EER val. escolhida (%)", "EER val. última (%)"], linhas, "C16.6: EER de teste por época"))
    # ---- leitura 10
    L += ["## Redação do que o sistema reconhece (para os autores)", "",
          "A tabela abaixo é impressa sem escolher, com as categorias do agregado da CNN em EER. A escolha é dos "
          "autores.", ""]
    L.append(ex.tabela_md(["Redação", "Resultados a favor", "Resultados contra", "Demais"], frases["redacoes"],
                          "Redações possíveis e as categorias observadas", alinhamento=["l", "l", "l", "l"]))
    return "\n".join(L)


def gravar_figuras(c: Consolidacao, loc, ocl, mapa, mapas_p, rob, geo, ult) -> None:
    """As oito figuras do bloco, com o rótulo na legenda; nenhuma tem pixels de imagem de olho."""
    plt = _plt()
    ex = c.ex
    tot = _linha(loc["linhas"], escopo="total")
    fig = figura_mapa(c, mapa, (float(tot["mediana_cx"]), float(tot["mediana_cy"])),
                      ex.legenda("C16.3: ΔEER por janela 30×30 (CNN, agregado; + = posição mediana da pupila)"))
    ex.figura(fig, "fig_oclusao_mapa.png")
    plt.close(fig)
    fig = figura_mapa_pupila(mapas_p[AGREGADO], ex.legenda("C16.3: deslocamento do embedding alinhado à pupila (CNN, agregado; descritivo)"))
    ex.figura(fig, "fig_oclusao_mapa_pupila.png")
    plt.close(fig)
    itens = []
    for m in (CNN, RESNET):
        for cd in condicoes_oclusao(c.p):
            if cd.familia in ("integra", "quadrado_central", "controle_quadrado") and m in cd.modelos and c.folds[m]:
                l = _linha(ocl, modelo=m, escopo=AGREGADO, populacao=POP_AMOSTRA, condicao=cd.nome, metrica=EER)
                if l:
                    itens.append((f"{NOME_MODELO[m]} {cd.nome}", l["valor"], l["ic_inf"], l["ic_sup"]))
    fig = figura_barras(itens, ex.legenda("C16.3: EER com quadrados centrais e controles (amostra50, agregado)"))
    ex.figura(fig, "fig_oclusao_quadrados.png")
    plt.close(fig)
    itens = []
    for m in (CNN, RESNET):
        for cd in condicoes_oclusao(c.p):
            if (cd.populacao == POP_REGIOES or cd.nome == "O00") and m in cd.modelos and c.folds[m]:
                l = _linha(ocl, modelo=m, escopo=AGREGADO, populacao=POP_REGIOES, condicao=cd.nome, metrica=EER)
                if l:
                    itens.append((f"{NOME_MODELO[m]} {cd.nome}", l["valor"], l["ic_inf"], l["ic_sup"]))
    fig = figura_barras(itens, ex.legenda("C16.3: EER com discos da íris e controles (população regiões, agregado)"))
    ex.figura(fig, "fig_oclusao_regioes.png")
    plt.close(fig)
    for m, nome in ((CNN, "fig_robustez_cnn.png"), (RESNET, "fig_robustez_resnet50.png")):
        pop = POP_BLOCO if m == CNN else POP_AMOSTRA
        fig = figura_robustez(rob, m, pop, ex.legenda(f"C16.4: EER contra a intensidade da perturbação da sonda "
                                                      f"({NOME_MODELO[m]}, {pop}, agregado; linhas cinza = dentro do aumento)"))
        ex.figura(fig, nome)
        plt.close(fig)
    itens = [(cd, l["valor"], l["ic_inf"], l["ic_sup"]) for cd in GEOMETRIAS
             for l in [_linha(geo, escopo=AGREGADO, condicao=cd, metrica=EER)] if l]
    fig = figura_barras(itens, ex.legenda("C16.5: EER do Interval por condição (GT no Thousand; agregado)"))
    ex.figura(fig, "fig_geometria_interval.png")
    plt.close(fig)
    itens = []
    for r in ult:
        if r["metrica"] == EER:
            rot = "agregado" if r["fold"] == AGREGADO else comum.rotulo_fold(int(r["fold"]))
            itens += [(f"{rot} escolhida", r["valor_escolhida"], None, None), (f"{rot} última", r["valor_ultima"], None, None)]
    fig = figura_barras(itens, ex.legenda("C16.6: EER de teste do modelo escolhido e do da última época"))
    ex.figura(fig, "fig_ultima_epoca.png")
    plt.close(fig)


# ============================================================================
# Linha de comando
# ============================================================================

def criar_parser():
    parser = comum.criar_parser(MODULO, DESCRICAO)
    parser.add_argument("--parte", required=True, choices=PARTES, help="parte do bloco (dependência 7)")
    parser.add_argument("--modelo", choices=(CNN, RESNET), default=None,
                        help="modelo (cnn ou resnet50); não se aplica a localizador e consolidar")
    parser.add_argument("--familias", nargs="+", default=None,
                        help="só na robustez: famílias deste processo (a robustez pode ser dividida; 'limpa' = P00)")
    parser.add_argument("--n-imagens-rascunho", type=int, default=None,
                        help=f"só com --rascunho: as N primeiras imagens de cada conjunto (1 a {N_MAX_RASCUNHO})")
    return parser


@dataclass
class Pedido:
    parte: str
    modelo: str
    folds: list[int]
    familias: list[str] | None
    n_rascunho: int | None


def resolver_argumentos(p: Mapping[str, Any], cfg, args) -> Pedido:
    """Confere a combinação de parte, modelo, folds e opções de rascunho (recusadas na execução oficial)."""
    parte = args.parte
    rascunho = args.rascunho is not None
    n = args.n_imagens_rascunho
    if n is not None:
        if not rascunho:
            raise comum.ErroComplementar("--n-imagens-rascunho só é aceito com --rascunho (a execução oficial usa os "
                                         "conjuntos inteiros)")
        if not (1 <= int(n) <= N_MAX_RASCUNHO):
            raise comum.ErroComplementar(f"--n-imagens-rascunho deve ficar entre 1 e {N_MAX_RASCUNHO}")
    if parte in ("localizador", "consolidar"):
        if args.modelo is not None:
            raise comum.ErroComplementar(f"a parte {parte} não tem modelo")
        modelo = SEM_MODELO
    else:
        modelo = args.modelo or CNN
        if modelo not in MODELOS_DA_PARTE[parte]:
            raise comum.ErroComplementar(f"a parte {parte} não roda com {modelo}")
    if args.familias and parte != "robustez":
        raise comum.ErroComplementar("--familias só se aplica à robustez")
    if args.familias:
        validas = set(FAMILIAS_ROBUSTEZ) | {FAMILIA_LIMPA}
        ruins = [f for f in args.familias if f not in validas]
        if ruins or len(set(args.familias)) != len(args.familias):
            raise comum.ErroComplementar(f"famílias inválidas ou repetidas: {args.familias}")
    todos = [int(k) for k in p["modelos"][CNN]["folds"]]
    if sorted(layout.folds(cfg)) != sorted(todos):
        raise comum.ErroComplementar(f"o perfil não tem os folds {todos} da seção {MODULO}")
    folds = comum.folds_pedidos(cfg, args.folds) if args.folds else []
    if parte == "consolidar":
        folds = sorted(dict.fromkeys(folds)) if folds else list(todos)
        if not rascunho and folds != todos:
            raise comum.ErroComplementar("a consolidação oficial usa os cinco folds")
    else:
        if len(folds) != 1:
            raise comum.ErroComplementar("cada processo roda uma parte, um modelo e um fold: passe --folds <K>")
        validos = [int(k) for k in p["modelos"][modelo]["folds"]] if modelo != SEM_MODELO else todos
        if folds[0] not in validos:
            raise comum.ErroComplementar(f"{modelo} só roda nos folds {validos}")
    return Pedido(parte, modelo, folds, list(args.familias) if args.familias else None,
                  None if n is None else int(n))


@cli_errors
def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada: ``--config``, ``--rascunho``, ``--folds``, ``--parte``, ``--modelo``, ``--familias`` e
    ``--n-imagens-rascunho``."""
    args = criar_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    p = comum.carregar_parametros(cfg, MODULO)
    pedido = resolver_argumentos(p, cfg, args)
    if pedido.parte == "consolidar":
        ex = comum.Execucao(cfg, MODULO, parametros=p, rascunho=args.rascunho)
        resumo = consolidar(ex, p, pedido.folds)
        ex.finalizar(resumo)
        print(f"[{ex.rotulo}] saídas em {ex.dir_saida}")
        return 0
    if pedido.parte in PARTES_COM_TF:
        preparar_ambiente_tf(p)
    ex = executar_parte(cfg, p, args.rascunho, pedido)
    print(f"[{ex.rotulo}] {pedido.parte} {pedido.modelo} fold {pedido.folds[0]}: procedência em {ex.dir_parcial}")
    return 0


def executar_parte(cfg, p: Mapping[str, Any], rascunho: Path | None, pedido: Pedido) -> ExecucaoParte:
    """Um processo de uma parte (dependência 7): executa, confere o controle 12 e grava a procedência parcial."""
    ex = ExecucaoParte(cfg, p, rascunho, pedido.parte, pedido.modelo, pedido.folds[0], pedido.familias)
    ctx = Contexto(ex, p, pedido.n_rascunho)
    if pedido.parte != "localizador":
        # Controle 12 ao fim da execução, antes da gravação das réplicas (a última escrita de cada parte), para que a
        # sua falha pare o processo sem gravar número novo.
        ex.antes_de_gravar = ctx.conferir_integridade_fim
    resumo = EXECUTORES[pedido.parte](ctx)
    if pedido.parte != "localizador" and not ctx.integridade_conferida:
        ctx.conferir_integridade_fim()
    resumo = {"parte": pedido.parte, "modelo": pedido.modelo, "fold": pedido.folds[0], "familias": pedido.familias,
              "n_imagens_rascunho": pedido.n_rascunho, "tf": ctx.tf_info,
              "controles_nao_conferidos": ctx.nao_conferidos, **(resumo or {})}
    ex.finalizar(common.to_jsonable(resumo))
    return ex


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
