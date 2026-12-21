"""C06 — E1 e E2: protocolo de uso (impostores do mesmo lado, referência fixa e políticas de tentativa).

Análise COMPLEMENTAR e post hoc do bloco C06 (item M06) do plano
``docs/registros/plano_analises_complementares_20261119.md``. A especificação, que este módulo implementa
definição por definição, está em ``docs/registros/plano_analises_complementares_20261119/C06_e1_uso.md`` e os
parâmetros na seção ``e1_uso`` de ``configs/complementar.yaml``. Nenhuma saída é teste de hipótese nem muda
decisão registrada em ``docs/protocolo.md``.

Mapa das definições (o número está na docstring de cada função):

* convenções — população e classe, ordem dos quadros, matriz densa, pares idênticos e população fixa de
  transações: :func:`classes_do_conjunto`, :func:`permutacao_da_classe`, :func:`quadros_por_posicao`,
  :func:`matriz_densa`, :func:`identicos_por_quadro`, :func:`populacao_genuina`;
* 1 — tabela de tentativas: :func:`estrutura_dos_pares`, :func:`linha_tentativas`;
* 2 — grade de políticas de tentativa: :func:`referencias`, :func:`escores_de_tentativa`, :func:`janelas`,
  :func:`montar_transacoes`, :func:`contagens_fta_transacao`, :func:`contagens_fta_tentativa`;
* 3 — referência fixa: :func:`transacoes_referencia_fixa`;
* 4 — impostores do mesmo lado: :func:`mascara_mesmo_lado`, :func:`pares_em_comum`;
* 5 — assimetria do casador de B: :func:`reescore_b`, :func:`descricao_assimetria`;
* 6 — várias capturas: :func:`template_nao_protegido`, :func:`escores_nao_protegidos`,
  :func:`palavras_das_amostras`, :func:`escores_protegidos`;
* 7 e incerteza — unidades, suporte, réplicas por fórmula e agregado: :func:`pontos_e_suporte`,
  :func:`razao_por_replica`, :func:`fta_tentativa_por_replica`, :func:`far_por_replica`,
  :func:`bootstrap_do_fold`, :func:`agregar`;
* leitura prevista: :func:`frase_regra_geral` e as funções ``frase_*``.

Execução oficial (cópia congelada, os cinco folds)::

    VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice -n 10 scripts/run_frozen.sh \
        execucoes/<cópia> -m irisauth.experiments.complementar.e1_uso --config configs/full.yaml

Rascunho (``--folds`` só é aceito com ``--rascunho``)::

    nice -n 10 .venv/bin/python -m irisauth.experiments.complementar.e1_uso --config configs/full.yaml \
        --rascunho <pasta> --folds 0
"""
from __future__ import annotations

import csv as _csv
import logging
import math
import re
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.config import load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.complementar import comum
from irisauth.metrics import biometric, bootstrap
from irisauth.metrics.bootstrap import Estimate

MODULO = "e1_uso"
BLOCO = 6
DESCRICAO = ("E1 e E2: protocolo de uso — impostores do mesmo lado, referência fixa e políticas de tentativa "
             "iguais para A e B (C06)")
log = logging.getLogger("irisauth.experiments.complementar.e1_uso")

ORDENS = ("indice", "sorteio")
ROTULO_ORDEM = {"indice": "por índice", "sorteio": "por sorteio"}
SISTEMAS_GRADE = ("A", "B")
ESCOPO_AGREGADO = "agregado"
TODAS = "todas"
OBS_SEM_CRUZAMENTO = "sem cruzamento (protocolo, seção 8.2)"
FRASE_SESSAO = "quadros da mesma sessão são substituto imperfeito de nova captura"
FRASE_A_NULA = "A tem FTE e FTA nulas por construção, porque não tem controle de qualidade, e não por robustez"
FRASE_K2 = "com k = 2, a referência de B pode ficar mais perto das tentativas que a de A"
FRASE_ORIENTACAO_B = ("nos escores gravados, a sonda de B é a imagem de menor índice (`idx_a`); nas transações "
                      "genuínas com referência no início da sequência, é a referência; nas impostoras, é a "
                      "referência em metade delas")
ROTULO_CICLO = "ciclo de vida do E2, outra amostra de imagens, tokens aleatórios"
PROTECOES = ("nao_protegido", "biohash_comprometido")
NOME_SISTEMA = {"cnn": "A", "openiris": "B", "resnet50": "ResNet50", "biohash_stolen": "BioHash (token comprometido)"}
ROTULO_PROTECAO = {"nao_protegido": "sem proteção", "biohash_comprometido": "BioHash de 128 bits, token comprometido"}
LIMIARES = ("a_priori_gravado", "recalibrado_validacao")
ROTULO_LIMIAR = {"a_priori_gravado": "limiar a priori gravado", "recalibrado_validacao": "limiar recalibrado na validação"}
METRICAS_ITEM6 = ("taxa_aceitacao_genuina", "frr", "far_realizada")
#: Valores pontuais da prévia ``previas/verif_bio/v6.py`` (item 3, "O que já foi visto"), em %, média dos folds.
PREVIA_V6 = {
    ("reject", "A", "eer"): 1.98, ("reject", "B", "eer"): 8.81, ("reject", "A_menos_B", "eer"): -6.82,
    ("reject", "A", "fnmr@fmr=0.001"): 10.02, ("reject", "B", "fnmr@fmr=0.001"): 9.11,
    ("reject", "A_menos_B", "fnmr@fmr=0.001"): 0.91,
    ("reject", "A", "fnmr@fmr=0.0001"): 22.42, ("reject", "B", "fnmr@fmr=0.0001"): 9.32,
}
PREVIA_V6_GENUINAS_SEM_B = 8.72
PREVIA_V6_DIFF_EER_FOLDS = (-8.45, -5.54)
#: Palavras vetadas no relatório (leitura prevista, "Restrições que valem para todo o relatório").
PALAVRAS_VETADAS = ("melhor", "pior", "supera", "vence", "não inferior", "superior", "inferior", "equivalente",
                    "significativo", "significativa", "margem", "δ", "δ₂")


# ============================================================================
# Utilidades puras
# ============================================================================

def _finito(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produto de matrizes sem os avisos espúrios do BLAS do macOS (mesma ideia de ``bootstrap._matmul``)."""
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("produto de matrizes com resultado não finito")
    return out


def para_float32(x: Any) -> np.ndarray:
    """Converte escores lidos em float64 de volta para float32 e confere que a conversão é exata."""
    x64 = np.asarray(x, dtype=np.float64)
    x32 = x64.astype(np.float32)
    if not np.array_equal(x32.astype(np.float64), x64, equal_nan=True):
        raise comum.ErroComplementar("a conversão dos escores de float64 para float32 não é exata")
    return x32


def iguais_bit_a_bit(a: Any, b: Any) -> bool:
    """Igualdade bit a bit de dois vetores de ponto flutuante do mesmo tipo, com ``NaN`` nas mesmas posições."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype.kind != "f":
        return False
    na, nb = np.isnan(a), np.isnan(b)
    if not np.array_equal(na, nb):
        return False
    tipo = {4: np.uint32, 8: np.uint64}[a.dtype.itemsize]
    return bool(np.array_equal(np.ascontiguousarray(a[~na]).view(tipo), np.ascontiguousarray(b[~nb]).view(tipo)))


def escopo_fold(fold: int) -> str:
    return f"fold{int(fold)}"


def rotulo_escopo(escopo: str, n_folds_agregados: int) -> str:
    if escopo == ESCOPO_AGREGADO:
        return f"Agregado ({n_folds_agregados} fold{'s' if n_folds_agregados != 1 else ''})"
    return comum.rotulo_fold(int(escopo.replace("fold", "")))


def alvo_da_metrica(metrica: str) -> float | None:
    """Alvo de uma métrica ``fnmr@fmr=<alvo>`` (``None`` para o EER)."""
    return float(metrica.split("=", 1)[1]) if metrica.startswith("fnmr@fmr=") else None


def nome_da_metrica(metrica: str, prefixo: str) -> str:
    """Nome de coluna: ``eer`` ou ``<prefixo>_<alvo>_lim_teste`` (definição "limiar recalibrado no teste")."""
    alvo = alvo_da_metrica(metrica)
    return "eer" if alvo is None else f"{prefixo}_{alvo:g}_lim_teste"


def nome_far_realizada(alvo: float) -> str:
    return f"far_realizada_{float(alvo):g}_lim_teste"


def fmt_pct(x: Any, casas: int = 2) -> str:
    """Definição 7: taxa em percentual (duas casas; FAR e FMR realizadas com quatro)."""
    return common.fmt_pct(x, casas)


def fmt_pp(x: Any) -> str:
    """Definição 7: diferença em p.p. com duas casas."""
    return common.fmt_num(100.0 * float(x), 2) if _finito(x) else common.MISSING


def fmt_ic(lo: Any, hi: Any, fmt=fmt_pct) -> str:
    return f"[{fmt(lo)}; {fmt(hi)}]"


def fmt_limiar(t: Any) -> str:
    """Definição 7: limiar com seis casas (completo no CSV)."""
    return common.fmt_num(t, 6)


def fmt_alvo(alvo: float) -> str:
    """Alvo de FAR ou FMR em percentual: 0,01 -> '1%', 0,001 -> '0,1%', 0,0001 -> '0,01%'."""
    texto = f"{100.0 * float(alvo):.4f}".rstrip("0").rstrip(".")
    return texto.replace(".", ",") + "%"


# ============================================================================
# Convenções: população, classe, ordem dos quadros, matriz densa e pares idênticos
# ============================================================================

@dataclass(frozen=True)
class Classes:
    """Convenção "População e classe": classes (olho de um indivíduo) de um conjunto de pares do Thousand.

    ``imagem[c, q]`` é o índice, em ``image_ids``, da imagem do quadro ``q`` da classe ``c``; ``sujeito[c]`` é o
    índice do indivíduo em ``subjects`` do conjunto de pares.
    """

    individuo: np.ndarray
    lado: np.ndarray
    sujeito: np.ndarray
    imagem: np.ndarray
    dataset: str

    @property
    def n(self) -> int:
        return int(self.individuo.size)

    def class_ids(self) -> list[str]:
        """``<base>:<indivíduo>:<olho>`` (``irisauth.protection.scenarios.class_ids_from_image_ids``)."""
        return [f"{self.dataset}:{i}:{l}" for i, l in zip(self.individuo, self.lado)]


def classes_do_conjunto(image_ids: Sequence[str], subjects: Sequence[str], quadros: int) -> Classes:
    """Convenção "População e classe" e a sua pré-condição.

    O indivíduo e o lado saem de ``comum.sujeito_e_olho``; o quadro, de ``comum.indice_de_quadro``. Cada classe
    tem de ter exatamente os quadros 0 a ``quadros − 1``, uma vez cada, em ordem crescente de índice; os
    ``image_ids`` têm de estar em ordem lexicográfica. Se não, :class:`comum.ErroComplementar`.
    """
    ids = np.asarray(image_ids).astype(str)
    if ids.size == 0:
        raise comum.ErroComplementar("conjunto de pares sem imagens")
    if not np.all(ids[:-1] < ids[1:]):
        raise comum.ErroComplementar("pré-condição dos quadros: image_ids fora da ordem lexicográfica")
    ind, lado, _ = comum.sujeito_e_olho(ids)
    quadro = comum.indice_de_quadro(ids)
    chave = np.char.add(np.char.add(ind, "/"), lado)
    inicio = np.flatnonzero(np.r_[True, chave[1:] != chave[:-1]])
    tam = np.diff(np.r_[inicio, ids.size])
    if np.unique(chave[inicio]).size != inicio.size:
        raise comum.ErroComplementar("pré-condição dos quadros: imagens de uma classe fora de sequência")
    if np.any(tam != int(quadros)):
        raise comum.ErroComplementar(
            f"pré-condição dos quadros: classes com {sorted(set(int(t) for t in tam))} imagens (esperado {quadros})")
    imagem = inicio[:, None] + np.arange(int(quadros))[None, :]
    if not np.array_equal(quadro[imagem], np.broadcast_to(np.arange(int(quadros)), imagem.shape)):
        raise comum.ErroComplementar(
            f"pré-condição dos quadros: alguma classe não tem os quadros 0 a {int(quadros) - 1} em ordem de índice")
    pos = {str(s): i for i, s in enumerate(np.asarray(subjects).astype(str))}
    try:
        sujeito = np.asarray([pos[str(i)] for i in ind[inicio]], dtype=np.int64)
    except KeyError as exc:
        raise comum.ErroComplementar(f"indivíduo {exc} ausente de subjects") from exc
    return Classes(individuo=ind[inicio], lado=lado[inicio], sujeito=sujeito, imagem=imagem.astype(np.int64),
                   dataset=ids[0].split("/")[0])


def permutacao_da_classe(individuo: str, lado: str, quadros: int = 10, indice_semente: int = 1,
                         codigo_lado: Mapping[str, int] | None = None) -> np.ndarray:
    """Convenção "Ordem dos quadros" (por sorteio): π_c = ``comum.gerador(6, 1, indivíduo, lado).permutation(10)``.

    É ``SeedSequence([20261215, 6, 1, indivíduo, lado])``, com o indivíduo como inteiro ("073" vira 73) e o lado
    L = 0, R = 1. A permutação pertence à classe: a mesma para A e B, em todos os folds, no teste e na validação.
    """
    codigo = dict(codigo_lado or {"L": 0, "R": 1})
    return comum.gerador(BLOCO, int(indice_semente), int(individuo), int(codigo[str(lado)])).permutation(int(quadros))


def quadros_por_posicao(classes: Classes, ordem: str, indice_semente: int = 1,
                        codigo_lado: Mapping[str, int] | None = None) -> np.ndarray:
    """Convenção "Ordem dos quadros": ``(C, Q)`` com o quadro da posição p de cada classe.

    Por índice, a posição p contém o quadro p; por sorteio, o quadro π_c[p].
    """
    Q = classes.imagem.shape[1]
    if ordem == "indice":
        return np.broadcast_to(np.arange(Q), (classes.n, Q)).copy()
    if ordem == "sorteio":
        return np.stack([permutacao_da_classe(i, l, Q, indice_semente, codigo_lado)
                         for i, l in zip(classes.individuo, classes.lado)]).astype(np.int64)
    raise comum.ErroComplementar(f"ordem desconhecida: {ordem!r}")


def imagens_por_posicao(classes: Classes, quadros_pos: np.ndarray) -> np.ndarray:
    """``(C, Q)``: índice da imagem da posição p de cada classe (na ordem da própria classe)."""
    return np.take_along_axis(classes.imagem, np.asarray(quadros_pos, dtype=np.int64), axis=1)


def matriz_densa(n_imagens: int, idx_a: np.ndarray, idx_b: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Convenção "Matriz densa": ``n × n`` float32 com o escore gravado em (idx_a, idx_b) e (idx_b, idx_a).

    As posições sem par (diagonal, olho esquerdo × direito do mesmo indivíduo e pares de arquivos idênticos)
    ficam ``NaN``; quem diz se o par existe é :func:`matriz_de_existencia`.
    """
    s = np.asarray(score)
    if s.dtype != np.float32:
        raise comum.ErroComplementar("a matriz densa recebe escores float32")
    D = np.full((int(n_imagens), int(n_imagens)), np.nan, dtype=np.float32)
    D[idx_a, idx_b] = s
    D[idx_b, idx_a] = s
    return D


def matriz_de_existencia(n_imagens: int, idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
    """Convenção "Matriz densa": matriz booleana dos pares existentes (simétrica, diagonal falsa)."""
    E = np.zeros((int(n_imagens), int(n_imagens)), dtype=bool)
    E[idx_a, idx_b] = True
    E[idx_b, idx_a] = True
    return E


def identicos_por_quadro(existe: np.ndarray, classes: Classes) -> np.ndarray:
    """Convenção "Par de arquivos idênticos": ``(C, Q, Q)``, verdadeiro onde o par da mesma classe não existe.

    É o par de duas imagens da mesma classe que não está entre os genuínos de ``data/pairs`` (a diagonal não
    conta). Nenhum hash de conteúdo é recalculado.
    """
    img = classes.imagem
    blocos = existe[img[:, :, None], img[:, None, :]]
    ident = ~blocos
    Q = img.shape[1]
    ident[:, np.arange(Q), np.arange(Q)] = False
    return ident


def identicos_por_posicao(ident_q: np.ndarray, quadros_pos: np.ndarray) -> np.ndarray:
    """``(C, Q, Q)``: pares idênticos indexados por posição (na ordem de cada classe)."""
    c = np.arange(ident_q.shape[0])[:, None, None]
    return ident_q[c, quadros_pos[:, :, None], quadros_pos[:, None, :]]


def populacao_genuina(ident_pos: np.ndarray, inicios: Sequence[int], cadastro: Sequence[int], janela: int) -> np.ndarray:
    """Convenção "População fixa de transações genuínas (itens 2 e 6)": ``(C, |S|)`` booleana.

    A transação genuína da classe c que começa na posição s entra se e só se nenhuma imagem das posições
    s, …, s + janela − 1 forma par de arquivos idênticos com alguma imagem das posições de cadastro permitidas.
    """
    Q = ident_pos.shape[1]
    cad = np.asarray(cadastro, dtype=np.int64)
    out = []
    for s in inicios:
        s = int(s)
        if s + int(janela) > Q or (cad.size and s <= cad.max()):
            raise comum.ErroComplementar(f"início {s} incompatível com a janela {janela} e o cadastro {list(cad)}")
        bloco = ident_pos[:, s:s + int(janela), :][:, :, cad]
        out.append(~bloco.any(axis=(1, 2)))
    return np.stack(out, axis=1)


@dataclass(frozen=True)
class IndiceDePares:
    """Busca da linha de um par (i, j) do conjunto gravado (chave min·n + max, ordenada)."""

    chaves: np.ndarray
    ordem: np.ndarray
    n: int

    @classmethod
    def de(cls, idx_a: np.ndarray, idx_b: np.ndarray, n_imagens: int) -> "IndiceDePares":
        chaves = np.asarray(idx_a, dtype=np.int64) * int(n_imagens) + np.asarray(idx_b, dtype=np.int64)
        ordem = np.argsort(chaves, kind="stable")
        return cls(chaves=chaves[ordem], ordem=ordem, n=int(n_imagens))

    def linhas(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Linha de cada par (i, j) no conjunto gravado; :class:`comum.ErroComplementar` se algum não existe."""
        i = np.asarray(i, dtype=np.int64)
        j = np.asarray(j, dtype=np.int64)
        q = np.minimum(i, j) * self.n + np.maximum(i, j)
        pos = np.searchsorted(self.chaves, q)
        ok = pos < self.chaves.size
        ok[ok] = self.chaves[pos[ok]] == q[ok]
        if not ok.all():
            raise comum.ErroComplementar(f"{int((~ok).sum())} pares pedidos não existem no conjunto gravado")
        return self.ordem[pos]


# ============================================================================
# Definição 1: tabela de tentativas
# ============================================================================

def estrutura_dos_pares(pairs) -> dict[str, Any]:
    """Definição 1 e controles 1 e 13: contagens de um conjunto de pares, tiradas do ``meta`` e dos arrays.

    Dos ``image_ids``: os pares olho esquerdo × olho direito do mesmo indivíduo fora da população (soma, sobre
    os indivíduos, de imagens do olho esquerdo × imagens do direito). De ``idx_a``, ``idx_b`` e do lado: os
    impostores do mesmo lado e de lados opostos. Também as conferências de estrutura dos controles 1 e 13.
    """
    ids = np.asarray(pairs.image_ids).astype(str)
    N = int(ids.size)
    ind, lado, _ = comum.sujeito_e_olho(ids)
    chave = np.char.add(np.char.add(ind, "/"), lado)
    _, cls = np.unique(chave, return_inverse=True)
    sujeitos, suj = np.unique(ind, return_inverse=True)
    esquerdo = lado == "L"
    ia = np.asarray(pairs.idx_a, dtype=np.int64)
    ib = np.asarray(pairs.idx_b, dtype=np.int64)
    lab = np.asarray(pairs.label)
    gen = lab == 1
    mesma_classe = cls[ia] == cls[ib]
    mesmo_ind = suj[ia] == suj[ib]
    pos = {str(s): i for i, s in enumerate(np.asarray(pairs.subjects).astype(str))}
    suj_pares = np.asarray([pos.get(str(s), -1) for s in ind], dtype=np.int64)   # índice em subjects de cada imagem
    n_cls = np.bincount(cls).astype(np.int64)
    n_ind = np.bincount(suj).astype(np.int64)
    n_l = np.bincount(suj[esquerdo], minlength=sujeitos.size).astype(np.int64)
    n_r = np.bincount(suj[~esquerdo], minlength=sujeitos.size).astype(np.int64)
    possiveis_mesma_classe = int((n_cls * (n_cls - 1) // 2).sum())
    possiveis_entre_individuos = N * (N - 1) // 2 - int((n_ind * (n_ind - 1) // 2).sum())
    unicos = int(np.unique(ia * N + ib).size)
    imp = ~gen
    mesmo_lado = imp & (esquerdo[ia] == esquerdo[ib])
    return {
        "n_imagens": N,
        "n_individuos": int(sujeitos.size),
        "n_classes": int(n_cls.size),
        "n_genuinos": int(gen.sum()),
        "n_impostores": int(imp.sum()),
        "n_pares": int(lab.size),
        "pares_unicos": unicos == int(lab.size),
        "idx_a_menor": bool(np.all(ia < ib)),
        "rotulos_coerentes": bool(np.array_equal(gen, mesma_classe) and not np.any(mesmo_ind & imp)),
        "subj_coerentes": bool(np.array_equal(suj_pares[ia], np.asarray(pairs.subj_a, dtype=np.int64))
                               and np.array_equal(suj_pares[ib], np.asarray(pairs.subj_b, dtype=np.int64))),
        "ausentes_mesma_classe": possiveis_mesma_classe - int(gen.sum()),
        "possiveis_entre_individuos": possiveis_entre_individuos,
        "n_pares_olhos_opostos_mesmo_individuo": int((n_l * n_r).sum()),
        "n_impostores_mesmo_lado": int(mesmo_lado.sum()),
        "n_impostores_lados_opostos": int(imp.sum() - mesmo_lado.sum()),
    }


def linha_tentativas(nome: str, pairs, est: Mapping[str, Any], falhas_b: Mapping[str, Any] | None) -> dict:
    """Definição 1: uma linha de ``tentativas.csv``. ``falhas_b`` é ``None`` nos conjuntos de validação."""
    meta = dict(pairs.meta)
    fold = meta.get("fold")
    linha = {
        "conjunto": nome, "base": meta.get("dataset"), "fold": fold, "parte": meta.get("part") or "all",
        "n_individuos": meta.get("n_subjects"), "n_classes": meta.get("n_classes", est["n_classes"]),
        "n_imagens": meta.get("n_images", est["n_imagens"]), "n_genuinos": meta.get("n_genuine"),
        "n_genuinos_identicos_excluidos": meta.get("n_genuine_identical_excluded"),
        "n_impostores": meta.get("n_impostor"), "n_impostores_disponiveis": meta.get("n_impostor_available"),
        "impostores_amostrados": meta.get("impostor_sampled"),
        "n_impostores_identicos_excluidos": meta.get("n_impostor_identical_excluded"),
        "n_pares_olhos_opostos_mesmo_individuo": est["n_pares_olhos_opostos_mesmo_individuo"],
        "n_impostores_mesmo_lado": est["n_impostores_mesmo_lado"],
        "n_impostores_lados_opostos": est["n_impostores_lados_opostos"],
    }
    if falhas_b is None:
        linha.update(b_pontuado=False, b_n_imagens_sem_template="B não pontuado",
                     b_n_genuinos_sem_comparacao="B não pontuado", b_n_impostores_sem_comparacao="B não pontuado")
    else:
        linha.update(b_pontuado=True, b_n_imagens_sem_template=int(falhas_b["n_images_without_template"]),
                     b_n_genuinos_sem_comparacao=int(falhas_b["n_genuine_not_compared"]),
                     b_n_impostores_sem_comparacao=int(falhas_b["n_impostor_not_compared"]))
    return linha


# ============================================================================
# Definição 2: grade de políticas de tentativa
# ============================================================================

@dataclass(frozen=True)
class Transacoes:
    """Definição 2 (e 6): índices de uma população de transações, genuínas primeiro.

    Genuína: (classe ``gen_c``, início ``gen_s``). Impostora: (classe reivindicada ``imp_c``, classe apresentada
    ``imp_d``, início ``imp_s``), com ``imp_d`` de outro indivíduo. ``subj_a`` é o indivíduo da classe reivindicada
    e ``subj_b`` o da apresentada (índices em ``subjects``).
    """

    gen_c: np.ndarray
    gen_s: np.ndarray
    imp_c: np.ndarray
    imp_d: np.ndarray
    imp_s: np.ndarray
    label: np.ndarray
    subj_a: np.ndarray
    subj_b: np.ndarray
    n_retiradas: int

    @property
    def n_genuinas(self) -> int:
        return int(self.gen_c.size)

    @property
    def n_impostoras(self) -> int:
        return int(self.imp_c.size)


def montar_transacoes(sujeito_da_classe: np.ndarray, pop: np.ndarray | None, n_inicios: int) -> Transacoes:
    """Definição 2, "Transações genuínas" e "Transações impostoras" (e as populações do item 6).

    Genuínas: as (c, s) da população fixa ``pop`` (``None`` = genuínas não formadas, como na validação do item 6).
    Impostoras: toda classe reivindicada c, toda classe d de outro indivíduo (dos dois lados) e todo início.
    """
    suj = np.asarray(sujeito_da_classe, dtype=np.int64)
    if pop is None:
        gen_c = gen_s = np.zeros(0, dtype=np.int64)
        retiradas = 0
    else:
        gen_c, gen_s = np.nonzero(pop)
        retiradas = int(pop.size - int(pop.sum()))
    cc, dd = np.nonzero(suj[:, None] != suj[None, :])
    nS = int(n_inicios)
    imp_c = np.repeat(cc, nS)
    imp_d = np.repeat(dd, nS)
    imp_s = np.tile(np.arange(nS), cc.size)
    label = np.concatenate([np.ones(gen_c.size, np.int8), np.zeros(imp_c.size, np.int8)])
    subj_a = np.concatenate([suj[gen_c], suj[imp_c]]).astype(np.int32)
    subj_b = np.concatenate([suj[gen_c], suj[imp_d]]).astype(np.int32)
    return Transacoes(gen_c=gen_c.astype(np.int64), gen_s=gen_s.astype(np.int64), imp_c=imp_c, imp_d=imp_d,
                      imp_s=imp_s, label=label, subj_a=subj_a, subj_b=subj_b, n_retiradas=retiradas)


def referencias(tem_template_pos: np.ndarray, k: int) -> np.ndarray:
    """Definição 2, "Política de cadastro k": posição da referência de cada classe, ou −1 (evento de FTE).

    É a menor posição p ∈ {0, …, k − 1} cuja imagem tem template no sistema.
    """
    sub = np.asarray(tem_template_pos, dtype=bool)[:, :int(k)]
    tem = sub.any(axis=1)
    return np.where(tem, np.argmax(sub, axis=1), -1).astype(np.int64)


def imagem_de_referencia(pos_img: np.ndarray, ref_pos: np.ndarray) -> np.ndarray:
    """Índice da imagem de referência de cada classe (−1 se a classe não é cadastrada)."""
    ok = ref_pos >= 0
    out = np.full(ref_pos.shape, -1, dtype=np.int64)
    out[ok] = pos_img[np.flatnonzero(ok), ref_pos[ok]]
    return out


def escores_de_tentativa(D: np.ndarray, ref_img: np.ndarray, pos_img: np.ndarray) -> np.ndarray:
    """Definição 2, "Escore de tentativa": ``(C, C, Q)`` com ``D[referência de c, imagem da posição p de d]``.

    É o escore gravado do par na matriz densa; nenhuma tentativa é recalculada. A linha de uma classe sem
    cadastro é toda ``NaN``.
    """
    C, Q = pos_img.shape
    out = np.full((ref_img.size, C, Q), np.nan, dtype=np.float32)
    ok = ref_img >= 0
    if ok.any():
        out[ok] = D[ref_img[ok]][:, pos_img]
    return out


def janelas(G: np.ndarray, inicios: Sequence[int], n: int) -> np.ndarray:
    """Definição 2, "Escore de transação": ``np.fmax.reduce`` sobre as n tentativas de cada início.

    ``G`` tem a última dimensão nas posições; devolve ``(..., |S|)``. O resultado é o maior escore finito e é
    ``NaN`` quando nenhuma das n tentativas tem escore.
    """
    return np.stack([np.fmax.reduce(G[..., int(s):int(s) + int(n)], axis=-1) for s in inicios], axis=-1)


def escores_das_transacoes(W: np.ndarray, tr: Transacoes) -> np.ndarray:
    """Vetor de escores de transação alinhado a ``tr`` (genuínas primeiro), a partir de ``W`` = (C, C, |S|)."""
    return np.concatenate([W[tr.gen_c, tr.gen_c, tr.gen_s], W[tr.imp_c, tr.imp_d, tr.imp_s]]).astype(np.float32)


def contagens_fta_transacao(tem_template_pos: np.ndarray, tr: Transacoes, inicios: Sequence[int], n: int,
                            n_sujeitos: int) -> tuple[np.ndarray, np.ndarray]:
    """Definição 2, "FTA por transação": por indivíduo, transações genuínas sem nenhuma imagem com template (w_s)
    e total de transações genuínas (g_s), inclusive as de classes não cadastradas."""
    ini = np.asarray(inicios, dtype=np.int64)[tr.gen_s]
    cols = ini[:, None] + np.arange(int(n))[None, :]
    sem = ~np.asarray(tem_template_pos, dtype=bool)[tr.gen_c[:, None], cols].any(axis=1)
    suj = tr.subj_a[:tr.n_genuinas]
    return (np.bincount(suj[sem], minlength=n_sujeitos).astype(np.float64),
            np.bincount(suj, minlength=n_sujeitos).astype(np.float64))


def contagens_fta_tentativa(tem_template_img: np.ndarray, sujeito_img: np.ndarray, n_sujeitos: int) -> tuple[np.ndarray, np.ndarray]:
    """Definição 2, "FTA por tentativa": imagens sem template (f_s) e imagens (n_s) de cada indivíduo."""
    sem = ~np.asarray(tem_template_img, dtype=bool)
    return (np.bincount(sujeito_img[sem], minlength=n_sujeitos).astype(np.float64),
            np.bincount(sujeito_img, minlength=n_sujeitos).astype(np.float64))


# ============================================================================
# Definição 3: referência fixa
# ============================================================================

@dataclass(frozen=True)
class TransacoesReferenciaFixa:
    """Definição 3: (classe, quadro) genuínas e (classe reivindicada, classe apresentada, quadro) impostoras."""

    gen_c: np.ndarray
    gen_q: np.ndarray
    imp_c: np.ndarray
    imp_d: np.ndarray
    imp_q: np.ndarray
    label: np.ndarray
    subj_a: np.ndarray
    subj_b: np.ndarray
    n_fora: int


def transacoes_referencia_fixa(classes: Classes, existe: np.ndarray, quadro_ref: int,
                               quadros_sonda: Sequence[int]) -> TransacoesReferenciaFixa:
    """Definição 3: referência no quadro 00, uma tentativa, ordem por índice.

    Genuínas: uma por quadro de 01 a 09 da mesma classe; os pares de arquivos idênticos ao quadro 00 não existem
    e ficam fora. Impostoras: a referência de c contra cada imagem dos quadros 01 a 09 de cada classe de outro
    indivíduo.
    """
    img = classes.imagem
    qs = np.asarray(quadros_sonda, dtype=np.int64)
    ref = img[:, int(quadro_ref)]
    ex = existe[ref[:, None], img[:, qs]]
    gc, gi = np.nonzero(ex)
    suj = classes.sujeito
    cc, dd = np.nonzero(suj[:, None] != suj[None, :])
    imp_c = np.repeat(cc, qs.size)
    imp_d = np.repeat(dd, qs.size)
    imp_q = np.tile(qs, cc.size)
    label = np.concatenate([np.ones(gc.size, np.int8), np.zeros(imp_c.size, np.int8)])
    return TransacoesReferenciaFixa(
        gen_c=gc, gen_q=qs[gi], imp_c=imp_c, imp_d=imp_d, imp_q=imp_q, label=label,
        subj_a=np.concatenate([suj[gc], suj[imp_c]]).astype(np.int32),
        subj_b=np.concatenate([suj[gc], suj[imp_d]]).astype(np.int32),
        n_fora=int(ex.size - int(ex.sum())))


def pares_da_referencia_fixa(classes: Classes, tr: TransacoesReferenciaFixa, quadro_ref: int) -> tuple[np.ndarray, np.ndarray]:
    """Imagens (referência, sonda) de cada transação da definição 3, alinhadas a ``tr``."""
    img = classes.imagem
    ref = np.concatenate([img[tr.gen_c, quadro_ref], img[tr.imp_c, quadro_ref]])
    sonda = np.concatenate([img[tr.gen_c, tr.gen_q], img[tr.imp_d, tr.imp_q]])
    return ref, sonda


def escores_referencia_fixa(D: np.ndarray, tem_template_img: np.ndarray, ref: np.ndarray, sonda: np.ndarray) -> np.ndarray:
    """Definição 3: escore gravado de cada transação; ``NaN`` se o quadro 00 não tem template (classe sem cadastro)."""
    s = D[ref, sonda].astype(np.float32)
    s[~np.asarray(tem_template_img, dtype=bool)[ref]] = np.nan
    return s


# ============================================================================
# Definição 4: impostores do mesmo lado
# ============================================================================

def mascara_mesmo_lado(label: np.ndarray, lado_img: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
    """Definição 4, leitura "mesmo lado": todos os genuínos e os impostores com lado(idx_a) = lado(idx_b)."""
    return (np.asarray(label) == 1) | (lado_img[idx_a] == lado_img[idx_b])


def pares_em_comum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Definição 4 (b) e convenção "pares em comum": os dois escores viram ``NaN`` onde algum dos dois falta."""
    falta = np.isnan(a) | np.isnan(b)
    return (np.where(falta, np.nan, a).astype(np.float32), np.where(falta, np.nan, b).astype(np.float32))


# ============================================================================
# Definição 5: assimetria do casador de B
# ============================================================================

def reescore_b(codes, rows: np.ndarray, sonda: np.ndarray, galeria: np.ndarray, params_casador, chunk: int,
               block: int, threads: int) -> np.ndarray:
    """Definição 5: ``hamming.score_pairs(iris_codes, mask_codes, ok, code_shape, rows[sonda], rows[galeria], ...)``.

    Com ``sonda = idx_b`` e ``galeria = idx_a`` é o escore trocado; com ``sonda = idx_a`` (controle 8), o reescore na
    orientação gravada.
    """
    from irisauth.baseline import hamming

    # DESVIO DA ESPECIFICAÇÃO (fato): a especificação escreve a chamada com ``params, chunk, threads, block``
    # posicionais, mas na assinatura real o argumento depois de ``threads`` é ``progress``; a chamada usa nomes.
    return hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape, rows[sonda],
                               rows[galeria], params=params_casador, chunk=int(chunk), threads=int(threads),
                               progress=None, block=int(block))


def descricao_assimetria(trocado: np.ndarray, gravado: np.ndarray, label: np.ndarray, dois_templates: np.ndarray,
                         quantis: Sequence[float] = (0.5, 0.99)) -> list[dict]:
    """Definição 5, "Descrição": por tipo de par, entre os pares em que as duas imagens têm template.

    Número e fração de pares com escore trocado diferente do gravado (desigualdade float32), média de
    (trocado − gravado) em float64, e mediana, quantil de 99% e máximo de |trocado − gravado|
    (``np.quantile(..., method="linear")`` em float64).
    """
    out = []
    for tipo, valor in (("genuino", 1), ("impostor", 0)):
        sel = np.asarray(dois_templates, dtype=bool) & (np.asarray(label) == valor)
        t, g = trocado[sel], gravado[sel]
        n = int(sel.sum())
        d = t.astype(np.float64) - g.astype(np.float64)
        ad = np.abs(d)
        q = np.quantile(ad, list(quantis), method="linear") if n else [float("nan")] * len(quantis)
        out.append({
            "tipo_par": tipo, "n_pares_com_dois_templates": n, "n_pares_diferentes": int(np.count_nonzero(t != g)),
            "fracao_diferentes": (int(np.count_nonzero(t != g)) / n) if n else float("nan"),
            "media_diferenca": float(d.mean()) if n else float("nan"),
            "mediana_abs": float(q[0]), "quantil_99_abs": float(q[1]),
            "max_abs": float(ad.max()) if n else float("nan"),
        })
    return out


# ============================================================================
# Definição 6: várias capturas no ponto de operação do MVP
# ============================================================================

def template_nao_protegido(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Definição 6, "Cadastro com m capturas": ``(T float32, u float64)`` a partir de e_0, …, e_{m−1} (float32).

    Com m = 1, T = e_0 e u = e_0 em float64. Com m ≥ 2, u = (e_0 + e_1 [+ e_2]) / m em float64, somados nessa
    ordem; depois u ← u / sqrt(dot(u, u)) e T = u em float32.
    """
    e = np.asarray(e)
    if e.dtype != np.float32 or e.ndim != 2 or e.shape[0] < 1:
        raise comum.ErroComplementar("template_nao_protegido recebe (m, D) float32 com m >= 1")
    if e.shape[0] == 1:
        return e[0].copy(), e[0].astype(np.float64)
    u = e[0].astype(np.float64)
    for j in range(1, e.shape[0]):
        u = u + e[j].astype(np.float64)
    u = u / float(e.shape[0])
    u = u / math.sqrt(float(np.dot(u, u)))
    return u.astype(np.float32), u


def escores_nao_protegidos(T: np.ndarray, S: np.ndarray, chunk: int = 65_536) -> np.ndarray:
    """Definição 6: ``np.einsum("ij,ij->i", T, S, dtype=np.float32)`` para toda referência × toda amostra.

    Devolve ``(C, N)``; é a mesma expressão de ``irisauth.models.scoring.cosine_pair_scores``, com as linhas
    copiadas em blocos contíguos como lá.
    """
    T = np.asarray(T, dtype=np.float32)
    S = np.asarray(S, dtype=np.float32)
    C, N = T.shape[0], S.shape[0]
    ia = np.repeat(np.arange(C), N)
    ib = np.tile(np.arange(N), C)
    out = np.empty(C * N, dtype=np.float32)
    for start in range(0, C * N, int(chunk)):
        stop = min(start + int(chunk), C * N)
        a = T[ia[start:stop]]
        b = S[ib[start:stop]]
        out[start:stop] = np.einsum("ij,ij->i", a, b, dtype=np.float32)
        del a, b
    return out.reshape(C, N)


def matrizes_de_projecao(class_ids: Sequence[str], token_seed: int, n_bits: int, dim: int, contexto: str = "") -> np.ndarray:
    """Definição 6, "Template protegido": P_c = ``projection_matrices([derive_token(20261215, class_id_c, "")], 128, 128)[0]``.

    As matrizes de todas as classes saem de uma chamada; cada uma é idêntica, bit a bit, à da chamada isolada
    (``biohash.projection_matrices``).
    """
    from irisauth.protection import biohash as bh

    tokens = [bh.derive_token(int(token_seed), str(c), str(contexto)) for c in class_ids]
    return bh.projection_matrices(tokens, int(dim), int(n_bits))


def palavras_de_referencia(u: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Definição 6: ``bits_to_words(project_bits(u[None, :], P_c))`` de cada classe (as normas, da própria função)."""
    from irisauth.protection import biohash as bh

    return np.stack([bh.bits_to_words(bh.project_bits(np.asarray(u[c], dtype=np.float64)[None, :], P[c]))[0]
                     for c in range(P.shape[0])])


def palavras_das_amostras(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Definição 6, token comprometido: toda amostra x projetada com P_c da classe reivindicada,
    ``project_bits(x em float64, P_c)``. Devolve ``(C, N, W)`` palavras uint64."""
    from irisauth.protection import biohash as bh

    X = np.asarray(X, dtype=np.float64)
    return np.stack([bh.bits_to_words(bh.project_bits(X, P[c])) for c in range(P.shape[0])])


def escores_protegidos(ref_palavras: np.ndarray, amostra_palavras: np.ndarray, n_bits: int) -> np.ndarray:
    """Definição 6: 1 − distância de Hamming / 128 (``pair_similarity``, float32), ``(C, N)``."""
    from irisauth.protection import biohash as bh

    C, N, W = amostra_palavras.shape
    flat = np.ascontiguousarray(amostra_palavras.reshape(C * N, W))
    sim = bh.pair_similarity(np.ascontiguousarray(ref_palavras), flat, np.repeat(np.arange(C), N),
                             np.arange(C * N), int(n_bits))
    return sim.reshape(C, N)


# ============================================================================
# Definição 7 e incerteza: suporte, réplicas por fórmula, bootstrap e agregado
# ============================================================================

def suporte_no_limiar(score: np.ndarray, label: np.ndarray, subj_a: np.ndarray, subj_b: np.ndarray,
                      limiar: float) -> tuple[int, int]:
    """Convenção "Suporte das taxas em FAR ou FMR alvo": falsos aceites no limiar (escore ≥ limiar) e pares
    distintos de indivíduos {s, t} com ao menos um falso aceite. Contagens exatas."""
    imp = np.asarray(label) == 0
    s = np.asarray(score, dtype=np.float64)[imp]
    with np.errstate(invalid="ignore"):
        aceito = s >= float(limiar)
    aceito &= ~np.isnan(s)
    if not aceito.any():
        return 0, 0
    a = np.asarray(subj_a, dtype=np.int64)[imp][aceito]
    b = np.asarray(subj_b, dtype=np.int64)[imp][aceito]
    base = int(max(a.max(), b.max())) + 1
    return int(aceito.sum()), int(np.unique(np.minimum(a, b) * base + np.maximum(a, b)).size)


def pontos_e_suporte(score: np.ndarray, label: np.ndarray, subj_a: np.ndarray, subj_b: np.ndarray, politica: str,
                     alvos: Sequence[float]) -> dict[str, Any]:
    """Convenções "Limiar nas taxas em FAR ou FMR alvo", "EER e caso sem cruzamento" e "Suporte".

    Uma ordenação (``biometric.summarize_scores``): o cruzamento do EER e, em cada alvo, o limiar conservador de
    ``threshold_at_fmr`` (limiar recalibrado no teste), a FAR ou FMR realizada nele e as contagens de suporte.
    """
    gen, imp = biometric.split_scores(score, label)
    r = biometric.summarize_scores(gen, imp, fmr_targets=tuple(float(a) for a in alvos), nan_policy=politica)
    out: dict[str, Any] = {"sem_cruzamento": not bool(r["crossing"]), "eer": r["eer"], "alvos": {}}
    for p in r["fnmr_at_fmr"]:
        n_fa, n_par = (suporte_no_limiar(score, label, subj_a, subj_b, p["threshold"])
                       if _finito(p["threshold"]) or p["threshold"] == float("inf") else (None, None))
        out["alvos"][float(p["fmr_target"])] = {"limiar": p["threshold"], "far": p["fmr"], "frr": p["fnmr"],
                                                "n_fa": n_fa, "n_pares": n_par}
    return out


def razao_por_replica(M: np.ndarray, numerador_s: np.ndarray, denominador_s: np.ndarray) -> np.ndarray:
    """Incerteza, fórmulas exatas em float64: Σ_s M[b,s]·x_s / Σ_s M[b,s]·g_s (FTA por transação e FRR)."""
    Mf = np.asarray(M, dtype=np.float64)
    num = _matmul(Mf, np.asarray(numerador_s, dtype=np.float64))
    den = _matmul(Mf, np.asarray(denominador_s, dtype=np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def fta_tentativa_por_replica(M: np.ndarray, f_s: np.ndarray, imagens_por_individuo: int) -> np.ndarray:
    """Incerteza: FTA por tentativa = Σ_s M[b,s]·f_s / (20 · Σ_s M[b,s])."""
    Mf = np.asarray(M, dtype=np.float64)
    return _matmul(Mf, np.asarray(f_s, dtype=np.float64)) / (float(imagens_por_individuo) * Mf.sum(axis=1))


def contagens_por_par(subj_a: np.ndarray, subj_b: np.ndarray, mascara: np.ndarray, n_sujeitos: int) -> np.ndarray:
    """Matriz simétrica (S × S, diagonal nula) de transações impostoras por par de indivíduos (selecionadas)."""
    a = np.asarray(subj_a, dtype=np.int64)[mascara]
    b = np.asarray(subj_b, dtype=np.int64)[mascara]
    S = int(n_sujeitos)
    m = np.bincount(np.minimum(a, b) * S + np.maximum(a, b), minlength=S * S).astype(np.float64).reshape(S, S)
    return m + m.T


def far_por_replica(M: np.ndarray, aceitos_st: np.ndarray, total_st: np.ndarray) -> np.ndarray:
    """Incerteza: FAR = Σ_{s<t} M[b,s]·M[b,t]·a_st / Σ_{s<t} M[b,s]·M[b,t]·n_st.

    Com matrizes simétricas de diagonal nula, Σ_{s<t} = ½ Σ_{s,t}; todos os termos são inteiros exatos em float64.
    """
    Mf = np.asarray(M, dtype=np.float64)
    num = np.einsum("bs,bs->b", _matmul(Mf, aceitos_st), Mf) / 2.0
    den = np.einsum("bs,bs->b", _matmul(Mf, total_st), Mf) / 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def bootstrap_do_fold(fold: int, dados: Mapping[str, Any], metricas: Sequence[str], politica: str, n_boot: int,
                      semente: int, nivel: float, n_folds: int) -> bootstrap.PairedBootstrapResult:
    """Incerteza: ``paired_bootstrap_folds({fold: dados}, metrics, n_boot=1000, seed=20261215, ci_level=0.95,
    nan_policy, mode="independent", n_folds=5)`` num fold.

    O fold usa a semente ``fold_bootstrap_seeds(20261215, 5)[fold]``; o agregado é feito depois, com todos os
    folds, por :func:`agregar` (``aggregate_folds``), o que dá o mesmo resultado da chamada com todos os folds
    de uma vez e só mantém um fold na memória.

    DESVIO DA ESPECIFICAÇÃO (de forma, não de valor): a especificação chama ``paired_bootstrap_folds`` uma vez com
    os cinco folds; com cerca de 8 milhões de pares por fold isso exigiria vários GB por comparação e impediria os
    controles por fold antes das transações. A função é chamada fold a fold (``{fold: dados}``, ``n_folds=5``,
    mesma semente) e o agregado sai de ``aggregate_folds``, que é o que ``paired_bootstrap_folds`` faz por dentro;
    o teste ``test_incerteza_bootstrap_por_fold_igual_a_paired_bootstrap_folds`` confere réplicas idênticas.
    """
    por_fold, _ = bootstrap.paired_bootstrap_folds(
        {int(fold): dados}, metrics=tuple(metricas), n_boot=int(n_boot), seed=int(semente), ci_level=float(nivel),
        nan_policy=politica, mode="independent", n_folds=int(n_folds))
    return por_fold[int(fold)]


def agregar(por_fold: Mapping[int, Any], n_folds: int) -> bootstrap.RepetitionsResult:
    """Incerteza, "Diferenças e agregado": ``aggregate_folds(..., mode="independent", n_folds=5)``."""
    return bootstrap.aggregate_folds(dict(por_fold), mode="independent", n_folds=int(n_folds))


def resultado_de_valores(estimativas: Mapping[str, Estimate], semente: int, n_sujeitos: int) -> bootstrap.BootstrapResult:
    """Embrulha estimativas de um fold (fórmulas exatas) para :func:`agregar`."""
    return bootstrap.BootstrapResult(estimates=dict(estimativas), meta={"seed": int(semente), "n_subjects": int(n_sujeitos)})


def estimativa(nome: str, ponto: float, replicas: np.ndarray, nivel: float) -> Estimate:
    return Estimate.from_samples(nome, float(ponto), np.asarray(replicas, dtype=np.float64), float(nivel))


def diferenca(e1: Estimate, e2: Estimate, nivel: float, nome: str | None = None) -> Estimate:
    """Incerteza: diferença réplica a réplica (mesmas multiplicidades) e diferença das estimativas pontuais."""
    return Estimate.from_samples(nome or e1.name, e1.estimate - e2.estimate, e1.samples - e2.samples, float(nivel))


# ============================================================================
# Leitura prevista
# ============================================================================

def frase_regra_geral(nome: str, d: Estimate, grandeza: str, x: str, y: str, n_individuos: int,
                      fmt=fmt_pp, unidade: str = " p.p.") -> str:
    """Leitura prevista, regra geral para toda diferença D com IC de 95% [L; U]."""
    lo, hi = d.ci_low, d.ci_high
    cab = f"{nome} = {fmt(d.estimate)}{unidade} {fmt_ic(lo, hi, fmt)}"
    if not (_finito(lo) and _finito(hi)):
        return f"{cab}: IC não calculável (nenhuma réplica válida)"
    if hi < 0:
        return f"{cab} foi negativa: nesta leitura, {grandeza} de {x} ficou abaixo da de {y}"
    if lo > 0:
        return f"{cab} foi positiva: nesta leitura, {grandeza} de {x} ficou acima da de {y}"
    return (f"{cab}: a diferença não se distingue de zero com os {n_individuos} indivíduos de teste por fold "
            f"(IC de {fmt(lo)} a {fmt(hi)}{unidade})")


def frase_multiplicidade(texto_fixo: str, n_intervalos: int) -> str:
    """Leitura prevista: a frase de multiplicidade, sempre escrita, com o número de intervalos."""
    return texto_fixo.replace("N intervalos", f"{common.fmt_int(n_intervalos)} intervalos", 1)


def palavras_vetadas_no_texto(texto: str) -> list[str]:
    """Palavras vetadas (restrições da leitura prevista) que aparecem no texto, como palavras inteiras."""
    achadas = []
    baixo = texto.lower()
    for p in PALAVRAS_VETADAS:
        if p in ("δ", "δ₂"):
            if p in texto:
                achadas.append(p)
        elif re.search(rf"(?<![\w]){re.escape(p)}(?![\w])", baixo):
            achadas.append(p)
    return achadas


# ============================================================================
# Controles
# ============================================================================

class Controles:
    """Atalhos para ``Execucao.controle`` (tolerância 0) e o registro do que não é conferido num rascunho."""

    def __init__(self, ex: comum.Execucao, todos_os_folds: bool) -> None:
        self.ex = ex
        self.todos_os_folds = bool(todos_os_folds)
        self.nao_conferidos: list[str] = []

    # Os nomes "C0 ..." e as conferências extras de C8 (parâmetros do casador e SHA-256 de codes.npz e dos pares)
    # não têm número na especificação: são conferências de entrada que não mudam número nenhum.
    # DESVIO DA ESPECIFICAÇÃO (acréscimo): elas também param a execução se falharem.

    def valor(self, nome: str, obtido: Any, esperado: Any, fonte: str) -> None:
        if isinstance(obtido, (np.integer,)):
            obtido = int(obtido)
        if isinstance(esperado, (np.integer,)):
            esperado = int(esperado)
        self.ex.controle(nome, obtido, esperado, tolerancia=0.0, fonte=fonte)

    def verdade(self, nome: str, valor: bool, fonte: str) -> None:
        self.ex.controle(nome, bool(valor), True, fonte=fonte)

    def copia(self, nome: str, yaml_valor: Any, fonte_valor: Any, fonte: str) -> None:
        """A cópia do valor de referência em ``configs/complementar.yaml`` também é comparada."""
        self.valor(f"{nome} [cópia em complementar.yaml]", yaml_valor, fonte_valor, f"configs/complementar.yaml x {fonte}")

    def agregado(self, nome: str) -> bool:
        if self.todos_os_folds:
            return True
        self.nao_conferidos.append(nome)
        return False

    def estimativa(self, nome: str, e: Estimate, linha: Mapping[str, str] | None, fonte: str,
                   colunas: Sequence[tuple[str, str]] = (("estimate", "estimate"), ("ci_low", "ci_low"),
                                                          ("ci_high", "ci_high"), ("std_error", "std_error"),
                                                          ("boot_mean", "boot_mean")),
                   semente: int | None = None) -> None:
        if linha is None:
            self.valor(f"{nome}: linha publicada", "ausente", "presente", fonte)
            return
        for atributo, coluna in colunas:
            self.valor(f"{nome} {coluna}", float(getattr(e, atributo)), comum.numero(linha.get(coluna)), fonte)
        if semente is not None:
            self.valor(f"{nome} bootstrap_seed", int(semente), int(float(linha["bootstrap_seed"])), fonte)


def _linha_unica(linhas: Sequence[Mapping[str, str]], **filtro: Any) -> Mapping[str, str] | None:
    achadas = [r for r in linhas if all(str(r.get(k, "")) == str(v) for k, v in filtro.items())]
    if len(achadas) > 1:
        raise comum.ErroComplementar(f"mais de uma linha publicada com {filtro}")
    return achadas[0] if achadas else None


# ============================================================================
# Execução
# ============================================================================

def _resolver_folds(params: Mapping[str, Any], cfg, folds_arg: Sequence[int] | None, rascunho: bool) -> list[int]:
    """A execução oficial usa os cinco folds; ``--folds`` só é aceito com ``--rascunho``."""
    todos = [int(k) for k in params["folds"]]
    if folds_arg is not None and len(folds_arg) and not rascunho:
        raise comum.ErroComplementar("--folds só é aceito com --rascunho: a execução oficial usa os cinco folds")
    if not rascunho:
        if sorted(layout.folds(cfg)) != sorted(todos):
            raise comum.ErroComplementar(f"a execução oficial exige os folds {todos}; protocol.folds = {layout.folds(cfg)}")
        return todos
    pedidos = comum.folds_pedidos(cfg, folds_arg) if folds_arg else list(todos)
    fora = [k for k in pedidos if k not in todos]
    if fora:
        raise comum.ErroComplementar(f"folds fora de {todos}: {fora}")
    return sorted(dict.fromkeys(pedidos))


def _conferir_parametros(p: Mapping[str, Any], cfg) -> None:
    """Chaves de ``configs/full.yaml`` usadas pela especificação, conferidas contra a seção do bloco."""
    b = p["bootstrap"]
    erros = []
    if int(b["semente"]) != int(cfg.e1.bootstrap_seed) or int(b["semente"]) != int(cfg.e2.bootstrap_seed):
        erros.append("bootstrap.semente difere de e1.bootstrap_seed ou de e2.bootstrap_seed")
    if int(b["n_boot"]) != int(cfg.e1.n_boot):
        erros.append("bootstrap.n_boot difere de e1.n_boot")
    vc = p["varias_capturas"]
    if int(vc["token_seed"]) != int(cfg.e2.protection.token_seed):
        erros.append("varias_capturas.token_seed difere de e2.protection.token_seed")
    if int(vc["n_bits"]) != int(cfg.e2.biohash_bits):
        erros.append("varias_capturas.n_bits difere de e2.biohash_bits")
    if [float(x) for x in cfg.e2.fmr_targets] != [0.01, 0.001]:
        erros.append("e2.fmr_targets difere de [0.01, 0.001] (controle 9)")
    if int(p["n_folds"] if "n_folds" in p else len(p["folds"])) != layout.n_folds(cfg):
        erros.append("número de folds difere de protocol.cv.n_folds")
    if [str(m) for m in p["metricas_curva"]] != ["eer", *(bootstrap.fnmr_at_fmr_name(a) for a in p["alvos_far"])]:
        erros.append("metricas_curva não corresponde a alvos_far")
    if max(int(v) for v in vc["v_verificacao"]) != int(p["transacao_politicas"]["janela_maxima"]):
        erros.append("a janela máxima do item 6 (maior v) difere da do item 2")
    if erros:
        raise comum.ErroComplementar("; ".join(erros))


@dataclass
class Contexto:
    """Parâmetros resolvidos de uma execução."""

    p: Mapping[str, Any]
    folds: list[int]
    n_folds: int
    metricas: tuple[str, ...]
    alvos: tuple[float, ...]
    n_boot: int
    semente: int
    nivel: float
    sementes_fold: list[int]
    Q: int


def _contexto(p: Mapping[str, Any], folds: list[int]) -> Contexto:
    b = p["bootstrap"]
    n_folds = len(p["folds"])
    return Contexto(p=p, folds=folds, n_folds=n_folds, metricas=tuple(str(m) for m in p["metricas_curva"]),
                    alvos=tuple(float(a) for a in p["alvos_far"]), n_boot=int(b["n_boot"]), semente=int(b["semente"]),
                    nivel=float(b["nivel"]), sementes_fold=bootstrap.fold_bootstrap_seeds(int(b["semente"]), n_folds),
                    Q=int(p["quadros_por_classe"]))


def _rel(ex: comum.Execucao, path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(ex.cfg.project_root).resolve()))
    except ValueError:
        return str(path)


def _ler_fontes(ex: comum.Execucao) -> dict[str, Any]:
    """CSV publicados usados nos controles e na tabela de tentativas (registrados como entradas)."""
    res = Path(ex.cfg.paths.results)
    caminhos = {
        "metricas_por_fold": res / "e1" / "csv" / "metricas_por_fold.csv",
        "bootstrap": res / "e1" / "csv" / "bootstrap.csv",
        "falhas": res / "e1" / "csv" / "falhas_extracao.csv",
        "var_metricas": res / "e1" / "csv" / "exploratorio_variantes_metricas.csv",
        "var_bootstrap": res / "e1" / "csv" / "exploratorio_variantes_bootstrap.csv",
        "hipotese": res / "e2" / "dados" / "hipotese.csv",
        "renovabilidade": res / "e2" / "dados" / "renovabilidade.csv",
    }
    out: dict[str, Any] = {"fonte": {}}
    for chave, caminho in caminhos.items():
        out[chave] = comum.linhas_csv(ex.entrada(caminho))
        out["fonte"][chave] = _rel(ex, caminho)
    return out


def _escores_protegidos_gravados(ex: comum.Execucao, k: int, nome: str) -> tuple[np.ndarray, dict, int]:
    """Escores do E2 com token comprometido: ``Execucao.entrada(protected_scores_path(...))`` + ``common.load_scores``
    (escolha adotada na seção 5.2 do plano)."""
    from irisauth.protection.settings import protected_scores_path

    path = ex.entrada(protected_scores_path(ex.cfg, k, "stolen", nome))
    score, meta = common.load_scores(path)
    with np.load(path, allow_pickle=False) as data:
        n_bits = int(data["n_bits"]) if "n_bits" in data.files else -1
    return np.asarray(score, dtype=np.float32), meta, n_bits


@dataclass
class Fold:
    """Entradas de um fold do teste (escores gravados em float32, classes e templates de B)."""

    k: int
    nome: str
    pares: Any
    classes: Classes
    lado_img: np.ndarray
    sujeito_img: np.ndarray
    ok_img: np.ndarray
    rows_codes: np.ndarray
    s: dict[str, np.ndarray]
    n_sujeitos: int


def _carregar_fold(ex: comum.Execucao, cx: Contexto, k: int, codes, todos: bool, pares=None) -> Fold:
    """Lê os pares do teste e os escores gravados de A e B (e, com ``todos``, ResNet50 e BioHash)."""
    p = cx.p
    nome = p["pares"]["teste"].format(fold=k)
    if pares is None:
        pares = ex.pares(nome)
    classes = classes_do_conjunto(pares.image_ids, pares.subjects, cx.Q)
    _, lado_img, _ = comum.sujeito_e_olho(pares.image_ids)
    sujeito_img = np.repeat(classes.sujeito, cx.Q)
    if not np.array_equal(classes.imagem.ravel(), np.arange(pares.image_ids.size)):
        raise comum.ErroComplementar("classes fora da ordem esperada")
    rows = pares.align(codes.image_ids)
    if np.any(rows < 0):
        raise comum.ErroComplementar(f"{int((rows < 0).sum())} imagens de {nome} ausentes de codes.npz")
    s: dict[str, np.ndarray] = {}
    a64, _ = ex.escores(k, "cnn", nome)
    s["cnn"] = para_float32(a64)
    del a64
    b64, meta_b = ex.escores(k, "openiris", nome)
    s["openiris"] = para_float32(b64)
    del b64
    s["_meta_openiris"] = meta_b  # type: ignore[assignment]
    if todos:
        r64, _ = ex.escores(k, "resnet50", nome, variante="resnet50")
        s["resnet50"] = para_float32(r64)
        del r64
        st, meta_e, n_bits = _escores_protegidos_gravados(ex, k, nome)
        s["biohash_stolen"] = st
        s["_meta_biohash_stolen"] = meta_e  # type: ignore[assignment]
        s["_n_bits"] = n_bits  # type: ignore[assignment]
    return Fold(k=k, nome=nome, pares=pares, classes=classes, lado_img=np.asarray(lado_img), sujeito_img=sujeito_img,
                ok_img=np.asarray(codes.ok, dtype=bool)[rows], rows_codes=rows, s=s, n_sujeitos=int(len(pares.subjects)))


# ---------------------------------------------------------------------------
# Passo 1: controles 1, 2, 3, 13 e 4 a 7, tabela de tentativas e item 4
# ---------------------------------------------------------------------------

def _controle_1_e_13(ctl: Controles, cx: Contexto, k: int, pares, parte: str, est: Mapping[str, Any]) -> None:
    """Controles 1 (estrutura dos pares) e 13 (pares idênticos) num conjunto do Thousand."""
    p = cx.p["controles"]
    ref = p["pares_teste"] if parte == "teste" else p["pares_validacao"]
    meta = dict(pares.meta)
    fonte = f"data/pairs/{pares.name}.npz (meta); docs/protocolo.md, linhas 253-254 e 266-273"
    tag = f"{pares.name}"
    try:
        classes_do_conjunto(pares.image_ids, pares.subjects, cx.Q)
        pre = True
    except comum.ErroComplementar:
        pre = False
    ctl.verdade(f"C1 {tag}: pré-condição dos quadros (0 a 9, uma vez cada, em ordem de índice)", pre, fonte)
    for chave_meta, chave_est, chave_yaml in (("n_images", "n_imagens", "n_images"), ("n_subjects", "n_individuos", "n_subjects"),
                                              ("n_classes", "n_classes", "n_classes"), ("n_genuine", "n_genuinos", "n_genuine"),
                                              ("n_impostor", "n_impostores", "n_impostor")):
        ctl.valor(f"C1 {tag}: {chave_meta}", est[chave_est], meta.get(chave_meta), fonte)
        y = ref[chave_yaml]
        ctl.copia(f"C1 {tag}: {chave_meta}", y[k] if isinstance(y, list) else y, meta.get(chave_meta), fonte)
    ctl.copia(f"C1 {tag}: n_genuine_identical_excluded", ref["n_genuine_identical_excluded"][k],
              meta.get("n_genuine_identical_excluded"), fonte)
    ctl.copia(f"C1 {tag}: n_impostor_identical_excluded", ref["n_impostor_identical_excluded"],
              meta.get("n_impostor_identical_excluded"), fonte)
    if parte == "teste":
        ctl.copia(f"C1 {tag}: n_impostor_available", ref["n_impostor_available"], meta.get("n_impostor_available"), fonte)
        ctl.copia(f"C1 {tag}: impostor_sampled", bool(ref["impostor_sampled"]), bool(meta.get("impostor_sampled")), fonte)
        ctl.valor(f"C1 {tag}: impostores do mesmo lado", est["n_impostores_mesmo_lado"], ref["impostores_mesmo_lado"],
                  "configs/complementar.yaml (C06, controle 1)")
        ctl.valor(f"C1 {tag}: pares olho esquerdo x direito do mesmo indivíduo fora da população",
                  est["n_pares_olhos_opostos_mesmo_individuo"], ref["pares_olhos_opostos_mesmo_individuo"],
                  "configs/complementar.yaml (C06, controle 1)")
        ctl.valor(f"C1 {tag}: n_impostor_available = n_impostor (todos disponíveis)", meta.get("n_impostor_available"),
                  meta.get("n_impostor"), fonte)
    # Controle 13.
    ctl.valor(f"C13 {tag}: pares da mesma classe ausentes dos genuínos = n_genuine_identical_excluded",
              est["ausentes_mesma_classe"], meta.get("n_genuine_identical_excluded"), fonte)
    ctl.verdade(f"C13 {tag}: rótulos coerentes com as classes e índices de indivíduo coerentes",
                est["rotulos_coerentes"] and est["subj_coerentes"] and est["idx_a_menor"], fonte)
    ctl.verdade(f"C13 {tag}: todo par entre indivíduos diferentes existe (pares únicos, n_impostor = pares possíveis)",
                est["pares_unicos"] and est["n_impostores"] == est["possiveis_entre_individuos"], fonte)


def _contagem_impostoras(classes: Classes, n_inicios: int) -> int:
    suj = classes.sujeito
    return int((suj[:, None] != suj[None, :]).sum()) * int(n_inicios)


def _passo_1_fold(ex: comum.Execucao, ctl: Controles, cx: Contexto, k: int, codes, fontes: Mapping[str, Any],
                  r4: dict, s4: dict, n4: dict, tentativas: list) -> None:
    p = cx.p
    t0 = time.perf_counter()
    pares = ex.pares(p["pares"]["teste"].format(fold=k))
    est = estrutura_dos_pares(pares)
    _controle_1_e_13(ctl, cx, k, pares, "teste", est)
    F = _carregar_fold(ex, cx, k, codes, todos=True, pares=pares)
    if F.n_sujeitos != int(p["bootstrap"]["n_individuos_por_fold"]):
        raise comum.ErroComplementar(f"{F.nome}: {F.n_sujeitos} indivíduos, mas bootstrap.n_individuos_por_fold = "
                                     f"{p['bootstrap']['n_individuos_por_fold']}")
    pv = ex.pares(p["pares"]["validacao"].format(fold=k))
    est_v = estrutura_dos_pares(pv)
    _controle_1_e_13(ctl, cx, k, pv, "validacao", est_v)
    ti = p["controles"]["transacoes_impostoras_por_fold"]
    fonte_c1 = "configs/complementar.yaml (C06, controle 1)"
    classes_v = classes_do_conjunto(pv.image_ids, pv.subjects, cx.Q)
    ctl.valor(f"C1 Fold {k}: transações impostoras (grade)",
              _contagem_impostoras(F.classes, len(p["transacao_politicas"]["posicoes_inicio"])), ti["grade"], fonte_c1)
    ctl.valor(f"C1 Fold {k}: transações impostoras (referência fixa)",
              _contagem_impostoras(F.classes, len(p["referencia_fixa"]["quadros_sonda_impostora"])), ti["referencia_fixa"], fonte_c1)
    ctl.valor(f"C1 Fold {k}: transações impostoras (várias capturas, teste)",
              _contagem_impostoras(F.classes, len(p["varias_capturas"]["posicoes_inicio"])), ti["varias_capturas_teste"], fonte_c1)
    ctl.valor(f"C1 Fold {k}: transações impostoras (várias capturas, validação)",
              _contagem_impostoras(classes_v, len(p["varias_capturas"]["posicoes_inicio"])), ti["varias_capturas_validacao"], fonte_c1)
    # Entradas: orientação de B e do BioHash, tamanhos.
    mb = F.s["_meta_openiris"]
    me = F.s["_meta_biohash_stolen"]
    fonte_ent = "metadados dos escores gravados (seção Entradas)"
    ctl.valor(f"C0 Fold {k}: B probe", str(mb.get("probe")), "idx_a", fonte_ent)
    ctl.valor(f"C0 Fold {k}: B gallery", str(mb.get("gallery")), "idx_b", fonte_ent)
    ctl.valor(f"C0 Fold {k}: BioHash reference_side", str(me.get("reference_side")), "idx_a", fonte_ent)
    ctl.valor(f"C0 Fold {k}: BioHash token_seed", str(me.get("token_seed")), str(p["varias_capturas"]["token_seed"]), fonte_ent)
    ctl.valor(f"C0 Fold {k}: BioHash n_bits", int(F.s["_n_bits"]), int(p["varias_capturas"]["n_bits"]), fonte_ent)
    for sis in ("cnn", "openiris", "resnet50", "biohash_stolen"):
        ctl.valor(f"C0 Fold {k}: escores de {sis} alinhados aos pares", int(F.s[sis].size), int(pares.n_pairs), fonte_ent)
    # Controle 2.
    fal = fontes["falhas"]
    fonte_f = fontes["fonte"]["falhas"]
    rb = _linha_unica(fal, fold=k, pairset=F.nome, system="openiris")
    ra = _linha_unica(fal, fold=k, pairset=F.nome, system="cnn")
    if rb is None or ra is None:
        ctl.valor(f"C2 Fold {k}: linhas de falhas_extracao.csv", "ausente", "presente", fonte_f)
    gen = pares.label == 1
    nan_b = np.isnan(F.s["openiris"])
    yb = p["controles"]["falhas_b_teste"]
    for coluna, obtido, chave_y in (("n_images_without_template", int((~F.ok_img).sum()), "n_images_without_template"),
                                    ("n_genuine_not_compared", int((nan_b & gen).sum()), "n_genuine_not_compared"),
                                    ("n_impostor_not_compared", int((nan_b & ~gen).sum()), "n_impostor_not_compared")):
        ctl.valor(f"C2 Fold {k}: B {coluna}", obtido, int(rb[coluna]), fonte_f)
        ctl.copia(f"C2 Fold {k}: B {coluna}", yb[chave_y][k], int(rb[coluna]), fonte_f)
        ctl.valor(f"C2 Fold {k}: A {coluna}", int(ra[coluna]), 0, fonte_f)
    ctl.verdade(f"C2 Fold {k}: escore gravado de B é NaN se e só se alguma imagem não tem template",
                np.array_equal(nan_b, ~(F.ok_img[pares.idx_a] & F.ok_img[pares.idx_b])), "codes.npz x scores_openiris")
    for sis in p["controles"]["falhas_b_teste"]["sem_nan"]:
        ctl.verdade(f"C2 Fold {k}: escores gravados de {sis} sem NaN", not np.isnan(F.s[sis]).any(), f"scores_{sis}")
    # Controle 3.
    N = int(pares.image_ids.size)
    D_a = matriz_densa(N, pares.idx_a, pares.idx_b, F.s["cnn"])
    D_b = matriz_densa(N, pares.idx_a, pares.idx_b, F.s["openiris"])
    E = matriz_de_existencia(N, pares.idx_a, pares.idx_b)
    ctl.verdade(f"C3 Fold {k}: matriz densa de A lida em (idx_a, idx_b) = escores gravados, bit a bit",
                iguais_bit_a_bit(D_a[pares.idx_a, pares.idx_b], F.s["cnn"]), "scores_cnn")
    ctl.verdade(f"C3 Fold {k}: matriz densa de B lida em (idx_a, idx_b) = escores gravados, bit a bit",
                iguais_bit_a_bit(D_b[pares.idx_a, pares.idx_b], F.s["openiris"]), "scores_openiris")
    ctl.valor(f"C3 Fold {k}: entradas verdadeiras acima da diagonal = n_genuine + n_impostor",
              int(np.count_nonzero(np.triu(E, 1))), int(pares.meta["n_genuine"]) + int(pares.meta["n_impostor"]),
              f"data/pairs/{F.nome}.npz (meta)")
    del D_a, D_b, E
    # Controle 4.
    fonte_m = fontes["fonte"]["metricas_por_fold"]
    cache: dict = {}
    for sis in p["controles"]["metricas_por_fold"]["sistemas"]:
        for pol in p["controles"]["metricas_por_fold"]["politicas"]:
            g, i = biometric.split_scores(F.s[sis], pares.label)
            cache[(sis, pol)] = biometric.summarize_scores(g, i, fmr_targets=(0.01, 0.001), nan_policy=pol)
            for met in p["controles"]["metricas_por_fold"]["metricas"]:
                linha = _linha_unica(fontes["metricas_por_fold"], pairset=F.nome, system=sis, nan_policy=pol, metric=met)
                r = cache[(sis, pol)]
                obtido = r["eer"] if met == "eer" else next(x["fnmr"] for x in r["fnmr_at_fmr"]
                                                           if x["fmr_target"] == alvo_da_metrica(met))
                if linha is None:
                    ctl.valor(f"C4 Fold {k}: {sis} {pol} {met}: linha publicada", "ausente", "presente", fonte_m)
                ctl.valor(f"C4 Fold {k}: {sis} {pol} {met}", float(obtido), comum.numero(linha["value"]), fonte_m)
    del cache
    # Item 4: as quatro comparações nas duas leituras.
    lado_ok = mascara_mesmo_lado(pares.label, F.lado_img, pares.idx_a, pares.idx_b)
    sel = np.flatnonzero(lado_ok)
    ctl.valor(f"C1 Fold {k}: impostores na leitura 'mesmo lado'", int((pares.label[sel] == 0).sum()),
              p["controles"]["pares_teste"]["impostores_mesmo_lado"], fonte_c1)
    base = {"todos": (pares.label, pares.subj_a, pares.subj_b),
            "mesmo_lado": (pares.label[sel], pares.subj_a[sel], pares.subj_b[sel])}
    for comp in p["impostores_por_lado"]["comparacoes"]:
        a, b = F.s[comp["a"]], F.s[comp["b"]]
        if comp["politica"] == "pares_em_comum":
            a, b = pares_em_comum(a, b)
            pol = "omit"
        else:
            pol = str(comp["politica"])
        for leitura in p["impostores_por_lado"]["leituras"]:
            lab, sa, sb = base[leitura]
            av, bv = (a, b) if leitura == "todos" else (a[sel], b[sel])
            dados = {"score_a": av, "score_b": bv, "label": lab, "subj_a": sa, "subj_b": sb, "subjects": pares.subjects}
            r4[(comp["nome"], leitura)][k] = bootstrap_do_fold(k, dados, cx.metricas, pol, cx.n_boot, cx.semente,
                                                               cx.nivel, cx.n_folds)
            for grupo, v in (("a", av), ("b", bv)):
                s4[(comp["nome"], leitura, grupo)][k] = pontos_e_suporte(v, lab, sa, sb, pol, cx.alvos)
            usados = ~(np.isnan(av) | np.isnan(bv)) if pol == "omit" else np.ones(lab.size, bool)
            n4[(comp["nome"], leitura)][k] = (int((usados & (lab == 1)).sum()), int((usados & (lab == 0)).sum()))
    # Controles 5 a 7 (por fold).
    _controles_5_a_7_fold(ctl, cx, k, r4, fontes)
    # Item 1.
    tentativas.append(linha_tentativas(F.nome, pares, est, rb))
    tentativas.append(linha_tentativas(pv.name, pv, est_v, None))
    log.info("passo 1, %s: %.1f s", comum.rotulo_fold(k), time.perf_counter() - t0)


def _controles_5_a_7_fold(ctl: Controles, cx: Contexto, k: int, r4: Mapping, fontes: Mapping[str, Any]) -> None:
    p = cx.p
    semente = cx.sementes_fold[k]
    metricas = p["controles"]["metricas_por_fold"]["metricas"]
    fonte_b = fontes["fonte"]["bootstrap"]
    for analise, comp in (("independent", "cnn_x_openiris_reject"), ("common", "cnn_x_openiris_pares_em_comum")):
        res = r4[(comp, "todos")][k]
        for grupo in ("a", "b", "diff"):
            for met in metricas:
                linha = _linha_unica(fontes["bootstrap"], scope=f"fold{k}", dataset="thousand", analysis=analise,
                                     group=grupo, metric=met)
                ctl.estimativa(f"C5 bootstrap.csv {analise} fold{k} {grupo} {met}", getattr(res, grupo)[met], linha,
                               fonte_b, semente=semente)
    yb = p["controles"]["e1_bootstrap"]
    linha = _linha_unica(fontes["bootstrap"], scope=f"fold{k}", dataset="thousand", analysis="independent", group="diff",
                         metric="eer")
    for j, coluna in enumerate(("estimate", "ci_low", "ci_high")):
        ctl.copia(f"C5 bootstrap.csv independent fold{k} diff eer {coluna}", yb["diff_eer_por_fold"][k][j],
                  comum.numero(linha[coluna]), fonte_b)
    ctl.copia(f"C5 semente do bootstrap do fold {k}", p["controles"]["sementes_bootstrap_por_fold"][k], semente,
              "irisauth.metrics.bootstrap.fold_bootstrap_seeds(20261215, 5)")
    # Controle 6.
    res = r4[("resnet50_x_openiris_reject", "todos")][k]
    fonte_vb = fontes["fonte"]["var_bootstrap"]
    fonte_vm = fontes["fonte"]["var_metricas"]
    nome = p["pares"]["teste"].format(fold=k)
    for met in metricas:
        linha = _linha_unica(fontes["var_metricas"], variant="resnet50", dataset="thousand", pairset=nome,
                             nan_policy="reject", metric=met)
        if linha is None:
            ctl.valor(f"C6 ResNet50 Fold {k} {met}: linha publicada", "ausente", "presente", fonte_vm)
        ctl.valor(f"C6 exploratorio_variantes_metricas.csv ResNet50 Fold {k} {met}", res.a[met].estimate,
                  comum.numero(linha["value"]), fonte_vm)
        for grupo in ("a", "b", "diff"):
            linha = _linha_unica(fontes["var_bootstrap"], variant="resnet50", scope=f"fold{k}", dataset="thousand",
                                 comparison="vs_openiris", nan_policy="reject", group=grupo, metric=met)
            ctl.estimativa(f"C6 exploratorio_variantes_bootstrap.csv fold{k} {grupo} {met}", getattr(res, grupo)[met],
                           linha, fonte_vb, semente=semente)
    # Controle 7.
    res = r4[("biohash_comprometido_x_nao_protegido", "todos")][k]
    fonte_h = fontes["fonte"]["hipotese"]
    for met in metricas:
        linha = _linha_unica(fontes["hipotese"], fold=k, scope="fold", protected_system="biohash_stolen", metric=met)
        _controle_7_linha(ctl, f"C7 hipotese.csv Fold {k} {met}", res.a[met], res.b[met], res.diff[met], linha, fonte_h)
    ye = p["controles"]["e2_hipotese"]
    linha = _linha_unica(fontes["hipotese"], fold=k, scope="fold", protected_system="biohash_stolen", metric="eer")
    ctl.copia(f"C7 hipotese.csv Fold {k} eer estimate_protected", ye["estimativa_protegido_eer"][k],
              comum.numero(linha["estimate_protected"]), fonte_h)
    for j, coluna in enumerate(("diff", "ci_low", "ci_high")):
        ctl.copia(f"C7 hipotese.csv Fold {k} eer {coluna}", ye["diff_eer_por_fold"][k][j], comum.numero(linha[coluna]), fonte_h)


def _controle_7_linha(ctl: Controles, nome: str, ea: Estimate, eb: Estimate, ed: Estimate,
                      linha: Mapping[str, str] | None, fonte: str) -> None:
    if linha is None:
        ctl.valor(f"{nome}: linha publicada", "ausente", "presente", fonte)
    for coluna, valor in (("estimate_protected", ea.estimate), ("estimate_unprotected", eb.estimate),
                          ("diff", ed.estimate), ("ci_low", ed.ci_low), ("ci_high", ed.ci_high)):
        ctl.valor(f"{nome} {coluna}", float(valor), comum.numero(linha[coluna]), fonte)


def _controles_5_a_7_agregado(ctl: Controles, cx: Contexto, a4: Mapping, fontes: Mapping[str, Any]) -> None:
    p = cx.p
    metricas = p["controles"]["metricas_por_fold"]["metricas"]
    yb = p["controles"]["e1_bootstrap"]
    fonte_b = fontes["fonte"]["bootstrap"]
    # Cópias do YAML contra a fonte (não dependem dos folds processados).
    lin = lambda analise, grupo, met: _linha_unica(fontes["bootstrap"], scope="aggregate", dataset="thousand",  # noqa: E731
                                                   analysis=analise, group=grupo, metric=met)
    ctl.copia("C5 bootstrap.csv aggregate a eer", yb["agregado_a_eer"], comum.numero(lin("independent", "a", "eer")["estimate"]), fonte_b)
    ctl.copia("C5 bootstrap.csv aggregate b eer", yb["agregado_b_eer"], comum.numero(lin("independent", "b", "eer")["estimate"]), fonte_b)
    for chave, analise, met in (("agregado_diff_eer", "independent", "eer"),
                                ("agregado_diff_fnmr_fmr_0.001", "independent", "fnmr@fmr=0.001"),
                                ("pares_em_comum_agregado_diff_eer", "common", "eer")):
        linha = lin(analise, "diff", met)
        for j, coluna in enumerate(("estimate", "ci_low", "ci_high")):
            ctl.copia(f"C5 bootstrap.csv aggregate {analise} diff {met} {coluna}", yb[chave][j], comum.numero(linha[coluna]), fonte_b)
    yr = p["controles"]["resnet50_x_openiris"]
    fonte_vb = fontes["fonte"]["var_bootstrap"]
    for chave, grupo in (("agregado_a_eer", "a"), ("agregado_diff_eer", "diff")):
        linha = _linha_unica(fontes["var_bootstrap"], variant="resnet50", scope="aggregate", dataset="thousand",
                             comparison="vs_openiris", nan_policy="reject", group=grupo, metric="eer")
        for j, coluna in enumerate(("estimate", "ci_low", "ci_high")):
            ctl.copia(f"C6 exploratorio_variantes_bootstrap.csv aggregate {grupo} eer {coluna}", yr[chave][j],
                      comum.numero(linha[coluna]), fonte_vb)
    ye = p["controles"]["e2_hipotese"]
    fonte_h = fontes["fonte"]["hipotese"]
    linha = _linha_unica(fontes["hipotese"], scope="agregado", mode="independent", protected_system="biohash_stolen", metric="eer")
    for j, coluna in enumerate(("diff", "ci_low", "ci_high")):
        ctl.copia(f"C7 hipotese.csv agregado eer {coluna}", ye["agregado_diff_eer"][j], comum.numero(linha[coluna]), fonte_h)
    if not ctl.agregado("C5, C6 e C7 no escopo agregado (rascunho com parte dos folds)"):
        return
    for analise, comp in (("independent", "cnn_x_openiris_reject"), ("common", "cnn_x_openiris_pares_em_comum")):
        agg = a4[(comp, "todos")]
        for grupo in ("a", "b", "diff"):
            for met in metricas:
                ctl.estimativa(f"C5 bootstrap.csv {analise} aggregate {grupo} {met}", agg.groups[grupo][met],
                               lin(analise, grupo, met), fonte_b)
    agg = a4[("resnet50_x_openiris_reject", "todos")]
    for grupo in ("a", "b", "diff"):
        for met in metricas:
            linha = _linha_unica(fontes["var_bootstrap"], variant="resnet50", scope="aggregate", dataset="thousand",
                                 comparison="vs_openiris", nan_policy="reject", group=grupo, metric=met)
            ctl.estimativa(f"C6 exploratorio_variantes_bootstrap.csv aggregate {grupo} {met}", agg.groups[grupo][met],
                           linha, fonte_vb)
    agg = a4[("biohash_comprometido_x_nao_protegido", "todos")]
    for met in metricas:
        linha = _linha_unica(fontes["hipotese"], scope="agregado", mode="independent", protected_system="biohash_stolen",
                             metric=met)
        _controle_7_linha(ctl, f"C7 hipotese.csv agregado {met}", agg.groups["a"][met], agg.groups["b"][met],
                          agg.groups["diff"][met], linha, fonte_h)


def _linhas_entre_sensores(ex: comum.Execucao, fontes: Mapping[str, Any], ctl: Controles, nomes: Sequence[str]) -> list[dict]:
    """Definição 1: ``interval_all`` e ``lamp_all``; B a partir da linha do fold 0, conferidas as cinco iguais."""
    out = []
    campos = ("n_images_without_template", "n_genuine_not_compared", "n_impostor_not_compared")
    for nome in nomes:
        pares = ex.pares(nome)
        est = estrutura_dos_pares(pares)
        linhas = [r for r in fontes["falhas"] if r["pairset"] == nome and r["system"] == "openiris"]
        valores = {tuple(r[c] for c in campos) for r in linhas}
        ctl.verdade(f"C2 {nome}: as cinco linhas de falhas_extracao.csv (openiris) são iguais",
                    len(linhas) == 5 and len(valores) == 1, fontes["fonte"]["falhas"])
        r0 = _linha_unica(fontes["falhas"], pairset=nome, system="openiris", fold=0)
        out.append(linha_tentativas(nome, pares, est, r0))
    return out


# ---------------------------------------------------------------------------
# Passo 2: itens 5, 2, 3 e 6 por fold
# ---------------------------------------------------------------------------

def _item_5_fold(ex: comum.Execucao, ctl: Controles, cx: Contexto, F: Fold, codes, r5: dict, d5: list,
                 trocados: dict) -> None:
    from irisauth.baseline import hamming
    from irisauth.baseline.codes import baseline_setting, matcher_settings

    p = cx.p
    t0 = time.perf_counter()
    params_casador = hamming.MatcherParams.from_mapping(matcher_settings(ex.cfg))
    chunk = int(baseline_setting(ex.cfg, "score_chunk"))
    block = int(baseline_setting(ex.cfg, "score_block"))
    threads = int(p["assimetria_b"]["threads"])
    pares = F.pares
    gravado = F.s["openiris"]
    meta_b = F.s["_meta_openiris"]
    codes_sha = comum.sha256_arquivo(Path(codes.path))
    pairs_sha = comum.sha256_arquivo(layout.pairs_path(ex.cfg, F.nome))
    ctl.valor(f"C8 Fold {F.k}: parâmetros do casador = os do escore gravado", str(sorted(params_casador.to_dict().items())),
              str(sorted(dict(meta_b.get("matcher") or {}).items())), "meta de scores_openiris")
    ctl.valor(f"C8 Fold {F.k}: codes_sha256 = o do escore gravado", codes_sha, str(meta_b.get("codes_sha256")),
              "meta de scores_openiris")
    ctl.valor(f"C8 Fold {F.k}: pairs_sha256 = o do escore gravado", pairs_sha, str(meta_b.get("pairs_sha256")),
              "meta de scores_openiris")
    reescore = reescore_b(codes, F.rows_codes, pares.idx_a, pares.idx_b, params_casador, chunk, block, threads)
    ctl.verdade(f"C8 Fold {F.k}: reescore com a sonda em idx_a = scores_openiris, bit a bit (NaN nas mesmas posições)",
                iguais_bit_a_bit(reescore, gravado), f"artifacts/.../scores_openiris_{F.nome}.npz")
    del reescore
    trocado = reescore_b(codes, F.rows_codes, pares.idx_b, pares.idx_a, params_casador, chunk, block, threads)
    ctl.verdade(f"C14 Fold {F.k}: NaN do escore trocado nas mesmas posições do gravado",
                np.array_equal(np.isnan(trocado), np.isnan(gravado)), "escore trocado x scores_openiris")
    meta = {"system": "openiris_trocado", "pairset": F.nome, "fold": F.k, "rotulo": ex.rotulo,
            "probe": "idx_b", "gallery": "idx_a", "matcher": params_casador.to_dict(),
            "codes_sha256": codes_sha, "pairs_sha256": pairs_sha,
            "threads": threads, "score_chunk": chunk, "score_block": block}
    trocados[F.k] = (trocado, meta)
    dois = F.ok_img[pares.idx_a] & F.ok_img[pares.idx_b]
    for linha in descricao_assimetria(trocado, gravado, pares.label, dois, p["assimetria_b"]["quantis_abs_diferenca"]):
        d5.append({"fold": F.k, **linha})
    for pol in p["assimetria_b"]["politicas"]:
        dados = {"score_a": trocado, "score_b": gravado, "label": pares.label, "subj_a": pares.subj_a,
                 "subj_b": pares.subj_b, "subjects": pares.subjects}
        r5[pol][F.k] = bootstrap_do_fold(F.k, dados, cx.metricas, pol, cx.n_boot, cx.semente, cx.nivel, cx.n_folds)
    log.info("item 5, %s: %.1f s", comum.rotulo_fold(F.k), time.perf_counter() - t0)


def _item_2_fold(ex: comum.Execucao, ctl: Controles, cx: Contexto, F: Fold, D: Mapping[str, np.ndarray], E: np.ndarray,
                 ident_q: np.ndarray, indice: IndiceDePares, falhas_ids: set, fontes: Mapping[str, Any], R2: dict,
                 tt: list) -> None:
    p = cx.p
    tp = p["transacao_politicas"]
    t0 = time.perf_counter()
    inicios = [int(s) for s in tp["posicoes_inicio"]]
    cadastro = [int(c) for c in tp["posicoes_de_cadastro_permitidas"]]
    janela = int(tp["janela_maxima"])
    S = F.n_sujeitos
    C = F.classes.n
    k = F.k
    M = bootstrap.draw_multiplicities(S, cx.n_boot, cx.sementes_fold[k])
    tem_img = {"A": np.ones(F.ok_img.size, dtype=bool), "B": F.ok_img}
    por_individuo = np.unique(np.bincount(F.sujeito_img, minlength=S))
    if por_individuo.size != 1:
        raise comum.ErroComplementar("indivíduos com número diferente de imagens: a fórmula da FTA por tentativa supõe 20")
    ipi = int(por_individuo[0])
    # FTA por tentativa (uma vez por fold e sistema).
    for X in SISTEMAS_GRADE:
        f_s, n_s = contagens_fta_tentativa(tem_img[X], F.sujeito_img, S)
        e = estimativa("fta_tentativa", float(f_s.sum() / n_s.sum()), fta_tentativa_por_replica(M, f_s, ipi), cx.nivel)
        R2["fta_tentativa"][X][k] = {"est": e, "contagem": int(f_s.sum()), "denominador": int(n_s.sum())}
    # Controle 17 (FTA por tentativa de B).
    rb = _linha_unica(fontes["falhas"], fold=k, pairset=F.nome, system="openiris")
    ctl.valor(f"C17 Fold {k}: FTA por tentativa de B = n_images_without_template / 4.000",
              R2["fta_tentativa"]["B"][k]["est"].estimate, int(rb["n_images_without_template"]) / int(rb["n_images"]),
              fontes["fonte"]["falhas"])
    for ordem in ORDENS:
        qp = quadros_por_posicao(F.classes, ordem, p["ordem_dos_quadros"]["sorteio"]["indice_semente"],
                                 p["ordem_dos_quadros"]["sorteio"]["codigo_lado"])
        pos_img = imagens_por_posicao(F.classes, qp)
        pop = populacao_genuina(identicos_por_posicao(ident_q, qp), inicios, cadastro, janela)
        tr = montar_transacoes(F.classes.sujeito, pop, len(inicios))
        if tr.n_impostoras != int(p["controles"]["transacoes_impostoras_por_fold"]["grade"]):
            raise comum.ErroComplementar("número de transações impostoras da grade diferente do conferido no controle 1")
        _conferir_existencia(E, pos_img, tr, inicios, cadastro, janela)
        tem_pos = {X: tem_img[X][pos_img] for X in SISTEMAS_GRADE}
        escores: dict[tuple, np.ndarray] = {}
        for kk in tp["k_cadastro"]:
            kk = int(kk)
            for X in SISTEMAS_GRADE:
                ref_pos = referencias(tem_pos[X], kk)
                ref_img = imagem_de_referencia(pos_img, ref_pos)
                R2["fte"][(X, ordem, kk)][k] = {"contagem": int((ref_pos < 0).sum()), "denominador": C}
                G = escores_de_tentativa(D[X], ref_img, pos_img)
                for n in tp["n_verificacao"]:
                    escores[(X, kk, int(n))] = escores_das_transacoes(janelas(G, inicios, int(n)), tr)
                del G
        # Controle 15.
        for n in tp["n_verificacao"]:
            ctl.verdade(f"C15 Fold {k}, ordem {ordem}, n = {n}: escores de transação de A com k = 1 e k = 2 idênticos",
                        iguais_bit_a_bit(escores[("A", 1, int(n))], escores[("A", 2, int(n))]), "definição 2")
        # Controle 16 (i).
        if ordem == "indice":
            img = F.classes.imagem
            ref0 = np.concatenate([img[tr.gen_c, 0], img[tr.imp_c, 0]])
            sonda = np.concatenate([pos_img[tr.gen_c, np.asarray(inicios)[tr.gen_s]],
                                    pos_img[tr.imp_d, np.asarray(inicios)[tr.imp_s]]])
            linhas = indice.linhas(ref0, sonda)
            for X, sis in (("A", "cnn"), ("B", "openiris")):
                ctl.verdade(f"C16 Fold {k}: k = 1, n = 1, ordem por índice: escore de transação de {X} = escore gravado "
                            "do par (quadro 00 de c, quadro s)", iguais_bit_a_bit(escores[(X, 1, 1)], F.s[sis][linhas]),
                            f"scores_{sis}_{F.nome}")
            # Controle 17 (FTE de B).
            com_falha = np.asarray([str(F.pares.image_ids[i]) in falhas_ids for i in img[:, 0]])
            ctl.valor(f"C17 Fold {k}: FTE de B com k = 1, ordem por índice = classes com o quadro 00 em failures.csv",
                      R2["fte"][("B", "indice", 1)][k]["contagem"], int(com_falha.sum()),
                      "artifacts/full/openiris/thousand/failures.csv")
        # FTA por transação (depende de n e da ordem).
        for X in SISTEMAS_GRADE:
            for n in tp["n_verificacao"]:
                w_s, g_s = contagens_fta_transacao(tem_pos[X], tr, inicios, int(n), S)
                e = estimativa("fta_transacao", float(w_s.sum() / g_s.sum()), razao_por_replica(M, w_s, g_s), cx.nivel)
                R2["fta_transacao"][(X, ordem, int(n))][k] = {"est": e, "contagem": int(w_s.sum()),
                                                               "denominador": int(g_s.sum())}
        # Bootstrap de cada célula e suporte.
        for kk in tp["k_cadastro"]:
            for n in tp["n_verificacao"]:
                kk, n = int(kk), int(n)
                a, b = escores[("A", kk, n)], escores[("B", kk, n)]
                dados = {"score_a": a, "score_b": b, "label": tr.label, "subj_a": tr.subj_a, "subj_b": tr.subj_b,
                         "subjects": F.pares.subjects}
                R2["boot"][(ordem, kk, n)][k] = bootstrap_do_fold(k, dados, cx.metricas, "reject", cx.n_boot,
                                                                  cx.semente, cx.nivel, cx.n_folds)
                for X, v in (("A", a), ("B", b)):
                    R2["suporte"][(ordem, kk, n, X)][k] = pontos_e_suporte(v, tr.label, tr.subj_a, tr.subj_b, "reject", cx.alvos)
                    gen = tr.label == 1
                    tt.append({"fold": k, "analise": "grade", "ordem": ordem, "k_ou_m": kk, "n_ou_v": n, "sistema": X,
                               "n_transacoes_genuinas": tr.n_genuinas, "n_transacoes_impostoras": tr.n_impostoras,
                               "n_genuinas_retiradas_identicas": tr.n_retiradas,
                               "n_olhos_sem_cadastro": R2["fte"][(X, ordem, kk)][k]["contagem"],
                               "n_genuinas_sem_escore": int(np.isnan(v[gen]).sum()),
                               "n_impostoras_sem_escore": int(np.isnan(v[~gen]).sum())})
        del escores
    log.info("item 2, %s: %.1f s", comum.rotulo_fold(k), time.perf_counter() - t0)


def _conferir_existencia(E: np.ndarray, pos_img: np.ndarray, tr: Transacoes, inicios: Sequence[int],
                         cadastro: Sequence[int], janela: int) -> None:
    """Toda tentativa genuína da população fixa usa um par gravado, com qualquer referência permitida."""
    ini = np.asarray(inicios, dtype=np.int64)[tr.gen_s]
    for c0 in cadastro:
        ref = pos_img[tr.gen_c, int(c0)]
        for j in range(int(janela)):
            if not E[ref, pos_img[tr.gen_c, ini + j]].all():
                raise comum.ErroComplementar("tentativa genuína da população fixa sem par gravado")


def _item_3_fold(ctl: Controles, cx: Contexto, F: Fold, D: Mapping[str, np.ndarray], E: np.ndarray,
                 indice: IndiceDePares, R3: dict, tt: list) -> None:
    p = cx.p
    rf = p["referencia_fixa"]
    k = F.k
    q0 = int(rf["quadro_referencia"])
    tr = transacoes_referencia_fixa(F.classes, E, q0, [int(q) for q in rf["quadros_sonda_genuina"]])
    if [int(q) for q in rf["quadros_sonda_impostora"]] != [int(q) for q in rf["quadros_sonda_genuina"]]:
        raise comum.ErroComplementar("quadros de sonda genuína e impostora diferentes na referência fixa")
    if tr.label.size - tr.gen_c.size != int(p["controles"]["transacoes_impostoras_por_fold"]["referencia_fixa"]):
        raise comum.ErroComplementar("número de transações impostoras da referência fixa diferente do controle 1")
    ref, sonda = pares_da_referencia_fixa(F.classes, tr, q0)
    s = {"A": escores_referencia_fixa(D["A"], np.ones(F.ok_img.size, bool), ref, sonda),
         "B": escores_referencia_fixa(D["B"], F.ok_img, ref, sonda)}
    # Controle 16 (ii).
    pares = F.pares
    quadro = comum.indice_de_quadro(pares.image_ids)
    qa, qb = quadro[pares.idx_a], quadro[pares.idx_b]
    sub = ((pares.label == 1) & (qa == q0) & (qb != q0)) | ((pares.label == 0) & ((qa == q0) ^ (qb == q0)))
    linhas = indice.linhas(ref, sonda)
    ctl.verdade(f"C16 Fold {k}: populações da referência fixa = subconjuntos de pares gravados, par a par",
                np.array_equal(np.sort(linhas), np.flatnonzero(sub)), f"data/pairs/{F.nome}.npz")
    for X, sis in (("A", "cnn"), ("B", "openiris")):
        ctl.verdade(f"C16 Fold {k}: escores da referência fixa de {X} = escores gravados dos mesmos pares",
                    iguais_bit_a_bit(s[X], F.s[sis][linhas]), f"scores_{sis}_{F.nome}")
    fte_b = int((~F.ok_img[F.classes.imagem[:, q0]]).sum())
    gen = tr.label == 1
    sem_b = int(np.isnan(s["B"][gen]).sum())
    leituras = {"reject": (s["A"], s["B"], "reject"),
                "pares_em_comum": (np.where(np.isnan(s["B"]), np.nan, s["A"]).astype(np.float32), s["B"], "omit")}
    for leitura in rf["leituras"]:
        a, b, pol = leituras[leitura]
        dados = {"score_a": a, "score_b": b, "label": tr.label, "subj_a": tr.subj_a, "subj_b": tr.subj_b,
                 "subjects": pares.subjects}
        R3["boot"][leitura][k] = bootstrap_do_fold(k, dados, cx.metricas, pol, cx.n_boot, cx.semente, cx.nivel, cx.n_folds)
        usados = ~np.isnan(b) if pol == "omit" else np.ones(tr.label.size, bool)
        R3["n"][leitura][k] = {"n_genuinas": int((usados & gen).sum()), "n_impostoras": int((usados & ~gen).sum()),
                               "n_genuinas_sem_escore_B": sem_b, "fte_B_contagem": fte_b,
                               "n_genuinas_total": int(gen.sum())}
        for X, v in (("A", a), ("B", b)):
            R3["suporte"][(leitura, X)][k] = pontos_e_suporte(v, tr.label, tr.subj_a, tr.subj_b, pol, cx.alvos)
    for X in SISTEMAS_GRADE:
        tt.append({"fold": k, "analise": "referencia_fixa", "ordem": "indice", "k_ou_m": 1, "n_ou_v": 1, "sistema": X,
                   "n_transacoes_genuinas": int(gen.sum()), "n_transacoes_impostoras": int((~gen).sum()),
                   "n_genuinas_retiradas_identicas": tr.n_fora,
                   "n_olhos_sem_cadastro": fte_b if X == "B" else 0,
                   "n_genuinas_sem_escore": int(np.isnan(s[X][gen]).sum()),
                   "n_impostoras_sem_escore": int(np.isnan(s[X][~gen]).sum())})


def _controle_9_e_10(ex: comum.Execucao, ctl: Controles, cx: Contexto, k: int, ids: np.ndarray, emb32: np.ndarray,
                     emb_path: Path, pv) -> dict:
    """Controles 9 (limiares de validação) e 10 (limiar do ciclo de vida); devolve os limiares a priori."""
    from irisauth.models import scoring
    from irisauth.mvp.thresholds import compute_thresholds
    from irisauth.protection.scenarios import protected_scores

    p = cx.p
    y = p["controles"]["limiares_validacao"]
    vc = p["varias_capturas"]
    dir_e1 = layout.e1_primary_dir(ex.cfg, k)
    thr = ex.json_entrada(dir_e1 / "protected_thresholds.json")
    mm = ex.json_entrada(dir_e1 / "model_meta.json")
    fonte_t = _rel(ex, dir_e1 / "protected_thresholds.json")
    fonte_m = _rel(ex, dir_e1 / "model_meta.json")
    gravados = thr["by_bits"][str(int(vc["n_bits"]))]["scenarios"]["stolen"]["thresholds"]
    sc = protected_scores(emb32, ids, pv, int(vc["n_bits"]), token_seed=int(vc["token_seed"]), scenarios=["stolen"])
    g, i = biometric.split_scores(sc["stolen"], pv.label)
    calc = compute_thresholds(g, i, fmr_targets=[0.01, 0.001], nan_policy="reject")["thresholds"]
    for chave, chave_y in (("eer", "stolen_eer"), ("fmr_0.01", "stolen_fmr_0.01"), ("fmr_0.001", "stolen_fmr_0.001")):
        ctl.valor(f"C9 Fold {k}: limiar protegido {chave} (compute_thresholds na validação)", calc[chave], gravados[chave], fonte_t)
        ctl.copia(f"C9 Fold {k}: limiar protegido {chave}", y[chave_y][k], gravados[chave], fonte_t)
    cos = scoring.cosine_pair_scores(emb32, ids, pv)
    gc, ic = biometric.split_scores(cos, pv.label)
    ctl.valor(f"C9 Fold {k}: unprotected_val_eer", float(biometric.eer(gc, ic)), thr["unprotected_val_eer"], fonte_t)
    ctl.copia(f"C9 Fold {k}: unprotected_val_eer", y["unprotected_val_eer"][k], thr["unprotected_val_eer"], fonte_t)
    lim_cos = scoring.impostor_threshold_at_fmr(ic, float(vc["far_alvo"]))
    ctl.valor(f"C9 Fold {k}: limiar do cosseno fmr_0.001 (impostor_threshold_at_fmr na validação)", lim_cos,
              mm["thresholds"]["fmr_0.001"], fonte_m)
    ctl.valor(f"C9 Fold {k}: thresholds.fmr_0.001 = cosine_thresholds.fmr_0.001", mm["thresholds"]["fmr_0.001"],
              thr["cosine_thresholds"]["fmr_0.001"], f"{fonte_m} x {fonte_t}")
    ctl.copia(f"C9 Fold {k}: limiar do cosseno fmr_0.001", y["cosseno_fmr_0.001"][k], mm["thresholds"]["fmr_0.001"], fonte_m)
    ctl.valor(f"C9 Fold {k}: SHA-256 de embeddings_thousand.npz = embeddings_sha256", comum.sha256_arquivo(emb_path),
              thr["embeddings_sha256"], fonte_t)
    # Controle 10.
    op = ex.entrada(Path(ex.cfg.paths.results) / "e2" / "dados" / f"operacoes_fold{k}.csv")
    with open(op, newline="", encoding="utf-8") as fh:
        linhas = [r for r in _csv.DictReader(fh) if r.get("step") == "verify_genuine"]
    fonte_o = _rel(ex, op)
    ctl.valor(f"C10 Fold {k}: linhas verify_genuine (aquecimento incluído)", len(linhas),
              int(p["controles"]["operacoes_e2"]["linhas_verify_genuine_por_fold"]), fonte_o)
    valores = sorted({float(r["threshold"]) for r in linhas})
    ctl.valor(f"C10 Fold {k}: valores distintos de threshold", len(valores), 1, fonte_o)
    ctl.valor(f"C10 Fold {k}: limiar do ciclo de vida = fmr_0.001 com token comprometido", valores[0] if valores else None,
              gravados["fmr_0.001"], f"{fonte_o} x {fonte_t}")
    return {"nao_protegido": float(mm["thresholds"]["fmr_0.001"]), "biohash_comprometido": float(gravados["fmr_0.001"])}


def _controle_12(ctl: Controles, cx: Contexto, fontes: Mapping[str, Any]) -> list[dict]:
    """Controle 12 e a referência do ciclo de vida (sem recálculo): linhas de ``ciclo_de_vida_referencia.csv``."""
    ren = fontes["renovabilidade"]
    fonte = fontes["fonte"]["renovabilidade"]
    yc = cx.p["varias_capturas"]["ciclo_de_vida"]
    ycc = cx.p["controles"]["ciclo_de_vida"]
    out = []
    for chave in ("aceito_antes_da_revogacao", "novo_template_aceito"):
        desc = yc[chave]["descricao"]
        folds = [r for r in ren if r["description"] == desc and r["fold"] != "todos"]
        todos = _linha_unica(ren, description=desc, fold="todos")
        if todos is None or sorted(r["fold"] for r in folds) != ["0", "1", "2", "3", "4"]:
            ctl.valor(f"C12 {desc}: linhas por fold e linha 'todos'", "ausente", "presente", fonte)
        soma_s = sum(int(r["successes"]) for r in folds)
        soma_n = sum(int(r["n"]) for r in folds)
        ctl.valor(f"C12 {desc}: soma dos folds 0 a 4 (sucessos) = linha 'todos'", soma_s, int(todos["successes"]), fonte)
        ctl.valor(f"C12 {desc}: soma dos folds 0 a 4 (n) = linha 'todos'", soma_n, int(todos["n"]), fonte)
        ctl.copia(f"C12 {desc}: sucessos", ycc[chave][0], int(todos["successes"]), fonte)
        ctl.copia(f"C12 {desc}: n", ycc[chave][1], int(todos["n"]), fonte)
        ctl.copia(f"C12 {desc}: sucessos (referência do item 6)", yc[chave]["sucessos"], int(todos["successes"]), fonte)
        ctl.copia(f"C12 {desc}: n (referência do item 6)", yc[chave]["n"], int(todos["n"]), fonte)
        for j, coluna in enumerate(("ci_low", "ci_high")):
            ctl.copia(f"C12 {desc}: {coluna}", yc[chave]["ic95"][j], comum.numero(todos[coluna]), fonte)
        out.append({"descricao": desc, "sucessos": int(todos["successes"]), "n": int(todos["n"]),
                    "taxa": comum.numero(todos["rate"]), "ic_inf": comum.numero(todos["ci_low"]),
                    "ic_sup": comum.numero(todos["ci_high"]),
                    "fonte": f"{fonte} (linha 'todos'); results/full/e2/relatorio_e2.md, linhas 138 e 142"})
    return out


def _item_6_fold(ex: comum.Execucao, ctl: Controles, cx: Contexto, F: Fold, E: np.ndarray, ident_q: np.ndarray,
                 indice: IndiceDePares, R6: dict, tt: list) -> None:
    p = cx.p
    vc = p["varias_capturas"]
    k = F.k
    t0 = time.perf_counter()
    ids, emb64, _ = ex.embeddings(k, "thousand")
    emb_path = layout.e1_primary_dir(ex.cfg, k) / "embeddings_thousand.npz"
    emb32 = para_float32(emb64)
    del emb64
    pv = ex.pares(p["pares"]["validacao"].format(fold=k))
    a_priori = _controle_9_e_10(ex, ctl, cx, k, ids, emb32, emb_path, pv)
    inicios = [int(s) for s in vc["posicoes_inicio"]]
    cadastro = [int(c) for c in vc["posicoes_de_cadastro_permitidas"]]
    janela = max(int(v) for v in vc["v_verificacao"])
    n_bits = int(vc["n_bits"])
    S = F.n_sujeitos
    M = bootstrap.draw_multiplicities(S, cx.n_boot, cx.sementes_fold[k])
    classes_v = classes_do_conjunto(pv.image_ids, pv.subjects, cx.Q)
    conj = {}
    for parte, pares, classes in (("teste", F.pares, F.classes), ("validacao", pv, classes_v)):
        rows = pares.align(ids)
        if np.any(rows < 0):
            raise comum.ErroComplementar(f"{int((rows < 0).sum())} imagens de {pares.name} sem embedding")
        X32 = emb32[rows]
        P = matrizes_de_projecao(classes.class_ids(), int(vc["token_seed"]), n_bits, X32.shape[1], vc["contexto_token"])
        conj[parte] = {"pares": pares, "classes": classes, "X32": X32, "P": P,
                       "amostras": palavras_das_amostras(X32.astype(np.float64), P)}
    for ordem in ORDENS:
        qp_por = {}
        G: dict[tuple, np.ndarray] = {}
        for parte, c in conj.items():
            classes = c["classes"]
            qp = quadros_por_posicao(classes, ordem, p["ordem_dos_quadros"]["sorteio"]["indice_semente"],
                                     p["ordem_dos_quadros"]["sorteio"]["codigo_lado"])
            pos_img = imagens_por_posicao(classes, qp)
            qp_por[parte] = pos_img
            for m in vc["m_cadastro"]:
                m = int(m)
                T = np.empty((classes.n, c["X32"].shape[1]), dtype=np.float32)
                U = np.empty((classes.n, c["X32"].shape[1]), dtype=np.float64)
                for ci in range(classes.n):
                    T[ci], U[ci] = template_nao_protegido(c["X32"][pos_img[ci, :m]])
                att = {"nao_protegido": escores_nao_protegidos(T, c["X32"]),
                       "biohash_comprometido": escores_protegidos(palavras_de_referencia(U, c["P"]), c["amostras"], n_bits)}
                for prot in PROTECOES:
                    G[(parte, m, prot)] = att[prot][:, pos_img]
        pos_t = qp_por["teste"]
        pop = populacao_genuina(identicos_por_posicao(ident_q, quadros_por_posicao(
            F.classes, ordem, p["ordem_dos_quadros"]["sorteio"]["indice_semente"],
            p["ordem_dos_quadros"]["sorteio"]["codigo_lado"])), inicios, cadastro, janela)
        tr = montar_transacoes(F.classes.sujeito, pop, len(inicios))
        tr_v = montar_transacoes(classes_v.sujeito, None, len(inicios))
        ti = p["controles"]["transacoes_impostoras_por_fold"]
        if tr.n_impostoras != int(ti["varias_capturas_teste"]) or tr_v.n_impostoras != int(ti["varias_capturas_validacao"]):
            raise comum.ErroComplementar("número de transações impostoras do item 6 diferente do controle 1")
        _conferir_existencia(E, pos_t, tr, inicios, cadastro, janela)
        gen = tr.label == 1
        for m in vc["m_cadastro"]:
            for v in vc["v_verificacao"]:
                m, v = int(m), int(v)
                for prot in PROTECOES:
                    st = escores_das_transacoes(janelas(G[("teste", m, prot)], inicios, v), tr)
                    sv = escores_das_transacoes(janelas(G[("validacao", m, prot)], inicios, v), tr_v)
                    if m == 1 and v == 1:
                        _controle_11(ctl, F, prot, ordem, st, tr, pos_t, inicios, indice)
                    limiares = {"a_priori_gravado": a_priori[prot],
                                "recalibrado_validacao": _impostor_threshold(sv, float(vc["far_alvo"]))}
                    for tipo, t in limiares.items():
                        R6["valores"][(ordem, m, v, prot, tipo)][k] = _taxas_no_limiar(
                            cx, M, st, tr, t, S, sv if tipo == "recalibrado_validacao" else None,
                            k == 0 and 0 in cx.folds, ctl, f"{ordem}, m = {m}, v = {v}, {prot}, {tipo}")
                    tt.append({"fold": k, "analise": "varias_capturas_teste", "ordem": ordem, "k_ou_m": m, "n_ou_v": v,
                               "sistema": prot, "n_transacoes_genuinas": tr.n_genuinas,
                               "n_transacoes_impostoras": tr.n_impostoras, "n_genuinas_retiradas_identicas": tr.n_retiradas,
                               "n_olhos_sem_cadastro": 0, "n_genuinas_sem_escore": int(np.isnan(st[gen]).sum()),
                               "n_impostoras_sem_escore": int(np.isnan(st[~gen]).sum())})
                    tt.append({"fold": k, "analise": "varias_capturas_validacao", "ordem": ordem, "k_ou_m": m,
                               "n_ou_v": v, "sistema": prot, "n_transacoes_genuinas": 0,
                               "n_transacoes_impostoras": tr_v.n_impostoras, "n_genuinas_retiradas_identicas": None,
                               "n_olhos_sem_cadastro": 0, "n_genuinas_sem_escore": None,
                               "n_impostoras_sem_escore": int(np.isnan(sv).sum())})
        del G
    if k == 0 and 0 in cx.folds:
        R6["controle_18"] = True
    log.info("item 6, %s: %.1f s", comum.rotulo_fold(k), time.perf_counter() - t0)


def _impostor_threshold(impostor: np.ndarray, alvo: float) -> float:
    """Definição 6 (ii): ``irisauth.models.scoring.impostor_threshold_at_fmr`` nas transações impostoras de validação."""
    from irisauth.models import scoring

    return float(scoring.impostor_threshold_at_fmr(impostor, float(alvo)))


def _controle_11(ctl: Controles, F: Fold, prot: str, ordem: str, st: np.ndarray, tr: Transacoes, pos_img: np.ndarray,
                 inicios: Sequence[int], indice: IndiceDePares) -> None:
    """Controle 11: item 6 com m = 1 e v = 1, contra os escores gravados nos mesmos pares."""
    ini = np.asarray(inicios, dtype=np.int64)
    ref = np.concatenate([pos_img[tr.gen_c, 0], pos_img[tr.imp_c, 0]])
    amostra = np.concatenate([pos_img[tr.gen_c, ini[tr.gen_s]], pos_img[tr.imp_d, ini[tr.imp_s]]])
    linhas = indice.linhas(ref, amostra)
    ng = tr.n_genuinas
    if prot == "nao_protegido":
        ctl.verdade(f"C11 Fold {F.k}, ordem {ordem}: m = v = 1 sem proteção = escores gravados de A, bit a bit",
                    iguais_bit_a_bit(st, F.s["cnn"][linhas]), f"scores_cnn_{F.nome}")
        return
    gravado = F.s["biohash_stolen"][linhas]
    ctl.verdade(f"C11 Fold {F.k}, ordem {ordem}: m = v = 1 protegidos genuínos = gravados com token comprometido",
                iguais_bit_a_bit(st[:ng], gravado[:ng]), f"scores_biohash_stolen_{F.nome}")
    menor = ref[ng:] < amostra[ng:]
    ctl.verdade(f"C11 Fold {F.k}, ordem {ordem}: m = v = 1 protegidos impostores = gravados quando a referência tem "
                "índice menor", iguais_bit_a_bit(st[ng:][menor], gravado[ng:][menor]), f"scores_biohash_stolen_{F.nome}")


def _taxas_no_limiar(cx: Contexto, M: np.ndarray, st: np.ndarray, tr: Transacoes, limiar: float, S: int,
                     sv: np.ndarray | None, conferir_18: bool, ctl: Controles, rotulo: str) -> dict:
    """Definição 6, "Métricas no teste, com o limiar fixado", e incerteza por fórmula exata.

    ``biometric.rates_at_threshold`` dá (FMR, FNMR) com ``reject``; as réplicas usam as multiplicidades do fold.
    """
    gen = tr.label == 1
    g, i = st[gen], st[~gen]
    far, frr = biometric.rates_at_threshold(g, i, float(limiar), "reject")
    with np.errstate(invalid="ignore"):
        rej = ~(g >= float(limiar))
        acc = i >= float(limiar)
    sg = tr.subj_a[gen]
    r_s = np.bincount(sg[rej], minlength=S).astype(np.float64)
    g_s = np.bincount(sg, minlength=S).astype(np.float64)
    sa, sb = tr.subj_a[~gen], tr.subj_b[~gen]
    a_st = contagens_por_par(sa, sb, acc, S)
    n_st = contagens_por_par(sa, sb, np.ones(i.size, bool), S)
    frr_b = razao_por_replica(M, r_s, g_s)
    far_b = far_por_replica(M, a_st, n_st)
    if conferir_18:
        m0 = np.asarray(M[0], dtype=np.float64)
        ctl.valor(f"C18 Fold 0, {rotulo}: FRR da réplica 0 (fórmula) = fnmr_at_threshold com pesos", frr_b[0],
                  biometric.fnmr_at_threshold(g, float(limiar), "reject", weights=m0[sg]), "irisauth.metrics.biometric")
        ctl.valor(f"C18 Fold 0, {rotulo}: FAR da réplica 0 (fórmula) = fmr_at_threshold com pesos", far_b[0],
                  biometric.fmr_at_threshold(i, float(limiar), "reject", weights=m0[sa] * m0[sb]),
                  "irisauth.metrics.biometric")
    out = {
        "taxa_aceitacao_genuina": estimativa("taxa_aceitacao_genuina", 1.0 - frr, 1.0 - frr_b, cx.nivel),
        "frr": estimativa("frr", frr, frr_b, cx.nivel),
        "far_realizada": estimativa("far_realizada", far, far_b, cx.nivel),
        "limiar": float(limiar),
        "far_validacao": float(biometric.fmr_at_threshold(sv, float(limiar), "reject")) if sv is not None else None,
        "n_genuinas": int(gen.sum()), "n_impostoras": int((~gen).sum()),
    }
    return out


def _passo_2_fold(ex: comum.Execucao, ctl: Controles, cx: Contexto, k: int, codes, falhas_ids: set,
                  fontes: Mapping[str, Any], R: dict, tt: list) -> None:
    t0 = time.perf_counter()
    F = _carregar_fold(ex, cx, k, codes, todos=False)
    st, _, _ = _escores_protegidos_gravados(ex, k, F.nome)
    F.s["biohash_stolen"] = st
    pares = F.pares
    N = int(pares.image_ids.size)
    D = {"A": matriz_densa(N, pares.idx_a, pares.idx_b, F.s["cnn"]),
         "B": matriz_densa(N, pares.idx_a, pares.idx_b, F.s["openiris"])}
    E = matriz_de_existencia(N, pares.idx_a, pares.idx_b)
    ident_q = identicos_por_quadro(E, F.classes)
    indice = IndiceDePares.de(pares.idx_a, pares.idx_b, N)
    _item_5_fold(ex, ctl, cx, F, codes, R["5"]["boot"], R["5"]["descricao"], R["5"]["trocados"])
    _item_2_fold(ex, ctl, cx, F, D, E, ident_q, indice, falhas_ids, fontes, R["2"], tt)
    _item_3_fold(ctl, cx, F, D, E, indice, R["3"], tt)
    del D
    _item_6_fold(ex, ctl, cx, F, E, ident_q, indice, R["6"], tt)
    log.info("passo 2, %s: %.1f s", comum.rotulo_fold(k), time.perf_counter() - t0)


def _novo_dict() -> dict:
    from collections import defaultdict

    return defaultdict(dict)


def executar(ex: comum.Execucao, folds: list[int]) -> dict:
    """Executa o bloco (controles, itens 1 a 6) e grava as saídas; devolve o resumo."""
    from irisauth.baseline.codes import load_codes

    p = ex.parametros
    _conferir_parametros(p, ex.cfg)
    cx = _contexto(p, folds)
    ctl = Controles(ex, todos_os_folds=sorted(folds) == sorted(int(k) for k in p["folds"]))
    fontes = _ler_fontes(ex)
    codes = load_codes(ex.entrada(layout.codes_path(ex.cfg, "thousand")))
    caminho_falhas = Path(ex.cfg.paths.artifacts) / "openiris" / "thousand" / "failures.csv"
    linhas_falhas = [r["image_id"] for r in comum.linhas_csv(ex.entrada(caminho_falhas))]
    falhas_ids = set(linhas_falhas)
    sem_template = {str(i) for i, ok in zip(codes.image_ids, codes.ok) if not ok}
    ctl.verdade("C2 imagens com ok falso em codes.npz = linhas de failures.csv", sem_template == falhas_ids
                and len(falhas_ids) == len(linhas_falhas), _rel(ex, caminho_falhas))
    ctl.valor("C2 linhas de failures.csv", len(linhas_falhas),
              int(p["controles"]["falhas_b_teste"]["linhas_failures_csv"]), "configs/complementar.yaml (C06, controle 2)")
    # Passo 1: controles antes de qualquer transação, item 1 e item 4.
    r4, s4, n4 = _novo_dict(), _novo_dict(), _novo_dict()
    tentativas: list[dict] = []
    for k in folds:
        _passo_1_fold(ex, ctl, cx, k, codes, fontes, r4, s4, n4, tentativas)
    tentativas += _linhas_entre_sensores(ex, fontes, ctl, p["pares"]["entre_sensores"])
    a4 = {chave: agregar(v, cx.n_folds) for chave, v in r4.items()}
    _controles_5_a_7_agregado(ctl, cx, a4, fontes)
    # Passo 2: controle 12, itens 5, 2, 3 e 6.
    ciclo = _controle_12(ctl, cx, fontes)
    R = {"2": {"boot": _novo_dict(), "suporte": _novo_dict(), "fte": _novo_dict(), "fta_tentativa": _novo_dict(),
               "fta_transacao": _novo_dict()},
         "3": {"boot": _novo_dict(), "n": _novo_dict(), "suporte": _novo_dict()},
         "5": {"boot": _novo_dict(), "descricao": [], "trocados": {}},
         "6": {"valores": _novo_dict(), "controle_18": False}}
    tt: list[dict] = []
    for k in folds:
        _passo_2_fold(ex, ctl, cx, k, codes, falhas_ids, fontes, R, tt)
    if not R["6"]["controle_18"]:
        ctl.nao_conferidos.append("C18 (o Fold 1, índice 0, não está entre os folds processados)")
    # Saídas (todos os controles já passaram).
    tabelas = montar_tabelas(ex, cx, r4, a4, s4, n4, R, tentativas, tt, ciclo)
    artefatos = gravar_artefatos(ex, cx, R["5"]["trocados"])
    escrever_saidas(ex, cx, tabelas, artefatos, ctl)
    return tabelas["resumo"]


# ============================================================================
# Tabelas
# ============================================================================

def _est_campos(e: Estimate | None) -> dict:
    if e is None:
        return {"estimativa": None, "ic_inf": None, "ic_sup": None, "nivel": None, "erro_padrao": None,
                "media_replicas": None, "n_boot": None, "n_validas": None}
    return {"estimativa": e.estimate, "ic_inf": e.ci_low, "ic_sup": e.ci_high, "nivel": e.ci_level,
            "erro_padrao": e.std_error, "media_replicas": e.boot_mean, "n_boot": e.n_boot, "n_validas": e.n_valid}


def _obs(metrica: str, sem_cruzamento: bool | None, marca: str, folds_sem: Sequence[int] = ()) -> str:
    partes = []
    if metrica == "eer":
        if sem_cruzamento:
            partes.append(OBS_SEM_CRUZAMENTO)
        if folds_sem:
            partes.append(f"{OBS_SEM_CRUZAMENTO} em {', '.join(comum.rotulo_fold(f) for f in folds_sem)}")
    elif alvo_da_metrica(metrica) == 0.0001:
        partes.append(marca)
    return "; ".join(partes)


def _obs_far(alvo: float, marca: str) -> str:
    """Convenção "Suporte": as linhas do alvo 0,0001 levam sempre a marca, inclusive as da FAR realizada."""
    return _obs(bootstrap.fnmr_at_fmr_name(float(alvo)), None, marca)


def montar_tabelas(ex: comum.Execucao, cx: Contexto, r4, a4, s4, n4, R, tentativas, tt, ciclo) -> dict:
    """Linhas de todas as saídas.

    DESVIO DA ESPECIFICAÇÃO (lacuna): as contagens de suporte são definidas "no limiar escolhido", que só existe
    por fold; no escopo agregado ``n_falsos_aceites`` e ``n_pares_de_individuos_com_fa`` ficam vazios. A FAR
    realizada do agregado é a média das FAR dos folds (regra geral do agregado), sem IC; as contagens de população
    (genuínas, impostoras, olhos sem cadastro) do agregado são a soma dos folds.
    """
    p = cx.p
    marca = p["suporte_far_baixa"]["marca_fixa"]["texto"]
    escopos = [escopo_fold(k) for k in cx.folds] + [ESCOPO_AGREGADO]
    nf = len(cx.folds)
    out: dict[str, Any] = {"tentativas": tentativas, "tentativas_transacoes": tt, "ciclo": ciclo}
    out["transacao_politicas"], aux2 = _tabela_grade(cx, R["2"], escopos, marca)
    out["referencia_fixa"], aux3 = _tabela_referencia_fixa(cx, R["3"], escopos, marca)
    out["impostores_por_lado"], aux4 = _tabela_lados(cx, r4, a4, s4, n4, escopos, marca)
    out["assimetria_b"] = R["5"]["descricao"]
    out["assimetria_b_metricas"], aux5 = _tabela_assimetria(cx, R["5"]["boot"], escopos)
    out["varias_capturas"], aux6 = _tabela_varias_capturas(cx, R["6"]["valores"], escopos)
    out["aux"] = {"2": aux2, "3": aux3, "4": aux4, "5": aux5, "6": aux6, "n_folds": nf}
    out["n_intervalos"] = sum(1 for nome in ("transacao_politicas", "referencia_fixa", "impostores_por_lado",
                                             "assimetria_b_metricas", "varias_capturas")
                              for r in out[nome] if _finito(r.get("ic_inf")) and _finito(r.get("ic_sup")))
    out["resumo"] = {}
    return out


def _tabela_grade(cx: Contexto, R2: Mapping, escopos: Sequence[str], marca: str) -> tuple[list[dict], dict]:
    p = cx.p
    tp = p["transacao_politicas"]
    ks = [int(k) for k in tp["k_cadastro"]]
    ns = [int(n) for n in tp["n_verificacao"]]
    nf = len(cx.folds)
    S = int(p["bootstrap"]["n_individuos_por_fold"])
    linhas: list[dict] = []
    agg_boot = {chave: agregar(v, cx.n_folds) for chave, v in R2["boot"].items()}
    agg_fta_t = {X: agregar({k: resultado_de_valores({"v": d["est"]}, cx.sementes_fold[k], S) for k, d in v.items()},
                            cx.n_folds).groups["value"]["v"] for X, v in R2["fta_tentativa"].items()}
    agg_fta_r = {chave: agregar({k: resultado_de_valores({"v": d["est"]}, cx.sementes_fold[k], S) for k, d in v.items()},
                                cx.n_folds).groups["value"]["v"] for chave, v in R2["fta_transacao"].items()}

    def niveis(escopo: str, ordem: str, kk: int, n: int) -> dict:
        if escopo == ESCOPO_AGREGADO:
            g = agg_boot[(ordem, kk, n)].groups
            return {"A": g["a"], "B": g["b"], "A_menos_B": g["diff"]}
        res = R2["boot"][(ordem, kk, n)][int(escopo[4:])]
        return {"A": res.a, "B": res.b, "A_menos_B": res.diff}

    def fta_r(escopo, X, ordem, n) -> Estimate:
        return agg_fta_r[(X, ordem, n)] if escopo == ESCOPO_AGREGADO else R2["fta_transacao"][(X, ordem, n)][int(escopo[4:])]["est"]

    def far_r(escopo, X, ordem, kk, n, alvo) -> float:
        vals = [R2["suporte"][(ordem, kk, n, X)][f]["alvos"][alvo]["far"] for f in cx.folds]
        return float(np.mean(vals)) if escopo == ESCOPO_AGREGADO else R2["suporte"][(ordem, kk, n, X)][int(escopo[4:])]["alvos"][alvo]["far"]

    def fte(escopo, X, ordem, kk) -> tuple[int, int]:
        d = R2["fte"][(X, ordem, kk)]
        if escopo == ESCOPO_AGREGADO:
            return sum(d[f]["contagem"] for f in cx.folds), sum(d[f]["denominador"] for f in cx.folds)
        return d[int(escopo[4:])]["contagem"], d[int(escopo[4:])]["denominador"]

    def base(escopo, ordem, kk, n, sistema, tipo, metrica) -> dict:
        fold = None if escopo == ESCOPO_AGREGADO else int(escopo[4:])
        return {"escopo": escopo, "fold": fold, "rotulo_fold": rotulo_escopo(escopo, nf), "ordem": ordem,
                "k_cadastro": kk, "n_verificacao": n, "sistema": sistema, "tipo": tipo, "metrica": metrica,
                "semente_bootstrap": cx.sementes_fold[fold] if fold is not None else None}

    for escopo in escopos:
        fold = None if escopo == ESCOPO_AGREGADO else int(escopo[4:])
        for X in SISTEMAS_GRADE:
            e = agg_fta_t[X] if fold is None else R2["fta_tentativa"][X][fold]["est"]
            cont = (sum(R2["fta_tentativa"][X][f]["contagem"] for f in cx.folds) if fold is None
                    else R2["fta_tentativa"][X][fold]["contagem"])
            den = (sum(R2["fta_tentativa"][X][f]["denominador"] for f in cx.folds) if fold is None
                   else R2["fta_tentativa"][X][fold]["denominador"])
            linhas.append({**base(escopo, TODAS, TODAS, TODAS, X, "valor", "fta_tentativa"), **_est_campos(e),
                           "contagem": cont, "denominador": den})
        for ordem in ORDENS:
            for kk in ks:
                for X in SISTEMAS_GRADE:
                    c, d = fte(escopo, X, ordem, kk)
                    linhas.append({**base(escopo, ordem, kk, TODAS, X, "valor", "fte"), **_est_campos(None),
                                   "estimativa": c / d, "contagem": c, "denominador": d})
            for n in ns:
                for X in SISTEMAS_GRADE:
                    e = fta_r(escopo, X, ordem, n)
                    d = R2["fta_transacao"][(X, ordem, n)]
                    cont = sum(d[f]["contagem"] for f in cx.folds) if fold is None else d[fold]["contagem"]
                    den = sum(d[f]["denominador"] for f in cx.folds) if fold is None else d[fold]["denominador"]
                    linhas.append({**base(escopo, ordem, TODAS, n, X, "valor", "fta_transacao"), **_est_campos(e),
                                   "contagem": cont, "denominador": den})
            for kk in ks:
                for n in ns:
                    niv = niveis(escopo, ordem, kk, n)
                    for sistema in ("A", "B", "A_menos_B"):
                        for met in cx.metricas:
                            sup = (R2["suporte"][(ordem, kk, n, sistema)][fold]
                                   if sistema != "A_menos_B" and fold is not None else None)
                            al = alvo_da_metrica(met)
                            folds_sem = ([f for f in cx.folds if R2["suporte"][(ordem, kk, n, sistema)][f]["sem_cruzamento"]]
                                         if fold is None and sistema != "A_menos_B" and met == "eer" else [])
                            linhas.append({**base(escopo, ordem, kk, n, sistema, "valor", nome_da_metrica(met, "frr_far")),
                                           **_est_campos(niv[sistema][met]),
                                           "n_falsos_aceites": sup["alvos"][al]["n_fa"] if sup and al else None,
                                           "n_pares_de_individuos_com_fa": sup["alvos"][al]["n_pares"] if sup and al else None,
                                           "observacao": _obs(met, sup["sem_cruzamento"] if sup else None, marca, folds_sem)})
                        if sistema != "A_menos_B":
                            for al in cx.alvos:
                                linhas.append({**base(escopo, ordem, kk, n, sistema, "valor", nome_far_realizada(al)),
                                               **_est_campos(None), "estimativa": far_r(escopo, sistema, ordem, kk, n, al),
                                               "observacao": _obs_far(al, marca)})
        # Variação com n.
        for ordem in ORDENS:
            for X in SISTEMAS_GRADE:
                for n in ns[1:]:
                    e = diferenca(fta_r(escopo, X, ordem, n), fta_r(escopo, X, ordem, ns[0]), cx.nivel)
                    linhas.append({**base(escopo, ordem, TODAS, n, X, "variacao_n", "fta_transacao"), **_est_campos(e)})
                    for kk in ks:
                        n1 = niveis(escopo, ordem, kk, ns[0])[X]
                        nn = niveis(escopo, ordem, kk, n)[X]
                        for met in cx.metricas:
                            linhas.append({**base(escopo, ordem, kk, n, X, "variacao_n", nome_da_metrica(met, "frr_far")),
                                           **_est_campos(diferenca(nn[met], n1[met], cx.nivel)),
                                           "observacao": _obs(met, None, marca)})
                        for al in cx.alvos:
                            linhas.append({**base(escopo, ordem, kk, n, X, "variacao_n", nome_far_realizada(al)),
                                           **_est_campos(None),
                                           "estimativa": far_r(escopo, X, ordem, kk, n, al) - far_r(escopo, X, ordem, kk, ns[0], al),
                                           "observacao": _obs_far(al, marca)})
        # Variação com a ordem.
        ordem_v = "sorteio_menos_indice"
        for X in SISTEMAS_GRADE:
            for kk in ks:
                c1, d1 = fte(escopo, X, "sorteio", kk)
                c0, _ = fte(escopo, X, "indice", kk)
                linhas.append({**base(escopo, ordem_v, kk, TODAS, X, "variacao_ordem", "fte"), **_est_campos(None),
                               "estimativa": (c1 - c0) / d1, "contagem": c1 - c0, "denominador": d1})
            for n in ns:
                e = diferenca(fta_r(escopo, X, "sorteio", n), fta_r(escopo, X, "indice", n), cx.nivel)
                linhas.append({**base(escopo, ordem_v, TODAS, n, X, "variacao_ordem", "fta_transacao"), **_est_campos(e)})
                for kk in ks:
                    ns_ = niveis(escopo, "sorteio", kk, n)[X]
                    ni_ = niveis(escopo, "indice", kk, n)[X]
                    for met in cx.metricas:
                        linhas.append({**base(escopo, ordem_v, kk, n, X, "variacao_ordem", nome_da_metrica(met, "frr_far")),
                                       **_est_campos(diferenca(ns_[met], ni_[met], cx.nivel)), "observacao": _obs(met, None, marca)})
                    for al in cx.alvos:
                        linhas.append({**base(escopo, ordem_v, kk, n, X, "variacao_ordem", nome_far_realizada(al)),
                                       **_est_campos(None),
                                       "estimativa": far_r(escopo, X, "sorteio", kk, n, al) - far_r(escopo, X, "indice", kk, n, al),
                                       "observacao": _obs_far(al, marca)})
    aux = {"agg_boot": agg_boot, "agg_fta_r": agg_fta_r, "agg_fta_t": agg_fta_t, "fte": fte, "niveis": niveis,
           "fta_r": fta_r, "far_r": far_r}
    return linhas, aux


def _tabela_referencia_fixa(cx: Contexto, R3: Mapping, escopos: Sequence[str], marca: str) -> tuple[list[dict], dict]:
    p = cx.p
    agg = {leitura: agregar(v, cx.n_folds) for leitura, v in R3["boot"].items()}
    linhas = []
    for escopo in escopos:
        fold = None if escopo == ESCOPO_AGREGADO else int(escopo[4:])
        for leitura in p["referencia_fixa"]["leituras"]:
            if fold is None:
                g = agg[leitura].groups
                niv = {"A": g["a"], "B": g["b"], "A_menos_B": g["diff"]}
                ns = {c: sum(R3["n"][leitura][f][c] for f in cx.folds)
                      for c in ("n_genuinas", "n_impostoras", "n_genuinas_sem_escore_B", "fte_B_contagem")}
            else:
                res = R3["boot"][leitura][fold]
                niv = {"A": res.a, "B": res.b, "A_menos_B": res.diff}
                ns = {c: R3["n"][leitura][fold][c] for c in ("n_genuinas", "n_impostoras", "n_genuinas_sem_escore_B",
                                                              "fte_B_contagem")}
            for grupo in ("A", "B", "A_menos_B"):
                for met in cx.metricas:
                    sup = R3["suporte"][(leitura, grupo)][fold] if grupo != "A_menos_B" and fold is not None else None
                    al = alvo_da_metrica(met)
                    folds_sem = ([f for f in cx.folds if R3["suporte"][(leitura, grupo)][f]["sem_cruzamento"]]
                                 if fold is None and grupo != "A_menos_B" and met == "eer" else [])
                    e = niv[grupo][met]
                    linhas.append({"escopo": escopo, "fold": fold, "leitura": leitura, "grupo": grupo,
                                   "metrica": nome_da_metrica(met, "fnmr_fmr"), "estimativa": e.estimate,
                                   "ic_inf": e.ci_low, "ic_sup": e.ci_high, **ns,
                                   "n_falsos_aceites": sup["alvos"][al]["n_fa"] if sup and al else None,
                                   "n_pares_de_individuos_com_fa": sup["alvos"][al]["n_pares"] if sup and al else None,
                                   "semente_bootstrap": cx.sementes_fold[fold] if fold is not None else None,
                                   "observacao": _obs(met, sup["sem_cruzamento"] if sup else None, marca, folds_sem)})
    return linhas, {"agg": agg}


def _tabela_lados(cx: Contexto, r4, a4, s4, n4, escopos: Sequence[str], marca: str) -> tuple[list[dict], dict]:
    p = cx.p
    linhas = []
    for comp in p["impostores_por_lado"]["comparacoes"]:
        nome = comp["nome"]
        sistema = {"a": comp["a"], "b": comp["b"], "diff": f"{comp['a']} − {comp['b']}"}
        for escopo in escopos:
            fold = None if escopo == ESCOPO_AGREGADO else int(escopo[4:])
            niv = {}
            for leitura in p["impostores_por_lado"]["leituras"]:
                if fold is None:
                    niv[leitura] = a4[(nome, leitura)].groups
                else:
                    res = r4[(nome, leitura)][fold]
                    niv[leitura] = {"a": res.a, "b": res.b, "diff": res.diff}
            for leitura in (*p["impostores_por_lado"]["leituras"], "mesmo_lado_menos_todos"):
                if leitura == "mesmo_lado_menos_todos":
                    ng = ni = None
                elif fold is None:
                    ng = sum(n4[(nome, leitura)][f][0] for f in cx.folds)
                    ni = sum(n4[(nome, leitura)][f][1] for f in cx.folds)
                else:
                    ng, ni = n4[(nome, leitura)][fold]
                for grupo in ("a", "b", "diff"):
                    for met in cx.metricas:
                        if leitura == "mesmo_lado_menos_todos":
                            e = diferenca(niv["mesmo_lado"][grupo][met], niv["todos"][grupo][met], cx.nivel)
                            sup = None
                            folds_sem = []
                        else:
                            e = niv[leitura][grupo][met]
                            sup = s4[(nome, leitura, grupo)][fold] if grupo != "diff" and fold is not None else None
                            folds_sem = ([f for f in cx.folds if s4[(nome, leitura, grupo)][f]["sem_cruzamento"]]
                                         if fold is None and grupo != "diff" and met == "eer" else [])
                        al = alvo_da_metrica(met)
                        linhas.append({"escopo": escopo, "fold": fold, "comparacao": nome, "leitura": leitura,
                                       "grupo": grupo, "sistema": sistema[grupo], "metrica": nome_da_metrica(met, "fnmr_fmr"),
                                       "estimativa": e.estimate, "ic_inf": e.ci_low, "ic_sup": e.ci_high,
                                       "n_genuinos": ng, "n_impostores": ni,
                                       "n_falsos_aceites": sup["alvos"][al]["n_fa"] if sup and al else None,
                                       "n_pares_de_individuos_com_fa": sup["alvos"][al]["n_pares"] if sup and al else None,
                                       "exploratoria": bool(comp.get("exploratoria", False)),
                                       "semente_bootstrap": cx.sementes_fold[fold] if fold is not None else None,
                                       "observacao": _obs(met, sup["sem_cruzamento"] if sup else None, marca, folds_sem)})
    return linhas, {}


def _tabela_assimetria(cx: Contexto, r5: Mapping, escopos: Sequence[str]) -> tuple[list[dict], dict]:
    p = cx.p
    agg = {pol: agregar(v, cx.n_folds) for pol, v in r5.items()}
    linhas = []
    for escopo in escopos:
        fold = None if escopo == ESCOPO_AGREGADO else int(escopo[4:])
        for pol in p["assimetria_b"]["politicas"]:
            if fold is None:
                g = agg[pol].groups
                niv = {"trocado": g["a"], "gravado": g["b"], "trocado_menos_gravado": g["diff"]}
            else:
                res = r5[pol][fold]
                niv = {"trocado": res.a, "gravado": res.b, "trocado_menos_gravado": res.diff}
            for grupo, ests in niv.items():
                for met in cx.metricas:
                    e = ests[met]
                    obs = (p["suporte_far_baixa"]["marca_fixa"]["texto"] if alvo_da_metrica(met) == 0.0001 else "")
                    linhas.append({"escopo": escopo, "fold": fold, "politica": pol, "grupo": grupo,
                                   "metrica": nome_da_metrica(met, "fnmr_fmr"), "estimativa": e.estimate,
                                   "ic_inf": e.ci_low, "ic_sup": e.ci_high, "observacao": obs})
    return linhas, {"agg": agg}


def _tabela_varias_capturas(cx: Contexto, V: Mapping, escopos: Sequence[str]) -> tuple[list[dict], dict]:
    p = cx.p
    vc = p["varias_capturas"]
    S = int(p["bootstrap"]["n_individuos_por_fold"])
    ms = [int(m) for m in vc["m_cadastro"]]
    vs = [int(v) for v in vc["v_verificacao"]]

    def nivel(escopo, chave, met) -> Estimate:
        if escopo == ESCOPO_AGREGADO:
            return agg[(chave, met)]
        return V[chave][int(escopo[4:])][met]

    agg: dict = {}
    for chave, por_fold in V.items():
        for met in METRICAS_ITEM6:
            agg[(chave, met)] = agregar({k: resultado_de_valores({"v": d[met]}, cx.sementes_fold[k], S)
                                         for k, d in por_fold.items()}, cx.n_folds).groups["value"]["v"]
    linhas = []
    for escopo in escopos:
        fold = None if escopo == ESCOPO_AGREGADO else int(escopo[4:])
        for ordem in ORDENS:
            for m in ms:
                for v in vs:
                    for prot in PROTECOES:
                        for tipo in LIMIARES:
                            chave = (ordem, m, v, prot, tipo)
                            d = V[chave][fold] if fold is not None else None
                            n_g = d["n_genuinas"] if d else sum(V[chave][f]["n_genuinas"] for f in cx.folds)
                            n_i = d["n_impostoras"] if d else sum(V[chave][f]["n_impostoras"] for f in cx.folds)
                            comuns = {"escopo": escopo, "fold": fold, "ordem": ordem, "m_cadastro": m, "v_verificacao": v,
                                      "protecao": prot, "limiar_tipo": tipo,
                                      "n_genuinas": n_g, "n_impostoras": n_i}
                            for met in METRICAS_ITEM6:
                                e = nivel(escopo, chave, met)
                                linhas.append({**comuns, "limiar_valor": d["limiar"] if d else None,
                                               "far_validacao": d["far_validacao"] if d else None, "grupo": "valor",
                                               "metrica": met, "estimativa": e.estimate, "ic_inf": e.ci_low,
                                               "ic_sup": e.ci_high})
                                if (m, v) != (ms[0], vs[0]):
                                    dd = diferenca(e, nivel(escopo, (ordem, ms[0], vs[0], prot, tipo), met), cx.nivel)
                                    linhas.append({**comuns, "limiar_valor": None, "far_validacao": None,
                                                   "grupo": "menos_m1_v1", "metrica": met, "estimativa": dd.estimate,
                                                   "ic_inf": dd.ci_low, "ic_sup": dd.ci_high})
                                if prot != PROTECOES[0]:
                                    dd = diferenca(e, nivel(escopo, (ordem, m, v, PROTECOES[0], tipo), met), cx.nivel)
                                    linhas.append({**comuns, "limiar_valor": None, "far_validacao": None,
                                                   "grupo": "protegido_menos_nao_protegido", "metrica": met,
                                                   "estimativa": dd.estimate, "ic_inf": dd.ci_low, "ic_sup": dd.ci_high})
    return linhas, {"agg": agg, "nivel": nivel}


# ============================================================================
# Saídas
# ============================================================================

COLUNAS = {
    "tentativas": ["conjunto", "base", "fold", "parte", "n_individuos", "n_classes", "n_imagens", "n_genuinos",
                   "n_genuinos_identicos_excluidos", "n_impostores", "n_impostores_disponiveis", "impostores_amostrados",
                   "n_impostores_identicos_excluidos", "n_pares_olhos_opostos_mesmo_individuo", "n_impostores_mesmo_lado",
                   "n_impostores_lados_opostos", "b_pontuado", "b_n_imagens_sem_template", "b_n_genuinos_sem_comparacao",
                   "b_n_impostores_sem_comparacao"],
    "tentativas_transacoes": ["fold", "analise", "ordem", "k_ou_m", "n_ou_v", "sistema", "n_transacoes_genuinas",
                              "n_transacoes_impostoras", "n_genuinas_retiradas_identicas", "n_olhos_sem_cadastro",
                              "n_genuinas_sem_escore", "n_impostoras_sem_escore"],
    "transacao_politicas": ["escopo", "fold", "rotulo_fold", "ordem", "k_cadastro", "n_verificacao", "sistema", "tipo",
                            "metrica", "estimativa", "ic_inf", "ic_sup", "nivel", "erro_padrao", "media_replicas", "n_boot",
                            "n_validas", "contagem", "denominador", "n_falsos_aceites", "n_pares_de_individuos_com_fa",
                            "semente_bootstrap", "observacao"],
    "referencia_fixa": ["escopo", "fold", "leitura", "grupo", "metrica", "estimativa", "ic_inf", "ic_sup", "n_genuinas",
                        "n_impostoras", "n_genuinas_sem_escore_B", "fte_B_contagem", "n_falsos_aceites",
                        "n_pares_de_individuos_com_fa", "semente_bootstrap", "observacao"],
    "impostores_por_lado": ["escopo", "fold", "comparacao", "leitura", "grupo", "sistema", "metrica", "estimativa",
                            "ic_inf", "ic_sup", "n_genuinos", "n_impostores", "n_falsos_aceites",
                            "n_pares_de_individuos_com_fa", "exploratoria", "semente_bootstrap", "observacao"],
    "assimetria_b": ["fold", "tipo_par", "n_pares_com_dois_templates", "n_pares_diferentes", "fracao_diferentes",
                     "media_diferenca", "mediana_abs", "quantil_99_abs", "max_abs"],
    "assimetria_b_metricas": ["escopo", "fold", "politica", "grupo", "metrica", "estimativa", "ic_inf", "ic_sup",
                              "observacao"],
    "varias_capturas": ["escopo", "fold", "ordem", "m_cadastro", "v_verificacao", "protecao", "limiar_tipo",
                        "limiar_valor", "far_validacao", "grupo", "metrica", "estimativa", "ic_inf", "ic_sup",
                        "n_genuinas", "n_impostoras"],
    "ciclo": ["descricao", "sucessos", "n", "taxa", "ic_inf", "ic_sup", "fonte"],
}
NOME_DO_ARQUIVO = {
    "tentativas": "tentativas.csv", "tentativas_transacoes": "tentativas_transacoes.csv",
    "transacao_politicas": "transacao_politicas.csv", "referencia_fixa": "referencia_fixa.csv",
    "impostores_por_lado": "impostores_por_lado.csv", "assimetria_b": "assimetria_b.csv",
    "assimetria_b_metricas": "assimetria_b_metricas.csv", "varias_capturas": "varias_capturas.csv",
    "ciclo": "ciclo_de_vida_referencia.csv",
}
EXPLORATORIAS = ("varias_capturas", "ciclo")


def _conferir_nomes(p: Mapping[str, Any]) -> None:
    """Os nomes das saídas na seção do bloco são os da especificação."""
    esperados = {p["transacao_politicas"]["saida"], p["referencia_fixa"]["saida"], p["impostores_por_lado"]["saida"],
                 *p["assimetria_b"]["saidas"], *p["varias_capturas"]["saidas"], *p["saidas_gerais"]["tentativas"]}
    if not esperados <= set(NOME_DO_ARQUIVO.values()):
        raise comum.ErroComplementar(f"nomes de saída da seção e1_uso fora da especificação: {sorted(esperados)}")


def gravar_artefatos(ex: comum.Execucao, cx: Contexto, trocados: Mapping[int, tuple]) -> dict[str, str]:
    """Artefatos: ``fold<k>/scores_openiris_trocado_thousand_test_fold<k>.npz`` (``score`` float32 e ``meta``)."""
    out = {}
    for k, (score, meta) in sorted(trocados.items()):
        nome = cx.p["assimetria_b"]["artefato"].format(fold=k)
        caminho = ex.caminho_artefato(nome)
        common.save_scores(caminho, score, meta)
        out[_rel(ex, caminho)] = comum.sha256_arquivo(caminho)
    return out


def escrever_saidas(ex: comum.Execucao, cx: Contexto, tabelas: Mapping[str, Any], artefatos: Mapping[str, str],
                    ctl: Controles) -> None:
    p = cx.p
    _conferir_nomes(p)
    texto = relatorio_md(ex, cx, tabelas, ctl)      # antes de qualquer arquivo: confere as palavras vetadas
    rot_exp = f"{ex.rotulo}; {p['rotulo_exploratorio']}"
    for chave, nome in NOME_DO_ARQUIVO.items():
        if chave == "tentativas_transacoes":
            linhas = [dict(r, rotulo=rot_exp if str(r["analise"]).startswith("varias_capturas") else ex.rotulo)
                      for r in tabelas[chave]]
        else:
            linhas = [dict(r, rotulo=rot_exp if chave in EXPLORATORIAS else ex.rotulo) for r in tabelas[chave]]
        ex.csv(nome, linhas, COLUNAS[chave] + ["rotulo"])
    fig1 = figura_transacao_politicas(ex, cx, tabelas, p["transacao_politicas"]["figura"])
    fig2 = figura_varias_capturas(ex, cx, tabelas, p["varias_capturas"]["figura"])
    resumo = {
        "parametros": dict(p), "folds": cx.folds, "n_intervalos": tabelas["n_intervalos"],
        "controles": ctl.ex.controles, "controles_nao_conferidos": ctl.nao_conferidos,
        "artefatos": artefatos, "figuras": [fig1.name, fig2.name],
        "estimativas": {chave: tabelas[chave] for chave in NOME_DO_ARQUIVO},
    }
    ex.json(p["saidas_gerais"]["resumo"], resumo)
    ex.relatorio("E1 e E2: protocolo de uso (C06)", texto, nome=p["saidas_gerais"]["relatorio"])
    tabelas["resumo"].update({"n_intervalos": tabelas["n_intervalos"], "artefatos": artefatos,
                              "controles_nao_conferidos": ctl.nao_conferidos, "folds": cx.folds})
    ex.finalizar({"n_intervalos": tabelas["n_intervalos"], "artefatos": artefatos,
                  "controles_nao_conferidos": ctl.nao_conferidos, "folds": cx.folds})


# ============================================================================
# Figuras
# ============================================================================

def _serie_com_ic(ax, x: np.ndarray, y: np.ndarray, lo: np.ndarray, hi: np.ndarray, estilo: Mapping[str, Any],
                  rotulo: str) -> None:
    """Estimativa pontual ligada por linha e IC percentil como segmento vertical de lo a hi (o IC percentil não
    precisa conter a estimativa pontual)."""
    ax.plot(x, y, color=estilo["color"], linestyle=estilo["linestyle"], marker=estilo["marker"], markersize=4,
            linewidth=1.2, label=rotulo)
    ok = np.isfinite(lo) & np.isfinite(hi)
    ax.vlines(x[ok], lo[ok], hi[ok], color=estilo["color"], linewidth=1.0)
    ax.plot(np.r_[x[ok], x[ok]], np.r_[lo[ok], hi[ok]], linestyle="none", marker="_", markersize=6,
            color=estilo["color"])


def figura_transacao_politicas(ex: comum.Execucao, cx: Contexto, tabelas: Mapping[str, Any], nome: str) -> Path:
    """Saída ``fig_transacao_politicas.png``: FRR generalizada em FAR de 0,1% contra n, IC do agregado, dois painéis."""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from irisauth.metrics import plots

    met = bootstrap.fnmr_at_fmr_name(float(cx.p["transacao_politicas"]["alvo_far_da_figura"]))
    niveis = tabelas["aux"]["2"]["niveis"]
    ns = [int(n) for n in cx.p["transacao_politicas"]["n_verificacao"]]
    with matplotlib.rc_context(plots._RC):
        fig = Figure(figsize=(8.6, 4.4), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2, sharey=True)
        for ax, ordem in zip(axes, ORDENS):
            series = (("A (k = 1 e k = 2 coincidem)", "A", 1), ("B, k = 1", "B", 1), ("B, k = 2", "B", 2))
            for (rot, X, kk), estilo, desloc in zip(series, plots.SERIES_STYLES, (-0.06, 0.0, 0.06)):
                ests = [niveis(ESCOPO_AGREGADO, ordem, kk, n)[X][met] for n in ns]
                y = np.array([100 * e.estimate for e in ests])
                lo = np.array([100 * e.ci_low for e in ests])
                hi = np.array([100 * e.ci_high for e in ests])
                _serie_com_ic(ax, np.array(ns, dtype=float) + desloc, y, lo, hi, estilo, rot)
            ax.set_xticks(ns)
            ax.set_xlabel("n (tentativas por transação)")
            ax.set_title(f"Ordem {ROTULO_ORDEM[ordem]}", fontsize=9)
            ax.grid(True, alpha=0.4)
        axes[0].set_ylabel("FRR generalizada em FAR de 0,1% (%)")
        fig.suptitle(textwrap.fill(ex.legenda("E1: FRR generalizada em FAR de 0,1% por política de tentativas (agregado, "
                                              "IC 95%); " + FRASE_SESSAO), 120), fontsize=8)
        plots._legend_below(fig, axes[0], ncols=3)
    return ex.figura(fig, nome)


def figura_varias_capturas(ex: comum.Execucao, cx: Contexto, tabelas: Mapping[str, Any], nome: str) -> Path:
    """Saída ``fig_varias_capturas.png``: taxa de aceitação genuína contra v, uma série por m, quatro painéis."""
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from irisauth.metrics import plots

    vc = cx.p["varias_capturas"]
    nivel = tabelas["aux"]["6"]["nivel"]
    ms = [int(m) for m in vc["m_cadastro"]]
    vs = [int(v) for v in vc["v_verificacao"]]
    ciclo = {r["descricao"]: r["taxa"] for r in tabelas["ciclo"]}
    with matplotlib.rc_context(plots._RC):
        fig = Figure(figsize=(8.6, 7.4), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2, sharex=True)
        for i, prot in enumerate(PROTECOES):
            for j, tipo in enumerate(LIMIARES):
                ax = axes[i][j]
                for m, estilo, desloc in zip(ms, plots.SERIES_STYLES, (-0.06, 0.0, 0.06)):
                    ests = [nivel(ESCOPO_AGREGADO, ("indice", m, v, prot, tipo), "taxa_aceitacao_genuina") for v in vs]
                    y = np.array([100 * e.estimate for e in ests])
                    lo = np.array([100 * e.ci_low for e in ests])
                    hi = np.array([100 * e.ci_high for e in ests])
                    _serie_com_ic(ax, np.array(vs, dtype=float) + desloc, y, lo, hi, estilo,
                                  f"m = {m} capturas no cadastro")
                if prot == "biohash_comprometido" and tipo == "a_priori_gravado":
                    for desc, estilo in zip(ciclo, ({"color": "#6b6b6b"}, {"color": "#111111"})):
                        ax.axhline(100 * ciclo[desc], linestyle="--", linewidth=1.0, color=estilo["color"],
                                   label=f"{common.fmt_num(100 * ciclo[desc], 1)}%: {desc} ({ROTULO_CICLO})")
                ax.set_xticks(vs)
                ax.set_title(f"{ROTULO_PROTECAO[prot]}; {ROTULO_LIMIAR[tipo]}", fontsize=8)
                ax.grid(True, alpha=0.4)
                if i == 1:
                    ax.set_xlabel("v (capturas na verificação; maior escore)")
                if j == 0:
                    ax.set_ylabel("Taxa de aceitação genuína (%)")
        fig.suptitle(textwrap.fill(ex.legenda(f"E2: várias capturas no ponto de operação do MVP, ordem por índice "
                                              f"(agregado, IC 95%); {cx.p['rotulo_exploratorio']}; {FRASE_SESSAO}"), 120),
                     fontsize=8)
        h1, l1 = axes[0][0].get_legend_handles_labels()
        h2, l2 = axes[1][0].get_legend_handles_labels()
        vistos = dict(zip(l1, h1))
        vistos.update(zip(l2, h2))
        fig.legend(list(vistos.values()), list(vistos.keys()), loc="outside lower center", ncols=1, frameon=False)
    return ex.figura(fig, nome)


# ============================================================================
# Relatório (leitura prevista)
# ============================================================================

def frase_n(X: str, a: Estimate, b: Estimate) -> str:
    """Leitura prevista, item 2: "com n tentativas, a FRR generalizada em FAR de 0,1% de X passou de a (n = 1) para b (n = 3)"."""
    return (f"com n tentativas, a FRR generalizada em FAR de 0,1% de {X} passou de {fmt_pct(a.estimate)}% (n = 1) "
            f"para {fmt_pct(b.estimate)}% (n = 3)")


def frase_lado(metrica_txt: str, x: Estimate, y: Estimate, fmt=fmt_pct) -> str:
    """Leitura prevista, item 4: "com impostores só do mesmo lado, [métrica] foi x, contra y com todos os impostores"."""
    return (f"com impostores só do mesmo lado, {metrica_txt} foi {fmt(x.estimate)}% {fmt_ic(x.ci_low, x.ci_high)}, "
            f"contra {fmt(y.estimate)}% {fmt_ic(y.ci_low, y.ci_high)} com todos os impostores")


def frase_assimetria(n_dif: int, n_total: int, max_abs: float) -> str:
    """Leitura prevista, item 5."""
    if n_dif == 0:
        return "o casador deu o mesmo escore nas duas ordens nestes pares"
    return (f"a troca muda o escore em {fmt_pct(n_dif / n_total)}% dos pares, em até "
            f"{common.fmt_num(max_abs, 6)}")


def _grandeza(met: str, transacao: bool) -> str:
    al = alvo_da_metrica(met)
    if al is None:
        return "o EER"
    return f"a FRR generalizada em FAR de {fmt_alvo(al)}" if transacao else f"a FNMR em FMR de {fmt_alvo(al)}"


def _txt_est(e: Estimate) -> str:
    return f"{fmt_pct(e.estimate)}% {fmt_ic(e.ci_low, e.ci_high)}"


def relatorio_md(ex: comum.Execucao, cx: Contexto, T: Mapping[str, Any], ctl: Controles) -> str:
    p = cx.p
    nf = len(cx.folds)
    n_ind = int(p["bootstrap"]["n_individuos_por_fold"])
    agg_rot = rotulo_escopo(ESCOPO_AGREGADO, nf)
    partes: list[str] = []
    frase_mult = frase_multiplicidade(p["multiplicidade"]["frase_fixa"], T["n_intervalos"])
    partes += [
        f"Folds processados: {', '.join(comum.rotulo_fold(k) for k in cx.folds)}. Os relatórios numeram os folds de "
        "1 a 5; o código e os arquivos usam os índices 0 a 4.", "",
        f"**Multiplicidade.** {frase_mult}.", "",
        f"**Orientação de B.** {FRASE_ORIENTACAO_B[0].upper()}{FRASE_ORIENTACAO_B[1:]}. As transações não são "
        "recalculadas na outra orientação; o item 5 mede a troca de sonda e galeria nos pares.", "",
        "**Ressalvas fixas.**", "",
        f"- {FRASE_SESSAO[0].upper()}{FRASE_SESSAO[1:]}.",
        "- A não tem controle de qualidade.",
        f"- {FRASE_K2[0].upper()}{FRASE_K2[1:]}.",
        "- Os IC são condicionais aos cinco modelos treinados e não incluem a variação entre treinos.",
        "- A análise é post hoc: as definições foram fixadas depois dos resultados do E1 e do E2, e parte dos valores "
        "já tinha sido vista em prévias (lista na seção final).",
        "- As decisões confirmatórias do E1 e do E2 usam todos os impostores e o protocolo registrado, e não mudam.", "",
    ]
    if ctl.nao_conferidos:
        partes += [f"> Controles não conferidos nesta execução: {'; '.join(ctl.nao_conferidos)}.", ""]
    partes += _secao_glossario()
    partes += _secao_item1(ex, T)
    partes += _secao_item2(ex, cx, T, n_ind, agg_rot)
    partes += _secao_item3(ex, cx, T, n_ind, agg_rot)
    partes += _secao_item4(ex, cx, T, n_ind, agg_rot)
    partes += _secao_item5(ex, cx, T, n_ind, agg_rot)
    partes += _secao_item6(ex, cx, T, n_ind, agg_rot)
    partes += _secao_visto()
    texto = "\n".join(partes)
    vetadas = palavras_vetadas_no_texto(texto)
    if vetadas:
        raise comum.ErroComplementar(f"o relatório contém palavras vetadas pela leitura prevista: {vetadas}")
    return texto


def _secao_glossario() -> list[str]:
    return [
        "## Glossário", "",
        "- **Tentativa**: a apresentação de um quadro gravado ao sistema.",
        "- **Transação**: a sequência de até n tentativas de um usuário que termina numa decisão; o escore de transação "
        "é o maior escore finito entre as tentativas (aceitar com ele equivale a aceitar quando alguma tentativa passa "
        "do limiar).",
        "- **Política de cadastro k**: a referência é o quadro da menor posição entre as k primeiras que tem template; "
        "sem nenhuma, o olho não é cadastrado.",
        "- **Política de verificação n**: cada transação usa n posições consecutivas da sequência da classe apresentada.",
        "- **FTE** (taxa de falha de cadastro): olhos não cadastrados dividido pelo número de olhos.",
        "- **FTA por tentativa**: imagens sem template dividido pelo número de imagens (a falha de extração por imagem).",
        "- **FTA por transação**: fração das transações genuínas em que nenhuma das n imagens apresentadas tem template.",
        "- **FMR e FNMR**: taxas de falsa correspondência e de falsa não correspondência, por comparação.",
        "- **FAR e FRR generalizadas**: taxas de falsa aceitação e de falsa rejeição por transação, com a política "
        "`reject` (transação genuína sem escore conta como rejeição; impostora sem escore nunca é aceita e fica no "
        "denominador).",
        "- **Limiar a priori**: limiar gravado na validação e aplicado ao teste sem ajuste (só no item 6).",
        "- **Limiar recalibrado no teste** (sufixo `_lim_teste`): o ponto da curva no próprio conjunto avaliado, o "
        "menor escore observado com taxa de falsa aceitação menor ou igual ao alvo.", "",
    ]


def _secao_item1(ex: comum.Execucao, T: Mapping[str, Any]) -> list[str]:
    linhas = []
    for r in T["tentativas"]:
        linhas.append([r["conjunto"], common.fmt_int(r["n_individuos"]), common.fmt_int(r["n_classes"]),
                       common.fmt_int(r["n_imagens"]), common.fmt_int(r["n_genuinos"]),
                       common.fmt_int(r["n_genuinos_identicos_excluidos"]), common.fmt_int(r["n_impostores"]),
                       "sim" if r["impostores_amostrados"] else "não",
                       common.fmt_int(r["n_pares_olhos_opostos_mesmo_individuo"]),
                       common.fmt_int(r["n_impostores_mesmo_lado"]), common.fmt_int(r["n_impostores_lados_opostos"]),
                       r["b_n_imagens_sem_template"] if not r["b_pontuado"] else common.fmt_int(r["b_n_imagens_sem_template"]),
                       r["b_n_genuinos_sem_comparacao"] if not r["b_pontuado"] else common.fmt_int(r["b_n_genuinos_sem_comparacao"]),
                       r["b_n_impostores_sem_comparacao"] if not r["b_pontuado"] else common.fmt_int(r["b_n_impostores_sem_comparacao"])])
    cab = ["Conjunto", "Indivíduos", "Olhos", "Imagens", "Genuínos", "Idênticos excluídos", "Impostores", "Amostra",
           "Pares L x R fora", "Imp. mesmo lado", "Imp. lados opostos", "B: imagens sem template",
           "B: genuínos sem comparação", "B: impostores sem comparação"]
    tt = T["tentativas_transacoes"]
    lt = []
    for r in tt:
        if r["analise"] == "grade" and r["sistema"] == "B" and r["n_ou_v"] == 1:
            lt.append([comum.rotulo_fold(r["fold"]), ROTULO_ORDEM[r["ordem"]], f"k = {r['k_ou_m']}",
                       common.fmt_int(r["n_transacoes_genuinas"]), common.fmt_int(r["n_genuinas_retiradas_identicas"]),
                       common.fmt_int(r["n_transacoes_impostoras"]), common.fmt_int(r["n_olhos_sem_cadastro"])])
    return [
        "## 1. Tabela de tentativas", "",
        f"{FRASE_A_NULA}.", "",
        ex.tabela_md(cab, linhas, "Tabela de tentativas: contagens dos conjuntos de pares (meta, image_ids e "
                     "falhas_extracao.csv); nos conjuntos de validação, B não foi pontuado"),
        ex.tabela_md(["Fold", "Ordem", "Cadastro", "Genuínas", "Genuínas retiradas (idênticos)", "Impostoras",
                      "Olhos de B sem cadastro"], lt,
                     "Transações da grade (item 2), por fold; contagens completas em tentativas_transacoes.csv"),
    ]


def _secao_item2(ex, cx: Contexto, T, n_ind: int, agg_rot: str) -> list[str]:
    p = cx.p
    tp = p["transacao_politicas"]
    aux = T["aux"]["2"]
    niveis, fta_r, fte = aux["niveis"], aux["fta_r"], aux["fte"]
    ks = [int(k) for k in tp["k_cadastro"]]
    ns = [int(n) for n in tp["n_verificacao"]]
    met01 = bootstrap.fnmr_at_fmr_name(0.001)
    out = ["## 2. Grade de políticas de tentativa", "",
           f"Cada célula combina k (cadastro), n (verificação) e a ordem dos quadros, para A e para B. A célula com "
           f"k = 1, n = 1 e ordem por índice é chamada \"captura única com referência no início da sequência\": é a "
           f"mais próxima da suposição confirmatória, mas não é a mesma população. {FRASE_K2[0].upper()}{FRASE_K2[1:]}: "
           f"com k = 2, quando o quadro da posição 0 não tem template em B, a referência de B fica na posição 1.", ""]
    for ordem in ORDENS:
        linhas = []
        for kk in ks:
            for n in ns:
                niv = niveis(ESCOPO_AGREGADO, ordem, kk, n)
                for X in SISTEMAS_GRADE:
                    c, d = fte(ESCOPO_AGREGADO, X, ordem, kk)
                    e_fta = fta_r(ESCOPO_AGREGADO, X, ordem, n)
                    linha = [f"k = {kk}", f"n = {n}", X, f"{common.fmt_int(c)} de {common.fmt_int(d)} olhos",
                             _txt_est(e_fta), _txt_est(niv[X]["eer"])]
                    for al in cx.alvos:
                        linha.append(_txt_est(niv[X][bootstrap.fnmr_at_fmr_name(al)]))
                    linhas.append(linha)
        out.append(ex.tabela_md(["Cadastro", "Verificação", "Sistema", "FTE", "FTA por transação (%)", "EER (%)",
                                 *[f"FRR em FAR de {fmt_alvo(a)} (%)" for a in cx.alvos]], linhas,
                                f"Grade, ordem {ROTULO_ORDEM[ordem]}, {agg_rot}; FRR generalizada com limiar recalibrado "
                                f"no teste; em FAR de 0,01%, {p['suporte_far_baixa']['marca_fixa']['texto']}; {FRASE_SESSAO}"))
    # FTA por tentativa.
    agg_t = aux["agg_fta_t"]
    out += [f"FTA por tentativa ({agg_rot}): A {_txt_est(agg_t['A'])}, B {_txt_est(agg_t['B'])}; não depende de k, "
            "n nem da ordem.", ""]
    # Frases por sistema, k e ordem.
    out += ["**Variação com n e com a ordem (FRR generalizada em FAR de 0,1%, agregado).**", ""]
    for X in SISTEMAS_GRADE:
        for kk in ks:
            for ordem in ORDENS:
                n1 = niveis(ESCOPO_AGREGADO, ordem, kk, ns[0])[X][met01]
                n3 = niveis(ESCOPO_AGREGADO, ordem, kk, ns[-1])[X][met01]
                nome_x = f"{X} (k = {kk}, ordem {ROTULO_ORDEM[ordem]})"
                frases = [frase_n(nome_x, n1, n3)]
                for n in ns[1:]:
                    nn = niveis(ESCOPO_AGREGADO, ordem, kk, n)[X][met01]
                    frases.append(frase_regra_geral(f"a variação (n = {n}) − (n = 1)", diferenca(nn, n1, cx.nivel),
                                                    "a FRR generalizada em FAR de 0,1%", f"{X} com n = {n}",
                                                    f"{X} com n = 1", n_ind))
                out.append(f"- {'; '.join(frases)}.")
            for n in ns:
                es = niveis(ESCOPO_AGREGADO, "sorteio", kk, n)[X][met01]
                ei = niveis(ESCOPO_AGREGADO, "indice", kk, n)[X][met01]
                out.append(f"- {X}, k = {kk}, n = {n}: " + frase_regra_geral(
                    "a variação sorteio − índice", diferenca(es, ei, cx.nivel), "a FRR generalizada em FAR de 0,1%",
                    f"{X} na ordem por sorteio", f"{X} na ordem por índice", n_ind) + ".")
    out.append("")
    # A − B célula a célula.
    linhas = []
    for ordem in ORDENS:
        for kk in ks:
            for n in ns:
                niv = niveis(ESCOPO_AGREGADO, ordem, kk, n)
                for met in cx.metricas:
                    d = niv["A_menos_B"][met]
                    linhas.append([ROTULO_ORDEM[ordem], f"k = {kk}", f"n = {n}", _grandeza(met, True),
                                   f"{fmt_pp(d.estimate)} {fmt_ic(d.ci_low, d.ci_high, fmt_pp)}",
                                   frase_regra_geral("A − B", d, _grandeza(met, True), "A", "B", n_ind)])
    out.append(ex.tabela_md(["Ordem", "Cadastro", "Verificação", "Grandeza", "A − B (p.p.)", "Leitura (regra geral)"],
                            linhas, f"Grade: A − B célula a célula ({agg_rot}, bootstrap pareado da célula); {FRASE_SESSAO}"))
    return out


def _secao_item3(ex, cx: Contexto, T, n_ind: int, agg_rot: str) -> list[str]:
    p = cx.p
    agg = T["aux"]["3"]["agg"]
    rf = T["referencia_fixa"]
    out = ["## 3. Referência fixa (quadro 00, uma tentativa)", "",
           "Outra população de comparações, não uma correção do confirmatório: a referência é o quadro 00 da classe e "
           "cada transação é um par gravado. Estes valores já foram vistos em prévia (`verif_bio/v6.py`), sem IC; "
           "agora saem com IC e com o código do projeto. O número que vale é o deste bloco.", ""]
    linhas = []
    for leitura in p["referencia_fixa"]["leituras"]:
        g = agg[leitura].groups
        for met in cx.metricas:
            d = g["diff"][met]
            linhas.append([leitura, _grandeza(met, False), _txt_est(g["a"][met]), _txt_est(g["b"][met]),
                           f"{fmt_pp(d.estimate)} {fmt_ic(d.ci_low, d.ci_high, fmt_pp)}",
                           frase_regra_geral("A − B", d, _grandeza(met, False), "A", "B", n_ind)])
    out.append(ex.tabela_md(["Leitura", "Grandeza", "A (%)", "B (%)", "A − B (p.p.)", "Leitura (regra geral)"], linhas,
                            f"Referência fixa, {agg_rot}; limiar recalibrado no teste; em FMR de 0,01%, "
                            f"{p['suporte_far_baixa']['marca_fixa']['texto']}"))
    ag = [r for r in rf if r["escopo"] == ESCOPO_AGREGADO and r["leitura"] == "reject" and r["grupo"] == "A"
          and r["metrica"] == "eer"]
    if ag:
        r = ag[0]
        frac = r["n_genuinas_sem_escore_B"] / r["n_genuinas"] if r["n_genuinas"] else float("nan")
        out += [f"Transações genuínas sem comparação em B: {common.fmt_int(r['n_genuinas_sem_escore_B'])} de "
                f"{common.fmt_int(r['n_genuinas'])} ({fmt_pct(frac)}%); olhos de B sem cadastro (quadro 00 sem template): "
                f"{common.fmt_int(r['fte_B_contagem'])}.", ""]
    # Prévia.
    dif = []
    g = agg["reject"].groups
    mapa = {"A": g["a"], "B": g["b"], "A_menos_B": g["diff"]}
    for (leitura, grupo, met), previa in PREVIA_V6.items():
        valor = 100 * mapa[grupo][met].estimate
        if abs(valor - previa) > 0.01:
            unidade = " p.p." if grupo == "A_menos_B" else "%"
            dif.append(f"{grupo.replace('_menos_', ' − ')}, {_grandeza(met, False)[2:]}: {common.fmt_num(valor, 2)}{unidade} "
                       f"neste bloco contra {common.fmt_num(previa, 2)}{unidade} na prévia")
    if ag:
        frac = 100 * ag[0]["n_genuinas_sem_escore_B"] / ag[0]["n_genuinas"]
        if abs(frac - PREVIA_V6_GENUINAS_SEM_B) > 0.01:
            dif.append(f"genuínas sem comparação em B: {common.fmt_num(frac, 2)}% neste bloco contra "
                       f"{common.fmt_num(PREVIA_V6_GENUINAS_SEM_B, 2)}% na prévia")
    por_fold = [100 * r["estimativa"] for r in rf if r["escopo"] != ESCOPO_AGREGADO and r["leitura"] == "reject"
                and r["grupo"] == "A_menos_B" and r["metrica"] == "eer"]
    if por_fold and len(cx.folds) == len(p["folds"]):
        for valor, previa, rot in ((min(por_fold), PREVIA_V6_DIFF_EER_FOLDS[0], "menor"),
                                   (max(por_fold), PREVIA_V6_DIFF_EER_FOLDS[1], "maior")):
            if abs(valor - previa) > 0.01:
                dif.append(f"A − B no EER por fold ({rot}): {common.fmt_num(valor, 2)} p.p. neste bloco contra "
                           f"{common.fmt_num(previa, 2)} p.p. na prévia")
    if dif:
        out += ["Valores pontuais que diferem da prévia em mais de 0,01 p.p. (a prévia saiu com duas casas; a causa não "
                "foi identificada no código da prévia):", ""] + [f"- {d}." for d in dif] + [""]
    else:
        out += ["Nenhum valor pontual difere da prévia em mais de 0,01 p.p.", ""]
    return out


def _secao_item4(ex, cx: Contexto, T, n_ind: int, agg_rot: str) -> list[str]:
    p = cx.p
    tab = T["impostores_por_lado"]
    out = ["## 4. Impostores do mesmo lado", "",
           "Sobre os pares gravados, sem transações. Na leitura \"todos\" entram todos os pares do protocolo; na leitura "
           "\"mesmo lado\", todos os genuínos e só os impostores cujas duas imagens têm o mesmo lado. O verificador da "
           "lente de biometria levantou a hipótese de que \"o embedding de A codifica o lado\"; este item não testa essa "
           "causa. As decisões confirmatórias do E1 e do E2 usam todos os impostores e não mudam.", ""]

    def achar(comp, leitura, grupo, met, escopo=ESCOPO_AGREGADO):
        nome = nome_da_metrica(met, "fnmr_fmr")
        return next(r for r in tab if r["comparacao"] == comp and r["leitura"] == leitura and r["grupo"] == grupo
                    and r["metrica"] == nome and r["escopo"] == escopo)

    def est(r) -> Estimate:
        return Estimate(name="", estimate=r["estimativa"], ci_low=r["ic_inf"], ci_high=r["ic_sup"], ci_level=cx.nivel,
                        std_error=float("nan"), boot_mean=float("nan"), n_boot=0, n_valid=0, samples=np.zeros(0))

    for comp in p["impostores_por_lado"]["comparacoes"]:
        nome = comp["nome"]
        na, nb = NOME_SISTEMA.get(comp["a"], comp["a"]), NOME_SISTEMA.get(comp["b"], comp["b"])
        rot = {"a": na, "b": nb, "diff": f"{na} − {nb}"}
        cab = f"**{nome}** ({rot['diff']}" + (", exploratória)" if comp.get("exploratoria") else ")")
        out += [cab, ""]
        for grupo in ("a", "b", "diff"):
            for met in cx.metricas:
                ml = achar(nome, "mesmo_lado", grupo, met)
                td = achar(nome, "todos", grupo, met)
                va = achar(nome, "mesmo_lado_menos_todos", grupo, met)
                grand = _grandeza(met, False)
                txt = f"{grand} de {rot[grupo]}" if grupo != "diff" else f"a diferença {rot[grupo]} em {grand[2:]}"
                if grupo == "diff":
                    corpo = (f"com impostores só do mesmo lado, {txt} foi {fmt_pp(ml['estimativa'])} p.p. "
                             f"{fmt_ic(ml['ic_inf'], ml['ic_sup'], fmt_pp)}, contra {fmt_pp(td['estimativa'])} p.p. "
                             f"{fmt_ic(td['ic_inf'], td['ic_sup'], fmt_pp)} com todos os impostores")
                else:
                    corpo = frase_lado(txt, est(ml), est(td))
                if grupo == "diff":
                    regra = frase_regra_geral("a variação mesmo lado − todos", est(va), f"a diferença {rot[grupo]} em {grand[2:]}",
                                              "impostores só do mesmo lado", "todos os impostores", n_ind)
                else:
                    regra = frase_regra_geral("a variação mesmo lado − todos", est(va), grand,
                                              f"{rot[grupo]} com impostores só do mesmo lado",
                                              f"{rot[grupo]} com todos os impostores", n_ind)
                out.append(f"- {corpo}; {regra}.")
        out.append("")
        if nome == "biohash_comprometido_x_nao_protegido":
            linhas = []
            for escopo in [escopo_fold(k) for k in cx.folds] + [ESCOPO_AGREGADO]:
                ml = achar(nome, "mesmo_lado", "diff", "eer", escopo)
                td = achar(nome, "todos", "diff", "eer", escopo)
                linhas.append([rotulo_escopo(escopo, len(cx.folds)),
                               f"{fmt_pp(td['estimativa'])} {fmt_ic(td['ic_inf'], td['ic_sup'], fmt_pp)}",
                               f"{fmt_pp(ml['estimativa'])} {fmt_ic(ml['ic_inf'], ml['ic_sup'], fmt_pp)}"])
            out.append(ex.tabela_md(["Escopo", "Diferença de EER do E2, todos os impostores (reproduz a confirmatória, p.p.)",
                                     "Diferença de EER do E2, impostores do mesmo lado (p.p.)"], linhas,
                                    "E2: diferença de EER (protegido − não protegido), BioHash de 128 bits com token "
                                    "comprometido, por fold e no agregado"))
    return out


def _secao_item5(ex, cx: Contexto, T, n_ind: int, agg_rot: str) -> list[str]:
    p = cx.p
    d = T["assimetria_b"]
    n_dif = sum(r["n_pares_diferentes"] for r in d)
    n_tot = sum(r["n_pares_com_dois_templates"] for r in d)
    mx = max((r["max_abs"] for r in d if _finito(r["max_abs"])), default=0.0)
    agg = T["aux"]["5"]["agg"]
    out = ["## 5. Assimetria do casador de B", "",
           f"{FRASE_ORIENTACAO_B[0].upper()}{FRASE_ORIENTACAO_B[1:]}.", "",
           f"Nos pares em que as duas imagens têm template, {frase_assimetria(n_dif, n_tot, mx)}.", ""]
    linhas = [[comum.rotulo_fold(r["fold"]), r["tipo_par"], common.fmt_int(r["n_pares_com_dois_templates"]),
               common.fmt_int(r["n_pares_diferentes"]), fmt_pct(r["fracao_diferentes"]),
               common.fmt_num(r["media_diferenca"], 6), common.fmt_num(r["mediana_abs"], 6),
               common.fmt_num(r["quantil_99_abs"], 6), common.fmt_num(r["max_abs"], 6)] for r in d]
    out.append(ex.tabela_md(["Fold", "Pares", "Com dois templates", "Escore diferente", "Fração (%)",
                             "Média (trocado − gravado)", "Mediana |dif.|", "Quantil 99% |dif.|", "Máximo |dif.|"],
                            linhas, "Troca de sonda e galeria no casador de B (descrição exata, sem IC)"))
    if n_dif:
        for pol in p["assimetria_b"]["politicas"]:
            for met in cx.metricas:
                e = agg[pol].groups["diff"][met]
                out.append(f"- {pol}, {_grandeza(met, False)}: " + frase_regra_geral(
                    "trocado − gravado", e, _grandeza(met, False), "B na orientação trocada", "B na orientação gravada",
                    n_ind) + ".")
        out.append("")
    linhas = []
    for pol in p["assimetria_b"]["politicas"]:
        g = agg[pol].groups
        for met in cx.metricas:
            linhas.append([pol, _grandeza(met, False), _txt_est(g["a"][met]), _txt_est(g["b"][met]),
                           f"{fmt_pp(g['diff'][met].estimate)} {fmt_ic(g['diff'][met].ci_low, g['diff'][met].ci_high, fmt_pp)}"])
    out.append(ex.tabela_md(["Política", "Grandeza", "B trocado (%)", "B gravado (%)", "Trocado − gravado (p.p.)"],
                            linhas, f"Métricas de B nas duas orientações ({agg_rot}; limiar recalibrado no teste)"))
    return out


def _secao_item6(ex, cx: Contexto, T, n_ind: int, agg_rot: str) -> list[str]:
    p = cx.p
    vc = p["varias_capturas"]
    nivel = T["aux"]["6"]["nivel"]
    ms = [int(m) for m in vc["m_cadastro"]]
    vs = [int(v) for v in vc["v_verificacao"]]
    ciclo = T["ciclo"]
    out = [f"## 6. Várias capturas no ponto de operação do MVP ({p['rotulo_exploratorio']})", "",
           "Só A sem proteção e o BioHash de 128 bits com token comprometido. O cadastro usa m capturas (média dos "
           "embeddings normalizada); a verificação aceita quando o maior escore entre v capturas passa do limiar. As "
           "transações impostoras cobrem as duas direções de cada par de classes, cada uma com o token da classe "
           "reivindicada (o E2 avalia uma direção só). Nenhum limiar é ajustado no teste; a incerteza do limiar de "
           f"validação não é propagada. {FRASE_SESSAO[0].upper()}{FRASE_SESSAO[1:]}.", "",
           "Referência do ciclo de vida, sem recálculo e sem diferença calculada contra ela (" + ROTULO_CICLO + "): "
           + "; ".join(f"{r['descricao']}: {common.fmt_int(r['sucessos'])} de {common.fmt_int(r['n'])} "
                       f"({fmt_pct(r['taxa'])}%)" for r in ciclo) + ".", ""]
    for ordem in ORDENS:
        for prot in PROTECOES:
            linhas = []
            for tipo in LIMIARES:
                for m in ms:
                    for v in vs:
                        chave = (ordem, m, v, prot, tipo)
                        ac = nivel(ESCOPO_AGREGADO, chave, "taxa_aceitacao_genuina")
                        far = nivel(ESCOPO_AGREGADO, chave, "far_realizada")
                        if tipo == "a_priori_gravado":
                            txt = (f"taxa de aceitação de {fmt_pct(ac.estimate)}%, com FAR realizada de "
                                   f"{fmt_pct(far.estimate, 4)}%")
                        else:
                            txt = (f"taxa de aceitação de {fmt_pct(ac.estimate)}%; a FAR realizada no teste foi de "
                                   f"{fmt_pct(far.estimate, 4)}%, contra o alvo de {fmt_alvo(float(vc['far_alvo']))}")
                        if (m, v) != (ms[0], vs[0]):
                            d = diferenca(ac, nivel(ESCOPO_AGREGADO, (ordem, ms[0], vs[0], prot, tipo),
                                                    "taxa_aceitacao_genuina"), cx.nivel)
                            txt += "; " + frase_regra_geral(f"a diferença ({m}, {v}) − (1, 1)", d,
                                                            "a taxa de aceitação genuína", f"m = {m}, v = {v}",
                                                            "m = 1, v = 1", n_ind)
                        if prot != PROTECOES[0]:
                            d = diferenca(ac, nivel(ESCOPO_AGREGADO, (ordem, m, v, PROTECOES[0], tipo),
                                                    "taxa_aceitacao_genuina"), cx.nivel)
                            txt += "; " + frase_regra_geral("protegido − não protegido", d,
                                                            "a taxa de aceitação genuína", "o protegido",
                                                            "o não protegido", n_ind)
                        linhas.append([ROTULO_LIMIAR[tipo], f"m = {m}", f"v = {v}",
                                       f"{fmt_pct(ac.estimate)} {fmt_ic(ac.ci_low, ac.ci_high)}",
                                       f"{fmt_pct(far.estimate, 4)} {fmt_ic(far.ci_low, far.ci_high, lambda x: fmt_pct(x, 4))}",
                                       txt])
            out.append(ex.tabela_md(["Limiar", "Cadastro", "Verificação", "Taxa de aceitação genuína (%)",
                                     "FAR realizada (%)", "Leitura"], linhas,
                                    f"Várias capturas, {ROTULO_PROTECAO[prot]}, ordem {ROTULO_ORDEM[ordem]}, {agg_rot}; "
                                    f"{p['rotulo_exploratorio']}; {FRASE_SESSAO}"))
    return out


def _secao_visto() -> list[str]:
    return [
        "## O que já tinha sido visto antes deste bloco", "",
        "- Falhas de B por quadro e janelas sem template (`previas/verif_bio/fail.py`): FTE de B na ordem por índice "
        "de 2 de 2.000 olhos com k = 1 e nenhum com k = 2; falhas por quadro de 2 a 364 em 2.000.",
        "- Referência no quadro 00 com uma sonda, sem IC (`previas/verif_bio/v6.py`): é o item 3.",
        "- Erro de A por posição do quadro (`previas/avulsas/frame_probe.py`, `previas/verif_bio/v2.py`, "
        "`previas/avulsas/cod_check2.py`): vistas parciais da célula k = 1, n = 1 do item 2 e do item 3.",
        "- Impostores do mesmo lado, sem IC (`previas/verif_bio/v4.py`, `v5.py`, `previas/avulsas/side3_probe.py`, "
        "`side_probe.py`, `side2_probe.py`): A, B, ResNet50 e E2.",
        "- FNMR em FMR baixa com todos os impostores (`previas/verif_bio/v1.json`, `previas/orquestrador/conf1_fmr_baixa.py`).",
        "- Suporte dos falsos aceites em FMR de 0,1% (`previas/verif_bio/v2.py`).",
        "- Nova captura por substituição dos conferentes de 17/11 (`docs/registros/conferencias/e1_20261117/"
        "thousand_policies.py`): a grade do item 2 a substitui com regra escrita antes do cálculo.",
        "- Limiar de FMR de 0,1% da validação de A aplicado ao teste (`previas/avulsas/err_probe.py`): próximo da "
        "célula m = 1, v = 1 sem proteção do item 6, mas não é a mesma população.",
        "- Números publicados do MVP: 81,7% e 82,4% no ciclo de vida (`results/full/e2/relatorio_e2.md`, linhas 138 e "
        "142); FNMR em FMR de 0,1% de 18,99% com token comprometido; FNMR de validação de 15,96% no protótipo.", "",
    ]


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
    folds = _resolver_folds(params, cfg, args.folds, rascunho=args.rascunho is not None)
    ex = comum.Execucao(cfg, MODULO, parametros=params, rascunho=args.rascunho)
    resumo = executar(ex, folds)
    print(f"[{ex.rotulo}] saídas em {ex.dir_saida}; {resumo['n_intervalos']} intervalos")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
