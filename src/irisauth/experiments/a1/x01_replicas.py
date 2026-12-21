"""Bloco X01 da extensão de 20/11/2026: variação entre treinos do sistema A [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X01_replicas_de_treino.md``. Parâmetros: seção
``x01_replicas`` de ``configs/extensao_a1.yaml``. Tudo aqui é descritivo e post hoc: nenhuma réplica substitui
um modelo principal, nenhum teste de hipótese é criado e a decisão registrada do E1 não é refeita.

Uso (da cópia congelada, com o perfil paralelo)::

    python -m irisauth.experiments.a1.x01_replicas --config configs/a1.yaml --so-neutralidade
    python -m irisauth.experiments.a1.x01_replicas --config configs/a1.yaml --linha-de-base
    python -m irisauth.experiments.a1.x01_replicas --config configs/a1.yaml --etapa 1
    python -m irisauth.experiments.a1.x01_replicas --config configs/a1.yaml --etapa 2

``--so-neutralidade`` roda só o controle N1 (as 13 impressões digitais dos modelos já treinados) e sai sem
gravar nada. ``--linha-de-base`` grava só a lista de SHA-256 do controle N9 e sai. ``--so-controles --rascunho
<pasta>`` roda os controles que não dependem de réplica, com os modelos principais, e não calcula número novo
(serve para exercitar o caminho de cálculo contra os números publicados antes de congelar). ``--etapa`` roda os
controles e, se todos passam, grava as tabelas, as figuras e o relatório em
``<results>/x01_replicas/etapa<N>/``. ``--rascunho <pasta>`` troca a saída oficial por uma pasta de rascunho.
No perfil completo o módulo recusa rodar, inclusive com ``--rascunho``, se o SHA-256 da especificação não for
o de ``x01_replicas.especificacao_sha256``.

O módulo não treina, não extrai embeddings, não carrega o TensorFlow e não abre imagem: lê escores, pares,
embeddings gravados e ``model_meta.json``. As métricas e o bootstrap são os de ``irisauth.metrics``.

Execução r: r = 0 é o modelo principal de cada fold; r = 1 e r = 2 são as réplicas (variantes ``x01_r1`` e
``x01_r2``). A etapa 1 usa r = 0 e 1; a etapa 2 usa r = 0, 1 e 2.
"""
from __future__ import annotations

import itertools
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.config import cli_errors, load_config
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.a1 import base
from irisauth.experiments.a1.base import ControleDeRegressaoFalhou, ErroExtensao, Execucao

BLOCO = "x01_replicas"
ESPECIFICACAO = "docs/registros/extensao_a1_20261120/X01_replicas_de_treino.md"
METRICAS = ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "auc")
BASES = ("thousand", "interval", "lamp")
PAIRSETS_FIXOS = {"interval": "interval_all", "lamp": "lamp_all"}
LEITURAS = ("reject", "omit", "comum")
NOME_DA_LEITURA = {"reject": "reject", "omit": "omit", "comum": "pares em comum"}
CHAVES_DE_LIMIAR = ("eer", "fmr_0.01", "fmr_0.001")
SISTEMA_B = "openiris"
Z975 = 1.959963984540054          # scipy.stats.norm.ppf(0.975)
NAN = float("nan")
REGRA_DAS_SEMENTES = "int(numpy.random.SeedSequence([20261215, 1, 100*r + k]).generate_state(1, dtype=numpy.uint32)[0])"
NAO_SE_APLICA_FUMACA = "não se aplica (fumaça)"


# ============================================================================
# Sementes (seção 4.3)
# ============================================================================

def semente_de_replica(r: int, k: int, semente_base: int = base.SEMENTE_BASE, bloco: int = 1,
                       multiplicador: int = 100) -> int:
    """Semente de treino da réplica ``r`` no fold ``k``: a regra da seção 4.3 da especificação."""
    seq = np.random.SeedSequence([int(semente_base), int(bloco), int(multiplicador) * int(r) + int(k)])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def sementes_pela_regra(params: Mapping[str, Any], n_folds: int) -> dict[int, list[int]]:
    """``{r: [S[r][0], ..., S[r][n_folds - 1]]}`` para as réplicas do bloco, recalculadas pela regra."""
    return {
        int(r): [semente_de_replica(int(r), k, int(params["semente_base"]), int(params["bloco"]),
                                    int(params["multiplicador_do_indice"])) for k in range(int(n_folds))]
        for r in sorted(params["variantes"])
    }


def conferir_colisoes(sementes_fold: Sequence[int], sementes_replica: Mapping[int, Sequence[int]],
                      outras: Sequence[int] = (), epocas: int = 150, multiplicador: int = 1_000_003) -> dict:
    """Refaz a enumeração de colisões da seção 4.3 (``ErroExtensao`` se alguma condição falha).

    Condições: as sementes de fold e de réplica são distintas; os valores "semente + multiplicador x época",
    com época de 0 a ``epocas - 1``, são distintos, também módulo 2**31 - 1; o maior deles cabe em 2**32 - 1;
    nenhuma semente de réplica coincide com uma de ``outras`` (sementes já usadas pelo projeto).
    """
    de_replica = [int(s) for r in sorted(sementes_replica) for s in sementes_replica[r]]
    todas = [int(s) for s in sementes_fold] + de_replica
    if len(set(todas)) != len(todas):
        raise ErroExtensao(f"sementes de fold e de réplica repetidas: {sorted(todas)}")
    ordenadas = sorted(todas)
    valores = [s + int(multiplicador) * e for s in todas for e in range(int(epocas))]
    if len(set(valores)) != len(valores):
        raise ErroExtensao("colisão entre sementes de retomada (semente + multiplicador x época)")
    primo = 2**31 - 1
    if len({v % primo for v in valores}) != len(valores):
        raise ErroExtensao("colisão entre sementes de retomada módulo 2**31 - 1")
    if max(valores) > 2**32 - 1:
        raise ErroExtensao(f"semente de retomada acima de 2**32 - 1: {max(valores)}")
    repetidas = sorted(set(de_replica) & {int(s) for s in outras})
    if repetidas:
        raise ErroExtensao(f"semente de réplica igual a uma semente já usada pelo projeto: {repetidas}")
    return {
        "n_sementes": len(todas),
        "menor_distancia": min(b - a for a, b in zip(ordenadas, ordenadas[1:])) if len(ordenadas) > 1 else None,
        "n_valores_com_retomada": len(valores),
        "maior_valor_com_retomada": max(valores),
    }


# ============================================================================
# Perfis, variantes e execuções
# ============================================================================

def perfil_de_base(cfg):
    """Perfil sobre o qual o perfil paralelo foi escrito (``configs/full.yaml`` para ``configs/a1.yaml``)."""
    from irisauth.models.variants import variant_base_profile

    return load_config(variant_base_profile(cfg.config_path))


def variantes_do_bloco(params: Mapping[str, Any]) -> dict[int, str]:
    """``{r: nome da variante}`` (``{1: "x01_r1", 2: "x01_r2"}``)."""
    return {int(r): str(nome) for r, nome in params["variantes"].items()}


def config_da_execucao(cfg, params: Mapping[str, Any], r: int):
    """Configuração da execução ``r``: o perfil para r = 0; a variante para r >= 1 (``None`` se não há arquivo)."""
    if int(r) == 0:
        return cfg
    from irisauth.models.variants import load_variant_config

    try:
        return load_variant_config(cfg.config_path, variantes_do_bloco(params)[int(r)])
    except FileNotFoundError:
        return None


def execucoes_da_etapa(etapa: int) -> tuple[int, ...]:
    return (0, 1) if int(etapa) == 1 else (0, 1, 2)


# ============================================================================
# Controle N1: neutralidade da mudança no treino
# ============================================================================

def conferir_neutralidade(cfg, params: Mapping[str, Any]) -> list[dict]:
    """Recalcula as impressões digitais dos modelos já treinados com o código atual (controle N1).

    Para cada alvo de ``n1_impressoes_digitais``: ``assert_model_matches_partition`` passa, a impressão digital
    recalculada é igual à gravada em ``model_meta.json`` e à da especificação, e ``training_seed`` devolve a
    semente do fold. Não importa o TensorFlow, não lê o cache e não grava nada. Qualquer diferença gera
    ``ControleDeRegressaoFalhou``.
    """
    from irisauth.models.train import (
        assert_model_matches_partition, fingerprint_of, training_fingerprint_payload, training_seed,
    )
    from irisauth.models.variants import load_variant_config, variant_base_profile

    perfil = variant_base_profile(cfg.config_path)
    linhas = []
    for alvo in params["n1_impressoes_digitais"]:
        variante, fold, esperado = alvo.get("variante"), int(alvo["fold"]), str(alvo["fingerprint_sha256"])
        c = load_variant_config(perfil, variante) if variante else load_config(perfil)
        try:
            meta = assert_model_matches_partition(c, fold)
        except (RuntimeError, FileNotFoundError) as exc:
            raise ControleDeRegressaoFalhou(f"N1: {variante or 'principal'}, fold {fold}: {exc}") from None
        obtido = fingerprint_of(training_fingerprint_payload(c, fold))
        if obtido != meta.get("fingerprint") or obtido != esperado:
            raise ControleDeRegressaoFalhou(
                f"N1: {variante or 'principal'}, fold {fold}: impressão digital recalculada {obtido}, gravada "
                f"{meta.get('fingerprint')}, da especificação {esperado}"
            )
        if training_seed(c, fold) != layout.fold_seed(c, fold):
            raise ControleDeRegressaoFalhou(
                f"N1: {variante or 'principal'}, fold {fold}: training_seed devolve {training_seed(c, fold)}, e não "
                f"a semente do fold ({layout.fold_seed(c, fold)})"
            )
        linhas.append({"modelo": variante or "principal", "fold": fold, "fingerprint": obtido,
                       "semente_de_treino": training_seed(c, fold)})
    return linhas


# ============================================================================
# Controle N9: linha de base dos resultados e artefatos registrados
# ============================================================================

def listar_linha_de_base(cfg_base, params: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``[(sha256, caminho relativo à raiz)]`` de todos os arquivos das pastas da linha de base, por caminho.

    Pastas: as de ``linha_de_base.resultados`` sob a pasta de resultados do perfil de base e as de
    ``linha_de_base.artefatos`` sob a de artefatos. Arquivos ``.DS_Store`` (criados pelo Finder) ficam de fora.
    """
    raiz = Path(cfg_base.project_root).resolve()
    pastas = [Path(cfg_base.paths.results) / p for p in params["linha_de_base"]["resultados"]]
    pastas += [Path(cfg_base.paths.artifacts) / p for p in params["linha_de_base"]["artefatos"]]
    linhas: list[tuple[str, str]] = []
    for pasta in pastas:
        if not pasta.is_dir():
            continue
        for arquivo in pasta.rglob("*"):
            if not arquivo.is_file() or arquivo.is_symlink() or arquivo.name == ".DS_Store":
                continue
            try:
                rel = str(arquivo.resolve().relative_to(raiz))
            except ValueError:
                rel = str(arquivo)
            linhas.append((base.sha256_arquivo(arquivo), rel))
    return sorted(linhas, key=lambda item: item[1])


def texto_da_linha_de_base(linhas: Sequence[tuple[str, str]]) -> str:
    """Uma linha "SHA-256, dois espaços, caminho" por arquivo, em ordem de caminho."""
    return "".join(f"{sha}  {caminho}\n" for sha, caminho in sorted(linhas, key=lambda item: item[1]))


def ler_linha_de_base(path: Path) -> dict[str, str]:
    """``{caminho: sha256}`` do arquivo gravado por ``--linha-de-base``."""
    out: dict[str, str] = {}
    for linha in Path(path).read_text(encoding="utf-8").splitlines():
        if linha.strip():
            sha, _, caminho = linha.partition("  ")
            out[caminho] = sha
    return out


def diferencas_da_linha_de_base(gravada: Mapping[str, str], atual: Mapping[str, str]) -> dict[str, list[str]]:
    """Arquivos novos, ausentes e diferentes entre a linha de base gravada e a refeita agora."""
    return {
        "novos": sorted(set(atual) - set(gravada)),
        "ausentes": sorted(set(gravada) - set(atual)),
        "diferentes": sorted(c for c in set(gravada) & set(atual) if gravada[c] != atual[c]),
    }


def _conferir_linha_de_base(ex: Execucao, cfg, params: Mapping[str, Any], momento: str) -> None:
    """Refaz a linha de base e compara com a gravada (controle N9); só no perfil completo e na saída oficial."""
    path = ex.dir_bloco / "linha_de_base_sha256.txt"
    if not path.is_file():
        raise ErroExtensao(
            f"linha de base não encontrada ({path}): rode antes, e antes do primeiro treino do bloco, "
            "python -m irisauth.experiments.a1.x01_replicas --config <perfil> --linha-de-base"
        )
    atual = {caminho: sha for sha, caminho in listar_linha_de_base(perfil_de_base(cfg), params)}
    difs = diferencas_da_linha_de_base(ler_linha_de_base(path), atual)
    resumo = {k: len(v) for k, v in difs.items()}
    exemplos = [c for lista in difs.values() for c in lista][:5]
    ex.controle(f"N9: linha de base ({momento}): arquivos novos, ausentes e diferentes" +
                (f"; exemplos: {exemplos}" if exemplos else ""),
                resumo, {"novos": 0, "ausentes": 0, "diferentes": 0}, fonte=ex._relativo(path))


# ============================================================================
# Treinos: situação, critérios de convergência e suspensão da máquina
# ============================================================================

def instante(texto: str) -> datetime:
    """Data e hora com fuso gravadas pelo treino (``2026-11-12T15:15:46-0300``)."""
    return datetime.strptime(str(texto), "%Y-%m-%dT%H:%M:%S%z")


def situacao_do_treino(meta: Mapping[str, Any] | None, prazo: datetime | None, epocas_maximas: int,
                       sintetico: bool = False) -> tuple[bool, str]:
    """Diz se um treino de réplica está concluído (seção 4.5) e, se não, por quê.

    Concluído: existe ``model_meta.json``, com ``finished_at`` até o prazo e ``stop_reason`` igual a
    ``early_stopping``, ou igual a ``max_epochs`` com ``epochs_max`` = ``epocas_maximas`` (depois da extensão
    P4). No perfil de fumaça (dados sintéticos) não há regra P4 nem prazo: um treino com ``model_meta.json``
    conta como concluído.
    """
    if meta is None:
        return False, "sem model_meta.json (treino não lançado, em curso ou interrompido)"
    if sintetico:
        return True, ""
    stop = meta.get("stop_reason")
    if stop == "max_epochs":
        if int(meta.get("epochs_max") or 0) != int(epocas_maximas):
            return False, (f"terminou pelo limite de {meta.get('epochs_max')} épocas e a extensão da regra P4 não foi "
                           "concluída")
    elif stop != "early_stopping":
        return False, f"stop_reason inesperado: {stop!r}"
    if prazo is not None:
        try:
            fim = instante(meta.get("finished_at"))
        except (TypeError, ValueError):
            return False, f"finished_at ilegível: {meta.get('finished_at')!r}"
        if fim > prazo:
            return False, f"terminou em {meta.get('finished_at')}, depois do prazo de conclusão"
    return True, ""


def criterios_de_convergencia(historico: Sequence[Mapping[str, Any]], w: int = 10, r0: float = 0.2443) -> dict[str, str]:
    """Critérios G1, G2 e G3 da tabela P2 do protocolo, a partir das linhas de ``history.csv``.

    G1 na época 5, G2 na época 10 e G3 na época ``w + 10`` (janelas ``w + 8`` a ``w + 10`` e ``w - 2`` a ``w``),
    com as mesmas contas do leitor de ``docs/execucao_dados_reais.md``, seção 5.3. Devolve ``"passa"``,
    ``"FALHA"`` ou ``"não lido (<n> épocas)"`` para cada critério. Só relato: não muda nada.
    """
    h = {int(float(linha["epoch"])): linha for linha in historico}
    n = max(h) if h else 0

    def v(epoca: int, coluna: str) -> float:
        return float(h[epoca][coluna])

    def media(a: int, b: int, coluna: str) -> float:
        return sum(v(e, coluna) for e in range(a, b + 1)) / (b - a + 1)

    def veredito(falha: bool) -> str:
        return "FALHA" if falha else "passa"

    e1, e2, e3 = 5, 10, int(w) + 10
    faltam = f"não lido ({n} épocas)"
    out = {"g1": faltam, "g2": faltam, "g3": faltam}
    if n >= e1:
        out["g1"] = veredito(v(e1, "loss_no_margin") > 7.27 or v(e1, "train_acc_no_margin") < 0.01)
    if n >= e2:
        out["g2"] = veredito(v(e2, "train_acc_no_margin") < 0.10)
    if n >= e3:
        acc = v(e3, "train_acc_no_margin")
        melhor = min(v(e, "val_eer") for e in range(1, e3 + 1))
        tarde, cedo = media(e3 - 2, e3, "loss_no_margin"), media(int(w) - 2, int(w), "loss_no_margin")
        out["g3"] = veredito(acc < 0.30 or melhor >= float(r0) or (acc < 0.90 and tarde > 0.95 * cedo))
    return out


def suspensoes_no_intervalo(linhas: Sequence[str], inicio: datetime, fim: datetime) -> int:
    """Conta as linhas ``Sleep``, ``Wake`` e ``DarkWake`` do registro de energia entre ``inicio`` e ``fim``."""
    n = 0
    for linha in linhas:
        partes = linha.split()
        if len(partes) < 4 or partes[3] not in ("Sleep", "Wake", "DarkWake"):
            continue
        try:
            quando = datetime.strptime(" ".join(partes[:3]), "%Y-%m-%d %H:%M:%S %z")
        except ValueError:
            continue
        if inicio <= quando <= fim:
            n += 1
    return n


def _suspensao_registrada(cfg, variante: str | None, meta: Mapping[str, Any]) -> str:
    """Coluna ``suspensao_registrada`` de ``treinos.csv`` (seção 4.5, item 8)."""
    if variante is None:
        return "não conferido neste bloco (modelo principal)"
    arquivos = sorted((Path(cfg.paths.results) / "logs").glob(f"{variante}_energia_*.txt"))
    if not arquivos:
        return "sem registro"
    try:
        inicio = instante(meta["segments"][0]["started_at"])
        fim = instante(meta["finished_at"])
    except (KeyError, IndexError, TypeError, ValueError):
        return "sem registro"
    linhas = [linha for arq in arquivos for linha in arq.read_text(encoding="utf-8").splitlines()]
    return "sim" if suspensoes_no_intervalo(linhas, inicio, fim) > 0 else "não"


# ============================================================================
# Estatística (funções puras; seção 4.9)
# ============================================================================

def posicao(baixo: float, alto: float, referencia: float) -> str:
    """Marca de posição de um intervalo [baixo; alto]: ``abaixo``, ``contém`` ou ``acima`` da referência.

    Desigualdades estritas, como na regra registrada: ``abaixo`` se alto < referência; ``acima`` se baixo >
    referência; ``contém`` se baixo <= referência <= alto. Limite não finito: ``indefinida``.
    """
    if not (math.isfinite(baixo) and math.isfinite(alto)):
        return "indefinida"
    if alto < referencia:
        return "abaixo"
    if baixo > referencia:
        return "acima"
    return "contém"


def dispersao_entre_treinos(x: Mapping[int, Mapping[int, float]], execucoes: Sequence[int] | None = None) -> dict:
    """Leitura L2 para uma grandeza ``x[fold][execução]`` (só execuções concluídas).

    Por fold: média, soma de quadrados Q_k, desvio (n_k >= 2), amplitude e posto do principal (1 = menor valor).
    Combinado: s_w = raiz(soma de Q_k / nu), com nu = soma de (n_k - 1). Também o desvio das médias dos folds
    (s_M) e a componente entre folds, raiz(max(0, s_M² - s_w² · média de 1/n_k)). ``execucoes`` restringe as
    execuções usadas (por exemplo ``(1, 2)`` na linha "só réplicas").
    """
    por_fold: dict[int, dict] = {}
    soma_q, nu = 0.0, 0
    for k in sorted(x):
        rs = sorted(r for r in x[k] if execucoes is None or r in execucoes)
        if not rs:
            continue
        valores = np.array([float(x[k][r]) for r in rs], dtype=np.float64)
        n = len(rs)
        media = float(valores.mean())
        q = float(((valores - media) ** 2).sum())
        tem_principal = 0 in rs and n >= 2
        outras = [float(x[k][r]) for r in rs if r != 0]
        por_fold[k] = {
            "execucoes": rs, "n": n, "valores": {r: float(x[k][r]) for r in rs}, "media": media, "q": q,
            "desvio": math.sqrt(q / (n - 1)) if n >= 2 else NAN,
            "amplitude": float(valores.max() - valores.min()),
            "posto_do_principal": 1 + int((valores < float(x[k][0])).sum()) if tem_principal else None,
            "principal_menor": bool(tem_principal and all(float(x[k][0]) < v for v in outras)),
            "principal_maior": bool(tem_principal and all(float(x[k][0]) > v for v in outras)),
        }
        if n >= 2:
            soma_q += q
            nu += n - 1
    s_w = math.sqrt(soma_q / nu) if nu > 0 else NAN
    desvios = [f["desvio"] for f in por_fold.values() if f["n"] >= 2]
    medias = np.array([f["media"] for f in por_fold.values()], dtype=np.float64)
    s_m = float(medias.std(ddof=1)) if medias.size >= 2 else NAN
    media_inv_n = float(np.mean([1.0 / f["n"] for f in por_fold.values()])) if por_fold else NAN
    if nu > 0 and math.isfinite(s_m):
        sigma_f = math.sqrt(max(0.0, s_m ** 2 - s_w ** 2 * media_inv_n))
    else:
        sigma_f = NAN
    return {
        "por_fold": por_fold, "graus_de_liberdade": nu, "soma_de_quadrados": soma_q, "desvio_combinado": s_w,
        "desvio_min_fold": min(desvios) if desvios else NAN, "desvio_max_fold": max(desvios) if desvios else NAN,
        "desvio_das_medias": s_m, "componente_entre_folds": sigma_f,
        "media_das_medias": float(medias.mean()) if medias.size else NAN,
        "n_folds_com_replica": sum(1 for f in por_fold.values() if f["n"] >= 2 and 0 in f["execucoes"]),
        "n_folds_principal_menor": sum(1 for f in por_fold.values() if f["principal_menor"]),
        "n_folds_principal_maior": sum(1 for f in por_fold.values() if f["principal_maior"]),
    }


def fatores_da_faixa(nu: int) -> tuple[float, float]:
    """Fatores da faixa aproximada do desvio verdadeiro: raiz(nu/qui²(0,975; nu)) e raiz(nu/qui²(0,025; nu))."""
    if int(nu) < 1:
        return NAN, NAN
    from scipy.stats import chi2

    return math.sqrt(nu / float(chi2.ppf(0.975, nu))), math.sqrt(nu / float(chi2.ppf(0.025, nu)))


def parcela_amostral(ep_delta: Mapping[int, Mapping[tuple[int, int], float]]) -> float:
    """Parcela da amostra de teste dentro de s_w: s_am = raiz(soma de (n_k - 1)·u_k / nu).

    ``ep_delta[fold][(r, r')]`` é o erro padrão do bootstrap de θ[r'] − θ[r] no fold, para cada par de
    execuções concluídas r < r'. u_k é a média, sobre os pares do fold, de EP² / 2; n_k sai do número de pares
    (n_k·(n_k − 1)/2). Sem nenhum par, devolve NaN.
    """
    soma, nu = 0.0, 0
    for k in sorted(ep_delta):
        pares = ep_delta[k]
        if not pares:
            continue
        n = len({r for par in pares for r in par})
        if len(pares) != n * (n - 1) // 2:
            raise ErroExtensao(f"fold {k}: faltam pares de execuções para a parcela amostral")
        u = float(np.mean([float(ep) ** 2 / 2.0 for ep in pares.values()]))
        soma += (n - 1) * u
        nu += n - 1
    return math.sqrt(soma / nu) if nu > 0 else NAN


def componente_descontada(total: float, parcela: float) -> float:
    """σ_liq = raiz(max(0, total² − parcela²)); estimativa por momentos, que pode dar zero."""
    if not (math.isfinite(total) and math.isfinite(parcela)):
        return NAN
    return math.sqrt(max(0.0, total ** 2 - parcela ** 2))


def intervalo_somado(e0: float, ep0: float, s_t: float, nu: int, n_f: int) -> dict[str, float]:
    """Leitura L6: intervalo de E₀ com a variância entre treinos somada à do bootstrap.

    V = EP₀² + s_T²/n_F; graus de liberdade efetivos nu·(V/(s_T²/n_F))² (Welch-Satterthwaite, com a parcela do
    bootstrap tratada como conhecida); quantil t(0,975; nu_ef), ou o normal se s_T = 0 ou nu_ef > 10⁶.
    Sem réplica (nu = 0 ou s_T não finito) devolve NaN nos campos do intervalo somado.
    """
    normal = {"ic_baixo_normal": e0 - Z975 * ep0, "ic_alto_normal": e0 + Z975 * ep0}
    if int(nu) <= 0 or not math.isfinite(s_t):
        return {"erro_padrao_somado": NAN, "graus_de_liberdade_efetivos": NAN, "quantil": NAN,
                "ic_baixo_somado": NAN, "ic_alto_somado": NAN, "fator_de_alargamento": NAN, **normal}
    v_treino = float(s_t) ** 2 / int(n_f)
    variancia = float(ep0) ** 2 + v_treino
    if v_treino == 0.0:
        nu_ef, quantil = math.inf, Z975
    else:
        nu_ef = int(nu) * (variancia / v_treino) ** 2
        if nu_ef > 1e6:
            quantil = Z975
        else:
            from scipy.stats import t as t_student

            quantil = float(t_student.ppf(0.975, nu_ef))
    raiz = math.sqrt(variancia)
    return {
        "erro_padrao_somado": raiz, "graus_de_liberdade_efetivos": nu_ef, "quantil": quantil,
        "ic_baixo_somado": e0 - quantil * raiz, "ic_alto_somado": e0 + quantil * raiz,
        "fator_de_alargamento": (quantil * raiz) / (Z975 * ep0) if ep0 > 0 else NAN, **normal,
    }


def agregar(estimativas: Sequence[Any], ci_level: float):
    """Média entre folds: estimativa = média das estimativas; réplica = média das réplicas (percentil).

    É a conta de ``irisauth.metrics.bootstrap.aggregate_repetitions`` (mesmas operações, na mesma ordem).
    """
    from irisauth.metrics.bootstrap import Estimate

    pontos = np.array([e.estimate for e in estimativas], dtype=np.float64)
    amostras = np.vstack([e.samples for e in estimativas]).mean(axis=0)
    return Estimate.from_samples(estimativas[0].name, float(pontos.mean()), amostras, ci_level)


def diferenca(a: Any, b: Any, ci_level: float):
    """``a − b`` com as mesmas multiplicidades: réplica a réplica (construção de ``_variant_pairset``)."""
    from irisauth.metrics.bootstrap import Estimate

    return Estimate.from_samples(a.name, a.estimate - b.estimate, a.samples - b.samples, ci_level)


def combinacoes_de_treinos(d: Mapping[int, Mapping[int, Any]], ci_level: float, delta: float) -> list[dict]:
    """Todas as escolhas de uma execução concluída por fold (leitura L4), com a média, o intervalo e as marcas."""
    folds = sorted(d)
    linhas = []
    for escolha in itertools.product(*[sorted(d[k]) for k in folds]):
        ag = agregar([d[k][r] for k, r in zip(folds, escolha)], ci_level)
        linhas.append({
            "combinacao": "".join(str(r) for r in escolha), "diferenca": ag.estimate,
            "ic_baixo": ag.ci_low, "ic_alto": ag.ci_high,
            "posicao_zero": posicao(ag.ci_low, ag.ci_high, 0.0),
            "posicao_delta": posicao(ag.ci_low, ag.ci_high, float(delta)),
        })
    return linhas


def faixa_da_razao(razao: float, limites: Sequence[float]) -> str:
    """Faixa da razão ρ (frase F1) ou da régua das ablações (frase F8), com os limites dos parâmetros."""
    if not math.isfinite(razao):
        return "indefinida"
    baixo, alto = float(limites[0]), float(limites[1])
    if razao < baixo:
        return f"razão < {baixo:g}"
    if razao <= alto:
        return f"{baixo:g} <= razão <= {alto:g}"
    return f"razão > {alto:g}"


# ============================================================================
# Leitura dos arquivos e bootstrap por fold (leituras L1, L3 e L4)
# ============================================================================

def _pairset_do_fold(base_de_dados: str, fold: int) -> str:
    return layout.thousand_pairset_name("test", fold) if base_de_dados == "thousand" else PAIRSETS_FIXOS[base_de_dados]


def _caminho_dos_escores_a(cfg_r, fold: int, pairset: str) -> Path:
    return layout.scores_path(cfg_r, fold, layout.system_a_name(cfg_r), pairset)


def sementes_do_bootstrap(cfg) -> dict:
    """Sementes do E1: uma por índice de fold e uma por base (multiplicidades conjuntas), sem semente nova."""
    from irisauth.metrics.bootstrap import repetition_seeds

    ajustes = common.e1_settings(cfg)
    n = layout.n_folds(cfg)
    todas = repetition_seeds(int(ajustes["bootstrap_seed"]), n + len(BASES))
    return {"fold": dict(zip(range(n), todas[:n])), "conjunta": dict(zip(BASES, todas[n:]))}


def _multiplicidades_conjuntas(pares, n_boot: int, semente: int) -> np.ndarray:
    """Multiplicidades conjuntas de uma base entre sensores, montadas como em ``e1_analysis.py``."""
    from irisauth.metrics.bootstrap import draw_multiplicities

    individuos = np.asarray(pares.subjects).astype(str)
    uniao = np.unique(individuos)
    mult = draw_multiplicities(uniao.size, int(n_boot), semente)
    return mult[:, np.searchsorted(uniao, individuos)]


def calcular_fold(ex: Execucao, cfgs: Mapping[int, Any], fold: int, execucoes: Sequence[int],
                  metas: Mapping[int, Mapping[str, Any]], sementes: Mapping[str, Any], memoria: dict) -> dict:
    """Bootstraps de um fold nas três bases, para as execuções concluídas ``execucoes`` (sempre com r = 0).

    Thousand: L1 por ``bootstrap_metrics``; L4 ``reject`` por ``paired_bootstrap`` (a chamada da análise
    registrada); pares em comum pela construção de ``e1_analysis.py`` (``NaN`` onde A ou B não têm escore e
    política ``omit``); ``omit`` com as réplicas de A da chamada ``reject`` menos as de B com ``omit``.
    Interval e Lamp: L1 e L4 ``reject`` com as multiplicidades conjuntas da base. Aplica os controles N4
    (procedência dos escores das réplicas) e N7 (nenhum par de A sem escore).
    """
    from irisauth.metrics import biometric
    from irisauth.metrics.bootstrap import Estimate, bootstrap_metrics, paired_bootstrap

    cfg = cfgs[0]
    ajustes = common.e1_settings(cfg)
    n_boot, ci = int(ajustes["n_boot"]), float(ajustes["ci_level"])
    saida: dict = {"bases": {}, "limiares": {}}
    for base_de_dados in BASES:
        pairset = _pairset_do_fold(base_de_dados, fold)
        if base_de_dados == "thousand":
            pares = ex.pares(pairset)
            semente, mult = sementes["fold"][fold], None
        else:
            if base_de_dados not in memoria:
                pares_fixos = ex.pares(pairset)
                memoria[base_de_dados] = (pares_fixos, _multiplicidades_conjuntas(
                    pares_fixos, n_boot, sementes["conjunta"][base_de_dados]))
            pares, mult = memoria[base_de_dados]
            semente = sementes["conjunta"][base_de_dados]
        n_ind = len(pares.subjects)
        pares_sha = layout.file_sha256(layout.pairs_path(cfg, pairset))
        comuns = dict(n_boot=n_boot, seed=semente, ci_level=ci, n_subjects=n_ind, multiplicities=mult)
        argumentos = (pares.label, pares.subj_a, pares.subj_b)
        s_b, _ = ex.escores_de(layout.scores_path(cfg, fold, SISTEMA_B, pairset))
        genuino = np.asarray(pares.label) == 1
        b_tem = ~np.isnan(s_b)
        registro: dict = {
            "pairset": pairset, "n_genuinos": int(pares.n_genuine), "n_impostores": int(pares.n_impostor),
            "n_individuos": n_ind, "semente": int(semente), "a": {}, "n_nan": {}, "ab": {l: {} for l in LEITURAS},
        }
        b_omit = None
        if base_de_dados == "thousand":
            b_omit = bootstrap_metrics(s_b, *argumentos, metrics=("eer",), nan_policy="omit", **comuns)["eer"]
        principal = None
        for r in execucoes:
            caminho = _caminho_dos_escores_a(cfgs[r], fold, pairset)
            if not caminho.is_file():
                raise ErroExtensao(
                    f"o treino da execução {r} do fold {fold} está concluído, mas os escores não existem ({caminho}): "
                    "rode antes a avaliação da réplica (e1_run com as etapas env embed score_a metrics)"
                )
            s_a, meta_s = ex.escores_de(caminho)
            n_nan = int(np.isnan(s_a).sum())
            ex.controle(f"N7: pares de A sem escore, {base_de_dados}, fold {fold}, execução {r}", n_nan, 0,
                        fonte=ex._relativo(caminho))
            if r == 0:
                principal = s_a
            else:
                rotulo = f"{base_de_dados}, fold {fold}, execução {r}"
                ex.controle(f"N4: pairs_sha256 dos escores, {rotulo}", meta_s.get("pairs_sha256"), pares_sha,
                            fonte=ex._relativo(layout.pairs_path(cfg, pairset)))
                ex.controle(f"N4: model_sha256 dos escores, {rotulo}", meta_s.get("model_sha256"),
                            layout.file_sha256(layout.e1_dir(cfgs[r], fold) / "model.keras"),
                            fonte="model.keras da réplica")
                ex.controle(f"N4: número de pares igual ao do principal, {rotulo}", int(s_a.shape[0]),
                            int(principal.shape[0]))
                ex.controle(f"N4: vetor de escores diferente do vetor do principal, {rotulo}",
                            bool(np.array_equal(s_a, principal)), False)
            a = bootstrap_metrics(s_a, *argumentos, metrics=METRICAS, nan_policy="reject", **comuns)
            pareado = paired_bootstrap(s_a, s_b, *argumentos, metrics=METRICAS, nan_policy="reject", **comuns)
            ex.controle(f"consistência interna: réplicas de A iguais nas duas chamadas, {base_de_dados}, fold "
                        f"{fold}, execução {r}",
                        bool(np.array_equal(a["eer"].samples, pareado.a["eer"].samples, equal_nan=True)), True)
            registro["a"][r] = a.estimates
            registro["n_nan"][r] = n_nan
            if r == 0:
                registro["b_reject"] = pareado.b
            registro["ab"]["reject"][r] = {
                "eer_a": pareado.a["eer"].estimate, "eer_b": pareado.b["eer"].estimate, "diff": pareado.diff["eer"],
                "n_genuinos_usados": int(genuino.sum()), "n_impostores_usados": int((~genuino).sum()),
            }
            if base_de_dados != "thousand":
                continue
            falta = np.isnan(s_a) | np.isnan(s_b)
            a_comum = np.where(falta, np.nan, s_a).astype(np.float32)
            b_comum = np.where(falta, np.nan, s_b).astype(np.float32)
            comum = paired_bootstrap(a_comum, b_comum, *argumentos, metrics=("eer",), nan_policy="omit", **comuns)
            registro["ab"]["comum"][r] = {
                "eer_a": comum.a["eer"].estimate, "eer_b": comum.b["eer"].estimate, "diff": comum.diff["eer"],
                "n_genuinos_usados": int((genuino & ~falta).sum()), "n_impostores_usados": int((~genuino & ~falta).sum()),
            }
            registro["ab"]["omit"][r] = {
                "eer_a": pareado.a["eer"].estimate, "eer_b": b_omit.estimate,
                "diff": Estimate.from_samples("eer", pareado.a["eer"].estimate - b_omit.estimate,
                                              pareado.a["eer"].samples - b_omit.samples, ci),
                "n_genuinos_usados": int((genuino & b_tem).sum()), "n_impostores_usados": int((~genuino & b_tem).sum()),
            }
            # L5: cada limiar de validação aplicado ao teste do Thousand do próprio modelo.
            gen, imp = biometric.split_scores(s_a, pares.label)
            limiares = (metas[r].get("thresholds") or {})
            saida["limiares"][r] = {}
            for chave in CHAVES_DE_LIMIAR:
                if chave not in limiares:
                    continue
                fmr, fnmr = biometric.rates_at_threshold(gen, imp, float(limiares[chave]), "reject")
                saida["limiares"][r][chave] = {"limiar": float(limiares[chave]), "fmr_teste": float(fmr),
                                               "fnmr_teste": float(fnmr)}
        if b_omit is not None:
            registro["b_omit"] = b_omit
        saida["bases"][base_de_dados] = registro
    return saida


# ============================================================================
# Controles N0, N2, N3, N5, N6 e N8
# ============================================================================

def _controle_n0(ex: Execucao, cfg, params: Mapping[str, Any], completo: bool) -> dict:
    """N0: sementes pela regra, sementes das variantes, colisões e, no perfil completo, a configuração."""
    from irisauth.metrics.bootstrap import fold_bootstrap_seeds, repetition_seeds

    n0 = params["n0"]
    total = layout.n_folds(cfg)
    tabela = {int(r): [int(s) for s in v][:total] for r, v in params["sementes_treino"].items()}
    ex.controle("N0: sementes das réplicas recalculadas pela regra iguais às de extensao_a1.yaml",
                sementes_pela_regra(params, total), tabela, fonte="especificação, seção 4.3")
    for r, nome in sorted(variantes_do_bloco(params).items()):
        cfg_r = config_da_execucao(cfg, params, r)
        if cfg_r is None:
            ex.nao_se_aplica(f"N0: train.replica_seeds da variante {nome}", "variante sem arquivo neste perfil")
            continue
        ex.controle(f"N0: train.replica_seeds da variante {nome}",
                    [int(s) for s in cfg_r.train.get("replica_seeds") or []][:total], tabela[r],
                    fonte=ex._relativo(Path(cfg_r.config_path)))
    fold_seeds = [layout.fold_seed(cfg, k) for k in range(total)]
    outras = [*n0["outras_sementes_do_projeto"], *n0["fold_bootstrap_seeds"], *n0["sementes_conjuntas"]]
    try:
        colisoes = conferir_colisoes(fold_seeds, tabela, outras, int(params["epocas_maximas"]),
                                     int(params["multiplicador_de_retomada"]))
    except ErroExtensao as exc:
        ex.controle(f"N0: enumeração de colisões das sementes ({exc})", False, True)
        raise
    ex.controle("N0: enumeração de colisões das sementes", True, True, fonte="especificação, seção 4.3")
    if not completo:
        ex.nao_se_aplica("N0: valores de configuração do perfil completo e SHA-256 da especificação",
                         NAO_SE_APLICA_FUMACA)
        return colisoes
    ajustes = common.e1_settings(cfg)
    ex.controle("N0: protocol.fold_seeds", fold_seeds, [int(s) for s in n0["fold_seeds"]], fonte="configs/base.yaml")
    for chave in ("delta_eer_pp", "n_boot", "ci_level", "bootstrap_seed"):
        ex.controle(f"N0: e1.{chave}", float(ajustes[chave]), float(n0[chave]), fonte="configs/base.yaml")
    ex.controle("N0: e1.nan_policy", str(ajustes["nan_policy"]), str(n0["nan_policy"]), fonte="configs/base.yaml")
    ex.controle("N0: e1.fmr_targets", [float(t) for t in ajustes["fmr_targets"]],
                [float(t) for t in n0["fmr_targets"]], fonte="configs/base.yaml")
    semente = int(ajustes["bootstrap_seed"])
    ex.controle("N0: fold_bootstrap_seeds", fold_bootstrap_seeds(semente, total),
                [int(s) for s in n0["fold_bootstrap_seeds"]])
    ex.controle("N0: sementes conjuntas", repetition_seeds(semente, total + len(BASES))[total:],
                [int(s) for s in n0["sementes_conjuntas"]])
    ex.controle("N0: SHA-256 da especificação", base.conferir_especificacao(cfg, params),
                str(params["especificacao_sha256"]), fonte=str(params["especificacao"]))
    return colisoes


def _controle_n2_n3(ex: Execucao, cfg, params: Mapping[str, Any], fold: int, r: int, meta: Mapping[str, Any],
                    principal: Mapping[str, Any], completo: bool, ambiente: list[dict]) -> None:
    """N2 (procedência de uma réplica) e N3 (ambiente igual ao do principal)."""
    from irisauth.models.train import payload_differences

    nome = variantes_do_bloco(params)[r]
    onde = f"fold {fold}, execução {r}"
    semente = int(params["sementes_treino"][r][fold])
    mult = int(params["multiplicador_de_retomada"])
    segmentos = list(meta.get("segments") or [])
    ex.controle(f"N2: variant, {onde}", meta.get("variant"), nome)
    ex.controle(f"N2: fold, {onde}", meta.get("fold"), fold)
    ex.controle(f"N2: fold_seed, {onde}", meta.get("fold_seed"), layout.fold_seed(cfg, fold))
    ex.controle(f"N2: replica_seed, {onde}", meta.get("replica_seed"), semente)
    ex.controle(f"N2: keras_seed dos segmentos, {onde}", [s.get("keras_seed") for s in segmentos],
                [semente + mult * int(s.get("start_epoch") or 0) for s in segmentos])
    ex.controle(f"N2: o primeiro segmento começa na época 0, {onde}",
                bool(segmentos) and int(segmentos[0].get("start_epoch") or 0) == 0, True)
    diferem = sorted({linha.split(":")[0] for linha in payload_differences(
        principal.get("fingerprint_payload") or {}, meta.get("fingerprint_payload") or {})})
    ex.controle(f"N2: chaves em que a impressão digital difere da do principal, {onde}", diferem,
                ["train.replica_seeds", "variant"])
    if not completo:
        ex.nao_se_aplica(f"N2 (cópia congelada, GPU e perfil) e N3, {onde}", NAO_SE_APLICA_FUMACA)
        return
    ids = sorted({str(s.get("code_id")) for s in segmentos})
    esperado = params.get("codigo_id_do_treino") or ex.codigo_id
    if esperado:
        ex.controle(f"N2: code_id de todos os segmentos, {onde}", ids, [str(esperado)],
                    fonte="codigo_id_do_treino ou IRISAUTH_CODE_ID")
    else:
        ex.nao_se_aplica(f"N2: code_id igual ao da cópia que roda a análise, {onde}",
                         "execução de rascunho fora de cópia congelada e sem codigo_id_do_treino")
        ex.controle(f"N2: um só code_id, não nulo, nos segmentos, {onde}", len(ids) == 1 and ids[0] != "None", True)
    ex.controle(f"N2: device.device, {onde}", (meta.get("device") or {}).get("device"), "gpu")
    ex.controle(f"N2: profile, {onde}", meta.get("profile"), "full")
    ex.controle(f"N2: synthetic_data, {onde}", bool(meta.get("synthetic_data")), False)
    bibliotecas, do_principal = meta.get("libraries") or {}, principal.get("libraries") or {}
    for chave, versao in params["n3_bibliotecas"].items():
        ex.controle(f"N3: {chave}, {onde}", str(bibliotecas.get(chave)), str(do_principal.get(chave)),
                    fonte="model_meta.json do principal")
        ex.controle(f"N3: {chave} igual ao da especificação, {onde}", str(bibliotecas.get(chave)), str(versao))
    if bibliotecas.get("platform") != do_principal.get("platform"):
        ambiente.append({"fold": fold, "execucao": r, "principal": do_principal.get("platform"),
                         "replica": bibliotecas.get("platform")})


def _controle_n8(ex: Execucao, cfg_r, params: Mapping[str, Any], fold: int, r: int, meta: Mapping[str, Any]) -> float:
    """N8: EER de validação recalculado dos embeddings gravados da réplica, a até 3e-4 de ``val_eer``."""
    from irisauth.metrics import biometric
    from irisauth.models.scoring import cosine_pair_scores

    caminho = ex.entrada(layout.embeddings_path(cfg_r, fold, "thousand"))
    with np.load(caminho, allow_pickle=False) as dados:
        ids = [str(i) for i in dados["image_ids"]]
        embeddings = np.asarray(dados["embeddings"], dtype=np.float32)
    pares = ex.pares(layout.thousand_pairset_name("val", fold))
    escores = cosine_pair_scores(embeddings, ids, pares)
    gen, imp = biometric.split_scores(escores, pares.label)
    eer = float(biometric.eer(gen, imp, str(common.e1_settings(cfg_r)["nan_policy"])))
    ex.controle(f"N8: EER de validação recalculado, fold {fold}, execução {r}", eer, float(meta["val_eer"]),
                tolerancia=float(params["tolerancia_val_eer"]), fonte="val_eer de model_meta.json")
    return eer


def _indice(linhas: Sequence[Mapping[str, str]], chaves: Sequence[str]) -> dict[tuple, Mapping[str, str]]:
    return {tuple(linha[c] for c in chaves): linha for linha in linhas}


def _controle_n5(ex: Execucao, cfg_base, params: Mapping[str, Any], folds: Sequence[int], dados: Mapping[int, dict],
                 metas: Mapping[int, Mapping[int, Any]], ci: float) -> None:
    """N5: os números publicados saem de novo, com r = 0, pelo mesmo caminho de cálculo das réplicas."""
    from irisauth.metrics import stats as mstats

    e1 = Path(cfg_base.paths.results) / "e1" / "csv"
    comp = Path(cfg_base.paths.results) / "complementar"
    num = base.numero
    por_fold = _indice([l for l in ex.csv_entrada(e1 / "metricas_por_fold.csv") if l["nan_policy"] == "reject"],
                       ("fold", "dataset", "system", "metric"))
    boot = _indice(ex.csv_entrada(e1 / "bootstrap.csv"), ("scope", "dataset", "analysis", "nan_policy", "group", "metric"))
    ni = _indice(ex.csv_entrada(e1 / "nao_inferioridade.csv"), ("scope", "analysis"))
    replicas = ex.csv_entrada(e1 / "bootstrap_replicas_diferenca_eer.csv")
    treino = _indice(ex.csv_entrada(e1 / "treino_por_fold.csv"), ("fold",))
    interp = _indice([l for l in ex.csv_entrada(comp / "e1_alcance" / "interpolacao_reject_omit.csv")
                      if float(l["r"]) == 1.0], ("escopo",))
    limiar = _indice(ex.csv_entrada(comp / "e1_alcance" / "limiar_a_priori.csv"),
                     ("sistema", "linha", "politica", "chave", "escopo"))
    pasta_var = comp / "e1_sensores_modelos" / "variancia_modelos"
    disp_t = _indice(ex.csv_entrada(pasta_var / "dispersao_thousand.csv"), ("sistema", "base", "metrica"))
    disp_m = _indice(ex.csv_entrada(pasta_var / "dispersao_entre_modelos.csv"), ("sistema", "base", "metrica"))

    def campos(nome: str, est: Any, linha: Mapping[str, str], fonte: str) -> None:
        for campo, valor in (("estimate", est.estimate), ("ci_low", est.ci_low), ("ci_high", est.ci_high),
                             ("std_error", est.std_error)):
            ex.controle(f"N5: {nome}, {campo}", valor, num(linha[campo]), fonte=fonte)

    for b in BASES:
        analise = "independent" if b == "thousand" else "joint"
        for k in folds:
            for m in METRICAS:
                est = dados[k]["bases"][b]["a"][0][m]
                ex.controle(f"N5: L1, {m} de A, {b}, fold {k}", est.estimate,
                            num(por_fold[(str(k), b, "cnn", m)]["value"]), fonte="metricas_por_fold.csv")
                campos(f"L1, {m} de A, {b}, fold {k}", est, boot[(f"fold{k}", b, analise, "reject", "a", m)],
                       "bootstrap.csv")
            campos(f"L4 reject, {b}, fold {k}", dados[k]["bases"][b]["ab"]["reject"][0]["diff"],
                   boot[(f"fold{k}", b, analise, "reject", "diff", "eer")], "bootstrap.csv")
        ag = agregar([dados[k]["bases"][b]["ab"]["reject"][0]["diff"] for k in folds], ci)
        campos(f"L4 reject, {b}, agregado", ag, boot[("aggregate", b, analise, "reject", "diff", "eer")], "bootstrap.csv")
        if b == "thousand":
            ex.controle("N5: réplicas agregadas da diferença de EER (reject) iguais às publicadas",
                        float(np.max(np.abs(ag.samples - np.array([num(l["aggregate_independent"]) for l in replicas])))),
                        0.0, fonte="bootstrap_replicas_diferenca_eer.csv")
    for leitura, analise in (("reject", "independent"), ("comum", "common")):
        escopos = [(f"fold{k}", dados[k]["bases"]["thousand"]["ab"][leitura][0]) for k in folds]
        ests = [entrada["diff"] for _, entrada in escopos]
        ag = agregar(ests, ci)
        escopos.append(("aggregate", {
            "diff": ag, "eer_a": float(np.array([e["eer_a"] for _, e in escopos]).mean()),
            "eer_b": float(np.array([e["eer_b"] for _, e in escopos]).mean())}))
        for escopo, entrada in escopos:
            linha, est = ni[(escopo, analise)], entrada["diff"]
            for campo, valor in (("eer_a", entrada["eer_a"]), ("eer_b", entrada["eer_b"]),
                                 ("diff_pp", 100 * est.estimate), ("ci_low_pp", 100 * est.ci_low),
                                 ("ci_high_pp", 100 * est.ci_high)):
                ex.controle(f"N5: L4 {leitura}, {escopo}, {campo}", valor, num(linha[campo]),
                            fonte="nao_inferioridade.csv")
        if leitura == "comum":
            campos("L4 comum, agregado", ag, boot[("aggregate", "thousand", "common", "omit", "diff", "eer")],
                   "bootstrap.csv")
    for k in folds:
        coluna = np.array([num(l[f"fold{k}_independent"]) for l in replicas])
        est = dados[k]["bases"]["thousand"]["ab"]["reject"][0]["diff"]
        ex.controle(f"N5: réplicas da diferença de EER (reject) do fold {k} iguais às publicadas",
                    float(np.max(np.abs(est.samples - coluna))), 0.0, fonte="bootstrap_replicas_diferenca_eer.csv")
    tol = float(params["tolerancia_omit"])
    omit = [(f"fold{k}", dados[k]["bases"]["thousand"]["ab"]["omit"][0]) for k in folds]
    omit.append(("agregado", {"diff": agregar([e["diff"] for _, e in omit], ci),
                              "eer_a": float(np.array([e["eer_a"] for _, e in omit]).mean()),
                              "eer_b": float(np.array([e["eer_b"] for _, e in omit]).mean())}))
    for escopo, entrada in omit:
        linha, est = interp[(escopo,)], entrada["diff"]
        for campo, valor in (("eer_a", entrada["eer_a"]), ("eer_b_r", entrada["eer_b"]), ("d", est.estimate),
                             ("ic_inferior", est.ci_low), ("ic_superior", est.ci_high)):
            ex.controle(f"N5: L4 omit, {escopo}, {campo}", valor, num(linha[campo]), tolerancia=tol,
                        fonte="interpolacao_reject_omit.csv, linhas r = 1")
    for b, tabela in (("thousand", disp_t), ("interval", disp_m), ("lamp", disp_m)):
        ests = [dados[k]["bases"][b]["a"][0]["eer"] for k in folds]
        linha = tabela[("cnn", b, "eer")]
        ex.controle(f"N5: L2, desvio do EER de A entre os modelos principais, {b}",
                    mstats.summarize([e.estimate for e in ests])["std"], num(linha["dp"]),
                    fonte="dispersao_thousand.csv e dispersao_entre_modelos.csv")
        if b == "thousand":
            ex.controle("N5: L2, erro padrão médio do EER de A, thousand",
                        float(np.asarray([e.std_error for e in ests], dtype=np.float64).mean()),
                        num(linha["ep_medio"]), fonte="dispersao_thousand.csv")
    for k in folds:
        meta, linha = metas[k][0], treino[(str(k),)]
        for campo in ("best_epoch", "epochs_run"):
            ex.controle(f"N5: L5, {campo}, fold {k}", int(meta[campo]), int(linha[campo]), fonte="treino_por_fold.csv")
        ex.controle(f"N5: L5, stop_reason, fold {k}", str(meta["stop_reason"]), linha["stop_reason"],
                    fonte="treino_por_fold.csv")
        ex.controle(f"N5: L5, val_eer, fold {k}", float(meta["val_eer"]), num(linha["val_eer"]),
                    fonte="treino_por_fold.csv")
        for chave, valores in dados[k]["limiares"][0].items():
            publicado = limiar[("cnn", "L1", "reject", chave, f"fold{k}")]
            for campo in ("limiar", "fmr_teste", "fnmr_teste"):
                ex.controle(f"N5: L5, {campo} do limiar {chave}, fold {k}", valores[campo], num(publicado[campo]),
                            fonte="limiar_a_priori.csv")


def _controle_n6(ex: Execucao, cfg, cfg_base, params: Mapping[str, Any], folds: Sequence[int],
                 dados: Mapping[int, dict], sementes: Mapping[str, Any], ci: float) -> None:
    """N6: a construção "variante menos principal" (L3) reproduz as diferenças publicadas da ResNet50 e das ablações."""
    from irisauth.metrics.bootstrap import bootstrap_metrics

    e1 = Path(cfg_base.paths.results) / "e1" / "csv"
    num = base.numero
    var = _indice([l for l in ex.csv_entrada(e1 / "exploratorio_variantes_bootstrap.csv")
                   if l["dataset"] == "thousand" and l["comparison"] == "vs_cnn" and l["group"] == "diff"
                   and l["metric"] == "eer"], ("variant", "scope"))
    abl = _indice([l for l in ex.csv_entrada(e1 / "exploratorio_ablacoes.csv")
                   if l["set"] == "test" and l["metric"] == "eer" and l["nan_policy"] == "reject"],
                  ("ablation", "system"))
    n_boot = int(common.e1_settings(cfg)["n_boot"])

    def variante_menos_principal(nome: str, k: int):
        pairset = _pairset_do_fold("thousand", k)
        pares = ex.pares(pairset)
        caminho = Path(cfg.paths.artifacts) / "e1_variantes" / nome / layout.rep_tag(k) / f"scores_{nome}_{pairset}.npz"
        escores, _ = ex.escores_de(caminho)
        proprio = bootstrap_metrics(escores, pares.label, pares.subj_a, pares.subj_b, metrics=("eer",), n_boot=n_boot,
                                    seed=sementes["fold"][k], ci_level=ci, nan_policy="reject",
                                    n_subjects=len(pares.subjects))
        return diferenca(proprio["eer"], dados[k]["bases"]["thousand"]["a"][0]["eer"], ci)

    ag = agregar([variante_menos_principal("resnet50", k) for k in folds], ci)
    linha = var[("resnet50", "aggregate")]
    for campo, valor in (("estimate", ag.estimate), ("ci_low", ag.ci_low), ("ci_high", ag.ci_high),
                         ("std_error", ag.std_error)):
        ex.controle(f"N6: resnet50 − cnn, EER, thousand, agregado, {campo}", valor, num(linha[campo]),
                    fonte="exploratorio_variantes_bootstrap.csv")
    for nome in params["n6_publicados"]["ablacoes_fold0"]:
        est = variante_menos_principal(nome, 0)
        linha = abl[(nome, f"{nome} − cnn")]
        for campo, valor in (("value", est.estimate), ("ci_low", est.ci_low), ("ci_high", est.ci_high)):
            ex.controle(f"N6: {nome} − cnn, EER, thousand, fold 0, {campo}", valor, num(linha[campo]),
                        fonte="exploratorio_ablacoes.csv")
        ex.controle(f"N6: {nome} − cnn, EER, thousand, fold 0, std_error", est.std_error,
                    num(var[(nome, "fold0")]["std_error"]), fonte="exploratorio_variantes_bootstrap.csv")


# ============================================================================
# Análise de uma etapa
# ============================================================================

def _ler_meta(ex: Execucao, cfg_r, fold: int) -> dict | None:
    caminho = layout.e1_dir(cfg_r, fold) / "model_meta.json"
    return ex.json_entrada(caminho) if caminho.is_file() else None


def _linha_de_treino(ex: Execucao, cfg, cfg_r, params: Mapping[str, Any], fold: int, r: int, meta: Mapping | None,
                     concluido: bool, motivo: str) -> dict:
    """Linha de ``treinos.csv`` (leitura L5 e seção 4.5)."""
    variante = None if r == 0 else variantes_do_bloco(params)[r]
    linha: dict = {
        "fold": fold, "fold_rotulo": base.rotulo_fold(fold), "execucao": r, "variante": variante or "",
        "pasta": ex._relativo(layout.e1_dir(cfg_r, fold)) if cfg_r is not None else "",
        "concluido": bool(concluido), "motivo_se_nao": motivo, "semente_fold": layout.fold_seed(cfg, fold),
        "semente_treino": layout.fold_seed(cfg, fold) if r == 0 else int(params["sementes_treino"][r][fold]),
    }
    if meta is None:
        return linha
    conv = {"g1": "", "g2": "", "g3": ""}
    historico = layout.e1_dir(cfg_r, fold) / "history.csv"
    if historico.is_file():
        conv = criterios_de_convergencia(ex.csv_entrada(historico), int(params["convergencia"]["w"]),
                                         float(params["convergencia"]["r0"]))
    limiares = meta.get("thresholds") or {}
    linha.update({
        "keras_seed_dos_segmentos": "; ".join(str(s.get("keras_seed")) for s in meta.get("segments") or []),
        "fingerprint": meta.get("fingerprint"),
        "code_id": "; ".join(sorted({str(s.get("code_id")) for s in meta.get("segments") or []})) or meta.get("code_id"),
        "stop_reason": meta.get("stop_reason"), "epochs_run": meta.get("epochs_run"),
        "epochs_max": meta.get("epochs_max"), "best_epoch": meta.get("best_epoch"),
        "n_extensoes": len(meta.get("extensions") or []),
        "resumed_at_epochs": "; ".join(str(e) for e in meta.get("resumed_at_epochs") or []),
        "n_reducoes_lr": len(meta.get("lr_reductions") or []),
        "final_learning_rate": meta.get("final_learning_rate"), "val_eer": meta.get("val_eer"),
        "limiar_eer": limiares.get("eer"), "limiar_fmr_0.01": limiares.get("fmr_0.01"),
        "limiar_fmr_0.001": limiares.get("fmr_0.001"), "train_seconds": meta.get("train_seconds"),
        "seconds_per_epoch_train_mean": meta.get("seconds_per_epoch_train_mean"), **conv,
        "suspensao_registrada": _suspensao_registrada(cfg, variante, meta),
        "model_sha256": meta.get("model_sha256"), "finished_at": meta.get("finished_at"),
    })
    return linha


COLUNAS_TREINOS = [
    "fold", "fold_rotulo", "execucao", "variante", "pasta", "concluido", "motivo_se_nao", "semente_fold",
    "semente_treino", "keras_seed_dos_segmentos", "fingerprint", "code_id", "stop_reason", "epochs_run", "epochs_max",
    "best_epoch", "n_extensoes", "resumed_at_epochs", "n_reducoes_lr", "final_learning_rate", "val_eer", "limiar_eer",
    "limiar_fmr_0.01", "limiar_fmr_0.001", "train_seconds", "seconds_per_epoch_train_mean", "g1", "g2", "g3",
    "suspensao_registrada", "model_sha256", "finished_at",
]


def analisar(ex: Execucao, cfg, params: Mapping[str, Any], etapa: int) -> dict:
    """Roda os controles e calcula tudo de uma etapa em memória. Não grava nenhuma tabela."""
    completo, sintetico = bool(ex.perfil["is_result"]), bool(ex.perfil["synthetic"])
    folds = layout.folds(cfg)
    ajustes = common.e1_settings(cfg)
    ci, delta = float(ajustes["ci_level"]), float(params["delta"])
    execucoes = execucoes_da_etapa(etapa)
    cfg_base = perfil_de_base(cfg)

    colisoes = _controle_n0(ex, cfg, params, completo)
    if completo:
        neutras = conferir_neutralidade(cfg, params)
        ex.controle("N1: impressões digitais dos modelos já treinados que conferem", len(neutras),
                    len(params["n1_impressoes_digitais"]), fonte="especificação, seção 5")
        from irisauth.models.variants import available_variants

        ex.controle("N9: variantes descobertas no perfil completo", sorted(available_variants(cfg_base.config_path)),
                    sorted(params["variantes_antigas"]))
        for nome in variantes_do_bloco(params).values():
            ex.controle(f"N9: não existe {nome} nos resultados do perfil completo",
                        (Path(cfg_base.paths.results) / "e1_variantes" / nome).exists(), False)
        if ex.oficial:
            _conferir_linha_de_base(ex, cfg, params, "início da etapa")
        else:
            ex.nao_se_aplica("N9: linha de base", "execução de rascunho: a linha de base só é conferida na saída oficial")
    else:
        ex.nao_se_aplica("N1 e N9", NAO_SE_APLICA_FUMACA)

    # ---- execuções concluídas por fold (seção 4.5) e tabela de treinos
    cfgs = {r: config_da_execucao(cfg, params, r) for r in execucoes}
    prazo = instante(params["prazo_de_conclusao"])
    metas: dict[int, dict[int, dict]] = {k: {} for k in folds}
    concluidas: dict[int, list[int]] = {k: [] for k in folds}
    treinos, ambiente = [], []
    for k in folds:
        for r in execucoes:
            if cfgs[r] is None:
                treinos.append(_linha_de_treino(ex, cfg, None, params, k, r, None, False,
                                                "variante sem arquivo de configuração neste perfil"))
                continue
            meta = _ler_meta(ex, cfgs[r], k)
            if r == 0:
                if meta is None:
                    raise ErroExtensao(f"modelo principal do fold {k} não encontrado em {layout.e1_dir(cfg, k)}")
                ok, motivo = True, ""
            else:
                ok, motivo = situacao_do_treino(meta, prazo, int(params["epocas_maximas"]), sintetico)
            treinos.append(_linha_de_treino(ex, cfg, cfgs[r], params, k, r, meta, ok, motivo))
            if ok:
                metas[k][r] = meta
                concluidas[k].append(r)
    if not any(r != 0 for k in folds for r in concluidas[k]):
        raise ErroExtensao("nenhuma réplica de treino concluída: não há o que analisar nesta etapa")
    for k in folds:
        for r in concluidas[k]:
            if r != 0:
                _controle_n2_n3(ex, cfg, params, k, r, metas[k][r], metas[k][0], completo, ambiente)
    if completo:
        codigos = sorted({str(s.get("code_id")) for k in folds for r in concluidas[k] if r != 0
                          for s in metas[k][r].get("segments") or []})
        ex.controle("N2: o mesmo code_id em todas as réplicas", len(codigos), 1)

    # ---- bootstraps por fold (L1 e L4), com os controles N4 e N7, e o controle N8
    sementes = sementes_do_bootstrap(cfg)
    memoria: dict = {}
    dados = {k: calcular_fold(ex, cfgs, k, concluidas[k], metas[k], sementes, memoria) for k in folds}
    val_recalculado = {(k, r): _controle_n8(ex, cfgs[r], params, k, r, metas[k][r])
                       for k in folds for r in concluidas[k] if r != 0}
    if completo:
        _controle_n5(ex, cfg_base, params, folds, dados, metas, ci)
        _controle_n6(ex, cfg, cfg_base, params, folds, dados, sementes, ci)
    else:
        ex.nao_se_aplica("N5 e N6", NAO_SE_APLICA_FUMACA)

    resultado = {
        "etapa": int(etapa), "folds": list(folds), "execucoes": list(execucoes), "concluidas": concluidas,
        "metas": metas, "dados": dados, "treinos": treinos, "ambiente_diferente": ambiente, "colisoes": colisoes,
        "sementes_bootstrap": sementes, "ci": ci, "delta": delta, "val_recalculado": val_recalculado,
        "ajustes": {"n_boot": int(ajustes["n_boot"]), "ci_level": ci, "nan_policy": str(ajustes["nan_policy"])},
    }
    resultado.update(montar_tabelas(cfg, params, resultado))
    resultado["frases"] = montar_frases(params, resultado, _nao_convergentes(cfg, params))
    if completo and ex.oficial:
        _conferir_linha_de_base(ex, cfg, params, "fim da etapa")
    return resultado


# ============================================================================
# Tabelas (leituras L1 a L7)
# ============================================================================

def _completa(r: int, concluidas: Mapping[int, Sequence[int]], folds: Sequence[int]) -> bool:
    return all(r in concluidas[k] for k in folds)


def montar_tabelas(cfg, params: Mapping[str, Any], R: Mapping[str, Any]) -> dict:
    """Monta as linhas de todas as tabelas da seção 6 da especificação a partir dos bootstraps por fold."""
    from irisauth.metrics import stats as mstats

    folds, execucoes, concl, dados = R["folds"], R["execucoes"], R["concluidas"], R["dados"]
    ci, delta, etapa = R["ci"], R["delta"], R["etapa"]
    total = layout.n_folds(cfg)
    variantes = variantes_do_bloco(params)
    mult_indice = int(params["multiplicador_do_indice"])
    rot = base.rotulo_fold

    sementes = []
    for r in (0, *sorted(variantes)):
        for k in range(total):
            sementes.append({
                "execucao": r, "fold": k, "fold_rotulo": rot(k),
                "indice_seedsequence": "" if r == 0 else mult_indice * r + k,
                "semente_treino": layout.fold_seed(cfg, k) if r == 0 else int(params["sementes_treino"][r][k]),
                "semente_fold": layout.fold_seed(cfg, k),
                "regra": "semente do fold (protocol.fold_seeds)" if r == 0 else REGRA_DAS_SEMENTES,
            })

    # ---- L1
    theta = {b: {m: {k: {r: dados[k]["bases"][b]["a"][r][m] for r in concl[k]} for k in folds} for m in METRICAS}
             for b in BASES}
    metricas = []
    for b in BASES:
        for k in folds:
            reg = dados[k]["bases"][b]
            for r in concl[k]:
                for m in METRICAS:
                    est = theta[b][m][k][r]
                    metricas.append({
                        "base": b, "pairset": reg["pairset"], "fold": k, "execucao": r, "metrica": m,
                        "valor": est.estimate, "ic_baixo": est.ci_low, "ic_alto": est.ci_high,
                        "erro_padrao": est.std_error, "n_boot": est.n_boot, "n_validas": est.n_valid,
                        "semente_bootstrap": reg["semente"], "n_genuinos": reg["n_genuinos"],
                        "n_impostores": reg["n_impostores"], "n_nan": reg["n_nan"][r],
                    })

    # ---- L3: diferença entre duas execuções do mesmo fold, com as mesmas multiplicidades
    pares_de_execucoes = [(0, 1)] + ([(0, 2), (1, 2)] if 2 in execucoes else [])
    entre_execucoes: dict = {b: {m: {} for m in METRICAS} for b in BASES}
    ep_delta: dict = {b: {m: {k: {} for k in folds} for m in METRICAS} for b in BASES}
    replica_menos = []
    for b in BASES:
        for m in METRICAS:
            for ra, rb in pares_de_execucoes:
                por_fold = {k: diferenca(theta[b][m][k][rb], theta[b][m][k][ra], ci)
                            for k in folds if ra in concl[k] and rb in concl[k]}
                entre_execucoes[b][m][(ra, rb)] = por_fold
                nome = f"r{rb}_menos_r{ra}"
                for k, est in por_fold.items():
                    ep_delta[b][m][k][(ra, rb)] = est.std_error
                    replica_menos.append({
                        "base": b, "metrica": m, "escopo": f"fold{k}", "comparacao": nome, "diferenca": est.estimate,
                        "ic_baixo": est.ci_low, "ic_alto": est.ci_high, "erro_padrao": est.std_error,
                        "ic_exclui_zero": bool(est.ci_low > 0 or est.ci_high < 0), "n_folds": 1,
                    })
                if por_fold:
                    ag = agregar([por_fold[k] for k in sorted(por_fold)], ci)
                    replica_menos.append({
                        "base": b, "metrica": m, "escopo": "agregado", "comparacao": nome, "diferenca": ag.estimate,
                        "ic_baixo": ag.ci_low, "ic_alto": ag.ci_high, "erro_padrao": ag.std_error,
                        "ic_exclui_zero": bool(ag.ci_low > 0 or ag.ci_high < 0), "n_folds": len(por_fold),
                    })

    # ---- L2
    disp: dict = {b: {} for b in BASES}
    disp_por_fold, disp_resumo = [], []
    limites_rho = params["faixas_da_razao"]
    for b in BASES:
        for m in METRICAS:
            x = {k: {r: theta[b][m][k][r].estimate for r in concl[k]} for k in folds}
            ep_medio = float(np.asarray([theta[b][m][k][0].std_error for k in folds], dtype=np.float64).mean())
            entre_folds = {r: (mstats.summarize([x[k][r] for k in folds])["std"] if _completa(r, concl, folds) else NAN)
                           for r in (0, 1, 2)}
            conjuntos = {"todas": None}
            if etapa == 2:
                conjuntos["so_replicas"] = (1, 2)
            disp[b][m] = {}
            for nome, quais in conjuntos.items():
                d = dispersao_entre_treinos(x, quais)
                nu = d["graus_de_liberdade"]
                fator_baixo, fator_alto = fatores_da_faixa(nu)
                pares = {k: {par: ep for par, ep in ep_delta[b][m][k].items() if quais is None or set(par) <= set(quais)}
                         for k in folds}
                s_am = parcela_amostral(pares)
                d.update({
                    "fator_baixo": fator_baixo, "fator_alto": fator_alto, "parcela_amostral": s_am,
                    "componente_de_treino_descontada": componente_descontada(d["desvio_combinado"], s_am),
                    "erro_padrao_bootstrap_medio_r0": ep_medio, "desvio_entre_folds": entre_folds,
                    "razao": d["desvio_combinado"] / ep_medio if ep_medio > 0 and nu > 0 else NAN,
                })
                d["faixa"] = faixa_da_razao(d["razao"], limites_rho)
                disp[b][m][nome] = d
                principal = nome == "todas"
                disp_resumo.append({
                    "base": b, "metrica": m, "conjunto": nome, "graus_de_liberdade": nu,
                    "desvio_combinado": d["desvio_combinado"], "fator_baixo": fator_baixo, "fator_alto": fator_alto,
                    "parcela_amostral": s_am, "componente_de_treino_descontada": d["componente_de_treino_descontada"],
                    "desvio_min_fold": d["desvio_min_fold"], "desvio_max_fold": d["desvio_max_fold"],
                    "desvio_entre_folds_r0": entre_folds[0] if principal else NAN,
                    "desvio_entre_folds_r1": entre_folds[1], "desvio_entre_folds_r2": entre_folds[2],
                    "desvio_das_medias": d["desvio_das_medias"], "componente_entre_folds": d["componente_entre_folds"],
                    "erro_padrao_bootstrap_medio_r0": ep_medio, "razao": d["razao"], "faixa": d["faixa"],
                    "n_folds_principal_menor": d["n_folds_principal_menor"] if principal else "",
                    "n_folds_principal_maior": d["n_folds_principal_maior"] if principal else "",
                })
            for k, f in disp[b][m]["todas"]["por_fold"].items():
                disp_por_fold.append({
                    "base": b, "metrica": m, "fold": k, "n_execucoes": f["n"],
                    **{f"valor_r{r}": f["valores"].get(r, NAN) for r in (0, 1, 2)},
                    "media": f["media"], "desvio": f["desvio"], "amplitude": f["amplitude"],
                    "posto_do_principal": f["posto_do_principal"] if f["posto_do_principal"] is not None else "",
                })

    # ---- L4
    ab: dict = {b: {l: {k: dict(dados[k]["bases"][b]["ab"][l]) for k in folds} for l in LEITURAS} for b in BASES}
    conjuntos_ab: dict = {b: {l: {} for l in LEITURAS} for b in BASES}
    incompletos = {r: [k for k in folds if r not in concl[k]] for r in execucoes if not _completa(r, concl, folds)}
    por_conjunto, comb, comb_resumo = [], {}, []
    for b in BASES:
        for l in (LEITURAS if b == "thousand" else ("reject",)):
            for k in folds:
                for r in concl[k]:
                    e = ab[b][l][k][r]
                    est = e["diff"]
                    por_conjunto.append({
                        "base": b, "leitura": l, "escopo": f"fold{k}", "conjunto": f"r{r}", "eer_a": e["eer_a"],
                        "eer_b": e["eer_b"], "diferenca": est.estimate, "ic_baixo": est.ci_low, "ic_alto": est.ci_high,
                        "erro_padrao": est.std_error, "posicao_zero": posicao(est.ci_low, est.ci_high, 0.0),
                        "posicao_delta": posicao(est.ci_low, est.ci_high, delta),
                        "n_genuinos_usados": e["n_genuinos_usados"], "n_impostores_usados": e["n_impostores_usados"],
                    })
            for r in execucoes:
                if not _completa(r, concl, folds):
                    continue
                entradas = [ab[b][l][k][r] for k in folds]
                ag = agregar([e["diff"] for e in entradas], ci)
                soma = (lambda campo: sum(e[campo] for e in entradas) if b == "thousand" else entradas[0][campo])
                conjuntos_ab[b][l][r] = {
                    "diff": ag, "eer_a": float(np.array([e["eer_a"] for e in entradas]).mean()),
                    "eer_b": float(np.array([e["eer_b"] for e in entradas]).mean()),
                }
                por_conjunto.append({
                    "base": b, "leitura": l, "escopo": "agregado", "conjunto": f"r{r}",
                    "eer_a": conjuntos_ab[b][l][r]["eer_a"], "eer_b": conjuntos_ab[b][l][r]["eer_b"],
                    "diferenca": ag.estimate, "ic_baixo": ag.ci_low, "ic_alto": ag.ci_high, "erro_padrao": ag.std_error,
                    "posicao_zero": posicao(ag.ci_low, ag.ci_high, 0.0),
                    "posicao_delta": posicao(ag.ci_low, ag.ci_high, delta),
                    "n_genuinos_usados": soma("n_genuinos_usados"), "n_impostores_usados": soma("n_impostores_usados"),
                })
    for l in LEITURAS:
        d = {k: {r: ab["thousand"][l][k][r]["diff"] for r in concl[k]} for k in folds}
        comb[l] = combinacoes_de_treinos(d, ci, delta)
        registrado = conjuntos_ab["thousand"][l][0]["diff"]
        marcas = (posicao(registrado.ci_low, registrado.ci_high, 0.0), posicao(registrado.ci_low, registrado.ci_high, delta))
        comb_resumo.append({
            "leitura": l, "n_combinacoes": len(comb[l]),
            "diferenca_min": min(c["diferenca"] for c in comb[l]), "diferenca_max": max(c["diferenca"] for c in comb[l]),
            "ic_baixo_min": min(c["ic_baixo"] for c in comb[l]), "ic_baixo_max": max(c["ic_baixo"] for c in comb[l]),
            "ic_alto_min": min(c["ic_alto"] for c in comb[l]), "ic_alto_max": max(c["ic_alto"] for c in comb[l]),
            "posicao_zero_registrada": marcas[0], "posicao_delta_registrada": marcas[1],
            "n_com_as_mesmas_marcas": sum(1 for c in comb[l] if (c["posicao_zero"], c["posicao_delta"]) == marcas),
        })

    # ---- L5
    limiares = []
    for k in folds:
        for r in concl[k]:
            teste_menos_val = theta["thousand"]["eer"][k][r].estimate - float(R["metas"][k][r]["val_eer"])
            for chave, v in dados[k]["limiares"].get(r, {}).items():
                limiares.append({"fold": k, "execucao": r, "chave": chave, "limiar": v["limiar"],
                                 "fmr_teste": v["fmr_teste"], "fnmr_teste": v["fnmr_teste"],
                                 "eer_teste_menos_validacao": teste_menos_val})

    # ---- L6
    somado = []

    def linha_somado(b: str, grandeza: str, leitura: str, metrica: str, escopo: str, est0: Any, s_t: float, nu: int,
                     n_f: int) -> None:
        s = intervalo_somado(est0.estimate, est0.std_error, s_t, nu, n_f)
        linha = {
            "base": b, "grandeza": grandeza, "leitura": leitura, "metrica": metrica, "escopo": escopo,
            "estimativa_r0": est0.estimate, "ic_baixo_registrado": est0.ci_low, "ic_alto_registrado": est0.ci_high,
            "erro_padrao_bootstrap": est0.std_error, "desvio_entre_treinos": s_t, "graus_de_liberdade": nu,
            "n_folds_na_media": n_f, **s,
        }
        if grandeza == "a_menos_b":
            linha.update({
                "posicao_zero_registrado": posicao(est0.ci_low, est0.ci_high, 0.0),
                "posicao_delta_registrado": posicao(est0.ci_low, est0.ci_high, delta),
                "posicao_zero_somado": posicao(s["ic_baixo_somado"], s["ic_alto_somado"], 0.0),
                "posicao_delta_somado": posicao(s["ic_baixo_somado"], s["ic_alto_somado"], delta),
            })
        somado.append(linha)

    disp_ab: dict = {b: {} for b in BASES}
    for b in BASES:
        for l in (LEITURAS if b == "thousand" else ("reject",)):
            d = dispersao_entre_treinos({k: {r: ab[b][l][k][r]["diff"].estimate for r in concl[k]} for k in folds})
            disp_ab[b][l] = d
            s_t, nu = d["desvio_combinado"], d["graus_de_liberdade"]
            if b == "thousand":
                for k in folds:
                    linha_somado(b, "a_menos_b", l, "eer", f"fold{k}", ab[b][l][k][0]["diff"], s_t, nu, 1)
            linha_somado(b, "a_menos_b", l, "eer", "agregado", conjuntos_ab[b][l][0]["diff"], s_t, nu, len(folds))
        for m in (METRICAS if b == "thousand" else ("eer",)):
            d = disp[b][m]["todas"]
            linha_somado(b, "a", "", m, "agregado", agregar([theta[b][m][k][0] for k in folds], ci),
                         d["desvio_combinado"], d["graus_de_liberdade"], len(folds))

    # ---- L7
    s_w = disp["thousand"]["eer"]["todas"]["desvio_combinado"]
    n_f = len(folds)
    limites_regua = params["faixas_da_regua"]
    pub = params["n6_publicados"]
    e1, e2 = s_w / math.sqrt(n_f), math.sqrt(2.0) * s_w / math.sqrt(n_f)
    rn = pub["resnet50_agregado"]
    escala_somada = math.sqrt(float(rn["erro_padrao"]) ** 2 + e2 ** 2) if math.isfinite(e2) else NAN
    razao = abs(float(rn["diferenca"])) / escala_somada if escala_somada and math.isfinite(escala_somada) else NAN
    regua = [{
        "item": "L7.1", "diferenca": "resnet50 − cnn", "base": "thousand, agregado", "delta": float(rn["diferenca"]),
        "erro_padrao_condicional": float(rn["erro_padrao"]), "escala_do_treino": e2,
        "suposicao": "mesma variação entre treinos na ResNet50, que não foi medida", "escala_somada": escala_somada,
        "razao": razao, "escala_so_cnn": e1,
        "faixa": "indefinida" if not math.isfinite(razao) else (
            f"razão <= {float(limites_regua[1]):g}" if razao <= float(limites_regua[1]) else f"razão > {float(limites_regua[1]):g}"),
    }]
    for i, (nome, valores) in enumerate(pub["ablacoes_fold0"].items(), start=2):
        escala = math.sqrt(2.0) * s_w
        razao = abs(float(valores["diferenca"])) / escala if escala and math.isfinite(escala) else NAN
        regua.append({
            "item": f"L7.{i}", "diferenca": f"{nome} − cnn", "base": "thousand, fold 0", "delta": float(valores["diferenca"]),
            "erro_padrao_condicional": float(valores["erro_padrao"]), "escala_do_treino": escala,
            "suposicao": "um treino por braço, com a mesma variação entre treinos nos dois braços",
            "escala_somada": math.sqrt(float(valores["erro_padrao"]) ** 2 + escala ** 2) if math.isfinite(escala) else NAN,
            "razao": razao, "faixa": faixa_da_razao(razao, limites_regua),
        })

    return {
        "tab_sementes": sementes, "tab_metricas": metricas, "tab_replica_menos": replica_menos,
        "tab_disp_por_fold": disp_por_fold, "tab_disp_resumo": disp_resumo, "tab_por_conjunto": por_conjunto,
        "tab_combinacoes": comb, "tab_combinacoes_resumo": comb_resumo, "tab_limiares": limiares,
        "tab_somado": somado, "tab_regua": regua, "theta": theta, "dispersao": disp, "dispersao_ab": disp_ab,
        "entre_execucoes": entre_execucoes, "ab": ab, "conjuntos_ab": conjuntos_ab, "incompletos": incompletos,
    }


# ============================================================================
# Frases da leitura fixada de antemão (seção 7 da especificação)
# ============================================================================

def _pp(valor: Any, casas: int = 2) -> str:
    """Fração escrita em pontos percentuais (ou em %), com vírgula decimal."""
    if valor is None or not math.isfinite(float(valor)):
        return "n/d"
    return f"{100 * float(valor):.{casas}f}".replace(".", ",")


def _num(valor: Any, casas: int = 2) -> str:
    if valor is None or not math.isfinite(float(valor)):
        return "n/d"
    return f"{float(valor):.{casas}f}".replace(".", ",")


def _ic(baixo: float, alto: float) -> str:
    return f"[{_pp(baixo)}; {_pp(alto)}]"


def _nao_convergentes(cfg, params: Mapping[str, Any]) -> dict[tuple[int, int], int]:
    """``{(execução, fold): n}``: vezes em que os logs de lançamento registram perda não finita em cada treino."""
    import re

    contagem: dict[tuple[int, int], int] = {}
    marca = re.compile(r"(?:treino novo: fold|retomando o treino do fold) (\d+) ")
    for r, nome in variantes_do_bloco(params).items():
        for arquivo in sorted((Path(cfg.paths.results) / "logs").glob(f"{nome}_treino_*.log")):
            fold = None
            for linha in arquivo.read_text(encoding="utf-8", errors="replace").splitlines():
                achado = marca.search(linha)
                if achado:
                    fold = int(achado.group(1))
                elif "perda não finita" in linha and fold is not None:
                    contagem[(r, fold)] = contagem.get((r, fold), 0) + 1
    return contagem


def montar_frases(params: Mapping[str, Any], R: Mapping[str, Any], nao_convergentes: Mapping | None = None) -> dict:
    """Frases F1 a F9, preenchidas com os números da etapa. As condições usam valores sem arredondamento."""
    folds, etapa, concl, delta = R["folds"], R["etapa"], R["concluidas"], R["delta"]
    rot = base.rotulo_fold
    frases: dict[str, list[str]] = {}

    # ---- F1
    d = R["dispersao"]["thousand"]["eer"]["todas"]
    nu, s_w, ep = d["graus_de_liberdade"], d["desvio_combinado"], d["erro_padrao_bootstrap_medio_r0"]
    ns = sorted({f["n"] for f in d["por_fold"].values()})
    n_txt = str(ns[0]) if len(ns) == 1 else f"{ns[0]} a {ns[-1]}"
    sigma = d["componente_de_treino_descontada"]
    f1 = [
        f"Com {n_txt} treinos por fold ({nu} graus de liberdade), o desvio padrão entre treinos do EER de A no teste "
        f"do Thousand foi de {_pp(s_w)} p.p. (por fold, de {_pp(d['desvio_min_fold'])} a {_pp(d['desvio_max_fold'])} "
        f"p.p.). O desvio entre folds do modelo principal é {_pp(d['desvio_entre_folds'][0])} p.p. e o erro padrão do "
        f"bootstrap de um fold, condicional ao modelo, é {_pp(ep)} p.p. em média. Com {nu} graus de liberdade, o desvio "
        f"verdadeiro pode estar entre {_num(d['fator_baixo'])} e {_num(d['fator_alto'])} vezes o estimado (aproximação "
        "normal). O desvio mede semente e não determinismo da GPU juntos, com a partição e os dados fixos. Ele inclui "
        "também a parte do erro da amostra de teste que não é comum a dois modelos avaliados nos mesmos pares: essa "
        f"parcela, estimada pelo bootstrap da diferença entre dois treinos, é de {_pp(d['parcela_amostral'])} p.p.; "
        f"descontada ela, a componente de treino é de {_pp(sigma)} p.p."
    ]
    if sigma == 0.0:
        f1.append("O desvio medido não passa do que a amostra de teste sozinha produz entre dois modelos. Isso não "
                  f"mostra que a variação entre treinos é nula: com {nu} graus de liberdade, o desenho não a separa do "
                  "erro amostral.")
    if etapa == 2:
        so = R["dispersao"]["thousand"]["eer"]["so_replicas"]
        f1.append("Só com as duas réplicas, que saíram da mesma cópia do código, o desvio foi de "
                  f"{_pp(so['desvio_combinado'])} p.p. ({so['graus_de_liberdade']} graus de liberdade); com o modelo "
                  f"principal incluído, {_pp(s_w)} p.p.")
    rho, (lim_a, lim_b) = d["razao"], params["faixas_da_razao"]
    if rho < float(lim_a):
        f1.append("A variação entre treinos medida é menos da metade do erro padrão condicional de um fold.")
    elif rho <= float(lim_b):
        f1.append("A variação entre treinos medida é da mesma ordem do erro padrão condicional de um fold (razão "
                  f"{_num(rho)}).")
    else:
        f1.append("A variação entre treinos medida é maior que o erro padrão condicional de um fold (razão "
                  f"{_num(rho)}; {_num(sigma / ep if ep > 0 else NAN)} com a componente descontada). Os intervalos "
                  "publicados do E1, condicionais aos cinco modelos, deixam de fora uma incerteza que, medida por s_w, "
                  "é maior do que a que eles contam, e os números de A passam a ser citados com o intervalo somado ao "
                  "lado.")
    frases["F1"] = f1

    # ---- F2
    com_replica = [f for f in d["por_fold"].values() if f["n"] >= 2 and 0 in f["execucoes"]]
    k_folds, a, b_ = len(com_replica), d["n_folds_principal_menor"], d["n_folds_principal_maior"]
    p = float(np.prod([1.0 / f["n"] for f in com_replica])) if com_replica else NAN
    media_r0 = float(np.mean([f["valores"][0] for f in d["por_fold"].values()]))
    f2 = [f"O modelo principal teve o menor EER de teste entre os treinos do fold em {a} de {k_folds} folds e o maior "
          f"em {b_} de {k_folds}. A média do EER sobre todos os treinos (média das médias dos folds) é "
          f"{_pp(d['media_das_medias'])}%, contra {_pp(media_r0)}% dos modelos principais."]
    limite = float(params["limite_da_posicao"])
    p_txt = f"{_pp(p)}%"
    if k_folds and a == k_folds and p < limite:
        f2.append(f"Nos {k_folds} folds com réplica o modelo principal foi o melhor dos treinos do fold; por acaso isso "
                  f"ocorreria com probabilidade de {p_txt}. O EER publicado de A fica abaixo do que a receita produz em "
                  "média. A decisão registrada não muda, e a dissertação relata os dois valores.")
    elif k_folds and b_ == k_folds and p < limite:
        f2.append(f"Nos {k_folds} folds com réplica o modelo principal foi o pior dos treinos do fold; por acaso isso "
                  f"ocorreria com probabilidade de {p_txt}. O EER publicado de A fica acima do que a receita produz em "
                  "média.")
    elif k_folds and (a == k_folds or b_ == k_folds):
        qual = "melhor" if a == k_folds else "pior"
        f2.append(f"Nos {k_folds} folds com réplica o modelo principal foi o {qual} dos treinos do fold; com tão poucos "
                  f"treinos isso ocorreria por acaso com probabilidade de {p_txt}, e não se tira conclusão sobre a "
                  "posição do modelo principal.")
    frases["F2"] = f2

    # ---- F3
    linhas = [l for l in R["tab_replica_menos"] if l["base"] == "thousand" and l["metrica"] == "eer"
              and l["escopo"] != "agregado"]
    contra_principal = [l for l in linhas if l["comparacao"].endswith("_menos_r0")]
    n_comp, c = len(contra_principal), sum(1 for l in contra_principal if l["ic_exclui_zero"])
    f3 = [f"Em {c} de {n_comp} comparações réplica − principal por fold, o intervalo condicional de 95% da diferença de "
          f"EER não contém zero (diferenças de {_pp(min(l['diferenca'] for l in contra_principal))} a "
          f"{_pp(max(l['diferenca'] for l in contra_principal))} p.p.)."]
    if etapa == 2:
        entre = [l for l in linhas if l["comparacao"] == "r2_menos_r1"]
        f3.append("Entre as duas réplicas, que saíram da mesma cópia do código, isso ocorreu em "
                  f"{sum(1 for l in entre if l['ic_exclui_zero'])} de {len(entre)} folds.")
    if c == 0:
        f3.append("Nenhuma diferença entre dois treinos da mesma receita se distinguiu de zero com o intervalo "
                  "condicional.")
    else:
        f3.append(f"Dois treinos da mesma receita diferem, em {c} casos, por mais do que o erro da amostra de teste "
                  "explica. Um intervalo condicional que exclui zero não basta para atribuir uma diferença entre dois "
                  "modelos à receita de treino. Isso vale para as diferenças publicadas do braço ResNet50 e das "
                  "ablações.")
    f3.append(f"São {n_comp} comparações, que não são independentes entre si (as do mesmo fold dividem o modelo "
              "principal e a amostra de teste); mesmo sem diferença real, cerca de uma em vinte excluiria zero por "
              "acaso.")
    frases["F3"] = f3

    # ---- F4
    f4 = []
    nome_ref = {"posicao_zero": "zero", "posicao_delta": "δ"}
    for resumo in R["tab_combinacoes_resumo"]:
        l = resumo["leitura"]
        conj = R["conjuntos_ab"]["thousand"][l]
        partes = [f"{_pp(conj[0]['diff'].estimate)} p.p. com os modelos principais (valor registrado)"]
        for r in (1, 2):
            if r not in R["execucoes"]:
                continue
            if r in conj:
                partes.append(f"{_pp(conj[r]['diff'].estimate)} p.p. com a réplica {r}")
            else:
                faltam = ", ".join(rot(k) for k in R["incompletos"].get(r, []))
                partes.append(f"não calculado com a réplica {r} (faltam: {faltam})")
        texto_partes = ", ".join(partes[:-1]) + (" e " if len(partes) > 1 else "") + partes[-1]
        f4.append(
            f"Leitura {NOME_DA_LEITURA[l]}: A − B = {texto_partes}. Nas {resumo['n_combinacoes']} combinações de um "
            f"treino por fold, de {_pp(resumo['diferenca_min'])} a {_pp(resumo['diferenca_max'])} p.p.; o limite "
            f"inferior do intervalo condicional vai de {_pp(resumo['ic_baixo_min'])} a {_pp(resumo['ic_baixo_max'])} e "
            f"o superior, de {_pp(resumo['ic_alto_min'])} a {_pp(resumo['ic_alto_max'])}.")
        comb = R["tab_combinacoes"][l]
        registradas = {"posicao_zero": resumo["posicao_zero_registrada"], "posicao_delta": resumo["posicao_delta_registrada"]}
        q = resumo["n_combinacoes"] - resumo["n_com_as_mesmas_marcas"]
        if q == 0:
            f4.append("Em todas as combinações o intervalo condicional fica na mesma posição do registrado em relação a "
                      "zero e a δ.")
        else:
            mudancas = []
            for campo, nome in nome_ref.items():
                para = sorted({cb[campo] for cb in comb if cb[campo] != registradas[campo]})
                if para:
                    destino = " ou ".join(f"'{marca}'" for marca in para)
                    mudancas.append(f"em relação a {nome}, de '{registradas[campo]}' para {destino}")
            f4.append(f"Em {q} de {resumo['n_combinacoes']} combinações o intervalo condicional muda de posição: "
                      f"{'; '.join(mudancas)}. Nesta leitura, a posição do intervalo depende de quais treinos entram.")
            if l == "comum":
                f4.append("A frase 'A inferior a B por mais que δ', da sensibilidade dos pares em comum do relatório do "
                          "E1, vale para os cinco modelos principais e não para toda combinação de treinos.")
            if l == "reject" and any(cb["ic_alto"] >= delta for cb in comb):
                f4.append("Com essa combinação de treinos, o limite superior não ficaria abaixo da margem. A decisão "
                          "registrada é a dos modelos principais e passa a ser citada com esta ressalva.")
    f4.append("A decisão registrada do E1 é a dos modelos principais com a política reject e não é refeita. A leitura "
              "omit compara populações de pares diferentes.")
    frases["F4"] = f4

    # ---- F5
    f5 = []
    somado = {(l["base"], l["grandeza"], l["leitura"], l["metrica"], l["escopo"]): l for l in R["tab_somado"]}
    for l in LEITURAS:
        s = somado[("thousand", "a_menos_b", l, "eer", "agregado")]
        f5.append(
            "Somando a variância entre treinos à do bootstrap, o intervalo descritivo de 95% de A − B na leitura "
            f"{NOME_DA_LEITURA[l]} é {_ic(s['ic_baixo_somado'], s['ic_alto_somado'])} p.p., contra "
            f"{_ic(s['ic_baixo_registrado'], s['ic_alto_registrado'])} do intervalo condicional registrado (erro padrão "
            f"de {_pp(s['erro_padrao_bootstrap'])} para {_pp(s['erro_padrao_somado'])} p.p.; "
            f"{_num(s['graus_de_liberdade_efetivos'], 1)} graus de liberdade efetivos).")
        mudou = [nome for campo, nome in (("posicao_zero", "zero"), ("posicao_delta", "δ"))
                 if s[f"{campo}_registrado"] != s[f"{campo}_somado"]]
        if not mudou:
            f5.append("O intervalo somado fica na mesma posição do registrado em relação a zero e a δ.")
        elif l == "reject":
            alvo = " e de ".join(mudou)
            f5.append(f"O intervalo somado deixa de ficar inteiro abaixo de {alvo}. Com a variação entre treinos "
                      f"incluída, os dados não mostram, nesta leitura, que A − B fica abaixo de {alvo}. A decisão "
                      "registrada, condicional aos cinco modelos, continua sendo a do protocolo e passa a ser citada "
                      "com esta ressalva.")
        else:
            onde = "pares em comum" if l == "comum" else "pares de cada sistema"
            mostra = "A − B acima de zero" if s["posicao_zero_somado"] == "acima" else "um intervalo que contém zero"
            f5.append(f"O intervalo somado passa a conter {' e '.join(mudou)}. Com a variação entre treinos incluída, a "
                      f"leitura 'A inferior a B por mais que δ' não se mantém nos {onde}; o que os dados mostram é "
                      f"{mostra}.")
    for b, nome in (("interval", "Interval"), ("lamp", "Lamp")):
        s = somado[(b, "a_menos_b", "reject", "eer", "agregado")]
        f5.append(f"No {nome}, com reject, o intervalo somado de A − B é "
                  f"{_ic(s['ic_baixo_somado'], s['ic_alto_somado'])} p.p., contra "
                  f"{_ic(s['ic_baixo_registrado'], s['ic_alto_registrado'])} do intervalo condicional registrado.")
        mudou = [n for campo, n in (("posicao_zero", "zero"), ("posicao_delta", "δ"))
                 if s[f"{campo}_registrado"] != s[f"{campo}_somado"]]
        if mudou:
            alvo = " e ".join(mudou)
            f5.append(f"No {nome}, o intervalo somado passa a conter {alvo}; com a variação entre treinos incluída, os "
                      f"dados não mostram, nessa base, que A − B fica acima de {alvo}.")
    f5.append("A hipótese registrada do E1 é definida só no teste do Thousand; no Interval e no Lamp as marcas são só "
              "descrição.")
    f5.append("O intervalo somado é descritivo. Não é teste, não tem nível garantido e não substitui o intervalo do "
              "protocolo. Inclui semente e não determinismo da GPU; não inclui a composição do conjunto de treino, a "
              "partição nem a base. A parcela de treino da fórmula conta de novo uma parte do erro da amostra de teste, "
              "de modo que o intervalo tende a ficar mais largo do que deveria.")
    frases["F5"] = f5

    # ---- F6
    metas = R["metas"]
    epocas = {k: [int(metas[k][r]["best_epoch"]) for r in concl[k]] for k in folds}
    todas_epocas = [e for k in folds for e in epocas[k]]
    fold_amp = max(folds, key=lambda k: max(epocas[k]) - min(epocas[k]))
    novos = [(k, r) for k in folds for r in concl[k] if r != 0]
    estendidos = sum(1 for k, r in novos if metas[k][r].get("extensions"))
    lim = [l for l in R["tab_limiares"] if l["chave"] == "fmr_0.001"]
    por_fold_lim = {k: [l["limiar"] for l in lim if l["fold"] == k] for k in folds}
    amp_lim = max((max(v) - min(v) for v in por_fold_lim.values() if v), default=NAN)
    f6 = [
        f"A época escolhida variou de {min(todas_epocas)} a {max(todas_epocas)} entre os treinos (maior amplitude dentro "
        f"de um fold: {max(epocas[fold_amp]) - min(epocas[fold_amp])} épocas, no {rot(fold_amp)}). {estendidos} de "
        f"{len(novos)} treinos novos terminaram pelo limite de 100 épocas e foram estendidos pela regra P4. O limiar de "
        f"validação para FMR de 0,1% variou até {_num(amp_lim, 4)} entre treinos do mesmo fold; aplicado ao teste, deu "
        f"FMR de {_pp(min(l['fmr_teste'] for l in lim), 3) if lim else 'n/d'}% a "
        f"{_pp(max(l['fmr_teste'] for l in lim), 3) if lim else 'n/d'}% e FNMR de "
        f"{_pp(min(l['fnmr_teste'] for l in lim)) if lim else 'n/d'}% a "
        f"{_pp(max(l['fnmr_teste'] for l in lim)) if lim else 'n/d'}%."
    ]
    tabela_treinos = {(l["fold"], l["execucao"]): l for l in R["treinos"]}
    for k, r in novos:
        if metas[k][r].get("stop_reason") == "max_epochs" and int(metas[k][r].get("epochs_max") or 0) == int(
                params["epocas_maximas"]):
            f6.append(f"O treino da réplica {r} do {rot(k)} chegou a {params['epocas_maximas']} épocas com melhora nas "
                      "últimas 10. O modelo é o da melhor época até ali.")
        for criterio in ("g1", "g2", "g3"):
            if tabela_treinos[(k, r)].get(criterio) == "FALHA":
                f6.append(f"O treino da réplica {r} do {rot(k)} falhou no critério {criterio.upper()} sob a configuração "
                          "congelada. Ele é relatado como está e entra em todas as estatísticas.")
    frases["F6"] = f6

    # ---- F7
    f7 = []
    for b, nome in (("interval", "Interval"), ("lamp", "Lamp")):
        db = R["dispersao"][b]["eer"]["todas"]
        f7.append(f"Nos mesmos pares do {nome}, com o conjunto de treino fixo, o desvio entre treinos do EER de A foi de "
                  f"{_pp(db['desvio_combinado'])} p.p. ({db['graus_de_liberdade']} graus de liberdade). O desvio entre os "
                  f"modelos principais dos folds, que muda também o conjunto de treino, é "
                  f"{_pp(db['desvio_entre_folds'][0])} p.p.")
        if db["componente_entre_folds"] == 0.0:
            f7.append("A variação entre os cinco modelos é do tamanho da variação entre treinos; os dados não separam "
                      "um efeito do conjunto de treino.")
        elif math.isfinite(db["componente_entre_folds"]):
            f7.append(f"Descontada a variação entre treinos, a componente entre folds é de "
                      f"{_pp(db['componente_entre_folds'])} p.p.")
    frases["F7"] = f7

    # ---- F8
    f8 = []
    limites = params["faixas_da_regua"]
    for linha in R["tab_regua"]:
        if linha["item"] == "L7.1":
            f8.append(f"ResNet50 − CNN no Thousand: {_pp(linha['delta'])} p.p. O ruído de treino do lado da CNN, na média "
                      f"dos folds, é {_pp(linha['escala_so_cnn'])} p.p.; supondo a mesma variação na ResNet50, que não "
                      f"foi medida, {_pp(linha['escala_do_treino'])} p.p.")
            if linha["razao"] <= float(limites[1]):
                f8.append("A diferença não se distingue de zero quando a variação entre treinos entra, sob essa "
                          "suposição.")
            else:
                f8.append("A diferença é maior que duas vezes a escala somada, sob essa suposição. O braço continua "
                          "exploratório: muda vários fatores juntos, e a variação entre treinos da ResNet50 não foi "
                          "medida.")
            f8.append("O desvio entre folds do EER da ResNet50 (0,28 p.p.) é quase três vezes o da CNN (0,10 p.p.), o "
                      "que já se sabia antes deste bloco. Se a ResNet50 varia mais entre treinos do que a CNN, a escala "
                      "usada aqui está subestimada e a razão, superestimada.")
        else:
            nome = linha["diferenca"].split(" − ")[0]
            if linha["razao"] < float(limites[0]):
                leitura = "menor que a escala"
            elif linha["razao"] <= float(limites[1]):
                leitura = "entre uma e duas vezes a escala"
            else:
                leitura = "maior que duas vezes a escala; continua sendo um treino por braço, num fold só"
            f8.append(f"{nome} − CNN no Fold 1: {_pp(linha['delta'])} p.p., contra {_pp(linha['escala_do_treino'])} p.p. "
                      f"de escala do ruído entre dois treinos: {leitura}.")
    frases["F8"] = f8

    # ---- F9
    f9 = []
    falhas = dict(nao_convergentes or {})
    n_folds = len(folds)
    for linha in R["treinos"]:
        k, r = linha["fold"], linha["execucao"]
        if r == 0 or linha["concluido"]:
            continue
        if falhas.get((r, k), 0) >= 2:
            n_falhos = sum(1 for chave, vezes in falhas.items() if vezes >= 2)
            f9.append(f"O treino da réplica {r} do {rot(k)} terminou duas vezes com perda não finita e fica registrado "
                      f"como não convergente. Com a configuração congelada, {n_falhos} de "
                      f"{len([t for t in R['treinos'] if t['execucao'] != 0])} treinos novos não convergiram. É um "
                      "resultado sobre a receita de treino e é relatado ao lado do EER.")
        elif "extensão da regra P4" in str(linha["motivo_se_nao"]):
            f9.append(f"O treino da réplica {r} do {rot(k)} terminou pelo limite de 100 épocas, e a extensão da regra P4 "
                      "não foi concluída dentro do prazo. Pelo plano, ele não conta como concluído e não entra em "
                      "nenhuma estatística.")
        else:
            f9.append(f"O treino da réplica {r} do {rot(k)} não entra nesta etapa: {linha['motivo_se_nao']}.")
    for r, faltam in sorted(R["incompletos"].items()):
        f9.append(f"A réplica {r} tem {n_folds - len(faltam)} de {n_folds} folds. Os folds concluídos entram no desvio "
                  f"entre treinos; o conjunto {r} da estatística A − B não é calculado.")
    if etapa == 1:
        fb, fa = fatores_da_faixa(nu)
        f9.append("Esta etapa usa o modelo principal e a réplica 1. Se a réplica 2 for cortada inteira, este é o "
                  "relatório final do bloco e vale a frase: \"Só a réplica 1 foi treinada; o corte por prazo estava "
                  f"previsto no plano. Com dois treinos por fold, o desvio combinado tem {nu} graus de liberdade, e o "
                  f"valor verdadeiro pode estar entre {_num(fb)} e {_num(fa)} vezes o estimado.\"")
    else:
        f9.append("Os números da etapa 1 (modelo principal e réplica 1) foram vistos antes dos treinos da réplica 2. "
                  "A etapa 2 é o resultado do bloco; os números da etapa 1 são citados só como parciais.")
    sem_registro = set()
    for k, r in novos:
        linha = tabela_treinos[(k, r)]
        retomadas = [e for e in metas[k][r].get("resumed_at_epochs") or []]
        if retomadas:
            f9.append(f"O treino da réplica {r} do {rot(k)} foi retomado na época "
                      f"{', '.join(str(e) for e in retomadas)}; entra nas estatísticas e fica assinalado.")
        if linha.get("suspensao_registrada") == "sim":
            f9.append(f"O treino da réplica {r} do {rot(k)} foi suspenso pela máquina; entra nas estatísticas e fica "
                      "assinalado.")
        if linha.get("suspensao_registrada") == "sem registro":
            sem_registro.add(r)
    for r in sorted(sem_registro):
        f9.append(f"O registro de energia da réplica {r} não foi gravado; não se conferiu se houve suspensão durante os "
                  "treinos dela.")
    for item in R["ambiente_diferente"]:
        f9.append(f"O sistema operacional mudou entre o treino principal ({item['principal']}) e as réplicas "
                  f"({item['replica']}), no {rot(item['fold'])}, execução {item['execucao']}.")
    frases["F9"] = f9
    return frases


# ============================================================================
# Saídas (seção 6 da especificação)
# ============================================================================

COLUNAS = {
    "sementes.csv": ["execucao", "fold", "fold_rotulo", "indice_seedsequence", "semente_treino", "semente_fold", "regra"],
    "treinos.csv": COLUNAS_TREINOS,
    "metricas_por_modelo.csv": ["base", "pairset", "fold", "execucao", "metrica", "valor", "ic_baixo", "ic_alto",
                                "erro_padrao", "n_boot", "n_validas", "semente_bootstrap", "n_genuinos", "n_impostores",
                                "n_nan"],
    "dispersao_por_fold.csv": ["base", "metrica", "fold", "n_execucoes", "valor_r0", "valor_r1", "valor_r2", "media",
                               "desvio", "amplitude", "posto_do_principal"],
    "dispersao_resumo.csv": ["base", "metrica", "conjunto", "graus_de_liberdade", "desvio_combinado", "fator_baixo",
                             "fator_alto", "parcela_amostral", "componente_de_treino_descontada", "desvio_min_fold",
                             "desvio_max_fold", "desvio_entre_folds_r0", "desvio_entre_folds_r1", "desvio_entre_folds_r2",
                             "desvio_das_medias", "componente_entre_folds", "erro_padrao_bootstrap_medio_r0", "razao",
                             "faixa", "n_folds_principal_menor", "n_folds_principal_maior"],
    "replica_menos_principal.csv": ["base", "metrica", "escopo", "comparacao", "diferenca", "ic_baixo", "ic_alto",
                                    "erro_padrao", "ic_exclui_zero", "n_folds"],
    "a_menos_b_por_conjunto.csv": ["base", "leitura", "escopo", "conjunto", "eer_a", "eer_b", "diferenca", "ic_baixo",
                                   "ic_alto", "erro_padrao", "posicao_zero", "posicao_delta", "n_genuinos_usados",
                                   "n_impostores_usados"],
    "a_menos_b_combinacoes.csv": ["leitura", "combinacao", "diferenca", "ic_baixo", "ic_alto", "posicao_zero",
                                  "posicao_delta"],
    "a_menos_b_combinacoes_resumo.csv": ["leitura", "n_combinacoes", "diferenca_min", "diferenca_max", "ic_baixo_min",
                                         "ic_baixo_max", "ic_alto_min", "ic_alto_max", "posicao_zero_registrada",
                                         "posicao_delta_registrada", "n_com_as_mesmas_marcas"],
    "limiar_de_validacao_no_teste.csv": ["fold", "execucao", "chave", "limiar", "fmr_teste", "fnmr_teste",
                                         "eer_teste_menos_validacao"],
    "intervalo_somado.csv": ["base", "grandeza", "leitura", "metrica", "escopo", "estimativa_r0", "ic_baixo_registrado",
                             "ic_alto_registrado", "erro_padrao_bootstrap", "desvio_entre_treinos", "graus_de_liberdade",
                             "n_folds_na_media", "erro_padrao_somado", "graus_de_liberdade_efetivos", "quantil",
                             "ic_baixo_somado", "ic_alto_somado", "ic_baixo_normal", "ic_alto_normal",
                             "fator_de_alargamento", "posicao_zero_registrado", "posicao_delta_registrado",
                             "posicao_zero_somado", "posicao_delta_somado"],
    "regua.csv": ["item", "diferenca", "base", "delta", "erro_padrao_condicional", "escala_do_treino", "suposicao",
                  "escala_somada", "razao", "faixa"],
    "codigo_do_treino.csv": ["arquivo", "sha256_copia_de_12_11", "sha256_copia_do_bloco", "igual"],
}


def codigo_do_treino(cfg, params: Mapping[str, Any]) -> list[dict]:
    """Os arquivos do caminho do treino: SHA-256 na cópia de 12/11 e no código que roda esta análise."""
    import irisauth

    manifesto = Path(cfg.project_root) / str(params["manifesto_do_treino_principal"])
    antigos: dict[str, str] = {}
    if manifesto.is_file():
        for linha in manifesto.read_text(encoding="utf-8").splitlines():
            sha, _, caminho = linha.partition("  ")
            antigos[caminho.strip().removeprefix("./")] = sha.strip()
    congelado = base.codigo_congelado()
    raiz = Path(congelado[1]) if congelado else Path(irisauth.__file__).resolve().parents[2]
    linhas = []
    for arquivo in params["arquivos_do_treino"]:
        atual = base.sha256_arquivo(raiz / arquivo) if (raiz / arquivo).is_file() else ""
        antigo = antigos.get(str(arquivo), "")
        linhas.append({"arquivo": arquivo, "sha256_copia_de_12_11": antigo, "sha256_copia_do_bloco": atual,
                       "igual": bool(antigo and atual and antigo == atual)})
    return linhas


def _figuras(ex: Execucao, R: Mapping[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folds, concl, delta = R["folds"], R["concluidas"], R["delta"]
    simbolos = {0: ("o", "principal"), 1: ("s", "réplica 1"), 2: ("^", "réplica 2")}
    fig, eixos = plt.subplots(1, len(BASES), figsize=(4.6 * len(BASES), 3.8), squeeze=False)
    for eixo, b in zip(eixos[0], BASES):
        for r, (simbolo, nome) in simbolos.items():
            xs = [i + 0.18 * (r - 1) for i, k in enumerate(folds) if r in concl[k]]
            ests = [R["theta"][b]["eer"][k][r] for k in folds if r in concl[k]]
            if not ests:
                continue
            y = np.array([100 * e.estimate for e in ests])
            erro = np.array([[100 * (e.estimate - e.ci_low) for e in ests], [100 * (e.ci_high - e.estimate) for e in ests]])
            eixo.errorbar(xs, y, yerr=erro, fmt=simbolo, capsize=3, label=nome,
                          markerfacecolor="black" if r == 0 else "white", color="black", markersize=6, linewidth=1)
        eixo.set_xticks(range(len(folds)))
        eixo.set_xticklabels([base.rotulo_fold(k) for k in folds])
        eixo.set_ylabel("EER de A (%)")
        eixo.set_title(b)
        eixo.legend(fontsize=7)
    fig.suptitle(ex.legenda("EER de A por treino, com o intervalo condicional de 95%"), fontsize=8)
    fig.tight_layout()
    ex.figura(fig, "fig_eer_por_treino.png")
    plt.close(fig)

    fig, eixos = plt.subplots(1, len(LEITURAS), figsize=(4.6 * len(LEITURAS), 3.8), squeeze=False)
    for eixo, l in zip(eixos[0], LEITURAS):
        comb = sorted(R["tab_combinacoes"][l], key=lambda c: c["diferenca"])
        for i, c in enumerate(comb):
            registrado = set(c["combinacao"]) == {"0"}
            eixo.vlines(i, 100 * c["ic_baixo"], 100 * c["ic_alto"], color="black" if registrado else "gray",
                        linewidth=2.0 if registrado else 0.6)
            eixo.plot(i, 100 * c["diferenca"], "o" if registrado else ".", color="black", markersize=6 if registrado else 2)
        eixo.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
        eixo.axhline(100 * delta, color="black", linewidth=0.8, linestyle="--")
        eixo.set_title(f"leitura {NOME_DA_LEITURA[l]}")
        eixo.set_xlabel("combinações de um treino por fold, pela média")
        eixo.set_ylabel("A − B em EER (p.p.)")
    fig.suptitle(ex.legenda("A − B por combinação de treinos (traço grosso: modelos principais; linhas em zero e em δ)"),
                 fontsize=8)
    fig.tight_layout()
    ex.figura(fig, "fig_a_menos_b_combinacoes.png")
    plt.close(fig)


def _relatorio(ex: Execucao, params: Mapping[str, Any], R: Mapping[str, Any], n_intervalos: int) -> str:
    """Corpo do relatório: tabelas resumidas, frases da seção 7 e figuras."""
    folds, concl, frases = R["folds"], R["concluidas"], R["frases"]
    rot = base.rotulo_fold
    partes = [
        f"## 1. O que esta etapa usa\n\nEtapa {R['etapa']} do bloco X01. Execuções: r = 0 é o modelo principal de cada "
        "fold; r = 1 e r = 2 são as réplicas de treino (mesma configuração, mesmos dados, outra semente nas três fontes "
        "aleatórias do treino). Execuções concluídas por fold: "
        + "; ".join(f"{rot(k)}: {', '.join('r' + str(r) for r in concl[k])}" for k in folds)
        + ". Nenhuma réplica substitui um modelo principal. As palavras da decisão do E1 ficam reservadas à decisão "
        "registrada, que é a dos modelos principais com a política reject e não é refeita aqui.",
        "## 2. Treinos\n\n" + ex.tabela_md(
            ["Fold", "Execução", "Concluído", "Semente de treino", "Parada", "Épocas", "Melhor época", "EER de validação (%)",
             "G1", "G2", "G3", "Suspensão"],
            [[rot(t["fold"]), f"r{t['execucao']}", "sim" if t["concluido"] else f"não ({t['motivo_se_nao']})",
              t["semente_treino"], t.get("stop_reason") or "", t.get("epochs_run") or "", t.get("best_epoch") or "",
              _pp(t.get("val_eer"), 3) if t.get("val_eer") is not None else "", t.get("g1", ""), t.get("g2", ""),
              t.get("g3", ""), t.get("suspensao_registrada", "")] for t in R["treinos"]],
            "Treinos usados nesta etapa (detalhes em treinos.csv)"),
        "## 3. EER de A por modelo\n\n" + ex.tabela_md(
            ["Base", "Fold", "Execução", "EER (%)", "IC condicional de 95% (%)"],
            [[l["base"], rot(l["fold"]), f"r{l['execucao']}", _pp(l["valor"]), _ic(l["ic_baixo"], l["ic_alto"])]
             for l in R["tab_metricas"] if l["metrica"] == "eer"],
            "EER do sistema A por modelo; intervalo condicional ao modelo (metricas_por_modelo.csv traz as quatro métricas)"),
        "## 4. Desvio entre treinos (L2)\n\n" + "\n\n".join(frases["F1"]) + "\n\n" + ex.tabela_md(
            ["Base", "Métrica", "Conjunto", "Graus de liberdade", "Desvio entre treinos (p.p.)", "Parcela amostral (p.p.)",
             "Componente descontada (p.p.)", "Erro padrão médio de r0 (p.p.)", "Razão", "Faixa"],
            [[l["base"], l["metrica"], l["conjunto"], l["graus_de_liberdade"], _pp(l["desvio_combinado"], 3),
              _pp(l["parcela_amostral"], 3), _pp(l["componente_de_treino_descontada"], 3),
              _pp(l["erro_padrao_bootstrap_medio_r0"], 3), _num(l["razao"]), l["faixa"]] for l in R["tab_disp_resumo"]],
            "Desvio combinado entre treinos por base e métrica (dispersao_resumo.csv). A AUC está em fração vezes 100"),
        "## 5. Posição do modelo principal (F2)\n\n" + "\n\n".join(frases["F2"]),
        "## 6. Diferença entre dois treinos da mesma receita (L3)\n\n" + "\n\n".join(frases["F3"]) + "\n\n" + ex.tabela_md(
            ["Base", "Escopo", "Comparação", "Diferença de EER (p.p.)", "IC condicional de 95% (p.p.)", "Exclui zero"],
            [[l["base"], l["escopo"], l["comparacao"], _pp(l["diferenca"]), _ic(l["ic_baixo"], l["ic_alto"]),
              "sim" if l["ic_exclui_zero"] else "não"] for l in R["tab_replica_menos"] if l["metrica"] == "eer"],
            "Diferença de EER entre execuções, com as mesmas multiplicidades (replica_menos_principal.csv)"),
        "## 7. A − B por conjunto e por combinação (L4)\n\n" + "\n\n".join(frases["F4"]) + "\n\n" + ex.tabela_md(
            ["Base", "Leitura", "Conjunto", "A − B em EER (p.p.)", "IC condicional de 95% (p.p.)", "Em relação a zero",
             "Em relação a δ"],
            [[l["base"], NOME_DA_LEITURA[l["leitura"]], l["conjunto"], _pp(l["diferenca"]), _ic(l["ic_baixo"], l["ic_alto"]),
              l["posicao_zero"], l["posicao_delta"]] for l in R["tab_por_conjunto"] if l["escopo"] == "agregado"],
            "A − B agregado por conjunto de treinos; nenhuma linha recebe as palavras da decisão (a_menos_b_por_conjunto.csv)"),
        "## 8. Intervalo somado (L6)\n\n" + "\n\n".join(frases["F5"]) + "\n\n" + ex.tabela_md(
            ["Base", "Grandeza", "Leitura", "Métrica", "Escopo", "Estimativa de r0", "IC registrado", "IC somado",
             "Fator de alargamento"],
            [[l["base"], l["grandeza"], NOME_DA_LEITURA.get(l["leitura"], ""), l["metrica"], l["escopo"],
              _pp(l["estimativa_r0"]), _ic(l["ic_baixo_registrado"], l["ic_alto_registrado"]),
              _ic(l["ic_baixo_somado"], l["ic_alto_somado"]), _num(l["fator_de_alargamento"])] for l in R["tab_somado"]],
            "Intervalo somado, descritivo; valores em p.p. ou em % (intervalo_somado.csv)"),
        "## 9. Época escolhida e limiar de validação (L5)\n\n" + "\n\n".join(frases["F6"]),
        "## 10. Outros sensores (F7)\n\n" + "\n\n".join(frases["F7"]),
        "## 11. Régua das diferenças pequenas (L7)\n\n" + "\n\n".join(frases["F8"]) + "\n\n" + ex.tabela_md(
            ["Diferença", "Base", "Δ (p.p.)", "Erro padrão condicional (p.p.)", "Escala do treino (p.p.)",
             "Escala somada (p.p.)", "Razão", "Faixa"],
            [[l["diferenca"], l["base"], _pp(l["delta"]), _pp(l["erro_padrao_condicional"], 3),
              _pp(l["escala_do_treino"], 3), _pp(l["escala_somada"], 3), _num(l["razao"]), l["faixa"]]
             for l in R["tab_regua"]],
            "Régua (regua.csv). Na ResNet50 a razão usa a escala somada; nas ablações, só a escala do treino"),
        "## 12. Falhas, cortes e ocorrências (F9)\n\n" + "\n\n".join(frases["F9"]),
        "## 13. O que este bloco não permite concluir\n\n"
        "- Não mede a variação por trocar os indivíduos de treino, a partição, a base, o sensor ou a sessão.\n"
        "- Não separa a semente do não determinismo da GPU, porque não há treino repetido com a mesma semente.\n"
        "- Entre o principal e as réplicas, não separa a semente da versão do código de treino e do estado do ambiente "
        "(codigo_do_treino.csv lista os arquivos que mudaram). Só a comparação entre as duas réplicas é livre disso.\n"
        "- Com 2 ou 3 treinos por fold, o desvio é uma estimativa grosseira; o bloco não descreve a distribuição entre "
        "treinos nem o pior caso.\n"
        "- O desvio medido inclui a parte do erro da amostra de teste que não é comum a dois modelos; a componente "
        "descontada é uma estimativa por momentos, sem intervalo.\n"
        "- Não refaz a decisão do E1, não cria teste, não troca margem, nível, política nem regra de combinação.\n"
        "- Não mede a variação entre treinos da ResNet50 nem das ablações, não diz nada sobre o sistema B, o E2 ou o E3 "
        "e não mede latência.\n"
        "- Não é replicação por terceiros: mesma máquina, mesmos dados, mesmo código, com execução e conferência por "
        "agentes de IA.\n"
        f"- O bloco calculou {n_intervalos} intervalos nesta etapa. Nenhum é ajustado para multiplicidade.",
        "## 14. Controles\n\n"
        f"{sum(1 for c in ex.controles if not c.get('nao_se_aplica'))} controles passaram; "
        f"{sum(1 for c in ex.controles if c.get('nao_se_aplica'))} registrados como não aplicáveis a esta execução. A "
        "lista completa está em PROCEDENCIA.json.",
        "## 15. Figuras\n\n![EER de A por treino](fig_eer_por_treino.png)\n\n"
        "![A − B por combinação de treinos](fig_a_menos_b_combinacoes.png)",
    ]
    return "\n\n".join(partes)


def gravar(ex: Execucao, cfg, params: Mapping[str, Any], R: Mapping[str, Any]) -> dict:
    """Grava as tabelas, os dados do bootstrap, as figuras, o resumo e o relatório. Devolve o resumo."""
    def com_rotulo(linhas: Sequence[Mapping[str, Any]]) -> list[dict]:
        return [{**linha, "rotulo": ex.rotulo} for linha in linhas]

    tabelas = {
        "sementes.csv": R["tab_sementes"], "treinos.csv": R["treinos"], "metricas_por_modelo.csv": R["tab_metricas"],
        "dispersao_por_fold.csv": R["tab_disp_por_fold"], "dispersao_resumo.csv": R["tab_disp_resumo"],
        "replica_menos_principal.csv": R["tab_replica_menos"], "a_menos_b_por_conjunto.csv": R["tab_por_conjunto"],
        "a_menos_b_combinacoes.csv": [{"leitura": l, **c} for l in LEITURAS for c in R["tab_combinacoes"][l]],
        "a_menos_b_combinacoes_resumo.csv": R["tab_combinacoes_resumo"],
        "limiar_de_validacao_no_teste.csv": R["tab_limiares"], "intervalo_somado.csv": R["tab_somado"],
        "regua.csv": R["tab_regua"], "codigo_do_treino.csv": codigo_do_treino(cfg, params),
    }
    for nome, linhas in tabelas.items():
        ex.csv(nome, com_rotulo(linhas), [*COLUNAS[nome], "rotulo"])

    for k in R["folds"]:
        arrays: dict[str, Any] = {}
        for b in BASES:
            reg = R["dados"][k]["bases"][b]
            for r, estimativas in reg["a"].items():
                for m, est in estimativas.items():
                    arrays[f"a__{b}__r{r}__{m}"] = est.samples
            for m, est in reg["b_reject"].items():
                arrays[f"b__{b}__reject__{m}"] = est.samples
            if "b_omit" in reg:
                arrays[f"b__{b}__omit__eer"] = reg["b_omit"].samples
            for l in LEITURAS:
                for r, entrada in reg["ab"][l].items():
                    arrays[f"d__{b}__{l}__r{r}"] = entrada["diff"].samples
        meta = {
            "rotulo": ex.rotulo, "fold": k, "execucoes": R["concluidas"][k], "n_boot": R["ajustes"]["n_boot"],
            "semente_do_fold": int(R["sementes_bootstrap"]["fold"][k]),
            "sementes_conjuntas": {b: int(s) for b, s in R["sementes_bootstrap"]["conjunta"].items()},
            "chaves": "a__<base>__r<execução>__<métrica>: réplicas de A (L1); b__<base>__<leitura>__<métrica>: réplicas "
                      "de B; d__<base>__<leitura>__r<execução>: réplicas de A − B em EER (L4)",
            "caminho_de_calculo": "bootstrap_metrics e paired_bootstrap de irisauth.metrics.bootstrap; no Thousand, "
                                  "multiplicidades do fold; no Interval e no Lamp, multiplicidades conjuntas da base",
        }
        ex.npz(f"dados/bootstrap_fold{k}.npz", meta=np.asarray(json.dumps(meta, ensure_ascii=False)), **arrays)

    _figuras(ex, R)
    n_intervalos = (len(R["tab_metricas"]) + len(R["tab_replica_menos"]) + len(R["tab_por_conjunto"])
                    + sum(len(v) for v in R["tab_combinacoes"].values()) + len(R["tab_somado"]))
    d = R["dispersao"]["thousand"]["eer"]["todas"]
    resumo = {
        "etapa": R["etapa"], "especificacao": params["especificacao"],
        "especificacao_sha256": params["especificacao_sha256"],
        "parametros_efetivos": {**R["ajustes"], "delta": R["delta"], "faixas_da_razao": params["faixas_da_razao"],
                                "faixas_da_regua": params["faixas_da_regua"],
                                "limite_da_posicao": params["limite_da_posicao"],
                                "prazo_de_conclusao": params["prazo_de_conclusao"]},
        "sementes": {"treino": {str(r): v for r, v in params["sementes_treino"].items()},
                     "bootstrap_por_fold": {str(k): int(s) for k, s in R["sementes_bootstrap"]["fold"].items()},
                     "bootstrap_conjunto": {b: int(s) for b, s in R["sementes_bootstrap"]["conjunta"].items()},
                     "colisoes": R["colisoes"]},
        "execucoes_concluidas": {str(k): v for k, v in R["concluidas"].items()},
        "conjuntos_incompletos": {str(r): v for r, v in R["incompletos"].items()},
        "frases": R["frases"],
        "numeros_principais": {
            "eer_a_thousand": {
                "desvio_combinado": d["desvio_combinado"], "graus_de_liberdade": d["graus_de_liberdade"],
                "parcela_amostral": d["parcela_amostral"],
                "componente_de_treino_descontada": d["componente_de_treino_descontada"], "razao": d["razao"],
                "desvio_entre_folds_r0": d["desvio_entre_folds"][0],
                "erro_padrao_bootstrap_medio_r0": d["erro_padrao_bootstrap_medio_r0"],
            },
            "a_menos_b_thousand": {
                l: {f"r{r}": {"diferenca": c["diff"].estimate, "ic_baixo": c["diff"].ci_low, "ic_alto": c["diff"].ci_high}
                    for r, c in R["conjuntos_ab"]["thousand"][l].items()} for l in LEITURAS},
            "combinacoes": R["tab_combinacoes_resumo"],
            "intervalo_somado_agregado": [l for l in R["tab_somado"] if l["escopo"] == "agregado"],
        },
        "regua": {b: {m: {"desvio_combinado": R["dispersao"][b][m]["todas"]["desvio_combinado"],
                          "graus_de_liberdade": R["dispersao"][b][m]["todas"]["graus_de_liberdade"],
                          "parcela_amostral": R["dispersao"][b][m]["todas"]["parcela_amostral"],
                          "componente_de_treino_descontada": R["dispersao"][b][m]["todas"]["componente_de_treino_descontada"],
                          "etapa": R["etapa"]} for m in METRICAS} for b in BASES},
        "n_intervalos": n_intervalos,
        "val_eer_recalculado": {f"fold{k}_r{r}": v for (k, r), v in R["val_recalculado"].items()},
    }
    ex.json("resumo.json", resumo)
    ex.relatorio(f"X01: variação entre treinos do sistema A, etapa {R['etapa']}",
                 _relatorio(ex, params, R, n_intervalos), especificacao=str(params["especificacao"]))
    if ex.oficial:
        leia = Path(cfg.paths.results) / "e1_variantes" / "LEIA-ME_x01.txt"
        leia.parent.mkdir(parents=True, exist_ok=True)
        common.atomic_write_text(leia, (
            f"[{base.ROTULO}] As pastas {' e '.join(variantes_do_bloco(params).values())} desta pasta são saídas "
            "intermediárias do bloco X01 da extensão de 20/11/2026 (réplicas de treino do sistema A), gravadas pelo "
            "e1_run com o perfil paralelo. Elas levam o rótulo de variante exploratória do e1_run. Os resultados do "
            f"bloco estão em {BLOCO}/ e a especificação em {params['especificacao']}.\n"))
    return resumo


# ============================================================================
# Linha de comando
# ============================================================================

def gravar_linha_de_base(cfg, params: Mapping[str, Any], rascunho: Path | None = None, refeita: bool = False) -> Path:
    """Opção ``--linha-de-base``: grava a lista de SHA-256 do controle N9 e nada mais."""
    ex = Execucao(cfg, BLOCO, parametros=params, rascunho=rascunho)
    destino = ex.dir_bloco / "linha_de_base_sha256.txt"
    if destino.exists():
        if not refeita:
            raise ErroExtensao(
                f"a linha de base já existe ({destino}). Ela só é refeita por adendo no plano da extensão "
                "(especificação, seção 5, controle N9); nesse caso, repita o comando com --refeita"
            )
        destino.rename(destino.with_name(f"linha_de_base_sha256_ate_{datetime.now():%Y%m%d_%H%M%S}.txt"))
    linhas = listar_linha_de_base(perfil_de_base(cfg), params)
    common.atomic_write_text(destino, texto_da_linha_de_base(linhas))
    print(f"linha de base gravada em {destino}: {len(linhas)} arquivos listados")
    return destino


def executar_etapa(cfg, params: Mapping[str, Any], etapa: int, rascunho: Path | None = None,
                   refeita: bool = False) -> dict:
    """Roda uma etapa: controles, cálculo em memória e, só se todos os controles passam, as saídas."""
    ex = Execucao(cfg, BLOCO, parametros=params, rascunho=rascunho,
                  subpasta=f"etapa{int(etapa)}" + ("_refeita" if refeita else ""))
    anterior = ex.dir_saida / "PROCEDENCIA.json"
    if ex.oficial and anterior.is_file() and (common.read_json(anterior) or {}).get("concluida"):
        raise ErroExtensao(
            f"a etapa {etapa} já foi concluída em {ex.dir_saida} e não é apagada. Para refazê-la por mudança no código "
            "da análise, registre o motivo em adendo, congele outra cópia e use --refeita (especificação, seção 4.7)"
        )
    try:
        resultado = analisar(ex, cfg, params, etapa)
        resumo = gravar(ex, cfg, params, resultado)
    except ControleDeRegressaoFalhou:
        raise
    except Exception as exc:
        ex.falhar(f"{type(exc).__name__}: {exc}")
        raise
    ex.finalizar({"etapa": int(etapa), "numeros_principais": resumo["numeros_principais"]})
    print(f"etapa {etapa} concluída: saídas em {ex.dir_saida}")
    return resultado


def executar_so_controles(cfg, params: Mapping[str, Any], rascunho: Path) -> list[dict]:
    """Opção ``--so-controles``: só os controles que não dependem de réplica, com os modelos principais (r = 0).

    Roda N0, N1, a parte das variantes do N9, N7 e, no perfil completo, N5 e N6, pelo mesmo caminho de cálculo das
    etapas. Serve para exercitar esse caminho contra os números publicados ANTES de congelar a cópia e de existir
    qualquer réplica. Não calcula número novo e só grava ``PROCEDENCIA.json`` na pasta de rascunho.
    """
    ex = Execucao(cfg, BLOCO, parametros=params, rascunho=rascunho, subpasta="controles_r0")
    completo = bool(ex.perfil["is_result"])
    folds = layout.folds(cfg)
    ci = float(common.e1_settings(cfg)["ci_level"])
    try:
        _controle_n0(ex, cfg, params, completo)
        cfg_base = perfil_de_base(cfg)
        if completo:
            from irisauth.models.variants import available_variants

            ex.controle("N1: impressões digitais dos modelos já treinados que conferem",
                        len(conferir_neutralidade(cfg, params)), len(params["n1_impressoes_digitais"]))
            ex.controle("N9: variantes descobertas no perfil completo", sorted(available_variants(cfg_base.config_path)),
                        sorted(params["variantes_antigas"]))
        else:
            ex.nao_se_aplica("N1, N5, N6 e N9", NAO_SE_APLICA_FUMACA)
        metas = {}
        for k in folds:
            meta = _ler_meta(ex, cfg, k)
            if meta is None:
                raise ErroExtensao(f"modelo principal do fold {k} não encontrado em {layout.e1_dir(cfg, k)}")
            metas[k] = {0: meta}
        sementes = sementes_do_bootstrap(cfg)
        memoria: dict = {}
        dados = {k: calcular_fold(ex, {0: cfg}, k, [0], metas[k], sementes, memoria) for k in folds}
        if completo:
            _controle_n5(ex, cfg_base, params, folds, dados, metas, ci)
            _controle_n6(ex, cfg, cfg_base, params, folds, dados, sementes, ci)
    except ControleDeRegressaoFalhou:
        raise
    except Exception as exc:
        ex.falhar(f"{type(exc).__name__}: {exc}")
        raise
    ex.finalizar({"modo": "so_controles", "execucoes": [0], "n_controles": len(ex.controles)})
    feitos = sum(1 for c in ex.controles if not c.get("nao_se_aplica"))
    print(f"{feitos} controles passaram com os modelos principais; registro em {ex.dir_saida / 'PROCEDENCIA.json'}")
    return ex.controles


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = base.criar_parser(BLOCO, "X01: variação entre treinos do sistema A, com réplicas de treino de outra semente")
    parser.add_argument("--etapa", type=int, choices=(1, 2), default=None,
                        help="1: modelo principal e réplica 1; 2: modelo principal e réplicas 1 e 2")
    parser.add_argument("--so-neutralidade", action="store_true",
                        help="roda só o controle N1 (impressões digitais dos 13 modelos já treinados) e sai")
    parser.add_argument("--linha-de-base", action="store_true",
                        help="grava só a lista de SHA-256 do controle N9 e sai (antes do primeiro treino do bloco)")
    parser.add_argument("--so-controles", action="store_true",
                        help="roda só os controles com os modelos principais (N0, N1, N5, N6, N7 e parte do N9), sem "
                             "réplica e sem número novo; exige --rascunho")
    parser.add_argument("--refeita", action="store_true",
                        help="com --etapa, grava em etapa<N>_refeita/; com --linha-de-base, refaz a lista (só por adendo)")
    args = parser.parse_args(argv)
    if sum([args.etapa is not None, args.so_neutralidade, args.linha_de_base, args.so_controles]) != 1:
        parser.error("escolha exatamente um entre --etapa, --so-neutralidade, --linha-de-base e --so-controles")
    if args.so_controles and args.rascunho is None:
        parser.error("--so-controles não tem saída oficial: informe --rascunho <pasta fora de results/ e de artifacts/>")
    cfg = load_config(args.config)
    params = base.carregar_parametros(cfg, BLOCO)
    completo = bool(common.profile_info(cfg)["is_result"])
    if completo:
        # Recusa no perfil completo, inclusive com --rascunho, se a especificação não é a fixada.
        base.conferir_especificacao(cfg, params)
    if args.so_neutralidade:
        if not completo:
            print(f"controle N1: {NAO_SE_APLICA_FUMACA}")
            return 0
        linhas = conferir_neutralidade(cfg, params)
        for linha in linhas:
            print(linha["modelo"], linha["fold"], linha["fingerprint"])
        print(f"{len(linhas)} de {len(params['n1_impressoes_digitais'])} conferem")
        return 0
    if args.linha_de_base:
        gravar_linha_de_base(cfg, params, args.rascunho, args.refeita)
        return 0
    if args.so_controles:
        executar_so_controles(cfg, params, args.rascunho)
        return 0
    executar_etapa(cfg, params, args.etapa, args.rascunho, args.refeita)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
