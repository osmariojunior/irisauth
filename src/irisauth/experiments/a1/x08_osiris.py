"""X08 — OSIRIS v4.1 em contêiner Docker, nos mesmos pares do E1, como reserva do X07 [EXTENSÃO, post hoc].

Especificação fixada por SHA-256: ``docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md`` (seção 7
do plano ``docs/registros/extensao_a1_20261120/PLANO.md``), seções 4.1, 4.5 a 4.9, 4.11 (definição do X08), 5, 6, 7.1 a
7.12 (com 7.10), 8, 9 e 10. Parâmetros em ``configs/a1_x08_osiris.yaml``; imagem em ``configs/a1_x08_osiris.Dockerfile``.
É um plano de análise fixado em cópia local com hash antes dos escores (novos), sem registro externo. Tudo o que o bloco
produz é descritivo e post hoc: nenhuma regra das seções 1 a 18 de ``docs/protocolo.md`` muda, nenhuma análise
registrada é refeita, nenhum teste de hipótese novo é criado e a decisão registrada do E1 não muda. Código escrito por um
agente de IA em 27/11/2026, a partir da especificação e no padrão do X07 (``x07_comparadores``); não é conferência
independente. Os desvios estão marcados com "DESVIO DA ESPECIFICAÇÃO" e listados em ``DESVIOS_DECLARADOS``.
Verificado por outro agente de IA em 27/11/2026 (não é conferência independente), que fez três mudanças, marcadas no
código: a imagem da queda passa a ser a da última linha de progresso (regra de queda), a etapa conferir_casador exige
a etapa determinismo aprovada, e a origem da montagem das imagens é o caminho real da pasta da base.

O código de terceiros (fontes do OSIRIS, item X1) só roda compilado dentro do contêiner ``osiris-x08``. Toda chamada
ao ``docker`` passa por :class:`DockerX08`, que recusa ``pull``, ``push``, ``login`` e qualquer subcomando ou opção fora
da lista, e só aceita ``docker run`` com ``--rm --network none --read-only --tmpfs /tmp``. A rede só é usada em
``docker build`` (etapa ``construir``). As imagens do CASIA são montadas somente para leitura e entram por uma pasta
plana de vínculos simbólicos; nenhuma imagem é copiada, exibida ou gravada, e nenhuma imagem derivada é gravada.

Etapas (uma por lançamento; a execução do Docker é de quem coordena):

``construir``            confere o item X1 e o Dockerfile, monta e roda ``docker build`` e grava o identificador da
                         imagem, a lista de pacotes, a versão do OpenCV e o SHA-256 do executável.
``controles``            R0 a R8 (números publicados, pelo mesmo caminho de código dos números novos) e a fotografia das
                         árvores registradas (I14). Não usa nada de terceiros nem o Docker.
``piloto``               60 imagens (20 por base, semente 816734938); mede o tempo por imagem, descarta as saídas e
                         aplica a regra de corte (seção 9 e adendo 32) antes de qualquer escore.
``extrair``              uma base por lançamento (``--base``), em blocos de 200 imagens, retomável por bloco, com a regra
                         de queda e repetição, o motivo ``infra`` e o limite de 10 por base.
``determinismo``         200 imagens por base (semente 3444294554), reextraídas em contêiner novo e em ordem embaralhada.
``conferir_casador``     2.000 pares por conjunto (semente 3341122291): casador do projeto contra o executável,
                         |diferença| ≤ 5e-6.
``conferencia_externa``  listas de pares do CVRL, contra a Tabela VII (tolerância de 25%); grava o veredito antes de
                         qualquer métrica nos pares do projeto.
``pontuar``              escores do ``osiris`` nos sete conjuntos de teste e nos cinco de validação.
``avaliar``              seções 4.7 a 4.9, 7.1 a 7.12 com 7.10, ``comum_todos`` de três e de cinco sistemas, tabelas,
                         figuras e relatório; só grava depois de todos os cálculos e controles.

Onde se grava: só em ``results/a1/x08_osiris/`` e ``artifacts/a1/x08_osiris/`` (derivados de
``Path(cfg.paths.results).parent / "a1"`` e ``Path(cfg.paths.artifacts).parent / "a1"``), ou na pasta de rascunho.

Uso oficial (a partir da cópia congelada, uma etapa por lançamento)::

    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.a1.x08_osiris \\
        --config configs/full.yaml --etapa <etapa> [--base thousand|lamp|interval]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import platform
import posixpath
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import yaml

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.a1 import x07_comparadores as x07
from irisauth.experiments.a1 import x08_casador_osiris as cas8
from irisauth.experiments.complementar import comum
from irisauth.metrics import biometric
from irisauth.metrics.bootstrap import Estimate, draw_multiplicities, fold_bootstrap_seeds, repetition_seeds

log = logging.getLogger("irisauth.experiments.a1.x08_osiris")

BLOCO = "x08_osiris"
ARQUIVO_PARAMETROS = "a1_x08_osiris.yaml"
ARQUIVO_DOCKERFILE = "a1_x08_osiris.Dockerfile"
ESPECIFICACAO = x07.ESPECIFICACAO
PLANO = x07.PLANO
ROTULO = x07.ROTULO
QUALIFICADOR = ("É um plano de análise fixado em cópia local com hash antes dos escores (novos), sem registro "
                "externo. Não é análise confirmatória.")
ETAPAS = ("construir", "controles", "piloto", "extrair", "determinismo", "conferir_casador", "conferencia_externa",
          "pontuar", "avaliar")
ETAPAS_COM_DOCKER = ("construir", "piloto", "extrair", "determinismo", "conferir_casador")
SISTEMA = "osiris"
SISTEMA_A = x07.SISTEMA_A
SISTEMA_B = x07.SISTEMA_B
SISTEMAS_X07 = ("hdbif", "arciris")
BASES = x07.BASES
CONJUNTO_DA_BASE = x07.CONJUNTO_DA_BASE
NOMES_BASE = x07.NOMES_BASE
NOMES_SISTEMA = dict(x07.NOMES_SISTEMA)
MOTIVOS_FALHA_LOCAL = ("excecao", "leitura", "infra")
METRICA_EER = x07.METRICA_EER
METRICA_FNMR_01 = x07.METRICA_FNMR_01
MENOS = x07.MENOS
LEITURA_TODOS_3 = "comum_todos"
LEITURA_TODOS_5 = "comum_todos_cinco"
CONTAINER_TRABALHO = "/trabalho"
CONTAINER_IMAGENS = "/trabalho/imagens"
CONTAINER_ENTRADA = "/trabalho/entrada"
FRASES_F = x07.FRASES_F

FRASE_7_10_FTE = ("O OSIRIS não tem indicador de falha de segmentação; a FTE perto de zero é da regra, não do "
                  "desempenho.")
FRASE_7_10_LINHA_DE_BASE = ("O OSIRIS v4.1 é a linha de base clássica; o artigo dá EER de 11,75% para ele no "
                            "Thousand.")
FRASE_7_10_PARAMETROS = ("O OSIRIS rodou com os parâmetros do arquivo distribuído (diâmetro da pupila de 50 a 160 "
                         "pixels e da íris de 160 a 280), sem ajuste a nenhuma das três bases. Um resultado fraco do "
                         "OSIRIS não mede o que ele faria com parâmetros ajustados.")

# Desvios e leituras declarados no código (entram em desvios.json e no relatório).
DESVIOS_DECLARADOS: list[dict] = [
    {"trecho": "seção 4.3, item 2, e seção 10 (configs/a1_x08_osiris.yaml)", "problema": "os SHA-256 completos dos "
     "arquivos de terceiros iriam para o arquivo de parâmetros, mas tests/test_protection_crypto.py recusa 64 "
     "hexadecimais num YAML de configs/ fora da lista de exceções do teste, e editar o teste não cabe a este bloco",
     "o_que_foi_feito": "o YAML guarda prefixos de 16 hexadecimais; o módulo confere o SHA-256 completo de cada "
     "arquivo contra o registro de chegada (downloads/chegada_github.json), cujo prefixo está no YAML, e o da "
     "especificação contra a seção 7 do PLANO.md", "muda_significado": False},
    {"trecho": "seção 6 (saídas)", "problema": "a especificação não diz onde ficam as procedências das etapas "
     "anteriores à avaliar", "o_que_foi_feito": "cada etapa grava a sua em results/a1/x08_osiris/etapas/<etapa>/, "
     "como no X07", "muda_significado": False},
    {"trecho": "seção 4.11, Execução", "problema": "o comando docker run fixado usa a pasta de trabalho "
     "trabalho/<base>; o piloto, o determinismo e a conferência do casador precisam de pastas próprias",
     "o_que_foi_feito": "o mesmo comando, com a mesma montagem /trabalho, sobre tmp/piloto/<base>, "
     "controles/determinismo/<base> e controles/casador/<conjunto>; na conferência do casador a montagem de leitura "
     "é a pasta osiris/<base> (códigos e máscaras), em /trabalho/entrada:ro, no lugar das imagens",
     "muda_significado": False},
    {"trecho": "seção 4.11, Escore (comparação pelo executável)", "problema": "a especificação manda usar a lista de "
     "pares consecutivos que o executável aceita, sem dizer o process.ini dessa execução",
     "o_que_foi_feito": "process.ini derivado do distribuído: Process segmentation/normalization/encoding = no, "
     "Process matching = yes, Load normalized masks = entrada/NormalizedMasks/, Load iris codes = entrada/IrisCodes/, "
     "Save matching scores = Output/MatchingScores.txt e todas as outras chaves Save comentadas; nada mais muda",
     "muda_significado": False},
    {"trecho": "seção 4.11, Blocos e queda do executável", "problema": "'se o executável cair de novo na mesma "
     "imagem' não diz como reconhecer a queda; uma imagem que falha de modo comum no fim da lista também deixa o fim "
     "da lista sem saída", "o_que_foi_feito": "a repetição a partir da primeira imagem sem saída do fim da lista é "
     "sempre feita uma vez, como fixado; na segunda vez, se o executável terminou a lista (linha 'End processing' e "
     "código 0), as imagens do fim sem saída são falhas comuns da R-O (motivo excecao, com a mensagem); só sem esse "
     "fim normal (queda, código diferente de 0 ou tempo limite) a imagem recebe infra. A imagem em que o executável "
     "cai é a da última linha de progresso 'k / N' impressa (ou a primeira do fim sem saída, se não houver linha de "
     "progresso nesse trecho); 'cair de novo na mesma imagem' é cair duas vezes nela; as imagens do fim sem saída "
     "anteriores à da queda são falhas comuns (excecao) e a lista segue da imagem seguinte à queda (correção do "
     "verificador, agente de IA, 27/11/2026)", "muda_significado": True},
    {"trecho": "seção 4.11, regra R-O", "problema": "a regra não trata imagem cujo arquivo não confere com o "
     "manifesto", "o_que_foi_feito": "como no X07, o módulo lê os bytes de cada imagem e confere o content_sha256 "
     "antes de pô-la na lista; se não conferir ou não puder ser lida, ela recebe o motivo leitura e não entra na "
     "lista", "muda_significado": False},
    {"trecho": "seção 4.11, regra R-O, item (a)", "problema": "a falha (a) não tem nome de motivo",
     "o_que_foi_feito": "motivo excecao (com a mensagem do executável), que entra no aviso de falha local como as "
     "exceções do X07; arquivo de saída ilegível também é excecao", "muda_significado": False},
    {"trecho": "seção 4.11, Escore", "problema": "o casador em bits pressupõe códigos e máscaras só com 0 e 255",
     "o_que_foi_feito": "valor fora de {0, 255} num _code.bmp ou _mano.bmp faz a etapa extrair parar (controle "
     "I13 do X08)", "muda_significado": False},
    {"trecho": "seção 4.11, Resto (comum_todos definido duas vezes)", "problema": "os dois comum_todos precisam de "
     "nomes distintos nas tabelas", "o_que_foi_feito": "comum_todos = A, B e osiris; comum_todos_cinco = A, B, "
     "hdbif (com a regra R-H), arciris e osiris, com os escores gravados do X07, conferidos pelo SHA-256 da "
     "procedência do X07", "muda_significado": False},
    {"trecho": "seção 4.11, conferência externa", "problema": "a frase fixada da seção 7.7 fala em 'reproduz' e "
     "'não reproduz'; no X08 o veredito se chama 'mesma ordem de grandeza' ou 'fora da ordem de grandeza'",
     "o_que_foi_feito": "as mesmas frases da seção 7.7, com o nome do veredito do X08, a tolerância dita como 25% do "
     "valor publicado e a frase 'O artigo não diz os parâmetros que usou.' (seção 4.11)", "muda_significado": False},
    {"trecho": "seção 4.11 e seção 7.5 (síntese)", "problema": "a síntese conta hdbif, arciris e osiris; os dois "
     "primeiros já rodaram no X07", "o_que_foi_feito": "os rótulos, as estimativas e os vereditos do HDBIF e do "
     "ArcIris são lidos das tabelas publicadas do X07 (diferencas.csv, falhas_por_base.csv, cruzamento_falhas.csv e "
     "conferencia_externa.json), sem recalcular", "muda_significado": False},
    {"trecho": "seção 9, regra de corte do X08", "problema": "'o piloto de 60 imagens decide se cabe' sem fórmula",
     "o_que_foi_feito": "T = soma, nas três bases, do tempo médio por imagem do piloto (tempo de parede do contêiner "
     "dividido pelas imagens) vezes as imagens da base; cabe se T mais a margem de casamento e análise (2 h, seção "
     "9) for menor ou igual às horas até o prazo (30/11/2026, adendo 32); senão o X08 inteiro é cortado",
     "muda_significado": False},
    {"trecho": "seção 6, contagem_regra_do_artigo.csv", "problema": "a tabela é do HDBIF (regra V-A4)",
     "o_que_foi_feito": "não é gravada no X08", "muda_significado": False},
    {"trecho": "seção 4.10, ordem; seção 9 (veredito já gravado)", "problema": "como no X07",
     "o_que_foi_feito": "a etapa conferencia_externa recusa rodar se já existe conferencia_externa.json",
     "muda_significado": False},
    {"trecho": "seção 4.8 e seção 7, intervalo sem frase de sinal e limiar não finito", "problema": "como no X07",
     "o_que_foi_feito": "as mesmas frases descritivas do X07 (funções reaproveitadas)", "muda_significado": False},
    {"trecho": "seções 4.10 (ordem) e 5 (I10 roda no início da etapa conferencia_externa)", "problema": "no X08 a "
     "igualdade com o executável (seção 4.11) precisa do contêiner, e a conferência externa não",
     "o_que_foi_feito": "a conferência do casador contra o executável é uma etapa própria, conferir_casador, antes da "
     "conferencia_externa; conferencia_externa e pontuar recusam rodar sem ela concluída com todos os controles "
     "aprovados, e ela recusa rodar sem a etapa determinismo (I12) concluída e aprovada nas bases extraídas "
     "(acréscimo do verificador, agente de IA, 27/11/2026, para que a falha de um controle pare a execução, seção 5)",
     "muda_significado": False},
]


class ErroX08(x07.ErroX07):
    """Erro de uso, de integridade ou de ordem das etapas do bloco X08."""


class TravaRecusou(x07.TravaRecusou):
    """Uma trava da seção 9 recusou a etapa."""


class ModoRecusado(x07.ModoRecusado):
    """Modo de execução não permitido."""


class DockerRecusado(ErroX08):
    """A classe Docker recusou um comando (subcomando, opção ou montagem fora da lista)."""


class DockerIndisponivel(ErroX08):
    """O comando docker não existe ou o Docker Desktop não está aberto."""


class ExecutavelFalhou(ErroX08):
    """O executável ou a construção falhou de um modo que para a etapa."""


ControleFalhou = x07.ControleFalhou


# ============================================================================
# Parâmetros, caminhos e utilidades
# ============================================================================

def arquivo_de_parametros(cfg) -> Path:
    """``configs/a1_x08_osiris.yaml`` ao lado do arquivo de configuração usado (o da cópia congelada)."""
    return Path(cfg.config_path).parent / ARQUIVO_PARAMETROS


def arquivo_dockerfile(cfg) -> Path:
    return Path(cfg.config_path).parent / ARQUIVO_DOCKERFILE


def carregar_parametros(cfg) -> dict:
    path = arquivo_de_parametros(cfg)
    if not path.is_file():
        raise ErroX08(f"arquivo de parâmetros não encontrado: {path}")
    dados = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if BLOCO not in dados:
        raise ErroX08(f"{path}: falta a seção {BLOCO!r}")
    return dict(dados[BLOCO])


raiz = x07.raiz
_abs = x07._abs
semente_do_bloco = x07.semente_do_bloco
agora = x07.agora
fmt_pct = x07.fmt_pct
fmt_pp = x07.fmt_pp
_finito = x07._finito


def raizes_do_bloco(cfg) -> tuple[Path, Path]:
    res = _abs(cfg, cfg.paths.results).resolve()
    art = _abs(cfg, cfg.paths.artifacts).resolve()
    return res.parent / "a1" / BLOCO, art.parent / "a1" / BLOCO


def pasta_osiris(cfg, params: Mapping[str, Any]) -> Path:
    return Path(os.path.realpath(_abs(cfg, params["osiris"]["pasta_codigo"])))


def pasta_cvrl(cfg, params: Mapping[str, Any]) -> Path:
    return Path(os.path.realpath(_abs(cfg, params["cvrl"]["pasta_codigo"])))


def sha256_bytes(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


# ============================================================================
# Travas (seção 9)
# ============================================================================

def trava_especificacao(cfg, params: Mapping[str, Any]) -> str:
    """Trava (a): a seção 7 de PLANO.md lista a especificação com o SHA-256 que ela tem no disco (e o prefixo do YAML)."""
    esp = raiz(cfg) / str(params["especificacao"])
    plano = raiz(cfg) / str(params["plano"])
    if not esp.is_file() or not plano.is_file():
        raise TravaRecusou(f"especificação ou plano ausente: {esp} / {plano}")
    obtido = comum.sha256_arquivo(esp)
    prefixo = str(params.get("especificacao_sha256_prefixo") or "")
    if not prefixo or not obtido.startswith(prefixo):
        raise TravaRecusou(f"o SHA-256 da especificação no disco ({obtido}) não começa por {prefixo!r} "
                           f"({ARQUIVO_PARAMETROS})")
    secao = x07._secao(plano.read_text(encoding="utf-8"), "7")
    nome = Path(str(params["especificacao"])).name
    if not any(nome in linha and obtido in linha for linha in secao.splitlines()):
        raise TravaRecusou(f"a seção 7 de {params['plano']} não lista {nome} com o SHA-256 {obtido}")
    return obtido


ITENS_DO_X08 = ("X1", "X2", "X3")


def trava_itens(params: Mapping[str, Any], itens: Sequence[str] = ITENS_DO_X08) -> None:
    """Trava (c): nenhum item usado com ``download_autorizado: false``."""
    tabela = params["osiris"]["itens"]
    negados = [i for i in itens if not bool((tabela.get(i) or {}).get("download_autorizado", False))]
    if negados:
        raise TravaRecusou(f"itens usados sem autorização de download: {negados}")


def aplicar_travas(cfg, params: Mapping[str, Any], etapa: str) -> dict:
    """No perfil completo: (a) sempre; (b) e (c) em toda etapa que não seja ``controles``."""
    perfil = common.profile_info(cfg)
    out: dict[str, Any] = {"perfil_completo": bool(perfil["is_result"])}
    if not perfil["is_result"]:
        out["aplicadas"] = False
        return out
    out["especificacao_sha256"] = trava_especificacao(cfg, params)
    if etapa != "controles":
        try:
            out["autorizacao_do_autor"] = x07.trava_autorizacao(cfg, params)
        except x07.TravaRecusou as exc:
            raise TravaRecusou(str(exc)) from exc
        trava_itens(params)
        out["itens"] = list(ITENS_DO_X08)
    out["aplicadas"] = True
    return out


# ============================================================================
# Execução: pastas, rótulo, procedência e tentativas
# ============================================================================

class ExecucaoX08(x07.ExecucaoX07):
    """Uma etapa do X08: a classe de execução do X07 (que herda de ``comum.Execucao``), com as árvores, o arquivo de
    parâmetros e a procedência do X08. Construtor próprio, que não chama o de nenhuma classe-mãe (seção 10)."""

    def __init__(self, cfg, etapa: str, parametros: Mapping[str, Any] | None = None, rascunho: Path | None = None,
                 sufixo: str | None = None, docker: "DockerX08 | None" = None) -> None:
        if etapa not in ETAPAS:
            raise ErroX08(f"etapa desconhecida: {etapa!r} (use uma de {ETAPAS})")
        self.cfg = cfg
        self.modulo = BLOCO
        self.etapa = etapa
        self.rotulo_etapa = etapa if not sufixo else f"{etapa}_{sufixo}"
        self.parametros = dict(parametros) if parametros is not None else carregar_parametros(cfg)
        self.perfil = common.profile_info(cfg)
        self.inicio = common.now_iso()
        self._t0 = time.time()
        self._entradas: dict[str, Path] = {}
        self._controles: list[dict] = []
        self._saidas: list[str] = []
        self._finalizada = False
        self.extras: dict[str, Any] = {}
        self.lancador = None
        self.verificador_pip = None
        self._docker = docker
        completo = bool(self.perfil["is_result"])
        congelado = comum._codigo_congelado()
        res_bloco, art_bloco = raizes_do_bloco(cfg)
        if rascunho is not None:
            base = Path(rascunho).expanduser().resolve()
            for arvore in (raiz(cfg) / "results", raiz(cfg) / "artifacts", _abs(cfg, cfg.paths.results),
                           _abs(cfg, cfg.paths.artifacts)):
                if comum._dentro(base, arvore):
                    raise ModoRecusado(f"a pasta de rascunho ({base}) não pode ficar dentro de {arvore}")
            if completo and etapa != "controles":
                raise ModoRecusado("no perfil completo, --rascunho só é aceito na etapa controles: nenhuma imagem do "
                                   "CASIA passa pelo executável de terceiros fora da execução oficial")
            self.oficial = False
            self.dir_bloco = base / BLOCO
            self.dir_artefatos = base / BLOCO / "artefatos"
        else:
            if not completo:
                raise ModoRecusado("fora do perfil completo, toda execução deste bloco exige --rascunho <pasta>")
            if congelado is None:
                raise comum.ExecucaoNaoCongelada(
                    "a saída oficial do bloco X08 só é gravada a partir de uma cópia congelada: use scripts/run_frozen.sh "
                    f"execucoes/<cópia> -m irisauth.experiments.a1.{BLOCO} --config configs/full.yaml --etapa {etapa}")
            self.oficial = True
            self.dir_bloco = res_bloco
            self.dir_artefatos = art_bloco
        # DESVIO DA ESPECIFICAÇÃO (seção 6): cada etapa grava a sua procedência em etapas/<etapa>/ (como no X07).
        self.dir_saida = self.dir_bloco if etapa == "avaliar" else self.dir_bloco / "etapas" / self.rotulo_etapa
        self.codigo_id, self.codigo_dir = congelado if congelado else (None, None)
        self._marcado = False

    @property
    def docker(self) -> "DockerX08":
        if self._docker is None:
            d = self.parametros["docker"]
            self._docker = DockerX08(str(d["imagem"]), [self.dir_artefatos], binario=str(d.get("binario", "docker")))
        return self._docker

    def json_bloco(self, nome: str, payload: Mapping[str, Any]) -> Path:
        p = self.caminho_bloco(nome)
        common.write_json(p, {"rotulo": self.rotulo, "bloco": BLOCO, "etapa": self.etapa, "plano": PLANO,
                              "especificacao": ESPECIFICACAO, **payload})
        return p

    def json(self, nome: str, payload: Any) -> Path:
        p = self.caminho(nome)
        corpo = {"rotulo": self.rotulo, "bloco": BLOCO, "etapa": self.etapa, "plano": PLANO,
                 "especificacao": ESPECIFICACAO}
        if isinstance(payload, Mapping):
            corpo.update(payload)
        else:
            corpo["dados"] = payload
        common.write_json(p, corpo)
        self._anotar(p)
        return p

    def relatorio(self, titulo: str, corpo_md: str, nome: str = "relatorio.md") -> Path:
        codigo = (f"cópia congelada `{Path(self.codigo_dir).name}`, CODIGO_ID `{self.codigo_id}`"
                  if self.codigo_id else "repositório de trabalho (sem cópia congelada)")
        linhas = [
            f"# {titulo} [{self.rotulo}]", "",
            f"> **Extensão experimental, post hoc.** Definida em `{ESPECIFICACAO}` (bloco X08 do plano `{PLANO}`), "
            f"depois de todos os resultados do projeto já terem sido vistos, inclusive os do X07. {QUALIFICADOR} Não cria "
            "teste de hipótese e não muda nenhuma decisão registrada em `docs/protocolo.md`. Código escrito por agente "
            "de IA; nada aqui é conferência independente.",
            ">",
            f"> Código: {codigo}. Gerado em {self.inicio}. Procedência das entradas em `PROCEDENCIA.json`.",
        ]
        if self.perfil["warning"]:
            linhas += [">", f"> **{self.perfil['warning']}**"]
        if not self.oficial:
            linhas += [">", f"> **{comum.ROTULO_RASCUNHO.upper()}.**"]
        linhas += ["", corpo_md.rstrip(), ""]
        p = self.caminho(nome)
        common.atomic_write_text(p, "\n".join(linhas))
        self._anotar(p)
        return p

    def _gravar_procedencia(self, concluida: bool, resumo: Any = None) -> Path:
        self._antes_de_gravar()
        params_file = arquivo_de_parametros(self.cfg)
        plano = raiz(self.cfg) / str(self.parametros.get("plano", PLANO))
        esp =raiz(self.cfg) / str(self.parametros.get("especificacao", ESPECIFICACAO))
        dockerfile = arquivo_dockerfile(self.cfg)
        payload = {
            "rotulo": self.rotulo, "bloco": BLOCO, "etapa": self.rotulo_etapa, "plano": PLANO,
            "especificacao": ESPECIFICACAO, "oficial": self.oficial, "concluida": bool(concluida),
            "perfil": self.perfil["profile"], "resultado_experimental": bool(self.perfil["is_result"] and self.oficial),
            "codigo_id": self.codigo_id,
            "codigo_dir": self._relativo(Path(self.codigo_dir)) if self.codigo_dir else None,
            "iniciada_em": self.inicio, "terminada_em": common.now_iso(), "segundos": round(time.time() - self._t0, 1),
            "parametros": self.parametros, "arquivo_de_parametros": self._relativo(params_file),
            "arquivo_de_parametros_sha256": comum.sha256_arquivo(params_file) if params_file.is_file() else None,
            "dockerfile_sha256": comum.sha256_arquivo(dockerfile) if dockerfile.is_file() else None,
            # Adendo 15, item (f): a procedência grava o SHA-256 do PLANO.md lido.
            "plano_sha256": comum.sha256_arquivo(plano) if plano.is_file() else None,
            "especificacao_sha256": comum.sha256_arquivo(esp) if esp.is_file() else None,
            "entradas": {rel: comum.sha256_arquivo(q) for rel, q in sorted(self._entradas.items())},
            "controles": self._controles, "saidas": sorted(self._saidas),
            "ambiente": {"python": platform.python_version(), "numpy": np.__version__,
                         "plataforma": platform.platform(), "comando": " ".join(sys.argv),
                         "carga_do_sistema": common.load_average()},
            "resumo": resumo,
        }
        payload.update(self.extras)
        if concluida:
            p = self.dir_saida / "PROCEDENCIA.json"
        else:
            carimbo = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            p = self.dir_bloco / "tentativas" / f"{self.rotulo_etapa}_{carimbo}_{os.getpid()}" / "PROCEDENCIA.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        common.write_json(p, payload)
        return p


# ============================================================================
# Docker (seção 4.11): só os comandos da lista
# ============================================================================

SUBCOMANDOS_PERMITIDOS = ("build", "run", "image", "info", "version", "ps", "kill")
SUBCOMANDOS_VEDADOS = ("pull", "push", "login", "logout", "commit", "import", "load", "save", "export", "tag",
                       "buildx", "builder", "compose", "exec", "cp", "create", "start", "restart", "network",
                       "volume", "plugin", "context", "system", "manifest", "trust", "rmi", "rm", "search", "swarm",
                       "service", "stack", "secret", "config", "node", "container", "update", "attach", "commit")
OPCOES_BUILD = {"--platform": 1, "-f": 1, "-t": 1, "--progress": 1, "--iidfile": 1}
OPCOES_RUN = {"--rm": 0, "--network": 1, "--read-only": 0, "--tmpfs": 1, "-v": 1}


@dataclass
class ResultadoDocker:
    codigo: int | None        # None: tempo limite (o contêiner foi derrubado)
    saida: str
    segundos: float


def executor_padrao(comando: Sequence[str], log_path: Path | None, tempo_limite_s: float) -> tuple[int | None, str]:
    """Roda ``comando`` sem shell. Com ``log_path``, a saída vai para o arquivo (e é devolvida); repassa SIGTERM e
    SIGINT ao cliente ``docker`` e não deixa processo órfão. Devolve ``(código ou None no tempo limite, saída)``."""
    env = dict(os.environ)
    if log_path is None:
        try:
            r = subprocess.run(list(comando), capture_output=True, text=True, timeout=float(tempo_limite_s),
                               check=False, stdin=subprocess.DEVNULL, env=env)
        except FileNotFoundError:
            raise DockerIndisponivel(f"comando não encontrado: {comando[0]}") from None
        except subprocess.TimeoutExpired:
            return None, ""
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    inicio = log_path.stat().st_size if log_path.is_file() else 0
    with open(log_path, "a", encoding="utf-8") as saida:
        try:
            processo = subprocess.Popen(list(comando), stdout=saida, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        env=env)
        except FileNotFoundError:
            raise DockerIndisponivel(f"comando não encontrado: {comando[0]}") from None
        anterior = None
        principal = threading.current_thread() is threading.main_thread()
        if principal:
            def handler(signum, _frame):
                raise KeyboardInterrupt(f"sinal {signal.Signals(signum).name}")

            anterior = signal.signal(signal.SIGTERM, handler)
        try:
            codigo: int | None = processo.wait(timeout=float(tempo_limite_s))
        except subprocess.TimeoutExpired:
            processo.terminate()
            try:
                processo.wait(timeout=30)
            except subprocess.TimeoutExpired:
                processo.kill()
                processo.wait()
            codigo = None
        except KeyboardInterrupt:
            if processo.poll() is None:
                processo.terminate()
                try:
                    processo.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    processo.kill()
                    processo.wait()
            raise
        finally:
            if principal and anterior is not None:
                signal.signal(signal.SIGTERM, anterior)
    with open(log_path, "rb") as f:
        f.seek(inicio)
        texto = f.read().decode("utf-8", errors="replace")
    return codigo, texto


class DockerX08:
    """Executa ``docker`` com lista de argumentos (sem shell) e recusa tudo o que não esteja na lista.

    * Subcomandos: só ``build``, ``run``, ``image inspect``, ``info``, ``version``, ``ps`` e ``kill``. ``pull``,
      ``push``, ``login`` e os demais são recusados.
    * ``build``: só ``--platform linux/arm64``, ``-f``, ``-t <imagem>``, ``--progress`` e ``--iidfile`` (dentro da
      pasta de artefatos), e um contexto. É o único comando com rede (seção 4.11).
    * ``run``: exige ``--rm``, ``--network none``, ``--read-only`` e ``--tmpfs /tmp``; aceita só ``-v``; toda
      montagem que não termina em ``:ro`` tem de ter a origem dentro das pastas graváveis (a pasta de artefatos do
      bloco) e o destino em ``/trabalho``; a imagem tem de ser ``osiris-x08``.
    * Num tempo limite ou numa interrupção, derruba os contêineres da imagem (``ps`` e ``kill``).
    """

    def __init__(self, imagem: str, raizes_gravaveis: Sequence[Path],
                 executor: Callable[[Sequence[str], Path | None, float], tuple[int | None, str]] | None = None,
                 binario: str = "docker") -> None:
        self.imagem = str(imagem)
        self.raizes_gravaveis = [Path(os.path.realpath(p)) for p in raizes_gravaveis]
        self.executor = executor or executor_padrao
        self.binario = binario
        self.historico: list[list[str]] = []

    # -- conferência ---------------------------------------------------------------------------------

    def _gravavel(self, caminho: str) -> bool:
        p = Path(os.path.realpath(caminho))
        return any(comum._dentro(p, r) for r in self.raizes_gravaveis)

    @staticmethod
    def _opcoes(args: Sequence[str], permitidas: Mapping[str, int], ate_posicional: bool
                ) -> tuple[list[tuple[str, str | None]], list[str]]:
        opcoes: list[tuple[str, str | None]] = []
        i = 0
        while i < len(args):
            a = args[i]
            if a.startswith("-"):
                if "=" in a or a not in permitidas:
                    raise DockerRecusado(f"opção recusada: {a!r}")
                n = permitidas[a]
                if n:
                    if i + 1 >= len(args):
                        raise DockerRecusado(f"opção sem valor: {a}")
                    opcoes.append((a, args[i + 1]))
                    i += 2
                else:
                    opcoes.append((a, None))
                    i += 1
                continue
            if ate_posicional:
                return opcoes, list(args[i:])
            return opcoes, list(args[i:])
        return opcoes, []

    def conferir(self, argumentos: Sequence[str]) -> None:
        a = [str(x) for x in argumentos]
        if not a:
            raise DockerRecusado("comando docker vazio")
        sub = a[0]
        if sub in SUBCOMANDOS_VEDADOS or sub not in SUBCOMANDOS_PERMITIDOS:
            raise DockerRecusado(f"este bloco nunca executa 'docker {sub}'")
        if any(x in ("pull", "push", "login") for x in a[:3]):
            raise DockerRecusado("pull, push e login são recusados")
        resto = a[1:]
        if sub == "build":
            ops, pos = self._opcoes(resto, OPCOES_BUILD, True)
            d = dict(ops)
            if len(ops) != len(d):
                raise DockerRecusado("opção repetida no docker build")
            if d.get("--platform") != "linux/arm64" or d.get("-t") != self.imagem or "-f" not in d:
                raise DockerRecusado("docker build só com --platform linux/arm64, -t <imagem do bloco> e -f")
            if "--iidfile" in d and not self._gravavel(str(d["--iidfile"])):
                raise DockerRecusado("--iidfile fora da pasta de artefatos do bloco")
            if len(pos) != 1:
                raise DockerRecusado("docker build com um contexto, e só um")
            return
        if sub == "run":
            ops, pos = self._opcoes(resto, OPCOES_RUN, True)
            nomes = [o for o, _ in ops]
            if nomes.count("--network") != 1 or dict(ops).get("--network") != "none":
                raise DockerRecusado("docker run só com --network none")
            for obrig in ("--rm", "--read-only"):
                if nomes.count(obrig) != 1:
                    raise DockerRecusado(f"docker run exige {obrig}")
            if [v for o, v in ops if o == "--tmpfs"] != ["/tmp"]:
                raise DockerRecusado("docker run exige --tmpfs /tmp, e só ele")
            for o, v in ops:
                if o != "-v":
                    continue
                partes = str(v).split(":")
                if len(partes) not in (2, 3) or (len(partes) == 3 and partes[2] != "ro"):
                    raise DockerRecusado(f"montagem recusada: {v!r}")
                origem, destino = partes[0], partes[1]
                if not posixpath.normpath(destino).startswith(CONTAINER_TRABALHO):
                    raise DockerRecusado(f"destino de montagem fora de {CONTAINER_TRABALHO}: {destino}")
                if len(partes) == 2 and not self._gravavel(origem):
                    raise DockerRecusado(f"montagem gravável fora da pasta de artefatos do bloco: {origem}")
            if not pos or pos[0] != self.imagem:
                raise DockerRecusado(f"docker run só com a imagem {self.imagem}")
            return
        if sub == "image":
            if resto[:1] != ["inspect"] or len(resto) < 2 or resto[1] != self.imagem:
                raise DockerRecusado("só 'docker image inspect <imagem do bloco>'")
            extra = resto[2:]
            if extra and (len(extra) != 2 or extra[0] != "--format"):
                raise DockerRecusado("docker image inspect só com --format")
            return
        if sub in ("info", "version"):
            if resto and (len(resto) != 2 or resto[0] != "--format"):
                raise DockerRecusado(f"docker {sub} só com --format")
            return
        if sub == "ps":
            if resto != ["-q", "--filter", f"ancestor={self.imagem}"]:
                raise DockerRecusado("docker ps só com -q --filter ancestor=<imagem do bloco>")
            return
        if sub == "kill":
            if not resto or not all(re.fullmatch(r"[0-9a-f]{12,64}", x) for x in resto):
                raise DockerRecusado("docker kill só com identificadores de contêiner")
            return
        raise DockerRecusado(f"subcomando não tratado: {sub}")  # pragma: no cover

    # -- execução ------------------------------------------------------------------------------------

    def rodar(self, argumentos: Sequence[str], *, log: Path | None = None, tempo_limite_s: float = 120.0
              ) -> ResultadoDocker:
        self.conferir(argumentos)
        comando = [self.binario, *[str(x) for x in argumentos]]
        self.historico.append(list(comando))
        if log is not None:
            Path(log).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            codigo, saida = self.executor(comando, log, float(tempo_limite_s))
        except DockerIndisponivel:
            raise
        except BaseException:
            if str(argumentos[0]) == "run":
                self.derrubar()
            raise
        if codigo is None and str(argumentos[0]) == "run":
            self.derrubar()
        return ResultadoDocker(codigo, saida, time.perf_counter() - t0)

    def derrubar(self) -> list[str]:
        """Derruba os contêineres da imagem do bloco que ainda estejam rodando."""
        try:
            r = self.rodar(["ps", "-q", "--filter", f"ancestor={self.imagem}"], tempo_limite_s=60)
            ids = [x for x in (r.saida or "").split() if re.fullmatch(r"[0-9a-f]{12,64}", x)]
            if ids:
                self.rodar(["kill", *ids], tempo_limite_s=60)
            return ids
        except Exception:  # pragma: no cover - limpeza de melhor esforço
            return []

    # -- consultas -----------------------------------------------------------------------------------

    def exigir(self, argumentos: Sequence[str], o_que: str, tempo_limite_s: float = 120.0) -> str:
        r = self.rodar(argumentos, tempo_limite_s=tempo_limite_s)
        if r.codigo != 0:
            raise DockerIndisponivel(f"{o_que} falhou (código {r.codigo}): {' '.join(r.saida.split())[-300:]}")
        return r.saida.strip()

    def memoria_total(self) -> int:
        t = self.exigir(["info", "--format", "{{.MemTotal}}"], "docker info (o Docker Desktop está aberto?)")
        try:
            return int(t.split()[0])
        except (ValueError, IndexError):
            raise ErroX08(f"docker info devolveu memória ilegível: {t!r}") from None

    def versao(self) -> str:
        r = self.rodar(["version", "--format", "{{.Server.Version}}"])
        return r.saida.strip() if r.codigo == 0 else "n/d"

    def id_da_imagem(self) -> str | None:
        r = self.rodar(["image", "inspect", self.imagem, "--format", "{{.Id}}"])
        return r.saida.strip() if r.codigo == 0 and r.saida.strip() else None

    def arquitetura(self) -> str:
        return self.exigir(["image", "inspect", self.imagem, "--format", "{{.Architecture}}"], "docker image inspect")

    def cat(self, caminho: str) -> str:
        return self.exigir(["run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", self.imagem, "cat",
                            caminho], f"leitura de {caminho} na imagem")


def comando_build(dockerfile: Path, contexto: Path, imagem: str, plataforma: str, iidfile: Path) -> list[str]:
    return ["build", "--platform", plataforma, "--progress", "plain", "-f", str(dockerfile), "-t", imagem,
            "--iidfile", str(iidfile), str(contexto)]


def comando_extracao(imagens_host: Path, trabalho_host: Path, imagem: str, executavel: str) -> list[str]:
    """O comando da seção 4.11, exatamente (sem o ``docker`` do começo)."""
    return ["run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp",
            "-v", f"{imagens_host}:{CONTAINER_IMAGENS}:ro", "-v", f"{trabalho_host}:{CONTAINER_TRABALHO}",
            imagem, executavel, CONTAINER_TRABALHO + "/"]


def comando_casamento(entrada_host: Path, trabalho_host: Path, imagem: str, executavel: str) -> list[str]:
    """Comando da comparação pelo executável: o mesmo da seção 4.11, com a montagem de leitura em /trabalho/entrada."""
    return ["run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp",
            "-v", f"{entrada_host}:{CONTAINER_ENTRADA}:ro", "-v", f"{trabalho_host}:{CONTAINER_TRABALHO}",
            imagem, executavel, CONTAINER_TRABALHO + "/"]


# ============================================================================
# Terceiros (I1), registro de chegada e Dockerfile
# ============================================================================

def registro_de_chegada(ex: ExecucaoX08) -> dict[str, dict]:
    """Entradas do registro de chegada (``chegada_github.json``), por (repositório, caminho), com o prefixo conferido."""
    p = ex.parametros
    path = ex.entrada(_abs(ex.cfg, p["osiris"]["registro_de_chegada"]))
    sha = comum.sha256_arquivo(path)
    ex.booleano("I1", f"registro de chegada: SHA-256 começa por {p['osiris']['registro_de_chegada_sha256_prefixo']}",
                sha.startswith(str(p["osiris"]["registro_de_chegada_sha256_prefixo"])), "configs/a1_x08_osiris.yaml")
    dados = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for it in dados.get("itens", []):
        out[f"{it.get('repositorio')}::{it.get('caminho')}"] = dict(it)
    return out


def conferir_arquivos(ex: ExecucaoX08, pasta: Path, repositorio: str, arquivos: Sequence[Mapping[str, Any]],
                      chegada: Mapping[str, dict], codigo: str = "I1", exigir_lista_fechada: bool = False) -> None:
    """Tamanho, prefixo e SHA-256 completo (do registro de chegada) de cada arquivo; sem vínculo simbólico."""
    for a in arquivos:
        rel = str(a["caminho"])
        f = pasta / rel
        ok = f.is_file() and not f.is_symlink()
        reg = chegada.get(f"{repositorio}::{rel}") or {}
        ex.conferir(codigo, f"{rel}: tamanho", f.stat().st_size if ok else None, int(a["bytes"]), 0.0, "seção 4.2")
        sha = comum.sha256_arquivo(f) if ok else None
        ex.conferir(codigo, f"{rel}: SHA-256 igual ao do registro de chegada", sha, reg.get("sha256"), 0.0,
                    "downloads/chegada_github.json")
        ex.booleano(codigo, f"{rel}: prefixo do SHA-256 ({a['sha256_prefixo']})",
                    bool(sha) and str(sha).startswith(str(a["sha256_prefixo"])), "configs/a1_x08_osiris.yaml")
        ex.booleano(codigo, f"{rel}: registro de chegada ok", bool(reg.get("ok")), "downloads/chegada_github.json")
    if exigir_lista_fechada:
        achados = sorted(str(q.relative_to(pasta)) for q in pasta.rglob("*") if q.is_file() or q.is_symlink())
        ex.conferir(codigo, "nenhum arquivo a mais na pasta do OSIRIS", achados, sorted(str(a["caminho"]) for a in arquivos),
                    0.0, "seção 4.2, item X1")


def conferir_osiris(ex: ExecucaoX08) -> dict[str, dict]:
    p = ex.parametros
    chegada = registro_de_chegada(ex)
    conferir_arquivos(ex, pasta_osiris(ex.cfg, p), str(p["osiris"]["repositorio"]), p["osiris"]["arquivos"], chegada,
                      exigir_lista_fechada=True)
    return chegada


def resumo_da_imagem_base(ex: ExecucaoX08) -> str:
    """Resumo (``sha256:…``) da imagem base do registro de chegada do Docker, com o prefixo do registro conferido."""
    d = ex.parametros["docker"]
    path = ex.entrada(_abs(ex.cfg, d["registro_imagem_base"]))
    sha = comum.sha256_arquivo(path)
    ex.booleano("I2", f"registro da imagem base: SHA-256 começa por {d['registro_imagem_base_sha256_prefixo']}",
                sha.startswith(str(d["registro_imagem_base_sha256_prefixo"])), "configs/a1_x08_osiris.yaml")
    dados = json.loads(path.read_text(encoding="utf-8"))
    for it in dados.get("itens", []):
        if it.get("imagem") == d["imagem_base"]:
            return str(it.get("repo_digest") or it.get("id") or "").split("@")[-1]
    raise ErroX08(f"a imagem {d['imagem_base']} não está em {d['registro_imagem_base']}")


def conferir_dockerfile(ex: ExecucaoX08) -> dict:
    d = ex.parametros["docker"]
    path = ex.entrada(arquivo_dockerfile(ex.cfg))
    texto = path.read_text(encoding="utf-8")
    froms = [l.strip() for l in texto.splitlines() if l.strip().upper().startswith("FROM ")]
    resumo = resumo_da_imagem_base(ex)
    esperado = f"FROM --platform={d['plataforma']} {d['imagem_base']}@{resumo}"
    ex.conferir("I2", "Dockerfile: uma linha FROM, com a imagem base e o resumo do registro de chegada", froms,
                [esperado], 0.0, "seção 4.11; downloads/chegada_docker.json")
    regra = "g++ OsiMain.cpp OsiManager.cpp OsiEye.cpp OsiProcessings.cpp OsiCircle.cpp -o osiris $(pkg-config opencv --cflags --libs)"
    ex.booleano("I2", "Dockerfile: compilação pela regra do src/makefile", regra in texto, "seção 4.11")
    ex.booleano("I2", "Dockerfile: libopencv-dev 2.4.9.1+dfsg-1.5ubuntu1.1", "libopencv-dev=2.4.9.1+dfsg-1.5ubuntu1.1" in texto,
                "seção 4.2, item X3")
    return {"sha256": comum.sha256_arquivo(path), "from": froms, "resumo_imagem_base": resumo}


# ============================================================================
# process.ini, parâmetros, lista e vínculos (seção 4.11)
# ============================================================================

def _chave_da_linha(linha: str) -> tuple[bool, str, str] | None:
    s = linha.strip()
    comentada = s.startswith("#")
    t = s.lstrip("#").strip()
    if "=" not in t:
        return None
    k, v = t.split("=", 1)
    return comentada, k.strip(), v.strip()


def ler_ini(texto: str) -> dict[str, str]:
    """As chaves ativas como ``OsiManager::loadConfiguration`` as lê (tudo depois de ``#`` é comentário)."""
    out = {}
    for linha in texto.splitlines():
        pos = linha.find("#")
        if pos >= 0:
            linha = linha[:pos]
        if "=" not in linha:
            continue
        k, v = linha.split("=", 1)
        k, v = k.strip(), v.strip()
        if k and v:
            out[k] = v
    return out


def process_ini_da_extracao(distribuido: str, chaves_comentadas: Sequence[str]) -> str:
    """O ``process.ini`` distribuído com só as chaves de gravação da imagem derivada comentadas (seção 4.11)."""
    out, achadas = [], set()
    for linha in distribuido.splitlines(keepends=True):
        info = _chave_da_linha(linha)
        if info and not info[0] and info[1] in chaves_comentadas:
            out.append("#" + linha)
            achadas.add(info[1])
        else:
            out.append(linha)
    if achadas != set(chaves_comentadas):
        raise ErroX08(f"process.ini: chaves a comentar não encontradas: {sorted(set(chaves_comentadas) - achadas)}")
    return "".join(out)


def process_ini_do_casamento(distribuido: str, entrada: str, arquivo_de_escores: str) -> str:
    """DESVIO DA ESPECIFICAÇÃO (seção 4.11, comparação pelo executável): o distribuído com o processamento trocado
    para só a comparação, as entradas em ``entrada/`` e todas as chaves ``Save`` comentadas, salvo a dos escores."""
    novos = {"Process segmentation": "no", "Process normalization": "no", "Process encoding": "no",
             "Process matching": "yes", "Load normalized masks": f"{entrada}/NormalizedMasks/",
             "Load iris codes": f"{entrada}/IrisCodes/", "Save matching scores": arquivo_de_escores}
    out, feitos = [], set()
    for linha in distribuido.splitlines(keepends=True):
        info = _chave_da_linha(linha)
        fim = "\n" if linha.endswith("\n") else ""
        if info and info[1] in novos:
            out.append(f"{info[1]} = {novos[info[1]]}{fim}")
            feitos.add(info[1])
        elif info and not info[0] and info[1].startswith("Save "):
            out.append("#" + linha)
        else:
            out.append(linha)
    if feitos != set(novos):
        raise ErroX08(f"process.ini: chaves não encontradas para a comparação: {sorted(set(novos) - feitos)}")
    return "".join(out)


def conferir_ini_da_extracao(ex: ExecucaoX08, texto: str) -> None:
    """Os valores ativos do process.ini da extração são os da seção 4.11."""
    v = ler_ini(texto)
    e = ex.parametros["execucao"]
    esperado = {"Process segmentation": "yes", "Process normalization": "yes", "Process encoding": "yes",
                "Process matching": "no", "Use the mask provided by osiris": "yes",
                "Load List of images": e["lista_de_imagens"], "Load original images": e["pasta_de_imagens"] + "/",
                "Minimum diameter for pupil": "50", "Maximum diameter for pupil": "160",
                "Minimum diameter for iris": "160", "Maximum diameter for iris": "280",
                "Width of normalized image": "512", "Height of normalized image": "64",
                "Load Gabor filters": "OsirisParam/filters.txt", "Load Application points": "OsirisParam/points.txt",
                "Save contours parameters": e["saidas"]["parametros"]["pasta"] + "/",
                "Save normalized masks": e["saidas"]["mascara_normalizada"]["pasta"] + "/",
                "Save iris codes": e["saidas"]["codigo"]["pasta"] + "/",
                "Suffix for parameters": e["saidas"]["parametros"]["sufixo"],
                "Suffix for normalized masks": e["saidas"]["mascara_normalizada"]["sufixo"],
                "Suffix for iris codes": e["saidas"]["codigo"]["sufixo"]}
    for k, val in esperado.items():
        ex.conferir("I2", f"process.ini da extração: {k}", v.get(k), val, 0.0, "seção 4.11")
    for k in e["chaves_comentadas"]:
        ex.conferir("I2", f"process.ini da extração: {k} comentada", v.get(k), None, 0.0, "seção 4.11")


@dataclass
class ParametrosOSIRIS:
    distribuido: str
    filtros_bytes: bytes
    pontos_bytes: bytes
    n_filtros: int
    pontos: np.ndarray
    info_pontos: dict


def ler_parametros_osiris(ex: ExecucaoX08) -> ParametrosOSIRIS:
    p = ex.parametros["osiris"]
    pasta = pasta_osiris(ex.cfg, ex.parametros)
    dist = (pasta / p["process_ini"]).read_bytes()
    fil = (pasta / p["filtros"]).read_bytes()
    pts = (pasta / p["pontos"]).read_bytes()
    pontos, info = cas8.pontos_de_aplicacao(pts.decode("utf-8"))
    return ParametrosOSIRIS(dist.decode("utf-8"), fil, pts, cas8.numero_de_filtros(fil.decode("utf-8")), pontos, info)


def _escrever_conferido(destino: Path, dados: bytes) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(dados)
    if sha256_bytes(destino.read_bytes()) != sha256_bytes(dados):
        raise ErroX08(f"cópia de parâmetro divergente: {destino}")


def preparar_trabalho(ex: ExecucaoX08, trabalho: Path, po: ParametrosOSIRIS, ini: str) -> None:
    """Pasta de trabalho de uma execução: process.ini, OsirisParam/, pastas de saída, a pasta plana e o ponto de
    montagem das imagens. Os parâmetros são copiados dos arquivos conferidos (são texto de terceiros, não imagens)."""
    e = ex.parametros["execucao"]
    trabalho.mkdir(parents=True, exist_ok=True)
    common.atomic_write_text(trabalho / "process.ini", ini)
    _escrever_conferido(trabalho / "OsirisParam" / "filters.txt", po.filtros_bytes)
    _escrever_conferido(trabalho / "OsirisParam" / "points.txt", po.pontos_bytes)
    for s in e["saidas"].values():
        (trabalho / s["pasta"]).mkdir(parents=True, exist_ok=True)
    (trabalho / e["pasta_de_imagens"]).mkdir(parents=True, exist_ok=True)
    (trabalho / "imagens").mkdir(parents=True, exist_ok=True)
    (trabalho / "entrada").mkdir(parents=True, exist_ok=True)


def limpar_pasta_plana(pasta: Path) -> None:
    for q in pasta.iterdir() if pasta.is_dir() else []:
        if not q.is_symlink():
            raise ErroX08(f"a pasta plana de vínculos tem um arquivo que não é vínculo: {q}")
        q.unlink()


@dataclass
class Item:
    """Uma imagem a processar: linha do manifesto, nome (último componente do ``image_id``), caminho dentro da
    montagem das imagens e caminho no hospedeiro (só para conferir os bytes)."""

    linha: int
    nome: str
    dentro: str
    hospedeiro: Path
    sha256: str


def itens_do_manifesto(ex: ExecucaoX08, base: str) -> tuple[list[Item], Path]:
    """Itens da base, na ordem do manifesto, e a pasta da base dentro de ``paths.raw`` (montada em /trabalho/imagens)."""
    mani = layout.load_manifest(ex.cfg, base)
    ex.entrada(layout.manifest_path(ex.cfg, base))
    rels = mani["rel_path"].astype(str).tolist()
    primeiros = sorted({r.split("/", 1)[0] for r in rels})
    if len(primeiros) != 1 or any("/" not in r for r in rels):
        raise ErroX08(f"{base}: o rel_path do manifesto não tem uma única pasta da base ({primeiros[:3]})")
    raw = Path(os.path.realpath(_abs(ex.cfg, ex.cfg.paths.raw)))
    # Verificador (27/11/2026): a origem da montagem somente leitura é o caminho real da pasta da base.
    pasta = Path(os.path.realpath(raw / primeiros[0]))
    ids = mani["image_id"].astype(str).tolist()
    nomes = [i.rsplit("/", 1)[-1] for i in ids]
    if len(set(nomes)) != len(nomes):
        raise ErroX08(f"{base}: nomes de arquivo repetidos no manifesto")
    shas = mani["content_sha256"].astype(str).tolist()
    itens = [Item(k, n, r.split("/", 1)[1], raw / r, s) for k, (n, r, s) in enumerate(zip(nomes, rels, shas))]
    return itens, pasta


def escrever_lista(ex: ExecucaoX08, trabalho: Path, itens: Sequence[Item]) -> None:
    """A lista de imagens (``process_CASIA-IrisV2.txt``) e a pasta plana de vínculos ``<nome>.jpg`` que apontam para a
    montagem de leitura (seção 4.11). Nenhuma imagem é copiada."""
    e = ex.parametros["execucao"]
    plana = trabalho / e["pasta_de_imagens"]
    plana.mkdir(parents=True, exist_ok=True)
    limpar_pasta_plana(plana)
    for it in itens:
        os.symlink(f"{CONTAINER_IMAGENS}/{it.dentro}", plana / f"{it.nome}.jpg")
    common.atomic_write_text(trabalho / e["lista_de_imagens"], "".join(f"{it.nome}.jpg\n" for it in itens))


def caminhos_de_saida(ex: ExecucaoX08, pasta: Path, nome: str) -> dict[str, Path]:
    s = ex.parametros["execucao"]["saidas"]
    return {k: pasta / v["pasta"] / f"{nome}{v['sufixo']}" for k, v in s.items()}


def tem_saida(ex: ExecucaoX08, pasta: Path, nome: str) -> bool:
    c = caminhos_de_saida(ex, pasta, nome)
    return all(c[k].is_file() and c[k].stat().st_size > 0 for k in ("codigo", "mascara_normalizada"))


def apagar_saidas(ex: ExecucaoX08, pasta: Path, nomes: Sequence[str]) -> None:
    for n in nomes:
        for p in caminhos_de_saida(ex, pasta, n).values():
            if p.is_file():
                p.unlink()


# ============================================================================
# Saída do executável: mensagens, BMP e parâmetros de contorno
# ============================================================================

_PROGRESSO = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


def mensagens_por_imagem(texto: str, n: int) -> tuple[list[list[str]], bool]:
    """Mensagens do executável por imagem da lista (as linhas entre ``k / N`` e o próximo progresso) e se ele chegou
    a ``End processing``."""
    msgs: list[list[str]] = [[] for _ in range(int(n))]
    linhas = texto.splitlines()
    try:
        ini = next(i for i, l in enumerate(linhas) if l.strip() == "Start processing")
    except StopIteration:
        return msgs, False
    atual: int | None = None
    terminou = False
    for l in linhas[ini + 1:]:
        s = l.strip()
        m = _PROGRESSO.match(s)
        if m:
            atual = int(m.group(1)) - 1
            continue
        if s == "End processing":
            terminou = True
            atual = None
            continue
        if not s or set(s) <= {"="}:
            continue
        if atual is not None and 0 <= atual < n:
            msgs[atual].append(s)
    return msgs, terminou


def ultimo_progresso(texto: str) -> int | None:
    """Índice (a partir de zero) da última linha ``k / N`` depois de ``Start processing``: a imagem que o executável
    estava processando quando parou (``OsiManager::run`` imprime ``k / N`` com ``endl`` antes de processar a imagem
    ``k``). ``None`` se não houver nenhuma. Acréscimo do verificador (agente de IA), 27/11/2026."""
    linhas = texto.splitlines()
    try:
        ini = next(i for i, l in enumerate(linhas) if l.strip() == "Start processing")
    except StopIteration:
        return None
    u: int | None = None
    for l in linhas[ini + 1:]:
        m = _PROGRESSO.match(l.strip())
        if m:
            u = int(m.group(1)) - 1
    return u


def ler_bmp(path: Path) -> np.ndarray:
    """BMP sem compressão de 8 bits (paleta em tons de cinza) ou de 24 bits (canais iguais), como o OpenCV 2.4 grava;
    devolve ``uint8`` (altura, largura), de cima para baixo. Só lê bytes; nada é exibido."""
    d = Path(path).read_bytes()
    if len(d) < 54 or d[:2] != b"BM":
        raise ValueError(f"{path.name}: não é BMP")

    def u(o: int, n: int, signed: bool = False) -> int:
        return int.from_bytes(d[o:o + n], "little", signed=signed)

    off, hsz = u(10, 4), u(14, 4)
    w, h = u(18, 4, True), u(22, 4, True)
    bpp, comp = u(28, 2), u(30, 4)
    if hsz < 40 or comp != 0 or bpp not in (8, 24) or w <= 0 or h == 0:
        raise ValueError(f"{path.name}: BMP não suportado (cabeçalho {hsz}, {bpp} bits, compressão {comp})")
    topo = h < 0
    h = abs(h)
    if bpp == 8:
        ncores = u(46, 4) or 256
        pal = np.frombuffer(d, dtype=np.uint8, count=4 * ncores, offset=14 + hsz).reshape(-1, 4)
        if not ((pal[:, 0] == pal[:, 1]).all() and (pal[:, 1] == pal[:, 2]).all()):
            raise ValueError(f"{path.name}: paleta que não é de tons de cinza")
        passo = (w + 3) // 4 * 4
        if len(d) < off + passo * h:
            raise ValueError(f"{path.name}: BMP truncado")
        px = np.frombuffer(d, dtype=np.uint8, count=passo * h, offset=off).reshape(h, passo)[:, :w]
        if int(px.max(initial=0)) >= pal.shape[0]:
            raise ValueError(f"{path.name}: índice fora da paleta")
        img = pal[:, 0][px]
    else:
        passo = (3 * w + 3) // 4 * 4
        if len(d) < off + passo * h:
            raise ValueError(f"{path.name}: BMP truncado")
        px = np.frombuffer(d, dtype=np.uint8, count=passo * h, offset=off).reshape(h, passo)[:, :3 * w]
        px = px.reshape(h, w, 3)
        if not ((px[..., 0] == px[..., 1]).all() and (px[..., 1] == px[..., 2]).all()):
            raise ValueError(f"{path.name}: BMP colorido")
        img = px[..., 0]
    if not topo:
        img = img[::-1]
    return np.ascontiguousarray(img, dtype=np.uint8)


def ler_para(path: Path) -> tuple[int, int]:
    """Número de pontos dos contornos de pupila e de íris do ``_para.txt`` (``OsiEye::saveParameters``)."""
    t = Path(path).read_text(encoding="utf-8", errors="replace").split()
    return int(t[0]), int(t[1])


# ============================================================================
# Execução de uma lista no contêiner, com a regra de queda (seção 4.11 e K8)
# ============================================================================

@dataclass
class EstadoQuedas:
    """Quedas e imagens com ``infra`` de uma base (``k8.json``), persistido entre lançamentos."""

    path: Path | None
    infra: set = field(default_factory=set)
    quedas: dict = field(default_factory=dict)
    eventos: list = field(default_factory=list)

    @classmethod
    def ler(cls, path: Path | None) -> "EstadoQuedas":
        if path is not None and path.is_file():
            d = json.loads(path.read_text(encoding="utf-8"))
            return cls(path, set(int(i) for i in d.get("infra", [])),
                       {int(k): int(v) for k, v in d.get("quedas", {}).items()}, list(d.get("eventos", [])))
        return cls(path)

    def gravar(self) -> None:
        if self.path is not None:
            common.write_json(self.path, {"infra": sorted(self.infra), "quedas": {str(k): v for k, v in
                                                                               sorted(self.quedas.items())},
                                          "eventos": self.eventos})


def conferir_bytes(it: Item) -> str | None:
    """``None`` se os bytes conferem com o manifesto; senão a mensagem (motivo ``leitura``)."""
    try:
        dados = it.hospedeiro.read_bytes()
    except OSError as exc:
        return f"leitura: {type(exc).__name__}"
    if sha256_bytes(dados) != it.sha256:
        return "leitura: SHA-256 diferente do manifesto"
    return None


def processar_lista(ex: ExecucaoX08, trabalho: Path, imagens_host: Path, itens: Sequence[Item],
                    estado: EstadoQuedas, logs: Path, rotulo: str) -> dict[int, dict]:
    """Roda a lista no contêiner com a regra de queda da seção 4.11. Devolve, por linha do manifesto,
    ``{"status": ok|excecao|leitura|infra, "erro": texto, "segundos": tempo de parede atribuído}``.

    Regra: se, ao fim de uma execução, todas as imagens de certa imagem em diante estão sem saída, a lista é refeita
    uma vez a partir dessa imagem. A imagem em que o executável cai é a da última linha ``k / N`` impressa (sem
    ``End processing``, com código diferente de 0 ou no tempo limite); se não houver linha de progresso nesse trecho,
    é a primeira do fim sem saída. Se ele cair de novo na mesma imagem, ela recebe ``infra``, as imagens do fim sem
    saída anteriores a ela (que o executável processou e deixou sem saída) são falhas comuns da R-O (``excecao``) e a
    lista segue da imagem seguinte à queda. DESVIO DA ESPECIFICAÇÃO: se o executável terminou a lista normalmente, as
    imagens do fim sem saída são falhas comuns da R-O (``excecao``). Acima de ``limite_infra_por_base`` imagens com
    ``infra`` na base, a etapa para (K8).
    """
    p = ex.parametros
    e = p["execucao"]
    d = p["docker"]
    limite = int(e["limite_infra_por_base"])
    res: dict[int, dict] = {}
    pendentes: list[Item] = []
    for it in itens:
        if it.linha in estado.infra:
            res[it.linha] = {"status": "infra", "erro": "infra (queda anterior registrada em k8.json)", "segundos": 0.0}
            continue
        erro = conferir_bytes(it)
        if erro:
            res[it.linha] = {"status": "leitura", "erro": erro, "segundos": 0.0}
            continue
        pendentes.append(it)
    max_rodadas = 3 * limite + 5 + len(itens)
    rodada = 0
    while pendentes:
        rodada += 1
        if rodada > max_rodadas:
            raise ExecutavelFalhou(f"{rotulo}: número máximo de execuções do contêiner ({max_rodadas})")
        apagar_saidas(ex, trabalho, [it.nome for it in pendentes])
        escrever_lista(ex, trabalho, pendentes)
        cmd = comando_extracao(imagens_host, trabalho, str(d["imagem"]), str(d["executavel"]))
        r = ex.docker.rodar(cmd, log=logs / f"{rotulo}_r{rodada:02d}.log", tempo_limite_s=float(d["tempo_limite_bloco_s"]))
        msgs, chegou_ao_fim = mensagens_por_imagem(r.saida, len(pendentes))
        normal = chegou_ao_fim and r.codigo == 0
        tem = [tem_saida(ex, trabalho, it.nome) for it in pendentes]
        j = len(pendentes)
        while j > 0 and not tem[j - 1]:
            j -= 1
        seg = r.segundos / max(1, len(pendentes))
        for k in range(j):
            it = pendentes[k]
            res[it.linha] = ({"status": "ok", "erro": " | ".join(msgs[k]), "segundos": seg} if tem[k] else
                             {"status": "excecao", "erro": " | ".join(msgs[k]) or "sem saída (sem mensagem)",
                              "segundos": seg})
        if j == len(pendentes):
            break
        # Correção do verificador (agente de IA, 27/11/2026): numa queda, a imagem em que o executável caiu é a da
        # última linha de progresso, não necessariamente a primeira do fim sem saída (uma falha comum logo antes da
        # queda também fica sem saída). Sem isso, essa falha comum recebia infra e a imagem da queda, uma repetição a
        # mais.
        u = None if normal else ultimo_progresso(r.saida)
        q = u if (u is not None and j <= u < len(pendentes)) else j
        it = pendentes[q]
        estado.quedas[it.linha] = estado.quedas.get(it.linha, 0) + 1
        estado.eventos.append({"linha": it.linha, "nome": it.nome, "rotulo": rotulo, "rodada": rodada,
                               "codigo_saida": r.codigo, "terminou_a_lista": bool(chegou_ao_fim),
                               "inicio_sem_saida": pendentes[j].linha, "em": agora()})
        if estado.quedas[it.linha] == 1:
            estado.gravar()
            log.warning("X08: %s sem saída a partir da imagem %d de %d; a lista é refeita uma vez a partir dela",
                        rotulo, j + 1, len(pendentes))
            pendentes = pendentes[j:]
            continue
        if normal:
            # DESVIO DA ESPECIFICAÇÃO (seção 4.11): o executável terminou a lista; não houve queda.
            for k in range(j, len(pendentes)):
                fim = pendentes[k]
                res[fim.linha] = {"status": "excecao", "erro": " | ".join(msgs[k]) or "sem saída (sem mensagem)",
                                  "segundos": seg}
            estado.gravar()
            break
        for k in range(j, q):
            # Processadas pelo executável antes da queda, sem saída: falhas comuns da R-O (item a).
            a = pendentes[k]
            res[a.linha] = {"status": "excecao", "erro": " | ".join(msgs[k]) or "sem saída (sem mensagem)",
                            "segundos": seg}
        estado.infra.add(it.linha)
        res[it.linha] = {"status": "infra", "erro": f"o executável caiu duas vezes nesta imagem (código {r.codigo})",
                         "segundos": seg}
        estado.gravar()
        if len(estado.infra) > limite:
            raise ExecutavelFalhou(f"contingência K8: mais de {limite} imagens com o motivo infra ({rotulo}); a "
                                   "extração desta base para e o autor decide (adendo antes de retomar)")
        pendentes = pendentes[q + 1:]
    return res


# ============================================================================
# Templates (seção 6, artifacts/a1/x08_osiris/osiris/<base>/)
# ============================================================================

@dataclass
class TemplatesOSIRIS:
    metodo: str
    base: str
    image_ids: np.ndarray
    status: np.ndarray
    motivo: np.ndarray
    codes: np.ndarray
    masks: np.ndarray
    n_filtros: int
    pontos: np.ndarray
    n_pontos_validos: np.ndarray
    path: Path | None = None

    @property
    def tem_codigo(self) -> np.ndarray:
        return self.status == "ok"

    @property
    def ok(self) -> np.ndarray:
        return self.motivo == ""

    def ok_de(self, _sistema: str) -> np.ndarray:
        return self.ok


def pasta_dos_templates(ex: ExecucaoX08, base: str) -> Path:
    return ex.dir_artefatos / "osiris" / base


def pasta_de_trabalho(ex: ExecucaoX08, base: str) -> Path:
    return ex.dir_artefatos / "trabalho" / base


def ler_templates(path: Path, base: str) -> TemplatesOSIRIS:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    return TemplatesOSIRIS(SISTEMA, base, d["image_ids"].astype(str), d["status"].astype(str), d["motivo"].astype(str),
                           d["codes"], d["masks"], int(d["n_filtros"]), d["pontos"].astype(bool),
                           d["n_pontos_validos"], Path(path))


def bases_extraidas(ex: ExecucaoX08) -> list[str]:
    return [b for b in BASES if (pasta_dos_templates(ex, b) / "templates.npz").is_file()]


def carregar_templates(ex: ExecucaoX08) -> dict[str, TemplatesOSIRIS]:
    out = {}
    for b in bases_extraidas(ex):
        path = pasta_dos_templates(ex, b) / "templates.npz"
        ex.entrada(path)
        out[b] = ler_templates(path, b)
    return out


def ler_saidas(ex: ExecucaoX08, pasta: Path, nomes: Sequence[str], status: Sequence[str], erros: Sequence[str],
               po: ParametrosOSIRIS, rotulo: str) -> dict[str, np.ndarray]:
    """Lê os ``_code.bmp``, ``_mano.bmp`` e ``_para.txt`` das imagens com saída e aplica a regra R-O."""
    n = len(nomes)
    F = po.n_filtros
    nbc = F * cas8.LINHAS * cas8.COLUNAS // 8
    codes = np.zeros((n, nbc), dtype=np.uint8)
    masks = np.zeros((n, cas8.LINHAS * cas8.COLUNAS // 8), dtype=np.uint8)
    st = np.asarray(list(status), dtype="<U16")
    er = np.asarray(list(erros), dtype=object)
    n_pp = np.full(n, -1, dtype=np.int64)
    n_cp = np.full(n, -1, dtype=np.int64)
    n_ci = np.full(n, -1, dtype=np.int64)
    fracao = np.full(n, np.nan)
    fora: list[str] = []
    for k, nome in enumerate(nomes):
        if st[k] != "ok":
            continue
        c = caminhos_de_saida(ex, pasta, nome)
        try:
            cod = ler_bmp(c["codigo"])
            man = ler_bmp(c["mascara_normalizada"])
        except (OSError, ValueError) as exc:
            st[k] = "excecao"
            er[k] = f"arquivo de saída ilegível: {exc}"
            continue
        if cod.shape != (cas8.LINHAS * F, cas8.COLUNAS) or man.shape != (cas8.LINHAS, cas8.COLUNAS):
            st[k] = "excecao"
            er[k] = f"forma inesperada: código {cod.shape}, máscara {man.shape}"
            continue
        try:
            codes[k] = cas8.empacotar_codigo(cod, F)
            masks[k] = cas8.empacotar_mascara(man)
        except ValueError as exc:
            fora.append(f"{nome}: {exc}")
            continue
        fracao[k] = float((man != 0).mean())
        try:
            n_cp[k], n_ci[k] = ler_para(c["parametros"]) if c["parametros"].is_file() else (-1, -1)
        except (OSError, ValueError, IndexError):
            n_cp[k], n_ci[k] = -1, -1
    # DESVIO DA ESPECIFICAÇÃO (seção 4.11, Escore): valor fora de {0, 255} para a etapa (controle I13 do X08).
    ex.conferir("I13", f"{rotulo}: _code.bmp e _mano.bmp só com 0 e 255", fora[:5], [], 0.0,
                "x08_casador_osiris (equivalência em bits)")
    tem = st == "ok"
    n_pp[tem] = cas8.pontos_validos(masks[tem], po.pontos)
    motivo = np.where(tem, "", st).astype("<U32")
    motivo[tem & (n_pp == 0)] = "mascara_vazia_nos_pontos"
    return {"status": st, "erro": er.astype(str), "codes": codes, "masks": masks, "n_pontos_validos": n_pp,
            "fracao_mascara": fracao, "n_contorno_pupila": n_cp, "n_contorno_iris": n_ci, "motivo": motivo}


# ============================================================================
# Etapa construir
# ============================================================================

def caminho_construcao(ex: ExecucaoX08) -> Path:
    return ex.dir_bloco / "etapas" / "construir" / "construir.json"


def imagem_construida(ex: ExecucaoX08) -> dict:
    """Confere que a etapa construir terminou e que a imagem local é a que ela registrou."""
    p = caminho_construcao(ex)
    proc = p.parent / "PROCEDENCIA.json"
    if not p.is_file() or not proc.is_file() or not json.loads(proc.read_text(encoding="utf-8")).get("concluida"):
        raise TravaRecusou("a etapa construir ainda não terminou nesta árvore")
    dados = json.loads(p.read_text(encoding="utf-8"))
    atual = ex.docker.id_da_imagem()
    ex.conferir("I2", f"imagem {ex.parametros['docker']['imagem']} igual à construída", atual, dados["id"], 0.0,
                "etapas/construir/construir.json")
    return dados


def conferir_memoria(ex: ExecucaoX08) -> int:
    """Seção 9: a memória da máquina virtual do Docker Desktop fica em 4 GB ou menos."""
    m = ex.docker.memoria_total()
    lim = int(ex.parametros["docker"]["memoria_maxima_bytes"])
    if m > lim:
        raise TravaRecusou(f"o Docker Desktop tem {m} bytes de memória, acima do limite de {lim} (seção 9; ajustar a "
                           "memória do aplicativo é ato do autor ou de quem coordena)")
    ex.extras["memoria_docker_bytes"] = m
    return m


def etapa_construir(ex: ExecucaoX08) -> dict:
    p = ex.parametros
    d = p["docker"]
    ex.extras["travas"] = aplicar_travas(ex.cfg, p, "construir")
    conferir_osiris(ex)
    df = conferir_dockerfile(ex)
    ver = ex.docker.versao()
    contexto = pasta_osiris(ex.cfg, p)
    iid = ex.caminho_artefato("construir/imagem.iid")
    iid.unlink(missing_ok=True)
    cmd = comando_build(arquivo_dockerfile(ex.cfg), contexto, str(d["imagem"]), str(d["plataforma"]), iid)
    r = ex.docker.rodar(cmd, log=ex.caminho_artefato("construir/build.log"),
                        tempo_limite_s=float(d["tempo_limite_construcao_s"]))
    if r.codigo != 0:
        raise ExecutavelFalhou(f"docker build falhou (código {r.codigo}); sem a contingência X5 (não autorizada), o X08 "
                               "não roda. Ver artifacts/a1/x08_osiris/construir/build.log")
    ident = ex.docker.id_da_imagem()
    ex.booleano("I2", "imagem construída tem identificador", bool(ident), "docker image inspect")
    if iid.is_file():
        ex.conferir("I2", "identificador do --iidfile igual ao de docker image inspect", iid.read_text().strip(), ident,
                    0.0, "docker build --iidfile")
    arq = ex.docker.arquitetura()
    ex.conferir("I2", "arquitetura da imagem", arq, "arm64", 0.0, "seção 4.11 (linux/arm64)")
    pacotes_txt = ex.docker.cat(str(d["lista_de_pacotes"]))
    pacotes = {}
    for linha in pacotes_txt.splitlines():
        partes = linha.split("\t")
        if len(partes) >= 2:
            pacotes[partes[0]] = partes[1]
    for nome in ("build-essential", "pkg-config", "libopencv-dev"):
        ex.booleano("I2", f"pacote {nome} instalado ({pacotes.get(nome)})", nome in pacotes, "seção 4.2, item X3")
    ex.conferir("I2", "versão de libopencv-dev", pacotes.get("libopencv-dev"), "2.4.9.1+dfsg-1.5ubuntu1.1", 0.0,
                "seção 4.2, item X3")
    opencv = ex.docker.cat("/osiris/opencv_versao.txt")
    sha_exe = ex.docker.cat("/osiris/osiris.sha256").split()[0]
    ex.csv("pacotes.csv", [{"pacote": k, "versao": v} for k, v in sorted(pacotes.items())], ["pacote", "versao"])
    dados = {"imagem": d["imagem"], "id": ident, "arquitetura": arq, "plataforma": d["plataforma"],
             "comando_build": ["docker", *cmd], "dockerfile": df, "docker_versao": ver, "opencv_versao": opencv,
             "executavel_sha256": sha_exe, "n_pacotes": len(pacotes), "pacotes_sha256": sha256_bytes(pacotes_txt.encode()),
             "contexto": str(contexto), "construida_em": agora()}
    ex.json("construir.json", dados)
    # Seção 4.11: o identificador da imagem construída e a lista de pacotes instalados vão para a procedência.
    ex.extras["imagem_construida"] = {"id": ident, "arquitetura": arq, "opencv_versao": opencv,
                                      "executavel_sha256": sha_exe, "pacotes": pacotes}
    ex.csv("controles.csv", x07.linhas_de_controle(ex.controles))
    ex.finalizar({"id": ident, "opencv": opencv})
    return dados


# ============================================================================
# Controles de regressão R0 a R8 (seção 5) e etapa controles
# ============================================================================

def controle_r0(ex: ExecucaoX08) -> None:
    p = ex.parametros
    c = p["controles"]["r0"]
    s = common.e1_settings(ex.cfg)
    fonte = "configs/full.yaml sobre configs/base.yaml"
    for k, v in c["e1"].items():
        obt = [float(x) for x in s[k]] if k == "fmr_targets" else s[k]
        esp = [float(x) for x in v] if k == "fmr_targets" else v
        ex.conferir("R0", f"e1.{k}", obt, esp, 0.0, fonte)
    ex.conferir("R0", "paths.raw", str(common.project_relative(ex.cfg.paths.raw, ex.cfg.project_root)),
                str(c["paths_raw"]), 0.0, fonte)
    ex.booleano("R0", "baseline.matcher presente", bool(ex.cfg.get("baseline", {}).get("matcher")), fonte)
    sem = p["sementes"]
    todas = repetition_seeds(comum.SEMENTE_BASE, 8)
    ex.conferir("R0", "repetition_seeds(20261215, 8)", todas, [int(v) for v in sem["repetition_seeds_20261215_8"]], 0.0,
                "seção 5, R0")
    n_folds = int(p["incerteza"]["n_folds"])
    ex.conferir("R0", "fold_bootstrap_seeds(20261215, 5)", fold_bootstrap_seeds(comum.SEMENTE_BASE, n_folds),
                [int(v) for v in sem["repetition_seeds_20261215_8"][:n_folds]], 0.0, "seção 4.8")
    conj = p["incerteza"]["sementes_conjuntas"]
    ex.conferir("R0", "semente conjunta do Interval", int(conj["interval"]), todas[6], 0.0, "seção 4.8")
    ex.conferir("R0", "semente conjunta do Lamp", int(conj["lamp"]), todas[7], 0.0, "seção 4.8")
    for i, nome in enumerate(("casador", "determinismo", "piloto", "segundo_codigo")):
        ex.conferir("R0", f"semente X08 i={i} ({nome})", semente_do_bloco(108, i), int(sem[nome]), 0.0, "seção 4.9")
    ex.conferir("R0", "sementes X07", [semente_do_bloco(107, i) for i in range(4)], [int(v) for v in sem["x07"]], 0.0,
                "seção 4.9")
    oito = [semente_do_bloco(107, i) for i in range(4)] + [semente_do_bloco(108, i) for i in range(4)]
    ex.booleano("R0", "as oito sementes são distintas e não coincidem com 20261215 nem com repetition_seeds",
                len(set(oito)) == 8 and not (set(oito) & ({comum.SEMENTE_BASE} | set(todas))), "seção 4.9")


class DadosX07:
    """Saídas do X07 já executado (adendo 15), lidas sem recalcular e conferidas pelo SHA-256 da procedência do X07."""

    def __init__(self, ex: ExecucaoX08) -> None:
        self.ex = ex
        p = ex.parametros["x07"]
        self.res = _abs(ex.cfg, p["pasta_resultados"])
        self.art = _abs(ex.cfg, p["pasta_artefatos"])
        proc = self.res / "PROCEDENCIA.json"
        self.disponivel = proc.is_file()
        self.motivo = "" if self.disponivel else f"{p['pasta_resultados']}/PROCEDENCIA.json não existe"
        self.proc: dict = {}
        if self.disponivel:
            self.proc = json.loads(ex.entrada(proc).read_text(encoding="utf-8"))
            if not self.proc.get("concluida"):
                self.disponivel, self.motivo = False, "a etapa avaliar do X07 não terminou"
            elif ex.oficial and not self.proc.get("oficial"):
                self.disponivel, self.motivo = False, "a avaliação do X07 não é oficial"
            elif p.get("codigo_id_prefixo") and not str(self.proc.get("codigo_id") or "").startswith(
                    str(p["codigo_id_prefixo"])):
                self.disponivel, self.motivo = False, "o CODIGO_ID da avaliação do X07 não é o do adendo 15"
            resumo = self.res / "resumo.json"
            if self.disponivel and p.get("resumo_sha256_prefixo"):
                ok = resumo.is_file() and comum.sha256_arquivo(resumo).startswith(str(p["resumo_sha256_prefixo"]))
                if not ok:
                    self.disponivel, self.motivo = False, "o resumo.json do X07 não tem o SHA-256 do adendo 15"
        self.entradas: dict[str, str] = dict(self.proc.get("entradas", {}))
        self._cache: dict[str, Any] = {}

    def _conferido(self, path: Path) -> Path:
        rel = self.ex._relativo(path)
        esperado = self.entradas.get(rel)
        sha = comum.sha256_arquivo(path) if path.is_file() else None
        if esperado is None or sha != esperado:
            raise ErroX08(f"{rel}: SHA-256 {sha} diferente do registrado na procedência do X07 ({esperado})")
        return self.ex.entrada(path)

    def escores(self, sistema: str, conjunto: str) -> np.ndarray:
        path = self._conferido(self.art / "escores" / f"scores_{sistema}_{conjunto}.npz")
        return common.load_scores(path)[0]

    def tem_escores(self, sistema: str, conjunto: str) -> bool:
        rel = self.ex._relativo(self.art / "escores" / f"scores_{sistema}_{conjunto}.npz")
        return self.disponivel and rel in self.entradas

    def ok(self, sistema: str, base: str) -> tuple[np.ndarray, np.ndarray] | None:
        chave = f"{sistema}/{base}"
        if chave in self._cache:
            return self._cache[chave]
        path = self.art / sistema / base / "templates.npz"
        if not self.disponivel or self.ex._relativo(path) not in self.entradas:
            return None
        self._conferido(path)
        with np.load(path, allow_pickle=False) as z:
            out = (z["image_ids"].astype(str), z["motivo"].astype(str) == "")
        self._cache[chave] = out
        return out

    def csv(self, nome: str) -> list[dict]:
        return comum.linhas_csv(self.ex.entrada(self.res / nome))

    def json(self, nome: str) -> dict:
        return json.loads(self.ex.entrada(self.res / nome).read_text(encoding="utf-8"))


def etapa_controles(ex: ExecucaoX08) -> dict:
    ex.extras["travas"] = aplicar_travas(ex.cfg, ex.parametros, "controles")
    reg = x07.Registrados(ex)
    for nome, f in (("R0", controle_r0), ("R1", x07.controle_r1), ("R2", x07.controle_r2), ("R3", x07.controle_r3),
                    ("R4", x07.controle_r4), ("R5", x07.controle_r5), ("R6", x07.controle_r6), ("R7", x07.controle_r7),
                    ("R8", x07.controle_r8)):
        log.info("controles: %s", nome)
        f(ex) if nome == "R0" else f(ex, reg)
    arvores = x07.fotografar_arvores(ex.cfg, ex.parametros)
    ex.conferir("I14", "nenhuma pasta x07_comparadores nem x08_osiris nas árvores complementares (antes)",
                x07.pastas_proibidas_em_complementar(ex.cfg, ex.parametros), [], 0.0, "seção 5, I14")
    x7 = DadosX07(ex)
    ex.extras["x07"] = {"disponivel": x7.disponivel, "motivo": x7.motivo, "codigo_id": x7.proc.get("codigo_id")}
    ex.csv("arvores_antes.csv", arvores, ["arvore", "caminho", "bytes", "sha256"])
    ex.csv("controles.csv", x07.linhas_de_controle(ex.controles))
    proc = ex.finalizar({"controles": len(ex.controles), "arvores_arquivos": len(arvores), "x07": ex.extras["x07"]})
    return {"controles": len(ex.controles), "procedencia": str(proc)}


# ============================================================================
# Etapa piloto (seção 9)
# ============================================================================

def regra_de_corte_x08(segundos_por_imagem: Mapping[str, float], n_imagens: Mapping[str, int], prazo: str,
                       margem_h: float, inicio: _dt.datetime) -> dict:
    """T = Σ_b (segundos por imagem × imagens da base) / 3600; cabe se T + margem ≤ horas até o prazo."""
    horas = {b: float(segundos_por_imagem[b]) * int(n_imagens[b]) / 3600.0 for b in segundos_por_imagem}
    T = sum(horas.values())
    fim = _dt.datetime.fromisoformat(prazo)
    disponivel = (fim - inicio).total_seconds() / 3600.0
    cabe = bool(math.isfinite(T) and T + float(margem_h) <= disponivel)
    return {"horas_por_base": horas, "T_h": T, "margem_h": float(margem_h), "horas_ate_o_prazo": disponivel,
            "prazo": prazo, "medido_em": inicio.isoformat(timespec="seconds"), "cabe": cabe,
            "cortados": [] if cabe else ["x08 inteiro (seção 6 e adendo 32, item d)"],
            "motivo": "" if cabe else "a extração projetada mais a margem não cabe até o prazo"}


def piloto_permite(ex: ExecucaoX08) -> dict:
    p = ex.dir_bloco / "etapas" / "piloto" / "piloto.json"
    if not p.is_file():
        raise TravaRecusou("o piloto ainda não rodou: a regra de corte precisa do tempo medido (seção 9)")
    corte = json.loads(p.read_text(encoding="utf-8"))["corte"]
    if not corte.get("cabe"):
        raise TravaRecusou(f"o X08 foi cortado pela regra de tempo (seção 9): {corte.get('motivo')}")
    return corte


def etapa_piloto(ex: ExecucaoX08, relogio: Callable[[], _dt.datetime] | None = None) -> dict:
    p = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, p, "piloto")
    imagem_construida(ex)
    conferir_memoria(ex)
    conferir_osiris(ex)
    po = ler_parametros_osiris(ex)
    ini = process_ini_da_extracao(po.distribuido, p["execucao"]["chaves_comentadas"])
    conferir_ini_da_extracao(ex, ini)
    bases = list(p["amostras"]["bases_na_ordem"])
    n_base = {b: int(len(layout.load_manifest(ex.cfg, b))) for b in BASES}
    amostras, _rng = x07.amostra_de_imagens(int(p["sementes"]["piloto"]), n_base,
                                            int(p["amostras"]["imagens_piloto_por_base"]), bases)
    seg: dict[str, float] = {}
    contagem: dict[str, dict] = {}
    for base in bases:
        itens, pasta = itens_do_manifesto(ex, base)
        trabalho = ex.dir_tmp / "piloto" / base
        if trabalho.exists():
            shutil.rmtree(trabalho)
        preparar_trabalho(ex, trabalho, po, ini)
        sel = [itens[int(i)] for i in amostras[base]]
        estado = EstadoQuedas(None)
        t0 = time.perf_counter()
        res = processar_lista(ex, trabalho, pasta, sel, estado, ex.dir_tmp / "piloto" / "logs", f"piloto_{base}")
        seg[base] = (time.perf_counter() - t0) / max(1, len(sel))
        contagem[base] = {s: sum(1 for v in res.values() if v["status"] == s) for s in ("ok", "excecao", "leitura", "infra")}
        shutil.rmtree(trabalho)  # as saídas do piloto são descartadas (seção 9)
    inicio = (relogio or (lambda: _dt.datetime.now().astimezone()))()
    corte = regra_de_corte_x08(seg, n_base, str(p["corte"]["prazo"]), float(p["corte"]["margem_horas"]), inicio)
    payload = {"amostras": {b: [int(i) for i in v] for b, v in amostras.items()}, "segundos_por_imagem": seg,
               "n_imagens_por_base": n_base, "corte": corte, "contagem_de_status": contagem,
               "memoria_docker_bytes": ex.extras.get("memoria_docker_bytes")}
    ex.json("piloto.json", payload)
    ex.csv("controles.csv", x07.linhas_de_controle(ex.controles))
    ex.finalizar({"corte": corte})
    return payload


# ============================================================================
# Etapa extrair (blocos de 200, retomável, com a regra de queda)
# ============================================================================

def etapa_extrair(ex: ExecucaoX08, base: str) -> dict:
    p = ex.parametros
    if base not in BASES:
        raise ErroX08(f"use --base em {BASES}")
    ex.extras["travas"] = aplicar_travas(ex.cfg, p, "extrair")
    piloto_permite(ex)
    destino = pasta_dos_templates(ex, base)
    if (destino / "templates.npz").is_file():
        raise TravaRecusou(f"a base {base} já foi extraída ({destino / 'templates.npz'})")
    imagem_construida(ex)
    conferir_memoria(ex)
    conferir_osiris(ex)
    po = ler_parametros_osiris(ex)
    ini = process_ini_da_extracao(po.distribuido, p["execucao"]["chaves_comentadas"])
    conferir_ini_da_extracao(ex, ini)
    itens, pasta = itens_do_manifesto(ex, base)
    N = len(itens)
    trabalho = pasta_de_trabalho(ex, base)
    tam = int(p["execucao"]["tamanho_do_bloco"])
    blocos_dir = trabalho / "blocos"
    blocos_dir.mkdir(parents=True, exist_ok=True)
    movido = (destino / p["execucao"]["saidas"]["codigo"]["pasta"].split("/", 1)[-1]).is_dir()
    estado = EstadoQuedas.ler(trabalho / "k8.json")
    estado.path = trabalho / "k8.json"
    n_blocos = -(-N // tam)
    if not movido:
        preparar_trabalho(ex, trabalho, po, ini)
        for b in range(n_blocos):
            arq = blocos_dir / f"bloco_{b:04d}.json"
            if arq.is_file() and json.loads(arq.read_text(encoding="utf-8")).get("concluido"):
                continue
            sel = itens[b * tam:min(N, (b + 1) * tam)]
            res = processar_lista(ex, trabalho, pasta, sel, estado, trabalho / "logs", f"bloco_{b:04d}")
            common.write_json(arq, {"bloco": b, "linhas": [it.linha for it in sel],
                                    "status": [res[it.linha]["status"] for it in sel],
                                    "erro": [res[it.linha]["erro"] for it in sel],
                                    "segundos": [res[it.linha]["segundos"] for it in sel], "concluido": True,
                                    "em": agora()})
            log.info("extrair %s: bloco %d de %d concluído", base, b + 1, n_blocos)
        limpar_pasta_plana(trabalho / p["execucao"]["pasta_de_imagens"])
    status = [""] * N
    erros = [""] * N
    segundos = np.zeros(N)
    for b in range(n_blocos):
        arq = blocos_dir / f"bloco_{b:04d}.json"
        dados = json.loads(arq.read_text(encoding="utf-8")) if arq.is_file() else {}
        if not dados.get("concluido"):
            raise ErroX08(f"{base}: o bloco {b} não terminou")
        for linha, s, e, t in zip(dados["linhas"], dados["status"], dados["erro"], dados["segundos"]):
            status[int(linha)], erros[int(linha)], segundos[int(linha)] = s, e, t
    ex.booleano("I13", f"{base}: um status por imagem do manifesto", all(status) and len(status) == N, "seção 5, I13")
    # As saídas do executável vão para osiris/<base>/ (seção 6), com a mesma estrutura de pastas de Output/.
    destino.mkdir(parents=True, exist_ok=True)
    for s in p["execucao"]["saidas"].values():
        sub = s["pasta"].split("/", 1)[-1]
        origem = trabalho / s["pasta"]
        if origem.is_dir() and not (destino / sub).exists():
            os.replace(origem, destino / sub)
    leitura_ex = _ExtracaoMovida(ex)
    nomes = [it.nome for it in itens]
    sa = ler_saidas(leitura_ex, destino, nomes, status, erros, po, base)
    ids = np.asarray(layout.load_manifest(ex.cfg, base)["image_id"].astype(str).tolist())
    meta = {"rotulo": ROTULO, "metodo": SISTEMA, "base": base, "n_imagens": N, "n_filtros": po.n_filtros,
            "pontos": po.info_pontos, "regras": p["regras"], "criado_em": agora(), "n_blocos": n_blocos}
    path = ex.npz_artefato(f"osiris/{base}/templates.npz", meta=np.asarray(json.dumps(meta, ensure_ascii=False)),
                           image_ids=ids, status=sa["status"], motivo=sa["motivo"], erro=sa["erro"],
                           tem_saida=sa["status"] == "ok", codes=sa["codes"], masks=sa["masks"],
                           n_pontos_validos=sa["n_pontos_validos"], fracao_mascara=sa["fracao_mascara"],
                           n_contorno_pupila=sa["n_contorno_pupila"], n_contorno_iris=sa["n_contorno_iris"],
                           extract_s=segundos, n_filtros=np.asarray(po.n_filtros), pontos=po.pontos.astype(np.uint8))
    falhas = [{"image_id": i, "motivo": m, "status": s, "erro": e}
              for i, m, s, e in zip(ids, sa["motivo"], sa["status"], sa["erro"]) if m]
    common.write_csv(ex.caminho_artefato(f"osiris/{base}/falhas.csv"), falhas, ["image_id", "motivo", "status", "erro"])
    t = ler_templates(path, base)
    ex.booleano("I13", f"{base}: templates.npz com uma linha por imagem do manifesto, na ordem",
                np.array_equal(t.image_ids, ids), "seção 5, I13")
    ex.extras["k8"] = {"infra": sorted(estado.infra), "eventos": estado.eventos}
    ex.csv("controles.csv", x07.linhas_de_controle(ex.controles))
    ex.finalizar({"base": base, "n_imagens": N, "n_infra": len(estado.infra),
                  "templates_sha256": comum.sha256_arquivo(path)})
    return {"base": base, "n_imagens": N}


class _ExtracaoMovida:
    """Adaptador: depois de mover as saídas para osiris/<base>/, os caminhos não têm o prefixo ``Output/``."""

    def __init__(self, ex: ExecucaoX08) -> None:
        self._ex = ex
        e = ex.parametros["execucao"]
        self.parametros = {"execucao": {**e, "saidas": {k: {"pasta": v["pasta"].split("/", 1)[-1], "sufixo": v["sufixo"]}
                                                        for k, v in e["saidas"].items()}}}

    def conferir(self, *a: Any, **k: Any) -> None:
        self._ex.conferir(*a, **k)


# ============================================================================
# Etapa determinismo (I12)
# ============================================================================

def etapa_determinismo(ex: ExecucaoX08) -> dict:
    p = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, p, "determinismo")
    imagem_construida(ex)
    conferir_memoria(ex)
    conferir_osiris(ex)
    tmpl = carregar_templates(ex)
    if not tmpl:
        raise TravaRecusou("nenhuma base extraída")
    po = ler_parametros_osiris(ex)
    ini = process_ini_da_extracao(po.distribuido, p["execucao"]["chaves_comentadas"])
    bases = [b for b in p["amostras"]["bases_na_ordem"] if b in tmpl]
    n_base = {b: int(tmpl[b].image_ids.size) for b in BASES if b in tmpl}
    amostras, rng = x07.amostra_de_imagens(int(p["sementes"]["determinismo"]), n_base,
                                           int(p["amostras"]["imagens_determinismo"]), bases)
    # Como no X07 (desvio 3 do adendo 2): depois das amostras, o mesmo gerador dá a ordem embaralhada de cada base.
    ordens = {b: amostras[b][rng.permutation(amostras[b].size)] for b in bases}
    resultado = {}
    for base in bases:
        t = tmpl[base]
        itens, pasta = itens_do_manifesto(ex, base)
        trabalho = ex.dir_artefatos / "controles" / "determinismo" / base
        if trabalho.exists():
            shutil.rmtree(trabalho)
        preparar_trabalho(ex, trabalho, po, ini)
        sel = [itens[int(i)] for i in ordens[base]]
        res = processar_lista(ex, trabalho, pasta, sel, EstadoQuedas(None), trabalho / "logs", f"determinismo_{base}")
        limpar_pasta_plana(trabalho / p["execucao"]["pasta_de_imagens"])
        nomes = [it.nome for it in sel]
        sa = ler_saidas(ex, trabalho, nomes, [res[it.linha]["status"] for it in sel],
                        [res[it.linha]["erro"] for it in sel], po, f"determinismo_{base}")
        idx = np.asarray([it.linha for it in sel])
        iguais = {"motivo": bool(np.array_equal(sa["motivo"], t.motivo[idx])),
                  "codes": bool(np.array_equal(sa["codes"], t.codes[idx])),
                  "masks": bool(np.array_equal(sa["masks"], t.masks[idx]))}
        for chave, ok in iguais.items():
            ex.booleano("I12", f"{base}: {chave} idênticos na reextração em ordem embaralhada", ok, "seção 5, I12")
        resultado[base] = iguais
    ex.npz_artefato("controles/amostra_determinismo.npz", **{f"{b}_ordem": v for b, v in ordens.items()})
    ex.json("determinismo.json", {"resultado": resultado, "amostras": {b: [int(i) for i in v] for b, v in ordens.items()}})
    ex.csv("controles.csv", x07.linhas_de_controle(ex.controles))
    ex.finalizar({"resultado": resultado})
    return resultado


# ============================================================================
# Etapa conferir_casador (seção 4.11: igualdade com o executável)
# ============================================================================

def ler_escores_do_executavel(path: Path) -> list[tuple[str, str, float]]:
    out = []
    for linha in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        t = linha.split()
        if len(t) == 3:
            out.append((t[0], t[1], float(t[2])))
    return out


def palavras_de(t: TemplatesOSIRIS, params: Mapping[str, Any]) -> cas8.PalavrasOSIRIS:
    return cas8.palavras_osiris(t.codes, t.masks, t.pontos, t.n_filtros,
                                int(params["casamento"]["deslocamento_maximo"]))


def determinismo_aprovado(ex: ExecucaoX08, bases: Sequence[str]) -> None:
    """Seção 5 ("Se um controle falha, a execução para"): a etapa determinismo (I12) terminou, com todos os controles
    aprovados, em todas as bases extraídas. Acréscimo do verificador (agente de IA), 27/11/2026."""
    pasta = ex.dir_bloco / "etapas" / "determinismo"
    proc = pasta / "PROCEDENCIA.json"
    if not proc.is_file():
        raise TravaRecusou("a etapa determinismo (I12) ainda não rodou nesta árvore")
    d = json.loads(proc.read_text(encoding="utf-8"))
    if not d.get("concluida") or not all(c.get("ok") for c in d.get("controles", [])):
        raise TravaRecusou("a etapa determinismo não terminou com todos os controles aprovados (seção 5)")
    det = pasta / "determinismo.json"
    cobertas = set(json.loads(det.read_text(encoding="utf-8")).get("resultado", {})) if det.is_file() else set()
    faltam = sorted(set(bases) - cobertas)
    if faltam:
        raise TravaRecusou(f"a etapa determinismo não cobriu as bases extraídas {faltam}")


def etapa_conferir_casador(ex: ExecucaoX08) -> dict:
    p = ex.parametros
    d = p["docker"]
    ex.extras["travas"] = aplicar_travas(ex.cfg, p, "conferir_casador")
    imagem_construida(ex)
    conferir_memoria(ex)
    conferir_osiris(ex)
    tmpl = carregar_templates(ex)
    if not tmpl:
        raise TravaRecusou("nenhuma base extraída: a conferência do casador precisa dos templates")
    determinismo_aprovado(ex, list(tmpl))
    po = ler_parametros_osiris(ex)
    tol = float(p["casamento"]["tolerancia_executavel"])
    e = p["execucao"]["casamento"]
    ini = process_ini_do_casamento(po.distribuido, str(e["pasta_de_entrada"]), str(e["arquivo_de_escores"]))
    conjuntos = [c for c in p["amostras"]["conjuntos_na_ordem"] if x07.base_do_conjunto(c) in tmpl]
    cache: dict[str, layout.PairSet] = {}

    def elegiveis(nome: str) -> tuple[np.ndarray, np.ndarray]:
        pares = cache.setdefault(nome, ex.pares(nome))
        t = tmpl[x07.base_do_conjunto(nome)]
        rows = x07.linhas_dos_templates(t, pares.image_ids)
        v = t.ok[rows[pares.idx_a]] & t.ok[rows[pares.idx_b]]
        return np.flatnonzero(v & (pares.label == 1)), np.flatnonzero(v & (pares.label == 0))

    amostra = x07.amostra_de_pares(int(p["sementes"]["casador"]), conjuntos, elegiveis,
                                   int(p["amostras"]["pares_por_classe"]))
    palavras = {b: palavras_de(t, p) for b, t in tmpl.items()}
    resumo: dict[str, Any] = {}
    for nome in conjuntos:
        base = x07.base_do_conjunto(nome)
        t = tmpl[base]
        pares = cache[nome]
        idx = amostra[nome]
        rows = x07.linhas_dos_templates(t, pares.image_ids)
        ia, ib = rows[pares.idx_a[idx]], rows[pares.idx_b[idx]]
        dp, vazio = cas8.distancias_osiris(palavras[base], ia, ib, bloco=int(p["casamento"]["bloco"]), threads=1)
        trabalho = ex.dir_artefatos / "controles" / "casador" / nome
        if trabalho.exists():
            shutil.rmtree(trabalho)
        preparar_trabalho(ex, trabalho, po, ini)
        nomes_a = [str(t.image_ids[i]).rsplit("/", 1)[-1] for i in ia]
        nomes_b = [str(t.image_ids[i]).rsplit("/", 1)[-1] for i in ib]
        lista = "".join(f"{a}.jpg\n{b}.jpg\n" for a, b in zip(nomes_a, nomes_b))
        common.atomic_write_text(trabalho / p["execucao"]["lista_de_imagens"], lista)
        cmd = comando_casamento(pasta_dos_templates(ex, base), trabalho, str(d["imagem"]), str(d["executavel"]))
        r = ex.docker.rodar(cmd, log=trabalho / "executavel.log", tempo_limite_s=float(d["tempo_limite_bloco_s"]))
        arq = trabalho / str(e["arquivo_de_escores"])
        linhas = ler_escores_do_executavel(arq) if arq.is_file() else []
        ex.conferir("I10", f"{nome}: uma linha de escore por par da amostra (código {r.codigo})", len(linhas),
                    int(idx.size), 0.0, "seção 4.11")
        ex.booleano("I10", f"{nome}: os pares das linhas são os da amostra, na ordem",
                    [(x[0], x[1]) for x in linhas] == [(f"{a}.jpg", f"{b}.jpg") for a, b in zip(nomes_a, nomes_b)],
                    "seção 4.11")
        de = np.asarray([x[2] for x in linhas], dtype=np.float64)
        dif = np.abs(dp.astype(np.float64) - de)
        ex.conferir("I10", f"{nome}: maior |distância do projeto − executável| em {int(idx.size)} pares",
                    float(dif.max()) if dif.size else 0.0, 0.0, tol, "seção 4.11 (5e-6, precisão da impressão)")
        ex.npz_artefato(f"controles/amostra_casador_{nome}.npz", ia=ia, ib=ib, d_projeto=dp, d_executavel=de,
                        vazio=vazio, indices_dos_pares=idx)
        resumo[nome] = {"pares": int(idx.size), "genuinos": int((pares.label[idx] == 1).sum()),
                        "maior_diferenca": float(dif.max()) if dif.size else 0.0, "mascara_vazia": int(vazio.sum())}
    ex.json("casador.json", {"conjuntos": resumo, "tolerancia": tol, "semente": int(p["sementes"]["casador"])})
    ex.csv("controles.csv", x07.linhas_de_controle(ex.controles))
    ex.finalizar({"conjuntos": resumo})
    return resumo


def casador_conferido(ex: ExecucaoX08) -> None:
    proc = ex.dir_bloco / "etapas" / "conferir_casador" / "PROCEDENCIA.json"
    if not proc.is_file():
        raise TravaRecusou("a etapa conferir_casador ainda não rodou nesta árvore (seção 4.11)")
    d = json.loads(proc.read_text(encoding="utf-8"))
    if not d.get("concluida") or not all(c.get("ok") for c in d.get("controles", [])):
        raise TravaRecusou("a etapa conferir_casador não terminou com todos os controles aprovados")
    if ex.oficial and d.get("codigo_id") != ex.codigo_id:
        raise TravaRecusou(f"a etapa conferir_casador rodou de outra cópia ({d.get('codigo_id')})")


# ============================================================================
# Etapa conferencia_externa (seções 4.10 e 4.11)
# ============================================================================

def veredito_x08(eer_local: float, publicado_pct: float, tolerancia_relativa: float) -> tuple[str, float, float]:
    """``mesma_ordem_de_grandeza`` se |EER local − publicado| ≤ 25% do publicado; senão ``fora_da_ordem_de_grandeza``.
    Devolve ``(veredito, diferença em p.p., tolerância em p.p.)``."""
    dif = 100.0 * float(eer_local) - float(publicado_pct)
    tol = float(tolerancia_relativa) * float(publicado_pct)
    return ("mesma_ordem_de_grandeza" if abs(dif) <= tol else "fora_da_ordem_de_grandeza"), dif, tol


def escores_osiris(t: TemplatesOSIRIS, pal: cas8.PalavrasOSIRIS, image_ids: Sequence[str], idx_a: np.ndarray,
                   idx_b: np.ndarray, *, threads: int, bloco: int) -> dict:
    rows = x07.linhas_dos_templates(t, image_ids)
    ra, rb = rows[np.asarray(idx_a)], rows[np.asarray(idx_b)]
    valido = t.ok[ra] & t.ok[rb]
    s = np.full(ra.shape[0], np.nan, dtype=np.float32)
    f = np.flatnonzero(valido)
    n_vazio = 0
    if f.size:
        d, vz = cas8.distancias_osiris(pal, ra[f], rb[f], bloco=bloco, threads=threads)
        s[f] = cas8.similaridade_osiris(d, vz)
        n_vazio = int(vz.sum())
    return {"osiris": s, "sem_escore_por_mascara": n_vazio}


def etapa_conferencia_externa(ex: ExecucaoX08) -> dict:
    p = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, p, "conferencia_externa")
    if (ex.dir_bloco / "conferencia_externa.json").is_file():
        raise TravaRecusou("já existe um veredito da conferência externa nesta árvore; ele não é apagado (seção 9)")
    casador_conferido(ex)
    tmpl = carregar_templates(ex)
    if not tmpl:
        raise TravaRecusou("nenhuma base extraída")
    chegada = registro_de_chegada(ex)
    rc = pasta_cvrl(ex.cfg, p)
    conferir_arquivos(ex, rc, "CVRL/OpenSourceIrisRecognition", p["cvrl"]["arquivos"], chegada)
    ce = p["conferencia_externa"]
    ref = ce["referencia"][SISTEMA]
    linhas_csv, vered = [], {}
    for base in ("thousand", "lamp"):
        pasta = rc / p["cvrl"]["listas_de_pares"][base]
        if base not in tmpl:
            vered[f"osiris/{base}"] = {"veredito": "nao_aplicavel", "motivo": "a base não foi extraída"}
            linhas_csv.append({"sistema": SISTEMA, "base": base, "veredito": "nao_aplicavel"})
            continue
        manifesto = layout.load_manifest(ex.cfg, base)
        g = x07.ler_lista_cvrl(ex.entrada(pasta / "genuine.csv"))
        i = x07.ler_lista_cvrl(ex.entrada(pasta / "imposter.csv"))
        esp = ce["contagens_esperadas"][base]
        contagens = {"genuinos": int(g[0].size), "impostores": int(i[0].size),
                     "repetidas_genuinos": g[2]["linhas_repetidas"], "repetidas_impostores": i[2]["linhas_repetidas"],
                     "difere_do_esperado": int(g[0].size) != int(esp["genuinos"]) or int(i[0].size) != int(esp["impostores"])}
        pc = x07.montar_pares_cvrl((g[0], g[1]), (i[0], i[1]), manifesto["image_id"].astype(str).tolist())
        if pc["n_ausentes"]:
            linhas_csv.append({"sistema": SISTEMA, "base": base, "n_genuinos_lista": contagens["genuinos"],
                               "n_impostores_lista": contagens["impostores"], "n_nomes_nao_encontrados": pc["n_ausentes"],
                               "veredito": "nao_aplicavel"})
            vered[f"osiris/{base}"] = {"veredito": "nao_aplicavel",
                                       "motivo": f"{pc['n_ausentes']} nomes da lista não estão no manifesto (K6)"}
            vered[f"contagens/{base}"] = contagens
            continue
        ex.npz_artefato(f"conferencia_externa/pares_cvrl_{base}.npz", image_ids=pc["image_ids"], idx_a=pc["idx_a"],
                        idx_b=pc["idx_b"], label=pc["label"])
        t = tmpl[base]
        r = escores_osiris(t, palavras_de(t, p), pc["image_ids"], pc["idx_a"], pc["idx_b"],
                           threads=int(p["casamento"]["threads"]), bloco=int(p["casamento"]["bloco"]))
        s = r["osiris"]
        common.save_scores(ex.caminho_artefato(f"conferencia_externa/scores_osiris_cvrl_{base}.npz"), s,
                           {"system": SISTEMA, "pairset": f"cvrl_{base}", "rotulo": ROTULO, "base": base})
        mo = x07.metricas_do_bloco(s, pc["label"], "omit", (0.001, 0.0001))
        mr = x07.metricas_do_bloco(s, pc["label"], "reject", (0.001,))
        pub = float(ref[base]["eer"])
        v, dif, tol = veredito_x08(mo["eer"], pub, float(ce["tolerancia_relativa"]))
        falhou = ~t.ok[x07.linhas_dos_templates(t, pc["image_ids"])]
        linhas_csv.append({"sistema": SISTEMA, "base": base, "n_genuinos_lista": contagens["genuinos"],
                           "n_impostores_lista": contagens["impostores"], "n_nomes_nao_encontrados": 0,
                           "n_imagens_lista": int(pc["image_ids"].size), "n_imagens_sem_template": int(falhou.sum()),
                           "fte_imagens": float(falhou.mean()), "fracao_pares_sem_escore": float(np.isnan(s).mean()),
                           "eer_omit": mo["eer"], "fnmr_fmr_0_001": mo["fnmr@fmr=0.001"],
                           "fnmr_fmr_0_0001": mo["fnmr@fmr=0.0001"], "dprime": mo["dprime"], "eer_reject": mr["eer"],
                           "eer_publicado": pub, "fonte": ref.get("fonte"), "diferenca_pp": dif, "tolerancia_pp": tol,
                           "veredito": v, "fte_publicada": float(ref[base]["fte"])})
        vered[f"osiris/{base}"] = {"veredito": v, "eer_local": mo["eer"], "eer_publicado": pub, "diferenca_pp": dif,
                                   "tolerancia_pp": tol}
        vered[f"contagens/{base}"] = contagens
    avisos = {}
    for base, t in tmpl.items():
        n = int(t.image_ids.size)
        falha_local = int(np.isin(t.status, MOTIVOS_FALHA_LOCAL).sum())
        fte = float((~t.ok).mean())
        pub = float(ref[base]["fte"]) if base in ref else None
        avisos[f"osiris/{base}"] = {"fte_local": fte, "n_excecao_leitura_infra": falha_local, "n_imagens": n,
                                    "fte_publicada": pub, "aviso": x07.aviso_falha_local(fte, falha_local, n, pub,
                                                                                         ce["aviso"])}
    for linha in linhas_csv:
        a = avisos.get(f"osiris/{linha['base']}")
        linha["n_falhas_excecao_leitura_infra"] = a["n_excecao_leitura_infra"] if a else None
        linha["aviso_falha_local"] = a["aviso"] if a else None
    colunas = ["sistema", "base", "n_genuinos_lista", "n_impostores_lista", "n_nomes_nao_encontrados", "n_imagens_lista",
               "n_imagens_sem_template", "fte_imagens", "fracao_pares_sem_escore", "eer_omit", "fnmr_fmr_0_001",
               "fnmr_fmr_0_0001", "dprime", "eer_reject", "eer_publicado", "fonte", "diferenca_pp", "tolerancia_pp",
               "veredito", "fte_publicada", "n_falhas_excecao_leitura_infra", "aviso_falha_local"]
    ex.csv_bloco("conferencia_externa.csv", linhas_csv, colunas)
    ex.json_bloco("conferencia_externa.json", {"veredito": vered, "aviso_falha_local": avisos, "gravado_em": agora(),
                                               "codigo_id": ex.codigo_id})
    ex.csv("controles.csv", x07.linhas_de_controle(ex.controles))
    ex.finalizar({"veredito": {k: v.get("veredito") for k, v in vered.items() if "veredito" in v}})
    return {"veredito": vered, "avisos": avisos}


# ============================================================================
# Etapa pontuar
# ============================================================================

def caminho_escores(ex: ExecucaoX08, conjunto: str) -> Path:
    return ex.dir_artefatos / "escores" / f"scores_{SISTEMA}_{conjunto}.npz"


def etapa_pontuar(ex: ExecucaoX08) -> dict:
    p = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, p, "pontuar")
    if not (ex.dir_bloco / "conferencia_externa.json").is_file():
        raise TravaRecusou("a conferência externa ainda não gravou o veredito (seção 4.10, ordem)")
    casador_conferido(ex)
    tmpl = carregar_templates(ex)
    n_folds = int(p["incerteza"]["n_folds"])
    feitos = []
    for base, t in sorted(tmpl.items()):
        pal = palavras_de(t, p)
        for nome in x07.conjuntos_da_base(base, n_folds):
            pares = ex.pares(nome)
            sha_pares = comum.sha256_arquivo(layout.pairs_path(ex.cfg, nome))
            t0 = time.perf_counter()
            r = escores_osiris(t, pal, pares.image_ids, pares.idx_a, pares.idx_b,
                               threads=int(p["casamento"]["threads"]), bloco=int(p["casamento"]["bloco"]))
            s = r["osiris"]
            gen = pares.label == 1
            meta = {"system": SISTEMA, "pairset": nome, "dataset": base, "rotulo": ROTULO, "pairs_sha256": sha_pares,
                    "templates_sha256": comum.sha256_arquivo(t.path), "probe": "idx_a", "gallery": "idx_b",
                    "score_convention": "similaridade = 1 − distância de Hamming fracionária do OSIRIS (código de "
                                        "idx_a deslocado de −10 a +10); NaN com máscara total vazia",
                    "n_pairs": int(s.size), "n_nan_genuine": int(np.isnan(s[gen]).sum()),
                    "n_nan_impostor": int(np.isnan(s[~gen]).sum()),
                    "n_pares_sem_escore_por_mascara": int(r["sem_escore_por_mascara"]),
                    "seconds": time.perf_counter() - t0}
            common.save_scores(ex.caminho_artefato(f"escores/scores_{SISTEMA}_{nome}.npz"), s, meta)
            feitos.append(f"{SISTEMA}/{nome}")
            log.info("pontuar: %s concluído", nome)
    ex.finalizar({"escores": feitos})
    return {"escores": feitos}


# ============================================================================
# Avaliação (seções 4.7 e 4.8, com comum_todos de três e de cinco sistemas)
# ============================================================================

@dataclass
class _OkX07:
    """O que a avaliação precisa de um template do X07: os nomes e a leitura principal (motivo vazio)."""

    metodo: str
    base: str
    image_ids: np.ndarray
    _ok: np.ndarray

    @property
    def ok(self) -> np.ndarray:
        return self._ok

    def ok_de(self, _s: str) -> np.ndarray:
        return self._ok


class Avaliacao(x07.Avaliacao):
    """A avaliação do X07 com o ``osiris`` como sistema novo e os dois ``comum_todos`` da seção 4.11."""

    def __init__(self, ex: ExecucaoX08, tmpl: Mapping[str, TemplatesOSIRIS], ce: Mapping[str, Any], x7: DadosX07) -> None:
        self.ex = ex
        self.p = ex.parametros
        self.tmpl = {(SISTEMA, b): t for b, t in tmpl.items()}
        self.ce = ce
        self.x7 = x7
        inc = self.p["incerteza"]
        self.n_boot, self.ci = int(inc["n_boot"]), float(inc["ci_level"])
        self.n_folds = int(inc["n_folds"])
        self.sementes = fold_bootstrap_seeds(int(inc["semente_bootstrap"]), self.n_folds)
        self.metricas = tuple(inc["metricas"])
        self.met_semregra = tuple(inc.get("metricas_mesmo_lado", ("eer", METRICA_FNMR_01)))
        self.met_lado = tuple(inc["metricas_mesmo_lado"])
        self.ilustrativa = str(inc["metrica_ilustrativa"])
        self.linhas_met: list[dict] = []
        self.met: dict[tuple, dict[Any, float]] = {}
        self.dif_fold: dict[tuple[str, str, str], list] = {}
        self.dif: dict[tuple[str, str, str], Any] = {}
        self.linhas_dif: list[dict] = []
        self.fte_fold: dict[tuple[str, str, str], list] = {}
        self.fte_partes: dict[tuple[str, str], list] = {}
        self.linhas_conj: list[dict] = []
        self.lim_val: list[dict] = []
        self.ap: dict[tuple[str, str, str], list[dict]] = {}
        self.det: dict[int, dict[str, dict]] = {}
        self.sem_escore: dict[tuple[str, str], int] = {}
        self.codes_b: dict[str, np.ndarray] = {}
        self.cinco: dict[str, bool] = {}

    # -- utilidades --------------------------------------------------------

    def sistemas(self, base: str) -> list[str]:
        return [SISTEMA] if (SISTEMA, base) in self.tmpl else []

    def t_de(self, sistema: str, base: str):
        if sistema == SISTEMA:
            return self.tmpl[(SISTEMA, base)]
        r = self.x7.ok(sistema, base)
        if r is None:
            raise ErroX08(f"sem templates do X07 para {sistema}/{base}")
        return _OkX07(sistema, base, r[0], r[1])

    def ok_img(self, sistema: str, base: str, image_ids: Sequence[str]) -> np.ndarray:
        if sistema == SISTEMA_B:
            return self.ok_b(base, image_ids)
        t = self.t_de(sistema, base)
        return t.ok_de(sistema)[x07.linhas_dos_templates(t, image_ids)]

    def escores(self, sistema: str, conjunto: str) -> tuple[np.ndarray, dict]:
        return self.ex.escores_de(caminho_escores(self.ex, conjunto))

    def x07_do_conjunto(self, conjunto: str) -> dict[str, np.ndarray]:
        """Escores do HDBIF (com a regra R-H) e do ArcIris gravados pelo X07, se os dois existirem no conjunto."""
        if not all(self.x7.tem_escores(s, conjunto) for s in SISTEMAS_X07):
            return {}
        return {s: self.x7.escores(s, conjunto) for s in SISTEMAS_X07}

    # -- leituras e diferenças -----------------------------------------------

    def comparacoes(self, base: str, C: Mapping[str, np.ndarray], A: Sequence[np.ndarray], B: np.ndarray,
                    X7: Mapping[str, np.ndarray] | None = None) -> list:
        _ap = x07._aplicar
        out = []
        x = C[SISTEMA]
        mets = self.metricas
        m_ac = np.isnan(x)
        m_bc = np.isnan(x) | np.isnan(B)
        out.append((f"{SISTEMA}-cnn", "reject", [x], list(A), "reject", mets))
        out.append((f"{SISTEMA}-cnn", "comum_ac", [_ap(m_ac, x)], [_ap(m_ac, a) for a in A], "omit", mets))
        out.append((f"{SISTEMA}-openiris", "reject", [x], [B], "reject", mets))
        out.append((f"{SISTEMA}-openiris", "comum_bc", [_ap(m_bc, x)], [_ap(m_bc, B)], "omit", mets))
        out.append((f"{SISTEMA}-cnn", LEITURA_TODOS_3, [_ap(m_bc, x)], [_ap(m_bc, a) for a in A], "omit", mets))
        out.append((f"{SISTEMA}-openiris", LEITURA_TODOS_3, [_ap(m_bc, x)], [_ap(m_bc, B)], "omit", mets))
        if X7:
            m5 = m_bc.copy()
            for s in SISTEMAS_X07:
                m5 |= np.isnan(X7[s])
            out.append((f"{SISTEMA}-cnn", LEITURA_TODOS_5, [_ap(m5, x)], [_ap(m5, a) for a in A], "omit", mets))
            out.append((f"{SISTEMA}-openiris", LEITURA_TODOS_5, [_ap(m5, x)], [_ap(m5, B)], "omit", mets))
        return out

    def metricas_do_conjunto(self, nome: str, base: str, fold: Any, pares: layout.PairSet, A: Sequence[np.ndarray],
                             B: np.ndarray, C: Mapping[str, np.ndarray], X7: Mapping[str, np.ndarray] | None = None
                             ) -> None:
        _ap = x07._aplicar
        S = len(pares.subjects)
        lab = pares.label
        folds_a = [fold] if fold is not None else list(range(len(A)))
        for k, a in zip(folds_a, A):
            self.metrica_linhas(SISTEMA_A, k, base, nome, "reject", "", a, lab, "reject", S)
        fb = fold if fold is not None else ""
        x = C[SISTEMA]
        for pol in ("reject", "omit"):
            self.metrica_linhas(SISTEMA_B, fb, base, nome, pol, "", B, lab, pol, S)
            self.metrica_linhas(SISTEMA, fb, base, nome, pol, "", x, lab, pol, S)
        m = np.isnan(x)
        self.metrica_linhas(SISTEMA, fb, base, nome, "comum_ac", SISTEMA, _ap(m, x), lab, "omit", S)
        for k, a in zip(folds_a, A):
            self.metrica_linhas(SISTEMA_A, k, base, nome, "comum_ac", SISTEMA, _ap(m, a), lab, "omit", S)
        m = np.isnan(x) | np.isnan(B)
        self.metrica_linhas(SISTEMA, fb, base, nome, "comum_bc", SISTEMA, _ap(m, x), lab, "omit", S)
        self.metrica_linhas(SISTEMA_B, fb, base, nome, "comum_bc", SISTEMA, _ap(m, B), lab, "omit", S)
        de3 = "openiris+osiris"
        for k, a in zip(folds_a, A):
            self.metrica_linhas(SISTEMA_A, k, base, nome, LEITURA_TODOS_3, de3, _ap(m, a), lab, "omit", S)
        self.metrica_linhas(SISTEMA_B, fb, base, nome, LEITURA_TODOS_3, de3, _ap(m, B), lab, "omit", S)
        self.metrica_linhas(SISTEMA, fb, base, nome, LEITURA_TODOS_3, de3, _ap(m, x), lab, "omit", S)
        if X7:
            m5 = m.copy()
            for s in SISTEMAS_X07:
                m5 |= np.isnan(X7[s])
            de5 = "openiris+hdbif+arciris+osiris"
            for k, a in zip(folds_a, A):
                self.metrica_linhas(SISTEMA_A, k, base, nome, LEITURA_TODOS_5, de5, _ap(m5, a), lab, "omit", S)
            self.metrica_linhas(SISTEMA_B, fb, base, nome, LEITURA_TODOS_5, de5, _ap(m5, B), lab, "omit", S)
            for s in SISTEMAS_X07:
                self.metrica_linhas(s, fb, base, nome, LEITURA_TODOS_5, de5, _ap(m5, X7[s]), lab, "omit", S)
            self.metrica_linhas(SISTEMA, fb, base, nome, LEITURA_TODOS_5, de5, _ap(m5, x), lab, "omit", S)

    def diferencas_fold(self, k: int, pares: layout.PairSet, A: np.ndarray, B: np.ndarray,
                        C: Mapping[str, np.ndarray], X7: Mapping[str, np.ndarray] | None = None) -> None:
        for comp, leitura, xs, ys, pol, mets in self.comparacoes("thousand", C, [A], B, X7):
            b = x07.diferenca_fold(xs[0], ys[0], pares, mets, pol, self.sementes[k], self.n_boot, self.ci)
            self.dif_fold.setdefault((comp, "thousand", leitura), []).append(b)
            self.linha_dif(comp, f"fold{k}", "thousand", leitura, b)

    def mesmo_lado(self, k: int, pares: layout.PairSet, A: np.ndarray, B: np.ndarray, C: Mapping[str, np.ndarray]) -> None:
        _ap = x07._aplicar
        sel = x07.selecao_mesmo_lado(pares)
        lab = pares.label[sel]
        c = SISTEMA
        x = C[c]
        m_ac, m_bc = np.isnan(x), np.isnan(x) | np.isnan(B)
        itens = [(f"{c}-cnn", "reject_mesmo_lado", x, A, "reject"),
                 (f"{c}-cnn", "comum_ac_mesmo_lado", _ap(m_ac, x), _ap(m_ac, A), "omit"),
                 (f"{c}-openiris", "reject_mesmo_lado", x, B, "reject"),
                 (f"{c}-openiris", "comum_bc_mesmo_lado", _ap(m_bc, x), _ap(m_bc, B), "omit")]
        for comp, leitura, xx, yy, pol in itens:
            b = x07.diferenca_fold(xx, yy, pares, self.met_lado, pol, self.sementes[k], self.n_boot, self.ci, sel)
            self.dif_fold.setdefault((comp, "thousand", leitura), []).append(b)
            self.linha_dif(comp, f"fold{k}", "thousand", leitura, b)
            ref = comp.split("-", 1)[1]
            for sis, grupo, v in ((c, b.x, xx[sel]), (ref, b.y, yy[sel])):
                ev = common.evaluate_scores(v, lab, (0.001,), (pol,))
                for metrica, est in grupo.items():
                    self.linhas_met.append({
                        "sistema": sis, "fold": k, "base": "thousand", "conjunto": pares.name, "leitura": leitura,
                        "leitura_de": c, "metrica": metrica, "valor": est.estimate, "n_genuinos": ev["n_genuine"],
                        "n_impostores": ev["n_impostor"],
                        "n_genuinos_usados": ev["n_genuine"] - (ev["n_nan_genuine"] if pol == "omit" else 0),
                        "n_impostores_usados": ev["n_impostor"] - (ev["n_nan_impostor"] if pol == "omit" else 0),
                        "n_individuos": len(pares.subjects)})

    def limiares(self, k: int, pares: layout.PairSet, C: Mapping[str, np.ndarray]) -> None:
        from irisauth.experiments.complementar import e1_alcance, validacao_b

        M = draw_multiplicities(len(pares.subjects), self.n_boot, self.sementes[k])
        est = e1_alcance.Estrutura.de_pares(pares.label, pares.subj_a, pares.subj_b, len(pares.subjects))
        nome_val = layout.thousand_pairset_name("val", k)
        pv = self.ex.pares(nome_val)
        c = SISTEMA
        sv, _ = self.escores(c, nome_val)
        gv, iv = biometric.split_scores(sv, pv.label)
        g, i = biometric.split_scores(C[c], pares.label)
        for pol in ("reject", "omit"):
            try:
                linhas = validacao_b.linhas_do_fold(k, gv, iv, (0.01, 0.001), (pol,))
            except validacao_b.LimiarNaoFinito:
                for chave in validacao_b.chaves((0.01, 0.001)):
                    self.lim_val.append({"sistema": c, "fold": k, "fold_relatorio": comum.rotulo_fold(k),
                                         "politica": pol, "chave": chave, "limiar": "limiar não finito",
                                         "rotulo": self.ex.rotulo})
                    self.ap.setdefault((c, pol, chave), []).append({"fold": k, "nao_finito": True})
                continue
            for row in linhas:
                self.lim_val.append({"sistema": c, "fold": k, "fold_relatorio": comum.rotulo_fold(k),
                                     **{kk: row[kk] for kk in ("politica", "chave", "limiar", "fmr_validacao",
                                                               "fnmr_validacao", "falsos_aceites_validacao",
                                                               "genuinos_com_escore", "genuinos_sem_escore",
                                                               "impostores_com_escore", "impostores_sem_escore")},
                                     "rotulo": self.ex.rotulo})
                t = float(row["limiar"])
                fmr, fnmr = biometric.rates_at_threshold(g, i, t, pol)
                cont = e1_alcance.contagens_no_limiar(C[c], est, pol, t)
                fmr_b, fnmr_b = e1_alcance.taxas_por_replica(cont, M)
                self.ap.setdefault((c, pol, row["chave"]), []).append({
                    "fold": k, "nao_finito": False, "limiar": t, "fmr_validacao": row["fmr_validacao"],
                    "fnmr_validacao": row["fnmr_validacao"], "fmr_teste": float(fmr), "fnmr_teste": float(fnmr),
                    "fmr_rep": fmr_b, "fnmr_rep": fnmr_b, "falsos_aceites": int(cont.fa_direto)})

    # -- passadas -------------------------------------------------------------

    def thousand(self, reg: x07.Registrados) -> None:
        if not self.sistemas("thousand"):
            return
        for k in range(self.n_folds):
            nome = layout.thousand_pairset_name("test", k)
            pares = self.ex.pares(nome)
            A, _ = reg.escore(k, SISTEMA_A, nome)
            B, _ = reg.escore(k, SISTEMA_B, nome)
            s, meta = self.escores(SISTEMA, nome)
            C = {SISTEMA: s}
            self.sem_escore[(SISTEMA, nome)] = meta.get("n_pares_sem_escore_por_mascara")
            X7 = self.x07_do_conjunto(nome)
            self.cinco[nome] = bool(X7)
            self.i13(nome, "thousand", pares, C)
            self.metricas_do_conjunto(nome, "thousand", k, pares, [A], B, C, X7)
            self.diferencas_fold(k, pares, A, B, C, X7)
            self.mesmo_lado(k, pares, A, B, C)
            M = draw_multiplicities(len(pares.subjects), self.n_boot, self.sementes[k])
            self.fte("thousand", nome, k, pares, M, C, B)
            self.limiares(k, pares, C)
            self.det[k] = {}
            for rot, v in (("A", A), ("B", B), (SISTEMA, s)):
                g, i = biometric.split_scores(v, pares.label)
                self.det[k][rot] = biometric.det_points(g, i, "reject", max_points=300)
            reg.esquecer(nome)
            log.info("avaliar: Fold %d concluído", k + 1)
        for chave, itens in self.dif_fold.items():
            if chave[1] == "thousand":
                agg = x07.agregado_independente(itens, self.ci)
                self.dif[chave] = agg
                self.linha_dif(chave[0], "agregado", "thousand", chave[2], agg)

    def fora_do_thousand(self, reg: x07.Registrados) -> None:
        inc = self.p["incerteza"]
        for base in ("interval", "lamp"):
            if not self.sistemas(base):
                continue
            nome = CONJUNTO_DA_BASE[base]
            pares = self.ex.pares(nome)
            A = [reg.escore(k, SISTEMA_A, nome)[0] for k in range(self.n_folds)]
            B, _ = reg.escore(0, SISTEMA_B, nome)
            s, meta = self.escores(SISTEMA, nome)
            C = {SISTEMA: s}
            self.sem_escore[(SISTEMA, nome)] = meta.get("n_pares_sem_escore_por_mascara")
            X7 = self.x07_do_conjunto(nome)
            self.cinco[nome] = bool(X7)
            self.i13(nome, base, pares, C)
            self.metricas_do_conjunto(nome, base, None, pares, A, B, C, X7)
            sem = int(inc["sementes_conjuntas"][base])
            M = x07.multiplicidades_conjuntas(pares, sem, self.n_boot)
            for comp, leitura, xs, ys, pol, mets in self.comparacoes(base, C, A, B, X7):
                b = x07.diferenca_conjunta(xs, ys, pares, M, mets, pol, sem, self.ci)
                self.dif[(comp, base, leitura)] = b
                self.linha_dif(comp, "agregado", base, leitura, b)
            self.fte(base, nome, None, pares, M, C, B)
            reg.esquecer(nome)
            log.info("avaliar: %s concluído", base)

    def cruzamento(self) -> list[dict]:
        out = []
        for base in BASES:
            if (SISTEMA, base) not in self.tmpl:
                continue
            mani = layout.load_manifest(self.ex.cfg, base)["image_id"].astype(str).tolist()
            sist = [SISTEMA_B] + [s for s in SISTEMAS_X07 if self.x7.ok(s, base) is not None] + [SISTEMA]
            sem = {s: ~self.ok_img(s, base, mani) for s in sist}
            for i, s1 in enumerate(sist):
                for s2 in sist[i + 1:]:
                    a, b = sem[s1], sem[s2]
                    out.append({"base": base, "sistema_1": s1, "sistema_2": s2, "n_imagens": len(mani),
                                "so_1": int((a & ~b).sum()), "so_2": int((~a & b).sum()), "ambos": int((a & b).sum()),
                                "nenhum": int((~a & ~b).sum())})
        return out

    def regra_do_artigo(self) -> list[dict]:
        return []


# ============================================================================
# Leitura (seção 7 com 7.10) e relatório
# ============================================================================

def frase_7_7_osiris(base: str, v: Mapping[str, Any], fonte: str) -> str:
    """Seção 7.7 com o veredito do X08 (seção 4.11). DESVIO DA ESPECIFICAÇÃO: as frases fixadas da 7.7, com o nome do
    veredito do X08, a tolerância dita como 25% do valor publicado e a frase da seção 4.11 sobre os parâmetros."""
    if v.get("veredito") == "nao_aplicavel":
        return f"A conferência externa de {NOMES_BASE[base]} não foi feita: {v.get('motivo', '')}."
    x, y, dif, tol = float(v["eer_local"]), float(v["eer_publicado"]), float(v["diferenca_pp"]), float(v["tolerancia_pp"])
    cab = (f"Nas listas de pares do artigo, o OSIRIS local deu EER de {fmt_pct(x)}% em {NOMES_BASE[base]}, contra "
           f"{x07._fmt_pub(y)}% publicados ({fonte}); diferença de {x07._sinal(common.fmt_num(dif, 2))} p.p.")
    if v["veredito"] == "mesma_ordem_de_grandeza":
        return (f"{cab}, dentro da tolerância de {common.fmt_num(tol, 2)} p.p. (25% do valor publicado) fixada antes: "
                "mesma ordem de grandeza. O artigo não diz os parâmetros que usou.")
    t = (f"{cab}, fora da tolerância de {common.fmt_num(tol, 2)} p.p. (25% do valor publicado) fixada antes: fora da "
         "ordem de grandeza. A instalação local não foi validada contra a fonte. A causa não foi investigada; as "
         "diferenças conhecidas são as versões das bibliotecas, a decodificação das imagens e a origem da cópia do CASIA "
         "(espelho de terceiros). O artigo não diz os parâmetros que usou.")
    if 100.0 * x > y:
        t += " O OSIRIS local erra mais que o publicado; a comparação com A fica enviesada a favor de A."
    else:
        t += " O OSIRIS local erra menos que o publicado; a comparação com A fica enviesada contra A."
    return t


def _est_do_csv(r: Mapping[str, str]) -> Estimate:
    def f(k: str) -> float:
        try:
            return float(r.get(k, "nan"))
        except (TypeError, ValueError):
            return float("nan")

    return Estimate(str(r.get("metrica", "eer")), f("estimativa"), f("ic_baixo"), f("ic_alto"), 0.95, f("erro_padrao"),
                    float("nan"), int(float(r.get("n_boot") or 0)), int(float(r.get("n_validas") or 0)), np.zeros(0))


def _dif_x07(linhas: Sequence[Mapping[str, str]], comp: str, leitura: str, metrica: str) -> Estimate | None:
    r = x07._linha(linhas, comparacao=comp, escopo="agregado", base="thousand", leitura=leitura, metrica=metrica)
    return _est_do_csv(r) if r else None


@dataclass
class ComparadorNaSintese:
    """O que a síntese (seção 7.5) precisa de um comparador: o item, os rótulos e as frases."""

    item: x07.ItemSintese
    r73: str = "sem_intervalo"
    t73: str = ""
    t711: str = ""
    repete: bool = False
    muda_712: bool = False
    adv_71: str = ""
    aviso_t: str = ""


def _vered_do(ce: Mapping[str, Any], chave: str) -> dict[str, dict]:
    out = {}
    for base in ("thousand", "lamp"):
        v = (ce.get("veredito") or {}).get(f"{chave}/{base}")
        if v and v.get("veredito") in ("reproduz", "nao_reproduz", "mesma_ordem_de_grandeza", "fora_da_ordem_de_grandeza"):
            out[base] = v
    return out


def _nao_reproduz(v: Mapping[str, Any]) -> bool:
    return v.get("veredito") in ("nao_reproduz", "fora_da_ordem_de_grandeza")


def comparador_x07(x7: DadosX07, c: str, lim: Mapping[str, Any]) -> ComparadorNaSintese | None:
    """HDBIF e ArcIris na síntese do X08, a partir das tabelas publicadas do X07 (sem recalcular)."""
    if not x7.disponivel:
        return None
    nome = NOMES_SISTEMA[c]
    dif = x7.csv("diferencas.csv")
    fb = [r for r in x7.csv("falhas_por_base.csv") if r["sistema"] == c and r["base"] == "thousand" and r["motivo"] == "total"]
    cruz = x7.csv("cruzamento_falhas.csv")
    ce7 = x7.json("conferencia_externa.json")
    vered = _vered_do(ce7, "hdbif_semregra" if c == "hdbif" else c)
    nao_rep = bool(vered) and all(_nao_reproduz(v) for v in vered.values())
    base_v = "thousand" if "thousand" in vered else (next(iter(vered)) if vered else "thousand")
    direcao = ""
    if vered:
        v = vered[base_v]
        direcao = "maior" if 100.0 * float(v["eer_local"]) > float(v["eer_publicado"]) else "menor"
    e72 = _dif_x07(dif, f"{c}-cnn", "reject", METRICA_EER)
    rodou = bool(fb) and e72 is not None
    item = x07.ItemSintese(nome, rodou, fora_da_contagem=nao_rep, direcao_local=direcao, base_veredito=base_v,
                           sem_veredito=not vered,
                           motivo_fora=("não rodou no Thousand" if not rodou else
                                        ("a instalação local não reproduziu o valor publicado" if nao_rep else "")),
                           bases_nao_reproduz=[b for b, v in vered.items() if _nao_reproduz(v)])
    out = ComparadorNaSintese(item)
    if not rodou:
        return out
    item.est_72 = e72
    item.rotulo_72 = x07.rotulo_est(e72)
    e73 = _dif_x07(dif, f"{c}-cnn", "comum_ac", METRICA_EER)
    out.r73, out.t73 = x07.frase_7_3(nome, e73, METRICA_EER) if e73 is not None else ("sem_intervalo", "")
    n_tot, N_tot = int(float(fb[0]["n_falhas"])), int(float(fb[0]["n_imagens"]))
    fte = n_tot / N_tot if N_tot else float("nan")
    out.repete, out.t711 = x07.frase_7_11(nome, item.rotulo_72, out.r73, fte)
    e_lado = _dif_x07(dif, f"{c}-cnn", "reject_mesmo_lado", METRICA_EER)
    out.muda_712 = e_lado is not None and x07.rotulo_est(e_lado) != item.rotulo_72
    k_b = next((int(float(r["ambos"])) for r in cruz if r["base"] == "thousand" and r["sistema_1"] == SISTEMA_B
                and r["sistema_2"] == c), 0)
    r71, t71 = x07.frase_7_1(nome, n_tot, N_tot, k_b, c == "hdbif", lim)
    if r71 == "adverso":
        out.adv_71 = t71.split(". ")[0] + "."
    a = (ce7.get("aviso_falha_local") or {}).get(f"{c}/thousand")
    if a and a.get("aviso"):
        out.aviso_t = x07.frase_aviso(nome, "thousand", a)
    return out


def montar_leitura(av: Avaliacao) -> dict:
    """As frases da seção 7 para o ``osiris`` (com 7.10) e a síntese da seção 7.5 com os três comparadores."""
    p = av.p
    lim = p["leitura"]
    ce = av.ce
    avisos = ce.get("aviso_falha_local", {})
    nome = NOMES_SISTEMA[SISTEMA]
    fr: dict[str, Any] = {"7.1": {}, "7.2": {}, "7.3": {}, "7.4": {}, "7.6": [], "7.7": [], "7.9": {}, "7.10": [],
                          "7.11": [], "7.12": [], "rotulos": {}, "avisos": {}}
    fb = {(r["sistema"], r["base"]): r for r in av.linhas_falhas_por_base() if r["motivo"] == "total"}
    cruz = av.cruzamento()
    for base in BASES:
        a = avisos.get(f"{SISTEMA}/{base}")
        if a and a.get("aviso"):
            fr["avisos"][f"{SISTEMA}/{base}"] = x07.frase_aviso(nome, base, a)
    av_t = fr["avisos"].get(f"{SISTEMA}/thousand", "")
    vered = _vered_do(ce, SISTEMA)
    nao_rep = bool(vered) and all(_nao_reproduz(v) for v in vered.values())
    base_v = "thousand" if "thousand" in vered else (next(iter(vered)) if vered else "thousand")
    direcao = ""
    if vered:
        v = vered[base_v]
        direcao = "maior" if 100.0 * float(v["eer_local"]) > float(v["eer_publicado"]) else "menor"
    rodou = (SISTEMA, "thousand") in av.tmpl
    item = x07.ItemSintese(nome, rodou, fora_da_contagem=nao_rep, direcao_local=direcao, base_veredito=base_v,
                           sem_veredito=not vered,
                           motivo_fora=("não rodou no Thousand" if not rodou else
                                        ("a instalação local não reproduziu o valor publicado" if nao_rep else "")),
                           bases_nao_reproduz=[b for b, v in vered.items() if _nao_reproduz(v)])
    if item.bases_nao_reproduz:
        # DESVIO DA ESPECIFICAÇÃO (seção 7.7, item 1, como no X07): o texto do aviso não é fixado.
        fr.setdefault("avisos_veredito", []).append(
            f"Aviso em toda linha do OSIRIS: a instalação local ficou fora da ordem de grandeza do valor publicado em "
            f"{x07._lista([NOMES_BASE[b] for b in item.bases_nao_reproduz])} (seções 4.11 e 7.7).")
    eu = ComparadorNaSintese(item)
    fr["7.10"] = [FRASE_7_10_FTE, FRASE_7_10_PARAMETROS]
    if rodou:
        n_tot = int(fb[(SISTEMA, "thousand")]["n_falhas"])
        N_tot = int(fb[(SISTEMA, "thousand")]["n_imagens"])
        k_b = next((int(r["ambos"]) for r in cruz if r["base"] == "thousand" and r["sistema_1"] == SISTEMA_B
                    and r["sistema_2"] == SISTEMA), 0)
        r71, t71 = x07.frase_7_1(nome, n_tot, N_tot, k_b, False, lim)
        fte = n_tot / N_tot
        # Seção 7.10: a primeira frase a mais vai com a seção 7.1.
        fr["7.1"][SISTEMA] = t71 + " " + FRASE_7_10_FTE + (" " + av_t if av_t else "")
        fr["rotulos"][f"7.1/{SISTEMA}"] = r71
        if r71 == "adverso":
            eu.adv_71 = t71.split(". ")[0] + "."
        for metrica in (METRICA_EER, METRICA_FNMR_01):
            d = av.dif[(f"{SISTEMA}-cnn", "thousand", "reject")].diff[metrica]
            r72, t72 = x07.frase_7_2(nome, d, metrica, fte)
            if metrica == METRICA_EER:
                # Seção 7.10: se o EER com reject ficar acima do de A, a frase da linha de base clássica; sempre a dos
                # parâmetros distribuídos.
                if float(d.estimate) > 0:
                    t72 += " " + FRASE_7_10_LINHA_DE_BASE
                    fr["7.10"].insert(1, FRASE_7_10_LINHA_DE_BASE)
                t72 += " " + FRASE_7_10_PARAMETROS
            fr["7.2"][f"{SISTEMA}/{metrica}"] = t72 + (" " + av_t if av_t else "")
            fr["rotulos"][f"7.2/{SISTEMA}/{metrica}"] = r72
            d3 = av.dif[(f"{SISTEMA}-cnn", "thousand", "comum_ac")].diff[metrica]
            r73, t73 = x07.frase_7_3(nome, d3, metrica)
            fr["7.3"][f"{SISTEMA}/{metrica}"] = t73
            fr["rotulos"][f"7.3/{SISTEMA}/{metrica}"] = r73
        item.rotulo_72 = fr["rotulos"][f"7.2/{SISTEMA}/{METRICA_EER}"]
        item.est_72 = av.dif[(f"{SISTEMA}-cnn", "thousand", "reject")].diff[METRICA_EER]
        eu.r73 = fr["rotulos"][f"7.3/{SISTEMA}/{METRICA_EER}"]
        eu.t73 = fr["7.3"][f"{SISTEMA}/{METRICA_EER}"]
        fr["7.4"][SISTEMA] = x07.frase_7_4(nome, av.dif[(f"{SISTEMA}-openiris", "thousand", "reject")].diff[METRICA_EER],
                                           av.dif[(f"{SISTEMA}-openiris", "thousand", "comum_bc")].diff[METRICA_EER])
        eu.repete, eu.t711 = x07.frase_7_11(nome, item.rotulo_72, eu.r73, fte)
        fr["7.11"].append(eu.t711)
        for leitura, todos_l in (("reject", "reject_mesmo_lado"), ("comum_ac", "comum_ac_mesmo_lado")):
            d0 = av.dif[(f"{SISTEMA}-cnn", "thousand", leitura)]
            d1 = av.dif[(f"{SISTEMA}-cnn", "thousand", todos_l)]
            muda, t712 = x07.frase_7_12(nome, leitura, d1.diff[METRICA_EER], d0.diff[METRICA_EER],
                                        d0.y[METRICA_EER].estimate, d1.y[METRICA_EER].estimate,
                                        d0.x[METRICA_EER].estimate, d1.x[METRICA_EER].estimate)
            fr["7.12"].append(t712)
            if muda and leitura == "reject":
                eu.muda_712 = True
        fe, ne = av.estimativas_a_priori(SISTEMA, "reject", "fmr_0.001")
        nf = [r["fold"] for r in av.ap.get((SISTEMA, "reject", "fmr_0.001"), []) if r["nao_finito"]]
        fr["7.9"][SISTEMA] = x07.frase_7_9(nome, fe, ne, nf)
        eu.aviso_t = av_t
    for base in ("interval", "lamp"):
        if (SISTEMA, base) not in av.tmpl:
            continue
        x = av.valor(SISTEMA, base, "reject", "", METRICA_EER)
        y = av.valor(SISTEMA_A, base, "reject", "", METRICA_EER)
        z = av.valor(SISTEMA_B, base, "reject", "", METRICA_EER)
        t76 = x07.frase_7_6(base, nome, x, y, z, av.dif[(f"{SISTEMA}-cnn", base, "reject")].diff[METRICA_EER], SISTEMA)
        a = fr["avisos"].get(f"{SISTEMA}/{base}")
        fr["7.6"].append(t76 + (" " + a if a else ""))
    ref = p["conferencia_externa"]["referencia"][SISTEMA]
    for base in ("thousand", "lamp"):
        v = (ce.get("veredito") or {}).get(f"{SISTEMA}/{base}")
        if v:
            fr["7.7"].append(frase_7_7_osiris(base, v, str(ref.get("fonte", ""))))
    fr["7.7"].append("O artigo não define FTE; a comparação não tem veredito.")
    # Síntese (seção 7.5) com HDBIF e ArcIris (tabelas publicadas do X07) e o OSIRIS.
    comps: list[ComparadorNaSintese] = []
    for c in SISTEMAS_X07:
        cx = comparador_x07(av.x7, c, lim)
        if cx is not None:
            comps.append(cx)
    comps.append(eu)
    fr["x07_na_sintese"] = av.x7.disponivel
    contados = [k for k in comps if k.item.rodou_thousand and not k.item.fora_da_contagem]
    cont_73: dict[str, int] = {}
    linhas_7_3 = []
    for k in contados:
        cont_73[k.r73] = cont_73.get(k.r73, 0) + 1
        if k.t73:
            linhas_7_3.append(k.t73)
    frases_711 = [k.t711 for k in comps if k.t711]
    if not any(k.repete for k in comps):
        frases_711.append(x07.FRASE_7_11_NENHUM)
        fr["7.11"].append(x07.FRASE_7_11_NENHUM)
    mud = [k.item.nome for k in comps if k.muda_712]
    adv = [k.adv_71 for k in comps if k.adv_71]
    sint = x07.frase_7_5([k.item for k in comps], adv, linhas_7_3, cont_73, mud, frases_711)
    for k in comps:
        if k.aviso_t and k.item.rodou_thousand:
            sint += " " + k.aviso_t
    if not av.x7.disponivel:
        sint += (f" As saídas do X07 não estavam disponíveis ({av.x7.motivo}); a síntese conta só o OSIRIS.")
    fr["7.5"] = sint
    fr["rotulos"]["7.5/comparadores"] = [k.item.nome for k in comps]
    return fr


def _figuras(ex: ExecucaoX08, av: Avaliacao) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    nomes = []
    if av.det:
        fig, eixos = plt.subplots(1, len(av.det), figsize=(4 * len(av.det), 4), squeeze=False)
        for j, (k, curvas) in enumerate(sorted(av.det.items())):
            ax = eixos[0][j]
            for rot, c in curvas.items():
                fmr = np.clip(c["fmr"], 1e-7, 1 - 1e-7)
                fnmr = np.clip(c["fnmr"], 1e-7, 1 - 1e-7)
                ax.plot(norm.ppf(fmr), norm.ppf(fnmr), label=NOMES_SISTEMA.get(rot, rot) if rot not in ("A", "B") else rot)
            ticks = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.5]
            ax.set_xticks(norm.ppf(ticks))
            ax.set_xticklabels([f"{100 * t:g}" for t in ticks], fontsize=7)
            ax.set_yticks(norm.ppf(ticks))
            ax.set_yticklabels([f"{100 * t:g}" for t in ticks], fontsize=7)
            ax.set_xlabel("FMR (%)")
            ax.set_ylabel("FNMR (%)")
            ax.set_title(comum.rotulo_fold(k), fontsize=9)
            ax.legend(fontsize=7)
        fig.suptitle(ex.legenda("X08: curvas DET no Thousand, política reject"), fontsize=9)
        ex.figura(fig, "det_thousand.png")
        plt.close(fig)
        nomes.append("det_thousand.png")
    linhas = [(f"{c} {b} {l}", av.dif[(c, b, l)].diff["eer"]) for (c, b, l) in sorted(av.dif)
              if l in ("reject", "comum_ac", "comum_bc", LEITURA_TODOS_3, LEITURA_TODOS_5)]
    if linhas:
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(linhas) + 1.5))
        for y, (rot, e) in enumerate(linhas):
            ax.errorbar(100 * e.estimate, y, xerr=[[100 * (e.estimate - e.ci_low)], [100 * (e.ci_high - e.estimate)]],
                        fmt="o", color="k", capsize=3)
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_yticks(range(len(linhas)))
        ax.set_yticklabels([r for r, _ in linhas], fontsize=7)
        ax.set_xlabel("diferença de EER (p.p.), OSIRIS menos referência")
        ax.set_title(ex.legenda("X08: diferenças de EER com IC de 95%"), fontsize=9)
        ex.figura(fig, "diferencas_eer.png")
        plt.close(fig)
        nomes.append("diferencas_eer.png")
    fb = [r for r in av.linhas_falhas_por_base() if r["motivo"] == "total"]
    if fb:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        rot = [f"{r['sistema']}\n{r['base']}" for r in fb]
        ax.bar(range(len(fb)), [100 * r["taxa"] for r in fb], color="0.5")
        ax.errorbar(range(len(fb)), [100 * r["taxa"] for r in fb],
                    yerr=[[100 * (r["taxa"] - r["ic_baixo"]) for r in fb], [100 * (r["ic_alto"] - r["taxa"]) for r in fb]],
                    fmt="none", color="k", capsize=3)
        ax.set_xticks(range(len(fb)))
        ax.set_xticklabels(rot, fontsize=6)
        ax.set_ylabel("imagens sem template (%)")
        ax.set_title(ex.legenda("X08: falha de extração por sistema e base"), fontsize=9)
        ex.figura(fig, "falhas.png")
        plt.close(fig)
        nomes.append("falhas.png")
    return nomes


def _tabela_dif(ex: ExecucaoX08, av: Avaliacao, base: str, legenda: str) -> str:
    cab = ["Comparação", "Leitura", "EER (p.p.)", "IC de 95%", "FNMR em FMR 0,1% (p.p.)", "IC de 95%"]
    linhas = []
    for (comp, b, leit), r in sorted(av.dif.items()):
        if b != base:
            continue
        e = r.diff.get("eer")
        f = r.diff.get(METRICA_FNMR_01)
        linhas.append([comp.replace("-", " − "), leit, fmt_pp(e.estimate) if e else "",
                       x07.fmt_ic_pp(e.ci_low, e.ci_high) if e else "", fmt_pp(f.estimate) if f else "",
                       x07.fmt_ic_pp(f.ci_low, f.ci_high) if f else ""])
    return ex.tabela_md(cab, linhas, legenda)


def _tabela_comum_todos(ex: ExecucaoX08, av: Avaliacao) -> str:
    """EER de cada sistema nas duas leituras de pares em comum de todos (seção 4.11)."""
    cab = ["Base", "Leitura", "Sistemas que definem os pares", "Sistema", "EER (%)"]
    linhas = []
    for base in BASES:
        for leitura, de in ((LEITURA_TODOS_3, "openiris+osiris"), (LEITURA_TODOS_5, "openiris+hdbif+arciris+osiris")):
            for sis in (SISTEMA_A, SISTEMA_B, "hdbif", "arciris", SISTEMA):
                v = av.valor(sis, base, leitura, de, METRICA_EER)
                if _finito(v):
                    linhas.append([NOMES_BASE[base], leitura, de, NOMES_SISTEMA.get(sis, sis), fmt_pct(v)])
    return ex.tabela_md(cab, linhas, "EER nos pares que todos os sistemas comparam: três sistemas (A, B e OSIRIS) e cinco "
                                     "(A, B, HDBIF, ArcIris e OSIRIS); no Thousand, média dos cinco folds; A, média dos "
                                     "cinco modelos fora do Thousand (F1 a F6)")


def montar_relatorio(ex: ExecucaoX08, av: Avaliacao, fr: Mapping[str, Any], figuras: Sequence[str],
                     conf: Sequence[Mapping[str, Any]], desvios: Sequence[Mapping[str, Any]]) -> str:
    p = ex.parametros
    partes = []
    partes.append("## Ressalvas (seção 4.4)\n\n" + "\n".join(f"- {k}: {v}" for k, v in FRASES_F.items()) +
                  "\n- OSIRIS: " + FRASE_7_10_PARAMETROS)
    partes.append("## Conferência externa nas listas de pares do CVRL (seções 4.10, 4.11 e 7.7)\n\n" + "\n\n".join(fr["7.7"]))

    def _pub(v: Any) -> str:
        return x07._fmt_pub(v) if _finito(v) else ""

    cab = ["Sistema", "Base", "EER omit (%)", "Publicado (%)", "Diferença (p.p.)", "Tolerância (p.p.)", "Veredito",
           "EER reject (%)", "Tabela VIII (%)", "FTE da lista (%)", "FTE publicada (%)", "Pares sem escore (%)"]
    t8 = p["conferencia_externa"]["tabela_viii"].get(SISTEMA, {})
    linhas = [[r["sistema"], r["base"], fmt_pct(r.get("eer_omit")) if _finito(r.get("eer_omit")) else "",
               _pub(r.get("eer_publicado")),
               x07._sinal(common.fmt_num(r.get("diferenca_pp"), 2)) if _finito(r.get("diferenca_pp")) else "",
               common.fmt_num(r.get("tolerancia_pp"), 2) if _finito(r.get("tolerancia_pp")) else "", r.get("veredito"),
               fmt_pct(r.get("eer_reject")) if _finito(r.get("eer_reject")) else "", _pub(t8.get(r["base"])),
               fmt_pct(r.get("fte_imagens")) if _finito(r.get("fte_imagens")) else "", _pub(r.get("fte_publicada")),
               fmt_pct(r.get("fracao_pares_sem_escore")) if _finito(r.get("fracao_pares_sem_escore")) else ""]
              for r in conf]
    partes.append(ex.tabela_md(cab, linhas, "Conferência externa do OSIRIS contra a Tabela VII (a Tabela VIII ao lado, sem "
                                            "veredito; F6)"))
    partes.append("## Falha de extração (seções 7.1 e 7.10)\n\n" + "\n\n".join(fr["7.1"].values()))
    fb = [r for r in av.linhas_falhas_por_base() if r["motivo"] == "total"]

    def _ic_taxa(r: Mapping[str, Any]) -> str:
        if _finito(r["taxa"]) and float(r["taxa"]) == 0.0:
            return f"zero erro observado ({common.fmt_int(r['n_imagens'])} imagens)"
        return f"[{fmt_pct(r['ic_baixo'])}; {fmt_pct(r['ic_alto'])}]"

    partes.append(ex.tabela_md(["Sistema", "Base", "Imagens", "Sem template", "Taxa (%)", "IC de 95% (%)"],
                               [[r["sistema"], r["base"], common.fmt_int(r["n_imagens"]), common.fmt_int(r["n_falhas"]),
                                 fmt_pct(r["taxa"]), _ic_taxa(r)] for r in fb],
                               "Imagens sem template por sistema e base; as taxas de B são as do E1 (F3, F6)"))
    cruz = av.cruzamento()
    partes.append(ex.tabela_md(["Base", "Sistema 1", "Sistema 2", "Imagens", "Só no 1", "Só no 2", "Nos dois", "Em nenhum"],
                               [[r["base"], r["sistema_1"], r["sistema_2"], common.fmt_int(r["n_imagens"]),
                                 common.fmt_int(r["so_1"]), common.fmt_int(r["so_2"]), common.fmt_int(r["ambos"]),
                                 common.fmt_int(r["nenhum"])] for r in cruz],
                               "Cruzamento das imagens sem template (seção 4.7); HDBIF e ArcIris pelos templates do X07"))
    partes.append("## Thousand: diferenças contra A e contra B (seções 7.2 a 7.4 e 7.10)\n\n" +
                  "\n\n".join([*fr["7.2"].values(), *fr["7.3"].values(), *fr["7.4"].values()]))
    partes.append(_tabela_dif(ex, av, "thousand", "Thousand, agregado dos cinco folds (os folds estão em diferencas.csv): "
                                                  "OSIRIS menos referência (F3, F6)"))
    if fr.get("avisos_veredito"):
        partes.append("\n\n".join(fr["avisos_veredito"]))
    partes.append("## OSIRIS (seção 7.10)\n\n" + "\n\n".join(fr["7.10"]))
    partes.append("## O padrão do E1 se repete? (seção 7.11)\n\n" + "\n\n".join(fr["7.11"]))
    partes.append("## Impostores só do mesmo lado do olho (seção 7.12)\n\n" + "\n\n".join(fr["7.12"]))
    if fr["7.6"]:
        partes.append("## Interval e Lamp (seção 7.6)\n\n" + "\n\n".join(fr["7.6"]))
        for base in ("interval", "lamp"):
            partes.append(_tabela_dif(ex, av, base, f"{NOMES_BASE[base]}: OSIRIS menos referência (F1, F2, F3, F6)"))
    partes.append("## Pares em comum de todos os sistemas (seção 4.11)\n\n" + _tabela_comum_todos(ex, av))
    partes.append("## Limiar fixado na validação (seção 7.9)\n\n" + "\n\n".join(fr["7.9"].values()))
    partes.append("## Síntese sobre o bloqueio 2 (seção 7.5)\n\n" + fr["7.5"])
    partes.append("## Regra de falha R-O (seção 4.11)\n\n- " + str(p["regras"]["r_o"]["descricao"]) +
                  "\n- Limitação: a FTE sai perto de zero por construção (o artigo dá 0,00%), e toda segmentação errada "
                  "vira escore ruim. No OSIRIS, reject e omit devem quase coincidir.\n- A regra é escolha deste plano e "
                  "não é validada aqui (seção 8).")
    partes.append("## O que o bloco não permite concluir (seção 8)\n\n"
                  "- Não cria teste de hipótese e não refaz a decisão do E1, que continua sendo A contra o open-iris "
                  "1.11.2 com reject.\n"
                  "- Não permite dizer que A é ou não é pior que pipelines segmentados em geral.\n"
                  "- Não isola o efeito da segmentação (bloco X03).\n"
                  "- Não valida a regra de falha do OSIRIS; a FTE dele não é comparável à do open-iris.\n"
                  "- Com um comparador que quase nunca rejeita imagem, a troca de sinal entre reject e pares em comum não "
                  "tem como aparecer.\n"
                  "- A conferência externa não é replicação do artigo; 'mesma ordem de grandeza' quer dizer só que o EER "
                  "ficou dentro de 25% do valor publicado.\n"
                  "- Nenhuma imagem foi aberta. Não se sabe por que o comparador rejeita ou erra numa imagem.\n"
                  "- Se as análises entram na dissertação, e com que rótulo, é decisão dos autores (D3).")
    partes.append("## Desvios declarados\n\n" + "\n".join(
        f"- DESVIO DA ESPECIFICAÇÃO ({d['trecho']}): {d['o_que_foi_feito']}." for d in desvios))
    if figuras:
        ressalvas = {"det_thousand.png": "F3, F6", "diferencas_eer.png": "F1 a F6", "falhas.png": "F1 a F6"}
        blocos_fig = []
        for f in figuras:
            legenda_fig = ex.legenda(f"{f}: ressalvas {ressalvas.get(f, 'F1 a F6')} (seção Ressalvas)")
            blocos_fig.append(f"![{f}]({f})\n\n{legenda_fig}")
        partes.append("## Figuras\n\n" + "\n\n".join(blocos_fig))
    return "\n\n".join(partes)


def coletar_controles(ex: ExecucaoX08) -> list[dict]:
    linhas = []
    for proc in sorted((ex.dir_bloco / "etapas").glob("*/PROCEDENCIA.json")):
        dados = json.loads(proc.read_text(encoding="utf-8"))
        for c in dados.get("controles", []):
            linhas.append({**c, "etapa": dados.get("etapa")})
    for c in ex.controles:
        linhas.append({**c, "etapa": "avaliar"})
    out = x07.linhas_de_controle(linhas)
    for r, c in zip(out, linhas):
        r["etapa"] = c.get("etapa")
    return out


def etapa_avaliar(ex: ExecucaoX08) -> dict:
    params = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, params, "avaliar")
    proc_c = ex.dir_bloco / "etapas" / "controles" / "PROCEDENCIA.json"
    if not proc_c.is_file():
        raise TravaRecusou("a etapa controles não rodou nesta árvore")
    pc = json.loads(proc_c.read_text(encoding="utf-8"))
    if not pc.get("concluida"):
        raise TravaRecusou("a etapa controles não terminou")
    if ex.oficial and pc.get("codigo_id") != ex.codigo_id:
        raise TravaRecusou(f"a etapa controles rodou de outra cópia ({pc.get('codigo_id')}), não desta ({ex.codigo_id})")
    ce_path = ex.dir_bloco / "conferencia_externa.json"
    if not ce_path.is_file():
        raise TravaRecusou("a conferência externa ainda não gravou o veredito")
    ce = json.loads(ce_path.read_text(encoding="utf-8"))
    tmpl = carregar_templates(ex)
    if not tmpl:
        raise TravaRecusou("nenhuma base extraída")
    for base, t in tmpl.items():
        mani = layout.load_manifest(ex.cfg, base)["image_id"].astype(str).to_numpy()
        ex.booleano("I13", f"osiris/{base}: templates.npz com uma linha por imagem do manifesto, na ordem",
                    np.array_equal(t.image_ids.astype(str), mani), "seção 5, I13")
    x7 = DadosX07(ex)
    reg = x07.Registrados(ex)
    av = Avaliacao(ex, tmpl, ce, x7)
    av.thousand(reg)
    av.fora_do_thousand(reg)
    fb = av.linhas_falhas_por_base()
    cruz = av.cruzamento()
    lap = av.linhas_a_priori()
    antes_path = ex.dir_bloco / "etapas" / "controles" / "arvores_antes.csv"
    antes = {r["caminho"]: r for r in comum.linhas_csv(antes_path)} if antes_path.is_file() else {}
    depois = {r["caminho"]: r for r in x07.fotografar_arvores(ex.cfg, params)}
    arvores = []
    for cam in sorted(set(antes) | set(depois)):
        a, d = antes.get(cam, {}), depois.get(cam, {})
        arvores.append({"caminho": cam, "bytes_antes": a.get("bytes"), "sha256_antes": a.get("sha256"),
                        "bytes_depois": d.get("bytes"), "sha256_depois": d.get("sha256"),
                        "igual": str(a.get("sha256")) == str(d.get("sha256")) and str(a.get("bytes")) == str(d.get("bytes"))})
    ex.booleano("I14", "árvores registradas iguais às da primeira etapa", bool(antes) and all(r["igual"] for r in arvores),
                "seção 5, I14")
    ex.conferir("I14", "nenhuma pasta x07_comparadores nem x08_osiris nas árvores complementares (depois)",
                x07.pastas_proibidas_em_complementar(ex.cfg, params), [], 0.0, "seção 5, I14")
    fr = montar_leitura(av)
    conf = comum.linhas_csv(ex.dir_bloco / "conferencia_externa.csv")
    proibidas = x07.conferir_palavras(montar_relatorio(ex, av, fr, [], conf, DESVIOS_DECLARADOS))
    ex.conferir("leitura", "palavras reservadas ou proibidas no relatório", proibidas, [], 0.0, "seção 7")
    # ---- só daqui em diante se grava (seção 5)
    av.gravar_replicas()
    figuras = _figuras(ex, av)
    corpo = montar_relatorio(ex, av, fr, figuras, conf, DESVIOS_DECLARADOS)
    colunas_met = ["sistema", "fold", "base", "conjunto", "leitura", "leitura_de", "metrica", "valor", "n_genuinos",
                   "n_impostores", "n_genuinos_usados", "n_impostores_usados", "n_individuos"]
    ex.csv("metricas.csv", av.linhas_met + av.linhas_metricas_agregadas(), colunas_met)
    ex.csv("diferencas.csv", av.linhas_dif, ["comparacao", "escopo", "base", "leitura", "metrica", "estimativa", "ic_baixo",
                                            "ic_alto", "erro_padrao", "n_boot", "n_validas", "semente_bootstrap", "modo",
                                            "n_individuos", "rotulo_ic", "limite_contra_1pp"])
    ex.csv("falhas_por_base.csv", fb, ["sistema", "base", "motivo", "n_imagens", "n_falhas", "taxa", "ic_baixo", "ic_alto"])
    ex.csv("falhas_por_conjunto.csv", av.linhas_conj, ["sistema", "fold", "base", "conjunto", "n_imagens",
                                                       "n_imagens_sem_template", "taxa", "n_genuinos_sem_comparacao",
                                                       "n_impostores_sem_comparacao", "taxa_genuinos", "taxa_impostores",
                                                       "n_pares_sem_escore_por_mascara"])
    ex.csv("cruzamento_falhas.csv", cruz, ["base", "sistema_1", "sistema_2", "n_imagens", "so_1", "so_2", "ambos", "nenhum"])
    ex.csv("limiares_validacao.csv", av.lim_val, ["sistema", "fold", "fold_relatorio", "politica", "chave", "limiar",
                                                  "fmr_validacao", "fnmr_validacao", "falsos_aceites_validacao",
                                                  "genuinos_com_escore", "genuinos_sem_escore", "impostores_com_escore",
                                                  "impostores_sem_escore", "rotulo"])
    ex.csv("limiar_a_priori.csv", lap, ["sistema", "politica", "chave", "escopo", "limiar", "fmr_validacao",
                                        "fnmr_validacao", "fmr_teste", "fmr_ic_inferior", "fmr_ic_superior", "fnmr_teste",
                                        "fnmr_ic_inferior", "fnmr_ic_superior", "falsos_aceites"])
    ex.csv("arvores_registradas.csv", arvores, ["caminho", "bytes_antes", "sha256_antes", "bytes_depois", "sha256_depois",
                                                "igual"])
    ex.json("regras_de_falha.json", {"r_o": params["regras"]["r_o"],
                                     "limitacoes": ["A FTE sai perto de zero por construção (o artigo dá 0,00%).",
                                                    "Toda segmentação errada vira escore ruim.",
                                                    "A regra é escolha deste plano (seção 11, ponto 4)."]})
    k8 = {}
    for b in tmpl:
        q = pasta_de_trabalho(ex, b) / "k8.json"
        if q.is_file():
            k8[b] = json.loads(q.read_text(encoding="utf-8"))
    piloto = ex.dir_bloco / "etapas" / "piloto" / "piloto.json"
    corte = json.loads(piloto.read_text(encoding="utf-8")).get("corte") if piloto.is_file() else None
    ex.json("desvios.json", {"declarados_no_codigo": DESVIOS_DECLARADOS, "k8": k8, "corte": corte,
                             "contingencias_usadas": [f"K8 {k}" for k, v in k8.items() if v.get("eventos")],
                             "x07": {"disponivel": x7.disponivel, "motivo": x7.motivo}})
    cons = ex.dir_bloco / "etapas" / "construir" / "construir.json"
    cons_d = json.loads(cons.read_text(encoding="utf-8")) if cons.is_file() else {}
    ex.json("ambiente.json", {"commit": params["osiris"]["commit"], "repositorio": params["osiris"]["repositorio"],
                              "arquivos": params["osiris"]["arquivos"], "imagem": cons_d.get("imagem"),
                              "imagem_id": cons_d.get("id"), "opencv_versao": cons_d.get("opencv_versao"),
                              "executavel_sha256": cons_d.get("executavel_sha256"),
                              "dockerfile": cons_d.get("dockerfile"), "docker_versao": cons_d.get("docker_versao"),
                              "n_pacotes": cons_d.get("n_pacotes"), "threads": params["casamento"]["threads"],
                              "contingencias": [f"K8 {k}" for k, v in k8.items() if v.get("eventos")]})
    resumo = {"rotulos": fr["rotulos"], "bases": sorted(tmpl), "cinco_sistemas": av.cinco,
              "veredito": {k: v.get("veredito") for k, v in ce.get("veredito", {}).items() if "veredito" in v}}
    ex.json("resumo.json", resumo)
    ex.relatorio("X08: OSIRIS v4.1 nos mesmos pares do E1", corpo)
    ex.csv("controles.csv", coletar_controles(ex))
    ex.finalizar(resumo)
    return {"resumo": resumo, "frases": fr}


# ============================================================================
# Linha de comando
# ============================================================================

def executar(cfg, etapa: str, *, base: str | None = None, rascunho: Path | None = None,
             parametros: Mapping[str, Any] | None = None, docker: DockerX08 | None = None) -> Any:
    sufixo = base if etapa == "extrair" else None
    ex = ExecucaoX08(cfg, etapa, parametros=parametros, rascunho=rascunho, sufixo=sufixo, docker=docker)
    funcoes = {"construir": etapa_construir, "controles": etapa_controles, "piloto": etapa_piloto,
               "determinismo": etapa_determinismo, "conferir_casador": etapa_conferir_casador,
               "conferencia_externa": etapa_conferencia_externa, "pontuar": etapa_pontuar, "avaliar": etapa_avaliar}
    try:
        if etapa == "extrair":
            if not base:
                raise ErroX08("a etapa extrair exige --base")
            return etapa_extrair(ex, base)
        return funcoes[etapa](ex)
    except ControleFalhou:
        raise
    except Exception as exc:
        if not ex._finalizada:
            with x07._suprimir():
                ex.falhar(f"{type(exc).__name__}: {exc}")
        raise


def main(argv: Sequence[str] | None = None) -> int:
    from irisauth.config import cli_errors

    return cli_errors(_main)(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    from irisauth.config import setup_logging

    parser = argparse.ArgumentParser(prog=f"python -m irisauth.experiments.a1.{BLOCO}",
                                     description=f"X08: OSIRIS v4.1 nos mesmos pares do E1 [{ROTULO}]")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--etapa", required=True, choices=ETAPAS)
    parser.add_argument("--base", choices=BASES)
    parser.add_argument("--rascunho", type=Path, default=None,
                        help="pasta de rascunho (fora de results/ e de artifacts/); no perfil completo, só na etapa controles")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    executar(cfg, args.etapa, base=args.base, rascunho=args.rascunho)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
