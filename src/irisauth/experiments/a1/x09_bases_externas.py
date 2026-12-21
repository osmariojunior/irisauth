"""X09 — teste entre bases em UTIRIS (parte NIR) e CUST-Iris, sem novo treino [EXTENSÃO, post hoc].

Especificação fixada por SHA-256: ``docs/registros/extensao_a1_20261120/X09_bases_externas.md`` (seção 7 do plano
``docs/registros/extensao_a1_20261120/PLANO.md``). Parâmetros em ``configs/a1_x09_bases_externas.yaml``. É um plano de
análise fixado em cópia local com hash antes dos escores novos, sem registro externo. Tudo o que o bloco produz é
descritivo e post hoc: nenhuma regra das seções 1 a 18 de ``docs/protocolo.md`` muda e nenhuma decisão registrada é
refeita.

Cinco etapas, cada uma num lançamento e nesta ordem (seção 4.18):

``preparo``
    Confere o download, inventaria cada arquivo compactado sem extrair, aplica as regras da seção 4.5, classifica as
    divergências (seção 4.6), extrai só as imagens rotuladas, monta manifesto, pares e cache. Não carrega modelo, não
    chama o open-iris e não calcula escore. Grava ``preparo/PREPARO_OK_<chave>.json`` só para a base sem divergência
    (ou com divergência de contagem aceita por adendo, opção ``--aceitar-contagens``). Com as regras corrigidas do
    ADENDO 2 da seção 8 do plano (que só valem com o de acordo do autor e ``regra.adendo``), a imagem da UTIRIS com
    pessoa ou olho diferente entre pasta e nome e o BMP que não tem 1000×776 saem da base e são contados à parte, por
    pessoa, e a CUST-Iris usa só a pasta ``CUST-Iris-V1``; o aceite de contagem exige a frase própria
    ``aceite de contagem de <chave>`` e uma parada anterior por contagem com as mesmas divergências. Com o ADENDO 5
    (21/11/2026, de acordo do autor), a regra da UTIRIS aceita BMP de 1000×776 e de 960×752 (só outra dimensão sai) e
    o preparo grava as contagens por dimensão.
``controles``
    Controles de regressão R0 a R10 (seção 5), no CASIA. Nenhum número novo.
``extrair_b``
    open-iris 1.11.2 (script congelado ``openiris_extract.py`` em ``.venv-openiris``), com caminhos absolutos e
    ``HF_HUB_OFFLINE=1`` (seção 4.9); regra de falha das origens ``leitura`` e ``infra`` (seção 4.15).
``extrair_a``
    Embeddings dos cinco modelos dos folds, em CPU (seção 4.8).
``avaliar``
    Escores, leituras, limiares a priori, bootstrap por pessoa, tabelas, frases da seção 7, figuras e relatório. ADENDO 5:
    na UTIRIS, a sensibilidade descritiva com as quatro leituras principais só nas imagens de 1000×776
    (``sensibilidade_dimensao.csv``), citada no relatório como descrição, sem trocar a leitura principal.

Travas: perfil completo; autorização do autor (data e adendo na seção 8 do plano); linha do X09 na seção 7 do plano
com o SHA-256 da especificação; saída oficial só de cópia congelada íntegra; ``--rascunho`` só na etapa ``controles``
(em qualquer perfil); marcador da etapa anterior em cada etapa.

Onde se grava: só em ``results/a1/x09_bases_externas/``, ``artifacts/a1/x09_bases_externas/`` e
``data/externo/<pasta>/extraido`` (e ``quadro_4x3`` na sensibilidade S1); toda escrita passa pela guarda de
:class:`ExecucaoX09`, que recusa qualquer outro caminho.

Uso oficial (uma etapa por lançamento, a partir da cópia congelada)::

    IRISAUTH_DEVICE=cpu caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh execucoes/<cópia> \\
        -m irisauth.experiments.a1.x09_bases_externas --config configs/full.yaml --etapa <etapa>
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
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import yaml

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.data import pairs as data_pairs
from irisauth.experiments import common
from irisauth.experiments.a1 import x09_dados as xd
from irisauth.experiments.complementar import comum
from irisauth.experiments.complementar.e1_alcance import (
    Estrutura,
    contagens_no_limiar,
    resumo_de_suporte,
    taxas_por_replica,
)
from irisauth.metrics import biometric
from irisauth.metrics.bootstrap import (
    aggregate_repetitions,
    bootstrap_metrics,
    draw_multiplicities,
    fnmr_at_fmr_name,
    paired_bootstrap,
    percentile_ci,
)

log = logging.getLogger("irisauth.experiments.a1.x09_bases_externas")

BLOCO = "x09_bases_externas"
DESCRICAO = "X09 — teste entre bases em UTIRIS (parte NIR) e CUST-Iris, sem novo treino"
ROTULO = "EXTENSÃO, post hoc"
PLANO = "docs/registros/extensao_a1_20261120/PLANO.md"
ESPECIFICACAO = "docs/registros/extensao_a1_20261120/X09_bases_externas.md"
ARQUIVO_PARAMETROS = "a1_x09_bases_externas.yaml"
ETAPAS: tuple[str, ...] = ("preparo", "controles", "extrair_b", "extrair_a", "avaliar")
DATA_MINIMA = _dt.date(2026, 11, 20)
QUALIFICADOR = ("É um plano de análise fixado em cópia local com hash antes dos escores novos, sem registro externo. "
                "Tudo aqui é descritivo e post hoc.")
LEITURAS = ("reject", "omit_b", "pares_em_comum")
#: Seção 4.12: o limiar de cada política de B é aplicado com a mesma política. O controle R10 falha se isso mudar.
POLITICA_DO_LIMIAR_B: dict[str, str] = {"reject": "reject", "omit": "omit"}
#: Seção 7: palavras reservadas à decisão registrada do E1 e palavras que o texto não usa.
PALAVRAS_PROIBIDAS = ("não inferior", "não inferioridade", "H0", "rejeitada", "demonstrada", "confirmatório",
                      "generaliza", "robusto", "competitivo", "valida", "confirma", "estado da arte")
CAMPOS_QUALIDADE = ("sharpness", "occlusion90", "occlusion30", "offgaze", "pupil_iris_ratio", "mask_fraction")
NOTA_UTIRIS = ("A UTIRIS tem 79 pessoas: com poucas unidades, o intervalo percentil é aproximado e tende a ser "
               "estreito demais.")


class ErroX09(comum.ErroComplementar):
    """Erro de uso ou de integridade do bloco X09."""


class TravaDoPlano(ErroX09):
    """Autorização, linha do plano ou SHA-256 da especificação que não conferem (seção 4.18)."""


class ModoRecusado(ErroX09):
    """Combinação de perfil, etapa e rascunho que a seção 4.18 não aceita."""


class EtapaAnteriorAusente(ErroX09):
    """Falta o marcador da etapa anterior, ou ele não vale."""


class EscritaRecusada(ErroX09):
    """Tentativa de escrever fora das três árvores da seção 6."""


class ControleFalhou(comum.ControleDeRegressaoFalhou):
    """Um controle de regressão ou de integridade não passou; nenhum número novo é gravado."""


# ============================================================================
# Utilidades de número e de texto
# ============================================================================

def _f(x: Any) -> float:
    if x is None or (isinstance(x, str) and not x.strip()):
        return float("nan")
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _finito(x: Any) -> bool:
    return math.isfinite(_f(x))


def pct(x: Any, casas: int = 2) -> str:
    """Taxa em % com duas casas e vírgula decimal (seção 6), com o símbolo."""
    t = common.fmt_pct(x, casas)
    return t if t == common.MISSING else t + "%"


def pp(x_frac: Any, casas: int = 2) -> str:
    """Diferença (em fração) escrita em pontos percentuais, com sinal e duas casas."""
    if not _finito(x_frac):
        return common.MISSING
    v = 100.0 * float(x_frac)
    t = common.fmt_num(v, casas)
    return ("+" + t) if v > 0 and not t.startswith("-") and t.strip("0,") else t


def num(x: Any, casas: int = 2) -> str:
    return common.fmt_num(x, casas)


def inteiro(n: Any) -> str:
    return common.fmt_int(n)


def ic_pct(lo: Any, hi: Any) -> str:
    return f"[{common.fmt_pct(lo)}; {common.fmt_pct(hi)}]"


def ic_pp(lo: Any, hi: Any) -> str:
    return f"[{pp(lo)}; {pp(hi)}]"


#: Seção 4.14: com todas as réplicas válidas iguais o intervalo é degenerado e não é escrito.
TEXTO_DEGENERADO = "(intervalo degenerado: todas as réplicas válidas iguais)"


def ic_tabela(lo: Any, hi: Any, fmt: Callable[[Any, Any], str] = ic_pct) -> str:
    """Intervalo numa tabela do relatório; extremos iguais são escritos como intervalo degenerado."""
    if _finito(lo) and _finito(hi) and float(lo) == float(hi):
        return "degenerado"
    return fmt(lo, hi)


def enumerar(itens: Sequence[str]) -> str:
    itens = [str(i) for i in itens]
    if len(itens) <= 1:
        return "".join(itens)
    return ", ".join(itens[:-1]) + " e " + itens[-1]


def contem_palavra_proibida(texto: str) -> list[str]:
    """Palavras proibidas da seção 7 presentes no texto (comparação por palavra inteira, sem caixa)."""
    achadas = []
    for p in PALAVRAS_PROIBIDAS:
        if re.search(rf"(?<!\w){re.escape(p)}(?!\w)", texto, flags=re.IGNORECASE):
            achadas.append(p)
    return achadas


def degenerado(amostras: Any) -> bool:
    """Seção 4.14: todas as réplicas válidas iguais (intervalo degenerado)."""
    x = np.asarray(amostras, dtype=np.float64)
    x = x[np.isfinite(x)]
    return x.size > 0 and bool(np.all(x == x[0]))


def data_valida(texto: Any) -> _dt.date | None:
    try:
        d = _dt.date.fromisoformat(str(texto).strip())
    except (TypeError, ValueError):
        return None
    return d if d >= DATA_MINIMA else None


# ============================================================================
# Parâmetros, bases e sementes
# ============================================================================

def arquivo_de_parametros(cfg) -> Path:
    """``a1_x09_bases_externas.yaml`` ao lado do arquivo de configuração usado (o da cópia congelada)."""
    return Path(cfg.config_path).parent / ARQUIVO_PARAMETROS


def carregar_parametros(cfg) -> dict:
    path = arquivo_de_parametros(cfg)
    if not path.is_file():
        raise ErroX09(f"arquivo de parâmetros do bloco não encontrado: {path}")
    dados = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(dados, Mapping) or "bases" not in dados:
        raise ErroX09(f"{path}: arquivo de parâmetros sem a seção bases")
    return dict(dados)


@dataclass(frozen=True)
class Base:
    """Uma base externa (ou a derivada da sensibilidade S1)."""

    chave: str
    nome: str
    pasta: str                     # relativa à raiz do projeto (data/externo/<pasta>)
    arquivo: str | None
    parametros: Mapping[str, Any]
    regra: xd.Regra | None
    semente_indice: int
    derivada_de: str | None = None

    @property
    def esperado(self) -> Mapping[str, Any]:
        return dict(self.parametros.get("esperado") or {})


CHAVE_S1 = "cust_iris_4x3"


def bases_de(p: Mapping[str, Any], incluir_s1: bool | None = None) -> list[Base]:
    """As duas bases do YAML, na ordem do arquivo, e a derivada S1 se a sensibilidade estiver ligada."""
    out = []
    for chave, d in dict(p["bases"]).items():
        out.append(Base(chave=str(chave), nome=str(d["nome"]), pasta=str(d["pasta"]), arquivo=str(d["arquivo"]),
                        parametros=dict(d), regra=xd.Regra.de_parametros(d["regra"]),
                        semente_indice=int(d["semente_indice"])))
    s1 = bool(p.get("sensibilidade_quadro_4x3")) if incluir_s1 is None else incluir_s1
    if s1:
        cust = next((b for b in out if b.chave == "cust_iris"), None)
        if cust is None:
            raise ErroX09("a sensibilidade S1 exige a base cust_iris")
        out.append(Base(chave=CHAVE_S1, nome="CUST-Iris em quadro 4:3 (sensibilidade S1)", pasta=cust.pasta,
                        arquivo=None, parametros=cust.parametros, regra=None, semente_indice=cust.semente_indice,
                        derivada_de="cust_iris"))
    return out


def semente_do_indice(p: Mapping[str, Any], i: int) -> int:
    """Seção 4.14: ``int(SeedSequence([20261215, 9, i]).generate_state(1, dtype=uint32)[0])``."""
    return int(comum.semente(int(p["numero_do_bloco"]), int(i)).generate_state(1, dtype=np.uint32)[0])


def sementes(p: Mapping[str, Any]) -> list[int]:
    return [semente_do_indice(p, i) for i in range(4)]


# ============================================================================
# Travas do plano e da autorização (seção 4.18)
# ============================================================================

def secao_do_plano(texto: str, numero: int) -> str:
    linhas = texto.splitlines()
    inicio = next((i for i, l in enumerate(linhas) if re.match(rf"^##\s+{int(numero)}\.", l)), None)
    if inicio is None:
        return ""
    fim = next((i for i in range(inicio + 1, len(linhas)) if linhas[i].startswith("## ")), len(linhas))
    return "\n".join(linhas[inicio + 1:fim])


def adendos_do_plano(texto: str) -> list[str]:
    """Blocos ``### ...`` da seção 8 do plano (um por adendo)."""
    sec = secao_do_plano(texto, 8)
    blocos, atual = [], None
    for linha in sec.splitlines():
        if linha.startswith("### "):
            if atual is not None:
                blocos.append("\n".join(atual))
            atual = [linha]
        elif atual is not None:
            atual.append(linha)
    if atual is not None:
        blocos.append("\n".join(atual))
    return blocos


def _formas_da_data(d: _dt.date) -> tuple[str, str]:
    return d.isoformat(), d.strftime("%d/%m/%Y")


def adendo_com(texto_plano: str, data: _dt.date, *termos: str, sem_caixa: Sequence[str] = ()) -> str | None:
    """Primeiro adendo da seção 8 que traz a data (AAAA-MM-DD ou DD/MM/AAAA) e todos os termos, ou ``None``.

    ``termos`` são procurados como estão; ``sem_caixa``, sem diferenciar maiúsculas (frases que podem abrir uma oração).
    """
    formas = _formas_da_data(data)
    for bloco in adendos_do_plano(texto_plano):
        baixo = bloco.lower()
        if any(f in bloco for f in formas) and all(t in bloco for t in termos) and \
                all(str(t).lower() in baixo for t in sem_caixa):
            return bloco
    return None


def conferir_travas(cfg, p: Mapping[str, Any]) -> dict:
    """Trava do plano e da autorização. No perfil completo, qualquer falha lança :class:`TravaDoPlano`.

    O plano e a especificação são lidos da raiz do repositório (a cópia congelada não leva ``docs/registros``).
    """
    raiz = Path(cfg.project_root)
    plano, espec = raiz / str(p["plano"]), raiz / str(p["especificacao"])
    info: dict[str, Any] = {"plano": str(p["plano"]), "especificacao": str(p["especificacao"]), "ok": False}

    def falha(motivo: str) -> None:
        info["motivo"] = motivo
        raise TravaDoPlano(f"o bloco {BLOCO} não roda: {motivo}")

    if not espec.is_file():
        falha(f"especificação não encontrada em {espec}")
    info["especificacao_sha256"] = comum.sha256_arquivo(espec)
    if str(p.get("especificacao_sha256") or "").strip() != info["especificacao_sha256"]:
        falha(f"o campo especificacao_sha256 de {ARQUIVO_PARAMETROS} não é o SHA-256 da especificação "
              f"({info['especificacao_sha256']})")
    if not plano.is_file():
        falha(f"plano não encontrado em {plano}")
    texto = plano.read_text(encoding="utf-8")
    info["plano_sha256"] = comum.sha256_arquivo(plano)
    linha = next((l for l in secao_do_plano(texto, 7).splitlines()
                  if l.strip().startswith("|") and Path(str(p["especificacao"])).name in l), None)
    if linha is None:
        falha(f"a seção 7 de {p['plano']} não tem a linha do X09")
    if info["especificacao_sha256"] not in re.findall(r"\b[0-9a-f]{64}\b", linha):
        falha(f"o SHA-256 da linha do X09 na seção 7 de {p['plano']} não é o da especificação")
    data = data_valida(p.get("autorizacao_do_autor"))
    if data is None:
        falha("autorizacao_do_autor vazio ou não é uma data AAAA-MM-DD igual ou posterior a 2026-11-20")
    if adendo_com(texto, data, BLOCO) is None:
        falha(f"a seção 8 de {p['plano']} não tem adendo de {data.isoformat()} com o nome {BLOCO}")
    info.update(ok=True, autorizacao_do_autor=data.isoformat())
    return info


def conferir_adendo_da_base(cfg, p: Mapping[str, Any], texto_data: Any, base: Base, uso: str,
                            termo_sem_caixa: str | None = None) -> str:
    """Adendo de aceite de contagem ou de regra nova: data válida e adendo da seção 8 com o nome do bloco e a chave da
    base (e ``termo_sem_caixa``, se dado). Devolve a data (AAAA-MM-DD) ou lança :class:`TravaDoPlano`."""
    data = data_valida(texto_data)
    if data is None:
        raise TravaDoPlano(f"{uso}: a data {texto_data!r} não é AAAA-MM-DD igual ou posterior a 2026-11-20")
    plano = Path(cfg.project_root) / str(p["plano"])
    extra = (termo_sem_caixa,) if termo_sem_caixa else ()
    if not plano.is_file() or adendo_com(plano.read_text(encoding="utf-8"), data, BLOCO, base.chave,
                                         sem_caixa=extra) is None:
        com = f"{BLOCO}, {base.chave} e a frase {termo_sem_caixa!r}" if termo_sem_caixa else f"{BLOCO} e {base.chave}"
        raise TravaDoPlano(f"{uso}: a seção 8 do plano não tem adendo de {data.isoformat()} com {com}")
    return data.isoformat()


#: ADENDO 2 (seção 8 do plano, "Nome interno dos módulos" e "Vigência" das regras corrigidas do X09): o adendo de
#: regra nova (com a data do de acordo, o nome do bloco e a chave da base) não pode servir de aceite de contagens que o
#: preparo ainda não achou. O aceite exige, além da data, do nome do bloco e da chave, esta frase própria (sem
#: diferenciar maiúsculas), que o adendo 2 não traz. O adendo 2 contém as palavras "aceite de contagem", mas nunca
#: seguidas de "de <chave>".
FRASE_ACEITE_DE_CONTAGEM = "aceite de contagem de {chave}"


def _divergencias_canonicas(lista: Sequence[Any]) -> str:
    """Divergências como JSON canônico (o mesmo tratamento de ``common.write_json``), para comparar duas execuções."""
    return json.dumps(common.to_jsonable(list(lista)), sort_keys=True, ensure_ascii=False, allow_nan=False)


def conferir_aceite_de_contagem(ex: "ExecucaoX09", p: Mapping[str, Any], texto_data: Any, base: Base,
                                div_contagem: Sequence[xd.Divergencia]) -> str:
    """Trava de ``--aceitar-contagens`` (seção 4.6, com o ADENDO 2). Devolve a data do adendo ou lança
    :class:`TravaDoPlano`. Exige:

    1. um adendo da seção 8 com a data, o nome do bloco, a chave da base e a frase ``aceite de contagem de <chave>``;
    2. que um preparo anterior desta base tenha parado por contagem (``preparo/divergencias_<chave>.json`` com estado
       ``parada_contagem``) com exatamente as divergências de contagem que este lançamento achou. É o que garante que o
       adendo foi escrito depois de o preparo achar as contagens, e não antes (seção 4.6: "escreve um adendo ... com as
       contagens reais ... e relança o preparo"); a regra da especificação não muda.
    """
    uso = "--aceitar-contagens"
    data = conferir_adendo_da_base(ex.cfg, p, texto_data, base, uso,
                                   termo_sem_caixa=FRASE_ACEITE_DE_CONTAGEM.format(chave=base.chave))
    cam = ex.dir_resultados / f"preparo/divergencias_{base.chave}.json"
    if not cam.is_file():
        raise TravaDoPlano(f"{uso}: nenhum preparo anterior de {base.chave} parou por contagem "
                           f"({cam.name} ausente); o aceite vem depois da parada (seção 4.6)")
    anterior = json.loads(ex.entrada(cam).read_text(encoding="utf-8"))
    if anterior.get("estado") != "parada_contagem":
        raise TravaDoPlano(f"{uso}: o último preparo registrado de {base.chave} não parou por contagem "
                           f"(estado {anterior.get('estado')!r})")
    if _divergencias_canonicas(anterior.get("divergencias") or []) != \
            _divergencias_canonicas([x.como_dict() for x in div_contagem]):
        raise TravaDoPlano(f"{uso}: as divergências de contagem deste lançamento de {base.chave} não são as da parada "
                           "registrada; o adendo de contagem tem de ser refeito com os números novos")
    return data


# ============================================================================
# Execução: árvores, guarda de escrita, procedência, tentativas e marcadores
# ============================================================================

def _codigo_congelado() -> tuple[str, str] | None:
    return comum._codigo_congelado()


class ExecucaoX09:
    """Uma etapa do bloco: as três árvores da seção 6, a guarda de escrita, entradas, controles e procedência."""

    def __init__(self, cfg, etapa: str, parametros: Mapping[str, Any] | None = None,
                 rascunho: Path | None = None) -> None:
        if etapa not in ETAPAS:
            raise ErroX09(f"etapa desconhecida: {etapa!r} (use uma de {ETAPAS})")
        self.cfg = cfg
        self.etapa = str(etapa)
        self.p = dict(parametros) if parametros is not None else carregar_parametros(cfg)
        self.perfil = common.profile_info(cfg)
        self.inicio = common.now_iso()
        self._t0 = time.time()
        self._entradas: dict[str, str] = {}
        self._cache_sha: dict[tuple[str, int, int], str] = {}
        self.controles: list[dict] = []
        self.saidas: dict[str, str] = {}
        self.raiz = Path(cfg.project_root).resolve()
        completo = bool(self.perfil["is_result"])
        congelado = _codigo_congelado()
        self.trava: dict[str, Any] = {}
        if completo:
            self.trava = conferir_travas(cfg, self.p)
        if rascunho is not None:
            base = Path(rascunho).expanduser().resolve()
            for arvore in (self.raiz / "results", self.raiz / "artifacts", self.raiz / "data",
                           Path(cfg.paths.results), Path(cfg.paths.artifacts)):
                if xd_dentro(base, arvore):
                    raise ErroX09(f"a pasta de rascunho ({base}) não pode ficar dentro de {arvore}")
            # Em qualquer perfil, --rascunho só vale na etapa controles. As outras etapas leem os arquivos baixados de
            # data/externo/ (a origem é sempre a do repositório): num rascunho, elas extrairiam imagens reais para fora
            # das três árvores da seção 6 e produziriam número novo de dados reais antes da execução oficial.
            if self.etapa != "controles":
                raise ModoRecusado("--rascunho só é aceito na etapa controles: as outras etapas leem os dados reais de "
                                   "data/externo/, e nenhum número novo dessas bases existe antes da execução oficial")
            self.oficial = False
            self.dir_resultados = base / BLOCO / "results"
            self.dir_artefatos = base / BLOCO / "artifacts"
            self.dir_externo = base / BLOCO / "externo"
        else:
            if not completo:
                raise ModoRecusado("fora do perfil completo, toda execução deste bloco exige --rascunho <pasta>")
            if congelado is None:
                raise comum.ExecucaoNaoCongelada(
                    "a saída oficial do bloco X09 só é gravada a partir de uma cópia congelada: use "
                    f"scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.a1.{BLOCO} --config "
                    f"configs/full.yaml --etapa {self.etapa}")
            self.oficial = True
            self.dir_resultados = self.raiz / "results" / "a1" / BLOCO
            self.dir_artefatos = self.raiz / "artifacts" / "a1" / BLOCO
            self.dir_externo = self.raiz / "data" / "externo"
        self.codigo_id, self.codigo_dir = congelado if congelado else (None, None)
        self._perfil_marcado = False
        #: Seção 9: troca para 1 processo na extração de B se a memória passar do teto (fica na procedência).
        self.workers_b: int = int(self.p["extracao_b"]["workers"])

    # -- rótulo ----------------------------------------------------------------

    @property
    def rotulo(self) -> str:
        partes = [ROTULO]
        if not self.oficial:
            partes.append(comum.ROTULO_RASCUNHO)
        if self.perfil["figure_tag"]:
            partes.append(self.perfil["figure_tag"].strip("[]"))
        return "; ".join(partes)

    def legenda(self, texto: str) -> str:
        return f"{texto.rstrip()} [{self.rotulo}]"

    # -- guarda de escrita ------------------------------------------------------

    def _permitido(self, caminho: Path) -> bool:
        c = Path(caminho).resolve()
        if xd_dentro(c, self.dir_resultados) or xd_dentro(c, self.dir_artefatos):
            return True
        if xd_dentro(c, self.dir_externo):
            rel = c.relative_to(self.dir_externo.resolve()).parts
            pastas = {Path(str(d["pasta"])).name for d in dict(self.p["bases"]).values()}
            # Só data/externo/<base>/(extraido | .extraido_* | quadro_4x3 | .quadro_4x3_*)/...
            return (len(rel) >= 2 and rel[0] in pastas and
                    (rel[1] in ("extraido", "quadro_4x3") or rel[1].startswith((".extraido_", ".quadro_4x3_"))))
        return False

    def guardar(self, caminho: Path) -> Path:
        """Recusa (:class:`EscritaRecusada`) todo caminho fora das três árvores da seção 6; cria a pasta-mãe."""
        c = Path(caminho)
        if not c.is_absolute():
            raise EscritaRecusada(f"caminho de escrita relativo recusado: {c}")
        if not self._permitido(c):
            raise EscritaRecusada(f"escrita fora das árvores do bloco recusada: {c}")
        self._marcar_perfil()
        c.parent.mkdir(parents=True, exist_ok=True)
        return c.resolve()

    def _marcar_perfil(self) -> None:
        if self.oficial and not self._perfil_marcado:
            common.ensure_profile_marker(self.dir_resultados, self.cfg)
            self._perfil_marcado = True

    def pasta_temporaria(self, pasta: Path, prefixo: str) -> Path:
        """Pasta nova ``<pasta>/<prefixo>XXXX`` (só em ``data/externo/<base>``), criada por esta execução."""
        if not self._permitido(Path(pasta) / f"{prefixo}x" / "x"):
            raise EscritaRecusada(f"pasta temporária fora das árvores do bloco: {pasta}")
        self._marcar_perfil()
        Path(pasta).mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=prefixo, dir=str(pasta)))
        self.guardar(tmp / "x")
        return tmp

    def resultado(self, rel: str) -> Path:
        return self.guardar(self.dir_resultados / rel)

    def artefato(self, rel: str) -> Path:
        return self.guardar(self.dir_artefatos / rel)

    def pasta_externa(self, base: Base) -> Path:
        """``data/externo/<pasta>`` onde esta execução grava (oficial) ou o equivalente no rascunho."""
        return self.dir_externo / Path(base.pasta).name

    def extraido(self, base: Base) -> Path:
        return self.pasta_externa(base) / "extraido"

    def origem(self, base: Base) -> Path:
        """Pasta de leitura do download (sempre a do repositório)."""
        return self.raiz / base.pasta

    # -- gravação ----------------------------------------------------------------

    def _anotar(self, p: Path) -> None:
        self.saidas[self._rel(p)] = self.sha(p)

    def _rel(self, p: Path) -> str:
        p = Path(p).resolve()
        for nome, arv in (("results", self.dir_resultados), ("artifacts", self.dir_artefatos),
                          ("externo", self.dir_externo)):
            if xd_dentro(p, arv):
                return f"{nome}/{p.relative_to(arv.resolve())}"
        try:
            return str(p.relative_to(self.raiz))
        except ValueError:
            return str(p)

    def csv(self, rel: str, linhas: Sequence[Mapping[str, Any]], colunas: Sequence[str] | None = None) -> Path:
        p = self.resultado(rel)
        common.write_csv(p, linhas, colunas)
        self._anotar(p)
        return p

    def json(self, rel: str, payload: Any, artefato: bool = False) -> Path:
        p = self.artefato(rel) if artefato else self.resultado(rel)
        corpo = {"rotulo": self.rotulo, "bloco": BLOCO, "etapa": self.etapa, "especificacao": ESPECIFICACAO}
        if isinstance(payload, Mapping):
            corpo.update(payload)
        else:
            corpo["dados"] = payload
        common.write_json(p, corpo)
        self._anotar(p)
        return p

    def texto(self, rel: str, conteudo: str) -> Path:
        p = self.resultado(rel)
        common.atomic_write_text(p, conteudo)
        self._anotar(p)
        return p

    def npz(self, rel: str, **arrays: Any) -> Path:
        p = self.artefato(rel)
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(p)
        self._anotar(p)
        return p

    def npy(self, rel: str, matriz: np.ndarray) -> Path:
        p = self.artefato(rel)
        tmp = p.with_name(p.stem + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(matriz))
        tmp.replace(p)
        self._anotar(p)
        return p

    def figura(self, fig: Any, rel: str) -> Path:
        p = self.resultado(rel)
        fig.savefig(p, dpi=200, bbox_inches="tight")
        self._anotar(p)
        return p

    # -- entradas -----------------------------------------------------------------

    def sha(self, p: Path) -> str:
        p = Path(p)
        st = p.stat()
        chave = (str(p.resolve()), int(st.st_size), int(st.st_mtime_ns))
        if chave not in self._cache_sha:
            self._cache_sha[chave] = comum.sha256_arquivo(p)
        return self._cache_sha[chave]

    def entrada(self, path: Path | str) -> Path:
        p = Path(path)
        if not p.is_absolute():
            p = self.raiz / p
        if not p.is_file():
            raise FileNotFoundError(f"entrada não encontrada: {p}")
        self._entradas[self._rel(p)] = self.sha(p)
        return p

    # -- controles ------------------------------------------------------------------

    def controle(self, nome: str, obtido: Any, esperado: Any, tolerancia: float = 0.0, fonte: str = "") -> None:
        """Igualdade exata (``tolerancia`` 0) ou ``|obtido − esperado| <= tolerancia``. Falha registra a tentativa e
        lança :class:`ControleFalhou`."""
        def ausente(v: Any) -> bool:
            return v is None or (isinstance(v, (float, np.floating)) and not math.isfinite(float(v)))

        if ausente(obtido) or ausente(esperado):
            ok, diff = ausente(obtido) and ausente(esperado), None
        elif isinstance(obtido, (str, bool, np.bool_, list, tuple, dict)) or \
                isinstance(esperado, (str, bool, np.bool_, list, tuple, dict)):
            ok, diff = obtido == esperado, None
        else:
            diff = abs(float(obtido) - float(esperado))
            ok = diff <= float(tolerancia)
        self.controles.append({"controle": nome, "obtido": _compacto(obtido), "esperado": _compacto(esperado),
                               "tolerancia": float(tolerancia), "diferenca": diff, "passou": bool(ok), "fonte": fonte})
        if not ok:
            self.falhar(f"controle falhou: {nome}")
            raise ControleFalhou(f"controle falhou: {nome}: obtido {obtido!r}, esperado {esperado!r} (tolerância "
                                 f"{tolerancia}; fonte: {fonte or 'n/d'}). Nenhum número novo é gravado.")

    def verdadeiro(self, nome: str, condicao: bool, fonte: str = "") -> None:
        self.controle(nome, bool(condicao), True, fonte=fonte)

    def nao_se_aplica(self, nome: str, motivo: str) -> None:
        self.controles.append({"controle": nome, "obtido": None, "esperado": None, "tolerancia": 0.0,
                               "diferenca": None, "passou": True, "fonte": f"não se aplica: {motivo}"})

    # -- procedência, tentativas e marcadores ------------------------------------------

    def _registro(self, concluida: bool, resumo: Any) -> dict:
        params_file = arquivo_de_parametros(self.cfg)
        return {
            "rotulo": self.rotulo, "bloco": BLOCO, "etapa": self.etapa, "especificacao": ESPECIFICACAO, "plano": PLANO,
            "oficial": self.oficial, "concluida": bool(concluida), "perfil": self.perfil["profile"],
            "codigo_id": self.codigo_id,
            "codigo_dir": self._rel(Path(self.codigo_dir)) if self.codigo_dir else None,
            "iniciada_em": self.inicio, "terminada_em": common.now_iso(), "segundos": round(time.time() - self._t0, 1),
            "trava": self.trava,
            "arquivo_de_parametros": self._rel(params_file),
            "arquivo_de_parametros_sha256": comum.sha256_arquivo(params_file) if params_file.is_file() else None,
            "entradas": dict(sorted(self._entradas.items())), "saidas": dict(sorted(self.saidas.items())),
            "controles": self.controles,
            "ambiente": {"python": platform.python_version(), "numpy": np.__version__, "opencv": _versao_cv2(),
                         "plataforma": platform.platform(), "comando": " ".join(sys.argv),
                         "carga_do_sistema": common.load_average()},
            "resumo": common.to_jsonable(resumo),
        }

    def falhar(self, motivo: str, resumo: Any = None) -> Path:
        """Grava ``tentativas/<etapa>_<instante>.json`` (execução interrompida ou parada por controle)."""
        reg = self._registro(False, {"erro": motivo, **(dict(resumo) if isinstance(resumo, Mapping) else {})})
        instante = _dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        p = self.resultado(f"tentativas/{self.etapa}_{instante}.json")
        common.write_json(p, reg)
        self._registrar_na_procedencia(reg, tentativa=self._rel(p))
        return p

    def _registrar_na_procedencia(self, reg: dict, tentativa: str | None = None) -> Path:
        p = self.resultado("PROCEDENCIA.json")
        atual = common.read_json(p, {}) if p.is_file() else {}
        if not isinstance(atual, dict):
            atual = {}
        atual.setdefault("rotulo", self.rotulo)
        atual["bloco"] = BLOCO
        atual["especificacao"] = ESPECIFICACAO
        atual.setdefault("etapas", {})
        atual.setdefault("tentativas", [])
        atual.setdefault("historico", [])
        resumo_reg = {k: reg[k] for k in ("etapa", "concluida", "codigo_id", "iniciada_em", "terminada_em")}
        if tentativa is not None:
            atual["tentativas"].append({**resumo_reg, "arquivo": tentativa, "erro": (reg.get("resumo") or {}).get("erro")})
        else:
            atual["etapas"][self.etapa] = reg
        atual["historico"].append(resumo_reg)
        common.write_json(p, atual)
        return p

    def finalizar(self, resumo: Any = None) -> Path:
        return self._registrar_na_procedencia(self._registro(True, resumo))

    def marcador(self, rel: str, conteudo: Mapping[str, Any], arquivos: Iterable[Path]) -> Path:
        """Marcador de etapa com o SHA-256 de cada saída listada; é sempre a última gravação da etapa."""
        payload = {"concluida": True, "oficial": self.oficial, "codigo_id": self.codigo_id,
                   "perfil": self.perfil["profile"], "especificacao_sha256": self.trava.get("especificacao_sha256"),
                   "arquivo_de_parametros_sha256": comum.sha256_arquivo(arquivo_de_parametros(self.cfg)),
                   "terminada_em": common.now_iso(),
                   "arquivos": {self._rel(a): self.sha(a) for a in arquivos}, **dict(conteudo)}
        return self.json(rel, payload)


def _compacto(v: Any) -> Any:
    """Lista longa entra na procedência como contagem e SHA-256 (a comparação usa a lista inteira)."""
    j = common.to_jsonable(v)
    if isinstance(j, list) and len(j) > 20:
        texto = json.dumps(j, sort_keys=True, ensure_ascii=False)
        return {"n": len(j), "sha256": hashlib.sha256(texto.encode("utf-8")).hexdigest()}
    return j


def xd_dentro(filho: Path, pai: Path) -> bool:
    try:
        Path(filho).resolve().relative_to(Path(pai).resolve())
        return True
    except ValueError:
        return False


def _versao_cv2() -> str | None:
    try:
        import cv2

        return cv2.__version__
    except Exception:  # pragma: no cover
        return None


def ler_marcador(ex: ExecucaoX09, rel: str) -> dict | None:
    """Lê e confere um marcador (existe, concluído, oficial se a execução é oficial, arquivos inalterados)."""
    caminho = ex.dir_resultados / rel
    if not caminho.is_file():
        return None
    marc = json.loads(caminho.read_text(encoding="utf-8"))
    if not marc.get("concluida"):
        raise EtapaAnteriorAusente(f"o marcador {caminho} não é de uma etapa concluída")
    if ex.oficial and not marc.get("oficial"):
        raise EtapaAnteriorAusente(f"o marcador {caminho} não é de uma execução oficial")
    for relativo, sha in dict(marc.get("arquivos") or {}).items():
        arv, _, resto = relativo.partition("/")
        base = {"results": ex.dir_resultados, "artifacts": ex.dir_artefatos, "externo": ex.dir_externo}.get(arv)
        arq = (base / resto) if base is not None else (ex.raiz / relativo)
        if not arq.is_file() or ex.sha(arq) != sha:
            raise EtapaAnteriorAusente(f"o arquivo {arq} mudou ou sumiu depois do marcador {caminho}")
    ex.entrada(caminho)
    return marc


def exigir_marcador(ex: ExecucaoX09, rel: str, descricao: str) -> dict:
    marc = ler_marcador(ex, rel)
    if marc is None:
        raise EtapaAnteriorAusente(f"a etapa {ex.etapa} exige {descricao}: falta {ex.dir_resultados / rel}")
    return marc


def exigir_controles(ex: ExecucaoX09) -> dict:
    """``extrair_b``, ``extrair_a`` e ``avaliar`` exigem os controles aprovados desta mesma cópia do código."""
    marc = exigir_marcador(ex, "controles/CONTROLES_OK.json", "a etapa controles aprovada")
    if ex.oficial and marc.get("codigo_id") != ex.codigo_id:
        raise EtapaAnteriorAusente("os controles aprovados são de outra cópia do código: rode a etapa controles "
                                   "a partir desta cópia congelada")
    return marc


# ============================================================================
# Ganchos que o teste substitui (ambientes externos)
# ============================================================================

def ambiente_do_filho() -> dict[str, str]:
    """Ambiente do processo filho do open-iris: o herdado, sem caminhos do ambiente principal, com
    ``HF_HUB_OFFLINE=1`` (seção 4.9; como no bloco C15)."""
    env = dict(os.environ)
    for nome in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(nome, None)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    return env


_CODIGO_R6 = (
    "import hashlib, importlib.util, json, sys\n"
    "spec = importlib.util.spec_from_file_location('openiris_extract_x09', sys.argv[1])\n"
    "m = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(m)\n"
    "info = m.openiris_info()\n"
    "modelo = m.ensure_segmentation_model()\n"
    "info['segmentation_model'] = modelo.name\n"
    "info['segmentation_model_sha256'] = hashlib.sha256(modelo.read_bytes()).hexdigest()\n"
    "info['fingerprint'] = m.settings_fingerprint(info, True)\n"
    "print('X09_INFO=' + json.dumps(info, sort_keys=True))\n"
)


def info_do_openiris(cfg, script: Path) -> dict:
    """R6: um processo filho em ``.venv-openiris`` importa o script extrator da cópia congelada e chama
    ``openiris_info()``, ``ensure_segmentation_model()`` e ``settings_fingerprint()``. Não cria o pipeline e não lê
    imagem."""
    from irisauth.baseline.codes import openiris_python

    comando = [str(openiris_python(cfg)), "-I", "-c", _CODIGO_R6, str(script)]
    r = subprocess.run(comando, env=ambiente_do_filho(), cwd=str(cfg.project_root), capture_output=True, text=True,
                       timeout=900)
    if r.returncode != 0:
        raise ErroX09(f"R6: o processo do open-iris terminou com código {r.returncode}: {r.stderr[-2000:]}")
    linha = next((l for l in r.stdout.splitlines() if l.startswith("X09_INFO=")), None)
    if linha is None:
        raise ErroX09("R6: o processo do open-iris não devolveu as versões")
    return json.loads(linha[len("X09_INFO="):])


def executar_extrator(comando: list[str], env: Mapping[str, str], cwd: str) -> int:
    """Lança o script extrator e devolve o código de saída (``irisauth.baseline.extract.run_child``)."""
    from irisauth.baseline.extract import run_child

    return int(run_child(list(comando), env=dict(env), cwd=cwd))


def conferir_modelo(cfg, fold: int) -> dict:
    """``irisauth.models.train.assert_model_matches_partition`` (a mesma guarda de ``embed_dataset``)."""
    from irisauth.models.train import assert_model_matches_partition

    return assert_model_matches_partition(cfg, fold)


_TF_CONFIGURADO: dict[str, Any] = {}


def preparar_tensorflow(cfg) -> dict:
    """``irisauth.config.configure_tensorflow(cfg, device="cpu")``, uma vez por processo."""
    if not _TF_CONFIGURADO:
        from irisauth.config import configure_tensorflow

        _TF_CONFIGURADO.update(configure_tensorflow(cfg, device="cpu"))
    return dict(_TF_CONFIGURADO)


def carregar_embedder(cfg, fold: int, lote: int):
    """``irisauth.models.embedder.load_embedder(artifacts/full/e1/fold<k>, batch_size=64, warm_up=True)``."""
    from irisauth.models.embedder import load_embedder

    return load_embedder(layout.e1_primary_dir(cfg, fold), batch_size=int(lote), warm_up=True)


def embeddings_de(cfg, fold: int, cache: np.ndarray, lote: int, tolerancia_norma: float) -> tuple[np.ndarray, dict]:
    """Seção 4.8: guarda do modelo, TensorFlow em CPU, carga do modelo e ``embed_preprocessed``. Para a execução se
    algum valor não for finito ou se alguma norma se afastar de 1 em mais de ``tolerancia_norma``."""
    meta_modelo = conferir_modelo(cfg, fold)
    tf = preparar_tensorflow(cfg)
    emb = carregar_embedder(cfg, fold, lote)
    e = np.asarray(emb.embed_preprocessed(cache, batch_size=int(lote)), dtype=np.float32)
    if not np.all(np.isfinite(e)):
        raise ControleFalhou(f"embedding não finito no fold de índice {fold}")
    normas = np.linalg.norm(e.astype(np.float64), axis=1)
    if e.shape[0] and float(np.max(np.abs(normas - 1.0))) > float(tolerancia_norma):
        raise ControleFalhou(f"norma de embedding fora de 1 ± {tolerancia_norma} no fold de índice {fold}")
    meta = {"fold": int(fold), "model_sha256": meta_modelo.get("model_sha256"), "device": tf.get("device", "cpu"),
            "batch_size": int(lote), "n": int(e.shape[0]), "normalized": "l2",
            "norma_desvio_maximo": float(np.max(np.abs(normas - 1.0))) if e.shape[0] else 0.0}
    return e, meta


# ============================================================================
# Caminho de cálculo comum (bases externas e controles)
# ============================================================================

def escores_a(emb: np.ndarray, ids: Sequence[str], pares) -> np.ndarray:
    """Seção 4.8: ``cosine_pair_scores``, em float32."""
    from irisauth.models.scoring import cosine_pair_scores

    return cosine_pair_scores(np.asarray(emb, dtype=np.float32), list(ids), pares)


def parametros_do_casador(cfg):
    from irisauth.baseline.codes import matcher_settings
    from irisauth.baseline.hamming import MatcherParams

    return MatcherParams.from_mapping(matcher_settings(cfg))


def escores_b(cfg, codes, pares) -> np.ndarray:
    """Seção 4.9: ``score_pairs`` com ``idx_a`` como sonda e ``idx_b`` como galeria, chunk 4096, bloco 128."""
    from irisauth.baseline.codes import baseline_setting
    from irisauth.baseline.hamming import score_pairs

    linhas = pares.align(codes.image_ids)
    return score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape, linhas[pares.idx_a],
                       linhas[pares.idx_b], params=parametros_do_casador(cfg),
                       chunk=int(baseline_setting(cfg, "score_chunk")), threads=None,
                       block=int(baseline_setting(cfg, "score_block")))


def metricas_de(fmr_targets: Sequence[float], com_auc: bool) -> tuple[str, ...]:
    out = ["eer", *(fnmr_at_fmr_name(t) for t in fmr_targets)]
    if com_auc:
        out.append("auc")
    return tuple(out)


def bootstrap_pareado(scores_a: Mapping[int, np.ndarray], score_b: np.ndarray, pares, M: np.ndarray,
                      metricas: Sequence[str], politica: str, ci_level: float, semente: int):
    """A contra B nos mesmos pares, com a MESMA matriz de multiplicidades em todos os modelos (seção 4.14); agregado
    ``aggregate_repetitions(mode="joint")`` (seção 4.13). Devolve ``(por_fold, agregado)``."""
    S = int(len(pares.subjects))
    por_fold = {}
    for k, s in scores_a.items():
        por_fold[int(k)] = paired_bootstrap(s, score_b, pares.label, pares.subj_a, pares.subj_b, metrics=tuple(metricas),
                                            n_boot=int(M.shape[0]), seed=int(semente), ci_level=float(ci_level),
                                            nan_policy=politica, n_subjects=S, multiplicities=M)
    agg = aggregate_repetitions([por_fold[k] for k in sorted(por_fold)], float(ci_level), mode="joint")
    return por_fold, agg


def mascarar_em_comum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    falta = np.isnan(a) | np.isnan(b)
    return (np.where(falta, np.nan, a).astype(np.float32), np.where(falta, np.nan, b).astype(np.float32))


@dataclass
class TaxasNoLimiar:
    limiar: float
    politica: str
    fmr: float
    fnmr: float
    fmr_replicas: np.ndarray
    fnmr_replicas: np.ndarray
    falsos_aceites: int
    pares_de_pessoas_com_fa: int
    falsas_nao_correspondencias: int
    frac_impostores_sem_comparacao: float


def taxas_no_limiar(score: np.ndarray, pares, politica: str, limiar: float, M: np.ndarray | None) -> TaxasNoLimiar:
    """Taxas num limiar fixo (seção 4.12): ``Estrutura.de_pares``, ``contagens_no_limiar`` e ``taxas_por_replica``
    (``e1_alcance``). O valor pontual é o de ``taxas_por_replica`` com multiplicidades iguais a 1, que o controle R9
    confere contra ``biometric.rates_at_threshold``."""
    S = int(len(pares.subjects))
    est = Estrutura.de_pares(pares.label, pares.subj_a, pares.subj_b, S)
    c = contagens_no_limiar(np.asarray(score, dtype=np.float64), est, politica, float(limiar))
    r = resumo_de_suporte(c)
    um = np.ones((1, S), dtype=np.float64)
    fmr1, fnmr1 = taxas_por_replica(c, um)
    if M is None:
        fr, fn = np.zeros(0), np.zeros(0)
    else:
        fr, fn = taxas_por_replica(c, M)
    imp = np.asarray(score, dtype=np.float64)[pares.label == 0]
    frac = float(np.mean(np.isnan(imp))) if imp.size else float("nan")
    return TaxasNoLimiar(limiar=float(limiar), politica=politica, fmr=float(fmr1[0]), fnmr=float(fnmr1[0]),
                         fmr_replicas=fr, fnmr_replicas=fn, falsos_aceites=int(r["falsos_aceites"]),
                         pares_de_pessoas_com_fa=int(r["pares_individuos_fa"]),
                         falsas_nao_correspondencias=int(r["fnm"]), frac_impostores_sem_comparacao=frac)


def faixa_rho(rho: Any, faixas: Sequence[float] = (0.5, 2.0, 10.0)) -> str | None:
    """Faixas de ρ da leitura L4 (herdadas do bloco C14): ``<0,5``, ``0,5–2``, ``2–10`` e ``>10``."""
    if not _finito(rho):
        return None
    r = float(rho)
    a, b, c = (float(x) for x in faixas)
    if r < a:
        return "abaixo_de_0_5"
    if r <= b:
        return "0_5_a_2"
    if r <= c:
        return "2_a_10"
    return "acima_de_10"


def posicao_l2(lo: Any, hi: Any, delta: float = 0.01) -> str | None:
    """Seção 7, L2: as cinco posições do intervalo de A − B (em fração), com δ = 1 p.p."""
    lo, hi = _f(lo), _f(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    if hi < 0:
        return "abaixo_de_zero"
    if lo <= 0 <= hi:
        return "contem_zero"
    if lo > delta:
        return "acima_de_delta"
    if hi < delta:
        return "acima_de_zero_menor_que_delta"
    return "acima_de_zero_contem_delta"


def posicao_zero(lo: Any, hi: Any) -> str | None:
    lo, hi = _f(lo), _f(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    if hi < 0:
        return "abaixo"
    if lo > 0:
        return "acima"
    return "contem"


# ============================================================================
# Frases fixadas (seção 7)
# ============================================================================

def frase_l1(base: str, n: int, N: int, p: float, lo: Any, hi: Any, degenerado_: bool, g: float, i: float,
             tipo: str | None, no: str | None, k: int | None, w: int | None, h: int | None,
             cortes: tuple[float, float], tamanhos: Sequence[Sequence[int]] | None = None) -> list[str]:
    """L1: falha de extração de B, com as três frases de faixa (cortes 25/2.639 e 1.556/20.000).

    ADENDO 5: ``tamanhos`` são as dimensões ``(largura, altura)`` do manifesto, da mais frequente para a menos; com mais
    de uma (UTIRIS com 1000×776 e 960×752), a terceira frase de faixa diz todas ("1000×776 ou 960×752 pixels")."""
    frases = []
    if int(n) == 0:
        frases.append(f"Não houve falha de extração em {inteiro(N)} imagens.")
    else:
        ic = "" if degenerado_ or not (_finito(lo) and _finito(hi)) else \
            f"; IC de 95% por reamostragem de pessoas {ic_pct(lo, hi)}"
        frases.append(
            f"Na {base}, o open-iris 1.11.2 na configuração padrão não produziu template em {inteiro(n)} de "
            f"{inteiro(N)} imagens ({pct(p)}{ic}). Ficaram sem comparação {pct(g)} dos pares genuínos e {pct(i)} dos "
            f"impostores. O motivo mais frequente foi {tipo} no nó {no} ({inteiro(k)} de {inteiro(n)} falhas). No "
            "CASIA, as taxas por imagem foram 7,78% (Thousand), 0,95% (Interval) e 2,23% (Lamp).")
    baixo, alto = cortes
    if p < baixo:
        frases.append("A taxa fica abaixo da menor observada no CASIA. Nesta base a falha de extração de B pesa pouco, e "
                      "a vantagem de disponibilidade de A, que sustenta a decisão registrada no Thousand, é pequena.")
    elif p <= alto:
        frases.append("A taxa fica dentro da faixa observada no CASIA.")
    else:
        dims = f"{w}×{h}"
        if tamanhos is not None and len(tamanhos) > 1:
            # ADENDO 5: todas as dimensões do manifesto, unidas por "ou".
            dims = xd.texto_das_dimensoes(tamanhos, "ou")
        frases.append(f"A taxa fica acima da maior observada no CASIA. As imagens desta base têm {dims} pixels e o "
                      "segmentador as recebe redimensionadas para 640×480 sem preservar a proporção. Este bloco não "
                      "separa o efeito do formato de entrada do efeito do sensor e da população.")
    return frases


FRASES_POSICAO = {
    "abaixo_de_zero": "O intervalo fica inteiro abaixo de zero: nesta base, como sistema de captura única, A errou menos "
                      "que B.",
    "contem_zero": "O intervalo contém zero: os dados desta base não separam os dois sistemas nesta leitura.",
    "acima_de_zero_menor_que_delta": "A errou mais que B, por menos de 1 p.p.",
    "acima_de_zero_contem_delta": "A errou mais que B, e o intervalo contém 1 p.p.",
    "acima_de_delta": "A errou mais que B por mais de 1 p.p. em toda a extensão do intervalo, mesmo com a falha de "
                      "extração de B contada como erro. É o mesmo sentido do Interval (+15,34 p.p.) e do Lamp "
                      "(+2,74 p.p.).",
}
FRASE_L3A_DELTA = ("Nos pares que os dois sistemas comparam, A errou mais que B por mais de 1 p.p. em toda a extensão "
                   "do intervalo. No Thousand a diferença foi de +1,25 p.p. [1,04; 1,47]; no Interval, +17,00 p.p. "
                   "[15,56; 18,36]; no Lamp, +5,77 p.p. [5,21; 6,34].")
FRASE_90 = ("Mais de 90% da FNMR de B nesse ponto vem de pares sem comparação. A diferença mede sobretudo a falha de "
            "extração de B, não a qualidade do comparador, e não é evidência de que A reconheça melhor.")
def frase_sem_cruzamento(sistemas: Sequence[str], leitura: str) -> str | None:
    """Seção 4.14: com muita falha, FMR e FNMR podem não se cruzar; o valor relatado como EER é então a FNMR no menor
    limiar (protocolo, seção 8.2), e o texto avisa."""
    if not sistemas:
        return None
    return (f"Aviso: na leitura {leitura}, FMR e FNMR de {enumerar(list(sistemas))} não se cruzam nesta base; o valor "
            "relatado como EER é a FNMR no menor limiar (protocolo, seção 8.2).")


FRASE_REGUA = ("A margem de 1 p.p. é usada aqui só como régua de leitura. A hipótese do E1 é definida no teste do "
               "Thousand e a decisão registrada não muda.")


def frase_posicao(posicao: str | None, leitura: str = "l2", n_validas: int | None = None,
                  minimo_validas: int = 950, n_boot: int = 1000) -> str:
    if n_validas is not None and int(n_validas) < int(minimo_validas):
        return f"intervalo não calculado: {inteiro(n_validas)} de {inteiro(n_boot)} réplicas válidas"
    if posicao is None:
        return "intervalo não calculado"
    if leitura == "l3a" and posicao == "acima_de_delta":
        return FRASE_L3A_DELTA
    return FRASES_POSICAO[posicao]


def frase_l2(media: float, minimo: float, maximo: float, desvio: float, b: float, b_lo: Any, b_hi: Any, x: float,
             lo: Any, hi: Any, regra_90: bool, n_validas: int | None = None, minimo_validas: int = 950,
             n_boot: int = 1000, delta: float = 0.01, b_degenerado: bool = False,
             x_degenerado: bool = False) -> list[str]:
    """L2: A − B em EER, ``reject``, agregado. ``desvio`` e ``x``, ``lo``, ``hi`` em fração."""
    escrever_ic = n_validas is None or int(n_validas) >= int(minimo_validas)
    ic_b = (TEXTO_DEGENERADO if b_degenerado else ic_pct(b_lo, b_hi)) if escrever_ic else ""
    ic_x = (TEXTO_DEGENERADO if x_degenerado else ic_pp(lo, hi)) if escrever_ic else ""
    frases = [f"Com a política reject, a EER de A foi de {pct(media)} (cinco modelos: de {pct(minimo)} a {pct(maximo)}; "
              f"desvio de {num(100.0 * desvio)} p.p.) e a de B, de {pct(b)} {ic_b}".rstrip()
              + f". A − B = {pp(x)} p.p." + (f" {ic_x}" if ic_x else "") + "."]
    frases.append(frase_posicao(posicao_l2(lo, hi, delta), "l2", n_validas, minimo_validas, n_boot))
    if regra_90:
        frases.append(FRASE_90)
    frases.append(FRASE_REGUA)
    return frases


def frase_l3a(G: int, I: int, media: float, b: float, x: float, lo: Any, hi: Any, n_validas: int | None,
              minimo_validas: int = 950, n_boot: int = 1000, delta: float = 0.01,
              x_degenerado: bool = False) -> list[str]:
    escrever_ic = n_validas is None or int(n_validas) >= int(minimo_validas)
    ic_x = (TEXTO_DEGENERADO if x_degenerado else ic_pp(lo, hi)) if escrever_ic else ""
    abertura = (f"Nos {inteiro(G)} pares genuínos e {inteiro(I)} impostores que os dois sistemas comparam, a EER de A foi "
                f"de {pct(media)} e a de B, de {pct(b)}. A − B = {pp(x)} p.p." + (f" {ic_x}" if ic_x else "") + ".")
    frases = [abertura]
    if escrever_ic and n_validas is not None and int(n_validas) < int(n_boot):
        frases[-1] = frases[-1][:-1] + f" (réplicas válidas: {inteiro(n_validas)} de {inteiro(n_boot)})."
    frases.append(frase_posicao(posicao_l2(lo, hi, delta), "l3a", n_validas, minimo_validas, n_boot))
    return frases


def frase_l3b(lo_pp: Any, hi_pp: Any, eer_a: float, eer_b: float, th: Mapping[str, Any], n_validas: int | None,
              minimo_validas: int = 950, n_boot: int = 1000) -> list[str]:
    """L3b: relação com o Thousand (intervalo de A − B em p.p.; EER em fração). ``th`` traz ``ic_pp``, ``eer_a`` e
    ``eer_b`` do Thousand sem arredondamento."""
    if n_validas is not None and int(n_validas) < int(minimo_validas):
        return [f"intervalo não calculado: {inteiro(n_validas)} de {inteiro(n_boot)} réplicas válidas",
                "A comparação entre bases não é pareada, porque as pessoas são outras. A regra de sobreposição é só de "
                "leitura."]
    t_lo, t_hi = (float(v) for v in th["ic_pp"])
    a_th, b_th = float(th["eer_a"]), float(th["eer_b"])
    lo_pp, hi_pp = _f(lo_pp), _f(hi_pp)
    frases = []
    if lo_pp > t_hi:
        frases.append(f"A distância entre A e B aumentou em relação ao Thousand: nos pares que os dois comparam, a EER de "
                      f"A passou de 1,71% para {pct(eer_a)} e a de B, de 0,46% para {pct(eer_b)}.")
        if eer_a > a_th and eer_b > b_th:
            frases.append("Fora do CASIA, A degrada mais que B.")
        elif eer_a > a_th:
            frases.append("Fora do CASIA, A degrada e B não, nos pares que os dois comparam, como já havia acontecido no "
                          "Interval e no Lamp.")
        else:
            frases.append("A distância aumentou porque B errou menos nesta base, não porque A errou mais.")
    elif hi_pp < t_lo:
        frases.append(f"A distância entre A e B diminuiu em relação ao Thousand: nos pares que os dois comparam, a EER de "
                      f"A passou de 1,71% para {pct(eer_a)} e a de B, de 0,46% para {pct(eer_b)}.")
    else:
        frases.append(f"Os intervalos desta base e do Thousand se sobrepõem. Isso não mostra que a distância entre A e B "
                      f"seja a mesma: o intervalo desta base tem {num(hi_pp - lo_pp)} p.p. de largura, contra 0,42 p.p. "
                      "no Thousand, e uma mudança menor que essa largura não seria vista.")
    frases.append("A comparação entre bases não é pareada, porque as pessoas são outras. A regra de sobreposição é só de "
                  "leitura.")
    return frases


def relacao_com_thousand(lo_pp: Any, hi_pp: Any, ic_th: Sequence[float]) -> str | None:
    lo_pp, hi_pp = _f(lo_pp), _f(hi_pp)
    if not (math.isfinite(lo_pp) and math.isfinite(hi_pp)):
        return None
    if lo_pp > float(ic_th[1]):
        return "acima"
    if hi_pp < float(ic_th[0]):
        return "abaixo"
    return "sobrepoe"


FRASES_RHO = {
    "abaixo_de_0_5": "A FMR observada fica abaixo da metade do alvo. O limiar ficou mais estrito do que o projetado, e o "
                     "custo aparece na FNMR.",
    "0_5_a_2": "A FMR observada fica na ordem do alvo: nesta base, o limiar se manteve.",
    "2_a_10": "A FMR observada excede o alvo em até dez vezes.",
    "acima_de_10": "A FMR observada excede o alvo em mais de dez vezes: o limiar não se transfere sem recalibração. Um "
                   "sistema implantado nesta base com o limiar do CASIA aceitaria impostores a uma taxa pelo menos dez "
                   "vezes maior que a projetada.",
}


def faixa_comum(rhos: Sequence[Any], faixas: Sequence[float] = (0.5, 2.0, 10.0)) -> str | None:
    """Faixa de ρ comum aos cinco folds, ou ``None`` se caírem em faixas diferentes (ou faltar ρ)."""
    fx = [faixa_rho(r, faixas) for r in rhos]
    if not fx or any(f is None for f in fx) or len(set(fx)) != 1:
        return None
    return fx[0]


def frase_faixa(rhos: Sequence[Any], de_b: bool, faixas: Sequence[float] = (0.5, 2.0, 10.0),
                sem_segunda_oracao: bool = False) -> str:
    comum_ = faixa_comum(rhos, faixas)
    if comum_ is None:
        finitos = [float(r) for r in rhos if _finito(r)]
        quem = "entre os cinco limiares" if de_b else "entre folds"
        return (f"A razão entre a FMR observada e o alvo varia {quem} de {num(min(finitos) if finitos else float('nan'))} "
                f"a {num(max(finitos) if finitos else float('nan'))}.")
    frase = FRASES_RHO[comum_]
    if comum_ == "abaixo_de_0_5" and sem_segunda_oracao:
        frase = "A FMR observada fica abaixo da metade do alvo."
    return frase


def frase_l4(sistema: str, base: str, fmr: Sequence[float], fnmr: Sequence[float], y: float, rhos: Sequence[Any],
             suporte_baixo: bool, de_b: bool = False, omit: Mapping[str, Any] | None = None,
             faixas: Sequence[float] = (0.5, 2.0, 10.0)) -> list[str]:
    """L4 por sistema. Para B, ``omit`` traz ``fmr``, ``fnmr``, ``rhos``, ``q`` (fração de impostores sem comparação
    na base) e ``q_origem`` (faixa na validação do Thousand)."""
    um_por_fold = "cinco limiares, um por fold" if de_b else "um por fold"
    frases = [f"Com o limiar fixado na validação do Thousand para FMR de 0,1% ({um_por_fold}), {sistema} teve na {base} "
              f"FMR de {pct(min(fmr))} a {pct(max(fmr))} e FNMR de {pct(min(fnmr))} a {pct(max(fnmr))}. Com o limiar "
              f"recalibrado na própria base para a mesma FMR, a FNMR é de {pct(y)}."]
    faixa_rej = faixa_comum(rhos, faixas)
    faixa_om = faixa_comum(omit["rhos"], faixas) if (de_b and omit is not None) else None
    sem_segunda = bool(de_b and omit is not None and faixa_rej == "abaixo_de_0_5" and faixa_om != "abaixo_de_0_5")
    frases.append(frase_faixa(rhos, de_b, faixas, sem_segunda_oracao=sem_segunda))
    if suporte_baixo:
        frases[-1] = frases[-1][:-1] + ", com suporte baixo (menos de 30 erros)."
    if de_b and omit is not None:
        q_lo, q_hi = omit["q_origem"]
        frases.append(f"Só nos pares que B compara (limiar e política omit), a FMR foi de {pct(min(omit['fmr']))} a "
                      f"{pct(max(omit['fmr']))} e a FNMR, de {pct(min(omit['fnmr']))} a {pct(max(omit['fnmr']))}. "
                      f"{frase_faixa(omit['rhos'], True, faixas)} Ficaram sem comparação {pct(omit['q'])} dos impostores "
                      f"desta base, contra {pct(q_lo, 1)} a {pct(q_hi, 1)} na validação do Thousand.")
        if faixa_rej != faixa_om:
            frases.append("As duas leituras caem em faixas diferentes. A diferença vem da fração de pares sem "
                          "comparação, não do limiar; o que descreve o limiar de B é a leitura nos pares comparados.")
    return frases


def na_ordem_do_alvo(rhos: Sequence[Any], faixas: Sequence[float] = (0.5, 2.0, 10.0)) -> bool:
    return faixa_comum(rhos, faixas) == "0_5_a_2"


def frase_l4_base(a_ok: bool, b_ok: bool, suporte_baixo_em: Sequence[str]) -> str:
    quem = ("de A e de B" if a_ok and b_ok else "só de A" if a_ok else "só de B" if b_ok else "de nenhum dos dois")
    frase = f"Nesta base, o limiar {quem} ficou na ordem do alvo nos cinco folds"
    if suporte_baixo_em:
        frase += f", com suporte baixo em {enumerar(suporte_baixo_em)}"
    return frase + "."


def frase_l5_fnmr(alvo_pct: str, a: float, b: float, x: float, lo: Any, hi: Any) -> str:
    pos = {"abaixo": "o intervalo de A − B fica inteiro abaixo de zero", "contem": "o intervalo de A − B contém zero",
           "acima": "o intervalo de A − B fica inteiro acima de zero", None: "o intervalo de A − B não foi calculado"}
    return (f"FNMR em FMR de {alvo_pct}, com o limiar recalibrado na base (política reject): A {pct(a)}, B {pct(b)}; "
            f"A − B = {pp(x)} p.p. {ic_pp(lo, hi)}; {pos[posicao_zero(lo, hi)]}.")


def frase_l5_auc(a: float, a_lo: Any, a_hi: Any, b_rej: float, b_omit: float, b_lo: Any, b_hi: Any) -> str:
    return (f"AUC: A {num(a, 4)} [{num(a_lo, 4)}; {num(a_hi, 4)}]; B {num(b_rej, 4)} com reject e {num(b_omit, 4)} "
            f"[{num(b_lo, 4)}; {num(b_hi, 4)}] nos pares que compara.")


FRASE_DISPERSAO = "Os cinco modelos diferem em dados de treino e em semente ao mesmo tempo; a dispersão mistura as duas coisas."


def frase_l5_sinal(diferencas_por_modelo: Sequence[float]) -> str | None:
    d = [float(x) for x in diferencas_por_modelo if _finito(x)]
    if not d or (all(x < 0 for x in d) or all(x > 0 for x in d)) or (all(x == 0 for x in d)):
        return None
    n = sum(1 for x in d if x < 0)
    return f"O sinal da diferença depende do modelo: {n} de 5 modelos ficaram abaixo de B."


def frase_l5_acaso(sistema: str, ic_baixo_auc: Any, de_b: bool) -> str | None:
    if _finito(ic_baixo_auc) and float(ic_baixo_auc) <= 0.5:
        return f"Nesta base, {sistema} não se distingue do acaso{' nos pares que compara' if de_b else ''}."
    return None


def frase_l6(n: int) -> str:
    if int(n) == 0:
        return "Nenhum par de classes de pessoas diferentes atendeu ao critério de suspeita de rótulo duplicado."
    return (f"{inteiro(n)} par(es) de classes de pessoas diferentes tiveram todos os escores de B acima do limiar: há "
            "suspeita de a mesma íris constar com dois rótulos. Nada foi retirado, e os números desta base ficam "
            "condicionados à qualidade dos rótulos.")


def classe_l7(posicao: str | None) -> str | None:
    """As quatro posições de L7: P1 abaixo de zero; P2 contém zero; P3 acima de zero sem ficar acima de 1 p.p.;
    P4 inteiro acima de 1 p.p."""
    return {"abaixo_de_zero": "P1", "contem_zero": "P2", "acima_de_zero_menor_que_delta": "P3",
            "acima_de_zero_contem_delta": "P3", "acima_de_delta": "P4"}.get(posicao)


def _inicio_minusculo(texto: str) -> str:
    """Frase de posição encaixada no meio de outra: primeira letra minúscula, menos quando a frase começa pelo nome
    de um sistema ("A errou mais que B" continua com "A", o sistema, e não vira o artigo "a")."""
    t = str(texto)
    if not t or re.match(r"^[AB]\b", t):
        return t
    return t[0].lower() + t[1:]


def _sem_ponto_final(texto: str) -> str:
    """Tira o ponto final para encadear com ";", sem cortar o ponto da abreviatura "p.p."."""
    t = str(texto).rstrip()
    return t if t.endswith("p.p.") or not t.endswith(".") else t[:-1]


def _com_ponto(texto: str) -> str:
    """Fecha a frase com ponto, sem duplicar o ponto de "p.p."."""
    t = str(texto).rstrip()
    return t if t.endswith(".") else t + "."


def frase_l7(bases: Sequence[Mapping[str, Any]], nao_executada: Mapping[str, str] | None = None) -> str:
    """L7. Cada item de ``bases``: ``nome``, ``posicao`` (de L2), ``frase_l2`` (frase de posição), ``frase_l3a``
    (frase de posição) e ``regra_90``. Com uma base só, ``nao_executada`` traz ``{nome: motivo}`` da outra."""
    if len(bases) == 1:
        b = bases[0]
        motivo = next(iter((nao_executada or {}).values()), "motivo não registrado")
        return f"{b['frase_l2']} A outra base não foi executada: {motivo}."
    if len(bases) != 2:
        raise ErroX09("a leitura L7 é definida para uma ou duas bases")
    cl = [classe_l7(b["posicao"]) for b in bases]
    nomes = [b["nome"] for b in bases]
    l3a = "; ".join(_sem_ponto_final(f"na {b['nome']}, {_inicio_minusculo(b['frase_l3a'])}") for b in bases)
    if "P4" in cl:
        adv = [nomes[i] for i in range(2) if cl[i] == "P4"]
        k = 2 + len(adv)
        frase = (f"Fora do CASIA, A foi pior que B por mais de 1 p.p. em {enumerar(adv)}, mesmo com a falha de extração "
                 "de B contada como erro. A vantagem de A no Thousand não se repetiu nessas bases. Com o Interval e o "
                 f"Lamp, são {k} de 4 bases fora do treino em que isso acontece.")
        for i in range(2):
            if cl[i] in ("P1", "P2"):
                frase += f" Na {nomes[i]}, {_inicio_minusculo(bases[i]['frase_l2'])}"
        return frase
    if cl == ["P1", "P1"]:
        frase = "Nas duas bases externas, como sistema de captura única, A errou menos que B."
        com90 = [nomes[i] for i in range(2) if bases[i].get("regra_90")]
        if com90:
            frase += f" Em {enumerar(com90)}, a diferença vem sobretudo da falha de extração de B."
        return (frase + f" Nos pares que B compara, {_com_ponto(l3a)} São duas bases de sessão única, uma delas sem "
                "artigo. O resultado não mostra que A funcione em outro sensor qualquer.")
    if "P3" in cl and "P1" not in cl:
        adv = [nomes[i] for i in range(2) if cl[i] == "P3"]
        frase = (f"Fora do CASIA, A errou mais que B em {enumerar(adv)}, mesmo com a falha de extração de B contada como "
                 "erro; o intervalo não fica inteiro acima de 1 p.p. A vantagem de A no Thousand não se repetiu.")
        for i in range(2):
            if cl[i] == "P2":
                frase += f" Na {nomes[i]}, os dados não separam os dois sistemas."
        return frase + f" Nos pares que B compara, {_com_ponto(l3a)}"
    if cl == ["P2", "P2"]:
        return ("Em nenhuma das duas bases externas os dados separam A de B com a política reject. A vantagem de A no "
                "Thousand não se repetiu; estes dados também não mostram o contrário. Nos pares que B compara, "
                f"{_com_ponto(l3a)}")
    l2 = "; ".join(_sem_ponto_final(f"na {b['nome']}, {_inicio_minusculo(b['frase_l2'])}") for b in bases)
    return (f"As duas bases externas não permitem uma leitura única: {_com_ponto(l2)} Nos pares que B compara, "
            f"{_com_ponto(l3a)} Quando as bases apontam em sentidos opostos, este bloco não permite dizer qual delas "
            "representa melhor o uso fora do CASIA.")


def frase_l8(p1: Any, p2: Any) -> str:
    return (f"As duas bases são de sessão única (na CUST-Iris o registro não informa sessões, e isso foi suposto) e "
            f"pequenas ({inteiro(p1)} e {inteiro(p2)} pessoas). A UTIRIS não tem licença explícita. A CUST-Iris é de 2026, "
            "não tem artigo nem uso anterior conhecido, e a qualidade dos seus rótulos não foi verificada por terceiros. "
            "As bases foram escolhidas porque podem ser baixadas sem cadastro, não por representarem uma população ou um "
            "sensor de interesse. Nenhum limiar, parâmetro ou pré-processamento foi ajustado nelas. Os intervalos são "
            "condicionais aos cinco modelos treinados e não incluem a variação entre treinos. O cartão do modelo de "
            "segmentação do open-iris não lista nenhuma das duas entre as bases de treino; ele lista bases, não imagens. "
            "A CUST-Iris tem imagens quadradas: o sistema A as recebe sem as faixas brancas do treino e o segmentador do "
            "sistema B as recebe esticadas em um terço na horizontal.")


def frase_l9(caso: str, base: str, **k: Any) -> str:
    """L9: base parada por regra, por falha ``infra`` ou ``leitura``, ou não executada."""
    if caso == "regra":
        return (f"A {base} não foi avaliada: a estrutura do arquivo divergiu da descrita ({k['resumo']}) e a regra nova "
                "não foi aprovada antes do prazo.")
    if caso == "infra":
        frase = (f"A {base} não foi avaliada: a extração do open-iris terminou com {inteiro(k['n'])} imagem(ns) sem "
                 f"resultado por processo encerrado ou tempo esgotado, em duas tentativas ({inteiro(k['m'])} delas nas "
                 "duas).")
        if int(k["m"]) > 0:
            frase += (" A repetição nas mesmas imagens indica que o open-iris 1.11.2 não conclui o processamento dessas "
                      "imagens nesta máquina; isso conta contra B nesta base e é relatado assim, sem taxa.")
        return frase + " Nenhum escore da base foi calculado."
    if caso == "leitura":
        return (f"A {base} não foi avaliada: {inteiro(k['n'])} imagem(ns) lida(s) no ambiente principal não foi(ram) "
                "lida(s) no ambiente do open-iris.")
    if caso == "nao_executada":
        return f"A {base} não foi executada: {k['motivo']}."
    raise ErroX09(f"caso de L9 desconhecido: {caso}")


FRASE_S1 = ("Sensibilidade declarada antes dos escores, com a imagem da CUST-Iris centralizada num quadro 4:3: {frases}. "
            "Ela não substitui a leitura principal, que usa a imagem como distribuída. Em A, o quadro 4:3 muda ao mesmo "
            "tempo as faixas, a escala (0,75 da leitura principal) e acrescenta colunas brancas dos lados; a "
            "sensibilidade não isola o efeito do formato quadrado.")
FRASE_R7 = ("A reextração de controle não foi feita; a igualdade do ambiente do open-iris foi conferida só por versões e "
            "hashes (R6).")


def frase_sistemas_adicionais(motivo: str) -> str:
    return f"Os sistemas dos blocos X03, X07 e X08 não entraram neste bloco: {motivo}."


#: ADENDO 2 (seção 8 do plano, regras corrigidas do X09, "Frase do relatório (fixa)"). Com n_d igual a zero, a segunda
#: oração (FRASE_EXCLUSOES_DIMENSOES) sai. As dimensões da regra entram no lugar de "1000×776" (com o YAML do bloco, são
#: 1000×776; o projeto fabricado dos testes usa outras).
#: ADENDO 5 (21/11/2026): a regra da UTIRIS aceita 1000×776 e 960×752; a segunda oração passa a dizer "por não terem
#: 1000×776 nem 960×752". Pela lista de membros e pelo cabeçalho dos BMP (adendos 2 e 3), saem 15 imagens por conflito
#: e nenhuma pela dimensão: a segunda oração some e ficam as 778 imagens de 78 pessoas.
FRASE_EXCLUSOES_UTIRIS = ("Na UTIRIS, {n_c} imagens de {p_c} pessoas ficaram fora por pessoa ou olho diferente entre "
                          "pasta e nome do arquivo{dimensoes}. Os resultados da UTIRIS valem para as {n} imagens de {p} "
                          "pessoas restantes.")
FRASE_EXCLUSOES_DIMENSOES = ", e {n_d} imagens de {p_d} pessoas por não terem {dims} ({lidas})"
#: ADENDO 5: dimensões da regra da UTIRIS que passam a valer (largura, altura), a primeira é a da especificação.
DIMENSOES_DO_ADENDO_5: tuple[tuple[int, int], ...] = xd.ler_dimensoes(xd.REGRAS_DO_ADENDO_5[xd.UTIRIS]["dimensoes"])


def _dimensao_lida(chave: str) -> str:
    w, h = str(chave).split("x")
    return f"{w}×{h}"


def frase_exclusoes_utiris(n_c: int, p_c: int, n_d: int, p_d: int, por_dimensao: Mapping[str, int], n: int, p: int,
                           dimensoes: Any = DIMENSOES_DO_ADENDO_5) -> str:
    """ADENDO 2: frase fixa das exclusões da UTIRIS. ``por_dimensao`` é ``{"<largura>x<altura>": contagem}`` das
    dimensões lidas nos BMP excluídos ("{cada dimensão lida, com a contagem}"), na ordem da contagem decrescente.

    ADENDO 5: ``dimensoes`` são as da regra (um par ou uma lista de pares; padrão, as do ADENDO 5), unidas por "nem"."""
    trecho = ""
    if int(n_d) > 0:
        dims = xd.ler_dimensoes(dimensoes)
        if not dims:
            raise ErroX09("a frase das exclusões por dimensão exige as dimensões da regra")
        ordem = sorted(por_dimensao.items(), key=lambda kv: (-int(kv[1]), kv[0]))
        lidas = enumerar([f"{inteiro(c)} com {_dimensao_lida(k)}" for k, c in ordem])
        trecho = FRASE_EXCLUSOES_DIMENSOES.format(n_d=inteiro(n_d), p_d=inteiro(p_d),
                                                  dims=xd.texto_das_dimensoes(dims, "nem"), lidas=lidas)
    return FRASE_EXCLUSOES_UTIRIS.format(n_c=inteiro(n_c), p_c=inteiro(p_c), dimensoes=trecho, n=inteiro(n),
                                         p=inteiro(p))


def frase_exclusoes_da_base(marc_preparo: Mapping[str, Any]) -> str | None:
    """ADENDO 2: a frase das exclusões a partir do marcador ``PREPARO_OK`` da base, ou ``None`` se a regra usada no
    preparo não for da UTIRIS ou não excluir nada (regra da especificação, em que conflito e dimensão bloqueiam)."""
    regra = marc_preparo.get("regra") or {}
    if regra.get("tipo") != xd.UTIRIS or xd.EXCLUIR not in (regra.get("conflito_pasta_nome"), regra.get("dimensoes_fora")):
        return None
    exc = marc_preparo.get("exclusoes")
    if not isinstance(exc, Mapping) or not (exc.get("dimensoes_fora") or {}).get("lidas"):
        raise ErroX09("o marcador do preparo usa a regra do adendo 2 e não traz as exclusões com as dimensões lidas")
    c, dd = exc["conflito_pasta_nome"], exc["dimensoes_fora"]
    # ADENDO 5: as dimensões vêm da regra gravada no marcador (lista de pares).
    return frase_exclusoes_utiris(int(c["n_imagens"]), int(c["n_pessoas"]), int(dd["n_imagens"]), int(dd["n_pessoas"]),
                                  dict(dd.get("por_dimensao") or {}), int(marc_preparo["n_imagens"]),
                                  int(marc_preparo["n_pessoas"]), regra.get("dimensoes"))


#: ADENDO 5 ("O relatório traz as contagens por dimensão"): frase das imagens que ficaram na base, por dimensão.
FRASE_DIMENSOES_UTIRIS = "Pelas dimensões lidas no preparo (largura × altura), ficaram na base {lista}."


def frase_dimensoes_da_base(marc_preparo: Mapping[str, Any]) -> str | None:
    """ADENDO 5: quantas imagens (e de quantas pessoas) de cada dimensão entraram na base, a partir de ``por_dimensao``
    do marcador ``PREPARO_OK``; ``None`` fora da UTIRIS ou se a regra usada no preparo não tiver dimensões."""
    regra = marc_preparo.get("regra") or {}
    if regra.get("tipo") != xd.UTIRIS or not regra.get("dimensoes"):
        return None
    por_dim = marc_preparo.get("por_dimensao")
    if not isinstance(por_dim, Mapping) or not por_dim:
        raise ErroX09("o marcador do preparo usa a regra do adendo 5 e não traz as contagens por dimensão")
    def _n(n: Any, um: str, varios: str) -> str:
        return f"{inteiro(n)} {um if int(n) == 1 else varios}"

    itens = [f"{_n(v['n_imagens'], 'imagem', 'imagens')} de {_dimensao_lida(k)} "
             f"({_n(v['n_pessoas'], 'pessoa', 'pessoas')})" for k, v in por_dim.items()]
    return FRASE_DIMENSOES_UTIRIS.format(lista=enumerar(itens))


#: ADENDO 5 ("como sensibilidade descritiva, as leituras principais do sistema A e do sistema B só nas imagens de
#: 1000×776, sem trocar a leitura principal"). Frase de leitura fixada por escrito, sem depender de número: só entram as
#: dimensões da regra. Os números ficam em ``sensibilidade_dimensao.csv`` e na tabela do relatório.
FRASE_SENSIBILIDADE_DIMENSAO = (
    "Sensibilidade descritiva do adendo 5, só com as imagens de {dim}: as quatro leituras principais (falha de extração "
    "de B; A − B em EER, reject, agregado; A − B em EER, pares em comum, agregado; FMR e FNMR no limiar de validação "
    "para FMR de 0,1%) foram refeitas nos mesmos pares, restritos às imagens de {dim}, com a mesma matriz de "
    "multiplicidades por pessoa. Os números estão em sensibilidade_dimensao.csv e na tabela abaixo, ao lado dos da "
    "leitura principal. Junto com as imagens de {outras} saem as pessoas que só têm imagens dessa dimensão; por isso a "
    "diferença entre as duas leituras mistura a dimensão das imagens com as pessoas e não isola nenhuma das duas. É "
    "descrição: a leitura principal da UTIRIS continua sendo a de todas as imagens que ficaram na base, e nenhuma frase "
    "de L1 a L7 muda por causa desta sensibilidade.")
FRASE_SENSIBILIDADE_NAO_CALCULADA = "Sensibilidade descritiva do adendo 5, só com as imagens de {dim}: não calculada, {motivo}."
MOTIVOS_SENSIBILIDADE = {
    "todas_na_dimensao": "porque todas as imagens que ficaram na base têm {dim}, e a leitura principal já é essa",
    "nenhuma_na_dimensao": "porque nenhuma imagem que ficou na base tem {dim}",
    "sem_genuino_ou_impostor": "porque os pares restritos às imagens de {dim} não têm genuíno e impostor ao mesmo tempo",
}


def frase_sensibilidade_dimensao(dim: Sequence[int], outras: Sequence[Sequence[int]], motivo: str | None = None) -> str:
    """ADENDO 5: a frase fixa da sensibilidade (``motivo`` ``None``) ou a de sensibilidade não calculada."""
    d = xd.texto_das_dimensoes([dim])
    if motivo is not None:
        return FRASE_SENSIBILIDADE_NAO_CALCULADA.format(dim=d, motivo=MOTIVOS_SENSIBILIDADE[motivo].format(dim=d))
    return FRASE_SENSIBILIDADE_DIMENSAO.format(dim=d, outras=xd.texto_das_dimensoes(outras, "e"))


# ============================================================================
# Etapa preparo (seções 4.3 a 4.8 e 4.16)
# ============================================================================

def _ler_shas_de_manifesto(caminho: Path) -> set[str]:
    return set(xd.ler_manifesto(caminho)["content_sha256"].astype(str))


def _pares_e_meta(df, p: Mapping[str, Any], chave: str) -> tuple[dict, dict]:
    return data_pairs.build_pairset(df["image_id"].tolist(), df["subject_id"].tolist(), df["class_id"].tolist(),
                                    max_impostor=p["pares"]["max_impostor"], seed=int(p["pares"]["semente"]),
                                    name=f"{chave}_all", content_hashes=df["content_sha256"].tolist())


def _contar_impostores(df) -> int:
    _, s = np.unique(np.asarray(df["subject_id"].tolist(), dtype=np.str_), return_inverse=True)
    _, h = np.unique(np.asarray(df["content_sha256"].tolist(), dtype=np.str_), return_inverse=True)
    return int(data_pairs.count_impostor_pairs(s.astype(np.int32), h.astype(np.int32)))


def _gravar_divergencias(ex: ExecucaoX09, base: Base, estado: str, divergencias: Sequence[xd.Divergencia],
                         extra: Mapping[str, Any]) -> Path:
    return ex.json(f"preparo/divergencias_{base.chave}.json", {
        "base": base.chave, "estado": estado,
        "divergencias": [d.como_dict() for d in divergencias],
        "o_que_se_faz": ("divergência de regra: a base fica bloqueada até adendo com regra nova aprovada pelo autor, "
                         "antes de qualquer escore (seção 4.6)" if estado == "bloqueada_regra" else
                         "divergência de contagem: adendo com as contagens reais antes de qualquer escore, com a data, "
                         f"o nome {BLOCO} e a frase '{FRASE_ACEITE_DE_CONTAGEM.format(chave=base.chave)}' (exigência "
                         "do código, acrescentada junto com as regras corrigidas do adendo 2, que não fixa a frase), "
                         "e novo lançamento com --aceitar-contagens <data do adendo> (seção 4.6)"
                         if estado == "parada_contagem" else ""),
        **dict(extra)})


def _inventario_csv(ex: ExecucaoX09, base: Base, inv: xd.Inventario, extraidos: set[str]) -> Path:
    linhas = [{**l, "extraido": l["membro"] in extraidos} for l in inv.linhas]
    return ex.csv(f"preparo/inventario_zip_{base.chave}.csv", linhas,
                  ["membro", "bytes", "crc32", "extraido", "motivo"])


def preparar_base(ex: ExecucaoX09, base: Base, aceitar_contagens: str | None, outras: dict[str, set[str]]) -> dict:
    """Uma base na etapa ``preparo``. Devolve o estado (``preparada``, ``bloqueada_regra``, ``parada_contagem``,
    ``nao_executada`` ou ``ja_preparada``) e o resumo."""
    p = ex.p
    rel_ok = f"preparo/PREPARO_OK_{base.chave}.json"
    if ler_marcador(ex, rel_ok) is not None:
        return {"estado": "ja_preparada"}
    d = base.parametros
    if not d.get("download_autorizado"):
        return {"estado": "nao_executada", "motivo": "download não autorizado"}
    origem = ex.origem(base)
    zip_path, proc_path = origem / "original" / str(base.arquivo), origem / "PROCEDENCIA_DOWNLOAD.json"
    if not zip_path.is_file() or not proc_path.is_file():
        return {"estado": "nao_executada", "motivo": "o arquivo baixado ou a procedência do download não está na máquina"}
    proc = json.loads(ex.entrada(proc_path).read_text(encoding="utf-8"))
    sha = ex.sha(ex.entrada(zip_path))
    tamanho = int(zip_path.stat().st_size)
    if d.get("sha256_publicado") and sha != str(d["sha256_publicado"]):
        return {"estado": "nao_executada", "motivo": "o SHA-256 publicado não confere"}
    if sha != str(d.get("sha256_referencia") or "") or sha != str(proc.get("sha256") or ""):
        return {"estado": "nao_executada",
                "motivo": "o SHA-256 do arquivo não é o registrado no download (PROCEDENCIA_DOWNLOAD.json)"}
    regra = base.regra
    div_regra: list[xd.Divergencia] = []
    adendo_regra = None
    if not regra.igual_a_especificacao():
        try:
            adendo_regra = conferir_adendo_da_base(ex.cfg, p, regra.adendo, base, "regra nova da seção 4.6")
        except TravaDoPlano as exc:
            div_regra.append(xd.Divergencia(xd.REGRA, "regra_sem_adendo", str(exc)))
    inv = xd.inventariar(zip_path, regra, int(d["teto_bytes_extraidos"]))
    rotulos, div_rot, padroes, excl_conflito = xd.rotular(inv, regra, base.chave)
    # ADENDO 2 (U2 corrigida, conflito_pasta_nome = excluir): o membro com pessoa ou olho diferente entre pasta e nome
    # não recebe rótulo, não é extraído e fica no inventário com o motivo do adendo (a lista vai para o resumo).
    xd.marcar_no_inventario(inv, [e["membro"] for e in excl_conflito], xd.MOTIVO_CONFLITO)
    div_regra += inv.divergencias + div_rot
    div_contagem: list[xd.Divergencia] = []
    if tamanho != int(d["bytes"]):
        div_contagem.append(xd.Divergencia(xd.CONTAGEM, "tamanho_do_arquivo", "tamanho do arquivo baixado",
                                           obtido=tamanho, esperado=int(d["bytes"])))
    extra = {"arquivo_sha256": sha, "arquivo_bytes": tamanho, "padroes_de_nome": padroes,
             "membros_por_motivo": inv.contagem_por_motivo(), "n_selecionados": len(inv.selecionados),
             "n_rotulados": len(rotulos), "bytes_selecionados": inv.bytes_selecionados, "regra": regra.como_dict(),
             "regra_da_especificacao": regra.igual_a_especificacao(), "adendo_da_regra": adendo_regra,
             "exclusoes": xd.resumo_das_exclusoes(regra, excl_conflito, None)}
    if div_regra:
        _inventario_csv(ex, base, inv, set())
        _gravar_divergencias(ex, base, "bloqueada_regra", div_regra + div_contagem, extra)
        return {"estado": "bloqueada_regra", "divergencias": [x.item for x in div_regra]}
    pasta = ex.pasta_externa(base)
    destino_final = ex.extraido(base)
    if not xd.pasta_vazia_ou_ausente(destino_final):
        raise ErroX09(f"{destino_final} tem de estar vazia (seção 4.4, item 4)")
    # DESVIO DA ESPECIFICAÇÃO: a seção 4.4 manda extrair para data/externo/<pasta>/extraido/, que tem de estar vazia.
    # A extração é feita numa pasta nova ao lado (data/externo/<pasta>/.extraido_XXXX/), criada por esta execução, e só
    # é renomeada para extraido/ quando a base passa por todas as conferências do preparo; se a base parar por
    # divergência, a pasta temporária é apagada. Sem isso, uma base parada por contagem deixaria extraido/ cheia e o
    # novo lançamento com --aceitar-contagens (seção 4.6) exigiria apagar dados à mão. O conteúdo final é o mesmo.
    tmp = ex.pasta_temporaria(pasta, ".extraido_")
    movido = False
    try:
        # ADENDO 2 (ordem das regras corrigidas: seleção, rótulo e conflito, extração dos rotulados): só os membros
        # rotulados são extraídos; os excluídos por conflito nunca chegam ao disco.
        rotulados = {r.membro for r in rotulos}
        hashes = xd.extrair(zip_path, [i for i in inv.selecionados if i.filename in rotulados], tmp)
        infos = {}
        for r in rotulos:
            infos[r.membro] = xd.ler_imagem(tmp / r.rel_path)
            if infos[r.membro].sha256 != hashes[r.membro]:
                raise ErroX09(f"SHA-256 diferente entre a extração e a leitura: {r.membro}")
        # ADENDO 2 (U1 corrigida, dimensoes_fora = excluir): o BMP decodificado que não tem exatamente as dimensões da
        # regra sai do manifesto (e, por isso, do cache de A, dos pares e da extração de B), não fica em extraido/ e é
        # listado no resumo com as dimensões lidas, contado à parte por pessoa. Na regra da especificação a lista é
        # vazia e a diferença é divergência de regra (dimensoes_fora_da_regra). ADENDO 5: a regra aceita uma lista de
        # dimensões (1000×776 e 960×752); só sai o BMP que não tem nenhuma delas, contado por dimensão e por pessoa.
        excl_dim = xd.excluidas_por_dimensao(rotulos, infos, regra)
        fora = {e["membro"] for e in excl_dim}
        if fora:
            xd.marcar_no_inventario(inv, sorted(fora), xd.motivo_fora_das_dimensoes(regra))
        mantidos = [r for r in rotulos if r.membro not in fora]
        exclusoes = xd.resumo_das_exclusoes(regra, excl_conflito, excl_dim)
        extra.update({"exclusoes": exclusoes, "membros_por_motivo": inv.contagem_por_motivo(),
                      "n_extraidos": len(mantidos)})
        # As contagens esperadas são comparadas com o manifesto, depois das exclusões (ADENDO 2, "Ordem").
        div_img = xd.divergencias_das_imagens(mantidos, infos, regra, base.esperado)
        df = xd.montar_manifesto(mantidos, infos, base.chave)
        if df.empty:
            # Leitura conservadora: sem nenhuma imagem depois das exclusões não há base para avaliar. É divergência de
            # regra, como a regra U1 que não seleciona nenhum membro (seção 4.6).
            div_img.append(xd.Divergencia(xd.REGRA, "nenhuma_imagem_depois_das_exclusoes",
                                          "nenhuma imagem legível ficou no manifesto depois das exclusões do adendo 2",
                                          obtido=0, esperado="pelo menos 1"))
        repetidos = xd.hashes_repetidos(df, outras)
        if repetidos:
            div_img.append(xd.Divergencia(xd.REGRA, "hash_em_outra_base", "content_sha256 que aparece em outra base",
                                          obtido=sum(len(v) for v in repetidos.values()), esperado=0,
                                          exemplos=[f"{k}: {', '.join(v[:5])}" for k, v in repetidos.items()]))
        div_contagem += [x for x in div_img if x.tipo == xd.CONTAGEM] + xd.divergencias_de_contagem(df, base.esperado)
        div_regra = [x for x in div_img if x.tipo == xd.REGRA]
        n_imp = _contar_impostores(df) if len(df) else 0
        if n_imp > int(p["pares"]["teto_impostores"]):
            div_regra.append(xd.Divergencia(xd.REGRA, "impostores_acima_do_teto", "total de pares impostores acima do teto",
                                            obtido=n_imp, esperado=f"<= {int(p['pares']['teto_impostores'])}"))
        resumo = xd.resumo_da_base(df, infos, mantidos, inv, regra, exclusoes)
        resumo["n_hash_iguais_a_outra_base"] = int(sum(len(v) for v in repetidos.values()))
        # ADENDO 5: as contagens por dimensão das imagens que ficaram vão também para o marcador (e para a frase do
        # relatório, frase_dimensoes_da_base).
        extra.update({"resumo": {k: v for k, v in resumo.items() if k != "grupos_conteudo_identico"},
                      "por_dimensao": resumo["por_dimensao"]})
        if div_regra:
            _inventario_csv(ex, base, inv, set())
            _gravar_divergencias(ex, base, "bloqueada_regra", div_regra + div_contagem, extra)
            return {"estado": "bloqueada_regra", "divergencias": [x.item for x in div_regra]}
        adendo_contagem = None
        if div_contagem:
            if aceitar_contagens is None:
                _inventario_csv(ex, base, inv, set())
                _gravar_divergencias(ex, base, "parada_contagem", div_contagem, extra)
                return {"estado": "parada_contagem", "divergencias": [x.item for x in div_contagem]}
            # ADENDO 2: o aceite de contagem tem frase própria e vem depois da parada (conferir_aceite_de_contagem).
            adendo_contagem = conferir_aceite_de_contagem(ex, p, aceitar_contagens, base, div_contagem)
        arrays, meta_pares = _pares_e_meta(df, p, base.chave)
        pre = p["preprocessamento"]
        cache = xd.montar_cache([tmp / r for r in df["rel_path"]], int(pre["altura"]), int(pre["largura"]),
                                int(pre["preenchimento"]))
        # ADENDO 2 (U1 corrigida): os BMP fora das dimensões saem da pasta temporária antes do rename para extraido/.
        xd.apagar_da_extracao(tmp, [r.rel_path for r in rotulos if r.membro in fora])
        no_disco = xd.arquivos_extraidos(tmp)
        if no_disco != {r.rel_path for r in mantidos}:
            raise ErroX09(f"a pasta de extração de {base.chave} não tem exatamente as imagens mantidas "
                          f"({len(no_disco)} arquivos, {len(mantidos)} imagens)")
        selecionados_restantes = {l["membro"] for l in inv.linhas if l["motivo"] == "selecionado"}
        if selecionados_restantes != {r.membro for r in mantidos}:
            raise ErroX09(f"o inventário de {base.chave} não marca como extraídas exatamente as imagens mantidas")
        # Tudo calculado: a extração temporária vira a definitiva e as saídas são gravadas.
        if destino_final.exists():
            destino_final.rmdir()
        tmp.rename(destino_final)
        movido = True
    finally:
        # A pasta temporária foi criada por esta execução; se a base parou, ela não fica no disco.
        if not movido:
            xd.remover_pasta_criada(tmp)
    return _gravar_base_preparada(ex, base, df, resumo, inv, arrays, meta_pares, cache, extra, div_contagem,
                                  adendo_contagem)


def _gravar_base_preparada(ex: ExecucaoX09, base: Base, df, resumo: dict, inv: xd.Inventario | None, arrays: dict,
                           meta_pares: dict, cache: np.ndarray, extra: Mapping[str, Any],
                           div_contagem: Sequence[xd.Divergencia], adendo_contagem: str | None) -> dict:
    p = ex.p
    pre = p["preprocessamento"]
    man = ex.resultado(f"manifestos/{base.chave}.csv")
    layout.save_manifest(df, man)
    ex._anotar(man)
    res = ex.json(f"manifestos/{base.chave}_resumo.json", {"base": base.chave, **resumo})
    arqs = [man, res]
    if inv is not None:
        extraidos = {l["membro"] for l in inv.linhas if l["motivo"] == "selecionado"}
        arqs.append(_inventario_csv(ex, base, inv, extraidos))
    meta_pares = {**meta_pares, "bloco": BLOCO, "base": base.chave}
    pares_p = ex.artefato(f"pares/{base.chave}_all.npz")
    layout.save_pairset(pares_p, arrays, meta_pares)
    ex._anotar(pares_p)
    npy = ex.npy(f"cache/{base.chave}_{int(pre['altura'])}x{int(pre['largura'])}_pad{int(pre['preenchimento'])}.npy",
                 cache)
    meta_cache = xd.meta_do_cache(base.chave, cache, df["image_id"].tolist(), ex.sha(man), ex.sha(npy),
                                  int(pre["altura"]), int(pre["largura"]), int(pre["preenchimento"]))
    cj = ex.json(npy.with_suffix(".json").relative_to(ex.dir_artefatos.resolve()).as_posix(), meta_cache, artefato=True)
    arqs += [pares_p, npy, cj]
    conteudo = {"base": base.chave, "estado": "preparada", "derivada_de": base.derivada_de,
                "n_imagens": int(len(df)), "n_pessoas": int(df["subject_id"].nunique()),
                "n_classes": int(df["class_id"].nunique()), "n_genuinos": int(meta_pares["n_genuine"]),
                "n_impostores": int(meta_pares["n_impostor"]),
                "n_genuinos_identicos_excluidos": int(meta_pares["n_genuine_identical_excluded"]),
                "n_impostores_identicos_excluidos": int(meta_pares["n_impostor_identical_excluded"]),
                "manifesto_sha256": ex.sha(man), "pares_sha256": ex.sha(pares_p),
                "pares_conteudo_sha256": layout.pairset_content_sha256(arrays), "cache_sha256": ex.sha(npy),
                "divergencias_de_contagem": [x.como_dict() for x in div_contagem], "adendo_contagem": adendo_contagem,
                **{k: v for k, v in dict(extra).items() if k not in ("resumo",)}}
    ex.marcador(f"preparo/PREPARO_OK_{base.chave}.json", conteudo, arqs)
    return {"estado": "preparada", "n_imagens": int(len(df)), "adendo_contagem": adendo_contagem}


def preparar_s1(ex: ExecucaoX09, base: Base) -> dict:
    """Seção 4.17: cada imagem da CUST-Iris no centro de um quadro h × round(4h/3), em PNG de 8 bits, com manifesto,
    pares e cache próprios (chave ``cust_iris_4x3``)."""
    if ler_marcador(ex, f"preparo/PREPARO_OK_{base.chave}.json") is not None:
        return {"estado": "ja_preparada"}
    mae = ler_marcador(ex, f"preparo/PREPARO_OK_{base.derivada_de}.json")
    if mae is None:
        return {"estado": "nao_executada", "motivo": "a CUST-Iris não foi preparada"}
    import cv2

    df0 = xd.ler_manifesto(ex.entrada(ex.dir_resultados / f"manifestos/{base.derivada_de}.csv"))
    origem = ex.extraido(Base(chave=base.derivada_de, nome="", pasta=base.pasta, arquivo=None, parametros={},
                              regra=None, semente_indice=0))
    final = ex.pasta_externa(base) / "quadro_4x3"
    if not xd.pasta_vazia_ou_ausente(final):
        raise ErroX09(f"{final} tem de estar vazia")
    tmp = ex.pasta_temporaria(ex.pasta_externa(base), ".quadro_4x3_")
    movido = False
    try:
        linhas = []
        for _, r in df0.iterrows():
            cinza = xd.ler_com_imdecode((origem / r["rel_path"]).read_bytes())
            quadro = xd.quadro_4x3(cinza, int(ex.p["preprocessamento"]["preenchimento"]))
            rel = str(Path(r["rel_path"]).with_suffix(".png"))
            sha = xd.gravar_png(tmp / rel, quadro)
            linhas.append({"image_id": layout.make_image_id(base.chave, r["subject_id"], r["eye"],
                                                            str(r["image_id"]).rsplit("/", 1)[1]),
                           "dataset": base.chave, "subject_id": r["subject_id"], "eye": r["eye"],
                           "class_id": layout.make_class_id(base.chave, r["subject_id"], r["eye"]), "rel_path": rel,
                           "width": int(quadro.shape[1]), "height": int(quadro.shape[0]), "content_sha256": sha})
            lido = cv2.imdecode(np.frombuffer((tmp / rel).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if lido is None or not np.array_equal(lido, quadro):
                raise ErroX09(f"S1: o PNG gravado não reproduz o quadro: {rel}")
        import pandas as pd

        df = pd.DataFrame(linhas, columns=layout.MANIFEST_COLUMNS).sort_values("image_id", kind="stable")
        df = df.reset_index(drop=True)
        arrays, meta_pares = _pares_e_meta(df, ex.p, base.chave)
        pre = ex.p["preprocessamento"]
        cache = xd.montar_cache([tmp / r for r in df["rel_path"]], int(pre["altura"]), int(pre["largura"]),
                                int(pre["preenchimento"]))
        if final.exists():
            final.rmdir()
        tmp.rename(final)
        movido = True
    finally:
        if not movido:
            xd.remover_pasta_criada(tmp)
    from collections import Counter

    resumo = {"n_imagens": int(len(df)), "n_pessoas": int(df["subject_id"].nunique()),
              "n_classes": int(df["class_id"].nunique()), "derivada_de": base.derivada_de,
              "tamanhos": dict(Counter(f"{w}x{h}" for w, h in zip(df["width"], df["height"]))),
              "n_ilegiveis": 0, "n_grupos_conteudo_identico": 0, "n_grupos_que_cruzam_classes": 0,
              "n_hash_iguais_a_outra_base": 0, "formatos": {"png": int(len(df))},
              "imagens_por_classe": xd.imagens_por_classe(df)}
    return _gravar_base_preparada(ex, base, df, resumo, None, arrays, meta_pares, cache,
                                  {"derivada_de": base.derivada_de}, [], None)


def etapa_preparo(ex: ExecucaoX09, aceitar_contagens: str | None = None) -> dict:
    p = ex.p
    outras: dict[str, set[str]] = {}
    for rel in p["entradas"]["manifestos_casia"]:
        outras[Path(rel).stem] = _ler_shas_de_manifesto(ex.entrada(rel))
    estados = {}
    bases = bases_de(p)
    for base in bases:
        if base.derivada_de is not None:
            continue
        for outra in bases:
            if outra.chave != base.chave and outra.derivada_de is None:
                m = ex.dir_resultados / f"manifestos/{outra.chave}.csv"
                if m.is_file():
                    outras[outra.chave] = _ler_shas_de_manifesto(ex.entrada(m))
                else:
                    outras.pop(outra.chave, None)
        estados[base.chave] = preparar_base(ex, base, aceitar_contagens, outras)
        log.info("preparo de %s: %s", base.chave, estados[base.chave]["estado"])
    for base in bases:
        if base.derivada_de is not None:
            estados[base.chave] = preparar_s1(ex, base)
    for chave, est in estados.items():
        if est["estado"] == "nao_executada":
            ex.json(f"preparo/NAO_EXECUTADA_{chave}.json", {"base": chave, **est})
    return {"bases": estados}


# ============================================================================
# Etapa controles (seção 5)
# ============================================================================

def _yaml_controles(ex: ExecucaoX09) -> dict:
    return dict(ex.p["controles"])


def controle_r0(ex: ExecucaoX09) -> None:
    c, cfg = _yaml_controles(ex)["r0"], ex.cfg
    fonte = "configs/full.yaml sobre configs/base.yaml (seção 4.2)"
    for k, v in c["preprocess"].items():
        ex.controle(f"R0 preprocess.{k}", int(cfg.preprocess[k]), int(v), fonte=fonte)
    from irisauth.baseline.codes import baseline_setting

    for k in ("openiris_version", "ort_threads", "shard_size", "score_chunk", "score_block"):
        ex.controle(f"R0 baseline.{k}", baseline_setting(cfg, k), c["baseline"][k], fonte=fonte)
    m = dict(baseline_setting(cfg, "matcher"))
    for k, v in c["baseline"]["matcher"].items():
        ex.controle(f"R0 baseline.matcher.{k}", m.get(k), v, fonte=fonte)
    e1 = dict(cfg.e1)
    for k in ("n_boot", "ci_level", "nan_policy"):
        ex.controle(f"R0 e1.{k}", e1.get(k), c["e1"][k], fonte=fonte)
    ex.controle("R0 e1.fmr_targets", [float(x) for x in e1.get("fmr_targets")], [float(x) for x in c["e1"]["fmr_targets"]],
                fonte=fonte)
    ex.controle("R0 train.eval_batch_size", int(cfg.train.get("eval_batch_size")), int(c["train"]["eval_batch_size"]),
                fonte=fonte)
    sem = sementes(ex.p)
    ex.controle("R0 sementes da seção 4.14", sem, [int(s) for s in ex.p["sementes"]["esperadas"]],
                fonte="seção 4.14")
    proib = {int(s) for s in ex.p["sementes"]["proibidas"]}
    from irisauth.metrics.bootstrap import repetition_seeds

    ex.controle("R0 sementes proibidas = 20261215 e repetition_seeds(20261215, 8)", sorted(proib),
                sorted({20261215, *repetition_seeds(20261215, 8)}), fonte="seção 5, R0")
    ex.verdadeiro("R0 nenhuma semente nova coincide com as proibidas", not (set(sem) & proib), fonte="seção 5, R0")


def controle_r1(ex: ExecucaoX09) -> dict:
    """R1: modelos e limiares. Devolve os limiares e as taxas de origem (A e B) já conferidos."""
    p = ex.p
    lim = p["limiares"]
    out: dict[str, Any] = {"a": {}, "b": {"reject": {}, "omit": {}}, "b_linhas": {}}
    for k in p["folds"]:
        k = int(k)
        d = layout.e1_primary_dir(ex.cfg, k)
        meta = json.loads(ex.entrada(d / "model_meta.json").read_text(encoding="utf-8"))
        sha = ex.sha(ex.entrada(d / "model.keras"))
        y = lim["a"][str(k)]
        ex.controle(f"R1 SHA-256 de model.keras = model_sha256, fold {k}", sha, meta.get("model_sha256"),
                    fonte="model_meta.json")
        ex.controle(f"R1 model_sha256 da tabela 4.12, fold {k}", sha, str(y["model_sha256"]), fonte="seção 4.12")
        out["a"][k] = {}
        for chave in p["avaliacao"]["chaves"]:
            ex.controle(f"R1 limiar de A {chave}, fold {k}", float(meta["thresholds"][chave]), float(y[chave]),
                        fonte="seção 4.12")
            det = meta["threshold_details"][chave]
            out["a"][k][chave] = {"limiar": float(meta["thresholds"][chave]), "fmr_origem": float(det["fmr"]),
                                  "fnmr_origem": float(det["fnmr"])}
    caminho = ex.entrada(lim["b_csv"])
    ex.controle("R1 SHA-256 de limiares_b_validacao.csv", ex.sha(caminho), str(lim["b_csv_sha256"]), fonte="seção 4.2")
    linhas = comum.linhas_csv(caminho)
    for pol in ("reject", "omit"):
        for k in p["folds"]:
            k = int(k)
            out["b"][pol][k] = {}
            for chave in p["avaliacao"]["chaves"]:
                sel = [r for r in linhas if r["fold"] == str(k) and r["politica"] == pol and r["chave"] == chave]
                ex.controle(f"R1 linha única de B {pol} {chave}, fold {k}", len(sel), 1, fonte=lim["b_csv"])
                r = sel[0]
                ex.controle(f"R1 limiar de B {pol} {chave}, fold {k}", float(r["limiar"]), float(lim["b"][pol][str(k)][chave]),
                            fonte="seção 4.12")
                com, sem = int(r["impostores_com_escore"]), int(r["impostores_sem_escore"])
                out["b"][pol][k][chave] = {"limiar": float(r["limiar"]), "fmr_origem": float(r["fmr_validacao"]),
                                           "fnmr_origem": float(r["fnmr_validacao"]),
                                           "frac_sem_comparacao_origem": sem / (com + sem) if com + sem else float("nan")}
    return out


def ler_cache_registrado(ex: ExecucaoX09, rel: str) -> tuple[np.ndarray, list[str], dict]:
    npy = ex.entrada(rel)
    meta = json.loads(ex.entrada(Path(npy).with_suffix(".json")).read_text(encoding="utf-8"))
    return np.load(npy), list(meta["image_ids"]), meta


def controle_r2(ex: ExecucaoX09) -> None:
    import cv2

    p, c = ex.p, _yaml_controles(ex)["r2"]
    ex.controle("R2 SHA-256 de interval.csv", ex.sha(ex.entrada(p["entradas"]["manifesto_interval"])),
                p["entradas"]["manifesto_interval_sha256"], fonte="seção 4.2")
    df = layout.load_manifest(ex.cfg, "interval")
    ex.controle("R2 imagens do Interval", int(len(df)), int(c["n_imagens"]), fonte="seção 5, R2")
    caminhos = [layout.image_path(ex.cfg, r) for r in df["rel_path"]]
    larg, alt, sha, iguais = [], [], [], 0
    for cam in caminhos:
        info = xd.ler_imagem(cam)
        larg.append(info.largura)
        alt.append(info.altura)
        sha.append(info.sha256)
        iguais += int(bool(info.leitores_iguais))
    ex.controle("R2 largura do indexador = interval.csv", larg, [int(v) for v in df["width"]], fonte="interval.csv")
    ex.controle("R2 altura do indexador = interval.csv", alt, [int(v) for v in df["height"]], fonte="interval.csv")
    ex.controle("R2 content_sha256 do indexador = interval.csv", sha, [str(v) for v in df["content_sha256"]],
                fonte="interval.csv")
    ex.controle("R2 leitores iguais nas imagens do Interval", iguais, int(len(df)), fonte="seção 4.7")
    ex.controle("R2 SHA-256 do cache do Interval", ex.sha(ex.entrada(p["entradas"]["cache_interval"])),
                p["entradas"]["cache_interval_sha256"], fonte="seção 4.2")
    registrado, ids, meta = ler_cache_registrado(ex, p["entradas"]["cache_interval"])
    ex.controle("R2 ordem do cache = manifesto", ids, [str(v) for v in df["image_id"]], fonte="cache do Interval")
    ex.controle("R2 OpenCV do ambiente = do cache registrado", cv2.__version__, str(c["opencv"]), fonte="seção 5, R2")
    ex.controle("R2 OpenCV do cache registrado", str(meta.get("opencv_version")), str(c["opencv"]), fonte="cache .json")
    pre = p["preprocessamento"]
    novo = xd.montar_cache(caminhos, int(pre["altura"]), int(pre["largura"]), int(pre["preenchimento"]))
    ex.verdadeiro("R2 cache do X09 = cache registrado, byte a byte", bool(np.array_equal(novo, registrado)),
                  fonte=p["entradas"]["cache_interval"])


def controle_r3(ex: ExecucaoX09, pares_interval) -> dict[int, np.ndarray]:
    p, c = ex.p, _yaml_controles(ex)["r3"]
    cache, ids, _ = ler_cache_registrado(ex, p["entradas"]["cache_interval"])
    out = {}
    for k in p["folds"]:
        k = int(k)
        emb, _ = embeddings_de(ex.cfg, k, cache, int(p["extracao_a"]["lote"]), float(p["extracao_a"]["tolerancia_norma"]))
        s = escores_a(emb, ids, pares_interval)
        reg, _ = common.load_scores(ex.entrada(layout.scores_path(ex.cfg, k, "cnn", "interval_all")))
        dif = float(np.max(np.abs(s.astype(np.float64) - np.asarray(reg, dtype=np.float64))))
        ex.controle(f"R3 diferença máxima de escore em CPU, fold {k}", dif, 0.0, float(c["tolerancia_escore"]),
                    fonte="scores_cnn_interval_all.npz")
        g, i = biometric.split_scores(s, pares_interval.label)
        ex.controle(f"R3 EER (reject) em CPU, fold {k}", float(biometric.eer(g, i, "reject")), float(c["eer"][str(k)]),
                    float(c["tolerancia_eer"]), fonte="metricas_por_fold.csv")
        out[k] = s
    return out


def controle_r4(ex: ExecucaoX09, pares_interval) -> np.ndarray:
    from irisauth.baseline.codes import load_codes

    p, c = ex.p, _yaml_controles(ex)["r4"]
    cam = ex.entrada(p["entradas"]["codes_interval"])
    ex.controle("R4 SHA-256 de codes.npz do Interval", ex.sha(cam), p["entradas"]["codes_interval_sha256"],
                fonte="seção 4.2")
    codes = load_codes(cam)
    s = escores_b(ex.cfg, codes, pares_interval)
    for k in p["folds"]:
        reg, _ = common.load_scores(ex.entrada(layout.scores_path(ex.cfg, int(k), "openiris", "interval_all")))
        ex.verdadeiro(f"R4 escores de B = scores_openiris_interval_all.npz (fold {int(k)})",
                      bool(np.array_equal(s, np.asarray(reg, dtype=np.float32), equal_nan=True)),
                      fonte="scores_openiris_interval_all.npz")
    g, i = biometric.split_scores(s, pares_interval.label)
    ex.controle("R4 EER de B com reject", float(biometric.eer(g, i, "reject")), float(c["eer_reject"]), fonte="seção 5, R4")
    ex.controle("R4 EER de B com omit", float(biometric.eer(g, i, "omit")), float(c["eer_omit"]), fonte="seção 5, R4")
    ex.controle("R4 imagens do Interval em codes.npz", int(len(codes)), int(c["n_imagens"]), fonte="seção 5, R4")
    ex.controle("R4 imagens sem template", int(codes.n_failed), int(c["sem_template"]), fonte="seção 5, R4")
    ex.controle("R4 genuínos sem comparação", int(np.isnan(g).sum()), int(c["genuinos_sem_comparacao"]), fonte="seção 5, R4")
    ex.controle("R4 impostores sem comparação", int(np.isnan(i).sum()), int(c["impostores_sem_comparacao"]),
                fonte="seção 5, R4")
    return s


def controle_r5(ex: ExecucaoX09) -> None:
    p, c = ex.p, _yaml_controles(ex)["r5"]
    df = layout.load_manifest(ex.cfg, "interval")
    ex.controle("R5 SHA-256 de interval_all.npz", ex.sha(ex.entrada(p["entradas"]["pares_interval"])),
                p["entradas"]["pares_interval_sha256"], fonte="seção 4.2")
    reg = layout.load_pairs(ex.cfg, "interval_all")
    a, meta = data_pairs.build_pairset(df["image_id"].tolist(), df["subject_id"].tolist(), df["class_id"].tolist(),
                                       max_impostor=int(c["max_impostor"]), seed=int(c["semente"]), name=str(c["nome"]),
                                       content_hashes=df["content_sha256"].tolist())
    ex.controle("R5 pairset_content_sha256 = interval_all.npz", layout.pairset_content_sha256(a),
                layout.pairset_content_sha256(reg), fonte="data/pairs/interval_all.npz")
    ex.controle("R5 genuínos", int(meta["n_genuine"]), int(c["genuinos"]), fonte="seção 5, R5")
    ex.controle("R5 impostores (amostra)", int(meta["n_impostor"]), int(c["impostores"]), fonte="seção 5, R5")
    _, meta2 = data_pairs.build_pairset(df["image_id"].tolist(), df["subject_id"].tolist(), df["class_id"].tolist(),
                                        max_impostor=None, seed=int(c["semente"]), name=str(c["nome"]),
                                        content_hashes=df["content_sha256"].tolist())
    ex.controle("R5 impostores com max_impostor=None", int(meta2["n_impostor"]), int(c["impostores_todos"]),
                fonte="protocolo, seção 4.1")


def script_extrator(ex: ExecucaoX09) -> Path:
    from irisauth.baseline.codes import extract_script

    return extract_script()


def conferir_versoes(ex: ExecucaoX09, info: Mapping[str, Any], onde: str) -> None:
    c = _yaml_controles(ex)["r6"]
    for k, v in c["versoes"].items():
        ex.controle(f"R6 {k} ({onde})", str(info.get(k)), str(v), fonte="codes.npz registrados (seção 5, R6)")
    if "fingerprint" in info:
        ex.controle(f"R6 impressão digital da configuração ({onde})", str(info["fingerprint"]), str(c["impressao_digital"]),
                    fonte="seção 5, R6")


def controle_r6(ex: ExecucaoX09) -> dict:
    p = ex.p
    script = script_extrator(ex)
    ex.controle("R6 SHA-256 do script extrator", comum.sha256_arquivo(script), str(p["entradas"]["extrator_sha256"]),
                fonte="seção 4.2")
    info = info_do_openiris(ex.cfg, script)
    conferir_versoes(ex, info, "processo filho")
    return info


def comando_do_extrator(ex: ExecucaoX09, manifesto: Path, raiz_dados: Path, saida: Path, chave: str,
                        forcar: bool = False) -> list[str]:
    """Seção 4.9: os argumentos de ``build_command`` para o CASIA, com caminhos absolutos. Recusa caminho relativo e
    saída fora das árvores do bloco."""
    from irisauth.baseline.codes import openiris_python

    e = ex.p["extracao_b"]
    log_path = saida.parent / "extract.log"
    for nome, cam in (("--manifest", manifesto), ("--raw-root", raiz_dados), ("--out", saida), ("--log", log_path)):
        if not Path(cam).is_absolute():
            raise EscritaRecusada(f"o extrator só é lançado com caminhos absolutos ({nome} {cam})")
    for cam in (saida, log_path, saida.parent / "failure_report.json", saida.parent / "failures.csv",
                saida.parent / "shards" / "x"):
        if not ex._permitido(cam):
            raise EscritaRecusada(f"o extrator gravaria fora das árvores do bloco: {cam}")
    cmd = [str(openiris_python(ex.cfg)), str(script_extrator(ex)), "--manifest", str(manifesto), "--raw-root",
           str(raiz_dados), "--out", str(saida), "--dataset", chave, "--workers", str(int(ex.workers_b)),
           "--ort-threads", str(int(e["ort_threads"])), "--shard-size", str(int(e["shard_size"])),
           "--expect-version", str(e["expect_version"]), "--log", str(log_path)]
    if forcar:
        cmd.append("--force")
    return cmd


def controle_r7(ex: ExecucaoX09) -> Any:
    """R7, só com a confirmação do autor (``reextracao_de_controle: true``)."""
    from irisauth.baseline.codes import load_codes

    p, c = ex.p, _yaml_controles(ex)["r7"]
    if not p.get("reextracao_de_controle"):
        ex.nao_se_aplica("R7 reextração de controle", FRASE_R7)
        return None
    df = layout.load_manifest(ex.cfg, "interval").iloc[: int(c["n_linhas"])]
    if c.get("primeira") and c.get("ultima"):  # nulos na versão pública
        ex.controle("R7 primeira linha", str(df["image_id"].iloc[0]), str(c["primeira"]), fonte="seção 5, R7")
        ex.controle("R7 última linha", str(df["image_id"].iloc[-1]), str(c["ultima"]), fonte="seção 5, R7")
    man = ex.artefato("controles/r7/manifesto_r7.csv")
    layout.save_manifest(df, man)
    saida = ex.artefato("controles/r7/codes.npz")
    cmd = comando_do_extrator(ex, man, Path(ex.cfg.paths.raw).resolve(), saida, "interval")
    rc = executar_extrator(cmd, ambiente_do_filho(), str(ex.raiz))
    ex.controle("R7 código de saída do extrator", int(rc), 0, fonte="seção 5, R7")
    novo, reg = load_codes(saida), load_codes(ex.entrada(p["entradas"]["codes_interval"]))
    pos = {str(i): j for j, i in enumerate(reg.image_ids)}
    linhas = [pos[str(i)] for i in novo.image_ids]
    ex.verdadeiro("R7 ok igual", bool(np.array_equal(novo.ok, reg.ok[linhas])), fonte="codes.npz do Interval")
    ex.verdadeiro("R7 iris_codes iguais", bool(np.array_equal(novo.iris_codes, reg.iris_codes[linhas])),
                  fonte="codes.npz do Interval")
    ex.verdadeiro("R7 mask_codes iguais", bool(np.array_equal(novo.mask_codes, reg.mask_codes[linhas])),
                  fonte="codes.npz do Interval")
    ex.verdadeiro("R7 error_type igual", [str(x) for x in novo.error_type] == [str(x) for x in reg.error_type[linhas]],
                  fonte="codes.npz do Interval")
    return saida


def controle_r8(ex: ExecucaoX09, pares_interval) -> None:
    p, c = ex.p, _yaml_controles(ex)["r8"]
    S = int(len(pares_interval.subjects))
    ex.controle("R8 pessoas do Interval", S, int(c["n_pessoas"]), fonte="bootstrap.csv")
    M = draw_multiplicities(S, int(p["avaliacao"]["n_boot"]), int(c["semente"]))
    a = {}
    for k in p["folds"]:
        reg, _ = common.load_scores(ex.entrada(layout.scores_path(ex.cfg, int(k), "cnn", "interval_all")))
        a[int(k)] = np.asarray(reg, dtype=np.float32)
    b, _ = common.load_scores(ex.entrada(layout.scores_path(ex.cfg, 0, "openiris", "interval_all")))
    _, agg = bootstrap_pareado(a, np.asarray(b, dtype=np.float32), pares_interval, M, ("eer",), "reject",
                               float(p["avaliacao"]["ci_level"]), int(c["semente"]))
    for grupo in ("a", "b", "diff"):
        e = agg.groups[grupo]["eer"]
        ex.controle(f"R8 agregado {grupo}: estimativa, IC baixo e IC alto", [e.estimate, e.ci_low, e.ci_high],
                    [float(x) for x in c[grupo]], fonte="results/full/e1/csv/bootstrap.csv")


def controle_r9(ex: ExecucaoX09, pares_interval, limiares: Mapping[str, Any]) -> None:
    p, c = ex.p, _yaml_controles(ex)["r9"]
    tol = float(c["tolerancia"])
    for j, k in enumerate(p["folds"]):
        k = int(k)
        reg, _ = common.load_scores(ex.entrada(layout.scores_path(ex.cfg, k, "cnn", "interval_all")))
        s = np.asarray(reg, dtype=np.float32)
        t = float(limiares["a"][k]["fmr_0.001"]["limiar"])
        tx = taxas_no_limiar(s, pares_interval, "reject", t, None)
        g, i = biometric.split_scores(s, pares_interval.label)
        fmr, fnmr = biometric.rates_at_threshold(g, i, t, "reject")
        ex.controle(f"R9 taxas_por_replica com M = 1 = rates_at_threshold (FMR), fold {k}", tx.fmr, float(fmr), tol,
                    fonte="seção 5, R9")
        ex.controle(f"R9 taxas_por_replica com M = 1 = rates_at_threshold (FNMR), fold {k}", tx.fnmr, float(fnmr), tol,
                    fonte="seção 5, R9")
        ex.controle(f"R9 FMR de A no Interval, fold {k}", tx.fmr, float(c["fmr"][j]), tol,
                    fonte="limiares_transferidos.csv (origem c, fmr=0.001)")
        ex.controle(f"R9 FNMR de A no Interval, fold {k}", tx.fnmr, float(c["fnmr"][j]), tol,
                    fonte="limiares_transferidos.csv (origem c, fmr=0.001)")


def controle_r10(ex: ExecucaoX09, limiares: Mapping[str, Any]) -> None:
    p, c = ex.p, _yaml_controles(ex)["r10"]
    tol = float(c["tolerancia"])
    ex.controle("R10 SHA-256 de limiar_a_priori.csv", ex.sha(ex.entrada(p["entradas"]["limiar_a_priori"])),
                str(p["entradas"]["limiar_a_priori_sha256"]), fonte="seção 4.2")
    for j, k in enumerate(p["folds"]):
        k = int(k)
        nome = layout.thousand_pairset_name("test", k)
        ex.entrada(layout.pairs_path(ex.cfg, nome))
        pares = layout.load_pairs(ex.cfg, nome)
        s, _ = common.load_scores(ex.entrada(layout.scores_path(ex.cfg, k, "openiris", nome)))
        s = np.asarray(s, dtype=np.float32)
        for pol_limiar in ("reject", "omit"):
            t = float(limiares["b"][pol_limiar][k]["fmr_0.001"]["limiar"])
            tx = taxas_no_limiar(s, pares, POLITICA_DO_LIMIAR_B[pol_limiar], t, None)
            fonte = "limiar_a_priori.csv (openiris, fmr_0.001)"
            ex.controle(f"R10 B, limiar {pol_limiar}: falsos aceites, fold {k}", tx.falsos_aceites,
                        int(c[pol_limiar]["falsos_aceites"][j]), fonte=fonte)
            ex.controle(f"R10 B, limiar {pol_limiar}: FMR, fold {k}", tx.fmr, float(c[pol_limiar]["fmr"][j]), tol,
                        fonte=fonte)
            ex.controle(f"R10 B, limiar {pol_limiar}: FNMR, fold {k}", tx.fnmr, float(c[pol_limiar]["fnmr"][j]), tol,
                        fonte=fonte)


def etapa_controles(ex: ExecucaoX09) -> dict:
    if ex.oficial:
        marc = ler_marcador(ex, "controles/CONTROLES_OK.json")
        if marc is not None and marc.get("codigo_id") == ex.codigo_id:
            raise ErroX09("a etapa controles já foi aprovada com esta cópia do código")
    controle_r0(ex)
    limiares = controle_r1(ex)
    controle_r2(ex)
    ex.entrada(layout.pairs_path(ex.cfg, "interval_all"))
    pares = layout.load_pairs(ex.cfg, "interval_all")
    r3 = controle_r3(ex, pares)
    r4 = controle_r4(ex, pares)
    controle_r5(ex)
    info = controle_r6(ex)
    r7 = controle_r7(ex)
    controle_r8(ex, pares)
    controle_r9(ex, pares, limiares)
    controle_r10(ex, limiares)
    # Todos passaram: grava as saídas da etapa.
    arqs = []
    for k, s in r3.items():
        arqs.append(ex.npz(f"controles/r3/fold{k}/scores_cnn_interval_all.npz", score=s.astype(np.float32)))
    arqs.append(ex.npz("controles/r4/scores_openiris_interval_all.npz", score=r4.astype(np.float32)))
    if r7 is not None:
        ex._anotar(r7)
        arqs.append(r7)
    linhas = [{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
               for k, v in c.items() if k != "diferenca"} for c in ex.controles]
    cols = ["controle", "obtido", "esperado", "tolerancia", "passou", "fonte"]
    arqs.append(ex.csv("controles.csv", linhas, cols))
    arqs.append(ex.csv(f"controles/controles_{(ex.codigo_id or 'rascunho')[:12]}.csv", linhas, cols))
    arqs.append(ex.json("controles/limiares_conferidos.json", {"limiares": common.to_jsonable(limiares)}))
    ex.marcador("controles/CONTROLES_OK.json", {"openiris": info, "r7_rodou": r7 is not None,
                                                "n_controles": len(ex.controles)}, arqs)
    return {"n_controles": len(ex.controles), "r7": r7 is not None}


# ============================================================================
# Etapa extrair_b (seções 4.9 e 4.15)
# ============================================================================

def marcador_preparo(ex: ExecucaoX09, base: Base) -> dict | None:
    return ler_marcador(ex, f"preparo/PREPARO_OK_{base.chave}.json")


def _codes_conferidos(ex: ExecucaoX09, base: Base, caminho: Path, manifesto) -> Any:
    from irisauth.baseline.codes import load_codes

    codes = load_codes(caminho)
    ex.controle(f"integridade: imagens de codes.npz = manifesto ({base.chave})", [str(i) for i in codes.image_ids],
                [str(i) for i in manifesto["image_id"]], fonte="seção 5, conferências de integridade")
    meta = codes.meta or {}
    versoes = dict(meta.get("versions") or {})
    conferir_versoes(ex, {**versoes, "fingerprint": meta.get("fingerprint")}, f"codes.npz de {base.chave}")
    ex.controle(f"R6 validadores de qualidade ligados ({base.chave})", bool(meta.get("quality_gates")), True,
                fonte="seção 4.9")
    return codes


def extrair_b_base(ex: ExecucaoX09, base: Base, marc_preparo: dict) -> dict:
    rel_ok = f"extrair_b/EXTRAIR_B_OK_{base.chave}.json"
    if ler_marcador(ex, rel_ok) is not None:
        return {"estado": "ja_extraida"}
    man = ex.entrada(ex.dir_resultados / f"manifestos/{base.chave}.csv")
    ex.controle(f"integridade: SHA-256 do manifesto = marcador do preparo ({base.chave})", ex.sha(man),
                marc_preparo["manifesto_sha256"], fonte="PREPARO_OK")
    manifesto = xd.ler_manifesto(man)
    raiz_dados = (ex.extraido(base) if base.derivada_de is None else ex.pasta_externa(base) / "quadro_4x3").resolve()
    saida = ex.artefato(f"openiris/{base.chave}/codes.npz")
    env = ambiente_do_filho()
    tentativas = []
    for forcar in (False, True):
        cmd = comando_do_extrator(ex, man.resolve(), raiz_dados, saida, base.chave, forcar=forcar)
        rc = executar_extrator(cmd, env, str(ex.raiz))
        if rc != 0:
            raise ErroX09(f"o extrator terminou com código {rc} na base {base.chave}")
        codes = _codes_conferidos(ex, base, saida, manifesto)
        kinds = np.asarray([str(x) for x in codes.error_kind])
        ids = [str(i) for i in codes.image_ids]
        leitura = [ids[j] for j in np.flatnonzero((~codes.ok) & (kinds == "leitura"))]
        infra = [ids[j] for j in np.flatnonzero((~codes.ok) & (kinds == "infra"))]
        tentativas.append({"forcar": forcar, "leitura": leitura, "infra": infra, "n_falhas": int(codes.n_failed)})
        if leitura:
            ex.json(f"tentativas/extrair_b_{base.chave}_leitura.json", {"base": base.chave, "tentativas": tentativas})
            conteudo = {"base": base.chave, "estado": "bloqueada_leitura", "n_leitura": len(leitura),
                        "tentativas": tentativas}
            ex.marcador(rel_ok, conteudo, [saida])
            return conteudo
        if not infra:
            break
        ex.json(f"tentativas/extrair_b_{base.chave}_{'segunda' if forcar else 'primeira'}.json",
                {"base": base.chave, "tentativas": tentativas})
    infra_final = tentativas[-1]["infra"]
    estado = "ok"
    repetidas: list[str] = []
    if infra_final:
        repetidas = sorted(set(tentativas[0]["infra"]) & set(infra_final))
        if str(ex.p.get("falha_infra_persistente", "a")) == "a":
            estado = "nao_avaliada_infra"
        else:
            estado = "ok_com_infra"
    arqs = [saida] + [q for q in (saida.parent / "failure_report.json", saida.parent / "failures.csv",
                                  saida.parent / "extract.log") if q.is_file()]
    conteudo = {"base": base.chave, "estado": estado, "tentativas": tentativas, "infra_repetidas": repetidas,
                "n_infra_uniao": len(set(tentativas[0]["infra"]) | set(infra_final)) if infra_final else 0,
                "workers": int(ex.workers_b), "workers_do_plano": int(ex.p["extracao_b"]["workers"]),
                "codes_sha256": ex.sha(saida)}
    ex.marcador(rel_ok, conteudo, arqs)
    return conteudo


def etapa_extrair_b(ex: ExecucaoX09) -> dict:
    exigir_controles(ex)
    estados = {}
    for base in bases_de(ex.p):
        marc = marcador_preparo(ex, base)
        if marc is None:
            estados[base.chave] = {"estado": "sem_preparo"}
            continue
        estados[base.chave] = extrair_b_base(ex, base, marc)
    return {"bases": estados}


# ============================================================================
# Etapa extrair_a (seção 4.8)
# ============================================================================

def cache_da_base(ex: ExecucaoX09, base: Base, marc_preparo: dict) -> tuple[np.ndarray, list[str]]:
    pre = ex.p["preprocessamento"]
    npy = ex.dir_artefatos / f"cache/{base.chave}_{int(pre['altura'])}x{int(pre['largura'])}_pad{int(pre['preenchimento'])}.npy"
    ex.entrada(npy)
    ex.controle(f"integridade: SHA-256 do cache = marcador do preparo ({base.chave})", ex.sha(npy),
                marc_preparo["cache_sha256"], fonte="PREPARO_OK")
    meta = json.loads(ex.entrada(npy.with_suffix(".json")).read_text(encoding="utf-8"))
    return np.load(npy), list(meta["image_ids"])


def etapa_extrair_a(ex: ExecucaoX09) -> dict:
    exigir_controles(ex)
    p = ex.p
    estados = {}
    for base in bases_de(p):
        marc = marcador_preparo(ex, base)
        mb = ler_marcador(ex, f"extrair_b/EXTRAIR_B_OK_{base.chave}.json") if marc is not None else None
        if marc is None or mb is None:
            estados[base.chave] = {"estado": "sem_etapa_anterior"}
            continue
        if mb.get("estado") not in ("ok", "ok_com_infra"):
            estados[base.chave] = {"estado": "nao_avaliada", "motivo": mb.get("estado")}
            continue
        rel_ok = f"extrair_a/EXTRAIR_A_OK_{base.chave}.json"
        if ler_marcador(ex, rel_ok) is not None:
            estados[base.chave] = {"estado": "ja_extraida"}
            continue
        cache, ids = cache_da_base(ex, base, marc)
        man = xd.ler_manifesto(ex.entrada(ex.dir_resultados / f"manifestos/{base.chave}.csv"))
        ex.controle(f"integridade: ordem do cache = manifesto ({base.chave})", ids, [str(i) for i in man["image_id"]],
                    fonte="seção 4.8")
        arqs, metas = [], {}
        for k in p["folds"]:
            k = int(k)
            emb, meta = embeddings_de(ex.cfg, k, cache, int(p["extracao_a"]["lote"]),
                                      float(p["extracao_a"]["tolerancia_norma"]))
            ex.controle(f"integridade: linhas de embeddings = manifesto ({base.chave}, fold {k})", int(emb.shape[0]),
                        int(len(man)), fonte="seção 5, conferências de integridade")
            meta.update({"base": base.chave, "cache_sha256": marc["cache_sha256"], "bloco": BLOCO})
            arqs.append(ex.npz(f"embeddings/fold{k}/embeddings_{base.chave}.npz", image_ids=np.asarray(ids),
                               embeddings=emb, meta=np.asarray(json.dumps(meta, sort_keys=True))))
            metas[k] = meta
        ex.marcador(rel_ok, {"base": base.chave, "estado": "ok", "folds": metas}, arqs)
        estados[base.chave] = {"estado": "ok"}
    return {"bases": estados}


# ============================================================================
# Etapa avaliar (seções 4.11 a 4.16, 6 e 7)
# ============================================================================

@dataclass
class DadosDaBase:
    base: Base
    manifesto: Any
    pares: Any
    codes: Any
    a: dict[int, np.ndarray]
    b: np.ndarray
    M: np.ndarray
    semente: int
    marc_preparo: dict
    marc_b: dict
    marc_a: dict
    extra: dict = field(default_factory=dict)

    @property
    def S(self) -> int:
        return int(len(self.pares.subjects))


def carregar_base(ex: ExecucaoX09, base: Base) -> DadosDaBase | dict:
    """Confere os três marcadores da base e carrega manifesto, pares, códigos e embeddings; calcula os escores."""
    from irisauth.baseline.codes import load_codes

    p = ex.p
    mp = marcador_preparo(ex, base)
    if mp is None:
        return {"estado": "sem_preparo"}
    mb = ler_marcador(ex, f"extrair_b/EXTRAIR_B_OK_{base.chave}.json")
    if mb is None:
        return {"estado": "sem_extrair_b"}
    if mb.get("estado") not in ("ok", "ok_com_infra"):
        return {"estado": mb.get("estado"), "marcador_b": mb}
    ma = ler_marcador(ex, f"extrair_a/EXTRAIR_A_OK_{base.chave}.json")
    if ma is None:
        return {"estado": "sem_extrair_a"}
    man_p = ex.entrada(ex.dir_resultados / f"manifestos/{base.chave}.csv")
    pares_p = ex.entrada(ex.dir_artefatos / f"pares/{base.chave}_all.npz")
    ex.controle(f"integridade: SHA-256 do manifesto ({base.chave})", ex.sha(man_p), mp["manifesto_sha256"],
                fonte="PREPARO_OK")
    ex.controle(f"integridade: SHA-256 dos pares ({base.chave})", ex.sha(pares_p), mp["pares_sha256"], fonte="PREPARO_OK")
    manifesto = xd.ler_manifesto(man_p)
    with np.load(pares_p, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        layout.check_pairset_meta(meta, str(pares_p))
        pares = layout.PairSet(name=f"{base.chave}_all", image_ids=d["image_ids"], idx_a=d["idx_a"], idx_b=d["idx_b"],
                               label=d["label"], subjects=d["subjects"], subj_a=d["subj_a"], subj_b=d["subj_b"],
                               meta=meta)
    ex.controle(f"integridade: imagens dos pares = manifesto ({base.chave})", sorted(str(i) for i in pares.image_ids),
                sorted(str(i) for i in manifesto["image_id"]), fonte="seção 5")
    codes_p = ex.entrada(ex.dir_artefatos / f"openiris/{base.chave}/codes.npz")
    ex.controle(f"integridade: SHA-256 de codes.npz ({base.chave})", ex.sha(codes_p), mb["codes_sha256"],
                fonte="EXTRAIR_B_OK")
    codes = _codes_conferidos(ex, base, codes_p, manifesto)
    a = {}
    for k in p["folds"]:
        k = int(k)
        cam = ex.entrada(ex.dir_artefatos / f"embeddings/fold{k}/embeddings_{base.chave}.npz")
        with np.load(cam, allow_pickle=False) as d:
            ids, emb = [str(i) for i in d["image_ids"]], np.asarray(d["embeddings"], dtype=np.float32)
        ex.controle(f"integridade: linhas de embeddings = manifesto ({base.chave}, fold {k})", ids,
                    [str(i) for i in manifesto["image_id"]], fonte="seção 5")
        s = escores_a(emb, ids, pares)
        ex.controle(f"integridade: escores de A = pares ({base.chave}, fold {k})", int(s.shape[0]), int(pares.n_pairs),
                    fonte="seção 5")
        ex.controle(f"integridade: zero NaN em A ({base.chave}, fold {k})", int(np.isnan(s).sum()), 0, fonte="seção 5")
        tol = float(p["avaliacao"]["tolerancia_escore_a"])
        # DESVIO DA ESPECIFICAÇÃO: a seção 5 pede escores de A em [−1, 1]. O cosseno em float32 de embeddings com norma
        # 1 ± 1e-7 pode passar de 1 por arredondamento; a conferência aceita 1e-6 além dos extremos. Nenhum número muda.
        ex.verdadeiro(f"integridade: escores de A em [−1, 1] ({base.chave}, fold {k})",
                      bool(np.all((s >= -1.0 - tol) & (s <= 1.0 + tol))), fonte="seção 5")
        a[k] = s
    b = escores_b(ex.cfg, codes, pares)
    ex.controle(f"integridade: escores de B = pares ({base.chave})", int(b.shape[0]), int(pares.n_pairs), fonte="seção 5")
    fin = b[np.isfinite(b)]
    ex.verdadeiro(f"integridade: escores de B em [0, 1] ({base.chave})", bool(np.all((fin >= 0) & (fin <= 1))),
                  fonte="seção 5")
    semente = semente_do_indice(p, base.semente_indice)
    M = draw_multiplicities(int(len(pares.subjects)), int(p["avaliacao"]["n_boot"]), semente)
    return DadosDaBase(base=base, manifesto=manifesto, pares=pares, codes=codes, a=a, b=b, M=M, semente=semente,
                       marc_preparo=mp, marc_b=mb, marc_a=ma)


def _matmul_seguro(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produto de matrizes sem os avisos espúrios do BLAS do macOS (como ``bootstrap._matmul``)."""
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("produto de matrizes com resultado não finito")
    return out


def falha_de_b(d: DadosDaBase) -> dict:
    """Seção 4.11 e 4.14: falha por imagem, por pessoa e por classe; pares sem comparação; motivos; réplicas."""
    codes, man, pares = d.codes, d.manifesto, d.pares
    ok = np.asarray(codes.ok, dtype=bool)
    N = int(len(ok))
    pos = {str(s): j for j, s in enumerate(pares.subjects)}
    suj = np.asarray([pos[str(s)] for s in man["subject_id"]], dtype=np.int64)
    f = np.bincount(suj[~ok], minlength=d.S).astype(np.float64)
    n = np.bincount(suj, minlength=d.S).astype(np.float64)
    M = d.M.astype(np.float64)
    num_, den_ = _matmul_seguro(M, f), _matmul_seguro(M, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        rep = num_ / den_
    lo, hi = percentile_ci(rep, 0.95)
    classes = man["class_id"].to_numpy()
    cl_falha = set(classes[~ok])
    por_classe = {}
    for c, o in zip(classes, ok):
        por_classe.setdefault(c, []).append(bool(o))
    g = d.b[pares.label == 1]
    i = d.b[pares.label == 0]
    kinds = [str(x) for x in codes.error_kind]
    motivos: dict[tuple[str, str, str], int] = {}
    for j in np.flatnonzero(~ok):
        chave = (kinds[j], str(codes.error_stage[j]), str(codes.error_type[j]))
        motivos[chave] = motivos.get(chave, 0) + 1
    ordenados = sorted(motivos.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "n_imagens": N, "n_sem_template": int((~ok).sum()), "taxa": float((~ok).sum() / N) if N else float("nan"),
        "ic_baixo": lo, "ic_alto": hi, "degenerado": degenerado(rep), "replicas": rep,
        "n_pessoas_com_falha": int(np.count_nonzero(f > 0)), "n_classes_com_falha": int(len(cl_falha)),
        "n_classes_sem_template": int(sum(1 for v in por_classe.values() if not any(v))),
        "frac_genuinos_sem_comparacao": float(np.mean(np.isnan(g))) if g.size else float("nan"),
        "frac_impostores_sem_comparacao": float(np.mean(np.isnan(i))) if i.size else float("nan"),
        "motivos": [{"origem": k[0], "no": k[1], "tipo": k[2], "n": v, "taxa": v / N} for k, v in ordenados],
    }


def regra_dos_90(b: np.ndarray, label: np.ndarray, frac: float = 0.9) -> tuple[bool, float]:
    """L2: fração das falsas não correspondências de B no limiar de EER (reject) que são pares sem comparação."""
    g, i = biometric.split_scores(b, label)
    det = biometric.eer_details(g, i, "reject")
    t = det.get("threshold")
    if not _finito(t):
        return False, float("nan")
    nan = int(np.isnan(g).sum())
    with np.errstate(invalid="ignore"):
        abaixo = int(np.count_nonzero((~np.isnan(g)) & (g < float(t))))
    fnm = nan + abaixo
    if fnm == 0:
        return False, 0.0
    return bool(nan / fnm > float(frac)), nan / fnm


def avaliar_leituras(ex: ExecucaoX09, d: DadosDaBase) -> dict:
    """Seção 4.11: as três leituras, com bootstrap por pessoa (seção 4.14) e agregado dos cinco modelos (4.13)."""
    av = ex.p["avaliacao"]
    alvos = [float(x) for x in av["fmr_targets"]]
    ci = float(av["ci_level"])
    pares = d.pares
    out: dict[str, Any] = {}
    met_auc = metricas_de(alvos, True)
    met = metricas_de(alvos, False)
    pf, agg = bootstrap_pareado(d.a, d.b, pares, d.M, met_auc, "reject", ci, d.semente)
    out["reject"] = {"por_fold": pf, "agregado": agg}
    g_b, i_b = biometric.split_scores(d.b, pares.label)
    tem_b = bool(np.isfinite(g_b).any() and np.isfinite(i_b).any())
    if tem_b:
        out["omit_b"] = bootstrap_metrics(d.b, pares.label, pares.subj_a, pares.subj_b, metrics=met_auc,
                                          n_boot=int(d.M.shape[0]), seed=d.semente, ci_level=ci, nan_policy="omit",
                                          n_subjects=d.S, multiplicities=d.M)
        a_c, b_c = {}, None
        for k, s in d.a.items():
            a_c[k], b_c = mascarar_em_comum(s, d.b)
        pf_c, agg_c = bootstrap_pareado(a_c, b_c, pares, d.M, met, "omit", ci, d.semente)
        out["pares_em_comum"] = {"por_fold": pf_c, "agregado": agg_c, "a": a_c, "b": b_c,
                                 "G": int(np.isfinite(b_c[pares.label == 1]).sum()),
                                 "I": int(np.isfinite(b_c[pares.label == 0]).sum())}
    else:
        out["omit_b"] = None
        out["pares_em_comum"] = None
    out["regra_90"], out["frac_90"] = regra_dos_90(d.b, pares.label, float(av["regra_dos_90"]))
    return out


def descritivas(score: np.ndarray, label: np.ndarray, politica: str) -> dict:
    from irisauth.experiments.e1_analysis import score_distribution

    g, i = biometric.split_scores(score, label)
    det = biometric.eer_details(g, i, politica)
    dist = score_distribution(g, i)
    return {"eer_low": det["eer_low"], "eer_high": det["eer_high"], "eer_cruzamento": 1.0 if det["crossing"] else 0.0,
            "media_genuinos": dist["genuine_mean"], "media_impostores": dist["impostor_mean"], "dprime": dist["dprime"],
            "n_genuinos": int(g.size), "n_impostores": int(i.size), "n_genuinos_sem_escore": int(np.isnan(g).sum()),
            "n_impostores_sem_escore": int(np.isnan(i).sum())}


def linhas_de_metricas(chave: str, leit: Mapping[str, Any], d: DadosDaBase) -> tuple[list[dict], list[dict], list[dict]]:
    """``metricas_por_modelo.csv``, ``metricas_agregado.csv`` e ``diferencas.csv`` de uma base."""
    por_modelo, agregado, diferencas = [], [], []
    lab = d.pares.label
    for leitura in LEITURAS:
        bloco = leit.get(leitura)
        if bloco is None:
            continue
        if leitura == "omit_b":
            res = bloco
            desc = descritivas(d.b, lab, "omit")
            for m, e in res.estimates.items():
                por_modelo.append(_linha_modelo(chave, leitura, "B", "", m, e, desc))
                agregado.append(_linha_agregado(chave, leitura, "B", m, [e.estimate], e))
            for m in ("eer_low", "eer_high", "eer_cruzamento", "media_genuinos", "media_impostores", "dprime"):
                por_modelo.append(_linha_modelo(chave, leitura, "B", "", m, None, desc, valor=desc[m]))
            continue
        pf, agg = bloco["por_fold"], bloco["agregado"]
        pol = "reject" if leitura == "reject" else "omit"
        sa = d.a if leitura == "reject" else bloco["a"]
        sb = d.b if leitura == "reject" else bloco["b"]
        desc_b = descritivas(sb, lab, pol)
        primeiro = pf[min(pf)]
        for m, e in primeiro.b.items():
            por_modelo.append(_linha_modelo(chave, leitura, "B", "", m, e, desc_b))
            agregado.append(_linha_agregado(chave, leitura, "B", m, [e.estimate], e))
        for m in ("eer_low", "eer_high", "eer_cruzamento", "media_genuinos", "media_impostores", "dprime"):
            por_modelo.append(_linha_modelo(chave, leitura, "B", "", m, None, desc_b, valor=desc_b[m]))
        for k in sorted(pf):
            desc_a = descritivas(sa[k], lab, pol)
            for m, e in pf[k].a.items():
                por_modelo.append(_linha_modelo(chave, leitura, "A", k, m, e, desc_a))
            for m in ("eer_low", "eer_high", "eer_cruzamento", "media_genuinos", "media_impostores", "dprime"):
                por_modelo.append(_linha_modelo(chave, leitura, "A", k, m, None, desc_a, valor=desc_a[m]))
            for m, e in pf[k].diff.items():
                diferencas.append(_linha_dif(chave, leitura, k, m, e))
        for m, e in agg.groups["a"].items():
            agregado.append(_linha_agregado(chave, leitura, "A", m, agg.per_repetition["a"][m], e))
        for m, e in agg.groups["diff"].items():
            diferencas.append(_linha_dif(chave, leitura, "agregado", m, e))
    return por_modelo, agregado, diferencas


def _linha_modelo(chave, leitura, sistema, fold, metrica, e, desc, valor=None) -> dict:
    return {"base": chave, "leitura": leitura, "sistema": sistema, "fold": fold, "metrica": metrica,
            "valor": e.estimate if e is not None else valor, "ic_baixo": e.ci_low if e is not None else None,
            "ic_alto": e.ci_high if e is not None else None, "n_genuinos": desc["n_genuinos"],
            "n_impostores": desc["n_impostores"], "n_genuinos_sem_escore": desc["n_genuinos_sem_escore"],
            "n_impostores_sem_escore": desc["n_impostores_sem_escore"],
            "n_replicas_validas": e.n_valid if e is not None else None}


def _linha_agregado(chave, leitura, sistema, metrica, valores, e) -> dict:
    v = np.asarray(valores, dtype=np.float64)
    return {"base": chave, "leitura": leitura, "sistema": sistema, "metrica": metrica, "media": e.estimate,
            "desvio": float(np.std(v, ddof=1)) if v.size > 1 else None, "minimo": float(v.min()),
            "maximo": float(v.max()), "ic_baixo": e.ci_low, "ic_alto": e.ci_high, "n_modelos": int(v.size)}


def _linha_dif(chave, leitura, escopo, metrica, e) -> dict:
    return {"base": chave, "leitura": leitura, "comparacao": "A − B", "escopo": escopo, "metrica": metrica,
            "estimativa": e.estimate, "ic_baixo": e.ci_low, "ic_alto": e.ci_high,
            "posicao": posicao_l2(e.ci_low, e.ci_high) if metrica == "eer" else posicao_zero(e.ci_low, e.ci_high),
            "n_replicas_validas": e.n_valid}


def limiares_a_priori(ex: ExecucaoX09, d: DadosDaBase, limiares: Mapping[str, Any],
                      replicas: dict | None = None) -> list[dict]:
    """Seção 4.12: A com ``reject``; B com o limiar ``reject`` na política ``reject`` e o ``omit`` na ``omit``.

    ``replicas``, se dado, recebe as 1.000 réplicas de FMR e de FNMR de cada linha (seção 6, ``bootstrap/<chave>.npz``).
    """
    av = ex.p["avaliacao"]
    linhas = []
    lab = d.pares.label
    conv = {"eer": "escore observado", "fmr_0.01": "treino (extremo inferior)", "fmr_0.001": "treino (extremo inferior)"}

    def recalibrado(score, chave, pol):
        g, i = biometric.split_scores(score, lab)
        if chave == "eer":
            return biometric.eer(g, i, pol)
        return biometric.fnmr_at_fmr(g, i, float(chave.split("_", 1)[1]), pol)

    casos = [("A", "reject", "reject")] + [("B", pol, POLITICA_DO_LIMIAR_B[pol]) for pol in ("reject", "omit")]
    for sistema, pol_limiar, pol in casos:
        for chave in av["chaves"]:
            reps_fmr, reps_fnmr, por_fold = [], [], []
            for k in ex.p["folds"]:
                k = int(k)
                score = d.a[k] if sistema == "A" else d.b
                orig = limiares["a"][k][chave] if sistema == "A" else limiares["b"][pol_limiar][k][chave]
                tx = taxas_no_limiar(score, d.pares, pol, float(orig["limiar"]), d.M)
                lo_f, hi_f = percentile_ci(tx.fmr_replicas, float(av["ci_level"]))
                lo_n, hi_n = percentile_ci(tx.fnmr_replicas, float(av["ci_level"]))
                rho = tx.fmr / orig["fmr_origem"] if orig["fmr_origem"] else None
                lin = {"base": d.base.chave, "sistema": sistema, "politica": pol, "fold": k, "chave": chave,
                       "limiar": tx.limiar, "convencao": conv[chave], "fmr_origem": orig["fmr_origem"],
                       "fnmr_origem": orig["fnmr_origem"], "fmr_externa": tx.fmr, "fmr_ic_baixo": lo_f,
                       "fmr_ic_alto": hi_f, "fnmr_externa": tx.fnmr, "fnmr_ic_baixo": lo_n, "fnmr_ic_alto": hi_n,
                       "rho": rho, "faixa_rho": faixa_rho(rho, av["faixas_rho"]),
                       "frac_impostores_sem_comparacao_origem": 0.0 if sistema == "A" else orig["frac_sem_comparacao_origem"],
                       "frac_impostores_sem_comparacao_externa": 0.0 if sistema == "A" else tx.frac_impostores_sem_comparacao,
                       "falsos_aceites": tx.falsos_aceites, "pares_de_pessoas_com_fa": tx.pares_de_pessoas_com_fa,
                       "falsas_nao_correspondencias": tx.falsas_nao_correspondencias,
                       "suporte_baixo": "sim" if (tx.falsos_aceites < int(av["suporte_minimo"]) or
                                                  tx.falsas_nao_correspondencias < int(av["suporte_minimo"])) else "não",
                       "valor_recalibrado": recalibrado(score, chave, pol)}
                linhas.append(lin)
                por_fold.append(lin)
                reps_fmr.append(tx.fmr_replicas)
                reps_fnmr.append(tx.fnmr_replicas)
                if replicas is not None:
                    replicas[f"limiar__{sistema}_{pol}_{chave}_fold{k}__fmr"] = tx.fmr_replicas
                    replicas[f"limiar__{sistema}_{pol}_{chave}_fold{k}__fnmr"] = tx.fnmr_replicas
            mf, mn = np.vstack(reps_fmr).mean(axis=0), np.vstack(reps_fnmr).mean(axis=0)
            if replicas is not None:
                replicas[f"limiar__{sistema}_{pol}_{chave}_media__fmr"] = mf
                replicas[f"limiar__{sistema}_{pol}_{chave}_media__fnmr"] = mn
            for nome, fn in (("minimo", np.min), ("maximo", np.max), ("media", np.mean)):
                vals = {c: float(fn([float(x[c]) for x in por_fold])) for c in ("fmr_externa", "fnmr_externa")}
                rhos = [float(x["rho"]) for x in por_fold if _finito(x["rho"])]
                lin = {"base": d.base.chave, "sistema": sistema, "politica": pol, "fold": nome, "chave": chave,
                       **vals, "rho": float(fn(rhos)) if rhos else None,
                       "valor_recalibrado": float(fn([float(x["valor_recalibrado"]) for x in por_fold]))}
                if nome == "media":
                    lin["fmr_ic_baixo"], lin["fmr_ic_alto"] = percentile_ci(mf, float(av["ci_level"]))
                    lin["fnmr_ic_baixo"], lin["fnmr_ic_alto"] = percentile_ci(mn, float(av["ci_level"]))
                linhas.append(lin)
    return linhas


def suspeita_de_rotulos(ex: ExecucaoX09, d: DadosDaBase) -> list[dict]:
    """Seção 4.16: par de classes de pessoas diferentes com pelo menos 4 pares com escore de B, todos ≥ limiar."""
    cfg_s = ex.p["avaliacao"]["suspeita_rotulo"]
    pares = d.pares
    cls = dict(zip(d.manifesto["image_id"].astype(str), d.manifesto["class_id"].astype(str)))
    nomes, cod = np.unique(np.asarray([cls[str(i)] for i in pares.image_ids], dtype=np.str_), return_inverse=True)
    imp = (pares.label == 0) & np.isfinite(d.b)
    if not imp.any():
        return []
    ca, cb = cod[pares.idx_a[imp]].astype(np.int64), cod[pares.idx_b[imp]].astype(np.int64)
    chave = np.minimum(ca, cb) * len(nomes) + np.maximum(ca, cb)
    ordem = np.argsort(chave, kind="stable")
    chave, s = chave[ordem], d.b[imp][ordem].astype(np.float64)
    unicas, inicio, contagem = np.unique(chave, return_index=True, return_counts=True)
    menores = np.minimum.reduceat(s, inicio)
    out = []
    for u, n, m in zip(unicas, contagem, menores):
        if int(n) >= int(cfg_s["min_pares"]) and float(m) >= float(cfg_s["limiar"]):
            out.append({"base": d.base.chave, "classe_a": str(nomes[u // len(nomes)]),
                        "classe_b": str(nomes[u % len(nomes)]), "n_pares_com_escore": int(n), "menor_escore": float(m),
                        "criterio": f">= {cfg_s['min_pares']} pares, todos >= {cfg_s['limiar']}"})
    return out


def qualidade(nome: str, codes) -> list[dict]:
    out = []
    ok = np.asarray(codes.ok, dtype=bool)
    for campo in CAMPOS_QUALIDADE:
        if campo not in codes.extra:
            continue
        v = np.asarray(codes.extra[campo], dtype=np.float64)[ok]
        v = v[np.isfinite(v)]
        out.append({"base": nome, "campo": campo, "n": int(v.size),
                    "mediana": float(np.median(v)) if v.size else None,
                    "p5": float(np.percentile(v, 5)) if v.size else None,
                    "p95": float(np.percentile(v, 95)) if v.size else None})
    return out


# ----------------------------------------------------------------------------
# ADENDO 5: sensibilidade descritiva da UTIRIS só com as imagens da dimensão da especificação (1000×776)
# ----------------------------------------------------------------------------

SUBCONJUNTO_TODAS = "todas"


def subconjunto_da_dimensao(dim: Sequence[int]) -> str:
    """ADENDO 5: nome do subconjunto da sensibilidade (``so_1000x776``)."""
    return f"so_{xd.chave_da_dimensao(dim)}"


def restringir_a_dimensao(d: DadosDaBase, dim: Sequence[int]) -> DadosDaBase:
    """ADENDO 5 ("os mesmos pares restritos a essas imagens"): a base só com as imagens de ``dim`` (largura, altura do
    manifesto) e só com os pares em que as duas imagens têm ``dim``. Escores, códigos, multiplicidades e semente são os
    da base: nenhum par novo, nenhum escore novo, nenhum sorteio novo.

    Escolha do implementador (o ADENDO 5 não fixa): a matriz de multiplicidades é a da base inteira (seção 4.14, "a
    mesma matriz vale para ... todas as leituras"), com as mesmas posições de pessoa; a pessoa sem imagem de ``dim``
    fica sem par e não pesa em nenhuma réplica.
    """
    man = d.manifesto
    m_img = ((man["width"].astype(int) == int(dim[0])) & (man["height"].astype(int) == int(dim[1]))).to_numpy()
    ids_sub = set(man["image_id"].astype(str)[m_img])
    p = d.pares
    no_sub = np.fromiter((str(i) in ids_sub for i in p.image_ids), dtype=bool, count=len(p.image_ids))
    m_par = no_sub[p.idx_a] & no_sub[p.idx_b]
    pares = layout.PairSet(name=f"{p.name}__{subconjunto_da_dimensao(dim)}", image_ids=p.image_ids,
                           idx_a=p.idx_a[m_par], idx_b=p.idx_b[m_par], label=p.label[m_par], subjects=p.subjects,
                           subj_a=p.subj_a[m_par], subj_b=p.subj_b[m_par],
                           meta={**dict(p.meta), "restrito_a_dimensao": [int(dim[0]), int(dim[1])]})
    c = d.codes
    n = int(len(c.ok))
    if n != len(man):
        raise ErroX09("codes.npz e manifesto com números de linhas diferentes na sensibilidade do adendo 5")
    extra = {k: (np.asarray(v)[m_img] if getattr(v, "shape", ())[:1] == (n,) else v) for k, v in dict(c.extra).items()}
    codes = replace(c, image_ids=c.image_ids[m_img], ok=c.ok[m_img], iris_codes=c.iris_codes[m_img],
                    mask_codes=c.mask_codes[m_img], error=c.error[m_img], error_type=c.error_type[m_img],
                    error_stage=c.error_stage[m_img], error_kind=c.error_kind[m_img], extract_ms=c.extract_ms[m_img],
                    extra=extra)
    return DadosDaBase(base=d.base, manifesto=man[m_img].reset_index(drop=True), pares=pares, codes=codes,
                       a={k: np.asarray(s)[m_par] for k, s in d.a.items()}, b=np.asarray(d.b)[m_par], M=d.M,
                       semente=d.semente, marc_preparo=d.marc_preparo, marc_b=d.marc_b, marc_a=d.marc_a,
                       extra={"restrito_a_dimensao": [int(dim[0]), int(dim[1])]})


def _linhas_da_sensibilidade(chave: str, subconjunto: str, d: DadosDaBase, fb: Mapping[str, Any],
                             leit: Mapping[str, Any], lap: Sequence[Mapping[str, Any]], ponto: str) -> list[dict]:
    """ADENDO 5: linhas de ``sensibilidade_dimensao.csv`` de um subconjunto (as quatro leituras principais)."""
    man = d.manifesto
    comuns = {"base": chave, "subconjunto": subconjunto, "n_imagens": int(len(man)),
              "n_pessoas": int(man["subject_id"].nunique()), "n_classes": int(man["class_id"].nunique()),
              "n_genuinos": int(d.pares.n_genuine), "n_impostores": int(d.pares.n_impostor)}
    out = [{**comuns, "leitura": "falha_b", "sistema": "B", "politica": "", "fold": "", "metrica": "taxa_sem_template",
            "valor": fb["taxa"], "ic_baixo": fb["ic_baixo"], "ic_alto": fb["ic_alto"], "n_replicas_validas": None}]
    for leitura in ("reject", "pares_em_comum"):
        bloco = leit.get(leitura)
        if bloco is None:
            continue
        agg = bloco["agregado"]
        pol = "reject" if leitura == "reject" else "omit"
        for sistema, g in (("A", "a"), ("B", "b"), ("A − B", "diff")):
            e = agg.groups[g]["eer"]
            out.append({**comuns, "leitura": leitura, "sistema": sistema, "politica": pol, "fold": "agregado",
                        "metrica": "eer", "valor": e.estimate, "ic_baixo": e.ci_low, "ic_alto": e.ci_high,
                        "n_replicas_validas": e.n_valid})
    for r in lap:
        if r["chave"] != ponto:
            continue
        for m in ("fmr", "fnmr"):
            out.append({**comuns, "leitura": f"limiar_{ponto}", "sistema": r["sistema"], "politica": r["politica"],
                        "fold": r["fold"], "metrica": m, "valor": r[f"{m}_externa"], "ic_baixo": r.get(f"{m}_ic_baixo"),
                        "ic_alto": r.get(f"{m}_ic_alto"), "n_replicas_validas": None})
    return out


@dataclass
class Sensibilidade:
    """ADENDO 5: resultado da sensibilidade de uma base (``frase`` é ``None`` quando ela não se aplica)."""

    frase: str | None = None
    dimensao: list[int] | None = None
    estado: str = "nao_se_aplica"
    linhas: list[dict] = field(default_factory=list)
    replicas: dict[str, np.ndarray] = field(default_factory=dict)
    resumo: dict | None = None


def sensibilidade_da_dimensao(ex: ExecucaoX09, d: DadosDaBase, fb: Mapping[str, Any], leit: Mapping[str, Any],
                              lap: Sequence[Mapping[str, Any]], limiares: Mapping[str, Any]) -> Sensibilidade:
    """ADENDO 5: as quatro leituras principais da seção 4.11 refeitas só com as imagens da primeira dimensão da regra
    usada no preparo (1000×776 no YAML do bloco), nos mesmos pares restritos a essas imagens. Só se aplica quando a
    regra aceita mais de uma dimensão. Nada aqui troca a leitura principal: as linhas ``todas`` repetem os números
    principais, para a tabela ficar lado a lado, e as frases de L1 a L7 não leem nada desta função."""
    regra = (d.marc_preparo or {}).get("regra") or {}
    if regra.get("tipo") != xd.UTIRIS:
        return Sensibilidade()
    dims = xd.ler_dimensoes(regra.get("dimensoes"))
    dim = None if not dims or len(dims) < 2 else dims[0]
    if dim is None:
        return Sensibilidade()
    outras = list(dims[1:])
    ponto = ex.p["avaliacao"]["ponto_principal"]
    sub = restringir_a_dimensao(d, dim)
    base_sens = Sensibilidade(dimensao=[int(dim[0]), int(dim[1])])
    motivo = None
    if len(sub.manifesto) == 0:
        motivo = "nenhuma_na_dimensao"
    elif len(sub.manifesto) == len(d.manifesto):
        motivo = "todas_na_dimensao"
    elif sub.pares.n_genuine == 0 or sub.pares.n_impostor == 0:
        motivo = "sem_genuino_ou_impostor"
    if motivo is not None:
        base_sens.frase = frase_sensibilidade_dimensao(dim, outras, motivo)
        base_sens.estado = f"nao_calculada: {motivo}"
        return base_sens
    nome = subconjunto_da_dimensao(dim)
    fb_s = falha_de_b(sub)
    leit_s = avaliar_leituras(ex, sub)
    reps_lim: dict[str, np.ndarray] = {}
    lap_s = limiares_a_priori(ex, sub, limiares, reps_lim)
    chave = d.base.chave
    base_sens.linhas = (_linhas_da_sensibilidade(chave, SUBCONJUNTO_TODAS, d, fb, leit, lap, ponto)
                        + _linhas_da_sensibilidade(chave, nome, sub, fb_s, leit_s, lap_s, ponto))
    base_sens.replicas[f"{nome}__falha_b"] = fb_s["replicas"]
    # Seção 6 ("bootstrap/<chave>.npz", as 1.000 réplicas de cada grandeza; conferência por IA de 20/11/2026): também
    # as réplicas de FMR e de FNMR no limiar a priori do ponto principal, por fold e média, que dão os intervalos das
    # linhas de limiar da tabela da sensibilidade (verificação do ajuste ao ADENDO 5, 21/11/2026).
    for nome_r, v in reps_lim.items():
        if f"_{ponto}_" in nome_r:
            base_sens.replicas[f"{nome}__{nome_r}"] = v
    resumo: dict[str, Any] = {"subconjunto": nome, "n_imagens": int(len(sub.manifesto)),
                              "n_pessoas": int(sub.manifesto["subject_id"].nunique()),
                              "n_genuinos": int(sub.pares.n_genuine), "n_impostores": int(sub.pares.n_impostor),
                              "falha_b": [fb_s["taxa"], fb_s["ic_baixo"], fb_s["ic_alto"]]}
    for leitura in ("reject", "pares_em_comum"):
        bloco = leit_s.get(leitura)
        if bloco is None:
            resumo[f"eer_{leitura}"] = None
            continue
        grupos = bloco["agregado"].groups
        resumo[f"eer_{leitura}"] = {g: [grupos[g]["eer"].estimate, grupos[g]["eer"].ci_low, grupos[g]["eer"].ci_high]
                                    for g in ("a", "b", "diff")}
        for g in ("a", "b", "diff"):
            base_sens.replicas[f"{nome}__{leitura}__{g}_agregado__eer"] = grupos[g]["eer"].samples
    base_sens.resumo = resumo
    base_sens.frase = frase_sensibilidade_dimensao(dim, outras)
    base_sens.estado = "calculada"
    return base_sens


def tabela_da_sensibilidade(linhas: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[list[Any]]] | None:
    """ADENDO 5: tabela do relatório com a leitura principal (todas as imagens) ao lado da sensibilidade."""
    subs = [s for s in dict.fromkeys(str(r["subconjunto"]) for r in linhas) if s != SUBCONJUNTO_TODAS]
    if not subs:
        return None
    sub = subs[0]
    rotulo = f"Só {_dimensao_lida(sub[3:])}"
    cab = ["Leitura", "Sistema", "Política", "Todas as imagens", "IC de 95% (todas)", rotulo,
           f"IC de 95% ({rotulo.lower()})"]

    def achar(s, **f):
        sel = [r for r in linhas if r["subconjunto"] == s and all(str(r[k]) == str(v) for k, v in f.items())]
        return sel[0] if sel else None

    corpo: list[list[Any]] = []
    t, s = achar(SUBCONJUNTO_TODAS, leitura="falha_b"), achar(sub, leitura="falha_b")
    for campo, nome in (("n_imagens", "Imagens"), ("n_pessoas", "Pessoas"), ("n_genuinos", "Pares genuínos"),
                        ("n_impostores", "Pares impostores")):
        corpo.append([nome, "", "", inteiro(t[campo]), "", inteiro(s[campo]), ""])
    corpo.append(["Falha de extração de B", "B", "", pct(t["valor"]), ic_tabela(t["ic_baixo"], t["ic_alto"]),
                  pct(s["valor"]), ic_tabela(s["ic_baixo"], s["ic_alto"])])
    for leitura, nome in (("reject", "EER, reject, agregado"), ("pares_em_comum", "EER, pares em comum, agregado")):
        for sistema in ("A", "B", "A − B"):
            t, s = (achar(SUBCONJUNTO_TODAS, leitura=leitura, sistema=sistema),
                    achar(sub, leitura=leitura, sistema=sistema))
            if t is None or s is None:
                continue
            fmt, fic = (pp, ic_pp) if sistema == "A − B" else (pct, ic_pct)
            corpo.append([nome, sistema, t["politica"], fmt(t["valor"]), ic_tabela(t["ic_baixo"], t["ic_alto"], fic),
                          fmt(s["valor"]), ic_tabela(s["ic_baixo"], s["ic_alto"], fic)])
    for r in [x for x in linhas if x["subconjunto"] == SUBCONJUNTO_TODAS and str(x["leitura"]).startswith("limiar_")
              and x["fold"] == "media"]:
        s = achar(sub, leitura=r["leitura"], sistema=r["sistema"], politica=r["politica"], fold="media",
                  metrica=r["metrica"])
        if s is None:
            continue
        corpo.append([f"{r['metrica'].upper()} no limiar a priori (média dos folds)", r["sistema"], r["politica"],
                      pct(r["valor"]), ic_tabela(r["ic_baixo"], r["ic_alto"]), pct(s["valor"]),
                      ic_tabela(s["ic_baixo"], s["ic_alto"])])
    return cab, corpo


def _estado_de_base(ex: ExecucaoX09, base: Base) -> dict:
    """Estado de uma base que não chegou à avaliação, a partir dos registros das etapas anteriores."""
    r = ex.dir_resultados
    if (r / f"preparo/NAO_EXECUTADA_{base.chave}.json").is_file():
        d = json.loads((r / f"preparo/NAO_EXECUTADA_{base.chave}.json").read_text(encoding="utf-8"))
        return {"caso": "nao_executada", "motivo": d.get("motivo")}
    div = r / f"preparo/divergencias_{base.chave}.json"
    if (r / f"preparo/PREPARO_OK_{base.chave}.json").is_file():
        mb = r / f"extrair_b/EXTRAIR_B_OK_{base.chave}.json"
        if mb.is_file():
            m = json.loads(mb.read_text(encoding="utf-8"))
            if m.get("estado") == "nao_avaliada_infra":
                t = m.get("tentativas") or []
                return {"caso": "infra", "n": m.get("n_infra_uniao", 0), "m": len(m.get("infra_repetidas") or [])}
            if m.get("estado") == "bloqueada_leitura":
                return {"caso": "leitura", "n": m.get("n_leitura", 0)}
        return {"caso": "nao_executada", "motivo": "as etapas de extração não terminaram"}
    if div.is_file():
        d = json.loads(div.read_text(encoding="utf-8"))
        itens = [x["item"] for x in d.get("divergencias", [])]
        if d.get("estado") == "bloqueada_regra":
            return {"caso": "regra", "resumo": ", ".join(sorted(set(itens)))}
        return {"caso": "nao_executada", "motivo": "divergência de contagem sem adendo de aceite (" +
                ", ".join(sorted(set(itens))) + ")"}
    if base.derivada_de is not None:
        return {"caso": "nao_executada", "motivo": "a sensibilidade S1 não foi preparada"}
    return {"caso": "nao_executada", "motivo": "a etapa preparo não rodou para esta base"}


def linha_bases(ex: ExecucaoX09, base: Base, d: DadosDaBase | None) -> dict:
    r = ex.dir_resultados
    marc = {}
    if (r / f"preparo/PREPARO_OK_{base.chave}.json").is_file():
        marc = json.loads((r / f"preparo/PREPARO_OK_{base.chave}.json").read_text(encoding="utf-8"))
    elif (r / f"preparo/divergencias_{base.chave}.json").is_file():
        dv = json.loads((r / f"preparo/divergencias_{base.chave}.json").read_text(encoding="utf-8"))
        marc = {**(dv.get("resumo") or {}), "arquivo_sha256": dv.get("arquivo_sha256"),
                "estado": dv.get("estado"), "divergencias_de_contagem": dv.get("divergencias")}
    res_p = r / f"manifestos/{base.chave}_resumo.json"
    res = json.loads(res_p.read_text(encoding="utf-8")) if res_p.is_file() else (marc if marc else {})
    esp = base.esperado
    ipc = res.get("imagens_por_classe") or {}
    divs = marc.get("divergencias_de_contagem") or []
    tem_regra = marc.get("estado") == "bloqueada_regra"
    tamanhos = res.get("tamanhos") or {}
    modal = max(tamanhos, key=tamanhos.get) if tamanhos else ""
    formatos = res.get("formatos") or {}
    return {
        "base": base.chave, "n_imagens": marc.get("n_imagens", res.get("n_imagens")),
        "n_pessoas": marc.get("n_pessoas", res.get("n_pessoas")), "n_classes": marc.get("n_classes", res.get("n_classes")),
        "imagens_por_classe_min": ipc.get("minimo"), "imagens_por_classe_mediana": ipc.get("mediana"),
        "imagens_por_classe_max": ipc.get("maximo"),
        "largura": modal.split("x")[0] if modal else None, "altura": modal.split("x")[1] if modal else None,
        "formato": ";".join(f"{k}:{v}" for k, v in formatos.items()), "n_ilegiveis": res.get("n_ilegiveis"),
        "n_grupos_conteudo_identico": res.get("n_grupos_conteudo_identico"),
        "n_grupos_que_cruzam_classes": res.get("n_grupos_que_cruzam_classes"),
        "n_hash_iguais_a_outra_base": res.get("n_hash_iguais_a_outra_base", 0 if base.derivada_de else None),
        "n_genuinos": marc.get("n_genuinos"), "n_genuinos_identicos_excluidos": marc.get("n_genuinos_identicos_excluidos"),
        "n_impostores": marc.get("n_impostores"),
        "n_impostores_identicos_excluidos": marc.get("n_impostores_identicos_excluidos"),
        "esperado_n_imagens": esp.get("imagens"), "esperado_n_pessoas": esp.get("pessoas"),
        "esperado_n_classes": esp.get("classes"),
        "esperado_imagens_por_classe_min": (esp.get("imagens_por_classe") or [None, None])[0],
        "esperado_imagens_por_classe_max": (esp.get("imagens_por_classe") or [None, None])[1],
        "esperado_largura": (esp.get("dimensoes") or [None, None])[0],
        "esperado_altura": (esp.get("dimensoes") or [None, None])[1],
        "esperado_n_genuinos": esp.get("genuinos"), "esperado_n_impostores": esp.get("impostores"),
        "divergencia": "regra" if tem_regra else ("contagem" if divs else "nenhuma"),
        "adendo": marc.get("adendo_contagem") or marc.get("adendo_da_regra"),
        "sha256_arquivo_baixado": marc.get("arquivo_sha256"), "sha256_manifesto": marc.get("manifesto_sha256"),
        "sha256_pares": marc.get("pares_sha256"), "sessoes": base.parametros.get("sessoes"),
        "licenca": base.parametros.get("licenca"),
    }


COLUNAS = {
    "bases.csv": ["base", "n_imagens", "n_pessoas", "n_classes", "imagens_por_classe_min", "imagens_por_classe_mediana",
                  "imagens_por_classe_max", "largura", "altura", "formato", "n_ilegiveis", "n_grupos_conteudo_identico",
                  "n_grupos_que_cruzam_classes", "n_hash_iguais_a_outra_base", "n_genuinos",
                  "n_genuinos_identicos_excluidos", "n_impostores", "n_impostores_identicos_excluidos",
                  "esperado_n_imagens", "esperado_n_pessoas", "esperado_n_classes", "esperado_imagens_por_classe_min",
                  "esperado_imagens_por_classe_max", "esperado_largura", "esperado_altura", "esperado_n_genuinos",
                  "esperado_n_impostores", "divergencia", "adendo", "sha256_arquivo_baixado", "sha256_manifesto",
                  "sha256_pares", "sessoes", "licenca"],
    "falhas_b.csv": ["base", "n_imagens", "n_sem_template", "taxa", "ic_baixo", "ic_alto", "n_pessoas_com_falha",
                     "n_classes_com_falha", "n_classes_sem_template", "frac_genuinos_sem_comparacao",
                     "frac_impostores_sem_comparacao"],
    "falhas_b_motivos.csv": ["base", "origem", "no", "tipo", "n", "taxa"],
    "metricas_por_modelo.csv": ["base", "leitura", "sistema", "fold", "metrica", "valor", "ic_baixo", "ic_alto",
                                "n_genuinos", "n_impostores", "n_genuinos_sem_escore", "n_impostores_sem_escore",
                                "n_replicas_validas"],
    "metricas_agregado.csv": ["base", "leitura", "sistema", "metrica", "media", "desvio", "minimo", "maximo", "ic_baixo",
                              "ic_alto", "n_modelos"],
    "diferencas.csv": ["base", "leitura", "comparacao", "escopo", "metrica", "estimativa", "ic_baixo", "ic_alto",
                       "posicao", "n_replicas_validas"],
    "limiar_a_priori.csv": ["base", "sistema", "politica", "fold", "chave", "limiar", "convencao", "fmr_origem",
                            "fnmr_origem", "fmr_externa", "fmr_ic_baixo", "fmr_ic_alto", "fnmr_externa", "fnmr_ic_baixo",
                            "fnmr_ic_alto", "rho", "faixa_rho", "frac_impostores_sem_comparacao_origem",
                            "frac_impostores_sem_comparacao_externa", "falsos_aceites", "pares_de_pessoas_com_fa",
                            "falsas_nao_correspondencias", "suporte_baixo", "valor_recalibrado"],
    "relacao_com_o_thousand.csv": ["base", "leitura", "a_menos_b_thousand", "thousand_ic_baixo", "thousand_ic_alto",
                                   "a_menos_b_externa", "externa_ic_baixo", "externa_ic_alto", "relacao", "sistema",
                                   "eer_thousand_publicada", "eer_externa", "diferenca_pp"],
    "qualidade_openiris.csv": ["base", "campo", "n", "mediana", "p5", "p95"],
    "suspeita_rotulos.csv": ["base", "classe_a", "classe_b", "n_pares_com_escore", "menor_escore", "criterio"],
    # ADENDO 5: tabela própria da sensibilidade descritiva (só as imagens de 1000×776 na UTIRIS); as linhas
    # "todas" repetem os números da leitura principal, lado a lado.
    "sensibilidade_dimensao.csv": ["base", "subconjunto", "n_imagens", "n_pessoas", "n_classes", "n_genuinos",
                                   "n_impostores", "leitura", "sistema", "politica", "fold", "metrica", "valor",
                                   "ic_baixo", "ic_alto", "n_replicas_validas"],
}


def conferir_thousand(ex: ExecucaoX09) -> None:
    """Os valores do Thousand da regra L3b vêm sem arredondamento de ``nao_inferioridade.csv``; confere com o YAML."""
    cam = ex.entrada(Path(ex.cfg.paths.results) / "e1" / "csv" / "nao_inferioridade.csv")
    linhas = comum.linhas_csv(cam)
    for analise, chave in (("common", "thousand_comum"), ("independent", "thousand_reject")):
        sel = [r for r in linhas if r["scope"] == "aggregate" and r["analysis"] == analise]
        ex.controle(f"integridade: linha aggregate {analise} de nao_inferioridade.csv", len(sel), 1, fonte=str(cam))
        r, y = sel[0], ex.p["leitura"][chave]
        ex.controle(f"integridade: Thousand {analise}",
                    [float(r["diff_pp"]), float(r["ci_low_pp"]), float(r["ci_high_pp"]), float(r["eer_a"]),
                     float(r["eer_b"])],
                    [float(y["a_menos_b_pp"]), *[float(v) for v in y["ic_pp"]], float(y["eer_a"]), float(y["eer_b"])],
                    fonte="seção 7, L3b")


def linhas_relacao(ex: ExecucaoX09, d: DadosDaBase, leit: Mapping[str, Any]) -> list[dict]:
    out = []
    for leitura, chave in (("reject", "thousand_reject"), ("pares_em_comum", "thousand_comum")):
        bloco = leit.get(leitura)
        y = ex.p["leitura"][chave]
        if bloco is None:
            continue
        agg = bloco["agregado"]
        e = agg.groups["diff"]["eer"]
        lo_pp, hi_pp = 100 * e.ci_low, 100 * e.ci_high
        rel = relacao_com_thousand(lo_pp, hi_pp, y["ic_pp"])
        for sistema, th, ext in (("A", y["eer_a"], agg.groups["a"]["eer"].estimate),
                                 ("B", y["eer_b"], agg.groups["b"]["eer"].estimate)):
            out.append({"base": d.base.chave, "leitura": leitura, "a_menos_b_thousand": float(y["a_menos_b_pp"]),
                        "thousand_ic_baixo": float(y["ic_pp"][0]), "thousand_ic_alto": float(y["ic_pp"][1]),
                        "a_menos_b_externa": 100 * e.estimate, "externa_ic_baixo": lo_pp, "externa_ic_alto": hi_pp,
                        "relacao": rel, "sistema": sistema, "eer_thousand_publicada": float(th),
                        "eer_externa": float(ext), "diferenca_pp": 100 * (float(ext) - float(th))})
    return out


def _sem_cruzamento(a: Mapping[int, np.ndarray], b: np.ndarray, label: np.ndarray, politica: str) -> list[str]:
    """Sistemas (``A, Fold k`` e ``B``) cujas curvas de FMR e FNMR não se cruzam na leitura."""
    out = []
    for k in sorted(a):
        g, i = biometric.split_scores(a[k], label)
        if not biometric.eer_details(g, i, politica)["crossing"]:
            out.append(f"A ({rotulo_fold(k)})")
    g, i = biometric.split_scores(b, label)
    if np.isfinite(g).any() and np.isfinite(i).any() and not biometric.eer_details(g, i, politica)["crossing"]:
        out.append("B")
    return out


def rotulo_fold(k: int) -> str:
    return f"Fold {int(k) + 1}"


def frases_da_base(ex: ExecucaoX09, d: DadosDaBase, fb: dict, leit: dict, lap: list[dict], susp: list[dict]) -> dict:
    """As frases L1 a L6 de uma base (seção 7)."""
    p, av = ex.p, ex.p["avaliacao"]
    nome = d.base.nome
    minimo, n_boot, delta = int(av["replicas_validas_minimas"]), int(av["n_boot"]), float(av["delta_pp"]) / 100.0
    cortes = (int(p["leitura"]["corte_l1"]["interval"][0]) / int(p["leitura"]["corte_l1"]["interval"][1]),
              int(p["leitura"]["corte_l1"]["thousand"][0]) / int(p["leitura"]["corte_l1"]["thousand"][1]))
    mot = fb["motivos"][0] if fb["motivos"] else {}
    tam = d.manifesto.groupby(["width", "height"]).size()
    w, h = (tam.idxmax() if len(tam) else (None, None))
    # ADENDO 5: todas as dimensões do manifesto, da mais frequente para a menos (UTIRIS: 1000×776 e 960×752).
    tamanhos = [(int(k[0]), int(k[1])) for k, _ in sorted(tam.items(), key=lambda kv: (-int(kv[1]), kv[0]))]
    out: dict[str, Any] = {}
    out["L1"] = frase_l1(nome, fb["n_sem_template"], fb["n_imagens"], fb["taxa"], fb["ic_baixo"], fb["ic_alto"],
                         fb["degenerado"], fb["frac_genuinos_sem_comparacao"], fb["frac_impostores_sem_comparacao"],
                         mot.get("tipo"), mot.get("no"), mot.get("n"), w, h, cortes, tamanhos=tamanhos)
    rej = leit["reject"]["agregado"]
    a_e, b_e, x_e = rej.groups["a"]["eer"], rej.groups["b"]["eer"], rej.groups["diff"]["eer"]
    across = rej.across["a"]["eer"]
    out["L2"] = frase_l2(across["mean"], across["min"], across["max"], across["std"], b_e.estimate, b_e.ci_low,
                         b_e.ci_high, x_e.estimate, x_e.ci_low, x_e.ci_high, leit["regra_90"], x_e.n_valid, minimo,
                         n_boot, delta, b_degenerado=degenerado(b_e.samples), x_degenerado=degenerado(x_e.samples))
    sem_cruz = _sem_cruzamento(d.a, d.b, d.pares.label, "reject")
    aviso = frase_sem_cruzamento(sem_cruz, "reject")
    if aviso:
        out["L2"].insert(len(out["L2"]) - 1, aviso)
    out["posicao_l2"] = posicao_l2(x_e.ci_low, x_e.ci_high, delta)
    out["frase_posicao_l2"] = frase_posicao(out["posicao_l2"], "l2", x_e.n_valid, minimo, n_boot)
    com = leit.get("pares_em_comum")
    if com is None:
        out["L3a"] = ["não calculada: B não comparou nenhum par"]
        out["L3b"] = ["não calculada: B não comparou nenhum par"]
        out["frase_posicao_l3a"] = "não calculada: B não comparou nenhum par"
    else:
        agg = com["agregado"]
        ac, bc, xc = agg.groups["a"]["eer"], agg.groups["b"]["eer"], agg.groups["diff"]["eer"]
        out["L3a"] = frase_l3a(com["G"], com["I"], ac.estimate, bc.estimate, xc.estimate, xc.ci_low, xc.ci_high,
                               xc.n_valid, minimo, n_boot, delta, x_degenerado=degenerado(xc.samples))
        out["frase_posicao_l3a"] = out["L3a"][-1]
        aviso = frase_sem_cruzamento(_sem_cruzamento(com["a"], com["b"], d.pares.label, "omit"), "pares em comum")
        if aviso:
            out["L3a"].append(aviso)
        out["L3b"] = frase_l3b(100 * xc.ci_low, 100 * xc.ci_high, ac.estimate, bc.estimate, p["leitura"]["thousand_comum"],
                               xc.n_valid, minimo, n_boot)
    principal = av["ponto_principal"]

    def sel(sistema, pol):
        return sorted([r for r in lap if r["sistema"] == sistema and r["politica"] == pol and r["chave"] == principal
                       and isinstance(r["fold"], int)], key=lambda r: r["fold"])

    la, lbr, lbo = sel("A", "reject"), sel("B", "reject"), sel("B", "omit")
    faixas = av["faixas_rho"]
    # Leitura de {y} para A: o agregado dos cinco modelos (média, seção 4.13); para B o valor é um só.
    y_a = float(np.mean([r["valor_recalibrado"] for r in la]))
    out["L4_A"] = frase_l4("A", nome, [r["fmr_externa"] for r in la], [r["fnmr_externa"] for r in la], y_a,
                           [r["rho"] for r in la], any(r["suporte_baixo"] == "sim" for r in la), False, None, faixas)
    linhas_b = comum.linhas_csv(ex.entrada(p["limiares"]["b_csv"]))
    q = [int(r["impostores_sem_escore"]) / (int(r["impostores_com_escore"]) + int(r["impostores_sem_escore"]))
         for r in linhas_b if r["politica"] == "reject"]
    omit = {"fmr": [r["fmr_externa"] for r in lbo], "fnmr": [r["fnmr_externa"] for r in lbo],
            "rhos": [r["rho"] for r in lbo], "q": lbr[0]["frac_impostores_sem_comparacao_externa"],
            "q_origem": (min(q), max(q))}
    out["L4_B"] = frase_l4("B", nome, [r["fmr_externa"] for r in lbr], [r["fnmr_externa"] for r in lbr],
                           float(lbr[0]["valor_recalibrado"]), [r["rho"] for r in lbr],
                           any(r["suporte_baixo"] == "sim" for r in lbr), True, omit, faixas)
    baixo = [s for s, ls in (("A", la), ("B", lbr + lbo)) if any(r["suporte_baixo"] == "sim" for r in ls)]
    a_ok = na_ordem_do_alvo([r["rho"] for r in la], faixas)
    b_ok = na_ordem_do_alvo([r["rho"] for r in lbr], faixas) and na_ordem_do_alvo([r["rho"] for r in lbo], faixas)
    out["L4_base"] = frase_l4_base(a_ok, b_ok, baixo)
    # L5: secundárias.
    l5 = []
    for alvo, rotulo in ((0.01, "1%"), (0.001, "0,1%")):
        m = fnmr_at_fmr_name(alvo)
        l5.append(frase_l5_fnmr(rotulo, rej.groups["a"][m].estimate, rej.groups["b"][m].estimate,
                                rej.groups["diff"][m].estimate, rej.groups["diff"][m].ci_low,
                                rej.groups["diff"][m].ci_high))
    ob = leit.get("omit_b")
    auc_a = rej.groups["a"]["auc"]
    b_omit_auc = ob["auc"] if ob is not None else None
    l5.append(frase_l5_auc(auc_a.estimate, auc_a.ci_low, auc_a.ci_high, rej.groups["b"]["auc"].estimate,
                           b_omit_auc.estimate if b_omit_auc else float("nan"),
                           b_omit_auc.ci_low if b_omit_auc else float("nan"),
                           b_omit_auc.ci_high if b_omit_auc else float("nan")))
    l5.append(FRASE_DISPERSAO)
    for leitura in ("reject", "pares_em_comum"):
        bloco = leit.get(leitura)
        if bloco is None:
            continue
        s = frase_l5_sinal([bloco["por_fold"][k].diff["eer"].estimate for k in sorted(bloco["por_fold"])])
        if s:
            l5.append(s)
            break
    for sistema, lo_auc, de_b in (("A", auc_a.ci_low, False),
                                  ("B", b_omit_auc.ci_low if b_omit_auc else float("nan"), True)):
        s = frase_l5_acaso(sistema, lo_auc, de_b)
        if s:
            l5.append(s)
    out["L5"] = l5
    out["L6"] = frase_l6(len(susp))
    # ADENDO 2: frase fixa das imagens da UTIRIS que ficaram fora pelas regras corrigidas (None nas outras bases).
    out["exclusoes"] = frase_exclusoes_da_base(d.marc_preparo)
    # ADENDO 5: quantas imagens de cada dimensão entraram na base (None nas outras bases).
    out["dimensoes"] = frase_dimensoes_da_base(d.marc_preparo)
    return out


def _figuras(ex: ExecucaoX09, dados: Mapping[str, DadosDaBase], lap: list[dict]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arqs = []
    for chave, d in dados.items():
        fig, ax = plt.subplots(figsize=(6, 5))
        lab = d.pares.label
        for k, s in sorted(d.a.items()):
            g, i = biometric.split_scores(s, lab)
            pt = biometric.det_points(g, i, "reject", max_points=2000)
            ax.plot(np.clip(pt["fmr"], 1e-7, 1), np.clip(pt["fnmr"], 1e-7, 1), lw=1, label=f"A, Fold {k + 1}")
        g, i = biometric.split_scores(d.b, lab)
        for pol, est in (("reject", "-"), ("omit", "--")):
            if pol == "omit" and not (np.isfinite(g).any() and np.isfinite(i).any()):
                continue
            pt = biometric.det_points(g, i, pol, max_points=2000)
            ax.plot(np.clip(pt["fmr"], 1e-7, 1), np.clip(pt["fnmr"], 1e-7, 1), "k" + est, lw=1.5, label=f"B, {pol}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("FMR")
        ax.set_ylabel("FNMR")
        ax.legend(fontsize=7)
        ax.set_title(ex.legenda(f"DET, {d.base.nome}"), fontsize=8)
        arqs.append(ex.figura(fig, f"fig_det_{chave}.png"))
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    sel = [r for r in lap if r["chave"] == ex.p["avaliacao"]["ponto_principal"] and isinstance(r["fold"], int)]
    rot = [f"{r['base']}\n{r['sistema']} {r['politica']}\nF{r['fold'] + 1}" for r in sel]
    ax.scatter(range(len(sel)), [max(float(r["fmr_externa"]), 1e-7) for r in sel], s=12)
    ax.axhline(0.001, color="k", ls="--", lw=1, label="alvo (0,1%)")
    ax.set_yscale("log")
    ax.set_xticks(range(len(sel)))
    ax.set_xticklabels(rot, fontsize=4, rotation=90)
    ax.set_ylabel("FMR observada no limiar a priori")
    ax.legend(fontsize=7)
    ax.set_title(ex.legenda("FMR no limiar de validação do Thousand para FMR de 0,1%"), fontsize=8)
    arqs.append(ex.figura(fig, "fig_limiar_a_priori.png"))
    plt.close(fig)
    pub = ex.p["leitura"]["eer_publicadas"]
    nomes = ["Thousand", "Interval", "Lamp"] + [d.base.nome for d in dados.values()]
    va = [pub["thousand"]["a"], pub["interval"]["a"], pub["lamp"]["a"]]
    vb = [pub["thousand"]["b"], pub["interval"]["b"], pub["lamp"]["b"]]
    for d in dados.values():
        g = d.extra.get("eer_reject", {})
        va.append(g.get("a", float("nan")))
        vb.append(g.get("b", float("nan")))
    x = np.arange(len(nomes))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, 100 * np.asarray(va, dtype=float), 0.4, label="A (média dos cinco modelos)")
    ax.bar(x + 0.2, 100 * np.asarray(vb, dtype=float), 0.4, label="B (reject)")
    ax.set_xticks(x)
    ax.set_xticklabels(nomes, fontsize=7)
    ax.set_ylabel("EER (%)")
    ax.legend(fontsize=7)
    ax.set_title(ex.legenda("EER por base: publicados (CASIA) e bases externas"), fontsize=8)
    arqs.append(ex.figura(fig, "fig_eer_por_base.png"))
    plt.close(fig)
    return arqs


def etapa_avaliar(ex: ExecucaoX09) -> dict:
    exigir_controles(ex)
    if ex.oficial and ler_marcador(ex, "avaliar/AVALIAR_OK.json") is not None:
        raise ErroX09("a etapa avaliar já foi concluída")
    p = ex.p
    if p.get("sistemas_adicionais"):
        raise ErroX09("a inclusão de sistemas do X03, X07 ou X08 (seção 4.10) exige código próprio e adendo; este "
                      "código não inclui nenhum")
    limiares_marc = json.loads(ex.entrada(ex.dir_resultados / "controles/limiares_conferidos.json")
                               .read_text(encoding="utf-8"))["limiares"]
    limiares = {"a": {int(k): v for k, v in limiares_marc["a"].items()},
                "b": {pol: {int(k): v for k, v in d.items()} for pol, d in limiares_marc["b"].items()}}
    conferir_thousand(ex)
    bases = bases_de(p)
    dados: dict[str, DadosDaBase] = {}
    estados: dict[str, dict] = {}
    for base in bases:
        r = carregar_base(ex, base)
        if isinstance(r, DadosDaBase):
            dados[base.chave] = r
        else:
            estados[base.chave] = {**_estado_de_base(ex, base), "etapa": r.get("estado")}
    tab: dict[str, list[dict]] = {k: [] for k in COLUNAS}
    frases: dict[str, dict] = {}
    boot: dict[str, np.ndarray] = {}
    principais: dict[str, dict] = {}
    for chave, d in dados.items():
        fb = falha_de_b(d)
        tab["falhas_b.csv"].append({"base": chave, **{c: fb[c] for c in COLUNAS["falhas_b.csv"] if c != "base"}})
        tab["falhas_b_motivos.csv"] += [{"base": chave, **m} for m in fb["motivos"]]
        leit = avaliar_leituras(ex, d)
        pm, ag, df_ = linhas_de_metricas(chave, leit, d)
        tab["metricas_por_modelo.csv"] += pm
        tab["metricas_agregado.csv"] += ag
        tab["diferencas.csv"] += df_
        reps_limiar: dict[str, np.ndarray] = {}
        lap = limiares_a_priori(ex, d, limiares, reps_limiar)
        tab["limiar_a_priori.csv"] += lap
        tab["relacao_com_o_thousand.csv"] += linhas_relacao(ex, d, leit)
        tab["qualidade_openiris.csv"] += qualidade(chave, d.codes)
        susp = suspeita_de_rotulos(ex, d)
        tab["suspeita_rotulos.csv"] += susp
        frases[chave] = frases_da_base(ex, d, fb, leit, lap, susp)
        # ADENDO 5: sensibilidade descritiva só com as imagens de 1000×776 (UTIRIS); não muda nenhuma frase de L1 a L7.
        sens = sensibilidade_da_dimensao(ex, d, fb, leit, lap, limiares)
        frases[chave]["sensibilidade_dimensao"] = sens.frase
        tab["sensibilidade_dimensao.csv"] += sens.linhas
        for nome_r, v in sens.replicas.items():
            boot[f"{chave}__{nome_r}"] = v
        rej = leit["reject"]["agregado"]
        d.extra["eer_reject"] = {"a": rej.groups["a"]["eer"].estimate, "b": rej.groups["b"]["eer"].estimate}
        d.extra["sensibilidade_dimensao"] = sens
        boot[f"{chave}__falha_b"] = fb["replicas"]
        # Seção 6: bootstrap/<chave>.npz guarda as 1.000 réplicas de cada grandeza, também as das taxas no limiar a priori.
        for nome_r, v in reps_limiar.items():
            boot[f"{chave}__{nome_r}"] = v
        for leitura in LEITURAS:
            bl = leit.get(leitura)
            if bl is None:
                continue
            if leitura == "omit_b":
                for m, e in bl.estimates.items():
                    boot[f"{chave}__omit_b__B__{m}"] = e.samples
                continue
            for k, r in bl["por_fold"].items():
                for g in ("a", "diff"):
                    for m, e in getattr(r, g).items():
                        boot[f"{chave}__{leitura}__{g}_fold{k}__{m}"] = e.samples
            for g, ests in bl["agregado"].groups.items():
                for m, e in ests.items():
                    boot[f"{chave}__{leitura}__{g}_agregado__{m}"] = e.samples
        principais[chave] = {
            "falha_b": {k: fb[k] for k in ("n_sem_template", "n_imagens", "taxa", "ic_baixo", "ic_alto")},
            "eer_reject": {g: [e.estimate, e.ci_low, e.ci_high] for g, e in
                           ((g, rej.groups[g]["eer"]) for g in ("a", "b", "diff"))},
            "eer_pares_em_comum": ({g: [e.estimate, e.ci_low, e.ci_high] for g, e in
                                    ((g, leit["pares_em_comum"]["agregado"].groups[g]["eer"]) for g in ("a", "b", "diff"))}
                                   if leit.get("pares_em_comum") else None),
            "regra_90": leit["regra_90"], "frac_90": leit["frac_90"],
            "posicao_l2": frases[chave]["posicao_l2"],
            # ADENDO 5: sensibilidade descritiva (None fora da UTIRIS com mais de uma dimensão aceita).
            "sensibilidade_dimensao": (None if sens.dimensao is None else
                                       {"dimensao": sens.dimensao, "estado": sens.estado, **(sens.resumo or {})}),
        }
    q_casia = []
    for nome, rel in dict(p["entradas"]["codes_qualidade"]).items():
        from irisauth.baseline.codes import load_codes

        q_casia += qualidade(nome, load_codes(ex.entrada(rel)))
    tab["qualidade_openiris.csv"] += q_casia
    bases_txt = [linha_bases(ex, b, dados.get(b.chave)) for b in bases]
    tab["bases.csv"] = bases_txt
    # Tudo calculado: gravação.
    arqs = []
    for nome, cols in COLUNAS.items():
        arqs.append(ex.csv(nome, tab[nome], cols))
    for chave in dados:
        arqs.append(ex.npz(f"bootstrap/{chave}.npz", **{k: np.asarray(v) for k, v in boot.items()
                                                       if k.startswith(chave + "__")}))
        arqs.append(ex.npz(f"escores/scores_openiris_{chave}_all.npz", score=dados[chave].b.astype(np.float32)))
        for k, s in dados[chave].a.items():
            arqs.append(ex.npz(f"escores/fold{k}/scores_cnn_{chave}_all.npz", score=s.astype(np.float32)))
    arqs += _figuras(ex, dados, tab["limiar_a_priori.csv"])
    principais_bases = [b for b in bases if b.derivada_de is None]
    frases_gerais = _frases_gerais(ex, principais_bases, dados, frases, estados)
    n_intervalos = sum(1 for nome in ("metricas_por_modelo.csv", "metricas_agregado.csv", "diferencas.csv",
                                      "limiar_a_priori.csv", "falhas_b.csv")
                       for r in tab[nome] if _finito(r.get("ic_baixo", r.get("fmr_ic_baixo"))))
    n_intervalos += sum(1 for r in tab["limiar_a_priori.csv"] if _finito(r.get("fnmr_ic_baixo")))
    # ADENDO 5: os intervalos novos da sensibilidade (as linhas "todas" repetem intervalos já contados).
    n_intervalos += sum(1 for r in tab["sensibilidade_dimensao.csv"]
                        if r["subconjunto"] != SUBCONJUNTO_TODAS and _finito(r.get("ic_baixo")))
    resumo = {"parametros_efetivos": {k: p[k] for k in ("avaliacao", "pares", "extracao_b", "extracao_a",
                                                         "sensibilidade_quadro_4x3", "reextracao_de_controle",
                                                         "falha_infra_persistente")},
              "sementes": {b.chave: semente_do_indice(p, b.semente_indice) for b in bases},
              "contagens": {r["base"]: {k: r[k] for k in ("n_imagens", "n_pessoas", "n_classes", "n_genuinos",
                                                          "n_impostores")} for r in bases_txt},
              "n_intervalos": int(n_intervalos), "frases": {**frases, "gerais": frases_gerais},
              "numeros_principais": principais, "estados": estados,
              "codigo_por_base": _codigos_por_base(ex, bases)}
    arqs.append(ex.json("resumo.json", resumo))
    corpo = montar_relatorio(ex, bases, dados, frases, frases_gerais, tab, estados, resumo)
    arqs.append(ex.texto("relatorio.md", corpo))
    ex.marcador("avaliar/AVALIAR_OK.json", {"bases_avaliadas": sorted(dados), "estados": estados}, arqs)
    return {"bases_avaliadas": sorted(dados), "estados": estados, "n_intervalos": int(n_intervalos)}


def _codigos_por_base(ex: ExecucaoX09, bases: Sequence[Base]) -> dict:
    out = {}
    for b in bases:
        ids = {}
        for etapa, rel in (("preparo", f"preparo/PREPARO_OK_{b.chave}.json"),
                           ("extrair_b", f"extrair_b/EXTRAIR_B_OK_{b.chave}.json"),
                           ("extrair_a", f"extrair_a/EXTRAIR_A_OK_{b.chave}.json")):
            cam = ex.dir_resultados / rel
            if cam.is_file():
                ids[etapa] = json.loads(cam.read_text(encoding="utf-8")).get("codigo_id")
        ids["avaliar"] = ex.codigo_id
        out[b.chave] = ids
    return out


def _frases_gerais(ex: ExecucaoX09, principais: Sequence[Base], dados: Mapping[str, DadosDaBase],
                   frases: Mapping[str, dict], estados: Mapping[str, dict]) -> dict:
    out: dict[str, Any] = {}
    avaliadas = [b for b in principais if b.chave in dados]
    itens = [{"nome": b.nome, "posicao": frases[b.chave]["posicao_l2"], "frase_l2": frases[b.chave]["frase_posicao_l2"],
              "frase_l3a": frases[b.chave]["frase_posicao_l3a"], "regra_90": FRASE_90 in frases[b.chave]["L2"]}
             for b in avaliadas]
    nao = {b.nome: _texto_motivo(estados.get(b.chave, {})) for b in principais if b.chave not in dados}
    if itens:
        out["L7"] = frase_l7(itens, nao)
    else:
        out["L7"] = "Nenhuma das duas bases externas foi avaliada."
    pessoas = []
    for b in principais:
        r = ex.dir_resultados / f"manifestos/{b.chave}.csv"
        pessoas.append(int(xd.ler_manifesto(r)["subject_id"].nunique()) if r.is_file() else None)
    out["L8"] = frase_l8(*(pessoas + [None, None])[:2])
    out["L9"] = [frase_l9(e["caso"], next(b.nome for b in principais if b.chave == c),
                          **{k: v for k, v in e.items() if k not in ("caso", "etapa")})
                 for c, e in estados.items() if any(b.chave == c for b in principais)]
    out["sistemas_adicionais"] = frase_sistemas_adicionais(str(ex.p.get("motivo_sem_sistemas_adicionais", "")).strip())
    if not ex.p.get("reextracao_de_controle"):
        out["R7"] = FRASE_R7
    return out


def _texto_motivo(e: Mapping[str, Any]) -> str:
    if e.get("caso") == "nao_executada":
        return str(e.get("motivo"))
    if e.get("caso") == "regra":
        return f"a estrutura do arquivo divergiu da descrita ({e.get('resumo')})"
    if e.get("caso") == "infra":
        return "a extração do open-iris não terminou (origem infra)"
    if e.get("caso") == "leitura":
        return "imagens lidas no ambiente principal não foram lidas no ambiente do open-iris"
    return "motivo não registrado"


def montar_relatorio(ex: ExecucaoX09, bases: Sequence[Base], dados: Mapping[str, DadosDaBase],
                     frases: Mapping[str, dict], gerais: Mapping[str, Any], tab: Mapping[str, list[dict]],
                     estados: Mapping[str, dict], resumo: Mapping[str, Any]) -> str:
    L = []
    titulo = f"{DESCRICAO} [{ex.rotulo}]"
    L += [f"# {titulo}", "",
          f"> **Extensão experimental, post hoc.** Definida em `{ESPECIFICACAO}` (bloco X09 do plano `{PLANO}`), depois de "
          f"todos os resultados do projeto já terem sido vistos. {QUALIFICADOR} Não cria teste de hipótese e não muda "
          "nenhuma decisão registrada em `docs/protocolo.md`.", ">",
          f"> Código: {('cópia congelada, CODIGO_ID `' + ex.codigo_id + '`') if ex.codigo_id else 'repositório de trabalho'}. "
          f"Gerado em {ex.inicio}. Procedência em `PROCEDENCIA.json`."]
    if ex.perfil["warning"]:
        L += [">", f"> **{ex.perfil['warning']}**"]
    if not ex.oficial:
        L += [">", f"> **{comum.ROTULO_RASCUNHO.upper()}.**"]
    L += ["", f"Intervalos produzidos neste bloco: {inteiro(resumo['n_intervalos'])}, sem correção de multiplicidade.", ""]
    for b in bases:
        if b.chave not in dados:
            continue
        f = frases[b.chave]
        cab = f"## {b.nome}" if b.derivada_de is None else f"## {b.nome}"
        L += [cab, ""]
        if b.chave == "utiris_nir":
            L += [f"_{NOTA_UTIRIS}_", ""]
        if f.get("exclusoes"):
            # ADENDO 2: frase fixa das exclusões, antes das leituras da base.
            L += [f["exclusoes"], ""]
        if f.get("dimensoes"):
            # ADENDO 5: quantas imagens de cada dimensão entraram na base.
            L += [f["dimensoes"], ""]
        corpo_l = [("L1. Falha de extração de B", f["L1"]), ("L2. A − B em EER, reject, agregado", f["L2"]),
                   ("L3a. A − B em EER, pares em comum, agregado", f["L3a"]), ("L3b. Relação com o Thousand", f["L3b"]),
                   ("L4. Limiar a priori (fmr_0.001), sistema A", f["L4_A"]),
                   ("L4. Limiar a priori (fmr_0.001), sistema B", f["L4_B"] + [f["L4_base"]]),
                   ("L5. Secundárias", f["L5"]), ("L6. Qualidade dos rótulos", [f["L6"]])]
        texto_s1 = []
        for t, fr in corpo_l:
            L += [f"**{t}.** " + " ".join(fr), ""]
            if t.startswith(("L1.", "L2.", "L3a.", "L3b.", "L4.")):   # L9, S1: "{mesmas frases de L1 a L4}"
                texto_s1 += fr
        if b.derivada_de is not None:
            L += [FRASE_S1.format(frases=" ".join(texto_s1).rstrip().rstrip(".")), ""]
        ag = [r for r in tab["metricas_agregado.csv"] if r["base"] == b.chave and r["metrica"] == "eer"]
        nota = f" {NOTA_UTIRIS}" if b.chave == "utiris_nir" else ""
        L.append(ex_tabela(ex, ["Leitura", "Sistema", "EER média", "Mín.", "Máx.", "IC de 95%", "Modelos"],
                           [[r["leitura"], r["sistema"], pct(r["media"]), pct(r["minimo"]), pct(r["maximo"]),
                             ic_tabela(r["ic_baixo"], r["ic_alto"]), r["n_modelos"]] for r in ag],
                           f"EER por leitura, {b.nome}.{nota}"))
        dif = [r for r in tab["diferencas.csv"] if r["base"] == b.chave and r["metrica"] == "eer"]
        L.append(ex_tabela(ex, ["Leitura", "Escopo", "A − B (p.p.)", "IC de 95% (p.p.)", "Réplicas válidas"],
                           [[r["leitura"], (f"Fold {r['escopo'] + 1}" if isinstance(r["escopo"], int) else r["escopo"]),
                             pp(r["estimativa"]), ic_tabela(r["ic_baixo"], r["ic_alto"], ic_pp), r["n_replicas_validas"]]
                            for r in dif], f"A − B em EER, {b.nome}.{nota}"))
        lap = [r for r in tab["limiar_a_priori.csv"] if r["base"] == b.chave and isinstance(r["fold"], int)
               and r["chave"] == ex.p["avaliacao"]["ponto_principal"]]
        L.append(ex_tabela(ex, ["Sistema", "Política", "Fold", "FMR", "FNMR", "ρ", "Falsos aceites", "Suporte baixo"],
                           [[r["sistema"], r["politica"], f"Fold {r['fold'] + 1}", pct(r["fmr_externa"]),
                             pct(r["fnmr_externa"]), num(r["rho"]), inteiro(r["falsos_aceites"]), r["suporte_baixo"]]
                            for r in lap], f"Limiar de validação do Thousand para FMR de 0,1%, {b.nome}.{nota}"))
        if f.get("sensibilidade_dimensao"):
            # ADENDO 5: sensibilidade descritiva, depois das leituras principais e sem trocar nenhuma delas.
            L += ["", f"**Sensibilidade descritiva (adendo 5).** {f['sensibilidade_dimensao']}", ""]
            sens_t = tabela_da_sensibilidade([r for r in tab["sensibilidade_dimensao.csv"] if r["base"] == b.chave])
            if sens_t is not None:
                L.append(ex_tabela(ex, sens_t[0], sens_t[1], f"Sensibilidade descritiva do adendo 5, {b.nome}: leitura "
                                   f"principal e só as imagens da dimensão da especificação.{nota}"))
        L += ["", f"![{ex.legenda(f'Curvas DET, {b.nome}: cinco modelos de A, B com reject e B com omit')}]"
                  f"(fig_det_{b.chave}.png)", ""]
    L += ["## Leitura conjunta das duas bases (L7)", "", gerais["L7"], ""]
    if dados:
        # Seção 6: o relatório traz as três figuras.
        L += [f"![{ex.legenda('FMR observada no limiar de validação do Thousand para FMR de 0,1%, contra o alvo')}]"
              "(fig_limiar_a_priori.png)", "",
              f"![{ex.legenda('EER de A e de B nas bases externas e valores publicados do CASIA')}](fig_eer_por_base.png)",
              ""]
    if gerais.get("L9"):
        L += ["## Bases não avaliadas (L9)", ""] + [f"- {x}" for x in gerais["L9"]] + [""]
    L += ["## Limitações (L8)", "", gerais["L8"], "", gerais["sistemas_adicionais"], ""]
    if gerais.get("R7"):
        L += [gerais["R7"], ""]
    bt = tab["bases.csv"]
    L.append(ex_tabela(ex, ["Base", "Imagens", "Pessoas", "Classes", "Genuínos", "Impostores", "Divergência", "Adendo"],
                       [[r["base"], r["n_imagens"], r["n_pessoas"], r["n_classes"], r["n_genuinos"], r["n_impostores"],
                         r["divergencia"], r["adendo"] or ""] for r in bt], "Bases externas."))
    L += ["", "Cópia do código por base e etapa: " + json.dumps(resumo["codigo_por_base"], ensure_ascii=False), ""]
    return "\n".join(L)


def ex_tabela(ex: ExecucaoX09, cab: Sequence[str], linhas: Sequence[Sequence[Any]], legenda: str) -> str:
    return common.markdown_table(cab, linhas, caption=ex.legenda(legenda))


# ============================================================================
# Linha de comando
# ============================================================================

def executar_etapa(cfg, etapa: str, rascunho: Path | None = None, aceitar_contagens: str | None = None,
                   parametros: Mapping[str, Any] | None = None, workers_b: int | None = None) -> dict:
    ex = ExecucaoX09(cfg, etapa, parametros=parametros, rascunho=rascunho)
    if aceitar_contagens is not None and etapa != "preparo":
        raise ModoRecusado("--aceitar-contagens só vale na etapa preparo")
    if workers_b is not None:
        # Seção 9, regra de operação da memória: só 1 processo, só na extração de B; os blocos prontos são
        # reaproveitados e o número de processos não muda o template (a troca fica na procedência).
        if etapa != "extrair_b" or int(workers_b) != 1:
            raise ModoRecusado("--workers-b só aceita 1 e só na etapa extrair_b (seção 9)")
        ex.workers_b = 1
        ex.trava = {**ex.trava, "workers_b_trocado_para": 1}
    try:
        if etapa == "preparo":
            resumo = etapa_preparo(ex, aceitar_contagens)
        elif etapa == "controles":
            resumo = etapa_controles(ex)
        elif etapa == "extrair_b":
            resumo = etapa_extrair_b(ex)
        elif etapa == "extrair_a":
            resumo = etapa_extrair_a(ex)
        else:
            resumo = etapa_avaliar(ex)
    except ControleFalhou as exc:
        # ex.controle() já gravou a tentativa; uma parada lançada fora dele (embedding não finito ou com norma fora de
        # 1 ± 1e-3, seção 4.15) também fica registrada em tentativas/.
        if all(c.get("passou", True) for c in ex.controles):
            try:
                ex.falhar(f"{type(exc).__name__}: {exc}")
            except Exception:  # pragma: no cover - a gravação da tentativa não pode esconder o erro original
                pass
        raise
    except BaseException as exc:
        try:
            ex.falhar(f"{type(exc).__name__}: {exc}")
        except Exception:  # pragma: no cover - a gravação da tentativa não pode esconder o erro original
            pass
        raise
    ex.finalizar(resumo)
    return resumo


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"python -m irisauth.experiments.a1.{BLOCO}", description=f"{DESCRICAO} [{ROTULO}]")
    parser.add_argument("--config", required=True, type=Path, help="configs/full.yaml (da cópia congelada)")
    parser.add_argument("--etapa", required=True, choices=ETAPAS)
    parser.add_argument("--rascunho", type=Path, default=None,
                        help="pasta de rascunho (só na etapa controles, em qualquer perfil)")
    parser.add_argument("--aceitar-contagens", default=None, metavar="AAAA-MM-DD",
                        help="data do adendo que registra as contagens reais (seção 4.6); só na etapa preparo")
    parser.add_argument("--workers-b", type=int, default=None, choices=[1],
                        help="relança a extração de B com 1 processo (regra de memória da seção 9); só em extrair_b")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = criar_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config)
        resumo = executar_etapa(cfg, args.etapa, rascunho=args.rascunho, aceitar_contagens=args.aceitar_contagens,
                                workers_b=args.workers_b)
    except (ErroX09, comum.ErroComplementar, xd.ErroDados, FileNotFoundError) as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(common.to_jsonable(resumo), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
