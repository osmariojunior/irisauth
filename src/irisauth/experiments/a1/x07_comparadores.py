"""X07 — comparadores segmentados adicionais (HDBIF e ArcIris do CVRL) nos mesmos pares do E1 [EXTENSÃO, post hoc].

Especificação fixada por SHA-256: ``docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md`` (seção 7
do plano ``docs/registros/extensao_a1_20261120/PLANO.md``). Parâmetros em ``configs/a1_x07_comparadores.yaml``. É um
plano de análise fixado em cópia local com hash antes dos escores novos, sem registro externo. Tudo o que o bloco
produz é descritivo e post hoc: nenhuma regra das seções 1 a 18 de ``docs/protocolo.md`` muda, nenhuma análise
registrada é refeita, nenhum teste de hipótese novo é criado e a decisão registrada do E1 não muda.

Este módulo roda no ambiente principal e cuida das etapas; o código de terceiros só roda no trabalhador
``x07_cvrl_trabalhador.py`` (ambiente ``.venv-cvrl``, ``python -I``, dentro do ``sandbox-exec``, sem rede e com
escrita só em ``artifacts/a1/x07_comparadores/``). A parte X08 (OSIRIS) não está aqui.

Etapas (uma por lançamento, seção 9):

``controles``     R0 a R8 (números publicados pelo mesmo caminho de código dos números novos) e a fotografia das árvores
                  registradas (I14). Não usa nada de terceiros.
``instalacao``    I1 a I9, antes de qualquer imagem do CASIA (imagens sintéticas do repositório).
``piloto``        20 imagens por base, os dois comparadores; mede tempo e memória, descarta os templates e aplica a
                  regra de corte da seção 9 antes de qualquer escore.
``extrair``       um sistema e uma base por lançamento (``--sistema``, ``--base``), retomável por bloco de 200 imagens,
                  com a contingência K8.
``determinismo``  I12.
``conferencia_externa``  I10 e I11 (este com a regra corrigida do ADENDO 2 da seção 8 do plano: ``matchVectors``
                  chamada com cópias em float64; a chamada em float32 só descritiva) e, depois, as listas de pares do
                  CVRL; grava o veredito antes de qualquer métrica nos pares do projeto.
``pontuar``       escores de ``hdbif``, ``hdbif_semregra`` e ``arciris`` nos sete conjuntos de teste e nos cinco de
                  validação.
``avaliar``       métricas, leituras, diferenças com bootstrap, limiares de validação, sensibilidade do mesmo lado,
                  tabelas, figuras, frases fixadas (seção 7) e relatório. Só grava depois de todos os cálculos e
                  controles (I13 e I14).

Onde se grava: só em ``results/a1/x07_comparadores/`` e ``artifacts/a1/x07_comparadores/`` (derivados de
``Path(cfg.paths.results).parent / "a1"`` e ``Path(cfg.paths.artifacts).parent / "a1"``), ou na pasta de rascunho. Nada
em ``results/full/``, ``artifacts/full/``, ``results/<perfil>/complementar/`` nem no ``PERFIL.json`` de ``results/a1/``.

Uso oficial (a partir da cópia congelada, uma etapa por lançamento)::

    caffeinate -i -m -s env OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 nice -n 10 \\
        scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.a1.x07_comparadores \\
        --config configs/full.yaml --etapa <etapa> [--sistema hdbif|arciris] [--base thousand|lamp|interval]
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import logging
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import yaml

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.a1 import x07_casador_hdbif as cas
from irisauth.experiments.complementar import comum
from irisauth.metrics import biometric
from irisauth.metrics.bootstrap import (
    Estimate,
    PairedBootstrapResult,
    aggregate_repetitions,
    draw_multiplicities,
    fold_bootstrap_seeds,
    paired_bootstrap,
    percentile_ci,
    repetition_seeds,
)

log = logging.getLogger("irisauth.experiments.a1.x07_comparadores")

BLOCO = "x07_comparadores"
ARQUIVO_PARAMETROS = "a1_x07_comparadores.yaml"
ESPECIFICACAO = "docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md"
PLANO = "docs/registros/extensao_a1_20261120/PLANO.md"
ROTULO = "EXTENSÃO, post hoc"
QUALIFICADOR = ("É um plano de análise fixado em cópia local com hash antes dos escores novos, sem registro externo. "
                "Não é análise confirmatória.")
ETAPAS = ("controles", "instalacao", "piloto", "extrair", "determinismo", "conferencia_externa", "pontuar", "avaliar")
METODOS = ("hdbif", "arciris")
SISTEMAS_NOVOS = ("hdbif", "hdbif_semregra", "arciris")
SISTEMA_A = "cnn"
SISTEMA_B = "openiris"
BASES = ("thousand", "lamp", "interval")
CONJUNTO_DA_BASE = {"interval": "interval_all", "lamp": "lamp_all"}
NOMES_BASE = {"thousand": "CASIA-Iris-Thousand", "lamp": "CASIA-Iris-Lamp", "interval": "CASIA-Iris-Interval"}
NOMES_SISTEMA = {"hdbif": "HDBIF", "hdbif_semregra": "HDBIF sem a regra de falha", "arciris": "ArcIris",
                 "openiris": "open-iris", "cnn": "A", "osiris": "OSIRIS"}
MOTIVOS_FALHA_LOCAL = ("excecao", "leitura", "infra")
METRICA_EER = "eer"
METRICA_FNMR_01 = "fnmr@fmr=0.001"
MENOS = "−"

FRASES_F = {
    "F1": ("A rede de segmentação do HDBIF foi treinada com as 2.639 imagens do CASIA-V4-Iris-Interval, entre outras "
           "bases, segundo o artigo. No Interval, o HDBIF não é avaliado em base não vista."),
    "F2": ("O modelo de círculos de pupila e íris, usado pelo HDBIF e pelo ArcIris, foi treinado com o OpenEDS e, segundo "
           "o README do repositório, também com as sete bases da segmentação, que incluem o CASIA-V4-Iris-Interval. O "
           "artigo cita só o OpenEDS."),
    "F3": ("O segmentador do open-iris foi treinado com subconjuntos do CASIA-IrisV4: o cartão do modelo lista Thousand, "
           "Interval, Lamp e Twins, sem dizer quais imagens."),
    "F4": ("O repositório CVRL/OpenSourceIrisRecognition não tem arquivo de licença. O README permite o uso em pesquisa com "
           "citação das fontes."),
    "F5": ("Os números são da implementação em Python, no commit 90a72ff. As submissões ao IREX X são em C++, e o artigo "
           "relata diferenças entre as duas."),
    "F6": "Nenhum comparador foi treinado neste projeto. Isso não quer dizer que nenhum deles viu as bases de avaliação.",
}

# Desvios e leituras declarados no código (entram em desvios.json e no relatório). Nenhum muda definição fixada.
DESVIOS_DECLARADOS: list[dict] = [
    {"trecho": "seção 6 (saídas)", "problema": "a especificação lista as saídas da etapa avaliar, mas não diz onde ficam "
     "as procedências das etapas anteriores", "o_que_foi_feito": "cada etapa grava a sua procedência em "
     "results/a1/x07_comparadores/etapas/<etapa>/; as tabelas finais ficam na raiz do bloco", "muda_significado": False},
    {"trecho": "seção 6, metricas.csv", "problema": "a leitura comum_ac/comum_bc do sistema A ou B depende do comparador "
     "que define os pares", "o_que_foi_feito": "coluna a mais, leitura_de, com o comparador que define a máscara",
     "muda_significado": False},
    {"trecho": "seção 5, I12", "problema": "a ordem embaralhada da reextração não tem semente própria",
     "o_que_foi_feito": "depois das três amostras, o mesmo gerador (semente 1888937348) dá uma permutação por base, na "
     "ordem Thousand, Lamp, Interval", "muda_significado": False},
    {"trecho": "seção 5, I10 e I11", "problema": "a elegibilidade da amostra é pela leitura sem a regra do HDBIF; se o "
     "HDBIF for cortado numa base, não há essa leitura", "o_que_foi_feito": "nessa base a amostra usa a elegibilidade do "
     "ArcIris, e o I10 não se aplica", "muda_significado": False},
    {"trecho": "seção 4.10, aviso de falha local", "problema": "'FTE local por imagem' sem dizer se é da base ou da lista",
     "o_que_foi_feito": "usa a FTE por imagem da base (manifesto); as listas do CVRL cobrem todas as imagens das duas "
     "bases, de modo que as duas coincidem", "muda_significado": False},
    {"trecho": "seção 7.2, frase do limite de 1 p.p.", "problema": "a frase fixada não cobre o intervalo que contém 1 p.p.",
     "o_que_foi_feito": "nesse caso saem as duas formas da frase: 'O limite inferior do intervalo fica abaixo de 1 p.p. O "
     "limite superior do intervalo fica acima de 1 p.p.'", "muda_significado": False},
    {"trecho": "seções 7.2 e 7.3, versão em FNMR", "problema": "a troca literal de 'EER' por 'FNMR em FMR de 0,1%' deixa "
     "artigos no masculino e, na 7.3, cita o número do EER do E1", "o_que_foi_feito": "artigos no feminino; na 7.3, a "
     "referência ao E1 diz que o número é do EER", "muda_significado": False},
    {"trecho": "seção 7.12, versão nos pares que o C compara", "problema": "o parêntese '(valores já publicados no E1 e no "
     "bloco C06, ...)' não vale para o EER de A nos pares do comparador", "o_que_foi_feito": "o parêntese sai dessa "
     "versão", "muda_significado": False},
    {"trecho": "seções 7.5 e 7.12, contagens", "problema": "'com a contagem da seção 7.3' e 'quantos rótulos mudam' não têm "
     "frase fixada", "o_que_foi_feito": "uma linha de contagem, descritiva, com o número de rótulos de cada tipo",
     "muda_significado": False},
    {"trecho": "seção 4.8, menos de 1.000 réplicas válidas", "problema": "rotulo_ic não tem valor próprio para esse caso",
     "o_que_foi_feito": "rotulo_ic = 'ilustrativo' (sem frase de sinal) e n_validas mostra o número",
     "muda_significado": False},
    {"trecho": "seção 7.9, limiar não finito", "problema": "a frase do limiar a priori não cobre o caso",
     "o_que_foi_feito": "frase descritiva dizendo em quais folds o limiar não foi finito, sem taxa", "muda_significado": False},
    {"trecho": "seção 4.8 e seção 7, intervalo sem frase de sinal", "problema": "a especificação manda não dar frase de "
     "sinal a intervalo com menos réplicas válidas que o pedido, mas não fixa o texto que entra no lugar",
     "o_que_foi_feito": "frase descritiva com o número de réplicas válidas; na síntese, o comparador sai dos ramos e "
     "ganha uma frase própria", "muda_significado": False},
    {"trecho": "seção 7.7, itens 1 e 2, o aviso", "problema": "'com o aviso em toda linha' e 'entra na contagem, com o "
     "aviso' não fixam o texto do aviso", "o_que_foi_feito": "frase descritiva dizendo em que base a instalação não "
     "reproduziu o valor publicado, depois das tabelas e na síntese", "muda_significado": False},
    {"trecho": "seção 9, veredito da conferência externa já gravado", "problema": "a especificação manda gravar o "
     "veredito novo ao lado do anterior e mostrar os dois no relatório quando o código muda depois do congelamento",
     "o_que_foi_feito": "a etapa conferencia_externa recusa rodar se já existe conferencia_externa.json na árvore do "
     "bloco (nunca sobrescreve); o caso exige adendo (acréscimo da verificação de 20/11/2026)", "muda_significado": False},
]

# ADENDO 2 (seção 8 de PLANO.md, "Regras corrigidas do X07"), escrito antes de qualquer escore entre pares do CASIA.
# Não são desvios: são as regras como o adendo as fixou. Entram em desvios.json ao lado dos desvios declarados.
REGRAS_DO_ADENDO_2: list[dict] = [
    {"item": 1, "trecho": "seção 5, I11", "regra": "o trabalhador chama matchVectors da classe original, sem alteração, "
     "com cópias em float64 dos dois vetores gravados (sem renormalizar); o I11 exige |arccos do projeto − esse valor| "
     "≤ 1e-6 rad em todos os pares; os pares sem template e os pares em que math.acos lança ValueError são pulados e "
     "contados por conjunto; a chamada em float32, como gravados, fica no artefato da amostra e no relatório como "
     "número descritivo (maior diferença, ângulo do par e pares acima de 1e-6 rad), sem parar a execução",
     "onde": "x07_cvrl_trabalhador.casar_amostra, controles_i10_i11, descricao_float32_i11 e secao_i11"},
    {"item": 2, "trecho": "seção 4.3, item 6", "regra": "o perfil do sandbox-exec fica como está, sem escrita em /tmp; o "
     "aviso 'OMP: Warning #179' do libomp é esperado em todo lançamento do trabalhador, não é falha e não muda nenhuma "
     "etapa", "onde": "perfil_sandbox (só a documentação; o perfil gerado não muda)"},
    {"item": 3, "trecho": "seção 7.7", "regra": "nas frases do veredito do HDBIF (leitura hdbif_semregra), 'o HDBIF "
     "local, sem a regra de falha deste plano, deu' e 'O HDBIF local, sem a regra de falha deste plano, erra'; só "
     "redação, que não muda o que um número significa", "onde": "frase_7_7"},
]


class ErroX07(RuntimeError):
    """Erro de uso, de integridade ou de ordem das etapas do bloco X07."""


class TravaRecusou(ErroX07):
    """Uma trava da seção 9 recusou a etapa."""


class ModoRecusado(ErroX07):
    """Modo de execução não permitido (rascunho no perfil completo fora de ``controles``, por exemplo)."""


class TrabalhadorFalhou(ErroX07):
    """O trabalhador parou por guarda, contingência ou erro."""


ControleFalhou = comum.ControleDeRegressaoFalhou


# ============================================================================
# Parâmetros, caminhos e pequenas utilidades
# ============================================================================

def arquivo_de_parametros(cfg) -> Path:
    """``configs/a1_x07_comparadores.yaml`` ao lado do arquivo de configuração usado (o da cópia congelada)."""
    return Path(cfg.config_path).parent / ARQUIVO_PARAMETROS


def carregar_parametros(cfg) -> dict:
    path = arquivo_de_parametros(cfg)
    if not path.is_file():
        raise ErroX07(f"arquivo de parâmetros não encontrado: {path}")
    dados = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if BLOCO not in dados:
        raise ErroX07(f"{path}: falta a seção {BLOCO!r}")
    return dict(dados[BLOCO])


def raiz(cfg) -> Path:
    return Path(cfg.project_root).resolve()


def _abs(cfg, p: Any) -> Path:
    p = Path(p)
    return p if p.is_absolute() else raiz(cfg) / p


def raizes_do_bloco(cfg) -> tuple[Path, Path]:
    """``(results/a1/x07_comparadores, artifacts/a1/x07_comparadores)`` a partir dos caminhos do perfil."""
    res = _abs(cfg, cfg.paths.results).resolve()
    art = _abs(cfg, cfg.paths.artifacts).resolve()
    return res.parent / "a1" / BLOCO, art.parent / "a1" / BLOCO


def pasta_terceiros(cfg, params: Mapping[str, Any]) -> tuple[Path, Path]:
    cv = params["cvrl"]
    return (Path(os.path.realpath(_abs(cfg, cv["pasta_codigo"]))), Path(os.path.realpath(_abs(cfg, cv["pasta_pesos"]))))


def semente_do_bloco(numero: int, i: int) -> int:
    return int(np.random.SeedSequence([comum.SEMENTE_BASE, int(numero), int(i)]).generate_state(1, dtype=np.uint32)[0])


def conjuntos_de_teste(n_folds: int = 5) -> list[str]:
    return [layout.thousand_pairset_name("test", k) for k in range(n_folds)] + ["interval_all", "lamp_all"]


def base_do_conjunto(nome: str) -> str:
    return layout.pairset_dataset(nome)


def fold_do_conjunto(nome: str) -> int | None:
    p = layout.parse_thousand_pairset_name(nome)
    return None if p is None else int(p[1])


def _finito(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def fmt_pct(x: Any, casas: int = 2) -> str:
    """Taxa em % com vírgula e sinal de menos tipográfico."""
    return _sinal(common.fmt_pct(x, casas))


def fmt_pp(x: Any) -> str:
    """Diferença (fração) em p.p., duas casas, vírgula e '−'."""
    return _sinal(common.fmt_num(100.0 * float(x), 2)) if _finito(x) else "n/d"


def _sinal(texto: str) -> str:
    return MENOS + texto[1:] if texto.startswith("-") else texto


def fmt_ic_pp(lo: Any, hi: Any) -> str:
    return f"[{fmt_pp(lo)}; {fmt_pp(hi)}]"


def agora() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


# ============================================================================
# Travas (seção 9)
# ============================================================================

def trava_especificacao(cfg, params: Mapping[str, Any]) -> str:
    """Trava (a): a seção 7 de PLANO.md lista a especificação com o SHA-256 que ela tem no disco."""
    esp = raiz(cfg) / str(params["especificacao"])
    plano = raiz(cfg) / str(params["plano"])
    if not esp.is_file() or not plano.is_file():
        raise TravaRecusou(f"especificação ou plano ausente: {esp} / {plano}")
    obtido = comum.sha256_arquivo(esp)
    fixado = str(params.get("especificacao_sha256") or "")
    if obtido != fixado:
        raise TravaRecusou(f"o SHA-256 da especificação no disco ({obtido}) não é o de {ARQUIVO_PARAMETROS} ({fixado})")
    texto = plano.read_text(encoding="utf-8")
    secao = _secao(texto, "7")
    nome = Path(str(params["especificacao"])).name
    if not any(nome in linha and obtido in linha for linha in secao.splitlines()):
        raise TravaRecusou(f"a seção 7 de {params['plano']} não lista {nome} com o SHA-256 {obtido}")
    return obtido


def _secao(texto: str, numero: str) -> str:
    """Texto da seção ``## <numero>.`` até a próxima seção de nível 2."""
    m = re.search(rf"^## {re.escape(numero)}\.[^\n]*\n(.*?)(?=^## |\Z)", texto, flags=re.S | re.M)
    return m.group(1) if m else ""


def _datas_equivalentes(iso: str) -> tuple[str, str]:
    d = _dt.date.fromisoformat(iso)
    return d.isoformat(), d.strftime("%d/%m/%Y")


def trava_autorizacao(cfg, params: Mapping[str, Any]) -> str:
    """Trava (b): data AAAA-MM-DD ≥ 2026-11-20 e um adendo da seção 8 de PLANO.md com essa data e ``x07_comparadores``.

    A data do adendo é aceita nas duas grafias (``2026-11-20`` ou ``20/11/2026``).
    """
    valor = str(params.get("autorizacao_do_autor") or "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", valor):
        raise TravaRecusou(f"autorizacao_do_autor vazia ou fora do formato AAAA-MM-DD: {valor!r}")
    try:
        data = _dt.date.fromisoformat(valor)
    except ValueError as exc:
        raise TravaRecusou(f"autorizacao_do_autor não é data válida: {valor!r}") from exc
    if data < _dt.date.fromisoformat(str(params.get("data_minima_autorizacao", "2026-11-20"))):
        raise TravaRecusou(f"autorizacao_do_autor ({valor}) anterior a {params.get('data_minima_autorizacao')}")
    texto = (raiz(cfg) / str(params["plano"])).read_text(encoding="utf-8")
    secao = _secao(texto, "8")
    adendos = re.split(r"(?m)^### ", secao)[1:]
    grafias = _datas_equivalentes(valor)
    nome = str(params.get("nome_no_adendo", BLOCO))
    if not any(nome in a and any(g in a for g in grafias) for a in adendos):
        raise TravaRecusou(f"a seção 8 de {params['plano']} não tem adendo com a data {valor} e o nome {nome!r}")
    return valor


def trava_itens(params: Mapping[str, Any], itens: Iterable[str]) -> None:
    """Trava (c): nenhum item usado com ``download_autorizado: false``."""
    tabela = params["cvrl"]["itens"]
    negados = [i for i in itens if not bool((tabela.get(i) or {}).get("download_autorizado", False))]
    if negados:
        raise TravaRecusou(f"itens usados sem autorização de download: {negados}")


ITENS_DO_X07 = ("D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "P1_a_P15")


def aplicar_travas(cfg, params: Mapping[str, Any], etapa: str) -> dict:
    """No perfil completo: (a) sempre; (b) e (c) em toda etapa que não seja ``controles``."""
    perfil = common.profile_info(cfg)
    out: dict[str, Any] = {"perfil_completo": bool(perfil["is_result"])}
    if not perfil["is_result"]:
        out["aplicadas"] = False
        return out
    out["especificacao_sha256"] = trava_especificacao(cfg, params)
    if etapa != "controles":
        out["autorizacao_do_autor"] = trava_autorizacao(cfg, params)
        trava_itens(params, ITENS_DO_X07)
        out["itens"] = list(ITENS_DO_X07)
    out["aplicadas"] = True
    return out


# ============================================================================
# Execução: pastas, rótulo, procedência e tentativas
# ============================================================================

class ExecucaoX07(comum.Execucao):
    """Uma etapa do bloco: ``comum.Execucao`` com as árvores e o rótulo da extensão, sem tocar em ``complementar/``.

    Construtor próprio (seção 10): a classe-mãe criaria ``<results>/complementar/<módulo>/`` e gravaria o marcador
    de perfil lá; este não chama o construtor dela. Pastas: ``results/a1/x07_comparadores/etapas/<etapa>/`` (a etapa
    ``avaliar`` grava na raiz do bloco) e ``artifacts/a1/x07_comparadores/``; numa pasta de rascunho, a mesma
    estrutura sob ``<rascunho>/x07_comparadores/``. Uma etapa que para grava a procedência em ``tentativas/``.
    """

    def __init__(self, cfg, etapa: str, parametros: Mapping[str, Any] | None = None,
                 rascunho: Path | None = None, sufixo: str | None = None) -> None:
        if etapa not in ETAPAS:
            raise ErroX07(f"etapa desconhecida: {etapa!r} (use uma de {ETAPAS})")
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
        self.lancador: Callable[..., tuple[int, dict | None]] = lancar_trabalhador
        self.verificador_pip: Callable[..., dict] | None = None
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
                                   "CASIA passa pelo código de terceiros fora da execução oficial")
            self.oficial = False
            self.dir_bloco = base / BLOCO
            self.dir_artefatos = base / BLOCO / "artefatos"
        else:
            if not completo:
                raise ModoRecusado("fora do perfil completo, toda execução deste bloco exige --rascunho <pasta>")
            if congelado is None:
                raise comum.ExecucaoNaoCongelada(
                    "a saída oficial do bloco X07 só é gravada a partir de uma cópia congelada: use scripts/run_frozen.sh "
                    f"execucoes/<cópia> -m irisauth.experiments.a1.{BLOCO} --config configs/full.yaml --etapa {etapa}")
            self.oficial = True
            self.dir_bloco = res_bloco
            self.dir_artefatos = art_bloco
        # DESVIO DA ESPECIFICAÇÃO (seção 6): a especificação não diz onde ficam as procedências das etapas anteriores
        # à avaliar; cada etapa grava a sua em etapas/<etapa>/ (a avaliar, na raiz do bloco).
        self.dir_saida = self.dir_bloco if etapa == "avaliar" else self.dir_bloco / "etapas" / self.rotulo_etapa
        self.codigo_id, self.codigo_dir = congelado if congelado else (None, None)
        self._marcado = False

    # -- gravação ------------------------------------------------------------

    def _antes_de_gravar(self) -> None:
        """Na primeira gravação oficial, cria ou confere ``PERFIL.json`` DENTRO da pasta do bloco (nunca em results/a1/)."""
        if self.oficial and not self._marcado:
            common.ensure_profile_marker(self.dir_bloco, self.cfg)
            self._marcado = True

    def caminho(self, nome: str) -> Path:
        self._antes_de_gravar()
        return super().caminho(nome)

    def caminho_artefato(self, nome: str) -> Path:
        self._antes_de_gravar()
        return super().caminho_artefato(nome)

    def caminho_bloco(self, nome: str) -> Path:
        """Arquivo na raiz do bloco (``conferencia_externa.csv`` e ``.json``)."""
        self._antes_de_gravar()
        p = (self.dir_bloco / nome).resolve()
        if not comum._dentro(p, self.dir_bloco):
            raise ErroX07(f"saída fora da pasta do bloco: {nome}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def dir_tmp(self) -> Path:
        p = self.dir_artefatos / "tmp"
        self._antes_de_gravar()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def npz_artefato(self, nome: str, **arrays: Any) -> Path:
        p = self.caminho_artefato(nome)
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(p)
        return p

    def json_bloco(self, nome: str, payload: Mapping[str, Any]) -> Path:
        p = self.caminho_bloco(nome)
        corpo = {"rotulo": self.rotulo, "bloco": BLOCO, "etapa": self.etapa, "plano": PLANO,
                 "especificacao": ESPECIFICACAO, **payload}
        common.write_json(p, corpo)
        return p

    def csv_bloco(self, nome: str, linhas: Sequence[Mapping[str, Any]], colunas: Sequence[str] | None = None) -> Path:
        p = self.caminho_bloco(nome)
        common.write_csv(p, linhas, colunas)
        return p

    # -- rótulo, JSON e relatório --------------------------------------------

    @property
    def rotulo(self) -> str:
        partes = [ROTULO]
        if not self.oficial:
            partes.append(comum.ROTULO_RASCUNHO)
        if self.perfil["figure_tag"]:
            partes.append(self.perfil["figure_tag"].strip("[]"))
        return "; ".join(partes)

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
            f"> **Extensão experimental, post hoc.** Definida em `{ESPECIFICACAO}` (bloco X07 do plano `{PLANO}`), "
            f"depois de todos os resultados do projeto já terem sido vistos. {QUALIFICADOR} Não cria teste de hipótese e "
            "não muda nenhuma decisão registrada em `docs/protocolo.md`.",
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

    # -- procedência ----------------------------------------------------------

    def _gravar_procedencia(self, concluida: bool, resumo: Any = None) -> Path:
        self._antes_de_gravar()
        params_file = arquivo_de_parametros(self.cfg)
        payload = {
            "rotulo": self.rotulo, "bloco": BLOCO, "etapa": self.rotulo_etapa, "plano": PLANO,
            "especificacao": ESPECIFICACAO, "oficial": self.oficial, "concluida": bool(concluida),
            "perfil": self.perfil["profile"], "resultado_experimental": bool(self.perfil["is_result"] and self.oficial),
            "codigo_id": self.codigo_id,
            "codigo_dir": self._relativo(Path(self.codigo_dir)) if self.codigo_dir else None,
            "iniciada_em": self.inicio, "terminada_em": common.now_iso(), "segundos": round(time.time() - self._t0, 1),
            "parametros": self.parametros, "arquivo_de_parametros": self._relativo(params_file),
            "arquivo_de_parametros_sha256": comum.sha256_arquivo(params_file) if params_file.is_file() else None,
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

    def falhar(self, motivo: str) -> Path:
        return self._gravar_procedencia(concluida=False, resumo={"erro": motivo})

    # -- controles -------------------------------------------------------------

    def conferir(self, codigo: str, nome: str, obtido: Any, esperado: Any, tolerancia: float = 0.0,
                 fonte: str = "") -> None:
        """``controle`` com o código do controle (R0 a R8, I1 a I14) no começo do nome."""
        self.controle(f"{codigo}: {nome}", obtido, esperado, tolerancia, fonte)

    def booleano(self, codigo: str, nome: str, valor: bool, fonte: str = "") -> None:
        self.controle(f"{codigo}: {nome}", bool(valor), True, 0.0, fonte)


# ============================================================================
# Sandbox e trabalhador (seção 4.3)
# ============================================================================

def caminho_trabalhador() -> Path:
    return Path(__file__).resolve().with_name("x07_cvrl_trabalhador.py")


def perfil_sandbox(dir_artefatos: Path, raiz_projeto: Path, canario_leitura: Path) -> str:
    """Perfil da seção 4.3, item 6, com os caminhos reais, mais a regra do canário de leitura (controle I4).

    ADENDO 2 (seção 8 de PLANO.md, "Regras corrigidas do X07", item 2): o perfil fica como está, sem escrita em
    ``/tmp``. O aviso "OMP: Warning #179" do libomp, que o torch carrega e que tenta criar um arquivo em ``/tmp``, é
    esperado em todo lançamento do trabalhador, não é falha e não muda nenhuma etapa. Abrir um caminho no perfil
    continua exigindo adendo antes da extração.
    """
    art = os.path.realpath(dir_artefatos)
    segredos = os.path.realpath(Path(raiz_projeto) / "secrets")
    can = os.path.realpath(canario_leitura)
    return ("(version 1)(allow default)(deny network*)\n"
            "(deny file-write*)\n"
            f'(allow file-write* (subpath "{art}") (literal "/dev/null"))\n'
            f'(deny file-read* (subpath "{segredos}"))\n'
            f'(deny file-read* (subpath "{can}"))\n')


def preparar_canarios(ex: ExecucaoX07) -> dict:
    """Canários do I4: arquivo a ler numa pasta negada, alvo de gravação fora da pasta permitida e controle positivo."""
    tmp = ex.dir_tmp
    pasta = tmp / "canario_leitura"
    pasta.mkdir(parents=True, exist_ok=True)
    arq = pasta / "canario.txt"
    if not arq.is_file():
        arq.write_text("canário de leitura do X07 (controle I4)\n", encoding="utf-8")
    fora = Path(os.path.realpath(ex.dir_artefatos)).parent / f".x07_canario_escrita_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    return {"escrita": str(fora), "leitura": str(arq), "permitida": str(tmp / f"canario_permitido_{os.getpid()}.txt"),
            "porta": 9, "pasta_leitura": str(pasta)}


def arquivos_do_metodo(params: Mapping[str, Any], metodo: str) -> list[dict]:
    pasta = params["cvrl"]["pastas_metodo"][metodo]
    return [dict(a) for a in params["cvrl"]["arquivos_sha256"] if str(a["caminho"]).startswith(pasta + "/")]


def pesos_do_metodo(params: Mapping[str, Any], metodo: str) -> list[dict]:
    cv = params["cvrl"]
    usados = set(cv["pesos_por_metodo"][metodo].values())
    out = []
    for p in cv["pesos_sha256"]:
        arq = str(p["arquivo"])
        pasta = arq.split("/")[0]
        if arq in usados or (pasta in usados and arq in cv.get("torchscript", [])):
            out.append({"caminho": arq, "bytes": int(p["bytes"]), "sha256": str(p["sha256"]), "item": p.get("item")})
    return out


def montar_pedido(ex: ExecucaoX07, metodo: str, modo: str, saida: Path, **extra: Any) -> dict:
    params = ex.parametros
    cv = params["cvrl"]
    raiz_cvrl, raiz_pesos = pasta_terceiros(ex.cfg, params)
    pedido = {
        "modo": modo, "metodo": metodo, "raiz_cvrl": str(raiz_cvrl), "raiz_terceiros": str(raiz_cvrl.parent.parent),
        "raiz_pesos": str(raiz_pesos), "pasta_metodo": cv["pastas_metodo"][metodo],
        "arquivos": arquivos_do_metodo(params, metodo), "py_permitidos": list(cv["py_permitidos"][metodo]),
        "pesos": pesos_do_metodo(params, metodo), "cfg_arquivo": cv["configuracao"][metodo],
        "caminhos_cfg": dict(cv["pesos_por_metodo"][metodo]), "threads": int(params["ambiente"]["threads"]),
        "cv2_threads": int(params["ambiente"]["cv2_threads"]), "limites_ra": dict(params["regras"]["r_a"]),
        "saida": str(Path(saida).resolve()), "canarios": preparar_canarios(ex),
    }
    pedido.update(extra)
    return pedido


def _rodar_filho(comando: list[str], env: Mapping[str, str], cwd: Path, log_path: Path, grace_s: float = 60.0) -> int:
    """Como ``irisauth.baseline.extract.run_child``, com a saída num arquivo: repassa SIGTERM/SIGINT e não deixa órfão."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as saida:
        processo = subprocess.Popen(comando, env=dict(env), cwd=str(cwd), stdout=saida, stderr=subprocess.STDOUT)
        anterior = None
        principal = threading.current_thread() is threading.main_thread()
        if principal:
            def handler(signum, _frame):
                raise KeyboardInterrupt(f"sinal {signal.Signals(signum).name}")

            anterior = signal.signal(signal.SIGTERM, handler)
        try:
            return processo.wait()
        except KeyboardInterrupt:
            if processo.poll() is None:
                processo.send_signal(signal.SIGTERM)
                try:
                    processo.wait(timeout=grace_s)
                except subprocess.TimeoutExpired:
                    processo.kill()
                    processo.wait()
            raise
        finally:
            if principal and anterior is not None:
                signal.signal(signal.SIGTERM, anterior)


def lancar_trabalhador(ex: ExecucaoX07, pedido: Mapping[str, Any], log_path: Path) -> tuple[int, dict | None]:
    """Lança o trabalhador no ``.venv-cvrl``, com ``python -I`` e dentro do ``sandbox-exec``. Devolve ``(código, resposta)``."""
    params = ex.parametros
    tmp = ex.dir_tmp
    arq = tmp / f"pedido_{pedido['modo']}_{pedido['metodo']}_{uuid.uuid4().hex[:8]}.json"
    common.write_json(arq, dict(pedido))
    python = _abs(ex.cfg, params["ambiente"]["python"])
    if not python.exists():
        raise ErroX07(f"ambiente do CVRL não encontrado: {python}")
    perfil = perfil_sandbox(ex.dir_artefatos, raiz(ex.cfg), Path(pedido["canarios"]["pasta_leitura"]))
    comando = [str(params["ambiente"]["sandbox_exec"]), "-p", perfil, str(python), "-I", str(caminho_trabalhador()),
               "--pedido", str(arq)]
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/nonexistent"), "TMPDIR": str(tmp) + os.sep,
           "OMP_NUM_THREADS": str(params["ambiente"]["threads"]),
           "VECLIB_MAXIMUM_THREADS": str(params["ambiente"]["threads"]), "LANG": "C.UTF-8"}
    ex.extras.setdefault("perfil_sandbox", perfil)
    codigo = _rodar_filho(comando, env, tmp, log_path)
    resp_path = Path(pedido["saida"]) / "resposta.json"
    resposta = json.loads(resp_path.read_text(encoding="utf-8")) if resp_path.is_file() else None
    return codigo, resposta


def exigir_resposta(codigo: int, resposta: dict | None, contexto: str) -> dict:
    if resposta is None or codigo != 0 or not resposta.get("ok"):
        erro = (resposta or {}).get("erro", f"código de saída {codigo}, sem resposta")
        cont = (resposta or {}).get("contingencia")
        raise TrabalhadorFalhou(f"{contexto}: o trabalhador parou ({'contingência ' + cont + '; ' if cont else ''}{erro})")
    return resposta


# ============================================================================
# Regras de falha (seção 4.5)
# ============================================================================

def regra_ra(status: np.ndarray, pupila: np.ndarray, iris: np.ndarray, lim: Mapping[str, float]) -> np.ndarray:
    """Regra R-A recalculada pelo projeto (mesmas comparações de ``checkQuality``; valor não finito aprova, como lá)."""
    n = len(status)
    motivo = np.full(n, "", dtype="<U24")
    sem = np.asarray(status) != "ok"
    motivo[sem] = np.asarray(status)[sem]
    pr, ir = pupila[:, 2], iris[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = pr / ir
        dist = np.sqrt((pupila[:, 0] - iris[:, 0]) ** 2 + (pupila[:, 1] - iris[:, 1]) ** 2) / ir
        conds = [
            ("pupila_pequena", pr < float(lim["raio_pupila_minimo"])),
            ("iris_pequena", ir < float(lim["raio_iris_minimo"])),
            ("razao_fora", (alpha < float(lim["razao_minima"])) | (alpha > float(lim["razao_maxima"]))),
            ("centros_distantes", dist > float(lim["centros_maximo"])),
        ]
    for nome, c in conds:
        livre = motivo == ""
        motivo[livre & c] = nome
    return motivo


def regra_rh(status: np.ndarray, pupila: np.ndarray, iris: np.ndarray, fracao: np.ndarray, codigo_zerado: np.ndarray,
             lim: Mapping[str, float]) -> np.ndarray:
    """Regra R-H (seção 4.5): ``excecao``/``leitura``/``infra``, ``geometria_invalida`` e, nesta ordem, as seis condições."""
    n = len(status)
    motivo = np.full(n, "", dtype="<U24")
    st = np.asarray(status)
    sem = st != "ok"
    motivo[sem] = st[sem]
    finito = np.isfinite(pupila).all(axis=1) & np.isfinite(iris).all(axis=1)
    motivo[(motivo == "") & ~finito] = "geometria_invalida"
    pr, ir = pupila[:, 2], iris[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = pr / ir
        dist = np.sqrt((pupila[:, 0] - iris[:, 0]) ** 2 + (pupila[:, 1] - iris[:, 1]) ** 2) / ir
        conds = [
            ("pupila_pequena", pr <= float(lim["raio_pupila_maximo_rejeitado"])),
            ("iris_pequena", ir <= float(lim["raio_iris_maximo_rejeitado"])),
            ("razao_fora", (alpha < float(lim["razao_minima"])) | (alpha > float(lim["razao_maxima"]))),
            ("centros_distantes", dist > float(lim["centros_maximo"])),
            ("codigo_zerado", np.asarray(codigo_zerado, dtype=bool)),
            ("mascara_pequena", np.asarray(fracao) < float(lim["fracao_mascara_minima"])),
        ]
    for nome, c in conds:
        livre = motivo == ""
        motivo[livre & c] = nome
    return motivo


def regra_va4(tem: np.ndarray, pupila: np.ndarray, iris: np.ndarray, area: np.ndarray, lim: Mapping[str, float]) -> np.ndarray:
    """Contagem da seção 4.5: imagens que a regra da seção V-A4 do artigo rejeitaria (sem template conta como rejeitada)."""
    pr, ir = pupila[:, 2], iris[:, 2]
    finito = np.isfinite(pupila).all(axis=1) & np.isfinite(iris).all(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = pr / ir
        anel = math.pi * (ir + pr) * (ir - pr)
        rel = np.asarray(area, dtype=np.float64) / anel
        dist = np.sqrt((pupila[:, 0] - iris[:, 0]) ** 2 + (pupila[:, 1] - iris[:, 1]) ** 2) / ir
        rej = ((ir <= pr) | (pr <= float(lim["raio_pupila_maximo_rejeitado"]))
               | (ir <= float(lim["raio_iris_maximo_rejeitado"]))
               | (alpha < float(lim["razao_minima"])) | (alpha > float(lim["razao_maxima"]))
               | (rel < float(lim["area_relativa_minima"])) | (dist > float(lim["centros_maximo"])))
    return ~np.asarray(tem, dtype=bool) | ~finito | rej


def alfa_entre_075_e_080(tem: np.ndarray, pupila: np.ndarray, iris: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = pupila[:, 2] / iris[:, 2]
    return np.asarray(tem, dtype=bool) & np.isfinite(alpha) & (alpha > 0.75) & (alpha <= 0.8)


def regras_por_extenso(params: Mapping[str, Any]) -> dict:
    r = params["regras"]
    return {
        "r_a": {"de_onde": "checkQuality do arciris.py (regra do próprio método)", "limites": r["r_a"],
                "ordem": ["pupila_pequena: r_p < 12", "iris_pequena: r_i < 16", "razao_fora: r_p/r_i < 0,1 ou > 0,8",
                          "centros_distantes: distância entre centros / r_i > 0,5"],
                "tambem": ["excecao", "leitura", "infra", "vetor_invalido (valor não finito ou norma zero)"],
                "observacao": "com geometria não finita, checkQuality aprova a imagem (comparações com NaN dão falso)"},
        "r_h": {"de_onde": "transposta da createIrisTemplate da versão em C++ do HDBIF (escolha deste plano)",
                "limites": r["r_h"],
                "ordem": ["excecao, leitura, infra", "geometria_invalida (valor não finito nos círculos)",
                          "pupila_pequena: r_p <= 12", "iris_pequena: r_i <= 16",
                          "razao_fora: r_p/r_i < 0,1 ou > 0,75", "centros_distantes: distância / r_i > 0,5",
                          "codigo_zerado: código com todos os bits em zero",
                          "mascara_pequena: fração de pixels válidos da máscara polar 64×512 (> 127,5) < 0,10"],
                "limitacoes": [
                    "A regra não vem do programa em Python: é escolha deste plano, tirada do mesmo método em outra "
                    "linguagem. Os limites 12 e 16 da versão em C++ ficam num arquivo de configuração que não foi lido.",
                    "Difere da R-A no limite superior de α (0,75 contra 0,8) e nas desigualdades dos raios (≤ contra <).",
                    "Nenhuma das duas regras percebe uma segmentação errada mas plausível.",
                    "O artigo dá FTE de 0,43% (Thousand) e 0,26% (Lamp) para o HDBIF sem definir FTE.",
                    "O artigo não diz se a coluna Python da Tabela III aplicou alguma regra de falha."]},
        "v_a4": {"de_onde": "seção V-A4 do artigo; só contagem, sem métrica", "limites": r["v_a4"],
                 "condicoes": ["r_i <= r_p", "r_p <= 12 ou r_i <= 16", "α fora de [0,1; 0,8]",
                               "área da máscara / (π (r_i + r_p)(r_i − r_p)) < 0,1", "distância / r_i > 0,5"],
                 "observacao": "imagem sem código ou com geometria não finita conta como rejeitada"},
        "hdbif_semregra": "os mesmos templates e escores do HDBIF, sem a regra de imagem (só excecao, leitura e infra)",
    }


# ============================================================================
# Templates (seção 6, artifacts/a1/x07_comparadores/<sistema>/<base>/templates.npz)
# ============================================================================

@dataclass
class Templates:
    metodo: str
    base: str
    image_ids: np.ndarray
    status: np.ndarray
    motivo: np.ndarray          # regra principal (R-H no HDBIF, R-A no ArcIris); "" = tem template
    pupil_xyr: np.ndarray
    iris_xyr: np.ndarray
    extract_ms: np.ndarray
    codes: np.ndarray | None = None
    masks: np.ndarray | None = None
    vectors: np.ndarray | None = None
    fracao_mascara_polar: np.ndarray | None = None
    area_mascara_px: np.ndarray | None = None
    path: Path | None = None

    @property
    def tem_codigo(self) -> np.ndarray:
        """Template existe (leitura sem a regra de imagem no HDBIF)."""
        return self.status == "ok"

    @property
    def ok(self) -> np.ndarray:
        """Template na leitura principal (com a regra R-H no HDBIF; R-A no ArcIris)."""
        return self.motivo == ""

    def ok_de(self, sistema: str) -> np.ndarray:
        return self.tem_codigo if sistema == "hdbif_semregra" else self.ok


def pasta_da_extracao(ex: ExecucaoX07, metodo: str, base: str) -> Path:
    return ex.dir_artefatos / metodo / base


def ler_blocos(pasta: Path, n: int, tamanho_bloco: int) -> dict[str, np.ndarray]:
    """Junta os blocos gravados pelo trabalhador, na ordem; exige uma linha por imagem do manifesto (I13)."""
    arquivos = sorted((pasta / "blocos").glob("bloco_*.npz"))
    esperado = -(-n // int(tamanho_bloco))
    if len(arquivos) != esperado:
        raise ErroX07(f"{pasta}: {len(arquivos)} blocos, esperados {esperado}")
    partes: dict[str, list[np.ndarray]] = {}
    for a in arquivos:
        with np.load(a, allow_pickle=False) as z:
            for k in z.files:
                if k == "meta":
                    continue
                partes.setdefault(k, []).append(np.asarray(z[k]))
    return {k: np.concatenate(v) for k, v in partes.items()}


def montar_templates(ex: ExecucaoX07, metodo: str, base: str, manifesto_ids: Sequence[str]) -> Templates:
    """Monta ``templates.npz`` a partir dos blocos e aplica a regra do método; grava ``falhas.csv``."""
    params = ex.parametros
    pasta = pasta_da_extracao(ex, metodo, base)
    n = len(manifesto_ids)
    b = ler_blocos(pasta, n, int(params["extracao"]["tamanho_do_bloco"]))
    if not np.array_equal(b["linhas"], np.arange(n)) or not np.array_equal(b["image_ids"].astype(str),
                                                                          np.asarray(manifesto_ids, dtype=str)):
        raise ErroX07(f"{pasta}: os blocos não têm uma linha por imagem do manifesto, na ordem (I13)")
    status = b["status"].astype(str)
    if metodo == "hdbif":
        codigo_zerado = ~(b["codes"] != 0).any(axis=1)
        motivo = regra_rh(status, b["pupil_xyr"], b["iris_xyr"], b["fracao_mascara_polar"], codigo_zerado,
                          params["regras"]["r_h"])
        t = Templates(metodo, base, np.asarray(manifesto_ids), status, motivo, b["pupil_xyr"], b["iris_xyr"],
                      b["extract_ms"], codes=b["codes"], masks=b["masks"],
                      fracao_mascara_polar=b["fracao_mascara_polar"], area_mascara_px=b["area_mascara_px"])
        arrays = dict(image_ids=t.image_ids, tem_codigo=t.tem_codigo, falha_regra=~t.ok, motivo=t.motivo,
                      codes=t.codes, masks=t.masks, pupil_xyr=t.pupil_xyr, iris_xyr=t.iris_xyr,
                      fracao_mascara_polar=t.fracao_mascara_polar, area_mascara_px=t.area_mascara_px,
                      extract_ms=t.extract_ms, status=status)
    else:
        motivo_trab = b["motivo"].astype(str)
        recalc = regra_ra(status, b["pupil_xyr"], b["iris_xyr"], params["regras"]["r_a"])
        com_vetor = recalc == ""
        validos = cas.vetores_validos(b["vectors"])
        recalc[com_vetor & ~validos] = "vetor_invalido"
        if not np.array_equal(recalc, motivo_trab):
            k = int(np.flatnonzero(recalc != motivo_trab)[0])
            raise ErroX07(f"{pasta}: a regra R-A recalculada pelo projeto difere da do trabalhador na linha {k} "
                          f"({recalc[k]!r} contra {motivo_trab[k]!r})")
        vec = b["vectors"].astype(np.float32).copy()
        vec[recalc != ""] = np.nan
        t = Templates(metodo, base, np.asarray(manifesto_ids), status, recalc, b["pupil_xyr"], b["iris_xyr"],
                      b["extract_ms"], vectors=vec)
        arrays = dict(image_ids=t.image_ids, ok=t.ok, motivo=t.motivo, vectors=vec, pupil_xyr=t.pupil_xyr,
                      iris_xyr=t.iris_xyr, extract_ms=t.extract_ms, status=status)
    meta = {"rotulo": ROTULO, "metodo": metodo, "base": base, "n_imagens": n, "regras": params["regras"],
            "criado_em": agora(), "blocos": sorted(a.name for a in (pasta / "blocos").glob("bloco_*.npz"))}
    t.path = ex.npz_artefato(f"{metodo}/{base}/templates.npz", meta=np.asarray(json.dumps(meta, ensure_ascii=False)),
                             **arrays)
    falhas = [{"image_id": i, "motivo": m, "status": s, "erro": e}
              for i, m, s, e in zip(t.image_ids, t.motivo, status, b["erro"].astype(str)) if m or s != "ok"]
    common.write_csv(ex.caminho_artefato(f"{metodo}/{base}/falhas.csv"), falhas, ["image_id", "motivo", "status", "erro"])
    return t


def ler_templates(path: Path, metodo: str, base: str) -> Templates:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if metodo == "hdbif":
        return Templates(metodo, base, d["image_ids"].astype(str), d["status"].astype(str), d["motivo"].astype(str),
                         d["pupil_xyr"], d["iris_xyr"], d["extract_ms"], codes=d["codes"], masks=d["masks"],
                         fracao_mascara_polar=d["fracao_mascara_polar"], area_mascara_px=d["area_mascara_px"],
                         path=Path(path))
    return Templates(metodo, base, d["image_ids"].astype(str), d["status"].astype(str), d["motivo"].astype(str),
                     d["pupil_xyr"], d["iris_xyr"], d["extract_ms"], vectors=d["vectors"], path=Path(path))


# ============================================================================
# Casamento e escores (seção 4.6)
# ============================================================================

def linhas_dos_templates(t: Templates, image_ids: Sequence[str]) -> np.ndarray:
    rows = cas.indices_de(image_ids, t.image_ids)
    if (rows < 0).any():
        raise ErroX07(f"{int((rows < 0).sum())} imagens do conjunto não estão nos templates de {t.metodo}/{t.base}")
    return rows


def escores_hdbif(t: Templates, palavras: cas.PalavrasHDBIF, image_ids: Sequence[str], idx_a: np.ndarray,
                  idx_b: np.ndarray, *, threads: int, bloco: int) -> dict:
    """``hdbif_semregra`` (só falta de código dá NaN) e ``hdbif`` (também a regra R-H), e as contagens por máscara."""
    rows = linhas_dos_templates(t, image_ids)
    ra, rb = rows[np.asarray(idx_a)], rows[np.asarray(idx_b)]
    tem = t.tem_codigo
    valido = tem[ra] & tem[rb]
    d = np.full(ra.shape[0], np.nan)
    desloc = np.full(ra.shape[0], np.nan)
    f = np.flatnonzero(valido)
    if f.size:
        d[f], desloc[f] = cas.distancias_hdbif(palavras, ra[f], rb[f], threads=threads, bloco=bloco)
    semregra = cas.similaridade_hdbif(np.where(valido, d, np.inf))
    ok = t.ok
    regra = ok[ra] & ok[rb]
    com_regra = np.where(regra, semregra, np.float32(np.nan)).astype(np.float32)
    inf = valido & np.isinf(d)
    return {"hdbif_semregra": semregra, "hdbif": com_regra,
            "sem_escore_por_mascara": {"hdbif_semregra": int(inf.sum()), "hdbif": int((inf & regra).sum())},
            "d": d, "deslocamento": desloc}


def escores_arciris(t: Templates, image_ids: Sequence[str], idx_a: np.ndarray, idx_b: np.ndarray, bloco: int) -> dict:
    rows = linhas_dos_templates(t, image_ids)
    ra, rb = rows[np.asarray(idx_a)], rows[np.asarray(idx_b)]
    valido = t.ok[ra] & t.ok[rb]
    d = np.full(ra.shape[0], np.nan)
    f = np.flatnonzero(valido)
    n_clip = n_nf = 0
    if f.size:
        d[f], n_clip, n_nf = cas.distancias_arciris(t.vectors, ra[f], rb[f], bloco=bloco)
    return {"arciris": cas.similaridade_arciris(d), "n_clip": int(n_clip), "n_nao_finito": int(n_nf),
            "sem_escore_por_mascara": {"arciris": int(n_nf)}, "d": d}


def pontuar_openiris(cfg, dataset: str, image_ids: Sequence[str], idx_a: np.ndarray, idx_b: np.ndarray,
                     threads: int = 4) -> np.ndarray:
    """O casador do projeto para o open-iris numa lista qualquer (``codes.npz`` gravado, parâmetros registrados).

    ``threads``: no máximo 4 (seção 9, etapa ``conferencia_externa``: "até 4 threads"); o padrão do perfil
    (``score_threads: null``) usaria até 8. O número de threads não muda os escores (cada par é independente).
    """
    from irisauth.baseline import hamming
    from irisauth.baseline.codes import baseline_setting, codes_file, load_codes, matcher_settings

    codes = load_codes(codes_file(cfg, dataset))
    pos = {str(i): k for k, i in enumerate(codes.image_ids)}
    rows = np.asarray([pos.get(str(i), -1) for i in image_ids], dtype=np.int64)
    params = hamming.MatcherParams.from_mapping(matcher_settings(cfg))
    return hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape, rows[np.asarray(idx_a)],
                               rows[np.asarray(idx_b)], params=params, chunk=int(baseline_setting(cfg, "score_chunk")),
                               threads=max(1, min(4, int(threads))), progress=None,
                               block=int(baseline_setting(cfg, "score_block")))


# ============================================================================
# Métricas, leituras e diferenças (seções 4.7 e 4.8)
# ============================================================================

def metricas_do_bloco(score: np.ndarray, label: np.ndarray, politica: str,
                      alvos: Sequence[float] = (0.01, 0.001, 0.0001)) -> dict:
    """EER, FNMR nos alvos, AUC e d′ de um sistema, pelas funções do projeto (``common.evaluate_scores``,
    ``biometric.auc`` e ``e1_analysis.score_distribution``), no próprio conjunto."""
    from irisauth.experiments.e1_analysis import score_distribution

    ev = common.evaluate_scores(score, label, tuple(alvos), (politica,))
    g, i = biometric.split_scores(np.asarray(score), np.asarray(label))
    out = {"eer": common.metric_value(ev, politica, "eer")}
    for a in alvos:
        nome = f"fnmr@fmr={a:g}"
        out[nome] = common.metric_value(ev, politica, nome)
    out["auc"] = float(biometric.auc(g, i, politica))
    out["dprime"] = score_distribution(g, i)["dprime"]
    out["_n"] = {"n_genuinos": ev["n_genuine"], "n_impostores": ev["n_impostor"],
                 "n_genuinos_usados": ev["n_genuine"] if politica == "reject" else ev["n_genuine"] - ev["n_nan_genuine"],
                 "n_impostores_usados": ev["n_impostor"] if politica == "reject" else ev["n_impostor"] - ev["n_nan_impostor"]}
    return out


def mascarar(*vetores: np.ndarray) -> list[np.ndarray]:
    """Pares em comum: todos viram ``NaN`` onde algum falta (convenção da leitura ``common`` do E1)."""
    falta = np.zeros(vetores[0].shape, dtype=bool)
    for v in vetores:
        falta |= np.isnan(v)
    return [np.where(falta, np.nan, v).astype(np.float32) for v in vetores]


def multiplicidades_conjuntas(pares: layout.PairSet, semente: int, n_boot: int) -> np.ndarray:
    """As multiplicidades conjuntas da base, montadas como em ``e1_analysis.analyse`` (linhas 2270 a 2284)."""
    ids = np.asarray(pares.subjects).astype(str)
    uniao = np.unique(ids)
    M = draw_multiplicities(uniao.size, int(n_boot), int(semente))
    return M[:, np.searchsorted(uniao, ids)]


@dataclass
class Bootstrap:
    """Diferença ``x − y`` de um escopo, com réplicas: ``resultado`` é ``PairedBootstrapResult`` ou agregado."""

    resultado: Any
    semente: int | None
    modo: str
    n_individuos: int

    @property
    def diff(self) -> dict[str, Estimate]:
        return self.resultado.diff

    @property
    def x(self) -> dict[str, Estimate]:
        return self.resultado.a

    @property
    def y(self) -> dict[str, Estimate]:
        return self.resultado.b


def diferenca_fold(x: np.ndarray, y: np.ndarray, pares: layout.PairSet, metricas: Sequence[str], politica: str,
                   semente: int, n_boot: int, ci: float, selecao: np.ndarray | None = None) -> Bootstrap:
    """Thousand, fold k: ``paired_bootstrap(x, y, label, subj_a, subj_b, ..., seed=semente_do_fold, n_subjects=200)``."""
    s = slice(None) if selecao is None else np.asarray(selecao, dtype=bool)
    r = paired_bootstrap(np.asarray(x)[s], np.asarray(y)[s], pares.label[s], pares.subj_a[s], pares.subj_b[s],
                         metrics=tuple(metricas), n_boot=int(n_boot), seed=int(semente), ci_level=float(ci),
                         nan_policy=politica, n_subjects=len(pares.subjects))
    return Bootstrap(r, int(semente), "independent", len(pares.subjects))


def agregado_independente(itens: Sequence[Bootstrap], ci: float) -> Bootstrap:
    """Thousand, agregado: ``aggregate_repetitions(itens, 0.95, mode='independent')``."""
    agg = aggregate_repetitions([b.resultado for b in itens], float(ci), mode="independent")
    return Bootstrap(agg, None, "independent", sum(b.n_individuos for b in itens))


def diferenca_conjunta(xs: Sequence[np.ndarray], ys: Sequence[np.ndarray], pares: layout.PairSet, M: np.ndarray,
                       metricas: Sequence[str], politica: str, semente: int, ci: float) -> Bootstrap:
    """Interval e Lamp: um item por modelo (pareando ``xs`` e ``ys``; lista de um item repete), as mesmas
    multiplicidades conjuntas, e ``aggregate_repetitions(..., mode='joint')`` quando há mais de um item."""
    k = max(len(xs), len(ys))
    xs = list(xs) * k if len(xs) == 1 else list(xs)
    ys = list(ys) * k if len(ys) == 1 else list(ys)
    if len(xs) != len(ys):
        raise ErroX07("listas de escores com tamanhos incompatíveis")
    itens = []
    for x, y in zip(xs, ys):
        r = paired_bootstrap(x, y, pares.label, pares.subj_a, pares.subj_b, metrics=tuple(metricas), n_boot=M.shape[0],
                             seed=int(semente), ci_level=float(ci), nan_policy=politica,
                             n_subjects=len(pares.subjects), multiplicities=M)
        r.meta["mode"] = "joint"
        itens.append(r)
    if len(itens) == 1:
        return Bootstrap(itens[0], int(semente), "joint", len(pares.subjects))
    agg = aggregate_repetitions(itens, float(ci), mode="joint")
    return Bootstrap(agg, int(semente), "joint", len(pares.subjects))


def rotulo_ic(est: Estimate, metrica: str, n_boot: int, ilustrativa: str) -> str:
    # DESVIO DA ESPECIFICAÇÃO (seção 4.8): rotulo_ic não tem valor próprio para menos de 1.000 réplicas válidas; sai
    # "ilustrativo" (sem frase de sinal) e a coluna n_validas mostra o número.
    if metrica == ilustrativa or est.n_valid < int(n_boot) or not (_finito(est.ci_low) and _finito(est.ci_high)):
        return "ilustrativo"
    if est.ci_high < 0:
        return "abaixo_de_zero"
    if est.ci_low > 0:
        return "acima_de_zero"
    return "contem_zero"


def limite_contra_1pp(est: Estimate) -> str:
    if not (_finito(est.ci_low) and _finito(est.ci_high)):
        return ""
    if est.ci_high < 0.01:
        return "superior_abaixo_de_1pp"
    if est.ci_low > 0.01:
        return "inferior_acima_de_1pp"
    return "contem_1pp"


def taxa_falha_replicas(falhou: np.ndarray, sujeito_img: np.ndarray, M: np.ndarray) -> tuple[float, np.ndarray]:
    """Seção 4.8: réplica = Σ m[s]·f[s] / Σ m[s]·n[s]."""
    S = M.shape[1]
    f = np.bincount(sujeito_img[falhou], minlength=S).astype(np.float64)
    n = np.bincount(sujeito_img, minlength=S).astype(np.float64)
    num = M.astype(np.float64) @ f
    den = M.astype(np.float64) @ n
    with np.errstate(invalid="ignore", divide="ignore"):
        rep = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return float(f.sum() / n.sum()) if n.sum() else float("nan"), rep


def sujeito_das_imagens(pares: layout.PairSet) -> np.ndarray:
    suj, _olho, _arq = comum.sujeito_e_olho(pares.image_ids)
    idx = np.searchsorted(np.asarray(pares.subjects).astype(str), suj.astype(str))
    return idx.astype(np.int64)


# ============================================================================
# Regra de corte (seção 9)
# ============================================================================

def regra_de_corte(tempo_s: Mapping[tuple[str, str], float], n_imagens: Mapping[str, int],
                   limite_h: float, ordem: Sequence[Sequence[Sequence[str]]]) -> dict:
    """T = extração projetada nos dois comparadores; com T ≤ 24 h roda tudo; senão corta na ordem fixada.

    O X08 é o primeiro corte do plano e não entra em T. Se o ArcIris no Thousand, sozinho, passar de 24 h, o bloco
    para antes de qualquer escore.
    """
    horas = {k: float(v) * int(n_imagens[k[1]]) / 3600.0 for k, v in tempo_s.items()}
    total = sum(horas.values())
    out: dict[str, Any] = {"horas_por_braco": {f"{m}/{b}": h for (m, b), h in horas.items()}, "T_inicial_h": total,
                           "limite_h": float(limite_h), "cortados": ["x08 (primeiro corte do plano)"],
                           "bloco_para": False}
    if horas.get(("arciris", "thousand"), 0.0) > float(limite_h):
        out.update(bloco_para=True, T_final_h=total, motivo="a extração do ArcIris no Thousand, sozinha, passa do limite")
        return out
    ativos = dict(horas)
    for passo in ordem:
        if sum(ativos.values()) <= float(limite_h):
            break
        for m, b in passo:
            if (m, b) in ativos:
                del ativos[(m, b)]
                out["cortados"].append(f"{m}/{b}")
    out["T_final_h"] = sum(ativos.values())
    out["bracos_que_rodam"] = sorted(f"{m}/{b}" for m, b in ativos)
    return out


def bracos_cortados(ex: ExecucaoX07) -> set[tuple[str, str]]:
    """Braços cortados pelo piloto (``etapas/piloto/piloto.json``). Sem piloto, nenhum braço pode rodar."""
    p = ex.dir_bloco / "etapas" / "piloto" / "piloto.json"
    if not p.is_file():
        raise TravaRecusou("o piloto ainda não rodou: a regra de corte da seção 9 precisa do tempo medido")
    dados = json.loads(p.read_text(encoding="utf-8"))
    corte = dados["corte"]
    if corte.get("bloco_para"):
        raise TravaRecusou(f"o bloco para por custo (seção 9): {corte.get('motivo')}")
    return {tuple(c.split("/")) for c in corte["cortados"] if "/" in c}


def bases_extraidas(ex: ExecucaoX07, metodo: str) -> list[str]:
    return [b for b in BASES if (pasta_da_extracao(ex, metodo, b) / "templates.npz").is_file()]


# ============================================================================
# Controle com listas e dicionários
# ============================================================================

def _controle(self: ExecucaoX07, nome: str, obtido: Any, esperado: Any, tolerancia: float = 0.0, fonte: str = "") -> None:
    """``comum.Execucao.controle`` que também compara listas, tuplas e dicionários (por igualdade)."""
    def ausente(v: Any) -> bool:
        return v is None or (isinstance(v, (float, np.floating)) and not math.isfinite(float(v)))

    if ausente(obtido) or ausente(esperado):
        ok, diff = ausente(obtido) and ausente(esperado), None
    elif isinstance(obtido, (str, bool, np.bool_, list, tuple, dict)) or \
            isinstance(esperado, (str, bool, np.bool_, list, tuple, dict)):
        o = list(obtido) if isinstance(obtido, tuple) else obtido
        e = list(esperado) if isinstance(esperado, tuple) else esperado
        ok, diff = o == e, None
    else:
        diff = abs(float(obtido) - float(esperado))
        ok = diff <= float(tolerancia)
    self._controles.append({"nome": nome, "obtido": obtido, "esperado": esperado, "tolerancia": float(tolerancia),
                            "diferenca": diff, "fonte": fonte, "ok": bool(ok)})
    if not ok:
        self._gravar_procedencia(concluida=False, resumo={"erro": f"controle falhou: {nome}"})
        raise ControleFalhou(f"controle falhou: {nome}: obtido {obtido!r}, esperado {esperado!r} (tolerância "
                             f"{tolerancia}; fonte: {fonte or 'n/d'}). Nenhum número novo é gravado.")


ExecucaoX07.controle = _controle  # type: ignore[assignment]


# ============================================================================
# Entradas registradas do E1
# ============================================================================

class Registrados:
    """Escores, pares e tabelas publicados que o bloco lê (seção 4.1), com cache e registro como entradas."""

    def __init__(self, ex: ExecucaoX07) -> None:
        self.ex = ex
        self.cfg = ex.cfg
        self.n_folds = int(ex.parametros["incerteza"]["n_folds"])
        self._pares: dict[str, layout.PairSet] = {}

    def pares(self, nome: str) -> layout.PairSet:
        if nome not in self._pares:
            self._pares[nome] = self.ex.pares(nome)
        return self._pares[nome]

    def esquecer(self, nome: str) -> None:
        self._pares.pop(nome, None)

    def escore(self, fold: int, sistema: str, conjunto: str) -> tuple[np.ndarray, dict]:
        path = layout.scores_path(self.cfg, fold, sistema, conjunto)
        return self.ex.escores_de(path)

    def escore_variante(self, variante: str, fold: int, conjunto: str) -> np.ndarray:
        path = _abs(self.cfg, self.cfg.paths.artifacts) / "e1_variantes" / variante / layout.rep_tag(fold) / \
            f"scores_{variante}_{conjunto}.npz"
        return self.ex.escores_de(path)[0]

    def csv(self, rel: str) -> list[dict[str, str]]:
        return comum.linhas_csv(self.ex.entrada(raiz(self.cfg) / rel))


def _escores_de(self: ExecucaoX07, path: Path | str) -> tuple[np.ndarray, dict]:
    p = self.entrada(path)
    return common.load_scores(p)


ExecucaoX07.escores_de = _escores_de  # type: ignore[attr-defined]


# ============================================================================
# Controles de regressão R0 a R8 (seção 5)
# ============================================================================

def controle_r0(ex: ExecucaoX07) -> None:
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
    ex.conferir("R0", "repetition_seeds(20261215, 8)", repetition_seeds(comum.SEMENTE_BASE, 8),
                [int(v) for v in sem["repetition_seeds_20261215_8"]], 0.0, "seção 5, R0")
    n_folds = int(p["incerteza"]["n_folds"])
    ex.conferir("R0", "fold_bootstrap_seeds(20261215, 5)", fold_bootstrap_seeds(comum.SEMENTE_BASE, n_folds),
                [int(v) for v in sem["repetition_seeds_20261215_8"][:n_folds]], 0.0, "seção 4.8")
    conj = p["incerteza"]["sementes_conjuntas"]
    todas = repetition_seeds(comum.SEMENTE_BASE, 8)
    ex.conferir("R0", "semente conjunta do Interval", int(conj["interval"]), todas[6], 0.0, "seção 4.8")
    ex.conferir("R0", "semente conjunta do Lamp", int(conj["lamp"]), todas[7], 0.0, "seção 4.8")
    nomes = ("i10_i11", "i12", "piloto", "segundo_codigo")
    for i, nome in enumerate(nomes):
        ex.conferir("R0", f"semente X07 i={i} ({nome})", semente_do_bloco(107, i), int(sem[nome]), 0.0, "seção 4.9")
    ex.conferir("R0", "sementes X08", [semente_do_bloco(108, i) for i in range(4)], [int(v) for v in sem["x08"]], 0.0,
                "seção 4.9")
    oito = [semente_do_bloco(107, i) for i in range(4)] + [semente_do_bloco(108, i) for i in range(4)]
    ex.booleano("R0", "as oito sementes são distintas e não coincidem com 20261215 nem com repetition_seeds",
                len(set(oito)) == 8 and not (set(oito) & ({comum.SEMENTE_BASE} | set(todas))), "seção 4.9")


def controle_r1(ex: ExecucaoX07, reg: Registrados) -> None:
    p = ex.parametros["controles"]["r1"]
    n_folds = reg.n_folds
    for nome in conjuntos_de_teste(n_folds):
        path = layout.pairs_path(ex.cfg, nome)
        pares = reg.pares(nome)
        esp = p["pares"][nome]
        obt = {"pares": pares.n_pairs, "genuinos": pares.n_genuine, "impostores": pares.n_impostor,
               "imagens": int(len(pares.image_ids)), "individuos": int(len(pares.subjects))}
        for k, v in esp.items():
            ex.conferir("R1", f"{nome}: {k}", obt[k], int(v), 0.0, "seção 4.1")
        sha = comum.sha256_arquivo(path)
        ex.conferir("R1", f"{nome}: início do SHA-256", sha[:8], str(p["prefixos_sha256"][nome]), 0.0, "seção 4.1")
        folds = [fold_do_conjunto(nome)] if fold_do_conjunto(nome) is not None else list(range(n_folds))
        for k in folds:
            for sis in (SISTEMA_A, SISTEMA_B):
                _s, meta = reg.escore(k, sis, nome)
                ex.conferir("R1", f"{nome} fold {k} {sis}: meta.pairs_sha256", str(meta.get("pairs_sha256")), sha, 0.0,
                            "artifacts/full/e1")
        reg.esquecer(nome)
    from irisauth.baseline.codes import codes_file

    for base in BASES:
        cpath = codes_file(ex.cfg, base)
        ex.entrada(cpath)
        sha = comum.sha256_arquivo(cpath)
        ex.conferir("R1", f"codes.npz {base}: início do SHA-256", sha[:8], str(p["codes_prefixos_sha256"][base]), 0.0,
                    "seção 4.1")
        conjuntos = [layout.thousand_pairset_name("test", k) for k in range(n_folds)] if base == "thousand" \
            else [CONJUNTO_DA_BASE[base]]
        for nome in conjuntos:
            folds = [fold_do_conjunto(nome)] if base == "thousand" else list(range(n_folds))
            ref = None
            for k in folds:
                s, meta = reg.escore(k, SISTEMA_B, nome)
                ex.conferir("R1", f"{nome} fold {k} openiris: meta.codes_sha256", str(meta.get("codes_sha256")), sha, 0.0,
                            "artifacts/full/e1")
                if base != "thousand":
                    if ref is None:
                        ref = s
                    ex.booleano("R1", f"{nome}: escores de B iguais nos folds (fold {k})",
                                np.array_equal(ref, s, equal_nan=True), "condição para C − B ser um bootstrap só")


def controle_r2(ex: ExecucaoX07, reg: Registrados) -> None:
    rel = f"{ex.parametros['entradas']['resultados_e1']}/metricas_por_fold.csv"
    linhas = reg.csv(rel)
    ex.conferir("R2", "linhas de metricas_por_fold.csv", len(linhas),
                int(reg.n_folds * 3 * 2 * 2 * 4), 0.0, rel)
    tol = float(ex.parametros["controles"]["tolerancia_taxas"])
    for exm in ex.parametros["controles"]["r2"]["exemplos"]:
        alvo = [r for r in linhas if int(r["fold"]) == int(exm["fold"]) and r["dataset"] == exm["dataset"]
                and r["system"] == exm["system"] and r["nan_policy"] == exm["nan_policy"] and r["metric"] == exm["metric"]]
        ex.conferir("R2", f"exemplo da especificação {exm}", float(alvo[0]["value"]) if alvo else None,
                    float(exm["value"]), tol, rel)
    grupos: dict[tuple[int, str, str], list[dict]] = {}
    for r in linhas:
        grupos.setdefault((int(r["fold"]), r["pairset"], r["system"]), []).append(r)
    for (k, nome, sis), rs in sorted(grupos.items()):
        pares = reg.pares(nome)
        s, _meta = reg.escore(k, sis, nome)
        por_politica = {pol: metricas_do_bloco(s, pares.label, pol, (0.01, 0.001)) for pol in ("reject", "omit")}
        for r in rs:
            m = por_politica[r["nan_policy"]]
            ex.conferir("R2", f"fold {k} {nome} {sis} {r['nan_policy']} {r['metric']}", m[r["metric"]],
                        float(r["value"]), tol, rel)
            ev = m["_n"]
            ex.conferir("R2", f"fold {k} {nome} {sis}: n_genuine", ev["n_genuinos"], int(r["n_genuine"]), 0.0, rel)
            ex.conferir("R2", f"fold {k} {nome} {sis}: n_impostor", ev["n_impostores"], int(r["n_impostor"]), 0.0, rel)
            ex.conferir("R2", f"fold {k} {nome} {sis}: n_subjects", int(len(pares.subjects)), int(r["n_subjects"]), 0.0,
                        rel)
        if fold_do_conjunto(nome) is not None:
            reg.esquecer(nome)


def _linha(linhas: Sequence[Mapping[str, str]], **filtro: str) -> dict[str, str] | None:
    for r in linhas:
        if all(str(r.get(k)) == str(v) for k, v in filtro.items()):
            return dict(r)
    return None


def _conferir_estimativa(ex: ExecucaoX07, codigo: str, nome: str, est: Estimate, esperado: Sequence[float],
                         escala: float, fonte: str) -> None:
    tol = float(ex.parametros["controles"]["tolerancia_taxas"])
    for rotulo_v, obt, esp in (("estimativa", est.estimate, esperado[0]), ("ic_baixo", est.ci_low, esperado[1]),
                               ("ic_alto", est.ci_high, esperado[2])):
        ex.conferir(codigo, f"{nome}: {rotulo_v}", escala * float(obt), float(esp), tol, fonte)


def controle_r3(ex: ExecucaoX07, reg: Registrados) -> None:
    p = ex.parametros
    inc = p["incerteza"]
    n_boot, ci = int(inc["n_boot"]), float(inc["ci_level"])
    sementes = fold_bootstrap_seeds(int(inc["semente_bootstrap"]), reg.n_folds)
    base = p["entradas"]["resultados_e1"]
    ni = reg.csv(f"{base}/nao_inferioridade.csv")
    bs = reg.csv(f"{base}/bootstrap.csv")
    esp = p["controles"]["r3"]
    rej, com = [], []
    for k in range(reg.n_folds):
        nome = layout.thousand_pairset_name("test", k)
        pares = reg.pares(nome)
        a, _ = reg.escore(k, SISTEMA_A, nome)
        b, _ = reg.escore(k, SISTEMA_B, nome)
        d = diferenca_fold(a, b, pares, ("eer",), "reject", sementes[k], n_boot, ci)
        rej.append(d)
        am, bm = mascarar(a, b)
        com.append(diferenca_fold(am, bm, pares, ("eer",), "omit", sementes[k], n_boot, ci))
        r = _linha(ni, scope=f"fold{k}", analysis="independent")
        _conferir_estimativa(ex, "R3", f"Fold {k + 1} reject (nao_inferioridade.csv)", d.diff["eer"],
                             [float(r["diff_pp"]), float(r["ci_low_pp"]), float(r["ci_high_pp"])], 100.0,
                             f"{base}/nao_inferioridade.csv")
        _conferir_estimativa(ex, "R3", f"Fold {k + 1} reject (especificação)", d.diff["eer"],
                             esp["folds_reject_pp"][k], 100.0, "seção 5, R3")
        rb = _linha(bs, scope=f"fold{k}", dataset="thousand", analysis="independent", nan_policy="reject", group="diff",
                    metric="eer")
        _conferir_estimativa(ex, "R3", f"Fold {k + 1} reject (bootstrap.csv)", d.diff["eer"],
                             [float(rb["estimate"]), float(rb["ci_low"]), float(rb["ci_high"])], 1.0,
                             f"{base}/bootstrap.csv")
        reg.esquecer(nome)
    agg = agregado_independente(rej, ci)
    r = _linha(ni, scope="aggregate", analysis="independent")
    _conferir_estimativa(ex, "R3", "agregado reject", agg.diff["eer"],
                         [float(r["diff_pp"]), float(r["ci_low_pp"]), float(r["ci_high_pp"])], 100.0,
                         f"{base}/nao_inferioridade.csv")
    _conferir_estimativa(ex, "R3", "agregado reject (especificação)", agg.diff["eer"], esp["agregado_reject_pp"], 100.0,
                         "seção 5, R3")
    aggc = agregado_independente(com, ci)
    r = _linha(ni, scope="aggregate", analysis="common")
    _conferir_estimativa(ex, "R3", "agregado pares em comum", aggc.diff["eer"],
                         [float(r["diff_pp"]), float(r["ci_low_pp"]), float(r["ci_high_pp"])], 100.0,
                         f"{base}/nao_inferioridade.csv")
    _conferir_estimativa(ex, "R3", "agregado pares em comum (especificação)", aggc.diff["eer"], esp["agregado_comum_pp"],
                         100.0, "seção 5, R3")
    for base_ds in ("interval", "lamp"):
        nome = CONJUNTO_DA_BASE[base_ds]
        pares = reg.pares(nome)
        M = multiplicidades_conjuntas(pares, int(inc["sementes_conjuntas"][base_ds]), n_boot)
        a_list = [reg.escore(k, SISTEMA_A, nome)[0] for k in range(reg.n_folds)]
        b, _ = reg.escore(0, SISTEMA_B, nome)
        d = diferenca_conjunta(a_list, [b], pares, M, ("eer",), "reject", int(inc["sementes_conjuntas"][base_ds]), ci)
        rb = _linha(bs, scope="aggregate", dataset=base_ds, analysis="joint", nan_policy="reject", group="diff",
                    metric="eer")
        _conferir_estimativa(ex, "R3", f"{base_ds} reject, conjunto (bootstrap.csv)", d.diff["eer"],
                             [float(rb["estimate"]), float(rb["ci_low"]), float(rb["ci_high"])], 1.0,
                             f"{base}/bootstrap.csv")
        _conferir_estimativa(ex, "R3", f"{base_ds} reject, conjunto (especificação)", d.diff["eer"],
                             esp[f"{base_ds}_reject"], 1.0, "seção 5, R3")
        reg.esquecer(nome)


def controle_r4(ex: ExecucaoX07, reg: Registrados) -> None:
    p = ex.parametros
    inc = p["incerteza"]
    n_boot, ci = int(inc["n_boot"]), float(inc["ci_level"])
    sementes = fold_bootstrap_seeds(int(inc["semente_bootstrap"]), reg.n_folds)
    var = str(p["entradas"]["variante_r4"])
    rel = f"{p['entradas']['resultados_e1']}/exploratorio_variantes_bootstrap.csv"
    linhas = reg.csv(rel)
    esp = p["controles"]["r4"]
    va, vb = [], []
    for k in range(reg.n_folds):
        nome = layout.thousand_pairset_name("test", k)
        pares = reg.pares(nome)
        v = reg.escore_variante(var, k, nome)
        a, _ = reg.escore(k, SISTEMA_A, nome)
        b, _ = reg.escore(k, SISTEMA_B, nome)
        va.append(diferenca_fold(v, a, pares, ("eer",), "reject", sementes[k], n_boot, ci))
        vb.append(diferenca_fold(v, b, pares, ("eer",), "reject", sementes[k], n_boot, ci))
        reg.esquecer(nome)
    resultados = {("thousand", "vs_cnn"): agregado_independente(va, ci),
                  ("thousand", "vs_openiris"): agregado_independente(vb, ci)}
    for base_ds in ("interval", "lamp"):
        nome = CONJUNTO_DA_BASE[base_ds]
        pares = reg.pares(nome)
        sem = int(inc["sementes_conjuntas"][base_ds])
        M = multiplicidades_conjuntas(pares, sem, n_boot)
        v_list = [reg.escore_variante(var, k, nome) for k in range(reg.n_folds)]
        a_list = [reg.escore(k, SISTEMA_A, nome)[0] for k in range(reg.n_folds)]
        b_list = [reg.escore(k, SISTEMA_B, nome)[0] for k in range(reg.n_folds)]
        resultados[(base_ds, "vs_cnn")] = diferenca_conjunta(v_list, a_list, pares, M, ("eer",), "reject", sem, ci)
        resultados[(base_ds, "vs_openiris")] = diferenca_conjunta(v_list, b_list, pares, M, ("eer",), "reject", sem, ci)
        reg.esquecer(nome)
    for (base_ds, comp), d in resultados.items():
        r = _linha(linhas, variant=var, scope="aggregate", dataset=base_ds, comparison=comp, nan_policy="reject",
                   group="diff", metric="eer")
        _conferir_estimativa(ex, "R4", f"{var} {comp} {base_ds}", d.diff["eer"],
                             [float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"])], 1.0, rel)
        _conferir_estimativa(ex, "R4", f"{var} {comp} {base_ds} (especificação)", d.diff["eer"], esp[base_ds][comp], 1.0,
                             "seção 5, R4")


def controle_r5(ex: ExecucaoX07, reg: Registrados) -> None:
    from irisauth.experiments.complementar import validacao_b

    p = ex.parametros
    rel = p["entradas"]["limiares_b_validacao"]
    linhas = reg.csv(rel)
    tol = float(p["controles"]["tolerancia_taxas"])
    ex.conferir("R5", "linhas de limiares_b_validacao.csv", len(linhas), reg.n_folds * 2 * 3, 0.0, rel)
    for k in range(reg.n_folds):
        nome = layout.thousand_pairset_name("val", k)
        pares = reg.pares(nome)
        s, _ = ex.escores_de(raiz(ex.cfg) / str(p["entradas"]["escores_b_validacao"]).format(k=k))
        g, i = biometric.split_scores(s, pares.label)
        for row in validacao_b.linhas_do_fold(k, g, i, (0.01, 0.001), ("reject", "omit")):
            r = _linha(linhas, fold=k, politica=row["politica"], chave=row["chave"])
            for c in ("limiar", "fmr_validacao", "fnmr_validacao"):
                ex.conferir("R5", f"Fold {k + 1} {row['politica']} {row['chave']}: {c}", row[c], float(r[c]), tol, rel)
            for c in ("falsos_aceites_validacao", "genuinos_com_escore", "genuinos_sem_escore", "impostores_com_escore",
                      "impostores_sem_escore"):
                ex.conferir("R5", f"Fold {k + 1} {row['politica']} {row['chave']}: {c}", int(row[c]), int(r[c]), 0.0, rel)
        reg.esquecer(nome)
    exm = p["controles"]["r5"]["exemplo"]
    r = _linha(linhas, fold=exm["fold"], politica=exm["politica"], chave=exm["chave"])
    ex.conferir("R5", "exemplo da especificação", float(r["limiar"]) if r else None, float(exm["limiar"]), tol, rel)


def controle_r6(ex: ExecucaoX07, reg: Registrados) -> None:
    from irisauth.baseline.codes import codes_file, load_codes

    p = ex.parametros["controles"]["r6"]
    rel = f"{ex.parametros['entradas']['resultados_e1']}/falhas_extracao.csv"
    linhas = reg.csv(rel)
    for base in BASES:
        codes = load_codes(codes_file(ex.cfg, base))
        ok = dict(zip(codes.image_ids.astype(str), codes.ok))
        conjuntos = [layout.thousand_pairset_name("test", k) for k in range(reg.n_folds)] if base == "thousand" \
            else [CONJUNTO_DA_BASE[base]]
        for j, nome in enumerate(conjuntos):
            pares = reg.pares(nome)
            k = fold_do_conjunto(nome) or 0
            s, _ = reg.escore(k, SISTEMA_B, nome)
            gen = pares.label == 1
            obt = {"imagens_sem_template": int(sum(not ok[str(i)] for i in pares.image_ids)),
                   "genuinos_sem_comparacao": int(np.isnan(s[gen]).sum()),
                   "impostores_sem_comparacao": int(np.isnan(s[~gen]).sum())}
            for chave, valor in obt.items():
                esperado = p[chave][base][j] if base == "thousand" else p[chave][base]
                ex.conferir("R6", f"{nome}: {chave}", valor, int(esperado), 0.0, "seção 5, R6")
            r = _linha(linhas, fold=k, pairset=nome, system=SISTEMA_B)
            ex.conferir("R6", f"{nome}: n_images_without_template (CSV)", obt["imagens_sem_template"],
                        int(r["n_images_without_template"]), 0.0, rel)
            ex.conferir("R6", f"{nome}: n_genuine_not_compared (CSV)", obt["genuinos_sem_comparacao"],
                        int(r["n_genuine_not_compared"]), 0.0, rel)
            ex.conferir("R6", f"{nome}: n_impostor_not_compared (CSV)", obt["impostores_sem_comparacao"],
                        int(r["n_impostor_not_compared"]), 0.0, rel)
            reg.esquecer(nome)


def controle_r7(ex: ExecucaoX07, reg: Registrados) -> None:
    for nome in (layout.thousand_pairset_name("test", 0), "lamp_all"):
        pares = reg.pares(nome)
        s = pontuar_openiris(ex.cfg, base_do_conjunto(nome), pares.image_ids, pares.idx_a, pares.idx_b,
                             threads=int(ex.parametros["casamento"]["threads"]))
        gravado, _ = reg.escore(0, SISTEMA_B, nome)
        ex.booleano("R7", f"casador de B em lista qualquer reproduz {nome}", np.array_equal(s, gravado, equal_nan=True),
                    "artifacts/full/e1")
        reg.esquecer(nome)


def selecao_mesmo_lado(pares: layout.PairSet) -> np.ndarray:
    """Definição 4 do bloco C06: todos os genuínos e os impostores do mesmo lado (``e1_uso.mascara_mesmo_lado``)."""
    from irisauth.experiments.complementar import e1_uso

    _suj, lado, _arq = comum.sujeito_e_olho(pares.image_ids)
    return e1_uso.mascara_mesmo_lado(pares.label, lado, pares.idx_a, pares.idx_b)


def controle_r8(ex: ExecucaoX07, reg: Registrados) -> None:
    p = ex.parametros
    inc = p["incerteza"]
    n_boot, ci = int(inc["n_boot"]), float(inc["ci_level"])
    sementes = fold_bootstrap_seeds(int(inc["semente_bootstrap"]), reg.n_folds)
    esp = p["controles"]["r8"]
    rel = p["entradas"]["impostores_por_lado"]
    linhas = reg.csv(rel)
    rej, com = [], []
    for k in range(reg.n_folds):
        nome = layout.thousand_pairset_name("test", k)
        pares = reg.pares(nome)
        sel = selecao_mesmo_lado(pares)
        ex.conferir("R8", f"Fold {k + 1}: impostores do mesmo lado", int((sel & (pares.label == 0)).sum()),
                    int(esp["impostores_por_fold"]), 0.0, "seção 5, R8")
        a, _ = reg.escore(k, SISTEMA_A, nome)
        b, _ = reg.escore(k, SISTEMA_B, nome)
        rej.append(diferenca_fold(a, b, pares, ("eer",), "reject", sementes[k], n_boot, ci, sel))
        am, bm = mascarar(a, b)
        com.append(diferenca_fold(am, bm, pares, ("eer",), "omit", sementes[k], n_boot, ci, sel))
        reg.esquecer(nome)
    agr, agc = agregado_independente(rej, ci), agregado_independente(com, ci)
    tol = float(p["controles"]["tolerancia_taxas"])
    ex.conferir("R8", "EER de A, reject, mesmo lado", agr.x["eer"].estimate, float(esp["eer_a_reject"]), tol,
                "seção 5, R8")
    _conferir_estimativa(ex, "R8", "A − B reject, mesmo lado (especificação)", agr.diff["eer"], esp["a_menos_b_reject"],
                         1.0, "seção 5, R8")
    _conferir_estimativa(ex, "R8", "A − B pares em comum, mesmo lado (especificação)", agc.diff["eer"],
                         esp["a_menos_b_comum"], 1.0, "seção 5, R8")
    for comp, d in (("cnn_x_openiris_reject", agr), ("cnn_x_openiris_pares_em_comum", agc)):
        r = _linha(linhas, escopo="agregado", comparacao=comp, leitura="mesmo_lado", grupo="diff", metrica="eer")
        _conferir_estimativa(ex, "R8", f"{comp} (CSV)", d.diff["eer"],
                             [float(r["estimativa"]), float(r["ic_inf"]), float(r["ic_sup"])], 1.0, rel)
        ra = _linha(linhas, escopo="agregado", comparacao=comp, leitura="mesmo_lado", grupo="a", metrica="eer")
        ex.conferir("R8", f"{comp}: EER de A (CSV)", d.x["eer"].estimate, float(ra["estimativa"]), tol, rel)


def fotografar_arvores(cfg, params: Mapping[str, Any]) -> list[dict]:
    """I14: lista de arquivos, tamanhos e SHA-256 das árvores registradas."""
    linhas = []
    for rel in params["entradas"]["arvores_registradas"]:
        base = raiz(cfg) / rel
        if not base.exists():
            linhas.append({"arvore": rel, "caminho": "", "bytes": None, "sha256": "ausente"})
            continue
        for p in sorted(q for q in base.rglob("*") if q.is_file()):
            linhas.append({"arvore": rel, "caminho": str(p.relative_to(raiz(cfg))), "bytes": p.stat().st_size,
                           "sha256": comum.sha256_arquivo(p)})
    return linhas


def pastas_proibidas_em_complementar(cfg, params: Mapping[str, Any]) -> list[str]:
    achadas = []
    for rel in params["entradas"]["arvores_complementares"]:
        for nome in ("x07_comparadores", "x08_osiris"):
            if (raiz(cfg) / rel / nome).exists():
                achadas.append(f"{rel}/{nome}")
    return achadas


# ============================================================================
# Etapa controles
# ============================================================================

def etapa_controles(ex: ExecucaoX07) -> dict:
    travas = aplicar_travas(ex.cfg, ex.parametros, "controles")
    ex.extras["travas"] = travas
    reg = Registrados(ex)
    for nome, f in (("R0", controle_r0), ("R1", controle_r1), ("R2", controle_r2), ("R3", controle_r3),
                    ("R4", controle_r4), ("R5", controle_r5), ("R6", controle_r6), ("R7", controle_r7),
                    ("R8", controle_r8)):
        log.info("controles: %s", nome)
        f(ex) if nome == "R0" else f(ex, reg)
    arvores = fotografar_arvores(ex.cfg, ex.parametros)
    proib = pastas_proibidas_em_complementar(ex.cfg, ex.parametros)
    ex.conferir("I14", "nenhuma pasta x07_comparadores nem x08_osiris nas árvores complementares (antes)", proib, [],
                0.0, "seção 5, I14")
    ex.csv("arvores_antes.csv", arvores, ["arvore", "caminho", "bytes", "sha256"])
    ex.csv("controles.csv", linhas_de_controle(ex.controles))
    proc = ex.finalizar({"controles": len(ex.controles), "arvores_arquivos": len(arvores)})
    return {"controles": len(ex.controles), "procedencia": str(proc)}


def linhas_de_controle(controles: Sequence[Mapping[str, Any]]) -> list[dict]:
    out = []
    for c in controles:
        nome = str(c.get("nome", ""))
        out.append({"controle": nome.split(":", 1)[0], "nome": nome, "obtido": json.dumps(common.to_jsonable(c.get("obtido")),
                    ensure_ascii=False), "esperado": json.dumps(common.to_jsonable(c.get("esperado")), ensure_ascii=False),
                    "tolerancia": c.get("tolerancia"), "diferenca": c.get("diferenca"), "fonte": c.get("fonte"),
                    "resultado": "passou" if c.get("ok") else "falhou"})
    return out


# ============================================================================
# Etapa instalacao (I1 a I9)
# ============================================================================

def ler_lock(path: Path) -> dict[str, str]:
    out = {}
    for linha in path.read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s\\]+)", linha)
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


def verificar_pip(ex: ExecucaoX07) -> dict:
    """``pip check`` do ``.venv-cvrl`` (I3), sem rede (dentro do mesmo perfil do ``sandbox-exec``)."""
    params = ex.parametros
    python = _abs(ex.cfg, params["ambiente"]["python"])
    can = preparar_canarios(ex)
    perfil = perfil_sandbox(ex.dir_artefatos, raiz(ex.cfg), Path(can["pasta_leitura"]))
    cmd = [str(params["ambiente"]["sandbox_exec"]), "-p", perfil, str(python), "-I", "-m", "pip",
           "--disable-pip-version-check", "--no-cache-dir", "check"]
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/nonexistent"), "TMPDIR": str(ex.dir_tmp) + os.sep}
    r = subprocess.run(cmd, env=env, cwd=str(ex.dir_tmp), capture_output=True, text=True, timeout=300)
    return {"codigo": r.returncode, "saida": (r.stdout + r.stderr)[-2000:]}


def conferir_terceiros_no_modulo(ex: ExecucaoX07) -> None:
    """I1 e I2 do lado do projeto: tamanho e SHA-256 de cada arquivo de D1 a D8 e os .py das pastas de método."""
    params = ex.parametros
    raiz_cvrl, raiz_pesos = pasta_terceiros(ex.cfg, params)
    for a in params["cvrl"]["arquivos_sha256"]:
        p = raiz_cvrl / str(a["caminho"])
        ok = p.is_file() and not p.is_symlink()
        ex.conferir("I1", f"{a['caminho']}: tamanho", p.stat().st_size if ok else None, int(a["bytes"]), 0.0,
                    "seção 4.2")
        ex.conferir("I1", f"{a['caminho']}: SHA-256", comum.sha256_arquivo(p) if ok else None, str(a["sha256"]), 0.0,
                    "chegada_github.json")
    for metodo in METODOS:
        pasta = raiz_cvrl / params["cvrl"]["pastas_metodo"][metodo]
        achados = sorted(str(q.relative_to(pasta)) for q in pasta.rglob("*.py"))
        ex.conferir("I1", f"{metodo}: arquivos .py da pasta do método", achados,
                    sorted(params["cvrl"]["py_permitidos"][metodo]), 0.0, "seção 4.3, item 7")
        extras = sorted(str(q.relative_to(pasta)) for q in pasta.rglob("*")
                        if q.name == "__pycache__" or q.suffix in (".pyc", ".pyo", ".so", ".pyd", ".dylib"))
        ex.conferir("I1", f"{metodo}: nenhum __pycache__, .pyc ou .so", extras, [], 0.0, "seção 4.3, item 7")
    for pz in params["cvrl"]["pesos_sha256"]:
        p = raiz_pesos / str(pz["arquivo"])
        ex.conferir("I2", f"{pz['item']} {pz['arquivo']}: tamanho", p.stat().st_size if p.is_file() else None,
                    int(pz["bytes"]), 0.0, "chegada_drive.json")
        ex.conferir("I2", f"{pz['item']} {pz['arquivo']}: SHA-256", comum.sha256_arquivo(p) if p.is_file() else None,
                    str(pz["sha256"]), 0.0, "chegada_drive.json")


def etapa_instalacao(ex: ExecucaoX07) -> dict:
    params = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, params, "instalacao")
    conferir_terceiros_no_modulo(ex)
    respostas = {}
    for metodo in METODOS:
        saida = ex.dir_artefatos / "controles" / "instalacao" / metodo
        saida.mkdir(parents=True, exist_ok=True)
        (saida / "resposta.json").unlink(missing_ok=True)
        pedido = montar_pedido(ex, metodo, "instalacao", saida)
        codigo, resp = ex.lancador(ex, pedido, saida / "trabalhador.log")
        if resp is None or codigo != 0 or not resp.get("ok"):
            cont = (resp or {}).get("contingencia")
            raise TrabalhadorFalhou(f"instalação do {metodo} parou ({'contingência ' + cont + ': ' if cont else ''}"
                                    f"{(resp or {}).get('erro', codigo)})")
        respostas[metodo] = resp
    lock = ler_lock(_abs(ex.cfg, params["ambiente"]["lock"]))
    ex.entrada(_abs(ex.cfg, params["ambiente"]["lock"]))
    for metodo, resp in respostas.items():
        versoes = {k.lower(): v for k, v in resp["versoes"].items()}
        for pacote, versao in lock.items():
            ex.conferir("I3", f"{metodo}: versão de {pacote}", versoes.get(pacote), versao, 0.0, "requirements/cvrl.lock.txt")
        ex.conferir("I3", f"{metodo}: módulos depois da carga sem modules.utils e modules.transform",
                    [m for m in resp["carga"]["modulos_depois_da_carga"] if m in ("modules.utils", "modules.transform")],
                    [], 0.0, "seção 4.3, item 7")
        sb = resp["sandbox"]
        for chave in ("rede", "escrita_fora", "leitura_negada"):
            ex.booleano("I4", f"{metodo}: {chave} falha com PermissionError ({sb.get(chave)})",
                        str(sb.get(chave, "")).startswith("PermissionError"), "seção 4.3, item 6")
        ex.conferir("I4", f"{metodo}: gravação na pasta temporária", sb.get("escrita_permitida"), "gravou", 0.0,
                    "seção 4.3, item 6")
        ex.booleano("I5", f"{metodo}: todas as cargas com weights_only=True",
                    bool(resp["carga"]["torch_load"]) and all(c["weights_only_usado"] for c in resp["carga"]["torch_load"]),
                    "seção 4.3, item 4")
        esperado = params["configuracao_esperada"][metodo]
        ex.conferir("I6", f"{metodo}: chaves e valores da configuração publicada", resp["cfg_lida"], dict(esperado), 0.0,
                    "seção 4.4")
    pip = (ex.verificador_pip or verificar_pip)(ex)
    ex.conferir("I3", "pip check do .venv-cvrl", pip["codigo"], 0, 0.0, "seção 5, I3")
    sin_h = respostas["hdbif"]["sinteticas"]
    sin_a = respostas["arciris"]["sinteticas"]
    tol7 = float(params["controles"]["tolerancia_i7_rad"])
    for k in ("1", "2", "3"):
        ang = sin_a["imagens"][k].get("angulo_rad")
        try:
            ex.booleano("I7", f"ArcIris synthetic{k}: ângulo contra o template publicado ≤ {tol7} rad ({ang})",
                        ang is not None and float(ang) <= tol7, "templates/synthetic*_tmpl.npz")
        except ControleFalhou as exc:
            raise TrabalhadorFalhou(f"contingência K5: o controle I7 falhou ({exc}); nenhuma imagem do CASIA foi lida") \
                from exc
        ex.conferir("I8", f"HDBIF synthetic{k}: forma do código", sin_h["imagens"][k]["forma_codigo"], [5, 48, 512], 0.0,
                    "seção 5, I8")
        ex.conferir("I8", f"HDBIF synthetic{k}: forma da máscara polar", sin_h["imagens"][k]["forma_mascara_polar"],
                    [64, 512], 0.0, "seção 5, I8")
        dif = max(abs(float(u) - float(v)) for chave in ("pupil_xyr", "iris_xyr")
                  for u, v in zip(sin_h["imagens"][k][chave], sin_a["imagens"][k][chave]))
        ex.conferir("I9", f"synthetic{k}: círculos do HDBIF e do ArcIris", dif, 0.0,
                    float(params["controles"]["tolerancia_i9_px"]), "seção 5, I9")
    for par, v in sin_h["distancias"].items():
        ex.booleano("I8", f"HDBIF synthetic {par}: distância em [0, 1] ({v['distancia']})",
                    0.0 <= float(v["distancia"]) <= 1.0, "seção 5, I8")
    resumo_inst = {m: {k: r.get(k) for k in ("versoes", "pesos_inspecao", "sandbox", "carga", "cfg_lida", "importacao",
                                             "memoria_max_bytes", "pasta_do_metodo")} for m, r in respostas.items()}
    ex.json("instalacao.json", {"respostas": resumo_inst, "sinteticas": {"hdbif": sin_h, "arciris": sin_a},
                                "pip_check": pip, "perfil_sandbox": ex.extras.get("perfil_sandbox")})
    ex.csv("controles.csv", linhas_de_controle(ex.controles))
    ex.finalizar({"controles": len(ex.controles)})
    return resumo_inst


# ============================================================================
# Amostras (seção 4.9)
# ============================================================================

def amostra_de_imagens(semente: int, n_por_base: Mapping[str, int], n: int, bases: Sequence[str]
                       ) -> tuple[dict[str, np.ndarray], np.random.Generator]:
    """Bases na ordem dada; em cada uma, ``rng.choice(N, n, replace=False)`` em ordem crescente. Base fora da lista é
    pulada sem consumir números."""
    rng = np.random.default_rng(int(semente))
    out = {}
    for b in bases:
        N = int(n_por_base[b])
        out[b] = np.sort(rng.choice(N, size=min(int(n), N), replace=False))
    return out, rng


def amostra_de_pares(semente: int, conjuntos: Sequence[str], elegiveis_de: Callable[[str], tuple[np.ndarray, np.ndarray]],
                     por_classe: int) -> dict[str, np.ndarray]:
    """Conjuntos na ordem dada; em cada um, genuínos e depois impostores, ``rng.choice(elegíveis, min(1000, n))``."""
    rng = np.random.default_rng(int(semente))
    out = {}
    for nome in conjuntos:
        gen, imp = elegiveis_de(nome)
        partes = []
        for e in (gen, imp):
            e = np.sort(np.asarray(e, dtype=np.int64))
            partes.append(rng.choice(e, size=min(int(por_classe), e.size), replace=False) if e.size else
                          np.zeros(0, dtype=np.int64))
        out[nome] = np.concatenate(partes)
    return out


# ============================================================================
# Etapa piloto
# ============================================================================

def _n_por_base(cfg) -> dict[str, int]:
    return {b: int(len(layout.load_manifest(cfg, b))) for b in BASES}


def _tempos_dos_blocos(pasta: Path) -> np.ndarray:
    vals = []
    for a in sorted((pasta / "blocos").glob("bloco_*.npz")):
        with np.load(a, allow_pickle=False) as z:
            vals.append(np.asarray(z["extract_ms"], dtype=np.float64))
    return np.concatenate(vals) if vals else np.zeros(0)


def etapa_piloto(ex: ExecucaoX07, limite_imagens: int | None = None) -> dict:
    params = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, params, "piloto")
    n_base = _n_por_base(ex.cfg)
    n = int(limite_imagens or params["amostras"]["imagens_piloto"])
    amostras, _rng = amostra_de_imagens(int(params["sementes"]["piloto"]), n_base, n, params["amostras"]["bases_na_ordem"])
    tempos: dict[tuple[str, str], float] = {}
    memoria: dict[str, int] = {}
    for metodo in METODOS:
        for base in params["amostras"]["bases_na_ordem"]:
            saida = ex.dir_tmp / "piloto" / metodo / base
            if saida.exists():
                shutil.rmtree(saida)
            saida.mkdir(parents=True)
            pedido = montar_pedido(ex, metodo, "extrair", saida, manifesto=str(layout.manifest_path(ex.cfg, base)),
                                   raiz_imagens=str(_abs(ex.cfg, ex.cfg.paths.raw)), linhas=[int(i) for i in amostras[base]],
                                   tamanho_bloco=int(params["extracao"]["tamanho_do_bloco"]), base=base, infra=[])
            ex.entrada(layout.manifest_path(ex.cfg, base))
            codigo, resp = ex.lancador(ex, pedido, saida.parent / f"{base}.log")
            exigir_resposta(codigo, resp, f"piloto {metodo}/{base}")
            ms = _tempos_dos_blocos(saida)
            tempos[(metodo, base)] = float(np.nanmean(ms)) / 1000.0 if ms.size else float("nan")
            memoria[f"{metodo}/{base}"] = int(resp.get("memoria_max_bytes") or 0)
            shutil.rmtree(saida)  # os templates do piloto são descartados (seção 9)
    corte = regra_de_corte(tempos, n_base, float(params["corte"]["limite_horas"]), params["corte"]["ordem"])
    payload = {"amostras": {b: [int(i) for i in v] for b, v in amostras.items()},
               "segundos_por_imagem": {f"{m}/{b}": v for (m, b), v in tempos.items()}, "memoria_max_bytes": memoria,
               "n_imagens_por_base": n_base, "corte": corte}
    ex.json("piloto.json", payload)
    ex.finalizar({"corte": corte})
    return payload


# ============================================================================
# Etapa extrair (com a contingência K8)
# ============================================================================

def etapa_extrair(ex: ExecucaoX07, metodo: str, base: str) -> dict:
    params = ex.parametros
    if metodo not in METODOS or base not in BASES:
        raise ErroX07(f"use --sistema em {METODOS} e --base em {BASES}")
    ex.extras["travas"] = aplicar_travas(ex.cfg, params, "extrair")
    if (metodo, base) in bracos_cortados(ex):
        raise TravaRecusou(f"o braço {metodo}/{base} foi cortado pela regra da seção 9 (piloto)")
    manifesto = layout.load_manifest(ex.cfg, base)
    ex.entrada(layout.manifest_path(ex.cfg, base))
    N = len(manifesto)
    saida = pasta_da_extracao(ex, metodo, base)
    saida.mkdir(parents=True, exist_ok=True)
    k8_path = saida / "k8.json"
    k8 = json.loads(k8_path.read_text(encoding="utf-8")) if k8_path.is_file() else {"infra": [], "eventos": []}
    infra = {int(i) for i in k8["infra"]}
    quedas: dict[int, int] = {}
    for e in k8["eventos"]:
        quedas[int(e["linha"])] = quedas.get(int(e["linha"]), 0) + 1
    limite = int(params["extracao"]["limite_infra_por_base"])
    max_lanc = 3 * limite + 5
    for _tentativa in range(max_lanc):
        (saida / "resposta.json").unlink(missing_ok=True)
        pedido = montar_pedido(ex, metodo, "extrair", saida, manifesto=str(layout.manifest_path(ex.cfg, base)),
                               raiz_imagens=str(_abs(ex.cfg, ex.cfg.paths.raw)), linhas=list(range(N)),
                               tamanho_bloco=int(params["extracao"]["tamanho_do_bloco"]), base=base,
                               infra=sorted(infra))
        codigo, resp = ex.lancador(ex, pedido, saida / "extract.log")
        if codigo == 0 and resp is not None and resp.get("ok"):
            break
        if resp is not None and codigo in (1, 2, 3):
            raise TrabalhadorFalhou(f"extração {metodo}/{base} parou: {resp.get('erro')}")
        marcador = saida / "blocos" / "em_andamento.json"
        if not marcador.is_file():
            raise TrabalhadorFalhou(f"extração {metodo}/{base}: o processo caiu (código {codigo}) sem marcador")
        m = json.loads(marcador.read_text(encoding="utf-8"))
        linha = int(m["linha"])
        quedas[linha] = quedas.get(linha, 0) + 1
        k8["eventos"].append({"linha": linha, "bloco": int(m["bloco"]), "codigo_saida": codigo, "em": agora()})
        if quedas[linha] >= 2:
            infra.add(linha)
        k8["infra"] = sorted(infra)
        common.write_json(k8_path, k8)
        if len(infra) > limite:
            raise TrabalhadorFalhou(f"contingência K8: mais de {limite} imagens com o motivo infra em {metodo}/{base}; "
                                    "a extração desta base para e o autor decide (adendo antes de retomar)")
        log.warning("K8: o trabalhador caiu no bloco %s; relançando em processo novo", m["bloco"])
    else:
        raise TrabalhadorFalhou(f"extração {metodo}/{base}: número máximo de lançamentos ({max_lanc})")
    t = montar_templates(ex, metodo, base, manifesto["image_id"].astype(str).tolist())
    ex.booleano("I13", f"{metodo}/{base}: uma linha por imagem do manifesto, na ordem",
                np.array_equal(t.image_ids.astype(str), manifesto["image_id"].astype(str).to_numpy()), "seção 5, I13")
    ex.extras["k8"] = k8
    ex.finalizar({"metodo": metodo, "base": base, "n_imagens": N, "n_infra": len(infra),
                  "templates_sha256": comum.sha256_arquivo(t.path)})
    return {"metodo": metodo, "base": base, "n_imagens": N}


# ============================================================================
# Etapa determinismo (I12)
# ============================================================================

def etapa_determinismo(ex: ExecucaoX07) -> dict:
    params = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, params, "determinismo")
    n_base = _n_por_base(ex.cfg)
    extraidas = {m: bases_extraidas(ex, m) for m in METODOS}
    bases = [b for b in params["amostras"]["bases_na_ordem"] if any(b in v for v in extraidas.values())]
    amostras, rng = amostra_de_imagens(int(params["sementes"]["i12"]), n_base,
                                       int(params["amostras"]["imagens_determinismo"]), bases)
    # DESVIO DA ESPECIFICAÇÃO (seção 5, I12): a ordem embaralhada não tem semente própria; depois das amostras, o
    # mesmo gerador dá uma permutação por base, na ordem Thousand, Lamp, Interval.
    ordens = {b: amostras[b][rng.permutation(amostras[b].size)] for b in bases}
    resultado = {}
    for metodo in METODOS:
        for base in extraidas[metodo]:
            t = ler_templates(pasta_da_extracao(ex, metodo, base) / "templates.npz", metodo, base)
            saida = ex.dir_artefatos / "controles" / "determinismo" / metodo / base
            if saida.exists():
                shutil.rmtree(saida)
            saida.mkdir(parents=True)
            linhas = [int(i) for i in ordens[base]]
            pedido = montar_pedido(ex, metodo, "extrair", saida, manifesto=str(layout.manifest_path(ex.cfg, base)),
                                   raiz_imagens=str(_abs(ex.cfg, ex.cfg.paths.raw)), linhas=linhas,
                                   tamanho_bloco=int(params["amostras"]["imagens_determinismo"]), base=base, infra=[])
            codigo, resp = ex.lancador(ex, pedido, saida / "trabalhador.log")
            exigir_resposta(codigo, resp, f"determinismo {metodo}/{base}")
            b = ler_blocos(saida, len(linhas), int(params["amostras"]["imagens_determinismo"]))
            idx = np.asarray(linhas)
            if metodo == "hdbif":
                iguais = {"status": np.array_equal(b["status"].astype(str), t.status[idx]),
                          "codes": np.array_equal(b["codes"], t.codes[idx]),
                          "masks": np.array_equal(b["masks"], t.masks[idx])}
            else:
                v = b["vectors"].astype(np.float32).copy()
                v[t.motivo[idx] != ""] = np.nan
                iguais = {"motivo": np.array_equal(b["motivo"].astype(str), t.motivo[idx]),
                          "vectors": np.array_equal(v, t.vectors[idx], equal_nan=True)}
            for chave, ok in iguais.items():
                ex.booleano("I12", f"{metodo}/{base}: {chave} idênticos na reextração em ordem embaralhada", bool(ok),
                            "seção 5, I12")
            resultado[f"{metodo}/{base}"] = {k: bool(v) for k, v in iguais.items()}
    ex.npz_artefato("controles/amostra_i12.npz", **{f"{b}_ordem": v for b, v in ordens.items()})
    ex.json("determinismo.json", {"resultado": resultado, "amostras": {b: [int(i) for i in v] for b, v in ordens.items()}})
    ex.finalizar({"resultado": resultado})
    return resultado


# ============================================================================
# Etapa conferencia_externa (I10, I11 e as listas do CVRL, seção 4.10)
# ============================================================================

def ler_lista_cvrl(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Lista ``image1,image2`` (nomes sem pasta e sem extensão). Exige o cabeçalho; mantém linhas repetidas."""
    with open(path, newline="", encoding="utf-8") as f:
        leitor = csv.reader(f)
        cab = next(leitor, None)
        if cab is None or [c.strip() for c in cab] != ["image1", "image2"]:
            raise ErroX07(f"{path}: cabeçalho {cab!r}, esperado ['image1', 'image2']")
        a, b = [], []
        for linha in leitor:
            if not linha:
                continue
            if len(linha) != 2:
                raise ErroX07(f"{path}: linha com {len(linha)} campos: {linha!r}")
            a.append(linha[0].strip())
            b.append(linha[1].strip())
    pares = list(zip(a, b))
    info = {"linhas": len(pares), "linhas_repetidas": len(pares) - len(set(pares))}
    return np.asarray(a), np.asarray(b), info


def montar_pares_cvrl(gen: tuple[np.ndarray, np.ndarray], imp: tuple[np.ndarray, np.ndarray],
                      manifesto_ids: Sequence[str]) -> dict:
    """Liga cada nome ao ``image_id`` do manifesto pelo último componente (K6: nome ausente)."""
    por_nome = {str(i).rsplit("/", 1)[-1]: str(i) for i in manifesto_ids}
    nomes = np.concatenate([gen[0], gen[1], imp[0], imp[1]]).astype(str)
    ausentes = sorted(set(n for n in nomes if n not in por_nome))
    if ausentes:
        return {"ausentes": ausentes, "n_ausentes": len(ausentes)}
    usados = sorted(set(nomes.tolist()))
    pos = {n: k for k, n in enumerate(usados)}
    ia = np.asarray([pos[n] for n in np.concatenate([gen[0], imp[0]]).astype(str)], dtype=np.int64)
    ib = np.asarray([pos[n] for n in np.concatenate([gen[1], imp[1]]).astype(str)], dtype=np.int64)
    label = np.concatenate([np.ones(gen[0].size, dtype=np.int8), np.zeros(imp[0].size, dtype=np.int8)])
    return {"image_ids": np.asarray([por_nome[n] for n in usados]), "idx_a": ia, "idx_b": ib, "label": label,
            "ausentes": [], "n_ausentes": 0}


def veredito(eer_local: float, publicado: float, tolerancia_pp: float) -> tuple[str, float]:
    """``reproduz`` se |EER local − EER publicado| ≤ tolerância (em p.p.); senão ``nao_reproduz``."""
    dif = 100.0 * float(eer_local) - float(publicado)
    return ("reproduz" if abs(dif) <= float(tolerancia_pp) else "nao_reproduz"), dif


def aviso_falha_local(fte_local: float, n_falha_local: int, n_imagens: int, fte_publicada_pct: float | None,
                      aviso: Mapping[str, float]) -> bool:
    """Seção 4.10: FTE local > 2 × FTE publicada + 0,5 p.p. (não se aplica sem FTE publicada) ou falhas por exceção,
    leitura ou infraestrutura acima de 0,1% das imagens da base."""
    cond1 = fte_publicada_pct is not None and 100.0 * float(fte_local) > \
        float(aviso["fator_fte"]) * float(fte_publicada_pct) + float(aviso["acrescimo_pp"])
    cond2 = int(n_imagens) > 0 and int(n_falha_local) / int(n_imagens) > float(aviso["fracao_infra_maxima"])
    return bool(cond1 or cond2)


def carregar_templates(ex: ExecucaoX07) -> dict[tuple[str, str], Templates]:
    out = {}
    for metodo in METODOS:
        for base in bases_extraidas(ex, metodo):
            path = pasta_da_extracao(ex, metodo, base) / "templates.npz"
            ex.entrada(path)
            out[(metodo, base)] = ler_templates(path, metodo, base)
    return out


def _casar_original(ex: ExecucaoX07, metodo: str, t: Templates, ia: np.ndarray, ib: np.ndarray, rotulo: str
                    ) -> dict[str, np.ndarray]:
    saida = ex.dir_artefatos / "controles" / f"casamento_{metodo}_{rotulo}"
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "resposta.json").unlink(missing_ok=True)
    amostra = ex.npz_artefato(f"controles/casamento_{metodo}_{rotulo}/amostra.npz", ia=ia, ib=ib)
    pedido = montar_pedido(ex, metodo, "casar", saida, templates=str(t.path), amostra=str(amostra))
    codigo, resp = ex.lancador(ex, pedido, saida / "trabalhador.log")
    exigir_resposta(codigo, resp, f"casamento original {metodo}/{rotulo}")
    with np.load(saida / "casamento_original.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ADENDO 2 (seção 8 de PLANO.md, "Regras corrigidas do X07", item 1): o que o casamento original do ArcIris devolve e
# qual chamada o I11 compara.
CHAVES_CASAMENTO_ARCIRIS = ("d", "erro_acos", "d_float32", "erro_acos_float32")
CHAMADA_I11 = "matchVectors da classe original com cópias em float64 dos vetores gravados, sem renormalizar (adendo 2)"
CAMPOS_FLOAT32_I11 = ("pares_comparados", "maior_diferenca_rad", "angulo_do_par_rad", "pares_acima_da_tolerancia",
                      "pulados_erro_acos")


def descricao_float32_i11(d_projeto: np.ndarray, d_float32: np.ndarray, usados: np.ndarray, tolerancia: float) -> dict:
    """ADENDO 2 (regra corrigida 1 do X07): número descritivo da chamada de ``matchVectors`` em float32.

    Entre os pares comparados (``usados``, com os dois valores finitos): a maior |arccos do projeto − ``matchVectors``
    com os vetores em float32, como gravados|, o ângulo do projeto no par em que ela ocorre (o primeiro, em empate) e
    o número de pares acima da tolerância do I11. Não é controle e nunca para a execução.
    """
    dp = np.asarray(d_projeto, dtype=np.float64)
    d32 = np.asarray(d_float32, dtype=np.float64)
    u = np.asarray(usados, dtype=bool) & np.isfinite(dp) & np.isfinite(d32)
    out: dict[str, Any] = {"pares_comparados": int(u.sum()), "maior_diferenca_rad": None, "angulo_do_par_rad": None,
                           "pares_acima_da_tolerancia": 0, "tolerancia_rad": float(tolerancia)}
    if u.any():
        dif = np.abs(dp[u] - d32[u])
        k = int(np.argmax(dif))
        out.update(maior_diferenca_rad=float(dif[k]), angulo_do_par_rad=float(dp[u][k]),
                   pares_acima_da_tolerancia=int((dif > float(tolerancia)).sum()))
    return out


def arrays_da_descricao_float32(por_conjunto: Sequence[tuple[str, Mapping[str, Any]]],
                                da_base: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """As descrições da chamada em float32 como arrays do artefato da amostra (ADENDO 2); ``NaN`` onde não há par."""
    def num(v: Any) -> float:
        return float("nan") if v is None else float(v)

    out: dict[str, np.ndarray] = {"float32_conjuntos": np.asarray([n for n, _ in por_conjunto], dtype=str)}
    for campo in CAMPOS_FLOAT32_I11:
        inteiro = campo in ("pares_comparados", "pares_acima_da_tolerancia", "pulados_erro_acos")
        tipo = np.int64 if inteiro else np.float64
        out[f"float32_{campo}"] = np.asarray([num(d.get(campo)) if not inteiro else int(d.get(campo) or 0)
                                              for _, d in por_conjunto], dtype=tipo)
        v = da_base.get(campo)
        out[f"float32_base_{campo}"] = np.asarray(int(v or 0) if inteiro else num(v), dtype=tipo)
    return out


def controles_i10_i11(ex: ExecucaoX07, tmpl: Mapping[tuple[str, str], Templates]) -> dict:
    """I10 e I11 (seção 5): amostra da seção 4.9, semente 2546276445; casador do projeto contra a função original.

    I11 com a regra corrigida do ADENDO 2 (seção 8 de PLANO.md): a função original do ArcIris é chamada com cópias em
    float64 dos vetores gravados; a chamada em float32 é só descritiva (``descricao_float32_i11``).
    """
    params = ex.parametros
    tol10 = float(params["controles"]["tolerancia_i10"])
    tol11 = float(params["controles"]["tolerancia_i11_rad"])
    conjuntos = [c for c in params["amostras"]["conjuntos_na_ordem"]
                 if any((m, base_do_conjunto(c)) in tmpl for m in METODOS)]
    pares_cache: dict[str, layout.PairSet] = {}

    def elegiveis(nome: str) -> tuple[np.ndarray, np.ndarray]:
        pares = pares_cache.setdefault(nome, ex.pares(nome))
        base = base_do_conjunto(nome)
        # DESVIO DA ESPECIFICAÇÃO (seções 4.9 e 5): elegibilidade pela leitura sem a regra do HDBIF; se o HDBIF foi
        # cortado nesta base, a amostra usa a elegibilidade do ArcIris e o I10 não se aplica.
        t = tmpl.get(("hdbif", base)) or tmpl[("arciris", base)]
        ok = t.tem_codigo if t.metodo == "hdbif" else t.ok
        rows = linhas_dos_templates(t, pares.image_ids)
        v = ok[rows[pares.idx_a]] & ok[rows[pares.idx_b]]
        return np.flatnonzero(v & (pares.label == 1)), np.flatnonzero(v & (pares.label == 0))

    amostra = amostra_de_pares(int(params["sementes"]["i10_i11"]), conjuntos, elegiveis,
                               int(params["amostras"]["pares_por_classe"]))
    resumo: dict[str, Any] = {}
    por_base: dict[str, list[tuple[str, np.ndarray]]] = {}
    for nome in conjuntos:
        por_base.setdefault(base_do_conjunto(nome), []).append((nome, amostra[nome]))
    for base, itens in por_base.items():
        lin = {}
        for metodo in METODOS:
            if (metodo, base) not in tmpl:
                continue
            t = tmpl[(metodo, base)]
            ia_l, ib_l, qual = [], [], []
            for nome, idx in itens:
                pares = pares_cache[nome]
                rows = linhas_dos_templates(t, pares.image_ids)
                ia_l.append(rows[pares.idx_a[idx]])
                ib_l.append(rows[pares.idx_b[idx]])
                qual.extend([nome] * idx.size)
            ia, ib = np.concatenate(ia_l), np.concatenate(ib_l)
            qual = np.asarray(qual)
            if metodo == "hdbif":
                pal = cas.palavras_hdbif(t.codes, t.masks)
                d, s = cas.distancias_hdbif(pal, ia, ib, threads=int(params["casamento"]["threads"]),
                                            bloco=int(params["casamento"]["bloco_hdbif"]))
                orig = _casar_original(ex, metodo, t, ia, ib, base)
                with np.errstate(invalid="ignore"):
                    igual_d = np.where(np.isinf(d) & np.isinf(orig["d"]), 0.0, np.abs(d - orig["d"]))
                for nome in dict(itens):
                    m = qual == nome
                    ex.conferir("I10", f"{nome}: maior |distância do projeto − matchCodesEfficient| em {int(m.sum())} pares",
                                float(np.max(igual_d[m])) if m.any() else 0.0, 0.0, tol10, "seção 5, I10")
                    ex.booleano("I10", f"{nome}: mesmo deslocamento em todos os pares",
                                bool(np.array_equal(s[m], orig["deslocamento"][m])), "seção 5, I10")
                lin["hdbif"] = {"ia": ia, "ib": ib, "d_projeto": d, "d_original": orig["d"], "desloc_projeto": s,
                                "desloc_original": orig["deslocamento"], "conjunto": qual}
            else:
                # ADENDO 2 (seção 8 de PLANO.md, "Regras corrigidas do X07", item 1): o I11 compara o arccos do projeto
                # com matchVectors da classe original chamada pelo trabalhador com cópias em float64 dos vetores
                # gravados; a tolerância (1e-6 rad) não muda. Os pares em que math.acos lança ValueError nessa chamada
                # são pulados e contados à parte, por conjunto (campo erro_acos do artefato e pulados_erro_acos do
                # resumo gravado em conferencia_externa.json). A chamada com os vetores em float32, como gravados, entra
                # só como número descritivo (artefato da amostra e relatório) e não para a execução.
                valido = t.ok[ia] & t.ok[ib]
                f = np.flatnonzero(valido)
                d = np.full(ia.size, np.nan)
                if f.size:
                    d[f], _nc, _nf = cas.distancias_arciris(t.vectors, ia[f], ib[f])
                orig_d = np.full(ia.size, np.nan)
                erro = np.zeros(ia.size, dtype=bool)
                orig_d32 = np.full(ia.size, np.nan)
                erro32 = np.zeros(ia.size, dtype=bool)
                if f.size:
                    o = _casar_original(ex, metodo, t, ia[f], ib[f], base)
                    faltam = [k for k in CHAVES_CASAMENTO_ARCIRIS if k not in o]
                    if faltam:
                        raise ErroX07(f"o casamento original do ArcIris em {base} não trouxe {faltam}: o trabalhador não "
                                      "faz a chamada em float64 e em float32 que o adendo 2 fixou para o I11")
                    orig_d[f] = o["d"]
                    erro[f] = o["erro_acos"]
                    orig_d32[f] = o["d_float32"]
                    erro32[f] = o["erro_acos_float32"]
                usados = valido & ~erro
                usados32 = valido & ~erro32
                desc_conj = []
                for nome in dict(itens):
                    m = qual == nome
                    dif = np.abs(d[m & usados] - orig_d[m & usados])
                    ex.conferir("I11", f"{nome}: maior |arccos do projeto − matchVectors em float64| em "
                                f"{int((m & usados).sum())} pares", float(dif.max()) if dif.size else 0.0, 0.0, tol11,
                                "seção 5, I11, com a regra corrigida do adendo 2")
                    desc = descricao_float32_i11(d[m], orig_d32[m], usados32[m], tol11)
                    desc["pulados_erro_acos"] = int((m & valido & erro32).sum())
                    desc_conj.append((nome, desc))
                    resumo[f"I11/{nome}"] = {"pulados_sem_template": int((m & ~valido).sum()),
                                             "pulados_erro_acos": int((m & erro).sum()),
                                             "pares_comparados": int((m & usados).sum()),
                                             "chamada_comparada": CHAMADA_I11, "float32": desc}
                desc_base = descricao_float32_i11(d, orig_d32, usados32, tol11)
                desc_base["pulados_erro_acos"] = int((valido & erro32).sum())
                lin["arciris"] = {"ia": ia, "ib": ib, "d_projeto": d, "d_original": orig_d, "erro_acos": erro,
                                  "d_original_float32": orig_d32, "erro_acos_float32": erro32, "conjunto": qual,
                                  "chamada_d_original": np.asarray(CHAMADA_I11),
                                  "dtype_dos_vetores_gravados": np.asarray(str(t.vectors.dtype)),
                                  "tolerancia_i11_rad": np.asarray(tol11),
                                  **arrays_da_descricao_float32(desc_conj, desc_base)}
        for metodo, arrays in lin.items():
            ex.npz_artefato(f"controles/amostra_i10_i11_{metodo}_{base}.npz", **arrays)
    resumo["conjuntos"] = conjuntos
    resumo["n_pares"] = {n: int(v.size) for n, v in amostra.items()}
    return resumo


def fte_publicada(params: Mapping[str, Any], sistema: str, base: str) -> float | None:
    ce = params["conferencia_externa"]
    if sistema == "openiris":
        return ce["referencia"]["openiris"].get(base, {}).get("fte")
    met = "hdbif" if sistema.startswith("hdbif") else sistema
    v = ce["tabela_vii"].get(met, {}).get(base)
    return None if v is None else float(v["fte"])


def etapa_conferencia_externa(ex: ExecucaoX07) -> dict:
    params = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, params, "conferencia_externa")
    if (ex.dir_bloco / "conferencia_externa.json").is_file():
        # Seção 9: um veredito já gravado não é apagado. Sem esta recusa, a etapa o sobrescreveria.
        # DESVIO DA ESPECIFICAÇÃO (seção 9): "o novo é gravado ao lado, e os dois aparecem no relatório" não está
        # implementado; a etapa recusa e o caso (só se o código mudar depois do congelamento) exige adendo.
        raise TravaRecusou("já existe um veredito da conferência externa nesta árvore; ele não é apagado (seção 9). "
                           "Um veredito novo exige adendo e é gravado ao lado do anterior")
    tmpl = carregar_templates(ex)
    if not tmpl:
        raise TravaRecusou("nenhuma base extraída: a conferência externa precisa dos templates")
    i10 = controles_i10_i11(ex, tmpl)
    raiz_cvrl, _ = pasta_terceiros(ex.cfg, params)
    ce = params["conferencia_externa"]
    linhas_csv, vered = [], {}
    for base in ("thousand", "lamp"):
        pasta = raiz_cvrl / params["cvrl"]["listas_de_pares"][base]
        manifesto = layout.load_manifest(ex.cfg, base)
        g = ler_lista_cvrl(ex.entrada(pasta / "genuine.csv"))
        i = ler_lista_cvrl(ex.entrada(pasta / "imposter.csv"))
        esp = ce["contagens_esperadas"][base]
        contagens = {"genuinos": int(g[0].size), "impostores": int(i[0].size), "repetidas_genuinos": g[2]["linhas_repetidas"],
                     "repetidas_impostores": i[2]["linhas_repetidas"],
                     "difere_do_esperado": int(g[0].size) != int(esp["genuinos"]) or int(i[0].size) != int(esp["impostores"])}
        p = montar_pares_cvrl((g[0], g[1]), (i[0], i[1]), manifesto["image_id"].astype(str).tolist())
        sistemas = []
        if ("hdbif", base) in tmpl:
            sistemas += ["hdbif", "hdbif_semregra"]
        if ("arciris", base) in tmpl:
            sistemas.append("arciris")
        sistemas.append("openiris")
        if p["n_ausentes"]:
            for sis in sistemas:
                linhas_csv.append({"sistema": sis, "base": base, "n_genuinos_lista": contagens["genuinos"],
                                   "n_impostores_lista": contagens["impostores"], "n_nomes_nao_encontrados": p["n_ausentes"],
                                   "veredito": "nao_aplicavel"})
                vered[f"{sis}/{base}"] = {"veredito": "nao_aplicavel",
                                          "motivo": f"{p['n_ausentes']} nomes da lista não estão no manifesto (K6)"}
            continue
        ex.npz_artefato(f"conferencia_externa/pares_cvrl_{base}.npz", image_ids=p["image_ids"], idx_a=p["idx_a"],
                        idx_b=p["idx_b"], label=p["label"])
        escores: dict[str, np.ndarray] = {}
        falhou_img: dict[str, np.ndarray] = {}
        if ("hdbif", base) in tmpl:
            t = tmpl[("hdbif", base)]
            pal = cas.palavras_hdbif(t.codes, t.masks)
            r = escores_hdbif(t, pal, p["image_ids"], p["idx_a"], p["idx_b"], threads=int(params["casamento"]["threads"]),
                              bloco=int(params["casamento"]["bloco_hdbif"]))
            escores["hdbif"], escores["hdbif_semregra"] = r["hdbif"], r["hdbif_semregra"]
            rows = linhas_dos_templates(t, p["image_ids"])
            falhou_img["hdbif"], falhou_img["hdbif_semregra"] = ~t.ok[rows], ~t.tem_codigo[rows]
        if ("arciris", base) in tmpl:
            t = tmpl[("arciris", base)]
            escores["arciris"] = escores_arciris(t, p["image_ids"], p["idx_a"], p["idx_b"],
                                                 int(params["casamento"]["bloco_arciris"]))["arciris"]
            falhou_img["arciris"] = ~t.ok[linhas_dos_templates(t, p["image_ids"])]
        escores["openiris"] = pontuar_openiris(ex.cfg, base, p["image_ids"], p["idx_a"], p["idx_b"],
                                               threads=int(params["casamento"]["threads"]))
        from irisauth.baseline.codes import codes_file, load_codes

        codes = load_codes(codes_file(ex.cfg, base))
        okb = dict(zip(codes.image_ids.astype(str), codes.ok))
        falhou_img["openiris"] = np.asarray([not okb.get(str(x), False) for x in p["image_ids"]])
        for sis in sistemas:
            s = escores[sis]
            common.save_scores(ex.caminho_artefato(f"conferencia_externa/scores_{sis}_cvrl_{base}.npz"), s,
                               {"system": sis, "pairset": f"cvrl_{base}", "rotulo": ROTULO, "base": base})
            mo = metricas_do_bloco(s, p["label"], "omit", (0.001, 0.0001))
            mr = metricas_do_bloco(s, p["label"], "reject", (0.001,))
            ref = ce["referencia"].get(sis, {})
            pub = ref.get(base, {}).get("eer")
            if sis == "hdbif":
                v, dif = "sem_veredito", 100.0 * mo["eer"] - float(pub)
            else:
                v, dif = veredito(mo["eer"], float(pub), float(ce["tolerancias_pp"][sis]))
            fte = float(falhou_img[sis].mean())
            linha = {"sistema": sis, "base": base, "n_genuinos_lista": contagens["genuinos"],
                     "n_impostores_lista": contagens["impostores"], "n_nomes_nao_encontrados": 0,
                     "n_imagens_lista": int(p["image_ids"].size), "n_imagens_sem_template": int(falhou_img[sis].sum()),
                     "fte_imagens": fte, "fracao_pares_sem_escore": float(np.isnan(s).mean()), "eer_omit": mo["eer"],
                     "fnmr_fmr_0_001": mo["fnmr@fmr=0.001"], "fnmr_fmr_0_0001": mo["fnmr@fmr=0.0001"],
                     "dprime": mo["dprime"], "eer_reject": mr["eer"], "eer_publicado": pub, "fonte": ref.get("fonte"),
                     "diferenca_pp": dif, "tolerancia_pp": None if sis == "hdbif" else ce["tolerancias_pp"][sis],
                     "veredito": v, "fte_publicada": fte_publicada(params, sis, base)}
            linhas_csv.append(linha)
            vered[f"{sis}/{base}"] = {"veredito": v, "eer_local": mo["eer"], "eer_publicado": pub, "diferenca_pp": dif}
        vered[f"contagens/{base}"] = contagens
    # aviso de falha local, por comparador e base (inclusive o Interval)
    avisos = {}
    for (metodo, base), t in tmpl.items():
        n = int(t.image_ids.size)
        falha_local = int(np.isin(t.status, MOTIVOS_FALHA_LOCAL).sum())
        # DESVIO DA ESPECIFICAÇÃO (seção 4.10): "FTE local por imagem" lida como a da base (manifesto); as listas do
        # CVRL do Thousand e do Lamp cobrem todas as imagens das duas bases, de modo que as duas coincidem.
        fte = float((~t.ok).mean())
        pub = fte_publicada(params, metodo, base)
        avisos[f"{metodo}/{base}"] = {"fte_local": fte, "n_excecao_leitura_infra": falha_local, "n_imagens": n,
                                      "fte_publicada": pub,
                                      "aviso": aviso_falha_local(fte, falha_local, n, pub, ce["aviso"])}
    for linha in linhas_csv:
        a = avisos.get(f"{'hdbif' if linha['sistema'].startswith('hdbif') else linha['sistema']}/{linha['base']}")
        linha["n_falhas_excecao_leitura_infra"] = a["n_excecao_leitura_infra"] if a else None
        linha["aviso_falha_local"] = a["aviso"] if a else None
    colunas = ["sistema", "base", "n_genuinos_lista", "n_impostores_lista", "n_nomes_nao_encontrados", "n_imagens_lista",
               "n_imagens_sem_template", "fte_imagens", "fracao_pares_sem_escore", "eer_omit", "fnmr_fmr_0_001",
               "fnmr_fmr_0_0001", "dprime", "eer_reject", "eer_publicado", "fonte", "diferenca_pp", "tolerancia_pp",
               "veredito", "fte_publicada", "n_falhas_excecao_leitura_infra", "aviso_falha_local"]
    ex.csv_bloco("conferencia_externa.csv", linhas_csv, colunas)
    ex.json_bloco("conferencia_externa.json", {"veredito": vered, "aviso_falha_local": avisos, "gravado_em": agora(),
                                                "i10_i11": i10, "codigo_id": ex.codigo_id})
    ex.csv("controles.csv", linhas_de_controle(ex.controles))
    ex.finalizar({"i10_i11": i10.get("n_pares")})
    return {"veredito": vered, "avisos": avisos}


# ============================================================================
# Etapa pontuar
# ============================================================================

def conjuntos_da_base(base: str, n_folds: int, validacao: bool = True) -> list[str]:
    if base == "thousand":
        out = [layout.thousand_pairset_name("test", k) for k in range(n_folds)]
        if validacao:
            out += [layout.thousand_pairset_name("val", k) for k in range(n_folds)]
        return out
    return [CONJUNTO_DA_BASE[base]]


def caminho_escores(ex: ExecucaoX07, sistema: str, conjunto: str) -> Path:
    return ex.dir_artefatos / "escores" / f"scores_{sistema}_{conjunto}.npz"


def etapa_pontuar(ex: ExecucaoX07) -> dict:
    params = ex.parametros
    ex.extras["travas"] = aplicar_travas(ex.cfg, params, "pontuar")
    if not (ex.dir_bloco / "conferencia_externa.json").is_file():
        raise TravaRecusou("a conferência externa ainda não gravou o veredito (seção 4.10, ordem)")
    tmpl = carregar_templates(ex)
    n_folds = int(params["incerteza"]["n_folds"])
    feitos = []
    for (metodo, base), t in sorted(tmpl.items()):
        pal = cas.palavras_hdbif(t.codes, t.masks) if metodo == "hdbif" else None
        for nome in conjuntos_da_base(base, n_folds):
            pares = ex.pares(nome)
            sha_pares = comum.sha256_arquivo(layout.pairs_path(ex.cfg, nome))
            t0 = time.perf_counter()
            if metodo == "hdbif":
                r = escores_hdbif(t, pal, pares.image_ids, pares.idx_a, pares.idx_b,
                                  threads=int(params["casamento"]["threads"]), bloco=int(params["casamento"]["bloco_hdbif"]))
                saidas = {"hdbif": r["hdbif"], "hdbif_semregra": r["hdbif_semregra"]}
            else:
                r = escores_arciris(t, pares.image_ids, pares.idx_a, pares.idx_b, int(params["casamento"]["bloco_arciris"]))
                saidas = {"arciris": r["arciris"]}
            seg = time.perf_counter() - t0
            for sis, s in saidas.items():
                gen = pares.label == 1
                meta = {"system": sis, "pairset": nome, "dataset": base, "rotulo": ROTULO, "pairs_sha256": sha_pares,
                        "templates_sha256": comum.sha256_arquivo(t.path), "probe": "idx_a", "gallery": "idx_b",
                        "score_convention": ("similaridade = 1 − distância de Hamming fracionária (HDBIF)" if
                                             sis.startswith("hdbif") else "similaridade = 1 − arccos(cos)/π (ArcIris)"),
                        "n_pairs": int(s.size), "n_nan_genuine": int(np.isnan(s[gen]).sum()),
                        "n_nan_impostor": int(np.isnan(s[~gen]).sum()),
                        "n_pares_sem_escore_por_mascara": int(r["sem_escore_por_mascara"][sis]),
                        "n_clip": r.get("n_clip"), "seconds": seg}
                common.save_scores(ex.caminho_artefato(f"escores/scores_{sis}_{nome}.npz"), s, meta)
                feitos.append(f"{sis}/{nome}")
            log.info("pontuar: %s %s concluído", metodo, nome)
    ex.finalizar({"escores": feitos})
    return {"escores": feitos}


# ============================================================================
# Frases fixadas (seção 7)
# ============================================================================

def rotulo_de(lo: Any, hi: Any) -> str:
    """C − X: ``adverso`` (u < 0), ``favoravel`` (l > 0) ou ``neutro``."""
    if not (_finito(lo) and _finito(hi)):
        return "sem_intervalo"
    if float(hi) < 0:
        return "adverso"
    if float(lo) > 0:
        return "favoravel"
    return "neutro"


def rotulo_est(est: Estimate) -> str:
    """Rótulo de sinal de uma estimativa; ``sem_intervalo`` se o IC não é finito ou tem menos réplicas válidas que o
    pedido (seção 4.8: esse intervalo não recebe frase de sinal)."""
    if est is None or est.n_valid < est.n_boot:
        return "sem_intervalo"
    return rotulo_de(est.ci_low, est.ci_high)


def _frase_sem_sinal(est: Estimate) -> str:
    # DESVIO DA ESPECIFICAÇÃO: a seção 4.8 manda não dar frase de sinal, mas não fixa a frase que entra no lugar.
    return (f"o intervalo tem {est.n_valid} réplicas válidas de {est.n_boot} e não recebe frase de sinal")


TEXTO_ROTULO = {"adverso": "adverso", "neutro": "neutro", "favoravel": "favorável", "sem_intervalo": "sem intervalo"}
TEXTO_INTERVALO = {"adverso": "intervalo abaixo de zero", "neutro": "intervalo contém zero",
                   "favoravel": "intervalo acima de zero", "sem_intervalo": "intervalo sem frase de sinal"}
SEP_74 = {"adverso": ("abaixo do", "abaixo"), "favoravel": ("acima do", "acima"), "neutro": ("sem separação do",
                                                                                             "sem separação"),
          "sem_intervalo": ("sem separação do", "sem separação")}


def _d(est: Estimate) -> tuple[str, str, str]:
    return fmt_pp(est.estimate), fmt_pp(est.ci_low), fmt_pp(est.ci_high)


def frase_7_1(C: str, n: int, N: int, k_b: int, hdbif: bool, lim: Mapping[str, Any]) -> tuple[str, str]:
    f = n / N if N else float("nan")
    nf, ff = common.fmt_int(n), fmt_pct(f)
    if f < float(lim["fte_baixa"]):
        r = "adverso"
        t = (f"No CASIA-Iris-Thousand, o {C} deixou {nf} de 20.000 imagens sem template ({ff}%), contra 1.556 (7,78%) do "
             "open-iris 1.11.2. A falha de extração que domina o resultado do E1 é do open-iris nesta base, e não dos "
             "comparadores segmentados em geral. Não se pode escrever que pipelines segmentados falham em cerca de 8% das "
             "imagens do Thousand.")
    elif f < float(lim["fte_open_iris_thousand"]):
        r = "neutro"
        t = (f"No CASIA-Iris-Thousand, o {C} deixou {nf} de 20.000 imagens sem template ({ff}%): menos que o open-iris "
             "(7,78%) e mais que 1%. A falha de extração existe neste comparador, em escala menor.")
    else:
        r = "favoravel"
        t = (f"No CASIA-Iris-Thousand, o {C} deixou {nf} de 20.000 imagens sem template ({ff}%), tanto quanto o open-iris "
             "(7,78%) ou mais. Dois comparadores segmentados de origens diferentes deixam sem template uma parcela "
             "comparável das imagens desta base.")
    t += f" Das {nf} imagens sem template no {C}, {common.fmt_int(k_b)} também ficam sem template no open-iris."
    if hdbif:
        t += (" A regra de falha do HDBIF foi fixada neste plano a partir da versão em C++ do mesmo método; o programa em "
              "Python não rejeita nenhuma imagem.")
    return r, t


def frase_limite_1pp(est: Estimate) -> str:
    lo, hi = float(est.ci_low), float(est.ci_high)
    if hi < 0.01:
        lim = "O limite superior do intervalo fica abaixo de 1 p.p."
    elif lo > 0.01:
        lim = "O limite inferior do intervalo fica acima de 1 p.p."
    else:
        # DESVIO DA ESPECIFICAÇÃO: a frase fixada não cobre o intervalo que contém 1 p.p.; saem as duas formas.
        lim = "O limite inferior do intervalo fica abaixo de 1 p.p. O limite superior do intervalo fica acima de 1 p.p."
    return f"{lim} Nenhum teste novo é feito e a decisão registrada do E1 não muda."


def frase_7_2(C: str, est: Estimate, metrica: str, fte: float) -> tuple[str, str]:
    r = rotulo_est(est)
    d, l, u = _d(est)
    eer = metrica == METRICA_EER
    # DESVIO DA ESPECIFICAÇÃO (gramatical): na versão em FNMR, artigos no feminino.
    m_do = "o EER do" if eer else "a FNMR em FMR de 0,1% do"
    m_de = "do EER de A" if eer else "da FNMR em FMR de 0,1% de A"
    if r == "adverso":
        t = (f"Com a política reject, {m_do} {C} ficou abaixo {m_de}: {C} {MENOS} A = {d} p.p. [{l}; {u}], com o intervalo "
             "inteiro abaixo de zero. Contra este comparador, A erra mais mesmo quando a falha de extração conta como erro.")
        t += (" A diferença a favor de A no E1 (A − B = −11,74 p.p. [−12,93; −10,59]) não se repete." if eer else
              " No E1, A − B = −3,16 p.p. [−4,43; −1,92] na FNMR em FMR de 0,1%.")
    elif r == "favoravel":
        t = (f"Com a política reject, {m_do} {C} ficou acima {m_de}: {C} {MENOS} A = {d} p.p. [{l}; {u}], com o intervalo "
             "inteiro acima de zero. Nesta leitura, A erra menos que um segundo comparador segmentado.")
        if fte < 0.01:
            t += f" A falha de extração do {C} é de {fmt_pct(fte)}%; a diferença não vem de pares sem escore."
        else:
            t += f" Parte da diferença vem dos pares sem escore do {C}; a leitura nos pares em comum está abaixo."
    elif r == "neutro":
        t = (f"Com a política reject, {C} {MENOS} A = {d} p.p. [{l}; {u}]; o intervalo contém zero. Os dados não separam A "
             f"do {C} nesta leitura.")
    else:
        t = f"Com a política reject, {C} {MENOS} A = {d} p.p. [{l}; {u}]; {_frase_sem_sinal(est)}."
    if eer:
        t += " " + frase_limite_1pp(est)
    return r, t


def frase_7_3(C: str, est: Estimate, metrica: str) -> tuple[str, str]:
    r = rotulo_est(est)
    d, l, u = _d(est)
    eer = metrica == METRICA_EER
    m_do = "o EER do" if eer else "a FNMR em FMR de 0,1% do"
    m_de = "do de A" if eer else "da de A"
    if r == "adverso":
        ref = ("(A − B = +1,25 p.p. [1,04; 1,47] nos pares em comum)" if eer else
               # DESVIO DA ESPECIFICAÇÃO: na versão em FNMR, a referência diz que o número do E1 é do EER.
               "(no EER, A − B = +1,25 p.p. [1,04; 1,47] nos pares em comum)")
        t = (f"Nos pares que o {C} compara, {m_do} {C} ficou abaixo {m_de}: {C} {MENOS} A = {d} p.p. [{l}; {u}]. Como "
             f"comparador, o {C} erra menos que A, como já acontecia com o open-iris {ref}.")
    elif r == "favoravel":
        t = (f"Nos pares que o {C} compara, {m_do} {C} ficou acima {m_de}: {C} {MENOS} A = {d} p.p. [{l}; {u}]. Como "
             f"comparador, A erra menos que o {C} nesta base.")
    elif r == "neutro":
        t = f"Nos pares que o {C} compara, {C} {MENOS} A = {d} p.p. [{l}; {u}]; o intervalo contém zero."
    else:
        t = f"Nos pares que o {C} compara, {C} {MENOS} A = {d} p.p. [{l}; {u}]; {_frase_sem_sinal(est)}."
    return r, t


def frase_7_4(C: str, rej: Estimate, com: Estimate) -> str:
    r1, r2 = rotulo_est(rej), rotulo_est(com)
    d, l, u = _d(rej)
    d2, l2, u2 = _d(com)
    p1 = (f"o EER do {C} fica {SEP_74[r1][0]} do open-iris" if r1 != "sem_intervalo" else _frase_sem_sinal(rej))
    p2 = SEP_74[r2][1] if r2 != "sem_intervalo" else _frase_sem_sinal(com)
    t = (f"Com reject, {C} {MENOS} B = {d} p.p. [{l}; {u}]: {p1}. Nos pares que os dois comparam, {C} {MENOS} B = {d2} "
         f"p.p. [{l2}; {u2}]: {p2}.")
    if {r1, r2} == {"adverso", "favoravel"}:
        t += (" O sinal muda com a leitura, como em A − B: com reject pesa a falha de extração do open-iris; nos pares em "
              "comum pesa o comparador.")
    return t


def frase_7_6(base: str, C: str, x: float, y: float, z: float, est: Estimate, metodo: str) -> str:
    r = rotulo_est(est)
    d, l, u = _d(est)
    sinal = SEP_74[r][1] if r != "sem_intervalo" else _frase_sem_sinal(est)
    t = (f"No {NOMES_BASE[base]}, o {C} teve EER de {fmt_pct(x)}% com reject, contra {fmt_pct(y)}% de A (média dos cinco "
         f"modelos, treinados no Thousand) e {fmt_pct(z)}% de B. {C} {MENOS} A = {d} p.p. [{l}; {u}]: {sinal}.")
    if r == "adverso":
        t += f" Fora do sensor de treino, A erra mais que o {C}."
    elif r == "favoravel":
        t += f" Fora do sensor de treino, A erra menos que o {C}."
    if base == "interval":
        t += f" {FRASES_F['F1']} {FRASES_F['F2']} {FRASES_F['F3']}"
        t += " Por isso, no Interval, a comparação com A não é entre sistemas que nunca viram a base."
        if metodo in ("hdbif", "arciris"):
            t += (" As imagens do Interval têm 320×280 pixels; o programa do CVRL as completa com cinza e as amplia para "
                  "640×480 antes de localizar a íris.")
    return t


def _fmt_pub(v: float) -> str:
    return f"{float(v):g}".replace(".", ",")


def frase_7_7(sistema: str, base: str, v: Mapping[str, Any], fonte: str, tol: float | None, motivo: str = "") -> str:
    # ADENDO 2 (seção 8 de PLANO.md, "Regras corrigidas do X07", item 3): nas frases do veredito do HDBIF (leitura
    # hdbif_semregra), "o {C} local deu" passa a "o HDBIF local, sem a regra de falha deste plano, deu" e "O {C} local
    # erra" passa a "O HDBIF local, sem a regra de falha deste plano, erra". Só redação; as frases dos outros sistemas
    # e a do aviso de falha local (item 5 da seção 7.7, com "HDBIF") não mudam.
    if sistema == "hdbif_semregra":
        C_local = "HDBIF local, sem a regra de falha deste plano,"
    else:
        C_local = f"{NOMES_SISTEMA.get(sistema, sistema)} local"
    if v["veredito"] == "nao_aplicavel":
        return f"A conferência externa de {NOMES_BASE[base]} não foi feita: {motivo or v.get('motivo', '')}."
    x, y, dif = v["eer_local"], float(v["eer_publicado"]), float(v["diferenca_pp"])
    cab = (f"Nas listas de pares do artigo, o {C_local} deu EER de {fmt_pct(x)}% em {NOMES_BASE[base]}, contra "
           f"{_fmt_pub(y)}% publicados ({fonte}); diferença de {_sinal(common.fmt_num(dif, 2))} p.p.")
    if v["veredito"] == "reproduz":
        return f"{cab}, dentro da tolerância de {common.fmt_num(tol, 2)} p.p. fixada antes."
    t = (f"{cab}, fora da tolerância de {common.fmt_num(tol, 2)} p.p. fixada antes. A instalação local não foi validada "
         "contra a fonte. A causa não foi investigada; as diferenças conhecidas são as versões das bibliotecas, a "
         "decodificação das imagens e a origem da cópia do CASIA (espelho de terceiros).")
    if 100.0 * float(x) > y:
        t += f" O {C_local} erra mais que o publicado; a comparação com A fica enviesada a favor de A."
    else:
        t += f" O {C_local} erra menos que o publicado; a comparação com A fica enviesada contra A."
    if sistema == "openiris":
        t += " O open-iris 1.11.2 deste projeto não reproduziu o valor do artigo, que não informa a versão que usou."
    return t


def frase_aviso(C: str, base: str, a: Mapping[str, Any]) -> str:
    t = (f"A taxa de falha local do {C} em {NOMES_BASE[base]} é de {fmt_pct(a['fte_local'])}% "
         f"({common.fmt_int(a['n_excecao_leitura_infra'])} imagens por exceção, leitura ou infraestrutura)")
    if a.get("fte_publicada") is not None:
        t += f", e o artigo publica {_fmt_pub(a['fte_publicada'])}%"
    return t + ". Parte das falhas pode ser da instalação local. Com reject, isso conta contra o " + C + " e favorece A."


def frase_7_8(x: float, y: float, d: Estimate, d2: Estimate) -> str:
    t = (f"Sem a regra de falha, o HDBIF tem template para todas as imagens lidas. O EER com reject no Thousand passa de "
         f"{fmt_pct(x)}% (com a regra) para {fmt_pct(y)}% (sem ela), e HDBIF {MENOS} A, de {fmt_pp(d.estimate)} para "
         f"{fmt_pp(d2.estimate)} p.p.")
    if rotulo_est(d) == rotulo_est(d2):
        return t + " O rótulo da diferença contra A é o mesmo nas duas leituras."
    return t + (" O rótulo da diferença contra A muda com a regra de falha; a leitura do HDBIF depende de uma escolha "
                "deste plano, e isso é dito onde o HDBIF for citado.")


def frase_7_9(C: str, fmr: Estimate | None, fnmr: Estimate | None, nao_finitos: Sequence[int] = ()) -> str:
    if fmr is None or fnmr is None:
        # DESVIO DA ESPECIFICAÇÃO: a frase fixada não cobre o limiar não finito.
        folds = ", ".join(f"Fold {k + 1}" for k in nao_finitos)
        return (f"No limiar fixado na validação para FMR de 0,1%, o {C} não teve limiar finito em {folds}; a taxa no teste "
                "não foi calculada.")
    return (f"No limiar fixado na validação para FMR de 0,1%, o {C} teve no teste FMR de {fmt_pct(fmr.estimate)}% "
            f"[{fmt_pct(fmr.ci_low)}; {fmt_pct(fmr.ci_high)}] e FNMR de {fmt_pct(fnmr.estimate)}% "
            f"[{fmt_pct(fnmr.ci_low)}; {fmt_pct(fnmr.ci_high)}] (média dos cinco folds, reject).")


def frase_7_11(C: str, r72: str, r73: str, fte: float) -> tuple[bool, str]:
    if r72 == "favoravel" and r73 == "adverso":
        rep, t = True, (f"Com o {C}, o padrão do E1 se repete: A erra menos quando a falha de extração conta como erro e "
                        f"erra mais nos pares que o {C} compara.")
    elif r72 == "adverso" and r73 == "adverso":
        rep, t = False, f"Com o {C}, o padrão do E1 não se repete: o {C} erra menos que A nas duas leituras."
    elif r72 == "favoravel" and r73 == "favoravel":
        rep, t = False, f"Com o {C}, o padrão do E1 não se repete: A erra menos que o {C} nas duas leituras."
    else:
        rep, t = False, (f"Com o {C}, os dados não mostram troca de sinal entre as leituras: {TEXTO_ROTULO[r72]} com reject "
                         f"e {TEXTO_ROTULO[r73]} nos pares que o {C} compara.")
    if fte < 0.01:
        t += (f" O {C} deixa {fmt_pct(fte)}% das imagens sem template. As duas leituras quase coincidem, e a troca de sinal "
              "vista com o open-iris não tem como aparecer com ele.")
    return rep, t


FRASE_7_11_NENHUM = ("A troca de sinal entre as duas leituras foi vista só com o open-iris 1.11.2, que deixa 7,78% das "
                     "imagens do Thousand sem template.")


def frase_7_12(C: str, leitura: str, d1: Estimate, d0: Estimate, a0: float, a1: float, c0: float, c1: float
               ) -> tuple[bool, str]:
    r1, r0 = rotulo_est(d1), rotulo_est(d0)
    x, l, u = _d(d1)
    x0, l0, u0 = _d(d0)
    if leitura == "reject":
        t = (f"Com impostores só do mesmo lado do olho e a política reject, {C} {MENOS} A = {x} p.p. [{l}; {u}] "
             f"({TEXTO_INTERVALO[r1]}), contra {x0} p.p. [{l0}; {u0}] com todos os impostores. O EER de A passa de 2,02% "
             "para 2,58% (valores já publicados no E1 e no bloco C06, que os controles R2 e R8 reproduzem) e o do "
             f"{C}, de {fmt_pct(c0)}% para {fmt_pct(c1)}%.")
    else:
        # DESVIO DA ESPECIFICAÇÃO: nesta versão o parêntese dos valores publicados sai (não vale para estes pares).
        t = (f"Com impostores só do mesmo lado do olho e nos pares que o {C} compara, {C} {MENOS} A = {x} p.p. [{l}; {u}] "
             f"({TEXTO_INTERVALO[r1]}), contra {x0} p.p. [{l0}; {u0}] com todos os impostores. O EER de A passa de "
             f"{fmt_pct(a0)}% para {fmt_pct(a1)}% e o do {C}, de {fmt_pct(c0)}% para {fmt_pct(c1)}%.")
    if r1 != r0:
        return True, t + (" O rótulo da diferença contra A muda quando os impostores de lados opostos saem. A comparação "
                          f"com A depende de quais impostores entram, e isso é dito onde o {C} for citado.")
    return False, t + " O rótulo da diferença contra A é o mesmo com todos os impostores e só com os do mesmo lado."


def _lista(nomes: Sequence[str]) -> str:
    nomes = list(nomes)
    if len(nomes) <= 1:
        return "".join(nomes)
    return ", ".join(nomes[:-1]) + " e " + nomes[-1]


@dataclass
class ItemSintese:
    """O que a síntese da seção 7.5 precisa de cada comparador."""

    nome: str
    rodou_thousand: bool
    rotulo_72: str = "sem_intervalo"
    est_72: Estimate | None = None
    fora_da_contagem: bool = False
    direcao_local: str = ""          # "maior" ou "menor" (EER local contra o publicado)
    base_veredito: str = "thousand"
    sem_veredito: bool = False
    motivo_fora: str = ""
    bases_nao_reproduz: list = field(default_factory=list)


def frase_7_5(itens: Sequence[ItemSintese], frases_7_1_adversas: Sequence[str], linhas_7_3: Sequence[str],
              contagem_7_3: Mapping[str, int], mudancas_7_12: Sequence[str], frases_7_11: Sequence[str]) -> str:
    contados = [i for i in itens if i.rodou_thousand and not i.fora_da_contagem and i.rotulo_72 != "sem_intervalo"]
    partes: list[str] = []
    for i in itens:
        if i.rodou_thousand and not i.fora_da_contagem and i.rotulo_72 == "sem_intervalo" and i.est_72 is not None:
            # DESVIO DA ESPECIFICAÇÃO: sem frase de sinal (seção 4.8), o comparador fica fora dos ramos da síntese.
            d, l, u = _d(i.est_72)
            partes.append(f"Com reject, {i.nome} {MENOS} A = {d} p.p. [{l}; {u}]; {_frase_sem_sinal(i.est_72)}, e o "
                          f"{i.nome} não entra nos ramos desta síntese.")
    if not contados:
        motivos = "; ".join(f"{i.nome}: {i.motivo_fora or ('não rodou no Thousand' if not i.rodou_thousand else 'fora da contagem')}"
                            for i in itens)
        partes.append(f"Nenhum comparador novo entrou na síntese: {motivos}. Este bloco não responde ao bloqueio 2 do "
                      "parecer.")
    else:
        adv = [i.nome for i in contados if i.rotulo_72 == "adverso"]
        neu = [i.nome for i in contados if i.rotulo_72 == "neutro"]
        fav = [i.nome for i in contados if i.rotulo_72 == "favoravel"]
        n = len(contados)
        if len(adv) == n:
            partes.append(f"Com {n} comparadores segmentados além do open-iris, nos mesmos pares, A teve EER maior que todos "
                          "com a política reject. O resultado do E1 vale para o par formado por A e pelo open-iris 1.11.2 "
                          "nesta base e não se estende a outros comparadores segmentados.")
        elif adv:
            demais = []
            if fav:
                demais.append(f"menor que {_lista(fav)}")
            if neu:
                demais.append(f"sem separação de {_lista(neu)}")
            partes.append(f"O resultado depende do comparador. Com reject, A teve EER maior que {_lista(adv)} e "
                          f"{' e '.join(demais)}. A frase 'A não perde para um pipeline segmentado' só pode ser escrita com "
                          "o nome do comparador.")
        elif neu:
            t = (f"Com reject, em nenhum dos {n} comparadores adicionais o intervalo de C {MENOS} A ficou inteiro abaixo de "
                 f"zero. De {_lista(neu)}, os dados não separam A")
            t += f"; {_lista(fav)} teve EER maior que A." if fav else "."
            partes.append(t)
            partes.append(f"Isto vale para {_lista([i.nome for i in contados])}, na configuração publicada e sem ajuste a "
                          "esta base. Não permite dizer que A erra menos que pipelines segmentados em geral.")
        else:
            partes.append(f"Com reject, A teve EER menor que os {n} comparadores segmentados adicionais, além do open-iris.")
            partes.append(f"Isto vale para {_lista([i.nome for i in contados])}, na configuração publicada e sem ajuste a "
                          "esta base. Não permite dizer que A erra menos que pipelines segmentados em geral.")
    for i in itens:
        if not i.fora_da_contagem or i.est_72 is None:
            continue
        d, l, u = _d(i.est_72)
        r = rotulo_est(i.est_72)
        t = (f"O {i.nome} ficou fora da contagem porque a instalação local não reproduziu o valor publicado (EER local "
             f"{i.direcao_local} que o publicado no {NOMES_BASE.get(i.base_veredito, i.base_veredito)}). Nos pares do "
             f"projeto, com reject, {i.nome} {MENOS} A = {d} p.p. [{l}; {u}]: {TEXTO_INTERVALO[r]}.")
        if r == "adverso" and i.direcao_local == "maior":
            t += f" Mesmo errando mais que o publicado, o {i.nome} local errou menos que A."
        if r == "favoravel" and i.direcao_local == "maior":
            t += f" A vantagem de A sobre o {i.nome} local não vale como resultado: a instalação local erra mais que a publicada."
        partes.append(t)
    for i in itens:
        if i.sem_veredito and i.rodou_thousand:
            partes.append(f"O {i.nome} entra na contagem com o aviso: instalação não conferida contra a fonte.")
        if i.bases_nao_reproduz and not i.fora_da_contagem:
            # DESVIO DA ESPECIFICAÇÃO: "entra na contagem, com o aviso" (seção 7.7, item 2) não fixa o texto do aviso.
            partes.append(f"O {i.nome} entra na contagem com o aviso: a instalação local não reproduziu o valor publicado em "
                          f"{_lista([NOMES_BASE[b] for b in i.bases_nao_reproduz])}.")
    partes.extend(frases_7_11)
    # DESVIO DA ESPECIFICAÇÃO: as duas linhas de contagem abaixo não têm frase fixada.
    if mudancas_7_12:
        partes.append(f"Na sensibilidade com impostores só do mesmo lado, {len(mudancas_7_12)} rótulo(s) da seção 7.2 "
                      f"muda(m): {_lista(mudancas_7_12)}.")
    else:
        partes.append("Na sensibilidade com impostores só do mesmo lado, nenhum rótulo da seção 7.2 muda.")
    partes.append(f"Contagem da seção 7.3 (pares que cada comparador compara): {contagem_7_3.get('adverso', 0)} adverso(s), "
                  f"{contagem_7_3.get('neutro', 0)} neutro(s) e {contagem_7_3.get('favoravel', 0)} favorável(is).")
    partes.extend(linhas_7_3)
    partes.append("A decisão registrada do E1 (A contra o open-iris 1.11.2, política reject, margem de 1 p.p.) não muda. "
                  "Os comparadores novos entram como descrição post hoc.")
    partes.extend(frases_7_1_adversas)
    return " ".join(partes)


FRASE_X08 = "O bloco X08 (OSIRIS v4.1) não foi executado: {motivo}."
PALAVRAS_PROIBIDAS = ("não inferior", "não inferioridade", "H0", "rejeitada", "demonstrada", "confirma", "robusto",
                      "se sustenta", "competitivo", "estado da arte")


def conferir_palavras(texto: str) -> list[str]:
    """Seção 7: palavras reservadas à decisão do E1 ou proibidas no texto novo."""
    achadas = []
    for p in PALAVRAS_PROIBIDAS:
        if re.search(rf"(?<![\w]){re.escape(p)}(?![\w])", texto, flags=re.IGNORECASE):
            achadas.append(p)
    return achadas


# ============================================================================
# Etapa avaliar
# ============================================================================

def _aplicar(m: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.where(m, np.nan, v).astype(np.float32)


class Avaliacao:
    """Cálculos da etapa ``avaliar`` (seções 4.7 e 4.8), acumulados para as tabelas, as frases e o relatório."""

    def __init__(self, ex: ExecucaoX07, tmpl: Mapping[tuple[str, str], Templates], ce: Mapping[str, Any]) -> None:
        self.ex = ex
        self.p = ex.parametros
        self.tmpl = tmpl
        self.ce = ce
        inc = self.p["incerteza"]
        self.n_boot, self.ci = int(inc["n_boot"]), float(inc["ci_level"])
        self.n_folds = int(inc["n_folds"])
        self.sementes = fold_bootstrap_seeds(int(inc["semente_bootstrap"]), self.n_folds)
        self.metricas = tuple(inc["metricas"])
        self.met_semregra = tuple(inc["metricas_semregra"])
        self.met_lado = tuple(inc["metricas_mesmo_lado"])
        self.ilustrativa = str(inc["metrica_ilustrativa"])
        self.linhas_met: list[dict] = []
        self.met: dict[tuple, dict[Any, float]] = {}
        self.dif_fold: dict[tuple[str, str, str], list[Bootstrap]] = {}
        self.dif: dict[tuple[str, str, str], Bootstrap] = {}
        self.linhas_dif: list[dict] = []
        self.fte_fold: dict[tuple[str, str, str], list[tuple[float, np.ndarray, int, int]]] = {}
        # (sistema, base) -> um item por conjunto da base (cinco folds no Thousand, um no Interval e no Lamp):
        # motivo por imagem do conjunto, indivíduo de cada imagem e multiplicidades do bootstrap.
        self.fte_partes: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self.linhas_conj: list[dict] = []
        self.lim_val: list[dict] = []
        self.ap: dict[tuple[str, str, str], list[dict]] = {}
        self.det: dict[int, dict[str, dict]] = {}
        self.sem_escore: dict[tuple[str, str], int] = {}
        self.codes_b: dict[str, np.ndarray] = {}

    # -- utilidades --------------------------------------------------------

    def sistemas(self, base: str) -> list[str]:
        out = []
        if ("hdbif", base) in self.tmpl:
            out += ["hdbif", "hdbif_semregra"]
        if ("arciris", base) in self.tmpl:
            out.append("arciris")
        return out

    def t_de(self, sistema: str, base: str) -> Templates:
        return self.tmpl[("hdbif" if sistema.startswith("hdbif") else sistema, base)]

    def escores(self, sistema: str, conjunto: str) -> tuple[np.ndarray, dict]:
        return self.ex.escores_de(caminho_escores(self.ex, sistema, conjunto))

    def ok_b(self, base: str, image_ids: Sequence[str]) -> np.ndarray:
        if base not in self.codes_b:
            from irisauth.baseline.codes import codes_file, load_codes

            c = load_codes(codes_file(self.ex.cfg, base))
            self.codes_b[base] = dict(zip(c.image_ids.astype(str), c.ok))
        d = self.codes_b[base]
        return np.asarray([bool(d.get(str(i), False)) for i in image_ids])

    def ok_img(self, sistema: str, base: str, image_ids: Sequence[str]) -> np.ndarray:
        if sistema == SISTEMA_B:
            return self.ok_b(base, image_ids)
        t = self.t_de(sistema, base)
        return t.ok_de(sistema)[linhas_dos_templates(t, image_ids)]

    def i13(self, nome: str, base: str, pares: layout.PairSet, C: Mapping[str, np.ndarray]) -> None:
        for sis, s in C.items():
            fin = s[np.isfinite(s)]
            self.ex.booleano("I13", f"{sis}/{nome}: escores em [0, 1]", bool(((fin >= 0) & (fin <= 1)).all()),
                             "seção 5, I13")
            ok = self.ok_img(sis, base, pares.image_ids)
            sem = ~(ok[pares.idx_a] & ok[pares.idx_b])
            self.ex.booleano("I13", f"{sis}/{nome}: NaN em todo par com imagem sem template", bool(np.isnan(s[sem]).all()),
                             "seção 5, I13")
            self.ex.conferir("I13", f"{sis}/{nome}: um escore por par", int(s.size), pares.n_pairs, 0.0, "seção 5, I13")

    def metrica_linhas(self, sistema: str, fold: Any, base: str, conjunto: str, leitura: str, leitura_de: str,
                       score: np.ndarray, label: np.ndarray, politica: str, n_individuos: int) -> dict:
        m = metricas_do_bloco(score, label, politica, (0.01, 0.001, 0.0001))
        # DESVIO DA ESPECIFICAÇÃO (seção 6, metricas.csv): coluna a mais, leitura_de, com o comparador que define a
        # máscara das leituras comum_ac, comum_bc e comum_todos.
        for nome in ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "fnmr@fmr=0.0001", "auc", "dprime"):
            self.linhas_met.append({"sistema": sistema, "fold": fold, "base": base, "conjunto": conjunto,
                                    "leitura": leitura, "leitura_de": leitura_de, "metrica": nome, "valor": m[nome],
                                    **m["_n"], "n_individuos": n_individuos})
            self.met.setdefault((sistema, base, leitura, leitura_de, nome), {})[fold] = m[nome]
        return m

    # -- leituras e diferenças -----------------------------------------------

    def comparacoes(self, base: str, C: Mapping[str, np.ndarray], A: Sequence[np.ndarray], B: np.ndarray
                    ) -> list[tuple[str, str, list[np.ndarray], list[np.ndarray], str, tuple[str, ...]]]:
        """(comparação, leitura, xs, ys, política, métricas) da seção 4.7, para um conjunto."""
        out = []
        todos = [s for s in ("hdbif", "arciris") if s in C]
        m_todos = np.isnan(B)
        for s in todos:
            m_todos = m_todos | np.isnan(C[s])
        for c in [s for s in SISTEMAS_NOVOS if s in C]:
            mets = self.met_semregra if c == "hdbif_semregra" else self.metricas
            x = C[c]
            m_ac = np.isnan(x)
            m_bc = np.isnan(x) | np.isnan(B)
            out.append((f"{c}-cnn", "reject", [x], list(A), "reject", mets))
            out.append((f"{c}-cnn", "comum_ac", [_aplicar(m_ac, x)], [_aplicar(m_ac, a) for a in A], "omit", mets))
            out.append((f"{c}-openiris", "reject", [x], [B], "reject", mets))
            out.append((f"{c}-openiris", "comum_bc", [_aplicar(m_bc, x)], [_aplicar(m_bc, B)], "omit", mets))
            if c in todos:
                out.append((f"{c}-cnn", "comum_todos", [_aplicar(m_todos, x)], [_aplicar(m_todos, a) for a in A], "omit",
                            mets))
                out.append((f"{c}-openiris", "comum_todos", [_aplicar(m_todos, x)], [_aplicar(m_todos, B)], "omit",
                            mets))
        return out

    def metricas_do_conjunto(self, nome: str, base: str, fold: Any, pares: layout.PairSet, A: Sequence[np.ndarray],
                             B: np.ndarray, C: Mapping[str, np.ndarray]) -> None:
        S = len(pares.subjects)
        lab = pares.label
        folds_a = [fold] if fold is not None else list(range(len(A)))
        for k, a in zip(folds_a, A):
            self.metrica_linhas(SISTEMA_A, k, base, nome, "reject", "", a, lab, "reject", S)
        fb = fold if fold is not None else ""
        for pol in ("reject", "omit"):
            self.metrica_linhas(SISTEMA_B, fb, base, nome, pol, "", B, lab, pol, S)
            for c, x in C.items():
                self.metrica_linhas(c, fb, base, nome, pol, "", x, lab, pol, S)
        todos = [s for s in ("hdbif", "arciris") if s in C]
        m_todos = np.isnan(B)
        for s in todos:
            m_todos = m_todos | np.isnan(C[s])
        for c, x in C.items():
            m = np.isnan(x)
            self.metrica_linhas(c, fb, base, nome, "comum_ac", c, _aplicar(m, x), lab, "omit", S)
            for k, a in zip(folds_a, A):
                self.metrica_linhas(SISTEMA_A, k, base, nome, "comum_ac", c, _aplicar(m, a), lab, "omit", S)
            m = np.isnan(x) | np.isnan(B)
            self.metrica_linhas(c, fb, base, nome, "comum_bc", c, _aplicar(m, x), lab, "omit", S)
            self.metrica_linhas(SISTEMA_B, fb, base, nome, "comum_bc", c, _aplicar(m, B), lab, "omit", S)
        if todos:
            sist = "+".join(["openiris", *todos])
            for k, a in zip(folds_a, A):
                self.metrica_linhas(SISTEMA_A, k, base, nome, "comum_todos", sist, _aplicar(m_todos, a), lab, "omit", S)
            self.metrica_linhas(SISTEMA_B, fb, base, nome, "comum_todos", sist, _aplicar(m_todos, B), lab, "omit", S)
            for s in todos:
                self.metrica_linhas(s, fb, base, nome, "comum_todos", sist, _aplicar(m_todos, C[s]), lab, "omit", S)

    def linha_dif(self, comp: str, escopo: str, base: str, leitura: str, b: Bootstrap) -> None:
        for metrica, est in b.diff.items():
            self.linhas_dif.append({
                "comparacao": comp, "escopo": escopo, "base": base, "leitura": leitura, "metrica": metrica,
                "estimativa": est.estimate, "ic_baixo": est.ci_low, "ic_alto": est.ci_high, "erro_padrao": est.std_error,
                "n_boot": est.n_boot, "n_validas": est.n_valid, "semente_bootstrap": b.semente, "modo": b.modo,
                "n_individuos": b.n_individuos, "rotulo_ic": rotulo_ic(est, metrica, self.n_boot, self.ilustrativa),
                "limite_contra_1pp": limite_contra_1pp(est) if metrica == METRICA_EER else ""})

    def diferencas_fold(self, k: int, pares: layout.PairSet, A: np.ndarray, B: np.ndarray, C: Mapping[str, np.ndarray]
                        ) -> None:
        for comp, leitura, xs, ys, pol, mets in self.comparacoes("thousand", C, [A], B):
            b = diferenca_fold(xs[0], ys[0], pares, mets, pol, self.sementes[k], self.n_boot, self.ci)
            self.dif_fold.setdefault((comp, "thousand", leitura), []).append(b)
            self.linha_dif(comp, f"fold{k}", "thousand", leitura, b)

    def mesmo_lado(self, k: int, pares: layout.PairSet, A: np.ndarray, B: np.ndarray, C: Mapping[str, np.ndarray]) -> None:
        sel = selecao_mesmo_lado(pares)
        lab = pares.label[sel]
        for c in [s for s in ("hdbif", "arciris") if s in C]:
            x = C[c]
            m_ac, m_bc = np.isnan(x), np.isnan(x) | np.isnan(B)
            itens = [(f"{c}-cnn", "reject_mesmo_lado", x, A, "reject"),
                     (f"{c}-cnn", "comum_ac_mesmo_lado", _aplicar(m_ac, x), _aplicar(m_ac, A), "omit"),
                     (f"{c}-openiris", "reject_mesmo_lado", x, B, "reject"),
                     (f"{c}-openiris", "comum_bc_mesmo_lado", _aplicar(m_bc, x), _aplicar(m_bc, B), "omit")]
            for comp, leitura, xx, yy, pol in itens:
                b = diferenca_fold(xx, yy, pares, self.met_lado, pol, self.sementes[k], self.n_boot, self.ci, sel)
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

    # -- falha de extração ----------------------------------------------------

    def fte(self, base: str, nome: str, fold: Any, pares: layout.PairSet, M: np.ndarray,
            C: Mapping[str, np.ndarray], B: np.ndarray) -> None:
        suj = sujeito_das_imagens(pares)
        gen = pares.label == 1
        for sis in [*C.keys(), SISTEMA_B]:
            ok = self.ok_img(sis, base, pares.image_ids)
            falhou = ~ok
            taxa, rep = taxa_falha_replicas(falhou, suj, M)
            self.fte_fold.setdefault((sis, base, "total"), []).append((taxa, rep, int(falhou.sum()), int(falhou.size)))
            if sis != SISTEMA_B:
                t = self.t_de(sis, base)
                rows = linhas_dos_templates(t, pares.image_ids)
                motivos = t.motivo[rows] if sis != "hdbif_semregra" else np.where(t.tem_codigo[rows], "", t.status[rows])
                # CORREÇÃO de 21/11/2026 (adendo 4 da seção 8 do PLANO.md): os motivos do conjunto ficam guardados
                # e as linhas por motivo saem em ``itens_fte``, com zero nos folds em que o motivo não aparece.
                self.fte_partes.setdefault((sis, base), []).append((motivos, suj, M))
            s = C.get(sis, B)
            self.linhas_conj.append({
                "sistema": sis, "fold": fold if fold is not None else "", "base": base, "conjunto": nome,
                "n_imagens": int(falhou.size), "n_imagens_sem_template": int(falhou.sum()), "taxa": float(falhou.mean()),
                "n_genuinos_sem_comparacao": int(np.isnan(s[gen]).sum()),
                "n_impostores_sem_comparacao": int(np.isnan(s[~gen]).sum()),
                "taxa_genuinos": float(np.isnan(s[gen]).mean()), "taxa_impostores": float(np.isnan(s[~gen]).mean()),
                "n_pares_sem_escore_por_mascara": self.sem_escore.get((sis, nome))})

    # -- limiares de validação -------------------------------------------------

    def limiares(self, k: int, pares: layout.PairSet, C: Mapping[str, np.ndarray]) -> None:
        from irisauth.experiments.complementar import e1_alcance, validacao_b

        M = draw_multiplicities(len(pares.subjects), self.n_boot, self.sementes[k])
        est = e1_alcance.Estrutura.de_pares(pares.label, pares.subj_a, pares.subj_b, len(pares.subjects))
        nome_val = layout.thousand_pairset_name("val", k)
        pv = self.ex.pares(nome_val)
        for c in [s for s in ("hdbif", "arciris") if s in C]:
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

    def thousand(self, reg: Registrados) -> None:
        sis = self.sistemas("thousand")
        if not sis:
            return
        for k in range(self.n_folds):
            nome = layout.thousand_pairset_name("test", k)
            pares = self.ex.pares(nome)
            A, _ = reg.escore(k, SISTEMA_A, nome)
            B, _ = reg.escore(k, SISTEMA_B, nome)
            C = {}
            for s in sis:
                C[s], meta = self.escores(s, nome)
                self.sem_escore[(s, nome)] = meta.get("n_pares_sem_escore_por_mascara")
            self.i13(nome, "thousand", pares, C)
            self.metricas_do_conjunto(nome, "thousand", k, pares, [A], B, C)
            self.diferencas_fold(k, pares, A, B, C)
            self.mesmo_lado(k, pares, A, B, C)
            M = draw_multiplicities(len(pares.subjects), self.n_boot, self.sementes[k])
            self.fte("thousand", nome, k, pares, M, C, B)
            self.limiares(k, pares, C)
            self.det[k] = {}
            for rot, s in (("A", A), ("B", B), *(((x, C[x]) for x in ("hdbif", "arciris") if x in C))):
                g, i = biometric.split_scores(s, pares.label)
                self.det[k][rot] = biometric.det_points(g, i, "reject", max_points=300)
            reg.esquecer(nome)
            log.info("avaliar: Fold %d concluído", k + 1)
        for chave, itens in self.dif_fold.items():
            if chave[1] == "thousand":
                agg = agregado_independente(itens, self.ci)
                self.dif[chave] = agg
                self.linha_dif(chave[0], "agregado", "thousand", chave[2], agg)

    def fora_do_thousand(self, reg: Registrados) -> None:
        inc = self.p["incerteza"]
        for base in ("interval", "lamp"):
            sis = self.sistemas(base)
            if not sis:
                continue
            nome = CONJUNTO_DA_BASE[base]
            pares = self.ex.pares(nome)
            A = [reg.escore(k, SISTEMA_A, nome)[0] for k in range(self.n_folds)]
            B, _ = reg.escore(0, SISTEMA_B, nome)
            C = {}
            for s in sis:
                C[s], meta = self.escores(s, nome)
                self.sem_escore[(s, nome)] = meta.get("n_pares_sem_escore_por_mascara")
            self.i13(nome, base, pares, C)
            self.metricas_do_conjunto(nome, base, None, pares, A, B, C)
            sem = int(inc["sementes_conjuntas"][base])
            M = multiplicidades_conjuntas(pares, sem, self.n_boot)
            for comp, leitura, xs, ys, pol, mets in self.comparacoes(base, C, A, B):
                b = diferenca_conjunta(xs, ys, pares, M, mets, pol, sem, self.ci)
                self.dif[(comp, base, leitura)] = b
                self.linha_dif(comp, "agregado", base, leitura, b)
            self.fte(base, nome, None, pares, M, C, B)
            reg.esquecer(nome)
            log.info("avaliar: %s concluído", base)

    # -- tabelas --------------------------------------------------------------

    def itens_fte(self) -> dict[tuple[str, str, str], list[tuple[float, np.ndarray, int, int]]]:
        """Itens de ``falhas_por_base.csv`` por (sistema, base, motivo): um por conjunto da base.

        CORREÇÃO de 21/11/2026 (adendo 4 da seção 8 do PLANO.md). Pela seção 4.5, a taxa por base é "falhas /
        imagens do manifesto", e pela seção 4.8 o agregado do Thousand é a média dos cinco folds. Cada motivo entra,
        portanto, com um item em todo conjunto da base, com zero falhas (taxa 0 e réplicas 0) nos folds em que ele não
        aparece. Antes, a média, as réplicas e a soma de ``n_imagens`` das linhas por motivo só usavam os folds em que
        o motivo aparecia. A linha ``total`` não muda.
        """
        itens = dict(self.fte_fold)
        for (sis, base), partes in self.fte_partes.items():
            motivos = sorted(set().union(*(set(m.tolist()) for m, _suj, _M in partes)) - {""})
            for mot in motivos:
                lista = []
                for m, suj, M in partes:
                    f = m == mot
                    tx, rp = taxa_falha_replicas(f, suj, M)
                    lista.append((tx, rp, int(f.sum()), int(f.size)))
                itens[(sis, base, mot)] = lista
        return itens

    def linhas_falhas_por_base(self) -> list[dict]:
        out = []
        for (sis, base, mot), itens in sorted(self.itens_fte().items()):
            taxa = float(np.mean([t for t, _r, _n, _N in itens]))
            rep = np.vstack([r for _t, r, _n, _N in itens]).mean(axis=0)
            lo, hi = percentile_ci(rep, self.ci)
            out.append({"sistema": sis, "base": base, "motivo": mot, "n_imagens": sum(N for *_x, N in itens),
                        "n_falhas": sum(n for _t, _r, n, _N in itens), "taxa": taxa, "ic_baixo": lo, "ic_alto": hi})
        return out

    def linhas_metricas_agregadas(self) -> list[dict]:
        out = []
        for (sis, base, leitura, de, metrica), por_fold in sorted(self.met.items(), key=lambda kv: str(kv[0])):
            if base == "thousand" and len(por_fold) > 1:
                out.append({"sistema": sis, "fold": "agregado", "base": base, "conjunto": "thousand_test (média dos folds)",
                            "leitura": leitura, "leitura_de": de, "metrica": metrica,
                            "valor": float(np.mean(list(por_fold.values())))})
            elif base != "thousand" and sis == SISTEMA_A and len(por_fold) > 1:
                out.append({"sistema": sis, "fold": "media_dos_modelos", "base": base, "conjunto": CONJUNTO_DA_BASE[base],
                            "leitura": leitura, "leitura_de": de, "metrica": metrica,
                            "valor": float(np.mean(list(por_fold.values())))})
        return out

    def valor(self, sis: str, base: str, leitura: str, de: str, metrica: str) -> float:
        por = self.met.get((sis, base, leitura, de, metrica), {})
        return float(np.mean(list(por.values()))) if por else float("nan")

    def linhas_a_priori(self) -> list[dict]:
        out = []
        for (c, pol, chave), itens in sorted(self.ap.items()):
            for r in itens:
                if r["nao_finito"]:
                    out.append({"sistema": c, "politica": pol, "chave": chave, "escopo": f"fold{r['fold']}",
                                "limiar": "limiar não finito"})
                    continue
                flo, fhi = percentile_ci(r["fmr_rep"], self.ci)
                nlo, nhi = percentile_ci(r["fnmr_rep"], self.ci)
                out.append({"sistema": c, "politica": pol, "chave": chave, "escopo": f"fold{r['fold']}",
                            "limiar": r["limiar"], "fmr_validacao": r["fmr_validacao"],
                            "fnmr_validacao": r["fnmr_validacao"], "fmr_teste": r["fmr_teste"], "fmr_ic_inferior": flo,
                            "fmr_ic_superior": fhi, "fnmr_teste": r["fnmr_teste"], "fnmr_ic_inferior": nlo,
                            "fnmr_ic_superior": nhi, "falsos_aceites": r["falsos_aceites"]})
            if itens and not any(r["nao_finito"] for r in itens):
                fe, ne = self.estimativas_a_priori(c, pol, chave)
                out.append({"sistema": c, "politica": pol, "chave": chave, "escopo": "agregado", "limiar": None,
                            "fmr_validacao": float(np.mean([r["fmr_validacao"] for r in itens])),
                            "fnmr_validacao": float(np.mean([r["fnmr_validacao"] for r in itens])),
                            "fmr_teste": fe.estimate, "fmr_ic_inferior": fe.ci_low, "fmr_ic_superior": fe.ci_high,
                            "fnmr_teste": ne.estimate, "fnmr_ic_inferior": ne.ci_low, "fnmr_ic_superior": ne.ci_high,
                            "falsos_aceites": int(sum(r["falsos_aceites"] for r in itens))})
        return out

    def estimativas_a_priori(self, c: str, pol: str, chave: str) -> tuple[Estimate | None, Estimate | None]:
        itens = self.ap.get((c, pol, chave), [])
        if not itens or any(r["nao_finito"] for r in itens):
            return None, None
        fe = Estimate.from_samples("fmr", float(np.mean([r["fmr_teste"] for r in itens])),
                                   np.vstack([r["fmr_rep"] for r in itens]).mean(axis=0), self.ci)
        ne = Estimate.from_samples("fnmr", float(np.mean([r["fnmr_teste"] for r in itens])),
                                   np.vstack([r["fnmr_rep"] for r in itens]).mean(axis=0), self.ci)
        return fe, ne

    def cruzamento(self) -> list[dict]:
        out = []
        for base in BASES:
            mani = layout.load_manifest(self.ex.cfg, base)["image_id"].astype(str).tolist()
            sist = [SISTEMA_B] + [s for s in ("hdbif", "arciris") if (s, base) in self.tmpl]
            sem = {s: ~self.ok_img(s, base, mani) for s in sist}
            for i, s1 in enumerate(sist):
                for s2 in sist[i + 1:]:
                    a, b = sem[s1], sem[s2]
                    out.append({"base": base, "sistema_1": s1, "sistema_2": s2, "n_imagens": len(mani),
                                "so_1": int((a & ~b).sum()), "so_2": int((~a & b).sum()), "ambos": int((a & b).sum()),
                                "nenhum": int((~a & ~b).sum())})
        return out

    def regra_do_artigo(self) -> list[dict]:
        out = []
        lim = self.p["regras"]
        for base in BASES:
            if ("hdbif", base) not in self.tmpl:
                continue
            t = self.tmpl[("hdbif", base)]
            out.append({"base": base, "n_imagens": int(t.image_ids.size), "n_rejeitadas_regra_rh": int((~t.ok).sum()),
                        "n_rejeitadas_regra_v_a4": int(regra_va4(t.tem_codigo, t.pupil_xyr, t.iris_xyr, t.area_mascara_px,
                                                                 lim["v_a4"]).sum()),
                        "n_alfa_entre_075_e_080": int(alfa_entre_075_e_080(t.tem_codigo, t.pupil_xyr, t.iris_xyr).sum())})
        return out

    def gravar_replicas(self) -> None:
        for (comp, base, leitura), agg in self.dif.items():
            arrays: dict[str, np.ndarray] = {}
            for grupo, ests in (("x", agg.x), ("y", agg.y), ("diff", agg.diff)):
                if "eer" in ests:
                    arrays[f"{grupo}_eer_agregado"] = ests["eer"].samples
            for k, b in enumerate(self.dif_fold.get((comp, base, leitura), [])):
                arrays[f"diff_eer_fold{k}"] = b.diff["eer"].samples
                arrays[f"x_eer_fold{k}"] = b.x["eer"].samples
                arrays[f"y_eer_fold{k}"] = b.y["eer"].samples
            self.ex.npz_artefato(f"bootstrap/replicas_{comp}_{base}_{leitura}.npz", **arrays)


# ============================================================================
# Leitura (frases da seção 7) e relatório
# ============================================================================

def _veredito_do(ce: Mapping[str, Any], sistema: str) -> dict[str, dict]:
    chave = "hdbif_semregra" if sistema == "hdbif" else sistema
    out = {}
    for base in ("thousand", "lamp"):
        v = ce["veredito"].get(f"{chave}/{base}")
        if v and v.get("veredito") in ("reproduz", "nao_reproduz"):
            out[base] = v
    return out


def montar_leitura(av: Avaliacao) -> dict:
    """Todas as frases da seção 7 a partir dos números calculados (sem arredondamento nas condições)."""
    p = av.p
    lim = p["leitura"]
    ce = av.ce
    avisos = ce.get("aviso_falha_local", {})
    fr: dict[str, Any] = {"7.1": {}, "7.2": {}, "7.3": {}, "7.4": {}, "7.6": [], "7.7": [], "7.8": "", "7.9": {},
                          "7.11": [], "7.12": [], "rotulos": {}, "avisos": {}}
    fb = {(r["sistema"], r["base"]): r for r in av.linhas_falhas_por_base() if r["motivo"] == "total"}
    cruz = av.cruzamento()
    itens_sintese: list[ItemSintese] = []
    adv_7_1, linhas_7_3, mud_7_12, frases_711 = [], [], [], []
    cont_73: dict[str, int] = {}
    algum_repete = False
    for c in ("hdbif", "arciris"):
        nome = NOMES_SISTEMA[c]
        rodou = ("thousand" in [b for (m, b) in av.tmpl if m == c])
        for base in BASES:
            a = avisos.get(f"{c}/{base}")
            if a and a.get("aviso"):
                fr["avisos"][f"{c}/{base}"] = frase_aviso(nome, base, a)
        av_t = fr["avisos"].get(f"{c}/thousand", "")
        vered = _veredito_do(ce, c)
        nao_rep = bool(vered) and all(v["veredito"] == "nao_reproduz" for v in vered.values())
        base_v = "thousand" if "thousand" in vered else (next(iter(vered)) if vered else "thousand")
        direcao = ""
        if vered:
            v = vered[base_v]
            direcao = "maior" if 100.0 * float(v["eer_local"]) > float(v["eer_publicado"]) else "menor"
        item = ItemSintese(nome, rodou, fora_da_contagem=nao_rep, direcao_local=direcao, base_veredito=base_v,
                           sem_veredito=not vered,
                           motivo_fora=("não rodou no Thousand" if not rodou else
                                        ("a instalação local não reproduziu o valor publicado" if nao_rep else "")),
                           bases_nao_reproduz=[b for b, v in vered.items() if v["veredito"] == "nao_reproduz"])
        if item.bases_nao_reproduz:
            # DESVIO DA ESPECIFICAÇÃO (seção 7.7, item 1): "com o aviso em toda linha" não fixa o texto do aviso; sai
            # uma frase descritiva depois das tabelas.
            fr.setdefault("avisos_veredito", []).append(
                f"Aviso em toda linha do {nome}: a instalação local não reproduziu o valor publicado em "
                f"{_lista([NOMES_BASE[b] for b in item.bases_nao_reproduz])} (seção 7.7).")
        if rodou:
            n_tot = int(fb[(c, "thousand")]["n_falhas"])
            N_tot = int(fb[(c, "thousand")]["n_imagens"])
            k_b = next((int(r["ambos"]) for r in cruz if r["base"] == "thousand" and r["sistema_1"] == SISTEMA_B
                        and r["sistema_2"] == c), 0)
            r71, t71 = frase_7_1(nome, n_tot, N_tot, k_b, c == "hdbif", lim)
            fte = n_tot / N_tot
            fr["7.1"][c] = t71 + (" " + av_t if av_t else "")
            fr["rotulos"][f"7.1/{c}"] = r71
            if r71 == "adverso":
                adv_7_1.append(t71.split(". ")[0] + ".")
            for metrica in (METRICA_EER, METRICA_FNMR_01):
                d = av.dif[(f"{c}-cnn", "thousand", "reject")].diff[metrica]
                r72, t72 = frase_7_2(nome, d, metrica, fte)
                fr["7.2"][f"{c}/{metrica}"] = t72 + (" " + av_t if av_t else "")
                fr["rotulos"][f"7.2/{c}/{metrica}"] = r72
                d3 = av.dif[(f"{c}-cnn", "thousand", "comum_ac")].diff[metrica]
                r73, t73 = frase_7_3(nome, d3, metrica)
                fr["7.3"][f"{c}/{metrica}"] = t73
                fr["rotulos"][f"7.3/{c}/{metrica}"] = r73
            item.rotulo_72 = fr["rotulos"][f"7.2/{c}/{METRICA_EER}"]
            item.est_72 = av.dif[(f"{c}-cnn", "thousand", "reject")].diff[METRICA_EER]
            r73e = fr["rotulos"][f"7.3/{c}/{METRICA_EER}"]
            if not nao_rep:
                cont_73[r73e] = cont_73.get(r73e, 0) + 1
                linhas_7_3.append(fr["7.3"][f"{c}/{METRICA_EER}"])
            fr["7.4"][c] = frase_7_4(nome, av.dif[(f"{c}-openiris", "thousand", "reject")].diff[METRICA_EER],
                                     av.dif[(f"{c}-openiris", "thousand", "comum_bc")].diff[METRICA_EER])
            rep, t711 = frase_7_11(nome, item.rotulo_72, r73e, fte)
            algum_repete |= rep
            frases_711.append(t711)
            fr["7.11"].append(t711)
            for leitura, todos_l in (("reject", "reject_mesmo_lado"), ("comum_ac", "comum_ac_mesmo_lado")):
                d0 = av.dif[(f"{c}-cnn", "thousand", leitura)]
                d1 = av.dif[(f"{c}-cnn", "thousand", todos_l)]
                muda, t712 = frase_7_12(nome, leitura, d1.diff[METRICA_EER], d0.diff[METRICA_EER],
                                        d0.y[METRICA_EER].estimate, d1.y[METRICA_EER].estimate,
                                        d0.x[METRICA_EER].estimate, d1.x[METRICA_EER].estimate)
                fr["7.12"].append(t712)
                if muda and leitura == "reject":
                    mud_7_12.append(nome)
            fe, ne = av.estimativas_a_priori(c, "reject", "fmr_0.001")
            nf = [r["fold"] for r in av.ap.get((c, "reject", "fmr_0.001"), []) if r["nao_finito"]]
            fr["7.9"][c] = frase_7_9(nome, fe, ne, nf)
        itens_sintese.append(item)
        for base in ("interval", "lamp"):
            if (c, base) not in av.tmpl:
                continue
            x = av.valor(c, base, "reject", "", METRICA_EER)
            y = av.valor(SISTEMA_A, base, "reject", "", METRICA_EER)
            z = av.valor(SISTEMA_B, base, "reject", "", METRICA_EER)
            t76 = frase_7_6(base, nome, x, y, z, av.dif[(f"{c}-cnn", base, "reject")].diff[METRICA_EER], c)
            a = fr["avisos"].get(f"{c}/{base}")
            fr["7.6"].append(t76 + (" " + a if a else ""))
    if ("hdbif", "thousand") in av.tmpl:
        fr["7.8"] = frase_7_8(av.dif[("hdbif-cnn", "thousand", "reject")].x[METRICA_EER].estimate,
                              av.dif[("hdbif_semregra-cnn", "thousand", "reject")].x[METRICA_EER].estimate,
                              av.dif[("hdbif-cnn", "thousand", "reject")].diff[METRICA_EER],
                              av.dif[("hdbif_semregra-cnn", "thousand", "reject")].diff[METRICA_EER])
    if not algum_repete:
        frases_711.append(FRASE_7_11_NENHUM)
        fr["7.11"].append(FRASE_7_11_NENHUM)
    ref = p["conferencia_externa"]
    for chave, v in sorted(ce.get("veredito", {}).items()):
        if chave.startswith("contagens/"):
            continue
        sis, base = chave.split("/")
        if sis == "hdbif":
            continue
        fonte = ref["referencia"].get(sis, {}).get("fonte", "")
        tol = ref["tolerancias_pp"].get(sis)
        fr["7.7"].append(frase_7_7(sis, base, v, fonte, tol))
    fr["7.7"].append("O artigo não define FTE; a comparação não tem veredito.")
    sint = frase_7_5(itens_sintese, adv_7_1, linhas_7_3, cont_73, mud_7_12, frases_711)
    for c in ("hdbif", "arciris"):
        a = fr["avisos"].get(f"{c}/thousand")
        if a and any(i.nome == NOMES_SISTEMA[c] and i.rodou_thousand for i in itens_sintese):
            sint += " " + a
    fr["7.5"] = sint
    fr["x08"] = FRASE_X08.format(motivo=lim["x08_motivo_nao_execucao"])
    return fr


def _figuras(ex: ExecucaoX07, av: Avaliacao) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm  # noqa: F401 - só para garantir que a escala probit está disponível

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
        fig.suptitle(ex.legenda("Curvas DET no Thousand, política reject"), fontsize=9)
        ex.figura(fig, "det_thousand.png")
        plt.close(fig)
        nomes.append("det_thousand.png")
    linhas = [(f"{c} {b} {l}", av.dif[(c, b, l)].diff["eer"]) for (c, b, l) in sorted(av.dif)
              if l in ("reject", "comum_ac", "comum_bc") and not c.startswith("hdbif_semregra")]
    if linhas:
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(linhas) + 1.5))
        for y, (rot, e) in enumerate(linhas):
            ax.errorbar(100 * e.estimate, y, xerr=[[100 * (e.estimate - e.ci_low)], [100 * (e.ci_high - e.estimate)]],
                        fmt="o", color="k", capsize=3)
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_yticks(range(len(linhas)))
        ax.set_yticklabels([r for r, _ in linhas], fontsize=7)
        ax.set_xlabel("diferença de EER (p.p.), sistema novo menos referência")
        ax.set_title(ex.legenda("Diferenças de EER com IC de 95%"), fontsize=9)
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
        ax.set_title(ex.legenda("Falha de extração por sistema e base"), fontsize=9)
        ex.figura(fig, "falhas.png")
        plt.close(fig)
        nomes.append("falhas.png")
    return nomes


def _tabela_dif(ex: ExecucaoX07, av: Avaliacao, base: str, legenda: str) -> str:
    cab = ["Comparação", "Leitura", "EER (p.p.)", "IC de 95%", "FNMR em FMR 0,1% (p.p.)", "IC de 95%"]
    linhas = []
    for (comp, b, leit), r in sorted(av.dif.items()):
        if b != base:
            continue
        e = r.diff.get("eer")
        f = r.diff.get(METRICA_FNMR_01)
        linhas.append([comp.replace("-", " − "), leit, fmt_pp(e.estimate) if e else "", fmt_ic_pp(e.ci_low, e.ci_high) if e
                       else "", fmt_pp(f.estimate) if f else "", fmt_ic_pp(f.ci_low, f.ci_high) if f else ""])
    return ex.tabela_md(cab, linhas, legenda)


def fmt_cientifico(x: Any, casas: int = 2) -> str:
    """Número pequeno em notação científica, com vírgula (``6,90e-7``); ``0`` para zero e ``n/d`` para ausente."""
    if not _finito(x):
        return "n/d"
    if float(x) == 0.0:
        return "0"
    mantissa, expoente = f"{float(x):.{int(casas)}e}".split("e")
    return _sinal(f"{mantissa.replace('.', ',')}e{int(expoente)}")


def _fmt_angulo(x: Any) -> str:
    return _sinal(f"{float(x):.4g}".replace(".", ",")) if _finito(x) else "n/d"


def secao_i11(ex: ExecucaoX07, i10: Mapping[str, Any], tolerancia: float) -> str:
    """ADENDO 2 (regra corrigida 1 do X07): o I11 com a chamada em float64 e o número descritivo da chamada em float32.

    Lê o resumo do I11 gravado em ``conferencia_externa.json`` (chaves ``I11/<conjunto>``). Texto descritivo, sem
    veredito; a chamada em float32 não para a execução.
    """
    itens = [(k.split("/", 1)[1], v) for k, v in i10.items() if str(k).startswith("I11/") and isinstance(v, Mapping)]
    if not itens:
        return ""
    f32 = [(nome, dict(v.get("float32") or {})) for nome, v in itens]
    n = sum(int(v.get("pares_comparados") or 0) for _, v in itens)
    sem = sum(int(v.get("pulados_sem_template") or 0) for _, v in itens)
    e64 = sum(int(v.get("pulados_erro_acos") or 0) for _, v in itens)
    n32 = sum(int(d.get("pares_comparados") or 0) for _, d in f32)
    acima = sum(int(d.get("pares_acima_da_tolerancia") or 0) for _, d in f32)
    e32 = sum(int(d.get("pulados_erro_acos") or 0) for _, d in f32)
    tol = fmt_cientifico(tolerancia)
    t = (f"O controle I11 comparou o arccos do projeto com `matchVectors` da classe original, chamada pelo trabalhador "
         f"com cópias em float64 dos vetores gravados, como fixou o adendo 2 da seção 8 do plano, em "
         f"{common.fmt_int(n)} pares, com tolerância de {tol} rad. Ficaram de fora {common.fmt_int(sem)} pares em que "
         f"uma imagem não tem template do ArcIris e {common.fmt_int(e64)} pares em que `math.acos` lançou `ValueError` "
         "nessa chamada.")
    com_max = [(nome, d) for nome, d in f32 if _finito(d.get("maior_diferenca_rad"))]
    if com_max:
        nome, d = max(com_max, key=lambda it: float(it[1]["maior_diferenca_rad"]))
        t += (f" Com os vetores em float32, como gravados, a maior diferença de `matchVectors` contra o projeto foi de "
              f"{fmt_cientifico(d['maior_diferenca_rad'])} rad, no par de ângulo {_fmt_angulo(d.get('angulo_do_par_rad'))} "
              f"rad ({nome}), e {common.fmt_int(acima)} de {common.fmt_int(n32)} pares ficaram acima de {tol} rad.")
    else:
        t += " Com os vetores em float32, como gravados, nenhum par foi comparado."
    t += (f" Nessa chamada, `math.acos` lançou `ValueError` em {common.fmt_int(e32)} pares. É número descritivo e não "
          "para a execução: perto de ângulo zero, o arccos amplia o arredondamento do cosseno em float32, e essa chamada "
          "não entra em nenhum escore do projeto (seção 4.6).")
    cab = ["Conjunto", "Pares (float64)", "Sem template", "ValueError (float64)", "Pares (float32)",
           "Maior diferença em float32 (rad)", "Ângulo do par (rad)", f"Acima de {tol} rad (float32)",
           "ValueError (float32)"]
    linhas = []
    for (nome, v), (_n, d) in zip(itens, f32):
        linhas.append([nome, common.fmt_int(v.get("pares_comparados") or 0), common.fmt_int(v.get("pulados_sem_template") or 0),
                       common.fmt_int(v.get("pulados_erro_acos") or 0), common.fmt_int(d.get("pares_comparados") or 0),
                       fmt_cientifico(d.get("maior_diferenca_rad")), _fmt_angulo(d.get("angulo_do_par_rad")),
                       common.fmt_int(d.get("pares_acima_da_tolerancia") or 0),
                       common.fmt_int(d.get("pulados_erro_acos") or 0)])
    tabela = ex.tabela_md(cab, linhas, "Controle I11 do ArcIris: chamada em float64, que é a do controle, e chamada em "
                                       "float32, só descritiva (regra corrigida do adendo 2)")
    return "## Controle I11 do ArcIris (seção 5, regra corrigida do adendo 2)\n\n" + t + "\n\n" + tabela


def montar_relatorio(ex: ExecucaoX07, av: Avaliacao, fr: Mapping[str, Any], figuras: Sequence[str],
                     conf: Sequence[Mapping[str, Any]]) -> str:
    p = ex.parametros
    partes = []
    partes.append("## Ressalvas (seção 4.4)\n\n" + "\n".join(f"- {k}: {v}" for k, v in FRASES_F.items()))
    partes.append("## Conferência externa nas listas de pares do CVRL (seção 7.7)\n\n" + "\n\n".join(fr["7.7"]))
    cab = ["Sistema", "Base", "EER omit (%)", "Publicado (%)", "Diferença (p.p.)", "Tolerância (p.p.)", "Veredito",
           "FTE da lista (%)", "FTE publicada (%)"]
    def _pub(v: Any) -> str:
        return _fmt_pub(v) if _finito(v) else ""

    linhas = [[r["sistema"], r["base"], fmt_pct(r.get("eer_omit")) if _finito(r.get("eer_omit")) else "",
               _pub(r.get("eer_publicado")),
               _sinal(common.fmt_num(r.get("diferenca_pp"), 2)) if _finito(r.get("diferenca_pp")) else "",
               common.fmt_num(r.get("tolerancia_pp"), 2) if _finito(r.get("tolerancia_pp")) else "", r.get("veredito"),
               fmt_pct(r.get("fte_imagens")) if _finito(r.get("fte_imagens")) else "", _pub(r.get("fte_publicada"))]
              for r in conf]
    partes.append(ex.tabela_md(cab, linhas, "Conferência externa (F4, F5, F6)"))
    # Seção 4.10: "Ao lado, sem veredito: os valores da Tabela VII para HDBIF e ArcIris [...] e os da Tabela VIII".
    ce_p = p["conferencia_externa"]

    def _tab(sis: str, base: str) -> tuple[Any, Any]:
        met = "hdbif" if sis.startswith("hdbif") else sis
        t7 = (ce_p["referencia"]["openiris"].get(base, {}).get("eer") if met == "openiris"
              else (ce_p["tabela_vii"].get(met, {}).get(base) or {}).get("eer"))
        return t7, (ce_p["tabela_viii"].get(met) or {}).get(base)

    linhas_tab = [[r["sistema"], r["base"], fmt_pct(r.get("eer_omit")) if _finito(r.get("eer_omit")) else "",
                   _pub(_tab(r["sistema"], r["base"])[0]),
                   fmt_pct(r.get("eer_reject")) if _finito(r.get("eer_reject")) else "",
                   _pub(_tab(r["sistema"], r["base"])[1])] for r in conf]
    partes.append(ex.tabela_md(["Sistema", "Base", "EER omit (%)", "Tabela VII (%)", "EER reject (%)", "Tabela VIII (%)"],
                               linhas_tab, "Conferência externa: Tabelas VII (falhas descartadas) e VIII (falha como não "
                               "correspondência) do artigo ao lado, sem veredito (F4, F5, F6)"))
    i11 = secao_i11(ex, av.ce.get("i10_i11") or {}, float(p["controles"]["tolerancia_i11_rad"]))
    if i11:
        partes.append(i11)
    partes.append("## Falha de extração (seção 7.1)\n\n" + "\n\n".join(fr["7.1"].values()))
    fb = [r for r in av.linhas_falhas_por_base() if r["motivo"] == "total"]

    def _ic_taxa(r: Mapping[str, Any]) -> str:
        # Seção 4.8: com taxa pontual zero, o intervalo percentil não informa o limite superior; a tabela diz
        # "zero erro observado" e o número de comparações (aqui, imagens).
        if _finito(r["taxa"]) and float(r["taxa"]) == 0.0:
            return f"zero erro observado ({common.fmt_int(r['n_imagens'])} imagens)"
        return f"[{fmt_pct(r['ic_baixo'])}; {fmt_pct(r['ic_alto'])}]"

    partes.append(ex.tabela_md(["Sistema", "Base", "Imagens", "Sem template", "Taxa (%)", "IC de 95% (%)"],
                               [[r["sistema"], r["base"], common.fmt_int(r["n_imagens"]), common.fmt_int(r["n_falhas"]),
                                 fmt_pct(r["taxa"]), _ic_taxa(r)] for r in fb],
                               "Imagens sem template por sistema e base; as taxas de B são as do E1 (F2, F3, F6)"))
    cruz = av.cruzamento()
    partes.append(ex.tabela_md(["Base", "Sistema 1", "Sistema 2", "Imagens", "Só no 1", "Só no 2", "Nos dois", "Em nenhum"],
                               [[r["base"], r["sistema_1"], r["sistema_2"], common.fmt_int(r["n_imagens"]),
                                 common.fmt_int(r["so_1"]), common.fmt_int(r["so_2"]), common.fmt_int(r["ambos"]),
                                 common.fmt_int(r["nenhum"])] for r in cruz],
                               "Cruzamento das imagens sem template (seção 4.7)"))
    regra = av.regra_do_artigo()
    if regra:
        partes.append(ex.tabela_md(["Base", "Imagens", "Rejeitadas pela R-H", "Rejeitadas pela regra V-A4 do artigo",
                                    "α em (0,75; 0,8]"],
                                   [[r["base"], common.fmt_int(r["n_imagens"]), common.fmt_int(r["n_rejeitadas_regra_rh"]),
                                     common.fmt_int(r["n_rejeitadas_regra_v_a4"]), common.fmt_int(r["n_alfa_entre_075_e_080"])]
                                    for r in regra],
                                   "HDBIF: contagem da regra do artigo, sem recalcular métrica (seção 4.5)"))
    partes.append("## Thousand: diferenças contra A e contra B (seções 7.2 a 7.4)\n\n" +
                  "\n\n".join([*fr["7.2"].values(), *fr["7.3"].values(), *fr["7.4"].values()]))
    partes.append(_tabela_dif(ex, av, "thousand", "Thousand, agregado dos cinco folds (os folds estão em diferencas.csv): "
                                                  "sistema novo menos referência (F2, F5, F6)"))
    if fr.get("avisos_veredito"):
        partes.append("\n\n".join(fr["avisos_veredito"]))
    if fr.get("7.8"):
        partes.append("## HDBIF com e sem a regra de falha (seção 7.8)\n\n" + fr["7.8"])
    partes.append("## O padrão do E1 se repete? (seção 7.11)\n\n" + "\n\n".join(fr["7.11"]))
    partes.append("## Impostores só do mesmo lado do olho (seção 7.12)\n\n" + "\n\n".join(fr["7.12"]))
    if fr["7.6"]:
        partes.append("## Interval e Lamp (seção 7.6)\n\n" + "\n\n".join(fr["7.6"]))
        for base in ("interval", "lamp"):
            partes.append(_tabela_dif(ex, av, base, f"{NOMES_BASE[base]}: sistema novo menos referência (F1, F2, F3, F6)"))
            if fr.get("avisos_veredito"):
                partes.append("\n\n".join(fr["avisos_veredito"]))
    partes.append("## Limiar fixado na validação (seção 7.9)\n\n" + "\n\n".join(fr["7.9"].values()))
    partes.append("## Síntese sobre o bloqueio 2 (seção 7.5)\n\n" + fr["7.5"])
    partes.append("## Regras de falha\n\n" + "\n".join(f"- {t}" for t in regras_por_extenso(p)["r_h"]["limitacoes"]))
    partes.append("## O que o bloco não permite concluir (seção 8)\n\n"
                  "- Não cria teste de hipótese e não refaz a decisão do E1, que continua sendo A contra o open-iris "
                  "1.11.2 com reject.\n"
                  "- Não permite dizer que A é ou não é pior que pipelines segmentados em geral: são dois comparadores do "
                  "mesmo grupo de pesquisa, com o mesmo modelo de círculos.\n"
                  "- Não isola o efeito da segmentação (bloco X03).\n"
                  "- Não mede as submissões ao IREX X: mede a implementação em Python de um commit.\n"
                  "- A conferência externa não é replicação do artigo; 'reproduz' quer dizer só que o EER ficou dentro de "
                  "uma tolerância escolhida aqui.\n"
                  "- Nenhuma imagem foi aberta. Não se sabe por que um comparador rejeita ou erra numa imagem.\n"
                  "- Se as análises entram na dissertação, e com que rótulo, é decisão dos autores (D3).")
    partes.append("## X08\n\n" + fr["x08"])
    if figuras:
        # Seção 6: toda figura traz o rótulo (no título) e as frases F1 a F6 que couberem ao que mostra.
        ressalvas = {"det_thousand.png": "F2, F3, F4, F5 e F6", "diferencas_eer.png": "F1 a F6", "falhas.png": "F1 a F6"}
        blocos_fig = []
        for f in figuras:
            legenda_fig = ex.legenda(f"{f}: ressalvas {ressalvas.get(f, 'F1 a F6')} (seção Ressalvas)")
            blocos_fig.append(f"![{f}]({f})\n\n{legenda_fig}")
        partes.append("## Figuras\n\n" + "\n\n".join(blocos_fig))
    return "\n\n".join(partes)


def coletar_controles(ex: ExecucaoX07) -> list[dict]:
    """Controles de todas as etapas (procedências em ``etapas/``) e desta, um por linha."""
    linhas = []
    for proc in sorted((ex.dir_bloco / "etapas").glob("*/PROCEDENCIA.json")):
        dados = json.loads(proc.read_text(encoding="utf-8"))
        for c in dados.get("controles", []):
            linhas.append({**c, "etapa": dados.get("etapa")})
    for c in ex.controles:
        linhas.append({**c, "etapa": "avaliar"})
    out = []
    for r in linhas_de_controle(linhas):
        out.append(r)
    for r, c in zip(out, linhas):
        r["etapa"] = c.get("etapa")
    return out


def etapa_avaliar(ex: ExecucaoX07) -> dict:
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
    for (metodo, base), t in tmpl.items():
        mani = layout.load_manifest(ex.cfg, base)["image_id"].astype(str).to_numpy()
        ex.booleano("I13", f"{metodo}/{base}: templates.npz com uma linha por imagem do manifesto, na ordem",
                    np.array_equal(t.image_ids.astype(str), mani), "seção 5, I13")
    reg = Registrados(ex)
    av = Avaliacao(ex, tmpl, ce)
    av.thousand(reg)
    av.fora_do_thousand(reg)
    fb = av.linhas_falhas_por_base()
    cruz = av.cruzamento()
    regra = av.regra_do_artigo()
    lap = av.linhas_a_priori()
    # I14: as árvores registradas não mudaram desde a primeira etapa oficial.
    antes_path = ex.dir_bloco / "etapas" / "controles" / "arvores_antes.csv"
    antes = {r["caminho"]: r for r in comum.linhas_csv(antes_path)} if antes_path.is_file() else {}
    depois = {r["caminho"]: r for r in fotografar_arvores(ex.cfg, params)}
    arvores = []
    for cam in sorted(set(antes) | set(depois)):
        a, d = antes.get(cam, {}), depois.get(cam, {})
        arvores.append({"caminho": cam, "bytes_antes": a.get("bytes"), "sha256_antes": a.get("sha256"),
                        "bytes_depois": d.get("bytes"), "sha256_depois": d.get("sha256"),
                        "igual": str(a.get("sha256")) == str(d.get("sha256")) and str(a.get("bytes")) == str(d.get("bytes"))})
    ex.booleano("I14", "árvores registradas iguais às da primeira etapa", bool(antes) and all(r["igual"] for r in arvores),
                "seção 5, I14")
    ex.conferir("I14", "nenhuma pasta x07_comparadores nem x08_osiris nas árvores complementares (depois)",
                pastas_proibidas_em_complementar(ex.cfg, params), [], 0.0, "seção 5, I14")
    fr = montar_leitura(av)
    conf = comum.linhas_csv(ex.dir_bloco / "conferencia_externa.csv")
    proibidas = conferir_palavras(montar_relatorio(ex, av, fr, [], conf))
    ex.conferir("leitura", "palavras reservadas ou proibidas no relatório", proibidas, [], 0.0, "seção 7")
    # ---- só daqui em diante se grava (seção 5)
    av.gravar_replicas()
    figuras = _figuras(ex, av)
    corpo = montar_relatorio(ex, av, fr, figuras, conf)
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
    ex.csv("contagem_regra_do_artigo.csv", regra, ["base", "n_imagens", "n_rejeitadas_regra_rh",
                                                    "n_rejeitadas_regra_v_a4", "n_alfa_entre_075_e_080"])
    ex.csv("limiares_validacao.csv", av.lim_val, ["sistema", "fold", "fold_relatorio", "politica", "chave", "limiar",
                                                  "fmr_validacao", "fnmr_validacao", "falsos_aceites_validacao",
                                                  "genuinos_com_escore", "genuinos_sem_escore", "impostores_com_escore",
                                                  "impostores_sem_escore", "rotulo"])
    ex.csv("limiar_a_priori.csv", lap, ["sistema", "politica", "chave", "escopo", "limiar", "fmr_validacao",
                                        "fnmr_validacao", "fmr_teste", "fmr_ic_inferior", "fmr_ic_superior", "fnmr_teste",
                                        "fnmr_ic_inferior", "fnmr_ic_superior", "falsos_aceites"])
    ex.csv("arvores_registradas.csv", arvores, ["caminho", "bytes_antes", "sha256_antes", "bytes_depois", "sha256_depois",
                                                "igual"])
    ex.json("regras_de_falha.json", regras_por_extenso(params))
    k8 = {f"{m}/{b}": json.loads((pasta_da_extracao(ex, m, b) / "k8.json").read_text(encoding="utf-8"))
          for (m, b) in tmpl if (pasta_da_extracao(ex, m, b) / "k8.json").is_file()}
    piloto = ex.dir_bloco / "etapas" / "piloto" / "piloto.json"
    corte = json.loads(piloto.read_text(encoding="utf-8")).get("corte") if piloto.is_file() else None
    ex.json("desvios.json", {"declarados_no_codigo": DESVIOS_DECLARADOS, "regras_do_adendo_2": REGRAS_DO_ADENDO_2,
                             "k8": k8, "corte": corte,
                             "i10_i11": ce.get("i10_i11"), "contingencias_usadas": [f"K8 {k}" for k, v in k8.items()
                                                                                    if v.get("eventos")]})
    inst = ex.dir_bloco / "etapas" / "instalacao" / "instalacao.json"
    inst_d = json.loads(inst.read_text(encoding="utf-8")) if inst.is_file() else {}
    ex.json("ambiente.json", {"commit": params["cvrl"]["commit"], "arquivos_sha256": params["cvrl"]["arquivos_sha256"],
                              "pesos_sha256": params["cvrl"]["pesos_sha256"],
                              "versoes": {m: r.get("versoes") for m, r in inst_d.get("respostas", {}).items()},
                              "threads": params["ambiente"]["threads"], "perfil_sandbox": inst_d.get("perfil_sandbox"),
                              "contingencias": [f"K8 {k}" for k, v in k8.items() if v.get("eventos")]})
    resumo = {"rotulos": fr["rotulos"], "sistemas_por_base": {b: av.sistemas(b) for b in BASES},
              "veredito": {k: v.get("veredito") for k, v in ce.get("veredito", {}).items() if "veredito" in v}}
    ex.json("resumo.json", resumo)
    ex.relatorio("X07: comparadores HDBIF e ArcIris nos mesmos pares do E1", corpo)
    ex.csv("controles.csv", coletar_controles(ex))
    ex.finalizar(resumo)
    return {"resumo": resumo, "frases": fr}


# ============================================================================
# Linha de comando
# ============================================================================

def executar(cfg, etapa: str, *, sistema: str | None = None, base: str | None = None, rascunho: Path | None = None,
             parametros: Mapping[str, Any] | None = None,
             lancador: Callable[..., tuple[int, dict | None]] | None = None,
             verificador_pip: Callable[..., dict] | None = None) -> Any:
    sufixo = f"{sistema}_{base}" if etapa == "extrair" else None
    ex = ExecucaoX07(cfg, etapa, parametros=parametros, rascunho=rascunho, sufixo=sufixo)
    if lancador is not None:
        ex.lancador = lancador
    if verificador_pip is not None:
        ex.verificador_pip = verificador_pip
    funcoes = {"controles": etapa_controles, "instalacao": etapa_instalacao, "piloto": etapa_piloto,
               "determinismo": etapa_determinismo, "conferencia_externa": etapa_conferencia_externa,
               "pontuar": etapa_pontuar, "avaliar": etapa_avaliar}
    try:
        if etapa == "extrair":
            if not sistema or not base:
                raise ErroX07("a etapa extrair exige --sistema e --base")
            return etapa_extrair(ex, sistema, base)
        return funcoes[etapa](ex)
    except ControleFalhou:
        raise
    except Exception as exc:
        if not ex._finalizada:
            with _suprimir():
                ex.falhar(f"{type(exc).__name__}: {exc}")
        raise


class _suprimir:
    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return True


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do CLI (erros esperados viram mensagem curta e código 1)."""
    from irisauth.config import cli_errors

    return cli_errors(_main)(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    from irisauth.config import setup_logging

    parser = argparse.ArgumentParser(prog=f"python -m irisauth.experiments.a1.{BLOCO}",
                                     description=f"X07: HDBIF e ArcIris nos mesmos pares do E1 [{ROTULO}]")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--etapa", required=True, choices=ETAPAS)
    parser.add_argument("--sistema", choices=METODOS)
    parser.add_argument("--base", choices=BASES)
    parser.add_argument("--rascunho", type=Path, default=None,
                        help="pasta de rascunho (fora de results/ e de artifacts/); no perfil completo, só na etapa controles")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    executar(cfg, args.etapa, sistema=args.sistema, base=args.base, rascunho=args.rascunho)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
