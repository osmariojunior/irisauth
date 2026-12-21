"""C15 — open-iris: passada diagnóstica das falhas, determinismo da extração e duas variantes de sensibilidade.

**COMPLEMENTAR, post hoc; sensibilidade post hoc: o baseline confirmatório continua o open-iris 1.11.2 padrão.** A
especificação, que este módulo implementa sem mudar nenhuma definição, é
``docs/registros/plano_analises_complementares_20261119/C15_openiris_variantes.md``; o plano fechado é
``docs/registros/plano_analises_complementares_20261119.md`` (seções 1, 3, 5 e 7) e os parâmetros ficam na seção
``openiris_variantes`` de ``configs/complementar.yaml``. O bloco foi liberado pelo autor em 20/11/2026 (adendo 6).

Três etapas (``--etapa``):

* ``controles``: só os controles C1 a C11 e C15 a C17. Não lê ``data/raw``.
* ``extrair``: os controles C1 a C6, C15 e C16; depois as execuções ``pad``, ``mc`` e ``noqa`` da definição 5, nessa
  ordem, cada uma numa invocação nova do trabalhador (``openiris_variantes_trabalhador.py``, em ``.venv-openiris``).
  As condições da definição 6(a) e da definição 7 são conferidas entre ``pad`` e ``mc``; se falharem, ``mc`` e
  ``noqa`` não rodam. Só roda com a liberação escrita do autor para o pipeline ler ``data/raw``
  (``pre_condicao.liberacao_do_autor_data_raw``), cujo SHA-256 vai para a procedência.
* ``analisar``: os controles C1 a C11 e C14 a C17; depois a condição 6(b), a fusão (definição 8), os controles C12 e
  C13 e, por fim, as métricas, as tabelas e o relatório.

Cada função que implementa uma definição numerada da especificação traz o número na docstring. O módulo:

* não abre, não exibe e não grava imagem nem máscara: só o trabalhador lê ``data/raw``, pelo ``rel_path`` do
  manifesto, e dele saem só templates, mensagens de falha e números;
* não regrava nenhum arquivo de B (``artifacts/full/openiris``, ``artifacts/full/e1``, ``results/full/baseline``,
  ``results/full/e1``) e só escreve nas duas pastas do bloco (ou na pasta de rascunho);
* não cria teste de hipótese, não escolhe entre as variantes e não muda nenhuma decisão do E1.

Execução oficial (cópia congelada, na tomada, sozinha na máquina; ``extrair`` e ``analisar`` da MESMA cópia)::

    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh execucoes/<cópia> \\
        -m irisauth.experiments.complementar.openiris_variantes --config configs/full.yaml --etapa extrair
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh execucoes/<cópia> \\
        -m irisauth.experiments.complementar.openiris_variantes --config configs/full.yaml --etapa analisar

Rascunho (não é resultado; as opções ``--rascunho-*``, ``--workers`` e ``--folds`` só valem com ``--rascunho``)::

    nice -n 10 .venv/bin/python -m irisauth.experiments.complementar.openiris_variantes --config configs/full.yaml \\
        --rascunho <pasta> --etapa extrair --rascunho-por-grupo 1 --workers 1 --rascunho-sem-espera-de-carga
"""
from __future__ import annotations

import csv
import gc
import io
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from irisauth.baseline import hamming
from irisauth.baseline import score as baseline_score
from irisauth.baseline.codes import (
    baseline_setting,
    extract_script,
    failure_rows,
    load_codes,
    matcher_settings,
)
from irisauth.config import cli_errors, load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.complementar import comum
from irisauth.experiments.e1_analysis import impossible_comparison_share
from irisauth.metrics import bootstrap

log = logging.getLogger("irisauth.experiments.complementar.openiris_variantes")

MODULO = "openiris_variantes"
BLOCO = 15
DESCRICAO = ("C15 — open-iris: passada diagnóstica das falhas, determinismo da extração e duas variantes de "
             "sensibilidade só nas imagens que falharam")
ETAPAS = ("controles", "extrair", "analisar")
EXECUCOES = ("pad", "mc", "noqa")
SISTEMA_DA_EXECUCAO = {"mc": "openiris_mc", "noqa": "openiris_noqa"}
EXECUCAO_DO_SISTEMA = {v: k for k, v in SISTEMA_DA_EXECUCAO.items()}
SISTEMA_B = "openiris"
NOME_BASE = {"thousand": "Thousand", "interval": "Interval", "lamp": "Lamp"}
NOME_SISTEMA = {"openiris": "B", "openiris_noqa": "B′ sem validadores", "openiris_mc": "B′ maior contorno", "cnn": "A"}
NOME_CLASSE = {"globo": "globo ocular", "iris": "íris", "pupila": "pupila"}
CAMPOS_TEXTO = ("error", "error_type", "error_stage", "error_kind")
CAMPOS_TROCADOS = ("ok", "iris_codes", "mask_codes", "error", "error_type", "error_stage", "error_kind",
                   "extract_ms", "read_ms")
TRABALHADOR = "openiris_variantes_trabalhador.py"
TODOS = "todos"
MEDIA = "media"
AGREGADO = "aggregate"
SEM_MASCARA = "sem_mascara"
SO_PILOTO = "so_piloto"
ND = common.MISSING

FRASE_FINAL = ("Esta é uma sensibilidade post hoc; o baseline confirmatório continua o open-iris 1.11.2 padrão, "
               "nenhuma decisão do E1 muda, e a escolha entre as variantes, se alguma, e a entrada delas no texto "
               "(item 13 e D3) são decisões dos autores.")
FRASE_MARGEM = ("(posição descritiva em relação à margem usada no E1; não é teste de não inferioridade, e nenhuma "
                "decisão é tomada a partir dela)")
FRASE_CAUSA = ("A causa física não é medida aqui; a lista das imagens está em `alvos.csv` para a inspeção do autor.")
FRASE_G1 = ("G1 é definido pelo próprio sucesso de B′, os limiares vêm do mesmo conjunto e não há intervalo; a "
            "comparação com G0 é descritiva.")
FRASE_LAMP = ("No Lamp, a leitura registrada com reject é A − B = +2,74 [1,35; 3,98] p.p.; a variante sem validadores "
              "é a prevista na seção 7 do protocolo, e apresentá-la ou não é o item 13 da seção 15.")
LEMBRETES = (
    "os pares em comum de B′ não são os de B (B′ compara mais pares);",
    "na leitura de pares em comum, o lado de B′ é o mesmo de omit;",
    "sem cruzamento das curvas, a tabela marca \"sem cruzamento\" e o valor é a FNMR no menor limiar;",
    "as taxas de B′ com reject continuam pisos da sua falha de extração e valem para captura única (seção 9.3).",
)
#: frases fixas da especificação que contêm, por construção, termos da lista de palavras proibidas
FRASES_ISENTAS = (FRASE_FINAL, FRASE_MARGEM)
TRECHO_DETERMINISMO_DO_PROTOCOLO = "Determinístico dado o código"


def _txt(a: Any) -> np.ndarray:
    return np.asarray(a).astype(str)


def _finito(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


# =============================================================================
# Execução por etapa
# =============================================================================

class ExecucaoEtapa(comum.Execucao):
    """``Execucao`` de uma etapa do bloco.

    ``Execucao`` grava um único ``PROCEDENCIA.json`` na pasta de resultados. A de ``extrair`` é gravada lá e copiada
    para ``extracoes/PROCEDENCIA_extrair.json`` (dependência "Procedência por etapa"); a de ``analisar`` é a que
    fica. A da etapa ``controles``, que só confere, vai para ``<artefatos>/controles/`` para não sobrescrever nenhuma
    das duas.

    DESVIO DA ESPECIFICAÇÃO: a especificação não diz onde a etapa ``controles`` grava a sua procedência; com a
    ``Execucao`` da base comum ela sobrescreveria a de ``extrair`` ou a de ``analisar``. Aqui ela vai para a pasta de
    artefatos do bloco. Nenhum número muda.
    """

    def __init__(self, cfg, parametros: Mapping[str, Any], rascunho: Path | None, etapa: str) -> None:
        super().__init__(cfg, MODULO, parametros=parametros, rascunho=rascunho)
        if etapa not in ETAPAS:
            raise comum.ErroComplementar(f"etapa desconhecida: {etapa!r} (opções: {', '.join(ETAPAS)})")
        self.etapa = etapa

    @property
    def rotulo_completo(self) -> str:
        """``COMPLEMENTAR, post hoc`` mais a frase que toda tabela e toda figura deste bloco levam."""
        return f"{self.rotulo}; {self.parametros['rotulo_adicional']}"

    def legenda(self, texto: str) -> str:
        return f"{texto.rstrip()} [{self.rotulo_completo}]"

    def _gravar_procedencia(self, concluida: bool, resumo: Any = None) -> Path:
        if self.etapa != "controles":
            return super()._gravar_procedencia(concluida, resumo)
        principal = self.dir_saida
        self.dir_saida = self.dir_artefatos / "controles"
        self.dir_saida.mkdir(parents=True, exist_ok=True)
        try:
            return super()._gravar_procedencia(concluida, resumo)
        finally:
            self.dir_saida = principal

    def tabela(self, nome: str, linhas: Sequence[Mapping[str, Any]], colunas: Sequence[str]) -> Path:
        """CSV com as colunas da especificação e, por último, a coluna ``rotulo``."""
        rotulo = self.rotulo_completo
        return self.csv(nome, [{**linha, "rotulo": rotulo} for linha in linhas], [*colunas, "rotulo"])

    def anotar_artefato(self, p: Path) -> None:
        rel = "artefatos:" + str(Path(p).resolve().relative_to(self.dir_artefatos.resolve()))
        if rel not in self._saidas:
            self._saidas.append(rel)


# =============================================================================
# Bases de B e grupos de imagens (definições 4 e 5)
# =============================================================================

@dataclass
class Base:
    """``codes.npz`` de B numa base, com os campos de texto já como ``str``."""

    nome: str
    caminho: Path
    codes: Any
    ids: np.ndarray
    ok: np.ndarray
    erro: np.ndarray
    tipo: np.ndarray
    etapa: np.ndarray
    origem: np.ndarray
    sha256: str
    linha: dict = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return int(self.ok.size)


def caminho_codes_b(cfg, base: str) -> Path:
    return layout.codes_path(cfg, base)


def carregar_bases(ex: comum.Execucao, p: Mapping) -> dict[str, Base]:
    """Lê os ``codes.npz`` de B (``load_codes``), registrados como entradas; nada é regravado."""
    bases = {}
    for nome in p["bases"]:
        caminho = ex.entrada(caminho_codes_b(ex.cfg, nome))
        codes = load_codes(caminho)
        ids = _txt(codes.image_ids)
        bases[nome] = Base(
            nome=nome, caminho=caminho, codes=codes, ids=ids, ok=np.asarray(codes.ok, dtype=bool),
            erro=_txt(codes.error), tipo=_txt(codes.error_type), etapa=_txt(codes.error_stage),
            origem=_txt(codes.error_kind), sha256=comum.sha256_arquivo(caminho),
            linha={str(i): n for n, i in enumerate(ids)},
        )
        if len(bases[nome].linha) != ids.size:
            raise comum.ErroComplementar(f"{caminho}: image_id repetido")
    return bases


def mascara_alvo(base: Base, regra: Mapping[str, Any]) -> np.ndarray:
    """Definição 4: imagens da base que obedecem à regra do alvo (``ok`` e listas de tipo, nó e origem)."""
    m = np.ones(len(base), dtype=bool)
    if "ok" in regra:
        m &= base.ok == bool(regra["ok"])
    for chave, campo in (("error_type", base.tipo), ("error_stage", base.etapa), ("error_kind", base.origem)):
        if chave in regra:
            m &= np.isin(campo, [str(v) for v in regra[chave]])
    return m


def sortear_amostra(bases: Mapping[str, Base], p: Mapping) -> dict[str, np.ndarray]:
    """Definição 5 (amostra S): imagens com template, sorteadas sem reposição sobre os índices de linha candidatos.

    S_T: ``por_quadro`` imagens do Thousand por índice de quadro, das linhas a partir de ``linha_minima`` com
    ``ok = True``, com um único gerador percorrendo os quadros em ordem crescente; S_I e S_L: ``n`` imagens com
    ``ok = True`` do Interval e do Lamp, cada uma com o seu gerador.
    """
    par = p["determinismo"]["amostra_com_template"]
    saida: dict[str, np.ndarray] = {}
    for nome, base in bases.items():
        regra = par[nome]
        rng = comum.gerador(*[int(v) for v in regra["semente"]])
        linhas = np.arange(len(base))
        if "por_quadro" in regra:
            quadro = comum.indice_de_quadro(base.ids)
            candidatos_base = base.ok & (linhas >= int(regra["linha_minima"]))
            partes = []
            for f in [int(v) for v in regra["quadros"]]:
                candidatos = np.flatnonzero(candidatos_base & (quadro == f))
                k = int(regra["por_quadro"])
                if candidatos.size < k:
                    raise comum.ErroComplementar(f"{nome}: só {candidatos.size} candidatas no quadro {f}; preciso de {k}")
                partes.append(rng.choice(candidatos, k, replace=False))
            saida[nome] = np.sort(np.concatenate(partes))
        else:
            candidatos = np.flatnonzero(base.ok)
            k = int(regra["n"])
            if candidatos.size < k:
                raise comum.ErroComplementar(f"{nome}: só {candidatos.size} candidatas com template; preciso de {k}")
            saida[nome] = np.sort(rng.choice(candidatos, k, replace=False))
    return saida


@dataclass
class Grupos:
    """Grupos de imagens das definições 4 e 5, por base: linhas de ``codes.npz`` em ordem crescente."""

    por_base: dict[str, dict[str, np.ndarray]]
    reducao: int | None = None  # só em rascunho: imagens mantidas por grupo

    def linhas(self, base: str, *nomes: str) -> np.ndarray:
        partes = [self.por_base[base][n] for n in nomes]
        return np.unique(np.concatenate(partes)) if partes else np.zeros(0, dtype=np.int64)

    def mascara(self, base: str, n: int, *nomes: str) -> np.ndarray:
        m = np.zeros(int(n), dtype=bool)
        m[self.linhas(base, *nomes)] = True
        return m

    def total(self, *nomes: str) -> int:
        return int(sum(self.linhas(b, *nomes).size for b in self.por_base))

    def contagens(self) -> dict[str, dict[str, int]]:
        return {b: {n: int(v.size) for n, v in g.items()} for b, g in self.por_base.items()}


def definir_grupos(bases: Mapping[str, Base], p: Mapping) -> Grupos:
    """Definições 4 e 5: F, P, S, os dois alvos e as duas F_alg, por base."""
    piloto = p["determinismo"]["bloco_piloto"]
    fora = p["determinismo"]["falhas_fora_do_alvo"]
    amostra = sortear_amostra(bases, p)
    por_base: dict[str, dict[str, np.ndarray]] = {}
    for nome, base in bases.items():
        linhas = np.arange(len(base))
        g: dict[str, np.ndarray] = {"F": np.flatnonzero(~base.ok), "S": amostra[nome]}
        if nome == piloto["base"]:
            g["P"] = linhas[int(piloto["linhas"][0]):int(piloto["linhas"][1])]
        else:
            g["P"] = np.zeros(0, dtype=np.int64)
        for execucao, sistema in SISTEMA_DA_EXECUCAO.items():
            alvo = mascara_alvo(base, p["sistemas"][sistema]["alvo"])
            g[f"alvo_{execucao}"] = np.flatnonzero(alvo)
            if nome in fora["bases"]:
                f_alg = (base.ok == bool(fora["ok"])) & (base.origem == str(fora["error_kind"])) & ~alvo
            else:
                f_alg = np.zeros(len(base), dtype=bool)
            g[f"F_alg_{execucao}"] = np.flatnonzero(f_alg)
        por_base[nome] = g
    return Grupos(por_base)


def reduzir_grupos(grupos: Grupos, k: int, ordem_bases: Sequence[str]) -> Grupos:
    """SÓ EM RASCUNHO: mantém as ``k`` primeiras imagens (por base e linha) de cada alvo, de cada F_alg, de S e de P.

    F passa a ser a união dos alvos e das F_alg mantidos. Serve para provar que o caminho inteiro roda em poucas
    imagens; não é a definição 5 e nunca vale na execução oficial.
    """
    k = int(k)
    if k < 1:
        raise comum.ErroComplementar("--rascunho-por-grupo tem de ser um inteiro positivo")
    novo: dict[str, dict[str, np.ndarray]] = {b: {} for b in ordem_bases}
    for nome in ("alvo_mc", "alvo_noqa", "F_alg_mc", "F_alg_noqa", "S", "P"):
        resta = k
        for b in ordem_bases:
            linhas = grupos.por_base[b][nome][:resta]
            novo[b][nome] = linhas
            resta -= int(linhas.size)
    for b in ordem_bases:
        novo[b]["F"] = np.unique(np.concatenate([novo[b][n] for n in ("alvo_mc", "alvo_noqa", "F_alg_mc", "F_alg_noqa")]))
    return Grupos(novo, reducao=k)


def imagens_da_execucao(grupos: Grupos, p: Mapping, execucao: str) -> list[tuple[str, int]]:
    """Definição 5 (Ordem): união sem repetição dos grupos da execução, por base e linha, e depois permutada.

    A permutação é ``Generator.permutation(n)`` com ``comum.gerador(*semente_ordem)`` da execução.
    """
    par = p["extracao"]["execucoes"][execucao]
    ordenadas = [(b, int(linha)) for b in p["extracao"]["ordem_antes_da_permutacao"]
                 for linha in grupos.linhas(b, *par["grupos"])]
    ordem = comum.gerador(*[int(v) for v in par["semente_ordem"]]).permutation(len(ordenadas))
    return [ordenadas[int(i)] for i in ordem]


def texto_do_manifesto(colunas: Sequence[str], linhas: Sequence[Mapping[str, str]]) -> str:
    buf = io.StringIO(newline="")
    escritor = csv.DictWriter(buf, fieldnames=list(colunas), lineterminator="\n")
    escritor.writeheader()
    for linha in linhas:
        escritor.writerow({c: linha[c] for c in colunas})
    return buf.getvalue()


def manifestos_reduzidos(ex: comum.Execucao, p: Mapping, bases: Mapping[str, Base], grupos: Grupos) -> dict[str, str]:
    """Texto de cada manifesto reduzido (``pad``, ``mc`` e ``noqa``), com as colunas do manifesto original."""
    originais: dict[str, list[dict[str, str]]] = {}
    colunas: list[str] | None = None
    for b in p["bases"]:
        caminho = ex.entrada(layout.manifest_path(ex.cfg, b))
        with open(caminho, newline="", encoding="utf-8") as fh:
            leitor = csv.DictReader(fh)
            cab = list(leitor.fieldnames or [])
            originais[b] = list(leitor)
        if colunas is None:
            colunas = cab
        elif cab != colunas:
            raise comum.ErroComplementar(f"o manifesto de {b} tem colunas diferentes das do primeiro manifesto")
        if len(originais[b]) != len(bases[b]) or any(r["image_id"] != i for r, i in zip(originais[b], bases[b].ids)):
            raise comum.ErroComplementar(f"o manifesto de {b} não está na ordem de codes.npz")
    for coluna in ("image_id", "rel_path", "eye", "content_sha256"):
        if coluna not in (colunas or []):
            raise comum.ErroComplementar(f"os manifestos não têm a coluna {coluna}")
    return {e: texto_do_manifesto(colunas, [originais[b][linha] for b, linha in imagens_da_execucao(grupos, p, e)])
            for e in EXECUCOES}


# =============================================================================
# Máquina e trabalhador (definição 5)
# =============================================================================

def condicoes_da_maquina() -> dict[str, Any]:
    """Carga média de 1 minuto, troca usada em MB (``sysctl vm.swapusage``) e alimentação (``pmset -g batt``)."""
    saida: dict[str, Any] = {"carga_1min": None, "troca_usada_mb": None, "na_tomada": None}
    try:
        saida["carga_1min"] = float(os.getloadavg()[0])
    except (OSError, AttributeError):
        pass
    try:
        texto = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=10,
                               check=False).stdout
        m = re.search(r"used\s*=\s*([\d.]+)([KMG])", texto)
        if m:
            saida["troca_usada_mb"] = float(m.group(1)) * {"K": 1 / 1024, "M": 1.0, "G": 1024.0}[m.group(2)]
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        texto = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10, check=False).stdout
        if texto:
            saida["na_tomada"] = "AC Power" in texto
    except (OSError, subprocess.SubprocessError):
        pass
    return saida


def problemas_da_maquina(cond: Mapping[str, Any], par: Mapping[str, Any]) -> list[str]:
    """Condições da definição 5 (Carga da máquina) que NÃO estão satisfeitas; o que não pôde ser lido conta."""
    fora = []
    carga, troca, tomada = cond.get("carga_1min"), cond.get("troca_usada_mb"), cond.get("na_tomada")
    if carga is None or not carga < float(par["carga_maxima_1min"]):
        fora.append(f"carga média de 1 minuto {carga} (exigido: abaixo de {par['carga_maxima_1min']})")
    if troca is None or not troca < float(par["troca_maxima_mb"]):
        fora.append(f"troca usada {troca} MB (exigido: abaixo de {par['troca_maxima_mb']} MB)")
    if bool(par.get("exige_tomada", True)) and tomada is not True:
        fora.append("a máquina não está na tomada")
    return fora


def esperar_maquina(par: Mapping[str, Any], sem_espera: bool = False, intervalo_s: float = 60.0,
                    dormir: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Definição 5: antes de cada execução, espera (e não lança) enquanto alguma condição da máquina falhar.

    ``sem_espera`` só existe para o rascunho: registra as condições fora do exigido e segue.
    """
    while True:
        cond = condicoes_da_maquina()
        fora = problemas_da_maquina(cond, par)
        if not fora:
            return {**cond, "problemas": [], "espera_dispensada": False}
        if sem_espera:
            log.warning("RASCUNHO: condições da máquina fora do exigido, espera dispensada: %s", "; ".join(fora))
            return {**cond, "problemas": fora, "espera_dispensada": True}
        log.warning("condições da máquina fora do exigido (%s); nova conferência em %.0f s", "; ".join(fora),
                    intervalo_s)
        dormir(intervalo_s)


def caminho_trabalhador() -> Path:
    """O trabalhador da mesma cópia do código que este módulo."""
    return Path(__file__).resolve().with_name(TRABALHADOR)


def interpretador_openiris(ex: comum.Execucao, p: Mapping) -> Path:
    """Interpretador de ``.venv-openiris`` (o caminho não é resolvido: um venv aponta para o Python base por link)."""
    caminho = Path(str(p["ambiente_openiris"]["interpretador"])).expanduser()
    if not caminho.is_absolute():
        caminho = Path(ex.cfg.project_root) / caminho
    if not caminho.is_file():
        raise FileNotFoundError(f"interpretador do open-iris não encontrado: {caminho}")
    return caminho


def ambiente_do_filho() -> dict[str, str]:
    """Ambiente do trabalhador: sem os caminhos do ambiente principal, sem rede para o modelo e com uma thread."""
    env = dict(os.environ)
    for nome in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(nome, None)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    for nome in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        env[nome] = "1"
    return env


def rodar_filho(comando: Sequence[str], env: Mapping[str, str] | None = None, cwd: str | None = None,
                graca_s: float = 60.0) -> int:
    """Roda o trabalhador num processo novo e num GRUPO de processos novo; devolve o código de saída.

    SIGTERM e Ctrl-C recebidos por este processo são repassados ao grupo do trabalhador (que encerra os processos
    dele); se ele não sair em ``graca_s`` segundos, o grupo é morto. Nenhum processo fica órfão.
    """
    processo = subprocess.Popen([str(c) for c in comando], env=dict(env) if env is not None else None, cwd=cwd,
                                start_new_session=True)
    anterior = None
    principal = threading.current_thread() is threading.main_thread()
    if principal:
        def tratar(numero, _quadro):
            raise KeyboardInterrupt(f"sinal {signal.Signals(numero).name}")

        anterior = signal.signal(signal.SIGTERM, tratar)
    try:
        return processo.wait()
    except KeyboardInterrupt:
        log.warning("interrupção recebida: encerrando o trabalhador (PID %d) e os processos dele", processo.pid)
        if processo.poll() is None:
            try:
                os.killpg(processo.pid, signal.SIGTERM)
                processo.wait(timeout=graca_s)
            except subprocess.TimeoutExpired:
                os.killpg(processo.pid, signal.SIGKILL)
                processo.wait()
            except ProcessLookupError:
                pass
        raise
    finally:
        if principal and anterior is not None:
            signal.signal(signal.SIGTERM, anterior)


def esperado_do_ambiente(p: Mapping) -> dict[str, str]:
    amb = p["ambiente_openiris"]
    return {
        "open_iris": str(amb["versao_open_iris"]),
        "onnxruntime": str(amb["versao_onnxruntime"]),
        "pipeline_config_sha256": str(amb["pipeline_config_sha256"]),
        "segmentation_model": str(amb["modelo_segmentacao"]),
        "segmentation_model_sha256": str(amb["modelo_segmentacao_sha256"]),
        "sha256_contouring": str(amb["contouring_sha256_registrado"]),
    }


def informacao_do_trabalhador(ex: comum.Execucao, p: Mapping) -> dict:
    """Chamada só de informação ao trabalhador em ``.venv-openiris`` (controles C6 e C15); não lê imagem."""
    destino = ex.caminho_artefato(f"extracoes/ambiente_{getattr(ex, 'etapa', 'etapa')}.json")
    if destino.exists():
        destino.unlink()
    comando = [interpretador_openiris(ex, p), caminho_trabalhador(), "info", "--saida", destino,
               "--esperado", json.dumps(esperado_do_ambiente(p), sort_keys=True)]
    codigo = rodar_filho(comando, env=ambiente_do_filho(), cwd=str(ex.cfg.project_root))
    if codigo != 0 or not destino.is_file():
        raise comum.ErroComplementar(f"a chamada de informação ao trabalhador terminou com código {codigo}: o ambiente "
                                     ".venv-openiris não é o esperado (ver mensagens acima)")
    return json.loads(destino.read_text(encoding="utf-8"))


def lancar_extracao(ex: comum.Execucao, p: Mapping, execucao: str, manifesto: Path, pasta: Path, workers: int) -> int:
    """Uma invocação nova do trabalhador para a execução ``execucao`` (definição 5); devolve o código de saída.

    O trabalhador reutiliza de ``openiris_extract.py``, sem alteração, as dez funções listadas nos parâmetros e também
    ``failure_report``, ``write_failures_csv`` e ``ids_digest``, para gravar ``failure_report.json`` e ``failures.csv``
    (pedidos na seção "Saídas") no mesmo formato da extração original; ``format_report`` não é chamada.
    """
    par = p["extracao"]
    comando = [
        interpretador_openiris(ex, p), caminho_trabalhador(), "extrair",
        "--variante", execucao, "--manifesto", manifesto, "--raw-root", Path(ex.cfg.paths.raw), "--saida", pasta,
        "--workers", int(workers), "--shard-size", int(par["shard_size"]), "--timeout", float(par["timeout_s"]),
        "--codigo-id", ex.codigo_id or "", "--esperado", json.dumps(esperado_do_ambiente(p), sort_keys=True),
    ]
    log.info("execução %s: lançando o trabalhador (%d processo(s))", execucao, int(workers))
    return rodar_filho(comando, env=ambiente_do_filho(), cwd=str(ex.cfg.project_root))


def ler_extracao(caminho: Path) -> dict[str, Any]:
    """Arrays do ``codes.npz`` de uma execução, com os textos como ``str`` e o ``meta`` já decodificado."""
    with np.load(caminho, allow_pickle=False) as dados:
        arrays = {k: dados[k] for k in dados.files}
    saida: dict[str, Any] = dict(arrays)
    saida["image_ids"] = _txt(arrays["image_ids"])
    for campo in CAMPOS_TEXTO:
        saida[campo] = _txt(arrays[campo])
    saida["ok"] = np.asarray(arrays["ok"], dtype=bool)
    saida["meta"] = json.loads(str(arrays["meta"])) if "meta" in arrays else {}
    saida["code_shape"] = tuple(int(v) for v in arrays["code_shape"])
    saida["iris_code_version"] = str(arrays["iris_code_version"])
    return saida


def ler_diagnostico(caminho: Path) -> list[dict[str, str]]:
    return comum.linhas_csv(caminho)


# =============================================================================
# Definição 6: determinismo
# =============================================================================

_CAMPO_DA_BASE = {"error": "erro", "error_type": "tipo", "error_stage": "etapa", "error_kind": "origem"}


def diferenca_de_qualidade(valor_reextraido: float, valor_b: float) -> Any:
    """``dif_<campo>``: |reextração − B|; 0 quando os dois são NaN e ``nan_divergente`` quando só um é."""
    a, b = float(valor_reextraido), float(valor_b)
    if math.isnan(a) and math.isnan(b):
        return 0.0
    if math.isnan(a) or math.isnan(b):
        return "nan_divergente"
    return abs(a - b)


def linhas_determinismo(execucao: str, ext: Mapping[str, Any], bases: Mapping[str, Base], grupos: Grupos,
                        campos_q: Sequence[str]) -> list[dict]:
    """Definição 6: uma linha por imagem da execução, comparada com a linha de mesmo ``image_id`` em B.

    Idêntica = ``ok`` igual, os quatro campos de texto iguais como ``str`` e os códigos iguais: com ``ok = True``
    nos dois lados, as linhas de ``iris_codes`` e ``mask_codes`` iguais byte a byte; com ``ok = False`` nos dois, as
    duas linhas inteiramente nulas. Os campos de qualidade não entram no critério.
    """
    mascaras = {}
    for nome, base in bases.items():
        n = len(base)
        mascaras[nome] = {
            "F": grupos.mascara(nome, n, "F"), "P": grupos.mascara(nome, n, "P"), "S": grupos.mascara(nome, n, "S"),
            "F_alg": grupos.mascara(nome, n, f"F_alg_{execucao}") if execucao in SISTEMA_DA_EXECUCAO else np.zeros(n, bool),
            "alvo": grupos.mascara(nome, n, f"alvo_{execucao}") if execucao in SISTEMA_DA_EXECUCAO else np.zeros(n, bool),
        }
    linhas = []
    for i, image_id in enumerate(ext["image_ids"]):
        image_id = str(image_id)
        nome = image_id.split("/")[0]
        if nome not in bases or image_id not in bases[nome].linha:
            raise comum.ErroComplementar(f"execução {execucao}: imagem {image_id} não está em nenhum codes.npz de B")
        base = bases[nome]
        r = base.linha[image_id]
        ok_e, ok_b = bool(ext["ok"][i]), bool(base.ok[r])
        erro_igual = all(str(ext[campo][i]) == str(getattr(base, _CAMPO_DA_BASE[campo])[r]) for campo in CAMPOS_TEXTO)
        iris_e, mask_e = np.asarray(ext["iris_codes"][i]), np.asarray(ext["mask_codes"][i])
        iris_b, mask_b = np.asarray(base.codes.iris_codes[r]), np.asarray(base.codes.mask_codes[r])
        if ok_e and ok_b:
            codigos = (iris_e.shape == iris_b.shape and mask_e.shape == mask_b.shape
                       and iris_e.tobytes() == iris_b.tobytes() and mask_e.tobytes() == mask_b.tobytes())
        elif not ok_e and not ok_b:
            codigos = not (iris_e.any() or mask_e.any() or iris_b.any() or mask_b.any())
        else:
            codigos = False
        m = mascaras[nome]
        linha = {
            "execucao": execucao, "base": nome, "image_id": image_id,
            "em_F": int(m["F"][r]), "em_P": int(m["P"][r]),
            "em_S_T": int(m["S"][r] and nome == "thousand"), "em_S_I": int(m["S"][r] and nome == "interval"),
            "em_S_L": int(m["S"][r] and nome == "lamp"), "em_F_alg": int(m["F_alg"][r]), "em_alvo": int(m["alvo"][r]),
            "ok_igual": int(ok_e == ok_b), "erro_igual": int(erro_igual), "codigos_iguais": int(codigos),
            "identica": int(ok_e == ok_b and erro_igual and codigos),
        }
        for campo in campos_q:
            linha[f"dif_{campo}"] = diferenca_de_qualidade(ext[campo][i], base.codes.extra[campo][r])
        linhas.append(linha)
    return linhas


def _grupos_do_resumo(execucao: str) -> list[tuple[str, Callable[[Mapping], bool]]]:
    if execucao == "pad":
        return [("F", lambda l: l["em_F"]), ("P", lambda l: l["em_P"]), ("S_T", lambda l: l["em_S_T"]),
                ("S_I", lambda l: l["em_S_I"]), ("S_L", lambda l: l["em_S_L"]),
                ("fora_de_P (condição a)", lambda l: not l["em_P"]), ("todas", lambda l: True)]
    return [("S_T", lambda l: l["em_S_T"]), ("S_I", lambda l: l["em_S_I"]), ("S_L", lambda l: l["em_S_L"]),
            ("F_alg", lambda l: l["em_F_alg"]),
            ("S e F_alg (condição b)", lambda l: l["em_S_T"] or l["em_S_I"] or l["em_S_L"] or l["em_F_alg"])]


def resumo_determinismo(linhas: Sequence[Mapping], campos_q: Sequence[str], ordem_bases: Sequence[str]) -> list[dict]:
    """``determinismo_resumo.csv``: contagem por execução, grupo e base; uma imagem de P ∩ F conta nos dois."""
    saida = []
    for execucao in EXECUCOES:
        da_execucao = [l for l in linhas if l["execucao"] == execucao]
        if not da_execucao:
            continue
        for grupo, pertence in _grupos_do_resumo(execucao):
            for base in [*ordem_bases, TODOS]:
                sel = [l for l in da_execucao if pertence(l) and (base == TODOS or l["base"] == base)]
                linha = {"execucao": execucao, "grupo": grupo, "base": base, "n_imagens": len(sel),
                         "n_identicas": sum(l["identica"] for l in sel),
                         "n_diferentes": sum(1 - l["identica"] for l in sel)}
                for campo in campos_q:
                    valores = [l[f"dif_{campo}"] for l in sel]
                    if any(v == "nan_divergente" for v in valores):
                        linha[f"dif_max_{campo}"] = "nan_divergente"
                    else:
                        linha[f"dif_max_{campo}"] = max(valores) if valores else None
                saida.append(linha)
    return saida


def divergentes(linhas: Sequence[Mapping], condicao: str) -> list[str]:
    """Imagens que reprovam a condição ``a`` (pad fora de P), ``b`` (S e F_alg em mc e noqa) ou ``piloto`` (P)."""
    def reprova(l: Mapping) -> bool:
        if l["identica"]:
            return False
        if condicao == "a":
            return l["execucao"] == "pad" and not l["em_P"]
        if condicao == "piloto":
            return l["execucao"] == "pad" and bool(l["em_P"])
        if condicao == "b":
            return l["execucao"] in SISTEMA_DA_EXECUCAO and bool(l["em_S_T"] or l["em_S_I"] or l["em_S_L"] or l["em_F_alg"])
        raise ValueError(condicao)

    return [f"{l['execucao']}:{l['image_id']}" for l in linhas if reprova(l)]


# =============================================================================
# Definição 7: conferência e tabelas do diagnóstico de contornos
# =============================================================================

def _inteiro(v: Any) -> int | None:
    return None if v is None or str(v) == "" else int(v)


def _real(v: Any) -> float | None:
    return None if v is None or str(v) == "" else float(v)


def classes_do_diagnostico(p: Mapping) -> list[str]:
    return [str(c["nome"]) for c in p["diagnostico"]["classes"]]


def conferir_diagnostico(diagnostico: Sequence[Mapping[str, str]], pad: Mapping[str, Any], p: Mapping) -> list[str]:
    """Definição 7 (Conferência do diagnóstico): condições violadas, contra o registro de ``pad`` da mesma imagem.

    Lista vazia = o diagnóstico reproduz o nó. Qualquer violação é condição para parar, como a da definição 6.

    DESVIO DA ESPECIFICAÇÃO: a definição 7 diz que, com ``sem_hierarquia_c = 1``, "os campos seguintes ficam vazios".
    A conferência abaixo exige ``veredito_c = sem_hierarquia`` exatamente nesse caso, e ``pixels_c`` não depende dos
    contornos; por isso o trabalhador deixa vazios só ``n_filtrado_c``, ``area1_c``, ``area2_c`` e ``razao21_c`` e
    preenche ``pixels_c`` e ``veredito_c`` sempre. É a única leitura em que a conferência pode ser feita.
    """
    par = p["diagnostico"]
    classes = classes_do_diagnostico(p)
    msg = par["mensagens"]
    sem_mascara = {str(v) for v in par["estagios_sem_mascara"]}
    no_vetorizacao = "vectorization"
    posicao = {str(i): n for n, i in enumerate(pad["image_ids"])}
    violacoes: list[str] = []
    if sorted(posicao) != sorted(str(d["image_id"]) for d in diagnostico):
        return ["o diagnóstico não cobre exatamente as imagens de pad"]
    for d in diagnostico:
        image_id = str(d["image_id"])
        i = posicao[image_id]
        ok, erro, etapa = bool(pad["ok"][i]), str(pad["error"][i]), str(pad["error_stage"][i])
        if _inteiro(d["mascara_disponivel"]) != 1:
            if ok or etapa not in sem_mascara:
                violacoes.append(f"{image_id}: sem máscara, mas o registro não falhou em {sorted(sem_mascara)}")
            continue
        parada = str(d["classe_parada"])
        for c in classes:
            sh, nf, veredito = _inteiro(d[f"sem_hierarquia_{c}"]), _inteiro(d[f"n_filtrado_{c}"]), str(d[f"veredito_{c}"])
            esperado = "sem_hierarquia" if sh == 1 else ("um" if nf == 1 else "contagem")
            if veredito != esperado:
                violacoes.append(f"{image_id}: classe {c}: veredito do nó {veredito!r}, diagnóstico {esperado!r}")
        if (parada == "raster") != (erro == msg["iris_vazia"]):
            violacoes.append(f"{image_id}: classe_parada = raster não corresponde à mensagem de verificação do raster")
        e_classe = parada in classes
        parada_sem_hierarquia = e_classe and _inteiro(d[f"sem_hierarquia_{parada}"]) == 1
        parada_contagem = e_classe and not parada_sem_hierarquia
        if parada_sem_hierarquia != (erro == msg["sem_hierarquia"]):
            violacoes.append(f"{image_id}: classe parada sem hierarquia não corresponde à mensagem do registro")
        if parada_contagem != (erro == msg["contagem"]):
            violacoes.append(f"{image_id}: classe parada pela contagem não corresponde à mensagem do registro")
        if (parada == "") != (ok or etapa != no_vetorizacao):
            violacoes.append(f"{image_id}: classe_parada vazia não corresponde a registro com template ou com falha "
                             "depois da vetorização")
    return violacoes


def categoria_n_filtrado(d: Mapping[str, str], classe: str) -> str:
    if _inteiro(d["mascara_disponivel"]) != 1:
        return SEM_MASCARA
    if _inteiro(d[f"sem_hierarquia_{classe}"]) == 1:
        return "sem_hierarquia"
    n = _inteiro(d[f"n_filtrado_{classe}"])
    return str(n) if n < 4 else "4+"


def categoria_parada(d: Mapping[str, str]) -> str:
    if _inteiro(d["mascara_disponivel"]) != 1:
        return SEM_MASCARA
    return str(d["classe_parada"]) or "vazia"


def classes_anomalas(d: Mapping[str, str], classes: Sequence[str]) -> list[str]:
    """Classes com ``sem_hierarquia_c = 1`` ou ``n_filtrado_c ≠ 1`` (na ordem do nó)."""
    return [c for c in classes if _inteiro(d[f"sem_hierarquia_{c}"]) == 1 or _inteiro(d[f"n_filtrado_{c}"]) != 1]


def categoria_combinacao(d: Mapping[str, str], classes: Sequence[str]) -> str:
    if _inteiro(d["mascara_disponivel"]) != 1:
        return SEM_MASCARA
    return "+".join(classes_anomalas(d, classes)) or "nenhuma"


def grupo_do_diagnostico(base: Base, linha: int, em_s: bool) -> str:
    """Grupo das tabelas, pelo registro de B: ``VE``, ``outras_falhas``, ``com_template`` (só S) ou só piloto."""
    if not base.ok[linha]:
        return "VE" if base.tipo[linha] == "VectorizationError" else "outras_falhas"
    return "com_template" if em_s else SO_PILOTO


def tabelas_diagnostico(diagnostico: Sequence[Mapping[str, str]], bases: Mapping[str, Base], grupos: Grupos,
                        p: Mapping) -> dict[str, list[dict]]:
    """Definição 7 (Tabelas): as linhas de ``diagnostico_contornos``, ``_contagens``, ``_razoes`` e ``_por_quadro``."""
    par = p["diagnostico"]
    classes = classes_do_diagnostico(p)
    ordem_bases = list(p["bases"])
    campos_classe = ("n_topo", "n_filtrado", "area1", "area2", "razao21", "pixels", "sem_hierarquia", "veredito")
    contornos: list[dict] = []
    for d in diagnostico:
        image_id = str(d["image_id"])
        nome = image_id.split("/")[0]
        base = bases[nome]
        r = base.linha[image_id]
        em_s = bool(grupos.mascara(nome, len(base), "S")[r])
        linha = {
            "base": nome, "image_id": image_id, "grupo": grupo_do_diagnostico(base, r, em_s),
            "em_P": int(grupos.mascara(nome, len(base), "P")[r]),
            "indice_quadro": int(comum.indice_de_quadro([image_id])[0]), "ok_b": int(base.ok[r]),
            "error_b": str(base.erro[r]),
            **{k: d[k] for k in ("mascara_disponivel", "mascara_altura", "mascara_largura", "classe_parada",
                                  "iris_vazia", "r_estrela")},
        }
        for c in classes:
            for campo in campos_classe:
                linha[f"{campo}_{c}"] = d[f"{campo}_{c}"]
        contornos.append(linha)
    ordem = {(b, i): n for b in ordem_bases for n, i in enumerate(bases[b].ids)}
    contornos.sort(key=lambda l: (ordem_bases.index(l["base"]), ordem[(l["base"], l["image_id"])]))

    grupos_tabela = list(par["grupos_tabelas"])
    cat_n = [*[str(c) for c in par["categorias_n_filtrado"]], SEM_MASCARA]
    cat_parada = [*[str(c) for c in par["precedencia_classe_parada"]], "vazia", SEM_MASCARA]
    cat_comb = [*[str(c) for c in par["combinacoes"]], SEM_MASCARA]
    contagens: list[dict] = []
    razoes: list[dict] = []
    for b in ordem_bases:
        for g in grupos_tabela:
            sel = [l for l in contornos if l["base"] == b and l["grupo"] == g]
            for c in classes:
                cats = [categoria_n_filtrado(l, c) for l in sel]
                for cat in cat_n:
                    contagens.append({"base": b, "grupo": g, "tabela": "n_filtrado", "classe": c, "categoria": cat,
                                      "n_imagens": cats.count(cat)})
            cats = [categoria_parada(l) for l in sel]
            for cat in cat_parada:
                contagens.append({"base": b, "grupo": g, "tabela": "classe_parada", "classe": "", "categoria": cat,
                                  "n_imagens": cats.count(cat)})
            cats = [categoria_combinacao(l, classes) for l in sel]
            for cat in cat_comb:
                contagens.append({"base": b, "grupo": g, "tabela": "combinacao", "classe": "", "categoria": cat,
                                  "n_imagens": cats.count(cat)})
            for c in classes:
                valores = [_real(l[f"razao21_{c}"]) for l in sel
                           if _inteiro(l["mascara_disponivel"]) == 1 and (_inteiro(l[f"n_filtrado_{c}"]) or 0) >= 2]
                linha = {"base": b, "grupo": g, "classe": c, "n_imagens": len(valores), "q1": None, "mediana": None,
                         "q3": None}
                if valores:
                    q1, med, q3 = np.percentile(np.asarray(valores, dtype=np.float64),
                                                [float(q) for q in par["quantis_razao"]],
                                                method=str(par["metodo_quantil"]))
                    linha.update(q1=float(q1), mediana=float(med), q3=float(q3))
                razoes.append(linha)
    por_quadro: list[dict] = []
    ve_thousand = [l for l in contornos if l["base"] == "thousand" and l["grupo"] == "VE"]
    quadros = sorted({int(q) for q in p["determinismo"]["amostra_com_template"]["thousand"].get("quadros", range(10))})
    for q in quadros:
        cats = [categoria_parada(l) for l in ve_thousand if l["indice_quadro"] == q]
        for cat in cat_parada:
            por_quadro.append({"indice_quadro": q, "classe_parada": cat, "n_imagens": cats.count(cat)})
    return {"contornos": contornos, "contagens": contagens, "razoes": razoes, "por_quadro": por_quadro}


# =============================================================================
# Definição 8: códigos de B′ (fusão)
# =============================================================================

def unir_versoes(*versoes: str) -> str:
    return ",".join(sorted({v for texto in versoes for v in str(texto).split(",") if v}))


def fundir_codes(base: Base, ext: Mapping[str, Any], linhas_alvo: np.ndarray, campos_q: Sequence[str],
                 meta: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Definição 8: cópia do ``codes.npz`` de B com as linhas do alvo trocadas pelo resultado da variante.

    As linhas são casadas por ``image_id``. Trocam-se ``ok``, os códigos, os quatro campos de texto, os dois tempos e
    os campos de qualidade; acrescentam-se ``origem`` (``padrao`` ou ``reextraida``) e o ``meta`` da fusão;
    ``iris_code_version`` é a união das versões das duas fontes e ``code_shape`` tem de continuar o de B.
    """
    with np.load(base.caminho, allow_pickle=False) as dados:
        arrays = {k: dados[k] for k in dados.files}
    forma_b = tuple(int(v) for v in arrays["code_shape"])
    posicao = {str(i): n for n, i in enumerate(ext["image_ids"])}
    textos = {campo: _txt(arrays[campo]).astype(object) for campo in CAMPOS_TEXTO}
    ok = np.asarray(arrays["ok"], dtype=bool).copy()
    iris, mascara = arrays["iris_codes"].copy(), arrays["mask_codes"].copy()
    numericos = {campo: arrays[campo].copy() for campo in ("extract_ms", "read_ms", *campos_q)}
    origem = np.full(len(base), "padrao", dtype=object)
    for r in np.asarray(linhas_alvo, dtype=np.int64):
        image_id = str(base.ids[r])
        if image_id not in posicao:
            raise comum.ErroComplementar(f"{base.nome}: a imagem-alvo {image_id} não está na extração da variante")
        i = posicao[image_id]
        ok[r] = bool(ext["ok"][i])
        if ok[r]:
            if tuple(ext["code_shape"]) != forma_b:
                raise comum.ErroComplementar(f"{base.nome}: code_shape da variante {tuple(ext['code_shape'])} "
                                             f"diferente do de B {forma_b}")
            iris[r] = ext["iris_codes"][i]
            mascara[r] = ext["mask_codes"][i]
        else:
            iris[r] = 0
            mascara[r] = 0
        for campo in CAMPOS_TEXTO:
            textos[campo][r] = str(ext[campo][i])
        for campo in numericos:
            numericos[campo][r] = ext[campo][i]
        origem[r] = "reextraida"
    saida = dict(arrays)
    saida.update(ok=ok, iris_codes=iris, mask_codes=mascara, **numericos)
    for campo in CAMPOS_TEXTO:
        saida[campo] = np.asarray(textos[campo].tolist(), dtype=np.str_)
    saida["origem"] = np.asarray(origem.tolist(), dtype=np.str_)
    saida["iris_code_version"] = np.asarray(unir_versoes(str(arrays["iris_code_version"]), ext["iris_code_version"])
                                            if len(linhas_alvo) else str(arrays["iris_code_version"]))
    saida["code_shape"] = np.asarray(forma_b, dtype=np.int32)
    saida["meta"] = np.asarray(json.dumps(common.to_jsonable(dict(meta)), ensure_ascii=False, sort_keys=True))
    return saida


def gravar_npz(caminho: Path, arrays: Mapping[str, np.ndarray]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(caminho.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(caminho)


def diferencas_fora_do_alvo(base: Base, fundido: Any, alvo: np.ndarray, campos_q: Sequence[str]) -> int:
    """Controle C12(a): campos, nas linhas fora do alvo, em que o ``codes.npz`` de B′ difere do de B.

    Texto comparado como texto; os demais, byte a byte (NaN igual a NaN, porque são os mesmos bytes).
    """
    fora = ~np.asarray(alvo, dtype=bool)
    b = base.codes
    n = 0
    n += int(np.any(_txt(fundido.image_ids) != base.ids))
    pares_texto = ((fundido.error, base.erro), (fundido.error_type, base.tipo), (fundido.error_stage, base.etapa),
                   (fundido.error_kind, base.origem))
    for novo, antigo in pares_texto:
        n += int(np.any(_txt(novo)[fora] != antigo[fora]))
    pares_bytes = [(fundido.ok, b.ok), (fundido.iris_codes, b.iris_codes), (fundido.mask_codes, b.mask_codes),
                   (fundido.extract_ms, b.extract_ms), (fundido.extra["read_ms"], b.extra["read_ms"])]
    pares_bytes += [(fundido.extra[c], b.extra[c]) for c in campos_q]
    for novo, antigo in pares_bytes:
        x, y = np.asarray(novo)[fora], np.asarray(antigo)[fora]
        n += int(x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes())
    n += int(tuple(fundido.code_shape) != tuple(b.code_shape))
    return n


# =============================================================================
# Definição 9: recuperação e falha residual
# =============================================================================

def faixa_r_estrela(r: float | None, limites: Sequence[float], sem_razao: str) -> str:
    """Faixa aberta à esquerda de ``r_estrela``: (0,03; 0,10], (0,10; 0,25], (0,25; 0,50], (0,50; 1,00]."""
    if r is None:
        return sem_razao
    for de, ate in zip(limites[:-1], limites[1:]):
        if de < r <= ate:
            return f"({de:.2f}; {ate:.2f}]"
    return f"fora de ({limites[0]:.2f}; {limites[-1]:.2f}]"


def nomes_das_faixas(limites: Sequence[float], sem_razao: str) -> list[str]:
    return [f"({a:.2f}; {b:.2f}]" for a, b in zip(limites[:-1], limites[1:])] + [sem_razao]


def tabelas_recuperacao(p: Mapping, bases: Mapping[str, Base], fundidos: Mapping[str, Mapping[str, Any]],
                        alvos: Mapping[str, Mapping[str, np.ndarray]], diag_por_id: Mapping[str, Mapping[str, str]]
                        ) -> dict[str, list[dict]]:
    """Definição 9: recuperação por variante e base, motivos das que falham de novo, por quadro e por razão."""
    par = p["diagnostico"]
    limites = [float(v) for v in par["faixas_r_estrela"]]
    sem_razao = str(par["faixa_sem_razao"])
    recuperacao, motivos, por_quadro, por_razao, lista = [], [], [], [], []
    for sistema in p["metricas"]["sistemas_b"]:
        if sistema == SISTEMA_B:
            continue
        for b in p["bases"]:
            base, novo, alvo = bases[b], fundidos[sistema][b], np.asarray(alvos[sistema][b], dtype=bool)
            ok_n = np.asarray(novo.ok, dtype=bool)
            n = len(base)
            rec = alvo & ok_n
            recuperacao.append({
                "sistema": sistema, "base": b, "n_imagens": n, "falhas_b": int((~base.ok).sum()),
                "n_alvo": int(alvo.sum()), "n_recuperadas": int(rec.sum()), "n_falham_de_novo": int((alvo & ~ok_n).sum()),
                "falhas_bprime": int((~ok_n).sum()), "fte_b": float((~base.ok).mean()), "fte_bprime": float((~ok_n).mean()),
            })
            de_novo = alvo & ~ok_n
            chaves: dict[tuple[str, str, str], int] = {}
            for t, e, o in zip(_txt(novo.error_type)[de_novo], _txt(novo.error_stage)[de_novo], _txt(novo.error_kind)[de_novo]):
                chaves[(t, e, o)] = chaves.get((t, e, o), 0) + 1
            for (t, e, o), k in sorted(chaves.items(), key=lambda item: (-item[1], item[0])):
                motivos.append({"sistema": sistema, "base": b, "error_type": t, "error_stage": e, "error_kind": o,
                                "n_imagens": k})
            quadro = comum.indice_de_quadro(base.ids)
            if b == "thousand":
                for q in sorted(set(int(v) for v in quadro)):
                    m = quadro == q
                    por_quadro.append({"sistema": sistema, "indice_quadro": q, "n_imagens": int(m.sum()),
                                       "falhas_b": int((m & ~base.ok).sum()), "n_alvo": int((m & alvo).sum()),
                                       "n_recuperadas": int((m & rec).sum()), "falhas_bprime": int((m & ~ok_n).sum())})
            celulas: dict[tuple[str, str], list[int]] = {}
            for r in np.flatnonzero(alvo):
                image_id = str(base.ids[r])
                d = diag_por_id.get(image_id, {})
                parada = (categoria_parada(d) if d else "")
                r_est = _real(d.get("r_estrela")) if d else None
                lista.append({
                    "sistema": sistema, "base": b, "image_id": image_id, "linha": int(r), "indice_quadro": int(quadro[r]),
                    "error_type_b": base.tipo[r], "error_stage_b": base.etapa[r], "error_kind_b": base.origem[r],
                    "error_b": base.erro[r], "ok_bprime": int(ok_n[r]), "error_type_bprime": str(novo.error_type[r]),
                    "error_stage_bprime": str(novo.error_stage[r]), "error_kind_bprime": str(novo.error_kind[r]),
                    "classe_parada": d.get("classe_parada", "") if d else "", "r_estrela": r_est,
                })
                if sistema == "openiris_mc":
                    chave = (faixa_r_estrela(r_est, limites, sem_razao), parada)
                    celula = celulas.setdefault(chave, [0, 0])
                    celula[0] += 1
                    celula[1] += int(ok_n[r])
            if sistema == "openiris_mc":
                ordem_faixas = nomes_das_faixas(limites, sem_razao)
                for (faixa, parada), (n_alvo, n_rec) in sorted(
                        celulas.items(), key=lambda item: (ordem_faixas.index(item[0][0]) if item[0][0] in ordem_faixas
                                                           else len(ordem_faixas), item[0][1])):
                    por_razao.append({"base": b, "faixa_r_estrela": faixa, "classe_parada": parada, "n_alvo": n_alvo,
                                      "n_recuperadas": n_rec})
    return {"recuperacao": recuperacao, "motivos": motivos, "por_quadro": por_quadro, "por_razao": por_razao,
            "alvos": lista}


def falhas_do_conjunto(ok_das_imagens: np.ndarray, score: np.ndarray, label: np.ndarray) -> dict[str, Any]:
    """Definição 9 (por conjunto de pares), com a definição de ``results/full/e1/csv/falhas_extracao.csv``."""
    genuino = np.asarray(label) == 1
    nan = np.isnan(score)
    n_gen, n_imp = int(genuino.sum()), int((~genuino).sum())
    n_imagens = int(ok_das_imagens.size)
    sem = int((~ok_das_imagens).sum())
    return {
        "n_images": n_imagens, "n_images_without_template": sem, "rate": sem / n_imagens if n_imagens else None,
        "n_genuine_not_compared": int((nan & genuino).sum()), "n_impostor_not_compared": int((nan & ~genuino).sum()),
        "rate_genuine_not_compared": int((nan & genuino).sum()) / max(n_gen, 1),
        "rate_impostor_not_compared": int((nan & ~genuino).sum()) / max(n_imp, 1),
    }


# =============================================================================
# Definição 10: escores de B′
# =============================================================================

def iguais_bit_a_bit(a: np.ndarray, b: np.ndarray) -> bool:
    """Igualdade bit a bit de dois vetores float32 (NaN igual a NaN quando os bits são os mesmos)."""
    x, y = np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32)
    return x.shape == y.shape and bool(np.array_equal(x.view(np.uint32), y.view(np.uint32)))


def iguais_com_nan(a: np.ndarray, b: np.ndarray) -> int:
    """Número de posições em que dois vetores float32 diferem, com NaN igual a NaN (controle C12, parte c)."""
    x, y = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return int(np.sum(~((x == y) | (np.isnan(x) & np.isnan(y)))))


def parametros_do_casador(cfg) -> tuple[hamming.MatcherParams, int, int]:
    """Parâmetros do casador de B: ``MatcherParams`` de ``baseline.matcher``, ``score_chunk`` e ``score_block``."""
    return (hamming.MatcherParams.from_mapping(matcher_settings(cfg)), int(baseline_setting(cfg, "score_chunk")),
            int(baseline_setting(cfg, "score_block")))


def pares_afetados(alvo_das_linhas: np.ndarray, linhas: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
    """Definição 10: par afetado = pelo menos uma das duas imagens está no alvo da variante."""
    alvo_img = np.zeros(linhas.size, dtype=bool)
    presentes = linhas >= 0
    alvo_img[presentes] = np.asarray(alvo_das_linhas, dtype=bool)[linhas[presentes]]
    return alvo_img[idx_a] | alvo_img[idx_b]


def escores_bprime(cfg, p: Mapping, codes_v: Any, alvo_das_linhas: np.ndarray, pares: Any, score_b: np.ndarray,
                   rng_controle: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Definição 10: escore de B′ num conjunto de pares, e as três contagens do controle C12 (partes b e c).

    Pares não afetados: o escore publicado de B, copiado em float32. Pares afetados: recalculados com
    ``hamming.score_pairs`` sobre o ``codes.npz`` de B′ (sonda = ``linhas[idx_a]``, galeria = ``linhas[idx_b]``).
    """
    par = p["escores"]
    params, chunk, block = parametros_do_casador(cfg)
    threads = int(par["threads_casamento"])
    linhas = pares.align(codes_v.image_ids)
    if np.any(linhas < 0):
        raise comum.ErroComplementar(f"{pares.name}: há imagens do conjunto fora do codes.npz de B′ (extração parcial)")
    idx_a, idx_b = np.asarray(pares.idx_a), np.asarray(pares.idx_b)
    afetado = pares_afetados(alvo_das_linhas, linhas, idx_a, idx_b)
    score = np.asarray(score_b, dtype=np.float32).copy()

    def casar(sel: np.ndarray) -> np.ndarray:
        return hamming.score_pairs(codes_v.iris_codes, codes_v.mask_codes, codes_v.ok, codes_v.code_shape,
                                   linhas[idx_a[sel]], linhas[idx_b[sel]], params=params, chunk=chunk,
                                   threads=threads, progress=None, block=block)

    onde = np.flatnonzero(afetado)
    if onde.size:
        score[onde] = casar(onde)
    nao_afetados = np.flatnonzero(~afetado)
    k = min(int(par["amostra_controle_nao_afetados"]), int(nao_afetados.size))
    amostra = np.sort(rng_controle.choice(nao_afetados, k, replace=False)) if k else np.zeros(0, dtype=np.int64)
    difere = iguais_com_nan(casar(amostra), np.asarray(score_b, dtype=np.float32)[amostra]) if k else 0
    info = {
        "n_pares": int(score.size), "n_afetados": int(onde.size),
        "afetados_com_escore_em_b": int(np.sum(~np.isnan(np.asarray(score_b)[onde]))),
        "amostra_nao_afetados": int(k), "amostra_diferente_do_publicado": int(difere),
        "chunk": chunk, "block": block, "threads": threads, "matcher": params.to_dict(),
        "n_images": int(linhas.size), "n_images_without_template": int(np.sum(~np.asarray(codes_v.ok, dtype=bool)[linhas])),
    }
    return score, info


def caminho_escores_bprime(ex: comum.Execucao, p: Mapping, sistema: str, conjunto: str) -> Path:
    """Caminho dos escores de B′ (definição 10): por fold no Thousand; uma só vez no Interval e no Lamp."""
    par = p["escores"]
    parte = layout.parse_thousand_pairset_name(conjunto)
    if parte is not None:
        rel = str(par["caminho_thousand"]).replace("{sistema}", sistema).replace("{K}", str(int(parte[1])))
    else:
        rel = str(par["caminho_entre_sensores"]).replace("{sistema}", sistema).replace("{conjunto}", conjunto)
    return ex.caminho_artefato(rel)


# =============================================================================
# Contexto e controles de regressão sobre B (C1 a C6, C15 a C17)
# =============================================================================

@dataclass
class Contexto:
    """O que as três etapas compartilham: execução, parâmetros, bases de B, grupos e folds."""

    ex: ExecucaoEtapa
    p: Mapping[str, Any]
    bases: dict[str, Base]
    grupos: Grupos            # grupos das definições 4 e 5 (completos)
    folds: list[int]          # folds analisados (todos, salvo em rascunho com --folds)
    folds_completos: bool
    nao_conferidos: list[str] = field(default_factory=list)
    info: dict | None = None  # resposta da chamada de informação ao trabalhador

    @property
    def tol(self) -> float:
        return float(self.p["controles"]["tolerancia_taxas"])

    @property
    def fixados(self) -> Mapping[str, Any]:
        return self.p.get("valores_fixados_nos_controles") or {}

    def resultados(self, *partes: str) -> Path:
        return Path(self.ex.cfg.paths.results).joinpath(*partes)


def controles_c1_c2(ctx: Contexto) -> None:
    """C1 (``failure_rows`` reproduz ``falhas_openiris.csv``) e C2 (``failures.csv`` lista as falhas de ``codes.npz``)."""
    ex, p = ctx.ex, ctx.p
    fonte = ctx.resultados("baseline", "falhas_openiris.csv")
    publicadas = comum.linhas_csv(ex.entrada(fonte))
    l0, l1 = (int(v) for v in ctx.fixados.get("c1_falhas_openiris_linhas", [2, 1 + len(publicadas)]))
    alvo = publicadas[l0 - 2:l1 - 1]  # a linha 2 do arquivo é a primeira linha de dados
    obtidas = [r for b in p["bases"] for r in failure_rows(ctx.bases[b].codes, b)]
    rel = ex._relativo(fonte)
    ex.controle("C1: linhas de falhas_openiris.csv reproduzidas", len(obtidas), len(alvo), fonte=f"{rel}, linhas {l0} a {l1}")
    campos = ("system", "dataset", "reason", "kind", "stage", "n_images", "count")
    for n, (o, e) in enumerate(zip(obtidas, alvo)):
        ex.controle(f"C1: falhas_openiris.csv linha {l0 + n} (motivo, origem, nó e contagem)",
                    "|".join(str(o[k]) for k in campos), "|".join(str(e[k]) for k in campos), fonte=f"{rel}, linha {l0 + n}")
        ex.controle(f"C1: falhas_openiris.csv linha {l0 + n} (taxa)", float(o["rate"]), comum.numero(e["rate"]),
                    tolerancia=ctx.tol, fonte=f"{rel}, linha {l0 + n}")
    esperadas = ctx.fixados.get("c1_c2_falhas_por_base") or {}
    for b in p["bases"]:
        base = ctx.bases[b]
        falha = ~base.ok
        if b in esperadas:
            ex.controle(f"C1: total de falhas de B em {b}", int(falha.sum()), int(esperadas[b]),
                        fonte="especificação C15, controle C1 (configs/complementar.yaml)")
        caminho = base.caminho.with_name("failures.csv")
        lidas = comum.linhas_csv(ex.entrada(caminho))  # csv.DictReader com newline='': há mensagem com quebra de linha
        rel_f = ex._relativo(caminho)
        ex.controle(f"C2: {b}: registros de failures.csv", len(lidas), int(falha.sum()), fonte=rel_f)
        referencia = list(zip(base.ids[falha], base.origem[falha], base.etapa[falha], base.tipo[falha], base.erro[falha]))
        obtido = [(r["image_id"], r["error_kind"], r["error_stage"], r["error_type"], r["error"]) for r in lidas]
        difere = sum(1 for x, y in zip(obtido, referencia) if tuple(map(str, x)) != tuple(map(str, y)))
        ex.controle(f"C2: {b}: registros de failures.csv diferentes de codes.npz (mesma ordem, cinco colunas)",
                    difere, 0, fonte=rel_f)


def controle_c3(ctx: Contexto) -> None:
    """C3: tamanhos dos alvos, de F_alg e de S; S sem interseção com F nem com P; imagens por execução."""
    ex, p, g = ctx.ex, ctx.p, ctx.grupos
    fonte = "configs/complementar.yaml (seção openiris_variantes)"
    for execucao, sistema in SISTEMA_DA_EXECUCAO.items():
        for b in p["bases"]:
            ex.controle(f"C3: alvo de {sistema} em {b}", int(g.por_base[b][f"alvo_{execucao}"].size),
                        int(p["sistemas"][sistema]["n_alvo_esperado"][b]), fonte=fonte)
        ex.controle(f"C3: F_alg({execucao})", g.total(f"F_alg_{execucao}"),
                    int(p["determinismo"]["falhas_fora_do_alvo"]["n_esperado"][execucao]), fonte=fonte)
    fora_do_no = sum(int(np.sum(ctx.bases[b].etapa[g.por_base[b]["alvo_mc"]] != "vectorization")) for b in p["bases"])
    ex.controle("C3: imagens do alvo de openiris_mc com error_stage diferente de vectorization", fora_do_no, 0, fonte=fonte)
    amostra = p["determinismo"]["amostra_com_template"]
    for b in p["bases"]:
        regra = amostra[b]
        esperado = int(regra["por_quadro"]) * len(regra["quadros"]) if "por_quadro" in regra else int(regra["n"])
        s = g.por_base[b]["S"]
        ex.controle(f"C3: tamanho de S em {b}", int(s.size), esperado, fonte=fonte)
        ex.controle(f"C3: S ∩ F em {b}", int(np.intersect1d(s, g.por_base[b]["F"]).size), 0, fonte=fonte)
        ex.controle(f"C3: S ∩ P em {b}", int(np.intersect1d(s, g.por_base[b]["P"]).size), 0, fonte=fonte)
    esperado = p["extracao"]["n_imagens_esperado"]
    n = {e: len(imagens_da_execucao(g, p, e)) for e in EXECUCOES}
    ex.controle("C3: imagens de pad não passam do máximo", bool(n["pad"] <= int(esperado["pad_maximo"])), True, fonte=fonte)
    ex.controle("C3: imagens de mc", n["mc"], int(esperado["mc"]), fonte=fonte)
    ex.controle("C3: imagens de noqa", n["noqa"], int(esperado["noqa"]), fonte=fonte)


def controle_c4(ctx: Contexto) -> None:
    """C4: as linhas do bloco do piloto em ``codes.npz`` do Thousand são iguais ao shard do piloto."""
    ex, piloto = ctx.ex, ctx.p["determinismo"]["bloco_piloto"]
    base = ctx.bases[piloto["base"]]
    i0, i1 = int(piloto["linhas"][0]), int(piloto["linhas"][1])
    caminho = ex.entrada(piloto["shard"])
    fonte = str(piloto["shard"])
    with np.load(caminho, allow_pickle=False) as d:
        shard = {k: d[k] for k in d.files}
    ex.controle("C4: linhas do bloco do piloto", int(shard["ok"].size), i1 - i0, fonte=fonte)
    textos = (("image_ids", base.ids), ("error", base.erro), ("error_type", base.tipo), ("error_stage", base.etapa),
              ("error_kind", base.origem))
    for nome, referencia in textos:
        ex.controle(f"C4: {nome} do piloto diferente de codes.npz (como texto)",
                    int(np.sum(_txt(shard[nome]) != referencia[i0:i1])), 0, fonte=fonte)
    for nome, referencia in (("ok", base.codes.ok), ("iris_codes", base.codes.iris_codes),
                             ("mask_codes", base.codes.mask_codes)):
        x, y = np.asarray(shard[nome]), np.asarray(referencia[i0:i1])
        ex.controle(f"C4: {nome} do piloto igual a codes.npz (byte a byte)",
                    bool(x.shape == y.shape and x.astype(y.dtype).tobytes() == y.tobytes()), True, fonte=fonte)
    ex.controle("C4: code_shape do piloto igual ao de codes.npz",
                str(tuple(int(v) for v in shard["code_shape"])), str(tuple(base.codes.code_shape)), fonte=fonte)


def conjuntos_e_folds(ctx: Contexto, folds: Sequence[int] | None = None) -> list[tuple[int, str, str, list[int]]]:
    """``(posição, conjunto, base, folds)`` de cada conjunto de pares de ``escores.conjuntos``."""
    folds = list(ctx.folds if folds is None else folds)
    saida = []
    for j, nome in enumerate(ctx.p["escores"]["conjuntos"]):
        parte = layout.parse_thousand_pairset_name(nome)
        fs = ([int(parte[1])] if int(parte[1]) in folds else []) if parte is not None else list(folds)
        saida.append((j, str(nome), layout.pairset_dataset(nome), fs))
    return saida


def fold_fonte_de_b(ctx: Contexto, nome: str) -> int:
    """Fold de onde sai o escore publicado de B: o do conjunto no Thousand; ``fold0`` no Interval e no Lamp."""
    parte = layout.parse_thousand_pairset_name(nome)
    if parte is not None:
        return int(parte[1])
    return int(str(ctx.p["escores"]["fonte_b_entre_sensores"]).replace("fold", ""))


def carregar_escores(ex: comum.Execucao, fold: int, sistema: str, nome: str) -> tuple[np.ndarray, dict]:
    """Escores publicados ``(float32, meta)`` de um sistema, registrados como entrada."""
    return common.load_scores(ex.entrada(layout.scores_path(ex.cfg, fold, sistema, nome)))


def controles_c5_c16_c17(ctx: Contexto, com_c17: bool) -> None:
    """C5 (``codes_sha256`` dos escores de B), C16 (cinco cópias idênticas no Interval e no Lamp) e C17 (A sem NaN)."""
    ex, p = ctx.ex, ctx.p
    todos_os_folds = layout.folds(ex.cfg)
    prefixos = ctx.fixados.get("c5_codes_sha256_prefixo") or {}
    for b in p["bases"]:
        if b in prefixos:
            ex.controle(f"C5: SHA-256 de codes.npz de {b} começa pelo valor da especificação",
                        ctx.bases[b].sha256[:len(str(prefixos[b]))], str(prefixos[b]), fonte="especificação C15, controle C5")
    for j, nome, base, _fs in conjuntos_e_folds(ctx, todos_os_folds):
        parte = layout.parse_thousand_pairset_name(nome)
        fs = [int(parte[1])] if parte is not None else list(todos_os_folds)
        referencia = None
        for k in fs:
            score, meta = carregar_escores(ex, k, SISTEMA_B, nome)
            rel = ex._relativo(layout.scores_path(ex.cfg, k, SISTEMA_B, nome))
            ex.controle(f"C5: codes_sha256 de scores_openiris_{nome} (fold {k}) = SHA-256 de codes.npz de {base}",
                        str(meta.get("codes_sha256")), ctx.bases[base].sha256, fonte=rel)
            if parte is None:
                if referencia is None:
                    referencia = (score, str(meta.get("codes_sha256")), k)
                else:
                    ex.controle(f"C16: scores_openiris_{nome} do fold {k} idêntico bit a bit ao do fold {referencia[2]}",
                                iguais_bit_a_bit(score, referencia[0]), True, fonte=rel)
                    ex.controle(f"C16: codes_sha256 de scores_openiris_{nome} do fold {k} igual ao do fold {referencia[2]}",
                                str(meta.get("codes_sha256")), referencia[1], fonte=rel)
            if com_c17:
                sistema_a = str(p["metricas"]["sistema_a"])
                score_a, meta_a = carregar_escores(ex, k, sistema_a, nome)
                rel_a = ex._relativo(layout.scores_path(ex.cfg, k, sistema_a, nome))
                ex.controle(f"C17: NaN em scores_{sistema_a}_{nome} (fold {k}), contagem direta",
                            int(np.isnan(score_a).sum()), 0, fonte=rel_a)
                ex.controle(f"C17: meta.n_nan de scores_{sistema_a}_{nome} (fold {k})", int(meta_a.get("n_nan", -1)), 0,
                            fonte=rel_a)
                del score_a
            del score
        gc.collect()


def controle_c6_c15(ctx: Contexto) -> None:
    """C6 (impressão digital e modelo de segmentação) e C15, partes (a) e (b) (identidade do código)."""
    ex, p = ctx.ex, ctx.p
    amb = p["ambiente_openiris"]
    fonte = "configs/complementar.yaml (ambiente_openiris)"
    # C15(a): openiris_extract.py da cópia em uso = o da cópia que fez a extração de 16/11
    em_uso = extract_script()
    ex.entrada(em_uso)
    sha_em_uso = comum.sha256_arquivo(em_uso)
    ex.controle("C15(a): SHA-256 de openiris_extract.py da cópia em uso", sha_em_uso, str(amb["openiris_extract_sha256"]),
                fonte=fonte)
    original = Path(ex.cfg.project_root) / str(amb["copia_da_extracao_original"]) / "src" / "irisauth" / "baseline" / "openiris_extract.py"
    ex.controle("C15(a): SHA-256 de openiris_extract.py da cópia da extração de 16/11",
                comum.sha256_arquivo(ex.entrada(original)), sha_em_uso, fonte=str(amb["copia_da_extracao_original"]))
    trabalhador = caminho_trabalhador()
    ex.entrada(trabalhador)
    ex.controle("C15: o trabalhador é o arquivo fixado nos parâmetros (mesma cópia do módulo)",
                str(trabalhador).endswith(str(p["trabalhador"]["arquivo"])), True, fonte=fonte)
    for b in p["bases"]:
        ex.controle(f"C6: meta.fingerprint de codes.npz de {b}", str(ctx.bases[b].codes.meta.get("fingerprint")),
                    str(amb["impressao_digital_padrao"]), fonte=fonte)
    info = informacao_do_trabalhador(ex, p)
    ctx.info = info
    fonte_t = "chamada de informação ao trabalhador em .venv-openiris"
    ex.controle("C6: settings_fingerprint(openiris_info(), True) no ambiente instalado",
                str(info["impressao_digital_padrao"]), str(amb["impressao_digital_padrao"]), fonte=fonte_t)
    for chave, esperado in (("open_iris", amb["versao_open_iris"]), ("onnxruntime", amb["versao_onnxruntime"]),
                            ("pipeline_config_sha256", amb["pipeline_config_sha256"]),
                            ("segmentation_model_sha256", amb["modelo_segmentacao_sha256"])):
        ex.controle(f"C6: {chave} do ambiente instalado", str(info["info"][chave]), str(esperado), fonte=fonte_t)
    for b in p["bases"]:
        ex.controle(f"C6: SHA-256 do modelo de segmentação do cache local = meta de codes.npz de {b}",
                    str(info["info"]["segmentation_model_sha256"]),
                    str((ctx.bases[b].codes.meta.get("versions") or {}).get("segmentation_model_sha256")), fonte=fonte_t)
    # C15(b)
    ex.controle("C15(b): SHA-256 de openiris_extract.py carregado pelo trabalhador",
                str(info["hashes"]["sha256_openiris_extract"]), sha_em_uso, fonte=fonte_t)
    ex.controle("C15(b): SHA-256 do trabalhador que respondeu", str(info["hashes"]["sha256_trabalhador"]),
                comum.sha256_arquivo(trabalhador), fonte=fonte_t)
    ex.controle("C15(b): SHA-256 de contouring.py instalado (vai para a procedência)",
                str(info["hashes"]["sha256_contouring"]), str(amb["contouring_sha256_registrado"]), fonte=fonte_t)
    ex.controle("C15(b): chaves em que a configuração de openiris_mc difere da do pacote",
                json.dumps(info["diferencas_config_mc"]),
                json.dumps(["pipeline[vectorization].algorithm.params.contour_filters"]), fonte=fonte_t)
    pipes = info["pipelines"]
    ex.controle("C15(b): filtros de contorno do pipeline construído de openiris_mc",
                json.dumps(pipes["mc"]["filtros_de_contorno"]), json.dumps(info["filtros_esperados_mc"]), fonte=fonte_t)
    for sistema, execucao in (("openiris_mc", "mc"), ("openiris_noqa", "noqa")):
        ex.controle(f"C15(b): nomes dos filtros de contorno de {sistema}",
                    json.dumps([str(f).rsplit(".", 1)[-1] for f in pipes[execucao]["filtros_de_contorno"]]),
                    json.dumps([str(f) for f in p["sistemas"][sistema]["filtros_de_contorno"]]), fonte=fonte_t)
    ex.controle("C15(b): filtros de contorno do pipeline padrão (pad)",
                json.dumps([str(f).rsplit(".", 1)[-1] for f in pipes["pad"]["filtros_de_contorno"]]),
                json.dumps(["filter_polygon_areas"]), fonte=fonte_t)
    desligados = [str(v) for v in p["sistemas"]["openiris_noqa"]["validadores_desligados"]]
    ex.controle("C15(b): disabled_qa de openiris_noqa (as oito classes de iris_pipeline.py, linhas 44 a 53)",
                json.dumps(pipes["noqa"]["disabled_qa"]), json.dumps(desligados), fonte=fonte_t)
    ex.controle("C15(b): disabled_qa do ambiente de depuração do pacote",
                json.dumps(info["disabled_qa_do_ambiente_de_depuracao"]), json.dumps(desligados), fonte=fonte_t)
    for execucao in ("pad", "mc"):
        ex.controle(f"C15(b): validadores desligados em {execucao}", json.dumps(pipes[execucao]["disabled_qa"]), "[]",
                    fonte=fonte_t)
    ex.controle("C15(b): nós de openiris_mc iguais aos do pipeline padrão (nome e classe)",
                json.dumps(pipes["mc"]["nos"]), json.dumps(pipes["pad"]["nos"]), fonte=fonte_t)
    for execucao in EXECUCOES:
        ex.controle(f"C15(b): uma thread ONNX em {execucao}", int(pipes[execucao]["intra_op_num_threads"]), 1, fonte=fonte_t)


# =============================================================================
# Definição 11 e controles C7 a C11 e C14: métricas, leituras e bootstrap
# =============================================================================

def metricas_do_bloco(p: Mapping) -> list[str]:
    metricas = common.metric_keys([float(v) for v in p["metricas"]["fmr_alvos"]])
    if metricas != [str(m) for m in p["metricas"]["metricas"]]:
        raise comum.ErroComplementar(f"métricas dos parâmetros {p['metricas']['metricas']} diferentes de {metricas}")
    return metricas


def avaliar(score: np.ndarray, label: np.ndarray, p: Mapping, politicas: Sequence[str] = ("reject", "omit")) -> dict:
    return common.evaluate_scores(score, label, [float(v) for v in p["metricas"]["fmr_alvos"]], politicas)


def em_comum(score_a: np.ndarray, score_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leitura de pares em comum (``e1_analysis.py``, linhas 812 a 822): NaN nos dois onde falta um dos escores."""
    falta = np.isnan(score_a) | np.isnan(score_b)
    return (np.where(falta, np.nan, score_a).astype(np.float32), np.where(falta, np.nan, score_b).astype(np.float32))


def sementes_do_bootstrap(p: Mapping) -> list[int]:
    par = p["metricas"]
    return bootstrap.repetition_seeds(int(par["bootstrap_seed"]), len(par["sementes_esperadas"]))


def semente_e_multiplicidades(p: Mapping, base: str, fold: int, pares: Any) -> tuple[int, np.ndarray | None, str]:
    """Incerteza: semente e multiplicidades do E1, para que cada réplica sorteie os mesmos indivíduos.

    Thousand: ``fold_bootstrap_seeds(semente, n_folds)[fold]``, sem multiplicidades (modo ``independent``). Interval e
    Lamp: ``draw_multiplicities(n_união, n_boot, s)`` sobre a união ordenada dos indivíduos, reindexada por
    ``searchsorted`` (``e1_analysis.py``, linhas 2274 a 2284), com ``s = repetition_seeds(...)[índice da base]``;
    as multiplicidades são as mesmas em todos os folds (modo ``joint``).
    """
    par = p["metricas"]
    if base == "thousand":
        return bootstrap.fold_bootstrap_seeds(int(par["bootstrap_seed"]), int(par["n_folds"]))[int(fold)], None, str(par["modo_thousand"])
    semente = sementes_do_bootstrap(p)[int(par["indice_semente_entre_sensores"][base])]
    individuos = np.asarray(pares.subjects).astype(str)
    uniao = np.unique(individuos)
    mult = bootstrap.draw_multiplicities(uniao.size, int(par["n_boot"]), semente)
    return semente, mult[:, np.searchsorted(uniao, individuos)], str(par["modo_entre_sensores"])


def bootstraps_do_par(score_a: np.ndarray, score_b: np.ndarray, pares: Any, p: Mapping, metricas: Sequence[str],
                      semente: int, mult: np.ndarray | None) -> dict[str, Any]:
    """Bootstrap pareado por indivíduo de A − (B ou B′) nas leituras reject e pares em comum (argumentos do E1)."""
    par = p["metricas"]
    kw = dict(metrics=tuple(metricas), n_boot=int(par["n_boot"]), ci_level=float(par["ci_level"]),
              n_subjects=len(pares.subjects))
    lados = (pares.label, pares.subj_a, pares.subj_b)
    reject = bootstrap.paired_bootstrap(score_a, score_b, *lados, seed=semente, nan_policy="reject",
                                        multiplicities=mult, **kw)
    a_c, b_c = em_comum(score_a, score_b)
    comum_ = bootstrap.paired_bootstrap(a_c, b_c, *lados, seed=semente, nan_policy="omit", multiplicities=mult, **kw)
    return {"reject": reject, "comum": comum_}


def nome_da_analise(base: str, leitura: str) -> str:
    """Nome na coluna ``analysis``: os do E1 e ``joint_common`` para os pares em comum do Interval e do Lamp."""
    if base == "thousand":
        return "independent" if leitura == "reject" else "common"
    return "joint" if leitura == "reject" else "joint_common"


def linhas_de_estimativa(escopo: str, base: str, analise: str, politica: str, res: Any, semente: Any, n_individuos: Any,
                         sistema_b: str, leitura: str) -> list[dict]:
    """Linhas no formato de ``results/full/e1/csv/bootstrap.csv``, mais ``sistema_b`` e ``leitura``."""
    grupos = res.groups if hasattr(res, "groups") else {"a": res.a, "b": res.b, "diff": res.diff}
    linhas = []
    for grupo in ("a", "b", "diff"):
        for metrica, est in grupos[grupo].items():
            linhas.append({
                "scope": escopo, "dataset": base, "analysis": analise, "nan_policy": politica, "group": grupo,
                "metric": metrica, "estimate": est.estimate, "ci_low": est.ci_low, "ci_high": est.ci_high,
                "ci_level": est.ci_level, "std_error": est.std_error, "boot_mean": est.boot_mean, "n_boot": est.n_boot,
                "n_valid": est.n_valid, "bootstrap_seed": semente, "n_subjects": n_individuos,
                "sistema_b": sistema_b, "leitura": leitura,
            })
    return linhas


def agregar(resultados: Mapping[int, Any], base: str, p: Mapping) -> Any:
    """Agregado entre folds: estratificado por fold no Thousand; conjunto (``joint``) no Interval e no Lamp."""
    par = p["metricas"]
    modo = str(par["modo_thousand"] if base == "thousand" else par["modo_entre_sensores"])
    return bootstrap.aggregate_folds(dict(resultados), mode=modo, n_folds=int(par["n_folds"]))


def linhas_metricas(sistema: str, sistema_b: str, leitura: str, fold: int, nome: str, ev: Mapping, politica: str,
                    metricas: Sequence[str]) -> list[dict]:
    """Linhas de ``metricas.csv`` de um sistema numa leitura (definição 11)."""
    resumo = ev["policies"][politica]
    parcela = impossible_comparison_share(ev, "reject")["share_of_fnmr"] if leitura == "reject" else None
    linhas = []
    for m in metricas:
        if m == "eer":
            limiar, cruzamento = resumo.get("threshold"), bool(resumo.get("crossing"))
        else:
            alvo = float(m.split("=", 1)[1])
            ponto = [q for q in resumo["fnmr_at_fmr"] if math.isclose(q["fmr_target"], alvo, rel_tol=1e-9)][0]
            limiar, cruzamento = ponto["threshold"], None
        linhas.append({
            "sistema": sistema, "leitura": leitura, "fold": int(fold), "pairset": nome, "metric": m,
            "value": common.metric_value(ev, politica, m), "threshold": limiar, "cruzamento": cruzamento,
            "n_genuine": ev["n_genuine"], "n_impostor": ev["n_impostor"],
            "n_genuine_not_compared": ev["n_nan_genuine"], "n_impostor_not_compared": ev["n_nan_impostor"],
            "parcela_fnmr_impossivel": parcela if m == "eer" else None, "sistema_b": sistema_b,
        })
    return linhas


def analisar_sistema(score_a: np.ndarray, score_s: np.ndarray, pares: Any, p: Mapping, metricas: Sequence[str],
                     semente: int, mult: np.ndarray | None) -> dict[str, Any]:
    """Definição 11 para um sistema B (ou B′) num conjunto e fold: as três leituras e o bootstrap das duas com IC."""
    label = np.asarray(pares.label)
    ev = avaliar(score_s, label, p)
    a_c, b_c = em_comum(score_a, score_s)
    saida = {
        "ev": ev,
        "ev_comum_b": avaliar(b_c, label, p, ("omit",)),
        "ev_comum_a": avaliar(a_c, label, p, ("omit",)),
        "boot": bootstraps_do_par(score_a, score_s, pares, p, metricas, semente, mult),
    }
    del a_c, b_c
    return saida


def controle_c14(ctx: Contexto, sistema: str, nome: str, fold: int, res: Mapping, metricas: Sequence[str]) -> None:
    """C14: as métricas do sistema B considerado nos pares em comum são iguais, exatamente, às da leitura omit."""
    for m in metricas:
        ctx.ex.controle(f"C14: {sistema}, {nome}, fold {fold}, {m}: pares em comum = omit",
                        common.metric_value(res["ev_comum_b"], "omit", m), common.metric_value(res["ev"], "omit", m),
                        tolerancia=0.0, fonte="definição 11 (A sem NaN, C17)")


def _publicado(linhas: Sequence[Mapping[str, str]], **filtro: Any) -> list[Mapping[str, str]]:
    return [r for r in linhas if all(str(r.get(k)) == str(v) for k, v in filtro.items())]


def conferir_bootstrap_publicado(ctx: Contexto, publicadas: Sequence[Mapping[str, str]], escopo: str, base: str,
                                 analise: str, res: Any, metricas: Sequence[str]) -> None:
    """C10: grupos a, b e diff, nas três métricas, contra as linhas de ``bootstrap.csv`` do E1."""
    fonte = "results/<perfil>/e1/csv/bootstrap.csv"
    grupos = res.groups if hasattr(res, "groups") else {"a": res.a, "b": res.b, "diff": res.diff}
    for grupo in ("a", "b", "diff"):
        for m in metricas:
            achadas = _publicado(publicadas, scope=escopo, dataset=base, analysis=analise, group=grupo, metric=m)
            ctx.ex.controle(f"C10: {escopo}, {base}, {analise}, {grupo}, {m}: linhas publicadas", len(achadas), 1, fonte=fonte)
            est = grupos[grupo][m]
            for campo, valor in (("estimate", est.estimate), ("ci_low", est.ci_low), ("ci_high", est.ci_high)):
                ctx.ex.controle(f"C10: {escopo}, {base}, {analise}, {grupo}, {m}: {campo}", valor,
                                comum.numero(achadas[0][campo]), tolerancia=ctx.tol, fonte=fonte)
            if str(achadas[0].get("n_valid", "")) != "":
                ctx.ex.controle(f"C10: {escopo}, {base}, {analise}, {grupo}, {m}: n_valid", int(est.n_valid),
                                int(float(achadas[0]["n_valid"])), fonte=fonte)


def conferir_publicados(ctx: Contexto, com_c14: bool = True) -> dict[str, Any]:
    """Controles C7 a C11 e, na etapa ``analisar``, C14 para B: reproduz os números publicados do E1.

    Devolve ``{"sistemas": {(conjunto, fold): {sistema: resultado}}, "a": {(conjunto, fold): avaliação de A},
    "falhas": {...}, "info": {...}}``; os resultados de B são a referência "A − B" da definição 11.
    """
    ex, p = ctx.ex, ctx.p
    metricas = metricas_do_bloco(p)
    par = p["metricas"]
    sistema_a = str(par["sistema_a"])
    pub_metricas = comum.linhas_csv(ex.entrada(ctx.resultados("e1", "csv", "metricas_por_fold.csv")))
    pub_falhas = comum.linhas_csv(ex.entrada(ctx.resultados("e1", "csv", "falhas_extracao.csv")))
    pub_boot = comum.linhas_csv(ex.entrada(ctx.resultados("e1", "csv", "bootstrap.csv")))
    resumo_e1 = ex.json_entrada(ctx.resultados("e1", "e1_summary.json"))
    # C9
    sementes = sementes_do_bootstrap(p)
    ex.controle("C9: repetition_seeds(semente, 8)", json.dumps(sementes), json.dumps([int(s) for s in par["sementes_esperadas"]]),
                fonte="especificação C15, controle C9")
    distintas = sorted({int(float(r["bootstrap_seed"])) for r in pub_boot if str(r.get("bootstrap_seed", "")) != ""})
    ex.controle("C9: sementes distintas da coluna bootstrap_seed de bootstrap.csv", json.dumps(distintas),
                json.dumps(sorted(sementes)), fonte="results/<perfil>/e1/csv/bootstrap.csv")
    fixados = ctx.fixados
    R: dict[str, Any] = {"sistemas": {}, "a": {}, "falhas": {}, "parcela": {}, "n_individuos": {}, "sementes": {}}
    for j, nome, base, fs in conjuntos_e_folds(ctx):
        if not fs:
            continue
        pares = ex.pares(nome)
        label = np.asarray(pares.label)
        score_b, _meta_b = carregar_escores(ex, fold_fonte_de_b(ctx, nome), SISTEMA_B, nome)
        linhas = pares.align(ctx.bases[base].ids)
        falhas_b = falhas_do_conjunto(ctx.bases[base].ok[linhas], score_b, label)
        for k in fs:
            score_a, _meta_a = carregar_escores(ex, k, sistema_a, nome)
            semente, mult, _modo = semente_e_multiplicidades(p, base, k, pares)
            res = analisar_sistema(score_a, score_b, pares, p, metricas, semente, mult)
            ev_a = avaliar(score_a, label, p)
            # C7
            fonte7 = "results/<perfil>/e1/csv/metricas_por_fold.csv"
            for sistema, ev in ((SISTEMA_B, res["ev"]), (sistema_a, ev_a)):
                achadas = [r for r in _publicado(pub_metricas, fold=k, pairset=nome, system=sistema)
                           if r["metric"] in metricas and r["nan_policy"] in ("reject", "omit")]
                ex.controle(f"C7: {sistema}, {nome}, fold {k}: linhas publicadas", len(achadas), 2 * len(metricas), fonte=fonte7)
                for r in achadas:
                    ex.controle(f"C7: {sistema}, {nome}, fold {k}, {r['nan_policy']}, {r['metric']}",
                                common.metric_value(ev, r["nan_policy"], r["metric"]), comum.numero(r["value"]),
                                tolerancia=ctx.tol, fonte=fonte7)
                    for campo, valor in (("n_genuine", ev["n_genuine"]), ("n_impostor", ev["n_impostor"]),
                                         ("n_genuine_not_compared", ev["n_nan_genuine"]),
                                         ("n_impostor_not_compared", ev["n_nan_impostor"])):
                        if str(r.get(campo, "")) != "":
                            ex.controle(f"C7: {sistema}, {nome}, fold {k}, {r['nan_policy']}, {r['metric']}: {campo}",
                                        int(valor), int(float(r[campo])), fonte=fonte7)
            # C8
            fonte8 = "results/<perfil>/e1/csv/falhas_extracao.csv"
            achadas = _publicado(pub_falhas, fold=k, pairset=nome, system=SISTEMA_B)
            ex.controle(f"C8: openiris, {nome}, fold {k}: linhas publicadas", len(achadas), 1, fonte=fonte8)
            for campo in ("n_images", "n_images_without_template", "n_genuine_not_compared", "n_impostor_not_compared"):
                ex.controle(f"C8: openiris, {nome}, fold {k}: {campo}", int(falhas_b[campo]), int(float(achadas[0][campo])),
                            fonte=fonte8)
            for campo in ("rate", "rate_genuine_not_compared", "rate_impostor_not_compared"):
                if str(achadas[0].get(campo, "")) != "":
                    ex.controle(f"C8: openiris, {nome}, fold {k}: {campo}", float(falhas_b[campo]),
                                comum.numero(achadas[0][campo]), tolerancia=ctx.tol, fonte=fonte8)
            # C10 (por fold)
            escopo = layout.rep_tag(k)
            conferir_bootstrap_publicado(ctx, pub_boot, escopo, base, nome_da_analise(base, "reject"), res["boot"]["reject"], metricas)
            if base == "thousand":
                conferir_bootstrap_publicado(ctx, pub_boot, escopo, base, "common", res["boot"]["comum"], metricas)
            # C11
            parcela = impossible_comparison_share(res["ev"], "reject")["share_of_fnmr"]
            if base == "thousand":
                publicada = resumo_e1["hypothesis"]["impossible_comparisons"]["per_fold"][str(k)][SISTEMA_B]["share_of_fnmr"]
                ex.controle(f"C11: parcela da FNMR de B no ponto de EER vinda de comparações impossíveis, fold {k}",
                            parcela, publicada, tolerancia=ctx.tol,
                            fonte="results/<perfil>/e1/e1_summary.json (hypothesis.impossible_comparisons.per_fold)")
            if com_c14:
                controle_c14(ctx, SISTEMA_B, nome, k, res, metricas)
            R["sistemas"][(nome, k)] = {SISTEMA_B: res}
            R["a"][(nome, k)] = ev_a
            R["n_individuos"][(nome, k)] = int(len(pares.subjects))
            R["sementes"][(nome, k)] = int(semente)
            del score_a, mult
            gc.collect()
        R["falhas"][(nome, SISTEMA_B)] = falhas_b
        del score_b, pares, label
        gc.collect()
    # valores literais da especificação (C7, C8, C10 e C11)
    for item in fixados.get("c7_exemplos", []):
        chave = (str(item["pairset"]), int(item["fold"]))
        if chave in R["sistemas"]:
            ex.controle(f"C7 (valor da especificação): B, {item['pairset']}, fold {item['fold']}, {item['leitura']}, EER",
                        common.metric_value(R["sistemas"][chave][SISTEMA_B]["ev"], str(item["leitura"]), "eer"),
                        float(item["eer"]), tolerancia=ctx.tol, fonte=f"especificação C15, controle C7 (linha {item.get('linha')})")
    c8 = fixados.get("c8_openiris") or {}
    for nome, valores in (c8.get("por_conjunto") or {}).items():
        if (nome, SISTEMA_B) in R["falhas"]:
            for campo in ("n_images_without_template", "n_genuine_not_compared"):
                ex.controle(f"C8 (valor da especificação): openiris, {nome}: {campo}", int(R["falhas"][(nome, SISTEMA_B)][campo]),
                            int(valores[campo]), fonte="especificação C15, controle C8")
    item = fixados.get("c11_fold0_share_of_fnmr")
    chave0 = (str(p["escores"]["conjuntos"][0]), 0)
    if item is not None and chave0 in R["sistemas"]:
        ex.controle("C11 (valor da especificação): parcela no Fold 1",
                    impossible_comparison_share(R["sistemas"][chave0][SISTEMA_B]["ev"], "reject")["share_of_fnmr"],
                    float(item), tolerancia=ctx.tol, fonte="especificação C15, controle C11")
    # C10 (agregado): só com todos os folds
    R["agregados"] = agregados_do_sistema(ctx, R, SISTEMA_B)
    if ctx.folds_completos:
        for base in p["bases"]:
            for leitura in ("reject", "comum"):
                if base != "thousand" and leitura == "comum":
                    continue  # o E1 não fez bootstrap nos pares em comum do Interval e do Lamp
                conferir_bootstrap_publicado(ctx, pub_boot, AGREGADO, base, nome_da_analise(base, leitura),
                                             R["agregados"][(base, leitura)], metricas)
        for item in fixados.get("c10_exemplos", []):
            est = R["agregados"][(str(item["base"]), str(item["leitura"]))].groups["diff"]["eer"]
            for campo, valor in (("estimate", est.estimate), ("ci_low", est.ci_low), ("ci_high", est.ci_high)):
                ex.controle(f"C10 (valor da especificação): A − B, {item['base']}, {item['leitura']}, EER agregado: {campo}",
                            valor, float(item[campo]), tolerancia=ctx.tol,
                            fonte=f"especificação C15, controle C10 (linha {item.get('linha')})")
    else:
        ctx.nao_conferidos.append("C10 no agregado (rascunho com --folds parcial: não há os cinco folds)")
    return R


def agregados_do_sistema(ctx: Contexto, R: Mapping[str, Any], sistema: str) -> dict[tuple[str, str], Any]:
    """Agregado entre folds de A − (B ou B′) por base e leitura (média das diferenças dos folds)."""
    saida = {}
    for base in ctx.p["bases"]:
        for leitura in ("reject", "comum"):
            por_fold = {k: res[sistema]["boot"][leitura] for (nome, k), res in R["sistemas"].items()
                        if layout.pairset_dataset(nome) == base and sistema in res}
            if por_fold:
                saida[(base, leitura)] = agregar(por_fold, base, ctx.p)
    return saida


# =============================================================================
# Definição 12: pares recuperados
# =============================================================================

CONJUNTO_SOMA_THOUSAND = "thousand_test"  # nome da linha que soma os folds do Thousand em pares_recuperados.csv


def base_do_conjunto(nome: str) -> str:
    return "thousand" if nome == CONJUNTO_SOMA_THOUSAND else layout.pairset_dataset(nome)


def limiares_do_sistema(ev: Mapping, politica: str, pontos: Sequence[str]) -> dict[str, float]:
    """Dois limiares da própria curva: o do ponto de EER (``threshold``) e o do alvo de FMR em ``fnmr_at_fmr``."""
    resumo = ev["policies"][politica]
    saida = {}
    for ponto in pontos:
        if ponto == "eer":
            saida[ponto] = float(resumo["threshold"])
        else:
            alvo = float(str(ponto).split("=", 1)[1])
            saida[ponto] = float([q for q in resumo["fnmr_at_fmr"] if math.isclose(q["fmr_target"], alvo, rel_tol=1e-9)][0]["threshold"])
    return saida


def estrato_dos_pares(score_b: np.ndarray, score_bprime: np.ndarray) -> np.ndarray:
    """0: B tem escore; 1: B sem escore e B′ com escore (recuperado); 2: B′ sem escore."""
    return np.where(~np.isnan(score_b), 0, np.where(~np.isnan(score_bprime), 1, 2)).astype(np.int8)


def erros_no_limiar(score: np.ndarray, genuino: np.ndarray, limiar: float) -> np.ndarray:
    """Erro de cada par no limiar: genuíno com escore abaixo do limiar ou sem escore; impostor com escore ≥ limiar."""
    with np.errstate(invalid="ignore"):
        return np.where(genuino, (score < limiar) | np.isnan(score), score >= limiar)


def contagens_por_estrato(estrato: np.ndarray, genuino: np.ndarray, classe_img: np.ndarray, individuo_img: np.ndarray,
                          idx_a: np.ndarray, idx_b: np.ndarray) -> dict[tuple[str, int], dict[str, int]]:
    """Pares, olhos e indivíduos distintos (em pelo menos um lado dos pares) de cada estrato."""
    n_classes, n_individuos = int(classe_img.max()) + 1, int(individuo_img.max()) + 1
    saida = {}
    for lado, do_lado in (("genuino", genuino), ("impostor", ~genuino)):
        for e in (0, 1, 2):
            m = do_lado & (estrato == e)
            a, b = idx_a[m], idx_b[m]
            olhos = np.bincount(classe_img[a], minlength=n_classes) + np.bincount(classe_img[b], minlength=n_classes)
            individuos = (np.bincount(individuo_img[a], minlength=n_individuos)
                          + np.bincount(individuo_img[b], minlength=n_individuos))
            saida[(lado, e)] = {"n_pares": int(m.sum()), "n_olhos": int(np.count_nonzero(olhos)),
                                "n_individuos": int(np.count_nonzero(individuos))}
    return saida


def linhas_pares_recuperados(sistema_b: str, fold: Any, nome: str, sistema_avaliado: str, curva: str,
                             limiares: Mapping[str, float], score: np.ndarray, genuino: np.ndarray, estrato: np.ndarray,
                             contagens: Mapping[tuple[str, int], Mapping[str, int]], estratos_relatados: Sequence[int]
                             ) -> list[dict]:
    """Definição 12: taxas por estrato de um sistema avaliado, nos dois limiares da sua própria curva."""
    linhas = []
    for ponto, limiar in limiares.items():
        erro = None if math.isnan(limiar) else erros_no_limiar(score, genuino, limiar)
        for lado, do_lado, letra in (("genuino", genuino, "G"), ("impostor", ~genuino, "I")):
            for e in estratos_relatados:
                c = contagens[(lado, e)]
                n_erros = None if erro is None else int(np.sum(erro & do_lado & (estrato == e)))
                linhas.append({
                    "sistema_b": sistema_b, "fold": fold, "pairset": nome, "sistema_avaliado": sistema_avaliado,
                    "curva_do_limiar": curva, "ponto": ponto, "limiar": limiar, "lado": lado, "estrato": f"{letra}{e}",
                    "n_pares": c["n_pares"], "n_erros": n_erros,
                    "taxa": (n_erros / c["n_pares"]) if n_erros is not None and c["n_pares"] else None,
                    "n_olhos": c["n_olhos"], "n_individuos": c["n_individuos"],
                })
    return linhas


def agregar_pares_recuperados(linhas: Sequence[Mapping], p: Mapping) -> list[dict]:
    """Definição 12 (Agregação): soma das contagens dos folds no Thousand; média das taxas de A no Interval e no Lamp."""
    saida = []
    chaves_soma: dict[tuple, list[Mapping]] = {}
    chaves_media: dict[tuple, list[Mapping]] = {}
    for l in linhas:
        base = base_do_conjunto(l["pairset"])
        chave = (l["sistema_b"], base, l["sistema_avaliado"], l["curva_do_limiar"], l["ponto"], l["lado"], l["estrato"])
        if base == "thousand" and l["fold"] != TODOS:
            chaves_soma.setdefault(chave, []).append(l)
        elif base != "thousand" and l["sistema_avaliado"] == str(p["metricas"]["sistema_a"]) and l["fold"] not in (TODOS, MEDIA):
            chaves_media.setdefault(chave, []).append(l)
    for chave, itens in chaves_soma.items():
        n_pares = sum(i["n_pares"] for i in itens)
        erros = [i["n_erros"] for i in itens]
        n_erros = None if any(e is None for e in erros) else sum(erros)
        saida.append({"sistema_b": chave[0], "fold": TODOS, "pairset": CONJUNTO_SOMA_THOUSAND, "sistema_avaliado": chave[2],
                      "curva_do_limiar": chave[3], "ponto": chave[4], "limiar": None, "lado": chave[5], "estrato": chave[6],
                      "n_pares": n_pares, "n_erros": n_erros,
                      "taxa": (n_erros / n_pares) if n_erros is not None and n_pares else None,
                      "n_olhos": sum(i["n_olhos"] for i in itens), "n_individuos": sum(i["n_individuos"] for i in itens)})
    for chave, itens in chaves_media.items():
        taxas = [i["taxa"] for i in itens]
        saida.append({"sistema_b": chave[0], "fold": MEDIA, "pairset": itens[0]["pairset"], "sistema_avaliado": chave[2],
                      "curva_do_limiar": chave[3], "ponto": chave[4], "limiar": None, "lado": chave[5], "estrato": chave[6],
                      "n_pares": itens[0]["n_pares"], "n_erros": None,
                      "taxa": None if any(t is None for t in taxas) else float(np.mean(taxas)),
                      "n_olhos": itens[0]["n_olhos"], "n_individuos": itens[0]["n_individuos"]})
    return saida


# =============================================================================
# Etapas ``controles`` e ``extrair``
# =============================================================================

def controles_sobre_b(ctx: Contexto, com_c17: bool) -> None:
    """C1 a C6, C15 (a e b), C16 e, se pedido, C17: nada aqui lê ``data/raw``."""
    controles_c1_c2(ctx)
    controle_c3(ctx)
    controle_c4(ctx)
    controles_c5_c16_c17(ctx, com_c17)
    controle_c6_c15(ctx)


def resumo_dos_controles(ctx: Contexto) -> dict[str, Any]:
    controles = ctx.ex.controles
    numerados = [re.match(r"C\d+", c["nome"]) for c in controles]
    nomes = sorted({n.group(0) for n in numerados if n}, key=lambda nome: int(nome[1:]))
    return {"n_conferencias": len(controles), "n_reprovadas": sum(1 for c in controles if not c["ok"]),
            "controles_rodados": nomes, "n_conferencias_de_entrada": sum(1 for n in numerados if not n),
            "controles_nao_conferidos": list(ctx.nao_conferidos)}


def etapa_controles(ctx: Contexto) -> dict[str, Any]:
    """Etapa ``controles``: C1 a C11 e C15 a C17, para conferir. Não lê ``data/raw`` e não grava número novo."""
    controles_sobre_b(ctx, com_c17=True)
    conferir_publicados(ctx, com_c14=False)
    resumo = {"etapa": "controles", **resumo_dos_controles(ctx), "decisao_confirmatoria_inalterada": True}
    ctx.ex.finalizar(resumo)
    return resumo


def grupos_da_execucao(ctx: Contexto, reducao: int | None) -> Grupos:
    return ctx.grupos if not reducao else reduzir_grupos(ctx.grupos, int(reducao), list(ctx.p["bases"]))


def gravar_manifestos(ctx: Contexto, grupos: Grupos) -> dict[str, Path]:
    """Grava os manifestos reduzidos; recusa trocar o manifesto de uma execução que já começou."""
    ex = ctx.ex
    caminhos = {}
    for execucao, texto in manifestos_reduzidos(ex, ctx.p, ctx.bases, grupos).items():
        caminho = ex.caminho_artefato(f"manifestos/{execucao}.csv")
        pasta = ex.caminho_artefato(f"extracoes/{execucao}/.x").parent
        if caminho.is_file() and caminho.read_text(encoding="utf-8") != texto and pasta.is_dir() and any(pasta.iterdir()):
            raise comum.ErroComplementar(
                f"{caminho} já existe com outro conteúdo e a execução {execucao} já começou: uma execução não é "
                "refeita sobre outra (guarde a pasta com uma nota datada antes de rodar de novo)")
        common.atomic_write_text(caminho, texto)
        ex.anotar_artefato(caminho)
        caminhos[execucao] = caminho
    return caminhos


def condicoes_de_pad(ctx: Contexto, grupos: Grupos, pasta_pad: Path) -> dict[str, Any]:
    """Definições 6(a) e 7 sobre ``pad``: as duas condições para ``mc`` e ``noqa`` rodarem (e para a fusão)."""
    campos_q = list(ctx.p["determinismo"]["campos_descritivos"])
    ext = ler_extracao(pasta_pad / "codes.npz")
    linhas = linhas_determinismo("pad", ext, ctx.bases, grupos, campos_q)
    violacoes = conferir_diagnostico(ler_diagnostico(pasta_pad / "diagnostico.csv"), ext, ctx.p)
    div_a, div_p = divergentes(linhas, "a"), divergentes(linhas, "piloto")
    return {"determinismo_a": not div_a, "conferencia_diagnostico": not violacoes, "divergentes_a": div_a,
            "divergentes_do_piloto": div_p, "violacoes_do_diagnostico": violacoes, "n_imagens_pad": len(linhas)}


def etapa_extrair(ctx: Contexto, reducao: int | None, workers: int | None, sem_espera: bool) -> dict[str, Any]:
    """Etapa ``extrair`` (definição 5): controles, liberação do autor e as execuções ``pad``, ``mc`` e ``noqa``."""
    ex, p = ctx.ex, ctx.p
    par = p["extracao"]
    anterior = common.read_json(ex.dir_saida / "PROCEDENCIA.json", default=None)
    if ex.oficial and isinstance(anterior, dict) and (anterior.get("resumo") or {}).get("etapa") == "analisar":
        raise comum.ErroComplementar(
            f"{ex.dir_saida} já tem a procedência da etapa analisar: uma nova extração exige nota datada e a saída "
            "anterior guardada à parte (definição 5, Repetição)")
    controles_sobre_b(ctx, com_c17=False)
    # Pré-condição: liberação escrita do autor para o pipeline ler data/raw (o SHA-256 vai para a procedência).
    nota = p["pre_condicao"].get("liberacao_do_autor_data_raw")
    if not nota or not (Path(ex.cfg.project_root) / str(nota)).is_file():
        raise comum.ErroComplementar(
            "a etapa extrair só roda depois da liberação escrita do autor para o pipeline ler data/raw: "
            f"pre_condicao.liberacao_do_autor_data_raw = {nota!r} não aponta para uma nota existente")
    ex.entrada(str(nota))
    grupos = grupos_da_execucao(ctx, reducao)
    manifestos = gravar_manifestos(ctx, grupos)
    n_processos = int(workers or par["workers"])
    resumo: dict[str, Any] = {
        "etapa": "extrair", "rascunho_por_grupo": reducao, "workers": n_processos, "nice": os.nice(0),
        "espera_de_carga_dispensada": bool(sem_espera), "liberacao_do_autor": str(nota),
        "grupos": grupos.contagens(), "execucoes": {}, "maquina": {}, "condicoes": {},
        **resumo_dos_controles(ctx), "decisao_confirmatoria_inalterada": True,
    }
    for execucao in p["etapas"]["extrair"]["ordem_execucoes"]:
        pasta = ex.caminho_artefato(f"extracoes/{execucao}/.x").parent
        resumo["maquina"][execucao] = esperar_maquina(par, sem_espera=sem_espera)
        inicio = time.time()
        codigo = lancar_extracao(ex, p, execucao, manifestos[execucao], pasta, n_processos)
        resumo["execucoes"][execucao] = {"codigo_de_saida": int(codigo), "segundos": round(time.time() - inicio, 1),
                                         "n_imagens": len(imagens_da_execucao(grupos, p, execucao))}
        if codigo != 0 or not (pasta / "codes.npz").is_file():
            resumo["erro"] = f"a execução {execucao} terminou com código {codigo}"
            ex._gravar_procedencia(concluida=False, resumo=resumo)
            raise comum.ErroComplementar(
                f"a execução {execucao} terminou com código {codigo} (3: ambiente recusado antes da primeira imagem; "
                "4: saída de outra configuração; 5: parada por hash, leitura, infraestrutura, queda ou tempo; "
                "130/143: interrompida). Os blocos concluídos ficam para a retomada; nada foi analisado.")
        for nome in ("codes.npz", "extract.log", "failures.csv", "failure_report.json"):
            ex.anotar_artefato(pasta / nome)
        if execucao == "pad":
            ex.anotar_artefato(pasta / "diagnostico.csv")
            cond = condicoes_de_pad(ctx, grupos, pasta)
            resumo["condicoes"] = cond
            if not (cond["determinismo_a"] and cond["conferencia_diagnostico"]):
                log.error("condições entre pad e mc NÃO satisfeitas (determinismo 6(a): %s; conferência do diagnóstico: "
                          "%s): mc e noqa não rodam. %d imagens divergentes fora do piloto; %d violações do "
                          "diagnóstico. A etapa analisar grava as tabelas e o relatório, sem número de B′.",
                          cond["determinismo_a"], cond["conferencia_diagnostico"], len(cond["divergentes_a"]),
                          len(cond["violacoes_do_diagnostico"]))
                break
            log.info("condições entre pad e mc satisfeitas (determinismo 6(a) e conferência do diagnóstico); %d "
                     "imagens do bloco do piloto diferentes (não bloqueia)", len(cond["divergentes_do_piloto"]))
    ex.finalizar(resumo)
    copia = ex.caminho_artefato(str(p["etapas"]["extrair"]["copia_procedencia_para"]))
    shutil.copyfile(ex.dir_saida / "PROCEDENCIA.json", copia)
    return resumo


# =============================================================================
# Etapa ``analisar``: fusão, escores e métricas de B′
# =============================================================================

def pasta_da_execucao(ex: comum.Execucao, execucao: str) -> Path:
    return ex.caminho_artefato(f"extracoes/{execucao}/.x").parent


def ler_extracoes(ctx: Contexto, grupos: Grupos) -> tuple[dict[str, dict], list[dict[str, str]]]:
    """Registra como entradas e lê o que a etapa ``extrair`` gravou; confere manifestos e a parte (c) do C15."""
    ex, p = ctx.ex, ctx.p
    textos = manifestos_reduzidos(ex, p, ctx.bases, grupos)
    exts: dict[str, dict] = {}
    diagnostico: list[dict[str, str]] = []
    for execucao in EXECUCOES:
        pasta = pasta_da_execucao(ex, execucao)
        if not (pasta / "codes.npz").is_file():
            continue
        manifesto = ex.entrada(ex.caminho_artefato(f"manifestos/{execucao}.csv"))
        ex.controle(f"manifesto reduzido de {execucao} reproduzido pelos grupos e pela semente da ordem",
                    manifesto.read_text(encoding="utf-8") == textos[execucao], True, fonte="definição 5 (Ordem)")
        ext = ler_extracao(ex.entrada(pasta / "codes.npz"))
        ex.entrada(pasta / "extract.log")
        meta = ext["meta"]
        esperados = [b_l for b_l in imagens_da_execucao(grupos, p, execucao)]
        ids = [str(ctx.bases[b].ids[linha]) for b, linha in esperados]
        ex.controle(f"extração {execucao}: imagens na ordem do manifesto reduzido", list(ext["image_ids"]) == ids, True,
                    fonte="definição 5")
        ex.controle(f"extração {execucao}: SHA-256 do manifesto reduzido no meta", str(meta.get("manifest_sha256")),
                    comum.sha256_arquivo(manifesto), fonte="definição 5 (Saída)")
        ex.controle(f"C15(c): CODIGO_ID no meta da extração {execucao} = cópia em uso", str(meta.get("codigo_id")),
                    str(ex.codigo_id), fonte="definição 5 (Saída)")
        ex.controle(f"extração {execucao}: impressão digital própria = a do trabalhador desta cópia",
                    str(meta.get("fingerprint")), str(ctx.info["pipelines"][execucao]["impressao_digital"]),
                    fonte="definição 5 (Impressão digital própria)")
        ex.controle(f"extração {execucao}: nenhum registro de leitura ou de infraestrutura",
                    int(np.sum(np.isin(ext["error_kind"], [str(v) for v in p["extracao"]["para_em_error_kind"]]))), 0,
                    fonte="definição 5 (Conferência dos arquivos)")
        exts[execucao] = ext
        if execucao == "pad":
            diagnostico = ler_diagnostico(ex.entrada(pasta / "diagnostico.csv"))
    return exts, diagnostico


def fundir_variantes(ctx: Contexto, grupos: Grupos, exts: Mapping[str, Mapping]) -> tuple[dict, dict]:
    """Definição 8 e controle C12(a): grava e relê o ``codes.npz`` de cada B′ em cada base."""
    ex, p = ctx.ex, ctx.p
    campos_q = list(p["determinismo"]["campos_descritivos"])
    fundidos: dict[str, dict[str, Any]] = {}
    alvos: dict[str, dict[str, np.ndarray]] = {}
    for sistema in p["metricas"]["sistemas_b"]:
        if sistema == SISTEMA_B:
            continue
        execucao = EXECUCAO_DO_SISTEMA[sistema]
        ext = exts[execucao]
        fundidos[sistema], alvos[sistema] = {}, {}
        sha_extracao = comum.sha256_arquivo(pasta_da_execucao(ex, execucao) / "codes.npz")
        posicao = {str(i): n for n, i in enumerate(ext["image_ids"])}
        for b in p["bases"]:
            base = ctx.bases[b]
            linhas_alvo = grupos.por_base[b][f"alvo_{execucao}"]
            n_rec = int(sum(bool(ext["ok"][posicao[str(base.ids[r])]]) for r in linhas_alvo))
            meta = {
                "variante": execucao, "sistema": sistema, "dataset": b, "regra_do_alvo": p["sistemas"][sistema]["alvo"],
                "n_alvo": int(linhas_alvo.size), "n_recuperadas": n_rec, "codes_b_sha256": base.sha256,
                "codes_b": ex._relativo(base.caminho), "extracao_sha256": sha_extracao,
                "impressao_digital_da_variante": ext["meta"].get("fingerprint"), "fingerprint": ext["meta"].get("fingerprint"),
                "codigo_id": ex.codigo_id, "rascunho_por_grupo": grupos.reducao, "limit": None,
                "quality_gates": ext["meta"].get("quality_gates"), "versions": base.codes.meta.get("versions", {}),
                "n_images": len(base), "rotulo": ex.rotulo_completo,
                "nota": "fusão da definição 8 do bloco C15: codes.npz de B com as linhas do alvo trocadas pelo resultado "
                        "da variante; sensibilidade post hoc, nunca toma o lugar de B",
            }
            caminho = ex.caminho_artefato(f"{sistema}/{b}/codes.npz")
            gravar_npz(caminho, fundir_codes(base, ext, linhas_alvo, campos_q, meta))
            ex.anotar_artefato(caminho)
            novo = load_codes(ex.entrada(caminho))
            alvo = grupos.mascara(b, len(base), f"alvo_{execucao}")
            fonte = "definição 8 e controle C12(a)"
            ex.controle(f"C12(a): {sistema}, {b}: campos diferentes de B fora do alvo",
                        diferencas_fora_do_alvo(base, novo, alvo, campos_q), 0, fonte=fonte)
            origem = _txt(novo.extra["origem"])
            ex.controle(f"C12(a): {sistema}, {b}: linhas com origem reextraida = alvo",
                        bool(np.array_equal(origem == "reextraida", alvo)), True, fonte=fonte)
            ex.controle(f"C12(a): {sistema}, {b}: code_shape de B′", str(tuple(novo.code_shape)),
                        str(tuple(base.codes.code_shape)), fonte=fonte)
            ex.controle(f"C12(a): {sistema}, {b}: linhas sem template de B′ fora do alvo = as de B",
                        int(np.sum((~np.asarray(novo.ok, dtype=bool) & ~alvo) != (~base.ok & ~alvo))), 0, fonte=fonte)
            fundidos[sistema][b] = novo
            alvos[sistema][b] = alvo
    return fundidos, alvos


def analisar_variantes(ctx: Contexto, R: dict[str, Any], fundidos: Mapping, alvos: Mapping) -> dict[str, Any]:
    """Definições 10, 11 e 12 para cada B′, com os controles C12 (b e c), C13 e C14.

    DESVIO DA ESPECIFICAÇÃO: o C13 é escrito para o Interval com ``openiris_mc``, que não tem alvo. Aqui ele é
    aplicado a todo par (variante, conjunto) sem nenhum par afetado; com os alvos completos esse é o único caso, e
    num rascunho reduzido há outros. A conferência é a mesma (escores, métricas e bootstrap reject iguais aos de B).
    """
    ex, p = ctx.ex, ctx.p
    metricas = metricas_do_bloco(p)
    sistema_a = str(p["metricas"]["sistema_a"])
    variantes = [s for s in p["metricas"]["sistemas_b"] if s != SISTEMA_B]
    pontos = [str(v) for v in p["pares_recuperados"]["pontos"]]
    recuperados: list[dict] = []
    info_escores: dict[tuple[str, str], dict] = {}
    for j, nome, base, fs in conjuntos_e_folds(ctx):
        if not fs:
            continue
        pares = ex.pares(nome)
        label = np.asarray(pares.label)
        genuino = label == 1
        idx_a, idx_b = np.asarray(pares.idx_a), np.asarray(pares.idx_b)
        individuo, olho, _arquivo = comum.sujeito_e_olho(_txt(pares.image_ids))
        _, classe_img = np.unique(np.char.add(np.char.add(individuo, "/"), olho), return_inverse=True)
        _, individuo_img = np.unique(individuo, return_inverse=True)
        score_b, _ = carregar_escores(ex, fold_fonte_de_b(ctx, nome), SISTEMA_B, nome)
        escores: dict[str, np.ndarray] = {}
        estratos: dict[str, np.ndarray] = {}
        contagens: dict[str, dict] = {}
        for sistema in variantes:
            i_v = int(p["sistemas"][sistema]["indice"])
            rng = comum.gerador(*[int(v) for v in p["escores"]["semente_amostra_controle"]], i_v, j)
            codes_v = fundidos[sistema][base]
            score_v, info = escores_bprime(ex.cfg, p, codes_v, alvos[sistema][base], pares, score_b, rng)
            fonte = "definição 10 e controle C12"
            ex.controle(f"C12(b): {sistema}, {nome}: pares afetados com escore em B", info["afetados_com_escore_em_b"], 0,
                        fonte=fonte)
            ex.controle(f"C12(c): {sistema}, {nome}: pares não afetados da amostra ({info['amostra_nao_afetados']}) com "
                        "escore recalculado diferente do publicado", info["amostra_diferente_do_publicado"], 0, fonte=fonte)
            ex.controle(f"definição 12: {sistema}, {nome}: pares com escore em B e sem escore em B′",
                        int(np.sum(~np.isnan(score_b) & np.isnan(score_v))), 0, fonte="definição 12")
            nan = np.isnan(score_v)
            meta = {
                "system": sistema, "pairset": nome, "dataset": base,
                "score_convention": "similaridade = 1 - distância de Hamming normalizada (open-iris); NaN = sem template",
                "probe": "idx_a", "gallery": "idx_b", "matcher": info["matcher"], "n_pairs": int(score_v.size),
                "n_genuine": int(genuino.sum()), "n_impostor": int((~genuino).sum()), "n_nan": int(nan.sum()),
                "n_nan_genuine": int((nan & genuino).sum()), "n_nan_impostor": int((nan & ~genuino).sum()),
                "n_images": info["n_images"], "n_images_without_template": info["n_images_without_template"],
                "n_images_missing_from_codes": 0, "codes_complete": True, "codes_file": ex._relativo(codes_v.path),
                "codes_sha256": comum.sha256_arquivo(codes_v.path), "codes_fingerprint": codes_v.meta.get("fingerprint"),
                "pairs_sha256": layout.file_sha256(layout.pairs_path(ex.cfg, nome)),
                "recalculo": "só os pares afetados (definição 10); os demais são o escore publicado de B",
                "n_pares_afetados": info["n_afetados"], "escore_de_b": ex._relativo(
                    layout.scores_path(ex.cfg, fold_fonte_de_b(ctx, nome), SISTEMA_B, nome)),
                "chunk": info["chunk"], "block": info["block"], "threads": info["threads"],
                "codigo_id": ex.codigo_id, "rotulo": ex.rotulo_completo, "created_at": common.now_iso(),
            }
            caminho = caminho_escores_bprime(ex, p, sistema, nome)
            baseline_score.save_scores(caminho, score_v, meta)
            ex.anotar_artefato(caminho)
            lido, _ = common.load_scores(ex.entrada(caminho))  # os escores do bloco são lidos de volta do disco
            ex.controle(f"{sistema}, {nome}: escores gravados relidos bit a bit", iguais_bit_a_bit(lido, score_v), True,
                        fonte="dependências da base comum")
            if info["n_afetados"] == 0:
                ex.controle(f"C13: {sistema}, {nome}: sem pares afetados, escores de B′ idênticos aos de B",
                            iguais_bit_a_bit(lido, score_b), True, fonte="controle C13")
            linhas = pares.align(codes_v.image_ids)
            R["falhas"][(nome, sistema)] = falhas_do_conjunto(np.asarray(codes_v.ok, dtype=bool)[linhas], lido, label)
            escores[sistema] = lido
            info_escores[(nome, sistema)] = info
            estratos[sistema] = estrato_dos_pares(score_b, lido)
            contagens[sistema] = contagens_por_estrato(estratos[sistema], genuino, classe_img, individuo_img, idx_a, idx_b)
            del score_v
        for k in fs:
            score_a, _ = carregar_escores(ex, k, sistema_a, nome)
            semente, mult, _modo = semente_e_multiplicidades(p, base, k, pares)
            ev_a = R["a"][(nome, k)]
            ref = R["sistemas"][(nome, k)][SISTEMA_B]
            for sistema in variantes:
                res = analisar_sistema(score_a, escores[sistema], pares, p, metricas, semente, mult)
                controle_c14(ctx, sistema, nome, k, res, metricas)
                if info_escores[(nome, sistema)]["n_afetados"] == 0:
                    for politica in ("reject", "omit"):
                        for m in metricas:
                            ex.controle(f"C13: {sistema}, {nome}, fold {k}, {politica}, {m}: métrica de B′ = a de B",
                                        common.metric_value(res["ev"], politica, m),
                                        common.metric_value(ref["ev"], politica, m), tolerancia=0.0, fonte="controle C13")
                    for m in metricas:
                        e_v, e_b = res["boot"]["reject"].diff[m], ref["boot"]["reject"].diff[m]
                        for campo in ("estimate", "ci_low", "ci_high"):
                            ex.controle(f"C13: {sistema}, {nome}, fold {k}, {m}: bootstrap reject de A − B′, {campo} = o de A − B",
                                        getattr(e_v, campo), getattr(e_b, campo), tolerancia=0.0, fonte="controle C13")
                R["sistemas"][(nome, k)][sistema] = res
                # definição 12: B′ na curva omit dele; A na própria curva (reject = omit, C17)
                lim_v = limiares_do_sistema(res["ev"], str(p["pares_recuperados"]["curva_do_limiar"]["bprime"]), pontos)
                lim_a = limiares_do_sistema(ev_a, "reject", pontos)
                if base == "thousand" or k == fs[0]:
                    recuperados += linhas_pares_recuperados(
                        sistema, k if base == "thousand" else TODOS, nome, sistema, "omit", lim_v, escores[sistema],
                        genuino, estratos[sistema], contagens[sistema], (0, 1))
                recuperados += linhas_pares_recuperados(sistema, k, nome, sistema_a, "propria", lim_a, score_a, genuino,
                                                        estratos[sistema], contagens[sistema], (0, 1, 2))
            del score_a, mult
            gc.collect()
        del score_b, pares, escores, estratos
        gc.collect()
    R["agregados_v"] = {s: agregados_do_sistema(ctx, R, s) for s in variantes}
    R["pares_recuperados"] = recuperados + agregar_pares_recuperados(recuperados, p)
    R["info_escores"] = info_escores
    return R


# =============================================================================
# Tabelas de saída (definição 11) e textos da leitura prevista
# =============================================================================

# DESVIO DA ESPECIFICAÇÃO (lacunas de forma, sem mudar nenhuma definição): além das colunas listadas na seção
# "Saídas", (1) todo CSV leva por último a coluna ``rotulo`` (regra 3 do plano); (2) ``determinismo.csv`` leva
# ``em_alvo``, para que as linhas das imagens-alvo de mc e noqa, que não entram em nenhuma condição, sejam
# reconhecíveis; (3) ``metricas.csv`` leva ``sistema_b``, porque A nos pares em comum tem um valor para cada sistema B
# considerado; (4) ``bootstrap.csv`` traz B′ − B como linhas do grupo ``bprime_menos_b``, só com a estimativa
# pontual, e chama de ``joint_common`` a leitura de pares em comum do Interval e do Lamp, que o E1 não calculou;
# (5) as tabelas do diagnóstico têm a categoria ``sem_mascara`` (e ``vazia`` na classe parada), para que as contagens
# fechem, e o grupo ``so_piloto`` marca as imagens de P com template fora de S, que não entram nas tabelas;
# (6) ``pares_recuperados.csv`` usa ``fold = media`` na média das taxas de A entre os folds (Interval e Lamp) e
# ``pairset = thousand_test`` na soma dos folds do Thousand.
COLUNAS = {
    "alvos": ["sistema", "base", "image_id", "linha", "indice_quadro", "error_type_b", "error_stage_b", "error_kind_b",
              "error_b", "ok_bprime", "error_type_bprime", "error_stage_bprime", "error_kind_bprime", "classe_parada",
              "r_estrela"],
    "determinismo": ["execucao", "base", "image_id", "em_F", "em_P", "em_S_T", "em_S_I", "em_S_L", "em_F_alg", "em_alvo",
                     "ok_igual", "erro_igual", "codigos_iguais", "identica"],
    "determinismo_resumo": ["execucao", "grupo", "base", "n_imagens", "n_identicas", "n_diferentes"],
    "diagnostico_contagens": ["base", "grupo", "tabela", "classe", "categoria", "n_imagens"],
    "diagnostico_razoes": ["base", "grupo", "classe", "n_imagens", "q1", "mediana", "q3"],
    "diagnostico_por_quadro": ["indice_quadro", "classe_parada", "n_imagens"],
    "recuperacao": ["sistema", "base", "n_imagens", "falhas_b", "n_alvo", "n_recuperadas", "n_falham_de_novo",
                    "falhas_bprime", "fte_b", "fte_bprime"],
    "recuperacao_motivos": ["sistema", "base", "error_type", "error_stage", "error_kind", "n_imagens"],
    "recuperacao_por_quadro": ["sistema", "indice_quadro", "n_imagens", "falhas_b", "n_alvo", "n_recuperadas",
                               "falhas_bprime"],
    "recuperacao_por_razao": ["base", "faixa_r_estrela", "classe_parada", "n_alvo", "n_recuperadas"],
    "falhas_por_conjunto": ["sistema", "fold", "pairset", "n_images", "n_images_without_template", "rate",
                            "n_genuine_not_compared", "n_impostor_not_compared", "rate_genuine_not_compared",
                            "rate_impostor_not_compared"],
    "metricas": ["sistema", "leitura", "fold", "pairset", "metric", "value", "threshold", "cruzamento", "n_genuine",
                 "n_impostor", "n_genuine_not_compared", "n_impostor_not_compared", "parcela_fnmr_impossivel", "sistema_b"],
    "bootstrap": ["scope", "dataset", "analysis", "nan_policy", "group", "metric", "estimate", "ci_low", "ci_high",
                  "ci_level", "std_error", "boot_mean", "n_boot", "n_valid", "bootstrap_seed", "n_subjects", "sistema_b",
                  "leitura"],
    "pares_recuperados": ["sistema_b", "fold", "pairset", "sistema_avaliado", "curva_do_limiar", "ponto", "limiar", "lado",
                          "estrato", "n_pares", "n_erros", "taxa", "n_olhos", "n_individuos"],
}


def colunas_diagnostico_contornos(p: Mapping) -> list[str]:
    cab = ["base", "image_id", "grupo", "em_P", "indice_quadro", "ok_b", "error_b", "mascara_disponivel",
           "mascara_altura", "mascara_largura", "classe_parada", "iris_vazia", "r_estrela"]
    for c in classes_do_diagnostico(p):
        cab += [f"{campo}_{c}" for campo in ("n_topo", "n_filtrado", "area1", "area2", "razao21", "pixels",
                                             "sem_hierarquia", "veredito")]
    return cab


def tabelas_de_metricas(ctx: Contexto, R: Mapping[str, Any]) -> dict[str, list[dict]]:
    """Linhas de ``metricas.csv``, ``bootstrap.csv`` e ``falhas_por_conjunto.csv`` (definições 9 e 11)."""
    p = ctx.p
    metricas = metricas_do_bloco(p)
    sistema_a = str(p["metricas"]["sistema_a"])
    sistemas = [str(s) for s in p["metricas"]["sistemas_b"]]
    linhas_m, linhas_b, linhas_f = [], [], []
    for (nome, k), por_sistema in R["sistemas"].items():
        base = layout.pairset_dataset(nome)
        ev_a = R["a"][(nome, k)]
        linhas_m += linhas_metricas(sistema_a, "", "reject", k, nome, ev_a, "reject", metricas)
        linhas_m += linhas_metricas(sistema_a, "", "omit", k, nome, ev_a, "omit", metricas)
        for s in sistemas:
            if s not in por_sistema:
                continue
            res = por_sistema[s]
            linhas_m += linhas_metricas(s, s, "reject", k, nome, res["ev"], "reject", metricas)
            linhas_m += linhas_metricas(s, s, "comum", k, nome, res["ev_comum_b"], "omit", metricas)
            linhas_m += linhas_metricas(sistema_a, s, "comum", k, nome, res["ev_comum_a"], "omit", metricas)
            linhas_m += linhas_metricas(s, s, "omit", k, nome, res["ev"], "omit", metricas)
            for leitura, politica in (("reject", "reject"), ("comum", "omit")):
                linhas_b += linhas_de_estimativa(layout.rep_tag(k), base, nome_da_analise(base, leitura), politica,
                                                 res["boot"][leitura], R["sementes"][(nome, k)],
                                                 R["n_individuos"][(nome, k)], s, leitura)
                if s != SISTEMA_B:
                    ref = por_sistema[SISTEMA_B]["boot"][leitura]
                    for m in metricas:
                        linhas_b.append({
                            "scope": layout.rep_tag(k), "dataset": base, "analysis": nome_da_analise(base, leitura),
                            "nan_policy": politica, "group": "bprime_menos_b", "metric": m,
                            "estimate": ref.diff[m].estimate - res["boot"][leitura].diff[m].estimate,
                            "sistema_b": s, "leitura": leitura})
            linhas_f.append({"sistema": s, "fold": k, "pairset": nome, **R["falhas"][(nome, s)]})
    for s in sistemas:
        agregados = R["agregados"] if s == SISTEMA_B else (R.get("agregados_v") or {}).get(s, {})
        for (base, leitura), ag in agregados.items():
            politica = "reject" if leitura == "reject" else "omit"
            linhas_b += linhas_de_estimativa(AGREGADO, base, nome_da_analise(base, leitura), politica, ag, None, None, s,
                                             leitura)
            if s != SISTEMA_B:
                ref = R["agregados"][(base, leitura)]
                for m in metricas:
                    linhas_b.append({
                        "scope": AGREGADO, "dataset": base, "analysis": nome_da_analise(base, leitura),
                        "nan_policy": politica, "group": "bprime_menos_b", "metric": m,
                        "estimate": ref.groups["diff"][m].estimate - ag.groups["diff"][m].estimate,
                        "sistema_b": s, "leitura": leitura})
    return {"metricas": linhas_m, "bootstrap": linhas_b, "falhas_por_conjunto": linhas_f}


def _pct(x: Any, casas: int = 2) -> str:
    return ND if not _finito(x) else common.fmt_pct(float(x), casas) + "%"


def _pp(x: Any, casas: int = 2, com_mais: bool = True) -> str:
    """Diferença em pontos percentuais, com vírgula decimal; ``−`` nos negativos e, na estimativa, ``+`` nos positivos."""
    if not _finito(x):
        return ND
    v = 100.0 * float(x)
    texto = common.fmt_num(abs(v), casas)
    if not texto.strip("0,"):
        return texto
    return ("−" if v < 0 else ("+" if com_mais else "")) + texto


def _ic_pct(est: Any) -> str:
    return f"[{common.fmt_pct(est.ci_low)}; {common.fmt_pct(est.ci_high)}]"


def _ic_pp(est: Any) -> str:
    return f"[{_pp(est.ci_low, com_mais=False)}; {_pp(est.ci_high, com_mais=False)}]"


def _n(x: Any) -> str:
    return common.fmt_int(x)


def _quantos(n: int, singular: str, plural: str) -> str:
    return f"{_n(n)} {singular if int(n) == 1 else plural}"


def _taxa_contagem(n: int, d: int) -> str:
    return f"{_n(n)} de {_n(d)}" + (f" ({_pct(n / d)})" if d else "")


def posicao_zero(est: Any) -> str:
    """Leitura prevista 4: posição do intervalo em relação a zero."""
    if not (_finito(est.ci_low) and _finito(est.ci_high)):
        return "intervalo indisponível"
    if est.ci_high < 0:
        return "o intervalo fica inteiramente abaixo de zero"
    if est.ci_low > 0:
        return "o intervalo fica inteiramente acima de zero"
    return "o intervalo contém zero"


def posicao_margem(est: Any, margem_pp: float) -> str:
    """Leitura prevista 4: posição em relação à margem de referência, só para o EER e só no agregado."""
    m = float(margem_pp) / 100.0
    rotulo = f"{common.fmt_num(margem_pp, 0)} p.p."
    if est.ci_high < m:
        texto = f"e inteiramente abaixo de {rotulo}"
    elif est.ci_low > m:
        texto = f"e fica inteiramente acima de {rotulo}"
    else:
        texto = f"e contém {rotulo}"
    return f"{texto} {FRASE_MARGEM}"


def conferir_palavras(texto: str, proibidas: Sequence[str], isentas: Sequence[str] = ()) -> None:
    """Leitura prevista (palavras proibidas): recusa o texto do bloco se alguma aparecer como palavra inteira.

    As frases fixas que a própria especificação manda escrever ("baseline confirmatório", "não é teste de não
    inferioridade") são retiradas antes da conferência.
    """
    limpo = texto
    for frase in isentas:
        limpo = limpo.replace(frase, " ")
    achadas = [w for w in proibidas if re.search(r"(?<!\w)" + re.escape(str(w)) + r"(?!\w)", limpo, flags=re.IGNORECASE)]
    if achadas:
        raise comum.ErroComplementar(f"o relatório contém palavras proibidas pela especificação: {achadas}")


def linhas_do_protocolo(ex: comum.Execucao) -> str:
    """Onde a seção 13 do protocolo declara o determinismo, na versão lida (registrada com SHA-256 na procedência).

    DESVIO DA ESPECIFICAÇÃO: a leitura prevista 2 cita "linhas 1399 a 1401" do protocolo; depois de a seção 19 entrar,
    o trecho está noutras linhas. O relatório procura o trecho no protocolo lido e cita a linha atual; se não o
    achar, cita só a seção 13.
    """
    caminho = Path(ex.cfg.project_root) / "docs" / "protocolo.md"
    if not caminho.is_file():
        return "seção 13"
    texto = ex.entrada(caminho).read_text(encoding="utf-8").splitlines()
    for n, linha in enumerate(texto, start=1):
        if TRECHO_DETERMINISMO_DO_PROTOCOLO in linha:
            return f"linhas {n} a {n + 2} da versão lida"
    return "seção 13"


def texto_determinismo(ctx: Contexto, linhas: Sequence[Mapping], exts: Mapping[str, Mapping], cond: Mapping[str, Any],
                       campos_q: Sequence[str]) -> tuple[str, list[str]]:
    """Leitura prevista 2: desfecho (i), (ii) ou (iii) e as frases correspondentes."""
    pad = [l for l in linhas if l["execucao"] == "pad"]
    n_p = sum(l["em_P"] for l in pad)
    frases: list[str] = []
    fora = len(cond["divergentes_a"]) + len(cond["divergentes_b"])
    if fora or not cond["extracoes_completas"]:
        desfecho = "iii"
        if fora:
            frases.append(f"{_quantos(fora, 'imagem difere', 'imagens diferem')}; a premissa de que cada variante só muda as imagens-alvo não se "
                          "sustenta, e a declaração de determinismo da seção 13 do protocolo fica contrariada; as "
                          "tabelas de B′ não foram calculadas.")
        else:
            frases.append("As execuções `mc` e `noqa` não foram concluídas; as tabelas de B′ não foram calculadas.")
    else:
        w = int(exts["pad"]["meta"].get("workers", 0))
        processos = "1 processo" if w == 1 else f"{w} processos"

        def fora_do_alvo(execucao: str) -> str:
            sel = [l for l in linhas if l["execucao"] == execucao]
            return (f"{_n(sum(l['em_S_T'] + l['em_S_I'] + l['em_S_L'] for l in sel))} + "
                    f"{_n(sum(l['em_F_alg'] for l in sel))}")

        n_s = sum(l["em_S_T"] + l["em_S_I"] + l["em_S_L"] for l in pad)
        resto = f"{fora_do_alvo('mc')} imagens de `mc` e {fora_do_alvo('noqa')} de `noqa` fora do alvo"
        if not cond["divergentes_do_piloto"]:
            desfecho = "i"
            frases.append(
                f"A reextração em processo novo, com {processos} e ordem embaralhada, reproduziu bit a bit o template "
                f"ou a falha, com a mesma mensagem, das {_n(len(pad))} imagens distintas de `pad` (as "
                f"{_n(sum(l['em_F'] for l in pad))} falhas, as {_n(n_s)} imagens com template sorteadas e as {_n(n_p)} do "
                f"bloco do piloto, das quais {_n(sum(1 for l in pad if l['em_P'] and l['em_F']))} também são falhas), e "
                f"das {resto}.")
        else:
            desfecho = "ii"
            frases.append(
                f"{_n(len(cond['divergentes_do_piloto']))} das {_n(n_p)} imagens do bloco do piloto diferem (lista em "
                "`determinismo.csv`); os templates confirmatórios dessas imagens não são os que o código congelado de "
                f"16/11 produz, ao contrário do que a seção 13 do protocolo ({linhas_do_protocolo(ctx.ex)}) declara; "
                "`codes.npz` não é alterado e o fato vai ao autor como ameaça (VAL-11).")
            frases.append(f"Fora do bloco do piloto, a reextração com {processos} e ordem embaralhada reproduziu bit a "
                          f"bit as {_n(len(pad) - n_p)} imagens restantes de `pad`, e as {resto}.")
    maiores = []
    for campo in campos_q:
        valores = [l[f"dif_{campo}"] for l in linhas if not l["em_alvo"]]
        if any(v == "nan_divergente" for v in valores):
            maiores.append(f"{campo}: nan_divergente")
        elif valores and max(valores) > 0:
            maiores.append(f"{campo}: {max(valores)!r}")
    if maiores:
        frases.append("Diferenças nos campos de qualidade (não entram no critério), pelo maior valor de dif_<campo> fora "
                      "do alvo: " + "; ".join(maiores) + ".")
    else:
        frases.append("Nos campos de qualidade, fora do alvo, todas as diferenças dif_<campo> são zero.")
    if not cond["conferencia_diagnostico"]:
        frases.append(f"A conferência do diagnóstico (definição 7) falhou em {_n(len(cond['violacoes_do_diagnostico']))} "
                      "pontos: o diagnóstico não reproduz o nó, e as tabelas de B′ não foram calculadas.")
    return desfecho, frases


def texto_diagnostico(ctx: Contexto, tab: Mapping[str, list[dict]]) -> list[str]:
    """Leitura prevista 1: o parágrafo do diagnóstico de contornos, só com contagens."""
    p = ctx.p
    classes = classes_do_diagnostico(p)
    msg = p["diagnostico"]["mensagens"]
    ve = [l for l in tab["contornos"] if l["grupo"] == "VE"]
    contagem = [l for l in ve if l["error_b"] == msg["contagem"]]
    por_base = ", ".join(f"{_n(sum(1 for l in contagem if l['base'] == b))} no {NOME_BASE[b]}" for b in p["bases"]
                         if any(l["base"] == b for l in contagem))
    parada = {c: sum(1 for l in contagem if l["classe_parada"] == c) for c in classes}
    varias = sum(1 for l in contagem if sum(1 for c in classes if (_inteiro(l[f"n_filtrado_{c}"]) or 0) >= 2) > 1)
    frases = [
        f"Nas {_n(len(contagem))} imagens com a falha de contagem de contornos ({por_base or 'nenhuma base'}), o nó parou "
        f"no globo ocular em {_n(parada.get('globo', 0))}, na íris em {_n(parada.get('iris', 0))} e na pupila em "
        f"{_n(parada.get('pupila', 0))}; em {_n(varias)} delas, mais de uma classe tem dois ou mais polígonos depois do "
        "filtro de 3%."
    ]
    for c in classes:
        valores = [_real(l[f"razao21_{c}"]) for l in contagem if (_inteiro(l[f"n_filtrado_{c}"]) or 0) >= 2]
        if valores:
            mediana = float(np.percentile(np.asarray(valores), 50, method=str(p["diagnostico"]["metodo_quantil"])))
            frases.append(f"Nas imagens com dois ou mais polígonos na classe {NOME_CLASSE.get(c, c)}, a mediana da razão "
                          f"entre o segundo e o primeiro polígono é {common.fmt_num(mediana, 3)} ({_n(len(valores))} "
                          "imagens).")
        else:
            frases.append(f"Nenhuma dessas imagens tem dois ou mais polígonos na classe {NOME_CLASSE.get(c, c)}.")
    raster = sum(1 for l in ve if l["classe_parada"] == "raster")
    sem_h = sum(1 for l in ve if l["classe_parada"] in classes and _inteiro(l[f"sem_hierarquia_{l['classe_parada']}"]) == 1)
    frases.append(f"Em contagem à parte: {_n(raster)} imagens com a verificação do raster (íris vazia) e {_n(sem_h)} sem "
                  "hierarquia de contornos. A distribuição por índice de quadro está em `diagnostico_por_quadro.csv`.")
    frases.append(FRASE_CAUSA)
    return frases


def texto_recuperacao(ctx: Contexto, rec: Mapping[str, list[dict]]) -> dict[str, list[str]]:
    """Leitura prevista 3: recuperação de cada variante."""
    p = ctx.p
    saida: dict[str, list[str]] = {}
    linhas = {(l["sistema"], l["base"]): l for l in rec["recuperacao"]}
    for sistema in p["metricas"]["sistemas_b"]:
        if sistema == SISTEMA_B:
            continue
        n_alvo = sum(linhas[(sistema, b)]["n_alvo"] for b in p["bases"])
        n_rec = sum(linhas[(sistema, b)]["n_recuperadas"] for b in p["bases"])
        motivos = [m for m in rec["motivos"] if m["sistema"] == sistema]
        frases: list[str] = []
        if sistema == "openiris_mc":
            if n_rec == 0:
                frases.append(f"A troca do filtro não produziu template em nenhuma das {_n(n_alvo)} imagens; as tabelas "
                              "de B′ de maior contorno repetem as de B.")
            else:
                partes = ", ".join(f"{_n(linhas[(sistema, b)]['n_recuperadas'])} de {_n(linhas[(sistema, b)]['n_alvo'])} no "
                                   f"{NOME_BASE[b]}" for b in p["bases"] if linhas[(sistema, b)]["n_alvo"])
                na_vet = sum(m["n_imagens"] for m in motivos if m["error_stage"] == "vectorization")
                depois = sum(m["n_imagens"] for m in motivos if m["error_stage"] != "vectorization")
                th = linhas[(sistema, "thousand")]
                frases.append(
                    f"A variante de maior contorno produziu template em {_n(n_rec)} das {_n(n_alvo)} imagens "
                    f"({_pct(n_rec / n_alvo)}; {partes}); das que continuam sem template, {_n(na_vet)} falham de novo na "
                    f"vetorização e {_n(depois)} em nós posteriores. A FTE do Thousand passa de {_pct(th['fte_b'])} em B "
                    f"para {_pct(th['fte_bprime'])} em B′.")
            celulas = [f"{str(r['faixa_r_estrela']).replace('.', ',')}, classe parada "
                       f"{NOME_CLASSE.get(r['classe_parada'], r['classe_parada'] or 'vazia')}, {NOME_BASE[r['base']]}: "
                       f"{_taxa_contagem(r['n_recuperadas'], r['n_alvo'])}" for r in rec["por_razao"]]
            if celulas:
                frases.append("Recuperadas por faixa de r_estrela e por classe parada: " + "; ".join(celulas) + ".")
        else:
            def parte(b: str) -> str:
                return f"{_n(linhas[(sistema, b)]['n_recuperadas'])} das {_n(linhas[(sistema, b)]['n_alvo'])}"

            algoritmo = sum(m["n_imagens"] for m in motivos if m["error_kind"] == "algoritmo")
            outras = sum(m["n_imagens"] for m in motivos if m["error_kind"] != "algoritmo")
            frases.append(
                f"Com os validadores desligados, {parte('lamp')} imagens rejeitadas por validador no Lamp passam a ter "
                f"template ({parte('thousand')} no Thousand e {parte('interval')} no Interval); das demais, "
                f"{_n(algoritmo)} falham em nós de algoritmo" + (f" e {_n(outras)} com outra origem." if outras else "."))
        frases.append(FRASE_FINAL)
        saida[sistema] = frases
    return saida


def _faixa_de_parcelas(valores: Sequence[Any]) -> str:
    finitos = [float(v) for v in valores if _finito(v)]
    if not finitos:
        return ND
    if math.isclose(min(finitos), max(finitos), rel_tol=0, abs_tol=5e-6):
        return _pct(finitos[0], 1)
    return f"de {_pct(min(finitos), 1)} a {_pct(max(finitos), 1)}"


def numeros_de_bprime(ctx: Contexto, R: Mapping[str, Any], base: str, sistema: str) -> dict[str, Any]:
    """Números agregados de uma base e variante para a leitura prevista 4 (EER; as FNMR vão na tabela)."""
    chaves = [c for c in R["sistemas"] if layout.pairset_dataset(c[0]) == base and sistema in R["sistemas"][c]]
    ag_v, ag_b = R["agregados_v"][sistema], R["agregados"]

    def media_omit(s: str) -> float:
        return float(np.mean([common.metric_value(R["sistemas"][c][s]["ev"], "omit", "eer") for c in chaves]))

    def parcelas(s: str) -> list[Any]:
        return [impossible_comparison_share(R["sistemas"][c][s]["ev"], "reject")["share_of_fnmr"] for c in chaves]

    return {
        "reject": {"b_v": ag_v[(base, "reject")].groups["b"]["eer"], "b_b": ag_b[(base, "reject")].groups["b"]["eer"],
                   "d_v": ag_v[(base, "reject")].groups["diff"]["eer"], "d_b": ag_b[(base, "reject")].groups["diff"]["eer"]},
        "comum": {"b_v": ag_v[(base, "comum")].groups["b"]["eer"], "b_b": ag_b[(base, "comum")].groups["b"]["eer"],
                  "d_v": ag_v[(base, "comum")].groups["diff"]["eer"], "d_b": ag_b[(base, "comum")].groups["diff"]["eer"]},
        "omit": {"b_v": media_omit(sistema), "b_b": media_omit(SISTEMA_B)},
        "parcela_v": _faixa_de_parcelas(parcelas(sistema)), "parcela_b": _faixa_de_parcelas(parcelas(SISTEMA_B)),
        "n_folds": len(chaves),
    }


# ADENDO 8 (20/11/2026, antes da execução oficial): na leitura de pares em comum, o número rotulado B′ − B é
# (A − B) − (A − B′), como a definição 11 manda, mas A é medido em dois conjuntos de pares diferentes (B′ compara mais
# pares que B). O número não muda; o relatório passa a dizer o que ele é, na frase e na legenda da tabela.
NOTA_BPRIME_COMUM = ("calculado como (A − B) − (A − B′), com A medido em cada conjunto de pares em comum; como os dois "
                     "conjuntos não são o mesmo, este número não é a diferença entre os dois EER desta frase")
LEGENDA_BPRIME_COMUM = ("na leitura de pares em comum, B′ − B é (A − B) − (A − B′) com A medido em conjuntos de pares "
                        "diferentes, e não a diferença entre os EER de B′ e de B")


def texto_bprime(ctx: Contexto, R: Mapping[str, Any], base: str, sistema: str) -> list[str]:
    """Leitura prevista 4 (e 6, no Lamp sem validadores): B′ e A − B′ numa base, na ordem reject, comum, omit."""
    n = numeros_de_bprime(ctx, R, base, sistema)
    margem = float(ctx.p["metricas"]["margem_de_referencia_pp"])
    rej, com, omit = n["reject"], n["comum"], n["omit"]
    d1, d2, d3, d4 = rej["d_b"].estimate, rej["d_v"].estimate, com["d_v"].estimate, com["d_b"].estimate
    registro_comum = "registrado" if base == "thousand" else "calculado neste bloco, não registrado"
    frases = [
        f"Com reject, o EER de B′ foi {_pct(rej['b_v'].estimate)} {_ic_pct(rej['b_v'])} (B: {_pct(rej['b_b'].estimate)}), e "
        f"A − B′ = {_pp(d2)} p.p. {_ic_pp(rej['d_v'])} (A − B registrado: {_pp(d1)} {_ic_pp(rej['d_b'])}); B′ − B = "
        f"{_pp(d1 - d2)} p.p.; a parcela da FNMR de B′ no ponto de EER que vem de comparações impossíveis é "
        f"{n['parcela_v']} (B: {n['parcela_b']}). Para A − B′ com reject, {posicao_zero(rej['d_v'])} "
        f"{posicao_margem(rej['d_v'], margem)}.",
    ]
    condicionais = []
    if _finito(d2) and _finito(d1) and _finito(d4) and not (min(d1, d4) <= d2 <= max(d1, d4)):
        condicionais.append("fora da faixa entre as duas leituras de B")
    if _finito(d2) and _finito(d1) and d1 * d2 < 0:
        condicionais.append("com sinal oposto ao da leitura registrada")
    if condicionais:
        frases.append("A estimativa de A − B′ com reject fica " + " e ".join(condicionais) + ".")
    frases.append(
        f"Nos pares em comum, o EER de B′ foi {_pct(com['b_v'].estimate)} {_ic_pct(com['b_v'])} (B: "
        f"{_pct(com['b_b'].estimate)}), e A − B′ = {_pp(d3)} p.p. {_ic_pp(com['d_v'])} (A − B: {_pp(d4)} "
        f"{_ic_pp(com['d_b'])}, {registro_comum}); B′ − B = {_pp(d4 - d3)} p.p. ({NOTA_BPRIME_COMUM}). Para A − B′ nos "
        f"pares em comum, "
        f"{posicao_zero(com['d_v'])} {posicao_margem(com['d_v'], margem)}.")
    frases.append(f"Com omit, o EER de B′ foi {_pct(omit['b_v'])} (B: {_pct(omit['b_b'])}), sem intervalo, como no E1.")
    sem = [(leitura, *folds_sem_cruzamento(R, base, sistema, leitura)) for leitura in ("reject", "comum", "omit")]
    if any(k for _, k, _ in sem):
        frases.append("Sem cruzamento das curvas de B′ em " + "; ".join(
            f"{k} de {n} folds com {'pares em comum' if leitura == 'comum' else leitura}" for leitura, k, n in sem if k)
            + ": nesses folds o valor do EER é a FNMR no menor limiar.")
    frases.append(
        f"Os quatro números lado a lado: A − B registrado com reject, {_pp(d1)} p.p.; A − B′ com reject, {_pp(d2)} p.p.; "
        f"A − B′ nos pares em comum, {_pp(d3)} p.p.; A − B nos pares em comum, {_pp(d4)} p.p. ({registro_comum}).")
    if base == "lamp" and sistema == "openiris_noqa":
        frases.append(FRASE_LAMP)
    frases.append(FRASE_FINAL)
    return frases


def _linha_recuperados(R: Mapping[str, Any], sistema: str, base: str, avaliado: str, ponto: str, estrato: str,
                       sistema_a: str) -> Mapping[str, Any] | None:
    if base == "thousand":
        fold = TODOS
    else:
        fold = MEDIA if avaliado == sistema_a else TODOS
    for l in R["pares_recuperados"]:
        if (l["sistema_b"] == sistema and l["fold"] == fold and base_do_conjunto(l["pairset"]) == base
                and l["sistema_avaliado"] == avaliado and l["ponto"] == ponto and l["estrato"] == estrato):
            return l
    return None


def texto_pares_recuperados(ctx: Contexto, R: Mapping[str, Any], base: str, sistema: str) -> list[str]:
    """Leitura prevista 5: os pares recuperados de uma base e variante (contagens exatas, sem intervalo)."""
    sistema_a = str(ctx.p["metricas"]["sistema_a"])
    ponto_fmr = [str(v) for v in ctx.p["pares_recuperados"]["pontos"] if str(v) != "eer"][0]
    alvo_fmr = _pct(float(ponto_fmr.split("=", 1)[1]), 1)

    def linha(avaliado: str, ponto: str, estrato: str) -> Mapping[str, Any]:
        achada = _linha_recuperados(R, sistema, base, avaliado, ponto, estrato, sistema_a)
        return achada or {"n_pares": 0, "n_erros": None, "taxa": None, "n_olhos": 0, "n_individuos": 0}

    def taxa(l: Mapping[str, Any]) -> str:
        if l.get("n_erros") is not None:
            return f"{_pct(l['taxa'])} ({_n(l['n_erros'])} de {_n(l['n_pares'])})" if l["n_pares"] else "sem pares"
        return _pct(l.get("taxa"))

    def contraste(um: Mapping[str, Any], zero: Mapping[str, Any]) -> str:
        if not (_finito(um.get("taxa")) and _finito(zero.get("taxa"))):
            return "diferença indisponível"
        texto = f"diferença de {_pp(um['taxa'] - zero['taxa'])} p.p."
        if zero["taxa"] > 0:
            texto += f" e razão de {common.fmt_num(um['taxa'] / zero['taxa'], 2)}"
        return texto

    g1, g0 = linha(sistema, "eer", "G1"), linha(sistema, "eer", "G0")
    if not g1["n_pares"]:
        return [f"Não há pares genuínos recuperados nesta base com esta variante (G1 tem 0 pares; G0 tem "
                f"{_n(g0['n_pares'])}).", FRASE_G1, FRASE_FINAL]
    q1, q0 = linha(sistema, ponto_fmr, "G1"), linha(sistema, ponto_fmr, "G0")
    a1, a0 = linha(sistema_a, "eer", "G1"), linha(sistema_a, "eer", "G0")
    b1, b0 = linha(sistema_a, ponto_fmr, "G1"), linha(sistema_a, ponto_fmr, "G0")
    i1, i0 = linha(sistema, "eer", "I1"), linha(sistema, "eer", "I0")
    j1, j0 = linha(sistema, ponto_fmr, "I1"), linha(sistema, ponto_fmr, "I0")
    frases = [
        f"Nos {_n(g1['n_pares'])} pares genuínos recuperados ({_quantos(g1['n_olhos'], 'olho', 'olhos')}, "
        f"{_quantos(g1['n_individuos'], 'indivíduo', 'indivíduos')}), a FNMR de B′ no seu limiar de EER (curva de B′ nos pares que ele compara) foi {taxa(g1)}, contra "
        f"{taxa(g0)} nos pares que B já comparava; no limiar de FMR = {alvo_fmr}, foi {taxa(q1)} contra {taxa(q0)}. Nos "
        f"mesmos estratos, A teve {taxa(a1)} e {taxa(a0)} no seu limiar de EER, e {taxa(b1)} e {taxa(b0)} no de FMR = "
        f"{alvo_fmr}.",
        f"FNMR de B′, G1 contra G0: {contraste(g1, g0)} no limiar de EER e {contraste(q1, q0)} no de FMR = {alvo_fmr}.",
        f"FMR de B′ nos {_n(i1['n_pares'])} pares impostores recuperados (I1) contra os {_n(i0['n_pares'])} que B já "
        f"comparava (I0): {taxa(i1)} contra {taxa(i0)} no limiar de EER ({contraste(i1, i0)}) e {taxa(j1)} contra "
        f"{taxa(j0)} no de FMR = {alvo_fmr} ({contraste(j1, j0)}).",
        FRASE_G1, FRASE_FINAL,
    ]
    return frases


def folds_sem_cruzamento(R: Mapping[str, Any], base: str, sistema: str, leitura: str) -> tuple[int, int]:
    """``(folds sem cruzamento das curvas, folds)`` do sistema B considerado numa base e leitura (seção 8.2)."""
    chaves = [c for c in R["sistemas"] if layout.pairset_dataset(c[0]) == base and sistema in R["sistemas"][c]]
    sem = 0
    for c in chaves:
        res = R["sistemas"][c][sistema]
        resumo = res["ev_comum_b"]["policies"]["omit"] if leitura == "comum" else res["ev"]["policies"][leitura]
        sem += int(not resumo.get("crossing"))
    return sem, len(chaves)


def marca_sem_cruzamento(R: Mapping[str, Any], base: str, sistema: str, leitura: str) -> str:
    sem, n = folds_sem_cruzamento(R, base, sistema, leitura)
    return f" (sem cruzamento em {sem} de {n} folds)" if sem else ""


def tabela_resumo_metricas(ctx: Contexto, R: Mapping[str, Any]) -> tuple[list[str], list[list[str]]]:
    """EER agregado (média dos folds) de A, de B e de cada B′ por base e leitura, com o intervalo onde ele existe."""
    p = ctx.p
    sistemas = [str(s) for s in p["metricas"]["sistemas_b"]]
    linhas = []
    for base in p["bases"]:
        chaves = [c for c in R["sistemas"] if layout.pairset_dataset(c[0]) == base]
        for s in sistemas:
            agregados = R["agregados"] if s == SISTEMA_B else R["agregados_v"][s]
            for leitura in ("reject", "comum", "omit"):
                if leitura == "omit":
                    b = _pct(float(np.mean([common.metric_value(R["sistemas"][c][s]["ev"], "omit", "eer") for c in chaves])))
                    a = _pct(float(np.mean([common.metric_value(R["a"][c], "omit", "eer") for c in chaves])))
                    linhas.append([NOME_BASE[base], NOME_SISTEMA[s], leitura,
                                   b + " (sem IC)" + marca_sem_cruzamento(R, base, s, "omit"), a + " (sem IC)"])
                else:
                    eb, ea = agregados[(base, leitura)].groups["b"]["eer"], agregados[(base, leitura)].groups["a"]["eer"]
                    nome = "pares em comum" if leitura == "comum" else leitura
                    linhas.append([NOME_BASE[base], NOME_SISTEMA[s], nome,
                                   f"{_pct(eb.estimate)} {_ic_pct(eb)}" + marca_sem_cruzamento(R, base, s, leitura),
                                   f"{_pct(ea.estimate)} {_ic_pct(ea)}"])
    return ["Base", "Sistema B considerado", "Leitura", "EER do sistema B considerado [L; U]", "EER de A [L; U]"], linhas


def tabela_resumo_diferencas(ctx: Contexto, R: Mapping[str, Any]) -> tuple[list[str], list[list[str]]]:
    """A − B e A − B′ no agregado, para o EER e as duas FNMR, nas leituras com IC, e B′ − B (pontual)."""
    p = ctx.p
    metricas = metricas_do_bloco(p)
    linhas = []
    for base in p["bases"]:
        for s in [str(v) for v in p["metricas"]["sistemas_b"]]:
            agregados = R["agregados"] if s == SISTEMA_B else R["agregados_v"][s]
            for leitura in ("reject", "comum"):
                for m in metricas:
                    d = agregados[(base, leitura)].groups["diff"][m]
                    ref = R["agregados"][(base, leitura)].groups["diff"][m]
                    linhas.append([
                        NOME_BASE[base], f"A − {NOME_SISTEMA[s]}", "pares em comum" if leitura == "comum" else leitura,
                        common.metric_label(m), f"{_pp(d.estimate)} {_ic_pp(d)}", posicao_zero(d),
                        "—" if s == SISTEMA_B else _pp(ref.estimate - d.estimate),
                    ])
    return (["Base", "Diferença", "Leitura", "Métrica", "Estimativa em p.p. [L; U]", "Posição do intervalo",
             "B′ − B em p.p. (pontual)"], linhas)


def figura_fte(ex: ExecucaoEtapa, rec: Mapping[str, list[dict]]) -> Path | None:
    """``fte_por_quadro.png``: FTE por índice de quadro no Thousand, para B e as duas variantes."""
    por_quadro = rec["por_quadro"]
    if not por_quadro:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sistemas = sorted({l["sistema"] for l in por_quadro})
    quadros = sorted({l["indice_quadro"] for l in por_quadro})
    celula = {(l["sistema"], l["indice_quadro"]): l for l in por_quadro}
    series = [("B (open-iris 1.11.2 padrão)", [100.0 * celula[(sistemas[0], q)]["falhas_b"] / celula[(sistemas[0], q)]["n_imagens"]
                                               for q in quadros])]
    for s in sistemas:
        series.append((NOME_SISTEMA.get(s, s), [100.0 * celula[(s, q)]["falhas_bprime"] / celula[(s, q)]["n_imagens"]
                                                for q in quadros]))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    largura = 0.8 / len(series)
    for i, (nome, valores) in enumerate(series):
        ax.bar(np.asarray(quadros) + (i - (len(series) - 1) / 2) * largura, valores, width=largura, label=nome)
    ax.set_xticks(quadros)
    ax.set_xlabel("índice de quadro")
    ax.set_ylabel("FTE (%)")
    ax.legend()
    ax.set_title(ex.legenda("FTE por índice de quadro no Thousand: B e as duas variantes"), fontsize=7, wrap=True)
    caminho = ex.figura(fig, "fte_por_quadro.png")
    plt.close(fig)
    return caminho


def montar_relatorio(ctx: Contexto, d: Mapping[str, Any]) -> str:
    """Corpo do relatório, na ordem da leitura prevista; todo parágrafo de resultado de B′ termina com a frase final."""
    ex, p = ctx.ex, ctx.p
    out: list[str] = []

    def paragrafo(*frases: str) -> None:
        out.extend([" ".join(f for f in frases if f), ""])

    def tabela(cab: Sequence[str], linhas: Sequence[Sequence[Any]], legenda: str) -> None:
        if linhas:
            out.append(ex.tabela_md(cab, linhas, legenda, alinhamento=["l"] * len(cab)))

    paragrafo(f"**{str(p['rotulo_adicional']).capitalize()}.** B é o open-iris 1.11.2 padrão, com os `codes.npz` e os "
              "escores já gravados; B′ é B com uma das duas variantes fixadas antes de qualquer escore delas; A é a CNN "
              "sem segmentação. Nenhum arquivo de B foi regravado, nenhum teste de hipótese foi criado e nenhuma decisão "
              "do E1 muda. Taxas em porcentagem com duas casas; diferenças em pontos percentuais (p.p.); intervalos de "
              "95% escritos [L; U]; a ordem das leituras é sempre reject, pares em comum e omit.")
    out += ["## 1. O que rodou", ""]
    for execucao in EXECUCOES:
        if execucao in d["exts"]:
            meta = d["exts"][execucao]["meta"]
            codigo = f"CODIGO_ID da extração `{meta['codigo_id']}`" if meta.get("codigo_id") else "sem cópia congelada"
            out.append(f"- Execução `{execucao}`: {_n(len(d['exts'][execucao]['image_ids']))} imagens, "
                       f"{meta.get('workers')} processo(s) com 1 thread ONNX, impressão digital própria "
                       f"`{meta.get('fingerprint')}`, {codigo}.")
        else:
            out.append(f"- Execução `{execucao}`: não rodou.")
    g = d["grupos"]
    out.append(f"- Grupos: F = {_n(g.total('F'))} falhas de B; P = {_n(g.total('P'))} imagens do bloco do piloto; S = "
               f"{_n(g.total('S'))} imagens com template sorteadas; alvo de maior contorno = {_n(g.total('alvo_mc'))}; alvo "
               f"sem validadores = {_n(g.total('alvo_noqa'))}; F_alg = {_n(g.total('F_alg_mc'))} (mc) e "
               f"{_n(g.total('F_alg_noqa'))} (noqa).")
    if g.reducao:
        out.append(f"- **Rascunho reduzido:** cada alvo, cada F_alg, S e P ficaram com as {g.reducao} primeiras imagens "
                   "(opção `--rascunho-por-grupo`). Os números abaixo servem só para conferir o caminho; não são os da "
                   "definição 5.")
    out.append(f"- Folds analisados: {', '.join(comum.rotulo_fold(k) for k in ctx.folds)}"
               + ("." if ctx.folds_completos else " (parcial: os agregados abaixo não são os dos cinco folds)."))
    controles = resumo_dos_controles(ctx)
    out.append(f"- Controles de regressão: {_n(controles['n_conferencias'])} conferências, "
               f"{_n(controles['n_reprovadas'])} reprovadas (controles {', '.join(controles['controles_rodados'])}; "
               f"{_n(controles['n_conferencias_de_entrada'])} são conferências de entrada sem número na especificação)."
               + (f" Não conferidos: {'; '.join(controles['controles_nao_conferidos'])}." if controles["controles_nao_conferidos"] else ""))
    out.append("")

    out += ["## 2. Determinismo da extração (definição 6)", ""]
    paragrafo(*d["frases_determinismo"])
    tabela(["Execução", "Grupo", "Imagens", "Idênticas", "Diferentes"],
           [[l["execucao"], l["grupo"], _n(l["n_imagens"]), _n(l["n_identicas"]), _n(l["n_diferentes"])]
            for l in d["resumo_determinismo"] if l["base"] == TODOS],
           "Determinismo: imagens idênticas ao registro de B por execução e grupo (uma imagem de P ∩ F conta nos dois)")

    out += ["## 3. Diagnóstico de contornos (definição 7)", ""]
    paragrafo(*d["frases_diagnostico"])
    cont = d["tabelas_diagnostico"]["contagens"]
    categorias = [c for c in dict.fromkeys(l["categoria"] for l in cont if l["tabela"] == "classe_parada")]
    linhas_parada = []
    for b in p["bases"]:
        for grupo in dict.fromkeys(l["grupo"] for l in cont):
            sel = {l["categoria"]: l["n_imagens"] for l in cont
                   if l["tabela"] == "classe_parada" and l["base"] == b and l["grupo"] == grupo}
            if sum(sel.values()):
                linhas_parada.append([NOME_BASE[b], grupo, *[_n(sel.get(c, 0)) for c in categorias]])
    tabela(["Base", "Grupo (registro de B)", *categorias], linhas_parada,
           "Diagnóstico: imagens por classe em que o nó de vetorização parou")
    comb = [c for c in dict.fromkeys(l["categoria"] for l in cont if l["tabela"] == "combinacao")]
    linhas_comb = []
    for b in p["bases"]:
        sel = {l["categoria"]: l["n_imagens"] for l in cont
               if l["tabela"] == "combinacao" and l["base"] == b and l["grupo"] == "VE"}
        if sum(sel.values()):
            linhas_comb.append([NOME_BASE[b], *[_n(sel.get(c, 0)) for c in comb]])
    tabela(["Base", *comb], linhas_comb,
           "Diagnóstico, grupo VE: imagens por combinação de classes sem hierarquia ou com número de polígonos filtrados "
           "diferente de 1")
    tabela(["Base", "Grupo", "Classe", "Imagens", "Q1", "Mediana", "Q3"],
           [[NOME_BASE[l["base"]], l["grupo"], NOME_CLASSE.get(l["classe"], l["classe"]), _n(l["n_imagens"]),
             common.fmt_num(l["q1"], 3), common.fmt_num(l["mediana"], 3), common.fmt_num(l["q3"], 3)]
            for l in d["tabelas_diagnostico"]["razoes"] if l["n_imagens"]],
           "Diagnóstico: razão entre a segunda e a primeira área, nas imagens com dois ou mais polígonos filtrados na classe")

    if not d.get("bprime"):
        out += ["## 4. B′", ""]
        paragrafo("As condições para seguir (definições 6 e 7) não foram todas satisfeitas: a fusão não foi feita e "
                  "nenhum número de B′ foi calculado.")
    else:
        R, rec = d["R"], d["recuperacao"]
        out += ["## 4. Recuperação e falha residual (definição 9)", ""]
        for sistema, frases in d["frases_recuperacao"].items():
            paragrafo(f"**{NOME_SISTEMA[sistema]} (`{sistema}`).**", *frases)
        tabela(["Sistema", "Base", "Imagens", "Falhas de B", "Alvo", "Recuperadas", "Falham de novo", "Falhas de B′",
                "FTE de B", "FTE de B′"],
               [[NOME_SISTEMA[l["sistema"]], NOME_BASE[l["base"]], _n(l["n_imagens"]), _n(l["falhas_b"]), _n(l["n_alvo"]),
                 _n(l["n_recuperadas"]), _n(l["n_falham_de_novo"]), _n(l["falhas_bprime"]), _pct(l["fte_b"]),
                 _pct(l["fte_bprime"])] for l in rec["recuperacao"]],
               "Recuperação: imagens do alvo com template na variante e FTE (falhas / imagens da base)")
        tabela(["Sistema", "Base", "Tipo do erro", "Nó", "Origem", "Imagens"],
               [[NOME_SISTEMA[l["sistema"]], NOME_BASE[l["base"]], l["error_type"], l["error_stage"], l["error_kind"],
                 _n(l["n_imagens"])] for l in rec["motivos"]],
               "Imagens do alvo que falham de novo, por motivo")

        out += ["## 5. B′ e A − B′ nas três leituras (definição 11)", ""]
        paragrafo("Lembretes de leitura: " + " ".join(LEMBRETES),
                  "O limiar das FNMR em FMR fixa é o conservador, recalibrado no próprio conjunto avaliado. No Thousand o "
                  "agregado é a média dos folds com bootstrap estratificado por fold; no Interval e no Lamp, a média "
                  "entre os folds (A muda com o fold; B e B′ não) com as multiplicidades conjuntas do E1. O intervalo é "
                  "condicional aos cinco modelos de A e à extração, e não inclui a variação entre treinos. São 2 "
                  "variantes × 3 bases × 3 métricas × 2 leituras com intervalo; não há correção de multiplicidade porque "
                  "não há teste, e nenhuma célula é escolhida como a leitura de B′.")
        for base in p["bases"]:
            for sistema in d["variantes"]:
                paragrafo(f"**{NOME_BASE[base]}, {NOME_SISTEMA[sistema]} (`{sistema}`).**", *texto_bprime(ctx, R, base, sistema))
        cab, linhas = tabela_resumo_metricas(ctx, R)
        tabela(cab, linhas, "EER agregado por base, sistema e leitura (por fold em `metricas.csv`)")
        cab, linhas = tabela_resumo_diferencas(ctx, R)
        tabela(cab, linhas, "Diferenças agregadas A − B e A − B′, com a posição do intervalo em relação a zero, e B′ − B "
                            f"(por fold em `bootstrap.csv`); {LEGENDA_BPRIME_COMUM}")

        out += ["## 6. Pares recuperados (definição 12)", ""]
        for base in p["bases"]:
            for sistema in d["variantes"]:
                paragrafo(f"**{NOME_BASE[base]}, {NOME_SISTEMA[sistema]} (`{sistema}`).**",
                          *texto_pares_recuperados(ctx, R, base, sistema))
        sistema_a = str(p["metricas"]["sistema_a"])
        linhas_pr = []
        for l in R["pares_recuperados"]:
            base = base_do_conjunto(l["pairset"])
            agregado = l["fold"] == TODOS or (l["fold"] == MEDIA and l["sistema_avaliado"] == sistema_a)
            if agregado and l["estrato"] in ("G0", "G1", "I0", "I1") and l["n_pares"]:
                linhas_pr.append([NOME_BASE[base], NOME_SISTEMA[l["sistema_b"]], NOME_SISTEMA.get(l["sistema_avaliado"], l["sistema_avaliado"]),
                                  l["ponto"], l["estrato"], _n(l["n_pares"]),
                                  _n(l["n_erros"]) if l["n_erros"] is not None else "média dos folds", _pct(l["taxa"]),
                                  _n(l["n_olhos"]), _n(l["n_individuos"])])
        ordem_bases = [NOME_BASE[b] for b in p["bases"]]
        linhas_pr.sort(key=lambda l: (ordem_bases.index(l[0]), l[1], l[2], l[3], l[4]))
        tabela(["Base", "Variante", "Sistema avaliado", "Ponto", "Estrato", "Pares", "Erros", "Taxa", "Olhos", "Indivíduos"],
               linhas_pr, "Pares recuperados: taxas por estrato nos limiares da própria curva de cada sistema "
                          "(Thousand: soma dos folds; Interval e Lamp: B′ uma vez e A pela média das taxas dos folds)")

    out += ["## Arquivos", ""]
    out.append("Tabelas completas nos CSV desta pasta (frações de 0 a 1, com precisão total; folds com índices de 0 a 4): "
               + ", ".join(f"`{n}`" for n in d["arquivos"]) + ". Os códigos fundidos e os escores de B′ ficam na pasta de "
               "artefatos do bloco; nenhuma imagem e nenhuma máscara foi gravada ou exibida.")
    corpo = "\n".join(out)
    conferir_palavras(corpo, [str(w) for w in p["relatorio"]["palavras_proibidas"]],
                      (*FRASES_ISENTAS, str(p["rotulo_adicional"]), str(p["rotulo_adicional"]).capitalize()))
    return corpo


def etapa_analisar(ctx: Contexto) -> dict[str, Any]:
    """Etapa ``analisar``: controles, condições das definições 6 e 7, fusão, C12 e C13, métricas, tabelas e relatório."""
    ex, p = ctx.ex, ctx.p
    campos_q = list(p["determinismo"]["campos_descritivos"])
    controles_sobre_b(ctx, com_c17=True)
    R = conferir_publicados(ctx)

    copia = ex.caminho_artefato(str(p["etapas"]["extrair"]["copia_procedencia_para"]))
    if not copia.is_file():
        raise comum.ErroComplementar(f"procedência da extração não encontrada ({copia}): rode --etapa extrair antes")
    procedencia = json.loads(ex.entrada(copia).read_text(encoding="utf-8"))
    resumo_extrair = procedencia.get("resumo") or {}
    reducao = resumo_extrair.get("rascunho_por_grupo")
    ex.controle("procedência de extrair concluída", bool(procedencia.get("concluida")), True, fonte=ex._relativo(copia))
    ex.controle("C15(c): extrair e analisar da mesma cópia (CODIGO_ID da procedência de extrair)",
                str(procedencia.get("codigo_id")), str(ex.codigo_id), fonte=ex._relativo(copia))
    if ex.oficial:
        ex.controle("procedência de extrair oficial e sem redução de rascunho",
                    bool(procedencia.get("oficial")) and not reducao, True, fonte=ex._relativo(copia))
    grupos = grupos_da_execucao(ctx, reducao)
    exts, diagnostico = ler_extracoes(ctx, grupos)
    if "pad" not in exts:
        raise comum.ErroComplementar("a execução pad não foi concluída: rode --etapa extrair antes")

    linhas_det: list[dict] = []
    for execucao, ext in exts.items():
        linhas_det += linhas_determinismo(execucao, ext, ctx.bases, grupos, campos_q)
    violacoes = conferir_diagnostico(diagnostico, exts["pad"], p)
    cond = {
        "divergentes_a": divergentes(linhas_det, "a"), "divergentes_b": divergentes(linhas_det, "b"),
        "divergentes_do_piloto": divergentes(linhas_det, "piloto"), "violacoes_do_diagnostico": violacoes,
        "extracoes_completas": all(e in exts for e in EXECUCOES),
    }
    cond["determinismo_a"] = not cond["divergentes_a"]
    cond["determinismo_b"] = cond["extracoes_completas"] and not cond["divergentes_b"]
    cond["conferencia_diagnostico"] = not violacoes
    seguir = cond["determinismo_a"] and cond["determinismo_b"] and cond["conferencia_diagnostico"]
    resumo_det = resumo_determinismo(linhas_det, campos_q, list(p["bases"]))
    tab_diag = tabelas_diagnostico(diagnostico, ctx.bases, grupos, p)
    desfecho, frases_det = texto_determinismo(ctx, linhas_det, exts, cond, campos_q)

    arquivos: list[str] = []

    def gravar(nome: str, linhas: Sequence[Mapping], colunas: Sequence[str]) -> None:
        ex.tabela(nome, linhas, colunas)
        arquivos.append(nome)

    gravar("determinismo.csv", linhas_det, [*COLUNAS["determinismo"], *[f"dif_{c}" for c in campos_q]])
    gravar("determinismo_resumo.csv", resumo_det, [*COLUNAS["determinismo_resumo"], *[f"dif_max_{c}" for c in campos_q]])
    gravar("diagnostico_contornos.csv", tab_diag["contornos"], colunas_diagnostico_contornos(p))
    gravar("diagnostico_contagens.csv", tab_diag["contagens"], COLUNAS["diagnostico_contagens"])
    gravar("diagnostico_razoes.csv", tab_diag["razoes"], COLUNAS["diagnostico_razoes"])
    gravar("diagnostico_por_quadro.csv", tab_diag["por_quadro"], COLUNAS["diagnostico_por_quadro"])

    dados: dict[str, Any] = {
        "exts": exts, "grupos": grupos, "frases_determinismo": frases_det, "resumo_determinismo": resumo_det,
        "frases_diagnostico": texto_diagnostico(ctx, tab_diag), "tabelas_diagnostico": tab_diag, "bprime": False,
        "arquivos": arquivos,
    }
    resumo: dict[str, Any] = {
        "etapa": "analisar", "oficial": ex.oficial, "folds": list(ctx.folds), "folds_completos": ctx.folds_completos,
        "rascunho_por_grupo": reducao,
        "condicoes": {k: cond[k] for k in ("determinismo_a", "determinismo_b", "conferencia_diagnostico",
                                           "extracoes_completas")},
        "bloco_do_piloto_identico": not cond["divergentes_do_piloto"],
        "desfecho_do_determinismo": desfecho,
        "divergentes": {"a": cond["divergentes_a"], "b": cond["divergentes_b"], "piloto": cond["divergentes_do_piloto"]},
        "violacoes_do_diagnostico": violacoes[:200],
        "execucoes": {e: {"n_imagens": int(len(x["image_ids"])), "workers": x["meta"].get("workers"),
                          "impressao_digital": x["meta"].get("fingerprint"), "codigo_id": x["meta"].get("codigo_id"),
                          "segundos": x["meta"].get("wall_seconds_this_run")} for e, x in exts.items()},
        "grupos": grupos.contagens(),
        "hashes_do_trabalhador": (ctx.info or {}).get("hashes"),
        "numeros_de_bprime_calculados": False,
        "decisao_confirmatoria_inalterada": True,
    }

    if seguir:
        fundidos, alvos = fundir_variantes(ctx, grupos, exts)
        diag_por_id = {str(l["image_id"]): l for l in diagnostico}
        rec = tabelas_recuperacao(p, ctx.bases, fundidos, alvos, diag_por_id)
        R = analisar_variantes(ctx, R, fundidos, alvos)
        tabelas = tabelas_de_metricas(ctx, R)
        variantes = [s for s in p["metricas"]["sistemas_b"] if s != SISTEMA_B]
        gravar("alvos.csv", rec["alvos"], COLUNAS["alvos"])
        gravar("recuperacao.csv", rec["recuperacao"], COLUNAS["recuperacao"])
        gravar("recuperacao_motivos.csv", rec["motivos"], COLUNAS["recuperacao_motivos"])
        gravar("recuperacao_por_quadro.csv", rec["por_quadro"], COLUNAS["recuperacao_por_quadro"])
        gravar("recuperacao_por_razao.csv", rec["por_razao"], COLUNAS["recuperacao_por_razao"])
        gravar("falhas_por_conjunto.csv", tabelas["falhas_por_conjunto"], COLUNAS["falhas_por_conjunto"])
        gravar("metricas.csv", tabelas["metricas"], COLUNAS["metricas"])
        gravar("bootstrap.csv", tabelas["bootstrap"], COLUNAS["bootstrap"])
        gravar("pares_recuperados.csv", R["pares_recuperados"], COLUNAS["pares_recuperados"])
        if figura_fte(ex, rec) is not None:
            arquivos.append("fte_por_quadro.png")
        dados.update(bprime=True, R=R, recuperacao=rec, frases_recuperacao=texto_recuperacao(ctx, rec), variantes=variantes)
        principais: dict[str, Any] = {}
        for base in p["bases"]:
            principais[base] = {}
            for sistema in variantes:
                n = numeros_de_bprime(ctx, R, base, sistema)
                principais[base][sistema] = {
                    leitura: {"eer_bprime": n[leitura]["b_v"].estimate, "eer_bprime_ic": [n[leitura]["b_v"].ci_low, n[leitura]["b_v"].ci_high],
                              "eer_b": n[leitura]["b_b"].estimate, "a_menos_bprime": n[leitura]["d_v"].estimate,
                              "a_menos_bprime_ic": [n[leitura]["d_v"].ci_low, n[leitura]["d_v"].ci_high],
                              "a_menos_b": n[leitura]["d_b"].estimate,
                              "a_menos_b_ic": [n[leitura]["d_b"].ci_low, n[leitura]["d_b"].ci_high],
                              "bprime_menos_b": n[leitura]["d_b"].estimate - n[leitura]["d_v"].estimate}
                    for leitura in ("reject", "comum")}
                principais[base][sistema]["omit"] = {"eer_bprime": n["omit"]["b_v"], "eer_b": n["omit"]["b_b"]}
        resumo.update(numeros_de_bprime_calculados=True, recuperacao=rec["recuperacao"], principais=principais,
                      escores_recalculados={f"{nome}|{s}": {k: v for k, v in info.items() if k != "matcher"}
                                            for (nome, s), info in R["info_escores"].items()})
    else:
        log.error("condições para seguir NÃO satisfeitas (%s): a fusão não foi feita e nenhum número de B′ foi calculado",
                  resumo["condicoes"])

    resumo["controles"] = resumo_dos_controles(ctx)
    corpo = montar_relatorio(ctx, dados)
    arquivos_finais = [*arquivos, "resumo.json", "relatorio.md", "PROCEDENCIA.json"]
    ex.json("resumo.json", {**resumo, "saidas": arquivos_finais})
    ex.relatorio(f"C15 — open-iris: diagnóstico das falhas, determinismo e variantes de sensibilidade; "
                 f"{p['rotulo_adicional']}", corpo)
    ex.finalizar({k: resumo[k] for k in ("etapa", "folds", "folds_completos", "rascunho_por_grupo", "condicoes",
                                         "bloco_do_piloto_identico", "desfecho_do_determinismo",
                                         "numeros_de_bprime_calculados", "controles", "decisao_confirmatoria_inalterada")})
    return resumo


# =============================================================================
# Linha de comando
# =============================================================================

def criar_parser():
    # DESVIO DA ESPECIFICAÇÃO: as opções --rascunho-por-grupo, --workers e --rascunho-sem-espera-de-carga (e --folds
    # na etapa analisar) não estão na especificação. Existem só para o ensaio de rascunho em poucas imagens, são
    # recusadas sem --rascunho e ficam registradas na procedência; a execução oficial roda como a definição 5 fixa.
    parser = comum.criar_parser(MODULO, DESCRICAO)
    parser.add_argument("--etapa", required=True, choices=ETAPAS,
                        help="controles (só confere), extrair (roda o open-iris) ou analisar (fusão, métricas e relatório)")
    parser.add_argument("--rascunho-por-grupo", type=int, default=None,
                        help="SÓ COM --rascunho, na etapa extrair: mantém as N primeiras imagens de cada alvo, de cada "
                             "F_alg, de S e de P (para provar o caminho em poucas imagens)")
    parser.add_argument("--workers", type=int, default=None,
                        help="SÓ COM --rascunho: processos da extração (a execução oficial usa extracao.workers)")
    parser.add_argument("--rascunho-sem-espera-de-carga", action="store_true",
                        help="SÓ COM --rascunho: registra as condições da máquina, mas não espera por elas")
    return parser


@cli_errors
def main(argv: list[str] | None = None) -> int:
    args = criar_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    p = comum.carregar_parametros(cfg, MODULO)
    if args.rascunho is None and (args.folds or args.rascunho_por_grupo is not None or args.workers is not None
                                  or args.rascunho_sem_espera_de_carga):
        raise comum.ErroComplementar("--folds, --rascunho-por-grupo, --workers e --rascunho-sem-espera-de-carga só valem "
                                     "com --rascunho: a execução oficial do C15 roda como a especificação fixa")
    if args.etapa != "extrair" and (args.rascunho_por_grupo is not None or args.workers is not None
                                    or args.rascunho_sem_espera_de_carga):
        raise comum.ErroComplementar("--rascunho-por-grupo, --workers e --rascunho-sem-espera-de-carga são da etapa extrair "
                                     "(a etapa analisar lê a redução na procedência da extração)")
    todos = layout.folds(cfg)
    folds = comum.folds_pedidos(cfg, args.folds)
    ex = ExecucaoEtapa(cfg, p, args.rascunho, args.etapa)
    bases = carregar_bases(ex, p)
    ctx = Contexto(ex=ex, p=p, bases=bases, grupos=definir_grupos(bases, p), folds=sorted(folds),
                   folds_completos=sorted(folds) == sorted(todos))
    if args.etapa == "controles":
        etapa_controles(ctx)
    elif args.etapa == "extrair":
        etapa_extrair(ctx, args.rascunho_por_grupo, args.workers, bool(args.rascunho_sem_espera_de_carga))
    else:
        etapa_analisar(ctx)
    print(f"saída: {ex.dir_saida}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
