"""X02 — reextração da geometria da íris com o open-iris, com controle bit a bit contra a extração registrada.

**EXTENSÃO, post hoc.** A especificação, que este módulo implementa sem mudar nenhuma definição, é
``docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md`` (parte X02: seções 4.2, 4.3, 4.11, 5.1, 6.3
e 7.2); o plano é ``docs/registros/extensao_a1_20261120/PLANO.md`` e os parâmetros ficam na seção ``x02_geometria`` de
``configs/extensao_a1.yaml``. É um plano de análise fixado em cópia local com hash antes dos escores novos, sem
registro externo. Nada aqui é confirmatório e nenhum resultado registrado muda.

Três etapas (``--etapa``):

* ``piloto``: 50 imagens (as 16 linhas de canário de cada base e as 2 primeiras falhas de vetorização do Thousand),
  com 1 processo, numa subpasta própria. Mede tempo, tamanho e memória e decide os três critérios da seção 4.2.4.
* ``extrair``: Thousand, Interval e Lamp, nessa ordem, em blocos de 200 imagens, com 2 processos, cada base numa
  invocação nova do trabalhador (``x02_geometria_trabalhador.py``, em ``.venv-openiris``). O trabalhador faz o
  controle bit a bit (CG1) ao fim de cada bloco e para na primeira divergência. Só parte com o piloto aprovado.
* ``conferir``: recalcula os controles CG1 e CG2 a partir dos blocos, monta o índice de cada base, roda os controles
  CG3 a CG7 e as conferências numéricas da seção 4.3 e grava as tabelas e o relatório.

O módulo:

* não abre, não exibe e não grava imagem: só o trabalhador lê ``data/raw``, pelo ``rel_path`` do manifesto, e as
  máscaras e a íris normalizada que ele grava ficam como matrizes na pasta de artefatos do bloco;
* nunca baixa nada (o modelo de segmentação vem só do cache local);
* não regrava nenhum arquivo registrado (``artifacts/full/openiris``, ``artifacts/full/e1``, ``results/full``) e só
  escreve em ``results/a1/x02_geometria/`` e em ``artifacts/full/a1/x02_geometria/`` (ou na pasta de rascunho);
* não cria teste de hipótese e não muda nenhuma decisão do E1.

Execução oficial (cópia congelada, na tomada, sozinha na máquina)::

    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh execucoes/<cópia> \\
        -m irisauth.experiments.a1.x02_geometria --config configs/a1.yaml --etapa piloto
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh execucoes/<cópia> \\
        -m irisauth.experiments.a1.x02_geometria --config configs/a1.yaml --etapa extrair --bases thousand interval lamp
    caffeinate -i -m -s nice -n 10 scripts/run_frozen.sh execucoes/<cópia> \\
        -m irisauth.experiments.a1.x02_geometria --config configs/a1.yaml --etapa conferir

Rascunho (não é resultado; as opções ``--rascunho-*`` e ``--workers`` só valem com ``--rascunho``)::

    nice -n 10 .venv/bin/python -m irisauth.experiments.a1.x02_geometria --config configs/a1.yaml \\
        --rascunho <pasta> --etapa extrair --rascunho-por-base 4 --workers 1 --rascunho-sem-recusa-de-maquina
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.baseline.codes import openiris_python
from irisauth.config import cli_errors, load_config, setup_logging
from irisauth.data import layout
from irisauth.data.preprocess import cache_paths, canary_rows
from irisauth.experiments import common
from irisauth.experiments.a1 import base
from irisauth.experiments.a1 import x02_geometria_trabalhador as trab

log = logging.getLogger("irisauth.experiments.a1.x02_geometria")

BLOCO = "x02_geometria"
ESPECIFICACAO = "docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md"
DESCRICAO = "X02: reextração da geometria da íris com o open-iris, com controle bit a bit contra a extração registrada"
ETAPAS = ("piloto", "extrair", "conferir")
TRABALHADOR = "x02_geometria_trabalhador.py"
NOME_BASE = {"thousand": "Thousand", "interval": "Interval", "lamp": "Lamp"}
POR_EXTENSO = {1: "uma", 2: "duas", 3: "três"}
#: marcas da seção 4.3, na ordem da tabela; as quatro primeiras entram no limite LP1
MARCAS = ("raio_fora", "centro_fora", "razao_fora", "pupila_fora", "centros_distantes", "iris_pouco_visivel",
          "geometria_recusada")
MARCAS_DO_LP1 = MARCAS[:4]
GRANDEZAS = ("raio", "cx_sobre_largura", "cy_sobre_altura", "razao_pupila_iris", "fracao_visivel")
DESCRICAO_DOS_CONTROLES = {
    "CG3": "toda imagem com template tem geometria e íris normalizada",
    "CG4": "a caixa calculada pelo open-iris é igual ao mínimo e ao máximo do polígono da íris",
    "CG5": "a razão pupila/íris recalculada dos polígonos é igual à gravada na extração registrada",
    "CG6": "a união das máscaras de cílios e de reflexo é idêntica à máscara de ruído do open-iris",
}
FRASE_DOMINIO = ("A marca `iris_pouco_visivel` usa 0,25, o mesmo número que o open-iris exige da máscara do código "
                 "(4.096 de 16.384 bits); o domínio é outro (pixels da imagem, e não bits do código).")
FRASE_TEMPOS = "Os tempos do X02 incluem a gravação da geometria e não são medida de latência."
NAO_PERMITE = (
    "Que a geometria está certa. Ninguém abriu imagem; as conferências são numéricas, e uma geometria errada e "
    "plausível passa por elas.",
    "Que a extração do open-iris é determinística em outra máquina, com outras versões ou com mais de uma thread "
    "ONNX.",
    "Qualquer coisa sobre as imagens em que o open-iris não chega à geometria.",
    "Nenhum resultado deste bloco altera a decisão do E1 nem qualquer regra das seções 1 a 18 do protocolo. Nada "
    "aqui é teste de hipótese.",
)
#: seção 7.1 da especificação: expressões que o texto deste bloco não usa
PROIBIDAS = (r"não inferior", r"não inferioridade", r"\bH0\b", r"hipótese rejeitada", r"\bconfirma\b",
             r"\bconfirmam\b", r"\brobust[oa]s?\b", r"como esperado", r"\bmelhora\b", r"\bpiora\b", r"pré-registr")

COLUNAS = {
    "controle_bit_a_bit.csv": ["base", "linha", "image_id", "bloco", "no_bloco_do_piloto", "ok_registrado", "ok_novo",
                               "ok_igual", "iris_codes_iguais", "mask_codes_iguais", "identica", "erro_tipo_igual",
                               "erro_no_igual", "qualidade_igual"],
    "controle_resumo.csv": ["base", "grupo", "n_imagens", "n_identicas", "n_diferentes", "n_erro_no_diferente",
                            "n_qualidade_diferente"],
    "contagens.csv": ["base", "imagens", "com_template", "com_geometria", "com_geometria_esperado", "com_normalizada",
                      "com_normalizada_esperado", "geometria_invalida", "com_geometria_sem_template",
                      "das_quais_recusa_de_validador", "das_quais_geometria_recusada", "geometria_recusada_esperado"],
    "geometria_por_imagem.csv": ["base", "image_id", "tem_geometria", "tem_normalizada", "ok", "no_de_parada",
                                 "tipo_de_parada", "largura", "altura", "x_min", "y_min", "x_max", "y_max", "cx", "cy",
                                 "raio", "iris_x", "iris_y", "pupil_x", "pupil_y", "orientacao", "razao_pupila_iris",
                                 "fracao_visivel", *MARCAS],
    "geometria_distribuicao.csv": ["base", "grandeza", "n", "minimo", "p0_1", "p1", "p5", "mediana", "p95", "p99",
                                   "p99_9", "maximo"],
    "plausibilidade.csv": ["base", "limite", "valor", "faixa", "atendido", "n_com_geometria",
                           *[f"n_{m}" for m in MARCAS]],
    "tempos.csv": ["base", "imagens", "processos", "segundos", "imagens_por_segundo", "ms_por_imagem_pipeline",
                   "imagens_registrada", "processos_registrada", "segundos_registrada",
                   "imagens_por_segundo_registrada", "ms_por_imagem_pipeline_registrada"],
    "auditoria_sugerida.csv": ["base", "linha", "image_id", "motivo"],
}


def _txt(a: Any) -> np.ndarray:
    return np.asarray(a).astype(str)


def _n(x: Any) -> str:
    """Inteiro com ponto de milhar."""
    return f"{int(x):,}".replace(",", ".")


def _dec(x: Any, casas: int = 2) -> str:
    return common.MISSING if x is None or not math.isfinite(float(x)) else f"{float(x):.{casas}f}".replace(".", ",")


def _pct(x: Any, casas: int = 2) -> str:
    return common.MISSING if x is None or not math.isfinite(float(x)) else _dec(100.0 * float(x), casas) + "%"


def _quantos(n: int, singular: str, plural: str) -> str:
    return f"{_n(n)} {singular if int(n) == 1 else plural}"


def nome_da_base(nome: str) -> str:
    return NOME_BASE.get(nome, nome)


# =============================================================================
# Execução por etapa e travas
# =============================================================================

def pasta_de_artefatos(cfg) -> Path:
    """``<artifacts>/a1/x02_geometria/`` (``artifacts/full/a1/x02_geometria/`` no perfil ``configs/a1.yaml``)."""
    return Path(cfg.paths.artifacts) / "a1" / BLOCO


class ExecucaoX02(base.Execucao):
    """``Execucao`` de uma etapa do bloco, com a mesma interface da base comum (que não é alterada).

    DESVIO DA ESPECIFICAÇÃO: a seção 6.3 lista um único ``PROCEDENCIA.json`` em ``results/a1/x02_geometria/`` e a
    base comum grava um por execução; com três etapas, cada uma sobrescreveria a anterior. Aqui a procedência da
    etapa ``conferir`` é o ``PROCEDENCIA.json`` da seção 6.3 (com os segmentos da extração), e as das etapas
    ``piloto`` e ``extrair`` ficam em ``etapas/<etapa>/PROCEDENCIA.json``, na mesma pasta. Nenhum número muda.
    """

    def __init__(self, cfg, parametros: Mapping[str, Any], rascunho: Path | None, etapa: str) -> None:
        if etapa not in ETAPAS:
            raise base.ErroExtensao(f"etapa desconhecida: {etapa!r} (opções: {', '.join(ETAPAS)})")
        super().__init__(cfg, BLOCO, parametros=parametros, rascunho=rascunho, dir_artefatos=pasta_de_artefatos(cfg))
        self.etapa = etapa
        self.falha_registrada = False

    def _gravar_procedencia(self, concluida: bool, resumo: Any = None) -> Path:
        if self.etapa == "conferir":
            return super()._gravar_procedencia(concluida, resumo)
        principal = self.dir_saida
        self.dir_saida = principal / "etapas" / self.etapa
        self.dir_saida.mkdir(parents=True, exist_ok=True)
        try:
            return super()._gravar_procedencia(concluida, resumo)
        finally:
            self.dir_saida = principal

    def tabela(self, nome: str, linhas: Sequence[Mapping[str, Any]], colunas: Sequence[str]) -> Path:
        """CSV com as colunas da especificação e, por último, a coluna ``rotulo`` (regra do rótulo, seção 1)."""
        return self.csv(nome, [{**linha, "rotulo": self.rotulo} for linha in linhas], [*colunas, "rotulo"])

    def anotar_artefato(self, p: Path) -> None:
        rel = "artefatos:" + str(Path(p).resolve().relative_to(Path(self.dir_artefatos).resolve()))
        if rel not in self._saidas:
            self._saidas.append(rel)

    def falhar_com_resumo(self, resumo: Mapping[str, Any]) -> Path:
        """Grava a procedência da etapa interrompida (``concluida: false``) com o resumo do que já tinha sido feito."""
        self.falha_registrada = True
        return self._gravar_procedencia(concluida=False, resumo=dict(resumo))

    def anotar_controle(self, nome: str, obtido: Any, esperado: Any, ok: bool, fonte: str = "",
                        observacao: str = "") -> bool:
        """Registra um controle que é relatado, mas não para a execução (CG2 e CG7; limites da seção 4.3)."""
        self._controles.append({"nome": nome, "obtido": obtido, "esperado": esperado, "fonte": fonte, "ok": bool(ok),
                                "para_a_execucao": False, "observacao": observacao})
        return bool(ok)


def secao_7_do_plano(texto: str) -> str:
    """Texto da seção 7 do ``PLANO.md`` (do título ``## 7.`` até o título de segundo nível seguinte)."""
    linhas, dentro = [], False
    for linha in texto.splitlines():
        if re.match(r"^##\s+7\.", linha):
            dentro = True
            continue
        if dentro and re.match(r"^##\s", linha):
            break
        if dentro:
            linhas.append(linha)
    return "\n".join(linhas)


def conferir_travas(cfg, params: Mapping[str, Any]) -> str:
    """As três travas da seção 1 da especificação; devolve o SHA-256 conferido.

    Recusa se o campo ``especificacao_sha256`` está vazio, se difere do SHA-256 da especificação lida da raiz do
    repositório, ou se a seção 7 do ``PLANO.md`` não traz uma linha com esse mesmo SHA-256.
    """
    sha = base.conferir_especificacao(cfg, params)
    plano = Path(cfg.project_root) / base.PLANO
    if not plano.is_file():
        raise base.EspecificacaoDivergente(f"plano da extensão não encontrado: {plano}")
    if not any(sha in linha for linha in secao_7_do_plano(plano.read_text(encoding="utf-8")).splitlines()):
        raise base.EspecificacaoDivergente(
            f"a seção 7 de {base.PLANO} não traz uma linha com o SHA-256 {sha} da especificação do bloco: a "
            "especificação ainda não foi fixada no plano")
    return sha


# =============================================================================
# Máquina e trabalhador (seções 4.2.1 e 9.2)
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
    """Condições de lançamento (seção 9.2) que NÃO estão satisfeitas; o que não pôde ser lido conta."""
    fora = []
    carga, troca, tomada = cond.get("carga_1min"), cond.get("troca_usada_mb"), cond.get("na_tomada")
    if carga is None or not carga < float(par["carga_maxima_1min"]):
        fora.append(f"carga média de 1 minuto {carga} (exigido: abaixo de {par['carga_maxima_1min']})")
    if troca is None or not troca < float(par["troca_maxima_mb"]):
        fora.append(f"troca usada {troca} MB (exigido: abaixo de {par['troca_maxima_mb']} MB)")
    if bool(par.get("exige_tomada", True)) and tomada is not True:
        fora.append("a máquina não está na tomada")
    return fora


def trava_do_treino(cfg) -> dict[str, Any]:
    """Estado de ``<artifacts>/train.lock`` (``flock``), sem criar nem alterar nada: ``{"tomada", "dono"}``."""
    caminho = Path(cfg.paths.artifacts) / "train.lock"
    if not caminho.is_file():
        return {"caminho": str(caminho), "tomada": False, "dono": ""}
    fd = os.open(str(caminho), os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                dono = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
            except OSError:
                dono = ""
            return {"caminho": str(caminho), "tomada": True, "dono": dono[:300]}
        fcntl.flock(fd, fcntl.LOCK_UN)
        return {"caminho": str(caminho), "tomada": False, "dono": ""}
    finally:
        os.close(fd)


def conferir_lancamento(cfg, params: Mapping[str, Any], sem_recusa: bool = False) -> dict[str, Any]:
    """Seções 4.2.1 e 9.2: recusa a partida com a trava do treino tomada ou fora das condições da máquina.

    ``sem_recusa`` só existe para o rascunho: registra as condições fora do exigido e segue. A trava do treino
    tomada recusa sempre (o X02 nunca roda ao lado de um treino).
    """
    trava = trava_do_treino(cfg)
    if trava["tomada"]:
        raise base.ErroExtensao(
            f"a trava do treino está tomada ({trava['caminho']}; {trava['dono'] or 'dono não informado'}): o X02 nunca "
            "roda ao lado de um treino. Nada foi lançado.")
    cond = condicoes_da_maquina()
    fora = problemas_da_maquina(cond, params["extracao"])
    if fora and not sem_recusa:
        raise base.ErroExtensao(
            "condições de lançamento fora do exigido (docs/execucao_dados_reais.md, seção 1.1): " + "; ".join(fora)
            + ". Nada foi lançado.")
    if fora:
        log.warning("RASCUNHO: condições da máquina fora do exigido, recusa dispensada: %s", "; ".join(fora))
    return {**cond, "problemas": fora, "recusa_dispensada": bool(fora and sem_recusa), "trava_do_treino": trava}


def caminho_trabalhador() -> Path:
    """O trabalhador da mesma cópia do código que este módulo."""
    return Path(__file__).resolve().with_name(TRABALHADOR)


def ambiente_do_filho() -> dict[str, str]:
    """Ambiente do trabalhador: sem os caminhos do ambiente principal, sem rede para o modelo e com uma thread."""
    env = dict(os.environ)
    for nome in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(nome, None)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    for nome in trab.VARIAVEIS_DE_THREADS:
        env[nome] = "1"
    return env


def rodar_filho(comando: Sequence[Any], env: Mapping[str, str] | None = None, cwd: str | None = None,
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


def confere_entradas_fixas(ex: base.Execucao) -> bool:
    """Os SHA-256 das entradas (manifestos e ``codes.npz``) só valem para os dados reais, não para a fumaça."""
    return not bool(ex.perfil["synthetic"])


def esperado_do_ambiente(ex: base.Execucao, p: Mapping[str, Any], nome_da_entrada: str | None = None) -> dict:
    """Versões, hashes e forma do código que o trabalhador confere antes da primeira imagem (seção 4.2.1)."""
    amb = p["ambiente_openiris"]
    esperado: dict[str, Any] = {
        "open_iris": str(amb["versao_open_iris"]),
        "onnxruntime": str(amb["versao_onnxruntime"]),
        "pipeline_config_sha256": str(amb["pipeline_config_sha256"]),
        "segmentation_model": str(amb["modelo_segmentacao"]),
        "segmentation_model_sha256": str(amb["modelo_segmentacao_sha256"]),
        "sha256_openiris_extract": str(amb["openiris_extract_sha256"]),
        "code_shape": [int(v) for v in p["extracao"]["code_shape"]],
    }
    if nome_da_entrada is not None and confere_entradas_fixas(ex):
        entrada = (p.get("entradas") or {}).get(nome_da_entrada) or {}
        if entrada.get("manifest_sha256"):
            esperado["manifest_sha256"] = str(entrada["manifest_sha256"])
        if entrada.get("codes_sha256"):
            esperado["referencia_sha256"] = str(entrada["codes_sha256"])
    return esperado


def informacao_do_trabalhador(ex: ExecucaoX02, p: Mapping[str, Any]) -> dict:
    """Chamada só de informação ao trabalhador em ``.venv-openiris`` (controle CG0); não lê imagem."""
    destino = ex.caminho_artefato(f"ambiente_{ex.etapa}.json")
    if destino.exists():
        destino.unlink()
    comando = [openiris_python(ex.cfg), caminho_trabalhador(), "info", "--saida", destino,
               "--esperado", json.dumps(esperado_do_ambiente(ex, p), sort_keys=True)]
    codigo = rodar_filho(comando, env=ambiente_do_filho(), cwd=str(ex.cfg.project_root))
    if codigo != 0 or not destino.is_file():
        raise base.ErroExtensao(
            f"a chamada de informação ao trabalhador terminou com código {codigo}: o ambiente .venv-openiris não é o "
            "esperado ou o modelo de segmentação não está no cache local (ver mensagens acima). Nada foi baixado e "
            "nenhuma imagem foi lida.")
    ex.anotar_artefato(destino)
    return json.loads(destino.read_text(encoding="utf-8"))


def lancar_trabalhador(ex: ExecucaoX02, p: Mapping[str, Any], nome: str, pasta: Path, linhas: Sequence[int] | None,
                       workers: int) -> int:
    """Uma invocação nova do trabalhador para a base ``nome`` (seção 4.2.1); devolve o código de saída."""
    par = p["extracao"]
    comando: list[Any] = [
        openiris_python(ex.cfg), caminho_trabalhador(), "extrair", "--base", nome,
        "--manifesto", layout.manifest_path(ex.cfg, nome), "--raw-root", Path(ex.cfg.paths.raw),
        "--referencia", layout.codes_path(ex.cfg, nome), "--saida", pasta,
        "--workers", int(workers), "--tamanho-do-bloco", int(par["tamanho_do_bloco"]),
        "--timeout", float(par["timeout_s"]), "--codigo-id", ex.codigo_id or "",
        "--esperado", json.dumps(esperado_do_ambiente(ex, p, nome), sort_keys=True),
    ]
    if linhas is not None:
        pasta.mkdir(parents=True, exist_ok=True)
        arquivo = pasta / "linhas.json"
        common.atomic_write_text(arquivo, json.dumps([int(v) for v in linhas]))
        comando += ["--linhas", arquivo]
    log.info("base %s: lançando o trabalhador (%d processo(s)%s)", nome, int(workers),
             "" if linhas is None else f", {len(linhas)} linhas escolhidas")
    return rodar_filho(comando, env=ambiente_do_filho(), cwd=str(ex.cfg.project_root))


# =============================================================================
# Entradas: manifestos e extração registrada
# =============================================================================

@dataclass
class Base:
    """Manifesto e ``codes.npz`` registrado de uma base (só lidos)."""

    nome: str
    caminho_manifesto: Path
    caminho_codes: Path
    linhas: list[dict]
    ids: np.ndarray
    ref: dict
    meta: dict = field(default_factory=dict)
    extract_ms: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.ids.size)


def carregar_bases(ex: base.Execucao, p: Mapping[str, Any], nomes: Sequence[str] | None = None) -> dict[str, Base]:
    """Lê o manifesto e o ``codes.npz`` registrado de cada base, registrados como entradas; nada é regravado."""
    bases = {}
    for nome in (nomes if nomes is not None else p["bases"]):
        manifesto = ex.entrada(layout.manifest_path(ex.cfg, nome))
        codes = ex.entrada(layout.codes_path(ex.cfg, nome))
        linhas = trab.ler_manifesto(manifesto)
        ref = trab.carregar_referencia(codes)
        with np.load(codes, allow_pickle=False) as dados:
            meta = json.loads(str(dados["meta"])) if "meta" in dados.files else {}
            extract_ms = np.asarray(dados["extract_ms"], dtype=np.float64) if "extract_ms" in dados.files else None
        bases[nome] = Base(nome=nome, caminho_manifesto=manifesto, caminho_codes=codes, linhas=linhas,
                           ids=_txt([r["image_id"] for r in linhas]), ref=ref, meta=meta, extract_ms=extract_ms)
    return bases


def ordem_dos_nos(p: Mapping[str, Any]) -> list[str]:
    return [str(v) for v in p["ordem_dos_nos"]]


def depois_de(p: Mapping[str, Any], no: str) -> set[str]:
    """Nós que vêm depois de ``no`` na ordem do ``pipeline.yaml``."""
    ordem = ordem_dos_nos(p)
    return set(ordem[ordem.index(no) + 1:])


def geometria_esperada(b: Base, p: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """``(tem geometria, tem íris normalizada)`` esperados de cada imagem pelas falhas registradas (seção 3.3).

    Uma imagem com template tem as duas; uma falha depois do nó ``geometry_estimation`` (ou depois do nó
    ``normalization``) deixa a geometria (ou a íris normalizada) calculada. São inferências, a confirmar pelo X02.
    """
    etapa = b.ref["error_stage"]
    ok = b.ref["ok"]
    geo = ok | np.isin(etapa, sorted(depois_de(p, trab.NO_GEOMETRIA)))
    norm = ok | np.isin(etapa, sorted(depois_de(p, trab.NO_NORMALIZACAO)))
    return geo, norm


# =============================================================================
# Piloto (seção 4.2.4) e seleção reduzida do rascunho
# =============================================================================

def linhas_do_piloto(p: Mapping[str, Any], bases: Mapping[str, Base]) -> tuple[dict[str, list[int]], list[int]]:
    """Linhas do piloto por base e, à parte, as falhas de vetorização acrescentadas (seção 4.2.4).

    As linhas de canário de cada base (``irisauth.data.preprocess.canary_rows(N, 16)``) e as primeiras linhas do
    manifesto do Thousand com ``ok`` falso e ``error_stage`` igual a ``vectorization`` na extração registrada.
    """
    par = p["piloto"]
    escolhidas = {nome: set(canary_rows(len(b), int(par["linhas_canario_por_base"]))) for nome, b in bases.items()}
    regra = par["falhas_de_vetorizacao"]
    b = bases[str(regra["base"])]
    falhas = np.flatnonzero(~b.ref["ok"] & (b.ref["error_stage"] == str(regra["error_stage"])))[: int(regra["n"])]
    if falhas.size != int(regra["n"]):
        raise base.ErroExtensao(f"o piloto pede {regra['n']} falhas de {regra['error_stage']} no {regra['base']} e a "
                                f"extração registrada tem {falhas.size}")
    escolhidas[str(regra["base"])] |= {int(v) for v in falhas}
    return {nome: sorted(v) for nome, v in escolhidas.items()}, [int(v) for v in falhas]


def criterios_do_piloto(n_imagens: int, n_identicas: int, n_com_geometria: int, n_geometria_nas_falhas: int,
                        segundos_por_imagem: Mapping[str, float], imagens_por_base: Mapping[str, int],
                        processos: int, limite_h: float) -> dict[str, Any]:
    """Os três critérios da seção 4.2.4 para a execução completa partir.

    (a) o controle bit a bit passa em todas as imagens do piloto; (b) há geometria gravada em pelo menos uma
    imagem e em nenhuma das falhas de vetorização; (c) a duração projetada, Σ por base de (imagens × tempo médio
    do piloto) / processos, não passa do limite.
    """
    a = int(n_imagens) > 0 and int(n_identicas) == int(n_imagens)
    b = int(n_com_geometria) >= 1 and int(n_geometria_nas_falhas) == 0
    faltam = [nome for nome in imagens_por_base if not math.isfinite(float(segundos_por_imagem.get(nome, math.nan)))]
    if faltam:
        duracao_h = math.nan
    else:
        duracao_h = sum(int(imagens_por_base[nome]) * float(segundos_por_imagem[nome])
                        for nome in imagens_por_base) / int(processos) / 3600.0
    c = math.isfinite(duracao_h) and duracao_h <= float(limite_h)
    return {"a_controle_bit_a_bit": bool(a), "b_geometria_gravada": bool(b), "c_duracao_projetada": bool(c),
            "duracao_projetada_h": duracao_h, "limite_h": float(limite_h), "aprovado": bool(a and b and c)}


def linhas_do_rascunho(p: Mapping[str, Any], bases: Mapping[str, Base], por_base: int) -> dict[str, list[int]]:
    """SÓ RASCUNHO: até ``por_base`` linhas por base, a primeira de cada situação da extração registrada.

    Situações, nesta ordem: com template; falha antes da geometria; falha depois da geometria que não é a
    ``geometria_recusada``; ``geometria_recusada``. Serve para exercitar, em poucas imagens, o rastro completo, o
    rastro que para depois da geometria e o que para antes.
    """
    recusada = p["geometria_recusada"]
    saida = {}
    for nome, b in bases.items():
        ok, etapa, tipo = b.ref["ok"], b.ref["error_stage"], b.ref["error_type"]
        depois = np.isin(etapa, sorted(depois_de(p, trab.NO_GEOMETRIA)))
        e_recusada = ~ok & (etapa == str(recusada["error_stage"])) & (tipo == str(recusada["error_type"]))
        situacoes = (ok, ~ok & ~depois, ~ok & depois & ~e_recusada, e_recusada)
        linhas = [int(np.flatnonzero(s)[0]) for s in situacoes if s.any()]
        saida[nome] = sorted(linhas[: int(por_base)])
    return saida


# =============================================================================
# Grandezas, marcas e limites da geometria (seção 4.3)
# =============================================================================

def caixa_do_poligono(poligono: np.ndarray) -> tuple[float, float, float, float]:
    """``(x_min, y_min, x_max, y_max)``: mínimo e máximo das colunas do polígono (fórmula do ``IrisBBoxCalculator``)."""
    pol = np.asarray(poligono, dtype=np.float64)
    return float(pol[:, 0].min()), float(pol[:, 1].min()), float(pol[:, 0].max()), float(pol[:, 1].max())


def recorte_da_caixa(caixa: Sequence[float]) -> tuple[float, float, float]:
    """Definição 4.4.1: centro ``(cx, cy)`` da caixa e raio ``R`` = metade do maior lado."""
    x_min, y_min, x_max, y_max = (float(v) for v in caixa)
    return (x_min + x_max) / 2.0, (y_min + y_max) / 2.0, max(x_max - x_min, y_max - y_min) / 2.0


def diametro(poligono: np.ndarray) -> float:
    """Maior distância entre dois pontos do polígono (a conta de ``estimate_diameter`` do open-iris), em float64."""
    pol = np.asarray(poligono, dtype=np.float64)
    return float(np.linalg.norm(pol[:, None, :] - pol[None, :, :], axis=-1).max())


def area_do_laco(poligono: np.ndarray) -> float:
    """Área do polígono pela fórmula do laço, em float64."""
    pol = np.asarray(poligono, dtype=np.float64)
    xs, ys = pol[:, 0], pol[:, 1]
    return float(abs(0.5 * (np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))))


def fracao_visivel(masc_iris: np.ndarray, masc_pupila: np.ndarray, pol_iris: np.ndarray, pol_pupila: np.ndarray) -> float:
    """``v``: pixels de (``masc_iris`` E NÃO ``masc_pupila``) sobre (área da íris menos área da pupila)."""
    visiveis = int(np.count_nonzero(np.asarray(masc_iris, dtype=bool) & ~np.asarray(masc_pupila, dtype=bool)))
    anel = area_do_laco(pol_iris) - area_do_laco(pol_pupila)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(visiveis) / np.float64(anel))


def grandezas_da_imagem(pol_iris: np.ndarray, pol_pupila: np.ndarray, masc_iris: np.ndarray, masc_pupila: np.ndarray,
                        iris_x: float, iris_y: float, largura: int, altura: int, par: Mapping[str, Any]) -> dict:
    """Grandezas e marcas da seção 4.3 de uma imagem com geometria (float64 a partir dos polígonos em float32)."""
    x_min, y_min, x_max, y_max = caixa_do_poligono(pol_iris)
    cx, cy, raio = recorte_da_caixa((x_min, y_min, x_max, y_max))
    px_min, py_min, px_max, py_max = caixa_do_poligono(pol_pupila)
    rho = diametro(pol_pupila) / diametro(pol_iris)
    v = fracao_visivel(masc_iris, masc_pupila, pol_iris, pol_pupila)
    rho_min, rho_max = (float(x) for x in par["razao_faixa"])
    folga = float(par["pupila_fora_folga_px"])
    return {
        "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max, "cx": cx, "cy": cy, "raio": raio,
        "razao_pupila_iris": rho, "fracao_visivel": v,
        "raio_fora": bool(raio < float(par["raio_minimo_px"]) or 2.0 * raio > max(int(largura), int(altura))),
        "centro_fora": bool(not (0.0 <= cx <= int(largura) - 1 and 0.0 <= cy <= int(altura) - 1)),
        "razao_fora": bool(not (rho_min <= rho <= rho_max)),
        "pupila_fora": bool(px_min < x_min - folga or px_max > x_max + folga
                            or py_min < y_min - folga or py_max > y_max + folga),
        "centros_distantes": bool(math.hypot(cx - float(iris_x), cy - float(iris_y))
                                  > float(par["centros_distantes_fracao_de_r"]) * raio),
        "iris_pouco_visivel": bool(v < float(par["fracao_visivel_minima"])),
    }


def limites_de_plausibilidade(nome: str, linhas: Sequence[Mapping[str, Any]], par: Mapping[str, Any]) -> list[dict]:
    """Limites LP1, LP2 e LP3 de uma base (seção 4.3), sobre as imagens com geometria."""
    com = [l for l in linhas if l["tem_geometria"]]
    n = len(com)
    contagens = {f"n_{m}": sum(1 for l in com if l[m]) for m in MARCAS}
    comum = {"base": nome, "n_com_geometria": n, **contagens}
    if n == 0:
        return [{**comum, "limite": lim, "valor": None, "faixa": "sem imagem com geometria", "atendido": False}
                for lim in ("LP1", "LP2", "LP3")]
    lp1 = sum(1 for l in com if any(l[m] for m in MARCAS_DO_LP1)) / n
    mediana = float(np.median([l["raio"] for l in com]))
    lp3 = contagens["n_iris_pouco_visivel"] / n
    faixa_r = par["lp2_mediana_de_r"].get(nome)
    if faixa_r is None:
        raise base.ErroExtensao(f"plausibilidade.lp2_mediana_de_r não tem a faixa da base {nome}")
    r_min, r_max = (float(x) for x in faixa_r)
    return [
        {**comum, "limite": "LP1", "valor": lp1, "faixa": f"no máximo {_pct(par['lp1_maximo'], 1)}",
         "atendido": bool(lp1 <= float(par["lp1_maximo"]))},
        {**comum, "limite": "LP2", "valor": mediana, "faixa": f"de {_dec(r_min, 0)} a {_dec(r_max, 0)} px",
         "atendido": bool(r_min <= mediana <= r_max)},
        {**comum, "limite": "LP3", "valor": lp3, "faixa": f"no máximo {_pct(par['lp3_maximo'], 1)}",
         "atendido": bool(lp3 <= float(par["lp3_maximo"]))},
    ]


def valor_do_limite(linha: Mapping[str, Any]) -> str:
    if linha["valor"] is None:
        return common.MISSING
    return f"{_dec(linha['valor'], 1)} px" if linha["limite"] == "LP2" else _pct(linha["valor"], 2)


def distribuicoes(nome: str, linhas: Sequence[Mapping[str, Any]], percentis: Sequence[float]) -> list[dict]:
    """Mínimo, percentis e máximo de cada grandeza da seção 4.3, nas imagens com geometria (só valores finitos)."""
    com = [l for l in linhas if l["tem_geometria"]]
    valores = {
        "raio": [l["raio"] for l in com],
        "cx_sobre_largura": [l["cx"] / l["largura"] for l in com],
        "cy_sobre_altura": [l["cy"] / l["altura"] for l in com],
        "razao_pupila_iris": [l["razao_pupila_iris"] for l in com],
        "fracao_visivel": [l["fracao_visivel"] for l in com],
    }
    nomes = ["p" + (f"{q:g}".replace(".", "_")) if q != 50 else "mediana" for q in percentis]
    saida = []
    for grandeza in GRANDEZAS:
        x = np.asarray(valores[grandeza], dtype=np.float64)
        x = x[np.isfinite(x)]
        linha: dict[str, Any] = {"base": nome, "grandeza": grandeza, "n": int(x.size)}
        if x.size:
            linha.update(minimo=float(x.min()), maximo=float(x.max()),
                         **{n_: float(v) for n_, v in zip(nomes, np.percentile(x, list(percentis)))})
        saida.append(linha)
    return saida


def auditoria_sugerida(nome: str, linhas: Sequence[Mapping[str, Any]], par: Mapping[str, Any]) -> list[dict]:
    """Só identificadores: as imagens de maior e de menor R e todas as marcadas, para a inspeção que só o autor faz."""
    com = sorted((l for l in linhas if l["tem_geometria"]), key=lambda l: (l["raio"], l["linha"]))
    motivos: dict[int, list[str]] = {}
    for l in com[: int(par["n_menores"])]:
        motivos.setdefault(l["linha"], []).append("menor_raio")
    for l in com[len(com) - min(len(com), int(par["n_maiores"])):]:
        motivos.setdefault(l["linha"], []).append("maior_raio")
    for l in com:
        marcas = [m for m in MARCAS if l[m]]
        if marcas:
            motivos.setdefault(l["linha"], []).append("marca:" + "+".join(marcas))
    ids = {l["linha"]: l["image_id"] for l in com}
    return [{"base": nome, "linha": linha, "image_id": ids[linha], "motivo": ";".join(m)}
            for linha, m in sorted(motivos.items())]


# =============================================================================
# Blocos gravados pelo trabalhador
# =============================================================================

@dataclass
class Extracao:
    """O que há na pasta de uma base: blocos, marca de conclusão, tabelas de divergência e segmentos."""

    nome: str
    pasta: Path
    blocos: list[Path]
    conclusao: dict | None
    divergencias: list[Path]
    segmentos: list[dict]


def ler_segmentos(pasta: Path) -> list[dict]:
    arquivo = Path(pasta) / "segmentos.jsonl"
    if not arquivo.is_file():
        return []
    return [json.loads(linha) for linha in arquivo.read_text(encoding="utf-8").splitlines() if linha.strip()]


def ler_extracao(nome: str, pasta: Path) -> Extracao:
    pasta = Path(pasta)
    conclusao = common.read_json(pasta / "CONCLUIDA.json", default=None)
    return Extracao(nome=nome, pasta=pasta, blocos=sorted((pasta / "blocos").glob("bloco_*.npz")),
                    conclusao=conclusao if isinstance(conclusao, dict) else None,
                    divergencias=trab.tabelas_de_divergencia(pasta), segmentos=ler_segmentos(pasta))


CAMPOS_TEXTO = ("image_ids", "error", "error_type", "error_stage", "error_kind", "decod_sha256",
                "ruido_agregado_sha256", "nomes_dos_nos")


def ler_bloco(caminho: Path) -> dict[str, Any]:
    """Arrays de um bloco, com os campos de texto como ``str``."""
    with np.load(caminho, allow_pickle=False) as dados:
        bloco: dict[str, Any] = {chave: dados[chave] for chave in dados.files}
    for campo in CAMPOS_TEXTO:
        bloco[campo] = _txt(bloco[campo])
    bloco["ok"] = np.asarray(bloco["ok"], dtype=bool)
    bloco["fingerprint"] = str(bloco["fingerprint"])
    bloco["nome"] = Path(caminho).stem
    return bloco


def no_bloco_do_piloto(p: Mapping[str, Any], nome: str, linha: int) -> bool:
    regra = p["bloco_do_piloto"]
    return nome == str(regra["base"]) and int(regra["linhas"][0]) <= int(linha) < int(regra["linhas"][1])


def linhas_do_controle(b: Base, bloco: Mapping[str, Any], p: Mapping[str, Any]) -> list[dict]:
    """Controles CG1 e CG2 de um bloco gravado, refeitos no ambiente principal contra ``codes.npz``."""
    linhas = [int(v) for v in bloco["linhas"]]
    if [str(v) for v in bloco["image_ids"]] != [str(b.ids[r]) for r in linhas]:
        raise base.ErroExtensao(f"o {bloco['nome']} da base {b.nome} não traz as imagens das linhas que declara")
    ref = trab.recorte_da_referencia(b.ref, linhas)
    comp = trab.comparar_com_referencia(bloco, ref, p["extracao"]["code_shape"])
    return [{
        "base": b.nome, "linha": r, "image_id": str(b.ids[r]), "bloco": bloco["nome"],
        "no_bloco_do_piloto": int(no_bloco_do_piloto(p, b.nome, r)),
        "ok_registrado": int(bool(ref["ok"][i])), "ok_novo": int(bool(bloco["ok"][i])),
        **{coluna: int(bool(comp[coluna][i])) for coluna in trab.COLUNAS_DA_COMPARACAO},
    } for i, r in enumerate(linhas)]


def linhas_da_divergencia(b: Base, tabela: Path, p: Mapping[str, Any]) -> list[dict]:
    """Linhas de ``controle_bit_a_bit.csv`` do bloco em que o trabalhador parou (lidas da tabela de divergências)."""
    saida = []
    for r in base.linhas_csv(tabela):
        linha = int(r["linha"])
        saida.append({"base": b.nome, "linha": linha, "image_id": r["image_id"], "bloco": r["bloco"],
                      "no_bloco_do_piloto": int(no_bloco_do_piloto(p, b.nome, linha)),
                      **{c: int(r[c]) for c in ("ok_registrado", "ok_novo", *trab.COLUNAS_DA_COMPARACAO)}})
    return saida


def resumo_do_controle(linhas: Sequence[Mapping[str, Any]], nomes: Sequence[str]) -> list[dict]:
    """``controle_resumo.csv``: por base e por grupo (todas, bloco do piloto, com template, sem template)."""
    grupos = (("todas", lambda l: True), ("bloco do piloto", lambda l: bool(l["no_bloco_do_piloto"])),
              ("com template", lambda l: bool(l["ok_registrado"])), ("sem template", lambda l: not l["ok_registrado"]))
    saida = []
    for nome in [*nomes, "todas"]:
        da_base = [l for l in linhas if nome == "todas" or l["base"] == nome]
        for grupo, filtro in grupos:
            sel = [l for l in da_base if filtro(l)]
            saida.append({
                "base": nome, "grupo": grupo, "n_imagens": len(sel),
                "n_identicas": sum(1 for l in sel if l["identica"]),
                "n_diferentes": sum(1 for l in sel if not l["identica"]),
                "n_erro_no_diferente": sum(1 for l in sel if not (l["erro_tipo_igual"] and l["erro_no_igual"])),
                "n_qualidade_diferente": sum(1 for l in sel if not l["qualidade_igual"]),
            })
    return saida


def geometria_do_bloco(b: Base, bloco: Mapping[str, Any], p: Mapping[str, Any]) -> list[dict]:
    """Uma linha por imagem do bloco: geometria, grandezas, marcas e o material dos controles CG3 a CG6."""
    par = p["plausibilidade"]
    recusada = p["geometria_recusada"]
    nos = {nome: k for k, nome in enumerate(bloco["nomes_dos_nos"])}
    tol_caixa = float(p["tolerancias"]["cg4_caixa_px"])
    tol_razao = float(p["tolerancias"]["cg5_razao"])
    razao_ref = np.asarray(b.ref["pupil_iris_ratio"], dtype=np.float64)
    saida = []
    for i, r in enumerate(int(v) for v in bloco["linhas"]):
        altura, largura = int(bloco["altura"][i]), int(bloco["largura"][i])
        com_no = {nome: bool(bloco["nos_com_resultado"][i, k]) for nome, k in nos.items()}
        pol_pupila, pol_iris = bloco["pol_pupila"][i], bloco["pol_iris"][i]
        pol_globo = trab.trecho(bloco["pol_globo"], bloco["pol_globo_inicio"], i)
        # Definição 4.2.3 refeita aqui a partir do que o bloco guarda; tem de dar o que o trabalhador gravou.
        tem, motivo = trab.tem_geometria_pelas_condicoes(
            com_no[trab.NO_GEOMETRIA],
            pol_pupila if int(bloco["n_pontos"][i, 0]) == trab.N_PONTOS else None,
            pol_iris if int(bloco["n_pontos"][i, 1]) == trab.N_PONTOS else None,
            pol_globo if int(bloco["n_pontos"][i, 2]) >= 0 else None, com_no)
        if tem != bool(bloco["tem_geometria"][i]) or (motivo == trab.MOTIVO_INVALIDA) != bool(bloco["geometria_invalida"][i]):
            raise base.ErroExtensao(f"{b.ids[r]}: a definição de 'tem geometria' refeita do bloco não dá o que o "
                                    "trabalhador gravou")
        ok = bool(bloco["ok"][i])
        etapa, tipo = str(bloco["error_stage"][i]), str(bloco["error_type"][i])
        linha: dict[str, Any] = {
            "base": b.nome, "linha": r, "image_id": str(b.ids[r]), "bloco": bloco["nome"], "tem_geometria": tem,
            "geometria_invalida": motivo == trab.MOTIVO_INVALIDA, "tem_normalizada": bool(bloco["tem_normalizada"][i]),
            "ok": ok, "no_de_parada": etapa, "tipo_de_parada": str(bloco["error_kind"][i]), "erro_tipo": tipo,
            "largura": largura, "altura": altura, "decod_sha256": str(bloco["decod_sha256"][i]),
            **{m: False for m in MARCAS},
        }
        centro = np.asarray(bloco["centro"][i], dtype=np.float64)
        if com_no[trab.NO_CENTROS]:
            linha.update(pupil_x=float(centro[0]), pupil_y=float(centro[1]), iris_x=float(centro[2]),
                         iris_y=float(centro[3]))
        if com_no[trab.NO_ORIENTACAO]:
            linha["orientacao"] = float(bloco["orientacao"][i])
        masc = {}
        for nome in trab.MASCARAS:
            dados = trab.trecho(bloco[nome], bloco[f"{nome}_inicio"], i)
            if dados.size:
                masc[nome] = trab.desempacotar_mascara(dados, altura, largura)
        if tem:
            linha.update(grandezas_da_imagem(pol_iris, pol_pupila, masc["masc_iris"], masc["masc_pupila"],
                                             linha["iris_x"], linha["iris_y"], largura, altura, par))
            linha["geometria_recusada"] = bool(etapa == str(recusada["error_stage"])
                                               and tipo == str(recusada["error_type"]))
        # Os controles CG4 a CG6 usam o que o bloco guarda do rastro, com ou sem "tem geometria": onde o nó do
        # open-iris rodou e o bloco não tem com que comparar, o controle falha.
        iris_lida = int(bloco["n_pontos"][i, 1]) == trab.N_PONTOS and bool(np.isfinite(pol_iris).all())
        pupila_lida = int(bloco["n_pontos"][i, 0]) == trab.N_PONTOS and bool(np.isfinite(pol_pupila).all())
        linha["cg3"] = (tem and linha["tem_normalizada"]) if ok else True
        if com_no[trab.NO_CAIXA]:  # CG4
            caixa = np.asarray(bloco["caixa_iris"][i], dtype=np.float64)
            linha["cg4"] = bool(iris_lida and np.max(np.abs(caixa - np.asarray(caixa_do_poligono(pol_iris)))) <= tol_caixa)
        if math.isfinite(float(razao_ref[r])):  # CG5
            if tem:
                rho = float(linha["razao_pupila_iris"])
            else:
                rho = diametro(pol_pupila) / diametro(pol_iris) if iris_lida and pupila_lida else math.nan
            linha["cg5"] = bool(math.isfinite(rho) and abs(rho - float(razao_ref[r])) <= tol_razao)
        if com_no[trab.NO_RUIDO]:  # CG6
            if "masc_cilios" in masc and "masc_reflexo" in masc:
                uniao = trab.empacotar_mascara(masc["masc_cilios"] | masc["masc_reflexo"]).tobytes()
                linha["cg6"] = hashlib.sha256(uniao).hexdigest() == str(bloco["ruido_agregado_sha256"][i])
            else:
                linha["cg6"] = False
        saida.append(linha)
    return saida


def contagens_da_base(b: Base, linhas: Sequence[Mapping[str, Any]], p: Mapping[str, Any], completa: bool) -> dict:
    """Linha de ``contagens.csv`` da base, com a contagem por nó em que o pipeline parou."""
    esperado = p.get("esperado") or {}

    def alvo(chave: str) -> Any:
        return (esperado.get(chave) or {}).get(b.nome) if completa else None

    com = [l for l in linhas if l["tem_geometria"]]
    sem_template = [l for l in com if not l["ok"]]
    linha = {
        "base": b.nome, "imagens": len(linhas), "com_template": sum(1 for l in linhas if l["ok"]),
        "com_geometria": len(com), "com_geometria_esperado": alvo("com_geometria"),
        "com_normalizada": sum(1 for l in linhas if l["tem_normalizada"]),
        "com_normalizada_esperado": alvo("com_normalizada"),
        "geometria_invalida": sum(1 for l in linhas if l["geometria_invalida"]),
        "com_geometria_sem_template": len(sem_template),
        "das_quais_recusa_de_validador": sum(1 for l in sem_template if l["tipo_de_parada"] == "validador"),
        "das_quais_geometria_recusada": sum(1 for l in sem_template if l["geometria_recusada"]),
        "geometria_recusada_esperado": alvo("geometria_recusada"),
    }
    paradas = Counter(l["no_de_parada"] for l in linhas if not l["ok"])
    paradas_com = Counter(l["no_de_parada"] for l in sem_template)
    for no in [*ordem_dos_nos(p), *sorted(set(paradas) - set(ordem_dos_nos(p)))]:
        linha[f"parou_em_{no}"] = int(paradas.get(no, 0))
        linha[f"com_geometria_parou_em_{no}"] = int(paradas_com.get(no, 0))
    return linha


def tempos_da_base(b: Base, ext: Extracao, extract_ms: Sequence[float]) -> dict:
    """Linha de ``tempos.csv``: o X02 (pelos segmentos) ao lado da extração registrada (pelo ``meta`` de ``codes.npz``)."""
    fins = [s for s in ext.segmentos if s.get("evento") == "fim"]
    inicios = [s for s in ext.segmentos if s.get("evento") == "inicio"]
    segundos = float(sum(float(s.get("segundos") or 0.0) for s in fins))
    processadas = int(sum(int(s.get("imagens_processadas") or 0) for s in fins))
    processos = sorted({int(s["processos"]) for s in inicios if s.get("processos") is not None})
    ms = np.asarray(list(extract_ms), dtype=np.float64)
    ms = ms[np.isfinite(ms)]
    linha: dict[str, Any] = {
        "base": b.nome, "imagens": processadas, "processos": "+".join(str(v) for v in processos),
        "segundos": segundos, "imagens_por_segundo": processadas / segundos if segundos > 0 else None,
        "ms_por_imagem_pipeline": float(ms.mean()) if ms.size else None,
    }
    meta = b.meta or {}
    seg_ref, n_ref = meta.get("wall_seconds_this_run"), meta.get("images_processed_this_run")
    ref_ms = b.extract_ms[np.isfinite(b.extract_ms)] if b.extract_ms is not None else np.zeros(0)
    linha.update(
        imagens_registrada=n_ref, processos_registrada=meta.get("workers"), segundos_registrada=seg_ref,
        imagens_por_segundo_registrada=(float(n_ref) / float(seg_ref)) if seg_ref and n_ref else None,
        ms_por_imagem_pipeline_registrada=float(ref_ms.mean()) if ref_ms.size else None,
    )
    return linha


# =============================================================================
# Frases fixadas de antemão (seção 7.2 da especificação)
# =============================================================================

def frase_controle(d: Mapping[str, Any]) -> tuple[str, str]:
    """Item 1 da seção 7.2: ``(desfecho, frase)`` do controle bit a bit.

    ``d`` traz ``n_imagens`` (imagens conferidas), ``n_previstas`` (imagens das bases pedidas), ``n_bases``,
    ``processos``, ``n_piloto`` (imagens do bloco do piloto conferidas), ``divergencia`` (``None`` ou um dicionário
    com ``base``, ``bloco``, ``k``, ``n_bloco``, ``no_piloto``, ``blocos_anteriores`` e ``imagens_anteriores``) e
    ``n_cg2`` (imagens em que o nó, o tipo do erro ou um campo de qualidade difere).
    """
    div = d.get("divergencia")
    if div and div["no_piloto"]:
        return "diverge_no_piloto", (
            f"{_n(div['k'])} das {_n(div['n_bloco'])} imagens do bloco do piloto "
            f"{'difere' if int(div['k']) == 1 else 'diferem'} do que o código de hoje "
            "produz (lista em `controle_bit_a_bit.csv`). Os templates registrados dessas imagens não são os que a "
            "extração repetida produz, ao contrário do que a seção 13 do protocolo declara. A extração parou nesse "
            f"bloco, que é o primeiro, e por isso não se sabe se os outros {_n(d['n_previstas'] - div['n_bloco'])} "
            "templates se reproduzem. `codes.npz` não foi alterado, nenhuma geometria foi usada e o X03 não rodou. O "
            "fato vai ao autor.")
    if div:
        return "diverge_depois_do_piloto", (
            f"{_quantos(div['k'], 'imagem', 'imagens')} do bloco {div['bloco']} do {nome_da_base(div['base'])} "
            f"{'difere' if int(div['k']) == 1 else 'diferem'} (lista em `controle_bit_a_bit.csv`); os "
            f"{_n(div['blocos_anteriores'])} blocos anteriores, com {_n(div['imagens_anteriores'])} imagens, "
            "reproduziram bit a bit. A extração do sistema B não se "
            "reproduz bit a bit nesta máquina, e a declaração de determinismo da seção 13 do protocolo fica "
            "contrariada. A extração parou nesse bloco e os blocos seguintes não foram conferidos. Nenhuma geometria "
            "foi usada e o X03 não rodou. O efeito sobre os escores registrados de B não foi medido.")
    if int(d.get("n_cg2") or 0) > 0:
        return "motivo_ou_qualidade_diverge", (
            f"Os templates se reproduziram nas {_n(d['n_imagens'])} imagens, mas em "
            f"{_quantos(d['n_cg2'], 'imagem', 'imagens')} o nó em que o pipeline parou, o tipo do erro ou um campo de "
            "qualidade difere do registro (lista em `controle_bit_a_bit.csv`). Nessas imagens a definição de 'tem "
            "geometria' depende de uma etapa que não se reproduziu. O X03 não começou e o caso foi ao autor.")
    bases = f"das {POR_EXTENSO.get(int(d['n_bases']), _n(d['n_bases']))} bases" if int(d["n_bases"]) != 1 else "da base"
    piloto = (f", inclusive as {_n(d['n_piloto'])} do bloco extraído no piloto de 11/11/2026"
              if int(d.get("n_piloto") or 0) > 0 else "")
    return "tudo_identico", (
        f"A reextração em processo novo, com {_quantos(d['processos'], 'processo', 'processos')}, reproduziu bit a "
        f"bit o template ou a falha das {_n(d['n_imagens'])} imagens {bases}{piloto}. Vale para esta máquina, estas "
        "versões e uma thread ONNX por processo.")


def frase_contagem(nome: str, n: int, total: int, esperado: int | None) -> str:
    """Item 2 da seção 7.2, para uma base."""
    frase = (f"O pipeline chegou à geometria em {_n(n)} das {_n(total)} imagens do {nome_da_base(nome)} "
             f"({_pct(n / total if total else math.nan)})")
    if esperado is None:
        return frase + "."
    frase += f"; o esperado pelas falhas registradas era {_n(esperado)}."
    if int(n) != int(esperado):
        frase += (f" A diferença de {_quantos(abs(int(n) - int(esperado)), 'imagem', 'imagens')} está listada, e os "
                  "braços usam a contagem obtida.")
    return frase


def frases_plausibilidade(limites: Sequence[Mapping[str, Any]], base_de_treino: str = "thousand") -> list[str]:
    """Item 3 da seção 7.2: uma frase se todos os limites foram atendidos; senão, uma por limite não atendido."""
    fora = [l for l in limites if not l["atendido"]]
    if not fora:
        tabela = "; ".join(f"{l['limite']} no {nome_da_base(l['base'])}: {valor_do_limite(l)} ({l['faixa']})"
                           for l in limites)
        return [f"As conferências numéricas ficaram dentro dos limites escritos antes: {tabela}. Nenhuma imagem foi "
                "aberta, e uma geometria errada que seja numericamente plausível não é detectada por essas "
                "conferências."]
    return [(f"O limite {l['limite']} não foi atendido no {nome_da_base(l['base'])} ({valor_do_limite(l)} contra "
             f"{l['faixa']}). "
             + ("O X03 não rodou." if l["base"] == base_de_treino else "A base ficou fora da avaliação do X03.")
             + " Os limites não foram ajustados.") for l in fora]


def frase_outro_controle(controle: str, nome: str, k: int) -> str:
    """Item 4 da seção 7.2: um dos controles CG3 a CG6 falhou."""
    return (f"O controle {controle} falhou em {_quantos(k, 'imagem', 'imagens')} do {nome_da_base(nome)} "
            f"({DESCRICAO_DOS_CONTROLES[controle]}; lista em `resumo.json`). A leitura do rastro do pipeline feita "
            "por este bloco não confere com o que o próprio open-iris calcula. A geometria gravada não foi usada e o "
            "X03 não rodou.")


def frase_geometria_recusada(por_base: Mapping[str, int]) -> str:
    """Item 5 da seção 7.2: imagens em que o open-iris calcula a geometria e a acusa de inconsistente."""
    a, b, c = (int(por_base.get(nome, 0)) for nome in ("thousand", "interval", "lamp"))
    frase = (f"Em {_quantos(a + b + c, 'imagem', 'imagens')} ({_n(a)} do Thousand, {_n(b)} do Interval e {_n(c)} do "
             "Lamp) o pipeline calculou a geometria e em seguida a acusou de inconsistente (pupila com menos de 1 px "
             "ou íris com menos de 50 px de diâmetro, pupila maior ou igual à íris ou centro da pupila fora da íris). "
             "Pela definição fixada antes, elas têm geometria e entram nos braços S.")
    if a == 0:
        return frase + " Nenhuma é do Thousand; elas só entram na avaliação."
    return frase + (" As do Thousand entram também no treino ou na validação dos folds em que caem; o relatório do "
                    "X03 diz em quais.")


def conferir_palavras(texto: str) -> None:
    """Seção 7.1: o texto deste bloco não usa as expressões reservadas ou vedadas."""
    achadas = sorted({padrao for padrao in PROIBIDAS if re.search(padrao, texto, flags=re.IGNORECASE)})
    if achadas:
        raise base.ErroExtensao(f"o relatório usa expressões que a seção 7.1 da especificação veda: {achadas}")


# =============================================================================
# Contexto e controle CG0
# =============================================================================

@dataclass
class Contexto:
    """O que as etapas compartilham: execução, parâmetros e bases pedidas, na ordem da especificação."""

    ex: ExecucaoX02
    p: Mapping[str, Any]
    bases: dict[str, Base]
    nomes: list[str]

    @property
    def entradas_fixas(self) -> bool:
        """Os valores fixados para os dados reais (hashes, linhas e contagens esperadas) não valem na fumaça."""
        return confere_entradas_fixas(self.ex)


def controle_das_entradas(ctx: Contexto) -> None:
    """CG0, parte das entradas: SHA-256 dos manifestos e dos ``codes.npz``, e a ordem de ``image_ids``."""
    ex, p = ctx.ex, ctx.p
    ex.controle("CG0: pontos do contorno (parâmetros e trabalhador)", int(p["formas"]["pontos_do_contorno"]),
                int(trab.N_PONTOS))
    ex.controle("CG0: forma da íris normalizada (parâmetros e trabalhador)",
                [int(v) for v in p["formas"]["iris_normalizada"]], list(trab.FORMA_NORMALIZADA))
    for nome, b in ctx.bases.items():
        ex.controle(f"CG0: ordem de image_ids de codes.npz igual à do manifesto, {nome}",
                    bool(np.array_equal(b.ids, _txt(b.ref["image_ids"]))), True, fonte=str(b.caminho_codes))
        if b.ref["ok"].any():
            ex.controle(f"CG0: code_shape da extração registrada, {nome}", list(b.ref["code_shape"]),
                        [int(v) for v in p["extracao"]["code_shape"]], fonte=str(b.caminho_codes))
        entrada = (p.get("entradas") or {}).get(nome) or {}
        if not confere_entradas_fixas(ex) or not entrada:
            ex.nao_se_aplica(f"CG0: SHA-256 das entradas, {nome}", "perfil de fumaça ou base sem hash fixado")
            continue
        ex.controle(f"CG0: imagens no manifesto, {nome}", len(b), int(entrada["imagens"]), fonte=ESPECIFICACAO)
        ex.controle(f"CG0: SHA-256 do manifesto, {nome}", base.sha256_arquivo(b.caminho_manifesto),
                    str(entrada["manifest_sha256"]), fonte="data/manifests/registro_sha256.txt")
        ex.controle(f"CG0: SHA-256 de codes.npz, {nome}", base.sha256_arquivo(b.caminho_codes),
                    str(entrada["codes_sha256"]), fonte=ESPECIFICACAO)
        if b.meta.get("fingerprint") is not None:
            ex.controle(f"CG0: impressão digital da extração registrada, {nome}", str(b.meta["fingerprint"]),
                        str(p["ambiente_openiris"]["impressao_digital_padrao"]), fonte=str(b.caminho_codes))


def controle_do_ambiente(ctx: Contexto, info: Mapping[str, Any], origem: str) -> None:
    """CG0, parte do ambiente: versões e hashes iguais aos de ``configs/extensao_a1.yaml``."""
    ex, amb = ctx.ex, ctx.p["ambiente_openiris"]
    versoes = info["info"]
    # Seção 5.1, CG0: "versões e hashes de 4.1"; a tabela da seção 4.1 lista também OpenCV, numpy e Python.
    for chave, alvo in (("open_iris", amb["versao_open_iris"]), ("onnxruntime", amb["versao_onnxruntime"]),
                        ("opencv", amb["versao_opencv"]), ("numpy", amb["versao_numpy"]),
                        ("python", amb["versao_python"]),
                        ("pipeline_config_sha256", amb["pipeline_config_sha256"]),
                        ("segmentation_model", amb["modelo_segmentacao"]),
                        ("segmentation_model_sha256", amb["modelo_segmentacao_sha256"])):
        ex.controle(f"CG0: {chave} ({origem})", str(versoes[chave]), str(alvo), fonte="configs/extensao_a1.yaml")
    if versoes.get("segmentation_model_bytes") is not None and amb.get("modelo_segmentacao_bytes") is not None:
        ex.controle(f"CG0: tamanho do modelo de segmentação em bytes ({origem})", int(versoes["segmentation_model_bytes"]),
                    int(amb["modelo_segmentacao_bytes"]), fonte="configs/extensao_a1.yaml")
    ex.controle(f"CG0: SHA-256 de openiris_extract.py ({origem})", str(info["hashes"]["sha256_openiris_extract"]),
                str(amb["openiris_extract_sha256"]), fonte="configs/extensao_a1.yaml")
    ex.controle(f"CG0: openiris_extract.py carregado pelo trabalhador é o desta cópia ({origem})",
                str(info["hashes"]["sha256_openiris_extract"]), base.sha256_arquivo(Path(trab.OE.__file__)))
    ex.controle(f"CG0: trabalhador que respondeu é o desta cópia ({origem})",
                str(info["hashes"]["sha256_trabalhador"]), base.sha256_arquivo(caminho_trabalhador()))
    if "pipeline" not in info:
        return
    pipe = info["pipeline"]
    ex.controle(f"CG0: impressão digital padrão do ambiente ({origem})", str(info["impressao_digital_padrao"]),
                str(amb["impressao_digital_padrao"]), fonte="configs/extensao_a1.yaml")
    ex.controle(f"CG0: ordem dos nós do pipeline ({origem})", [n["nome"] for n in pipe["nos"]], ordem_dos_nos(ctx.p),
                fonte="pipeline.yaml do open-iris instalado")
    ex.controle(f"CG0: validadores ligados, nenhum desligado ({origem})", list(pipe["disabled_qa"]), [])
    ex.controle(f"CG0: uma thread ONNX ({origem})", int(pipe["intra_op_num_threads"]), 1)
    sem_gravador = [n["nome"] for n in pipe["nos"] if not n["retornos"] or n["retornos"][0] != "NodeResultsWriter"]
    ex.controle(f"CG0: o gravador do rastro é o primeiro retorno de chamada de cada nó ({origem})", sem_gravador, [])


# =============================================================================
# Etapa ``piloto``
# =============================================================================

def recusar_sobre_conferencia(ex: ExecucaoX02) -> None:
    anterior = common.read_json(ex.dir_saida / "PROCEDENCIA.json", default=None)
    if ex.oficial and isinstance(anterior, dict) and anterior.get("concluida"):
        raise base.ErroExtensao(
            f"{ex.dir_saida} já tem a procedência da etapa conferir concluída: uma nova extração exige adendo datado "
            "e a saída anterior guardada à parte")


def conferir_liberacao(ex: ExecucaoX02, p: Mapping[str, Any]) -> str:
    """Registra a nota que libera a leitura de ``data/raw`` pelo pipeline (seção 11, ponto 1); sem ela, não roda."""
    nota = p.get("liberacao_do_autor_data_raw")
    if not nota or not (Path(ex.cfg.project_root) / str(nota)).is_file():
        raise base.ErroExtensao(
            "as etapas piloto e extrair leem data/raw pelo pipeline do open-iris e só rodam com o registro da "
            f"liberação do autor: liberacao_do_autor_data_raw = {nota!r} não aponta para uma nota existente")
    ex.entrada(str(nota))
    return str(nota)


def pasta_da_base(ex: ExecucaoX02, nome: str, piloto: bool = False) -> Path:
    return ex.caminho_artefato(f"{'piloto/' if piloto else ''}{nome}/.x").parent


def explicar_codigo(codigo: int) -> str:
    return (f"código {codigo} (3: ambiente recusado antes da primeira imagem; 5: o controle bit a bit divergiu num "
            "bloco; 6: parada por hash, leitura, forma, infraestrutura, queda ou tempo; 130/143: interrompida)")


def etapa_piloto(ctx: Contexto, sem_recusa: bool) -> dict[str, Any]:
    """Etapa ``piloto`` (seção 4.2.4): 50 imagens, 1 processo, subpasta própria, e os três critérios."""
    ex, p = ctx.ex, ctx.p
    par = p["piloto"]
    recusar_sobre_conferencia(ex)
    controle_das_entradas(ctx)
    nota = conferir_liberacao(ex, p)
    escolhidas, falhas = linhas_do_piloto(p, ctx.bases)
    n_total = sum(len(v) for v in escolhidas.values())
    if ctx.entradas_fixas:
        ex.controle("piloto: número de imagens", n_total, int(par["n_imagens"]), fonte=ESPECIFICACAO)
        esperadas = par["falhas_de_vetorizacao"]["linhas_esperadas"]
        if esperadas is not None:  # nulo na versão pública
            ex.controle("piloto: linhas das falhas de vetorização", falhas, [int(v) for v in esperadas],
                        fonte=ESPECIFICACAO)
        for nome in ctx.nomes:  # as mesmas linhas já gravadas no .json de cada cache
            meta_cache = cache_paths(ex.cfg, nome)[1]
            gravadas = ex.json_entrada(meta_cache).get("canary_rows")
            ex.controle(f"piloto: linhas de canário iguais às do cache, {nome}",
                        canary_rows(len(ctx.bases[nome]), int(par["linhas_canario_por_base"])),
                        [int(v) for v in gravadas], fonte=str(meta_cache))
    maquina = conferir_lancamento(ex.cfg, p, sem_recusa)
    info = informacao_do_trabalhador(ex, p)
    controle_do_ambiente(ctx, info, "piloto")
    resumo: dict[str, Any] = {"etapa": "piloto", "liberacao_do_autor": nota, "maquina": maquina,
                              "impressao_digital": info["impressao_digital"], "linhas": escolhidas, "execucoes": {}}
    # "Tempo médio do piloto" (critério c) é o tempo total do trabalhador por imagem (conferência dos bytes,
    # decodificação, pipeline e leitura do rastro), que é o que a extração completa gasta por imagem; o tempo só da
    # chamada do pipeline fica ao lado, em segundos_por_imagem_pipeline.
    imagens, tempos, tempos_pipeline, tamanho, picos, divergiu = [], {}, {}, {}, [], False
    for nome in ctx.nomes:
        pasta = pasta_da_base(ex, nome, piloto=True)
        codigo = lancar_trabalhador(ex, p, nome, pasta, escolhidas[nome], int(par["workers"]))
        resumo["execucoes"][nome] = {"codigo_de_saida": int(codigo), "n_imagens": len(escolhidas[nome])}
        ext = ler_extracao(nome, pasta)
        if codigo == trab.SAIDA_DIVERGENCIA and ext.divergencias:
            divergiu = True
            for tabela in ext.divergencias:
                imagens += [{**l, "tem_geometria": None} for l in linhas_da_divergencia(ctx.bases[nome], tabela, p)]
            # Seções 4.11 e 11 (pontos 10 e 20): qualquer divergência do controle bit a bit para o X02. As bases
            # seguintes do piloto não são lançadas; continuar só para contar divergências exige decisão do autor.
            break
        if codigo != 0 or ext.conclusao is None:
            resumo["erro"] = f"o piloto da base {nome} terminou com {explicar_codigo(codigo)}"
            ex.falhar_com_resumo(resumo)
            raise base.ErroExtensao(resumo["erro"] + ". Nada foi dado como concluído.")
        ms, ms_pipeline, bytes_ = [], [], 0
        for caminho in ext.blocos:
            ex.anotar_artefato(caminho)
            bloco = ler_bloco(caminho)
            bytes_ += caminho.stat().st_size
            ms += [float(v) for v in bloco["total_ms"]]
            ms_pipeline += [float(v) for v in bloco["extract_ms"]]
            geo = {int(r): bool(t) for r, t in zip(bloco["linhas"], bloco["tem_geometria"])}
            imagens += [{**l, "tem_geometria": geo[l["linha"]]} for l in linhas_do_controle(ctx.bases[nome], bloco, p)]
        tempos[nome] = float(np.mean(ms)) / 1000.0 if ms else math.nan
        tempos_pipeline[nome] = float(np.nanmean(ms_pipeline)) / 1000.0 if ms_pipeline else math.nan
        tamanho[nome] = bytes_ / max(len(ms), 1)
        picos += [float(s.get("pico_rss_filhos_mb") or 0.0) for s in ext.segmentos if s.get("evento") == "fim"]
        resumo["execucoes"][nome]["segmentos"] = ext.segmentos
    regra = par["falhas_de_vetorizacao"]
    nas_falhas = sum(1 for l in imagens if l["base"] == str(regra["base"]) and l["linha"] in falhas and l["tem_geometria"])
    criterios = criterios_do_piloto(
        n_imagens=len(imagens), n_identicas=sum(1 for l in imagens if l["identica"]),
        n_com_geometria=sum(1 for l in imagens if l["tem_geometria"]), n_geometria_nas_falhas=nas_falhas,
        segundos_por_imagem=tempos, imagens_por_base={nome: len(ctx.bases[nome]) for nome in ctx.nomes},
        processos=int(par["processos_da_execucao_completa"]), limite_h=float(par["duracao_maxima_h"]))
    if divergiu:
        criterios.update(a_controle_bit_a_bit=False, aprovado=False)
    piloto = {
        "etapa": "piloto", "oficial": ex.oficial, "codigo_id": ex.codigo_id,
        "impressao_digital": info["impressao_digital"], "n_imagens": len(imagens),
        "n_identicas": sum(1 for l in imagens if l["identica"]),
        "n_com_geometria": sum(1 for l in imagens if l["tem_geometria"]),
        "n_com_geometria_esperado": int(par["n_com_geometria_esperado"]) if ctx.entradas_fixas else None,
        "linhas_das_falhas_de_vetorizacao": falhas, "n_geometria_nas_falhas_de_vetorizacao": nas_falhas,
        "segundos_por_imagem": tempos, "segundos_por_imagem_pipeline": tempos_pipeline,
        "bytes_gravados_por_imagem": tamanho,
        "memoria_de_pico_mb_por_processo": max(picos) if picos else None, "criterios": criterios,
        "maquina": maquina, "imagens": [{k: l[k] for k in ("base", "linha", "image_id", "ok_registrado", "ok_novo",
                                                           "identica", "tem_geometria")} for l in imagens],
        "nota": ("segundos_por_imagem é o tempo médio do trabalhador por imagem com 1 processo (conferência dos "
                 "bytes, decodificação, pipeline e leitura do rastro) e entra no critério (c); "
                 "segundos_por_imagem_pipeline é só a chamada do pipeline. Nenhum dos dois é medida de latência."),
    }
    ex.json("piloto.json", piloto)
    resumo.update(criterios=criterios, n_imagens=len(imagens))
    ex.finalizar(resumo)
    log.info("piloto: %d imagens; critérios (a) %s, (b) %s, (c) %s; duração projetada de %.1f h; %s",
             len(imagens), criterios["a_controle_bit_a_bit"], criterios["b_geometria_gravada"],
             criterios["c_duracao_projetada"], criterios["duracao_projetada_h"],
             "a execução completa pode partir" if criterios["aprovado"] else "a execução completa NÃO parte")
    return piloto


# =============================================================================
# Etapa ``extrair``
# =============================================================================

def conferir_piloto(ex: ExecucaoX02, impressao: str) -> dict:
    """Seção 4.2.4: a execução completa só parte com os três critérios do piloto atendidos, com este mesmo código."""
    caminho = ex.dir_bloco / "piloto.json"
    if not caminho.is_file():
        raise base.ErroExtensao(f"a execução completa só parte depois do piloto: {caminho} não existe (rode --etapa piloto)")
    piloto = ex.json_entrada(caminho)
    criterios = piloto.get("criterios") or {}
    if not criterios.get("aprovado"):
        raise base.ErroExtensao(
            "o piloto não atendeu aos três critérios da seção 4.2.4 da especificação "
            f"(a: {criterios.get('a_controle_bit_a_bit')}, b: {criterios.get('b_geometria_gravada')}, "
            f"c: {criterios.get('c_duracao_projetada')}). Nada é lançado e o caso volta a quem coordena.")
    if str(piloto.get("impressao_digital")) != str(impressao):
        raise base.ErroExtensao(
            f"o piloto foi feito com outra impressão digital ({piloto.get('impressao_digital')}; a de agora é "
            f"{impressao}): o código ou o ambiente mudou depois do piloto. Refaça o piloto.")
    if ex.oficial and not piloto.get("oficial"):
        raise base.ErroExtensao("o piloto gravado não é o da execução oficial")
    return piloto


def etapa_extrair(ctx: Contexto, reducao: int | None, workers: int | None, sem_recusa: bool) -> dict[str, Any]:
    """Etapa ``extrair`` (seção 4.2.1): controles, piloto aprovado e as bases, na ordem da especificação."""
    ex, p = ctx.ex, ctx.p
    recusar_sobre_conferencia(ex)
    controle_das_entradas(ctx)
    nota = conferir_liberacao(ex, p)
    maquina = conferir_lancamento(ex.cfg, p, sem_recusa)
    info = informacao_do_trabalhador(ex, p)
    controle_do_ambiente(ctx, info, "extrair")
    if reducao is None:
        conferir_piloto(ex, str(info["impressao_digital"]))
        escolhidas: dict[str, list[int] | None] = {nome: None for nome in ctx.nomes}
    else:
        escolhidas = dict(linhas_do_rascunho(p, ctx.bases, int(reducao)))
    if reducao is None:
        # Seção 4.2.1 (Ordem): Thousand, depois Interval, depois Lamp. Uma base só é lançada com as anteriores da
        # ordem já concluídas (ou lançadas antes nesta mesma invocação); cortar o Lamp é simplesmente não pedi-lo.
        ordem = [str(v) for v in p["bases"]]
        for nome in ctx.nomes:
            faltam = [anterior for anterior in ordem[:ordem.index(nome)] if anterior not in ctx.nomes
                      and ler_extracao(anterior, Path(ex.dir_artefatos) / anterior).conclusao is None]
            if faltam:
                raise base.ErroExtensao(
                    f"a base {nome} só é extraída depois de {', '.join(faltam)} (ordem da seção 4.2.1: "
                    f"{', '.join(ordem)}). Nada foi lançado.")
    n_processos = int(workers or p["extracao"]["workers"])
    resumo: dict[str, Any] = {
        "etapa": "extrair", "bases": list(ctx.nomes), "rascunho_por_base": reducao, "processos": n_processos,
        "nice": os.nice(0), "liberacao_do_autor": nota, "maquina": maquina,
        "impressao_digital": info["impressao_digital"], "execucoes": {}, "segmentos": {},
        "linhas_do_rascunho": escolhidas if reducao is not None else None,
    }
    for nome in ctx.nomes:
        trava = trava_do_treino(ex.cfg)
        if trava["tomada"]:
            resumo["erro"] = f"a trava do treino foi tomada antes da base {nome}"
            ex.falhar_com_resumo(resumo)
            raise base.ErroExtensao(resumo["erro"] + ": o X02 nunca roda ao lado de um treino. Os blocos concluídos "
                                    "ficam para a retomada.")
        pasta = pasta_da_base(ex, nome)
        inicio = time.time()
        resumo["execucoes"][nome] = {"maquina_antes": condicoes_da_maquina()}
        codigo = lancar_trabalhador(ex, p, nome, pasta, escolhidas[nome], n_processos)
        ext = ler_extracao(nome, pasta)
        resumo["execucoes"][nome].update(codigo_de_saida=int(codigo), segundos=round(time.time() - inicio, 1),
                                         n_blocos=len(ext.blocos))
        resumo["segmentos"][nome] = ext.segmentos
        if codigo != 0 or ext.conclusao is None:
            resumo["erro"] = f"a extração da base {nome} terminou com {explicar_codigo(codigo)}"
            ex.falhar_com_resumo(resumo)
            extra = (" O controle bit a bit divergiu: rode --etapa conferir, que grava controle_bit_a_bit.csv e o "
                     "relatório com a leitura fixada; a extração não é retomada sem decisão do autor e adendo."
                     if codigo == trab.SAIDA_DIVERGENCIA else
                     " Os blocos concluídos ficam para a retomada; nada foi consolidado.")
            raise base.ErroExtensao(resumo["erro"] + "." + extra)
        for caminho in (pasta / "CONCLUIDA.json", pasta / "segmentos.jsonl", pasta / "extract.log"):
            ex.anotar_artefato(caminho)
    ex.finalizar(resumo)
    return resumo


# =============================================================================
# Etapa ``conferir``
# =============================================================================

def situacao_da_extracao(ctx: Contexto, exts: Mapping[str, Extracao]) -> dict[str, Any]:
    """Recusa a conferência de uma extração interrompida; devolve se ela é completa ou reduzida (rascunho).

    Depois de uma base em que o controle bit a bit divergiu, a extração parou (CG1): as bases seguintes não foram
    lançadas e ficam como ``nao_lancadas_depois_da_divergencia``, sem bloco nenhum. Fora disso, uma base sem
    ``CONCLUIDA.json`` e sem tabela de divergência é uma extração interrompida e a conferência é recusada.
    """
    reduzida, divergiu, nao_lancadas = False, False, []
    for nome in ctx.nomes:
        ext = exts[nome]
        reduzida = reduzida or (ext.pasta / "linhas.json").is_file()
        if ext.divergencias:
            divergiu = True
            continue
        if divergiu and ext.conclusao is None and not ext.blocos:
            nao_lancadas.append(nome)
            continue
        if ext.conclusao is None:
            raise base.ErroExtensao(
                f"a extração da base {nome} não terminou ({ext.pasta} não tem CONCLUIDA.json nem tabela de "
                "divergência): retome com --etapa extrair antes de conferir")
        if [Path(c).name for c in ext.blocos] != list(ext.conclusao["blocos"]):
            raise base.ErroExtensao(f"os blocos de {ext.pasta} não são os que CONCLUIDA.json lista")
        reduzida = reduzida or bool(ext.conclusao.get("lista_de_linhas"))
        if not ext.conclusao.get("lista_de_linhas") and int(ext.conclusao["n_imagens"]) != len(ctx.bases[nome]):
            raise base.ErroExtensao(f"a extração da base {nome} cobre {ext.conclusao['n_imagens']} imagens e o "
                                    f"manifesto tem {len(ctx.bases[nome])}")
    return {"reduzida": reduzida, "nao_lancadas_depois_da_divergencia": nao_lancadas}


def imagens_previstas(ext: Extracao, b: Base) -> int:
    """Imagens que a extração da base cobriria: a lista de linhas do rascunho, se houver, ou o manifesto inteiro."""
    arquivo = ext.pasta / "linhas.json"
    if arquivo.is_file():
        return len(json.loads(arquivo.read_text(encoding="utf-8")))
    return len(b)


def localizar_divergencia(ctx: Contexto, controle: Sequence[Mapping[str, Any]]) -> dict | None:
    """Primeira divergência do controle bit a bit, na ordem das bases e dos blocos, com o que veio antes dela."""
    blocos_antes = imagens_antes = 0
    for nome in ctx.nomes:
        da_base = [l for l in controle if l["base"] == nome]
        por_bloco: dict[str, list] = {}
        for l in da_base:
            por_bloco.setdefault(l["bloco"], []).append(l)
        for bloco in sorted(por_bloco):  # os limites no nome têm zeros à esquerda: a ordem do nome é a da execução
            linhas = por_bloco[bloco]
            k = sum(1 for l in linhas if not l["identica"])
            if k:
                return {"base": nome, "bloco": bloco, "k": k, "n_bloco": len(linhas),
                        "no_piloto": all(l["no_bloco_do_piloto"] for l in linhas),
                        "blocos_anteriores": blocos_antes, "imagens_anteriores": imagens_antes,
                        "imagens": [l["image_id"] for l in linhas if not l["identica"]]}
            blocos_antes += 1
            imagens_antes += len(linhas)
    return None


def gravar_indice(ctx: Contexto, b: Base, ext: Extracao, linhas: Sequence[Mapping[str, Any]]) -> Path:
    """``indice.npz`` da base: uma linha por imagem conferida, na ordem do manifesto."""
    ex = ctx.ex
    ordenadas = sorted(linhas, key=lambda l: l["linha"])

    def coluna(chave: str, dtype) -> np.ndarray:
        return np.asarray([l.get(chave, np.nan) if l.get(chave) is not None else np.nan for l in ordenadas], dtype=dtype)

    limites = [tuple(int(v) for v in l["bloco"].split("_")[1:3]) for l in ordenadas]
    meta = {
        "rotulo": ex.rotulo, "bloco": BLOCO, "base": b.nome, "especificacao": ESPECIFICACAO,
        "codigo_id": ex.codigo_id, "impressao_digital": (ext.conclusao or {}).get("impressao_digital"),
        "manifest_sha256": base.sha256_arquivo(b.caminho_manifesto), "codes_sha256": base.sha256_arquivo(b.caminho_codes),
        "n_imagens": len(ordenadas), "n_imagens_no_manifesto": len(b),
        "lista_de_linhas": bool((ext.conclusao or {}).get("lista_de_linhas")),
        "recorte": "cx, cy e R da definição 4.4.1 (centro da caixa do polígono da íris e metade do maior lado)",
        "caixa": "x_min, y_min, x_max, y_max do polígono da íris", "centro": "pupil_x, pupil_y, iris_x, iris_y",
        "marcas": list(MARCAS), "criado_em": common.now_iso(),
    }
    caminho = pasta_da_base(ex, b.nome) / "indice.npz"
    tmp = caminho.with_name("indice.tmp.npz")
    np.savez_compressed(
        tmp,
        image_ids=np.asarray([l["image_id"] for l in ordenadas], dtype=np.str_),
        linhas=np.asarray([l["linha"] for l in ordenadas], dtype=np.int64),
        tem_geometria=np.asarray([l["tem_geometria"] for l in ordenadas], dtype=bool),
        geometria_invalida=np.asarray([l["geometria_invalida"] for l in ordenadas], dtype=bool),
        tem_normalizada=np.asarray([l["tem_normalizada"] for l in ordenadas], dtype=bool),
        ok=np.asarray([l["ok"] for l in ordenadas], dtype=bool),
        error_stage=np.asarray([l["no_de_parada"] for l in ordenadas], dtype=np.str_),
        error_type=np.asarray([l["erro_tipo"] for l in ordenadas], dtype=np.str_),
        error_kind=np.asarray([l["tipo_de_parada"] for l in ordenadas], dtype=np.str_),
        altura=coluna("altura", np.int32), largura=coluna("largura", np.int32),
        caixa=np.stack([coluna(c, np.float64) for c in ("x_min", "y_min", "x_max", "y_max")], axis=1),
        recorte=np.stack([coluna(c, np.float64) for c in ("cx", "cy", "raio")], axis=1),
        centro=np.stack([coluna(c, np.float64) for c in ("pupil_x", "pupil_y", "iris_x", "iris_y")], axis=1),
        orientacao=coluna("orientacao", np.float64),
        razao_pupila_iris=coluna("razao_pupila_iris", np.float64),
        fracao_visivel=coluna("fracao_visivel", np.float64),
        marcas=np.asarray([[bool(l[m]) for m in MARCAS] for l in ordenadas], dtype=bool).reshape(len(ordenadas), len(MARCAS)),
        nomes_das_marcas=np.asarray(MARCAS, dtype=np.str_),
        bloco_inicio=np.asarray([v[0] for v in limites], dtype=np.int32),
        bloco_fim=np.asarray([v[1] for v in limites], dtype=np.int32),
        decod_sha256=np.asarray([l["decod_sha256"] for l in ordenadas], dtype=np.str_),
        meta=np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True)),
    )
    tmp.replace(caminho)
    ex.anotar_artefato(caminho)
    return caminho


def montar_relatorio(ctx: Contexto, d: Mapping[str, Any]) -> str:
    """Corpo do relatório do X02: as frases da seção 7.2, as tabelas resumidas e o que o bloco não permite concluir."""
    ex = ctx.ex
    partes = ["## 1. Controle bit a bit contra a extração registrada (CG1 e CG2)", "", d["frases"]["controle"], ""]
    if d.get("reduzida"):
        partes += ["**Rascunho reduzido:** só as imagens escolhidas pela opção de rascunho foram processadas. As "
                   "contagens, as distribuições e os limites abaixo descrevem essas poucas imagens e não valem como "
                   "conferência das bases.", ""]
    if d.get("bases_nao_executadas"):
        partes += ["Bases não executadas (corte registrado): "
                   + ", ".join(nome_da_base(nome) for nome in d["bases_nao_executadas"]) + ".", ""]
    if d.get("bases_nao_lancadas_depois_da_divergencia"):
        partes += ["Bases não lançadas porque a extração parou na divergência: "
                   + ", ".join(nome_da_base(nome) for nome in d["bases_nao_lancadas_depois_da_divergencia"]) + ".", ""]
    resumo = [l for l in d["controle_resumo"] if l["n_imagens"]]
    partes += [ex.tabela_md(
        ["Base", "Grupo", "Imagens", "Idênticas", "Diferentes", "Nó ou tipo do erro diferente", "Qualidade diferente"],
        [[nome_da_base(l["base"]), l["grupo"], _n(l["n_imagens"]), _n(l["n_identicas"]), _n(l["n_diferentes"]),
          _n(l["n_erro_no_diferente"]), _n(l["n_qualidade_diferente"])] for l in resumo],
        "Controle bit a bit da reextração contra `codes.npz`, por base e grupo (k de n; sem intervalo)"), ""]
    if d.get("parou_em"):
        partes += [f"A conferência parou no controle {d['parou_em']}. Nenhum número de geometria foi gravado.", ""]
        for frase in d["frases"].get("outros_controles", []):
            partes += [frase, ""]
    else:
        partes += ["## 2. Imagens com geometria (definição 4.2.3 e controle CG7)", ""]
        partes += [f"- {frase}" for frase in d["frases"]["contagens"]] + [""]
        partes += [ex.tabela_md(
            ["Base", "Imagens", "Com template", "Com geometria", "Esperado", "Com íris normalizada", "Esperado",
             "Geometria inválida", "Com geometria e sem template", "Recusa de validador", "Geometria recusada"],
            [[nome_da_base(l["base"]), _n(l["imagens"]), _n(l["com_template"]), _n(l["com_geometria"]),
              common.MISSING if l["com_geometria_esperado"] is None else _n(l["com_geometria_esperado"]),
              _n(l["com_normalizada"]),
              common.MISSING if l["com_normalizada_esperado"] is None else _n(l["com_normalizada_esperado"]),
              _n(l["geometria_invalida"]), _n(l["com_geometria_sem_template"]), _n(l["das_quais_recusa_de_validador"]),
              _n(l["das_quais_geometria_recusada"])] for l in d["contagens"]],
            "Contagens por base; o esperado é inferido das falhas registradas (contagens exatas, sem intervalo)"), ""]
        partes += [d["frases"]["geometria_recusada"], ""]
        partes += ["## 3. Conferências numéricas e limites de plausibilidade (seção 4.3)", ""]
        partes += [f"- {frase}" for frase in d["frases"]["plausibilidade"]] + ["", FRASE_DOMINIO, ""]
        partes += [ex.tabela_md(
            ["Base", "Limite", "Valor", "Faixa", "Atendido", *[f"`{m}`" for m in MARCAS]],
            [[nome_da_base(l["base"]), l["limite"], valor_do_limite(l), l["faixa"], "sim" if l["atendido"] else "não",
              *[_n(l[f"n_{m}"]) for m in MARCAS]] for l in d["plausibilidade"]],
            "Limites LP1 a LP3 e contagem de cada marca nas imagens com geometria (os limites não são ajustados)"), ""]
        dist = [l for l in d["distribuicao"] if l["n"]]
        partes += [ex.tabela_md(
            ["Base", "Grandeza", "n", "Mínimo", "p5", "Mediana", "p95", "Máximo"],
            [[nome_da_base(l["base"]), f"`{l['grandeza']}`", _n(l["n"]), _dec(l["minimo"], 3), _dec(l.get("p5"), 3),
              _dec(l.get("mediana"), 3), _dec(l.get("p95"), 3), _dec(l["maximo"], 3)] for l in dist],
            "Distribuição das grandezas da geometria (população inteira, sem intervalo); todos os percentis em "
            "`geometria_distribuicao.csv`"), ""]
        partes += ["## 4. Tempos", "", FRASE_TEMPOS, ""]
        partes += [ex.tabela_md(
            ["Base", "Imagens", "Processos", "Segundos", "Imagens/s", "ms por imagem (pipeline)",
             "Imagens/s na extração registrada", "ms por imagem na extração registrada"],
            [[nome_da_base(l["base"]), _n(l["imagens"]), l["processos"], _dec(l["segundos"], 1),
              _dec(l["imagens_por_segundo"], 2), _dec(l["ms_por_imagem_pipeline"], 0),
              _dec(l["imagens_por_segundo_registrada"], 2), _dec(l["ms_por_imagem_pipeline_registrada"], 0)]
             for l in d["tempos"]],
            "Tempos da reextração ao lado dos da extração registrada (descritivo, sem intervalo)"), ""]
        partes += ["## 5. Situação para o X03", ""]
        x03 = d["x03"]
        partes += [("Pelos controles e pelos limites deste bloco, o X03 pode começar."
                    if x03["pode_comecar"] else "O X03 não pode começar: " + "; ".join(x03["motivos"]) + "."), ""]
        if x03["bases_fora_da_avaliacao"]:
            partes += ["Bases fora da avaliação do X03: "
                       + ", ".join(nome_da_base(n) for n in x03["bases_fora_da_avaliacao"]) + ".", ""]
    partes += ["## O que este bloco não permite concluir", ""] + [f"- {t}" for t in NAO_PERMITE] + [""]
    partes += ["As máscaras e a íris normalizada gravadas pelo bloco são dados derivados das imagens: ficam só na "
               "pasta de artefatos, fora do Git, e não foram convertidas em imagem, exibidas ou descritas. Os "
               "arquivos `controle_bit_a_bit.csv` e `geometria_por_imagem.csv` trazem números por imagem; se entram "
               "no Git e se podem ser divulgados é decisão do autor.", ""]
    corpo = "\n".join(partes)
    conferir_palavras(corpo)
    return corpo


def etapa_conferir(ctx: Contexto) -> dict[str, Any]:
    """Etapa ``conferir``: CG0, CG1 e CG2 refeitos, índice, CG3 a CG7, seção 4.3, tabelas e relatório."""
    ex, p = ctx.ex, ctx.p
    controle_das_entradas(ctx)
    exts = {nome: ler_extracao(nome, pasta_da_base(ex, nome)) for nome in ctx.nomes}
    situacao = situacao_da_extracao(ctx, exts)
    reduzida = bool(situacao["reduzida"])
    for nome, ext in exts.items():
        for caminho in (ext.pasta / "segmentos.jsonl", ext.pasta / "extract.log", ext.pasta / "CONCLUIDA.json",
                        *ext.divergencias):
            if caminho.is_file():
                ex.entrada(caminho)
        if ext.conclusao is not None:
            controle_do_ambiente(ctx, {"info": ext.conclusao["versoes"], "hashes": ext.conclusao}, f"extração, {nome}")
            ex.controle(f"CG0: manifesto usado na extração, {nome}", str(ext.conclusao["manifest_sha256"]),
                        base.sha256_arquivo(ctx.bases[nome].caminho_manifesto))
            ex.controle(f"CG0: codes.npz usado na extração, {nome}", str(ext.conclusao["referencia_sha256"]),
                        base.sha256_arquivo(ctx.bases[nome].caminho_codes))
    for nome in ("piloto.json", "etapas/piloto/PROCEDENCIA.json", "etapas/extrair/PROCEDENCIA.json"):
        if (ex.dir_bloco / nome).is_file():
            ex.entrada(ex.dir_bloco / nome)
    if ex.oficial and bool(ex.perfil["is_result"]):
        anterior = common.read_json(ex.dir_bloco / "etapas" / "extrair" / "PROCEDENCIA.json", default={}) or {}
        ex.controle("procedência de extrair: execução oficial", bool(anterior.get("oficial")), True)

    # CG1 e CG2, refeitos aqui a partir dos blocos (e da tabela do bloco em que o trabalhador parou, se houver).
    controle: list[dict] = []
    geometria: dict[str, list[dict]] = {nome: [] for nome in ctx.nomes}
    extract_ms: dict[str, list[float]] = {nome: [] for nome in ctx.nomes}
    impressoes = set()
    for nome in ctx.nomes:
        b, ext = ctx.bases[nome], exts[nome]
        for caminho in ext.blocos:
            ex.entrada(caminho)
            bloco = ler_bloco(caminho)
            impressoes.add(bloco["fingerprint"])
            controle += linhas_do_controle(b, bloco, p)
            if not any(e.divergencias for e in exts.values()):
                geometria[nome] += geometria_do_bloco(b, bloco, p)
                extract_ms[nome] += [float(v) for v in bloco["extract_ms"]]
            del bloco
        for tabela in ext.divergencias:
            controle += linhas_da_divergencia(b, tabela, p)
    ex.controle("CG0: uma única impressão digital nos blocos", len(impressoes) <= 1, True)
    resumo_cg = resumo_do_controle(controle, ctx.nomes)
    ex.tabela("controle_bit_a_bit.csv", controle, COLUNAS["controle_bit_a_bit.csv"])
    ex.tabela("controle_resumo.csv", resumo_cg, COLUNAS["controle_resumo.csv"])

    divergencia = localizar_divergencia(ctx, controle)
    n_cg2 = sum(1 for l in controle if l["identica"] and not (l["erro_tipo_igual"] and l["erro_no_igual"]
                                                              and l["qualidade_igual"]))
    processos = sorted({int(s["processos"]) for e in exts.values() for s in e.segmentos
                        if s.get("evento") == "inicio" and s.get("processos") is not None})
    desfecho, frase = frase_controle({
        "n_imagens": len(controle),
        "n_previstas": sum(imagens_previstas(exts[nome], ctx.bases[nome]) for nome in ctx.nomes),
        "n_bases": len(ctx.nomes), "processos": max(processos) if processos else int(p["extracao"]["workers"]),
        "n_piloto": sum(1 for l in controle if l["no_bloco_do_piloto"]), "divergencia": divergencia, "n_cg2": n_cg2,
    })
    nao_executadas = [nome for nome in p["bases"] if nome not in ctx.nomes]
    dados: dict[str, Any] = {
        "reduzida": reduzida, "bases": list(ctx.nomes), "bases_nao_executadas": nao_executadas,
        "bases_nao_lancadas_depois_da_divergencia": situacao["nao_lancadas_depois_da_divergencia"],
        "controle_resumo": resumo_cg, "desfecho_do_controle": desfecho, "divergencia": divergencia,
        "frases": {"controle": frase}, "segmentos": {nome: exts[nome].segmentos for nome in ctx.nomes},
        "codigo_id_da_extracao": sorted({str(s.get("codigo_id")) for e in exts.values() for s in e.segmentos
                                         if s.get("evento") == "inicio"}),
    }

    def encerrar_com_falha(nome_do_controle: str, obtido: Any, esperado: Any) -> None:
        """Grava o relatório e o resumo do desfecho adverso e só então registra o controle que para a execução."""
        dados["parou_em"] = nome_do_controle.split(":")[0]
        dados["x03"] = {"pode_comecar": False, "motivos": [f"o controle {dados['parou_em']} falhou"],
                        "bases_na_avaliacao": [], "bases_fora_da_avaliacao": list(ctx.nomes)}
        ex.relatorio("X02: geometria da íris pelo open-iris e controle bit a bit", montar_relatorio(ctx, dados),
                     especificacao=ESPECIFICACAO)
        ex.json("resumo.json", {k: v for k, v in dados.items() if k != "controle_resumo"})
        ex.controle(nome_do_controle, obtido, esperado, fonte=ESPECIFICACAO)

    if divergencia is not None:  # CG1: o X02 parou no fim do bloco; o X03 não começa
        encerrar_com_falha("CG1: imagens que diferem da extração registrada (bit a bit)",
                           sum(1 for l in controle if not l["identica"]), 0)
    ex.controle("CG1: imagens que diferem da extração registrada (bit a bit)", 0, 0, fonte=ESPECIFICACAO)
    cg2_ok = ex.anotar_controle("CG2: imagens com nó, tipo do erro ou campo de qualidade diferente do registro", n_cg2,
                                0, n_cg2 == 0, fonte=ESPECIFICACAO,
                                observacao="não interrompe a extração; impede o início do X03 até o autor decidir")

    # CG3 a CG6: a leitura do rastro confere com o que o próprio open-iris calcula.
    falhas_cg: dict[str, dict[str, list[str]]] = {}
    for chave, nome_do_controle in (("cg3", "CG3"), ("cg4", "CG4"), ("cg5", "CG5"), ("cg6", "CG6")):
        for nome in ctx.nomes:
            ruins = [l["image_id"] for l in geometria[nome] if l.get(chave) is False]
            if ruins:
                falhas_cg.setdefault(nome_do_controle, {})[nome] = ruins
    dados["controles_cg3_a_cg6"] = {
        c: {"n_conferidas": sum(1 for nome in ctx.nomes for l in geometria[nome] if l.get(c.lower()) is not None),
            "falhas": falhas_cg.get(c, {})} for c in ("CG3", "CG4", "CG5", "CG6")}
    if falhas_cg:
        dados["frases"]["outros_controles"] = [frase_outro_controle(c, nome, len(ids))
                                               for c, por_base in falhas_cg.items() for nome, ids in por_base.items()]
        primeiro = sorted(falhas_cg)[0]
        encerrar_com_falha(f"{primeiro}: imagens em que {DESCRICAO_DOS_CONTROLES[primeiro]} não vale",
                           sum(len(v) for v in falhas_cg[primeiro].values()), 0)
    for c in ("CG3", "CG4", "CG5", "CG6"):
        ex.controle(f"{c}: imagens em que {DESCRICAO_DOS_CONTROLES[c]} não vale", 0, 0, fonte=ESPECIFICACAO)

    # Índices, contagens (CG7), plausibilidade (seção 4.3), distribuições, tempos e auditoria sugerida.
    completa = ctx.entradas_fixas and not reduzida
    contagens, limites, dist, tempos, auditoria, cg7 = [], [], [], [], [], {}
    for nome in ctx.nomes:
        b, linhas = ctx.bases[nome], geometria[nome]
        gravar_indice(ctx, b, exts[nome], linhas)
        contagem = contagens_da_base(b, linhas, p, completa)
        contagens.append(contagem)
        esp_geo, esp_norm = geometria_esperada(b, p)
        regra = p["geometria_recusada"]
        esp_recusada = (~b.ref["ok"] & (b.ref["error_stage"] == str(regra["error_stage"]))
                        & (b.ref["error_type"] == str(regra["error_type"])))
        difere = {  # CG7: a diferença é relatada com a lista de imagens, nas três contagens
            "com_geometria": [l["image_id"] for l in linhas if l["tem_geometria"] != bool(esp_geo[l["linha"]])],
            "com_normalizada": [l["image_id"] for l in linhas if l["tem_normalizada"] != bool(esp_norm[l["linha"]])],
            "geometria_recusada": [l["image_id"] for l in linhas
                                   if bool(l["geometria_recusada"]) != bool(esp_recusada[l["linha"]])],
        }
        cg7[nome] = {"imagens_que_diferem_do_inferido": difere}
        for chave in ("com_geometria", "com_normalizada"):
            alvo = contagem[f"{chave}_esperado"]
            if alvo is None:
                ex.nao_se_aplica(f"CG7: {chave}, {nome}", "rascunho reduzido ou perfil sem contagem esperada")
            else:
                ex.anotar_controle(f"CG7: {chave}, {nome}", contagem[chave], int(alvo), contagem[chave] == int(alvo),
                                   fonte=ESPECIFICACAO, observacao="as esperadas são inferências; não para a execução")
        if contagem["geometria_recusada_esperado"] is not None:
            ex.anotar_controle(f"CG7: geometria_recusada, {nome}", contagem["das_quais_geometria_recusada"],
                               int(contagem["geometria_recusada_esperado"]),
                               contagem["das_quais_geometria_recusada"] == int(contagem["geometria_recusada_esperado"]),
                               fonte=ESPECIFICACAO, observacao="as esperadas são inferências; não para a execução")
        da_base = limites_de_plausibilidade(nome, linhas, p["plausibilidade"])
        limites += da_base
        for l in da_base:
            ex.anotar_controle(f"{l['limite']}: {nome}", l["valor"], l["faixa"], l["atendido"], fonte=ESPECIFICACAO,
                               observacao="limite de plausibilidade; decide se o X03 usa a base")
        dist += distribuicoes(nome, linhas, p["percentis"])
        tempos.append(tempos_da_base(b, exts[nome], extract_ms[nome]))
        auditoria += auditoria_sugerida(nome, linhas, p["auditoria"])

    colunas_contagens = [*COLUNAS["contagens.csv"],
                         *[c for c in contagens[0] if c.startswith(("parou_em_", "com_geometria_parou_em_"))]]
    for c in sorted({c for l in contagens for c in l} - set(colunas_contagens)):
        colunas_contagens.append(c)
    ex.tabela("contagens.csv", contagens, colunas_contagens)
    ex.tabela("geometria_por_imagem.csv", [l for nome in ctx.nomes for l in geometria[nome]],
              COLUNAS["geometria_por_imagem.csv"])
    ex.tabela("geometria_distribuicao.csv", dist, COLUNAS["geometria_distribuicao.csv"])
    ex.tabela("plausibilidade.csv", limites, COLUNAS["plausibilidade.csv"])
    ex.tabela("tempos.csv", tempos, COLUNAS["tempos.csv"])
    ex.tabela("auditoria_sugerida.csv", auditoria, COLUNAS["auditoria_sugerida.csv"])

    treino = str(p["bases"][0])
    fora = sorted({l["base"] for l in limites if not l["atendido"]})
    motivos = []
    if not cg2_ok:
        motivos.append("o motivo da falha ou um campo de qualidade diverge do registro (CG2), e o caso vai ao autor")
    if treino in fora:
        motivos.append(f"um limite de plausibilidade não foi atendido no {nome_da_base(treino)}")
    if treino not in ctx.nomes:
        motivos.append(f"a geometria do {nome_da_base(treino)} não foi extraída")
    if reduzida:
        motivos.append("rascunho reduzido, que não é a execução do bloco")
    dados.update(
        contagens=contagens, plausibilidade=limites, distribuicao=dist, tempos=tempos, cg7=cg7,
        n_auditoria_sugerida=len(auditoria),
        x03={"pode_comecar": not motivos, "motivos": motivos,
             "bases_na_avaliacao": [n for n in ctx.nomes if n not in fora],
             "bases_fora_da_avaliacao": [n for n in fora if n != treino]},
    )
    recusadas = {nome: next(c["das_quais_geometria_recusada"] for c in contagens if c["base"] == nome)
                 for nome in ctx.nomes}
    dados["frases"].update(
        contagens=[frase_contagem(c["base"], c["com_geometria"], c["imagens"], c["com_geometria_esperado"])
                   for c in contagens],
        plausibilidade=frases_plausibilidade(limites, treino),
        geometria_recusada=frase_geometria_recusada(recusadas),
        dominio=FRASE_DOMINIO, tempos=FRASE_TEMPOS,
    )
    ex.relatorio("X02: geometria da íris pelo open-iris e controle bit a bit", montar_relatorio(ctx, dados),
                 especificacao=ESPECIFICACAO)
    ex.json("resumo.json", {k: v for k, v in dados.items() if k != "controle_resumo"})
    ex.finalizar({"etapa": "conferir", "bases": list(ctx.nomes), "reduzida": reduzida,
                  "desfecho_do_controle": desfecho, "segmentos": dados["segmentos"],
                  "codigo_id_da_extracao": dados["codigo_id_da_extracao"], "x03": dados["x03"],
                  "com_geometria": {c["base"]: c["com_geometria"] for c in contagens}})
    return dados


# =============================================================================
# Linha de comando
# =============================================================================

def criar_parser():
    # DESVIO DA ESPECIFICAÇÃO: as opções --rascunho-por-base, --workers e --rascunho-sem-recusa-de-maquina não
    # estão na especificação. Existem só para o ensaio de rascunho em poucas imagens, são recusadas sem --rascunho
    # e ficam registradas na procedência; a execução oficial roda como a seção 4.2.1 fixa.
    parser = base.criar_parser(BLOCO, DESCRICAO)
    parser.add_argument("--etapa", required=True, choices=ETAPAS,
                        help="piloto (50 imagens), extrair (roda o open-iris nas bases) ou conferir (controles, "
                             "índices, tabelas e relatório)")
    parser.add_argument("--bases", nargs="+", default=None,
                        help="bases das etapas extrair e conferir (padrão: todas; a ordem é sempre a da especificação)")
    parser.add_argument("--rascunho-por-base", type=int, default=None,
                        help="SÓ COM --rascunho, na etapa extrair: até N imagens por base, a primeira de cada "
                             "situação da extração registrada (dispensa o piloto)")
    parser.add_argument("--workers", type=int, default=None,
                        help="SÓ COM --rascunho, na etapa extrair: processos (a execução oficial usa extracao.workers)")
    parser.add_argument("--rascunho-sem-recusa-de-maquina", action="store_true",
                        help="SÓ COM --rascunho: registra as condições da máquina, mas não recusa a partida por elas")
    return parser


@cli_errors
def main(argv: list[str] | None = None) -> int:
    args = criar_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    p = base.carregar_parametros(cfg, BLOCO)
    if bool(common.profile_info(cfg)["is_result"]):
        conferir_travas(cfg, p)  # recusa no perfil completo, inclusive em rascunho, sem a especificação fixada
    so_rascunho = (args.rascunho_por_base is not None or args.workers is not None
                   or args.rascunho_sem_recusa_de_maquina)
    if args.rascunho is None and so_rascunho:
        raise base.ErroExtensao("--rascunho-por-base, --workers e --rascunho-sem-recusa-de-maquina só valem com "
                                "--rascunho: a execução oficial do X02 roda como a especificação fixa")
    if args.etapa != "extrair" and (args.rascunho_por_base is not None or args.workers is not None):
        raise base.ErroExtensao("--rascunho-por-base e --workers são da etapa extrair")
    if args.etapa == "conferir" and args.rascunho_sem_recusa_de_maquina:
        raise base.ErroExtensao("--rascunho-sem-recusa-de-maquina é das etapas piloto e extrair")
    if args.rascunho_por_base is not None and args.rascunho_por_base <= 0:
        raise base.ErroExtensao("--rascunho-por-base tem de ser positivo")
    todas = [str(v) for v in p["bases"]]
    if args.bases is not None:
        if args.etapa == "piloto":
            raise base.ErroExtensao("a etapa piloto usa sempre as três bases (seção 4.2.4)")
        desconhecidas = sorted(set(args.bases) - set(todas))
        if desconhecidas:
            raise base.ErroExtensao(f"bases desconhecidas: {desconhecidas} (opções: {', '.join(todas)})")
    nomes = [nome for nome in todas if args.bases is None or nome in args.bases]
    ex = ExecucaoX02(cfg, p, args.rascunho, args.etapa)
    try:
        ctx = Contexto(ex=ex, p=p, bases=carregar_bases(ex, p, nomes), nomes=nomes)
        if args.etapa == "piloto":
            etapa_piloto(ctx, bool(args.rascunho_sem_recusa_de_maquina))
        elif args.etapa == "extrair":
            etapa_extrair(ctx, args.rascunho_por_base, args.workers, bool(args.rascunho_sem_recusa_de_maquina))
        else:
            etapa_conferir(ctx)
    except base.ControleDeRegressaoFalhou:
        raise
    except Exception as exc:
        if not ex._finalizada and not ex.falha_registrada:
            ex.falhar(f"{type(exc).__name__}: {exc}")
        raise
    print(f"saída: {ex.dir_saida}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
