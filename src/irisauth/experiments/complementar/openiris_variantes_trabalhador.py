#!/usr/bin/env python
"""Trabalhador do bloco C15 (``openiris_variantes``): roda o open-iris nas imagens de um manifesto reduzido.

**COMPLEMENTAR, post hoc.** SCRIPT AUTÔNOMO: roda com o interpretador de ``.venv-openiris`` (Python 3.10), lançado
por subprocesso pelo módulo ``irisauth.experiments.complementar.openiris_variantes``. Não importa o pacote
``irisauth``; carrega ``src/irisauth/baseline/openiris_extract.py`` da MESMA cópia pelo caminho (importlib) e reutiliza
as funções dele sem nenhuma alteração (``openiris_info``, ``settings_fingerprint``, ``build_pipeline``,
``_limit_onnx_threads``, ``read_image``, ``empty_record``, ``extract_template``, ``records_to_arrays``, ``save_npz`` e
``concatenate_shards``). A especificação é
``docs/registros/plano_analises_complementares_20261119/C15_openiris_variantes.md`` (definições 3, 5 e 7).

Subcomandos:

* ``info``: confere o ambiente, constrói os três pipelines e grava um JSON com versões, hashes, filtros de contorno e
  validadores desligados (controles C6 e C15). Não lê nenhuma imagem.
* ``extrair``: uma das três execuções da definição 5 (``pad``, ``mc`` ou ``noqa``) sobre um manifesto reduzido.

Regras desta execução (definição 5):

* uma thread por processo nas bibliotecas numéricas (fixada no topo deste arquivo, antes de numpy e cv2), uma thread
  ONNX por processo e ``cv2.setNumThreads(1)``; processos ``spawn``;
* o modelo de segmentação vem só do cache local (``HF_HUB_OFFLINE=1`` e ``local_files_only=True``); se a versão do
  open-iris, a do onnxruntime, o hash do ``pipeline.yaml`` ou o do modelo forem outros, a execução não roda;
* antes de ``read_image``, os bytes do arquivo são conferidos contra ``content_sha256`` do manifesto;
* não há isolamento imagem a imagem: divergência de hash, queda ou estouro de tempo de um processo, e qualquer
  registro de leitura ou de infraestrutura param a execução (os blocos concluídos ficam, para a retomada);
* nenhuma imagem e nenhuma máscara é gravada ou exibida: do diagnóstico saem só números.

Códigos de saída: 0 concluída; 2 uso; 3 ambiente recusado antes da primeira imagem; 4 saída existente de outra
configuração; 5 execução parada (hash, leitura, infraestrutura, queda ou tempo); 130/143 interrompida.
"""
from __future__ import annotations

import os

VARIAVEIS_DE_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")

# Definição 5: uma thread por processo nas bibliotecas numéricas, fixada AQUI, antes de importar numpy e cv2, porque
# o bloco equivalente de openiris_extract.py só age quando aquele arquivo é o programa principal. Vale quando este
# arquivo é o programa principal e nos processos-filho ("__mp_main__"); importar o módulo (testes) não muda nada.
if __name__ in ("__main__", "__mp_main__"):
    for _var in VARIAVEIS_DE_THREADS:
        os.environ[_var] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"  # o modelo de segmentação vem só do cache local

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import logging
import multiprocessing
import signal
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

LOG = logging.getLogger("openiris_variantes_trabalhador")

VARIANTES = ("pad", "mc", "noqa")
#: validadores ligados em cada execução (entra na impressão digital própria)
VALIDADORES_LIGADOS = {"pad": True, "mc": True, "noqa": False}
NO_VETORIZACAO = "vectorization"
NO_BINARIZACAO = "segmentation_binarization"
DIFERENCA_ESPERADA_MC = [f"pipeline[{NO_VETORIZACAO}].algorithm.params.contour_filters"]
#: classes da máscara na ordem do nó de vetorização (contouring.py, linhas 88 a 90)
CLASSES = (("globo", "filled_eyeball_mask"), ("iris", "filled_iris_mask"), ("pupila", "pupil_mask"))
MENSAGEM_CONTAGEM = "Number of contours must be equal to 1."
MENSAGEM_SEM_HIERARQUIA = "No contour hierarchy found at all."
CAMPOS_POR_CLASSE = ("n_topo", "n_filtrado", "area1", "area2", "razao21", "pixels", "sem_hierarquia", "veredito")
COLUNAS_DIAGNOSTICO = (
    ["image_id", "mascara_disponivel", "mascara_altura", "mascara_largura", "classe_parada", "iris_vazia", "r_estrela"]
    + [f"{campo}_{classe}" for classe, _ in CLASSES for campo in CAMPOS_POR_CLASSE]
)

SAIDA_OK, SAIDA_USO, SAIDA_AMBIENTE, SAIDA_EXISTENTE, SAIDA_PARADA = 0, 2, 3, 4, 5


class AmbienteRecusado(RuntimeError):
    """Versão, hash ou modelo diferente do esperado: a execução não roda (nenhuma imagem é lida)."""


class ExecucaoParada(RuntimeError):
    """Hash divergente, leitura, infraestrutura, queda ou tempo de um processo: a execução para."""


class Terminado(KeyboardInterrupt):
    """SIGTERM recebido (mesmo caminho de limpeza do Ctrl-C)."""


# ----------------------------------------------------------------------------
# openiris_extract.py da mesma cópia, carregado pelo caminho
# ----------------------------------------------------------------------------

def caminho_openiris_extract() -> Path:
    """``src/irisauth/baseline/openiris_extract.py`` da cópia em que este arquivo está."""
    return Path(__file__).resolve().parents[2] / "baseline" / "openiris_extract.py"


def carregar_openiris_extract(caminho: Path | None = None):
    """Carrega ``openiris_extract.py`` pelo caminho, sem importar o pacote ``irisauth``."""
    caminho = Path(caminho) if caminho is not None else caminho_openiris_extract()
    if not caminho.is_file():
        raise FileNotFoundError(f"openiris_extract.py não encontrado: {caminho}")
    spec = importlib.util.spec_from_file_location("_c15_openiris_extract", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


OE = carregar_openiris_extract()


def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as fh:
        for parte in iter(lambda: fh.read(1 << 20), b""):
            h.update(parte)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Definição 3: a variante de maior contorno
# ----------------------------------------------------------------------------

def maior_poligono(lista, area):
    """Lista vazia para entrada vazia; senão, uma lista só com o polígono de maior área.

    A área é a de ``filter_polygon_areas`` (contouring.py, linha 26): ``area(polígono)`` quando o polígono tem mais
    de 2 pontos e 1,0 nos demais casos. Em empate fica o primeiro da lista recebida (``numpy.argmax`` devolve o
    primeiro índice do máximo), que segue a ordem dos contornos de topo de ``cv2.findContours``.
    """
    if len(lista) == 0:
        return []
    areas = [area(poligono) if len(poligono) > 2 else 1.0 for poligono in lista]
    return [lista[int(np.argmax(areas))]]


def manter_maior_poligono(lista):
    """Segundo filtro de contorno de ``openiris_mc`` (função de topo deste script; definição 3)."""
    from iris.utils.math import area

    return maior_poligono(lista, area)


def diferencas_de_config(a, b, caminho: str = "") -> list[str]:
    """Caminhos em que duas configurações (dicionários e listas aninhados) diferem.

    Itens de lista que são dicionários com ``name`` são identificados pelo nome; funções e demais objetos são
    comparados por igualdade (para funções, identidade).
    """
    if isinstance(a, dict) and isinstance(b, dict):
        fora: list[str] = []
        for chave in list(a) + [k for k in b if k not in a]:
            sub = f"{caminho}.{chave}" if caminho else str(chave)
            if chave not in a or chave not in b:
                fora.append(sub)
            else:
                fora.extend(diferencas_de_config(a[chave], b[chave], sub))
        return fora
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [caminho]
        fora = []
        for i, (x, y) in enumerate(zip(a, b)):
            nome = x.get("name") if isinstance(x, dict) and isinstance(y, dict) and x.get("name") == y.get("name") else None
            fora.extend(diferencas_de_config(x, y, f"{caminho}[{nome if nome is not None else i}]"))
        return fora
    try:
        iguais = bool(a == b)
    except Exception:
        iguais = a is b
    return [] if iguais else [caminho]


def configuracao_mc() -> tuple[dict, dict]:
    """``(padrão, modificada)``: o ``pipeline.yaml`` do pacote e a cópia com a única chave acrescentada.

    A chave é ``algorithm.params.contour_filters = [filter_polygon_areas, manter_maior_poligono]``, como objetos de
    função, no item de nome ``vectorization``. A função confere que as duas configurações diferem só nessa chave.
    """
    import yaml
    from iris.nodes.vectorization.contouring import filter_polygon_areas
    from iris.pipelines.iris_pipeline import IRISPipeline

    texto = Path(IRISPipeline.DEFAULT_PIPELINE_CFG_PATH).read_bytes()
    padrao = yaml.safe_load(texto)
    modificada = yaml.safe_load(texto)
    itens = [no for no in modificada["pipeline"] if no.get("name") == NO_VETORIZACAO]
    if len(itens) != 1:
        raise AmbienteRecusado(f"o pipeline.yaml do pacote tem {len(itens)} itens de nome {NO_VETORIZACAO!r}")
    parametros = itens[0]["algorithm"]["params"]
    if parametros:
        raise AmbienteRecusado(f"o nó {NO_VETORIZACAO} do pipeline.yaml já tem parâmetros: {sorted(parametros)}")
    parametros["contour_filters"] = [filter_polygon_areas, manter_maior_poligono]
    diferencas = diferencas_de_config(padrao, modificada)
    if diferencas != DIFERENCA_ESPERADA_MC:
        raise AmbienteRecusado(f"a configuração de openiris_mc difere da padrão em {diferencas}")
    return padrao, modificada


def _embrulhar_no(item: dict):
    """Item ``vectorization`` da configuração como ``PipelineNode`` já montado, com os objetos de função.

    DESVIO DA ESPECIFICAÇÃO: a definição 3 manda entregar a ``iris.IRISPipeline(config=<dicionário>)`` o dicionário
    com os dois objetos de função em ``algorithm.params.contour_filters``. No open-iris 1.11.2 isso é recusado na
    validação do dicionário: ``PipelineClass.params`` (``iris/orchestration/pipeline_dataclasses.py``, linhas 28 a
    42) só aceita int, float, str e ``PipelineClass`` (13 erros de validação do pydantic 1.10.13, conferido em
    20/11/2026). Leitura mais fiel: a troca continua entrando ANTES da construção e pelo argumento ``config``, mas o
    item ``vectorization`` vai já como ``PipelineNode``/``PipelineClass`` montados com ``construct`` (que não valida
    o tipo de ``params``), com exatamente o conteúdo do dicionário conferido em :func:`configuracao_mc`. O pydantic
    aceita uma instância pronta do modelo, o nó é instanciado como ``ContouringAlgorithm(contour_filters=[...])``
    (que valida ``List[Callable]``) e o rastro é ligado nele na construção, como nos demais nós. O resultado é
    conferido em :func:`construir_pipeline_mc` (controle C15, parte b). Nenhum número muda de significado.
    """
    from iris.orchestration.pipeline_dataclasses import PipelineClass, PipelineInput, PipelineNode

    if item.get("callbacks"):
        raise AmbienteRecusado(f"o nó {NO_VETORIZACAO} do pipeline.yaml tem callbacks: a montagem não os cobre")
    algoritmo = PipelineClass.construct(class_name=item["algorithm"]["class_name"],
                                        params=dict(item["algorithm"]["params"]))
    return PipelineNode.construct(name=item["name"], algorithm=algoritmo,
                                  inputs=[PipelineInput(**entrada) for entrada in item["inputs"]],
                                  callbacks=None, seed=item.get("seed"))


def nomes_dos_filtros(pipeline) -> list[str]:
    """``módulo.nome`` de cada filtro de contorno do nó de vetorização do pipeline construído."""
    return [f"{f.__module__}.{f.__name__}" for f in pipeline.nodes[NO_VETORIZACAO].params.contour_filters]


def _conferir_threads_onnx(pipeline) -> int:
    opcoes = pipeline.nodes["segmentation"].params.session.get_session_options()
    if opcoes.intra_op_num_threads != 1:
        raise AmbienteRecusado(f"não foi possível fixar as threads do onnxruntime: {opcoes.intra_op_num_threads} != 1")
    return int(opcoes.intra_op_num_threads)


def construir_pipeline_mc():
    """``openiris_mc`` (definição 3): o pipeline padrão, com os validadores, em que só o nó ``vectorization`` muda."""
    import cv2
    import iris
    from iris.callbacks.pipeline_trace import PipelineCallTraceStorage
    from iris.nodes.vectorization.contouring import filter_polygon_areas
    from iris.orchestration.environment import Environment
    from iris.orchestration.error_managers import store_error_manager
    from iris.orchestration.output_builders import build_simple_iris_pipeline_orb_output

    _, modificada = configuracao_mc()
    posicao = [i for i, no in enumerate(modificada["pipeline"]) if no.get("name") == NO_VETORIZACAO][0]
    entregue = dict(modificada)
    entregue["pipeline"] = list(modificada["pipeline"])
    entregue["pipeline"][posicao] = _embrulhar_no(modificada["pipeline"][posicao])

    cv2.setNumThreads(1)
    OE._limit_onnx_threads(1)
    # o mesmo Environment de openiris_extract.build_pipeline (linhas 182 a 195), com os validadores ligados
    ambiente = Environment(
        pipeline_output_builder=build_simple_iris_pipeline_orb_output,
        error_manager=store_error_manager,
        disabled_qa=[],
        call_trace_initialiser=PipelineCallTraceStorage.initialise,
    )
    pipeline = iris.IRISPipeline(config=entregue, env=ambiente)
    _conferir_threads_onnx(pipeline)
    filtros = list(pipeline.nodes[NO_VETORIZACAO].params.contour_filters)
    if len(filtros) != 2 or filtros[0] is not filter_polygon_areas or filtros[1] is not manter_maior_poligono:
        raise AmbienteRecusado(f"filtros de contorno inesperados em openiris_mc: {nomes_dos_filtros(pipeline)}")
    return pipeline


def construir_pipeline(variante: str):
    """Pipeline de uma execução: ``pad`` (padrão), ``noqa`` (sem validadores) ou ``mc`` (maior contorno)."""
    if variante == "pad":
        pipeline = OE.build_pipeline(ort_threads=1, quality_gates=True)
    elif variante == "noqa":
        pipeline = OE.build_pipeline(ort_threads=1, quality_gates=False)
    elif variante == "mc":
        pipeline = construir_pipeline_mc()
    else:
        raise ValueError(f"variante desconhecida: {variante!r} (opções: {', '.join(VARIANTES)})")
    _conferir_threads_onnx(pipeline)
    return pipeline


# ----------------------------------------------------------------------------
# Ambiente e impressão digital
# ----------------------------------------------------------------------------

def modelo_do_cache_local() -> Path:
    """Caminho do modelo de segmentação no cache local; nunca baixa (``ensure_segmentation_model`` não é usada)."""
    import inspect

    from huggingface_hub import hf_hub_download
    from iris.nodes.segmentation.multilabel_segmentation_interface import (
        MultilabelSemanticSegmentationInterface as Interface,
    )
    from iris.nodes.segmentation.onnx_multilabel_segmentation import ONNXMultilabelSegmentation

    nome = inspect.signature(ONNXMultilabelSegmentation.create_from_hugging_face).parameters["model_name"].default
    try:
        return Path(hf_hub_download(local_files_only=True, repo_id=Interface.HUGGING_FACE_REPO_ID,
                                    cache_dir=Interface.MODEL_CACHE_DIR, filename=nome))
    except Exception as exc:
        raise AmbienteRecusado(f"o modelo de segmentação {nome} não está no cache local: {exc}") from exc


def conferir_ambiente(esperado: dict) -> dict:
    """Definição 5 (Ambiente): versões, hash do ``pipeline.yaml`` e do modelo do cache local; recusa se diferirem."""
    for variavel in VARIAVEIS_DE_THREADS:
        if os.environ.get(variavel) != "1":
            raise AmbienteRecusado(f"{variavel} = {os.environ.get(variavel)!r}; esperado '1'")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise AmbienteRecusado("HF_HUB_OFFLINE não está em 1")
    info = OE.openiris_info()
    for chave in ("open_iris", "onnxruntime", "pipeline_config_sha256"):
        if esperado.get(chave) is not None and str(info[chave]) != str(esperado[chave]):
            raise AmbienteRecusado(f"{chave} = {info[chave]!r}; esperado {esperado[chave]!r}")
    modelo = modelo_do_cache_local()
    info["segmentation_model"] = modelo.name
    info["segmentation_model_sha256"] = sha256_arquivo(modelo)
    for chave in ("segmentation_model", "segmentation_model_sha256"):
        if esperado.get(chave) is not None and str(info[chave]) != str(esperado[chave]):
            raise AmbienteRecusado(f"{chave} = {info[chave]!r}; esperado {esperado[chave]!r}")
    return info


def hashes_do_codigo() -> dict:
    """SHA-256 deste script, do ``openiris_extract.py`` carregado e do ``contouring.py`` instalado."""
    import iris.nodes.vectorization.contouring as contouring

    return {
        "sha256_trabalhador": sha256_arquivo(Path(__file__).resolve()),
        "sha256_openiris_extract": sha256_arquivo(Path(OE.__file__).resolve()),
        "sha256_contouring": sha256_arquivo(Path(contouring.__file__).resolve()),
    }


def impressao_digital(info: dict, variante: str, sha_trabalhador: str, sha_openiris_extract: str,
                      formato: int | None = None) -> str:
    """Impressão digital própria (definição 5): 16 primeiros hexadecimais do SHA-256 do JSON ordenado."""
    carga = {
        "format": int(OE.FORMAT_VERSION if formato is None else formato),
        "open_iris": info["open_iris"],
        "onnxruntime": info["onnxruntime"],
        "pipeline_config_sha256": info["pipeline_config_sha256"],
        "segmentation_model_sha256": info["segmentation_model_sha256"],
        "quality_gates": bool(VALIDADORES_LIGADOS[variante]),
        "variante": str(variante),
        "sha256_trabalhador": str(sha_trabalhador),
        "sha256_openiris_extract": str(sha_openiris_extract),
    }
    return hashlib.sha256(json.dumps(carga, sort_keys=True).encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------
# Definição 7: diagnóstico de contornos (só números)
# ----------------------------------------------------------------------------

def _numero(valor) -> str:
    return "" if valor is None else repr(float(valor))


def diagnostico_vazio(image_id: str) -> dict:
    linha = {coluna: "" for coluna in COLUNAS_DIAGNOSTICO}
    linha["image_id"] = image_id
    linha["mascara_disponivel"] = 0
    return linha


def diagnostico_da_mascara(image_id: str, geometria, filtro, veredito, area) -> dict:
    """Grandezas da definição 7 para a máscara geométrica que entra no nó de vetorização.

    ``geometria`` é a ``GeometryMask`` do rastro (ou ``None``: ``mascara_disponivel = 0``); ``filtro`` é
    ``filter_polygon_areas`` do pacote (valores padrão); ``veredito(arr)`` é o método ``_find_class_contours`` do nó
    instalado, chamado só para leitura; ``area`` é ``iris.utils.math.area``. O cálculo é sempre feito para as três
    classes, sem parar na primeira que falha.
    """
    import cv2

    linha = diagnostico_vazio(image_id)
    if geometria is None:
        return linha
    iris_vazia = not bool(np.any(geometria.iris_mask))
    linha.update(mascara_disponivel=1, mascara_altura=int(geometria.iris_mask.shape[0]),
                 mascara_largura=int(geometria.iris_mask.shape[1]), iris_vazia=int(iris_vazia))
    parada = "raster" if iris_vazia else ""
    razoes: list[float] = []
    for classe, atributo in CLASSES:
        arr = getattr(geometria, atributo).astype(np.uint8)  # o array que o nó usa (contouring.py, linhas 88 a 90)
        linha[f"pixels_{classe}"] = int(np.count_nonzero(arr))
        contornos, hierarquia = cv2.findContours(arr.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)  # linha 106
        if hierarquia is None:
            linha[f"sem_hierarquia_{classe}"] = 1
            linha[f"n_topo_{classe}"] = 0
            n_filtrado = None
        else:
            topo = [np.squeeze(contornos[i]) for i in np.flatnonzero(hierarquia[..., 3] == -1)]  # linhas 111 e 112
            linha[f"sem_hierarquia_{classe}"] = 0
            linha[f"n_topo_{classe}"] = len(topo)
            with np.errstate(all="ignore"):
                filtrados = list(filtro(topo)) if topo else []
            n_filtrado = len(filtrados)
            linha[f"n_filtrado_{classe}"] = n_filtrado
            areas = sorted((float(area(p)) if len(p) > 2 else 1.0 for p in filtrados), reverse=True)
            if areas:
                linha[f"area1_{classe}"] = _numero(areas[0])
            if len(areas) >= 2:
                linha[f"area2_{classe}"] = _numero(areas[1])
                razao = areas[1] / areas[0]
                linha[f"razao21_{classe}"] = _numero(razao)
                razoes.append(razao)
        try:
            veredito(arr.copy())
            linha[f"veredito_{classe}"] = "um"
        except Exception as exc:  # VectorizationError do nó; qualquer outra mensagem reprova a conferência
            mensagem = str(exc)
            if mensagem.endswith(MENSAGEM_CONTAGEM):
                linha[f"veredito_{classe}"] = "contagem"
            elif mensagem.endswith(MENSAGEM_SEM_HIERARQUIA):
                linha[f"veredito_{classe}"] = "sem_hierarquia"
            else:
                linha[f"veredito_{classe}"] = f"outro: {type(exc).__name__}: {mensagem}"[:160]
        if not parada and (n_filtrado is None or n_filtrado != 1):
            parada = classe
    linha["classe_parada"] = parada
    linha["r_estrela"] = _numero(max(razoes)) if razoes else ""
    return linha


def diagnosticar(pipeline, registro: dict) -> dict:
    """Diagnóstico da imagem que o pipeline acabou de processar (rastro do mesmo objeto, antes da imagem seguinte)."""
    from iris.nodes.vectorization.contouring import filter_polygon_areas
    from iris.utils.math import area

    saida = None if registro.get("error_kind") == "leitura" else pipeline.call_trace[NO_BINARIZACAO]
    geometria = None if saida is None else saida[0]  # pipeline.yaml, linhas 30 a 32: index 0
    return diagnostico_da_mascara(registro["image_id"], geometria, filter_polygon_areas,
                                  pipeline.nodes[NO_VETORIZACAO]._find_class_contours, area)


# ----------------------------------------------------------------------------
# Processos trabalhadores
# ----------------------------------------------------------------------------

_ESTADO: dict = {"pipeline": None, "variante": None}


def _iniciar_processo(variante: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    _ESTADO["pipeline"] = construir_pipeline(variante)
    _ESTADO["variante"] = variante


def processar_imagem(pipeline, tarefa: tuple[str, str, str, str], com_diagnostico: bool) -> dict:
    """Uma imagem: confere os bytes, lê e extrai como ``openiris_extract._process_task`` (linhas 366 a 385).

    Devolve ``{"registro", "diagnostico", "parada"}``; ``parada`` é o motivo que para a execução (hash divergente
    ou arquivo ilegível antes de ``read_image``), ou ``None``.
    """
    image_id, caminho, olho, sha_esperado = tarefa
    registro = OE.empty_record(image_id)
    diagnostico = None
    try:
        pipeline.call_trace.clean()  # o rastro da imagem anterior nunca é lido como se fosse desta
        try:
            dados = Path(caminho).read_bytes()
        except OSError as exc:
            return {"registro": registro, "diagnostico": None,
                    "parada": f"{image_id}: arquivo ilegível ({type(exc).__name__})"}
        obtido = hashlib.sha256(dados).hexdigest()
        del dados
        if obtido != sha_esperado:
            return {"registro": registro, "diagnostico": None,
                    "parada": f"{image_id}: SHA-256 do arquivo ({obtido}) diferente do manifesto ({sha_esperado})"}
        inicio = time.perf_counter()
        imagem = OE.read_image(caminho)
        registro["read_ms"] = (time.perf_counter() - inicio) * 1000.0
        if imagem is None:
            registro.update(error_type="ImageReadError", error_stage="leitura", error_kind="leitura",
                            error=f"ImageReadError: não foi possível ler {caminho}"[:OE.ERROR_MESSAGE_MAX])
        else:
            read_ms = registro["read_ms"]
            registro, _ = OE.extract_template(pipeline, imagem, image_id, olho)
            registro["read_ms"] = read_ms
        if com_diagnostico:
            diagnostico = diagnosticar(pipeline, registro)
    except Exception as exc:
        registro.update(ok=False, iris=None, mask=None, error_type=type(exc).__name__, error_stage="trabalhador",
                        error_kind="infra", error=f"{type(exc).__name__}: {exc}"[:OE.ERROR_MESSAGE_MAX])
        diagnostico = None
    return {"registro": registro, "diagnostico": diagnostico, "parada": None}


def _tarefa(tarefa: tuple[str, str, str, str]) -> dict:
    return processar_imagem(_ESTADO["pipeline"], tarefa, _ESTADO["variante"] == "pad")


class Processos:
    """Processos ``spawn`` sem isolamento imagem a imagem: queda ou estouro de tempo param a execução."""

    def __init__(self, n_processos: int, variante: str, tempo_limite: float) -> None:
        self.n_processos = int(n_processos)
        self.tempo_limite = float(tempo_limite)
        self.executor = ProcessPoolExecutor(
            max_workers=self.n_processos, mp_context=multiprocessing.get_context("spawn"),
            initializer=_iniciar_processo, initargs=(variante,),
        )

    def fechar(self, matar: bool = False) -> None:
        if self.executor is None:
            return
        processos = list((getattr(self.executor, "_processes", None) or {}).values()) if matar else []
        self.executor.shutdown(wait=not matar, cancel_futures=True)
        for processo in processos:
            if processo.is_alive():
                processo.kill()
        for processo in processos:
            processo.join(timeout=10.0)
        self.executor = None

    def mapear(self, tarefas: list[tuple[str, str, str, str]], ao_concluir=None) -> list[dict]:
        """Processa as tarefas (no máximo ``n_processos`` em andamento) e devolve os resultados na mesma ordem."""
        resultados: list[dict | None] = [None] * len(tarefas)
        em_andamento: dict = {}
        proxima = 0
        while proxima < len(tarefas) or em_andamento:
            while proxima < len(tarefas) and len(em_andamento) < self.n_processos:
                try:
                    futuro = self.executor.submit(_tarefa, tarefas[proxima])
                except BrokenProcessPool as exc:
                    raise ExecucaoParada("um processo trabalhador caiu") from exc
                em_andamento[futuro] = (proxima, time.monotonic())
                proxima += 1
            prontos, _ = wait(list(em_andamento), timeout=1.0, return_when=FIRST_COMPLETED)
            for futuro in prontos:
                indice, _inicio = em_andamento.pop(futuro)
                try:
                    resultado = futuro.result()
                except BrokenProcessPool as exc:
                    raise ExecucaoParada(f"um processo trabalhador caiu em {tarefas[indice][0]} ou perto dela") from exc
                if resultado["parada"]:
                    raise ExecucaoParada(resultado["parada"])
                registro = resultado["registro"]
                if registro["error_kind"] in ("leitura", "infra"):
                    raise ExecucaoParada(f"{registro['image_id']}: registro de {registro['error_kind']} "
                                         f"({registro['error']})")
                resultados[indice] = resultado
                if ao_concluir is not None:
                    ao_concluir(registro)
            agora = time.monotonic()
            for futuro, (indice, inicio) in em_andamento.items():
                if agora - inicio > self.tempo_limite:
                    raise ExecucaoParada(f"{tarefas[indice][0]}: mais de {self.tempo_limite:.0f} s num processo")
        return resultados  # type: ignore[return-value]


# ----------------------------------------------------------------------------
# Manifesto reduzido, blocos e arquivo final
# ----------------------------------------------------------------------------

COLUNAS_NECESSARIAS = ("image_id", "rel_path", "eye", "content_sha256")


def ler_manifesto(caminho: Path) -> list[dict]:
    """Linhas do manifesto reduzido, na ordem do arquivo (a ordem embaralhada pelo módulo principal)."""
    with Path(caminho).open("r", encoding="utf-8", newline="") as fh:
        leitor = csv.DictReader(fh)
        faltam = set(COLUNAS_NECESSARIAS) - set(leitor.fieldnames or [])
        if faltam:
            raise ValueError(f"{caminho}: colunas ausentes no manifesto: {sorted(faltam)}")
        linhas = list(leitor)
    if not linhas:
        raise ValueError(f"{caminho}: manifesto vazio")
    ids = [r["image_id"] for r in linhas]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{caminho}: image_id repetido no manifesto")
    return linhas


def limites_dos_blocos(n: int, tamanho: int) -> list[tuple[int, int]]:
    return [(inicio, min(inicio + tamanho, n)) for inicio in range(0, n, tamanho)]


def caminho_do_bloco(pasta: Path, inicio: int, fim: int) -> Path:
    return Path(pasta) / f"shard_{inicio:06d}_{fim:06d}.npz"


def bloco_reaproveitavel(caminho: Path, ids: list[str], impressao: str, com_diagnostico: bool) -> bool:
    """Definição 5: um bloco só é reaproveitado com a mesma impressão digital e os mesmos ``image_id``."""
    if not Path(caminho).is_file():
        return False
    try:
        with np.load(caminho, allow_pickle=False) as dados:
            if str(dados["fingerprint"]) != impressao:
                return False
            if com_diagnostico and "diagnostico_json" not in dados.files:
                return False
            return [str(v) for v in dados["image_ids"]] == list(ids)
    except Exception:
        return False


def gravar_diagnostico(caminho: Path, linhas: list[dict]) -> None:
    tmp = Path(caminho).with_name(Path(caminho).name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS_DIAGNOSTICO)
        escritor.writeheader()
        for linha in linhas:
            escritor.writerow({coluna: linha.get(coluna, "") for coluna in COLUNAS_DIAGNOSTICO})
    tmp.replace(caminho)


def _configurar_log(arquivo: Path | None) -> None:
    manipuladores: list[logging.Handler] = [logging.StreamHandler()]
    if arquivo is not None:
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        manipuladores.append(logging.FileHandler(arquivo, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=manipuladores)


def _instalar_sigterm() -> None:
    def tratar(numero, _quadro):
        raise Terminado(f"sinal {signal.Signals(numero).name}")

    try:
        signal.signal(signal.SIGTERM, tratar)
    except ValueError:  # fora da thread principal
        pass


def executar_extracao(args: argparse.Namespace) -> int:
    """Uma execução da definição 5 sobre o manifesto reduzido; devolve o código de saída."""
    variante = args.variante
    pasta = Path(args.saida).resolve()
    pasta_blocos = pasta / "shards"
    arquivo_final = pasta / "codes.npz"
    com_diagnostico = variante == "pad"
    manifesto = Path(args.manifesto).resolve()
    raiz = Path(args.raw_root).resolve()
    esperado = json.loads(args.esperado) if args.esperado else {}

    info = conferir_ambiente(esperado)
    hashes = hashes_do_codigo()
    if esperado.get("sha256_contouring") and hashes["sha256_contouring"] != esperado["sha256_contouring"]:
        raise AmbienteRecusado(f"contouring.py instalado tem SHA-256 {hashes['sha256_contouring']}; "
                               f"esperado {esperado['sha256_contouring']}")
    impressao = impressao_digital(info, variante, hashes["sha256_trabalhador"], hashes["sha256_openiris_extract"])
    linhas = ler_manifesto(manifesto)
    ids = [r["image_id"] for r in linhas]
    sha_manifesto = sha256_arquivo(manifesto)

    if arquivo_final.is_file():
        with np.load(arquivo_final, allow_pickle=False) as dados:
            ids_gravados = [str(v) for v in dados["image_ids"]]
            meta_gravada = json.loads(str(dados["meta"])) if "meta" in dados.files else {}
        if (ids_gravados == ids and meta_gravada.get("fingerprint") == impressao
                and meta_gravada.get("manifest_sha256") == sha_manifesto):
            LOG.info("%s já existe com as mesmas %d imagens, o mesmo manifesto e a mesma impressão digital; nada a "
                     "fazer (uma execução concluída não é repetida)", arquivo_final, len(ids))
            return SAIDA_OK
        LOG.error("%s existe, mas é de outro manifesto ou de outra impressão digital. Uma execução não é refeita "
                  "sobre outra: guarde a pasta com uma nota datada antes de rodar de novo.", arquivo_final)
        return SAIDA_EXISTENTE

    pasta_blocos.mkdir(parents=True, exist_ok=True)
    limites = limites_dos_blocos(len(linhas), int(args.shard_size))
    a_fazer = [(i, f) for i, f in limites
               if not bloco_reaproveitavel(caminho_do_bloco(pasta_blocos, i, f), ids[i:f], impressao, com_diagnostico)]
    n_reaproveitadas = len(linhas) - sum(f - i for i, f in a_fazer)
    n_processos = max(1, min(int(args.workers), len(linhas)))
    LOG.info("execução %s | open-iris %s | impressão digital %s | %d imagens | %d blocos (%d a processar, %d imagens "
             "reaproveitadas) | %d processo(s) x 1 thread ONNX", variante, info["open_iris"], impressao, len(linhas),
             len(limites), len(a_fazer), n_reaproveitadas, n_processos)

    # O pipeline é construído uma vez aqui: se o ambiente estiver quebrado, o erro aparece antes da primeira imagem.
    pipeline = construir_pipeline(variante)
    filtros = nomes_dos_filtros(pipeline)
    nos = list(pipeline.nodes)
    del pipeline
    gc.collect()

    inicio_relogio = time.perf_counter()
    n_feitas = 0
    if a_fazer:
        total = sum(f - i for i, f in a_fazer)
        progresso = {"feitas": 0, "falhas": 0, "ultimo": time.perf_counter()}

        def ao_concluir(registro: dict) -> None:
            progresso["feitas"] += 1
            progresso["falhas"] += not registro["ok"]
            agora = time.perf_counter()
            if agora - progresso["ultimo"] >= args.progress_seconds or progresso["feitas"] == total:
                progresso["ultimo"] = agora
                taxa = progresso["feitas"] / max(agora - inicio_relogio, 1e-9)
                # Definição 5 (Log): em mc e noqa, só imagens processadas e velocidade, sem contagem de falhas.
                extra = f" | sem template até aqui: {progresso['falhas']}" if variante == "pad" else ""
                LOG.info("%d/%d imagens (%.1f%%) | %.2f img/s%s | restam ~%.0f min", progresso["feitas"], total,
                         100 * progresso["feitas"] / total, taxa, extra, (total - progresso["feitas"]) / taxa / 60)

        processos = Processos(n_processos, variante, float(args.timeout))
        try:
            for i, f in a_fazer:
                tarefas = [(r["image_id"], str(raiz / r["rel_path"]), r["eye"], r["content_sha256"])
                           for r in linhas[i:f]]
                resultados = processos.mapear(tarefas, ao_concluir)
                arrays = OE.records_to_arrays([r["registro"] for r in resultados])
                arrays["fingerprint"] = np.asarray(impressao)
                if com_diagnostico:
                    arrays["diagnostico_json"] = np.asarray(json.dumps([r["diagnostico"] for r in resultados],
                                                                       ensure_ascii=False))
                OE.save_npz(caminho_do_bloco(pasta_blocos, i, f), arrays)
                n_feitas += len(resultados)
        except ExecucaoParada as exc:
            processos.fechar(matar=True)
            LOG.error("EXECUÇÃO PARADA: %s. Os blocos concluídos ficam em %s; nenhum registro de infraestrutura é "
                      "gravado, porque invalidaria a comparação.", exc, pasta_blocos)
            return SAIDA_PARADA
        except KeyboardInterrupt as exc:
            processos.fechar(matar=True)
            LOG.warning("interrompida; os blocos concluídos ficam em %s (rode de novo para retomar)", pasta_blocos)
            return 143 if isinstance(exc, Terminado) else 130
        finally:
            processos.fechar(matar=True)
    relogio = time.perf_counter() - inicio_relogio

    caminhos = [caminho_do_bloco(pasta_blocos, i, f) for i, f in limites]
    arrays = OE.concatenate_shards(caminhos)
    if [str(v) for v in arrays["image_ids"]] != ids:
        raise ExecucaoParada("os blocos não reproduzem a ordem do manifesto reduzido")
    relatorio = OE.failure_report(arrays, variante)
    meta = {
        "format_version": int(OE.FORMAT_VERSION),
        "fingerprint": impressao,
        "variante": variante,
        "codigo_id": args.codigo_id or None,
        "dataset": variante,
        "manifest": str(manifesto),
        "manifest_sha256": sha_manifesto,
        "image_ids_sha256": OE.ids_digest(ids),
        "quality_gates": bool(VALIDADORES_LIGADOS[variante]),
        "contour_filters": filtros,
        "nodes": nos,
        "workers": n_processos,
        "ort_threads": 1,
        "shard_size": int(args.shard_size),
        "timeout_s": float(args.timeout),
        "versions": info,
        **hashes,
        "n_images": relatorio["n_images"],
        "n_ok": relatorio["n_ok"],
        "n_failed": relatorio["n_failed"],
        "failure_rate": relatorio["failure_rate"],
        "wall_seconds_this_run": relogio,
        "images_processed_this_run": n_feitas,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    arrays["meta"] = np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True))
    if com_diagnostico:
        diagnosticos: list[dict] = []
        for caminho in caminhos:
            with np.load(caminho, allow_pickle=False) as dados:
                diagnosticos.extend(json.loads(str(dados["diagnostico_json"])))
        if [d["image_id"] for d in diagnosticos] != ids:
            raise ExecucaoParada("o diagnóstico dos blocos não reproduz a ordem do manifesto reduzido")
        gravar_diagnostico(pasta / "diagnostico.csv", diagnosticos)
    relatorio["meta"] = meta
    (pasta / "failure_report.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    OE.write_failures_csv(pasta / "failures.csv", arrays)
    OE.save_npz(arquivo_final, arrays)  # por último: a presença de codes.npz marca a execução concluída
    # Definição 5 (Log): não imprime format_report nem contagem de falhas.
    LOG.info("execução %s concluída: %d imagens gravadas em %s", variante, len(ids), arquivo_final)
    if n_feitas:
        LOG.info("nesta invocação: %d imagens em %.1f s (%.2f img/s com %d processo(s))", n_feitas, relogio,
                 n_feitas / max(relogio, 1e-9), n_processos)
    return SAIDA_OK


def executar_info(args: argparse.Namespace) -> int:
    """Chamada só de informação (controles C6 e C15): ambiente, hashes, pipelines construídos. Não lê imagem."""
    import iris

    esperado = json.loads(args.esperado) if args.esperado else {}
    info = conferir_ambiente(esperado)
    hashes = hashes_do_codigo()
    padrao, modificada = configuracao_mc()
    pipelines = {}
    for variante in VARIANTES:
        pipeline = construir_pipeline(variante)
        pipelines[variante] = {
            "filtros_de_contorno": nomes_dos_filtros(pipeline),
            "nos": [[nome, f"{type(no).__module__}.{type(no).__qualname__}"] for nome, no in pipeline.nodes.items()],
            "disabled_qa": [classe.__name__ for classe in pipeline.env.disabled_qa],
            "intra_op_num_threads": _conferir_threads_onnx(pipeline),
            "rastro_ligado_na_vetorizacao": [type(c).__name__ for c in pipeline.nodes[NO_VETORIZACAO]._callbacks],
            "validadores_ligados": bool(VALIDADORES_LIGADOS[variante]),
            "impressao_digital": impressao_digital(info, variante, hashes["sha256_trabalhador"],
                                                   hashes["sha256_openiris_extract"]),
        }
        del pipeline
        gc.collect()
    carga = {
        "info": info,
        "impressao_digital_padrao": OE.settings_fingerprint(info, True),
        "hashes": hashes,
        "disabled_qa_do_ambiente_de_depuracao": [c.__name__ for c in iris.IRISPipeline.DEBUGGING_ENVIRONMENT.disabled_qa],
        "diferencas_config_mc": diferencas_de_config(padrao, modificada),
        "filtros_esperados_mc": ["iris.nodes.vectorization.contouring.filter_polygon_areas",
                                 f"{manter_maior_poligono.__module__}.{manter_maior_poligono.__name__}"],
        "pipelines": pipelines,
        "variaveis_de_threads": {v: os.environ.get(v) for v in VARIAVEIS_DE_THREADS},
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "error_message_max": int(OE.ERROR_MESSAGE_MAX),
        "campos_de_qualidade": list(OE.QUALITY_FIELDS),
        "criado_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    destino = Path(args.saida).resolve()
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(destino.name + ".tmp")
    tmp.write_text(json.dumps(carga, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(destino)
    return SAIDA_OK


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trabalhador do bloco C15 (roda em .venv-openiris).")
    sub = parser.add_subparsers(dest="comando", required=True)
    info = sub.add_parser("info", help="confere o ambiente e descreve os três pipelines (não lê imagem)")
    info.add_argument("--saida", required=True, type=Path, help="arquivo JSON de saída")
    info.add_argument("--esperado", default="", help="JSON com versões e hashes esperados")
    extrair = sub.add_parser("extrair", help="uma execução (pad, mc ou noqa) sobre um manifesto reduzido")
    extrair.add_argument("--variante", required=True, choices=VARIANTES)
    extrair.add_argument("--manifesto", required=True, type=Path)
    extrair.add_argument("--raw-root", required=True, type=Path)
    extrair.add_argument("--saida", required=True, type=Path, help="pasta da execução (codes.npz, shards/, extract.log)")
    extrair.add_argument("--workers", type=int, default=2)
    extrair.add_argument("--shard-size", type=int, default=200)
    extrair.add_argument("--timeout", type=float, default=300.0)
    extrair.add_argument("--progress-seconds", type=float, default=30.0)
    extrair.add_argument("--codigo-id", default="")
    extrair.add_argument("--esperado", default="", help="JSON com versões e hashes esperados")
    return parser


def main(argv=None) -> int:
    args = criar_parser().parse_args(argv)
    if args.comando == "extrair":
        if args.shard_size <= 0 or args.workers <= 0 or args.timeout <= 0:
            print("ERRO: --shard-size, --workers e --timeout devem ser positivos", file=sys.stderr)
            return SAIDA_USO
        _configurar_log(Path(args.saida) / "extract.log")
    else:
        _configurar_log(None)
    _instalar_sigterm()
    try:
        return executar_extracao(args) if args.comando == "extrair" else executar_info(args)
    except AmbienteRecusado as exc:
        LOG.error("AMBIENTE RECUSADO (nenhuma imagem foi lida): %s", exc)
        return SAIDA_AMBIENTE
    except ExecucaoParada as exc:
        LOG.error("EXECUÇÃO PARADA: %s", exc)
        return SAIDA_PARADA
    except Terminado:
        LOG.warning("SIGTERM recebido; execução interrompida (rode de novo para retomar)")
        return 143
    except KeyboardInterrupt:
        LOG.warning("interrompida; rode de novo para retomar")
        return 130


if __name__ == "__main__":
    sys.exit(main())
