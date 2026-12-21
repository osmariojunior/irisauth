#!/usr/bin/env python
"""Trabalhador do bloco X02 (``x02_geometria``): roda o open-iris padrão e grava a geometria que ele calcula.

**EXTENSÃO, post hoc.** SCRIPT AUTÔNOMO: roda com o interpretador de ``.venv-openiris`` (Python 3.10), lançado por
subprocesso pelo módulo ``irisauth.experiments.a1.x02_geometria``. Não importa o pacote ``irisauth``; carrega
``src/irisauth/baseline/openiris_extract.py`` da MESMA cópia pelo caminho (importlib) e usa, sem nenhuma alteração,
``openiris_info``, ``build_pipeline``, ``read_image``, ``empty_record``, ``extract_template``, ``records_to_arrays`` e
``save_npz``. A especificação é ``docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md`` (seções
4.2, 4.11 e 5.1).

Subcomandos:

* ``info``: confere o ambiente, constrói o pipeline padrão e grava um JSON com versões, hashes, nós e retornos de
  chamada (controle CG0). Não lê nenhuma imagem.
* ``extrair``: processa as imagens de uma base (todas, na ordem do manifesto, ou a lista de linhas dada), em blocos,
  lê o rastro do pipeline depois de cada imagem e faz o controle bit a bit (CG1) ao fim de cada bloco.

Regras (seção 4.2.1):

* pipeline ``build_pipeline(ort_threads=1, quality_gates=True)``: a configuração padrão, com os validadores ligados;
* uma thread por processo nas bibliotecas numéricas (fixada no topo deste arquivo, antes de numpy e cv2), uma thread
  ONNX por processo; processos ``spawn``;
* o modelo de segmentação vem só do cache local (``HF_HUB_OFFLINE=1`` e ``local_files_only=True``). Este arquivo NUNCA
  chama a função de ``openiris_extract.py`` que baixa o modelo; se o modelo faltar, a execução não começa;
* antes de ``read_image``, os bytes do arquivo são conferidos contra ``content_sha256`` do manifesto; depois, a forma
  da imagem decodificada é conferida contra ``width`` e ``height``;
* não há isolamento imagem a imagem: hash divergente, arquivo ilegível, forma diferente, queda ou estouro de tempo
  de um processo param a execução (os blocos concluídos ficam, para a retomada);
* nenhuma imagem é gravada ou exibida. As máscaras e a íris normalizada são dados derivados das imagens: ficam só
  nos blocos, como matrizes, e nunca viram arquivo de imagem.

Códigos de saída: 0 concluída; 2 uso; 3 ambiente recusado antes da primeira imagem; 5 controle bit a bit (CG1)
divergiu num bloco; 6 execução parada (hash, leitura, forma, infraestrutura, queda ou tempo); 130/143 interrompida.
"""
from __future__ import annotations

import os

VARIAVEIS_DE_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")

# Seção 4.2.1: uma thread numérica por processo, fixada AQUI, antes de importar numpy e cv2, porque o bloco
# equivalente de openiris_extract.py só age quando aquele arquivo é o programa principal. Vale quando este arquivo é
# o programa principal e nos processos-filho ("__mp_main__"); importar o módulo (testes, lançador) não muda nada.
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

LOG = logging.getLogger("x02_geometria_trabalhador")

#: versão do formato dos blocos de geometria (entra na impressão digital)
FORMATO_X02 = 1
#: pontos de cada contorno extrapolado (fusion_extrapolation.py do open-iris 1.11.2) e forma da íris normalizada
N_PONTOS = 512
FORMA_NORMALIZADA = (128, 512)
FORMA_PADRAO_DO_CODIGO = (16, 256, 2, 2)

NO_BINARIZACAO = "segmentation_binarization"
NO_REFLEXO = "specular_reflection_detection"
NO_ORIENTACAO = "eye_orientation"
NO_CENTROS = "eye_center_estimation"
NO_GEOMETRIA = "geometry_estimation"
NO_RUIDO = "noise_masks_aggregation"
NO_NORMALIZACAO = "normalization"
NO_CAIXA = "bounding_box_estimation"
#: nós cujo resultado é lido do rastro, na ordem do ``pipeline.yaml``
NOS_LIDOS = (NO_BINARIZACAO, NO_REFLEXO, NO_ORIENTACAO, NO_CENTROS, NO_GEOMETRIA, NO_RUIDO, NO_NORMALIZACAO, NO_CAIXA)
#: definição 4.2.3, condição 3: nós que têm de ter deixado resultado
NOS_EXIGIDOS = (NO_CENTROS, NO_ORIENTACAO, NO_BINARIZACAO, NO_REFLEXO)
MASCARAS = ("masc_cilios", "masc_reflexo", "masc_iris", "masc_pupila")
MOTIVO_INVALIDA = "invalida"
MOTIVO_SEM_NO = "sem_no"

COLUNAS_NECESSARIAS = ("image_id", "rel_path", "eye", "width", "height", "content_sha256")
COLUNAS_DIVERGENCIAS = ("base", "linha", "image_id", "bloco", "ok_registrado", "ok_novo", "ok_igual",
                        "iris_codes_iguais", "mask_codes_iguais", "identica", "erro_tipo_igual", "erro_no_igual",
                        "qualidade_igual", "erro_tipo_registrado", "erro_tipo_novo", "erro_no_registrado",
                        "erro_no_novo")
COLUNAS_DA_COMPARACAO = ("ok_igual", "iris_codes_iguais", "mask_codes_iguais", "identica", "erro_tipo_igual",
                         "erro_no_igual", "qualidade_igual")

SAIDA_OK, SAIDA_USO, SAIDA_AMBIENTE, SAIDA_DIVERGENCIA, SAIDA_PARADA = 0, 2, 3, 5, 6


class AmbienteRecusado(RuntimeError):
    """Versão, hash, modelo ou entrada diferente do esperado: a execução não começa (nenhuma imagem é lida)."""


class ExecucaoParada(RuntimeError):
    """Hash divergente, leitura, forma, infraestrutura, queda ou tempo de um processo: a execução para."""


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
    spec = importlib.util.spec_from_file_location("_x02_openiris_extract", caminho)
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


def agora_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ----------------------------------------------------------------------------
# Máscaras em bits e vetores de tamanho variável (seção 4.2.2)
# ----------------------------------------------------------------------------

def empacotar_mascara(mascara) -> np.ndarray:
    """Bits empacotados (``numpy.packbits``) de uma máscara 2D, linha a linha."""
    m = np.asarray(mascara)
    if m.ndim != 2:
        raise ValueError(f"máscara com {m.ndim} dimensões; esperadas 2")
    return np.packbits(m.astype(bool, copy=False).ravel())


def desempacotar_mascara(dados, altura: int, largura: int) -> np.ndarray:
    """Máscara booleana ``(altura, largura)`` a partir dos bits empacotados por :func:`empacotar_mascara`."""
    n = int(altura) * int(largura)
    dados = np.asarray(dados, dtype=np.uint8)
    if dados.size != (n + 7) // 8:
        raise ValueError(f"{dados.size} bytes não correspondem a uma máscara de {altura} x {largura}")
    return np.unpackbits(dados)[:n].reshape(int(altura), int(largura)).astype(bool)


def concatenar(partes: list, dtype, cauda: tuple = ()) -> tuple[np.ndarray, np.ndarray]:
    """Junta vetores de tamanho variável: ``(dados, inicio)``, com ``inicio`` de ``n + 1`` posições.

    ``None`` vira um trecho vazio. O trecho da imagem ``i`` é ``dados[inicio[i]:inicio[i + 1]]``.
    """
    inicio = np.zeros(len(partes) + 1, dtype=np.int64)
    blocos = []
    for i, parte in enumerate(partes):
        bloco = np.zeros((0, *cauda), dtype=dtype) if parte is None else np.asarray(parte, dtype=dtype)
        if bloco.shape[1:] != tuple(cauda):
            raise ValueError(f"trecho {i} com forma {bloco.shape}; esperado (n, {', '.join(map(str, cauda))})")
        blocos.append(bloco)
        inicio[i + 1] = inicio[i] + bloco.shape[0]
    dados = np.concatenate(blocos) if blocos else np.zeros((0, *cauda), dtype=dtype)
    return dados, inicio


def trecho(dados: np.ndarray, inicio: np.ndarray, i: int) -> np.ndarray:
    """Trecho da imagem ``i`` de um vetor gravado por :func:`concatenar`."""
    return dados[int(inicio[i]):int(inicio[i + 1])]


# ----------------------------------------------------------------------------
# Leitura do rastro e definição de "tem geometria" (seções 4.2.2 e 4.2.3)
# ----------------------------------------------------------------------------

def _matriz(valor) -> np.ndarray | None:
    try:
        return np.asarray(valor, dtype=np.float32)
    except (TypeError, ValueError):
        return None


def tem_geometria_pelas_condicoes(no_geometria: bool, pol_pupila, pol_iris, pol_globo, nos: dict) -> tuple[bool, str]:
    """Definição 4.2.3: ``(tem geometria, motivo)``; o motivo é ``""``, ``"sem_no"`` ou ``"invalida"``.

    1. o nó ``geometry_estimation`` deixou resultado; 2. ``pol_pupila`` e ``pol_iris`` têm forma (512, 2) e só valores
    finitos, e ``pol_globo`` tem pelo menos 3 pontos finitos; 3. os nós ``eye_center_estimation``,
    ``eye_orientation``, ``segmentation_binarization`` e ``specular_reflection_detection`` deixaram resultado;
    4. a caixa do polígono da íris tem largura e altura maiores que zero. Quem cumpre 1 e falha em 2, 3 ou 4 fica
    sem geometria, com o motivo ``invalida``.
    """
    if not no_geometria:
        return False, MOTIVO_SEM_NO
    for poligono in (pol_pupila, pol_iris):
        if poligono is None or poligono.shape != (N_PONTOS, 2) or not bool(np.isfinite(poligono).all()):
            return False, MOTIVO_INVALIDA
    if pol_globo is None or pol_globo.ndim != 2 or pol_globo.shape[1:] != (2,):
        return False, MOTIVO_INVALIDA
    if int(np.isfinite(pol_globo).all(axis=1).sum()) < 3:
        return False, MOTIVO_INVALIDA
    if not all(bool(nos.get(nome)) for nome in NOS_EXIGIDOS):
        return False, MOTIVO_INVALIDA
    largura = float(pol_iris[:, 0].max()) - float(pol_iris[:, 0].min())
    altura = float(pol_iris[:, 1].max()) - float(pol_iris[:, 1].min())
    if not (largura > 0.0 and altura > 0.0):
        return False, MOTIVO_INVALIDA
    return True, ""


def _mascara_do_no(valor, altura: int, largura: int, nome: str) -> np.ndarray:
    mascara = np.asarray(valor.mask).astype(bool)
    if mascara.shape != (altura, largura):
        raise ValueError(f"máscara do nó {nome} com forma {mascara.shape}; a imagem tem ({altura}, {largura})")
    return mascara


def ler_rastro(rastro, altura: int, largura: int, gerar_mascara_da_iris, contorno_para_mascara) -> dict:
    """Registro de geometria de UMA imagem, lido do rastro do pipeline logo depois de ``extract_template``.

    ``rastro`` é ``pipeline.call_trace`` (basta ter ``get(nome)``); ``gerar_mascara_da_iris`` é
    ``iris.nodes.normalization.utils.generate_iris_mask`` e ``contorno_para_mascara`` é
    ``iris.utils.common.contour_to_mask``, as duas do pacote instalado. Um nó que não rodou tem ``None`` no rastro
    (o pipeline limpa o rastro ao começar e para no primeiro erro); o resultado de um nó recusado por validador
    fica no rastro, porque o gravador do rastro é o primeiro retorno de chamada do nó.
    """
    altura, largura = int(altura), int(largura)
    nos = {nome: rastro.get(nome) is not None for nome in NOS_LIDOS}
    geo: dict = {
        "nos": nos, "n_pontos": (-1, -1, -1), "pol_pupila": None, "pol_iris": None, "pol_globo": None,
        "centro": None, "orientacao": float("nan"), "caixa_iris": None, "iris_normalizada": None,
        "masc_normalizada": None, "ruido_agregado_sha256": "", "tem_normalizada": False,
        **{nome: None for nome in MASCARAS},
    }
    cilios = reflexo = None
    if nos[NO_BINARIZACAO]:
        # pipeline.yaml, linhas 60 a 62 e 162 a 164: o item de índice 1 é a máscara de ruído (cílios)
        cilios = _mascara_do_no(rastro.get(NO_BINARIZACAO)[1], altura, largura, NO_BINARIZACAO)
        geo["masc_cilios"] = empacotar_mascara(cilios)
    if nos[NO_REFLEXO]:
        reflexo = _mascara_do_no(rastro.get(NO_REFLEXO), altura, largura, NO_REFLEXO)
        geo["masc_reflexo"] = empacotar_mascara(reflexo)
    if nos[NO_RUIDO]:
        agregado = _mascara_do_no(rastro.get(NO_RUIDO), altura, largura, NO_RUIDO)
        geo["ruido_agregado_sha256"] = hashlib.sha256(empacotar_mascara(agregado).tobytes()).hexdigest()
    if nos[NO_CENTROS]:
        c = rastro.get(NO_CENTROS)
        geo["centro"] = np.asarray([c.pupil_x, c.pupil_y, c.iris_x, c.iris_y], dtype=np.float64)
    if nos[NO_ORIENTACAO]:
        geo["orientacao"] = float(rastro.get(NO_ORIENTACAO).angle)
    if nos[NO_CAIXA]:
        caixa = rastro.get(NO_CAIXA)
        geo["caixa_iris"] = np.asarray([caixa.x_min, caixa.y_min, caixa.x_max, caixa.y_max], dtype=np.float64)
    if nos[NO_NORMALIZACAO]:
        normalizada = rastro.get(NO_NORMALIZACAO)
        imagem = np.asarray(normalizada.normalized_image)
        mascara = np.asarray(normalizada.normalized_mask)
        if imagem.shape == FORMA_NORMALIZADA and mascara.shape == FORMA_NORMALIZADA and imagem.dtype == np.uint8:
            geo["iris_normalizada"] = np.ascontiguousarray(imagem)
            geo["masc_normalizada"] = empacotar_mascara(mascara)
            geo["tem_normalizada"] = True
    poligonos = rastro.get(NO_GEOMETRIA)
    pol_pupila = pol_iris = pol_globo = None
    if poligonos is not None:
        pol_pupila, pol_iris = _matriz(poligonos.pupil_array), _matriz(poligonos.iris_array)
        pol_globo = _matriz(poligonos.eyeball_array)
        geo["n_pontos"] = tuple(-1 if p is None or p.ndim == 0 else int(p.shape[0]) for p in (pol_pupila, pol_iris, pol_globo))
        if pol_pupila is not None and pol_pupila.shape == (N_PONTOS, 2):
            geo["pol_pupila"] = pol_pupila
        if pol_iris is not None and pol_iris.shape == (N_PONTOS, 2):
            geo["pol_iris"] = pol_iris
        if pol_globo is not None and pol_globo.ndim == 2 and pol_globo.shape[1:] == (2,):
            geo["pol_globo"] = pol_globo
    tem, motivo = tem_geometria_pelas_condicoes(poligonos is not None, pol_pupila, pol_iris, pol_globo, nos)
    geo["tem_geometria"], geo["motivo"] = tem, motivo
    if tem:
        # A íris que o open-iris usa para normalizar: polígono da íris ∩ polígono do globo, menos o ruído
        # (normalization/utils.py, linhas 9 a 27), com a própria função do pacote.
        iris = np.asarray(gerar_mascara_da_iris(poligonos, cilios | reflexo)).astype(bool)
        pupila = np.asarray(contorno_para_mascara(poligonos.pupil_array, (largura, altura))).astype(bool)
        for nome, mascara in (("masc_iris", iris), ("masc_pupila", pupila)):
            if mascara.shape != (altura, largura):
                raise ValueError(f"{nome} com forma {mascara.shape}; a imagem tem ({altura}, {largura})")
            geo[nome] = empacotar_mascara(mascara)
    return geo


def funcoes_do_openiris() -> tuple:
    """``(generate_iris_mask, contour_to_mask)`` do open-iris instalado, sem alteração."""
    from iris.nodes.normalization.utils import generate_iris_mask
    from iris.utils.common import contour_to_mask

    return generate_iris_mask, contour_to_mask


# ----------------------------------------------------------------------------
# Controle bit a bit contra a extração registrada (CG1 e CG2)
# ----------------------------------------------------------------------------

def bytes_do_codigo(forma) -> int:
    return (int(np.prod([int(v) for v in forma])) + 7) // 8


def _codigos(matriz, n: int, n_bytes: int) -> np.ndarray | None:
    """Matriz ``(n, n_bytes)``; um conjunto sem nenhum template tem zero colunas e vira zeros (como em
    ``openiris_extract.concatenate_shards``). Outra largura devolve ``None`` (forma inesperada)."""
    matriz = np.asarray(matriz, dtype=np.uint8)
    if matriz.ndim != 2 or matriz.shape[0] != n:
        return None
    if matriz.shape[1] == 0:
        return np.zeros((n, n_bytes), dtype=np.uint8)
    return matriz if matriz.shape[1] == n_bytes else None


def comparar_com_referencia(novo: dict, ref: dict, forma_esperada, campos_qualidade=None) -> dict:
    """Controles CG1 e CG2, imagem a imagem, entre um conjunto reextraído e as mesmas linhas de ``codes.npz``.

    ``novo`` e ``ref`` têm ``ok``, ``iris_codes``, ``mask_codes``, ``code_shape``, ``error_type``, ``error_stage`` e os
    campos de qualidade, com as imagens na mesma ordem. Devolve vetores booleanos: ``ok_igual``,
    ``iris_codes_iguais``, ``mask_codes_iguais``, ``identica`` (as três anteriores, CG1), ``erro_tipo_igual``,
    ``erro_no_igual`` e ``qualidade_igual`` (CG2; igualdade de float32, com NaN igual a NaN).

    ``code_shape`` tem de ser a forma esperada sempre que o conjunto tem algum template; se não for, nenhuma imagem
    com template conta como idêntica.
    """
    campos = tuple(OE.QUALITY_FIELDS if campos_qualidade is None else campos_qualidade)
    forma = tuple(int(v) for v in forma_esperada)
    n_bytes = bytes_do_codigo(forma)
    ok_novo, ok_ref = np.asarray(novo["ok"], dtype=bool), np.asarray(ref["ok"], dtype=bool)
    n = int(ok_novo.size)
    if ok_ref.size != n:
        raise ValueError(f"a referência tem {ok_ref.size} imagens e o conjunto novo, {n}")
    saida = {"ok_igual": ok_novo == ok_ref}
    forma_ok = True
    for lado, ok in ((novo, ok_novo), (ref, ok_ref)):
        if ok.any() and tuple(int(v) for v in np.asarray(lado["code_shape"]).ravel()) != forma:
            forma_ok = False
    for chave, coluna in (("iris_codes", "iris_codes_iguais"), ("mask_codes", "mask_codes_iguais")):
        a, b = _codigos(novo[chave], n, n_bytes), _codigos(ref[chave], n, n_bytes)
        if a is None or b is None:
            iguais = np.zeros(n, dtype=bool)
        else:
            iguais = (a == b).all(axis=1)
        if not forma_ok:
            iguais = iguais & ~(ok_novo | ok_ref)
        saida[coluna] = iguais
    saida["identica"] = saida["ok_igual"] & saida["iris_codes_iguais"] & saida["mask_codes_iguais"]
    saida["erro_tipo_igual"] = np.asarray(novo["error_type"]).astype(str) == np.asarray(ref["error_type"]).astype(str)
    saida["erro_no_igual"] = np.asarray(novo["error_stage"]).astype(str) == np.asarray(ref["error_stage"]).astype(str)
    qualidade = np.ones(n, dtype=bool)
    for campo in campos:
        a, b = np.asarray(novo[campo], dtype=np.float32), np.asarray(ref[campo], dtype=np.float32)
        qualidade &= (a == b) | (np.isnan(a) & np.isnan(b))
    saida["qualidade_igual"] = qualidade
    return saida


CHAVES_DA_REFERENCIA = ("ok", "iris_codes", "mask_codes", "error_type", "error_stage")


def carregar_referencia(caminho: Path) -> dict:
    """``codes.npz`` da extração registrada, só com o que os controles usam (o arquivo nunca é regravado)."""
    with np.load(caminho, allow_pickle=False) as dados:
        ref = {chave: dados[chave] for chave in (*CHAVES_DA_REFERENCIA, *OE.QUALITY_FIELDS)}
        ref["image_ids"] = np.asarray(dados["image_ids"]).astype(str)
        ref["code_shape"] = tuple(int(v) for v in dados["code_shape"])
    ref["ok"] = np.asarray(ref["ok"], dtype=bool)
    for chave in ("error_type", "error_stage"):
        ref[chave] = np.asarray(ref[chave]).astype(str)
    return ref


def recorte_da_referencia(ref: dict, linhas) -> dict:
    """As linhas ``linhas`` da referência (mesmas chaves, ``code_shape`` inteiro)."""
    indice = np.asarray(linhas, dtype=np.int64)
    recorte = {chave: valor[indice] for chave, valor in ref.items() if chave != "code_shape"}
    recorte["code_shape"] = ref["code_shape"]
    return recorte


# ----------------------------------------------------------------------------
# Ambiente e impressão digital (seção 4.2.1 e controle CG0)
# ----------------------------------------------------------------------------

def modelo_do_cache_local(baixar=None, repositorio: str | None = None, pasta_do_cache=None, nome: str | None = None) -> Path:
    """Caminho do modelo de segmentação no cache local. NUNCA baixa: só ``local_files_only=True``.

    Os argumentos existem para o teste; em uso normal vêm do ``huggingface_hub`` e do open-iris instalados. Se o
    modelo não estiver no cache, a execução é recusada e o caso vai ao autor (seção 4.2.1).
    """
    if baixar is None or repositorio is None or nome is None:
        import inspect

        from huggingface_hub import hf_hub_download
        from iris.nodes.segmentation.multilabel_segmentation_interface import (
            MultilabelSemanticSegmentationInterface as Interface,
        )
        from iris.nodes.segmentation.onnx_multilabel_segmentation import ONNXMultilabelSegmentation

        baixar = hf_hub_download
        repositorio, pasta_do_cache = Interface.HUGGING_FACE_REPO_ID, Interface.MODEL_CACHE_DIR
        nome = inspect.signature(ONNXMultilabelSegmentation.create_from_hugging_face).parameters["model_name"].default
    try:
        return Path(baixar(local_files_only=True, repo_id=repositorio, cache_dir=pasta_do_cache, filename=nome))
    except Exception as exc:
        raise AmbienteRecusado(f"o modelo de segmentação {nome} não está no cache local ({type(exc).__name__}); "
                               "nenhum download é feito: o X02 não começa e o caso vai ao autor") from exc


def conferir_ambiente(esperado: dict) -> dict:
    """Seção 4.2.1 (Ambiente): versões e hashes contra os esperados; qualquer diferença impede a execução."""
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
    info["segmentation_model_bytes"] = int(modelo.stat().st_size)
    info["segmentation_model_sha256"] = sha256_arquivo(modelo)
    for chave in ("segmentation_model", "segmentation_model_sha256"):
        if esperado.get(chave) is not None and str(info[chave]) != str(esperado[chave]):
            raise AmbienteRecusado(f"{chave} = {info[chave]!r}; esperado {esperado[chave]!r}")
    return info


def hashes_do_codigo() -> dict:
    """SHA-256 deste script e do ``openiris_extract.py`` carregado."""
    return {
        "sha256_trabalhador": sha256_arquivo(Path(__file__).resolve()),
        "sha256_openiris_extract": sha256_arquivo(Path(OE.__file__).resolve()),
    }


def conferir_codigo(hashes: dict, esperado: dict) -> None:
    alvo = esperado.get("sha256_openiris_extract")
    if alvo is not None and hashes["sha256_openiris_extract"] != str(alvo):
        raise AmbienteRecusado(f"openiris_extract.py carregado tem SHA-256 {hashes['sha256_openiris_extract']}; "
                               f"esperado {alvo}")


def impressao_digital(info: dict, sha_trabalhador: str, sha_openiris_extract: str, formato: int | None = None) -> str:
    """Impressão digital dos blocos (seção 4.2.1, Retomada): 16 primeiros hexadecimais do SHA-256 do JSON ordenado.

    Entra o que torna dois blocos comparáveis: versões, hashes do ``pipeline.yaml``, do modelo, de
    ``openiris_extract.py`` e deste trabalhador, validadores ligados e formato.
    """
    carga = {
        "format": int(OE.FORMAT_VERSION if formato is None else formato),
        "formato_x02": int(FORMATO_X02),
        "open_iris": info["open_iris"],
        "onnxruntime": info["onnxruntime"],
        "pipeline_config_sha256": info["pipeline_config_sha256"],
        "segmentation_model_sha256": info["segmentation_model_sha256"],
        "quality_gates": True,
        "sha256_trabalhador": str(sha_trabalhador),
        "sha256_openiris_extract": str(sha_openiris_extract),
    }
    return hashlib.sha256(json.dumps(carga, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _conferir_threads_onnx(pipeline) -> int:
    opcoes = pipeline.nodes["segmentation"].params.session.get_session_options()
    if opcoes.intra_op_num_threads != 1:
        raise AmbienteRecusado(f"não foi possível fixar as threads do onnxruntime: {opcoes.intra_op_num_threads} != 1")
    return int(opcoes.intra_op_num_threads)


def construir_pipeline():
    """O pipeline padrão do sistema B: ``build_pipeline(ort_threads=1, quality_gates=True)``, sem alteração."""
    pipeline = OE.build_pipeline(ort_threads=1, quality_gates=True)
    _conferir_threads_onnx(pipeline)
    return pipeline


def descrever_pipeline(pipeline) -> dict:
    """Nós na ordem do ``pipeline.yaml`` e o primeiro retorno de chamada de cada um (controle CG0)."""
    nos = []
    for nome, no in pipeline.nodes.items():
        retornos = [type(c).__name__ for c in getattr(no, "_callbacks", [])]
        nos.append({"nome": nome, "classe": f"{type(no).__module__}.{type(no).__qualname__}", "retornos": retornos})
    return {
        "nos": nos,
        "disabled_qa": [classe.__name__ for classe in getattr(pipeline.env, "disabled_qa", [])],
        "intra_op_num_threads": _conferir_threads_onnx(pipeline),
    }


# ----------------------------------------------------------------------------
# Uma imagem (seção 4.2.1, "Cada imagem")
# ----------------------------------------------------------------------------

def processar_imagem(pipeline, tarefa: tuple, funcoes: tuple | None = None) -> dict:
    """Uma imagem, na ordem da seção 4.2.1: limpa o rastro, confere os bytes, lê, extrai e lê o rastro.

    ``tarefa`` é ``(image_id, caminho, olho, sha256 do manifesto, largura, altura)``. Devolve
    ``{"registro", "geo", "parada"}``; ``parada`` é o motivo que para a execução (hash divergente, arquivo ilegível
    ou forma diferente da do manifesto), ou ``None``.
    """
    image_id, caminho, olho, sha_esperado, largura, altura = tarefa
    registro = OE.empty_record(image_id)
    inicio_total = time.perf_counter()

    def parar(motivo: str) -> dict:
        return {"registro": registro, "geo": None, "parada": motivo}

    try:
        pipeline.call_trace.clean()  # 1. o rastro da imagem anterior nunca é lido como se fosse desta
        try:
            dados = Path(caminho).read_bytes()  # 2. bytes do arquivo contra o manifesto
        except OSError as exc:
            return parar(f"{image_id}: arquivo ilegível ({type(exc).__name__})")
        obtido = hashlib.sha256(dados).hexdigest()
        del dados
        if obtido != sha_esperado:
            return parar(f"{image_id}: SHA-256 do arquivo ({obtido}) diferente do manifesto ({sha_esperado})")
        inicio = time.perf_counter()
        imagem = OE.read_image(caminho)  # 3. leitura e extração, sem alteração
        read_ms = (time.perf_counter() - inicio) * 1000.0
        if imagem is None:
            return parar(f"{image_id}: arquivo ilegível (a decodificação não devolveu imagem)")
        if imagem.ndim != 2 or imagem.shape != (int(altura), int(largura)):
            return parar(f"{image_id}: imagem decodificada com forma {tuple(imagem.shape)}; o manifesto diz "
                         f"({int(altura)}, {int(largura)})")
        decod = hashlib.sha256(np.ascontiguousarray(imagem).tobytes()).hexdigest()
        registro, _ = OE.extract_template(pipeline, imagem, image_id, olho)
        registro["read_ms"] = read_ms
        inicio = time.perf_counter()
        gerar, contorno = funcoes if funcoes is not None else funcoes_do_openiris()
        geo = ler_rastro(pipeline.call_trace, int(altura), int(largura), gerar, contorno)  # 4. rastro
        geo.update(decod_sha256=decod, altura=int(altura), largura=int(largura),
                   rastro_ms=(time.perf_counter() - inicio) * 1000.0)
    except Exception as exc:
        registro.update(ok=False, iris=None, mask=None, error_type=type(exc).__name__, error_stage="trabalhador",
                        error_kind="infra", error=f"{type(exc).__name__}: {exc}"[:OE.ERROR_MESSAGE_MAX])
        return {"registro": registro, "geo": None, "parada": None}
    geo["total_ms"] = (time.perf_counter() - inicio_total) * 1000.0
    return {"registro": registro, "geo": geo, "parada": None}


def pico_de_memoria_mb(quem: str = "proprio") -> float:
    """Pico de memória residente, em MB (``ru_maxrss`` vem em bytes no macOS e em kB no Linux)."""
    import resource

    alvo = resource.RUSAGE_SELF if quem == "proprio" else resource.RUSAGE_CHILDREN
    valor = float(resource.getrusage(alvo).ru_maxrss)
    return valor / (1024.0 * 1024.0) if sys.platform == "darwin" else valor / 1024.0


# ----------------------------------------------------------------------------
# Processos trabalhadores
# ----------------------------------------------------------------------------

_ESTADO: dict = {"pipeline": None, "funcoes": None}


def _iniciar_processo() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    _ESTADO["pipeline"] = construir_pipeline()
    _ESTADO["funcoes"] = funcoes_do_openiris()


def _tarefa(tarefa: tuple) -> dict:
    resultado = processar_imagem(_ESTADO["pipeline"], tarefa, _ESTADO["funcoes"])
    resultado["pico_mb"] = pico_de_memoria_mb()
    return resultado


def conferir_resultado(resultado: dict) -> None:
    """Para a execução se a imagem não pôde ser processada (seção 4.2.1, "Sem isolamento imagem a imagem")."""
    if resultado["parada"]:
        raise ExecucaoParada(resultado["parada"])
    registro = resultado["registro"]
    if registro["error_kind"] in ("leitura", "infra") or resultado["geo"] is None:
        raise ExecucaoParada(f"{registro['image_id']}: registro de {registro['error_kind'] or 'infra'} "
                             f"({registro['error']})")


class Processos:
    """Processos ``spawn`` sem isolamento imagem a imagem: queda ou estouro de tempo param a execução."""

    def __init__(self, n_processos: int, tempo_limite: float) -> None:
        self.n_processos = int(n_processos)
        self.tempo_limite = float(tempo_limite)
        self.executor = ProcessPoolExecutor(
            max_workers=self.n_processos, mp_context=multiprocessing.get_context("spawn"),
            initializer=_iniciar_processo,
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

    def mapear(self, tarefas: list[tuple], ao_concluir=None) -> list[dict]:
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
                conferir_resultado(resultado)
                resultados[indice] = resultado
                if ao_concluir is not None:
                    ao_concluir(resultado)
            agora = time.monotonic()
            for futuro, (indice, inicio) in em_andamento.items():
                if agora - inicio > self.tempo_limite:
                    raise ExecucaoParada(f"{tarefas[indice][0]}: mais de {self.tempo_limite:.0f} s num processo")
        return resultados  # type: ignore[return-value]


# ----------------------------------------------------------------------------
# Manifesto, blocos e segmentos
# ----------------------------------------------------------------------------

def ler_manifesto(caminho: Path) -> list[dict]:
    """Linhas do manifesto da base, na ordem do arquivo."""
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
    return Path(pasta) / f"bloco_{inicio:06d}_{fim:06d}.npz"


def caminho_das_divergencias(pasta: Path, inicio: int, fim: int) -> Path:
    return Path(pasta) / f"divergencias_bloco_{inicio:06d}_{fim:06d}.csv"


def tabelas_de_divergencia(pasta: Path) -> list[Path]:
    return sorted(Path(pasta).glob("divergencias_bloco_*.csv"))


def bloco_reaproveitavel(caminho: Path, ids: list[str], impressao: str) -> bool:
    """Seção 4.2.1 (Retomada): um bloco só é reaproveitado com as mesmas imagens e a mesma impressão digital."""
    if not Path(caminho).is_file():
        return False
    try:
        with np.load(caminho, allow_pickle=False) as dados:
            if str(dados["fingerprint"]) != impressao or int(dados["formato_x02"]) != FORMATO_X02:
                return False
            return [str(v) for v in dados["image_ids"]] == list(ids)
    except Exception:
        return False


def arrays_do_bloco(resultados: list[dict], linhas, impressao: str, forma_esperada) -> dict:
    """Arrays de um bloco (seção 6.3): os campos de ``extract_template`` e os do rastro (seção 4.2.2)."""
    n = len(resultados)
    registros = [r["registro"] for r in resultados]
    geos = [r["geo"] for r in resultados]
    arrays = OE.records_to_arrays(registros)
    n_bytes = bytes_do_codigo(forma_esperada)
    for chave in ("iris_codes", "mask_codes"):
        if arrays[chave].shape[1] == 0:  # bloco sem nenhum template: completa com zeros, como concatenate_shards
            arrays[chave] = np.zeros((n, n_bytes), dtype=np.uint8)
    arrays["fingerprint"] = np.asarray(impressao)
    arrays["formato_x02"] = np.asarray(FORMATO_X02, dtype=np.int32)
    arrays["linhas"] = np.asarray(linhas, dtype=np.int64)
    arrays["altura"] = np.asarray([g["altura"] for g in geos], dtype=np.int32)
    arrays["largura"] = np.asarray([g["largura"] for g in geos], dtype=np.int32)
    arrays["decod_sha256"] = np.asarray([g["decod_sha256"] for g in geos], dtype=np.str_)
    arrays["tem_geometria"] = np.asarray([g["tem_geometria"] for g in geos], dtype=bool)
    arrays["geometria_invalida"] = np.asarray([g["motivo"] == MOTIVO_INVALIDA for g in geos], dtype=bool)
    arrays["tem_normalizada"] = np.asarray([g["tem_normalizada"] for g in geos], dtype=bool)
    arrays["nomes_dos_nos"] = np.asarray(NOS_LIDOS, dtype=np.str_)
    arrays["nos_com_resultado"] = np.asarray([[bool(g["nos"][nome]) for nome in NOS_LIDOS] for g in geos],
                                             dtype=bool).reshape(n, len(NOS_LIDOS))
    arrays["n_pontos"] = np.asarray([g["n_pontos"] for g in geos], dtype=np.int32).reshape(n, 3)
    for chave in ("pol_pupila", "pol_iris"):
        matriz = np.full((n, N_PONTOS, 2), np.nan, dtype=np.float32)
        for i, g in enumerate(geos):
            if g[chave] is not None:
                matriz[i] = g[chave]
        arrays[chave] = matriz
    arrays["pol_globo"], arrays["pol_globo_inicio"] = concatenar([g["pol_globo"] for g in geos], np.float32, (2,))
    centro = np.full((n, 4), np.nan, dtype=np.float64)
    caixa = np.full((n, 4), np.nan, dtype=np.float64)
    for i, g in enumerate(geos):
        if g["centro"] is not None:
            centro[i] = g["centro"]
        if g["caixa_iris"] is not None:
            caixa[i] = g["caixa_iris"]
    arrays["centro"], arrays["caixa_iris"] = centro, caixa
    arrays["orientacao"] = np.asarray([g["orientacao"] for g in geos], dtype=np.float64)
    for nome in MASCARAS:
        arrays[nome], arrays[f"{nome}_inicio"] = concatenar([g[nome] for g in geos], np.uint8)
    normalizada = np.zeros((n, *FORMA_NORMALIZADA), dtype=np.uint8)
    masc_normalizada = np.zeros((n, bytes_do_codigo(FORMA_NORMALIZADA)), dtype=np.uint8)
    for i, g in enumerate(geos):
        if g["tem_normalizada"]:
            normalizada[i] = g["iris_normalizada"]
            masc_normalizada[i] = g["masc_normalizada"]
    arrays["iris_normalizada"], arrays["masc_normalizada"] = normalizada, masc_normalizada
    arrays["ruido_agregado_sha256"] = np.asarray([g["ruido_agregado_sha256"] for g in geos], dtype=np.str_)
    arrays["rastro_ms"] = np.asarray([g["rastro_ms"] for g in geos], dtype=np.float32)
    arrays["total_ms"] = np.asarray([g["total_ms"] for g in geos], dtype=np.float32)
    return arrays


def gravar_divergencias(caminho: Path, base: str, linhas, bloco: str, arrays: dict, ref: dict, comparacao: dict) -> None:
    """Tabela de divergências do bloco (CG1): todas as imagens do bloco, só com identificadores e resultados."""
    tmp = Path(caminho).with_name(Path(caminho).name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(COLUNAS_DIVERGENCIAS))
        escritor.writeheader()
        for i, linha in enumerate(linhas):
            escritor.writerow({
                "base": base, "linha": int(linha), "image_id": str(arrays["image_ids"][i]), "bloco": bloco,
                "ok_registrado": int(bool(ref["ok"][i])), "ok_novo": int(bool(arrays["ok"][i])),
                **{coluna: int(bool(comparacao[coluna][i])) for coluna in COLUNAS_DA_COMPARACAO},
                "erro_tipo_registrado": str(ref["error_type"][i]), "erro_tipo_novo": str(arrays["error_type"][i]),
                "erro_no_registrado": str(ref["error_stage"][i]), "erro_no_novo": str(arrays["error_stage"][i]),
            })
    tmp.replace(caminho)


def anotar_segmento(pasta: Path, registro: dict) -> None:
    """Acrescenta uma linha a ``segmentos.jsonl`` (cada início ou retomada vira um segmento na procedência)."""
    with (Path(pasta) / "segmentos.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(registro, ensure_ascii=False, sort_keys=True) + "\n")


def numero_do_segmento(pasta: Path) -> int:
    arquivo = Path(pasta) / "segmentos.jsonl"
    if not arquivo.is_file():
        return 0
    return sum(1 for linha in arquivo.read_text(encoding="utf-8").splitlines() if '"evento": "inicio"' in linha)


def ler_linhas_pedidas(caminho: Path | None, n_imagens: int) -> list[int] | None:
    """Lista de linhas do manifesto a processar (piloto e rascunho); ``None`` é a base inteira."""
    if caminho is None:
        return None
    linhas = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if not isinstance(linhas, list) or not linhas or any(not isinstance(v, int) or isinstance(v, bool) for v in linhas):
        raise ValueError(f"{caminho}: a lista de linhas tem de ser uma lista não vazia de inteiros")
    if len(set(linhas)) != len(linhas) or min(linhas) < 0 or max(linhas) >= n_imagens:
        raise ValueError(f"{caminho}: linhas repetidas ou fora do manifesto (0 a {n_imagens - 1})")
    return [int(v) for v in linhas]


# ----------------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------------

def executar_extracao(args: argparse.Namespace) -> int:
    """Extração de uma base (ou de uma lista de linhas dela), em blocos, com o controle CG1 ao fim de cada bloco."""
    pasta = Path(args.saida).resolve()
    pasta_blocos = pasta / "blocos"
    manifesto = Path(args.manifesto).resolve()
    referencia = Path(args.referencia).resolve()
    raiz = Path(args.raw_root).resolve()
    esperado = json.loads(args.esperado) if args.esperado else {}
    forma = tuple(int(v) for v in (esperado.get("code_shape") or FORMA_PADRAO_DO_CODIGO))

    # Antes da primeira imagem: ambiente, código e entradas (CG0). Qualquer diferença impede a execução.
    info = conferir_ambiente(esperado)
    hashes = hashes_do_codigo()
    conferir_codigo(hashes, esperado)
    impressao = impressao_digital(info, hashes["sha256_trabalhador"], hashes["sha256_openiris_extract"])
    sha_manifesto, sha_referencia = sha256_arquivo(manifesto), sha256_arquivo(referencia)
    for nome, obtido in (("manifest_sha256", sha_manifesto), ("referencia_sha256", sha_referencia)):
        if esperado.get(nome) is not None and obtido != str(esperado[nome]):
            raise AmbienteRecusado(f"{nome} = {obtido}; esperado {esperado[nome]}")
    linhas_m = ler_manifesto(manifesto)
    ref = carregar_referencia(referencia)
    if [r["image_id"] for r in linhas_m] != [str(v) for v in ref["image_ids"]]:
        raise AmbienteRecusado(f"a ordem de image_ids de {referencia} não é a do manifesto {manifesto}")
    if ref["ok"].any() and tuple(ref["code_shape"]) != forma:
        raise AmbienteRecusado(f"code_shape da referência é {tuple(ref['code_shape'])}; esperado {forma}")
    pedidas = ler_linhas_pedidas(args.linhas, len(linhas_m))
    selecao = list(range(len(linhas_m))) if pedidas is None else pedidas
    ids = [linhas_m[r]["image_id"] for r in selecao]

    pasta.mkdir(parents=True, exist_ok=True)
    anteriores = tabelas_de_divergencia(pasta)
    if anteriores:
        LOG.error("há tabela de divergência do controle bit a bit em %s (%s). A extração parou nesse bloco e não é "
                  "retomada: continuar exige decisão do autor e adendo (especificação, seção 11, ponto 10).", pasta,
                  anteriores[0].name)
        return SAIDA_DIVERGENCIA
    pasta_blocos.mkdir(parents=True, exist_ok=True)
    limites = limites_dos_blocos(len(selecao), int(args.tamanho_do_bloco))
    a_fazer, substituidos = [], []
    for i, f in limites:
        caminho = caminho_do_bloco(pasta_blocos, i, f)
        if not bloco_reaproveitavel(caminho, ids[i:f], impressao):
            a_fazer.append((i, f))
            if caminho.is_file():
                substituidos.append(caminho.name)  # outras imagens ou outra impressão digital: refeito
    n_reaproveitadas = len(selecao) - sum(f - i for i, f in a_fazer)
    n_processos = max(1, min(int(args.workers), len(selecao)))
    segmento = numero_do_segmento(pasta)
    anotar_segmento(pasta, {
        "evento": "inicio", "segmento": segmento, "inicio_utc": agora_utc(), "pid": os.getpid(), "base": args.base,
        "codigo_id": args.codigo_id or None, "impressao_digital": impressao, "n_imagens": len(selecao),
        "lista_de_linhas": pedidas is not None, "n_blocos": len(limites), "n_blocos_a_fazer": len(a_fazer),
        "n_imagens_reaproveitadas": n_reaproveitadas, "blocos_substituidos": substituidos,
        "processos": n_processos, "tamanho_do_bloco": int(args.tamanho_do_bloco), "timeout_s": float(args.timeout),
    })
    LOG.info("base %s | open-iris %s | impressão digital %s | %d imagens | %d blocos (%d a processar, %d imagens "
             "reaproveitadas) | %d processo(s) x 1 thread ONNX", args.base, info["open_iris"], impressao, len(selecao),
             len(limites), len(a_fazer), n_reaproveitadas, n_processos)
    if substituidos:
        LOG.warning("%d bloco(s) com outras imagens ou outra impressão digital não são reaproveitados e serão "
                    "refeitos: %s", len(substituidos), ", ".join(substituidos[:5]))

    inicio_relogio = time.perf_counter()
    estado = {"feitas": 0, "sem_template": 0, "pico_filhos_mb": 0.0, "ultimo": time.perf_counter()}

    def fim_do_segmento(codigo: int, motivo: str) -> int:
        anotar_segmento(pasta, {
            "evento": "fim", "segmento": segmento, "fim_utc": agora_utc(), "codigo_de_saida": int(codigo),
            "motivo": motivo, "imagens_processadas": int(estado["feitas"]),
            "segundos": round(time.perf_counter() - inicio_relogio, 3),
            "pico_rss_filhos_mb": round(float(estado["pico_filhos_mb"]), 1),
            "pico_rss_principal_mb": round(pico_de_memoria_mb(), 1),
        })
        return codigo

    if a_fazer:
        # O pipeline é construído uma vez aqui: se o ambiente estiver quebrado, o erro aparece antes da primeira
        # imagem. Nenhuma imagem passa por este objeto.
        pipeline = construir_pipeline()
        del pipeline
        gc.collect()
        total = sum(f - i for i, f in a_fazer)

        def ao_concluir(resultado: dict) -> None:
            estado["feitas"] += 1
            estado["sem_template"] += not resultado["registro"]["ok"]
            estado["pico_filhos_mb"] = max(estado["pico_filhos_mb"], float(resultado.get("pico_mb") or 0.0))
            agora = time.perf_counter()
            if agora - estado["ultimo"] >= args.progress_seconds or estado["feitas"] == total:
                estado["ultimo"] = agora
                taxa = estado["feitas"] / max(agora - inicio_relogio, 1e-9)
                LOG.info("%d/%d imagens (%.1f%%) | %.2f img/s | sem template até aqui: %d | restam ~%.0f min",
                         estado["feitas"], total, 100 * estado["feitas"] / total, taxa, estado["sem_template"],
                         (total - estado["feitas"]) / taxa / 60)

        processos = Processos(n_processos, float(args.timeout))
        try:
            for i, f in a_fazer:
                tarefas = [(linhas_m[r]["image_id"], str(raiz / linhas_m[r]["rel_path"]), linhas_m[r]["eye"],
                            linhas_m[r]["content_sha256"], int(linhas_m[r]["width"]), int(linhas_m[r]["height"]))
                           for r in selecao[i:f]]
                resultados = processos.mapear(tarefas, ao_concluir)
                arrays = arrays_do_bloco(resultados, selecao[i:f], impressao, forma)
                ref_bloco = recorte_da_referencia(ref, selecao[i:f])
                comparacao = comparar_com_referencia(arrays, ref_bloco, forma)
                nome_do_bloco = caminho_do_bloco(pasta_blocos, i, f).stem
                if not bool(comparacao["identica"].all()):
                    # CG1: grava a tabela de divergências do bloco, termina com código 5 e não consolida nada.
                    tabela = caminho_das_divergencias(pasta, i, f)
                    gravar_divergencias(tabela, args.base, selecao[i:f], nome_do_bloco, arrays, ref_bloco, comparacao)
                    processos.fechar(matar=True)
                    LOG.error("CONTROLE BIT A BIT (CG1) DIVERGIU: %d de %d imagens do %s da base %s diferem da "
                              "extração registrada. Tabela em %s. O bloco não foi gravado e nada foi consolidado.",
                              int((~comparacao["identica"]).sum()), f - i, nome_do_bloco, args.base, tabela)
                    return fim_do_segmento(SAIDA_DIVERGENCIA, f"CG1 divergiu no {nome_do_bloco}")
                for coluna in COLUNAS_DA_COMPARACAO:
                    arrays[f"cg_{coluna}"] = comparacao[coluna]
                OE.save_npz(caminho_do_bloco(pasta_blocos, i, f), arrays)
        except ExecucaoParada as exc:
            processos.fechar(matar=True)
            LOG.error("EXECUÇÃO PARADA: %s. Os blocos concluídos ficam em %s; nada foi consolidado.", exc, pasta_blocos)
            return fim_do_segmento(SAIDA_PARADA, f"parada: {exc}")
        except KeyboardInterrupt as exc:
            processos.fechar(matar=True)
            LOG.warning("interrompida; os blocos concluídos ficam em %s (o mesmo comando retoma)", pasta_blocos)
            codigo = 143 if isinstance(exc, Terminado) else 130
            return fim_do_segmento(codigo, "interrompida")
        finally:
            processos.fechar(matar=True)

    relogio = time.perf_counter() - inicio_relogio
    conclusao = {
        "base": args.base, "formato_x02": FORMATO_X02, "impressao_digital": impressao,
        "codigo_id": args.codigo_id or None, "n_imagens": len(selecao), "lista_de_linhas": pedidas is not None,
        "linhas": pedidas, "tamanho_do_bloco": int(args.tamanho_do_bloco),
        "blocos": [caminho_do_bloco(pasta_blocos, i, f).name for i, f in limites],
        "manifest_sha256": sha_manifesto, "referencia_sha256": sha_referencia, "code_shape": list(forma),
        "versoes": info, **hashes, "processos": n_processos, "ort_threads": 1, "validadores_ligados": True,
        "decod_sha256": "SHA-256 dos bytes da matriz uint8 (altura, largura) decodificada, em ordem C",
        "concluida_utc": agora_utc(),
    }
    tmp = pasta / "CONCLUIDA.json.tmp"
    tmp.write_text(json.dumps(conclusao, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(pasta / "CONCLUIDA.json")  # por último: a presença do arquivo marca a base como concluída
    LOG.info("base %s concluída: %d imagens em %d blocos em %s", args.base, len(selecao), len(limites), pasta_blocos)
    if estado["feitas"]:
        LOG.info("nesta invocação: %d imagens em %.1f s (%.2f img/s com %d processo(s))", estado["feitas"], relogio,
                 estado["feitas"] / max(relogio, 1e-9), n_processos)
    return fim_do_segmento(SAIDA_OK, "concluída")


def executar_info(args: argparse.Namespace) -> int:
    """Chamada só de informação (controle CG0): ambiente, hashes e pipeline construído. Não lê imagem."""
    esperado = json.loads(args.esperado) if args.esperado else {}
    info = conferir_ambiente(esperado)
    hashes = hashes_do_codigo()
    conferir_codigo(hashes, esperado)
    pipeline = construir_pipeline()
    carga = {
        "info": info, "hashes": hashes,
        "impressao_digital": impressao_digital(info, hashes["sha256_trabalhador"], hashes["sha256_openiris_extract"]),
        "impressao_digital_padrao": OE.settings_fingerprint(info, True),
        "pipeline": descrever_pipeline(pipeline),
        "formato_x02": FORMATO_X02, "n_pontos": N_PONTOS, "forma_normalizada": list(FORMA_NORMALIZADA),
        "nos_lidos": list(NOS_LIDOS), "nos_exigidos": list(NOS_EXIGIDOS),
        "campos_de_qualidade": list(OE.QUALITY_FIELDS),
        "variaveis_de_threads": {v: os.environ.get(v) for v in VARIAVEIS_DE_THREADS},
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "criado_utc": agora_utc(),
    }
    del pipeline
    gc.collect()
    destino = Path(args.saida).resolve()
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(destino.name + ".tmp")
    tmp.write_text(json.dumps(carga, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(destino)
    return SAIDA_OK


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trabalhador do bloco X02 (roda em .venv-openiris).")
    sub = parser.add_subparsers(dest="comando", required=True)
    info = sub.add_parser("info", help="confere o ambiente e descreve o pipeline padrão (não lê imagem)")
    info.add_argument("--saida", required=True, type=Path, help="arquivo JSON de saída")
    info.add_argument("--esperado", default="", help="JSON com versões e hashes esperados")
    extrair = sub.add_parser("extrair", help="extrai a geometria de uma base, em blocos, com o controle bit a bit")
    extrair.add_argument("--base", required=True, help="nome da base (thousand, interval ou lamp)")
    extrair.add_argument("--manifesto", required=True, type=Path)
    extrair.add_argument("--raw-root", required=True, type=Path)
    extrair.add_argument("--referencia", required=True, type=Path, help="codes.npz da extração registrada (só lido)")
    extrair.add_argument("--saida", required=True, type=Path, help="pasta da base (blocos/, extract.log)")
    extrair.add_argument("--linhas", type=Path, default=None,
                         help="JSON com as linhas do manifesto a processar (piloto e rascunho); sem ele, a base inteira")
    extrair.add_argument("--workers", type=int, default=2)
    extrair.add_argument("--tamanho-do-bloco", type=int, default=200)
    extrair.add_argument("--timeout", type=float, default=300.0)
    extrair.add_argument("--progress-seconds", type=float, default=30.0)
    extrair.add_argument("--codigo-id", default="")
    extrair.add_argument("--esperado", default="", help="JSON com versões, hashes e forma do código esperados")
    return parser


def main(argv=None) -> int:
    args = criar_parser().parse_args(argv)
    if args.comando == "extrair" and (args.tamanho_do_bloco <= 0 or args.workers <= 0 or args.timeout <= 0):
        print("ERRO: --tamanho-do-bloco, --workers e --timeout devem ser positivos", file=sys.stderr)
        return SAIDA_USO
    formato = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    manipuladores: list[logging.Handler] = [logging.StreamHandler()]
    if args.comando == "extrair":
        Path(args.saida).mkdir(parents=True, exist_ok=True)
        manipuladores.append(logging.FileHandler(Path(args.saida) / "extract.log", encoding="utf-8"))
    for manipulador in manipuladores:
        manipulador.setFormatter(formato)
        LOG.addHandler(manipulador)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    anterior = None
    try:
        def tratar(numero, _quadro):
            raise Terminado(f"sinal {signal.Signals(numero).name}")

        try:
            anterior = signal.signal(signal.SIGTERM, tratar)
        except ValueError:  # fora da thread principal
            anterior = None
        return executar_extracao(args) if args.comando == "extrair" else executar_info(args)
    except AmbienteRecusado as exc:
        LOG.error("AMBIENTE RECUSADO (nenhuma imagem foi lida): %s", exc)
        return SAIDA_AMBIENTE
    except ExecucaoParada as exc:
        LOG.error("EXECUÇÃO PARADA: %s", exc)
        return SAIDA_PARADA
    except (FileNotFoundError, ValueError) as exc:
        LOG.error("ERRO DE USO (nenhuma imagem foi lida): %s", exc)
        return SAIDA_USO
    except Terminado:
        LOG.warning("SIGTERM recebido; execução interrompida (o mesmo comando retoma)")
        return 143
    except KeyboardInterrupt:
        LOG.warning("interrompida; o mesmo comando retoma")
        return 130
    finally:
        if anterior is not None:
            signal.signal(signal.SIGTERM, anterior)
        for manipulador in manipuladores:
            LOG.removeHandler(manipulador)
            manipulador.close()


if __name__ == "__main__":
    sys.exit(main())
