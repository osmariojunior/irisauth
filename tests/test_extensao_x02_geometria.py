"""Testes do bloco X02 (``irisauth.experiments.a1.x02_geometria`` e o trabalhador), só com dados FABRICADOS.

**EXTENSÃO, post hoc.** Especificação: ``docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md``
(parte X02: seções 1, 4.2, 4.3, 4.11, 5.1, 6.3 e 7.2).

Os testes de unidade conferem uma definição, um controle ou uma frase da especificação num caso cujo resultado se sabe
de antemão. Os de ponta a ponta montam, numa pasta temporária, um projeto em miniatura (manifestos, arquivos "brutos"
que são PNG sintéticos de cor única, ``codes.npz`` fabricados e a seção ``x02_geometria`` de ``extensao_a1.yaml``) e
rodam o lançador e o trabalhador DE VERDADE, no mesmo processo: o subprocesso é trocado por uma chamada a
``trabalhador.main``, o conjunto de processos ``spawn`` por um executor que roda as tarefas na hora, e o open-iris por
um substituto que preenche o rastro do pipeline com geometrias fabricadas. O open-iris não roda aqui, nenhuma imagem
real é lida e nenhum dado registrado é tocado.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from irisauth.config import load_config
from irisauth.data.preprocess import canary_rows
from irisauth.experiments.a1 import base
from irisauth.experiments.a1 import x02_geometria as m
from irisauth.experiments.a1 import x02_geometria_trabalhador as trab

RAIZ_REAL = Path(__file__).resolve().parents[1]
PARAMS_REAIS = yaml.safe_load((RAIZ_REAL / "configs" / "extensao_a1.yaml").read_text(encoding="utf-8"))["x02_geometria"]
ORDEM = [str(v) for v in PARAMS_REAIS["ordem_dos_nos"]]
FORMA = (16, 256, 2, 2)
N_BYTES = 2048
CAMPOS_Q = trab.OE.QUALITY_FIELDS
TAMANHO_DO_BLOCO = 10
N_CANARIO = 4


# =============================================================================
# Substitutos das funções do open-iris (transcritas do pacote instalado em .venv-openiris)
# =============================================================================

def contorno_para_mascara(vertices, forma):
    """``iris.utils.common.contour_to_mask``: ``forma`` é (largura, altura)."""
    largura, altura = forma
    mascara = np.zeros(shape=(altura, largura, 1))
    cv2.fillPoly(mascara, pts=[np.round(vertices).astype(np.int32)], color=(255))
    return mascara[..., 0].astype(bool)


def gerar_mascara_da_iris(poligonos, ruido):
    """``iris.nodes.normalization.utils.generate_iris_mask``."""
    altura, largura = ruido.shape[:2]
    iris = contorno_para_mascara(poligonos.iris_array, (largura, altura))
    globo = contorno_para_mascara(poligonos.eyeball_array, (largura, altura))
    iris = iris & globo
    return ~(iris & ruido) & iris


FUNCOES = (gerar_mascara_da_iris, contorno_para_mascara)


def diametro_f32(poligono):
    """``iris.utils.math.estimate_diameter`` sobre o polígono em float32 (como o open-iris faz)."""
    p = np.asarray(poligono, dtype=np.float32)
    return float(np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1).max())


class Rastro:
    """``PipelineCallTraceStorage`` mínimo: ``get`` e ``clean``."""

    def __init__(self):
        self.d, self.limpezas = {}, 0

    def get(self, nome, padrao=None):
        return self.d.get(nome, padrao)

    def clean(self):
        self.d = {}
        self.limpezas += 1


class NodeResultsWriter:
    """Mesmo nome de classe do gravador do rastro do open-iris (só o nome é conferido)."""


def pipeline_fabricado():
    sessao = SimpleNamespace(get_session_options=lambda: SimpleNamespace(intra_op_num_threads=1))
    nos = {nome: SimpleNamespace(_callbacks=[NodeResultsWriter()], params=SimpleNamespace(session=sessao))
           for nome in ORDEM}
    return SimpleNamespace(nodes=nos, env=SimpleNamespace(disabled_qa=[]), call_trace=Rastro())


def contorno(cx, cy, rx, ry=None, n=512, angulo=0.0):
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ry = rx if ry is None else ry
    x, y = rx * np.cos(t), ry * np.sin(t)
    c, s = math.cos(angulo), math.sin(angulo)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], axis=1).astype(np.float32)


def geometria_fabricada(altura, largura, k, rng, raio=None):
    """Geometria plausível: íris de raio 38 a 44 px, pupila com 0,37 do raio, globo que corta o topo e o fundo."""
    cx, cy = largura / 2.0 + (k % 5) - 2.0, altura / 2.0 + (k % 3) - 1.0
    r = float(raio if raio is not None else 38 + (k % 7))
    cilios = np.zeros((altura, largura), dtype=bool)
    cilios[int(cy - r):int(cy - 0.7 * r), int(cx - r):int(cx + r)] = True
    reflexo = np.zeros((altura, largura), dtype=bool)
    reflexo[int(cy) - 2:int(cy) + 2, int(cx) - 2:int(cx) + 2] = True
    return {
        "pupila": contorno(cx + 0.5, cy - 0.5, 0.37 * r), "iris": contorno(cx, cy, r),
        "globo": contorno(cx, cy, 1.8 * r, 0.85 * r, n=200),
        "centros": (cx + 0.5, cy - 0.5, cx + 0.25, cy - 0.25), "angulo": 0.05 * (k % 3),
        "cilios": cilios, "reflexo": reflexo,
        "norm": rng.integers(0, 256, (128, 512), dtype=np.uint8), "norm_mask": rng.random((128, 512)) < 0.8,
    }


def nos_com_resultado(ok: bool, etapa: str, tipo: str) -> list[str]:
    """Nós que deixam resultado no rastro: todos, se o pipeline chega ao fim; senão os anteriores ao nó que falhou,
    e também ele quando a falha vem de um validador (o gravador do rastro é o primeiro retorno de chamada)."""
    if ok:
        return list(ORDEM)
    i = ORDEM.index(etapa)
    return ORDEM[: i + 1] if tipo == "validador" else ORDEM[:i]


def preencher_rastro(rastro: Rastro, g: dict, nos: list[str], adulterar: set) -> None:
    rastro.clean()
    pupila = g["pupila"]
    if "pupila_escalada" in adulterar:
        centro = pupila.mean(axis=0)
        pupila = (centro + 1.05 * (pupila - centro)).astype(np.float32)
    if "pupila_511" in adulterar:
        pupila = pupila[:511]
    agregado = g["cilios"] | g["reflexo"]
    if "ruido" in adulterar:
        agregado = agregado.copy()
        agregado[0, 0] = not agregado[0, 0]
    caixa = [float(g["iris"][:, 0].min()), float(g["iris"][:, 1].min()), float(g["iris"][:, 0].max()),
             float(g["iris"][:, 1].max())]
    if "caixa" in adulterar:
        caixa[2] += 0.5
    px, py, ix, iy = g["centros"]
    resultados = {
        "segmentation_binarization": (SimpleNamespace(), SimpleNamespace(mask=g["cilios"])),
        "specular_reflection_detection": SimpleNamespace(mask=g["reflexo"]),
        "eye_orientation": SimpleNamespace(angle=g["angulo"]),
        "eye_center_estimation": SimpleNamespace(pupil_x=px, pupil_y=py, iris_x=ix, iris_y=iy),
        "geometry_estimation": SimpleNamespace(pupil_array=pupila, iris_array=g["iris"], eyeball_array=g["globo"]),
        "noise_masks_aggregation": SimpleNamespace(mask=agregado),
        "normalization": SimpleNamespace(normalized_image=g["norm"], normalized_mask=g["norm_mask"]),
        "bounding_box_estimation": SimpleNamespace(x_min=caixa[0], y_min=caixa[1], x_max=caixa[2], y_max=caixa[3]),
    }
    for nome in nos:
        if nome == "normalization" and "sem_normalizacao" in adulterar:
            continue
        rastro.d[nome] = resultados.get(nome, SimpleNamespace(no=nome))


# =============================================================================
# Projeto fabricado
# =============================================================================

BASES = {
    # nome: (imagens, altura, largura, falhas {linha: (tipo, nó, validador ou algoritmo)})
    "thousand": (30, 120, 160, {2: ("VectorizationError", "vectorization", "algoritmo"),
                                5: ("VectorizationError", "vectorization", "algoritmo"),
                                8: ("MaskTooSmallError", "encoder", "validador"),
                                13: ("OcclusionError", "occlusion30_calculator", "validador")}),
    "interval": (12, 140, 160, {3: ("EyeOrientationEstimationError", "eye_orientation", "algoritmo"),
                                7: ("MaskTooSmallError", "encoder", "validador")}),
    "lamp": (16, 120, 160, {1: ("VectorizationError", "vectorization", "algoritmo"),
                            4: ("PupilIrisPropertyEstimationError", "pupil_to_iris_property_estimation", "algoritmo"),
                            9: ("OcclusionError", "occlusion30_calculator", "validador"),
                            12: ("SharpnessEstimationError", "sharpness_estimation", "validador"),
                            # validador no mesmo nó da razão pupila/íris: tem geometria e NÃO é geometria_recusada
                            14: ("Pupil2IrisValidatorErrorDilation", "pupil_to_iris_property_estimation", "validador")}),
}
DEPOIS_DA_GEOMETRIA = set(ORDEM[ORDEM.index("geometry_estimation") + 1:])
DEPOIS_DA_NORMALIZACAO = set(ORDEM[ORDEM.index("normalization") + 1:])


def _csv(path: Path, linhas: list[dict], colunas: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


def _ler(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _arquivos(raiz: Path) -> dict[str, str]:
    return {str(x.relative_to(raiz)): base.sha256_arquivo(x) for x in sorted(raiz.rglob("*")) if x.is_file()}


def info_fabricada(amb: dict) -> dict:
    return {"open_iris": str(amb["versao_open_iris"]), "onnxruntime": str(amb["versao_onnxruntime"]),
            "opencv": "4.7.0", "numpy": "1.24.4", "python": "3.10.0", "machine": "arm64",
            "pipeline_config": "pipeline.yaml", "pipeline_config_sha256": str(amb["pipeline_config_sha256"])}


def construir_projeto(tmp_path: Path, perfil: str = "teste") -> dict:
    """Projeto em miniatura com as entradas do X02; devolve caminhos e os dados fabricados."""
    rng = np.random.default_rng(20261120)
    raiz = tmp_path / "proj"
    (raiz / "configs").mkdir(parents=True)
    shutil.copy(RAIZ_REAL / "configs" / "base.yaml", raiz / "configs" / "base.yaml")
    (raiz / "configs" / "a1.yaml").write_text(yaml.safe_dump({
        "_base_": "base.yaml", "profile": perfil, "project_root": str(raiz),
        "paths": {"raw": "data/raw", "manifests": "data/manifests", "splits": "data/splits", "pairs": "data/pairs",
                  "artifacts": "artifacts/full", "results": "results/a1"},
    }, allow_unicode=True), encoding="utf-8")
    p = json.loads(json.dumps(PARAMS_REAIS))
    amb = p["ambiente_openiris"]
    # modelo de segmentação fabricado no "cache local" do teste
    modelo = tmp_path / "cache_hf" / str(amb["modelo_segmentacao"])
    modelo.parent.mkdir(parents=True)
    modelo.write_bytes(b"modelo ONNX fabricado")
    amb.update(modelo_segmentacao_sha256=base.sha256_arquivo(modelo), modelo_segmentacao_bytes=modelo.stat().st_size,
               openiris_extract_sha256=base.sha256_arquivo(Path(trab.OE.__file__)))
    amb["impressao_digital_padrao"] = trab.OE.settings_fingerprint(info_fabricada(amb), True)

    dados, geo, linha_de = {}, {}, {}
    esperado = {"com_template": {}, "com_geometria": {}, "com_normalizada": {}, "geometria_recusada": {}}
    entradas = {}
    for nome, (n, altura, largura, falhas) in BASES.items():
        ids = np.asarray([f"{nome}/{k // 2:03d}/{'LR'[k % 2]}/I{nome[0].upper()}{k:03d}" for k in range(n)])
        ok = np.ones(n, dtype=bool)
        tipo, etapa, especie = (np.asarray([""] * n, dtype=object) for _ in range(3))
        for r, (t, e, s) in falhas.items():
            ok[r], tipo[r], etapa[r], especie[r] = False, t, e, s
        geo[nome] = [geometria_fabricada(altura, largura, k, rng) for k in range(n)]
        iris_codes = np.zeros((n, N_BYTES), dtype=np.uint8)
        mask_codes = np.zeros((n, N_BYTES), dtype=np.uint8)
        iris_codes[ok] = rng.integers(0, 256, (int(ok.sum()), N_BYTES), dtype=np.uint8)
        mask_codes[ok] = rng.integers(0, 256, (int(ok.sum()), N_BYTES), dtype=np.uint8)
        tem_geo = ok | np.isin(etapa.astype(str), sorted(DEPOIS_DA_GEOMETRIA))
        tem_norm = ok | np.isin(etapa.astype(str), sorted(DEPOIS_DA_NORMALIZACAO))
        q = {c: rng.random(n).astype(np.float32) for c in CAMPOS_Q}
        q["pupil_iris_ratio"] = np.asarray([diametro_f32(g["pupila"]) / diametro_f32(g["iris"]) for g in geo[nome]],
                                           dtype=np.float32)
        q["pupil_iris_ratio"][~tem_geo | ((etapa == "pupil_to_iris_property_estimation")
                                          & (tipo == "PupilIrisPropertyEstimationError"))] = np.nan
        for c in ("sharpness", "mask_fraction"):
            q[c][~ok] = np.nan
        d = {
            "image_ids": ids, "ok": ok, "iris_codes": iris_codes, "mask_codes": mask_codes,
            "code_shape": np.asarray(FORMA, dtype=np.int32),
            "error": np.asarray([f"{t}: fabricada" if t else "" for t in tipo], dtype=np.str_),
            "error_type": tipo.astype(str), "error_stage": etapa.astype(str), "error_kind": especie.astype(str),
            "extract_ms": rng.uniform(2000, 4000, n).astype(np.float32), "read_ms": np.full(n, 1.5, np.float32),
            "iris_code_version": np.asarray("v0.1"), **q,
        }
        meta = {"fingerprint": amb["impressao_digital_padrao"], "workers": 4, "wall_seconds_this_run": 100.0 * n,
                "images_processed_this_run": n, "manifest_sha256": "x"}
        destino = raiz / "artifacts" / "full" / "openiris" / nome / "codes.npz"
        destino.parent.mkdir(parents=True)
        np.savez_compressed(destino, **d, meta=np.asarray(json.dumps(meta)))
        dados[nome] = d
        linha_de[nome] = {str(i): r for r, i in enumerate(ids)}
        # arquivos "brutos": PNG sintéticos de cor única, só para a leitura e a conferência dos bytes
        linhas = []
        for r, image_id in enumerate(ids):
            _, sujeito, lado, arquivo = image_id.split("/")
            rel = f"BASE-{nome}/{sujeito}/{lado}/{arquivo}.png"
            okc, buf = cv2.imencode(".png", np.full((altura, largura), r % 250, dtype=np.uint8))
            conteudo = buf.tobytes()
            (raiz / "data" / "raw" / rel).parent.mkdir(parents=True, exist_ok=True)
            (raiz / "data" / "raw" / rel).write_bytes(conteudo)
            linhas.append({"image_id": image_id, "dataset": nome, "subject_id": sujeito, "eye": lado,
                           "rel_path": rel, "width": largura, "height": altura,
                           "content_sha256": hashlib.sha256(conteudo).hexdigest()})
        manifesto = raiz / "data" / "manifests" / f"{nome}.csv"
        _csv(manifesto, linhas, list(linhas[0]))
        # metadados do cache (só as linhas de canário são lidas pelo X02)
        cache = raiz / "artifacts" / "full" / "cache" / f"{nome}_150x150_pad255.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"canary_rows": canary_rows(n, N_CANARIO), "image_ids": list(ids)}), encoding="utf-8")
        entradas[nome] = {"imagens": n, "manifest_sha256": base.sha256_arquivo(manifesto),
                          "codes_sha256": base.sha256_arquivo(destino)}
        esperado["com_template"][nome] = int(ok.sum())
        esperado["com_geometria"][nome] = int(tem_geo.sum())
        esperado["com_normalizada"][nome] = int(tem_norm.sum())
        esperado["geometria_recusada"][nome] = int(((etapa == "pupil_to_iris_property_estimation")
                                                    & (tipo == "PupilIrisPropertyEstimationError")).sum())
    nota = raiz / "docs" / "registros" / "autorizacoes" / "nota_fabricada.md"
    nota.parent.mkdir(parents=True)
    nota.write_text("Nota fabricada de liberação (teste).\n", encoding="utf-8")
    p.update(entradas=entradas, esperado=esperado, liberacao_do_autor_data_raw=str(nota.relative_to(raiz)),
             bloco_do_piloto={"base": "thousand", "linhas": [0, TAMANHO_DO_BLOCO]})
    p["extracao"]["tamanho_do_bloco"] = TAMANHO_DO_BLOCO
    falhas_vet = [r for r, (t, e, s) in sorted(BASES["thousand"][3].items()) if e == "vectorization"]
    linhas_piloto = {nome: sorted(set(canary_rows(BASES[nome][0], N_CANARIO))) for nome in BASES}
    linhas_piloto["thousand"] = sorted(set(linhas_piloto["thousand"]) | set(falhas_vet))
    geo_piloto = 0
    for nome, linhas in linhas_piloto.items():
        d = dados[nome]
        geo_piloto += int(sum(1 for r in linhas if d["ok"][r] or d["error_stage"][r] in DEPOIS_DA_GEOMETRIA))
    p["piloto"].update(linhas_canario_por_base=N_CANARIO, n_imagens=sum(len(v) for v in linhas_piloto.values()),
                       n_com_geometria_esperado=geo_piloto)
    p["piloto"]["falhas_de_vetorizacao"]["linhas_esperadas"] = falhas_vet
    p["plausibilidade"]["lp2_mediana_de_r"] = {"thousand": [30, 60], "interval": [30, 60], "lamp": [20, 80]}
    # travas da seção 1 (só valem no perfil completo): especificação e plano fabricados
    espec = raiz / "docs" / "registros" / "extensao_a1_20261120" / "X02_X03_segmentacao_mesma_rede.md"
    espec.parent.mkdir(parents=True, exist_ok=True)
    espec.write_text("# Especificação fabricada do X02 (teste)\n", encoding="utf-8")
    p["especificacao_sha256"] = base.sha256_arquivo(espec)
    (raiz / base.PLANO).write_text(
        "# Plano fabricado\n\n## 7. Especificações fixadas\n\n| Bloco | Arquivo | SHA-256 |\n|---|---|---|\n"
        f"| X02 e X03 | `X02_X03_segmentacao_mesma_rede.md` | `{p['especificacao_sha256']}` |\n\n## 8. Adendos\n",
        encoding="utf-8")
    (raiz / "configs" / "extensao_a1.yaml").write_text(yaml.safe_dump({"x02_geometria": p}, allow_unicode=True),
                                                       encoding="utf-8")
    return {"raiz": raiz, "cfg": raiz / "configs" / "a1.yaml", "dados": dados, "geo": geo, "linha": linha_de,
            "p": p, "modelo": modelo, "tmp": tmp_path, "linhas_piloto": linhas_piloto, "adulterar": {},
            "chamadas": [], "extraidas": []}


def gravar_parametros(mundo: dict, p: dict) -> None:
    (mundo["raiz"] / "configs" / "extensao_a1.yaml").write_text(yaml.safe_dump({"x02_geometria": p},
                                                                               allow_unicode=True), encoding="utf-8")


class ExecutorFabricado:
    """Troca o ``ProcessPoolExecutor`` do trabalhador: roda o inicializador e cada tarefa na hora, no mesmo processo."""

    def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
        self.max_workers = max_workers
        self._processes = {}
        if initializer is not None:
            initializer(*initargs)

    def submit(self, fn, *args):
        futuro = cf.Future()
        try:
            futuro.set_result(fn(*args))
        except BaseException as exc:  # noqa: BLE001 - repassa como faria o executor de verdade
            futuro.set_exception(exc)
        return futuro

    def shutdown(self, wait=True, cancel_futures=False):
        return None


def extrator_fabricado(mundo: dict):
    """Troca ``openiris_extract.extract_template``: devolve o registro de ``codes.npz`` e preenche o rastro."""

    def extrair(pipeline, imagem, image_id, olho):
        nome = image_id.split("/")[0]
        d, r = mundo["dados"][nome], mundo["linha"][nome][image_id]
        mundo["extraidas"].append(image_id)
        adulterar = set(mundo["adulterar"].get(image_id, ()))
        reg = trab.OE.empty_record(image_id)
        reg.update(ok=bool(d["ok"][r]), error=str(d["error"][r]), error_type=str(d["error_type"][r]),
                   error_stage=str(d["error_stage"][r]), error_kind=str(d["error_kind"][r]),
                   extract_ms=float(d["extract_ms"][r]), **{c: float(d[c][r]) for c in CAMPOS_Q})
        if reg["ok"]:
            reg.update(iris=d["iris_codes"][r].copy(), mask=d["mask_codes"][r].copy(), shape=FORMA, version="v0.1")
        if "bit_iris" in adulterar:
            reg["iris"][7] ^= 4
        if "bit_mask" in adulterar:
            reg["mask"][100] ^= 1
        if "qualidade" in adulterar:
            reg["sharpness"] = reg["sharpness"] + 0.25
        if "no_do_erro" in adulterar:
            reg["error_stage"] = "outro_no"
        nos = nos_com_resultado(bool(d["ok"][r]), str(d["error_stage"][r]), str(d["error_kind"][r]))
        preencher_rastro(pipeline.call_trace, mundo["geo"][nome][r], nos, adulterar)
        return reg, None

    return extrair


def filho_fabricado(mundo: dict):
    """Troca ``rodar_filho``: confere o comando e o ambiente do filho e chama ``trabalhador.main`` no mesmo processo."""

    def rodar(comando, env=None, cwd=None, graca_s=60.0):
        args = [str(c) for c in comando]
        assert Path(args[1]) == m.caminho_trabalhador()
        assert env is not None and not ({"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"} & set(env))
        assert env["HF_HUB_OFFLINE"] == "1" and all(env[v] == "1" for v in trab.VARIAVEIS_DE_THREADS)
        mundo["chamadas"].append(args[2:])
        return trab.main(args[2:])

    return rodar


def preparar(tmp_path, monkeypatch, perfil: str = "teste") -> dict:
    mundo = construir_projeto(tmp_path, perfil)
    amb = mundo["p"]["ambiente_openiris"]
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    monkeypatch.setenv("IRISAUTH_OPENIRIS_PYTHON", str(Path(os.sys.executable)))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for v in trab.VARIAVEIS_DE_THREADS:
        monkeypatch.setenv(v, "1")
    monkeypatch.setattr(trab, "_ESTADO", {"pipeline": None, "funcoes": None})
    monkeypatch.setattr(trab.OE, "openiris_info", lambda: info_fabricada(amb))
    monkeypatch.setattr(trab, "modelo_do_cache_local", lambda: mundo["modelo"])
    monkeypatch.setattr(trab, "construir_pipeline", pipeline_fabricado)
    monkeypatch.setattr(trab, "funcoes_do_openiris", lambda: FUNCOES)
    monkeypatch.setattr(trab, "ProcessPoolExecutor", ExecutorFabricado)
    monkeypatch.setattr(trab.OE, "extract_template", extrator_fabricado(mundo))
    monkeypatch.setattr(m, "rodar_filho", filho_fabricado(mundo))
    monkeypatch.setattr(m, "condicoes_da_maquina", lambda: {"carga_1min": 0.5, "troca_usada_mb": 10.0, "na_tomada": True})
    return mundo


def rodar(mundo: dict, etapa: str, *extra: str, rasc: str | None = "rascunho") -> Path:
    args = ["--config", str(mundo["cfg"]), "--etapa", etapa, *extra]
    if rasc is not None:
        args += ["--rascunho", str(mundo["tmp"] / rasc)]
    assert m.main(args) == 0
    return (mundo["tmp"] / rasc / m.BLOCO) if rasc is not None else (mundo["raiz"] / "results" / "a1" / m.BLOCO)


@pytest.fixture(scope="module")
def execucao_fabricada(tmp_path_factory):
    """``piloto``, ``extrair`` e ``conferir`` em rascunho, com o projeto fabricado (resultado compartilhado)."""
    tmp = tmp_path_factory.mktemp("x02")
    mp = pytest.MonkeyPatch()
    try:
        mundo = preparar(tmp, mp)
        antes = _arquivos(mundo["raiz"])
        pasta = rodar(mundo, "piloto")
        mundo["piloto"] = json.loads((pasta / "piloto.json").read_text(encoding="utf-8"))
        mundo["extraidas_no_piloto"] = list(mundo["extraidas"])
        rodar(mundo, "extrair")
        mundo["apos_extrair"] = json.loads((pasta / "etapas" / "extrair" / "PROCEDENCIA.json").read_text("utf-8"))
        rodar(mundo, "conferir")
        mundo.update(pasta=pasta, antes=antes, depois=_arquivos(mundo["raiz"]))
    finally:
        mp.undo()
    return mundo


# =============================================================================
# Trabalhador: leitura do rastro e definição de "tem geometria" (4.2.2 e 4.2.3)
# =============================================================================

def _rastro_de(ok, etapa="", tipo="", adulterar=(), g=None):
    rng = np.random.default_rng(1)
    g = g or geometria_fabricada(120, 160, 3, rng)
    r = Rastro()
    preencher_rastro(r, g, nos_com_resultado(ok, etapa, tipo), set(adulterar))
    return r, g


def test_rastro_de_imagem_que_chega_ao_fim():
    r, g = _rastro_de(True)
    geo = trab.ler_rastro(r, 120, 160, *FUNCOES)
    assert geo["tem_geometria"] is True and geo["motivo"] == "" and geo["tem_normalizada"] is True
    assert all(geo["nos"].values())
    np.testing.assert_array_equal(geo["pol_pupila"], g["pupila"])
    np.testing.assert_array_equal(geo["pol_iris"], g["iris"])
    np.testing.assert_array_equal(geo["pol_globo"], g["globo"])
    assert geo["pol_pupila"].dtype == np.float32 and geo["pol_globo"].shape == (200, 2) and geo["n_pontos"] == (512, 512, 200)
    np.testing.assert_array_equal(geo["centro"], np.asarray(g["centros"], dtype=np.float64))
    assert geo["orientacao"] == g["angulo"]
    np.testing.assert_array_equal(geo["caixa_iris"], [g["iris"][:, 0].min(), g["iris"][:, 1].min(),
                                                      g["iris"][:, 0].max(), g["iris"][:, 1].max()])
    np.testing.assert_array_equal(geo["iris_normalizada"], g["norm"])
    np.testing.assert_array_equal(trab.desempacotar_mascara(geo["masc_normalizada"], 128, 512), g["norm_mask"])
    # máscaras: as do rastro e as calculadas com as funções do open-iris (íris ∩ globo − ruído; polígono da pupila)
    np.testing.assert_array_equal(trab.desempacotar_mascara(geo["masc_cilios"], 120, 160), g["cilios"])
    np.testing.assert_array_equal(trab.desempacotar_mascara(geo["masc_reflexo"], 120, 160), g["reflexo"])
    iris = contorno_para_mascara(g["iris"], (160, 120)) & contorno_para_mascara(g["globo"], (160, 120))
    iris &= ~(g["cilios"] | g["reflexo"])
    np.testing.assert_array_equal(trab.desempacotar_mascara(geo["masc_iris"], 120, 160), iris)
    np.testing.assert_array_equal(trab.desempacotar_mascara(geo["masc_pupila"], 120, 160),
                                  contorno_para_mascara(g["pupila"], (160, 120)))
    agregado = trab.empacotar_mascara(g["cilios"] | g["reflexo"]).tobytes()
    assert geo["ruido_agregado_sha256"] == hashlib.sha256(agregado).hexdigest()


def test_rastro_de_imagem_que_para_depois_da_geometria_e_antes_dela():
    depois, _ = _rastro_de(False, "occlusion30_calculator", "validador")
    geo = trab.ler_rastro(depois, 120, 160, *FUNCOES)
    assert geo["tem_geometria"] is True and geo["tem_normalizada"] is False
    assert geo["nos"]["geometry_estimation"] and not geo["nos"]["normalization"] and not geo["nos"]["bounding_box_estimation"]
    assert geo["caixa_iris"] is None and geo["iris_normalizada"] is None and geo["ruido_agregado_sha256"] == ""
    assert geo["masc_iris"] is not None and geo["masc_pupila"] is not None
    # erro de algoritmo no nó da razão pupila/íris: a geometria existe (é a marca geometria_recusada no lançador)
    recusada, _ = _rastro_de(False, "pupil_to_iris_property_estimation", "algoritmo")
    assert trab.ler_rastro(recusada, 120, 160, *FUNCOES)["tem_geometria"] is True
    antes, _ = _rastro_de(False, "vectorization", "algoritmo")
    geo = trab.ler_rastro(antes, 120, 160, *FUNCOES)
    assert geo["tem_geometria"] is False and geo["motivo"] == trab.MOTIVO_SEM_NO and geo["n_pontos"] == (-1, -1, -1)
    assert geo["pol_iris"] is None and geo["masc_iris"] is None and geo["centro"] is None
    assert geo["masc_cilios"] is not None and geo["masc_reflexo"] is None    # o reflexo vem depois da vetorização
    orientacao, _ = _rastro_de(False, "eye_orientation", "algoritmo")
    geo = trab.ler_rastro(orientacao, 120, 160, *FUNCOES)
    assert geo["tem_geometria"] is False and not geo["nos"]["eye_orientation"] and math.isnan(geo["orientacao"])


def test_definicao_4_2_3_motivo_invalida():
    ok = {nome: True for nome in trab.NOS_EXIGIDOS}
    g = geometria_fabricada(120, 160, 0, np.random.default_rng(0))
    assert trab.tem_geometria_pelas_condicoes(True, g["pupila"], g["iris"], g["globo"], ok) == (True, "")
    assert trab.tem_geometria_pelas_condicoes(False, None, None, None, ok) == (False, "sem_no")
    nan = g["iris"].copy()
    nan[10, 0] = np.nan
    globo2 = np.asarray([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0], [np.inf, 1.0]], dtype=np.float32)
    linha = np.stack([np.linspace(10, 50, 512), np.full(512, 30.0)], axis=1).astype(np.float32)   # altura zero
    for args in ((g["pupila"][:511], g["iris"], g["globo"], ok), (g["pupila"], nan, g["globo"], ok),
                 (g["pupila"], g["iris"], globo2, ok), (g["pupila"], g["iris"], None, ok),
                 (g["pupila"], g["iris"], g["globo"], {**ok, "eye_orientation": False}),
                 (g["pupila"], linha, g["globo"], ok)):
        assert trab.tem_geometria_pelas_condicoes(True, *args) == (False, "invalida")
    # pelo rastro: polígono da pupila com 511 pontos fica "invalida", sem máscaras calculadas
    r, _ = _rastro_de(True, adulterar={"pupila_511"})
    geo = trab.ler_rastro(r, 120, 160, *FUNCOES)
    assert geo["tem_geometria"] is False and geo["motivo"] == "invalida" and geo["n_pontos"][0] == 511
    assert geo["pol_pupila"] is None and geo["masc_iris"] is None


def test_empacotamento_das_mascaras_e_vetores_de_tamanho_variavel():
    rng = np.random.default_rng(3)
    for forma in ((7, 13), (120, 160), (128, 512), (1, 1)):
        a = rng.random(forma) < 0.4
        dados = trab.empacotar_mascara(a)
        assert dados.dtype == np.uint8 and dados.size == (a.size + 7) // 8
        np.testing.assert_array_equal(trab.desempacotar_mascara(dados, *forma), a)
    with pytest.raises(ValueError):
        trab.desempacotar_mascara(np.zeros(3, np.uint8), 7, 13)
    with pytest.raises(ValueError):
        trab.empacotar_mascara(np.zeros((2, 2, 2), bool))
    partes = [np.ones((3, 2)), None, np.zeros((0, 2)), np.full((1, 2), 7.0)]
    dados, inicio = trab.concatenar(partes, np.float32, (2,))
    assert inicio.tolist() == [0, 3, 3, 3, 4] and dados.shape == (4, 2)
    assert trab.trecho(dados, inicio, 1).shape == (0, 2) and trab.trecho(dados, inicio, 3).tolist() == [[7.0, 7.0]]
    with pytest.raises(ValueError):
        trab.concatenar([np.ones((2, 3))], np.float32, (2,))


# =============================================================================
# Trabalhador: ambiente, modelo, controle bit a bit, imagem, processos e blocos
# =============================================================================

def test_modelo_so_do_cache_local_e_recusa_sem_tentar_baixar():
    pedidos = []

    def baixar(**kwargs):
        pedidos.append(kwargs)
        raise FileNotFoundError("não está no cache")

    with pytest.raises(trab.AmbienteRecusado, match="não está no cache local"):
        trab.modelo_do_cache_local(baixar, "Worldcoin/repo", "/cache", "modelo.onnx")
    assert pedidos == [{"local_files_only": True, "repo_id": "Worldcoin/repo", "cache_dir": "/cache",
                        "filename": "modelo.onnx"}]                    # uma só chamada, e só ao cache local
    assert trab.modelo_do_cache_local(lambda **k: "/x/modelo.onnx", "r", "/c", "modelo.onnx") == Path("/x/modelo.onnx")
    # nenhum dos dois arquivos chama a função de openiris_extract.py que baixa o modelo nem importa irisauth no trabalhador
    for arquivo in (m.caminho_trabalhador(), Path(m.__file__)):
        codigo = arquivo.read_text(encoding="utf-8")
        assert "ensure_segmentation_model" not in codigo
        assert all("local_files_only=True" in l for l in codigo.splitlines() if re.search(r"\bbaixar\(", l))
    trabalhador = m.caminho_trabalhador().read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+irisauth", trabalhador, flags=re.MULTILINE)


def test_ambiente_recusado_antes_da_primeira_imagem(tmp_path, monkeypatch):
    amb = PARAMS_REAIS["ambiente_openiris"]
    modelo = tmp_path / "modelo.onnx"
    modelo.write_bytes(b"abc")
    monkeypatch.setattr(trab.OE, "openiris_info", lambda: info_fabricada(amb))
    monkeypatch.setattr(trab, "modelo_do_cache_local", lambda: modelo)
    for v in trab.VARIAVEIS_DE_THREADS:
        monkeypatch.setenv(v, "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    esperado = {"open_iris": "1.11.2", "onnxruntime": "1.16.3", "pipeline_config_sha256": amb["pipeline_config_sha256"],
                "segmentation_model": "modelo.onnx", "segmentation_model_sha256": base.sha256_arquivo(modelo)}
    info = trab.conferir_ambiente(esperado)
    assert info["segmentation_model_bytes"] == 3 and info["segmentation_model_sha256"] == esperado["segmentation_model_sha256"]
    for mudanca in ({"open_iris": "1.11.3"}, {"onnxruntime": "1.17.0"}, {"pipeline_config_sha256": "0" * 64},
                    {"segmentation_model_sha256": "1" * 64}, {"segmentation_model": "outro.onnx"}):
        with pytest.raises(trab.AmbienteRecusado):
            trab.conferir_ambiente({**esperado, **mudanca})
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    with pytest.raises(trab.AmbienteRecusado, match="OMP_NUM_THREADS"):
        trab.conferir_ambiente(esperado)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("HF_HUB_OFFLINE")
    with pytest.raises(trab.AmbienteRecusado, match="HF_HUB_OFFLINE"):
        trab.conferir_ambiente(esperado)
    with pytest.raises(trab.AmbienteRecusado, match="openiris_extract"):
        trab.conferir_codigo(trab.hashes_do_codigo(), {"sha256_openiris_extract": "0" * 64})
    # pela linha de comando: ambiente recusado sai com o código 3 e não grava nada
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(trab, "construir_pipeline", pipeline_fabricado)
    saida = tmp_path / "info.json"
    assert trab.main(["info", "--saida", str(saida), "--esperado", json.dumps({**esperado, "open_iris": "9"})]) == 3
    assert not saida.exists()
    assert trab.main(["info", "--saida", str(saida), "--esperado", json.dumps(esperado)]) == 0
    carga = json.loads(saida.read_text(encoding="utf-8"))
    assert carga["pipeline"]["nos"][0]["retornos"] == ["NodeResultsWriter"] and carga["pipeline"]["disabled_qa"] == []
    assert [n["nome"] for n in carga["pipeline"]["nos"]] == ORDEM and carga["pipeline"]["intra_op_num_threads"] == 1


def test_impressao_digital_dos_blocos():
    info = {"open_iris": "1.11.2", "onnxruntime": "1.16.3", "pipeline_config_sha256": "c" * 64,
            "segmentation_model_sha256": "d" * 64}
    fp = trab.impressao_digital(info, "a" * 64, "b" * 64, formato=1)
    carga = {"format": 1, "formato_x02": trab.FORMATO_X02, "open_iris": "1.11.2", "onnxruntime": "1.16.3",
             "pipeline_config_sha256": "c" * 64, "segmentation_model_sha256": "d" * 64, "quality_gates": True,
             "sha256_trabalhador": "a" * 64, "sha256_openiris_extract": "b" * 64}
    assert fp == hashlib.sha256(json.dumps(carga, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    outras = {trab.impressao_digital({**info, k: "x"}, "a" * 64, "b" * 64, formato=1)
              for k in ("open_iris", "onnxruntime", "pipeline_config_sha256", "segmentation_model_sha256")}
    outras |= {trab.impressao_digital(info, "e" * 64, "b" * 64, formato=1),
               trab.impressao_digital(info, "a" * 64, "f" * 64, formato=1)}
    assert len(outras) == 6 and fp not in outras


def _conjunto(n=4, ok=(True, False, True, True)):
    rng = np.random.default_rng(5)
    ok = np.asarray(ok, dtype=bool)
    iris = np.zeros((n, N_BYTES), np.uint8)
    mask = np.zeros((n, N_BYTES), np.uint8)
    iris[ok] = rng.integers(0, 256, (int(ok.sum()), N_BYTES), dtype=np.uint8)
    mask[ok] = rng.integers(0, 256, (int(ok.sum()), N_BYTES), dtype=np.uint8)
    d = {"ok": ok, "iris_codes": iris, "mask_codes": mask, "code_shape": np.asarray(FORMA, np.int32),
         "error_type": np.asarray(["", "VectorizationError", "", ""]), "error_stage": np.asarray(["", "vectorization", "", ""]),
         **{c: rng.random(n).astype(np.float32) for c in CAMPOS_Q}}
    d["pupil_iris_ratio"][1] = np.nan
    return d


def _copia(d):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def test_controle_cg1_e_cg2_imagem_a_imagem():
    ref = _conjunto()
    c = trab.comparar_com_referencia(_copia(ref), ref, FORMA)
    assert all(bool(c[k].all()) for k in trab.COLUNAS_DA_COMPARACAO)          # tudo igual, NaN igual a NaN
    casos = {
        "bit_iris": (lambda d: d["iris_codes"][0].__setitem__(5, d["iris_codes"][0][5] ^ 1), 0, "iris_codes_iguais"),
        "bit_mask": (lambda d: d["mask_codes"][2].__setitem__(9, d["mask_codes"][2][9] ^ 128), 2, "mask_codes_iguais"),
        "ok": (lambda d: d["ok"].__setitem__(3, False), 3, "ok_igual"),
    }
    for nome, (mudar, i, coluna) in casos.items():
        novo = _copia(ref)
        mudar(novo)
        c = trab.comparar_com_referencia(novo, ref, FORMA)
        assert not c[coluna][i] and not c["identica"][i], nome
        assert c["identica"].sum() == 3, nome
    # forma do código diferente: nenhuma imagem com template conta como idêntica
    novo = _copia(ref)
    novo["code_shape"] = np.asarray((16, 256, 2, 1), np.int32)
    c = trab.comparar_com_referencia(novo, ref, FORMA)
    assert c["identica"].tolist() == [False, True, False, False]
    # CG2: campo de qualidade, tipo do erro e nó diferentes não tiram a igualdade do template
    novo = _copia(ref)
    novo["sharpness"][2] += np.float32(1e-3)
    novo["error_stage"] = np.asarray(["", "segmentation", "", ""])
    novo["error_type"] = np.asarray(["", "VectorizationError", "", "X"])
    c = trab.comparar_com_referencia(novo, ref, FORMA)
    assert c["identica"].all() and c["qualidade_igual"].tolist() == [True, True, False, True]
    assert c["erro_no_igual"].tolist() == [True, False, True, True] and c["erro_tipo_igual"].tolist() == [True, True, True, False]
    novo = _copia(ref)
    novo["pupil_iris_ratio"][1] = 0.3                                          # NaN contra número
    assert not trab.comparar_com_referencia(novo, ref, FORMA)["qualidade_igual"][1]
    # conjunto sem nenhum template tem zero colunas (como em concatenate_shards) e vale como zeros
    vazio = _conjunto(ok=(False, False, False, False))
    vazio_novo = {**_copia(vazio), "iris_codes": np.zeros((4, 0), np.uint8), "mask_codes": np.zeros((4, 0), np.uint8),
                  "code_shape": np.zeros(4, np.int32)}
    assert trab.comparar_com_referencia(vazio_novo, vazio, FORMA)["identica"].all()


def test_imagem_bytes_forma_e_rastro_limpo_antes_de_cada_imagem(tmp_path, monkeypatch):
    pipe = pipeline_fabricado()
    ok, buf = cv2.imencode(".png", np.full((12, 16), 9, np.uint8))
    arquivo = tmp_path / "a.png"
    arquivo.write_bytes(buf.tobytes())
    certo = hashlib.sha256(buf.tobytes()).hexdigest()
    lidas = []
    monkeypatch.setattr(trab.OE, "read_image", lambda c: lidas.append(c) or cv2.imdecode(
        np.fromfile(str(c), np.uint8), cv2.IMREAD_GRAYSCALE))
    errado = trab.processar_imagem(pipe, ("x/1", str(arquivo), "L", "0" * 64, 16, 12), FUNCOES)
    assert "diferente do manifesto" in errado["parada"] and errado["geo"] is None and lidas == []
    sumido = trab.processar_imagem(pipe, ("x/2", str(tmp_path / "nao.png"), "L", certo, 16, 12), FUNCOES)
    assert "ilegível" in sumido["parada"] and lidas == []
    forma = trab.processar_imagem(pipe, ("x/3", str(arquivo), "L", certo, 16, 13), FUNCOES)
    assert "forma (12, 16)" in forma["parada"]
    lixo = tmp_path / "lixo.png"
    lixo.write_bytes(b"isto nao e imagem")
    ilegivel = trab.processar_imagem(pipe, ("x/4", str(lixo), "L", hashlib.sha256(b"isto nao e imagem").hexdigest(),
                                            16, 12), FUNCOES)
    assert "a decodificação não devolveu imagem" in ilegivel["parada"]
    assert pipe.call_trace.limpezas == 4                                    # o rastro é limpo antes de cada imagem
    for res in (errado, sumido, forma, ilegivel):
        with pytest.raises(trab.ExecucaoParada):
            trab.conferir_resultado(res)
    # imagem boa: o registro vem de extract_template e o rastro é lido logo depois
    rastro_g = geometria_fabricada(12, 16, 0, np.random.default_rng(0), raio=4)

    def extrair(pipeline, imagem, image_id, olho):
        preencher_rastro(pipeline.call_trace, rastro_g, nos_com_resultado(False, "vectorization", "algoritmo"), set())
        reg = trab.OE.empty_record(image_id)
        reg.update(error_type="VectorizationError", error_stage="vectorization", error_kind="algoritmo")
        return reg, None

    monkeypatch.setattr(trab.OE, "extract_template", extrair)
    bom = trab.processar_imagem(pipe, ("x/5", str(arquivo), "L", certo, 16, 12), FUNCOES)
    assert bom["parada"] is None and bom["geo"]["tem_geometria"] is False and bom["geo"]["altura"] == 12
    decod = cv2.imdecode(np.frombuffer(buf.tobytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert bom["geo"]["decod_sha256"] == hashlib.sha256(np.ascontiguousarray(decod).tobytes()).hexdigest()
    trab.conferir_resultado(bom)
    # erro dentro da leitura do rastro vira registro de infraestrutura, que para a execução
    monkeypatch.setattr(trab, "ler_rastro", lambda *a, **k: (_ for _ in ()).throw(ValueError("forma errada")))
    infra = trab.processar_imagem(pipe, ("x/6", str(arquivo), "L", certo, 16, 12), FUNCOES)
    assert infra["registro"]["error_kind"] == "infra"
    with pytest.raises(trab.ExecucaoParada, match="infra"):
        trab.conferir_resultado(infra)


class ExecutorRoteirizado:
    """Executor falso: cada tarefa tem um destino (resultado, queda do processo ou nunca termina)."""

    def __init__(self, destinos):
        self.destinos, self.enviadas, self._processes = destinos, [], {}

    def submit(self, fn, tarefa):
        self.enviadas.append(tarefa[0])
        futuro = cf.Future()
        destino = self.destinos.get(tarefa[0], "ok")
        if destino == "queda":
            futuro.set_exception(BrokenProcessPool("caiu"))
        elif destino == "ok":
            futuro.set_result({"registro": {"image_id": tarefa[0], "error_kind": "", "ok": True, "error": ""},
                               "geo": {}, "parada": None})
        return futuro                                                       # "trava": nunca termina

    def shutdown(self, wait=True, cancel_futures=False):
        return None


def _processos(destinos, tempo_limite=300.0, n=2):
    p = trab.Processos.__new__(trab.Processos)
    p.n_processos, p.tempo_limite, p.executor = n, tempo_limite, ExecutorRoteirizado(destinos)
    return p


def test_processos_sem_isolamento_queda_e_tempo_param_a_execucao():
    tarefas = [(f"img{i}", "", "", "", 0, 0) for i in range(5)]
    p = _processos({})
    concluidas = []
    res = p.mapear(tarefas, concluidas.append)
    assert [r["registro"]["image_id"] for r in res] == [t[0] for t in tarefas] and len(concluidas) == 5
    with pytest.raises(trab.ExecucaoParada, match="caiu"):
        _processos({"img2": "queda"}).mapear(tarefas)
    lento = _processos({"img1": "trava"}, tempo_limite=0.05)
    with pytest.raises(trab.ExecucaoParada, match="img1: mais de 0 s"):
        lento.mapear(tarefas)
    # no máximo 2 imagens em andamento: com as duas primeiras travadas, nenhuma outra é enviada
    duas = _processos({"img0": "trava", "img1": "trava"}, tempo_limite=0.05)
    with pytest.raises(trab.ExecucaoParada, match="mais de 0 s"):
        duas.mapear(tarefas)
    assert duas.executor.enviadas == ["img0", "img1"]
    p.fechar(matar=True)
    assert p.executor is None


def test_blocos_retomada_e_impressao_digital(tmp_path):
    assert trab.limites_dos_blocos(25, 10) == [(0, 10), (10, 20), (20, 25)]
    caminho = trab.caminho_do_bloco(tmp_path, 0, 10)
    assert caminho.name == "bloco_000000_000010.npz"
    np.savez(caminho, image_ids=np.asarray(["a", "b"]), fingerprint=np.asarray("fp"),
             formato_x02=np.asarray(trab.FORMATO_X02))
    assert trab.bloco_reaproveitavel(caminho, ["a", "b"], "fp")
    assert not trab.bloco_reaproveitavel(caminho, ["a", "c"], "fp")
    assert not trab.bloco_reaproveitavel(caminho, ["a", "b"], "outra")
    assert not trab.bloco_reaproveitavel(tmp_path / "nao.npz", ["a"], "fp")
    np.savez(caminho, image_ids=np.asarray(["a", "b"]), fingerprint=np.asarray("fp"), formato_x02=np.asarray(99))
    assert not trab.bloco_reaproveitavel(caminho, ["a", "b"], "fp")
    linhas = tmp_path / "linhas.json"
    linhas.write_text("[3, 1, 2]", encoding="utf-8")
    assert trab.ler_linhas_pedidas(linhas, 5) == [3, 1, 2] and trab.ler_linhas_pedidas(None, 5) is None
    for ruim in ("[]", "[1, 1]", "[5]", "[-1]", "[true]", '{"a": 1}'):
        linhas.write_text(ruim, encoding="utf-8")
        with pytest.raises(ValueError):
            trab.ler_linhas_pedidas(linhas, 5)


# =============================================================================
# Lançador: travas, máquina, piloto, plausibilidade e frases
# =============================================================================

def test_travas_da_secao_1(tmp_path):
    raiz = tmp_path
    espec = raiz / "espec.md"
    espec.write_text("especificação\n", encoding="utf-8")
    sha = base.sha256_arquivo(espec)
    cfg = SimpleNamespace(project_root=str(raiz))
    plano = raiz / base.PLANO
    plano.parent.mkdir(parents=True)
    plano.write_text(f"# P\n\n## 7. Especificações fixadas\n\n| X02 | `{sha}` |\n\n## 8. Adendos\n", encoding="utf-8")
    assert m.conferir_travas(cfg, {"especificacao": "espec.md", "especificacao_sha256": sha}) == sha
    with pytest.raises(base.EspecificacaoDivergente, match="ainda não foi fixada"):
        m.conferir_travas(cfg, {"especificacao": "espec.md", "especificacao_sha256": ""})
    with pytest.raises(base.EspecificacaoDivergente, match="não o fixado"):
        m.conferir_travas(cfg, {"especificacao": "espec.md", "especificacao_sha256": "0" * 64})
    plano.write_text(f"# P\n\n## 7. Especificações\n\nnada\n\n## 8. Adendos\n\n`{sha}`\n", encoding="utf-8")
    with pytest.raises(base.EspecificacaoDivergente, match="seção 7"):          # o hash só fora da seção 7 não vale
        m.conferir_travas(cfg, {"especificacao": "espec.md", "especificacao_sha256": sha})


@pytest.mark.skipif(not (RAIZ_REAL / m.ESPECIFICACAO).is_file(), reason="plano de análise fora da versão pública (docs/analises_post_hoc.md)")
def test_travas_com_os_arquivos_reais_do_repositorio():
    """O campo especificacao_sha256 da seção x02_geometria é o SHA-256 da especificação e está na seção 7 do plano."""
    cfg = load_config(RAIZ_REAL / "configs" / "a1.yaml")
    p = base.carregar_parametros(cfg, m.BLOCO)
    assert m.conferir_travas(cfg, p) == "65d5627683a0f4903073ae6ced9c876c2184f775fbeee024128058027f08a5ae"
    assert p["especificacao"] == m.ESPECIFICACAO and p["extracao"]["workers"] == 2 and p["extracao"]["ort_threads"] == 1
    assert p["extracao"]["tamanho_do_bloco"] == 200 and p["extracao"]["timeout_s"] == 300
    assert p["bases"] == ["thousand", "interval", "lamp"] and p["bloco_do_piloto"]["linhas"] == [0, 200]
    assert p["piloto"]["n_imagens"] == 50 and p["piloto"]["falhas_de_vetorizacao"]["linhas_esperadas"] is None
    assert p["esperado"]["com_geometria"] == {"thousand": 18461, "interval": 2617, "lamp": 16203}
    assert p["esperado"]["com_normalizada"] == {"thousand": 18458, "interval": 2617, "lamp": 15918}
    assert p["esperado"]["geometria_recusada"] == {"thousand": 0, "interval": 0, "lamp": 19}
    pl = p["plausibilidade"]
    assert (pl["raio_minimo_px"], pl["razao_faixa"], pl["fracao_visivel_minima"], pl["lp1_maximo"], pl["lp3_maximo"]) == \
        (25, [0.1, 0.7], 0.25, 0.01, 0.05)
    assert pl["lp2_mediana_de_r"] == {"thousand": [70, 140], "interval": [70, 140], "lamp": [50, 200]}
    assert p["ambiente_openiris"]["openiris_extract_sha256"] == base.sha256_arquivo(Path(trab.OE.__file__))
    amb = p["ambiente_openiris"]                                         # tabela da seção 4.1 (controle CG0)
    assert (amb["versao_open_iris"], amb["versao_onnxruntime"], amb["versao_opencv"], amb["versao_numpy"],
            amb["versao_python"]) == ("1.11.2", "1.16.3", "4.7.0", "1.24.4", "3.10.0")
    assert amb["modelo_segmentacao_bytes"] == 56105729


def test_trava_do_treino_e_condicoes_da_maquina(tmp_path, monkeypatch):
    cfg = SimpleNamespace(paths=SimpleNamespace(artifacts=str(tmp_path)))
    par = {"extracao": {"carga_maxima_1min": 3.0, "troca_maxima_mb": 1024, "exige_tomada": True}}
    boa = {"carga_1min": 1.0, "troca_usada_mb": 100.0, "na_tomada": True}
    assert m.problemas_da_maquina(boa, par["extracao"]) == []
    assert len(m.problemas_da_maquina({"carga_1min": 3.0, "troca_usada_mb": 1024.0, "na_tomada": False},
                                      par["extracao"])) == 3
    assert len(m.problemas_da_maquina({"carga_1min": None, "troca_usada_mb": None, "na_tomada": None},
                                      par["extracao"])) == 3
    monkeypatch.setattr(m, "condicoes_da_maquina", lambda: boa)
    assert m.trava_do_treino(cfg)["tomada"] is False                     # sem arquivo de trava
    assert m.conferir_lancamento(cfg, par)["problemas"] == []
    trava = tmp_path / "train.lock"
    trava.write_text("pid 1 fold 0", encoding="utf-8")
    fd = os.open(str(trava), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert m.trava_do_treino(cfg)["tomada"] is True
        for sem in (False, True):                                       # a trava tomada recusa sempre
            with pytest.raises(base.ErroExtensao, match="trava do treino"):
                m.conferir_lancamento(cfg, par, sem_recusa=sem)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert m.trava_do_treino(cfg)["tomada"] is False and trava.read_text(encoding="utf-8") == "pid 1 fold 0"
    monkeypatch.setattr(m, "condicoes_da_maquina", lambda: {"carga_1min": 5.0, "troca_usada_mb": 2048.0, "na_tomada": True})
    with pytest.raises(base.ErroExtensao, match="Nada foi lançado"):
        m.conferir_lancamento(cfg, par)
    dispensada = m.conferir_lancamento(cfg, par, sem_recusa=True)
    assert dispensada["recusa_dispensada"] is True and len(dispensada["problemas"]) == 2
    monkeypatch.setenv("PYTHONPATH", "/x")
    monkeypatch.setenv("VIRTUAL_ENV", "/y")
    env = m.ambiente_do_filho()
    assert "PYTHONPATH" not in env and "VIRTUAL_ENV" not in env and env["HF_HUB_OFFLINE"] == "1"


def _base_fabricada(nome, ok, etapa, tipo=None):
    ok = np.asarray(ok, dtype=bool)
    n = ok.size
    tipo = np.asarray(tipo if tipo is not None else [""] * n).astype(str)
    ref = {"ok": ok, "error_stage": np.asarray(etapa).astype(str), "error_type": tipo,
           "pupil_iris_ratio": np.full(n, 0.37)}
    ids = np.asarray([f"{nome}/{i}" for i in range(n)])
    return m.Base(nome=nome, caminho_manifesto=Path("m"), caminho_codes=Path("c"), linhas=[], ids=ids, ref=ref)


def test_piloto_regra_das_linhas_e_os_tres_criterios():
    p = json.loads(json.dumps(PARAMS_REAIS))
    p["piloto"]["linhas_canario_por_base"] = 4
    p["piloto"]["falhas_de_vetorizacao"]["n"] = 2
    etapa_t = [""] * 40
    for r in (3, 7, 9):
        etapa_t[r] = "vectorization"
    etapa_t[1] = "encoder"                                              # falha, mas não de vetorização
    bases = {"thousand": _base_fabricada("thousand", [e == "" for e in etapa_t], etapa_t),
             "interval": _base_fabricada("interval", [True] * 12, [""] * 12),
             "lamp": _base_fabricada("lamp", [True] * 16, [""] * 16)}
    linhas, falhas = m.linhas_do_piloto(p, bases)
    assert falhas == [3, 7]                                             # as duas primeiras, na ordem do manifesto
    assert linhas["thousand"] == sorted(set(canary_rows(40, 4)) | {3, 7})
    assert linhas["interval"] == canary_rows(12, 4) and linhas["lamp"] == canary_rows(16, 4)
    p["piloto"]["falhas_de_vetorizacao"]["n"] = 5
    with pytest.raises(base.ErroExtensao, match="pede 5 falhas"):
        m.linhas_do_piloto(p, bases)
    # nos tamanhos reais, com os parâmetros reais: 16 linhas de canário por base (48) e as 2 falhas de vetorização
    reais = json.loads(json.dumps(PARAMS_REAIS))
    etapa_t = np.asarray([""] * 20000, dtype=object)
    etapa_t[[2, 35, 40, 19999]] = "vectorization"
    etapa_t[[1, 3]] = "encoder"
    grandes = {"thousand": _base_fabricada("thousand", etapa_t == "", etapa_t),
               "interval": _base_fabricada("interval", [True] * 2639, [""] * 2639),
               "lamp": _base_fabricada("lamp", [True] * 16212, [""] * 16212)}
    linhas, falhas = m.linhas_do_piloto(reais, grandes)
    assert falhas == [2, 35] and sum(len(v) for v in linhas.values()) == 50
    for nome, n in (("thousand", 20000), ("interval", 2639), ("lamp", 16212)):
        assert set(canary_rows(n, 16)) <= set(linhas[nome]) and len(canary_rows(n, 16)) == 16
    por_base = {"thousand": 20000, "interval": 2639, "lamp": 16212}
    s = {"thousand": 3.6, "interval": 2.8, "lamp": 2.7}
    aprovado = m.criterios_do_piloto(50, 50, 45, 0, s, por_base, 2, 24.0)
    assert aprovado["aprovado"] and aprovado["duracao_projetada_h"] == pytest.approx(
        (20000 * 3.6 + 2639 * 2.8 + 16212 * 2.7) / 2 / 3600)
    assert not m.criterios_do_piloto(50, 49, 45, 0, s, por_base, 2, 24.0)["a_controle_bit_a_bit"]
    assert not m.criterios_do_piloto(50, 50, 0, 0, s, por_base, 2, 24.0)["b_geometria_gravada"]
    assert not m.criterios_do_piloto(50, 50, 45, 1, s, por_base, 2, 24.0)["b_geometria_gravada"]
    lento = {k: v * 2 for k, v in s.items()}                             # cerca de 30 h projetadas
    c = m.criterios_do_piloto(50, 50, 45, 0, lento, por_base, 2, 24.0)
    assert not c["c_duracao_projetada"] and not c["aprovado"]
    # duração igual ao limite passa; um pouco acima, não
    duracao = aprovado["duracao_projetada_h"]
    assert m.criterios_do_piloto(50, 50, 45, 0, s, por_base, 2, duracao)["c_duracao_projetada"]
    assert not m.criterios_do_piloto(50, 50, 45, 0, s, por_base, 2, duracao - 1e-9)["c_duracao_projetada"]
    assert not m.criterios_do_piloto(50, 50, 45, 0, {**s, "lamp": math.nan}, por_base, 2, 24.0)["aprovado"]


def _linha_geo(pol_iris, pol_pupila, masc_iris, masc_pupila, iris_xy, largura=640, altura=480, par=None):
    par = par or PARAMS_REAIS["plausibilidade"]
    return m.grandezas_da_imagem(pol_iris, pol_pupila, masc_iris, masc_pupila, iris_xy[0], iris_xy[1], largura,
                                 altura, par)


def test_grandezas_e_marcas_da_secao_4_3_em_geometrias_de_valor_conhecido():
    quadrado = np.asarray([[0, 0], [4, 0], [4, 3], [0, 3]], dtype=np.float32)
    assert m.area_do_laco(quadrado) == 12.0 and m.diametro(quadrado) == 5.0
    assert m.caixa_do_poligono(quadrado) == (0.0, 0.0, 4.0, 3.0) and m.recorte_da_caixa((0, 0, 4, 3)) == (2.0, 1.5, 2.0)
    iris = contorno(320, 240, 100)
    pupila = contorno(320, 240, 37)
    mi, mp = contorno_para_mascara(iris, (640, 480)), contorno_para_mascara(pupila, (640, 480))
    g = _linha_geo(iris, pupila, mi, mp, (320, 240))
    assert g["cx"] == pytest.approx(320, abs=1e-3) and g["cy"] == pytest.approx(240, abs=1e-3)
    assert g["raio"] == pytest.approx(100, abs=1e-3) and g["razao_pupila_iris"] == pytest.approx(0.37, abs=1e-4)
    assert g["fracao_visivel"] == pytest.approx(1.0, abs=0.02)
    assert g["razao_pupila_iris"] == diametro_f32(pupila) / diametro_f32(iris) or \
        abs(g["razao_pupila_iris"] - diametro_f32(pupila) / diametro_f32(iris)) < 1e-6
    assert not any(g[k] for k in m.MARCAS[:6])
    # cada marca no seu caso
    assert _linha_geo(contorno(320, 240, 24), contorno(320, 240, 9), mi, mp, (320, 240))["raio_fora"]
    assert not _linha_geo(contorno(320, 240, 25.5), contorno(320, 240, 9), mi, mp, (320, 240))["raio_fora"]
    assert _linha_geo(contorno(320, 240, 321), contorno(320, 240, 100), mi, mp, (320, 240))["raio_fora"]  # 2R > 640
    assert _linha_geo(contorno(-1, 240, 100), contorno(-1, 240, 37), mi, mp, (-1, 240))["centro_fora"]
    assert _linha_geo(contorno(320, 480, 100), contorno(320, 480, 37), mi, mp, (320, 480))["centro_fora"]  # y = altura
    assert not _linha_geo(contorno(320, 479, 100), contorno(320, 479, 37), mi, mp, (320, 479))["centro_fora"]
    assert _linha_geo(iris, contorno(320, 240, 5), mi, mp, (320, 240))["razao_fora"]             # 0,05
    assert _linha_geo(iris, contorno(320, 240, 75), mi, mp, (320, 240))["razao_fora"]            # 0,75
    assert not _linha_geo(iris, contorno(320, 240, 69), mi, mp, (320, 240))["razao_fora"]        # 0,69 está dentro
    assert _linha_geo(iris, contorno(420.5, 240, 37), mi, mp, (320, 240))["pupila_fora"]          # 37,5 px para fora
    assert not _linha_geo(iris, contorno(383.5, 240, 37), mi, mp, (320, 240))["pupila_fora"]      # 0,5 px: dentro da folga
    assert _linha_geo(iris, pupila, mi, mp, (346, 240))["centros_distantes"]                      # 26 > 0,25 × 100
    assert not _linha_geo(iris, pupila, mi, mp, (344, 240))["centros_distantes"]
    meia = mi.copy()
    meia[:, :] = False
    meia[200:205, :] = mi[200:205, :]
    assert _linha_geo(iris, pupila, meia, mp, (320, 240))["iris_pouco_visivel"]


def _linhas_lp(nome, n, marcas_por_linha, raio=100.0):
    linhas = []
    for i in range(n):
        linha = {"base": nome, "linha": i, "image_id": f"{nome}/{i}", "tem_geometria": True, "raio": raio,
                 **{mm: False for mm in m.MARCAS}}
        linha.update({mm: True for mm in marcas_por_linha.get(i, ())})
        linhas.append(linha)
    linhas.append({**linhas[0], "linha": n, "image_id": f"{nome}/sem", "tem_geometria": False, "raio": 999.0})
    return linhas


def test_limites_lp1_lp2_lp3_nas_bordas_e_frases_da_plausibilidade():
    par = PARAMS_REAIS["plausibilidade"]
    # LP1: 1 em 100 (1,0%) atende; 2 em 100, não. centros_distantes e geometria_recusada não entram no LP1
    lim = m.limites_de_plausibilidade("thousand", _linhas_lp("thousand", 100, {0: ("raio_fora", "pupila_fora"),
                                                                               5: ("centros_distantes",),
                                                                               6: ("geometria_recusada",)}), par)
    assert [l["atendido"] for l in lim] == [True, True, True] and lim[0]["valor"] == 0.01
    assert lim[0]["n_com_geometria"] == 100 and lim[0]["n_raio_fora"] == 1 and lim[0]["n_geometria_recusada"] == 1
    lim = m.limites_de_plausibilidade("thousand", _linhas_lp("thousand", 100, {0: ("razao_fora",), 1: ("centro_fora",)}), par)
    assert not lim[0]["atendido"] and lim[0]["valor"] == 0.02
    # LP2: a mediana nas bordas da faixa de cada base
    for nome, r, ok in (("thousand", 70.0, True), ("thousand", 140.0, True), ("thousand", 69.9, False),
                        ("interval", 140.1, False), ("lamp", 50.0, True), ("lamp", 200.0, True), ("lamp", 49.0, False)):
        assert m.limites_de_plausibilidade(nome, _linhas_lp(nome, 10, {}, raio=r), par)[1]["atendido"] is ok
    # LP3: 5 em 100 atende, 6 não
    cinco = {i: ("iris_pouco_visivel",) for i in range(5)}
    assert m.limites_de_plausibilidade("lamp", _linhas_lp("lamp", 100, cinco), par)[2]["atendido"]
    seis = {i: ("iris_pouco_visivel",) for i in range(6)}
    lim_lamp = m.limites_de_plausibilidade("lamp", _linhas_lp("lamp", 100, seis), par)
    assert not lim_lamp[2]["atendido"]
    vazia = m.limites_de_plausibilidade("lamp", [], par)
    assert all(not l["atendido"] for l in vazia)
    # frases (7.2, item 3)
    ok = m.limites_de_plausibilidade("thousand", _linhas_lp("thousand", 10, {}), par)
    frase = m.frases_plausibilidade(ok)
    assert len(frase) == 1 and frase[0].startswith("As conferências numéricas ficaram dentro dos limites escritos antes: ")
    assert frase[0].endswith("Nenhuma imagem foi aberta, e uma geometria errada que seja numericamente plausível não é "
                             "detectada por essas conferências.")
    assert "LP2 no Thousand: 100,0 px (de 70 a 140 px)" in frase[0]
    fora = m.frases_plausibilidade(lim_lamp + m.limites_de_plausibilidade("thousand", _linhas_lp("thousand", 10, {}, 69.0), par))
    assert fora == ["O limite LP3 não foi atendido no Lamp (6,00% contra no máximo 5,0%). A base ficou fora da avaliação "
                    "do X03. Os limites não foram ajustados.",
                    "O limite LP2 não foi atendido no Thousand (69,0 px contra de 70 a 140 px). O X03 não rodou. Os "
                    "limites não foram ajustados."]


def test_distribuicoes_e_auditoria_sugerida():
    linhas = _linhas_lp("lamp", 50, {3: ("razao_fora",)})
    for i, l in enumerate(linhas):
        l.update(raio=float(i), cx=10.0, cy=5.0, largura=20, altura=10, razao_pupila_iris=0.4, fracao_visivel=0.9)
    dist = m.distribuicoes("lamp", linhas, PARAMS_REAIS["percentis"])
    raio = next(d for d in dist if d["grandeza"] == "raio")
    assert raio["n"] == 50 and raio["minimo"] == 0.0 and raio["maximo"] == 49.0 and raio["mediana"] == 24.5
    assert set(raio) >= set(m.COLUNAS["geometria_distribuicao.csv"])
    assert next(d for d in dist if d["grandeza"] == "cx_sobre_largura")["mediana"] == 0.5
    aud = m.auditoria_sugerida("lamp", linhas, {"n_maiores": 2, "n_menores": 3})
    motivos = {a["linha"]: a["motivo"] for a in aud}
    assert motivos == {0: "menor_raio", 1: "menor_raio", 2: "menor_raio", 3: "marca:razao_fora", 48: "maior_raio",
                       49: "maior_raio"}
    assert set(aud[0]) == {"base", "linha", "image_id", "motivo"}


def test_frases_do_controle_bit_a_bit_nos_quatro_desfechos():
    comum = {"n_imagens": 38851, "n_previstas": 38851, "n_bases": 3, "processos": 2, "n_piloto": 200, "n_cg2": 0}
    d, f = m.frase_controle({**comum, "divergencia": None})
    assert d == "tudo_identico" and f == (
        "A reextração em processo novo, com 2 processos, reproduziu bit a bit o template ou a falha das 38.851 imagens "
        "das três bases, inclusive as 200 do bloco extraído no piloto de 11/11/2026. Vale para esta máquina, estas "
        "versões e uma thread ONNX por processo.")
    div = {"base": "thousand", "bloco": "bloco_000000_000200", "k": 3, "n_bloco": 200, "no_piloto": True,
           "blocos_anteriores": 0, "imagens_anteriores": 0}
    d, f = m.frase_controle({**comum, "n_imagens": 200, "divergencia": div})
    assert d == "diverge_no_piloto" and f == (
        "3 das 200 imagens do bloco do piloto diferem do que o código de hoje produz (lista em `controle_bit_a_bit.csv`)."
        " Os templates registrados dessas imagens não são os que a extração repetida produz, ao contrário do que a "
        "seção 13 do protocolo declara. A extração parou nesse bloco, que é o primeiro, e por isso não se sabe se os "
        "outros 38.651 templates se reproduzem. `codes.npz` não foi alterado, nenhuma geometria foi usada e o X03 não "
        "rodou. O fato vai ao autor.")
    div = {"base": "interval", "bloco": "bloco_000400_000600", "k": 2, "n_bloco": 200, "no_piloto": False,
           "blocos_anteriores": 102, "imagens_anteriores": 20400}
    d, f = m.frase_controle({**comum, "n_imagens": 20600, "divergencia": div})
    assert d == "diverge_depois_do_piloto" and f == (
        "2 imagens do bloco bloco_000400_000600 do Interval diferem (lista em `controle_bit_a_bit.csv`); os 102 blocos "
        "anteriores, com 20.400 imagens, reproduziram bit a bit. A extração do sistema B não se reproduz bit a bit "
        "nesta máquina, e a declaração de determinismo da seção 13 do protocolo fica contrariada. A extração parou "
        "nesse bloco e os blocos seguintes não foram conferidos. Nenhuma geometria foi usada e o X03 não rodou. O "
        "efeito sobre os escores registrados de B não foi medido.")
    d, f = m.frase_controle({**comum, "divergencia": None, "n_cg2": 4})
    assert d == "motivo_ou_qualidade_diverge" and f == (
        "Os templates se reproduziram nas 38.851 imagens, mas em 4 imagens o nó em que o pipeline parou, o tipo do erro "
        "ou um campo de qualidade difere do registro (lista em `controle_bit_a_bit.csv`). Nessas imagens a definição de "
        "'tem geometria' depende de uma etapa que não se reproduziu. O X03 não começou e o caso foi ao autor.")


def test_frases_de_contagem_outro_controle_e_geometria_recusada():
    assert m.frase_contagem("thousand", 18461, 20000, 18461) == (
        "O pipeline chegou à geometria em 18.461 das 20.000 imagens do Thousand (92,31%); o esperado pelas falhas "
        "registradas era 18.461.")
    assert m.frase_contagem("lamp", 16201, 16212, 16203) == (
        "O pipeline chegou à geometria em 16.201 das 16.212 imagens do Lamp (99,93%); o esperado pelas falhas "
        "registradas era 16.203. A diferença de 2 imagens está listada, e os braços usam a contagem obtida.")
    assert m.frase_contagem("lamp", 3, 4, None) == "O pipeline chegou à geometria em 3 das 4 imagens do Lamp (75,00%)."
    assert m.frase_outro_controle("CG4", "lamp", 2) == (
        "O controle CG4 falhou em 2 imagens do Lamp (a caixa calculada pelo open-iris é igual ao mínimo e ao máximo do "
        "polígono da íris; lista em `resumo.json`). A leitura do rastro do pipeline feita por este bloco não confere com "
        "o que o próprio open-iris calcula. A geometria gravada não foi usada e o X03 não rodou.")
    fixa = ("Em 19 imagens (0 do Thousand, 0 do Interval e 19 do Lamp) o pipeline calculou a geometria e em seguida a "
            "acusou de inconsistente (pupila com menos de 1 px ou íris com menos de 50 px de diâmetro, pupila maior ou "
            "igual à íris ou centro da pupila fora da íris). Pela definição fixada antes, elas têm geometria e entram nos "
            "braços S.")
    assert m.frase_geometria_recusada({"thousand": 0, "interval": 0, "lamp": 19}) == \
        fixa + " Nenhuma é do Thousand; elas só entram na avaliação."
    assert m.frase_geometria_recusada({"thousand": 1, "lamp": 19}).endswith(
        "As do Thousand entram também no treino ou na validação dos folds em que caem; o relatório do X03 diz em quais.")
    for proibida in ("é não inferior", "a hipótese rejeitada", "isso confirma", "resultado robusto", "como esperado",
                     "a segmentação melhora", "pré-registrado", "H0"):
        with pytest.raises(base.ErroExtensao, match="7.1"):
            m.conferir_palavras(f"Texto com {proibida}.")
    m.conferir_palavras("Um plano de análise fixado em cópia local com hash, sem registro externo.")


def test_opcoes_de_rascunho_e_de_etapa_recusadas(tmp_path, monkeypatch):
    mundo = preparar(tmp_path, monkeypatch)
    cfg = str(mundo["cfg"])
    for extra in (["--workers", "1"], ["--rascunho-por-base", "2"], ["--rascunho-sem-recusa-de-maquina"]):
        with pytest.raises(base.ErroExtensao, match="só valem com"):
            m.main(["--config", cfg, "--etapa", "extrair", *extra])
    r = str(tmp_path / "r")
    with pytest.raises(base.ErroExtensao, match="são da etapa extrair"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "conferir", "--workers", "1"])
    with pytest.raises(base.ErroExtensao, match="sempre as três bases"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "piloto", "--bases", "thousand"])
    with pytest.raises(base.ErroExtensao, match="bases desconhecidas"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "extrair", "--bases", "casia"])
    # sem piloto aprovado, extrair recusa e não lança o trabalhador de extração
    with pytest.raises(base.ErroExtensao, match="só parte depois do piloto"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "extrair"])
    assert not [c for c in mundo["chamadas"] if c[0] == "extrair"] and mundo["extraidas"] == []
    # sem a nota de liberação do autor, piloto e extrair recusam antes de lançar qualquer coisa
    n_chamadas = len(mundo["chamadas"])
    p = json.loads(json.dumps(mundo["p"]))
    p["liberacao_do_autor_data_raw"] = "docs/nao_existe.md"
    gravar_parametros(mundo, p)
    with pytest.raises(base.ErroExtensao, match="liberação do autor"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "piloto"])
    assert len(mundo["chamadas"]) == n_chamadas
    # um hash de entrada diferente do fixado para a execução antes de qualquer lançamento (CG0)
    p = json.loads(json.dumps(mundo["p"]))
    p["entradas"]["interval"]["codes_sha256"] = "0" * 64
    gravar_parametros(mundo, p)
    with pytest.raises(base.ControleDeRegressaoFalhou, match="CG0: SHA-256 de codes.npz, interval"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "piloto"])
    assert len(mundo["chamadas"]) == n_chamadas
    # a extração fora da ordem da seção 4.2.1 é recusada (Interval sem o Thousand concluído)
    gravar_parametros(mundo, mundo["p"])
    rodar(mundo, "piloto", rasc="r")
    with pytest.raises(base.ErroExtensao, match="só é extraída depois de thousand"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "extrair", "--bases", "interval"])
    assert not [c for c in mundo["chamadas"] if c[0] == "extrair" and "interval" in c and "--linhas" not in c]


# =============================================================================
# Ponta a ponta, em rascunho
# =============================================================================

def test_ponta_a_ponta_piloto(execucao_fabricada):
    mundo = execucao_fabricada
    pil = mundo["piloto"]
    assert pil["criterios"] == {**pil["criterios"], "a_controle_bit_a_bit": True, "b_geometria_gravada": True,
                                "c_duracao_projetada": True, "aprovado": True}
    assert pil["n_imagens"] == mundo["p"]["piloto"]["n_imagens"] == 14 and pil["n_identicas"] == 14
    assert pil["n_com_geometria"] == mundo["p"]["piloto"]["n_com_geometria_esperado"]
    assert pil["linhas_das_falhas_de_vetorizacao"] == [2, 5] and pil["n_geometria_nas_falhas_de_vetorizacao"] == 0
    assert set(pil["segundos_por_imagem"]) == set(BASES) and set(pil["segundos_por_imagem_pipeline"]) == set(BASES)
    assert pil["bytes_gravados_por_imagem"]["thousand"] > 0 and pil["memoria_de_pico_mb_por_processo"] > 0
    assert pil["rotulo"].startswith("EXTENSÃO, post hoc") and pil["oficial"] is False
    # só as 14 linhas do piloto foram extraídas, com 1 processo, numa subpasta própria
    esperadas = [str(mundo["dados"][n]["image_ids"][r]) for n in BASES for r in mundo["linhas_piloto"][n]]
    assert sorted(mundo["extraidas_no_piloto"]) == sorted(esperadas)
    extrair = [c for c in mundo["chamadas"] if c[0] == "extrair"]
    assert all(c[c.index("--workers") + 1] == "1" for c in extrair[:3])
    assert all("/piloto/" in c[c.index("--saida") + 1] for c in extrair[:3])
    proc = json.loads((mundo["pasta"] / "etapas" / "piloto" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is True and all(c["ok"] for c in proc["controles"])
    nomes = {c["nome"] for c in proc["controles"]}
    assert {"piloto: número de imagens", "piloto: linhas das falhas de vetorização",
            "piloto: linhas de canário iguais às do cache, lamp", "CG0: SHA-256 de codes.npz, thousand",
            "CG0: ordem dos nós do pipeline (piloto)", "CG0: o gravador do rastro é o primeiro retorno de chamada de cada "
            "nó (piloto)", "CG0: tamanho do modelo de segmentação em bytes (piloto)"} <= nomes


def test_ponta_a_ponta_extrair_ordem_processos_blocos_e_segmentos(execucao_fabricada):
    mundo = execucao_fabricada
    extrair = [c for c in mundo["chamadas"] if c[0] == "extrair"][3:]
    assert [c[c.index("--base") + 1] for c in extrair] == ["thousand", "interval", "lamp"]   # uma invocação por base
    assert all(c[c.index("--workers") + 1] == "2" and c[c.index("--tamanho-do-bloco") + 1] == str(TAMANHO_DO_BLOCO)
               and c[c.index("--timeout") + 1] == "300.0" and "--linhas" not in c for c in extrair)
    esperado = json.loads(extrair[0][extrair[0].index("--esperado") + 1])
    assert esperado["manifest_sha256"] == mundo["p"]["entradas"]["thousand"]["manifest_sha256"]
    assert esperado["code_shape"] == [16, 256, 2, 2] and esperado["sha256_openiris_extract"] == \
        mundo["p"]["ambiente_openiris"]["openiris_extract_sha256"]
    proc = mundo["apos_extrair"]
    assert proc["concluida"] is True and proc["resumo"]["processos"] == 2 and proc["resumo"]["rascunho_por_base"] is None
    art = mundo["pasta"] / "artefatos"
    for nome, (n, *_r) in BASES.items():
        blocos = sorted((art / nome / "blocos").glob("bloco_*.npz"))
        assert [b.name for b in blocos] == [trab.caminho_do_bloco(Path("."), i, f).name
                                            for i, f in trab.limites_dos_blocos(n, TAMANHO_DO_BLOCO)]
        conclusao = json.loads((art / nome / "CONCLUIDA.json").read_text(encoding="utf-8"))
        assert conclusao["n_imagens"] == n and conclusao["lista_de_linhas"] is False and conclusao["processos"] == 2
        seg = [json.loads(l) for l in (art / nome / "segmentos.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [s["evento"] for s in seg] == ["inicio", "fim"] and seg[0]["pid"] == os.getpid()
        assert seg[1]["codigo_de_saida"] == 0 and seg[1]["imagens_processadas"] == n
        assert (art / nome / "extract.log").is_file()
    # campos gravados de um bloco (seção 4.2.2)
    with np.load(art / "lamp" / "blocos" / "bloco_000000_000010.npz", allow_pickle=False) as b:
        bloco = {k: b[k] for k in b.files}
    assert bloco["pol_iris"].shape == (10, 512, 2) and bloco["pol_iris"].dtype == np.float32
    assert bloco["iris_normalizada"].shape == (10, 128, 512) and bloco["iris_normalizada"].dtype == np.uint8
    assert bloco["centro"].dtype == np.float64 and bloco["caixa_iris"].shape == (10, 4)
    assert bloco["tem_geometria"].tolist() == [r != 1 for r in range(10)]
    assert bloco["tem_normalizada"].tolist() == [r not in (1, 4, 9) for r in range(10)]
    assert np.isnan(bloco["caixa_iris"][9]).all() and np.isnan(bloco["pol_iris"][1]).all()
    g = mundo["geo"]["lamp"][4]
    np.testing.assert_array_equal(bloco["pol_iris"][4], g["iris"])
    np.testing.assert_array_equal(trab.trecho(bloco["pol_globo"], bloco["pol_globo_inicio"], 4), g["globo"])
    assert trab.trecho(bloco["masc_iris"], bloco["masc_iris_inicio"], 1).size == 0
    assert bloco["cg_identica"].all() and set(bloco["altura"].tolist()) == {120}


def test_ponta_a_ponta_conferir_controles_contagens_e_frases(execucao_fabricada):
    mundo = execucao_fabricada
    pasta = mundo["pasta"]
    proc = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is True and proc["oficial"] is False and proc["resumo"]["etapa"] == "conferir"
    assert all(c["ok"] for c in proc["controles"])
    nomes = {c["nome"].split(":")[0] for c in proc["controles"]}
    assert {"CG0", "CG1", "CG2", "CG3", "CG4", "CG5", "CG6", "CG7", "LP1", "LP2", "LP3"} <= nomes
    controle = _ler(pasta / "controle_bit_a_bit.csv")
    assert len(controle) == sum(n for n, *_ in BASES.values()) == 58
    assert all(l["identica"] == "1" and l["qualidade_igual"] == "1" for l in controle)
    assert sum(l["no_bloco_do_piloto"] == "1" for l in controle) == TAMANHO_DO_BLOCO
    assert list(controle[0]) == [*m.COLUNAS["controle_bit_a_bit.csv"], "rotulo"]
    assert controle[0]["rotulo"].startswith("EXTENSÃO, post hoc")
    contagens = {l["base"]: l for l in _ler(pasta / "contagens.csv")}
    for nome in BASES:
        for chave in ("com_template", "com_geometria", "com_normalizada"):
            assert int(contagens[nome][chave]) == mundo["p"]["esperado"][chave][nome], (nome, chave)
        for chave in ("com_geometria", "com_normalizada"):
            assert contagens[nome][f"{chave}_esperado"] == str(mundo["p"]["esperado"][chave][nome])
    assert contagens["lamp"]["das_quais_geometria_recusada"] == "1" and contagens["thousand"]["das_quais_geometria_recusada"] == "0"
    assert contagens["lamp"]["com_geometria_sem_template"] == "4" and contagens["lamp"]["das_quais_recusa_de_validador"] == "3"
    assert contagens["thousand"]["parou_em_vectorization"] == "2" and contagens["lamp"]["com_geometria_parou_em_sharpness_estimation"] == "1"
    geo = {l["image_id"]: l for l in _ler(pasta / "geometria_por_imagem.csv")}
    recusada = str(mundo["dados"]["lamp"]["image_ids"][4])
    assert geo[recusada]["geometria_recusada"] == "true" and geo[recusada]["tem_geometria"] == "true"
    validador = geo[str(mundo["dados"]["lamp"]["image_ids"][14])]          # mesmo nó, outro tipo de erro
    assert validador["geometria_recusada"] == "false" and validador["tem_geometria"] == "true"
    assert validador["tipo_de_parada"] == "validador" and validador["no_de_parada"] == "pupil_to_iris_property_estimation"
    assert sum(l["geometria_recusada"] == "true" for l in geo.values()) == 1
    assert geo[str(mundo["dados"]["thousand"]["image_ids"][2])]["tem_geometria"] == "false"
    # grandezas por imagem contra a conta direta sobre os polígonos fabricados
    for nome, r in (("thousand", 0), ("interval", 7), ("lamp", 12)):
        g, l = mundo["geo"][nome][r], geo[str(mundo["dados"][nome]["image_ids"][r])]
        x0, y0 = float(g["iris"][:, 0].min()), float(g["iris"][:, 1].min())
        x1, y1 = float(g["iris"][:, 0].max()), float(g["iris"][:, 1].max())
        assert float(l["cx"]) == (x0 + x1) / 2 and float(l["raio"]) == max(x1 - x0, y1 - y0) / 2
        assert abs(float(l["razao_pupila_iris"]) - float(mundo["dados"][nome]["pupil_iris_ratio"][r])) <= 1e-5
    resumo = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["desfecho_do_controle"] == "tudo_identico" and resumo["x03"]["pode_comecar"] is True
    assert all(v["falhas"] == {} and v["n_conferidas"] > 0 for v in resumo["controles_cg3_a_cg6"].values())
    assert resumo["cg7"]["lamp"]["imagens_que_diferem_do_inferido"] == {"com_geometria": [], "com_normalizada": [],
                                                                        "geometria_recusada": []}
    rel = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert rel.startswith("# X02: geometria da íris pelo open-iris e controle bit a bit [EXTENSÃO, post hoc; RASCUNHO")
    assert ("A reextração em processo novo, com 2 processos, reproduziu bit a bit o template ou a falha das 58 imagens "
            "das três bases, inclusive as 10 do bloco extraído no piloto de 11/11/2026.") in rel
    assert ("O pipeline chegou à geometria em 28 das 30 imagens do Thousand (93,33%); o esperado pelas falhas "
            "registradas era 28.") in rel
    assert "Em 1 imagem (0 do Thousand, 0 do Interval e 1 do Lamp) o pipeline calculou a geometria" in rel
    assert "As conferências numéricas ficaram dentro dos limites escritos antes:" in rel
    assert "Pelos controles e pelos limites deste bloco, o X03 pode começar." in rel
    assert "sem registro externo" in rel and "Que a geometria está certa." in rel
    for arquivo in ("controle_resumo.csv", "contagens.csv", "geometria_por_imagem.csv", "geometria_distribuicao.csv",
                    "plausibilidade.csv", "tempos.csv", "auditoria_sugerida.csv", "piloto.json", "resumo.json",
                    "relatorio.md", "PROCEDENCIA.json"):
        assert (pasta / arquivo).is_file(), arquivo
    tempos = {l["base"]: l for l in _ler(pasta / "tempos.csv")}
    assert tempos["thousand"]["imagens"] == "30" and tempos["thousand"]["processos"] == "2"
    assert float(tempos["thousand"]["segundos_registrada"]) == 3000.0
    # índice da base: uma linha por imagem, na ordem do manifesto, com o recorte da definição 4.4.1
    with np.load(pasta / "artefatos" / "interval" / "indice.npz", allow_pickle=False) as ind:
        assert ind["image_ids"].tolist() == mundo["dados"]["interval"]["image_ids"].tolist()
        assert ind["tem_geometria"].tolist() == [r != 3 for r in range(12)]
        assert ind["bloco_inicio"].tolist() == [0] * 10 + [10] * 2
        g = mundo["geo"]["interval"][0]
        assert ind["recorte"][0, 2] == max(float(g["iris"][:, 0].max() - g["iris"][:, 0].min()),
                                           float(g["iris"][:, 1].max() - g["iris"][:, 1].min())) / 2
        assert np.isnan(ind["recorte"][3]).all()


def test_ponta_a_ponta_nada_gravado_fora_da_pasta_do_bloco(execucao_fabricada):
    mundo = execucao_fabricada
    assert mundo["depois"] == mundo["antes"]                              # o projeto (entradas registradas) não mudou
    art = mundo["pasta"] / "artefatos"
    for chamada in mundo["chamadas"]:
        destino = Path(chamada[chamada.index("--saida") + 1])
        assert base.dentro(destino, art), destino


def test_conferir_de_novo_com_contagem_esperada_diferente_relata_sem_parar(execucao_fabricada, tmp_path):
    mundo = execucao_fabricada
    copia = tmp_path / "rasc2"
    shutil.copytree(mundo["pasta"], copia / m.BLOCO)
    p = json.loads(json.dumps(mundo["p"]))
    p["esperado"]["com_geometria"]["lamp"] += 2
    try:
        gravar_parametros(mundo, p)
        assert m.main(["--config", str(mundo["cfg"]), "--rascunho", str(copia), "--etapa", "conferir"]) == 0
    finally:
        gravar_parametros(mundo, mundo["p"])
    rel = (copia / m.BLOCO / "relatorio.md").read_text(encoding="utf-8")
    assert ("O pipeline chegou à geometria em 15 das 16 imagens do Lamp (93,75%); o esperado pelas falhas registradas "
            "era 17. A diferença de 2 imagens está listada, e os braços usam a contagem obtida.") in rel
    proc = json.loads((copia / m.BLOCO / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    cg7 = next(c for c in proc["controles"] if c["nome"] == "CG7: com_geometria, lamp")
    assert proc["concluida"] is True and cg7["ok"] is False and cg7["para_a_execucao"] is False


def _sequencia(mundo, rasc="r"):
    rodar(mundo, "piloto", rasc=rasc)
    return mundo["tmp"] / rasc / m.BLOCO


def test_divergencia_no_bloco_do_piloto_para_a_extracao_e_da_a_frase_adversa(tmp_path, monkeypatch):
    mundo = preparar(tmp_path, monkeypatch)
    pasta = _sequencia(mundo)
    alvo = str(mundo["dados"]["thousand"]["image_ids"][3])              # fora das linhas do piloto de 50
    mundo["adulterar"][alvo] = {"bit_iris"}
    cfg, r = str(mundo["cfg"]), str(tmp_path / "r")
    with pytest.raises(base.ErroExtensao, match="código 5"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "extrair"])
    art = pasta / "artefatos" / "thousand"
    assert not list((art / "blocos").glob("*.npz")) and not (art / "CONCLUIDA.json").exists()
    assert (art / "divergencias_bloco_000000_000010.csv").is_file()
    bases_lancadas = [c[c.index("--base") + 1] for c in mundo["chamadas"] if c[0] == "extrair" and "--linhas" not in c]
    assert bases_lancadas == ["thousand"]                               # Interval e Lamp não foram lançados
    proc = json.loads((pasta / "etapas" / "extrair" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is False
    # a extração não é retomada sem decisão do autor: o trabalhador recusa antes de qualquer imagem
    n_antes = len(mundo["extraidas"])
    with pytest.raises(base.ErroExtensao, match="código 5"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "extrair"])
    assert len(mundo["extraidas"]) == n_antes
    with pytest.raises(base.ControleDeRegressaoFalhou, match="CG1"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "conferir"])
    rel = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert ("1 das 10 imagens do bloco do piloto difere do que o código de hoje produz (lista em "
            "`controle_bit_a_bit.csv`).") in rel
    assert "por isso não se sabe se os outros 48 templates se reproduzem" in rel
    assert "Bases não lançadas porque a extração parou na divergência: Interval, Lamp." in rel
    controle = _ler(pasta / "controle_bit_a_bit.csv")
    assert [l["image_id"] for l in controle if l["identica"] == "0"] == [alvo]
    assert {l["iris_codes_iguais"] for l in controle if l["image_id"] == alvo} == {"0"}
    proc = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is False
    assert json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))["desfecho_do_controle"] == "diverge_no_piloto"
    assert not (pasta / "geometria_por_imagem.csv").exists() and not (pasta / "artefatos" / "thousand" / "indice.npz").exists()


def test_divergencia_depois_do_bloco_do_piloto(tmp_path, monkeypatch):
    mundo = preparar(tmp_path, monkeypatch)
    pasta = _sequencia(mundo)
    alvo = str(mundo["dados"]["thousand"]["image_ids"][23])
    mundo["adulterar"][alvo] = {"bit_mask"}
    cfg, r = str(mundo["cfg"]), str(tmp_path / "r")
    with pytest.raises(base.ErroExtensao, match="código 5"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "extrair"])
    blocos = sorted(b.name for b in (pasta / "artefatos" / "thousand" / "blocos").glob("*.npz"))
    assert blocos == ["bloco_000000_000010.npz", "bloco_000010_000020.npz"]
    with pytest.raises(base.ControleDeRegressaoFalhou, match="CG1"):
        m.main(["--config", cfg, "--rascunho", r, "--etapa", "conferir"])
    rel = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert ("1 imagem do bloco bloco_000020_000030 do Thousand difere (lista em `controle_bit_a_bit.csv`); os 2 blocos "
            "anteriores, com 20 imagens, reproduziram bit a bit.") in rel
    assert "O efeito sobre os escores registrados de B não foi medido." in rel


def test_divergencia_no_piloto_para_nas_bases_seguintes_e_reprova_o_piloto(tmp_path, monkeypatch):
    # Seções 4.11 e 11 (pontos 10 e 20): uma divergência no piloto do Thousand para o X02; Interval e Lamp não rodam.
    mundo = preparar(tmp_path, monkeypatch)
    alvo = str(mundo["dados"]["thousand"]["image_ids"][mundo["linhas_piloto"]["thousand"][0]])
    mundo["adulterar"][alvo] = {"bit_iris"}
    pasta = rodar(mundo, "piloto", rasc="r")
    lancadas = [c[c.index("--base") + 1] for c in mundo["chamadas"] if c[0] == "extrair"]
    assert lancadas == ["thousand"]
    assert not any(i.startswith(("interval/", "lamp/")) for i in mundo["extraidas"])
    pil = json.loads((pasta / "piloto.json").read_text(encoding="utf-8"))
    assert pil["criterios"]["a_controle_bit_a_bit"] is False and pil["criterios"]["aprovado"] is False
    assert pil["n_imagens"] == len(mundo["linhas_piloto"]["thousand"]) and pil["n_identicas"] == pil["n_imagens"] - 1
    with pytest.raises(base.ErroExtensao, match="não atendeu aos três critérios"):
        m.main(["--config", str(mundo["cfg"]), "--rascunho", str(tmp_path / "r"), "--etapa", "extrair"])


def test_cg0_recusa_versao_do_opencv_diferente_da_secao_4_1(tmp_path, monkeypatch):
    mundo = preparar(tmp_path, monkeypatch)
    p = json.loads(json.dumps(mundo["p"]))
    p["ambiente_openiris"]["versao_opencv"] = "4.8.0"
    gravar_parametros(mundo, p)
    with pytest.raises(base.ControleDeRegressaoFalhou, match="CG0: opencv"):
        m.main(["--config", str(mundo["cfg"]), "--rascunho", str(tmp_path / "r"), "--etapa", "piloto"])
    assert not [c for c in mundo["chamadas"] if c[0] == "extrair"] and mundo["extraidas"] == []


def test_cg2_diverge_nao_para_a_extracao_mas_impede_o_x03(tmp_path, monkeypatch):
    mundo = preparar(tmp_path, monkeypatch)
    pasta = _sequencia(mundo)
    mundo["adulterar"][str(mundo["dados"]["interval"]["image_ids"][5])] = {"qualidade"}
    mundo["adulterar"][str(mundo["dados"]["lamp"]["image_ids"][9])] = {"no_do_erro"}
    rodar(mundo, "extrair", rasc="r")
    rodar(mundo, "conferir", rasc="r")
    rel = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert ("Os templates se reproduziram nas 58 imagens, mas em 2 imagens o nó em que o pipeline parou, o tipo do erro "
            "ou um campo de qualidade difere do registro") in rel
    assert "O X03 não pode começar: o motivo da falha ou um campo de qualidade diverge do registro (CG2)" in rel
    proc = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    cg2 = next(c for c in proc["controles"] if c["nome"].startswith("CG2"))
    assert proc["concluida"] is True and cg2["ok"] is False and cg2["obtido"] == 2 and cg2["para_a_execucao"] is False
    resumo = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["x03"]["pode_comecar"] is False and resumo["desfecho_do_controle"] == "motivo_ou_qualidade_diverge"


def test_cg3_a_cg6_que_falham_param_a_conferencia_com_a_frase_de_cada_um(tmp_path, monkeypatch):
    mundo = preparar(tmp_path, monkeypatch)
    pasta = _sequencia(mundo)
    ids = {n: mundo["dados"][n]["image_ids"] for n in BASES}
    mundo["adulterar"].update({str(ids["thousand"][1]): {"sem_normalizacao"}, str(ids["thousand"][4]): {"caixa"},
                               str(ids["interval"][2]): {"pupila_escalada"}, str(ids["lamp"][6]): {"ruido"},
                               str(ids["lamp"][7]): {"ruido"}})
    rodar(mundo, "extrair", rasc="r")
    with pytest.raises(base.ControleDeRegressaoFalhou, match="CG3"):
        m.main(["--config", str(mundo["cfg"]), "--rascunho", str(tmp_path / "r"), "--etapa", "conferir"])
    rel = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert "A conferência parou no controle CG3. Nenhum número de geometria foi gravado." in rel
    for frase in (m.frase_outro_controle("CG3", "thousand", 1), m.frase_outro_controle("CG4", "thousand", 1),
                  m.frase_outro_controle("CG5", "interval", 1), m.frase_outro_controle("CG6", "lamp", 2)):
        assert frase in rel
    falhas = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))["controles_cg3_a_cg6"]
    assert falhas["CG6"]["falhas"] == {"lamp": [str(ids["lamp"][6]), str(ids["lamp"][7])]}
    assert falhas["CG5"]["falhas"] == {"interval": [str(ids["interval"][2])]}
    assert not (pasta / "geometria_por_imagem.csv").exists() and not (pasta / "contagens.csv").exists()


def test_parada_por_hash_retomada_e_bloco_de_outra_impressao_digital(tmp_path, monkeypatch):
    mundo = preparar(tmp_path, monkeypatch)
    pasta = _sequencia(mundo)
    cfg, r = str(mundo["cfg"]), str(tmp_path / "r")
    # hash do arquivo diferente do manifesto: a execução para (código 6), sem isolamento imagem a imagem
    alvo = mundo["raiz"] / "data" / "raw" / _ler(mundo["raiz"] / "data" / "manifests" / "interval.csv")[11]["rel_path"]
    original = alvo.read_bytes()
    alvo.write_bytes(original + b"\x00")
    try:
        with pytest.raises(base.ErroExtensao, match="código 6"):
            m.main(["--config", cfg, "--rascunho", r, "--etapa", "extrair"])
    finally:
        alvo.write_bytes(original)
    art = pasta / "artefatos"
    assert (art / "thousand" / "CONCLUIDA.json").is_file() and not (art / "interval" / "CONCLUIDA.json").exists()
    assert [b.name for b in (art / "interval" / "blocos").glob("*.npz")] == ["bloco_000000_000010.npz"]
    seg = [json.loads(l) for l in (art / "interval" / "segmentos.jsonl").read_text(encoding="utf-8").splitlines()]
    assert seg[-1]["codigo_de_saida"] == 6 and "SHA-256 do arquivo" in seg[-1]["motivo"]
    # retomada: só o bloco que faltava é refeito; os concluídos são reaproveitados
    mundo["extraidas"].clear()
    rodar(mundo, "extrair", rasc="r")
    assert sorted(mundo["extraidas"]) == sorted(str(v) for v in mundo["dados"]["interval"]["image_ids"][10:]) + \
        sorted(str(v) for v in mundo["dados"]["lamp"]["image_ids"])
    # um bloco com outra impressão digital não é reaproveitado: é refeito e anotado no segmento
    bloco = art / "thousand" / "blocos" / "bloco_000010_000020.npz"
    with np.load(bloco, allow_pickle=False) as b:
        dados = {k: b[k] for k in b.files}
    dados["fingerprint"] = np.asarray("outra")
    np.savez_compressed(bloco, **dados)
    mundo["extraidas"].clear()
    rodar(mundo, "extrair", rasc="r")
    assert sorted(mundo["extraidas"]) == sorted(str(v) for v in mundo["dados"]["thousand"]["image_ids"][10:20])
    seg = [json.loads(l) for l in (art / "thousand" / "segmentos.jsonl").read_text(encoding="utf-8").splitlines()]
    inicios = [s for s in seg if s["evento"] == "inicio"]
    assert len(inicios) == 3 and inicios[-1]["blocos_substituidos"] == ["bloco_000010_000020.npz"]
    assert inicios[-1]["n_imagens_reaproveitadas"] == 20 and all(s["pid"] == os.getpid() for s in inicios)
    rodar(mundo, "conferir", rasc="r")
    proc = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is True and len(proc["resumo"]["segmentos"]["thousand"]) == 6


def test_rascunho_reduzido_escolhe_ate_n_linhas_por_base_e_nao_vale_como_conferencia(tmp_path, monkeypatch):
    mundo = preparar(tmp_path, monkeypatch)
    rodar(mundo, "extrair", "--rascunho-por-base", "4", "--workers", "1", rasc="r")   # dispensa o piloto
    escolhidas = m.linhas_do_rascunho(mundo["p"], {n: _base_fabricada(n, d["ok"], d["error_stage"], d["error_type"])
                                                   for n, d in mundo["dados"].items()}, 4)
    assert escolhidas == {"thousand": [0, 2, 8], "interval": [0, 3, 7], "lamp": [0, 1, 4, 9]}
    assert len(mundo["extraidas"]) == 10 and sum(len(v) for v in escolhidas.values()) <= 12
    pasta = rodar(mundo, "conferir", rasc="r")
    rel = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert "**Rascunho reduzido:**" in rel and "rascunho reduzido, que não é a execução do bloco" in rel
    assert "o esperado pelas falhas registradas" not in rel
    proc = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["resumo"]["reduzida"] is True
    assert any(c.get("nao_se_aplica") and c["nome"].startswith("CG7") for c in proc["controles"])


def test_execucao_oficial_exige_copia_congelada_e_grava_so_nas_duas_pastas_do_bloco(tmp_path, monkeypatch):
    mundo = preparar(tmp_path, monkeypatch, perfil="full")
    raiz, cfg = mundo["raiz"], str(mundo["cfg"])
    antes = _arquivos(raiz)
    monkeypatch.delenv("IRISAUTH_CODE_ID", raising=False)
    monkeypatch.delenv("IRISAUTH_CODE_DIR", raising=False)
    with pytest.raises(base.ExecucaoNaoCongelada, match="cópia congelada"):
        m.main(["--config", cfg, "--etapa", "piloto"])
    assert _arquivos(raiz) == antes and mundo["chamadas"] == []
    # no perfil completo, as travas da seção 1 valem também em rascunho
    p = json.loads(json.dumps(mundo["p"]))
    p["especificacao_sha256"] = ""
    gravar_parametros(mundo, p)
    with pytest.raises(base.EspecificacaoDivergente, match="ainda não foi fixada"):
        m.main(["--config", cfg, "--rascunho", str(tmp_path / "r"), "--etapa", "piloto"])
    gravar_parametros(mundo, mundo["p"])
    antes = _arquivos(raiz)
    # com a cópia congelada (simulada), as três etapas gravam a saída oficial
    monkeypatch.setattr(base, "codigo_congelado", lambda: ("TESTE_X02", str(raiz)))
    for etapa in ("piloto", "extrair", "conferir"):
        rodar(mundo, etapa, rasc=None)
    resultados = raiz / "results" / "a1" / m.BLOCO
    proc = json.loads((resultados / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["oficial"] is True and proc["concluida"] is True and proc["codigo_id"] == "TESTE_X02"
    assert proc["resultado_experimental"] is True
    assert any(c["nome"] == "procedência de extrair: execução oficial" and c["ok"] for c in proc["controles"])
    assert {s["codigo_id"] for s in proc["resumo"]["segmentos"]["thousand"] if s["evento"] == "inicio"} == {"TESTE_X02"}
    assert (raiz / "artifacts" / "full" / "a1" / m.BLOCO / "lamp" / "indice.npz").is_file()
    depois = _arquivos(raiz)
    novos = set(depois) - set(antes)
    permitidos = (f"results/a1/{m.BLOCO}/", f"artifacts/full/a1/{m.BLOCO}/")
    assert novos and all(n.startswith(permitidos) for n in novos), sorted(n for n in novos if not n.startswith(permitidos))
    assert all(depois[k] == v for k, v in antes.items())                 # nada do que existia mudou
    # uma nova extração sobre a conferência oficial concluída é recusada
    with pytest.raises(base.ErroExtensao, match="já tem a procedência da etapa conferir concluída"):
        m.main(["--config", cfg, "--etapa", "extrair"])
    with pytest.raises(base.ErroExtensao, match="só valem com"):
        m.main(["--config", cfg, "--etapa", "extrair", "--workers", "1"])


def test_main_recusa_resultados_em_results_full_antes_de_criar_pasta(tmp_path, capsys):
    """X03, AJUSTE de 21/11/2026 (agente de IA): com paths.results em <raiz>/results/full (como em configs/full.yaml),
    o X02 recusa pela base comum (``base.recusar_resultados_registrados``), antes de criar qualquer pasta."""
    raiz = tmp_path / "raiz"
    (raiz / "configs").mkdir(parents=True)
    perfil = raiz / "configs" / "full_falso.yaml"
    perfil.write_text(yaml.safe_dump({"_base_": str(RAIZ_REAL / "configs" / "smoke.yaml"), "project_root": str(raiz),
                                      "paths": {"results": str(raiz / "results" / "full"),
                                                "artifacts": str(raiz / "artifacts" / "full")}}), encoding="utf-8")
    shutil.copy2(RAIZ_REAL / "configs" / "extensao_a1.yaml", raiz / "configs")
    for argv in (["--etapa", "piloto"], ["--etapa", "conferir", "--rascunho", str(tmp_path / "r")]):
        assert m.main(["--config", str(perfil), *argv]) == 1
        assert "results/full" in capsys.readouterr().err
    assert sorted(p.name for p in raiz.iterdir()) == ["configs"] and not (tmp_path / "r").exists()
