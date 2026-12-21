"""Testes do bloco C15 (``irisauth.experiments.complementar.openiris_variantes``), só com dados FABRICADOS.

Os testes de unidade conferem uma definição numerada da especificação
(``docs/registros/plano_analises_complementares_20261119/C15_openiris_variantes.md``) com um caso cujo resultado se
sabe de antemão. Os de ponta a ponta montam, numa pasta temporária, um projeto em miniatura (códigos do open-iris,
manifestos, pares, escores e as tabelas publicadas usadas pelos controles) e trocam o trabalhador de
``.venv-openiris`` por um substituto que grava, no mesmo formato, um resultado fabricado: o open-iris não roda aqui,
nenhuma imagem é lida e nenhum dado real é tocado. O trabalhador de verdade é coberto pelas funções puras dele
(maior polígono, diferença de configuração, impressão digital, diagnóstico de contornos, conferência dos bytes) e
pelo ensaio de rascunho registrado à parte.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.baseline import hamming
from irisauth.baseline import score as baseline_score
from irisauth.baseline.codes import baseline_setting, extract_script, failure_rows, load_codes, matcher_settings
from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.complementar import comum
from irisauth.experiments.complementar import openiris_variantes as m
from irisauth.experiments.complementar import openiris_variantes_trabalhador as trab
from irisauth.experiments.e1_analysis import impossible_comparison_share
from irisauth.metrics import bootstrap

RAIZ_REAL = Path(__file__).resolve().parents[1]
FORMA = (4, 32, 2, 2)
N_BYTES = 64
CAMPOS_Q = ("sharpness", "occlusion90", "occlusion30", "offgaze", "pupil_iris_ratio", "mask_fraction")
MSG_CONTAGEM = "VectorizationError: _find_class_contours: Number of contours must be equal to 1."
MSG_SEM_HIERARQUIA = "VectorizationError: _find_class_contours: No contour hierarchy found at all."
MSG_RASTER = "VectorizationError: Geometry raster verification failed."
N_PILOTO = 20


# =============================================================================
# Substitutos das funções do pacote open-iris (transcritas do contouring.py lido na implementação)
# =============================================================================

def area(poligono: np.ndarray) -> float:
    xs, ys = poligono.T
    return float(abs(0.5 * (np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))))


def filtro_padrao(poligonos, rel_tr=0.03, abs_tr=0.0):
    areas = [area(p) if len(p) > 2 else 1.0 for p in poligonos]
    fatores = np.array(areas) / np.max(areas)
    return [p for a, f, p in zip(areas, fatores, poligonos) if a > abs_tr and f > rel_tr]


def veredito_do_no(arr: np.ndarray):
    import cv2

    contornos, hierarquia = cv2.findContours(arr, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarquia is None:
        raise RuntimeError("_find_class_contours: No contour hierarchy found at all.")
    topo = filtro_padrao([np.squeeze(contornos[i]) for i in np.flatnonzero(hierarquia[..., 3] == -1)])
    if len(topo) != 1:
        raise RuntimeError("_find_class_contours: Number of contours must be equal to 1.")
    return topo[0]


class Geometria:
    """Máscara geométrica fabricada, com as duas máscaras preenchidas de ``GeometryMask``."""

    def __init__(self, pupila, iris, globo):
        self.pupil_mask, self.iris_mask, self.eyeball_mask = pupila, iris, globo

    @property
    def filled_eyeball_mask(self):
        return self.pupil_mask | self.iris_mask | self.eyeball_mask

    @property
    def filled_iris_mask(self):
        return self.pupil_mask | self.iris_mask


def _retangulo(y0, y1, x0, x1, forma=(80, 100)):
    a = np.zeros(forma, dtype=bool)
    a[y0:y1, x0:x1] = True
    return a


def geometria_fabricada(tipo: str) -> Geometria:
    """``normal`` (um polígono por classe) ou uma classe com dois polígonos (``globo``, ``iris`` ou ``pupila``)."""
    pupila, iris, globo = _retangulo(35, 45, 40, 50), _retangulo(25, 55, 30, 60), _retangulo(15, 65, 15, 75)
    if tipo == "pupila":
        pupila = pupila | _retangulo(48, 53, 52, 57)          # segundo polígono dentro da íris
    elif tipo == "iris":
        iris = iris | _retangulo(28, 40, 64, 72)              # segundo polígono dentro do globo
    elif tipo == "globo":
        globo = globo | _retangulo(2, 10, 80, 98)             # segundo polígono fora do primeiro
    elif tipo == "raster":
        iris = np.zeros_like(iris)
    return Geometria(pupila, iris, globo)


# =============================================================================
# Trabalhador: funções puras
# =============================================================================

def test_definicao_3_maior_poligono_empate_e_poligonos_curtos():
    quadrado = np.array([[0, 0], [4, 0], [4, 4], [0, 4]])           # área 16
    retangulo = np.array([[0, 0], [8, 0], [8, 2], [0, 2]])          # área 16 (empate)
    triangulo = np.array([[0, 0], [2, 0], [0, 2]])                  # área 2
    ponto = np.array([3, 3])                                        # contorno de um ponto: área convencionada 1,0
    assert trab.maior_poligono([], area) == []
    assert trab.maior_poligono([triangulo], area)[0] is triangulo
    escolhido = trab.maior_poligono([triangulo, quadrado, retangulo], area)
    assert len(escolhido) == 1 and escolhido[0] is quadrado          # no empate fica o primeiro da lista recebida
    assert trab.maior_poligono([retangulo, quadrado], area)[0] is retangulo
    meio = np.array([[0, 0], [1, 0], [0, 1]])                       # área 0,5 < 1,0 do ponto
    assert trab.maior_poligono([meio, ponto], area)[0] is ponto
    # depois do filtro padrão, a variante devolve a mesma lista quando sobra um só polígono
    filtrados = filtro_padrao([quadrado, np.array([[0, 0], [1, 0], [1, 0.4], [0, 0.4]])])  # 0,4/16 < 3%
    assert len(filtrados) == 1 and trab.maior_poligono(filtrados, area)[0] is quadrado


def test_definicao_3_diferenca_de_configuracao_so_na_chave_dos_filtros():
    padrao = {"metadata": {"v": 1}, "pipeline": [{"name": "segmentation", "algorithm": {"params": {"denoise": True}}},
                                                 {"name": "vectorization", "algorithm": {"params": {}}}]}
    mod = json.loads(json.dumps(padrao))
    assert trab.diferencas_de_config(padrao, mod) == []
    mod["pipeline"][1]["algorithm"]["params"]["contour_filters"] = [area, filtro_padrao]
    assert trab.diferencas_de_config(padrao, mod) == trab.DIFERENCA_ESPERADA_MC
    mod["pipeline"][0]["algorithm"]["params"]["denoise"] = False
    assert trab.diferencas_de_config(padrao, mod) == ["pipeline[segmentation].algorithm.params.denoise",
                                                      "pipeline[vectorization].algorithm.params.contour_filters"]
    assert trab.diferencas_de_config([area, filtro_padrao], [area, filtro_padrao]) == []
    assert trab.diferencas_de_config({"a": [1, 2]}, {"a": [1, 2, 3]}) == ["a"]


def test_definicao_5_impressao_digital_propria():
    info = {"open_iris": "1.11.2", "onnxruntime": "1.16.3", "pipeline_config_sha256": "c" * 64,
            "segmentation_model_sha256": "d" * 64}
    pad = trab.impressao_digital(info, "pad", "a" * 64, "b" * 64, formato=1)
    carga = {"format": 1, "open_iris": "1.11.2", "onnxruntime": "1.16.3", "pipeline_config_sha256": "c" * 64,
             "segmentation_model_sha256": "d" * 64, "quality_gates": True, "variante": "pad",
             "sha256_trabalhador": "a" * 64, "sha256_openiris_extract": "b" * 64}
    assert pad == hashlib.sha256(json.dumps(carga, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    outras = {trab.impressao_digital(info, v, "a" * 64, "b" * 64, formato=1) for v in ("pad", "mc", "noqa")}
    assert len(outras) == 3
    assert trab.impressao_digital(info, "pad", "e" * 64, "b" * 64, formato=1) != pad


def test_definicao_7_diagnostico_das_tres_classes():
    normal = trab.diagnostico_da_mascara("x", geometria_fabricada("normal"), filtro_padrao, veredito_do_no, area)
    assert normal["mascara_disponivel"] == 1 and (normal["mascara_altura"], normal["mascara_largura"]) == (80, 100)
    assert normal["classe_parada"] == "" and normal["r_estrela"] == "" and normal["iris_vazia"] == 0
    for c in ("globo", "iris", "pupila"):
        assert normal[f"n_topo_{c}"] == 1 and normal[f"n_filtrado_{c}"] == 1 and normal[f"veredito_{c}"] == "um"
        assert normal[f"sem_hierarquia_{c}"] == 0 and normal[f"area2_{c}"] == "" and normal[f"razao21_{c}"] == ""
    assert normal["pixels_pupila"] == 100 and normal["pixels_iris"] == 900 and normal["pixels_globo"] == 3000
    assert float(normal["area1_pupila"]) == 81.0                      # contorno de um retângulo 10 × 10: (10 − 1)²

    dupla = trab.diagnostico_da_mascara("x", geometria_fabricada("pupila"), filtro_padrao, veredito_do_no, area)
    assert dupla["n_filtrado_pupila"] == 2 and dupla["veredito_pupila"] == "contagem" and dupla["classe_parada"] == "pupila"
    assert dupla["veredito_globo"] == "um" and dupla["veredito_iris"] == "um"
    assert float(dupla["area1_pupila"]) == 81.0 and float(dupla["area2_pupila"]) == 16.0
    assert float(dupla["razao21_pupila"]) == pytest.approx(16.0 / 81.0) == float(dupla["r_estrela"])

    # a precedência é a ordem do nó: globo antes de íris e de pupila, sem parar na primeira que falha
    g = geometria_fabricada("globo")
    g.pupil_mask = g.pupil_mask | _retangulo(48, 53, 52, 57)
    duas = trab.diagnostico_da_mascara("x", g, filtro_padrao, veredito_do_no, area)
    assert duas["classe_parada"] == "globo" and duas["n_filtrado_globo"] == 2 and duas["n_filtrado_pupila"] == 2
    assert float(duas["r_estrela"]) == max(float(duas["razao21_globo"]), float(duas["razao21_pupila"]))

    # polígono abaixo de 3% do maior é filtrado: a classe continua com um polígono
    g = geometria_fabricada("normal")
    g.eyeball_mask = g.eyeball_mask | _retangulo(2, 5, 90, 94)        # 2 × 3 = 6 contra 49 × 59 = 2891
    pequeno = trab.diagnostico_da_mascara("x", g, filtro_padrao, veredito_do_no, area)
    assert pequeno["n_topo_globo"] == 2 and pequeno["n_filtrado_globo"] == 1 and pequeno["classe_parada"] == ""

    raster = trab.diagnostico_da_mascara("x", geometria_fabricada("raster"), filtro_padrao, veredito_do_no, area)
    assert raster["iris_vazia"] == 1 and raster["classe_parada"] == "raster"

    vazio = Geometria(np.zeros((8, 8), bool), _retangulo(2, 6, 2, 6, (8, 8)), _retangulo(1, 7, 1, 7, (8, 8)))
    sem = trab.diagnostico_da_mascara("x", vazio, filtro_padrao, veredito_do_no, area)
    assert sem["sem_hierarquia_pupila"] == 1 and sem["n_topo_pupila"] == 0 and sem["n_filtrado_pupila"] == ""
    assert sem["veredito_pupila"] == "sem_hierarquia" and sem["classe_parada"] == "pupila" and sem["pixels_pupila"] == 0

    ausente = trab.diagnostico_da_mascara("x", None, filtro_padrao, veredito_do_no, area)
    assert ausente["mascara_disponivel"] == 0 and ausente["classe_parada"] == "" and ausente["n_topo_globo"] == ""
    assert list(ausente) == trab.COLUNAS_DIAGNOSTICO


def test_definicao_5_bytes_conferidos_antes_de_ler_a_imagem(tmp_path):
    class Rastro:
        limpo = 0

        def clean(self):
            Rastro.limpo += 1

    class Pipeline:
        call_trace = Rastro()

    arquivo = tmp_path / "a.bin"
    arquivo.write_bytes(b"conteudo fabricado")
    certo = hashlib.sha256(b"conteudo fabricado").hexdigest()
    errado = trab.processar_imagem(Pipeline(), ("id/1", str(arquivo), "L", "0" * 64), False)
    assert errado["parada"] and "diferente do manifesto" in errado["parada"] and errado["registro"]["ok"] is False
    sumido = trab.processar_imagem(Pipeline(), ("id/2", str(tmp_path / "nao_existe.bin"), "L", certo), False)
    assert sumido["parada"] and "ilegível" in sumido["parada"]
    assert Rastro.limpo == 2                                           # o rastro é limpo antes de cada imagem


def test_definicao_5_blocos_e_retomada(tmp_path):
    assert trab.limites_dos_blocos(5, 2) == [(0, 2), (2, 4), (4, 5)]
    bloco = trab.caminho_do_bloco(tmp_path, 0, 2)
    assert bloco.name == "shard_000000_000002.npz"
    np.savez(bloco, image_ids=np.array(["a", "b"]), fingerprint=np.array("abc"))
    assert trab.bloco_reaproveitavel(bloco, ["a", "b"], "abc", False)
    assert not trab.bloco_reaproveitavel(bloco, ["a", "c"], "abc", False)      # outros image_id
    assert not trab.bloco_reaproveitavel(bloco, ["a", "b"], "abd", False)      # outra impressão digital
    assert not trab.bloco_reaproveitavel(bloco, ["a", "b"], "abc", True)       # pad exige o diagnóstico no bloco
    assert not trab.bloco_reaproveitavel(tmp_path / "ausente.npz", ["a"], "abc", False)
    assert trab.VALIDADORES_LIGADOS == {"pad": True, "mc": True, "noqa": False}


# =============================================================================
# Módulo principal: funções puras
# =============================================================================

def _base_minima(nome="thousand", n=40):
    ids = np.array([f"{nome}/{i // 10:03d}/L/S5{i // 10:03d}L{i % 10:02d}" for i in range(n)])
    ok = np.ones(n, dtype=bool)
    tipo, etapa, origem, erro = (np.full(n, "", dtype=object) for _ in range(4))
    for r, (t, e, o) in {3: ("VectorizationError", "vectorization", "algoritmo"),
                         7: ("MaskTooSmallError", "encoder", "validador"),
                         25: ("VectorizationError", "vectorization", "algoritmo"),
                         31: ("EyeOrientationEstimationError", "eye_orientation", "algoritmo")}.items():
        ok[r], tipo[r], etapa[r], origem[r], erro[r] = False, t, e, o, f"{t}: x"
    rng = np.random.default_rng(1)
    iris = rng.integers(0, 256, (n, 4), dtype=np.uint8)
    iris[~ok] = 0
    extra = {c: np.where(ok, 0.5, np.nan).astype(np.float32) for c in CAMPOS_Q}
    extra["read_ms"] = np.ones(n, np.float32)
    codes = type("Codes", (), {})()
    codes.iris_codes, codes.mask_codes, codes.ok, codes.extra = iris, iris.copy(), ok, extra
    codes.extract_ms, codes.code_shape, codes.image_ids = np.ones(n, np.float32), (1, 2, 1, 2), ids
    return m.Base(nome=nome, caminho=Path("x"), codes=codes, ids=ids, ok=ok, erro=erro.astype(str), tipo=tipo.astype(str),
                  etapa=etapa.astype(str), origem=origem.astype(str), sha256="0", linha={i: k for k, i in enumerate(ids)})


def _parametros_minimos():
    return {
        "bases": ["thousand"],
        "sistemas": {"openiris_noqa": {"alvo": {"ok": False, "error_kind": ["validador"]}},
                     "openiris_mc": {"alvo": {"ok": False, "error_type": ["VectorizationError"],
                                              "error_stage": ["vectorization"]}}},
        "determinismo": {"bloco_piloto": {"base": "thousand", "linhas": [0, 10]},
                         "amostra_com_template": {"thousand": {"por_quadro": 1, "quadros": list(range(10)),
                                                               "linha_minima": 10, "semente": [15, 0]}},
                         "falhas_fora_do_alvo": {"bases": ["thousand"], "ok": False, "error_kind": "algoritmo"}},
        "extracao": {"ordem_antes_da_permutacao": ["thousand"],
                     "execucoes": {"pad": {"grupos": ["F", "P", "S"], "semente_ordem": [15, 3]},
                                   "mc": {"grupos": ["alvo_mc", "S", "F_alg_mc"], "semente_ordem": [15, 4]},
                                   "noqa": {"grupos": ["alvo_noqa", "S", "F_alg_noqa"], "semente_ordem": [15, 5]}}},
    }


def test_definicoes_4_e_5_alvos_amostra_e_ordem():
    base, p = _base_minima(), _parametros_minimos()
    g = m.definir_grupos({"thousand": base}, p)
    gb = g.por_base["thousand"]
    assert list(gb["alvo_mc"]) == [3, 25] and list(gb["alvo_noqa"]) == [7] and list(gb["F"]) == [3, 7, 25, 31]
    assert list(gb["F_alg_mc"]) == [31] and list(gb["F_alg_noqa"]) == [3, 25, 31] and list(gb["P"]) == list(range(10))
    # S: uma imagem por índice de quadro, com template, fora de P; um único gerador percorrendo os quadros
    rng = comum.gerador(15, 0)
    quadro = np.arange(40) % 10
    esperado = sorted(int(rng.choice(np.flatnonzero(base.ok & (np.arange(40) >= 10) & (quadro == f)), 1, replace=False)[0])
                      for f in range(10))
    assert list(gb["S"]) == esperado
    assert not set(gb["S"]) & set(gb["F"]) and not set(gb["S"]) & set(gb["P"])
    # ordem: união sem repetição por base e linha, depois Generator.permutation(n) com a semente da execução
    pad = m.imagens_da_execucao(g, p, "pad")
    ordenadas = sorted(set(gb["F"]) | set(gb["P"]) | set(gb["S"]))
    assert sorted(l for _, l in pad) == ordenadas and len(pad) == len(set(pad))
    assert [l for _, l in pad] == [ordenadas[i] for i in comum.gerador(15, 3).permutation(len(ordenadas))]
    mc = m.imagens_da_execucao(g, p, "mc")
    assert sorted(l for _, l in mc) == sorted(set(gb["alvo_mc"]) | set(gb["S"]) | set(gb["F_alg_mc"]))
    # redução (só rascunho): as k primeiras de cada grupo, e F = união dos alvos e das F_alg mantidos
    r = m.reduzir_grupos(g, 1, ["thousand"]).por_base["thousand"]
    assert list(r["alvo_mc"]) == [3] and list(r["alvo_noqa"]) == [7] and list(r["P"]) == [0] and len(r["S"]) == 1
    assert list(r["F"]) == [3, 7, 31]


def test_definicao_6_imagem_identica_e_campos_de_qualidade():
    base, p = _base_minima(), _parametros_minimos()
    g = m.definir_grupos({"thousand": base}, p)
    linhas = [0, 3, 7, 12, 31]
    ext = {"image_ids": base.ids[linhas], "ok": base.ok[linhas].copy(),
           "iris_codes": base.codes.iris_codes[linhas].copy(), "mask_codes": base.codes.mask_codes[linhas].copy(),
           "error": base.erro[linhas].copy(), "error_type": base.tipo[linhas].copy(),
           "error_stage": base.etapa[linhas].copy(), "error_kind": base.origem[linhas].copy(),
           **{c: base.codes.extra[c][linhas].copy() for c in CAMPOS_Q}}
    todas = m.linhas_determinismo("pad", ext, {"thousand": base}, g, CAMPOS_Q)
    assert all(l["identica"] for l in todas) and all(l["dif_sharpness"] == 0.0 for l in todas)
    assert [l["em_P"] for l in todas] == [1, 1, 1, 0, 0] and [l["em_F"] for l in todas] == [0, 1, 1, 0, 1]
    assert m.divergentes(todas, "a") == [] and m.divergentes(todas, "piloto") == []
    ext["error"][4] = "EyeOrientationEstimationError: y"          # mesma falha, outra mensagem (fora de P)
    ext["iris_codes"][3, 0] ^= 1                                   # um bit do template (fora de P)
    ext["mask_codes"][1, 0] = 1                                    # falha com linha não nula (dentro de P)
    ext["sharpness"][0] = 0.75
    ext["offgaze"][3] = np.nan
    mudadas = m.linhas_determinismo("pad", ext, {"thousand": base}, g, CAMPOS_Q)
    assert [l["identica"] for l in mudadas] == [1, 0, 1, 0, 0]
    assert mudadas[4]["erro_igual"] == 0 and mudadas[4]["codigos_iguais"] == 1
    assert mudadas[3]["codigos_iguais"] == 0 and mudadas[1]["codigos_iguais"] == 0
    assert mudadas[0]["dif_sharpness"] == 0.25 and mudadas[3]["dif_offgaze"] == "nan_divergente"
    assert m.divergentes(mudadas, "a") == [f"pad:{base.ids[12]}", f"pad:{base.ids[31]}"]
    assert m.divergentes(mudadas, "piloto") == [f"pad:{base.ids[3]}"]
    resumo = {(r["grupo"], r["base"]): r for r in m.resumo_determinismo(mudadas, CAMPOS_Q, ["thousand"])}
    assert resumo[("P", "thousand")]["n_diferentes"] == 1 and resumo[("F", "thousand")]["n_diferentes"] == 2
    assert resumo[("todas", "todos")]["dif_max_offgaze"] == "nan_divergente"
    assert resumo[("P", "thousand")]["dif_max_sharpness"] == 0.25
    # condição (b): em mc, só S e F_alg contam; o alvo pode mudar
    ext_mc = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in ext.items()}
    ext_mc["ok"], ext_mc["error"] = base.ok[linhas].copy(), base.erro[linhas].copy()
    ext_mc["iris_codes"], ext_mc["mask_codes"] = base.codes.iris_codes[linhas].copy(), base.codes.mask_codes[linhas].copy()
    ext_mc["ok"][1], ext_mc["error"][1], ext_mc["error_type"][1] = True, "", ""      # a imagem-alvo foi recuperada
    em_mc = m.linhas_determinismo("mc", ext_mc, {"thousand": base}, g, CAMPOS_Q)
    assert em_mc[1]["em_alvo"] == 1 and em_mc[1]["identica"] == 0 and em_mc[4]["em_F_alg"] == 1
    assert m.divergentes(em_mc, "b") == []
    assert m.diferenca_de_qualidade(np.nan, np.nan) == 0.0 and m.diferenca_de_qualidade(1.0, np.nan) == "nan_divergente"


def _linha_de_diagnostico(image_id, tipo):
    return {k: str(v) for k, v in trab.diagnostico_da_mascara(image_id, None if tipo is None else geometria_fabricada(tipo),
                                                              filtro_padrao, veredito_do_no, area).items()}


def test_definicao_7_conferencia_do_diagnostico():
    p = {"diagnostico": {"classes": [{"nome": "globo"}, {"nome": "iris"}, {"nome": "pupila"}],
                         "mensagens": {"contagem": MSG_CONTAGEM, "sem_hierarquia": MSG_SEM_HIERARQUIA, "iris_vazia": MSG_RASTER},
                         "estagios_sem_mascara": ["segmentation", "segmentation_binarization", "leitura"]}}
    pad = {"image_ids": np.array(["a", "b", "c", "d", "e"]), "ok": np.array([True, False, False, False, False]),
           "error": np.array(["", MSG_CONTAGEM, MSG_RASTER, "OcclusionError: x", "cv2.error: y"]),
           "error_stage": np.array(["", "vectorization", "vectorization", "occlusion30_calculator", "segmentation"])}
    diag = [_linha_de_diagnostico("a", "normal"), _linha_de_diagnostico("b", "iris"), _linha_de_diagnostico("c", "raster"),
            _linha_de_diagnostico("d", "normal"), _linha_de_diagnostico("e", None)]
    assert m.conferir_diagnostico(diag, pad, p) == []
    # o diagnóstico diz um polígono por classe, mas o registro falhou na contagem
    trocado = [dict(d) for d in diag]
    trocado[1] = _linha_de_diagnostico("b", "normal")
    assert any("classe parada pela contagem" in v for v in m.conferir_diagnostico(trocado, pad, p))
    # veredito do nó diferente do que as contagens dizem
    veredito = [dict(d) for d in diag]
    veredito[0]["veredito_pupila"] = "contagem"
    assert any("veredito do nó" in v for v in m.conferir_diagnostico(veredito, pad, p))
    # sem máscara num registro que passou da binarização
    sem = [dict(d) for d in diag]
    sem[3] = _linha_de_diagnostico("d", None)
    assert any("sem máscara" in v for v in m.conferir_diagnostico(sem, pad, p))
    assert m.conferir_diagnostico(diag[:-1], pad, p) == ["o diagnóstico não cobre exatamente as imagens de pad"]
    assert m.categoria_n_filtrado(diag[1], "iris") == "2" and m.categoria_parada(diag[0]) == "vazia"
    assert m.categoria_combinacao(diag[1], ["globo", "iris", "pupila"]) == "iris"
    assert m.categoria_combinacao(diag[4], ["globo", "iris", "pupila"]) == m.SEM_MASCARA


def test_definicoes_9_e_11_faixas_posicoes_e_palavras():
    limites = [0.03, 0.10, 0.25, 0.50, 1.00]
    assert m.faixa_r_estrela(0.10, limites, "sem_razao") == "(0.03; 0.10]"     # intervalos abertos à esquerda
    assert m.faixa_r_estrela(0.1000001, limites, "sem_razao") == "(0.10; 0.25]"
    assert m.faixa_r_estrela(1.0, limites, "sem_razao") == "(0.50; 1.00]"
    assert m.faixa_r_estrela(None, limites, "sem_razao") == "sem_razao"
    assert m.nomes_das_faixas(limites, "sem_razao")[-1] == "sem_razao"
    est = lambda lo, hi: type("E", (), {"ci_low": lo, "ci_high": hi})()        # noqa: E731
    assert m.posicao_zero(est(-0.02, -0.01)) == "o intervalo fica inteiramente abaixo de zero"
    assert m.posicao_zero(est(-0.02, 0.0)) == "o intervalo contém zero"
    assert m.posicao_zero(est(0.001, 0.02)) == "o intervalo fica inteiramente acima de zero"
    assert m.posicao_margem(est(0.001, 0.009), 1.0).startswith("e inteiramente abaixo de 1 p.p.")
    assert m.posicao_margem(est(0.005, 0.01), 1.0).startswith("e contém 1 p.p.")
    assert m.posicao_margem(est(0.011, 0.02), 1.0).startswith("e fica inteiramente acima de 1 p.p.")
    assert m.posicao_margem(est(0.011, 0.02), 1.0).endswith(m.FRASE_MARGEM)
    assert m._pp(-0.1174) == "−11,74" and m._pp(0.1534) == "+15,34" and m._pp(0.0135, com_mais=False) == "1,35"
    assert m._pp(0.0) == "0,00" and m._pct(0.0778) == "7,78%"
    proibidas = ["não inferior", "superior", "inferior", "confirma", "robusto", "maioria"]
    m.conferir_palavras("o baseline confirmatório continua; não é teste de não inferioridade " + m.FRASE_FINAL, proibidas,
                        m.FRASES_ISENTAS)
    for texto in ("isto confirma a leitura", "o limite superior do intervalo", "a maioria das imagens",
                  "A é não inferior a B"):
        with pytest.raises(comum.ErroComplementar):
            m.conferir_palavras(texto, proibidas, m.FRASES_ISENTAS)


def test_definicao_10_pares_afetados_e_definicao_12_estratos():
    alvo = np.array([False, True, False, False])
    linhas = np.array([2, 1, 0, 3])                                # imagem do conjunto -> linha de codes.npz
    idx_a, idx_b = np.array([0, 0, 1, 2]), np.array([1, 2, 3, 3])
    assert list(m.pares_afetados(alvo, linhas, idx_a, idx_b)) == [True, False, True, False]
    b = np.array([0.9, np.nan, np.nan, 0.2, np.nan, np.nan], dtype=np.float32)
    v = np.array([0.9, 0.8, np.nan, 0.2, 0.6, np.nan], dtype=np.float32)
    estrato = m.estrato_dos_pares(b, v)
    assert list(estrato) == [0, 1, 2, 0, 1, 2]
    genuino = np.array([True, True, True, False, False, False])
    assert list(m.erros_no_limiar(v, genuino, 0.85)) == [False, True, True, False, False, False]
    assert list(m.erros_no_limiar(v, genuino, 0.5)) == [False, False, True, False, True, False]
    assert list(m.erros_no_limiar(v, genuino, np.inf)) == [True, True, True, False, False, False]
    classe = np.array([0, 0, 1, 1, 2, 3])                          # olho de cada imagem
    individuo = np.array([0, 0, 0, 0, 1, 1])
    ia, ib = np.array([0, 2, 0, 0, 2, 4]), np.array([1, 3, 1, 4, 5, 5])
    c = m.contagens_por_estrato(estrato, genuino, classe, individuo, ia, ib)
    assert c[("genuino", 0)] == {"n_pares": 1, "n_olhos": 1, "n_individuos": 1}
    assert c[("impostor", 1)] == {"n_pares": 1, "n_olhos": 2, "n_individuos": 2}
    linhas_pr = m.linhas_pares_recuperados("openiris_mc", 0, "thousand_test_fold0", "openiris_mc", "omit",
                                           {"eer": 0.85, "fmr=0.001": 0.5}, v, genuino, estrato, c, (0, 1))
    g1 = [l for l in linhas_pr if l["estrato"] == "G1" and l["ponto"] == "eer"][0]
    assert (g1["n_pares"], g1["n_erros"], g1["taxa"]) == (1, 1, 1.0)
    i1 = [l for l in linhas_pr if l["estrato"] == "I1" and l["ponto"] == "fmr=0.001"][0]
    assert (i1["n_pares"], i1["n_erros"], i1["taxa"]) == (1, 1, 1.0)
    assert {l["estrato"] for l in linhas_pr} == {"G0", "G1", "I0", "I1"}
    # agregação: soma das contagens dos folds no Thousand; média das taxas de A entre os folds fora dele
    outro = [dict(l, fold=1, pairset="thousand_test_fold1") for l in linhas_pr]
    soma = [l for l in m.agregar_pares_recuperados(linhas_pr + outro, {"metricas": {"sistema_a": "cnn"}})
            if l["estrato"] == "G1" and l["ponto"] == "eer"][0]
    assert (soma["fold"], soma["pairset"], soma["n_pares"], soma["n_erros"], soma["taxa"]) == ("todos", "thousand_test", 2, 2, 1.0)
    a0 = dict(g1, sistema_avaliado="cnn", pairset="lamp_all", fold=0, taxa=0.2)
    a1 = dict(g1, sistema_avaliado="cnn", pairset="lamp_all", fold=1, taxa=0.4)
    media = m.agregar_pares_recuperados([a0, a1], {"metricas": {"sistema_a": "cnn"}})[0]
    assert media["fold"] == "media" and media["taxa"] == pytest.approx(0.3) and media["n_erros"] is None
    assert m.iguais_bit_a_bit(b, b.copy()) and not m.iguais_bit_a_bit(b, v) and m.iguais_com_nan(b, v) == 2


def test_definicao_5_carga_da_maquina_espera_e_nao_lanca(monkeypatch):
    par = {"carga_maxima_1min": 3.0, "troca_maxima_mb": 1024, "exige_tomada": True}
    boa = {"carga_1min": 1.0, "troca_usada_mb": 100.0, "na_tomada": True}
    assert m.problemas_da_maquina(boa, par) == []
    assert len(m.problemas_da_maquina({"carga_1min": 3.0, "troca_usada_mb": 1024.0, "na_tomada": False}, par)) == 3
    assert len(m.problemas_da_maquina({"carga_1min": None, "troca_usada_mb": None, "na_tomada": None}, par)) == 3
    leituras = iter([{"carga_1min": 5.0, "troca_usada_mb": 100.0, "na_tomada": True},
                     {"carga_1min": 2.0, "troca_usada_mb": 2000.0, "na_tomada": True}, boa])
    monkeypatch.setattr(m, "condicoes_da_maquina", lambda: next(leituras))
    esperas = []
    fim = m.esperar_maquina(par, dormir=esperas.append)
    assert esperas == [60.0, 60.0] and fim["problemas"] == [] and fim["espera_dispensada"] is False
    monkeypatch.setattr(m, "condicoes_da_maquina", lambda: {"carga_1min": 9.0, "troca_usada_mb": 1.0, "na_tomada": True})
    dispensada = m.esperar_maquina(par, sem_espera=True, dormir=esperas.append)
    assert dispensada["espera_dispensada"] is True and len(dispensada["problemas"]) == 1 and len(esperas) == 2


# =============================================================================
# Projeto fabricado para os testes de ponta a ponta
# =============================================================================

def _ids(nome: str, prefixo: str, individuos, quadros) -> np.ndarray:
    return np.array(sorted(f"{nome}/{s:03d}/{lado}/S{prefixo}{s:03d}{lado}{f:02d}" for s in individuos for lado in "LR"
                           for f in quadros))


def _fabricar_base(nome: str, ids: np.ndarray, falhas: dict[int, tuple[str, str, str, str]], rng) -> dict:
    n = ids.size
    ok = np.ones(n, dtype=bool)
    tipo, etapa, origem, erro = (np.full(n, "", dtype=object) for _ in range(4))
    for r, (t, e, o, mensagem) in falhas.items():
        ok[r], tipo[r], etapa[r], origem[r], erro[r] = False, t, e, o, mensagem
    classes = np.array([i.rsplit("/", 1)[0] for i in ids])
    molde = {c: rng.integers(0, 256, N_BYTES, dtype=np.uint8) for c in np.unique(classes)}
    iris = np.stack([molde[c] ^ (rng.random(N_BYTES) < 0.25).astype(np.uint8) * rng.integers(0, 256, N_BYTES, dtype=np.uint8)
                     for c in classes]).astype(np.uint8)
    mascara = np.where(rng.random((n, N_BYTES)) < 0.9, 255, rng.integers(0, 256, (n, N_BYTES))).astype(np.uint8)
    iris[~ok] = 0
    mascara[~ok] = 0
    dados = {"image_ids": ids, "ok": ok, "iris_codes": iris, "mask_codes": mascara,
             "code_shape": np.asarray(FORMA, dtype=np.int32), "error": erro.astype(str), "error_type": tipo.astype(str),
             "error_stage": etapa.astype(str), "error_kind": origem.astype(str),
             "extract_ms": rng.random(n).astype(np.float32) * 100, "read_ms": rng.random(n).astype(np.float32),
             "iris_code_version": np.asarray("v0.1")}
    for campo in CAMPOS_Q:
        v = rng.random(n).astype(np.float32)
        v[~ok & (origem != "validador")] = np.nan
        dados[campo] = v
    return dados


def _gravar_codes(raiz: Path, nome: str, dados: dict, amb: dict) -> Path:
    pasta = raiz / "artifacts" / "full" / "openiris" / nome
    pasta.mkdir(parents=True, exist_ok=True)
    meta = {"fingerprint": amb["impressao_digital_padrao"], "quality_gates": True, "limit": None,
            "n_images": int(dados["ok"].size), "n_failed": int((~dados["ok"]).sum()),
            "versions": {"open_iris": "1.11.2", "segmentation_model_sha256": amb["modelo_segmentacao_sha256"]}}
    np.savez(pasta / "codes.npz", **dados, meta=np.asarray(json.dumps(meta)))
    falha = ~dados["ok"]
    with open(pasta / "failures.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "error_kind", "error_stage", "error_type", "error"])
        for i in np.flatnonzero(falha):
            w.writerow([dados["image_ids"][i], dados["error_kind"][i], dados["error_stage"][i], dados["error_type"][i],
                        dados["error"][i]])
    return pasta / "codes.npz"


def _pares(ids: np.ndarray) -> dict:
    partes = [i.split("/") for i in ids]
    individuo = np.array([p[1] for p in partes])
    classe = np.array([p[1] + p[2] for p in partes])
    ia, ib = np.triu_indices(ids.size, k=1)
    genuino = classe[ia] == classe[ib]
    manter = genuino | (individuo[ia] != individuo[ib])
    ia, ib, genuino = ia[manter], ib[manter], genuino[manter]
    sujeitos, codigo = np.unique(individuo, return_inverse=True)
    return {"image_ids": ids, "idx_a": ia, "idx_b": ib, "label": genuino.astype(np.int8), "subjects": sujeitos,
            "subj_a": codigo[ia], "subj_b": codigo[ib]}


def _csv(path: Path, linhas: list[dict], colunas: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=colunas)
        w.writeheader()
        for r in linhas:
            w.writerow({c: ("" if r.get(c) is None else repr(r[c]) if isinstance(r[c], float) else r[c]) for c in colunas})


def _linhas_boot(escopo, base, analise, politica, res, semente) -> list[dict]:
    grupos = res.groups if hasattr(res, "groups") else {"a": res.a, "b": res.b, "diff": res.diff}
    return [{"scope": escopo, "dataset": base, "analysis": analise, "nan_policy": politica, "group": g, "metric": met,
             "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high, "n_valid": e.n_valid, "bootstrap_seed": semente}
            for g in ("a", "b", "diff") for met, e in grupos[g].items()]


def construir_projeto(tmp_path: Path) -> dict:
    """Projeto em miniatura com todas as entradas do C15; devolve caminhos e os dados fabricados."""
    rng = np.random.default_rng(20261120)
    raiz = tmp_path / "proj"
    (raiz / "configs").mkdir(parents=True)
    shutil.copy(RAIZ_REAL / "configs" / "base.yaml", raiz / "configs" / "base.yaml")
    base_real = yaml.safe_load((RAIZ_REAL / "configs" / "base.yaml").read_text(encoding="utf-8"))
    (raiz / "configs" / "teste.yaml").write_text(yaml.safe_dump({
        "_base_": "base.yaml", "profile": "teste", "project_root": str(raiz),
        "paths": {"raw": "data/raw", "manifests": "data/manifests", "splits": "data/splits", "pairs": "data/pairs",
                  "artifacts": "artifacts/full", "results": "results/full"},
        "protocol": {"cv": {**base_real["protocol"]["cv"], "n_folds": 2}, "folds": [0, 1],
                     "fold_seeds": list(base_real["protocol"]["fold_seeds"])[:2]},
    }, allow_unicode=True), encoding="utf-8")
    p = yaml.safe_load((RAIZ_REAL / "configs" / "complementar.yaml").read_text(encoding="utf-8"))["openiris_variantes"]
    amb = p["ambiente_openiris"]

    ve = ("VectorizationError", "vectorization", "algoritmo", MSG_CONTAGEM)
    pequena = lambda k: ("MaskTooSmallError", "encoder", "validador",  # noqa: E731
                         f"MaskTooSmallError: Valid mask codes size is too small: Got {900 + k} px, min 1024 px.")
    oclusao = lambda k: ("OcclusionError", "occlusion30_calculator", "validador",  # noqa: E731
                         f"OcclusionError: visible_fraction=0.2{k} < min_allowed_occlusion=0.3.")
    orient = lambda k: ("EyeOrientationEstimationError", "eye_orientation", "algoritmo",  # noqa: E731
                        f"EyeOrientationEstimationError: Computed eccentricity: 0.0{k}. Threshold: 0.1")
    ids_th = _ids("thousand", "5", range(8), range(10))            # 160 imagens; folds de teste: 0-3 e 4-7
    falhas_th = {r: ve for r in (3, 14, 26, 37, 49, 58, 83, 96, 107, 115, 128, 139, 150)}
    falhas_th.update({8: pequena(1), 61: pequena(2), 99: oclusao(3), 144: pequena(4)})
    ids_in = _ids("interval", "1", range(1, 7), range(1, 6))       # 60 imagens
    falhas_in = {4: orient(1), 17: orient(2), 33: orient(3), 50: orient(4), 9: pequena(5), 41: pequena(6)}
    ids_la = _ids("lamp", "2", range(1, 7), range(1, 7))           # 72 imagens
    falhas_la = {r: oclusao(k) for k, r in enumerate((2, 11, 19, 23, 30, 44, 57, 66))}
    falhas_la.update({6: ve, 39: ve, 15: ("PupilIrisPropertyEstimationError", "pupil_to_iris_property_estimation",
                                             "algoritmo", "PupilIrisPropertyEstimationError: Iris diameter is too small!"),
                      48: ("cv2.error", "geometry_estimation", "algoritmo", "cv2.error: mensagem\ncom quebra de linha"),
                      70: ("ValueError", "smoothing", "algoritmo", "ValueError: x")})
    dados = {"thousand": _fabricar_base("thousand", ids_th, falhas_th, rng),
             "interval": _fabricar_base("interval", ids_in, falhas_in, rng),
             "lamp": _fabricar_base("lamp", ids_la, falhas_la, rng)}
    for nome, d in dados.items():
        _gravar_codes(raiz, nome, d, amb)
    # bloco do piloto
    shard = raiz / "artifacts" / "full" / "openiris" / "thousand" / "shards" / f"shard_000000_{N_PILOTO:06d}.npz"
    shard.parent.mkdir(parents=True)
    np.savez(shard, **{k: (v[:N_PILOTO] if getattr(v, "ndim", 0) >= 1 and v.shape[0] == ids_th.size else v)
                       for k, v in dados["thousand"].items()}, fingerprint=np.asarray(amb["impressao_digital_padrao"]))
    # manifestos e arquivos "brutos" fabricados (bytes quaisquer; nenhum teste os decodifica)
    for nome, d in dados.items():
        linhas = []
        for image_id in d["image_ids"]:
            _, sujeito, lado, arquivo = image_id.split("/")
            rel = f"BASE-{nome}/{sujeito}/{lado}/{arquivo}.jpg"
            conteudo = f"bytes fabricados de {image_id}".encode()
            destino = raiz / "data" / "raw" / rel
            destino.parent.mkdir(parents=True, exist_ok=True)
            destino.write_bytes(conteudo)
            linhas.append({"image_id": image_id, "dataset": nome, "subject_id": sujeito, "eye": lado,
                           "class_id": f"{nome}:{sujeito}:{lado}", "rel_path": rel, "width": 640, "height": 480,
                           "content_sha256": hashlib.sha256(conteudo).hexdigest()})
        _csv(raiz / "data" / "manifests" / f"{nome}.csv", linhas, list(linhas[0]))
    # pares
    cfg_path = raiz / "configs" / "teste.yaml"
    cfg = load_config(cfg_path)
    conjuntos = {"thousand_test_fold0": ids_th[:80], "thousand_test_fold1": ids_th[80:], "interval_all": ids_in,
                 "lamp_all": ids_la}
    for nome, ids in conjuntos.items():
        layout.save_pairset(layout.pairs_path(cfg, nome), _pares(ids), {"identical_rule": layout.IDENTICAL_RULE})
    # escores publicados de B (casador do projeto) e de A (fabricados, sem NaN)
    params = hamming.MatcherParams.from_mapping(matcher_settings(cfg))
    escores: dict = {}
    for nome in conjuntos:
        base = layout.pairset_dataset(nome)
        pares = layout.load_pairs(cfg, nome)
        codes = load_codes(layout.codes_path(cfg, base))
        linhas = pares.align(codes.image_ids)
        sb = hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape, linhas[pares.idx_a],
                                 linhas[pares.idx_b], params=params, chunk=64, threads=1, progress=None, block=16)
        folds = [int(nome[-1])] if nome.startswith("thousand") else [0, 1]
        for k in folds:
            nan = np.isnan(sb)
            baseline_score.save_scores(layout.scores_path(cfg, k, "openiris", nome), sb, {
                "system": "openiris", "pairset": nome, "n_nan": int(nan.sum()),
                "codes_sha256": layout.file_sha256(layout.codes_path(cfg, base))})
            sa = np.where(pares.label == 1, 0.62, 0.38) + rng.normal(0, 0.12, pares.label.size)
            common.save_scores(layout.scores_path(cfg, k, "cnn", nome), sa.astype(np.float32),
                               {"system": "cnn", "pairset": nome, "n_nan": 0})
            escores[(nome, k)] = (common.load_scores(layout.scores_path(cfg, k, "cnn", nome))[0], sb)
    # tabelas publicadas do E1 (calculadas aqui com as funções do projeto, como a análise registrada faz)
    metricas = ["eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001"]
    n_boot = 30
    sementes = bootstrap.repetition_seeds(20261215, 5)   # 2 folds + thousand, interval e lamp conjuntos
    lin_m, lin_f, lin_b, parcela = [], [], [], {}
    por_fold: dict = {}
    for (nome, k), (sa, sb) in escores.items():
        base = layout.pairset_dataset(nome)
        pares = layout.load_pairs(cfg, nome)
        codes = load_codes(layout.codes_path(cfg, base))
        ok_img = np.asarray(codes.ok)[pares.align(codes.image_ids)]
        for sistema, s in (("cnn", sa), ("openiris", sb)):
            ev = common.evaluate_scores(s, pares.label, (0.01, 0.001))
            for pol in ("reject", "omit"):
                for met in (*metricas, "auc"):
                    lin_m.append({"fold": k, "dataset": base, "pairset": nome, "system": sistema, "nan_policy": pol,
                                  "metric": met, "value": 0.5 if met == "auc" else common.metric_value(ev, pol, met),
                                  "n_genuine": ev["n_genuine"], "n_impostor": ev["n_impostor"],
                                  "n_genuine_not_compared": ev["n_nan_genuine"],
                                  "n_impostor_not_compared": ev["n_nan_impostor"]})
            sem = int((~ok_img).sum()) if sistema == "openiris" else 0
            lin_f.append({"fold": k, "dataset": base, "pairset": nome, "system": sistema, "n_images": int(ok_img.size),
                          "n_images_without_template": sem, "rate": sem / ok_img.size,
                          "n_genuine_not_compared": ev["n_nan_genuine"], "n_impostor_not_compared": ev["n_nan_impostor"],
                          "rate_genuine_not_compared": ev["n_nan_genuine"] / ev["n_genuine"],
                          "rate_impostor_not_compared": ev["n_nan_impostor"] / ev["n_impostor"]})
            if sistema == "openiris" and base == "thousand":
                parcela[str(k)] = {"openiris": {"share_of_fnmr": impossible_comparison_share(ev, "reject")["share_of_fnmr"]}}
        kw = dict(metrics=tuple(metricas), n_boot=n_boot, ci_level=0.95, n_subjects=len(pares.subjects))
        lados = (pares.label, pares.subj_a, pares.subj_b)
        if base == "thousand":
            ind = bootstrap.paired_bootstrap(sa, sb, *lados, seed=sementes[k], nan_policy="reject", **kw)
            falta = np.isnan(sa) | np.isnan(sb)
            com = bootstrap.paired_bootstrap(np.where(falta, np.nan, sa).astype(np.float32),
                                             np.where(falta, np.nan, sb).astype(np.float32), *lados, seed=sementes[k],
                                             nan_policy="omit", **kw)
            lin_b += _linhas_boot(f"fold{k}", base, "independent", "reject", ind, sementes[k])
            lin_b += _linhas_boot(f"fold{k}", base, "common", "omit", com, sementes[k])
            por_fold.setdefault((base, "independent"), {})[k] = ind
            por_fold.setdefault((base, "common"), {})[k] = com
        else:
            s = sementes[3] if base == "interval" else sementes[4]
            uniao = np.unique(np.asarray(pares.subjects).astype(str))
            mult = bootstrap.draw_multiplicities(uniao.size, n_boot, s)[:, np.searchsorted(uniao, np.asarray(pares.subjects).astype(str))]
            joint = bootstrap.paired_bootstrap(sa, sb, *lados, seed=s, nan_policy="reject", multiplicities=mult, **kw)
            lin_b += _linhas_boot(f"fold{k}", base, "joint", "reject", joint, s)
            por_fold.setdefault((base, "joint"), {})[k] = joint
    for (base, analise), itens in por_fold.items():
        ag = bootstrap.aggregate_repetitions([itens[k] for k in sorted(itens)], 0.95,
                                             mode="joint" if analise == "joint" else "independent")
        lin_b += _linhas_boot("aggregate", base, analise, "omit" if analise == "common" else "reject", ag, None)
    lin_b.append({"scope": "fold0", "dataset": "thousand", "analysis": "joint", "nan_policy": "reject", "group": "diff",
                  "metric": "eer", "estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_valid": n_boot,
                  "bootstrap_seed": sementes[2]})
    csvs = raiz / "results" / "full" / "e1" / "csv"
    _csv(csvs / "metricas_por_fold.csv", lin_m, list(lin_m[0]))
    _csv(csvs / "falhas_extracao.csv", lin_f, list(lin_f[0]))
    _csv(csvs / "bootstrap.csv", lin_b, list(lin_b[0]))
    (raiz / "results" / "full" / "e1" / "e1_summary.json").write_text(
        json.dumps({"hypothesis": {"impossible_comparisons": {"per_fold": parcela}}}), encoding="utf-8")
    falhas_pub = [r for b in ("thousand", "interval", "lamp") for r in failure_rows(load_codes(layout.codes_path(cfg, b)), b)]
    _csv(raiz / "results" / "full" / "baseline" / "falhas_openiris.csv", falhas_pub, list(falhas_pub[0]))
    # cópia da extração original (C15a), nota de liberação e protocolo
    copia = raiz / "execucoes" / "copia_original" / "src" / "irisauth" / "baseline"
    copia.mkdir(parents=True)
    shutil.copy(extract_script(), copia / "openiris_extract.py")
    nota = raiz / "docs" / "registros" / "autorizacoes" / "nota_fabricada.md"
    nota.parent.mkdir(parents=True)
    nota.write_text("Liberação fabricada para o teste.\n", encoding="utf-8")
    (raiz / "docs" / "protocolo.md").write_text("# Protocolo\n\n## 13\n\nDeterminístico dado o código, os dados...\n",
                                                encoding="utf-8")
    # seção openiris_variantes: a real, com os valores fixados trocados pelos do projeto fabricado
    conta = lambda d, f: int(sum(1 for r in range(d["ok"].size) if f(d, r)))  # noqa: E731
    e_mc = lambda d, r: (not d["ok"][r]) and d["error_type"][r] == "VectorizationError"  # noqa: E731
    e_noqa = lambda d, r: (not d["ok"][r]) and d["error_kind"][r] == "validador"  # noqa: E731
    e_alg = lambda d, r: (not d["ok"][r]) and d["error_kind"][r] == "algoritmo"  # noqa: E731
    p["sistemas"]["openiris_mc"]["n_alvo_esperado"] = {b: conta(dados[b], e_mc) for b in dados}
    p["sistemas"]["openiris_noqa"]["n_alvo_esperado"] = {b: conta(dados[b], e_noqa) for b in dados}
    f_alg_mc = sum(conta(dados[b], lambda d, r: e_alg(d, r) and not e_mc(d, r)) for b in ("interval", "lamp"))
    f_alg_noqa = sum(conta(dados[b], e_alg) for b in ("interval", "lamp"))
    det = p["determinismo"]
    det["falhas_fora_do_alvo"]["n_esperado"] = {"mc": f_alg_mc, "noqa": f_alg_noqa}
    det["bloco_piloto"].update(linhas=[0, N_PILOTO], shard=str(shard.relative_to(raiz)))
    det["amostra_com_template"]["thousand"].update(por_quadro=2, linha_minima=N_PILOTO)
    det["amostra_com_template"]["interval"]["n"] = 6
    det["amostra_com_template"]["lamp"]["n"] = 8
    n_f = sum(int((~d["ok"]).sum()) for d in dados.values())
    n_p_fora = int(dados["thousand"]["ok"][:N_PILOTO].sum())
    n_s = 20 + 6 + 8
    p["extracao"]["n_imagens_esperado"] = {
        "pad_maximo": n_f + N_PILOTO + n_s, "mc": sum(p["sistemas"]["openiris_mc"]["n_alvo_esperado"].values()) + n_s + f_alg_mc,
        "noqa": sum(p["sistemas"]["openiris_noqa"]["n_alvo_esperado"].values()) + n_s + f_alg_noqa}
    amb["copia_da_extracao_original"] = "execucoes/copia_original"
    amb["openiris_extract_sha256"] = comum.sha256_arquivo(extract_script())
    p["pre_condicao"]["liberacao_do_autor_data_raw"] = str(nota.relative_to(raiz))
    p["escores"].update(conjuntos=list(conjuntos), amostra_controle_nao_afetados=200)
    p["metricas"].update(n_boot=n_boot, n_folds=2, sementes_esperadas=[int(s) for s in sementes],
                         indice_semente_entre_sensores={"interval": 3, "lamp": 4})
    p["valores_fixados_nos_controles"] = {"c1_c2_falhas_por_base": {b: int((~d["ok"]).sum()) for b, d in dados.items()}}
    (raiz / "configs" / "complementar.yaml").write_text(yaml.safe_dump({"openiris_variantes": p}, allow_unicode=True),
                                                        encoding="utf-8")
    return {"raiz": raiz, "cfg": cfg_path, "dados": dados, "p": p, "n_pad": n_f + n_p_fora + n_s, "tmp": tmp_path}


# ---- substitutos do trabalhador de .venv-openiris ----------------------------------------------

def _info_fabricada(ex, p) -> dict:
    amb = p["ambiente_openiris"]
    desligados = list(p["sistemas"]["openiris_noqa"]["validadores_desligados"])
    padrao = ["iris.nodes.vectorization.contouring.filter_polygon_areas"]
    nos = [["segmentation", "x.Seg"], ["vectorization", "x.Cont"]]

    def pipe(filtros, qa, impressao):
        return {"filtros_de_contorno": filtros, "nos": nos, "disabled_qa": qa, "intra_op_num_threads": 1,
                "impressao_digital": impressao}

    return {
        "info": {"open_iris": amb["versao_open_iris"], "onnxruntime": amb["versao_onnxruntime"],
                 "pipeline_config_sha256": amb["pipeline_config_sha256"],
                 "segmentation_model_sha256": amb["modelo_segmentacao_sha256"]},
        "impressao_digital_padrao": amb["impressao_digital_padrao"],
        "hashes": {"sha256_trabalhador": comum.sha256_arquivo(m.caminho_trabalhador()),
                   "sha256_openiris_extract": comum.sha256_arquivo(extract_script()),
                   "sha256_contouring": amb["contouring_sha256_registrado"]},
        "disabled_qa_do_ambiente_de_depuracao": desligados,
        "diferencas_config_mc": ["pipeline[vectorization].algorithm.params.contour_filters"],
        "filtros_esperados_mc": padrao + ["__main__.manter_maior_poligono"],
        "pipelines": {"pad": pipe(padrao, [], "fp_pad"), "mc": pipe(padrao + ["__main__.manter_maior_poligono"], [], "fp_mc"),
                      "noqa": pipe(padrao, desligados, "fp_noqa")},
    }


def _registro_de_b(d: dict, r: int) -> dict:
    reg = trab.OE.empty_record(str(d["image_ids"][r]))
    reg.update(ok=bool(d["ok"][r]), error=str(d["error"][r]), error_type=str(d["error_type"][r]),
               error_stage=str(d["error_stage"][r]), error_kind=str(d["error_kind"][r]),
               extract_ms=float(d["extract_ms"][r]), read_ms=float(d["read_ms"][r]),
               **{c: float(d[c][r]) for c in CAMPOS_Q})
    if reg["ok"]:
        reg.update(iris=d["iris_codes"][r].copy(), mask=d["mask_codes"][r].copy(), shape=FORMA, version="v0.1")
    return reg


def _registro_da_variante(execucao: str, d: dict, r: int, ordem: int) -> dict:
    """Resultado fabricado de uma imagem-alvo: parte é recuperada, parte falha de novo, parte falha noutro nó."""
    reg = _registro_de_b(d, r)
    semente = int(hashlib.sha256(f"{execucao}:{d['image_ids'][r]}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(semente)
    recuperada = (ordem % 3 == 1) if execucao == "mc" else (ordem % 4 != 3)
    if recuperada:
        reg.update(ok=True, error="", error_type="", error_stage="", error_kind="", shape=FORMA, version="v0.1",
                   iris=rng.integers(0, 256, N_BYTES, dtype=np.uint8), mask=np.full(N_BYTES, 255, dtype=np.uint8),
                   extract_ms=12.5, **{c: 0.5 for c in CAMPOS_Q})
    elif execucao == "mc" and ordem % 3 == 2:
        reg.update(error_type="EyeOrientationEstimationError", error_stage="eye_orientation", error_kind="algoritmo",
                   error="EyeOrientationEstimationError: fabricada")
    elif execucao == "noqa":
        reg.update(error_type="PupilIrisPropertyEstimationError", error_stage="pupil_to_iris_property_estimation",
                   error_kind="algoritmo", error="PupilIrisPropertyEstimationError: fabricada")
    return reg


def lancador_fabricado(mundo: dict):
    """Substituto de ``lancar_extracao``: grava, no formato do trabalhador, o resultado fabricado de cada execução."""
    dados = mundo["dados"]
    linha = {b: {str(i): r for r, i in enumerate(d["image_ids"])} for b, d in dados.items()}

    def no_alvo(execucao: str, d: dict, r: int) -> bool:
        if execucao == "mc":
            return (not d["ok"][r]) and d["error_type"][r] == "VectorizationError"
        if execucao == "noqa":
            return (not d["ok"][r]) and d["error_kind"][r] == "validador"
        return False

    def lancar(ex, p, execucao, manifesto, pasta, workers):
        mundo.setdefault("lancadas", []).append(execucao)
        linhas = trab.ler_manifesto(manifesto)
        registros, diag = [], []
        ordem = {b: {r: n for n, r in enumerate(r for r in range(d["ok"].size) if no_alvo(execucao, d, r))}
                 for b, d in dados.items()}
        for item in linhas:
            b = item["image_id"].split("/")[0]
            d, r = dados[b], linha[b][item["image_id"]]
            reg = _registro_da_variante(execucao, d, r, ordem[b][r]) if no_alvo(execucao, d, r) else _registro_de_b(d, r)
            if item["image_id"] in mundo.get("adulterar", {}).get(execucao, ()):
                reg["error"] = reg["error"] + " (outra mensagem)" if not reg["ok"] else reg["error"]
                if reg["ok"]:
                    reg["iris"] = reg["iris"].copy()
                    reg["iris"][0] ^= 1
            if item["image_id"] in mundo.get("mudar_qualidade", {}).get(execucao, ()):
                reg["sharpness"] = reg["sharpness"] + 0.25
            registros.append(reg)
            if execucao == "pad":
                if d["ok"][r] or d["error_stage"][r] != "vectorization":
                    tipo = "normal"
                else:
                    tipo = ("globo", "iris", "pupila")[r % 3]
                if item["image_id"] in mundo.get("diagnostico_errado", ()):
                    tipo = "normal"
                diag.append(trab.diagnostico_da_mascara(item["image_id"], geometria_fabricada(tipo), filtro_padrao,
                                                        veredito_do_no, area))
        arrays = trab.OE.records_to_arrays(registros)
        meta = {"fingerprint": f"fp_{execucao}", "variante": execucao, "codigo_id": ex.codigo_id,
                "manifest_sha256": comum.sha256_arquivo(manifesto), "workers": int(workers),
                "quality_gates": execucao != "noqa", "wall_seconds_this_run": 1.0}
        arrays["meta"] = np.asarray(json.dumps(meta))
        pasta.mkdir(parents=True, exist_ok=True)
        (pasta / "extract.log").write_text(f"execução fabricada {execucao}\n", encoding="utf-8")
        (pasta / "failure_report.json").write_text("{}", encoding="utf-8")
        trab.OE.write_failures_csv(pasta / "failures.csv", arrays)
        if execucao == "pad":
            trab.gravar_diagnostico(pasta / "diagnostico.csv", diag)
        trab.OE.save_npz(pasta / "codes.npz", arrays)
        return 0

    return lancar


def _preparar(tmp_path, monkeypatch, **mundo_extra) -> dict:
    mundo = construir_projeto(tmp_path)
    mundo.update(mundo_extra)
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    monkeypatch.setattr(m, "informacao_do_trabalhador", _info_fabricada)
    monkeypatch.setattr(m, "lancar_extracao", lancador_fabricado(mundo))
    monkeypatch.setattr(m, "condicoes_da_maquina", lambda: {"carga_1min": 0.5, "troca_usada_mb": 10.0, "na_tomada": True})
    return mundo


def _rodar(mundo: dict, etapa: str, *extra: str, rasc: str = "rascunho") -> Path:
    pasta = mundo["tmp"] / rasc
    assert m.main(["--config", str(mundo["cfg"]), "--rascunho", str(pasta), "--etapa", etapa, *extra]) == 0
    return pasta / "openiris_variantes"


def _arquivos(raiz: Path) -> dict[str, str]:
    return {str(x.relative_to(raiz)): comum.sha256_arquivo(x) for x in sorted(raiz.rglob("*")) if x.is_file()}


def _ler(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def execucao_fabricada(tmp_path_factory):
    """``extrair`` e ``analisar`` em rascunho, com o trabalhador substituído (resultado compartilhado pelo módulo)."""
    tmp = tmp_path_factory.mktemp("c15")
    mp = pytest.MonkeyPatch()
    try:
        mundo = _preparar(tmp, mp, mudar_qualidade={})
        antes = _arquivos(mundo["raiz"])
        cfg = load_config(mundo["cfg"])
        # uma imagem de S com um campo de qualidade diferente: não muda o desfecho (definição 6)
        bases = {b: load_codes(layout.codes_path(cfg, b)) for b in mundo["dados"]}
        pasta = _rodar(mundo, "extrair")
        ext = m.ler_extracao(pasta / "artefatos" / "extracoes" / "pad" / "codes.npz")
        mundo["apos_extrair"] = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
        _rodar(mundo, "analisar")
        mundo.update(pasta=pasta, antes=antes, depois=_arquivos(mundo["raiz"]), bases=bases, ext_pad=ext, cfg_obj=cfg)
    finally:
        mp.undo()
    return mundo


# =============================================================================
# Ponta a ponta
# =============================================================================

def test_ponta_a_ponta_extrair_controles_condicoes_e_procedencia(execucao_fabricada):
    mundo = execucao_fabricada
    proc = mundo["apos_extrair"]
    assert proc["concluida"] is True and proc["oficial"] is False and proc["resumo"]["etapa"] == "extrair"
    assert mundo["lancadas"] == ["pad", "mc", "noqa"]                       # nessa ordem, uma invocação por execução
    assert proc["resumo"]["condicoes"]["determinismo_a"] and proc["resumo"]["condicoes"]["conferencia_diagnostico"]
    assert proc["resumo"]["execucoes"]["pad"]["n_imagens"] == mundo["n_pad"]
    assert all(c["ok"] for c in proc["controles_de_regressao"])
    nomes = {c["nome"].split(":")[0].split("(")[0].strip() for c in proc["controles_de_regressao"]}
    assert {"C1", "C2", "C3", "C4", "C5", "C6", "C15", "C16"} <= nomes and not nomes & {"C7", "C10", "C17"}
    # a liberação do autor entra na procedência com o SHA-256
    nota = mundo["p"]["pre_condicao"]["liberacao_do_autor_data_raw"]
    assert proc["entradas"][nota] == comum.sha256_arquivo(mundo["raiz"] / nota)
    copia = mundo["pasta"] / "artefatos" / "extracoes" / "PROCEDENCIA_extrair.json"
    assert json.loads(copia.read_text(encoding="utf-8"))["resumo"]["etapa"] == "extrair"
    # manifestos reduzidos: colunas do original, sem repetição, na ordem permutada
    pad = _ler(mundo["pasta"] / "artefatos" / "manifestos" / "pad.csv")
    assert list(pad[0]) == ["image_id", "dataset", "subject_id", "eye", "class_id", "rel_path", "width", "height",
                            "content_sha256"]
    assert len(pad) == mundo["n_pad"] == len({r["image_id"] for r in pad})
    assert [r["image_id"] for r in pad] != sorted(r["image_id"] for r in pad)
    assert list(mundo["ext_pad"]["image_ids"]) == [r["image_id"] for r in pad]


def test_ponta_a_ponta_analisar_controles_saidas_e_rotulos(execucao_fabricada):
    mundo = execucao_fabricada
    pasta = mundo["pasta"]
    proc = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is True and proc["resumo"]["etapa"] == "analisar"
    assert all(c["ok"] for c in proc["controles_de_regressao"])
    nomes = {c["nome"].split(":")[0].split("(")[0].strip() for c in proc["controles_de_regressao"]}
    assert {f"C{n}" for n in range(1, 18)} <= nomes, sorted(nomes)
    resumo = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["condicoes"] == {"determinismo_a": True, "determinismo_b": True, "conferencia_diagnostico": True,
                                   "extracoes_completas": True}
    assert resumo["desfecho_do_determinismo"] == "i" and resumo["numeros_de_bprime_calculados"] is True
    assert resumo["decisao_confirmatoria_inalterada"] is True and resumo["controles"]["n_reprovadas"] == 0
    for nome in mundo["p"]["saidas"]["resultados"]:
        assert (pasta / nome).is_file(), nome
    rotulo_extra = mundo["p"]["rotulo_adicional"]
    for arquivo in pasta.glob("*.csv"):
        linhas = _ler(arquivo)
        assert linhas, arquivo.name
        assert all(comum.ROTULO in r["rotulo"] and rotulo_extra in r["rotulo"] for r in linhas), arquivo.name
    texto = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert comum.ROTULO in texto and rotulo_extra in texto and m.FRASE_CAUSA in texto and m.FRASE_G1 in texto
    assert texto.count(m.FRASE_FINAL) >= 2 + 6 + 6 and m.FRASE_LAMP in texto and m.FRASE_MARGEM in texto
    assert "reproduziu bit a bit" in texto and "RASCUNHO" in texto
    # adendo 8: na leitura de pares em comum, o relatório diz o que o número rotulado B′ − B é (2 variantes x 3 bases)
    assert texto.count(m.NOTA_BPRIME_COMUM) == 6 and texto.count(m.LEGENDA_BPRIME_COMUM) == 1
    # artefatos: códigos fundidos e escores de B′ nos caminhos da especificação
    art = pasta / "artefatos"
    for sistema in ("openiris_noqa", "openiris_mc"):
        for b in ("thousand", "interval", "lamp"):
            assert (art / sistema / b / "codes.npz").is_file()
        assert (art / sistema / "fold0" / f"scores_{sistema}_thousand_test_fold0.npz").is_file()
        assert (art / sistema / f"scores_{sistema}_interval_all.npz").is_file()
        assert (art / sistema / f"scores_{sistema}_lamp_all.npz").is_file()


def test_ponta_a_ponta_nada_de_b_e_regravado_e_nada_sai_da_pasta_de_rascunho(execucao_fabricada):
    assert execucao_fabricada["antes"] == execucao_fabricada["depois"]


def test_ponta_a_ponta_fusao_recuperacao_e_alvos(execucao_fabricada):
    mundo = execucao_fabricada
    pasta, dados = mundo["pasta"], mundo["dados"]
    rec = {(r["sistema"], r["base"]): r for r in _ler(pasta / "recuperacao.csv")}
    alvos = _ler(pasta / "alvos.csv")
    for sistema, execucao in (("openiris_mc", "mc"), ("openiris_noqa", "noqa")):
        for b, d in dados.items():
            if execucao == "mc":
                alvo = (~d["ok"]) & (d["error_type"] == "VectorizationError")
                esperadas = [n for n in range(int(alvo.sum())) if n % 3 == 1]
            else:
                alvo = (~d["ok"]) & (d["error_kind"] == "validador")
                esperadas = [n for n in range(int(alvo.sum())) if n % 4 != 3]
            r = rec[(sistema, b)]
            assert int(r["n_alvo"]) == int(alvo.sum()) and int(r["n_recuperadas"]) == len(esperadas)
            assert int(r["falhas_bprime"]) == int((~d["ok"]).sum()) - len(esperadas)
            assert float(r["fte_bprime"]) == pytest.approx(int(r["falhas_bprime"]) / d["ok"].size, abs=0)
            novo = load_codes(pasta / "artefatos" / sistema / b / "codes.npz")
            origem = novo.extra["origem"].astype(str)
            assert np.array_equal(origem == "reextraida", alvo) and tuple(novo.code_shape) == FORMA
            fora = ~alvo
            assert np.array_equal(novo.iris_codes[fora], d["iris_codes"][fora])
            assert np.array_equal(novo.error.astype(str)[fora], d["error"][fora])
            assert novo.extra["sharpness"][fora].tobytes() == d["sharpness"][fora].tobytes()
            recuperadas = np.flatnonzero(alvo)[esperadas]
            assert novo.ok[recuperadas].all() and novo.iris_codes[recuperadas].any(axis=1).all()
            assert not novo.ok[np.setdiff1d(np.flatnonzero(alvo), recuperadas)].any()
            assert novo.meta["n_alvo"] == int(alvo.sum()) and novo.meta["n_recuperadas"] == len(esperadas)
            assert sum(1 for a in alvos if a["sistema"] == sistema and a["base"] == b) == int(alvo.sum())
    # motivos das que falham de novo no maior contorno: a mesma falha na vetorização ou outro nó
    motivos = [r for r in _ler(pasta / "recuperacao_motivos.csv") if r["sistema"] == "openiris_mc" and r["base"] == "thousand"]
    assert {(r["error_stage"], int(r["n_imagens"])) for r in motivos} == {("vectorization", 5), ("eye_orientation", 4)}
    # alvos.csv traz a classe parada do diagnóstico de pad e a mensagem com quebra de linha fica entre aspas
    um = [a for a in alvos if a["sistema"] == "openiris_mc" and a["base"] == "thousand"][0]
    assert um["classe_parada"] in ("globo", "iris", "pupila") and float(um["r_estrela"]) > 0.03
    por_razao = _ler(pasta / "recuperacao_por_razao.csv")
    assert sum(int(r["n_alvo"]) for r in por_razao) == 13 + 0 + 2
    quadro = [r for r in _ler(pasta / "recuperacao_por_quadro.csv") if r["sistema"] == "openiris_mc"]
    assert len(quadro) == 10 and sum(int(r["n_imagens"]) for r in quadro) == 160
    assert sum(int(r["falhas_b"]) for r in quadro) == 17 and sum(int(r["n_recuperadas"]) for r in quadro) == 4


def test_ponta_a_ponta_determinismo_e_diagnostico(execucao_fabricada):
    mundo = execucao_fabricada
    pasta = mundo["pasta"]
    det = _ler(pasta / "determinismo.csv")
    fora_do_alvo = [l for l in det if l["em_alvo"] == "0"]
    assert all(l["identica"] == "1" for l in fora_do_alvo)
    assert sum(1 for l in det if l["execucao"] == "pad") == mundo["n_pad"]
    resumo = {(r["execucao"], r["grupo"], r["base"]): r for r in _ler(pasta / "determinismo_resumo.csv")}
    assert int(resumo[("pad", "P", "todos")]["n_imagens"]) == N_PILOTO
    assert int(resumo[("pad", "F", "todos")]["n_imagens"]) == 17 + 6 + 13
    assert int(resumo[("mc", "S e F_alg (condição b)", "todos")]["n_diferentes"]) == 0
    contornos = _ler(pasta / "diagnostico_contornos.csv")
    assert len(contornos) == mundo["n_pad"]
    ve = [l for l in contornos if l["grupo"] == "VE"]
    assert len(ve) == 13 + 2 and all(l["classe_parada"] in ("globo", "iris", "pupila") for l in ve)
    assert all(l["classe_parada"] == "" for l in contornos if l["grupo"] != "VE")
    cont = _ler(pasta / "diagnostico_contagens.csv")
    parada = {(r["base"], r["categoria"]): int(r["n_imagens"]) for r in cont
              if r["tabela"] == "classe_parada" and r["grupo"] == "VE"}
    d = mundo["dados"]["thousand"]
    for k, classe in enumerate(("globo", "iris", "pupila")):
        esperado = sum(1 for r in np.flatnonzero(~d["ok"]) if d["error_stage"][r] == "vectorization" and r % 3 == k)
        assert parada[("thousand", classe)] == esperado
    assert sum(v for (b, _), v in parada.items() if b == "thousand") == 13
    comb = {r["categoria"]: int(r["n_imagens"]) for r in cont
            if r["tabela"] == "combinacao" and r["grupo"] == "com_template" and r["base"] == "lamp"}
    assert comb["nenhuma"] == 8 and sum(comb.values()) == 8          # a amostra S do Lamp, com um polígono por classe
    razoes = [r for r in _ler(pasta / "diagnostico_razoes.csv") if r["base"] == "thousand" and r["grupo"] == "VE"]
    assert sum(int(r["n_imagens"]) for r in razoes) == 13
    for r in razoes:
        valores = [float(l[f"razao21_{r['classe']}"]) for l in ve if l["base"] == "thousand" and l[f"razao21_{r['classe']}"]]
        if valores:
            assert float(r["mediana"]) == pytest.approx(float(np.percentile(valores, 50)))
    por_quadro = _ler(pasta / "diagnostico_por_quadro.csv")
    assert sum(int(r["n_imagens"]) for r in por_quadro) == 13


def test_ponta_a_ponta_escores_metricas_e_bootstrap_contra_contas_diretas(execucao_fabricada):
    mundo = execucao_fabricada
    pasta, cfg = mundo["pasta"], mundo["cfg_obj"]
    params = hamming.MatcherParams.from_mapping(matcher_settings(cfg))
    metricas = _ler(pasta / "metricas.csv")
    boot = _ler(pasta / "bootstrap.csv")
    for sistema in ("openiris_mc", "openiris_noqa"):
        for nome, k in (("thousand_test_fold1", 1), ("lamp_all", 0)):
            base = layout.pairset_dataset(nome)
            pares = layout.load_pairs(cfg, nome)
            d = mundo["dados"][base]
            caminho = (pasta / "artefatos" / sistema / f"fold{k}" / f"scores_{sistema}_{nome}.npz" if base == "thousand"
                       else pasta / "artefatos" / sistema / f"scores_{sistema}_{nome}.npz")
            score_v, meta = common.load_scores(caminho)
            assert meta["system"] == sistema and meta["pairset"] == nome and meta["probe"] == "idx_a"
            score_b, _ = common.load_scores(layout.scores_path(cfg, k, "openiris", nome))
            novo = load_codes(pasta / "artefatos" / sistema / base / "codes.npz")
            linhas = pares.align(novo.image_ids)
            # a conta direta: o casador do projeto em TODOS os pares do codes.npz de B′
            direto = hamming.score_pairs(novo.iris_codes, novo.mask_codes, novo.ok, novo.code_shape, linhas[pares.idx_a],
                                         linhas[pares.idx_b], params=params, chunk=int(baseline_setting(cfg, "score_chunk")),
                                         threads=1, progress=None, block=int(baseline_setting(cfg, "score_block")))
            assert m.iguais_com_nan(score_v, direto) == 0
            alvo = ((~d["ok"]) & (d["error_type"] == "VectorizationError") if sistema == "openiris_mc"
                    else (~d["ok"]) & (d["error_kind"] == "validador"))
            afetado = alvo[linhas[pares.idx_a]] | alvo[linhas[pares.idx_b]]
            assert afetado.any() and m.iguais_bit_a_bit(score_v[~afetado], score_b[~afetado])
            assert np.isnan(score_b[afetado]).all() and int(meta["n_pares_afetados"]) == int(afetado.sum())
            assert int(np.sum(~np.isnan(score_v))) > int(np.sum(~np.isnan(score_b)))        # B′ compara mais pares
            # métricas das três leituras
            score_a, _ = common.load_scores(layout.scores_path(cfg, k, "cnn", nome))
            ev = common.evaluate_scores(score_v, pares.label, (0.01, 0.001))
            sel = {(r["leitura"], r["metric"]): r for r in metricas
                   if r["sistema"] == sistema and r["pairset"] == nome and int(r["fold"]) == k}
            for leitura, politica in (("reject", "reject"), ("omit", "omit"), ("comum", "omit")):
                for met in ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001"):
                    assert float(sel[(leitura, met)]["value"]) == common.metric_value(ev, politica, met)
            assert float(sel[("reject", "eer")]["parcela_fnmr_impossivel"]) == pytest.approx(
                impossible_comparison_share(ev, "reject")["share_of_fnmr"], abs=0)
            assert sel[("comum", "eer")]["parcela_fnmr_impossivel"] == "" and sel[("reject", "eer")]["cruzamento"] in ("true", "false")
            # A nos pares em comum com B′: só os pares em que os dois têm escore
            falta = np.isnan(score_a) | np.isnan(score_v)
            ev_a = common.evaluate_scores(np.where(falta, np.nan, score_a), pares.label, (0.01, 0.001), ("omit",))
            a_comum = [r for r in metricas if r["sistema"] == "cnn" and r["sistema_b"] == sistema and r["pairset"] == nome
                       and int(r["fold"]) == k and r["leitura"] == "comum" and r["metric"] == "eer"]
            assert len(a_comum) == 1 and float(a_comum[0]["value"]) == common.metric_value(ev_a, "omit", "eer")
            # bootstrap pareado com a semente e as multiplicidades do E1
            p = mundo["p"]["metricas"]
            sementes = bootstrap.repetition_seeds(20261215, 5)
            kw = dict(metrics=("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001"), n_boot=int(p["n_boot"]), ci_level=0.95,
                      n_subjects=len(pares.subjects))
            if base == "thousand":
                semente, mult, analise = sementes[k], None, "independent"
            else:
                semente, analise = sementes[4], "joint"
                uniao = np.unique(np.asarray(pares.subjects).astype(str))
                mult = bootstrap.draw_multiplicities(uniao.size, int(p["n_boot"]), semente)[
                    :, np.searchsorted(uniao, np.asarray(pares.subjects).astype(str))]
            res = bootstrap.paired_bootstrap(score_a, score_v, pares.label, pares.subj_a, pares.subj_b, seed=semente,
                                             nan_policy="reject", multiplicities=mult, **kw)
            linha = [r for r in boot if r["sistema_b"] == sistema and r["scope"] == f"fold{k}" and r["dataset"] == base
                     and r["analysis"] == analise and r["group"] == "diff" and r["metric"] == "eer"]
            assert len(linha) == 1 and int(float(linha[0]["bootstrap_seed"])) == semente
            assert float(linha[0]["estimate"]) == res.diff["eer"].estimate
            assert float(linha[0]["ci_low"]) == res.diff["eer"].ci_low and float(linha[0]["ci_high"]) == res.diff["eer"].ci_high
            # B′ − B = (A − B) − (A − B′), só a estimativa pontual
            ref = [r for r in boot if r["sistema_b"] == "openiris" and r["scope"] == f"fold{k}" and r["dataset"] == base
                   and r["analysis"] == analise and r["group"] == "diff" and r["metric"] == "eer"][0]
            delta = [r for r in boot if r["sistema_b"] == sistema and r["scope"] == f"fold{k}" and r["dataset"] == base
                     and r["analysis"] == analise and r["group"] == "bprime_menos_b" and r["metric"] == "eer"][0]
            assert float(delta["estimate"]) == float(ref["estimate"]) - float(linha[0]["estimate"]) and delta["ci_low"] == ""
    # o agregado do Thousand é a média das diferenças dos folds; a leitura comum do Interval usa o nome novo
    ag = [r for r in boot if r["sistema_b"] == "openiris_mc" and r["scope"] == "aggregate" and r["dataset"] == "thousand"
          and r["analysis"] == "independent" and r["group"] == "diff" and r["metric"] == "eer"][0]
    folds = [float(r["estimate"]) for r in boot if r["sistema_b"] == "openiris_mc" and r["scope"] in ("fold0", "fold1")
             and r["dataset"] == "thousand" and r["analysis"] == "independent" and r["group"] == "diff" and r["metric"] == "eer"]
    assert float(ag["estimate"]) == pytest.approx(float(np.mean(folds)), abs=1e-15)
    assert any(r["analysis"] == "joint_common" and r["leitura"] == "comum" for r in boot)
    # as linhas de B em metricas.csv são as publicadas (C7), e as de B′ no Interval sem alvo são as de B (C13)
    assert int(mundo["p"]["sistemas"]["openiris_mc"]["n_alvo_esperado"]["interval"]) == 0
    b_int = {(r["leitura"], r["metric"], r["fold"]): r["value"] for r in metricas
             if r["sistema"] == "openiris" and r["pairset"] == "interval_all"}
    mc_int = {(r["leitura"], r["metric"], r["fold"]): r["value"] for r in metricas
              if r["sistema"] == "openiris_mc" and r["pairset"] == "interval_all"}
    assert b_int == mc_int and len(b_int) == 3 * 3 * 2
    falhas = {(r["sistema"], r["pairset"], r["fold"]): r for r in _ler(pasta / "falhas_por_conjunto.csv")}
    assert int(falhas[("openiris_mc", "lamp_all", "0")]["n_images_without_template"]) == 13 - 1
    assert falhas[("openiris_mc", "lamp_all", "0")] == {**falhas[("openiris_mc", "lamp_all", "1")], "fold": "0"}


def test_ponta_a_ponta_pares_recuperados_contra_contas_diretas(execucao_fabricada):
    mundo = execucao_fabricada
    pasta, cfg = mundo["pasta"], mundo["cfg_obj"]
    linhas = _ler(pasta / "pares_recuperados.csv")
    nome, sistema, k = "thousand_test_fold0", "openiris_mc", 0
    pares = layout.load_pairs(cfg, nome)
    score_b, _ = common.load_scores(layout.scores_path(cfg, k, "openiris", nome))
    score_a, _ = common.load_scores(layout.scores_path(cfg, k, "cnn", nome))
    score_v, _ = common.load_scores(pasta / "artefatos" / sistema / "fold0" / f"scores_{sistema}_{nome}.npz")
    genuino = pares.label == 1
    g1 = genuino & np.isnan(score_b) & ~np.isnan(score_v)
    g0 = genuino & ~np.isnan(score_b)
    ev = common.evaluate_scores(score_v, pares.label, (0.01, 0.001))
    limiar = ev["policies"]["omit"]["threshold"]                      # curva omit de B′: só os pares que ele compara
    sel = {(r["sistema_avaliado"], r["ponto"], r["estrato"]): r for r in linhas
           if r["sistema_b"] == sistema and r["pairset"] == nome and r["fold"] == "0"}
    r1, r0 = sel[(sistema, "eer", "G1")], sel[(sistema, "eer", "G0")]
    assert int(r1["n_pares"]) == int(g1.sum()) > 0 and int(r0["n_pares"]) == int(g0.sum())
    assert float(r1["limiar"]) == limiar and r1["curva_do_limiar"] == "omit"
    assert int(r1["n_erros"]) == int(np.sum(score_v[g1] < limiar)) and int(r0["n_erros"]) == int(np.sum(score_v[g0] < limiar))
    individuo, olho, _ = comum.sujeito_e_olho(pares.image_ids.astype(str))
    classes = {f"{individuo[i]}/{olho[i]}" for i in np.concatenate([pares.idx_a[g1], pares.idx_b[g1]])}
    assert int(r1["n_olhos"]) == len(classes) and int(r1["n_individuos"]) == len({c.split("/")[0] for c in classes})
    assert (sistema, "eer", "G2") not in sel                         # B′ é relatado em G0, G1, I0 e I1
    # A nos seis estratos, no limiar da própria curva
    ev_a = common.evaluate_scores(score_a, pares.label, (0.01, 0.001))
    lim_a = [q for q in ev_a["policies"]["reject"]["fnmr_at_fmr"] if q["fmr_target"] == 0.001][0]["threshold"]
    g2 = genuino & np.isnan(score_v)
    a2 = sel[("cnn", "fmr=0.001", "G2")]
    assert int(a2["n_pares"]) == int(g2.sum()) and int(a2["n_erros"]) == int(np.sum(score_a[g2] < lim_a))
    assert a2["curva_do_limiar"] == "propria" and {e for (s, _, e) in sel if s == "cnn"} == {"G0", "G1", "G2", "I0", "I1", "I2"}
    # agregação: soma dos folds no Thousand; no Lamp, B′ uma vez e A pela média das taxas dos folds
    soma = [r for r in linhas if r["sistema_b"] == sistema and r["fold"] == "todos" and r["pairset"] == "thousand_test"
            and r["sistema_avaliado"] == sistema and r["ponto"] == "eer" and r["estrato"] == "G1"][0]
    partes = [r for r in linhas if r["sistema_b"] == sistema and r["fold"] in ("0", "1") and r["pairset"].startswith("thousand")
              and r["sistema_avaliado"] == sistema and r["ponto"] == "eer" and r["estrato"] == "G1"]
    assert int(soma["n_pares"]) == sum(int(r["n_pares"]) for r in partes) and int(soma["n_erros"]) == sum(int(r["n_erros"]) for r in partes)
    lamp_v = [r for r in linhas if r["sistema_b"] == "openiris_noqa" and r["pairset"] == "lamp_all"
              and r["sistema_avaliado"] == "openiris_noqa" and r["ponto"] == "eer" and r["estrato"] == "G1"]
    assert [r["fold"] for r in lamp_v] == ["todos"]
    lamp_a = {r["fold"]: r for r in linhas if r["sistema_b"] == "openiris_noqa" and r["pairset"] == "lamp_all"
              and r["sistema_avaliado"] == "cnn" and r["ponto"] == "eer" and r["estrato"] == "G1"}
    assert set(lamp_a) == {"0", "1", "media"}
    assert float(lamp_a["media"]["taxa"]) == pytest.approx((float(lamp_a["0"]["taxa"]) + float(lamp_a["1"]["taxa"])) / 2)


def test_etapa_controles_nao_sobrescreve_a_procedencia_do_bloco(execucao_fabricada, monkeypatch):
    mundo = execucao_fabricada
    monkeypatch.setenv("IRISAUTH_DEBUG", "1")
    monkeypatch.setattr(m, "informacao_do_trabalhador", _info_fabricada)
    monkeypatch.setattr(m, "lancar_extracao", lambda *a, **k: pytest.fail("a etapa controles não lança a extração"))
    antes = (mundo["pasta"] / "PROCEDENCIA.json").read_bytes()
    _rodar(mundo, "controles")
    assert (mundo["pasta"] / "PROCEDENCIA.json").read_bytes() == antes
    proc = json.loads((mundo["pasta"] / "artefatos" / "controles" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    nomes = {c["nome"].split(":")[0].split("(")[0].strip() for c in proc["controles_de_regressao"]}
    assert proc["concluida"] and {f"C{n}" for n in (*range(1, 12), 15, 16, 17)} <= nomes
    assert not nomes & {"C12", "C13", "C14"}                          # a etapa controles roda C1 a C11 e C15 a C17


def test_divergencia_fora_do_piloto_para_antes_de_mc_e_nao_calcula_bprime(tmp_path, monkeypatch):
    mundo = _preparar(tmp_path, monkeypatch)
    alvo = str(mundo["dados"]["interval"]["image_ids"][4])            # falha de algoritmo do Interval, fora de P
    mundo["adulterar"] = {"pad": {alvo}}
    pasta = _rodar(mundo, "extrair")
    assert mundo["lancadas"] == ["pad"]                                # mc e noqa não rodam
    proc = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["resumo"]["condicoes"]["determinismo_a"] is False
    assert proc["resumo"]["condicoes"]["divergentes_a"] == [f"pad:{alvo}"]
    _rodar(mundo, "analisar")
    resumo = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["desfecho_do_determinismo"] == "iii" and resumo["numeros_de_bprime_calculados"] is False
    assert (pasta / "determinismo.csv").is_file() and (pasta / "diagnostico_contornos.csv").is_file()
    for nome in ("metricas.csv", "bootstrap.csv", "recuperacao.csv", "alvos.csv", "pares_recuperados.csv"):
        assert not (pasta / nome).exists(), nome
    assert not (pasta / "artefatos" / "openiris_mc").exists() and not (pasta / "artefatos" / "openiris_noqa").exists()
    texto = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert "1 imagem difere;" in texto and "as tabelas de B′ não foram calculadas" in texto
    assert m.FRASE_FINAL not in texto


def test_divergencia_so_no_piloto_nao_bloqueia_e_vira_o_desfecho_ii(tmp_path, monkeypatch):
    mundo = _preparar(tmp_path, monkeypatch)
    no_piloto = str(mundo["dados"]["thousand"]["image_ids"][5])       # imagem com template dentro do bloco do piloto
    em_s = None
    mundo["adulterar"] = {"pad": {no_piloto}}
    pasta = _rodar(mundo, "extrair")
    assert mundo["lancadas"] == ["pad", "mc", "noqa"]
    _rodar(mundo, "analisar", "--folds", "0")
    resumo = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["desfecho_do_determinismo"] == "ii" and resumo["bloco_do_piloto_identico"] is False
    assert resumo["numeros_de_bprime_calculados"] is True and resumo["folds"] == [0] and resumo["folds_completos"] is False
    assert any("C10 no agregado" in t for t in resumo["controles"]["controles_nao_conferidos"])
    texto = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert f"1 das {N_PILOTO} imagens do bloco do piloto diferem" in texto and "VAL-11" in texto
    assert "linhas 5 a 7 da versão lida" in texto and em_s is None


def test_conferencia_do_diagnostico_reprovada_para_antes_de_mc(tmp_path, monkeypatch):
    mundo = _preparar(tmp_path, monkeypatch)
    mundo["diagnostico_errado"] = {str(mundo["dados"]["thousand"]["image_ids"][26])}   # VectorizationError de B
    pasta = _rodar(mundo, "extrair")
    assert mundo["lancadas"] == ["pad"]
    cond = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))["resumo"]["condicoes"]
    assert cond["determinismo_a"] is True and cond["conferencia_diagnostico"] is False
    assert len(cond["violacoes_do_diagnostico"]) == 2


def test_rascunho_reduzido_roda_o_caminho_inteiro_em_poucas_imagens(tmp_path, monkeypatch):
    mundo = _preparar(tmp_path, monkeypatch)
    pasta = _rodar(mundo, "extrair", "--rascunho-por-grupo", "1", "--workers", "1")
    proc = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    n = {e: v["n_imagens"] for e, v in proc["resumo"]["execucoes"].items()}
    assert n["mc"] == 3 and n["noqa"] == 3 and n["pad"] <= 6 and sum(n.values()) <= 12
    assert proc["resumo"]["rascunho_por_grupo"] == 1 and proc["resumo"]["workers"] == 1
    _rodar(mundo, "analisar", "--folds", "0")
    resumo = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["rascunho_por_grupo"] == 1 and resumo["numeros_de_bprime_calculados"] is True
    rec = {(r["sistema"], r["base"]): r for r in _ler(pasta / "recuperacao.csv")}
    assert int(rec[("openiris_mc", "thousand")]["n_alvo"]) == 1 and int(rec[("openiris_noqa", "thousand")]["n_alvo"]) == 1
    assert "Rascunho reduzido" in (pasta / "relatorio.md").read_text(encoding="utf-8")


def test_recusas_opcoes_de_rascunho_liberacao_e_controle_que_diverge(tmp_path, monkeypatch):
    mundo = _preparar(tmp_path, monkeypatch)
    cfg = str(mundo["cfg"])
    for extra in (["--workers", "1"], ["--rascunho-por-grupo", "2"], ["--rascunho-sem-espera-de-carga"], ["--folds", "0"]):
        with pytest.raises(comum.ErroComplementar, match="só valem"):
            m.main(["--config", cfg, "--etapa", "extrair", *extra])
    with pytest.raises(comum.ErroComplementar, match="etapa extrair"):
        m.main(["--config", cfg, "--rascunho", str(tmp_path / "r0"), "--etapa", "analisar", "--workers", "1"])
    with pytest.raises(comum.ErroComplementar, match="rode --etapa extrair antes"):
        m.main(["--config", cfg, "--rascunho", str(tmp_path / "r1"), "--etapa", "analisar"])
    # sem a nota de liberação do autor, extrair recusa rodar e o trabalhador não é lançado
    seccao = yaml.safe_load((mundo["raiz"] / "configs" / "complementar.yaml").read_text(encoding="utf-8"))
    original = json.loads(json.dumps(seccao))
    seccao["openiris_variantes"]["pre_condicao"]["liberacao_do_autor_data_raw"] = None
    (mundo["raiz"] / "configs" / "complementar.yaml").write_text(yaml.safe_dump(seccao, allow_unicode=True), encoding="utf-8")
    with pytest.raises(comum.ErroComplementar, match="liberação escrita do autor"):
        m.main(["--config", cfg, "--rascunho", str(tmp_path / "r2"), "--etapa", "extrair"])
    assert "lancadas" not in mundo
    (mundo["raiz"] / "configs" / "complementar.yaml").write_text(yaml.safe_dump(original, allow_unicode=True), encoding="utf-8")
    # um número publicado que não se reproduz para a execução antes de qualquer extração
    publicado = mundo["raiz"] / "results" / "full" / "baseline" / "falhas_openiris.csv"
    linhas = _ler(publicado)
    linhas[0]["count"] = str(int(linhas[0]["count"]) + 1)
    _csv(publicado, linhas, list(linhas[0]))
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="C1"):
        m.main(["--config", cfg, "--rascunho", str(tmp_path / "r3"), "--etapa", "extrair"])
    assert "lancadas" not in mundo


def test_execucao_que_para_nao_e_dada_como_concluida(tmp_path, monkeypatch):
    mundo = _preparar(tmp_path, monkeypatch)
    monkeypatch.setattr(m, "lancar_extracao", lambda *a, **k: 5)
    with pytest.raises(comum.ErroComplementar, match="terminou com código 5"):
        m.main(["--config", str(mundo["cfg"]), "--rascunho", str(tmp_path / "r"), "--etapa", "extrair"])
    proc = json.loads((tmp_path / "r" / "openiris_variantes" / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is False and "pad" in proc["resumo"]["erro"]


def test_execucao_oficial_grava_so_nas_duas_pastas_do_bloco_e_nao_refaz_a_extracao(tmp_path, monkeypatch):
    """Sem ``--rascunho`` (o perfil fabricado não é o completo, por isso não exige cópia congelada)."""
    mundo = _preparar(tmp_path, monkeypatch)
    raiz, cfg = mundo["raiz"], str(mundo["cfg"])
    antes = _arquivos(raiz)
    assert m.main(["--config", cfg, "--etapa", "extrair"]) == 0
    assert m.main(["--config", cfg, "--etapa", "analisar"]) == 0
    resultados = raiz / "results" / "full" / "complementar" / "openiris_variantes"
    artefatos = raiz / "artifacts" / "full" / "complementar" / "openiris_variantes"
    proc = json.loads((resultados / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["oficial"] is True and proc["concluida"] is True and proc["resumo"]["etapa"] == "analisar"
    assert proc["resumo"]["rascunho_por_grupo"] is None and all(c["ok"] for c in proc["controles_de_regressao"])
    assert any(c["nome"].startswith("procedência de extrair oficial") for c in proc["controles_de_regressao"])
    # entradas da análise: a cópia da procedência da extração, os manifestos, os codes.npz, o diagnóstico e os logs
    entradas = set(proc["entradas"])
    base = "artifacts/full/complementar/openiris_variantes"
    assert {f"{base}/extracoes/PROCEDENCIA_extrair.json", f"{base}/extracoes/pad/diagnostico.csv",
            *[f"{base}/manifestos/{e}.csv" for e in ("pad", "mc", "noqa")],
            *[f"{base}/extracoes/{e}/codes.npz" for e in ("pad", "mc", "noqa")],
            *[f"{base}/extracoes/{e}/extract.log" for e in ("pad", "mc", "noqa")]} <= entradas
    for nome in mundo["p"]["saidas"]["resultados"]:
        assert (resultados / nome).is_file(), nome
    assert (artefatos / "openiris_mc" / "lamp" / "codes.npz").is_file()
    # nada fora das duas pastas do bloco muda (PERFIL.json é o marcador de perfil da pasta complementar)
    depois = _arquivos(raiz)
    novos = set(depois) - set(antes)
    permitidos = ("results/full/complementar/openiris_variantes/", "artifacts/full/complementar/openiris_variantes/")
    assert all(n.startswith(permitidos) or n == "results/full/complementar/PERFIL.json" for n in novos), sorted(novos)[:5]
    assert all(depois[k] == v for k, v in antes.items())
    # a etapa controles não sobrescreve a procedência da análise; uma nova extração sobre a análise é recusada
    analise = (resultados / "PROCEDENCIA.json").read_bytes()
    assert m.main(["--config", cfg, "--etapa", "controles"]) == 0
    assert (resultados / "PROCEDENCIA.json").read_bytes() == analise
    assert (artefatos / "controles" / "PROCEDENCIA.json").is_file()
    lancadas = list(mundo["lancadas"])
    with pytest.raises(comum.ErroComplementar, match="já tem a procedência da etapa analisar"):
        m.main(["--config", cfg, "--etapa", "extrair"])
    assert mundo["lancadas"] == lancadas
