"""Bloco X07 da extensão de 20/11/2026: etapas, travas, controles, regras, leituras, frases e trabalhador
[EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md``. Tudo aqui roda num projeto
FABRICADO em pasta temporária: 20 indivíduos no Thousand (quatro por fold), 4 no Interval e 4 no Lamp, dois olhos e três
imagens por olho; imagens PNG de 4×4 pixels fabricadas aqui (não são do CASIA); escores de A fabricados; códigos do
open-iris fabricados e pontuados pelo casador do projeto; código "de terceiros" de mentira com SHA-256 calculado aqui; e
um trabalhador de mentira que roda as funções do trabalhador do projeto (``x07_cvrl_trabalhador``) com classes falsas
no lugar das do CVRL. Os arquivos "publicados" do E1 e dos blocos C03 e C06 são gerados com as funções do próprio E1 e
dos blocos complementares, sem o módulo do X07. Nenhum dado real é lido e nenhum número daqui é resultado.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from irisauth.config import Config
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.a1 import x07_casador_hdbif as cas
from irisauth.experiments.a1 import x07_comparadores as x07
from irisauth.experiments.a1 import x07_cvrl_trabalhador as trab
from irisauth.experiments.complementar import comum, e1_uso, validacao_b
from irisauth.metrics import biometric
from irisauth.metrics.bootstrap import (
    Estimate,
    aggregate_repetitions,
    draw_multiplicities,
    fold_bootstrap_seeds,
    paired_bootstrap,
    repetition_seeds,
)

REPO = Path(__file__).resolve().parents[1]
N_BOOT = 30
N_IMG = 3
SEMENTE = 20261215
SUJ_THOUSAND = [f"{i:03d}" for i in range(20)]
SUJ_OUTRAS = [f"{i:03d}" for i in range(1, 5)]
PREFIXO = {"thousand": "S5", "interval": "S1", "lamp": "S2"}
PASTA = {"thousand": "CASIA-Iris-Thousand", "interval": "CASIA-Iris-Interval", "lamp": "CASIA-Iris-Lamp"}
CODIGO_BASE = {"thousand": 1, "interval": 2, "lamp": 3}
CODE_SHAPE = (2, 16, 1, 2)


# ============================================================================
# Distância ingênua do HDBIF (a mesma do teste do casador) e classes falsas do CVRL
# ============================================================================

def ingenua(code1, code2, mask1, mask2):
    m1 = mask1[8:-8, :] > 127.5
    m2 = mask2[8:-8, :] > 127.5

    def d_s(s):
        e = np.logical_and(m1, np.roll(m2, s, axis=1))
        n = int(e.sum())
        if n == 0:
            return float("inf")
        return int((np.logical_xor(code1, np.roll(code2, s, axis=2)) & e[None]).sum()) / (n * 5)

    pares = [d_s(s) for s in range(-16, 17, 2)]
    i = int(np.argmin(np.array(pares)))
    s = i * 2 - 16
    if pares[i] == float("inf"):
        return float("inf"), -1.0
    esq, dir_ = d_s(s - 1), d_s(s + 1)
    d = min(pares[i], esq, dir_)
    return d, float(s - 1 if d == esq else (s + 1 if d == dir_ else s))


# Geometria especial por (base, classe, imagem): exercita as regras R-H e R-A.
ESPECIAIS_H = {
    (1, 0, 0): ("geometria", (320.0, 240.0, 10.0), (322.0, 241.0, 120.0)),   # pupila_pequena
    (1, 3, 1): ("excecao", None, None),                                       # excecao
    (1, 5, 2): ("mascara", (320.0, 240.0, 40.0), (322.0, 241.0, 120.0)),     # mascara_pequena
    (1, 6, 0): ("geometria", (320.0, 240.0, 93.6), (322.0, 241.0, 120.0)),   # α = 0,78: razao_fora só na R-H
    (3, 2, 2): ("geometria", (320.0, 240.0, 40.0), (322.0, 241.0, 16.0)),    # iris_pequena
}
ESPECIAIS_A = {
    (1, 1, 0): ((320.0, 240.0, 40.0), (322.0, 241.0, 10.0)),     # iris_pequena
    (1, 2, 1): ((320.0, 240.0, 40.0), (420.0, 241.0, 120.0)),    # centros_distantes
    (2, 0, 0): ((320.0, 240.0, 11.0), (322.0, 241.0, 120.0)),    # pupila_pequena
}


def _ident(im):
    a = np.array(im)
    return int(a[0, 2]), int(a[0, 0]), int(a[0, 1])  # base, classe, imagem


def _bits_classe(b, cls, k, forma, ruido):
    base = np.random.default_rng(1000 * b + cls).random(forma) < 0.5
    flip = np.random.default_rng(100000 * b + 100 * cls + k).random(forma) < ruido
    return base ^ flip


class RecHDBIF:
    """Classe falsa no lugar de ``irisRecognition`` do HDBIF: mesmas assinaturas, conteúdo fabricado."""

    def __init__(self, cair_em=None):
        self.cair_em = cair_em

    def fix_image(self, im):
        return im

    def segment_and_circApprox(self, im):
        ide = _ident(im)
        tipo, p, i = ESPECIAIS_H.get(ide, ("normal", (320.0, 240.0, 40.0), (322.0, 241.0, 120.0)))
        if tipo == "excecao":
            raise RuntimeError("falha simulada na segmentação")
        mask = np.zeros((480, 640), dtype=np.uint8)
        mask[100:300, 100:400] = 255
        return mask, np.array(p), np.array(i)

    def cartToPol_torch(self, im, mask, p, i):
        b, cls, k = _ident(im)
        polar = np.zeros((64, 512), dtype=np.uint8)
        polar[0, :3] = (cls, k, b)
        mp = np.full((64, 512), 255, dtype=np.uint8)
        mp[:, :40] = 0
        if ESPECIAIS_H.get((b, cls, k), ("",))[0] == "mascara":
            mp[:, :] = 0
            mp[:3, :] = 255
        return polar, mp

    def extractCode(self, polar):
        cls, k, b = (int(v) for v in polar[0, :3])
        return [_bits_classe(b, cls, k, (5, 48, 512), 0.12)]

    def matchCodesEfficient(self, c1, c2, m1, m2):
        return ingenua(c1[0], c2[0], m1, m2)


class RecArcIris:
    """Classe falsa no lugar de ``irisRecognition`` do ArcIris; ``checkQuality`` é a mesma regra do original."""

    min_pr, min_ir = 12, 16

    def fix_image(self, im):
        return im

    def circApprox(self, im):
        ide = _ident(im)
        p, i = ESPECIAIS_A.get(ide, ((320.0, 240.0, 40.0), (322.0, 241.0, 120.0)))
        self._ult = ide
        return np.array(p), np.array(i)

    def checkQuality(self, pxyr, ixyr):
        px, py, pr = pxyr
        ix, iy, ir = ixyr
        raios = pr >= self.min_pr and ir >= self.min_ir
        return bool(raios and 0.1 <= pr / ir <= 0.8 and math.hypot(px - ix, py - iy) / ir <= 0.5)

    def cartToPol_torch(self, im, p, i):
        b, cls, k = _ident(im)
        polar = np.zeros((64, 512), dtype=np.uint8)
        polar[0, :3] = (cls, k, b)
        return polar

    def extractVector(self, polar):
        cls, k, b = (int(v) for v in polar[0, :3])
        base = np.random.default_rng(1000 * b + cls).standard_normal(512)
        ruido = np.random.default_rng(100000 * b + 100 * cls + k).standard_normal(512)
        return (base + 0.6 * ruido).astype(np.float32)

    def matchVectors(self, v1, v2):
        return math.acos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))


class Queda(BaseException):
    """Queda simulada do processo do trabalhador (não é capturada como exceção de imagem)."""


class ProcessadorQueCai:
    def __init__(self, interno, linhas_que_caem, manifesto):
        self.interno = interno
        self.metodo = interno.metodo
        self.cair = set(linhas_que_caem)
        self.por_bytes = {}
        self.manifesto = manifesto

    def processar(self, dados):
        h = hashlib.sha256(dados).hexdigest()
        for i in self.cair:
            if self.manifesto[i]["content_sha256"] == h:
                raise Queda()
        return self.interno.processar(dados)


def resposta_de_instalacao(params, metodo, angulo=0.001):
    lock = x07.ler_lock(Path(params["ambiente"]["lock"]))
    sint = {"imagens": {}}
    for k in ("1", "2", "3"):
        item = {"pupil_xyr": [320.0, 240.0, 40.0 + int(k)], "iris_xyr": [322.0, 241.0, 120.0]}
        if metodo == "hdbif":
            item.update(forma_codigo=[5, 48, 512], forma_mascara_polar=[64, 512])
        else:
            item.update(angulo_rad=angulo, motivo="", forma_vetor=[512])
        sint["imagens"][k] = item
    if metodo == "hdbif":
        sint["distancias"] = {"1-2": {"distancia": 0.47, "deslocamento": 8.0}, "1-3": {"distancia": 0.46,
                              "deslocamento": 17.0}, "2-3": {"distancia": 0.38, "deslocamento": 1.0}}
    return {"ok": True, "versoes": dict(lock), "sandbox": {"rede": "PermissionError errno 1",
            "escrita_fora": "PermissionError errno 1", "leitura_negada": "PermissionError errno 1",
            "escrita_permitida": "gravou", "ok": True},
            "carga": {"torch_load": [{"arquivo": "x.pth", "weights_only_pedido": None, "weights_only_usado": True}],
                      "modulos_depois_da_carga": ["modules", "modules.irisRecognition", "modules.network"]},
            "cfg_lida": dict(params["configuracao_esperada"][metodo]), "sinteticas": sint, "memoria_max_bytes": 1,
            "pesos_inspecao": [], "importacao": {}, "pasta_do_metodo": {"ok": True}}


class Lancador:
    """Trabalhador de mentira: roda as funções do trabalhador do projeto, no mesmo processo, com as classes falsas."""

    def __init__(self, params, cair=None, angulo=0.001):
        self.params = params
        self.cair = dict(cair or {})   # (metodo, base) -> linhas do manifesto que derrubam o processo
        self.angulo = angulo
        self.chamadas = []

    def __call__(self, ex, pedido, log_path):
        modo, metodo = pedido["modo"], pedido["metodo"]
        self.chamadas.append((modo, metodo, pedido.get("base")))
        saida = Path(pedido["saida"])
        saida.mkdir(parents=True, exist_ok=True)
        assert comum._dentro(saida, ex.dir_artefatos), "o trabalhador só grava na pasta de artefatos do bloco"
        if modo == "instalacao":
            r = resposta_de_instalacao(self.params, metodo, self.angulo)
            trab.gravar_json(saida / "resposta.json", r)
            return 0, r
        rec = RecHDBIF() if metodo == "hdbif" else RecArcIris()
        proc = trab.ProcessadorHDBIF(rec) if metodo == "hdbif" else trab.ProcessadorArcIris(rec, pedido["limites_ra"])
        if modo == "extrair":
            manifesto = trab.ler_manifesto(Path(pedido["manifesto"]))
            linhas_queda = self.cair.get((metodo, pedido.get("base")), [])
            if linhas_queda:
                proc = ProcessadorQueCai(proc, [i for i in linhas_queda if i not in set(pedido["infra"])], manifesto)
            try:
                trab.extrair_blocos(proc, manifesto, pedido["linhas"], Path(pedido["raiz_imagens"]), saida,
                                    tamanho_bloco=int(pedido["tamanho_bloco"]), infra=pedido["infra"],
                                    base=pedido.get("base", ""))
            except Queda:
                return -9, None
        elif modo == "casar":
            chaves = ("codes", "masks") if metodo == "hdbif" else ("vectors",)
            with np.load(pedido["templates"], allow_pickle=False) as z:
                t = {k: z[k] for k in chaves}
            with np.load(pedido["amostra"], allow_pickle=False) as z:
                ia, ib = z["ia"], z["ib"]
            trab.gravar_npz(saida / "casamento_original.npz", **trab.casar_amostra(metodo, rec, t, ia, ib))
        r = {"ok": True, "memoria_max_bytes": 1}
        trab.gravar_json(saida / "resposta.json", r)
        return 0, r


# ============================================================================
# Projeto fabricado
# ============================================================================

def _ids(base):
    sujeitos = SUJ_THOUSAND if base == "thousand" else SUJ_OUTRAS
    return [f"{base}/{s}/{o}/{PREFIXO[base]}{s}{o}{k:02d}" for s in sujeitos for o in "LR" for k in range(N_IMG)]


def _png(b, cls, k, extra):
    a = np.zeros((4, 4), dtype=np.uint8)
    a[0, :4] = (cls, k, b, extra)
    buf = io.BytesIO()
    Image.fromarray(a, "L").save(buf, format="PNG")
    return buf.getvalue()


def _gravar_manifesto_e_imagens(raiz: Path, base: str) -> list[dict]:
    linhas = []
    for idx, iid in enumerate(_ids(base)):
        _, s, o, nome = iid.split("/")
        cls = (SUJ_THOUSAND if base == "thousand" else SUJ_OUTRAS).index(s) * 2 + "LR".index(o)
        k = int(nome[-2:])
        dados = _png(CODIGO_BASE[base], cls, k, idx % 251)
        rel = f"{PASTA[base]}/{s}/{o}/{nome}.png"
        p = raiz / "data" / "raw" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(dados)
        w, h = (320, 280) if base == "interval" else (640, 480)
        linhas.append({"image_id": iid, "dataset": base, "subject_id": s, "eye": o, "class_id": f"{base}:{s}:{o}",
                       "rel_path": rel, "width": w, "height": h, "content_sha256": hashlib.sha256(dados).hexdigest()})
    common.write_csv(raiz / "data" / "manifests" / f"{base}.csv", linhas, layout.MANIFEST_COLUMNS)
    return linhas


def _gravar_pares(path: Path, ids):
    cls = [i.rsplit("/", 1)[0] for i in ids]
    suj = [i.split("/")[1] for i in ids]
    subjects = sorted(set(suj))
    pos = {s: k for k, s in enumerate(subjects)}
    ia, ib, lab = [], [], []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if cls[i] == cls[j]:
                ia.append(i); ib.append(j); lab.append(1)
            elif suj[i] != suj[j]:
                ia.append(i); ib.append(j); lab.append(0)
    ordem = sorted(range(len(lab)), key=lambda k: (lab[k], ia[k], ib[k]))
    ia = np.asarray(ia)[ordem]; ib = np.asarray(ib)[ordem]; lab = np.asarray(lab)[ordem]
    arrays = {"image_ids": np.asarray(ids), "idx_a": ia, "idx_b": ib, "label": lab, "subjects": np.asarray(subjects),
              "subj_a": np.asarray([pos[suj[i]] for i in ia]), "subj_b": np.asarray([pos[suj[i]] for i in ib])}
    layout.save_pairset(path, arrays, {"identical_rule": layout.IDENTICAL_RULE, "n_genuine": int(lab.sum())})


def _cfg(raiz: Path) -> Config:
    base_yaml = yaml.safe_load((REPO / "configs" / "base.yaml").read_text(encoding="utf-8"))
    return Config({
        "profile": "full", "project_root": raiz, "config_path": raiz / "configs" / "full.yaml", "variant": None,
        "paths": {"results": raiz / "results" / "full", "artifacts": raiz / "artifacts" / "full",
                  "manifests": raiz / "data" / "manifests", "pairs": raiz / "data" / "pairs",
                  "splits": raiz / "data" / "splits", "raw": raiz / "data" / "raw"},
        "protocol": {"cv": {"n_folds": 5, "dataset": "thousand", "partition_seed": 1, "val_subjects": 4},
                     "folds": [0, 1, 2, 3, 4], "fold_seeds": [11, 23, 37, 53, 71]},
        "e1": {"delta_eer_pp": 1.0, "n_boot": N_BOOT, "ci_level": 0.95, "bootstrap_seed": SEMENTE,
               "fmr_targets": [0.01, 0.001], "nan_policy": "reject"},
        "baseline": base_yaml["baseline"],
    })


def _escores_a(rng, pares):
    s = np.where(pares.label == 1, rng.normal(0.72, 0.09, pares.n_pairs), rng.normal(0.36, 0.1, pares.n_pairs))
    return np.clip(s, 0, 1).astype(np.float32)


def _codes(raiz: Path, base: str, ids) -> Path:
    rng = np.random.default_rng(CODIGO_BASE[base])
    n = len(ids)
    ok = rng.random(n) > 0.12
    iris = np.zeros((n,) + CODE_SHAPE, dtype=bool)
    mask = np.ones((n,) + CODE_SHAPE, dtype=bool)
    for k, iid in enumerate(ids):
        c = iid.rsplit("/", 1)[0]
        base_bits = np.random.default_rng(int(hashlib.sha256(c.encode()).hexdigest()[:8], 16)).random(CODE_SHAPE) < 0.5
        iris[k] = base_bits ^ (rng.random(CODE_SHAPE) < 0.1)
        mask[k] = rng.random(CODE_SHAPE) < 0.9
    p = raiz / "artifacts" / "full" / "openiris" / base / "codes.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, image_ids=np.asarray(ids), ok=ok, iris_codes=np.packbits(iris.reshape(n, -1), axis=1),
                        mask_codes=np.packbits(mask.reshape(n, -1), axis=1), code_shape=np.asarray(CODE_SHAPE),
                        error=np.where(ok, "", "falha").astype(str), extract_ms=np.zeros(n, dtype=np.float32),
                        meta=np.asarray(json.dumps({})))
    return p


def _escrever_terceiros(raiz: Path) -> tuple[list[dict], list[dict]]:
    """Pasta de terceiros de mentira: os arquivos de D1 a D8 com o mesmo nome, conteúdo fabricado."""
    cv = raiz / "terceiros" / "cvrl" / "codigo"
    pesos = raiz / "terceiros" / "cvrl" / "pesos"
    real = yaml.safe_load((REPO / "configs" / "a1_x07_comparadores.yaml").read_text(encoding="utf-8"))["x07_comparadores"]
    arquivos = []
    for a in real["cvrl"]["arquivos_sha256"]:
        if a["item"] == "D4":
            continue
        p = cv / a["caminho"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"# arquivo de mentira {a['caminho']}\n".encode())
    for base, pasta in (("thousand", "CASIA-Iris-Thousand"), ("lamp", "CASIA-Iris-Lamp")):
        nomes = [i.rsplit("/", 1)[-1] for i in _ids(base)]
        cls = [i.rsplit("/", 1)[0] for i in _ids(base)]
        gen = [(nomes[i], nomes[j]) for i in range(len(nomes)) for j in range(i + 1, len(nomes)) if cls[i] == cls[j]]
        imp = [(nomes[i], nomes[j]) for i in range(0, len(nomes), N_IMG) for j in range(0, len(nomes), N_IMG)
               if i < j and cls[i].split("/")[1] != cls[j].split("/")[1] and cls[i][-1] == cls[j][-1]]
        d = cv / "evaluations" / "paper-evaluation-comparison-pairs" / pasta
        d.mkdir(parents=True, exist_ok=True)
        (d / "genuine.csv").write_text("image1,image2\n" + "".join(f"{a},{b}\n" for a, b in gen), encoding="utf-8")
        (d / "imposter.csv").write_text("image1,image2\n" + "".join(f"{a},{b}\n" for a, b in imp), encoding="utf-8")
    (cv / "evaluations" / "paper-evaluation-comparison-pairs" / "README.md").write_text("pares\n", encoding="utf-8")
    for p in sorted(q for q in cv.rglob("*") if q.is_file()):
        rel = str(p.relative_to(cv))
        item = "D1" if "/HDBIF/" in rel else ("D2" if "/ArcIris/" in rel else ("D3" if rel == "README.md" else "D4"))
        arquivos.append({"caminho": rel, "item": item, "bytes": p.stat().st_size,
                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    lista_pesos = []
    for pz in real["cvrl"]["pesos_sha256"]:
        p = pesos / pz["arquivo"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"peso de mentira {pz['arquivo']}".encode())
        lista_pesos.append({"arquivo": pz["arquivo"], "item": pz["item"], "bytes": p.stat().st_size,
                            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    return arquivos, lista_pesos


def _publicados(raiz: Path, cfg, params: dict) -> None:
    """Arquivos "publicados" do E1 e dos blocos C03 e C06, pelas funções do E1 e dos blocos complementares."""
    from irisauth.experiments.e1_analysis import _evaluate, _metric_value
    from irisauth.baseline import hamming
    from irisauth.baseline.codes import codes_file, load_codes, matcher_settings

    seeds = fold_bootstrap_seeds(SEMENTE, 5)
    todas = repetition_seeds(SEMENTE, 8)
    conj = {"interval": todas[6], "lamp": todas[7]}
    rng = np.random.default_rng(99)
    escores: dict[tuple[int, str, str], np.ndarray] = {}
    params_b = hamming.MatcherParams.from_mapping(matcher_settings(cfg))
    codes = {b: load_codes(codes_file(cfg, b)) for b in ("thousand", "interval", "lamp")}

    def b_de(base, pares):
        c = codes[base]
        pos = {str(i): k for k, i in enumerate(c.image_ids)}
        rows = np.asarray([pos[str(i)] for i in pares.image_ids])
        return hamming.score_pairs(c.iris_codes, c.mask_codes, c.ok, c.code_shape, rows[pares.idx_a], rows[pares.idx_b],
                                   params=params_b)

    conjuntos = {k: [layout.thousand_pairset_name("test", k), "interval_all", "lamp_all"] for k in range(5)}
    for k in range(5):
        for nome in conjuntos[k]:
            pares = layout.load_pairs(cfg, nome)
            sha = layout.file_sha256(layout.pairs_path(cfg, nome))
            base = layout.pairset_dataset(nome)
            a = _escores_a(rng, pares)
            b = escores.get((0, "openiris", nome)) if base != "thousand" and k > 0 else b_de(base, pares)
            r = np.clip(a + rng.normal(0, 0.03, a.size), 0, 1).astype(np.float32)
            escores[(k, "cnn", nome)], escores[(k, "openiris", nome)], escores[(k, "resnet50", nome)] = a, b, r
            common.save_scores(layout.scores_path(cfg, k, "cnn", nome), a,
                               {"system": "cnn", "pairset": nome, "pairs_sha256": sha})
            common.save_scores(layout.scores_path(cfg, k, "openiris", nome), b,
                               {"system": "openiris", "pairset": nome, "pairs_sha256": sha,
                                "codes_sha256": layout.file_sha256(codes_file(cfg, base))})
            common.save_scores(raiz / "artifacts" / "full" / "e1_variantes" / "resnet50" / f"fold{k}" /
                               f"scores_resnet50_{nome}.npz", r, {"system": "resnet50", "pairset": nome,
                                                                  "pairs_sha256": sha})
    # metricas_por_fold.csv e falhas_extracao.csv
    met, falhas = [], []
    for k in range(5):
        for nome in conjuntos[k]:
            pares = layout.load_pairs(cfg, nome)
            for sis in ("cnn", "openiris"):
                s = escores[(k, sis, nome)]
                ev = _evaluate(s, pares.label, (0.01, 0.001))
                for pol in ("reject", "omit"):
                    for m in ("eer", "fnmr@fmr=0.01", "fnmr@fmr=0.001", "auc"):
                        met.append({"fold": k, "dataset": layout.pairset_dataset(nome), "pairset": nome, "system": sis,
                                    "nan_policy": pol, "metric": m, "value": _metric_value(ev, pol, m),
                                    "n_genuine": ev["n_genuine"], "n_impostor": ev["n_impostor"],
                                    "n_genuine_not_compared": ev["n_nan_genuine"],
                                    "n_impostor_not_compared": ev["n_nan_impostor"], "n_subjects": len(pares.subjects)})
                if sis == "openiris":
                    okd = dict(zip(codes[layout.pairset_dataset(nome)].image_ids.astype(str),
                                   codes[layout.pairset_dataset(nome)].ok))
                    falhas.append({"fold": k, "dataset": layout.pairset_dataset(nome), "pairset": nome, "system": sis,
                                   "n_images": len(pares.image_ids),
                                   "n_images_without_template": int(sum(not okd[str(i)] for i in pares.image_ids)),
                                   "n_genuine_not_compared": ev["n_nan_genuine"],
                                   "n_impostor_not_compared": ev["n_nan_impostor"]})
    csvd = raiz / "results" / "full" / "e1" / "csv"
    common.write_csv(csvd / "metricas_por_fold.csv", met)
    common.write_csv(csvd / "falhas_extracao.csv", falhas)
    # nao_inferioridade.csv, bootstrap.csv e a ResNet50
    ni, bs, ex_rows = [], [], []
    rej, com, va, vb = [], [], [], []
    for k in range(5):
        nome = layout.thousand_pairset_name("test", k)
        p = layout.load_pairs(cfg, nome)
        a, b = escores[(k, "cnn", nome)], escores[(k, "openiris", nome)]
        r = paired_bootstrap(a, b, p.label, p.subj_a, p.subj_b, metrics=("eer",), n_boot=N_BOOT, seed=seeds[k],
                             nan_policy="reject", n_subjects=len(p.subjects))
        rej.append(r)
        e = r.diff["eer"]
        ni.append({"scope": f"fold{k}", "fold": k, "analysis": "independent", "diff_pp": 100 * e.estimate,
                   "ci_low_pp": 100 * e.ci_low, "ci_high_pp": 100 * e.ci_high})
        bs.append({"scope": f"fold{k}", "dataset": "thousand", "analysis": "independent", "nan_policy": "reject",
                   "group": "diff", "metric": "eer", "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high})
        falta = np.isnan(a) | np.isnan(b)
        com.append(paired_bootstrap(np.where(falta, np.nan, a).astype(np.float32), np.where(falta, np.nan, b).astype(np.float32),
                                    p.label, p.subj_a, p.subj_b, metrics=("eer",), n_boot=N_BOOT, seed=seeds[k],
                                    nan_policy="omit", n_subjects=len(p.subjects)))
        v = escores[(k, "resnet50", nome)]
        va.append(paired_bootstrap(v, a, p.label, p.subj_a, p.subj_b, metrics=("eer",), n_boot=N_BOOT, seed=seeds[k],
                                   nan_policy="reject", n_subjects=len(p.subjects)))
        vb.append(paired_bootstrap(v, b, p.label, p.subj_a, p.subj_b, metrics=("eer",), n_boot=N_BOOT, seed=seeds[k],
                                   nan_policy="reject", n_subjects=len(p.subjects)))
    r3 = {"folds_reject_pp": [[100 * x.diff["eer"].estimate, 100 * x.diff["eer"].ci_low, 100 * x.diff["eer"].ci_high]
                              for x in rej]}
    for nome_an, itens in (("independent", rej), ("common", com)):
        agg = aggregate_repetitions(itens, 0.95, mode="independent")
        e = agg.diff["eer"]
        ni.append({"scope": "aggregate", "fold": "", "analysis": nome_an, "diff_pp": 100 * e.estimate,
                   "ci_low_pp": 100 * e.ci_low, "ci_high_pp": 100 * e.ci_high})
        r3["agregado_reject_pp" if nome_an == "independent" else "agregado_comum_pp"] = \
            [100 * e.estimate, 100 * e.ci_low, 100 * e.ci_high]
    r4 = {"thousand": {}}
    for comp, itens in (("vs_cnn", va), ("vs_openiris", vb)):
        e = aggregate_repetitions(itens, 0.95, mode="independent").diff["eer"]
        ex_rows.append({"exploratory": True, "variant": "resnet50", "scope": "aggregate", "dataset": "thousand",
                        "comparison": comp, "nan_policy": "reject", "group": "diff", "metric": "eer",
                        "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high})
        r4["thousand"][comp] = [e.estimate, e.ci_low, e.ci_high]
    for base in ("interval", "lamp"):
        nome = f"{base}_all"
        p = layout.load_pairs(cfg, nome)
        uniao = np.unique(p.subjects.astype(str))
        M = draw_multiplicities(uniao.size, N_BOOT, conj[base])[:, np.searchsorted(uniao, p.subjects.astype(str))]
        itens = [paired_bootstrap(escores[(k, "cnn", nome)], escores[(k, "openiris", nome)], p.label, p.subj_a, p.subj_b,
                                  metrics=("eer",), n_boot=N_BOOT, seed=conj[base], nan_policy="reject",
                                  n_subjects=len(p.subjects), multiplicities=M) for k in range(5)]
        e = aggregate_repetitions(itens, 0.95, mode="joint").diff["eer"]
        bs.append({"scope": "aggregate", "dataset": base, "analysis": "joint", "nan_policy": "reject", "group": "diff",
                   "metric": "eer", "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high})
        r3[f"{base}_reject"] = [e.estimate, e.ci_low, e.ci_high]
        r4[base] = {}
        for comp, ref in (("vs_cnn", "cnn"), ("vs_openiris", "openiris")):
            it = [paired_bootstrap(escores[(k, "resnet50", nome)], escores[(k, ref, nome)], p.label, p.subj_a, p.subj_b,
                                   metrics=("eer",), n_boot=N_BOOT, seed=conj[base], nan_policy="reject",
                                   n_subjects=len(p.subjects), multiplicities=M) for k in range(5)]
            e = aggregate_repetitions(it, 0.95, mode="joint").diff["eer"]
            ex_rows.append({"exploratory": True, "variant": "resnet50", "scope": "aggregate", "dataset": base,
                            "comparison": comp, "nan_policy": "reject", "group": "diff", "metric": "eer",
                            "estimate": e.estimate, "ci_low": e.ci_low, "ci_high": e.ci_high})
            r4[base][comp] = [e.estimate, e.ci_low, e.ci_high]
    common.write_csv(csvd / "nao_inferioridade.csv", ni)
    common.write_csv(csvd / "bootstrap.csv", bs)
    common.write_csv(csvd / "exploratorio_variantes_bootstrap.csv", ex_rows)
    # C06: impostores do mesmo lado (bootstrap_do_fold do bloco e1_uso)
    lado_rows, rr, rc = [], {}, {}
    n_imp = None
    for k in range(5):
        nome = layout.thousand_pairset_name("test", k)
        p = layout.load_pairs(cfg, nome)
        _s, lado, _a = comum.sujeito_e_olho(p.image_ids)
        sel = e1_uso.mascara_mesmo_lado(p.label, lado, p.idx_a, p.idx_b)
        n_imp = int((sel & (p.label == 0)).sum())
        a, b = escores[(k, "cnn", nome)], escores[(k, "openiris", nome)]
        dados = {"score_a": a[sel], "score_b": b[sel], "label": p.label[sel], "subj_a": p.subj_a[sel],
                 "subj_b": p.subj_b[sel], "n_subjects": len(p.subjects)}
        rr[k] = e1_uso.bootstrap_do_fold(k, dados, ("eer",), "reject", N_BOOT, SEMENTE, 0.95, 5)
        falta = np.isnan(a) | np.isnan(b)
        dados_c = dict(dados, score_a=np.where(falta, np.nan, a).astype(np.float32)[sel],
                       score_b=np.where(falta, np.nan, b).astype(np.float32)[sel])
        rc[k] = e1_uso.bootstrap_do_fold(k, dados_c, ("eer",), "omit", N_BOOT, SEMENTE, 0.95, 5)
    r8 = {"impostores_por_fold": n_imp}
    for comp, res in (("cnn_x_openiris_reject", rr), ("cnn_x_openiris_pares_em_comum", rc)):
        agg = e1_uso.agregar(res, 5)
        for grupo in ("a", "diff"):
            e = agg.groups[grupo]["eer"]
            lado_rows.append({"escopo": "agregado", "fold": "", "comparacao": comp, "leitura": "mesmo_lado",
                              "grupo": grupo, "metrica": "eer", "estimativa": e.estimate, "ic_inf": e.ci_low,
                              "ic_sup": e.ci_high})
        if comp.endswith("reject"):
            r8["eer_a_reject"] = agg.groups["a"]["eer"].estimate
            r8["a_menos_b_reject"] = [agg.diff["eer"].estimate, agg.diff["eer"].ci_low, agg.diff["eer"].ci_high]
        else:
            r8["a_menos_b_comum"] = [agg.diff["eer"].estimate, agg.diff["eer"].ci_low, agg.diff["eer"].ci_high]
    common.write_csv(raiz / "results" / "full" / "complementar" / "e1_uso" / "impostores_por_lado.csv", lado_rows)
    # C03: limiares de B na validação
    lim_rows = []
    for k in range(5):
        nome = layout.thousand_pairset_name("val", k)
        p = layout.load_pairs(cfg, nome)
        s = b_de("thousand", p)
        common.save_scores(raiz / "artifacts" / "full" / "complementar" / "e1_alcance" /
                           f"scores_openiris_thousand_val_fold{k}.npz", s, {"system": "openiris", "pairset": nome})
        g, i = biometric.split_scores(s, p.label)
        for row in validacao_b.linhas_do_fold(k, g, i, (0.01, 0.001), ("reject", "omit")):
            lim_rows.append({kk: row[kk] for kk in ("fold", "politica", "chave", "limiar", "fmr_validacao",
                                                    "fnmr_validacao", "falsos_aceites_validacao", "genuinos_com_escore",
                                                    "genuinos_sem_escore", "impostores_com_escore",
                                                    "impostores_sem_escore")})
    common.write_csv(raiz / "results" / "full" / "complementar" / "e1_alcance" / "limiares_b_validacao.csv", lim_rows)
    # valores fixados da especificação, trocados pelos do projeto fabricado
    c = params["controles"]
    c["r0"]["e1"]["n_boot"] = N_BOOT
    c["r1"]["pares"] = {}
    c["r1"]["prefixos_sha256"] = {}
    for nome in x07.conjuntos_de_teste(5):
        p = layout.load_pairs(cfg, nome)
        c["r1"]["pares"][nome] = {"pares": p.n_pairs, "genuinos": p.n_genuine, "impostores": p.n_impostor,
                                  "imagens": len(p.image_ids), "individuos": len(p.subjects)}
        c["r1"]["prefixos_sha256"][nome] = layout.file_sha256(layout.pairs_path(cfg, nome))[:8]
    c["r1"]["codes_prefixos_sha256"] = {b: layout.file_sha256(codes_file(cfg, b))[:8] for b in ("thousand", "interval", "lamp")}
    ex0 = [r for r in met if r["fold"] == 0 and r["nan_policy"] == "reject" and r["metric"] == "eer"]
    c["r2"]["exemplos"] = [{k: r[k] for k in ("fold", "dataset", "system", "nan_policy", "metric", "value")}
                           for r in ex0 if r["dataset"] == "thousand" or (r["dataset"] == "interval" and r["system"] == "openiris")]
    c["r3"] = r3
    c["r4"] = r4
    l0 = [r for r in lim_rows if r["fold"] == 0 and r["politica"] == "reject" and r["chave"] == "eer"][0]
    c["r5"]["exemplo"] = {"fold": 0, "politica": "reject", "chave": "eer", "limiar": l0["limiar"]}
    f_th = [r for r in falhas if r["dataset"] == "thousand"]
    c["r6"] = {"imagens_sem_template": {"thousand": [r["n_images_without_template"] for r in f_th]},
               "genuinos_sem_comparacao": {"thousand": [r["n_genuine_not_compared"] for r in f_th]},
               "impostores_sem_comparacao": {"thousand": [r["n_impostor_not_compared"] for r in f_th]}}
    for base in ("interval", "lamp"):
        r = [x for x in falhas if x["dataset"] == base][0]
        c["r6"]["imagens_sem_template"][base] = r["n_images_without_template"]
        c["r6"]["genuinos_sem_comparacao"][base] = r["n_genuine_not_compared"]
        c["r6"]["impostores_sem_comparacao"][base] = r["n_impostor_not_compared"]
    c["r8"] = r8


def montar_projeto(raiz: Path) -> tuple[Config, dict]:
    raiz.mkdir(parents=True, exist_ok=True)
    cfg = _cfg(raiz)
    for base in ("thousand", "interval", "lamp"):
        _gravar_manifesto_e_imagens(raiz, base)
        _codes(raiz, base, _ids(base))
    th = _ids("thousand")
    for k in range(5):
        teste = set(SUJ_THOUSAND[4 * k:4 * k + 4])
        val = set(SUJ_THOUSAND[(4 * k + 4) % 20:(4 * k + 4) % 20 + 4])
        _gravar_pares(raiz / "data" / "pairs" / f"thousand_test_fold{k}.npz", [i for i in th if i.split("/")[1] in teste])
        _gravar_pares(raiz / "data" / "pairs" / f"thousand_val_fold{k}.npz", [i for i in th if i.split("/")[1] in val])
    for base in ("interval", "lamp"):
        _gravar_pares(raiz / "data" / "pairs" / f"{base}_all.npz", _ids(base))
    params = copy.deepcopy(yaml.safe_load((REPO / "configs" / "a1_x07_comparadores.yaml").read_text(encoding="utf-8"))
                           ["x07_comparadores"])
    arquivos, pesos = _escrever_terceiros(raiz)
    params["cvrl"]["pasta_codigo"] = str(raiz / "terceiros" / "cvrl" / "codigo")
    params["cvrl"]["pasta_pesos"] = str(raiz / "terceiros" / "cvrl" / "pesos")
    params["cvrl"]["arquivos_sha256"] = arquivos
    params["cvrl"]["pesos_sha256"] = pesos
    lock = raiz / "requirements" / "cvrl.lock.txt"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("torch==2.15.0 --hash=sha256:00\nnumpy==2.1.3 --hash=sha256:00\n", encoding="utf-8")
    params["ambiente"]["lock"] = str(lock)
    params["ambiente"]["python"] = sys.executable
    esp = raiz / "docs" / "spec_x07.md"
    esp.parent.mkdir(parents=True, exist_ok=True)
    esp.write_text("especificação fabricada do X07\n", encoding="utf-8")
    sha = hashlib.sha256(esp.read_bytes()).hexdigest()
    (raiz / "docs" / "plano.md").write_text(
        "# Plano\n\n## 7. Especificações fixadas\n\n| Bloco | Arquivo | SHA-256 |\n|---|---|---|\n"
        f"| X07 e X08 | `spec_x07.md` | `{sha}` |\n\n## 8. Adendos\n\n### Adendo 2 (21/11/2026). Autorização do "
        "bloco x07_comparadores\n\nTexto.\n", encoding="utf-8")
    params.update(especificacao="docs/spec_x07.md", especificacao_sha256=sha, plano="docs/plano.md",
                  autorizacao_do_autor="2026-11-21")
    params["incerteza"]["n_boot"] = N_BOOT
    params["amostras"].update(pares_por_classe=6, imagens_determinismo=8, imagens_piloto=4)
    params["extracao"]["tamanho_do_bloco"] = 7
    for base in ("thousand", "lamp"):
        g = sum(1 for _ in open(raiz / "terceiros/cvrl/codigo/evaluations/paper-evaluation-comparison-pairs" /
                                PASTA[base] / "genuine.csv")) - 1
        i = sum(1 for _ in open(raiz / "terceiros/cvrl/codigo/evaluations/paper-evaluation-comparison-pairs" /
                                PASTA[base] / "imposter.csv")) - 1
        params["conferencia_externa"]["contagens_esperadas"][base] = {"genuinos": g, "impostores": i}
    params["entradas"]["arvores_registradas"] = ["results/full/e1", "results/full/e2", "artifacts/full/e1",
                                                 "artifacts/full/e2", "artifacts/full/openiris"]
    for d in ("results/full/e2", "artifacts/full/e2"):
        (raiz / d).mkdir(parents=True, exist_ok=True)
        (raiz / d / "x.txt").write_text("e2\n", encoding="utf-8")
    _publicados(raiz, cfg, params)
    (raiz / "configs").mkdir(parents=True, exist_ok=True)
    (raiz / "configs" / "full.yaml").write_text("profile: full\n", encoding="utf-8")
    (raiz / "configs" / "a1_x07_comparadores.yaml").write_text(
        yaml.safe_dump({"x07_comparadores": params}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cfg, params


def _arvore(raiz: Path, rel: str) -> dict[str, tuple[int, str]]:
    base = raiz / rel
    return {str(p.relative_to(raiz)): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(base.rglob("*")) if p.is_file()} if base.exists() else {}


def _todos_os_arquivos(raiz: Path) -> dict[str, str]:
    return {str(p.relative_to(raiz)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in raiz.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


ETAPAS_EM_ORDEM = [("controles", None, None), ("instalacao", None, None), ("piloto", None, None),
                   *[("extrair", m, b) for b in ("thousand", "lamp", "interval") for m in ("arciris", "hdbif")],
                   ("determinismo", None, None), ("conferencia_externa", None, None), ("pontuar", None, None),
                   ("avaliar", None, None)]


def _rodar_tudo(cfg, params, lancador):
    out = {}
    for etapa, sis, base in ETAPAS_EM_ORDEM:
        out[(etapa, sis, base)] = x07.executar(cfg, etapa, sistema=sis, base=base, lancador=lancador,
                                                verificador_pip=lambda ex: {"codigo": 0, "saida": ""})
    return out


@pytest.fixture(scope="module")
def projeto(tmp_path_factory):
    """O projeto fabricado depois de todas as etapas, com a cópia congelada simulada."""
    raiz = tmp_path_factory.mktemp("x07") / "proj"
    cfg, params = montar_projeto(raiz)
    from irisauth.experiments import e1_analysis
    from irisauth.models.variants import available_variants

    antes = {
        "variantes": (available_variants(cfg.config_path), e1_analysis.discover_variants(cfg),
                      e1_analysis.available_folds(cfg)),
        "arvores": {rel: _arvore(raiz, rel) for rel in ("results/full/e1", "results/full/e2", "artifacts/full/e1",
                                                        "artifacts/full/e2", "artifacts/full/openiris", "data/manifests",
                                                        "data/pairs")},
        "complementar": {rel: _arvore(raiz, rel) for rel in ("results/full/complementar", "artifacts/full/complementar")},
        "todos": _todos_os_arquivos(raiz),
    }
    lancador = Lancador(params)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(comum, "_codigo_congelado", lambda: ("codigo-teste", str(raiz / "execucoes" / "copia")))
        saidas = _rodar_tudo(cfg, params, lancador)
    return {"raiz": raiz, "cfg": cfg, "params": params, "antes": antes, "saidas": saidas, "lancador": lancador}


def _ler_csv(p: Path) -> list[dict]:
    return comum.linhas_csv(p)


# ============================================================================
# 1. Pipeline inteiro, saídas e a seção 6
# ============================================================================

def test_analises_registradas_nao_mudam(projeto):
    raiz, cfg, antes = projeto["raiz"], projeto["cfg"], projeto["antes"]
    from irisauth.experiments import e1_analysis
    from irisauth.models.variants import available_variants

    # 1. a análise do E1 descobre o mesmo, com e sem os arquivos do bloco
    assert (available_variants(cfg.config_path), e1_analysis.discover_variants(cfg),
            e1_analysis.available_folds(cfg)) == antes["variantes"]
    # 2. árvores registradas, manifestos e pares idênticos
    for rel, arv in antes["arvores"].items():
        assert _arvore(raiz, rel) == arv, rel
    # 3. todo arquivo novo ou alterado está nas duas árvores do bloco
    depois = _todos_os_arquivos(raiz)
    novos = sorted(k for k in depois if antes["todos"].get(k) != depois[k])
    permitidas = ("results/a1/x07_comparadores/", "artifacts/a1/x07_comparadores/")
    assert novos and all(n.startswith(permitidas) for n in novos), [n for n in novos if not n.startswith(permitidas)]
    assert not (raiz / "results" / "a1" / "PERFIL.json").exists()
    # 4. nada criado nem alterado nas árvores complementares
    for rel, arv in antes["complementar"].items():
        assert _arvore(raiz, rel) == arv, rel
    assert not (raiz / "results" / "full" / "complementar" / "x07_comparadores").exists()


def test_saidas_da_secao_6_e_colunas(projeto):
    res = projeto["raiz"] / "results" / "a1" / "x07_comparadores"
    art = projeto["raiz"] / "artifacts" / "a1" / "x07_comparadores"
    for nome in ("ambiente.json", "regras_de_falha.json", "falhas_por_base.csv", "falhas_por_conjunto.csv",
                 "cruzamento_falhas.csv", "contagem_regra_do_artigo.csv", "metricas.csv", "diferencas.csv",
                 "limiares_validacao.csv", "limiar_a_priori.csv", "conferencia_externa.csv", "conferencia_externa.json",
                 "controles.csv", "desvios.json", "arvores_registradas.csv", "resumo.json", "PROCEDENCIA.json",
                 "relatorio.md", "det_thousand.png", "diferencas_eer.png", "falhas.png"):
        assert (res / nome).is_file(), nome
    cab = {
        "falhas_por_base.csv": ["sistema", "base", "motivo", "n_imagens", "n_falhas", "taxa", "ic_baixo", "ic_alto"],
        "cruzamento_falhas.csv": ["base", "sistema_1", "sistema_2", "n_imagens", "so_1", "so_2", "ambos", "nenhum"],
        "contagem_regra_do_artigo.csv": ["base", "n_imagens", "n_rejeitadas_regra_rh", "n_rejeitadas_regra_v_a4",
                                         "n_alfa_entre_075_e_080"],
        "diferencas.csv": ["comparacao", "escopo", "base", "leitura", "metrica", "estimativa", "ic_baixo", "ic_alto",
                           "erro_padrao", "n_boot", "n_validas", "semente_bootstrap", "modo", "n_individuos", "rotulo_ic",
                           "limite_contra_1pp"],
    }
    for nome, colunas in cab.items():
        assert (res / nome).read_text(encoding="utf-8").splitlines()[0].split(",") == colunas, nome
    met = (res / "metricas.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    for c in ("sistema", "fold", "base", "conjunto", "leitura", "metrica", "valor", "n_genuinos", "n_impostores",
              "n_genuinos_usados", "n_impostores_usados", "n_individuos"):
        assert c in met
    with np.load(art / "hdbif" / "thousand" / "templates.npz", allow_pickle=False) as z:
        assert {"image_ids", "tem_codigo", "falha_regra", "motivo", "codes", "masks", "pupil_xyr", "iris_xyr",
                "fracao_mascara_polar", "area_mascara_px", "extract_ms", "meta"} <= set(z.files)
        assert z["codes"].shape[1] == 15360 and z["masks"].shape[1] == 4096
    with np.load(art / "arciris" / "lamp" / "templates.npz", allow_pickle=False) as z:
        assert {"image_ids", "ok", "motivo", "vectors", "pupil_xyr", "iris_xyr", "extract_ms", "meta"} <= set(z.files)
        assert z["vectors"].dtype == np.float32 and np.isnan(z["vectors"][~z["ok"]]).all()
    for sis in ("hdbif", "hdbif_semregra", "arciris"):
        for nome in x07.conjuntos_de_teste(5) + [f"thousand_val_fold{k}" for k in range(5)]:
            assert (art / "escores" / f"scores_{sis}_{nome}.npz").is_file()
    assert list((art / "bootstrap").glob("replicas_*.npz"))
    rel = (res / "relatorio.md").read_text(encoding="utf-8")
    assert "EXTENSÃO, post hoc" in rel and "sem registro externo" in rel
    assert x07.conferir_palavras(rel) == []
    for f in x07.FRASES_F.values():
        assert f in rel
    assert "O bloco X08 (OSIRIS v4.1) não foi executado:" in rel
    for p in (res / "metricas.csv", res / "diferencas.csv"):
        assert "EXTENSÃO" not in p.read_text(encoding="utf-8").splitlines()[0]
    proc = json.loads((res / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] and proc["rotulo"].startswith("EXTENSÃO, post hoc") and proc["codigo_id"] == "codigo-teste"
    ctl = _ler_csv(res / "controles.csv")
    codigos = {r["controle"] for r in ctl}
    for c in ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8",
              "I9", "I10", "I11", "I12", "I13", "I14"):
        assert c in codigos, c
    assert all(r["resultado"] == "passou" for r in ctl)


def test_regras_aplicadas_nos_templates_e_contagens(projeto):
    res = projeto["raiz"] / "results" / "a1" / "x07_comparadores"
    art = projeto["raiz"] / "artifacts" / "a1" / "x07_comparadores"
    t = x07.ler_templates(art / "hdbif" / "thousand" / "templates.npz", "hdbif", "thousand")
    m = dict(zip(t.image_ids, t.motivo))
    assert m["thousand/000/L/S5000L00"] == "pupila_pequena"
    assert m["thousand/001/R/S5001R01"] == "excecao"          # classe 3 = indivíduo 001, olho R
    assert m["thousand/002/R/S5002R02"] == "mascara_pequena"  # classe 5
    assert m["thousand/003/L/S5003L00"] == "razao_fora"       # classe 6, α = 0,78
    assert t.tem_codigo.sum() == t.image_ids.size - 1         # só a exceção fica sem código
    a = x07.ler_templates(art / "arciris" / "thousand" / "templates.npz", "arciris", "thousand")
    ma = dict(zip(a.image_ids, a.motivo))
    assert ma["thousand/000/R/S5000R00"] == "iris_pequena" and ma["thousand/001/L/S5001L01"] == "centros_distantes"
    assert ma["thousand/003/L/S5003L00"] == ""                # α = 0,78 passa na R-A
    regra = {r["base"]: r for r in _ler_csv(res / "contagem_regra_do_artigo.csv")}
    assert int(regra["thousand"]["n_alfa_entre_075_e_080"]) == 1
    assert int(regra["thousand"]["n_rejeitadas_regra_rh"]) == 4
    fb = [r for r in _ler_csv(res / "falhas_por_base.csv") if r["sistema"] == "hdbif" and r["base"] == "thousand"]
    assert {r["motivo"] for r in fb} >= {"total", "pupila_pequena", "excecao", "mascara_pequena", "razao_fora"}
    total = [r for r in fb if r["motivo"] == "total"][0]
    assert int(total["n_falhas"]) == 4 and int(total["n_imagens"]) == 120
    assert float(total["taxa"]) == pytest.approx(4 / 120, abs=1e-12)
    semr = [r for r in _ler_csv(res / "falhas_por_base.csv") if r["sistema"] == "hdbif_semregra"
            and r["base"] == "thousand" and r["motivo"] == "total"][0]
    assert int(semr["n_falhas"]) == 1


def test_falhas_por_base_por_motivo_com_zero_nos_folds_sem_o_motivo(projeto):
    """Seções 4.5 ("falhas / imagens do manifesto") e 4.8 (agregado do Thousand = média dos cinco folds), com a
    correção do adendo 4 da seção 8 do PLANO.md (21/11/2026): a linha de cada motivo no Thousand tem o denominador das
    imagens da base e é a média dos cinco folds, com zero nos folds em que o motivo não aparece; o intervalo sai da
    média das réplicas dos cinco folds. O código anterior tirava a média e somava ``n_imagens`` só nos folds em que o
    motivo aparecia (no projeto fabricado, ``hdbif/thousand/excecao`` saía com 24 imagens e taxa 1/24). A conta aqui é
    refeita com ``bincount`` e as multiplicidades do fold, sem as funções de taxa do módulo."""
    from irisauth.metrics.bootstrap import percentile_ci

    cfg = projeto["cfg"]
    art = projeto["raiz"] / "artifacts" / "a1" / "x07_comparadores"
    res = projeto["raiz"] / "results" / "a1" / "x07_comparadores"
    fb = {(r["sistema"], r["base"], r["motivo"]): r for r in _ler_csv(res / "falhas_por_base.csv")}
    seeds = fold_bootstrap_seeds(SEMENTE, 5)
    tmpl = {m: x07.ler_templates(art / m / "thousand" / "templates.npz", m, "thousand") for m in ("hdbif", "arciris")}
    conjuntos = [layout.load_pairs(cfg, f"thousand_test_fold{k}") for k in range(5)]
    motivos_fora_de_algum_fold = []
    for sis in ("hdbif", "hdbif_semregra", "arciris"):
        t = tmpl["arciris" if sis == "arciris" else "hdbif"]
        mot = np.where(t.tem_codigo, "", t.status) if sis == "hdbif_semregra" else t.motivo
        mot_img = dict(zip(t.image_ids.astype(str).tolist(), mot.astype(str).tolist()))
        partes = []
        for k, p in enumerate(conjuntos):
            ids = p.image_ids.astype(str).tolist()
            suj = np.searchsorted(p.subjects.astype(str), np.asarray([i.split("/")[1] for i in ids]))
            M = draw_multiplicities(len(p.subjects), N_BOOT, seeds[k]).astype(np.float64)
            partes.append((np.asarray([mot_img[i] for i in ids]), suj, M, len(p.subjects)))
        total = fb[(sis, "thousand", "total")]
        assert int(total["n_imagens"]) == sum(m.size for m, *_r in partes) == 120
        motivos = sorted(set().union(*(set(m.tolist()) for m, *_r in partes)) - {""})
        assert motivos, sis
        assert sorted(m for (s, b, m) in fb if s == sis and b == "thousand" and m != "total") == motivos
        for motivo in motivos:
            taxas, reps, n_f, folds_com = [], [], 0, 0
            for m, suj, M, S in partes:
                f = np.bincount(suj[m == motivo], minlength=S).astype(np.float64)
                n = np.bincount(suj, minlength=S).astype(np.float64)
                taxas.append(f.sum() / n.sum())
                reps.append((M @ f) / (M @ n))
                n_f += int(f.sum())
                folds_com += int(f.sum() > 0)
            if folds_com < 5:
                motivos_fora_de_algum_fold.append(f"{sis}/{motivo}")
            linha = fb[(sis, "thousand", motivo)]
            assert int(linha["n_imagens"]) == 120, (sis, motivo)
            assert int(linha["n_falhas"]) == n_f, (sis, motivo)
            assert float(linha["taxa"]) == pytest.approx(n_f / 120, abs=1e-12), (sis, motivo)
            assert float(linha["taxa"]) == pytest.approx(float(np.mean(taxas)), abs=1e-15), (sis, motivo)
            lo, hi = percentile_ci(np.mean(np.vstack(reps), axis=0), 0.95)
            assert float(linha["ic_baixo"]) == pytest.approx(lo, abs=1e-12), (sis, motivo)
            assert float(linha["ic_alto"]) == pytest.approx(hi, abs=1e-12), (sis, motivo)
    # o caso que o código anterior errava existe no projeto fabricado
    assert "hdbif/excecao" in motivos_fora_de_algum_fold
    exc = fb[("hdbif", "thousand", "excecao")]
    assert int(exc["n_falhas"]) == 1 and float(exc["taxa"]) == pytest.approx(1 / 120, abs=1e-12)
    # no Interval e no Lamp, um conjunto só: o denominador de cada motivo é o da linha total
    for (s, b, m), linha in fb.items():
        if b != "thousand" and m != "total":
            assert int(linha["n_imagens"]) == int(fb[(s, b, "total")]["n_imagens"]), (s, b, m)


def test_escores_nos_mesmos_pares_e_convencao(projeto):
    cfg = projeto["cfg"]
    art = projeto["raiz"] / "artifacts" / "a1" / "x07_comparadores"
    pares = layout.load_pairs(cfg, "thousand_test_fold0")
    t = x07.ler_templates(art / "hdbif" / "thousand" / "templates.npz", "hdbif", "thousand")
    s, meta = common.load_scores(art / "escores" / "scores_hdbif_semregra_thousand_test_fold0.npz")
    sr, _ = common.load_scores(art / "escores" / "scores_hdbif_thousand_test_fold0.npz")
    assert s.size == pares.n_pairs and meta["probe"] == "idx_a" and meta["gallery"] == "idx_b"
    rows = x07.linhas_dos_templates(t, pares.image_ids)
    for j in np.flatnonzero(np.isfinite(s))[:15]:
        a, b = rows[pares.idx_a[j]], rows[pares.idx_b[j]]
        d, _ = ingenua(cas.desempacotar_codigo(t.codes[a]), cas.desempacotar_codigo(t.codes[b]),
                       cas.mascara_polar_uint8(cas.desempacotar_mascara(t.masks[a])),
                       cas.mascara_polar_uint8(cas.desempacotar_mascara(t.masks[b])))
        assert s[j] == np.float32(1 - d)
    falha = ~t.ok[rows]
    assert np.isnan(sr[falha[pares.idx_a] | falha[pares.idx_b]]).all()
    assert np.array_equal(np.isnan(sr), np.isnan(s) | falha[pares.idx_a] | falha[pares.idx_b])
    gen = pares.label == 1
    assert np.nanmean(s[gen]) > np.nanmean(s[~gen])   # genuínos mais parecidos (dados fabricados)


def test_diferenca_do_bloco_igual_a_paired_bootstrap_direto(projeto):
    cfg, params = projeto["cfg"], projeto["params"]
    art = projeto["raiz"] / "artifacts" / "a1" / "x07_comparadores"
    res = projeto["raiz"] / "results" / "a1" / "x07_comparadores"
    seeds = fold_bootstrap_seeds(SEMENTE, 5)
    itens = []
    for k in range(5):
        nome = f"thousand_test_fold{k}"
        p = layout.load_pairs(cfg, nome)
        c, _ = common.load_scores(art / "escores" / f"scores_arciris_{nome}.npz")
        a, _ = common.load_scores(layout.scores_path(cfg, k, "cnn", nome))
        r = paired_bootstrap(c, a, p.label, p.subj_a, p.subj_b, metrics=tuple(params["incerteza"]["metricas"]),
                             n_boot=N_BOOT, seed=seeds[k], ci_level=0.95, nan_policy="reject", n_subjects=len(p.subjects))
        itens.append(r)
        d = x07.diferenca_fold(c, a, p, tuple(params["incerteza"]["metricas"]), "reject", seeds[k], N_BOOT, 0.95)
        assert d.diff["eer"].estimate == r.diff["eer"].estimate
        assert np.array_equal(d.diff["eer"].samples, r.diff["eer"].samples, equal_nan=True)
    agg = aggregate_repetitions(itens, 0.95, mode="independent").diff["eer"]
    linha = [r for r in _ler_csv(res / "diferencas.csv") if r["comparacao"] == "arciris-cnn" and r["escopo"] == "agregado"
             and r["base"] == "thousand" and r["leitura"] == "reject" and r["metrica"] == "eer"][0]
    assert float(linha["estimativa"]) == pytest.approx(agg.estimate, abs=1e-15)
    assert float(linha["ic_baixo"]) == pytest.approx(agg.ci_low, abs=1e-15)
    # Lamp: multiplicidades conjuntas, cinco modelos de A, mode joint
    p = layout.load_pairs(cfg, "lamp_all")
    todas = repetition_seeds(SEMENTE, 8)
    uniao = np.unique(p.subjects.astype(str))
    M = draw_multiplicities(uniao.size, N_BOOT, todas[7])[:, np.searchsorted(uniao, p.subjects.astype(str))]
    c, _ = common.load_scores(art / "escores" / "scores_hdbif_lamp_all.npz")
    it = [paired_bootstrap(c, common.load_scores(layout.scores_path(cfg, k, "cnn", "lamp_all"))[0], p.label, p.subj_a,
                           p.subj_b, metrics=("eer",), n_boot=N_BOOT, seed=todas[7], nan_policy="reject",
                           n_subjects=len(p.subjects), multiplicities=M) for k in range(5)]
    esp = aggregate_repetitions(it, 0.95, mode="joint").diff["eer"]
    linha = [r for r in _ler_csv(res / "diferencas.csv") if r["comparacao"] == "hdbif-cnn" and r["base"] == "lamp"
             and r["leitura"] == "reject" and r["metrica"] == "eer"][0]
    assert float(linha["estimativa"]) == pytest.approx(esp.estimate, abs=1e-15)
    assert float(linha["ic_alto"]) == pytest.approx(esp.ci_high, abs=1e-15)
    assert linha["modo"] == "joint" and int(linha["semente_bootstrap"]) == todas[7]
    # C − B no Lamp: um bootstrap só
    b, _ = common.load_scores(layout.scores_path(cfg, 0, "openiris", "lamp_all"))
    r = paired_bootstrap(c, b, p.label, p.subj_a, p.subj_b, metrics=("eer",), n_boot=N_BOOT, seed=todas[7],
                         nan_policy="reject", n_subjects=len(p.subjects), multiplicities=M).diff["eer"]
    linha = [r2 for r2 in _ler_csv(res / "diferencas.csv") if r2["comparacao"] == "hdbif-openiris" and r2["base"] == "lamp"
             and r2["leitura"] == "reject" and r2["metrica"] == "eer"][0]
    assert float(linha["estimativa"]) == pytest.approx(r.estimate, abs=1e-15)


def test_sensibilidade_do_mesmo_lado_igual_a_e1_uso(projeto):
    cfg = projeto["cfg"]
    art = projeto["raiz"] / "artifacts" / "a1" / "x07_comparadores"
    res = projeto["raiz"] / "results" / "a1" / "x07_comparadores"
    por_fold = {}
    for k in range(5):
        nome = f"thousand_test_fold{k}"
        p = layout.load_pairs(cfg, nome)
        _s, lado, _a = comum.sujeito_e_olho(p.image_ids)
        sel = e1_uso.mascara_mesmo_lado(p.label, lado, p.idx_a, p.idx_b)
        assert np.array_equal(sel, x07.selecao_mesmo_lado(p))
        c, _ = common.load_scores(art / "escores" / f"scores_arciris_{nome}.npz")
        a, _ = common.load_scores(layout.scores_path(cfg, k, "cnn", nome))
        dados = {"score_a": c[sel], "score_b": a[sel], "label": p.label[sel], "subj_a": p.subj_a[sel],
                 "subj_b": p.subj_b[sel], "n_subjects": len(p.subjects)}
        por_fold[k] = e1_uso.bootstrap_do_fold(k, dados, ("eer", "fnmr@fmr=0.001"), "reject", N_BOOT, SEMENTE, 0.95, 5)
        d = x07.diferenca_fold(c, a, p, ("eer", "fnmr@fmr=0.001"), "reject", fold_bootstrap_seeds(SEMENTE, 5)[k],
                               N_BOOT, 0.95, sel)
        assert np.array_equal(d.diff["eer"].samples, por_fold[k].diff["eer"].samples, equal_nan=True)
    agg = e1_uso.agregar(por_fold, 5).diff["eer"]
    linha = [r for r in _ler_csv(res / "diferencas.csv") if r["comparacao"] == "arciris-cnn" and r["escopo"] == "agregado"
             and r["leitura"] == "reject_mesmo_lado" and r["metrica"] == "eer"][0]
    assert float(linha["estimativa"]) == pytest.approx(agg.estimate, abs=1e-15)


def test_conferencia_externa_veredito_do_hdbif_e_ordem(projeto):
    res = projeto["raiz"] / "results" / "a1" / "x07_comparadores"
    linhas = _ler_csv(res / "conferencia_externa.csv")
    por = {(r["sistema"], r["base"]): r for r in linhas}
    assert por[("hdbif", "thousand")]["veredito"] == "sem_veredito"
    assert por[("hdbif_semregra", "thousand")]["veredito"] in ("reproduz", "nao_reproduz")
    assert por[("openiris", "lamp")]["veredito"] in ("reproduz", "nao_reproduz")
    for r in linhas:
        assert r["veredito"] in ("reproduz", "nao_reproduz", "sem_veredito", "nao_aplicavel")
    ce = json.loads((res / "conferencia_externa.json").read_text(encoding="utf-8"))
    assert "gravado_em" in ce and "aviso_falha_local" in ce
    # o veredito foi gravado antes de qualquer métrica nos pares do projeto
    t_ce = (res / "conferencia_externa.json").stat().st_mtime
    t_met = (res / "metricas.csv").stat().st_mtime
    assert t_ce <= t_met
    assert any(("casar", "hdbif", None) == c for c in projeto["lancador"].chamadas)


def test_limiares_de_validacao_e_a_priori(projeto):
    res = projeto["raiz"] / "results" / "a1" / "x07_comparadores"
    lv = _ler_csv(res / "limiares_validacao.csv")
    assert {r["sistema"] for r in lv} == {"hdbif", "arciris"}
    ap = _ler_csv(res / "limiar_a_priori.csv")
    assert {r["escopo"] for r in ap} >= {"fold0", "agregado"} or any(r["limiar"] == "limiar não finito" for r in ap)


# ============================================================================
# 2. Travas, modos e gravação
# ============================================================================

def _congelar(mp, raiz):
    mp.setattr(comum, "_codigo_congelado", lambda: ("codigo-teste", str(raiz / "execucoes" / "copia")))


def test_execucao_oficial_sem_copia_congelada_e_recusada(projeto, monkeypatch):
    monkeypatch.setattr(comum, "_codigo_congelado", lambda: None)
    with pytest.raises(comum.ExecucaoNaoCongelada, match="cópia congelada"):
        x07.ExecucaoX07(projeto["cfg"], "controles")


def test_rascunho_so_na_etapa_controles_e_fora_de_results(projeto, tmp_path):
    with pytest.raises(x07.ModoRecusado, match="só é aceito na etapa controles"):
        x07.ExecucaoX07(projeto["cfg"], "piloto", rascunho=tmp_path / "r")
    with pytest.raises(x07.ModoRecusado, match="não pode ficar dentro"):
        x07.ExecucaoX07(projeto["cfg"], "controles", rascunho=projeto["raiz"] / "results" / "x")
    ex = x07.ExecucaoX07(projeto["cfg"], "controles", rascunho=tmp_path / "r")
    assert not ex.oficial and "RASCUNHO" in ex.rotulo and "EXTENSÃO, post hoc" in ex.rotulo


def test_gravacao_fora_das_arvores_do_bloco_gera_erro(projeto, monkeypatch):
    _congelar(monkeypatch, projeto["raiz"])
    ex = x07.ExecucaoX07(projeto["cfg"], "controles")
    for f in (ex.caminho, ex.caminho_artefato, ex.caminho_bloco):
        with pytest.raises((comum.ErroComplementar, x07.ErroX07)):
            f("../../../fora.txt")


def test_travas_recusam_sem_hash_sem_autorizacao_e_com_item_nao_autorizado(projeto):
    cfg = projeto["cfg"]
    p = copy.deepcopy(projeto["params"])
    assert x07.aplicar_travas(cfg, p, "pontuar")["aplicadas"]
    q = copy.deepcopy(p)
    q["especificacao_sha256"] = "0" * 64
    with pytest.raises(x07.TravaRecusou, match="SHA-256"):
        x07.aplicar_travas(cfg, q, "controles")
    q = copy.deepcopy(p)
    q["plano"] = "docs/plano_sem_linha.md"
    (projeto["raiz"] / "docs" / "plano_sem_linha.md").write_text("## 7. Nada\n\n## 8. Adendos\n", encoding="utf-8")
    with pytest.raises(x07.TravaRecusou, match="seção 7"):
        x07.aplicar_travas(cfg, q, "controles")
    for valor in ("", "21/11/2026", "2026-11-19"):
        q = copy.deepcopy(p)
        q["autorizacao_do_autor"] = valor
        with pytest.raises(x07.TravaRecusou):
            x07.aplicar_travas(cfg, q, "extrair")
        assert x07.aplicar_travas(cfg, q, "controles")["aplicadas"]  # controles só exige (a)
    q = copy.deepcopy(p)
    q["autorizacao_do_autor"] = "2026-11-22"   # data sem adendo
    with pytest.raises(x07.TravaRecusou, match="adendo"):
        x07.aplicar_travas(cfg, q, "piloto")
    q = copy.deepcopy(p)
    q["cvrl"]["itens"]["D7"]["download_autorizado"] = False
    with pytest.raises(x07.TravaRecusou, match="D7"):
        x07.aplicar_travas(cfg, q, "instalacao")


def test_adendo_aceita_as_duas_grafias_da_data(tmp_path):
    cfg = _cfg(tmp_path)
    (tmp_path / "plano.md").write_text("## 8. Adendos\n\n### Adendo 3 (2026-11-23)\n\nx07_comparadores liberado.\n",
                                       encoding="utf-8")
    p = {"plano": "plano.md", "autorizacao_do_autor": "2026-11-23", "data_minima_autorizacao": "2026-11-20",
         "nome_no_adendo": "x07_comparadores"}
    assert x07.trava_autorizacao(cfg, p) == "2026-11-23"
    (tmp_path / "plano.md").write_text("## 8. Adendos\n\n### Adendo 3 (2026-11-23)\n\noutro bloco.\n", encoding="utf-8")
    with pytest.raises(x07.TravaRecusou):
        x07.trava_autorizacao(cfg, p)


def test_extrair_recusa_braco_cortado_e_sem_piloto(projeto, monkeypatch, tmp_path):
    raiz = tmp_path / "p2"
    cfg, params = montar_projeto(raiz)
    _congelar(monkeypatch, raiz)
    with pytest.raises(x07.TravaRecusou, match="piloto"):
        x07.executar(cfg, "extrair", sistema="hdbif", base="lamp", lancador=Lancador(params))
    tent = list((raiz / "results" / "a1" / "x07_comparadores" / "tentativas").glob("*/PROCEDENCIA.json"))
    assert tent and not json.loads(tent[0].read_text(encoding="utf-8"))["concluida"]
    piloto = raiz / "results" / "a1" / "x07_comparadores" / "etapas" / "piloto"
    piloto.mkdir(parents=True)
    common.write_json(piloto / "piloto.json", {"corte": {"cortados": ["x08 (primeiro corte do plano)", "hdbif/lamp"],
                                                         "bloco_para": False}})
    with pytest.raises(x07.TravaRecusou, match="cortado"):
        x07.executar(cfg, "extrair", sistema="hdbif", base="lamp", lancador=Lancador(params))
    with pytest.raises(x07.TravaRecusou, match="veredito"):
        x07.executar(cfg, "pontuar", lancador=Lancador(params))


def test_controle_que_falha_para_a_etapa_sem_gravar_numero_novo(tmp_path, monkeypatch):
    raiz = tmp_path / "p3"
    cfg, params = montar_projeto(raiz)
    _congelar(monkeypatch, raiz)
    params["controles"]["r3"]["agregado_reject_pp"][0] += 1e-6
    (raiz / "configs" / "a1_x07_comparadores.yaml").write_text(
        yaml.safe_dump({"x07_comparadores": params}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(x07.ControleFalhou, match="R3"):
        x07.executar(cfg, "controles")
    bloco = raiz / "results" / "a1" / "x07_comparadores"
    assert not (bloco / "etapas" / "controles" / "PROCEDENCIA.json").exists()
    assert not (bloco / "etapas" / "controles" / "controles.csv").exists()
    tent = list((bloco / "tentativas").glob("*/PROCEDENCIA.json"))
    assert len(tent) == 1 and "R3" in json.loads(tent[0].read_text(encoding="utf-8"))["resumo"]["erro"]


def test_controle_r1_falha_com_pares_trocados(tmp_path, monkeypatch):
    raiz = tmp_path / "p4"
    cfg, params = montar_projeto(raiz)
    _congelar(monkeypatch, raiz)
    params["controles"]["r1"]["pares"]["lamp_all"]["genuinos"] += 1
    (raiz / "configs" / "a1_x07_comparadores.yaml").write_text(
        yaml.safe_dump({"x07_comparadores": params}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(x07.ControleFalhou, match="R1"):
        x07.executar(cfg, "controles")


def test_i7_falha_e_contingencia_k5(tmp_path, monkeypatch):
    raiz = tmp_path / "p5"
    cfg, params = montar_projeto(raiz)
    _congelar(monkeypatch, raiz)
    with pytest.raises(x07.TrabalhadorFalhou, match="K5"):
        x07.executar(cfg, "instalacao", lancador=Lancador(params, angulo=0.5),
                     verificador_pip=lambda ex: {"codigo": 0, "saida": ""})


def test_k8_queda_refaz_o_bloco_marca_infra_e_para_acima_do_limite(tmp_path, monkeypatch):
    raiz = tmp_path / "p6"
    cfg, params = montar_projeto(raiz)
    _congelar(monkeypatch, raiz)
    piloto = raiz / "results" / "a1" / "x07_comparadores" / "etapas" / "piloto"
    piloto.mkdir(parents=True)
    common.write_json(piloto / "piloto.json", {"corte": {"cortados": ["x08 (primeiro corte do plano)"], "bloco_para": False}})
    # uma imagem cai sempre (vira infra); a extração termina
    lanc = Lancador(params, cair={("arciris", "lamp"): [3]})
    x07.executar(cfg, "extrair", sistema="arciris", base="lamp", lancador=lanc)
    t = x07.ler_templates(raiz / "artifacts" / "a1" / "x07_comparadores" / "arciris" / "lamp" / "templates.npz",
                          "arciris", "lamp")
    assert t.motivo[3] == "infra" and (t.motivo == "infra").sum() == 1
    k8 = json.loads((raiz / "artifacts/a1/x07_comparadores/arciris/lamp/k8.json").read_text(encoding="utf-8"))
    assert k8["infra"] == [3] and len(k8["eventos"]) == 2
    # mais de 10 (aqui, do limite dos parâmetros) imagens com infra: a extração da base para
    params["extracao"]["limite_infra_por_base"] = 2
    (raiz / "configs" / "a1_x07_comparadores.yaml").write_text(
        yaml.safe_dump({"x07_comparadores": params}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    lanc = Lancador(params, cair={("hdbif", "lamp"): [1, 2, 9]})
    with pytest.raises(x07.TrabalhadorFalhou, match="K8"):
        x07.executar(cfg, "extrair", sistema="hdbif", base="lamp", lancador=lanc)
    assert not (raiz / "artifacts/a1/x07_comparadores/hdbif/lamp/templates.npz").exists()


# ============================================================================
# 3. Regras de falha, leituras, listas do CVRL, veredito e regra de corte
# ============================================================================

def _geo(pr, ir, dx=0.0):
    return np.array([[320.0, 240.0, pr]]), np.array([[320.0 + dx, 240.0, ir]])


@pytest.mark.parametrize("pr,ir,dx,esperado", [
    (11.999, 120, 0, "pupila_pequena"), (12.0, 120, 0, ""), (40, 15.999, 0, "iris_pequena"), (12, 16.0, 0, ""),
    (11.9, 15.9, 0, "pupila_pequena"),                     # ordem: a pupila vem antes
    (40, 401, 0, "razao_fora"), (40.1, 401, 0, ""), (96.0, 120, 0, ""), (96.1, 120, 0, "razao_fora"),
    (40, 120, 60.0, ""), (40, 120, 60.01, "centros_distantes"),
])
def test_regra_ra_nos_limites(pr, ir, dx, esperado):
    p, i = _geo(pr, ir, dx)
    lim = {"raio_pupila_minimo": 12, "raio_iris_minimo": 16, "razao_minima": 0.1, "razao_maxima": 0.8, "centros_maximo": 0.5}
    assert x07.regra_ra(np.array(["ok"]), p, i, lim)[0] == esperado
    assert trab.motivo_ra(p[0], i[0], lim) == esperado
    assert (trab.motivo_ra(p[0], i[0], lim) == "") == RecArcIris().checkQuality(p[0], i[0])


@pytest.mark.parametrize("pr,ir,dx,frac,zero,esperado", [
    (12.0, 120, 0, 0.5, False, "pupila_pequena"), (12.001, 120, 0, 0.5, False, ""),
    (40, 16.0, 0, 0.5, False, "iris_pequena"), (40, 16.001, 0, 0.5, False, "razao_fora"),
    (90.0, 120, 0, 0.5, False, ""), (90.1, 120, 0, 0.5, False, "razao_fora"),     # α = 0,75 passa; acima, não
    (40, 400, 0, 0.5, False, ""), (40, 400.1, 0, 0.5, False, "razao_fora"),
    (40, 120, 60.0, 0.5, False, ""), (40, 120, 60.1, 0.5, False, "centros_distantes"),
    (40, 120, 0, 0.5, True, "codigo_zerado"), (40, 120, 0, 0.0999, False, "mascara_pequena"),
    (40, 120, 0, 0.10, False, ""), (40, 120, 70, 0.01, True, "centros_distantes"),  # ordem dos motivos
    (float("nan"), 120, 0, 0.5, False, "geometria_invalida"),
])
def test_regra_rh_nos_limites_e_ordem(pr, ir, dx, frac, zero, esperado):
    p, i = _geo(pr, ir, dx)
    lim = {"raio_pupila_maximo_rejeitado": 12, "raio_iris_maximo_rejeitado": 16, "razao_minima": 0.1,
           "razao_maxima": 0.75, "centros_maximo": 0.5, "fracao_mascara_minima": 0.10}
    assert x07.regra_rh(np.array(["ok"]), p, i, np.array([frac]), np.array([zero]), lim)[0] == esperado


def test_regra_rh_falhas_de_leitura_vem_antes():
    p, i = _geo(5, 5)
    lim = {"raio_pupila_maximo_rejeitado": 12, "raio_iris_maximo_rejeitado": 16, "razao_minima": 0.1,
           "razao_maxima": 0.75, "centros_maximo": 0.5, "fracao_mascara_minima": 0.10}
    for st in ("excecao", "leitura", "infra"):
        assert x07.regra_rh(np.array([st]), p, i, np.array([0.0]), np.array([True]), lim)[0] == st
    assert x07.regra_ra(np.array(["leitura"]), p, i, {"raio_pupila_minimo": 12, "raio_iris_minimo": 16,
                                                      "razao_minima": 0.1, "razao_maxima": 0.8,
                                                      "centros_maximo": 0.5})[0] == "leitura"


def test_regra_va4_e_alfa_entre_075_e_080():
    lim = {"raio_pupila_maximo_rejeitado": 12, "raio_iris_maximo_rejeitado": 16, "razao_minima": 0.1,
           "razao_maxima": 0.8, "area_relativa_minima": 0.1, "centros_maximo": 0.5}
    p = np.array([[320, 240, 40.0], [320, 240, 40.0], [320, 240, 93.0], [320, 240, 130.0]])
    i = np.array([[320, 240, 120.0], [320, 240, 120.0], [320, 240, 120.0], [320, 240, 120.0]])
    anel = math.pi * (120 + 40) * (120 - 40)
    area = np.array([0.5 * anel, 0.099 * anel, 1e9, 1e9])
    assert x07.regra_va4(np.ones(4, bool), p, i, area, lim).tolist() == [False, True, False, True]
    assert x07.regra_va4(np.array([False, True, True, True]), p, i, area, lim)[0]
    assert x07.alfa_entre_075_e_080(np.ones(4, bool), p, i).tolist() == [False, False, True, False]


def test_leituras_com_mascaras_de_nan_montadas_a_mao():
    a = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float32)
    b = np.array([np.nan, 0.7, np.nan, 0.3], dtype=np.float32)
    c = np.array([0.6, np.nan, 0.4, 0.2], dtype=np.float32)
    am, cm = x07.mascarar(a, c)
    assert np.array_equal(np.isnan(am), [False, True, False, False]) and np.array_equal(np.isnan(cm), np.isnan(am))
    bm, cm2 = x07.mascarar(b, c)
    assert np.isnan(bm).tolist() == [True, True, True, False] and np.isnan(cm2).tolist() == [True, True, True, False]
    av = x07.Avaliacao.__new__(x07.Avaliacao)
    av.metricas, av.met_semregra = ("eer",), ("eer",)
    comps = av.comparacoes("thousand", {"hdbif": c, "arciris": a.copy()}, [a], b)
    nomes = {(cmp, leit) for cmp, leit, *_ in comps}
    assert {("hdbif-cnn", "reject"), ("hdbif-cnn", "comum_ac"), ("hdbif-cnn", "comum_todos"),
            ("hdbif-openiris", "reject"), ("hdbif-openiris", "comum_bc"), ("hdbif-openiris", "comum_todos")} <= nomes
    todos = [x for x in comps if x[0] == "hdbif-cnn" and x[1] == "comum_todos"][0]
    assert np.isnan(todos[2][0]).tolist() == [True, True, True, False]
    rej = [x for x in comps if x[0] == "hdbif-openiris" and x[1] == "reject"][0]
    assert rej[4] == "reject" and np.array_equal(rej[2][0], c, equal_nan=True)


def test_listas_do_cvrl_cabecalho_nome_ausente_e_linha_repetida(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("image1,image2\nS1,S2\nS1,S2\nS2,S3\n", encoding="utf-8")
    a, b, info = x07.ler_lista_cvrl(p)
    assert a.tolist() == ["S1", "S1", "S2"] and info == {"linhas": 3, "linhas_repetidas": 1}
    (tmp_path / "h.csv").write_text("a,b\nS1,S2\n", encoding="utf-8")
    with pytest.raises(x07.ErroX07, match="cabeçalho"):
        x07.ler_lista_cvrl(tmp_path / "h.csv")
    mani = ["thousand/001/L/S1", "thousand/001/L/S2", "thousand/002/L/S3"]
    m = x07.montar_pares_cvrl((a, b), (np.array(["S1"]), np.array(["S3"])), mani)
    assert m["n_ausentes"] == 0 and m["label"].tolist() == [1, 1, 1, 0]
    assert [m["image_ids"][i] for i in m["idx_a"]] == ["thousand/001/L/S1"] * 2 + ["thousand/001/L/S2", "thousand/001/L/S1"]
    assert x07.montar_pares_cvrl((a, b), (np.array(["S9"]), np.array(["S3"])), mani)["ausentes"] == ["S9"]


def test_veredito_nos_dois_lados_de_cada_tolerancia():
    for tol, pub in ((0.10, 1.3202), (0.25, 3.3814), (0.15, 0.57)):
        assert x07.veredito((pub + tol - 1e-9) / 100, pub, tol)[0] == "reproduz"
        assert x07.veredito((pub - tol + 1e-9) / 100, pub, tol)[0] == "reproduz"
        assert x07.veredito((pub + tol + 1e-6) / 100, pub, tol)[0] == "nao_reproduz"
        assert x07.veredito((pub - tol - 1e-6) / 100, pub, tol)[0] == "nao_reproduz"


@pytest.mark.parametrize("fte,n_local,n,pub,esperado", [
    (0.0135, 0, 20000, 0.43, False), (0.0137, 0, 20000, 0.43, True),       # 2 × 0,43 + 0,5 = 1,36%
    (0.0169, 0, 20000, 0.60, False), (0.0171, 0, 20000, 0.60, True),       # 1,70%
    (0.001, 20, 20000, 0.43, False), (0.001, 21, 20000, 0.43, True),       # 0,1% das imagens
    (0.9, 0, 2639, None, False), (0.0, 3, 2639, None, True),               # Interval: só a condição de infra
])
def test_aviso_de_falha_local_nos_dois_lados_de_cada_limite(fte, n_local, n, pub, esperado):
    aviso = {"fator_fte": 2.0, "acrescimo_pp": 0.5, "fracao_infra_maxima": 0.001}
    assert x07.aviso_falha_local(fte, n_local, n, pub, aviso) is esperado


def test_regra_de_corte():
    ordem = [[["hdbif", "lamp"]], [["arciris", "lamp"]], [["arciris", "interval"], ["hdbif", "interval"]],
             [["hdbif", "thousand"]]]
    n = {"thousand": 20000, "lamp": 16212, "interval": 2639}
    t = {(m, b): 0.5 for m in ("hdbif", "arciris") for b in n}
    r = x07.regra_de_corte(t, n, 24.0, ordem)
    assert r["cortados"] == ["x08 (primeiro corte do plano)"] and not r["bloco_para"]
    t = {(m, b): 1.5 for m in ("hdbif", "arciris") for b in n}   # 2 × 38.851 × 1,5 s = 32,4 h
    r = x07.regra_de_corte(t, n, 24.0, ordem)
    assert r["cortados"][1] == "hdbif/lamp" and r["T_final_h"] <= 24.0 and "arciris/thousand" in r["bracos_que_rodam"]
    t[("arciris", "thousand")] = 5.0                              # 27,8 h sozinho
    assert x07.regra_de_corte(t, n, 24.0, ordem)["bloco_para"]


def test_amostras_da_secao_4_9():
    amostras, _ = x07.amostra_de_imagens(1888937348, {"thousand": 100, "lamp": 50, "interval": 30}, 10,
                                         ["thousand", "lamp", "interval"])
    rng = np.random.default_rng(1888937348)
    assert amostras["thousand"].tolist() == sorted(rng.choice(100, 10, replace=False).tolist())
    assert amostras["lamp"].tolist() == sorted(rng.choice(50, 10, replace=False).tolist())
    # base cortada é pulada sem consumir números
    sem_lamp, _ = x07.amostra_de_imagens(1888937348, {"thousand": 100, "lamp": 50, "interval": 30}, 10,
                                         ["thousand", "interval"])
    rng = np.random.default_rng(1888937348)
    rng.choice(100, 10, replace=False)
    assert sem_lamp["interval"].tolist() == sorted(rng.choice(30, 10, replace=False).tolist())
    pares = x07.amostra_de_pares(2546276445, ["a"], lambda n: (np.arange(5), np.arange(5, 40)), 3)
    rng = np.random.default_rng(2546276445)
    assert pares["a"].tolist() == [*rng.choice(np.arange(5), 3, replace=False), *rng.choice(np.arange(5, 40), 3,
                                                                                           replace=False)]


def test_sementes_da_secao_4_9():
    assert [x07.semente_do_bloco(107, i) for i in range(4)] == [2546276445, 1888937348, 1434511533, 3720083658]
    assert [x07.semente_do_bloco(108, i) for i in range(4)] == [3341122291, 3444294554, 816734938, 1228307218]


# ============================================================================
# 4. Frases da seção 7 (cada ramo, inclusive os adversos)
# ============================================================================

def E(d, lo, hi, n=1000):
    return Estimate("eer", d, lo, hi, 0.95, 0.001, d, n, n, np.full(n, d))


LIM = {"fte_baixa": 0.01, "fte_open_iris_thousand": 0.0778}


def test_frase_7_1_tres_ramos_e_hdbif():
    r, t = x07.frase_7_1("ArcIris", 120, 20000, 80, False, LIM)
    assert r == "adverso" and "(0,60%), contra 1.556 (7,78%) do open-iris 1.11.2" in t
    assert "Das 120 imagens sem template no ArcIris, 80 também ficam sem template no open-iris." in t
    r, t = x07.frase_7_1("ArcIris", 200, 20000, 0, False, LIM)
    assert r == "neutro" and "menos que o open-iris (7,78%) e mais que 1%" in t
    r, t = x07.frase_7_1("HDBIF", 1556, 20000, 900, True, LIM)
    assert r == "favoravel" and "tanto quanto o open-iris (7,78%) ou mais" in t
    assert "o programa em Python não rejeita nenhuma imagem" in t
    assert x07.frase_7_1("X", 1555, 20000, 0, False, LIM)[0] == "neutro"


def test_frase_7_2_eer_e_fnmr_tres_ramos_e_limite_de_1pp():
    r, t = x07.frase_7_2("ArcIris", E(-0.007, -0.009, -0.005), "eer", 0.006)
    assert r == "adverso" and "A − B = −11,74 p.p. [−12,93; −10,59]) não se repete" in t
    assert "ArcIris − A = −0,70 p.p. [−0,90; −0,50]" in t and "O limite superior do intervalo fica abaixo de 1 p.p." in t
    assert t.endswith("Nenhum teste novo é feito e a decisão registrada do E1 não muda.")
    r, t = x07.frase_7_2("HDBIF", E(0.012, 0.011, 0.014), "eer", 0.005)
    assert r == "favoravel" and "A falha de extração do HDBIF é de 0,50%" in t
    assert "O limite inferior do intervalo fica acima de 1 p.p." in t
    r, t = x07.frase_7_2("HDBIF", E(0.012, 0.005, 0.02), "eer", 0.05)
    assert "Parte da diferença vem dos pares sem escore do HDBIF" in t
    assert "O limite inferior do intervalo fica abaixo de 1 p.p. O limite superior do intervalo fica acima de 1 p.p." in t
    r, t = x07.frase_7_2("HDBIF", E(0.001, -0.002, 0.004), "eer", 0.05)
    assert r == "neutro" and "Os dados não separam A do HDBIF nesta leitura." in t
    r, t = x07.frase_7_2("ArcIris", E(-0.02, -0.03, -0.01), "fnmr@fmr=0.001", 0.006)
    assert r == "adverso" and "a FNMR em FMR de 0,1% do ArcIris ficou abaixo da FNMR em FMR de 0,1% de A" in t
    assert "No E1, A − B = −3,16 p.p. [−4,43; −1,92] na FNMR em FMR de 0,1%." in t and "1 p.p." not in t


def test_frase_7_3_e_7_4():
    assert x07.frase_7_3("ArcIris", E(-0.005, -0.008, -0.002), "eer")[1].endswith(
        "como já acontecia com o open-iris (A − B = +1,25 p.p. [1,04; 1,47] nos pares em comum).")
    assert "(no EER, A − B = +1,25 p.p." in x07.frase_7_3("ArcIris", E(-0.005, -0.008, -0.002), "fnmr@fmr=0.001")[1]
    assert x07.frase_7_3("HDBIF", E(0.01, 0.005, 0.02), "eer")[1].endswith("A erra menos que o HDBIF nesta base.")
    assert "o intervalo contém zero" in x07.frase_7_3("HDBIF", E(0.0, -0.01, 0.01), "eer")[1]
    t = x07.frase_7_4("HDBIF", E(-0.1, -0.12, -0.08), E(0.02, 0.01, 0.03))
    assert "fica abaixo do do open-iris" in t and ": acima." in t and "O sinal muda com a leitura" in t
    t = x07.frase_7_4("HDBIF", E(0.0, -0.1, 0.1), E(0.02, 0.01, 0.03))
    assert "sem separação do do open-iris" in t and "O sinal muda" not in t


def test_frase_7_5_todos_os_ramos():
    adv = x07.ItemSintese("ArcIris", True, "adverso", E(-0.007, -0.009, -0.005))
    fav = x07.ItemSintese("HDBIF", True, "favoravel", E(0.012, 0.01, 0.014))
    neu = x07.ItemSintese("HDBIF", True, "neutro", E(0.0, -0.01, 0.01))
    base = dict(frases_7_1_adversas=[], linhas_7_3=[], contagem_7_3={}, mudancas_7_12=[], frases_7_11=[])
    t = x07.frase_7_5([adv, x07.ItemSintese("HDBIF", True, "adverso", E(-0.01, -0.02, -0.005))], **base)
    assert "A teve EER maior que todos com a política reject" in t
    t = x07.frase_7_5([adv, fav], **base)
    assert "O resultado depende do comparador" in t and "maior que ArcIris e menor que HDBIF" in t
    t = x07.frase_7_5([adv, neu], **base)
    assert "sem separação de HDBIF" in t
    t = x07.frase_7_5([neu, fav], **base)
    assert "em nenhum dos 2 comparadores adicionais" in t and "Não permite dizer que A erra menos" in t
    t = x07.frase_7_5([fav, x07.ItemSintese("ArcIris", True, "favoravel", E(0.01, 0.005, 0.02))], **base)
    assert "A teve EER menor que os 2 comparadores" in t and "Isto vale para HDBIF e ArcIris" in t
    nenhum = x07.frase_7_5([x07.ItemSintese("ArcIris", False), x07.ItemSintese("HDBIF", False)], **base)
    assert "Nenhum comparador novo entrou na síntese" in nenhum and "não responde ao bloqueio 2" in nenhum
    assert "A decisão registrada do E1 (A contra o open-iris 1.11.2, política reject, margem de 1 p.p.) não muda." in t


@pytest.mark.parametrize("est,direcao,texto,extra", [
    (E(-0.01, -0.02, -0.005), "maior", "intervalo abaixo de zero", "Mesmo errando mais que o publicado"),
    (E(0.0, -0.01, 0.01), "maior", "intervalo contém zero", None),
    (E(0.02, 0.01, 0.03), "maior", "intervalo acima de zero", "A vantagem de A sobre o HDBIF local não vale"),
    (E(0.02, 0.01, 0.03), "menor", "intervalo acima de zero", None),
])
def test_comparador_fora_da_contagem_nunca_some_da_sintese(est, direcao, texto, extra):
    fora = x07.ItemSintese("HDBIF", True, x07.rotulo_de(est.ci_low, est.ci_high), est, fora_da_contagem=True,
                           direcao_local=direcao)
    dentro = x07.ItemSintese("ArcIris", True, "adverso", E(-0.007, -0.009, -0.005))
    t = x07.frase_7_5([dentro, fora], [], [], {}, [], [])
    assert "O HDBIF ficou fora da contagem porque a instalação local não reproduziu o valor publicado" in t
    assert f"EER local {direcao} que o publicado no CASIA-Iris-Thousand" in t and texto in t
    assert "Com 1 comparadores segmentados além do open-iris" in t
    if extra:
        assert extra in t


def test_frase_7_6_interval_e_lamp():
    t = x07.frase_7_6("interval", "HDBIF", 0.05, 0.1694, 0.016, E(-0.1, -0.12, -0.08), "hdbif")
    assert t.startswith("No CASIA-Iris-Interval, o HDBIF teve EER de 5,00% com reject, contra 16,94% de A")
    assert "Fora do sensor de treino, A erra mais que o HDBIF." in t and x07.FRASES_F["F1"] in t
    assert "a comparação com A não é entre sistemas que nunca viram a base" in t and "320×280" in t
    t = x07.frase_7_6("lamp", "ArcIris", 0.08, 0.0593, 0.03, E(0.02, 0.01, 0.03), "arciris")
    assert "Fora do sensor de treino, A erra menos que o ArcIris." in t and "F1" not in t and "320×280" not in t


def test_frase_7_7_reproduz_nao_reproduz_e_nao_aplicavel():
    v = {"veredito": "reproduz", "eer_local": 0.0135, "eer_publicado": 1.3202, "diferenca_pp": 0.0298}
    t = x07.frase_7_7("arciris", "thousand", v, "Tabela IV, coluna Python", 0.10)
    assert "o ArcIris local deu EER de 1,35% em CASIA-Iris-Thousand, contra 1,3202% publicados" in t
    assert t.endswith("dentro da tolerância de 0,10 p.p. fixada antes.")
    v = {"veredito": "nao_reproduz", "eer_local": 0.05, "eer_publicado": 3.3814, "diferenca_pp": 1.6186}
    t = x07.frase_7_7("hdbif_semregra", "lamp", v, "Tabela III, coluna Python", 0.25)
    # ADENDO 2 (regra corrigida 3 do X07): o qualificador vai entre vírgulas, depois de "local".
    assert "o HDBIF local, sem a regra de falha deste plano, deu EER de 5,00% em CASIA-Iris-Lamp" in t
    assert "fora da tolerância de 0,25 p.p." in t
    assert ("O HDBIF local, sem a regra de falha deste plano, erra mais que o publicado; a comparação com A fica "
            "enviesada a favor de A.") in t
    assert "deste plano local" not in t
    v = {"veredito": "nao_reproduz", "eer_local": 0.001, "eer_publicado": 0.57, "diferenca_pp": -0.47}
    t = x07.frase_7_7("openiris", "thousand", v, "Tabela VII", 0.15)
    assert "enviesada contra A." in t and "não informa a versão que usou" in t
    assert x07.frase_7_7("arciris", "lamp", {"veredito": "nao_aplicavel", "motivo": "3 nomes"}, "", None) == \
        "A conferência externa de CASIA-Iris-Lamp não foi feita: 3 nomes."


def test_frases_7_8_7_9_7_11_e_7_12():
    t = x07.frase_7_8(0.03, 0.035, E(0.01, 0.005, 0.015), E(0.015, 0.01, 0.02))
    assert "passa de 3,00% (com a regra) para 3,50% (sem ela)" in t and "é o mesmo nas duas leituras" in t
    assert "muda com a regra de falha" in x07.frase_7_8(0.03, 0.035, E(0.01, 0.005, 0.015), E(0.0, -0.01, 0.01))
    f = Estimate("fmr", 0.001, 0.0008, 0.0012, 0.95, 0, 0, 10, 10, np.zeros(10))
    assert "FMR de 0,10% [0,08; 0,12]" in x07.frase_7_9("ArcIris", f, f)
    assert "não teve limiar finito em Fold 2" in x07.frase_7_9("ArcIris", None, None, [1])
    rep, t = x07.frase_7_11("HDBIF", "favoravel", "adverso", 0.05)
    assert rep and "o padrão do E1 se repete" in t
    assert "nas duas leituras" in x07.frase_7_11("X", "adverso", "adverso", 0.05)[1]
    assert "A erra menos que o X nas duas leituras" in x07.frase_7_11("X", "favoravel", "favoravel", 0.05)[1]
    rep, t = x07.frase_7_11("X", "neutro", "adverso", 0.004)
    assert not rep and "neutro com reject e adverso nos pares" in t and "não tem como aparecer com ele" in t
    muda, t = x07.frase_7_12("ArcIris", "reject", E(0.001, -0.002, 0.004), E(-0.01, -0.02, -0.005), 0.0, 0.0, 0.013, 0.014)
    assert muda and "O EER de A passa de 2,02% para 2,58% (valores já publicados" in t and "muda quando" in t
    muda, t = x07.frase_7_12("ArcIris", "comum_ac", E(-0.01, -0.02, -0.005), E(-0.01, -0.02, -0.005), 0.017, 0.022,
                             0.013, 0.014)
    assert not muda and "nos pares que o ArcIris compara" in t and "de 1,70% para 2,20%" in t and "publicados" not in t


def test_intervalo_com_replicas_invalidas_nao_recebe_frase_de_sinal():
    e = Estimate("eer", -0.01, -0.02, -0.005, 0.95, 0.001, -0.01, 1000, 990, np.full(1000, -0.01))
    r, t = x07.frase_7_2("ArcIris", e, "eer", 0.006)
    assert r == "sem_intervalo" and "990 réplicas válidas de 1000 e não recebe frase de sinal" in t
    assert "abaixo de zero" not in t and t.endswith("a decisão registrada do E1 não muda.")
    assert "não recebe frase de sinal" in x07.frase_7_3("ArcIris", e, "eer")[1]
    assert "não recebe frase de sinal" in x07.frase_7_4("ArcIris", e, E(0.01, 0.005, 0.02))
    assert "não recebe frase de sinal" in x07.frase_7_6("lamp", "ArcIris", 0.01, 0.06, 0.03, e, "arciris")
    item = x07.ItemSintese("ArcIris", True, "sem_intervalo", e)
    t = x07.frase_7_5([item, x07.ItemSintese("HDBIF", True, "favoravel", E(0.012, 0.01, 0.014))], [], [], {}, [], [])
    assert "o ArcIris não entra nos ramos desta síntese" in t and "A teve EER menor que os 1 comparadores" in t
    assert x07.rotulo_ic(e, "eer", 1000, "fnmr@fmr=0.0001") == "ilustrativo"
    assert x07.rotulo_ic(E(-0.01, -0.02, -0.005), "fnmr@fmr=0.0001", 1000, "fnmr@fmr=0.0001") == "ilustrativo"
    assert x07.rotulo_ic(E(-0.01, -0.02, -0.005), "eer", 1000, "fnmr@fmr=0.0001") == "abaixo_de_zero"


def test_comparador_que_reproduz_numa_base_e_nao_na_outra_entra_com_aviso():
    i = x07.ItemSintese("HDBIF", True, "favoravel", E(0.012, 0.01, 0.014), bases_nao_reproduz=["lamp"])
    t = x07.frase_7_5([i], [], [], {}, [], [])
    assert "A teve EER menor que os 1 comparadores" in t
    assert "O HDBIF entra na contagem com o aviso: a instalação local não reproduziu o valor publicado em " \
           "CASIA-Iris-Lamp." in t
    s = x07.ItemSintese("ArcIris", True, "adverso", E(-0.01, -0.02, -0.005), sem_veredito=True)
    assert "instalação não conferida contra a fonte" in x07.frase_7_5([s], [], [], {}, [], [])


def test_palavras_proibidas_e_reservadas():
    assert x07.conferir_palavras("O ArcIris é robusto e não inferior.") == ["não inferior", "robusto"]
    assert x07.conferir_palavras("Não é análise confirmatória.") == []


# ============================================================================
# 5. Trabalhador (com classes de mentira no lugar das de terceiros)
# ============================================================================

def _pasta_metodo(tmp_path):
    raiz = tmp_path / "cvrl"
    pasta = raiz / "methods" / "M" / "Python"
    (pasta / "modules").mkdir(parents=True)
    (pasta / "m.py").write_text("x = 1\n", encoding="utf-8")
    (pasta / "modules" / "irisRecognition.py").write_text(
        "from modules.network import valor\n\nclass irisRecognition:\n    def __init__(self, cfg):\n"
        "        self.v = valor\n", encoding="utf-8")
    (pasta / "modules" / "network.py").write_text("valor = 7\n", encoding="utf-8")
    (pasta / "modules" / "utils.py").write_text("import sklearn\n", encoding="utf-8")
    arquivos = [{"caminho": str(p.relative_to(raiz)), "bytes": p.stat().st_size,
                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(pasta.rglob("*.py"))]
    return raiz, pasta, arquivos


def test_trabalhador_guarda_de_hash_e_de_py_a_mais(tmp_path):
    raiz, pasta, arquivos = _pasta_metodo(tmp_path)
    assert all(r["ok"] for r in trab.conferir_arquivos(raiz, arquivos))
    permitidos = ["m.py", "modules/irisRecognition.py", "modules/network.py", "modules/utils.py"]
    assert trab.conferir_pasta_do_metodo(pasta, permitidos)["ok"]
    (pasta / "modules" / "network.py").write_text("valor = 8\n", encoding="utf-8")
    with pytest.raises(trab.GuardaFalhou, match="não conferem"):
        trab.conferir_arquivos(raiz, arquivos)
    (pasta / "modules" / "json.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(trab.GuardaFalhou, match="a mais"):
        trab.conferir_pasta_do_metodo(pasta, permitidos)
    (pasta / "modules" / "json.py").unlink()
    (pasta / "modules" / "__pycache__").mkdir()
    with pytest.raises(trab.GuardaFalhou, match="proibidos"):
        trab.conferir_pasta_do_metodo(pasta, permitidos)


def test_trabalhador_importa_so_irisrecognition_e_deixa_utils_fora(tmp_path, monkeypatch):
    raiz, pasta, _ = _pasta_metodo(tmp_path)
    for n in [n for n in sys.modules if n == "modules" or n.startswith("modules.")]:
        monkeypatch.delitem(sys.modules, n)
    caminho = list(sys.path)
    try:
        classe, info = trab.importar_classe(pasta)
        assert classe({}).v == 7
        assert info["modulos_carregados"] == ["modules", "modules.irisRecognition", "modules.network"]
        assert sys.path[-1] == os.path.realpath(pasta) and sys.path[:len(caminho)] == caminho   # no FIM
        assert trab.conferir_modulos_depois_da_carga() == ["modules", "modules.irisRecognition", "modules.network"]
        import modules.utils  # noqa: F401  (simula o carregamento proibido; o sklearn falso não existe)
    except ImportError:
        pass
    finally:
        sys.path[:] = caminho
    if "modules.utils" in sys.modules:
        with pytest.raises(trab.GuardaFalhou, match="modules.utils"):
            trab.conferir_modulos_depois_da_carga()
    for n in [n for n in sys.modules if n == "modules" or n.startswith("modules.")]:
        del sys.modules[n]
    # um "modules" já carregado antes da importação é recusado
    monkeypatch.setitem(sys.modules, "modules", type(sys)("modules"))
    with pytest.raises(trab.GuardaFalhou, match="já estava carregado"):
        trab.importar_classe(pasta)


def test_trabalhador_guarda_de_rede_e_de_escrita():
    def negar(*_a, **_k):
        raise PermissionError(1, "Operation not permitted")

    r = trab.testar_sandbox({"escrita": "/x", "leitura": "/y", "porta": 9}, conectar=negar, abrir=negar)
    assert r["ok"] and r["rede"].startswith("PermissionError")

    def recusar(*_a, **_k):
        raise ConnectionRefusedError(61, "refused")

    r = trab.testar_sandbox({"escrita": "/x", "leitura": "/y", "porta": 9}, conectar=recusar, abrir=negar)
    assert not r["ok"] and r["rede"].startswith("ConnectionRefusedError")
    r = trab.testar_sandbox({"escrita": "/x", "leitura": "/y", "porta": 9}, conectar=negar, abrir=lambda *a: "ok")
    assert not r["ok"] and r["escrita_fora"] == "gravou"


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(), reason="só no macOS")
def test_perfil_do_sandbox_exec_nega_rede_escrita_e_leitura(tmp_path):
    """O perfil da seção 4.3 com o Python do projeto e pastas-canário (sem torch e sem tocar em secrets/)."""
    art = tmp_path / "art" / "a1" / "x07_comparadores"
    tmp = art / "tmp"
    can = tmp / "canario_leitura"
    can.mkdir(parents=True)
    (can / "canario.txt").write_text("canário\n", encoding="utf-8")
    perfil = x07.perfil_sandbox(art, tmp_path, can)
    assert "(deny network*)" in perfil and f'(subpath "{os.path.realpath(art)}")' in perfil
    script = tmp_path / "s.py"
    script.write_text(
        "import json, sys\nsys.path.insert(0, sys.argv[1])\nimport x07_cvrl_trabalhador as t\n"
        "print(json.dumps(t.testar_sandbox(json.loads(sys.argv[2]))))\n", encoding="utf-8")
    can_d = {"escrita": str(Path(os.path.realpath(art)).parent / "fora.txt"), "leitura": str(can / "canario.txt"),
             "permitida": str(tmp / "ok.txt"), "porta": 9}
    r = subprocess.run(["/usr/bin/sandbox-exec", "-p", perfil, sys.executable, str(script),
                        str(Path(trab.__file__).parent), json.dumps(can_d)], capture_output=True, text=True, timeout=60,
                       env={"PATH": "/usr/bin:/bin", "TMPDIR": str(tmp) + "/"}, cwd=str(tmp))
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["ok"], res
    assert not (Path(os.path.realpath(art)).parent / "fora.txt").exists()


def _manifesto_falso(tmp_path, n=9):
    linhas = []
    for i in range(n):
        dados = _png(1, i // 3, i % 3, i)
        p = tmp_path / "raw" / f"i{i}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(dados)
        linhas.append({"image_id": f"thousand/00{i // 6}/L/S500{i}", "rel_path": f"i{i}.png",
                       "content_sha256": hashlib.sha256(dados).hexdigest()})
    return linhas


def test_trabalhador_retomada_por_bloco_e_motivos_excecao_leitura_e_infra(tmp_path):
    man = _manifesto_falso(tmp_path)
    man[4]["content_sha256"] = "0" * 64       # hash diferente do manifesto: leitura
    (tmp_path / "raw" / "i5.png").unlink()   # arquivo ausente: leitura
    proc = trab.ProcessadorArcIris(RecArcIris(), {"raio_pupila_minimo": 12, "raio_iris_minimo": 16, "razao_minima": 0.1,
                                                  "razao_maxima": 0.8, "centros_maximo": 0.5})
    saida = tmp_path / "out"
    r = trab.extrair_blocos(proc, man, list(range(9)), tmp_path / "raw", saida, tamanho_bloco=4, infra=[7])
    assert r == {"n_blocos": 3, "feitos": 3, "pulados": 0, "n_imagens": 9}
    b = x07.ler_blocos(saida, 9, 4)
    assert b["motivo"][4] == "leitura" and b["motivo"][5] == "leitura" and b["motivo"][7] == "infra"
    assert not (saida / "blocos" / "em_andamento.json").exists()
    # retomada: blocos prontos são pulados
    (saida / "blocos" / "bloco_00001.npz").unlink()
    r = trab.extrair_blocos(proc, man, list(range(9)), tmp_path / "raw", saida, tamanho_bloco=4, infra=[7])
    assert r["feitos"] == 1 and r["pulados"] == 2

    class Explode:
        metodo = "hdbif"

        def processar(self, dados):
            raise ValueError("forma inesperada")

    r = trab.extrair_blocos(Explode(), man[:2], [0, 1], tmp_path / "raw", tmp_path / "out2", tamanho_bloco=4)
    b = x07.ler_blocos(tmp_path / "out2", 2, 4)
    assert b["status"].tolist() == ["excecao", "excecao"] and "forma inesperada" in b["erro"][0]


def test_trabalhador_regra_ra_recalculada_diferente_de_checkquality_para(tmp_path):
    class Mentirosa(RecArcIris):
        def checkQuality(self, pxyr, ixyr):
            return True

    man = _manifesto_falso(tmp_path, 3)
    proc = trab.ProcessadorArcIris(Mentirosa(), {"raio_pupila_minimo": 12, "raio_iris_minimo": 16, "razao_minima": 0.1,
                                                 "razao_maxima": 0.8, "centros_maximo": 0.5})
    ESPECIAIS_A[(1, 0, 1)] = ((320.0, 240.0, 5.0), (322.0, 241.0, 120.0))
    try:
        with pytest.raises(trab.GuardaFalhou, match="checkQuality"):
            trab.extrair_blocos(proc, man, [0, 1, 2], tmp_path / "raw", tmp_path / "o", tamanho_bloco=3)
    finally:
        del ESPECIAIS_A[(1, 0, 1)]


def test_trabalhador_torch_load_sempre_weights_only_e_inspecao_de_pickle(tmp_path, monkeypatch):
    class TorchFalso:
        def __init__(self):
            self.recebidos = []

        def load(self, *a, **k):
            self.recebidos.append(k.get("weights_only"))
            return {}

    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    t = TorchFalso()
    chamadas = trab.proteger_torch_load(t)
    t.load("a.pth", map_location="cpu", weights_only=False)
    t.load("b.pth")
    assert t.recebidos == [True, True] and [c["weights_only_pedido"] for c in chamadas] == [False, None]
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in os.environ
    import pickle
    import zipfile

    z = tmp_path / "p.pth"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("archive/data.pkl", pickle.dumps({"a": __import__("collections").OrderedDict()}, protocol=2))
        f.writestr("archive/version", "3")
    info = trab.inspecionar_peso(z)
    assert info["formato"] == "zip" and "collections.OrderedDict" in info["globais"]["archive/data.pkl"]


def test_trabalhador_recusa_sem_python_isolado(tmp_path):
    if sys.flags.isolated:
        pytest.skip("pytest rodando com -I")
    with pytest.raises(trab.GuardaFalhou, match="python -I"):
        trab.conferir_isolamento(tmp_path)


def test_trabalhador_casamento_original_nas_amostras(tmp_path):
    rng = np.random.default_rng(3)
    codes = np.stack([cas.empacotar_codigo(rng.random((5, 48, 512)) < 0.5) for _ in range(3)])
    masks = np.stack([cas.empacotar_mascara(np.where(rng.random((64, 512)) < 0.8, 255, 0).astype(np.uint8))
                      for _ in range(3)])
    r = trab.casar_amostra("hdbif", RecHDBIF(), {"codes": codes, "masks": masks}, np.array([0, 1]), np.array([1, 2]))
    d, s = cas.distancias_hdbif(cas.palavras_hdbif(codes, masks), np.array([0, 1]), np.array([1, 2]))
    assert np.array_equal(r["d"], d) and np.array_equal(r["deslocamento"], s)
    v = rng.standard_normal((3, 512)).astype(np.float32)
    r = trab.casar_amostra("arciris", RecArcIris(), {"vectors": v}, np.array([0, 1]), np.array([1, 2]))
    dd, _, _ = cas.distancias_arciris(v, np.array([0, 1]), np.array([1, 2]))
    # ADENDO 2 (regra corrigida 1 do X07): d vem da chamada em float64; d_float32, da chamada como gravados.
    assert set(r) == set(x07.CHAVES_CASAMENTO_ARCIRIS)
    assert np.max(np.abs(r["d"] - dd)) <= 1e-12 and not r["erro_acos"].any()
    assert np.max(np.abs(r["d_float32"] - dd)) <= 1e-6 and not r["erro_acos_float32"].any()


# ============================================================================
# 5. Acréscimos da verificação de 20/11/2026 (agente de IA)
# ============================================================================

def test_conferencia_externa_nao_apaga_veredito_ja_gravado(projeto, monkeypatch):
    """Seção 9: um veredito já gravado não é apagado; rodar a etapa de novo é recusado e nada muda."""
    _congelar(monkeypatch, projeto["raiz"])
    res = projeto["raiz"] / "results" / "a1" / "x07_comparadores"
    antes = {n: hashlib.sha256((res / n).read_bytes()).hexdigest()
             for n in ("conferencia_externa.json", "conferencia_externa.csv")}
    with pytest.raises(x07.TravaRecusou, match="não é apagado"):
        x07.executar(projeto["cfg"], "conferencia_externa", lancador=projeto["lancador"],
                     verificador_pip=lambda ex: {"codigo": 0, "saida": ""})
    for n, h in antes.items():
        assert hashlib.sha256((res / n).read_bytes()).hexdigest() == h, n


def test_pontuar_openiris_usa_no_maximo_4_threads(projeto, monkeypatch):
    """Seção 9: a etapa conferencia_externa usa até 4 threads (o padrão do perfil usaria até 8)."""
    from irisauth.baseline import hamming

    usadas = []
    original = hamming.score_pairs

    def espiao(*a, **k):
        usadas.append(k.get("threads"))
        return original(*a, **k)

    monkeypatch.setattr(hamming, "score_pairs", espiao)
    p = layout.load_pairs(projeto["cfg"], "lamp_all")
    s8 = x07.pontuar_openiris(projeto["cfg"], "lamp", p.image_ids, p.idx_a, p.idx_b, threads=8)
    s1 = x07.pontuar_openiris(projeto["cfg"], "lamp", p.image_ids, p.idx_a, p.idx_b, threads=1)
    assert usadas == [4, 1]
    assert np.array_equal(s8, s1, equal_nan=True)


def test_relatorio_zero_erro_observado_e_ressalvas_das_figuras(projeto):
    """Seção 4.8 (taxa pontual zero: 'zero erro observado' e o número de comparações) e seção 6 (F1 a F6 nas figuras)."""
    rel = (projeto["raiz"] / "results" / "a1" / "x07_comparadores" / "relatorio.md").read_text(encoding="utf-8")
    fb = _ler_csv(projeto["raiz"] / "results" / "a1" / "x07_comparadores" / "falhas_por_base.csv")
    zeros = [r for r in fb if r["motivo"] == "total" and float(r["taxa"]) == 0.0]
    assert zeros, "o projeto fabricado tem sistema e base sem falha"
    for r in zeros:
        assert f"| {r['sistema']} | {r['base']} | {int(r['n_imagens'])} | 0 | 0,00 | zero erro observado " in rel
    for f in ("det_thousand.png", "diferencas_eer.png", "falhas.png"):
        assert f"{f}: ressalvas F" in rel


def test_relatorio_traz_tabelas_vii_e_viii_ao_lado_sem_veredito(projeto):
    """Seção 4.10: os valores das Tabelas VII e VIII do artigo vão ao lado, sem veredito."""
    rel = (projeto["raiz"] / "results" / "a1" / "x07_comparadores" / "relatorio.md").read_text(encoding="utf-8")
    assert "| Sistema | Base | EER omit (%) | Tabela VII (%) | EER reject (%) | Tabela VIII (%) |" in rel
    for v in ("3,26", "1,43", "1,32", "0,7", "11,31", "2,88", "3,51", "1,6", "1,69", "1,16"):
        assert f"| {v} |" in rel, v


# ============================================================================
# 6. ADENDO 2 (seção 8 de PLANO.md, "Regras corrigidas do X07"): I11, perfil do sandbox e redação da seção 7.7.
#    Testes escritos por agente de IA, só com dados fabricados.
# ============================================================================

def _pares_no_angulo(rng, n, theta, dim=512, escala=3.0):
    """``2n`` vetores fabricados em float32: a linha ``k`` e a linha ``n + k`` fazem ângulo ``theta`` (norma ``escala``)."""
    u = rng.standard_normal((n, dim))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = rng.standard_normal((n, dim))
    w -= (w * u).sum(axis=1, keepdims=True) * u
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    v = math.cos(theta) * u + math.sin(theta) * w
    return (escala * np.concatenate([u, v])).astype(np.float32)


def test_adendo2_trabalhador_i11_float64_reproduz_o_projeto_e_float32_nao():
    """Regra corrigida 1: perto de ângulo zero, matchVectors em float32 passa de 1e-6 rad sem defeito no casador; com
    cópias em float64, a mesma função fica a menos de 1e-9 rad do arccos do projeto."""
    assert trab.VERSAO_TRABALHADOR == 2
    rng = np.random.default_rng(20261121)
    n = 200
    vec = _pares_no_angulo(rng, n, 0.01)
    ia, ib = np.arange(n), np.arange(n, 2 * n)
    r = trab.casar_amostra("arciris", RecArcIris(), {"vectors": vec}, ia, ib)
    dd, n_clip, n_nf = cas.distancias_arciris(vec, ia, ib)
    assert n_clip == 0 and n_nf == 0
    assert not r["erro_acos"].any() and np.isfinite(r["d"]).all()
    assert np.max(np.abs(r["d"] - dd)) <= 1e-9
    assert np.max(np.abs(r["d_float32"][~r["erro_acos_float32"]] - dd[~r["erro_acos_float32"]])) > 1e-6


class _RecQueAnota(RecArcIris):
    """``matchVectors`` falsa que guarda os argumentos e lança ``ValueError`` onde o teste pede."""

    def __init__(self, falha64=(), falha32=()):
        self.args = []
        self.falha = {np.dtype(np.float64): set(falha64), np.dtype(np.float32): set(falha32)}

    def matchVectors(self, v1, v2):
        self.args.append((v1, v2))
        if int(v1[0]) in self.falha[np.asarray(v1).dtype]:
            raise ValueError("math domain error")
        return super().matchVectors(v1, v2)


def test_adendo2_trabalhador_copias_em_float64_sem_renormalizar_e_valueerror_por_chamada():
    rng = np.random.default_rng(7)
    vec = (3.0 * rng.standard_normal((6, 512))).astype(np.float32)
    vec[:, 0] = np.arange(6, dtype=np.float32)   # a primeira posição identifica a linha
    ia, ib = np.array([0, 1, 2]), np.array([3, 4, 5])
    rec = _RecQueAnota(falha64={0}, falha32={1})
    r = trab.casar_amostra("arciris", rec, {"vectors": vec}, ia, ib)
    # duas chamadas por par: primeiro com as cópias em float64, depois com os vetores como gravados
    assert len(rec.args) == 6
    for k in range(3):
        a64, b64 = rec.args[2 * k]
        a32, b32 = rec.args[2 * k + 1]
        assert a64.dtype == np.float64 and b64.dtype == np.float64
        assert a32.dtype == np.float32 and b32.dtype == np.float32
        assert np.array_equal(a64, vec[ia[k]].astype(np.float64)) and np.array_equal(b64, vec[ib[k]].astype(np.float64))
        assert not np.shares_memory(a64, vec) and not np.shares_memory(b64, vec)
        assert np.array_equal(a32, vec[ia[k]]) and np.array_equal(b32, vec[ib[k]])
        assert float(np.linalg.norm(a64)) > 2.0     # sem renormalizar
    assert r["erro_acos"].tolist() == [True, False, False]
    assert r["erro_acos_float32"].tolist() == [False, True, False]
    assert np.isnan(r["d"][0]) and np.isfinite(r["d"][1:]).all()
    assert np.isnan(r["d_float32"][1]) and np.isfinite(r["d_float32"][[0, 2]]).all()


def test_adendo2_descricao_float32_e_notacao_cientifica():
    dp = np.array([0.1, 0.2, 0.3, np.nan])
    d32 = np.array([0.1 + 2e-6, 0.2, 0.3 + 5e-7, 0.4])
    d = x07.descricao_float32_i11(dp, d32, np.array([True, True, False, True]), 1e-6)
    assert d["pares_comparados"] == 2 and d["pares_acima_da_tolerancia"] == 1
    assert d["maior_diferenca_rad"] == pytest.approx(2e-6, abs=1e-15) and d["angulo_do_par_rad"] == 0.1
    vazio = x07.descricao_float32_i11(dp, d32, np.zeros(4, dtype=bool), 1e-6)
    assert vazio == {"pares_comparados": 0, "maior_diferenca_rad": None, "angulo_do_par_rad": None,
                     "pares_acima_da_tolerancia": 0, "tolerancia_rad": 1e-6}
    arr = x07.arrays_da_descricao_float32([("lamp_all", {**d, "pulados_erro_acos": 3}),
                                          ("interval_all", {**vazio, "pulados_erro_acos": 0})],
                                         {**d, "pulados_erro_acos": 3})
    assert arr["float32_conjuntos"].tolist() == ["lamp_all", "interval_all"]
    assert arr["float32_pares_acima_da_tolerancia"].tolist() == [1, 0]
    assert arr["float32_pulados_erro_acos"].tolist() == [3, 0]
    assert np.isnan(arr["float32_maior_diferenca_rad"][1]) and int(arr["float32_base_pares_comparados"]) == 2
    assert x07.fmt_cientifico(6.9e-7) == "6,90e-7" and x07.fmt_cientifico(1e-6) == "1,00e-6"
    assert x07.fmt_cientifico(0.0) == "0" and x07.fmt_cientifico(None) == "n/d"
    assert x07.fmt_cientifico(-3.2e-5) == "−3,20e-5"


class _RecComDesvio(RecArcIris):
    """``matchVectors`` falsa que soma um desvio fixo conforme o tipo dos argumentos."""

    def __init__(self, desvio64=0.0, desvio32=0.0):
        self.desvio = {np.dtype(np.float64): desvio64, np.dtype(np.float32): desvio32}
        self.tipos = []

    def matchVectors(self, v1, v2):
        self.tipos.append(np.asarray(v1).dtype)
        return super().matchVectors(v1, v2) + self.desvio[np.asarray(v1).dtype]


class _LancadorI11(Lancador):
    """O trabalhador de mentira com outra ``matchVectors`` no casamento do ArcIris; ``formato_antigo`` imita a versão 1."""

    def __init__(self, params, rec, formato_antigo=False):
        super().__init__(params)
        self.rec = rec
        self.formato_antigo = formato_antigo

    def __call__(self, ex, pedido, log_path):
        if pedido["modo"] != "casar" or pedido["metodo"] != "arciris":
            return super().__call__(ex, pedido, log_path)
        saida = Path(pedido["saida"])
        saida.mkdir(parents=True, exist_ok=True)
        assert comum._dentro(saida, ex.dir_artefatos)
        with np.load(pedido["templates"], allow_pickle=False) as z:
            t = {"vectors": z["vectors"]}
        with np.load(pedido["amostra"], allow_pickle=False) as z:
            ia, ib = z["ia"], z["ib"]
        r = trab.casar_amostra("arciris", self.rec, t, ia, ib)
        if self.formato_antigo:
            r = {"d": r["d_float32"], "erro_acos": r["erro_acos_float32"]}
        trab.gravar_npz(saida / "casamento_original.npz", **r)
        resp = {"ok": True, "memoria_max_bytes": 1}
        trab.gravar_json(saida / "resposta.json", resp)
        return 0, resp


def _i11_em_rascunho(projeto, tmp_path, lancador):
    """I10 e I11 só do ArcIris, numa pasta de rascunho, com os templates do projeto fabricado (que não mudam)."""
    art = projeto["raiz"] / "artifacts" / "a1" / "x07_comparadores"
    tmpl = {("arciris", b): x07.ler_templates(art / "arciris" / b / "templates.npz", "arciris", b) for b in x07.BASES}
    ex = x07.ExecucaoX07(projeto["cfg"], "controles", rascunho=tmp_path / "rascunho")
    ex.lancador = lancador
    return ex, x07.controles_i10_i11(ex, tmpl)


def test_adendo2_i11_diferenca_em_float32_nao_para_e_fica_no_artefato(projeto, tmp_path):
    rec = _RecComDesvio(desvio32=1e-3)
    ex, resumo = _i11_em_rascunho(projeto, tmp_path, _LancadorI11(projeto["params"], rec))
    i11 = [c for c in ex.controles if c["nome"].startswith("I11")]
    assert i11 and all(c["ok"] for c in i11)
    assert all("em float64" in c["nome"] for c in i11)
    assert rec.tipos[0::2] == [np.dtype(np.float64)] * (len(rec.tipos) // 2)
    assert rec.tipos[1::2] == [np.dtype(np.float32)] * (len(rec.tipos) // 2)
    chaves = [k for k in resumo if k.startswith("I11/")]
    assert chaves
    for k in chaves:
        f32 = resumo[k]["float32"]
        assert resumo[k]["chamada_comparada"] == x07.CHAMADA_I11
        if f32["pares_comparados"]:
            assert f32["maior_diferenca_rad"] == pytest.approx(1e-3, abs=1e-5)
            assert f32["pares_acima_da_tolerancia"] == f32["pares_comparados"] == resumo[k]["pares_comparados"]
            assert 0.0 <= f32["angulo_do_par_rad"] <= math.pi
    pasta = tmp_path / "rascunho" / "x07_comparadores" / "artefatos" / "controles"
    with np.load(pasta / "amostra_i10_i11_arciris_thousand.npz", allow_pickle=False) as z:
        for chave in ("d_projeto", "d_original", "erro_acos", "d_original_float32", "erro_acos_float32",
                      "chamada_d_original", "tolerancia_i11_rad", "float32_conjuntos", "float32_maior_diferenca_rad",
                      "float32_angulo_do_par_rad", "float32_pares_acima_da_tolerancia", "float32_base_maior_diferenca_rad"):
            assert chave in z.files, chave
        assert str(z["dtype_dos_vetores_gravados"]) == "float32"
        ok = np.isfinite(z["d_original"]) & np.isfinite(z["d_original_float32"])
        assert np.max(np.abs(z["d_original"][ok] - z["d_projeto"][ok])) <= 1e-12
        assert float(z["float32_base_maior_diferenca_rad"]) == pytest.approx(1e-3, abs=1e-5)


def test_adendo2_i11_diferenca_em_float64_para_a_etapa(projeto, tmp_path):
    with pytest.raises(x07.ControleFalhou, match="I11"):
        _i11_em_rascunho(projeto, tmp_path, _LancadorI11(projeto["params"], _RecComDesvio(desvio64=1e-5)))


def test_adendo2_i11_recusa_trabalhador_sem_a_chamada_em_float32(projeto, tmp_path):
    with pytest.raises(x07.ErroX07, match="adendo 2"):
        _i11_em_rascunho(projeto, tmp_path, _LancadorI11(projeto["params"], RecArcIris(), formato_antigo=True))


def test_adendo2_saidas_do_i11_no_projeto_fabricado(projeto):
    res = projeto["raiz"] / "results" / "a1" / "x07_comparadores"
    art = projeto["raiz"] / "artifacts" / "a1" / "x07_comparadores" / "controles"
    ce = json.loads((res / "conferencia_externa.json").read_text(encoding="utf-8"))
    i11 = {k: v for k, v in ce["i10_i11"].items() if k.startswith("I11/")}
    assert i11
    for v in i11.values():
        assert {"pulados_sem_template", "pulados_erro_acos", "pares_comparados", "chamada_comparada", "float32"} <= set(v)
        assert set(x07.CAMPOS_FLOAT32_I11) <= set(v["float32"])
    for base in x07.BASES:
        with np.load(art / f"amostra_i10_i11_arciris_{base}.npz", allow_pickle=False) as z:
            assert "d_original_float32" in z.files and "erro_acos_float32" in z.files
    rel = (res / "relatorio.md").read_text(encoding="utf-8")
    assert "## Controle I11 do ArcIris (seção 5, regra corrigida do adendo 2)" in rel
    assert "com cópias em float64 dos vetores gravados" in rel and "Com os vetores em float32, como gravados" in rel
    assert "É número descritivo e não para a execução" in rel
    desv = json.loads((res / "desvios.json").read_text(encoding="utf-8"))
    assert [r["item"] for r in desv["regras_do_adendo_2"]] == [1, 2, 3]


def test_adendo2_perfil_do_sandbox_continua_sem_escrita_em_tmp():
    """Regra corrigida 2: o perfil é o da seção 4.3, item 6, com o canário de leitura, e não abre /tmp."""
    art = Path("/nao/existe/artifacts/a1/x07_comparadores")
    perfil = x07.perfil_sandbox(art, Path("/nao/existe"), art / "tmp" / "canario_leitura")
    assert perfil == ("(version 1)(allow default)(deny network*)\n"
                      "(deny file-write*)\n"
                      '(allow file-write* (subpath "/nao/existe/artifacts/a1/x07_comparadores") (literal "/dev/null"))\n'
                      '(deny file-read* (subpath "/nao/existe/secrets"))\n'
                      '(deny file-read* (subpath "/nao/existe/artifacts/a1/x07_comparadores/tmp/canario_leitura"))\n')
    assert "/tmp\"" not in perfil and "private/tmp" not in perfil
    assert sum(1 for linha in perfil.splitlines() if "allow file-write*" in linha) == 1


def test_adendo2_redacao_da_secao_7_7_so_no_veredito_do_hdbif():
    """Regra corrigida 3: o qualificador do HDBIF vai entre vírgulas; os outros sistemas e o aviso não mudam."""
    v = {"veredito": "reproduz", "eer_local": 0.0330, "eer_publicado": 3.2600, "diferenca_pp": 0.04}
    t = x07.frase_7_7("hdbif_semregra", "thousand", v, "Tabela III, coluna Python", 0.25)
    assert t.startswith("Nas listas de pares do artigo, o HDBIF local, sem a regra de falha deste plano, deu EER de "
                        "3,30% em CASIA-Iris-Thousand")
    assert t.endswith("dentro da tolerância de 0,25 p.p. fixada antes.")
    v = {"veredito": "nao_reproduz", "eer_local": 0.01, "eer_publicado": 3.26, "diferenca_pp": -2.26}
    t = x07.frase_7_7("hdbif_semregra", "thousand", v, "Tabela III, coluna Python", 0.25)
    assert ("O HDBIF local, sem a regra de falha deste plano, erra menos que o publicado; a comparação com A fica "
            "enviesada contra A.") in t
    t = x07.frase_7_7("arciris", "thousand", v, "Tabela IV, coluna Python", 0.10)
    assert "o ArcIris local deu EER" in t and "O ArcIris local erra menos" in t and "sem a regra" not in t
    a = {"fte_local": 0.02, "n_excecao_leitura_infra": 3, "fte_publicada": 0.5}
    t = x07.frase_aviso(x07.NOMES_SISTEMA["hdbif"], "thousand", a)
    assert t.startswith("A taxa de falha local do HDBIF em CASIA-Iris-Thousand") and "sem a regra" not in t
