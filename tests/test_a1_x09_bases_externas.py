"""Bloco X09 da extensão de 20/11/2026: etapas, travas, controles, saídas e frases [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X09_bases_externas.md``. Tudo roda num projeto FABRICADO em pasta
temporária: um Interval sintético (5 pessoas), cinco "modelos" de A substituídos por projeções fixas, códigos do open-iris
fabricados, conjuntos de teste do Thousand fabricados e dois arquivos compactados fabricados com nomes no padrão da
UTIRIS e da CUST-Iris. A extração do open-iris, o processo filho do R6 e o carregamento dos modelos são trocados por
substitutos (seção 6, item 3). O perfil é o completo fabricado, com a cópia congelada simulada. Os valores "publicados"
dos controles são calculados aqui com as funções do projeto, sem o módulo do bloco. Nenhum dado real é lido e nenhum
número daqui é resultado.

O que se testa: as cinco etapas e as saídas da seção 6; ``test_analises_registradas_nao_mudam``; a guarda de escrita;
a recusa sem cópia congelada; as travas; as divergências de contagem e de regra; o comando do extrator; as regras de
falha ``leitura`` e ``infra``; cada controle de regressão (inclusive a troca de política no R10); números contra cálculo
independente; e a escolha de cada frase da seção 7 por tabela de casos, inclusive os desfechos adversos.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from irisauth.baseline import hamming
from irisauth.config import Config
from irisauth.data import layout
from irisauth.data import pairs as data_pairs
from irisauth.data import preprocess
from irisauth.experiments import common
from irisauth.experiments.a1 import x09_bases_externas as x09
from irisauth.experiments.a1 import x09_dados as xd
from irisauth.experiments.complementar import comum
from irisauth.metrics import biometric
from irisauth.metrics.bootstrap import aggregate_repetitions, draw_multiplicities, paired_bootstrap, percentile_ci
from irisauth.models.scoring import cosine_pair_scores

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_a1_x09_dados as padroes  # noqa: E402 - membros fabricados com os padrões e conflitos do adendo 2

REPO = Path(__file__).resolve().parents[1]
ESPEC = REPO / "docs" / "registros" / "extensao_a1_20261120" / "X09_bases_externas.md"
MOTIVO_SEM_PLANO = "plano de análise fora da versão pública (docs/analises_post_hoc.md)"


def _exigir_plano() -> None:
    """Os planos de análise não estão neste repositório; sem eles, os testes que os leem são pulados."""
    if not ESPEC.is_file():
        pytest.skip(MOTIVO_SEM_PLANO)


SHA_ESPEC = "447725e955f59a1da9bb012bb4cc605db6afd814d0f0c4d0cd7d5855df1d1be4"
N_BOOT = 200
FOLDS = [0, 1, 2, 3, 4]
SHAPE = (4, 32, 1, 2)
VERSOES = {"open_iris": "1.11.2", "onnxruntime": "1.16.3", "opencv": "4.7.0", "numpy": "1.24.4", "python": "3.10.0",
           "pipeline_config_sha256": "a" * 64, "segmentation_model_sha256": "b" * 64}
IMPRESSAO = "fabricada0000001"
SEMENTE_R8 = 12345
UT_PESSOAS = ["001", "002", "003", "004", "005", "006"]
CU_PESSOAS = [1, 2, 3, 5, 8, 13, 21, 34]
# ADENDO 5: no projeto fabricado, 100×78 faz o papel de 1000×776 e 96×75 o de 960×752 (regra [[100, 78], [96, 75]]); a
# pessoa 006 tem todas as imagens em 96×75, como as 17 pessoas do grupo de 722.998 bytes da UTIRIS real.
UT_DIM, UT_DIM_OUTRA, UT_PESSOA_OUTRA = (100, 78), (96, 75), "006"
UT_N = sum(5 if int(s) % 2 else 4 for s in UT_PESSOAS) * 2
UT_N_OUTRA = (5 if int(UT_PESSOA_OUTRA) % 2 else 4) * 2


# ============================================================================
# Projeto fabricado
# ============================================================================

def _imagem(semente_classe: int, semente_img: int, h: int, w: int) -> np.ndarray:
    baixa = np.random.default_rng(semente_classe).integers(30, 225, size=(15, 15)).astype(np.uint8)
    img = cv2.resize(baixa, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int16)
    img += np.random.default_rng(semente_img).integers(-25, 26, size=(h, w)).astype(np.int16)
    return np.clip(img, 0, 255).astype(np.uint8)


def _semente(texto: str) -> int:
    return int(hashlib.sha256(texto.encode()).hexdigest()[:8], 16)


class EmbedderFalso:
    """Substituto do modelo: média em blocos 10×10 do quadro 150×150 e projeção fixa por fold, normalizada."""

    def __init__(self, fold: int):
        self.W = np.random.default_rng(1000 + int(fold)).standard_normal((225, 16))

    def embed_preprocessed(self, imgs, batch_size=None):
        x = np.asarray(imgs, dtype=np.float64).reshape(-1, 15, 10, 15, 10).mean(axis=(2, 4)).reshape(-1, 225)
        with np.errstate(all="ignore"):          # avisos espúrios do BLAS do macOS
            e = ((x - 127.5) / 127.5) @ self.W
        return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)


def _codigo(classe: str, semente: int, p: float = 0.12):
    base = np.random.default_rng(_semente(classe)).integers(0, 2, size=SHAPE).astype(bool)
    troca = np.random.default_rng(semente).random(SHAPE) < p
    return np.packbits((base ^ troca).ravel()), np.packbits(np.ones(SHAPE, bool).ravel())


def _gravar_codes(caminho: Path, ids, classes, falhas: dict) -> None:
    n = len(ids)
    nb = int(np.prod(SHAPE)) // 8
    iris, mask = np.zeros((n, nb), np.uint8), np.zeros((n, nb), np.uint8)
    ok = np.ones(n, bool)
    campos = {k: np.full(n, "", dtype=object) for k in ("error", "error_type", "error_stage", "error_kind")}
    for j, (i, c) in enumerate(zip(ids, classes)):
        if i in falhas:
            ok[j] = False
            kind, stage, tipo = falhas[i]
            campos["error_kind"][j], campos["error_stage"][j], campos["error_type"][j] = kind, stage, tipo
            campos["error"][j] = f"{tipo}: fabricado"
        else:
            iris[j], mask[j] = _codigo(c, _semente(i))
    rng = np.random.default_rng(_semente(str(caminho.name) + str(n)))
    qual = {k: rng.random(n).astype(np.float32) for k in x09.CAMPOS_QUALIDADE}
    meta = {"versions": VERSOES, "fingerprint": IMPRESSAO, "quality_gates": True, "n_images": n, "limit": None}
    caminho.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(caminho, image_ids=np.asarray(ids, dtype=np.str_), ok=ok, iris_codes=iris, mask_codes=mask,
                        code_shape=np.asarray(SHAPE, np.int32),
                        **{k: np.asarray(v.tolist(), dtype=np.str_) for k, v in campos.items()},
                        extract_ms=np.zeros(n, np.float32), read_ms=np.zeros(n, np.float32), **qual,
                        meta=np.asarray(json.dumps(meta)))


CENARIO: dict = {}


def _cenario_padrao() -> dict:
    return {"leitura": set(), "infra": set(), "infra_persiste": True, "chamadas": []}


def extrator_falso(cmd, env, cwd) -> int:
    """Substituto do open-iris: confere o comando e o ambiente e grava ``codes.npz`` fabricado."""
    assert env.get("HF_HUB_OFFLINE") == "1" and "PYTHONPATH" not in env
    assert "externo" not in Path(cwd).parts
    args, forcar, j = {}, False, 2
    while j < len(cmd):
        if cmd[j] == "--force":
            forcar, j = True, j + 1
        else:
            args[cmd[j]], j = cmd[j + 1], j + 2
    for chave in ("--manifest", "--raw-root", "--out", "--log"):
        assert Path(args[chave]).is_absolute(), chave
    assert args["--workers"] == "2" and args["--ort-threads"] == "1" and args["--shard-size"] == "200"
    assert args["--expect-version"] == "1.11.2"
    CENARIO["chamadas"].append({"dataset": args["--dataset"], "forcar": forcar})
    man = xd.ler_manifesto(Path(args["--manifest"]))
    if args["--dataset"] == "interval" and CENARIO.get("r7_codes"):
        # R7: reextração de controle; o substituto devolve as linhas registradas (com uma alteração, se pedida).
        with np.load(CENARIO["r7_codes"], allow_pickle=False) as d:
            arr = {k: d[k] for k in d.files}
        pos = {str(i): j for j, i in enumerate(arr["image_ids"])}
        linhas = [pos[i] for i in man["image_id"]]
        novo = {k: (v[linhas] if getattr(v, "ndim", 0) >= 1 and v.shape[0] == len(pos) else v) for k, v in arr.items()}
        if CENARIO.get("r7_alterar"):
            novo["iris_codes"] = novo["iris_codes"].copy()
            novo["iris_codes"][-1, 0] ^= 1
        out = Path(args["--out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **novo)
        return 0
    raiz = Path(args["--raw-root"])
    falhas = {}
    for i, rel in zip(man["image_id"], man["rel_path"]):
        assert (raiz / rel).is_file()
        if i in CENARIO["leitura"]:
            falhas[i] = ("leitura", "leitura", "ImageReadError")
        elif i in CENARIO["infra"] and (not forcar or CENARIO["infra_persiste"]):
            falhas[i] = ("infra", "trabalhador", "WorkerCrashed")
        elif _semente(i) % 9 == 0:
            falhas[i] = ("validador", "sharpness_validator", "QualityError")
        elif _semente(i) % 13 == 0:
            falhas[i] = ("algoritmo", "geometry_estimation", "GeometryError")
    out = Path(args["--out"])
    _gravar_codes(out, man["image_id"].tolist(), man["class_id"].tolist(), falhas)
    (out.parent / "failure_report.json").write_text(json.dumps({"n": len(falhas)}), encoding="utf-8")
    (out.parent / "failures.csv").write_text("image_id\n" + "\n".join(falhas) + "\n", encoding="utf-8")
    Path(args["--log"]).write_text("log fabricado\n", encoding="utf-8")
    (out.parent / "shards").mkdir(exist_ok=True)
    return 0


def _cfg(raiz: Path) -> Config:
    return Config({
        "profile": "full", "project_root": raiz, "config_path": raiz / "configs" / "full.yaml", "variant": None,
        "paths": {"results": raiz / "results" / "full", "artifacts": raiz / "artifacts" / "full",
                  "manifests": raiz / "data" / "manifests", "pairs": raiz / "data" / "pairs",
                  "splits": raiz / "data" / "splits", "raw": raiz / "data" / "raw"},
        "protocol": {"cv": {"n_folds": 5, "dataset": "thousand", "partition_seed": 1, "val_subjects": 2},
                     "folds": FOLDS, "fold_seeds": [11, 23, 37, 53, 71]},
        "preprocess": {"height": 150, "width": 150, "pad_value": 255},
        "runtime": {"num_workers": 1},
        "baseline": {"python": ".venv-openiris/bin/python", "openiris_version": "1.11.2", "ort_threads": 1,
                     "shard_size": 200, "quality_gates": True, "score_chunk": 4096, "score_block": 128,
                     "matcher": {"rotation_shift": 15, "normalise": True, "norm_mean": 0.45, "norm_gradient": 0.00005,
                                 "separate_half_matching": True}},
        "e1": {"n_boot": N_BOOT, "ci_level": 0.95, "fmr_targets": [0.01, 0.001], "nan_policy": "reject",
               "bootstrap_seed": 20261215},
        "train": {"eval_batch_size": 64},
    })


def _manifesto_de(cfg, nome: str, linhas: list[dict]) -> None:
    import pandas as pd

    df = pd.DataFrame(linhas, columns=layout.MANIFEST_COLUMNS).sort_values("image_id").reset_index(drop=True)
    layout.save_manifest(df, layout.manifest_path(cfg, nome))


def _pares_fabricados(cfg, nome: str, ids, sujeitos, classes, shas, max_imp=None) -> None:
    a, m = data_pairs.build_pairset(ids, sujeitos, classes, max_impostor=max_imp, seed=20261215, name=nome,
                                    content_hashes=shas)
    layout.save_pairset(layout.pairs_path(cfg, nome), a, m)


def _zip_utiris(caminho: Path, conflito: bool = False) -> None:
    with zipfile.ZipFile(caminho, "w") as zf:
        for s in UT_PESSOAS:
            for e in "LR":
                n = 5 if int(s) % 2 else 4
                for i in range(1, n + 1):
                    olho_nome = ("R" if e == "L" else "L") if (conflito and s == "002" and i == 1) else e
                    nome = f"Infrared Images/{s}/{s}_{e}/Img_{s}_{olho_nome}_{i}_1.bmp"
                    w, h = UT_DIM_OUTRA if s == UT_PESSOA_OUTRA else UT_DIM      # ADENDO 5: duas dimensões aceitas
                    img = _imagem(_semente(f"ut{s}{e}"), _semente(nome), h, w)
                    zf.writestr(nome, cv2.imencode(".bmp", img)[1].tobytes())
                    zf.writestr(f"RGB Images/{s}/IMG_{s}_{e}_{i}.JPG", b"jpeg fabricado")
            zf.writestr(f"Infrared Images/{s}/Thumbs.db", b"t")
        zf.writestr("Infrared Images/.DS_Store", b"d")
        zf.writestr("__MACOSX/Infrared Images/._.DS_Store", b"m")
        zf.writestr("Readme.rtf", b"r")


def _zip_utiris_padroes(caminho: Path) -> None:
    """UTIRIS fabricada com cada padrão de nome e cada conflito que o ADENDO 2 trata (``padroes.membros_utiris_padroes``),
    com imagens sintéticas nas dimensões de cada membro, e os ignorados e não imagens da lista real."""
    membros = padroes.membros_utiris_padroes()
    with zipfile.ZipFile(caminho, "w") as zf:
        for pessoa, olho, nome, (w, h) in membros:
            cam = padroes.caminho_utiris(pessoa, olho, nome)
            img = _imagem(_semente(f"ut{pessoa}{nome.split('_')[2]}"), _semente(cam), h, w)
            zf.writestr(cam, cv2.imencode(".bmp", img)[1].tobytes())
        for s in sorted({m[0] for m in membros}):
            zf.writestr(f"RGB Images/{s}/IMG_{s}_L_1.JPG", b"jpeg fabricado")
            zf.writestr(f"Infrared Images/{s}/Thumbs.db", b"t")
        zf.writestr("Infrared Images/.DS_Store", b"d")
        zf.writestr("__MACOSX/Infrared Images/._.DS_Store", b"m")
        zf.writestr("__MACOSX/._Readme.rtf", b"m")
        zf.writestr("Readme.rtf", b"r")


def _zip_cust(caminho: Path, mascaras: bool = False) -> None:
    with zipfile.ZipFile(caminho, "w") as zf:
        for p in CU_PESSOAS:
            for e in (1, 2):
                for i in range(1, 5):
                    nome = f"CUST-Iris/CUST-Iris-V1/{p}_{e}_{i}.jpg"
                    img = _imagem(_semente(f"cu{p}{e}"), _semente(nome), 48, 48)
                    zf.writestr(nome, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                    if mascaras:
                        zf.writestr(f"CUST-Iris/CUST-Iris-V1-Masks/{p}_{e}_{i}.png",
                                    cv2.imencode(".png", np.zeros((48, 48), np.uint8))[1].tobytes())


def _gravar_download(raiz: Path, pasta: str, arquivo: str, montar) -> tuple[int, str]:
    orig = raiz / "data" / "externo" / pasta / "original"
    orig.mkdir(parents=True, exist_ok=True)
    montar(orig / arquivo)
    sha = comum.sha256_arquivo(orig / arquivo)
    (orig.parent / "PROCEDENCIA_DOWNLOAD.json").write_text(json.dumps({"arquivo": arquivo, "sha256": sha}), encoding="utf-8")
    return int((orig / arquivo).stat().st_size), sha


def _plano(raiz: Path, adendos: str = "") -> None:
    d = raiz / "docs" / "registros" / "extensao_a1_20261120"
    d.mkdir(parents=True, exist_ok=True)
    _exigir_plano()
    shutil.copy(ESPEC, d / ESPEC.name)
    (d / "PLANO.md").write_text(
        "# Plano fabricado\n\n## 7. Especificações fixadas\n\n| Bloco | Arquivo | SHA-256 | Fixada em |\n|---|---|---|---|\n"
        f"| X09 | `{ESPEC.name}` | `{SHA_ESPEC}` | 20/11/2026 |\n\n## 8. Adendos\n\n"
        "### Adendo 1 (20/11/2026). Autorização dos downloads\n\nNo X09, os dois arquivos.\n\n"
        "### Adendo 2 (2026-11-21). Autorização do X09\n\nDecisões do autor para x09_bases_externas.\n\n"
        "Regra fabricada de utiris_nir: BMP de 100×78 nos dados do teste. De acordo com as regras corrigidas de "
        "utiris_nir e de cust_iris. Aceite de contagem: este adendo não é.\n\n" + adendos,
        encoding="utf-8")


def fabricar_projeto(raiz: Path) -> tuple[Config, dict]:
    cfg = _cfg(raiz)
    (raiz / "configs").mkdir(parents=True)
    (raiz / "configs" / "full.yaml").write_text("profile: full\n", encoding="utf-8")
    _plano(raiz)
    p = copy.deepcopy(yaml.safe_load((REPO / "configs" / x09.ARQUIVO_PARAMETROS).read_text(encoding="utf-8")))
    p["autorizacao_do_autor"] = "2026-11-21"
    # --- Interval sintético
    linhas, ids, suj, cls, shas = [], [], [], [], []
    for s in ["101", "102", "103", "104", "105"]:
        for e in "LR":
            for i in range(1, 4):
                rel = f"CASIA-Iris-Interval/{s}/{e}/S1{s}{e}{i:02d}.jpg"
                cam = Path(cfg.paths.raw) / rel
                cam.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cam), _imagem(_semente(f"iv{s}{e}"), _semente(rel), 280, 320))
                info = xd.ler_imagem(cam)
                iid = layout.make_image_id("interval", s, e, cam.stem)
                linhas.append({"image_id": iid, "dataset": "interval", "subject_id": s, "eye": e,
                               "class_id": layout.make_class_id("interval", s, e), "rel_path": rel,
                               "width": info.largura, "height": info.altura, "content_sha256": info.sha256})
    _manifesto_de(cfg, "interval", linhas)
    df = layout.load_manifest(cfg, "interval")
    for nome in ("thousand", "lamp", "syn"):
        _manifesto_de(cfg, nome, [{"image_id": f"{nome}/001/L/x{j}", "dataset": nome, "subject_id": "001", "eye": "L",
                                   "class_id": f"{nome}:001:L", "rel_path": f"x{j}.jpg", "width": 640, "height": 480,
                                   "content_sha256": hashlib.sha256(f"{nome}{j}".encode()).hexdigest()} for j in range(3)])
    preprocess.build_cache(cfg, "interval", force=True, workers=1)
    _pares_fabricados(cfg, "interval_all", df["image_id"].tolist(), df["subject_id"].tolist(), df["class_id"].tolist(),
                      df["content_sha256"].tolist(), max_imp=2000000)
    pares_iv = layout.load_pairs(cfg, "interval_all")
    cache, ids_cache = np.load(preprocess.cache_paths(cfg, "interval")[0]), \
        json.loads(preprocess.cache_paths(cfg, "interval")[1].read_text())["image_ids"]
    # --- Modelos fabricados, limiares e escores registrados de A no Interval
    lim_a, r3, r9f, r9n = {}, {}, [], []
    a_reg = {}
    for k in FOLDS:
        d = layout.e1_primary_dir(cfg, k)
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.keras").write_bytes(f"modelo fabricado {k}".encode())
        sha = comum.sha256_arquivo(d / "model.keras")
        thr = {"eer": 0.3 + 0.01 * k, "fmr_0.01": 0.5 + 0.01 * k, "fmr_0.001": 0.62 + 0.01 * k}
        det = {c: {"threshold": v, "fmr": 0.001 if c == "fmr_0.001" else 0.01, "fnmr": 0.05} for c, v in thr.items()}
        (d / "model_meta.json").write_text(json.dumps({"fold": k, "model_sha256": sha, "thresholds": thr,
                                                       "threshold_details": det,
                                                       "preprocess": {"height": 150, "width": 150, "pad_value": 255}}),
                                           encoding="utf-8")
        lim_a[str(k)] = {"model_sha256": sha, **thr}
        s = cosine_pair_scores(EmbedderFalso(k).embed_preprocessed(cache), ids_cache, pares_iv)
        a_reg[k] = s
        common.save_scores(layout.scores_path(cfg, k, "cnn", "interval_all"), s, {"system": "cnn", "pairset": "interval_all"})
        g, i = biometric.split_scores(s, pares_iv.label)
        r3[str(k)] = float(biometric.eer(g, i, "reject"))
        f_, n_ = biometric.rates_at_threshold(g, i, thr["fmr_0.001"], "reject")
        r9f.append(float(f_))
        r9n.append(float(n_))
    # --- Códigos e escores registrados de B no Interval
    falhas_iv = {df["image_id"].iloc[0]: ("validador", "x", "Q"), df["image_id"].iloc[7]: ("algoritmo", "y", "G")}
    codes_p = Path(cfg.paths.artifacts) / "openiris" / "interval" / "codes.npz"
    _gravar_codes(codes_p, df["image_id"].tolist(), df["class_id"].tolist(), falhas_iv)
    from irisauth.baseline.codes import load_codes

    codes = load_codes(codes_p)
    rows = pares_iv.align(codes.image_ids)
    b_iv = hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape, rows[pares_iv.idx_a],
                               rows[pares_iv.idx_b], params=hamming.MatcherParams(), chunk=4096, block=128)
    for k in FOLDS:
        common.save_scores(layout.scores_path(cfg, k, "openiris", "interval_all"), b_iv,
                           {"system": "openiris", "pairset": "interval_all"})
    g, i = biometric.split_scores(b_iv, pares_iv.label)
    r4 = {"eer_reject": float(biometric.eer(g, i, "reject")), "eer_omit": float(biometric.eer(g, i, "omit")),
          "n_imagens": len(df), "sem_template": 2, "genuinos_sem_comparacao": int(np.isnan(g).sum()),
          "impostores_sem_comparacao": int(np.isnan(i).sum())}
    # R8 pelo caminho do E1 (funções da biblioteca, sem o módulo do bloco)
    S = len(pares_iv.subjects)
    M = draw_multiplicities(S, N_BOOT, SEMENTE_R8)
    res = [paired_bootstrap(a_reg[k], b_iv, pares_iv.label, pares_iv.subj_a, pares_iv.subj_b, metrics=("eer",),
                            n_boot=N_BOOT, seed=SEMENTE_R8, nan_policy="reject", n_subjects=S, multiplicities=M)
           for k in FOLDS]
    agg = aggregate_repetitions(res, 0.95, mode="joint")
    r8 = {g_: [agg.groups[g_]["eer"].estimate, agg.groups[g_]["eer"].ci_low, agg.groups[g_]["eer"].ci_high]
          for g_ in ("a", "b", "diff")}
    # --- Teste do Thousand fabricado para o R10 e limiares de B
    lim_b = {"reject": {}, "omit": {}}
    linhas_b, r10 = [], {"reject": {"falsos_aceites": [], "fmr": [], "fnmr": []},
                         "omit": {"falsos_aceites": [], "fmr": [], "fnmr": []}}
    for k in FOLDS:
        tid = [f"thousand/{s:03d}/{e}/S5{s:03d}{e}{j:02d}" for s in range(10 * k, 10 * k + 6) for e in "LR" for j in range(3)]
        nome = layout.thousand_pairset_name("test", k)
        _pares_fabricados(cfg, nome, tid, [t.split("/")[1] for t in tid], [t.rsplit("/", 1)[0] for t in tid],
                          [hashlib.sha256(t.encode()).hexdigest() for t in tid])
        pt = layout.load_pairs(cfg, nome)
        rng = np.random.default_rng(50 + k)
        sb = np.where(pt.label == 1, rng.normal(0.66, 0.04, pt.n_pairs), rng.normal(0.52, 0.04, pt.n_pairs))
        sb[rng.random(pt.n_pairs) < 0.12] = np.nan
        sb = sb.astype(np.float32)
        common.save_scores(layout.scores_path(cfg, k, "openiris", nome), sb, {"system": "openiris", "pairset": nome})
        gb, ib = biometric.split_scores(sb, pt.label)
        for pol in ("reject", "omit"):
            lim_b[pol][str(k)] = {"eer": 0.58 + 0.001 * k, "fmr_0.01": 0.585 + 0.001 * k + (0.001 if pol == "omit" else 0),
                                  "fmr_0.001": 0.60 + 0.001 * k + (0.002 if pol == "omit" else 0)}
            for chave, t in lim_b[pol][str(k)].items():
                linhas_b.append({"fold": k, "fold_relatorio": f"Fold {k + 1}", "politica": pol, "chave": chave, "limiar": t,
                                 "fmr_validacao": 0.001 if chave == "fmr_0.001" else 0.01, "fnmr_validacao": 0.1,
                                 "falsos_aceites_validacao": 1, "genuinos_com_escore": 90, "genuinos_sem_escore": 10,
                                 "impostores_com_escore": 880 + k, "impostores_sem_escore": 120 - k, "rotulo": "x"})
            t = lim_b[pol]["fmr_0.001"] if False else lim_b[pol][str(k)]["fmr_0.001"]
            fa = int(np.count_nonzero(ib[np.isfinite(ib)] >= t))
            if pol == "reject":
                fmr, fnmr = fa / ib.size, (np.isnan(gb).sum() + np.count_nonzero(gb[np.isfinite(gb)] < t)) / gb.size
            else:
                fmr = fa / np.isfinite(ib).sum()
                fnmr = np.count_nonzero(gb[np.isfinite(gb)] < t) / np.isfinite(gb).sum()
            r10[pol]["falsos_aceites"].append(fa)
            r10[pol]["fmr"].append(float(fmr))
            r10[pol]["fnmr"].append(float(fnmr))
    res_c = Path(cfg.paths.results) / "complementar" / "e1_alcance"
    common.write_csv(res_c / "limiares_b_validacao.csv", linhas_b)
    (res_c / "limiar_a_priori.csv").write_text("sistema,linha\nopeniris,L2\n", encoding="utf-8")
    e1csv = Path(cfg.paths.results) / "e1" / "csv"
    th = p["leitura"]
    common.write_csv(e1csv / "nao_inferioridade.csv", [
        {"scope": "aggregate", "analysis": "common", "diff_pp": th["thousand_comum"]["a_menos_b_pp"],
         "ci_low_pp": th["thousand_comum"]["ic_pp"][0], "ci_high_pp": th["thousand_comum"]["ic_pp"][1],
         "eer_a": th["thousand_comum"]["eer_a"], "eer_b": th["thousand_comum"]["eer_b"]},
        {"scope": "aggregate", "analysis": "independent", "diff_pp": th["thousand_reject"]["a_menos_b_pp"],
         "ci_low_pp": th["thousand_reject"]["ic_pp"][0], "ci_high_pp": th["thousand_reject"]["ic_pp"][1],
         "eer_a": th["thousand_reject"]["eer_a"], "eer_b": th["thousand_reject"]["eer_b"]}])
    # --- Downloads fabricados
    bu, su = _gravar_download(raiz, "utiris", "UTIRIS_V.1.zip", _zip_utiris)
    bc, sc = _gravar_download(raiz, "cust_iris", "CUST-Iris.zip", _zip_cust)
    n_ut = sum(5 if int(s) % 2 else 4 for s in UT_PESSOAS) * 2
    ut, cu = p["bases"]["utiris_nir"], p["bases"]["cust_iris"]
    ut.update(bytes=bu, sha256_referencia=su)
    # As imagens fabricadas têm 100×78 e 96×75 (e não 1000×776 e 960×752): a regra do teste difere da especificação e
    # por isso entra pelo caminho da regra nova com adendo (seção 4.6), registrado no adendo 2 do plano fabricado. As
    # duas regras do YAML real são as do ADENDO 5 do plano (conflito e dimensão excluem na UTIRIS, que aceita 1000×776
    # e 960×752; só CUST-Iris-V1 na CUST-Iris), com a data do de acordo do autor em regra.adendo.
    ut["regra"]["dimensoes"] = [list(UT_DIM), list(UT_DIM_OUTRA)]
    ut["regra"]["adendo"] = "2026-11-21"
    ut["esperado"].update(imagens=n_ut, pessoas=6, classes=12, imagens_por_classe=[4, 6], dimensoes=list(UT_DIM),
                          por_dimensao={"100x78": n_ut - UT_N_OUTRA, "96x75": UT_N_OUTRA})
    cu.update(bytes=bc, sha256_publicado=sc, sha256_referencia=sc)
    cu["regra"]["adendo"] = "2026-11-21"
    cu["esperado"].update(imagens=64, pessoas=8, classes=16, imagens_por_classe=[4, 4], dimensoes=[48, 48],
                          genuinos=96, impostores=64 * 63 // 2 - 8 * (8 * 7 // 2))
    # --- Parâmetros fabricados
    p["avaliacao"]["n_boot"] = N_BOOT
    p["avaliacao"]["replicas_validas_minimas"] = int(0.95 * N_BOOT)
    p["limiares"]["a"], p["limiares"]["b"] = lim_a, lim_b
    p["limiares"]["b_csv_sha256"] = comum.sha256_arquivo(res_c / "limiares_b_validacao.csv")
    ent = p["entradas"]
    ent.update(manifesto_interval_sha256=comum.sha256_arquivo(layout.manifest_path(cfg, "interval")),
               pares_interval_sha256=comum.sha256_arquivo(layout.pairs_path(cfg, "interval_all")),
               cache_interval_sha256=comum.sha256_arquivo(preprocess.cache_paths(cfg, "interval")[0]),
               codes_interval_sha256=comum.sha256_arquivo(codes_p),
               limiar_a_priori_sha256=comum.sha256_arquivo(res_c / "limiar_a_priori.csv"))
    ent["codes_qualidade"] = {k: "artifacts/full/openiris/interval/codes.npz" for k in ("thousand", "interval", "lamp")}
    c = p["controles"]
    c["r0"]["e1"]["n_boot"] = N_BOOT
    c["r2"] = {"n_imagens": len(df), "opencv": cv2.__version__}
    c["r3"]["eer"] = r3
    c["r4"] = r4
    c["r5"].update(genuinos=pares_iv.n_genuine, impostores=pares_iv.n_impostor, impostores_todos=pares_iv.n_impostor)
    c["r6"] = {"versoes": VERSOES, "impressao_digital": IMPRESSAO}
    c["r7"].update(primeira=df["image_id"].iloc[0], ultima=df["image_id"].iloc[-1])
    c["r8"] = {"semente": SEMENTE_R8, "n_pessoas": S, **r8}
    c["r9"].update(fmr=r9f, fnmr=r9n)
    c["r10"].update(reject=r10["reject"], omit=r10["omit"])
    _gravar_parametros(raiz, p)
    return cfg, p


def _gravar_parametros(raiz: Path, p: dict) -> None:
    (raiz / "configs" / x09.ARQUIVO_PARAMETROS).write_text(yaml.safe_dump(p, sort_keys=False, allow_unicode=True),
                                                            encoding="utf-8")


def _ler_parametros(raiz: Path) -> dict:
    return yaml.safe_load((raiz / "configs" / x09.ARQUIVO_PARAMETROS).read_text(encoding="utf-8"))


def _ganchos(mp, raiz: Path, congelado: bool = True) -> None:
    if congelado:
        mp.setattr(x09, "_codigo_congelado", lambda: ("codigo-teste", str(raiz / "execucoes" / "copia")))
    else:
        mp.setattr(x09, "_codigo_congelado", lambda: None)
    mp.setattr(x09, "info_do_openiris", lambda cfg, script: {**VERSOES, "fingerprint": IMPRESSAO})
    mp.setattr(x09, "executar_extrator", extrator_falso)
    mp.setattr(x09, "conferir_modelo", lambda cfg, k: json.loads((layout.e1_primary_dir(cfg, k) / "model_meta.json")
                                                                 .read_text(encoding="utf-8")))
    mp.setattr(x09, "preparar_tensorflow", lambda cfg: {"device": "cpu"})
    mp.setattr(x09, "carregar_embedder", lambda cfg, k, lote: EmbedderFalso(k))
    mp.setenv("IRISAUTH_OPENIRIS_PYTHON", sys.executable)
    CENARIO.clear()
    CENARIO.update(_cenario_padrao())


def _arvore(raiz: Path) -> dict[str, tuple[int, str]]:
    return {str(q.relative_to(raiz)): (q.stat().st_size, comum.sha256_arquivo(q)) for q in sorted(raiz.rglob("*"))
            if q.is_file()}


def _ler_csv(c: Path) -> list[dict]:
    with c.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _res(raiz: Path) -> Path:
    return raiz / "results" / "a1" / x09.BLOCO


def _art(raiz: Path) -> Path:
    return raiz / "artifacts" / "a1" / x09.BLOCO


@pytest.fixture(scope="module")
def projeto(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("x09") / "projeto"
    cfg, p = fabricar_projeto(raiz)
    return raiz, cfg, p


def _copia(origem: Path, destino: Path) -> tuple[Path, Config]:
    raiz = destino / "projeto"
    shutil.copytree(origem, raiz)
    return raiz, _cfg(raiz)


@pytest.fixture(scope="module")
def oficial(projeto, tmp_path_factory):
    """As cinco etapas oficiais numa cópia do projeto fabricado."""
    raiz, cfg = _copia(projeto[0], tmp_path_factory.mktemp("x09_oficial"))
    antes = _arvore(raiz)
    with pytest.MonkeyPatch.context() as mp:
        _ganchos(mp, raiz)
        resumos = {e: x09.executar_etapa(cfg, e) for e in x09.ETAPAS}
        chamadas = list(CENARIO["chamadas"])
    return raiz, cfg, resumos, antes, _arvore(raiz), chamadas


# ============================================================================
# 1. As cinco etapas e as saídas da seção 6
# ============================================================================

def test_cinco_etapas_oficiais_gravam_as_saidas_da_secao_6(oficial):
    raiz, cfg, resumos, _, _, chamadas = oficial
    r, a = _res(raiz), _art(raiz)
    assert resumos["preparo"]["bases"]["utiris_nir"]["estado"] == "preparada"
    assert resumos["preparo"]["bases"]["cust_iris"]["estado"] == "preparada"
    assert sorted(resumos["avaliar"]["bases_avaliadas"]) == ["cust_iris", "utiris_nir"]
    for chave in ("utiris_nir", "cust_iris"):
        for rel in (f"preparo/PREPARO_OK_{chave}.json", f"preparo/inventario_zip_{chave}.csv", f"manifestos/{chave}.csv",
                    f"manifestos/{chave}_resumo.json", f"fig_det_{chave}.png"):
            assert (r / rel).is_file(), rel
        for rel in (f"pares/{chave}_all.npz", f"cache/{chave}_150x150_pad255.npy", f"cache/{chave}_150x150_pad255.json",
                    f"openiris/{chave}/codes.npz", f"openiris/{chave}/extract.log", f"openiris/{chave}/failure_report.json",
                    f"openiris/{chave}/failures.csv", f"escores/scores_openiris_{chave}_all.npz", f"bootstrap/{chave}.npz"):
            assert (a / rel).exists(), rel
        for k in FOLDS:
            assert (a / f"embeddings/fold{k}/embeddings_{chave}.npz").is_file()
            assert (a / f"escores/fold{k}/scores_cnn_{chave}_all.npz").is_file()
    for nome, cols in x09.COLUNAS.items():
        with (r / nome).open(encoding="utf-8") as fh:
            assert next(csv.reader(fh)) == cols, nome
    with (r / "controles.csv").open(encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == ["controle", "obtido", "esperado", "tolerancia", "passou", "fonte"]
    for rel in ("resumo.json", "relatorio.md", "fig_limiar_a_priori.png", "fig_eer_por_base.png", "PROCEDENCIA.json",
                "PERFIL.json"):
        assert (r / rel).is_file(), rel
    proc = json.loads((r / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert set(proc["etapas"]) == set(x09.ETAPAS) and all(e["concluida"] for e in proc["etapas"].values())
    assert all(e["codigo_id"] == "codigo-teste" for e in proc["etapas"].values())
    assert proc["etapas"]["avaliar"]["entradas"] and proc["etapas"]["avaliar"]["saidas"]
    # O extrator foi chamado uma vez por base, sem --force.
    assert sorted(c["dataset"] for c in chamadas) == ["cust_iris", "utiris_nir"] and not any(c["forcar"] for c in chamadas)
    # Os manifestos têm as colunas do projeto e a pasta de extração só tem imagens.
    man = xd.ler_manifesto(r / "manifestos/utiris_nir.csv")
    assert list(man.columns) == layout.MANIFEST_COLUMNS and man["image_id"].is_monotonic_increasing
    extraidos = [q for q in (raiz / "data/externo/utiris/extraido").rglob("*") if q.is_file()]
    assert len(extraidos) == len(man) and all(q.suffix == ".bmp" for q in extraidos)
    inv = _ler_csv(r / "preparo/inventario_zip_utiris_nir.csv")
    assert sum(l["extraido"] == "true" for l in inv) == len(man)
    assert {l["motivo"] for l in inv} >= {"selecionado", "fora da regra U1 (extensão .jpg)", "ignorado: Thumbs.db",
                                          "ignorado: pasta __MACOSX", "não é imagem"}
    # Nenhuma tabela traz pixel: o resultado não tem .npy nem .npz.
    assert not [q for q in r.rglob("*") if q.suffix in (".npy", ".npz")]
    # Seção 6: bootstrap/<chave>.npz tem as réplicas de cada grandeza, também as das taxas no limiar a priori
    # (conferência por IA de 20/11/2026).
    with np.load(a / "bootstrap/cust_iris.npz") as d:
        for nome in ("cust_iris__limiar__A_reject_fmr_0.001_fold0__fmr", "cust_iris__limiar__B_omit_fmr_0.001_fold4__fnmr",
                     "cust_iris__limiar__B_reject_fmr_0.001_media__fmr", "cust_iris__reject__diff_fold0__eer"):
            assert d[nome].shape == (N_BOOT,), nome


def test_analises_registradas_nao_mudam(oficial, projeto):
    """Seção 6: listas de bases do E1 e do E2, conjuntos de pares, variantes e árvores registradas não mudam."""
    raiz, cfg, _, antes, depois, _ = oficial
    assert layout.DATASETS == ("thousand", "interval", "lamp", "syn")
    assert layout.CROSS_SENSOR_PAIRSETS == {"interval_all": "interval", "lamp_all": "lamp"}
    from irisauth.models.variants import available_variants

    origem, cfg0, _ = projeto
    assert layout.pairset_names(cfg) == layout.pairset_names(cfg0)
    assert available_variants(raiz / "configs" / "full.yaml") == {} == available_variants(origem / "configs" / "full.yaml")
    vigiadas = ("results/full/e1", "results/full/e2", "artifacts/full/e1", "artifacts/full/e2", "artifacts/full/openiris",
                "artifacts/full/cache", "data/manifests", "data/pairs", "data/splits", "results/full", "artifacts/full",
                "data/raw", "configs", "docs")
    for prefixo in vigiadas:
        assert {k: v for k, v in antes.items() if k.startswith(prefixo)} == \
            {k: v for k, v in depois.items() if k.startswith(prefixo)}, prefixo
    # Todo arquivo novo ou alterado fica nas três árvores do bloco.
    mudou = [k for k in depois if antes.get(k) != depois[k]]
    sumiu = [k for k in antes if k not in depois]
    assert not sumiu
    permitidos = (f"results/a1/{x09.BLOCO}/", f"artifacts/a1/{x09.BLOCO}/", "data/externo/utiris/extraido/",
                  "data/externo/cust_iris/extraido/")
    assert mudou and all(k.startswith(permitidos) for k in mudou), [k for k in mudou if not k.startswith(permitidos)]
    # Nenhuma pasta temporária de extração sobrou.
    assert not list((raiz / "data/externo").rglob(".extraido_*"))


def test_guarda_de_escrita_recusa_fora_das_tres_arvores(oficial, monkeypatch):
    raiz, cfg, *_ = oficial
    _ganchos(monkeypatch, raiz)
    ex = x09.ExecucaoX09(cfg, "avaliar")
    for fora in (raiz / "results" / "full" / "x.csv", raiz / "results" / "a1" / "outro" / "x.csv",
                 raiz / "artifacts" / "full" / "x.npz", raiz / "data" / "externo" / "utiris" / "original" / "x",
                 raiz / "data" / "manifests" / "x.csv", raiz / "data" / "externo" / "outra_base" / "extraido" / "x",
                 Path("relativo.csv")):
        with pytest.raises(x09.EscritaRecusada):
            ex.guardar(fora)
    assert ex._permitido(raiz / "data" / "externo" / "utiris" / "extraido" / "a.bmp")
    assert ex._permitido(_res(raiz) / "x.csv") and ex._permitido(_art(raiz) / "x.npz")


# ============================================================================
# 2. Travas: cópia congelada, rascunho, autorização e plano
# ============================================================================

def test_execucao_oficial_sem_copia_congelada_e_recusada_e_nada_e_gravado(projeto, tmp_path, monkeypatch):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz, congelado=False)
    antes = _arvore(raiz)
    for etapa in x09.ETAPAS:
        with pytest.raises(comum.ExecucaoNaoCongelada):
            x09.executar_etapa(cfg, etapa)
    assert _arvore(raiz) == antes
    monkeypatch.setattr(x09, "load_config", lambda caminho: cfg)
    assert x09.main(["--config", str(raiz / "configs" / "full.yaml"), "--etapa", "preparo"]) == 1
    assert _arvore(raiz) == antes
    with pytest.raises(SystemExit):
        x09.main(["--config", str(raiz / "configs" / "full.yaml")])                   # falta --etapa


def test_rascunho_so_na_etapa_controles_e_fora_das_arvores(projeto, tmp_path, monkeypatch):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz, congelado=False)
    for etapa in ("preparo", "extrair_b", "extrair_a", "avaliar"):
        with pytest.raises(x09.ModoRecusado):
            x09.ExecucaoX09(cfg, etapa, rascunho=tmp_path / "rasc")
    for dentro in (raiz / "results" / "a1" / "r", raiz / "artifacts" / "r", raiz / "data" / "r"):
        with pytest.raises(x09.ErroX09):
            x09.ExecucaoX09(cfg, "controles", rascunho=dentro)
    antes = _arvore(raiz)
    resumo = x09.executar_etapa(cfg, "controles", rascunho=tmp_path / "rasc")
    assert resumo["n_controles"] > 100
    assert _arvore(raiz) == antes
    saida = tmp_path / "rasc" / x09.BLOCO / "results"
    assert (saida / "controles.csv").is_file() and (saida / "controles" / "CONTROLES_OK.json").is_file()
    assert json.loads((saida / "controles" / "CONTROLES_OK.json").read_text())["oficial"] is False
    # Um rascunho não habilita as etapas oficiais seguintes.
    _ganchos(monkeypatch, raiz)
    with pytest.raises(x09.EtapaAnteriorAusente):
        x09.executar_etapa(cfg, "extrair_b")
    # Fora do perfil completo também: com --rascunho, as etapas que leem data/externo/ são recusadas (conferência por
    # IA de 20/11/2026), para que nenhuma imagem real seja extraída para fora das três árvores da seção 6.
    cfg_fumaca = Config({**{k: cfg[k] for k in cfg}, "profile": "smoke"})
    for etapa in ("preparo", "extrair_b", "extrair_a", "avaliar"):
        with pytest.raises(x09.ModoRecusado):
            x09.ExecucaoX09(cfg_fumaca, etapa, rascunho=tmp_path / "rasc_fumaca")
    assert not (tmp_path / "rasc_fumaca").exists()


@pytest.mark.parametrize("caso", ["vazia", "formato", "anterior", "sem_adendo", "adendo_sem_nome", "hash_yaml",
                                  "sem_linha", "hash_plano"])
def test_trava_da_autorizacao_e_do_plano(projeto, tmp_path, monkeypatch, caso):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    plano = raiz / "docs" / "registros" / "extensao_a1_20261120" / "PLANO.md"
    texto = plano.read_text(encoding="utf-8")
    if caso == "vazia":
        p["autorizacao_do_autor"] = ""
    elif caso == "formato":
        p["autorizacao_do_autor"] = "21/11/2026"
    elif caso == "anterior":
        p["autorizacao_do_autor"] = "2026-11-19"
    elif caso == "sem_adendo":
        p["autorizacao_do_autor"] = "2026-11-30"
    elif caso == "adendo_sem_nome":
        plano.write_text(texto.replace("Decisões do autor para x09_bases_externas.", "Decisões do autor."), encoding="utf-8")
    elif caso == "hash_yaml":
        p["especificacao_sha256"] = "0" * 64
    elif caso == "sem_linha":
        plano.write_text(texto.replace(f"| X09 | `{ESPEC.name}`", "| X10 | `outro.md`"), encoding="utf-8")
    elif caso == "hash_plano":
        plano.write_text(texto.replace(SHA_ESPEC, "f" * 64), encoding="utf-8")
    _gravar_parametros(raiz, p)
    antes = _arvore(raiz)
    with pytest.raises(x09.TravaDoPlano):
        x09.executar_etapa(cfg, "preparo")
    assert _arvore(raiz) == antes


def test_etapas_exigem_o_marcador_da_anterior(projeto, tmp_path, monkeypatch):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    for etapa in ("extrair_b", "extrair_a", "avaliar"):
        with pytest.raises(x09.EtapaAnteriorAusente):
            x09.executar_etapa(cfg, etapa)
    x09.executar_etapa(cfg, "controles")
    # Sem PREPARO_OK nenhuma base é extraída.
    r = x09.executar_etapa(cfg, "extrair_b")
    assert {k: v["estado"] for k, v in r["bases"].items()} == {"utiris_nir": "sem_preparo", "cust_iris": "sem_preparo"}
    assert not (_art(raiz) / "openiris").exists()
    with pytest.raises(x09.ErroX09, match="já foi aprovada"):
        x09.executar_etapa(cfg, "controles")
    with pytest.raises(x09.ModoRecusado):
        x09.executar_etapa(cfg, "controles", aceitar_contagens="2026-11-21")


def test_marcador_alterado_e_recusado(oficial, tmp_path, monkeypatch):
    raiz, cfg = _copia(oficial[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    man = _res(raiz) / "manifestos" / "cust_iris.csv"
    man.write_text(man.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    ex = x09.ExecucaoX09(cfg, "extrair_b")
    with pytest.raises(x09.EtapaAnteriorAusente, match="mudou"):
        x09.ler_marcador(ex, "preparo/PREPARO_OK_cust_iris.json")


# ============================================================================
# 3. Divergências de contagem e de regra (seção 4.6)
# ============================================================================

def test_divergencia_de_contagem_para_sem_aceite_e_segue_com_adendo(projeto, tmp_path, monkeypatch):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    p["bases"]["cust_iris"]["esperado"]["imagens"] = 2880
    p["bases"]["cust_iris"]["esperado"]["pessoas"] = 360
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["cust_iris"]["estado"] == "parada_contagem"
    assert r["bases"]["utiris_nir"]["estado"] == "preparada"            # a outra base não é afetada
    assert not (_res(raiz) / "preparo/PREPARO_OK_cust_iris.json").exists()
    assert not (raiz / "data/externo/cust_iris/extraido").exists()
    assert not list((raiz / "data/externo/cust_iris").glob(".extraido_*"))
    div = json.loads((_res(raiz) / "preparo/divergencias_cust_iris.json").read_text(encoding="utf-8"))
    assert div["estado"] == "parada_contagem" and {d["item"] for d in div["divergencias"]} == {"n_imagens", "n_pessoas"}
    assert all(d["tipo"] == "contagem" for d in div["divergencias"])
    # Data sem adendo que cite a base: recusa.
    with pytest.raises(x09.TravaDoPlano):
        x09.executar_etapa(cfg, "preparo", aceitar_contagens="2026-11-22")
    # ADENDO 2: o aceite tem frase própria ("aceite de contagem de <chave>").
    _plano(raiz, "### Adendo 3 (2026-11-22). Contagens reais do x09_bases_externas\n\n"
                 "Aceite de contagem de cust_iris: 64 imagens, 8 pessoas.\n")
    r2 = x09.executar_etapa(cfg, "preparo", aceitar_contagens="2026-11-22")
    assert r2["bases"]["cust_iris"]["estado"] == "preparada" and r2["bases"]["cust_iris"]["adendo_contagem"] == "2026-11-22"
    assert r2["bases"]["utiris_nir"]["estado"] == "ja_preparada"
    marc = json.loads((_res(raiz) / "preparo/PREPARO_OK_cust_iris.json").read_text(encoding="utf-8"))
    assert marc["adendo_contagem"] == "2026-11-22" and marc["divergencias_de_contagem"]


def test_aceite_de_contagem_exige_frase_propria_e_parada_anterior_com_as_mesmas_divergencias(projeto, tmp_path,
                                                                                              monkeypatch):
    """ADENDO 2: o adendo de regra nova (data, nome do bloco e chave da base) não serve de aceite de contagem, e o
    aceite só vale depois de o preparo ter parado por contagem com as mesmas divergências."""
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    p["bases"]["cust_iris"]["esperado"]["imagens"] = 2880
    _gravar_parametros(raiz, p)
    _plano(raiz, "### Adendo 3 (2026-11-22). Contagens do x09_bases_externas\n\nAceite de contagem de cust_iris.\n")
    # Adendo com a frase, mas nenhuma parada anterior: o preparo ainda não achou as contagens.
    with pytest.raises(x09.TravaDoPlano, match="nenhum preparo anterior"):
        x09.executar_etapa(cfg, "preparo", aceitar_contagens="2026-11-22")
    assert not (_res(raiz) / "preparo/PREPARO_OK_cust_iris.json").exists()
    assert not (raiz / "data/externo/cust_iris/extraido").exists()
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["cust_iris"] == {"estado": "parada_contagem", "divergencias": ["n_imagens"]}
    # O adendo 2 fabricado traz a data, o bloco, a chave e as palavras "Aceite de contagem", mas não a frase própria.
    with pytest.raises(x09.TravaDoPlano, match="aceite de contagem de cust_iris"):
        x09.executar_etapa(cfg, "preparo", aceitar_contagens="2026-11-21")
    # Divergências diferentes das da parada registrada: recusa.
    p["bases"]["cust_iris"]["esperado"]["imagens"] = 2881
    _gravar_parametros(raiz, p)
    with pytest.raises(x09.TravaDoPlano, match="não são as da parada"):
        x09.executar_etapa(cfg, "preparo", aceitar_contagens="2026-11-22")
    assert not (_res(raiz) / "preparo/PREPARO_OK_cust_iris.json").exists()
    assert not list((raiz / "data/externo/cust_iris").glob(".extraido_*"))
    p["bases"]["cust_iris"]["esperado"]["imagens"] = 2880
    _gravar_parametros(raiz, p)
    r2 = x09.executar_etapa(cfg, "preparo", aceitar_contagens="2026-11-22")
    assert r2["bases"]["cust_iris"]["estado"] == "preparada" and r2["bases"]["cust_iris"]["adendo_contagem"] == "2026-11-22"


def test_cust_com_pasta_de_mascaras_bloqueia_na_c1_da_especificacao_e_c1_corrigida_so_vale_com_adendo(
        projeto, tmp_path, monkeypatch):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    b, s = _gravar_download(raiz, "cust_iris", "CUST-Iris.zip", lambda c: _zip_cust(c, mascaras=True))
    p["bases"]["cust_iris"].update(bytes=b, sha256_publicado=s, sha256_referencia=s)
    # C1 como a especificação a escreve: as duas pastas entram e o image_id se repete.
    p["bases"]["cust_iris"]["regra"].update(pastas_de_imagem=None, adendo=None)
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["cust_iris"] == {"estado": "bloqueada_regra", "divergencias": ["image_id_repetido"]}
    assert not (raiz / "data/externo/cust_iris/extraido").exists()       # nada é extraído
    div = json.loads((_res(raiz) / "preparo/divergencias_cust_iris.json").read_text(encoding="utf-8"))
    assert div["padroes_de_nome"]["pasta_imediata"] == {"CUST-Iris-V1": 64, "CUST-Iris-V1-Masks": 64}
    # C1 corrigida do ADENDO 2 no YAML sem a data do de acordo: continua bloqueada.
    p["bases"]["cust_iris"]["regra"]["pastas_de_imagem"] = ["CUST-Iris-V1"]
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["cust_iris"]["divergencias"] == ["regra_sem_adendo"]
    # Data no YAML sem adendo do plano que a traga: continua bloqueada.
    p["bases"]["cust_iris"]["regra"]["adendo"] = "2026-11-23"
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["cust_iris"]["divergencias"] == ["regra_sem_adendo"]
    # Com adendo datado que cita o bloco e a base: preparada, só com os JPEG; as máscaras ficam no inventário.
    _plano(raiz, "### Adendo 4 (2026-11-23). Regra nova do x09_bases_externas para cust_iris\n\nDe acordo do autor.\n")
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["cust_iris"]["estado"] == "preparada" and r["bases"]["cust_iris"]["n_imagens"] == 64
    assert all(q.suffix == ".jpg" for q in (raiz / "data/externo/cust_iris/extraido").rglob("*") if q.is_file())
    inv = _ler_csv(_res(raiz) / "preparo/inventario_zip_cust_iris.csv")
    mascaras = [l for l in inv if "/CUST-Iris-V1-Masks/" in l["membro"]]
    assert len(mascaras) == 64 and all(l["motivo"] == "fora das pastas da regra" and l["extraido"] == "false"
                                       for l in mascaras)
    assert sum(l["motivo"] == "selecionado" and l["extraido"] == "true" for l in inv) == 64
    marc = json.loads((_res(raiz) / "preparo/PREPARO_OK_cust_iris.json").read_text(encoding="utf-8"))
    assert marc["adendo_da_regra"] == "2026-11-23" and marc["regra"]["pastas_de_imagem"] == ["CUST-Iris-V1"]


def test_utiris_com_pasta_e_arquivo_divergentes_bloqueia_na_u2_da_especificacao_e_sai_na_u2_corrigida(
        projeto, tmp_path, monkeypatch):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    b, s = _gravar_download(raiz, "utiris", "UTIRIS_V.1.zip", lambda c: _zip_utiris(c, conflito=True))
    p["bases"]["utiris_nir"].update(bytes=b, sha256_referencia=s)
    p["bases"]["utiris_nir"]["regra"]["conflito_pasta_nome"] = "bloquear"       # U2 como a especificação a escreve
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["utiris_nir"] == {"estado": "bloqueada_regra", "divergencias": ["pasta_e_arquivo_divergem"]}
    assert r["bases"]["cust_iris"]["estado"] == "preparada"
    # U2 corrigida (ADENDO 2): as 2 imagens em conflito (uma por olho da pessoa 002) saem; a base para por contagem.
    p["bases"]["utiris_nir"]["regra"]["conflito_pasta_nome"] = "excluir"
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["utiris_nir"] == {"estado": "parada_contagem",
                                        "divergencias": ["n_imagens", "n_imagens_por_dimensao", "imagens_por_classe"]}
    assert not (raiz / "data/externo/utiris/extraido").exists()
    assert not list((raiz / "data/externo/utiris").glob(".extraido_*"))
    div = json.loads((_res(raiz) / "preparo/divergencias_utiris_nir.json").read_text(encoding="utf-8"))
    c = div["exclusoes"]["conflito_pasta_nome"]
    assert (c["n_imagens"], c["n_pessoas"], c["por_pessoa"]) == (2, 1, {"002": 2})
    assert {e["membro"] for e in c["imagens"]} == {"Infrared Images/002/002_L/Img_002_R_1_1.bmp",
                                                   "Infrared Images/002/002_R/Img_002_L_1_1.bmp"}
    assert div["exclusoes"]["dimensoes_fora"]["n_imagens"] == 0 and div["resumo"]["n_imagens"] == 52
    inv = {l["membro"]: l for l in _ler_csv(_res(raiz) / "preparo/inventario_zip_utiris_nir.csv")}
    for m in c["imagens"]:
        assert inv[m["membro"]]["motivo"] == "excluída: pessoa ou olho diferente entre pasta e nome"


def test_bmp_fora_das_dimensoes_bloqueia_na_u1_da_especificacao_e_sai_na_u1_corrigida(projeto, tmp_path, monkeypatch):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    p["bases"]["utiris_nir"]["regra"].update(dimensoes=[1000, 776], dimensoes_fora="bloquear")   # U1 da especificação
    p["bases"]["cust_iris"]["esperado"]["dimensoes"] = [480, 480]
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["utiris_nir"]["estado"] == "bloqueada_regra"
    assert r["bases"]["utiris_nir"]["divergencias"] == ["dimensoes_fora_da_regra"]
    assert r["bases"]["cust_iris"] == {"estado": "parada_contagem", "divergencias": ["dimensoes"]}
    assert not list((raiz / "data/externo").rglob("*.bmp")) and not list((raiz / "data/externo").rglob("*.jpg"))
    # U1 corrigida (ADENDO 2) com 1000×776: as 54 BMP fabricadas (100×78 e 96×75) saem e não sobra nenhuma imagem, o
    # que é divergência de regra (leitura conservadora); nada fica no disco.
    p["bases"]["utiris_nir"]["regra"]["dimensoes_fora"] = "excluir"
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["utiris_nir"] == {"estado": "bloqueada_regra",
                                        "divergencias": ["nenhuma_imagem_depois_das_exclusoes"]}
    div = json.loads((_res(raiz) / "preparo/divergencias_utiris_nir.json").read_text(encoding="utf-8"))
    d = div["exclusoes"]["dimensoes_fora"]
    assert (d["lidas"], d["n_imagens"], d["n_pessoas"]) == (True, UT_N, 6)
    assert d["por_dimensao"] == {"100x78": UT_N - UT_N_OUTRA, "96x75": UT_N_OUTRA}
    assert d["dimensoes_da_regra"] == [[1000, 776]]
    assert not list((raiz / "data/externo").rglob("*.bmp"))
    inv = _ler_csv(_res(raiz) / "preparo/inventario_zip_utiris_nir.csv")
    assert sum(l["motivo"] == "excluída: não tem 1000×776" for l in inv) == UT_N
    # Sem o ADENDO 5 (U1 do adendo 2, uma dimensão só), as imagens da segunda dimensão saem e a base para por contagem.
    p["bases"]["utiris_nir"]["regra"]["dimensoes"] = list(UT_DIM)
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["utiris_nir"]["estado"] == "parada_contagem"
    div = json.loads((_res(raiz) / "preparo/divergencias_utiris_nir.json").read_text(encoding="utf-8"))
    d = div["exclusoes"]["dimensoes_fora"]
    assert (d["n_imagens"], d["por_pessoa"], d["por_dimensao"]) == (UT_N_OUTRA, {UT_PESSOA_OUTRA: UT_N_OUTRA},
                                                                     {"96x75": UT_N_OUTRA})
    assert div["resumo"]["por_dimensao"] == {"100x78": {"n_imagens": UT_N - UT_N_OUTRA, "n_pessoas": 5, "n_classes": 10}}
    # ADENDO 5 (as duas dimensões): nenhuma imagem sai pela dimensão, e as contagens por dimensão vão para o marcador.
    p["bases"]["utiris_nir"]["regra"]["dimensoes"] = [list(UT_DIM), list(UT_DIM_OUTRA)]
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["utiris_nir"]["estado"] == "preparada"
    marc = json.loads((_res(raiz) / "preparo/PREPARO_OK_utiris_nir.json").read_text(encoding="utf-8"))
    assert marc["exclusoes"]["dimensoes_fora"]["n_imagens"] == 0
    assert marc["por_dimensao"] == {"100x78": {"n_imagens": UT_N - UT_N_OUTRA, "n_pessoas": 5, "n_classes": 10},
                                    "96x75": {"n_imagens": UT_N_OUTRA, "n_pessoas": 1, "n_classes": 2}}


@pytest.mark.parametrize("regra", ["adendo_5", "adendo_2"])
def test_utiris_com_os_padroes_e_conflitos_do_adendo_2_exclui_conta_e_relata(projeto, tmp_path, monkeypatch, regra):
    """ADENDO 2, de ponta a ponta: cada padrão de nome e cada conflito do item (b) do X09 numa UTIRIS fabricada, com a
    regra corrigida (U1 e U2), a parada por contagem, o aceite com frase própria, as cinco etapas e a frase fixa.

    ADENDO 5: com a regra que passa a valer (duas dimensões, aqui 100×78 e 96×75 no papel de 1000×776 e 960×752), as de
    96×75 ficam, só as de outra dimensão saem, o relatório conta as imagens por dimensão e traz a sensibilidade só com
    100×78. Com a U1 do adendo 2 (uma dimensão só), as de 96×75 saem e não há sensibilidade."""
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    b, s = _gravar_download(raiz, "utiris", "UTIRIS_V.1.zip", _zip_utiris_padroes)
    p["bases"]["utiris_nir"].update(bytes=b, sha256_referencia=s)
    if regra == "adendo_5":
        aceitas, dims_txt = (padroes.OK, padroes.OUTRA), "100×78 nem 96×75"
        p["bases"]["utiris_nir"]["regra"]["dimensoes"] = [list(padroes.OK), list(padroes.OUTRA)]
    else:
        aceitas, dims_txt = (padroes.OK,), "100×78"
        p["bases"]["utiris_nir"]["regra"]["dimensoes"] = list(padroes.OK)
    _gravar_parametros(raiz, p)
    membros = padroes.membros_utiris_padroes()
    esp = padroes.esperado_dos_padroes(membros, aceitas)
    mantidos = {c: f"utiris_nir/{pe}/{o}/{n}" for c, pe, o, n in esp["mantidos"]}
    pessoas = {pe for _, pe, _, _ in esp["mantidos"]}
    dims_de = {padroes.caminho_utiris(pe, o, n): d for pe, o, n, d in membros}
    r1 = x09.executar_etapa(cfg, "preparo")
    assert r1["bases"]["utiris_nir"]["estado"] == "parada_contagem" and r1["bases"]["cust_iris"]["estado"] == "preparada"
    assert set(r1["bases"]["utiris_nir"]["divergencias"]) == {"n_imagens", "n_pessoas", "n_classes",
                                                              "n_imagens_por_dimensao", "imagens_por_classe"}
    assert not (raiz / "data/externo/utiris/extraido").exists()
    assert not list((raiz / "data/externo/utiris").glob(".extraido_*"))
    with pytest.raises(x09.TravaDoPlano, match="aceite de contagem de utiris_nir"):
        x09.executar_etapa(cfg, "preparo", aceitar_contagens="2026-11-21")
    _plano(raiz, "### Adendo 3 (2026-11-22). Contagens reais do x09_bases_externas\n\n"
                 "Aceite de contagem de utiris_nir, com os números da parada.\n")
    r2 = x09.executar_etapa(cfg, "preparo", aceitar_contagens="2026-11-22")
    assert r2["bases"]["utiris_nir"]["estado"] == "preparada"
    assert r2["bases"]["utiris_nir"]["n_imagens"] == len(mantidos)
    r = _res(raiz)
    # Manifesto e pasta extraido/: só as imagens mantidas; as pastas das pessoas que saíram inteiras não existem.
    man = xd.ler_manifesto(r / "manifestos/utiris_nir.csv")
    assert sorted(man["image_id"]) == sorted(mantidos.values())
    assert set(zip(man["width"], man["height"])) == set(aceitas)
    extraido = raiz / "data/externo/utiris/extraido"
    assert xd.arquivos_extraidos(extraido) == set(mantidos)
    sairam_inteiras = {m[0] for m in membros} - pessoas
    assert sairam_inteiras == ({"910", "913", "914"} if regra == "adendo_5" else {"910", "912", "913", "914", "936"})
    for pessoa in sairam_inteiras:
        assert not (extraido / "Infrared Images" / pessoa).exists(), pessoa
    assert int((man["class_id"] == "utiris_nir:990:L").sum()) == 1        # classe com uma imagem continua na base
    if regra == "adendo_5":
        assert int((man["class_id"] == "utiris_nir:936:L").sum()) == 3   # ADENDO 5: as de 96×75 da pessoa 936 ficam
    # Inventário: motivo de cada exclusão e coluna extraido.
    inv = {l["membro"]: l for l in _ler_csv(r / "preparo/inventario_zip_utiris_nir.csv")}
    for c in esp["conflito"]:
        assert (inv[c[0]]["motivo"], inv[c[0]]["extraido"]) == (xd.MOTIVO_CONFLITO, "false")
    for c in esp["dimensao"]:
        assert (inv[c[0]]["motivo"], inv[c[0]]["extraido"]) == (f"excluída: não tem {dims_txt}", "false")
    assert {m for m, l in inv.items() if l["extraido"] == "true"} == set(mantidos)
    assert inv["__MACOSX/._Readme.rtf"]["motivo"] == "ignorado: pasta __MACOSX"
    # Resumo e marcador: contagem por pessoa e dimensões lidas.
    conflito_por_pessoa, dim_por_pessoa, por_dim = {}, {}, {}
    for _, pe, _, _ in esp["conflito"]:
        conflito_por_pessoa[pe] = conflito_por_pessoa.get(pe, 0) + 1
    for _, pe, _, (w, h) in esp["dimensao"]:
        dim_por_pessoa[pe] = dim_por_pessoa.get(pe, 0) + 1
        por_dim[f"{w}x{h}"] = por_dim.get(f"{w}x{h}", 0) + 1
    assert conflito_por_pessoa == {"908": 1, "910": 10, "936": 4, "990": 2}
    if regra == "adendo_5":
        assert dim_por_pessoa == {"913": 8, "914": 4} and por_dim == {"78x100": 8, "90x70": 4}
        lidas = "8 com 78×100 e 4 com 90×70"
    else:
        assert dim_por_pessoa == {"912": 10, "913": 8, "914": 4, "936": 6}
        assert por_dim == {"96x75": 16, "78x100": 8, "90x70": 4}
        lidas = "16 com 96×75, 8 com 78×100 e 4 com 90×70"
    resumo = json.loads((r / "manifestos/utiris_nir_resumo.json").read_text(encoding="utf-8"))
    marc = json.loads((r / "preparo/PREPARO_OK_utiris_nir.json").read_text(encoding="utf-8"))
    for exc in (resumo["exclusoes"], marc["exclusoes"]):
        assert exc["conflito_pasta_nome"]["por_pessoa"] == conflito_por_pessoa
        assert exc["dimensoes_fora"]["por_pessoa"] == dim_por_pessoa and exc["dimensoes_fora"]["por_dimensao"] == por_dim
        assert {(e["membro"], e["largura"], e["altura"]) for e in exc["dimensoes_fora"]["imagens"]} == \
            {(c[0], c[3][0], c[3][1]) for c in esp["dimensao"]}
    # ADENDO 5: contagens por dimensão das imagens que ficaram, no resumo e no marcador.
    por_dim_mantidas: dict = {}
    for c, pe, o, _ in esp["mantidos"]:
        k = "{}x{}".format(*dims_de[c])
        g = por_dim_mantidas.setdefault(k, {"imagens": 0, "pessoas": set(), "classes": set()})
        g["imagens"] += 1
        g["pessoas"].add(pe)
        g["classes"].add((pe, o))
    esperado_por_dim = {"{}x{}".format(*d): {"n_imagens": por_dim_mantidas[f"{d[0]}x{d[1]}"]["imagens"],
                                             "n_pessoas": len(por_dim_mantidas[f"{d[0]}x{d[1]}"]["pessoas"]),
                                             "n_classes": len(por_dim_mantidas[f"{d[0]}x{d[1]}"]["classes"])}
                        for d in aceitas}
    assert resumo["por_dimensao"] == marc["por_dimensao"] == esperado_por_dim
    assert resumo["tamanhos"] == {k: v["n_imagens"] for k, v in esperado_por_dim.items()}
    assert resumo["n_imagens"] == len(mantidos)
    assert marc["n_rotulados"] == len(mantidos) + len(esp["dimensao"]) and marc["n_extraidos"] == len(mantidos)
    assert (marc["adendo_da_regra"], marc["adendo_contagem"]) == ("2026-11-21", "2026-11-22")
    assert marc["regra"]["conflito_pasta_nome"] == marc["regra"]["dimensoes_fora"] == "excluir"
    assert marc["regra"]["dimensoes"] == [list(d) for d in aceitas]
    # As etapas seguintes só veem as imagens mantidas.
    for etapa in ("controles", "extrair_b", "extrair_a", "avaliar"):
        x09.executar_etapa(cfg, etapa)
    with np.load(_art(raiz) / "openiris/utiris_nir/codes.npz") as d:
        assert sorted(str(i) for i in d["image_ids"]) == sorted(mantidos.values())
    assert np.load(_art(raiz) / "cache/utiris_nir_150x150_pad255.npy").shape == (len(mantidos), 150, 150)
    frase = (f"Na UTIRIS, {len(esp['conflito'])} imagens de {len(conflito_por_pessoa)} pessoas ficaram fora por pessoa "
             f"ou olho diferente entre pasta e nome do arquivo, e {len(esp['dimensao'])} imagens de {len(dim_por_pessoa)} "
             f"pessoas por não terem {dims_txt} ({lidas}). Os resultados da UTIRIS valem para as "
             f"{len(mantidos)} imagens de {len(pessoas)} pessoas restantes.")
    rel = (r / "relatorio.md").read_text(encoding="utf-8")
    assert frase in rel and x09.contem_palavra_proibida(frase) == []
    res_final = json.loads((r / "resumo.json").read_text(encoding="utf-8"))
    assert res_final["frases"]["utiris_nir"]["exclusoes"] == frase and res_final["frases"]["cust_iris"]["exclusoes"] is None
    # ADENDO 5: a frase das contagens por dimensão.
    itens = [f"{v['n_imagens']} imagens de {k.replace('x', '×')} ({v['n_pessoas']} pessoas)"
             for k, v in esperado_por_dim.items()]
    frase_dim = ("Pelas dimensões lidas no preparo (largura × altura), ficaram na base "
                 + (itens[0] if len(itens) == 1 else ", ".join(itens[:-1]) + " e " + itens[-1]) + ".")
    assert frase_dim in rel and res_final["frases"]["utiris_nir"]["dimensoes"] == frase_dim
    assert res_final["frases"]["cust_iris"]["dimensoes"] is None
    sens = [l for l in _ler_csv(r / "sensibilidade_dimensao.csv") if l["base"] == "utiris_nir"]
    if regra == "adendo_5":
        frase_s = x09.frase_sensibilidade_dimensao(padroes.OK, [padroes.OUTRA])
        assert res_final["frases"]["utiris_nir"]["sensibilidade_dimensao"] == frase_s and frase_s in rel
        assert {l["subconjunto"] for l in sens} == {"todas", "so_100x78"}
        so = [l for l in sens if l["subconjunto"] == "so_100x78"]
        assert all(int(l["n_imagens"]) == esperado_por_dim["100x78"]["n_imagens"] for l in so)
        assert all(int(l["n_pessoas"]) == esperado_por_dim["100x78"]["n_pessoas"] for l in so)
    else:
        assert res_final["frases"]["utiris_nir"]["sensibilidade_dimensao"] is None and sens == []
        assert "Sensibilidade descritiva do adendo 5" not in rel


@pytest.mark.parametrize("caso,motivo", [("sem_autorizacao", "download não autorizado"),
                                         ("sha_publicado", "o SHA-256 publicado não confere"),
                                         ("sem_arquivo", "não está na máquina")])
def test_base_nao_executada(projeto, tmp_path, monkeypatch, caso, motivo):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    if caso == "sem_autorizacao":
        p["bases"]["cust_iris"]["download_autorizado"] = False
    elif caso == "sha_publicado":
        p["bases"]["cust_iris"]["sha256_publicado"] = "0" * 64
    else:
        (raiz / "data/externo/cust_iris/original/CUST-Iris.zip").unlink()
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["cust_iris"]["estado"] == "nao_executada" and motivo in r["bases"]["cust_iris"]["motivo"]
    assert x09.frase_l9("nao_executada", "CUST-Iris", motivo=r["bases"]["cust_iris"]["motivo"]).startswith(
        "A CUST-Iris não foi executada: ")


def test_hash_repetido_em_outra_base_e_divergencia_de_regra(projeto, tmp_path, monkeypatch):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    with zipfile.ZipFile(raiz / "data/externo/cust_iris/original/CUST-Iris.zip") as zf:
        sha = hashlib.sha256(zf.read("CUST-Iris/CUST-Iris-V1/1_1_1.jpg")).hexdigest()
    m = layout.manifest_path(cfg, "lamp")
    m.write_text(m.read_text(encoding="utf-8").rstrip("\n") + f"\nlamp/002/L/y,lamp,002,L,lamp:002:L,y.jpg,640,480,{sha}\n",
                 encoding="utf-8")
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["cust_iris"] == {"estado": "bloqueada_regra", "divergencias": ["hash_em_outra_base"]}


# ============================================================================
# 4. Extrator do sistema B (seções 4.9 e 4.15)
# ============================================================================

def test_comando_do_extrator_absoluto_e_offline_com_outro_diretorio(oficial, tmp_path, monkeypatch):
    raiz, cfg, *_ = oficial
    _ganchos(monkeypatch, raiz)
    monkeypatch.chdir(tmp_path)
    ex = x09.ExecucaoX09(cfg, "extrair_b")
    man = (_res(raiz) / "manifestos/cust_iris.csv").resolve()
    dados = (raiz / "data/externo/cust_iris/extraido").resolve()
    saida = _art(raiz).resolve() / "openiris/cust_iris/codes.npz"
    cmd = x09.comando_do_extrator(ex, man, dados, saida, "cust_iris")
    assert cmd[0] == sys.executable and Path(cmd[1]).name == "openiris_extract.py"
    caminhos = [cmd[cmd.index(f) + 1] for f in ("--manifest", "--raw-root", "--out", "--log")]
    assert all(Path(c).is_absolute() for c in caminhos)
    assert all(ex._permitido(Path(c)) for c in caminhos[2:])
    assert "--disable-quality-gates" not in cmd and "--force" not in cmd
    assert x09.comando_do_extrator(ex, man, dados, saida, "cust_iris", forcar=True)[-1] == "--force"
    env = x09.ambiente_do_filho()
    assert env["HF_HUB_OFFLINE"] == "1" and "PYTHONPATH" not in env and "VIRTUAL_ENV" not in env
    with pytest.raises(x09.EscritaRecusada):
        x09.comando_do_extrator(ex, Path("rel.csv"), dados, saida, "cust_iris")
    with pytest.raises(x09.EscritaRecusada):
        x09.comando_do_extrator(ex, man, dados, Path("codes.npz"), "cust_iris")
    with pytest.raises(x09.EscritaRecusada):
        x09.comando_do_extrator(ex, man, dados, (raiz / "artifacts/full/openiris/x/codes.npz").resolve(), "cust_iris")


def _ate_extrair_b(projeto, tmp_path, monkeypatch, cenario: dict, opcao: str = "a"):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    p["falha_infra_persistente"] = opcao
    _gravar_parametros(raiz, p)
    x09.executar_etapa(cfg, "preparo")
    x09.executar_etapa(cfg, "controles")
    ids = xd.ler_manifesto(_res(raiz) / "manifestos/cust_iris.csv")["image_id"].tolist()
    CENARIO.update({k: (v if isinstance(v, bool) else set(ids[:v])) for k, v in cenario.items()})
    return raiz, cfg, x09.executar_etapa(cfg, "extrair_b")


def test_falha_de_leitura_bloqueia_a_base(projeto, tmp_path, monkeypatch):
    raiz, cfg, r = _ate_extrair_b(projeto, tmp_path, monkeypatch, {"leitura": 2})
    assert r["bases"]["cust_iris"]["estado"] == "bloqueada_leitura"
    assert r["bases"]["utiris_nir"]["estado"] == "ok"
    r_a = x09.executar_etapa(cfg, "extrair_a")
    assert r_a["bases"]["cust_iris"]["estado"] == "nao_avaliada"
    assert not (_art(raiz) / "embeddings/fold0/embeddings_cust_iris.npz").exists()
    res = x09.executar_etapa(cfg, "avaliar")
    assert res["bases_avaliadas"] == ["utiris_nir"] and res["estados"]["cust_iris"]["caso"] == "leitura"
    rel = (_res(raiz) / "relatorio.md").read_text(encoding="utf-8")
    assert "A CUST-Iris não foi avaliada: 2 imagem(ns) lida(s) no ambiente principal não foi(ram) lida(s)" in rel
    assert "A outra base não foi executada:" in rel


def test_falha_infra_e_refeita_uma_vez_e_se_persistir_a_base_nao_e_avaliada(projeto, tmp_path, monkeypatch):
    raiz, cfg, r = _ate_extrair_b(projeto, tmp_path, monkeypatch, {"infra": 3, "infra_persiste": True})
    est = r["bases"]["cust_iris"]
    assert est["estado"] == "nao_avaliada_infra" and len(est["infra_repetidas"]) == 3
    assert [c["forcar"] for c in CENARIO["chamadas"] if c["dataset"] == "cust_iris"] == [False, True]
    assert (_res(raiz) / "tentativas/extrair_b_cust_iris_primeira.json").is_file()
    res = x09.executar_etapa(cfg, "avaliar") if x09.executar_etapa(cfg, "extrair_a") else None
    assert res["estados"]["cust_iris"]["caso"] == "infra"
    rel = (_res(raiz) / "relatorio.md").read_text(encoding="utf-8")
    assert ("A CUST-Iris não foi avaliada: a extração do open-iris terminou com 3 imagem(ns) sem resultado por "
            "processo encerrado ou tempo esgotado, em duas tentativas (3 delas nas duas).") in rel
    assert "isso conta contra B nesta base e é relatado assim, sem taxa" in rel


def test_falha_infra_que_some_na_segunda_tentativa_segue(projeto, tmp_path, monkeypatch):
    raiz, cfg, r = _ate_extrair_b(projeto, tmp_path, monkeypatch, {"infra": 2, "infra_persiste": False})
    assert r["bases"]["cust_iris"]["estado"] == "ok"
    assert [c["forcar"] for c in CENARIO["chamadas"] if c["dataset"] == "cust_iris"] == [False, True]


def test_falha_infra_persistente_com_a_opcao_b_conta_como_falha_de_b(projeto, tmp_path, monkeypatch):
    raiz, cfg, r = _ate_extrair_b(projeto, tmp_path, monkeypatch, {"infra": 2, "infra_persiste": True}, opcao="b")
    assert r["bases"]["cust_iris"]["estado"] == "ok_com_infra"
    x09.executar_etapa(cfg, "extrair_a")
    x09.executar_etapa(cfg, "avaliar")
    motivos = _ler_csv(_res(raiz) / "falhas_b_motivos.csv")
    assert any(m["base"] == "cust_iris" and m["origem"] == "infra" and m["n"] == "2" for m in motivos)


# ============================================================================
# 5. Controles de regressão (seção 5)
# ============================================================================

def test_controles_registrados_e_aprovados(oficial):
    raiz = oficial[0]
    linhas = _ler_csv(_res(raiz) / "controles.csv")
    nomes = " ".join(l["controle"] for l in linhas)
    for r in ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10"):
        assert f"{r} " in nomes, r
    assert all(l["passou"] == "true" for l in linhas)
    r7 = next(l for l in linhas if l["controle"].startswith("R7"))
    assert x09.FRASE_R7 in r7["fonte"]
    marc = json.loads((_res(raiz) / "controles/CONTROLES_OK.json").read_text())
    assert marc["r7_rodou"] is False and marc["codigo_id"] == "codigo-teste"


def _tamper(raiz: Path, caso: str, monkeypatch) -> None:
    p = _ler_parametros(raiz)
    c = p["controles"]
    if caso == "R0":
        p["sementes"]["esperadas"][0] += 1
    elif caso == "R1":
        p["limiares"]["a"]["2"]["fmr_0.001"] += 1e-9
    elif caso == "R2":
        c["r2"]["opencv"] = "4.0.0"
    elif caso == "R3":
        c["r3"]["eer"]["1"] += 1e-3
    elif caso == "R4":
        c["r4"]["sem_template"] += 1
    elif caso == "R5":
        c["r5"]["impostores_todos"] += 1
    elif caso == "R6":
        c["r6"]["versoes"]["onnxruntime"] = "1.17.0"
    elif caso == "R8":
        c["r8"]["diff"][1] += 1e-15
    elif caso == "R9":
        c["r9"]["fmr"][3] += 1e-9
    elif caso == "R10":
        c["r10"]["omit"]["falsos_aceites"][4] += 1
    elif caso == "R10_troca":
        monkeypatch.setattr(x09, "POLITICA_DO_LIMIAR_B", {"reject": "omit", "omit": "reject"})
    _gravar_parametros(raiz, p)


@pytest.mark.parametrize("caso", ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "R8", "R9", "R10", "R10_troca"])
def test_controle_que_falha_para_a_etapa_sem_gravar_numero_novo(projeto, tmp_path, monkeypatch, caso):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    _tamper(raiz, caso, monkeypatch)
    with pytest.raises(x09.ControleFalhou):
        x09.executar_etapa(cfg, "controles")
    r = _res(raiz)
    assert not (r / "controles.csv").exists() and not (r / "controles" / "CONTROLES_OK.json").exists()
    assert not (_art(raiz) / "controles").exists()
    tent = list((r / "tentativas").glob("controles_*.json"))
    assert len(tent) == 1 and json.loads(tent[0].read_text())["concluida"] is False
    proc = json.loads((r / "PROCEDENCIA.json").read_text())
    assert proc["etapas"] == {} and proc["tentativas"][0]["etapa"] == "controles"
    with pytest.raises(x09.EtapaAnteriorAusente):
        x09.executar_etapa(cfg, "extrair_b")


def test_embedding_nao_finito_para_e_registra_a_tentativa(projeto, tmp_path, monkeypatch):
    """Seção 4.15 (conferência por IA de 20/11/2026): embedding não finito para a etapa e deixa a tentativa."""
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)

    class EmbedderNaN(EmbedderFalso):
        def embed_preprocessed(self, imgs, batch_size=None):
            e = super().embed_preprocessed(imgs, batch_size)
            e[0, 0] = np.nan
            return e

    monkeypatch.setattr(x09, "carregar_embedder", lambda cfg, k, lote: EmbedderNaN(k))
    with pytest.raises(x09.ControleFalhou):
        x09.executar_etapa(cfg, "controles")
    r = _res(raiz)
    assert not (r / "controles" / "CONTROLES_OK.json").exists()
    tent = list((r / "tentativas").glob("controles_*.json"))
    assert len(tent) == 1 and "não finito" in json.loads(tent[0].read_text())["resumo"]["erro"]


def test_r10_detecta_politica_trocada_num_conjunto_com_falhas():
    """Num conjunto sintético com falhas, aplicar o limiar omit com a política reject (ou o contrário) muda as taxas."""
    ids = [f"t/{s:03d}/{e}/{j}" for s in range(6) for e in "LR" for j in range(3)]
    a, m = data_pairs.build_pairset(ids, [i.split("/")[1] for i in ids], [i.rsplit("/", 1)[0] for i in ids],
                                    content_hashes=[hashlib.sha256(i.encode()).hexdigest() for i in ids])
    ps = layout.PairSet(name="t", meta=m, **{k: a[k] for k in layout.PAIRSET_ARRAYS})
    rng = np.random.default_rng(3)
    s = np.where(ps.label == 1, rng.normal(0.7, 0.05, ps.n_pairs), rng.normal(0.5, 0.05, ps.n_pairs)).astype(np.float32)
    s[rng.random(ps.n_pairs) < 0.2] = np.nan
    rej, om = x09.taxas_no_limiar(s, ps, "reject", 0.6, None), x09.taxas_no_limiar(s, ps, "omit", 0.6, None)
    assert rej.falsos_aceites == om.falsos_aceites and rej.fmr != om.fmr and rej.fnmr != om.fnmr
    g, i = biometric.split_scores(s, ps.label)
    for t, pol in ((rej, "reject"), (om, "omit")):
        assert (t.fmr, t.fnmr) == pytest.approx(biometric.rates_at_threshold(g, i, 0.6, pol), abs=1e-15)


def test_r9_taxas_com_multiplicidade_1_iguais_a_rates_at_threshold():
    ids = [f"t/{s:03d}/{e}/{j}" for s in range(5) for e in "LR" for j in range(4)]
    a, m = data_pairs.build_pairset(ids, [i.split("/")[1] for i in ids], [i.rsplit("/", 1)[0] for i in ids],
                                    content_hashes=[hashlib.sha256(i.encode()).hexdigest() for i in ids])
    ps = layout.PairSet(name="t", meta=m, **{k: a[k] for k in layout.PAIRSET_ARRAYS})
    s = np.random.default_rng(9).random(ps.n_pairs).astype(np.float32)
    g, i = biometric.split_scores(s, ps.label)
    for t in (0.1, 0.5, 0.93):
        tx = x09.taxas_no_limiar(s, ps, "reject", t, np.ones((3, len(ps.subjects))))
        assert (tx.fmr, tx.fnmr) == pytest.approx(biometric.rates_at_threshold(g, i, t, "reject"), abs=1e-15)
        assert np.allclose(tx.fmr_replicas, tx.fmr) and np.allclose(tx.fnmr_replicas, tx.fnmr)


# ============================================================================
# 6. Números contra cálculo independente
# ============================================================================

def _linha(linhas, **f):
    sel = [l for l in linhas if all(str(l[k]) == str(v) for k, v in f.items())]
    assert len(sel) == 1, f
    return sel[0]


def test_escores_e_metricas_contra_calculo_independente(oficial):
    raiz, cfg, *_ = oficial
    r, a = _res(raiz), _art(raiz)
    p = _ler_parametros(raiz)
    pm = _ler_csv(r / "metricas_por_modelo.csv")
    ag = _ler_csv(r / "metricas_agregado.csv")
    dif = _ler_csv(r / "diferencas.csv")
    for chave in ("utiris_nir", "cust_iris"):
        with np.load(a / f"pares/{chave}_all.npz") as d:
            label, subj_a, subj_b, ids = d["label"], d["subj_a"], d["subj_b"], [str(x) for x in d["image_ids"]]
            idx_a, idx_b = d["idx_a"], d["idx_b"]
        b = np.load(a / f"escores/scores_openiris_{chave}_all.npz")["score"]
        # B: casamento refeito direto de codes.npz.
        from irisauth.baseline.codes import load_codes

        codes = load_codes(a / f"openiris/{chave}/codes.npz")
        pos = {i: j for j, i in enumerate(codes.image_ids)}
        rows = np.asarray([pos[i] for i in ids])
        b2 = hamming.score_pairs(codes.iris_codes, codes.mask_codes, codes.ok, codes.code_shape, rows[idx_a], rows[idx_b])
        assert np.array_equal(b, b2, equal_nan=True)
        gb, ib = biometric.split_scores(b, label)
        eer_b = biometric.eer(gb, ib, "reject")
        assert float(_linha(pm, base=chave, leitura="reject", sistema="B", metrica="eer")["valor"]) == pytest.approx(eer_b, abs=1e-15)
        assert float(_linha(pm, base=chave, leitura="omit_b", sistema="B", metrica="eer")["valor"]) == \
            pytest.approx(biometric.eer(gb, ib, "omit"), abs=1e-15)
        eers = []
        for k in FOLDS:
            s = np.load(a / f"escores/fold{k}/scores_cnn_{chave}_all.npz")["score"]
            emb = np.load(a / f"embeddings/fold{k}/embeddings_{chave}.npz")
            cache = np.load(a / f"cache/{chave}_150x150_pad255.npy")
            assert np.array_equal(emb["embeddings"], EmbedderFalso(k).embed_preprocessed(cache))
            e = emb["embeddings"].astype(np.float32)
            pos_e = {str(i): j for j, i in enumerate(emb["image_ids"])}
            ra, rb = np.asarray([pos_e[ids[j]] for j in idx_a]), np.asarray([pos_e[ids[j]] for j in idx_b])
            assert np.allclose(s, np.einsum("ij,ij->i", e[ra], e[rb]), atol=1e-6)
            g, i = biometric.split_scores(s, label)
            eers.append(biometric.eer(g, i, "reject"))
            assert float(_linha(pm, base=chave, leitura="reject", sistema="A", fold=k, metrica="eer")["valor"]) == \
                pytest.approx(eers[-1], abs=1e-15)
            assert float(_linha(dif, base=chave, leitura="reject", escopo=k, metrica="eer")["estimativa"]) == \
                pytest.approx(eers[-1] - eer_b, abs=1e-15)
            # Pares em comum: A com NaN onde B não tem escore, política omit.
            ac = np.where(np.isnan(b), np.nan, s)
            g, i = biometric.split_scores(ac, label)
            assert float(_linha(pm, base=chave, leitura="pares_em_comum", sistema="A", fold=k, metrica="eer")["valor"]) == \
                pytest.approx(biometric.eer(g, i, "omit"), abs=1e-15)
        # Agregado = média dos cinco modelos; desvio com ddof = 1.
        lin = _linha(ag, base=chave, leitura="reject", sistema="A", metrica="eer")
        assert float(lin["media"]) == pytest.approx(np.mean(eers), abs=1e-15)
        assert float(lin["desvio"]) == pytest.approx(np.std(eers, ddof=1), abs=1e-15)
        assert int(lin["n_modelos"]) == 5
        # Bootstrap: a mesma matriz de multiplicidades (semente do índice da base) em todos os modelos.
        sem = x09.semente_do_indice(p, p["bases"][chave]["semente_indice"])
        M = draw_multiplicities(len(np.unique(np.concatenate([subj_a, subj_b]))), N_BOOT, sem)
        boot = np.load(a / f"bootstrap/{chave}.npz")
        s0 = np.load(a / f"escores/fold0/scores_cnn_{chave}_all.npz")["score"]
        ref = paired_bootstrap(s0, b, label, subj_a, subj_b, metrics=("eer",), n_boot=N_BOOT, nan_policy="reject",
                               n_subjects=M.shape[1], multiplicities=M)
        assert np.array_equal(boot[f"{chave}__reject__diff_fold0__eer"], ref.diff["eer"].samples, equal_nan=True)


def test_falha_de_b_e_limiar_a_priori_contra_contagem_direta(oficial):
    raiz, cfg, *_ = oficial
    r, a = _res(raiz), _art(raiz)
    p = _ler_parametros(raiz)
    fb = _ler_csv(r / "falhas_b.csv")
    lap = _ler_csv(r / "limiar_a_priori.csv")
    from irisauth.baseline.codes import load_codes

    for chave in ("utiris_nir", "cust_iris"):
        codes = load_codes(a / f"openiris/{chave}/codes.npz")
        lin = _linha(fb, base=chave)
        assert int(lin["n_sem_template"]) == int((~codes.ok).sum()) and int(lin["n_imagens"]) == len(codes)
        assert float(lin["taxa"]) == pytest.approx((~codes.ok).mean(), abs=1e-15)
        with np.load(a / f"pares/{chave}_all.npz") as d:
            label = d["label"]
        b = np.load(a / f"escores/scores_openiris_{chave}_all.npz")["score"]
        gb, ib = b[label == 1], b[label == 0]
        assert float(lin["frac_impostores_sem_comparacao"]) == pytest.approx(np.isnan(ib).mean(), abs=1e-15)
        for k in FOLDS:
            t = p["limiares"]["a"][str(k)]["fmr_0.001"]
            s = np.load(a / f"escores/fold{k}/scores_cnn_{chave}_all.npz")["score"]
            g, i = s[label == 1], s[label == 0]
            la = _linha(lap, base=chave, sistema="A", politica="reject", fold=k, chave="fmr_0.001")
            assert int(la["falsos_aceites"]) == int((i >= t).sum())
            assert float(la["fmr_externa"]) == pytest.approx((i >= t).mean(), abs=1e-15)
            assert float(la["rho"]) == pytest.approx((i >= t).mean() / 0.001, abs=1e-9)
            for pol in ("reject", "omit"):
                t = p["limiares"]["b"][pol][str(k)]["fmr_0.001"]
                lb = _linha(lap, base=chave, sistema="B", politica=pol, fold=k, chave="fmr_0.001")
                assert float(lb["limiar"]) == t
                fa = int((ib[np.isfinite(ib)] >= t).sum())
                assert int(lb["falsos_aceites"]) == fa
                den = ib.size if pol == "reject" else np.isfinite(ib).sum()
                assert float(lb["fmr_externa"]) == pytest.approx(fa / den, abs=1e-15)
                q0 = (120 - k) / 1000
                assert float(lb["frac_impostores_sem_comparacao_origem"]) == pytest.approx(q0, abs=1e-15)
        resumo = [l for l in lap if l["base"] == chave and l["fold"] in ("minimo", "maximo", "media")]
        assert len(resumo) == 3 * 3 * 3


def test_relatorio_frases_rotulo_e_palavras_proibidas(oficial):
    raiz = oficial[0]
    rel = (_res(raiz) / "relatorio.md").read_text(encoding="utf-8")
    assert rel.startswith(f"# {x09.DESCRICAO} [EXTENSÃO, post hoc")
    assert "plano de análise fixado em cópia local com hash antes dos escores novos, sem registro externo" in rel
    for trecho in ("No CASIA, as taxas por imagem foram 7,78% (Thousand), 0,95% (Interval) e 2,23% (Lamp)",
                   "Com a política reject, a EER de A foi de", x09.FRASE_REGUA,
                   "A comparação entre bases não é pareada, porque as pessoas são outras.",
                   "Com o limiar fixado na validação do Thousand para FMR de 0,1% (um por fold), A teve na",
                   "(cinco limiares, um por fold), B teve na", "Só nos pares que B compara (limiar e política omit)",
                   "contra 11,6% a 12,0% na validação do Thousand", x09.FRASE_DISPERSAO,
                   "As duas bases são de sessão única", x09.FRASE_R7,
                   "Os sistemas dos blocos X03, X07 e X08 não entraram neste bloco:", x09.NOTA_UTIRIS):
        assert trecho in rel, trecho
    assert "Leitura conjunta das duas bases (L7)" in rel
    corpo = rel.split("\n", 6)[-1]
    assert x09.contem_palavra_proibida(corpo) == []
    resumo = json.loads((_res(raiz) / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["n_intervalos"] > 0 and resumo["sementes"] == {"utiris_nir": 787968127, "cust_iris": 1654648512}
    texto_frases = json.dumps(resumo["frases"], ensure_ascii=False)
    assert x09.contem_palavra_proibida(texto_frases) == []
    for nome in ("fig_det_utiris_nir.png", "fig_limiar_a_priori.png", "fig_eer_por_base.png"):
        assert (_res(raiz) / nome).stat().st_size > 1000
    # Seção 6: o relatório traz as três figuras (conferência por IA de 20/11/2026).
    for nome in ("fig_det_utiris_nir.png", "fig_det_cust_iris.png", "fig_limiar_a_priori.png", "fig_eer_por_base.png"):
        assert f"]({nome})" in rel, nome
    # ADENDO 2: com a regra corrigida e nenhuma exclusão, a frase fixa sai sem a segunda oração. ADENDO 5: as imagens
    # de 96×75 (papel de 960×752) ficam e não contam como exclusão.
    n_ut = sum(5 if int(s) % 2 else 4 for s in UT_PESSOAS) * 2
    assert ("Na UTIRIS, 0 imagens de 0 pessoas ficaram fora por pessoa ou olho diferente entre pasta e nome do arquivo. "
            f"Os resultados da UTIRIS valem para as {n_ut} imagens de {len(UT_PESSOAS)} pessoas restantes.") in rel
    assert resumo["frases"]["cust_iris"]["exclusoes"] is None
    # ADENDO 5: contagens por dimensão e sensibilidade descritiva, depois das leituras da UTIRIS e antes da CUST-Iris.
    frase_dim = (f"Pelas dimensões lidas no preparo (largura × altura), ficaram na base {UT_N - UT_N_OUTRA} imagens de "
                 f"100×78 ({len(UT_PESSOAS) - 1} pessoas) e {UT_N_OUTRA} imagens de 96×75 (1 pessoa).")
    assert frase_dim in rel and resumo["frases"]["utiris_nir"]["dimensoes"] == frase_dim
    frase_s = x09.frase_sensibilidade_dimensao(UT_DIM, [UT_DIM_OUTRA])
    assert resumo["frases"]["utiris_nir"]["sensibilidade_dimensao"] == frase_s
    assert f"**Sensibilidade descritiva (adendo 5).** {frase_s}" in rel
    assert rel.index(frase_s) < rel.index("## CUST-Iris") and "| Só 100×78 |" in rel
    assert resumo["frases"]["cust_iris"]["sensibilidade_dimensao"] is None
    assert x09.contem_palavra_proibida(frase_s) == [] and x09.contem_palavra_proibida(frase_dim) == []


def test_frase_fixa_das_exclusoes_do_adendo_2():
    """Texto do adendo 2: a segunda oração sai com n_d = 0. ADENDO 5: com o YAML do bloco, as dimensões são 1000×776 e
    960×752 ("por não terem 1000×776 nem 960×752"); com a U1 do adendo 2, só 1000×776."""
    assert x09.frase_exclusoes_utiris(5, 2, 1200, 3, {"999x777": 200, "640x480": 1000}, 1234, 56) == (
        "Na UTIRIS, 5 imagens de 2 pessoas ficaram fora por pessoa ou olho diferente entre pasta e nome do arquivo, e "
        "1.200 imagens de 3 pessoas por não terem 1000×776 nem 960×752 (1.000 com 640×480 e 200 com 999×777). Os "
        "resultados da UTIRIS valem para as 1.234 imagens de 56 pessoas restantes.")
    assert "por não terem 1000×776 (1.000 com 640×480" in x09.frase_exclusoes_utiris(
        5, 2, 1200, 3, {"999x777": 200, "640x480": 1000}, 1234, 56, (1000, 776))
    # ADENDO 5, contagens pela lista de membros e pelo cabeçalho dos BMP: 15 por conflito, nenhuma pela dimensão.
    assert x09.frase_exclusoes_utiris(15, 3, 0, 0, {}, 778, 78) == (
        "Na UTIRIS, 15 imagens de 3 pessoas ficaram fora por pessoa ou olho diferente entre pasta e nome do arquivo. Os "
        "resultados da UTIRIS valem para as 778 imagens de 78 pessoas restantes.")
    marc = {"regra": xd.REGRAS_DO_ADENDO_5[xd.UTIRIS], "n_imagens": 778, "n_pessoas": 78,
            "exclusoes": {"conflito_pasta_nome": {"n_imagens": 15, "n_pessoas": 3},
                          "dimensoes_fora": {"lidas": True, "n_imagens": 0, "n_pessoas": 0, "por_dimensao": {}}},
            "por_dimensao": {"1000x776": {"n_imagens": 612, "n_pessoas": 61, "n_classes": 122},
                             "960x752": {"n_imagens": 166, "n_pessoas": 17, "n_classes": 34}}}
    assert x09.frase_exclusoes_da_base(marc) == x09.frase_exclusoes_utiris(15, 3, 0, 0, {}, 778, 78)
    assert x09.frase_dimensoes_da_base(marc) == ("Pelas dimensões lidas no preparo (largura × altura), ficaram na base "
                                                 "612 imagens de 1000×776 (61 pessoas) e 166 imagens de 960×752 "
                                                 "(17 pessoas).")
    assert x09.frase_dimensoes_da_base({"regra": xd.REGRAS_DO_ADENDO_5[xd.CUST]}) is None
    with pytest.raises(x09.ErroX09):
        x09.frase_dimensoes_da_base({"regra": xd.REGRAS_DO_ADENDO_5[xd.UTIRIS]})
    with pytest.raises(x09.ErroX09):
        x09.frase_exclusoes_utiris(1, 1, 1, 1, {"1x1": 1}, 3, 4, None)
    assert x09.frase_exclusoes_utiris(5, 2, 0, 0, {}, 1234, 56) == (
        "Na UTIRIS, 5 imagens de 2 pessoas ficaram fora por pessoa ou olho diferente entre pasta e nome do arquivo. Os "
        "resultados da UTIRIS valem para as 1.234 imagens de 56 pessoas restantes.")
    assert x09.contem_palavra_proibida(x09.frase_exclusoes_utiris(5, 2, 1, 1, {"1x1": 1}, 3, 4)) == []
    # Regra da especificação (nada é excluído) e CUST-Iris: sem frase; regra corrigida sem as exclusões: erro.
    assert x09.frase_exclusoes_da_base({"regra": xd.REGRAS_DA_ESPECIFICACAO[xd.UTIRIS], "n_imagens": 1}) is None
    assert x09.frase_exclusoes_da_base({"regra": xd.REGRAS_DO_ADENDO_2[xd.CUST], "n_imagens": 1}) is None
    with pytest.raises(x09.ErroX09):
        x09.frase_exclusoes_da_base({"regra": xd.REGRAS_DO_ADENDO_2[xd.UTIRIS], "n_imagens": 1, "n_pessoas": 1})


def test_sensibilidade_s1_quadro_4x3(oficial, tmp_path, monkeypatch):
    raiz, cfg = _copia(oficial[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    p["sensibilidade_quadro_4x3"] = True
    _gravar_parametros(raiz, p)
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"][x09.CHAVE_S1]["estado"] == "preparada"
    man = xd.ler_manifesto(_res(raiz) / f"manifestos/{x09.CHAVE_S1}.csv")
    assert set(zip(man["width"], man["height"])) == {(64, 48)} and man["rel_path"].str.endswith(".png").all()
    cache = np.load(_art(raiz) / f"cache/{x09.CHAVE_S1}_150x150_pad255.npy")
    brancas = np.all(cache == 255, axis=2)
    assert brancas[:, :19].all() and brancas[:, 131:].all()
    with np.load(_art(raiz) / f"pares/{x09.CHAVE_S1}_all.npz") as d1, np.load(_art(raiz) / "pares/cust_iris_all.npz") as d0:
        assert np.array_equal(d1["idx_a"], d0["idx_a"]) and np.array_equal(d1["label"], d0["label"])
    assert x09.bases_de(p)[-1].semente_indice == 1


# ============================================================================
# 7. Frases da seção 7, por tabela de casos
# ============================================================================

CORTES = (25 / 2639, 1556 / 20000)


@pytest.mark.parametrize("p_,trecho", [(0.005, "abaixo da menor observada"), (25 / 2639, "dentro da faixa"),
                                       (0.05, "dentro da faixa"), (1556 / 20000, "dentro da faixa"),
                                       (0.2, "acima da maior observada no CASIA. As imagens desta base têm 480×480")])
def test_frase_l1_tres_faixas(p_, trecho):
    f = x09.frase_l1("CUST-Iris", 10, 100, p_, 0.01, 0.2, False, 0.1, 0.2, "QualityError", "sharpness", 7, 480, 480, CORTES)
    assert trecho in " ".join(f)
    assert f[0].startswith("Na CUST-Iris, o open-iris 1.11.2 na configuração padrão não produziu template em 10 de 100")
    assert "O motivo mais frequente foi QualityError no nó sharpness (7 de 10 falhas)" in f[0]


def test_frase_l1_com_as_duas_dimensoes_do_adendo_5():
    f = x09.frase_l1("UTIRIS (parte NIR)", 200, 778, 0.25, 0.2, 0.3, False, 0.4, 0.5, "QualityError", "sharpness", 100,
                     1000, 776, CORTES, tamanhos=[(1000, 776), (960, 752)])
    assert "As imagens desta base têm 1000×776 ou 960×752 pixels" in f[-1]
    g = x09.frase_l1("UTIRIS (parte NIR)", 200, 778, 0.25, 0.2, 0.3, False, 0.4, 0.5, "QualityError", "sharpness", 100,
                     1000, 776, CORTES, tamanhos=[(1000, 776)])
    assert "As imagens desta base têm 1000×776 pixels" in g[-1]


def test_frase_l1_sem_falha_e_intervalo_degenerado():
    f = x09.frase_l1("UTIRIS (parte NIR)", 0, 770, 0.0, 0.0, 0.0, True, 0, 0, None, None, None, 1000, 776, CORTES)
    assert f[0] == "Não houve falha de extração em 770 imagens." and "abaixo da menor" in f[1]
    g = x09.frase_l1("X", 3, 30, 0.1, 0.1, 0.1, True, 0, 0, "T", "n", 3, 1, 1, CORTES)
    assert "IC de 95%" not in g[0]


L2_CASOS = [((-0.05, -0.01), "abaixo_de_zero", "inteiro abaixo de zero"),
            ((-0.01, 0.02), "contem_zero", "contém zero"),
            ((0.001, 0.009), "acima_de_zero_menor_que_delta", "por menos de 1 p.p."),
            ((0.005, 0.02), "acima_de_zero_contem_delta", "o intervalo contém 1 p.p."),
            ((0.01, 0.02), "acima_de_zero_contem_delta", "o intervalo contém 1 p.p."),
            ((0.02, 0.05), "acima_de_delta", "por mais de 1 p.p. em toda a extensão do intervalo, mesmo com a falha")]


@pytest.mark.parametrize("ic,pos,trecho", L2_CASOS)
def test_frase_l2_cinco_posicoes_e_regra_dos_90(ic, pos, trecho):
    assert x09.posicao_l2(*ic) == pos
    f = x09.frase_l2(0.1, 0.08, 0.12, 0.015, 0.05, 0.03, 0.07, 0.05, ic[0], ic[1], False)
    assert f[0].startswith("Com a política reject, a EER de A foi de 10,00% (cinco modelos: de 8,00% a 12,00%; desvio de "
                           "1,50 p.p.) e a de B, de 5,00% [3,00; 7,00]. A − B = +5,00 p.p.")
    assert trecho in f[1] and f[-1] == x09.FRASE_REGUA and x09.FRASE_90 not in f
    assert x09.FRASE_90 in x09.frase_l2(0.1, 0.08, 0.12, 0.015, 0.05, 0.03, 0.07, 0.05, ic[0], ic[1], True)


def test_frase_l3a_com_replicas_invalidas_e_l3a_delta():
    f = x09.frase_l3a(100, 2000, 0.03, 0.01, 0.02, 0.015, 0.03, 1000)
    assert f[0].startswith("Nos 100 pares genuínos e 2.000 impostores que os dois sistemas comparam") and \
        f[1] == x09.FRASE_L3A_DELTA
    g = x09.frase_l3a(100, 2000, 0.03, 0.01, 0.02, 0.015, 0.03, 900)
    assert g[1] == "intervalo não calculado: 900 de 1.000 réplicas válidas"
    h = x09.frase_l3a(100, 2000, 0.03, 0.01, 0.02, -0.01, 0.03, 970)
    assert "(réplicas válidas: 970 de 1.000)" in h[0]


TH = {"ic_pp": [1.0430982884576703, 1.4650676034333359], "eer_a": 0.01709186492536966, "eer_b": 0.004611417137192584}


@pytest.mark.parametrize("ic,ea,eb,trecho", [
    ((1.5, 3.0), 0.03, 0.006, "Fora do CASIA, A degrada mais que B."),
    ((1.5, 3.0), 0.03, 0.004, "Fora do CASIA, A degrada e B não, nos pares que os dois comparam"),
    ((1.5, 3.0), 0.015, 0.001, "A distância aumentou porque B errou menos nesta base, não porque A errou mais."),
    ((0.1, 1.0), 0.01, 0.005, "A distância entre A e B diminuiu em relação ao Thousand"),
    ((1.0, 1.5), 0.02, 0.005, "Os intervalos desta base e do Thousand se sobrepõem."),
    ((1.4650676034333359, 2.0), 0.02, 0.005, "se sobrepõem"),               # sem arredondamento: 1,4650... não é > 1,47
])
def test_frase_l3b_tres_casos_e_tres_desfechos_adversos(ic, ea, eb, trecho):
    f = x09.frase_l3b(ic[0], ic[1], ea, eb, TH, 1000)
    assert trecho in " ".join(f) and f[-1].startswith("A comparação entre bases não é pareada")
    if "sobrepõem" in trecho:
        assert f"tem {common.fmt_num(ic[1] - ic[0])} p.p. de largura, contra 0,42 p.p." in f[0]
    assert x09.frase_l3b(1.5, 3.0, ea, eb, TH, 10)[0].startswith("intervalo não calculado")


@pytest.mark.parametrize("rho,faixa,trecho", [(0.3, "abaixo_de_0_5", "abaixo da metade do alvo. O limiar ficou mais"),
                                              (0.5, "0_5_a_2", "o limiar se manteve"), (2.0, "0_5_a_2", "se manteve"),
                                              (5.0, "2_a_10", "até dez vezes"), (10.0, "2_a_10", "até dez vezes"),
                                              (11.0, "acima_de_10", "não se transfere sem recalibração")])
def test_frase_l4_faixas_de_rho(rho, faixa, trecho):
    assert x09.faixa_rho(rho) == faixa
    f = x09.frase_l4("A", "UTIRIS (parte NIR)", [0.001] * 5, [0.1] * 5, 0.05, [rho] * 5, False)
    assert f[0].startswith("Com o limiar fixado na validação do Thousand para FMR de 0,1% (um por fold), A teve na UTIRIS")
    assert trecho in f[1]
    v = x09.frase_l4("A", "X", [0.001] * 5, [0.1] * 5, 0.05, [rho, 0.3, 50, 1, 1], True)
    assert v[1].startswith("A razão entre a FMR observada e o alvo varia entre folds de 0,30 a 50,00") and \
        v[1].endswith("com suporte baixo (menos de 30 erros).")


def test_frase_l4_de_b_nas_duas_politicas():
    omit = {"fmr": [0.001] * 5, "fnmr": [0.01] * 5, "rhos": [1.0] * 5, "q": 0.2, "q_origem": (0.107, 0.178)}
    f = x09.frase_l4("B", "CUST-Iris", [0.0003] * 5, [0.2] * 5, 0.15, [0.3] * 5, False, True, omit)
    texto = " ".join(f)
    assert "(cinco limiares, um por fold), B teve na CUST-Iris" in f[0]
    assert f[1] == "A FMR observada fica abaixo da metade do alvo."     # sem a segunda oração: omit não é < 0,5
    assert "Ficaram sem comparação 20,00% dos impostores desta base, contra 10,7% a 17,8% na validação do Thousand." in texto
    assert "As duas leituras caem em faixas diferentes." in texto
    g = x09.frase_l4("B", "CUST-Iris", [0.0003] * 5, [0.2] * 5, 0.15, [0.3] * 5, False, True, {**omit, "rhos": [0.2] * 5})
    assert "O limiar ficou mais estrito do que o projetado" in g[1] and "faixas diferentes" not in " ".join(g)
    h = x09.frase_l4("B", "X", [0.001] * 5, [0.2] * 5, 0.15, [3, 1, 1, 1, 1], False, True, omit)
    assert "varia entre os cinco limiares" in h[1]
    assert x09.frase_l4_base(True, False, []) == "Nesta base, o limiar só de A ficou na ordem do alvo nos cinco folds."
    assert x09.frase_l4_base(True, True, ["B"]).endswith("nos cinco folds, com suporte baixo em B.")
    assert "de nenhum dos dois" in x09.frase_l4_base(False, False, [])
    assert "só de B" in x09.frase_l4_base(False, True, [])
    assert x09.na_ordem_do_alvo([1] * 5) and not x09.na_ordem_do_alvo([1, 1, 1, 1, 3])


def test_frases_l5_e_l6():
    assert "o intervalo de A − B contém zero" in x09.frase_l5_fnmr("1%", 0.2, 0.1, 0.1, -0.01, 0.2)
    assert "inteiro acima de zero" in x09.frase_l5_fnmr("0,1%", 0.2, 0.1, 0.1, 0.01, 0.2)
    assert x09.frase_l5_sinal([0.01, -0.02, 0.03, 0.01, 0.02]) == \
        "O sinal da diferença depende do modelo: 1 de 5 modelos ficaram abaixo de B."
    assert x09.frase_l5_sinal([0.01] * 5) is None and x09.frase_l5_sinal([-0.01] * 5) is None
    assert x09.frase_l5_acaso("B", 0.5, True) == "Nesta base, B não se distingue do acaso nos pares que compara."
    assert x09.frase_l5_acaso("A", 0.49, False) == "Nesta base, A não se distingue do acaso."
    assert x09.frase_l5_acaso("A", 0.51, False) is None
    assert x09.frase_l6(0).startswith("Nenhum par de classes")
    assert x09.frase_l6(2).startswith("2 par(es) de classes de pessoas diferentes")


POS = {"P1": "abaixo_de_zero", "P2": "contem_zero", "P3": "acima_de_zero_menor_que_delta", "P4": "acima_de_delta"}
L7_CASOS = [("P1", "P1", "Nas duas bases externas, como sistema de captura única, A errou menos que B."),
            ("P1", "P2", "As duas bases externas não permitem uma leitura única"),
            ("P1", "P3", "As duas bases externas não permitem uma leitura única"),
            ("P1", "P4", "Fora do CASIA, A foi pior que B por mais de 1 p.p. em CUST-Iris"),
            ("P2", "P2", "Em nenhuma das duas bases externas os dados separam A de B"),
            ("P2", "P3", "Fora do CASIA, A errou mais que B em CUST-Iris"),
            ("P2", "P4", "Fora do CASIA, A foi pior que B por mais de 1 p.p. em CUST-Iris"),
            ("P3", "P3", "Fora do CASIA, A errou mais que B em UTIRIS (parte NIR) e CUST-Iris"),
            ("P3", "P4", "Fora do CASIA, A foi pior que B por mais de 1 p.p. em CUST-Iris"),
            ("P4", "P4", "Fora do CASIA, A foi pior que B por mais de 1 p.p. em UTIRIS (parte NIR) e CUST-Iris")]


@pytest.mark.parametrize("a,b,trecho", L7_CASOS)
def test_frase_l7_dez_combinacoes(a, b, trecho):
    itens = [{"nome": n, "posicao": POS[c], "frase_l2": x09.FRASES_POSICAO[POS[c]],
              "frase_l3a": "O intervalo contém zero: os dados desta base não separam os dois sistemas nesta leitura.",
              "regra_90": False} for n, c in (("UTIRIS (parte NIR)", a), ("CUST-Iris", b))]
    f = x09.frase_l7(itens)
    assert f.startswith(trecho), f
    if "P4" in (a, b):
        k = 2 + (a, b).count("P4")
        assert f"são {k} de 4 bases fora do treino" in f
        if a in ("P1", "P2"):
            assert "Na UTIRIS (parte NIR), " in f
    if (a, b) == ("P2", "P3"):
        assert "Na UTIRIS (parte NIR), os dados não separam os dois sistemas." in f
    assert x09.contem_palavra_proibida(f) == []
    itens[0]["regra_90"] = True
    if (a, b) == ("P1", "P1"):
        assert "Em UTIRIS (parte NIR), a diferença vem sobretudo da falha de extração de B." in x09.frase_l7(itens)


def test_frase_l7_mantem_o_nome_do_sistema_ao_encaixar_a_posicao():
    """Conferência por IA de 20/11/2026: "A errou mais que B" encaixado em L7 não vira "a errou" (o artigo)."""
    itens = [{"nome": "UTIRIS (parte NIR)", "posicao": POS["P1"], "frase_l2": x09.FRASES_POSICAO[POS["P1"]],
              "frase_l3a": x09.FRASES_POSICAO["acima_de_zero_menor_que_delta"], "regra_90": False},
             {"nome": "CUST-Iris", "posicao": POS["P3"], "frase_l2": x09.FRASES_POSICAO[POS["P3"]],
              "frase_l3a": x09.FRASES_POSICAO["acima_de_zero_contem_delta"], "regra_90": False}]
    f = x09.frase_l7(itens)
    assert f.startswith("As duas bases externas não permitem uma leitura única")
    assert "; na CUST-Iris, A errou mais que B, por menos de 1 p.p. Nos pares que B compara, " in f
    assert "na UTIRIS (parte NIR), o intervalo fica inteiro abaixo de zero" in f
    assert "Nos pares que B compara, na UTIRIS (parte NIR), A errou mais que B, por menos de 1 p.p.; na CUST-Iris" in f
    assert " a errou " not in f and "p.p.." not in f and "p.p;" not in f


def test_frase_l7_uma_base_so_e_l8_e_l9():
    item = {"nome": "UTIRIS (parte NIR)", "posicao": "contem_zero", "frase_l2": x09.FRASES_POSICAO["contem_zero"],
            "frase_l3a": "x", "regra_90": False}
    f = x09.frase_l7([item], {"CUST-Iris": "download não autorizado"})
    assert f.endswith("A outra base não foi executada: download não autorizado.")
    assert "(79 e 360 pessoas)" in x09.frase_l8(79, 360)
    assert x09.frase_l9("regra", "UTIRIS (parte NIR)", resumo="pasta_e_arquivo_divergem") == (
        "A UTIRIS (parte NIR) não foi avaliada: a estrutura do arquivo divergiu da descrita (pasta_e_arquivo_divergem) e "
        "a regra nova não foi aprovada antes do prazo.")
    assert "isso conta contra B" not in x09.frase_l9("infra", "X", n=2, m=0)
    assert "isso conta contra B" in x09.frase_l9("infra", "X", n=2, m=1)
    assert x09.frase_l9("leitura", "X", n=1).startswith("A X não foi avaliada: 1 imagem(ns)")
    with pytest.raises(x09.ErroX09):
        x09.frase_l9("outro", "X")


def test_palavras_proibidas_em_todas_as_frases_fixas():
    textos = [*x09.FRASES_POSICAO.values(), x09.FRASE_L3A_DELTA, x09.FRASE_90, x09.FRASE_REGUA, *x09.FRASES_RHO.values(),
              x09.FRASE_DISPERSAO, x09.FRASE_S1, x09.FRASE_R7, x09.frase_l8(1, 2), x09.frase_sistemas_adicionais("x"),
              # ADENDO 5
              x09.FRASE_SENSIBILIDADE_DIMENSAO, x09.FRASE_SENSIBILIDADE_NAO_CALCULADA, *x09.MOTIVOS_SENSIBILIDADE.values(),
              x09.FRASE_DIMENSOES_UTIRIS, x09.frase_sensibilidade_dimensao((1000, 776), [(960, 752)])]
    assert all(x09.contem_palavra_proibida(t) == [] for t in textos)
    assert x09.contem_palavra_proibida("a validação do Thousand") == []          # palavra inteira
    assert x09.contem_palavra_proibida("isso valida o método") == ["valida"]
    assert x09.contem_palavra_proibida("é robusto") == ["robusto"]


# ============================================================================
# 8. Parâmetros reais do bloco
# ============================================================================

def test_parametros_reais_do_bloco():
    _exigir_plano()
    p = yaml.safe_load((REPO / "configs" / x09.ARQUIVO_PARAMETROS).read_text(encoding="utf-8"))
    assert p["especificacao_sha256"] == SHA_ESPEC == comum.sha256_arquivo(ESPEC)
    assert x09.sementes(p) == [787968127, 1654648512, 1181032141, 502420658] == p["sementes"]["esperadas"]
    from irisauth.metrics.bootstrap import repetition_seeds

    assert set(p["sementes"]["proibidas"]) == {20261215, *repetition_seeds(20261215, 8)}
    assert not set(x09.sementes(p)) & set(p["sementes"]["proibidas"])
    bases = x09.bases_de(p)
    assert [b.chave for b in bases] == ["utiris_nir", "cust_iris"]
    # ADENDO 5 (21/11/2026): as regras do YAML são as que passam a valer (as corrigidas do adendo 2, com a U1 da UTIRIS
    # aceitando 1000×776 e 960×752), com a data do de acordo do autor em regra.adendo; contagens esperadas do adendo 5.
    assert all(b.regra.igual_ao_adendo_5() and not b.regra.igual_a_especificacao() and b.regra.adendo == "2026-11-21"
               for b in bases)
    ut, cu = p["bases"]["utiris_nir"], p["bases"]["cust_iris"]
    assert ut["regra"]["dimensoes"] == [[1000, 776], [960, 752]]
    assert ut["regra"]["componentes_do_rotulo"] == "arquivo_e_pastas"
    assert bases[0].regra.dimensoes == ((1000, 776), (960, 752)) and xd.dimensao_da_sensibilidade(bases[0].regra) == \
        (1000, 776)
    assert (ut["regra"]["conflito_pasta_nome"], ut["regra"]["dimensoes_fora"]) == ("excluir", "excluir")
    assert cu["regra"]["pastas_de_imagem"] == ["CUST-Iris-V1"] and cu["regra"]["dimensoes"] is None
    assert ut["esperado"] == {"imagens": 778, "pessoas": 78, "classes": 156, "imagens_por_classe": [4, 6],
                              "dimensoes": [1000, 776], "por_dimensao": {"1000x776": 612, "960x752": 166},
                              "formato": {"formato": "bmp", "canais": 1, "profundidade": "uint8"},
                              "genuinos": None, "impostores": None}
    assert cu["esperado"] == {"imagens": 2880, "pessoas": 360, "classes": 720, "imagens_por_classe": [4, 4],
                              "dimensoes": [480, 480], "formato": None, "genuinos": 4320, "impostores": 4135680}
    assert p["sensibilidade_quadro_4x3"] is False and p["reextracao_de_controle"] is False
    assert p["falha_infra_persistente"] == "a" and p["sistemas_adicionais"] == []
    assert p["autorizacao_do_autor"] == "2026-11-21"      # ADENDO 5: autorização do autor para o X09
    assert p["extracao_b"]["workers"] == 2 and p["pares"]["max_impostor"] is None
    assert p["avaliacao"]["ponto_principal"] == "fmr_0.001" and p["avaliacao"]["n_boot"] == 1000
    assert p["bases"]["cust_iris"]["sha256_publicado"] == "c933f8b1b99c0c9f79a9ad081f6bdadfeca451a4c62d7ca0a91d9d6ac62ef411"
    assert p["bases"]["utiris_nir"]["bytes"] == 1103518237 and p["bases"]["cust_iris"]["bytes"] == 67766728
    # Os limiares do YAML são os das tabelas da seção 4.12 (espelhados no texto da especificação).
    _exigir_plano()
    texto = ESPEC.read_text(encoding="utf-8")
    for k, d in p["limiares"]["a"].items():
        assert d["model_sha256"] in texto and all(repr(float(d[c])) in texto for c in ("eer", "fmr_0.01", "fmr_0.001"))
    for pol in ("reject", "omit"):
        for d in p["limiares"]["b"][pol].values():
            assert all(repr(float(v)) in texto for v in d.values())


def test_intervalo_degenerado_e_replicas_invalidas_nas_frases():
    f = x09.frase_l2(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, b_degenerado=True, x_degenerado=True)
    assert f[0].count(x09.TEXTO_DEGENERADO) == 2 and "[" not in f[0]
    g = x09.frase_l2(0.1, 0.1, 0.1, 0.0, 0.05, 0.03, 0.07, 0.05, 0.02, 0.08, False, n_validas=900)
    assert "[" not in g[0] and g[1] == "intervalo não calculado: 900 de 1.000 réplicas válidas"
    h = x09.frase_l3a(10, 20, 0.0, 0.0, 0.0, 0.0, 0.0, 1000, x_degenerado=True)
    assert x09.TEXTO_DEGENERADO in h[0]
    assert x09.degenerado([0.0, 0.0, np.nan]) and not x09.degenerado([0.0, 0.1])
    assert x09.ic_tabela(0.0, 0.0) == "degenerado" and x09.ic_tabela(0.0, 0.1) == "[0,00; 10,00]"


def test_suspeita_de_rotulo_duplicado():
    from types import SimpleNamespace

    import pandas as pd

    ids = [f"c/{s}/{e}/{j}" for s in ("001", "002", "003") for e in "12" for j in range(3)]
    a, m = data_pairs.build_pairset(ids, [i.split("/")[1] for i in ids], [i.rsplit("/", 1)[0].replace("/", ":") for i in ids],
                                    content_hashes=[hashlib.sha256(i.encode()).hexdigest() for i in ids])
    ps = layout.PairSet(name="t", meta=m, **{k: a[k] for k in layout.PAIRSET_ARRAYS})
    man = pd.DataFrame({"image_id": ids, "class_id": [i.rsplit("/", 1)[0].replace("/", ":") for i in ids]})
    cls = dict(zip(man["image_id"], man["class_id"]))
    alvo = {"c:001:1", "c:002:2"}
    b = np.full(ps.n_pairs, 0.3, dtype=np.float32)
    for j, (ia, ib) in enumerate(zip(ps.idx_a, ps.idx_b)):
        par = {cls[str(ps.image_ids[ia])], cls[str(ps.image_ids[ib])]}
        if par == alvo:
            b[j] = 0.7
    b[np.flatnonzero(b == 0.7)[0]] = 0.7   # todos os 9 pares do par de classes acima do limiar
    p = {"avaliacao": {"suspeita_rotulo": {"min_pares": 4, "limiar": 0.6052548885345459}}}
    d = SimpleNamespace(pares=ps, b=b, manifesto=man, base=SimpleNamespace(chave="cust_iris"))
    out = x09.suspeita_de_rotulos(SimpleNamespace(p=p), d)
    assert [(o["classe_a"], o["classe_b"], o["n_pares_com_escore"]) for o in out] == [("c:001:1", "c:002:2", 9)]
    b2 = b.copy()
    b2[np.flatnonzero(b == 0.7)[0]] = 0.6                                  # um escore abaixo: deixa de ser suspeito
    assert x09.suspeita_de_rotulos(SimpleNamespace(p=p), SimpleNamespace(**{**vars(d), "b": b2})) == []
    b3 = np.where(b == 0.7, b, np.nan).astype(np.float32)
    b3[np.flatnonzero(b == 0.7)[:6]] = np.nan                               # só 3 pares com escore: abaixo do mínimo
    assert x09.suspeita_de_rotulos(SimpleNamespace(p=p), SimpleNamespace(**{**vars(d), "b": b3})) == []


def test_aviso_sem_cruzamento_e_troca_para_um_processo(projeto, tmp_path, monkeypatch):
    assert x09.frase_sem_cruzamento([], "reject") is None
    assert "FMR e FNMR de A (Fold 2) e B não se cruzam" in x09.frase_sem_cruzamento(["A (Fold 2)", "B"], "reject")
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    with pytest.raises(x09.ModoRecusado):
        x09.executar_etapa(cfg, "preparo", workers_b=1)
    x09.executar_etapa(cfg, "preparo")
    x09.executar_etapa(cfg, "controles")
    vistos = []
    original = extrator_falso
    monkeypatch.setattr(x09, "executar_extrator", lambda cmd, env, cwd: vistos.append(cmd[cmd.index("--workers") + 1])
                        or original([*cmd[:cmd.index("--workers") + 1], "2", *cmd[cmd.index("--workers") + 2:]], env, cwd))
    r = x09.executar_etapa(cfg, "extrair_b", workers_b=1)
    assert vistos == ["1", "1"] and r["bases"]["cust_iris"]["workers"] == 1
    proc = json.loads((_res(raiz) / "PROCEDENCIA.json").read_text())
    assert proc["etapas"]["extrair_b"]["trava"]["workers_b_trocado_para"] == 1


@pytest.mark.parametrize("alterar", [False, True])
def test_r7_reextracao_de_controle_quando_o_autor_liga(projeto, tmp_path, monkeypatch, alterar):
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    p = _ler_parametros(raiz)
    p["reextracao_de_controle"] = True
    _gravar_parametros(raiz, p)
    CENARIO.update(r7_codes=str(raiz / "artifacts/full/openiris/interval/codes.npz"), r7_alterar=alterar)
    if alterar:
        with pytest.raises(x09.ControleFalhou, match="R7 iris_codes iguais"):
            x09.executar_etapa(cfg, "controles")
        return
    x09.executar_etapa(cfg, "controles")
    linhas = _ler_csv(_res(raiz) / "controles.csv")
    assert {l["controle"] for l in linhas} >= {"R7 ok igual", "R7 iris_codes iguais", "R7 mask_codes iguais",
                                               "R7 error_type igual"}
    assert (_art(raiz) / "controles/r7/codes.npz").is_file()
    assert [c["dataset"] for c in CENARIO["chamadas"]] == ["interval"]


def test_processo_filho_do_r6_importa_o_script_e_le_as_versoes(projeto, tmp_path, monkeypatch):
    """O código do processo filho do R6 roda com ``-I`` e ``HF_HUB_OFFLINE=1`` sobre um script fabricado com as três
    funções que ele chama (o pacote do open-iris não é usado no teste)."""
    script = tmp_path / "scripts_fabricados" / "openiris_extract.py"
    script.parent.mkdir()
    modelo = tmp_path / "modelo.onnx"
    modelo.write_bytes(b"modelo fabricado")
    script.write_text(
        "import os\nfrom pathlib import Path\n"
        "def openiris_info():\n"
        "    assert os.environ.get('HF_HUB_OFFLINE') == '1'\n"
        "    return {'open_iris': '1.11.2', 'onnxruntime': '1.16.3', 'pipeline_config_sha256': 'c'}\n"
        f"def ensure_segmentation_model():\n    return Path({str(modelo)!r})\n"
        "def settings_fingerprint(info, quality_gates):\n    return 'imp' + str(bool(quality_gates))\n", encoding="utf-8")
    monkeypatch.setenv("IRISAUTH_OPENIRIS_PYTHON", sys.executable)
    info = x09.info_do_openiris(_cfg(projeto[0]), script)
    assert info["open_iris"] == "1.11.2" and info["fingerprint"] == "impTrue"
    assert info["segmentation_model_sha256"] == hashlib.sha256(b"modelo fabricado").hexdigest()


def test_pares_todos_os_impostores_sem_olho_da_mesma_pessoa_e_sem_conteudo_identico():
    import pandas as pd

    linhas = []
    for s in ("001", "002", "003"):
        for e in ("1", "2"):
            for j in range(3):
                sha = "igual" if (s, e, j) in (("001", "1", 0), ("002", "2", 0)) else f"{s}{e}{j}"
                linhas.append({"image_id": f"cust_iris/{s}/{e}/{s}_{e}_{j}", "dataset": "cust_iris", "subject_id": s,
                               "eye": e, "class_id": f"cust_iris:{s}:{e}", "rel_path": "x", "width": 4, "height": 4,
                               "content_sha256": sha})
    df = pd.DataFrame(linhas)
    p = yaml.safe_load((REPO / "configs" / x09.ARQUIVO_PARAMETROS).read_text(encoding="utf-8"))
    a, m = x09._pares_e_meta(df, p, "cust_iris")
    ids = [str(i) for i in a["image_ids"]]
    suj = [i.split("/")[1] for i in ids]
    cls = [i.rsplit("/", 1)[0] for i in ids]
    sha = dict(zip(df["image_id"], df["content_sha256"]))
    gen = {(i, j) for i, j, l in zip(a["idx_a"], a["idx_b"], a["label"]) if l == 1}
    imp = {(i, j) for i, j, l in zip(a["idx_a"], a["idx_b"], a["label"]) if l == 0}
    todos_imp = {(i, j) for i in range(len(ids)) for j in range(i + 1, len(ids)) if suj[i] != suj[j]
                 and sha[ids[i]] != sha[ids[j]]}
    assert imp == todos_imp and m["impostor_sampled"] is False and m["max_impostor"] is None
    assert all(suj[i] != suj[j] for i, j in imp)                         # esquerdo contra direito da mesma pessoa fora
    assert all(cls[i] == cls[j] for i, j in gen) and len(gen) == 6 * 3
    assert m["n_impostor_identical_excluded"] == 1 and m["identical_rule"] == layout.IDENTICAL_RULE
    assert m["name"] == "cust_iris_all" and m["pair_sampling_seed"] == 20261215


def test_adendo_com_as_duas_formas_de_data_e_bases_com_s1():
    import datetime as dt

    texto = ("## 8. Adendos\n\n### Adendo 1 (20/11/2026)\n\nx09_bases_externas e utiris_nir\n\n"
             "### Adendo 2 (2026-11-22)\n\nx09_bases_externas\n\n## 9. Outra\n\n2026-11-23 x09_bases_externas\n")
    assert x09.adendo_com(texto, dt.date(2026, 11, 20), "x09_bases_externas", "utiris_nir")
    assert x09.adendo_com(texto, dt.date(2026, 11, 22), "x09_bases_externas")
    assert x09.adendo_com(texto, dt.date(2026, 11, 22), "x09_bases_externas", "cust_iris") is None
    assert x09.adendo_com(texto, dt.date(2026, 11, 23), "x09_bases_externas") is None      # fora da seção 8
    assert x09.data_valida("2026-11-20") and x09.data_valida("2026-11-19") is None and x09.data_valida("") is None
    p = yaml.safe_load((REPO / "configs" / x09.ARQUIVO_PARAMETROS).read_text(encoding="utf-8"))
    assert [b.chave for b in x09.bases_de(p, incluir_s1=True)] == ["utiris_nir", "cust_iris", x09.CHAVE_S1]


# ============================================================================
# 9. ADENDO 5 (21/11/2026): sensibilidade só com a dimensão da especificação e travas com o de acordo do autor
# ============================================================================

def test_sensibilidade_do_adendo_5_contra_calculo_independente(oficial):
    """ADENDO 5: as quatro leituras principais só nas imagens de 100×78 (papel de 1000×776), nos mesmos pares restritos a
    essas imagens e com a mesma matriz de multiplicidades, contra cálculo direto com as funções da biblioteca. As linhas
    ``todas`` repetem a leitura principal, que não muda."""
    from irisauth.baseline.codes import load_codes

    raiz, cfg, *_ = oficial
    r, a = _res(raiz), _art(raiz)
    p = _ler_parametros(raiz)
    with (r / "sensibilidade_dimensao.csv").open(encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == x09.COLUNAS["sensibilidade_dimensao.csv"]
    sens = _ler_csv(r / "sensibilidade_dimensao.csv")
    assert {l["base"] for l in sens} == {"utiris_nir"} and {l["subconjunto"] for l in sens} == {"todas", "so_100x78"}
    so = [l for l in sens if l["subconjunto"] == "so_100x78"]
    todas = [l for l in sens if l["subconjunto"] == "todas"]
    man = xd.ler_manifesto(r / "manifestos/utiris_nir.csv")
    no_sub = {str(i) for i, w, h in zip(man["image_id"], man["width"], man["height"]) if (int(w), int(h)) == UT_DIM}
    with np.load(a / "pares/utiris_nir_all.npz") as d:
        label, subj_a, subj_b = d["label"], d["subj_a"], d["subj_b"]
        ids, idx_a, idx_b = [str(x) for x in d["image_ids"]], d["idx_a"], d["idx_b"]
    m = np.asarray([ids[i] in no_sub and ids[j] in no_sub for i, j in zip(idx_a, idx_b)])
    lab = label[m]
    assert 0 < m.sum() < m.size
    assert {int(l["n_imagens"]) for l in so} == {UT_N - UT_N_OUTRA} and {int(l["n_pessoas"]) for l in so} == {5}
    assert {int(l["n_genuinos"]) for l in so} == {int((lab == 1).sum())}
    assert {int(l["n_impostores"]) for l in so} == {int((lab == 0).sum())}
    assert {int(l["n_imagens"]) for l in todas} == {UT_N} and {int(l["n_pessoas"]) for l in todas} == {6}
    # Falha de extração de B só nas imagens de 100×78.
    codes = load_codes(a / "openiris/utiris_nir/codes.npz")
    ok_sub = np.asarray([ok for i, ok in zip(codes.image_ids, codes.ok) if str(i) in no_sub])
    assert float(_linha(so, leitura="falha_b")["valor"]) == pytest.approx((~ok_sub).mean(), abs=1e-15)
    # A − B em EER, reject e pares em comum, agregado dos cinco modelos.
    bs = np.load(a / "escores/scores_openiris_utiris_nir_all.npz")["score"][m]
    a_s = {k: np.load(a / f"escores/fold{k}/scores_cnn_utiris_nir_all.npz")["score"][m] for k in FOLDS}
    eer_b = biometric.eer(*biometric.split_scores(bs, lab), "reject")
    eers = [biometric.eer(*biometric.split_scores(a_s[k], lab), "reject") for k in FOLDS]
    assert float(_linha(so, leitura="reject", sistema="B")["valor"]) == pytest.approx(eer_b, abs=1e-15)
    assert float(_linha(so, leitura="reject", sistema="A")["valor"]) == pytest.approx(np.mean(eers), abs=1e-15)
    assert float(_linha(so, leitura="reject", sistema="A − B")["valor"]) == \
        pytest.approx(np.mean(eers) - eer_b, abs=1e-15)
    falta = np.isnan(bs)
    eer_bc = biometric.eer(*biometric.split_scores(np.where(falta, np.nan, bs), lab), "omit")
    eers_c = [biometric.eer(*biometric.split_scores(np.where(falta, np.nan, a_s[k]), lab), "omit") for k in FOLDS]
    assert float(_linha(so, leitura="pares_em_comum", sistema="A − B")["valor"]) == \
        pytest.approx(np.mean(eers_c) - eer_bc, abs=1e-15)
    # Intervalo: a mesma matriz de multiplicidades da base (semente do índice 0), nos pares restritos.
    M = draw_multiplicities(len(UT_PESSOAS), N_BOOT, x09.semente_do_indice(p, 0))
    res = [paired_bootstrap(a_s[k], bs, lab, subj_a[m], subj_b[m], metrics=("eer",), n_boot=N_BOOT, nan_policy="reject",
                            n_subjects=M.shape[1], multiplicities=M) for k in FOLDS]
    agg = aggregate_repetitions(res, 0.95, mode="joint")
    lin = _linha(so, leitura="reject", sistema="A − B")
    assert float(lin["ic_baixo"]) == pytest.approx(agg.groups["diff"]["eer"].ci_low, abs=1e-15)
    assert float(lin["ic_alto"]) == pytest.approx(agg.groups["diff"]["eer"].ci_high, abs=1e-15)
    with np.load(a / "bootstrap/utiris_nir.npz") as boot:
        assert np.array_equal(boot["utiris_nir__so_100x78__reject__diff_agregado__eer"],
                              agg.groups["diff"]["eer"].samples, equal_nan=True)
        assert "utiris_nir__so_100x78__falha_b" in boot.files
        # Seção 6: também as réplicas de FMR e de FNMR no limiar a priori do ponto principal, por fold e média, que dão
        # os intervalos das linhas de limiar da tabela da sensibilidade.
        for nome in ("utiris_nir__so_100x78__limiar__A_reject_fmr_0.001_fold0__fmr",
                     "utiris_nir__so_100x78__limiar__B_omit_fmr_0.001_fold4__fnmr",
                     "utiris_nir__so_100x78__limiar__B_reject_fmr_0.001_media__fmr"):
            assert boot[nome].shape == (N_BOOT,), nome
        assert not [n for n in boot.files if n.startswith("utiris_nir__so_100x78__limiar__") and "_fmr_0.001_" not in n]
        lo, hi = percentile_ci(boot["utiris_nir__so_100x78__limiar__B_reject_fmr_0.001_media__fmr"], 0.95)
        lin_m = _linha(so, leitura="limiar_fmr_0.001", sistema="B", politica="reject", fold="media", metrica="fmr")
        assert float(lin_m["ic_baixo"]) == pytest.approx(lo, abs=1e-15)
        assert float(lin_m["ic_alto"]) == pytest.approx(hi, abs=1e-15)
    # Limiar a priori de A (fold de índice 0) e de B (omit, fold de índice 2), só nos pares restritos.
    t = p["limiares"]["a"]["0"]["fmr_0.001"]
    i0 = a_s[0][lab == 0]
    assert float(_linha(so, leitura="limiar_fmr_0.001", sistema="A", politica="reject", fold=0, metrica="fmr")["valor"]) \
        == pytest.approx((i0 >= t).mean(), abs=1e-15)
    t = p["limiares"]["b"]["omit"]["2"]["fmr_0.001"]
    ib = bs[lab == 0]
    fin = ib[np.isfinite(ib)]
    assert float(_linha(so, leitura="limiar_fmr_0.001", sistema="B", politica="omit", fold=2, metrica="fmr")["valor"]) \
        == pytest.approx((fin >= t).mean(), abs=1e-15)
    # As linhas "todas" repetem a leitura principal.
    ag, dif = _ler_csv(r / "metricas_agregado.csv"), _ler_csv(r / "diferencas.csv")
    assert _linha(todas, leitura="reject", sistema="A")["valor"] == \
        _linha(ag, base="utiris_nir", leitura="reject", sistema="A", metrica="eer")["media"]
    assert _linha(todas, leitura="reject", sistema="A − B")["valor"] == \
        _linha(dif, base="utiris_nir", leitura="reject", escopo="agregado", metrica="eer")["estimativa"]
    assert _linha(todas, leitura="falha_b")["valor"] == _linha(_ler_csv(r / "falhas_b.csv"), base="utiris_nir")["taxa"]
    resumo = json.loads((r / "resumo.json").read_text(encoding="utf-8"))
    s_res = resumo["numeros_principais"]["utiris_nir"]["sensibilidade_dimensao"]
    assert (s_res["estado"], s_res["dimensao"], s_res["n_imagens"]) == ("calculada", [100, 78], UT_N - UT_N_OUTRA)
    assert s_res["eer_reject"]["diff"][0] == pytest.approx(float(lin["valor"]), abs=1e-15)
    assert resumo["numeros_principais"]["cust_iris"]["sensibilidade_dimensao"] is None
    # A leitura principal não muda: a posição L2 é a do intervalo de todas as imagens.
    principal = _linha(dif, base="utiris_nir", leitura="reject", escopo="agregado", metrica="eer")
    assert resumo["numeros_principais"]["utiris_nir"]["posicao_l2"] == principal["posicao"]


def test_sensibilidade_do_adendo_5_nao_calculada_e_fora_da_utiris(oficial, tmp_path, monkeypatch):
    raiz, cfg = _copia(oficial[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    ex = x09.ExecucaoX09(cfg, "avaliar")
    bases = {b.chave: b for b in x09.bases_de(ex.p)}
    d = x09.carregar_base(ex, bases["utiris_nir"])
    so = x09.restringir_a_dimensao(d, UT_DIM)
    # A restrição não cria par nem escore: mesmos escores, mesma matriz de multiplicidades e mesma semente.
    assert so.M is d.M and so.semente == d.semente and 0 < so.pares.n_pairs < d.pares.n_pairs
    assert len(so.manifesto) == UT_N - UT_N_OUTRA == len(so.codes.ok) and list(so.pares.subjects) == list(d.pares.subjects)
    s1 = x09.sensibilidade_da_dimensao(ex, so, None, None, None, None)
    assert s1.estado == "nao_calculada: todas_na_dimensao" and s1.linhas == []
    assert s1.frase == ("Sensibilidade descritiva do adendo 5, só com as imagens de 100×78: não calculada, porque todas "
                        "as imagens que ficaram na base têm 100×78, e a leitura principal já é essa.")
    s2 = x09.sensibilidade_da_dimensao(ex, x09.restringir_a_dimensao(d, UT_DIM_OUTRA), None, None, None, None)
    assert s2.estado == "nao_calculada: nenhuma_na_dimensao"
    man = d.manifesto.copy()
    outras = man["subject_id"] != "001"
    man.loc[outras, "width"], man.loc[outras, "height"] = UT_DIM_OUTRA
    from dataclasses import replace

    s3 = x09.sensibilidade_da_dimensao(ex, replace(d, manifesto=man), None, None, None, None)
    assert s3.estado == "nao_calculada: sem_genuino_ou_impostor" and "genuíno e impostor" in s3.frase
    # Fora da UTIRIS, ou com a U1 de uma dimensão só (adendo 2), a sensibilidade não se aplica.
    s4 = x09.sensibilidade_da_dimensao(ex, x09.carregar_base(ex, bases["cust_iris"]), None, None, None, None)
    assert (s4.frase, s4.dimensao, s4.linhas) == (None, None, [])
    d1 = replace(d, marc_preparo={**d.marc_preparo, "regra": {**d.marc_preparo["regra"], "dimensoes": [[100, 78]]}})
    assert x09.sensibilidade_da_dimensao(ex, d1, None, None, None, None).frase is None


PLANO_REAL = REPO / "docs" / "registros" / "extensao_a1_20261120" / "PLANO.md"


def _adendo_5_real() -> str:
    _exigir_plano()
    return next(b for b in x09.adendos_do_plano(PLANO_REAL.read_text(encoding="utf-8")) if b.startswith("### Adendo 5 "))


def test_travas_reais_passam_com_o_adendo_5():
    _exigir_plano()
    """ADENDO 5: com o PLANO.md e o YAML do repositório, as travas de especificação, de autorização e de regra nova
    passam. Só as funções de trava são chamadas (nada é preparado). O adendo 5, sozinho, abre as travas e não serve de
    aceite de contagem."""
    import datetime as dt
    from types import SimpleNamespace

    p = yaml.safe_load((REPO / "configs" / x09.ARQUIVO_PARAMETROS).read_text(encoding="utf-8"))
    cfg = SimpleNamespace(project_root=REPO)
    info = x09.conferir_travas(cfg, p)
    assert info["ok"] and info["autorizacao_do_autor"] == "2026-11-21" and info["especificacao_sha256"] == SHA_ESPEC
    for base in x09.bases_de(p):
        assert x09.conferir_adendo_da_base(cfg, p, base.regra.adendo, base, "regra nova da seção 4.6") == "2026-11-21"
    a5 = _adendo_5_real()
    so_a5 = "## 8. Adendos\n\n" + a5 + "\n"
    dia = dt.date(2026, 11, 21)
    assert (x09.adendo_com(so_a5, dia, x09.BLOCO) or "").strip() == a5.strip()
    for chave in ("utiris_nir", "cust_iris"):
        assert (x09.adendo_com(so_a5, dia, x09.BLOCO, chave) or "").strip() == a5.strip()
        assert x09.adendo_com(so_a5, dia, x09.BLOCO, chave,
                              sem_caixa=(x09.FRASE_ACEITE_DE_CONTAGEM.format(chave=chave),)) is None
    for trecho in ("exatamente 1000×776 ou exatamente 960×752", "778 imagens de 78 pessoas e 156 classes",
                   "612 de 1000×776 e 166 de 960×752", "2.880 imagens de 360 pessoas e 720 classes"):
        assert trecho in a5, trecho


def _plano_so_com(raiz: Path, adendos: str) -> None:
    (raiz / "docs" / "registros" / "extensao_a1_20261120" / "PLANO.md").write_text(
        "# Plano fabricado\n\n## 7. Especificações fixadas\n\n| Bloco | Arquivo | SHA-256 | Fixada em |\n|---|---|---|---|\n"
        f"| X09 | `{ESPEC.name}` | `{SHA_ESPEC}` | 20/11/2026 |\n\n## 8. Adendos\n\n"
        "### Adendo 1 (20/11/2026). Autorização dos downloads\n\nNo X09, os dois arquivos.\n\n" + adendos,
        encoding="utf-8")


@pytest.mark.parametrize("caso", ["com_adendo_5", "sem_adendo", "adendo_sem_a_base", "data_da_regra_diferente"])
def test_travas_com_e_sem_o_adendo_5(projeto, tmp_path, monkeypatch, caso):
    """ADENDO 5 no plano fabricado, com o texto do adendo 5 real: com ele, as travas passam e as duas bases são
    preparadas; sem ele, nada roda e nada é gravado; sem a chave de uma base, ou com outra data em regra.adendo, só essa
    base fica bloqueada (regra_sem_adendo)."""
    raiz, cfg = _copia(projeto[0], tmp_path)
    _ganchos(monkeypatch, raiz)
    a5 = _adendo_5_real()
    if caso == "adendo_sem_a_base":
        a5 = a5.replace("cust_iris", "outra_base")
    _plano_so_com(raiz, "" if caso == "sem_adendo" else a5 + "\n")
    p = _ler_parametros(raiz)
    if caso == "data_da_regra_diferente":
        p["bases"]["cust_iris"]["regra"]["adendo"] = "2026-11-22"
    _gravar_parametros(raiz, p)
    bases = {b.chave: b for b in x09.bases_de(p)}
    if caso == "sem_adendo":
        with pytest.raises(x09.TravaDoPlano, match="não tem adendo de 2026-11-21"):
            x09.conferir_travas(cfg, p)
        with pytest.raises(x09.TravaDoPlano):
            x09.conferir_adendo_da_base(cfg, p, "2026-11-21", bases["utiris_nir"], "regra nova")
        antes = _arvore(raiz)
        with pytest.raises(x09.TravaDoPlano):
            x09.executar_etapa(cfg, "preparo")
        assert _arvore(raiz) == antes
        return
    assert x09.conferir_travas(cfg, p)["ok"]
    assert x09.conferir_adendo_da_base(cfg, p, "2026-11-21", bases["utiris_nir"], "regra nova") == "2026-11-21"
    r = x09.executar_etapa(cfg, "preparo")
    assert r["bases"]["utiris_nir"]["estado"] == "preparada"
    if caso == "com_adendo_5":
        assert r["bases"]["cust_iris"]["estado"] == "preparada"
        marc = json.loads((_res(raiz) / "preparo/PREPARO_OK_utiris_nir.json").read_text(encoding="utf-8"))
        assert marc["adendo_da_regra"] == "2026-11-21" and marc["regra"]["dimensoes"] == [list(UT_DIM), list(UT_DIM_OUTRA)]
    else:
        with pytest.raises(x09.TravaDoPlano):
            x09.conferir_adendo_da_base(cfg, p, p["bases"]["cust_iris"]["regra"]["adendo"], bases["cust_iris"], "regra nova")
        assert r["bases"]["cust_iris"] == {"estado": "bloqueada_regra", "divergencias": ["regra_sem_adendo"]}
