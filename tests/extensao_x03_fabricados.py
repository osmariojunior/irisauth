"""Geometria, variantes e escores FABRICADOS para os testes do bloco X03 [EXTENSÃO, post hoc].

Nada aqui lê imagem real nem roda o open-iris: o índice e os blocos do X02 são escritos com círculos de centro e raio
conhecidos sobre as imagens sintéticas dos perfis de fumaça dos testes (``irisauth.data.synthetic``). Os números não
são resultado.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

from irisauth.data import layout, segcache
from irisauth.data.preprocess import read_gray

REPO = Path(__file__).resolve().parents[1]
VARIANTES = {"S1": "seg_recorte", "S2": "seg_mascara", "C": "olho_inteiro_geo"}


def circulo(altura: int, largura: int, cx: float, cy: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[0:altura, 0:largura]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


def geometria_de(i: int, altura: int, largura: int, raio_frac: float = 0.2) -> tuple[float, float, float]:
    """Centro e raio fabricados da linha ``i`` (variam um pouco de imagem para imagem)."""
    cx = largura / 2.0 + (i % 5 - 2) * 3.25
    cy = altura / 2.0 + (i % 3 - 1) * 2.5
    r = raio_frac * min(altura, largura) * (1.0 + 0.05 * (i % 4))
    return float(cx), float(cy), float(r)


def fabricar_x02(cfg, dataset: str, sem_geometria: Iterable[int] = (), tamanho_bloco: int = 4,
                 decod_diferente: Iterable[int] = (), recusadas: Iterable[int] = ()) -> Path:
    """Índice e blocos do X02 fabricados para ``dataset`` (formato de ``x02_geometria.gravar_indice``)."""
    manifest = layout.load_manifest(cfg, dataset)
    raiz = segcache.x02_dir(cfg) / dataset
    if raiz.exists():
        shutil.rmtree(raiz)
    (raiz / "blocos").mkdir(parents=True)
    n = len(manifest)
    tem = np.ones(n, dtype=bool)
    tem[list(sem_geometria)] = False
    recorte = np.full((n, 3), np.nan)
    decod = [""] * n
    iris_p: list[np.ndarray | None] = [None] * n
    pupila_p: list[np.ndarray | None] = [None] * n
    altura = manifest["height"].astype(int).to_numpy()
    largura = manifest["width"].astype(int).to_numpy()
    for i in range(n):
        if not tem[i]:
            continue
        h, w = int(altura[i]), int(largura[i])
        gray = read_gray(layout.image_path(cfg, manifest["rel_path"].iloc[i]))
        decod[i] = hashlib.sha256(np.ascontiguousarray(gray).tobytes()).hexdigest()
        if i in set(decod_diferente):
            decod[i] = "0" * 64
        cx, cy, r = geometria_de(i, h, w)
        recorte[i] = (cx, cy, r)
        iris_p[i] = np.packbits(circulo(h, w, cx, cy, r).ravel())
        pupila_p[i] = np.packbits(circulo(h, w, cx, cy, 0.4 * r).ravel())
    inicio_bloco = np.zeros(n, dtype=np.int32)
    fim_bloco = np.zeros(n, dtype=np.int32)
    for inicio in range(0, n, tamanho_bloco):
        fim = min(inicio + tamanho_bloco, n)
        linhas = list(range(inicio, fim))
        inicio_bloco[inicio:fim], fim_bloco[inicio:fim] = inicio, fim
        arrays = {"linhas": np.asarray(linhas, dtype=np.int64),
                  "image_ids": np.asarray([str(manifest["image_id"].iloc[r]) for r in linhas], dtype=np.str_),
                  "tem_geometria": tem[inicio:fim].copy(), "altura": altura[inicio:fim].astype(np.int32),
                  "largura": largura[inicio:fim].astype(np.int32), "fingerprint": np.asarray("fabricada")}
        for nome, fonte in (("masc_iris", iris_p), ("masc_pupila", pupila_p)):
            partes = [fonte[r] if fonte[r] is not None else np.zeros(0, np.uint8) for r in linhas]
            inicio_v = np.zeros(len(linhas) + 1, dtype=np.int64)
            for k, parte in enumerate(partes):
                inicio_v[k + 1] = inicio_v[k] + parte.size
            arrays[nome] = np.concatenate(partes) if partes else np.zeros(0, np.uint8)
            arrays[f"{nome}_inicio"] = inicio_v
        np.savez_compressed(raiz / "blocos" / f"bloco_{inicio:06d}_{fim:06d}.npz", **arrays)
    marcas = np.zeros((n, 7), dtype=bool)
    marcas[list(recusadas), 6] = True
    meta = {"manifest_sha256": layout.file_sha256(layout.manifest_path(cfg, dataset)), "impressao_digital": "fabricada",
            "codigo_id": None, "lista_de_linhas": False}
    np.savez_compressed(
        raiz / "indice.npz", image_ids=np.asarray(manifest["image_id"].astype(str).tolist(), dtype=np.str_),
        linhas=np.arange(n, dtype=np.int64), tem_geometria=tem, recorte=recorte, altura=altura.astype(np.int32),
        largura=largura.astype(np.int32), decod_sha256=np.asarray(decod, dtype=np.str_), bloco_inicio=inicio_bloco,
        bloco_fim=fim_bloco, marcas=marcas,
        nomes_das_marcas=np.asarray(["raio_fora", "centro_fora", "razao_fora", "pupila_fora", "centros_distantes",
                                     "iris_pouco_visivel", "geometria_recusada"], dtype=np.str_),
        meta=np.asarray(json.dumps(meta)))
    return raiz


def fabricar_segcache(cfg, sem_geometria: dict[str, Iterable[int]] | None = None,
                      bases: Iterable[str] = ("thousand", "interval", "lamp")) -> dict:
    """X02 fabricado e o cache segmentado montado de verdade por ``segcache.build_segcache``."""
    saida = {}
    for base in bases:
        fabricar_x02(cfg, base, (sem_geometria or {}).get(base, ()))
        saida[base] = segcache.build_segcache(cfg, base, force=True)
    return saida


def escrever_variantes(perfil: Path, nomes: Iterable[str] = ("S1", "S2", "C")) -> dict[str, Path]:
    """``<pasta do perfil>/variants/<perfil>/<variante>.yaml`` com as mesmas seções dos arquivos de ``configs/variants/a1``."""
    perfil = Path(perfil)
    saida = {}
    for braco in nomes:
        nome = VARIANTES[braco]
        dados = yaml.safe_load((REPO / "configs" / "variants" / "a1" / f"{nome}.yaml").read_text(encoding="utf-8"))
        dados["_base_"] = f"../../{perfil.name}"
        destino = perfil.parent / "variants" / perfil.stem / f"{nome}.yaml"
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(yaml.safe_dump(dados, sort_keys=False), encoding="utf-8")
        saida[braco] = destino
    shutil.copy2(REPO / "configs" / "extensao_a1.yaml", perfil.parent / "extensao_a1.yaml")
    return saida


def gravar_resumo_do_x02(cfg, fora: Iterable[str] = (), cortadas: Iterable[str] = (), pode_comecar: bool = True) -> Path:
    """X03, AJUSTE de 21/11/2026: resumo e procedência do X02 fabricados (só os campos que o X03 lê).

    Em ``<results>/x02_geometria/``: as bases em ``fora`` falham no LP2 e ficam em ``bases_fora_da_avaliacao``; as
    ``cortadas`` ficam em ``bases_nao_executadas`` (corte da seção 9.4, item 2).
    """
    fora, cortadas = list(fora), list(cortadas)
    pasta = Path(cfg.paths.results) / "x02_geometria"
    pasta.mkdir(parents=True, exist_ok=True)
    executadas = [b for b in ("thousand", "interval", "lamp") if b not in cortadas]
    limites = [{"base": b, "limite": "LP2", "valor": 41.5, "faixa": "de 50 a 200 px", "atendido": b not in fora}
               for b in executadas]
    resumo = {"bases": executadas, "bases_nao_executadas": cortadas, "plausibilidade": limites,
              "x03": {"pode_comecar": pode_comecar, "motivos": [] if pode_comecar else ["fabricado"],
                      "bases_na_avaliacao": [b for b in executadas if b not in fora],
                      "bases_fora_da_avaliacao": fora}}
    (pasta / "resumo.json").write_text(json.dumps(resumo), encoding="utf-8")
    (pasta / "PROCEDENCIA.json").write_text(json.dumps({"concluida": True}), encoding="utf-8")
    return pasta
