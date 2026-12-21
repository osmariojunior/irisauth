"""Bloco X08 da extensão de 20/11/2026 (OSIRIS v4.1 em contêiner): etapas, Docker, regra de queda, regra R-O, casador,
leituras, frases e travas [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md`` (seções 4.11, 4.5 a 4.9, 5 a
10). Tudo roda num projeto FABRICADO em pasta temporária: o mesmo do teste do X07 (``test_a1_x07_comparadores``), com o
X07 rodado antes por um trabalhador de mentira, e depois o X08 com um Docker de mentira e um executável de mentira
(:class:`OsirisFalso`, uma função Python que imita o formato de saída do OSIRIS a partir das imagens PNG fabricadas: BMP
de 8 bits com paleta cinza, ``_para.txt``, as linhas de progresso e os escores da comparação). Nenhuma imagem real é
lida, nenhum Docker real é chamado e nenhum número daqui é resultado. Escrito por agente de IA.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import posixpath
import re
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import test_a1_x07_comparadores as t07
from irisauth.data import layout
from irisauth.experiments.a1 import x07_comparadores as x07
from irisauth.experiments.a1 import x08_casador_osiris as cas8
from irisauth.experiments.a1 import x08_osiris as x08
from irisauth.experiments.complementar import comum, e1_uso
from irisauth.metrics.bootstrap import fold_bootstrap_seeds, paired_bootstrap

REPO = Path(__file__).resolve().parents[1]
F = 6
IMAGEM = "osiris-x08"
ID_FALSO = "sha256:" + "ab" * 32

# Arquivo de parâmetros FABRICADO: só as chaves que o módulo lê ou comenta, sem o texto do distribuído com o OSIRIS.
_CHAVES = [
    ("Process segmentation", "yes"), ("Process normalization", "yes"), ("Process encoding", "yes"),
    ("Process matching", "no"), ("Use the mask provided by osiris", "yes"),
    ("Load List of images", "process_CASIA-IrisV2.txt"), ("Load original images", "CASIA-IrisV2/"),
    ("#Load parameters", ""), ("#Load masks", ""), ("#Load normalized images", ""), ("#Load normalized masks", ""),
    ("#Load iris codes", ""),
    ("Save segmented images", "Output/SegmentedImages/"), ("Save contours parameters", "Output/CircleParameters/"),
    ("Save masks of iris", "Output/Masks/"), ("Save normalized images", "Output/NormalizedImages/"),
    ("Save normalized masks", "Output/NormalizedMasks/"), ("Save iris codes", "Output/IrisCodes/"),
    ("#Save matching scores", ""),
    ("Minimum diameter for pupil", "50"), ("Maximum diameter for pupil", "160"),
    ("Minimum diameter for iris", "160"), ("Maximum diameter for iris", "280"),
    ("Width of normalized image", "512"), ("Height of normalized image", "64"),
    ("Load Gabor filters", "OsirisParam/filters.txt"), ("Load Application points", "OsirisParam/points.txt"),
    ("Suffix for segmented images", "_segm.bmp"), ("Suffix for parameters", "_para.txt"),
    ("Suffix for masks of iris", "_mask.bmp"), ("Suffix for normalized images", "_imno.bmp"),
    ("Suffix for normalized masks", "_mano.bmp"), ("Suffix for iris codes", "_code.bmp"),
]
DISTRIBUIDO = "# parâmetros fabricados\n" + "".join(f"{k} = {v}".rstrip() + "\n" for k, v in _CHAVES)

PONTOS = [(i, j) for i in (5, 20, 35, 50) for j in range(0, 512, 32)]
# Casos especiais por (base, classe, imagem) da imagem fabricada (base 1 = Thousand, 2 = Interval, 3 = Lamp).
EXCECAO = {(1, 2, 0), (1, 2, 1), (3, 1, 0)}       # (1, 2, 0) é a última imagem do bloco 0 (fim normal da lista)
MASCARA_VAZIA = {(1, 4, 2)}
CAI_SEMPRE = {(1, 6, 0)}
CAI_UMA_VEZ = {(1, 7, 1)}
LAMP_ALTERADA = 5                                   # linha do manifesto do Lamp com bytes alterados (motivo leitura)


# ============================================================================
# Implementação ingênua da comparação do OSIRIS (escrita da seção 4.11 e dos fontes, sem o casador do projeto)
# ============================================================================

def add_borders(img: np.ndarray, w: int) -> np.ndarray:
    return np.concatenate([img[:, -w:], img, img[:, :w]], axis=1)


def match_ingenuo(code1, code2, mano1, mano2, pontos255):
    """``OsiEye::match`` + ``OsiProcessings::match`` em uint8, como no C++ (cvAnd com máscara, cvXor com máscara)."""
    temp = np.where(pontos255 != 0, np.bitwise_and(mano1, mano2), 0).astype(np.uint8)
    n = code1.shape[0] // pontos255.shape[0]
    total = np.tile(temp, (n, 1))
    shifted = add_borders(code1, 10)
    score = np.float32(1.0)
    result = np.zeros_like(code1)
    for s in range(-10, 11):
        win = shifted[:, 10 + s:10 + s + code1.shape[1]]
        result = np.where(total != 0, np.bitwise_xor(win, code2), result)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.float32(result.sum(dtype=np.float64) / total.sum(dtype=np.float64))
        score = mean if mean < score else score
    return float(score)


def _pontos255():
    m = np.zeros((64, 512), dtype=np.uint8)
    for i, j in PONTOS:
        m[i, j] = 255
    return m


# ============================================================================
# Executável e Docker de mentira
# ============================================================================

def _ident_png(path: Path):
    a = np.array(Image.open(io.BytesIO(path.read_bytes())))
    return int(a[0, 2]), int(a[0, 0]), int(a[0, 1])  # base, classe, imagem


def _codigo_mascara(b, cls, k):
    base = np.random.default_rng(1000 * b + cls).random((F, 64, 512)) < 0.5
    flip = np.random.default_rng(100000 * b + 100 * cls + k).random((F, 64, 512)) < 0.12
    c = np.roll(base ^ flip, ((k * 3) % 11) - 5, axis=2)
    code = np.where(c.reshape(F * 64, 512), 255, 0).astype(np.uint8)
    mano = np.full((64, 512), 255, dtype=np.uint8)
    mano[:6, :] = 0
    r = np.random.default_rng(7 * b + 13 * cls + k)
    ini = int(r.integers(0, 400))
    mano[30:64, ini:ini + 90] = 0
    if (b, cls, k) in MASCARA_VAZIA:
        mano[:, :] = 0
    return code, mano


class OsirisFalso:
    """Imita o executável: lê process.ini como ``OsiManager`` (com o "/" a mais do espelho), segue os vínculos
    simbólicos pela montagem, grava BMP de 8 bits (PIL) e ``_para.txt``, imprime o progresso e, na comparação, os
    escores com 6 algarismos significativos (``cout << float``)."""

    def __init__(self):
        self.vinculos: list[tuple[str, str]] = []
        self.quedas: dict = {}
        self.gravados: list[str] = []
        self.perturbar = 0.0

    def __call__(self, montagens, arg):
        def host(cpath):
            c = posixpath.normpath(cpath)
            melhor = None
            for h, m, ro in montagens:
                if c == m or c.startswith(m + "/"):
                    if melhor is None or len(m) > len(melhor[1]):
                        melhor = (h, m, ro)
            if melhor is None:
                return None, True
            rel = posixpath.relpath(c, melhor[1])
            return (Path(melhor[0]) / rel if rel != "." else Path(melhor[0])), melhor[2]

        s = arg + "/"  # loadConfiguration acrescenta "/" sempre
        ini_p, _ = host(s + "process.ini")
        cfg = {}
        for linha in ini_p.read_text().splitlines():
            if "#" in linha:
                linha = linha[:linha.find("#")]
            if "=" in linha:
                k, v = (x.strip() for x in linha.split("=", 1))
                if k and v:
                    cfg[k] = (s + v) if (k.startswith("Load") or k.startswith("Save")) else v
        out = ["=============", "Configuration", "=============", ""]
        lista_p, _ = host(cfg["Load List of images"])
        lista = lista_p.read_text().split()
        out += ["", "================", "Start processing", "================", ""]
        matching = cfg.get("Process matching") == "yes"

        def gravar(cpath, escrever):
            p, ro = host(cpath)
            assert p is not None and not ro, f"gravação numa montagem somente leitura: {cpath}"
            escrever(p)
            self.gravados.append(cpath)

        if matching:
            pts, _ = host(cfg["Load Application points"])
            toks = pts.read_text().split()
            P = np.zeros((64, 512), dtype=np.uint8)
            for q in range(int(toks[0])):
                i, j = int(toks[1 + 2 * q]), int(toks[2 + 2 * q])
                if 0 <= i < 64 and 0 <= j < 512:
                    P[i, j] = 255
            linhas = []

            def carregar(nome, chave, suf):
                p, _ = host(cfg[chave] + nome.rsplit(".", 1)[0] + suf)
                return np.array(Image.open(p).convert("L"))

            i = 0
            while i < len(lista):
                out.append(f"{i + 1} / {len(lista)}")
                n1 = lista[i]
                if i < len(lista) - 1:
                    i += 1
                    out.append(f"{i + 1} / {len(lista)}")
                    n2 = lista[i]
                    c1, c2 = carregar(n1, "Load iris codes", "_code.bmp"), carregar(n2, "Load iris codes", "_code.bmp")
                    m1 = carregar(n1, "Load normalized masks", "_mano.bmp")
                    m2 = carregar(n2, "Load normalized masks", "_mano.bmp")
                    sc = match_ingenuo(c1, c2, m1, m2, P) + self.perturbar
                    linhas.append(f"{n1} {n2} {format(float(np.float32(sc)), '.6g')}\n")
                i += 1
            gravar(cfg["Save matching scores"], lambda p: p.write_text("".join(linhas)))
        else:
            for i, nome in enumerate(lista):
                out.append(f"{i + 1} / {len(lista)}")
                link, _ = host(cfg["Load original images"] + nome)
                assert link.is_symlink(), "a lista tem de usar vínculos simbólicos"
                alvo = os.readlink(link)
                self.vinculos.append((str(link), alvo))
                real, ro = host(alvo)
                assert ro, "as imagens têm de vir da montagem somente leitura"
                ide = _ident_png(real)
                if ide in CAI_SEMPRE or (ide in CAI_UMA_VEZ and self.quedas.get(ide, 0) == 0):
                    self.quedas[ide] = self.quedas.get(ide, 0) + 1
                    return 139, out
                if ide in EXCECAO:
                    out.append("Cannot normalize image because contours are not correctly computed/loaded")
                    continue
                code, mano = _codigo_mascara(*ide)
                curto = nome.rsplit(".", 1)[0]
                for chave, arr, suf in (("Save iris codes", code, cfg["Suffix for iris codes"]),
                                        ("Save normalized masks", mano, cfg["Suffix for normalized masks"])):
                    gravar(cfg[chave] + curto + suf, lambda p, a=arr: Image.fromarray(a, "L").save(p, format="BMP"))
                gravar(cfg["Save contours parameters"] + curto + cfg["Suffix for parameters"],
                       lambda p: p.write_text("3\n3\n1 2 0.1 3 4 0.2 5 6 0.3 \n1 2 0.1 3 4 0.2 5 6 0.3 "))
                for chave in ("Save segmented images", "Save masks of iris", "Save normalized images"):
                    if chave in cfg:
                        gravar(cfg[chave] + curto + ".bmp", lambda p: p.write_bytes(b"imagem derivada"))
        out += ["", "==============", "End processing", "==============", ""]
        return 0, out


class DockerFalso:
    """Executor de mentira para :class:`x08.DockerX08` (recebe só comandos que a classe já conferiu)."""

    def __init__(self, memoria=4 * 1024 ** 3):
        self.osiris = OsirisFalso()
        self.memoria = memoria
        self.construida = False
        self.comandos: list[list[str]] = []

    def __call__(self, comando, log_path, tempo):
        c = list(comando)
        self.comandos.append(c)
        assert c[0] == "docker"
        sub = c[1]
        if sub == "version":
            return 0, "27.3.1"
        if sub == "info":
            return 0, str(self.memoria)
        if sub == "build":
            df = Path(c[c.index("-f") + 1])
            assert df.is_file() and Path(c[-1]).is_dir()
            Path(c[c.index("--iidfile") + 1]).write_text(ID_FALSO)
            self.construida = True
            if log_path:
                Path(log_path).write_text("construção fabricada\n")
            return 0, "construção fabricada"
        if sub == "image":
            if not self.construida:
                return 1, ""
            return 0, ID_FALSO if c[-1] == "{{.Id}}" else "arm64"
        if sub in ("ps", "kill"):
            return 0, ""
        if sub == "run":
            i = 2
            montagens = []
            while c[i].startswith("-"):
                if c[i] == "-v":
                    partes = c[i + 1].split(":")
                    montagens.append((partes[0], partes[1], len(partes) == 3))
                    i += 2
                elif c[i] in ("--network", "--tmpfs"):
                    i += 2
                else:
                    i += 1
            img, resto = c[i], c[i + 1:]
            assert img == IMAGEM
            if resto[0] == "cat":
                return 0, {"/osiris/pacotes.txt": "build-essential\t12.1ubuntu2\tarm64\nlibopencv-dev\t"
                                                  "2.4.9.1+dfsg-1.5ubuntu1.1\tarm64\npkg-config\t0.29.1-0ubuntu1\tarm64\n",
                           "/osiris/opencv_versao.txt": "2.4.9.1",
                           "/osiris/osiris.sha256": "cd" * 32 + "  /osiris/osiris"}[resto[1]]
            assert resto[0] == "/osiris/osiris"
            codigo, linhas = self.osiris(montagens, resto[1])
            texto = "\n".join(linhas) + "\n"
            if log_path:
                with open(log_path, "a") as f:
                    f.write(texto)
            return codigo, texto
        raise AssertionError(f"comando inesperado: {c}")


# ============================================================================
# Projeto fabricado do X08
# ============================================================================

def _escrever_osiris(raiz: Path, real: dict) -> tuple[Path, list[dict]]:
    pasta = raiz / "terceiros" / "osiris" / "codigo"
    arquivos = []
    for a in real["osiris"]["arquivos"]:
        p = pasta / a["caminho"]
        p.parent.mkdir(parents=True, exist_ok=True)
        if a["caminho"] == "data/process.ini":
            p.write_text(DISTRIBUIDO)
        elif a["caminho"].endswith("points.txt"):
            p.write_text(f"{len(PONTOS) + 1}\n" + "".join(f"{i}\t{j}\n" for i, j in PONTOS) + "70\t5\n")
        elif a["caminho"].endswith("filters.txt"):
            p.write_text(f"{F}\n9 15\n" + " ".join(["0.1"] * 135) + "\n")
        else:
            p.write_text(f"// arquivo de mentira {a['caminho']}\n")
    for a in real["osiris"]["arquivos"]:
        p = pasta / a["caminho"]
        arquivos.append({"caminho": a["caminho"], "bytes": p.stat().st_size,
                         "sha256_prefixo": hashlib.sha256(p.read_bytes()).hexdigest()[:16]})
    return pasta, arquivos


def montar_x08(raiz: Path, p07: dict) -> dict:
    real = yaml.safe_load((REPO / "configs" / "a1_x08_osiris.yaml").read_text(encoding="utf-8"))["x08_osiris"]
    p = copy.deepcopy(real)
    pasta, arquivos = _escrever_osiris(raiz, real)
    cv = raiz / "terceiros" / "cvrl" / "codigo"
    itens = []
    for a in arquivos:
        q = pasta / a["caminho"]
        itens.append({"repositorio": real["osiris"]["repositorio"], "caminho": a["caminho"], "bytes": q.stat().st_size,
                      "sha256": hashlib.sha256(q.read_bytes()).hexdigest(), "ok": True})
    listas = []
    for a in real["cvrl"]["arquivos"]:
        q = cv / a["caminho"]
        itens.append({"repositorio": "CVRL/OpenSourceIrisRecognition", "caminho": a["caminho"],
                      "bytes": q.stat().st_size, "sha256": hashlib.sha256(q.read_bytes()).hexdigest(), "ok": True})
        listas.append({"caminho": a["caminho"], "bytes": q.stat().st_size,
                       "sha256_prefixo": hashlib.sha256(q.read_bytes()).hexdigest()[:16]})
    reg = raiz / "docs" / "downloads" / "chegada_github.json"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(json.dumps({"itens": itens}))
    texto_df = (REPO / "configs" / "a1_x08_osiris.Dockerfile").read_text(encoding="utf-8")
    resumo = re.search(r"@(sha256:[0-9a-f]{64})", texto_df).group(1)
    regd = raiz / "docs" / "downloads" / "chegada_docker.json"
    regd.write_text(json.dumps({"itens": [{"imagem": "ubuntu:16.04", "id": resumo, "repo_digest": f"ubuntu@{resumo}"}]}))
    (raiz / "configs" / "a1_x08_osiris.Dockerfile").write_text(texto_df, encoding="utf-8")
    plano = raiz / "docs" / "plano.md"
    plano.write_text(plano.read_text() + "\n### Adendo 3 (27/11/2026). X08 em execução (x08_osiris)\n\nTexto.\n")
    res07 = raiz / "results" / "a1" / "x07_comparadores" / "resumo.json"
    p.update(especificacao=p07["especificacao"], especificacao_sha256_prefixo=p07["especificacao_sha256"][:16],
             plano=p07["plano"], autorizacao_do_autor="2026-11-27")
    p["osiris"].update(pasta_codigo=str(pasta), registro_de_chegada=str(reg),
                       registro_de_chegada_sha256_prefixo=hashlib.sha256(reg.read_bytes()).hexdigest()[:16],
                       arquivos=arquivos)
    p["cvrl"].update(pasta_codigo=str(cv), arquivos=listas)
    p["docker"].update(registro_imagem_base=str(regd),
                       registro_imagem_base_sha256_prefixo=hashlib.sha256(regd.read_bytes()).hexdigest()[:16])
    p["x07"].update(codigo_id_prefixo="codigo-teste", resumo_sha256_prefixo=hashlib.sha256(res07.read_bytes()).hexdigest()[:16])
    p["execucao"]["tamanho_do_bloco"] = 7
    p["amostras"].update(pares_por_classe=6, imagens_determinismo=8, imagens_piloto_por_base=4)
    p["corte"]["prazo"] = "2099-12-31T23:59:59-03:00"
    p["incerteza"]["n_boot"] = t07.N_BOOT
    p["controles"] = copy.deepcopy(p07["controles"])
    p["entradas"] = copy.deepcopy(p07["entradas"])
    p["conferencia_externa"]["contagens_esperadas"] = copy.deepcopy(p07["conferencia_externa"]["contagens_esperadas"])
    (raiz / "configs" / "a1_x08_osiris.yaml").write_text(
        yaml.safe_dump({"x08_osiris": p}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


ETAPAS_X08 = [("construir", None), ("controles", None), ("piloto", None), ("extrair", "thousand"), ("extrair", "lamp"),
              ("extrair", "interval"), ("determinismo", None), ("conferir_casador", None),
              ("conferencia_externa", None), ("pontuar", None), ("avaliar", None)]


def _docker(raiz: Path, fake: DockerFalso) -> x08.DockerX08:
    return x08.DockerX08(IMAGEM, [raiz / "artifacts" / "a1" / "x08_osiris"], executor=fake)


@pytest.fixture(scope="module")
def projeto(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("x08") / "proj"
    cfg, p07 = t07.montar_projeto(raiz)
    congelado = ("codigo-teste", str(raiz / "execucoes" / "copia"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(comum, "_codigo_congelado", lambda: congelado)
        t07._rodar_tudo(cfg, p07, t07.Lancador(p07))
    params = montar_x08(raiz, p07)
    lamp = layout.load_manifest(cfg, "lamp")
    alvo = raiz / "data" / "raw" / str(lamp["rel_path"].iloc[LAMP_ALTERADA])
    alvo.write_bytes(alvo.read_bytes() + b"\x00")  # os bytes deixam de conferir com o manifesto (motivo leitura)
    antes = {
        "arvores": {rel: t07._arvore(raiz, rel) for rel in ("results/full/e1", "results/full/e2", "artifacts/full/e1",
                                                            "artifacts/full/e2", "artifacts/full/openiris",
                                                            "data/manifests", "data/pairs", "results/a1/x07_comparadores",
                                                            "artifacts/a1/x07_comparadores", "results/full/complementar",
                                                            "artifacts/full/complementar")},
        "todos": t07._todos_os_arquivos(raiz),
        "imagens": {hashlib.sha256(q.read_bytes()).hexdigest() for q in (raiz / "data" / "raw").rglob("*") if q.is_file()},
    }
    fake = DockerFalso()
    saidas = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(comum, "_codigo_congelado", lambda: congelado)
        for etapa, base in ETAPAS_X08:
            saidas[(etapa, base)] = x08.executar(cfg, etapa, base=base, docker=_docker(raiz, fake))
    return {"raiz": raiz, "cfg": cfg, "params": params, "p07": p07, "antes": antes, "fake": fake, "saidas": saidas,
            "congelado": congelado}


RES = Path("results/a1/x08_osiris")
ART = Path("artifacts/a1/x08_osiris")


# ============================================================================
# 1. Pipeline inteiro e a seção 6
# ============================================================================

def test_analises_registradas_e_x07_nao_mudam(projeto):
    raiz, antes = projeto["raiz"], projeto["antes"]
    for rel, arv in antes["arvores"].items():
        assert t07._arvore(raiz, rel) == arv, rel
    depois = t07._todos_os_arquivos(raiz)
    novos = sorted(k for k in depois if antes["todos"].get(k) != depois[k])
    permitidas = (str(RES) + "/", str(ART) + "/")
    assert novos and all(n.startswith(permitidas) for n in novos), [n for n in novos if not n.startswith(permitidas)]
    assert not (raiz / "results" / "a1" / "PERFIL.json").exists()
    assert not (raiz / "results" / "full" / "complementar" / "x08_osiris").exists()


def test_saidas_da_secao_6(projeto):
    res, art = projeto["raiz"] / RES, projeto["raiz"] / ART
    for nome in ("ambiente.json", "regras_de_falha.json", "falhas_por_base.csv", "falhas_por_conjunto.csv",
                 "cruzamento_falhas.csv", "metricas.csv", "diferencas.csv", "limiares_validacao.csv",
                 "limiar_a_priori.csv", "conferencia_externa.csv", "conferencia_externa.json", "controles.csv",
                 "desvios.json", "arvores_registradas.csv", "resumo.json", "PROCEDENCIA.json", "relatorio.md",
                 "det_thousand.png", "diferencas_eer.png", "falhas.png"):
        assert (res / nome).is_file(), nome
    for etapa in ("construir", "controles", "piloto", "extrair_thousand", "extrair_lamp", "extrair_interval",
                  "determinismo", "conferir_casador", "conferencia_externa", "pontuar"):
        proc = json.loads((res / "etapas" / etapa / "PROCEDENCIA.json").read_text())
        assert proc["concluida"] and proc["oficial"] and proc["codigo_id"] == "codigo-teste", etapa
        assert proc["plano_sha256"] and proc["arquivo_de_parametros"].endswith("a1_x08_osiris.yaml")
    for base in ("thousand", "lamp", "interval"):
        assert (art / "osiris" / base / "templates.npz").is_file()
        assert (art / "osiris" / base / "falhas.csv").is_file()
        assert any((art / "osiris" / base / "IrisCodes").glob("*_code.bmp"))
        assert any((art / "osiris" / base / "NormalizedMasks").glob("*_mano.bmp"))
        assert any((art / "osiris" / base / "CircleParameters").glob("*_para.txt"))
    nomes = [f"thousand_test_fold{k}" for k in range(5)] + [f"thousand_val_fold{k}" for k in range(5)] + \
        ["interval_all", "lamp_all"]
    for n in nomes:
        assert (art / "escores" / f"scores_osiris_{n}.npz").is_file(), n
    controles = t07._ler_csv(res / "controles.csv")
    assert controles and all(r["resultado"] == "passou" for r in controles)
    for cod in ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "I1", "I2", "I10", "I12", "I13", "I14"):
        assert any(r["controle"] == cod for r in controles), cod
    rel = (res / "relatorio.md").read_text()
    assert "EXTENSÃO, post hoc" in rel and "sem registro externo" in rel and "DESVIO DA ESPECIFICAÇÃO" in rel


# ============================================================================
# 2. Docker: comando exato, sem rede, sem pull, sem cópia de imagem
# ============================================================================

def test_comando_docker_run_e_o_da_secao_4_11(projeto):
    raiz, fake, cfg = projeto["raiz"], projeto["fake"], projeto["cfg"]
    art = (raiz / ART).resolve()
    runs = [c for c in fake.comandos if c[1] == "run" and "/osiris/osiris" in c]
    assert runs
    for base, pasta in (("thousand", "CASIA-Iris-Thousand"), ("lamp", "CASIA-Iris-Lamp"),
                        ("interval", "CASIA-Iris-Interval")):
        raw = Path(os.path.realpath(raiz / "data" / "raw" / pasta))
        esperado = ["docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "-v",
                    f"{raw}:/trabalho/imagens:ro", "-v", f"{art / 'trabalho' / base}:/trabalho", IMAGEM,
                    "/osiris/osiris", "/trabalho/"]
        assert esperado in runs, base
    for c in fake.comandos:
        assert not set(c) & {"pull", "push", "login"}
        if c[1] == "run":
            assert c[2:8] == ["--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp"]
    assert sum(1 for c in fake.comandos if c[1] == "build") == 1
    build = next(c for c in fake.comandos if c[1] == "build")
    assert build[2:4] == ["--platform", "linux/arm64"] and build[build.index("-t") + 1] == IMAGEM
    assert os.path.realpath(build[-1]) == os.path.realpath(projeto["params"]["osiris"]["pasta_codigo"])
    cons = json.loads((raiz / RES / "etapas" / "construir" / "construir.json").read_text())
    assert cons["id"] == ID_FALSO and cons["n_pacotes"] == 3 and cons["opencv_versao"] == "2.4.9.1"


def test_pasta_plana_de_vinculos_sem_copia_de_imagem(projeto):
    raiz, fake, antes = projeto["raiz"], projeto["fake"], projeto["antes"]
    assert fake.osiris.vinculos
    for link, alvo in fake.osiris.vinculos:
        assert link.endswith(".jpg") and "/CASIA-IrisV2/" in link and alvo.startswith("/trabalho/imagens/")
    copias = [str(q) for q in (raiz / ART).rglob("*") if q.is_file() and not q.is_symlink()
              and hashlib.sha256(q.read_bytes()).hexdigest() in antes["imagens"]]
    assert copias == []
    # nenhuma imagem derivada: as três chaves comentadas nunca gravam
    assert not any(("SegmentedImages" in g or "/Masks/" in g or "NormalizedImages" in g) for g in fake.osiris.gravados)
    for base in ("thousand", "lamp", "interval"):
        plana = raiz / ART / "trabalho" / base / "CASIA-IrisV2"
        assert plana.is_dir() and not any(plana.iterdir())


def test_process_ini_so_com_as_tres_chaves_comentadas(projeto):
    raiz = projeto["raiz"]
    novo = (raiz / ART / "trabalho" / "thousand" / "process.ini").read_text()
    a, b = DISTRIBUIDO.splitlines(), novo.splitlines()
    assert len(a) == len(b)
    dif = [(x, y) for x, y in zip(a, b) if x != y]
    assert sorted(y for _, y in dif) == ["#Save masks of iris = Output/Masks/", "#Save normalized images = "
                                         "Output/NormalizedImages/", "#Save segmented images = Output/SegmentedImages/"]
    assert all(y == "#" + x for x, y in dif)


@pytest.mark.skipif(not (REPO.parent / "terceiros" / "osiris" / "codigo" / "data" / "process.ini").is_file(),
                    reason="fontes do OSIRIS fora da máquina")
def test_process_ini_distribuido_real_e_casamento():
    texto = (REPO.parent / "terceiros" / "osiris" / "codigo" / "data" / "process.ini").read_text()
    ext = x08.process_ini_da_extracao(texto, ["Save segmented images", "Save masks of iris", "Save normalized images"])
    v = x08.ler_ini(ext)
    assert v["Process segmentation"] == v["Process normalization"] == v["Process encoding"] == "yes"
    assert v["Process matching"] == "no" and v["Use the mask provided by osiris"] == "yes"
    assert (v["Minimum diameter for pupil"], v["Maximum diameter for pupil"]) == ("50", "160")
    assert (v["Minimum diameter for iris"], v["Maximum diameter for iris"]) == ("160", "280")
    assert "Save segmented images" not in v and "Save masks of iris" not in v and "Save normalized images" not in v
    assert {"Save contours parameters", "Save normalized masks", "Save iris codes"} <= set(v)
    cas = x08.ler_ini(x08.process_ini_do_casamento(texto, "entrada", "Output/MatchingScores.txt"))
    assert cas["Process matching"] == "yes" and cas["Process encoding"] == "no"
    assert cas["Load iris codes"] == "entrada/IrisCodes/" and cas["Save matching scores"] == "Output/MatchingScores.txt"
    assert [k for k in cas if k.startswith("Save")] == ["Save matching scores"]


# ============================================================================
# 3. Regra R-O e regra de queda
# ============================================================================

def _linha_de(cfg, base, b, cls, k):
    ids = layout.load_manifest(cfg, base)["image_id"].astype(str).tolist()
    sujeitos = t07.SUJ_THOUSAND if base == "thousand" else t07.SUJ_OUTRAS
    s = sujeitos[cls // 2]
    o = "LR"[cls % 2]
    return ids.index(f"{base}/{s}/{o}/{t07.PREFIXO[base]}{s}{o}{k:02d}")


def test_regra_ro_e_motivos(projeto):
    raiz, cfg = projeto["raiz"], projeto["cfg"]
    t = x08.ler_templates(raiz / ART / "osiris" / "thousand" / "templates.npz", "thousand")
    assert t.motivo[_linha_de(cfg, "thousand", 1, 2, 1)] == "excecao"
    assert t.motivo[_linha_de(cfg, "thousand", 1, 2, 0)] == "excecao"          # fim normal da lista: não é infra
    assert t.motivo[_linha_de(cfg, "thousand", 1, 4, 2)] == "mascara_vazia_nos_pontos"
    assert t.motivo[_linha_de(cfg, "thousand", 1, 6, 0)] == "infra"
    assert t.motivo[_linha_de(cfg, "thousand", 1, 7, 1)] == ""                 # caiu uma vez, refeita, com saída
    assert int((t.motivo != "").sum()) == 4
    assert _linha_de(cfg, "thousand", 1, 2, 0) == 6                            # última do bloco 0 (bloco de 7)
    k8 = json.loads((raiz / ART / "trabalho" / "thousand" / "k8.json").read_text())
    assert k8["infra"] == [_linha_de(cfg, "thousand", 1, 6, 0)]
    tl = x08.ler_templates(raiz / ART / "osiris" / "lamp" / "templates.npz", "lamp")
    assert tl.motivo[LAMP_ALTERADA] == "leitura"
    assert tl.motivo[_linha_de(cfg, "lamp", 3, 1, 0)] == "excecao"
    falhas = t07._ler_csv(raiz / ART / "osiris" / "thousand" / "falhas.csv")
    assert {r["motivo"] for r in falhas} == {"excecao", "infra", "mascara_vazia_nos_pontos"}
    assert any("Cannot normalize" in r["erro"] for r in falhas)
    fb = t07._ler_csv(raiz / RES / "falhas_por_base.csv")
    tot = next(r for r in fb if r["sistema"] == "osiris" and r["base"] == "thousand" and r["motivo"] == "total")
    assert int(tot["n_falhas"]) == 4 and int(tot["n_imagens"]) == 120


class _FakeQueCai:
    def __init__(self, cai, normal=True):
        self.cai = cai
        self.normal = normal
        self.vezes = {}

    def __call__(self, comando, log_path, tempo):
        c = list(comando)
        if c[1] != "run":
            return 0, ""
        trab = Path(next(v.split(":")[0] for v in c if v.endswith(":/trabalho")))
        lista = (trab / "process_CASIA-IrisV2.txt").read_text().split()
        out = ["Start processing"]
        for i, n in enumerate(lista):
            out.append(f"{i + 1} / {len(lista)}")
            nome = n[:-4]
            regra = self.cai.get(nome)
            if regra == "sempre" or (regra == "uma" and self.vezes.get(nome, 0) == 0):
                self.vezes[nome] = self.vezes.get(nome, 0) + 1
                return 139, "\n".join(out)
            if regra == "falha":
                out.append("Cannot segment image because original image is not loaded")
                continue
            for sub, suf in (("IrisCodes", "_code.bmp"), ("NormalizedMasks", "_mano.bmp")):
                (trab / "Output" / sub).mkdir(parents=True, exist_ok=True)
                (trab / "Output" / sub / f"{nome}{suf}").write_bytes(b"x")
        out.append("End processing")
        return 0, "\n".join(out)


def _ex_falso(tmp_path, cai, limite=10):
    raiz = tmp_path / "p"
    (raiz / "configs").mkdir(parents=True)
    real = yaml.safe_load((REPO / "configs" / "a1_x08_osiris.yaml").read_text())["x08_osiris"]
    real["execucao"]["limite_infra_por_base"] = limite
    cfg = t07._cfg(raiz)
    art = raiz / "rasc"
    ex = x08.ExecucaoX08.__new__(x08.ExecucaoX08)
    ex.parametros, ex.cfg, ex.dir_artefatos = real, cfg, art
    ex._docker = x08.DockerX08(IMAGEM, [art], executor=_FakeQueCai(cai))
    trab = art / "trabalho"
    for d in ("Output/IrisCodes", "Output/NormalizedMasks", "CASIA-IrisV2"):
        (trab / d).mkdir(parents=True, exist_ok=True)
    imgs = raiz / "imgs"
    imgs.mkdir()
    itens = []
    for k in range(6):
        q = imgs / f"I{k}.png"
        q.write_bytes(f"img{k}".encode())
        itens.append(x08.Item(k, f"I{k}", f"I{k}.png", q, hashlib.sha256(q.read_bytes()).hexdigest()))
    return ex, trab, imgs, itens


def test_regra_de_queda_refaz_uma_vez_e_marca_infra(tmp_path):
    ex, trab, imgs, itens = _ex_falso(tmp_path, {"I2": "uma", "I4": "sempre", "I5": "falha"})
    est = x08.EstadoQuedas(tmp_path / "k8.json")
    res = x08.processar_lista(ex, trab, imgs, itens, est, tmp_path / "logs", "bloco")
    st = {k: v["status"] for k, v in res.items()}
    assert st == {0: "ok", 1: "ok", 2: "ok", 3: "ok", 4: "infra", 5: "excecao"}
    assert est.infra == {4} and est.quedas[2] == 1 and est.quedas[4] == 2
    assert "Cannot segment" in res[5]["erro"]
    assert json.loads((tmp_path / "k8.json").read_text())["infra"] == [4]


def test_queda_logo_depois_de_falha_comum_da_infra_so_a_imagem_da_queda(tmp_path):
    """Verificador (27/11/2026): I2 falha de modo comum e o executável cai em I3. O fim sem saída começa em I2, mas a
    imagem em que ele cai (última linha 'k / N') é I3: I2 é excecao, I3 é infra e a lista segue de I4."""
    ex, trab, imgs, itens = _ex_falso(tmp_path, {"I2": "falha", "I3": "sempre"})
    est = x08.EstadoQuedas(tmp_path / "k8.json")
    res = x08.processar_lista(ex, trab, imgs, itens, est, tmp_path / "logs", "bloco")
    st = {k: v["status"] for k, v in res.items()}
    assert st == {0: "ok", 1: "ok", 2: "excecao", 3: "infra", 4: "ok", 5: "ok"}
    assert est.infra == {3} and est.quedas == {3: 2}
    assert "Cannot segment" in res[2]["erro"]
    assert [e["inicio_sem_saida"] for e in est.eventos] == [2, 2]
    assert x08.ultimo_progresso("x\nStart processing\n1 / 3\n2 / 3\nmensagem\n") == 1
    assert x08.ultimo_progresso("sem início\n1 / 3\n") is None


def test_limite_de_infra_para_a_extracao(tmp_path):
    ex, trab, imgs, itens = _ex_falso(tmp_path, {f"I{k}": "sempre" for k in range(6)}, limite=2)
    with pytest.raises(x08.ExecutavelFalhou, match="K8"):
        x08.processar_lista(ex, trab, imgs, itens, x08.EstadoQuedas(None), tmp_path / "logs", "bloco")


def test_bytes_que_nao_conferem_dao_leitura_e_nao_entram_na_lista(tmp_path):
    ex, trab, imgs, itens = _ex_falso(tmp_path, {})
    itens[1].hospedeiro.write_bytes(b"outro")
    res = x08.processar_lista(ex, trab, imgs, itens, x08.EstadoQuedas(None), tmp_path / "logs", "bloco")
    assert res[1]["status"] == "leitura" and all(res[k]["status"] == "ok" for k in (0, 2, 3, 4, 5))


def test_mensagens_por_imagem():
    texto = ("=============\nConfiguration\n- Process\nStart processing\n================\n\n1 / 3\n2 / 3\n"
             "Cannot load image : x\nCannot segment image because original image is not loaded\n3 / 3\n\n"
             "==============\nEnd processing\n")
    msgs, fim = x08.mensagens_por_imagem(texto, 3)
    assert fim and msgs[0] == [] and len(msgs[1]) == 2 and msgs[2] == []
    assert x08.mensagens_por_imagem("Start processing\n1 / 2\n", 2)[1] is False


# ============================================================================
# 4. Casador, empacotamento e BMP
# ============================================================================

def _templates_aleatorios(rng, n):
    codes, manos = [], []
    for k in range(n):
        c = np.where(rng.random((F * 64, 512)) < 0.5, 255, 0).astype(np.uint8)
        m = np.where(rng.random((64, 512)) < 0.7, 255, 0).astype(np.uint8)
        codes.append(c)
        manos.append(m)
    manos[1][:, :] = 0                       # máscara vazia: distância 1
    codes[3] = np.roll(codes[2], 7, axis=1)  # deslocamento dentro da busca
    manos[3] = manos[2].copy()
    codes[4] = codes[2].copy()               # código idêntico: distância 0
    manos[4] = manos[2].copy()
    codes[5] = np.roll(codes[2], 10, axis=1)  # deslocamento na borda (−10)
    manos[5] = manos[2].copy()
    return codes, manos


def test_casador_igual_a_implementacao_ingenua():
    rng = np.random.default_rng(5)
    codes, manos = _templates_aleatorios(rng, 9)
    P = np.zeros((64, 512), dtype=bool)
    for i, j in PONTOS:
        P[i, j] = True
    cp = np.stack([cas8.empacotar_codigo(c, F) for c in codes])
    mp = np.stack([cas8.empacotar_mascara(m) for m in manos])
    pal = cas8.palavras_osiris(cp, mp, P, F)
    ia, ib = np.array([a for a in range(9) for b in range(9)]), np.array([b for a in range(9) for b in range(9)])
    d, vz = cas8.distancias_osiris(pal, ia, ib, bloco=7, threads=2)
    P255 = np.where(P, 255, 0).astype(np.uint8)
    for a, b, x, v in zip(ia, ib, d, vz):
        ref = match_ingenuo(codes[a], codes[b], manos[a], manos[b], P255)
        assert x == pytest.approx(ref, abs=1e-7), (a, b)
        assert v == (not (np.logical_and(manos[a] != 0, manos[b] != 0) & P).any())
    assert d[2 * 9 + 4] == 0.0 and d[2 * 9 + 3] == 0.0 and d[2 * 9 + 5] == 0.0 and d[1 * 9 + 2] == 1.0
    s = cas8.similaridade_osiris(d, vz)
    assert np.isnan(s[vz]).all() and np.allclose(s[~vz], 1 - d[~vz])


def test_empacotamento_ida_e_volta_e_valores_fora_de_0_255():
    rng = np.random.default_rng(1)
    c = np.where(rng.random((F * 64, 512)) < 0.5, 255, 0).astype(np.uint8)
    m = np.where(rng.random((64, 512)) < 0.5, 255, 0).astype(np.uint8)
    assert np.array_equal(cas8.desempacotar_codigo(cas8.empacotar_codigo(c, F), F).reshape(F * 64, 512), c == 255)
    assert np.array_equal(cas8.desempacotar_mascara(cas8.empacotar_mascara(m)), m == 255)
    c[0, 0] = 128
    with pytest.raises(ValueError, match="fora de"):
        cas8.empacotar_codigo(c, F)
    pts, info = cas8.pontos_de_aplicacao("3\n1 2\n70 5\n3 4\n")
    assert info == {"anunciados": 3, "fora_da_matriz": 1, "distintos": 2} and pts[1, 2] and pts[3, 4]


def test_leitura_de_bmp(tmp_path):
    a = (np.arange(64 * 512) % 256).astype(np.uint8).reshape(64, 512)
    Image.fromarray(a, "L").save(tmp_path / "a.bmp", format="BMP")
    assert np.array_equal(x08.ler_bmp(tmp_path / "a.bmp"), a)
    Image.fromarray(np.stack([a, a, a], axis=2), "RGB").save(tmp_path / "b.bmp", format="BMP")
    assert np.array_equal(x08.ler_bmp(tmp_path / "b.bmp"), a)
    Image.fromarray(np.stack([a, a // 2, a], axis=2), "RGB").save(tmp_path / "c.bmp", format="BMP")
    with pytest.raises(ValueError):
        x08.ler_bmp(tmp_path / "c.bmp")
    (tmp_path / "d.bmp").write_bytes(b"XX" + b"\x00" * 100)
    with pytest.raises(ValueError):
        x08.ler_bmp(tmp_path / "d.bmp")


def test_casador_conferido_contra_o_executavel(projeto):
    raiz = projeto["raiz"]
    cj = json.loads((raiz / RES / "etapas" / "conferir_casador" / "casador.json").read_text())
    assert set(cj["conjuntos"]) == set(t07.x07.conjuntos_de_teste(5))
    for nome, v in cj["conjuntos"].items():
        assert v["pares"] > 0 and v["maior_diferenca"] <= 5e-6, nome
    z = np.load(raiz / ART / "controles" / "amostra_casador_thousand_test_fold0.npz")
    assert np.abs(z["d_projeto"] - z["d_executavel"]).max() <= 5e-6


def test_casador_divergente_para_a_etapa(projeto, tmp_path):
    raiz, cfg = projeto["raiz"], projeto["cfg"]
    fake = DockerFalso()
    fake.construida = True
    fake.osiris.perturbar = 1e-4
    res = raiz / RES
    copia = tmp_path / "casador_ok"
    import shutil
    shutil.copytree(res / "etapas" / "conferir_casador", copia)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(comum, "_codigo_congelado", lambda: projeto["congelado"])
            with pytest.raises(x08.ControleFalhou, match="I10"):
                x08.executar(cfg, "conferir_casador", docker=_docker(raiz, fake))
    finally:
        shutil.rmtree(res / "etapas" / "conferir_casador", ignore_errors=True)
        shutil.copytree(copia, res / "etapas" / "conferir_casador")
    assert list((res / "tentativas").glob("conferir_casador_*"))


def test_conferir_casador_exige_determinismo_aprovado(projeto):
    """Verificador (27/11/2026): com um controle do I12 reprovado, a conferência do casador recusa rodar (seção 5)."""
    raiz, cfg = projeto["raiz"], projeto["cfg"]
    proc = raiz / RES / "etapas" / "determinismo" / "PROCEDENCIA.json"
    original = proc.read_text()
    fake = DockerFalso()
    fake.construida = True
    try:
        d = json.loads(original)
        assert d["controles"]
        d["controles"][-1]["ok"] = False
        proc.write_text(json.dumps(d))
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(comum, "_codigo_congelado", lambda: projeto["congelado"])
            with pytest.raises(x08.TravaRecusou, match="determinismo"):
                x08.executar(cfg, "conferir_casador", docker=_docker(raiz, fake))
    finally:
        proc.write_text(original)
    assert not any(c[1] == "run" and "/trabalho/entrada:ro" in " ".join(c) for c in fake.comandos)


# ============================================================================
# 5. Classe Docker, travas e corte
# ============================================================================

def test_classe_docker_recusa_o_que_nao_esta_na_lista(tmp_path):
    art = tmp_path / "art"
    art.mkdir()
    d = x08.DockerX08(IMAGEM, [art], executor=lambda c, l, t: (0, ""))
    ok = [x08.comando_extracao(tmp_path / "raw", art / "trabalho", IMAGEM, "/osiris/osiris"),
          x08.comando_casamento(art / "osiris", art / "c", IMAGEM, "/osiris/osiris"),
          x08.comando_build(tmp_path / "Dockerfile", tmp_path, IMAGEM, "linux/arm64", art / "i.iid"),
          ["image", "inspect", IMAGEM, "--format", "{{.Id}}"], ["info", "--format", "{{.MemTotal}}"],
          ["ps", "-q", "--filter", f"ancestor={IMAGEM}"], ["kill", "0123456789ab"]]
    for c in ok:
        d.conferir(c)
    base = x08.comando_extracao(tmp_path / "raw", art / "trabalho", IMAGEM, "/osiris/osiris")
    ruins = [["pull", "ubuntu:16.04"], ["push", IMAGEM], ["login"], ["image", "pull", IMAGEM], ["compose", "up"],
             ["exec", "x", "sh"], ["cp", "a", "b"],
             [x if x != "none" else "host" for x in base],
             ["run", "--rm", "--network=none", "--read-only", "--tmpfs", "/tmp", IMAGEM, "x"],
             ["run", "--rm", "--network", "none", "--tmpfs", "/tmp", IMAGEM, "x"],
             ["run", "--rm", "--network", "none", "--read-only", IMAGEM, "x"],
             ["run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "--privileged", IMAGEM, "x"],
             ["run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "-p", "80:80", IMAGEM, "x"],
             ["run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "-v", f"{tmp_path}:/trabalho",
              IMAGEM, "x"],
             ["run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "-v", f"{art}:/etc", IMAGEM, "x"],
             ["run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "ubuntu:16.04", "x"],
             ["build", "-f", "D", "-t", IMAGEM, "."], ["build", "--platform", "linux/arm64", "--pull", "-f", "D", "-t",
                                                        IMAGEM, "."],
             ["build", "--platform", "linux/arm64", "-f", "D", "-t", IMAGEM, "--iidfile", str(tmp_path / "x"), "."],
             ["ps", "-a"], ["kill", "não-é-id"], ["image", "inspect", "ubuntu:16.04"]]
    for c in ruins:
        with pytest.raises(x08.DockerRecusado):
            d.conferir(c)


def test_tempo_limite_derruba_o_conteiner(tmp_path):
    chamadas = []

    def exe(c, l, t):
        chamadas.append(list(c))
        if c[1] == "run":
            return None, ""
        if c[1] == "ps":
            return 0, "0123456789ab\n"
        return 0, ""

    d = x08.DockerX08(IMAGEM, [tmp_path], executor=exe)
    r = d.rodar(x08.comando_extracao(tmp_path, tmp_path / "t", IMAGEM, "/osiris/osiris"))
    assert r.codigo is None and chamadas[-1] == ["docker", "kill", "0123456789ab"]


def test_travas_recusam_sem_hash_sem_autorizacao_e_com_item_nao_autorizado(projeto):
    cfg, p = projeto["cfg"], copy.deepcopy(projeto["params"])
    assert x08.aplicar_travas(cfg, p, "construir")["aplicadas"]
    q = copy.deepcopy(p)
    q["especificacao_sha256_prefixo"] = "0" * 16
    with pytest.raises(x07.TravaRecusou):
        x08.aplicar_travas(cfg, q, "controles")
    q = copy.deepcopy(p)
    q["nome_no_adendo"] = "x08_outro"
    with pytest.raises(x07.TravaRecusou):
        x08.aplicar_travas(cfg, q, "extrair")
    assert x08.aplicar_travas(cfg, q, "controles")["aplicadas"]   # a etapa controles só exige (a)
    q = copy.deepcopy(p)
    q["osiris"]["itens"]["X2"]["download_autorizado"] = False
    with pytest.raises(x07.TravaRecusou):
        x08.aplicar_travas(cfg, q, "piloto")
    q = copy.deepcopy(p)
    q["autorizacao_do_autor"] = "2026-11-19"
    with pytest.raises(x07.TravaRecusou):
        x08.aplicar_travas(cfg, q, "pontuar")


def test_execucao_oficial_sem_copia_congelada_e_rascunho(projeto, tmp_path):
    cfg = projeto["cfg"]
    with pytest.raises(comum.ExecucaoNaoCongelada):
        x08.ExecucaoX08(cfg, "controles")
    with pytest.raises(x08.ModoRecusado):
        x08.ExecucaoX08(cfg, "extrair", rascunho=tmp_path / "r")
    with pytest.raises(x08.ModoRecusado):
        x08.ExecucaoX08(cfg, "controles", rascunho=projeto["raiz"] / "results" / "x")
    ex = x08.ExecucaoX08(cfg, "controles", rascunho=tmp_path / "r")
    assert not ex.oficial and ex.dir_bloco == (tmp_path / "r").resolve() / "x08_osiris"


def test_regra_de_corte_dos_dois_lados():
    import datetime as dt

    inicio = dt.datetime.fromisoformat("2026-11-27T12:00:00-03:00")
    n = {"thousand": 20000, "lamp": 16212, "interval": 2639}
    cabe = x08.regra_de_corte_x08({"thousand": 1.0, "lamp": 1.0, "interval": 1.0}, n, "2026-11-30T23:59:59-03:00", 2.0,
                                  inicio)
    assert cabe["cabe"] and cabe["T_h"] == pytest.approx(38851 / 3600)
    nao = x08.regra_de_corte_x08({"thousand": 8.0, "lamp": 8.0, "interval": 8.0}, n, "2026-11-30T23:59:59-03:00", 2.0,
                                 inicio)
    assert not nao["cabe"] and nao["cortados"]
    limite = (nao["horas_ate_o_prazo"] - 2.0) * 3600 / 38851
    assert x08.regra_de_corte_x08({b: limite * 0.999 for b in n}, n, nao["prazo"], 2.0, inicio)["cabe"]
    assert not x08.regra_de_corte_x08({b: limite * 1.001 for b in n}, n, nao["prazo"], 2.0, inicio)["cabe"]


def test_memoria_acima_de_4gb_e_piloto_cortado_recusam(projeto, tmp_path):
    raiz, cfg = projeto["raiz"], projeto["cfg"]
    fake = DockerFalso(memoria=8 * 1024 ** 3)
    fake.construida = True
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(comum, "_codigo_congelado", lambda: projeto["congelado"])
        ex = x08.ExecucaoX08(cfg, "piloto", docker=_docker(raiz, fake))
        with pytest.raises(x08.TravaRecusou, match="memória"):
            x08.conferir_memoria(ex)
        piloto = raiz / RES / "etapas" / "piloto" / "piloto.json"
        original = piloto.read_text()
        d = json.loads(original)
        d["corte"]["cabe"] = False
        d["corte"]["motivo"] = "teste"
        piloto.write_text(json.dumps(d))
        try:
            with pytest.raises(x08.TravaRecusou, match="cortado"):
                x08.piloto_permite(ex)
        finally:
            piloto.write_text(original)


def test_terceiros_e_dockerfile_conferidos(projeto, tmp_path):
    raiz, cfg = projeto["raiz"], projeto["cfg"]
    pasta = Path(projeto["params"]["osiris"]["pasta_codigo"])
    alvo = pasta / "src" / "OsiEye.cpp"
    original = alvo.read_bytes()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(comum, "_codigo_congelado", lambda: projeto["congelado"])
        try:
            alvo.write_bytes(original + b"//")
            ex = x08.ExecucaoX08(cfg, "construir", rascunho=None, docker=_docker(raiz, DockerFalso()))
            with pytest.raises(x08.ControleFalhou):
                x08.conferir_osiris(ex)
        finally:
            alvo.write_bytes(original)
        extra = pasta / "src" / "a_mais.cpp"
        extra.write_text("x")
        try:
            ex = x08.ExecucaoX08(cfg, "construir", docker=_docker(raiz, DockerFalso()))
            with pytest.raises(x08.ControleFalhou, match="nenhum arquivo a mais"):
                x08.conferir_osiris(ex)
        finally:
            extra.unlink()
        df = raiz / "configs" / "a1_x08_osiris.Dockerfile"
        texto = df.read_text()
        try:
            df.write_text(texto.replace("@sha256:1f", "@sha256:2f"))
            ex = x08.ExecucaoX08(cfg, "construir", docker=_docker(raiz, DockerFalso()))
            with pytest.raises(x08.ControleFalhou, match="FROM"):
                x08.conferir_dockerfile(ex)
        finally:
            df.write_text(texto)


def test_yaml_do_repositorio_sem_sha256_completo_e_prefixos_do_registro():
    texto = (REPO / "configs" / "a1_x08_osiris.yaml").read_text(encoding="utf-8")
    assert not re.search(r"\b[0-9a-fA-F]{64}\b", texto)
    p = yaml.safe_load(texto)["x08_osiris"]
    reg = REPO / p["osiris"]["registro_de_chegada"]
    if reg.is_file():
        assert hashlib.sha256(reg.read_bytes()).hexdigest().startswith(p["osiris"]["registro_de_chegada_sha256_prefixo"])
        itens = {(i["repositorio"], i["caminho"]): i for i in json.loads(reg.read_text())["itens"]}
        for a in p["osiris"]["arquivos"]:
            it = itens[(p["osiris"]["repositorio"], a["caminho"])]
            assert it["sha256"].startswith(a["sha256_prefixo"]) and it["bytes"] == a["bytes"], a["caminho"]
        for a in p["cvrl"]["arquivos"]:
            it = itens[("CVRL/OpenSourceIrisRecognition", a["caminho"])]
            assert it["sha256"].startswith(a["sha256_prefixo"]) and it["bytes"] == a["bytes"], a["caminho"]
    assert [x08.semente_do_bloco(108, i) for i in range(4)] == [3341122291, 3444294554, 816734938, 1228307218]
    assert p["sementes"]["piloto"] == 816734938 and p["sementes"]["casador"] == 3341122291
    df = (REPO / "configs" / "a1_x08_osiris.Dockerfile").read_text()
    assert "FROM --platform=linux/arm64 ubuntu:16.04@sha256:" in df
    regd = REPO / p["docker"]["registro_imagem_base"]
    if regd.is_file():
        it = [i for i in json.loads(regd.read_text())["itens"] if i["imagem"] == "ubuntu:16.04"][0]
        assert it["repo_digest"].split("@")[1] in df


# ============================================================================
# 6. Leituras, diferenças, comum_todos de três e de cinco, conferência externa e frases
# ============================================================================

def test_comum_todos_de_tres_e_de_cinco_sistemas(projeto):
    raiz, cfg = projeto["raiz"], projeto["cfg"]
    met = t07._ler_csv(raiz / RES / "metricas.csv")
    nome = "thousand_test_fold0"
    pares = layout.load_pairs(cfg, nome)
    o = np.load(raiz / ART / "escores" / f"scores_osiris_{nome}.npz")["score"]
    b = np.load(raiz / "artifacts" / "full" / "e1" / "fold0" / f"scores_openiris_{nome}.npz")["score"]
    h = np.load(raiz / "artifacts" / "a1" / "x07_comparadores" / "escores" / f"scores_hdbif_{nome}.npz")["score"]
    a = np.load(raiz / "artifacts" / "a1" / "x07_comparadores" / "escores" / f"scores_arciris_{nome}.npz")["score"]
    gen = pares.label == 1
    m3 = ~(np.isnan(o) | np.isnan(b))
    m5 = m3 & ~np.isnan(h) & ~np.isnan(a)
    for leitura, m in (("comum_todos", m3), ("comum_todos_cinco", m5)):
        linhas = [r for r in met if r["conjunto"] == nome and r["leitura"] == leitura and r["metrica"] == "eer"
                  and r["fold"] == "0"]
        sistemas = {r["sistema"] for r in linhas}
        assert sistemas == ({"cnn", "openiris", "osiris"} if leitura == "comum_todos" else
                            {"cnn", "openiris", "hdbif", "arciris", "osiris"})
        for r in linhas:
            assert int(r["n_genuinos_usados"]) == int((m & gen).sum()) and int(r["n_impostores_usados"]) == int(
                (m & ~gen).sum())
    dif = t07._ler_csv(raiz / RES / "diferencas.csv")
    for comp in ("osiris-cnn", "osiris-openiris"):
        for leitura in ("reject", "comum_ac" if comp == "osiris-cnn" else "comum_bc", "comum_todos",
                        "comum_todos_cinco"):
            assert any(r["comparacao"] == comp and r["leitura"] == leitura and r["escopo"] == "agregado"
                       and r["base"] == "thousand" for r in dif), (comp, leitura)
    assert json.loads((raiz / RES / "resumo.json").read_text())["cinco_sistemas"][nome] is True


def test_diferenca_igual_a_paired_bootstrap_direto(projeto):
    raiz, cfg = projeto["raiz"], projeto["cfg"]
    nome = "thousand_test_fold0"
    pares = layout.load_pairs(cfg, nome)
    o = np.load(raiz / ART / "escores" / f"scores_osiris_{nome}.npz")["score"]
    a = np.load(raiz / "artifacts" / "full" / "e1" / "fold0" / f"scores_cnn_{nome}.npz")["score"]
    r = paired_bootstrap(o, a, pares.label, pares.subj_a, pares.subj_b, metrics=("eer",), n_boot=t07.N_BOOT,
                         seed=fold_bootstrap_seeds(20261215, 5)[0], ci_level=0.95, nan_policy="reject",
                         n_subjects=len(pares.subjects))
    dif = t07._ler_csv(raiz / RES / "diferencas.csv")
    lin = next(x for x in dif if x["comparacao"] == "osiris-cnn" and x["escopo"] == "fold0" and x["leitura"] == "reject"
               and x["metrica"] == "eer")
    assert float(lin["estimativa"]) == pytest.approx(r.diff["eer"].estimate, abs=1e-12)
    assert float(lin["ic_baixo"]) == pytest.approx(r.diff["eer"].ci_low, abs=1e-12)


def test_sensibilidade_do_mesmo_lado_igual_a_e1_uso(projeto):
    raiz, cfg = projeto["raiz"], projeto["cfg"]
    nome = "thousand_test_fold1"
    pares = layout.load_pairs(cfg, nome)
    _s, lado, _a = comum.sujeito_e_olho(pares.image_ids)
    sel = e1_uso.mascara_mesmo_lado(pares.label, lado, pares.idx_a, pares.idx_b)
    o = np.load(raiz / ART / "escores" / f"scores_osiris_{nome}.npz")["score"]
    a = np.load(raiz / "artifacts" / "full" / "e1" / "fold1" / f"scores_cnn_{nome}.npz")["score"]
    dados = {"score_a": o[sel], "score_b": a[sel], "label": pares.label[sel], "subj_a": pares.subj_a[sel],
             "subj_b": pares.subj_b[sel], "n_subjects": len(pares.subjects)}
    r = e1_uso.bootstrap_do_fold(1, dados, ("eer",), "reject", t07.N_BOOT, 20261215, 0.95, 5)
    dif = t07._ler_csv(raiz / RES / "diferencas.csv")
    lin = next(x for x in dif if x["comparacao"] == "osiris-cnn" and x["escopo"] == "fold1"
               and x["leitura"] == "reject_mesmo_lado" and x["metrica"] == "eer")
    assert float(lin["estimativa"]) == pytest.approx(r.diff["eer"].estimate, abs=1e-12)


def test_conferencia_externa_tabela_vii_e_ordem(projeto):
    raiz = projeto["raiz"]
    ce = json.loads((raiz / RES / "conferencia_externa.json").read_text())
    v = ce["veredito"]["osiris/thousand"]
    assert v["veredito"] in ("mesma_ordem_de_grandeza", "fora_da_ordem_de_grandeza")
    assert v["tolerancia_pp"] == pytest.approx(0.25 * 11.75) and ce["veredito"]["osiris/lamp"]["tolerancia_pp"] == 1.5
    linhas = t07._ler_csv(raiz / RES / "conferencia_externa.csv")
    assert {r["sistema"] for r in linhas} == {"osiris"} and {r["base"] for r in linhas} == {"thousand", "lamp"}
    assert "osiris/interval" in ce["aviso_falha_local"]
    proc_ce = json.loads((raiz / RES / "etapas" / "conferencia_externa" / "PROCEDENCIA.json").read_text())
    proc_p = json.loads((raiz / RES / "etapas" / "pontuar" / "PROCEDENCIA.json").read_text())
    assert proc_ce["terminada_em"] <= proc_p["iniciada_em"]


def test_conferencia_externa_nao_apaga_veredito(projeto):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(comum, "_codigo_congelado", lambda: projeto["congelado"])
        with pytest.raises(x08.TravaRecusou, match="já existe"):
            x08.executar(projeto["cfg"], "conferencia_externa", docker=_docker(projeto["raiz"], DockerFalso()))


def test_veredito_x08_nos_dois_lados_da_tolerancia():
    assert x08.veredito_x08(0.1175 + 0.0293, 11.75, 0.25)[0] == "mesma_ordem_de_grandeza"
    assert x08.veredito_x08(0.1175 + 0.0294, 11.75, 0.25)[0] == "fora_da_ordem_de_grandeza"
    assert x08.veredito_x08(0.06 - 0.0149, 6.0, 0.25)[0] == "mesma_ordem_de_grandeza"
    assert x08.veredito_x08(0.06 - 0.0151, 6.0, 0.25)[0] == "fora_da_ordem_de_grandeza"
    v, d, t = x08.veredito_x08(0.10, 11.75, 0.25)
    assert d == pytest.approx(-1.75) and t == pytest.approx(2.9375)


def test_frase_7_7_do_osiris():
    base = {"eer_local": 0.12, "eer_publicado": 11.75, "diferenca_pp": 0.25, "tolerancia_pp": 2.9375}
    t = x08.frase_7_7_osiris("thousand", {**base, "veredito": "mesma_ordem_de_grandeza"}, "Tabela VII")
    assert "dentro da tolerância de 2,94 p.p. (25% do valor publicado)" in t and "mesma ordem de grandeza" in t
    t = x08.frase_7_7_osiris("thousand", {**base, "eer_local": 0.2, "diferenca_pp": 8.25,
                                          "veredito": "fora_da_ordem_de_grandeza"}, "Tabela VII")
    assert "fora da ordem de grandeza" in t and "enviesada a favor de A" in t
    t = x08.frase_7_7_osiris("lamp", {"veredito": "nao_aplicavel", "motivo": "teste"}, "Tabela VII")
    assert t == "A conferência externa de CASIA-Iris-Lamp não foi feita: teste."


def test_frases_7_10_e_sintese_com_tres_comparadores(projeto):
    raiz = projeto["raiz"]
    rel = (raiz / RES / "relatorio.md").read_text()
    assert x08.FRASE_7_10_FTE in rel and x08.FRASE_7_10_PARAMETROS in rel
    dif = t07._ler_csv(raiz / RES / "diferencas.csv")
    d = next(float(x["estimativa"]) for x in dif if x["comparacao"] == "osiris-cnn" and x["escopo"] == "agregado"
             and x["base"] == "thousand" and x["leitura"] == "reject" and x["metrica"] == "eer")
    assert (x08.FRASE_7_10_LINHA_DE_BASE in rel) == (d > 0)
    resumo = json.loads((raiz / RES / "resumo.json").read_text())
    assert resumo["rotulos"]["7.5/comparadores"] == ["HDBIF", "ArcIris", "OSIRIS"]
    assert "Síntese sobre o bloqueio 2" in rel and "A decisão registrada do E1" in rel
    assert not x07.conferir_palavras(rel)


def test_determinismo_e_amostras_da_secao_4_9(projeto):
    raiz = projeto["raiz"]
    d = json.loads((raiz / RES / "etapas" / "determinismo" / "determinismo.json").read_text())
    assert all(all(v.values()) for v in d["resultado"].values())
    p = json.loads((raiz / RES / "etapas" / "piloto" / "piloto.json").read_text())
    am, _ = x07.amostra_de_imagens(816734938, p["n_imagens_por_base"], 4, ["thousand", "lamp", "interval"])
    assert p["amostras"] == {b: [int(i) for i in v] for b, v in am.items()} and p["corte"]["cabe"]
    assert not (raiz / ART / "tmp" / "piloto" / "thousand").exists()   # saídas do piloto descartadas
