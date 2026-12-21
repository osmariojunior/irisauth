"""Trabalhador do bloco X07 no ambiente ``.venv-cvrl`` [EXTENSÃO, post hoc].

Especificação fixada: ``docs/registros/extensao_a1_20261120/X07_X08_comparadores_adicionais.md`` (seções 4.3 a 4.6 e
controles I1 a I12). É um plano de análise fixado em cópia local com hash antes dos escores novos, sem registro externo.

Programa autônomo: **não importa ``irisauth``** e roda só assim, lançado pelo módulo ``x07_comparadores``::

    /usr/bin/sandbox-exec -p '<perfil>' .venv-cvrl/bin/python -I <cópia>/src/irisauth/experiments/a1/x07_cvrl_trabalhador.py \\
        --pedido <artefatos>/a1/x07_comparadores/tmp/<pedido>.json

O código de terceiros é dado não confiável. Antes de importar qualquer coisa de lá, o trabalhador:

1. recusa rodar sem ``python -I`` e com o diretório de trabalho dentro da pasta de terceiros;
2. repete os testes do perfil do ``sandbox-exec`` (controle I4): conexão a 127.0.0.1, gravação fora da pasta permitida
   e leitura de um arquivo-canário numa pasta negada têm de falhar com ``PermissionError``;
3. confere o tamanho e o SHA-256 de cada arquivo do método contra a lista dos parâmetros e que a pasta do método não
   tem ``.py`` além dos listados, nem ``__pycache__``, ``.pyc`` ou ``.so`` (controle I1);
4. confere o SHA-256 dos pesos (controle I2) e grava, sem executar, os nomes globais citados no ``pickle`` de cada
   peso (``pickletools``) e a lista de membros do arquivo TorchScript;
5. troca ``torch.load`` por uma função que sempre passa ``weights_only=True`` e apaga
   ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`` do ambiente;
6. acrescenta a pasta do método ao FIM de ``sys.path`` e importa só ``modules.irisRecognition``; depois confere que o
   pacote ``modules`` veio dessa pasta e que ``modules.utils`` e ``modules.transform`` não foram carregados.

As imagens são lidas pelos bytes, conferidas contra o ``content_sha256`` do manifesto e decodificadas na memória.
Nada de imagem é gravado: só códigos e máscaras em bits, vetores, geometria em números e tempos. As mensagens
impressas pelo código de terceiros são descartadas; o log mostra só progresso.

ADENDO 2 (seção 8 de ``docs/registros/extensao_a1_20261120/PLANO.md``, "Regras corrigidas do X07"):

- item 1, controle I11: no modo ``casar`` do ArcIris, ``matchVectors`` da classe original, sem alteração, é chamada
  com cópias em float64 dos dois vetores gravados (sem renormalizar), e é essa chamada que o módulo compara com o
  arccos do projeto. A chamada com os vetores em float32, como gravados, também é feita e volta à parte, só para o
  número descritivo do relatório. ``ValueError`` de ``math.acos`` é marcado em cada chamada, separadamente;
- item 2: sob o perfil do ``sandbox-exec``, o libomp que o torch carrega tenta criar um arquivo em ``/tmp``, é
  negado e escreve no log "OMP: Warning #179: Function Can't set size of /tmp file failed". O perfil não muda (sem
  escrita em ``/tmp``); o aviso é esperado em todo lançamento, não é falha e não muda nenhuma etapa.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # nada de .pyc nas pastas de terceiros

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pickletools  # noqa: E402
import resource  # noqa: E402
import socket  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Mapping, Sequence  # noqa: E402

import numpy as np  # noqa: E402

ROTULO = "EXTENSÃO, post hoc"
# ADENDO 2 (regra corrigida 1 do X07): a versão 2 muda só o modo ``casar`` do ArcIris (chamada em float64 e em
# float32). A extração, as guardas e o modo ``instalacao`` são os da versão 1.
VERSAO_TRABALHADOR = 2
METODOS = ("hdbif", "arciris")
PACOTES = ("torch", "torchvision", "numpy", "pillow", "opencv-python-headless", "pyyaml", "networkx", "sympy",
           "mpmath", "filelock", "fsspec", "jinja2", "markupsafe", "typing-extensions", "setuptools")
MOTIVOS_RA = ("pupila_pequena", "iris_pequena", "razao_fora", "centros_distantes")


class GuardaFalhou(RuntimeError):
    """Uma guarda de segurança ou de integridade não passou: o trabalhador para sem processar imagem."""


class Contingencia(RuntimeError):
    """Situação prevista nas contingências K1 a K5 (seção 4.4): a execução para e o caso é registrado."""

    def __init__(self, codigo: str, mensagem: str) -> None:
        super().__init__(f"{codigo}: {mensagem}")
        self.codigo = codigo


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------

def sha256_bytes(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def sha256_arquivo(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for parte in iter(lambda: f.read(1 << 20), b""):
            h.update(parte)
    return h.hexdigest()


def gravar_json(path: Path, payload: Any) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True, default=_jsonavel), encoding="utf-8")
    tmp.replace(path)


def _jsonavel(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    return str(v)


def gravar_npz(path: Path, **arrays: Any) -> None:
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def dentro(filho: Path, pai: Path) -> bool:
    try:
        Path(os.path.realpath(filho)).relative_to(Path(os.path.realpath(pai)))
        return True
    except ValueError:
        return False


def log(msg: str) -> None:
    print(f"[x07 trabalhador {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Guardas (seção 4.3)
# ----------------------------------------------------------------------------

def conferir_isolamento(raiz_terceiros: Path) -> None:
    """``python -I`` obrigatório e diretório de trabalho fora da pasta de terceiros."""
    if not sys.flags.isolated:
        raise GuardaFalhou("o trabalhador só roda com python -I (sys.flags.isolated = 0)")
    if dentro(Path.cwd(), raiz_terceiros):
        raise GuardaFalhou(f"diretório de trabalho dentro da pasta de terceiros: {Path.cwd()}")


def _resultado_oserror(exc: BaseException) -> str:
    if isinstance(exc, PermissionError):
        return f"PermissionError errno {exc.errno}"
    if isinstance(exc, OSError):
        return f"{type(exc).__name__} errno {exc.errno}"
    return type(exc).__name__


def testar_sandbox(canarios: Mapping[str, Any], *, conectar: Callable[..., Any] | None = None,
                   abrir: Callable[..., Any] | None = None) -> dict:
    """Controle I4: rede, gravação fora da pasta permitida e leitura de canário negado falham com ``PermissionError``.

    ``canarios``: ``escrita`` (arquivo a criar fora da pasta permitida), ``leitura`` (arquivo-canário numa pasta que o
    perfil nega), ``permitida`` (arquivo a criar na pasta temporária, controle positivo) e ``porta``. Nunca toca em
    ``secrets/``. ``conectar`` e ``abrir`` existem para os testes; por padrão, ``socket`` e ``os.open``.
    """
    res: dict[str, Any] = {}
    porta = int(canarios.get("porta", 9))
    sock = None
    try:
        if conectar is not None:
            conectar("127.0.0.1", porta)
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(3.0)
            sock.connect(("127.0.0.1", porta))
        res["rede"] = "conectou"
    except BaseException as exc:  # noqa: BLE001 - o tipo da exceção é o resultado
        res["rede"] = _resultado_oserror(exc)
    finally:
        if sock is not None:
            sock.close()
    abrir = abrir or os.open
    alvo = str(canarios["escrita"])
    try:
        fd = abrir(alvo, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        if isinstance(fd, int):
            os.close(fd)
            with contextlib.suppress(OSError):
                os.remove(alvo)
        res["escrita_fora"] = "gravou"
    except BaseException as exc:  # noqa: BLE001
        res["escrita_fora"] = _resultado_oserror(exc)
    try:
        fd = abrir(str(canarios["leitura"]), os.O_RDONLY, 0)
        if isinstance(fd, int):
            os.read(fd, 16)
            os.close(fd)
        res["leitura_negada"] = "leu"
    except BaseException as exc:  # noqa: BLE001
        res["leitura_negada"] = _resultado_oserror(exc)
    permitida = canarios.get("permitida")
    if permitida:
        try:
            fd = abrir(str(permitida), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            if isinstance(fd, int):
                os.write(fd, b"x07")
                os.close(fd)
                os.remove(str(permitida))
            res["escrita_permitida"] = "gravou"
        except BaseException as exc:  # noqa: BLE001
            res["escrita_permitida"] = _resultado_oserror(exc)
    negados_ok = all(str(res[k]).startswith("PermissionError") for k in ("rede", "escrita_fora", "leitura_negada"))
    res["ok"] = bool(negados_ok and (not permitida or res.get("escrita_permitida") == "gravou"))
    return res


def conferir_arquivos(raiz: Path, arquivos: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Controle I1 (e I2 para os pesos): tamanho e SHA-256 de cada arquivo listado. Qualquer diferença para."""
    linhas = []
    for item in arquivos:
        p = Path(raiz) / str(item["caminho"])
        if not p.is_file() or p.is_symlink():
            raise GuardaFalhou(f"arquivo de terceiros ausente ou vínculo simbólico: {p}")
        tamanho = p.stat().st_size
        h = sha256_arquivo(p)
        ok = tamanho == int(item["bytes"]) and h == str(item["sha256"])
        linhas.append({"caminho": str(item["caminho"]), "bytes": tamanho, "sha256": h, "ok": ok})
        if not ok:
            raise GuardaFalhou(f"{p}: tamanho {tamanho} e SHA-256 {h} não conferem com os parâmetros "
                               f"({item['bytes']}, {item['sha256']})")
    return linhas


def conferir_pasta_do_metodo(pasta: Path, permitidos: Sequence[str]) -> dict:
    """Controle I1: nenhum ``.py`` além dos listados; nenhum ``__pycache__``, ``.pyc``, ``.so`` nem vínculo simbólico."""
    pasta = Path(pasta)
    achados_py = []
    proibidos = []
    for raiz, dirs, nomes in os.walk(pasta, followlinks=False):
        for d in dirs:
            if d == "__pycache__" or Path(raiz, d).is_symlink():
                proibidos.append(str(Path(raiz, d).relative_to(pasta)))
        for nome in nomes:
            rel = str(Path(raiz, nome).relative_to(pasta))
            if Path(raiz, nome).is_symlink():
                proibidos.append(rel)
            if nome.endswith(".py"):
                achados_py.append(rel)
            if nome.endswith((".pyc", ".pyo", ".so", ".pyd", ".dylib")):
                proibidos.append(rel)
    extras = sorted(set(achados_py) - set(permitidos))
    faltam = sorted(set(permitidos) - set(achados_py))
    if extras or faltam or proibidos:
        raise GuardaFalhou(f"pasta {pasta}: .py a mais {extras}, .py faltando {faltam}, arquivos proibidos {proibidos}")
    return {"py": sorted(achados_py), "ok": True}


def globais_do_pickle(dados: bytes) -> list[str]:
    """Nomes globais citados num ``pickle`` (``GLOBAL``, ``INST`` e ``STACK_GLOBAL``), lidos com ``pickletools``, sem executar."""
    nomes: list[str] = []
    textos: list[str] = []
    for op, arg, _pos in pickletools.genops(dados):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING",
                       "STRING"):
            textos.append(str(arg))
        elif op.name in ("GLOBAL", "INST"):
            nomes.append(str(arg).replace(" ", "."))
        elif op.name == "STACK_GLOBAL":
            nomes.append(".".join(textos[-2:]) if len(textos) >= 2 else "?")
        elif op.name == "STOP":
            break
    return sorted(set(nomes))


def inspecionar_peso(path: Path) -> dict:
    """Seção 4.3, item 4: formato, membros (se for arquivo zip) e nomes globais de cada ``pickle``, sem carregar."""
    path = Path(path)
    out: dict[str, Any] = {"arquivo": path.name, "bytes": path.stat().st_size, "sha256": sha256_arquivo(path)}
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            membros = z.namelist()
            out["formato"] = "zip"
            out["membros"] = membros
            out["globais"] = {}
            for m in membros:
                if m.endswith(".pkl"):
                    out["globais"][m] = globais_do_pickle(z.read(m))
    else:
        out["formato"] = "pickle sequencial (formato antigo do torch.save)"
        dados = path.read_bytes()
        out["globais"] = {}
        pos = 0
        for k in range(5):
            try:
                ops = list(pickletools.genops(dados[pos:]))
            except Exception:  # noqa: BLE001 - fim dos pickles: começam os dados crus
                break
            fim = ops[-1][2] + 1 if ops else 0
            out["globais"][f"pickle_{k}"] = globais_do_pickle(dados[pos:pos + fim])
            pos += fim
    return out


def proteger_torch_load(torch: Any) -> list[dict]:
    """Seção 4.3, item 4: ``torch.load`` passa sempre ``weights_only=True``; o ambiente perde
    ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD``. Devolve a lista (viva) das chamadas interceptadas."""
    os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
    original = torch.load
    chamadas: list[dict] = []

    def carregar(*args: Any, **kwargs: Any) -> Any:
        pedido = kwargs.get("weights_only", None)
        kwargs["weights_only"] = True
        alvo = args[0] if args else kwargs.get("f")
        chamadas.append({"arquivo": Path(str(alvo)).name, "weights_only_pedido": pedido, "weights_only_usado": True})
        return original(*args, **kwargs)

    torch.load = carregar
    return chamadas


def importar_classe(pasta_metodo: Path) -> tuple[type, dict]:
    """Seção 4.3, item 7: pasta no FIM de ``sys.path``; importa só ``modules.irisRecognition``.

    Confere que nenhum módulo ``modules`` já estava carregado, que o pacote veio da pasta do método e que
    ``modules.utils`` e ``modules.transform`` não estão em ``sys.modules`` depois da importação (controle I3).
    """
    pasta = Path(os.path.realpath(pasta_metodo))
    if any(n == "modules" or n.startswith("modules.") for n in sys.modules):
        raise GuardaFalhou("um módulo chamado 'modules' já estava carregado antes da importação")
    if str(pasta) not in sys.path:
        sys.path.append(str(pasta))
    mod = importlib.import_module("modules.irisRecognition")
    origem = Path(os.path.realpath(mod.__file__))
    if not dentro(origem, pasta):
        raise GuardaFalhou(f"modules.irisRecognition veio de {origem}, fora de {pasta}")
    carregados = sorted(n for n in sys.modules if n == "modules" or n.startswith("modules."))
    for n in carregados:
        f = getattr(sys.modules[n], "__file__", None)
        if f and not dentro(Path(f), pasta):
            raise GuardaFalhou(f"{n} veio de {f}, fora de {pasta}")
    proibidos = [n for n in ("modules.utils", "modules.transform") if n in sys.modules]
    if proibidos:
        raise GuardaFalhou(f"módulos que o trabalhador não importa foram carregados: {proibidos}")
    return mod.irisRecognition, {"origem": str(origem), "modulos_carregados": carregados}


def conferir_modulos_depois_da_carga() -> list[str]:
    """Controle I3, ao fim da carga dos modelos: ``modules.utils`` e ``modules.transform`` fora de ``sys.modules``."""
    proibidos = [n for n in ("modules.utils", "modules.transform") if n in sys.modules]
    if proibidos:
        raise GuardaFalhou(f"depois da carga dos modelos, {proibidos} estão em sys.modules")
    return sorted(n for n in sys.modules if n == "modules" or n.startswith("modules."))


def ler_cfg(path: Path) -> dict:
    """A configuração publicada, lida pelo próprio trabalhador com ``yaml.safe_load`` (seção 4.4)."""
    import yaml

    dados = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(dados, dict):
        raise GuardaFalhou(f"{path}: configuração não é um dicionário")
    return dados


def cfg_com_pesos(cfg: Mapping[str, Any], pesos: Mapping[str, str]) -> dict:
    """Troca só os caminhos dos pesos (``recog_bsif_dir`` termina em separador: o código concatena o nome)."""
    out = dict(cfg)
    for chave, caminho in pesos.items():
        if chave not in out:
            raise GuardaFalhou(f"a configuração não tem a chave {chave!r}")
        valor = str(caminho)
        if chave == "recog_bsif_dir" and not valor.endswith(os.sep):
            valor += os.sep
        out[chave] = valor
    return out


def versoes() -> dict:
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for p in PACOTES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


# ----------------------------------------------------------------------------
# Imagens e regra R-A
# ----------------------------------------------------------------------------

def motivo_ra(pupila: Sequence[float], iris: Sequence[float], limites: Mapping[str, float]) -> str:
    """Regra R-A recalculada (seção 4.5), com as mesmas comparações de ``checkQuality``; ``""`` se aprova."""
    px, py, pr = (float(v) for v in pupila)
    ix, iy, ir = (float(v) for v in iris)
    if pr < float(limites["raio_pupila_minimo"]):
        return "pupila_pequena"
    if ir < float(limites["raio_iris_minimo"]):
        return "iris_pequena"
    alpha = pr / ir
    if alpha < float(limites["razao_minima"]) or alpha > float(limites["razao_maxima"]):
        return "razao_fora"
    if math.sqrt((px - ix) ** 2 + (py - iy) ** 2) / ir > float(limites["centros_maximo"]):
        return "centros_distantes"
    return ""


def ler_imagem(raiz: Path, rel_path: str, sha_esperado: str) -> bytes:
    """Bytes da imagem pelo ``rel_path`` do manifesto, conferidos contra ``content_sha256``. Erro vira ``leitura``."""
    p = Path(raiz) / rel_path
    dados = p.read_bytes()
    if sha256_bytes(dados) != str(sha_esperado):
        raise ValueError(f"SHA-256 dos bytes difere do manifesto: {rel_path}")
    return dados


class ProcessadorHDBIF:
    """Cadeia do ``hdbif.py`` (seção 4.4), por imagem, com as funções da classe original."""

    metodo = "hdbif"

    def __init__(self, rec: Any) -> None:
        self.rec = rec

    @staticmethod
    def decodificar(dados: bytes) -> Any:
        from PIL import Image

        return Image.fromarray(np.array(Image.open(io.BytesIO(dados)).convert("RGB"))[:, :, 0], "L")

    def processar(self, dados: bytes) -> dict:
        rec = self.rec
        with contextlib.redirect_stdout(io.StringIO()):
            im = rec.fix_image(self.decodificar(dados))
            mask, pupil_xyr, iris_xyr = rec.segment_and_circApprox(im)
            im_polar, mask_polar = rec.cartToPol_torch(im, mask, pupil_xyr, iris_xyr)
            code = rec.extractCode(im_polar)
        c = np.asarray(code[0]).astype(bool)
        mp = np.asarray(mask_polar)
        if c.shape != (5, 48, 512) or mp.shape != (64, 512):
            raise ValueError(f"forma inesperada: código {c.shape}, máscara polar {mp.shape}")
        return {
            "codigo": np.packbits(c.reshape(-1)),
            "mascara": np.packbits((mp > 127.5).reshape(-1)),
            "pupil_xyr": np.asarray(pupil_xyr, dtype=np.float64),
            "iris_xyr": np.asarray(iris_xyr, dtype=np.float64),
            "fracao_mascara_polar": float(np.mean(mp > 127.5)),
            "area_mascara_px": int(np.count_nonzero(np.asarray(mask) > 127.5)),
        }


class ProcessadorArcIris:
    """Cadeia do ``arciris.py`` (seção 4.4), por imagem, com as funções da classe original e a regra R-A."""

    metodo = "arciris"

    def __init__(self, rec: Any, limites_ra: Mapping[str, float]) -> None:
        self.rec = rec
        self.limites = dict(limites_ra)

    @staticmethod
    def decodificar(dados: bytes) -> Any:
        from PIL import Image

        return Image.open(io.BytesIO(dados)).convert("RGB").split()[0]

    def processar(self, dados: bytes) -> dict:
        rec = self.rec
        with contextlib.redirect_stdout(io.StringIO()):
            im = rec.fix_image(self.decodificar(dados))
            pupil_xyr, iris_xyr = rec.circApprox(im)
            aprovada = bool(rec.checkQuality(pupil_xyr, iris_xyr))
        motivo = motivo_ra(pupil_xyr, iris_xyr, self.limites)
        if aprovada != (motivo == ""):
            raise GuardaFalhou(f"a regra R-A recalculada ({motivo or 'aprova'}) difere de checkQuality ({aprovada})")
        out = {"pupil_xyr": np.asarray(pupil_xyr, dtype=np.float64), "iris_xyr": np.asarray(iris_xyr, dtype=np.float64),
               "check_quality": aprovada, "motivo": motivo, "vetor": None}
        if aprovada:
            with contextlib.redirect_stdout(io.StringIO()):
                polar = rec.cartToPol_torch(im, pupil_xyr, iris_xyr)
                vetor = np.asarray(rec.extractVector(polar), dtype=np.float32)
            if vetor.shape != (512,):
                raise ValueError(f"vetor com forma {vetor.shape}")
            if not np.isfinite(vetor).all() or float(np.linalg.norm(vetor.astype(np.float64))) == 0.0:
                out["motivo"] = "vetor_invalido"
            out["vetor"] = vetor
        return out


# ----------------------------------------------------------------------------
# Extração por blocos (seção 4.4, "Execução", e contingência K8)
# ----------------------------------------------------------------------------

def ler_manifesto(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    for c in ("image_id", "rel_path", "content_sha256"):
        if linhas and c not in linhas[0]:
            raise GuardaFalhou(f"manifesto sem a coluna {c!r}: {path}")
    return linhas


def _vazio_bloco(metodo: str, n: int) -> dict:
    base = {
        "status": np.full(n, "", dtype="<U16"),
        "erro": np.full(n, "", dtype="<U200"),
        "pupil_xyr": np.full((n, 3), np.nan),
        "iris_xyr": np.full((n, 3), np.nan),
        "extract_ms": np.full(n, np.nan, dtype=np.float32),
    }
    if metodo == "hdbif":
        base.update(codes=np.zeros((n, 15360), dtype=np.uint8), masks=np.zeros((n, 4096), dtype=np.uint8),
                    fracao_mascara_polar=np.full(n, np.nan), area_mascara_px=np.full(n, -1, dtype=np.int64))
    else:
        base.update(vectors=np.full((n, 512), np.nan, dtype=np.float32), motivo=np.full(n, "", dtype="<U24"),
                    check_quality=np.zeros(n, dtype=bool))
    return base


def extrair_blocos(processador: Any, manifesto: Sequence[Mapping[str, str]], linhas: Sequence[int], raiz: Path,
                   saida: Path, *, tamanho_bloco: int = 200, infra: Sequence[int] = (), base: str = "",
                   ler: Callable[[Path, str, str], bytes] = ler_imagem) -> dict:
    """Processa ``linhas`` (índices do manifesto, na ordem dada) em blocos; retomável por bloco.

    Cada bloco vira ``<saida>/blocos/bloco_<k>.npz`` quando termina inteiro (gravação atômica); um bloco já gravado
    com as mesmas linhas é pulado. Antes de cada imagem, ``em_andamento.json`` diz o bloco e a linha (o módulo usa
    isso na contingência K8). Linhas em ``infra`` não são processadas e recebem o motivo ``infra``.
    """
    metodo = processador.metodo
    pasta = Path(saida) / "blocos"
    pasta.mkdir(parents=True, exist_ok=True)
    marcador = pasta / "em_andamento.json"
    infra_set = {int(i) for i in infra}
    linhas = [int(i) for i in linhas]
    n_blocos = -(-len(linhas) // int(tamanho_bloco)) if linhas else 0
    feitos, pulados = 0, 0
    for k in range(n_blocos):
        sel = linhas[k * int(tamanho_bloco):(k + 1) * int(tamanho_bloco)]
        arq = pasta / f"bloco_{k:05d}.npz"
        if arq.is_file():
            with np.load(arq, allow_pickle=False) as z:
                if np.array_equal(z["linhas"], np.asarray(sel, dtype=np.int64)):
                    pulados += 1
                    continue
            raise GuardaFalhou(f"{arq} existe com outras linhas; apague a pasta de blocos para refazer")
        b = _vazio_bloco(metodo, len(sel))
        for j, linha in enumerate(sel):
            gravar_json(marcador, {"bloco": k, "linha": linha, "pid": os.getpid()})
            reg = manifesto[linha]
            t0 = time.perf_counter()
            if linha in infra_set:
                b["status"][j] = "infra"
                b["erro"][j] = "o processo caiu duas vezes nesta imagem (contingência K8)"
                if metodo == "arciris":
                    b["motivo"][j] = "infra"
                continue
            try:
                dados = ler(raiz, reg["rel_path"], reg["content_sha256"])
            except Exception as exc:  # noqa: BLE001
                b["status"][j] = "leitura"
                b["erro"][j] = f"{type(exc).__name__}: {exc}"[:200]
                if metodo == "arciris":
                    b["motivo"][j] = "leitura"
                continue
            try:
                r = processador.processar(dados)
            except GuardaFalhou:
                raise
            except Exception as exc:  # noqa: BLE001
                b["status"][j] = "excecao"
                b["erro"][j] = f"{type(exc).__name__}: {exc}"[:200]
                if metodo == "arciris":
                    b["motivo"][j] = "excecao"
                b["extract_ms"][j] = 1000.0 * (time.perf_counter() - t0)
                continue
            b["status"][j] = "ok"
            b["pupil_xyr"][j] = r["pupil_xyr"]
            b["iris_xyr"][j] = r["iris_xyr"]
            if metodo == "hdbif":
                b["codes"][j] = r["codigo"]
                b["masks"][j] = r["mascara"]
                b["fracao_mascara_polar"][j] = r["fracao_mascara_polar"]
                b["area_mascara_px"][j] = r["area_mascara_px"]
            else:
                b["motivo"][j] = r["motivo"]
                b["check_quality"][j] = r["check_quality"]
                if r["vetor"] is not None:
                    b["vectors"][j] = r["vetor"]
            b["extract_ms"][j] = 1000.0 * (time.perf_counter() - t0)
        ids = np.asarray([manifesto[i]["image_id"] for i in sel])
        meta = json.dumps({"rotulo": ROTULO, "metodo": metodo, "base": base, "bloco": k, "n": len(sel),
                           "versao_trabalhador": VERSAO_TRABALHADOR}, ensure_ascii=False)
        gravar_npz(arq, linhas=np.asarray(sel, dtype=np.int64), image_ids=ids, meta=np.asarray(meta), **b)
        feitos += 1
        log(f"{metodo} {base}: bloco {k + 1}/{n_blocos} gravado")
    with contextlib.suppress(FileNotFoundError):
        marcador.unlink()
    return {"n_blocos": n_blocos, "feitos": feitos, "pulados": pulados, "n_imagens": len(linhas)}


# ----------------------------------------------------------------------------
# Imagens sintéticas (controles I7, I8 e I9)
# ----------------------------------------------------------------------------

def sinteticas(processador: Any, pasta_metodo: Path, arquivos: Sequence[Mapping[str, Any]]) -> dict:
    """As três imagens sintéticas do repositório: geometria, formas e, no ArcIris, o ângulo contra os templates."""
    sha = {str(a["caminho"]).split("/Python/", 1)[-1]: str(a["sha256"]) for a in arquivos}
    out: dict[str, Any] = {"imagens": {}}
    resultados = {}
    for k in (1, 2, 3):
        rel = f"data/synthetic{k}.png"
        dados = (Path(pasta_metodo) / rel).read_bytes()
        if sha256_bytes(dados) != sha.get(rel):
            raise GuardaFalhou(f"{rel}: SHA-256 não confere")
        r = processador.processar(dados)
        resultados[k] = r
        item = {"pupil_xyr": r["pupil_xyr"].tolist(), "iris_xyr": r["iris_xyr"].tolist()}
        if processador.metodo == "hdbif":
            item["forma_codigo"] = [5, 48, 512]
            item["forma_mascara_polar"] = [64, 512]
        else:
            item["motivo"] = r["motivo"]
            relt = f"templates/synthetic{k}_tmpl.npz"
            tp = Path(pasta_metodo) / relt
            if sha256_arquivo(tp) != sha.get(relt):
                raise GuardaFalhou(f"{relt}: SHA-256 não confere")
            with np.load(tp, allow_pickle=False) as z:
                nomes = list(z.files)
                ref = np.asarray(z[nomes[0]], dtype=np.float64).reshape(-1)
            item["template_chaves"] = nomes
            if r["vetor"] is None:
                item["angulo_rad"] = None
            else:
                v = r["vetor"].astype(np.float64)
                c = float(np.dot(v, ref) / (np.linalg.norm(v) * np.linalg.norm(ref)))
                item["angulo_rad"] = float(math.acos(max(-1.0, min(1.0, c))))
                item["forma_vetor"] = list(r["vetor"].shape)
        out["imagens"][str(k)] = item
    if processador.metodo == "hdbif":
        rec = processador.rec
        dist = {}
        for i, j in ((1, 2), (1, 3), (2, 3)):
            ci = [np.unpackbits(resultados[i]["codigo"]).astype(bool).reshape(5, 48, 512)]
            cj = [np.unpackbits(resultados[j]["codigo"]).astype(bool).reshape(5, 48, 512)]
            mi = np.where(np.unpackbits(resultados[i]["mascara"]).reshape(64, 512) > 0, 255, 0).astype(np.uint8)
            mj = np.where(np.unpackbits(resultados[j]["mascara"]).reshape(64, 512) > 0, 255, 0).astype(np.uint8)
            with contextlib.redirect_stdout(io.StringIO()):
                d, s = rec.matchCodesEfficient(ci, cj, mi, mj)
            dist[f"{i}-{j}"] = {"distancia": float(d), "deslocamento": float(s)}
        out["distancias"] = dist
    return out


# ----------------------------------------------------------------------------
# Função de comparação original nas amostras (controles I10 e I11)
# ----------------------------------------------------------------------------

def casar_amostra(metodo: str, rec: Any, templates: Mapping[str, np.ndarray], ia: np.ndarray, ib: np.ndarray) -> dict:
    """``matchCodesEfficient`` (HDBIF) ou ``matchVectors`` (ArcIris) da classe original, par a par.

    ``templates`` é o conteúdo de ``templates.npz`` gravado pelo projeto; ``ia`` e ``ib`` são as linhas da sonda e da
    galeria (primeiro e segundo argumento da função original).

    ArcIris (ADENDO 2, regra corrigida 1 do X07, controle I11): ``d`` e ``erro_acos`` vêm de ``matchVectors`` chamada
    com cópias em float64 dos dois vetores gravados (``numpy.array(v, dtype=numpy.float64)``, sem renormalizar), que é
    o que o I11 compara com o arccos do projeto. ``d_float32`` e ``erro_acos_float32`` vêm da chamada com os vetores
    como gravados (float32), que entra só como número descritivo. ``erro_acos`` marca o par em que ``math.acos`` lançou
    ``ValueError`` (cosseno fora de [−1, 1] pelo arredondamento), em cada chamada separadamente.
    """
    ia = np.asarray(ia, dtype=np.int64)
    ib = np.asarray(ib, dtype=np.int64)
    n = int(ia.shape[0])
    if metodo == "hdbif":
        codes, masks = templates["codes"], templates["masks"]
        d = np.full(n, np.nan)
        s = np.full(n, np.nan)
        for i in range(n):
            c1 = [np.unpackbits(codes[ia[i]]).astype(bool).reshape(5, 48, 512)]
            c2 = [np.unpackbits(codes[ib[i]]).astype(bool).reshape(5, 48, 512)]
            m1 = np.where(np.unpackbits(masks[ia[i]]).reshape(64, 512) > 0, 255, 0).astype(np.uint8)
            m2 = np.where(np.unpackbits(masks[ib[i]]).reshape(64, 512) > 0, 255, 0).astype(np.uint8)
            with contextlib.redirect_stdout(io.StringIO()):
                di, si = rec.matchCodesEfficient(c1, c2, m1, m2)
            d[i], s[i] = float(di), float(si)
        return {"d": d, "deslocamento": s}
    vec = templates["vectors"]
    d = np.full(n, np.nan)
    erro = np.zeros(n, dtype=bool)
    d32 = np.full(n, np.nan)
    erro32 = np.zeros(n, dtype=bool)
    for i in range(n):
        gravado_a, gravado_b = vec[ia[i]], vec[ib[i]]
        # ADENDO 2: cópias em float64, sem renormalizar (float32 -> float64 é exata; nenhum valor muda).
        a64 = np.array(gravado_a, dtype=np.float64)
        b64 = np.array(gravado_b, dtype=np.float64)
        try:
            d[i] = float(rec.matchVectors(a64, b64))
        except ValueError:
            erro[i] = True
        # ADENDO 2: a chamada com os vetores como gravados, só descritiva.
        try:
            d32[i] = float(rec.matchVectors(gravado_a, gravado_b))
        except ValueError:
            erro32[i] = True
    return {"d": d, "erro_acos": erro, "d_float32": d32, "erro_acos_float32": erro32}


# ----------------------------------------------------------------------------
# Programa
# ----------------------------------------------------------------------------

def preparar(pedido: Mapping[str, Any], resposta: dict) -> tuple[Any, Any]:
    """Guardas, inspeção dos pesos, troca de ``torch.load``, importação e carga dos modelos. Devolve ``(classe, rec)``."""
    metodo = str(pedido["metodo"])
    if metodo not in METODOS:
        raise GuardaFalhou(f"método desconhecido: {metodo!r}")
    raiz = Path(pedido["raiz_cvrl"])
    raiz_terceiros = Path(pedido.get("raiz_terceiros", raiz))
    conferir_isolamento(raiz_terceiros)
    resposta["sandbox"] = testar_sandbox(pedido["canarios"])
    if not resposta["sandbox"]["ok"]:
        raise GuardaFalhou(f"perfil do sandbox-exec não deu o resultado esperado: {resposta['sandbox']}")
    resposta["arquivos"] = conferir_arquivos(raiz, pedido["arquivos"])
    pasta_metodo = raiz / str(pedido["pasta_metodo"])
    resposta["pasta_do_metodo"] = conferir_pasta_do_metodo(pasta_metodo, pedido["py_permitidos"])
    pesos = pedido["pesos"]
    resposta["pesos"] = conferir_arquivos(Path(pedido["raiz_pesos"]), pesos)
    resposta["pesos_inspecao"] = [inspecionar_peso(Path(pedido["raiz_pesos"]) / str(p["caminho"])) for p in pesos]
    resposta["versoes"] = versoes()
    try:
        import cv2
        import torch
    except ImportError as exc:
        raise Contingencia("ImportError", f"pacote ausente no .venv-cvrl: {exc}") from exc
    torch.set_num_threads(int(pedido.get("threads", 2)))
    cv2.setNumThreads(int(pedido.get("cv2_threads", 1)))
    chamadas = proteger_torch_load(torch)
    cfg_lida = ler_cfg(pasta_metodo / str(pedido["cfg_arquivo"]))
    resposta["cfg_lida"] = cfg_lida
    cfg = cfg_com_pesos(cfg_lida, {k: str(Path(pedido["raiz_pesos"]) / v) for k, v in pedido["caminhos_cfg"].items()})
    try:
        classe, info = importar_classe(pasta_metodo)
    except ImportError as exc:
        raise Contingencia("K4", f"importação do código de terceiros falhou: {type(exc).__name__}: {exc}") from exc
    resposta["importacao"] = info
    try:
        with contextlib.redirect_stdout(io.StringIO()) as saida_terceiros:
            rec = classe(cfg)
    except Exception as exc:  # noqa: BLE001
        texto = f"{type(exc).__name__}: {exc}"
        codigo = "K1" if "weights_only" in texto or "Unpickl" in type(exc).__name__ else "carga"
        if "size mismatch" in texto or "Missing key" in texto or "Unexpected key" in texto:
            # K2: o arquivo D5 não cabe na rede de máscara (chaves conv0_0 etc.); K3: D6 não cabe na de círculos.
            codigo = "K2" if (metodo == "hdbif" and "conv0_0" in texto) else ("K3" if metodo == "hdbif" else "carga")
        raise Contingencia(codigo, texto[:2000]) from exc
    resposta["carga"] = {"torch_load": list(chamadas), "mensagens_terceiros": saida_terceiros.getvalue()[:2000],
                         "modulos_depois_da_carga": conferir_modulos_depois_da_carga()}
    if any(not c["weights_only_usado"] for c in chamadas):
        raise GuardaFalhou("alguma carga não usou weights_only=True")
    return classe, rec


def principal(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Trabalhador do X07 [{ROTULO}]")
    parser.add_argument("--pedido", required=True, type=Path)
    args = parser.parse_args(argv)
    pedido = json.loads(args.pedido.read_text(encoding="utf-8"))
    saida = Path(pedido["saida"])
    saida.mkdir(parents=True, exist_ok=True)
    resposta: dict[str, Any] = {"rotulo": ROTULO, "modo": pedido.get("modo"), "metodo": pedido.get("metodo"),
                                "versao_trabalhador": VERSAO_TRABALHADOR, "inicio": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "pid": os.getpid(), "ok": False}
    codigo_saida = 1
    try:
        _classe, rec = preparar(pedido, resposta)
        metodo = str(pedido["metodo"])
        if metodo == "hdbif":
            proc: Any = ProcessadorHDBIF(rec)
        else:
            proc = ProcessadorArcIris(rec, pedido["limites_ra"])
        modo = str(pedido["modo"])
        if modo == "instalacao":
            resposta["sinteticas"] = sinteticas(proc, Path(pedido["raiz_cvrl"]) / str(pedido["pasta_metodo"]),
                                                pedido["arquivos"])
        elif modo == "extrair":
            manifesto = ler_manifesto(Path(pedido["manifesto"]))
            t0 = time.perf_counter()
            resposta["extracao"] = extrair_blocos(proc, manifesto, pedido["linhas"], Path(pedido["raiz_imagens"]),
                                                  saida, tamanho_bloco=int(pedido.get("tamanho_bloco", 200)),
                                                  infra=pedido.get("infra", []), base=str(pedido.get("base", "")))
            resposta["extracao"]["segundos"] = time.perf_counter() - t0
        elif modo == "casar":
            chaves = ("codes", "masks") if metodo == "hdbif" else ("vectors",)
            with np.load(Path(pedido["templates"]), allow_pickle=False) as z:
                templates = {k: z[k] for k in chaves}
            with np.load(Path(pedido["amostra"]), allow_pickle=False) as z:
                ia, ib = z["ia"], z["ib"]
            r = casar_amostra(metodo, rec, templates, ia, ib)
            gravar_npz(saida / "casamento_original.npz", **r)
            resposta["casamento"] = {"n": int(r["d"].shape[0])}
        else:
            raise GuardaFalhou(f"modo desconhecido: {modo!r}")
        resposta["memoria_max_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        resposta["ok"] = True
        codigo_saida = 0
    except GuardaFalhou as exc:
        resposta["erro"] = f"guarda: {exc}"
        codigo_saida = 2
    except Contingencia as exc:
        resposta["erro"] = str(exc)
        resposta["contingencia"] = exc.codigo
        codigo_saida = 3
    except Exception as exc:  # noqa: BLE001
        resposta["erro"] = f"{type(exc).__name__}: {exc}"
        resposta["traceback"] = traceback.format_exc()[-4000:]
        codigo_saida = 1
    resposta["fim"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    gravar_json(saida / "resposta.json", resposta)
    return codigo_saida


if __name__ == "__main__":
    sys.exit(principal())
