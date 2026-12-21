"""Base comum das análises complementares (post hoc).

O que este módulo impõe a todos os blocos do plano
(``docs/registros/plano_analises_complementares_20261119.md``):

* **Onde se escreve.** Só em ``<results>/complementar/<módulo>/`` e em
  ``<artifacts>/complementar/<módulo>/``, ou numa pasta de rascunho fora das duas árvores. Nenhum
  resultado confirmatório é sobrescrito.
* **De onde se roda.** No perfil completo, a saída oficial só é gravada quando o código vem de uma
  cópia congelada (``scripts/run_frozen.sh``); o identificador da cópia vai para a procedência.
* **Rótulo.** Todo relatório, tabela e figura leva "COMPLEMENTAR, post hoc".
* **Procedência.** Cada entrada lida é registrada com o seu SHA-256, junto com os parâmetros do
  bloco e o hash de ``configs/complementar.yaml``.
* **Controles de regressão.** O bloco reproduz números já publicados antes de gravar número novo;
  se um controle falha, a execução para e nada é dado como concluído.

Nada aqui calcula métrica: os blocos usam ``irisauth.metrics`` (o mesmo código das análises
registradas) e a conferência por segundo código fica fora do pacote.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common

ROTULO = "COMPLEMENTAR, post hoc"
ROTULO_RASCUNHO = "RASCUNHO, não é a execução oficial"
SEMENTE_BASE = 20261215
PLANO = "docs/registros/plano_analises_complementares_20261119.md"
ARQUIVO_PARAMETROS = "complementar.yaml"
SUBPASTA = "complementar"


class ErroComplementar(RuntimeError):
    """Erro de uso ou de integridade de uma análise complementar."""


class ControleDeRegressaoFalhou(ErroComplementar):
    """Um número já publicado não foi reproduzido; nada novo deve ser gravado."""


class ExecucaoNaoCongelada(ErroComplementar):
    """Tentativa de gravar a saída oficial sem rodar de uma cópia congelada."""


# ----------------------------------------------------------------------------
# Linha de comando, parâmetros e sementes
# ----------------------------------------------------------------------------

def criar_parser(modulo: str, descricao: str) -> argparse.ArgumentParser:
    """Argumentos comuns: ``--config``, ``--rascunho`` e ``--folds``."""
    parser = argparse.ArgumentParser(
        prog=f"python -m irisauth.experiments.complementar.{modulo}",
        description=f"{descricao} [{ROTULO}]",
    )
    parser.add_argument("--config", required=True, type=Path, help="arquivo YAML do perfil (configs/full.yaml)")
    parser.add_argument(
        "--rascunho", type=Path, default=None,
        help="pasta de rascunho (fora de results/ e de artifacts/); sem ela, a saída é a oficial e exige cópia congelada",
    )
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="índices dos folds (padrão: todos)")
    return parser


def arquivo_de_parametros(cfg) -> Path:
    """``complementar.yaml`` ao lado do arquivo de configuração usado (o da cópia congelada, se for o caso)."""
    return Path(cfg.config_path).parent / ARQUIVO_PARAMETROS


def carregar_parametros(cfg, modulo: str) -> dict:
    """Seção ``modulo`` de ``configs/complementar.yaml`` (dicionário simples)."""
    path = arquivo_de_parametros(cfg)
    if not path.is_file():
        raise ErroComplementar(f"arquivo de parâmetros não encontrado: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if modulo not in data or not isinstance(data[modulo], Mapping):
        raise ErroComplementar(f"{path}: falta a seção {modulo!r} (os parâmetros de cada bloco são fixados no plano)")
    return dict(data[modulo])


def semente(bloco: int, *indices: int) -> np.random.SeedSequence:
    """Semente derivada da semente base do projeto: ``SeedSequence([20261215, bloco, *indices])``."""
    valores = [int(SEMENTE_BASE), int(bloco), *(int(i) for i in indices)]
    if any(v < 0 for v in valores):
        raise ErroComplementar("índices de semente têm de ser inteiros não negativos")
    return np.random.SeedSequence(valores)


def gerador(bloco: int, *indices: int) -> np.random.Generator:
    """``numpy.random.Generator`` (PCG64) a partir de :func:`semente`."""
    return np.random.default_rng(semente(bloco, *indices))


def folds_pedidos(cfg, folds: Sequence[int] | None) -> list[int]:
    """Folds a processar: todos os do perfil, ou os pedidos (conferidos)."""
    todos = layout.folds(cfg)
    if not folds:
        return todos
    return [layout.check_fold(cfg, int(f)) for f in folds]


def rotulo_fold(fold: int) -> str:
    """Nome do fold nos relatórios: ``Fold 1`` a ``Fold 5`` para os índices 0 a 4."""
    return f"Fold {int(fold) + 1}"


# ----------------------------------------------------------------------------
# Execução: saída, procedência e controles
# ----------------------------------------------------------------------------

def sha256_arquivo(path: Path, bloco_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for parte in iter(lambda: f.read(bloco_bytes), b""):
            h.update(parte)
    return h.hexdigest()


def _dentro(filho: Path, pai: Path) -> bool:
    try:
        filho.resolve().relative_to(pai.resolve())
        return True
    except ValueError:
        return False


def _codigo_congelado() -> tuple[str, str] | None:
    """``(CODIGO_ID, pasta)`` se o pacote importado vem de uma cópia congelada íntegra; senão ``None``."""
    code_id = os.environ.get("IRISAUTH_CODE_ID")
    code_dir = os.environ.get("IRISAUTH_CODE_DIR")
    if not code_id or not code_dir:
        return None
    import irisauth

    pacote = Path(irisauth.__file__).resolve().parent
    copia = Path(code_dir).resolve()
    if pacote != copia / "src" / "irisauth":
        return None
    id_file = copia / "CODIGO_ID"
    if not id_file.is_file() or id_file.read_text(encoding="utf-8").strip() != code_id.strip():
        return None
    return code_id.strip(), str(copia)


class Execucao:
    """Uma execução de um bloco: pasta de saída, entradas registradas, controles e procedência.

    Uso típico::

        ex = Execucao.de_argumentos("e1_alcance", args)
        escores, meta = ex.escores(fold, "cnn", pairset)
        ex.controle("EER de A, Fold 1", obtido, esperado, tolerancia=5e-7, fonte="results/full/e1/csv/...")
        ex.csv("fnmr_fmr_baixa.csv", linhas)
        ex.relatorio("E1: alcance da conclusão", corpo_md)
        ex.finalizar(resumo)
    """

    def __init__(self, cfg, modulo: str, parametros: Mapping[str, Any] | None = None,
                 rascunho: Path | None = None) -> None:
        self.cfg = cfg
        self.modulo = str(modulo)
        self.parametros = dict(parametros) if parametros is not None else carregar_parametros(cfg, modulo)
        self.perfil = common.profile_info(cfg)
        self.inicio = common.now_iso()
        self._t0 = time.time()
        self._entradas: dict[str, Path] = {}
        self._controles: list[dict] = []
        self._saidas: list[str] = []
        self._finalizada = False
        resultados = Path(cfg.paths.results)
        artefatos = Path(cfg.paths.artifacts)
        congelado = _codigo_congelado()
        if rascunho is not None:
            base = Path(rascunho).expanduser().resolve()
            if _dentro(base, resultados) or _dentro(base, artefatos):
                raise ErroComplementar(
                    f"a pasta de rascunho ({base}) não pode ficar dentro de {resultados} nem de {artefatos}"
                )
            self.oficial = False
            self.dir_saida = base / self.modulo
            self.dir_artefatos = base / self.modulo / "artefatos"
        else:
            if self.perfil["is_result"] and congelado is None:
                raise ExecucaoNaoCongelada(
                    "a saída oficial de uma análise complementar só é gravada a partir de uma cópia congelada: "
                    "use scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.complementar."
                    f"{self.modulo} --config configs/full.yaml, ou passe --rascunho <pasta> para testar"
                )
            self.oficial = True
            self.dir_saida = resultados / SUBPASTA / self.modulo
            self.dir_artefatos = artefatos / SUBPASTA / self.modulo
        self.codigo_id, self.codigo_dir = congelado if congelado else (None, None)
        self.dir_saida.mkdir(parents=True, exist_ok=True)
        if self.oficial:
            common.ensure_profile_marker(resultados / SUBPASTA, cfg)

    # -- construção -----------------------------------------------------------

    @classmethod
    def de_argumentos(cls, modulo: str, args: argparse.Namespace) -> "Execucao":
        cfg = load_config(args.config)
        return cls(cfg, modulo, rascunho=getattr(args, "rascunho", None))

    # -- rótulos --------------------------------------------------------------

    @property
    def rotulo(self) -> str:
        """Rótulo que acompanha títulos e legendas desta execução."""
        partes = [ROTULO]
        if not self.oficial:
            partes.append(ROTULO_RASCUNHO)
        if self.perfil["figure_tag"]:
            partes.append(self.perfil["figure_tag"].strip("[]"))
        return "; ".join(partes)

    def legenda(self, texto: str) -> str:
        """``texto`` seguido do rótulo entre colchetes (para legendas de tabela e de figura)."""
        return f"{texto.rstrip()} [{self.rotulo}]"

    # -- entradas -------------------------------------------------------------

    def entrada(self, path: Path | str) -> Path:
        """Registra um arquivo de entrada (o SHA-256 é calculado ao finalizar) e devolve o caminho."""
        p = Path(path)
        if not p.is_absolute():
            p = Path(self.cfg.project_root) / p
        if not p.is_file():
            raise FileNotFoundError(f"entrada não encontrada: {p}")
        self._entradas[self._relativo(p)] = p
        return p

    def _relativo(self, p: Path) -> str:
        try:
            return str(p.resolve().relative_to(Path(self.cfg.project_root).resolve()))
        except ValueError:
            return str(p)

    def pares(self, nome: str) -> layout.PairSet:
        """Conjunto de pares ``nome`` (``irisauth.data.layout.load_pairs``), registrado como entrada."""
        self.entrada(layout.pairs_path(self.cfg, nome))
        return layout.load_pairs(self.cfg, nome)

    def escores(self, fold: int, sistema: str, pairset: str, variante: str | None = None) -> tuple[np.ndarray, dict]:
        """Escores gravados ``(float64, meta)``; ``variante`` aponta para ``e1_variantes/<variante>``."""
        if variante is None:
            path = layout.scores_path(self.cfg, fold, sistema, pairset)
        else:
            path = (Path(self.cfg.paths.artifacts) / "e1_variantes" / variante / layout.rep_tag(fold)
                    / f"scores_{sistema}_{pairset}.npz")
        self.entrada(path)
        score, meta = common.load_scores(path)
        return np.asarray(score, dtype=np.float64), meta

    def embeddings(self, fold: int, dataset: str, variante: str | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
        """Embeddings gravados ``(image_ids, matriz float64, meta)`` do fold e da base."""
        if variante is None:
            path = layout.e1_primary_dir(self.cfg, fold) / f"embeddings_{dataset}.npz"
        else:
            path = (Path(self.cfg.paths.artifacts) / "e1_variantes" / variante / layout.rep_tag(fold)
                    / f"embeddings_{dataset}.npz")
        self.entrada(path)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
            return np.asarray(data["image_ids"]), np.asarray(data["embeddings"], dtype=np.float64), meta

    def json_entrada(self, path: Path | str) -> Any:
        """Lê um JSON de entrada e o registra."""
        return json.loads(self.entrada(path).read_text(encoding="utf-8"))

    # -- controles de regressão ----------------------------------------------

    def controle(self, nome: str, obtido: Any, esperado: Any, tolerancia: float = 0.0, fonte: str = "") -> None:
        """Confere que ``obtido`` reproduz ``esperado`` (número já publicado em ``fonte``).

        Com ``tolerancia`` = 0 exige igualdade exata; senão ``|obtido − esperado| <= tolerancia``.
        Dois ausentes (NaN ou None) contam como iguais. Falha lança
        :class:`ControleDeRegressaoFalhou` depois de registrar o caso na procedência.
        """
        def ausente(v: Any) -> bool:
            return v is None or (isinstance(v, (float, np.floating)) and not math.isfinite(float(v)))

        if ausente(obtido) or ausente(esperado):
            ok = ausente(obtido) and ausente(esperado)
            diff = None
        elif isinstance(obtido, (str, bool, np.bool_)) or isinstance(esperado, (str, bool, np.bool_)):
            ok = obtido == esperado
            diff = None
        else:
            diff = abs(float(obtido) - float(esperado))
            ok = diff <= float(tolerancia)
        registro = {
            "nome": nome, "obtido": obtido, "esperado": esperado, "tolerancia": float(tolerancia),
            "diferenca": diff, "fonte": fonte, "ok": bool(ok),
        }
        self._controles.append(registro)
        if not ok:
            self._gravar_procedencia(concluida=False, resumo={"erro": f"controle de regressão falhou: {nome}"})
            raise ControleDeRegressaoFalhou(
                f"controle de regressão falhou: {nome}: obtido {obtido!r}, esperado {esperado!r} "
                f"(tolerância {tolerancia}; fonte: {fonte or 'n/d'}). Nenhum número novo deve ser gravado."
            )

    @property
    def controles(self) -> list[dict]:
        return list(self._controles)

    # -- saídas ---------------------------------------------------------------

    def caminho(self, nome: str) -> Path:
        """Caminho de uma saída dentro da pasta do bloco (recusa sair dela)."""
        p = (self.dir_saida / nome).resolve()
        if not _dentro(p, self.dir_saida):
            raise ErroComplementar(f"saída fora da pasta do bloco: {nome}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def caminho_artefato(self, nome: str) -> Path:
        """Caminho de um artefato novo (escores ou embeddings recalculados) do bloco."""
        p = (self.dir_artefatos / nome).resolve()
        if not _dentro(p, self.dir_artefatos):
            raise ErroComplementar(f"artefato fora da pasta do bloco: {nome}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _anotar(self, p: Path) -> None:
        rel = str(p.relative_to(self.dir_saida)) if _dentro(p, self.dir_saida) else str(p)
        if rel not in self._saidas:
            self._saidas.append(rel)

    def csv(self, nome: str, linhas: Sequence[Mapping[str, Any]], colunas: Sequence[str] | None = None) -> Path:
        p = self.caminho(nome)
        common.write_csv(p, linhas, colunas)
        self._anotar(p)
        return p

    def json(self, nome: str, payload: Any) -> Path:
        p = self.caminho(nome)
        corpo = {"rotulo": self.rotulo, "modulo": self.modulo, "plano": PLANO}
        if isinstance(payload, Mapping):
            corpo.update(payload)
        else:
            corpo["dados"] = payload
        common.write_json(p, corpo)
        self._anotar(p)
        return p

    def tabela_md(self, cabecalho: Sequence[str], linhas: Sequence[Sequence[Any]], legenda: str,
                  alinhamento: Sequence[str] | None = None) -> str:
        """Tabela Markdown com o rótulo na legenda (para compor o relatório)."""
        return common.markdown_table(cabecalho, linhas, caption=self.legenda(legenda), align=alinhamento)

    def relatorio(self, titulo: str, corpo_md: str, nome: str = "relatorio.md") -> Path:
        """Grava o relatório do bloco, com o cabeçalho padrão de rótulo e procedência."""
        linhas = [
            f"# {titulo} [{self.rotulo}]", "",
            f"> **Análise complementar, post hoc.** Definida em `{PLANO}` (bloco `{self.modulo}`), depois dos "
            "resultados e de prévias já vistas. Não é análise confirmatória, não cria teste de hipótese e não "
            "muda nenhuma decisão registrada em `docs/protocolo.md`.",
            ">",
            f"> Código: {('cópia congelada `' + Path(self.codigo_dir).name + '`, CODIGO_ID `' + self.codigo_id + '`') if self.codigo_id else 'repositório de trabalho (sem cópia congelada)'}. "
            f"Gerado em {self.inicio}. Procedência das entradas em `PROCEDENCIA.json`.",
        ]
        if self.perfil["warning"]:
            linhas += [">", f"> **{self.perfil['warning']}**"]
        if not self.oficial:
            linhas += [">", f"> **{ROTULO_RASCUNHO.upper()}.**"]
        linhas += ["", corpo_md.rstrip(), ""]
        p = self.caminho(nome)
        common.atomic_write_text(p, "\n".join(linhas))
        self._anotar(p)
        return p

    def figura(self, fig: Any, nome: str) -> Path:
        """Grava uma figura do matplotlib (PNG, 200 dpi) na pasta do bloco. O título deve usar :meth:`legenda`."""
        p = self.caminho(nome)
        fig.savefig(p, dpi=200, bbox_inches="tight")
        self._anotar(p)
        return p

    # -- procedência ----------------------------------------------------------

    def _gravar_procedencia(self, concluida: bool, resumo: Any = None) -> Path:
        params_file = arquivo_de_parametros(self.cfg)
        payload = {
            "rotulo": self.rotulo,
            "modulo": self.modulo,
            "plano": PLANO,
            "oficial": self.oficial,
            "concluida": bool(concluida),
            "perfil": self.perfil["profile"],
            "resultado_experimental": bool(self.perfil["is_result"] and self.oficial),
            "codigo_id": self.codigo_id,
            "codigo_dir": self._relativo(Path(self.codigo_dir)) if self.codigo_dir else None,
            "iniciada_em": self.inicio,
            "terminada_em": common.now_iso(),
            "segundos": round(time.time() - self._t0, 1),
            "parametros": self.parametros,
            "arquivo_de_parametros": self._relativo(params_file),
            "arquivo_de_parametros_sha256": sha256_arquivo(params_file) if params_file.is_file() else None,
            "entradas": {rel: sha256_arquivo(p) for rel, p in sorted(self._entradas.items())},
            "controles_de_regressao": self._controles,
            "saidas": sorted(self._saidas),
            "ambiente": {
                "python": platform.python_version(), "numpy": np.__version__, "plataforma": platform.platform(),
                "comando": " ".join(sys.argv), "carga_do_sistema": common.load_average(),
            },
            "resumo": resumo,
        }
        p = self.dir_saida / "PROCEDENCIA.json"
        common.write_json(p, payload)
        return p

    def finalizar(self, resumo: Any = None) -> Path:
        """Grava ``PROCEDENCIA.json`` com entradas (e hashes), controles, saídas e o resumo do bloco."""
        self._finalizada = True
        return self._gravar_procedencia(concluida=True, resumo=resumo)


# ----------------------------------------------------------------------------
# Pequenas utilidades compartilhadas
# ----------------------------------------------------------------------------

def linhas_csv(path: Path) -> list[dict[str, str]]:
    """Lê um CSV como lista de dicionários (texto)."""
    import csv

    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numero(texto: Any) -> float:
    """Converte campo de CSV em número; vazio vira NaN."""
    if texto is None:
        return float("nan")
    s = str(texto).strip()
    return float(s) if s else float("nan")


def sujeito_e_olho(image_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompõe ``<base>/<indivíduo>/<olho>/<arquivo>`` em três vetores: indivíduo, olho (``L``/``R``) e arquivo."""
    partes = [str(i).split("/") for i in image_ids]
    if any(len(p) != 4 for p in partes):
        raise ErroComplementar("image_id fora do formato <base>/<indivíduo>/<olho>/<arquivo>")
    return (np.asarray([p[1] for p in partes]), np.asarray([p[2] for p in partes]), np.asarray([p[3] for p in partes]))


def indice_de_quadro(image_ids: Sequence[str]) -> np.ndarray:
    """Índice do quadro (0 a 9 no CASIA-Iris-Thousand): os dois últimos dígitos do nome do arquivo."""
    _, _, arquivos = sujeito_e_olho(image_ids)
    try:
        return np.asarray([int(str(a)[-2:]) for a in arquivos], dtype=np.int64)
    except ValueError as exc:
        raise ErroComplementar("nome de arquivo sem índice de quadro nos dois últimos caracteres") from exc
