"""Base comum dos blocos da extensão experimental post hoc de 20/11/2026.

Tem a interface de ``irisauth.experiments.complementar.comum.Execucao`` (que não é alterada), com as regras
comuns do plano da extensão (``docs/registros/extensao_a1_20261120/PLANO.md``, seção 4):

* **Onde se escreve.** Só em ``<results>/<bloco>/`` (``results/a1/<bloco>/`` no perfil ``configs/a1.yaml``),
  opcionalmente numa subpasta, na pasta de artefatos que o bloco declarar, ou numa pasta de rascunho fora de
  ``results/`` e de ``artifacts/``. Nada é escrito sobre os resultados registrados.
* **De onde se roda.** No perfil completo, a saída oficial só é gravada a partir de uma cópia congelada
  (``scripts/run_frozen.sh``); o identificador da cópia vai para a procedência.
* **Rótulo.** Todo relatório, tabela e figura leva "EXTENSÃO, post hoc".
* **Procedência.** Cada entrada lida é registrada com o seu SHA-256, junto com os parâmetros do bloco e o
  hash de ``configs/extensao_a1.yaml``.
* **Controles de regressão.** O bloco reproduz números já publicados antes de gravar número novo; se um
  controle falha, a execução para, ``PROCEDENCIA.json`` fica com ``concluida: false`` e nada é dado como
  resultado.

Nada aqui calcula métrica: os blocos usam ``irisauth.metrics`` e a conferência por segundo código fica fora
do pacote.
"""
from __future__ import annotations

import argparse
import csv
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

ROTULO = "EXTENSÃO, post hoc"
ROTULO_RASCUNHO = "RASCUNHO, não é a execução oficial"
SEMENTE_BASE = 20261215
PLANO = "docs/registros/extensao_a1_20261120/PLANO.md"
ARQUIVO_PARAMETROS = "extensao_a1.yaml"


class ErroExtensao(RuntimeError):
    """Erro de uso ou de integridade de um bloco da extensão."""


class ControleDeRegressaoFalhou(ErroExtensao):
    """Um controle não passou; nenhum número novo deve ser gravado."""


class ExecucaoNaoCongelada(ErroExtensao):
    """Tentativa de gravar a saída oficial sem rodar de uma cópia congelada."""


class EspecificacaoDivergente(ErroExtensao):
    """O SHA-256 da especificação do bloco não é o fixado em ``configs/extensao_a1.yaml``."""


# ----------------------------------------------------------------------------
# Parâmetros, sementes e pequenas utilidades
# ----------------------------------------------------------------------------

def criar_parser(modulo: str, descricao: str) -> argparse.ArgumentParser:
    """Argumentos comuns: ``--config`` e ``--rascunho``."""
    parser = argparse.ArgumentParser(
        prog=f"python -m irisauth.experiments.a1.{modulo}", description=f"{descricao} [{ROTULO}]",
    )
    parser.add_argument("--config", required=True, type=Path,
                        help="arquivo YAML do perfil paralelo (configs/a1.yaml; configs/a1_smoke.yaml na fumaça)")
    parser.add_argument("--rascunho", type=Path, default=None,
                        help="pasta de rascunho (fora de results/ e de artifacts/); sem ela, a saída é a oficial e "
                             "exige cópia congelada no perfil completo")
    return parser


def arquivo_de_parametros(cfg) -> Path:
    """``extensao_a1.yaml`` ao lado do arquivo de configuração usado (o da cópia congelada, se for o caso)."""
    return Path(cfg.config_path).parent / ARQUIVO_PARAMETROS


def carregar_parametros(cfg, bloco: str) -> dict:
    """Seção ``bloco`` de ``configs/extensao_a1.yaml`` (dicionário simples)."""
    path = arquivo_de_parametros(cfg)
    if not path.is_file():
        raise ErroExtensao(f"arquivo de parâmetros não encontrado: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if bloco not in data or not isinstance(data[bloco], Mapping):
        raise ErroExtensao(f"{path}: falta a seção {bloco!r} (os parâmetros de cada bloco são fixados na especificação)")
    return dict(data[bloco])


def semente(bloco: int, *indices: int) -> np.random.SeedSequence:
    """Semente derivada da semente base do projeto: ``SeedSequence([20261215, bloco, *indices])``."""
    valores = [int(SEMENTE_BASE), int(bloco), *(int(i) for i in indices)]
    if any(v < 0 for v in valores):
        raise ErroExtensao("índices de semente têm de ser inteiros não negativos")
    return np.random.SeedSequence(valores)


def rotulo_fold(fold: int) -> str:
    """Nome do fold nos relatórios: ``Fold 1`` a ``Fold 5`` para os índices 0 a 4."""
    return f"Fold {int(fold) + 1}"


def sha256_arquivo(path: Path, bloco_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for parte in iter(lambda: f.read(bloco_bytes), b""):
            h.update(parte)
    return h.hexdigest()


def linhas_csv(path: Path) -> list[dict[str, str]]:
    """Lê um CSV como lista de dicionários (texto)."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numero(texto: Any) -> float:
    """Converte campo de CSV em número; vazio vira NaN."""
    if texto is None:
        return float("nan")
    s = str(texto).strip()
    return float(s) if s else float("nan")


def dentro(filho: Path, pai: Path) -> bool:
    try:
        Path(filho).resolve().relative_to(Path(pai).resolve())
        return True
    except ValueError:
        return False


def codigo_congelado() -> tuple[str, str] | None:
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


def conferir_especificacao(cfg, parametros: Mapping[str, Any]) -> str:
    """Confere o SHA-256 da especificação do bloco, lida da raiz do repositório, contra o fixado nos parâmetros.

    Usa ``parametros["especificacao"]`` (caminho relativo à raiz) e ``parametros["especificacao_sha256"]``.
    Campo vazio, arquivo ausente ou hash diferente: :class:`EspecificacaoDivergente`. Devolve o hash.
    """
    rel = parametros.get("especificacao")
    esperado = str(parametros.get("especificacao_sha256") or "").strip()
    if not rel or not esperado:
        raise EspecificacaoDivergente(
            "a especificação do bloco ainda não foi fixada: falta especificacao ou especificacao_sha256 em "
            f"{ARQUIVO_PARAMETROS}"
        )
    path = Path(cfg.project_root) / str(rel)
    if not path.is_file():
        raise EspecificacaoDivergente(f"especificação não encontrada: {path}")
    obtido = sha256_arquivo(path)
    if obtido != esperado:
        raise EspecificacaoDivergente(
            f"o SHA-256 de {rel} é {obtido}, e não o fixado em {ARQUIVO_PARAMETROS} ({esperado}). A especificação "
            "fixada não é editada: mudanças entram por adendo datado no plano da extensão."
        )
    return obtido


def recusar_resultados_registrados(cfg, bloco: str = "") -> None:
    """X03, AJUSTE de 21/11/2026: recusa todo perfil cujo ``paths.results`` fique em ``<raiz>/results/full``.

    Os blocos que usam esta base (X01, X02 e X03) rodam com ``configs/a1.yaml`` e gravam em ``<results>/<bloco>``;
    com ``configs/full.yaml`` gravariam em ``results/full/<bloco>``, onde nada da extensão é gravado (``PLANO.md``,
    seção 4). A recusa vem antes de criar qualquer pasta, também com ``--rascunho``, como no X03. Os blocos X04, X05,
    X07 e X09, cujo comando oficial usa ``configs/full.yaml``, não usam esta base: gravam em ``results/a1/<bloco>`` por
    classes próprias.
    """
    proibida = (Path(cfg.project_root) / "results" / "full").resolve()
    resultados = Path(cfg.paths.results).resolve()
    if resultados == proibida or proibida in resultados.parents:
        raise ErroExtensao(f"o bloco {bloco or '?'} da extensão roda com o perfil paralelo (configs/a1.yaml): "
                           f"{resultados} fica em results/full, onde nada da extensão é gravado")


# ----------------------------------------------------------------------------
# Execução: saída, procedência e controles
# ----------------------------------------------------------------------------

class Execucao:
    """Uma execução de um bloco da extensão: pasta de saída, entradas registradas, controles e procedência.

    ``bloco`` é o nome da pasta do bloco em ``<results>/`` e da seção em ``configs/extensao_a1.yaml``.
    ``subpasta`` (opcional) separa etapas dentro do bloco (``<results>/<bloco>/<subpasta>/``).
    ``dir_artefatos`` (opcional) é a pasta de artefatos novos e exclusiva do bloco, dita na especificação;
    sem ela, o bloco não grava artefato.
    """

    def __init__(self, cfg, bloco: str, parametros: Mapping[str, Any] | None = None,
                 rascunho: Path | None = None, subpasta: str | None = None,
                 dir_artefatos: Path | None = None) -> None:
        recusar_resultados_registrados(cfg, bloco)  # X03, AJUSTE de 21/11/2026: antes de criar qualquer pasta
        self.cfg = cfg
        self.bloco = str(bloco)
        self.modulo = self.bloco
        self.parametros = dict(parametros) if parametros is not None else carregar_parametros(cfg, bloco)
        self.perfil = common.profile_info(cfg)
        self.inicio = common.now_iso()
        self._t0 = time.time()
        self._entradas: dict[str, Path] = {}
        self._controles: list[dict] = []
        self._saidas: list[str] = []
        self._finalizada = False
        resultados = Path(cfg.paths.results)
        artefatos = Path(cfg.paths.artifacts)
        congelado = codigo_congelado()
        if rascunho is not None:
            base = Path(rascunho).expanduser().resolve()
            if dentro(base, resultados) or dentro(base, artefatos):
                raise ErroExtensao(
                    f"a pasta de rascunho ({base}) não pode ficar dentro de {resultados} nem de {artefatos}"
                )
            self.oficial = False
            self.dir_bloco = base / self.bloco
            self.dir_artefatos = base / self.bloco / "artefatos" if dir_artefatos is not None else None
        else:
            if self.perfil["is_result"] and congelado is None:
                raise ExecucaoNaoCongelada(
                    "a saída oficial de um bloco da extensão só é gravada a partir de uma cópia congelada: use "
                    f"scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.a1.{self.bloco} --config "
                    "configs/a1.yaml, ou passe --rascunho <pasta> para testar"
                )
            self.oficial = True
            self.dir_bloco = resultados / self.bloco
            self.dir_artefatos = Path(dir_artefatos) if dir_artefatos is not None else None
        self.dir_saida = self.dir_bloco / subpasta if subpasta else self.dir_bloco
        self.codigo_id, self.codigo_dir = congelado if congelado else (None, None)
        self.dir_saida.mkdir(parents=True, exist_ok=True)
        if self.oficial:
            common.ensure_profile_marker(self.dir_bloco, cfg)

    @classmethod
    def de_argumentos(cls, bloco: str, args: argparse.Namespace, **kwargs: Any) -> "Execucao":
        return cls(load_config(args.config), bloco, rascunho=getattr(args, "rascunho", None), **kwargs)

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
            return str(Path(p).resolve().relative_to(Path(self.cfg.project_root).resolve()))
        except ValueError:
            return str(p)

    def pares(self, nome: str) -> layout.PairSet:
        """Conjunto de pares ``nome`` (``irisauth.data.layout.load_pairs``), registrado como entrada."""
        self.entrada(layout.pairs_path(self.cfg, nome))
        return layout.load_pairs(self.cfg, nome)

    def escores_de(self, path: Path | str) -> tuple[np.ndarray, dict]:
        """Escores gravados ``(float32 como no arquivo, meta)`` de um arquivo, registrado como entrada."""
        return common.load_scores(self.entrada(path))

    def json_entrada(self, path: Path | str) -> Any:
        """Lê um JSON de entrada e o registra."""
        return json.loads(self.entrada(path).read_text(encoding="utf-8"))

    def csv_entrada(self, path: Path | str) -> list[dict[str, str]]:
        """Lê um CSV de entrada (lista de dicionários de texto) e o registra."""
        return linhas_csv(self.entrada(path))

    # -- controles ------------------------------------------------------------

    def controle(self, nome: str, obtido: Any, esperado: Any, tolerancia: float = 0.0, fonte: str = "") -> None:
        """Confere que ``obtido`` reproduz ``esperado`` (``fonte`` diz de onde vem o esperado).

        Com ``tolerancia`` = 0 exige igualdade exata; senão ``|obtido − esperado| <= tolerancia``. Dois ausentes
        (NaN ou None) contam como iguais. Texto, booleano, lista e dicionário são comparados por igualdade. Falha
        lança :class:`ControleDeRegressaoFalhou` depois de registrar o caso na procedência.
        """
        def ausente(v: Any) -> bool:
            return v is None or (isinstance(v, (float, np.floating)) and not math.isfinite(float(v)))

        if ausente(obtido) or ausente(esperado):
            ok = ausente(obtido) and ausente(esperado)
            diff = None
        elif isinstance(obtido, (str, bool, np.bool_, list, tuple, dict)) or \
                isinstance(esperado, (str, bool, np.bool_, list, tuple, dict)):
            ok = obtido == esperado
            diff = None
        else:
            diff = abs(float(obtido) - float(esperado))
            ok = diff <= float(tolerancia)
        self._controles.append({
            "nome": nome, "obtido": obtido, "esperado": esperado, "tolerancia": float(tolerancia),
            "diferenca": diff, "fonte": fonte, "ok": bool(ok),
        })
        if not ok:
            self._gravar_procedencia(concluida=False, resumo={"erro": f"controle falhou: {nome}"})
            raise ControleDeRegressaoFalhou(
                f"controle falhou: {nome}: obtido {obtido!r}, esperado {esperado!r} (tolerância {tolerancia}; "
                f"fonte: {fonte or 'n/d'}). Nenhum número novo deve ser gravado."
            )

    def nao_se_aplica(self, nome: str, motivo: str) -> None:
        """Registra na procedência um controle que não se aplica a esta execução (por exemplo, na fumaça)."""
        self._controles.append({"nome": nome, "nao_se_aplica": True, "motivo": motivo, "ok": True})

    @property
    def controles(self) -> list[dict]:
        return list(self._controles)

    # -- saídas ---------------------------------------------------------------

    def caminho(self, nome: str) -> Path:
        """Caminho de uma saída dentro da pasta desta execução (recusa sair dela)."""
        p = (self.dir_saida / nome).resolve()
        if not dentro(p, self.dir_saida):
            raise ErroExtensao(f"saída fora da pasta do bloco: {nome}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def caminho_artefato(self, nome: str) -> Path:
        """Caminho de um artefato novo do bloco (só se o bloco declarou a sua pasta de artefatos)."""
        if self.dir_artefatos is None:
            raise ErroExtensao("este bloco não declarou pasta de artefatos")
        p = (self.dir_artefatos / nome).resolve()
        if not dentro(p, self.dir_artefatos):
            raise ErroExtensao(f"artefato fora da pasta do bloco: {nome}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _anotar(self, p: Path) -> None:
        rel = str(p.relative_to(self.dir_saida.resolve())) if dentro(p, self.dir_saida) else str(p)
        if rel not in self._saidas:
            self._saidas.append(rel)

    def csv(self, nome: str, linhas: Sequence[Mapping[str, Any]], colunas: Sequence[str] | None = None) -> Path:
        p = self.caminho(nome)
        common.write_csv(p, linhas, colunas)
        self._anotar(p)
        return p

    def json(self, nome: str, payload: Any) -> Path:
        p = self.caminho(nome)
        corpo = {"rotulo": self.rotulo, "bloco": self.bloco, "plano": PLANO}
        if isinstance(payload, Mapping):
            corpo.update(payload)
        else:
            corpo["dados"] = payload
        common.write_json(p, corpo)
        self._anotar(p)
        return p

    def texto(self, nome: str, conteudo: str) -> Path:
        """Grava um arquivo de texto na pasta desta execução."""
        p = self.caminho(nome)
        common.atomic_write_text(p, conteudo)
        self._anotar(p)
        return p

    def npz(self, nome: str, **arrays: Any) -> Path:
        """Grava um NPZ comprimido na pasta desta execução."""
        p = self.caminho(nome)
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(p)
        self._anotar(p)
        return p

    def tabela_md(self, cabecalho: Sequence[str], linhas: Sequence[Sequence[Any]], legenda: str,
                  alinhamento: Sequence[str] | None = None) -> str:
        """Tabela Markdown com o rótulo na legenda (para compor o relatório)."""
        return common.markdown_table(cabecalho, linhas, caption=self.legenda(legenda), align=alinhamento)

    def relatorio(self, titulo: str, corpo_md: str, nome: str = "relatorio.md", especificacao: str | None = None) -> Path:
        """Grava o relatório do bloco, com o cabeçalho padrão de rótulo e procedência."""
        codigo = (f"cópia congelada `{Path(self.codigo_dir).name}`, CODIGO_ID `{self.codigo_id}`"
                  if self.codigo_id else "repositório de trabalho (sem cópia congelada)")
        fonte = f"`{especificacao}`" if especificacao else f"`{PLANO}`"
        linhas = [
            f"# {titulo} [{self.rotulo}]", "",
            f"> **Extensão experimental, post hoc.** Definida em {fonte} (bloco `{self.bloco}`), depois de todos os "
            "resultados do projeto já terem sido vistos. É um plano de análise fixado em cópia local com hash antes "
            "dos escores novos, sem registro externo. Não é análise confirmatória, não cria teste de hipótese e não "
            "muda nenhuma decisão registrada em `docs/protocolo.md`.",
            ">",
            f"> Código: {codigo}. Gerado em {self.inicio}. Procedência das entradas em `PROCEDENCIA.json`.",
        ]
        if self.perfil["warning"]:
            linhas += [">", f"> **{self.perfil['warning']}**"]
        if not self.oficial:
            linhas += [">", f"> **{ROTULO_RASCUNHO.upper()}.**"]
        linhas += ["", corpo_md.rstrip(), ""]
        return self.texto(nome, "\n".join(linhas))

    def figura(self, fig: Any, nome: str) -> Path:
        """Grava uma figura do matplotlib (PNG, 200 dpi). O título deve usar :meth:`legenda`."""
        p = self.caminho(nome)
        fig.savefig(p, dpi=200, bbox_inches="tight")
        self._anotar(p)
        return p

    # -- procedência ----------------------------------------------------------

    def _gravar_procedencia(self, concluida: bool, resumo: Any = None) -> Path:
        params_file = arquivo_de_parametros(self.cfg)
        payload = {
            "rotulo": self.rotulo,
            "bloco": self.bloco,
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
            "controles": self._controles,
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

    def falhar(self, motivo: str) -> Path:
        """Grava ``PROCEDENCIA.json`` com ``concluida: false`` (execução interrompida por um controle ou erro)."""
        return self._gravar_procedencia(concluida=False, resumo={"erro": motivo})

    def finalizar(self, resumo: Any = None) -> Path:
        """Grava ``PROCEDENCIA.json`` com entradas (e hashes), controles, saídas e o resumo do bloco."""
        self._finalizada = True
        return self._gravar_procedencia(concluida=True, resumo=resumo)
