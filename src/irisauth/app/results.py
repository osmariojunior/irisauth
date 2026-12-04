"""Localiza as tabelas e figuras já geradas pelos experimentos no diretório de resultados.

A aplicação apenas LÊ o que os experimentos gravaram em ``<results>/e1``, ``<results>/e2``
e ``<results>/e3`` (tabelas em Markdown, figuras em PNG e o relatório consolidado); não
recalcula nem altera nenhum número. Se um experimento ainda não foi executado no perfil
ativo, ele simplesmente não aparece.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

__all__ = ["EXPERIMENTS", "ResultItem", "ExperimentResults", "discover_results", "humanize"]

#: Experimentos do roteiro, na ordem de apresentação: (subdiretório, título).
EXPERIMENTS: tuple[tuple[str, str], ...] = (
    ("e1", "E1: verificação em conjunto aberto (CNN sem segmentação × open-iris)"),
    ("e2", "E2: template cancelável e MVP em blockchain"),
    ("e3", "E3 (opcional): íris sintéticas como ataque"),
)

#: Subdiretórios onde os experimentos gravam tabelas e figuras.
_TABLE_DIRS = ("tabelas",)
_FIGURE_DIRS = ("figuras", "fig")

#: Palavras dos nomes de arquivo que ganham acento ou grafia própria no rótulo.
_WORDS = {
    "nao": "não", "inferioridade": "inferioridade", "latencia": "latência", "desvinculacao": "desvinculação",
    "hipotese": "hipótese", "vazao": "vazão", "gas": "gás", "extracao": "extração", "transacoes": "transações",
    "det": "DET", "cnn": "CNN", "openiris": "open-iris", "alt": "(política alternativa)", "metricas": "métricas",
    "relatorio": "relatório", "repeticao": "repetição", "sensores": "sensores", "eer": "EER",
}
_PREFIXES = ("tab_e1_", "tab_e2_", "tab_e3_", "fig_e1_", "fig_e2_", "fig_e3_", "e1_", "e2_", "e3_", "tab_", "fig_")


@dataclass(frozen=True)
class ResultItem:
    """Um arquivo de resultado (tabela ou figura) com o rótulo mostrado na interface."""

    label: str
    path: Path


@dataclass(frozen=True)
class ExperimentResults:
    """Resultados encontrados de um experimento.

    Attributes:
        key: ``"e1"``, ``"e2"`` ou ``"e3"``.
        title: título do experimento.
        directory: ``<results>/<key>``.
        tables: tabelas em Markdown.
        figures: figuras em PNG.
        report: relatório consolidado em Markdown, se existir.
        updated_at: data da modificação mais recente entre os arquivos encontrados.
    """

    key: str
    title: str
    directory: Path
    tables: list[ResultItem] = field(default_factory=list)
    figures: list[ResultItem] = field(default_factory=list)
    report: Path | None = None
    updated_at: str = ""

    @property
    def empty(self) -> bool:
        return not self.tables and not self.figures and self.report is None


def humanize(stem: str) -> str:
    """Rótulo legível a partir do nome de um arquivo (``tab_e1_nao_inferioridade`` -> ``Não inferioridade``)."""
    name = stem
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    words = []
    for word in name.split("_"):
        if not word:
            continue
        if word.startswith("fold") and word[4:].isdigit():
            # Índice 0..n_folds-1 nos arquivos; "fold k" com k de 1 a n_folds no texto.
            words.append(f"(fold {int(word[4:]) + 1})")
        else:
            words.append(_WORDS.get(word, word))
    label = " ".join(words) or stem
    return label[0].upper() + label[1:]


def _files(directory: Path, subdirs: tuple[str, ...], suffix: str) -> list[Path]:
    found: list[Path] = []
    for sub in subdirs:
        folder = directory / sub
        if folder.is_dir():
            found.extend(sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == suffix))
    return found


def discover_results(results_dir: str | os.PathLike) -> list[ExperimentResults]:
    """Lista, por experimento, as tabelas, as figuras e o relatório existentes em ``results_dir``.

    Experimentos sem nenhum arquivo são omitidos. Nada é criado nem modificado.
    """
    root = Path(results_dir)
    found: list[ExperimentResults] = []
    for key, title in EXPERIMENTS:
        directory = root / key
        if not directory.is_dir():
            continue
        tables = _files(directory, _TABLE_DIRS, ".md")
        figures = _files(directory, _FIGURE_DIRS, ".png")
        report: Path | None = None
        for candidate in sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".md"):
            if "relatorio" in candidate.stem.lower():
                report = candidate
            else:
                tables.append(candidate)  # ex.: e3_tabelas.md fica na raiz do experimento
        items = ExperimentResults(
            key=key,
            title=title,
            directory=directory,
            tables=[ResultItem(humanize(p.stem), p) for p in tables],
            figures=[ResultItem(humanize(p.stem), p) for p in figures],
            report=report,
        )
        if items.empty:
            continue
        newest = max(p.stat().st_mtime for p in [*tables, *figures, *([report] if report else [])])
        stamp = datetime.fromtimestamp(newest).strftime("%d/%m/%Y %H:%M")
        found.append(ExperimentResults(key, title, directory, items.tables, items.figures, report, stamp))
    return found
