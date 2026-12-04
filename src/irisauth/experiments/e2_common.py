"""Utilidades do experimento E2: caminhos, estado de etapas retomáveis, conferências e tabelas.

O E2 grava tudo em ``<results>/e2`` (com variante do sistema A, ``<results>/e2_variantes/<variante>``):

    dados/      CSVs organizados (uma observação por linha) e amostras do bootstrap;
                por fold em ``dados/por_repeticao/fold<K>/``
    tabelas/    as mesmas tabelas em Markdown e LaTeX, com legendas em português
    figuras/    PDF + PNG
    estado/     um marcador por etapa concluída (impressão digital das entradas)
    e2_summary.json, relatorio_e2.md, ambiente.json

A repetição é o FOLD da validação cruzada por indivíduo (índice de 0 a ``n_folds - 1``). Nomes
derivados dela saem de ``irisauth.data.layout.rep_tag`` (``fold<K>``); nos rótulos de tabelas e
figuras o fold ``k`` aparece como "fold k+1" (``fold_label``). Saídas do esquema antigo
(repetições por semente, nomes ``seed<SEED>``) são recusadas por ``refuse_old_scheme``.

Cada etapa é RETOMÁVEL: ao terminar grava ``estado/<etapa>.json`` com a impressão
digital das entradas (configuração relevante + hashes dos arquivos lidos). Na
execução seguinte a etapa é pulada se a impressão digital não mudou; com ``--force``
ou com entradas diferentes ela é refeita.

Formatação numérica no padrão brasileiro (vírgula decimal) apenas nas tabelas
Markdown/LaTeX; os CSV e JSON usam ponto decimal, para leitura por programas.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from irisauth.mvp.settings import SMOKE_NOTICE, is_smoke, results_dir, work_dir

__all__ = [
    "MISSING",
    "Paths",
    "paths",
    "now_iso",
    "to_jsonable",
    "write_json",
    "read_json",
    "write_csv",
    "read_csv",
    "write_text",
    "fingerprint",
    "step_done",
    "mark_step",
    "load_step",
    "fmt_num",
    "fmt_pct",
    "fmt_pp",
    "fmt_int",
    "fmt_bool",
    "markdown_table",
    "latex_table",
    "write_table",
    "profile_banner",
    "load_average",
    "mean_std",
    "fold_label",
    "fold_ref",
    "check_folds",
    "old_scheme_outputs",
    "refuse_old_scheme",
    "check_model",
    "check_test_pairset",
]

log = logging.getLogger(__name__)

#: Texto usado quando um valor não existe ou não pôde ser calculado.
MISSING = "n/d"


# ---------------------------------------------------------------------------- caminhos
class Paths:
    """Diretórios de saída do E2 (criados sob demanda)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.data = self.root / "dados"
        self.tables = self.root / "tabelas"
        self.figures = self.root / "figuras"
        self.state = self.root / "estado"

    def ensure(self) -> "Paths":
        for directory in (self.root, self.data, self.tables, self.figures, self.state):
            directory.mkdir(parents=True, exist_ok=True)
        return self


def paths(cfg) -> Paths:
    """Diretórios de saída do E2 para o perfil (``<results>/e2``)."""
    return Paths(results_dir(cfg)).ensure()


# ---------------------------------------------------------------------------- folds
def fold_label(fold: int) -> str:
    """Rótulo de um fold em tabelas, figuras e mensagens: o fold ``k`` (arquivos) é "fold k+1" (texto)."""
    from irisauth.data import layout

    layout.rep_tag(fold)  # valida: inteiro >= 0
    return f"fold {int(fold) + 1}"


def fold_ref(fold: int) -> str:
    """Referência a um fold em mensagens de log: "fold k+1 (índice k)", sem ambiguidade com ``--folds``."""
    return f"{fold_label(fold)} (índice {int(fold)})"


def check_folds(cfg, folds: Iterable[int] | None) -> list[int]:
    """Folds a executar: os pedidos (ou ``protocol.folds``), conferidos e em ordem crescente.

    Cada valor tem de ser um índice de fold (``layout.check_fold``; uma SEMENTE como 11 é
    recusada) e estar em ``protocol.folds``: os conjuntos de pares do Thousand só existem para
    esses folds.
    """
    from irisauth.data import layout

    allowed = layout.folds(cfg)
    chosen = [layout.check_fold(cfg, f) for f in folds] if folds else list(allowed)
    unknown = sorted({f for f in chosen if f not in allowed})
    if unknown:
        raise ValueError(f"folds fora de protocol.folds ({allowed}): {unknown}")
    return sorted(dict.fromkeys(chosen))


_OLD_REP = re.compile(r"seed\d+")


def old_scheme_outputs(cfg) -> list[Path]:
    """Saídas do E2 com nome do esquema antigo (repetições por semente: ``seed<SEED>``).

    Procura nos resultados (``dados/por_repeticao/seed*``, ``dados/operacoes_seed*.csv``,
    ``estado/*_seed*.json``, ``figuras/*_seed*``) e nos artefatos (escores protegidos em
    ``<artifacts>/e2/seed*`` e repositórios temporários ``lifecycle_store_seed*``).
    """
    from irisauth.protection.settings import protected_scores_dir

    root = Path(results_dir(cfg))
    candidates: list[Path] = []
    for directory in (root / "dados" / "por_repeticao", root / "dados", root / "estado", root / "figuras",
                      protected_scores_dir(cfg, 0).parent, work_dir(cfg)):
        if directory.is_dir():
            candidates.extend(p for p in directory.iterdir() if _OLD_REP.search(p.name))
    return sorted(set(candidates))


def refuse_old_scheme(cfg) -> None:
    """Falha (``RuntimeError``) se ainda há saídas do E2 do esquema por semente, em vez de misturá-las."""
    stale = old_scheme_outputs(cfg)
    if stale:
        shown = ", ".join(str(p) for p in stale[:6]) + (" ..." if len(stale) > 6 else "")
        raise RuntimeError(
            f"há {len(stale)} saída(s) do E2 do esquema antigo (repetições por semente; a repetição agora é o fold): "
            f"{shown}. Apague-as (são regeneráveis) e execute de novo; elas não são usadas nem misturadas às "
            "saídas por fold."
        )


def check_model(cfg, fold: int) -> dict:
    """F1: o modelo do fold corresponde à configuração, à partição e aos pares atuais? Falha dura.

    Usa ``irisauth.models.train.assert_model_matches_partition`` (sem TensorFlow). Divergência ou
    metadados sem impressão digital = ``RuntimeError`` com as chaves que diferem e as saídas;
    modelo ausente = ``FileNotFoundError``. Devolve os metadados do modelo.
    """
    from irisauth.models.train import assert_model_matches_partition

    return assert_model_matches_partition(cfg, fold)


def check_test_pairset(cfg, fold: int, pairs) -> None:
    """F1, conjunto de teste: os indivíduos de ``thousand_test_fold<K>`` são exatamente os de teste da partição.

    Falha (``RuntimeError``) se os pares foram gerados com outra partição ou outro fold.
    """
    from irisauth.data import layout

    split = layout.load_split(cfg, fold)
    expected = sorted(str(s) for s in split["test_subjects"])
    found = sorted(str(s) for s in np.asarray(pairs.subjects).tolist())
    if found != expected:
        missing, extra = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
        raise RuntimeError(
            f"{getattr(pairs, 'name', 'conjunto de teste')}: os indivíduos dos pares não são os de teste do fold {fold} "
            f"na partição atual ({len(missing)} ausente(s), {len(extra)} a mais"
            + (f"; ex.: {(missing or extra)[0]}" if missing or extra else "")
            + "). Refaça os pares com python -m irisauth.data.prepare --config <yaml> --force, ou restaure a "
            "partição com que eles foram gerados."
        )


# ---------------------------------------------------------------------------- JSON / CSV
def now_iso() -> str:
    """Data e hora atuais em UTC (ISO 8601)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_jsonable(value: Any) -> Any:
    """Converte tipos do numpy, ``Path`` e valores não finitos para JSON estrito."""
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return "0x" + value.hex()
    return value


def write_text(path: Path, text: str) -> Path:
    """Grava texto de forma atômica (arquivo temporário + renomeação)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def write_json(path: Path, payload: Any) -> Path:
    """Grava JSON estrito (sem NaN/inf), indentado e em UTF-8."""
    return write_text(path, json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_json(path: Path, default: Any = None) -> Any:
    """Lê um JSON; devolve ``default`` se o arquivo não existe ou está corrompido."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _csv_value(value: Any) -> Any:
    value = to_jsonable(value)
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> Path:
    """Grava uma tabela organizada (uma observação por linha) em CSV, de forma atômica.

    ``columns`` fixa a ordem; sem ele, usa a união das chaves na ordem em que aparecem.
    Valores ausentes ficam vazios; booleanos viram 0/1.
    """
    if columns is None:
        seen: dict[str, None] = {}
        for row in rows:
            for key in row:
                seen.setdefault(str(key), None)
        columns = list(seen)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_csv_value(row.get(column)) for column in columns])
    tmp.replace(path)
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    """Lê um CSV gravado por :func:`write_csv` como lista de dicionários (valores em texto)."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------- etapas retomáveis
def fingerprint(payload: Any) -> str:
    """SHA-256 de uma estrutura serializável (ordem das chaves irrelevante)."""
    text = json.dumps(to_jsonable(payload), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _state_file(p: Paths, step: str) -> Path:
    return p.state / f"{step}.json"


def load_step(p: Paths, step: str) -> dict | None:
    """Marcador gravado por :func:`mark_step` (ou ``None``)."""
    return read_json(_state_file(p, step), None)


def step_done(p: Paths, step: str, inputs: Any, outputs: Iterable[Path] = (), force: bool = False) -> bool:
    """Indica se a etapa pode ser pulada: marcador com a mesma impressão digital e saídas presentes."""
    if force:
        return False
    state = load_step(p, step)
    if not state or state.get("fingerprint") != fingerprint(inputs):
        return False
    return all(Path(o).exists() for o in outputs)


def mark_step(p: Paths, step: str, inputs: Any, summary: Any = None, seconds: float | None = None) -> None:
    """Marca a etapa como concluída, com a impressão digital das entradas e um resumo."""
    write_json(_state_file(p, step), {
        "step": step,
        "fingerprint": fingerprint(inputs),
        "inputs": inputs,
        "summary": summary,
        "seconds": seconds,
        "load_average": load_average(),
        "finished_at": now_iso(),
    })


# ---------------------------------------------------------------------------- números
def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return not math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def fmt_num(value: Any, digits: int = 2) -> str:
    """Número com vírgula decimal (``n/d`` se ausente)."""
    if _missing(value):
        return MISSING
    return f"{float(value):.{digits}f}".replace(".", ",")


def fmt_pct(rate: Any, digits: int = 2) -> str:
    """Taxa em [0, 1] como percentual (``12,34``; sem o símbolo, que vai no cabeçalho)."""
    return MISSING if _missing(rate) else fmt_num(float(rate) * 100.0, digits)


def fmt_pp(diff: Any, digits: int = 2) -> str:
    """Diferença de taxas (fração) em pontos percentuais, com sinal."""
    if _missing(diff):
        return MISSING
    value = float(diff) * 100.0
    return ("+" if value > 0 else "") + fmt_num(value, digits)


def fmt_int(value: Any) -> str:
    """Inteiro com separador de milhar brasileiro (``1.234.567``)."""
    if _missing(value):
        return MISSING
    return f"{int(round(float(value))):,}".replace(",", ".")


def fmt_bool(value: Any) -> str:
    """Sim/não (``n/d`` se ausente)."""
    return MISSING if value is None else ("sim" if bool(value) else "não")


def mean_std(values: Iterable[Any]) -> tuple[float, float, int]:
    """Média, desvio padrão amostral (ddof=1) e contagem dos valores finitos."""
    array = np.asarray([float(v) for v in values if not _missing(v)], dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan"), 0
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else float("nan"), int(array.size)


def load_average() -> list[float] | None:
    """Carga média do sistema (1, 5 e 15 min), para registrar junto das medições de tempo."""
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except (OSError, AttributeError):
        return None


# ---------------------------------------------------------------------------- tabelas
def profile_banner(cfg) -> str | None:
    """Aviso a colocar no topo de toda saída quando o perfil não é o completo."""
    return SMOKE_NOTICE if is_smoke(cfg) else None


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], caption: str | None = None,
                   notes: Sequence[str] = ()) -> str:
    """Tabela em Markdown (GitHub), com legenda em negrito acima e notas abaixo."""
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = []
    if caption:
        lines += [f"**{caption}**", ""]
    lines.append("| " + " | ".join(cell(h) for h in headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    for note in notes:
        lines += ["", f"_{note}_"]
    return "\n".join(lines) + "\n"


_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "≤": r"$\leq$", "≥": r"$\geq$", "±": r"$\pm$", "δ": r"$\delta$", "Δ": r"$\Delta$", "↔": r"$\leftrightarrow$",
    "−": r"$-$", "×": r"$\times$", "₂": r"$_2$",
}


def latex_escape(text: Any) -> str:
    """Escapa os caracteres especiais do LaTeX (e alguns símbolos Unicode usados nas tabelas)."""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(text))


def latex_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], caption: str, label: str,
                notes: Sequence[str] = (), align: str | None = None) -> str:
    """Tabela LaTeX (ambiente ``table`` + ``booktabs``), com legenda em português e rótulo."""
    align = align or ("l" + "r" * (len(headers) - 1))
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        f"  \\caption{{{latex_escape(caption)}}}",
        f"  \\label{{{label}}}",
        f"  \\begin{{tabular}}{{{align}}}",
        r"    \toprule",
        "    " + " & ".join(latex_escape(h) for h in headers) + r" \\",
        r"    \midrule",
    ]
    for row in rows:
        lines.append("    " + " & ".join(latex_escape(v) for v in row) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}"]
    if notes:
        lines.append(r"  \par\smallskip")
    for note in notes:
        lines.append(f"  {{\\footnotesize {latex_escape(note)}\\par}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write_table(
    cfg,
    name: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    caption: str,
    notes: Sequence[str] = (),
    align: str | None = None,
) -> dict:
    """Grava ``tabelas/<name>.md`` e ``tabelas/<name>.tex`` e devolve o registro da tabela.

    Fora do perfil completo, o aviso de dados sintéticos entra na legenda e nas notas,
    para que a tabela nunca circule sem ele.
    """
    p = paths(cfg)
    banner = profile_banner(cfg)
    all_notes = list(notes) + ([banner] if banner else [])
    shown_caption = caption + (" [perfil de fumaça: dados sintéticos, não é resultado]" if banner else "")
    md = markdown_table(headers, rows, shown_caption, all_notes)
    tex = latex_table(headers, rows, shown_caption, f"tab:e2-{name.replace('_', '-')}", all_notes, align)
    write_text(p.tables / f"{name}.md", md)
    write_text(p.tables / f"{name}.tex", tex)
    return {
        "name": name,
        "caption": shown_caption,
        "markdown": str(p.tables / f"{name}.md"),
        "latex": str(p.tables / f"{name}.tex"),
        "text": md,
    }


class Stopwatch:
    """Cronômetro simples para registrar a duração das etapas."""

    def __init__(self) -> None:
        self.started = time.perf_counter()

    @property
    def seconds(self) -> float:
        return round(time.perf_counter() - self.started, 3)
