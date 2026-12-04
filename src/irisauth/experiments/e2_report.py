"""Relatório do experimento E2: tabelas, figuras-resumo, metas e ``e2_summary.json``.

Lê as saídas das etapas já executadas (``dados/``) e produz, em ``<results>/e2``:

* CSVs organizados que juntam os folds (``dados/*.csv``; coluna ``fold`` com o índice 0..n_folds-1);
* tabelas em Markdown e LaTeX com legendas em português (``tabelas/``);
* figuras-resumo: varredura do número de bits e decomposição da latência (``figuras/``);
* a comparação MEDIDO x META das métricas descritivas (``e2.targets``; metas PROPOSTAS,
  a confirmar);
* ``e2_summary.json`` (tudo em formato legível por programa), ``relatorio_e2.md``
  (todas as tabelas em um arquivo) e ``ambiente.json`` (hardware e versões).

Numeração dos folds (convenção única): no texto e nas tabelas, folds 1 a ``n_folds``; nos nomes
de arquivo e na coluna ``fold`` dos CSV, o índice 0 a ``n_folds - 1`` (fold 1 = ``fold0``). Toda
tabela por fold traz essa nota. Os folds compartilham indivíduos de treino (não são réplicas
independentes): média e desvio padrão entre folds são descritivos.

Leitura da hipótese principal (``hypothesis_reading``; protocolo, seções 10.3 e 15, item 6): a
análise PRIMÁRIA é por fold, no cenário de token comprometido; o agregado entre folds é
COMPLEMENTAR (mesmo cálculo do E1, sem o papel de decisão que ele tem no E1). O protocolo não
fixou regra para combinar as decisões por fold: o relatório conta os folds com não inferioridade e
classifica o resultado (todos, nenhum ou misto) sem criar regra. O intervalo FVC da EER aparece ao
lado de cada decisão por fold (o escore protegido é discreto). O cenário de token secreto é o
desempenho de dois fatores (token e íris), descritivo, e nunca é apresentado como superioridade.
Nada aqui recalcula métricas: tudo é lido das saídas das etapas.

Etapas ainda não executadas aparecem como pendentes no relatório; nada é inventado.
Fora do perfil completo, todo arquivo traz o aviso de que os números são apenas
verificação do encanamento (dados sintéticos).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.experiments import e2_common as common
from irisauth.experiments import e2_lifecycle as lifecycle
from irisauth.experiments import e2_performance as perf
from irisauth.experiments import e2_throughput as throughput
from irisauth.experiments import e2_unlinkability as unlink
from irisauth.experiments.common import project_path
from irisauth.experiments.e2_common import fmt_bool, fmt_int, fmt_num, fmt_pct, fmt_pp
from irisauth.mvp.settings import e2_settings

__all__ = ["FOLD_NOTE", "evaluate_targets", "hypothesis_reading", "build", "plot_bits_sweep",
           "plot_latency_stages"]

log = logging.getLogger(__name__)

# Alcance do nó Hardhat local (parecer final de 18/11/2026, seção 3.6): os tempos em automine são o melhor caso.
# Ressalva do gás (revisão de 19/11/2026, BC-7): o gás medido só vale para outra rede EVM com a mesma tabela de custos
# das instruções, isto é, o mesmo fork da EVM; o nó local usa o fork osaka (blockchain/hardhat.config.ts).
GAS_SCHEDULE_CAVEAT = ", apenas sob a mesma tabela de gás (mesmo fork da EVM; aqui, osaka)"
# Quem assina (revisão de 19/11/2026, BC-9): o cliente envia eth_sendTransaction e o nó assina com as contas
# desbloqueadas (irisauth.chain.client).
THROUGHPUT_SIGNING_NOTE = (
    "A vazão medida é a do cliente Python e do simulador: quem assina as transações é o nó (contas desbloqueadas), "
    "e não o cliente."
)
AUTOMINE_SCOPE_NOTE = (
    "Nó Hardhat local de processo único, em automine (um bloco por transação): os tempos de cadeia são um limite "
    "inferior (melhor caso), sem consenso, sem rede e sem intervalo de bloco, e não estimam uma rede permissionada "
    "ou pública; só o gás é transferível para outra rede EVM" + GAS_SCHEDULE_CAVEAT + "."
)
THROUGHPUT_SCOPE_NOTE = (
    "Nó de processo único, sem consenso e sem rede: nas linhas em automine, os tempos são um limite inferior (melhor "
    "caso), sem intervalo de bloco; nenhum valor estima uma rede permissionada ou pública, e só o gás é transferível "
    "para outra rede EVM" + GAS_SCHEDULE_CAVEAT + ". " + THROUGHPUT_SIGNING_NOTE
)
TARGETS_CHAIN_NOTE = (
    "As linhas de latência e de vazão vêm do nó Hardhat local em automine: são um limite inferior (melhor caso), "
    "sem consenso, sem rede e sem intervalo de bloco, e não estimam uma rede permissionada ou pública; só o gás é "
    "transferível para outra rede EVM" + GAS_SCHEDULE_CAVEAT + "."
)
# Desvinculação (revisão de 19/11/2026, COD-1, BC-3 e PT-11): alcance da medida.
UNLINKABILITY_SCOPE_NOTE = (
    "Alcance: D↔sys mede se templates emitidos com tokens diferentes podem ser ligados por quem não conhece os "
    "tokens (comparação de Hamming entre os templates). Não cobre o adversário que conhece os tokens, nem os "
    "metadados da cadeia: no registro, o userId é o mesmo em todo o ciclo e o evento Reissued publica o hash antigo "
    "ao lado do novo, de modo que as versões do template de um usuário ficam ligadas na cadeia por construção."
)
# Renovabilidade (revisão de 19/11/2026, EST-11): decisões que só dependem do contrato.
CONTRACT_ONLY_RATES = ("revoked_rejected_rate", "contract_rejects_stale_rate")
DETERMINISTIC_LABEL = " [determinístico]"
DETERMINISTIC_NOTE = (
    "Linhas marcadas [determinístico] (passos 5, 6 e 10 do ciclo de vida: template revogado rejeitado e hash "
    "antigo com matched = true rejeitado): a decisão final é calculada pelo contrato a partir do estado do registro, "
    "sem componente aleatório, e se lê como 'k de k conformes'. A coluna do intervalo de Wilson é mantida nessas "
    "linhas porque o protocolo (seção 10.5) a prevê, mas ali ela não descreve incerteza de amostragem."
)
#: Fração do teto pelo gás abaixo da qual a vazão por intervalo é dita limitada pelo envio, e não pelo gás.
GAS_CAP_BOUND_FRACTION = 0.8

#: Nota de numeração dos folds, repetida em toda tabela por fold.
FOLD_NOTE = ("Numeração dos folds: fold k no texto e nas tabelas (k = 1, 2, ...) corresponde ao índice k − 1 nos "
             "nomes de arquivo e na coluna 'fold' dos CSV (fold 1 = fold0).")

#: Papéis das linhas da tabela da hipótese.
ROLE_PRIMARY = "primária (por fold)"
ROLE_COMPLEMENTARY = "complementar (agregado)"
ROLE_DESCRIPTIVE = "descritiva (dois fatores)"

_STAGE_LABELS = (
    ("stage_preprocess_ms", "Pré-processamento"),
    ("stage_embedding_ms", "Embedding (CNN)"),
    ("stage_biohash_ms", "BioHash"),
    ("stage_store_ms", "Cifragem/repositório"),
    ("stage_chain_ms", "Cadeia"),
    ("stage_other_ms", "Outros"),
)


# ---------------------------------------------------------------------------- metas
def _check(identifier: str, description: str, measured: Any, comparator: str, target: Any, unit: str) -> dict:
    met = None
    if measured is not None and target is not None and np.isfinite(float(measured)):
        met = bool(float(measured) <= float(target)) if comparator == "<=" else bool(float(measured) >= float(target))
    return {"id": identifier, "description": description, "measured": measured, "comparator": comparator,
            "target": target, "unit": unit, "met": met}


def evaluate_targets(targets: Mapping[str, Any], measured: Mapping[str, Any]) -> list[dict]:
    """Compara as métricas descritivas medidas com as metas de ``e2.targets``.

    Args:
        targets: seção ``e2.targets`` (metas PROPOSTAS).
        measured: valores medidos; chaves usadas: ``d_sys_max`` (maior D↔sys entre os folds),
            ``rates`` (saída de ``renewability_rates``), ``latency`` (linhas de ``latency_rows``),
            ``gas`` (linhas de ``gas_rows``) e ``throughput`` (linhas de ``summarize``).

    Returns:
        lista de verificações ``{id, description, measured, comparator, target, unit, met}``;
        ``met`` é ``None`` quando a métrica ainda não foi medida.
    """
    checks = [_check(
        "d_sys", "Desvinculação D↔sys (maior valor entre os folds)",
        measured.get("d_sys_max"), "<=", targets.get("d_sys_max"), "",
    )]
    rates = measured.get("rates") or {}
    for key, name, description in (
        ("revoked_rejected_rate_min", "revoked_rejected_rate", "Template revogado rejeitado"),
        ("contract_rejects_stale_rate_min", "contract_rejects_stale_rate",
         "Hash antigo rejeitado pelo contrato (matched = true)"),
        ("old_token_rejected_rate_min", "old_token_rejected_rate", "Token antigo rejeitado após a reemissão"),
        ("reissued_accept_rate_min", "reissued_accept_rate", "Novo template aceito após a reemissão"),
    ):
        value = rates.get(name, {}).get("rate")
        checks.append(_check(name, description, None if value is None else 100.0 * value, ">=",
                             None if targets.get(key) is None else 100.0 * float(targets[key]), "%"))
    latency = {row["group"]: row for row in (measured.get("latency") or [])}
    for key, group, column, description in (
        ("verify_median_ms_max", "verify", "median_ms", "Verificação ponta a ponta, mediana"),
        ("verify_p95_ms_max", "verify", "p95_ms", "Verificação ponta a ponta, percentil 95"),
        ("enroll_p95_ms_max", "enroll", "p95_ms", "Cadastro ponta a ponta, percentil 95"),
    ):
        checks.append(_check(f"latency_{group}_{column}", description, latency.get(group, {}).get(column),
                             "<=", targets.get(key), "ms"))
    gas = {row["contract_function"]: row for row in (measured.get("gas") or []) if row["gas_variant"] == "todas"}
    for function, limit in (targets.get("gas_max") or {}).items():
        checks.append(_check(f"gas_{function}", f"Gás máximo de {function}", gas.get(function, {}).get("max"),
                             "<=", limit, "gás"))
    sequential = [row for row in (measured.get("throughput") or [])
                  if row["mining"] == "auto" and row["sending"] == "sequential" and row["operation"] == "logVerification"]
    checks.append(_check(
        "throughput_sequential", "Vazão sequencial de logVerification em automine (média)",
        sequential[0]["tps_mean"] if sequential else None, ">=", targets.get("throughput_sequential_tps_min"), "tx/s",
    ))
    return checks


# ---------------------------------------------------------------------------- figuras-resumo
def _figure(figsize: tuple[float, float]):
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from irisauth.metrics import plots

    rc = dict(getattr(plots, "_RC", {}))
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=figsize, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
    return fig, ax, rc


def plot_bits_sweep(sweep: Sequence[Mapping[str, Any]], unprotected_eer: float | None, path: Path,
                    title: str | None = None) -> list[Path]:
    """EER (%) em função do número de bits, nos dois cenários, com o sistema não protegido como referência.

    ``sweep``: linhas com ``n_bits``, ``system``, ``eer_mean`` e ``eer_std`` (frações). Barras de erro =
    desvio padrão entre folds. Um único eixo vertical; séries distinguidas por cor, traço e marcador.
    """
    import matplotlib

    from irisauth.metrics import plots

    fig, ax, rc = _figure((5.4, 3.9))
    styles = {perf.UNPROTECTED: plots.SERIES_STYLES[0], perf.SECRET: plots.SERIES_STYLES[1],
              perf.STOLEN: plots.SERIES_STYLES[2]}
    with matplotlib.rc_context(rc):
        if unprotected_eer is not None and np.isfinite(unprotected_eer):
            style = styles[perf.UNPROTECTED]
            ax.axhline(100.0 * unprotected_eer, color=style["color"], linestyle=style["linestyle"], linewidth=1.5,
                       label=perf.SYSTEM_LABELS[perf.UNPROTECTED], zorder=2)
        for system in (perf.SECRET, perf.STOLEN):
            rows = sorted((r for r in sweep if r["system"] == system), key=lambda r: int(r["n_bits"]))
            if not rows:
                continue
            x = np.asarray([int(r["n_bits"]) for r in rows], dtype=float)
            y = np.asarray([np.nan if r["eer_mean"] is None else 100.0 * float(r["eer_mean"]) for r in rows])
            err = np.asarray([0.0 if r.get("eer_std") is None else 100.0 * float(r["eer_std"]) for r in rows])
            style = styles[system]
            ax.errorbar(x, y, yerr=err, color=style["color"], linestyle=style["linestyle"], marker=style["marker"],
                        markersize=5, linewidth=1.5, capsize=3, elinewidth=0.8, label=perf.SYSTEM_LABELS[system],
                        zorder=3)
        ticks = sorted({int(r["n_bits"]) for r in sweep})
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Número de bits do template")
        ax.set_ylabel("EER (%)")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        if title:
            ax.set_title(title)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=1, frameon=False)
    return plots.save_figure(fig, path)


def plot_latency_stages(rows: Sequence[Mapping[str, Any]], path: Path, title: str | None = None) -> list[Path]:
    """Decomposição da latência média por etapa (ms), uma barra horizontal por operação do serviço."""
    import matplotlib

    from irisauth.metrics import plots

    hatches = ("", "////", "....", "\\\\\\\\", "xx", "--")
    fig, ax, rc = _figure((6.2, 0.55 * max(len(rows), 1) + 2.0))
    with matplotlib.rc_context(rc):
        labels = [str(r["label"]) for r in rows]
        positions = np.arange(len(rows))[::-1]
        left = np.zeros(len(rows))
        for index, (key, label) in enumerate(_STAGE_LABELS):
            values = np.asarray([float(r.get(key) or 0.0) for r in rows])
            style = plots.SERIES_STYLES[index % len(plots.SERIES_STYLES)]
            ax.barh(positions, values, left=left, height=0.55, color=style["color"], edgecolor="white",
                    linewidth=1.0, hatch=hatches[index], label=label, zorder=3)
            left += values
        for position, total in zip(positions, left):
            ax.text(total, position, " " + fmt_num(total, 1), va="center", ha="left", fontsize=8, color="#111111")
        ax.set_yticks(positions, labels)
        ax.set_xlabel("Tempo médio por operação (ms)")
        ax.set_xlim(0, float(left.max()) * 1.15 if len(rows) and left.max() > 0 else 1.0)
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
        if title:
            ax.set_title(title)
        handles, names = ax.get_legend_handles_labels()
        fig.legend(handles, names, loc="outside lower center", ncols=3, frameon=False)
    return plots.save_figure(fig, path)


# ---------------------------------------------------------------------------- montagem
def _load_folds(cfg, folds: Sequence[int], filename: str) -> dict[int, dict]:
    out = {}
    for fold in folds:
        data = common.read_json(perf.fold_dir(cfg, fold) / filename)
        if data is not None:
            out[int(fold)] = data
    return out


def _mean_std_text(values: Sequence[Any], formatter=fmt_pct) -> str:
    mean, std, n = common.mean_std(values)
    if n == 0:
        return common.MISSING
    return f"{formatter(mean)} ± {formatter(std)}" if n > 1 else formatter(mean)


def _fvc_text(metrics: Mapping[str, Any] | None) -> str:
    """Intervalo FVC ``[EER_low; EER_high]`` (%) de uma linha de métricas; ``n/d`` se ausente."""
    if not metrics or metrics.get("eer_low") is None or metrics.get("eer_high") is None:
        return common.MISSING
    return f"[{fmt_pct(metrics['eer_low'])}; {fmt_pct(metrics['eer_high'])}]"


def _on_margin(ci_high: Any, delta_pp: float) -> bool:
    """O limite superior do IC (fração) coincide com δ₂ quando arredondado a duas casas em pp?"""
    if ci_high is None or not np.isfinite(float(ci_high)):
        return False
    return round(100.0 * float(ci_high), 2) == round(float(delta_pp), 2)


def _pp_list(values: Sequence[float]) -> str:
    return ", ".join(fmt_pp(v) for v in values)


def _join_labels(folds: Sequence[int]) -> str:
    labels = [common.fold_label(f) for f in folds]
    if len(labels) <= 1:
        return "".join(labels)
    return ", ".join(labels[:-1]) + " e " + labels[-1]


def hypothesis_reading(per_fold: Mapping[int, Mapping[str, Any]], aggregate: Mapping[str, Any] | None,
                       delta_pp: float, n_bits: int) -> dict:
    """Leitura da hipótese principal do E2 a partir das saídas já gravadas (nada é recalculado).

    Análise PRIMÁRIA: por fold, cenário de token comprometido (protocolo, seção 10.3, e seção 15,
    item 6). O protocolo não fixou regra para combinar as decisões por fold; a leitura conta os folds
    com não inferioridade e classifica o resultado em ``todos``, ``nenhum`` ou ``misto``, sem decidir
    por uma regra criada depois. Um fold está "sobre a margem" quando o limite superior do IC,
    arredondado a duas casas em pp, coincide com δ₂. O agregado entre folds entra como análise
    COMPLEMENTAR; o cenário de token secreto, como desempenho de dois fatores (descritivo).

    Args:
        per_fold: ``{fold: desempenho.json}`` (chaves ``metrics``, ``bootstrap`` e ``decision``).
        aggregate: conteúdo de ``desempenho_agregado.json`` ou ``None``.
        delta_pp: margem δ₂ em pontos percentuais.
        n_bits: número de bits do template (passo do escore protegido = 1/n_bits).

    Returns:
        ``{"primary": {...}, "complementary": {...}, "secret": {...}, "paragraphs": [texto, ...]}``.
    """
    folds = sorted(int(f) for f in per_fold)
    stolen = {f: per_fold[f]["decision"][perf.STOLEN] for f in folds}
    diffs = {f: per_fold[f]["bootstrap"][perf.STOLEN]["diff"]["eer"] for f in folds}
    non_inferior = [f for f in folds if stolen[f].get("non_inferior")]
    others = [f for f in folds if f not in non_inferior]
    margin = [f for f in folds if _on_margin(diffs[f].get("ci_high"), delta_pp)]
    below = [f for f in folds if diffs[f].get("estimate") is not None and 100.0 * float(diffs[f]["estimate"]) < delta_pp]
    n = len(folds)
    k = len(non_inferior)
    classification = "nenhum" if k == 0 else ("todos" if k == n else "misto")
    fvc_width = {f: (None if per_fold[f]["metrics"][perf.STOLEN].get("eer_high") is None else
                     float(per_fold[f]["metrics"][perf.STOLEN]["eer_high"])
                     - float(per_fold[f]["metrics"][perf.STOLEN]["eer_low"])) for f in folds}
    primary = {
        "scope": "por fold, token comprometido",
        "n_folds": n,
        "folds": folds,
        "non_inferior_folds": non_inferior,
        "n_non_inferior": k,
        "on_margin_folds": margin,
        "point_estimate_below_delta_folds": below,
        "ci_high_pp": {str(f): None if diffs[f].get("ci_high") is None else 100.0 * float(diffs[f]["ci_high"])
                       for f in folds},
        "fvc_width_pp": {str(f): None if w is None else 100.0 * w for f, w in fvc_width.items()},
        "combination_rule": None,
        "classification": classification,
    }
    paragraphs: list[str] = []
    estimates = [float(diffs[f]["estimate"]) for f in folds]
    if n:
        text = (f"Análise primária (por fold; protocolo, seção 10.3, e seção 15, item 6), cenário de token "
                f"comprometido: a estimativa pontual de ΔEER ficou abaixo de δ₂ = {fmt_num(delta_pp, 0)} pp em "
                f"{len(below)} de {n} folds (de {fmt_pp(min(estimates))} a {fmt_pp(max(estimates))} pp). A não "
                f"inferioridade (limite superior do IC abaixo de δ₂) foi demonstrada em {k} de {n} folds")
        text += f" ({_join_labels(non_inferior)})." if non_inferior else "."
        if others:
            highs = [100.0 * float(diffs[f]["ci_high"]) for f in others if diffs[f].get("ci_high") is not None]
            if highs:
                text += (f" Nos demais ({_join_labels(others)}), o limite superior do IC ficou entre "
                         f"{fmt_num(min(highs), 3)} e {fmt_num(max(highs), 3)} pp.")
        if margin:
            text += (f" No {_join_labels(margin)}, o limite superior "
                     + ("" if len(margin) == 1 else "(respectivamente ")
                     + ", ".join(fmt_num(100.0 * float(diffs[f]['ci_high']), 3) for f in margin)
                     + ("" if len(margin) == 1 else ")")
                     + " pp está praticamente sobre a margem: a contagem de folds depende do ruído de Monte Carlo do "
                       "bootstrap e da convenção de EER, e não deve ser lida de forma forte.")
        paragraphs.append(text)
        rule = ("O protocolo não fixou previamente uma regra para combinar as decisões por fold (todas, maioria "
                "etc.). ")
        if classification == "misto":
            rule += (f"O resultado é, por isso, relatado como misto ({k} de {n} folds), e a ausência dessa regra é "
                     "declarada como limitação; qualquer regra adotada agora seria post hoc e teria de ser declarada "
                     "como desvio do protocolo.")
        elif classification == "todos":
            rule += f"Como a não inferioridade foi demonstrada em todos os {n} folds, a falta da regra não muda a leitura."
        else:
            rule += "Como a não inferioridade não foi demonstrada em nenhum fold, a falta da regra não muda a leitura."
        paragraphs.append(rule)
        widths = [100.0 * w for w in fvc_width.values() if w is not None]
        if widths:
            paragraphs.append(
                f"Discretização: o escore protegido varia em passos de 1/{int(n_bits)}, e a EER é interpolada entre "
                "pontos de operação vizinhos (convenção da seção 8.1). O intervalo FVC [EER_low; EER_high] da EER "
                f"com token comprometido tem de {fmt_num(min(widths), 2)} a {fmt_num(max(widths), 2)} pp de largura "
                "entre os folds (coluna ao lado da decisão, na tabela da hipótese), o que pesa na leitura dos folds "
                "próximos da margem.")
    complementary: dict[str, Any] = {}
    entries = (aggregate or {}).get("aggregate", {}).get(perf.STOLEN, {}) if aggregate else {}
    if entries:
        parts = []
        for mode, label in (("independent", "independente, estratificado por fold"), ("joint", "conjunto")):
            entry = entries.get(mode)
            if not entry:
                continue
            diff = entry["diff"]["eer"]
            complementary[mode] = {"estimate_pp": 100.0 * float(diff["estimate"]),
                                   "ci_low_pp": 100.0 * float(diff["ci_low"]),
                                   "ci_high_pp": 100.0 * float(diff["ci_high"])}
            parts.append(f"[{fmt_pp(diff['ci_low'])}; {fmt_pp(diff['ci_high'])}] pp ({label})")
        first = entries.get("independent") or next(iter(entries.values()))
        paragraphs.append(
            f"Análise complementar (agregado entre folds): ΔEER médio de {fmt_pp(first['diff']['eer']['estimate'])} pp, "
            f"IC de 95% {' e '.join(parts)}. O agregado é a média das diferenças com bootstrap estratificado por fold, "
            "calculada como no E1, mas sem o papel de decisão que o agregado tem no E1 (seção 9.3): no E2 a análise "
            "primária é por fold. Os intervalos são condicionais aos modelos treinados, e os folds compartilham "
            "indivíduos de treino.")
    secret: dict[str, Any] = {}
    secret_eers = [float(per_fold[f]["metrics"][perf.SECRET]["eer"]) for f in folds]
    secret_diffs = [float(per_fold[f]["bootstrap"][perf.SECRET]["diff"]["eer"]["estimate"]) for f in folds]
    if secret_eers:
        mean_eer, _std, _n = common.mean_std(secret_eers)
        mean_diff, _dstd, _dn = common.mean_std(secret_diffs)
        secret = {"eer_mean": mean_eer, "eer_diff_mean": mean_diff,
                  "reading": "dois fatores (token e íris); válido só sob sigilo do token"}
        paragraphs.append(
            f"Token secreto: EER de {fmt_pct(mean_eer)}% em média (ΔEER médio de {fmt_pp(mean_diff)} pp). É o efeito "
            "esperado da autenticação de dois fatores (token e íris): o impostor que não conhece o token da vítima "
            "gera templates praticamente aleatórios em relação aos dela (escore impostor centrado em 0,5), enquanto os "
            "escores genuínos são os mesmos do cenário de token comprometido. O resultado é otimista, vale só sob a "
            "hipótese de sigilo do token e não indica superioridade do sistema protegido nem melhora na discriminação "
            "biométrica; a hipótese do estudo continua sendo a do token comprometido.")
    paragraphs.append(
        "Direção dos pares no cenário de token comprometido: cada par impostor é avaliado numa única direção. Os dois "
        "templates usam o token da classe do lado idx_a (a vítima), e o lado idx_b faz o papel do impostor; nos "
        "conjuntos de pares, idx_a < idx_b. É uma escolha de amostragem (a direção inversa de cada par não é "
        "avaliada), que não deve enviesar o resultado.")
    paragraphs.append(FOLD_NOTE)
    return {"primary": primary, "complementary": complementary, "secret": secret, "paragraphs": paragraphs}


def _performance_section(cfg, folds, settings, tables, summary) -> list[dict]:
    per_fold = _load_folds(cfg, folds, "desempenho.json")
    if not per_fold:
        return []
    p = common.paths(cfg)
    targets = [float(t) for t in settings["fmr_targets"]]
    fnmr_columns = [f"fnmr_at_fmr_{t:g}" for t in targets]
    metric_rows = [dict(data["metrics"][system]) for data in per_fold.values() for system in perf.SYSTEMS]
    common.write_csv(p.data / "desempenho_por_repeticao.csv", metric_rows)

    headers = (["Fold", "Sistema", "EER (%)", "Intervalo FVC da EER (%)"]
               + [f"FNMR em FMR = {fmt_pct(t, 1)}% (%)" for t in targets])
    rows = []
    for fold, data in per_fold.items():
        for system in perf.SYSTEMS:
            m = data["metrics"][system]
            rows.append([common.fold_label(fold), perf.SYSTEM_LABELS[system], fmt_pct(m["eer"]), _fvc_text(m)]
                        + [fmt_pct(m.get(c)) for c in fnmr_columns])
    for system in perf.SYSTEMS:
        selected = [data["metrics"][system] for data in per_fold.values()]
        rows.append(["média ± desvio", perf.SYSTEM_LABELS[system], _mean_std_text([m["eer"] for m in selected]), ""]
                    + [_mean_std_text([m.get(c) for m in selected]) for c in fnmr_columns])
    n_bits = int(settings["biohash_bits"])
    tables.append(common.write_table(
        cfg, "desempenho", headers, rows,
        f"E2 (i): desempenho de verificação do sistema não protegido e do sistema protegido por BioHashing "
        f"({n_bits} bits) no conjunto de teste do CASIA-Iris-Thousand, por fold da validação cruzada por indivíduo.",
        notes=["Mesmo conjunto de pares para os três sistemas, com o modelo e os pares de teste de cada fold. "
               "Desvio padrão amostral entre folds (descritivo: os folds compartilham indivíduos de treino).",
               f"EER interpolada entre os pontos de operação vizinhos do cruzamento (seção 8.1 do protocolo); o "
               f"intervalo FVC [EER_low; EER_high] mostra a faixa entre esses pontos. O escore protegido é discreto "
               f"(passos de 1/{n_bits}), por isso o intervalo é mais largo nos sistemas protegidos.",
               "Token secreto: desempenho de dois fatores (token e íris), otimista e válido só sob a hipótese de "
               "sigilo do token; não indica superioridade do sistema protegido.",
               FOLD_NOTE],
        align="ll" + "r" * (len(headers) - 2),
    ))

    # Hipótese principal (análise primária por fold), agregados complementares e cenário descritivo.
    hypothesis_rows = []
    delta = float(settings["delta2_eer_pp"])
    roles = {perf.STOLEN: ROLE_PRIMARY, perf.SECRET: ROLE_DESCRIPTIVE}
    table_rows: dict[str, list[list[str]]] = {perf.STOLEN: [], perf.SECRET: []}
    for fold, data in per_fold.items():
        for system, _reference in perf.COMPARISONS:
            boot = data["bootstrap"][system]
            decision = data["decision"][system]
            for metric, diff in boot["diff"].items():
                hypothesis_rows.append({
                    "fold": fold, "scope": "fold", "mode": None, "protected_system": system, "metric": metric,
                    "estimate_protected": boot["a"][metric]["estimate"],
                    "estimate_unprotected": boot["b"][metric]["estimate"],
                    "diff": diff["estimate"], "ci_low": diff["ci_low"], "ci_high": diff["ci_high"],
                    "ci_level": diff["ci_level"], "n_boot": diff["n_boot"], "n_valid": diff["n_valid"],
                    "delta_pp": delta if metric == "eer" else None,
                    "non_inferior": decision["non_inferior"] if metric == "eer" else None,
                    "superior": decision["superior"] if metric == "eer" else None,
                    "inferior": decision["inferior"] if metric == "eer" else None,
                    "role": roles[system],
                })
            diff = boot["diff"]["eer"]
            if system == perf.STOLEN:
                verdict = fmt_bool(decision["non_inferior"]) + (
                    " (sobre a margem)" if _on_margin(diff["ci_high"], delta) else "")
            else:
                verdict = "não se aplica"
            table_rows[system].append([
                common.fold_label(fold), roles[system], perf.SYSTEM_LABELS[system],
                fmt_pct(boot["a"]["eer"]["estimate"]), _fvc_text(data["metrics"][system]),
                fmt_pct(boot["b"]["eer"]["estimate"]), fmt_pp(diff["estimate"]),
                f"[{fmt_pp(diff['ci_low'])}; {fmt_pp(diff['ci_high'])}]", fmt_pp(diff["ci_high"], 3), verdict,
            ])
    aggregate = common.read_json(p.data / "desempenho_agregado.json")
    mode_labels = {"independent": "agregado (independente)", "joint": "agregado (conjunto)"}
    aggregate_rows: dict[str, list[list[str]]] = {perf.STOLEN: [], perf.SECRET: []}
    if aggregate:
        for system, _reference in perf.COMPARISONS:
            role = ROLE_COMPLEMENTARY if system == perf.STOLEN else ROLE_DESCRIPTIVE
            for mode, entry in aggregate["aggregate"].get(system, {}).items():
                for metric, diff in entry["diff"].items():
                    hypothesis_rows.append({
                        "fold": None, "scope": "agregado", "mode": mode, "protected_system": system, "metric": metric,
                        "estimate_protected": entry["a"][metric]["estimate"],
                        "estimate_unprotected": entry["b"][metric]["estimate"],
                        "diff": diff["estimate"], "ci_low": diff["ci_low"], "ci_high": diff["ci_high"],
                        "ci_level": diff["ci_level"], "n_boot": diff["n_boot"], "n_valid": diff["n_valid"],
                        "delta_pp": delta if metric == "eer" else None,
                        "non_inferior": entry["decision"]["non_inferior"] if metric == "eer" else None,
                        "superior": entry["decision"]["superior"] if metric == "eer" else None,
                        "inferior": entry["decision"]["inferior"] if metric == "eer" else None,
                        "role": role,
                    })
                diff = entry["diff"]["eer"]
                aggregate_rows[system].append([
                    mode_labels.get(mode, mode), role, perf.SYSTEM_LABELS[system],
                    fmt_pct(entry["a"]["eer"]["estimate"]), "", fmt_pct(entry["b"]["eer"]["estimate"]),
                    fmt_pp(diff["estimate"]), f"[{fmt_pp(diff['ci_low'])}; {fmt_pp(diff['ci_high'])}]",
                    fmt_pp(diff["ci_high"], 3),
                    fmt_bool(entry["decision"]["non_inferior"]) if system == perf.STOLEN else "não se aplica",
                ])
    common.write_csv(p.data / "hipotese.csv", hypothesis_rows)
    first = next(iter(per_fold.values()))
    level = 100.0 * float(first["bootstrap"][perf.STOLEN]["diff"]["eer"]["ci_level"])
    n_boot = int(first["bootstrap"][perf.STOLEN]["diff"]["eer"]["n_boot"])
    reading = hypothesis_reading(per_fold, aggregate, delta, n_bits)
    primary = reading["primary"]
    tables.append(common.write_table(
        cfg, "hipotese",
        ["Fold", "Papel", "Sistema protegido", "EER protegido (%)", "Intervalo FVC da EER protegida (%)",
         "EER não protegido (%)", "ΔEER (pp)", f"IC {fmt_num(level, 0)}% de ΔEER (pp)", "Limite superior do IC (pp)",
         f"Não inferior (δ₂ = {fmt_num(delta, 1)} pp)?"],
        table_rows[perf.STOLEN] + aggregate_rows[perf.STOLEN] + table_rows[perf.SECRET] + aggregate_rows[perf.SECRET],
        "E2 (i): diferença de EER entre o sistema protegido e o não protegido (ΔEER = protegido − não protegido), "
        f"com intervalo de confiança por bootstrap pareado sobre indivíduos ({fmt_int(n_boot)} reamostragens). "
        "A hipótese principal é a do cenário de token comprometido, com análise primária por fold "
        f"(não inferioridade em {primary['n_non_inferior']} de {primary['n_folds']} folds); os agregados são "
        "complementares e o cenário de token secreto é descritivo.",
        notes=[
            "Rejeita-se H0 (ΔEER ≥ δ₂) quando o limite superior do intervalo fica abaixo de δ₂; com intervalo "
            "bilateral, o teste unilateral tem nível de significância de 2,5%.",
            "Análise primária: por fold (protocolo, seção 10.3, e seção 15, item 6). O protocolo não fixou regra para "
            "combinar as decisões por fold; o resultado é lido pela contagem de folds, sem regra de combinação. "
            "'Sobre a margem': limite superior do IC igual a δ₂ quando arredondado a duas casas.",
            "Agregados (complementares, sem papel de decisão principal; mesmo cálculo do E1, outro papel). "
            "'Independente': indivíduos reamostrados dentro de cada fold (bootstrap estratificado por fold). "
            "'Conjunto': indivíduos reamostrados uma vez na união dos conjuntos de teste (cada indivíduo é teste em "
            "um único fold e entra avaliado pelo modelo do seu fold). Os IC são condicionais aos modelos treinados; "
            "os folds compartilham indivíduos de treino.",
            "Intervalo FVC: faixa da EER entre os pontos de operação vizinhos do cruzamento; o escore protegido é "
            f"discreto (passos de 1/{n_bits}).",
            "Token secreto: desempenho de dois fatores (token e íris), otimista e válido só sob a hipótese de sigilo "
            "do token; não testa a hipótese do estudo nem indica superioridade do sistema protegido.",
            # 19/11/2026: sem o sinal de menor, que o escape de LaTeX do E2 não converte (REP-13)
            "Token comprometido: cada par impostor é avaliado numa única direção, com o token da classe de idx_a "
            "(a vítima) nos dois templates (nos conjuntos de pares, idx_a é sempre menor que idx_b).",
            FOLD_NOTE,
        ],
        align="lllrrrrrrr",
    ))

    # Varredura do número de bits.
    sweep_rows = [row for data in per_fold.values() for row in data["sweep"]]
    common.write_csv(p.data / "varredura_bits.csv", sweep_rows)
    figures = []
    if aggregate:
        sweep = aggregate["sweep"]
        bits = sorted({int(r["n_bits"]) for r in sweep})
        rows = []
        for n in bits:
            by_system = {r["system"]: r for r in sweep if int(r["n_bits"]) == n}
            rows.append([n, (n + 7) // 8] + [
                value for system in (perf.SECRET, perf.STOLEN) for value in (
                    _fmt_mean_std(by_system[system]["eer_mean"], by_system[system]["eer_std"], fmt_pct),
                    _fmt_mean_std(by_system[system]["eer_diff_mean"], by_system[system]["eer_diff_std"], fmt_pp),
                )
            ])
        unprotected = aggregate["across"][perf.UNPROTECTED]["eer"]
        tables.append(common.write_table(
            cfg, "varredura_bits",
            ["Bits", "Bytes", "EER, token secreto (%)", "ΔEER, token secreto (pp)",
             "EER, token comprometido (%)", "ΔEER, token comprometido (pp)"],
            rows,
            "E2 (i): efeito do número de bits do BioHash sobre a EER (média ± desvio padrão entre folds). "
            f"EER do sistema não protegido: {_fmt_mean_std(unprotected['mean'], unprotected['std'], fmt_pct)}%.",
            notes=["ΔEER = protegido − não protegido, no mesmo conjunto de pares.",
                   "Token secreto: desempenho de dois fatores (token e íris), válido só sob a hipótese de sigilo do "
                   "token; a hipótese do estudo é a do token comprometido."],
        ))
        banner = "\n[fumaça: dados sintéticos]" if common.profile_banner(cfg) else ""
        figures = [project_path(f, cfg) for f in plot_bits_sweep(
            sweep, unprotected["mean"], p.figures / "varredura_bits",
            title=f"EER em função do número de bits{banner}",
        )]
    summary["performance"] = {
        "per_fold": {str(fold): {"metrics": data["metrics"], "bootstrap": data["bootstrap"],
                                 "decision": _reworded_decisions(data["decision"]),
                                 "figures": [project_path(f, cfg) for f in data["figures"]],
                                 "n_subjects": data["n_subjects"], "n_genuine": data["n_genuine"],
                                 "n_impostor": data["n_impostor"]} for fold, data in per_fold.items()},
        "aggregate": _reworded_aggregate(aggregate),
        "reading": reading,
        "fold_numbering": FOLD_NOTE,
        "figures": figures,
    }
    return hypothesis_rows


def _reworded_decisions(decisions: Mapping[str, Any]) -> dict:
    """Cópia das decisões com ``conclusion_e2`` refeito pelo texto atual (só redação; valores intactos)."""
    out = {}
    for system, decision in decisions.items():
        entry = dict(decision)
        entry["conclusion_e2"] = perf.decision_text(entry, system)
        out[system] = entry
    return out


def _reworded_aggregate(aggregate: Mapping[str, Any] | None) -> Any:
    if not aggregate:
        return aggregate
    out = dict(aggregate)
    out["aggregate"] = {}
    for system, modes in aggregate.get("aggregate", {}).items():
        out["aggregate"][system] = {}
        for mode, entry in modes.items():
            entry = dict(entry)
            if "decision" in entry:
                decision = dict(entry["decision"])
                decision["conclusion_e2"] = perf.decision_text(decision, system)
                entry["decision"] = decision
            out["aggregate"][system][mode] = entry
    return out


def _fmt_mean_std(mean: Any, std: Any, formatter) -> str:
    if mean is None:
        return common.MISSING
    text = formatter(mean)
    return f"{text} ± {fmt_num(100.0 * float(std))}" if std is not None else text


def _unlinkability_section(cfg, folds, settings, tables, summary) -> float | None:
    per_fold = _load_folds(cfg, folds, "desvinculacao.json")
    if not per_fold:
        return None
    p = common.paths(cfg)
    rows = [row for data in per_fold.values() for row in data["rows"]]
    common.write_csv(p.data / "desvinculacao.csv", rows)
    table_rows = []
    for row in rows:
        table_rows.append([
            common.fold_label(int(row["fold"])), unlink.CONDITION_LABELS[row["condition"]], fmt_num(row["d_sys"], 3),
            fmt_num(row["d_sys_discrete"], 3), fmt_num(row["d_sys_trapz"], 3), row["n_bins"],
            fmt_int(row["n_mated"]), fmt_int(row["n_non_mated"]),
        ])
    for condition in unlink.CONDITIONS:
        selected = [r for r in rows if r["condition"] == condition]
        if len(selected) > 1:
            table_rows.append([
                "média ± desvio", unlink.CONDITION_LABELS[condition],
                _mean_std_text([r["d_sys"] for r in selected], lambda v: fmt_num(v, 3)),
                _mean_std_text([r["d_sys_discrete"] for r in selected], lambda v: fmt_num(v, 3)),
                _mean_std_text([r["d_sys_trapz"] for r in selected], lambda v: fmt_num(v, 3)), "", "", "",
            ])
    tables.append(common.write_table(
        cfg, "desvinculacao",
        ["Fold", "Condição", "D↔sys", "D↔sys (níveis discretos)", "D↔sys (trapézio)", "Intervalos",
         "Pareados", "Não pareados"],
        table_rows,
        "E2 (ii): desvinculação D↔sys (Gomez-Barrero et al., 2018) no conjunto de teste. Pareados: mesma íris "
        "protegida com dois tokens diferentes; não pareados: indivíduos diferentes, tokens diferentes.",
        notes=[
            "0 = totalmente desvinculável; 1 = totalmente vinculável. 'D↔sys' usa o número de intervalos do "
            "script de referência dos autores; 'níveis discretos' usa um intervalo por nível do escore; "
            "'trapézio' reproduz a integração do script de referência.",
            "As condições 'mesmo token' e 'sem proteção' são referências para leitura, não a condição avaliada.",
            "Templates da mesma íris emitidos com tokens diferentes são praticamente desvinculáveis quando D↔sys "
            "fica perto de 0; a proteção depende de os tokens não serem reutilizados nem revelados.",
            UNLINKABILITY_SCOPE_NOTE,
            FOLD_NOTE,
        ],
        align="llrrrrrr",
    ))
    main = [r["d_sys"] for r in rows if r["condition"] == unlink.CONDITIONS[0] and r["d_sys"] is not None]
    summary["unlinkability"] = {
        "rows": rows,
        "figures": [project_path(f, cfg) for data in per_fold.values() for f in data["figures"]],
        "d_sys_max": max(main) if main else None,
        "d_sys_mean": float(np.mean(main)) if main else None,
    }
    return max(main) if main else None


def _lifecycle_section(cfg, folds, settings, tables, summary) -> dict:
    per_fold = _load_folds(cfg, folds, "ciclo_de_vida.json")
    measured: dict[str, Any] = {}
    if not per_fold:
        return measured
    p = common.paths(cfg)
    rows: list[dict] = []
    for fold in per_fold:
        rows.extend(common.read_csv(lifecycle.operations_file(cfg, fold)))
    level = float(settings["ci_level"])
    pooled = lifecycle.renewability_rates(rows, level)

    # (iii) renovabilidade
    rate_rows, table_rows = [], []
    for fold, data in per_fold.items():
        for name, rate in data["rates"].items():
            rate_rows.append({"fold": fold, "rate": name, **rate})
    for name, rate in pooled.items():
        rate_rows.append({"fold": "todos", "rate": name, **rate})
        per = [data["rates"][name]["rate"] for data in per_fold.values() if data["rates"][name]["n"]]
        table_rows.append([
            rate["description"] + (DETERMINISTIC_LABEL if name in CONTRACT_ONLY_RATES else ""),
            f"{rate['successes']}/{rate['n']}", fmt_pct(rate["rate"], 1),
            f"[{fmt_pct(rate['ci_low'], 1)}; {fmt_pct(rate['ci_high'], 1)}]",
            f"{fmt_pct(min(per), 1)} a {fmt_pct(max(per), 1)}" if per else common.MISSING,
        ])
    common.write_csv(p.data / "renovabilidade.csv", rate_rows)
    first = next(iter(per_fold.values()))
    info = first["service"]["threshold_info"]
    tables.append(common.write_table(
        cfg, "renovabilidade",
        ["Evento", "Ocorrências", "Taxa (%)", f"IC {fmt_num(100 * level, 0)}% (%)", "Faixa entre folds (%)"],
        table_rows,
        "E2 (iii): renovabilidade medida pelo MVP na cadeia local, com usuários do conjunto de teste "
        f"({sum(d['n_users'] for d in per_fold.values())} usuários em {len(per_fold)} fold(s)).",
        notes=[
            f"Ponto de operação do limiar protegido: {info.get('operating_point')} "
            f"(cenário de calibração: {info.get('scenario')}), calibrado no conjunto de validação de cada fold; "
            "cada decisão usa o modelo e o limiar do próprio fold (escores e limiares nunca são reunidos entre "
            "folds; a contagem total soma decisões).",
            "Registros sem titular (endereço zero), como decidido para o protocolo do E2.",
            "Intervalo de Wilson. Os dois olhos de um indivíduo contam como usuários distintos e não são "
            "independentes.",
            "As taxas de aceitação dependem também da FNMR do modelo no limiar de operação; as rejeições de "
            "template revogado e de hash antigo dependem só do contrato.",
            DETERMINISTIC_NOTE,
        ],
        align="lrrrr",
    ))

    # (iv) latência
    latency = lifecycle.latency_rows(rows)
    chain_latency = lifecycle.chain_latency_rows(rows)
    common.write_csv(p.data / "latencia.csv", latency)
    common.write_csv(p.data / "latencia_transacoes.csv", chain_latency)
    # nota de texto (parecer final de 18/11/2026, seção 3.4); não muda os números reunidos da tabela
    interference = lifecycle.fold_interference_note({fold: data.get("seconds") for fold, data in per_fold.items()},
                                                    rows)
    tables.append(common.write_table(
        cfg, "latencia",
        ["Operação", "n", "Média (ms)", "Mediana (ms)", "p95 (ms)"] + [label + " (ms)" for _key, label in _STAGE_LABELS],
        [[r["label"], r["n"], fmt_num(r["mean_ms"], 1), fmt_num(r["median_ms"], 1), fmt_num(r["p95_ms"], 1)]
         + [fmt_num(r.get(key), 2) for key, _label in _STAGE_LABELS] for r in latency],
        "E2 (iv): latência ponta a ponta por operação do MVP (do arquivo de imagem ao recibo da transação) e "
        "decomposição média por etapa.",
        notes=[
            AUTOMINE_SCOPE_NOTE + " A etapa 'Cadeia' inclui a pilha HTTP do web3.py.",
            "As colunas de etapa são médias; a soma das etapas corresponde à média da operação.",
            *([interference] if interference else []),
        ],
    ))
    tables.append(common.write_table(
        cfg, "latencia_transacoes",
        ["Função do contrato", "n", "Média (ms)", "Mediana (ms)", "p95 (ms)", "Mínimo (ms)", "Máximo (ms)"],
        [[r["contract_function"], r["n"], fmt_num(r["mean_ms"], 2), fmt_num(r["median_ms"], 2),
          fmt_num(r["p95_ms"], 2), fmt_num(r["min_ms"], 2), fmt_num(r["max_ms"], 2)] for r in chain_latency],
        "E2 (iv): latência das transações (do envio ao recibo em mãos), por função do contrato, em automine.",
        notes=[f"Ida e volta JSON-RPC de referência (eth_chainId), mediana: "
               f"{fmt_num(first['rpc_roundtrip_ms']['median_ms'], 2)} ms; cada transação faz ao menos duas.",
               AUTOMINE_SCOPE_NOTE,
               *(["Os máximos e o p95 reunidos incluem o fold mais lento citado na nota da latência ponta a ponta."]
                 if interference else [])],
    ))
    banner = "\n[fumaça: dados sintéticos]" if common.profile_banner(cfg) else ""
    figures = [project_path(f, cfg) for f in plot_latency_stages(
        latency, p.figures / "latencia_etapas", title=f"Latência média por etapa{banner}")]

    # (v) gás
    gas = lifecycle.gas_rows(rows)
    common.write_csv(p.data / "gas.csv", gas)
    reference = common.read_json(Path(cfg.project_root) / "blockchain" / "reports" / "gas.json")
    tables.append(common.write_table(
        cfg, "gas",
        ["Função do contrato", "Variante", "n", "Média", "Mínimo", "Máximo"],
        [[r["contract_function"], r["gas_variant"], r["n"], fmt_int(r["mean"]), fmt_int(r["min"]), fmt_int(r["max"])]
         for r in gas],
        "E2 (v): custo em gás por operação, lido do campo gasUsed dos recibos das transações do MVP.",
        notes=["Inclui os 21.000 de gás intrínsecos e o custo do calldata; a variação dentro de uma variante vem "
               "do número de bytes zero nos hashes."],
        align="llrrrr",
    ))
    measured.update({"rates": pooled, "latency": latency, "gas": gas})
    summary["lifecycle"] = {
        "per_fold": {str(fold): {k: data.get(k) for k in (
            "n_users", "n_warmup_users", "n_operations", "holder", "service", "node", "rpc_roundtrip_ms", "rates",
            "inference_runtime", "load_average_before", "load_average_after", "seconds")}
            for fold, data in per_fold.items()},
        "rates": pooled,
        "latency": latency,
        "chain_latency": chain_latency,
        "gas": gas,
        "gas_reference_report": None if reference is None else {
            name: {"min": item["min"], "max": item["max"], "mean": item["mean"]}
            for name, item in reference.get("operations", {}).items()},
        "figures": figures,
        "template_sizes_bytes": {
            "unprotected_embedding_float32": 4 * int(first["service"]["embedding_dim"]),
            "protected_template": int(first["service"]["template_bytes"]),
            "stored_ciphertext_with_tag": int(first["service"]["template_bytes"]) + 16,
            "onchain_commitment": 32,
        },
    }
    return measured


def _throughput_section(cfg, tables, summary) -> list[dict]:
    data = common.read_json(common.paths(cfg).data / "vazao.json")
    if not data:
        return []
    rows = data["summary"]
    common.write_csv(common.paths(cfg).data / "vazao_resumo.csv", rows)
    table_rows = []
    for r in rows:
        mining = throughput.MINING_LABELS[r["mining"]]
        if r["mining"] == "interval":
            mining += f" ({r['block_time_ms']} ms)"
        table_rows.append([
            r["operation"], mining, throughput.SENDING_LABELS[r["sending"]], r["workers"], r["n_tx"],
            _fmt_tps(r["tps_mean"], r["tps_std"]), fmt_num(r["tps_gas_cap"], 0),
            fmt_num(r["latency_median_ms"], 1), fmt_num(r["latency_p95_ms"], 1), r["n_failed"],
        ])
    inputs = data["inputs"]
    tables.append(common.write_table(
        cfg, "vazao",
        ["Função", "Mineração", "Envio", "Remetentes", "Transações", "Vazão (tx/s)", "Teto pelo gás (tx/s)",
         "Latência mediana (ms)", "Latência p95 (ms)", "Falhas"],
        table_rows,
        f"E2 (vi): vazão sob carga sintética no nó Hardhat local ({inputs['repetitions']} lote(s) medido(s) por "
        "configuração; média ± desvio padrão). Não depende do fold.",
        notes=[
            "Vazão = transações confirmadas / tempo de relógio de parede entre o primeiro envio e o último "
            "recibo, vista pelo cliente Python (web3.py).",
            "Latência por transação: em laço fechado, do envio ao recibo; em rajada, do envio até o cliente observar "
            "pela primeira vez o bloco que contém a transação. Com mineração por intervalo, a maior parte dela é a "
            "espera pelo bloco.",
            *throughput_interval_notes(rows),
            f"Limite de gás por bloco: {fmt_int(inputs['block_gas_limit'])}. " + THROUGHPUT_SCOPE_NOTE,
        ],
        align="lllrrrrrrr",
    ))
    summary["throughput"] = {k: data[k] for k in ("inputs", "nodes", "summary", "load_average_before",
                                                   "load_average_after", "seconds")}
    return rows


def throughput_interval_notes(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Nota de TEXTO sobre a vazão com mineração por intervalo: o que a limitou (parecer final de 18/11/2026, 3.3).

    Lê só o resumo já gravado (``tps_mean`` e ``tps_gas_cap`` de cada linha em intervalo). Quando todas as linhas
    ficam abaixo de ``GAS_CAP_BOUND_FRACTION`` do teto pelo gás, o gás não é o que limita a vazão medida: o limite é
    a taxa de envio do cliente e do nó. Sem linhas em intervalo, nenhuma nota.
    """
    interval = [r for r in rows if r.get("mining") == "interval" and r.get("tps_mean") is not None]
    if not interval:
        return []
    tps = [float(r["tps_mean"]) for r in interval]
    caps = [float(r["tps_gas_cap"]) for r in interval if r.get("tps_gas_cap") is not None]
    block = interval[0].get("block_time_ms")
    head = (f"Com mineração por intervalo{f' de {fmt_num(float(block) / 1000.0, 0)} s' if block else ''}, a vazão foi de "
            f"{fmt_num(min(tps), 0)} a {fmt_num(max(tps), 0)} tx/s")
    if len(caps) == len(interval) and all(t < GAS_CAP_BOUND_FRACTION * c for t, c in zip(tps, caps)):
        similar = max(tps) < 1.2 * min(tps) and max(caps) > 1.5 * min(caps)
        return [head + f", abaixo dos tetos pelo gás ({fmt_num(min(caps), 0)} a {fmt_num(max(caps), 0)} tx/s)"
                + (" e quase igual entre as funções, embora o gás por transação seja diferente" if similar else "")
                + ": o limite foi a taxa de envio do cliente e do nó, e não o gás."]
    return [head + "; o teto pelo gás está na coluna ao lado."]


def _fmt_tps(mean: Any, std: Any) -> str:
    if mean is None:
        return common.MISSING
    return fmt_num(mean, 1) + (f" ± {fmt_num(std, 1)}" if std is not None else "")


def _targets_section(cfg, settings, measured, tables, summary) -> None:
    checks = evaluate_targets(settings["targets"], measured)
    status = str(settings["targets"].get("status", "proposta"))
    rows = []
    for check in checks:
        digits = 3 if check["unit"] == "" else (0 if check["unit"] == "gás" else 1)
        formatter = fmt_int if check["unit"] == "gás" else (lambda v, d=digits: fmt_num(v, d))
        unit = f" {check['unit']}" if check["unit"] else ""
        symbol = "≤" if check["comparator"] == "<=" else "≥"
        rows.append([
            check["description"],
            formatter(check["measured"]) + (unit if check["measured"] is not None else ""),
            f"{symbol} {formatter(check['target'])}{unit}" if check["target"] is not None else common.MISSING,
            "não medido" if check["met"] is None else fmt_bool(check["met"]),
        ])
    common.write_csv(common.paths(cfg).data / "metas.csv", checks)
    tables.append(common.write_table(
        cfg, "metas", ["Métrica descritiva", "Medido", f"Meta ({status})", "Atende?"], rows,
        f"E2: métricas descritivas medidas em comparação com as metas propostas em e2.targets (status "
        f"'{status}'), ainda não confirmadas.",
        notes=[
            f"Metas com status '{status}' em e2.targets: valores PROPOSTOS, não metas fixadas e confirmadas antes da "
            "execução. 'não medido' indica etapa ainda não executada (sem número neste relatório).",
            "As metas de gás e de vazão foram propostas já com conhecimento do relatório de gás do contrato "
            "(blockchain/reports/gas.json) e de medições informais durante o desenvolvimento.",
            TARGETS_CHAIN_NOTE,
        ],
        align="lrrr",
    ))
    summary["targets"] = {"status": status, "checks": checks, "configured": settings["targets"]}


def build(cfg, folds: Sequence[int]) -> dict:
    """Monta o relatório do E2 com o que já foi executado e devolve o conteúdo de ``e2_summary.json``."""
    import json

    from irisauth.config import environment_report
    from irisauth.data import layout

    folds = [layout.check_fold(cfg, f) for f in folds]
    settings = e2_settings(cfg)
    p = common.paths(cfg)
    tables: list[dict] = []
    summary: dict[str, Any] = {
        "experiment": "E2: template cancelável (BioHashing) e MVP em blockchain",
        "profile": str(cfg.profile),
        "is_experimental_result": not bool(common.profile_banner(cfg)),
        "notice": common.profile_banner(cfg),
        "folds": folds,
        "fold_seeds": [layout.fold_seed(cfg, f) for f in folds],
        "n_folds": layout.n_folds(cfg),
        "partition_seed": int(cfg.protocol.cv.partition_seed),
        "variant": layout.variant(cfg),
        "settings": settings,
        "generated_at": common.now_iso(),
    }
    measured: dict[str, Any] = {}
    _performance_section(cfg, folds, settings, tables, summary)
    measured["d_sys_max"] = _unlinkability_section(cfg, folds, settings, tables, summary)
    measured.update(_lifecycle_section(cfg, folds, settings, tables, summary))
    measured["throughput"] = _throughput_section(cfg, tables, summary)
    _targets_section(cfg, settings, measured, tables, summary)

    sections = ("performance", "unlinkability", "lifecycle", "throughput")
    summary["pending_steps"] = [name for name in sections if name not in summary]
    try:
        # Gravação atômica do lado do E2 (arquivo temporário + renomeação): environment_report(output=...)
        # grava com write_text simples.
        report = environment_report(include_tensorflow=False)
        common.write_text(p.root / "ambiente.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        summary["environment_report"] = project_path(p.root / "ambiente.json", cfg)
    except Exception as exc:  # noqa: BLE001 - o relatório de ambiente não pode derrubar o relatório
        log.warning("relatório de ambiente não gerado: %s", exc)
        summary["environment_report"] = None
    # caminhos relativos à raiz do projeto (19/11/2026): o resumo não depende da pasta em que o projeto está
    summary["tables"] = [{"name": t["name"], "caption": t["caption"], "markdown": project_path(t["markdown"], cfg),
                          "latex": project_path(t["latex"], cfg)} for t in tables]
    common.write_json(p.root / "e2_summary.json", summary)

    lines = ["# Experimento E2: template cancelável e MVP em blockchain", ""]
    if summary["notice"]:
        lines += [f"> **{summary['notice']}**", ""]
    lines += [
        f"Perfil: `{cfg.profile}`. Folds: {', '.join(common.fold_label(f) for f in folds)} "
        f"(índices {', '.join(str(f) for f in folds)} nos arquivos). "
        f"Template: {settings['biohash_bits']} bits. Gerado em {summary['generated_at']}.",
        "",
    ]
    if summary["pending_steps"]:
        lines += ["Etapas ainda não executadas (sem números neste relatório): "
                  + ", ".join(summary["pending_steps"]) + ".", ""]
    reading = (summary.get("performance") or {}).get("reading")
    if reading:
        lines += ["## Leitura da hipótese principal (E2, parte 1)", ""]
        if summary["notice"]:
            lines += ["_Perfil de fumaça: a leitura abaixo só confere o encanamento; não é resultado._", ""]
        for paragraph in reading["paragraphs"]:
            lines += [paragraph, ""]
    for table in tables:
        lines += [table["text"], ""]
    figures = sorted(str(f.relative_to(p.root)) for f in p.figures.glob("*.png"))
    if figures:
        lines += ["## Figuras", "", "Nos nomes de arquivo, o sufixo fold<K> é o índice do fold (fold0 = fold 1).", ""]
        lines += [f"- `{f}` (e o PDF correspondente)" for f in figures] + [""]
    common.write_text(p.root / "relatorio_e2.md", "\n".join(lines))
    summary["report"] = str(p.root / "relatorio_e2.md")
    return summary
