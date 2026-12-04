"""E3 (opcional): tabelas (CSV, Markdown, LaTeX), figuras e resumo JSON.

Tudo é escrito em ``<results>/e3``. No perfil de fumaça (dados sintéticos do
gerador procedural) cada arquivo traz um aviso explícito de que os números são
verificação de encanamento, não resultado experimental.

A repetição é o FOLD. Nos nomes de arquivo o fold aparece pelo índice
(``layout.rep_tag``: ``fold0`` a ``fold<n_folds - 1>``); nas tabelas e figuras, como
"Fold k" com k de 1 a ``n_folds`` (Fold 1 = ``fold0``).

Além das tabelas da análise, o relatório traz dois complementos DESCRITIVOS, calculados aqui a
partir dos escores que ele já lê (nada muda limiares, taxas ou IC da análise):

* ``threshold_sensitivity``: taxas com o limiar nos extremos do intervalo de limiares equivalentes
  da validação (com a validação totalmente separada, a margem vazia entre as classes), a fração
  das genuínas do outro sensor dentro dele e as AUC Thousand > outro sensor e outro sensor > Syn;
* ``qualitative_reading``: a leitura qualitativa (folds um a um quando a média é puxada por um
  deles; BPCER no outro sensor como sensível ao limiar; semelhança com o Thousand; controles de
  artefato; escopo). O E3 nunca é descrito como avaliação de vivacidade nem de ataques de
  apresentação: usa só as definições de APCER e BPCER da ISO/IEC 30107-3.

Arquivos:
    e3_metricas_por_fold.csv      formato longo: uma linha por (fold, escopo, limiar, métrica)
    e3_resumo.csv                 média, desvio padrão, mínimo e máximo entre folds
    e3_tabelas.md / e3_tabelas.tex  tabelas em português (taxas em %, vírgula decimal)
    e3_summary.json               tudo acima + limiares, contagens, treino, auditoria e limitações
    fig/e3_det.(pdf|png)          DET (BPCER x APCER) no teste, uma curva por fold
    fig/e3_escores_fold<K>.*      escores de genuínas e ataques no teste, com o limiar principal
    fig/e3_escores_<base>_fold<K>.*  genuínas de outro sensor x ataques do teste, com o limiar principal
"""
from __future__ import annotations

import csv
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.data import layout
from irisauth.experiments.e3_metrics import (
    ATTACK,
    BONA_FIDE,
    ROW_COLUMNS,
    aggregate_folds,
    bpcer_at_apcer_name,
    metric_rows,
)

log = logging.getLogger(__name__)

__all__ = ["SMOKE_WARNING", "LIMITATIONS", "METRICS_CSV", "SUMMARY_CSV", "SIMILARITY_AUC", "fold_label", "pct",
           "jsonable", "threshold_sensitivity", "qualitative_reading", "build_tables", "render_markdown",
           "render_latex", "plot_pad_det", "write_report"]

METRICS_CSV = "e3_metricas_por_fold.csv"
SUMMARY_CSV = "e3_resumo.csv"
FOLD_NOTE = "Fold k = índice k − 1 nos arquivos (Fold 1 = fold0)."

SMOKE_WARNING = (
    "PERFIL DE FUMAÇA: dados sintéticos do gerador procedural (irisauth.data.synthetic), em que as "
    "\"genuínas\" e os \"ataques\" saem do mesmo gerador. Verificação de encanamento apenas; "
    "NÃO é resultado experimental."
)

LIMITATIONS = [
    "Um único método de síntese: os ataques são só as imagens do CASIA-Iris-Syn. O APCER medido vale para "
    "essa espécie de ataque e não se estende a outros geradores (GANs, modelos de difusão), a impressões, "
    "telas ou lentes de contato.",
    "Risco de aprender artefatos da base em vez do ataque: genuínas e sintéticas vêm de bases diferentes, "
    "com sensor de origem, processamento e compressão próprios. Um detector pode separá-las por essas "
    "propriedades. As tabelas de controle (estatísticas triviais e auditoria dos arquivos) e o BPCER em "
    "outro sensor medem esse risco, mas não o eliminam.",
    "O teste de generalização só tem genuínas (CASIA-Iris-Interval): mede BPCER em outro sensor, não APCER. "
    "Não há ataques sintéticos de outro método nem de outro sensor.",
    "O Interval tem outra resolução (320x280) e, depois do pré-processamento, outra faixa de preenchimento "
    "no quadro; parte de um BPCER alto nele pode vir dessa diferença de formato, e não da íris.",
    "As imagens sintéticas são arquivos digitais entregues direto ao detector; não houve apresentação a um "
    "sensor. O experimento é descritivo, de detecção de imagem sintética injetada; não é avaliação de detecção de "
    "vivacidade nem de ataques de apresentação segundo a ISO/IEC 30107-3, da qual se tomaram só as definições de "
    "APCER e BPCER. O detector não faz parte do fluxo de cadastro e verificação avaliado no E1 e no E2.",
    "Sintéticas derivadas de íris reais: segundo a descrição do CASIA-IrisV4 (a conferir na página oficial antes de "
    "citar), as texturas do Syn foram sintetizadas a partir de poucas íris do CASIA-IrisV1. A partição por classe "
    "sintética não garante independência entre treino e teste no nível da íris de origem; não há vínculo de "
    "identidade entre as classes do Syn e os indivíduos do Thousand (os códigos de teste das duas bases só "
    "coincidem porque a mesma permutação é aplicada a listas ordenadas).",
    "O BPCER no outro sensor depende da posição do limiar dentro do intervalo que a validação não determina "
    "(validação totalmente separada): a média entre folds mistura a deriva das genuínas do outro sensor com essa "
    "indeterminação (tabela de sensibilidade ao limiar).",
    "Intervalos de confiança: bootstrap percentil por indivíduo/classe sintética, dentro de cada fold. "
    "Com zero erros observados o intervalo degenera em [0; 0] e a tabela dá o limite superior exato "
    "calculado sobre o número de agrupamentos. Os testes dos folds são disjuntos, mas os treinos "
    "compartilham a maior parte dos indivíduos e das classes sintéticas: os folds não são réplicas "
    "independentes, e média e desvio padrão entre folds são descritivos.",
]


# --------------------------------------------------------------------------- #
# Formatação
# --------------------------------------------------------------------------- #
def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def fold_label(fold: int) -> str:
    """Rótulo do fold em tabelas e figuras: ``Fold k`` com k de 1 a ``n_folds`` (índice + 1)."""
    return f"Fold {int(fold) + 1}"


def pct(value: Any, digits: int = 2) -> str:
    """Taxa em [0, 1] -> percentual com vírgula decimal (``0,25``); ausente -> ``—``."""
    if _missing(value):
        return "—"
    return f"{100.0 * float(value):.{digits}f}".replace(".", ",")


def _pct_g(value: float) -> str:
    """Percentual sem zeros à direita (0.05 -> ``5``; 0.005 -> ``0,5``), para rótulos de alvos."""
    return f"{100.0 * float(value):g}".replace(".", ",")


def _num(value: Any, digits: int = 3) -> str:
    if _missing(value):
        return "—"
    return f"{float(value):.{digits}f}".replace(".", ",")


def _int(value: Any) -> str:
    return "—" if value is None else f"{int(value):,}".replace(",", ".")


def _with_ci(est: Mapping[str, Any] | None) -> str:
    """``estimativa [inf; sup]``; com zero erros acrescenta o limite superior exato (marcado com †)."""
    if est is None:
        return "—"
    text = f"{pct(est['estimate'])} [{pct(est['ci_low'])}; {pct(est['ci_high'])}]"
    bound = est.get("zero_error_upper_bound")
    if bound is not None:
        text += f" †≤ {pct(bound)}"
    return text


def _mean_std(values: Sequence[Any]) -> str:
    finite = np.array([float(v) for v in values if not _missing(v)], dtype=np.float64)
    if finite.size == 0:
        return "—"
    if finite.size == 1:
        return pct(finite[0])
    return f"{pct(finite.mean())} ± {pct(finite.std(ddof=1))}"


def _mean_range(values: Sequence[Any]) -> str:
    finite = np.array([float(v) for v in values if not _missing(v)], dtype=np.float64)
    if finite.size == 0:
        return "—"
    if finite.size == 1:
        return pct(finite[0])
    return f"{pct(finite.mean())} ± {pct(finite.std(ddof=1))} ({pct(finite.min())}–{pct(finite.max())})"


def jsonable(value: Any) -> Any:
    """Converte para JSON estrito: ``NaN``/infinito viram ``null``; arrays e Paths viram listas e texto."""
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _rule_label(rule: str) -> str:
    if rule == "eer":
        return "D-EER da validação"
    if rule.startswith("apcer_"):
        return f"APCER de validação ≤ {_pct_g(float(rule.split('_', 1)[1]))}%"
    return rule


_STAT_LABELS = {
    "mean": "Brilho médio",
    "std": "Contraste (desvio padrão)",
    "laplacian_var": "Nitidez (variância do Laplaciano)",
    "file_bytes": "Tamanho do arquivo (bytes)",
}


# --------------------------------------------------------------------------- #
# Sensibilidade ao limiar e leitura qualitativa (descritivas; nada muda a análise)
# --------------------------------------------------------------------------- #
#: AUC a partir da qual a leitura diz que o detector põe o outro sensor "sistematicamente" abaixo do
#: Thousand (só redação descritiva; não é regra de decisão).
SIMILARITY_AUC = 0.95


def _auc(positive: Any, negative: Any) -> float:
    """P(escore positivo > escore negativo) + 0,5 P(empate), só com valores finitos (Mann-Whitney)."""
    from scipy.stats import rankdata

    pos = np.asarray(positive, dtype=np.float64).ravel()
    neg = np.asarray(negative, dtype=np.float64).ravel()
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def threshold_sensitivity(analysis: Mapping[str, Any], scores: Mapping[str, Any]) -> dict[str, Any]:
    """Sensibilidade das taxas à posição do limiar principal dentro do intervalo equivalente da validação.

    O limiar principal fica no ponto médio de ``(lower, conservative]``, o intervalo de limiares que
    dão as mesmas decisões na validação (``e3_metrics.place_threshold``). Com a validação totalmente
    separada, esse intervalo é a margem vazia entre o maior escore de ataque e o menor escore genuíno
    da validação. Aqui as taxas de teste e do outro sensor são recalculadas, só como leitura
    descritiva, com o limiar nos dois extremos do intervalo (a análise e as tabelas principais não
    mudam). Também se registram a fração das genuínas do outro sensor dentro do intervalo e as AUC
    (Thousand de teste > outro sensor; outro sensor > ataques de teste).
    """
    from irisauth.metrics import pad

    rule = analysis["primary_rule"]
    thr = analysis["thresholds"][rule]
    nan_policy = analysis.get("nan_policy", "reject")
    score = np.asarray(scores["score"], dtype=np.float64).ravel()
    label = np.asarray(scores["label"]).astype(np.int64).ravel()
    part = np.asarray(scores["part"]).astype(str).ravel()
    lower, upper, midpoint = float(thr["lower"]), float(thr["conservative"]), float(thr["threshold"])
    finite = math.isfinite(lower) and math.isfinite(upper)
    positions = {"lower": lower, "midpoint": midpoint, "upper": upper} if finite else {"midpoint": midpoint}
    val_b, val_a = score[(part == "val") & (label == BONA_FIDE)], score[(part == "val") & (label == ATTACK)]
    test_b, test_a = score[(part == "test") & (label == BONA_FIDE)], score[(part == "test") & (label == ATTACK)]

    def finite_max(values: np.ndarray) -> float:
        values = values[np.isfinite(values)]
        return float(values.max()) if values.size else float("nan")

    def finite_min(values: np.ndarray) -> float:
        values = values[np.isfinite(values)]
        return float(values.min()) if values.size else float("nan")

    out: dict[str, Any] = {
        "fold": int(analysis["fold"]),
        "rule": rule,
        "lower": lower if finite else None,
        "midpoint": midpoint,
        "upper": upper if finite else None,
        "width": (upper - lower) if finite else None,
        "validation_separated": bool(thr.get("val_apcer") == 0.0 and thr.get("val_bpcer") == 0.0),
        "val_attack_max": finite_max(val_a),
        "val_bona_fide_min": finite_min(val_b),
        "test_attack_max": finite_max(test_a),
        "test": {
            "apcer": {k: float(pad.apcer(test_a, t, nan_policy)) for k, t in positions.items()},
            "bpcer": {k: float(pad.bpcer(test_b, t, nan_policy)) for k, t in positions.items()},
        },
        "generalization": {},
    }
    for dataset in analysis.get("generalization", {}):
        gen = score[part == f"gen:{dataset}"]
        values = gen[np.isfinite(gen)]
        out["generalization"][dataset] = {
            "bpcer": {k: float(pad.bpcer(gen, t, nan_policy)) for k, t in positions.items()},
            "in_interval": (float(np.mean((values >= lower) & (values < upper))) if finite and values.size
                            else None),
            "auc_bona_fide_test_vs_this": _auc(test_b, gen),
            "auc_this_vs_attack_test": _auc(gen, test_a),
        }
    return out


def _range_text(values: Sequence[Any], formatter) -> str:
    finite = [float(v) for v in values if not _missing(v)]
    if not finite:
        return "—"
    low, high = min(finite), max(finite)
    return formatter(low) if low == high else f"{formatter(low)} a {formatter(high)}"


def _span(values: Sequence[Any], formatter, unit: str = "") -> str:
    """``de X a Y<unidade>`` (ou só ``X<unidade>`` se todos iguais), com os valores finitos."""
    finite = [float(v) for v in values if not _missing(v)]
    if not finite:
        return "—"
    low, high = min(finite), max(finite)
    return f"{formatter(low)}{unit}" if low == high else f"de {formatter(low)}{unit} a {formatter(high)}{unit}"


def _fold_list(folds: Sequence[int]) -> str:
    labels = [fold_label(k) for k in folds]
    if len(labels) <= 1:
        return "".join(labels)
    return ", ".join(labels[:-1]) + " e " + labels[-1]


def qualitative_reading(
    analyses: Sequence[Mapping[str, Any]],
    sensitivity: Mapping[int, Mapping[str, Any]] | None = None,
    audit: Mapping[str, Any] | None = None,
) -> list[str]:
    """Leitura qualitativa do E3 (parágrafos em português), com os números lidos da análise.

    Descritiva, conforme ``docs/e3_opcional.md``, seção 5: mostra os folds um a um quando a média é
    puxada por um deles, trata o BPCER no outro sensor como sensível à posição do limiar quando a
    validação não o determina, e conclui de forma qualitativa. Nunca chama o E3 de avaliação de
    vivacidade nem de ataques de apresentação.
    """
    if not analyses:
        return []
    sensitivity = sensitivity or {}
    paragraphs: list[str] = []
    rule = analyses[0]["primary_rule"]
    points = [a["test"]["operating_points"].get(rule) for a in analyses]
    apcer = [p["apcer"] for p in points if p]
    if apcer:
        with_point = [a for a, p in zip(analyses, points) if p]
        errors = [int(e.get("n_errors") or 0) for e in apcer]
        totals = [int(e.get("n_images") or 0) for e in apcer]
        estimates = [e["estimate"] for e in apcer]
        per_fold = ", ".join(f"{fold_label(a['fold'])}: {e} de {_int(t)}" for a, e, t in zip(with_point, errors, totals))
        text = (f"No limiar principal, fixado na validação ({_rule_label(rule)}), o APCER de teste foi de "
                f"{_mean_std(estimates)}% entre folds ({_range_text(estimates, pct)}%; ataques aceitos por fold: "
                f"{per_fold}).")
        total = sum(errors)
        if len(apcer) > 1 and total > 0:
            worst = int(np.argmax(errors))
            fold = with_point[worst]["fold"]
            if errors[worst] > total / 2.0:
                sens = sensitivity.get(fold, {})
                text += (f" A média é puxada pelo {fold_label(fold)}, com {errors[worst]} dos {total} ataques aceitos")
                if sens and not _missing(sens.get("test_attack_max")) and not _missing(sens.get("val_attack_max")):
                    text += (f" (maior escore de ataque no teste: {_num(sens['test_attack_max'], 2)}; maior escore de "
                             f"ataque na validação: {_num(sens['val_attack_max'], 2)})")
                text += "; por isso os folds são mostrados um a um, e não só a média e o desvio padrão."
        paragraphs.append(text)
    gen_names = sorted({d for a in analyses for d in a["generalization"]})
    for dataset in gen_names:
        name = dataset.capitalize()
        main = [a["generalization"][dataset]["operating_points"].get(rule, {}).get("bpcer", {}).get("estimate")
                for a in analyses if dataset in a["generalization"]]
        text = (f"Genuínas de outro sensor ({name}): no mesmo limiar, o BPCER variou de {_range_text(main, pct)}% entre "
                f"folds ({_mean_std(main)}%).")
        sens = [sensitivity[a["fold"]] for a in analyses if a["fold"] in sensitivity]
        separated = [s for s in sens if s["validation_separated"] and s.get("width") is not None]
        if separated:
            widths = [s["width"] for s in separated]
            inside = [s["generalization"][dataset]["in_interval"] for s in separated]
            at_lower = [s["generalization"][dataset]["bpcer"].get("lower") for s in separated]
            at_upper = [s["generalization"][dataset]["bpcer"].get("upper") for s in separated]
            text += (f" A validação ficou totalmente separada em {len(separated)} de {len(sens)} folds; nesses, a margem "
                     f"vazia entre as classes mede {_span(widths, lambda v: _num(v, 2), ' logits')}, e "
                     f"{_span(inside, lambda v: pct(v, 1), '%')} das genuínas do {name} caem dentro dela. Com o limiar "
                     f"no maior escore de ataque da validação, o BPCER no {name} seria {_span(at_lower, lambda v: pct(v, 1), '%')} "
                     f"entre folds; com o limiar no menor escore genuíno da validação, {_span(at_upper, lambda v: pct(v, 1), '%')}. "
                     "A média mistura a deriva das genuínas do outro sensor com um limiar que a validação não "
                     "determina com precisão; não é uma propriedade estável do detector (tabela de sensibilidade ao "
                     "limiar).")
        paragraphs.append(text)
        aucs = [(s["fold"], s["generalization"][dataset]["auc_bona_fide_test_vs_this"]) for s in sens
                if dataset in s["generalization"]]
        aucs = [(f, v) for f, v in aucs if not _missing(v)]
        if aucs:
            high = [(f, v) for f, v in aucs if v >= SIMILARITY_AUC]
            low = [(f, v) for f, v in aucs if v < SIMILARITY_AUC]
            text = f"AUC (Thousand de teste > {name}): "
            if high:
                text += f"{_range_text([v for _f, v in high], lambda v: _num(v, 3))} em {len(high)} de {len(aucs)} folds"
                if low:
                    text += "; " + ", ".join(f"{_num(v, 3)} no {fold_label(f)}" for f, v in low)
                text += "."
            else:
                text += f"{_range_text([v for _f, v in aucs], lambda v: _num(v, 3))}."
            if len(high) > len(aucs) / 2.0:
                text += (f" Na maioria dos folds o detector pôs as genuínas do {name} sistematicamente abaixo das do "
                         "Thousand. É a assinatura prevista em docs/e3_opcional.md, seção 5: o detector aprendeu em "
                         "grande parte a semelhança com o Thousand, e não um critério de genuinidade que se transfira "
                         "para outro sensor.")
            else:
                text += (f" A assinatura de semelhança com o Thousand (AUC ≥ {_num(SIMILARITY_AUC, 2)}) não aparece na "
                         "maioria dos folds.")
            other = [s["generalization"][dataset]["auc_this_vs_attack_test"] for s in sens if dataset in s["generalization"]]
            other = [float(v) for v in other if not _missing(v)]
            if other:
                verb = "ficaram acima dos" if min(other) > 0.5 else "comparadas aos"
                text += (f" As genuínas do {name} {verb} ataques de teste: AUC ({name} > Syn de teste) de "
                         f"{_range_text(other, lambda v: _num(v, 3))}.")
            paragraphs.append(text)
    stats = sorted({s for a in analyses for s in a.get("controls", {})})
    if stats:
        best_name, best_mean, best_values = None, float("inf"), []
        for s in stats:
            values = [a["controls"][s]["test_d_eer"] for a in analyses if s in a.get("controls", {})]
            finite = [float(v) for v in values if not _missing(v)]
            if finite and float(np.mean(finite)) < best_mean:
                best_name, best_mean, best_values = s, float(np.mean(finite)), finite
        cnn = [a["test"]["curve"]["d_eer"]["estimate"] for a in analyses]
        if best_name is not None:
            stat_name = _STAT_LABELS.get(best_name, best_name).split(" (")[0].lower()
            text = (f"Controles de artefato: a estatística trivial mais informativa ({stat_name}) "
                    f"tem D-EER de teste de {_mean_range(best_values)}%, contra {_mean_std(cnn)}% da CNN.")
            if best_mean < 0.5:
                text += (" Uma estatística global alheia ao ataque já separa as bases acima do acaso (D-EER abaixo de "
                         "50%), ainda que a comparação com o D-EER da CNN siga a regra de leitura da seção 5 de "
                         "docs/e3_opcional.md (estatística trivial próxima da CNN).")
            if audit:
                sizes = []
                for dataset, info in audit.items():
                    fb = info.get("file_bytes") or {}
                    if fb.get("n"):
                        sizes.append(f"{dataset.capitalize()} {_num(float(fb['median']) / 1000.0, 1)} kB")
                if sizes:
                    text += f" Medianas do tamanho do arquivo: {'; '.join(sizes)}."
            text += (" Genuínas e ataques vêm de bases diferentes, e o teste repete as duas bases do treino: não se pode "
                     "afirmar que o detector reconhece a natureza sintética da imagem, e não propriedades de aquisição e "
                     "de processamento da base.")
            paragraphs.append(text)
    paragraphs.append(
        "Escopo: o E3 é um experimento descritivo de detecção de imagens sintéticas injetadas em formato digital, com "
        "um único método de síntese (CASIA-Iris-Syn) e sem apresentação a um sensor. Não é uma avaliação de detecção "
        "de vivacidade nem de ataques de apresentação segundo a ISO/IEC 30107-3, da qual se tomaram apenas as "
        "definições de APCER e BPCER. O detector não faz parte do fluxo de cadastro e verificação avaliado no E1 e "
        "no E2.")
    return paragraphs


def _sensitivity_table(analyses: Sequence[Mapping[str, Any]], sensitivity: Mapping[int, Mapping[str, Any]],
                       gen_names: Sequence[str]) -> dict | None:
    rows = []
    for a in analyses:
        s = sensitivity.get(a["fold"])
        if not s or s.get("width") is None:
            continue
        row = [fold_label(a["fold"]), "sim" if s["validation_separated"] else "não",
               f"{_num(s['lower'], 3)} a {_num(s['upper'], 3)}", _num(s["width"], 2), _num(s["midpoint"], 3)]
        row += [f"{pct(s['test']['apcer']['lower'])} / {pct(s['test']['apcer']['midpoint'])} / "
                f"{pct(s['test']['apcer']['upper'])}"]
        for d in gen_names:
            g = s["generalization"].get(d)
            if g is None:
                row += ["—", "—", "—", "—"]
                continue
            row += [pct(g["in_interval"], 1),
                    f"{pct(g['bpcer']['lower'], 1)} / {pct(g['bpcer']['midpoint'], 1)} / {pct(g['bpcer']['upper'], 1)}",
                    _num(g["auc_bona_fide_test_vs_this"], 3), _num(g["auc_this_vs_attack_test"], 3)]
        rows.append(row)
    if not rows:
        return None
    headers = ["Fold", "Validação separada?", "Intervalo equivalente na validação (logit)", "Largura (logit)",
               "Limiar usado (ponto médio)", "APCER teste: inferior / médio / superior"]
    for d in gen_names:
        name = d.capitalize()
        headers += [f"{name} dentro do intervalo", f"BPCER {name}: inferior / médio / superior",
                    f"AUC Thousand teste > {name}", f"AUC {name} > Syn teste"]
    return {
        "key": "sensibilidade_limiar",
        "title": "Sensibilidade ao limiar: taxas com o limiar nos extremos do intervalo de limiares equivalentes da "
                 "validação (descritivo); taxas em %",
        "headers": headers, "rows": rows,
        "notes": [FOLD_NOTE,
                  "Intervalo equivalente: limiares que dão as mesmas decisões na validação. Com a validação totalmente "
                  "separada, é a margem vazia entre o maior escore de ataque (extremo inferior) e o menor escore "
                  "genuíno (extremo superior) da validação; o limiar principal fica no ponto médio.",
                  "Leitura descritiva, fora do protocolo de análise: nada desta tabela muda o limiar, as taxas das "
                  "outras tabelas ou os IC. Uma fração grande das genuínas do outro sensor dentro do intervalo indica "
                  "que o BPCER nele depende de onde o limiar cai na margem, que a validação não determina.",
                  "AUC: probabilidade de um escore do primeiro grupo superar um do segundo (empates contam meio), com "
                  "todas as imagens do teste do fold e do outro sensor."],
    }


# --------------------------------------------------------------------------- #
# Tabelas
# --------------------------------------------------------------------------- #
def build_tables(
    analyses: Sequence[Mapping[str, Any]],
    audit: Mapping[str, Any] | None = None,
    sensitivity: Mapping[int, Mapping[str, Any]] | None = None,
) -> list[dict]:
    """Monta as tabelas como ``dict(key, title, headers, rows, notes)`` (texto já formatado).

    ``sensitivity`` (saída de :func:`threshold_sensitivity` por fold) acrescenta, logo depois da tabela
    do ponto principal, a tabela descritiva de sensibilidade ao limiar.
    """
    if not analyses:
        return []
    first = analyses[0]
    primary = first["primary_rule"]
    targets = list(first["apcer_targets"])
    gen_names = sorted({d for a in analyses for d in a["generalization"]})
    level = _pct_g(first["bootstrap"]["ci_level"])
    tables: list[dict] = []

    # 1) ponto de operação principal
    headers = ["Fold", "Limiar (logit)", "APCER validação", "BPCER validação",
               f"APCER teste [IC {level}%]", "Ataques aceitos (teste)", f"BPCER teste [IC {level}%]"]
    headers += [f"BPCER {d.capitalize()} [IC {level}%]" for d in gen_names]
    rows, columns = [], {"apcer": [], "bpcer": [], **{d: [] for d in gen_names}}
    accepted: list[tuple[int, int]] = []
    for a in analyses:
        thr = a["thresholds"][primary]
        point = a["test"]["operating_points"].get(primary)
        errors = point["apcer"].get("n_errors") if point else None
        if errors is not None:
            accepted.append((a["fold"], int(errors)))
        row = [fold_label(a["fold"]), _num(thr["threshold"]), pct(thr["val_apcer"]), pct(thr["val_bpcer"]),
               _with_ci(point["apcer"] if point else None),
               f"{_int(errors)} de {_int(point['apcer'].get('n_images'))}" if point and errors is not None else "—",
               _with_ci(point["bpcer"] if point else None)]
        columns["apcer"].append(point["apcer"]["estimate"] if point else None)
        columns["bpcer"].append(point["bpcer"]["estimate"] if point else None)
        for d in gen_names:
            est = a["generalization"].get(d, {}).get("operating_points", {}).get(primary, {}).get("bpcer")
            row.append(_with_ci(est))
            columns[d].append(est["estimate"] if est else None)
        rows.append(row)
    notes = [FOLD_NOTE,
             "Limiar escolhido só com a validação; teste e outro sensor avaliados com o limiar fixo.",
             "IC: bootstrap percentil por indivíduo (BPCER) ou classe sintética (APCER).",
             "† zero erros observados: o IC do bootstrap degenera; o valor após ≤ é o limite superior "
             "exato (Clopper-Pearson unilateral) sobre o número de agrupamentos."]
    if len(analyses) > 1:
        rows.append(["Média ± DP", "", "", "", _mean_range(columns["apcer"]),
                     _int(sum(e for _f, e in accepted)) + " no total" if accepted else "",
                     _mean_range(columns["bpcer"])]
                    + [_mean_range(columns[d]) for d in gen_names])
        total = sum(e for _f, e in accepted)
        if total > 0:
            fold, worst = max(accepted, key=lambda item: item[1])
            if worst > total / 2.0:
                notes.append(f"O APCER médio é puxado pelo {fold_label(fold)} ({worst} dos {total} ataques aceitos "
                             "no teste); leia os folds um a um, não só a média e o desvio padrão.")
        if gen_names:
            notes.append("O BPCER no outro sensor depende da posição do limiar dentro do intervalo que a validação "
                         "não determina (tabela de sensibilidade ao limiar); a média entre folds não é uma "
                         "propriedade estável do detector.")
    tables.append({
        "key": "ponto_principal",
        "title": f"Ponto de operação principal: limiar fixado na validação ({_rule_label(primary)}); taxas em %, "
                 "por fold e, na última linha, média ± DP entre folds (mínimo–máximo)",
        "headers": headers, "rows": rows,
        "notes": notes,
    })
    if sensitivity:
        table = _sensitivity_table(analyses, sensitivity, gen_names)
        if table is not None:
            tables.append(table)

    # 2) demais limiares fixados na validação
    rules = [r for r in first["thresholds"] if r != primary]
    if rules:
        headers = ["Regra do limiar (validação)", "APCER teste", "BPCER teste"] + [f"BPCER {d.capitalize()}" for d in gen_names]
        rows = []
        for rule in rules:
            pts = [a["test"]["operating_points"].get(rule) for a in analyses]
            row = [_rule_label(rule),
                   _mean_range([p["apcer"]["estimate"] if p else None for p in pts]),
                   _mean_range([p["bpcer"]["estimate"] if p else None for p in pts])]
            for d in gen_names:
                row.append(_mean_range([
                    a["generalization"].get(d, {}).get("operating_points", {}).get(rule, {}).get("bpcer", {}).get("estimate")
                    for a in analyses]))
            rows.append(row)
        tables.append({
            "key": "outros_limiares",
            "title": "Outros limiares fixados na validação; taxas em %, média ± DP entre folds (mínimo–máximo)",
            "headers": headers, "rows": rows,
            "notes": [f"Com um único fold a célula traz só o valor dele. ICs por fold em {METRICS_CSV}."],
        })

    # 3) grandezas de curva no teste
    curve_names = ["d_eer"] + [bpcer_at_apcer_name(t) for t in targets]
    headers = ["Fold", f"D-EER [IC {level}%]"] + [f"BPCER em APCER = {_pct_g(t)}% [IC {level}%]" for t in targets]
    rows = []
    for a in analyses:
        rows.append([fold_label(a["fold"])] + [_with_ci_plain(a["test"]["curve"].get(n)) for n in curve_names])
    if len(analyses) > 1:
        rows.append(["Média ± DP"] + [
            _mean_std([a["test"]["curve"].get(n, {}).get("estimate") for a in analyses]) for n in curve_names])
    tables.append({
        "key": "curva_teste",
        "title": "Grandezas de curva no teste (limiar determinado no próprio teste); taxas em %",
        "headers": headers, "rows": rows,
        "notes": ["Servem para comparar detectores (BPCER10, BPCER20, BPCER100); não são o desempenho de um "
                  "limiar fixado de antemão."],
    })

    # 4) controle: estatísticas triviais
    stats = sorted({s for a in analyses for s in a.get("controls", {})})
    if stats:
        rows = [["CNN do E3 (logit)", "—",
                 _mean_range([a["thresholds"]["eer"].get("val_d_eer") for a in analyses]),
                 _mean_range([a["test"]["curve"]["d_eer"]["estimate"] for a in analyses])]]
        for s in stats:
            entries = [a["controls"][s] for a in analyses if s in a.get("controls", {})]
            higher = {e["higher_means"] for e in entries}
            direction = {"bona_fide": "genuína", "attack": "ataque"}[next(iter(higher))] if len(higher) == 1 else "varia"
            rows.append([_STAT_LABELS.get(s, s), direction,
                         _mean_range([e["val_d_eer"] for e in entries]),
                         _mean_range([e["test_d_eer"] for e in entries])])
        tables.append({
            "key": "controle_estatisticas",
            "title": "Controle de artefatos: D-EER de estatísticas triviais da imagem usadas como detector; em %, "
                     "média ± DP entre folds (mínimo–máximo)",
            "headers": ["Escore", "Valor alto indica", "D-EER validação", "D-EER teste"], "rows": rows,
            "notes": ["Orientação de cada estatística escolhida na validação. Um D-EER baixo de uma estatística "
                      "trivial indica que as bases se separam por uma propriedade alheia ao ataque."],
        })

    # 5) auditoria dos arquivos
    if audit:
        rows = []
        for dataset, info in audit.items():
            sample = info["sample"]
            signatures = sample["jpeg_quantization_signatures"]
            rows.append([
                dataset, info["role"], _int(info["images"]),
                "; ".join(f"{k} ({_int(v)})" for k, v in info["resolutions"].items()),
                "; ".join(info["content_boxes"]),
                f"{_int(round(info['file_bytes']['median']))} ({_int(round(info['file_bytes']['p05']))}–"
                f"{_int(round(info['file_bytes']['p95']))})" if info["file_bytes"]["n"] else "—",
                "; ".join(f"{k} ({v})" for k, v in sorted(sample["formats"].items())) + " / "
                + "; ".join(f"{k} ({v})" for k, v in sorted(sample["modes"].items())),
                f"{len(signatures)} distinta(s) em {sample['n']} (média da tabela: {_num(sample['jpeg_quantization_mean'], 1)})",
            ])
        tables.append({
            "key": "auditoria_arquivos",
            "title": "Auditoria dos arquivos de cada base (propriedades que um detector pode usar como atalho)",
            "headers": ["Base", "Papel", "Imagens", "Resoluções", "Área útil no quadro (x0,y0,x1,y1)",
                        "Bytes: mediana (p5–p95)", "Formato / modo (amostra)", "Tabelas de quantização JPEG (amostra)"],
            "rows": rows,
            "notes": ["Média da tabela de quantização: quanto maior, mais forte a compressão JPEG."],
        })

    # 6) contagens
    headers = ["Fold", "Validação: genuínas", "Validação: ataques", "Teste: genuínas", "Teste: ataques"]
    headers += [f"{d.capitalize()}: genuínas" for d in gen_names]
    rows = []
    for a in analyses:
        def cell(c):
            return f"{_int(c['images'])} imagens / {_int(c['clusters'])} agrup."
        row = [fold_label(a["fold"]), cell(a["counts"]["val"]["bona_fide"]), cell(a["counts"]["val"]["attack"]),
               cell(a["counts"]["test"]["bona_fide"]), cell(a["counts"]["test"]["attack"])]
        row += [cell(a["generalization"][d]["counts"]) if d in a["generalization"] else "—" for d in gen_names]
        rows.append(row)
    tables.append({
        "key": "contagens", "title": "Imagens e agrupamentos (indivíduos ou classes sintéticas) por partição",
        "headers": headers, "rows": rows, "notes": [FOLD_NOTE],
    })
    return tables


def _with_ci_plain(est: Mapping[str, Any] | None) -> str:
    if est is None:
        return "—"
    return f"{pct(est['estimate'])} [{pct(est['ci_low'])}; {pct(est['ci_high'])}]"


def _header_lines(context: Mapping[str, Any]) -> list[str]:
    lines = [
        f"Perfil: {context['profile']}. Folds analisados: "
        f"{', '.join(fold_label(k) for k in context['folds']) or 'nenhum'}."
        + (f" Folds do protocolo sem resultado: {', '.join(fold_label(k) for k in context['missing_folds'])}."
           if context.get("missing_folds") else "")
        + f" {FOLD_NOTE}",
        "Escore do detector: logit da cabeça sigmoide (maior = mais provável genuína); decisão: genuína se "
        "escore ≥ limiar. APCER = ataques aceitos; BPCER = genuínas rejeitadas (definições da ISO/IEC 30107-3; "
        "não é avaliação de ataques de apresentação segundo a norma).",
        f"Genuínas: {context['bona_fide_dataset']}; ataques: {context['attack_dataset']} (uma única espécie); "
        f"outro sensor: {', '.join(context['generalization_datasets']) or 'nenhum'}.",
    ]
    return lines


def render_markdown(tables: Sequence[Mapping[str, Any]], context: Mapping[str, Any],
                    reading: Sequence[str] | None = None) -> str:
    """Tabelas em Markdown (pt-BR); ``reading`` (de :func:`qualitative_reading`) vira a seção de leitura."""
    out = ["# E3 (opcional): íris sintéticas como ataque — tabelas", ""]
    if context.get("synthetic_data"):
        out += [f"> **{SMOKE_WARNING}**", ""]
    out += _header_lines(context) + ["", f"Gerado em {context['generated_at']} por `{context['command']}`.", ""]
    for i, table in enumerate(tables, start=1):
        out += [f"## Tabela {i}. {table['title']}", ""]
        out.append("| " + " | ".join(table["headers"]) + " |")
        out.append("|" + "|".join(["---"] * len(table["headers"])) + "|")
        for row in table["rows"]:
            out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
        out.append("")
        for note in table["notes"]:
            out.append(f"- {note}")
        if table["notes"]:
            out.append("")
    if reading:
        out += ["## Leitura dos resultados (qualitativa)", ""]
        if context.get("synthetic_data"):
            out += ["_Perfil de fumaça: a leitura abaixo só confere o encanamento; não é resultado._", ""]
        for paragraph in reading:
            out += [paragraph, ""]
    out += ["## Limitações a declarar", ""] + [f"- {text}" for text in LIMITATIONS] + [""]
    return "\n".join(out)


_TEX_REPLACEMENTS = (
    ("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
    ("±", r"$\pm$"), ("≤", r"$\leq$"), ("≥", r"$\geq$"), ("†", r"$^{\dagger}$"), ("—", "---"), ("–", "--"),
    # 19/11/2026: o sinal de menos Unicode e os sinais de menor e maior saíam crus no .tex (revisão de
    # 19/11/2026, REP-13); vêm depois dos anteriores, que não produzem esses caracteres
    ("−", "$-$"), ("<", r"$<$"), (">", r"$>$"),
)


def _tex(text: Any) -> str:
    out = str(text)
    for old, new in _TEX_REPLACEMENTS:
        out = out.replace(old, new)
    return out


def render_latex(tables: Sequence[Mapping[str, Any]], context: Mapping[str, Any]) -> str:
    """Tabelas em LaTeX (``booktabs``; inclua com ``\\input``). Rótulos ``tab:e3-<chave>``."""
    out = ["% E3 (opcional): íris sintéticas como ataque. Requer \\usepackage{booktabs}.",
           f"% Gerado em {context['generated_at']} por: {context['command']}"]
    if context.get("synthetic_data"):
        out.append(f"% {SMOKE_WARNING}")
    prefix = "[FUMAÇA: NÃO É RESULTADO] " if context.get("synthetic_data") else ""
    for table in tables:
        columns = "l" + "r" * (len(table["headers"]) - 1)
        if table["key"] in ("auditoria_arquivos", "controle_estatisticas", "outros_limiares", "sensibilidade_limiar"):
            columns = "l" * len(table["headers"])
        out += ["", r"\begin{table}[htbp]", r"\centering", r"\small",
                rf"\caption{{{_tex(prefix + table['title'])}}}",
                rf"\label{{tab:e3-{table['key'].replace('_', '-')}}}",
                rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
                " & ".join(_tex(h) for h in table["headers"]) + r" \\", r"\midrule"]
        for row in table["rows"]:
            if row and row[0] == "Média ± DP":
                out.append(r"\midrule")
            out.append(" & ".join(_tex(c) for c in row) + r" \\")
        out += [r"\bottomrule", r"\end{tabular}"]
        if table["notes"]:
            out += [r"\par\smallskip", r"\footnotesize " + " ".join(_tex(n) for n in table["notes"])]
        out.append(r"\end{table}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #
def plot_pad_det(
    curves: Mapping[str, Mapping[str, Any]],
    path: str | Path,
    *,
    d_eer: Mapping[str, float] | None = None,
    title: str | None = None,
    limits: tuple[float, float] = (1e-3, 0.5),
) -> list[Path]:
    """DET de detecção de ataque: BPCER x APCER em eixos de desvio normal (PDF e PNG).

    ``curves``: ``{rótulo: saída de irisauth.metrics.biometric.det_points(genuínas, ataques)}``
    (``fmr`` é o APCER e ``fnmr`` o BPCER). Mesmo estilo de
    ``irisauth.metrics.plots.plot_det``, que tem os rótulos de eixo de
    FMR/FNMR fixos; por isso a figura do E3 é desenhada aqui com os auxiliares
    daquele módulo. Uma curva com separação completa (APCER ou BPCER nulos em
    todos os pontos) fica fora da área desenhada; a legenda informa isso.
    """
    import matplotlib
    from scipy.special import ndtri

    from irisauth.metrics import plots

    if not curves:
        raise ValueError("nenhuma curva informada")
    if len(curves) > len(plots.SERIES_STYLES):
        raise ValueError(f"no máximo {len(plots.SERIES_STYLES)} curvas por figura")
    lo, hi = limits
    if not (0 < lo < hi < 1):
        raise ValueError("limits deve satisfazer 0 < mínimo < máximo < 1")
    fig, ax = plots._new_figure((4.6, 5.0))
    floor = lo / 4.0
    with matplotlib.rc_context(plots._RC):
        z_lo, z_hi = float(ndtri(lo)), float(ndtri(hi))
        ax.plot([z_lo, z_hi], [z_lo, z_hi], color=plots._MUTED, linewidth=0.6, linestyle=(0, (1, 3)),
                label="APCER = BPCER", zorder=1)
        for (label, curve), style in zip(curves.items(), plots.SERIES_STYLES):
            apcer = np.asarray(curve["fmr"], dtype=np.float64).ravel()
            bpcer = np.asarray(curve["fnmr"], dtype=np.float64).ravel()
            x = ndtri(np.clip(apcer, floor, 1 - floor))
            y = ndtri(np.clip(bpcer, floor, 1 - floor))
            visible = (x >= z_lo) & (x <= z_hi) & (y >= z_lo) & (y <= z_hi)
            marks = np.flatnonzero(visible)
            if marks.size > 7:
                marks = marks[plots._thin(x[marks], y[marks], 7)]
            text = str(label)
            if d_eer is not None and label in d_eer and np.isfinite(d_eer[label]):
                text += f" (D-EER = {plots.format_percent(round(float(d_eer[label]), 4))})"
            if not np.any((apcer > 0) & (bpcer > 0)):
                text += "; separação completa, fora da área"
            ax.plot(x, y, color=style["color"], linestyle=style["linestyle"], linewidth=1.5,
                    marker=style["marker"], markersize=4.5, markevery=marks.tolist(),
                    markerfacecolor="white", markeredgewidth=1.0, label=text, zorder=3)
        ticks = [t for t in plots._DET_TICKS if lo <= t <= hi]
        ax.set_xticks(ndtri(ticks), [plots.format_percent(t) for t in ticks])
        ax.set_yticks(ndtri(ticks), [plots.format_percent(t) for t in ticks])
        ax.set_xlim(z_lo, z_hi)
        ax.set_ylim(z_lo, z_hi)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.set_xlabel("Ataques aceitos como genuínos — APCER")
        ax.set_ylabel("Genuínas rejeitadas como ataque — BPCER")
        if title:
            ax.set_title(title)
        plots._legend_below(fig, ax)
    return plots.save_figure(fig, path)


def _figures(out_dir: Path, analyses, scores_by_fold, context) -> list[Path]:
    from irisauth.metrics import biometric as bio
    from irisauth.metrics import plots

    fig_dir = out_dir / "fig"
    written: list[Path] = []
    # O exportador de PDF do matplotlib registra dezenas de linhas INFO do fontTools por figura.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    tag = "\n[FUMAÇA: não é resultado]" if context.get("synthetic_data") else ""
    curves, d_eers, smallest = {}, {}, None
    for a in analyses[: len(plots.SERIES_STYLES)]:
        s = scores_by_fold[a["fold"]]
        part, label, score = (np.asarray(s[k]) for k in ("part", "label", "score"))
        test = part.astype(str) == "test"
        name = fold_label(a["fold"])
        curves[name] = bio.det_points(score[test & (label == BONA_FIDE)], score[test & (label == ATTACK)],
                                      a["nan_policy"], max_points=4000)
        d_eers[name] = a["test"]["curve"]["d_eer"]["estimate"]
        sizes = [a["counts"]["test"]["bona_fide"]["images"], a["counts"]["test"]["attack"]["images"]]
        smallest = min(sizes + ([smallest] if smallest is not None else []))
    if curves:
        # Eixos: de 0,1% (ou 1% com menos de 1.000 imagens em um dos lados) até 50%; se algum
        # detector está perto do acaso, o eixo vai até 99% para a curva aparecer.
        worst = max((v for v in d_eers.values() if math.isfinite(v)), default=0.0)
        limits = (1e-3 if smallest >= 1000 else 1e-2, 0.5 if worst <= 0.25 else 0.99)
        written += plot_pad_det(curves, fig_dir / "e3_det", d_eer=d_eers, limits=limits,
                                title="E3: genuínas x sintéticas no teste" + tag)
    for a in analyses:
        s = scores_by_fold[a["fold"]]
        tag_file = layout.rep_tag(a["fold"])
        part, label, score = (np.asarray(s[k]) for k in ("part", "label", "score"))
        part = part.astype(str)
        threshold = a["thresholds"][a["primary_rule"]]["threshold"]
        attack = score[(part == "test") & (label == ATTACK)]
        common = {"threshold": threshold if math.isfinite(threshold) else None,
                  "xlabel": "Escore do detector (logit; maior = mais provável genuína)"}
        try:
            written += plots.plot_score_histograms(
                score[(part == "test") & (label == BONA_FIDE)], attack, fig_dir / f"e3_escores_{tag_file}",
                labels=("Genuínas (teste)", "Sintéticas (teste)"),
                title=f"E3, {fold_label(a['fold'])}: escores no teste" + tag, **common)
            for dataset in a["generalization"]:
                written += plots.plot_score_histograms(
                    score[part == f"gen:{dataset}"], attack, fig_dir / f"e3_escores_{dataset}_{tag_file}",
                    labels=(f"Genuínas ({dataset.capitalize()}, outro sensor)", "Sintéticas (teste)"),
                    title=f"E3, {fold_label(a['fold'])}: genuínas de outro sensor" + tag, **common)
        except ValueError as exc:  # sem escores válidos em um dos lados: a figura não se aplica
            log.warning("E3: figura de escores do fold %s não gerada: %s", a["fold"], exc)
    return written


# --------------------------------------------------------------------------- #
# Escrita
# --------------------------------------------------------------------------- #
def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if _missing(row.get(k)) else row.get(k)) for k in columns})
    tmp.replace(path)


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _project_root_of(path: Path) -> Path | None:
    """Ancestral de ``path`` que contém ``pyproject.toml`` (a raiz do projeto, como em ``irisauth.config``)."""
    path = Path(path).resolve()
    for parent in (path, *path.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return None


def _project_relative(path: Any, root: Path | None) -> str:
    """``path`` relativo a ``root`` (notação POSIX) quando fica dentro dela; senão, o caminho como está."""
    if root is None:
        return str(path)
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return str(path)


def write_report(
    out_dir: Path,
    analyses: Sequence[Mapping[str, Any]],
    scores_by_fold: Mapping[int, Mapping[str, Any]],
    context: Mapping[str, Any],
    audit: Mapping[str, Any] | None = None,
    figures: bool = True,
) -> dict[str, Any]:
    """Grava tabelas, figuras e resumo em ``out_dir`` e devolve o resumo (dict).

    ``scores_by_fold``: escores de cada fold analisado (chave = índice do fold).
    ``context``: ``profile``, ``synthetic_data``, ``folds``, ``missing_folds``,
    ``bona_fide_dataset``, ``attack_dataset``, ``generalization_datasets``,
    ``command``, ``settings`` e extras que vão para o JSON.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    context = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **context}
    analyses = sorted(analyses, key=lambda a: a["fold"])
    rows = [row for a in analyses for row in metric_rows(a)]
    summary_rows = aggregate_folds([r for r in rows if r["scope"] != "val"])
    profile_column = [{"profile": context["profile"], **r} for r in rows]
    _write_csv(out_dir / METRICS_CSV, ["profile"] + ROW_COLUMNS, profile_column)
    _write_csv(out_dir / SUMMARY_CSV,
               ["profile", "scope", "threshold_rule", "metric", "n_folds_used", "mean", "std", "min", "max"],
               [{"profile": context["profile"], **r} for r in summary_rows])
    sensitivity = {a["fold"]: threshold_sensitivity(a, scores_by_fold[a["fold"]])
                   for a in analyses if a["fold"] in scores_by_fold}
    reading = qualitative_reading(analyses, sensitivity, audit)
    tables = build_tables(analyses, audit, sensitivity)
    _write_text(out_dir / "e3_tabelas.md", render_markdown(tables, context, reading))
    _write_text(out_dir / "e3_tabelas.tex", render_latex(tables, context))
    written = _figures(out_dir, analyses, scores_by_fold, context) if figures and analyses else []
    summary = {
        "experiment": "E3 (opcional): íris sintéticas (CASIA-Iris-Syn) como ataque",
        "warning": SMOKE_WARNING if context.get("synthetic_data") else None,
        **{k: v for k, v in context.items()},
        "score": "logit da cabeça sigmoide; maior = mais provável genuína; genuína se escore >= limiar",
        "metrics_standard": ("definições de APCER e BPCER da ISO/IEC 30107-3; uma única espécie de ataque; não é "
                             "avaliação de ataques de apresentação nem de vivacidade segundo a norma"),
        "per_fold": list(analyses),
        "across_folds": summary_rows,
        "across_folds_note": ("média/DP/mín/máx descritivos; os testes dos folds são disjuntos, mas os "
                              "treinos compartilham indivíduos e classes sintéticas (os folds não são "
                              "réplicas independentes)"),
        "artifact_audit": audit,
        "threshold_sensitivity": {str(k): v for k, v in sensitivity.items()},
        "threshold_sensitivity_note": ("descritivo, fora do protocolo de análise: taxas com o limiar nos extremos do "
                                       "intervalo de limiares equivalentes da validação; nada muda o limiar principal"),
        "reading": reading,
        "limitations": LIMITATIONS,
        # caminhos relativos à raiz do projeto (19/11/2026): o resumo não depende da pasta em que o projeto está
        "files": sorted(_project_relative(p, _project_root_of(out_dir)) for p in [
            out_dir / METRICS_CSV, out_dir / SUMMARY_CSV,
            out_dir / "e3_tabelas.md", out_dir / "e3_tabelas.tex", *written]),
    }
    _write_text(out_dir / "e3_summary.json", json.dumps(jsonable(summary), indent=2, ensure_ascii=False) + "\n")
    return summary
