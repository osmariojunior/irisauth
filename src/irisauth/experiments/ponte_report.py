"""Experimento-ponte: relatório (comparação com o notebook da prova de conceito e com o artigo).

    python -m irisauth.experiments.ponte_report --config configs/smoke.yaml

Lê as métricas gravadas por ``irisauth.experiments.ponte_run`` (``<results>/ponte/semente<S>/metricas.json``)
e produz, em ``<results>/ponte/``:

* ``ponte_summary.json``: todos os números, as referências do notebook e do artigo e as notas obrigatórias;
* ``ponte_relatorio.md``: as tabelas, a leitura obrigatória (conjunto fechado) e as diferenças inevitáveis;
* ``csv/ponte_metricas.csv``: tabela "tidy" (semente, modelo, métrica, estimativa, IC; ponto decimal);
* ``tabelas/tab_ponte_{comparacao,sementes,particao}.{md,tex}`` (vírgula decimal, legendas em português);
* ``figuras/fig_ponte_treino_semente<S>.{pdf,png}``: acurácia e perda de treino e de validação por época.

**Leitura obrigatória** (``ponte_run.CLOSED_SET_NOTE``, repetida no JSON, no relatório, nas notas das tabelas
e no título das figuras): é identificação em conjunto FECHADO, com todas as identidades vistas no treino; não
é comparável ao EER de verificação em conjunto aberto do E1. Tudo aqui é exploratório e descritivo.

Referências (``NOTEBOOK_REFERENCE`` e ``ARTICLE_REFERENCE``): os valores do notebook foram lidos das saídas
gravadas nas células (log do ``fit``, ``evaluate`` e torchmetrics); os do artigo, do texto (seção 6.1). Só a
acurácia de teste do artigo (92,5%) coincide com o notebook; acurácia de treino (94,3%), precisão (90,7%),
revocação (90,2%) e F1 (90,4%) do artigo NÃO são reproduzíveis pelo notebook e aparecem marcados como tal
(``docs/contexto/preliminary_paper.md``).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.experiments import common
from irisauth.experiments.common import fmt_int, fmt_num, fmt_pct
from irisauth.experiments.ponte_run import (
    CLOSED_SET_NOTE,
    EVAL_MODELS,
    EXPLORATORY_NOTE,
    META_FILENAME,
    METRICS_FILENAME,
    MODEL_BEST,
    MODEL_FINAL,
    MODEL_LABELS,
    NONDETERMINISM_NOTE,
    NOTEBOOK_PATH,
    NOTEBOOK_SEED,
    TASK,
    UNAVOIDABLE_DIFFERENCES,
    load_ponte_data,
    ponte_results_dir,
    ponte_settings,
    run_dir,
    run_fingerprint_payload,
    run_results_dir,
    seed_tag,
)
from irisauth.models.train import fingerprint_of

log = logging.getLogger("irisauth.experiments.ponte_report")

__all__ = [
    "NOTEBOOK_REFERENCE", "ARTICLE_REFERENCE", "NOT_REPRODUCIBLE", "REFERENCE_SOURCES", "COMPARISON_ROWS",
    "MACRO_CONVENTION_NOTE", "NOT_PAIRED_NOTE", "collect", "build_summary", "macro_conventions",
    "identical_to_train", "prediction_checks", "reading_paragraphs", "build_tables", "report", "main",
]

# Saídas gravadas nas células do notebook (docs/referencias/Iris_recognition_poc.ipynb): partição (célula 23),
# log do fit (célula 33: 79 épocas; última época; reduções da taxa), evaluate (célula 38) e torchmetrics
# (célula 46, média padrão "micro").
NOTEBOOK_REFERENCE: dict[str, Any] = {
    "test_accuracy": 0.925,
    "test_loss": 0.6910,
    "precision_micro": 0.925,
    "recall_micro": 0.925,
    "last_train_accuracy": 0.9937,
    "last_val_accuracy": 0.9360,
    "last_val_loss": 0.5038,
    "epochs_done": 79,
    "best_val_loss_epoch": 69,
    "best_val_loss": 0.4896,
    "lr_reduction_epochs": [53, 76],
    "n_train": 16000,
    "n_val": 2000,
    "n_test": 2000,
    "n_classes": 2000,
    "params": 3_702_224,
}
# Texto do artigo preliminar (seção 6.1; docs/contexto/preliminary_paper.md) e da qualificação (5.1).
ARTICLE_REFERENCE: dict[str, Any] = {
    "test_accuracy": 0.925,
    "last_train_accuracy": 0.943,
    "precision": 0.907,
    "recall": 0.902,
    "f1": 0.904,
    "epochs_done": 100,
}
# Valores do artigo que o notebook não reproduz.
NOT_REPRODUCIBLE: tuple[str, ...] = ("last_train_accuracy", "precision", "recall", "f1", "epochs_done")
REFERENCE_SOURCES: dict[str, str] = {
    "notebook": f"{NOTEBOOK_PATH}: saídas gravadas das células 23 (partição), 33 (log do fit), 38 (evaluate) "
                "e 46 (torchmetrics com a média padrão, micro)",
    "article": "artigo preliminar, seção 6.1 ('averaged over 1,000 classes', sem dizer qual média), e "
               "texto do projeto, seção 5.1",
}
ARTICLE_NOTE = (
    "Artigo: só a acurácia de teste (92,5%) coincide com o notebook. Acurácia de treino 94,3%, precisão 90,7%, "
    "revocação 90,2%, F1 90,4% ('média sobre 1.000 classes', sem dizer qual média) e 100 épocas NÃO são "
    "reproduzíveis pelo notebook (marcados com *). O notebook tem 2.000 classes, parou na época 79, terminou com "
    "acurácia de treino de 99,37% e calculou só precisão e revocação micro (iguais à acurácia)."
)
# (chave, rótulo, tipo, chave no notebook, chave no artigo). Tipos: rate (percentual), num, int, epochs, list.
COMPARISON_ROWS: tuple[tuple[str, str, str, str | None, str | None], ...] = (
    ("accuracy", "Acurácia de teste (top-1)", "rate", "test_accuracy", "test_accuracy"),
    ("log_loss", "Perda de teste (entropia cruzada)", "num", "test_loss", None),
    ("precision_micro", "Precisão micro (padrão do torchmetrics)", "rate", "precision_micro", None),
    ("recall_micro", "Revocação micro (padrão do torchmetrics)", "rate", "recall_micro", None),
    ("precision_macro", "Precisão macro (classes com imagem de teste)", "rate", None, "precision"),
    ("recall_macro", "Revocação macro (classes com imagem de teste)", "rate", None, "recall"),
    ("f1_macro", "F1 macro (classes com imagem de teste)", "rate", None, "f1"),
    ("precision_weighted", "Precisão ponderada", "rate", None, None),
    ("recall_weighted", "Revocação ponderada", "rate", None, None),
    ("f1_weighted", "F1 ponderada", "rate", None, None),
    ("top_k_accuracy", "Acurácia top-5", "rate", None, None),
    ("last_train_accuracy", "Acurácia de treino (última época)", "rate", "last_train_accuracy", "last_train_accuracy"),
    ("last_val_accuracy", "Acurácia de validação (última época)", "rate", "last_val_accuracy", None),
    ("epochs_done", "Épocas treinadas", "int", "epochs_done", "epochs_done"),
    ("best_val_loss_epoch", "Época de menor perda de validação", "int", "best_val_loss_epoch", None),
    ("lr_reduction_epochs", "Épocas com redução da taxa", "list", "lr_reduction_epochs", None),
)
_TRAINING_KEYS = ("last_train_accuracy", "last_val_accuracy", "epochs_done", "best_val_loss_epoch",
                  "lr_reduction_epochs")
STOP_LABELS = {"early_stopping": "parada antecipada", "max_epochs": "limite de épocas"}


# ----------------------------------------------------------------------------
# Leitura
# ----------------------------------------------------------------------------

def collect(cfg, settings: Mapping | None = None) -> tuple[dict[int, dict], list[str]]:
    """Métricas das sementes de ``ponte.seeds`` que estão prontas e conferem com a configuração atual.

    Uma semente cujo ``metricas.json`` foi calculado com outra impressão digital (outra configuração ou outros
    dados) fica de fora, com um aviso. Devolve ``({semente: métricas}, avisos)``.
    """
    settings = settings or ponte_settings(cfg)
    warnings_: list[str] = []
    runs: dict[int, dict] = {}
    data = None
    for seed in settings["seeds"]:
        path = run_results_dir(cfg, seed) / METRICS_FILENAME
        metrics = common.read_json(path)
        if metrics is None:
            warnings_.append(f"semente {seed}: métricas ausentes ({path}); fora do relatório")
            continue
        if data is None:
            data = load_ponte_data(cfg, settings, load_images=False)
        expected = fingerprint_of(run_fingerprint_payload(cfg, settings, seed, data))
        if metrics.get("fingerprint") != expected:
            warnings_.append(
                f"semente {seed}: as métricas são de outra configuração/dados (impressão digital "
                f"{str(metrics.get('fingerprint'))[:16]} != {expected[:16]}); fora do relatório"
            )
            continue
        meta = common.read_json(run_dir(cfg, seed) / META_FILENAME) or {}
        if meta.get("fingerprint") != metrics.get("fingerprint") or meta.get("finished_at") != metrics.get("model_finished_at"):
            warnings_.append(
                f"semente {seed}: as métricas não correspondem ao modelo gravado em {run_dir(cfg, seed)} (modelo "
                "ausente ou treinado de novo depois da avaliação); rode ponte_run de novo; fora do relatório"
            )
            continue
        runs[int(seed)] = metrics
    base = ponte_results_dir(cfg)
    known = {seed_tag(s) for s in settings["seeds"]}
    if base.is_dir():
        for extra in sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("semente")):
            if extra not in known:
                warnings_.append(f"{extra}: semente fora de ponte.seeds; não analisada")
    return runs, warnings_


# ----------------------------------------------------------------------------
# Resumo
# ----------------------------------------------------------------------------

def _value(metrics: Mapping, key: str, model: str = MODEL_FINAL) -> Any:
    """Valor de uma linha da comparação para uma semente (métricas do teste ou campo do treino)."""
    if key in _TRAINING_KEYS:
        return metrics["training"].get(key)
    return metrics["models"][model]["metrics"].get(key)


def build_summary(cfg, runs: Mapping[int, dict], warnings_: Sequence[str], settings: Mapping) -> dict:
    from irisauth.metrics.stats import summarize

    info = common.profile_info(cfg)
    reference_seed = NOTEBOOK_SEED if NOTEBOOK_SEED in runs else (min(runs) if runs else None)
    across: dict[str, dict] = {}
    for model in EVAL_MODELS:
        across[model] = {}
        for key, _label, kind, _nb, _ar in COMPARISON_ROWS:
            if kind == "list":
                continue
            values = [_value(m, key, model) for m in runs.values()]
            across[model][key] = summarize([np.nan if v is None else float(v) for v in values])
    notes = []
    if reference_seed is not None and reference_seed != NOTEBOOK_SEED:
        notes.append(f"a semente do notebook ({NOTEBOOK_SEED}) não está entre as concluídas; a coluna da semente "
                     f"de referência usa a semente {reference_seed}")
    if len(runs) < len(settings["seeds"]):
        notes.append(f"análise PARCIAL: {len(runs)} de {len(settings['seeds'])} sementes concluídas")
    return {
        "task": TASK,
        "exploratory": True,
        "closed_set": True,
        "closed_set_note": CLOSED_SET_NOTE,
        "exploratory_note": EXPLORATORY_NOTE,
        "nondeterminism_note": NONDETERMINISM_NOTE,
        "article_note": ARTICLE_NOTE,
        "profile": info["profile"],
        "is_result": info["is_result"],
        "aviso": info["warning"],
        "caption_suffix": info["caption_suffix"],
        "figure_tag": info["figure_tag"],
        "generated_at": common.now_iso(),
        "seeds_planned": list(settings["seeds"]),
        "seeds_done": sorted(runs),
        "partial": len(runs) < len(settings["seeds"]),
        "reference_seed": reference_seed,
        "primary_model": MODEL_FINAL,
        "models": {m: MODEL_LABELS[m] for m in EVAL_MODELS},
        "notebook_reference": NOTEBOOK_REFERENCE,
        "article_reference": ARTICLE_REFERENCE,
        "article_not_reproducible": list(NOT_REPRODUCIBLE),
        "reference_sources": REFERENCE_SOURCES,
        "per_seed": {str(s): runs[s] for s in sorted(runs)},
        "across_seeds": across,
        "differences_from_notebook": sorted({d for m in runs.values() for d in m.get("differences_from_notebook", [])}),
        "unavoidable_differences": list(UNAVOIDABLE_DIFFERENCES),
        "warnings": list(warnings_),
        "notes": notes,
    }


# ----------------------------------------------------------------------------
# Conferências descritivas a partir das predições gravadas (nada é reavaliado)
# ----------------------------------------------------------------------------

MACRO_CONVENTION_NOTE = (
    "Convenção das médias macro: a principal (a de metricas.json) é a média sobre as classes com imagem de teste; "
    "o padrão do scikit-learn (precision_recall_fscore_support sem labels, zero_division=0) inclui também as "
    "classes previstas que não têm imagem de teste, com precisão, revocação e F1 nulas, e por isso dá valores "
    "menores. As duas aparecem lado a lado. Com a partição aleatória por imagem, a maioria das classes tem poucas "
    "imagens de teste, e as médias macro são ruidosas."
)
NOT_PAIRED_NOTE = (
    "A mesma semente não reproduz o conjunto de teste do notebook: o notebook embaralhou os índices na ordem de "
    "os.listdir no Kaggle (não registrada), e aqui a ordem é a do manifesto. A comparação com os 92,5% do "
    "notebook não é pareada; estar dentro do IC indica só compatibilidade."
)


def macro_conventions(y_true: Sequence[Any], y_pred: Sequence[Any]) -> dict[str, Any]:
    """Precisão, revocação e F1 macro nas duas convenções, a partir dos rótulos por imagem.

    ``present``: média sobre as classes com imagem de teste (a de ``ponte_run.classification_metrics``);
    ``sklearn``: média sobre as classes do teste UNIÃO as previstas (padrão do scikit-learn com
    ``zero_division=0``). Também devolve as contagens de classes, a fração das predições em classes sem
    imagem de teste e a distribuição do número de imagens de teste por classe.
    """
    y = np.asarray([str(v) for v in y_true])
    yp = np.asarray([str(v) for v in y_pred])
    if y.size == 0 or y.shape != yp.shape:
        raise ValueError("rótulos verdadeiros e preditos precisam ter o mesmo tamanho (> 0)")
    labels = np.unique(np.concatenate([y, yp]))
    index = {c: i for i, c in enumerate(labels.tolist())}
    yi = np.fromiter((index[v] for v in y.tolist()), dtype=np.int64, count=y.size)
    pi = np.fromiter((index[v] for v in yp.tolist()), dtype=np.int64, count=yp.size)
    c = labels.size
    support = np.bincount(yi, minlength=c).astype(np.float64)
    predicted = np.bincount(pi, minlength=c).astype(np.float64)
    tp = np.bincount(yi[yi == pi], minlength=c).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros(c), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(c), where=support > 0)
    denom = support + predicted
    f1 = np.divide(2.0 * tp, denom, out=np.zeros(c), where=denom > 0)
    present = support > 0
    per_class = support[present]
    return {
        "n_images": int(y.size),
        "n_classes_with_test": int(present.sum()),
        "n_classes_union": int(c),
        "predicted_outside_support": float(predicted[~present].sum() / y.size),
        "test_images_per_class": {"min": int(per_class.min()), "median": float(np.median(per_class)),
                                  "max": int(per_class.max()),
                                  "share_classes_1_to_3": float(np.mean(per_class <= 3))},
        "present": {"precision_macro": float(precision[present].mean()), "recall_macro": float(recall[present].mean()),
                    "f1_macro": float(f1[present].mean())},
        "sklearn": {"precision_macro": float(precision.mean()), "recall_macro": float(recall.mean()),
                    "f1_macro": float(f1.mean())},
    }


def identical_to_train(image_ids: Sequence[str], class_ids: Sequence[str], content_sha256: Sequence[str],
                       train: Sequence[int], test: Sequence[int]) -> dict[str, list[str]]:
    """Imagens de teste cujo arquivo é idêntico (mesmo ``content_sha256``) ao de uma imagem de treino.

    Devolve ``{"same_class": [image_id, ...], "any_class": [image_id, ...]}`` (na ordem do teste).
    """
    ids = np.asarray(image_ids).astype(str)
    classes = np.asarray(class_ids).astype(str)
    hashes = np.asarray(content_sha256).astype(str)
    train = np.asarray(train, dtype=np.int64)
    by_hash = set(hashes[train].tolist())
    by_pair = set(zip(hashes[train].tolist(), classes[train].tolist()))
    same, anyc = [], []
    for i in np.asarray(test, dtype=np.int64).tolist():
        if hashes[i] in by_hash:
            anyc.append(str(ids[i]))
            if (hashes[i], classes[i]) in by_pair:
                same.append(str(ids[i]))
    return {"same_class": same, "any_class": anyc}


def _read_predictions(path: Path) -> list[dict[str, str]]:
    import csv

    with Path(path).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "1", "sim")


def prediction_checks(cfg, runs: Mapping[int, Mapping], settings: Mapping, data=None) -> dict[str, dict]:
    """Conferências descritivas por semente e modelo, a partir de ``predicoes_teste_<modelo>.csv``.

    Para cada semente: as médias macro nas duas convenções (:func:`macro_conventions`), as imagens de teste
    idênticas a uma de treino da mesma classe (:func:`identical_to_train`, partição refeita por
    ``notebook_split``) e a acurácia sem elas. Nada é reavaliado: só lê as predições gravadas e o manifesto.
    Uma semente sem o CSV fica de fora (com ``error``).
    """
    from irisauth.experiments.ponte_run import notebook_split

    out: dict[str, dict] = {}
    if not runs:
        return out
    if data is None:
        data = load_ponte_data(cfg, settings, load_images=False)
    for seed, metrics in sorted(runs.items()):
        split = notebook_split(data.n_images, int(seed), settings["train_fraction"], settings["val_fraction"])
        identical = identical_to_train(data.image_ids, data.class_ids, data.content_sha256, split["train"],
                                       split["test"])
        entry: dict[str, Any] = {"identical_same_class": len(identical["same_class"]),
                                 "identical_any_class": len(identical["any_class"]),
                                 "identical_image_ids": identical["same_class"], "models": {}}
        same = set(identical["same_class"])
        for model in EVAL_MODELS:
            path = run_results_dir(cfg, seed) / f"predicoes_teste_{model}.csv"
            if not path.is_file():
                stored = (metrics.get("models", {}).get(model) or {}).get("predictions_csv")
                if stored:   # absoluto (execuções antigas) ou relativo à raiz do projeto (desde 19/11/2026)
                    path = Path(stored)
                    if not path.is_absolute() and cfg is not None:
                        path = Path(cfg.project_root) / path
            if not path.is_file():
                entry["models"][model] = {"error": f"predições ausentes ({path})"}
                continue
            rows = _read_predictions(path)
            conventions = macro_conventions([r["true_class"] for r in rows], [r["pred_class"] for r in rows])
            correct = np.array([_truthy(r["correct"]) for r in rows], dtype=bool)
            keep = np.array([r["image_id"] not in same for r in rows], dtype=bool)
            entry["models"][model] = {
                **conventions,
                "accuracy": float(correct.mean()),
                "identical_correct": int((correct & ~keep).sum()),
                "accuracy_without_identical": float(correct[keep].mean()) if keep.any() else None,
                "n_without_identical": int(keep.sum()),
            }
        out[str(seed)] = entry
    return out


def _round_half_up(value: float, digits: int) -> str:
    """Percentual com ``digits`` casas, arredondado para cima no meio (93,55 -> 93,6), com vírgula."""
    from decimal import ROUND_HALF_UP, Decimal

    exact = Decimal(repr(round(float(value) * 100.0, 6)))
    return str(exact.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)).replace(".", ",")


def _conventions_table(summary: Mapping) -> dict | None:
    checks = summary.get("prediction_checks") or {}
    rows = []
    for seed, entry in checks.items():
        for model in EVAL_MODELS:
            m = entry["models"].get(model)
            if not m or "error" in m:
                continue
            rows.append([
                seed + (" (notebook)" if int(seed) == NOTEBOOK_SEED else ""),
                "final" if model == MODEL_FINAL else "menor val_loss",
                fmt_int(m["n_classes_with_test"]), fmt_int(m["n_classes_union"]),
                fmt_pct(m["predicted_outside_support"], 2),
                fmt_pct(m["present"]["f1_macro"], 2), fmt_pct(m["sklearn"]["f1_macro"], 2),
                f"{fmt_pct(m['sklearn']['precision_macro'], 2)} / {fmt_pct(m['sklearn']['recall_macro'], 2)}",
                fmt_int(entry["identical_same_class"]) + f" ({fmt_int(m['identical_correct'])} acertadas)",
                fmt_pct(m["accuracy_without_identical"], 2),
            ])
    if not rows:
        return None
    return {
        "name": "tab_ponte_convencoes",
        "caption": "Experimento-ponte (exploratório, conjunto fechado): convenção das médias macro e imagens de teste "
                   "idênticas a imagens de treino",
        "headers": ["Semente", "Modelo", "Classes com imagem de teste", "Classes do teste ∪ previstas",
                    "Predições em classes sem imagem de teste", "F1 macro (classes com teste)",
                    "F1 macro (padrão scikit-learn)", "Precisão / revocação macro (padrão scikit-learn)",
                    "Teste idênticas a treino da mesma classe", "Acurácia sem elas"],
        "rows": rows,
        "align": ["l", "l"] + ["r"] * 8,
        "note": (f"{MACRO_CONVENTION_NOTE} Taxas em %. 'Idênticas': mesmo content_sha256 de uma imagem de treino da "
                 "mesma classe (não removidas, como no notebook); frames quase idênticos do mesmo olho no treino e no "
                 f"teste são inerentes à partição por imagem em conjunto fechado. {CLOSED_SET_NOTE}"),
    }


def reading_paragraphs(summary: Mapping) -> list[str]:
    """Leitura obrigatória dos números (pareamento, convenção macro, arquivos idênticos, sementes e IC)."""
    paragraphs = [NOT_PAIRED_NOTE]
    ref = summary.get("reference_seed")
    run = summary["per_seed"].get(str(ref)) if ref is not None else None
    if run is not None:
        acc = run["models"][MODEL_FINAL]["metrics"]["accuracy"]
        boot = run["models"][MODEL_FINAL]["bootstrap"].get("accuracy") or {}
        low, high = boot.get("ci_low"), boot.get("ci_high")
        notebook = NOTEBOOK_REFERENCE["test_accuracy"]
        text = (f"Semente {ref}{' (a do notebook)' if ref == NOTEBOOK_SEED else ''}: acurácia de teste do modelo final "
                f"de {fmt_pct(acc, 2)}%")
        if low is not None and high is not None:
            n_boot = boot.get("n_boot")
            text += (f", IC de 95% [{fmt_pct(low, 2)}; {fmt_pct(high, 2)}]% (percentil, bootstrap de imagens de teste"
                     + (f", {fmt_int(n_boot)} réplicas" if n_boot else "") + "; com uma casa, arredondado para cima "
                     f"no meio: [{_round_half_up(low, 1)}; {_round_half_up(high, 1)}]%)")
            inside = low <= notebook <= high
            text += (f". Os {fmt_pct(notebook, 1)}% do notebook estão {'dentro' if inside else 'fora'} desse intervalo"
                     + (": os resultados são compatíveis, e nada mais que isso." if inside else "."))
        else:
            text += "."
        paragraphs.append(text)
    checks = (summary.get("prediction_checks") or {}).get(str(ref)) if ref is not None else None
    final = (checks or {}).get("models", {}).get(MODEL_FINAL) if checks else None
    if final and "error" not in final:
        tipc = final["test_images_per_class"]
        paragraphs.append(
            f"F1 macro: {fmt_num(final['present']['f1_macro'], 4)} sobre as {fmt_int(final['n_classes_with_test'])} "
            f"classes com imagem de teste (convenção principal) e {fmt_num(final['sklearn']['f1_macro'], 4)} com o "
            f"padrão do scikit-learn, que inclui as classes previstas sem imagem de teste "
            f"({fmt_int(final['n_classes_union'])} classes; {fmt_pct(final['predicted_outside_support'], 2)}% das "
            f"predições caem nessas classes). As classes têm de {tipc['min']} a {tipc['max']} imagens de teste "
            f"(mediana {fmt_num(tipc['median'], 0)}; {fmt_pct(tipc['share_classes_1_to_3'], 0)}% delas com 1 a 3): as "
            "médias macro são ruidosas. Declare a convenção ao citar o número.")
        n_identical = int(checks["identical_same_class"])
        if n_identical == 0:
            text = "Arquivos idênticos: nenhuma imagem de teste é arquivo idêntico a uma imagem de treino da mesma classe."
        else:
            delta = 100.0 * (float(final["accuracy_without_identical"]) - float(final["accuracy"]))
            text = (f"Arquivos idênticos: {fmt_int(n_identical)} "
                    + ("imagem de teste é arquivo idêntico" if n_identical == 1 else "imagens de teste são arquivos idênticos")
                    + f" a imagens de treino da mesma classe ({fmt_int(final['identical_correct'])} "
                    + ("acertada" if int(final["identical_correct"]) == 1 else "acertadas")
                    + f"). Sem elas, a acurácia passa de {fmt_pct(final['accuracy'], 2)}% para "
                    f"{fmt_pct(final['accuracy_without_identical'], 2)}% ({fmt_num(delta, 2)} p.p."
                    + ("; diferença desprezível)." if abs(delta) < 0.1 else ")."))
        text += (" Frames quase idênticos do mesmo olho no treino e no teste são inerentes à partição por imagem em "
                 "conjunto fechado.")
        paragraphs.append(text)
    done, planned = summary["seeds_done"], summary["seeds_planned"]
    accs = [summary["per_seed"][str(s)]["models"][MODEL_FINAL]["metrics"]["accuracy"] for s in done]
    if accs:
        if len(done) < len(planned):
            paragraphs.append(
                f"Sementes: {len(done)} de {len(planned)} concluídas ({', '.join(str(s) for s in done)}). Até a última "
                f"terminar, relata-se só a faixa da acurácia de teste entre as concluídas "
                f"({fmt_pct(min(accs), 2)}% a {fmt_pct(max(accs), 2)}%), de forma descritiva; a média ± desvio padrão "
                "das tabelas usa só as sementes concluídas e não é a dispersão entre as sementes planejadas.")
        else:
            paragraphs.append(
                f"Sementes: {len(done)} concluídas; acurácia de teste de {fmt_pct(min(accs), 2)}% a "
                f"{fmt_pct(max(accs), 2)}% (dispersão descritiva).")
    paragraphs.append(CLOSED_SET_NOTE)
    return paragraphs


# ----------------------------------------------------------------------------
# Tabelas
# ----------------------------------------------------------------------------

def _fmt(kind: str, value: Any) -> str:
    if value is None:
        return common.MISSING
    if kind == "rate":
        return fmt_pct(value, 2)
    if kind == "num":
        return fmt_num(value, 4)
    if kind == "int":
        return fmt_int(value)
    if kind == "list":
        return ", ".join(str(int(v)) for v in value) if value else "nenhuma"
    return str(value)


def _ci_text(kind: str, boot: Mapping | None) -> str:
    if not boot:
        return ""
    return f" [{_fmt(kind, boot.get('ci_low'))}; {_fmt(kind, boot.get('ci_high'))}]"


def _mean_sd_text(kind: str, stats: Mapping | None) -> str:
    if not stats or not stats.get("n"):
        return common.MISSING
    if kind == "int":
        mean = fmt_num(stats["mean"], 1)
        sd = fmt_num(stats["std"], 1)
    elif kind == "rate":
        mean, sd = fmt_pct(stats["mean"], 2), fmt_pct(stats["std"], 2)
    else:
        mean, sd = fmt_num(stats["mean"], 4), fmt_num(stats["std"], 4)
    return f"{mean} ± {sd} (n = {stats['n']})"


def _comparison_table(summary: Mapping) -> dict:
    ref = summary["reference_seed"]
    run = summary["per_seed"].get(str(ref)) if ref is not None else None
    rows = []
    for key, label, kind, nb_key, ar_key in COMPARISON_ROWS:
        nb = _fmt(kind, NOTEBOOK_REFERENCE.get(nb_key)) if nb_key else "não calculado"
        if ar_key:
            ar = _fmt(kind, ARTICLE_REFERENCE[ar_key]) + ("*" if ar_key in NOT_REPRODUCIBLE else "")
        else:
            ar = "não informado"
        if run is None:
            ours = common.MISSING
        else:
            value = _value(run, key)
            boot = run["models"][MODEL_FINAL]["bootstrap"].get(key) if key not in _TRAINING_KEYS else None
            ours = _fmt(kind, value) + _ci_text(kind, boot)
        spread = "" if kind == "list" else _mean_sd_text(kind, summary["across_seeds"][MODEL_FINAL].get(key))
        rows.append([label, nb, ar, ours, spread])
    seed_label = f"semente {ref}" + (" (a do notebook)" if ref == NOTEBOOK_SEED else "") if ref is not None else "n/d"
    return {
        "name": "tab_ponte_comparacao",
        "caption": "Experimento-ponte (exploratório, conjunto fechado): prova de conceito reproduzida no código novo, "
                   "comparada com o notebook e com o artigo",
        "headers": ["Métrica", "Notebook", "Artigo", f"Ponte, {seed_label} [IC 95%]", "Ponte, média ± dp entre sementes"],
        "rows": rows,
        "align": ["l", "r", "r", "r", "r"],
        "note": (f"{CLOSED_SET_NOTE} Taxas em %. Modelo final (como no notebook); IC percentil por bootstrap de "
                 f"imagens de teste. {NOT_PAIRED_NOTE} {ARTICLE_NOTE} Médias macro sobre as classes com imagem de "
                 "teste; o padrão do scikit-learn está em tab_ponte_convencoes. Média e desvio padrão entre sementes "
                 "são descritivos e usam só as sementes concluídas."),
    }


def _seeds_table(summary: Mapping) -> dict:
    rows = []
    for seed, run in summary["per_seed"].items():
        t = run["training"]
        for model in EVAL_MODELS:
            m = run["models"][model]["metrics"]
            b = run["models"][model]["bootstrap"]
            rows.append([
                seed + (" (notebook)" if int(seed) == NOTEBOOK_SEED else ""),
                "final" if model == MODEL_FINAL else "menor val_loss",
                fmt_pct(m["accuracy"], 2) + _ci_text("rate", b["accuracy"]),
                fmt_pct(m.get("top_k_accuracy"), 2),
                fmt_pct(m["precision_macro"], 2), fmt_pct(m["recall_macro"], 2), fmt_pct(m["f1_macro"], 2),
                fmt_pct(m["f1_weighted"], 2),
                fmt_int(t["epochs_done"]) + f" ({STOP_LABELS.get(t['stop_reason'], t['stop_reason'])})",
                fmt_int(t["best_val_loss_epoch"]),
            ])
    return {
        "name": "tab_ponte_sementes",
        "caption": "Experimento-ponte (exploratório, conjunto fechado): métricas de teste por semente e por modelo",
        "headers": ["Semente", "Modelo", "Acurácia [IC 95%]", "Top-5", "Precisão macro*", "Revocação macro*",
                    "F1 macro*", "F1 ponderada", "Épocas", "Época do menor val_loss"],
        "rows": rows,
        "align": ["l", "l"] + ["r"] * 8,
        "note": (f"{CLOSED_SET_NOTE} Taxas em %. 'final' = pesos ao fim do treino (o que o notebook avaliou); "
                 "'menor val_loss' = checkpoint da menor perda de validação (descritivo). *Médias macro e ponderadas "
                 "sobre as classes com imagem de teste; o padrão do scikit-learn está em tab_ponte_convencoes."),
    }


def _split_table(summary: Mapping) -> dict:
    rows = []
    for seed, run in summary["per_seed"].items():
        s = run["split"]
        rows.append([
            seed + (" (notebook)" if int(seed) == NOTEBOOK_SEED else ""),
            fmt_int(s["n_train"]), fmt_int(s["n_val"]), fmt_int(s["n_test"]), fmt_int(s["n_classes"]),
            fmt_int(s["classes_without_test"]), fmt_int(s["test_identical_to_train"]),
        ])
    return {
        "name": "tab_ponte_particao",
        "caption": "Experimento-ponte (exploratório, conjunto fechado): partição aleatória por imagem de cada semente",
        "headers": ["Semente", "Treino", "Validação", "Teste", "Classes", "Classes sem imagem de teste",
                    "Teste idênticas a uma de treino"],
        "rows": rows,
        "align": ["l"] + ["r"] * 6,
        "note": ("Partição do notebook (split_dataset): 80/10/10 por imagem com a semente da execução, sobre a ordem do "
                 "manifesto. As imagens 'idênticas' têm o mesmo content_sha256 de uma imagem de treino (não removidas, "
                 "como no notebook). " + CLOSED_SET_NOTE),
    }


def build_tables(summary: Mapping) -> list[dict]:
    if not summary["per_seed"]:
        return []
    tables = [_comparison_table(summary), _seeds_table(summary), _split_table(summary)]
    conventions = _conventions_table(summary)
    if conventions is not None:
        tables.append(conventions)
    return tables


def _tidy_rows(summary: Mapping) -> list[dict]:
    rows = []
    for seed, run in summary["per_seed"].items():
        for model in EVAL_MODELS:
            boot = run["models"][model]["bootstrap"]
            for name, value in run["models"][model]["metrics"].items():
                b = boot.get(name, {})
                rows.append({"task": TASK, "exploratory": True, "closed_set": True, "profile": summary["profile"],
                             "seed": int(seed), "notebook_seed": int(seed) == NOTEBOOK_SEED, "model": model,
                             "metric": name, "estimate": value, "ci_low": b.get("ci_low"),
                             "ci_high": b.get("ci_high"), "ci_level": b.get("ci_level"), "n_boot": b.get("n_boot")})
    return rows


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def _training_figure(cfg, seed: int, run: Mapping, out_dir: Path, tag: str) -> list[str]:
    """Acurácia e perda de treino e de validação por época (as figuras 10 e 11 do notebook), com as reduções da taxa."""
    import csv

    from matplotlib.ticker import MaxNLocator

    from irisauth.metrics.plots import _comma_axis, _legend_below, _new_figure, save_figure

    path = run_results_dir(cfg, seed) / "historico.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return []

    def col(name: str) -> np.ndarray:
        return np.array([float(r[name]) if r.get(name) not in (None, "") else np.nan for r in rows])

    epochs = col("epoch")
    fig, (ax_acc, ax_loss) = _new_figure((5.6, 6.0), nrows=2, sharex=True)
    ax_acc.plot(epochs, col("accuracy"), color="#111111", linestyle="-", marker="o", markersize=2.5, label="Treino")
    ax_acc.plot(epochs, col("val_accuracy"), color="#2a6db0", linestyle="--", marker="s", markersize=2.5,
                label="Validação")
    ax_acc.set_ylabel("Acurácia")
    ax_loss.plot(epochs, col("loss"), color="#111111", linestyle="-", marker="o", markersize=2.5, label="Treino")
    ax_loss.plot(epochs, col("val_loss"), color="#2a6db0", linestyle="--", marker="s", markersize=2.5,
                 label="Validação")
    ax_loss.set_ylabel("Perda (entropia cruzada)")
    ax_loss.set_xlabel("Época")
    reductions = run["training"].get("lr_reduction_epochs") or []
    best = run["training"].get("best_val_loss_epoch")
    for ax in (ax_acc, ax_loss):
        for k, epoch in enumerate(reductions):
            ax.axvline(epoch, color="#6b6b6b", linestyle=":", linewidth=0.8,
                       label="Redução da taxa" if (ax is ax_acc and k == 0) else None)
        if best is not None:
            ax.axvline(best, color="#c0392b", linestyle="-.", linewidth=0.8,
                       label="Menor perda de validação" if ax is ax_acc else None)
        ax.grid(True)
        _comma_axis(ax.yaxis)
    ax_loss.xaxis.set_major_locator(MaxNLocator(integer=True))
    _legend_below(fig, ax_acc, ncols=2)
    title = (f"Experimento-ponte, semente {seed}{' (notebook)' if seed == NOTEBOOK_SEED else ''}\n"
             "identificação em conjunto fechado (exploratório)")
    fig.suptitle(f"{tag}\n{title}" if tag else title, fontsize=9)
    files = save_figure(fig, out_dir / "figuras" / f"fig_ponte_treino_{seed_tag(seed)}")
    return [str(f) for f in files]


# ----------------------------------------------------------------------------
# Relatório
# ----------------------------------------------------------------------------

def _report_lines(summary: Mapping, tables: Sequence[Mapping], figures: Sequence[str]) -> list[str]:
    lines = ["# Experimento-ponte: a prova de conceito reproduzida no código novo", ""]
    if summary["aviso"]:
        lines += [f"> **ATENÇÃO: {summary['aviso']}**", ""]
    lines += [
        "## Leitura obrigatória", "",
        f"> **{CLOSED_SET_NOTE}**", "",
        f"- {EXPLORATORY_NOTE}",
        f"- Perfil: `{summary['profile']}`; gerado em {summary['generated_at']}.",
        f"- Sementes concluídas: {', '.join(str(s) for s in summary['seeds_done']) or 'nenhuma'} de "
        f"{', '.join(str(s) for s in summary['seeds_planned'])} (a primeira é a do notebook, {NOTEBOOK_SEED})"
        + (" (**análise parcial**)." if summary["partial"] else "."),
        f"- Modelo principal: {MODEL_LABELS[MODEL_FINAL]}; ao lado, o {MODEL_LABELS[MODEL_BEST]}.",
        "",
    ]
    if summary.get("reading"):
        lines += ["## Leitura dos números", ""]
        if summary["aviso"]:
            lines += ["_Perfil de fumaça: a leitura abaixo só confere o encanamento; não é resultado._", ""]
        lines += [*[f"- {text}" for text in summary["reading"]], ""]
    lines += [
        "## Protocolo (o do notebook)", "",
        f"- Fonte: `{NOTEBOOK_PATH}`, lido célula a célula.",
        "- Todas as imagens do CASIA-Iris-Thousand, uma classe por olho; partição aleatória POR IMAGEM 80/10/10 "
        "com a semente da execução; sem aumento de dados; CNN da prova de conceito (porte do código novo) com "
        "cabeça softmax; Adam 0,001, lote 32, até 100 épocas, parada antecipada (paciência 10) e redução da taxa "
        "(fator 0,1, paciência 7) pela perda de validação.",
        "",
        "## Diferenças inevitáveis em relação ao notebook", "",
        *[f"- {text}" for text in summary["unavoidable_differences"]],
        "",
    ]
    if summary["differences_from_notebook"]:
        lines += ["## Diferenças da configuração em relação ao notebook", "",
                  *[f"- `{d}`" for d in summary["differences_from_notebook"]], ""]
    lines += ["## Referências", "", f"- Notebook: {REFERENCE_SOURCES['notebook']}.",
              f"- Artigo: {REFERENCE_SOURCES['article']}.", f"- {ARTICLE_NOTE}", "",
              "## Tabelas", ""]
    suffix = summary["caption_suffix"]
    for table in tables:
        md = common.markdown_table(table["headers"], table["rows"], table["caption"] + suffix, table["align"])
        lines += [md, f"_Nota: {table['note']}_", ""]
    if not tables:
        lines += ["Nenhuma semente concluída.", ""]
    if figures:
        names = sorted({Path(f).stem for f in figures})
        lines += ["## Figuras (PDF e PNG em `figuras/`)", "", *[f"- `{n}`" for n in names], ""]
    if summary["warnings"] or summary["notes"]:
        lines += ["## Avisos", "", *[f"- {w}" for w in summary["warnings"]], *[f"- {n}" for n in summary["notes"]], ""]
    lines += ["## Reprodutibilidade", "", f"- {NONDETERMINISM_NOTE}", ""]
    return lines


def report(cfg, settings: Mapping | None = None) -> dict:
    """Gera o resumo, as tabelas, as figuras e o relatório; devolve ``{"summary", "report", "tables", "figures"}``."""
    settings = settings or ponte_settings(cfg)
    out_dir = ponte_results_dir(cfg)
    common.ensure_profile_marker(out_dir, cfg)
    runs, warnings_ = collect(cfg, settings)
    for w in warnings_:
        log.warning(w)
    summary = build_summary(cfg, runs, warnings_, settings)
    try:
        summary["prediction_checks"] = prediction_checks(cfg, runs, settings)
    except Exception as exc:  # noqa: BLE001 - conferência descritiva: não derruba o relatório
        summary["prediction_checks"] = {}
        summary["warnings"].append(f"conferências das predições não feitas ({type(exc).__name__}: {exc})")
        log.warning("conferências das predições não feitas: %s", exc)
    summary["macro_convention_note"] = MACRO_CONVENTION_NOTE
    summary["not_paired_note"] = NOT_PAIRED_NOTE
    summary["reading"] = reading_paragraphs(summary)
    tables = build_tables(summary)
    for sub in ("csv", "tabelas", "figuras"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    common.write_csv(out_dir / "csv" / "ponte_metricas.csv", _tidy_rows(summary))
    warning = summary["aviso"]
    for table in tables:
        caption = table["caption"] + summary["caption_suffix"]
        md = common.markdown_table(table["headers"], table["rows"], caption, table["align"])
        md += f"\n_Nota: {table['note']}_\n"
        tex = f"% ATENCAO: {warning}\n" if warning else ""
        tex += "% EXPLORATORIO: identificacao em conjunto fechado; nao comparavel ao EER do E1.\n"
        label = "tab:" + table["name"].removeprefix("tab_").replace("_", "-")
        tex += common.latex_table(table["headers"], table["rows"], caption, label, table["align"], table["note"])
        common.atomic_write_text(out_dir / "tabelas" / f"{table['name']}.md", md)
        common.atomic_write_text(out_dir / "tabelas" / f"{table['name']}.tex", tex)
    figures: list[str] = []
    # O exportador de PDF do matplotlib registra dezenas de linhas INFO do fontTools por figura.
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    for seed, run in runs.items():
        try:
            figures += _training_figure(cfg, seed, run, out_dir, summary["figure_tag"])
        except Exception as exc:  # noqa: BLE001 - uma figura que falha não derruba o relatório
            summary["warnings"].append(f"semente {seed}: figura de treino não gerada ({exc})")
            log.warning("semente %s: figura de treino não gerada (%s)", seed, exc)
    summary["tables"] = [t["name"] for t in tables]
    # caminhos relativos à raiz do projeto (19/11/2026): o resumo não depende da pasta em que o projeto está
    summary["figures"] = sorted(common.project_path(f, cfg) for f in figures)
    common.write_json(out_dir / "ponte_summary.json", summary)
    path = out_dir / "ponte_relatorio.md"
    common.atomic_write_text(path, "\n".join(_report_lines(summary, tables, figures)))
    log.info("relatório do experimento-ponte: %s (%d semente(s))", path, len(runs))
    return {"summary": summary, "report": str(path), "tables": [t["name"] for t in tables], "figures": figures}


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Relatório do experimento-ponte (identificação em conjunto FECHADO, exploratória)."
    )
    add_config_argument(parser)
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    out = report(cfg)
    print(f"relatório: {out['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
