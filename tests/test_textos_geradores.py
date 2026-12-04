"""Textos e escapes dos geradores de relatório acrescentados em 19/11/2026 (revisão de 19/11/2026, item M12).

Só redação: notas, avisos e escapes de LaTeX. Nenhum número é recalculado; as funções leem dicionários no
formato do ``e1_summary.json`` já gravado.
"""
from __future__ import annotations

from irisauth.experiments import common, e1_analysis, e2_common, e2_report, e3_report


def _training(epochs_run, epochs_max, best, stop="early_stopping", extensions=()):
    return {"epochs_run": epochs_run, "epochs_max": epochs_max, "best_epoch": best, "stop_reason": stop,
            "extensions": list(extensions)}


def test_variant_epoch_limit_warning_names_the_fold_that_hit_the_limit():
    exploratory = {"variants": {
        "resnet50": {"training": {"0": _training(30, 60, 20), "3": _training(60, 60, 50), "4": _training(55, 60, 45)}},
        "sem_aumento": {"training": {"0": _training(63, 100, 53)}},
    }}
    (text,) = e1_analysis.variant_epoch_limit_warnings(exploratory)
    assert text.startswith("Variante resnet50 (exploratória), Fold 4 (índice 3): o treino chegou ao limite de 60 épocas")
    assert "(60 de 60, melhor época 50)" in text and "por paciência" in text and "sem extensão" in text
    stopped = {"variants": {"x": {"training": {"1": _training(40, 40, 39, stop="max_epochs")}}}}
    (text,) = e1_analysis.variant_epoch_limit_warnings(stopped)
    assert "Fold 2 (índice 1)" in text and "por paciência" not in text
    assert e1_analysis.variant_epoch_limit_warnings({"variants": {}}) == []
    assert e1_analysis.variant_epoch_limit_warnings({}) == []


def _summary_with_selection(sources):
    per_fold = {str(k): {"thousand": {"sensitivity_counts": {"all_epochs_selection": {"source": s}}}}
                for k, s in enumerate(sources)}
    return {"per_fold": per_fold}, {"folds": list(range(len(sources)))}


def test_all_epochs_selection_note_says_when_the_row_repeats_the_primary_analysis():
    summary, entry = _summary_with_selection(["primary"] * 5)
    note = e1_analysis.all_epochs_selection_note(summary, entry)
    assert "nos 5 folds" in note and "coincide, por construção, com a análise principal" in note
    summary, entry = _summary_with_selection(["primary", "warmup", "primary"])
    note = e1_analysis.all_epochs_selection_note(summary, entry)
    assert "em 2 de 3 folds" in note and "coincide" not in note
    assert e1_analysis.all_epochs_selection_note(summary, None) == ""
    assert e1_analysis.all_epochs_selection_note({"per_fold": {}}, {"folds": [0]}) == ""


def test_zero_fte_note_only_when_system_a_never_failed():
    def block(values):
        return {"failure_to_extract_rate": {"n": len(values), "max": max(values)}}

    zero = {"stability": {d: {common.SYSTEM_A: block([0.0, 0.0])} for d in ("thousand", "interval", "lamp")}}
    note = e1_analysis._a_zero_fte_note(zero)
    assert "zero por construção (o sistema A não tem etapa que rejeite imagem)" in note
    some = {"stability": {"thousand": {common.SYSTEM_A: block([0.0, 0.01])}}}
    assert e1_analysis._a_zero_fte_note(some) == ""
    assert e1_analysis._a_zero_fte_note({"stability": {}}) == ""


def test_latex_escapes_of_the_generators():
    assert common.latex_escape("—") == "---" and common.latex_escape("A ∪ B") == r"A $\cup$ B"
    assert common.latex_escape("a < b > c") == "a $<$ b $>$ c"
    assert e3_report._tex("AUC Thousand teste > Interval; k − 1; a < b") == \
        "AUC Thousand teste $>$ Interval; k $-$ 1; a $<$ b"
    assert e3_report._tex("±") == r"$\pm$"                       # os escapes antigos continuam


def test_e2_notes_carry_the_gas_signing_and_scope_caveats():
    for note in (e2_report.AUTOMINE_SCOPE_NOTE, e2_report.TARGETS_CHAIN_NOTE, e2_report.THROUGHPUT_SCOPE_NOTE):
        assert "só o gás é transferível para outra rede EVM, apenas sob a mesma tabela de gás" in note
    assert "quem assina as transações é o nó" in e2_report.THROUGHPUT_SCOPE_NOTE
    assert "quem não conhece os tokens" in e2_report.UNLINKABILITY_SCOPE_NOTE
    assert "Reissued publica o hash antigo" in e2_report.UNLINKABILITY_SCOPE_NOTE
    assert "seção 10.5" in e2_report.DETERMINISTIC_NOTE and "Wilson" in e2_report.DETERMINISTIC_NOTE
    # nenhum desses textos usa caractere que o escape de LaTeX do E2 deixe passar cru
    for note in (e2_report.AUTOMINE_SCOPE_NOTE, e2_report.TARGETS_CHAIN_NOTE, e2_report.THROUGHPUT_SCOPE_NOTE,
                 e2_report.UNLINKABILITY_SCOPE_NOTE, e2_report.DETERMINISTIC_NOTE):
        escaped = e2_common.latex_escape(note)
        assert not any(ch in escaped for ch in "<>—−∪")
