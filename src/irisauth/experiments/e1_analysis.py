"""Experimento E1: análise estatística (não inferioridade, estabilidade, sensores, DET, latência).

    python -m irisauth.experiments.e1_analysis --config configs/full.yaml
    python -m irisauth.experiments.e1_analysis --config configs/full.yaml --folds 0 1

Lê os escores gravados por ``irisauth.experiments.e1_run`` (sistemas A e B nos
MESMOS conjuntos de pares) e produz, em ``<results>/e1/``:

* ``e1_summary.json``: todos os números e a decisão da hipótese;
* ``e1_relatorio.md``: as tabelas, a decisão e as ressalvas em texto corrido;
* ``csv/``: tabelas "tidy" (ponto decimal) para reanálise;
* ``tabelas/``: cada tabela em Markdown e em LaTeX (legendas em português, vírgula decimal);
* ``figuras/``: curvas DET e ROC (A x B) por subconjunto, histogramas de escores, intervalo da
  diferença de EER e latência, em PDF e PNG.

ROC, AUC e FAR/FRR (descritivos; não entram na decisão): a AUC exata
(``irisauth.metrics.biometric.auc``, Mann-Whitney com empates 1/2 e as mesmas políticas de ``NaN``
do EER) é calculada por fold e agregada (média entre folds, IC pelo mesmo bootstrap por indivíduos,
de cada sistema e da diferença A − B) no Thousand (teste), no Interval e no Lamp. As curvas ROC
(TMR = 1 − FNMR contra FMR, nos pontos de operação exatos do DET) saem com o eixo de FMR em escala
logarítmica e linear, por fold e na média vertical entre folds. As tabelas usam "FMR (FAR)" e
"FNMR (FRR)" no cabeçalho, com a nota fixa ``irisauth.metrics.biometric.FAR_FRR_NOTE``, e trazem a
falha de extração (FTE/FTA) de cada sistema e subconjunto ao lado.

Variantes EXPLORATÓRIAS do sistema A (``docs/variantes.md``; braço ResNet50 e ablações): a análise
descobre as variantes escritas sobre o perfil (``irisauth.models.variants.available_variants`` e os
marcadores ``VARIANTE.json`` em ``<results>/e1_variantes/``) que têm escores no teste do Thousand
de algum fold concluído e as inclui em seções exploratórias (EER, FNMR em FMR fixa, AUC, DET/ROC,
diferença pareada variante − A e variante − B com IC por bootstrap de indivíduos, entre sensores,
treino, tamanho do modelo e latência quando medida). Nada dessas seções entra na decisão principal
(A = ``cnn`` x B = ``openiris``) e nenhuma delas tem teste de hipótese. Com o arquivo de uma variante
em ``--config``, a análise roda sobre o perfil de base (a variante entra na seção exploratória).

Ablações EXPLORATÓRIAS (``docs/ablacoes.md``; ``ABLATIONS``: ``sem_aumento``, ``margem_zero`` e
``entrada_128``): variantes que mudam UM fator do tratamento principal e rodam só no fold 0
(``ABLATION_FOLD``). Além das seções gerais de variantes, cada ablação concluída ganha uma seção
própria (``exploratory.ablations`` no resumo, ``csv/exploratorio_ablacoes.csv`` e as tabelas
``tab_e1_exploratorio_ablacoes_*``): EER, FNMR em FMR fixa e AUC na validação (pares
``thousand_val_fold0``, escores do cosseno refeitos dos embeddings já gravados dos dois modelos) e no
teste do fold 0, diferença pareada ablação − A (principal) com IC por bootstrap de indivíduos, épocas
até a seleção, tempo de treino e a lista do que mudou na impressão digital do treino (um fator só,
conferido). Texto fixo ``ABLATION_NOTE``: um fold, sem correção para comparações múltiplas, exploratório.

A repetição é o FOLD da validação cruzada por indivíduo (índice 0 a ``n_folds - 1`` nos arquivos;
"Fold 1" a "Fold 5" nos textos, tabelas e figuras). A análise funciona com QUALQUER subconjunto de
folds já concluídos (um fold entra quando existem os escores dos dois sistemas no teste do
Thousand) e sinaliza quando o resultado é parcial.

Conferências (F1): antes de analisar um fold, o modelo do fold é conferido contra a configuração,
a partição e os pares atuais (``irisauth.models.train.assert_model_matches_partition``; um modelo
ausente ou divergente é ERRO), os escores do sistema A têm de ter sido calculados com esse modelo e
os pares ``thousand_test_fold<K>`` têm de envolver exatamente os indivíduos de teste do fold. Os
modelos agregados têm de ter a mesma configuração de treino (impressão digital igual, exceto os
campos próprios do fold; F8).

Teste de não inferioridade (seção 9 de ``docs/protocolo.md``)
-------------------------------------------------------------
``H0: EER(A) - EER(B) >= delta`` contra ``H1: EER(A) - EER(B) < delta``, com
``delta = e1.delta_eer_pp`` (1 ponto percentual). Em cada fold ``k`` calcula-se
``d_k = EER(A) - EER(B)`` no bloco de teste do fold e o seu IC por bootstrap PAREADO sobre
INDIVÍDUOS (``irisauth.metrics.bootstrap.paired_bootstrap``; os mesmos indivíduos
reamostrados valem para os dois sistemas). Agregado principal: a MÉDIA das ``d_k`` dos folds
concluídos, com IC de 95% pelo bootstrap ESTRATIFICADO POR FOLD (os indivíduos de teste são
reamostrados dentro de cada fold, com sementes de bootstrap distintas por fold e as mesmas
multiplicidades para A e B: ``e1.aggregate_mode: independent``); rejeita-se H0 se o limite
superior do IC ficar abaixo de delta. Como o IC é bilateral, o teste unilateral tem nível
``(1 - ci_level) / 2``.

Ressalvas obrigatórias (gravadas no resumo e no relatório): os folds não são réplicas
independentes (compartilham 75% dos indivíduos de desenvolvimento e cerca de dois terços dos de
treino; os números exatos são calculados das partições); média e desvio padrão entre folds são
descritivos; o IC por bootstrap é condicional aos modelos treinados (mede a incerteza da amostra
de indivíduos de teste, não a do treino). O fold 0, único bloco de teste que não participou da
escolha da configuração de treino, é relatado também em separado.

Análises de sensibilidade reportadas ao lado da decisão principal (nenhuma muda a decisão):

* agregado ``joint``: os indivíduos são reamostrados uma única vez na união dos blocos de teste dos
  folds (cada indivíduo avaliado pelo modelo do fold em que é teste);
* pares em comum: os dois sistemas avaliados apenas nos pares em que AMBOS produziram template
  (política ``omit`` sobre a união das falhas), isto é, o desempenho condicionado ao sucesso da
  segmentação do sistema B;
* F16, definidas antes de qualquer escore de teste e aplicadas SÓ ao teste: (a) pares genuínos
  separados pela distância entre índices de quadro (adjacentes = quadros consecutivos, contra não
  adjacentes; todos os impostores nas duas leituras); (b) seleção do modelo entre TODAS as épocas
  (``warmup_best.keras`` quando o melhor do aquecimento tem EER de validação menor ou igual à do
  modelo do fold; ver ``e1_run.all_epochs_selection``).

A política principal para ``NaN`` é ``reject`` (taxas generalizadas da ISO/IEC
19795-1, no cenário de captura única): uma falha de extração do sistema segmentado é um erro real dele.

Leituras que qualificam a decisão (parecer de conferência de 17/11/2026; só texto e números já calculados ou
derivados dos escores lidos, nenhuma muda a decisão nem a política principal): o veredito
``A inferior a B por mais que δ`` quando o IC inteiro fica acima de δ (indicador ``inferior``); a parcela da
FNMR de B no ponto de EER que vem de comparações impossíveis (``hypothesis.impossible_comparisons``); a
sensibilidade dos pares em comum citada ao lado da decisão (``hypothesis.readings``) e na tabela
``tab_e1_pares_em_comum``; as ressalvas da dependência da política de ``NaN``, dos pisos impostos pela falha
de extração e do alcance "captura única" da FRR generalizada; a leitura da QP5.1 (distribuição dos escores e
FMR/FNMR no limiar de EER do Thousand do mesmo fold, ``cross_sensor_reading``); e a condição real da medição
de latência (``latency.condition``).

Decisões que precisam ser validadas antes de reportar ficam listadas em
``e1_summary.json`` (chave ``decisions_to_validate``) e no relatório.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from irisauth.config import add_config_argument, cli_errors, load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.common import (
    DATASET_LABELS, E1_DATASETS, SYSTEM_A, SYSTEM_B, SYSTEM_LABELS, SYSTEM_SHORT, SYSTEMS,
    fmt_int, fmt_num, fmt_pct, metric_label,
)
from irisauth.metrics.biometric import FAR_FRR_NOTE

log = logging.getLogger("irisauth.experiments.e1_analysis")

__all__ = [
    "analyse", "main", "available_folds", "decision_rule_text", "fold_label", "frame_gaps",
    "check_training_consistency", "FOLD_PAYLOAD_KEYS", "FMR_THRESHOLD_CONVENTIONS",
    "AUC_METRIC", "ROC_FMR_GRID", "EXPLORATORY_NOTE", "FAR_FRR_NOTE", "rate_label", "discover_variants",
    "ABLATIONS", "ABLATION_FOLD", "ABLATION_NOTE", "ABLATION_VALIDATION_NOTE", "ablation_factor_changes",
    "verdict_label", "INFERIOR_VERDICT", "COMMON_PAIRS_SCOPE", "SINGLE_ATTEMPT_NOTE", "E1_FAR_FRR_NOTE",
    "mandatory_caveats", "impossible_comparison_share", "decision_readings", "latency_condition_text",
    "cross_sensor_readings",
]

AUC_METRIC = "auc"

# Grade de FMR da média vertical das curvas ROC entre folds (descritiva): em cada FMR da grade, a TMR do
# ponto de operação conservador (menor limiar com FMR <= alvo) de cada fold.
ROC_FMR_GRID = np.unique(np.concatenate([[0.0], np.logspace(-6.0, 0.0, 121), np.linspace(0.0, 1.0, 51)]))

EXPLORATORY_NOTE = (
    "EXPLORATÓRIO: variantes do sistema A (braço ResNet50 pré-treinada e ablações) avaliadas nas mesmas partições, "
    "pares e escores do open-iris do tratamento principal. Os números são descritivos: não há teste de hipótese, não "
    "há correção para comparações múltiplas e nada disso altera a decisão principal do E1 (A = CNN da prova de "
    "conceito + ArcFace x B = open-iris). Os intervalos são do bootstrap pareado por indivíduos, condicionais aos "
    "modelos treinados."
)

# Alcance de cada variante que não é ablação (texto fixo; parecer final de 18/11/2026, seções 3.1, 3.7 e 5.3).
# Decisão do autor de 18/11/2026 sobre o braço ResNet50: manter os modelos treinados e corrigir só o texto.
VARIANT_SCOPE_NOTES: dict[str, str] = {
    "resnet50": (
        "Alcance do braço resnet50: compara a CNN da prova de conceito com o PACOTE ResNet50 pré-treinada na "
        "ImageNet + a sua própria receita de ajuste fino, e não isola o efeito do pré-treino. Mudam juntos a "
        "arquitetura e a capacidade, o pré-treino, a taxa de aprendizado, a fase com o backbone congelado, a janela "
        "de seleção da margem, o limite de épocas e o dropout da cabeça. Na fase 1 (backbone congelado), os "
        "BatchNorm do backbone ficaram em modo de inferência; na fase 2 (tudo destravado), rodaram em modo de TREINO "
        "e reestimaram as médias móveis da ImageNet em lotes de 32 imagens NIR (o Keras 3 sobrepõe o training=False "
        "gravado no grafo). As diferenças são descritivas, condicionais aos modelos treinados, e não podem ser "
        "atribuídas ao pré-treino isoladamente."
    ),
}

# Ablações (spec_ml_adicoes, seção 5): um fator por vez em relação ao principal, só no fold 0. ``changes``: as
# chaves da impressão digital do treino que a ablação PODE mudar (além de ``variant``); qualquer outra é sinalizada.
ABLATIONS: dict[str, dict[str, Any]] = {
    "sem_aumento": {
        "factor": "aumento de dados desligado (train.augment.enabled: false)",
        "changes": ("augment.enabled",),
    },
    "margem_zero": {
        "factor": "margem ArcFace m = 0 (softmax normalizado com escala 30; mesmo cronograma, W igual)",
        "changes": ("train.margin",),
    },
    "entrada_128": {
        "factor": "entrada 128×128 em vez de 150×150 (preprocess; cache próprio)",
        "changes": ("preprocess.height", "preprocess.width", "model.height", "model.width"),
    },
}
ABLATION_FOLD = 0
ABLATION_NOTE = (
    "EXPLORATÓRIO (ablação): um fold só (Fold 1, índice 0), um fator por vez em relação ao tratamento principal, com a "
    "mesma semente do fold e as mesmas regras de seleção; sem correção para comparações múltiplas e sem teste de "
    "hipótese. Os intervalos são do bootstrap pareado por indivíduos, condicionais aos dois modelos treinados (não "
    "medem a variação de um novo treino). Nada disso altera a decisão principal do E1 (A = CNN da prova de conceito "
    "+ ArcFace x B = open-iris)."
)
ABLATION_VALIDATION_NOTE = (
    "Validação = pares thousand_val_fold0, os MESMOS que escolheram a época de cada modelo (seleção pela EER de "
    "validação): esses números são otimistas para os dois modelos e servem só para comparar com o teste."
)

PAIRSET_OF_DATASET = {"interval": "interval_all", "lamp": "lamp_all"}

# Campos da impressão digital do treino que DEVEM variar entre folds (o resto tem de ser idêntico; F8).
FOLD_PAYLOAD_KEYS: tuple[str, ...] = (
    "fold", "fold_seed", "num_classes", "split_content_sha256", "train_class_ids_sha256",
    "train_val_rows_sha256", "val_pairs_content_sha256",
)

# F21: as duas convenções de limiar em FMR alvo usadas no projeto (documentação; ver o teste correspondente).
FMR_THRESHOLD_CONVENTIONS = (
    "Limiar em FMR alvo: há duas convenções no código, que escolhem o MESMO ponto de operação (mesmas FMR e "
    "FNMR nos escores em que são calculadas) e diferem só no valor numérico do limiar dentro do intervalo entre "
    "dois escores observados consecutivos. (i) Treino (irisauth.models.scoring.impostor_threshold_at_fmr, limiares "
    "gravados em model_meta.json e usados pelo E2/MVP): com n impostores tolera k = floor(alvo x n) falsos aceites "
    "e devolve o menor float32 estritamente acima do (k+1)-ésimo maior escore impostor (extremo inferior do "
    "intervalo). (ii) Métricas (irisauth.metrics.biometric.threshold_at_fmr e fnmr_at_fmr, usadas nas FNMR@FMR do "
    "E1): o menor escore OBSERVADO (genuíno ou impostor) cujo FMR é <= alvo (extremo superior). Nas FNMR@FMR do E1 "
    "o limiar é recalculado no próprio conjunto de teste, de modo que a diferença não altera nenhum número do E1; "
    "ela só importa quando um limiar de validação é aplicado a outro conjunto (E2/MVP): um escore de teste que caia "
    "dentro do intervalo é aceito pela convenção (i) e rejeitado pela (ii). Com a política 'omit' a convenção (ii) "
    "tira os NaN do denominador; a (i) sempre os mantém (como 'reject')."
)

# Rótulos da decisão (``_decision``): o veredito reflete os três indicadores de ``noninferiority_decision``.
NON_INFERIOR_VERDICT = "não inferior"
INFERIOR_VERDICT = "A inferior a B por mais que δ"
NOT_SHOWN_VERDICT = "não demonstrada"
INCONCLUSIVE_VERDICT = "inconclusivo"
# Escopo acrescentado ao veredito da análise dos pares em comum (tabelas e texto).
COMMON_PAIRS_SCOPE = "nos pares comparáveis por B"

# Alcance da equivalência 'reject' = FRR generalizada (acrescentado às notas FAR/FRR das tabelas do E1).
SINGLE_ATTEMPT_NOTE = (
    "A equivalência entre a política 'reject' e a FRR generalizada vale só para captura única: uma tentativa no "
    "cadastro e uma na verificação, sem nova captura quando a extração falha. O E1 não mede o efeito de uma política "
    "de nova captura, que poderia reduzir a FTE/FTA de um sistema que falha na extração (o E1 não mede isso)."
)
E1_FAR_FRR_NOTE = FAR_FRR_NOTE + " " + SINGLE_ATTEMPT_NOTE


def rate_label(name: str) -> str:
    """Rótulo de uma métrica nas tabelas do E1, com os termos da qualificação ao lado dos da ISO/IEC 19795-1.

    ``eer`` -> ``EER``; ``auc`` -> ``AUC``; ``fnmr@fmr=0.01`` -> ``FNMR (FRR) em FMR (FAR) = 1%``.
    """
    if name == "eer":
        return "EER"
    if name == AUC_METRIC:
        return "AUC"
    if name.startswith("fnmr@fmr="):
        target = float(name.split("=", 1)[1])
        return f"FNMR (FRR) em FMR (FAR) = {fmt_num(100 * target, 3).rstrip('0').rstrip(',')}%"
    return metric_label(name)


def _evaluate(score: np.ndarray, label: np.ndarray, fmr_targets) -> dict:
    """``common.evaluate_scores`` + a AUC exata de cada política (chave ``auc`` de cada bloco de política)."""
    from irisauth.metrics import biometric

    evaluation = common.evaluate_scores(score, label, fmr_targets)
    genuine, impostor = biometric.split_scores(np.asarray(score), np.asarray(label))
    for policy, block in evaluation["policies"].items():
        block["auc"] = biometric.auc(genuine, impostor, policy)
    return evaluation


def _metric_value(evaluation: dict, policy: str, name: str) -> float:
    """``common.metric_value`` que também conhece ``auc`` (acrescentada por :func:`_evaluate`)."""
    if name == AUC_METRIC:
        value = evaluation["policies"][policy].get("auc")
        return float("nan") if value is None else float(value)
    return common.metric_value(evaluation, policy, name)


def fold_label(fold: int) -> str:
    """Rótulo de um fold em textos, tabelas e figuras: ``Fold k`` com k de 1 a n_folds (o índice do arquivo é k - 1)."""
    return f"Fold {int(fold) + 1}"


def _pairset_name(dataset: str, fold: int) -> str:
    if dataset == "thousand":
        return layout.thousand_pairset_name("test", fold)
    return PAIRSET_OF_DATASET[dataset]


def _file_system(cfg, role: str) -> str:
    """Nome do sistema nos arquivos: o papel A usa ``layout.system_a_name`` (``cnn`` ou a variante)."""
    return layout.system_a_name(cfg) if role == SYSTEM_A else role


# ----------------------------------------------------------------------------
# Descoberta dos folds concluídos
# ----------------------------------------------------------------------------

def _has_both(cfg, fold: int, pairset: str) -> bool:
    return all(common.scores_file(cfg, fold, _file_system(cfg, role), pairset).is_file() for role in SYSTEMS)


def _wanted_folds(cfg, folds: list[int] | None) -> list[int]:
    planned = layout.folds(cfg)
    if not folds:
        return planned
    chosen = []
    for fold in folds:
        k = layout.check_fold(cfg, fold)
        if k not in planned:
            raise ValueError(f"fold {k} fora do protocolo a executar (protocol.folds = {planned})")
        if k not in chosen:
            chosen.append(k)
    return sorted(chosen)


def available_folds(cfg, folds: list[int] | None = None) -> dict[str, list[int]]:
    """Folds com os escores dos DOIS sistemas, por subconjunto (``thousand``, ``interval``, ``lamp``)."""
    wanted = _wanted_folds(cfg, folds)
    return {
        dataset: [k for k in wanted if _has_both(cfg, k, _pairset_name(dataset, k))]
        for dataset in E1_DATASETS
    }


# ----------------------------------------------------------------------------
# Modelos dos folds (F1, F8)
# ----------------------------------------------------------------------------

def _model_meta(cfg, fold: int) -> dict:
    """Metadados do modelo do fold, conferidos contra a configuração, a partição e os pares atuais (F1).

    Modelo ausente: ``FileNotFoundError``; de outra configuração/partição: ``RuntimeError``. Os escores
    do fold não são analisados sem um modelo que passe aqui.
    """
    from irisauth.models.train import assert_model_matches_partition

    try:
        return assert_model_matches_partition(cfg, fold)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"o modelo do fold {fold} não está em {layout.e1_dir(cfg, fold)} (retreino em andamento ou "
            "interrompido?): os escores desse fold não podem ser conferidos e não serão analisados. Saídas: (1) "
            "restaure model.keras e model_meta.json do fold; ou (2) restrinja a análise aos outros folds com --folds"
        ) from None


def check_training_consistency(metas: dict[int, dict]) -> dict:
    """Confere que os modelos agregados têm a mesma configuração de treino (F8).

    Compara o ``fingerprint_payload`` de cada fold SEM os campos próprios do fold
    (:data:`FOLD_PAYLOAD_KEYS`). ``RuntimeError`` listando as chaves que diferem; senão devolve
    ``{"identical": True, "compared_keys": [...], "folds": [...]}``.
    """
    from irisauth.models.train import payload_differences

    if not metas:
        return {"identical": True, "compared_keys": [], "folds": []}
    stripped = {k: {key: value for key, value in meta["fingerprint_payload"].items() if key not in FOLD_PAYLOAD_KEYS}
                for k, meta in metas.items()}
    first = min(stripped)
    for fold, payload in stripped.items():
        differences = payload_differences(stripped[first], payload)
        if differences:
            raise RuntimeError(
                f"os modelos dos folds {first} e {fold} foram treinados com configurações diferentes e não podem ser "
                f"agregados: {'; '.join(differences[:12])}. Saídas: (1) retreine o fold divergente com a configuração "
                "congelada; ou (2) restrinja a análise com --folds."
            )
    return {"identical": True, "compared_keys": sorted(stripped[first]), "folds": sorted(metas),
            "excluded_fold_keys": list(FOLD_PAYLOAD_KEYS)}


def _training_entry(meta: dict) -> dict:
    lr_reductions = list(meta.get("lr_reductions") or [])
    return {
        "fold": meta.get("fold"), "fold_seed": meta.get("fold_seed"),
        "num_classes": meta.get("num_classes"), "model_parameters": meta.get("model_parameters"),
        "epochs_run": meta.get("epochs_run"), "epochs_max": meta.get("epochs_max"),
        "stop_reason": meta.get("stop_reason"), "best_epoch": meta.get("best_epoch"),
        "first_full_margin_epoch": meta.get("first_full_margin_epoch"),
        "margin_at_best_epoch": meta.get("margin_at_best_epoch"),
        "selected_during_warmup": meta.get("selected_during_warmup"),
        "warmup_best_epoch": meta.get("warmup_best_epoch"), "warmup_best_val_eer": meta.get("warmup_best_val_eer"),
        "n_lr_reductions": len(lr_reductions), "lr_reductions": lr_reductions,
        "final_learning_rate": meta.get("final_learning_rate"),
        "extensions": list(meta.get("extensions") or []),
        "resumed_at_epochs": list(meta.get("resumed_at_epochs") or []),
        "val_eer": meta.get("val_eer"), "train_seconds": meta.get("train_seconds"),
        "seconds_per_epoch_train_mean": meta.get("seconds_per_epoch_train_mean"),
        "device": (meta.get("device") or {}).get("device"), "model_sha256": meta.get("model_sha256"),
        "fingerprint": meta.get("fingerprint"), "code_id": meta.get("code_id"),
        "finished_at": meta.get("finished_at"),
    }


def variant_epoch_limit_warnings(exploratory: dict) -> list[str]:
    """Avisos de TEXTO para os treinos das variantes exploratórias que chegaram ao limite de épocas.

    Lê só a tabela de treino já montada para cada variante (``epochs_run``, ``epochs_max``, ``best_epoch``,
    ``stop_reason`` e ``extensions``); nada é recalculado. Um treino que roda todas as épocas permitidas pode ter
    parado antes de convergir, e o fato tem de acompanhar o resultado da variante (revisão de 19/11/2026, INV-65:
    o Fold 4 da ResNet50 terminou no limite de 60 épocas). O tratamento principal tem os seus próprios avisos.
    """
    out: list[str] = []
    for name, item in sorted((exploratory.get("variants") or {}).items()):
        for key, entry in sorted((item.get("training") or {}).items(), key=lambda kv: int(kv[0])):
            run, limit = entry.get("epochs_run"), entry.get("epochs_max")
            if run is None or limit is None or int(run) < int(limit):
                continue
            fold = int(key)
            text = (f"Variante {name} (exploratória), {fold_label(fold)} (índice {fold}): o treino chegou ao limite "
                    f"de {int(limit)} épocas ({int(run)} de {int(limit)}, melhor época {entry.get('best_epoch')})")
            if entry.get("stop_reason") == "early_stopping":
                text += "; a parada registrada é a antecipada (por paciência), que coincidiu com o limite"
            text += ", sem extensão" if not entry.get("extensions") else ", depois de estendido"
            out.append(text + "; relatar o fato junto ao resultado da variante")
    return out


def _fold_overlaps(cfg, folds: list[int]) -> dict:
    """Indivíduos compartilhados entre os folds agregados (desenvolvimento e treino), calculados das partições."""
    splits = {k: layout.load_split(cfg, k) for k in folds}
    dev = {k: set(s["train_subjects"]) | set(s["val_subjects"]) for k, s in splits.items()}
    train = {k: set(s["train_subjects"]) for k, s in splits.items()}
    pairs = [(a, b) for i, a in enumerate(folds) for b in folds[i + 1:]]
    out: dict[str, Any] = {"folds": folds, "n_pairs_of_folds": len(pairs)}
    if not pairs:
        return out
    shared_dev = [len(dev[a] & dev[b]) for a, b in pairs]
    shared_train = [len(train[a] & train[b]) for a, b in pairs]
    n_dev = sorted({len(v) for v in dev.values()})
    n_train = sorted({len(v) for v in train.values()})
    out.update(
        n_development=n_dev, n_train=n_train,
        shared_development_min=min(shared_dev), shared_development_max=max(shared_dev),
        shared_train_min=min(shared_train), shared_train_max=max(shared_train),
        shared_development_fraction=min(shared_dev) / max(n_dev[0], 1),
        shared_train_fraction_range=[min(shared_train) / max(n_train[0], 1), max(shared_train) / max(n_train[0], 1)],
    )
    return out


def _count_range(low: int, high: int) -> str:
    """``600`` quando os dois extremos coincidem; senão ``479 a 499``."""
    return str(low) if low == high else f"{low} a {high}"


def _pp_ci(decision: dict) -> str:
    """``-11,74 [-12,93; -10,59] p.p.`` de um dicionário de :func:`_decision`."""
    return (f"{fmt_num(decision.get('estimate_pp'), 2)} [{fmt_num(decision.get('ci_low_pp'), 2)}; "
            f"{fmt_num(decision.get('ci_high_pp'), 2)}] p.p.")


def _pct_range(values, digits: int = 2) -> str:
    """``12,43 a 15,78`` (percentual) de uma lista de frações; um valor só quando coincidem."""
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return common.MISSING
    low, high = fmt_pct(min(vals), digits), fmt_pct(max(vals), digits)
    return low if low == high else f"{low} a {high}"


def mandatory_caveats(overlaps: dict, n_folds_done: int, policy_dependence: dict | None = None) -> list[str]:
    """Ressalvas obrigatórias do agregado entre folds (texto do relatório; spec, seção 7).

    ``policy_dependence`` (de :func:`_policy_dependence`, presente quando algum sistema tem comparações
    impossíveis no teste do Thousand) acrescenta as ressalvas da política de ``NaN``: a decisão depende dela,
    a contagem de folds não inferiores vale só para a política principal, as taxas de B com 'reject' são pisos
    da falha de extração e a equivalência com a FRR generalizada vale só para captura única.
    """
    if overlaps.get("n_pairs_of_folds"):
        dev_text = (
            f"dois folds compartilham "
            f"{_count_range(overlaps['shared_development_min'], overlaps['shared_development_max'])} dos "
            f"{overlaps['n_development'][0]} indivíduos de desenvolvimento "
            f"({fmt_pct(overlaps['shared_development_fraction'], 0)}%) e "
            f"{_count_range(overlaps['shared_train_min'], overlaps['shared_train_max'])} dos "
            f"{overlaps['n_train'][0]} indivíduos de treino"
        )
    else:
        dev_text = "com um único fold analisado não há sobreposição a medir, mas a ressalva vale para o agregado"
    out = [
        "Os folds NÃO são réplicas independentes: " + dev_text + " (os modelos são treinados com conjuntos muito "
        "parecidos). Média e desvio padrão entre folds são DESCRITIVOS e não devem ser lidos como variabilidade "
        "entre réplicas independentes.",
        "O IC por bootstrap é CONDICIONAL aos modelos treinados: reamostra os indivíduos de teste dentro de cada fold "
        "(mesmas multiplicidades para A e B) e mede a incerteza da amostra de indivíduos de teste, não a do treino "
        "(outro sorteio de indivíduos de treino ou outra inicialização dariam outros modelos).",
        f"O fold 0 (Fold 1) é o único bloco de teste que não participou da escolha da configuração de treino; o "
        f"resultado dele é relatado também em separado. Folds analisados: {n_folds_done}.",
    ]
    if not policy_dependence:
        return out
    dep = policy_dependence
    policy = dep["policy"]
    primary, common_pairs = dep["primary"], dep.get("common")
    if common_pairs is not None and common_pairs["verdict"] == INCONCLUSIVE_VERDICT:
        out.append(
            f"O resultado pode depender da política de NaN: com a política pré-registrada '{policy}', D = "
            f"{_pp_ci(primary)} ({primary['verdict']}); a sensibilidade dos pares em comum é inconclusiva (pares em "
            f"comum insuficientes). A contagem 'Folds individualmente não inferiores: {dep['n_folds_non_inferior']} de "
            f"{dep['n_folds']}' vale com '{policy}'. A política principal não é trocada com base nos resultados "
            "(protocolo, seção 15, item 3)."
        )
    elif common_pairs is not None:
        same = bool(primary["non_inferior"]) == bool(common_pairs["non_inferior"])
        out.append(
            "O resultado DEPENDE DA POLÍTICA DE NaN (comparações impossíveis): com a política pré-registrada "
            f"'{policy}', D = {_pp_ci(primary)} ({primary['verdict']}); nos pares em comum (A e B só nos pares que os dois "
            f"conseguem comparar), D = {_pp_ci(common_pairs)} ({common_pairs['verdict']} {COMMON_PAIRS_SCOPE}). "
            + ("As duas leituras levam à mesma decisão. " if same else
               "As duas leituras levam a decisões DIFERENTES. ")
            + f"A contagem 'Folds individualmente não inferiores: {dep['n_folds_non_inferior']} de {dep['n_folds']}' "
            f"vale com '{policy}'; nos pares em comum são {dep['n_folds_common_non_inferior']} de {dep['n_folds']}"
            + (f", e em {dep['n_folds_common_inferior']} deles A é inferior a B por mais que δ"
               if dep["n_folds_common_inferior"] else "")
            + ". A política principal não é trocada com base nos resultados; a política confirmatória é decisão de "
            "protocolo (protocolo, seção 15, item 3)."
        )
    for floor in dep.get("floors", []):
        fixed = "; ".join(f"{fmt_pct(v)}% em FMR = {fmt_num(100 * t, 3).rstrip('0').rstrip(',')}%"
                          for t, v in floor["fnmr_at_fmr"])
        text = (
            f"Com '{policy}', a FNMR de {floor['system_short']} em qualquer limiar nunca fica abaixo da sua fração de "
            f"genuínos sem comparação no teste do Thousand (média {fmt_pct(floor['rate_genuine_not_compared'])}%): o "
            f"EER ({fmt_pct(floor['eer'])}%) e as FNMR em FMR fixa ({fixed}) de {floor['system_short']} são PISOS "
            "impostos pela falha de extração, e não medidas do comparador; pelo mesmo motivo a AUC de "
            f"{floor['system_short']} com '{policy}' ({fmt_num(floor['auc'], 4)}) tem um teto (com 'omit': "
            f"{fmt_num(floor['auc_omit'], 4)})."
        )
        if floor.get("other_fnmr_at_lowest_fmr") is not None:
            gap_fmr = abs(floor["other_fnmr_at_lowest_fmr"] - floor["fnmr_at_fmr"][-1][1])
            gap_eer = abs(floor["other_eer"] - floor["eer"])
            text += (
                f" Em FMR = {fmt_num(100 * floor['lowest_fmr'], 3).rstrip('0').rstrip(',')}%, a distância com "
                f"'{policy}' ({floor['other_short']} {fmt_pct(floor['other_fnmr_at_lowest_fmr'])}% contra "
                f"{floor['system_short']} {fmt_pct(floor['fnmr_at_fmr'][-1][1])}%) é "
                f"{'menor' if gap_fmr < gap_eer else 'maior'} que a do EER "
                f"({floor['other_short']} {fmt_pct(floor['other_eer'])}% contra {floor['system_short']} "
                f"{fmt_pct(floor['eer'])}%)."
            )
        out.append(text)
    if policy == "reject":
        out.append(SINGLE_ATTEMPT_NOTE + " A leitura com 'reject' responde, portanto, à pergunta sobre um sistema de "
                   "captura única, e a dos pares em comum, à pergunta sobre o comparador.")
    return out


# ----------------------------------------------------------------------------
# Carga e validação dos escores de um fold
# ----------------------------------------------------------------------------

@dataclass
class PairsetResult:
    """Tudo o que a análise calcula para um conjunto de pares de um fold."""

    fold: int
    pairset: str
    dataset: str
    n_subjects: int
    evaluation: dict[str, dict]                 # papel (cnn/openiris) -> saída de common.evaluate_scores
    failure: dict[str, dict]                    # papel -> falha de extração
    template_bytes: dict[str, int | None]
    provenance: dict[str, dict] = field(default_factory=dict)  # papel -> hashes do modelo/embeddings/códigos/pares
    boot: dict[str, Any] = field(default_factory=dict)   # "independent" | "joint" | "common" | F16 -> resultado
    det: dict[str, dict] = field(default_factory=dict)   # papel -> pontos da curva DET (política principal)
    roc: dict[str, dict] = field(default_factory=dict)   # papel -> TMR na grade ROC_FMR_GRID (média vertical)
    extra: dict[str, Any] = field(default_factory=dict)  # contagens das análises de sensibilidade
    # papel -> distribuição dos escores (médias, desvios, d') e, fora do Thousand, FMR/FNMR no limiar de EER do
    # teste do Thousand do mesmo fold (descritivo; QP5.1)
    distribution: dict[str, dict] = field(default_factory=dict)
    seconds: float = 0.0


def _check_score_meta(cfg, path: Path, meta: dict, n_scores: int, n_pairs: int, pairs_sha: str) -> None:
    if n_scores != n_pairs:
        raise RuntimeError(f"{path}: {n_scores} escores para {n_pairs} pares; refaça os escores (e1_run)")
    if meta.get("pairs_sha256") not in (None, pairs_sha):
        raise RuntimeError(f"{path} foi calculado com outra versão do conjunto de pares; refaça os escores (e1_run)")
    if meta.get("profile") not in (None, cfg.profile):
        raise common.ProfileMismatchError(
            f"{path} pertence ao perfil {meta.get('profile')!r}, mas a configuração é do perfil {cfg.profile!r}"
        )
    codes_file = meta.get("codes_file")
    if codes_file and not _codes_file_in_artifacts(cfg, codes_file):
        raise common.ProfileMismatchError(
            f"{path} foi calculado com iris codes de outro diretório de artefatos ({codes_file}); "
            "fumaça e perfil completo não podem ser misturados"
        )
    if meta.get("codes_complete") is False:
        raise RuntimeError(f"{path} foi calculado com codes.npz parcial; refaça extract_b e score_b")


def _within(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
    except ValueError:
        return False
    return True


def _codes_file_in_artifacts(cfg, codes_file: str) -> bool:
    """O ``codes_file`` gravado nos metadados dos escores do sistema B fica sob o diretório de artefatos do perfil?

    Primeiro, pelo caminho como está (absoluto, ou relativo à raiz do projeto). Se não fica, e o caminho é absoluto
    de outra pasta, ele ainda é aceito quando vem da raiz de projeto que o ``PERFIL.json`` dos resultados do E1
    registra (``common.recorded_project_root``: a mesma árvore, copiada ou movida para outra pasta ou máquina) e,
    trocada essa raiz pela atual, cai sob o diretório de artefatos. Assim a conferência deixa de depender do caminho
    absoluto da máquina em que os escores foram calculados, e fumaça e perfil completo continuam separados
    (19/11/2026; nenhum cálculo muda). O conteúdo dos iris codes é conferido à parte, pelo hash
    (``_check_scores_fresh``).
    """
    artifacts = Path(cfg.paths.artifacts).resolve()
    root = common._cfg_root(cfg)
    recorded = Path(str(codes_file))
    if not recorded.is_absolute() and root is None:
        return False
    candidate = recorded if recorded.is_absolute() else root / recorded
    if _within(candidate.resolve(), artifacts):
        return True
    if not recorded.is_absolute() or root is None:
        return False
    old_root = common.recorded_project_root(common.e1_results_dir(cfg), cfg)
    if old_root is None:
        return False
    try:
        tail = recorded.relative_to(old_root)
    except ValueError:
        return False
    return _within((root / tail).resolve(), artifacts)


_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _sha(path: Path) -> str:
    """SHA-256 de um arquivo, com cache por (caminho, tamanho, data de modificação)."""
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _SHA_CACHE:
        _SHA_CACHE[key] = layout.file_sha256(path)
    return _SHA_CACHE[key]


def _check_scores_fresh(cfg, fold: int, role: str, dataset: str, path: Path, meta: dict, model_meta: dict) -> None:
    """Recusa escores que não correspondem aos artefatos de origem (modelo do fold, embeddings, iris codes).

    ``model_meta`` já passou por ``assert_model_matches_partition`` (F1). Os escores do sistema A têm de
    ter sido calculados com ESSE modelo (``model_sha256``), e os do sistema B com os iris codes guardados.
    """
    hint = "rode de novo: python -m irisauth.experiments.e1_run --config <yaml>"
    if role == SYSTEM_A:
        emb_path = layout.embeddings_path(cfg, fold, dataset)
        if meta.get("embeddings_sha256") and emb_path.is_file() and _sha(emb_path) != meta["embeddings_sha256"]:
            raise RuntimeError(f"{path} foi calculado com outra versão dos embeddings de {dataset}; {hint}")
        if meta.get("fold") not in (None, fold):
            raise RuntimeError(f"{path} diz fold {meta.get('fold')!r}, mas está no diretório do fold {fold}")
        if meta.get("model_sha256") != model_meta.get("model_sha256"):
            raise RuntimeError(
                f"{path} foi calculado com outro modelo (model_sha256 {str(meta.get('model_sha256'))[:12]}..., modelo "
                f"conferido do fold {fold}: {str(model_meta.get('model_sha256'))[:12]}...; o fold foi retreinado?); {hint}"
            )
    else:
        from irisauth.baseline.codes import codes_file

        codes = codes_file(cfg, dataset, SYSTEM_B)
        if meta.get("codes_sha256") and codes.is_file() and _sha(codes) != meta["codes_sha256"]:
            raise RuntimeError(f"{path} foi calculado com outra versão dos iris codes de {dataset}; {hint}")


def _failure_info(meta: dict, evaluation: dict, n_images_pairset: int) -> dict:
    n_images = int(meta.get("n_images", n_images_pairset))
    n_failed = meta.get("n_images_without_template")
    return {
        "n_images": n_images,
        "n_images_without_template": None if n_failed is None else int(n_failed),
        "rate": None if n_failed is None or not n_images else float(n_failed) / n_images,
        "n_genuine_not_compared": evaluation["n_nan_genuine"],
        "n_impostor_not_compared": evaluation["n_nan_impostor"],
        "rate_genuine_not_compared": evaluation["n_nan_genuine"] / max(evaluation["n_genuine"], 1),
        "rate_impostor_not_compared": evaluation["n_nan_impostor"] / max(evaluation["n_impostor"], 1),
    }


def _template_bytes(cfg, role: str, dataset: str, meta: dict, model_meta: dict) -> int | None:
    if role == SYSTEM_A:
        if meta.get("template_bytes") is not None:
            return int(meta["template_bytes"])
        if model_meta.get("embedding_dim"):
            return int(model_meta["embedding_dim"]) * 4
        return None
    from irisauth.baseline.codes import codes_file
    from irisauth.baseline.latency import template_size

    if not codes_file(cfg, dataset, SYSTEM_B).is_file():
        return None
    return int(template_size(cfg, dataset, SYSTEM_B)["total_bytes"])


_FRAME_RE = re.compile(r"(\d+)$")


def frame_index(image_id: str) -> int | None:
    """Índice do quadro de uma imagem: os dígitos finais do nome do arquivo (``S5000L03`` -> 3)."""
    match = _FRAME_RE.search(str(image_id).rsplit("/", 1)[-1])
    return int(match.group(1)) if match else None


def frame_gaps(pairs) -> np.ndarray:
    """Distância entre os índices de quadro das duas imagens de cada par genuíno (``-1`` em impostores).

    ``ValueError`` se o índice de alguma imagem de par genuíno não puder ser lido do nome do arquivo.
    """
    index = np.array([-1 if (f := frame_index(i)) is None else f for i in pairs.image_ids], dtype=np.int64)
    genuine = pairs.label == 1
    a, b = index[pairs.idx_a], index[pairs.idx_b]
    if np.any(genuine & ((a < 0) | (b < 0))):
        raise ValueError(f"{pairs.name}: índice de quadro ilegível em imagens de pares genuínos")
    return np.where(genuine, np.abs(a - b), -1)


def score_distribution(genuine: np.ndarray, impostor: np.ndarray) -> dict:
    """Médias e desvios padrão dos escores genuínos e impostores válidos e o d' (descritivo; QP5.1).

    ``d' = |média genuína − média impostora| / sqrt((var genuína + var impostora) / 2)``, só com escores finitos.
    """
    out: dict[str, Any] = {}
    for name, values in (("genuine", genuine), ("impostor", impostor)):
        v = np.asarray(values, dtype=np.float64)
        v = v[np.isfinite(v)]
        out[f"{name}_n"] = int(v.size)
        out[f"{name}_mean"] = float(v.mean()) if v.size else None
        out[f"{name}_std"] = float(v.std(ddof=1)) if v.size > 1 else None
    if out["genuine_std"] is not None and out["impostor_std"] is not None:
        pooled = np.sqrt((out["genuine_std"] ** 2 + out["impostor_std"] ** 2) / 2.0)
        out["dprime"] = float(abs(out["genuine_mean"] - out["impostor_mean"]) / pooled) if pooled > 0 else None
    else:
        out["dprime"] = None
    return out


def _subset_bootstrap(scores_a, scores_b, pairs, keep: np.ndarray, kwargs: dict, seed: int, policy: str):
    from irisauth.metrics.bootstrap import paired_bootstrap

    return paired_bootstrap(scores_a[keep], scores_b[keep], pairs.label[keep], pairs.subj_a[keep], pairs.subj_b[keep],
                            seed=seed, nan_policy=policy, **kwargs)


def _analyse_pairset(cfg, fold: int, dataset: str, settings: dict, metrics: list[str], n_boot: int,
                     independent_seed: int | None, joint_mult: np.ndarray | None, joint_seed: int,
                     primary_set: bool, model_meta: dict,
                     reference_thresholds: dict[str, float] | None = None) -> PairsetResult:
    from irisauth.experiments.e1_run import all_epochs_selection, all_epochs_system, check_test_pairset
    from irisauth.metrics import biometric
    from irisauth.metrics.bootstrap import paired_bootstrap

    t0 = time.perf_counter()
    name = _pairset_name(dataset, fold)
    pairs = layout.load_pairs(cfg, name)
    if dataset == "thousand":
        check_test_pairset(cfg, fold, pairs)
    pairs_sha = layout.file_sha256(layout.pairs_path(cfg, name))
    scores: dict[str, np.ndarray] = {}
    evaluation: dict[str, dict] = {}
    failure: dict[str, dict] = {}
    templates: dict[str, int | None] = {}
    provenance: dict[str, dict] = {}
    det: dict[str, dict] = {}
    roc: dict[str, dict] = {}
    distribution: dict[str, dict] = {}
    policy = settings["nan_policy"]
    for role in SYSTEMS:
        path = common.scores_file(cfg, fold, _file_system(cfg, role), name)
        score, meta = common.load_scores(path)
        _check_score_meta(cfg, path, meta, int(score.shape[0]), pairs.n_pairs, pairs_sha)
        _check_scores_fresh(cfg, fold, role, dataset, path, meta, model_meta)
        provenance[role] = {
            # caminho absoluto mantido: docs/registros/conferencias/e1_20261117/prov.py abre o arquivo por este campo
            "scores_file": str(path), "scores_sha256": _sha(path), "pairs_sha256": pairs_sha,
            **{key: meta[key] for key in ("model_sha256", "model_fingerprint", "embeddings_sha256", "codes_sha256",
                                          "codes_fingerprint", "codes_versions", "quality_gates", "matcher",
                                          "created_at", "created_utc")
               if meta.get(key) is not None},
        }
        scores[role] = score
        evaluation[role] = _evaluate(score, pairs.label, settings["fmr_targets"])
        failure[role] = _failure_info(meta, evaluation[role], len(pairs.image_ids))
        templates[role] = _template_bytes(cfg, role, dataset, meta, model_meta)
        genuine, impostor = biometric.split_scores(score, pairs.label)
        det[role] = biometric.det_points(genuine, impostor, policy, max_points=int(settings["det_max_points"]))
        roc[role] = biometric.roc_at_fmr(genuine, impostor, ROC_FMR_GRID, policy)
        distribution[role] = score_distribution(genuine, impostor)
        threshold = (reference_thresholds or {}).get(role)
        if threshold is not None and np.isfinite(threshold):
            fmr, fnmr = biometric.rates_at_threshold(genuine, impostor, float(threshold), policy)
            distribution[role]["at_thousand_eer_threshold"] = {
                "threshold": float(threshold), "nan_policy": policy, "fmr": float(fmr), "fnmr": float(fnmr),
                "reference": layout.thousand_pairset_name("test", fold),
            }

    result = PairsetResult(fold=fold, pairset=name, dataset=dataset, n_subjects=int(len(pairs.subjects)),
                           evaluation=evaluation, failure=failure, template_bytes=templates, provenance=provenance,
                           det=det, roc=roc, distribution=distribution)
    kwargs = dict(metrics=tuple(metrics), n_boot=n_boot, ci_level=float(settings["ci_level"]),
                  n_subjects=len(pairs.subjects))
    # A AUC (descritiva) entra só no bootstrap principal e no conjunto; as multiplicidades não dependem das
    # métricas pedidas, de modo que as réplicas do EER (e a decisão) são as mesmas com ou sem ela.
    main_kwargs = dict(kwargs, metrics=(*metrics, AUC_METRIC))
    args = (scores[SYSTEM_A], scores[SYSTEM_B], pairs.label, pairs.subj_a, pairs.subj_b)
    if independent_seed is not None:
        result.boot["independent"] = paired_bootstrap(*args, seed=independent_seed, nan_policy=policy, **main_kwargs)
    if joint_mult is not None:
        res = paired_bootstrap(*args, seed=joint_seed, nan_policy=policy, multiplicities=joint_mult, **main_kwargs)
        res.meta["mode"] = "joint"
        result.boot["joint"] = res
    if primary_set and independent_seed is not None:
        # Sensibilidade: os dois sistemas apenas nos pares em que AMBOS têm escore.
        missing = np.isnan(scores[SYSTEM_A]) | np.isnan(scores[SYSTEM_B])
        a = np.where(missing, np.nan, scores[SYSTEM_A]).astype(np.float32)
        b = np.where(missing, np.nan, scores[SYSTEM_B]).astype(np.float32)
        res = paired_bootstrap(a, b, pairs.label, pairs.subj_a, pairs.subj_b, seed=independent_seed,
                               nan_policy="omit", **kwargs)
        genuine = pairs.label == 1
        res.meta.update(analysis="common_pairs", n_genuine_used=int((genuine & ~missing).sum()),
                        n_impostor_used=int((~genuine & ~missing).sum()))
        result.boot["common"] = res

        # F16 (a): genuínos de quadros adjacentes x não adjacentes; impostores inteiros nas duas leituras.
        try:
            gaps = frame_gaps(pairs)
        except ValueError as exc:
            result.extra["frame_gap_error"] = str(exc)
        else:
            impostor = pairs.label == 0
            for key, mask in (("frame_gap_adjacent", gaps == 1), ("frame_gap_non_adjacent", gaps >= 2)):
                n_gen = int(mask.sum())
                result.extra[f"{key}_n_genuine"] = n_gen
                if n_gen == 0:
                    continue
                res = _subset_bootstrap(scores[SYSTEM_A], scores[SYSTEM_B], pairs, mask | impostor, kwargs,
                                        independent_seed, policy)
                res.meta.update(analysis=key, n_genuine_used=n_gen, n_impostor_used=int(impostor.sum()))
                result.boot[key] = res

        # F16 (b): modelo escolhido entre TODAS as épocas (warmup_best.keras quando o aquecimento vence).
        selection = all_epochs_selection(model_meta)
        result.extra["all_epochs_selection"] = selection
        score_all = None
        if selection["source"] == "primary":
            score_all = scores[SYSTEM_A]
        else:
            path = common.scores_file(cfg, fold, all_epochs_system(cfg), name)
            if path.is_file():
                score_all, meta = common.load_scores(path)
                _check_score_meta(cfg, path, meta, int(score_all.shape[0]), pairs.n_pairs, pairs_sha)
                if meta.get("primary_model_sha256") != model_meta.get("model_sha256"):
                    raise RuntimeError(f"{path} foi calculado para outro modelo do fold {fold}; refaça score_a_all_epochs")
            else:
                result.extra["all_epochs_missing"] = common.project_path(path, cfg)
        if score_all is not None:
            res = paired_bootstrap(score_all, scores[SYSTEM_B], pairs.label, pairs.subj_a, pairs.subj_b,
                                   seed=independent_seed, nan_policy=policy, **kwargs)
            res.meta.update(analysis="all_epochs_selection", selection=selection)
            result.boot["all_epochs_selection"] = res
    result.seconds = time.perf_counter() - t0
    return result


def _subjects_of(cfg, name: str) -> np.ndarray:
    with np.load(layout.pairs_path(cfg, name), allow_pickle=False) as data:
        return np.asarray(data["subjects"]).astype(str)


# ----------------------------------------------------------------------------
# AUC (descritiva)
# ----------------------------------------------------------------------------

def _estimate_brief(estimate) -> dict:
    return {"estimate": estimate.estimate, "ci_low": estimate.ci_low, "ci_high": estimate.ci_high,
            "ci_level": estimate.ci_level, "n_boot": estimate.n_boot, "n_valid": estimate.n_valid}


def _boot_analysis_of(dataset: str) -> str:
    """Bootstrap usado nos IC descritivos: estratificado por fold no Thousand; conjunto no Interval e no Lamp."""
    return "independent" if dataset == "thousand" else "joint"


def _auc_summary(results: dict, aggregates: dict, planned: list[int], policy: str) -> dict:
    """AUC por fold e agregada (média entre folds) de A, B e A − B em cada subconjunto. Descritiva."""
    out: dict[str, Any] = {
        "metric": AUC_METRIC, "nan_policy": policy,
        "status": "descritiva: não entra na decisão principal (EER) e não tem teste de hipótese",
        "definition": "área exata sob a ROC = estatística de Mann-Whitney P(genuíno > impostor), empates 1/2; com "
                      "'reject' uma comparação impossível vale como o pior escore (-inf) nos dois lados; maior = "
                      "melhor, diferença A − B positiva favorece A",
        "datasets": {},
    }
    for dataset in E1_DATASETS:
        folds = [k for k in planned if k in results[dataset]]
        if not folds:
            continue
        analysis = _boot_analysis_of(dataset)
        per_fold: dict[str, Any] = {}
        for k in folds:
            res = results[dataset][k]
            entry: dict[str, Any] = {
                "a": _metric_value(res.evaluation[SYSTEM_A], policy, AUC_METRIC),
                "b": _metric_value(res.evaluation[SYSTEM_B], policy, AUC_METRIC),
                "omit": {"a": _metric_value(res.evaluation[SYSTEM_A], "omit", AUC_METRIC),
                         "b": _metric_value(res.evaluation[SYSTEM_B], "omit", AUC_METRIC)},
            }
            boot = res.boot.get(analysis)
            if boot is not None and AUC_METRIC in boot.diff:
                entry.update(a_ci=[boot.a[AUC_METRIC].ci_low, boot.a[AUC_METRIC].ci_high],
                             b_ci=[boot.b[AUC_METRIC].ci_low, boot.b[AUC_METRIC].ci_high],
                             diff=boot.diff[AUC_METRIC].estimate,
                             diff_ci=[boot.diff[AUC_METRIC].ci_low, boot.diff[AUC_METRIC].ci_high])
            per_fold[str(k)] = entry
        aggregate = None
        agg = aggregates[dataset].get(analysis)
        if agg is not None and AUC_METRIC in agg.diff:
            aggregate = {
                "analysis": analysis, "folds": agg.meta.get("folds"),
                **{group: _estimate_brief(agg.groups[group][AUC_METRIC]) for group in ("a", "b", "diff")},
                "across": {group: agg.across[group][AUC_METRIC] for group in ("a", "b", "diff")},
            }
        out["datasets"][dataset] = {"bootstrap_analysis": analysis, "per_fold": per_fold, "aggregate": aggregate}
    return out


def _n_folds_text(n: int) -> str:
    return f"{n} fold" if n == 1 else f"{n} folds"


def _vertical_average(curves: list[dict]) -> dict | None:
    """Média vertical de curvas ROC na grade ``ROC_FMR_GRID`` (TMR média entre folds em cada FMR alvo).

    Só vai até a menor, entre os folds, das maiores FMR alcançáveis: com a política 'reject' e falhas de extração
    um sistema nunca aceita as comparações impossíveis e a sua curva termina antes de FMR = 1 (a AUC fecha esse
    trecho com um segmento de reta até (1, 1); a figura não o desenha).
    """
    curves = [c for c in curves if c is not None]
    if not curves:
        return None
    stack = np.vstack([np.asarray(c["tmr"], dtype=np.float64) for c in curves])
    # FMR do ponto conservador no maior alvo da grade (1,0) = maior FMR alcançável do fold
    reach = min(float(np.asarray(c["fmr"], dtype=np.float64)[int(np.argmax(c["fmr_target"]))]) for c in curves)
    keep = np.all(np.isfinite(stack), axis=0) & (ROC_FMR_GRID <= reach * (1.0 + 1e-12))
    if not keep.any():
        return None
    return {"fmr": ROC_FMR_GRID[keep], "tmr": stack[:, keep].mean(axis=0), "n_folds": len(curves),
            "max_fmr_reached": reach}


# ----------------------------------------------------------------------------
# Variantes do sistema A (EXPLORATÓRIAS)
# ----------------------------------------------------------------------------

def discover_variants(cfg) -> dict[str, dict]:
    """Variantes do sistema A escritas sobre o perfil de ``cfg``.

    Fontes: ``irisauth.models.variants.available_variants(cfg.config_path)`` e os marcadores
    ``VARIANTE.json`` de ``<results>/e1_variantes/<nome>/`` (campo ``variant_config``, gravado pelo
    ``e1_run``). Devolve ``{nome: {"config", "marker", "cfg", "error"}}``: ``cfg`` é a configuração da
    variante conferida por ``load_variant_config`` (mesmo perfil e mesmos diretórios de artefatos e de
    resultados que ``cfg``) ou ``None``, com o motivo em ``error``. Não lê escores nem modelos.
    """
    from irisauth.experiments.e1_run import VARIANT_MARKER
    from irisauth.models.variants import available_variants, load_variant_config

    found: dict[str, dict] = {}
    try:
        configs = available_variants(cfg.config_path) if getattr(cfg, "config_path", None) else {}
    except (OSError, ValueError):
        configs = {}
    for name, path in configs.items():
        found[name] = {"config": str(path), "marker": None}
    root = Path(cfg.paths.results) / "e1_variantes"
    if root.is_dir():
        for marker_path in sorted(root.glob(f"*/{VARIANT_MARKER}")):
            name = marker_path.parent.name
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                marker = {"error": f"{marker_path} ilegível: {exc}"}
            entry = found.setdefault(name, {"config": marker.get("variant_config"), "marker": None})
            entry["marker"] = marker
    for name, entry in found.items():
        entry.update(cfg=None, error=None)
        path = entry.get("config")
        if not path or not Path(path).is_file():
            entry["error"] = f"arquivo da variante não encontrado ({path})"
            continue
        try:
            vcfg = load_variant_config(path)
        except (OSError, ValueError, KeyError) as exc:
            entry["error"] = f"configuração da variante recusada: {exc}"
            continue
        if layout.variant(vcfg) != name:
            entry["error"] = f"{path} declara a variante {layout.variant(vcfg)!r}, não {name!r}"
            continue
        same = vcfg.get("profile") == cfg.get("profile") and all(
            Path(getattr(vcfg.paths, key)).resolve() == Path(getattr(cfg.paths, key)).resolve()
            for key in ("artifacts", "results"))
        if not same:
            entry["error"] = f"{path} foi escrita sobre outro perfil ou outros diretórios de artefatos/resultados"
            continue
        entry["cfg"] = vcfg
    return found


def _variant_pairset(cfg, vcfg, name: str, fold: int, dataset: str, settings: dict, n_boot: int,
                     seed: int, multiplicities: np.ndarray | None, model_meta: dict,
                     primary: PairsetResult) -> dict:
    """Escores da variante em um conjunto de pares: conferências, métricas, curvas e bootstrap pareado.

    O bootstrap da variante usa as MESMAS multiplicidades de indivíduos do bootstrap principal do conjunto
    (mesma semente por fold no Thousand; as mesmas multiplicidades conjuntas no Interval e no Lamp), de modo
    que as réplicas de A e de B já calculadas na análise principal são reaproveitadas: a diferença
    ``variante − A`` (ou ``− B``) de cada réplica é a diferença das réplicas no mesmo conjunto reamostrado.
    """
    from irisauth.metrics import biometric
    from irisauth.metrics.bootstrap import Estimate, PairedBootstrapResult, bootstrap_metrics

    pairset = _pairset_name(dataset, fold)
    pairs = layout.load_pairs(cfg, pairset)
    pairs_sha = layout.file_sha256(layout.pairs_path(cfg, pairset))
    path = common.scores_file(vcfg, fold, name, pairset)
    score, meta = common.load_scores(path)
    _check_score_meta(vcfg, path, meta, int(score.shape[0]), pairs.n_pairs, pairs_sha)
    if meta.get("system") not in (None, name):
        raise RuntimeError(f"{path} diz sistema {meta.get('system')!r}, não a variante {name!r}")
    _check_scores_fresh(vcfg, fold, SYSTEM_A, dataset, path, meta, model_meta)
    policy = settings["nan_policy"]
    evaluation = _evaluate(score, pairs.label, settings["fmr_targets"])
    genuine, impostor = biometric.split_scores(score, pairs.label)
    analysis = "independent" if multiplicities is None else "joint"
    reference = primary.boot.get(analysis)
    ci_level = float(settings["ci_level"])
    if reference is None or reference.meta.get("n_boot") != n_boot or reference.meta.get("seed") != seed or \
            reference.meta.get("n_subjects") != len(pairs.subjects):
        raise RuntimeError(f"{pairset}: o bootstrap principal do fold {fold} não está disponível com as mesmas "
                           "multiplicidades; a comparação pareada da variante não pode ser feita")
    own = bootstrap_metrics(score, pairs.label, pairs.subj_a, pairs.subj_b,
                            metrics=(*common.metric_keys(settings["fmr_targets"]), AUC_METRIC), n_boot=n_boot,
                            seed=seed, ci_level=ci_level, nan_policy=policy, n_subjects=len(pairs.subjects),
                            multiplicities=multiplicities)
    boots = {}
    for role, group in ((SYSTEM_A, "a"), (SYSTEM_B, "b")):
        ref = getattr(reference, group)
        diff = {metric: Estimate.from_samples(metric, est.estimate - ref[metric].estimate,
                                              est.samples - ref[metric].samples, ci_level)
                for metric, est in own.estimates.items()}
        meta = dict(own.meta, paired=True, difference=f"{name} − {role}", analysis=f"{name} − {role}",
                    exploratory=True, mode=analysis,
                    reference_replicates=f"réplicas de {role} do bootstrap principal '{analysis}' (mesmas "
                                         "multiplicidades)")
        boots[f"vs_{role}"] = PairedBootstrapResult(a=own.estimates, b=ref, diff=diff, meta=meta)
    return {
        "pairset": pairset, "n_subjects": int(len(pairs.subjects)), "evaluation": evaluation,
        "failure": _failure_info(meta, evaluation, len(pairs.image_ids)),
        "provenance": {"scores_file": str(path), "scores_sha256": _sha(path), "pairs_sha256": pairs_sha,
                       **{key: meta[key] for key in ("model_sha256", "model_fingerprint", "embeddings_sha256",
                                                     "created_at") if meta.get(key) is not None}},
        "det": biometric.det_points(genuine, impostor, policy, max_points=int(settings["det_max_points"])),
        "roc": biometric.roc_at_fmr(genuine, impostor, ROC_FMR_GRID, policy),
        "boot": boots,
    }


def _variant_latency(cfg, vcfg, name: str, folds: list[int], settings: dict) -> dict:
    """Latência da variante (descritiva), se ``e1_run --variant ... --steps latency`` a mediu."""
    from irisauth.experiments.e1_latency import load_latency
    from irisauth.experiments.e1_run import latency_file
    from irisauth.metrics.stats import describe_latency

    lat = settings["latency"]
    out: dict[str, Any] = {"available": False, "devices": {}, "warnings": []}
    for device in lat["devices"]:
        values, used = [], []
        for fold in folds:
            path = latency_file(vcfg, fold, name, layout.thousand_pairset_name("test", fold), device)
            if not path.is_file():
                continue
            data = load_latency(path)
            if data["meta"].get("profile") not in (None, cfg.profile):
                raise common.ProfileMismatchError(f"{path} pertence a outro perfil")
            values.append(np.asarray(data["total_ms"], dtype=np.float64))
            used.append(fold)
            load = data["meta"].get("load_average_before")
            cpu_count = data["meta"].get("cpu_count")
            fraction = float(data["meta"].get("max_load_fraction", lat["max_load_fraction"]))
            if load and cpu_count and load[0] > fraction * cpu_count:
                out["warnings"].append(f"{fold_label(fold)}, {name} ({device}): medição feita com a máquina ocupada "
                                       f"(carga {load[0]} para {cpu_count} CPUs); não reporte esta latência")
        if values:
            out["available"] = True
            out["devices"][device] = {"folds": used, **describe_latency(np.concatenate(values))}
    return out


def _analyse_variant(cfg, vcfg, name: str, settings: dict, available: dict, planned: list[int], n_boot: int,
                     fold_boot_seeds: dict, joint: dict, joint_seeds: dict, primary_results: dict) -> dict | None:
    """Seção exploratória de UMA variante; ``None`` se ela não tem escores no teste do Thousand de um fold concluído."""
    from irisauth.metrics.bootstrap import aggregate_repetitions
    from irisauth.metrics.stats import summarize
    from irisauth.models.train import assert_model_matches_partition

    policy = settings["nan_policy"]
    metrics = common.metric_keys(settings["fmr_targets"])
    with_scores = {d: [k for k in available[d] if common.scores_file(vcfg, k, name, _pairset_name(d, k)).is_file()]
                   for d in E1_DATASETS}
    if not with_scores["thousand"]:
        return None
    excluded: list[dict] = []
    metas: dict[int, dict] = {}
    for fold in sorted(set().union(*with_scores.values())):
        try:
            metas[fold] = assert_model_matches_partition(vcfg, fold)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            excluded.append({"fold": fold, "dataset": None, "reason": str(exc)})
    per_pairset: dict[str, dict[int, dict]] = {d: {} for d in E1_DATASETS}
    for dataset in E1_DATASETS:
        for fold in with_scores[dataset]:
            if fold not in metas:
                continue
            thousand = dataset == "thousand"
            try:
                per_pairset[dataset][fold] = _variant_pairset(
                    cfg, vcfg, name, fold, dataset, settings, n_boot,
                    seed=fold_boot_seeds[fold] if thousand else joint_seeds[dataset],
                    multiplicities=None if thousand else joint[dataset][fold], model_meta=metas[fold],
                    primary=primary_results[dataset][fold])
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                excluded.append({"fold": fold, "dataset": dataset, "reason": str(exc)})
    if not per_pairset["thousand"]:
        return {"variant": name, "exploratory": True, "folds": {d: [] for d in E1_DATASETS}, "excluded": excluded,
                "analysed": False}

    aggregates: dict[str, dict[str, Any]] = {}
    for dataset in E1_DATASETS:
        folds = sorted(per_pairset[dataset])
        if not folds:
            continue
        aggregates[dataset] = {}
        for comparison in (f"vs_{role}" for role in SYSTEMS):
            items = [per_pairset[dataset][k]["boot"][comparison] for k in folds]
            agg = aggregate_repetitions(items, float(settings["ci_level"]), mode=_boot_analysis_of(dataset))
            agg.meta.update(folds=folds, exploratory=True, comparison=comparison)
            aggregates[dataset][comparison] = agg

    stability: dict[str, Any] = {}
    for dataset in E1_DATASETS:
        folds = sorted(per_pairset[dataset])
        for pol in ("reject", "omit"):
            for metric in (*metrics, AUC_METRIC):
                values = [_metric_value(per_pairset[dataset][k]["evaluation"], pol, metric) for k in folds]
                if values:
                    stability.setdefault(dataset, {}).setdefault(pol, {})[metric] = {**summarize(values),
                                                                                      "values": values}
        rates = [per_pairset[dataset][k]["failure"]["rate"] for k in folds]
        if rates:
            stability.setdefault(dataset, {})["failure_to_extract_rate"] = {
                **summarize([np.nan if r is None else r for r in rates]), "values": rates}

    cross: dict[str, Any] = {}
    base = per_pairset["thousand"]
    for target in ("interval", "lamp"):
        shared = [k for k in sorted(per_pairset[target]) if k in base]
        for metric in (*metrics, AUC_METRIC):
            deltas = [_metric_value(per_pairset[target][k]["evaluation"], policy, metric)
                      - _metric_value(base[k]["evaluation"], policy, metric) for k in shared]
            if deltas:
                cross.setdefault(target, {})[metric] = {**summarize(deltas), "values": deltas, "folds": shared}

    training: dict[str, Any] = {}
    sizes = []
    for fold, meta in sorted(metas.items()):
        model_file = layout.e1_dir(vcfg, fold) / "model.keras"
        size = model_file.stat().st_size if model_file.is_file() else None
        sizes.append(size)
        training[str(fold)] = {
            **_training_entry(meta), "backbone": meta.get("backbone"),
            "pretrained_weights": meta.get("pretrained_weights"), "training_phases": meta.get("training_phases"),
            "exploratory_note": meta.get("exploratory_note"), "model_bytes": size,
        }
    parameters = {t["model_parameters"] for t in training.values() if t.get("model_parameters") is not None}
    folds_done = {d: sorted(per_pairset[d]) for d in E1_DATASETS}
    return {
        "variant": name, "system": name, "exploratory": True, "analysed": True, "note": EXPLORATORY_NOTE,
        "config": common.project_path(vcfg.config_path, cfg), "folds": folds_done, "excluded": excluded,
        "partial": len(folds_done["thousand"]) < len(planned),
        "per_fold": {
            str(fold): {
                dataset: {
                    "pairset": item["pairset"], "n_subjects": item["n_subjects"],
                    "metrics": item["evaluation"]["policies"], "failure_to_extract": item["failure"],
                    "provenance": item["provenance"],
                    "bootstrap": {key: boot.to_dict(include_samples=False) for key, boot in item["boot"].items()},
                }
                for dataset in E1_DATASETS for item in [per_pairset[dataset].get(fold)] if item is not None
            }
            for fold in planned if any(fold in per_pairset[d] for d in E1_DATASETS)
        },
        "aggregates": {dataset: {key: agg.to_dict(include_samples=False) for key, agg in items.items()}
                       for dataset, items in aggregates.items()},
        "stability": stability,
        "cross_sensor_delta": cross,
        "training": training,
        "model": {"parameters": parameters.pop() if len(parameters) == 1 else sorted(parameters) or None,
                  "model_bytes": sizes[0] if len(set(sizes)) == 1 else sizes},
        "latency": _variant_latency(cfg, vcfg, name, folds_done["thousand"], settings),
        "_pairsets": per_pairset,           # uso interno (tabelas e figuras); removido antes do JSON
        "_aggregates": aggregates,
        "_cfg": vcfg,                       # uso interno (ablações); removido antes do JSON
    }


def _exploratory_variants(cfg, settings: dict, available: dict, planned: list[int], n_boot: int,
                          fold_boot_seeds: dict, joint: dict, joint_seeds: dict, results: dict) -> dict:
    """Descobre as variantes e monta a seção exploratória (vazia se não há nenhuma)."""
    out: dict[str, Any] = {"exploratory": True, "note": EXPLORATORY_NOTE, "variants": {}, "not_analysed": {}}
    for name, entry in sorted(discover_variants(cfg).items()):
        if entry["cfg"] is None:
            out["not_analysed"][name] = entry["error"]
            continue
        section = _analyse_variant(cfg, entry["cfg"], name, settings, available, planned, n_boot,
                                   fold_boot_seeds, joint, joint_seeds, results)
        if section is None:
            out["not_analysed"][name] = "sem escores da variante no teste do Thousand de um fold concluído"
            continue
        section["marker"] = entry.get("marker")
        if not section.get("analysed"):
            out["not_analysed"][name] = "; ".join(e["reason"] for e in section["excluded"]) or "nenhum fold conferido"
            continue
        out["variants"][name] = section
    return out


def _public_exploratory(section: dict) -> dict:
    """Cópia da seção exploratória sem os campos internos (para o JSON)."""
    public = {**section, "variants": {name: {k: v for k, v in item.items() if not k.startswith("_")}
                                      for name, item in section["variants"].items()}}
    if "ablations" in section:
        public["ablations"] = _public_ablations(section["ablations"])
    return public


# ----------------------------------------------------------------------------
# Ablações (EXPLORATÓRIAS, um fold): spec_ml_adicoes, seção 5
# ----------------------------------------------------------------------------

def ablation_factor_changes(main_payload: dict, ablation_payload: dict) -> list[str]:
    """Chaves (notação pontuada) da impressão digital do treino que diferem entre o principal e a ablação.

    Compara os ``fingerprint_payload`` gravados nos ``model_meta.json`` dos dois modelos do MESMO fold (o que
    de fato foi treinado), sem a chave ``variant``, que sempre difere.
    """
    from irisauth.models.train import payload_differences

    keys = [line.split(":", 1)[0] for line in payload_differences(main_payload, ablation_payload)]
    return sorted(key for key in keys if key != "variant")


def _ablation_validation_scores(c, fold: int, model_meta: dict, pairs) -> np.ndarray:
    """Escores do cosseno nos pares de validação do fold, a partir dos embeddings do Thousand JÁ gravados.

    Os embeddings têm de ter sido extraídos com o modelo conferido (``model_sha256``); senão ``RuntimeError``.
    """
    from irisauth.models.embed import load_embeddings
    from irisauth.models.scoring import cosine_pair_scores

    path = layout.embeddings_path(c, fold, "thousand")
    ids, emb, meta = load_embeddings(c, fold, "thousand")
    if meta.get("profile") not in (None, c.profile):
        raise common.ProfileMismatchError(f"{path} pertence ao perfil {meta.get('profile')!r}")
    if meta.get("model_sha256") != model_meta.get("model_sha256"):
        raise RuntimeError(f"{path} foi extraído com outro modelo (model_sha256 {str(meta.get('model_sha256'))[:12]}..., "
                           f"modelo conferido {str(model_meta.get('model_sha256'))[:12]}...); refaça a etapa embed")
    return cosine_pair_scores(emb, ids, pairs)


def _ablation_validation(cfg, vcfg, name: str, fold: int, settings: dict, n_boot: int, seed: int,
                         main_meta: dict, ablation_meta: dict) -> dict:
    """Validação do fold: métricas dos dois modelos e diferença pareada ablação − A (bootstrap de indivíduos)."""
    from irisauth.metrics.bootstrap import paired_bootstrap

    pairset = layout.thousand_pairset_name("val", fold)
    try:
        pairs = layout.load_pairs(cfg, pairset)
        score_a = _ablation_validation_scores(cfg, fold, main_meta, pairs)
        score_v = _ablation_validation_scores(vcfg, fold, ablation_meta, pairs)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        return {"available": False, "pairset": pairset, "reason": str(exc)}
    policy = settings["nan_policy"]
    boot = paired_bootstrap(score_v, score_a, pairs.label, pairs.subj_a, pairs.subj_b,
                            metrics=(*common.metric_keys(settings["fmr_targets"]), AUC_METRIC), n_boot=n_boot,
                            seed=seed, ci_level=float(settings["ci_level"]), nan_policy=policy,
                            n_subjects=len(pairs.subjects))
    boot.meta.update(paired=True, difference=f"{name} − {SYSTEM_A}", exploratory=True, ablation=True)
    return {
        "available": True, "pairset": pairset, "n_subjects": int(len(pairs.subjects)),
        "evaluation": {name: _evaluate(score_v, pairs.label, settings["fmr_targets"]),
                       SYSTEM_A: _evaluate(score_a, pairs.label, settings["fmr_targets"])},
        "boot": boot, "note": ABLATION_VALIDATION_NOTE,
    }


_ABLATION_TRAINING_KEYS = ("epochs_run", "epochs_max", "stop_reason", "best_epoch", "first_full_margin_epoch",
                           "margin_at_best_epoch", "selected_during_warmup", "val_eer", "train_seconds",
                           "seconds_per_epoch_train_mean", "n_lr_reductions", "device", "model_parameters")


def _ablations(cfg, exploratory: dict, settings: dict, n_boot: int, fold_boot_seeds: dict, results: dict,
               model_metas: dict) -> dict:
    """Seção das ablações: para cada ablação com o fold 0 analisado na seção de variantes, validação, teste e treino.

    Usa o que a seção de variantes já conferiu (modelo, escores, bootstrap pareado do teste com as MESMAS
    multiplicidades do bootstrap principal do fold) e acrescenta a validação, refeita dos embeddings. A semente do
    bootstrap de validação é a do bootstrap do fold no teste (outro conjunto de indivíduos; descritivo).
    """
    fold = ABLATION_FOLD
    out: dict[str, Any] = {"exploratory": True, "fold": fold, "note": ABLATION_NOTE,
                           "validation_note": ABLATION_VALIDATION_NOTE, "ablations": {}, "not_analysed": {},
                           "warnings": []}
    for name, spec in ABLATIONS.items():
        item = exploratory["variants"].get(name)
        if item is None:
            if name in exploratory["not_analysed"]:
                out["not_analysed"][name] = exploratory["not_analysed"][name]
            continue
        test = item["_pairsets"]["thousand"].get(fold)
        if test is None:
            out["not_analysed"][name] = (f"sem escores conferidos da ablação no teste do Thousand do {fold_label(fold)} "
                                         f"(folds analisados: {item['folds']['thousand']})")
            continue
        if fold not in results["thousand"] or fold not in model_metas:
            out["not_analysed"][name] = f"o tratamento principal não tem o {fold_label(fold)} concluído"
            continue
        from irisauth.models.train import assert_model_matches_partition

        main_meta = model_metas[fold]
        ablation_meta = assert_model_matches_partition(item["_cfg"], fold)
        changes = ablation_factor_changes(main_meta["fingerprint_payload"], ablation_meta["fingerprint_payload"])
        expected = sorted(spec["changes"])
        extra = [key for key in changes if key not in expected]
        if extra or not changes:
            text = (f"ablação {name}: a impressão digital do treino muda {', '.join(changes) or 'nada'} em relação ao "
                    f"principal; o esperado era só {', '.join(expected)} (um fator por vez)")
            out["warnings"].append(text)
            log.warning(text)
        validation = _ablation_validation(cfg, item["_cfg"], name, fold, settings, n_boot, fold_boot_seeds[fold],
                                          main_meta, ablation_meta)
        if not validation["available"]:
            text = f"ablação {name}: validação indisponível ({validation['reason']})"
            out["warnings"].append(text)
            log.warning(text)
        main_training = _training_entry(main_meta)
        limits = (main_training.get("epochs_max"), item["training"][str(fold)].get("epochs_max"))
        if limits[0] != limits[1]:
            # o limite de épocas fica fora da impressão digital; um limite diferente também muda o treino
            text = (f"ablação {name}: limite de épocas {limits[1]} contra {limits[0]} do principal (--epochs): a "
                    "comparação não isola o fator")
            out["warnings"].append(text)
            log.warning(text)
        out["ablations"][name] = {
            "ablation": name, "exploratory": True, "fold": fold, "factor": spec["factor"], "config": item["config"],
            "fingerprint_changes": changes, "expected_changes": expected, "one_factor": not extra and bool(changes),
            "test": {
                "pairset": test["pairset"], "n_subjects": test["n_subjects"],
                "metrics": {name: test["evaluation"]["policies"],
                            SYSTEM_A: results["thousand"][fold].evaluation[SYSTEM_A]["policies"]},
                "difference_vs_cnn": test["boot"][f"vs_{SYSTEM_A}"].to_dict(include_samples=False),
            },
            "validation": ({"available": True, "pairset": validation["pairset"],
                            "n_subjects": validation["n_subjects"], "note": validation["note"],
                            "metrics": {k: v["policies"] for k, v in validation["evaluation"].items()},
                            "difference_vs_cnn": validation["boot"].to_dict(include_samples=False)}
                           if validation["available"] else validation),
            "training": {name: {k: item["training"][str(fold)].get(k) for k in _ABLATION_TRAINING_KEYS},
                         SYSTEM_A: {k: main_training.get(k) for k in _ABLATION_TRAINING_KEYS}},
            "_test": test, "_validation": validation,     # uso interno (CSV e tabelas); removidos antes do JSON
        }
    return out


def _public_ablations(section: dict) -> dict:
    """Cópia da seção de ablações sem os campos internos (para o JSON)."""
    return {**section, "ablations": {name: {k: v for k, v in item.items() if not k.startswith("_")}
                                     for name, item in section["ablations"].items()}}


def ablation_label(name: str) -> str:
    """Rótulo de uma ablação em tabelas."""
    return f"Ablação {name} (exploratória)"


def _ablation_sets(item: dict) -> list[tuple[str, str, dict, Any]]:
    """``(chave, rótulo, {sistema: avaliação}, bootstrap ablação − A)`` de validação e teste (só os disponíveis)."""
    out = []
    validation = item["_validation"]
    if validation["available"]:
        out.append(("val", "Validação", validation["evaluation"], validation["boot"]))
    test = item["_test"]
    out.append(("test", "Teste", {item["ablation"]: test["evaluation"], SYSTEM_A: None},
                test["boot"][f"vs_{SYSTEM_A}"]))
    return out


def _write_ablation_csv(out_dir: Path, ablations: dict, results: dict, policy: str, metrics: list[str]) -> None:
    rows = []
    fold = ablations["fold"]
    for name, item in ablations["ablations"].items():
        for key, _, evaluations, boot in _ablation_sets(item):
            if evaluations.get(SYSTEM_A) is None:
                evaluations = {**evaluations, SYSTEM_A: results["thousand"][fold].evaluation[SYSTEM_A]}
            for system, ev in evaluations.items():
                for pol in ("reject", "omit"):
                    for metric in (*metrics, AUC_METRIC):
                        rows.append({"exploratory": True, "ablation": name, "fold": fold, "set": key,
                                     "system": system, "nan_policy": pol, "metric": metric,
                                     "value": _metric_value(ev, pol, metric), "ci_low": None, "ci_high": None,
                                     "bootstrap_seed": None})
            for metric, est in boot.diff.items():
                rows.append({"exploratory": True, "ablation": name, "fold": fold, "set": key,
                             "system": f"{name} − {SYSTEM_A}", "nan_policy": policy, "metric": metric,
                             "value": est.estimate, "ci_low": est.ci_low, "ci_high": est.ci_high,
                             "bootstrap_seed": boot.meta.get("seed")})
    common.write_csv(out_dir / "csv" / "exploratorio_ablacoes.csv", rows)


def _ablation_tables(ablations: dict, results: dict, settings: dict) -> list[dict]:
    """Tabelas EXPLORATÓRIAS das ablações (``exploratory: True`` e ``ablation: True``)."""
    if not ablations["ablations"]:
        return []
    policy = settings["nan_policy"]
    metrics = common.metric_keys(settings["fmr_targets"])
    level = fmt_num(100 * float(settings["ci_level"]), 0)
    fold = ablations["fold"]
    main_eval = {"test": results["thousand"][fold].evaluation[SYSTEM_A]}
    for item in ablations["ablations"].values():
        if item["_validation"]["available"]:
            main_eval.setdefault("val", item["_validation"]["evaluation"][SYSTEM_A])

    def values(ev: dict) -> list[str]:
        return [*[fmt_pct(_metric_value(ev, policy, m)) for m in metrics], fmt_num(_metric_value(ev, policy, AUC_METRIC), 4)]

    rows = []
    for key, label in (("val", "Validação"), ("test", "Teste")):
        if key not in main_eval:
            continue
        rows.append([SYSTEM_LABELS[SYSTEM_A] + " (principal)", label, *values(main_eval[key])])
        for name, item in ablations["ablations"].items():
            for set_key, _, evaluations, _ in _ablation_sets(item):
                if set_key == key:
                    rows.append([ablation_label(name), label, *values(evaluations[name])])
    tables = [{
        "name": "tab_e1_exploratorio_ablacoes_desempenho", "exploratory": True, "ablation": True,
        "caption": f"E1 (EXPLORATÓRIO, ablações): desempenho no {fold_label(fold)} (validação e teste do Thousand; "
                   f"política '{policy}'). Taxas em %; AUC em fração.",
        "headers": ["Modelo", "Conjunto", *[f"{rate_label(m)} (%)" for m in metrics], "AUC"],
        "rows": rows, "align": ["l", "l", *["r"] * (len(metrics) + 1)],
        "note": ABLATION_NOTE + " " + ABLATION_VALIDATION_NOTE + " " + E1_FAR_FRR_NOTE,
    }]
    rows = []
    for name, item in ablations["ablations"].items():
        for _, label, _, boot in _ablation_sets(item):
            rows.append([ablation_label(name), item["factor"], label,
                         *[_diff_text(boot.diff.get(m), m) for m in (*metrics, AUC_METRIC)]])
    tables.append({
        "name": "tab_e1_exploratorio_ablacoes_diferencas", "exploratory": True, "ablation": True,
        "caption": f"E1 (EXPLORATÓRIO, ablações): diferença pareada ablação − A (principal) no {fold_label(fold)}, com IC "
                   f"de {level}% (bootstrap pareado por indivíduos). Taxas em pontos percentuais; AUC em fração.",
        "headers": ["Ablação", "Fator mudado", "Conjunto", *[f"Δ {rate_label(m)} (p.p.)" for m in metrics], "Δ AUC"],
        "rows": rows, "align": ["l", "l", "l", *["r"] * (len(metrics) + 1)],
        "note": ABLATION_NOTE + " Taxas de erro: positivo = a ablação piora (o fator retirado ajudava); AUC: negativo "
                "= a ablação piora. No teste, as multiplicidades de indivíduos são as do bootstrap principal do fold. "
                + ABLATION_VALIDATION_NOTE,
    })
    rows = []
    first = next(iter(ablations["ablations"].values()))

    def training_row(label: str, factor: str, t: dict, changes: str) -> list[str]:
        minutes = None if t.get("train_seconds") is None else t["train_seconds"] / 60.0
        return [label, factor, f"{fmt_int(t.get('epochs_run'))} de {fmt_int(t.get('epochs_max'))}",
                fmt_int(t.get("best_epoch")), fmt_int(t.get("first_full_margin_epoch")), fmt_pct(t.get("val_eer")),
                fmt_num(minutes, 1), _device_label(t["device"]) if t.get("device") else common.MISSING, changes]

    rows.append(training_row(SYSTEM_LABELS[SYSTEM_A] + " (principal)", "nenhum", first["training"][SYSTEM_A], "—"))
    for name, item in ablations["ablations"].items():
        changes = ", ".join(item["fingerprint_changes"]) + ("" if item["one_factor"] else " (ATENÇÃO: não é um fator só)")
        rows.append(training_row(ablation_label(name), item["factor"], item["training"][name], changes))
    tables.append({
        "name": "tab_e1_exploratorio_ablacoes_treino", "exploratory": True, "ablation": True,
        "caption": f"E1 (EXPLORATÓRIO, ablações): treino no {fold_label(fold)}: épocas executadas, época escolhida "
                   "(épocas até a seleção), primeira época de margem cheia, EER de validação do modelo escolhido e tempo.",
        "headers": ["Modelo", "Fator mudado", "Épocas", "Época escolhida", "1ª época de margem cheia",
                    "EER de validação (%)", "Tempo de treino (min)", "Dispositivo", "O que muda na impressão digital"],
        "rows": rows, "align": ["l", "l", "r", "r", "r", "r", "r", "l", "l"],
        "note": ABLATION_NOTE + " Seleção do modelo pelas mesmas regras do principal (época de margem cheia com a menor "
                "EER de validação); o tempo depende do dispositivo e da carga da máquina.",
    })
    return tables


def _ablation_report_lines(summary: dict) -> list[str]:
    """Abertura da subseção de ablações do relatório."""
    section = summary["exploratory"]["ablations"]
    lines = [f"### Ablações (exploratórias, {fold_label(section['fold'])}, um fator por vez)", "",
             f"> **{section['note']}**", "", f"- {section['validation_note']}"]
    for name, item in section["ablations"].items():
        lines.append(f"- `{name}` ({item['config']}): {item['factor']}; muda na impressão digital do treino: "
                     f"{', '.join(item['fingerprint_changes']) or 'nada'}"
                     + ("." if item["one_factor"] else " (**ATENÇÃO: não é um fator só**)."))
    for name, reason in section["not_analysed"].items():
        lines.append(f"- `{name}`: fora da análise de ablações ({reason}).")
    for text in section["warnings"]:
        lines.append(f"- Aviso: {text}.")
    return lines + [""]


# ----------------------------------------------------------------------------
# Não inferioridade
# ----------------------------------------------------------------------------

def decision_rule_text(settings: dict, n_boot: int) -> str:
    """Enunciado explícito da regra de decisão (gravado no resumo e no relatório)."""
    level = 100 * float(settings["ci_level"])
    alpha = 100 * (1 - float(settings["ci_level"])) / 2
    mode = settings["aggregate_mode"]
    how = (
        "estratificado por fold: os indivíduos de teste são reamostrados dentro de cada fold, com sementes de "
        "bootstrap distintas por fold"
        if mode == "independent" else
        "reamostrando os indivíduos uma única vez na união dos blocos de teste dos folds (cada indivíduo avaliado "
        "pelo modelo do fold em que é teste)"
    )
    return (
        f"H0: EER(A) − EER(B) ≥ δ; H1: EER(A) − EER(B) < δ, com δ = {fmt_num(settings['delta_eer_pp'], 2)} ponto(s) "
        f"percentual(is). Em cada fold k calcula-se d_k = EER(A) − EER(B) no bloco de teste do fold no "
        f"CASIA-Iris-Thousand (indivíduos não vistos no treino nem na validação), com a política "
        f"'{settings['nan_policy']}' para comparações impossíveis. A estatística da decisão principal é a média D das "
        f"d_k dos folds concluídos. O IC de {fmt_num(level, 0)}% de D é o intervalo percentil de {fmt_int(n_boot)} "
        f"réplicas de bootstrap pareado por indivíduos, {how}; em cada réplica as mesmas multiplicidades de "
        f"indivíduos valem para os dois sistemas. Rejeita-se H0 (A é não inferior a B) se o limite superior do IC "
        f"ficar abaixo de δ. Por ser um IC bilateral, o teste unilateral tem nível de significância de "
        f"{fmt_num(alpha, 1)}%."
    )


def _decision(estimate, settings: dict) -> dict:
    from irisauth.metrics.bootstrap import noninferiority_from_estimate

    out = noninferiority_from_estimate(estimate, float(settings["delta_eer_pp"]))
    out.update(
        estimate_pp=None if out["estimate"] is None else 100 * out["estimate"],
        ci_low_pp=None if out["ci_low"] is None else 100 * out["ci_low"],
        ci_high_pp=100 * out["ci_high"],
        n_boot=estimate.n_boot, n_valid=estimate.n_valid,
    )
    out["verdict"] = verdict_label(out)
    return out


def verdict_label(decision: dict) -> str:
    """Rótulo do veredito a partir dos indicadores de ``noninferiority_decision`` (não muda a decisão).

    IC não calculável: ``inconclusivo``; limite superior < δ: ``não inferior``; limite inferior > δ (indicador
    ``inferior``: o IC inteiro acima da margem): ``A inferior a B por mais que δ``; senão ``não demonstrada``.
    """
    ci_high = decision.get("ci_high")
    if ci_high is None or not np.isfinite(ci_high):
        return INCONCLUSIVE_VERDICT
    if decision.get("non_inferior"):
        return NON_INFERIOR_VERDICT
    if decision.get("inferior"):
        return INFERIOR_VERDICT
    return NOT_SHOWN_VERDICT


def _scoped_verdict(decision: dict, analysis: str) -> str:
    """Veredito para tabelas e texto: na análise dos pares em comum, com o escopo explícito."""
    verdict = decision["verdict"]
    if analysis == "common" and verdict == INFERIOR_VERDICT:
        return f"{verdict} ({COMMON_PAIRS_SCOPE})"
    return verdict


# ----------------------------------------------------------------------------
# Latência
# ----------------------------------------------------------------------------

def _latency_analysis(cfg, folds: list[int], settings: dict) -> dict:
    """Latência por verificação: estatística descritiva e Wilcoxon pareado (A x B)."""
    from irisauth.experiments.e1_latency import load_latency
    from irisauth.experiments.e1_run import latency_file
    from irisauth.metrics.stats import describe_latency, wilcoxon_paired

    lat = settings["latency"]
    system_a = layout.system_a_name(cfg)
    per_fold: dict[int, dict] = {}
    rows: list[dict] = []
    cpus = None
    for fold in folds:
        pairset = layout.thousand_pairset_name("test", fold)
        path_b = latency_file(cfg, fold, SYSTEM_B, pairset)
        if not path_b.is_file():
            continue
        b = load_latency(path_b)
        entry: dict[str, Any] = {SYSTEM_B: b}
        for device in lat["devices"]:
            path_a = latency_file(cfg, fold, system_a, pairset, device)
            if not path_a.is_file():
                continue
            a = load_latency(path_a)
            if a["meta"].get("profile") not in (None, cfg.profile):
                raise common.ProfileMismatchError(f"{path_a} pertence a outro perfil")
            if [str(x) for x in a["probe_ids"]] != [str(x) for x in b["probe_ids"]] or \
                    [str(x) for x in a["enrolled_ids"]] != [str(x) for x in b["enrolled_ids"]]:
                raise RuntimeError(
                    f"as medições de latência dos sistemas A ({device}) e B do fold {fold} não usam as mesmas "
                    "verificações; refaça a etapa latency"
                )
            entry[f"{SYSTEM_A}_{device}"] = a
            cpus = a["meta"].get("cpu_count") or cpus
        if len(entry) < 2:
            continue
        per_fold[fold] = entry
        n = len(b["total_ms"])
        for k in range(n):
            row = {"fold": fold, "k": k, "probe_id": str(b["probe_ids"][k]), "enrolled_id": str(b["enrolled_ids"][k])}
            for key, data in entry.items():
                row[f"{key}_total_ms"] = float(data["total_ms"][k])
            row["openiris_probe_ok"] = bool(b["probe_ok"][k])
            row["openiris_enrolled_ok"] = bool(b["enrolled_ok"][k])
            rows.append(row)
    out: dict[str, Any] = {
        "available": bool(per_fold), "folds": sorted(per_fold), "rows": rows,
        "definition": "latência de uma verificação = pré-processamento + extração do template da sonda + comparação "
                      "com um template cadastrado; imagem já decodificada em memória; aquecimento excluído",
        "primary_device_system_a": lat["primary_device"],
        "descriptive": [], "wilcoxon": [], "warnings": [],
    }
    if not per_fold:
        return out
    keys = [f"{SYSTEM_A}_{d}" for d in lat["devices"]] + [SYSTEM_B]

    def device_of(key: str, data: dict) -> str:
        device = data["meta"].get("device")
        return device.get("device", "?") if isinstance(device, dict) else "cpu"

    def pooled(key: str) -> tuple[np.ndarray, np.ndarray]:
        total, complete = [], []
        for fold in sorted(per_fold):
            if key in per_fold[fold]:
                data = per_fold[fold][key]
                b = per_fold[fold][SYSTEM_B]
                total.append(np.asarray(data["total_ms"], dtype=np.float64))
                complete.append(np.asarray(b["probe_ok"], dtype=bool) & np.asarray(b["enrolled_ok"], dtype=bool))
            else:
                n = len(per_fold[fold][SYSTEM_B]["total_ms"])
                total.append(np.full(n, np.nan))
                complete.append(np.zeros(n, dtype=bool))
        return np.concatenate(total), np.concatenate(complete)

    for key in keys:
        scopes: list[tuple[str, np.ndarray, np.ndarray, str]] = []
        devices = set()
        for fold in sorted(per_fold):
            if key not in per_fold[fold]:
                continue
            data = per_fold[fold][key]
            b = per_fold[fold][SYSTEM_B]
            devices.add(device_of(key, data))
            complete = np.asarray(b["probe_ok"], dtype=bool) & np.asarray(b["enrolled_ok"], dtype=bool)
            scopes.append((layout.rep_tag(fold), np.asarray(data["total_ms"], dtype=np.float64), complete,
                           device_of(key, data)))
            load = data["meta"].get("load_average_before")
            cpu_count = data["meta"].get("cpu_count") or cpus
            fraction = float(data["meta"].get("max_load_fraction", lat["max_load_fraction"]))
            if load and cpu_count and load[0] > fraction * cpu_count:
                out["warnings"].append(
                    f"{fold_label(fold)} (índice {fold}), {key}: medição feita com a máquina ocupada (carga {load[0]} "
                    f"para {cpu_count} CPUs); não reporte esta latência"
                )
        if not scopes:
            continue
        total, complete = pooled(key)
        scopes.append(("pooled", total, complete, "/".join(sorted(devices))))
        for scope, values, complete, device in scopes:
            out["descriptive"].append({
                "scope": scope, "system": key, "device": device,
                "subset": "todas", **describe_latency(values),
            })
            out["descriptive"].append({
                "scope": scope, "system": key, "device": device,
                "subset": "completas_em_B", **describe_latency(values[complete]),
            })
    for device in lat["devices"]:
        key = f"{SYSTEM_A}_{device}"
        scopes = []
        actual = set()
        for fold in sorted(per_fold):
            if key in per_fold[fold]:
                b = per_fold[fold][SYSTEM_B]
                actual.add(device_of(key, per_fold[fold][key]))
                complete = np.asarray(b["probe_ok"], dtype=bool) & np.asarray(b["enrolled_ok"], dtype=bool)
                scopes.append((layout.rep_tag(fold), np.asarray(per_fold[fold][key]["total_ms"], dtype=np.float64),
                               np.asarray(b["total_ms"], dtype=np.float64), complete))
        if not scopes:
            continue
        a_all, complete_all = pooled(key)
        b_all, _ = pooled(SYSTEM_B)
        scopes.append(("pooled", a_all, b_all, complete_all))
        for scope, a, b, complete in scopes:
            for subset, mask in (("todas", np.ones_like(complete)), ("completas_em_B", complete)):
                if not mask.any() or not np.any(np.isfinite(a[mask]) & np.isfinite(b[mask])):
                    continue
                test = wilcoxon_paired(a[mask], b[mask], alternative="two-sided")
                out["wilcoxon"].append({
                    "scope": scope, "comparison": f"{key} x {SYSTEM_B}", "device_a": device,
                    "device_a_actual": "/".join(sorted(actual)),
                    "primary": bool(device == lat["primary_device"] and scope == "pooled" and subset == "todas"),
                    "subset": subset, **test,
                })
    out["per_fold_meta"] = {
        str(fold): {key: {"device": device_of(key, data), "load_average_before": data["meta"].get("load_average_before"),
                          "load_average_after": data["meta"].get("load_average_after"),
                          "warmup": data["meta"].get("warmup"),
                          "cpu_count": data["meta"].get("cpu_count") or cpus,
                          "max_load_fraction": data["meta"].get("max_load_fraction", lat["max_load_fraction"]),
                          "created": data["meta"].get("created_at") or data["meta"].get("created_utc"),
                          # threads do onnxruntime pedidas pelo open-iris (0 = padrão da biblioteca); só no texto
                          **({"ort_threads": data["meta"]["ort_threads_requested"]}
                             if data["meta"].get("ort_threads_requested") is not None else {})}
                    for key, data in entry.items()}
        for fold, entry in per_fold.items()
    }
    return out


# ----------------------------------------------------------------------------
# Figuras próprias da análise
# ----------------------------------------------------------------------------

_RC = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.6,
    "grid.color": "#d9d9d9", "grid.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
}


def _figure(figsize: tuple[float, float]):
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with matplotlib.rc_context(_RC):
        fig = Figure(figsize=figsize, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots(1, 1)
    return fig, ax


def _plot_noninferiority(entries: list[dict], delta_pp: float, path: Path, title: str | None,
                         ci_level: float = 0.95) -> list[Path]:
    """Intervalos da diferença de EER (A − B), por fold e agregados, com a margem δ."""
    import matplotlib

    from irisauth.metrics.plots import save_figure

    entries = [e for e in entries if e["estimate_pp"] is not None and np.isfinite(e["ci_high_pp"])]
    if not entries:
        return []
    fig, ax = _figure((7.2, 1.5 + 0.42 * len(entries)))
    with matplotlib.rc_context(_RC):
        ys = np.arange(len(entries))[::-1]
        for y, entry in zip(ys, entries):
            aggregate = entry["kind"] != "fold"
            est, lo, hi = entry["estimate_pp"], entry["ci_low_pp"], entry["ci_high_pp"]
            ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="D" if aggregate else "o",
                        color="#111111" if aggregate else "#1c5cab", markersize=6 if aggregate else 5,
                        markerfacecolor="#111111" if entry.get("primary") else "white",
                        capsize=3, linewidth=1.4 if aggregate else 1.0, zorder=3)
        ax.axvline(0.0, color="#6b6b6b", linewidth=0.8, linestyle="-", zorder=1)
        ax.axvline(delta_pp, color="#111111", linewidth=1.0, linestyle="--", zorder=2,
                   label=f"margem δ = {fmt_num(delta_pp, 2)} p.p.")
        ax.set_yticks(ys, [e["label"] for e in entries])
        ax.set_ylim(-0.7, len(entries) - 0.3)
        ax.set_xlabel(f"EER(A) − EER(B) em pontos percentuais (IC de {fmt_num(100 * ci_level, 0)}%)")
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
        from matplotlib.ticker import FuncFormatter

        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ",")))
        if title:
            ax.set_title(title)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", frameon=False)
    return save_figure(fig, path)


def _plot_latency(series: dict[str, np.ndarray], path: Path, title: str | None) -> list[Path]:
    """Distribuição da latência por verificação de cada sistema (escala logarítmica)."""
    import matplotlib

    from irisauth.metrics.plots import save_figure

    series = {k: v[np.isfinite(v) & (v > 0)] for k, v in series.items()}
    series = {k: v for k, v in series.items() if v.size}
    if not series:
        return []
    fig, ax = _figure((6.4, 1.4 + 0.6 * len(series)))
    with matplotlib.rc_context(_RC):
        labels = list(series)
        ax.boxplot([series[k] for k in labels], orientation="horizontal", whis=(5, 95), showfliers=False,
                   medianprops={"color": "#111111", "linewidth": 1.4},
                   boxprops={"color": "#1c5cab"}, whiskerprops={"color": "#1c5cab"}, capprops={"color": "#1c5cab"})
        ax.set_yticks(np.arange(1, len(labels) + 1), labels)
        ax.set_xscale("log")
        ax.set_xlabel("Latência por verificação (ms, escala logarítmica)\ncaixa: quartis e mediana; hastes: percentis 5 e 95")
        from matplotlib.ticker import FuncFormatter

        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt_int(v) if v >= 1 else f"{v:g}".replace(".", ",")))
        ax.invert_yaxis()
        ax.grid(True, axis="x", which="both")
        ax.set_axisbelow(True)
        if title:
            ax.set_title(title)
    return save_figure(fig, path)


# ----------------------------------------------------------------------------
# Leituras em texto que qualificam a decisão (não mudam nenhum número nem a decisão)
# ----------------------------------------------------------------------------

def _fmr_text(target: float) -> str:
    return fmt_num(100 * float(target), 3).rstrip("0").rstrip(",")


def impossible_comparison_share(evaluation: dict, policy: str) -> dict:
    """Quanto da FNMR no ponto de EER de um sistema vem de comparações impossíveis (genuínos sem escore).

    Usa o ponto de operação real mais próximo do cruzamento (``fnmr_at_threshold`` de ``eer_details``). Com
    'reject' um genuíno sem escore é rejeitado em qualquer limiar, de modo que a fração de genuínos sem
    comparação é um piso da FNMR; com 'omit' ele sai do denominador e a parcela é zero. ``score_error_fnmr`` é
    o resto da FNMR (genuínos COM escore abaixo do limiar). Frações em [0, 1]; descritivo.
    """
    block = evaluation["policies"][policy]
    rate = evaluation["n_nan_genuine"] / max(int(evaluation["n_genuine"]), 1)
    fnmr = block.get("fnmr_at_threshold")
    fmr = block.get("fmr_at_threshold")
    impossible = rate if policy == "reject" else 0.0
    finite = fnmr is not None and np.isfinite(fnmr)
    return {
        "nan_policy": policy, "rate_genuine_not_compared": rate, "eer": block.get("eer"),
        "fnmr_at_eer_threshold": fnmr, "fmr_at_eer_threshold": fmr, "impossible_fnmr": impossible,
        "score_error_fnmr": float(fnmr - impossible) if finite else None,
        "share_of_fnmr": float(impossible / fnmr) if finite and fnmr > 0 else None,
    }


def _range_summary(values) -> dict:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return {"n": 0, "min": None, "max": None, "mean": None}
    return {"n": len(vals), "min": min(vals), "max": max(vals), "mean": float(np.mean(vals))}


def _impossible_comparisons(results: dict, planned: list[int], policy: str) -> dict:
    """Parcela da FNMR no ponto de EER que vem de comparações impossíveis, por fold, no teste do Thousand."""
    per_fold: dict[str, dict] = {}
    any_nan = False
    for k in planned:
        res = results["thousand"].get(k)
        if res is None:
            continue
        per_fold[str(k)] = {system: impossible_comparison_share(res.evaluation[system], policy) for system in SYSTEMS}
        any_nan = any_nan or any(res.evaluation[s]["n_nan_genuine"] + res.evaluation[s]["n_nan_impostor"] > 0
                                 for s in SYSTEMS)
    summary = {}
    for system in SYSTEMS:
        items = [entry[system] for entry in per_fold.values()]
        summary[system] = {key: _range_summary([i[key] for i in items])
                           for key in ("rate_genuine_not_compared", "share_of_fnmr", "score_error_fnmr",
                                       "fmr_at_eer_threshold", "fnmr_at_eer_threshold")}
    return {
        "nan_policy": policy, "any": any_nan, "per_fold": per_fold, "summary": summary,
        "definition": "parcela da FNMR no ponto de operação do EER (o mais próximo do cruzamento) que vem de pares "
                      "genuínos sem comparação (rejeitados em qualquer limiar com 'reject'); o resto são erros de "
                      "escore. Descritivo; não entra na decisão",
    }


def decision_readings(hyp: dict, policy: str) -> dict:
    """Frases que qualificam a decisão principal (gravadas no resumo e escritas junto da decisão no relatório).

    ``superiority``: quanto da FNMR de B no ponto de EER vem de comparações impossíveis e o que isso significa
    para a não inferioridade/superioridade de A; ``common_pairs``: a sensibilidade dos pares em comum, com o
    veredito e o aviso quando ela leva a decisão diferente da principal; ``conclusion_suffix``: a frase curta
    acrescentada à conclusão. Nenhuma muda a decisão (regra pré-registrada, política principal mantida).
    """
    out: dict[str, Any] = {"superiority": None, "common_pairs": None, "conclusion_suffix": "",
                           "common_pairs_agrees": None}
    primary = hyp["primary"]["decision"]
    imp = hyp.get("impossible_comparisons") or {}
    summ = (imp.get("summary") or {}).get(SYSTEM_B) or {}
    share = summ.get("share_of_fnmr") or {}
    common_entry = hyp["sensitivity"].get("common_pairs")
    if policy == "reject" and share.get("n") and (summ["rate_genuine_not_compared"]["max"] or 0) > 0:
        residual = summ["score_error_fnmr"]
        text = (
            f"Leitura da decisão: com a política '{policy}', {_pct_range([share['min'], share['max']], 1)}% da FNMR "
            f"de B no ponto de EER (média {fmt_pct(share['mean'], 1)}%) vem de comparações impossíveis (pares "
            "genuínos em que B não extraiu template, rejeitados em qualquer limiar); os erros de escore de B nesse "
            f"ponto somam {_pct_range([residual['min'], residual['max']])} p.p. por fold, e a FMR de B nesse ponto é "
            f"de {_pct_range([summ['fmr_at_eer_threshold']['min'], summ['fmr_at_eer_threshold']['max']], 1)}%."
        )
        if primary.get("non_inferior"):
            what = "A superioridade" if primary.get("superior") else "A não inferioridade"
            how = "sobretudo" if share["mean"] >= 0.5 else "em parte"
            text += (
                f" {what} de A nesta leitura é, portanto, {how} efeito da falha de extração de B: vale para um "
                "sistema de captura única e não mostra, por si só, que A compara melhor"
                + ("; a comparação nos mesmos pares é a sensibilidade dos pares em comum, a seguir."
                   if common_entry is not None else ".")
            )
        out["superiority"] = text
    if common_entry is not None and common_entry["decision"]["verdict"] == INCONCLUSIVE_VERDICT:
        out["common_pairs"] = ("Sensibilidade dos pares em comum (A e B só nos pares que os dois conseguem comparar): "
                               "inconclusiva, o IC não pôde ser calculado (pares em comum insuficientes).")
        out["conclusion_suffix"] = " A sensibilidade dos pares em comum é inconclusiva."
    elif common_entry is not None:
        d = common_entry["decision"]
        same = bool(d["non_inferior"]) == bool(primary["non_inferior"])
        out["common_pairs_agrees"] = same
        per = [e["common_pairs"] for e in hyp["per_fold"] if "common_pairs" in e]
        gen = [1 - p["n_genuine_used"] / p["n_genuine"] for p in per if p.get("n_genuine")]
        imp_ = [1 - p["n_impostor_used"] / p["n_impostor"] for p in per if p.get("n_impostor")]
        verdict = _scoped_verdict(d, "common")
        text = (
            "Sensibilidade dos pares em comum" + ("" if same else " (ADVERSA)") + ": A e B avaliados só nos pares "
            "que os dois conseguem comparar"
            + (f" (descarta {_pct_range(gen, 1)}% dos genuínos e {_pct_range(imp_, 1)}% dos impostores por fold)"
               if gen and imp_ else "")
            + f": EER A = {fmt_pct(common_entry['eer_a_mean'])}% e EER B = {fmt_pct(common_entry['eer_b_mean'])}% "
            f"(média dos folds); A − B = {_pp_ci(d)}: {verdict}."
        )
        if not same:
            text += (" Esta leitura leva a uma decisão DIFERENTE da principal; a política de NaN confirmatória é "
                     "decisão de protocolo (protocolo, seção 15, item 3) e não é trocada com base nos resultados.")
            out["conclusion_suffix"] = (f" A sensibilidade dos pares em comum leva a decisão DIFERENTE "
                                        f"(A − B = {_pp_ci(d)}): {verdict}.")
        else:
            out["conclusion_suffix"] = " A sensibilidade dos pares em comum leva à mesma decisão."
        out["common_pairs"] = text
    return out


def _policy_dependence(hyp: dict, stability: dict, policy: str, metrics: list[str]) -> dict | None:
    """Dados das ressalvas da política de NaN (:func:`mandatory_caveats`); ``None`` sem comparações impossíveis."""
    imp = hyp.get("impossible_comparisons") or {}
    if not imp.get("any"):
        return None
    keys = ("estimate_pp", "ci_low_pp", "ci_high_pp", "non_inferior", "superior", "inferior", "verdict")
    primary = hyp["primary"]["decision"]
    common_entry = hyp["sensitivity"].get("common_pairs")
    per = [e["common_pairs"]["decision"] for e in hyp["per_fold"] if "common_pairs" in e]
    dep: dict[str, Any] = {
        "policy": policy, "primary": {k: primary.get(k) for k in keys},
        "common": None if common_entry is None else {k: common_entry["decision"].get(k) for k in keys},
        "n_folds": len(hyp["per_fold"]), "n_folds_non_inferior": hyp["n_folds_non_inferior"],
        "n_folds_common_non_inferior": sum(1 for d in per if d["non_inferior"]),
        "n_folds_common_inferior": sum(1 for d in per if d["inferior"]),
        "floors": [],
    }
    if policy != "reject":
        return dep
    targets = sorted((float(m.split("=", 1)[1]), m) for m in metrics if m.startswith("fnmr@fmr="))[::-1]
    for system in SYSTEMS:
        rate = (imp["summary"].get(system) or {}).get("rate_genuine_not_compared") or {}
        block = stability.get("thousand", {}).get(system)
        if not rate.get("n") or not (rate["mean"] or 0) > 0 or not block:
            continue
        other = SYSTEM_A if system == SYSTEM_B else SYSTEM_B
        other_block = stability["thousand"].get(other) or {}
        floor = {
            "system": system, "system_short": SYSTEM_SHORT[system].split(" ")[0],
            "rate_genuine_not_compared": rate["mean"], "eer": block[policy]["eer"]["mean"],
            "fnmr_at_fmr": [(t, block[policy][m]["mean"]) for t, m in targets],
            "auc": block[policy].get(AUC_METRIC, {}).get("mean"), "auc_omit": block["omit"].get(AUC_METRIC, {}).get("mean"),
            "other_short": SYSTEM_SHORT[other].split(" ")[0], "other_eer": None, "other_fnmr_at_lowest_fmr": None,
            "lowest_fmr": targets[-1][0] if targets else None,
        }
        if targets and other_block:
            floor["other_eer"] = other_block[policy]["eer"]["mean"]
            floor["other_fnmr_at_lowest_fmr"] = other_block[policy][targets[-1][1]]["mean"]
        dep["floors"].append(floor)
    return dep


def cross_sensor_readings(results: dict, planned: list[int], policy: str) -> dict:
    """Leitura da degradação entre sensores (QP5.1): distribuição dos escores, FMR no limiar do Thousand e a
    parcela da FNMR que vem de comparações impossíveis em cada sensor. Descritivo; usa só os escores já lidos."""
    data: dict[str, dict] = {}
    texts: list[str] = []
    for system in SYSTEMS:
        short = SYSTEM_SHORT[system].split(" ")[0]
        for target in ("interval", "lamp"):
            folds = [k for k in planned if k in results["thousand"] and k in results[target]]
            if not folds:
                continue
            base = [results["thousand"][k].distribution.get(system, {}) for k in folds]
            tgt = [results[target][k].distribution.get(system, {}) for k in folds]
            at = [t.get("at_thousand_eer_threshold") for t in tgt]
            share_t = [impossible_comparison_share(results[target][k].evaluation[system], policy) for k in folds]
            share_b = [impossible_comparison_share(results["thousand"][k].evaluation[system], policy) for k in folds]
            entry = {
                "folds": folds,
                "impostor_mean": {"thousand": _range_summary([b.get("impostor_mean") for b in base]),
                                  target: _range_summary([t.get("impostor_mean") for t in tgt])},
                "genuine_mean": {"thousand": _range_summary([b.get("genuine_mean") for b in base]),
                                 target: _range_summary([t.get("genuine_mean") for t in tgt])},
                "dprime": {"thousand": _range_summary([b.get("dprime") for b in base]),
                           target: _range_summary([t.get("dprime") for t in tgt])},
                "fmr_at_thousand_eer_threshold": _range_summary([a["fmr"] if a else None for a in at]),
                "fnmr_at_thousand_eer_threshold": _range_summary([a["fnmr"] if a else None for a in at]),
                "eer": {"thousand": _range_summary([s["eer"] for s in share_b]),
                        target: _range_summary([s["eer"] for s in share_t])},
                "rate_genuine_not_compared": _range_summary([s["rate_genuine_not_compared"] for s in share_t]),
                "share_of_fnmr_impossible": _range_summary([s["share_of_fnmr"] for s in share_t]),
            }
            data.setdefault(system, {})[target] = entry
            label = DATASET_LABELS[target]
            imp, dp = entry["impostor_mean"], entry["dprime"]
            text = (
                f"{short} no {label}: escore médio dos impostores de {fmt_num(imp['thousand']['mean'], 3)} no Thousand "
                f"para {fmt_num(imp[target]['mean'], 3)} (genuínos de {fmt_num(entry['genuine_mean']['thousand']['mean'], 3)} "
                f"para {fmt_num(entry['genuine_mean'][target]['mean'], 3)}); d' de {fmt_num(dp['thousand']['mean'], 2)} "
                f"para {fmt_num(dp[target]['mean'], 2)} (médias dos folds)."
            )
            fmr = entry["fmr_at_thousand_eer_threshold"]
            # O limiar de EER do Thousand de um sistema cuja FNMR lá vem sobretudo de comparações impossíveis é um
            # ponto degenerado (fixado pela falha de extração): a FMR nele fica só no JSON.
            base_share = _range_summary([s["share_of_fnmr"] for s in share_b])
            degenerate = base_share["n"] and base_share["mean"] >= 0.5
            if fmr["n"] and not degenerate:
                text += (
                    f" No limiar de EER do teste do Thousand de cada fold, a FMR no {label} seria de "
                    f"{_pct_range([fmr['min'], fmr['max']], 1)}% (FNMR de "
                    f"{_pct_range([entry['fnmr_at_thousand_eer_threshold']['min'], entry['fnmr_at_thousand_eer_threshold']['max']], 1)}%)"
                    + (": sem recalibração, o limiar do Thousand não se transfere a este sensor."
                       if fmr["max"] > 2 * max(entry["eer"]["thousand"]["max"] or 0, 0.01) else ".")
                )
            rate, share = entry["rate_genuine_not_compared"], entry["share_of_fnmr_impossible"]
            if policy == "reject" and rate["n"] and (rate["max"] or 0) > 0 and share["n"]:
                text += (
                    f" Com '{policy}', {_pct_range([share['min'], share['max']], 1)}% da FNMR de {short} no ponto de "
                    f"EER do {label} vem de comparações impossíveis (genuínos sem comparação: "
                    f"{_pct_range([rate['min'], rate['max']])}%; EER {_pct_range([entry['eer'][target]['min'], entry['eer'][target]['max']])}%)."
                )
                lower = (entry["eer"][target]["mean"] or 0) < (entry["eer"]["thousand"]["mean"] or 0)
                if lower and share["mean"] >= 0.5:
                    text += (f" A degradação NEGATIVA de {short} reflete que {short} falha menos na extração no "
                             f"{label} do que no Thousand, e não mede o comparador (para isso, ver d' e a leitura nos pares em comum).")
            texts.append(text)
    return {"by_system": data, "texts": texts,
            "status": "descritivo (QP5.1): não entra na decisão; limiar de referência = limiar de EER do teste do "
                      "Thousand do mesmo fold, na política principal"}


def _about_ms(value: float) -> str:
    """Valor aproximado de uma latência para o texto: múltiplo de 5 ms acima de 100 ms; senão, 1 casa."""
    return fmt_int(int(5 * round(value / 5.0))) if value >= 100 else fmt_num(value, 1)


def _range_ms(values: list[float]) -> str:
    """``a a b`` em ms, sem casas acima de 100 ms e com 2 casas abaixo (só para o texto)."""
    digits = 0 if min(values) >= 100 else 2
    return f"{fmt_num(min(values), digits)} a {fmt_num(max(values), digits)}"


def latency_condition_text(latency: dict, settings: dict) -> str | None:
    """Como a latência foi medida e o que isso permite afirmar (protocolo, seção 9.5).

    Só texto: lê as cargas gravadas antes e depois de cada medição (``per_fold_meta``), as medianas por fold
    (``descriptive``) e, para a deriva dentro do primeiro fold, as latências de B na ordem de medição
    (``rows``). Nenhum número relatado nas tabelas é recalculado aqui. Redação revista no parecer final de
    18/11/2026, seção 5.2: a carga dos folds seguintes veio da própria medição de B, há deriva dentro do fold e
    repetir a etapa não atende à condição.
    """
    if not latency.get("available"):
        return None
    lat = settings["latency"]
    fraction = float(lat.get("max_load_fraction", 0.5))
    wait = lat.get("idle_wait_s")
    loads, cpus = [], set()
    before_by_fold: dict[int, list[float]] = {}
    b_after: list[float] = []
    b_threads: set[int] = set()
    for fold, entry in (latency.get("per_fold_meta") or {}).items():
        for key, meta in entry.items():
            if meta.get("load_average_before"):
                value = float(meta["load_average_before"][0])
                loads.append(value)
                before_by_fold.setdefault(int(fold), []).append(value)
            if key == SYSTEM_B and meta.get("load_average_after"):
                b_after.append(float(meta["load_average_after"][0]))
            if key == SYSTEM_B and meta.get("ort_threads") is not None:
                b_threads.add(int(meta["ort_threads"]))
            if meta.get("cpu_count"):
                cpus.add(int(meta["cpu_count"]))
    cpu = max(cpus) if cpus else None
    limit = fraction * cpu if cpu else None
    idle = 0.25 * cpu if cpu else None
    folds = sorted(before_by_fold)
    first = folds[0] if folds else None
    first_idle = first is not None and idle is not None and max(before_by_fold[first]) < idle
    later = [v for fold in folds[1:] for v in before_by_fold[fold]]

    text = "Condição da medição: a seção 9.5 do protocolo pede a máquina ociosa e fria, sem outro trabalho real."
    if first_idle:
        text += (f" A medição começou com a máquina ociosa: carga de 1 minuto de {fmt_num(min(before_by_fold[first]), 2)} "
                 f"a {fmt_num(max(before_by_fold[first]), 2)} antes das medições do {fold_label(first)}.")
    elif loads:
        note = ""
        if limit is not None and max(loads) > limit:
            note = " (acima do limite em parte das medições; ver os avisos de latência)"
        elif idle is not None and max(loads) >= idle:
            note = " (máquina carregada, embora abaixo do limite)"
        text += (" Essa condição NÃO foi atendida em sentido estrito: a carga de 1 minuto registrada antes das "
                 f"medições foi de {fmt_num(min(loads), 2)} a {fmt_num(max(loads), 2)}{note}.")
    if len(folds) > 1:
        text += f" Os {len(folds)} folds rodaram em sequência"
        if b_after:
            threads = (" (o open-iris usa as threads padrão do onnxruntime, que ocupam todas as CPUs)"
                       if b_threads == {0} else "")
            text += (f". A própria medição de B{threads} elevou a carga de 1 minuto para "
                     f"{fmt_num(min(b_after), 2)} a {fmt_num(max(b_after), 2)} ao fim de cada fold")
        if first_idle and later:
            span = (fold_label(folds[1]) if len(folds) == 2 else
                    f"Folds {int(folds[1]) + 1} a {int(folds[-1]) + 1}")
            text += (f"; por isso, a carga antes das medições {'do' if len(folds) == 2 else 'dos'} {span} "
                     f"foi de {fmt_num(min(later), 2)} a {fmt_num(max(later), 2)}"
                     + (", resíduo da medição anterior, e não de outro trabalho"
                        if b_after and idle is not None and min(later) >= idle else ""))
        text += "."
    text += (" Antes de cada medição, o código só esperou"
             + (f" (até {fmt_int(wait)} s)" if wait is not None else "")
             + " a carga de 1 minuto ficar abaixo de "
             + (f"{fmt_num(fraction, 2)} × {cpu} CPUs = {fmt_num(limit, 1)}" if cpu else
                f"{fmt_num(fraction, 2)} × o número de CPUs")
             + ", sem controle de temperatura.")
    # deriva dentro do primeiro fold: mediana de B no primeiro e no último quarto das verificações (ordem de medição)
    if first is not None:
        column = f"{SYSTEM_B}_total_ms"
        ordered = sorted((r for r in latency.get("rows") or [] if int(r["fold"]) == first and column in r),
                         key=lambda r: int(r["k"]))
        values = np.asarray([float(r[column]) for r in ordered], dtype=np.float64)
        quarter = values.size // 4
        if quarter >= 10 and np.all(np.isfinite(values)):
            start, end = float(np.median(values[:quarter])), float(np.median(values[-quarter:]))
            if start > 0 and abs(end - start) / start >= 0.10:
                text += (f" {'Mesmo no' if first_idle else 'No'} {fold_label(first)}"
                         + (", que começou ocioso," if first_idle else "")
                         + f" a mediana de B {'subiu' if end > start else 'caiu'} de cerca de {_about_ms(start)} "
                         f"para cerca de {_about_ms(end)} ms do primeiro ao último quarto das {fmt_int(values.size)} "
                         "verificações, na ordem de medição (deriva compatível com aquecimento da máquina; não há "
                         "registro de temperatura).")
    key = f"{SYSTEM_A}_{lat['primary_device']}"
    per_fold_medians = {}
    for system in (key, SYSTEM_B):
        medians = [d.get("p50") for d in latency.get("descriptive", [])
                   if d["scope"] != "pooled" and d["subset"] == "todas" and d["system"] == system]
        per_fold_medians[system] = [m for m in medians if m is not None and np.isfinite(m)]
    if len(per_fold_medians[key]) > 1:
        text += (f" As medianas por fold foram de {_range_ms(per_fold_medians[key])} ms para A em "
                 f"'{lat['primary_device']}'"
                 + (f" e de {_range_ms(per_fold_medians[SYSTEM_B])} ms para B"
                    if len(per_fold_medians[SYSTEM_B]) > 1 else "") + ".")
    text += (" A direção e a ordem de grandeza da diferença são o resultado robusto; os valores absolutos dependem "
             "da condição térmica e de carga, e os números comparam estas implementações nesta máquina, não uma "
             "vantagem intrínseca dos algoritmos. Uma medição estritamente fria exigiria resfriamento entre sistemas "
             "e entre folds, ou limitar as threads do onnxruntime, e não apenas repetir a etapa.")
    return text


# ----------------------------------------------------------------------------
# Análise principal
# ----------------------------------------------------------------------------

def _estimate_dict(estimate) -> dict:
    return estimate.to_dict(include_samples=False)


def _ci_text(estimate: float | None, low: float | None, high: float | None, digits: int = 2) -> str:
    """``x [lo; hi]`` em pontos percentuais a partir de frações."""
    if estimate is None or not np.isfinite(estimate):
        return common.MISSING
    if low is None or high is None or not (np.isfinite(low) and np.isfinite(high)):
        return fmt_pct(estimate, digits)
    return f"{fmt_pct(estimate, digits)} [{fmt_pct(low, digits)}; {fmt_pct(high, digits)}]"


def _auc_ci_text(estimate: dict | None, digits: int = 4) -> str:
    """``x [lo; hi]`` de uma AUC (ou diferença de AUC) em fração."""
    if not estimate or estimate.get("estimate") is None or not np.isfinite(estimate["estimate"]):
        return common.MISSING
    lo, hi = estimate.get("ci_low"), estimate.get("ci_high")
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return fmt_num(estimate["estimate"], digits)
    return f"{fmt_num(estimate['estimate'], digits)} [{fmt_num(lo, digits)}; {fmt_num(hi, digits)}]"


def _mean_sd(summary: dict, digits: int = 2, scale: float = 100.0) -> str:
    if not summary or summary.get("n", 0) == 0:
        return common.MISSING
    mean = fmt_num(scale * summary["mean"], digits)
    if summary["n"] < 2 or summary.get("std") is None or not np.isfinite(summary["std"]):
        return mean
    return f"{mean} ± {fmt_num(scale * summary['std'], digits)}"


# Análises de sensibilidade do teste do Thousand (chave do bootstrap -> rótulo nas tabelas).
SENSITIVITY_LABELS: dict[str, str] = {
    "joint": "Média dos folds (reamostragem conjunta)",
    "common": "Média dos folds, pares em comum (A e B nos mesmos pares: os que os dois sistemas conseguem comparar)",
    "frame_gap_adjacent": "Média dos folds, só genuínos de quadros adjacentes (F16)",
    "frame_gap_non_adjacent": "Média dos folds, só genuínos de quadros não adjacentes (F16)",
    "all_epochs_selection": "Média dos folds, modelo escolhido entre todas as épocas (F16)",
}


def analyse(cfg, folds: list[int] | None = None, n_boot: int | None = None, figures: bool = True) -> dict:
    """Executa a análise do E1 e grava todas as saídas. Devolve o conteúdo de ``e1_summary.json``."""
    from irisauth.metrics.bootstrap import aggregate_repetitions, draw_multiplicities, repetition_seeds
    from irisauth.metrics.stats import summarize

    t_start = time.perf_counter()
    if layout.variant(cfg) is not None:
        raise ValueError(
            f"a análise do E1 roda sobre o PERFIL, não sobre a variante {layout.variant(cfg)!r}: as variantes entram "
            "na seção exploratória da análise principal. Use --config com o perfil (ex.: configs/full.yaml) ou, pela "
            "CLI, o próprio arquivo da variante (a CLI troca para o perfil de base)"
        )
    settings = common.e1_settings(cfg)
    n_boot = int(n_boot if n_boot is not None else settings["n_boot"])
    out_dir = common.e1_results_dir(cfg)
    info = common.ensure_profile_marker(out_dir, cfg)
    if info["warning"]:
        log.warning(info["warning"])
    planned = layout.folds(cfg)
    available = available_folds(cfg, folds)
    done = available["thousand"]
    if not done:
        raise FileNotFoundError(
            "nenhum fold concluído: não há escores dos dois sistemas no teste do Thousand em "
            f"{Path(cfg.paths.artifacts) / 'e1'}. Execute: python -m irisauth.experiments.e1_run --config <yaml>"
        )
    partial = len(done) < len(planned)
    log.info("E1 análise: perfil %s | folds concluídos %s de %s | n_boot = %d | δ = %s p.p.",
             info["profile"], done, planned, n_boot, settings["delta_eer_pp"])
    if partial:
        log.warning("ANÁLISE PARCIAL: %d de %d folds do protocolo; a decisão é provisória", len(done), len(planned))

    # ---- modelos dos folds: conferência contra a partição (F1) e configuração idêntica entre folds (F8)
    analysed = sorted({k for ds in E1_DATASETS for k in available[ds]})
    model_metas = {fold: _model_meta(cfg, fold) for fold in analysed}
    consistency = check_training_consistency(model_metas)

    metrics = common.metric_keys(settings["fmr_targets"])
    policy = settings["nan_policy"]
    n_folds = layout.n_folds(cfg)
    # Uma semente de bootstrap por ÍNDICE de fold (não depende de quais folds já terminaram) + uma por subconjunto.
    seeds_all = repetition_seeds(int(settings["bootstrap_seed"]), n_folds + len(E1_DATASETS))
    fold_boot_seeds = dict(zip(range(n_folds), seeds_all[:n_folds]))
    joint_seeds = dict(zip(E1_DATASETS, seeds_all[n_folds:]))

    # ---- multiplicidades conjuntas (união dos indivíduos dos folds), por subconjunto
    joint: dict[str, dict[int, np.ndarray]] = {}
    union_size: dict[str, int] = {}
    for dataset in E1_DATASETS:
        ids = {fold: _subjects_of(cfg, _pairset_name(dataset, fold)) for fold in available[dataset]}
        if not ids:
            continue
        union = np.unique(np.concatenate(list(ids.values())))
        mult = draw_multiplicities(union.size, n_boot, joint_seeds[dataset])
        joint[dataset] = {fold: mult[:, np.searchsorted(union, rep_ids)] for fold, rep_ids in ids.items()}
        union_size[dataset] = int(union.size)

    # ---- passagem pelos escores
    results: dict[str, dict[int, PairsetResult]] = {d: {} for d in E1_DATASETS}
    for fold in planned:
        for dataset in E1_DATASETS:
            if fold not in available[dataset]:
                continue
            primary_set = dataset == "thousand"
            # QP5.1 (descritivo): FMR/FNMR fora do Thousand no limiar de EER do teste do Thousand do mesmo fold.
            reference = None
            if not primary_set and fold in results["thousand"]:
                reference = {role: results["thousand"][fold].evaluation[role]["policies"][policy].get("threshold")
                             for role in SYSTEMS}
            res = _analyse_pairset(
                cfg, fold, dataset, settings, metrics, n_boot,
                independent_seed=fold_boot_seeds[fold] if primary_set else None,
                joint_mult=joint[dataset][fold], joint_seed=joint_seeds[dataset], primary_set=primary_set,
                model_meta=model_metas[fold], reference_thresholds=reference,
            )
            results[dataset][fold] = res
            eer_a = _metric_value(res.evaluation[SYSTEM_A], policy, "eer")
            eer_b = _metric_value(res.evaluation[SYSTEM_B], policy, "eer")
            log.info("[%s] %s: EER A = %s%%, EER B = %s%% (%s; %d indivíduos; %.1f s)", layout.rep_tag(fold),
                     res.pairset, fmt_pct(eer_a), fmt_pct(eer_b), policy, res.n_subjects, res.seconds)

    # ---- tabelas tidy: métricas pontuais e bootstrap
    metric_rows: list[dict] = []
    boot_rows: list[dict] = []
    failure_rows: list[dict] = []
    for dataset in E1_DATASETS:
        for fold, res in results[dataset].items():
            for system in SYSTEMS:
                ev = res.evaluation[system]
                for pol in ("reject", "omit"):
                    for metric in (*metrics, AUC_METRIC):
                        metric_rows.append({
                            "fold": fold, "dataset": dataset, "pairset": res.pairset, "system": system,
                            "nan_policy": pol, "metric": metric, "value": _metric_value(ev, pol, metric),
                            "n_genuine": ev["n_genuine"], "n_impostor": ev["n_impostor"],
                            "n_genuine_not_compared": ev["n_nan_genuine"],
                            "n_impostor_not_compared": ev["n_nan_impostor"], "n_subjects": res.n_subjects,
                        })
                failure_rows.append({"fold": fold, "dataset": dataset, "pairset": res.pairset, "system": system,
                                     **res.failure[system]})
            for analysis, boot in res.boot.items():
                for group in ("a", "b", "diff"):
                    for metric, est in getattr(boot, group).items():
                        boot_rows.append({
                            "scope": layout.rep_tag(fold), "dataset": dataset, "analysis": analysis,
                            "nan_policy": boot.meta.get("nan_policy"), "group": group, "metric": metric,
                            **{k: v for k, v in _estimate_dict(est).items() if k != "name"},
                            "bootstrap_seed": boot.meta.get("seed"), "n_subjects": boot.meta.get("n_subjects"),
                        })

    # ---- agregados entre folds
    aggregates: dict[str, dict[str, Any]] = {d: {} for d in E1_DATASETS}
    for dataset in E1_DATASETS:
        reps = [results[dataset][k] for k in planned if k in results[dataset]]
        if not reps:
            continue
        analyses = ["independent", "joint", "common", *[k for k in SENSITIVITY_LABELS if k not in ("joint", "common")]]
        for analysis in analyses:
            items = [r.boot[analysis] for r in reps if analysis in r.boot]
            if not items:
                continue
            mode = "joint" if analysis == "joint" else "independent"
            agg = aggregate_repetitions(items, float(settings["ci_level"]), mode=mode)
            agg.meta["folds"] = [r.fold for r in reps if analysis in r.boot]
            aggregates[dataset][analysis] = agg
            for group, estimates in agg.groups.items():
                for metric, est in estimates.items():
                    boot_rows.append({
                        "scope": "aggregate", "dataset": dataset, "analysis": analysis,
                        "nan_policy": "omit" if analysis == "common" else policy, "group": group, "metric": metric,
                        **{k: v for k, v in _estimate_dict(est).items() if k != "name"},
                        "bootstrap_seed": None, "n_subjects": None,
                    })

    # ---- (1) não inferioridade
    primary_mode = settings["aggregate_mode"]
    sensitivity_mode = "joint" if primary_mode == "independent" else "independent"
    per_fold = []
    for fold in planned:
        if fold not in results["thousand"]:
            continue
        res = results["thousand"][fold]
        boot = res.boot["independent"]
        entry = {
            "fold": fold, "label": fold_label(fold), "n_subjects": res.n_subjects,
            "eer_a": boot.a["eer"].estimate, "eer_a_ci": [boot.a["eer"].ci_low, boot.a["eer"].ci_high],
            "eer_b": boot.b["eer"].estimate, "eer_b_ci": [boot.b["eer"].ci_low, boot.b["eer"].ci_high],
            "decision": _decision(boot.diff["eer"], settings),
            "bootstrap_seed": boot.meta.get("seed"),
        }
        if "common" in res.boot:
            common_boot = res.boot["common"]
            entry["common_pairs"] = {
                "eer_a": common_boot.a["eer"].estimate, "eer_b": common_boot.b["eer"].estimate,
                "n_genuine_used": common_boot.meta.get("n_genuine_used"),
                "n_impostor_used": common_boot.meta.get("n_impostor_used"),
                "n_genuine": res.evaluation[SYSTEM_A]["n_genuine"],
                "n_impostor": res.evaluation[SYSTEM_A]["n_impostor"],
                "decision": _decision(common_boot.diff["eer"], settings),
            }
        per_fold.append(entry)

    def aggregate_entry(analysis: str) -> dict | None:
        agg = aggregates["thousand"].get(analysis)
        if agg is None:
            return None
        entry = {
            "analysis": analysis, "n_folds": agg.meta["n_repetitions"], "folds": agg.meta.get("folds"),
            "eer_a_mean": agg.a["eer"].estimate, "eer_a_ci": [agg.a["eer"].ci_low, agg.a["eer"].ci_high],
            "eer_b_mean": agg.b["eer"].estimate, "eer_b_ci": [agg.b["eer"].ci_low, agg.b["eer"].ci_high],
            "diff_across_folds": agg.across["diff"]["eer"],
            "decision": _decision(agg.diff["eer"], settings),
        }
        if agg.meta.get("folds") != done:
            entry["incomplete"] = True
        return entry

    primary = aggregate_entry(primary_mode)
    sensitivity: dict[str, Any] = {"aggregate_" + sensitivity_mode: aggregate_entry(sensitivity_mode)}
    for key in SENSITIVITY_LABELS:
        if key in ("joint", "independent"):
            continue
        sensitivity["common_pairs" if key == "common" else key] = aggregate_entry(key)
    n_ni = sum(1 for e in per_fold if e["decision"]["non_inferior"])
    n_common_ni = sum(1 for e in per_fold if "common_pairs" in e and e["common_pairs"]["decision"]["non_inferior"])
    n_common_inf = sum(1 for e in per_fold if "common_pairs" in e and e["common_pairs"]["decision"]["inferior"])
    agree = None
    if sensitivity["aggregate_" + sensitivity_mode] is not None:
        agree = (sensitivity["aggregate_" + sensitivity_mode]["decision"]["non_inferior"]
                 == primary["decision"]["non_inferior"])
    fold0 = next((e for e in per_fold if e["fold"] == 0), None)
    hypothesis = {
        "h0": "EER(A) − EER(B) ≥ δ", "h1": "EER(A) − EER(B) < δ",
        "delta_pp": float(settings["delta_eer_pp"]), "ci_level": float(settings["ci_level"]),
        "one_sided_alpha": (1 - float(settings["ci_level"])) / 2,
        "nan_policy": policy, "n_boot": n_boot, "bootstrap_seed": int(settings["bootstrap_seed"]),
        "aggregate_mode": primary_mode,
        "rule": decision_rule_text(settings, n_boot),
        "folds_planned": planned, "folds_done": done, "partial": partial,
        "primary": primary,
        "per_fold": per_fold,
        "fold0": None if fold0 is None else {
            **fold0,
            "note": "único bloco de teste que não participou da escolha da configuração de treino (protocolo, 6.5)",
        },
        "n_folds_non_inferior": n_ni,
        "n_folds_non_inferior_note": f"contagem com a política '{policy}' (principal)",
        "n_folds_common_pairs_non_inferior": n_common_ni,
        "n_folds_common_pairs_inferior": n_common_inf,
        "sensitivity": sensitivity,
        "sensitivity_agrees_with_primary": agree,
        "union_subjects_joint": union_size.get("thousand"),
    }
    verdict = primary["decision"]["verdict"]
    # Parcela da FNMR no ponto de EER que vem de comparações impossíveis e as frases que qualificam a decisão
    # (a regra, a política principal e os números não mudam).
    hypothesis["impossible_comparisons"] = _impossible_comparisons(results, planned, policy)
    readings = decision_readings(hypothesis, policy)
    hypothesis["readings"] = readings
    hypothesis["conclusion"] = (
        ("RESULTADO PARCIAL (%d de %d folds). " % (len(done), len(planned)) if partial else "")
        + primary["decision"]["conclusion"]
        + (" A análise de sensibilidade com reamostragem %s leva à mesma decisão."
           % ("conjunta" if sensitivity_mode == "joint" else "estratificada por fold") if agree else "")
        + (" ATENÇÃO: a análise de sensibilidade com reamostragem %s leva a decisão DIFERENTE; discutir a "
           "decisão antes de reportar." % ("conjunta" if sensitivity_mode == "joint" else "estratificada por fold")
           if agree is False else "")
        + readings["conclusion_suffix"]
    )

    # ---- (2) estabilidade entre folds (descritiva)
    stability_rows: list[dict] = []
    stability: dict[str, Any] = {}
    for dataset in E1_DATASETS:
        for system in SYSTEMS:
            for pol in ("reject", "omit"):
                for metric in (*metrics, AUC_METRIC):
                    values = [_metric_value(results[dataset][k].evaluation[system], pol, metric)
                              for k in planned if k in results[dataset]]
                    if not values:
                        continue
                    summ = summarize(values)
                    stability.setdefault(dataset, {}).setdefault(system, {}).setdefault(pol, {})[metric] = {
                        **summ, "values": values}
                    stability_rows.append({"dataset": dataset, "system": system, "nan_policy": pol, "metric": metric,
                                           **summ})
            values = [results[dataset][k].failure[system]["rate"] for k in planned if k in results[dataset]]
            values = [np.nan if v is None else v for v in values]
            if values:
                summ = summarize(values)
                stability.setdefault(dataset, {}).setdefault(system, {})["failure_to_extract_rate"] = {
                    **summ, "values": values}
                stability_rows.append({"dataset": dataset, "system": system, "nan_policy": "",
                                       "metric": "failure_to_extract_rate", **summ})
    diffs = [e["decision"]["estimate"] for e in per_fold]
    stability["eer_difference_a_minus_b"] = {**summarize(diffs), "values": diffs}
    stability_rows.append({"dataset": "thousand", "system": "A-B", "nan_policy": policy, "metric": "eer_difference",
                           **summarize(diffs)})

    # ---- (3) degradação entre sensores (QP5.1)
    cross_rows: list[dict] = []
    cross: dict[str, Any] = {}
    for system in SYSTEMS:
        for metric in metrics:
            base = {k: _metric_value(results["thousand"][k].evaluation[system], policy, metric)
                    for k in results["thousand"]}
            entry: dict[str, Any] = {"thousand": {**summarize(list(base.values())), "values": base}}
            for target in ("interval", "lamp"):
                shared = [k for k in planned if k in base and k in results[target]]
                if not shared:
                    continue
                tgt = {k: _metric_value(results[target][k].evaluation[system], policy, metric) for k in shared}
                absolute = [tgt[k] - base[k] for k in shared]
                relative = [(tgt[k] - base[k]) / base[k] if base[k] > 0 else np.nan for k in shared]
                mean_base = float(np.mean([base[k] for k in shared]))
                mean_tgt = float(np.mean(list(tgt.values())))
                entry[target] = {
                    **summarize(list(tgt.values())), "values": tgt, "folds": shared,
                    "absolute_pp": {k: (100 * v if isinstance(v, float) and k != "n" else v)
                                    for k, v in summarize(absolute).items() if k not in ("n_missing",)},
                    "relative_pct": {k: (100 * v if isinstance(v, float) and k != "n" else v)
                                     for k, v in summarize(relative).items() if k not in ("n_missing",)},
                    "relative_of_means_pct": 100 * (mean_tgt - mean_base) / mean_base if mean_base > 0 else None,
                }
                agg = aggregates[target].get("joint")
                if agg is not None:
                    group = "a" if system == SYSTEM_A else "b"
                    est = agg.groups[group][metric]
                    entry[target]["mean_ci"] = [est.ci_low, est.ci_high]
                for k in shared:
                    cross_rows.append({
                        "system": system, "metric": metric, "nan_policy": policy, "fold": k, "target": target,
                        "thousand": base[k], "target_value": tgt[k], "absolute_pp": 100 * (tgt[k] - base[k]),
                        "relative_pct": 100 * (tgt[k] - base[k]) / base[k] if base[k] > 0 else None,
                    })
            cross.setdefault(system, {})[metric] = entry
    cross_reading = cross_sensor_readings(results, planned, policy)

    # ---- (4) AUC (descritiva) e variantes do sistema A (EXPLORATÓRIAS); nada disso muda a decisão acima
    auc_summary = _auc_summary(results, aggregates, planned, policy)
    exploratory = _exploratory_variants(cfg, settings, available, planned, n_boot, fold_boot_seeds, joint,
                                        joint_seeds, results)
    for name, reason in exploratory["not_analysed"].items():
        log.warning("variante %s fora da seção exploratória: %s", name, reason)
    for name, item in exploratory["variants"].items():
        log.info("variante %s (EXPLORATÓRIA): folds %s no teste do Thousand", name, item["folds"]["thousand"])
        for entry in item["excluded"]:
            log.warning("variante %s, fold %s (%s) excluído: %s", name, entry["fold"], entry["dataset"] or "todos",
                        entry["reason"])
    # ablações (EXPLORATÓRIAS, um fold): validação e teste do fold 0, um fator por vez
    exploratory["ablations"] = _ablations(cfg, exploratory, settings, n_boot, fold_boot_seeds, results, model_metas)
    for name, reason in exploratory["ablations"]["not_analysed"].items():
        log.warning("ablação %s fora da seção de ablações: %s", name, reason)

    # ---- treino do sistema A em cada fold (F8: tabela por fold, configuração idêntica entre folds)
    warnings: list[str] = []
    training: dict[str, dict] = {str(fold): _training_entry(meta) for fold, meta in model_metas.items()}
    configured_epochs = int(cfg.train.epochs)
    for fold, meta in model_metas.items():
        limits = {int(r.get("from_epochs_max", -1)) for r in meta.get("extensions") or []}
        if meta.get("epochs_max") not in (None, configured_epochs) and configured_epochs not in limits:
            warnings.append(
                f"{fold_label(fold)} (índice {fold}): o modelo foi treinado com limite de {meta.get('epochs_max')} "
                f"épocas, diferente de train.epochs = {configured_epochs} da configuração (treino de teste?); não "
                "reporte este fold sem treinar de novo"
            )
        if meta.get("extensions"):
            warnings.append(
                f"{fold_label(fold)} (índice {fold}): limite de épocas estendido pelo protocolo P4 "
                f"({meta['extensions'][0].get('from_epochs_max')} -> {meta['extensions'][0].get('to_epochs_max')}); "
                "relatar o fato junto ao resultado"
            )
        if meta.get("selected_during_warmup"):
            warnings.append(
                f"{fold_label(fold)} (índice {fold}): o modelo escolhido é de uma época do aquecimento da margem "
                f"(margem {meta.get('margin_at_best_epoch')}); descreva-o como treinado sob a rampa"
            )
    warnings += variant_epoch_limit_warnings(exploratory)

    # ---- avisos: casos em que FMR e FNMR não se cruzam (taxa de falha de extração muito alta)
    for dataset in E1_DATASETS:
        for fold, res in results[dataset].items():
            for system in SYSTEMS:
                block = res.evaluation[system]["policies"][policy]
                if block.get("crossing") is False and np.isfinite(block.get("eer", np.nan)):
                    warnings.append(
                        f"{fold_label(fold)}, {SYSTEM_SHORT[system]} em {DATASET_LABELS[dataset]}: FMR e FNMR não se "
                        f"cruzam na política '{policy}' (falhas de extração demais); o EER reportado "
                        f"({fmt_pct(block['eer'])}%) é a FNMR no menor limiar"
                    )
    # ---- avisos das análises de sensibilidade incompletas
    for fold, res in results["thousand"].items():
        if res.extra.get("all_epochs_missing"):
            warnings.append(
                f"{fold_label(fold)}: a seleção entre todas as épocas escolhe o melhor do aquecimento, mas os escores "
                f"de sensibilidade não existem ({res.extra['all_epochs_missing']}); rode e1_run --steps "
                "score_a_all_epochs"
            )
        if res.extra.get("frame_gap_error"):
            warnings.append(f"{fold_label(fold)}: sensibilidade por índice de quadro indisponível "
                            f"({res.extra['frame_gap_error']})")
    for warning in warnings:
        log.warning(warning)

    # ---- (5) latência e (6) tamanho do template
    latency = _latency_analysis(cfg, done, settings)
    for warning in latency["warnings"]:
        log.warning(warning)
    medians: dict[str, list[float]] = {}
    for item in latency["descriptive"]:
        if item["scope"] != "pooled" and item["subset"] == "todas":
            medians.setdefault(item["system"], []).append(item.get("p50", np.nan))
    if medians:
        stability["latency_median_ms"] = {key: {**summarize(values), "values": values} for key, values in medians.items()}
        for key, values in medians.items():
            stability_rows.append({"dataset": "thousand", "system": key, "nan_policy": "", "metric": "latency_median_ms",
                                   **summarize(values)})
    template_rows = []
    templates: dict[str, Any] = {}
    for system in SYSTEMS:
        sizes = {res.template_bytes[system] for d in E1_DATASETS for res in results[d].values()
                 if res.template_bytes[system] is not None}
        size = sizes.pop() if len(sizes) == 1 else (sorted(sizes) if sizes else None)
        templates[system] = {
            "bytes": size,
            "description": ("embedding de 128 valores float32 (não protegido)" if system == SYSTEM_A else
                            "iris code + máscara de oclusão, empacotados em bits"),
        }
        template_rows.append({"system": system, "bytes": size if isinstance(size, int) else None,
                              "description": templates[system]["description"]})
    if isinstance(templates[SYSTEM_A]["bytes"], int) and isinstance(templates[SYSTEM_B]["bytes"], int):
        templates["ratio_b_over_a"] = templates[SYSTEM_B]["bytes"] / templates[SYSTEM_A]["bytes"]
        if templates[SYSTEM_A]["bytes"] % 4 == 0:
            dim = templates[SYSTEM_A]["bytes"] // 4
            templates[SYSTEM_A]["description"] = f"embedding de {dim} valores float32 (não protegido)"
            template_rows[0]["description"] = templates[SYSTEM_A]["description"]

    # ---- fold representativo para as figuras (regra fixa: EER de A mediano; em caso de número par, o menor)
    eers = sorted((_metric_value(results["thousand"][k].evaluation[SYSTEM_A], policy, "eer"), k) for k in done)
    representative = eers[(len(eers) - 1) // 2][1]

    overlaps = _fold_overlaps(cfg, done)
    policy_dependence = _policy_dependence(hypothesis, stability, policy, metrics)
    hypothesis["policy_dependence"] = policy_dependence
    caveats = mandatory_caveats(overlaps, len(done), policy_dependence)
    latency["condition"] = latency_condition_text(latency, settings)
    sensitivity_definitions = {
        "frame_gap": "pares genuínos do TESTE separados pela distância entre os índices de quadro das duas imagens "
                     "(dígitos finais do nome do arquivo): adjacentes (distância 1, quadros consecutivos) contra não "
                     "adjacentes (distância >= 2); todos os impostores nas duas leituras; os pares de validação "
                     "nunca são filtrados",
        "all_epochs_selection": "modelo escolhido pela regra alternativa 'menor EER de validação entre TODAS as "
                                "épocas': warmup_best.keras quando a EER de validação do melhor do aquecimento é "
                                "menor ou igual à do modelo do fold (empate: a época mais antiga); senão o próprio "
                                "modelo do fold, sem retreinar",
        "status": "definidas antes de qualquer escore de teste; reportadas só como sensibilidade (não mudam a "
                  "decisão principal)",
    }

    decisions_to_validate = [
        f"Margem de não inferioridade δ = {fmt_num(settings['delta_eer_pp'], 2)} p.p. de EER (roteiro, seção 9).",
        "Regra do agregado entre folds usada na decisão principal: média das diferenças de EER entre os folds, com IC "
        "pelo bootstrap estratificado por fold (e1.aggregate_mode: independent). A reamostragem conjunta (joint) é "
        "reportada como sensibilidade. Confirmar qual das duas é a regra confirmatória e o que fazer se discordarem.",
        "Política 'reject' como principal (pré-registrada): falhas de extração do sistema B contam como falsa não "
        "correspondência. A leitura alternativa (pares em comum: A e B só nos pares que os dois conseguem comparar) "
        "é reportada como sensibilidade, ao lado da decisão; quando as duas leituras discordam, a escolha da "
        "confirmatória é uma decisão de protocolo e não é feita com base nos resultados (protocolo, seção 15, item 3).",
        f"Nível do teste: o limite superior de um IC bilateral de {fmt_num(100 * float(settings['ci_level']), 0)}% "
        f"corresponde a um teste unilateral de {fmt_num(50 * (1 - float(settings['ci_level'])), 1)}%.",
        "Convenção de EER: cruzamento por interpolação linear entre os dois pontos de operação vizinhos "
        "(irisauth.metrics.biometric).",
        "(F21) " + FMR_THRESHOLD_CONVENTIONS,
        f"Latência: a comparação principal usa o sistema A em '{settings['latency']['primary_device']}' "
        "(o sistema B só roda em CPU nesta máquina); a medição do sistema A no outro dispositivo é reportada ao lado.",
        "Curva DET e histogramas de um fold representativo (EER de A mediano); os demais ficam em arquivos por fold.",
        "Leitura confirmatória das taxas: FNMR com a política 'reject' (comparações impossíveis contam como falsa não "
        "correspondência; equivale à FRR generalizada, por transação, só no cenário de captura única: uma tentativa "
        "no cadastro e uma na verificação, sem nova captura) ou com 'omit' (FNMR do algoritmo, só comparações "
        "possíveis). As duas leituras são calculadas e relatadas, com a FTE/FTA ao lado; a escolha da confirmatória é "
        "decisão de protocolo, fixada antes dos resultados. " + E1_FAR_FRR_NOTE,
        "AUC e curvas ROC: descritivas (medida complementar), sem teste de hipótese; a decisão continua sendo "
        "a do EER.",
    ]

    summary: dict[str, Any] = {
        "experiment": "E1: verificação em conjunto aberto (A: CNN sem segmentação x B: open-iris)",
        "profile": info["profile"], "synthetic_data": info["synthetic"], "is_experimental_result": info["is_result"],
        "aviso": info["warning"], "caption_suffix": info["caption_suffix"], "figure_tag": info["figure_tag"],
        "generated_at": common.now_iso(), "command": common.project_command(sys.argv, cfg),
        "settings": settings | {"n_boot_used": n_boot},
        "systems": {s: SYSTEM_LABELS[s] for s in SYSTEMS},
        "system_a_file_name": layout.system_a_name(cfg), "variant": layout.variant(cfg),
        "folds": {"n_folds": n_folds, "planned": planned, "done": done, "by_dataset": available, "partial": partial,
                  "overlaps": overlaps},
        "hypothesis": hypothesis,
        "caveats": caveats,
        "sensitivity_definitions": sensitivity_definitions,
        "per_fold": {
            str(fold): {
                dataset: {
                    "pairset": res.pairset, "n_subjects": res.n_subjects,
                    "n_genuine": res.evaluation[SYSTEM_A]["n_genuine"],
                    "n_impostor": res.evaluation[SYSTEM_A]["n_impostor"],
                    "systems": {
                        system: {"metrics": res.evaluation[system]["policies"], "failure_to_extract": res.failure[system],
                                 "template_bytes": res.template_bytes[system], "provenance": res.provenance[system]}
                        for system in SYSTEMS
                    },
                    "bootstrap": {analysis: boot.to_dict(include_samples=False) for analysis, boot in res.boot.items()},
                    "sensitivity_counts": res.extra,
                    "score_distribution": res.distribution,
                }
                for dataset in E1_DATASETS for res in [results[dataset].get(fold)] if res is not None
            }
            for fold in planned if any(fold in results[d] for d in E1_DATASETS)
        },
        "aggregates": {dataset: {analysis: agg.to_dict(include_samples=False) for analysis, agg in items.items()}
                       for dataset, items in aggregates.items() if items},
        "training": training,
        "training_consistency": consistency,
        "stability": stability,
        "cross_sensor": cross,
        "cross_sensor_reading": cross_reading,
        "latency": {k: v for k, v in latency.items() if k != "rows"},
        "template": templates,
        "auc": auc_summary,
        "far_frr_note": FAR_FRR_NOTE,
        "far_frr_scope_note": SINGLE_ATTEMPT_NOTE,
        "exploratory": _public_exploratory(exploratory),
        "representative_fold": representative,
        "fmr_threshold_conventions": FMR_THRESHOLD_CONVENTIONS,
        "warnings": warnings,
        "decisions_to_validate": decisions_to_validate,
        "notes": [
            "No e1_summary.json e nos CSV, taxas e EER estão em fração [0, 1]; nas tabelas, em percentual.",
            "Diferenças são sempre A − B (negativo = A melhor nas taxas de erro; na AUC, positivo = A melhor).",
            "AUC = área exata sob a ROC (Mann-Whitney, empates 1/2), em fração; descritiva.",
            "Seções e arquivos com 'exploratorio' no nome são EXPLORATÓRIOS (variantes do sistema A) e não alteram a "
            "decisão principal.",
            "Intervalos de confiança: bootstrap por indivíduos, método percentil.",
            "Folds: índice 0 a n_folds − 1 nos arquivos e no JSON; 'Fold 1' a 'Fold n' nos textos, tabelas e figuras.",
            "No Interval e no Lamp o conjunto de pares é o mesmo em todos os folds; o sistema B é determinístico "
            "e por isso tem desvio padrão zero entre folds nesses subconjuntos.",
        ],
    }

    # ---- saídas
    for sub in ("csv", "tabelas", "figuras"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    common.write_csv(out_dir / "csv" / "metricas_por_fold.csv", metric_rows)
    common.write_csv(out_dir / "csv" / "bootstrap.csv", boot_rows)
    common.write_csv(out_dir / "csv" / "falhas_extracao.csv", failure_rows)
    common.write_csv(out_dir / "csv" / "estabilidade.csv", stability_rows)
    common.write_csv(out_dir / "csv" / "degradacao_entre_sensores.csv", cross_rows,
                     ["system", "metric", "nan_policy", "fold", "target", "thousand", "target_value", "absolute_pp",
                      "relative_pct"])
    common.write_csv(out_dir / "csv" / "treino_por_fold.csv",
                     [{k: (len(v) if isinstance(v, list) else v) for k, v in t.items()} for t in training.values()])
    ni_rows = []
    for e in per_fold:
        ni_rows.append({"scope": layout.rep_tag(e["fold"]), "fold": e["fold"], "analysis": "independent",
                        "primary": False, "eer_a": e["eer_a"], "eer_b": e["eer_b"], **_ni_fields(e["decision"])})
        if "common_pairs" in e:
            ni_rows.append({"scope": layout.rep_tag(e["fold"]), "fold": e["fold"], "analysis": "common",
                            "primary": False, "eer_a": e["common_pairs"]["eer_a"], "eer_b": e["common_pairs"]["eer_b"],
                            **_ni_fields(e["common_pairs"]["decision"])})
    for analysis in ("independent", *SENSITIVITY_LABELS):
        entry = aggregate_entry(analysis)
        if entry is not None:
            ni_rows.append({"scope": "aggregate", "fold": None, "analysis": analysis,
                            "primary": analysis == primary_mode, "eer_a": entry["eer_a_mean"],
                            "eer_b": entry["eer_b_mean"], **_ni_fields(entry["decision"])})
    common.write_csv(out_dir / "csv" / "nao_inferioridade.csv", ni_rows)
    # Réplicas do bootstrap da diferença de EER (fração), para quem quiser refazer os intervalos.
    columns: dict[str, np.ndarray] = {}
    for fold in planned:
        if fold in results["thousand"]:
            for analysis in ("independent", "joint"):
                columns[f"{layout.rep_tag(fold)}_{analysis}"] = results["thousand"][fold].boot[analysis].diff["eer"].samples
    for analysis in ("independent", "joint"):
        if analysis in aggregates["thousand"]:
            columns[f"aggregate_{analysis}"] = aggregates["thousand"][analysis].diff["eer"].samples
    replica_rows = [{"replica": r, **{name: float(values[r]) for name, values in columns.items()}}
                    for r in range(n_boot)]
    common.write_csv(out_dir / "csv" / "bootstrap_replicas_diferenca_eer.csv", replica_rows)
    if latency["available"]:
        common.write_csv(out_dir / "csv" / "latencia_por_verificacao.csv", latency["rows"])
        common.write_csv(out_dir / "csv" / "latencia_resumo.csv", latency["descriptive"])
        common.write_csv(out_dir / "csv" / "wilcoxon_latencia.csv", latency["wilcoxon"])
    common.write_csv(out_dir / "csv" / "tamanho_template.csv", template_rows)
    auc_rows = []
    for dataset, block in auc_summary["datasets"].items():
        for fold, entry in block["per_fold"].items():
            for group, key in (("a", "a"), ("b", "b"), ("diff", "diff")):
                ci = entry.get(f"{key}_ci") or [None, None]
                value = entry.get(key) if key != "diff" else entry.get("diff")
                auc_rows.append({"scope": layout.rep_tag(int(fold)), "dataset": dataset, "group": group,
                                 "nan_policy": policy, "auc": value, "ci_low": ci[0], "ci_high": ci[1],
                                 "bootstrap": block["bootstrap_analysis"]})
        if block["aggregate"]:
            for group in ("a", "b", "diff"):
                est = block["aggregate"][group]
                auc_rows.append({"scope": "aggregate", "dataset": dataset, "group": group, "nan_policy": policy,
                                 "auc": est["estimate"], "ci_low": est["ci_low"], "ci_high": est["ci_high"],
                                 "bootstrap": block["bootstrap_analysis"]})
    common.write_csv(out_dir / "csv" / "auc.csv", auc_rows)
    if exploratory["variants"]:
        _write_variant_csvs(out_dir, exploratory, policy, metrics)
    if exploratory["ablations"]["ablations"]:
        _write_ablation_csv(out_dir, exploratory["ablations"], results, policy, metrics)

    tables = _build_tables(summary, results, aggregates, latency, settings, planned)
    tables += _variant_tables(summary, exploratory, settings, planned)
    tables += _ablation_tables(exploratory["ablations"], results, settings)
    figure_files: list[str] = []
    if figures:
        logging.getLogger("fontTools").setLevel(logging.WARNING)  # a incorporação de fontes no PDF é muito verbosa
        figure_files = _make_figures(cfg, out_dir, summary, results, latency, settings, planned, per_fold,
                                     aggregate_entry)
        figure_files = sorted(figure_files + _variant_figures(out_dir, summary, exploratory, results, settings,
                                                              planned))
    report = _write_tables(out_dir, tables, summary, figure_files)
    # caminhos relativos à raiz do projeto (19/11/2026): o resumo não depende da pasta em que o projeto está
    summary["outputs"] = {
        "summary": common.project_path(out_dir / "e1_summary.json", cfg), "report": common.project_path(report, cfg),
        "csv": sorted(common.project_path(p, cfg) for p in (out_dir / "csv").glob("*.csv")),
        "tables": sorted(common.project_path(p, cfg) for p in (out_dir / "tabelas").iterdir()),
        "figures": [common.project_path(f, cfg) for f in figure_files],
    }
    summary["seconds"] = round(time.perf_counter() - t_start, 1)
    common.write_json(out_dir / "e1_summary.json", summary)
    log.info("E1 análise concluída em %.1f s. Decisão principal (%s): %s", summary["seconds"], verdict,
             hypothesis["conclusion"])
    log.info("resumo: %s | relatório: %s", out_dir / "e1_summary.json", report)
    return summary


def _ni_fields(decision: dict) -> dict:
    return {
        "diff_pp": decision["estimate_pp"], "ci_low_pp": decision["ci_low_pp"], "ci_high_pp": decision["ci_high_pp"],
        "delta_pp": decision["delta_pp"], "ci_level": decision["ci_level"],
        "one_sided_alpha": decision["one_sided_alpha"], "non_inferior": decision["non_inferior"],
        "superior": decision["superior"], "inferior": decision["inferior"], "verdict": decision["verdict"],
        "n_boot": decision["n_boot"], "n_valid": decision["n_valid"],
    }


# ----------------------------------------------------------------------------
# Tabelas (Markdown + LaTeX)
# ----------------------------------------------------------------------------

def _common_pairs_rows(results: dict, planned: list[int], metrics: list[str]) -> list[list[str]]:
    """Linhas "pares em comum" da tabela de desempenho 'omit': A e B nos mesmos pares (estimativas pontuais da
    sensibilidade dos pares em comum, média ± dp entre folds). AUC e FTE não se aplicam (—)."""
    from irisauth.metrics.stats import summarize

    folds = [k for k in planned if k in results["thousand"] and "common" in results["thousand"][k].boot]
    if not folds:
        return []
    rows = []
    for system, group in ((SYSTEM_A, "a"), (SYSTEM_B, "b")):
        values = {m: summarize([getattr(results["thousand"][k].boot["common"], group)[m].estimate for k in folds])
                  for m in metrics}
        rows.append([f"{DATASET_LABELS['thousand']}, pares em comum (A e B nos mesmos pares)", SYSTEM_SHORT[system],
                     str(len(folds)), *[_mean_sd(values[m]) for m in metrics], common.MISSING, common.MISSING])
    return rows


def _floors_note(dependence: dict | None, policy: str) -> str:
    """Nota das tabelas: com 'reject', as taxas de um sistema com falhas de extração são pisos da FTE."""
    if not dependence or policy != "reject" or not dependence.get("floors"):
        return ""
    parts = []
    for floor in dependence["floors"]:
        parts.append(
            f"Com '{policy}', a FNMR de {floor['system_short']} em cada subconjunto nunca fica abaixo da sua fração "
            f"de genuínos sem comparação (tabela de falhas de extração; Thousand: "
            f"{fmt_pct(floor['rate_genuine_not_compared'])}%): o EER e as FNMR em FMR fixa de "
            f"{floor['system_short']} nesta tabela são pisos impostos pela falha de extração (FTE), e não medidas do "
            "comparador, e a sua AUC tem um teto pelo mesmo motivo; ver a política alternativa e os pares em comum."
        )
    return " ".join(parts)


def all_epochs_selection_note(summary: dict, entry: dict | None) -> str:
    """Nota de TEXTO da sensibilidade F16 (b): em quantos folds a regra alternativa escolheu o próprio modelo do fold.

    Lê a escolha gravada por fold (``per_fold/<K>/thousand/sensitivity_counts/all_epochs_selection/source``); nada é
    recalculado. Quando a escolha é o modelo do fold em todos os folds da linha, a linha repete a análise principal
    por construção, e a tabela passa a dizer isso (revisão de 19/11/2026, EST-11). Sem dados, devolve ``""``.
    """
    if not entry or not entry.get("folds"):
        return ""
    folds = [int(k) for k in entry["folds"]]
    sources = []
    for fold in folds:
        counts = ((summary.get("per_fold") or {}).get(str(fold), {}).get("thousand") or {}).get("sensitivity_counts")
        sources.append(((counts or {}).get("all_epochs_selection") or {}).get("source"))
    if any(source is None for source in sources):
        return ""
    same = sum(source == "primary" for source in sources)
    if same == len(folds):
        return (f" Na linha do modelo escolhido entre todas as épocas, a regra alternativa escolheu o próprio modelo do "
                f"fold nos {len(folds)} folds: a linha coincide, por construção, com a análise principal.")
    return (f" Na linha do modelo escolhido entre todas as épocas, a regra alternativa escolheu o próprio modelo do "
            f"fold em {same} de {len(folds)} folds; nos demais, o melhor do aquecimento.")


def _a_zero_fte_note(summary: dict) -> str:
    """Nota de TEXTO: a FTE/FTA do sistema A é zero por construção (só quando é zero em todos os folds e subconjuntos).

    O sistema A não tem etapa que rejeite imagem: todo quadro do manifesto vira embedding
    (``irisauth.models.embed.embed_dataset``; valores não finitos são erro, não descarte). O '0,00 ± 0,00' da coluna
    não é uma estimativa (revisão de 19/11/2026, EST-11). Nada é recalculado.
    """
    blocks = [(summary["stability"].get(dataset, {}).get(SYSTEM_A) or {}).get("failure_to_extract_rate") or {}
              for dataset in E1_DATASETS if summary["stability"].get(dataset, {}).get(SYSTEM_A)]
    if not blocks or any(not b.get("n") or b.get("max") for b in blocks):
        return ""
    return (f" FTE/FTA de {SYSTEM_SHORT[SYSTEM_A]}: zero por construção (o sistema A não tem etapa que rejeite "
            "imagem); o valor da coluna não é uma estimativa.")


def _build_tables(summary: dict, results: dict, aggregates: dict, latency: dict, settings: dict,
                  planned: list[int]) -> list[dict]:
    """Monta as tabelas como dicionários ``{name, caption, headers, rows, align, note}``."""
    policy = settings["nan_policy"]
    metrics = common.metric_keys(settings["fmr_targets"])
    hyp = summary["hypothesis"]
    tables: list[dict] = []
    level = fmt_num(100 * float(settings["ci_level"]), 0)
    descriptive = "Média e desvio padrão entre folds são descritivos (os folds não são réplicas independentes)."

    # 1) desempenho (média ± dp entre folds), política principal e alternativa; na 'omit', cada sistema perde só
    # as SUAS comparações impossíveis, e as linhas "pares em comum" põem A e B nos mesmos pares.
    common_rows = _common_pairs_rows(results, planned, metrics)
    floors_note = _floors_note(hyp.get("policy_dependence"), policy)
    for pol, suffix, extra in ((policy, "", "política principal"), ("omit" if policy == "reject" else "reject",
                                                                     "_alt", "política alternativa")):
        rows = []
        for dataset in E1_DATASETS:
            for system in SYSTEMS:
                block = summary["stability"].get(dataset, {}).get(system)
                if not block:
                    continue
                n = block[pol][metrics[0]]["n"] + block[pol][metrics[0]]["n_missing"]
                label = DATASET_LABELS[dataset] + (", pares de cada sistema" if pol == "omit" else "")
                rows.append([label, SYSTEM_SHORT[system], str(n),
                             *[_mean_sd(block[pol][m]) for m in metrics],
                             _mean_sd(block[pol].get(AUC_METRIC, {}), 4, scale=1.0),
                             _mean_sd(block.get("failure_to_extract_rate", {}))])
            if dataset == "thousand" and pol == "omit":
                rows += common_rows
        a_fte = (summary["stability"].get("thousand", {}).get(SYSTEM_A) or {}).get("failure_to_extract_rate") or {}
        a_whole = " como A não tem falhas, os valores de A são os de todos os pares (iguais aos de 'reject') e os de B " \
                  "são os dos pares que B compara," if a_fte.get("n") and not a_fte.get("max") else ""
        omit_text = (
            " Com 'omit', cada sistema perde só as SUAS comparações impossíveis:" + a_whole + " de modo que as "
            "linhas 'pares de cada sistema' NÃO comparam A e B no mesmo conjunto de pares. As linhas 'pares em comum' "
            "avaliam A e B nos mesmos pares (os que os dois conseguem comparar); AUC e FTE/FTA não se aplicam a "
            "elas (n/d)." if pol == "omit" else ""
        )
        tables.append({
            "name": f"tab_e1_desempenho{suffix}",
            "caption": f"E1: desempenho de verificação em conjunto aberto, média ± desvio padrão entre folds "
                       f"({extra}: '{pol}'). Taxas em %; AUC em fração.",
            "headers": ["Subconjunto", "Sistema", "Folds", *[f"{rate_label(m)} (%)" for m in metrics], "AUC",
                        "FTE/FTA: falha de extração (% das imagens)"],
            "rows": rows, "align": ["l", "l", "r", *["r"] * (len(metrics) + 2)],
            "note": "Política 'reject': comparação impossível (sem template) conta como falsa não correspondência; "
                    "'omit': comparações impossíveis são descartadas." + omit_text + " Desvio padrão amostral entre "
                    "folds. " + descriptive + " AUC descritiva (área exata sob a ROC). "
                    + (floors_note + " " if floors_note and pol == "reject" else "") + E1_FAR_FRR_NOTE
                    + _a_zero_fte_note(summary),
        })

    # 2) por fold + não inferioridade
    rows = []
    for e in hyp["per_fold"]:
        d = e["decision"]
        rows.append([e["label"] + (" [fora da escolha da configuração]" if e["fold"] == 0 else ""),
                     _ci_text(e["eer_a"], *e["eer_a_ci"]), _ci_text(e["eer_b"], *e["eer_b_ci"]),
                     _ci_text(d["estimate"], d["ci_low"], d["ci_high"]), d["verdict"]])
    labels = {"independent": "Média dos folds (bootstrap estratificado por fold)", **SENSITIVITY_LABELS}
    entries = [hyp["primary"], hyp["sensitivity"].get("aggregate_joint") or hyp["sensitivity"].get(
        "aggregate_independent"), hyp["sensitivity"].get("common_pairs")]
    agrees = (hyp.get("readings") or {}).get("common_pairs_agrees")
    for entry in entries:
        if entry is None:
            continue
        d = entry["decision"]
        mark = " [decisão principal]" if entry is hyp["primary"] else (
            " [sensibilidade ADVERSA]" if entry["analysis"] == "common" and agrees is False else " [sensibilidade]")
        rows.append([labels[entry["analysis"]] + mark,
                     _ci_text(entry["eer_a_mean"], *entry["eer_a_ci"]),
                     _ci_text(entry["eer_b_mean"], *entry["eer_b_ci"]),
                     _ci_text(d["estimate"], d["ci_low"], d["ci_high"]), _scoped_verdict(d, entry["analysis"])])
    tables.append({
        "name": "tab_e1_nao_inferioridade",
        "caption": f"E1: teste de não inferioridade no teste do CASIA-Iris-Thousand. EER em % com IC de {level}% "
                   f"(bootstrap pareado por indivíduos, {fmt_int(hyp['n_boot'])} réplicas); diferença A − B em pontos "
                   f"percentuais; margem δ = {fmt_num(hyp['delta_pp'], 2)} p.p.",
        "headers": ["Escopo", "EER A (%)", "EER B (%)", "A − B (p.p.)", "Decisão"],
        "rows": rows, "align": ["l", "r", "r", "r", "l"],
        "note": "Rejeita-se H0 (EER(A) − EER(B) ≥ δ) quando o limite superior do IC fica abaixo de δ; "
                f"'{INFERIOR_VERDICT}' quando o IC inteiro fica acima de δ. As linhas por fold e as duas primeiras "
                f"médias usam a política '{policy}'; a linha dos pares em comum avalia A e B nos mesmos pares (os que "
                "os dois sistemas conseguem comparar; por fold na tabela dos pares em comum). "
                "O IC é condicional aos modelos treinados (incerteza da amostra de indivíduos de teste, não do "
                "treino); os folds não são réplicas independentes. O Fold 1 (índice 0) é o único bloco de teste fora "
                "da escolha da configuração de treino. "
                + ("ANÁLISE PARCIAL: %d de %d folds. " % (len(hyp["folds_done"]), len(hyp["folds_planned"]))
                   if hyp["partial"] else ""),
    })

    # 2a) pares em comum por fold: A e B nos MESMOS pares (sensibilidade; não muda a decisão principal)
    rows = []
    for e in hyp["per_fold"]:
        cp = e.get("common_pairs")
        if not cp:
            continue
        d = cp["decision"]
        rows.append([e["label"] + (" [fora da escolha da configuração]" if e["fold"] == 0 else ""),
                     fmt_pct(cp["eer_a"]), fmt_pct(cp["eer_b"]), _ci_text(d["estimate"], d["ci_low"], d["ci_high"]),
                     fmt_pct(1 - cp["n_genuine_used"] / cp["n_genuine"], 1) if cp.get("n_genuine") else common.MISSING,
                     fmt_pct(1 - cp["n_impostor_used"] / cp["n_impostor"], 1) if cp.get("n_impostor") else common.MISSING,
                     _scoped_verdict(d, "common")])
    entry = hyp["sensitivity"].get("common_pairs")
    if entry is not None:
        d = entry["decision"]
        rows.append(["Média dos folds (bootstrap estratificado por fold)", fmt_pct(entry["eer_a_mean"]),
                     fmt_pct(entry["eer_b_mean"]), _ci_text(d["estimate"], d["ci_low"], d["ci_high"]), "", "",
                     _scoped_verdict(d, "common")])
    if rows:
        tables.append({
            "name": "tab_e1_pares_em_comum",
            "caption": f"E1: sensibilidade dos pares em comum no teste do CASIA-Iris-Thousand (A e B nos mesmos pares: "
                       f"os que os dois sistemas conseguem comparar). EER em %; A − B em pontos percentuais com IC de "
                       f"{level}%; margem δ = {fmt_num(hyp['delta_pp'], 2)} p.p.",
            "headers": ["Escopo", "EER A (%)", "EER B (%)", "A − B (p.p.)", "Genuínos descartados (%)",
                        "Impostores descartados (%)", "Leitura"],
            "rows": rows, "align": ["l", "r", "r", "r", "r", "r", "l"],
            "note": "Sensibilidade (não muda a decisão principal): mede o comparador condicionado ao sucesso da "
                    "extração de B. Descartados = pares sem escore de algum dos dois sistemas. A decisão principal "
                    f"usa a política '{policy}'; quando as duas leituras discordam, a política confirmatória é "
                    "decisão de protocolo (protocolo, seção 15, item 3).",
        })

    # 2b) análises de sensibilidade F16 (nenhuma muda a decisão principal)
    rows = []
    for key in ("frame_gap_adjacent", "frame_gap_non_adjacent", "all_epochs_selection"):
        entry = hyp["sensitivity"].get(key)
        if entry is None:
            continue
        d = entry["decision"]
        rows.append([SENSITIVITY_LABELS[key] + (" [incompleta]" if entry.get("incomplete") else ""),
                     _ci_text(entry["eer_a_mean"], *entry["eer_a_ci"]), _ci_text(entry["eer_b_mean"], *entry["eer_b_ci"]),
                     _ci_text(d["estimate"], d["ci_low"], d["ci_high"]), d["verdict"]])
    if rows:
        tables.append({
            "name": "tab_e1_sensibilidade",
            "caption": f"E1: análises de sensibilidade definidas antes dos escores de teste (só registro; não mudam a "
                       f"decisão). EER em % com IC de {level}%; A − B em pontos percentuais.",
            "headers": ["Análise", "EER A (%)", "EER B (%)", "A − B (p.p.)", "Leitura"],
            "rows": rows, "align": ["l", "r", "r", "r", "l"],
            "note": "Quadros adjacentes: pares genuínos de capturas consecutivas (distância 1 entre os índices de "
                    "quadro); não adjacentes: distância >= 2; os impostores são os mesmos nas duas leituras. Todas "
                    "as épocas: o melhor do aquecimento (warmup_best.keras) quando a sua EER de validação não é maior "
                    "que a do modelo do fold. Filtros só no teste."
                    + all_epochs_selection_note(summary, hyp["sensitivity"].get("all_epochs_selection")),
        })

    # 3) entre sensores
    rows = []
    for system in SYSTEMS:
        for metric in metrics:
            entry = summary["cross_sensor"].get(system, {}).get(metric)
            if not entry:
                continue
            row = [SYSTEM_SHORT[system], rate_label(metric), _mean_sd(entry["thousand"])]
            for target in ("interval", "lamp"):
                t = entry.get(target)
                if not t:
                    row += [common.MISSING] * 3
                    continue
                row += [_mean_sd(t), _mean_sd(t["absolute_pp"], scale=1.0), _mean_sd(t["relative_pct"], 1, scale=1.0)]
            rows.append(row)
    tables.append({
        "name": "tab_e1_entre_sensores",
        "caption": f"E1 (QP5.1): degradação entre sensores sem re-treino, política '{policy}'. Taxas em % (média ± "
                   "desvio padrão entre folds); degradação absoluta em pontos percentuais e relativa em % do "
                   "valor no Thousand.",
        "headers": ["Sistema", "Métrica", "Thousand", "Interval", "Δ abs. (p.p.)", "Δ rel. (%)",
                    "Lamp", "Δ abs. (p.p.)", "Δ rel. (%)"],
        "rows": rows, "align": ["l", "l", *["r"] * 7],
        "note": "Δ = valor no subconjunto de outro sensor − valor no teste do Thousand, calculado por fold. "
                "Interval e Lamp usam todos os indivíduos (nenhum foi visto no treino). " + descriptive + " "
                + " ".join((summary.get("cross_sensor_reading") or {}).get("texts", [])) + " "
                + E1_FAR_FRR_NOTE,
    })

    # 4) falhas de extração
    rows = []
    for dataset in E1_DATASETS:
        for system in SYSTEMS:
            items = [results[dataset][k].failure[system] for k in planned if k in results[dataset]]
            if not items:
                continue

            def mean(key: str) -> float | None:
                values = [i[key] for i in items if i[key] is not None]
                return float(np.mean(values)) if values else None

            rows.append([DATASET_LABELS[dataset], SYSTEM_SHORT[system], fmt_int(round(mean("n_images") or 0)),
                         fmt_pct(mean("rate")), fmt_pct(mean("rate_genuine_not_compared")),
                         fmt_pct(mean("rate_impostor_not_compared"))])
    tables.append({
        "name": "tab_e1_falhas_extracao",
        "caption": "E1: falha de extração de template (média entre folds). Imagens sem template e comparações "
                   "que não puderam ser feitas, em %.",
        "headers": ["Subconjunto", "Sistema", "Imagens", "Sem template: FTE/FTA (%)", "Genuínas não comparadas (%)",
                    "Impostoras não comparadas (%)"],
        "rows": rows, "align": ["l", "l", "r", "r", "r", "r"],
        "note": "No sistema B a falha inclui segmentação, validadores de qualidade e codificação do open-iris. "
                + E1_FAR_FRR_NOTE + _a_zero_fte_note(summary),
    })

    # 4b) AUC (descritiva): por fold (média ± dp) e agregada com IC
    rows = []
    names = {"a": SYSTEM_SHORT[SYSTEM_A], "b": SYSTEM_SHORT[SYSTEM_B], "diff": "A − B"}
    for dataset in E1_DATASETS:
        block = summary["auc"]["datasets"].get(dataset)
        if not block:
            continue
        values = {"a": [e["a"] for e in block["per_fold"].values()], "b": [e["b"] for e in block["per_fold"].values()],
                  "diff": [e.get("diff") for e in block["per_fold"].values()]}
        how = "estratificado por fold" if block["bootstrap_analysis"] == "independent" else "reamostragem conjunta"
        for group in ("a", "b", "diff"):
            agg = (block["aggregate"] or {}).get(group)
            vals = [v for v in values[group] if v is not None and np.isfinite(v)]
            spread = common.MISSING if not vals else (
                fmt_num(np.mean(vals), 4) + (f" ± {fmt_num(np.std(vals, ddof=1), 4)}" if len(vals) > 1 else ""))
            rows.append([DATASET_LABELS[dataset], names[group], str(len(block["per_fold"])), spread,
                         _auc_ci_text(agg) if agg else common.MISSING, how])
    if rows:
        tables.append({
            "name": "tab_e1_auc",
            "caption": f"E1: área sob a curva ROC (AUC), política '{policy}' (descritiva). Média ± desvio padrão entre "
                       f"folds e média dos folds com IC de {level}% (bootstrap pareado por indivíduos).",
            "headers": ["Subconjunto", "Sistema", "Folds", "AUC por fold (média ± dp)", f"Média dos folds [IC {level}%]",
                        "Bootstrap"],
            "rows": rows, "align": ["l", "l", "r", "r", "r", "l"],
            "note": "AUC exata = estatística de Mann-Whitney (empates valem 1/2), com as mesmas políticas de NaN do EER "
                    "('reject': comparação impossível vale como o pior escore). Maior = melhor; A − B positivo favorece "
                    "A. Descritiva: não entra na decisão principal e não tem teste de hipótese. " + descriptive,
        })

    # 5) latência
    if latency["available"]:
        names = {SYSTEM_B: "B (open-iris)"}
        rows = []
        for item in latency["descriptive"]:
            if item["scope"] != "pooled" or not item["n"]:
                continue
            label = names.get(item["system"], f"A (CNN, {_device_label(item['device'])})")
            subset = "todas" if item["subset"] == "todas" else "só as completas em B"
            rows.append([label, subset, fmt_int(item["n"]), fmt_num(item.get("p50"), 2), fmt_num(item.get("mean"), 2),
                         fmt_num(item.get("std"), 2), fmt_num(item.get("p95"), 2), fmt_num(item.get("p99"), 2)])
        tables.append({
            "name": "tab_e1_latencia",
            "caption": "E1: latência por verificação (ms), nas mesmas verificações para os dois sistemas "
                       f"({', '.join(fold_label(k) for k in latency['folds'])} agrupados).",
            "headers": ["Sistema", "Verificações", "n", "Mediana", "Média", "Desvio padrão", "P95", "P99"],
            "rows": rows, "align": ["l", "l", *["r"] * 6],
            "note": "Verificação = pré-processamento + extração do template da sonda + comparação com um template "
                    "cadastrado; imagem já em memória; aquecimento excluído. Quando o sistema B falha na sonda, a "
                    "verificação termina em rejeição e a latência é a do caminho de falha. "
                    + (latency.get("condition") or ""),
        })
        rows = []
        fold_of_scope = {layout.rep_tag(k): k for k in latency["folds"]}
        for item in latency["wilcoxon"]:
            scope = "agrupado" if item["scope"] == "pooled" else fold_label(fold_of_scope[item["scope"]])
            subset = "todas" if item["subset"] == "todas" else "completas em B"
            rows.append([
                f"A ({_device_label(item['device_a_actual'])}) x B" + (" [principal]" if item["primary"] else ""),
                scope, subset, fmt_int(item["n"]), fmt_num(item["median_diff"], 2),
                fmt_num(item["hodges_lehmann"], 2), fmt_num(item["z"], 2), _fmt_p(item["p_value"]),
                fmt_num(item["rank_biserial"], 3), fmt_num(item["effect_size_r"], 3),
            ])
        tables.append({
            "name": "tab_e1_wilcoxon_latencia",
            "caption": "E1: teste de Wilcoxon pareado (bilateral) da latência por verificação, A − B em ms.",
            "headers": ["Comparação", "Escopo", "Verificações", "n", "Mediana das diferenças (ms)",
                        "Hodges-Lehmann (ms)", "Z", "p", "r bisserial", "r = |Z|/√n"],
            "rows": rows, "align": ["l", "l", "l", *["r"] * 7],
            "note": "Diferença negativa = A mais rápido. O sistema B roda apenas em CPU; a comparação principal usa "
                    f"o sistema A em '{settings['latency']['primary_device']}'.",
        })

    # 6) treino do sistema A em cada fold (F8)
    if summary.get("training"):
        stops = {"early_stopping": "parada antecipada", "max_epochs": "limite de épocas"}
        rows = []
        for fold in planned:
            t = summary["training"].get(str(fold))
            if not t:
                continue
            minutes = None if t["train_seconds"] is None else t["train_seconds"] / 60.0
            epochs = f"{fmt_int(t['epochs_run'])} de {fmt_int(t['epochs_max'])}"
            if t["extensions"]:
                epochs += f" (estendido de {fmt_int(t['extensions'][0].get('from_epochs_max'))})"
            rows.append([fold_label(fold) + (" [fora da escolha da configuração]" if fold == 0 else ""),
                         fmt_int(t["num_classes"]), epochs, fmt_int(t["best_epoch"]),
                         fmt_num(t["margin_at_best_epoch"], 2), stops.get(t["stop_reason"], str(t["stop_reason"])),
                         fmt_int(t["n_lr_reductions"]), _fmt_lr(t["final_learning_rate"]), fmt_pct(t["val_eer"]),
                         fmt_num(minutes, 1), _device_label(t["device"])])
        tables.append({
            "name": "tab_e1_treino",
            "caption": "E1: treino do sistema A (CNN + ArcFace) em cada fold. O modelo de cada fold é a época de margem "
                       "cheia com a menor EER de validação em conjunto aberto.",
            "headers": ["Fold", "Classes de treino", "Épocas", "Melhor época", "Margem na melhor época", "Parada",
                        "Reduções da taxa", "Taxa final", "EER de validação (%)", "Tempo de treino (min)",
                        "Dispositivo"],
            "rows": rows, "align": ["l", "r", "r", "r", "r", "l", "r", "r", "r", "r", "l"],
            "note": "Validação: 80 indivíduos do desenvolvimento de cada fold, fora do treino; o bloco de teste não "
                    "participa da seleção do modelo. Mesma configuração de treino em todos os folds (impressão digital "
                    "idêntica fora dos campos próprios do fold).",
        })

    # 7) template
    rows = [[SYSTEM_SHORT[s], fmt_int(summary["template"][s]["bytes"])
             if isinstance(summary["template"][s]["bytes"], int) else common.MISSING,
             summary["template"][s]["description"]] for s in SYSTEMS]
    tables.append({
        "name": "tab_e1_template",
        "caption": "E1: tamanho do template de cada sistema (bytes).",
        "headers": ["Sistema", "Bytes", "Conteúdo"], "rows": rows, "align": ["l", "r", "l"], "note": None,
    })
    return tables


# ----------------------------------------------------------------------------
# Variantes (EXPLORATÓRIAS): CSV, tabelas e figuras
# ----------------------------------------------------------------------------

def variant_label(name: str) -> str:
    """Rótulo de uma variante em tabelas e figuras."""
    return f"Variante {name} (exploratória)"


def _write_variant_csvs(out_dir: Path, exploratory: dict, policy: str, metrics: list[str]) -> None:
    metric_rows, boot_rows, train_rows = [], [], []
    for name, item in exploratory["variants"].items():
        for dataset, by_fold in item["_pairsets"].items():
            for fold, data in sorted(by_fold.items()):
                ev = data["evaluation"]
                for pol in ("reject", "omit"):
                    for metric in (*metrics, AUC_METRIC):
                        metric_rows.append({
                            "exploratory": True, "variant": name, "fold": fold, "dataset": dataset,
                            "pairset": data["pairset"], "nan_policy": pol, "metric": metric,
                            "value": _metric_value(ev, pol, metric), "n_genuine": ev["n_genuine"],
                            "n_impostor": ev["n_impostor"], "n_genuine_not_compared": ev["n_nan_genuine"],
                            "n_impostor_not_compared": ev["n_nan_impostor"],
                            "failure_to_extract_rate": data["failure"]["rate"],
                        })
                for comparison, boot in data["boot"].items():
                    for group in ("a", "b", "diff"):
                        for metric, est in getattr(boot, group).items():
                            boot_rows.append({
                                "exploratory": True, "variant": name, "scope": layout.rep_tag(fold),
                                "dataset": dataset, "comparison": comparison, "nan_policy": policy, "group": group,
                                "metric": metric, **{k: v for k, v in _estimate_dict(est).items() if k != "name"},
                                "bootstrap_seed": boot.meta.get("seed"),
                            })
        for dataset, comparisons in item["_aggregates"].items():
            for comparison, agg in comparisons.items():
                for group, estimates in agg.groups.items():
                    for metric, est in estimates.items():
                        boot_rows.append({
                            "exploratory": True, "variant": name, "scope": "aggregate", "dataset": dataset,
                            "comparison": comparison, "nan_policy": policy, "group": group, "metric": metric,
                            **{k: v for k, v in _estimate_dict(est).items() if k != "name"}, "bootstrap_seed": None,
                        })
        for fold, entry in item["training"].items():
            train_rows.append({"exploratory": True, "variant": name,
                               **{k: (len(v) if isinstance(v, list) else v) for k, v in entry.items()
                                  if not isinstance(v, dict)}})
    common.write_csv(out_dir / "csv" / "exploratorio_variantes_metricas.csv", metric_rows)
    common.write_csv(out_dir / "csv" / "exploratorio_variantes_bootstrap.csv", boot_rows)
    common.write_csv(out_dir / "csv" / "exploratorio_variantes_treino.csv", train_rows)


def _diff_text(estimate: Any, metric: str) -> str:
    """Diferença pareada com IC: pontos percentuais nas taxas de erro; fração na AUC."""
    if estimate is None:
        return common.MISSING
    if metric == AUC_METRIC:
        return _auc_ci_text({"estimate": estimate.estimate, "ci_low": estimate.ci_low, "ci_high": estimate.ci_high})
    return _ci_text(estimate.estimate, estimate.ci_low, estimate.ci_high)


def _variant_tables(summary: dict, exploratory: dict, settings: dict, planned: list[int]) -> list[dict]:
    """Tabelas EXPLORATÓRIAS das variantes do sistema A (marcadas com ``exploratory: True``)."""
    if not exploratory["variants"]:
        return []
    policy = settings["nan_policy"]
    metrics = common.metric_keys(settings["fmr_targets"])
    level = fmt_num(100 * float(settings["ci_level"]), 0)
    tables: list[dict] = []
    rows = []
    for name, item in exploratory["variants"].items():
        for dataset in E1_DATASETS:
            block = item["stability"].get(dataset)
            if not block:
                continue
            n = len(item["folds"][dataset])
            rows.append([variant_label(name), DATASET_LABELS[dataset], f"{n} de {len(planned)}",
                         *[_mean_sd(block[policy][m]) for m in metrics],
                         _mean_sd(block[policy].get(AUC_METRIC, {}), 4, scale=1.0),
                         _mean_sd(block.get("failure_to_extract_rate", {}))])
    tables.append({
        "name": "tab_e1_exploratorio_variantes_desempenho", "exploratory": True,
        "caption": f"E1 (EXPLORATÓRIO): desempenho das variantes do sistema A, média ± desvio padrão entre os folds "
                   f"disponíveis (política '{policy}'). Taxas em %; AUC em fração.",
        "headers": ["Variante", "Subconjunto", "Folds", *[f"{rate_label(m)} (%)" for m in metrics], "AUC",
                    "FTE/FTA: falha de extração (% das imagens)"],
        "rows": rows, "align": ["l", "l", "r", *["r"] * (len(metrics) + 2)],
        "note": EXPLORATORY_NOTE + " " + E1_FAR_FRR_NOTE,
    })
    rows = []
    for name, item in exploratory["variants"].items():
        for dataset in E1_DATASETS:
            comparisons = item["_aggregates"].get(dataset)
            if not comparisons:
                continue
            for role in SYSTEMS:
                agg = comparisons[f"vs_{role}"]
                rows.append([variant_label(name), DATASET_LABELS[dataset], f"variante − {SYSTEM_SHORT[role]}",
                             str(len(agg.meta.get("folds") or [])),
                             *[_diff_text(agg.diff.get(m), m) for m in (*metrics, AUC_METRIC)]])
    tables.append({
        "name": "tab_e1_exploratorio_variantes_diferencas", "exploratory": True,
        "caption": f"E1 (EXPLORATÓRIO): diferença pareada variante − sistema de referência, média dos folds com IC de "
                   f"{level}% (bootstrap pareado por indivíduos; estratificado por fold no Thousand, conjunto no "
                   "Interval e no Lamp). Taxas em pontos percentuais; AUC em fração.",
        "headers": ["Variante", "Subconjunto", "Comparação", "Folds", *[f"Δ {rate_label(m)} (p.p.)" for m in metrics],
                    "Δ AUC"],
        "rows": rows, "align": ["l", "l", "l", "r", *["r"] * (len(metrics) + 1)],
        "note": EXPLORATORY_NOTE + " Taxas de erro: negativo = variante melhor; AUC: positivo = variante melhor. "
                "Sem teste de hipótese e sem correção para comparações múltiplas."
                + "".join(f" {VARIANT_SCOPE_NOTES[name]}" for name in exploratory["variants"]
                          if name in VARIANT_SCOPE_NOTES),
    })
    rows = []
    for name, item in exploratory["variants"].items():
        for fold in planned:
            t = item["training"].get(str(fold))
            if not t:
                continue
            minutes = None if t["train_seconds"] is None else t["train_seconds"] / 60.0
            size = t.get("model_bytes")
            rows.append([variant_label(name), fold_label(fold), str(t.get("backbone") or "poc_cnn"),
                         f"{fmt_int(t['epochs_run'])} de {fmt_int(t['epochs_max'])}", fmt_int(t["best_epoch"]),
                         fmt_pct(t["val_eer"]), fmt_int(t["model_parameters"]),
                         fmt_num(None if size is None else size / 1e6, 1), fmt_num(minutes, 1),
                         _device_label(t["device"])])
    tables.append({
        "name": "tab_e1_exploratorio_variantes_treino", "exploratory": True,
        "caption": "E1 (EXPLORATÓRIO): treino e tamanho do modelo das variantes do sistema A em cada fold.",
        "headers": ["Variante", "Fold", "Backbone", "Épocas", "Melhor época", "EER de validação (%)", "Parâmetros",
                    "Modelo (MB)", "Tempo de treino (min)", "Dispositivo"],
        "rows": rows, "align": ["l", "l", "l", "r", "r", "r", "r", "r", "r", "l"],
        "note": EXPLORATORY_NOTE + " Seleção de modelo pelas mesmas regras do tratamento principal (EER de validação "
                "em conjunto aberto).",
    })
    rows = []
    for name, item in exploratory["variants"].items():
        for device, d in item["latency"]["devices"].items():
            rows.append([variant_label(name), _device_label(device), ", ".join(fold_label(k) for k in d["folds"]),
                         fmt_int(d["n"]), fmt_num(d.get("p50"), 2), fmt_num(d.get("mean"), 2), fmt_num(d.get("p95"), 2)])
    if rows:
        tables.append({
            "name": "tab_e1_exploratorio_variantes_latencia", "exploratory": True,
            "caption": "E1 (EXPLORATÓRIO): latência por verificação das variantes do sistema A (ms).",
            "headers": ["Variante", "Dispositivo", "Folds", "n", "Mediana", "Média", "P95"],
            "rows": rows, "align": ["l", "l", "l", "r", "r", "r", "r"],
            "note": EXPLORATORY_NOTE + " Mesma definição de verificação do tratamento principal.",
        })
    return tables


def _roc_figures(curves: dict, aucs: dict, base: Path, title: str, both_scales: bool) -> list[Path]:
    """ROC com eixo de FMR logarítmico (``base``) e, se pedido, linear (``base_linear``)."""
    from irisauth.metrics.plots import plot_roc

    curves = {k: v for k, v in curves.items()
              if v is not None and np.isfinite(np.asarray(v["fmr"], dtype=float)).any()}
    if not curves:
        return []
    files = plot_roc(curves, base, fmr_scale="log", title=title, auc=aucs)
    if both_scales:
        files += plot_roc(curves, base.parent / f"{base.name}_linear", fmr_scale="linear", title=title, auc=aucs)
    return files


def _variant_figures(out_dir: Path, summary: dict, exploratory: dict, results: dict, settings: dict,
                     planned: list[int]) -> list[str]:
    """DET e ROC (log e linear) das variantes junto com A e B, por fold e na média vertical entre folds."""
    from irisauth.metrics.plots import plot_det

    if not exploratory["variants"]:
        return []
    fig_dir = out_dir / "figuras"
    policy = settings["nan_policy"]
    tag2 = summary["figure_tag"] + "\n" if summary["figure_tag"] else ""
    files: list[Path] = []
    for name, item in exploratory["variants"].items():
        label_v = variant_label(name)
        for dataset in E1_DATASETS:
            folds = sorted(item["_pairsets"][dataset])
            if not folds:
                continue
            grids: dict[str, list[dict]] = {SYSTEM_SHORT[s]: [] for s in SYSTEMS} | {label_v: []}
            aucs_mean: dict[str, list[float]] = {k: [] for k in grids}
            for fold in folds:
                data = item["_pairsets"][dataset][fold]
                res = results[dataset][fold]
                det = {SYSTEM_SHORT[s]: res.det[s] for s in SYSTEMS} | {label_v: data["det"]}
                eers = {SYSTEM_SHORT[s]: _metric_value(res.evaluation[s], policy, "eer") for s in SYSTEMS}
                eers[label_v] = _metric_value(data["evaluation"], policy, "eer")
                aucs = {SYSTEM_SHORT[s]: _metric_value(res.evaluation[s], policy, AUC_METRIC) for s in SYSTEMS}
                aucs[label_v] = _metric_value(data["evaluation"], policy, AUC_METRIC)
                where = f"{DATASET_LABELS[dataset]} ({fold_label(fold)})"
                det = {k: v for k, v in det.items() if np.isfinite(v["fmr"]).any() and np.isfinite(v["fnmr"]).any()}
                if det:
                    files.extend(plot_det(det, fig_dir / f"fig_e1_exploratorio_{name}_det_{dataset}_{layout.rep_tag(fold)}",
                                          title=f"{tag2}[exploratório] DET: {where}", eer=eers))
                files.extend(_roc_figures(
                    {SYSTEM_SHORT[s]: res.det[s] for s in SYSTEMS} | {label_v: data["det"]}, aucs,
                    fig_dir / f"fig_e1_exploratorio_{name}_roc_{dataset}_{layout.rep_tag(fold)}",
                    f"{tag2}[exploratório] ROC: {where}", both_scales=False))
                for s in SYSTEMS:
                    grids[SYSTEM_SHORT[s]].append(res.roc[s])
                    aucs_mean[SYSTEM_SHORT[s]].append(aucs[SYSTEM_SHORT[s]])
                grids[label_v].append(data["roc"])
                aucs_mean[label_v].append(aucs[label_v])
            averaged = {k: _vertical_average(v) for k, v in grids.items()}
            files.extend(_roc_figures(
                averaged, {k: float(np.nanmean(v)) for k, v in aucs_mean.items() if v},
                fig_dir / f"fig_e1_exploratorio_{name}_roc_{dataset}_media",
                f"{tag2}[exploratório] ROC, média vertical entre folds: {DATASET_LABELS[dataset]} ({_n_folds_text(len(folds))})",
                both_scales=True))
    return sorted(str(p) for p in files)


def _device_label(device: str) -> str:
    return {"cpu": "CPU", "gpu": "GPU", "auto": "GPU"}.get(str(device), str(device))


def _fmt_lr(value) -> str:
    if value is None:
        return common.MISSING
    return f"{float(value):.0e}".replace(".", ",")


def _fmt_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return common.MISSING
    if p < 0.001:
        return "< 0,001"
    return fmt_num(p, 3)


def variant_reading_text(name: str, item: dict, settings: dict) -> str | None:
    """Leitura descritiva de uma variante (não ablação) contra A (CNN), só texto, a partir do que já foi calculado.

    Usa as diferenças pareadas variante − A já agregadas (``item["aggregates"]``, com as estimativas por fold em
    ``per_repetition``); nada é recalculado. ``None`` para ablações e para variantes com menos de dois folds no
    Thousand.
    """
    if name in ABLATIONS:
        return None
    aggregates = item.get("aggregates") or {}
    thousand = aggregates.get("thousand", {}).get(f"vs_{SYSTEM_A}")
    if not thousand:
        return None
    folds = [int(k) for k in (thousand.get("meta") or {}).get("folds") or []]
    per_fold = (thousand.get("per_repetition") or {}).get("diff", {}).get("eer") or []
    if len(folds) < 2 or len(per_fold) != len(folds):
        return None
    eer = thousand["groups"]["diff"]["eer"]
    delta = float(settings["delta_eer_pp"])
    mean_pp = 100.0 * float(eer["estimate"])
    text = (f"Leitura descritiva de `{name}` contra A (CNN) no teste do Thousand: ΔEER médio de "
            f"{_ci_text(eer['estimate'], eer.get('ci_low'), eer.get('ci_high'))} p.p. (negativo = variante melhor)")
    if abs(mean_pp) < delta:
        text += f", pequeno diante de δ = {fmt_num(delta, 2)} p.p."
    else:
        text += "."
    worse = [(k, v) for k, v in zip(folds, per_fold) if v > 0]
    better = [(k, v) for k, v in zip(folds, per_fold) if v < 0]
    if worse and better:
        text += (" O ganho não é uniforme entre os folds: a variante foi pior em "
                 + ", ".join(f"{fold_label(k)} ({'+' if v > 0 else ''}{fmt_pct(v, 2)} p.p.)" for k, v in worse)
                 + f" e melhor nos demais (de {fmt_pct(min(v for _, v in better), 2)} a "
                 f"{fmt_pct(max(v for _, v in better), 2)} p.p.).")
    elif better:
        text += f" A variante foi melhor em todos os {len(folds)} folds."
    auc = thousand["groups"]["diff"].get(AUC_METRIC)
    if auc and auc.get("ci_low") is not None and auc.get("ci_high") is not None and auc["ci_low"] <= 0 <= auc["ci_high"]:
        text += f" A diferença de AUC ({_auc_ci_text(auc)}) tem IC que inclui o zero."
    cross = []
    for dataset in ("interval", "lamp"):
        other = aggregates.get(dataset, {}).get(f"vs_{SYSTEM_A}")
        if other:
            d = other["groups"]["diff"]["eer"]
            cross.append((dataset, d))
    if cross:
        larger = all(abs(float(d["estimate"])) > abs(float(eer["estimate"])) for _, d in cross)
        text += (f" Entre sensores, as diferenças de EER foram {'maiores' if larger else 'estas'}: "
                 + " e ".join(f"{_ci_text(d['estimate'], d.get('ci_low'), d.get('ci_high'))} p.p. no "
                              f"{DATASET_LABELS[dataset]}" for dataset, d in cross) + ".")
    return text


def _exploratory_report_lines(summary: dict) -> list[str]:
    """Abertura da seção exploratória do relatório (variantes do sistema A)."""
    section = summary["exploratory"]
    lines = ["## Seções exploratórias: variantes do sistema A (não alteram a decisão principal)", "",
             f"> **{section['note']}**", ""]
    for name, item in section["variants"].items():
        folds = ", ".join(fold_label(k) for k in item["folds"]["thousand"])
        lines.append(f"- `{name}` ({item['config']}): teste do Thousand em {folds}"
                     + (" (**parcial**)" if item.get("partial") else "") + ".")
        if name in VARIANT_SCOPE_NOTES:
            lines.append(f"  - {VARIANT_SCOPE_NOTES[name]}")
        reading = variant_reading_text(name, item, summary["settings"])
        if reading:
            lines.append(f"  - {reading}")
        for entry in item["excluded"]:
            lines.append(f"  - excluído: {fold_label(entry['fold'])}"
                         + (f", {DATASET_LABELS.get(entry['dataset'], entry['dataset'])}" if entry["dataset"] else "")
                         + f": {entry['reason']}")
    for name, reason in section["not_analysed"].items():
        lines.append(f"- `{name}`: fora da análise ({reason}).")
    return lines + [""]


def _write_tables(out_dir: Path, tables: list[dict], summary: dict, figure_files: list[str] | None = None) -> Path:
    """Grava cada tabela em ``tabelas/<nome>.md`` e ``.tex`` e o relatório ``e1_relatorio.md``."""
    warning = summary["aviso"]
    hyp = summary["hypothesis"]
    suffix = summary["caption_suffix"]
    report = ["# E1: verificação em conjunto aberto (sistema A x sistema B)", ""]
    if warning:
        report += [f"> **ATENÇÃO: {warning}**", ""]
    fold0 = hyp.get("fold0")
    report += [
        f"- Perfil: `{summary['profile']}`; gerado em {summary['generated_at']}.",
        f"- Folds concluídos: {', '.join(fold_label(k) for k in hyp['folds_done'])} de "
        f"{len(hyp['folds_planned'])} (índices {hyp['folds_done']} de {hyp['folds_planned']})"
        + (" (**análise parcial**)." if hyp["partial"] else "."),
        f"- Sistemas: {SYSTEM_LABELS[SYSTEM_A]}; {SYSTEM_LABELS[SYSTEM_B]}.",
        "",
        "## Hipótese e regra de decisão", "", hyp["rule"], "",
        "## Decisão", "",
        f"**{hyp['conclusion']}**", "",
    ]
    readings = hyp.get("readings") or {}
    if readings.get("superiority"):
        report += [readings["superiority"], ""]
    n_common = sum(1 for e in hyp["per_fold"] if "common_pairs" in e)
    report += [
        f"- Diferença média EER(A) − EER(B) entre os folds (política '{hyp['nan_policy']}'): "
        f"{fmt_num(hyp['primary']['decision']['estimate_pp'], 2)} "
        f"p.p.; IC de {fmt_num(100 * hyp['ci_level'], 0)}% (bootstrap estratificado por fold): "
        f"[{fmt_num(hyp['primary']['decision']['ci_low_pp'], 2)}; "
        f"{fmt_num(hyp['primary']['decision']['ci_high_pp'], 2)}] p.p.; δ = {fmt_num(hyp['delta_pp'], 2)} p.p.",
        *([f"- {readings['common_pairs']}"] if readings.get("common_pairs") else []),
        f"- Folds individualmente não inferiores (política '{hyp['nan_policy']}'): {hyp['n_folds_non_inferior']} de "
        f"{len(hyp['per_fold'])}"
        + (f"; nos pares em comum: {hyp.get('n_folds_common_pairs_non_inferior', 0)} de {n_common}"
           + (f", com A inferior a B por mais que δ em {hyp['n_folds_common_pairs_inferior']}"
              if hyp.get("n_folds_common_pairs_inferior") else "") if n_common else "")
        + ".",
    ]
    if fold0 is not None:
        d = fold0["decision"]
        report.append(
            f"- Fold 1 (índice 0), relatado em separado ({fold0['note']}): A − B = {fmt_num(d['estimate_pp'], 2)} p.p.; "
            f"IC [{fmt_num(d['ci_low_pp'], 2)}; {fmt_num(d['ci_high_pp'], 2)}] p.p.; {d['verdict']}."
        )
    report += [
        "",
        "## Ressalvas obrigatórias", "",
        *[f"- {text}" for text in summary["caveats"]],
        "",
        "## Análises de sensibilidade definidas antes dos escores de teste (F16)", "",
        f"- Quadros: {summary['sensitivity_definitions']['frame_gap']}.",
        f"- Seleção entre todas as épocas: {summary['sensitivity_definitions']['all_epochs_selection']}.",
        f"- {summary['sensitivity_definitions']['status'].capitalize()}.",
        "",
        "## Decisões a validar antes de reportar", "",
        *[f"{i}. {text}" for i, text in enumerate(summary["decisions_to_validate"], 1)],
        "",
        "## ROC, AUC e FAR/FRR (descritivos)", "",
        f"- {FAR_FRR_NOTE}",
        f"- {SINGLE_ATTEMPT_NOTE}",
        f"- AUC: {summary['auc']['definition']}; {summary['auc']['status']}.",
        *[f"- AUC média dos folds em {DATASET_LABELS[d]}: A = {_auc_ci_text(b['aggregate']['a'])}; "
          f"B = {_auc_ci_text(b['aggregate']['b'])}; A − B = {_auc_ci_text(b['aggregate']['diff'])}."
          for d, b in summary["auc"]["datasets"].items() if b.get("aggregate")],
        "- Curvas ROC: TMR = 1 − FNMR contra FMR nos pontos de operação exatos do DET, com o eixo de FMR em escala "
        "logarítmica e linear (`fig_e1_roc_*`; `_media` = média vertical entre folds, TMR do ponto conservador em "
        "cada FMR de uma grade fixa). Com 'reject' e falhas de extração a curva termina antes de FMR = 100% (as "
        "comparações impossíveis nunca são aceitas); a AUC fecha esse trecho com um segmento de reta até (100%, 100%).",
        *(["- Com 'reject', a AUC de um sistema com falhas de extração tem um teto imposto por elas (um genuíno sem "
           "comparação perde para todo impostor comparado), como a FNMR tem um piso; a AUC com 'omit' mede o "
           "comparador (a AUC dos pares em comum não é calculada). Ver as ressalvas obrigatórias."]
          if hyp.get("policy_dependence") and hyp["nan_policy"] == "reject" else []),
        "",
        *((["## Leitura da degradação entre sensores (QP5.1, descritiva)", "",
            *[f"- {text}" for text in summary["cross_sensor_reading"]["texts"]], ""])
          if (summary.get("cross_sensor_reading") or {}).get("texts") else []),
        *((["## Condição da medição de latência", "", summary["latency"]["condition"], ""])
          if summary["latency"].get("condition") else []),
        "## Tabelas", "",
    ]
    main_tables = [t for t in tables if not t.get("exploratory")]
    exploratory_tables = [t for t in tables if t.get("exploratory")]
    first_ablation = next((t for t in exploratory_tables if t.get("ablation")), None)
    for table in main_tables + exploratory_tables:
        if table is (exploratory_tables[0] if exploratory_tables else None):
            report += _exploratory_report_lines(summary)
        if table is first_ablation:
            report += _ablation_report_lines(summary)
        caption = table["caption"] + suffix
        md = common.markdown_table(table["headers"], table["rows"], caption, table["align"])
        if table.get("note"):
            md += f"\n_Nota: {table['note'].strip()}_\n"
        tex = ""
        if warning:
            tex += f"% ATENCAO: {warning}\n"
        label = "tab:" + table["name"].removeprefix("tab_").replace("_", "-")
        tex += common.latex_table(table["headers"], table["rows"], caption, label, table["align"], table.get("note"))
        common.atomic_write_text(out_dir / "tabelas" / f"{table['name']}.md", md)
        common.atomic_write_text(out_dir / "tabelas" / f"{table['name']}.tex", tex)
        report += [md, ""]
    if not exploratory_tables and summary["exploratory"]["not_analysed"]:
        report += _exploratory_report_lines(summary)
    if summary.get("warnings"):
        report += ["## Avisos sobre as métricas e os modelos", "", *[f"- {w}" for w in summary["warnings"]], ""]
    if summary["latency"].get("warnings"):
        report += ["## Avisos sobre a medição de latência", "", *[f"- {w}" for w in summary["latency"]["warnings"]], ""]
    if figure_files:
        names = sorted({Path(f).stem for f in figure_files})
        rep = summary["representative_fold"]
        report += ["## Figuras (PDF e PNG em `figuras/`)", "", *[f"- `{name}`" for name in names], "",
                   f"As figuras sem sufixo de fold usam o fold representativo ({fold_label(rep)}, arquivos "
                   f"`{layout.rep_tag(rep)}`: EER do sistema A mediano entre os folds).", ""]
    report += ["## Observações", "", *[f"- {note}" for note in summary["notes"]], ""]
    path = out_dir / "e1_relatorio.md"
    common.atomic_write_text(path, "\n".join(report))
    return path


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def _make_figures(cfg, out_dir: Path, summary: dict, results: dict, latency: dict, settings: dict,
                  planned: list[int], per_fold: list[dict], aggregate_entry) -> list[str]:
    from irisauth.metrics import biometric
    from irisauth.metrics.plots import plot_det, plot_score_histograms

    fig_dir = out_dir / "figuras"
    policy = settings["nan_policy"]
    tag2 = summary["figure_tag"] + "\n" if summary["figure_tag"] else ""   # aviso em linha própria do título
    representative = summary["representative_fold"]
    files: list[Path] = []

    def det_figure(dataset: str, fold: int, path: Path, title: str) -> None:
        res = results[dataset][fold]
        curves, eers = {}, {}
        for system in SYSTEMS:
            curve = res.det[system]
            if not (np.isfinite(curve["fmr"]).any() and np.isfinite(curve["fnmr"]).any()):
                continue
            curves[SYSTEM_SHORT[system]] = curve
            eers[SYSTEM_SHORT[system]] = _metric_value(res.evaluation[system], policy, "eer")
        if curves:
            files.extend(plot_det(curves, path, title=title, eer=eers))

    def roc_figure(dataset: str, fold: int, path: Path, title: str, both_scales: bool) -> None:
        res = results[dataset][fold]
        curves = {SYSTEM_SHORT[s]: res.det[s] for s in SYSTEMS}
        aucs = {SYSTEM_SHORT[s]: _metric_value(res.evaluation[s], policy, AUC_METRIC) for s in SYSTEMS}
        files.extend(_roc_figures(curves, aucs, path, title, both_scales))

    for dataset in E1_DATASETS:
        folds = [k for k in planned if k in results[dataset]]
        if not folds:
            continue
        rep = representative if representative in results[dataset] else folds[0]
        det_figure(dataset, rep, fig_dir / f"fig_e1_det_{dataset}",
                   f"{tag2}DET: {DATASET_LABELS[dataset]} ({fold_label(rep)})")
        for fold in folds:
            det_figure(dataset, fold, fig_dir / f"fig_e1_det_{dataset}_{layout.rep_tag(fold)}",
                       f"{tag2}DET: {DATASET_LABELS[dataset]} ({fold_label(fold)})")
        # ROC (descritiva): fold representativo nas duas escalas, cada fold em escala log e a média vertical.
        roc_figure(dataset, rep, fig_dir / f"fig_e1_roc_{dataset}",
                   f"{tag2}ROC: {DATASET_LABELS[dataset]} ({fold_label(rep)})", True)
        for fold in folds:
            roc_figure(dataset, fold, fig_dir / f"fig_e1_roc_{dataset}_{layout.rep_tag(fold)}",
                       f"{tag2}ROC: {DATASET_LABELS[dataset]} ({fold_label(fold)})", False)
        averaged = {SYSTEM_SHORT[s]: _vertical_average([results[dataset][k].roc[s] for k in folds]) for s in SYSTEMS}
        mean_auc = {SYSTEM_SHORT[s]: float(np.nanmean([_metric_value(results[dataset][k].evaluation[s], policy,
                                                                     AUC_METRIC) for k in folds])) for s in SYSTEMS}
        files.extend(_roc_figures(averaged, mean_auc, fig_dir / f"fig_e1_roc_{dataset}_media",
                                  f"{tag2}ROC, média vertical entre folds: {DATASET_LABELS[dataset]} "
                                  f"({_n_folds_text(len(folds))})", True))
        # Histogramas do fold representativo (recarrega os escores só dele).
        res = results[dataset][rep]
        pairs = layout.load_pairs(cfg, res.pairset)
        for system in SYSTEMS:
            score, _ = common.load_scores(common.scores_file(cfg, rep, _file_system(cfg, system), res.pairset))
            genuine, impostor = biometric.split_scores(score, pairs.label)
            if not (np.isfinite(genuine).any() and np.isfinite(impostor).any()):
                log.warning("histograma de %s em %s omitido: não há escores genuínos e impostores válidos",
                            SYSTEM_SHORT[system], dataset)
                continue
            threshold = res.evaluation[system]["policies"][policy]["threshold"]
            files.extend(plot_score_histograms(
                genuine, impostor, fig_dir / f"fig_e1_escores_{system}_{dataset}",
                threshold=threshold if threshold is not None and np.isfinite(threshold) else None,
                title=f"{tag2}{SYSTEM_SHORT[system]}: {DATASET_LABELS[dataset]} ({fold_label(rep)})",
            ))

    entries = []
    for e in per_fold:
        d = e["decision"]
        entries.append({"kind": "fold", "label": e["label"],
                        "estimate_pp": d["estimate_pp"], "ci_low_pp": d["ci_low_pp"], "ci_high_pp": d["ci_high_pp"]})
    labels = {"independent": "Média (estratificado por fold)", "joint": "Média (reamostragem conjunta)",
              "common": "Média, pares em comum [sensibilidade]"}
    for analysis in ("independent", "joint", "common"):
        entry = aggregate_entry(analysis)
        if entry is None:
            continue
        d = entry["decision"]
        entries.append({"kind": "aggregate", "primary": analysis == settings["aggregate_mode"],
                        "label": labels[analysis] + (" [principal]" if analysis == settings["aggregate_mode"] else ""),
                        "estimate_pp": d["estimate_pp"], "ci_low_pp": d["ci_low_pp"], "ci_high_pp": d["ci_high_pp"]})
    files.extend(_plot_noninferiority(entries, float(settings["delta_eer_pp"]), fig_dir / "fig_e1_nao_inferioridade",
                                      f"{tag2}Diferença de EER no teste do Thousand", float(settings["ci_level"])))

    if latency["available"]:
        series: dict[str, list[float]] = {}
        for row in latency["rows"]:
            for key, value in row.items():
                if key.endswith("_total_ms"):
                    series.setdefault(key[: -len("_total_ms")], []).append(value)
        devices = {item["system"]: item["device"] for item in latency["descriptive"] if item["scope"] == "pooled"}
        named = {}
        for key, values in series.items():
            label = "B (open-iris, CPU)" if key == SYSTEM_B else f"A (CNN, {_device_label(devices.get(key, '?'))})"
            if label in named:
                label += f" [{key}]"
            named[label] = np.asarray(values, dtype=np.float64)
        files.extend(_plot_latency(named, fig_dir / "fig_e1_latencia", f"{tag2}Latência por verificação"))
    return sorted(str(p) for p in files)


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="E1: análise estatística (não inferioridade por bootstrap pareado estratificado por fold, "
                    "estabilidade, degradação entre sensores, curvas DET, latência e tamanho do template). Funciona "
                    "com qualquer subconjunto de folds já concluídos.",
    )
    add_config_argument(parser)
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="restringe a análise a estes índices de fold (padrão: todos os concluídos); NÃO são "
                             "as sementes")
    parser.add_argument("--n-boot", type=int, default=None,
                        help="número de réplicas do bootstrap (padrão: e1.n_boot; use menos apenas para testes)")
    parser.add_argument("--no-figures", action="store_true", help="não gera as figuras")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    variant = layout.variant(cfg)
    if variant is not None:
        # Uma variante não tem análise própria: entra na seção exploratória da análise do perfil.
        from irisauth.models.variants import load_variant_config, variant_base_profile

        load_variant_config(args.config)  # confere a compatibilidade com o perfil antes de trocar
        cfg = load_config(variant_base_profile(cfg.config_path))
    setup_logging(logfile=common.e1_results_dir(cfg) / "e1_analysis.log")
    if variant is not None:
        log.info("--config é a variante %s: a análise roda sobre o perfil de base %s e a variante entra na seção "
                 "EXPLORATÓRIA (a decisão principal não muda)", variant, cfg.config_path)
    summary = analyse(cfg, folds=args.folds, n_boot=args.n_boot, figures=not args.no_figures)
    hyp = summary["hypothesis"]
    d = hyp["primary"]["decision"]
    if summary["aviso"]:
        print(f"ATENÇÃO: {summary['aviso']}")
    print(f"Folds: {hyp['folds_done']} de {hyp['folds_planned']}" + (" (PARCIAL)" if hyp["partial"] else ""))
    print(f"EER(A) − EER(B) = {fmt_num(d['estimate_pp'], 2)} p.p.; IC {fmt_num(100 * hyp['ci_level'], 0)}% = "
          f"[{fmt_num(d['ci_low_pp'], 2)}; {fmt_num(d['ci_high_pp'], 2)}] p.p.; δ = {fmt_num(hyp['delta_pp'], 2)} p.p.")
    print(f"Decisão: {hyp['conclusion']}")
    if (hyp.get("readings") or {}).get("superiority"):
        print(hyp["readings"]["superiority"])
    print(f"Saídas em: {common.e1_results_dir(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
