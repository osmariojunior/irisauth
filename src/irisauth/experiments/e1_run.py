"""Experimento E1: execução retomável da verificação em conjunto aberto (sistema A x sistema B).

    python -m irisauth.experiments.e1_run --config configs/full.yaml
    python -m irisauth.experiments.e1_run --config configs/full.yaml --folds 0 1
    python -m irisauth.experiments.e1_run --config configs/full.yaml --folds 0 --steps embed score_a score_b metrics
    python -m irisauth.experiments.e1_run --config configs/full.yaml --steps metrics latency --force
    python -m irisauth.experiments.e1_run --config configs/full.yaml --folds 2 --steps train --epochs 150 --extend
    python -m irisauth.experiments.e1_run --config configs/full.yaml --variant resnet50 --folds 0 --steps train
    python -m irisauth.experiments.e1_run --config configs/variants/resnet50.yaml     (o mesmo, pelo arquivo)

A repetição do experimento é o FOLD da validação cruzada por indivíduo (inteiro de 0 a
``n_folds - 1``; ``protocol.folds`` diz quais executar). Para cada fold, nesta ordem:

``train``      treina o sistema A (CNN + ArcFace), ``irisauth.models.train`` em subprocesso. SÓ roda quando
               pedida explicitamente em ``--steps``: o treino real é lançado à parte (ver
               ``docs/execucao_dados_reais.md``) e o ``e1_run`` nunca começa um treino por conta própria.
               Com ``--epochs N --extend`` estende um fold que terminou pelo limite de épocas (protocolo P4);
``embed``      extrai os embeddings de Thousand, Interval e Lamp, ``irisauth.models.embed``;
``score_a``    escores do sistema A (cosseno) em ``thousand_test_fold<K>``, ``interval_all`` e ``lamp_all``;
``score_a_all_epochs``  análise de sensibilidade declarada (F16): escores do teste do Thousand com o modelo
               escolhido entre TODAS as épocas (``warmup_best.keras`` quando o melhor do aquecimento tem EER de
               validação menor ou igual à do modelo do fold; senão é o próprio modelo do fold e nada é refeito);
``extract_b``  iris codes do open-iris para os três subconjuntos (UMA vez; não depende do fold);
               ``--workers`` fixa o número de processos (padrão: ``baseline.workers``);
``score_b``    escores do sistema B exatamente nos mesmos conjuntos de pares (desenho pareado);
``metrics``    métricas por sistema e conjunto de pares: EER, FNMR em FMR fixa, pontos da curva DET,
               contagens, taxa de falha de extração; política ``reject`` (principal) e ``omit``;
``latency``    latência por verificação dos dois sistemas nas MESMAS verificações (para o Wilcoxon
               pareado) e tamanho dos templates.

A etapa ``env`` (uma vez por execução) grava o relatório de ambiente ao lado dos resultados. Sem
``--steps`` rodam todas as etapas MENOS ``train``: o modelo do fold tem de existir.

Conferência do modelo (F1): antes de extrair embeddings, calcular escores ou medir latência, o modelo do
fold é conferido contra a configuração, a partição e os pares atuais
(``irisauth.models.train.assert_model_matches_partition``); um modelo de outra configuração ou partição é
recusado, nunca usado em silêncio. Os pares ``thousand_test_fold<K>`` têm de envolver exatamente os
indivíduos de teste da partição do fold.

Retomada: cada etapa confere se a sua saída já existe e corresponde às entradas
atuais (hashes do modelo, do manifesto, dos pares e dos códigos) e, nesse caso,
não refaz nada. ``--force`` refaz as etapas listadas em ``--steps`` (que passa a
ser obrigatório, para que ninguém descarte horas de treino/extração por engano).
Se uma etapa falha em um fold, o erro é registrado e a execução segue para o
próximo fold (exceto uma falha da etapa ``train``, que encerra a execução); o
código de saída é 1 se algum fold falhou.

Saídas (sempre dentro dos diretórios do perfil; fumaça e completo nunca se misturam):

* ``layout.e1_dir`` (``<artifacts>/e1/fold<K>/``): ``scores_cnn_<pairset>.npz``,
  ``scores_cnn_all_epochs_thousand_test_fold<K>.npz`` (só quando o aquecimento vence),
  ``latency_cnn_<dispositivo>_<pairset>.npz`` (além do modelo e dos embeddings gravados pelos módulos
  de ``irisauth.models``); ``layout.e1_primary_dir`` (o mesmo sem variante):
  ``scores_openiris_<pairset>.npz`` e ``latency_openiris_<pairset>.npz``;
* ``common.fold_results_dir`` (``<results>/e1/fold<K>/``): ``metrics_<sistema>_<pairset>.json``,
  ``det_<sistema>_<pairset>.csv``, ``metricas.csv``, ``latencia.json``, ``latencia_por_verificacao.csv``,
  ``steps.json``;
* ``<results>/e1/``: ``e1_run.log``, ``environment.json``, ``steps_global.json``, ``runs/run_<data>.json``,
  ``PERFIL.json``.

Variantes (EXPLORATÓRIAS; ``docs/variantes.md``): com ``--variant <nome>`` (ou o próprio arquivo
``configs/variants/<nome>.yaml`` em ``--config``) o ``e1_run`` executa só as etapas do sistema A
(``VARIANT_STEPS``: ``train`` quando pedida, ``embed``, ``score_a``, ``score_a_all_epochs``, ``metrics``,
``latency``) com as saídas em ``<artifacts>/e1_variantes/<nome>/fold<K>/`` e
``<results>/e1_variantes/<nome>/`` e o nome do sistema igual ao da variante. Partições, pares, iris codes e
escores do open-iris são os do perfil (lidos, nunca regravados); ``extract_b`` e ``score_b`` são recusadas.
As métricas da variante cobrem só a variante (as do open-iris são as do tratamento principal); a latência
mede só o sistema A e junta a medição do open-iris do principal quando ela existe para as mesmas
verificações. Tudo o que a variante grava leva ``exploratory: true``; nada disso altera a decisão principal.

A análise estatística fica em ``irisauth.experiments.e1_analysis`` e funciona com
qualquer subconjunto de folds já concluídos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

from irisauth.config import add_config_argument, cli_errors, environment_report, load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.common import SYSTEM_A, SYSTEM_B, SYSTEMS

log = logging.getLogger("irisauth.experiments.e1_run")

__all__ = [
    "STEPS", "FOLD_STEPS", "DEFAULT_STEPS", "VARIANT_STEPS", "VARIANT_MARKER", "run", "main", "latency_tasks", "tasks_fingerprint", "latency_file",
    "metrics_file", "check_test_pairset", "all_epochs_system", "all_epochs_selection",
]

FOLD_STEPS: tuple[str, ...] = (
    "train", "embed", "score_a", "score_a_all_epochs", "extract_b", "score_b", "metrics", "latency",
)
STEPS: tuple[str, ...] = ("env", *FOLD_STEPS)
# Sem --steps: tudo menos o treino (o treino real é lançado à parte; o e1_run nunca treina sozinho).
DEFAULT_STEPS: tuple[str, ...] = tuple(s for s in STEPS if s != "train")
# Com variante: só as etapas do sistema A (o sistema B é o do tratamento principal, nunca refeito).
VARIANT_STEPS: tuple[str, ...] = ("env", "train", "embed", "score_a", "score_a_all_epochs", "metrics", "latency")
VARIANT_MARKER = "VARIANTE.json"
EXPLORATORY_NOTE = (
    "variante exploratória do sistema A: reutiliza partições, pares e escores do open-iris do tratamento principal "
    "e não altera a decisão principal do E1 (cnn x openiris); nenhum teste de hipótese confirmatório"
)
# Etapas que carregam o TensorFlow (concorrem com um treino em andamento na mesma máquina).
TF_STEPS: tuple[str, ...] = ("embed", "score_a_all_epochs", "latency")
# Bloco X03 da extensão de 20/11/2026: numa variante de entrada segmentada (preprocess.input iris_crop ou iris_mask),
# estas etapas leem o cache de olho inteiro ou pré-processam a imagem bruta e dariam escores errados em silêncio.
SEGMENTED_REFUSED_STEPS: tuple[str, ...] = ("score_a_all_epochs", "latency")

MODEL_FILENAME = "model.keras"
META_FILENAME = "model_meta.json"
ALL_EPOCHS_SUFFIX = "_all_epochs"


# ----------------------------------------------------------------------------
# Registro das etapas
# ----------------------------------------------------------------------------

class StepLog:
    """Registro persistente do estado e da duração de cada etapa (``steps.json``).

    Uma etapa pulada (saída já existente) não apaga a duração registrada quando
    ela foi de fato executada; apenas atualiza ``last_checked_at``.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = common.read_json(self.path, default={"steps": {}}) or {"steps": {}}
        self.data.setdefault("steps", {})

    def record(self, step: str, status: str, seconds: float, detail: dict | None = None) -> dict:
        entry = dict(self.data["steps"].get(step, {}))
        now = common.now_iso()
        entry["last_status"] = status
        entry["last_checked_at"] = now
        if status == "skipped" and entry.get("status") in ("done", "partial"):
            entry["last_check_seconds"] = round(seconds, 3)
        else:
            entry.update(status=status, seconds=round(seconds, 3), finished_at=now)
            if detail is not None:
                entry["detail"] = detail
        self.data["steps"][step] = entry
        common.write_json(self.path, self.data)
        return entry


def _run_step(steplog: StepLog, name: str, func: Callable[[], tuple[str, dict]], prefix: str) -> str:
    """Executa uma etapa, mede o tempo e registra o estado. Propaga a exceção depois de registrá-la."""
    t0 = time.perf_counter()
    log.info("%s etapa %s: início (carga do sistema %s)", prefix, name, common.load_average())
    try:
        status, detail = func()
    except BaseException as exc:
        seconds = time.perf_counter() - t0
        steplog.record(name, "failed", seconds, {"error": f"{type(exc).__name__}: {exc}"})
        log.error("%s etapa %s: FALHOU após %.1f s: %s: %s", prefix, name, seconds, type(exc).__name__, exc)
        raise
    seconds = time.perf_counter() - t0
    steplog.record(name, status, seconds, detail)
    log.info("%s etapa %s: %s em %.1f s", prefix, name,
             {"done": "concluída", "skipped": "já estava pronta (nada refeito)", "partial": "PARCIAL"}.get(status, status),
             seconds)
    return status


def _prefix(fold: int) -> str:
    return f"[{layout.rep_tag(fold)}]"


# ----------------------------------------------------------------------------
# Modelo do fold e conferências de partição (F1)
# ----------------------------------------------------------------------------

def _python() -> str:
    return sys.executable


def _model_files(cfg, fold: int) -> tuple[Path, Path]:
    model_dir = layout.e1_dir(cfg, fold)
    return model_dir / MODEL_FILENAME, model_dir / META_FILENAME


def _train_hint(fold: int) -> str:
    return (
        f"o treino é lançado à parte (README.md, Início rápido): python -m irisauth.models.train --config <yaml> "
        f"--fold {fold}, ou python -m irisauth.experiments.e1_run --config <yaml> --folds {fold} --steps train"
    )


def _load_model_meta(cfg, fold: int) -> dict:
    """Lê ``model_meta.json`` do fold (sem conferir a impressão digital) e confere o perfil."""
    model_path, meta_path = _model_files(cfg, fold)
    if not model_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"modelo do fold {fold} não encontrado em {model_path.parent}; {_train_hint(fold)}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("profile") not in (None, cfg.profile):
        raise common.ProfileMismatchError(
            f"o modelo em {model_path.parent} foi treinado no perfil {meta.get('profile')!r}, "
            f"mas a configuração atual é do perfil {cfg.profile!r}"
        )
    return meta


def _read_model_meta(cfg, fold: int) -> dict:
    """Metadados do modelo do fold, CONFERIDOS contra a configuração, a partição e os pares atuais (F1).

    Falha (``RuntimeError``) se o modelo foi treinado com outra configuração, outra partição ou outros
    pares de validação: nenhum escore é calculado com um modelo que não passe aqui.
    """
    from irisauth.models.train import assert_model_matches_partition

    meta = _load_model_meta(cfg, fold)
    return assert_model_matches_partition(cfg, fold, meta)


def check_test_pairset(cfg, fold: int, pairs) -> None:
    """Confere que ``thousand_test_fold<K>`` envolve EXATAMENTE os indivíduos de teste da partição do fold.

    ``RuntimeError`` com as duas saídas se divergir (pares de outra partição ou de outro fold).
    """
    fold = layout.check_fold(cfg, fold)
    split = layout.load_split(cfg, fold)
    meta = pairs.meta or {}
    if meta.get("fold") not in (None, fold) or meta.get("part") not in (None, "test"):
        raise RuntimeError(
            f"{pairs.name}: os metadados dizem fold {meta.get('fold')!r}, parte {meta.get('part')!r}; esperado fold "
            f"{fold}, parte 'test'"
        )
    expected = sorted(str(s) for s in split["test_subjects"])
    found = sorted({str(s) for s in pairs.subjects})
    if found != expected:
        extra = sorted(set(found) - set(expected))
        missing = sorted(set(expected) - set(found))
        raise RuntimeError(
            f"{pairs.name}: os indivíduos dos pares ({len(found)}) não são os indivíduos de teste do fold {fold} em "
            f"{layout.split_path(cfg, fold)} ({len(expected)}; a mais: {extra[:3]}, faltando: {missing[:3]}). "
            "Saídas: (1) restaure a partição e os pares com que o modelo e os escores foram feitos; ou (2) refaça "
            "partições e pares com python -m irisauth.data.prepare --config <yaml> --force (isso obriga a "
            "retreinar todos os folds)."
        )


def _training_lock(cfg) -> dict:
    """Estado da trava do treino (``{"held": bool, "holder": {...}}``), sem criar nem alterar nada."""
    from irisauth.models.train import lock_status

    try:
        return lock_status(cfg)
    except OSError:
        return {"held": False, "holder": {}}


# ----------------------------------------------------------------------------
# Etapas do sistema A
# ----------------------------------------------------------------------------

def step_train(cfg, fold: int, force: bool, epochs: int | None, device: str | None,
               extend: bool = False) -> tuple[str, dict]:
    """Treina (ou confere) o modelo do fold. Só é chamada quando ``train`` foi pedida em ``--steps``.

    Com o modelo pronto e sem ``force``/``extend``, o modelo é conferido como o comando de treino o
    conferiria (impressão digital e limite de épocas, ``irisauth.models.train.check_finished_model``):
    igual = ``skipped``; diferente = ERRO (nunca reaproveitado em silêncio). Com ``extend`` e um modelo
    que terminou pelo limite, o treino é estendido até ``epochs`` (protocolo P4).
    """
    from irisauth.models import train as train_mod

    model_path, meta_path = _model_files(cfg, fold)
    requested = int(epochs) if epochs is not None else int(cfg.train.epochs)
    if model_path.is_file() and meta_path.is_file() and not force:
        meta = _load_model_meta(cfg, fold)
        if not (extend and train_mod.extension_possible(meta, requested)):
            meta = train_mod.check_finished_model(cfg, fold, epochs=requested, meta=meta)
            return "skipped", _train_detail(meta)
    command = [_python(), "-m", "irisauth.models.train", "--config", str(cfg.config_path), "--fold", str(int(fold))]
    if epochs is not None:
        command += ["--epochs", str(int(epochs))]
    if force:
        command.append("--force")
    if extend:
        command.append("--extend")
    if device:
        command += ["--device", device]
    common.run_command(command, cwd=cfg.project_root)
    return "done", _train_detail(_read_model_meta(cfg, fold))


def _train_detail(meta: dict) -> dict:
    keys = ("fold", "fold_seed", "best_epoch", "epochs_run", "epochs_max", "stop_reason", "val_eer", "train_seconds",
            "seconds_per_epoch_train_mean", "model_sha256", "fingerprint", "extensions")
    detail = {k: meta.get(k) for k in keys}
    detail["device"] = (meta.get("device") or {}).get("device")
    return detail


def _npz_meta(path: Path) -> dict:
    try:
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["meta"])) if "meta" in data.files else {}
    except (OSError, ValueError, KeyError):
        return {}


def _embeddings_current(cfg, fold: int, dataset: str, model_sha: str) -> bool:
    path = layout.embeddings_path(cfg, fold, dataset)
    if not path.is_file():
        return False
    meta = _npz_meta(path)
    return (
        meta.get("fold") == fold
        and meta.get("model_sha256") == model_sha
        and meta.get("manifest_sha256") == layout.file_sha256(layout.manifest_path(cfg, dataset))
    )


def step_embed(cfg, fold: int, force: bool, device: str | None) -> tuple[str, dict]:
    model_meta = _read_model_meta(cfg, fold)
    model_sha = layout.file_sha256(_model_files(cfg, fold)[0])
    if model_meta.get("model_sha256") not in (None, model_sha):
        raise RuntimeError(
            f"{_model_files(cfg, fold)[0]} não é o arquivo descrito em {META_FILENAME} (model_sha256); restaure o par "
            "original ou treine de novo"
        )
    detail: dict = {}
    ran = False
    fora = _x03_bases_fora(cfg)  # X03, AJUSTE de 21/11/2026: vazio sem entrada segmentada
    for dataset in common.E1_DATASETS:
        if dataset in fora:  # X03, AJUSTE de 21/11/2026: base fora pelo X02 (seções 4.3 e 9.4), sem embedding
            detail[dataset] = {"fora_da_avaliacao_x03": fora[dataset]["motivo"]}
            log.warning("%s %s fora da avaliação do X03 pelo resumo do X02 (%s): sem embedding", _prefix(fold),
                        dataset, fora[dataset]["motivo"])
            continue
        if not force and _embeddings_current(cfg, fold, dataset, model_sha):
            detail[dataset] = "atual"
            continue
        command = [_python(), "-m", "irisauth.models.embed", "--config", str(cfg.config_path),
                   "--fold", str(int(fold)), "--dataset", dataset]
        if force:
            command.append("--force")
        if device:
            command += ["--device", device]
        common.run_command(command, cwd=cfg.project_root)
        if not _embeddings_current(cfg, fold, dataset, model_sha):
            raise RuntimeError(f"embeddings de {dataset} (fold {fold}) não conferem com o modelo/manifesto atuais")
        meta = _npz_meta(layout.embeddings_path(cfg, fold, dataset))
        detail[dataset] = {"n_images": meta.get("n_images"), "seconds": meta.get("seconds"),
                           "device": meta.get("device")}
        ran = True
    return ("done" if ran else "skipped"), detail


def _exploratory_fields(cfg) -> dict:
    """``{"exploratory": True, "exploratory_note": ...}`` com variante; vazio no tratamento principal."""
    if layout.variant(cfg) is None:
        return {}
    return {"exploratory": True, "exploratory_note": EXPLORATORY_NOTE}


def _score_meta(cfg, fold: int, name: str, dataset: str, score: np.ndarray, pairs, rows: np.ndarray,
                dim: int, itemsize: int) -> dict:
    nan = np.isnan(score)
    genuine = pairs.label == 1
    return {
        "pairset": name,
        "dataset": dataset,
        "fold": int(fold),
        "fold_seed": layout.fold_seed(cfg, fold),
        "variant": layout.variant(cfg),
        **_exploratory_fields(cfg),
        "profile": cfg.profile,
        "score_convention": "similaridade do cosseno entre embeddings L2-normalizados; NaN = sem embedding",
        "n_pairs": int(score.shape[0]),
        "n_genuine": int(genuine.sum()),
        "n_impostor": int((~genuine).sum()),
        "n_nan": int(nan.sum()),
        "n_nan_genuine": int((nan & genuine).sum()),
        "n_nan_impostor": int((nan & ~genuine).sum()),
        "n_images": int(len(rows)),
        "n_images_without_template": int(np.count_nonzero(rows < 0)),
        "embedding_dim": int(dim),
        "template_bytes": int(dim * itemsize),
        "pairs_sha256": layout.file_sha256(layout.pairs_path(cfg, name)),
        "created_at": common.now_iso(),
    }


def step_score_a(cfg, fold: int, force: bool) -> tuple[str, dict]:
    from irisauth.models.embed import load_embeddings
    from irisauth.models.scoring import cosine_pair_scores

    model_meta = _read_model_meta(cfg, fold)
    model_sha = model_meta.get("model_sha256")
    system = layout.system_a_name(cfg)
    detail: dict = {}
    ran = False
    loaded: dict[str, tuple] = {}
    fora = _x03_bases_fora(cfg)  # X03, AJUSTE de 21/11/2026: vazio sem entrada segmentada
    for name in common.e1_pairsets(cfg, fold):
        dataset = layout.pairset_dataset(name)
        if dataset in fora:  # X03, AJUSTE de 21/11/2026: base fora pelo X02 (seções 4.3 e 9.4), sem score_a
            detail[name] = {"fora_da_avaliacao_x03": fora[dataset]["motivo"]}
            continue
        pairs = layout.load_pairs(cfg, name)
        if dataset == "thousand":
            check_test_pairset(cfg, fold, pairs)
        emb_path = layout.embeddings_path(cfg, fold, dataset)
        if not emb_path.is_file():
            raise FileNotFoundError(f"embeddings não encontrados: {emb_path}; execute a etapa embed")
        emb_sha = layout.file_sha256(emb_path)
        pairs_sha = layout.file_sha256(layout.pairs_path(cfg, name))
        out = common.scores_file(cfg, fold, system, name)
        if out.is_file() and not force:
            meta = _npz_meta(out)
            if (meta.get("embeddings_sha256") == emb_sha and meta.get("pairs_sha256") == pairs_sha
                    and meta.get("model_sha256") == model_sha and meta.get("fold") == fold):
                detail[name] = "atual"
                continue
        if dataset not in loaded:
            loaded[dataset] = load_embeddings(cfg, fold, dataset)
        ids, emb, emb_meta = loaded[dataset]
        if emb_meta.get("profile") not in (None, cfg.profile):
            raise common.ProfileMismatchError(f"{emb_path} pertence ao perfil {emb_meta.get('profile')!r}")
        if emb_meta.get("model_sha256") != model_sha:
            raise RuntimeError(
                f"{emb_path} foi extraído com outro modelo (model_sha256 {str(emb_meta.get('model_sha256'))[:12]}..., "
                f"modelo atual {str(model_sha)[:12]}...); refaça a etapa embed"
            )
        t0 = time.perf_counter()
        score = cosine_pair_scores(emb, ids, pairs)
        seconds = time.perf_counter() - t0
        rows = pairs.align(ids)
        meta = {
            "system": system,
            **_score_meta(cfg, fold, name, dataset, score, pairs, rows, emb.shape[1], emb.dtype.itemsize),
            "embeddings_file": str(emb_path),
            "embeddings_sha256": emb_sha,
            "model_sha256": model_sha,
            "model_fingerprint": model_meta.get("fingerprint"),
            "seconds": round(seconds, 3),
        }
        common.save_scores(out, score, meta)
        detail[name] = {"n_pairs": meta["n_pairs"], "n_nan": meta["n_nan"], "seconds": meta["seconds"]}
        log.info("%s %s: %d pares do sistema A em %.1f s -> %s", _prefix(fold), name, meta["n_pairs"], seconds, out)
        ran = True
    return ("done" if ran else "skipped"), detail


# ----------------------------------------------------------------------------
# Sensibilidade (F16): seleção do modelo entre todas as épocas
# ----------------------------------------------------------------------------

def all_epochs_system(cfg) -> str:
    """Nome do sistema A da análise de sensibilidade "seleção entre todas as épocas" (``cnn_all_epochs``)."""
    return layout.system_a_name(cfg) + ALL_EPOCHS_SUFFIX


def all_epochs_selection(meta: dict) -> dict:
    """Qual modelo a regra alternativa "menor EER de validação entre TODAS as épocas" escolhe.

    Regra (definida antes de qualquer escore de teste): o melhor modelo do aquecimento
    (``warmup_best.keras``) quando a sua EER de validação é MENOR OU IGUAL à do modelo do fold
    (empate: a época mais antiga, a mesma convenção da contabilidade do treino, que só troca de
    modelo com melhora estrita); senão, o próprio modelo do fold. Um treino que terminou no
    aquecimento (``selected_during_warmup``) já usa o melhor do aquecimento.
    """
    primary = {"source": "primary", "model_file": MODEL_FILENAME, "epoch": meta.get("best_epoch"),
               "val_eer": meta.get("val_eer_during_training", meta.get("val_eer"))}
    warm_eer, warm_file = meta.get("warmup_best_val_eer"), meta.get("warmup_best_file")
    if meta.get("selected_during_warmup") or warm_eer is None or warm_file in (None, MODEL_FILENAME):
        return primary
    if primary["val_eer"] is not None and float(warm_eer) <= float(primary["val_eer"]):
        return {"source": "warmup", "model_file": warm_file, "epoch": meta.get("warmup_best_epoch"),
                "val_eer": float(warm_eer), "primary_epoch": primary["epoch"], "primary_val_eer": primary["val_eer"]}
    return primary


def _embed_with_model_file(cfg, fold: int, model_file: str, out: Path, device: str | None) -> Path:
    """Embeddings das imagens de ``thousand_test_fold<K>`` com outro arquivo de modelo do fold (subprocesso).

    Mesmo pré-processamento e mesmo cache do sistema A. DEVE ser a primeira coisa a usar o TensorFlow no
    processo (é chamada pelo ``main`` com ``--embed-model``).
    """
    from irisauth.config import configure_tensorflow

    fold = layout.check_fold(cfg, fold)
    model_path = layout.e1_dir(cfg, fold) / model_file
    if not model_path.is_file():
        raise FileNotFoundError(f"modelo não encontrado: {model_path}")
    tf_info = configure_tensorflow(cfg, device=device)
    import keras

    from irisauth.data.preprocess import load_cache
    from irisauth.models.embedder import IrisEmbedder

    pre = cfg.preprocess
    batch_size = int(cfg.train.get("eval_batch_size", 64))
    model = keras.saving.load_model(model_path, compile=False)
    embedder = IrisEmbedder(model, height=int(pre.height), width=int(pre.width), pad_value=int(pre.pad_value),
                            batch_size=batch_size)
    pairs = layout.load_pairs(cfg, layout.thousand_pairset_name("test", fold))
    images, cache_ids = load_cache(cfg, "thousand")
    position = {image_id: i for i, image_id in enumerate(cache_ids)}
    ids = [str(i) for i in pairs.image_ids]
    missing = [i for i in ids if i not in position]
    if missing:
        raise RuntimeError(f"{len(missing)} imagens de {pairs.name} não estão no cache (ex.: {missing[0]})")
    rows = np.array([position[i] for i in ids], dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    batch = np.empty((rows.size,) + tuple(images.shape[1:]), dtype=np.uint8)
    batch[order] = np.asarray(images[rows[order]])
    t0 = time.perf_counter()
    emb = embedder.embed_preprocessed(batch, batch_size=batch_size)
    if not np.all(np.isfinite(emb)):
        raise RuntimeError(f"embeddings de {model_path} com valores não finitos")
    meta = {"fold": fold, "model_file": model_file, "model_sha256": layout.file_sha256(model_path),
            "device": tf_info["device"], "seconds": round(time.perf_counter() - t0, 3), "profile": cfg.profile}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, image_ids=np.asarray(ids, dtype=np.str_), embeddings=emb.astype(np.float32),
                        meta=np.asarray(json.dumps(meta)))
    return out


def step_score_a_all_epochs(cfg, fold: int, force: bool, device: str | None) -> tuple[str, dict]:
    """Escores de sensibilidade "seleção entre todas as épocas" no teste do Thousand (F16; só registro)."""
    from irisauth.models.scoring import cosine_pair_scores

    model_meta = _read_model_meta(cfg, fold)
    selection = all_epochs_selection(model_meta)
    name = layout.thousand_pairset_name("test", fold)
    detail: dict = {"selection": selection, "pairset": name}
    if selection["source"] == "primary":
        detail["note"] = "a regra entre todas as épocas escolhe o próprio modelo do fold; a análise usa os escores principais"
        return "skipped", detail
    pairs = layout.load_pairs(cfg, name)
    check_test_pairset(cfg, fold, pairs)
    model_path = layout.e1_dir(cfg, fold) / selection["model_file"]
    if not model_path.is_file():
        raise FileNotFoundError(f"{model_path} não encontrado: a análise de sensibilidade precisa do melhor do aquecimento")
    model_sha = layout.file_sha256(model_path)
    pairs_sha = layout.file_sha256(layout.pairs_path(cfg, name))
    system = all_epochs_system(cfg)
    out = common.scores_file(cfg, fold, system, name)
    if out.is_file() and not force:
        meta = _npz_meta(out)
        if (meta.get("model_sha256") == model_sha and meta.get("pairs_sha256") == pairs_sha
                and meta.get("primary_model_sha256") == model_meta.get("model_sha256")):
            detail["status"] = "atual"
            return "skipped", detail
    with tempfile.TemporaryDirectory(prefix="irisauth_e1_all_epochs_") as tmp:
        tmp_out = Path(tmp) / "embeddings.npz"
        command = [_python(), "-m", "irisauth.experiments.e1_run", "--config", str(cfg.config_path),
                   "--embed-model", selection["model_file"], "--fold", str(int(fold)), "--out", str(tmp_out)]
        if device:
            command += ["--device", device]
        common.run_command(command, cwd=cfg.project_root)
        with np.load(tmp_out, allow_pickle=False) as data:
            ids, emb = data["image_ids"], data["embeddings"]
            emb_meta = json.loads(str(data["meta"]))
    if emb_meta.get("model_sha256") != model_sha:
        raise RuntimeError(f"{model_path} mudou durante a extração dos embeddings")
    score = cosine_pair_scores(emb, ids, pairs)
    rows = pairs.align(ids)
    meta = {
        "system": system,
        **_score_meta(cfg, fold, name, "thousand", score, pairs, rows, emb.shape[1], emb.dtype.itemsize),
        "analysis": "sensibilidade: modelo escolhido entre todas as épocas (F16)",
        "selection": selection,
        "model_file": selection["model_file"],
        "model_sha256": model_sha,
        "primary_model_sha256": model_meta.get("model_sha256"),
        "model_fingerprint": model_meta.get("fingerprint"),
        "embedding_device": emb_meta.get("device"),
        "seconds": emb_meta.get("seconds"),
    }
    common.save_scores(out, score, meta)
    detail.update(n_pairs=meta["n_pairs"], file=str(out))
    log.info("%s sensibilidade (todas as épocas): %s da época %s (EER de validação %.4f) -> %s", _prefix(fold),
             selection["model_file"], selection["epoch"], selection["val_eer"], out)
    return "done", detail


# ----------------------------------------------------------------------------
# Etapas do sistema B
# ----------------------------------------------------------------------------

def _codes_current(cfg, dataset: str) -> tuple[bool, dict, str]:
    """``(atual, metadados, motivo)`` de ``codes.npz`` em relação ao manifesto atual do subconjunto."""
    from irisauth.baseline.codes import codes_file

    path = codes_file(cfg, dataset, SYSTEM_B)
    if not path.is_file():
        return False, {}, "codes.npz ainda não existe"
    meta = _npz_meta(path)
    if meta.get("limit") is not None:
        return False, meta, f"codes.npz parcial (extração com --limit {meta.get('limit')})"
    manifest = layout.load_manifest(cfg, dataset)
    if meta.get("image_ids_sha256") not in (None, layout.ids_sha256(manifest["image_id"].tolist())):
        return False, meta, "codes.npz cobre outras imagens que o manifesto atual"
    if meta.get("manifest_sha256") != layout.file_sha256(layout.manifest_path(cfg, dataset)):
        # F11: mesmas imagens, outro arquivo de manifesto (ex.: coluna content_sha256 acrescentada). A extração
        # reconhece o caso e só reescreve os metadados de codes.npz, sem reprocessar imagens.
        return False, meta, ("os metadados de codes.npz citam outro arquivo de manifesto (mesmas imagens); a extração "
                             "só atualiza os metadados")
    return True, meta, "atual"


def step_extract_b(cfg, force: bool, workers: int | None = None) -> tuple[str, dict]:
    from irisauth.baseline.codes import load_codes
    from irisauth.baseline.extract import extract_dataset

    detail: dict = {}
    ran = False
    for dataset in common.E1_DATASETS:
        current, meta, reason = _codes_current(cfg, dataset)
        if current and not force:
            detail[dataset] = {"status": "atual", "n_images": meta.get("n_images"), "n_failed": meta.get("n_failed"),
                               "failure_rate": meta.get("failure_rate")}
            continue
        log.info("[global] open-iris em %s: %s", dataset, reason if not force else "--force")
        t0 = time.perf_counter()
        path = extract_dataset(cfg, dataset, force=force, workers=workers)
        seconds = time.perf_counter() - t0
        current, meta, reason = _codes_current(cfg, dataset)
        if not current:
            raise RuntimeError(f"{path} não corresponde ao manifesto atual de {dataset}: {reason}")
        codes = load_codes(path)
        detail[dataset] = {"status": "extraído", "n_images": len(codes), "n_failed": codes.n_failed,
                           "failure_rate": codes.failure_rate, "seconds": round(seconds, 1),
                           "workers": meta.get("workers"), "metadata_refreshed": bool(meta.get("metadata_refreshed_utc"))}
        ran = True
    return ("done" if ran else "skipped"), detail


def step_score_b(cfg, fold: int, force: bool) -> tuple[str, dict]:
    from irisauth.baseline import score as bscore

    detail: dict = {}
    ran = False
    for name in common.e1_pairsets(cfg, fold):
        if layout.pairset_dataset(name) == "thousand":
            check_test_pairset(cfg, fold, layout.load_pairs(cfg, name))
        target = common.scores_file(cfg, fold, SYSTEM_B, name)
        before = target.stat().st_mtime_ns if target.is_file() else None
        # score_pairset confere pares, códigos e parâmetros do casador e só recalcula se algo mudou.
        bscore.score_pairset(cfg, name, fold=fold, system=SYSTEM_B, force=force)
        was_current = before is not None and target.stat().st_mtime_ns == before
        meta = _npz_meta(target)
        if not meta.get("codes_complete", False):
            raise RuntimeError(f"{target}: escores calculados com codes.npz parcial; refaça a etapa extract_b")
        detail[name] = "atual" if was_current else {
            "n_pairs": meta.get("n_pairs"), "n_nan_genuine": meta.get("n_nan_genuine"),
            "n_nan_impostor": meta.get("n_nan_impostor"), "seconds": meta.get("seconds"),
        }
        ran = ran or not was_current
    return ("done" if ran else "skipped"), detail


# ----------------------------------------------------------------------------
# Métricas por fold
# ----------------------------------------------------------------------------

def _systems(cfg) -> tuple[str, ...]:
    """Sistemas com métricas nesta execução: ``cnn`` e o open-iris; com variante, só a variante.

    As métricas do open-iris pertencem ao tratamento principal (``<results>/e1/``); uma variante não as
    regrava no seu diretório de resultados.
    """
    if layout.variant(cfg) is not None:
        return (layout.system_a_name(cfg),)
    return layout.system_a_name(cfg), SYSTEM_B


def _template_bytes(cfg, system: str, dataset: str, score_meta: dict) -> int | None:
    if not layout.is_baseline_system(system):
        value = score_meta.get("template_bytes")
        return int(value) if value is not None else None
    from irisauth.baseline.latency import template_size

    return int(template_size(cfg, dataset, SYSTEM_B)["total_bytes"])


def _write_det(path: Path, score: np.ndarray, label: np.ndarray, max_points: int) -> None:
    from irisauth.metrics import biometric

    genuine, impostor = biometric.split_scores(score, label)
    rows = []
    for policy in ("reject", "omit"):
        try:
            det = biometric.det_points(genuine, impostor, policy, max_points=max_points)
        except ValueError:
            continue
        for thr, fmr, fnmr in zip(det["thresholds"], det["fmr"], det["fnmr"]):
            if not (np.isfinite(fmr) and np.isfinite(fnmr)):
                continue
            rows.append({"nan_policy": policy, "threshold": "inf" if np.isinf(thr) else float(thr),
                         "fmr": float(fmr), "fnmr": float(fnmr)})
    common.write_csv(path, rows, ["nan_policy", "threshold", "fmr", "fnmr"])


def _system_label(system: str) -> str:
    if layout.is_baseline_system(system):
        return common.SYSTEM_LABELS.get(system, system)
    if system == SYSTEM_A:
        return common.SYSTEM_LABELS[SYSTEM_A]
    return f"A: variante {system} (exploratória)"


def compute_metrics(cfg, fold: int, system: str, name: str, settings: dict) -> dict:
    """Métricas de um sistema em um conjunto de pares (dicionário gravado em ``metrics_<sistema>_<pairset>.json``)."""
    path = common.scores_file(cfg, fold, system, name)
    score, score_meta = common.load_scores(path)
    pairs = layout.load_pairs(cfg, name)
    if score.shape[0] != pairs.n_pairs:
        raise RuntimeError(f"{path}: {score.shape[0]} escores para {pairs.n_pairs} pares (arquivo desatualizado?)")
    pairs_sha = layout.file_sha256(layout.pairs_path(cfg, name))
    if score_meta.get("pairs_sha256") not in (None, pairs_sha):
        raise RuntimeError(f"{path} foi calculado com outra versão do conjunto de pares {name}; refaça os escores")
    dataset = layout.pairset_dataset(name)
    evaluation = common.evaluate_scores(score, pairs.label, settings["fmr_targets"])
    n_images = score_meta.get("n_images", len(pairs.image_ids))
    n_failed = score_meta.get("n_images_without_template")
    info = common.profile_info(cfg)
    return {
        "experiment": "E1",
        "profile": info["profile"],
        "synthetic_data": info["synthetic"],
        "aviso": info["warning"],
        "fold": int(fold),
        "fold_seed": layout.fold_seed(cfg, fold),
        "system": system,
        "system_label": _system_label(system),
        **({"variant": layout.variant(cfg), **_exploratory_fields(cfg)} if layout.variant(cfg) else {}),
        "pairset": name,
        "dataset": dataset,
        "primary_nan_policy": settings["nan_policy"],
        "score_convention": "similaridade; aceitar se escore >= limiar; NaN = comparação impossível",
        "n_pairs": evaluation["n_pairs"],
        "n_genuine": evaluation["n_genuine"],
        "n_impostor": evaluation["n_impostor"],
        "n_subjects": int(len(pairs.subjects)),
        "failure_to_extract": {
            "n_images": int(n_images),
            "n_images_without_template": None if n_failed is None else int(n_failed),
            "rate": None if n_failed is None or not n_images else float(n_failed) / float(n_images),
            "n_genuine_not_compared": evaluation["n_nan_genuine"],
            "n_impostor_not_compared": evaluation["n_nan_impostor"],
            "rate_genuine_not_compared": evaluation["n_nan_genuine"] / max(evaluation["n_genuine"], 1),
            "rate_impostor_not_compared": evaluation["n_nan_impostor"] / max(evaluation["n_impostor"], 1),
        },
        "template_bytes": _template_bytes(cfg, system, dataset, score_meta),
        "metrics": evaluation["policies"],
        "det_file": f"det_{system}_{name}.csv",
        "scores_file": str(path),
        "scores_sha256": layout.file_sha256(path),
        "pairs_sha256": pairs_sha,
        "created_at": common.now_iso(),
    }


def _metric_rows(payload: dict, settings: dict) -> list[dict]:
    rows = []
    names = common.metric_keys(settings["fmr_targets"])
    for policy, summary in payload["metrics"].items():
        evaluation = {"policies": {policy: summary}}
        for metric in names:
            rows.append({
                "fold": payload["fold"], "pairset": payload["pairset"], "dataset": payload["dataset"],
                "system": payload["system"], "nan_policy": policy, "metric": metric,
                "value": common.metric_value(evaluation, policy, metric),
                "n_genuine": payload["n_genuine"], "n_impostor": payload["n_impostor"],
                "n_genuine_not_compared": payload["failure_to_extract"]["n_genuine_not_compared"],
                "n_impostor_not_compared": payload["failure_to_extract"]["n_impostor_not_compared"],
                "failure_to_extract_rate": payload["failure_to_extract"]["rate"],
            })
    return rows


def metrics_file(cfg, fold: int, system: str, pairset: str) -> Path:
    """``metrics_<sistema>_<pairset>.json`` do fold, em ``common.fold_results_dir``."""
    return common.fold_results_dir(cfg, fold) / f"metrics_{system}_{pairset}.json"


def step_metrics(cfg, fold: int, force: bool) -> tuple[str, dict]:
    settings = common.e1_settings(cfg)
    out_dir = common.fold_results_dir(cfg, fold)
    detail: dict = {}
    rows: list[dict] = []
    ran = False
    missing: list[str] = []
    fora = _x03_bases_fora(cfg)  # X03, AJUSTE de 21/11/2026: vazio sem entrada segmentada
    for name in common.e1_pairsets(cfg, fold):
        if layout.pairset_dataset(name) in fora:  # X03, AJUSTE de 21/11/2026: base fora pelo X02, sem métrica
            detail[name] = {"fora_da_avaliacao_x03": fora[layout.pairset_dataset(name)]["motivo"]}
            continue
        for system in _systems(cfg):
            scores = common.scores_file(cfg, fold, system, name)
            if not scores.is_file():
                missing.append(f"{system}/{name}")
                continue
            out = metrics_file(cfg, fold, system, name)
            det = out_dir / f"det_{system}_{name}.csv"
            saved = common.read_json(out)
            fresh = (
                saved is not None and det.is_file() and not force
                and saved.get("fold") == fold
                and saved.get("scores_sha256") == layout.file_sha256(scores)
                and saved.get("pairs_sha256") == layout.file_sha256(layout.pairs_path(cfg, name))
                and [p["fmr_target"] for p in saved["metrics"]["reject"]["fnmr_at_fmr"]]
                == [float(t) for t in settings["fmr_targets"]]
            )
            if fresh:
                payload = saved
            else:
                payload = compute_metrics(cfg, fold, system, name, settings)
                score, _ = common.load_scores(scores)
                _write_det(det, score, layout.load_pairs(cfg, name).label, int(settings["det_max_points"]))
                common.write_json(out, payload)
                ran = True
            rows.extend(_metric_rows(payload, settings))
            primary = payload["metrics"][settings["nan_policy"]]
            detail[f"{system}/{name}"] = {"eer": primary["eer"],
                                          "failure_to_extract_rate": payload["failure_to_extract"]["rate"]}
            log.info("%s %s em %s: EER (%s) = %s%% | falha de extração: %s%% das imagens",
                     _prefix(fold), common.SYSTEM_SHORT.get(system, system), name, settings["nan_policy"],
                     common.fmt_pct(primary["eer"]), common.fmt_pct(payload["failure_to_extract"]["rate"]))
    if not rows:
        raise FileNotFoundError(f"nenhum arquivo de escores do fold {fold}; execute score_a e score_b")
    common.write_csv(out_dir / "metricas.csv", rows)
    if missing:
        log.warning("%s escores ausentes (métricas parciais): %s", _prefix(fold), ", ".join(missing))
        detail["missing"] = missing
        return "partial", detail
    return ("done" if ran else "skipped"), detail


# ----------------------------------------------------------------------------
# Latência e tamanho do template
# ----------------------------------------------------------------------------

def latency_file(cfg, fold: int, system: str, pairset: str, device: str | None = None) -> Path:
    """``latency_<system>[_<dispositivo>]_<pairset>.npz`` do fold.

    Sistema A: em ``layout.e1_dir``; open-iris: em ``layout.e1_primary_dir`` (como os escores do
    baseline, não se duplica por variante).
    """
    middle = f"{system}_{device}" if device else system
    base = layout.e1_primary_dir(cfg, fold) if layout.is_baseline_system(system) else layout.e1_dir(cfg, fold)
    return base / f"latency_{middle}_{pairset}.npz"


def latency_tasks(cfg, pairset: str, n: int, sampling_seed: int) -> list[dict]:
    """Verificações (sonda, cadastrada) sorteadas de ``pairset``, com os caminhos das imagens.

    Usa o sorteio determinístico de ``irisauth.baseline.latency.sample_verification_pairs``
    (metade genuínas), de modo que os dois sistemas são medidos nas mesmas verificações.
    ``sampling_seed`` é a semente do SORTEIO (``e1.latency.seed``), não a do fold.
    """
    from irisauth.baseline.latency import sample_verification_pairs

    dataset = layout.pairset_dataset(pairset)
    manifest = layout.load_manifest(cfg, dataset).set_index("image_id")
    pairs = sample_verification_pairs(cfg, pairset, int(n), int(sampling_seed))

    def item(image_id: str) -> dict:
        row = manifest.loc[image_id]
        return {"image_id": image_id, "path": str(layout.image_path(cfg, row["rel_path"])),
                "class_id": str(row["class_id"])}

    return [{"probe": item(a), "enrolled": item(b)} for a, b in pairs]


def tasks_fingerprint(tasks: list[dict], warmup: int) -> str:
    """Identifica a lista de verificações + aquecimento (para saber se uma medição pode ser reaproveitada)."""
    h = hashlib.sha256()
    for task in tasks:
        h.update(f"{task['probe']['image_id']}|{task['enrolled']['image_id']}\n".encode("utf-8"))
    h.update(f"warmup={int(warmup)}".encode("utf-8"))
    return h.hexdigest()


def _wait_until_idle(context: str, lat: dict) -> list[float] | None:
    """Espera a máquina ficar ociosa antes de medir latência e devolve a carga média no início da medição.

    A etapa de latência roda logo depois de etapas pesadas (extração, casamento, treino); a carga média de
    1 minuto demora a cair. Espera-se até ``e1.latency.idle_wait_s`` segundos pela carga ficar abaixo de
    ``e1.latency.max_load_fraction`` x número de CPUs. Se não ficar, a medição é feita mesmo assim, com um
    aviso (a análise repete o aviso a partir da carga gravada nos metadados).
    """
    cpus = os.cpu_count() or 1
    limit = float(lat["max_load_fraction"]) * cpus
    deadline = time.monotonic() + float(lat["idle_wait_s"])
    load = common.load_average()
    waited = False
    while load and load[0] > limit and time.monotonic() < deadline:
        if not waited:
            log.info("%s: aguardando a máquina ficar ociosa (carga %.1f > %.1f; espera máxima %s s)",
                     context, load[0], limit, lat["idle_wait_s"])
            waited = True
        time.sleep(5.0)
        load = common.load_average()
    if load and load[0] > limit:
        log.warning("%s: máquina OCUPADA (carga %.1f para %d CPUs). A latência medida agora NÃO deve ser "
                    "reportada; repita a etapa latency (--steps latency --force) com a máquina ociosa.",
                    context, load[0], cpus)
    return load


def step_latency(cfg, fold: int, force: bool) -> tuple[str, dict]:
    from irisauth.baseline.latency import measure_latency, template_size
    from irisauth.experiments.e1_latency import load_latency, save_latency
    from irisauth.metrics.stats import describe_latency

    settings = common.e1_settings(cfg)
    lat = settings["latency"]
    pairset = layout.thousand_pairset_name("test", fold)
    dataset = layout.pairset_dataset(pairset)
    model_meta = _read_model_meta(cfg, fold)
    system_a = layout.system_a_name(cfg)
    tasks = latency_tasks(cfg, pairset, lat["n_probes"], lat["seed"])
    if not tasks:
        raise RuntimeError(f"nenhuma verificação pôde ser sorteada de {pairset}")
    fingerprint = tasks_fingerprint(tasks, lat["warmup"])
    ran = False
    detail: dict = {"n_verifications": len(tasks), "pairset": pairset}
    prefix = _prefix(fold)

    # ---- sistema A: um subprocesso por dispositivo (o dispositivo do TensorFlow é fixado no início do processo)
    results: dict[str, dict] = {}
    for device in lat["devices"]:
        out = latency_file(cfg, fold, system_a, pairset, device)
        if out.is_file() and not force:
            meta = _npz_meta(out)
            if meta.get("tasks_sha256") == fingerprint and meta.get("model_sha256") == model_meta.get("model_sha256"):
                results[f"{system_a}_{device}"] = load_latency(out)
                continue
        load_before = _wait_until_idle(f"{prefix} latência do sistema A ({device})", lat)
        with tempfile.TemporaryDirectory(prefix="irisauth_e1_latency_") as tmp:
            tasks_path = Path(tmp) / "tasks.json"
            tasks_path.write_text(json.dumps({"pairs": tasks}), encoding="utf-8")
            tmp_out = Path(tmp) / "latency.npz"
            common.run_command(
                [_python(), "-m", "irisauth.experiments.e1_latency", "--config", str(cfg.config_path),
                 "--fold", str(int(fold)), "--tasks", str(tasks_path), "--out", str(tmp_out),
                 "--device", device, "--warmup", str(int(lat["warmup"]))],
                cwd=cfg.project_root,
            )
            result = load_latency(tmp_out)
        result["meta"].update(tasks_sha256=fingerprint, pairset=pairset, device_label=device,
                              load_average_before_launch=load_before, sampling_seed=int(lat["seed"]),
                              max_load_fraction=float(lat["max_load_fraction"]))
        save_latency(out, result)
        results[f"{system_a}_{device}"] = result
        ran = True

    # ---- sistema B: mesmas verificações, no ambiente do open-iris (CPU). Com variante, só se LÊ a medição do
    # tratamento principal (mesmas verificações, conferidas pela impressão digital); nunca se mede B de novo.
    variant = layout.variant(cfg)
    out_b = latency_file(cfg, fold, SYSTEM_B, pairset)
    result_b = None
    if out_b.is_file() and (not force or variant is not None):
        meta = _npz_meta(out_b)
        if meta.get("tasks_sha256") == fingerprint:
            result_b = load_latency(out_b)
    if result_b is None and variant is not None:
        log.info("%s latência do open-iris ainda não medida pelo tratamento principal para estas verificações (%s): "
                 "a variante registra só o sistema A", prefix, out_b)
    elif result_b is None:
        load_before = _wait_until_idle(f"{prefix} latência do sistema B", lat)
        pairs = [(t["probe"]["image_id"], t["enrolled"]["image_id"]) for t in tasks]
        result_b = measure_latency(cfg, dataset, pairs, system=SYSTEM_B, warmup=int(lat["warmup"]))
        result_b["meta"].update(tasks_sha256=fingerprint, pairset=pairset, fold=int(fold), profile=cfg.profile,
                                load_average_before=load_before, load_average_after=common.load_average(),
                                sampling_seed=int(lat["seed"]), cpu_count=os.cpu_count(),
                                max_load_fraction=float(lat["max_load_fraction"]))
        save_latency(out_b, result_b)
        ran = True
    if result_b is not None:
        results[SYSTEM_B] = result_b

    # ---- tabela por verificação (entrada do Wilcoxon pareado) e resumo
    probe_ids = [t["probe"]["image_id"] for t in tasks]
    for key, result in results.items():
        if [str(x) for x in result["probe_ids"]] != probe_ids:
            raise RuntimeError(f"medição de latência {key} fora de ordem em relação às verificações sorteadas")
    rows = []
    for k, task in enumerate(tasks):
        row = {
            "fold": int(fold), "k": k,
            "probe_id": task["probe"]["image_id"], "enrolled_id": task["enrolled"]["image_id"],
            "genuine": int(task["probe"]["class_id"] == task["enrolled"]["class_id"]),
        }
        for device in lat["devices"]:
            result = results[f"{system_a}_{device}"]
            row[f"{system_a}_{device}_total_ms"] = float(result["total_ms"][k])
            row[f"{system_a}_{device}_preprocess_ms"] = float(result["preprocess_ms"][k])
            row[f"{system_a}_{device}_embed_ms"] = float(result["embed_ms"][k])
            row[f"{system_a}_{device}_match_ms"] = float(result["match_ms"][k])
        if result_b is not None:
            row["openiris_total_ms"] = float(result_b["total_ms"][k])
            row["openiris_extract_ms"] = float(result_b["extract_ms"][k])
            row["openiris_match_ms"] = float(result_b["match_ms"][k])
            row["openiris_probe_ok"] = bool(result_b["probe_ok"][k])
            row["openiris_enrolled_ok"] = bool(result_b["enrolled_ok"][k])
        rows.append(row)
    out_dir = common.fold_results_dir(cfg, fold)
    common.write_csv(out_dir / "latencia_por_verificacao.csv", rows)

    info = common.profile_info(cfg)
    template_a = {"embedding_dim": int(model_meta["embedding_dim"]), "dtype": "float32"}
    template_b = template_size(cfg, dataset, SYSTEM_B) if result_b is not None else None
    summary: dict = {
        "experiment": "E1", "profile": info["profile"], "synthetic_data": info["synthetic"], "aviso": info["warning"],
        **({"variant": variant, **_exploratory_fields(cfg)} if variant else {}),
        "fold": int(fold), "pairset": pairset, "n_verifications": len(tasks), "warmup": int(lat["warmup"]),
        "sampling_seed": int(lat["seed"]), "tasks_sha256": fingerprint,
        "definition": "latência de uma verificação = pré-processamento + extração do template da sonda + "
                      "comparação com um template cadastrado; imagem já decodificada em memória; aquecimento "
                      "excluído; uma verificação por vez, processo único",
        "primary_device_system_a": lat["primary_device"],
        "systems": {},
        "template_bytes": {
            system_a: int(model_meta["embedding_dim"]) * 4,
            **({SYSTEM_B: int(template_b["total_bytes"])} if template_b is not None else {}),
        },
        "template_detail": {
            system_a: template_a,
            **({SYSTEM_B: template_b} if template_b is not None else {}),
        },
    }
    for key, result in results.items():
        complete = np.asarray(result["probe_ok"], dtype=bool) & np.asarray(result["enrolled_ok"], dtype=bool)
        meta = result["meta"]
        device = meta.get("device")
        summary["systems"][key] = {
            "device": device.get("device") if isinstance(device, dict) else "cpu",
            "n_complete": int(complete.sum()),
            "n_probe_failed": int((~np.asarray(result["probe_ok"], dtype=bool)).sum()),
            "total_ms": describe_latency(result["total_ms"]),
            "total_ms_complete": describe_latency(np.asarray(result["total_ms"])[complete]),
            "load_average_before": meta.get("load_average_before"),
            "load_average_after": meta.get("load_average_after"),
            "created": meta.get("created_at") or meta.get("created_utc"),
        }
        detail[key] = {"median_ms": summary["systems"][key]["total_ms"].get("p50"),
                       "n_complete": int(complete.sum())}
    common.write_json(out_dir / "latencia.json", summary)
    for key, entry in summary["systems"].items():
        log.info("%s latência %s (%s): mediana %s ms, média %s ms (n = %d; %d completas)",
                 prefix, key, entry["device"], common.fmt_num(entry["total_ms"].get("p50"), 2),
                 common.fmt_num(entry["total_ms"].get("mean"), 2), entry["total_ms"].get("n", 0), entry["n_complete"])
    log.info("%s tamanho do template: A (%s) = %d bytes, B = %s bytes", prefix, system_a,
             summary["template_bytes"][system_a], summary["template_bytes"].get(SYSTEM_B, "n/d"))
    return ("done" if ran else "skipped"), detail


# ----------------------------------------------------------------------------
# Orquestração
# ----------------------------------------------------------------------------

def step_env(cfg) -> tuple[str, dict]:
    out = common.e1_results_dir(cfg) / "environment.json"
    report = environment_report(output=out, include_tensorflow=False)
    hardware = report.get("hardware", {})
    return "done", {"file": str(out), "hardware": {k: hardware.get(k) for k in list(hardware)[:6]}}


def _write_variant_marker(results_dir: Path, cfg) -> Path:
    """Grava ``VARIANTE.json`` no diretório de resultados da variante (identificação e rótulo exploratório)."""
    from irisauth.models.variants import variant_base_profile

    marker = Path(results_dir) / VARIANT_MARKER
    payload = {
        "variant": layout.variant(cfg),
        "system": layout.system_a_name(cfg),
        **_exploratory_fields(cfg),
        "variant_config": str(cfg.config_path),
        "base_profile": str(variant_base_profile(cfg.config_path)),
        "profile": cfg.profile,
        "artifacts_dir": str(Path(cfg.paths.artifacts) / "e1_variantes" / str(layout.variant(cfg))),
        "shared_with_primary": "partições, pares, iris codes e escores do open-iris (lidos de <artifacts>/e1/fold<K>)",
    }
    saved = common.read_json(marker)
    if saved is not None and {k: saved.get(k) for k in ("variant", "variant_config")} != {
            k: payload[k] for k in ("variant", "variant_config")}:
        raise common.ProfileMismatchError(
            f"{marker} pertence à variante {saved.get('variant')!r} ({saved.get('variant_config')}), não a "
            f"{payload['variant']!r} ({payload['variant_config']})"
        )
    if saved is None:
        payload["created_at"] = common.now_iso()
        common.write_json(marker, payload)
    return marker


def _segmented_input(cfg) -> str | None:
    """Entrada segmentada da variante (bloco X03), ou ``None`` sem ``preprocess.input`` segmentado."""
    from irisauth.data import segcache

    return segcache.preprocess_input(cfg) if segcache.is_segmented_input(cfg) else None


def _x03_bases_fora(cfg) -> dict[str, dict]:
    """X03, AJUSTE de 21/11/2026: bases sem cache segmentado que o resumo do X02 deixa fora (seções 4.3 e 9.4, item 2).

    Vazio sem ``preprocess.input`` segmentado: nada muda fora dos braços S. Com ele, a base que falta e que o X02 marca
    como fora (ou cortada) não recebe embedding nem score_a e a métrica dela não é pedida; as outras bases seguem. Uma
    base que falta sem essa marca continua sendo erro na etapa embed.
    """
    if layout.variant(cfg) is None or not _segmented_input(cfg):
        return {}
    from irisauth.data import segcache

    fora = {}
    for dataset in common.E1_DATASETS:
        motivo = segcache.base_fora_sem_cache(cfg, dataset)
        if motivo is not None:
            fora[dataset] = motivo
    return fora


def resolve_folds(cfg, folds: list[int] | None) -> list[int]:
    """Folds a processar: ``protocol.folds`` por padrão; uma lista explícita tem de estar contida nele."""
    planned = layout.folds(cfg)
    if not folds:
        return planned
    chosen: list[int] = []
    for fold in folds:
        k = layout.check_fold(cfg, fold)  # ValueError para fold fora de range(n_folds) (ex.: a semente)
        if k not in planned:
            raise ValueError(
                f"fold {k} fora do protocolo a executar (protocol.folds = {planned}): os pares do Thousand só "
                "existem para esses folds"
            )
        if k not in chosen:
            chosen.append(k)
    return chosen


def run(cfg, folds: list[int] | None = None, steps: list[str] | None = None, force: bool = False,
        epochs: int | None = None, device: str | None = None, extend: bool = False,
        workers: int | None = None) -> dict:
    """Executa (ou retoma) o E1. Devolve o resumo da execução (também gravado em ``runs/``)."""
    folds = resolve_folds(cfg, folds)
    variant = layout.variant(cfg)
    explicit_steps = bool(steps)
    allowed = VARIANT_STEPS if variant is not None else STEPS
    default = [s for s in DEFAULT_STEPS if s in allowed]
    if variant is not None and _segmented_input(cfg):
        default = [s for s in default if s not in SEGMENTED_REFUSED_STEPS]
        refused = [s for s in (steps or []) if s in SEGMENTED_REFUSED_STEPS]
        if refused:
            raise ValueError(
                f"a variante {variant!r} tem entrada segmentada ({_segmented_input(cfg)}): as etapas {refused} leem o "
                "cache de olho inteiro ou pré-processam a imagem bruta e não são executadas (bloco X03; use --steps "
                "embed score_a metrics)"
            )
    steps = list(default) if not steps else list(dict.fromkeys(steps))
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise ValueError(f"etapas desconhecidas: {unknown} (opções: {', '.join(STEPS)})")
    bad = [s for s in steps if s not in allowed]
    if bad:
        raise ValueError(
            f"a variante {variant!r} só executa as etapas do sistema A ({', '.join(VARIANT_STEPS)}); {bad} pertencem ao "
            "sistema B, cujos iris codes e escores são os do tratamento principal (rode-as com o perfil, sem variante)"
        )
    if variant is not None:
        from irisauth.models.variants import check_variant_compatible

        check_variant_compatible(cfg)
    if force and not explicit_steps:
        raise ValueError(
            "--force exige --steps com as etapas a refazer (ex.: --steps metrics latency --force); "
            "isso evita descartar por engano horas de treino e de extração"
        )
    if extend and ("train" not in steps or epochs is None):
        raise ValueError("--extend exige --steps train e --epochs com o novo limite (protocolo P4)")
    if workers is not None and int(workers) < 1:
        raise ValueError("--workers deve ser >= 1")
    settings = common.e1_settings(cfg)  # valida a seção e1 antes de começar
    results_dir = common.e1_results_dir(cfg)
    info = common.ensure_profile_marker(results_dir, cfg)
    if info["warning"]:
        log.warning(info["warning"])
    if variant is not None:
        _write_variant_marker(results_dir, cfg)
        log.warning("variante %s: resultados EXPLORATÓRIOS em %s (o tratamento principal e a decisão do E1 não mudam)",
                    variant, results_dir)
    log.info("E1: perfil %s | folds %s | etapas %s | force=%s | δ = %s p.p. | n_boot = %s",
             info["profile"], folds, steps, force, settings["delta_eer_pp"], settings["n_boot"])
    if "train" in steps and info["is_result"]:
        log.warning("etapa train pedida no perfil completo: o treino real é normalmente lançado à parte, da cópia "
                    "congelada do código (scripts/freeze_code.sh)")
    lock = _training_lock(cfg)
    if lock.get("held") and any(s in steps for s in TF_STEPS):
        log.warning("há um treino em andamento neste diretório de artefatos (PID %s, fold %s): as etapas %s usam o "
                    "TensorFlow e competem com ele pela máquina", lock["holder"].get("pid", "?"),
                    lock["holder"].get("fold", "?"), [s for s in steps if s in TF_STEPS])

    t_start = time.perf_counter()
    global_log = StepLog(results_dir / "steps_global.json")
    summary: dict = {
        "experiment": "E1", "profile": info["profile"], "synthetic_data": info["synthetic"], "aviso": info["warning"],
        **({"variant": variant, "system": layout.system_a_name(cfg), **_exploratory_fields(cfg)} if variant else {}),
        "command": " ".join(sys.argv), "started_at": common.now_iso(), "folds": folds, "steps": steps,
        "force": bool(force), "epochs_override": epochs, "extend": bool(extend), "device_override": device,
        "workers_override": workers, "load_average_start": common.load_average(), "global": {}, "per_fold": {},
        "failed_folds": [],
    }
    if "env" in steps:
        try:
            summary["global"]["env"] = _run_step(global_log, "env", lambda: step_env(cfg), "[global]")
        except Exception:  # o relatório de ambiente é acessório
            summary["global"]["env"] = "failed"

    extract_state = {"done": False, "error": None}

    def extract_once() -> tuple[str, dict]:
        if extract_state["error"] is not None:
            raise RuntimeError(f"a extração do open-iris já falhou nesta execução: {extract_state['error']}")
        if extract_state["done"]:
            return "skipped", {"note": "já conferida nesta execução"}
        try:
            result = step_extract_b(cfg, force, workers=workers)
        except Exception as exc:
            extract_state["error"] = f"{type(exc).__name__}: {exc}"
            raise
        extract_state["done"] = True
        return result

    for fold in folds:
        prefix = _prefix(fold)
        steplog = StepLog(common.fold_results_dir(cfg, fold) / "steps.json")
        actions: dict[str, Callable[[], tuple[str, dict]]] = {
            "train": lambda k=fold: step_train(cfg, k, force, epochs, device, extend=extend),
            "embed": lambda k=fold: step_embed(cfg, k, force, device),
            "score_a": lambda k=fold: step_score_a(cfg, k, force),
            "score_a_all_epochs": lambda k=fold: step_score_a_all_epochs(cfg, k, force, device),
            "score_b": lambda k=fold: step_score_b(cfg, k, force),
            "metrics": lambda k=fold: step_metrics(cfg, k, force),
            "latency": lambda k=fold: step_latency(cfg, k, force),
        }
        fold_summary: dict = {}
        t_fold = time.perf_counter()
        current = None
        try:
            for step in FOLD_STEPS:
                if step not in steps:
                    continue
                current = step
                if step == "extract_b":
                    status = _run_step(global_log, step, extract_once, "[global]")
                    summary["global"]["extract_b"] = status
                else:
                    status = _run_step(steplog, step, actions[step], prefix)
                fold_summary[step] = status
        except KeyboardInterrupt:
            log.error("%s interrompido pelo usuário; rode o mesmo comando para retomar", prefix)
            raise
        except Exception as exc:
            fold_summary["error"] = f"{type(exc).__name__}: {exc}"
            summary["failed_folds"].append(fold)
            if os.environ.get("IRISAUTH_DEBUG"):
                log.exception("detalhes do erro")
            if current == "train":
                fold_summary["seconds"] = round(time.perf_counter() - t_fold, 1)
                summary["per_fold"][str(fold)] = fold_summary
                log.error("%s a etapa train falhou: a execução para aqui (nenhum outro fold é treinado)", prefix)
                break
            log.error("%s interrompido por erro; seguindo para o próximo fold", prefix)
        fold_summary["seconds"] = round(time.perf_counter() - t_fold, 1)
        summary["per_fold"][str(fold)] = fold_summary

    summary["seconds"] = round(time.perf_counter() - t_start, 1)
    summary["finished_at"] = common.now_iso()
    summary["load_average_end"] = common.load_average()
    run_file = results_dir / "runs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.json"
    common.write_json(run_file, summary)
    log.info("E1: execução encerrada em %.1f s; folds com erro: %s; resumo em %s",
             summary["seconds"], summary["failed_folds"] or "nenhum", run_file)
    if not summary["failed_folds"]:
        log.info("próximo passo: python -m irisauth.experiments.e1_analysis --config %s", cfg.config_path)
    return summary


def _terminate_children(timeout: float = 10.0) -> int:
    """Encerra todos os processos descendentes (treino, extração do open-iris e seus trabalhadores)."""
    try:
        import psutil
    except ImportError:  # sem psutil não há como enumerar os descendentes
        return 0
    children = psutil.Process().children(recursive=True)
    for child in children:
        try:
            child.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(children, timeout=timeout)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass
    return len(children)


def _install_signal_handlers() -> None:
    """Faz SIGTERM encerrar também os subprocessos (um ``kill`` no orquestrador não deixa órfãos).

    SIGHUP não é tocado, para que ``nohup`` continue protegendo uma execução longa em segundo plano.
    """
    def handler(signum, _frame):
        log.error("sinal %s recebido: encerrando os subprocessos do E1 ...", signal.Signals(signum).name)
        n = _terminate_children()
        log.error("%d subprocesso(s) encerrado(s); rode o mesmo comando para retomar", n)
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:  # fora da thread principal (ex.: chamado por um teste)
        pass


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="E1: executa (ou retoma) embeddings, escores dos sistemas A e B, métricas e latência para cada "
                    "fold do protocolo. O treino só roda quando pedido com --steps train.",
    )
    add_config_argument(parser)
    parser.add_argument("--variant", default=None,
                        help="variante EXPLORATÓRIA do sistema A (configs/variants/<nome>.yaml sobre o perfil de --config; "
                             "ver configs/variants/); só as etapas do sistema A")
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="índices dos folds a processar (padrão: protocol.folds); NÃO são as sementes")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=None,
                        help="etapas a executar (padrão: todas MENOS train, na ordem do protocolo)")
    parser.add_argument("--force", action="store_true",
                        help="refaz as etapas listadas em --steps mesmo que as saídas existam (exige --steps)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="limite de épocas repassado ao treino (testes de encanamento, ou o novo limite com "
                             "--extend); os resultados usam train.epochs da configuração")
    parser.add_argument("--extend", action="store_true",
                        help="protocolo P4: estende um fold que terminou pelo limite de épocas até --epochs "
                             "(exige --steps train)")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default=None,
                        help="dispositivo do treino e da extração de embeddings (padrão: runtime.device)")
    parser.add_argument("--workers", type=int, default=None,
                        help="processos da extração do open-iris (etapa extract_b; padrão: baseline.workers)")
    # Uso interno (subprocesso da etapa score_a_all_epochs): embeddings do teste com outro arquivo de modelo.
    parser.add_argument("--embed-model", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--fold", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.embed_model is None and (args.fold is not None or args.out is not None):
        parser.error("use --folds para escolher os folds (--fold e --out são de uso interno)")
    from irisauth.models.variants import load_variant_config

    cfg = load_variant_config(args.config, args.variant) if args.variant else load_config(args.config)
    if args.embed_model is not None:
        if args.fold is None or args.out is None:
            parser.error("--embed-model exige --fold e --out")
        setup_logging()
        _embed_with_model_file(cfg, args.fold, args.embed_model, args.out, args.device)
        return 0
    setup_logging(logfile=common.e1_results_dir(cfg) / "e1_run.log")
    _install_signal_handlers()
    try:
        summary = run(cfg, folds=args.folds, steps=args.steps, force=args.force, epochs=args.epochs,
                      device=args.device, extend=args.extend, workers=args.workers)
    except KeyboardInterrupt:
        _terminate_children()
        print("INTERROMPIDO: rode o mesmo comando para retomar de onde parou.", file=sys.stderr)
        return 130
    for fold, entry in summary["per_fold"].items():
        status = "ERRO: " + entry["error"] if "error" in entry else "ok"
        print(f"{layout.rep_tag(int(fold))}: {status} ({entry['seconds']} s)")
    return 1 if summary["failed_folds"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
