"""E3 (opcional no roteiro): íris sintéticas (CASIA-Iris-Syn) como ataque.

Uso:
    python -m irisauth.experiments.e3_run --config configs/full.yaml [--folds 0 1] [--force]
                                          [--epochs N] [--device auto|cpu|gpu] [--report-only]

A repetição é o FOLD da validação cruzada por indivíduo do E1 (``protocol.cv``). Para
cada fold pedido (padrão: todos os de ``protocol.folds``):

1. TREINO: detector binário genuína (Thousand) x sintética (Syn) com a CNN da
   prova de conceito, o mesmo pré-processamento do sistema A e cabeça sigmoide;
   partições de treino/validação/teste disjuntas por indivíduo e por classe
   sintética: a partição do fold do E1 para o Thousand e a mesma construção
   aplicada às classes do Syn (ver ``e3_data``); modelo escolhido pela validação.
   Os geradores aleatórios usam a semente do fold (``layout.fold_seed``).
2. ESCORES: logits das imagens de validação, de teste e das genuínas de outro
   sensor (Interval), calculados com o modelo recarregado do arquivo.
3. ANÁLISE (sempre refeita; é rápida e determinística): limiares fixados na
   validação; APCER e BPCER no teste (ISO/IEC 30107-3) com IC por bootstrap;
   BPCER em APCER fixo; DET; BPCER nas genuínas de outro sensor; controles de
   artefatos.

Saídas: ``<artifacts>/e3/fold<K>/`` (``model.keras``, ``train_meta.json``,
``history.csv``, ``partition.json``, ``scores.npz``, ``train.log``) e
``<results>/e3/`` (tabelas, figuras e ``e3_summary.json``; ver ``e3_report``).

Retomada: a unidade é a etapa de cada fold. Modelo e escores existentes são
reaproveitados; ``--force`` refaz os dos folds pedidos. Se a configuração ou
os dados mudaram desde o treino, o comando para e pede ``--force``. O relatório
reúne todos os folds do protocolo que têm escores coerentes com a
configuração atual e lista os que faltam. Saídas com nomes do esquema antigo
(``e3/seed<SEED>/``, ``*_seed<SEED>.*``) são recusadas: apague-as antes.

``e3.enabled`` indica se o E3 faz parte da campanha de experimentos; este
comando, quando chamado explicitamente, roda de qualquer forma e registra o
valor no resumo.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from irisauth.config import (
    add_config_argument,
    cli_errors,
    configure_tensorflow,
    environment_report,
    load_config,
    setup_logging,
)
from irisauth.data import layout
from irisauth.experiments import e3_data, e3_metrics, e3_report
from irisauth.experiments.e3_data import E3Settings, e3_dir, results_dir, settings_from_config
from irisauth.models.augment import augment_config_from
from irisauth.models.modelspec import model_spec_from_config

log = logging.getLogger(__name__)

__all__ = ["MODEL_FILENAME", "META_FILENAME", "SCORES_FILENAME", "training_fingerprint",
           "train_fold", "score_fold", "load_scores", "run", "main"]

MODEL_FILENAME = "model.keras"
META_FILENAME = "train_meta.json"
HISTORY_FILENAME = "history.csv"
PARTITION_FILENAME = "partition.json"
SCORES_FILENAME = "scores.npz"
LOG_FILENAME = "train.log"
SCORE_ARRAYS = ("image_ids", "score", "label", "part", "cluster", "dataset")
SCORES_FORMAT = 3  # mude ao alterar o conteúdo de scores.npz: arquivos antigos são recalculados


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(e3_report.jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def training_fingerprint(cfg, fold: int, settings: E3Settings) -> tuple[str, dict]:
    """Impressão digital de tudo o que define o modelo treinado de um fold (sem ler imagens).

    Cobre o fold, a semente do fold, ``protocol.cv``, o modelo, a parte de treino da seção ``e3``,
    o aumento de dados, o pré-processamento, a partição do E3 e o CONTEÚDO das linhas dos
    manifestos de genuínas e de ataques (``layout.rows_content_sha256``: não muda se o arquivo for
    só regravado). Não entram as demais seções nem os parâmetros só de análise do E3.
    """
    fold = layout.check_fold(cfg, fold)
    partition = e3_data.build_partition(cfg, fold, settings)
    spec = model_spec_from_config(cfg)
    aug = augment_config_from(cfg.train.get("augment"))
    payload = {
        "fold": fold,
        "fold_seed": layout.fold_seed(cfg, fold),
        "n_folds": layout.n_folds(cfg),
        "partition_seed": int(cfg.protocol.cv.partition_seed),
        "model": spec.to_dict(),
        "e3": settings.training_dict(),
        "augment": aug.to_dict() if settings.augment else None,
        "preprocess": {k: int(cfg.preprocess[k]) for k in ("height", "width", "pad_value")},
        "partition_sha256": e3_data.partition_sha256(partition),
        "manifest_rows_sha256": {
            d: layout.rows_content_sha256(layout.load_manifest(cfg, d))
            for d in (settings.bona_fide_dataset, settings.attack_dataset)
        },
    }
    return _sha256_json(payload), partition


class _Runtime:
    """Configura o TensorFlow uma única vez por processo, só quando uma etapa precisa dele."""

    def __init__(self, cfg, device: str | None):
        self.cfg, self.device, self.info = cfg, device, None

    def ensure(self) -> dict:
        if self.info is None:
            self.info = configure_tensorflow(self.cfg, device=self.device)
            log.info("E3: TensorFlow %s no dispositivo %s", self.info["tensorflow"], self.info["device"])
        return self.info


def _library_versions() -> dict:
    import platform

    import cv2
    import keras
    import tensorflow as tf

    return {"python": platform.python_version(), "platform": platform.platform(), "tensorflow": tf.__version__,
            "keras": keras.__version__, "numpy": np.__version__, "opencv": cv2.__version__}


# --------------------------------------------------------------------------- #
# Etapa 1: treino
# --------------------------------------------------------------------------- #
def train_fold(cfg, fold: int, settings: E3Settings, runtime: _Runtime, force: bool = False,
               command: str | None = None) -> dict:
    """Treina (ou reaproveita) o detector do fold e devolve o conteúdo de ``train_meta.json``."""
    fold = layout.check_fold(cfg, fold)
    seed = layout.fold_seed(cfg, fold)
    out_dir = e3_dir(cfg, fold)
    model_path, meta_path = out_dir / MODEL_FILENAME, out_dir / META_FILENAME
    fingerprint, partition = training_fingerprint(cfg, fold, settings)
    if force:
        for name in (MODEL_FILENAME, META_FILENAME, HISTORY_FILENAME, SCORES_FILENAME, LOG_FILENAME):
            (out_dir / name).unlink(missing_ok=True)
    elif model_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint:
            raise RuntimeError(
                f"E3: o modelo do fold {fold} em {out_dir} foi treinado com outra configuração ou outros "
                "dados; use --force para treinar de novo"
            )
        log.info("E3: modelo do fold %d já existe (melhor época %s, D-EER de validação %.4f); nada a treinar",
                 fold, meta.get("best_epoch"), meta.get("val_d_eer", float("nan")))
        return meta

    out_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out_dir / LOG_FILENAME, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(handler)
    try:
        tf_info = runtime.ensure()
        import keras

        from irisauth.experiments import e3_model

        from irisauth.models.train import code_identity

        log.info("E3 fold %d (semente do fold %d): treino em %s", fold, seed, out_dir)
        data = e3_data.load_data(cfg, fold, settings, parts=("train", "val"), generalization=False)
        spec = model_spec_from_config(cfg)
        aug = augment_config_from(cfg.train.get("augment"))
        pad_value = int(cfg.preprocess.pad_value)
        keras.backend.clear_session()
        keras.utils.set_random_seed(int(seed))
        model, history, info = e3_model.train_detector(data.train, data.val, spec, settings, aug, seed, pad_value)

        tmp_model = out_dir / "model.tmp.keras"
        model.save(tmp_model)
        tmp_model.replace(model_path)
        reloaded = keras.saving.load_model(model_path, compile=False)
        logits = e3_model.predict_logits(reloaded, data.val.x, settings.eval_batch_size)
        bona, attack = logits[data.val.label == e3_metrics.BONA_FIDE], logits[data.val.label == e3_metrics.ATTACK]
        thresholds = e3_metrics.validation_thresholds(
            bona, attack, settings.apcer_targets, settings.nan_policy, settings.threshold_placement)
        val_d_eer = thresholds[e3_metrics.EER_RULE]["val_d_eer"]
        if abs(val_d_eer - info["val_d_eer_during_training"]) > 5e-3:
            log.warning("E3: D-EER de validação do modelo recarregado (%.4f) difere do registrado no treino (%.4f)",
                        val_d_eer, info["val_d_eer_during_training"])

        with (out_dir / HISTORY_FILENAME).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=e3_model.HISTORY_COLUMNS)
            writer.writeheader()
            writer.writerows(history)
        _write_json(out_dir / PARTITION_FILENAME, partition)
        meta = {
            "experiment": "E3",
            "description": "detector binário genuína (Thousand) x sintética (Syn): CNN da prova de conceito + cabeça sigmoide",
            "profile": cfg.profile,
            "synthetic_data": bool("synthetic" in cfg),
            "fold": fold,
            "fold_seed": int(seed),
            "n_folds": layout.n_folds(cfg),
            "partition_seed": int(cfg.protocol.cv.partition_seed),
            "fingerprint": fingerprint,
            "score": "logit; maior = mais provável genuína; genuína se escore >= limiar",
            "labels": {"bona_fide": e3_metrics.BONA_FIDE, "attack": e3_metrics.ATTACK},
            "model_file": MODEL_FILENAME,
            "model_sha256": layout.file_sha256(model_path),
            "input_shape": list(spec.input_shape),
            "preprocess": {"height": spec.height, "width": spec.width, "pad_value": pad_value},
            **info,
            "val_d_eer": val_d_eer,
            "val_thresholds": thresholds,
            "settings": settings.to_dict(),
            "model": spec.to_dict(),
            "augment": aug.to_dict() if settings.augment else None,
            "data": data.provenance,
            "device": tf_info,
            "keras_seed": int(seed),  # keras.utils.set_random_seed(semente do fold) antes de construir o modelo
            "libraries": _library_versions(),
            "nondeterminism": "ordem dos lotes e aumento de dados dependem só da semente do fold; "
                              "inicialização, dropout e ruído usam a semente do Keras; operações na GPU (Metal) "
                              "e execuções em CPU com várias threads não são idênticas bit a bit",
            **code_identity(),  # só registro: não entra na impressão digital
            "command": command,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        _write_json(meta_path, meta)
        log.info("E3 fold %d: treino concluído (%s), melhor época %d de %d, D-EER de validação %.4f, %.1f s",
                 fold, info["stop_reason"], info["best_epoch"], info["epochs_run"], val_d_eer, info["train_seconds"])
        return json.loads(meta_path.read_text(encoding="utf-8"))
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


# --------------------------------------------------------------------------- #
# Etapa 2: escores
# --------------------------------------------------------------------------- #
def _scores_signature(cfg, settings: E3Settings, train_meta: dict) -> dict:
    return {
        "format": SCORES_FORMAT,
        "model_sha256": train_meta["model_sha256"],
        "partition_sha256": train_meta["data"]["partition_sha256"],
        "generalization_manifest_sha256": {
            d: layout.file_sha256(layout.manifest_path(cfg, d)) for d in settings.generalization_datasets
        },
        "statistics": list(e3_data.STATISTICS),
    }


def load_scores(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Lê ``scores.npz``: vetores alinhados (``image_ids``, ``score``, ``label``, ``part``, ``cluster``,
    ``dataset`` e ``stat_<nome>``) e os metadados."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files if k != "meta"}
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
    return arrays, meta


def score_fold(cfg, fold: int, settings: E3Settings, runtime: _Runtime, train_meta: dict) -> Path:
    """Calcula (ou reaproveita) os escores de validação, teste e outro sensor do fold."""
    fold = layout.check_fold(cfg, fold)
    out_dir = e3_dir(cfg, fold)
    path = out_dir / SCORES_FILENAME
    signature = _scores_signature(cfg, settings, train_meta)
    if path.is_file():
        _, meta = load_scores(path)
        if meta.get("signature") == signature:
            log.info("E3: escores do fold %d já existem e conferem com o modelo (%s)", fold, path)
            return path
        log.info("E3: escores do fold %d não correspondem ao modelo/dados atuais; recalculando", fold)
    runtime.ensure()
    import keras

    from irisauth.experiments import e3_model

    model_path = out_dir / MODEL_FILENAME
    if layout.file_sha256(model_path) != train_meta["model_sha256"]:
        raise RuntimeError(f"E3: {model_path} não corresponde a {META_FILENAME}; refaça com --force")
    data = e3_data.load_data(cfg, fold, settings, parts=("val", "test"), generalization=True)
    model = keras.saving.load_model(model_path, compile=False)
    blocks = [("val", data.val), ("test", data.test)] + [(f"gen:{d}", s) for d, s in data.generalization.items()]
    arrays: dict[str, list] = {k: [] for k in SCORE_ARRAYS}
    stats: dict[str, list] = {f"stat_{name}": [] for name in e3_data.STATISTICS}
    t0 = time.perf_counter()
    for part, images in blocks:
        arrays["image_ids"].append(images.image_ids)
        arrays["score"].append(e3_model.predict_logits(model, images.x, settings.eval_batch_size))
        arrays["label"].append(images.label)
        arrays["part"].append(np.full(len(images), str(part)))  # sem dtype: np.str_ truncaria em 1 caractere
        arrays["cluster"].append(images.cluster)
        arrays["dataset"].append(images.dataset)
        for name, values in e3_data.image_statistics(images).items():
            stats[f"stat_{name}"].append(values)
        log.info("E3 fold %d: %d escores de %s", fold, len(images), part)
    payload = {k: np.concatenate(v) for k, v in {**arrays, **stats}.items()}
    payload["score"] = payload["score"].astype(np.float32)
    payload["label"] = payload["label"].astype(np.int8)
    payload["meta"] = np.asarray(json.dumps({
        "experiment": "E3", "fold": fold, "fold_seed": layout.fold_seed(cfg, fold), "profile": cfg.profile,
        "signature": signature,
        "score": "logit; maior = mais provável genuína", "labels": {"bona_fide": 1, "attack": 0},
        "parts": [p for p, _ in blocks], "n": int(payload["score"].shape[0]),
        "seconds": round(time.perf_counter() - t0, 2), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }, ensure_ascii=False, sort_keys=True))
    tmp = out_dir / "scores.tmp.npz"
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------- #
# Orquestração
# --------------------------------------------------------------------------- #
def _usable(cfg, fold: int, settings: E3Settings) -> tuple[dict, Path] | str:
    """Devolve (train_meta, caminho dos escores) se o fold tem resultados coerentes; senão, o motivo."""
    out_dir = e3_dir(cfg, fold)
    meta_path, scores_path = out_dir / META_FILENAME, out_dir / SCORES_FILENAME
    if not (meta_path.is_file() and scores_path.is_file() and (out_dir / MODEL_FILENAME).is_file()):
        return "sem modelo/escores"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fingerprint, _ = training_fingerprint(cfg, fold, settings)
    if meta.get("fingerprint") != fingerprint:
        return "treinada com outra configuração ou outros dados"
    _, scores_meta = load_scores(scores_path)
    if scores_meta.get("signature") != _scores_signature(cfg, settings, meta):
        return "escores desatualizados em relação ao modelo/dados"
    return meta, scores_path


def _check_no_old_scheme(cfg) -> None:
    """Recusa (``RuntimeError``) executar enquanto houver saídas do E3 com nomes do esquema antigo."""
    stale = e3_data.old_scheme_outputs(cfg)
    if stale:
        names = ", ".join(str(p) for p in stale[:6]) + (" ..." if len(stale) > 6 else "")
        raise RuntimeError(
            f"E3: {len(stale)} saída(s) do esquema antigo (repetições por semente): {names}. A repetição agora é "
            "o fold; apague-as (são saídas geradas, refeitas por este comando) antes de executar o E3."
        )


def run(
    cfg,
    folds: Sequence[int] | None = None,
    force: bool = False,
    device: str | None = None,
    epochs: int | None = None,
    report_only: bool = False,
    figures: bool = True,
    command: str | None = None,
) -> dict:
    """Executa o E3 para ``folds`` (padrão: todos os de ``protocol.folds``) e grava o relatório. Devolve o resumo.

    ``epochs`` sobrepõe ``e3.epochs`` e entra na impressão digital do treino: um modelo treinado com
    outro número máximo de épocas não é reaproveitado nem entra no relatório. ``command`` é o texto
    registrado nos arquivos de saída como comando de origem.
    """
    command = command or "irisauth.experiments.e3_run.run(...)"
    settings = settings_from_config(cfg, epochs)
    protocol_folds = layout.folds(cfg)
    folds = protocol_folds if folds is None else [layout.check_fold(cfg, k) for k in folds]
    outside = [k for k in folds if k not in protocol_folds]
    if outside:
        raise ValueError(f"folds fora do protocolo: {outside} (protocol.folds = {protocol_folds})")
    _check_no_old_scheme(cfg)
    if not settings.enabled:
        log.info("E3: e3.enabled é falso neste perfil; executando por chamada explícita")
    runtime = _Runtime(cfg, device)
    if not report_only:
        for fold in folds:
            meta = train_fold(cfg, fold, settings, runtime, force=force, command=command)
            score_fold(cfg, fold, settings, runtime, meta)

    analyses, scores_by_fold, missing = [], {}, {}
    for fold in protocol_folds:
        usable = _usable(cfg, fold, settings)
        if isinstance(usable, str):
            missing[fold] = usable
            continue
        meta, scores_path = usable
        scores, _ = load_scores(scores_path)
        analysis = e3_metrics.analyze_fold(
            scores, fold, layout.fold_seed(cfg, fold),
            apcer_targets=settings.apcer_targets, primary_rule=settings.primary_threshold,
            placement=settings.threshold_placement, n_boot=settings.n_boot, ci_level=settings.ci_level,
            bootstrap_seed=settings.bootstrap_seed, nan_policy=settings.nan_policy,
        )
        analysis["training"] = {
            k: meta.get(k) for k in ("best_epoch", "epochs_run", "epochs_max", "stop_reason", "val_d_eer",
                                     "train_seconds", "steps_per_epoch", "class_weights", "model_sha256",
                                     "model_parameters", "finished_at", "code_id")
        }
        analysis["training"]["counts"] = meta.get("data", {}).get("counts", {}).get("train")
        analysis["training"]["device"] = (meta.get("device") or {}).get("device")
        analyses.append(analysis)
        scores_by_fold[fold] = scores
    for fold, reason in missing.items():
        log.warning("E3: fold %d fora do relatório (%s)", fold, reason)
    if not analyses:
        raise RuntimeError("E3: nenhum fold tem modelo e escores; execute sem --report-only")

    try:
        environment = environment_report(include_tensorflow=False)
    except Exception as exc:  # acessório: não invalida o experimento
        environment = {"error": f"{type(exc).__name__}: {exc}"}
    context = {
        "profile": cfg.profile,
        "synthetic_data": bool("synthetic" in cfg),
        "folds": [a["fold"] for a in analyses],
        "missing_folds": sorted(missing),
        "missing_reasons": {str(k): v for k, v in missing.items()},
        "n_folds": layout.n_folds(cfg),
        "partition_seed": int(cfg.protocol.cv.partition_seed),
        "fold_seeds": {str(k): layout.fold_seed(cfg, k) for k in protocol_folds},
        "partition_rule": e3_data.PARTITION_RULE,
        "bona_fide_dataset": settings.bona_fide_dataset,
        "attack_dataset": settings.attack_dataset,
        "generalization_datasets": list(settings.generalization_datasets),
        "e3_enabled_in_config": settings.enabled,
        "settings": settings.to_dict(),
        "preprocess": {k: int(cfg.preprocess[k]) for k in ("height", "width", "pad_value")},
        "command": command,
        "environment": environment,
    }
    audit = e3_data.artifact_audit(cfg, settings)
    summary = e3_report.write_report(results_dir(cfg), analyses, scores_by_fold, context, audit, figures=figures)
    log.info("E3: relatório gravado em %s (%d fold(s))", results_dir(cfg), len(analyses))
    return summary


def _console_summary(summary: dict) -> str:
    lines = []
    if summary.get("warning"):
        lines.append(f"ATENÇÃO: {summary['warning']}")
    pct = e3_report.pct
    for a in summary["per_fold"]:
        rule = a["primary_rule"]
        point = a["test"]["operating_points"].get(rule)
        text = (f"{e3_report.fold_label(a['fold'])} ({layout.rep_tag(a['fold'])}): "
                f"limiar[{rule}] = {a['thresholds'][rule]['threshold']:.4f}")
        if point:
            text += f" | teste APCER {pct(point['apcer']['estimate'])}% BPCER {pct(point['bpcer']['estimate'])}%"
        text += f" | D-EER teste {pct(a['test']['curve']['d_eer']['estimate'])}%"
        for dataset, block in a["generalization"].items():
            est = block["operating_points"].get(rule, {}).get("bpcer")
            if est:
                text += f" | BPCER {dataset} {pct(est['estimate'])}%"
        lines.append(text)
    if summary.get("missing_folds"):
        lines.append(f"folds do protocolo sem resultado (índices): {summary['missing_folds']}")
    return "\n".join(lines)


@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="E3: detecção de íris sintéticas (CASIA-Iris-Syn) como ataque, com APCER/BPCER, por fold.",
    )
    add_config_argument(parser)
    parser.add_argument("--folds", nargs="+", type=int, default=None,
                        help="folds a treinar/pontuar, pelo índice 0..n_folds-1 (padrão: todos os de protocol.folds)")
    parser.add_argument("--force", action="store_true",
                        help="refaz modelo e escores dos folds pedidos, mesmo que existam")
    parser.add_argument("--epochs", type=int, default=None, help="número máximo de épocas (padrão: e3.epochs)")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default=None,
                        help="dispositivo (padrão: IRISAUTH_DEVICE ou runtime.device)")
    parser.add_argument("--report-only", action="store_true",
                        help="não treina nem pontua: refaz só a análise e o relatório a partir dos escores existentes")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    command = "python -m irisauth.experiments.e3_run " + " ".join(sys.argv[1:] if argv is None else argv)
    summary = run(cfg, folds=args.folds, force=args.force, device=args.device, epochs=args.epochs,
                  report_only=args.report_only, command=command)
    print(_console_summary(summary))
    print(f"relatório: {results_dir(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
