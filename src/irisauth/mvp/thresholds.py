"""Limiar de decisão do template PROTEGIDO, derivado dos dados de validação.

O limiar do cosseno gravado no treino (``model_meta.json``) não serve para o
BioHash: o escore protegido é ``1 - distância de Hamming normalizada`` entre
templates de ``n_bits`` e tem outra escala. Este módulo calibra o limiar
protegido e o grava AO LADO dos metadados do modelo, em
``<artifacts>/e1/fold<K>/protected_thresholds.json`` (``irisauth.data.layout.e1_dir``;
o ``model_meta.json`` é do módulo de treino e não é alterado).

A repetição é o FOLD da validação cruzada por indivíduo. Antes de calibrar, o modelo do
fold é conferido contra a configuração, a partição e os pares de validação atuais
(``irisauth.models.train.assert_model_matches_partition``): um modelo treinado com outra
configuração ou outra partição é RECUSADO (``RuntimeError``), nunca calibrado em silêncio.

Como o limiar é obtido
----------------------
1. Dados: o conjunto de pares de VALIDAÇÃO do fold (``thousand_val_fold<K>``),
   formado só por indivíduos de validação (disjuntos do treino e do teste), e os
   embeddings do modelo do fold para essas imagens.
2. Escores: cada classe (olho) recebe o token de experimento
   ``derive_token(e2.protection.token_seed, class_id)`` e os escores protegidos são
   calculados por ``irisauth.protection.scenarios.protected_scores`` em dois cenários:
   ``stolen`` (token comprometido: o impostor usa o token da vítima) e ``secret``.
3. Pontos de operação, para cada cenário e cada ``n_bits``:
   * ``eer``: limiar do ponto de operação real mais próximo de FMR = FNMR
     (``irisauth.metrics.biometric.eer_with_threshold``);
   * ``fmr_<alvo>`` para cada alvo de ``e2.fmr_targets``: o menor limiar cuja FMR de
     validação não excede o alvo (``irisauth.models.scoring.impostor_threshold_at_fmr``,
     a mesma regra usada para os limiares do cosseno no treino).
4. O MVP usa por padrão o cenário ``stolen`` (``e2.mvp.threshold_scenario``): é a
   escolha conservadora, pois o alvo de FMR continua valendo mesmo que o token do
   usuário vaze. Com o token secreto a FMR real fica abaixo do alvo.

O arquivo guarda as impressões digitais das entradas (modelo, impressão digital do
treino, pares, embeddings, semente dos tokens); se alguma muda, a calibração é refeita.

Uso:
    from irisauth.mvp.thresholds import calibrate, operating_threshold
    calibrate(cfg, fold=0)
    limiar, info = operating_threshold(e1_dir(cfg, 0), n_bits=128)
"""
from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from irisauth.mvp.settings import e2_settings

__all__ = [
    "THRESHOLDS_FILENAME",
    "SCHEMA",
    "compute_thresholds",
    "calibrate",
    "load_thresholds",
    "operating_threshold",
    "thresholds_path",
]

log = logging.getLogger(__name__)

THRESHOLDS_FILENAME = "protected_thresholds.json"
# /2: repetição = fold (campos ``fold`` e ``model_fingerprint``); arquivos /1 eram do esquema por semente.
SCHEMA = "irisauth-protected-thresholds/2"
CALIBRATION_SCENARIOS = ("stolen", "secret")

_METHOD = (
    "Limiares calculados no conjunto de pares de validação (indivíduos disjuntos do treino e do "
    "teste), com um token de experimento por classe. 'eer': ponto de operação real mais próximo de "
    "FMR = FNMR. 'fmr_<alvo>': menor limiar cuja FMR de validação não excede o alvo. Cenário "
    "'stolen': o impostor usa o token da vítima (conservador); 'secret': cada um usa o seu token."
)


def thresholds_path(model_dir: str | os.PathLike) -> Path:
    """Caminho de ``protected_thresholds.json`` no diretório do modelo."""
    return Path(model_dir) / THRESHOLDS_FILENAME


def compute_thresholds(
    genuine: Any, impostor: Any, fmr_targets: Sequence[float] = (0.01, 0.001), nan_policy: str = "reject"
) -> dict:
    """Limiares de decisão (``eer`` e um por alvo de FMR) a partir de escores de validação.

    Returns:
        ``{"thresholds": {nome: limiar}, "details": {nome: {threshold, fmr, fnmr}}, "val_eer": float,
        "n_genuine": int, "n_impostor": int}``; as taxas são as observadas na validação.

    Raises:
        ValueError: se o conjunto é pequeno ou degenerado demais para definir um limiar finito.
    """
    from irisauth.metrics import biometric
    from irisauth.models.scoring import fmr_key, impostor_threshold_at_fmr, rates_at_threshold

    genuine = np.asarray(genuine, dtype=np.float32).ravel()
    impostor = np.asarray(impostor, dtype=np.float32).ravel()
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError("a calibração do limiar exige escores genuínos e impostores de validação")
    eer_value, eer_threshold = biometric.eer_with_threshold(genuine, impostor, nan_policy)
    thresholds: dict[str, float] = {"eer": float(eer_threshold)}
    for target in fmr_targets:
        thresholds[fmr_key(target)] = float(impostor_threshold_at_fmr(impostor, float(target)))
    details = {}
    for name, value in thresholds.items():
        if not math.isfinite(value):
            raise ValueError(
                f"o limiar {name!r} não é finito ({value}): o conjunto de validação é pequeno ou "
                "degenerado demais para esse ponto de operação"
            )
        details[name] = rates_at_threshold(genuine, impostor, value)
    return {
        "thresholds": thresholds,
        "details": details,
        "val_eer": float(eer_value),
        "n_genuine": int(genuine.size),
        "n_impostor": int(impostor.size),
    }


def _bit_sizes(settings: dict, dim: int, bits: Sequence[int] | None) -> list[int]:
    wanted = {int(settings["biohash_bits"])}
    wanted.update(int(b) for b in (bits if bits is not None else settings.get("bits_sweep", [])))
    sizes = sorted(b for b in wanted if 1 <= b <= dim)
    if int(settings["biohash_bits"]) not in sizes:
        raise ValueError(
            f"e2.biohash_bits={settings['biohash_bits']} excede a dimensão do embedding ({dim})"
        )
    return sizes


def calibrate(cfg, fold: int, bits: Sequence[int] | None = None, force: bool = False) -> dict:
    """Calibra (ou reaproveita) os limiares protegidos do modelo do fold ``fold``.

    Confere o modelo do fold contra a configuração, a partição e os pares atuais
    (``assert_model_matches_partition``; divergência = ``RuntimeError``, sem calibrar), lê o
    conjunto de pares ``thousand_val_fold<K>`` e ``embeddings_thousand.npz`` do fold, grava
    ``protected_thresholds.json`` no diretório do modelo e devolve o seu conteúdo. Saída
    existente e coerente com as entradas atuais é reaproveitada.

    Args:
        cfg: configuração carregada.
        fold: índice do fold (0 a ``n_folds - 1``; modelo em ``layout.e1_dir(cfg, fold)``). Não é
            a semente do fold.
        bits: tamanhos de template a calibrar (padrão: ``e2.biohash_bits`` e ``e2.bits_sweep``).
        force: recalcula mesmo que o arquivo exista e confira.
    """
    from irisauth.data import layout
    from irisauth.data.layout import embeddings_path, file_sha256
    from irisauth.models.embed import load_embeddings
    from irisauth.models.embedder import MODEL_FILENAME
    from irisauth.models.train import assert_model_matches_partition
    from irisauth.protection import biohash as bh
    from irisauth.protection.scenarios import protected_scores
    from irisauth.protection.settings import protection_settings

    fold = layout.check_fold(cfg, fold)
    settings = e2_settings(cfg)
    model_dir = layout.e1_dir(cfg, fold)
    model_path = model_dir / MODEL_FILENAME
    if not model_path.is_file():
        raise FileNotFoundError(
            f"modelo do fold {fold} não encontrado em {model_dir}. Execute: "
            f"python -m irisauth.models.train --config <yaml> --fold {fold}"
        )
    # F1: falha dura se o modelo não corresponde à configuração, à partição e aos pares atuais.
    model_meta = assert_model_matches_partition(cfg, fold)
    model_sha = file_sha256(model_path)
    if model_meta.get("model_sha256") not in (None, model_sha):
        raise RuntimeError(
            f"{model_path} não é o arquivo descrito por model_meta.json (sha256 diferente); "
            f"treine de novo com: python -m irisauth.models.train --config <yaml> --fold {fold} --force"
        )
    pairset = layout.thousand_pairset_name("val", fold)
    ids, embeddings, emb_meta = load_embeddings(cfg, fold, "thousand")
    if emb_meta.get("model_sha256") not in (None, model_sha):
        raise RuntimeError(
            f"os embeddings de {embeddings_path(cfg, fold, 'thousand')} foram gerados com outro modelo; "
            f"refaça com: python -m irisauth.models.embed --config <yaml> --fold {fold} --dataset thousand --force"
        )
    token_seed = protection_settings(cfg)["token_seed"]
    fmr_targets = [float(t) for t in settings["fmr_targets"]]
    nan_policy = str(settings["nan_policy"])
    sizes = _bit_sizes(settings, int(embeddings.shape[1]), bits)
    fingerprint = {
        "schema": SCHEMA,
        "algorithm": bh.ALGORITHM_ID,
        "fold": fold,
        "model_sha256": model_sha,
        "model_fingerprint": model_meta.get("fingerprint"),
        "pairset": pairset,
        "pairs_sha256": file_sha256(layout.pairs_path(cfg, pairset)),
        "embeddings_sha256": file_sha256(embeddings_path(cfg, fold, "thousand")),
        "token_seed": str(token_seed),
        "fmr_targets": fmr_targets,
        "nan_policy": nan_policy,
    }
    out_path = thresholds_path(model_dir)
    if out_path.is_file() and not force:
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        same = all(old.get(k) == v for k, v in fingerprint.items())
        if same and all(str(b) in old.get("by_bits", {}) for b in sizes):
            log.info("limiares protegidos já calibrados e coerentes: %s", out_path)
            return old
        log.info("entradas da calibração mudaram (ou faltam tamanhos); recalibrando %s", out_path)

    from irisauth.metrics import biometric
    from irisauth.models.scoring import cosine_pair_scores

    pairs = layout.load_pairs(cfg, pairset)
    label = np.asarray(pairs.label)
    by_bits: dict[str, dict] = {}
    cache: dict = {}
    for n_bits in sizes:
        scores = protected_scores(
            embeddings, ids, pairs, n_bits, token_seed=token_seed,
            scenarios=CALIBRATION_SCENARIOS, matrix_cache=cache,
        )
        cache.clear()  # as matrizes dependem de n_bits; não acumular memória
        entry = {"n_bits": int(n_bits), "template_bytes": bh.template_nbytes(n_bits), "scenarios": {}}
        for scenario in CALIBRATION_SCENARIOS:
            genuine, impostor = biometric.split_scores(scores[scenario], label)
            entry["scenarios"][scenario] = compute_thresholds(genuine, impostor, fmr_targets, nan_policy)
        by_bits[str(n_bits)] = entry
        log.info(
            "limiares protegidos (fold %d, %d bits, cenário stolen): %s",
            fold, n_bits,
            ", ".join(f"{k}={v:.4f}" for k, v in entry["scenarios"]["stolen"]["thresholds"].items()),
        )

    genuine, impostor = biometric.split_scores(cosine_pair_scores(embeddings, ids, pairs), label)
    unprotected_eer = float(biometric.eer(genuine, impostor, nan_policy))
    document = dict(fingerprint)
    document.update({
        "fold_seed": layout.fold_seed(cfg, fold),
        "variant": layout.variant(cfg),
        "profile": str(cfg.profile),
        "synthetic_data": bool(model_meta.get("synthetic_data", str(cfg.profile) != "full")),
        "score": "1 - distância de Hamming normalizada entre templates BioHash",
        "decision_rule": "aceitar se escore >= limiar",
        "method": _METHOD,
        "default_operating_point": str(settings["mvp"]["operating_point"]),
        "default_scenario": str(settings["mvp"]["threshold_scenario"]),
        "embedding_dim": int(embeddings.shape[1]),
        "n_val_images": int(len(pairs.image_ids)),
        "n_val_subjects": int(len(pairs.subjects)),
        "unprotected_val_eer": unprotected_eer,
        "cosine_thresholds": model_meta.get("thresholds", {}),
        "by_bits": by_bits,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    log.info("limiares protegidos gravados em %s", out_path)
    return document


def load_thresholds(model_dir: str | os.PathLike) -> dict:
    """Lê ``protected_thresholds.json`` do diretório do modelo.

    Raises:
        FileNotFoundError: se o modelo ainda não foi calibrado.
    """
    path = thresholds_path(model_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"limiares protegidos não encontrados em {path}. Execute: "
            "python -m irisauth.mvp.cli --config <yaml> --fold <K> calibrate"
        )
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA:
        raise ValueError(
            f"{path}: esquema {document.get('schema')!r} diferente do esperado ({SCHEMA}) (arquivo de uma versão "
            "anterior, possivelmente do esquema de repetições por semente); recalibre com: "
            "python -m irisauth.mvp.cli --config <yaml> --fold <K> calibrate --force"
        )
    return document


def operating_threshold(
    model_dir: str | os.PathLike,
    n_bits: int,
    operating_point: str = "fmr_0.001",
    scenario: str = "stolen",
    model_sha256: str | None = None,
) -> tuple[float, dict]:
    """Limiar protegido do ponto de operação pedido: ``(limiar, informações)``.

    Args:
        model_dir: diretório do modelo (com ``protected_thresholds.json``).
        n_bits: tamanho do template.
        operating_point: ``"eer"`` ou ``"fmr_<alvo>"`` (ex.: ``"fmr_0.001"``).
        scenario: ``"stolen"`` (padrão, conservador) ou ``"secret"``.
        model_sha256: se dado, confere que a calibração é do mesmo arquivo de modelo.

    ``informações`` traz as taxas de validação do ponto, o cenário, o conjunto de
    pares e o caminho do arquivo, para registro junto aos resultados.
    """
    document = load_thresholds(model_dir)
    if model_sha256 is not None and document.get("model_sha256") != model_sha256:
        raise ValueError(
            f"{thresholds_path(model_dir)} foi calibrado para outro modelo; recalibre "
            "(python -m irisauth.mvp.cli --config <yaml> --fold <K> calibrate --force)"
        )
    entry = document.get("by_bits", {}).get(str(int(n_bits)))
    if entry is None:
        raise KeyError(
            f"não há limiar calibrado para {int(n_bits)} bits em {thresholds_path(model_dir)} "
            f"(existentes: {sorted(document.get('by_bits', {}), key=int)})"
        )
    block = entry["scenarios"].get(scenario)
    if block is None:
        raise KeyError(f"cenário de calibração desconhecido: {scenario!r} (use 'stolen' ou 'secret')")
    if operating_point not in block["thresholds"]:
        raise KeyError(
            f"ponto de operação {operating_point!r} indisponível (existentes: {sorted(block['thresholds'])})"
        )
    threshold = float(block["thresholds"][operating_point])
    info = {
        "threshold": threshold,
        "operating_point": operating_point,
        "scenario": scenario,
        "n_bits": int(n_bits),
        "validation": block["details"][operating_point],
        "val_eer": block["val_eer"],
        "pairset": document.get("pairset"),
        "model_sha256": document.get("model_sha256"),
        "source": str(thresholds_path(model_dir)),
    }
    return threshold, info
