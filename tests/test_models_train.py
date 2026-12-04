"""Treino, extração de embeddings e carregamento do modelo no perfil de fumaça miniatura (CPU).

Os treinos aqui duram poucas épocas e servem só para verificar o encanamento
(arquivos, formatos, impressão digital, retomada, trava, consistência do pré-processamento);
nenhum número produzido é resultado experimental (os dados são SINTÉTICOS).

A repetição é o FOLD. O perfil miniatura executa os folds 0 e 1, cujas sementes
(``protocol.fold_seeds`` = 11 e 23) diferem dos índices de propósito: um código que use o
índice do fold como semente (ou o contrário) falha aqui.
"""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

FOLD = 0
RESUME_FOLD = 1
FOLD_SEEDS = {0: 11, 1: 23}
EPOCHS = 5
# Aquecimento curto para caber em poucas épocas: 1 época sem margem + rampa de 2 épocas (W = 3).
# Com 5 épocas as margens são 0; 0; 0,25; 0,5; 0,5: as épocas 4 e 5 são de margem cheia.
FAST = {"arcface": {"margin_hold_epochs": 1, "margin_warmup_epochs": 2}, "train": {"log_every_steps": 1}}
FAST_W = 3


@pytest.fixture(scope="module", autouse=True)
def _tf_cpu():
    from irisauth.config import configure_tensorflow

    try:
        configure_tensorflow(device="cpu")
    except RuntimeError:
        pass


@pytest.fixture(scope="module")
def fast_cfg(smoke_cfg_path):
    """Perfil miniatura com aquecimento da margem encurtado."""
    from irisauth.config import load_config

    return load_config(smoke_cfg_path, overrides=FAST)


@pytest.fixture(scope="module")
def trained(fast_cfg):
    """Treina o fold 0 por 5 épocas no perfil miniatura e devolve (cfg, meta, diretório)."""
    from irisauth.data import e1_dir
    from irisauth.models import train

    meta = train.train(fast_cfg, FOLD, epochs=EPOCHS, force=True, device="cpu")
    return fast_cfg, meta, e1_dir(fast_cfg, FOLD)


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(base) -> dict:
    """Todos os arquivos e pastas sob ``base`` com tamanho e mtime (para provar que nada mudou)."""
    out = {}
    for path in sorted(base.rglob("*")):
        stat = path.stat()
        out[str(path.relative_to(base))] = (path.is_dir(), None if path.is_dir() else stat.st_size, stat.st_mtime_ns)
    return out


def _history(out_dir) -> list[dict]:
    with (out_dir / "history.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class Interrupted(Exception):
    pass


def _interrupt_after(monkeypatch, train, n_epochs: int):
    """Faz o treino falhar logo depois do checkpoint e do histórico da época ``n_epochs``."""
    original = train._write_history
    calls = {"n": 0}

    def flaky(path, rows):
        original(path, rows)
        calls["n"] += 1
        if calls["n"] == n_epochs:
            raise Interrupted()

    monkeypatch.setattr(train, "_write_history", flaky)
    return original


# ----------------------------------------------------------------------------
# Contabilidade do fim de época (função pura, sem TensorFlow)
# ----------------------------------------------------------------------------

def _params(**overrides):
    """Paciências e margens do perfil completo (configs/base.yaml)."""
    base = dict(
        margin_hold_epochs=0, margin_warmup_epochs=10,
        early_stopping_patience=10, early_stopping_min_delta=0.0,
        reduce_lr_patience=7, reduce_lr_factor=0.1, reduce_lr_min_delta=1e-4, min_learning_rate=1e-6,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _run_bookkeeping(seq, params, lr=1e-3, roundtrip=False):
    """Aplica ``epoch_bookkeeping`` a uma sequência de EER de validação, como o laço de treino faz."""
    from irisauth.models.train import epoch_bookkeeping, new_training_state

    state = new_training_state({}, lr)
    flags, stop_epoch = [], None
    for epoch, value in enumerate(seq):
        if state["stop_reason"]:
            break
        if roundtrip:      # como em uma retomada: o estado passa pelo state.json a cada época
            state = json.loads(json.dumps(state))
        improved, _ = epoch_bookkeeping(state, epoch, value, 0.5, float(state["learning_rate"]), params)
        flags.append(improved)
        if state["stop_reason"]:
            stop_epoch = epoch + 1
    return state, flags, stop_epoch


def _replay(eers, W, es_pat=10, rlr_pat=7, es_delta=0.0, rlr_delta=1e-4, lr=1e-3, factor=0.1, min_lr=1e-6,
            mode="current", restrict_selection=False):
    """Implementação de REFERÊNCIA, independente do código do treino.

    Copiada de ``revisao_ml/verificacao/cnv01_replay.py`` (revisão de 11/11/2026): ``mode="current"``
    é a contabilidade antiga (referências herdadas do aquecimento); ``mode="reset"`` com
    ``restrict_selection=True`` é a regra corrigida (M4).
    """
    st = dict(best=None, best_epoch=None, es_best=None, es_wait=0, rlr_best=None, rlr_wait=0)
    reductions, stop = [], None
    for epoch, v in enumerate(eers):
        if mode == "reset" and W > 0 and epoch == W:
            st.update(es_best=None, es_wait=0, rlr_best=None, rlr_wait=0)
            if restrict_selection:
                st.update(best=None, best_epoch=None)
        if st["best"] is None or v < st["best"]:
            st["best"], st["best_epoch"] = v, epoch + 1
        warm = epoch >= W
        if st["es_best"] is None or v < st["es_best"] - es_delta:
            st["es_best"], st["es_wait"] = v, 0
        elif warm:
            st["es_wait"] += 1
        if st["rlr_best"] is None or v < st["rlr_best"] - rlr_delta:
            st["rlr_best"], st["rlr_wait"] = v, 0
        elif warm:
            st["rlr_wait"] += 1
            if st["rlr_wait"] >= rlr_pat:
                new = max(lr * factor, min_lr)
                if new < lr * (1 - 1e-9):
                    lr = new
                    reductions.append(epoch + 1)
                st["rlr_wait"] = 0
        if st["es_wait"] >= es_pat:
            stop = epoch + 1
            break
    return dict(stop_epoch=stop, lr_reductions_after=reductions, best_epoch=st["best_epoch"], best=st["best"])


def _summary(state, stop_epoch):
    return dict(
        stop_epoch=stop_epoch,
        lr_reductions_after=[r["after_epoch"] for r in state["lr_reductions"]],
        best_epoch=state["best_epoch"],
        best=state["best_eer"],
    )


# Sequências de referência de revisao_ml/verificacao/cnv01_sim.py (perfil completo: W = 10, paciências 7 e 10).
SIM_WARMUP = [0.34, 0.25, 0.18, 0.14, 0.11, 0.09, 0.08, 0.060, 0.075, 0.085]
SIM_A = SIM_WARMUP + [0.120 - 0.006 * i for i in range(10)] + [0.05] * 5
SIM_B = [0.34, 0.30, 0.27, 0.24, 0.22, 0.20, 0.18, 0.16, 0.15, 0.14] + [0.120 - 0.006 * i for i in range(10)] + [0.05] * 2
SIM_C = SIM_WARMUP + [0.100, 0.095, 0.090, 0.085, 0.080, 0.070, 0.062, 0.055, 0.050, 0.048]
# Traço de revisao_ml/verificacao/cnv01_replay.py.
REPLAY_SEQ = [0.34, 0.30, 0.26, 0.22, 0.19, 0.16, 0.14, 0.080, 0.13, 0.14] + [0.20 - 0.004 * i for i in range(40)]


def test_bookkeeping_minimum_in_warmup_no_longer_cuts_the_run():
    """Mínimo na época 8 (margem 0,35) e épocas de margem cheia melhorando entre si (sequência A da revisão)."""
    # o defeito, pela implementação de referência da regra antiga: corte da taxa após a época 17, parada
    # na época 20 e modelo da época 8 (valores impressos em cnv01_sim.out)
    old = _replay(SIM_A, 10)
    assert old == dict(stop_epoch=20, lr_reductions_after=[17], best_epoch=8, best=0.060)

    state, flags, stop_epoch = _run_bookkeeping(SIM_A, _params())
    assert stop_epoch is None and state["stop_reason"] is None        # sem parada na época 20
    assert state["lr_reductions"] == [] and state["learning_rate"] == 1e-3   # sem corte na época 17
    assert state["best_epoch"] == 21 and state["best_epoch"] >= 10 + 1
    assert state["best_eer"] == pytest.approx(0.05)
    assert flags[10] is True                                          # a época W + 1 é sempre "melhora"
    assert flags[11:21] == [True] * 10 and flags[21:] == [False] * 4
    assert (state["warmup_best_epoch"], state["warmup_best_val_eer"]) == (8, 0.060)
    assert state["warmup_best_threshold"] == 0.5
    assert _summary(state, stop_epoch) == _replay(SIM_A, 10, mode="reset", restrict_selection=True)

    # sequência C: o melhor do aquecimento só seria batido na época 18, uma época depois do corte prematuro
    assert _replay(SIM_C, 10)["lr_reductions_after"] == [17]
    state, _, stop_epoch = _run_bookkeeping(SIM_C, _params())
    assert state["lr_reductions"] == [] and stop_epoch is None and state["best_epoch"] == 20

    # traço do verificador (40 épocas de margem cheia, monotônicas)
    state, _, stop_epoch = _run_bookkeeping(REPLAY_SEQ, _params())
    assert _summary(state, stop_epoch) == _replay(REPLAY_SEQ, 10, mode="reset", restrict_selection=True)
    assert state["best_epoch"] == 50 and state["lr_reductions"] == [] and stop_epoch is None
    assert state["warmup_best_epoch"] == 8


def test_bookkeeping_unchanged_when_warmup_is_worse_than_full_margin_epochs():
    """Aquecimento pior que as épocas de margem cheia: mesmos cortes de taxa e mesma parada de antes."""
    for seq in (SIM_B, SIM_B + [0.05] * 40, SIM_B[:20] + [0.066] * 30):
        state, _, stop_epoch = _run_bookkeeping(seq, _params())
        assert _summary(state, stop_epoch) == _replay(seq, 10, mode="current")
        assert _summary(state, stop_epoch) == _replay(seq, 10, mode="reset", restrict_selection=True)
    # no platô longo a regra de fato dispara: reduções após 7 épocas sem melhora e parada após 10
    state, _, stop_epoch = _run_bookkeeping(SIM_B + [0.05] * 40, _params())
    assert [r["after_epoch"] for r in state["lr_reductions"]] == [28] and stop_epoch == 31
    assert state["lr_reductions"][0]["learning_rate"] == pytest.approx(1e-4)
    assert state["best_epoch"] == 21 and state["stop_reason"] == "early_stopping"


def test_bookkeeping_earliest_lr_cut_and_stop_count_full_margin_epochs_only():
    """Sem nenhuma melhora depois da primeira época de margem cheia: corte após W + 8 e parada em W + 11."""
    for hold, warmup in ((0, 10), (10, 20), (1, 2)):
        W = hold + warmup
        seq = [0.30 - 0.01 * i for i in range(W)] + [0.20] * 30
        state, _, stop_epoch = _run_bookkeeping(seq, _params(margin_hold_epochs=hold, margin_warmup_epochs=warmup))
        assert [r["after_epoch"] for r in state["lr_reductions"]] == [W + 8]
        assert stop_epoch == W + 11
        assert state["best_epoch"] == W + 1        # o modelo escolhido é de margem cheia, mesmo sendo pior
        assert state["warmup_best_epoch"] == W and state["warmup_best_val_eer"] == pytest.approx(seq[W - 1])


def test_bookkeeping_without_warmup_and_run_shorter_than_warmup():
    rng = np.random.default_rng(7)
    # W = 0: nada é zerado; idêntico à regra antiga em qualquer sequência
    for _ in range(50):
        seq = rng.uniform(0.05, 0.4, size=40).round(4).tolist()
        state, _, stop_epoch = _run_bookkeeping(seq, _params(margin_warmup_epochs=0))
        assert _summary(state, stop_epoch) == _replay(seq, 0, mode="current")
        assert state["warmup_best_epoch"] is None and state["warmup_best_val_eer"] is None
    # treino mais curto que o aquecimento: fica com o melhor do aquecimento, sem contar paciência
    state, flags, stop_epoch = _run_bookkeeping(SIM_WARMUP[:9], _params())
    assert state["best_epoch"] == 8 and state["best_eer"] == 0.060
    assert state["warmup_best_epoch"] is None        # o descarte não aconteceu: o melhor ainda é provisório
    assert state["es_wait"] == 0 and state["rlr_wait"] == 0 and stop_epoch is None
    assert flags == [True] * 8 + [False]


def test_bookkeeping_matches_reference_on_random_sequences_and_survives_resume():
    """Propriedade: igual à implementação de referência; e o estado que passa pelo JSON (retomada) dá o mesmo fim."""
    rng = np.random.default_rng(20261111)
    for _ in range(300):
        W = int(rng.integers(0, 13))
        n = int(rng.integers(1, 60))
        # degraus de 0,002 e empates frequentes exercitam os dois min_delta
        seq = (rng.integers(20, 200, size=n) * 0.002).round(4).tolist()
        es_pat, rlr_pat = int(rng.integers(1, 12)), int(rng.integers(1, 9))
        params = _params(margin_hold_epochs=W // 2, margin_warmup_epochs=W - W // 2,
                         early_stopping_patience=es_pat, reduce_lr_patience=rlr_pat)
        state, flags, stop_epoch = _run_bookkeeping(seq, params)
        want = _replay(seq, W, es_pat=es_pat, rlr_pat=rlr_pat, mode="reset", restrict_selection=True)
        assert _summary(state, stop_epoch) == want, (W, seq)
        if W > 0 and len(flags) > W:
            assert flags[W] is True and state["best_epoch"] >= W + 1
        # retomada em qualquer época, inclusive na fronteira do aquecimento: mesmo estado final
        resumed, flags2, stop2 = _run_bookkeeping(seq, params, roundtrip=True)
        assert resumed == state and flags2 == flags and stop2 == stop_epoch


# ----------------------------------------------------------------------------
# Impressão digital (sem TensorFlow)
# ----------------------------------------------------------------------------

PAYLOAD_KEYS = {
    "model", "train", "augment", "preprocess", "mixed_precision", "fold", "fold_seed", "cv", "variant",
    "num_classes", "split_content_sha256", "train_class_ids_sha256", "train_val_rows_sha256",
    "val_pairs_content_sha256",
}


def test_fingerprint_payload_content(smoke_cfg, smoke_cfg_path):
    from irisauth.config import load_config
    from irisauth.data import layout
    from irisauth.models import train
    from irisauth.models.train import fingerprint_of, payload_differences, training_fingerprint_payload

    payload = training_fingerprint_payload(smoke_cfg, FOLD)
    assert set(payload) == PAYLOAD_KEYS
    assert payload["fold"] == FOLD and payload["fold_seed"] == FOLD_SEEDS[FOLD] and payload["variant"] is None
    assert payload["cv"] == {"n_folds": 5, "partition_seed": 20261215, "n_val_subjects": 2}
    assert payload["preprocess"] == {"height": 150, "width": 150, "pad_value": 255}
    assert payload["mixed_precision"] is False and payload["num_classes"] == 12
    assert not {"epochs", "log_every_steps", "eval_batch_size"} & set(payload["train"])
    assert {"scale", "margin", "margin_start", "margin_hold_epochs", "margin_warmup_epochs", "learning_rate",
            "batch_size", "early_stopping_patience", "reduce_lr_patience"} <= set(payload["train"])
    assert payload["model"]["dropout_rates"] == [0.1, 0.1, 0.25, 0.25, 0.25, 0.45, 0.5]
    assert payload["augment"]["enabled"] is True
    split = layout.load_split(smoke_cfg, FOLD)
    assert payload["split_content_sha256"] == layout.split_content_sha256(split)
    manifest = layout.load_manifest(smoke_cfg, "thousand")
    assert payload["train_val_rows_sha256"] == layout.rows_content_sha256(
        layout.split_images(smoke_cfg, FOLD, "train", manifest), layout.split_images(smoke_cfg, FOLD, "val", manifest))
    assert payload["val_pairs_content_sha256"] == layout.pairset_content_sha256(
        layout.load_pairs(smoke_cfg, layout.thousand_pairset_name("val", FOLD)))
    # nada que dependa de arquivo, caminho, código ou dispositivo
    text = json.dumps(payload)
    assert str(smoke_cfg.paths.artifacts) not in text and "sha256\": null" not in text
    assert json.loads(text) == payload                       # já está na forma canônica do JSON

    def changed(**overrides):
        other = training_fingerprint_payload(load_config(smoke_cfg_path, overrides=overrides), FOLD)
        return payload_differences(payload, other), fingerprint_of(other) != fingerprint_of(payload)

    # NÃO mudam a impressão digital: seções alheias, limite de épocas, lote de inferência, log, dispositivo,
    # política de NaN e alvos de FMR
    for overrides in (
        {"e2": {"chave_nova": 1}}, {"e1": {"nan_policy": "omit", "fmr_targets": [0.05]}}, {"app": {"port": 9999}},
        {"baseline": {"workers": 2}}, {"train": {"epochs": 7, "eval_batch_size": 16, "log_every_steps": 0}},
        {"runtime": {"device": "cpu", "num_workers": 1}}, {"chain": {"gas_limit": 1}},
    ):
        assert changed(**overrides) == ([], False), overrides
    # mudam, e a diferença nomeia a chave
    cases = {
        "train.scale": {"arcface": {"scale": 16.0}},
        "train.margin": {"arcface": {"margin": 0.35}},
        "train.margin_warmup_epochs": {"arcface": {"margin_warmup_epochs": 7}},
        "train.learning_rate": {"train": {"learning_rate": 0.0003}},
        "train.clipnorm": {"train": {"clipnorm": 1.0}},
        "augment.enabled": {"train": {"augment": {"enabled": False}}},
        "model.gaussian_noise": {"model": {"gaussian_noise": 0.0}},
        "model.dropout_rates": {"model": {"dropout_rates": [0.1, 0.1, 0.25, 0.25, 0.25, 0.25, 0.4]}},
        "mixed_precision": {"runtime": {"mixed_precision": True}},
        "fold_seed": {"protocol": {"fold_seeds": [12, 23, 37, 53, 71]}},
    }
    for key, overrides in cases.items():
        differences, differs = changed(**overrides)
        assert differs and len(differences) == 1 and differences[0].startswith(key + ":"), (key, differences)
    # outro fold: outra partição, outras linhas, outros pares, outra semente
    other = training_fingerprint_payload(smoke_cfg, RESUME_FOLD)
    keys = {line.split(":")[0] for line in payload_differences(payload, other)}
    assert keys == {"fold", "fold_seed", "split_content_sha256", "train_class_ids_sha256", "train_val_rows_sha256",
                    "val_pairs_content_sha256"}
    assert train.fingerprint_of(payload) == train.new_training_state(payload, 1e-3)["fingerprint"]


def test_fingerprint_payload_needs_neither_tensorflow_nor_the_image_cache(smoke_cfg, smoke_cfg_path):
    """``training_fingerprint_payload`` roda em um processo que nunca importa o TensorFlow nem abre o cache."""
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload

    code = (
        "import json, sys\n"
        "from irisauth.config import load_config\n"
        "from irisauth.data import preprocess\n"
        "from irisauth.models import train\n"
        "def boom(*args, **kwargs):\n"
        "    raise AssertionError('o cache de imagens não pode ser lido')\n"
        "preprocess.load_cache = train.load_cache = boom\n"
        "preprocess.read_cache_meta = train.read_cache_meta = boom\n"
        "import numpy\n"
        "original_load = numpy.load\n"
        "def guarded_load(file, *args, **kwargs):\n"     # os pares são .npz; o cache de imagens é .npy
        "    assert not str(file).endswith('.npy'), 'o cache de imagens não pode ser lido'\n"
        "    return original_load(file, *args, **kwargs)\n"
        "numpy.load = guarded_load\n"
        "payload = train.training_fingerprint_payload(load_config(sys.argv[1]), 0)\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('tensorflow', 'keras'))\n"
        "print(json.dumps({'fingerprint': train.fingerprint_of(payload), 'tf_modules': loaded}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(smoke_cfg_path)], capture_output=True, text=True, timeout=120,
        env={**os.environ, "IRISAUTH_DEVICE": "cpu"},
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["tf_modules"] == []
    assert out["fingerprint"] == fingerprint_of(training_fingerprint_payload(smoke_cfg, FOLD))


def test_finished_model_epochs_rule_unit():
    """Regra do limite de épocas para um modelo pronto (sem treinar nada)."""
    from pathlib import Path

    from irisauth.models.train import _check_finished_model, fingerprint_of

    payload = {"fold": 0, "train": {"scale": 30.0}}
    base = {"fingerprint": fingerprint_of(payload), "fingerprint_payload": payload, "epochs_max": 100}

    def check(stop_reason, epochs_run, requested):
        _check_finished_model(dict(base, stop_reason=stop_reason, epochs_run=epochs_run), payload, 0, Path("x"), requested)

    check("max_epochs", 100, 100)                       # mesmo limite: aceito
    check("early_stopping", 37, 100)
    check("early_stopping", 37, 150)                    # parada antecipada sob limite MAIOR: aceito
    check("early_stopping", 37, 37)
    for requested in (150, 99):                         # terminou pelo limite e o limite mudou: recusado
        with pytest.raises(RuntimeError, match="limite"):
            check("max_epochs", 100, requested)
    with pytest.raises(RuntimeError, match="rodou 37 épocas"):
        check("early_stopping", 37, 36)                 # limite abaixo das épocas executadas: recusado
    with pytest.raises(RuntimeError, match="fingerprint_payload"):
        _check_finished_model({"stop_reason": "early_stopping", "epochs_run": 3, "epochs_max": 5}, payload, 0, Path("x"), 5)
    with pytest.raises(RuntimeError, match=r"train\.scale: 30\.0 -> 16\.0"):
        _check_finished_model(dict(base, stop_reason="early_stopping", epochs_run=3),
                              {"fold": 0, "train": {"scale": 16.0}}, 0, Path("x"), 100)


# ----------------------------------------------------------------------------
# Dados de treino
# ----------------------------------------------------------------------------

def test_training_data_uses_only_train_and_val_subjects(smoke_cfg):
    from irisauth.data import load_split
    from irisauth.data.preprocess import read_cache_meta
    from irisauth.models.train import load_training_data

    data = load_training_data(smoke_cfg, FOLD)
    split = load_split(smoke_cfg, FOLD)
    train_subjects = {c.split(":")[1] for c in data.class_ids}
    val_subjects = {i.split("/")[1] for i in data.val_ids}
    assert train_subjects == set(split["train_subjects"])
    assert val_subjects == set(split["val_subjects"])
    assert not (train_subjects | val_subjects) & set(split["test_subjects"])
    # classes = (indivíduo, olho): 6 indivíduos x 2 olhos, 4 imagens cada
    assert len(data.class_ids) == 12
    assert data.x_train.shape == (48, 150, 150) and data.x_train.dtype == np.uint8
    assert sorted(np.bincount(data.y_train).tolist()) == [4] * 12
    assert data.boxes.shape == (48, 4)
    assert data.x_val.shape[0] == len(data.val_ids) == len(data.pairset.image_ids)
    assert data.provenance["fold"] == FOLD and data.provenance["val_pairset"] == f"thousand_val_fold{FOLD}"
    assert data.provenance["cache_sha256"] == read_cache_meta(smoke_cfg, "thousand")["npy_sha256"]
    assert data.provenance["identical_rule"] == "exclude_same_content_hash"


def test_rejects_fold_outside_protocol(smoke_cfg):
    from irisauth.models import train

    # 999 e 11 (a SEMENTE do fold 0) não são índices de fold
    for bad in (999, FOLD_SEEDS[0], -1):
        with pytest.raises(ValueError, match="fold"):
            train.train(smoke_cfg, bad, epochs=1, device="cpu")
    # o fold 2 existe na partição, mas não está em protocol.folds ([0, 1]): não tem pares de validação
    with pytest.raises(ValueError, match="protocol.folds"):
        train.train(smoke_cfg, 2, epochs=1, device="cpu")
    assert not (smoke_cfg.paths.artifacts / "e1" / "fold2").exists()


# ----------------------------------------------------------------------------
# Treino concluído: saídas, metadados, histórico
# ----------------------------------------------------------------------------

def test_outputs_and_metadata(trained):
    from irisauth.data.preprocess import read_cache_meta
    from irisauth.models import train
    from irisauth.models.embedder import META_FILENAME, MODEL_FILENAME

    cfg, meta, out_dir = trained
    assert out_dir == cfg.paths.artifacts / "e1" / f"fold{FOLD}"
    assert (out_dir / MODEL_FILENAME).is_file()
    assert (out_dir / "history.csv").is_file()
    assert (out_dir / "train.log").is_file()
    # o checkpoint final é MANTIDO como trainer_state/ (pesos do modelo de treino, otimizador, estado, melhor modelo)
    assert not (out_dir / "checkpoint").exists()
    for name in ("last.weights.h5", "optimizer.npz", "state.json", "best.keras"):
        assert (out_dir / "trainer_state" / name).is_file()
    assert _sha(out_dir / "trainer_state" / "best.keras") == _sha(out_dir / MODEL_FILENAME)
    final_state = json.loads((out_dir / "trainer_state" / "state.json").read_text(encoding="utf-8"))
    assert final_state["epochs_done"] == EPOCHS and final_state["fingerprint"] == meta["fingerprint"]
    assert not (out_dir / "tentativas").exists()         # a primeira tentativa não tem o que arquivar

    on_disk = json.loads((out_dir / META_FILENAME).read_text(encoding="utf-8"))
    assert on_disk["system"] == "A" and on_disk["system_name"] == "cnn"
    # a repetição é o fold; a semente dos geradores é a do fold, nunca o índice
    assert "seed" not in on_disk
    assert on_disk["fold"] == FOLD and on_disk["fold_seed"] == FOLD_SEEDS[FOLD] != FOLD
    assert on_disk["device"]["seed"] == FOLD_SEEDS[FOLD]
    assert on_disk["n_folds"] == 5 and on_disk["partition_seed"] == 20261215 and on_disk["variant"] is None
    assert on_disk["profile"] == "smoke" and on_disk["synthetic_data"] is True
    assert on_disk["num_classes"] == 12
    assert on_disk["epochs_run"] == EPOCHS and on_disk["stop_reason"] == "max_epochs"
    assert 0.0 <= on_disk["val_eer"] <= 1.0
    assert set(on_disk["thresholds"]) == {"eer", "fmr_0.01", "fmr_0.001"}
    assert all(np.isfinite(v) for v in on_disk["thresholds"].values())
    assert on_disk["thresholds"]["fmr_0.001"] >= on_disk["thresholds"]["fmr_0.01"]
    for key in ("fmr_0.01", "fmr_0.001"):
        detail = on_disk["threshold_details"][key]
        assert detail["fmr"] <= detail["fmr_target"]
        assert detail["fnmr"] == pytest.approx(detail["fnmr_at_fmr_metrics"])
    assert on_disk["preprocess"] == {"height": 150, "width": 150, "pad_value": 255}
    assert on_disk["embedding_dim"] == 128 and on_disk["input_shape"] == [150, 150, 1]
    assert on_disk["device"]["device"] == "cpu"
    assert on_disk["train_seconds"] > 0
    for lib in ("tensorflow", "keras", "numpy", "opencv", "python"):
        assert on_disk["libraries"][lib]
    assert on_disk["config"]["arcface"]["margin"] == cfg.arcface.margin
    assert "bit a bit" in on_disk["nondeterminism"] and "ARQUIVO" in on_disk["nondeterminism"]
    assert on_disk["resumed_at_epochs"] == []
    assert meta["model_sha256"] == on_disk["model_sha256"] == _sha(out_dir / MODEL_FILENAME)

    # impressão digital: gravada com o conteúdo, igual à recalculada sem TensorFlow
    payload = train.training_fingerprint_payload(cfg, FOLD)
    assert on_disk["fingerprint_payload"] == payload and set(payload) == PAYLOAD_KEYS
    assert on_disk["fingerprint"] == train.fingerprint_of(payload)
    assert train.assert_model_matches_partition(cfg, FOLD)["model_sha256"] == on_disk["model_sha256"]
    # proveniência (só registro): hashes de arquivo, hash do cache, identificador do código
    data = on_disk["data"]
    assert data["val_pairset"] == f"thousand_val_fold{FOLD}" and data["fold"] == FOLD
    assert data["cache_sha256"] == read_cache_meta(cfg, "thousand")["npy_sha256"]
    assert data["split_content_sha256"] == payload["split_content_sha256"]
    assert data["train_class_ids_sha256"] == payload["train_class_ids_sha256"]
    for key in ("manifest_sha256", "split_sha256", "val_pairset_sha256"):
        assert len(data[key]) == 64
    assert on_disk["code_id"] is None and on_disk["code_dir"] is None
    assert "code_id" not in json.dumps(on_disk["fingerprint_payload"])
    assert len(on_disk["segments"]) == 1
    segment = on_disk["segments"][0]
    assert segment["start_epoch"] == 0 and segment["keras_seed"] == FOLD_SEEDS[FOLD] and segment["code_id"] is None
    assert segment["libraries"]["keras"] and segment["device"] == "cpu" and segment["pid"] == os.getpid()

    # seleção entre épocas de margem cheia (W = 3): melhor época >= 4, com a margem final
    rows = _history(out_dir)
    assert on_disk["first_full_margin_epoch"] == FAST_W + 1
    assert on_disk["best_epoch"] >= FAST_W + 1
    assert on_disk["margin_at_best_epoch"] == float(rows[on_disk["best_epoch"] - 1]["margin"]) == 0.5
    assert on_disk["selected_during_warmup"] is False
    warmup = [float(r["val_eer"]) for r in rows[:FAST_W]]
    assert on_disk["warmup_best_val_eer"] == pytest.approx(min(warmup))
    assert on_disk["warmup_best_epoch"] == warmup.index(min(warmup)) + 1
    assert on_disk["warmup_best_file"] == "warmup_best.keras" and (out_dir / "warmup_best.keras").is_file()
    assert on_disk["val_eer_during_training"] == pytest.approx(min(float(r["val_eer"]) for r in rows[FAST_W:]))

    # a trava fica em <artifacts>/train.lock, nunca é removida e está livre depois do treino
    status = train.lock_status(cfg)
    assert status["exists"] and not status["held"] and status["path"] == str(cfg.paths.artifacts / "train.lock")


def test_history_csv_and_log_lines(trained):
    from irisauth.models.train import HISTORY_COLUMNS

    _, meta, out_dir = trained
    rows = _history(out_dir)
    assert list(rows[0].keys()) == HISTORY_COLUMNS
    assert [int(r["epoch"]) for r in rows] == list(range(1, EPOCHS + 1))
    assert all(np.isfinite(float(r["loss"])) and 0.0 <= float(r["val_eer"]) <= 1.0 for r in rows)
    # aquecimento da margem (hold 1 época + rampa de 2, ver o fixture): 0; 0; 0,25; 0,5; 0,5
    assert [float(r["margin"]) for r in rows] == pytest.approx([0.0, 0.0, 0.25, 0.5, 0.5])
    for r in rows:
        assert np.isfinite(float(r["loss_no_margin"])) and 0.0 <= float(r["train_acc_no_margin"]) <= 1.0
        if float(r["margin"]) == 0.0:      # sem margem as duas perdas coincidem
            assert float(r["loss"]) == pytest.approx(float(r["loss_no_margin"]), rel=1e-4)
            assert float(r["train_acc"]) == pytest.approx(float(r["train_acc_no_margin"]))
        else:
            assert float(r["loss"]) > float(r["loss_no_margin"])
        # diagnósticos por época: cossenos dos pares de validação e memória
        assert -1.0 <= float(r["val_impostor_mean"]) <= 1.0 and -1.0 <= float(r["val_genuine_mean"]) <= 1.0
        assert float(r["val_genuine_std"]) >= 0.0 and float(r["val_impostor_std"]) >= 0.0
        assert float(r["rss_mb"]) > 100 and float(r["mem_available_mb"]) > 0 and float(r["swap_used_mb"]) >= 0
        assert np.isfinite(float(r["val_eer_threshold"]))
    best = [int(r["epoch"]) for r in rows if r["is_best"] == "1"]
    assert meta["best_epoch"] == best[-1]
    assert rows[FAST_W]["is_best"] == "1"          # a primeira época de margem cheia é sempre "melhora"

    log_text = (out_dir / "train.log").read_text(encoding="utf-8")
    epoch_lines = [line for line in log_text.splitlines() if "época 5/5" in line]
    assert len(epoch_lines) == 1
    for piece in ("EER val", "limiar", "cosseno genuíno", "RSS do processo", "memória disponível", "swap em uso"):
        assert piece in epoch_lines[0], piece
    assert "| média da época até aqui: perda" in log_text          # linha de progresso dentro da época
    assert "fim do aquecimento da margem" in log_text and "segmento 1" in log_text
    assert f"semente do fold {FOLD_SEEDS[FOLD]}" in log_text and "impressão digital do treino" in log_text


def test_finished_model_is_reused_only_with_the_same_fingerprint(trained, smoke_cfg_path):
    from irisauth.config import load_config
    from irisauth.models import train

    cfg, meta, out_dir = trained
    before = _tree(out_dir)

    # igual: nada é refeito
    again = train.train(cfg, FOLD, epochs=EPOCHS, device="cpu")
    assert again["model_sha256"] == meta["model_sha256"] and again["epochs_run"] == EPOCHS
    # chave nova em seção alheia (o que a etapa 2 e os acréscimos vão fazer): continua reaproveitado
    unrelated = load_config(smoke_cfg_path, overrides={**FAST, "e2": {"chave_nova": 123}, "e1": {"n_boot": 7},
                                                       "train": {"log_every_steps": 1, "eval_batch_size": 32}})
    assert train.train(unrelated, FOLD, epochs=EPOCHS, device="cpu")["model_sha256"] == meta["model_sha256"]
    assert _tree(out_dir) == before

    # configuração de treino alterada: ERRO que nomeia a chave; nada é tocado
    changed = load_config(smoke_cfg_path, overrides={**FAST, "arcface": {**FAST["arcface"], "scale": 16.0}})
    with pytest.raises(RuntimeError, match=r"train\.scale: 30\.0 -> 16\.0") as excinfo:
        train.train(changed, FOLD, epochs=EPOCHS, device="cpu")
    assert "--force" in str(excinfo.value) and "restaure" in str(excinfo.value)
    with pytest.raises(RuntimeError, match="scale"):
        train.assert_model_matches_partition(changed, FOLD)
    # sem os overrides do fixture a rampa da margem é outra (30 + 30 épocas): também recusado
    with pytest.raises(RuntimeError, match="margin_hold_epochs"):
        train.train(load_config(smoke_cfg_path), FOLD, epochs=EPOCHS, device="cpu")
    # terminou pelo limite de 5 épocas: outro limite não é o mesmo treino
    for other in (EPOCHS + 3, EPOCHS - 2):
        with pytest.raises(RuntimeError, match="limite"):
            train.train(cfg, FOLD, epochs=other, device="cpu")
    assert _tree(out_dir) == before


def test_split_file_changes_are_judged_by_content(fresh_smoke_cfg):
    """Partição regravada: mesmo conteúdo = reaproveita; dois indivíduos trocados = recusa. Metadados antigos = recusa."""
    from irisauth.data import layout
    from irisauth.models import train
    from irisauth.models.embedder import META_FILENAME

    cfg = fresh_smoke_cfg
    meta = train.train(cfg, FOLD, epochs=1, device="cpu")
    out_dir = layout.e1_dir(cfg, FOLD)
    assert meta["stop_reason"] == "max_epochs" and meta["epochs_max"] == 1
    # treino de 1 época com W = 60: o modelo escolhido é do aquecimento e isso fica declarado
    assert meta["selected_during_warmup"] is True and meta["margin_at_best_epoch"] == 0.0
    assert meta["warmup_best_epoch"] == 1 and meta["warmup_best_file"] == "model.keras"
    assert not (out_dir / "warmup_best.keras").exists()
    model_before = (out_dir / "model.keras").stat().st_mtime_ns

    split_path = layout.split_path(cfg, FOLD)
    original = split_path.read_text(encoding="utf-8")
    split = json.loads(original)

    # (a) chave extra e outra indentação: os bytes mudam, o conteúdo não -> reaproveitado
    split_path.write_text(json.dumps({**split, "comentario": "regravado à mão"}, indent=7), encoding="utf-8")
    assert layout.file_sha256(split_path) != meta["data"]["split_sha256"]
    assert train.train(cfg, FOLD, epochs=1, device="cpu")["model_sha256"] == meta["model_sha256"]

    # (b) modelo terminado com epochs=1 (max_epochs) e pedido com epochs=3 -> recusado
    with pytest.raises(RuntimeError, match="limite"):
        train.train(cfg, FOLD, epochs=3, device="cpu")

    # (c) dois indivíduos trocados entre treino e teste: a partição continua bem formada, mas é outra
    swapped = dict(split)
    a, b = split["train_subjects"][0], split["test_subjects"][0]
    swapped["train_subjects"] = sorted([b] + split["train_subjects"][1:])
    swapped["test_subjects"] = sorted([a] + split["test_subjects"][1:])
    split_path.write_text(json.dumps(swapped, indent=1), encoding="utf-8")
    layout.load_split(cfg, FOLD)                                   # as conferências baratas passam
    with pytest.raises(RuntimeError, match="split_content_sha256") as excinfo:
        train.train(cfg, FOLD, epochs=1, device="cpu")
    assert "train_val_rows_sha256" in str(excinfo.value) and "train_class_ids_sha256" in str(excinfo.value)
    with pytest.raises(RuntimeError, match="split_content_sha256"):
        train.assert_model_matches_partition(cfg, FOLD)
    assert (out_dir / "model.keras").stat().st_mtime_ns == model_before

    # (d) partição restaurada; metadados sem fingerprint_payload (modelo de código antigo) -> recusado
    split_path.write_text(original, encoding="utf-8")
    assert train.train(cfg, FOLD, epochs=1, device="cpu")["model_sha256"] == meta["model_sha256"]
    meta_path = out_dir / META_FILENAME
    stripped = {k: v for k, v in meta.items() if k != "fingerprint_payload"}
    meta_path.write_text(json.dumps(stripped, default=str), encoding="utf-8")
    with pytest.raises(RuntimeError, match="fingerprint_payload"):
        train.train(cfg, FOLD, epochs=1, device="cpu")
    assert (out_dir / "model.keras").stat().st_mtime_ns == model_before


def test_training_lock_blocks_a_second_training_and_nothing_is_deleted(trained):
    """Trava detida por OUTRA descrição de arquivo aberta: ``train()`` falha, cita o PID e não apaga nada."""
    from irisauth.models import train

    cfg, meta, out_dir = trained
    before = _tree(out_dir)
    lock = train.lock_path(cfg)
    fd = os.open(str(lock), os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"pid": 4242424, "started_at": "2026-11-11T23:00:00-0300", "fold": 3}).encode())
        assert train.lock_status(cfg)["held"] and train.lock_status(cfg)["holder"]["pid"] == 4242424
        for force in (True, False):
            with pytest.raises(RuntimeError, match="PID 4242424") as excinfo:
                train.train(cfg, FOLD, epochs=EPOCHS, force=force, device="cpu")
            assert "fold 3" in str(excinfo.value)
        # outro fold e outro limite: a trava é do diretório de artefatos inteiro
        with pytest.raises(RuntimeError, match="PID 4242424"):
            train.train(cfg, RESUME_FOLD, epochs=1, force=True, device="cpu")
        assert _tree(out_dir) == before and not (out_dir / "tentativas").exists()
        # quem não pegou a trava não apagou o registro de quem a detém
        assert json.loads(lock.read_text(encoding="utf-8"))["pid"] == 4242424
    finally:
        os.close(fd)
    # trava liberada (o processo que a detinha fechou o arquivo): o comando volta a funcionar
    assert train.train(cfg, FOLD, epochs=EPOCHS, device="cpu")["model_sha256"] == meta["model_sha256"]
    assert json.loads(lock.read_text(encoding="utf-8"))["pid"] == os.getpid()


def test_plan_of_a_finished_model_and_dry_run_refusal(trained, smoke_cfg_path):
    from irisauth.config import load_config
    from irisauth.models import train

    cfg, meta, out_dir = trained
    before = _tree(cfg.paths.artifacts)
    plan = train.plan_training(cfg, FOLD, epochs=EPOCHS, device="cpu")
    assert plan["action"] == "skip" and plan["fingerprint"] == meta["fingerprint"]
    assert plan["num_classes"] == 12 and plan["n_train_images"] == 48 and plan["steps_per_epoch"] == 2
    assert plan["first_full_margin_epoch"] == FAST_W + 1 and plan["device"]["device"] == "cpu"
    assert plan["model_parameters"] == meta["model_parameters"] < plan["trainer_parameters"]
    assert any("PULAR" in line for line in train.format_plan(plan))
    assert train.plan_training(cfg, FOLD, epochs=EPOCHS, force=True, device="cpu")["action"] == "fresh"
    # as recusas do treino real valem no --dry-run
    changed = load_config(smoke_cfg_path, overrides={**FAST, "arcface": {**FAST["arcface"], "scale": 16.0}})
    with pytest.raises(RuntimeError, match="scale"):
        train.plan_training(changed, FOLD, epochs=EPOCHS, device="cpu")
    assert _tree(cfg.paths.artifacts) == before


def test_dry_run_creates_nothing(fresh_smoke_cfg, capsys):
    from irisauth.data import layout
    from irisauth.data.preprocess import build_cache
    from irisauth.models import train

    cfg = fresh_smoke_cfg
    base = cfg.config_path.parent
    args = ["--config", str(cfg.config_path), "--fold", str(FOLD), "--dry-run", "--device", "cpu"]

    # sem o cache: o --dry-run NÃO o reconstrói (gravaria arquivos); falha com instrução e não cria nada
    before = _tree(base)
    assert train.main(args) == 1
    assert "--cache" in capsys.readouterr().err
    assert _tree(base) == before and not (cfg.paths.artifacts / "e1").exists()

    build_cache(cfg, "thousand")
    before = _tree(base)
    assert train.main(args) == 0
    out = capsys.readouterr().out
    assert _tree(base) == before                              # nenhum arquivo ou pasta novo ou alterado
    assert not layout.e1_dir(cfg, FOLD).exists() and not (cfg.paths.artifacts / "e1").exists()
    assert not train.lock_path(cfg).exists() and not cfg.paths.results.exists()
    for piece in ("PLANO DO TREINO", "12 classes", "48 imagens", "2 passos por época", "TREINAR DO ZERO",
                  f"semente do fold: {FOLD_SEEDS[FOLD]}", "thousand_val_fold0", "24 pares genuínos",
                  "64 pares impostores", "DADOS SINTÉTICOS", "dispositivo: cpu", "ainda não existe",
                  "nada foi criado nem alterado", str(layout.e1_dir(cfg, FOLD))):
        assert piece in out, piece
    # fold fora do protocolo no --dry-run: erro curto, nada criado
    assert train.main(["--config", str(cfg.config_path), "--fold", "11", "--dry-run", "--device", "cpu"]) == 1
    assert "ERRO" in capsys.readouterr().err and _tree(base) == before


# ----------------------------------------------------------------------------
# Carregamento do modelo e embeddings
# ----------------------------------------------------------------------------

def test_embedder_matches_training_preprocessing_and_cache(trained):
    from irisauth.data import image_path, load_manifest
    from irisauth.data.preprocess import load_cache, read_gray
    from irisauth.models.embedder import load_embedder

    cfg, meta, out_dir = trained
    embedder = load_embedder(out_dir)
    assert embedder.embedding_dim == 128 and embedder.template_nbytes == 512
    assert embedder.thresholds == pytest.approx(meta["thresholds"])
    assert embedder.threshold("eer") == pytest.approx(meta["thresholds"]["eer"])
    assert embedder.meta["fold"] == FOLD
    with pytest.raises(KeyError):
        embedder.threshold("fmr_0.5")

    manifest = load_manifest(cfg, "interval")
    cache, cache_ids = load_cache(cfg, "interval")
    assert cache_ids == manifest["image_id"].tolist()
    paths = [image_path(cfg, rel) for rel in manifest["rel_path"][:5]]

    from_cache = embedder.embed_preprocessed(np.asarray(cache[:5]))
    from_paths = embedder.embed_paths(paths)
    from_arrays = embedder.embed_arrays([read_gray(p) for p in paths])
    assert from_paths.shape == (5, 128) and from_paths.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(from_paths, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(from_paths, from_cache, atol=1e-5)
    np.testing.assert_allclose(from_arrays, from_cache, atol=1e-5)
    # uma imagem por vez dá o mesmo resultado que em lote (o preenchimento do lote não interfere)
    single = np.concatenate([embedder.embed_paths([p]) for p in paths])
    np.testing.assert_allclose(single, from_cache, atol=1e-5)
    one = embedder.embed_arrays(read_gray(paths[0]))
    assert one.shape == (1, 128)
    # imagem colorida (BGR) equivalente à versão em tons de cinza
    gray = read_gray(paths[0])
    np.testing.assert_allclose(embedder.embed_arrays([np.stack([gray] * 3, axis=-1)]), one, atol=1e-5)
    assert embedder.embed_paths([]).shape == (0, 128)
    with pytest.raises(ValueError):
        embedder.embed_preprocessed(np.zeros((2, 64, 64), dtype=np.uint8))


def test_embedder_does_not_retrace(trained):
    from irisauth.models.embedder import load_embedder

    _, _, out_dir = trained
    embedder = load_embedder(out_dir, batch_size=8)
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 5, 8, 9, 17, 1, 4):
        out = embedder.embed_preprocessed(rng.integers(0, 255, size=(n, 150, 150), dtype=np.uint8))
        assert out.shape == (n, 128)
    assert embedder._infer.experimental_get_tracing_count() == 1


def test_load_embedder_missing_model(tmp_path):
    from irisauth.models.embedder import load_embedder

    with pytest.raises(FileNotFoundError):
        load_embedder(tmp_path)


def test_load_embedder_checks_the_model_file_against_the_metadata(trained, tmp_path):
    """O arquivo ``model.keras`` tem de ser o descrito em ``model_meta.json`` (hash do arquivo)."""
    from irisauth.models.embedder import META_FILENAME, MODEL_FILENAME, load_embedder

    _, meta, out_dir = trained
    copy = tmp_path / "fold0"
    copy.mkdir()
    shutil.copy2(out_dir / MODEL_FILENAME, copy / MODEL_FILENAME)
    shutil.copy2(out_dir / META_FILENAME, copy / META_FILENAME)
    assert load_embedder(copy, warm_up=False).meta["model_sha256"] == meta["model_sha256"]

    # outro arquivo de modelo (aqui o melhor do aquecimento, que é um modelo válido) com os metadados do principal
    shutil.copy2(out_dir / "warmup_best.keras", copy / MODEL_FILENAME)
    with pytest.raises(RuntimeError, match="model_sha256"):
        load_embedder(copy, warm_up=False)
    shutil.copy2(out_dir / MODEL_FILENAME, copy / MODEL_FILENAME)
    # metadados sem o hash, ou do esquema antigo (campo seed, sem fold): recusados
    (copy / META_FILENAME).write_text(json.dumps({k: v for k, v in meta.items() if k != "model_sha256"}, default=str),
                                      encoding="utf-8")
    with pytest.raises(RuntimeError, match="model_sha256"):
        load_embedder(copy, warm_up=False)
    old = {k: v for k, v in meta.items() if k not in ("fold", "fold_seed")}
    old["seed"] = 11
    (copy / META_FILENAME).write_text(json.dumps(old, default=str), encoding="utf-8")
    with pytest.raises(RuntimeError, match="esquema antigo"):
        load_embedder(copy, warm_up=False)


@pytest.mark.parametrize("dataset", ["thousand", "interval", "lamp"])
def test_embed_cli_writes_conventional_npz(trained, dataset, tmp_path):
    from irisauth.data import embeddings_path, load_manifest
    from irisauth.models import embed

    cfg, meta, _ = trained
    # a CLI recebe o YAML; os overrides do fixture precisam estar nele para o modelo conferir
    yaml_path = tmp_path / "fast.yaml"
    import yaml
    yaml_path.write_text(yaml.safe_dump({"_base_": str(cfg.config_path), **FAST}), encoding="utf-8")
    assert embed.main(["--config", str(yaml_path), "--fold", str(FOLD), "--dataset", dataset,
                       "--device", "cpu"]) == 0
    path = embeddings_path(cfg, FOLD, dataset)
    assert path == cfg.paths.artifacts / "e1" / f"fold{FOLD}" / f"embeddings_{dataset}.npz"
    manifest = load_manifest(cfg, dataset)
    with np.load(path, allow_pickle=False) as data:
        assert {"image_ids", "embeddings"} <= set(data.files)
        ids, emb = data["image_ids"], data["embeddings"]
        info = json.loads(str(data["meta"]))
    assert [str(i) for i in ids] == manifest["image_id"].tolist()
    assert emb.dtype == np.float32 and emb.shape == (len(manifest), 128)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)
    assert info["model_sha256"] == meta["model_sha256"] and info["dataset"] == dataset
    assert info["fold"] == FOLD and info["fold_seed"] == FOLD_SEEDS[FOLD] and "seed" not in info
    assert info["variant"] is None and info["system_name"] == "cnn"
    assert info["model_fingerprint"] == meta["fingerprint"]

    # segunda chamada reaproveita o arquivo
    mtime = path.stat().st_mtime_ns
    embed.embed_dataset(cfg, FOLD, dataset, device="cpu")
    assert path.stat().st_mtime_ns == mtime
    ids2, emb2, info2 = embed.load_embeddings(cfg, FOLD, dataset)
    np.testing.assert_array_equal(emb2, emb)
    assert info2["fold"] == FOLD


def test_embeddings_give_scores_for_the_shared_pair_sets(trained):
    from irisauth.data import load_pairs
    from irisauth.metrics import biometric as bm
    from irisauth.models import embed
    from irisauth.models.scoring import cosine_pair_scores

    cfg, meta, _ = trained
    embed.embed_dataset(cfg, FOLD, "thousand", device="cpu")
    ids, emb, _ = embed.load_embeddings(cfg, FOLD, "thousand")
    for name in (f"thousand_val_fold{FOLD}", f"thousand_test_fold{FOLD}"):
        ps = load_pairs(cfg, name)
        scores = cosine_pair_scores(emb, ids, ps)
        assert scores.shape == (ps.n_pairs,) and not np.any(np.isnan(scores))
    # os embeddings gravados reproduzem a EER de validação registrada no treino
    ps = load_pairs(cfg, f"thousand_val_fold{FOLD}")
    genuine, impostor = bm.split_scores(cosine_pair_scores(emb, ids, ps), ps.label)
    assert bm.eer(genuine, impostor) == pytest.approx(meta["val_eer"], abs=1e-6)


def test_embed_refuses_missing_model_stale_model_and_wrong_fold(trained, smoke_cfg_path):
    from irisauth.config import load_config
    from irisauth.data import e1_dir
    from irisauth.models import embed, train

    cfg, _, _ = trained
    train._clean_outputs(e1_dir(cfg, RESUME_FOLD))
    with pytest.raises(FileNotFoundError, match=f"--fold {RESUME_FOLD}"):
        embed.embed_dataset(cfg, RESUME_FOLD, "interval", device="cpu")
    with pytest.raises(ValueError, match="fold"):
        embed.embed_dataset(cfg, FOLD_SEEDS[FOLD], "interval", device="cpu")     # semente no lugar do fold
    # modelo pronto, mas a configuração de treino atual é outra: não extrai embeddings com ele
    changed = load_config(smoke_cfg_path, overrides={**FAST, "arcface": {**FAST["arcface"], "scale": 16.0}})
    with pytest.raises(RuntimeError, match="scale"):
        embed.embed_dataset(changed, FOLD, "interval", force=True, device="cpu")
    with pytest.raises(FileNotFoundError):
        embed.load_embeddings(cfg, RESUME_FOLD, "interval")


def _load_preflight(repo_root):
    import importlib.util

    spec = importlib.util.spec_from_file_location("gpu_preflight_teste", repo_root / "scripts" / "gpu_preflight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gpu_preflight_imports_without_tensorflow(repo_root):
    """O roteiro de conferência da GPU não importa o TensorFlow ao ser carregado (só dentro de main)."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('p', {str(repo_root / 'scripts' / 'gpu_preflight.py')!r})\n"
        "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n"
        "assert sys.dont_write_bytecode\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('tensorflow', 'keras')))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_gpu_preflight_cpu_val_eer_mode(trained, tmp_path, capsys, repo_root):
    """Modo ``--cpu-val-eer`` (passo 7): EER de validação do modelo pronto recalculada na CPU; não grava nada."""
    import yaml

    cfg, meta, out_dir = trained
    preflight = _load_preflight(repo_root)
    yaml_path = tmp_path / "fast.yaml"
    yaml_path.write_text(yaml.safe_dump({"_base_": str(cfg.config_path), **FAST}), encoding="utf-8")
    before = _tree(cfg.paths.artifacts)
    assert preflight.main(["--config", str(yaml_path), "--fold", str(FOLD), "--cpu-val-eer"]) == 0
    out = capsys.readouterr().out
    assert "PASS  EER de validação (thousand_val_fold0" in out and f"model_meta.json {meta['val_eer']:.6f}" in out
    assert "nada foi gravado" in out and _tree(cfg.paths.artifacts) == before
    # outra configuração de treino: o modelo não é o desta configuração -> não executado (código 2)
    other = tmp_path / "scale16.yaml"
    other.write_text(yaml.safe_dump({"_base_": str(cfg.config_path), "arcface": {**FAST["arcface"], "scale": 16.0},
                                     "train": FAST["train"]}), encoding="utf-8")
    assert preflight.main(["--config", str(other), "--fold", str(FOLD), "--cpu-val-eer"]) == 2
    assert "scale" in capsys.readouterr().err
    # a semente no lugar do índice do fold: não executado
    assert preflight.main(["--config", str(yaml_path), "--fold", "11", "--cpu-val-eer"]) == 2
    capsys.readouterr()
    assert _tree(cfg.paths.artifacts) == before


# ----------------------------------------------------------------------------
# Interrupção, retomada, checkpoint danificado, --force
# ----------------------------------------------------------------------------

def test_interrupted_training_resumes_across_the_margin_boundary(fast_cfg, monkeypatch):
    """Interrompe depois do checkpoint da época 3 (= W) e retoma: estado restaurado exato, aquecimento guardado."""
    from irisauth.data import e1_dir
    from irisauth.models import train

    cfg = fast_cfg
    out_dir = e1_dir(cfg, RESUME_FOLD)
    train._clean_outputs(out_dir)

    captured: dict = {}
    flushed: list[tuple[str, str, bool]] = []
    original_save, original_restore, original_flush = train._save_checkpoint, train._restore_checkpoint, train._flush_file

    def snapshot(trainer):
        return ([np.array(w) for w in trainer.get_weights()], [np.array(v) for v in trainer.optimizer.variables])

    def save(out, trainer, inference, state, improved):
        captured[("saved", int(state["epochs_done"]))] = snapshot(trainer)
        return original_save(out, trainer, inference, state, improved)

    def restore(directory, trainer):
        original_restore(directory, trainer)
        captured["restored"] = snapshot(trainer)

    def flush(path):
        # registra se, no momento da descarga, o arquivo ainda está em checkpoint.new e o checkpoint anterior no lugar
        flushed.append((path.parent.name, path.name, (out_dir / "checkpoint").exists()))
        return original_flush(path)

    monkeypatch.setattr(train, "_save_checkpoint", save)
    monkeypatch.setattr(train, "_restore_checkpoint", restore)
    monkeypatch.setattr(train, "_flush_file", flush)
    original_history = _interrupt_after(monkeypatch, train, FAST_W)
    with pytest.raises(Interrupted):
        train.train(cfg, RESUME_FOLD, epochs=EPOCHS, device="cpu")

    assert not (out_dir / "model.keras").exists() and not (out_dir / "model_meta.json").exists()
    state = json.loads((out_dir / "checkpoint" / "state.json").read_text(encoding="utf-8"))
    assert state["epochs_done"] == FAST_W and state["fold"] == RESUME_FOLD and state["fold_seed"] == FOLD_SEEDS[RESUME_FOLD]
    assert state["fingerprint"] == train.fingerprint_of(train.training_fingerprint_payload(cfg, RESUME_FOLD))
    assert 1 <= state["best_epoch"] <= FAST_W and state["warmup_best_epoch"] is None
    assert len(state["segments"]) == 1 and state["resumed_at_epochs"] == []
    assert not (out_dir / "warmup_best.keras").exists()        # ainda não chegou à primeira época de margem cheia
    best_before = _sha(out_dir / "checkpoint" / "best.keras")
    # descarga antes da troca: em cada checkpoint, os quatro arquivos foram descarregados dentro de checkpoint.new
    per_checkpoint = [flushed[i:i + 4] for i in range(0, len(flushed), 4)]
    assert len(flushed) == 4 * FAST_W
    for index, group in enumerate(per_checkpoint):
        assert {name for _, name, _ in group} == set(train.CHECKPOINT_FILES)
        assert all(parent == "checkpoint.new" for parent, _, _ in group)
        assert all(previous_in_place == (index > 0) for _, _, previous_in_place in group)
    # o --dry-run enxerga a retomada e não altera nada
    before = _tree(out_dir)
    plan = train.plan_training(cfg, RESUME_FOLD, epochs=EPOCHS, device="cpu")
    assert plan["action"] == "resume" and plan["resume_from_epoch"] == FAST_W and _tree(out_dir) == before

    monkeypatch.setattr(train, "_write_history", original_history)
    meta = train.train(cfg, RESUME_FOLD, epochs=EPOCHS, device="cpu")

    # pesos (com médias móveis do BN, centros ArcFace e margem) e variáveis do Adam: restaurados bit a bit
    saved_w, saved_o = captured[("saved", FAST_W)]
    restored_w, restored_o = captured["restored"]
    assert len(saved_w) == len(restored_w) > 40 and len(saved_o) == len(restored_o) > 60
    assert all(np.array_equal(a, b) for a, b in zip(saved_w, restored_w))
    assert all(np.array_equal(a, b) for a, b in zip(saved_o, restored_o))

    assert meta["resumed_at_epochs"] == [FAST_W] and meta["epochs_run"] == EPOCHS
    assert meta["fold"] == RESUME_FOLD and meta["fold_seed"] == FOLD_SEEDS[RESUME_FOLD]
    assert meta["device"]["seed"] == FOLD_SEEDS[RESUME_FOLD] + 1_000_003 * FAST_W     # semente derivada na retomada
    assert [s["start_epoch"] for s in meta["segments"]] == [0, FAST_W]
    assert [s["keras_seed"] for s in meta["segments"]] == [FOLD_SEEDS[RESUME_FOLD], meta["device"]["seed"]]
    rows = _history(out_dir)
    assert [int(r["epoch"]) for r in rows] == list(range(1, EPOCHS + 1))
    for row, saved in zip(rows, state["history"]):
        assert float(row["val_eer"]) == pytest.approx(saved["val_eer"]) and float(row["loss"]) == pytest.approx(saved["loss"])
    # a fronteira do aquecimento foi cruzada na retomada: o melhor do aquecimento é o do checkpoint interrompido
    assert meta["warmup_best_epoch"] == state["best_epoch"]
    assert meta["warmup_best_val_eer"] == pytest.approx(state["best_eer"])
    assert _sha(out_dir / "warmup_best.keras") == best_before
    assert meta["best_epoch"] >= FAST_W + 1 and meta["selected_during_warmup"] is False
    assert meta["margin_at_best_epoch"] == float(rows[meta["best_epoch"] - 1]["margin"]) == 0.5
    assert not (out_dir / "checkpoint").exists() and (out_dir / "trainer_state" / "last.weights.h5").is_file()
    assert (out_dir / "model.keras").is_file()
    log_text = (out_dir / "train.log").read_text(encoding="utf-8")
    assert "segmento 2 (a partir da época 4)" in log_text and "retomando o treino do fold 1" in log_text
    train._clean_outputs(out_dir)
    assert not (out_dir / "trainer_state").exists() and not (out_dir / "warmup_best.keras").exists()


def test_resume_refusals_damaged_checkpoint_and_force_archives(smoke_cfg, smoke_cfg_path, monkeypatch, caplog):
    from irisauth.config import load_config
    from irisauth.data import e1_dir
    from irisauth.models import train

    out_dir = e1_dir(smoke_cfg, RESUME_FOLD)
    train._clean_outputs(out_dir)
    shutil.rmtree(out_dir / "tentativas", ignore_errors=True)

    original_history = _interrupt_after(monkeypatch, train, 1)
    with pytest.raises(Interrupted):
        train.train(smoke_cfg, RESUME_FOLD, epochs=2, device="cpu")
    monkeypatch.setattr(train, "_write_history", original_history)
    checkpoint = out_dir / "checkpoint"
    state_text = (checkpoint / "state.json").read_text(encoding="utf-8")
    assert json.loads(state_text)["epochs_done"] == 1
    before = _tree(out_dir)

    # configuração de treino alterada: a retomada é recusada e diz a chave
    changed = load_config(smoke_cfg_path, overrides={"arcface": {"scale": 16.0}})
    with pytest.raises(RuntimeError, match=r"train\.scale: 30\.0 -> 16\.0") as excinfo:
        train.train(changed, RESUME_FOLD, epochs=2, device="cpu")
    assert "--force" in str(excinfo.value)
    # semente do fold alterada (fold_seeds[1]: 23 -> 99): recusada
    reseeded = load_config(smoke_cfg_path, overrides={"protocol": {"fold_seeds": [11, 99, 37, 53, 71]}})
    with pytest.raises(RuntimeError, match="fold_seed: 23 -> 99"):
        train.train(reseeded, RESUME_FOLD, epochs=2, device="cpu")
    assert _tree(out_dir) == {**before, **{k: v for k, v in _tree(out_dir).items() if k == "train.log"}}

    # state.json truncado (queda de energia) e nenhum checkpoint.old: ERRO, nunca recomeço em silêncio
    (checkpoint / "state.json").write_text(state_text[: len(state_text) // 2], encoding="utf-8")
    with pytest.raises(RuntimeError, match="danificado") as excinfo:
        train.train(smoke_cfg, RESUME_FOLD, epochs=2, device="cpu")
    assert "não recomeça do zero" in str(excinfo.value) and "--force" in str(excinfo.value)
    with pytest.raises(RuntimeError, match="danificado"):
        train.plan_training(smoke_cfg, RESUME_FOLD, epochs=2, device="cpu")
    (checkpoint / "state.json").write_bytes(b"\xff\xfe\x00 nao e utf-8")          # UTF-8 inválido: mesmo tratamento
    with pytest.raises(RuntimeError, match="danificado"):
        train._read_checkpoint_state(out_dir)
    assert not (out_dir / "model.keras").exists() and (checkpoint / "last.weights.h5").is_file()
    # checkpoint danificado com um checkpoint.old íntegro (queda no meio da troca): usa o .old, avisando
    shutil.copytree(checkpoint, out_dir / "checkpoint.old")
    (out_dir / "checkpoint.old" / "state.json").write_text(state_text, encoding="utf-8")
    with caplog.at_level("WARNING", logger="irisauth.models.train"):
        directory, state = train._read_checkpoint_state(out_dir)
    assert directory.name == "checkpoint.old" and state["epochs_done"] == 1
    assert any("checkpoint danificado" in r.getMessage() for r in caplog.records)
    # arquivo de pesos ausente também é checkpoint danificado
    shutil.rmtree(out_dir / "checkpoint.old")
    (checkpoint / "state.json").write_text(state_text, encoding="utf-8")
    assert train._read_checkpoint_state(out_dir)[1]["epochs_done"] == 1
    weights = (checkpoint / "optimizer.npz").read_bytes()
    (checkpoint / "optimizer.npz").write_bytes(b"")
    with pytest.raises(RuntimeError, match="optimizer.npz"):
        train._read_checkpoint_state(out_dir)
    (checkpoint / "optimizer.npz").write_bytes(weights)

    # --force com a configuração nova: a tentativa interrompida é ARQUIVADA (não apagada) e o treino recomeça
    history_before = (out_dir / "history.csv").read_text(encoding="utf-8")
    meta = train.train(changed, RESUME_FOLD, epochs=1, force=True, device="cpu")
    assert meta["resumed_at_epochs"] == [] and meta["train"]["scale"] == 16.0
    assert meta["fingerprint_payload"]["train"]["scale"] == 16.0
    attempts = sorted((out_dir / "tentativas").iterdir())
    assert len(attempts) == 1
    assert sorted(p.name for p in attempts[0].iterdir()) == ["history.csv", "state.json", "train.log"]
    assert (attempts[0] / "history.csv").read_text(encoding="utf-8") == history_before
    assert json.loads((attempts[0] / "state.json").read_text(encoding="utf-8"))["epochs_done"] == 1
    assert "treino novo: fold 1" in (attempts[0] / "train.log").read_text(encoding="utf-8")

    # --force com configuração INVÁLIDA: falha na validação, antes de arquivar ou apagar qualquer coisa
    snapshot = _tree(out_dir)
    invalid = load_config(smoke_cfg_path, overrides={"train": {"reduce_lr_factor": 2.0}})
    with pytest.raises(ValueError, match="reduce_lr_factor"):
        train.train(invalid, RESUME_FOLD, epochs=1, force=True, device="cpu")
    assert _tree(out_dir) == snapshot
    # --force com o cache de imagens com defeito (aqui, o canário divergente simulado): os DADOS também são
    # conferidos antes de arquivar a tentativa anterior e apagar os pesos dela
    def broken_cache(*args, **kwargs):
        raise RuntimeError("cache com defeito: canário divergente (simulado)")

    monkeypatch.setattr(train, "load_cache", broken_cache)
    with pytest.raises(RuntimeError, match="canário divergente"):
        train.train(changed, RESUME_FOLD, epochs=1, force=True, device="cpu")
    assert _tree(out_dir) == snapshot
    assert len(list((out_dir / "tentativas").iterdir())) == 1 and (out_dir / "model.keras").is_file()


def test_lone_checkpoint_new_restarts_and_code_id_is_recorded(smoke_cfg, monkeypatch, caplog):
    """Só um ``checkpoint.new`` incompleto: treino novo com aviso. E o identificador do código fica registrado."""
    from irisauth.data import e1_dir
    from irisauth.models import train

    out_dir = e1_dir(smoke_cfg, RESUME_FOLD)
    payload_before = train.training_fingerprint_payload(smoke_cfg, RESUME_FOLD)
    monkeypatch.setenv("IRISAUTH_CODE_ID", "c0d1g0" * 8)
    monkeypatch.setenv("IRISAUTH_CODE_DIR", "/execucoes/copia_congelada")
    # o identificador do código NUNCA entra na impressão digital
    assert train.training_fingerprint_payload(smoke_cfg, RESUME_FOLD) == payload_before

    train._clean_outputs(out_dir)
    (out_dir / "checkpoint.new").mkdir(parents=True)
    (out_dir / "checkpoint.new" / "last.weights.h5").write_bytes(b"gravacao interrompida")
    # train() é chamada aqui como biblioteca, sem setup_logging(): mesmo assim as linhas INFO vão para o train.log
    with caplog.at_level("WARNING"):       # nível padrão do Python na raiz: as linhas INFO seriam descartadas
        assert logging.getLogger("irisauth").getEffectiveLevel() == logging.WARNING
        meta = train.train(smoke_cfg, RESUME_FOLD, epochs=1, device="cpu")
    assert logging.getLogger("irisauth").level == logging.NOTSET          # nível do pacote restaurado
    assert any("checkpoint.new" in r.getMessage() and "treino novo" in r.getMessage() for r in caplog.records)
    assert meta["resumed_at_epochs"] == [] and meta["epochs_run"] == 1
    assert not (out_dir / "checkpoint.new").exists() and (out_dir / "trainer_state" / "state.json").is_file()
    assert meta["code_id"] == "c0d1g0" * 8 and meta["code_dir"] == "/execucoes/copia_congelada"
    assert meta["segments"][0]["code_id"] == "c0d1g0" * 8
    assert meta["fingerprint"] == train.fingerprint_of(payload_before)
    assert "c0d1g0" not in json.dumps(meta["fingerprint_payload"])
    # perfil sintético: não avisa da falta do identificador; com dados reais avisaria (ver o log do treino real)
    log_text = (out_dir / "train.log").read_text(encoding="utf-8")
    assert f"segmento 1 (a partir da época 1): código {'c0d1g0' * 8} (/execucoes/copia_congelada)" in log_text
    assert "bibliotecas: python" in log_text and "época 1/1" in log_text

    # pasta alterada à mão: model.keras apagado de um treino concluído (sobram metadados, histórico e
    # trainer_state/, e não há checkpoint): recusa em vez de recomeçar do zero por cima do histórico
    (out_dir / "model.keras").unlink()
    before = _tree(out_dir)
    for call in (lambda: train.train(smoke_cfg, RESUME_FOLD, epochs=1, device="cpu"),
                 lambda: train.plan_training(smoke_cfg, RESUME_FOLD, epochs=1, device="cpu")):
        with pytest.raises(RuntimeError, match="alterada à mão") as excinfo:
            call()
        assert "--force" in str(excinfo.value) and "history.csv" in str(excinfo.value)
    after = _tree(out_dir)
    assert {k: v for k, v in after.items() if k != "train.log"} == {k: v for k, v in before.items() if k != "train.log"}
    train._clean_outputs(out_dir)


def test_same_fold_gives_the_same_training_curve_on_cpu(fast_cfg):
    """Mesmo fold, mesma máquina, CPU: a curva de treino se repete (lotes e aumento são determinísticos)."""
    from irisauth.data import e1_dir
    from irisauth.models import train

    out_dir = e1_dir(fast_cfg, RESUME_FOLD)
    curves = []
    for _ in range(2):
        train.train(fast_cfg, RESUME_FOLD, epochs=2, force=True, device="cpu")
        rows = _history(out_dir)
        curves.append([(float(r["loss"]), float(r["val_eer"])) for r in rows])
    np.testing.assert_allclose(curves[0], curves[1], rtol=1e-3, atol=1e-3)
    train._clean_outputs(out_dir)


def test_batch_prefetcher_preserves_order_and_propagates_errors():
    from irisauth.models.train import BatchPrefetcher

    batches = BatchPrefetcher(lambda step: (step, step * step), steps=25, depth=3)
    assert list(batches) == [(i, i * i) for i in range(25)]
    batches.close()

    def broken(step):
        if step == 2:
            raise ValueError("falha no lote")
        return step

    batches = BatchPrefetcher(broken, steps=5)
    got = []
    with pytest.raises(ValueError, match="falha no lote"):
        for item in batches:
            got.append(item)
    assert got == [0, 1]
    batches.close()
    # fechar no meio da época não trava
    batches = BatchPrefetcher(lambda step: step, steps=1000, depth=2)
    assert next(iter(batches)) == 0
    batches.close()


def test_train_cli_and_force_after_a_finished_run(smoke_cfg, smoke_cfg_path, capsys):
    from irisauth.data import e1_dir
    from irisauth.models import train

    out_dir = e1_dir(smoke_cfg, RESUME_FOLD)
    train._clean_outputs(out_dir)
    shutil.rmtree(out_dir / "tentativas", ignore_errors=True)
    args = ["--config", str(smoke_cfg_path), "--fold", str(RESUME_FOLD), "--epochs", "1", "--device", "cpu"]
    assert train.main(args) == 0
    out = capsys.readouterr().out
    assert "EER de validação" in out and f"fold{RESUME_FOLD}: melhor época 1/1" in out
    assert (out_dir / "model.keras").is_file() and (out_dir / "model_meta.json").is_file()
    first = json.loads((out_dir / "model_meta.json").read_text(encoding="utf-8"))
    first_history = (out_dir / "history.csv").read_text(encoding="utf-8")
    # segunda chamada: pula (mesma impressão digital, mesmo limite)
    mtime = (out_dir / "model.keras").stat().st_mtime_ns
    assert train.main(args) == 0 and (out_dir / "model.keras").stat().st_mtime_ns == mtime
    capsys.readouterr()

    # --force depois de um treino CONCLUÍDO: histórico, log, metadados e estado anteriores vão para tentativas/
    assert train.main(args + ["--force"]) == 0
    capsys.readouterr()
    attempts = sorted((out_dir / "tentativas").iterdir())
    assert len(attempts) == 1
    assert sorted(p.name for p in attempts[0].iterdir()) == ["history.csv", "model_meta.json", "state.json", "train.log"]
    assert (attempts[0] / "history.csv").read_text(encoding="utf-8") == first_history
    assert json.loads((attempts[0] / "model_meta.json").read_text(encoding="utf-8"))["model_sha256"] == first["model_sha256"]
    second = json.loads((out_dir / "model_meta.json").read_text(encoding="utf-8"))
    assert second["model_sha256"] != first["model_sha256"] and second["fingerprint"] == first["fingerprint"]
    assert second["resumed_at_epochs"] == [] and len(second["segments"]) == 1

    # fold fora do protocolo (aqui, a semente no lugar do índice): mensagem curta e código 1
    assert train.main(["--config", str(smoke_cfg_path), "--fold", "23", "--device", "cpu"]) == 1
    assert "ERRO" in capsys.readouterr().err
    # a opção antiga não existe mais
    with pytest.raises(SystemExit):
        train.main(["--config", str(smoke_cfg_path), "--seed", "11", "--device", "cpu"])
    capsys.readouterr()
    train._clean_outputs(out_dir)


# ----------------------------------------------------------------------------
# Extensão de um fold que terminou pelo limite de épocas (F2, protocolo P4)
# ----------------------------------------------------------------------------

def test_extension_of_a_max_epochs_run_from_trainer_state(fresh_smoke_cfg, monkeypatch):
    """Limite elevado uma vez a partir de trainer_state/, com best.keras recriado e uma época retomada SEM melhora."""
    from irisauth.data import layout
    from irisauth.models import train
    from irisauth.models.embedder import META_FILENAME, MODEL_FILENAME

    cfg = fresh_smoke_cfg
    out_dir = layout.e1_dir(cfg, FOLD)
    first = train.train(cfg, FOLD, epochs=2, device="cpu")
    assert first["stop_reason"] == "max_epochs" and first["epochs_max"] == 2 and first["extensions"] == []
    fingerprint_before = train.fingerprint_of(train.training_fingerprint_payload(cfg, FOLD))

    # sem --extend: o limite maior continua sendo recusado, e a mensagem indica a extensão
    with pytest.raises(RuntimeError, match="--extend"):
        train.train(cfg, FOLD, epochs=3, device="cpu")
    with pytest.raises(RuntimeError, match="limite"):
        train.check_finished_model(cfg, FOLD, epochs=3)
    assert train.extension_possible(first, 3) and not train.extension_possible(first, 2)
    with pytest.raises(ValueError, match="--force"):
        train.train(cfg, FOLD, epochs=3, device="cpu", force=True, extend=True)
    plan = train.plan_training(cfg, FOLD, epochs=3, device="cpu", extend=True)
    assert plan["action"] == "extend" and plan["resume_from_epoch"] == 2 and "ESTENDER" in plan["action_detail"]
    assert (out_dir / MODEL_FILENAME).is_file()                       # o plano não mexe em nada

    # best.keras do estado final some (o caso que o P4 precisa cobrir): é recriado a partir de model.keras
    (out_dir / "trainer_state" / "best.keras").unlink()
    # a época retomada NÃO melhora: o checkpoint dela reaproveita (link/cópia) o best.keras recriado
    original = train.validation_metrics

    def worse(*args, **kwargs):
        return {**original(*args, **kwargs), "eer": 0.99}

    monkeypatch.setattr(train, "validation_metrics", worse)
    extended = train.train(cfg, FOLD, epochs=3, device="cpu", extend=True)
    monkeypatch.setattr(train, "validation_metrics", original)

    assert extended["epochs_run"] == 3 and extended["epochs_max"] == 3 and extended["stop_reason"] == "max_epochs"
    assert extended["best_epoch"] == first["best_epoch"] and extended["model_sha256"] == first["model_sha256"]
    assert extended["resumed_at_epochs"] == [2] and len(extended["segments"]) == 2
    assert extended["fingerprint"] == first["fingerprint"] == fingerprint_before
    (record,) = extended["extensions"]
    assert record["from_epochs_max"] == 2 and record["to_epochs_max"] == 3 and record["at_epoch"] == 2
    assert record["previous_model_sha256"] == first["model_sha256"]
    rows = _history(out_dir)
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3] and rows[2]["is_best"] == "0"
    assert float(rows[2]["val_eer"]) == pytest.approx(0.99)
    # o modelo e os metadados até o limite anterior ficam guardados; o estado final volta a trainer_state/
    (archived,) = [p for p in (out_dir / "tentativas").iterdir() if p.name.endswith("_extensao")]
    assert sorted(p.name for p in archived.iterdir()) == ["history.csv", MODEL_FILENAME, META_FILENAME]
    assert json.loads((archived / META_FILENAME).read_text(encoding="utf-8"))["epochs_max"] == 2
    assert (out_dir / "trainer_state" / "best.keras").is_file() and not (out_dir / "checkpoint").exists()
    state = json.loads((out_dir / "trainer_state" / "state.json").read_text(encoding="utf-8"))
    assert state["epochs_done"] == 3 and state["extensions"] == extended["extensions"]

    # depois da extensão: o mesmo comando, e também o limite anterior, reaproveitam o modelo sem treinar
    before = _tree(out_dir)
    assert train.train(cfg, FOLD, epochs=3, device="cpu", extend=True)["model_sha256"] == first["model_sha256"]
    assert train.train(cfg, FOLD, epochs=2, device="cpu")["epochs_run"] == 3
    assert train.check_finished_model(cfg, FOLD, epochs=2)["epochs_max"] == 3
    assert _tree(out_dir) == before
    # o P4 eleva o limite uma única vez
    with pytest.raises(RuntimeError, match="uma única vez"):
        train.train(cfg, FOLD, epochs=5, device="cpu", extend=True)
    assert _tree(out_dir) == before


def test_extension_survives_a_crash_and_refuses_a_lower_limit(fresh_smoke_cfg, monkeypatch):
    """Queda no meio da extensão: o mesmo comando retoma de checkpoint/; um limite menor que o da extensão é recusado."""
    from irisauth.data import layout
    from irisauth.models import train
    from irisauth.models.embedder import MODEL_FILENAME

    cfg = fresh_smoke_cfg
    out_dir = layout.e1_dir(cfg, FOLD)
    first = train.train(cfg, FOLD, epochs=1, device="cpu")
    _interrupt_after(monkeypatch, train, 1)          # cai logo depois da primeira época estendida
    with pytest.raises(Interrupted):
        train.train(cfg, FOLD, epochs=3, device="cpu", extend=True)
    monkeypatch.undo()
    assert not (out_dir / MODEL_FILENAME).exists() and (out_dir / "checkpoint" / "state.json").is_file()
    with pytest.raises(RuntimeError, match="extensão em andamento"):
        train.train(cfg, FOLD, epochs=1, device="cpu")
    meta = train.train(cfg, FOLD, epochs=3, device="cpu")   # retomada comum, sem --extend
    assert meta["epochs_run"] == 3 and meta["resumed_at_epochs"] == [1, 2]
    assert meta["extensions"][0]["from_epochs_max"] == 1 and meta["fingerprint"] == first["fingerprint"]
