"""Testes da preparação completa: ordem das etapas, conferência pós-gravação, resumo e recusas.

Todos os dados usados aqui são SINTÉTICOS (perfil de fumaça miniatura): as contagens conferem o
encanamento, não são resultados.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from irisauth.config import load_config
from irisauth.data import layout, pairs, prepare, preprocess, splits


def test_summary_of_the_fixture_profile(smoke_cfg):
    summary = json.loads((smoke_cfg.paths.manifests / "prepare_summary.json").read_text(encoding="utf-8"))
    assert summary["profile"] == "smoke" and summary["synthetic"] is True
    assert summary["cv"] == {
        "dataset": "thousand", "n_folds": 5, "partition_seed": 20261215, "n_val_subjects": 2,
        "folds_to_run": [0, 1], "fold_seeds": [11, 23, 37, 53, 71],
    }
    assert [Path(p).name for p in summary["splits"]] == [f"thousand_fold{k}.json" for k in range(5)]
    assert Path(summary["folds_map"]).name == "thousand_folds.json"
    for k, row in enumerate(summary["folds"]):
        split = layout.load_split(smoke_cfg, k)
        assert row["fold"] == k and (row["n_train_subjects"], row["n_val_subjects"], row["n_test_subjects"]) == (6, 2, 2)
        assert row["split_content_sha256"] == layout.split_content_sha256(split)
        assert row["file_sha256"] == layout.file_sha256(layout.split_path(smoke_cfg, k))
    folds = splits.load_partition(smoke_cfg)
    assert summary["fold_overlaps"] == splits.pairwise_overlaps(folds) and len(summary["fold_overlaps"]) == 10
    assert summary["val_by_test_block"] == splits.val_by_test_block(folds)
    assert list(summary["pairs"]) == layout.pairset_names(smoke_cfg) == list(summary["pair_checks"])
    for name, check in summary["pair_checks"].items():
        assert check["verified"] is True
        assert check["n_genuine"] + check["n_genuine_identical_excluded"] == check["n_genuine_same_class_pairs"]
        assert check["content_sha256"] == layout.pairset_content_sha256(layout.load_pairs(smoke_cfg, name))


def test_report_prints_overlaps_counts_and_the_synthetic_notice(smoke_cfg):
    summary = json.loads((smoke_cfg.paths.manifests / "prepare_summary.json").read_text(encoding="utf-8"))
    text = prepare.format_report(smoke_cfg, summary)
    assert "DADOS SINTÉTICOS" in text and "NÃO são resultados experimentais" in text
    assert "5 folds, partition_seed=20261215, validação=2 indivíduos por fold" in text
    for k in range(5):
        assert f"fold {k}: treino=6 validação=2 teste=2" in text
    # sobreposições entre folds (F19): uma linha por par de folds
    assert "os folds NÃO são réplicas independentes" in text
    assert sum(1 for line in text.splitlines() if line.startswith("  folds ") and "desenvolvimento=6" in line) == 10
    assert "folds a executar (protocol.folds): [0, 1]" in text
    # contagens por arquivo de pares, com as exclusões e a marca da conferência
    for name in layout.pairset_names(smoke_cfg):
        line = next(l for l in text.splitlines() if l.startswith(f"{name}: "))
        assert "idênticos excluídos" in line and "[arquivo reaberto e conferido]" in line
    assert "thousand_test_fold0: imagens=16 indivíduos=2 genuínos=24 (+0 idênticos excluídos = 24 pares da mesma classe) impostores=64 (todos; 0 idênticos excluídos)" in text
    assert "interval_all: imagens=24 indivíduos=4 genuínos=24 (+0 idênticos excluídos = 24 pares da mesma classe) impostores=100 (amostra de 216; 0 idênticos excluídos)" in text
    assert "soma nos 2 conjuntos de teste do Thousand: genuínos=48 genuínos idênticos excluídos=0 impostores=128" in text


@pytest.fixture()
def own_profile(fresh_smoke_cfg):
    """Perfil miniatura próprio do teste (pode ser alterado à vontade)."""
    return fresh_smoke_cfg


def test_prepare_is_resumable(own_profile):
    cfg = own_profile
    watched = [*cfg.paths.manifests.glob("*.csv"), *cfg.paths.splits.iterdir(), *cfg.paths.pairs.iterdir()]
    before = {p: p.stat().st_mtime_ns for p in watched}
    again = prepare.prepare(cfg)
    assert {p: p.stat().st_mtime_ns for p in watched} == before
    assert all(check["verified"] for check in again["pair_checks"].values()) and again["caches"] == {}


def test_identical_files_end_to_end(own_profile, capsys):
    """Arquivos idênticos reais no disco: hash no manifesto -> exclusão nos pares -> contagens no resumo."""
    cfg = own_profile
    raw = cfg.paths.raw / "CASIA-Iris-Thousand"
    test_subject = layout.load_split(cfg, 0)["test_subjects"][0]
    val_subject = layout.load_split(cfg, 0)["val_subjects"][0]
    for subject in (test_subject, val_subject):                    # duplicata dentro de uma classe
        shutil.copyfile(raw / subject / "L" / f"S5{subject}L00.jpg", raw / subject / "L" / f"S5{subject}L03.jpg")
    lamp = cfg.paths.raw / "CASIA-Iris-Lamp"                       # duplicata entre INDIVÍDUOS diferentes
    shutil.copyfile(lamp / "001" / "L" / "S2001L01.jpg", lamp / "003" / "R" / "S2003R02.jpg")

    # sem --force o índice não é refeito (o manifesto existente é mantido): nada muda
    kept = prepare.prepare(cfg)
    assert kept["pair_checks"]["thousand_test_fold0"]["n_genuine_identical_excluded"] == 0
    result = prepare.prepare(cfg, force=True, cache=True)

    thousand = result["datasets"]["thousand"]["duplicate_content_stats"]
    assert (thousand["groups"], thousand["pairs"], thousand["cross_class_groups"]) == (2, 2, 0)
    lamp_stats = result["datasets"]["lamp"]["duplicate_content_stats"]
    assert (lamp_stats["groups"], lamp_stats["cross_class_groups"], lamp_stats["cross_subject_groups"]) == (1, 1, 1)
    checks = result["pair_checks"]
    for name in ("thousand_test_fold0", "thousand_val_fold0"):
        assert checks[name]["n_genuine_identical_excluded"] == 1 and checks[name]["n_genuine"] == 23
        assert checks[name]["n_genuine"] + checks[name]["n_genuine_identical_excluded"] == 24
        assert checks[name]["n_impostor"] == 64 and checks[name]["n_impostor_identical_excluded"] == 0
    assert checks["lamp_all"]["n_impostor_identical_excluded"] == 1 and checks["lamp_all"]["n_impostor"] == 215
    assert checks["lamp_all"]["n_genuine_identical_excluded"] == 0
    assert checks["interval_all"]["n_genuine_identical_excluded"] == 0
    # o par idêntico não está em nenhum conjunto
    ps = layout.load_pairs(cfg, "thousand_test_fold0")
    ids = [str(i) for i in ps.image_ids]
    a, b = ids.index(f"thousand/{test_subject}/L/S5{test_subject}L00"), ids.index(f"thousand/{test_subject}/L/S5{test_subject}L03")
    assert not np.any((ps.idx_a == a) & (ps.idx_b == b))
    # no treino as duplicatas permanecem: o manifesto e o cache continuam com todas as imagens
    assert len(layout.load_manifest(cfg, "thousand")) == 80 and result["caches"]["thousand"]["shape"] == [80, 150, 150]
    assert result["caches"]["thousand"]["npy_sha256"] == preprocess.read_cache_meta(cfg, "thousand")["npy_sha256"]
    text = prepare.format_report(cfg, result)
    assert "thousand_test_fold0: imagens=16 indivíduos=2 genuínos=23 (+1 idênticos excluídos = 24 pares da mesma classe)" in text
    assert "lamp_all: imagens=24 indivíduos=4 genuínos=24 (+0 idênticos excluídos = 24 pares da mesma classe) impostores=215 (todos; 1 idênticos excluídos)" in text
    assert "CRUZAM INDIVÍDUOS" in text and "SHA-256 conferido" in text
    # a CLI imprime o mesmo resumo
    assert prepare.main(["--config", str(cfg.config_path)]) == 0
    printed = capsys.readouterr().out
    assert "genuínos=23 (+1 idênticos excluídos" in printed and "soma nos 2 conjuntos de teste do Thousand" in printed


def test_prepare_reopens_and_verifies_every_pair_file_it_wrote(own_profile, monkeypatch):
    """Um construtor defeituoso (um genuíno a menos, metadados coerentes) é pego pela conferência do arquivo."""
    cfg = own_profile
    original = pairs.build_pairset

    def faulty(*args, **kwargs):
        arrays, meta = original(*args, **kwargs)
        if kwargs.get("name") != "thousand_val_fold1":
            return arrays, meta
        keep = np.ones(len(arrays["label"]), bool)
        keep[0] = False
        arrays = {k: (v[keep] if k in ("idx_a", "idx_b", "label", "subj_a", "subj_b") else v) for k, v in arrays.items()}
        return arrays, dict(meta, n_genuine=meta["n_genuine"] - 1)

    monkeypatch.setattr(pairs, "build_pairset", faulty)
    with pytest.raises(ValueError, match="thousand_val_fold1.npz.*incompleto"):
        prepare.prepare(cfg, force=True)
    monkeypatch.setattr(pairs, "build_pairset", original)
    # sem --force o arquivo defeituoso que ficou no disco continua sendo recusado pela conferência
    with pytest.raises(ValueError, match="incompleto"):
        prepare.prepare(cfg)
    assert all(c["verified"] for c in prepare.prepare(cfg, force=True)["pair_checks"].values())


def test_prepare_refuses_old_scheme_artefacts_even_with_force(own_profile):
    cfg = own_profile
    stale = cfg.paths.pairs / "thousand_val_seed11.npz"
    stale.write_bytes(b"x")
    for force in (False, True):
        with pytest.raises(RuntimeError, match="esquema antigo"):
            prepare.prepare(cfg, force=force)
    stale.unlink()
    old_split = cfg.paths.splits / "thousand_seed23.json"
    old_split.write_text("{}")
    with pytest.raises(RuntimeError, match="thousand_seed23.json"):
        prepare.prepare(cfg, force=True)
    assert prepare.main(["--config", str(cfg.config_path)]) == 1          # a CLI devolve erro, sem traceback
    old_split.unlink()
    assert prepare.main(["--config", str(cfg.config_path)]) == 0


def test_changed_partition_seed_needs_force_and_changes_everything_consistently(own_profile):
    cfg = own_profile
    changed = load_config(cfg.config_path, overrides={"protocol": {"cv": {"partition_seed": 99}}})
    with pytest.raises(RuntimeError, match="--force"):
        prepare.prepare(changed)
    # as partições gravadas continuam legíveis com a configuração original e recusadas com a nova
    assert layout.load_split(cfg, 0)["partition_seed"] == 20261215
    with pytest.raises(ValueError, match="partition_seed"):
        layout.load_split(changed, 0)
    result = prepare.prepare(changed, force=True)
    assert all(c["verified"] for c in result["pair_checks"].values())
    assert layout.load_split(changed, 0)["partition_seed"] == 99
    with pytest.raises(ValueError, match="partition_seed"):
        layout.load_split(cfg, 0)
