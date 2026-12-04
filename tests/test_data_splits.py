"""Testes das partições por validação cruzada k-fold por indivíduo.

Os valores fixos abaixo CONGELAM a construção dos folds: se algum deles mudar, as partições e os
pares mudam e todos os folds precisam ser retreinados. Não atualize esses valores para "fazer o
teste passar".
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from irisauth.config import load_config
from irisauth.data import layout, splits

SUBJECTS = [f"{i:03d}" for i in range(1000)]
PARTITION_SEED, N_FOLDS, N_VAL = 20261215, 5, 80

# Valores de referência (revisao_ml/sintese_particao.py): ids '000'..'999', partition_seed 20261215,
# 5 folds, 80 indivíduos de validação. Serialização: uma linha "<indivíduo>,<fold>\n" por indivíduo em
# ordem crescente (mapa) e uma linha "<indivíduo>\n" por indivíduo (listas); UTF-8; SHA-256.
FOLD_MAP_SHA256 = "2442a1bb4ca6606596bd9ad898a24300ee6c8413ff57bd07e3192672e5305d38"
VAL_SHA256 = [
    "6fb68c0cf219504e689271ea308154d4aec9b80685aca82cd6e057f218e4aa95",
    "2ef6614528d2a8eda18825ac09b9695fed4e3f9c3e3db0d5a9ec352d22ffff4c",
    "43ecd5bd21fdc03b125d94c80ab1f31b7206533329b03882466edec478108030",
    "811a9bad38f9f1488eee2895bb21fe8fcf72eb6f076c3aed303969f8aa498dd7",
    "cff95a686285f2b3b9f4036ac4eb5901ac610d8aecb36f166249d95b29b2b258",
]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _list_sha(values) -> str:
    return _sha("".join(f"{s}\n" for s in values))


def _map_sha(fold_of: dict) -> str:
    return _sha("".join(f"{s},{fold_of[s]}\n" for s in sorted(fold_of)))


@pytest.fixture(scope="module")
def full_folds():
    return splits.make_folds(SUBJECTS, N_FOLDS, PARTITION_SEED, N_VAL)


# ----------------------------------------------------------------------------
# Construção fixada (valores fixos)
# ----------------------------------------------------------------------------

def test_fixed_values_of_the_frozen_construction(full_folds):
    assert _map_sha(splits.subject_fold_map(full_folds)) == FOLD_MAP_SHA256
    assert [_list_sha(f["val_subjects"]) for f in full_folds] == VAL_SHA256
    assert full_folds[0]["test_subjects"][:4] == ["009", "012", "014", "030"]
    assert full_folds[0]["val_subjects"][:4] == ["001", "005", "024", "038"]


def test_construction_is_literally_the_documented_one(full_folds):
    """Reimplementação independente, linha a linha, da construção escrita no protocolo."""
    ordered = sorted(SUBJECTS)
    perm = np.random.default_rng(PARTITION_SEED).permutation(len(ordered))
    blocks = np.array_split(perm, N_FOLDS)
    for k in range(N_FOLDS):
        test_k = sorted(ordered[i] for i in blocks[k])
        dev_k = sorted(ordered[i] for j in range(N_FOLDS) if j != k for i in blocks[j])
        pick = np.random.default_rng([PARTITION_SEED, 1, k]).permutation(len(dev_k))[:N_VAL]
        val_k = sorted(dev_k[i] for i in pick)
        train_k = sorted(set(dev_k) - set(val_k))
        split = full_folds[k]
        assert (split["test_subjects"], split["val_subjects"], split["train_subjects"]) == (test_k, val_k, train_k)
    # o fluxo da validação (rótulo 1) não é o do embaralhamento, nem para o fold 0
    shuffle_stream = np.random.default_rng(PARTITION_SEED).permutation(800)[:N_VAL]
    val_stream = np.random.default_rng([PARTITION_SEED, 1, 0]).permutation(800)[:N_VAL]
    assert not np.array_equal(shuffle_stream, val_stream)


def test_schema_sizes_and_coverage(full_folds):
    assert len(full_folds) == N_FOLDS
    seen = {}
    for k, split in enumerate(full_folds):
        assert tuple(split) == layout.SPLIT_KEYS == (
            "dataset", "fold", "n_folds", "partition_seed", "n_val_subjects", "subjects_sha256",
            "train_subjects", "val_subjects", "test_subjects",
        )
        assert (split["dataset"], split["fold"], split["n_folds"]) == ("thousand", k, N_FOLDS)
        assert (split["partition_seed"], split["n_val_subjects"]) == (PARTITION_SEED, N_VAL)
        assert split["subjects_sha256"] == layout.ids_sha256(SUBJECTS)
        train, val, test = (split[f"{p}_subjects"] for p in ("train", "val", "test"))
        assert (len(train), len(val), len(test)) == (720, 80, 200)
        for values in (train, val, test):
            assert values == sorted(values) and len(set(values)) == len(values)       # ordem crescente, sem repetição
        assert not set(train) & set(val) and not set(train) & set(test) and not set(val) & set(test)
        assert set(train) | set(val) | set(test) == set(SUBJECTS)
        for subject in test:
            assert subject not in seen
            seen[subject] = k
    assert set(seen) == set(SUBJECTS)                                                 # cada indivíduo é teste exatamente uma vez
    splits.check_partition(full_folds, expected=SUBJECTS)


def test_pairwise_overlaps(full_folds):
    overlaps = splits.pairwise_overlaps(full_folds)
    assert len(overlaps) == 10
    assert {row["dev"] for row in overlaps} == {600}                                  # exatamente 600 de 800
    assert all(479 <= row["train"] <= 499 for row in overlaps)                        # cerca de dois terços dos 720
    for row in overlaps:
        a, b = row["folds"]
        dev_a = set(full_folds[a]["train_subjects"]) | set(full_folds[a]["val_subjects"])
        dev_b = set(full_folds[b]["train_subjects"]) | set(full_folds[b]["val_subjects"])
        assert row["dev"] == len(dev_a & dev_b)
        assert row["train"] == len(set(full_folds[a]["train_subjects"]) & set(full_folds[b]["train_subjects"]))
    spread = splits.val_by_test_block(full_folds)
    assert spread[0] == [0, 23, 23, 15, 19]                                           # valores citados no protocolo (P6)
    assert all(sum(row) == N_VAL and row[k] == 0 for k, row in enumerate(spread))


def test_deterministic_regardless_of_input_order(full_folds):
    shuffled = list(SUBJECTS)
    np.random.default_rng(0).shuffle(shuffled)
    assert splits.make_folds(shuffled, N_FOLDS, PARTITION_SEED, N_VAL) == full_folds
    assert splits.make_folds(SUBJECTS + SUBJECTS[:50], N_FOLDS, PARTITION_SEED, N_VAL) == full_folds  # duplicatas ignoradas
    assert splits.make_folds(iter(SUBJECTS), N_FOLDS, PARTITION_SEED, N_VAL) == full_folds
    other = splits.make_folds(SUBJECTS, N_FOLDS, PARTITION_SEED + 1, N_VAL)
    assert [f["test_subjects"] for f in other] != [f["test_subjects"] for f in full_folds]


def test_subject_count_not_divisible_by_n_folds():
    folds = splits.make_folds([f"{i:02d}" for i in range(10)], 3, PARTITION_SEED, 2)
    sizes = [(len(f["train_subjects"]), len(f["val_subjects"]), len(f["test_subjects"])) for f in folds]
    assert sizes == [(4, 2, 4), (5, 2, 3), (5, 2, 3)]
    splits.check_partition(folds, expected=[f"{i:02d}" for i in range(10)])
    tests = [set(f["test_subjects"]) for f in folds]
    assert set.union(*tests) == {f"{i:02d}" for i in range(10)} and sum(map(len, tests)) == 10
    for f in folds:
        parts = [set(f[f"{p}_subjects"]) for p in ("train", "val", "test")]
        assert sum(map(len, parts)) == 10 and len(set.union(*parts)) == 10            # disjuntos e completos


@pytest.mark.parametrize("n_subjects, n_val, sizes", [(40, 4, (28, 4, 8)), (10, 2, (6, 2, 2))])
def test_smoke_and_fixture_sizes(n_subjects, n_val, sizes):
    folds = splits.make_folds([f"{i:03d}" for i in range(n_subjects)], 5, PARTITION_SEED, n_val)
    assert [(len(f["train_subjects"]), len(f["val_subjects"]), len(f["test_subjects"])) for f in folds] == [sizes] * 5


def test_invalid_requests_are_errors():
    with pytest.raises(ValueError, match="val_subjects = 800"):
        splits.make_folds(SUBJECTS, 5, PARTITION_SEED, 800)           # não sobraria treino
    with pytest.raises(ValueError, match="val_subjects"):
        splits.make_folds(SUBJECTS, 5, PARTITION_SEED, 0)
    with pytest.raises(ValueError, match="n_folds"):
        splits.make_folds(SUBJECTS, 1, PARTITION_SEED, 80)
    with pytest.raises(ValueError, match="pelo menos um"):
        splits.make_folds(SUBJECTS[:3], 5, PARTITION_SEED, 1)
    assert len(splits.make_folds(SUBJECTS, 5, PARTITION_SEED, 799)[0]["train_subjects"]) == 1


def test_check_partition_detects_leaks_with_value_error(full_folds):
    def copy():
        return json.loads(json.dumps(full_folds))

    leak = copy()
    leak[0]["test_subjects"][0] = leak[0]["train_subjects"][0]
    with pytest.raises(ValueError, match="compartilham"):
        splits.check_partition(leak)
    twice = copy()                                                    # o mesmo indivíduo como teste em dois folds
    moved = twice[1]["test_subjects"][0]
    twice[0]["train_subjects"].remove(moved)
    twice[0]["test_subjects"].append(moved)
    with pytest.raises(ValueError, match="teste nos folds 0 e 1"):
        splits.check_partition(twice)
    repeated = copy()
    repeated[2]["val_subjects"][1] = repeated[2]["val_subjects"][0]
    with pytest.raises(ValueError, match="repetidos"):
        splits.check_partition(repeated)
    with pytest.raises(ValueError, match="esperado"):
        splits.check_partition(full_folds, expected=SUBJECTS[:-1])
    with pytest.raises(ValueError):
        splits.check_partition(full_folds[:4])                        # falta um fold: a união dos testes não cobre todos


# ----------------------------------------------------------------------------
# Arquivos gravados
# ----------------------------------------------------------------------------

def test_split_files_match_protocol(smoke_cfg):
    manifest = layout.load_manifest(smoke_cfg, "thousand")
    all_subjects = set(manifest["subject_id"])
    expected = splits.make_folds(all_subjects, 5, PARTITION_SEED, 2)
    # TODOS os n_folds arquivos existem, embora protocol.folds seja [0, 1]
    assert smoke_cfg.protocol.folds == [0, 1]
    assert sorted(p.name for p in smoke_cfg.paths.splits.iterdir()) == [
        "thousand_fold0.json", "thousand_fold1.json", "thousand_fold2.json", "thousand_fold3.json",
        "thousand_fold4.json", "thousand_folds.json",
    ]
    for k in range(5):
        split = layout.load_split(smoke_cfg, k)
        assert set(split) == set(layout.SPLIT_KEYS) and split == expected[k]
        assert split["fold"] == k and split["n_val_subjects"] == 2 and isinstance(split["val_subjects"], list)
        assert (len(split["train_subjects"]), len(split["val_subjects"]), len(split["test_subjects"])) == (6, 2, 2)
        assert split["subjects_sha256"] == layout.ids_sha256(sorted(all_subjects)) == layout.subjects_sha256(manifest)
        layout.validate_split(split, manifest)
        # os dois olhos de um indivíduo ficam na mesma partição
        test_images = layout.split_images(smoke_cfg, k, "test")
        train_images = layout.split_images(smoke_cfg, k, "train", manifest)
        assert set(test_images["subject_id"]) == set(split["test_subjects"])
        assert not set(test_images["subject_id"]) & set(train_images["subject_id"])
        assert set(test_images["eye"]) == {"L", "R"} and len(test_images) == 2 * 2 * 4
        assert list(test_images["image_id"]) == sorted(test_images["image_id"])
    assert splits.load_partition(smoke_cfg) == expected
    with pytest.raises(ValueError, match="partição inválida"):
        layout.split_images(smoke_cfg, 0, "dev")


def test_folds_map_file_is_derived_and_agrees_with_the_fold_files(smoke_cfg):
    data = json.loads(layout.folds_map_path(smoke_cfg).read_text(encoding="utf-8"))
    assert data["derived"] is True and "DERIVADO" in data["note"]
    per_fold = {}
    for k in range(layout.n_folds(smoke_cfg)):
        split = layout.load_split(smoke_cfg, k)
        for subject in split["test_subjects"]:
            assert subject not in per_fold
            per_fold[subject] = k
        assert (data["n_folds"], data["partition_seed"], data["n_val_subjects"], data["subjects_sha256"]) == (
            split["n_folds"], split["partition_seed"], split["n_val_subjects"], split["subjects_sha256"])
    assert data["test_fold"] == per_fold and list(data["test_fold"]) == sorted(per_fold)
    assert set(per_fold) == set(layout.load_manifest(smoke_cfg, "thousand")["subject_id"])


def _copy_splits(smoke_cfg, tmp_path):
    other = load_config(smoke_cfg.config_path, overrides={"paths": {"splits": str(tmp_path / "splits")}})
    splits.build_splits(other)
    return other


def test_build_splits_is_resumable_and_refuses_silent_change(smoke_cfg, tmp_path):
    before = {p.name: p.stat().st_mtime_ns for p in smoke_cfg.paths.splits.iterdir()}
    paths = splits.build_splits(smoke_cfg)  # já existem: confere e mantém
    assert [p.name for p in paths] == [f"thousand_fold{k}.json" for k in range(5)]
    assert {p.name: p.stat().st_mtime_ns for p in smoke_cfg.paths.splits.iterdir()} == before
    # mesma configuração, mas com um arquivo de partição adulterado em outro diretório
    other = _copy_splits(smoke_cfg, tmp_path)
    target = layout.split_path(other, 3)                              # fold fora de protocol.folds também é conferido
    data = json.loads(target.read_text())
    data["test_subjects"], data["val_subjects"] = data["val_subjects"], data["test_subjects"]
    target.write_text(json.dumps(data))
    untouched = layout.split_path(other, 0).stat().st_mtime_ns
    with pytest.raises(RuntimeError, match="--force") as error:
        splits.build_splits(other)
    assert "thousand_fold3.json" in str(error.value) and "test_subjects" in str(error.value)
    assert layout.split_path(other, 0).stat().st_mtime_ns == untouched   # nada foi gravado antes da recusa
    splits.build_splits(other, force=True)
    assert json.loads(target.read_text()) == layout.load_split(smoke_cfg, 3)


@pytest.mark.parametrize("field, value", [
    ("partition_seed", 1), ("n_val_subjects", 3), ("n_folds", 4), ("subjects_sha256", "0" * 64), ("dataset", "lamp"),
    ("fold", 2),
])
def test_refusal_compares_every_field_of_the_schema(smoke_cfg, tmp_path, field, value):
    other = _copy_splits(smoke_cfg, tmp_path)
    target = layout.split_path(other, 1)
    data = json.loads(target.read_text())
    data[field] = value
    target.write_text(json.dumps(data, indent=1))
    with pytest.raises(RuntimeError, match=field):
        splits.build_splits(other)
    # um campo removido também conta como diferença
    del data[field]
    target.write_text(json.dumps(data, indent=1))
    with pytest.raises(RuntimeError, match=field):
        splits.build_splits(other)


def test_changed_protocol_or_folds_map_is_refused_without_force(smoke_cfg, tmp_path):
    other = _copy_splits(smoke_cfg, tmp_path)
    changed = load_config(smoke_cfg.config_path, overrides={
        "paths": {"splits": str(tmp_path / "splits")}, "protocol": {"cv": {"partition_seed": 7}},
    })
    with pytest.raises(RuntimeError, match="--force"):
        splits.build_splits(changed)
    # o mapa derivado adulterado também é recusado
    map_path = layout.folds_map_path(other)
    data = json.loads(map_path.read_text())
    first = next(iter(data["test_fold"]))
    data["test_fold"][first] = (data["test_fold"][first] + 1) % 5
    map_path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="thousand_folds.json"):
        splits.build_splits(other)
    splits.build_splits(other, force=True)
    assert json.loads(map_path.read_text()) == json.loads(layout.folds_map_path(smoke_cfg).read_text())


def test_old_scheme_split_files_block_the_build(smoke_cfg, tmp_path):
    other = load_config(smoke_cfg.config_path, overrides={"paths": {"splits": str(tmp_path / "splits")}})
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "thousand_seed11.json").write_text("{}")
    with pytest.raises(RuntimeError, match="esquema antigo"):
        splits.build_splits(other, force=True)
    assert not layout.split_path(other, 0).exists()


# ----------------------------------------------------------------------------
# Hash semântico e autoconferências da leitura
# ----------------------------------------------------------------------------

def test_split_content_sha256_ignores_formatting_and_extra_keys(smoke_cfg, tmp_path):
    other = _copy_splits(smoke_cfg, tmp_path)
    target = layout.split_path(other, 0)
    split = layout.load_split(other, 0)
    reference = layout.split_content_sha256(split)
    canonical = json.dumps(
        {key: split[key] for key in ("fold", "n_folds", "partition_seed", "n_val_subjects",
                                     "train_subjects", "val_subjects", "test_subjects")},
        sort_keys=True, separators=(",", ":"),
    )
    assert reference == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    file_hash = layout.file_sha256(target)
    # chave extra, outra indentação e outra ordem de chaves: mesmo conteúdo, outro arquivo
    rewritten = dict(reversed(list(split.items())), comentario="regravado à mão")
    target.write_text(json.dumps(rewritten, indent=4, ensure_ascii=False), encoding="utf-8")
    assert layout.file_sha256(target) != file_hash
    assert layout.split_content_sha256(layout.load_split(other, 0)) == reference
    # dataset e subjects_sha256 não entram no hash semântico (o manifesto é amarrado por outros hashes)
    assert layout.split_content_sha256(dict(split, subjects_sha256="x", dataset="y")) == reference
    # dois indivíduos trocados entre treino e teste: outro conteúdo
    swapped = json.loads(json.dumps(split))
    swapped["train_subjects"][0], swapped["test_subjects"][0] = swapped["test_subjects"][0], swapped["train_subjects"][0]
    assert layout.split_content_sha256(swapped) != reference
    target.write_text(json.dumps(swapped, indent=1))
    assert layout.split_content_sha256(layout.load_split(other, 0)) != reference
    # e cada campo escalar também entra
    for key in ("fold", "n_folds", "partition_seed", "n_val_subjects"):
        assert layout.split_content_sha256(dict(split, **{key: split[key] + 1})) != reference
    with pytest.raises(ValueError, match="chaves"):
        layout.split_content_sha256({k: v for k, v in split.items() if k != "val_subjects"})
    # os folds têm conteúdos diferentes entre si
    assert len({layout.split_content_sha256(layout.load_split(smoke_cfg, k)) for k in range(5)}) == 5


def test_load_split_self_checks(smoke_cfg, tmp_path):
    other = _copy_splits(smoke_cfg, tmp_path)
    target = layout.split_path(other, 0)
    good = json.loads(target.read_text())

    def write(**changes):
        data = json.loads(json.dumps(good))
        for key, value in changes.items():
            if value is ...:
                data.pop(key)
            else:
                data[key] = value
        target.write_text(json.dumps(data, indent=1))

    write(partition_seed=good["partition_seed"] + 1)
    with pytest.raises(ValueError, match="partition_seed"):
        layout.load_split(other, 0)
    write(n_folds=4)
    with pytest.raises(ValueError, match="n_folds"):
        layout.load_split(other, 0)
    write(n_val_subjects=3)
    with pytest.raises(ValueError, match="n_val_subjects"):
        layout.load_split(other, 0)
    write(val_subjects=good["val_subjects"] + good["train_subjects"][:1])          # listas sobrepostas
    with pytest.raises(ValueError, match="compartilham"):
        layout.load_split(other, 0)
    write(test_subjects=good["test_subjects"][:1] + good["val_subjects"][:1])
    with pytest.raises(ValueError, match="validação e teste"):
        layout.load_split(other, 0)
    for missing in layout.SPLIT_KEYS:                                              # qualquer chave ausente
        write(**{missing: ...})
        with pytest.raises(ValueError, match="chaves ausentes"):
            layout.load_split(other, 0)
    write(fold=1)                                                                  # arquivo de outro fold sob o nome do fold 0
    with pytest.raises(ValueError, match="fold 1"):
        layout.load_split(other, 0)
    write()
    assert layout.load_split(other, 0) == good
    # a mesma partição lida com outra configuração (protocol.cv diferente) é recusada ...
    changed = load_config(smoke_cfg.config_path, overrides={
        "paths": {"splits": str(tmp_path / "splits")}, "protocol": {"cv": {"val_subjects": 3}},
    })
    with pytest.raises(ValueError, match="n_val_subjects"):
        layout.load_split(changed, 0)
    # ... mas protocol.folds nunca entra na conferência (o fold 4 não está em protocol.folds)
    only_first = load_config(smoke_cfg.config_path, overrides={
        "paths": {"splits": str(tmp_path / "splits")}, "protocol": {"folds": [0]},
    })
    assert layout.load_split(only_first, 4)["fold"] == 4
    with pytest.raises(FileNotFoundError, match="prepare"):
        layout.load_split(load_config(smoke_cfg.config_path, overrides={"paths": {"splits": str(tmp_path / "vazio")}}), 0)


def test_validate_split_against_manifest(smoke_cfg):
    manifest = layout.load_manifest(smoke_cfg, "thousand")
    split = layout.load_split(smoke_cfg, 0)
    layout.validate_split(split, manifest)
    # um indivíduo a menos no manifesto: a partição cita quem não existe
    gone = split["train_subjects"][0]
    with pytest.raises(ValueError, match="não existem no manifesto"):
        layout.validate_split(split, manifest[manifest["subject_id"] != gone])
    # um indivíduo a mais no manifesto: a união da partição não cobre o manifesto
    extra = manifest.iloc[:1].copy()
    extra["subject_id"] = "999"
    with pytest.raises(ValueError, match="não estão em nenhuma lista"):
        layout.validate_split(split, pd.concat([manifest, extra]))
    with pytest.raises(ValueError, match="subjects_sha256"):
        layout.validate_split(dict(split, subjects_sha256="0" * 64), manifest)
    # o manifesto pode ganhar colunas sem invalidar a partição
    layout.validate_split(split, manifest.assign(nova_coluna=1))
