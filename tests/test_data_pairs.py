"""Testes dos conjuntos de pares: invariantes, contagens, exclusão de idênticos e reprodutibilidade."""
import numpy as np
import pytest

from irisauth.config import load_config
from irisauth.data import layout, pairs


def _toy(n_subjects=6, per_class=3, eyes=("L", "R")):
    image_ids, subject_ids, class_ids = [], [], []
    for s in range(n_subjects):
        for eye in eyes:
            for k in range(per_class):
                image_ids.append(f"toy/{s:03d}/{eye}/img{k:02d}")
                subject_ids.append(f"{s:03d}")
                class_ids.append(f"toy:{s:03d}:{eye}")
    return image_ids, subject_ids, class_ids


def _hashes(image_ids, same=()):
    """Um hash distinto por imagem; cada grupo de ``same`` (ids) recebe um hash em comum."""
    hashes = {image_id: f"{i:064x}" for i, image_id in enumerate(image_ids)}
    for g, group in enumerate(same):
        for image_id in group:
            hashes[image_id] = f"{'d' * 8}{g:056x}"
    return [hashes[i] for i in image_ids]


def _assert_invariants(arrays, image_class, image_subject):
    """Invariantes verificados contra os rótulos originais (não contra os próprios arrays)."""
    ids = [str(x) for x in arrays["image_ids"]]
    a, b, label = arrays["idx_a"], arrays["idx_b"], arrays["label"]
    n = len(ids)
    assert a.dtype == np.int32 and b.dtype == np.int32 and label.dtype == np.int8
    assert arrays["subj_a"].dtype == np.int32 and arrays["subj_b"].dtype == np.int32
    assert len(a) == len(b) == len(label) == len(arrays["subj_a"]) == len(arrays["subj_b"])
    assert a.min() >= 0 and b.max() < n and np.all(a < b)                     # índices válidos
    assert set(np.unique(label)) <= {0, 1}
    assert ids == sorted(ids) and len(set(ids)) == n
    keys = a.astype(np.int64) * n + b
    assert len(np.unique(keys)) == len(keys)                                  # sem duplicatas
    cls = np.array([image_class[i] for i in ids])
    subj = np.array([image_subject[i] for i in ids])
    genuine = label == 1
    assert np.all(cls[a[genuine]] == cls[b[genuine]])                         # genuíno = mesma classe
    assert np.all(subj[a[genuine]] == subj[b[genuine]])                       # nunca entre indivíduos
    assert np.all(subj[a[~genuine]] != subj[b[~genuine]])                     # impostor = indivíduos diferentes
    subjects = np.array([str(s) for s in arrays["subjects"]])
    assert list(subjects) == sorted(set(subj))
    assert np.all(subjects[arrays["subj_a"]] == subj[a]) and np.all(subjects[arrays["subj_b"]] == subj[b])
    assert arrays["subj_a"].max() < len(subjects) and arrays["subj_b"].max() < len(subjects)


def _pair_set(arrays, label=None):
    ids = [str(x) for x in arrays["image_ids"]]
    chosen = np.ones(len(arrays["label"]), bool) if label is None else arrays["label"] == label
    return {(ids[a], ids[b]) for a, b in zip(arrays["idx_a"][chosen], arrays["idx_b"][chosen])}


def test_all_pairs_counts_and_invariants():
    image_ids, subject_ids, class_ids = _toy()
    arrays, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, name="toy")
    _assert_invariants(arrays, dict(zip(image_ids, class_ids)), dict(zip(image_ids, subject_ids)))
    n = len(image_ids)                                 # 36 imagens
    assert meta["n_genuine"] == 12 * 3                 # 12 classes x C(3,2)
    assert meta["n_impostor"] == n * (n - 1) // 2 - 6 * (6 * 5 // 2)  # exclui todo par do mesmo indivíduo
    assert meta["n_impostor"] == meta["n_impostor_available"] and meta["impostor_sampled"] is False
    assert int((arrays["label"] == 1).sum()) == meta["n_genuine"]
    # sem hashes de conteúdo nada é excluído e os metadados dizem que a regra NÃO foi aplicada
    assert meta["identical_rule"] is None and meta["rows_content_sha256"] is None
    assert meta["n_genuine_identical_excluded"] == 0 and meta["n_impostor_identical_excluded"] == 0
    # nenhum par esquerdo x direito do mesmo indivíduo aparece em lugar nenhum
    ids = arrays["image_ids"]
    eye = np.array([str(i).split("/")[2] for i in ids])
    same_subject = arrays["subj_a"] == arrays["subj_b"]
    assert np.all(eye[arrays["idx_a"]][same_subject] == eye[arrays["idx_b"]][same_subject])
    assert np.all(arrays["label"][same_subject] == 1)


# ----------------------------------------------------------------------------
# Pares de arquivos idênticos (mesmo content_sha256)
# ----------------------------------------------------------------------------

SAME_CLASS = ("toy/000/L/img00", "toy/000/L/img02")          # duas imagens idênticas dentro de uma classe
ACROSS = ("toy/001/R/img01", "toy/004/L/img00")              # duas imagens idênticas de indivíduos diferentes
LEFT_RIGHT = ("toy/002/L/img00", "toy/002/R/img00")          # idênticas, mesmo indivíduo, olhos diferentes


def test_identical_pairs_are_excluded_and_counted():
    image_ids, subject_ids, class_ids = _toy()
    hashes = _hashes(image_ids, same=[SAME_CLASS, ACROSS, LEFT_RIGHT])
    arrays, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, name="toy", content_hashes=hashes)
    plain, plain_meta = pairs.build_pairset(image_ids, subject_ids, class_ids, name="toy")
    _assert_invariants(arrays, dict(zip(image_ids, class_ids)), dict(zip(image_ids, subject_ids)))
    # os dois contadores e a regra
    assert meta["identical_rule"] == "exclude_same_content_hash" == layout.IDENTICAL_RULE
    assert meta["n_genuine_identical_excluded"] == 1 and meta["n_impostor_identical_excluded"] == 1
    # ausência dos pares idênticos (o par esquerdo x direito nunca esteve em conjunto nenhum)
    everything = _pair_set(arrays)
    for pair in (SAME_CLASS, ACROSS, LEFT_RIGHT):
        assert tuple(sorted(pair)) not in everything
    by_id = dict(zip(image_ids, hashes))
    assert all(by_id[a] != by_id[b] for a, b in everything)
    # o que saiu são exatamente esses dois pares e nada mais
    assert _pair_set(plain, 1) - _pair_set(arrays, 1) == {SAME_CLASS}
    assert _pair_set(plain, 0) - _pair_set(arrays, 0) == {ACROSS}
    assert _pair_set(arrays) <= _pair_set(plain)
    # identidades de completude
    n = len(image_ids)
    same_class_pairs = 12 * 3
    cross_subject_pairs = n * (n - 1) // 2 - 6 * (6 * 5 // 2)
    assert meta["n_genuine"] + meta["n_genuine_identical_excluded"] == same_class_pairs == plain_meta["n_genuine"]
    assert meta["n_impostor"] + meta["n_impostor_identical_excluded"] == cross_subject_pairs == plain_meta["n_impostor"]
    assert meta["n_impostor_available"] == cross_subject_pairs - 1 and meta["impostor_sampled"] is False
    # contagem sem enumerar x enumeração, com e sem hashes
    order = np.argsort(np.asarray(image_ids))
    subject_codes = pairs._codes(np.asarray(subject_ids)[order])[1]
    hash_codes = pairs._codes(np.asarray(hashes)[order])[1]
    assert pairs.count_impostor_pairs(subject_codes) == cross_subject_pairs
    assert pairs.count_impostor_pairs(subject_codes, hash_codes) == cross_subject_pairs - 1
    assert pairs.count_identical_impostor_pairs(subject_codes, hash_codes) == 1
    assert len(pairs.identical_pairs(hash_codes)[0]) == 3                      # os três grupos de duas imagens
    assert len(pairs.all_impostor_pairs(subject_codes, hash_codes)[0]) == cross_subject_pairs - 1
    # a conferência independente aceita o conjunto e os metadados
    pairs.check_pairset(arrays, class_codes=np.asarray(class_ids)[order], content_hashes=np.asarray(hashes)[order],
                        subject_codes=np.asarray(subject_ids)[order], meta=meta)


def test_distinct_hashes_change_nothing():
    """Sem arquivos idênticos, o conjunto (inclusive a amostra de impostores) é o mesmo de antes da regra."""
    image_ids, subject_ids, class_ids = _toy(n_subjects=12, per_class=4)
    for limit in (None, 500):
        kwargs = dict(max_impostor=limit, seed=20261215, name="interval_all")
        plain, _ = pairs.build_pairset(image_ids, subject_ids, class_ids, **kwargs)
        hashed, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, content_hashes=_hashes(image_ids), **kwargs)
        for key in layout.PAIRSET_ARRAYS:
            assert np.array_equal(plain[key], hashed[key]), key
        assert layout.pairset_content_sha256(plain) == layout.pairset_content_sha256(hashed)
        assert meta["n_genuine_identical_excluded"] == meta["n_impostor_identical_excluded"] == 0


@pytest.mark.parametrize("limit", [0, pairs.ENUMERATION_LIMIT])
def test_sampling_never_draws_identical_pairs(monkeypatch, limit):
    """A exclusão acontece ANTES da amostragem, nos dois caminhos (enumeração e rejeição)."""
    monkeypatch.setattr(pairs, "ENUMERATION_LIMIT", limit)
    image_ids, subject_ids, class_ids = _toy(n_subjects=8, per_class=3)       # 48 imagens
    # um grupo grande de arquivos idênticos espalhado por 8 indivíduos (uma imagem de cada)
    spread = [f"toy/{s:03d}/L/img00" for s in range(8)]
    hashes = _hashes(image_ids, same=[spread, ("toy/000/R/img00", "toy/000/R/img01")])
    cross_identical = 8 * 7 // 2
    n = len(image_ids)
    candidates = n * (n - 1) // 2 - 8 * (6 * 5 // 2)
    by_id = dict(zip(image_ids, hashes))
    for wanted in (200, candidates - cross_identical - 5):                    # amostra pequena e quase tudo
        arrays, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, max_impostor=wanted, seed=3,
                                           name="lamp_all", content_hashes=hashes)
        _assert_invariants(arrays, dict(zip(image_ids, class_ids)), dict(zip(image_ids, subject_ids)))
        assert meta["impostor_sampled"] is True and meta["n_impostor"] == wanted
        assert meta["n_impostor_available"] == candidates - cross_identical
        assert meta["n_impostor_identical_excluded"] == cross_identical
        assert all(by_id[a] != by_id[b] for a, b in _pair_set(arrays))
        again, _ = pairs.build_pairset(image_ids, subject_ids, class_ids, max_impostor=wanted, seed=3,
                                       name="lamp_all", content_hashes=hashes)
        for key in layout.PAIRSET_ARRAYS:
            assert np.array_equal(arrays[key], again[key]), key
    # limite acima do disponível JÁ REDUZIDO: todos, sem amostragem
    everything, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, max_impostor=candidates - cross_identical,
                                           name="lamp_all", content_hashes=hashes)
    assert meta["impostor_sampled"] is False and meta["n_impostor"] == candidates - cross_identical


def test_check_pairset_fails_on_left_right_genuine_pair():
    """Um genuíno trocado por esquerdo x direito do mesmo indivíduo: mesmo indivíduo, classes diferentes."""
    image_ids, subject_ids, class_ids = _toy()
    arrays, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, name="toy", content_hashes=_hashes(image_ids))
    ids = [str(i) for i in arrays["image_ids"]]
    classes = np.array([dict(zip(image_ids, class_ids))[i] for i in ids])
    pairs.check_pairset(arrays)                                                # assinatura antiga continua valendo
    pairs.check_pairset(arrays, classes)
    broken = {key: value.copy() for key, value in arrays.items()}
    first = int(np.flatnonzero(broken["label"] == 1)[0])
    broken["idx_a"][first], broken["idx_b"][first] = ids.index("toy/000/L/img00"), ids.index("toy/000/R/img00")
    pairs.check_pairset(broken)             # sem a classe o defeito passa: os dois lados são do mesmo indivíduo
    with pytest.raises(ValueError, match="classes diferentes"):
        pairs.check_pairset(broken, classes)
    with pytest.raises(ValueError, match="classes diferentes"):
        pairs.check_pairset(broken, class_codes=np.unique(classes, return_inverse=True)[1])  # códigos inteiros


def test_check_pairset_detects_other_defects():
    image_ids, subject_ids, class_ids = _toy()
    hashes = _hashes(image_ids, same=[SAME_CLASS, ACROSS])
    arrays, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, name="toy", content_hashes=hashes)
    ids = [str(i) for i in arrays["image_ids"]]
    order = [image_ids.index(i) for i in ids]
    classes, subjects, sorted_hashes = (np.asarray(v)[order] for v in (class_ids, subject_ids, hashes))
    full = dict(class_codes=classes, content_hashes=sorted_hashes, subject_codes=subjects, meta=meta)
    pairs.check_pairset(arrays, **full)

    def variant(**changes):
        out = {key: value.copy() for key, value in arrays.items()}
        out.update(changes)
        return out

    keep = np.ones(len(arrays["label"]), bool)
    keep[0] = False                                                            # falta um genuíno
    dropped = {k: (v[keep] if k in ("idx_a", "idx_b", "label", "subj_a", "subj_b") else v) for k, v in arrays.items()}
    with pytest.raises(ValueError, match="incompleto"):
        pairs.check_pairset(dropped, classes)
    keep = np.ones(len(arrays["label"]), bool)
    keep[-1] = False                                                           # falta um impostor
    dropped = {k: (v[keep] if k in ("idx_a", "idx_b", "label", "subj_a", "subj_b") else v) for k, v in arrays.items()}
    with pytest.raises(ValueError):
        pairs.check_pairset(dropped, **dict(full, meta=dict(meta, n_impostor=meta["n_impostor"] - 1)))
    # o par idêntico reintroduzido
    a, b = ids.index(SAME_CLASS[0]), ids.index(SAME_CLASS[1])
    extra = variant(
        idx_a=np.append(arrays["idx_a"], a).astype(np.int32), idx_b=np.append(arrays["idx_b"], b).astype(np.int32),
        label=np.append(arrays["label"], 1).astype(np.int8),
        subj_a=np.append(arrays["subj_a"], 0).astype(np.int32), subj_b=np.append(arrays["subj_b"], 0).astype(np.int32),
    )
    with pytest.raises(ValueError, match="conteúdo idêntico"):
        pairs.check_pairset(extra, content_hashes=sorted_hashes)
    # contadores dos metadados que não batem com os hashes
    with pytest.raises(ValueError, match="n_genuine_identical_excluded"):
        pairs.check_pairset(arrays, **dict(full, meta=dict(meta, n_genuine_identical_excluded=0)))
    with pytest.raises(ValueError, match="n_impostor_identical_excluded"):
        pairs.check_pairset(arrays, **dict(full, meta=dict(meta, n_impostor_identical_excluded=0)))
    # defeitos básicos
    with pytest.raises(ValueError, match="idx_a < idx_b"):
        pairs.check_pairset(variant(idx_a=arrays["idx_b"], idx_b=arrays["idx_a"]))
    with pytest.raises(ValueError, match="duplicados"):
        pairs.check_pairset(variant(idx_a=np.r_[arrays["idx_a"][:1], arrays["idx_a"][:-1]], idx_b=np.r_[arrays["idx_b"][:1], arrays["idx_b"][:-1]],
                                    label=np.r_[arrays["label"][:1], arrays["label"][:-1]],
                                    subj_a=np.r_[arrays["subj_a"][:1], arrays["subj_a"][:-1]], subj_b=np.r_[arrays["subj_b"][:1], arrays["subj_b"][:-1]]))
    flipped = variant()
    flipped["label"][-1] = 1                                                   # impostor rotulado como genuíno
    with pytest.raises(ValueError, match="genuíno entre indivíduos"):
        pairs.check_pairset(flipped)
    # indivíduo derivado de outra fonte que não confere com subj_a/subj_b
    wrong = subjects.copy()
    wrong[ids.index("toy/000/L/img00")] = "005"
    with pytest.raises(ValueError):
        pairs.check_pairset(arrays, subject_codes=wrong)


def test_order_of_input_does_not_matter():
    image_ids, subject_ids, class_ids = _toy()
    hashes = _hashes(image_ids, same=[SAME_CLASS, ACROSS])
    ref, ref_meta = pairs.build_pairset(image_ids, subject_ids, class_ids, max_impostor=200, seed=7, name="toy",
                                        content_hashes=hashes)
    perm = np.random.default_rng(3).permutation(len(image_ids))
    shuffled = [[seq[i] for i in perm] for seq in (image_ids, subject_ids, class_ids, hashes)]
    other, other_meta = pairs.build_pairset(*shuffled[:3], max_impostor=200, seed=7, name="toy", content_hashes=shuffled[3])
    assert ref_meta == other_meta
    for key in layout.PAIRSET_ARRAYS:
        assert np.array_equal(ref[key], other[key]), key


@pytest.mark.parametrize("limit", [0, pairs.ENUMERATION_LIMIT])
def test_sampling_is_exact_unique_and_reproducible(monkeypatch, limit):
    # limit=0 força o caminho de amostragem por rejeição (usado no Lamp completo).
    monkeypatch.setattr(pairs, "ENUMERATION_LIMIT", limit)
    image_ids, subject_ids, class_ids = _toy(n_subjects=30, per_class=4)
    kwargs = dict(max_impostor=3000, seed=20261215, name="lamp_all")
    first, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, **kwargs)
    second, _ = pairs.build_pairset(image_ids, subject_ids, class_ids, **kwargs)
    _assert_invariants(first, dict(zip(image_ids, class_ids)), dict(zip(image_ids, subject_ids)))
    assert meta["n_impostor"] == 3000 and meta["impostor_sampled"] is True
    assert meta["n_impostor_available"] > 3000
    assert meta["n_genuine"] == 60 * 6                 # genuínos nunca são amostrados
    for key in layout.PAIRSET_ARRAYS:
        assert np.array_equal(first[key], second[key]), key
    other_seed, _ = pairs.build_pairset(image_ids, subject_ids, class_ids, max_impostor=3000, seed=1, name="lamp_all")
    other_name, _ = pairs.build_pairset(image_ids, subject_ids, class_ids, max_impostor=3000, seed=20261215, name="interval_all")
    assert not np.array_equal(first["idx_a"], other_seed["idx_a"])
    assert not np.array_equal(first["idx_a"], other_name["idx_a"])


def test_sampling_covers_all_subjects_roughly_uniformly(monkeypatch):
    monkeypatch.setattr(pairs, "ENUMERATION_LIMIT", 0)
    image_ids, subject_ids, class_ids = _toy(n_subjects=20, per_class=5)
    arrays, _ = pairs.build_pairset(image_ids, subject_ids, class_ids, max_impostor=8000, seed=5, name="x")
    impostor = arrays["label"] == 0
    counts = np.bincount(np.concatenate([arrays["subj_a"][impostor], arrays["subj_b"][impostor]]), minlength=20)
    assert counts.min() > 0.8 * counts.mean() and counts.max() < 1.2 * counts.mean()


def test_limit_above_available_returns_all():
    image_ids, subject_ids, class_ids = _toy()
    everything, _ = pairs.build_pairset(image_ids, subject_ids, class_ids, name="toy")
    capped, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, max_impostor=10**9, name="toy")
    assert meta["impostor_sampled"] is False and np.array_equal(everything["idx_b"], capped["idx_b"])


def test_rejects_inconsistent_input():
    image_ids, subject_ids, class_ids = _toy()
    with pytest.raises(ValueError, match="duplicados"):
        pairs.build_pairset(image_ids + image_ids[:1], subject_ids + subject_ids[:1], class_ids + class_ids[:1])
    broken = list(subject_ids)
    broken[0] = "999"  # mesma classe atribuída a dois indivíduos
    with pytest.raises(ValueError, match="mais de um indivíduo"):
        pairs.build_pairset(image_ids, broken, class_ids)
    with pytest.raises(ValueError, match="content_hashes"):
        pairs.build_pairset(image_ids, subject_ids, class_ids, content_hashes=_hashes(image_ids)[:-1])
    with pytest.raises(ValueError, match="vazias"):
        pairs.build_pairset(image_ids, subject_ids, class_ids, content_hashes=[""] + _hashes(image_ids)[1:])


def test_full_protocol_scale_thousand_test():
    """Tamanho real do teste do Thousand: 200 indivíduos x 2 olhos x 10 imagens (~8 milhões de pares).

    Três pares de arquivos idênticos dentro de classes (como acontece nos dados reais): a soma
    genuínos + excluídos é que vale C(10, 2) por classe; ``n_genuine`` sozinho depende dos dados.
    """
    image_ids, subject_ids, class_ids = _toy(n_subjects=200, per_class=10)
    same = [("toy/003/L/img00", "toy/003/L/img01"), ("toy/050/R/img04", "toy/050/R/img09"), ("toy/199/L/img02", "toy/199/L/img03")]
    arrays, meta = pairs.build_pairset(image_ids, subject_ids, class_ids, name=layout.thousand_pairset_name("test", 0),
                                       content_hashes=_hashes(image_ids, same=same))
    assert meta["n_images"] == 4000 and meta["n_subjects"] == 200 and meta["n_classes"] == 400
    assert meta["n_genuine_identical_excluded"] == 3
    assert meta["n_genuine"] + meta["n_genuine_identical_excluded"] == 400 * 45
    assert meta["n_impostor"] == 4000 * 3999 // 2 - 200 * (20 * 19 // 2) == 7_960_000
    assert meta["n_impostor_identical_excluded"] == 0
    assert arrays["idx_a"].nbytes + arrays["idx_b"].nbytes < 70_000_000  # int32: ~64 MB
    pairs.check_pairset(arrays)


# ----------------------------------------------------------------------------
# Arquivos gravados
# ----------------------------------------------------------------------------

def test_saved_pairsets_of_smoke_profile(smoke_cfg):
    names = layout.pairset_names(smoke_cfg)
    assert names == [
        "thousand_test_fold0", "thousand_val_fold0", "thousand_test_fold1", "thousand_val_fold1",
        "interval_all", "lamp_all",
    ]
    assert layout.pairset_names(smoke_cfg, fold=1) == ["thousand_test_fold1", "thousand_val_fold1", "interval_all", "lamp_all"]
    # pares só para os folds de protocol.folds (as partições existem para todos os n_folds)
    assert sorted(p.stem for p in smoke_cfg.paths.pairs.iterdir()) == sorted(names)
    for name in names:
        ps = layout.load_pairs(smoke_cfg, name)
        manifest = layout.load_manifest(smoke_cfg, layout.pairset_dataset(name))
        arrays = {key: getattr(ps, key) for key in layout.PAIRSET_ARRAYS}
        _assert_invariants(arrays, dict(zip(manifest["image_id"], manifest["class_id"])),
                           dict(zip(manifest["image_id"], manifest["subject_id"])))
        assert ps.n_pairs == len(ps) == ps.n_genuine + ps.n_impostor
        assert ps.meta["n_genuine"] == ps.n_genuine and ps.meta["n_impostor"] == ps.n_impostor
        assert ps.meta["dataset"] == layout.pairset_dataset(name)
        assert ps.meta["identical_rule"] == "exclude_same_content_hash"
        assert ps.meta["n_genuine_identical_excluded"] == 0 and ps.meta["n_impostor_identical_excluded"] == 0
        rows = manifest[manifest["image_id"].isin([str(i) for i in ps.image_ids])]
        assert ps.meta["rows_content_sha256"] == layout.rows_content_sha256(rows)
    for fold in layout.folds(smoke_cfg):
        split = layout.load_split(smoke_cfg, fold)
        for part in ("test", "val"):
            ps = layout.load_pairs(smoke_cfg, layout.thousand_pairset_name(part, fold))
            assert [str(s) for s in ps.subjects] == split[f"{part}_subjects"]       # só indivíduos da partição
            assert (ps.meta["fold"], ps.meta["part"]) == (fold, part)
            assert ps.n_genuine == 4 * 6 and ps.n_impostor == 16 * 15 // 2 - 2 * 28  # 2 indivíduos x 2 olhos x 4 imagens
    interval = layout.load_pairs(smoke_cfg, "interval_all")
    assert interval.n_impostor == 100 and interval.meta["impostor_sampled"] is True
    assert interval.n_genuine == 8 * 3 and len(interval.image_ids) == 24
    lamp = layout.load_pairs(smoke_cfg, "lamp_all")
    assert lamp.n_impostor == 24 * 23 // 2 - 4 * 15 and lamp.meta["impostor_sampled"] is False


def test_align_maps_pairset_images_to_another_order(smoke_cfg):
    ps = layout.load_pairs(smoke_cfg, "lamp_all")
    manifest_ids = layout.load_manifest(smoke_cfg, "lamp")["image_id"].tolist()[::-1]
    rows = ps.align(manifest_ids)
    assert [manifest_ids[r] for r in rows] == [str(i) for i in ps.image_ids]
    assert ps.align(manifest_ids[:3]).min() == -1


def test_build_all_pairs_is_resumable_and_refuses_silent_change(smoke_cfg, tmp_path):
    path = layout.pairs_path(smoke_cfg, "interval_all")
    before = path.stat().st_mtime_ns
    metas = pairs.build_all_pairs(smoke_cfg)
    assert path.stat().st_mtime_ns == before and set(metas) == set(layout.pairset_names(smoke_cfg))
    changed = load_config(smoke_cfg.config_path, overrides={"protocol": {"max_impostor_pairs": {"interval_all": 50}}})
    with pytest.raises(RuntimeError, match="--force"):
        pairs.build_all_pairs(changed)
    assert path.stat().st_mtime_ns == before


def _copy_pairs(smoke_cfg, tmp_path, **overrides):
    other = load_config(smoke_cfg.config_path, overrides={"paths": {"pairs": str(tmp_path / "pairs")}, **overrides})
    pairs.build_all_pairs(other)
    return other


def _rewrite(cfg, name, arrays=None, meta=None):
    ps = layout.load_pairs(cfg, name)
    current = {key: getattr(ps, key) for key in layout.PAIRSET_ARRAYS}
    layout.save_pairset(layout.pairs_path(cfg, name), {**current, **(arrays or {})}, ps.meta if meta is None else meta)


def test_pair_file_without_identical_rule_is_refused_without_force(smoke_cfg, tmp_path):
    """Arquivo do construtor antigo (mesmas imagens e parâmetros, sem identical_rule): não é "atual"."""
    other = _copy_pairs(smoke_cfg, tmp_path)
    for name in ("interval_all", "thousand_val_fold0"):
        path = layout.pairs_path(other, name)
        meta = layout.read_pairset_meta(path)
        old_meta = {k: v for k, v in meta.items()
                    if k not in ("identical_rule", "n_genuine_identical_excluded", "n_impostor_identical_excluded",
                                 "rows_content_sha256")}
        with np.load(path) as data:
            layout.save_pairset(path, {key: data[key] for key in layout.PAIRSET_ARRAYS}, old_meta)
        with pytest.raises(RuntimeError, match="--force") as error:
            pairs.build_all_pairs(other)
        assert "identical_rule" in str(error.value) and "construtor antigo" in str(error.value)
        with pytest.raises(RuntimeError, match="identical_rule"):
            layout.load_pairs(other, name)
        pairs.build_all_pairs(other, force=True)
        assert layout.read_pairset_meta(path) == meta
        assert layout.load_pairs(other, name).meta["identical_rule"] == "exclude_same_content_hash"


def test_changed_image_content_is_refused_without_force(smoke_cfg, tmp_path):
    """O hash de conteúdo das imagens entra na conferência "já existe e confere"."""
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    for dataset in layout.DATASETS:
        (manifests / f"{dataset}.csv").write_bytes(layout.manifest_path(smoke_cfg, dataset).read_bytes())
    other = _copy_pairs(smoke_cfg, tmp_path, paths={"pairs": str(tmp_path / "pairs"), "manifests": str(manifests)})
    df = layout.load_manifest(other, "lamp")
    df.loc[df.index[0], "content_sha256"] = "f" * 64
    layout.save_manifest(df, layout.manifest_path(other, "lamp"))
    with pytest.raises(RuntimeError, match="rows_content_sha256"):
        pairs.build_all_pairs(other)


def test_old_scheme_pair_files_block_the_build(smoke_cfg, tmp_path):
    other = load_config(smoke_cfg.config_path, overrides={"paths": {"pairs": str(tmp_path / "pairs")}})
    (tmp_path / "pairs").mkdir()
    (tmp_path / "pairs" / "thousand_test_seed11.npz").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="esquema antigo"):
        pairs.build_all_pairs(other, force=True)
    assert not layout.pairs_path(other, "thousand_test_fold0").exists()


def test_verify_pairset_file_reopens_and_checks_against_manifest_and_split(smoke_cfg, tmp_path):
    for name in layout.pairset_names(smoke_cfg):
        report = pairs.verify_pairset_file(smoke_cfg, name)
        ps = layout.load_pairs(smoke_cfg, name)
        assert report["verified"] is True and report["name"] == name
        assert (report["n_genuine"], report["n_impostor"]) == (ps.n_genuine, ps.n_impostor)
        assert report["n_genuine"] + report["n_genuine_identical_excluded"] == report["n_genuine_same_class_pairs"]
        assert report["file_sha256"] == layout.file_sha256(layout.pairs_path(smoke_cfg, name))
        assert report["content_sha256"] == layout.pairset_content_sha256(ps)
        assert "conferido" in pairs.format_pairset_line(report) and name in pairs.format_pairset_line(report)

    other = _copy_pairs(smoke_cfg, tmp_path)
    name = "thousand_test_fold0"
    ps = layout.load_pairs(other, name)
    good = {key: getattr(ps, key) for key in layout.PAIRSET_ARRAYS}

    label = good["label"].copy()
    label[-1] = 1                                                              # um impostor rotulado como genuíno
    _rewrite(other, name, {"label": label})
    with pytest.raises(ValueError, match=name):
        pairs.verify_pairset_file(other, name)

    keep = np.ones(ps.n_pairs, bool)
    keep[0] = False                                                            # um genuíno a menos, metadados coerentes
    _rewrite(other, name, {k: good[k][keep] for k in ("idx_a", "idx_b", "label", "subj_a", "subj_b")} | {"label": good["label"][keep]},
             meta=dict(ps.meta, n_genuine=ps.meta["n_genuine"] - 1))
    with pytest.raises(ValueError, match="incompleto"):
        pairs.verify_pairset_file(other, name)

    _rewrite(other, name, good, meta=dict(ps.meta, n_impostor=ps.meta["n_impostor"] + 1))
    with pytest.raises(ValueError):
        pairs.verify_pairset_file(other, name)

    _rewrite(other, name, good, meta=dict(ps.meta, rows_content_sha256="0" * 64))
    with pytest.raises(ValueError, match="rows_content_sha256"):
        pairs.verify_pairset_file(other, name)

    # o arquivo de VALIDAÇÃO gravado sob o nome do TESTE: indivíduos de outra lista da partição
    val = layout.load_pairs(other, "thousand_val_fold0")
    layout.save_pairset(layout.pairs_path(other, name), {key: getattr(val, key) for key in layout.PAIRSET_ARRAYS},
                        dict(val.meta, name=name, part="test"))
    with pytest.raises(ValueError, match="test_subjects"):
        pairs.verify_pairset_file(other, name)

    pairs.build_all_pairs(other, force=True)
    assert pairs.verify_pairset_file(other, name)["verified"] is True
