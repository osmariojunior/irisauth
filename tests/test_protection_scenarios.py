"""Testes dos escores protegidos nos cenários do E2 (token secreto, comprometido, desvinculação)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import stats

from irisauth.protection import biohash as bh
from irisauth.protection import scenarios as sc
from irisauth.protection.settings import protected_scores_path


def make_population(rng, n_classes, per_class, dim, noise=0.25):
    """Embeddings simulados: centro por classe + ruído, L2-normalizados (float32)."""
    centers = rng.standard_normal((n_classes, dim))
    x = np.repeat(centers, per_class, axis=0) + noise * np.sqrt(dim) * rng.standard_normal((n_classes * per_class, dim)) / np.sqrt(dim)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32), np.repeat(np.arange(n_classes), per_class)


def all_pairs(n):
    a, b = np.triu_indices(n, k=1)
    return a.astype(np.int32), b.astype(np.int32)


# ----------------------------------------------------------------------------
# Funções de baixo nível
# ----------------------------------------------------------------------------

def test_class_ids_from_image_ids():
    ids = ["thousand/000/L/S5000L00", "thousand/000/R/S5000R03", "interval/017/L/S1017L01"]
    assert sc.class_ids_from_image_ids(ids).tolist() == ["thousand:000:L", "thousand:000:R", "interval:017:L"]
    with pytest.raises(ValueError):
        sc.class_ids_from_image_ids(["sem-barras"])


@pytest.mark.parametrize("dim,n_bits", [(32, 24), (64, 64), (128, 100)])
@pytest.mark.parametrize("scenario", sc.SCENARIOS)
def test_fast_scorers_equal_slow_reference(scenario, dim, n_bits):
    rng = np.random.default_rng(dim + n_bits)
    x, classes = make_population(rng, 6, 3, dim)
    idx_a, idx_b = all_pairs(len(x))
    # Embaralha a ordem dos pares e de quem é a referência, para exercitar o agrupamento.
    order = rng.permutation(len(idx_a))
    idx_a, idx_b = idx_a[order], idx_b[order]
    swap = rng.random(len(idx_a)) < 0.5
    idx_a, idx_b = np.where(swap, idx_b, idx_a), np.where(swap, idx_a, idx_b)
    tokens = sc.experiment_tokens([f"c{c}" for c in range(6)], 99)
    tokens_b = sc.experiment_tokens([f"c{c}" for c in range(6)], 99, sc.SECOND_APPLICATION)
    matrices = bh.projection_matrices(tokens, dim, n_bits)
    matrices_b = bh.projection_matrices(tokens_b, dim, n_bits)

    fast = sc.score_pairs(x, classes, idx_a, idx_b, matrices, scenario, matrices_b=matrices_b)
    slow = sc.score_pairs_reference(x, classes, idx_a, idx_b, tokens, n_bits, scenario, tokens_b=tokens_b)
    assert fast.dtype == np.float32 and fast.shape == idx_a.shape
    np.testing.assert_array_equal(fast, slow)
    assert np.all((fast >= 0) & (fast <= 1))


def test_stolen_scenario_subset_and_full_projection_paths_agree():
    """O cenário stolen tem dois caminhos (projetar tudo ou só as imagens do grupo); ambos devem coincidir."""
    rng = np.random.default_rng(11)
    x, classes = make_population(rng, 40, 2, 32)
    idx_a, idx_b = all_pairs(len(x))
    tokens = sc.experiment_tokens([str(c) for c in range(40)], 5)
    matrices = bh.projection_matrices(tokens, 32, 32)
    dense = sc.score_pairs(x, classes, idx_a, idx_b, matrices, "stolen")
    keep = rng.random(len(idx_a)) < 0.1  # poucos pares por classe -> caminho com subconjunto
    sparse = sc.score_pairs(x, classes, idx_a[keep], idx_b[keep], matrices, "stolen")
    np.testing.assert_array_equal(sparse, dense[keep])
    slow = sc.score_pairs_reference(x, classes, idx_a[keep][:300], idx_b[keep][:300], tokens, 32, "stolen")
    np.testing.assert_array_equal(sparse[:300], slow)


def test_scenario_semantics():
    rng = np.random.default_rng(12)
    dim = n_bits = 128
    x, classes = make_population(rng, 30, 4, dim, noise=0.3)
    idx_a, idx_b = all_pairs(len(x))
    genuine = classes[idx_a] == classes[idx_b]
    tokens = sc.experiment_tokens([str(c) for c in range(30)], 1)
    tokens_b = sc.experiment_tokens([str(c) for c in range(30)], 1, sc.SECOND_APPLICATION)
    matrices = bh.projection_matrices(tokens, dim, n_bits)
    matrices_b = bh.projection_matrices(tokens_b, dim, n_bits)
    secret = sc.score_pairs(x, classes, idx_a, idx_b, matrices, "secret")
    stolen = sc.score_pairs(x, classes, idx_a, idx_b, matrices, "stolen")
    unlink = sc.score_pairs(x, classes, idx_a, idx_b, matrices, "unlinkability", matrices_b=matrices_b)
    cosine = np.einsum("ij,ij->i", x[idx_a].astype(np.float64), x[idx_b].astype(np.float64))

    # Genuínos usam o mesmo token nos dois cenários: escores idênticos.
    np.testing.assert_array_equal(secret[genuine], stolen[genuine])
    assert secret[genuine].mean() > 0.8
    # Token secreto: impostores ficam em torno de 0,5, independentemente da biometria.
    assert abs(secret[~genuine].mean() - 0.5) < 0.01
    assert abs(stats.spearmanr(cosine[~genuine], secret[~genuine]).statistic) < 0.2
    assert secret[~genuine].max() < secret[genuine].min()
    # Token comprometido: o escore protegido acompanha o cosseno (a projeção é a mesma).
    # Com 128 bits o ruído de quantização limita a correlação entre impostores (~0,6 aqui).
    assert stats.spearmanr(cosine, stolen).statistic > 0.5
    assert stats.spearmanr(cosine[~genuine], stolen[~genuine]).statistic > 0.5
    # Desvinculação: tokens independentes -> mated e non-mated indistinguíveis (~0,5).
    assert abs(unlink[genuine].mean() - 0.5) < 0.04
    assert abs(unlink[~genuine].mean() - 0.5) < 0.01
    with pytest.raises(ValueError):
        sc.score_pairs(x, classes, idx_a, idx_b, matrices, "unlinkability")
    with pytest.raises(ValueError):
        sc.score_pairs(x, classes, idx_a, idx_b, matrices, "outro")


def test_invalid_embeddings_give_nan_scores():
    rng = np.random.default_rng(13)
    x, classes = make_population(rng, 5, 3, 32)
    x = x.copy()
    x[4] = np.nan
    x[7] = 0.0
    idx_a, idx_b = all_pairs(len(x))
    matrices = bh.projection_matrices(sc.experiment_tokens([str(c) for c in range(5)], 2), 32, 32)
    valid = np.ones(len(x), dtype=bool)
    valid[10] = False
    touched = np.isin(idx_a, [4, 7, 10]) | np.isin(idx_b, [4, 7, 10])
    for scenario in ("secret", "stolen"):
        score = sc.score_pairs(x, classes, idx_a, idx_b, matrices, scenario, valid=valid)
        assert np.isnan(score[touched]).all() and np.isfinite(score[~touched]).all()
    with pytest.raises(ValueError):
        sc.score_pairs(x, classes, idx_a + len(x), idx_b, matrices, "secret")


# ----------------------------------------------------------------------------
# Alto nível e CLI sobre o perfil de fumaça miniatura
# ----------------------------------------------------------------------------

@pytest.fixture()
def e2_cfg_path(smoke_cfg_path, tmp_path) -> Path:
    """Perfil miniatura com ``artifacts`` próprio (não mexe nos artefatos compartilhados)."""
    profile = {
        "_base_": str(smoke_cfg_path),
        "paths": {"artifacts": str(tmp_path / "artifacts"), "results": str(tmp_path / "results")},
        "e2": {"biohash_bits": 64, "protection": {"token_seed": 4242}},
    }
    path = tmp_path / "e2.yaml"
    path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    return path


def write_fake_embeddings(cfg, fold, dim=96, drop=0):
    """Grava embeddings simulados para todos os subconjuntos usados pelos pares do fold."""
    from irisauth.data import embeddings_path, fold_seed, load_manifest

    rng = np.random.default_rng(fold_seed(cfg, fold))
    written = {}
    for dataset in ("thousand", "interval", "lamp"):
        manifest = load_manifest(cfg, dataset)
        codes, inverse = np.unique(manifest["class_id"].to_numpy(), return_inverse=True)
        centers = rng.standard_normal((len(codes), dim))
        x = centers[inverse] + 0.4 * rng.standard_normal((len(manifest), dim))
        x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
        ids = manifest["image_id"].to_numpy().astype(np.str_)
        if drop:
            ids, x = ids[drop:], x[drop:]
        path = embeddings_path(cfg, fold, dataset)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, image_ids=ids, embeddings=x)
        written[dataset] = (ids, x)
    return written


def test_protected_scores_on_pairset(e2_cfg_path):
    from irisauth.config import load_config
    from irisauth.data import load_pairs

    cfg = load_config(e2_cfg_path)
    emb = write_fake_embeddings(cfg, 0)
    pairs = load_pairs(cfg, "thousand_test_fold0")
    ids, x = emb["thousand"]
    cache: dict = {}
    scores = sc.protected_scores(x, ids, pairs, 64, token_seed=4242, matrix_cache=cache)
    assert set(scores) == set(sc.SCENARIOS)
    for score in scores.values():
        assert score.shape == (pairs.n_pairs,) and score.dtype == np.float32 and np.isfinite(score).all()
    genuine = pairs.label == 1
    np.testing.assert_array_equal(scores["secret"][genuine], scores["stolen"][genuine])
    assert scores["stolen"][genuine].mean() > scores["stolen"][~genuine].mean()

    # Confere com a referência lenta, usando os tokens derivados por classe.
    class_ids = sc.class_ids_from_image_ids(pairs.image_ids)
    classes, class_index = np.unique(class_ids, return_inverse=True)
    tokens = sc.experiment_tokens(classes, 4242)
    rows = pairs.align(ids)
    slow = sc.score_pairs_reference(x[rows], class_index, pairs.idx_a, pairs.idx_b, tokens, 64, "stolen")
    np.testing.assert_array_equal(scores["stolen"], slow)

    # Mapeamento explícito de tokens equivale à derivação; o cache evita regerar matrizes.
    mapping = {str(c): t for c, t in zip(classes, tokens)}
    n_cached = len(cache)
    again = sc.protected_scores(x, ids, pairs, 64, tokens=mapping, scenarios=["secret"], matrix_cache=cache)
    np.testing.assert_array_equal(again["secret"], scores["secret"])
    assert len(cache) == n_cached
    with pytest.raises(ValueError):
        sc.protected_scores(x, ids, pairs, 64)  # sem semente nem tokens
    with pytest.raises(ValueError):
        sc.protected_scores(x, ids, pairs, 64, tokens={})
    with pytest.raises(ValueError):
        sc.protected_scores(x, ids, pairs, 97, token_seed=1)  # n_bits > dim

    # Imagens sem embedding viram NaN só nos pares que as usam.
    partial = sc.protected_scores(x[3:], ids[3:], pairs, 64, token_seed=4242, scenarios=["stolen"])["stolen"]
    missing = set(ids[:3].tolist()) & set(pairs.image_ids.tolist())
    affected = np.isin(pairs.image_ids[pairs.idx_a], list(missing)) | np.isin(pairs.image_ids[pairs.idx_b], list(missing))
    assert np.isnan(partial[affected]).all()
    np.testing.assert_array_equal(partial[~affected], scores["stolen"][~affected])


def test_cli_writes_resumable_score_files(e2_cfg_path, capsys):
    from irisauth.config import load_config
    from irisauth.data import load_pairs, pairset_names

    cfg = load_config(e2_cfg_path)
    emb = write_fake_embeddings(cfg, 0)
    assert sc.main(["--config", str(e2_cfg_path), "--folds", "0"]) == 0
    assert "12 arquivo(s) gravado(s), 0 pulado(s)" in capsys.readouterr().out

    for name in pairset_names(cfg, 0):
        pairs = load_pairs(cfg, name)
        for scenario in sc.SCENARIOS:
            path = protected_scores_path(cfg, 0, scenario, name)
            assert path == Path(cfg.paths.artifacts) / "e2" / "fold0" / f"scores_biohash_{scenario}_{name}.npz"
            with np.load(path, allow_pickle=False) as data:
                assert str(data["system"]) == f"biohash_{scenario}" and str(data["pairset"]) == name
                assert int(data["n_bits"]) == 64
                assert data["score"].dtype == np.float32 and data["score"].shape == (pairs.n_pairs,)
                meta = json.loads(str(data["meta"]))
                score = data["score"]
            assert meta["algorithm"] == bh.ALGORITHM_ID and meta["token_seed"] == "4242"
            assert meta["n_nan"] == 0 and meta["template_bytes"] == 8 and meta["reference_side"] == "idx_a"
            assert meta["fold"] == 0 and "seed" not in meta
    ids, x = emb["thousand"]
    expected = sc.protected_scores(x, ids, load_pairs(cfg, "thousand_test_fold0"), 64, token_seed=4242)
    with np.load(protected_scores_path(cfg, 0, "stolen", "thousand_test_fold0")) as data:
        np.testing.assert_array_equal(data["score"], expected["stolen"])

    # Segunda execução: nada é recalculado.
    assert sc.main(["--config", str(e2_cfg_path), "--folds", "0"]) == 0
    assert "0 arquivo(s) gravado(s), 12 pulado(s)" in capsys.readouterr().out

    # Embeddings mudaram: recusa sem --force, recalcula com --force.
    write_fake_embeddings(cfg, 0, dim=80)
    assert sc.main(["--config", str(e2_cfg_path), "--folds", "0", "--pairsets", "interval_all"]) == 1
    assert "--force" in capsys.readouterr().err
    assert sc.main(["--config", str(e2_cfg_path), "--folds", "0", "--pairsets", "interval_all",
                    "--scenarios", "stolen", "--force"]) == 0
    assert "1 arquivo(s) gravado(s)" in capsys.readouterr().out

    # Fold sem embeddings: erro claro.
    assert sc.main(["--config", str(e2_cfg_path), "--folds", "1"]) == 1
    assert "embeddings não encontrados" in capsys.readouterr().err
    # Semente no lugar do índice do fold, ou fold fora de protocol.folds: recusa.
    assert sc.main(["--config", str(e2_cfg_path), "--folds", "11"]) == 1
    assert "fora do protocolo" in capsys.readouterr().err
    assert sc.main(["--config", str(e2_cfg_path), "--folds", "3"]) == 1
    assert "fora de protocol.folds" in capsys.readouterr().err


def test_protected_scores_dir_by_fold_and_variant(e2_cfg_path):
    from irisauth.config import load_config
    from irisauth.protection.settings import protected_scores_dir

    cfg = load_config(e2_cfg_path)
    assert protected_scores_dir(cfg, 1) == Path(cfg.paths.artifacts) / "e2" / "fold1"
    with pytest.raises(ValueError, match="fora do protocolo"):
        protected_scores_dir(cfg, 23)
    # Com variante do sistema A, os escores protegidos não se misturam com os do tratamento principal.
    variant = load_config(e2_cfg_path, overrides={"variant": "resnet50"})
    assert protected_scores_dir(variant, 0) == Path(cfg.paths.artifacts) / "e2_variantes" / "resnet50" / "fold0"
