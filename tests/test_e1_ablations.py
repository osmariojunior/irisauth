"""Ablações EXPLORATÓRIAS do sistema A (``docs/ablacoes.md``; spec_ml_adicoes, seção 5).

Três partes:

* arquivos de configuração (sem TensorFlow e sem dados): cada ablação do perfil completo e da fumaça muda
  exatamente UM fator da impressão digital do treino, o mesmo nos dois perfis, e a impressão digital dos
  modelos principais (perfil completo, fold 0) não muda;
* seção de ablações da análise do E1 sobre modelos, embeddings e escores FABRICADOS (reaproveita o perfil
  sintético e os ajudantes de ``test_e1_analysis``): validação e teste do fold 0, diferença pareada
  ablação − A, épocas até a seleção, rótulos exploratórios, e a decisão principal intacta;
* ``entrada_128`` de ponta a ponta no perfil miniatura (CPU, 1 época): cache próprio de 128x128, modelo,
  embedder e embeddings com o tamanho da variante.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common, e1_analysis
from irisauth.experiments.common import SYSTEM_A
from irisauth.metrics import biometric

from test_e1_analysis import (  # noqa: F401 - ``profile`` é a fixture do perfil sintético preparado
    FOLDS, build_e1, profile, read_csv, simulate, write_model, write_scores, write_variant,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FULL_FOLD0_FINGERPRINT = "ad8743c2f4509cb53163629464c8f6588777598d007e4e8a4c677c8d6c2c1811"
ABLATION_NAMES = ("sem_aumento", "margem_zero", "entrada_128")
FACTOR_CHANGES = {
    "sem_aumento": {"train": {"augment": {"enabled": False}}},
    "margem_zero": {"arcface": {"margin": 0.0}},
    "entrada_128": {"preprocess": {"height": 128, "width": 128, "pad_value": 255}},
}


# ----------------------------------------------------------------------------
# Arquivos de configuração
# ----------------------------------------------------------------------------

def _config_part(cfg) -> dict:
    """Parte da impressão digital do treino que vem SÓ da configuração (sem partição nem pares)."""
    from irisauth.models.augment import augment_config_from
    from irisauth.models.modelspec import model_spec_from_config
    from irisauth.models.train import FINGERPRINT_EXCLUDED_TRAIN_KEYS, train_params_from_config

    pre = cfg.preprocess
    return {
        "model": model_spec_from_config(cfg).to_dict(),
        "train": {k: v for k, v in train_params_from_config(cfg).to_dict().items()
                  if k not in FINGERPRINT_EXCLUDED_TRAIN_KEYS},
        "augment": augment_config_from(cfg.train.get("augment")).to_dict(),
        "preprocess": {"height": int(pre.height), "width": int(pre.width), "pad_value": int(pre.pad_value)},
        "mixed_precision": bool(cfg.runtime.get("mixed_precision", False)),
        "variant": layout.variant(cfg),
    }


def _raw_sections(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if k != "_base_"}


@pytest.mark.parametrize("profile_name", ["full", "smoke"])
def test_each_ablation_changes_exactly_one_factor(profile_name):
    from irisauth.models.variants import available_variants, check_variant_compatible, load_variant_config

    profile_path = REPO_ROOT / "configs" / f"{profile_name}.yaml"
    base = load_config(profile_path)
    found = available_variants(profile_path)
    assert set(ABLATION_NAMES) <= set(found)
    assert set(e1_analysis.ABLATIONS) == set(ABLATION_NAMES) and e1_analysis.ABLATION_FOLD == 0
    for name in ABLATION_NAMES:
        vcfg = load_variant_config(profile_path, name)
        check_variant_compatible(vcfg, base_cfg=base)
        assert Path(vcfg.config_path) == found[name] and layout.variant(vcfg) == name
        assert layout.system_a_name(vcfg) == name
        assert layout.e1_dir(vcfg, 0) == Path(base.paths.artifacts) / "e1_variantes" / name / "fold0"
        changes = e1_analysis.ablation_factor_changes(_config_part(base), _config_part(vcfg))
        assert changes == sorted(e1_analysis.ABLATIONS[name]["changes"]), (name, changes)
        # nada além do fator: o mesmo limite de épocas e as mesmas seções fora do treino do sistema A
        assert vcfg.train.epochs == base.train.epochs and vcfg.e1.to_dict() == base.e1.to_dict()


def test_ablation_values_and_smoke_files_mirror_the_full_ones():
    from irisauth.models.variants import load_variant_config

    for name in ABLATION_NAMES:
        full = REPO_ROOT / "configs" / "variants" / f"{name}.yaml"
        smoke = REPO_ROOT / "configs" / "variants" / "smoke" / f"{name}.yaml"
        assert _raw_sections(full) == _raw_sections(smoke) == {"variant": name, **FACTOR_CHANGES[name]}
        assert yaml.safe_load(full.read_text(encoding="utf-8"))["_base_"] == "../full.yaml"
        assert yaml.safe_load(smoke.read_text(encoding="utf-8"))["_base_"] == "../../smoke.yaml"
        text = full.read_text(encoding="utf-8")
        assert "EXPLORATÓRIA" in text and "fold 0" in text
    # margem_zero mantém o cronograma da margem do principal (mesmo W, mesmas épocas de seleção)
    from irisauth.models.train import full_margin_start, train_params_from_config

    base = load_config(REPO_ROOT / "configs" / "full.yaml")
    zero = load_variant_config(REPO_ROOT / "configs" / "full.yaml", "margem_zero")
    a, b = train_params_from_config(base), train_params_from_config(zero)
    assert b.margin == 0.0 and full_margin_start(a) == full_margin_start(b)
    assert (a.margin_start, a.margin_hold_epochs, a.margin_warmup_epochs) == (
        b.margin_start, b.margin_hold_epochs, b.margin_warmup_epochs)
    # entrada_128: o cache tem nome próprio (o de 150x150 do principal não é tocado) e a CNN aceita 128
    from irisauth.data.preprocess import cache_paths
    from irisauth.models.modelspec import MIN_INPUT_SIDE, model_spec_from_config

    small = load_variant_config(REPO_ROOT / "configs" / "full.yaml", "entrada_128")
    assert cache_paths(small, "thousand")[0].name == "thousand_128x128_pad255.npy"
    assert cache_paths(base, "thousand")[0].name == "thousand_150x150_pad255.npy"
    assert cache_paths(small, "thousand")[0].parent == cache_paths(base, "thousand")[0].parent
    assert model_spec_from_config(small).input_shape == (128, 128, 1) and MIN_INPUT_SIDE == 128


def test_main_models_fingerprint_is_unchanged():
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload

    cfg = load_config(REPO_ROOT / "configs" / "full.yaml")
    if not (layout.split_path(cfg, 0).is_file() and layout.manifest_path(cfg, "thousand").is_file()
            and layout.pairs_path(cfg, layout.thousand_pairset_name("val", 0)).is_file()):
        pytest.skip("dados do perfil completo ausentes nesta máquina")
    assert fingerprint_of(training_fingerprint_payload(cfg, 0)) == FULL_FOLD0_FINGERPRINT


# ----------------------------------------------------------------------------
# Seção de ablações da análise (dados fabricados, sem TensorFlow)
# ----------------------------------------------------------------------------

def write_embeddings(c, fold: int, *, noise: float, seed: int, model_sha: str | None = None) -> Path:
    """``embeddings_thousand.npz`` fabricado: centro aleatório por classe + ruído, norma 1."""
    manifest = layout.load_manifest(c, "thousand")
    rng = np.random.default_rng(seed)
    classes = sorted(manifest["class_id"].unique())
    centers = {k: rng.normal(size=16) for k in classes}
    emb = np.stack([centers[k] + noise * rng.normal(size=16) for k in manifest["class_id"]]).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    if model_sha is None:
        model_sha = layout.file_sha256(layout.e1_dir(c, fold) / "model.keras")
    meta = {"fold": fold, "profile": c.profile, "model_sha256": model_sha, "variant": layout.variant(c)}
    path = layout.embeddings_path(c, fold, "thousand")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, image_ids=np.asarray(manifest["image_id"], dtype=np.str_), embeddings=emb,
                        meta=np.asarray(json.dumps(meta)))
    return path


def build_ablation(cfg, name: str, dprime: float, *, folds=(0,), changes=None, embeddings=True, noise=0.6, **meta):
    """Modelo (impressão digital real da ablação), escores do teste do Thousand e embeddings fabricados."""
    vcfg = write_variant(cfg, name, changes if changes is not None else FACTOR_CHANGES[name])
    rng = np.random.default_rng(91)
    for fold in folds:
        write_model(vcfg, fold, **{"best_epoch": 70, "train_seconds": 300.0, **meta})
        sha = layout.file_sha256(layout.e1_dir(vcfg, fold) / "model.keras")
        pairs = layout.load_pairs(cfg, layout.thousand_pairset_name("test", fold))
        write_scores(vcfg, fold, name, pairs, simulate(pairs, dprime, rng), model_sha256=sha, template_bytes=512)
        if embeddings:
            write_embeddings(vcfg, fold, noise=noise, seed=fold + 5)
    return vcfg


def _val_eer(c, fold: int) -> float:
    from irisauth.models.embed import load_embeddings
    from irisauth.models.scoring import cosine_pair_scores

    pairs = layout.load_pairs(c, layout.thousand_pairset_name("val", fold))
    ids, emb, _ = load_embeddings(c, fold, "thousand")
    return biometric.eer(*biometric.split_scores(cosine_pair_scores(emb, ids, pairs), pairs.label))


def test_ablation_section_is_exploratory_and_keeps_the_decision(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=3.0, b_dprime=2.5, latency=False)
    write_embeddings(cfg, 0, noise=0.9, seed=1)             # embeddings do principal no fold 0 (validação)
    before = e1_analysis.analyse(cfg, figures=False)
    assert before["exploratory"]["ablations"]["ablations"] == {}
    sem = build_ablation(cfg, "sem_aumento", dprime=2.0)                        # pior que o principal
    # duas mudanças: sinalizada (não é um fator só), mas ainda relatada; sem embeddings: sem validação
    build_ablation(cfg, "margem_zero", dprime=3.5, embeddings=False,
                   changes={"arcface": {"margin": 0.0}, "train": {"augment": {"enabled": False}}})
    build_ablation(cfg, "entrada_128", dprime=3.0, folds=(1,), embeddings=False)  # sem o fold 0
    after = e1_analysis.analyse(cfg)

    # a decisão principal não muda com ablações
    assert json.dumps(after["hypothesis"], sort_keys=True, default=str) == json.dumps(
        before["hypothesis"], sort_keys=True, default=str)
    section = after["exploratory"]["ablations"]
    assert section["exploratory"] is True and section["fold"] == 0
    assert "um fold só" in section["note"] and "sem correção para comparações múltiplas" in section["note"]
    assert set(section["ablations"]) == {"sem_aumento", "margem_zero"}
    assert "Fold 1" in section["not_analysed"]["entrada_128"]

    item = section["ablations"]["sem_aumento"]
    assert item["exploratory"] is True and item["one_factor"] is True
    assert item["fingerprint_changes"] == ["augment.enabled"] and not any(k.startswith("_") for k in item)
    # teste: a diferença pareada é EER(ablação) − EER(A) nos mesmos pares, com as multiplicidades do principal
    name = layout.thousand_pairset_name("test", 0)
    pairs = layout.load_pairs(cfg, name)
    eer = {}
    for system, c in ((SYSTEM_A, cfg), ("sem_aumento", sem)):
        score, _ = common.load_scores(common.scores_file(c, 0, system, name))
        eer[system] = biometric.eer(*biometric.split_scores(score, pairs.label))
    diff = item["test"]["difference_vs_cnn"]
    assert diff["diff"]["eer"]["estimate"] == pytest.approx(eer["sem_aumento"] - eer[SYSTEM_A])
    assert diff["diff"]["eer"]["ci_low"] > 0                                   # a ablação piora
    assert diff["meta"]["seed"] == after["per_fold"]["0"]["thousand"]["bootstrap"]["independent"]["meta"]["seed"]
    assert item["test"]["metrics"]["sem_aumento"]["reject"]["eer"] == pytest.approx(eer["sem_aumento"])
    assert "auc" in item["test"]["metrics"][SYSTEM_A]["reject"] and "auc" in diff["diff"]
    # validação: cosseno refeito dos embeddings dos dois modelos nos pares thousand_val_fold0
    val = item["validation"]
    assert val["available"] is True and val["pairset"] == "thousand_val_fold0"
    assert val["metrics"]["sem_aumento"]["reject"]["eer"] == pytest.approx(_val_eer(sem, 0))
    assert val["metrics"][SYSTEM_A]["reject"]["eer"] == pytest.approx(_val_eer(cfg, 0))
    assert val["difference_vs_cnn"]["diff"]["eer"]["estimate"] == pytest.approx(_val_eer(sem, 0) - _val_eer(cfg, 0))
    assert val["difference_vs_cnn"]["meta"]["exploratory"] is True and "otimistas" in val["note"]
    # treino: épocas até a seleção e tempo dos dois modelos
    assert item["training"]["sem_aumento"]["best_epoch"] == 70 and item["training"][SYSTEM_A]["best_epoch"] == 79
    assert item["training"]["sem_aumento"]["train_seconds"] == 300.0

    other = section["ablations"]["margem_zero"]
    assert other["one_factor"] is False and other["fingerprint_changes"] == ["augment.enabled", "train.margin"]
    assert other["validation"]["available"] is False
    assert any("margem_zero" in w and "um fator por vez" in w for w in section["warnings"])
    assert any("validação indisponível" in w for w in section["warnings"])

    # saídas rotuladas: CSV, tabelas e relatório
    out = common.e1_results_dir(cfg)
    rows = read_csv(out / "csv" / "exploratorio_ablacoes.csv")
    assert {r["ablation"] for r in rows} == {"sem_aumento", "margem_zero"} and {r["exploratory"] for r in rows} == {"true"}
    assert {r["set"] for r in rows if r["ablation"] == "sem_aumento"} == {"val", "test"}
    assert {r["set"] for r in rows if r["ablation"] == "margem_zero"} == {"test"}
    for table in ("desempenho", "diferencas", "treino"):
        md = (out / "tabelas" / f"tab_e1_exploratorio_ablacoes_{table}.md").read_text(encoding="utf-8")
        assert md.startswith("**E1 (EXPLORATÓRIO, ablações)") and "Ablação sem_aumento (exploratória)" in md, table
        assert "um fold só" in md and "sem correção para comparações múltiplas" in md
        assert "NÃO É RESULTADO EXPERIMENTAL" in md and (out / "tabelas" / f"tab_e1_exploratorio_ablacoes_{table}.tex").is_file()
    perf = (out / "tabelas" / "tab_e1_exploratorio_ablacoes_desempenho.md").read_text(encoding="utf-8")
    assert "Validação" in perf and "Teste" in perf and "(principal)" in perf
    train_table = (out / "tabelas" / "tab_e1_exploratorio_ablacoes_treino.md").read_text(encoding="utf-8")
    assert "augment.enabled" in train_table and "não é um fator só" in train_table
    report = (out / "e1_relatorio.md").read_text(encoding="utf-8")
    head, _, tail = report.partition("## Seções exploratórias")
    assert "tab_e1_exploratorio_ablacoes" not in head and "### Ablações" not in head
    assert "### Ablações (exploratórias, Fold 1, um fator por vez)" in tail
    assert "`entrada_128`: fora da análise de ablações" in tail
    saved = json.loads((out / "e1_summary.json").read_text(encoding="utf-8"))
    assert saved["exploratory"]["ablations"]["ablations"]["sem_aumento"]["exploratory"] is True
    # as ablações também aparecem na seção geral de variantes (todas exploratórias)
    assert {"sem_aumento", "margem_zero", "entrada_128"} <= set(saved["exploratory"]["variants"])


def test_ablation_with_embeddings_of_another_model_has_no_validation(profile, tmp_path):
    cfg = build_e1(profile, tmp_path, a_dprime=3.0, b_dprime=2.5, latency=False, folds_with_scores=(0,))
    write_embeddings(cfg, 0, noise=0.9, seed=1)
    vcfg = build_ablation(cfg, "sem_aumento", dprime=3.0, embeddings=False, epochs_max=3)   # rodada com --epochs 3
    write_embeddings(vcfg, 0, noise=0.6, seed=2, model_sha="f" * 64)            # extraídos com outro modelo
    summary = e1_analysis.analyse(cfg, figures=False)
    section = summary["exploratory"]["ablations"]
    item = section["ablations"]["sem_aumento"]
    assert item["validation"]["available"] is False and "outro modelo" in item["validation"]["reason"]
    assert any("limite de épocas 3" in w and "não isola o fator" in w for w in section["warnings"])
    assert item["test"]["difference_vs_cnn"]["diff"]["eer"]["estimate"] is not None
    assert summary["hypothesis"]["primary"]["folds"] == [0]


# ----------------------------------------------------------------------------
# entrada_128 de ponta a ponta (perfil miniatura, CPU)
# ----------------------------------------------------------------------------

def test_input_128_cache_model_and_embedder_follow_the_variant(smoke_cfg_path, smoke_cfg, tmp_path):
    from irisauth.config import configure_tensorflow
    from irisauth.data.preprocess import cache_paths, read_cache_meta
    from irisauth.experiments import e1_run
    from irisauth.models.embedder import load_embedder
    from irisauth.models.variants import load_variant_config

    try:
        configure_tensorflow(device="cpu")
    except RuntimeError:
        pass
    # a variante sobre o perfil miniatura, com resultados isolados neste teste (os artefatos são do perfil)
    path = tmp_path / "variants" / "entrada_128.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump({"_base_": str(smoke_cfg_path), "variant": "entrada_128",
                                    **FACTOR_CHANGES["entrada_128"]}, sort_keys=False), encoding="utf-8")
    vcfg = load_variant_config(path)
    main_cache = cache_paths(smoke_cfg, "thousand")[0]
    main_before = layout.file_sha256(main_cache) if main_cache.is_file() else None

    summary = e1_run.run(vcfg, folds=[0], steps=["train", "embed", "score_a"], epochs=1, device="cpu")
    assert summary["failed_folds"] == [], summary["per_fold"]
    # cache próprio de 128x128 (o de 150x150 do principal, se existe, não mudou)
    for dataset in ("thousand", "interval", "lamp"):
        npy, _ = cache_paths(vcfg, dataset)
        assert npy.name == f"{dataset}_128x128_pad255.npy" and npy.is_file()
        meta = read_cache_meta(vcfg, dataset)
        assert (meta["height"], meta["width"], meta["pad_value"]) == (128, 128, 255)
        assert np.load(npy, mmap_mode="r").shape[1:] == (128, 128)
    assert (layout.file_sha256(main_cache) if main_cache.is_file() else None) == main_before
    # modelo e embedder: entrada 128x128 (o embedder lê o tamanho de model_meta.json)
    model_dir = layout.e1_dir(vcfg, 0)
    meta = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["input_shape"] == [128, 128, 1] and meta["preprocess"] == {"height": 128, "width": 128, "pad_value": 255}
    assert meta["variant"] == "entrada_128" and meta["fingerprint_payload"]["preprocess"]["height"] == 128
    embedder = load_embedder(model_dir)
    assert (embedder.height, embedder.width, embedder.pad_value) == (128, 128, 255)
    manifest = layout.load_manifest(vcfg, "thousand")
    raw = layout.image_path(vcfg, manifest["rel_path"].iloc[0])
    assert embedder.preprocess(raw).shape == (128, 128)                      # caminho da latência: imagem bruta
    one = embedder.embed_paths([raw])
    assert one.shape == (1, 128) and np.isclose(np.linalg.norm(one), 1.0, atol=1e-3)
    with np.load(layout.embeddings_path(vcfg, 0, "thousand"), allow_pickle=False) as data:
        emb_meta = json.loads(str(data["meta"]))
        row = list(data["image_ids"]).index(manifest["image_id"].iloc[0])
        stored = data["embeddings"][row]
    assert emb_meta["preprocess"] == {"height": 128, "width": 128, "pad_value": 255}
    assert np.allclose(stored, one[0], atol=1e-4)                           # cache e imagem bruta: mesmo embedding
    name = layout.thousand_pairset_name("test", 0)
    assert common.scores_file(vcfg, 0, "entrada_128", name).is_file()
    assert common.scores_file(vcfg, 0, "entrada_128", name).parent == model_dir
