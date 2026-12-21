"""Bloco X01 da extensão de 20/11/2026: réplicas de treino do sistema A [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X01_replicas_de_treino.md`` (seção 10.3). O que se testa:

1. as dez sementes saem da regra e são as dos arquivos de variante e de ``configs/extensao_a1.yaml``;
2. sem ``train.replica_seeds`` nada muda (parâmetros, impressão digital, semente de treino);
3. com ``train.replica_seeds`` a impressão digital difere só em duas chaves;
4. recusas da chave mal usada;
5. a semente da réplica chega às três fontes aleatórias do treino, e a de retomada segue a regra;
6. uma semente acima de 2**31 é aceita pelo Keras e por um passo de treino em CPU;
7. os arquivos novos não mudam o que a análise do E1 descobre (isolamento);
8. a variante de fumaça espelha a do perfil completo;
9. a análise, com dados fabricados de três execuções por fold;
10. a recusa do módulo quando o SHA-256 da especificação não confere.

Os treinos daqui duram uma ou duas épocas em CPU, sobre dados SINTÉTICOS; nenhum número é resultado.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.config import load_config
from irisauth.data import layout

from test_e1_ablations import write_embeddings
from test_e1_analysis import (  # noqa: F401 - ``profile`` é a fixture do perfil sintético preparado
    FOLDS, build_e1, make_cfg, profile, simulate, write_model, write_scores,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
ESPECIFICACAO = REPO_ROOT / "docs" / "registros" / "extensao_a1_20261120" / "X01_replicas_de_treino.md"
FULL_FOLD0_FINGERPRINT = "ad8743c2f4509cb53163629464c8f6588777598d007e4e8a4c677c8d6c2c1811"
SEMENTES = {
    1: [2142974123, 3041159026, 2070947395, 1119984849, 1432222668],
    2: [2888957095, 702705488, 1094635455, 3272482279, 1368264086],
}
VARIANTES_ANTIGAS = {"entrada_128", "margem_zero", "resnet50", "sem_aumento"}
# Chaves de ``train`` na impressão digital dos modelos já treinados (antes do campo de réplica).
CHAVES_DE_TREINO = {
    "batch_size", "learning_rate", "optimizer", "weight_decay", "clipnorm", "early_stopping_patience",
    "early_stopping_min_delta", "reduce_lr_patience", "reduce_lr_factor", "reduce_lr_min_delta", "min_learning_rate",
    "scale", "margin", "margin_start", "margin_hold_epochs", "margin_warmup_epochs",
}


def _parametros() -> dict:
    return yaml.safe_load((CONFIGS / "extensao_a1.yaml").read_text(encoding="utf-8"))["x01_replicas"]


def _tem_dados_reais(cfg) -> bool:
    return (layout.split_path(cfg, 0).is_file() and layout.manifest_path(cfg, "thousand").is_file()
            and layout.pairs_path(cfg, layout.thousand_pairset_name("val", 0)).is_file())


def _variante(diretorio: Path, perfil: Path, nome: str = "x01_r1", sementes=None, **outras) -> Path:
    """``<diretorio>/variants/<nome>.yaml`` com ``_base_`` no perfil e ``train.replica_seeds``."""
    dados = {"_base_": str(perfil), "variant": nome,
             "train": {"replica_seeds": sementes if sementes is not None else list(SEMENTES[1])}, **outras}
    caminho = diretorio / "variants" / f"{nome}.yaml"
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(yaml.safe_dump(dados, sort_keys=False), encoding="utf-8")
    return caminho


def _ler_csv(caminho: Path) -> list[dict]:
    with caminho.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------
# 1. Sementes
# ----------------------------------------------------------------------------

def test_sementes_saem_da_regra_e_estao_nos_arquivos():
    from irisauth.experiments.a1 import x01_replicas as x01

    params = _parametros()
    regra = {r: [int(np.random.SeedSequence([20261215, 1, 100 * r + k]).generate_state(1, dtype=np.uint32)[0])
                 for k in range(5)] for r in (1, 2)}
    assert regra == SEMENTES
    assert x01.sementes_pela_regra(params, 5) == SEMENTES
    assert {int(r): v for r, v in params["sementes_treino"].items()} == SEMENTES
    for r, nome in ((1, "x01_r1"), (2, "x01_r2")):
        bruto = yaml.safe_load((CONFIGS / "variants" / "a1" / f"{nome}.yaml").read_text(encoding="utf-8"))
        assert bruto["variant"] == nome and bruto["train"] == {"replica_seeds": SEMENTES[r]}
        assert set(bruto) == {"_base_", "variant", "train"}        # a variante não muda mais nada


def test_enumeracao_de_colisoes():
    from irisauth.experiments.a1 import x01_replicas as x01
    from irisauth.experiments.a1.base import ErroExtensao

    params = _parametros()
    n0 = params["n0"]
    outras = [*n0["outras_sementes_do_projeto"], *n0["fold_bootstrap_seeds"], *n0["sementes_conjuntas"]]
    resumo = x01.conferir_colisoes(n0["fold_seeds"], SEMENTES, outras, 150, 1_000_003)
    assert resumo == {"n_sementes": 15, "menor_distancia": 12, "n_valores_com_retomada": 2250,
                      "maior_valor_com_retomada": 3_421_482_726}
    with pytest.raises(ErroExtensao, match="repetidas"):
        x01.conferir_colisoes([11, 23], {1: [23, 99]})
    with pytest.raises(ErroExtensao, match="retomada"):
        x01.conferir_colisoes([11], {1: [11 + 1_000_003]})          # colide com a retomada do fold na época 1
    with pytest.raises(ErroExtensao, match="já usada"):
        x01.conferir_colisoes([11], {1: [20261215]}, outras=[20261215])
    with pytest.raises(ErroExtensao, match="acima"):
        x01.conferir_colisoes([11], {1: [2**32 - 10]})


# ----------------------------------------------------------------------------
# 2 a 4. Campo de réplica: neutro sem a chave, restrito com ela
# ----------------------------------------------------------------------------

def test_sem_replica_nada_muda(smoke_cfg):
    from irisauth.models.train import (
        TRAIN_PARAMS_LATER_DEFAULTS, train_params_from_config, training_fingerprint_payload, training_seed,
    )

    params = train_params_from_config(smoke_cfg)
    assert params.replica_seeds is None and "replica_seeds" not in params.to_dict()
    assert TRAIN_PARAMS_LATER_DEFAULTS["replica_seeds"] is None
    payload = training_fingerprint_payload(smoke_cfg, 0)
    assert set(payload["train"]) == CHAVES_DE_TREINO              # as mesmas chaves de antes do campo
    assert [training_seed(smoke_cfg, k) for k in range(5)] == [11, 23, 37, 53, 71]
    assert [training_seed(smoke_cfg, k) for k in range(5)] == [layout.fold_seed(smoke_cfg, k) for k in range(5)]


def test_impressao_digital_do_perfil_completo_nao_muda():
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload, training_seed

    cfg = load_config(CONFIGS / "full.yaml")
    assert [training_seed(cfg, k) for k in range(5)] == [11, 23, 37, 53, 71]
    if not _tem_dados_reais(cfg):
        pytest.skip("dados do perfil completo ausentes nesta máquina")
    payload = training_fingerprint_payload(cfg, 0)
    assert set(payload["train"]) == CHAVES_DE_TREINO
    assert fingerprint_of(payload) == FULL_FOLD0_FINGERPRINT


def test_as_13_impressoes_digitais_dos_modelos_treinados_conferem(capsys):
    """Controle N1 pelo próprio módulo (``--so-neutralidade``): lê metadados, não grava nada."""
    from irisauth.experiments.a1 import x01_replicas as x01

    cfg = load_config(CONFIGS / "a1.yaml")
    alvos = _parametros()["n1_impressoes_digitais"]
    assert len(alvos) == 13
    prontos = all((layout.e1_dir(load_config(CONFIGS / "full.yaml"), k) / "model_meta.json").is_file() for k in range(5))
    if not (_tem_dados_reais(cfg) and prontos):
        pytest.skip("modelos do perfil completo ausentes nesta máquina")
    linhas = x01.conferir_neutralidade(cfg, _parametros())
    assert [(l["modelo"], l["fold"], l["fingerprint"]) for l in linhas] == [
        (a["variante"] or "principal", a["fold"], a["fingerprint_sha256"]) for a in alvos]
    assert {l["semente_de_treino"] for l in linhas} <= {11, 23, 37, 53, 71}
    assert x01.main(["--config", str(CONFIGS / "a1.yaml"), "--so-neutralidade"]) == 0
    assert "13 de 13 conferem" in capsys.readouterr().out


def test_com_replica_a_impressao_digital_difere_so_em_duas_chaves(smoke_cfg, smoke_cfg_path, tmp_path):
    from irisauth.models.train import (
        payload_differences, train_params_from_config, training_fingerprint_payload, training_seed,
    )
    from irisauth.models.variants import load_variant_config

    vcfg = load_variant_config(_variante(tmp_path, smoke_cfg_path))
    assert train_params_from_config(vcfg).replica_seeds == tuple(SEMENTES[1])
    assert [training_seed(vcfg, k) for k in range(5)] == SEMENTES[1]
    assert [layout.fold_seed(vcfg, k) for k in range(5)] == [11, 23, 37, 53, 71]      # a semente do fold não muda
    principal, replica = training_fingerprint_payload(smoke_cfg, 0), training_fingerprint_payload(vcfg, 0)
    assert sorted(d.split(":")[0] for d in payload_differences(principal, replica)) == ["train.replica_seeds", "variant"]
    assert replica["train"]["replica_seeds"] == SEMENTES[1] and replica["fold_seed"] == 11
    outra = load_variant_config(_variante(tmp_path / "b", smoke_cfg_path, sementes=SEMENTES[2]))
    assert sorted(d.split(":")[0] for d in payload_differences(replica, training_fingerprint_payload(outra, 0))) == [
        "train.replica_seeds"]


@pytest.mark.parametrize("sementes, erro", [
    ([1, 2, 3, 4], "exatamente 5"),                               # tamanho errado
    ([1, 2, 3, 4, 4], "distintas"),                               # repetida
    ([1, 2, 3, 4, 11], "fold_seeds"),                             # igual a uma semente de fold
    ([1, 2, 3, 4, 2**32 - 1 - 149 * 1_000_003 + 1], "entre 1 e"),  # acima do limite
    ([0, 2, 3, 4, 5], "entre 1 e"),                               # abaixo do limite
    ([1, 2, 3, 4, 5.0], "só inteiros"),                           # não inteiro
    ([1, 2, 3, 4, True], "só inteiros"),                          # booleano
    ("12345", "exatamente 5"),                                    # não é lista
])
def test_recusas_da_chave_de_replica(smoke_cfg_path, tmp_path, sementes, erro):
    from irisauth.models.train import train_params_from_config, training_seed

    vcfg = load_config(_variante(tmp_path, smoke_cfg_path, sementes=sementes))
    with pytest.raises(ValueError, match=erro):
        train_params_from_config(vcfg)
    with pytest.raises(ValueError, match=erro):
        training_seed(vcfg, 0)


def test_replica_so_em_variante_e_limite_aceito(smoke_cfg_path, tmp_path):
    from irisauth.models.train import REPLICA_SEED_MAX, train_params_from_config

    assert REPLICA_SEED_MAX == 4_145_966_848
    sem_variante = load_config(smoke_cfg_path, overrides={"train": {"replica_seeds": SEMENTES[1]}})
    with pytest.raises(ValueError, match="variante"):
        train_params_from_config(sem_variante)
    no_limite = load_config(_variante(tmp_path, smoke_cfg_path, sementes=[1, 2, 3, 4, REPLICA_SEED_MAX]))
    assert train_params_from_config(no_limite).replica_seeds[-1] == REPLICA_SEED_MAX


# ----------------------------------------------------------------------------
# 5 e 6. As sementes chegam às três fontes; semente acima de 2**31 (CPU)
# ----------------------------------------------------------------------------

class Interrompido(RuntimeError):
    pass


def _espiar(monkeypatch, train) -> dict:
    """Registra a semente que chega ao Keras, à ordem dos lotes e ao aumento de dados."""
    vistos: dict = {"keras": [], "lotes": [], "aumento": []}
    tf_original, rng_original, default_original = train.configure_tensorflow, train.batch_rng, np.random.default_rng

    def tf_espiao(cfg=None, device=None, mixed_precision=None, seed=None):
        vistos["keras"].append(seed)
        return tf_original(cfg, device=device, mixed_precision=mixed_precision, seed=seed)

    def rng_espiao(seed, epoch, batch):
        vistos["aumento"].append(seed)
        return rng_original(seed, epoch, batch)

    def default_espiao(*args, **kwargs):
        if args and isinstance(args[0], list) and len(args[0]) == 2:      # [semente, época]: a ordem dos lotes
            vistos["lotes"].append(args[0][0])
        return default_original(*args, **kwargs)

    monkeypatch.setattr(train, "configure_tensorflow", tf_espiao)
    monkeypatch.setattr(train, "batch_rng", rng_espiao)
    monkeypatch.setattr(np.random, "default_rng", default_espiao)
    return vistos


def test_sementes_chegam_aos_tres_geradores_e_a_retomada_segue_a_regra(fresh_smoke_cfg, tmp_path, monkeypatch, caplog):
    from irisauth.models import train
    from irisauth.models.variants import load_variant_config

    cfg = fresh_smoke_cfg
    vistos = _espiar(monkeypatch, train)
    # (a) sem réplica: as três fontes recebem a semente do fold
    meta = train.train(cfg, 0, epochs=1, device="cpu")
    assert set(vistos["keras"]) == {11} and set(vistos["lotes"]) == {11} and set(vistos["aumento"]) == {11}
    assert "replica_seed" not in meta and "replica_seeds" not in meta["train"]
    assert [s["keras_seed"] for s in meta["segments"]] == [11]

    # (b) com réplica, fold 1 (semente acima de 2**31), interrompido depois da época 1 e retomado
    vcfg = load_variant_config(_variante(tmp_path, Path(cfg.config_path)))
    semente = SEMENTES[1][1]
    assert semente > 2**31
    for chave in vistos:
        vistos[chave].clear()
    original, chamadas = train._write_history, {"n": 0}

    def falha(path, rows):
        original(path, rows)
        chamadas["n"] += 1
        if chamadas["n"] == 1:
            raise Interrompido()

    monkeypatch.setattr(train, "_write_history", falha)
    with pytest.raises(Interrompido):
        train.train(vcfg, 1, epochs=2, device="cpu")
    monkeypatch.setattr(train, "_write_history", original)
    with caplog.at_level("INFO", logger="irisauth"):
        meta = train.train(vcfg, 1, epochs=2, device="cpu")
    assert vistos["keras"] == [semente, semente + 1_000_003]          # início e retomada na época 1
    assert set(vistos["lotes"]) == {semente} and set(vistos["aumento"]) == {semente}   # sem o acréscimo
    assert meta["replica_seed"] == semente and meta["replica_seeds"] == SEMENTES[1]
    assert meta["replica_scope"] == "inicialização, dropout, ruído, ordem dos lotes e aumento de dados"
    assert meta["fold_seed"] == 23 and meta["variant"] == "x01_r1"
    assert [s["keras_seed"] for s in meta["segments"]] == [semente, semente + 1_000_003]
    assert meta["resumed_at_epochs"] == [1] and list(meta["train"]["replica_seeds"]) == SEMENTES[1]
    gravado = json.loads((layout.e1_dir(vcfg, 1) / "model_meta.json").read_text(encoding="utf-8"))
    assert gravado["train"]["replica_seeds"] == SEMENTES[1] and gravado["replica_seed"] == semente
    assert gravado["fingerprint_payload"]["train"]["replica_seeds"] == SEMENTES[1]
    assert gravado["config"]["train"]["replica_seeds"] == SEMENTES[1] and gravado["device"]["seed"] == semente + 1_000_003
    assert f"réplica de treino: semente {semente} no lugar da semente do fold 23" in caplog.text
    assert layout.e1_dir(vcfg, 1) == Path(cfg.paths.artifacts) / "e1_variantes" / "x01_r1" / "fold1"

    # (c) o plano (--dry-run) mostra a linha da réplica e não grava nada
    plano = train.plan_training(vcfg, 0, epochs=1, device="cpu")
    assert plano["replica_seed"] == SEMENTES[1][0] and plano["fold_seed"] == 11 and plano["action"] == "fresh"
    linhas = train.format_plan(plano)
    assert any(l.startswith(f"réplica de treino: semente {SEMENTES[1][0]} no lugar da semente do fold 11") for l in linhas)
    assert not layout.e1_dir(vcfg, 0).exists()
    plano_principal = train.plan_training(cfg, 0, epochs=1, device="cpu")
    assert "replica_seed" not in plano_principal
    assert not any("réplica de treino" in l for l in train.format_plan(plano_principal))


def test_e1_run_no_perfil_paralelo_grava_fora_dos_resultados_do_perfil(fresh_smoke_cfg):
    """O caminho da avaliação das réplicas (``e1_run`` com o perfil paralelo), em CPU e com dados sintéticos."""
    from irisauth.config import configure_tensorflow
    from irisauth.experiments import common, e1_run
    from irisauth.experiments.e1_analysis import discover_variants
    from irisauth.models.variants import available_variants, load_variant_config

    try:
        configure_tensorflow(device="cpu")
    except RuntimeError:
        pass
    cfg = fresh_smoke_cfg
    pasta = Path(cfg.config_path).parent
    paralelo = pasta / "a1_tiny.yaml"
    paralelo.write_text(yaml.safe_dump({"_base_": Path(cfg.config_path).name,
                                        "paths": {"results": str(pasta / "results_a1")}}), encoding="utf-8")
    variante = pasta / "variants" / "a1_tiny" / "x01_r1.yaml"
    variante.parent.mkdir(parents=True)
    variante.write_text(yaml.safe_dump({"_base_": "../../a1_tiny.yaml", "variant": "x01_r1",
                                        "train": {"replica_seeds": SEMENTES[1]}}), encoding="utf-8")
    vcfg = load_variant_config(paralelo, "x01_r1")
    resumo = e1_run.run(vcfg, folds=[1], steps=["env", "train", "embed", "score_a", "metrics"], epochs=1, device="cpu")
    assert resumo["failed_folds"] == [], resumo["per_fold"]
    resultados = pasta / "results_a1" / "e1_variantes" / "x01_r1"
    assert (resultados / "VARIANTE.json").is_file() and (resultados / "PERFIL.json").is_file()
    assert (resultados / "fold1").is_dir() and common.e1_results_dir(vcfg) == resultados
    modelo = Path(cfg.paths.artifacts) / "e1_variantes" / "x01_r1" / "fold1"
    meta = json.loads((modelo / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["replica_seed"] == SEMENTES[1][1] and meta["segments"][0]["keras_seed"] == SEMENTES[1][1]
    escores, meta_s = common.load_scores(modelo / "scores_x01_r1_thousand_test_fold1.npz")
    assert meta_s["system"] == "x01_r1" and meta_s["model_sha256"] == meta["model_sha256"] and not np.isnan(escores).any()
    assert (modelo / "embeddings_thousand.npz").is_file() and (modelo / "scores_x01_r1_interval_all.npz").is_file()
    # nada apareceu nos resultados do perfil, e a análise do E1 do perfil não descobre a réplica
    assert not (Path(cfg.paths.results) / "e1_variantes").exists()
    assert "x01_r1" not in discover_variants(cfg) and "x01_r1" not in available_variants(cfg.config_path)
    assert set(available_variants(paralelo)) == {"x01_r1"}


def test_semente_acima_de_2_31_e_aceita_pelo_keras_em_cpu(smoke_cfg):
    """A maior semente possível de uma réplica com retomada: 3272482279 + 149 x 1000003."""
    from irisauth.config import configure_tensorflow
    from irisauth.models import train
    from irisauth.models.modelspec import model_spec_from_config

    try:
        configure_tensorflow(device="cpu")
    except RuntimeError:
        pass
    import keras

    semente = 3272482279 + 149 * 1_000_003
    assert 2**31 < semente <= 2**32 - 1
    keras.utils.set_random_seed(semente)
    spec = model_spec_from_config(smoke_cfg)
    params = train.train_params_from_config(smoke_cfg)
    construido = train.build_trainer(spec, params, num_classes=4)
    rng = np.random.default_rng(0)
    x = rng.random((4, spec.height, spec.width, 1), dtype=np.float32)
    y = np.arange(4, dtype=np.int32)
    perdas = construido.trainer.train_on_batch([x, y], construido.targets(y), return_dict=True)   # dropout e ruído ativos
    assert math.isfinite(float(perdas["loss"]))


# ----------------------------------------------------------------------------
# 7 e 8. Isolamento e arquivos de configuração
# ----------------------------------------------------------------------------

def test_perfil_completo_nao_descobre_as_replicas():
    """Os arquivos novos não mudam o que a análise do E1 descobre em configs/variants e em results/full."""
    from irisauth.experiments.e1_analysis import discover_variants
    from irisauth.models.variants import available_variants, check_variant_compatible, load_variant_config

    assert set(available_variants(CONFIGS / "full.yaml")) == VARIANTES_ANTIGAS
    assert set(available_variants(CONFIGS / "smoke.yaml")) == VARIANTES_ANTIGAS
    # As três variantes do bloco X03 (seg_recorte, seg_mascara e olho_inteiro_geo) ficam no mesmo perfil paralelo.
    x03 = {"seg_recorte", "seg_mascara", "olho_inteiro_geo"}
    assert set(available_variants(CONFIGS / "a1.yaml")) == {"x01_r1", "x01_r2"} | x03
    assert set(available_variants(CONFIGS / "a1_smoke.yaml")) == {"x01_r1"} | x03
    full = load_config(CONFIGS / "full.yaml")
    descobertas = discover_variants(full)
    assert not [nome for nome in descobertas if nome.startswith("x01_")]
    assert set(descobertas) >= VARIANTES_ANTIGAS
    if (Path(full.paths.results) / "e1_variantes").is_dir():
        assert set(descobertas) == VARIANTES_ANTIGAS                 # nem arquivo nem marcador novo em results/full
    assert not (Path(full.paths.results) / "e1_variantes" / "x01_r1").exists()
    assert not (Path(full.paths.results) / "e1_variantes" / "x01_r2").exists()

    a1 = load_config(CONFIGS / "a1.yaml")
    assert a1.profile == "full" and a1.variant is None
    assert Path(a1.paths.artifacts) == Path(full.paths.artifacts)
    assert Path(a1.paths.results) == REPO_ROOT / "results" / "a1" and Path(full.paths.results) == REPO_ROOT / "results" / "full"
    for chave in ("raw", "manifests", "splits", "pairs"):
        assert Path(a1.paths[chave]) == Path(full.paths[chave])
    for nome in ("x01_r1", "x01_r2"):
        vcfg = load_variant_config(CONFIGS / "a1.yaml", nome)
        check_variant_compatible(vcfg)
        assert layout.e1_results_dir(vcfg) == REPO_ROOT / "results" / "a1" / "e1_variantes" / nome
        assert layout.e1_dir(vcfg, 0) == Path(full.paths.artifacts) / "e1_variantes" / nome / "fold0"
        # os escores do sistema B são os do tratamento principal, só lidos
        assert layout.scores_path(vcfg, 0, "openiris", "thousand_test_fold0").parent == layout.e1_primary_dir(full, 0)
        with pytest.raises(FileNotFoundError):
            load_variant_config(CONFIGS / "full.yaml", nome)        # a réplica não existe sobre o perfil completo
    # o perfil paralelo é o perfil completo em tudo, menos na pasta de resultados
    a, b = a1.to_dict(stringify_paths=True), full.to_dict(stringify_paths=True)
    for d in (a, b):
        d.pop("config_path")
        d["paths"].pop("results")
    assert a == b


def test_marcador_de_replica_no_lugar_errado_e_recusado(profile, tmp_path):
    """Um VARIANTE.json de réplica dentro dos resultados do perfil não entra em nenhuma tabela do E1."""
    from irisauth.experiments.e1_analysis import discover_variants

    cfg = make_cfg(profile, tmp_path)
    a1 = tmp_path / "a1.yaml"
    a1.write_text(yaml.safe_dump({"_base_": "e1.yaml", "paths": {"results": str(tmp_path / "results_a1")}}), encoding="utf-8")
    variante = tmp_path / "variants" / "a1" / "x01_r1.yaml"
    variante.parent.mkdir(parents=True)
    variante.write_text(yaml.safe_dump({"_base_": "../../a1.yaml", "variant": "x01_r1",
                                        "train": {"replica_seeds": SEMENTES[1][:3]}}), encoding="utf-8")
    assert "x01_r1" not in discover_variants(cfg)                    # sem marcador, nem aparece
    marcador = Path(cfg.paths.results) / "e1_variantes" / "x01_r1" / "VARIANTE.json"
    marcador.parent.mkdir(parents=True)
    marcador.write_text(json.dumps({"variant": "x01_r1", "variant_config": str(variante)}), encoding="utf-8")
    entrada = discover_variants(cfg)["x01_r1"]
    assert entrada["cfg"] is None and "outro perfil ou outros diretórios" in entrada["error"]


def test_variante_de_fumaca_espelha_a_do_perfil_completo():
    from irisauth.models.train import training_seed
    from irisauth.models.variants import load_variant_config

    def secoes(caminho: Path) -> dict:
        dados = yaml.safe_load(caminho.read_text(encoding="utf-8"))
        return {k: v for k, v in dados.items() if k != "_base_"}

    assert secoes(CONFIGS / "variants" / "a1_smoke" / "x01_r1.yaml") == secoes(CONFIGS / "variants" / "a1" / "x01_r1.yaml")
    fumaca = load_config(CONFIGS / "a1_smoke.yaml")
    base_fumaca = load_config(CONFIGS / "smoke.yaml")
    assert fumaca.profile == "smoke" and Path(fumaca.paths.results) == Path(base_fumaca.paths.results) / "a1"
    assert Path(fumaca.paths.artifacts) == Path(base_fumaca.paths.artifacts)
    vcfg = load_variant_config(CONFIGS / "a1_smoke.yaml", "x01_r1")
    assert [training_seed(vcfg, k) for k in layout.folds(vcfg)] == SEMENTES[1][:2]
    assert layout.e1_results_dir(vcfg) == Path(base_fumaca.paths.results) / "a1" / "e1_variantes" / "x01_r1"


def test_parametros_do_bloco_e_hash_da_especificacao():
    import hashlib

    from irisauth.experiments.a1 import base, x01_replicas as x01

    params = _parametros()
    assert params["especificacao"] == "docs/registros/extensao_a1_20261120/X01_replicas_de_treino.md"
    assert x01.variantes_do_bloco(params) == {1: "x01_r1", 2: "x01_r2"}
    assert base.ROTULO == "EXTENSÃO, post hoc" and base.PLANO.endswith("extensao_a1_20261120/PLANO.md")
    assert set(params["variantes_antigas"]) == VARIANTES_ANTIGAS and len(params["arquivos_do_treino"]) == 15
    if ESPECIFICACAO.is_file():
        assert hashlib.sha256(ESPECIFICACAO.read_bytes()).hexdigest() == params["especificacao_sha256"]
        assert base.conferir_especificacao(load_config(CONFIGS / "a1.yaml"), params) == params["especificacao_sha256"]


# ----------------------------------------------------------------------------
# 9. Análise: funções puras
# ----------------------------------------------------------------------------

def test_desvio_combinado_contra_numpy_var_com_folds_de_tamanhos_diferentes():
    from irisauth.experiments.a1 import x01_replicas as x01

    x = {0: {0: 0.0188, 1: 0.0201, 2: 0.0195}, 1: {0: 0.0200, 1: 0.0192}, 2: {0: 0.0196},
         3: {0: 0.0207, 1: 0.0221, 2: 0.0203}}
    d = x01.dispersao_entre_treinos(x)
    variancias = {k: float(np.var(list(v.values()), ddof=1)) for k, v in x.items() if len(v) >= 2}
    nu = sum(len(v) - 1 for v in x.values())
    assert d["graus_de_liberdade"] == nu == 5
    esperado = math.sqrt(sum((len(x[k]) - 1) * variancias[k] for k in variancias) / nu)
    assert d["desvio_combinado"] == pytest.approx(esperado, rel=1e-12)
    assert d["por_fold"][1]["desvio"] == pytest.approx(math.sqrt(variancias[1]), rel=1e-12)
    assert math.isnan(d["por_fold"][2]["desvio"]) and d["por_fold"][2]["posto_do_principal"] is None
    assert d["desvio_min_fold"] == pytest.approx(min(math.sqrt(v) for v in variancias.values()), rel=1e-12)
    # posto do principal: 1 = menor valor; empate não conta como menor nem como maior
    assert [d["por_fold"][k]["posto_do_principal"] for k in (0, 1, 3)] == [1, 2, 2]
    assert d["n_folds_principal_menor"] == 1 and d["n_folds_principal_maior"] == 1 and d["n_folds_com_replica"] == 3
    empate = x01.dispersao_entre_treinos({0: {0: 0.02, 1: 0.02}})
    assert empate["n_folds_principal_menor"] == 0 and empate["n_folds_principal_maior"] == 0
    assert empate["desvio_combinado"] == 0.0
    # componente entre folds: raiz(max(0, s_M² − s_w² · média de 1/n_k))
    medias = [float(np.mean(list(v.values()))) for v in x.values()]
    s_m = float(np.std(medias, ddof=1))
    inv = float(np.mean([1 / len(v) for v in x.values()]))
    assert d["componente_entre_folds"] == pytest.approx(math.sqrt(max(0.0, s_m**2 - esperado**2 * inv)), rel=1e-12)
    # linha "só réplicas": só as execuções 1 e 2
    so = x01.dispersao_entre_treinos(x, (1, 2))
    assert so["graus_de_liberdade"] == 2 and so["n_folds_com_replica"] == 0
    assert so["desvio_combinado"] == pytest.approx(math.sqrt(
        (np.var([0.0201, 0.0195], ddof=1) + np.var([0.0221, 0.0203], ddof=1)) / 2), rel=1e-12)
    vazio = x01.dispersao_entre_treinos({0: {0: 0.02}})
    assert vazio["graus_de_liberdade"] == 0 and math.isnan(vazio["desvio_combinado"])


def test_faixa_parcela_amostral_e_componente_descontada():
    from irisauth.experiments.a1 import x01_replicas as x01

    assert [round(f, 3) for f in x01.fatores_da_faixa(5)] == [0.624, 2.453]        # valores da especificação
    assert [round(f, 3) for f in x01.fatores_da_faixa(10)] == [0.699, 1.755]
    assert all(math.isnan(f) for f in x01.fatores_da_faixa(0))
    # um par por fold (n_k = 2): u_k = EP²/2; três execuções: média dos três pares, peso n_k − 1 = 2
    ep = {0: {(0, 1): 0.002}, 1: {(0, 1): 0.003, (0, 2): 0.004, (1, 2): 0.001}, 2: {}}
    u0, u1 = 0.002**2 / 2, np.mean([0.003**2, 0.004**2, 0.001**2]) / 2
    assert x01.parcela_amostral(ep) == pytest.approx(math.sqrt((1 * u0 + 2 * u1) / 3), rel=1e-12)
    assert math.isnan(x01.parcela_amostral({0: {}}))
    with pytest.raises(RuntimeError, match="faltam pares"):
        x01.parcela_amostral({0: {(0, 1): 0.001, (0, 2): 0.001}})
    assert x01.componente_descontada(0.005, 0.003) == pytest.approx(0.004, rel=1e-12)
    assert x01.componente_descontada(0.002, 0.003) == 0.0                          # pode dar zero
    assert x01.faixa_da_razao(0.49, [0.5, 1.0]) == "razão < 0.5"
    assert x01.faixa_da_razao(0.5, [0.5, 1.0]) == x01.faixa_da_razao(1.0, [0.5, 1.0]) == "0.5 <= razão <= 1"
    assert x01.faixa_da_razao(1.0000001, [0.5, 1.0]) == "razão > 1"


def test_intervalo_somado_contra_valores_calculados_a_mao():
    from scipy.stats import t as t_student

    from irisauth.experiments.a1 import x01_replicas as x01

    e0, ep0, s_t, nu, n_f = 0.0125, 0.001, 0.002, 10, 5
    s = x01.intervalo_somado(e0, ep0, s_t, nu, n_f)
    variancia = 1e-6 + 4e-6 / 5                                   # EP₀² + s_T²/n_F = 1,8e-6
    nu_ef = 10 * (variancia / (4e-6 / 5)) ** 2                    # 10 x 2,25² = 50,625
    assert nu_ef == pytest.approx(50.625, rel=1e-12)
    q = float(t_student.ppf(0.975, nu_ef))
    assert s["erro_padrao_somado"] == pytest.approx(math.sqrt(variancia), rel=1e-12)
    assert s["graus_de_liberdade_efetivos"] == pytest.approx(nu_ef, rel=1e-12) and s["quantil"] == pytest.approx(q)
    assert s["ic_baixo_somado"] == pytest.approx(e0 - q * math.sqrt(variancia), rel=1e-12)
    assert s["ic_alto_somado"] == pytest.approx(e0 + q * math.sqrt(variancia), rel=1e-12)
    assert s["ic_baixo_normal"] == pytest.approx(e0 - 1.959963984540054 * ep0, rel=1e-12)
    assert s["fator_de_alargamento"] == pytest.approx(q * math.sqrt(variancia) / (1.959963984540054 * ep0), rel=1e-12)
    # num fold isolado (n_F = 1) a parcela de treino entra inteira
    assert x01.intervalo_somado(e0, ep0, s_t, nu, 1)["erro_padrao_somado"] == pytest.approx(math.sqrt(5e-6), rel=1e-12)
    # s_T = 0: quantil normal e fator 1
    zero = x01.intervalo_somado(e0, ep0, 0.0, nu, n_f)
    assert zero["quantil"] == 1.959963984540054 and zero["fator_de_alargamento"] == pytest.approx(1.0)
    assert zero["ic_baixo_somado"] == zero["ic_baixo_normal"] and math.isinf(zero["graus_de_liberdade_efetivos"])
    # acima de 10⁶ graus de liberdade efetivos: quantil normal
    assert x01.intervalo_somado(e0, 1.0, 1e-4, 10, 5)["quantil"] == 1.959963984540054
    # sem réplica: sem intervalo somado
    sem = x01.intervalo_somado(e0, ep0, float("nan"), 0, n_f)
    assert math.isnan(sem["ic_baixo_somado"]) and sem["ic_alto_normal"] == pytest.approx(e0 + 1.959963984540054 * ep0)


def test_marcas_de_posicao_nos_casos_de_fronteira():
    from irisauth.experiments.a1 import x01_replicas as x01

    delta = 0.01
    assert x01.posicao(0.0104, 0.0147, delta) == "acima" and x01.posicao(0.0104, 0.0147, 0.0) == "acima"
    assert x01.posicao(-0.13, -0.10, delta) == "abaixo" and x01.posicao(-0.13, -0.10, 0.0) == "abaixo"
    assert x01.posicao(delta, 0.02, delta) == "contém"            # limite inferior igual a δ: contém
    assert x01.posicao(0.0, delta, delta) == "contém"             # limite superior igual a δ: contém (desigualdade estrita)
    assert x01.posicao(-0.01, 0.0, 0.0) == "contém" and x01.posicao(0.0, 0.01, 0.0) == "contém"
    assert x01.posicao(float("nan"), 0.01, 0.0) == "indefinida"


def test_combinacoes_agregacao_e_diferenca():
    from irisauth.experiments.a1 import x01_replicas as x01
    from irisauth.metrics.bootstrap import Estimate

    rng = np.random.default_rng(3)

    def est(centro: float) -> Estimate:
        return Estimate.from_samples("eer", centro, centro + rng.normal(0.0, 0.001, 200), 0.95)

    d = {k: {r: est(0.012 + 0.001 * r - 0.0005 * k) for r in (0, 1, 2)} for k in range(5)}
    comb = x01.combinacoes_de_treinos(d, 0.95, 0.01)
    assert len(comb) == 243 and len({c["combinacao"] for c in comb}) == 243
    assert all(len(c["combinacao"]) == 5 for c in comb) and comb[0]["combinacao"] == "00000"
    registrado = x01.agregar([d[k][0] for k in range(5)], 0.95)
    assert comb[0]["diferenca"] == registrado.estimate and comb[0]["ic_baixo"] == registrado.ci_low
    assert registrado.estimate == pytest.approx(np.mean([d[k][0].estimate for k in range(5)]), rel=1e-12)
    np.testing.assert_allclose(registrado.samples, np.mean([d[k][0].samples for k in range(5)], axis=0), rtol=1e-12)
    escolhida = next(c for c in comb if c["combinacao"] == "20110")
    manual = x01.agregar([d[0][2], d[1][0], d[2][1], d[3][1], d[4][0]], 0.95)
    assert escolhida["diferenca"] == manual.estimate and escolhida["ic_alto"] == manual.ci_high
    assert escolhida["posicao_delta"] == x01.posicao(manual.ci_low, manual.ci_high, 0.01)
    # duas execuções em todos os folds: 32; folds com números diferentes de execuções
    assert len(x01.combinacoes_de_treinos({k: {r: d[k][r] for r in (0, 1)} for k in range(5)}, 0.95, 0.01)) == 32
    assert len(x01.combinacoes_de_treinos({0: d[0], 1: {0: d[1][0]}, 2: {0: d[2][0], 2: d[2][2]}}, 0.95, 0.01)) == 6
    dif = x01.diferenca(d[0][1], d[0][0], 0.95)
    assert dif.estimate == d[0][1].estimate - d[0][0].estimate
    np.testing.assert_array_equal(dif.samples, d[0][1].samples - d[0][0].samples)


def test_treino_concluido_criterios_e_suspensao():
    from irisauth.experiments.a1 import x01_replicas as x01

    prazo = x01.instante("2026-11-30T23:59:59-0300")
    ok = {"stop_reason": "early_stopping", "epochs_max": 100, "finished_at": "2026-11-22T04:00:00-0300"}
    assert x01.situacao_do_treino(ok, prazo, 150) == (True, "")
    assert x01.situacao_do_treino(None, prazo, 150)[0] is False
    no_limite = dict(ok, stop_reason="max_epochs")
    concluido, motivo = x01.situacao_do_treino(no_limite, prazo, 150)
    assert not concluido and "extensão da regra P4" in motivo                # limite de 100 sem extensão: não entra
    assert x01.situacao_do_treino(dict(no_limite, epochs_max=150), prazo, 150)[0]      # depois da extensão: entra
    tarde = dict(ok, finished_at="2026-12-01T00:00:00-0300")
    assert not x01.situacao_do_treino(tarde, prazo, 150)[0]
    assert x01.situacao_do_treino(dict(ok, finished_at="2026-11-30T23:59:59-0300"), prazo, 150)[0]
    assert x01.situacao_do_treino(dict(ok, finished_at="2026-12-01T02:30:00+0000"), prazo, 150)[0]   # 23h30 em UTC−3
    assert x01.situacao_do_treino(no_limite, prazo, 150, sintetico=True)[0]  # fumaça: sem regra P4 nem prazo
    assert not x01.situacao_do_treino(dict(ok, stop_reason="outro"), prazo, 150)[0]

    def linha(epoca: int, perda: float, acc: float, val: float) -> dict:
        return {"epoch": str(epoca), "loss_no_margin": str(perda), "train_acc_no_margin": str(acc), "val_eer": str(val)}

    bom = [linha(e, 6.0 / e, min(0.99, 0.05 * e), 0.2 / e) for e in range(1, 21)]
    assert x01.criterios_de_convergencia(bom) == {"g1": "passa", "g2": "passa", "g3": "passa"}
    ruim = [linha(e, 7.5, 0.001, 0.4) for e in range(1, 21)]
    assert x01.criterios_de_convergencia(ruim) == {"g1": "FALHA", "g2": "FALHA", "g3": "FALHA"}
    curto = x01.criterios_de_convergencia(bom[:7])
    assert curto["g1"] == "passa" and curto["g2"] == curto["g3"] == "não lido (7 épocas)"
    # G3 (b): a menor val_eer das épocas 1 a 20 é >= R0
    sem_queda = [linha(e, 6.0 / e, min(0.99, 0.05 * e), 0.30) for e in range(1, 21)]
    assert x01.criterios_de_convergencia(sem_queda)["g3"] == "FALHA"

    energia = [
        "2026-11-22 01:10:00 -0300 Sleep               	Entering Sleep state due to 'Maintenance Sleep'",
        "2026-11-22 01:40:00 -0300 DarkWake            	DarkWake from Deep Idle",
        "2026-11-22 09:00:00 -0300 Wake                	Wake from Deep Idle",
        "2026-11-22 02:00:00 -0300 Assertions          	PID 1 Created",
        "linha sem data",
    ]
    inicio, fim = x01.instante("2026-11-22T01:00:00-0300"), x01.instante("2026-11-22T03:00:00-0300")
    assert x01.suspensoes_no_intervalo(energia, inicio, fim) == 2
    assert x01.suspensoes_no_intervalo(energia, x01.instante("2026-11-22T02:00:00-0300"), fim) == 0


def test_linha_de_base_lista_compara_e_recusa_regravar(profile, tmp_path, capsys):
    from irisauth.experiments.a1 import x01_replicas as x01
    from irisauth.experiments.a1.base import ErroExtensao

    cfg = _perfil_paralelo(make_cfg(profile, tmp_path))
    base_cfg = x01.perfil_de_base(cfg)
    assert Path(base_cfg.config_path).name == "e1.yaml"
    params = _parametros()
    for pasta, nome in ((Path(base_cfg.paths.results) / "e1", "a.csv"), (Path(base_cfg.paths.results) / "e2", "b.csv"),
                        (Path(base_cfg.paths.artifacts) / "e1" / "fold0", "m.json"),
                        (Path(base_cfg.paths.artifacts) / "e1_variantes" / "resnet50" / "fold0", "s.npz"),
                        (Path(base_cfg.paths.artifacts) / "e1_variantes" / "x01_r1" / "fold0", "fora.npz")):
        pasta.mkdir(parents=True, exist_ok=True)
        (pasta / nome).write_text(nome, encoding="utf-8")
    (Path(base_cfg.paths.results) / "e1" / ".DS_Store").write_text("x", encoding="utf-8")
    linhas = x01.listar_linha_de_base(base_cfg, params)
    nomes = [Path(caminho).name for _, caminho in linhas]
    assert sorted(nomes) == ["a.csv", "b.csv", "m.json", "s.npz"]            # as pastas das réplicas ficam de fora
    assert [c for _, c in linhas] == sorted(c for _, c in linhas)
    destino = x01.gravar_linha_de_base(cfg, params, rascunho=tmp_path / "rascunho")
    assert destino == tmp_path / "rascunho" / "x01_replicas" / "linha_de_base_sha256.txt"
    assert "4 arquivos listados" in capsys.readouterr().out
    texto = destino.read_text(encoding="utf-8").splitlines()
    assert len(texto) == 4 and all(re.fullmatch(r"[0-9a-f]{64}  \S.*", l) for l in texto)
    gravada = x01.ler_linha_de_base(destino)
    atual = {c: s for s, c in linhas}
    assert x01.diferencas_da_linha_de_base(gravada, atual) == {"novos": [], "ausentes": [], "diferentes": []}
    (Path(base_cfg.paths.results) / "e1" / "a.csv").write_text("mudou", encoding="utf-8")
    (Path(base_cfg.paths.results) / "e1" / "novo.csv").write_text("novo", encoding="utf-8")
    (Path(base_cfg.paths.results) / "e2" / "b.csv").unlink()
    difs = x01.diferencas_da_linha_de_base(gravada, {c: s for s, c in x01.listar_linha_de_base(base_cfg, params)})
    assert [len(difs[k]) for k in ("novos", "ausentes", "diferentes")] == [1, 1, 1]
    with pytest.raises(ErroExtensao, match="já existe"):
        x01.gravar_linha_de_base(cfg, params, rascunho=tmp_path / "rascunho")
    x01.gravar_linha_de_base(cfg, params, rascunho=tmp_path / "rascunho", refeita=True)
    assert len(list(destino.parent.glob("linha_de_base_sha256*.txt"))) == 2   # a anterior é guardada, não apagada


# ----------------------------------------------------------------------------
# 9. Análise de ponta a ponta com dados fabricados (três execuções por fold)
# ----------------------------------------------------------------------------

def _perfil_paralelo(cfg):
    """``a1.yaml`` ao lado da configuração do teste: mesma coisa, com outra pasta de resultados."""
    pasta = Path(cfg.config_path).parent
    caminho = pasta / "a1.yaml"
    caminho.write_text(yaml.safe_dump({"_base_": Path(cfg.config_path).name,
                                       "paths": {"results": str(pasta / "results_a1")}}), encoding="utf-8")
    params = {"x01_replicas": _parametros()}
    (pasta / "extensao_a1.yaml").write_text(yaml.safe_dump(params, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return load_config(caminho)


def _atualizar_meta(cfg_r, fold: int, **campos) -> dict:
    caminho = layout.e1_dir(cfg_r, fold) / "model_meta.json"
    meta = json.loads(caminho.read_text(encoding="utf-8"))
    meta.update(campos)
    caminho.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _eer_de_validacao(cfg_r, fold: int) -> float:
    from irisauth.metrics import biometric
    from irisauth.models.scoring import cosine_pair_scores

    with np.load(layout.embeddings_path(cfg_r, fold, "thousand"), allow_pickle=False) as dados:
        ids, emb = [str(i) for i in dados["image_ids"]], np.asarray(dados["embeddings"], dtype=np.float32)
    pares = layout.load_pairs(cfg_r, layout.thousand_pairset_name("val", fold))
    gen, imp = biometric.split_scores(cosine_pair_scores(emb, ids, pares), pares.label)
    return float(biometric.eer(gen, imp, "reject"))


def montar_cenario(profile, tmp_path, faltam=((2, 2),), copiar=()):
    """E1 fabricado (3 folds) mais as réplicas ``x01_r1`` e ``x01_r2`` sobre um perfil paralelo.

    ``faltam``: pares (execução, fold) sem treino. ``copiar``: pares cujo vetor de escores do Thousand é o do
    principal (para o controle N4 falhar).
    """
    from irisauth.models.variants import load_variant_config

    base_cfg = build_e1(profile, tmp_path / "base", a_dprime=3.0, b_dprime=2.5, b_fail_fraction=0.15, latency=False)
    cfg = _perfil_paralelo(base_cfg)
    limiares = {"eer": 0.15, "fmr_0.01": 0.23, "fmr_0.001": 0.31}
    comuns = {"libraries": {"python": "3.11.0", "platform": "macOS-teste"}, "resumed_at_epochs": [], "extensions": []}
    for k in FOLDS:
        _atualizar_meta(cfg, k, thresholds=limiares, finished_at="2026-11-12T15:00:00-0300", best_epoch=70 + k,
                        segments=[{"start_epoch": 0, "keras_seed": layout.fold_seed(cfg, k), "code_id": None,
                                   "started_at": "2026-11-12T10:00:00-0300"}], **comuns)
    rng = np.random.default_rng(404)
    for r in (1, 2):
        nome = f"x01_r{r}"
        arquivo = Path(cfg.config_path).parent / "variants" / "a1" / f"{nome}.yaml"
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        arquivo.write_text(yaml.safe_dump({"_base_": "../../a1.yaml", "variant": nome,
                                           "train": {"replica_seeds": SEMENTES[r][:len(FOLDS)]}}), encoding="utf-8")
        vcfg = load_variant_config(cfg.config_path, nome)
        for k in FOLDS:
            if (r, k) in faltam:
                continue
            semente = SEMENTES[r][k]
            write_model(vcfg, k, stop_reason="early_stopping", variant=nome, replica_seed=semente, best_epoch=60 + 7 * r + k,
                        thresholds={c: v + 0.01 * r for c, v in limiares.items()}, finished_at="2026-11-22T05:00:00-0300",
                        segments=[{"start_epoch": 0, "keras_seed": semente, "code_id": None,
                                   "started_at": "2026-11-22T01:00:00-0300"}], **comuns)
            sha = layout.file_sha256(layout.e1_dir(vcfg, k) / "model.keras")
            for pairset in (layout.thousand_pairset_name("test", k), "interval_all", "lamp_all"):
                pares = layout.load_pairs(cfg, pairset)
                escores = simulate(pares, 3.0 - (0.0 if pairset.startswith("thousand") else 1.2), rng)
                if (r, k) in copiar and pairset.startswith("thousand"):
                    with np.load(layout.scores_path(cfg, k, "cnn", pairset), allow_pickle=False) as dados:
                        escores = np.asarray(dados["score"])
                write_scores(vcfg, k, nome, pares, escores, model_sha256=sha, template_bytes=512)
            write_embeddings(vcfg, k, noise=0.6, seed=10 * r + k)
            _atualizar_meta(vcfg, k, val_eer=_eer_de_validacao(vcfg, k))
    return cfg


@pytest.fixture(scope="module")
def etapa2(profile, tmp_path_factory):
    """Etapa 2 em rascunho sobre o cenário fabricado: a réplica 2 não tem o fold 2."""
    from irisauth.experiments.a1 import x01_replicas as x01

    tmp = tmp_path_factory.mktemp("x01_etapa2")
    cfg = montar_cenario(profile, tmp)
    resultado = x01.executar_etapa(cfg, _parametros(), 2, rascunho=tmp / "rascunho")
    return cfg, resultado, tmp / "rascunho" / "x01_replicas" / "etapa2"


def test_etapa2_saidas_e_colunas(etapa2):
    from irisauth.experiments.a1 import x01_replicas as x01

    cfg, resultado, pasta = etapa2
    for nome, colunas in x01.COLUNAS.items():
        linhas = _ler_csv(pasta / nome)
        assert linhas, nome
        assert list(linhas[0]) == [*colunas, "rotulo"], nome
        assert all(l["rotulo"].startswith("EXTENSÃO, post hoc") for l in linhas), nome
    for nome in ("resumo.json", "relatorio.md", "PROCEDENCIA.json", "fig_eer_por_treino.png",
                 "fig_a_menos_b_combinacoes.png", "dados/bootstrap_fold0.npz", "dados/bootstrap_fold2.npz"):
        assert (pasta / nome).is_file(), nome
    procedencia = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert procedencia["concluida"] is True and procedencia["oficial"] is False
    assert procedencia["rotulo"].startswith("EXTENSÃO, post hoc; RASCUNHO")
    assert procedencia["resultado_experimental"] is False
    nomes = [c["nome"] for c in procedencia["controles"]]
    assert all(c["ok"] for c in procedencia["controles"])
    for prefixo in ("N0:", "N2:", "N4:", "N7:", "N8:"):
        assert any(n.startswith(prefixo) for n in nomes), prefixo
    assert any(c.get("nao_se_aplica") and c["nome"] == "N5 e N6" for c in procedencia["controles"])
    assert any(c.get("nao_se_aplica") and c["nome"] == "N1 e N9" for c in procedencia["controles"])
    assert any(e.endswith("scores_x01_r1_thousand_test_fold0.npz") for e in procedencia["entradas"])
    # nada foi gravado nos resultados nem nos artefatos do perfil
    assert not (Path(cfg.paths.results) / "x01_replicas").exists()
    assert not (Path(cfg.paths.results) / "e1_variantes" / "LEIA-ME_x01.txt").exists()
    with np.load(pasta / "dados" / "bootstrap_fold0.npz", allow_pickle=False) as dados:
        meta = json.loads(str(dados["meta"]))
        assert meta["execucoes"] == [0, 1, 2] and dados["a__thousand__r1__eer"].shape == (120,)
        np.testing.assert_array_equal(dados["d__thousand__omit__r2"],
                                      dados["a__thousand__r2__eer"] - dados["b__thousand__omit__eer"])
        assert "d__interval__reject__r0" in dados.files and "d__interval__comum__r0" not in dados.files
    relatorio = (pasta / "relatorio.md").read_text(encoding="utf-8")
    assert relatorio.startswith("# X01: variação entre treinos do sistema A, etapa 2 [EXTENSÃO, post hoc; RASCUNHO")
    assert "plano de análise fixado em cópia local com hash antes dos escores novos, sem registro externo" in relatorio
    assert "DADOS SINTÉTICOS" in relatorio
    # vocabulário reservado: nenhuma destas palavras descreve semente, treino ou conjunto
    assert not re.search(r"\bconfirma\b|\brobust|\bestável\b|se sustenta|\bsorte\b|\bazar\b|pré-registrad|\bH0\b|"
                         r"não inferior|demonstrad|\bsuperior a\b", relatorio)


def test_etapa2_desvio_combinado_e_execucoes_por_fold(etapa2):
    from irisauth.experiments.a1 import x01_replicas as x01

    _, resultado, pasta = etapa2
    assert resultado["concluidas"] == {0: [0, 1, 2], 1: [0, 1, 2], 2: [0, 1]}
    assert resultado["incompletos"] == {2: [2]}
    metricas = _ler_csv(pasta / "metricas_por_modelo.csv")
    assert len(metricas) == 3 * 8 * 4                              # 3 bases x 8 modelos x 4 métricas
    eer = {(int(l["fold"]), int(l["execucao"])): float(l["valor"]) for l in metricas
           if l["base"] == "thousand" and l["metrica"] == "eer"}
    variancias = {k: float(np.var([v for (f, _), v in eer.items() if f == k], ddof=1)) for k in FOLDS}
    esperado = math.sqrt((2 * variancias[0] + 2 * variancias[1] + 1 * variancias[2]) / 5)
    resumo = {(l["base"], l["metrica"], l["conjunto"]): l for l in _ler_csv(pasta / "dispersao_resumo.csv")}
    linha = resumo[("thousand", "eer", "todas")]
    assert int(linha["graus_de_liberdade"]) == 5
    assert float(linha["desvio_combinado"]) == pytest.approx(esperado, rel=1e-12)
    assert [round(float(linha[c]), 3) for c in ("fator_baixo", "fator_alto")] == [0.624, 2.453]
    so = resumo[("thousand", "eer", "so_replicas")]
    assert int(so["graus_de_liberdade"]) == 2 and so["n_folds_principal_menor"] == ""
    esperado_so = math.sqrt(sum(np.var([eer[(k, 1)], eer[(k, 2)]], ddof=1) for k in (0, 1)) / 2)
    assert float(so["desvio_combinado"]) == pytest.approx(esperado_so, rel=1e-12)
    # a parcela amostral sai do erro padrão do bootstrap da diferença entre dois treinos
    dif = {(l["escopo"], l["comparacao"]): float(l["erro_padrao"]) for l in _ler_csv(pasta / "replica_menos_principal.csv")
           if l["base"] == "thousand" and l["metrica"] == "eer"}
    u = {k: np.mean([dif[(f"fold{k}", c)] ** 2 / 2 for c in ("r1_menos_r0", "r2_menos_r0", "r2_menos_r1")
                     if (f"fold{k}", c) in dif]) for k in FOLDS}
    s_am = math.sqrt((2 * u[0] + 2 * u[1] + 1 * u[2]) / 5)
    assert float(linha["parcela_amostral"]) == pytest.approx(s_am, rel=1e-12)
    assert float(linha["componente_de_treino_descontada"]) == pytest.approx(
        math.sqrt(max(0.0, esperado**2 - s_am**2)), rel=1e-9, abs=1e-15)
    # desvio entre folds só para execução completa; a razão usa o erro padrão médio do principal
    assert linha["desvio_entre_folds_r1"] != "" and linha["desvio_entre_folds_r2"] == ""
    ep = np.mean([float(l["erro_padrao"]) for l in metricas
                  if l["base"] == "thousand" and l["metrica"] == "eer" and l["execucao"] == "0"])
    assert float(linha["razao"]) == pytest.approx(esperado / ep, rel=1e-12)
    assert linha["faixa"] == x01.faixa_da_razao(esperado / ep, [0.5, 1.0])
    por_fold = {(l["base"], l["metrica"], l["fold"]): l for l in _ler_csv(pasta / "dispersao_por_fold.csv")}
    assert por_fold[("thousand", "eer", "2")]["n_execucoes"] == "2" and por_fold[("thousand", "eer", "2")]["valor_r2"] == ""
    regua = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))["regua"]["thousand"]["eer"]
    assert regua["graus_de_liberdade"] == 5 and regua["etapa"] == 2
    assert regua["desvio_combinado"] == pytest.approx(esperado, rel=1e-12)


def test_etapa2_a_menos_b_conjuntos_combinacoes_e_intervalo_somado(etapa2):
    from irisauth.experiments.a1 import x01_replicas as x01
    from irisauth.metrics.bootstrap import paired_bootstrap

    cfg, resultado, pasta = etapa2
    conj = _ler_csv(pasta / "a_menos_b_por_conjunto.csv")
    agregados = {(l["base"], l["leitura"], l["conjunto"]): l for l in conj if l["escopo"] == "agregado"}
    # conjunto incompleto (réplica 2 sem o fold 2) não é calculado; os folds dela entram por fold
    assert ("thousand", "reject", "r2") not in agregados and ("thousand", "reject", "r1") in agregados
    assert any(l["conjunto"] == "r2" and l["escopo"] == "fold1" for l in conj)
    assert {l["leitura"] for l in conj if l["base"] == "interval"} == {"reject"}
    # r = 0, reject, fold 0: é a chamada da análise registrada
    pares = layout.load_pairs(cfg, "thousand_test_fold0")
    from irisauth.experiments import common

    s_a, _ = common.load_scores(layout.scores_path(cfg, 0, "cnn", "thousand_test_fold0"))
    s_b, _ = common.load_scores(layout.scores_path(cfg, 0, "openiris", "thousand_test_fold0"))
    sementes = x01.sementes_do_bootstrap(cfg)
    direto = paired_bootstrap(s_a, s_b, pares.label, pares.subj_a, pares.subj_b, metrics=("eer",), n_boot=120,
                              seed=sementes["fold"][0], ci_level=0.95, nan_policy="reject", n_subjects=len(pares.subjects))
    linha = next(l for l in conj if (l["base"], l["leitura"], l["escopo"], l["conjunto"]) == ("thousand", "reject", "fold0", "r0"))
    assert float(linha["diferenca"]) == direto.diff["eer"].estimate and float(linha["ic_alto"]) == direto.diff["eer"].ci_high
    # com pares sem escore em B, as três leituras dão números diferentes e contagens de pares coerentes
    tres = {l: next(x for x in conj if (x["base"], x["leitura"], x["escopo"], x["conjunto"]) == ("thousand", l, "fold0", "r1"))
            for l in ("reject", "omit", "comum")}
    assert len({tres[l]["diferenca"] for l in tres}) == 3
    assert int(tres["reject"]["n_genuinos_usados"]) == pares.n_genuine
    assert int(tres["omit"]["n_genuinos_usados"]) == int(tres["comum"]["n_genuinos_usados"]) < pares.n_genuine
    assert tres["omit"]["eer_a"] == tres["reject"]["eer_a"] and tres["omit"]["eer_b"] == tres["comum"]["eer_b"]
    # combinações: 3 x 3 x 2 = 18 por leitura; a combinação 000 é o conjunto dos principais
    comb = _ler_csv(pasta / "a_menos_b_combinacoes.csv")
    assert {l["leitura"] for l in comb} == {"reject", "omit", "comum"} and len(comb) == 3 * 18
    zero = next(l for l in comb if l["leitura"] == "comum" and l["combinacao"] == "000")
    assert zero["diferenca"] == agregados[("thousand", "comum", "r0")]["diferenca"]
    assert zero["ic_baixo"] == agregados[("thousand", "comum", "r0")]["ic_baixo"]
    resumo = {l["leitura"]: l for l in _ler_csv(pasta / "a_menos_b_combinacoes_resumo.csv")}
    do_comum = [l for l in comb if l["leitura"] == "comum"]
    assert int(resumo["comum"]["n_combinacoes"]) == 18
    assert float(resumo["comum"]["diferenca_min"]) == min(float(l["diferenca"]) for l in do_comum)
    assert resumo["comum"]["posicao_delta_registrada"] == agregados[("thousand", "comum", "r0")]["posicao_delta"]
    assert int(resumo["comum"]["n_com_as_mesmas_marcas"]) == sum(
        1 for l in do_comum if (l["posicao_zero"], l["posicao_delta"]) == (zero["posicao_zero"], zero["posicao_delta"]))
    # intervalo somado: recalculado das próprias colunas
    somado = _ler_csv(pasta / "intervalo_somado.csv")
    assert len(somado) == 3 * (3 + 1) + 4 + 2 * 2                  # 3 leituras x (3 folds + agregado) + 4 métricas + 2 bases x 2
    for l in somado:
        s = x01.intervalo_somado(float(l["estimativa_r0"]), float(l["erro_padrao_bootstrap"]),
                                 float(l["desvio_entre_treinos"]), int(l["graus_de_liberdade"]), int(l["n_folds_na_media"]))
        assert float(l["ic_baixo_somado"]) == pytest.approx(s["ic_baixo_somado"], rel=1e-12)
        assert float(l["fator_de_alargamento"]) >= 1.0
        assert (l["posicao_delta_somado"] != "") == (l["grandeza"] == "a_menos_b")
    agregado = next(l for l in somado if (l["base"], l["grandeza"], l["leitura"], l["escopo"]) == ("thousand", "a_menos_b", "reject", "agregado"))
    assert agregado["estimativa_r0"] == agregados[("thousand", "reject", "r0")]["diferenca"]
    assert int(agregado["n_folds_na_media"]) == 3 and int(agregado["graus_de_liberdade"]) == 5
    por_fold = next(l for l in somado if (l["base"], l["leitura"], l["escopo"]) == ("thousand", "reject", "fold1"))
    assert int(por_fold["n_folds_na_media"]) == 1 and por_fold["desvio_entre_treinos"] == agregado["desvio_entre_treinos"]
    # régua: quatro linhas, com os denominadores da especificação
    regua = {l["diferenca"]: l for l in _ler_csv(pasta / "regua.csv")}
    assert list(regua) == ["resnet50 − cnn", "sem_aumento − cnn", "margem_zero − cnn", "entrada_128 − cnn"]
    s_w = float(next(l for l in _ler_csv(pasta / "dispersao_resumo.csv")
                     if (l["base"], l["metrica"], l["conjunto"]) == ("thousand", "eer", "todas"))["desvio_combinado"])
    rn = regua["resnet50 − cnn"]
    e2 = math.sqrt(2) * s_w / math.sqrt(3)
    assert float(rn["escala_do_treino"]) == pytest.approx(e2, rel=1e-12)
    assert float(rn["razao"]) == pytest.approx(abs(float(rn["delta"])) / math.sqrt(float(rn["erro_padrao_condicional"]) ** 2 + e2**2), rel=1e-12)
    ab = regua["margem_zero − cnn"]
    assert float(ab["razao"]) == pytest.approx(abs(float(ab["delta"])) / (math.sqrt(2) * s_w), rel=1e-12)


def test_etapa2_treinos_limiares_frases_e_sementes(etapa2):
    _, resultado, pasta = etapa2
    treinos = {(l["fold"], l["execucao"]): l for l in _ler_csv(pasta / "treinos.csv")}
    assert len(treinos) == 9 and treinos[("2", "2")]["concluido"] == "false" and "model_meta.json" in treinos[("2", "2")]["motivo_se_nao"]
    assert treinos[("1", "1")]["semente_treino"] == str(SEMENTES[1][1]) and treinos[("1", "1")]["semente_fold"] == "23"
    assert treinos[("1", "1")]["keras_seed_dos_segmentos"] == str(SEMENTES[1][1]) and treinos[("1", "0")]["semente_treino"] == "23"
    assert treinos[("1", "1")]["suspensao_registrada"] == "sem registro"
    limiares = _ler_csv(pasta / "limiar_de_validacao_no_teste.csv")
    assert len(limiares) == 8 * 3 and {l["chave"] for l in limiares} == {"eer", "fmr_0.01", "fmr_0.001"}
    assert all(0.0 <= float(l["fmr_teste"]) <= 1.0 and 0.0 <= float(l["fnmr_teste"]) <= 1.0 for l in limiares)
    sementes = _ler_csv(pasta / "sementes.csv")
    assert [l["semente_treino"] for l in sementes if l["execucao"] == "2"] == [str(s) for s in SEMENTES[2][:3]]
    assert [l["indice_seedsequence"] for l in sementes if l["execucao"] == "1"] == ["100", "101", "102"]
    codigo = _ler_csv(pasta / "codigo_do_treino.csv")
    assert len(codigo) == 15 and all(len(l["sha256_copia_do_bloco"]) == 64 for l in codigo)
    frases = resultado["frases"]
    assert set(frases) == {f"F{i}" for i in range(1, 10)}
    assert frases["F1"][0].startswith("Com 2 a 3 treinos por fold (5 graus de liberdade), o desvio padrão entre treinos")
    assert any(f.startswith("Só com as duas réplicas") for f in frases["F1"])
    assert sum(1 for f in frases["F4"] if f.startswith("Leitura ")) == 3
    assert any("não calculado com a réplica 2 (faltam: Fold 3)" in f for f in frases["F4"])
    assert frases["F4"][-1].startswith("A decisão registrada do E1 é a dos modelos principais")
    assert any(f.startswith("Em ") and "comparações réplica − principal por fold" in f for f in frases["F3"])
    assert any(f.startswith("Entre as duas réplicas") and " de 2 folds" in f for f in frases["F3"])
    assert any("A réplica 2 tem 2 de 3 folds" in f for f in frases["F9"])
    assert any("O registro de energia da réplica 1 não foi gravado" in f for f in frases["F9"])
    assert any(f.startswith("O intervalo somado é descritivo.") for f in frases["F5"])
    assert len(frases["F7"]) >= 2 and len(frases["F8"]) >= 6
    relatorio = (pasta / "relatorio.md").read_text(encoding="utf-8")
    for lista in frases.values():
        for frase in lista:
            assert frase in relatorio


@pytest.mark.skipif(not ESPECIFICACAO.is_file(), reason="plano de análise fora da versão pública (docs/analises_post_hoc.md)")
def test_segundo_codigo_confere_a_etapa_fabricada_sem_importar_irisauth(etapa2, tmp_path):
    """A conferência por segundo código (de agente de IA) roda sobre a etapa fabricada e não acha divergência."""
    import subprocess
    import sys

    cfg, _, pasta = etapa2
    script = REPO_ROOT / "docs" / "registros" / "conferencias" / "extensao_a1_20261120" / "x01_replicas" / "segundo_codigo_x01.py"
    texto = script.read_text(encoding="utf-8")
    assert "_sys.meta_path.insert(0, _BLOQUEADOR)" in texto and "conferência independente por terceiros" in texto
    assert not re.search(r"^\s*(from|import) irisauth", texto, flags=re.M)
    saida = tmp_path / "conferencia.json"
    comando = [sys.executable, str(script), "--etapa", "2", "--artefatos", str(cfg.paths.artifacts), "--pares",
               str(cfg.paths.pairs), "--saidas-do-modulo", str(pasta), "--bootstrap-do-e1", str(tmp_path / "nao_existe.csv"),
               "--saida", str(saida), "--folds", "0", "1", "2", "--n-folds-total", "3", "--n-boot", "120",
               "--semente-bootstrap", str(int(cfg.e1.bootstrap_seed))]
    feito = subprocess.run(comando, capture_output=True, text=True, cwd=tmp_path)
    assert feito.returncode == 0, feito.stdout + feito.stderr
    registro = json.loads(saida.read_text(encoding="utf-8"))
    assert registro["n_divergencias"] == 0 and registro["n_comparacoes"] > 150
    assert set(registro["por_grupo"]) == {"sementes", "impressao_digital", "metricas_dos_modelos_novos",
                                          "desvio_entre_treinos", "a_menos_b", "replicas_do_bootstrap", "intervalo_somado"}
    assert registro["por_grupo"]["metricas_dos_modelos_novos"]["comparacoes"] == 5 * 3 * 4       # 5 modelos novos
    assert registro["por_grupo"]["replicas_do_bootstrap"]["maior_diferenca"] <= 1e-12
    assert registro["execucoes_concluidas"] == {"0": [0, 1, 2], "1": [0, 1, 2], "2": [0, 1]}
    assert registro["nao_recalculado"] and "agente de IA" in registro["o_que_e"]
    # uma tabela adulterada vira divergência registrada, com código de saída 1
    copia = tmp_path / "etapa2_adulterada"
    import shutil

    shutil.copytree(pasta, copia)
    linhas = _ler_csv(copia / "dispersao_resumo.csv")
    alvo = next(l for l in linhas if (l["base"], l["metrica"], l["conjunto"]) == ("thousand", "eer", "todas"))
    alvo["desvio_combinado"] = repr(float(alvo["desvio_combinado"]) * 1.01)
    with (copia / "dispersao_resumo.csv").open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)
    comando[comando.index("--saidas-do-modulo") + 1] = str(copia)
    comando[comando.index("--saida") + 1] = str(tmp_path / "conferencia_adulterada.json")
    feito = subprocess.run([*comando, "--sem-replicas"], capture_output=True, text=True, cwd=tmp_path)
    assert feito.returncode == 1 and "DIVERGÊNCIA: desvio_entre_treinos: desvio combinado, eer, thousand" in feito.stdout
    adulterado = json.loads((tmp_path / "conferencia_adulterada.json").read_text(encoding="utf-8"))
    assert adulterado["n_divergencias"] == 1 and "não rodadas nesta execução" in adulterado["nao_recalculado"][-1]


def test_etapa1_ignora_a_replica_2(profile, tmp_path):
    from irisauth.experiments.a1 import x01_replicas as x01

    cfg = montar_cenario(profile, tmp_path)
    resultado = x01.executar_etapa(cfg, _parametros(), 1, rascunho=tmp_path / "rascunho")
    pasta = tmp_path / "rascunho" / "x01_replicas" / "etapa1"
    assert resultado["concluidas"] == {0: [0, 1], 1: [0, 1], 2: [0, 1]} and resultado["incompletos"] == {}
    resumo = {(l["base"], l["metrica"], l["conjunto"]): l for l in _ler_csv(pasta / "dispersao_resumo.csv")}
    assert ("thousand", "eer", "so_replicas") not in resumo and int(resumo[("thousand", "eer", "todas")]["graus_de_liberdade"]) == 3
    assert len([l for l in _ler_csv(pasta / "a_menos_b_combinacoes.csv") if l["leitura"] == "reject"]) == 8
    assert {l["comparacao"] for l in _ler_csv(pasta / "replica_menos_principal.csv")} == {"r1_menos_r0"}
    assert any("Se a réplica 2 for cortada inteira" in f for f in resultado["frases"]["F9"])
    assert not any(f.startswith("Só com as duas réplicas") for f in resultado["frases"]["F1"])


def test_controle_que_falha_interrompe_sem_gravar_numero_novo(profile, tmp_path):
    """Réplica com o mesmo vetor de escores do principal não é outro treino (controle N4)."""
    from irisauth.experiments.a1 import x01_replicas as x01
    from irisauth.experiments.a1.base import ControleDeRegressaoFalhou

    cfg = montar_cenario(profile, tmp_path, copiar=((1, 0),))
    with pytest.raises(ControleDeRegressaoFalhou, match="vetor de escores diferente"):
        x01.executar_etapa(cfg, _parametros(), 1, rascunho=tmp_path / "rascunho")
    pasta = tmp_path / "rascunho" / "x01_replicas" / "etapa1"
    procedencia = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert procedencia["concluida"] is False and procedencia["saidas"] == []
    assert sorted(p.name for p in pasta.iterdir()) == ["PROCEDENCIA.json"]


def test_semente_errada_no_modelo_e_pega_pelo_controle_n2(profile, tmp_path):
    """Treino lançado sem a mudança (semente do fold na pasta da réplica) não passa."""
    from irisauth.experiments.a1 import x01_replicas as x01
    from irisauth.experiments.a1.base import ControleDeRegressaoFalhou
    from irisauth.models.variants import load_variant_config

    cfg = montar_cenario(profile, tmp_path)
    vcfg = load_variant_config(cfg.config_path, "x01_r1")
    _atualizar_meta(vcfg, 1, segments=[{"start_epoch": 0, "keras_seed": 23, "code_id": None,
                                        "started_at": "2026-11-22T01:00:00-0300"}])
    with pytest.raises(ControleDeRegressaoFalhou, match="N2: keras_seed dos segmentos, fold 1, execução 1"):
        x01.executar_etapa(cfg, _parametros(), 1, rascunho=tmp_path / "rascunho")


def test_so_controles_roda_com_os_modelos_principais_e_nao_grava_tabela(profile, tmp_path, capsys):
    from irisauth.experiments.a1 import x01_replicas as x01

    cfg = montar_cenario(profile, tmp_path, faltam=tuple((r, k) for r in (1, 2) for k in FOLDS))
    assert x01.main(["--config", str(cfg.config_path), "--so-controles", "--rascunho", str(tmp_path / "rascunho")]) == 0
    assert "controles passaram com os modelos principais" in capsys.readouterr().out
    pasta = tmp_path / "rascunho" / "x01_replicas" / "controles_r0"
    assert sorted(p.name for p in pasta.iterdir()) == ["PROCEDENCIA.json"]
    procedencia = json.loads((pasta / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    nomes = [c["nome"] for c in procedencia["controles"]]
    assert procedencia["concluida"] is True and procedencia["saidas"] == []
    assert sum(1 for n in nomes if n.startswith("N7:")) == 9 and not any(n.startswith(("N2:", "N4:", "N8:")) for n in nomes)
    with pytest.raises(SystemExit):
        x01.main(["--config", str(cfg.config_path), "--so-controles"])        # sem --rascunho não roda


def test_sem_replica_concluida_nao_ha_etapa(profile, tmp_path):
    from irisauth.experiments.a1 import x01_replicas as x01
    from irisauth.experiments.a1.base import ErroExtensao

    cfg = montar_cenario(profile, tmp_path, faltam=tuple((r, k) for r in (1, 2) for k in FOLDS))
    with pytest.raises(ErroExtensao, match="nenhuma réplica de treino concluída"):
        x01.executar_etapa(cfg, _parametros(), 1, rascunho=tmp_path / "rascunho")


# ----------------------------------------------------------------------------
# 10. Recusas do módulo e da base
# ----------------------------------------------------------------------------

@pytest.mark.skipif(not ESPECIFICACAO.is_file(), reason="plano de análise fora da versão pública (docs/analises_post_hoc.md)")
def test_recusa_quando_o_sha_da_especificacao_nao_confere(profile, tmp_path, monkeypatch, capsys):
    """No perfil completo o módulo não roda com outra especificação, inclusive com --rascunho."""
    from irisauth.experiments import common
    from irisauth.experiments.a1 import base, x01_replicas as x01

    cfg = _perfil_paralelo(make_cfg(profile, tmp_path))
    arquivo = Path(cfg.config_path).parent / "extensao_a1.yaml"
    params = yaml.safe_load(arquivo.read_text(encoding="utf-8"))
    params["x01_replicas"]["especificacao_sha256"] = "0" * 64
    arquivo.write_text(yaml.safe_dump(params, sort_keys=False, allow_unicode=True), encoding="utf-8")
    original = common.profile_info
    monkeypatch.setattr(common, "profile_info", lambda c: {**original(c), "is_result": True, "synthetic": False})
    for extra in (["--etapa", "1"], ["--etapa", "1", "--rascunho", str(tmp_path / "r")], ["--so-neutralidade"],
                  ["--linha-de-base", "--rascunho", str(tmp_path / "r")]):
        assert x01.main(["--config", str(cfg.config_path), *extra]) == 1
        assert "não o fixado em extensao_a1.yaml" in capsys.readouterr().err
    assert not (tmp_path / "r").exists() and not Path(cfg.paths.results).exists()
    with pytest.raises(base.EspecificacaoDivergente, match="ainda não foi fixada"):
        base.conferir_especificacao(cfg, {"especificacao": "x.md", "especificacao_sha256": ""})
    with pytest.raises(SystemExit):
        x01.main(["--config", str(cfg.config_path)])                 # nenhum modo escolhido
    with pytest.raises(SystemExit):
        x01.main(["--config", str(cfg.config_path), "--etapa", "1", "--so-neutralidade"])


def test_base_exige_copia_congelada_no_perfil_completo_e_recusa_rascunho_dentro_dos_resultados(profile, tmp_path, monkeypatch):
    from irisauth.experiments import common
    from irisauth.experiments.a1 import base

    cfg = _perfil_paralelo(make_cfg(profile, tmp_path))
    with pytest.raises(base.ErroExtensao, match="não pode ficar dentro"):
        base.Execucao(cfg, "x01_replicas", parametros={}, rascunho=Path(cfg.paths.results) / "rascunho")
    original = common.profile_info
    monkeypatch.setattr(common, "profile_info", lambda c: {**original(c), "is_result": True, "synthetic": False})
    monkeypatch.delenv("IRISAUTH_CODE_ID", raising=False)
    monkeypatch.delenv("IRISAUTH_CODE_DIR", raising=False)
    with pytest.raises(base.ExecucaoNaoCongelada, match="cópia congelada"):
        base.Execucao(cfg, "x01_replicas", parametros={})
    assert not Path(cfg.paths.results).exists()
    ex = base.Execucao(cfg, "x01_replicas", parametros={}, rascunho=tmp_path / "fora", subpasta="etapa1")
    assert ex.oficial is False and ex.dir_saida == tmp_path / "fora" / "x01_replicas" / "etapa1"
    with pytest.raises(base.ErroExtensao, match="fora da pasta"):
        ex.caminho("../../escapou.csv")
    with pytest.raises(base.ErroExtensao, match="não declarou pasta de artefatos"):
        ex.caminho_artefato("x.npz")
    ex.controle("igual", [1, 2], [1, 2])
    with pytest.raises(base.ControleDeRegressaoFalhou):
        ex.controle("diferente", 1.0, 1.1, tolerancia=0.01)
    procedencia = json.loads((ex.dir_saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert procedencia["concluida"] is False and procedencia["plano"] == base.PLANO
