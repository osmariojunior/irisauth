"""Os arquivos novos dos blocos X02 e X03 não mudam o que a análise do E1 descobre [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X02_X03_segmentacao_mesma_rede.md``, seção 6.2, os três itens:

(a) com os arquivos reais, ``available_variants("configs/full.yaml")`` devolve exatamente ``entrada_128``,
    ``margem_zero``, ``resnet50`` e ``sem_aumento`` (e ``discover_variants`` do perfil completo não vê nenhuma
    variante nova em ``configs/variants`` nem em ``results/full/e1_variantes``);
(b) num perfil fabricado em pasta temporária, a análise do E1 do perfil de base é rodada antes e depois de criar um
    perfil paralelo com as três variantes do X03, marcadores e escores em outra pasta de resultados, e o
    ``e1_summary.json`` sai idêntico, salvo os campos que mudam sozinhos entre duas execuções (data e duração);
(c) a impressão digital do fold 0 do perfil completo continua ``ad8743c2…`` (os três testes que a fixam,
    ``tests/test_ponte.py``, ``tests/test_e1_ablations.py`` e ``tests/test_models_resnet50.py``, rodam à parte).

Sem TensorFlow; escores fabricados.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common

from test_e1_analysis import FOLDS, build_e1, profile, simulate  # noqa: F401 - ``profile`` é a fixture do perfil sintético

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
VARIANTES_ANTIGAS = {"entrada_128", "margem_zero", "resnet50", "sem_aumento"}
VARIANTES_X03 = {"seg_recorte", "seg_mascara", "olho_inteiro_geo"}
FULL_FOLD0_FINGERPRINT = "ad8743c2f4509cb53163629464c8f6588777598d007e4e8a4c677c8d6c2c1811"
#: X03, AJUSTE de 21/11/2026 (adendo 7, D16): campos de duração e de data e hora do e1_summary.json (chaves achatadas;
#: ``irisauth.experiments.e1_analysis``: ``generated_at`` com ``common.now_iso()`` e ``seconds`` com a duração da
#: análise, perto da linha 2820); são os únicos que o resumo grava a partir do relógio.
CAMPOS_DE_DATA_E_DURACAO = ("generated_at", "seconds")


def test_a_perfil_completo_nao_descobre_as_variantes_do_x03():
    from irisauth.experiments.e1_analysis import discover_variants
    from irisauth.models.variants import available_variants, check_variant_compatible, load_variant_config

    assert set(available_variants(CONFIGS / "full.yaml")) == VARIANTES_ANTIGAS
    assert set(available_variants(CONFIGS / "smoke.yaml")) == VARIANTES_ANTIGAS
    assert VARIANTES_X03 <= set(available_variants(CONFIGS / "a1.yaml"))
    assert VARIANTES_X03 <= set(available_variants(CONFIGS / "a1_smoke.yaml"))
    full = load_config(CONFIGS / "full.yaml")
    descobertas = discover_variants(full)
    assert not VARIANTES_X03 & set(descobertas)
    if (Path(full.paths.results) / "e1_variantes").is_dir():
        assert set(descobertas) == VARIANTES_ANTIGAS
    for nome in VARIANTES_X03:
        assert not (Path(full.paths.results) / "e1_variantes" / nome).exists()
        vcfg = load_variant_config(CONFIGS / "a1.yaml", nome)
        check_variant_compatible(vcfg)
        assert layout.e1_results_dir(vcfg) == REPO / "results" / "a1" / "e1_variantes" / nome
        assert layout.e1_dir(vcfg, 0) == Path(full.paths.artifacts) / "e1_variantes" / nome / "fold0"
        assert layout.scores_path(vcfg, 0, "openiris", "thousand_test_fold0").parent == layout.e1_primary_dir(full, 0)
        with pytest.raises(FileNotFoundError):
            load_variant_config(CONFIGS / "full.yaml", nome)
    # a fumaça espelha o perfil completo nas seções da variante
    for nome in VARIANTES_X03:
        a = yaml.safe_load((CONFIGS / "variants" / "a1" / f"{nome}.yaml").read_text(encoding="utf-8"))
        b = yaml.safe_load((CONFIGS / "variants" / "a1_smoke" / f"{nome}.yaml").read_text(encoding="utf-8"))
        assert {k: v for k, v in a.items() if k != "_base_"} == {k: v for k, v in b.items() if k != "_base_"}
        assert a["_base_"] == "../../a1.yaml" and b["_base_"] == "../../a1_smoke.yaml"


def _achatado(valor, prefixo: str = "") -> dict:
    if isinstance(valor, dict):
        saida = {}
        for k, v in valor.items():
            saida.update(_achatado(v, f"{prefixo}.{k}" if prefixo else str(k)))
        return saida
    if isinstance(valor, list):
        saida = {}
        for i, v in enumerate(valor):
            saida.update(_achatado(v, f"{prefixo}[{i}]"))
        return saida
    return {prefixo: valor}


def _resumo(cfg) -> dict:
    return _achatado(json.loads((Path(cfg.paths.results) / "e1" / "e1_summary.json").read_text(encoding="utf-8")))


def _plantar_perfil_paralelo(cfg) -> list[Path]:
    """Perfil paralelo (``a1.yaml`` ao lado do perfil de base) com as três variantes, marcadores e escores."""
    raiz = Path(cfg.config_path).parent
    paralelo = raiz / "a1.yaml"
    paralelo.write_text(yaml.safe_dump({"_base_": Path(cfg.config_path).name,
                                        "paths": {"results": str(raiz / "results_a1")}}), encoding="utf-8")
    plantados = [paralelo]
    rng = np.random.default_rng(1)
    for nome in sorted(VARIANTES_X03):
        dados = yaml.safe_load((CONFIGS / "variants" / "a1" / f"{nome}.yaml").read_text(encoding="utf-8"))
        destino = raiz / "variants" / "a1" / f"{nome}.yaml"
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(yaml.safe_dump(dados), encoding="utf-8")
        marcador = raiz / "results_a1" / "e1_variantes" / nome / "VARIANTE.json"
        marcador.parent.mkdir(parents=True, exist_ok=True)
        marcador.write_text(json.dumps({"variant": nome, "variant_config": str(destino)}), encoding="utf-8")
        plantados += [destino, marcador]
        vcfg = load_config(destino)
        for fold in FOLDS:
            pares = layout.load_pairs(cfg, layout.thousand_pairset_name("test", fold))
            caminho = common.scores_file(vcfg, fold, nome, pares.name)
            common.save_scores(caminho, simulate(pares, 2.0, rng), {"system": nome, "pairset": pares.name,
                                                                    "fold": fold, "profile": cfg.profile})
            plantados.append(caminho)
    return plantados


def test_b_analise_do_e1_do_perfil_de_base_nao_muda_com_o_perfil_paralelo(profile, tmp_path):  # noqa: F811
    from irisauth.experiments import e1_analysis

    cfg = build_e1(profile, tmp_path, a_dprime=4.0, b_dprime=2.0, b_fail_fraction=0.1, latency=False)
    resumos = []
    for _ in range(2):
        e1_analysis.analyse(cfg, figures=False)
        resumos.append(_resumo(cfg))
        time.sleep(1.1)
    # X03, AJUSTE de 21/11/2026 (adendo 7, D16): os campos que mudam sozinhos são excluídos pelo nome (os de duração e
    # de data e hora do e1_summary.json), não pelo que variou entre as duas primeiras análises; antes, um campo de
    # duração que empatava nas duas primeiras e mudava na terceira fazia o teste falhar.
    instaveis = set(CAMPOS_DE_DATA_E_DURACAO)
    variaram = {k for k in set(resumos[0]) | set(resumos[1]) if resumos[0].get(k) != resumos[1].get(k)}
    # só campos de data e de duração mudam sozinhos
    assert variaram <= instaveis, variaram
    assert not VARIANTES_X03 & set(e1_analysis.discover_variants(cfg))
    plantados = _plantar_perfil_paralelo(cfg)
    assert not VARIANTES_X03 & set(e1_analysis.discover_variants(cfg))
    e1_analysis.analyse(cfg, figures=False)
    depois = _resumo(cfg)
    assert set(depois) == set(resumos[1])
    assert {k: v for k, v in depois.items() if k not in instaveis} == \
        {k: v for k, v in resumos[1].items() if k not in instaveis}
    assert all(p.is_file() for p in plantados)                       # nada plantado foi apagado nem regravado
    # o perfil paralelo, por outro lado, vê as três variantes
    assert VARIANTES_X03 <= set(e1_analysis.discover_variants(load_config(Path(cfg.config_path).parent / "a1.yaml")))


def test_c_impressao_digital_do_fold_0_do_perfil_completo_nao_muda():
    from irisauth.models.train import fingerprint_of, training_fingerprint_payload

    cfg = load_config(CONFIGS / "full.yaml")
    if not (layout.split_path(cfg, 0).is_file() and layout.manifest_path(cfg, "thousand").is_file()):
        pytest.skip("dados do perfil completo ausentes nesta máquina")
    assert fingerprint_of(training_fingerprint_payload(cfg, 0)) == FULL_FOLD0_FINGERPRINT
    a1 = load_config(CONFIGS / "a1.yaml")
    assert fingerprint_of(training_fingerprint_payload(a1, 0)) == FULL_FOLD0_FINGERPRINT
