"""Testes da base comum das análises complementares (``irisauth.experiments.complementar.comum``).

Conferem as regras que protegem os resultados registrados: onde se pode escrever, a exigência de
cópia congelada para a saída oficial do perfil completo, o rótulo em toda saída, os controles de
regressão e a procedência. Não usam dados reais nem TensorFlow.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from irisauth.config import Config
from irisauth.experiments.complementar import comum


def _cfg(tmp_path: Path, profile: str = "full") -> Config:
    raiz = tmp_path / "projeto"
    (raiz / "configs").mkdir(parents=True)
    (raiz / "configs" / "complementar.yaml").write_text(
        "bloco_teste:\n  alvo: 0.001\n  replicas: 10\noutro:\n  x: 1\n", encoding="utf-8"
    )
    (raiz / "configs" / f"{profile}.yaml").write_text("profile: x\n", encoding="utf-8")
    dados = {
        "profile": profile,
        "project_root": raiz,
        "config_path": raiz / "configs" / f"{profile}.yaml",
        "paths": {
            "results": raiz / "results" / profile, "artifacts": raiz / "artifacts" / profile,
            "manifests": raiz / "data" / "manifests", "pairs": raiz / "data" / "pairs",
            "splits": raiz / "data" / "splits", "raw": raiz / "data" / "raw",
        },
    }
    if profile != "full":
        dados["synthetic"] = {"n_subjects": 4}
    return Config(dados)


def test_sementes_sao_deterministicas_e_distintas():
    a = comum.gerador(3, 0).integers(0, 2**31, size=5)
    b = comum.gerador(3, 0).integers(0, 2**31, size=5)
    c = comum.gerador(3, 1).integers(0, 2**31, size=5)
    d = comum.gerador(4, 0).integers(0, 2**31, size=5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c) and not np.array_equal(a, d)
    assert comum.semente(7, 2).entropy == [comum.SEMENTE_BASE, 7, 2]
    with pytest.raises(comum.ErroComplementar):
        comum.semente(-1)


def test_parametros_vem_da_secao_do_bloco(tmp_path):
    cfg = _cfg(tmp_path)
    assert comum.carregar_parametros(cfg, "bloco_teste") == {"alvo": 0.001, "replicas": 10}
    with pytest.raises(comum.ErroComplementar, match="falta a seção"):
        comum.carregar_parametros(cfg, "nao_existe")


def test_saida_oficial_do_perfil_completo_exige_copia_congelada(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "full")
    monkeypatch.delenv("IRISAUTH_CODE_ID", raising=False)
    monkeypatch.delenv("IRISAUTH_CODE_DIR", raising=False)
    with pytest.raises(comum.ExecucaoNaoCongelada, match="cópia congelada"):
        comum.Execucao(cfg, "bloco_teste")
    assert not (Path(cfg.paths.results) / "complementar").exists()


def test_saida_oficial_com_copia_congelada_grava_na_arvore_complementar(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "full")
    monkeypatch.setattr(comum, "_codigo_congelado", lambda: ("abc123", str(tmp_path / "execucoes" / "copia")))
    ex = comum.Execucao(cfg, "bloco_teste")
    assert ex.oficial and ex.codigo_id == "abc123"
    assert ex.dir_saida == Path(cfg.paths.results) / "complementar" / "bloco_teste"
    assert ex.dir_artefatos == Path(cfg.paths.artifacts) / "complementar" / "bloco_teste"
    assert ex.rotulo == comum.ROTULO
    proc = json.loads(ex.finalizar({"n": 1}).read_text(encoding="utf-8"))
    assert proc["oficial"] and proc["concluida"] and proc["resultado_experimental"]
    assert proc["codigo_id"] == "abc123" and proc["parametros"] == {"alvo": 0.001, "replicas": 10}
    assert proc["arquivo_de_parametros_sha256"] == comum.sha256_arquivo(comum.arquivo_de_parametros(cfg))


def test_perfil_de_fumaca_nao_exige_copia_e_leva_o_aviso(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "smoke")
    monkeypatch.delenv("IRISAUTH_CODE_ID", raising=False)
    ex = comum.Execucao(cfg, "bloco_teste")
    assert ex.oficial and "FUMAÇA" in ex.rotulo
    texto = ex.relatorio("Título", "corpo").read_text(encoding="utf-8")
    assert "NÃO são resultados experimentais" in texto
    proc = json.loads(ex.finalizar().read_text(encoding="utf-8"))
    assert proc["resultado_experimental"] is False


def test_rascunho_fica_fora_das_arvores_de_resultado(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(comum.ErroComplementar, match="rascunho"):
        comum.Execucao(cfg, "bloco_teste", rascunho=Path(cfg.paths.results) / "x")
    with pytest.raises(comum.ErroComplementar, match="rascunho"):
        comum.Execucao(cfg, "bloco_teste", rascunho=Path(cfg.paths.artifacts) / "y")
    ex = comum.Execucao(cfg, "bloco_teste", rascunho=tmp_path / "rasc")
    assert not ex.oficial and ex.dir_saida == (tmp_path / "rasc").resolve() / "bloco_teste"
    assert comum.ROTULO_RASCUNHO in ex.rotulo
    texto = ex.relatorio("Título", "corpo").read_text(encoding="utf-8")
    assert comum.ROTULO in texto and comum.ROTULO_RASCUNHO.upper() in texto and comum.PLANO in texto
    proc = json.loads(ex.finalizar().read_text(encoding="utf-8"))
    assert proc["oficial"] is False and proc["resultado_experimental"] is False
    assert not (Path(cfg.paths.results) / "complementar").exists()


def test_saidas_nao_escapam_da_pasta_do_bloco(tmp_path):
    ex = comum.Execucao(_cfg(tmp_path), "bloco_teste", rascunho=tmp_path / "rasc")
    with pytest.raises(comum.ErroComplementar, match="fora da pasta"):
        ex.caminho("../fora.csv")
    with pytest.raises(comum.ErroComplementar, match="fora da pasta"):
        ex.caminho_artefato("../../fora.npz")
    p = ex.csv("sub/tabela.csv", [{"a": 1, "b": 2.5}])
    assert p.read_text(encoding="utf-8").splitlines()[0] == "a,b"
    j = json.loads(ex.json("dados.json", {"x": 1}).read_text(encoding="utf-8"))
    assert j["rotulo"] == ex.rotulo and j["modulo"] == "bloco_teste" and j["x"] == 1
    tabela = ex.tabela_md(["Métrica", "Valor"], [["EER", "1,23"]], "Tabela de teste")
    assert comum.ROTULO in tabela.splitlines()[0]


def test_controle_de_regressao_passa_registra_e_para_quando_falha(tmp_path):
    ex = comum.Execucao(_cfg(tmp_path), "bloco_teste", rascunho=tmp_path / "rasc")
    ex.controle("igual", 0.0202, 0.0202, fonte="arquivo.csv")
    ex.controle("dentro da tolerância", 1.0000004, 1.0, tolerancia=5e-7)
    ex.controle("ausentes", float("nan"), None)
    ex.controle("texto", "sim", "sim")
    assert [c["ok"] for c in ex.controles] == [True, True, True, True]
    with pytest.raises(comum.ControleDeRegressaoFalhou, match="obtido 0.03"):
        ex.controle("diferente", 0.03, 0.0202, tolerancia=1e-6, fonte="arquivo.csv")
    proc = json.loads((ex.dir_saida / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert proc["concluida"] is False
    assert proc["controles_de_regressao"][-1]["ok"] is False
    with pytest.raises(comum.ControleDeRegressaoFalhou):
        ex.controle("ausente contra número", float("nan"), 0.5)


def test_entradas_entram_na_procedencia_com_hash(tmp_path):
    cfg = _cfg(tmp_path)
    ex = comum.Execucao(cfg, "bloco_teste", rascunho=tmp_path / "rasc")
    arquivo = Path(cfg.project_root) / "data" / "entrada.json"
    arquivo.parent.mkdir(parents=True)
    arquivo.write_text('{"k": 3}', encoding="utf-8")
    assert ex.json_entrada("data/entrada.json") == {"k": 3}
    with pytest.raises(FileNotFoundError):
        ex.entrada("data/nao_existe.json")
    proc = json.loads(ex.finalizar().read_text(encoding="utf-8"))
    assert proc["entradas"] == {"data/entrada.json": comum.sha256_arquivo(arquivo)}


def test_decomposicao_do_identificador_de_imagem():
    ids = ["thousand/009/L/S5009L00", "thousand/009/R/S5009R07", "thousand/123/L/S5123L09"]
    sujeito, olho, arquivo = comum.sujeito_e_olho(ids)
    assert list(sujeito) == ["009", "009", "123"] and list(olho) == ["L", "R", "L"]
    assert list(comum.indice_de_quadro(ids)) == [0, 7, 9]
    with pytest.raises(comum.ErroComplementar):
        comum.sujeito_e_olho(["sem_barras"])
    assert comum.rotulo_fold(0) == "Fold 1" and comum.rotulo_fold(4) == "Fold 5"
    assert comum.numero("") != comum.numero("") and comum.numero("1.5") == 1.5
