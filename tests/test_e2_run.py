"""Testes de ponta a ponta do experimento E2 em um perfil miniatura com embeddings fabricados.

A primeira parte (etapas sem cadeia) roda sempre. A segunda sobe nós Hardhat REAIS na
porta 8546 (etapas ``lifecycle`` e ``throughput``) e é pulada, com o motivo, se o
Hardhat não estiver instalado ou a porta estiver ocupada. Nenhum teste carrega o
TensorFlow: o "modelo" é o extrator fabricado de ``test_e2_support``.
"""
from __future__ import annotations

import json

import pytest

from test_e2_support import PORT, chain_skip_reason, embedder_for, write_fabricated_profile

OFFLINE_STEPS = ["thresholds", "scores", "unlinkability", "report"]


@pytest.fixture(scope="module")
def cfg(tmp_path_factory, smoke_cfg_path):
    from irisauth.config import load_config

    return load_config(write_fabricated_profile(tmp_path_factory.mktemp("e2_run"), smoke_cfg_path))


@pytest.fixture(scope="module")
def offline(cfg):
    """Executa uma vez as etapas sem cadeia e devolve ``(resumo da execução, diretórios)``."""
    from irisauth.experiments import e2_common, e2_run

    done = e2_run.run(cfg, steps=OFFLINE_STEPS)
    return done, e2_common.paths(cfg)


def test_offline_steps_write_all_outputs(cfg, offline):
    done, p = offline
    assert list(done) == OFFLINE_STEPS
    assert set(done["scores"]) == {0, 1} and set(done["scores"][0]) == {"unprotected", "biohash_secret", "biohash_stolen"}
    assert set(done["thresholds"]) == {0, 1}
    for fold in (0, 1):
        directory = p.data / "por_repeticao" / f"fold{fold}"
        for name in ("desempenho.json", "bootstrap.npz", "det.csv", "desvinculacao.json"):
            assert (directory / name).is_file(), name
        for stem in (f"det_fold{fold}", f"escores_secret_fold{fold}", f"escores_stolen_fold{fold}",
                     f"desvinculacao_fold{fold}"):
            assert (p.figures / f"{stem}.pdf").stat().st_size > 1000 and (p.figures / f"{stem}.png").stat().st_size > 1000
    for name in ("desempenho_por_repeticao.csv", "hipotese.csv", "varredura_bits.csv", "desvinculacao.csv",
                 "metas.csv", "desempenho_agregado.json"):
        assert (p.data / name).is_file(), name
    for table in ("desempenho", "hipotese", "varredura_bits", "desvinculacao", "metas"):
        assert (p.tables / f"{table}.md").is_file() and (p.tables / f"{table}.tex").is_file()
    assert (p.figures / "varredura_bits.pdf").is_file()
    assert (p.root / "ambiente.json").is_file() and (p.root / "relatorio_e2.md").is_file()
    assert json.loads((p.root / "ambiente.json").read_text(encoding="utf-8"))  # JSON completo (gravação atômica)
    assert not list(p.root.rglob("*seed[0-9]*")), "nenhuma saída com nome do esquema por semente"
    # Escores protegidos por fold, ao lado dos artefatos do perfil.
    from irisauth.protection.settings import protected_scores_path

    assert protected_scores_path(cfg, 1, "stolen", "thousand_test_fold1").is_file()
    assert protected_scores_path(cfg, 1, "stolen", "thousand_test_fold1").parent.name == "fold1"


def test_summary_content_and_smoke_notice(cfg, offline):
    from irisauth.experiments import e2_common
    from irisauth.mvp.settings import SMOKE_NOTICE

    _done, p = offline
    summary = json.loads((p.root / "e2_summary.json").read_text(encoding="utf-8"))  # JSON estrito
    assert summary["profile"] == "smoke" and summary["is_experimental_result"] is False
    assert summary["notice"] == SMOKE_NOTICE and summary["folds"] == [0, 1] and summary["fold_seeds"] == [11, 23]
    assert summary["pending_steps"] == ["lifecycle", "throughput"]
    fold = summary["performance"]["per_fold"]["0"]
    assert set(fold["metrics"]) == {"unprotected", "biohash_secret", "biohash_stolen"}
    assert fold["metrics"]["biohash_stolen"]["n_bits"] == 64 and fold["metrics"]["unprotected"]["n_bits"] is None
    assert fold["metrics"]["unprotected"]["fold"] == 0
    stolen = fold["bootstrap"]["biohash_stolen"]["diff"]["eer"]
    assert stolen["n_boot"] == 40 and stolen["ci_low"] <= stolen["estimate"] <= stolen["ci_high"]
    assert stolen["estimate"] == pytest.approx(
        fold["metrics"]["biohash_stolen"]["eer"] - fold["metrics"]["unprotected"]["eer"])
    decision = fold["decision"]["biohash_stolen"]
    assert decision["delta_pp"] == 1.0 and decision["one_sided_alpha"] == pytest.approx(0.025)
    assert decision["non_inferior"] == (stolen["ci_high"] < 0.01) and "conclusion_e2" in decision
    aggregate = summary["performance"]["aggregate"]["aggregate"]["biohash_stolen"]
    assert set(aggregate) == {"independent", "joint"}
    for entry in aggregate.values():
        assert entry["diff"]["eer"]["ci_low"] <= entry["diff"]["eer"]["ci_high"]
    assert summary["unlinkability"]["d_sys_max"] >= summary["unlinkability"]["d_sys_mean"] >= 0.0
    checks = {c["id"]: c for c in summary["targets"]["checks"]}
    assert summary["targets"]["status"] == "proposta"
    assert checks["d_sys"]["met"] is not None and checks["revoked_rejected_rate"]["met"] is None  # não medido
    # Toda tabela e o relatório carregam o aviso de dados sintéticos.
    assert SMOKE_NOTICE in (p.root / "relatorio_e2.md").read_text(encoding="utf-8")
    for table in summary["tables"]:
        assert "fumaça" in table["caption"]
        assert "SINTÉTICOS" in (p.tables / f"{table['name']}.tex").read_text(encoding="utf-8")
    rows = e2_common.read_csv(p.data / "hipotese.csv")
    assert {r["scope"] for r in rows} == {"fold", "agregado"} and {r["fold"] for r in rows} == {"0", "1", ""}
    # Rótulos de tabela: o fold k aparece como "fold k+1".
    table = (p.tables / "desempenho.md").read_text(encoding="utf-8")
    assert "| fold 1 |" in table and "| fold 2 |" in table and "fold 0" not in table
    assert {r["protected_system"] for r in rows} == {"biohash_stolen", "biohash_secret"}
    sweep = e2_common.read_csv(p.data / "varredura_bits.csv")
    assert {int(r["n_bits"]) for r in sweep} == {16, 64} and len(sweep) == 2 * 2 * 2


def test_report_wording_per_fold_primary_and_proposed_targets(cfg, offline):
    """Redação do relatório (parecer de 17/11/2026): análise por fold primária, agregado complementar,
    token secreto como dois fatores, intervalo FVC ao lado da decisão e metas propostas."""
    from irisauth.experiments import e2_common

    _done, p = offline
    report = (p.root / "relatorio_e2.md").read_text(encoding="utf-8")
    assert "## Leitura da hipótese principal (E2, parte 1)" in report
    assert "Análise primária (por fold" in report and "Análise complementar (agregado" in report
    assert "não fixou previamente uma regra" in report and "mesma regra" not in report
    assert "dois fatores" in report and "fixadas antes da execução" not in report
    hypothesis = (p.tables / "hipotese.md").read_text(encoding="utf-8")
    assert "primária (por fold)" in hypothesis and "complementar (agregado)" in hypothesis
    assert "descritiva (dois fatores)" in hypothesis and "Intervalo FVC" in hypothesis
    assert "Limite superior do IC (pp)" in hypothesis and "não se aplica" in hypothesis
    assert "fold 1 = fold0" in hypothesis and "| fold 1 |" in hypothesis and "fold 0 " not in hypothesis
    # As linhas primárias (token comprometido, por fold) vêm antes de qualquer agregado e do token secreto.
    lines = [line for line in hypothesis.splitlines() if line.startswith("| fold") or line.startswith("| agregado")]
    roles = [line.split("|")[2].strip() for line in lines]
    first_other = next(i for i, r in enumerate(roles) if r != "primária (por fold)")
    assert all(r == "primária (por fold)" for r in roles[:first_other]) and first_other == 2
    targets = (p.tables / "metas.md").read_text(encoding="utf-8")
    assert "metas propostas" in targets and "fixadas antes da execução" not in targets
    summary = json.loads((p.root / "e2_summary.json").read_text(encoding="utf-8"))
    reading = summary["performance"]["reading"]
    assert reading["primary"]["n_folds"] == 2 and reading["primary"]["combination_rule"] is None
    assert reading["primary"]["classification"] in {"todos", "nenhum", "misto"}
    secret = summary["performance"]["per_fold"]["0"]["decision"]["biohash_secret"]["conclusion_e2"]
    assert secret.startswith("Descritivo") and "dois fatores" in secret
    rows = e2_common.read_csv(p.data / "hipotese.csv")
    assert {r["role"] for r in rows} == {"primária (por fold)", "complementar (agregado)", "descritiva (dois fatores)"}


def test_bootstrap_seeds_differ_between_folds(cfg, offline):
    from irisauth.metrics.bootstrap import repetition_seeds

    _done, p = offline
    seeds = [json.loads((p.data / "por_repeticao" / f"fold{k}" / "desempenho.json").read_text())["inputs"]["bootstrap_seed"]
             for k in (0, 1)]
    assert seeds[0] != seeds[1]
    # Mesma sequência do esquema anterior, indexada pelo fold (e2.bootstrap_seed não muda).
    assert seeds == repetition_seeds(20261215, 5)[:2]


def test_rerun_is_skipped_and_force_recomputes(cfg, offline):
    from irisauth.experiments import e2_run

    _done, p = offline
    target = p.data / "por_repeticao" / "fold0" / "desempenho.json"
    unlink = p.data / "por_repeticao" / "fold0" / "desvinculacao.json"
    before = (target.stat().st_mtime_ns, unlink.stat().st_mtime_ns, target.read_text(encoding="utf-8"))
    e2_run.run(cfg, steps=["scores", "unlinkability"])
    assert (target.stat().st_mtime_ns, unlink.stat().st_mtime_ns) == before[:2]  # nada refeito
    e2_run.run(cfg, folds=[0], steps=["scores"], force=True)
    assert target.stat().st_mtime_ns != before[0] and unlink.stat().st_mtime_ns == before[1]
    old, new = json.loads(before[2]), json.loads(target.read_text(encoding="utf-8"))
    assert new["metrics"] == old["metrics"] and new["bootstrap"] == old["bootstrap"]  # determinístico


def test_changed_config_invalidates_only_what_depends_on_it(cfg, offline, tmp_path):
    """Mudar delta2 refaz o desempenho (a decisão muda), mas não a desvinculação."""
    import yaml

    from irisauth.config import load_config
    from irisauth.experiments import e2_run

    _done, p = offline
    profile = yaml.safe_load(cfg.config_path.read_text(encoding="utf-8"))
    profile["e2"]["delta2_eer_pp"] = 50.0
    path = cfg.config_path.with_name("perfil_delta.yaml")
    path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    changed = load_config(path)
    target = p.data / "por_repeticao" / "fold1" / "desempenho.json"
    unlink = p.data / "por_repeticao" / "fold1" / "desvinculacao.json"
    stamps = (target.stat().st_mtime_ns, unlink.stat().st_mtime_ns)
    e2_run.run(changed, folds=[1], steps=["scores", "unlinkability"])
    assert target.stat().st_mtime_ns != stamps[0] and unlink.stat().st_mtime_ns == stamps[1]
    decision = json.loads(target.read_text(encoding="utf-8"))["decision"]["biohash_stolen"]
    assert decision["delta_pp"] == 50.0 and decision["non_inferior"] is True
    e2_run.run(cfg, folds=[1], steps=["scores"])  # volta ao estado do perfil original


def test_missing_embeddings_give_a_clear_error(cfg, tmp_path, smoke_cfg_path):
    from irisauth.config import load_config
    from irisauth.data import embeddings_path
    from irisauth.experiments import e2_run

    other = load_config(write_fabricated_profile(tmp_path, smoke_cfg_path, folds=(0,)))
    embeddings_path(other, 0, "thousand").unlink()
    with pytest.raises(FileNotFoundError, match="irisauth.models.embed"):
        e2_run.run(other, steps=["scores"])
    assert e2_run.main(["--config", str(other.config_path), "--steps", "unlinkability"]) == 1


def test_model_that_does_not_match_the_partition_is_refused(tmp_path, smoke_cfg_path):
    """F1: modelo de outra partição/configuração = erro antes de qualquer escore ou medição."""
    from irisauth.config import load_config
    from irisauth.data import e1_dir
    from irisauth.experiments import e2_lifecycle, e2_run

    other = load_config(write_fabricated_profile(tmp_path, smoke_cfg_path, folds=(0,)))
    meta_path = e1_dir(other, 0) / "model_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["fingerprint_payload"] = dict(meta["fingerprint_payload"], fold_seed=999)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    for steps in (["scores"], ["unlinkability"], ["thresholds"]):
        with pytest.raises(RuntimeError, match="NÃO será reaproveitado"):
            e2_run.run(other, steps=steps)
    with pytest.raises(RuntimeError, match="NÃO será reaproveitado"):
        e2_lifecycle.run_fold(other, 0)  # antes de subir nó ou carregar modelo
    assert not (tmp_path / "results" / "e2" / "dados" / "por_repeticao" / "fold0" / "desempenho.json").exists()


def test_old_scheme_outputs_are_refused(tmp_path, smoke_cfg_path):
    from irisauth.config import load_config
    from irisauth.experiments import e2_common, e2_run

    other = load_config(write_fabricated_profile(tmp_path, smoke_cfg_path, folds=(0,)))
    stale = e2_common.paths(other).data / "por_repeticao" / "seed11"
    stale.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="esquema antigo"):
        e2_run.run(other, steps=["report"])
    assert e2_common.old_scheme_outputs(other) == [stale]
    stale.rmdir()
    e2_run.run(other, steps=["report"])  # sem sobras: segue normalmente


# ---------------------------------------------------------------------------- com cadeia
@pytest.fixture(scope="module")
def chain_ready():
    reason = chain_skip_reason()
    if reason:
        pytest.skip(reason)


def test_lifecycle_flow_on_a_real_node(cfg, chain_ready, tmp_path):
    """``run_flow`` com o serviço real (extrator fabricado) em um nó Hardhat local."""
    from irisauth.chain import node as chain_node
    from irisauth.data import load_manifest, load_split
    from irisauth.experiments import e2_lifecycle as lc
    from irisauth.mvp import runtime
    from irisauth.mvp.service import IrisAuthService
    from irisauth.protection.crypto import TemplateCipher, generate_key
    from irisauth.protection.store import TemplateStore

    plans = lc.plan_users(load_manifest(cfg, "thousand"), load_split(cfg, 0)["test_subjects"], n_users=3, seed=1,
                          n_warmup=1, image_root=cfg.paths.raw)
    store = TemplateStore(tmp_path / "t.sqlite", TemplateCipher(generate_key()))
    with runtime.local_chain(cfg, PORT) as (node, client):
        assert len(client.operators) == int(cfg.chain.n_operators)
        service = IrisAuthService(embedder_for(cfg, 0), store, client, threshold=0.75, n_bits=64)
        rows = lc.run_flow(service, client, plans, fold=0)
        events = client.all_events()
    store.close()
    assert not chain_node.port_in_use(chain_node.DEFAULT_HOST, PORT)

    assert len(rows) == len(plans) * len(lc.STEPS) and [r["step"] for r in rows[:12]] == list(lc.STEPS)
    assert all(set(r) == set(lc.ROW_COLUMNS) for r in rows)
    assert all(r["outcome_ok"] for r in rows if r["expected"] is not None)  # extrator fabricado separa bem
    assert all(r["gas_used"] > 21000 and r["tx_hash"].startswith("0x") for r in rows)
    assert sum(1 for r in rows if r["warmup"]) == len(lc.STEPS)
    assert len(events) == len(rows) + int(cfg.chain.n_operators)  # + um OperatorSet por operadora
    # Contrato com titular opcional: o ciclo de vida medido registra SEM titular.
    registered = [e for e in events if e["event"] == "Registered"]
    revoked = [e for e in events if e["event"] == "Revoked"]
    assert registered and all(int(e["holder"], 16) == 0 for e in registered)
    assert revoked and all(e["by_holder"] is False for e in revoked)
    assert {r["fold"] for r in rows} == {0}
    rates = lc.renewability_rates(rows)
    assert all(rate["rate"] == 1.0 for rate in rates.values())
    assert rates["contract_rejects_stale_rate"]["n"] == 6 and rates["genuine_accept_rate"]["n"] == 3
    gas = {(r["contract_function"], r["gas_variant"]): r for r in lc.gas_rows(rows)}
    assert 90000 < gas[("registerTemplate", "todas")]["mean"] < 100000
    assert 55000 < gas[("reissueTemplate", "reemissão a partir de revogado")]["mean"] < 65000
    assert 30000 < gas[("logVerification", "todas")]["min"] <= gas[("logVerification", "todas")]["max"] < 35000
    latency = {r["group"]: r for r in lc.latency_rows(rows)}
    assert latency["verify"]["n"] == 15 and latency["verify"]["stage_biohash_ms"] > 0.0
    assert latency["verify_revoked"]["stage_embedding_ms"] == 0.0
    assert latency["verify"]["mean_ms"] >= latency["verify"]["stage_chain_ms"]


def test_full_experiment_with_chain_steps(cfg, offline, chain_ready):
    """Todas as etapas, com os nós iniciados e encerrados pelo próprio experimento."""
    from irisauth.chain import node as chain_node
    from irisauth.experiments import e2_common, e2_run
    from irisauth.mvp.settings import work_dir

    done = e2_run.run(cfg, steps=["lifecycle", "throughput", "report"], embedder_factory=embedder_for)
    assert not chain_node.port_in_use(chain_node.DEFAULT_HOST, PORT), "o experimento deixou um nó no ar"
    assert set(done["lifecycle"]) == {0, 1}
    assert done["lifecycle"][0]["revoked_rejected_rate"] == 1.0
    assert done["lifecycle"][0]["contract_rejects_stale_rate"] == 1.0
    assert set(done["throughput"]) == {
        f"{mining}/{operation}/{sending}"
        for mining, sendings in (("auto", ("sequential", "concurrent", "concurrent_burst")),
                                 ("interval", ("sequential_burst", "concurrent_burst")))
        for operation in ("registerTemplate", "logVerification") for sending in sendings}
    assert all(value > 0 for value in done["throughput"].values())
    assert done["report"]["pending_steps"] == []

    p = e2_common.paths(cfg)
    operations = e2_common.read_csv(p.data / "operacoes_fold0.csv")
    assert len(operations) == 4 * 12 and {r["fold"] for r in operations} == {"0"}
    lifecycle = json.loads((p.data / "por_repeticao" / "fold0" / "ciclo_de_vida.json").read_text(encoding="utf-8"))
    assert lifecycle["inputs"]["holder"] is None and lifecycle["inputs"]["fold_seed"] == 11
    assert "/" not in lifecycle["service"]["store"] and "rpc_url" not in lifecycle["service"]
    assert not list(work_dir(cfg).glob("lifecycle_store_*")), "o repositório temporário deveria ser apagado"
    throughput_rows = e2_common.read_csv(p.data / "vazao.csv")
    assert len(throughput_rows) == 10 and all(int(r["n_failed"]) == 0 and int(r["n_ok"]) == 8 for r in throughput_rows)
    interval = [r for r in throughput_rows if r["mining"] == "interval"]
    assert all(float(r["tps_gas_cap"]) > 0 and int(r["block_time_ms"]) == 200 for r in interval)
    summary = json.loads((p.root / "e2_summary.json").read_text(encoding="utf-8"))
    assert summary["lifecycle"]["rates"]["revoked_rejected_rate"]["n"] == 6
    assert summary["lifecycle"]["template_sizes_bytes"] == {
        "unprotected_embedding_float32": 256, "protected_template": 8, "stored_ciphertext_with_tag": 24,
        "onchain_commitment": 32}
    checks = {c["id"]: c for c in summary["targets"]["checks"]}
    assert checks["revoked_rejected_rate"]["met"] is True and checks["gas_registerTemplate"]["met"] is True
    assert checks["throughput_sequential"]["measured"] > 0
    for table in ("renovabilidade", "latencia", "latencia_transacoes", "gas", "vazao"):
        assert (p.tables / f"{table}.tex").is_file()
    assert (p.figures / "latencia_etapas.png").is_file()

    # Retomada: uma segunda execução não sobe nó algum nem regrava as medições.
    stamp = (p.data / "operacoes_fold0.csv").stat().st_mtime_ns, (p.data / "vazao.csv").stat().st_mtime_ns
    e2_run.run(cfg, steps=["lifecycle", "throughput"], embedder_factory=embedder_for)
    assert stamp == ((p.data / "operacoes_fold0.csv").stat().st_mtime_ns, (p.data / "vazao.csv").stat().st_mtime_ns)


def test_chain_steps_fail_early_when_the_port_is_busy(cfg, chain_ready):
    import socket

    from irisauth.experiments import e2_run

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", PORT))
        server.listen(1)
        with pytest.raises(RuntimeError, match="e2.node_port"):
            e2_run.run(cfg, steps=["throughput"], force=True)
