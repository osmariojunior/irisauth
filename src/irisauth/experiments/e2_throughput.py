"""E2, variável (vi): vazão do contrato sob carga sintética no nó Hardhat local.

Mede transações confirmadas por segundo (vistas pelo cliente Python) para
``registerTemplate`` e ``logVerification``, enviadas diretamente pelo cliente do
contrato (sem CNN nem BioHash: o objetivo é a cadeia), nas configurações:

    mineração   envio                                       o que mede
    ---------   -----------------------------------------   ----------------------------------------
    automine    sequencial (1 remetente, laço fechado)      latência de uma transação por vez
    automine    concorrente (W remetentes, laço fechado)    W clientes simultâneos
    automine    concorrente em rajada (W, sem esperar)      capacidade do nó com fila cheia
    intervalo   sequencial em rajada (1 remetente)          blocos a cada T ms, vários por bloco
    intervalo   concorrente em rajada (W remetentes)        idem, com W remetentes

Com mineração por intervalo e envio em laço fechado, cada remetente teria uma
transação por bloco (vazão = W / T, por construção); por isso o intervalo só é
medido em rajada. Nesse modo o gás impõe um TETO: no máximo
``limite de gás do bloco / gás por transação`` transações a cada ``T``; a tabela traz
esse teto aproximado (``tps_gas_cap``) ao lado do valor medido. O teto não é,
necessariamente, o que limita a vazão medida: na medição do perfil completo
(18/11/2026), as duas funções ficaram em 142 a 154 tx/s, embora o gás de uma seja
cerca de 3 vezes o da outra e os tetos sejam de 315 e 903 tx/s. Ali o limite foi a
taxa de envio do cliente e do nó, e não o gás (parecer final de 18/11/2026, seção 3.3).

Latência por transação: em laço fechado, do envio ao recibo; em rajada, do envio até
o cliente observar pela primeira vez o bloco que contém a transação. Com mineração por
intervalo, a maior parte dela é a espera pelo bloco de ``T`` ms.

Limitação a declarar junto dos números: o nó Hardhat é um único processo, sem
consenso e sem rede. Em automine, os tempos são um limite inferior (melhor caso), sem
consenso, rede nem intervalo de bloco. Latência e vazão medidas nele NÃO estimam uma
rede permissionada (Besu/Fabric) nem pública; só o gás é transferível para outra rede
EVM, apenas sob a mesma tabela de gás (mesmo fork da EVM; aqui, osaka). A latência
inclui a pilha HTTP do web3.py (ver ``rpc_roundtrip_ms`` gravado em cada bloco de
medições). A vazão medida é a do cliente Python e do simulador: quem assina as
transações é o nó, com as contas desbloqueadas (``eth_sendTransaction`` em
``irisauth.chain.client``), e não o cliente (revisão de 19/11/2026, BC-7 e BC-9).

Cada combinação é repetida ``e2.throughput.repetitions`` vezes com identificadores
novos (o contrato nunca aceita duas vezes o mesmo hash de template).
"""
from __future__ import annotations

import hashlib
import logging
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.experiments import e2_common as common
from irisauth.mvp.settings import e2_settings, experiment_port

__all__ = ["CONFIGURATIONS", "build_calls", "measure", "summarize", "run", "throughput_file"]

log = logging.getLogger(__name__)

#: Configurações de envio por modo de mineração: (rótulo, mode, concorrente?, pipeline).
CONFIGURATIONS: dict[str, tuple[tuple[str, str, bool, bool], ...]] = {
    "auto": (
        ("sequential", "sequential", False, False),
        ("concurrent", "concurrent", True, False),
        ("concurrent_burst", "concurrent", True, True),
    ),
    "interval": (
        ("sequential_burst", "sequential", False, True),
        ("concurrent_burst", "concurrent", True, True),
    ),
}
SENDING_LABELS = {
    "sequential": "Sequencial (1 remetente, laço fechado)",
    "concurrent": "Concorrente (laço fechado)",
    "concurrent_burst": "Concorrente em rajada",
    "sequential_burst": "Sequencial em rajada",
}
MINING_LABELS = {"auto": "Automine", "interval": "Intervalo"}
ROW_COLUMNS = (
    "mining", "block_time_ms", "block_gas_limit", "operation", "sending", "mode", "pipeline", "workers",
    "repetition", "n_submitted", "n_ok", "n_failed", "wall_ms", "tps", "tps_gas_cap", "gas_used_total",
    "gas_per_tx", "n_blocks", "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "rpc_roundtrip_median_ms",
)


def _id32(*parts: Any) -> bytes:
    """Identificador sintético de 32 bytes (não nulo) derivado dos rótulos da medição."""
    return hashlib.sha256(("e2-vazao:" + ":".join(str(p) for p in parts)).encode("utf-8")).digest()


def build_calls(operation: str, tag: str, n_tx: int, n_users: int | None = None) -> tuple[list[tuple], list[tuple]]:
    """Chamadas sintéticas de uma medição: ``(preparação, chamadas medidas)``.

    ``registerTemplate``: ``n_tx`` usuários novos, sem preparação. ``logVerification``:
    ``n_users`` usuários são registrados antes (preparação, fora da medição) e as ``n_tx``
    verificações (com o hash vigente e ``matched = true``) percorrem esses usuários em rodízio.
    """
    if operation == "registerTemplate":
        return [], [("registerTemplate", _id32(tag, "u", i), _id32(tag, "t", i)) for i in range(int(n_tx))]
    if operation == "logVerification":
        users = max(1, min(int(n_users or n_tx), int(n_tx)))
        setup = [("registerTemplate", _id32(tag, "u", i), _id32(tag, "t", i)) for i in range(users)]
        calls = [("logVerification", _id32(tag, "u", i % users), _id32(tag, "t", i % users), True)
                 for i in range(int(n_tx))]
        return setup, calls
    raise ValueError(f"operação não suportada na medição de vazão: {operation!r}")


def measure(client, operation: str, sending: tuple[str, str, bool, bool], tag: str, n_tx: int,
            workers: int, n_users: int | None = None) -> dict:
    """Executa uma medição (um lote) e devolve a linha organizada correspondente."""
    label, mode, concurrent, pipeline = sending
    setup, calls = build_calls(operation, tag, n_tx, n_users)
    senders = max(1, min(int(workers), len(client.operators))) if concurrent else 1
    if setup:
        prepared = client.send_many(setup, mode="concurrent", workers=len(client.operators), pipeline=True)
        if prepared.n_failed:
            raise RuntimeError(f"preparação da medição falhou: {prepared.n_failed} registro(s) revertido(s)")
    batch = client.send_many(calls, mode=mode, workers=senders if concurrent else None, pipeline=pipeline)
    latencies = np.asarray(batch.latencies_ms, dtype=np.float64)
    return {
        "operation": operation,
        "sending": label,
        "mode": mode,
        "pipeline": bool(pipeline),
        "workers": batch.workers,
        "n_submitted": batch.n_submitted,
        "n_ok": batch.n_ok,
        "n_failed": batch.n_failed,
        "wall_ms": batch.wall_ms,
        "tps": batch.tps,
        "gas_used_total": batch.gas_used_total,
        "gas_per_tx": batch.gas_used_total / batch.n_ok if batch.n_ok else None,
        "n_blocks": batch.n_blocks,
        "latency_mean_ms": float(latencies.mean()) if latencies.size else None,
        "latency_median_ms": float(np.median(latencies)) if latencies.size else None,
        "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies.size else None,
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Resume as repetições: uma linha por (mineração, operação, envio) com média e desvio da vazão."""
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row["mining"]), str(row["operation"]), str(row["sending"]))
        groups.setdefault(key, []).append(row)
    out = []
    for (mining, operation, sending), items in groups.items():
        def numbers(column: str) -> list[float]:
            return [float(r[column]) for r in items if r.get(column) not in (None, "")]

        tps_mean, tps_std, n = common.mean_std(numbers("tps"))
        caps = numbers("tps_gas_cap")
        out.append({
            "mining": mining,
            "block_time_ms": items[0].get("block_time_ms"),
            "operation": operation,
            "sending": sending,
            "workers": int(float(items[0]["workers"])),
            "repetitions": n,
            "n_tx": int(float(items[0]["n_submitted"])),
            "n_failed": int(sum(numbers("n_failed"))),
            "tps_mean": tps_mean,
            "tps_std": tps_std,
            "tps_min": min(numbers("tps")) if numbers("tps") else None,
            "tps_max": max(numbers("tps")) if numbers("tps") else None,
            "tps_gas_cap": float(np.mean(caps)) if caps else None,
            "latency_median_ms": float(np.mean(numbers("latency_median_ms"))) if numbers("latency_median_ms") else None,
            "latency_p95_ms": float(np.mean(numbers("latency_p95_ms"))) if numbers("latency_p95_ms") else None,
            "n_blocks_mean": float(np.mean(numbers("n_blocks"))) if numbers("n_blocks") else None,
        })
    return out


def throughput_file(cfg):
    """``<results>/e2/dados/vazao.csv`` (uma linha por lote medido)."""
    return common.paths(cfg).data / "vazao.csv"


def run(cfg, force: bool = False) -> dict:
    """Mede a vazão em todas as configurações (retomável) e grava ``dados/vazao.csv`` e ``vazao.json``."""
    from irisauth.chain.client import load_artifact
    from irisauth.config import resolve_path
    from irisauth.mvp import runtime

    settings = e2_settings(cfg)
    thr = settings["throughput"]
    p = common.paths(cfg)
    artifact = load_artifact(resolve_path(cfg, cfg.chain.get("project_dir", "blockchain")))
    block_gas_limit = int(cfg.chain.get("block_gas_limit", 30_000_000))
    workers = int(thr["workers"])
    mining_modes = ["auto"] + (["interval"] if thr.get("interval", True) else [])
    inputs = {
        "contract_sha256": hashlib.sha256(str(artifact["deployedBytecode"]).encode("ascii")).hexdigest(),
        "n_tx": int(thr["n_tx"]),
        "repetitions": int(thr["repetitions"]),
        "workers": workers,
        "mining_modes": mining_modes,
        "interval_block_time_ms": int(thr["interval_block_time_ms"]),
        "operations": [str(o) for o in thr["operations"]],
        "block_gas_limit": block_gas_limit,
        "gas_limit": int(cfg.chain.get("gas_limit", 200000)),
    }
    csv_path = throughput_file(cfg)
    json_path = p.data / "vazao.json"
    if common.step_done(p, "vazao", inputs, [csv_path, json_path], force):
        log.info("vazão já medida; pulando")
        return common.read_json(json_path)

    watch = common.Stopwatch()
    load_before = common.load_average()
    rows: list[dict] = []
    nodes: dict[str, dict] = {}
    for mining in mining_modes:
        block_time = inputs["interval_block_time_ms"] if mining == "interval" else None
        with runtime.local_chain(
            cfg, experiment_port(cfg), mining=mining, block_time_ms=block_time,
            n_operators=max(workers, int(cfg.chain.get("n_operators", 1))),
        ) as (node, client):
            roundtrip = client.rpc_roundtrip_ms()
            nodes[mining] = {"node": client.check_connection(), "rpc_roundtrip_ms": roundtrip,
                             "block_time_ms": block_time, "operators": len(client.operators)}
            log.info("vazão: nó em %s, mineração %s%s, %d operadoras", node.rpc_url, mining,
                     f" a cada {block_time} ms" if block_time else "", len(client.operators))
            for operation in inputs["operations"]:
                for sending in CONFIGURATIONS[mining]:
                    for repetition in range(inputs["repetitions"]):
                        tag = f"{mining}:{operation}:{sending[0]}:{repetition}"
                        row = measure(client, operation, sending, tag, inputs["n_tx"], workers)
                        cap = None
                        if mining == "interval" and row["gas_per_tx"]:
                            # Uma transação entra no bloco enquanto o seu LIMITE de gás couber no que
                            # resta (limite do bloco menos o gás já usado); daí o teto aproximado.
                            per_block = (block_gas_limit - inputs["gas_limit"]) // row["gas_per_tx"] + 1
                            cap = per_block / (block_time / 1000.0)
                        row.update({
                            "mining": mining, "block_time_ms": block_time, "block_gas_limit": block_gas_limit,
                            "repetition": repetition, "tps_gas_cap": cap,
                            "rpc_roundtrip_median_ms": roundtrip["median_ms"],
                        })
                        rows.append(row)
                        log.info(
                            "  %-16s %-18s rep %d: %d tx em %.0f ms = %.1f tx/s (%d bloco(s), %d falha(s))",
                            operation, sending[0], repetition, row["n_ok"], row["wall_ms"], row["tps"],
                            row["n_blocks"], row["n_failed"],
                        )
    common.write_csv(csv_path, rows, ROW_COLUMNS)
    result = {
        "profile": str(cfg.profile),
        "inputs": inputs,
        "nodes": nodes,
        "summary": summarize(rows),
        "csv": str(csv_path),
        "load_average_before": load_before,
        "load_average_after": common.load_average(),
        "seconds": watch.seconds,
        "finished_at": common.now_iso(),
    }
    common.write_json(json_path, result)
    common.mark_step(p, "vazao", inputs, None, watch.seconds)
    return common.read_json(json_path)
