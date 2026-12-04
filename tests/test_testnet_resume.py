"""Testes da retomada idempotente (seção 6.9; ``irisauth.testnet.session``, U8) no nó Hardhat local da 8548.

Entre o executor e o nó fica um intermediário HTTP que conta os métodos e pode engolir a resposta de
um ``eth_sendRawTransaction`` (o nó recebe a transação; o cliente não recebe o hash). Cobre:

- interrupção depois de assinar (linha ``SIGNED`` e bruto na área de pendentes, nada enviado) e
  depois de enviar (minerada, sem ``RECEIPT``): a retomada não duplica nem perde operação, o mesmo
  bruto é retransmitido (ou o recibo é gravado) com X9 e os nonces de cada conta ficam contíguos;
- resposta do envio perdida: decidida pelo hash local, sem segundo envio, e marcada X2;
- queda depois de promover a evidência e antes do ``RECEIPT`` de um ``logVerification``: o recibo da
  retomada traz ``decision`` (do evento ``VerificationLogged``), igual à decisão do contrato;
- oráculo positivo sem entrada no diário (cadastro aplicado na cadeia por fora): o usuário inteiro
  é pulado, com ``ANOMALY``, e a sessão termina degradada;
- ``reconcile`` sem ``--execute`` não envia nada (contado no intermediário) nem grava em ``results/``;
  com ``--execute`` retransmite o bruto e grava o recibo;
- ``unstick --burn-open`` com automine desligado consome o nonce da entrada assinada e nunca enviada,
  e o bruto antigo passa a ser rejeitado pelo nó por nonce baixo.

Um nó por vez: portas de 8545 a 8549 livres; com ``IRISAUTH_REQUIRE_NODE=1`` o pulo vira falha.
"""
from __future__ import annotations

import json
import threading
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from irisauth.chain.journal import Journal
from irisauth.chain.node import HardhatNode, NodeError
from irisauth.chain.rpcguard import RpcGuard
from irisauth.testnet import finalize as F
from irisauth.testnet import ops
from irisauth.testnet.session import RunOptions, reconcile, run_session, unstick
from test_testnet_session_local import ETH, CampaignEnv, campaign_doc
from testnet_guard import TEST_NODE_PORT, loopback_only, no_real_secrets, require_free_node_ports  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

OPTS = RunOptions(install_signals=False, pauses=False)


class _Crash(BaseException):
    """Queda simulada do processo (não é ``Exception``: nenhum ``except`` do executor a trata)."""


# ---------------------------------------------------------------------------- intermediário HTTP
class DroppingProxy:
    """Intermediário em loopback na frente do nó: conta os métodos e engole respostas de envio quando pedido."""

    def __init__(self, target: str) -> None:
        self.target = target
        self.methods: list[str] = []
        self.drop_sends: set[int] = set()  # números (1, 2, ...) dos envios cuja resposta some
        self._sends = 0
        self._lock = threading.Lock()
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002 - assinatura da biblioteca padrão
                return

            def do_POST(self):  # noqa: N802 - nome exigido pela biblioteca padrão
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                try:
                    call = json.loads(body)
                except ValueError:
                    call = {}
                calls = call if isinstance(call, list) else [call]
                drop = False
                with proxy._lock:
                    for item in calls:
                        method = str(item.get("method"))
                        proxy.methods.append(method)
                        if method == "eth_sendRawTransaction":
                            proxy._sends += 1
                            drop = drop or proxy._sends in proxy.drop_sends
                request = urllib.request.Request(proxy.target, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    answer = response.read()
                if drop:
                    self.close_connection = True  # o nó recebeu; o cliente fica sem resposta
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def count(self, method: str) -> int:
        with self._lock:
            return sum(1 for m in self.methods if m == method)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(scope="module")
def node():
    reason = require_free_node_ports()
    if reason:
        pytest.skip(reason)
    hardhat = HardhatNode(port=TEST_NODE_PORT).start()
    try:
        yield hardhat
    finally:
        hardhat.stop()


@pytest.fixture()
def proxy(node):
    made = DroppingProxy(node.rpc_url)
    try:
        yield made
    finally:
        made.close()


_BASES = iter(range(300, 1000, 10))


def resume_env(tmp_path: Path, node: HardhatNode, proxy: DroppingProxy) -> CampaignEnv:
    root = tmp_path / "raiz"
    doc = campaign_doc(root, users_per_session=2, session_times_utc=["12:00", "18:00"], session_days=1,
                       spare_sessions=0, read_samples=1, pause={"low_s": 0.0, "high_s": 0.001})
    env = CampaignEnv(root, node, next(_BASES), doc=doc, url=proxy.url)
    env.deploy(set_balances=True, fund_stages=())
    return env


def crash_on_send(number: int, *, after_send: bool):
    """``RpcGuard.send_raw`` que cai na chamada ``number`` (antes ou depois de o nó receber o bruto)."""
    original = RpcGuard.send_raw
    calls = {"n": 0}

    def patched(self, raw, **kwargs):
        calls["n"] += 1
        if calls["n"] == number:
            if after_send:
                original(self, raw, **kwargs)
            raise _Crash()
        return original(self, raw, **kwargs)

    return patched


def session_ops(env: CampaignEnv, index: int = 0) -> list[str]:
    session = env.plan["sessions"][index]
    return [s["op_id"] for user in (*session["warmup"], *session["users"]) for s in user["steps"]]


def assert_no_duplicates_and_contiguous_nonces(env: CampaignEnv, op_ids: list[str]) -> dict[str, dict]:
    entries = env.entries()
    signed = Counter(e["op_id"] for e in entries if e["event"] == "SIGNED")
    assert all(signed[op] == 1 for op in op_ids), {op: signed[op] for op in op_ids if signed[op] != 1}
    receipts = {e["op_id"]: e for e in entries if e["event"] == "RECEIPT"}
    assert all(receipts[op]["status"] == 1 for op in op_ids)
    by_sender: dict[str, list[int]] = {}
    for entry in entries:
        if entry["event"] == "SIGNED":
            by_sender.setdefault(entry["sender"], []).append(entry["nonce"])
    for nonces in by_sender.values():
        ordered = sorted(nonces)
        assert ordered == list(range(ordered[0], ordered[0] + len(ordered))), ordered
    return receipts


# ---------------------------------------------------------------------------- interrupções
@pytest.mark.parametrize("after_send", [False, True], ids=["depois_de_assinar", "depois_de_enviar"])
def test_interrupted_session_resumes_without_duplicating_or_losing_operations(tmp_path, node, proxy, monkeypatch,
                                                                              after_send):
    env = resume_env(tmp_path, node, proxy)
    sends_before = proxy.count("eth_sendRawTransaction")
    with monkeypatch.context() as patch:
        patch.setattr(RpcGuard, "send_raw", crash_on_send(5, after_send=after_send))
        with env.context() as ctx, pytest.raises(_Crash):
            run_session(ctx, 0, options=OPTS)
    crashed = session_ops(env)[4]
    open_now = F.open_operations(env.network_dir)
    assert [op["op_id"] for op in open_now] == [crashed]
    wal = env.cfg.path("wal") / "local" / "braco" / "wal" / f"{open_now[0]['tx_hashes'][0]}.json"
    assert wal.is_file()  # o bruto está na área de pendentes, fora de results/
    with env.context() as ctx:
        summary = run_session(ctx, 0, resume=True, options=OPTS)
    assert not summary["degraded"] and [u["status"] for u in summary["users"]] == ["completo"] * 3
    receipts = assert_no_duplicates_and_contiguous_nonces(env, session_ops(env))
    assert receipts[crashed].get("resumed") is True and "X9" in receipts[crashed]["marks"]
    total = len(session_ops(env))
    assert proxy.count("eth_sendRawTransaction") - sends_before == total  # cada operação saiu uma única vez
    assert F.open_operations(env.network_dir) == []
    record = json.loads((env.network_dir / "sessoes" / "s00" / "sessao.json").read_text(encoding="utf-8"))
    assert record["reason"] == "fim"


def test_lost_send_response_is_decided_by_the_local_hash_without_a_second_send(tmp_path, node, proxy):
    env = resume_env(tmp_path, node, proxy)
    sends_before = proxy.count("eth_sendRawTransaction")
    proxy.drop_sends = {sends_before + 7}
    with env.context() as ctx:
        summary = run_session(ctx, 0, options=OPTS)
    assert not summary["degraded"]
    assert_no_duplicates_and_contiguous_nonces(env, session_ops(env))
    assert proxy.count("eth_sendRawTransaction") - sends_before == len(session_ops(env))
    lost = session_ops(env)[6]
    sent = [e for e in env.journal("s00") if e["event"] == "SENT" and e["op_id"] == lost]
    assert len(sent) == 1 and str(sent[0]["rpc_error"]).startswith("Rpc")  # o nó recebeu; a resposta sumiu
    receipt = next(e for e in env.journal("s00") if e["event"] == "RECEIPT" and e["op_id"] == lost)
    assert "X2" in receipt["marks"]


def crash_after_promote(op_id: str):
    """``Journal.promote`` que cai logo depois de promover a evidência de ``op_id`` (antes do ``RECEIPT``)."""
    original = Journal.promote

    def patched(self, tx_hash, receipt, header, **kwargs):
        written = original(self, tx_hash, receipt, header, **kwargs)
        record = self.index.op(op_id) or {}
        if tx_hash.lower() in [str(h).lower() for h in record.get("tx_hashes") or []]:
            raise _Crash()
        return written

    return patched


def test_receipt_written_on_resume_after_promote_keeps_the_decision(tmp_path, node, proxy, monkeypatch):
    env = resume_env(tmp_path, node, proxy)
    session = env.plan["sessions"][0]
    steps = [s for user in (*session["warmup"], *session["users"]) for s in user["steps"]]
    target = next(s for s in steps if s["function"] == "logVerification" and s.get("expected_decision") is not None)
    with monkeypatch.context() as patch:
        patch.setattr(Journal, "promote", crash_after_promote(target["op_id"]))
        with env.context() as ctx, pytest.raises(_Crash):
            run_session(ctx, 0, options=OPTS)
    [open_op] = F.open_operations(env.network_dir)
    assert open_op["op_id"] == target["op_id"]
    wal = env.cfg.path("wal") / "local" / "braco" / "wal" / f"{open_op['tx_hashes'][0]}.json"
    assert not wal.exists()  # a evidência já foi promovida: a retomada reconstrói a operação sem o bruto
    with env.context() as ctx:
        summary = run_session(ctx, 0, resume=True, options=OPTS)
    assert not summary["degraded"]
    receipt = next(e for e in env.entries() if e["event"] == "RECEIPT" and e["op_id"] == target["op_id"])
    assert receipt["resumed"] is True and receipt["marks"] == ["X9"] and receipt["status"] == 1
    assert "decision" in receipt and receipt["decision"] is bool(target["expected_decision"])
    assert "revert_reason" not in receipt
    assert not [e for e in env.journal("s00") if e["event"] == "ANOMALY"]
    assert_no_duplicates_and_contiguous_nonces(env, session_ops(env))


def test_oracle_positive_without_journal_entry_skips_the_whole_user(tmp_path, node, proxy, monkeypatch):
    env = resume_env(tmp_path, node, proxy)
    with monkeypatch.context() as patch:
        patch.setattr(RpcGuard, "send_raw", crash_on_send(3, after_send=True))
        with env.context() as ctx, pytest.raises(_Crash):
            run_session(ctx, 0, options=OPTS)
    victim = env.plan["sessions"][0]["users"][1]
    step1 = victim["steps"][0]
    other = env.root / "area" / "results" / "local" / "fora"
    with ops.open_context(env.cfg, "local", execute=True, wallet=env.wallet, network_dir=other, plan=env.plan,
                          local_url=node.rpc_url, deployment_file=env.network_dir / "implantacao.json",
                          out=lambda _t: None) as ctx:
        journal = ctx.open_journal("fora")
        client = ctx.build_client(ctx.build_sender(journal))
        holder = step1["args"][2]
        with client.intent(op_id="fora:cadastro", timed=False):
            client.register(step1["args"][0], step1["args"][1], sender=env.wallet.operators[0],
                            holder=None if int(holder, 16) == 0 else holder)
    env.set_balance(env.wallet.operators[0], 100 * ETH)  # as taxas pagas por fora não contam como saída (A16)
    with env.context() as ctx:
        summary = run_session(ctx, 0, resume=True, options=OPTS)
    assert summary["degraded"]
    statuses = {u["user"]: u["status"] for u in summary["users"]}
    assert statuses[victim["user"]] == "pulado_anomalia"
    assert [s for u, s in statuses.items() if u != victim["user"]] == ["completo", "completo"]
    entries = env.journal("s00")
    anomaly = [e for e in entries if e["event"] == "ANOMALY"]
    assert len(anomaly) == 1 and anomaly[0]["kind"] == "oraculo_positivo_sem_diario" and anomaly[0]["op_id"] == step1["op_id"]
    victim_ops = {s["op_id"] for s in victim["steps"]}
    assert not [e for e in env.entries() if e["event"] == "SIGNED" and e["op_id"] in victim_ops]
    end = [e for e in entries if e["event"] == "SESSION_END"][-1]
    assert end["degraded"] is True and end["anomalies"] == 1


def test_reconcile_without_execute_sends_nothing_and_with_execute_rebroadcasts(tmp_path, node, proxy, monkeypatch):
    env = resume_env(tmp_path, node, proxy)
    with monkeypatch.context() as patch:
        patch.setattr(RpcGuard, "send_raw", crash_on_send(2, after_send=False))
        with env.context() as ctx, pytest.raises(_Crash):
            run_session(ctx, 0, options=OPTS)
    crashed = session_ops(env)[1]
    sends = proxy.count("eth_sendRawTransaction")
    sessions_before = sorted(p.name for p in (env.network_dir / "sessoes").iterdir())
    with env.context(execute=False, lock=False) as ctx:
        report = reconcile(ctx, execute=False)
    assert [(a["op_id"], a["action"]) for a in report["actions"]] == [(crashed, "retransmitir")]
    assert report["anomalies"] == [] and proxy.count("eth_sendRawTransaction") == sends
    assert sorted(p.name for p in (env.network_dir / "sessoes").iterdir()) == sessions_before  # nada gravado
    with env.context() as ctx:
        done = reconcile(ctx, execute=True)
    assert [w["op_id"] for w in done["waited"]] == [crashed] and done["waited"][0]["status"] == 1
    assert proxy.count("eth_sendRawTransaction") == sends + 1
    retomada = [p for p in (env.network_dir / "sessoes").iterdir() if p.name.startswith("x-retomada-")]
    assert len(retomada) == 1
    events = env.journal(retomada[0].name)
    assert [e["event"] for e in events if e.get("op_id") == crashed][:2] == ["REBROADCAST", "SENT"]
    receipt = next(e for e in events if e["event"] == "RECEIPT" and e["op_id"] == crashed)
    assert "X9" in receipt["marks"]
    assert F.open_operations(env.network_dir) == []
    with env.context() as ctx:
        summary = run_session(ctx, 0, resume=True, options=OPTS)
    assert not summary["degraded"]
    assert_no_duplicates_and_contiguous_nonces(env, session_ops(env))


def test_unstick_burn_open_consumes_the_nonce_of_a_signed_never_sent_entry(tmp_path, node, proxy, monkeypatch):
    env = resume_env(tmp_path, node, proxy)
    with monkeypatch.context() as patch:
        patch.setattr(RpcGuard, "send_raw", crash_on_send(2, after_send=False))
        with env.context() as ctx, pytest.raises(_Crash):
            run_session(ctx, 0, options=OPTS)
    [entry] = F.open_operations(env.network_dir)
    wal = env.cfg.path("wal") / "local" / "braco" / "wal" / f"{entry['tx_hashes'][0]}.json"
    old_raw = json.loads(wal.read_text(encoding="utf-8"))["raw"]
    node.set_automine(False)
    node.set_interval_mining(100)
    try:
        with env.context() as ctx:
            result = unstick(ctx, burn_open=True, timeout_s=30)
    finally:
        node.set_interval_mining(0)
        node.set_automine(True)
    assert len(result["results"]) == 1 and result["results"][0]["status"] == 1
    assert result["results"][0]["nonce"] == entry["nonce"]
    events = [e for e in env.entries() if e.get("op_id") in (entry["op_id"], result["results"][0]["op_id"])]
    burned = [e for e in events if e["event"] == "BURNED"]
    assert len(burned) == 1 and burned[0]["nonce"] == entry["nonce"]
    burn_signed = next(e for e in events if e["event"] == "SIGNED" and e.get("burns") == entry["op_id"])
    assert burn_signed["op_id"] == f"burn:{entry['sender']}:{entry['nonce']}" and burn_signed["value_wei"] == 0
    assert burn_signed["to"] == burn_signed["sender"]
    assert not wal.exists()
    with pytest.raises(NodeError, match="(?i)nonce"):
        node.rpc("eth_sendRawTransaction", [old_raw])  # o bruto antigo é rejeitado por nonce baixo
    assert F.open_operations(env.network_dir) == []
    with env.context() as ctx:
        summary = run_session(ctx, 0, resume=True, options=OPTS)
    statuses = [u["status"] for u in summary["users"]]
    assert statuses[0] == "abandonado" and statuses[1:] == ["completo", "completo"]
