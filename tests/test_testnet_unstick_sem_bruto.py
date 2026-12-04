"""Retomada sem o bruto antigo na área de pendentes (INV-97) e a trava A16 no caminho da retomada.

Caso da restauração (``docs/testnet.md``, seção 9, passo 7): a cópia de segurança não leva
``artifacts/testnet/<rede>/wal/`` (trava B7), e uma operação assinada volta sem o bruto. Tudo roda
pela linha de comando em processo (``irisauth.testnet.cli.main``), contra a rede pública FALSA de
``tests/test_testnet_cli.py`` (Hoodi, chain ID 560048, três operadores e duas sondas de mainnet em
loopback; mnemônico sorteado no teste e nunca abastecido em rede alguma), sem nó Hardhat e sem
internet. A queda do processo é simulada em ``RpcGuard.send_raw`` durante ``fund --stage d0``.

1. Assinada e nunca enviada (queda antes do envio), bruto apagado: ``status`` lista a entrada em
   aberto (código 4); ``reconcile`` sem ``--execute`` relata ``bruto_ausente`` (código 2) e
   ``reconcile --execute`` para antes de enviar (código 2); ``unstick`` sem ``--burn-open`` não envia
   e aponta ``--burn-open``; ``unstick --burn-open --execute`` envia UMA autotransferência de valor
   zero da mesma conta, com o mesmo nonce e as taxas da cotação do momento (sem o bruto, não há taxa
   antiga a superar), grava ``BURNED`` e fecha a entrada; o abastecimento segue com ``op_id`` novo.
2. Enviada e minerada sem a linha ``RECEIPT`` (queda depois do envio), bruto apagado:
   ``unstick --burn-open`` não envia nada (a transação está na cadeia); ``reconcile`` sem
   ``--execute`` relata ``gravar_recibo``, mas ``reconcile --execute`` e ``fund --execute`` param
   com erro (código 1), porque gravar o recibo exige levar o bruto para ``raw/`` da sessão
   (``Journal.promote``) e o bruto não está em lugar nenhum. A entrada fica em aberto e ``status``
   sai com 4. Com o mesmo bruto de volta na área de pendentes, ``reconcile --execute`` grava o
   recibo, com X9.
3. A trava A16 roda no pré-voo, ANTES da retomada, e a taxa de uma transação minerada sem
   ``RECEIPT`` não está nos diários (aqui a queda comum, com o bruto na área de pendentes): acima
   da tolerância, todo ``--execute`` recusa com código 2, inclusive ``reconcile`` e ``unstick``, e
   cada recusa vira uma linha ``recusa`` na âncora; o subcomando ``preflight`` (que não envia, mas
   grava observação de saldo quando chega ao invariante) para antes, na entrada em aberto, sem rodar
   o invariante. O teste
   reduz o piso da tolerância (10^14 wei no código) para 10^13 wei, para que a taxa de uma
   transferência do servidor falso (cerca de 2,7 × 10^13 wei) o ultrapasse; a ordem entre pré-voo e
   retomada é a do código. Depois, o procedimento manual da seção 4.5 de ``docs/testnet.md``: a linha
   de decisão em ``DESVIOS.md`` e uma observação de saldo acrescentada à âncora, cópia da última
   recusa com outro ``status``, destravam a retomada, e o pré-voo seguinte fecha com diferença zero.

O arquivo fixa o comportamento do código da cópia ``execucoes/2026-11-19_1015_testnet-2`` (em
19/11/2026, ``src/irisauth/testnet/``, ``src/irisauth/chain/`` e ``configs/testnet.yaml`` não diferem
dela) e não altera nenhum módulo. O caso 3 descreve um limite do desenho, não o aprova.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from eth_account import Account
from eth_account.typed_transactions import TypedTransaction
from eth_utils import to_checksum_address
from hexbytes import HexBytes

from irisauth.chain.journal import load_network_entries
from irisauth.chain.rpcguard import RpcGuard
from irisauth.testnet import finalize as F
from irisauth.testnet import preflight as P
from irisauth.testnet.protocol import append_deviation, read_deviations
from test_testnet_cli import HOODI, Scenario
from testnet_guard import loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")


class _Crash(BaseException):
    """Queda simulada do processo (não é ``Exception``: nenhum ``except Exception`` do executor a trata)."""


@pytest.fixture()
def scenario(tmp_path, monkeypatch, no_real_secrets):  # noqa: F811 - fixture do vigia
    made = Scenario(tmp_path, monkeypatch, no_real_secrets)
    made.prepared()  # pin-artifact, plan e freeze na área de ensaio
    try:
        yield made
    finally:
        made.close()


# ---------------------------------------------------------------------------- apoio
def deployed(scenario: Scenario) -> Scenario:
    """Fumaça de envio e implantação: com o registro de implantação, fund, reconcile e unstick aceitam --execute."""
    for argv in (("smoke-send",), ("deploy", "--confirm-owner", scenario.wallet.owner)):
        code, out, err = scenario.execute(*argv)
        assert code == 0, (argv, out, err)
    return scenario


def crash_on_first_send(*, after_send: bool):
    """``RpcGuard.send_raw`` que cai na primeira chamada, antes ou depois de o servidor receber o bruto."""
    original = RpcGuard.send_raw
    calls = {"n": 0}

    def patched(self, raw, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            if after_send:
                original(self, raw, **kwargs)
            raise _Crash()
        return original(self, raw, **kwargs)

    return patched


def crashed_fund(scenario: Scenario, monkeypatch, *, after_send: bool,
                 drop_raw: bool = True) -> tuple[dict, Path, bytes]:
    """``fund --stage d0`` que cai no primeiro envio; devolve a entrada em aberto, o arquivo do bruto e o conteúdo.

    Com ``drop_raw`` o arquivo do bruto é apagado, como numa restauração da cópia de segurança.
    """
    cfg = scenario.cfg()
    sent = scenario.net.sent()
    with monkeypatch.context() as patch:
        patch.setattr(RpcGuard, "send_raw", crash_on_first_send(after_send=after_send))
        code, _out, _err = scenario.execute("fund", "--stage", "d0")
    assert code == 1  # queda: código de erro, nada além do primeiro bruto
    assert scenario.net.sent() == sent + (1 if after_send else 0)
    [entry] = F.open_operations(cfg.network_dir("hoodi"))
    assert entry["op_id"].startswith("fund:d0:") and entry["op_id"].endswith(":1")
    raw = cfg.wal_dir("hoodi") / f"{entry['tx_hashes'][0].lower()}.json"
    assert raw.is_file()  # escrita antecipada: o bruto foi para a área de pendentes antes do envio
    content = raw.read_bytes()
    if drop_raw:
        raw.unlink()  # restauração da cópia de segurança: a área de pendentes não vem junto (B7)
    return entry, raw, content


def network_entries(scenario: Scenario) -> list[dict]:
    return load_network_entries(scenario.cfg().network_dir("hoodi"))


def signed_line(entries: list[dict], op_id: str) -> dict:
    return next(e for e in entries if e["event"] == "SIGNED" and e["op_id"] == op_id)


def sent_raws(scenario: Scenario) -> list[str]:
    """Brutos recebidos pelos dois pontos que aceitam envio, na ordem de chegada."""
    found = [(item["n"], item["params"][0]) for fake in (scenario.net.send, scenario.net.fallback)
             for item in fake.requests if item["method"] == "eth_sendRawTransaction"]
    return [raw for _n, raw in sorted(found)]


def anchor_file(scenario: Scenario) -> Path:
    return scenario.root / "area" / "deployments" / "hoodi.anchor.jsonl"


def anchor_statuses(scenario: Scenario) -> list[str]:
    return [line["status"] for line in P.read_anchors(anchor_file(scenario))]


# ---------------------------------------------------------------------------- 1. assinada e nunca enviada
def test_burn_open_without_the_old_raw_consumes_the_nonce_and_funding_resumes(scenario, monkeypatch):
    deployed(scenario)
    owner = to_checksum_address(scenario.wallet.owner)
    entry, _raw, _content = crashed_fund(scenario, monkeypatch, after_send=False)
    op_id, nonce = entry["op_id"], int(entry["nonce"])
    assert to_checksum_address(entry["sender"]) == owner
    assert scenario.net.send.account(owner)["nonce"] == nonce  # nonce ainda livre na cadeia
    sent = scenario.net.sent()

    code, out, _err = scenario.run("status", "--network", "hoodi")
    assert code == 4 and f"EM ABERTO: {op_id}" in out

    code, out, _err = scenario.run("reconcile", "--network", "hoodi")
    assert code == 2 and f"ANOMALIA {op_id}: bruto_ausente" in out
    code, _out, err = scenario.execute("reconcile")
    assert code == 2 and "bruto_ausente" in err  # a retomada para antes de enviar qualquer coisa
    assert scenario.net.sent() == sent

    code, out, err = scenario.execute("unstick")
    assert code == 0, (out, err)
    assert f"{op_id}: bruto ausente da área de pendentes; use unstick --burn-open" in out
    assert scenario.net.sent() == sent

    time.sleep(1.1)  # o diário avulso x-desbloqueio-<UTC> tem resolução de segundo
    code, out, err = scenario.execute("unstick", "--burn-open")
    assert code == 0, (out, err)
    assert f"nonce {nonce} de {owner} consumido" in out
    assert scenario.net.sent() == sent + 1
    burn_raw = sent_raws(scenario)[-1]
    tx = TypedTransaction.from_bytes(HexBytes(burn_raw)).as_dict()
    assert Account.recover_transaction(burn_raw) == owner
    assert int(tx["chainId"]) == HOODI and int(tx["nonce"]) == nonce
    assert to_checksum_address(bytes(tx["to"])) == owner and int(tx["value"]) == 0 and bytes(tx["data"]) == b""
    assert scenario.net.send.account(owner)["nonce"] == nonce + 1

    entries = network_entries(scenario)
    burn_id = f"burn:{owner}:{nonce}"
    burn = signed_line(entries, burn_id)
    assert burn["burns"] == op_id and burn["value_wei"] == 0 and to_checksum_address(burn["to"]) == owner
    old = signed_line(entries, op_id)
    # sem o bruto antigo, a queima usa a cotação do momento: não há taxa antiga a superar
    assert burn["max_fee_per_gas_wei"] == old["max_fee_per_gas_wei"]
    assert burn["max_priority_fee_per_gas_wei"] == old["max_priority_fee_per_gas_wei"]
    receipt = next(e for e in entries if e["event"] == "RECEIPT" and e["op_id"] == burn_id)
    burned = [e for e in entries if e["event"] == "BURNED"]
    assert receipt["status"] == 1 and len(burned) == 1
    assert burned[0]["op_id"] == op_id and int(burned[0]["nonce"]) == nonce
    assert burned[0]["burn_tx_hash"] == receipt["tx_hash"]
    sessions = {e["session"] for e in entries if e["op_id"] in (op_id, burn_id) and e["event"] in ("SIGNED", "BURNED")}
    assert any(s.startswith("x-desbloqueio-") for s in sessions)
    assert F.open_operations(scenario.cfg().network_dir("hoodi")) == []
    code, out, _err = scenario.run("status", "--network", "hoodi")
    assert code == 0 and "entradas em aberto: 0" in out

    # o abastecimento retoma com op_id novo para o mesmo papel; a operação queimada não é reassinada
    role = op_id.split(":")[2]
    code, out, err = scenario.execute("fund", "--stage", "d0")
    assert code == 0, (out, err)
    entries = network_entries(scenario)
    again = f"fund:d0:{role}:2"
    assert next(e for e in entries if e["event"] == "RECEIPT" and e["op_id"] == again)["status"] == 1
    assert sum(1 for e in entries if e["event"] == "SIGNED" and e["op_id"] == op_id) == 1
    assert F.open_operations(scenario.cfg().network_dir("hoodi")) == []
    assert "recusa" not in anchor_statuses(scenario)  # a taxa da queima está no diário (A16)


# ---------------------------------------------------------------------------- 2. minerada sem RECEIPT
def test_mined_entry_without_raw_is_not_burned_and_blocks_every_resume_until_the_raw_returns(scenario, monkeypatch):
    deployed(scenario)
    entry, raw, content = crashed_fund(scenario, monkeypatch, after_send=True)
    op_id = entry["op_id"]
    sent = scenario.net.sent()

    code, out, err = scenario.execute("unstick", "--burn-open")
    assert code == 0, (out, err)
    assert "nada a desbloquear" in out and scenario.net.sent() == sent  # a transação já está na cadeia
    assert not [e for e in network_entries(scenario) if e["event"] == "BURNED"]

    # o relato vê a transação minerada; gravar o recibo exige levar o bruto para raw/ da sessão
    code, out, _err = scenario.run("reconcile", "--network", "hoodi")
    assert code == 0 and f"{op_id}: gravar_recibo" in out
    for argv in (("reconcile",), ("fund", "--stage", "d0")):
        code, _out, err = scenario.execute(*argv)
        assert code == 1 and "ausente da área de pendentes e de raw/ das sessões da rede" in err, (argv, err)
    assert scenario.net.sent() == sent
    assert [op["op_id"] for op in F.open_operations(scenario.cfg().network_dir("hoodi"))] == [op_id]
    code, out, _err = scenario.run("status", "--network", "hoodi")
    assert code == 4 and f"EM ABERTO: {op_id}" in out

    # com o mesmo bruto de volta na área de pendentes (por exemplo, de uma cópia da pasta wal/), a retomada grava o recibo
    raw.write_bytes(content)
    code, out, err = scenario.execute("reconcile")
    assert code == 0, (out, err)
    assert scenario.net.sent() == sent
    receipt = next(e for e in network_entries(scenario) if e["event"] == "RECEIPT" and e["op_id"] == op_id)
    assert receipt["status"] == 1 and receipt["resumed"] is True and "X9" in receipt["marks"]
    assert F.open_operations(scenario.cfg().network_dir("hoodi")) == []


# ---------------------------------------------------------------------------- 3. trava A16 antes da retomada
def test_unrecorded_receipt_above_tolerance_blocks_every_execute_until_a_recorded_new_base(scenario, monkeypatch):
    monkeypatch.setattr(P, "TOLERANCE_FLOOR_WEI", 10**13)  # ver o docstring do módulo
    deployed(scenario)
    entry, _raw, _content = crashed_fund(scenario, monkeypatch, after_send=True, drop_raw=False)  # queda comum
    op_id = entry["op_id"]
    [tx_hash] = entry["tx_hashes"]
    mined = scenario.net.send.header("latest")
    receipt = scenario.net.send._receipts[tx_hash.lower()]  # noqa: SLF001 - recibo guardado pelo servidor falso
    fee = int(receipt["gasUsed"], 16) * int(receipt["effectiveGasPrice"], 16)
    assert 10**13 < fee < 10**14  # acima do piso reduzido, abaixo do piso real
    sent = scenario.net.sent()

    # o relato sem --execute não passa pelo pré-voo: mostra que a operação foi minerada
    code, out, _err = scenario.run("reconcile", "--network", "hoodi")
    assert code == 0 and f"{op_id}: gravar_recibo" in out
    for argv in (("reconcile",), ("unstick", "--burn-open")):
        code, _out, err = scenario.execute(*argv)
        assert code == 2 and "invariante de saldo (A16)" in err, (argv, err)
    assert scenario.net.sent() == sent
    lines = P.read_anchors(anchor_file(scenario))
    assert [line["status"] for line in lines[-3:]] == ["ok", "recusa", "recusa"]  # a recusa não vira base
    # o subcomando preflight (sem envio) para antes, na entrada em aberto, e não roda o invariante nem grava observação
    code, out, _err = scenario.run("preflight", "--network", "hoodi")
    assert code == 2 and "pendencias" in out
    assert len(P.read_anchors(anchor_file(scenario))) == len(lines)
    refused = lines[-1]
    assert refused["delta_wei"] == -fee and int(refused["block"]) >= int(mined["number"], 16)
    assert [e for e in F.open_operations(scenario.cfg().network_dir("hoodi"))] != []

    # procedimento manual (docs/testnet.md, seção 4.5): decisão em DESVIOS.md, depois a nova base na âncora
    cfg = scenario.cfg()
    decision = append_deviation(
        cfg, "a16_nova_base",
        f"queda de {-refused['delta_wei']} wei explicada pela taxa de {op_id}, minerada sem RECEIPT no diário; "
        f"nova base no bloco {refused['block']}",
        data={"network": "hoodi", "op_id": op_id, "block": int(refused["block"]), "delta_wei": int(refused["delta_wei"])},
    )
    assert read_deviations(cfg)[-1]["kind"] == "a16_nova_base"
    base = dict(refused, status="base_por_decisao", reason="decisao_humana", desvio_ts=decision["ts"])
    with anchor_file(scenario).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(base, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")

    code, out, err = scenario.execute("reconcile")
    assert code == 0, (out, err)
    assert scenario.net.sent() == sent
    recorded = next(e for e in network_entries(scenario) if e["event"] == "RECEIPT" and e["op_id"] == op_id)
    assert recorded["resumed"] is True and "X9" in recorded["marks"]
    assert F.open_operations(cfg.network_dir("hoodi")) == []
    code, _out, _err = scenario.run("preflight", "--network", "hoodi")
    assert code == 0
    last = P.read_anchors(anchor_file(scenario))[-1]
    assert last["status"] == "ok" and last["delta_wei"] == 0
