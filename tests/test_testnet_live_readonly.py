"""Leitura AO VIVO dos pontos públicos de ``configs/testnet.yaml`` (seção 7.3): desligado por padrão.

Só roda com ``IRISAUTH_LIVE_TESTS=1`` (é o único pulo aceito fora dos critérios de pronto). Para cada
rede configurada, por um guarda SEM envio (``allow_send=False``): chain ID de cada ponto, marcos
fixados, campos de regra do cabeçalho iguais a ``expected_rules`` e hash de ``finalized`` igual em
dois operadores distintos. Só leitura, sem chaves e sem carteira; no máximo 10 requisições por ponto
(conferido no próprio guarda), com o limitador da configuração (4 por segundo).
"""
from __future__ import annotations

import pytest

from irisauth.chain.rpcguard import RpcGuard
from irisauth.testnet.config import load_config
from testnet_guard import REPO_ROOT, no_real_secrets, requires_live  # noqa: F401 - fixture do vigia

pytestmark = [requires_live, pytest.mark.usefixtures("no_real_secrets")]

MAX_REQUESTS_PER_ENDPOINT = 10


@pytest.mark.parametrize("network", ["hoodi", "sepolia"])
def test_public_endpoints_answer_the_pinned_network(network):
    cfg = load_config(REPO_ROOT / "configs" / "testnet.yaml")
    if network not in cfg.networks:
        pytest.fail(f"rede {network} ausente de configs/testnet.yaml")
    net = cfg.network(network)
    options = cfg.rpc.guard_options()
    options["attempts"] = 1  # sem repetição: o teto de requisições por ponto vale de verdade
    with RpcGuard(net.guard_endpoints(), net.chain_id, allow_send=False, **options) as guard:
        report = guard.verify()
        agreement = guard.finalized_agreement()
        stats = guard.stats()
    send = report["endpoints"][net.endpoint("send").name]
    assert send["chain_id"] == net.chain_id
    assert any(item["status"] == "ok" for item in send["checkpoints"])
    assert send["head"]["rules_name"] == net.expected_rules
    assert len(set(agreement["operators"])) == 2 and agreement["hash"].startswith("0x")
    for name, item in stats["per_endpoint"].items():
        assert item["requests"] <= MAX_REQUESTS_PER_ENDPOINT, (name, item["requests"])
    assert stats["per_method"].get("eth_sendRawTransaction", 0) == 0
