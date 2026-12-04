"""Canário de segredos (U7): campanha miniatura pela linha de comando e busca dos segredos em TUDO o que saiu.

Parametrizado nos dois modos da dona: i=0 do mnemônico, e chave própria sorteada no teste e gravada no
arquivo sintético. O mnemônico também é sorteado no teste, lido por ``Wallet.from_env_file`` do arquivo
sintético (``IRISAUTH_TESTNET_ENV_FILE``), e a URL de RPC do arquivo traz uma chave falsa no caminho
(``private_rpc_network: hoodi``: o ponto com chave assume o envio). Contra o servidor falso que
responde 560048 e os marcos fixados, roda ``wallet --read-secrets --write-addresses``, ``pin-artifact``,
``plan``, ``freeze``, ``dry-run``, ``preflight``, ``smoke-send``, ``deploy``, ``fund``, ``sweep``,
``backup`` (sem carteira) e um comando que falha. Depois procura a frase inteira do mnemônico
(espaços e caixa normalizados), as chaves privadas das oito contas e a da dona (com e sem ``0x``) e a
chave da URL em: todo arquivo gravado (resultados, diários, ``rpc.jsonl``, evidência bruta, área de
pendentes, registros, âncora, artefato fixado e o ``testnet_addresses.json`` sintético regravado), o
``.tar`` da cópia de segurança e o ``.tar.sha256`` dele (o arquivo inteiro e cada membro do ``.tar``,
lido por ``tarfile``), a saída e os erros de cada comando, os registros de log (nível DEBUG) e o
``repr`` da carteira.

Desvio registrado do requisito 6 da nota da conta dona ("testes usam apenas as chaves padrão do
Hardhat"): o canário usa segredos sorteados no próprio teste, nunca abastecidos, que não saem do
processo; com as chaves do Hardhat o teste não discriminaria.
"""
from __future__ import annotations

import logging
import os
import re
import tarfile

import pytest
from eth_account import Account

from irisauth.chain import wallet as W
from irisauth.testnet import ops
from test_testnet_cli import HOODI, Scenario
from testnet_guard import loopback_only, no_real_secrets  # noqa: F401 - fixtures do vigia

pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

Account.enable_unaudited_hdwallet_features()


def secrets_of(scenario: Scenario) -> list[str]:
    words = " ".join(scenario.mnemonic.split()).lower()
    found = [words, scenario.url_key]
    for index in range(8):
        key = Account.from_mnemonic(scenario.mnemonic, account_path=f"m/44'/60'/0'/0/{index}").key.hex()
        key = key[2:] if key.startswith("0x") else key
        found += [key.lower(), "0x" + key.lower()]
    if scenario.owner_key:
        key = scenario.owner_key[2:].lower()
        found += [key, "0x" + key]
    return [item for item in found if item]


def leaks(text: str, secrets: list[str]) -> list[str]:
    normalized = " ".join(text.split()).lower()
    hex_only = re.sub(r"[^0-9a-fx]", "", text.lower())
    out = []
    for secret in secrets:
        if secret in normalized or (" " not in secret and secret in hex_only and len(secret) >= 64):
            out.append(secret[:6] + "…")
    return out


@pytest.mark.parametrize("own_key", [False, True], ids=["dona_i0_mnemonico", "dona_chave_propria"])
def test_no_secret_reaches_any_output(tmp_path, monkeypatch, no_real_secrets, caplog, own_key):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    made = Scenario(tmp_path, monkeypatch, no_real_secrets, own_key=own_key,
                    rpc_url_key="canario" + os.urandom(12).hex())
    try:
        monkeypatch.setattr(ops, "_terminal_confirm", lambda text: True)
        texts: list[str] = []

        def run(*argv: str, expect: int = 0) -> None:
            code, out, err = made.run(*argv)
            texts.extend([out, err])
            assert code == expect, (argv, code, out, err)

        def execute(*argv: str) -> None:
            run(*argv, "--execute", "--confirm-chain-id", str(HOODI), "--scratch-area")

        run("wallet", "--network", "hoodi", "--read-secrets", "--write-addresses")
        assert W.PublicWallet.from_addresses_file(made.addresses_file).owner == made.wallet.owner
        run("pin-artifact")
        run("plan", "--network", "hoodi")
        run("freeze")
        run("dry-run", "--network", "hoodi", "--detail")
        run("preflight", "--network", "hoodi")
        execute("smoke-send", "--network", "hoodi", "--stamp-protocol")
        execute("deploy", "--network", "hoodi", "--confirm-owner", made.wallet.owner)
        execute("fund", "--network", "hoodi", "--stage", "d0")
        execute("sweep", "--network", "hoodi")
        backup_dir = tmp_path / "copia_de_seguranca"  # fora da raiz: varrida à parte, abaixo
        run("backup", "--to", str(backup_dir))
        made.net.send.set_chain_id(1)  # um comando que falha também não pode vazar nada
        code, out, err = made.run("fund", "--network", "hoodi", "--stage", "d1", "--execute", "--confirm-chain-id",
                                  str(HOODI), "--scratch-area")
        texts.extend([out, err])
        assert code == 2

        # o ponto com chave (arquivo de segredos) recebeu o envio, e a chave não saiu do processo
        assert any(made.url_key in path for path in made.net.send.paths)
        assert made.net.sent() >= 2 + 5
        secrets = secrets_of(made)
        assert len(secrets) >= 17
        files = [p for p in made.root.rglob("*") if p.is_file() and not p.is_symlink()
                 and "blockchain" not in p.relative_to(made.root).parts]
        names = {p.name for p in files}
        assert {"journal.jsonl", "rpc.jsonl", "txs.jsonl", "hoodi.json", "hoodi.anchor.jsonl",
                "testnet_addresses.json", "plano.json", "PROTOCOLO.json"} <= names
        offenders = {}
        for path in files:
            if path.resolve() == made.env_file.resolve():
                continue  # o próprio arquivo sintético de segredos
            found = leaks(path.read_bytes().decode("utf-8", "replace"), secrets)
            if found:
                offenders[str(path.relative_to(made.root))] = found
        assert offenders == {}
        # cópia de segurança: o .tar inteiro (bytes), cada membro dele e o .tar.sha256
        tars = sorted(backup_dir.glob("irisauth-testnet-*.tar"))
        assert len(tars) == 1 and (backup_dir / f"{tars[0].name}.sha256").is_file()
        assert sorted(p.name for p in backup_dir.iterdir()) == [tars[0].name, f"{tars[0].name}.sha256"]
        for path in backup_dir.iterdir():
            assert leaks(path.read_bytes().decode("utf-8", "replace"), secrets) == [], path.name
        members = 0
        with tarfile.open(tars[0]) as archive:
            for member in archive.getmembers():
                assert not member.issym() and not member.islnk(), member.name
                assert "secrets" not in member.name.split("/"), member.name
                if not member.isfile():
                    continue
                handle = archive.extractfile(member)
                assert handle is not None
                found = leaks(handle.read().decode("utf-8", "replace"), secrets)
                assert found == [], (member.name, found)
                members += 1
        assert members > 0
        assert leaks("\n".join(texts), secrets) == []
        assert leaks("\n".join(record.getMessage() for record in caplog.records), secrets) == []
        assert leaks(caplog.text, secrets) == []
        assert leaks(repr(made.wallet) + str(made.wallet), secrets) == []
        with pytest.raises(TypeError):
            __import__("pickle").dumps(made.wallet)
    finally:
        made.close()
