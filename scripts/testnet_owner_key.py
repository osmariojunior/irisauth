"""Grava em ``secrets/testnet.env`` a chave da conta de TESTE que será a dona do contrato na testnet.

A chave é lida do terminal com a digitação oculta e nunca é exibida, registrada em log ou passada por
argumento de linha de comando. O script mostra apenas o endereço público derivado e os saldos.

Uso (com o Python do ambiente do projeto)::

    .venv/bin/python scripts/testnet_owner_key.py            # pede a chave (oculta) e grava
    .venv/bin/python scripts/testnet_owner_key.py --check    # só confere o que está gravado
    .venv/bin/python scripts/testnet_owner_key.py --clear    # esvazia o campo (volta à carteira do experimento)
    ... | .venv/bin/python scripts/testnet_owner_key.py --stdin   # lê a chave da entrada padrão (sem terminal)

Este arquivo é uma casca fina sobre ``irisauth.chain.wallet``, o único lugar do projeto que lê o
arquivo de segredos, valida a chave e resolve a conta dona. Regras de segurança aplicadas lá:

- aceita somente chave privada de 64 caracteres hexadecimais (com ou sem ``0x``); frase-semente é recusada,
  e a recusa diz só o tamanho e o número de palavras, nunca o conteúdo;
- recusa as 20 contas públicas de desenvolvimento do Hardhat/Anvil (robôs as esvaziam em redes públicas);
- avisa se a conta tem saldo ou histórico em mainnet (o mesmo endereço existe em todas as redes EVM);
- o arquivo de segredos precisa ter permissão 600, não pode ter linha ``export`` e é regravado de forma
  atômica, com permissão 600; segredo exportado no ambiente é recusado;
- o caminho do arquivo é resolvido na chamada: ``IRISAUTH_TESTNET_ENV_FILE`` aponta para outro arquivo
  (testes e ensaio usam arquivo sintético);
- sem terminal, a chave só é lida da entrada padrão com ``--stdin``.

As consultas de saldo são somente leitura (``eth_getBalance`` e ``eth_getTransactionCount``) em pontos RPC
públicos, pelo guarda de RPC do projeto sem envio; o único dado enviado é o endereço público da conta.

Códigos de saída: 0 conferido; 1 campo vazio, cancelado ou arquivo ausente; 2 recusa (formato, chave,
conta pública, arquivo de segredos); 3 conta com uso em mainnet.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

try:
    from irisauth.chain import wallet
except ImportError:  # executado sem o pacote instalado: usa o código do próprio repositório
    sys.path.insert(0, str(REPO / "src"))
    try:
        from irisauth.chain import wallet
    except ImportError:
        sys.exit("Use o Python do ambiente do projeto: .venv/bin/python scripts/testnet_owner_key.py")

OWNER_VAR = wallet.OWNER_KEY_VAR
MNEMONIC_VAR = wallet.MNEMONIC_VAR
#: Redes consultadas por ``--check`` (nome, chain ID, pontos). A mainnet usa dois operadores
#: distintos, como ``mainnet_probe_urls`` de ``configs/testnet.yaml``: "desconhecido" só se os dois falharem.
NETWORKS: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("Sepolia (teste)", 11155111, ("https://ethereum-sepolia-rpc.publicnode.com",)),
    ("Hoodi (teste)", 560048, ("https://ethereum-hoodi-rpc.publicnode.com",)),
    ("Ethereum mainnet", 1, ("https://ethereum-rpc.publicnode.com", "https://mainnet.gateway.tenderly.co")),
)
#: Opções dos guardas de leitura da consulta (3 tentativas por ponto).
GUARD_OPTIONS: dict[str, Any] = {"attempts": 3}


def env_path() -> Path:
    """Arquivo de segredos, resolvido na chamada (``IRISAUTH_TESTNET_ENV_FILE`` prevalece)."""
    return wallet.resolve_env_path()


def read_value(path: Path, name: str) -> str:
    return wallet.read_env_value(path, name) or ""


def report_balances(address: str) -> bool:
    """Mostra saldo e número de transações por rede; devolve True se a conta tem uso em mainnet."""
    used_on_mainnet = False
    for name, chain_id, urls in NETWORKS:
        guards = wallet.read_only_guards(urls, chain_id, **GUARD_OPTIONS)
        try:
            entry = next(iter(wallet.probe_accounts([address], guards).values()))
        finally:
            for guard in guards:
                guard.close()
        if entry["state"] == "desconhecido":
            errors = sorted(set(entry["errors"].values()))
            if errors == ["SafetyRefusal"]:
                print(f"  {name}: o ponto RPC respondeu outra rede; ignorado")
            else:
                print(f"  {name}: consulta falhou ({', '.join(errors)})")
            if chain_id == wallet.ETHEREUM_MAINNET_CHAIN_ID:
                print("  ATENÇÃO: uso na mainnet DESCONHECIDO (nenhum ponto respondeu); repita mais tarde.")
            continue
        balance_eth = entry["balance_wei"] / 1e18
        print(f"  {name}: saldo {balance_eth:.6f} ETH, transações enviadas {entry['nonce']}")
        if chain_id == wallet.ETHEREUM_MAINNET_CHAIN_ID and entry["state"] == "com_uso":
            used_on_mainnet = True
    return used_on_mainnet


def describe(key_hex: str, path: Path) -> int:
    address = wallet.address_from_key(key_hex)
    if address is None:
        print("A chave tem o formato certo, mas não é uma chave privada válida (fora do intervalo da curva).")
        return 2
    print(f"Conta dona (endereço público): {address}")
    if wallet.is_dev_address(address):
        print("RECUSADA: esta é uma conta pública de desenvolvimento do Hardhat/Anvil. Use outra conta.")
        return 2
    index = wallet.experiment_index(read_value(path, MNEMONIC_VAR).strip(), address)
    if index is not None:
        print(f"Observação: é a conta i={index} da própria carteira do experimento.")
    print("Saldos (consulta somente leitura):")
    if report_balances(address):
        print(
            "ATENÇÃO: esta conta tem saldo ou histórico em mainnet. Troque por uma conta nova, só de teste\n"
            "         (para esvaziar o campo: .venv/bin/python scripts/testnet_owner_key.py --clear)."
        )
        return 3
    return 0


def read_secret(use_stdin: bool) -> str | None:
    """Chave digitada (oculta) no terminal, ou uma linha da entrada padrão com ``--stdin``; None se recusado."""
    if sys.stdin.isatty():
        return getpass.getpass("Cole a chave privada da conta de TESTE e tecle Enter (a digitação fica oculta): ")
    if use_stdin:
        return sys.stdin.readline()
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chave da conta dona de teste (nunca é exibida).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="só confere o que está gravado")
    group.add_argument("--clear", action="store_true", help="esvazia o campo da chave")
    parser.add_argument("--yes", action="store_true", help="grava sem pedir confirmação do endereço")
    parser.add_argument("--stdin", action="store_true", help="sem terminal, lê a chave de uma linha da entrada padrão")
    args = parser.parse_args(argv)

    path = env_path()
    try:
        wallet.refuse_exported_secrets()
        if not path.exists():
            sys.exit(f"Arquivo não encontrado: {path}")
        stored = read_value(path, OWNER_VAR)  # confere permissão 600, linha export e nome repetido
    except wallet.WalletError as exc:
        print(f"RECUSADO: {exc}")
        return 2

    try:
        if args.clear:
            wallet.update_env_value(path, OWNER_VAR, "")
            print("Campo esvaziado: a conta dona volta a ser a i=0 da carteira do experimento.")
            return 0

        if args.check:
            if not stored.strip():
                print(f"Campo {OWNER_VAR}: VAZIO (a conta dona é a i=0 da carteira do experimento).")
                return 1
            key_hex = wallet.normalize_owner_key(stored)
            if key_hex is None:
                print(f"Campo preenchido, mas o formato não é de chave privada ({wallet.describe_shape(stored)}).")
                return 2
            return describe(key_hex, path)

        try:
            raw = read_secret(args.stdin)
        except (KeyboardInterrupt, EOFError):
            print("\nCancelado; nada foi gravado.")
            return 1
        if raw is None:
            print("Entrada sem terminal: para ler a chave da entrada padrão use --stdin. Nada foi gravado.")
            return 2
        if not raw.strip():
            print("Nada foi digitado; nada foi gravado.")
            return 1
        key_hex = wallet.normalize_owner_key(raw)
        if key_hex is None:
            print(
                f"Formato recusado ({wallet.describe_shape(raw)}). Esperado: chave privada de 64 caracteres "
                "hexadecimais, com ou sem 0x.\nFrase-semente (12 ou 24 palavras) não é aceita. Nada foi gravado."
            )
            return 2
        address = wallet.address_from_key(key_hex)
        if address is None:
            print("A chave não é válida (fora do intervalo da curva). Nada foi gravado.")
            return 2
        if wallet.is_dev_address(address):
            print(f"Endereço {address}: conta pública de desenvolvimento do Hardhat/Anvil. RECUSADA; nada foi gravado.")
            return 2
        print(f"Endereço público derivado da chave: {address}")
        if not args.yes and sys.stdin.isatty():
            answer = input("É o endereço da sua conta de teste? [s/N] ").strip().lower()
            if answer not in ("s", "sim", "y", "yes"):
                print("Cancelado; nada foi gravado.")
                return 1
        wallet.update_env_value(path, OWNER_VAR, "0x" + key_hex)
        print(f"Chave gravada em {path} (permissão 600).")
        return describe(key_hex, path)
    except wallet.WalletError as exc:
        print(f"RECUSADO: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
