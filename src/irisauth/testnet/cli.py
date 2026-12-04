"""Linha de comando da etapa em testnet: ``python -m irisauth.testnet <subcomando>`` (seção 2.6 do projeto).

Registra TODOS os subcomandos da seção 2.6. Os de pré-voo e operações são desta unidade
(:mod:`irisauth.testnet.ops`, :mod:`irisauth.testnet.preflight`); ``plan`` e ``freeze`` chamam
:mod:`irisauth.testnet.plan` e :mod:`irisauth.testnet.protocol`; os demais são importados só na hora
(importação tardia) do módulo que os implementa, que expõe ``command(args) -> int``:

==============================================================  ==============================
subcomandos                                                     módulo
==============================================================  ==============================
``session``, ``smoke``, ``gas-variants``, ``reconcile``,         :mod:`irisauth.testnet.session`
``unstick``
``finalize``, ``status``, ``verify-evidence``, ``backup``        :mod:`irisauth.testnet.finalize`
``report``                                                      :mod:`irisauth.testnet.report`
``local-control``                                               :mod:`irisauth.testnet.localctl`
``extras``                                                      :mod:`irisauth.testnet.extras`
``e2e``                                                         :mod:`irisauth.testnet.e2e`
==============================================================  ==============================

Subcomando cujo módulo ainda não existe sai com erro claro (código 1). O módulo recebe ``args`` com
os argumentos do subcomando e mais ``args.command`` (nome), ``args.cfg`` (``TestnetConfig``),
``args.frozen`` (resultado da trava A19 nos comandos com ``--execute``, ou ``None``) e ``args.out_fn``
(saída que omite linha com segredo).

**Portão dos comandos de envio** (aplicado AQUI, antes de importar o módulo que envia):
``smoke-send``, ``deploy``, ``fund``, ``sweep``, ``smoke``, ``gas-variants``, ``session``,
``unstick``, ``extras``, ``e2e`` e ``reconcile --execute`` só enviam com ``--execute`` e
``--confirm-chain-id <id>`` igual ao chain ID da rede (e, depois, ao que o nó responde); com a trava
A19 (``PROTOCOLO.json`` congelado e conferido, adendo conferido, ``IRISAUTH_CODE_ID`` na área do
repositório, ``--scratch-area`` na área de ensaio); e, antes do registro de implantação, só
``smoke-send`` e ``deploy``. Sem ``--execute``, ``smoke-send``, ``deploy``, ``fund`` e ``sweep`` fazem
o ensaio da operação (nada é assinado nem enviado); os outros comandos de envio recusam.

Opções globais (antes ou depois do subcomando): ``--config`` (padrão: ``configs/testnet.yaml`` da
árvore de código em uso), ``--allow-mainnet-history`` e ``--allow-mainnet-unknown`` (trava A14;
nunca no YAML). Em área de ensaio, a primeira linha de todo comando é ``ÁREA DE ENSAIO: <dir>``.

Códigos de saída: 0 sucesso; 1 erro; 2 recusa de segurança; 3 conta com uso em mainnet sem a flag;
4 sessão degradada, parada pelo arquivo ``STOP`` ou fechamento com entrada em aberto; 75 falha
temporária de RPC (repetir o mesmo comando; nas sessões, com ``--resume``).

Nenhuma mensagem mostra URL completa de ponto RPC nem valor do arquivo de segredos: exceção que não
é do projeto aparece só pelo nome da classe, e toda linha impressa passa pelo ``secret_check`` da
carteira carregada.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Sequence

__all__ = [
    "DELEGATED",
    "ENSAIO_COMMANDS",
    "EXIT_ERROR",
    "EXIT_MAINNET",
    "EXIT_OK",
    "EXIT_REFUSAL",
    "EXIT_STOPPED",
    "EXIT_TEMPORARY",
    "LIVE_COMMANDS",
    "Output",
    "build_parser",
    "exit_code_for",
    "main",
]

EXIT_OK: Final[int] = 0
EXIT_ERROR: Final[int] = 1
EXIT_REFUSAL: Final[int] = 2
EXIT_MAINNET: Final[int] = 3
EXIT_STOPPED: Final[int] = 4
EXIT_TEMPORARY: Final[int] = 75

#: Subcomandos implementados em outros módulos (importação tardia): módulo e unidade dona.
DELEGATED: Final[Mapping[str, tuple[str, str]]] = {
    "session": ("irisauth.testnet.session", "U8"),
    "smoke": ("irisauth.testnet.session", "U8"),
    "gas-variants": ("irisauth.testnet.session", "U8"),
    "reconcile": ("irisauth.testnet.session", "U8"),
    "unstick": ("irisauth.testnet.session", "U8"),
    "finalize": ("irisauth.testnet.finalize", "U8"),
    "status": ("irisauth.testnet.finalize", "U8"),
    "verify-evidence": ("irisauth.testnet.finalize", "U8"),
    "backup": ("irisauth.testnet.finalize", "U8"),
    "report": ("irisauth.testnet.report", "U9"),
    "local-control": ("irisauth.testnet.localctl", "U10"),
    "extras": ("irisauth.testnet.extras", "U12"),
    "e2e": ("irisauth.testnet.e2e", "U13"),
}
#: Comandos que enviam transações (só com --execute, --confirm-chain-id e a trava A19).
LIVE_COMMANDS: Final[frozenset[str]] = frozenset(
    {"smoke-send", "deploy", "fund", "sweep", "smoke", "gas-variants", "session", "unstick", "extras", "e2e",
     "reconcile"}
)
#: Comandos de envio que, sem --execute, fazem o ensaio da própria operação.
ENSAIO_COMMANDS: Final[frozenset[str]] = frozenset({"smoke-send", "deploy", "fund", "sweep", "reconcile"})
#: Únicos comandos de envio aceitos antes do registro de implantação (4.2, A17).
BEFORE_DEPLOYMENT: Final[frozenset[str]] = frozenset({"smoke-send", "deploy"})
#: Comandos de envio que exigem o adendo da rede (degrau 1 em diante).
REQUIRE_ADDENDUM: Final[frozenset[str]] = frozenset({"session", "extras", "e2e"})

_SECRET_LINE: Final[str] = "<linha omitida: conteria segredo>"


# ---------------------------------------------------------------------------- saída
class Output:
    """Saída do comando: toda linha passa pelo ``secret_check`` das carteiras carregadas (trava B4)."""

    def __init__(self, stream: Any = None) -> None:
        self._stream = stream
        self._checks: list[Callable[[str], bool]] = []

    def add_secret_check(self, check: Callable[[str], bool]) -> None:
        if callable(check) and check not in self._checks:
            self._checks.append(check)

    def safe(self, text: str) -> str:
        for check in self._checks:
            try:
                if check(text):
                    return _SECRET_LINE
            except Exception:  # noqa: BLE001 - na dúvida, a linha não sai
                return _SECRET_LINE
        return text

    def __call__(self, text: str = "") -> None:
        stream = self._stream or sys.stdout
        print(self.safe(str(text)), file=stream, flush=True)

    def error(self, text: str) -> None:
        print(self.safe(str(text)), file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------- argumentos
def _global_options(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    default = argparse.SUPPRESS
    parser.add_argument("--config", default=default if suppress else None,
                        help="configs/testnet.yaml (padrão: o da árvore de código em uso)")
    parser.add_argument("--allow-mainnet-history", action="store_true", default=default if suppress else False,
                        help="aceita conta com saldo ou transações em mainnet (trava A14; decisão escrita)")
    parser.add_argument("--allow-mainnet-unknown", action="store_true", default=default if suppress else False,
                        help="aceita uso em mainnet desconhecido (nenhum ponto da sonda respondeu)")


def _network(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument("--network", required=required, help="rede configurada (hoodi ou sepolia)")


def _execute_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--execute", action="store_true", help="envia de verdade (sem isto: ensaio ou recusa)")
    parser.add_argument("--confirm-chain-id", type=int, default=None,
                        help="chain ID da rede, digitado: tem de ser o que o nó responde (trava A13)")
    parser.add_argument("--scratch-area", action="store_true",
                        help="aceita --execute em área de ensaio (testes; o runbook nunca usa)")
    parser.add_argument("--code-change", default=None,
                        help="motivo de rodar com IRISAUTH_CODE_ID diferente do último aceito (vai para DESVIOS.md)")


def build_parser() -> argparse.ArgumentParser:
    """Parser com todos os subcomandos da seção 2.6."""
    parser = argparse.ArgumentParser(prog="python -m irisauth.testnet",
                                     description="Etapa on-chain do E2 em testnet pública (Hoodi e Sepolia).")
    _global_options(parser, suppress=False)
    common = argparse.ArgumentParser(add_help=False)
    _global_options(common, suppress=True)
    sub = parser.add_subparsers(dest="command", metavar="<subcomando>")
    sub.required = True

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help_text, parents=[common], description=help_text)

    p = add("wallet", "endereços, saldos e sonda de mainnet (só leitura)")
    _network(p)
    p.add_argument("--read-secrets", action="store_true", help="carrega a carteira de segredos (endereços efetivos)")
    p.add_argument("--write-addresses", action="store_true",
                   help="regrava secrets/testnet_addresses.json (exige --read-secrets e confirmação no terminal)")

    add("secrets-scan", "varre a árvore não ignorada pelo Git atrás de segredo; imprime só nomes de arquivo")
    add("pin-artifact", "fixa o artefato do contrato em paths.pinned (varredura de opcodes; gravação única)")

    p = add("plan", "gera <rede>/plano.json (gravação única)")
    _network(p)
    p.add_argument("--supersede", action="store_true", help="refaz o plano (só enquanto não houver PROTOCOLO.json)")

    p = add("freeze", "grava PROTOCOLO.json (sem --network) ou o ADENDO.json da rede")
    _network(p, required=False)
    p.add_argument("--supersede", default=None, help="motivo para substituir o adendo existente")

    p = add("preflight", "pré-voo da rede, com o invariante de saldo (sem gastar)")
    _network(p)
    p.add_argument("--tolerance-s", type=float, default=0.0, help="repete as conferências transitórias por até N s")
    p.add_argument("--out", default=None, help="grava o relato em JSON neste arquivo")

    p = add("dry-run", "ensaio: gás com a fonte por linha, os três contadores e o abastecimento")
    _network(p)
    p.add_argument("--stage", choices=("d0", "d1", "d2", "d3", "todos"), default="todos")
    p.add_argument("--stamp-protocol", action="store_true", help="fumaça com os 32 bytes do hash do protocolo")
    p.add_argument("--detail", action="store_true", help="uma linha por transação")
    p.add_argument("--out", default=None, help="grava o relato completo em JSON neste arquivo")

    p = add("smoke-send", "autotransferência de valor zero da dona em cada ponto de envio")
    _network(p)
    p.add_argument("--stamp-protocol", action="store_true", help="grava o hash do protocolo nos dados (32 bytes)")
    _execute_options(p)

    p = add("deploy", "implantação retomável, com --confirm-owner")
    _network(p)
    p.add_argument("--confirm-owner", default=None, help="endereço da dona efetiva (o que `wallet` mostra)")
    p.add_argument("--supersede", default=None, help="motivo para reimplantar (arquiva o registro anterior)")
    _execute_options(p)

    p = add("fund", "abastece as contas a partir da dona (déficit do estágio)")
    _network(p)
    p.add_argument("--stage", choices=("d0", "d1", "d2", "d3"), default="d0")
    _execute_options(p)

    p = add("smoke", "usuário de fumaça e sondas negativas (degrau 0)")
    _network(p)
    _execute_options(p)

    p = add("gas-variants", "variantes de gás (degrau 0)")
    _network(p)
    _execute_options(p)

    p = add("session", "sessão cronometrada")
    _network(p)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--start-at", default=None, help="HH:MM em UTC")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--accept-rule-change", action="store_true")
    _execute_options(p)

    p = add("finalize", "fechamento sem carteira: finalized, recibos na testemunha, slots, selo")
    _network(p)
    p.add_argument("--session", type=int, default=None)

    p = add("status", "estado da rede (sem carteira)")
    _network(p)

    p = add("verify-evidence", "confere a evidência (sem carteira)")
    _network(p)
    p.add_argument("--recheck", action="store_true")

    p = add("backup", "cópia de segurança .tar com SHA-256 (sem carteira e sem rede)")
    p.add_argument("--to", required=True)

    p = add("reconcile", "retomada: sem --execute só relata; com, retransmite")
    _network(p)
    _execute_options(p)

    p = add("unstick", "substitui a transação presa; --burn-open consome nonces assinados e nunca enviados")
    _network(p)
    p.add_argument("--burn-open", action="store_true")
    _execute_options(p)

    p = add("local-control", "controle local pelo mesmo executor (nunca lê secrets/)")
    p.add_argument("--arm", required=True)
    p.add_argument("--chunk", type=int, default=None)

    p = add("report", "relatório (sem rede)")
    p.add_argument("--networks", nargs="+",
                   default=["local-auto", "local-auto-unlocked", "local-12s", "hoodi", "sepolia"])
    p.add_argument("--results", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--gas-json", default=None)
    p.add_argument("--pinned-dir", default=None)
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--no-figures", action="store_true")

    p = add("extras", "degrau 3: braços de gorjeta ou rajadas")
    _network(p)
    p.add_argument("--block", choices=("tip-arms", "burst"), required=True)
    _execute_options(p)

    p = add("e2e", "ponta a ponta com o modelo real (posterior)")
    _network(p)
    p.add_argument("--profile", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--users", type=int, default=10)
    p.add_argument("--real-images", action="store_true")
    _execute_options(p)

    p = add("sweep", "devolve o saldo de operadoras e titulares à dona (opcional, depois do fechamento)")
    _network(p)
    _execute_options(p)
    return parser


# ---------------------------------------------------------------------------- códigos de saída
def exit_code_for(exc: BaseException) -> int:
    """Código de saída de uma exceção (ver o docstring do módulo)."""
    from irisauth.chain.wallet import MainnetUsageRefusal

    if isinstance(exc, MainnetUsageRefusal):
        return EXIT_MAINNET
    code = getattr(exc, "exit_code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return code
    try:
        from irisauth.chain.rpcguard import RpcNotYetAvailable, RpcTransportError
        from irisauth.chain.sender import NonceSyncError
    except ImportError:  # pragma: no cover
        return EXIT_ERROR
    if isinstance(exc, (RpcTransportError, RpcNotYetAvailable, NonceSyncError)):
        return EXIT_TEMPORARY
    return EXIT_ERROR


def _message_for(exc: BaseException) -> str:
    """Texto de erro: mensagens do projeto passam; as de bibliotecas só pelo nome da classe (B5)."""
    from irisauth.chain.client import ChainError
    from irisauth.chain.networks import SafetyRefusal

    project = (SafetyRefusal, ChainError)
    try:
        from irisauth.chain.journal import JournalError
        from irisauth.chain.wallet import WalletError

        project = (*project, WalletError, JournalError)
    except ImportError:  # pragma: no cover
        pass
    name = type(exc).__name__
    if isinstance(exc, project) or getattr(type(exc), "__module__", "").startswith("irisauth."):
        return f"{name}: {exc}"
    return f"{name} (detalhe omitido: a mensagem de biblioteca pode conter URL)"


# ---------------------------------------------------------------------------- portão de envio
def _gate(args: argparse.Namespace, cfg: Any) -> Any:
    """Confere ``--execute``, ``--confirm-chain-id`` e a trava A19; devolve o ``FrozenCheck`` (ou ``None``)."""
    from irisauth.chain.networks import SafetyRefusal
    from irisauth.testnet.ops import deployment_path

    command = args.command
    execute = bool(getattr(args, "execute", False))
    confirm = getattr(args, "confirm_chain_id", None)
    if command not in LIVE_COMMANDS:
        return None
    network = cfg.network(args.network)
    if not execute:
        if confirm is not None:
            raise SafetyRefusal("--confirm-chain-id sem --execute: nada a confirmar (o ensaio não envia)")
        if command not in ENSAIO_COMMANDS:
            raise SafetyRefusal(f"{command} envia transações: exige --execute --confirm-chain-id {network.chain_id} "
                                "(o ensaio é dry-run)")
        return None
    if confirm is None:
        raise SafetyRefusal(f"--execute sem --confirm-chain-id: digite o chain ID da rede ({args.network})")
    if int(confirm) != network.chain_id:
        raise SafetyRefusal(f"--confirm-chain-id {confirm} diferente do chain ID de {args.network} ({network.chain_id})")
    from irisauth.testnet.protocol import check_frozen

    frozen = check_frozen(cfg, args.network, require_addendum=command in REQUIRE_ADDENDUM,
                          code_change=getattr(args, "code_change", None),
                          scratch_flag=bool(getattr(args, "scratch_area", False)))
    if command not in BEFORE_DEPLOYMENT and not deployment_path(cfg, args.network).exists():
        raise SafetyRefusal(f"{command} --execute antes do registro de implantação de {args.network}: "
                            "só smoke-send e deploy são aceitos nessa fase")
    return frozen


# ---------------------------------------------------------------------------- subcomandos locais
def _context(args: argparse.Namespace, cfg: Any, out: Output, *, execute: bool = False,
             read_secrets: bool = False) -> Any:
    from irisauth.testnet.ops import open_context

    ctx = open_context(
        cfg, args.network, execute=execute, read_secrets=read_secrets, frozen=getattr(args, "frozen", None), out=out,
        allow_mainnet_history=bool(args.allow_mainnet_history), allow_mainnet_unknown=bool(args.allow_mainnet_unknown),
    )
    out.add_secret_check(ctx.wallet.secret_check)
    return ctx


def _cmd_wallet(args: argparse.Namespace, cfg: Any, out: Output) -> int:
    from irisauth.chain.networks import SafetyRefusal
    from irisauth.testnet.ops import wallet_report

    if args.write_addresses and not args.read_secrets:
        raise SafetyRefusal("--write-addresses exige --read-secrets")
    with _context(args, cfg, out, read_secrets=args.read_secrets) as ctx:
        wallet_report(ctx, write_addresses=args.write_addresses)
    return EXIT_OK


def _cmd_secrets_scan(args: argparse.Namespace, cfg: Any, out: Output) -> int:
    from irisauth.chain.wallet import Wallet
    from irisauth.testnet.ops import secrets_scan

    network = next(iter(cfg.networks.values()))
    wallet = Wallet.from_env_file(cfg.path("secrets_env"), chain_id=network.chain_id,
                                  owner_index=cfg.wallet.owner_index, operator_indices=cfg.wallet.operator_indices,
                                  holder_indices=cfg.wallet.holder_indices)
    out.add_secret_check(wallet.secret_check)
    result = secrets_scan(cfg, wallet, out=out)
    return EXIT_REFUSAL if result["found"] else EXIT_OK


def _cmd_pin_artifact(args: argparse.Namespace, cfg: Any, out: Output) -> int:
    from irisauth.testnet.ops import pin_artifact

    pin_artifact(cfg, out=out)
    return EXIT_OK


def _cmd_plan(args: argparse.Namespace, cfg: Any, out: Output) -> int:
    from irisauth.chain.wallet import PublicWallet
    from irisauth.testnet.plan import accounts_from_wallet, write_plan

    cfg.network(args.network)
    wallet = PublicWallet.from_addresses_file(cfg.path("public_addresses"))
    result = write_plan(cfg, args.network, accounts=accounts_from_wallet(wallet), supersede=bool(args.supersede))
    out(f"plano gravado: {result.path} (sha256 {result.sha256})")
    if result.archived is not None:
        out(f"  plano anterior arquivado: {result.archived.name}")
    sessions = result.plan["sessions"]
    out(f"  {len(sessions)} sessões ({sum(1 for s in sessions if s['kind'] == 'regular')} regulares); "
        f"degrau 0 com {len(result.plan['degree0']['gas_variants'])} amostras de variantes")
    return EXIT_OK


def _cmd_freeze(args: argparse.Namespace, cfg: Any, out: Output) -> int:
    from irisauth.testnet.protocol import freeze_network, freeze_protocol

    if args.network:
        cfg.network(args.network)
        result = freeze_network(cfg, args.network, supersede=args.supersede)
        out(f"adendo gravado: {result.path} (sha256 {result.sha256})")
        for key in result.overridden:
            out(f"  sobrepõe {key}")
    else:
        if args.supersede:
            from irisauth.chain.networks import SafetyRefusal

            raise SafetyRefusal("--supersede sem --network: o protocolo é de gravação única")
        result = freeze_protocol(cfg)
        out(f"protocolo gravado: {result.path} (sha256 {result.sha256})")
    out("  próximo passo: backup --to <segundo meio> (cópia de segurança conferida)")
    return EXIT_OK


def _cmd_preflight(args: argparse.Namespace, cfg: Any, out: Output) -> int:
    from irisauth.testnet.preflight import run_preflight

    with _context(args, cfg, out) as ctx:
        report = run_preflight(ctx, tolerance_s=float(args.tolerance_s), reason="preflight")
        for line in report.summary_lines():
            out(line)
        if args.out:
            target = Path(args.out)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if report.ok:
        return EXIT_OK
    failures = report.failures()
    return EXIT_TEMPORARY if all(c.transient for c in failures) else EXIT_REFUSAL


def _cmd_dry_run(args: argparse.Namespace, cfg: Any, out: Output) -> int:
    from irisauth.testnet.ops import dry_run

    with _context(args, cfg, out) as ctx:
        dry_run(ctx, stage=args.stage, stamp_protocol=args.stamp_protocol, detail=args.detail, out_file=args.out)
    return EXIT_OK


def _cmd_live(args: argparse.Namespace, cfg: Any, out: Output) -> int:
    from irisauth.testnet import ops

    execute = bool(args.execute)
    with _context(args, cfg, out, execute=execute) as ctx:
        if execute:
            ctx.confirm_chain(args.confirm_chain_id)
        if args.command == "smoke-send":
            ops.smoke_send(ctx, stamp_protocol=args.stamp_protocol)
        elif args.command == "deploy":
            ops.deploy(ctx, confirm_owner=args.confirm_owner, supersede=args.supersede)
        elif args.command == "fund":
            ops.fund(ctx, stage=args.stage)
        elif args.command == "sweep":
            ops.sweep(ctx)
        else:  # pragma: no cover - a tabela de subcomandos garante
            raise ValueError(args.command)
    return EXIT_OK


_LOCAL: Final[Mapping[str, Callable[[argparse.Namespace, Any, Output], int]]] = {
    "wallet": _cmd_wallet,
    "secrets-scan": _cmd_secrets_scan,
    "pin-artifact": _cmd_pin_artifact,
    "plan": _cmd_plan,
    "freeze": _cmd_freeze,
    "preflight": _cmd_preflight,
    "dry-run": _cmd_dry_run,
    "smoke-send": _cmd_live,
    "deploy": _cmd_live,
    "fund": _cmd_live,
    "sweep": _cmd_live,
}


def _delegate(args: argparse.Namespace, cfg: Any, out: Output) -> int:
    module_name, unit = DELEGATED[args.command]
    if importlib.util.find_spec(module_name) is None:
        out.error(f"erro: o subcomando {args.command} é implementado em {module_name} (unidade {unit}), "
                  "que ainda não existe nesta árvore de código")
        return EXIT_ERROR
    module = importlib.import_module(module_name)
    entry = getattr(module, "command", None)
    if not callable(entry):
        out.error(f"erro: {module_name} não expõe command(args): subcomando {args.command} indisponível")
        return EXIT_ERROR
    if args.command == "local-control":
        cfg.require_code_id("local-control")
    result = entry(args)
    return int(result) if result is not None else EXIT_OK


# ---------------------------------------------------------------------------- entrada
def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada; devolve o código de saída (ver o docstring do módulo)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    out = Output()
    args.out_fn = out
    try:
        from irisauth.chain.wallet import refuse_exported_secrets
        from irisauth.testnet.config import default_config_path, load_config

        refuse_exported_secrets()
        cfg = load_config(Path(args.config) if args.config else default_config_path())
        if args.config is None:
            args.config = str(default_config_path())
        banner = cfg.scratch_banner()
        if banner:
            out(banner)
        args.cfg = cfg
        args.frozen = _gate(args, cfg)
        if args.command in _LOCAL:
            return _LOCAL[args.command](args, cfg, out)
        return _delegate(args, cfg, out)
    except KeyboardInterrupt:
        out.error("interrompido")
        return EXIT_ERROR
    except BaseException as exc:  # noqa: BLE001 - toda falha vira código de saída e mensagem segura
        if isinstance(exc, SystemExit):
            raise
        code = exit_code_for(exc)
        label = {EXIT_REFUSAL: "recusa", EXIT_MAINNET: "recusa (mainnet)", EXIT_STOPPED: "parado",
                 EXIT_TEMPORARY: "falha temporária"}.get(code, "erro")
        out.error(f"{label}: {_message_for(exc)}")
        return code
