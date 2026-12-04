"""Vigia compartilhado dos testes da etapa em testnet (não contém testes).

Os testes novos (``tests/test_chain_*.py`` e ``tests/test_testnet_*.py``) importam daqui duas
fixtures e as ligam por ``pytestmark``, sem tocar ``tests/conftest.py``:

    import pytest
    from testnet_guard import loopback_only, no_real_secrets  # noqa: F401 - fixtures

    pytestmark = pytest.mark.usefixtures("no_real_secrets", "loopback_only")

- ``no_real_secrets`` aponta ``IRISAUTH_TESTNET_ENV_FILE`` para um arquivo dentro de um diretório
  temporário, tira do ambiente do teste os três nomes de segredo e instala um gancho de
  auditoria que derruba QUALQUER abertura de ``<raiz>/secrets/testnet.env``. O gancho vale até
  o fim do processo do pytest (gancho de auditoria não se remove): nenhum teste lê o arquivo real.
- ``loopback_only`` derruba conexão, envio UDP e resolução de nome para fora do loopback
  enquanto o teste roda. Nenhum teste padrão usa a internet.

A violação levanta ``GuardViolation``, que herda de ``BaseException`` de propósito: um
``except Exception`` do código sob teste não a engole. Mesmo engolida por um ``except
BaseException``, ela fica anotada e a fixture reprova o teste no encerramento.

O módulo traz ainda ``require_free_node_ports()``, usada pelas fixtures de nó dos testes novos:
um nó Hardhat por vez, e só com todas as portas de 8545 a 8549 livres. Sem as condições ela
devolve o motivo do pulo; com ``IRISAUTH_REQUIRE_NODE=1`` o pulo vira falha (pulo não conta
como aprovado nos critérios de pronto).

    @pytest.fixture(scope="module")
    def node():
        reason = require_free_node_ports()
        if reason:
            pytest.skip(reason)
        ...  # HardhatNode(port=TEST_NODE_PORT)
"""
from __future__ import annotations

import ipaddress
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

__all__ = [
    "LIVE_ENV",
    "NODE_PORTS",
    "REPO_ROOT",
    "REQUIRE_NODE_ENV",
    "SECRET_ENV_NAMES",
    "SLOW_ENV",
    "TEST_NODE_PORT",
    "GuardViolation",
    "loopback_only",
    "no_real_secrets",
    "require_free_node_ports",
    "requires_live",
    "requires_slow",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
#: Arquivo real de segredos da testnet: nenhum teste (nem agente) o abre.
REAL_ENV_FILE = REPO_ROOT / "secrets" / "testnet.env"
#: Nomes que só podem existir dentro de ``secrets/testnet.env``, nunca no ambiente.
SECRET_ENV_NAMES = (
    "IRISAUTH_TESTNET_MNEMONIC",
    "IRISAUTH_TESTNET_OWNER_PRIVATE_KEY",
    "IRISAUTH_TESTNET_RPC_URL",
)
#: Portas de nó local do repositório: 8545 a 8547 são do MVP, do E2 e da aplicação; os testes
#: novos usam a 8548 e os controles locais a 8549. Um nó por vez.
NODE_PORTS = tuple(range(8545, 8550))
TEST_NODE_PORT = 8548
REQUIRE_NODE_ENV = "IRISAUTH_REQUIRE_NODE"
SLOW_ENV = "IRISAUTH_TESTNET_SLOW"
LIVE_ENV = "IRISAUTH_LIVE_TESTS"

#: Marca para testes lentos (bloco de 12 s, campanha miniatura): só com ``IRISAUTH_TESTNET_SLOW=1``.
requires_slow = pytest.mark.skipif(os.environ.get(SLOW_ENV) != "1", reason=f"teste lento: rode com {SLOW_ENV}=1")
#: Marca para testes de leitura ao vivo: só com ``IRISAUTH_LIVE_TESTS=1`` (e sem ``loopback_only``).
requires_live = pytest.mark.skipif(os.environ.get(LIVE_ENV) != "1", reason=f"leitura ao vivo: rode com {LIVE_ENV}=1")


class GuardViolation(BaseException):
    """Um teste tentou abrir o arquivo real de segredos ou sair do loopback."""


_hook_lock = threading.Lock()
_hook_installed = False
_loopback_only_depth = 0
_violations: list[str] = []
_busy = threading.local()


#: Caminho canônico do arquivo real (ligações simbólicas resolvidas), calculado uma vez.
_REAL_ENV_PATH = os.path.realpath(REAL_ENV_FILE)


def _is_real_env_file(target: object) -> bool:
    """Indica se ``target`` (argumento de ``open``) é o arquivo real, por qualquer caminho ou ligação simbólica."""
    if isinstance(target, int) or target is None:
        return False
    try:
        text = os.fsdecode(target)  # str, bytes ou PathLike
    except TypeError:
        return False
    if not text:
        return False
    try:
        return os.path.realpath(text) == _REAL_ENV_PATH
    except (OSError, ValueError):
        return False


def _is_loopback_host(host: object) -> bool:
    if host is None:
        return True  # getaddrinfo(None, ...) é o próprio computador
    if isinstance(host, bytes):
        try:
            host = host.decode("ascii")
        except UnicodeDecodeError:
            return False
    if not isinstance(host, str):
        return False
    text = host.strip().strip("[]").split("%", 1)[0]
    if text == "" or text.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _violation(message: str) -> None:
    _violations.append(message)
    raise GuardViolation(message)


def _audit_hook(event: str, args: tuple) -> None:
    if event not in ("open", "socket.connect", "socket.sendto", "socket.getaddrinfo"):
        return
    if getattr(_busy, "active", False):
        return
    _busy.active = True
    try:
        if event == "open":
            if args and _is_real_env_file(args[0]):
                _violation("abertura do arquivo real secrets/testnet.env barrada pelo vigia dos testes")
            return
        if _loopback_only_depth <= 0:
            return
        if event == "socket.getaddrinfo":
            host = args[0] if args else None
            if not _is_loopback_host(host):
                _violation("resolução de nome fora do loopback barrada pelo vigia dos testes")
            return
        address = args[1] if len(args) > 1 else None
        if isinstance(address, tuple) and address:  # AF_INET e AF_INET6; soquete de domínio UNIX é local
            if not _is_loopback_host(address[0]):
                _violation(f"{event} para fora do loopback barrado pelo vigia dos testes")
    finally:
        _busy.active = False


def _install_hook() -> None:
    global _hook_installed
    with _hook_lock:
        if not _hook_installed:
            sys.addaudithook(_audit_hook)
            _hook_installed = True


def _fail_on_new_violations(start: int) -> None:
    fresh = _violations[start:]
    if fresh:
        pytest.fail("o vigia dos testes barrou: " + "; ".join(fresh), pytrace=False)


@pytest.fixture()
def no_real_secrets(monkeypatch, tmp_path_factory):
    """Nenhum segredo real: arquivo de ambiente sintético e gancho contra o arquivo verdadeiro.

    Devolve o caminho apontado por ``IRISAUTH_TESTNET_ENV_FILE`` (o arquivo não é criado: o
    teste que precisar escreve nele, com permissão 600).
    """
    _install_hook()
    env_file = tmp_path_factory.mktemp("testnet_env") / "testnet.env"
    monkeypatch.setenv("IRISAUTH_TESTNET_ENV_FILE", str(env_file))
    for name in SECRET_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    start = len(_violations)
    yield env_file
    _fail_on_new_violations(start)


@pytest.fixture()
def loopback_only():
    """Enquanto o teste roda, toda conexão para fora de ``127.0.0.0/8`` e ``::1`` é derrubada."""
    global _loopback_only_depth
    _install_hook()
    start = len(_violations)
    with _hook_lock:
        _loopback_only_depth += 1
    try:
        yield
    finally:
        with _hook_lock:
            _loopback_only_depth -= 1
    _fail_on_new_violations(start)


def _port_busy(port: int) -> bool:
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.5)
                if probe.connect_ex((host, port)) == 0:
                    return True
        except OSError:
            continue
    return False


def _listener_pids(port: int) -> str:
    """PIDs que escutam na porta, segundo o ``lsof`` (vazio se não houver ou se o ``lsof`` faltar)."""
    try:
        done = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return ",".join(sorted(set(done.stdout.split())))


def require_free_node_ports() -> str | None:
    """Confere as condições para subir um nó Hardhat de teste; devolve o motivo do pulo, ou ``None``.

    Condições: ``blockchain/node_modules`` instalado e TODAS as portas de 8545 a 8549 livres (um nó
    por vez; o outro fluxo usa 8545, 8546 e 8547). Com ``IRISAUTH_REQUIRE_NODE=1`` no ambiente a
    função chama ``pytest.fail`` com o motivo e, se houver, o PID que ocupa a porta: nos critérios
    de pronto um teste pulado não conta como aprovado.
    """
    from irisauth.chain import node as chain_node

    reason = None
    if not chain_node.node_modules_available():
        reason = "Hardhat não instalado: rode `npm ci` em blockchain/"
    else:
        busy = [port for port in NODE_PORTS if _port_busy(port)]
        if busy:
            details = []
            for port in busy:
                pids = _listener_pids(port)
                details.append(f"{port} (PID {pids})" if pids else str(port))
            reason = (
                "porta(s) de nó local ocupada(s): " + ", ".join(details)
                + "; os testes de cadeia precisam das portas 8545 a 8549 livres (um nó por vez)"
            )
    if reason is not None and os.environ.get(REQUIRE_NODE_ENV) == "1":
        pytest.fail(f"{REQUIRE_NODE_ENV}=1 e o nó de teste não pode subir: {reason}", pytrace=False)
    return reason
