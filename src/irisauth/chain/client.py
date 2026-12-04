"""Cliente Python (web3.py) do contrato IrisRegistry.

O contrato é o núcleo de confiança e auditoria do MVP (experimento E2): guarda apenas
hash do template, estado e versão por usuário, e emite os eventos da trilha de
auditoria. Toda a computação pesada (CNN, BioHashing, comparação) fica fora da cadeia.

Cada operação devolve um ``TxResult`` com hash da transação, gás usado, número do
bloco e latência de relógio de parede em milissegundos, que são as variáveis
dependentes de custo operacional do E2.

Exemplo:
    from irisauth.chain import HardhatNode, IrisRegistryClient, make_user_id, make_template_hash
    with HardhatNode() as node:
        client = IrisRegistryClient(node.rpc_url)
        client.deploy(n_operators=2)
        uid = make_user_id("participante-001", salt=b"sal-do-experimento")
        h1 = make_template_hash(template_bytes, salt=os.urandom(32))
        client.register(uid, h1)                                # sem titular (endereço zero)
        res = client.log_verification(uid, h1, matched=True)   # res.accepted, res.gas_used, res.latency_ms
        client.revoke(uid)
        trail = client.events(uid)
        # Com titular: a conta dada em ``holder`` também pode revogar o próprio registro.
        client.register(uid2, h2, holder=client.accounts[5])
        client.revoke(uid2, sender=client.accounts[5])

Linha de comando (exige um nó no ar: ``python -m irisauth.chain.node --config <yaml>``):
    python -m irisauth.chain.client --config configs/smoke.yaml deploy
    python -m irisauth.chain.client --config configs/smoke.yaml info
    python -m irisauth.chain.client --config configs/smoke.yaml events [--user 0x...]

Contas: são usadas as contas de desenvolvimento DESBLOQUEADAS do nó local (o nó assina
via ``eth_sendTransaction``); nenhuma chave privada passa por este módulo. A conta 0 é
a proprietária do contrato e as contas 1..N são as operadoras (o serviço de verificação).
O titular de um registro é opcional (``register(..., holder=None)`` grava o endereço
zero); quando existe, é uma conta que só pode revogar o próprio registro.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from eth_abi import decode as abi_decode
from eth_utils import keccak, to_checksum_address
from hexbytes import HexBytes
from web3 import Web3
from web3.providers.rpc import HTTPProvider

from irisauth.chain.node import (
    DEFAULT_CHAIN_ID,
    NodeError,
    default_project_dir,
    hardhat_binary,
    node_modules_available,
)
from irisauth.config import add_config_argument, cli_errors, load_config, resolve_path, setup_logging

__all__ = [
    "CONTRACT_NAME",
    "OPERATIONS",
    "STATUS_NAMES",
    "ZERO_ADDRESS",
    "DEFAULT_GAS_LIMIT",
    "ChainError",
    "ContractRevert",
    "TransactionTimeout",
    "TxResult",
    "Record",
    "BatchResult",
    "IrisRegistryClient",
    "to_bytes32",
    "to_hex32",
    "make_user_id",
    "make_template_hash",
    "artifact_path",
    "ensure_compiled",
    "load_artifact",
    "deployment_path_from_config",
]

log = logging.getLogger(__name__)

CONTRACT_NAME = "IrisRegistry"
ARTIFACT_REL_PATH = f"artifacts/contracts/{CONTRACT_NAME}.sol/{CONTRACT_NAME}.json"
#: Nomes do enum ``Status`` do contrato, na ordem dos códigos 0, 1, 2.
STATUS_NAMES = ("None", "Active", "Revoked")
#: Endereço zero: no campo ``holder`` do contrato significa "registro sem titular".
ZERO_ADDRESS = "0x" + "00" * 20
#: As quatro operações do roteiro (nomes das funções do contrato).
OPERATIONS = ("registerTemplate", "logVerification", "revokeTemplate", "reissueTemplate")
#: Limite de gás por transação das quatro operações (a mais cara usa menos da metade).
DEFAULT_GAS_LIMIT = 200_000
#: Limite de gás da transação de implantação.
DEPLOY_GAS_LIMIT = 2_000_000
_USER_EVENTS = ("Registered", "VerificationLogged", "Revoked", "Reissued")
_USER_ID_DOMAIN = b"irisauth:user-id:v1"
_TEMPLATE_DOMAIN = b"irisauth:template-hash:v1"
_ERROR_STRING_SELECTOR = bytes.fromhex("08c379a0")  # Error(string)
_PANIC_SELECTOR = bytes.fromhex("4e487b71")  # Panic(uint256)


# ---------------------------------------------------------------------------- erros
class ChainError(RuntimeError):
    """Falha na comunicação com o nó ou na execução de uma transação."""


class ContractRevert(ChainError):
    """A transação (ou chamada) foi revertida pelo contrato.

    Attributes:
        operation: nome da função chamada.
        error_name: nome do erro customizado (por exemplo ``AlreadyRegistered``), ``Error``
            ou ``Panic``; ``None`` se os dados de reversão não puderam ser decodificados.
        error_args: argumentos do erro, por nome.
        data: dados brutos da reversão (hexadecimal).
        tx_hash: hash da transação revertida, quando conhecido (mineração por intervalo).
        gas_used: gás consumido pela transação revertida, quando conhecido.
        block_number: bloco em que a transação revertida foi incluída, quando conhecido.
    """

    def __init__(
        self,
        operation: str,
        error_name: str | None,
        error_args: Mapping[str, Any] | None = None,
        data: str = "0x",
        tx_hash: str | None = None,
        gas_used: int | None = None,
        message: str | None = None,
        block_number: int | None = None,
    ) -> None:
        self.block_number = block_number
        self.operation = operation
        self.error_name = error_name
        self.error_args = dict(error_args or {})
        self.data = data
        self.tx_hash = tx_hash
        self.gas_used = gas_used
        shown = error_name or message or "reversão sem dados"
        args = ", ".join(f"{k}={v}" for k, v in self.error_args.items())
        super().__init__(f"{operation} revertida pelo contrato: {shown}({args})")


class TransactionTimeout(ChainError):
    """O recibo da transação não apareceu dentro do tempo limite."""


class _RpcError(ChainError):
    """Erro JSON-RPC devolvido pelo nó (uso interno)."""

    def __init__(self, method: str, error: Mapping[str, Any]) -> None:
        self.method = method
        self.code = error.get("code")
        self.rpc_message = str(error.get("message", ""))
        self.rpc_data = error.get("data")
        super().__init__(f"erro JSON-RPC em {method}: [{self.code}] {self.rpc_message}")


# ---------------------------------------------------------------------------- bytes32 e hashes
def to_bytes32(value: bytes | bytearray | str | HexBytes) -> bytes:
    """Converte para exatamente 32 bytes (sem preencher nem truncar).

    Aceita ``bytes`` de comprimento 32 ou uma string hexadecimal de 64 dígitos (com ou
    sem ``0x``). Qualquer outro tamanho é erro: identificadores e hashes devem ser
    produzidos por uma função de hash, não por preenchimento.
    """
    if isinstance(value, str):
        text = value[2:] if value.startswith(("0x", "0X")) else value
        try:
            raw = bytes.fromhex(text)
        except ValueError as exc:
            raise ValueError(f"valor hexadecimal inválido para bytes32: {value!r}") from exc
    elif isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
    else:
        raise ValueError(f"tipo não suportado para bytes32: {type(value).__name__}")
    if len(raw) != 32:
        raise ValueError(f"bytes32 exige exatamente 32 bytes (recebidos {len(raw)})")
    return raw


def to_hex32(value: bytes | bytearray | str | HexBytes) -> str:
    """Forma canônica ``0x`` + 64 dígitos hexadecimais minúsculos."""
    return "0x" + to_bytes32(value).hex()


def _as_bytes(value: bytes | bytearray | str, what: str) -> bytes:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    raise ValueError(f"{what} deve ser bytes ou str")


def _holder_address(holder: Any) -> str:
    """Endereço do titular com checksum; ``None`` vira o endereço zero (registro sem titular)."""
    if holder is None:
        return ZERO_ADDRESS
    try:
        return to_checksum_address(holder)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"endereço de titular inválido: {holder!r}") from exc


def make_user_id(identifier: bytes | str, salt: bytes | str = b"") -> bytes:
    """Pseudônimo de 32 bytes para usar como ``userId`` na cadeia.

    ``keccak256(domínio || len(sal) || sal || identificador)``. O identificador nunca vai
    para a cadeia; com um sal secreto do serviço, o pseudônimo não pode ser recalculado
    por terceiros a partir de um identificador conhecido (minimização de dados).
    """
    salt_bytes = _as_bytes(salt, "salt")
    return keccak(_USER_ID_DOMAIN + len(salt_bytes).to_bytes(2, "big") + salt_bytes + _as_bytes(identifier, "identifier"))


def make_template_hash(template: bytes, salt: bytes) -> bytes:
    """Compromisso de 32 bytes do template protegido, para usar como ``templateHash``.

    ``keccak256(domínio || len(sal) || sal || template)``. O sal (16 bytes ou mais,
    aleatório, guardado fora da cadeia junto do template cifrado) impede que alguém com
    um template candidato confirme, pelo hash público, a quem ele pertence, e torna os
    hashes de dois registros do mesmo template diferentes entre si.
    """
    if not isinstance(template, (bytes, bytearray)) or len(template) == 0:
        raise ValueError("template deve ser bytes não vazios")
    if not isinstance(salt, (bytes, bytearray)) or len(salt) < 16:
        raise ValueError("salt deve ter ao menos 16 bytes aleatórios")
    return keccak(_TEMPLATE_DOMAIN + len(salt).to_bytes(2, "big") + bytes(salt) + bytes(template))


# ---------------------------------------------------------------------------- artefato do contrato
def artifact_path(project_dir: str | os.PathLike | None = None) -> Path:
    """Caminho do artefato do Hardhat (ABI + bytecode) do IrisRegistry."""
    return Path(project_dir or default_project_dir()) / ARTIFACT_REL_PATH


def ensure_compiled(project_dir: str | os.PathLike | None = None, force: bool = False) -> Path:
    """Garante que o artefato existe e está em dia com o código-fonte; compila se preciso.

    Recompila (``hardhat compile``) quando o artefato não existe, quando algum ``.sol`` ou o
    ``hardhat.config.ts`` é mais recente que ele, ou quando ``force=True``.
    """
    project = Path(project_dir or default_project_dir())
    artifact = artifact_path(project)
    sources = [*sorted((project / "contracts").glob("**/*.sol")), project / "hardhat.config.ts"]
    stale = (
        force
        or not artifact.exists()
        or any(src.exists() and src.stat().st_mtime > artifact.stat().st_mtime for src in sources)
    )
    if not stale:
        return artifact
    if not node_modules_available(project):
        raise ChainError(
            f"artefato do contrato ausente ou desatualizado e Hardhat não instalado; rode `npm ci` em {project}"
        )
    env = dict(os.environ, HARDHAT_DISABLE_TELEMETRY="true")
    log.info("compilando o contrato (hardhat compile) em %s", project)
    done = subprocess.run(
        [str(hardhat_binary(project)), "compile"] + (["--force"] if force else []),
        cwd=project,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if done.returncode != 0 or not artifact.exists():
        raise ChainError(f"`hardhat compile` falhou (código {done.returncode}):\n{done.stdout}\n{done.stderr}")
    # O Hardhat não regrava o artefato se nada mudou; atualiza o mtime para não recompilar sempre.
    os.utime(artifact, None)
    return artifact


def load_artifact(project_dir: str | os.PathLike | None = None, compile_if_needed: bool = True) -> dict:
    """Lê o artefato do contrato: dicionário com ``abi``, ``bytecode`` e ``deployedBytecode``."""
    path = ensure_compiled(project_dir) if compile_if_needed else artifact_path(project_dir)
    if not path.exists():
        raise ChainError(f"artefato do contrato não encontrado: {path} (rode `npm run compile` em blockchain/)")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("abi", "bytecode", "deployedBytecode"):
        if key not in data:
            raise ChainError(f"artefato inválido ({path}): falta a chave {key!r}")
    return data


# ---------------------------------------------------------------------------- resultados
@dataclass
class TxResult:
    """Resultado de uma transação confirmada.

    Attributes:
        operation: função do contrato (ou ``"deploy"``).
        tx_hash: hash da transação (``None`` só quando a reversão ocorreu no envio, em automine).
        block_number: bloco em que foi incluída.
        gas_used: gás consumido (campo ``gasUsed`` do recibo; inclui os 21.000 intrínsecos e o calldata).
        latency_ms: tempo de relógio de parede do instante imediatamente anterior ao envio até
            o recibo estar em mãos (envio + mineração + consulta do recibo). ``None`` se a
            transação foi rejeitada já no envio.
        submit_ms: parcela da latência até ``eth_sendTransaction`` devolver o hash.
        status: 1 = executada; 0 = revertida (só aparece em ``send_many``; as operações
            individuais levantam ``ContractRevert``).
        sender: conta que enviou.
        nonce: nonce explícito usado (``None`` se o nó escolheu).
        accepted: decisão final calculada na cadeia (apenas ``logVerification``).
        contract_address: endereço criado (apenas ``deploy``).
        events: eventos decodificados emitidos pela transação.
        error: descrição da falha quando ``status == 0``.
    """

    operation: str
    tx_hash: str | None
    block_number: int | None
    gas_used: int | None
    latency_ms: float | None
    submit_ms: float | None
    status: int
    sender: str
    nonce: int | None = None
    accepted: bool | None = None
    contract_address: str | None = None
    events: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        """Indica se a transação foi executada sem reversão."""
        return self.status == 1

    def to_dict(self) -> dict:
        """Dicionário serializável em JSON."""
        return asdict(self)


@dataclass(frozen=True)
class Record:
    """Registro de um usuário no contrato (resultado de ``getRecord``).

    ``holder`` é a conta do titular (endereço com checksum), que pode revogar o próprio
    registro; o endereço zero indica um registro sem titular.
    """

    template_hash: str
    status: str
    status_code: int
    version: int
    registered_at: int
    updated_at: int
    holder: str = ZERO_ADDRESS

    @property
    def exists(self) -> bool:
        """Indica se o usuário já foi registrado alguma vez."""
        return self.status_code != 0

    @property
    def active(self) -> bool:
        """Indica se o template vigente está ativo."""
        return self.status_code == 1

    @property
    def has_holder(self) -> bool:
        """Indica se o registro tem um titular (conta diferente do endereço zero)."""
        return int(self.holder, 16) != 0

    def to_dict(self) -> dict:
        """Dicionário serializável em JSON."""
        return asdict(self)


@dataclass
class BatchResult:
    """Resultado de ``send_many`` (medição de vazão sob carga sintética).

    Attributes:
        mode: ``"sequential"`` ou ``"concurrent"``.
        workers: número de remetentes/threads.
        pipeline: se os envios não esperaram o recibo um a um.
        n_submitted, n_ok, n_failed: contagens de transações.
        wall_ms: tempo de relógio de parede do primeiro envio até o último recibo em mãos.
        tps: ``n_ok / (wall_ms / 1000)``: transações confirmadas com sucesso por segundo,
            vistas pelo cliente.
        gas_used_total: soma do gás das transações mineradas.
        first_block, last_block, n_blocks: blocos que receberam as transações do lote.
        senders: contas remetentes usadas.
        results: um ``TxResult`` por chamada, na ordem de entrada.
    """

    mode: str
    workers: int
    pipeline: bool
    n_submitted: int
    n_ok: int
    n_failed: int
    wall_ms: float
    tps: float
    gas_used_total: int
    first_block: int | None
    last_block: int | None
    n_blocks: int
    senders: list[str]
    results: list[TxResult]

    @property
    def latencies_ms(self) -> list[float]:
        """Latências das transações bem-sucedidas, na ordem de entrada."""
        return [r.latency_ms for r in self.results if r.ok and r.latency_ms is not None]

    def to_dict(self, include_results: bool = True) -> dict:
        """Dicionário serializável em JSON (``include_results=False`` omite o detalhe por transação)."""
        data = {k: v for k, v in self.__dict__.items() if k != "results"}
        if include_results:
            data["results"] = [r.to_dict() for r in self.results]
        return data


@dataclass
class _Pending:
    operation: str
    tx_hash: str
    sender: str
    to: str | None
    data: str
    nonce: int | None
    t_start: float
    t_submitted: float


# ---------------------------------------------------------------------------- cliente
class IrisRegistryClient:
    """Cliente do contrato IrisRegistry sobre um nó EVM local.

    Args:
        rpc_url: URL HTTP do nó (por exemplo ``http://127.0.0.1:8545``).
        address: endereço de um contrato já implantado (``None`` para chamar ``deploy()`` depois).
        project_dir: pasta do projeto Hardhat, de onde vem o artefato (ABI + bytecode).
        artifact: artefato já carregado (evita ler/compilar de novo).
        owner: conta proprietária (padrão: conta 0 do nó).
        operators: contas operadoras a usar como remetentes (padrão: definidas por ``deploy()``
            ou lidas do arquivo de implantação).
        gas_limit: limite de gás por transação das quatro operações.
        receipt_timeout_s: tempo máximo de espera por um recibo.
        receipt_poll_ms: intervalo entre consultas do recibo (resolução da latência medida
            quando a mineração é por intervalo).
        request_timeout_s: tempo limite de cada requisição HTTP.
        chain_id: chainId esperado (conferido em ``check_connection``).

    O objeto pode ser usado por várias threads: cada thread ganha a própria conexão HTTP.
    """

    def __init__(
        self,
        rpc_url: str,
        address: str | None = None,
        *,
        project_dir: str | os.PathLike | None = None,
        artifact: Mapping[str, Any] | None = None,
        owner: str | None = None,
        operators: Sequence[str] | None = None,
        gas_limit: int = DEFAULT_GAS_LIMIT,
        receipt_timeout_s: float = 60.0,
        receipt_poll_ms: float = 2.0,
        request_timeout_s: float = 30.0,
        chain_id: int = DEFAULT_CHAIN_ID,
    ) -> None:
        self.rpc_url = str(rpc_url)
        self.project_dir = Path(project_dir) if project_dir is not None else default_project_dir()
        self._artifact = dict(artifact) if artifact is not None else load_artifact(self.project_dir)
        self.abi: list[dict] = list(self._artifact["abi"])
        self.gas_limit = int(gas_limit)
        self.receipt_timeout_s = float(receipt_timeout_s)
        self.receipt_poll_ms = float(receipt_poll_ms)
        self.request_timeout_s = float(request_timeout_s)
        self.chain_id = int(chain_id)
        self.address: str | None = to_checksum_address(address) if address else None
        self.deploy_block: int | None = None
        self._owner: str | None = to_checksum_address(owner) if owner else None
        self.operators: list[str] = [to_checksum_address(a) for a in (operators or [])]
        self._accounts: list[str] | None = None
        self._local = threading.local()
        self._codec_contract = Web3().eth.contract(abi=self.abi)  # só para codificar chamadas
        self._errors = self._index_errors(self.abi)
        self._events = self._index_events(self.abi)

    # ------------------------------------------------------------------ construção
    @classmethod
    def from_config(cls, cfg, address: str | None = None, load_deployment: bool = True) -> "IrisRegistryClient":
        """Cria o cliente a partir da seção ``chain`` da configuração.

        Se ``address`` não for dado e ``load_deployment`` for verdadeiro, usa o arquivo
        ``chain.deployment`` quando ele existe e o contrato ainda está no nó; caso
        contrário o cliente fica sem endereço, à espera de ``deploy()``.
        """
        chain = cfg.chain
        client = cls(
            str(chain.rpc_url),
            address=address,
            project_dir=resolve_path(cfg, chain.get("project_dir", "blockchain")),
            gas_limit=int(chain.get("gas_limit", DEFAULT_GAS_LIMIT)),
            receipt_timeout_s=float(chain.get("receipt_timeout_s", 60.0)),
            receipt_poll_ms=float(chain.get("receipt_poll_ms", 2.0)),
            chain_id=int(chain.get("chain_id", DEFAULT_CHAIN_ID)),
        )
        if address is None and load_deployment:
            path = deployment_path_from_config(cfg)
            if path.exists():
                try:
                    client.attach_deployment(path)
                except ChainError as exc:
                    log.warning("implantação em %s ignorada: %s", path, exc)
        return client

    @classmethod
    def from_deployment(cls, path: str | os.PathLike, rpc_url: str | None = None, **kwargs: Any) -> "IrisRegistryClient":
        """Cria o cliente a partir de um arquivo ``blockchain/deployments/<rede>.json``."""
        info = json.loads(Path(path).read_text(encoding="utf-8"))
        url = rpc_url or info.get("rpcUrl")
        if not url:
            raise ChainError(f"{path} não tem rpcUrl; informe rpc_url")
        client = cls(url, **kwargs)
        client.attach_deployment(path)
        return client

    def attach_deployment(self, path: str | os.PathLike) -> dict:
        """Aponta o cliente para a implantação descrita no arquivo, conferindo que ela existe no nó.

        Um nó Hardhat perde o estado ao reiniciar; por isso o código no endereço é
        comparado com o bytecode do artefato antes de aceitar o arquivo.
        """
        info = json.loads(Path(path).read_text(encoding="utf-8"))
        address = to_checksum_address(info["address"])
        code = self._rpc("eth_getCode", [address, "latest"])
        if code in (None, "0x"):
            raise ChainError(
                f"não há contrato em {address} neste nó (o nó foi reiniciado?); faça uma nova implantação"
            )
        if not _same_runtime_code(code, self._artifact):
            raise ChainError(f"o código em {address} não corresponde ao artefato atual do {CONTRACT_NAME}")
        self.address = address
        self.deploy_block = info.get("blockNumber")
        self._owner = to_checksum_address(info["owner"]) if info.get("owner") else self._owner
        self.operators = [to_checksum_address(a) for a in info.get("operators", [])]
        return info

    # ------------------------------------------------------------------ conexão e contas
    @property
    def w3(self) -> Web3:
        """Instância ``Web3`` da thread corrente (uma conexão HTTP por thread)."""
        w3 = getattr(self._local, "w3", None)
        if w3 is None:
            w3 = Web3(HTTPProvider(self.rpc_url, request_kwargs={"timeout": self.request_timeout_s}))
            self._local.w3 = w3
            self._local.contract = None
            self._local.contract_address = None
        return w3

    @property
    def contract(self):
        """Contrato web3 ligado ao endereço atual (para chamadas de leitura e decodificação)."""
        w3 = self.w3
        address = self._require_address()
        if self._local.contract is None or self._local.contract_address != address:
            self._local.contract = w3.eth.contract(address=address, abi=self.abi)
            self._local.contract_address = address
        return self._local.contract

    @property
    def accounts(self) -> list[str]:
        """Contas de desenvolvimento desbloqueadas do nó (endereços com checksum)."""
        if self._accounts is None:
            self._accounts = [to_checksum_address(a) for a in self._rpc("eth_accounts", [])]
            if not self._accounts:
                raise ChainError("o nó não expõe contas desbloqueadas")
        return self._accounts

    @property
    def owner(self) -> str:
        """Conta proprietária (padrão: conta 0 do nó)."""
        if self._owner is None:
            self._owner = self.accounts[0]
        return self._owner

    @property
    def operator(self) -> str:
        """Remetente padrão das quatro operações: a primeira operadora, ou a proprietária."""
        return self.operators[0] if self.operators else self.owner

    def check_connection(self) -> dict:
        """Confere que o nó responde e tem o chainId esperado; devolve informações do nó."""
        chain_id = int(self._rpc("eth_chainId", []), 16)
        if chain_id != self.chain_id:
            raise ChainError(f"chainId inesperado em {self.rpc_url}: {chain_id} (esperado {self.chain_id})")
        return {
            "rpc_url": self.rpc_url,
            "chain_id": chain_id,
            "client_version": self._rpc("web3_clientVersion", []),
            "block_number": int(self._rpc("eth_blockNumber", []), 16),
            "automine": self._rpc_optional("hardhat_getAutomine"),
            "accounts": len(self.accounts),
        }

    def rpc_roundtrip_ms(self, n: int = 200) -> dict:
        """Mede o custo fixo de uma ida e volta JSON-RPC (``eth_chainId``), em milissegundos.

        Serve de piso para interpretar as latências: cada operação faz ao menos duas
        requisições (envio e recibo), e esse custo é do cliente HTTP e do nó, não do contrato.
        """
        if n < 1:
            raise ValueError("n deve ser >= 1")
        self._rpc("eth_chainId", [])  # abre a conexão fora da medição
        samples = []
        for _ in range(n):
            started = time.perf_counter()
            self._rpc("eth_chainId", [])
            samples.append((time.perf_counter() - started) * 1000.0)
        samples.sort()
        return {
            "n": n,
            "median_ms": samples[n // 2] if n % 2 else (samples[n // 2 - 1] + samples[n // 2]) / 2.0,
            "p95_ms": samples[min(n - 1, int(round(0.95 * (n - 1))))],
            "min_ms": samples[0],
            "max_ms": samples[-1],
        }

    # ------------------------------------------------------------------ implantação
    def deploy(
        self,
        n_operators: int = 1,
        operators: Sequence[str] | None = None,
        save_to: str | os.PathLike | None = None,
    ) -> TxResult:
        """Implanta um novo IrisRegistry a partir da conta proprietária e autoriza as operadoras.

        Args:
            n_operators: quantas contas do nó (índices 1..N) autorizar como operadoras.
            operators: lista explícita de contas a autorizar (substitui ``n_operators``).
            save_to: se dado, grava o arquivo de implantação nesse caminho.

        Returns:
            ``TxResult`` da transação de implantação (``contract_address`` preenchido).
        """
        if operators is None:
            if not 0 <= n_operators <= len(self.accounts) - 1:
                raise ValueError(f"n_operators deve estar entre 0 e {len(self.accounts) - 1}")
            operators = self.accounts[1 : 1 + n_operators]
        chosen = [to_checksum_address(a) for a in operators]

        pending = self._submit("deploy", None, str(self._artifact["bytecode"]), self.owner, DEPLOY_GAS_LIMIT, None)
        result, receipt = self._wait(pending)
        address = receipt.get("contractAddress")
        if not address:
            raise ChainError("o recibo da implantação não traz o endereço do contrato")
        self.address = to_checksum_address(address)
        self.deploy_block = result.block_number
        result.contract_address = self.address
        self.operators = []
        for account in chosen:
            self.set_operator(account, True)
        self.operators = chosen
        log.info(
            "IrisRegistry implantado em %s (bloco %s, gás %s, %d operadora(s))",
            self.address, result.block_number, result.gas_used, len(chosen),
        )
        if save_to is not None:
            self.save_deployment(save_to, result)
        return result

    def save_deployment(self, path: str | os.PathLike, deploy_result: TxResult | None = None) -> Path:
        """Grava o arquivo de implantação no mesmo formato do script ``scripts/deploy.ts``."""
        address = self._require_address()
        path = Path(path)
        info = {
            "schema": "irisauth-deployment/1",
            "contract": CONTRACT_NAME,
            "network": path.stem,
            "ephemeral": False,
            "chainId": self.chain_id,
            "rpcUrl": self.rpc_url,
            "address": address,
            "owner": self.owner,
            "operators": list(self.operators),
            "txHash": deploy_result.tx_hash if deploy_result else None,
            "blockNumber": deploy_result.block_number if deploy_result else self.deploy_block,
            "gasUsed": deploy_result.gas_used if deploy_result else None,
            "deployedBytecodeBytes": (len(str(self._artifact["deployedBytecode"])) - 2) // 2,
            "abiPath": ARTIFACT_REL_PATH,
            "deployedBy": "irisauth.chain.client",
            "deployedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        return path

    # ------------------------------------------------------------------ operações
    def set_operator(self, account: str, authorized: bool = True) -> TxResult:
        """Autoriza ou desautoriza uma conta operadora (enviada pela proprietária)."""
        return self._transact("setOperator", [to_checksum_address(account), bool(authorized)], self.owner)

    def register(self, user_id, template_hash, sender: str | None = None, holder: str | None = None) -> TxResult:
        """Registra o primeiro template do usuário (``registerTemplate``).

        ``holder`` é a conta do titular, que passa a poder revogar este registro (e só
        ele); ``None`` grava o endereço zero, isto é, um registro sem titular, que só a
        proprietária e as operadoras revogam. O titular não muda na reemissão.
        """
        return self._transact(
            "registerTemplate", [to_bytes32(user_id), to_bytes32(template_hash), _holder_address(holder)], sender
        )

    def log_verification(self, user_id, template_hash, matched: bool, sender: str | None = None) -> TxResult:
        """Registra uma tentativa de verificação (``logVerification``).

        ``matched`` é o resultado da comparação biométrica feita fora da cadeia;
        ``TxResult.accepted`` traz a decisão final calculada pelo contrato
        (``matched`` E template ativo E hash igual ao vigente), lida do evento emitido.
        """
        return self._transact(
            "logVerification", [to_bytes32(user_id), to_bytes32(template_hash), bool(matched)], sender
        )

    def revoke(self, user_id, sender: str | None = None) -> TxResult:
        """Revoga o template vigente do usuário (``revokeTemplate``).

        Além da proprietária e das operadoras, o titular do registro pode enviar a
        revogação (``sender=<conta do titular>``); o evento ``Revoked`` traz ``by_holder``.
        """
        return self._transact("revokeTemplate", [to_bytes32(user_id)], sender)

    def reissue(self, user_id, new_template_hash, sender: str | None = None) -> TxResult:
        """Emite um novo template para o usuário, a partir de ativo ou revogado (``reissueTemplate``)."""
        return self._transact("reissueTemplate", [to_bytes32(user_id), to_bytes32(new_template_hash)], sender)

    # ------------------------------------------------------------------ consultas
    def _call_view(self, name: str, args: Sequence[Any] = ()) -> Any:
        """Chamada de leitura (``eth_call``) de uma função ``view`` do contrato.

        Ponto único das consultas: aqui a chamada vai pelo contrato do web3.py; uma variante
        do cliente com outro transporte sobrescreve só este método. Devolve o valor da
        função, ou a sequência de valores quando ela tem mais de uma saída.
        """
        return getattr(self.contract.functions, name)(*args).call()

    def get_record(self, user_id) -> Record:
        """Registro atual do usuário (campos zerados e ``status == "None"`` se nunca registrado)."""
        template_hash, status, version, registered_at, updated_at, holder = self._call_view(
            "getRecord", [to_bytes32(user_id)]
        )
        return Record(
            template_hash="0x" + bytes(template_hash).hex(),
            status=STATUS_NAMES[int(status)],
            status_code=int(status),
            version=int(version),
            registered_at=int(registered_at),
            updated_at=int(updated_at),
            holder=to_checksum_address(holder),
        )

    def is_active(self, user_id) -> bool:
        """Indica se o usuário tem um template ativo."""
        return bool(self._call_view("isActive", [to_bytes32(user_id)]))

    def is_current_template(self, user_id, template_hash) -> bool:
        """Indica se o hash é o template vigente e ativo do usuário (sem gravar na auditoria)."""
        return bool(self._call_view("isCurrentTemplate", [to_bytes32(user_id), to_bytes32(template_hash)]))

    def template_hash_used(self, template_hash) -> bool:
        """Indica se o hash já foi usado alguma vez (e portanto não pode ser registrado de novo)."""
        return bool(self._call_view("templateHashUsed", [to_bytes32(template_hash)]))

    def is_operator(self, account: str) -> bool:
        """Indica se a conta é uma operadora autorizada."""
        return bool(self._call_view("isOperator", [to_checksum_address(account)]))

    def is_authorized(self, account: str) -> bool:
        """Indica se a conta pode executar as quatro operações (proprietária ou operadora).

        O titular de um registro não entra aqui: ele só revoga o próprio registro.
        """
        return bool(self._call_view("isAuthorized", [to_checksum_address(account)]))

    def contract_owner(self) -> str:
        """Conta proprietária gravada no contrato."""
        return to_checksum_address(self._call_view("owner"))

    # ------------------------------------------------------------------ trilha de auditoria
    def events(self, user_id, from_block: int | None = None, to_block: int | str = "latest") -> list[dict]:
        """Trilha de auditoria de um usuário: eventos decodificados em ordem cronológica.

        Cada item é um dicionário com ``event``, ``block_number``, ``log_index``, ``tx_hash``
        e os argumentos do evento em snake_case (``user_id``, ``template_hash``, ``matched``,
        ``accepted``, ``status``, ``version``, ``operator``, ``timestamp``...). Valores
        ``bytes32`` vêm como ``0x`` + 64 hex; ``status`` vem pelo nome, com ``status_code``.
        ``Registered`` traz ``holder`` (endereço zero se não há titular) e ``Revoked`` traz
        ``by_holder`` (verdadeiro se quem revogou é a conta do titular).
        """
        topic0 = ["0x" + self._event_topic(name).hex() for name in _USER_EVENTS]
        return self._get_events([topic0, to_hex32(user_id)], from_block, to_block)

    def all_events(self, from_block: int | None = None, to_block: int | str = "latest") -> list[dict]:
        """Todos os eventos do contrato (inclui ``OperatorSet``), em ordem cronológica."""
        return self._get_events([], from_block, to_block)

    # ------------------------------------------------------------------ carga (vazão)
    def send_many(
        self,
        calls: Iterable[Sequence[Any]],
        mode: str = "sequential",
        senders: Sequence[str] | None = None,
        workers: int | None = None,
        pipeline: bool = False,
    ) -> BatchResult:
        """Envia muitas transações e mede a vazão vista pelo cliente.

        Args:
            calls: sequência de ``(operação, *argumentos)``, por exemplo
                ``("logVerification", uid, template_hash, True)``. A operação é o nome da
                função do contrato (ver ``OPERATIONS``). ``registerTemplate`` aceita
                ``(uid, template_hash)`` (sem titular) ou ``(uid, template_hash, holder)``.
            mode: ``"sequential"``: um remetente, uma transação por vez.
                ``"concurrent"``: várias threads, cada uma com a PRÓPRIA conta remetente e
                o próprio contador de nonce (as chamadas são distribuídas em rodízio).
            senders: contas remetentes autorizadas (padrão: ``self.operators``). No modo
                concorrente, uma thread por conta.
            workers: limita o número de threads/contas no modo concorrente.
            pipeline: se verdadeiro, cada thread envia todas as suas transações com nonces
                explícitos consecutivos sem esperar os recibos e só depois os coleta
                (carga em rajada; com mineração por intervalo, várias transações por bloco).
                Se falso, cada thread espera o recibo antes do próximo envio (laço fechado).
                No modo pipeline, a latência de cada transação vai do envio até o cliente
                observar pela primeira vez o bloco que a contém (uma thread acompanha a
                cabeça da cadeia), e não até a coleta do recibo, que acontece só no fim.

        Os nonces são sempre explícitos e gerenciados localmente por conta: cada conta é
        usada por uma única thread, que envia em ordem, de modo que não há lacunas nem
        disputas. A codificação do calldata é feita antes de o cronômetro começar e a
        decodificação dos eventos depois de ele parar, para medir a cadeia e não o Python.
        A ordem relativa entre transações de threads diferentes não é garantida: use
        chamadas independentes entre si (por exemplo, usuários distintos).

        Transações revertidas não interrompem o lote: aparecem com ``status == 0`` e ``error``.
        """
        if mode not in ("sequential", "concurrent"):
            raise ValueError("mode deve ser 'sequential' ou 'concurrent'")
        to = self._require_address()
        encoded = [(str(call[0]), self._encode(str(call[0]), self._normalize_args(str(call[0]), call[1:]))) for call in calls]
        if not encoded:
            raise ValueError("nenhuma chamada para enviar")
        available = [to_checksum_address(a) for a in (senders or self.operators or [self.owner])]
        if mode == "sequential":
            chosen = available[:1]
        else:
            limit = workers if workers is not None else len(available)
            if limit < 1 or limit > len(available):
                raise ValueError(
                    f"workers={limit} exige ao menos {limit} contas remetentes (há {len(available)}); "
                    "implante com mais operadoras (deploy(n_operators=...))"
                )
            chosen = available[:limit]
        if len(set(chosen)) != len(chosen):
            raise ValueError("as contas remetentes devem ser distintas (uma thread por conta)")

        n_workers = len(chosen)
        slots: list[tuple[TxResult, list] | None] = [None] * len(encoded)
        starts: list[float | None] = [None] * len(encoded)
        assignments = [list(range(w, len(encoded), n_workers)) for w in range(n_workers)]
        barrier = threading.Barrier(n_workers + 1)
        failures: list[BaseException] = []

        def worker(sender: str, indices: list[int]) -> None:
            try:
                nonce = self._next_nonce(sender)
                barrier.wait()
                if pipeline:
                    sent: list[tuple[int, _Pending]] = []
                    for i in indices:
                        operation, data = encoded[i]
                        try:
                            sent.append((i, self._submit(operation, to, data, sender, self.gas_limit, nonce)))
                            starts[i] = sent[-1][1].t_start
                            nonce += 1
                        except ContractRevert as exc:  # automine: a reversão aparece já no envio
                            slots[i] = (self._failed(operation, sender, nonce, exc), [])
                            nonce = self._next_nonce(sender)
                    for i, pending in sent:
                        slots[i] = self._wait_tolerant(pending)
                else:
                    for i in indices:
                        operation, data = encoded[i]
                        try:
                            pending = self._submit(operation, to, data, sender, self.gas_limit, nonce)
                            nonce += 1
                            slots[i] = self._wait_tolerant(pending)
                        except ContractRevert as exc:
                            slots[i] = (self._failed(operation, sender, nonce, exc), [])
                            nonce = self._next_nonce(sender)
            except BaseException as exc:  # noqa: BLE001 - repassado à thread principal
                failures.append(exc)
                barrier.abort()

        # No modo pipeline os recibos só são coletados depois de todos os envios; para que a
        # latência não inclua essa espera, uma thread observa a cabeça da cadeia e anota quando
        # cada bloco foi visto pela primeira vez pelo cliente.
        block_seen: dict[int, float] = {}
        stop_watching = threading.Event()
        watching = threading.Event()

        def watch_blocks() -> None:
            last = int(self._rpc("eth_blockNumber", []), 16)
            watching.set()  # linha de base lida: os envios já podem começar
            poll_s = max(self.receipt_poll_ms, 0.5) / 1000.0
            while True:
                stopping = stop_watching.is_set()
                head = int(self._rpc("eth_blockNumber", []), 16)
                now = time.perf_counter()
                for number in range(last + 1, head + 1):
                    block_seen[number] = now
                last = max(last, head)
                if stopping:
                    return
                time.sleep(poll_s)

        def guarded_watch() -> None:
            try:
                watch_blocks()
            except BaseException as exc:  # noqa: BLE001 - repassado à thread principal
                failures.append(exc)
            finally:
                watching.set()

        threads = [
            threading.Thread(target=worker, args=(sender, indices), name=f"iris-sender-{w}", daemon=True)
            for w, (sender, indices) in enumerate(zip(chosen, assignments))
        ]
        watcher = threading.Thread(target=guarded_watch, name="iris-block-watcher", daemon=True) if pipeline else None
        for thread in threads:
            thread.start()
        if watcher is not None:
            watcher.start()
            watching.wait(timeout=self.request_timeout_s)
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        started = time.perf_counter()
        for thread in threads:
            thread.join()
        wall_ms = (time.perf_counter() - started) * 1000.0
        if watcher is not None:
            stop_watching.set()
            watcher.join()
        if failures:
            raise ChainError(f"falha no envio em lote: {failures[0]}") from failures[0]

        results: list[TxResult] = []
        for i, slot in enumerate(slots):
            assert slot is not None
            result, raw_logs = slot
            t_start = starts[i]
            if pipeline and result.ok and t_start is not None and result.block_number in block_seen:
                observed_ms = (block_seen[result.block_number] - t_start) * 1000.0
                result.latency_ms = max(observed_ms, result.submit_ms or 0.0)
            self._attach_events(result, raw_logs)
            results.append(result)
        blocks = sorted({r.block_number for r in results if r.block_number is not None})
        n_ok = sum(1 for r in results if r.ok)
        return BatchResult(
            mode=mode,
            workers=n_workers,
            pipeline=bool(pipeline),
            n_submitted=len(results),
            n_ok=n_ok,
            n_failed=len(results) - n_ok,
            wall_ms=wall_ms,
            tps=n_ok / (wall_ms / 1000.0) if wall_ms > 0 else float("nan"),
            gas_used_total=sum(r.gas_used or 0 for r in results),
            first_block=blocks[0] if blocks else None,
            last_block=blocks[-1] if blocks else None,
            n_blocks=len(blocks),
            senders=list(chosen),
            results=results,
        )

    # ------------------------------------------------------------------ internos: RPC
    def _rpc(self, method: str, params: Sequence[Any]) -> Any:
        """Chamada JSON-RPC crua pelo provedor do web3 (sem middlewares, uma requisição HTTP)."""
        try:
            response = self.w3.provider.make_request(method, list(params))
        except Exception as exc:  # noqa: BLE001 - erros de rede do requests/web3
            raise ChainError(f"falha de comunicação com o nó em {self.rpc_url} ({method}): {exc}") from exc
        if "error" in response and response["error"] is not None:
            raise _RpcError(method, response["error"])
        return response.get("result")

    def _rpc_optional(self, method: str) -> Any:
        try:
            return self._rpc(method, [])
        except ChainError:
            return None

    def _next_nonce(self, sender: str) -> int:
        return int(self._rpc("eth_getTransactionCount", [sender, "pending"]), 16)

    def _require_address(self) -> str:
        if self.address is None:
            raise ChainError("contrato ainda não implantado: chame deploy() ou informe o endereço")
        return self.address

    # ------------------------------------------------------------------ internos: transações
    def _normalize_args(self, operation: str, args: Sequence[Any]) -> list[Any]:
        if operation == "registerTemplate":
            # O titular é opcional: sem o terceiro argumento vale o endereço zero.
            if len(args) not in (2, 3):
                raise ValueError("registerTemplate espera (user_id, template_hash) ou (user_id, template_hash, holder)")
            holder = _holder_address(args[2] if len(args) == 3 else None)
            return [to_bytes32(args[0]), to_bytes32(args[1]), holder]
        if operation == "reissueTemplate":
            if len(args) != 2:
                raise ValueError("reissueTemplate espera (user_id, template_hash)")
            return [to_bytes32(args[0]), to_bytes32(args[1])]
        if operation == "logVerification":
            if len(args) != 3:
                raise ValueError("logVerification espera (user_id, template_hash, matched)")
            return [to_bytes32(args[0]), to_bytes32(args[1]), bool(args[2])]
        if operation == "revokeTemplate":
            if len(args) != 1:
                raise ValueError("revokeTemplate espera (user_id,)")
            return [to_bytes32(args[0])]
        raise ValueError(f"operação desconhecida: {operation!r} (válidas: {OPERATIONS})")

    def _encode(self, operation: str, args: Sequence[Any]) -> str:
        return self._codec_contract.encode_abi(operation, args=list(args))

    def _transact(self, operation: str, args: Sequence[Any], sender: str | None) -> TxResult:
        to = self._require_address()
        account = to_checksum_address(sender) if sender else (self.owner if operation == "setOperator" else self.operator)
        pending = self._submit(operation, to, self._encode(operation, args), account, self.gas_limit, None)
        result, receipt = self._wait(pending)
        self._attach_events(result, receipt.get("logs", []))
        return result

    def _submit(
        self, operation: str, to: str | None, data: str, sender: str, gas: int, nonce: int | None
    ) -> _Pending:
        tx: dict[str, Any] = {"from": sender, "data": data, "gas": hex(int(gas))}
        if to is not None:
            tx["to"] = to
        if nonce is not None:
            tx["nonce"] = hex(int(nonce))
        t_start = time.perf_counter()
        try:
            tx_hash = self._rpc("eth_sendTransaction", [tx])
        except _RpcError as exc:
            revert_data = _revert_data(exc.rpc_data)
            if exc.code == 3 or revert_data is not None:
                name, error_args = self._decode_error(revert_data or "0x")
                raise ContractRevert(operation, name, error_args, revert_data or "0x", message=exc.rpc_message) from exc
            raise
        t_submitted = time.perf_counter()
        return _Pending(operation, str(tx_hash), sender, to, data, nonce, t_start, t_submitted)

    def _wait(self, pending: _Pending) -> tuple[TxResult, dict]:
        """Espera o recibo; levanta ``ContractRevert`` se a transação foi minerada com falha."""
        deadline = time.perf_counter() + self.receipt_timeout_s
        poll_s = max(self.receipt_poll_ms, 0.0) / 1000.0
        while True:
            receipt = self._rpc("eth_getTransactionReceipt", [pending.tx_hash])
            if receipt is not None:
                break
            if time.perf_counter() > deadline:
                raise TransactionTimeout(
                    f"recibo de {pending.operation} ({pending.tx_hash}) não apareceu em {self.receipt_timeout_s:.0f} s; "
                    "o nó está minerando? (mineração por intervalo desligada ou automine desligado)"
                )
            time.sleep(poll_s)
        t_done = time.perf_counter()
        status = int(receipt["status"], 16)
        block_number = int(receipt["blockNumber"], 16)
        gas_used = int(receipt["gasUsed"], 16)
        if status != 1:
            name, error_args, data = self._replay_revert(pending, block_number)
            raise ContractRevert(
                pending.operation, name, error_args, data,
                tx_hash=pending.tx_hash, gas_used=gas_used, block_number=block_number,
            )
        result = TxResult(
            operation=pending.operation,
            tx_hash=pending.tx_hash,
            block_number=block_number,
            gas_used=gas_used,
            latency_ms=(t_done - pending.t_start) * 1000.0,
            submit_ms=(pending.t_submitted - pending.t_start) * 1000.0,
            status=1,
            sender=pending.sender,
            nonce=pending.nonce,
        )
        return result, receipt

    def _wait_tolerant(self, pending: _Pending) -> tuple[TxResult, list]:
        """Como ``_wait``, mas devolve a reversão como resultado com ``status == 0`` (uso em lote)."""
        try:
            result, receipt = self._wait(pending)
        except ContractRevert as exc:
            failed = self._failed(pending.operation, pending.sender, pending.nonce, exc)
            failed.submit_ms = (pending.t_submitted - pending.t_start) * 1000.0
            failed.latency_ms = (time.perf_counter() - pending.t_start) * 1000.0
            return failed, []
        return result, receipt.get("logs", [])

    @staticmethod
    def _failed(operation: str, sender: str, nonce: int | None, exc: ContractRevert) -> TxResult:
        return TxResult(
            operation=operation,
            tx_hash=exc.tx_hash,
            block_number=exc.block_number,
            gas_used=exc.gas_used,
            latency_ms=None,
            submit_ms=None,
            status=0,
            sender=sender,
            nonce=nonce,
            error=str(exc),
        )

    def _replay_revert(self, pending: _Pending, block_number: int) -> tuple[str | None, dict, str]:
        """Reexecuta a chamada no estado do bloco anterior para obter o motivo da reversão."""
        call = {"from": pending.sender, "data": pending.data}
        if pending.to is not None:
            call["to"] = pending.to
        try:
            self._rpc("eth_call", [call, hex(max(block_number - 1, 0))])
        except _RpcError as exc:
            data = _revert_data(exc.rpc_data) or "0x"
            name, error_args = self._decode_error(data)
            return name, error_args, data
        return None, {}, "0x"

    # ------------------------------------------------------------------ internos: ABI
    @staticmethod
    def _signature(item: Mapping[str, Any]) -> str:
        return f"{item['name']}({','.join(i['type'] for i in item['inputs'])})"

    @classmethod
    def _index_errors(cls, abi: Sequence[Mapping[str, Any]]) -> dict[bytes, Mapping[str, Any]]:
        return {keccak(text=cls._signature(item))[:4]: item for item in abi if item.get("type") == "error"}

    @classmethod
    def _index_events(cls, abi: Sequence[Mapping[str, Any]]) -> dict[bytes, Mapping[str, Any]]:
        return {keccak(text=cls._signature(item)): item for item in abi if item.get("type") == "event"}

    def _event_topic(self, name: str) -> bytes:
        for topic, item in self._events.items():
            if item["name"] == name:
                return topic
        raise ChainError(f"evento {name} ausente do ABI")

    def _decode_error(self, data: str) -> tuple[str | None, dict]:
        """Decodifica os dados de reversão: erro customizado do ABI, ``Error(string)`` ou ``Panic``."""
        try:
            raw = bytes.fromhex(data[2:] if data.startswith("0x") else data)
        except ValueError:
            return None, {}
        if len(raw) < 4:
            return None, {}
        selector, payload = raw[:4], raw[4:]
        try:
            if selector in self._errors:
                item = self._errors[selector]
                values = abi_decode([i["type"] for i in item["inputs"]], payload)
                return item["name"], {i["name"]: _plain(v, i["type"]) for i, v in zip(item["inputs"], values)}
            if selector == _ERROR_STRING_SELECTOR:
                return "Error", {"message": abi_decode(["string"], payload)[0]}
            if selector == _PANIC_SELECTOR:
                return "Panic", {"code": int(abi_decode(["uint256"], payload)[0])}
        except Exception:  # noqa: BLE001 - dados de reversão malformados
            return None, {}
        return None, {}

    def _decode_log(self, raw: Mapping[str, Any]) -> dict | None:
        """Decodifica um log (cru do JSON-RPC ou já formatado pelo web3) em um dicionário simples."""
        topics = [bytes(HexBytes(t)) for t in raw["topics"]]
        if not topics or topics[0] not in self._events:
            return None
        item = self._events[topics[0]]
        indexed = [i for i in item["inputs"] if i["indexed"]]
        plain_inputs = [i for i in item["inputs"] if not i["indexed"]]
        if len(topics) - 1 != len(indexed):
            return None
        values: dict[str, Any] = {}
        for inp, topic in zip(indexed, topics[1:]):
            values[inp["name"]] = abi_decode([inp["type"]], topic)[0]
        decoded = abi_decode([i["type"] for i in plain_inputs], bytes(HexBytes(raw["data"])))
        for inp, value in zip(plain_inputs, decoded):
            values[inp["name"]] = value

        event: dict[str, Any] = {
            "event": item["name"],
            "block_number": _to_int(raw["blockNumber"]),
            "log_index": _to_int(raw["logIndex"]),
            "tx_hash": "0x" + bytes(HexBytes(raw["transactionHash"])).hex(),
        }
        for inp in item["inputs"]:
            key = _snake(inp["name"])
            value = _plain(values[inp["name"]], inp["type"])
            if inp["name"] == "status":
                event["status"] = STATUS_NAMES[int(value)]
                event["status_code"] = int(value)
            else:
                event[key] = value
        return event

    def _attach_events(self, result: TxResult, raw_logs: Sequence[Mapping[str, Any]]) -> None:
        address = (self.address or "").lower()
        events = []
        for raw in raw_logs:
            if str(raw.get("address", "")).lower() != address:
                continue
            event = self._decode_log(raw)
            if event is not None:
                events.append(event)
        result.events = events
        if result.operation == "logVerification" and result.ok:
            logged = [e for e in events if e["event"] == "VerificationLogged"]
            if len(logged) != 1:
                raise ChainError(f"logVerification deveria emitir exatamente um VerificationLogged (emitiu {len(logged)})")
            result.accepted = bool(logged[0]["accepted"])

    def _get_events(self, topics: list, from_block: int | None, to_block: int | str) -> list[dict]:
        address = self._require_address()
        start = from_block if from_block is not None else (self.deploy_block or 0)
        params: dict[str, Any] = {
            "address": address,
            "fromBlock": hex(int(start)),
            "toBlock": to_block if isinstance(to_block, str) else hex(int(to_block)),
        }
        if topics:
            params["topics"] = topics
        logs = self._rpc("eth_getLogs", [params])
        events = [e for e in (self._decode_log(raw) for raw in logs) if e is not None]
        events.sort(key=lambda e: (e["block_number"], e["log_index"]))
        return events


# ---------------------------------------------------------------------------- utilitários
def _same_runtime_code(onchain: str, artifact: Mapping[str, Any]) -> bool:
    """Compara o bytecode implantado com o ``deployedBytecode`` do artefato.

    O compilador grava zeros no lugar de cada ``immutable`` (aqui, ``owner``) e a implantação
    os substitui pelo valor real; essas posições (``immutableReferences`` do artefato) são
    ignoradas na comparação. Todo o restante precisa ser idêntico.
    """
    a = bytearray.fromhex(onchain[2:])
    b = bytearray.fromhex(str(artifact["deployedBytecode"])[2:])
    if len(a) != len(b):
        return False
    for references in (artifact.get("immutableReferences") or {}).values():
        for ref in references:
            start, length = int(ref["start"]), int(ref["length"])
            a[start : start + length] = bytes(length)
            b[start : start + length] = bytes(length)
    return a == b


def _revert_data(data: Any) -> str | None:
    """Extrai os dados de reversão do campo ``error.data`` (string hexadecimal ou objeto)."""
    if isinstance(data, str) and data.startswith("0x"):
        return data
    if isinstance(data, Mapping):
        inner = data.get("data")
        if isinstance(inner, str) and inner.startswith("0x"):
            return inner
    return None


def _to_int(value: Any) -> int:
    return int(value, 16) if isinstance(value, str) else int(value)


def _snake(name: str) -> str:
    out = []
    for ch in name:
        if ch.isupper():
            out.append("_")
            out.append(ch.lower())
        else:
            out.append(ch)
    return "".join(out)


def _plain(value: Any, abi_type: str) -> Any:
    """Converte um valor decodificado do ABI em tipo simples e serializável."""
    if abi_type.startswith("bytes"):
        return "0x" + bytes(value).hex()
    if abi_type == "address":
        return to_checksum_address(value)
    if abi_type == "bool":
        return bool(value)
    if abi_type.startswith(("uint", "int")):
        return int(value)
    return value


def deployment_path_from_config(cfg) -> Path:
    """Caminho do arquivo de implantação definido em ``chain.deployment``."""
    return resolve_path(cfg, cfg.chain.get("deployment", "blockchain/deployments/localhost.json"))


# ---------------------------------------------------------------------------- CLI
@cli_errors
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cliente do contrato IrisRegistry no nó local (implantação, estado e trilha de auditoria)."
    )
    add_config_argument(parser)
    sub = parser.add_subparsers(dest="command", required=True)
    p_deploy = sub.add_parser("deploy", help="implanta o contrato no nó em execução e grava chain.deployment")
    p_deploy.add_argument("--operators", type=int, help="contas operadoras a autorizar (padrão: chain.n_operators)")
    sub.add_parser("info", help="mostra o nó, a implantação atual e as contas")
    p_events = sub.add_parser("events", help="imprime a trilha de auditoria (um JSON por linha)")
    p_events.add_argument("--user", help="userId (0x + 64 hex) para filtrar; sem ele, todos os eventos")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    path = deployment_path_from_config(cfg)

    try:
        client = IrisRegistryClient.from_config(cfg, load_deployment=args.command != "deploy")
        info = client.check_connection()
    except (ChainError, NodeError) as exc:
        raise RuntimeError(
            f"{exc}\nInicie o nó local com: python -m irisauth.chain.node --config {args.config}"
        ) from exc

    if args.command == "deploy":
        n_operators = args.operators if args.operators is not None else int(cfg.chain.get("n_operators", 1))
        result = client.deploy(n_operators=n_operators, save_to=path)
        print(f"IrisRegistry implantado em {client.address} (bloco {result.block_number}, gás {result.gas_used})")
        print(f"Proprietária: {client.owner}")
        for account in client.operators:
            print(f"Operadora:    {account}")
        print(f"Implantação gravada em {path}")
        return 0

    if args.command == "info":
        print(json.dumps(info, indent=2, ensure_ascii=False))
        if client.address is None:
            print(f"Nenhuma implantação válida em {path}. Rode o subcomando deploy.")
            return 1
        print(f"Contrato:     {client.address} (bloco de implantação {client.deploy_block})")
        print(f"Proprietária: {client.contract_owner()}")
        for account in client.operators:
            print(f"Operadora:    {account} (autorizada: {client.is_operator(account)})")
        return 0

    if client.address is None:
        raise RuntimeError(f"nenhuma implantação válida em {path}; rode o subcomando deploy")
    events = client.events(args.user) if args.user else client.all_events()
    for event in events:
        print(json.dumps(event, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
