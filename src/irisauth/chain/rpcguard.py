"""Guarda de RPC: único ponto de passagem entre o projeto e um ponto JSON-RPC público.

Toda leitura em rede pública passa por ``RpcGuard.call`` e todo envio por
``RpcGuard.send_raw``. O guarda concentra as travas de transporte da etapa em testnet:

- **lista de métodos**: ``call`` só aceita ``READ_METHODS``; ``eth_sendTransaction``,
  ``eth_sign``, ``personal_*`` e ``eth_accounts`` não existem neste caminho, e
  ``eth_sendRawTransaction`` só sai por ``send_raw``;
- **nó conferido antes de cada envio**: ``send_raw`` faz ``eth_chainId`` no mesmo ponto,
  imediatamente antes de cada ``eth_sendRawTransaction`` (primeiro envio, retransmissão,
  repetição, substituição, reconciliação, troca de ponto). Chain ID diferente: nada é enviado;
- **marcos e finalidade**: ``verify`` confere chain ID e marcos fixados; ``finalized_agreement``
  exige o mesmo hash de ``finalized`` em dois operadores distintos. Em rede pública,
  ``send_raw`` recusa um ponto que ainda não passou pelas duas conferências;
- **limitador e recuo**: balde de fichas por ponto, recuo exponencial com sorteio,
  ``Retry-After`` respeitado, quarentena depois de falhas seguidas, rodízio para o ``fallback``
  e substituição da testemunha pelo terceiro operador;
- **sigilo da URL**: a URL de um ponto (que pode trazer chave de acesso) nunca aparece em
  ``repr``, log, exceção, evento ou registro; só nome, operador e ``esquema://host``.

O transporte é o ``HTTPProvider`` do web3, o mesmo do cliente local, sem a repetição
automática da biblioteca (que reenviaria ``eth_sendRawTransaction`` sozinha) e sem cache.

Exemplo (ensaio, só leitura):
    from irisauth.chain.networks import PINNED_CHECKPOINTS
    from irisauth.chain.rpcguard import Endpoint, RpcGuard
    guard = RpcGuard(
        [Endpoint("publicnode", "send", "Allnodes", "https://ethereum-hoodi-rpc.publicnode.com"),
         Endpoint("ethpandaops", "witness", "ethPandaOps", "https://rpc.hoodi.ethpandaops.io")],
        chain_id=560048,
    )
    guard.verify(PINNED_CHECKPOINTS[560048])
    guard.finalized_agreement()
    head = guard.call("eth_getBlockByNumber", ["latest", False])
"""
from __future__ import annotations

import email.utils
import logging
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Final, Literal, Mapping, Sequence
from urllib.parse import parse_qsl, urlsplit

import requests
from eth_account.typed_transactions import TypedTransaction
from hexbytes import HexBytes
from web3.providers.rpc import HTTPProvider

from irisauth.chain.client import ChainError, _RpcError
from irisauth.chain.networks import (
    ALLOWED_CHAIN_IDS,
    LOCAL_CHAIN_ID,
    MAINNET_CHAIN_IDS,
    PINNED_CHECKPOINTS,
    SafetyRefusal,
    assert_chain_allowed,
    assert_endpoint_url,
    redact_url,
    rule_fingerprint,
    rules_name,
)

__all__ = [
    "READ_METHODS",
    "SEND_METHODS",
    "ROLES",
    "Endpoint",
    "RpcGuard",
    "RpcTransportError",
    "RpcRateLimited",
    "RpcEndpointsExhausted",
    "RpcCapabilityError",
    "RpcNotYetAvailable",
    "RpcResponseError",
    "OperatorQuorumError",
    "classify_rpc_error",
]

log = logging.getLogger(__name__)

#: Métodos de leitura aceitos por ``RpcGuard.call``. Qualquer outro é ``SafetyRefusal``.
READ_METHODS: Final[frozenset[str]] = frozenset(
    {
        "eth_chainId",
        "eth_blockNumber",
        "eth_getBlockByNumber",
        "eth_feeHistory",
        "eth_getBalance",
        "eth_getCode",
        "eth_getTransactionCount",
        "eth_getTransactionByHash",
        "eth_getTransactionReceipt",
        "eth_call",
        "eth_estimateGas",
        "eth_getLogs",
        "web3_clientVersion",
        "eth_config",
    }
)
#: Único método de envio, e só por ``RpcGuard.send_raw``.
SEND_METHODS: Final[frozenset[str]] = frozenset({"eth_sendRawTransaction"})
#: Papéis de um ponto: envio, testemunha (outro operador) e reserva (envio só por falha).
ROLES: Final[tuple[str, ...]] = ("send", "witness", "fallback")

_RATE_LIMIT_CODES: Final[frozenset[int]] = frozenset({-32005, -32029, -32011, 30})
_CAPABILITY_CODES: Final[frozenset[int]] = frozenset({-32601, 4444})
_CAPABILITY_RE: Final = re.compile(
    r"archive|pruned|missing trie node|earliest available|historical state|"
    r"state (is )?(not available|unavailable)|method (\S+ )?(not found|not supported|not available|does not exist)",
    re.IGNORECASE,
)
_RATE_LIMIT_RE: Final = re.compile(r"rate limit|too many requests|request timeout on the free plan", re.IGNORECASE)
_NOT_YET_RE: Final = re.compile(
    r"header not found|unknown block|block not found|block \S+ not found|could not find block|"
    r"header for hash not found|block number out of range",
    re.IGNORECASE,
)
_HEX32_RE: Final = re.compile(r"^0x[0-9a-fA-F]{64}$")
#: ``Retry-After`` acima disto não é esperado dentro de uma chamada: o ponto vai para a quarentena.
_RETRY_AFTER_QUARANTINE_MAX_S: Final[float] = 3600.0
_CHECKPOINT_TRIES: Final[int] = 3


# ---------------------------------------------------------------------------- sigilo da URL
class _UrlScrubber(logging.Filter):
    """Remove de textos e de registros de log os trechos secretos das URLs dos pontos.

    O urllib3 escreve o caminho da requisição em nível DEBUG (``"POST /v3/<chave> HTTP/1.1"``);
    o filtro, instalado nos registradores do transporte, troca esses trechos por ``<oculto>``.
    """

    _MIN_FRAGMENT: ClassVar[int] = 6

    def __init__(self) -> None:
        super().__init__()
        self._fragments: tuple[str, ...] = ()
        self._lock = threading.Lock()

    def register(self, url: str) -> None:
        parts = urlsplit(url)
        found: set[str] = set()
        tail = parts.path + (f"?{parts.query}" if parts.query else "")
        if tail not in ("", "/") or parts.fragment:
            found.add(url)
        for candidate in (tail, parts.path, parts.query, parts.fragment):
            if len(candidate) >= self._MIN_FRAGMENT:
                found.add(candidate)
        for segment in parts.path.split("/"):
            if len(segment) >= self._MIN_FRAGMENT:
                found.add(segment)
        for _, value in parse_qsl(parts.query, keep_blank_values=False):
            if len(value) >= self._MIN_FRAGMENT:
                found.add(value)
        with self._lock:
            merged = set(self._fragments) | found
            self._fragments = tuple(sorted(merged, key=len, reverse=True))

    def scrub(self, text: str) -> str:
        for fragment in self._fragments:
            if fragment in text:
                text = text.replace(fragment, "<oculto>")
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - registro malformado de terceiros: deixa passar como está
            return True
        cleaned = self.scrub(message)
        if cleaned != message:
            record.msg = cleaned
            record.args = None
        return True


_SCRUBBER: Final = _UrlScrubber()
_TRANSPORT_LOGGERS: Final[tuple[str, ...]] = (
    "urllib3.connectionpool",
    "web3.providers.HTTPProvider",
    "web3._utils.http_session_manager.HTTPSessionManager",
)


def _install_scrubber() -> None:
    for name in _TRANSPORT_LOGGERS:
        logging.getLogger(name).addFilter(_SCRUBBER)  # addFilter ignora filtro já instalado


# ---------------------------------------------------------------------------- erros
class RpcTransportError(ChainError):
    """Falha temporária de transporte: tempo esgotado, conexão, HTTP 5xx, corpo que não é JSON.

    A mensagem traz o nome do ponto, o host e a CLASSE da exceção original, nunca o texto dela
    (o do ``requests`` contém a URL). Código de saída 75 na linha de comando.
    """

    exit_code: ClassVar[int] = 75

    def __init__(
        self,
        message: str,
        *,
        endpoint: str | None = None,
        method: str | None = None,
        http_status: int | None = None,
        code: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.endpoint = endpoint
        self.method = method
        self.http_status = http_status
        self.code = code
        self.retry_after_s = retry_after_s


class RpcRateLimited(RpcTransportError):
    """O ponto limitou a taxa: HTTP 429 ou 408, erros -32005, -32029, -32011 e código 30."""


class RpcEndpointsExhausted(RpcTransportError):
    """Não sobrou ponto utilizável para o papel pedido (quarentena sem substituto). Código 75."""


class RpcCapabilityError(ChainError):
    """O ponto não serve o pedido: método ausente (-32601), histórico podado (-32602 "Archive…", 4444) ou bloqueio.

    Não é repetido: a classificação é por classe de erro, não por um código só.
    """

    def __init__(
        self,
        message: str,
        *,
        endpoint: str | None = None,
        method: str | None = None,
        http_status: int | None = None,
        code: int | None = None,
        rpc_message: str = "",
    ) -> None:
        super().__init__(message)
        self.endpoint = endpoint
        self.method = method
        self.http_status = http_status
        self.code = code
        self.rpc_message = rpc_message


class RpcNotYetAvailable(ChainError):
    """O servidor sorteado atrás do ponto ainda não viu o bloco pedido: repetir."""

    def __init__(
        self,
        message: str,
        *,
        endpoint: str | None = None,
        method: str | None = None,
        code: int | None = None,
        rpc_message: str = "",
    ) -> None:
        super().__init__(message)
        self.endpoint = endpoint
        self.method = method
        self.code = code
        self.rpc_message = rpc_message


class RpcResponseError(_RpcError):
    """Erro JSON-RPC devolvido pelo nó que não é de transporte nem de capacidade.

    Exemplos: reversão em ``eth_call`` ou ``eth_estimateGas`` (com ``rpc_data``), "nonce too low",
    "already known". Herda de ``irisauth.chain.client._RpcError`` para que o tratamento de
    reversão herdado do cliente (``except _RpcError``) continue valendo no caminho público.
    Atributos: ``method``, ``code``, ``rpc_message``, ``rpc_data`` e ``endpoint``.
    """

    def __init__(self, method: str, error: Mapping[str, Any], *, endpoint: str | None = None) -> None:
        super().__init__(method, error)
        self.endpoint = endpoint


class OperatorQuorumError(SafetyRefusal):
    """Menos de dois operadores distintos responderam: a conferência de ``finalized`` não vale."""


def classify_rpc_error(code: Any, message: str) -> Literal["rate_limited", "capability", "not_yet", "response"]:
    """Classifica um erro JSON-RPC por CLASSE (o mesmo pedido já devolveu -32602 e 4444 em 3 s).

    - ``"capability"``: método ausente ou histórico que o ponto não serve (não repetir);
    - ``"rate_limited"``: limite de taxa do provedor (repetir com recuo);
    - ``"not_yet"``: bloco ainda desconhecido do servidor sorteado (repetir);
    - ``"response"``: qualquer outro erro do nó (reversão, nonce, já conhecida): devolver a quem chamou.
    """
    text = message or ""
    number = code if isinstance(code, int) and not isinstance(code, bool) else None
    if number in _CAPABILITY_CODES or _CAPABILITY_RE.search(text):
        return "capability"
    if number in _RATE_LIMIT_CODES or _RATE_LIMIT_RE.search(text):
        return "rate_limited"
    if _NOT_YET_RE.search(text):
        return "not_yet"
    return "response"


# ---------------------------------------------------------------------------- pontos
@dataclass(frozen=True)
class Endpoint:
    """Um ponto JSON-RPC de um operador, com papel fixo na sessão.

    Attributes:
        name: nome curto, único no guarda (vai para diário e registros).
        role: ``"send"`` (envio, estimativa, recibos), ``"witness"`` (outro operador, só
            conferências) ou ``"fallback"`` (envio só por falha; terceiro operador).
        operator: quem opera o ponto (dois operadores distintos valem uma conferência).
        url: URL completa; nunca aparece em ``repr``, log, diário ou exceção.
    """

    name: str
    role: Literal["send", "witness", "fallback"]
    operator: str
    url: str = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ponto RPC sem nome")
        if self.role not in ROLES:
            raise ValueError(f"papel de ponto RPC inválido (use um de {ROLES})")
        if not isinstance(self.operator, str) or not self.operator.strip():
            raise ValueError("ponto RPC sem operador")
        assert_endpoint_url(self.url)

    @property
    def host(self) -> str:
        """``esquema://host[:porta]``: a única forma pública da URL."""
        return redact_url(self.url)

    def describe(self) -> dict[str, str]:
        """Descrição pública do ponto (sem URL), para diário, ``preflight.json`` e tabelas."""
        return {"name": self.name, "role": self.role, "operator": self.operator, "host": self.host}


class _GuardHTTPProvider(HTTPProvider):
    """``HTTPProvider`` do web3 com uma tentativa por chamada, sem cache e sem log da URL."""

    def make_request(self, method: Any, params: Any) -> Any:
        request_data = self.encode_rpc_request(method, params)
        raw_response = self._make_request(method, request_data)
        return self.decode_rpc_response(raw_response)


class _State:
    """Estado mutável de um ponto dentro do guarda (uso interno)."""

    def __init__(self, endpoint: Endpoint, rate: float, timeout_s: float, now: float) -> None:
        self.endpoint = endpoint
        self.session = requests.Session()
        self.session.trust_env = False  # sem proxy nem credencial de ~/.netrc herdados do ambiente
        self.provider = _GuardHTTPProvider(
            endpoint.url,
            request_kwargs={"timeout": timeout_s, "allow_redirects": False},
            session=self.session,
            exception_retry_configuration=None,
        )
        self.rate = rate
        self.tokens = max(1.0, rate)
        self.refilled_at = now
        self.consecutive_failures = 0
        self.quarantined_until = 0.0
        self.chain_checked = False
        self.verified = False
        self.agreed = False
        self.refused: str | None = None
        self.counters = {
            "requests": 0, "failures": 0, "rate_limited": 0, "capability_errors": 0,
            "not_yet_available": 0, "response_errors": 0, "quarantines": 0,
        }


def _parse_retry_after(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    try:
        seconds = float(text)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        seconds = when.timestamp() - time.time()
    if seconds != seconds:  # NaN
        return None
    return max(0.0, seconds)


def _same_operator(a: Endpoint, b: Endpoint) -> bool:
    return a.operator.strip().casefold() == b.operator.strip().casefold()


# ---------------------------------------------------------------------------- guarda
class RpcGuard:
    """Ponto de passagem obrigatória para ler e enviar em uma rede.

    Args:
        endpoints: pontos da rede; no máximo um por papel e um deles com o papel ``"send"``.
        chain_id: chain ID que todo ponto tem de responder. Com ``allow_send=True`` precisa
            estar em ``ALLOWED_CHAIN_IDS``; um guarda só de leitura aceita qualquer rede (é
            assim que se constrói a sonda de mainnet, e não há outro construtor).
        allow_send: ``False`` (padrão, ensaio) torna ``send_raw`` uma recusa.
        requests_per_second: fichas por segundo do limitador de cada ponto.
        request_timeout_s: tempo limite de cada requisição HTTP.
        recorder: recebe um dicionário por requisição (``kind == "request"``) e por evento
            (``kind == "event"``), sem URL; é o que alimenta ``rpc.jsonl``. Falha do gravador
            não interrompe a chamada: é contada em ``stats()["recorder_errors"]``.
        backoff_base_s, backoff_factor, backoff_max_s, attempts: recuo exponencial com sorteio.
        max_consecutive_failures, quarantine_s: falhas seguidas até a quarentena e a duração dela.
        sleep, clock, rng: pontos de injeção para os testes (relógio monotônico e sorteio).

    Papéis em ``call``: ``"send"`` é o ponto de envio vigente (muda no rodízio), ``"witness"`` é
    o ponto de conferência vigente (muda quando o terceiro operador substitui a testemunha) e
    ``"fallback"`` é sempre o ponto configurado como reserva.
    """

    def __init__(
        self,
        endpoints: Sequence[Endpoint],
        chain_id: int,
        *,
        allow_send: bool = False,
        requests_per_second: float = 4.0,
        request_timeout_s: float = 15.0,
        recorder: Callable[[dict], None] | None = None,
        backoff_base_s: float = 0.5,
        backoff_factor: float = 2.0,
        backoff_max_s: float = 30.0,
        attempts: int = 6,
        max_consecutive_failures: int = 3,
        quarantine_s: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        if isinstance(chain_id, bool) or not isinstance(chain_id, int) or chain_id <= 0:
            raise SafetyRefusal("chain ID do guarda inválido (esperado inteiro positivo)")
        if allow_send:
            assert_chain_allowed(chain_id)
        endpoints = tuple(endpoints)
        if not endpoints:
            raise ValueError("o guarda precisa de pelo menos um ponto RPC")
        if any(not isinstance(item, Endpoint) for item in endpoints):
            raise ValueError("endpoints deve conter objetos Endpoint")
        names = [item.name for item in endpoints]
        roles = [item.role for item in endpoints]
        if len(set(names)) != len(names):
            raise ValueError("nomes de ponto RPC repetidos")
        if len(set(roles)) != len(roles):
            raise ValueError("no máximo um ponto por papel (send, witness, fallback)")
        if "send" not in roles:
            raise ValueError('o guarda precisa de um ponto com o papel "send"')
        if requests_per_second <= 0 or request_timeout_s <= 0:
            raise ValueError("requests_per_second e request_timeout_s devem ser positivos")
        if attempts < 1 or max_consecutive_failures < 1 or quarantine_s < 0:
            raise ValueError("attempts e max_consecutive_failures devem ser pelo menos 1; quarantine_s, não negativo")
        if backoff_base_s < 0 or backoff_factor < 1 or backoff_max_s < 0:
            raise ValueError("parâmetros de recuo inválidos")

        self.chain_id: Final[int] = chain_id
        self.allow_send: Final[bool] = bool(allow_send)
        self._recorder = recorder
        self._backoff_base_s = float(backoff_base_s)
        self._backoff_factor = float(backoff_factor)
        self._backoff_max_s = float(backoff_max_s)
        self._attempts = int(attempts)
        self._max_failures = int(max_consecutive_failures)
        self._quarantine_s = float(quarantine_s)
        self._sleep = sleep
        self._clock = clock
        self._rng = rng or random.Random()

        _install_scrubber()
        now = self._clock()
        self._states: dict[str, _State] = {}
        for item in endpoints:
            _SCRUBBER.register(item.url)
            self._states[item.role] = _State(item, float(requests_per_second), float(request_timeout_s), now)
        self._send_role = "send"
        self._conference_role: str | None = "witness" if "witness" in self._states else None
        self._checkpoints: tuple[tuple[int, str], ...] | None = None

        self._lock = threading.RLock()
        self._switch_lock = threading.RLock()
        self._record_lock = threading.Lock()
        self._local = threading.local()
        self._deferred: list[dict] = []
        self._events: list[dict] = []
        self._rotations = 0
        self._substitutions = 0
        self._recorder_errors = 0
        self._limiter_wait_s = 0.0
        self._per_method: dict[str, int] = {}

    def __repr__(self) -> str:
        points = ", ".join(f"{s.endpoint.name}:{s.endpoint.role}" for s in self._states.values())
        return f"RpcGuard(chain_id={self.chain_id}, allow_send={self.allow_send}, endpoints=[{points}])"

    def close(self) -> None:
        """Entrega os registros adiados e fecha as conexões HTTP do guarda."""
        self.flush_records()
        for state in self._states.values():
            state.session.close()

    def __enter__(self) -> "RpcGuard":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ consulta de estado
    @property
    def endpoints(self) -> tuple[Endpoint, ...]:
        """Pontos configurados (o ``repr`` de cada um não traz a URL)."""
        return tuple(state.endpoint for state in self._states.values())

    def endpoint_for(self, role: str = "send") -> Endpoint:
        """Ponto que atende hoje o papel pedido (depois de rodízio ou substituição, o vigente)."""
        return self._state_for(role).endpoint

    def conference_role(self) -> str:
        """``"witness"``, ou o papel configurado do ponto que a substituiu nesta sessão."""
        with self._lock:
            if self._conference_role is None:
                raise SafetyRefusal("guarda sem segundo operador: não há ponto de conferência")
            return self._conference_role

    def stats(self) -> dict:
        """Contadores do guarda (sem URL): requisições, falhas, rodízios, eventos, por ponto e por método."""
        self.flush_records()
        with self._lock:
            now = self._clock()
            per_endpoint = {}
            total_requests = total_failures = 0
            for state in self._states.values():
                counters = dict(state.counters)
                total_requests += counters["requests"]
                total_failures += counters["failures"]
                per_endpoint[state.endpoint.name] = {
                    **state.endpoint.describe(),
                    **counters,
                    "consecutive_failures": state.consecutive_failures,
                    "quarantined": now < state.quarantined_until,
                    "verified": state.verified,
                    "finalized_agreed": state.agreed,
                    "refused": state.refused is not None,
                }
            return {
                "chain_id": self.chain_id,
                "allow_send": self.allow_send,
                "send_endpoint": self._states[self._send_role].endpoint.name,
                "conference_role": self._conference_role,
                "requests": total_requests,
                "failures": total_failures,
                "error_rate": (total_failures / total_requests) if total_requests else 0.0,
                "rotations": self._rotations,
                "substitutions": self._substitutions,
                "limiter_wait_s": self._limiter_wait_s,
                "recorder_errors": self._recorder_errors,
                "per_endpoint": per_endpoint,
                "per_method": dict(self._per_method),
                "events": [dict(event) for event in self._events],
            }

    def set_requests_per_second(self, requests_per_second: float) -> None:
        """Troca a taxa do limitador de todos os pontos (janela de rajada do degrau 3)."""
        if requests_per_second <= 0:
            raise ValueError("requests_per_second deve ser positivo")
        with self._lock:
            now = self._clock()
            for state in self._states.values():
                self._refill(state, now)
                state.rate = float(requests_per_second)
                state.tokens = min(state.tokens, max(1.0, state.rate))

    # ------------------------------------------------------------------ leitura
    def call(self, method: str, params: Sequence[Any] = (), *, role: str = "send", retry: bool = True) -> Any:
        """Chamada JSON-RPC de LEITURA pelo ponto que atende ``role``; devolve o campo ``result``.

        Só ``READ_METHODS``: método de envio aqui é ``SafetyRefusal`` (o envio é ``send_raw``), e
        qualquer outro método fora da lista também. Falha temporária é repetida com recuo
        (``retry=False`` faz uma tentativa só); depois de falhas seguidas o ponto vai para a
        quarentena e o guarda roda para o ``fallback`` (papel ``send``) ou usa o terceiro operador
        (papel ``witness``).

        Raises:
            SafetyRefusal: método fora da lista; ponto que respondeu outro chain ID.
            RpcTransportError, RpcRateLimited: falha temporária depois de todas as tentativas.
            RpcEndpointsExhausted: nenhum ponto utilizável para o papel.
            RpcCapabilityError: o ponto não serve o pedido (não repetido).
            RpcNotYetAvailable: bloco ainda desconhecido depois de todas as tentativas.
            RpcResponseError: outro erro JSON-RPC do nó (reversão, nonce etc.).
        """
        self._check_read_method(method)
        if role not in ROLES:
            raise ValueError(f"papel inválido (use um de {ROLES})")
        if isinstance(params, (str, bytes)) or not isinstance(params, Sequence):
            raise ValueError("params deve ser uma sequência de valores JSON")
        self.flush_records()
        params = list(params)
        failed: RpcCapabilityError | None = None
        try:
            return self._run(lambda: self._resolve(role), method, params, role=role, retry=retry)
        except RpcCapabilityError as exc:
            if role != "witness":
                raise
            failed = exc
        # erro de capacidade na testemunha: o terceiro operador a substitui nas conferências
        if self._substitute_conference(type(failed).__name__, required=False, bench_current=True) is None:
            raise failed
        return self._run(lambda: self._resolve(role), method, params, role=role, retry=retry)

    # ------------------------------------------------------------------ envio
    def reserve(self, n: int = 1, *, role: str = "send") -> float:
        """Reserva ``n`` fichas do limitador para esta thread, antes de ``t0``; devolve a espera em segundos.

        As próximas ``n`` requisições desta thread no mesmo ponto não esperam pelo limitador.
        ``send_raw`` consome duas (``eth_chainId`` e ``eth_sendRawTransaction``): com
        ``reserve(2)`` antes, a espera pela ficha fica fora do cronômetro e é gravada à parte.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n deve ser inteiro positivo")
        self.flush_records()
        state = self._state_for(role)
        waited = 0.0
        for _ in range(n):
            waited += self._acquire(state, use_prepaid=False)
        prepaid = self._prepaid()
        prepaid[state.endpoint.name] = prepaid.get(state.endpoint.name, 0) + n
        return waited

    def send_raw(self, raw: bytes, *, before_send: Callable[[], None] | None = None, role: str = "send") -> str:
        """ÚNICO caminho de ``eth_sendRawTransaction``; devolve o hash que o nó respondeu.

        No mesmo ponto e na mesma conexão: (1) ``eth_chainId``; (2) comparação com o chain ID do
        guarda e com ``ALLOWED_CHAIN_IDS`` (diferente: ``SafetyRefusal``, nada é enviado);
        (3) ``before_send()``, onde o remetente marca ``t0``, já depois da ida e volta do
        ``eth_chainId``; (4) ``eth_sendRawTransaction``. Uma tentativa por chamada: quem repete
        chama ``send_raw`` de novo, e a conferência se repete junto.

        O registro da requisição de envio só é entregue ao gravador na próxima atividade do guarda
        (ou em ``flush_records``), para que a gravação não entre na região cronometrada.

        Antes de tocar a rede o guarda confere que o bruto é uma transação tipo 2 com o chain ID
        do guarda. Em rede pública o ponto precisa ter passado por ``verify`` e por
        ``finalized_agreement`` (o rodízio refaz as duas conferências no ponto novo).

        Args:
            raw: transação assinada (bytes).
            before_send: chamado imediatamente antes do envio; se levantar, nada é enviado.
            role: ``"send"`` (ponto de envio vigente) ou ``"fallback"`` (fumaça do ponto reserva).

        Raises:
            SafetyRefusal: guarda de ensaio; bruto de outro tipo ou de outra rede; ponto não
                conferido; nó que respondeu outro chain ID.
            RpcTransportError: falha temporária em qualquer das duas requisições (não se sabe se
                o nó aceitou: quem chama consulta pelo hash local antes de decidir).
            RpcResponseError: o nó recusou a transação ("nonce too low", "already known" etc.).
        """
        if not self.allow_send:
            raise SafetyRefusal("guarda de ensaio (allow_send=False): nenhuma transação é enviada")
        assert_chain_allowed(self.chain_id)
        if role not in ("send", "fallback"):
            raise SafetyRefusal("envio só pelo ponto de envio vigente ou pelo ponto reserva")
        payload = self._check_raw(raw)
        self.flush_records()

        state = self._resolve(role)  # pode rodar para o fallback; confere o chain ID no primeiro uso
        if self.chain_id != LOCAL_CHAIN_ID and not (state.verified and state.agreed):
            raise SafetyRefusal(
                f"ponto {state.endpoint.name} ainda não conferido para envio: "
                "rode verify() (marcos) e finalized_agreement() (dois operadores) antes"
            )
        answer = self._request(state, "eth_chainId", [], role=role, attempt=1)
        node_chain = self._parse_chain_id(state, answer)
        if node_chain != self.chain_id or node_chain not in ALLOWED_CHAIN_IDS:
            raise self._refuse_chain(state, node_chain)
        if before_send is not None:
            before_send()
        tx_hash = self._request(state, "eth_sendRawTransaction", [payload], role=role, attempt=1, defer_record=True)
        if not isinstance(tx_hash, str) or not _HEX32_RE.match(tx_hash):
            raise RpcTransportError(
                f"resposta inesperada de {state.endpoint.name} a eth_sendRawTransaction (não é um hash)",
                endpoint=state.endpoint.name, method="eth_sendRawTransaction",
            )
        return tx_hash

    # ------------------------------------------------------------------ conferências
    def verify(self, checkpoints: Sequence[tuple[int, str]] | None = None) -> dict:
        """Confere chain ID, marcos, cliente e cabeça em cada ponto; devolve o relato (sem URL).

        Regra dos marcos: pelo menos um conferido e nenhum divergente. "Bloco indisponível" só é
        tolerado se outro marco foi conferido; nenhum conferido no ponto de envio é recusa. Os
        marcos fixados no código para a rede (``PINNED_CHECKPOINTS``) são sempre conferidos; os
        dados aqui se somam a eles e não podem contradizê-los. O nó local não tem marco fixado.

        Um ponto que não seja o de envio e esteja fora do ar aparece como ``"indisponivel"`` (a
        regra dos dois operadores é de ``finalized_agreement``); chain ID errado ou marco
        divergente em QUALQUER ponto é ``SafetyRefusal``.
        """
        marks = self._effective_checkpoints(checkpoints)
        if not marks and self.chain_id != LOCAL_CHAIN_ID:
            raise SafetyRefusal(f"nenhum marco de bloco para o chain ID {self.chain_id}: nada a conferir")
        self.flush_records()
        self._checkpoints = marks
        report: dict[str, Any] = {
            "chain_id": self.chain_id,
            "checkpoints": [[number, block_hash] for number, block_hash in marks],
            "endpoints": {},
        }
        for state in self._ordered_states():
            entry: dict[str, Any] = {**state.endpoint.describe(), "status": "ok"}
            report["endpoints"][state.endpoint.name] = entry
            is_send = state is self._states[self._send_role]
            try:
                entry["chain_id"] = self._handshake(state, force=True, retry=True)
                entry["client_version"] = self._client_version(state)
                entry["checkpoints"] = self._check_checkpoints(state, marks)
                entry["head"] = self._head(state)
            except (RpcTransportError, RpcCapabilityError, RpcNotYetAvailable, RpcResponseError) as exc:
                if is_send:
                    raise
                entry["status"] = "indisponivel"
                entry["error"] = type(exc).__name__
                continue
            confirmed = sum(1 for item in entry["checkpoints"] if item["status"] == "ok")
            if marks and confirmed == 0:
                entry["status"] = "sem_marco"
                if is_send:
                    raise SafetyRefusal(
                        f"nenhum marco de bloco pôde ser conferido no ponto de envio {state.endpoint.name}"
                    )
                continue
            with self._lock:
                state.verified = True
        return report

    def finalized_agreement(self) -> dict:
        """Exige o mesmo hash de bloco na altura ``min(finalized)`` em DOIS operadores distintos.

        A preferência é ``send`` e ``witness``; se um deles falhar (fora do ar, limitado, sem
        ``finalized``), o terceiro operador o substitui, o resultado traz ``"substituted"`` e,
        quando a substituída é a testemunha, o evento ``WITNESS_SUBSTITUTED`` é gravado e
        ``conference_role()`` passa a apontar para o substituto.

        Returns:
            ``{"number", "hash", "operators", "endpoints", "roles", "finalized", "substituted", "failed"}``.

        Raises:
            OperatorQuorumError: menos de dois operadores distintos responderam (recusa).
            SafetyRefusal: os dois responderam e os hashes divergem.
        """
        self.flush_records()
        with self._switch_lock:
            send = self._states[self._send_role]
            conference = self._states.get(self._conference_role) if self._conference_role else None
            order = [send] + ([conference] if conference is not None else [])
            order += [state for state in self._ordered_states() if state not in order]

            finalized: dict[str, tuple[int, str]] = {}
            failed: dict[str, str] = {}
            pair: list[_State] = []
            hashes: dict[str, str] = {}
            height = -1
            for state in order:
                if any(_same_operator(state.endpoint, other.endpoint) for other in pair):
                    continue
                try:
                    finalized[state.endpoint.name] = self._finalized_header(state)
                except (RpcTransportError, RpcCapabilityError, RpcNotYetAvailable, RpcResponseError) as exc:
                    failed[state.endpoint.name] = type(exc).__name__
                    continue
                pair.append(state)
                if len(pair) < 2:
                    continue
                height = min(finalized[item.endpoint.name][0] for item in pair)
                dropped = None
                for item in pair:
                    try:
                        hashes[item.endpoint.name] = self._hash_at(item, height, finalized[item.endpoint.name])
                    except (RpcTransportError, RpcCapabilityError, RpcNotYetAvailable, RpcResponseError) as exc:
                        failed[item.endpoint.name] = type(exc).__name__
                        dropped = item
                        break
                if dropped is None:
                    break
                pair.remove(dropped)
            if len(pair) < 2:
                self._event("FINALIZED_QUORUM_FAILED", failed=dict(failed), answered=[s.endpoint.name for s in pair])
                raise OperatorQuorumError(
                    "menos de dois operadores distintos responderam finalized "
                    f"(falhas: {failed or 'nenhuma; falta segundo operador'}): conferência recusada"
                )
            first, second = pair
            if hashes[first.endpoint.name].lower() != hashes[second.endpoint.name].lower():
                self._event(
                    "FINALIZED_MISMATCH", number=height,
                    endpoints=[first.endpoint.name, second.endpoint.name],
                    hashes=[hashes[first.endpoint.name], hashes[second.endpoint.name]],
                )
                raise SafetyRefusal(
                    f"hash de finalized divergente na altura {height} entre {first.endpoint.name} "
                    f"({first.endpoint.operator}) e {second.endpoint.name} ({second.endpoint.operator})"
                )
            with self._lock:
                first.agreed = True
                second.agreed = True

            substituted = None
            if conference is not None and conference not in pair:
                substitute = next(item for item in pair if item is not send) if send in pair else pair[1]
                reason = failed.get(conference.endpoint.name, "mesmo operador")
                substituted = {"role": "witness", "by": substitute.endpoint.role, "reason": reason}
                self._point_conference_to(substitute, conference, reason)
            elif send not in pair:
                substitute = next(item for item in pair if item is not conference)
                substituted = {
                    "role": "send", "by": substitute.endpoint.role,
                    "reason": failed.get(send.endpoint.name, "mesmo operador"),
                }
            return {
                "number": height,
                "hash": hashes[first.endpoint.name],
                "operators": [first.endpoint.operator, second.endpoint.operator],
                "endpoints": [first.endpoint.name, second.endpoint.name],
                "roles": [first.endpoint.role, second.endpoint.role],
                "finalized": {name: value[0] for name, value in finalized.items()},
                "substituted": substituted,
                "failed": failed,
            }

    def rotate(self, reason: str) -> str:
        """Passa o envio para o outro ponto de envio (o ``fallback``, ou a volta ao original); devolve o nome dele.

        Antes de valer, o ponto novo é conferido: chain ID, marcos e, em rede pública, hash de
        ``finalized`` igual ao do ponto de conferência. O evento ``ENDPOINT_ROTATED`` é gravado.
        O guarda chama este método sozinho quando o ponto de envio entra em quarentena; quem
        envia compara ``endpoint_for("send")`` ou ``stats()["rotations"]`` para marcar a
        transação em voo.

        Raises:
            RpcEndpointsExhausted: nenhum outro ponto de envio utilizável (código de saída 75).
            SafetyRefusal: o candidato respondeu outro chain ID ou um marco divergente.
        """
        self.flush_records()
        with self._switch_lock:
            current = self._states[self._send_role]
            conference = self._states.get(self._conference_role) if self._conference_role else None
            now = self._clock()
            skipped: dict[str, str] = {}
            for role in ("fallback", "send"):
                candidate = self._states.get(role)
                if candidate is None or candidate is current:
                    continue
                if candidate is conference:
                    skipped[candidate.endpoint.name] = "em uso como testemunha"
                    continue
                if candidate.refused is not None:
                    skipped[candidate.endpoint.name] = "recusado"
                    continue
                if now < candidate.quarantined_until:
                    skipped[candidate.endpoint.name] = "em quarentena"
                    continue
                try:
                    self._clear_for_send(candidate, conference)
                except (
                    RpcTransportError, RpcCapabilityError, RpcNotYetAvailable, RpcResponseError, OperatorQuorumError
                ) as exc:
                    skipped[candidate.endpoint.name] = type(exc).__name__
                    continue
                with self._lock:
                    self._send_role = candidate.endpoint.role
                    self._rotations += 1
                self._event(
                    "ENDPOINT_ROTATED", **{"from": current.endpoint.name, "to": candidate.endpoint.name},
                    reason=_SCRUBBER.scrub(str(reason)),
                )
                return candidate.endpoint.name
            self._event("ENDPOINTS_EXHAUSTED", role="send", skipped=dict(skipped), reason=_SCRUBBER.scrub(str(reason)))
            raise RpcEndpointsExhausted(
                f"sem outro ponto de envio utilizável depois de {current.endpoint.name} "
                f"(candidatos: {skipped or 'nenhum'})",
                endpoint=current.endpoint.name,
            )

    def flush_records(self) -> None:
        """Entrega ao gravador os registros adiados (o do envio fica fora da região cronometrada)."""
        with self._lock:
            pending, self._deferred = self._deferred, []
        for record in pending:
            self._deliver(record)

    # ------------------------------------------------------------------ internos: métodos e bruto
    @staticmethod
    def _check_read_method(method: str) -> None:
        if not isinstance(method, str):
            raise SafetyRefusal("método JSON-RPC inválido")
        if method in SEND_METHODS:
            raise SafetyRefusal(f"{method} não passa por call(): o único caminho de envio é send_raw()")
        if method not in READ_METHODS:
            raise SafetyRefusal(f"método JSON-RPC fora da lista de leitura do guarda: {method[:64]!r}")

    def _check_raw(self, raw: Any) -> str:
        if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
            raise SafetyRefusal("bruto de transação inválido (esperado bytes não vazios)")
        data = bytes(raw)
        if data[0] != 0x02:
            raise SafetyRefusal("bruto recusado: só transação tipo 2 (EIP-1559) é enviada")
        chain = None
        try:
            chain = int(TypedTransaction.from_bytes(HexBytes(data)).as_dict()["chainId"])
        except Exception:  # noqa: BLE001 - qualquer falha de decodificação é recusa, sem ecoar o bruto
            chain = None
        if chain is None:
            raise SafetyRefusal("bruto recusado: não foi possível decodificar a transação tipo 2")
        if chain != self.chain_id:
            raise SafetyRefusal(
                f"bruto recusado: assinado para o chain ID {chain}, e o guarda é do chain ID {self.chain_id}"
            )
        return "0x" + data.hex()

    # ------------------------------------------------------------------ internos: papéis
    def _ordered_states(self) -> list[_State]:
        return [self._states[role] for role in ROLES if role in self._states]

    def _state_for(self, role: str) -> _State:
        if role not in ROLES:
            raise ValueError(f"papel inválido (use um de {ROLES})")
        with self._lock:
            if role == "send":
                return self._states[self._send_role]
            if role == "witness":
                if self._conference_role is None:
                    raise SafetyRefusal("guarda sem segundo operador: não há ponto de conferência")
                return self._states[self._conference_role]
            if "fallback" not in self._states:
                raise SafetyRefusal("guarda sem ponto reserva (fallback)")
            return self._states["fallback"]

    def _resolve(self, role: str) -> _State:
        """Ponto vigente do papel, já utilizável: fora de quarentena e com o chain ID conferido."""
        state = self._state_for(role)
        if state.refused is not None:
            raise SafetyRefusal(state.refused)
        if self._clock() < state.quarantined_until:
            if role == "send":
                with self._switch_lock:
                    if self._state_for("send") is state:  # outra thread pode já ter rodado
                        self.rotate(f"{state.endpoint.name} em quarentena")
                state = self._state_for("send")
            elif role == "witness":
                state = self._substitute_conference(f"{state.endpoint.name} em quarentena", required=True)
            else:
                raise RpcEndpointsExhausted(
                    f"ponto {state.endpoint.name} em quarentena", endpoint=state.endpoint.name
                )
        if not state.chain_checked:
            self._handshake(state)
        return state

    def _pin(self, state: _State) -> _State:
        """Como ``_resolve``, para um ponto fixo: sem rodízio nem substituição."""
        if state.refused is not None:
            raise SafetyRefusal(state.refused)
        if self._clock() < state.quarantined_until:
            raise RpcEndpointsExhausted(f"ponto {state.endpoint.name} em quarentena", endpoint=state.endpoint.name)
        if not state.chain_checked:
            self._handshake(state)
        return state

    def _substitute_conference(self, reason: str, *, required: bool, bench_current: bool = False) -> _State | None:
        with self._switch_lock:
            send = self._states[self._send_role]
            current = self._states.get(self._conference_role) if self._conference_role else None
            now = self._clock()
            for candidate in self._ordered_states():
                if candidate is send or candidate is current:
                    continue
                if candidate.refused is not None or now < candidate.quarantined_until:
                    continue
                if _same_operator(candidate.endpoint, send.endpoint):
                    continue
                if bench_current and current is not None:
                    with self._lock:
                        current.quarantined_until = max(current.quarantined_until, now + self._quarantine_s)
                self._point_conference_to(candidate, current, reason)
                return candidate
            if required:
                self._event("ENDPOINTS_EXHAUSTED", role="witness", reason=_SCRUBBER.scrub(str(reason)))
                raise RpcEndpointsExhausted("sem segundo operador disponível para as conferências")
            return None

    def _point_conference_to(self, substitute: _State, previous: _State | None, reason: str) -> None:
        with self._lock:
            if self._conference_role == substitute.endpoint.role:
                return
            self._conference_role = substitute.endpoint.role
            self._substitutions += 1
        self._event(
            "WITNESS_SUBSTITUTED",
            **{"from": previous.endpoint.name if previous is not None else None, "to": substitute.endpoint.name},
            to_role=substitute.endpoint.role,
            operator=substitute.endpoint.operator,
            reason=_SCRUBBER.scrub(str(reason)),
        )

    def _clear_for_send(self, candidate: _State, conference: _State | None) -> None:
        """Conferências de um candidato a ponto de envio: chain ID, marcos e ``finalized`` em dois operadores."""
        self._handshake(candidate, force=True, retry=True)
        marks = self._checkpoints
        if marks is None:
            marks = self._effective_checkpoints(None)
        if marks:
            checked = self._check_checkpoints(candidate, marks)
            if not any(item["status"] == "ok" for item in checked):
                raise RpcCapabilityError(
                    f"nenhum marco de bloco pôde ser conferido em {candidate.endpoint.name}",
                    endpoint=candidate.endpoint.name, method="eth_getBlockByNumber",
                )
        if self.chain_id == LOCAL_CHAIN_ID:
            with self._lock:
                candidate.verified = True
            return
        if conference is None or _same_operator(conference.endpoint, candidate.endpoint):
            raise OperatorQuorumError("rodízio sem segundo operador distinto para conferir finalized")
        mine = self._finalized_header(candidate)
        theirs = self._finalized_header(conference)
        height = min(mine[0], theirs[0])
        hash_mine = self._hash_at(candidate, height, mine)
        hash_theirs = self._hash_at(conference, height, theirs)
        if hash_mine.lower() != hash_theirs.lower():
            self._event(
                "FINALIZED_MISMATCH", number=height,
                endpoints=[candidate.endpoint.name, conference.endpoint.name], hashes=[hash_mine, hash_theirs],
            )
            raise SafetyRefusal(
                f"hash de finalized divergente na altura {height} entre {candidate.endpoint.name} "
                f"e {conference.endpoint.name}: rodízio recusado"
            )
        with self._lock:
            candidate.verified = True
            candidate.agreed = True
            conference.agreed = True

    # ------------------------------------------------------------------ internos: conferências
    def _effective_checkpoints(self, given: Sequence[tuple[int, str]] | None) -> tuple[tuple[int, str], ...]:
        merged: dict[int, str] = {}
        for number, block_hash in PINNED_CHECKPOINTS.get(self.chain_id, ()):
            merged[int(number)] = str(block_hash).lower()
        for item in given or ():
            try:
                number, block_hash = item
                number = int(number)
            except (TypeError, ValueError):
                raise SafetyRefusal("marco de bloco malformado (esperado par altura, hash)") from None
            if isinstance(item[0], bool) or number < 0 or not isinstance(block_hash, str) or not _HEX32_RE.match(block_hash):
                raise SafetyRefusal("marco de bloco malformado (esperado altura não negativa e hash de 32 bytes)")
            if merged.get(number, block_hash.lower()) != block_hash.lower():
                raise SafetyRefusal(f"marco da altura {number} contradiz o marco fixado no código")
            merged[number] = block_hash.lower()
        return tuple(sorted(merged.items()))

    def _handshake(self, state: _State, *, force: bool = False, retry: bool = False) -> int:
        """``eth_chainId`` no ponto; diferente do guarda é ``SafetyRefusal`` e o ponto fica recusado."""
        if state.refused is not None:
            raise SafetyRefusal(state.refused)
        if state.chain_checked and not force:
            return self.chain_id
        if retry:
            answer = self._run(lambda: self._usable(state), "eth_chainId", [], role=state.endpoint.role, retry=True)
        else:
            answer = self._request(state, "eth_chainId", [], role=state.endpoint.role, attempt=1)
        node_chain = self._parse_chain_id(state, answer)
        if node_chain != self.chain_id:
            raise self._refuse_chain(state, node_chain)
        with self._lock:
            state.chain_checked = True
        return node_chain

    def _usable(self, state: _State) -> _State:
        if self._clock() < state.quarantined_until:
            raise RpcEndpointsExhausted(f"ponto {state.endpoint.name} em quarentena", endpoint=state.endpoint.name)
        return state

    def _parse_chain_id(self, state: _State, answer: Any) -> int:
        try:
            if isinstance(answer, bool) or not isinstance(answer, (str, int)):
                raise ValueError
            return int(answer, 16) if isinstance(answer, str) else int(answer)
        except ValueError:
            raise RpcTransportError(
                f"resposta ilegível de {state.endpoint.name} a eth_chainId",
                endpoint=state.endpoint.name, method="eth_chainId",
            ) from None

    def _refuse_chain(self, state: _State, node_chain: int) -> SafetyRefusal:
        kind = " (MAINNET)" if node_chain in MAINNET_CHAIN_IDS else ""
        message = (
            f"o ponto {state.endpoint.name} ({state.endpoint.host}) respondeu chain ID {node_chain}{kind}, "
            f"e o esperado é {self.chain_id}: nada é enviado por ele"
        )
        with self._lock:
            state.refused = message
            state.chain_checked = False
            state.verified = False
            state.agreed = False
        self._event("CHAIN_ID_MISMATCH", endpoint=state.endpoint.name, expected=self.chain_id, got=node_chain)
        return SafetyRefusal(message)

    def _client_version(self, state: _State) -> str | None:
        try:
            answer = self._run(lambda: self._pin(state), "web3_clientVersion", [], role=state.endpoint.role, retry=False)
        except (RpcTransportError, RpcCapabilityError, RpcNotYetAvailable, RpcResponseError):
            return None
        return answer if isinstance(answer, str) else None

    def _head(self, state: _State) -> dict[str, Any]:
        header = self._run(
            lambda: self._pin(state), "eth_getBlockByNumber", ["latest", False], role=state.endpoint.role, retry=True
        )
        if not isinstance(header, Mapping):
            raise RpcTransportError(
                f"{state.endpoint.name} não devolveu o cabeçalho latest",
                endpoint=state.endpoint.name, method="eth_getBlockByNumber",
            )
        fingerprint = rule_fingerprint(header)
        return {
            "number": _hex_int(header.get("number")),
            "hash": header.get("hash"),
            "timestamp": _hex_int(header.get("timestamp")),
            "base_fee_wei": _hex_int(header.get("baseFeePerGas")),
            "gas_limit": _hex_int(header.get("gasLimit")),
            "rules": fingerprint,
            "rules_name": rules_name(fingerprint),
        }

    def _check_checkpoints(self, state: _State, marks: Sequence[tuple[int, str]]) -> list[dict[str, Any]]:
        checked = []
        for number, expected in marks:
            status = "indisponivel"
            for _ in range(_CHECKPOINT_TRIES):
                try:
                    header = self._run(
                        lambda: self._pin(state), "eth_getBlockByNumber", [hex(number), False],
                        role=state.endpoint.role, retry=True,
                    )
                except (RpcCapabilityError, RpcNotYetAvailable, RpcResponseError):
                    continue  # histórico podado no servidor sorteado: outro servidor pode ter o bloco
                if not isinstance(header, Mapping):
                    continue
                got = str(header.get("hash", "")).lower()
                if got != expected.lower() or _hex_int(header.get("number")) != number:
                    message = (
                        f"marco divergente em {state.endpoint.name} ({state.endpoint.host}) na altura {number}: "
                        "o ponto não está na rede esperada"
                    )
                    with self._lock:
                        state.refused = message
                        state.verified = False
                        state.agreed = False
                    self._event("CHECKPOINT_MISMATCH", endpoint=state.endpoint.name, number=number, got=got[:66])
                    raise SafetyRefusal(message)
                status = "ok"
                break
            checked.append({"number": number, "hash": expected, "status": status})
        return checked

    def _finalized_header(self, state: _State) -> tuple[int, str]:
        header = self._run(
            lambda: self._pin(state), "eth_getBlockByNumber", ["finalized", False], role=state.endpoint.role, retry=True
        )
        return self._number_and_hash(state, header, "finalized")

    def _hash_at(self, state: _State, height: int, finalized: tuple[int, str]) -> str:
        if finalized[0] == height:
            return finalized[1]
        header = self._run(
            lambda: self._pin(state), "eth_getBlockByNumber", [hex(height), False], role=state.endpoint.role, retry=True
        )
        number, block_hash = self._number_and_hash(state, header, hex(height))
        if number != height:
            raise RpcTransportError(
                f"{state.endpoint.name} devolveu outro bloco para a altura {height}",
                endpoint=state.endpoint.name, method="eth_getBlockByNumber",
            )
        return block_hash

    def _number_and_hash(self, state: _State, header: Any, what: str) -> tuple[int, str]:
        if not isinstance(header, Mapping):
            raise RpcNotYetAvailable(
                f"{state.endpoint.name} não devolveu o bloco {what}",
                endpoint=state.endpoint.name, method="eth_getBlockByNumber",
            )
        number = _hex_int(header.get("number"))
        block_hash = header.get("hash")
        if number is None or not isinstance(block_hash, str) or not _HEX32_RE.match(block_hash):
            raise RpcTransportError(
                f"cabeçalho malformado de {state.endpoint.name} para o bloco {what}",
                endpoint=state.endpoint.name, method="eth_getBlockByNumber",
            )
        return number, block_hash

    # ------------------------------------------------------------------ internos: repetição e limitador
    def _run(self, pick: Callable[[], _State], method: str, params: list, *, role: str, retry: bool) -> Any:
        attempts = self._attempts if retry else 1
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            retry_after = None
            state: _State | None = None
            try:
                state = pick()
                return self._request(state, method, params, role=role, attempt=attempt)
            except RpcEndpointsExhausted:
                raise
            except RpcTransportError as exc:
                last = exc
                retry_after = exc.retry_after_s
            except RpcNotYetAvailable as exc:
                last = exc
            if attempt >= attempts:
                break
            if state is not None and self._clock() < state.quarantined_until:
                continue  # o ponto entrou em quarentena: a próxima escolha roda, substitui ou desiste
            self._sleep(self._backoff_delay(attempt, retry_after))
        assert last is not None
        raise last

    def _backoff_delay(self, attempt: int, retry_after: float | None) -> float:
        ceiling = min(self._backoff_max_s, self._backoff_base_s * (self._backoff_factor ** (attempt - 1)))
        delay = ceiling * (0.5 + 0.5 * self._rng.random())
        if retry_after is not None:
            delay = max(delay, min(retry_after, self._quarantine_s))
        return delay

    def _prepaid(self) -> dict[str, int]:
        prepaid = getattr(self._local, "prepaid", None)
        if prepaid is None:
            prepaid = self._local.prepaid = {}
        return prepaid

    def _refill(self, state: _State, now: float) -> None:
        capacity = max(1.0, state.rate)
        elapsed = max(0.0, now - state.refilled_at)
        state.tokens = min(capacity, state.tokens + elapsed * state.rate)
        state.refilled_at = now

    def _acquire(self, state: _State, *, use_prepaid: bool = True) -> float:
        """Tira uma ficha do balde do ponto, esperando se preciso; devolve a espera em segundos."""
        if use_prepaid:
            prepaid = self._prepaid()
            if prepaid.get(state.endpoint.name, 0) > 0:
                prepaid[state.endpoint.name] -= 1
                return 0.0
        waited = 0.0
        while True:
            with self._lock:
                self._refill(state, self._clock())
                if state.tokens >= 1.0 - 1e-9:  # folga para o arredondamento do relógio
                    state.tokens = max(0.0, state.tokens - 1.0)
                    self._limiter_wait_s += waited
                    return waited
                needed = (1.0 - state.tokens) / state.rate
            self._sleep(needed)
            waited += needed

    # ------------------------------------------------------------------ internos: uma requisição
    def _request(
        self, state: _State, method: str, params: list, *, role: str, attempt: int, defer_record: bool = False
    ) -> Any:
        """Uma requisição HTTP, classificada; atualiza a saúde do ponto e grava o registro."""
        endpoint = state.endpoint
        wait_s = self._acquire(state)
        started_wall = time.time()
        started = time.perf_counter()
        error: Exception | None = None
        result: Any = None
        http_status: int | None = None
        try:
            response = state.provider.make_request(method, params)
        except requests.HTTPError as exc:
            http_status, error = self._classify_http(endpoint, method, exc.response)
        except requests.RequestException as exc:
            error = self._transport_error(endpoint, method, type(exc).__name__)
        except ValueError as exc:  # corpo que não é JSON (json.JSONDecodeError é ValueError)
            error = self._transport_error(endpoint, method, f"corpo que não é JSON ({type(exc).__name__})")
        except OSError as exc:
            error = self._transport_error(endpoint, method, type(exc).__name__)
        else:
            error, result = self._classify_body(endpoint, method, response)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        self._account(state, method, error)
        record = {
            "kind": "request",
            "t": started_wall,
            "endpoint": endpoint.name,
            "role": endpoint.role,
            "as": role,
            "operator": endpoint.operator,
            "host": endpoint.host,
            "method": method,
            "attempt": attempt,
            "wait_ms": wait_s * 1000.0,
            "ms": elapsed_ms,
            "outcome": "ok" if error is None else type(error).__name__,
            "http": http_status,
            "code": getattr(error, "code", None) if error is not None else None,
        }
        if defer_record:
            with self._lock:
                self._deferred.append(record)
        else:
            self._deliver(record)
        if error is not None:
            raise error  # fora do bloco except: a exceção original (com a URL) não segue encadeada
        return result

    def _transport_error(self, endpoint: Endpoint, method: str, cause: str) -> RpcTransportError:
        return RpcTransportError(
            f"falha de transporte em {endpoint.name} ({endpoint.host}) no método {method}: {cause}",
            endpoint=endpoint.name, method=method,
        )

    def _classify_http(self, endpoint: Endpoint, method: str, response: Any) -> tuple[int | None, Exception]:
        status = getattr(response, "status_code", None)
        headers = getattr(response, "headers", None) or {}
        retry_after = _parse_retry_after(headers.get("Retry-After"))
        where = f"{endpoint.name} ({endpoint.host})"
        if not isinstance(status, int):
            return None, self._transport_error(endpoint, method, "HTTPError sem resposta")
        if status in (408, 429):
            return status, RpcRateLimited(
                f"limite de taxa em {where} no método {method}: HTTP {status}",
                endpoint=endpoint.name, method=method, http_status=status, retry_after_s=retry_after,
            )
        body: Any = None
        try:
            body = response.json()
        except Exception:  # noqa: BLE001 - corpo de erro que não é JSON: vale só o código HTTP
            body = None
        if isinstance(body, Mapping) and body.get("error") is not None:
            error, _ = self._classify_body(endpoint, method, body, http_status=status)
            if error is not None:
                if isinstance(error, RpcTransportError):
                    error.retry_after_s = retry_after
                return status, error
        if 500 <= status <= 599:
            return status, RpcTransportError(
                f"falha de transporte em {where} no método {method}: HTTP {status}",
                endpoint=endpoint.name, method=method, http_status=status, retry_after_s=retry_after,
            )
        return status, RpcCapabilityError(
            f"{where} recusou o método {method}: HTTP {status}",
            endpoint=endpoint.name, method=method, http_status=status,
        )

    def _classify_body(
        self, endpoint: Endpoint, method: str, response: Any, *, http_status: int | None = None
    ) -> tuple[Exception | None, Any]:
        where = f"{endpoint.name} ({endpoint.host})"
        if not isinstance(response, Mapping):
            return self._transport_error(endpoint, method, "resposta fora do formato JSON-RPC"), None
        raw_error = response.get("error")
        if raw_error is None:
            if "result" not in response:
                return self._transport_error(endpoint, method, "resposta sem result nem error"), None
            return None, response["result"]
        if not isinstance(raw_error, Mapping):
            raw_error = {"code": None, "message": str(raw_error)}
        code = raw_error.get("code")
        message = _SCRUBBER.scrub(str(raw_error.get("message", "")))[:500]
        kind = classify_rpc_error(code, message)
        if kind == "rate_limited":
            return RpcRateLimited(
                f"limite de taxa em {where} no método {method}: [{code}] {message}",
                endpoint=endpoint.name, method=method, http_status=http_status, code=code,
            ), None
        if kind == "capability":
            return RpcCapabilityError(
                f"{where} não serve o pedido {method}: [{code}] {message}",
                endpoint=endpoint.name, method=method, http_status=http_status, code=code, rpc_message=message,
            ), None
        if kind == "not_yet":
            return RpcNotYetAvailable(
                f"{where} ainda não tem o bloco pedido em {method}: [{code}] {message}",
                endpoint=endpoint.name, method=method, code=code, rpc_message=message,
            ), None
        clean = {"code": code, "message": message, "data": raw_error.get("data")}
        return RpcResponseError(method, clean, endpoint=endpoint.name), None

    def _account(self, state: _State, method: str, error: Exception | None) -> None:
        quarantined = False
        with self._lock:
            counters = state.counters
            counters["requests"] += 1
            self._per_method[method] = self._per_method.get(method, 0) + 1
            blocked = isinstance(error, RpcCapabilityError) and error.code is None  # bloqueio HTTP, sem corpo JSON-RPC
            if isinstance(error, RpcTransportError) or blocked:
                counters["failures"] += 1
                if isinstance(error, RpcRateLimited):
                    counters["rate_limited"] += 1
                if blocked:
                    counters["capability_errors"] += 1
                state.consecutive_failures += 1
                long_wait = getattr(error, "retry_after_s", None)
                wants_long_wait = long_wait is not None and long_wait > self._quarantine_s
                if state.consecutive_failures >= self._max_failures or wants_long_wait:
                    duration = self._quarantine_s
                    if wants_long_wait:
                        duration = min(float(long_wait), _RETRY_AFTER_QUARANTINE_MAX_S)
                    state.quarantined_until = self._clock() + duration
                    state.consecutive_failures = 0
                    state.chain_checked = False  # ao voltar da quarentena, o chain ID é conferido de novo
                    counters["quarantines"] += 1
                    quarantined = True
            else:
                state.consecutive_failures = 0
                if isinstance(error, RpcCapabilityError):
                    counters["capability_errors"] += 1
                elif isinstance(error, RpcNotYetAvailable):
                    counters["not_yet_available"] += 1
                elif error is not None:
                    counters["response_errors"] += 1
        if quarantined:
            self._event(
                "ENDPOINT_QUARANTINED", endpoint=state.endpoint.name, role=state.endpoint.role,
                seconds=round(state.quarantined_until - self._clock(), 3), cause=type(error).__name__,
            )

    # ------------------------------------------------------------------ internos: registro
    def _event(self, name: str, **data: Any) -> None:
        event = {"kind": "event", "t": time.time(), "event": name, **data}
        with self._lock:
            self._events.append(event)
        log.info("guarda de RPC (chain ID %s): %s %s", self.chain_id, name, data)
        self._deliver(dict(event))

    def _deliver(self, record: dict) -> None:
        if self._recorder is None:
            return
        try:
            with self._record_lock:
                self._recorder(record)
        except Exception as exc:  # noqa: BLE001 - o gravador não pode mascarar o resultado de um envio
            with self._lock:
                self._recorder_errors += 1
            log.warning("gravador de requisições do guarda falhou (%s); a chamada segue", type(exc).__name__)


def _hex_int(value: Any) -> int | None:
    """Inteiro de um campo de cabeçalho (hexadecimal com ``0x`` ou inteiro); ``None`` se ausente ou ilegível."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value, 16) if isinstance(value, str) else int(value)
    except (TypeError, ValueError):
        return None
