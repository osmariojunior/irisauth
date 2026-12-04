"""Registro prévio da campanha: ``PROTOCOLO.json``, ``ADENDO.json`` de lista fechada, ``DESVIOS.md`` e a trava A19.

Ordem do congelamento (seção 5.13 do projeto):

1. ``plan`` grava ``<rede>/plano.json`` em cada rede (:mod:`irisauth.testnet.plan`);
2. :func:`freeze_protocol` grava ``results/testnet/PROTOCOLO.json`` (gravação única) e
   ``PROTOCOLO.sha256`` (formato de ``shasum -a 256``, para ``shasum -a 256 -c``): ``configSha256``
   (configuração resolvida só do YAML), hipótese, perguntas, exclusões, escada, ordem de corte,
   regra da gorjeta, hash de cada plano e do artefato fixado, ``IRISAUTH_CODE_ID`` e o nome da
   pasta da cópia congelada. **Não contém endereço de dona** (o plano usa papéis simbólicos);
3. depois do degrau 0 de cada rede, :func:`freeze_network` grava ``<rede>/ADENDO.json`` (gravação
   única) e ``<rede>/ADENDO.sha256``: gás medido em ``gas.expected``, as demais sobreposições da
   lista fechada (:data:`irisauth.testnet.config.ADDENDUM_KEYS`), cada uma com justificativa, e o
   registro sem efeito (dona, modo da dona, contrato, hash do registro de implantação, gás medido
   por função). O hash do adendo vai também para ``<rede>/congelamento.jsonl`` (só de acréscimo,
   sincronizado em disco), o "diário" em que ele foi registrado quando foi criado. Um segundo
   adendo exige ``supersede="motivo"``: o anterior é arquivado (``ADENDO.<n>.json``) e a linha vai
   para ``DESVIOS.md``.

**Trava A19** (:func:`check_frozen`, chamada por todo ``--execute`` em rede pública): (1)
``PROTOCOLO.json`` existe, confere com ``PROTOCOLO.sha256`` e o ``configSha256`` gravado é o da
configuração do YAML em uso: YAML editado depois do ``freeze`` é recusa (código 2), sem flag que
contorne; os planos e o artefato fixado conferem com os hashes do protocolo; (2) se
``ADENDO.json`` existe, o hash dele é igual ao de ``ADENDO.sha256`` e ao de ``congelamento.jsonl``, e
o conteúdo passa pelo validador de lista fechada; ``ADENDO.json`` ou ``ADENDO.sha256`` apagado depois
de registrado em ``congelamento.jsonl`` (ou ``ADENDO.sha256`` sem o adendo ao lado) é recusa em todo
comando, exija ele o adendo ou não (sem isso, ``fund``, ``smoke``, ``sweep``, ``deploy`` etc.
rodariam com o YAML puro); se o adendo traz ``record.deploymentSha256``, o registro de implantação
``<deployments>/<rede>.json`` (o único alvo de contrato da política de destinos) tem de existir e
ter esse SHA-256; (3) ``require_addendum=True`` (``session``, degrau
1 em diante) recusa sem adendo; (4) na área do repositório, ``IRISAUTH_CODE_ID`` é obrigatório e
tem de ser o último aceito (o do protocolo ou o da última troca registrada); diferente, só com
``code_change="motivo"``, que acrescenta a ``DESVIOS.md`` a data, os dois identificadores e os
arquivos cujo SHA-256 difere entre os ``MANIFESTO_SHA256.txt`` das duas cópias (o chamador grava
``CODE_CHANGE`` no diário com o que :class:`FrozenCheck` devolve); (5) em área de ensaio, ``--execute``
exige também ``--scratch-area`` (``scratch_flag``).

``DESVIOS.md`` só recebe linhas por :func:`append_deviation` (a linha de comando): cada entrada traz
data em UTC, tipo, motivo e os dados em JSON num comentário HTML, que :func:`read_deviations` lê.

Exemplo:
    from irisauth.testnet.config import load_config
    from irisauth.testnet.protocol import check_frozen, freeze_protocol
    cfg = load_config()
    freeze_protocol(cfg)                          # depois de `plan` nas duas redes e de `pin-artifact`
    state = check_frozen(cfg, "hoodi")            # em todo --execute de rede pública
    print(state.protocol_sha256, state.addendum_sha256)
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Mapping

from irisauth.chain.networks import SafetyRefusal
from irisauth.testnet.config import (
    ADDENDUM_NAME,
    ADDENDUM_SCHEMA,
    ADDENDUM_SHA_NAME,
    OPERATIONS,
    ConfigError,
    ResolvedNetwork,
    TestnetConfig,
    addendum_path,
    canonical_json,
    load_addendum,
    resolve,
    sha256_file,
    validate_addendum,
)

__all__ = [
    "CUT_ORDER",
    "DEVIATIONS_NAME",
    "EXCLUSION_RULES",
    "FREEZE_LOG_NAME",
    "HYPOTHESIS",
    "LADDER",
    "PROTOCOL_NAME",
    "PROTOCOL_SCHEMA",
    "PROTOCOL_SHA_NAME",
    "QUESTIONS",
    "FreezeResult",
    "FrozenCheck",
    "ProtocolError",
    "accepted_code_ids",
    "append_deviation",
    "build_protocol",
    "check_frozen",
    "deviations_path",
    "freeze_log_path",
    "freeze_network",
    "freeze_protocol",
    "load_protocol",
    "measured_gas",
    "pinned_artifact",
    "protocol_path",
    "read_deviations",
]

PROTOCOL_SCHEMA: Final[str] = "irisauth-testnet-protocol/1"
PROTOCOL_NAME: Final[str] = "PROTOCOLO.json"
PROTOCOL_SHA_NAME: Final[str] = "PROTOCOLO.sha256"
DEVIATIONS_NAME: Final[str] = "DESVIOS.md"
FREEZE_LOG_NAME: Final[str] = "congelamento.jsonl"
_PINNED_GLOB: Final[str] = "IrisRegistry-*.json"
_MANIFEST: Final[str] = "MANIFESTO_SHA256.txt"
_COMMENT_RE: Final = re.compile(r"<!-- desvio: (\{.*\}) -->")
_HEX64_RE: Final = re.compile(r"[0-9a-fA-F]{64}")

# ---------------------------------------------------------------------------- texto registrado
QUESTIONS: Final[Mapping[str, str]] = {
    "P1": "O mesmo bytecode e o mesmo cliente executam as quatro operações e a revogação pelo titular em rede "
          "pública com consenso real, com as mesmas decisões do contrato?",
    "P2": "O gás por operação sob regras Osaka em rede pública é igual ao do ambiente local?",
    "P3": "Quanto o gás muda sob as regras de Amsterdam (Sepolia)? Descritivo.",
    "P4": "Qual é a espera vista pelo cliente até a inclusão e até a finalização em rede de slots de 12 s? "
          "Descritivo, com decomposição.",
}
HYPOTHESIS: Final[Mapping[str, Any]] = {
    "id": "H1",
    "confirmatory": True,
    "statement": "Para cada par (passo ou variante, papel do remetente), o gás líquido de calldata "
                 "(gasUsed - (4*z + 16*nz)) na Hoodi é idêntico ao do controle local-auto com o mesmo artefato.",
    "rule": "igualdade exata do conjunto de valores, sem tolerância; diferença é reportada e explicada, não corrigida",
    "pairs": "12 passos do ciclo de vida e 15 variantes de gás, por papel (sondas negativas, X4, transferências e "
             "implantação ficam fora)",
    "reference": "local-auto",
    "network": "hoodi",
    "other_hypotheses": "nenhuma: latência e comparação entre operações são descritivas (fase sorteada)",
}
EXCLUSION_RULES: Final[Mapping[str, str]] = {
    "X1": "sem recibo em 600 s: censurada à direita (entra como maior que 600 s); uma substituição automática",
    "X2": "erro de RPC no envio, resolvido pelo mesmo bruto: mantida e marcada; L_inc conta do primeiro t0",
    "X3": "sessão degradada (finalized a mais de 128 blocos, slots sem bloco acima de 3x a linha de base, mais de "
          "5% de requisições com erro ou interrupção acima de 30 min): fica na análise primária, marcada; pode ser "
          "repetida uma vez com a sobressalente",
    "X4": "reversão ou falta de gás por erro do experimento: fora das tabelas de gás; usuário abandonado",
    "X5": "usuário de aquecimento: fora da latência; usado no detector de regra",
    "X6": "reorganização da primeira inclusão: latência observada mantida e marcada",
    "X7": "lacuna de sondagem acima de 2 s, travamento local ou salto de relógio acima de 1 s: marcada; lacuna "
          "acima de 12 s ou suspensão sai da latência e fica no gás",
    "X8": "estrato diferente: nada é agregado entre estratos",
    "X9": "operação concluída por retomada: fora da latência; mantida no gás",
    "_": "não há exclusão por valor",
}
LADDER: Final[tuple[Mapping[str, Any], ...]] = (
    {"degree": 0, "content": "smoke-send em cada ponto de envio; implantação e 4 setOperator; transferências; usuário "
                             "de fumaça (12 passos, com titular); 2 sondas negativas; 15 variantes de gás x 3",
     "supports": "replicação funcional; H1; tabela de gás da Sepolia; prova de que os pontos aceitam envio"},
    {"degree": 1, "content": "primeiro dia: 4 sessões de 25 usuários mais 1 de aquecimento cada",
     "supports": "latência descritiva de um dia"},
    {"degree": 2, "content": "segundo dia, de outro tipo (útil ou fim de semana): mais 4 sessões",
     "supports": "200 usuários por rede; dois dias"},
    {"degree": 3, "optional": True, "content": "Sepolia: braços de gorjeta (60 a 0,001, 0,1 e 1 gwei); as duas redes: "
                                               "até 2 rajadas de 64 logVerification",
     "supports": "efeito da gorjeta (estimativa, sem teste); escoamento de carga, caso a caso"},
)
CUT_ORDER: Final[tuple[str, ...]] = (
    "degrau 3",
    "gorjeta cronometrada da Hoodi de 1,0 para 0,3 gwei (fees.priority_gwei pelo adendo; declarar)",
    "degrau 2 da Hoodi",
    "degrau 2 da Sepolia",
    "Hoodi com 15 usuários por sessão",
    "degrau 1 da Hoodi",
)
_NEVER_CUT: Final[str] = "nunca se corta o degrau 0 da Hoodi, que sustenta H1"
_BALANCE_TABLE: Final[tuple[Mapping[str, str], ...]] = (
    {"hoodi_owner_balance": ">= 0,35", "plan": "plano completo"},
    {"hoodi_owner_balance": "0,20 a 0,35", "plan": "degraus 0 e 1 completos; degrau 2 com gorjeta de 0,3 se couber"},
    {"hoodi_owner_balance": "0,05 a 0,20", "plan": "degrau 0 e degrau 1 reduzido (15 usuários, gorjeta 0,3)"},
    {"hoodi_owner_balance": "< 0,05", "plan": "só o degrau 0"},
)
_TIP_RULE: Final[str] = (
    "Só Sepolia: se, entre as 57 transações cronometráveis do degrau 0 (fumaça e variantes), mais de 10% tiverem "
    "k_slot >= 3, a gorjeta padrão passa a 1 gwei (fees.priority_gwei pelo adendo) e a Sepolia roda só o degrau 1. "
    "Fora disso a política de taxas não muda durante a campanha."
)
_CUTOFF_RULE: Final[str] = (
    "data de corte dos dados: a menor entre 27/11/2026 e três dias antes da entrega do relatório; D depois de 20/11 reduz "
    "o alvo ao degrau 1 e D depois de 24/11 ao degrau 0; o que estiver selado na data de corte é reportado"
)
_STRATUM: Final[str] = (
    "estrato = (campos de regra do cabeçalho, keccak256 do código do contrato, vetor de gás líquido dos 12 passos do "
    "aquecimento); limite de gás do bloco, versão do cliente e estimativas são covariáveis, nunca gatilho"
)
_STATISTICS: Final[str] = (
    "por rede e estrato, no agregado e por operação: n, censuradas, mediana, p25, p75, p90, p95 e máximo de L_inc e "
    "Delta_cadeia; IC de 95% para mediana e p95 por bootstrap de percentis estratificado por sessão (n_boot e "
    "semente de analysis); k_slot, L_fin, gás por (passo ou variante, papel); decisões 'k de k'"
)


class ProtocolError(SafetyRefusal):
    """Protocolo, adendo ou identificador de código não conferem: nada roda (código 2)."""


@dataclass(frozen=True)
class FreezeResult:
    path: Path
    sha256: str
    document: Mapping[str, Any]
    archived: Path | None = None
    overridden: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrozenCheck:
    """Resultado da trava A19 para um ``--execute`` (os dois hashes vão em cada ``SESSION_START``).

    ``code_change`` é ``None`` ou o registro da troca de código já acrescentado a ``DESVIOS.md``;
    o chamador grava ``CODE_CHANGE`` no diário com ``old_code_id``, ``new_code_id`` e ``reason``.
    """

    network: str
    protocol_sha256: str
    config_sha256: str
    addendum_sha256: str | None
    code_id: str | None
    resolved: ResolvedNetwork
    code_change: Mapping[str, Any] | None = None
    scratch_area: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------- caminhos
def protocol_path(cfg: TestnetConfig) -> Path:
    return cfg.results_dir / PROTOCOL_NAME


def deviations_path(cfg: TestnetConfig) -> Path:
    return cfg.results_dir / DEVIATIONS_NAME


def freeze_log_path(cfg: TestnetConfig, network: str) -> Path:
    return cfg.network_dir(network) / FREEZE_LOG_NAME


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------- gravação durável
def _sync_dir(path: Path) -> None:
    from irisauth.chain.journal import sync_directory

    sync_directory(path)


def _write_once(path: Path, payload: bytes) -> None:
    from irisauth.chain.journal import durable_sync

    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, payload)
        durable_sync(fd)
    finally:
        os.close(fd)
    _sync_dir(path.parent)


def _append_durable(path: Path, text: str) -> None:
    from irisauth.chain.journal import durable_sync

    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, text.encode("utf-8"))
        durable_sync(fd)
    finally:
        os.close(fd)


def _json_bytes(document: Mapping[str, Any]) -> bytes:
    return (json.dumps(document, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")


def _sha_line(digest: str, name: str) -> bytes:
    return f"{digest}  {name}\n".encode("utf-8")


def _archive(path: Path) -> Path:
    n = 1
    while True:
        candidate = path.with_name(f"{path.stem}.{n}{path.suffix}")
        if not candidate.exists():
            return candidate
        n += 1


# ---------------------------------------------------------------------------- desvios
_DEVIATIONS_HEADER: Final[str] = (
    "# Desvios do protocolo da campanha em testnet\n\n"
    "Arquivo só de acréscimo, escrito pela linha de comando (`irisauth.testnet`): todo desvio do protocolo "
    "congelado (`PROTOCOLO.json`), com data em UTC, tipo e motivo. Os dados de cada entrada vão em JSON no "
    "comentário logo abaixo dela.\n\n"
)


def _clean_text(text: str, label: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ProtocolError(f"{label}: motivo vazio")
    flat = " ".join(text.split())
    if _HEX64_RE.search(flat):
        raise ProtocolError(f"{label}: o motivo contém cadeia de 64 hexadecimais (parece segredo): não gravado")
    return flat


def append_deviation(cfg: TestnetConfig, kind: str, reason: str, *, data: Mapping[str, Any] | None = None,
                     now: str | None = None) -> dict[str, Any]:
    """Acrescenta uma entrada a ``DESVIOS.md`` (criado com cabeçalho se faltar) e devolve o registro."""
    if not re.match(r"^[a-z][a-z0-9_]{0,40}$", kind or ""):
        raise ProtocolError("tipo de desvio inválido (minúsculas, dígitos e '_')")
    text = _clean_text(reason, "desvio")
    entry = {"ts": now or _now(), "kind": kind, "reason": text, **dict(data or {})}
    encoded = canonical_json(entry).replace(">", "\\u003e")
    if _HEX64_RE.search(canonical_json({k: v for k, v in entry.items() if k not in ("old_code_id", "new_code_id")})):
        raise ProtocolError("dados do desvio com cadeia de 64 hexadecimais fora dos identificadores de código")
    path = deviations_path(cfg)
    prefix = "" if path.exists() else _DEVIATIONS_HEADER
    _append_durable(path, f"{prefix}- {entry['ts']} [{kind}] {text}\n  <!-- desvio: {encoded} -->\n")
    return entry


def read_deviations(cfg: TestnetConfig) -> list[dict[str, Any]]:
    """Entradas de ``DESVIOS.md`` na ordem do arquivo (vazio se o arquivo não existe)."""
    path = deviations_path(cfg)
    if not path.exists():
        return []
    out = []
    for match in _COMMENT_RE.finditer(path.read_text(encoding="utf-8")):
        try:
            out.append(json.loads(match.group(1)))
        except ValueError:
            raise ProtocolError("DESVIOS.md com entrada ilegível: confira o arquivo") from None
    return out


# ---------------------------------------------------------------------------- artefato e planos
def pinned_artifact(cfg: TestnetConfig) -> tuple[Path, str]:
    """O único ``IrisRegistry-<sha256[:12]>.json`` em ``paths.pinned`` e o SHA-256 dele."""
    found = sorted(cfg.path("pinned").glob(_PINNED_GLOB))
    if not found:
        raise ProtocolError(f"nenhum artefato fixado em {cfg.path('pinned')}: rode `pin-artifact` antes do freeze")
    if len(found) > 1:
        raise ProtocolError(f"mais de um artefato fixado em {cfg.path('pinned')}: {[p.name for p in found]}")
    return found[0], sha256_file(found[0])


def _plans(cfg: TestnetConfig) -> dict[str, dict[str, str]]:
    from irisauth.testnet.plan import load_plan, plan_path

    out = {}
    missing = []
    expected_config = cfg.config_sha256()
    for network in cfg.networks:
        path = plan_path(cfg, network)
        if not path.exists():
            missing.append(network)
            continue
        plan = load_plan(cfg, network)
        if plan.get("configSha256") != expected_config:
            raise ProtocolError(f"o plano de {network} foi gerado com outra configuração (configSha256 diferente): "
                                "refaça com `plan --supersede` antes do protocolo")
        out[network] = {"file": _rel(path, cfg.results_dir), "sha256": sha256_file(path)}
    if missing:
        raise ProtocolError(f"plano ausente para {missing}: rode `plan --network <rede>` antes do freeze")
    return out


def build_protocol(cfg: TestnetConfig, *, plans: Mapping[str, Mapping[str, str]], pinned: Mapping[str, str],
                   code_id: str | None, frozen_copy: str | None, created_at: str | None = None) -> dict[str, Any]:
    """Documento de ``PROTOCOLO.json`` (sem gravar). Não contém endereço de conta."""
    camp = cfg.campaign
    return {
        "schema": PROTOCOL_SCHEMA,
        "createdAt": created_at or _now(),
        "configSha256": cfg.config_sha256(),
        "configFile": "configs/testnet.yaml",
        "codeId": code_id,
        "frozenCopy": frozen_copy,
        "scratchArea": cfg.scratch_area,
        "networks": {name: {"chainId": net.chain_id, "role": net.role, "expectedRules": net.expected_rules}
                     for name, net in cfg.networks.items()},
        "plans": {name: dict(item) for name, item in plans.items()},
        "pinnedArtifact": dict(pinned),
        "questions": dict(QUESTIONS),
        "hypothesis": dict(HYPOTHESIS),
        "exclusions": {"rules": dict(EXCLUSION_RULES), "parameters": dict(cfg.exclusions)},
        "ladder": [dict(item) for item in LADDER],
        "cutOrder": list(CUT_ORDER),
        "neverCut": _NEVER_CUT,
        "balanceDecisionTable": [dict(item) for item in _BALANCE_TABLE],
        "tipRule": _TIP_RULE,
        "cutoff": _CUTOFF_RULE,
        "stratum": _STRATUM,
        "statistics": _STATISTICS,
        "analysis": {"n_boot": cfg.analysis.n_boot, "ci_level": cfg.analysis.ci_level,
                     "bootstrap_seed": cfg.analysis.bootstrap_seed},
        "sessions": {"times_utc": list(camp.session_times_utc), "days": camp.session_days,
                     "users_per_session": camp.users_per_session, "warmup_users": camp.warmup_users,
                     "spare_sessions": camp.spare_sessions, "start_tolerance_min": camp.start_tolerance_min},
        "owner": "não registrada aqui: vinculada no deploy (--confirm-owner), no registro de implantação e no adendo",
    }


def freeze_protocol(cfg: TestnetConfig, *, environ: Mapping[str, str] | None = None,
                    created_at: str | None = None) -> FreezeResult:
    """Grava ``PROTOCOLO.json`` e ``PROTOCOLO.sha256`` uma única vez; cria ``DESVIOS.md`` se faltar.

    Exige ``IRISAUTH_CODE_ID`` na área do repositório, os planos de todas as redes configuradas
    (gerados com esta mesma configuração) e o artefato fixado.
    """
    env = os.environ if environ is None else environ
    code_id = cfg.require_code_id("freeze", env)
    path = protocol_path(cfg)
    if path.exists():
        raise ProtocolError(f"{PROTOCOL_NAME} já existe (gravação única): o protocolo não é refeito")
    plans = _plans(cfg)
    pinned_path, pinned_sha = pinned_artifact(cfg)
    code_dir = str(env.get("IRISAUTH_CODE_DIR", "")).strip()
    document = build_protocol(
        cfg, plans=plans, pinned={"file": pinned_path.name, "dir": "paths.pinned", "sha256": pinned_sha},
        code_id=code_id, frozen_copy=(Path(code_dir).name if code_dir else None), created_at=created_at)
    payload = _json_bytes(document)
    _write_once(path, payload)
    digest = sha256_file(path)
    _write_once(path.with_name(PROTOCOL_SHA_NAME), _sha_line(digest, PROTOCOL_NAME))
    deviations = deviations_path(cfg)
    if not deviations.exists():
        _write_once(deviations, _DEVIATIONS_HEADER.encode("utf-8"))
    return FreezeResult(path=path, sha256=digest, document=document)


def load_protocol(cfg: TestnetConfig) -> tuple[dict[str, Any], str]:
    """Lê ``PROTOCOLO.json`` e confere ``PROTOCOLO.sha256``; devolve (documento, sha256)."""
    path = protocol_path(cfg)
    if not path.exists():
        raise ProtocolError(f"{PROTOCOL_NAME} ausente em {cfg.results_dir}: --execute em rede pública exige o "
                            "protocolo congelado (freeze)")
    digest = sha256_file(path)
    try:
        recorded = path.with_name(PROTOCOL_SHA_NAME).read_text(encoding="utf-8").split()
    except FileNotFoundError:
        raise ProtocolError(f"{PROTOCOL_SHA_NAME} ausente: protocolo não conferível") from None
    if not recorded or recorded[0] != digest:
        raise ProtocolError(f"{PROTOCOL_NAME}: sha256 diferente do de {PROTOCOL_SHA_NAME} (arquivo alterado)")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise ProtocolError(f"{PROTOCOL_NAME}: JSON inválido") from None
    if document.get("schema") != PROTOCOL_SCHEMA:
        raise ProtocolError(f"{PROTOCOL_NAME}: esquema diferente de {PROTOCOL_SCHEMA!r}")
    return document, digest


# ---------------------------------------------------------------------------- adendo
def measured_gas(network_dir: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """Gás medido por função nos diários da rede: ``{função: {"max", "min", "n", "values"}}``.

    Junta ``SIGNED`` (função) e o último ``RECEIPT`` de cada ``op_id``; entram só recibos com
    ``status 1`` e fora das sondas negativas (``expect_revert``). ``freeze --network`` roda depois do
    degrau 0 e antes da sessão 0: todos os diários da rede nesse momento são do degrau 0.
    """
    from irisauth.chain.journal import load_network_entries

    functions: dict[str, str] = {}
    probes: set[str] = set()
    receipts: dict[str, Mapping[str, Any]] = {}
    for entry in load_network_entries(network_dir):
        op_id = entry.get("op_id")
        if not op_id:
            continue
        if entry.get("event") == "SIGNED":
            name = entry.get("function") or entry.get("operation")
            if isinstance(name, str):
                functions.setdefault(op_id, name)
            if entry.get("expect_revert"):
                probes.add(op_id)
        elif entry.get("event") == "RECEIPT":
            receipts[op_id] = entry
    values: dict[str, list[int]] = {}
    for op_id, receipt in receipts.items():
        if op_id in probes or op_id not in functions or receipt.get("status") != 1:
            continue
        gas_used = receipt.get("gas_used")
        if isinstance(gas_used, int) and not isinstance(gas_used, bool):
            values.setdefault(functions[op_id], []).append(gas_used)
    return {name: {"max": max(items), "min": min(items), "n": len(items), "values": sorted(set(items))}
            for name, items in sorted(values.items())}


def _deployment_record(cfg: TestnetConfig, network: str) -> dict[str, Any]:
    path = cfg.path("deployments") / f"{network}.json"
    if not path.exists():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise ProtocolError(f"registro de implantação ilegível: {path.name}") from None
    record: dict[str, Any] = {"deploymentSha256": sha256_file(path)}
    for source, target in (("owner", "owner"), ("ownerSource", "ownerSource"), ("address", "contract")):
        if document.get(source) is not None:
            record[target] = document[source]
    return record


def _registered_sha(cfg: TestnetConfig, network: str, file_name: str) -> str | None:
    path = freeze_log_path(cfg, network)
    if not path.exists():
        return None
    found = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            raise ProtocolError(f"{FREEZE_LOG_NAME} de {network} com linha ilegível") from None
        if item.get("event") == "ADDENDUM" and item.get("file") == file_name:
            found = item.get("sha256")
    return found


def freeze_network(cfg: TestnetConfig, network: str, *, overrides: Mapping[str, Any] | None = None,
                   justifications: Mapping[str, str] | None = None, record: Mapping[str, Any] | None = None,
                   use_measured_gas: bool = True, supersede: str | None = None,
                   environ: Mapping[str, str] | None = None, created_at: str | None = None) -> FreezeResult:
    """Grava ``<rede>/ADENDO.json`` (gravação única), ``ADENDO.sha256`` e a linha de ``congelamento.jsonl``.

    Args:
        overrides: sobreposições da lista fechada, em notação com pontos (``gas.limit_source``, ...).
        justifications: justificativa de cada sobreposição dada em ``overrides`` (obrigatória).
        record: campos sem efeito a acrescentar ao registro (``notes``, por exemplo).
        use_measured_gas: põe em ``gas.expected.<função>`` o máximo de ``gasUsed`` medido nos diários
            da rede (:func:`measured_gas`), com justificativa automática, para cada função medida e
            diferente do YAML (salvo se ``overrides`` já trouxer a chave).
        supersede: motivo para substituir um adendo existente; o anterior é arquivado e a linha
            vai para ``DESVIOS.md``.

    O protocolo tem de existir e conferir com a configuração em uso (A19). Valor que viole as regras
    do leitor (por exemplo, gás medido acima do que o teto da operação admite) é ``ConfigError``:
    o teto sobe só com ``overrides`` explícito e justificado.
    """
    env = os.environ if environ is None else environ
    code_id = cfg.require_code_id("freeze --network", env)
    protocol, protocol_sha = load_protocol(cfg)
    if protocol.get("configSha256") != cfg.config_sha256():
        raise ProtocolError("configs/testnet.yaml difere da configuração congelada no protocolo: adendo não gravado")
    base = cfg.network(network)
    path = addendum_path(cfg, network)
    registered_before = _registered_sha(cfg, network, ADDENDUM_NAME)
    # adendo registrado em congelamento.jsonl e apagado: regravar sem desvio apagaria o rastro (A19)
    missing_registered = registered_before is not None and not path.exists()
    if path.exists() and not supersede:
        raise ProtocolError(f"{ADDENDUM_NAME} de {network} já existe (gravação única): use --supersede \"motivo\"")
    if missing_registered and not supersede:
        raise ProtocolError(f"{ADDENDUM_NAME} de {network} registrado em {FREEZE_LOG_NAME} e ausente: um novo "
                            "adendo exige --supersede \"motivo\" (a linha vai para DESVIOS.md)")
    if supersede is not None:
        _clean_text(supersede, "supersede")
        if not path.exists() and not missing_registered:
            raise ProtocolError(f"--supersede sem {ADDENDUM_NAME} anterior em {network}")
    chosen: dict[str, Any] = dict(overrides or {})
    reasons: dict[str, str] = {k: _clean_text(v, f"justificativa de {k}") for k, v in dict(justifications or {}).items()}
    gas = measured_gas(cfg.network_dir(network))
    if use_measured_gas:
        for name, item in gas.items():
            key = f"gas.expected.{name}"
            if name in OPERATIONS and key not in chosen and int(item["max"]) != int(base.gas.expected[name]):
                chosen[key] = int(item["max"])
                reasons.setdefault(key, f"máximo de gasUsed medido nos recibos do degrau 0 ({item['n']} recibo(s) com "
                                        "status 1, sondas negativas fora)")
    full_record: dict[str, Any] = _deployment_record(cfg, network)
    if gas:
        full_record["gasMeasured"] = gas
    full_record.update(dict(record or {}))
    archived: Path | None = None
    previous_sha: str | None = None
    if path.exists():
        previous_sha = load_addendum(path)[1]
    document = {
        "schema": ADDENDUM_SCHEMA,
        "network": network,
        "chainId": base.chain_id,
        "createdAt": created_at or _now(),
        "configSha256": cfg.config_sha256(),
        "protocolSha256": protocol_sha,
        "codeId": code_id,
        "overrides": chosen,
        "justifications": reasons,
        "record": full_record,
        "supersedes": None,
    }
    _effective, changed, _rec = validate_addendum(document, cfg, network)  # recusa antes de gravar qualquer coisa
    if path.exists():
        archived = _archive(path)
        if supersede is not None:
            document["supersedes"] = {"file": archived.name, "sha256": previous_sha, "reason": " ".join(supersede.split())}
        os.rename(path, archived)
        sha_old = path.with_name(ADDENDUM_SHA_NAME)
        if sha_old.exists():
            os.rename(sha_old, archived.with_suffix(".sha256"))
        _sync_dir(path.parent)
        append_deviation(cfg, "adendo_substituido", supersede or "substituição do adendo",
                         data={"network": network, "archived": archived.name, "old_sha256_prefix": (previous_sha or "")[:12]})
    elif missing_registered:
        document["supersedes"] = {"file": None, "sha256": registered_before, "reason": " ".join(str(supersede).split())}
        stale_sha = path.with_name(ADDENDUM_SHA_NAME)
        if stale_sha.exists():  # ADENDO.sha256 órfão: arquivado, nunca sobrescrito
            os.rename(stale_sha, _archive(stale_sha))
            _sync_dir(path.parent)
        append_deviation(cfg, "adendo_ausente_substituido", str(supersede),
                         data={"network": network, "old_sha256_prefix": str(registered_before)[:12]})
    _write_once(path, _json_bytes(document))
    digest = sha256_file(path)
    _write_once(path.with_name(ADDENDUM_SHA_NAME), _sha_line(digest, ADDENDUM_NAME))
    line = {"ts": document["createdAt"], "event": "ADDENDUM", "network": network, "file": ADDENDUM_NAME,
            "sha256": digest, "protocolSha256": protocol_sha, "overridden": list(changed),
            "supersedes": archived.name if archived else ("ausente" if missing_registered else None)}
    _append_durable(freeze_log_path(cfg, network), canonical_json(line) + "\n")
    return FreezeResult(path=path, sha256=digest, document=document, archived=archived, overridden=changed)


# ---------------------------------------------------------------------------- identificador de código
def accepted_code_ids(cfg: TestnetConfig, protocol: Mapping[str, Any]) -> list[dict[str, str | None]]:
    """Identificadores de código aceitos, em ordem: o do protocolo e os de cada troca em ``DESVIOS.md``."""
    out: list[dict[str, str | None]] = [{"code_id": protocol.get("codeId"), "code_dir": protocol.get("frozenCopy")}]
    for entry in read_deviations(cfg):
        if entry.get("kind") == "code_change":
            out.append({"code_id": entry.get("new_code_id"), "code_dir": entry.get("new_code_dir")})
    return out


def _manifest(path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            name = parts[1].lstrip("*").strip()
            out[name[2:] if name.startswith("./") else name] = parts[0]
    return out


def _code_diff(cfg: TestnetConfig, old_dir: str | None, new_dir: str | None) -> dict[str, Any]:
    root = cfg.root / "execucoes"
    old = _manifest(root / old_dir / _MANIFEST) if old_dir else None
    new = _manifest(Path(new_dir) / _MANIFEST) if new_dir and Path(new_dir).is_absolute() else (
        _manifest(root / new_dir / _MANIFEST) if new_dir else None)
    if old is None or new is None:
        return {"available": False, "added": [], "removed": [], "changed": []}
    return {"available": True,
            "added": sorted(set(new) - set(old)),
            "removed": sorted(set(old) - set(new)),
            "changed": sorted(name for name in set(old) & set(new) if old[name] != new[name])}


# ---------------------------------------------------------------------------- trava A19
def _check_deployment_record(cfg: TestnetConfig, network: str, document: Mapping[str, Any]) -> None:
    """Confere ``<deployments>/<rede>.json`` com ``record.deploymentSha256`` do adendo, se o adendo o trouxer.

    O registro de implantação é o único alvo de contrato da política de destinos (A7): trocado ou
    apagado depois do adendo, nada roda.
    """
    record = document.get("record")
    expected = record.get("deploymentSha256") if isinstance(record, Mapping) else None
    if expected is None:
        return
    path = cfg.path("deployments") / f"{network}.json"
    if not path.is_file():
        raise ProtocolError(f"registro de implantação {path.name} ausente, mas {ADDENDUM_NAME} de {network} "
                            "registra deploymentSha256")
    if sha256_file(path) != expected:
        raise ProtocolError(f"registro de implantação {path.name}: sha256 diferente do record.deploymentSha256 "
                            f"de {ADDENDUM_NAME} de {network} (registro alterado depois do adendo)")


def check_frozen(cfg: TestnetConfig, network: str, *, require_addendum: bool = False, code_change: str | None = None,
                 scratch_flag: bool = False, environ: Mapping[str, str] | None = None,
                 now: str | None = None) -> FrozenCheck:
    """Trava A19 de todo ``--execute`` em rede pública (ver a docstring do módulo); levanta ``ProtocolError``.

    Args:
        require_addendum: ``True`` em ``session`` (degrau 1 em diante): sem adendo é recusa.
        code_change: motivo de rodar com ``IRISAUTH_CODE_ID`` diferente do último aceito.
        scratch_flag: o ``--scratch-area`` da linha de comando (obrigatório em área de ensaio).
    """
    env = os.environ if environ is None else environ
    notes: list[str] = []
    if cfg.scratch_area and not scratch_flag:
        raise ProtocolError(f"{cfg.scratch_banner()}: --execute em área de ensaio exige também --scratch-area")
    code_id = cfg.require_code_id("--execute", env)
    protocol, protocol_sha = load_protocol(cfg)
    config_sha = cfg.config_sha256()
    if protocol.get("configSha256") != config_sha:
        raise ProtocolError("configs/testnet.yaml foi editado depois do freeze (configSha256 diferente do "
                            "PROTOCOLO.json): recusa sem flag que contorne; a configuração só muda pelo adendo")
    if network not in (protocol.get("plans") or {}):
        raise ProtocolError(f"a rede {network} não está no protocolo congelado")
    plan_item = protocol["plans"][network]
    plan_file = cfg.results_dir / plan_item["file"]
    if not plan_file.exists() or sha256_file(plan_file) != plan_item["sha256"]:
        raise ProtocolError(f"plano de {network} ausente ou diferente do congelado no protocolo")
    pinned = protocol.get("pinnedArtifact") or {}
    pinned_file = cfg.path("pinned") / Path(str(pinned.get("file", ""))).name
    if not pinned_file.is_file() or sha256_file(pinned_file) != pinned.get("sha256"):
        raise ProtocolError("artefato fixado ausente ou diferente do congelado no protocolo")
    path = addendum_path(cfg, network)
    sha_path = path.with_name(ADDENDUM_SHA_NAME)
    registered = _registered_sha(cfg, network, ADDENDUM_NAME)
    # Adendo apagado depois de criado: sem esta conferência, os comandos que não exigem adendo
    # (fund, smoke, gas-variants, reconcile, unstick, sweep, smoke-send, deploy) rodariam com o YAML puro.
    if registered is not None and not path.exists():
        raise ProtocolError(f"{ADDENDUM_NAME} registrado em {FREEZE_LOG_NAME} e ausente ({network}): "
                            "restaure o adendo ou registre a decisão em DESVIOS.md; nada roda com o YAML puro")
    if registered is not None and not sha_path.exists():
        raise ProtocolError(f"{ADDENDUM_SHA_NAME} ausente ({network}) com {ADDENDUM_NAME} registrado em "
                            f"{FREEZE_LOG_NAME}: adendo não conferível")
    if sha_path.exists() and not path.exists():
        raise ProtocolError(f"{ADDENDUM_SHA_NAME} sem {ADDENDUM_NAME} ao lado ({network}): adendo apagado?")
    if path.exists():
        try:
            document, digest = load_addendum(path)
        except ConfigError as exc:
            raise ProtocolError(str(exc)) from None
        if registered is None:
            raise ProtocolError(f"{ADDENDUM_NAME} de {network} sem registro em {FREEZE_LOG_NAME}: adendo não conferível")
        if registered != digest:
            raise ProtocolError(f"{ADDENDUM_NAME} de {network}: sha256 diferente do registrado quando foi criado")
        _check_deployment_record(cfg, network, document)
    elif require_addendum:
        raise ProtocolError(f"sessão sem {ADDENDUM_NAME} de {network}: grave o adendo (freeze --network {network}) "
                            "depois do degrau 0")
    try:
        resolved = resolve(cfg, network)
    except ConfigError as exc:
        raise ProtocolError(str(exc)) from None
    change: dict[str, Any] | None = None
    if code_id is not None:
        accepted = accepted_code_ids(cfg, protocol)
        last = accepted[-1]
        if last["code_id"] is None:
            notes.append("protocolo congelado sem IRISAUTH_CODE_ID (área de ensaio)")
        elif code_id != last["code_id"]:
            if not code_change:
                raise ProtocolError(
                    f"IRISAUTH_CODE_ID {code_id[:12]}... diferente do último aceito ({str(last['code_id'])[:12]}...): "
                    "rode com --code-change \"motivo\" (a linha vai para DESVIOS.md)")
            new_dir = str(env.get("IRISAUTH_CODE_DIR", "")).strip() or None
            diff = _code_diff(cfg, last.get("code_dir"), new_dir)
            change = append_deviation(cfg, "code_change", code_change, now=now, data={
                "network": network, "old_code_id": last["code_id"], "new_code_id": code_id,
                "old_code_dir": last.get("code_dir"), "new_code_dir": Path(new_dir).name if new_dir else None,
                "files": diff,
            })
    elif not cfg.scratch_area:  # pragma: no cover - require_code_id já recusou
        raise ProtocolError("IRISAUTH_CODE_ID ausente")
    return FrozenCheck(network=network, protocol_sha256=protocol_sha, config_sha256=config_sha,
                       addendum_sha256=resolved.addendum_sha256, code_id=code_id, resolved=resolved,
                       code_change=change, scratch_area=cfg.scratch_area, notes=tuple(notes))
