"""Relatório da campanha em testnet: CSV, exclusões, estatísticas, H1, tabelas e figuras (sem rede).

Lê só arquivos locais: os diários de escrita antecipada de cada ambiente
(``results/testnet/<rede>/sessoes/<id>/journal.jsonl`` nas redes públicas e
``results/testnet/local/<braço>/sessoes/<id>/journal.jsonl`` nos controles locais, mesma estrutura),
a evidência bruta da sessão (``raw/txs.jsonl``, só para recalcular o calldata quando a linha
``SIGNED`` não traz ``calldata_bytes``), o registro por requisição do guarda (``rpc.jsonl``), o
registro de slots (``slots.csv``), a cópia do registro de implantação (``<ambiente>/implantacao.json`` nas redes públicas;
``<braço>/<rodada>/implantacao.json`` nos controles locais, um por rodada)
e o relatório de gás do Hardhat (``blockchain/reports/gas.json``). Não abre conexão, não lê
``secrets/`` e não carrega carteira.

Saídas (seção 5.11 do projeto), todas com caminhos relativos à raiz do repositório:

- ``<ambiente>/dados/operacoes.csv`` (uma linha por operação), ``gas_variantes.csv``,
  ``leituras.csv``, ``sessoes.csv``, ``rajadas.csv`` e ``eventos_rpc.csv``;
- ``relatorio/tabelas/t1_condicoes`` a ``t9_degrau3`` (``.md`` e ``.tex``), mais
  ``t2b_gas_json`` (conferência cruzada com ``gas.json``);
- ``relatorio/figuras/f1_ecdf_linc`` a ``f4_linha_do_tempo`` (``.pdf`` e ``.png``);
- ``relatorio/relatorio_testnet.md`` e ``relatorio/resumo.json``.

**O que o relatório lê de cada linha.** Os campos obrigatórios de ``EVENT_FIELDS``
(:mod:`irisauth.chain.journal`) e os opcionais do exemplo ``tests/data/testnet_journal_exemplo.jsonl``.
Além deles, quando existirem: em ``SIGNED``, ``variant`` (nome de uma das 15 variantes de gás,
``GAS_VARIANTS``), ``sample``, ``burst`` (identificador da rajada) e ``tip_arm`` (braço de gorjeta);
em ``RECEIPT``, ``clock_jump_ms`` (salto entre relógio de parede e monotônico durante a espera) e
``suspended``; em ``SESSION_START``, ``code_keccak256`` (``keccak256`` mascarado do código do
contrato) e ``receipt_poll_ms``; em ``PREFLIGHT.checks``, ``finality_gap_blocks`` e
``missed_slot_baseline`` (fração de slots sem bloco na linha de base). ``slots.csv`` tem as colunas
``number`` e ``timestamp`` (carimbo do bloco em segundos), uma linha por bloco da janela.

**Exclusões (5.7).** As marcas ``X1`` a ``X9`` de cada linha são a união das que o executor gravou
em ``RECEIPT.marks`` com as que o relatório deriva do diário: X1 (``CENSORED``: censurada à
direita, entra nos percentis como "maior que 600 s"), X2 (``SEND_ERROR``, ou ``SENT.rpc_error``
com a transação achada pelo hash: erro de RPC no envio resolvido pelo mesmo bruto), X3 (sessão
degradada), X4 (``status 0`` fora das sondas negativas), X5 (aquecimento),
X6 (``REORGED``), X7 (lacuna de sondagem, batimento ou salto de relógio; acima de 12 s ou
suspensão sai da latência), X8 (estrato diferente do primeiro) e X9 (concluída por retomada).
Não há exclusão por valor.

**Rodadas e sessões de operação.** Linhas e sessões são agrupadas por (rodada, identificador): a
rodada é a pasta que contém a ``sessoes/`` do diário (``<braço>/rNN[-blocoK]`` nos braços locais,
a própria pasta da rede nas redes públicas), para que ``deploy`` ou ``implantacao`` de duas rodadas
não se misturem. Sessões com ``SESSION_START.kind = "operacao"`` (implantação, abastecimento,
devolução, fumaça de envio) não entram nas estatísticas de sessão nem na marca X3; as linhas delas
continuam no gás da implantação e na contabilidade.

**Tempos (5.2).** ``RECEIPT`` com ``clock_offset_ms`` numérico já traz ``chain_delta_ms``,
``d_obs_ms`` e ``k_slot`` corrigidos pelo desvio SNTP e é usado como está. Sem esse campo
(diários antigos, recibos de retomada), o relatório aplica o ``offset_ms`` da linha ``CLOCK`` mais
próxima de ``t0`` na mesma sessão (convenção de ``timing.chain_delta_ms``: o desvio é SOMADO ao
relógio local) ao recalcular ``chain_delta_ms`` e ``k_slot`` e aos ``chain_delta_ms``/``d_obs_ms``
gravados; sem ``CLOCK`` com desvio (nó local), os valores ficam como estão. A convenção usada
vai em ``resumo.json`` (``timing``). Fase do envio: nas redes públicas, a de ``SENT.phase_s``
(grade de 12 s); nos braços locais com mineração por intervalo, ``(t0 − carimbo do bloco) mod
intervalo`` (grade do minerador do Hardhat); nos braços com automine, sem fase.

**Decisões.** ``conforme`` de um ``logVerification`` com ``status 1`` usa ``RECEIPT.decision``; se
ela faltar (ou houver ``annotate_error``), a decisão vem do evento ``VerificationLogged`` do
contrato no recibo bruto (``raw/receipts.jsonl``); sem ele, fica indeterminada (``None``, contada
à parte em T6), nunca ``False``.

**H1 (5.1, 5.9).** Para cada par (passo ou variante, papel do remetente), o conjunto de valores
do gás líquido de calldata (``gasUsed − (4·z + 16·nz)``) no ambiente avaliado é idêntico ao do
controle ``local-auto``. Igualdade exata, sem tolerância. Nas redes públicas os 15 pares de
variante são exigidos; faltando algum, H1 fica indeterminado (``None``), nunca verdadeiro. Os
braços locais além da referência não rodam o bloco de variantes, por desenho: neles só os pares
de passo (e as variantes que tiverem) são comparados, com o rótulo "sem pares de variante (por
desenho)". Sondas negativas, transações com X4, transferências e a implantação ficam fora.

Funções de tabela e de CSV copiadas de ``irisauth.experiments.e2_common`` (importar aquele
módulo carregaria ``irisauth.mvp.settings``): ``markdown_table``, ``latex_table`` e ``write_csv``.
De fora da camada da testnet, importa só ``describe_latency`` de :mod:`irisauth.metrics.stats`.
Matplotlib é importado só ao desenhar figuras.

Uso: ``.venv/bin/python -m irisauth.testnet report --networks local-auto local-auto-unlocked
local-12s hoodi sepolia`` (ou ``python -m irisauth.testnet.report ...``).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import re
import sys
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

import numpy as np
from eth_utils import keccak

from irisauth.chain.journal import (
    JOURNAL_NAME, RAW_DIR, RAW_RECEIPTS, RAW_TXS, RPC_LOG_NAME, SESSIONS_DIR, journal_paths, scan_journal,
)
from irisauth.chain.networks import WEI_PER_ETH, WEI_PER_GWEI, calldata_cost
from irisauth.metrics.stats import describe_latency

__all__ = [
    "LOCAL_ARMS",
    "LOCAL_BLOCK_INTERVAL_S",
    "H1_NO_VARIANTS_NOTE",
    "TIMING_CONVENTION",
    "PUBLIC_NETWORKS",
    "REFERENCE_ARM",
    "PRIMARY_NETWORK",
    "LIFECYCLE_STEPS",
    "GAS_VARIANTS",
    "MARKS",
    "OPERATION_COLUMNS",
    "TABLE_NAMES",
    "FIGURE_NAMES",
    "Exclusions",
    "Analysis",
    "Environment",
    "ReportError",
    "add_arguments",
    "arrival_wait",
    "assign_strata",
    "bootstrap_quantile_ci",
    "build_operations",
    "calldata_from_raw",
    "code_identity",
    "command",
    "cross_check_gas_json",
    "decision_from_receipt",
    "decisions_summary",
    "environment_dir",
    "finality_summary",
    "gas_groups",
    "gas_json_net",
    "h1_test",
    "is_operation_session",
    "kslot_summary",
    "latex_table",
    "latency_rows",
    "latency_summary",
    "load_environment",
    "main",
    "markdown_table",
    "net_gas",
    "quantile",
    "role_class",
    "run_label",
    "run_report",
    "session_label",
    "summarize_sessions",
    "write_csv",
]

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------- constantes
#: Braços locais (seção 5.9); ficam em ``results/testnet/local/<braço>/``.
LOCAL_ARMS: Final[tuple[str, ...]] = ("local-auto", "local-auto-unlocked", "local-12s", "local-1s")
#: Redes públicas; ficam em ``results/testnet/<rede>/``.
PUBLIC_NETWORKS: Final[tuple[str, ...]] = ("hoodi", "sepolia")
#: Referência de H1 e da conferência com ``gas.json``.
REFERENCE_ARM: Final[str] = "local-auto"
#: Rede da hipótese confirmatória (regras Osaka).
PRIMARY_NETWORK: Final[str] = "hoodi"
#: Rede de regras diferentes (Amsterdam): só descritiva, sempre com data, bloco e o rótulo.
SEPOLIA_LABEL: Final[str] = "regras de Amsterdam, em revisão"
CHAIN_IDS: Final[Mapping[str, int]] = {"hoodi": 560048, "sepolia": 11155111}
LOCAL_CHAIN_ID: Final[int] = 31337
#: Duração do slot das duas redes (s).
SLOT_SECONDS: Final[float] = 12.0
#: Resolução declarada de ``L_inc`` nas redes públicas (5.2).
PUBLIC_RESOLUTION: Final[str] = "0,7 a 1,0 s"
#: Intervalo do minerador do Hardhat nos braços locais com mineração por intervalo (s), quando o
#: ``SESSION_START`` não traz ``mining``/``block_time_ms`` (``configs/testnet.yaml``, ``local_control.arms``).
LOCAL_BLOCK_INTERVAL_S: Final[Mapping[str, float]] = {"local-12s": 12.0, "local-1s": 1.0}
#: Rótulo de H1 nos braços locais que não rodam o bloco de variantes do degrau 0.
H1_NO_VARIANTS_NOTE: Final[str] = "sem pares de variante (por desenho)"
#: ``SESSION_START.kind`` das sessões de operação (implantação, abastecimento, devolução, fumaça).
OPERATION_SESSION_KIND: Final[str] = "operacao"
#: Convenção de relógio dos tempos de cadeia (gravada em ``resumo.json``).
TIMING_CONVENTION: Final[str] = (
    "chain_delta_ms = carimbo do bloco − (t0 + desvio); d_obs_ms = (observação + desvio) − carimbo; "
    "desvio SNTP somado ao relógio local (timing.chain_delta_ms). 'recibo': RECEIPT.clock_offset_ms "
    "numérico, campos usados como gravados; 'clock': desvio da linha CLOCK mais próxima de t0 na sessão, "
    "aplicado pelo relatório; 'nenhuma': sem desvio conhecido (nó local), relógio local."
)
#: ``topic0`` do evento ``VerificationLogged(bytes32,bytes32,bool,bool,uint8,uint32,address,uint64)``.
_VERIFICATION_LOGGED_TOPIC: Final[str] = "0x" + keccak(
    text="VerificationLogged(bytes32,bytes32,bool,bool,uint8,uint32,address,uint64)").hex()

#: Sequência de 12 chamadas do ciclo de vida (5.3): (passo, nome, função, decisão esperada).
LIFECYCLE_STEPS: Final[tuple[tuple[int, str, str, bool | None], ...]] = (
    (1, "enroll", "registerTemplate", None),
    (2, "verify_genuine", "logVerification", True),
    (3, "verify_impostor_stolen_token", "logVerification", False),
    (4, "revoke", "revokeTemplate", None),
    (5, "verify_after_revoke", "logVerification", False),
    (6, "contract_stale_revoked", "logVerification", False),
    (7, "reissue_from_revoked", "reissueTemplate", None),
    (8, "verify_new_token", "logVerification", True),
    (9, "verify_old_token", "logVerification", False),
    (10, "contract_stale_replaced", "logVerification", False),
    (11, "reissue_from_active", "reissueTemplate", None),
    (12, "verify_after_rotation", "logVerification", True),
)
_STEP_NAMES: Final[Mapping[int, str]] = {step: name for step, name, _f, _d in LIFECYCLE_STEPS}

#: As 15 variantes de gás (5.3), por (variante, função, papel do remetente). Os nomes são os
#: cenários de ``blockchain/reports/gas.json``, para a conferência cruzada.
GAS_VARIANTS: Final[tuple[tuple[str, str, str], ...]] = (
    ("registerTemplate_with_holder", "registerTemplate", "operator"),
    ("registerTemplate", "registerTemplate", "operator"),
    ("registerTemplate", "registerTemplate", "owner"),
    ("logVerification_accepted", "logVerification", "operator"),
    ("logVerification_rejected_no_match", "logVerification", "operator"),
    ("logVerification_rejected_hash_mismatch", "logVerification", "operator"),
    ("logVerification_rejected_revoked", "logVerification", "operator"),
    ("logVerification_rejected_unregistered", "logVerification", "operator"),
    ("revokeTemplate", "revokeTemplate", "operator"),
    ("revokeTemplate", "revokeTemplate", "owner"),
    ("revokeTemplate_by_holder", "revokeTemplate", "holder"),
    ("reissueTemplate_from_active", "reissueTemplate", "operator"),
    ("reissueTemplate_from_revoked", "reissueTemplate", "operator"),
    ("setOperator_authorize", "setOperator", "owner"),
    ("setOperator_deauthorize", "setOperator", "owner"),
)

#: Critérios de exclusão fixados antes (5.7).
MARKS: Final[Mapping[str, str]] = {
    "X1": "sem recibo em 600 s: censurada à direita",
    "X2": "erro de RPC no envio, resolvido pelo mesmo bruto",
    "X3": "sessão degradada",
    "X4": "reversão ou falta de gás por erro do experimento",
    "X5": "usuário de aquecimento",
    "X6": "reorganização da primeira inclusão",
    "X7": "lacuna de sondagem, travamento local ou salto de relógio",
    "X8": "estrato diferente",
    "X9": "operação concluída por retomada",
}

#: Funções do contrato (o resto, transferência, carimbo e queima de nonce, fica fora do gás).
CONTRACT_FUNCTIONS: Final[frozenset[str]] = frozenset(
    {"registerTemplate", "logVerification", "revokeTemplate", "reissueTemplate", "setOperator"}
)
_OPERATION_FUNCTIONS: Final[Mapping[str, str]] = {
    "register": "registerTemplate", "log_verification": "logVerification", "revoke": "revokeTemplate",
    "reissue": "reissueTemplate", "set_operator": "setOperator",
}
#: Faixas de gás usado para a fração com ``k_slot ≥ 2`` (limite superior inclusivo).
GAS_BANDS: Final[tuple[tuple[str, float], ...]] = (
    ("até 40 mil", 40_000), ("40 a 80 mil", 80_000), ("acima de 80 mil", math.inf),
)

#: Colunas de ``operacoes.csv`` (5.11). Nenhuma liga uma linha a pessoa ou a imagem.
OPERATION_COLUMNS: Final[tuple[str, ...]] = (
    "rede", "estrato", "sessao", "usuario", "passo", "passo_nome", "variante", "amostra", "funcao",
    "operacao", "papel", "papel_classe", "op_id", "nonce", "calldata_bytes", "calldata_zero_bytes",
    "calldata_gas", "gas_estimate", "gas_source", "gas_limit", "gas_used", "gas_net", "status",
    "base_fee_wei", "max_fee_per_gas_wei", "priority_fee_wei", "effective_gas_price_wei", "fee_wei",
    "timed", "warmup", "pause_s", "phase_s", "t0_utc", "sign_ms", "limiter_wait_ms", "sub_ms",
    "inc_ms", "last_null_ms", "first_hit_ms", "polls", "max_poll_gap_ms", "k_slot",
    "chain_delta_ms", "d_obs_ms", "fin_ms", "finalized_number", "block_number", "block_hash",
    "block_timestamp", "transaction_index", "expected_decision", "decision", "expect_revert",
    "revert_reason", "conforme", "censored", "in_latency", "latency_exclusion",
    "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9",
    "attempts", "rebroadcasts", "replaced", "reorged", "burned", "endpoint_host", "load_1m",
    "heartbeat_ms", "clock_jump_ms", "burst", "tip_arm", "tx_hash",
)
SESSION_COLUMNS: Final[tuple[str, ...]] = (
    "rede", "sessao", "estrato", "indice", "estagio", "inicio_utc", "fim_utc", "start_at", "atraso_s",
    "regras", "code_keccak256", "code_id", "config_sha256", "addendum_sha256", "operacoes",
    "cronometradas", "preflights", "preflights_recusados", "trocas_de_ponto", "testemunha_substituida",
    "rpc_requisicoes", "rpc_erros", "rpc_taxa_erro", "slots_sem_bloco", "slots_total",
    "fracao_sem_bloco", "linha_de_base_sem_bloco", "maior_interrupcao_s", "degradada",
    "motivos_degradacao", "parada", "fim_motivo", "sync_mode",
)
READ_COLUMNS: Final[tuple[str, ...]] = ("rede", "sessao", "op_id", "funcao", "usuario", "block_number", "ms")
RPC_EVENT_COLUMNS: Final[tuple[str, ...]] = (
    "rede", "sessao", "ts", "evento", "op_id", "papel", "de", "para", "endpoint", "motivo", "erro", "ms",
)
BURST_COLUMNS: Final[tuple[str, ...]] = (
    "rede", "rajada", "transacoes", "incluidas", "blocos", "primeiro_bloco", "ultimo_bloco",
    "blocos_ate_escoar", "max_por_bloco", "por_bloco",
)
TABLE_NAMES: Final[tuple[str, ...]] = (
    "t1_condicoes", "t2_gas", "t2b_gas_json", "t3_linc", "t4_decomposicao", "t5_finalizacao",
    "t6_decisoes", "t7_contabilidade", "t8_custo_cenarios", "t9_degrau3",
)
FIGURE_NAMES: Final[tuple[str, ...]] = ("f1_ecdf_linc", "f2_gas_funcao", "f3_linc_fase", "f4_linha_do_tempo")

#: As 20 contas públicas do mnemônico do Hardhat, em ordem (m/44'/60'/0'/0/0 a 19). O relatório
#: só precisa delas para recalcular o calldata de ``setOperator`` em ``gas.json`` (o cenário
#: autoriza ``signers[2 + i % 18]``). Endereços públicos de desenvolvimento, sem chave.
_HARDHAT_ACCOUNTS: Final[tuple[str, ...]] = (
    "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266", "0x70997970C51812dc3A010C7d01b50e0d17dc79C8",
    "0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC", "0x90F79bf6EB2c4f870365E785982E1f101E93b906",
    "0x15d34AAf54267DB7D7c367839AAf71A00a2C6A65", "0x9965507D1a55bcC2695C58ba16FB37d819B0A4dc",
    "0x976EA74026E726554dB657fA54763abd0C3a0aa9", "0x14dC79964da2C08b23698B3D3cc7Ca32193d9955",
    "0x23618e81E3f5cdF7f54C3d65f7FBc0aBf5B21E8f", "0xa0Ee7A142d267C1f36714E4a8F75612F20a79720",
    "0xBcd4042DE499D14e55001CcbB24a551F3b954096", "0x71bE63f3384f5fb98995898A86B02Fb2426c5788",
    "0xFABB0ac9d68B0B445fB7357272Ff202C5651694a", "0x1CBd3b2770909D4e10f157cABC84C7264073C9Ec",
    "0xdF3e18d64BC6A983f673Ab319CCaE4f1a57C7097", "0xcd3B766CCDd6AE721141F452C550Ca635964ce71",
    "0x2546BcD3c84621e976D8185a91A922aE77ECEc30", "0xbDA5747bFD65F08deb54cb465eB87D40e51B197E",
    "0xdD2FD4581271e230360230F9337D5c0430Bf44C0", "0x8626f6940E2eb28930eFb4CeF49B2d1F2C9C1199",
)
_ZERO_ADDRESS: Final[str] = "0x" + "00" * 20
MISSING: Final[str] = "n/d"


class ReportError(RuntimeError):
    """Erro do relatório (entrada ausente ou malformada). Código de saída 1."""

    exit_code = 1


# ---------------------------------------------------------------------------- parâmetros
@dataclass(frozen=True)
class Exclusions:
    """Limiares dos critérios de exclusão (``exclusions`` de ``configs/testnet.yaml``)."""

    X1_censor_s: float = 600.0
    X3_finality_gap_blocks: int = 128
    X3_missed_slot_factor: float = 3.0
    X3_rpc_error_rate: float = 0.05
    X3_resume_gap_s: float = 1800.0
    X7_gap_flag_s: float = 2.0
    X7_gap_exclude_s: float = 12.0
    X7_clock_jump_s: float = 1.0

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "Exclusions":
        """Lê só as chaves conhecidas; chave desconhecida é erro (a configuração é estrita)."""
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ReportError(f"exclusions: chave desconhecida {unknown[0]!r}")
        return cls(**{name: type(getattr(cls, name))(value) for name, value in data.items()})


@dataclass(frozen=True)
class Analysis:
    """Parâmetros do bootstrap (``analysis`` de ``configs/testnet.yaml``)."""

    n_boot: int = 10_000
    ci_level: float = 0.95
    bootstrap_seed: int = 20261215

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "Analysis":
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ReportError(f"analysis: chave desconhecida {unknown[0]!r}")
        return cls(**{name: type(getattr(cls, name))(value) for name, value in data.items()})


# ---------------------------------------------------------------------------- utilidades copiadas
def to_jsonable(value: Any) -> Any:
    """Converte tipos do numpy, ``Path`` e valores não finitos para JSON estrito."""
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return "0x" + value.hex()
    return value


def write_text(path: Path, text: str) -> Path:
    """Grava texto de forma atômica (arquivo temporário e ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_json(path: Path, payload: Any) -> Path:
    """Grava JSON estrito (sem NaN/inf), indentado e em UTF-8."""
    return write_text(path, json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _csv_value(value: Any) -> Any:
    value = to_jsonable(value)
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> Path:
    """Grava uma tabela organizada (uma observação por linha) em CSV, de forma atômica.

    ``columns`` fixa a ordem; sem ele, usa a união das chaves na ordem em que aparecem.
    Valores ausentes ficam vazios; booleanos viram 0/1. (Cópia de ``e2_common.write_csv``.)
    """
    if columns is None:
        seen: dict[str, None] = {}
        for row in rows:
            for key in row:
                seen.setdefault(str(key), None)
        columns = list(seen)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_csv_value(row.get(column)) for column in columns])
    os.replace(tmp, path)
    return path


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], caption: str | None = None,
                   notes: Sequence[str] = ()) -> str:
    """Tabela em Markdown (GitHub), com legenda em negrito acima e notas abaixo (cópia de ``e2_common``)."""
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = []
    if caption:
        lines += [f"**{caption}**", ""]
    lines.append("| " + " | ".join(cell(h) for h in headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    for note in notes:
        lines += ["", f"_{note}_"]
    return "\n".join(lines) + "\n"


_LATEX_ESCAPES: Final[Mapping[str, str]] = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "≤": r"$\leq$", "≥": r"$\geq$", "±": r"$\pm$", "δ": r"$\delta$", "Δ": r"$\Delta$", "↔": r"$\leftrightarrow$",
    "−": r"$-$", "×": r"$\times$", "₂": r"$_2$", "–": r"--", "·": r"$\cdot$", ">": r"$>$", "<": r"$<$",
}


def latex_escape(text: Any) -> str:
    """Escapa os caracteres especiais do LaTeX (e alguns símbolos Unicode usados nas tabelas)."""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(text))


def latex_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], caption: str, label: str,
                notes: Sequence[str] = (), align: str | None = None) -> str:
    """Tabela LaTeX (ambiente ``table`` + ``booktabs``), com legenda em português e rótulo (cópia de ``e2_common``)."""
    align = align or ("l" + "r" * (len(headers) - 1))
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        f"  \\caption{{{latex_escape(caption)}}}",
        f"  \\label{{{label}}}",
        f"  \\begin{{tabular}}{{{align}}}",
        r"    \toprule",
        "    " + " & ".join(latex_escape(h) for h in headers) + r" \\",
        r"    \midrule",
    ]
    for row in rows:
        lines.append("    " + " & ".join(latex_escape(v) for v in row) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}"]
    if notes:
        lines.append(r"  \par\smallskip")
    for note in notes:
        lines.append(f"  {{\\footnotesize {latex_escape(note)}\\par}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def fmt_num(value: Any, digits: int = 2) -> str:
    """Número com vírgula decimal (``n/d`` se ausente; ``∞`` vira "> limite" no chamador)."""
    if _missing(value):
        return MISSING
    return f"{float(value):.{digits}f}".replace(".", ",")


def fmt_int(value: Any) -> str:
    """Inteiro com separador de milhar brasileiro (``1.234.567``)."""
    if _missing(value) or (isinstance(value, float) and math.isinf(value)):
        return MISSING
    return f"{int(round(float(value))):,}".replace(",", ".")


def fmt_pct(rate: Any, digits: int = 1) -> str:
    """Fração em [0, 1] como percentual, sem o símbolo."""
    return MISSING if _missing(rate) else fmt_num(float(rate) * 100.0, digits)


def fmt_bool(value: Any) -> str:
    return MISSING if value is None else ("sim" if bool(value) else "não")


def fmt_seconds(value_ms: Any, *, censor_s: float = 600.0, digits: int | None = None) -> str:
    """Milissegundos como segundos; valor censurado (infinito) vira "> 600" (5.7, X1).

    Sem ``digits``: 2 casas a partir de 1 s e 3 abaixo disso (os braços locais medem em ms).
    """
    if _missing(value_ms):
        return MISSING
    value = float(value_ms)
    if math.isinf(value):
        return "> " + fmt_num(censor_s, 0)
    if digits is None:
        digits = 2 if abs(value) >= 1000.0 else 3
    return fmt_num(value / 1000.0, digits)


def _iso_from_ns(ns: Any) -> str | None:
    if not isinstance(ns, int) or isinstance(ns, bool):
        return None
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if not math.isnan(number) else None


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def repo_root() -> Path:
    """Raiz do repositório: ``IRISAUTH_ROOT`` se definida, senão a pasta do ``pyproject.toml`` acima deste arquivo."""
    env = os.environ.get("IRISAUTH_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def _rel(path: Path | str | None, root: Path) -> str | None:
    """Caminho relativo à raiz (B8); fora dela, só o nome do arquivo."""
    if path is None:
        return None
    path = Path(path).resolve()
    try:
        return path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def role_class(role: Any) -> str | None:
    """Papel sem o número: ``operator1`` vira ``operator``, ``holder3`` vira ``holder``."""
    if not isinstance(role, str) or not role:
        return None
    return re.sub(r"\d+$", "", role)


# ---------------------------------------------------------------------------- calldata e gás líquido
def _selector(signature: str) -> bytes:
    return keccak(text=signature)[:4]


def _word(value: bytes | str | bool | int) -> bytes:
    if isinstance(value, bool):
        return int(value).to_bytes(32, "big")
    if isinstance(value, int):
        return value.to_bytes(32, "big")
    if isinstance(value, str):
        value = bytes.fromhex(value[2:] if value.startswith("0x") else value)
    if len(value) > 32:
        raise ValueError("palavra ABI maior que 32 bytes")
    return value.rjust(32, b"\x00")


def _calldata(signature: str, *args: Any) -> str:
    return "0x" + (_selector(signature) + b"".join(_word(a) for a in args)).hex()


def calldata_from_raw(raw_hex: str) -> str | None:
    """Calldata (``0x…``) de uma transação tipo 2 assinada, ou ``None`` se o bruto não for decodificável."""
    if not isinstance(raw_hex, str):
        return None
    try:
        data = bytes.fromhex(raw_hex[2:] if raw_hex[:2] in ("0x", "0X") else raw_hex)
    except ValueError:
        return None
    if not data or data[0] != 0x02:
        return None
    try:
        import rlp  # dependência do eth-account; só para este recálculo

        items = rlp.decode(data[1:])
    except Exception:  # bruto malformado: o relatório só perde o gás líquido dessa linha
        return None
    if not isinstance(items, list) or len(items) < 8 or not isinstance(items[7], bytes):
        return None
    return "0x" + items[7].hex()


def net_gas(gas_used: Any, *, calldata_bytes: Any = None, calldata_zero_bytes: Any = None,
            calldata_hex: str | None = None) -> tuple[int | None, int | None]:
    """``(gás líquido, custo do calldata)``: ``gasUsed − (4·z + 16·nz)`` (5.2), ou ``(None, None)``."""
    used = _as_int(gas_used)
    cost: int | None = None
    n_bytes, zeros = _as_int(calldata_bytes), _as_int(calldata_zero_bytes)
    if n_bytes is not None and zeros is not None and 0 <= zeros <= n_bytes:
        cost = 4 * zeros + 16 * (n_bytes - zeros)
    elif calldata_hex is not None:
        try:
            cost = calldata_cost(calldata_hex)[2]
        except ValueError:
            cost = None
    if used is None or cost is None:
        return None, cost
    return used - cost, cost


# ---------------------------------------------------------------------------- ambientes
@dataclass
class Environment:
    """Um ambiente do relatório: braço local ou rede pública, com as linhas de todos os diários."""

    name: str
    directory: Path
    kind: str                                    # "local" ou "publica"
    entries: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    #: Pasta de cada sessão, por (rodada, sessão) (ver :func:`load_environment`); a chave só com o
    #: identificador da sessão também é aceita, para ambientes montados à mão.
    session_dirs: dict[Any, Path] = field(default_factory=dict)
    #: Registro de implantação comum ao ambiente: o de ``<ambiente>/implantacao.json`` ou, nos braços
    #: locais, o das rodadas quando todas concordam em endereço e ``runtimeCodeKeccak256``.
    deployment: dict[str, Any] | None = None
    #: Todos os registros de implantação lidos, por rodada (``""`` para o da pasta do ambiente).
    deployments: dict[str, dict[str, Any]] = field(default_factory=dict)
    raw_txs: dict[str, str] = field(default_factory=dict)
    #: Recibos brutos (``raw/receipts.jsonl``) por (rodada, hash), preferindo os de ``source = send``.
    raw_receipts: dict[tuple[str | None, str], dict[str, Any]] = field(default_factory=dict)

    @property
    def chain_id(self) -> int | None:
        if self.kind == "local":
            return LOCAL_CHAIN_ID
        for entry in self.entries:
            if entry.get("event") == "SESSION_START" and _as_int(entry.get("chain_id")) is not None:
                return int(entry["chain_id"])
        return CHAIN_IDS.get(self.name)

    @property
    def has_data(self) -> bool:
        return bool(self.entries)


def environment_dir(results_dir: Path | str, name: str) -> Path:
    """Pasta do ambiente: ``<results>/local/<braço>`` para os braços locais, ``<results>/<rede>`` para as redes."""
    results_dir = Path(results_dir)
    if name in LOCAL_ARMS or name.startswith("local-"):
        return results_dir / "local" / name
    return results_dir / name


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.is_file():
        return out
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            log.warning("%s: linha %d não é JSON; ignorada", path.name, number)
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


#: Chave interna gravada em cada linha lida por :func:`load_environment`: a rodada do diário.
RUN_KEY: Final[str] = "_run"


def run_label(journal_path: Path, env_dir: Path) -> str:
    """Rodada de um diário: a pasta que contém a ``sessoes/`` dele, relativa à pasta do ambiente.

    ``<braço>/r01-bloco0/sessoes/<id>/journal.jsonl`` dá ``"r01-bloco0"``; nas redes públicas
    (``<rede>/sessoes/<id>/journal.jsonl``) dá ``""``. Não é a pasta da sessão: uma operação pode
    ter linhas na sessão ``sNN`` e na de retomada da mesma rodada.
    """
    journal_path, env_dir = Path(journal_path), Path(env_dir)
    sessions = journal_path.parent.parent
    root = sessions.parent if sessions.name == SESSIONS_DIR else env_dir
    try:
        rel = root.resolve().relative_to(env_dir.resolve()).as_posix()
    except ValueError:
        rel = root.name
    return "" if rel == "." else rel


def _run_of(entry: Mapping[str, Any]) -> str | None:
    value = entry.get(RUN_KEY)
    return value if isinstance(value, str) else None


def _session_key(run: str | None, session: Any) -> tuple[str | None, str]:
    return (run, str(session))


def session_label(run: str | None, session: Any) -> str:
    """Rótulo da sessão nos CSV e nas tabelas: o identificador, com a rodada na frente se ele não a trouxer."""
    sid = str(session)
    if not run or sid == run or sid.startswith(run + "-") or sid.startswith(run + ":"):
        return sid
    return f"{run}/{sid}"


def load_environment(results_dir: Path | str, name: str, *, strict: bool = False) -> Environment:
    """Carrega todos os diários do ambiente (``sessoes/*/journal.jsonl``), na ordem de ``seq`` de cada um.

    Cada linha recebe a chave interna ``_run`` (:func:`run_label`); ``session_dirs`` e
    ``raw_receipts`` são indexados por rodada. Linhas danificadas ficam em ``problems`` (com
    ``strict``, levantam ``ReportError``); o relatório segue com as linhas válidas, como o razão de
    gastos.
    """
    directory = environment_dir(results_dir, name)
    env = Environment(name=name, directory=directory, kind="local" if directory.parent.name == "local" else "publica")
    for path in journal_paths(directory):
        found, problems = scan_journal(path)
        if problems:
            if strict:
                raise ReportError(f"diário danificado em {path.parent.name}: {problems[0]}")
            env.problems.extend(f"{path.parent.name}: {p}" for p in problems)
        run = run_label(path, directory)
        for entry in found:
            entry[RUN_KEY] = run
            env.session_dirs.setdefault(_session_key(run, entry["session"]), path.parent)
        env.entries.extend(found)
        for item in _read_jsonl(path.parent / RAW_DIR / RAW_TXS):
            tx_hash, raw = item.get("tx_hash"), item.get("raw")
            if isinstance(tx_hash, str) and isinstance(raw, str):
                env.raw_txs[tx_hash.lower()] = raw
        for item in _read_jsonl(path.parent / RAW_DIR / RAW_RECEIPTS):
            tx_hash, receipt = item.get("tx_hash"), item.get("receipt")
            if not isinstance(tx_hash, str) or not isinstance(receipt, dict):
                continue
            key = (run, tx_hash.lower())
            if key not in env.raw_receipts or item.get("source") == "send":
                env.raw_receipts[key] = receipt
    _load_deployments(env, directory)
    return env


def _deployment_paths(directory: Path) -> list[tuple[str, Path]]:
    """``(rodada, caminho)`` de cada ``implantacao.json``: o da pasta do ambiente e o de cada rodada.

    O ``local-control`` grava o registro na pasta da rodada (``<braço>/rNN[-blocoK]/implantacao.json``,
    ao lado de ``sessoes/``); as redes públicas o têm na pasta do ambiente.
    """
    found: list[tuple[str, Path]] = []
    root = directory / "implantacao.json"
    if root.is_file():
        found.append(("", root))
    if directory.is_dir():
        for child in sorted(p for p in directory.iterdir() if p.is_dir()):
            path = child / "implantacao.json"
            if path.is_file() and (child / SESSIONS_DIR).is_dir():
                found.append((child.name, path))
    return found


def _load_deployments(env: Environment, directory: Path) -> None:
    for run, path in _deployment_paths(directory):
        label = f"{run}/implantacao.json" if run else "implantacao.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            reason = "não é JSON válido" if isinstance(exc, (UnicodeDecodeError, json.JSONDecodeError)) else "ilegível"
            env.problems.append(f"{label}: {reason}")
            continue
        if not isinstance(value, dict):
            env.problems.append(f"{label}: não é um objeto JSON")
            continue
        env.deployments[run] = value
    if "" in env.deployments:
        env.deployment = env.deployments[""]
        return
    identities = {(str(d.get("address") or "").lower(), str(d.get("runtimeCodeKeccak256") or "").lower())
                  for d in env.deployments.values()}
    if len(identities) == 1:
        env.deployment = next(iter(env.deployments.values()))


# ---------------------------------------------------------------------------- operações
def _first(events: Sequence[Mapping[str, Any]], name: str) -> Mapping[str, Any] | None:
    for event in events:
        if event.get("event") == name:
            return event
    return None


def _last(events: Sequence[Mapping[str, Any]], name: str) -> Mapping[str, Any] | None:
    found = None
    for event in events:
        if event.get("event") == name:
            found = event
    return found


def _all(events: Sequence[Mapping[str, Any]], name: str) -> list[Mapping[str, Any]]:
    return [event for event in events if event.get("event") == name]


def decision_from_receipt(receipt: Mapping[str, Any] | None, address: str | None) -> bool | None:
    """``accepted`` do único ``VerificationLogged`` emitido por ``address`` no recibo bruto, ou ``None``.

    Os dados não indexados do evento são ``matched``, ``accepted``, ``status``, ``version`` e
    ``timestamp``; ``accepted`` é a segunda palavra. Sem endereço do registro, sem o evento, com
    mais de um ou com dados ilegíveis: ``None`` (a decisão fica indeterminada, nunca ``False``).
    """
    if not isinstance(receipt, Mapping) or not isinstance(address, str) or not address:
        return None
    found: list[bool] = []
    for log_item in receipt.get("logs") or []:
        if not isinstance(log_item, Mapping) or str(log_item.get("address", "")).lower() != address.lower():
            continue
        topics = log_item.get("topics") or []
        if not topics or str(topics[0]).lower() != _VERIFICATION_LOGGED_TOPIC:
            continue
        data = log_item.get("data")
        try:
            payload = bytes.fromhex(str(data)[2:] if str(data)[:2] in ("0x", "0X") else str(data))
        except ValueError:
            return None
        if len(payload) < 64:
            return None
        found.append(int.from_bytes(payload[32:64], "big") != 0)
    return found[0] if len(found) == 1 else None


def _nearest_offset(clocks: Sequence[tuple[int, float]], wall_ns: int | None) -> float | None:
    """``offset_ms`` da linha ``CLOCK`` mais próxima de ``wall_ns`` (a primeira, sem instante de referência)."""
    if not clocks:
        return None
    if wall_ns is None:
        return clocks[0][1]
    return min(clocks, key=lambda item: abs(item[0] - wall_ns))[1]


def _row_from_events(op_id: str, events: Sequence[Mapping[str, Any]], *, environment: str,
                     raw_txs: Mapping[str, str], exclusions: Exclusions, slot_seconds: float,
                     run: str | None = None, clocks: Mapping[tuple[str | None, str], Sequence[tuple[int, float]]] | None = None,
                     phase_grid: str = "slot", block_intervals: Mapping[tuple[str | None, str], float | None] | None = None,
                     block_interval_s: float | None = None,
                     raw_receipts: Mapping[tuple[str | None, str], Mapping[str, Any]] | None = None,
                     registry_address: str | None = None) -> dict[str, Any] | None:
    signed = _first(events, "SIGNED")
    if signed is None:
        return None
    sents = _all(events, "SENT")
    receipt = _last(events, "RECEIPT")
    replaced = _last(events, "REPLACED")
    censored_event = _first(events, "CENSORED")
    reorged = _first(events, "REORGED")
    burned = _first(events, "BURNED")
    finalized = _last(events, "FINALIZED")
    send_errors = _all(events, "SEND_ERROR")
    first_sent = next((s for s in sents if s.get("t0_wall_ns") is not None), sents[0] if sents else None)

    operation = signed.get("operation")
    function = signed.get("function") or _OPERATION_FUNCTIONS.get(str(operation))
    role = signed.get("role")
    step = _as_int(signed.get("step"))
    variant = signed.get("variant") if isinstance(signed.get("variant"), str) else None
    final_hash = (receipt or {}).get("tx_hash") or (replaced or {}).get("tx_hash") or signed.get("tx_hash")

    calldata_hex = None
    if signed.get("calldata_bytes") is None or signed.get("calldata_zero_bytes") is None:
        for candidate in (final_hash, signed.get("tx_hash")):
            raw = raw_txs.get(str(candidate).lower()) if candidate else None
            if raw:
                calldata_hex = calldata_from_raw(raw)
                if calldata_hex is not None:
                    break
    n_bytes, zeros = _as_int(signed.get("calldata_bytes")), _as_int(signed.get("calldata_zero_bytes"))
    if calldata_hex is not None and (n_bytes is None or zeros is None):
        data = bytes.fromhex(calldata_hex[2:])
        n_bytes, zeros = len(data), data.count(0)
    gas_used = _as_int((receipt or {}).get("gas_used"))
    gas_net, calldata_gas = net_gas(gas_used, calldata_bytes=n_bytes, calldata_zero_bytes=zeros)
    status = _as_int((receipt or {}).get("status"))
    effective = _as_int((receipt or {}).get("effective_gas_price_wei"))
    gas_limit = _as_int((replaced or signed).get("gas_limit"))

    marks = {str(m) for m in ((receipt or {}).get("marks") or []) if str(m) in MARKS}
    timed = signed.get("timed") is True
    warmup = signed.get("warmup") is True
    expect_revert = signed.get("expect_revert") if isinstance(signed.get("expect_revert"), str) else None
    censored = censored_event is not None or "X1" in marks
    if censored:
        marks.add("X1")
    # X2: SEND_ERROR, ou SENT com rpc_error (resposta do envio perdida e transação achada pelo hash)
    if send_errors or any(s.get("rpc_error") for s in sents):
        marks.add("X2")
    if receipt is not None and status == 0 and expect_revert is None:
        marks.add("X4")
    if warmup:
        marks.add("X5")
    if reorged is not None:
        marks.add("X6")
    if (receipt or {}).get("resumed") is True:
        marks.add("X9")

    max_gap_ms = _as_float((receipt or {}).get("max_poll_gap_ms"))
    heartbeat_ms = _as_float((first_sent or {}).get("heartbeat_ms"))
    clock_jump_ms = _as_float((receipt or {}).get("clock_jump_ms"))
    x7_flag = (
        (max_gap_ms is not None and max_gap_ms > exclusions.X7_gap_flag_s * 1000.0)
        or (heartbeat_ms is not None and heartbeat_ms > exclusions.X7_gap_flag_s * 1000.0)
        or (clock_jump_ms is not None and abs(clock_jump_ms) > exclusions.X7_clock_jump_s * 1000.0)
    )
    x7_exclude = (
        (max_gap_ms is not None and max_gap_ms > exclusions.X7_gap_exclude_s * 1000.0)
        or (heartbeat_ms is not None and heartbeat_ms > exclusions.X7_gap_exclude_s * 1000.0)
        or (clock_jump_ms is not None and abs(clock_jump_ms) > exclusions.X7_gap_exclude_s * 1000.0)
        or (receipt or {}).get("suspended") is True
    )
    if x7_flag or x7_exclude:
        marks.add("X7")

    t0_wall_ns = _as_int((first_sent or {}).get("t0_wall_ns"))
    block_ts = _as_int((receipt or {}).get("block_timestamp"))
    inc_ms = _as_float((receipt or {}).get("inc_ms"))
    chain_delta_ms = _as_float((receipt or {}).get("chain_delta_ms"))
    d_obs_ms = _as_float((receipt or {}).get("d_obs_ms"))
    k_slot = _as_int((receipt or {}).get("k_slot"))
    # Desvio SNTP (convenção de timing.chain_delta_ms: somado ao relógio local). Com
    # RECEIPT.clock_offset_ms numérico os campos já vêm corrigidos pelo remetente; sem ele, vale o
    # offset_ms da linha CLOCK mais próxima de t0 na sessão do envio (diários antigos, retomadas).
    receipt_offset = _as_float((receipt or {}).get("clock_offset_ms"))
    offset_ms: float | None
    if receipt_offset is not None:
        clock_correction, offset_ms = "recibo", receipt_offset
    else:
        sent_session = (first_sent or signed).get("session")
        session_clocks = (clocks or {}).get(_session_key(run, sent_session)) or (clocks or {}).get(
            _session_key(run, signed.get("session"))) or []
        offset_ms = _nearest_offset(session_clocks, t0_wall_ns)
        clock_correction = "clock" if offset_ms is not None else "nenhuma"
        if offset_ms is not None and receipt is not None:
            if chain_delta_ms is not None:
                chain_delta_ms -= offset_ms     # gravado no relógio local: Δ = bloco − (t0 + desvio)
            if d_obs_ms is not None:
                d_obs_ms += offset_ms           # d_obs = (observação + desvio) − bloco
    correction = offset_ms or 0.0
    if chain_delta_ms is None and block_ts is not None and t0_wall_ns is not None:
        chain_delta_ms = block_ts * 1000.0 - (t0_wall_ns / 1e6 + correction)
    if k_slot is None and block_ts is not None and t0_wall_ns is not None:
        t0_s = t0_wall_ns / 1e9 + correction / 1000.0
        slot_start = t0_s - ((t0_s - block_ts) % slot_seconds)
        k_slot = int(round((block_ts - slot_start) / slot_seconds))

    # Fase do envio. Redes públicas: SENT.phase_s (grade de 12 s), ou o carimbo do bloco na falta.
    # Braços locais: grade do minerador por intervalo do Hardhat, (t0 − carimbo) mod intervalo; com
    # automine não há grade e a fase fica ausente (fora de F3).
    if phase_grid == "local":
        interval = (block_intervals or {}).get(_session_key(run, signed.get("session")), block_interval_s)
        phase_s = None
        if interval and block_ts is not None and t0_wall_ns is not None:
            phase_s = (t0_wall_ns / 1e9 - block_ts) % float(interval)
    else:
        phase_s = _as_float((first_sent or {}).get("phase_s"))
        if phase_s is None and block_ts is not None and t0_wall_ns is not None:
            phase_s = (t0_wall_ns / 1e9 - block_ts) % slot_seconds

    expected = signed.get("expected_decision")
    decision = (receipt or {}).get("decision")
    decision_source: str | None = "recibo" if isinstance(decision, bool) else None
    indeterminate = False
    conforme: bool | None = None
    if receipt is not None:
        if expect_revert is not None:
            conforme = status == 0 and (receipt.get("revert_reason") == expect_revert)
        elif isinstance(expected, bool):
            if status == 1:
                if not isinstance(decision, bool) or receipt.get("annotate_error"):
                    # recibo de retomada (sem decision) ou anotação falha: decisão do evento no bruto
                    raw_receipt = None
                    for candidate in (final_hash, signed.get("tx_hash")):
                        if candidate:
                            raw_receipt = (raw_receipts or {}).get((run, str(candidate).lower()))
                            if raw_receipt is not None:
                                break
                    derived = decision_from_receipt(raw_receipt, signed.get("to") or registry_address)
                    decision, decision_source = (derived, "bruto") if derived is not None else (None, None)
                if isinstance(decision, bool):
                    conforme = decision is expected
                else:
                    indeterminate = True        # nem RECEIPT nem bruto dizem a decisão: à parte, nunca False
            else:
                conforme = False
        else:
            conforme = status == 1

    is_contract_call = function in CONTRACT_FUNCTIONS
    reason = None
    if not timed:
        reason = "não cronometrada"
    elif warmup:
        reason = "aquecimento (X5)"
    elif burned is not None:
        reason = "nonce consumido (BURNED)"
    elif "X9" in marks:
        reason = "retomada (X9)"
    elif x7_exclude:
        reason = "lacuna acima de 12 s ou suspensão (X7)"
    elif expect_revert is not None:
        reason = "sonda negativa"
    elif not is_contract_call:
        reason = "fora do ciclo de vida"
    elif receipt is None and not censored:
        reason = "sem recibo"
    in_latency = reason is None
    latency_ms = math.inf if censored else inc_ms
    if in_latency and latency_ms is None:
        in_latency, reason = False, "sem inc_ms"

    row: dict[str, Any] = {
        "rede": environment,
        "estrato": None,
        "sessao": session_label(run, signed.get("session")),
        "usuario": signed.get("user"),
        "passo": step,
        "passo_nome": _STEP_NAMES.get(step) if step is not None and variant is None else None,
        "variante": variant,
        "amostra": _as_int(signed.get("sample")),
        "funcao": function,
        "operacao": operation,
        "papel": role,
        "papel_classe": role_class(role),
        "op_id": op_id,
        "nonce": _as_int(signed.get("nonce")),
        "calldata_bytes": n_bytes,
        "calldata_zero_bytes": zeros,
        "calldata_gas": calldata_gas,
        "gas_estimate": _as_int(signed.get("gas_estimate")),
        "gas_source": signed.get("gas_source"),
        "gas_limit": gas_limit,
        "gas_used": gas_used,
        "gas_net": gas_net,
        "status": status,
        "base_fee_wei": _as_int(signed.get("base_fee_wei")),
        "max_fee_per_gas_wei": _as_int((replaced or signed).get("max_fee_per_gas_wei")),
        "priority_fee_wei": _as_int((replaced or signed).get("max_priority_fee_per_gas_wei")),
        "effective_gas_price_wei": effective,
        "fee_wei": gas_used * effective if gas_used is not None and effective is not None else None,
        "timed": timed,
        "warmup": warmup,
        "pause_s": _as_float((first_sent or {}).get("pause_s")),
        "phase_s": phase_s,
        "t0_utc": _iso_from_ns(t0_wall_ns),
        "t0_wall_ns": t0_wall_ns,
        "sign_ms": _as_float(signed.get("sign_ms")),
        "limiter_wait_ms": _as_float((first_sent or {}).get("limiter_wait_ms")),
        "sub_ms": _as_float((first_sent or {}).get("sub_ms")),
        "inc_ms": inc_ms,
        "latency_ms": latency_ms,
        "last_null_ms": _as_float((receipt or {}).get("last_null_ms")),
        "first_hit_ms": _as_float((receipt or {}).get("first_hit_ms")),
        "polls": _as_int((receipt or {}).get("polls")),
        "max_poll_gap_ms": max_gap_ms,
        "k_slot": k_slot,
        "chain_delta_ms": chain_delta_ms,
        "d_obs_ms": d_obs_ms,
        "fin_ms": _as_float((finalized or {}).get("fin_ms")),
        "finalized_number": _as_int((finalized or {}).get("finalized_number")),
        "block_number": _as_int((finalized or receipt or {}).get("block_number")),
        "block_hash": (finalized or receipt or {}).get("block_hash"),
        "block_timestamp": block_ts,
        "transaction_index": _as_int((receipt or {}).get("transaction_index")),
        "expected_decision": expected if isinstance(expected, bool) else None,
        "decision": decision if isinstance(decision, bool) else None,
        "expect_revert": expect_revert,
        "revert_reason": (receipt or {}).get("revert_reason"),
        "conforme": conforme,
        "decisao_indeterminada": indeterminate,
        "decision_source": decision_source,
        "clock_correction": clock_correction,
        "clock_offset_ms": offset_ms,
        "censored": censored,
        "in_latency": in_latency,
        "latency_exclusion": reason,
        "x7_exclude": x7_exclude,
        "marks": sorted(marks, key=lambda m: int(m[1:])),
        "attempts": max([a for a in (_as_int(e.get("attempt")) for e in [*sents, *send_errors]) if a is not None]
                        or [len(sents)]),
        "rebroadcasts": len(_all(events, "REBROADCAST")),
        "replaced": replaced is not None,
        "reorged": reorged is not None,
        "burned": burned is not None,
        "endpoint_host": (first_sent or {}).get("endpoint"),
        "load_1m": _as_float((first_sent or {}).get("load_1m")),
        "heartbeat_ms": heartbeat_ms,
        "clock_jump_ms": clock_jump_ms,
        "burst": signed.get("burst"),
        "tip_arm": signed.get("tip_arm"),
        "tx_hash": final_hash,
        "has_receipt": receipt is not None,
        "run": run,
        "_skey": _session_key(run, signed.get("session")),
    }
    for mark in MARKS:
        row[mark] = mark in marks
    return row


def build_operations(entries: Iterable[Mapping[str, Any]], *, environment: str,
                     raw_txs: Mapping[str, str] | None = None, exclusions: Exclusions | None = None,
                     slot_seconds: float = SLOT_SECONDS, phase_grid: str = "slot",
                     block_interval_s: float | None = None,
                     raw_receipts: Mapping[tuple[str | None, str], Mapping[str, Any]] | None = None,
                     registry_address: str | None = None) -> list[dict[str, Any]]:
    """Uma linha por operação com ``SIGNED`` (as de ``DRY_RUN`` ficam fora), com as marcas X1 a X9.

    As operações são agrupadas por (rodada, ``op_id``) (rodada: chave ``_run`` de
    :func:`load_environment`; ``None`` em linhas montadas à mão). ``phase_grid``: ``"slot"`` (redes
    públicas, fase de ``SENT.phase_s``) ou ``"local"`` (fase na grade do minerador por intervalo:
    ``block_time_ms`` do ``SESSION_START`` da sessão, ou ``block_interval_s``; sem intervalo, como
    no automine, a fase fica ``None``). ``raw_receipts`` (por (rodada, hash)) e
    ``registry_address`` servem para tirar a decisão do ``VerificationLogged`` quando o ``RECEIPT``
    não a traz. As marcas de sessão (X3) e de estrato (X8) entram depois, por
    :func:`summarize_sessions` e :func:`assign_strata` (``apply_session_marks``).
    """
    exclusions = exclusions or Exclusions()
    if phase_grid not in ("slot", "local"):
        raise ValueError(f"grade de fase desconhecida: {phase_grid!r}")
    # Agrupa por (rodada, op_id): duas rodadas de um braço local podem repetir "deploy" etc.
    grouped: dict[tuple[str | None, str], list[Mapping[str, Any]]] = {}
    clocks: dict[tuple[str | None, str], list[tuple[int, float]]] = {}
    intervals: dict[tuple[str | None, str], float | None] = {}
    for entry in entries:
        event = entry.get("event")
        run = _run_of(entry)
        if event == "CLOCK":
            offset = _as_float(entry.get("offset_ms"))
            wall = _as_int(entry.get("wall_ns"))
            if offset is not None and wall is not None:
                clocks.setdefault(_session_key(run, entry.get("session")), []).append((wall, offset))
            continue
        if event == "SESSION_START" and phase_grid == "local":
            mining = entry.get("mining")
            block_ms = _as_float(entry.get("block_time_ms"))
            if mining == "auto":
                intervals[_session_key(run, entry.get("session"))] = None
            elif mining == "interval" and block_ms:
                intervals[_session_key(run, entry.get("session"))] = block_ms / 1000.0
        op_id = entry.get("op_id")
        if not op_id or event in ("READ", "ANOMALY", "NOTE"):
            continue
        grouped.setdefault((run, str(op_id)), []).append(entry)
    rows = []
    for (run, op_id), events in grouped.items():
        row = _row_from_events(op_id, events, environment=environment, raw_txs=raw_txs or {},
                               exclusions=exclusions, slot_seconds=slot_seconds, run=run, clocks=clocks,
                               phase_grid=phase_grid, block_intervals=intervals, block_interval_s=block_interval_s,
                               raw_receipts=raw_receipts, registry_address=registry_address)
        if row is not None:
            rows.append(row)
    return rows


def _set_mark(row: dict[str, Any], mark: str) -> None:
    if not row.get(mark):
        row[mark] = True
        row["marks"] = sorted(set(row["marks"]) | {mark}, key=lambda m: int(m[1:]))


# ---------------------------------------------------------------------------- sessões e estratos
def _read_slots(path: Path) -> list[tuple[int, float]]:
    if not path.is_file():
        return []
    out = []
    with open(path, encoding="utf-8", newline="") as handle:
        for item in csv.DictReader(handle):
            number = _as_int(item.get("number") or item.get("block_number"))
            stamp = _as_float(item.get("timestamp") or item.get("block_timestamp"))
            if number is not None and stamp is not None:
                out.append((number, stamp))
    return sorted(set(out))


def arrival_wait(gaps_s: Sequence[float], *, slot_seconds: float = SLOT_SECONDS) -> dict[str, Any]:
    """Espera de chegada aleatória até o próximo bloco, calculada do registro de slots (5.2).

    Para um instante uniforme na janela coberta pelos intervalos ``g_i`` entre blocos
    consecutivos, ``P(W ≤ w) = Σ min(g_i, w) / Σ g_i`` e ``E[W] = Σ g_i² / (2 Σ g_i)``. Devolve
    média, mediana e p95 exatos, o número de intervalos e os slots sem bloco
    (``round(g / T) − 1`` por intervalo).
    """
    gaps = np.asarray([g for g in gaps_s if g is not None and g > 0], dtype=np.float64)
    if gaps.size == 0:
        return {"n_gaps": 0, "mean_s": None, "median_s": None, "p95_s": None, "missed_slots": None,
                "slots": None, "missed_fraction": None}
    total = float(gaps.sum())

    def inverse(p: float) -> float:
        target = p * total
        lo, hi = 0.0, float(gaps.max())
        for _ in range(80):
            mid = (lo + hi) / 2.0
            if float(np.minimum(gaps, mid).sum()) < target:
                lo = mid
            else:
                hi = mid
        return hi

    missed = int(sum(max(0, int(round(g / slot_seconds)) - 1) for g in gaps))
    slots = int(sum(max(1, int(round(g / slot_seconds))) for g in gaps))
    return {
        "n_gaps": int(gaps.size),
        "mean_s": float((gaps ** 2).sum() / (2.0 * total)),
        "median_s": inverse(0.5),
        "p95_s": inverse(0.95),
        "missed_slots": missed,
        "slots": slots,
        "missed_fraction": missed / slots if slots else None,
    }


def _rpc_stats(path: Path) -> tuple[int, int]:
    total = errors = 0
    for record in _read_jsonl(path):
        if record.get("kind", "request") != "request":
            continue
        total += 1
        outcome = record.get("outcome", "ok" if not record.get("error") else "erro")
        if outcome != "ok":
            errors += 1
    return total, errors


def _row_session_key(row: Mapping[str, Any]) -> Any:
    key = row.get("_skey")
    return tuple(key) if isinstance(key, (tuple, list)) else _session_key(None, row.get("sessao"))


def is_operation_session(session: Mapping[str, Any]) -> bool:
    """Sessão de operação (implantação, abastecimento, devolução, fumaça de envio): ``kind = "operacao"``."""
    return session.get("kind") == OPERATION_SESSION_KIND


def summarize_sessions(env: Environment, rows: list[dict[str, Any]], *, exclusions: Exclusions | None = None,
                       slot_seconds: float = SLOT_SECONDS, include_operations: bool = False) -> list[dict[str, Any]]:
    """Uma linha por sessão de medida (``sessoes.csv``) e a marca X3 nas operações das sessões degradadas.

    As sessões são agrupadas por (rodada, identificador), como as operações. Sessão degradada
    (5.7, X3): ``SESSION_END.degraded``; ``latest − finalized`` acima de 128 blocos no pré-voo;
    slots sem bloco acima de 3 vezes a linha de base; mais de 5% das requisições com erro; ou
    interrupção acima de 30 min entre duas linhas do diário. Fica na análise primária, marcada.

    Sessões de operação (``SESSION_START.kind = "operacao"``) não são sessões de medida: não marcam
    X3 e só voltam (com ``kind = "operacao"`` e ``degradada`` falso) com ``include_operations``,
    para a atribuição de estrato das linhas delas (gás da implantação, contabilidade).
    """
    exclusions = exclusions or Exclusions()
    by_session: dict[tuple[str | None, str], list[Mapping[str, Any]]] = {}
    for entry in env.entries:
        by_session.setdefault(_session_key(_run_of(entry), entry["session"]), []).append(entry)
    rows_by_session: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_session.setdefault(_row_session_key(row), []).append(row)
    sessions = []
    for skey, entries in by_session.items():
        run, raw_sid = skey
        sid = session_label(run, raw_sid)
        entries = sorted(entries, key=lambda e: e["seq"])
        start = _first(entries, "SESSION_START") or {}
        operation = start.get("kind") == OPERATION_SESSION_KIND
        if operation and not include_operations:
            continue
        end = _last(entries, "SESSION_END") or {}
        preflights = _all(entries, "PREFLIGHT")
        reasons: list[str] = []
        if end.get("degraded") is True:
            reasons.append("executor")
        for pre in preflights:
            gap = _as_int((pre.get("checks") or {}).get("finality_gap_blocks"))
            if gap is not None and gap > exclusions.X3_finality_gap_blocks:
                reasons.append(f"latest − finalized = {gap} blocos")
                break
        session_dir = env.session_dirs.get(skey) or env.session_dirs.get(raw_sid)
        rpc_total, rpc_errors = _rpc_stats(session_dir / RPC_LOG_NAME) if session_dir else (0, 0)
        rpc_rate = rpc_errors / rpc_total if rpc_total else None
        if rpc_rate is not None and rpc_rate > exclusions.X3_rpc_error_rate:
            reasons.append(f"{fmt_pct(rpc_rate)}% das requisições com erro")
        slots = _read_slots(session_dir / "slots.csv") if session_dir else []
        gaps = [b[1] - a[1] for a, b in zip(slots, slots[1:])]
        wait = arrival_wait(gaps, slot_seconds=slot_seconds)
        baseline = None
        for pre in preflights:
            baseline = _as_float((pre.get("checks") or {}).get("missed_slot_baseline"))
            if baseline is not None:
                break
        if (baseline is not None and wait["missed_fraction"] is not None
                and wait["missed_fraction"] > exclusions.X3_missed_slot_factor * baseline):
            reasons.append("slots sem bloco acima de 3 vezes a linha de base")
        walls = [e["wall_ns"] for e in entries]
        max_gap_s = max(((b - a) / 1e9 for a, b in zip(walls, walls[1:])), default=0.0)
        if max_gap_s > exclusions.X3_resume_gap_s:
            reasons.append(f"interrupção de {fmt_num(max_gap_s / 60.0, 0)} min")
        session_rows = rows_by_session.get(skey, [])
        if operation:
            reasons = []                     # sessão de operação: fora de X3
        degraded = bool(reasons)
        if degraded:
            for row in session_rows:
                _set_mark(row, "X3")
        warmup = sorted(
            ((row["passo"], row["papel_classe"]), row["gas_net"]) for row in session_rows
            if row["warmup"] and row["status"] == 1 and row["gas_net"] is not None and row["passo"] is not None
        )
        sessions.append({
            "rede": env.name,
            "sessao": sid,
            "run": run,
            "_skey": skey,
            "kind": start.get("kind"),
            "estrato": None,
            "indice": _as_int(start.get("index")),
            "estagio": start.get("stage"),
            "inicio_utc": entries[0].get("ts"),
            "fim_utc": entries[-1].get("ts"),
            "start_at": start.get("start_at"),
            "atraso_s": _as_float(start.get("start_delay_s")),
            "regras": start.get("rules"),
            "code_keccak256": start.get("code_keccak256"),
            "code_id": start.get("code_id"),
            "config_sha256": start.get("config_sha256"),
            "addendum_sha256": start.get("addendum_sha256"),
            "receipt_poll_ms": _as_float(start.get("receipt_poll_ms")),
            "endpoints": start.get("endpoints") if isinstance(start.get("endpoints"), Mapping) else {},
            "operacoes": len(session_rows),
            "cronometradas": sum(1 for row in session_rows if row["in_latency"]),
            "preflights": len(preflights),
            "preflights_recusados": sum(1 for pre in preflights if pre.get("ok") is False),
            "trocas_de_ponto": len(_all(entries, "RPC_SWITCH")),
            "testemunha_substituida": len(_all(entries, "WITNESS_SUBSTITUTED")),
            "rpc_requisicoes": rpc_total,
            "rpc_erros": rpc_errors,
            "rpc_taxa_erro": rpc_rate,
            "slots_sem_bloco": wait["missed_slots"],
            "slots_total": wait["slots"],
            "fracao_sem_bloco": wait["missed_fraction"],
            "linha_de_base_sem_bloco": baseline,
            "gaps_s": gaps,
            "maior_interrupcao_s": max_gap_s,
            "degradada": degraded,
            "motivos_degradacao": "; ".join(reasons) if reasons else None,
            "parada": "; ".join(str(s.get("source")) for s in _all(entries, "STOP")) or None,
            "fim_motivo": end.get("reason"),
            "sync_mode": end.get("sync_mode"),
            "first_wall_ns": walls[0] if walls else 0,
            "rpc_floor_ms": [float(e["ms"]) for e in _all(entries, "RPC_FLOOR") if _as_float(e.get("ms")) is not None],
            "warmup_vector": tuple(warmup) if warmup else None,
        })
    sessions.sort(key=lambda s: s["first_wall_ns"])
    return sessions


def assign_strata(sessions: list[dict[str, Any]], rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Estrato = (campos de regra, ``keccak256`` do código, vetor de gás líquido do aquecimento) (5.6).

    Percorre as sessões em ordem: estrato novo quando as regras ou o código mudam em relação à
    sessão anterior que os declarou, ou quando o vetor de gás líquido do aquecimento (por passo e
    papel) difere do da sessão anterior que tinha aquecimento. Sessão sem esses campos (implantação,
    abastecimento) herda o estrato corrente. As operações fora do estrato 1 recebem X8.
    """
    strata: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for session in sessions:
        rules, code, vector = session.get("regras"), session.get("code_keccak256"), session.get("warmup_vector")
        changed = current is None
        if current is not None:
            if rules is not None and current["rules"] is not None and rules != current["rules"]:
                changed = True
            if code is not None and current["code"] is not None and code != current["code"]:
                changed = True
            if vector is not None and current["last_vector"] is not None and vector != current["last_vector"]:
                changed = True
        if changed:
            current = {"id": len(strata) + 1, "rules": rules, "code": code, "last_vector": vector,
                       "warmup_vector": vector, "sessions": []}
            strata.append(current)
        assert current is not None
        current["rules"] = rules if rules is not None else current["rules"]
        current["code"] = code if code is not None else current["code"]
        if vector is not None:
            current["last_vector"] = vector
            current["warmup_vector"] = current["warmup_vector"] or vector
        current["sessions"].append(session["sessao"])
        session["estrato"] = current["id"]
    if rows is not None:
        stratum_of = {s.get("_skey", _session_key(None, s["sessao"])): s["estrato"] for s in sessions}
        for row in rows:
            row["estrato"] = stratum_of.get(_row_session_key(row), 1)
            if row["estrato"] != 1:
                _set_mark(row, "X8")
    return strata


# ---------------------------------------------------------------------------- estatísticas
def _quantiles_sorted(sorted_values: np.ndarray, qs: Sequence[float]) -> list[np.ndarray]:
    """Quantis (interpolação linear) de linhas já ordenadas; um vizinho infinito dá infinito."""
    n = sorted_values.shape[-1]
    out = []
    for q in qs:
        h = (n - 1) * float(q)
        lo, hi = int(math.floor(h)), int(math.ceil(h))
        frac = h - lo
        vlo, vhi = sorted_values[..., lo], sorted_values[..., hi]
        if frac == 0.0:
            out.append(np.asarray(vlo, dtype=np.float64))
            continue
        with np.errstate(invalid="ignore"):
            value = vlo + frac * (vhi - vlo)
        value = np.where(np.isinf(vhi) | np.isinf(vlo), np.inf, value)
        out.append(np.asarray(value, dtype=np.float64))
    return out


def quantile(values: Sequence[float], q: float) -> float:
    """Quantil com valores censurados à direita representados por ``inf`` (X1).

    Se o quantil cai na região censurada, devolve ``inf`` (reportado como "> 600 s").
    """
    array = np.sort(np.asarray([v for v in values if v is not None], dtype=np.float64))
    array = array[~np.isnan(array)]
    if array.size == 0:
        return float("nan")
    return float(_quantiles_sorted(array, [q])[0])


def latency_summary(values_ms: Sequence[float]) -> dict[str, Any]:
    """n, censuradas, mediana, p25, p75, p90, p95 e máximo (censuradas como ``inf``), mais a média como complemento."""
    values = [float(v) for v in values_ms if v is not None and not math.isnan(float(v))]
    censored = sum(1 for v in values if math.isinf(v))
    finite = [v for v in values if math.isfinite(v)]
    complement = describe_latency(finite, percentiles=()) if finite else {}
    out = {
        "n": len(values),
        "censored": censored,
        "median": quantile(values, 0.5),
        "p25": quantile(values, 0.25),
        "p75": quantile(values, 0.75),
        "p90": quantile(values, 0.90),
        "p95": quantile(values, 0.95),
        "max": max(values) if values else float("nan"),
        "min": min(values) if values else float("nan"),
        "mean_uncensored": complement.get("mean", float("nan")),
        "std_uncensored": complement.get("std", float("nan")),
    }
    return out


def bootstrap_quantile_ci(groups: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
                          qs: Sequence[float] = (0.5, 0.95), *, n_boot: int = 10_000, ci_level: float = 0.95,
                          seed: int = 20261215, mode: str = "stratified", chunk: int = 500) -> dict[float, tuple[float, float]]:
    """Intervalo bootstrap de percentis para os quantis ``qs`` (5.8).

    ``mode="stratified"``: reamostra com reposição dentro de cada sessão (estrato do bootstrap) e
    junta; ``mode="cluster"``: reamostra sessões inteiras (sensibilidade). Censuradas entram como
    ``inf``. Semente fixa: o mesmo dado dá o mesmo intervalo. Processa em blocos de ``chunk``
    reamostras para não pesar a memória.
    """
    if mode not in ("stratified", "cluster"):
        raise ValueError(f"modo de bootstrap desconhecido: {mode!r}")
    if isinstance(groups, Mapping):
        arrays = [np.asarray(groups[k], dtype=np.float64) for k in sorted(groups)]
    else:
        arrays = [np.asarray(g, dtype=np.float64) for g in groups]
    arrays = [a[~np.isnan(a)] for a in arrays]
    arrays = [a for a in arrays if a.size]
    if not arrays or n_boot < 1:
        return {float(q): (float("nan"), float("nan")) for q in qs}
    rng = np.random.default_rng(seed)
    stats = {float(q): [] for q in qs}
    if mode == "stratified":
        done = 0
        while done < n_boot:
            b = min(chunk, n_boot - done)
            parts = [a[rng.integers(0, a.size, size=(b, a.size))] for a in arrays]
            sample = np.sort(np.concatenate(parts, axis=1), axis=1)
            for q, value in zip(qs, _quantiles_sorted(sample, qs)):
                stats[float(q)].append(value)
            done += b
    else:
        k = len(arrays)
        for _ in range(n_boot):
            pick = rng.integers(0, k, size=k)
            sample = np.sort(np.concatenate([arrays[i] for i in pick]))
            for q, value in zip(qs, _quantiles_sorted(sample, qs)):
                stats[float(q)].append(np.atleast_1d(value))
    alpha = (1.0 - ci_level) / 2.0
    out = {}
    for q, parts in stats.items():
        dist = np.sort(np.concatenate(parts))
        lo, hi = _quantiles_sorted(dist, [alpha, 1.0 - alpha])
        out[q] = (float(lo), float(hi))
    return out


def latency_rows(rows: Sequence[Mapping[str, Any]], *, stratum: int | None = None,
                 sensitivity: str | None = None) -> list[Mapping[str, Any]]:
    """Linhas que entram em ``L_inc``; ``sensitivity`` em {None, "sem_X2", "sem_X7", "sessoes_sas"}."""
    out = []
    for row in rows:
        if not row.get("in_latency"):
            continue
        if stratum is not None and row.get("estrato") != stratum:
            continue
        if sensitivity == "sem_X2" and row.get("X2"):
            continue
        if sensitivity == "sem_X7" and row.get("X7"):
            continue
        if sensitivity == "sessoes_sas" and row.get("X3"):
            continue
        out.append(row)
    return out


def kslot_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Distribuição de ``k_slot``; fração com ``k_slot ≥ 2`` no total, por função e por faixa de gás."""
    present = [row for row in rows if row.get("k_slot") is not None]
    counts: dict[int, int] = {}
    for row in present:
        counts[int(row["k_slot"])] = counts.get(int(row["k_slot"]), 0) + 1

    def frac(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {"n": len(items), "ge2": sum(1 for r in items if r["k_slot"] >= 2),
                "fraction_ge2": (sum(1 for r in items if r["k_slot"] >= 2) / len(items)) if items else None}

    by_function: dict[str, Any] = {}
    for function in sorted({str(r.get("funcao")) for r in present}):
        by_function[function] = frac([r for r in present if str(r.get("funcao")) == function])
    by_band: dict[str, Any] = {}
    lower = 0.0
    for label, upper in GAS_BANDS:
        by_band[label] = frac([r for r in present if r.get("gas_used") is not None and lower < r["gas_used"] <= upper])
        lower = upper
    return {"counts": dict(sorted(counts.items())), **frac(present), "by_function": by_function, "by_gas_band": by_band}


def finality_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``L_fin``: mínimo, mediana e máximo; N efetivo = número de épocas (valores distintos de ``finalized_number``)."""
    values = [float(r["fin_ms"]) for r in rows if r.get("fin_ms") is not None]
    epochs = {r["finalized_number"] for r in rows if r.get("fin_ms") is not None and r.get("finalized_number") is not None}
    if not values:
        return {"n": 0, "epochs": 0, "min_ms": None, "median_ms": None, "max_ms": None}
    return {"n": len(values), "epochs": len(epochs), "min_ms": min(values), "median_ms": float(np.median(values)),
            "max_ms": max(values)}


def decisions_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Decisões do contrato: "k de k" conformes por passo, por variante e nas sondas negativas (5.8).

    Decisão indeterminada (``decisao_indeterminada``: recibo com ``status 1`` sem ``decision`` e
    sem ``VerificationLogged`` legível no bruto) não entra em ``k`` nem em ``n``: é contada à
    parte em ``u`` do passo ou da variante e em ``indeterminate``; com alguma, ``all_conform`` só é
    ``True`` se não houver não conforme, e vira ``None`` (não dá para afirmar todas conformes).
    """
    by_step: dict[int, dict[str, int]] = {}
    by_variant: dict[str, dict[str, int]] = {}
    probes: dict[str, dict[str, int]] = {}
    for row in rows:
        if row.get("decisao_indeterminada"):
            if row.get("expect_revert"):
                continue
            if row.get("variante"):
                bucket = by_variant.setdefault(str(row["variante"]) + "/" + str(row.get("papel_classe")), {"k": 0, "n": 0})
            elif row.get("passo") is not None and row.get("funcao") in CONTRACT_FUNCTIONS and not row.get("X4"):
                bucket = by_step.setdefault(int(row["passo"]), {"k": 0, "n": 0})
            else:
                continue
            bucket["u"] = bucket.get("u", 0) + 1
            continue
        if row.get("conforme") is None:
            continue
        if row.get("expect_revert"):
            bucket = probes.setdefault(str(row["expect_revert"]), {"k": 0, "n": 0})
        elif row.get("variante"):
            bucket = by_variant.setdefault(str(row["variante"]) + "/" + str(row.get("papel_classe")), {"k": 0, "n": 0})
        elif row.get("passo") is not None and row.get("funcao") in CONTRACT_FUNCTIONS:
            if row.get("X4"):
                continue  # erro do experimento (X4): fora da contagem de decisões, contado em T7
            bucket = by_step.setdefault(int(row["passo"]), {"k": 0, "n": 0})
        else:
            continue
        bucket["n"] += 1
        bucket["k"] += 1 if row["conforme"] else 0
    total_n = sum(b["n"] for b in by_step.values())
    total_k = sum(b["k"] for b in by_step.values())
    total_u = sum(b.get("u", 0) for b in by_step.values())
    all_conform: bool | None = total_n > 0 and total_k == total_n
    if total_u and total_k == total_n:
        all_conform = None
    return {"by_step": dict(sorted(by_step.items())), "by_variant": by_variant, "probes": probes,
            "k": total_k, "n": total_n, "indeterminate": total_u, "all_conform": all_conform}


# ---------------------------------------------------------------------------- gás e H1
GasKey = tuple[str, Any, str]   # ("passo" | "variante" | "implantacao", passo ou variante, papel)


def gas_groups(rows: Sequence[Mapping[str, Any]], *, stratum: int | None = None) -> dict[GasKey, list[int]]:
    """Gás líquido por (passo ou variante, papel do remetente), só das transações que entram no gás.

    Fora: sem recibo, ``status 0``, X4, sondas negativas, transferências e linhas sem gás líquido.
    Entram aquecimento (X5), X7 e X9 (5.7). A implantação e os ``setOperator`` dela ficam com a
    chave ``implantacao``, só informativa.
    """
    groups: dict[GasKey, list[int]] = {}
    for row in rows:
        if stratum is not None and row.get("estrato") != stratum:
            continue
        if row.get("status") != 1 or row.get("X4") or row.get("expect_revert") or row.get("gas_net") is None:
            continue
        role = row.get("papel_classe") or MISSING
        if row.get("variante"):
            key: GasKey = ("variante", str(row["variante"]), role)
        elif row.get("passo") is not None and row.get("funcao") in CONTRACT_FUNCTIONS:
            key = ("passo", int(row["passo"]), role)
        elif row.get("operacao") == "deploy" or (row.get("funcao") == "setOperator" and not row.get("variante")):
            key = ("implantacao", "deploy" if row.get("operacao") == "deploy" else "setOperator", role)
        else:
            continue
        groups.setdefault(key, []).append(int(row["gas_net"]))
    return groups


def gas_summary(values: Sequence[int]) -> dict[str, Any]:
    """n, mínimo, máximo e número de valores distintos do gás líquido."""
    if not values:
        return {"n": 0, "min": None, "max": None, "distinct": 0, "values": []}
    distinct = sorted(set(int(v) for v in values))
    return {"n": len(values), "min": distinct[0], "max": distinct[-1], "distinct": len(distinct), "values": distinct}


def required_variant_keys() -> list[GasKey]:
    """Os 15 pares (variante, papel) exigidos por H1."""
    return [("variante", name, role) for name, _function, role in GAS_VARIANTS]


def h1_test(target: Mapping[GasKey, Sequence[int]], reference: Mapping[GasKey, Sequence[int]], *,
            require_variants: bool = True) -> dict[str, Any]:
    """H1: para cada par (passo ou variante, papel), o conjunto de gás líquido é idêntico nos dois ambientes.

    Pares comparados: os de passo e de variante presentes em qualquer dos lados, mais (com
    ``require_variants``) os 15 de variante. Sem ``require_variants`` (braços locais que não rodam
    o bloco de variantes, por desenho), os pares de variante que o alvo não tem ficam fora; os de
    passo continuam exigidos dos dois lados. ``verdict`` é ``False`` se algum par presente nos dois
    lados difere; ``None`` (indeterminado) se nenhum difere mas falta algum par em um dos lados;
    ``True`` só com todos os pares presentes e iguais. Igualdade exata: nenhuma tolerância.
    """
    keys = {k for k in list(target) + list(reference) if k[0] in ("passo", "variante")}
    if require_variants:
        keys |= set(required_variant_keys())
    else:
        keys = {k for k in keys if k[0] != "variante" or target.get(k)}

    def order(key: GasKey) -> tuple:
        if key[0] == "passo":
            return (0, int(key[1]), str(key[2]), 0)
        variant_index = next((i for i, v in enumerate(GAS_VARIANTS) if v[0] == key[1] and v[2] == key[2]), 99)
        return (1, variant_index, str(key[1]), str(key[2]))

    pairs = []
    for key in sorted(keys, key=order):
        t, r = gas_summary(target.get(key, [])), gas_summary(reference.get(key, []))
        if t["n"] and r["n"]:
            equal: bool | None = t["values"] == r["values"]
        else:
            equal = None
        pairs.append({"kind": key[0], "key": key[1], "role": key[2], "target": t, "reference": r, "equal": equal,
                      "difference": (t["values"][0] - r["values"][0]) if equal is False and t["distinct"] == r["distinct"] == 1 else None})
    n_diff = sum(1 for p in pairs if p["equal"] is False)
    n_missing = sum(1 for p in pairs if p["equal"] is None)
    verdict: bool | None
    if n_diff:
        verdict = False
    elif n_missing or not pairs:
        verdict = None
    else:
        verdict = True
    return {"verdict": verdict, "pairs": pairs, "n_pairs": len(pairs), "n_equal": sum(1 for p in pairs if p["equal"]),
            "n_different": n_diff, "n_missing": n_missing, "variants_required": bool(require_variants),
            "note": None if require_variants else H1_NO_VARIANTS_NOTE}


def _gas_json_calldata(scenario: str, sender: str, sample: int, holder: str) -> str:
    """Calldata de uma amostra de ``gas.json`` pela receita ``idRecipe`` (``blockchain/scripts/gas-report.ts``)."""
    user = keccak(text=f"gas:{scenario}:{sender}:user:{sample}")

    def template(k: int) -> bytes:
        return keccak(text=f"gas:{scenario}:{sender}:template:{sample}:{k}")

    register = "registerTemplate(bytes32,bytes32,address)"
    log_v = "logVerification(bytes32,bytes32,bool)"
    if scenario == "registerTemplate":
        return _calldata(register, user, template(0), _ZERO_ADDRESS)
    if scenario == "registerTemplate_with_holder":
        return _calldata(register, user, template(0), holder)
    if scenario in ("logVerification_accepted", "logVerification_rejected_revoked",
                    "logVerification_rejected_unregistered"):
        return _calldata(log_v, user, template(0), True)
    if scenario == "logVerification_rejected_no_match":
        return _calldata(log_v, user, template(0), False)
    if scenario == "logVerification_rejected_hash_mismatch":
        return _calldata(log_v, user, template(1), True)
    if scenario in ("revokeTemplate", "revokeTemplate_by_holder"):
        return _calldata("revokeTemplate(bytes32)", user)
    if scenario in ("reissueTemplate_from_active", "reissueTemplate_from_revoked"):
        return _calldata("reissueTemplate(bytes32,bytes32)", user, template(1))
    if scenario in ("setOperator_authorize", "setOperator_deauthorize"):
        account = _HARDHAT_ACCOUNTS[2 + sample % (len(_HARDHAT_ACCOUNTS) - 2)]
        return _calldata("setOperator(address,bool)", account, scenario == "setOperator_authorize")
    raise ReportError(f"gas.json: cenário sem receita de calldata: {scenario!r}")


def gas_json_net(report: Mapping[str, Any]) -> dict[GasKey, dict[str, Any]]:
    """Gás líquido de cada cenário de ``gas.json``, recalculando o calldata de cada amostra (5.9).

    O arquivo traz só ``gasUsed`` por amostra; o calldata vem de ``idRecipe``
    (``keccak256(utf8("gas:<cenário>:<remetente>:user:<i>"))`` e o hash do template com ``:<k>``).
    O gás líquido tem de ser constante por cenário (``constant``).
    """
    if not str(report.get("schema", "")).startswith("irisauth-gas-report/"):
        raise ReportError("gas.json: esquema desconhecido")
    holder = str((report.get("accounts") or {}).get("holder") or _HARDHAT_ACCOUNTS[5])
    blocks = (("operations", "operator"), ("operationsSentByOwner", "owner"), ("administration", "owner"))
    out: dict[GasKey, dict[str, Any]] = {}
    for block, sender in blocks:
        for scenario, entry in (report.get(block) or {}).items():
            samples = [int(s) for s in entry.get("samples") or []]
            role = "holder" if entry.get("measuredSender") == "holder" else sender
            recipe_sender = "operator" if block == "administration" else sender
            nets = []
            for i, used in enumerate(samples):
                cost = calldata_cost(_gas_json_calldata(scenario, recipe_sender, i, holder))[2]
                nets.append(used - cost)
            summary = gas_summary(nets)
            out[("variante", scenario, role)] = {
                "block": block, "scenario": scenario, "role": role, "n": len(samples),
                "gas_used_min": min(samples) if samples else None, "gas_used_max": max(samples) if samples else None,
                "net": summary["values"], "constant": summary["distinct"] == 1,
            }
    return out


def cross_check_gas_json(report: Mapping[str, Any], reference: Mapping[GasKey, Sequence[int]] | None = None) -> dict[str, Any]:
    """Conferência cruzada do total: gás líquido de ``gas.json`` constante por cenário e igual ao de ``local-auto``."""
    computed = gas_json_net(report)
    rows = []
    for key, item in computed.items():
        local = gas_summary(list((reference or {}).get(key, [])))
        equal = (item["net"] == local["values"]) if local["n"] and item["net"] else None
        rows.append({**item, "reference": local, "equal": equal})
    all_constant = all(r["constant"] for r in rows) if rows else False
    compared = [r for r in rows if r["equal"] is not None]
    return {
        "rows": rows,
        "all_constant": all_constant,
        "n_compared": len(compared),
        "n_equal": sum(1 for r in compared if r["equal"]),
        "agrees": (all_constant and bool(compared) and all(r["equal"] for r in compared)) if compared else None,
        "deployment_gas_used": (report.get("deployment") or {}).get("gasUsed"),
        "bytecode_keccak256": (report.get("bytecode") or {}).get("deployedKeccak256"),
        "hardfork": (report.get("network") or {}).get("hardfork"),
    }


# ---------------------------------------------------------------------------- identidade do código
def code_identity(envs: Sequence[Environment], *, pinned_dir: Path | None = None,
                  extra: Mapping[str, str | None] | None = None) -> dict[str, Any]:
    """``keccak256`` (mascarado) do código do contrato em cada origem; divergência é erro (3.4).

    Origens: cada ``implantacao.json`` do ambiente (``runtimeCodeKeccak256``; nos braços locais, um
    por rodada), ``code_keccak256``
    das linhas ``SESSION_START``, o artefato fixado (``pinned/*.json``) e ``extra`` (por exemplo, o
    hash gravado pelo E2 local, quando comparável).
    """
    sources: dict[str, str] = {}
    for env in envs:
        deployments = env.deployments or ({"": env.deployment} if env.deployment else {})
        for run, deployment in sorted(deployments.items()):
            value = (deployment or {}).get("runtimeCodeKeccak256")
            if isinstance(value, str) and value:
                sources[f"{env.name}: implantação" + (f" ({run})" if run else "")] = value.lower()
        seen = {str(e.get("code_keccak256")).lower() for e in env.entries
                if e.get("event") == "SESSION_START" and e.get("code_keccak256")}
        for index, value in enumerate(sorted(seen)):
            sources[f"{env.name}: sessões" + (f" ({index + 1})" if len(seen) > 1 else "")] = value
    if pinned_dir is not None and Path(pinned_dir).is_dir():
        for path in sorted(Path(pinned_dir).glob("IrisRegistry-*.json")):
            try:
                value = json.loads(path.read_text(encoding="utf-8")).get("runtimeCodeKeccak256")
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(value, str) and value:
                sources[f"artefato fixado ({path.name})"] = value.lower()
    for name, value in (extra or {}).items():
        if value:
            sources[name] = str(value).lower()
    distinct = sorted(set(sources.values()))
    return {"sources": sources, "distinct": distinct, "divergent": len(distinct) > 1}


# ---------------------------------------------------------------------------- análise de um ambiente
def _session_groups(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(str(row.get("sessao")), []).append(float(row["latency_ms"]))
    return groups


def _latency_block(rows: Sequence[Mapping[str, Any]], analysis: Analysis, *, with_ci: bool = True,
                   cluster: bool = False) -> dict[str, Any]:
    values = [float(r["latency_ms"]) for r in rows]
    out = latency_summary(values)
    if with_ci and values:
        groups = _session_groups(rows)
        ci = bootstrap_quantile_ci(groups, (0.5, 0.95), n_boot=analysis.n_boot, ci_level=analysis.ci_level,
                                   seed=analysis.bootstrap_seed, mode="stratified")
        out["ci_median"], out["ci_p95"] = ci[0.5], ci[0.95]
        if cluster and len(groups) > 1:
            ci_c = bootstrap_quantile_ci(groups, (0.5, 0.95), n_boot=analysis.n_boot, ci_level=analysis.ci_level,
                                         seed=analysis.bootstrap_seed, mode="cluster")
            out["ci_median_sessions"], out["ci_p95_sessions"] = ci_c[0.5], ci_c[0.95]
    chain = [float(r["chain_delta_ms"]) for r in rows if r.get("chain_delta_ms") is not None]
    out["chain_delta"] = latency_summary(chain) if chain else None
    return out


def analyze_environment(env: Environment, *, exclusions: Exclusions, analysis: Analysis,
                        slot_seconds: float = SLOT_SECONDS) -> dict[str, Any]:
    """Linhas, sessões, estratos e todas as estatísticas de um ambiente.

    Braços locais: fase na grade do minerador (``LOCAL_BLOCK_INTERVAL_S`` na falta de
    ``block_time_ms`` no ``SESSION_START``; sem intervalo, sem fase). As sessões de operação entram
    só na atribuição de estrato e na contabilidade (``operation_sessions``), não em ``sessions``.
    """
    local = env.kind == "local"
    rows = build_operations(env.entries, environment=env.name, raw_txs=env.raw_txs, exclusions=exclusions,
                            slot_seconds=slot_seconds, phase_grid="local" if local else "slot",
                            block_interval_s=LOCAL_BLOCK_INTERVAL_S.get(env.name) if local else None,
                            raw_receipts=env.raw_receipts, registry_address=(env.deployment or {}).get("address"))
    all_sessions = summarize_sessions(env, rows, exclusions=exclusions, slot_seconds=slot_seconds,
                                      include_operations=True)
    strata = assign_strata(all_sessions, rows)
    sessions = [s for s in all_sessions if not is_operation_session(s)]
    operation_sessions = [s for s in all_sessions if is_operation_session(s)]
    stats: dict[int, dict[str, Any]] = {}
    for stratum in strata:
        sid = stratum["id"]
        selected = latency_rows(rows, stratum=sid)
        functions = sorted({str(r.get("funcao")) for r in selected})
        stratum_sessions = [s for s in sessions if s["estrato"] == sid]
        gaps = [g for s in stratum_sessions for g in s["gaps_s"]]
        floor = [m for s in stratum_sessions for m in s["rpc_floor_ms"]]
        stats[sid] = {
            "latency": _latency_block(selected, analysis, cluster=True),
            "by_function": {f: _latency_block([r for r in selected if str(r.get("funcao")) == f], analysis,
                                              with_ci=False) for f in functions},
            "sensitivity": {name: latency_summary([float(r["latency_ms"]) for r in latency_rows(rows, stratum=sid, sensitivity=name)])
                            for name in ("sem_X2", "sem_X7", "sessoes_sas")},
            "kslot": kslot_summary(selected),
            "finality": finality_summary([r for r in rows if r.get("estrato") == sid and r.get("timed") and not r.get("warmup")]),
            "arrival": arrival_wait(gaps, slot_seconds=slot_seconds),
            "d_obs": latency_summary([float(r["d_obs_ms"]) for r in selected if r.get("d_obs_ms") is not None]),
            "sub": latency_summary([float(r["sub_ms"]) for r in selected if r.get("sub_ms") is not None]),
            "sign": latency_summary([float(r["sign_ms"]) for r in selected if r.get("sign_ms") is not None]),
            "rpc_floor": latency_summary(floor),
            "decisions": decisions_summary([r for r in rows if r.get("estrato") == sid]),
            "gas": gas_groups(rows, stratum=sid),
            "sessions": [s["sessao"] for s in stratum_sessions],
        }
    reads = []
    for entry in env.entries:
        if entry.get("event") == "READ":
            reads.append({"rede": env.name, "sessao": session_label(_run_of(entry), entry.get("session")),
                          "op_id": entry.get("op_id"),
                          "funcao": entry.get("function"), "usuario": entry.get("user"),
                          "block_number": entry.get("block_number"), "ms": entry.get("ms")})
    rpc_events = []
    for entry in env.entries:
        event = entry.get("event")
        if event in ("RPC_SWITCH", "WITNESS_SUBSTITUTED", "RPC_FLOOR", "SEND_ERROR", "REBROADCAST"):
            rpc_events.append({
                "rede": env.name, "sessao": session_label(_run_of(entry), entry.get("session")),
                "ts": entry.get("ts"), "evento": event,
                "op_id": entry.get("op_id"), "papel": entry.get("role"), "de": entry.get("from_endpoint") or entry.get("failed"),
                "para": entry.get("to_endpoint") or entry.get("substitute"), "endpoint": entry.get("endpoint"),
                "motivo": entry.get("reason"), "erro": entry.get("error"), "ms": entry.get("ms"),
            })
    anomalies = [{"sessao": session_label(_run_of(e), e.get("session")), "op_id": e.get("op_id"), "kind": e.get("kind")}
                 for e in env.entries if e.get("event") == "ANOMALY"]
    clock = {name: sum(1 for r in rows if r.get("has_receipt") and r.get("clock_correction") == name)
             for name in ("recibo", "clock", "nenhuma")}
    return {"env": env, "rows": rows, "sessions": sessions, "operation_sessions": operation_sessions,
            "strata": strata, "stats": stats, "reads": reads,
            "rpc_events": rpc_events, "anomalies": anomalies, "bursts": bursts_summary(rows),
            "accounting": accounting(rows, sessions, env.entries, operation_sessions=operation_sessions),
            "timing": {"convention": TIMING_CONVENTION, "receipts_by_correction": clock,
                       "phase_grid": ("grade do minerador por intervalo"
                                      if any(r.get("phase_s") is not None for r in rows) else "sem fase (automine)")
                       if local else "slot de 12 s"}}


def bursts_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rajadas (degrau 3): transações por bloco e blocos até escoar, caso a caso."""
    out = []
    for burst in sorted({str(r["burst"]) for r in rows if r.get("burst")}):
        members = [r for r in rows if str(r.get("burst")) == burst]
        blocks = sorted(r["block_number"] for r in members if r.get("block_number") is not None)
        per_block: dict[int, int] = {}
        for number in blocks:
            per_block[number] = per_block.get(number, 0) + 1
        out.append({
            "rede": members[0]["rede"], "rajada": burst, "transacoes": len(members), "incluidas": len(blocks),
            "blocos": len(per_block), "primeiro_bloco": blocks[0] if blocks else None,
            "ultimo_bloco": blocks[-1] if blocks else None,
            "blocos_ate_escoar": (blocks[-1] - blocks[0] + 1) if blocks else None,
            "max_por_bloco": max(per_block.values()) if per_block else None,
            "por_bloco": {str(k): v for k, v in sorted(per_block.items())},
        })
    return out


def accounting(rows: Sequence[Mapping[str, Any]], sessions: Sequence[Mapping[str, Any]],
               entries: Sequence[Mapping[str, Any]], *,
               operation_sessions: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Contabilidade: transações, gás, ETH de teste pago, exclusões por código, pré-voos recusados, trocas de ponto.

    ``sessions`` são as de medida (contam em ``sessions`` e ``degraded_sessions``); pré-voos e trocas
    de ponto somam também as de operação (``operation_sessions``), que são só contabilidade.
    """
    with_receipt = [r for r in rows if r.get("has_receipt")]
    every = [*sessions, *operation_sessions]
    fees = sum(int(r["fee_wei"]) for r in with_receipt if r.get("fee_wei") is not None)
    return {
        "signed": len(rows),
        "with_receipt": len(with_receipt),
        "reverted": sum(1 for r in with_receipt if r.get("status") == 0),
        "gas_used": sum(int(r["gas_used"]) for r in with_receipt if r.get("gas_used") is not None),
        "fees_wei": fees,
        "fees_eth": fees / WEI_PER_ETH,
        "by_mark": {mark: sum(1 for r in rows if r.get(mark)) for mark in MARKS},
        "preflights": sum(int(s["preflights"]) for s in every),
        "preflights_refused": sum(int(s["preflights_recusados"]) for s in every),
        "rpc_switches": sum(int(s["trocas_de_ponto"]) for s in every),
        "witness_substituted": sum(int(s["testemunha_substituida"]) for s in every),
        "burned": sum(1 for r in rows if r.get("burned")),
        "replaced": sum(1 for r in rows if r.get("replaced")),
        "dry_runs": sum(1 for e in entries if e.get("event") == "DRY_RUN"),
        "sessions": len(sessions),
        "operation_sessions": len(operation_sessions),
        "degraded_sessions": sum(1 for s in sessions if s["degradada"]),
        "indeterminate_decisions": sum(1 for r in rows if r.get("decisao_indeterminada")),
    }


# ---------------------------------------------------------------------------- tabelas
def _write_table(directory: Path, name: str, headers: Sequence[str], rows: Sequence[Sequence[Any]], caption: str,
                 notes: Sequence[str] = (), align: str | None = None) -> dict[str, Any]:
    md = markdown_table(headers, rows, caption, notes)
    tex = latex_table(headers, rows, caption, f"tab:testnet-{name.replace('_', '-')}", notes, align)
    write_text(directory / f"{name}.md", md)
    write_text(directory / f"{name}.tex", tex)
    return {"name": name, "caption": caption, "markdown": directory / f"{name}.md", "latex": directory / f"{name}.tex",
            "text": md}


def _values_text(summary: Mapping[str, Any]) -> str:
    if not summary or not summary.get("n"):
        return MISSING
    values = summary["values"]
    if len(values) == 1:
        return fmt_int(values[0])
    return f"{fmt_int(values[0])} a {fmt_int(values[-1])} ({len(values)} valores)"


def _key_label(kind: str, key: Any, role: str) -> str:
    if kind == "passo":
        return f"passo {key} ({_STEP_NAMES.get(int(key), '?')}), {role}"
    if kind == "variante":
        return f"{key}, {role}"
    return f"{key} (implantação), {role}"


def _env_title(name: str) -> str:
    if name == "sepolia":
        return f"Sepolia ({SEPOLIA_LABEL})"
    if name == "hoodi":
        return "Hoodi (Osaka)"
    if name.startswith("local-"):
        return f"{name} (Osaka local)"
    return name


def _block_range(rows: Sequence[Mapping[str, Any]], *, chains: int = 1) -> str:
    """Menor e maior bloco; com ``chains > 1`` (braço local, um nó novo por rodada), diz quantas cadeias."""
    blocks = [r["block_number"] for r in rows if r.get("block_number") is not None]
    if not blocks:
        return MISSING
    text = f"{fmt_int(min(blocks))} a {fmt_int(max(blocks))}"
    return f"{text} ({chains} cadeias, uma por rodada)" if chains > 1 else text


def _local_chains(env: Environment) -> int:
    """Número de cadeias de um braço local: cada rodada com recibo roda num nó novo (1 nas redes públicas)."""
    if env.kind != "local":
        return 1
    runs = {_run_of(e) for e in env.entries if e.get("event") == "RECEIPT"}
    return max(1, len(runs))


def _deployment_cell(env: Environment, key: str, width: int | None = None) -> str:
    """Valor de ``key`` nos registros de implantação do ambiente (todos os distintos, separados por vírgula)."""
    deployments = env.deployments or ({"": env.deployment} if env.deployment else {})
    values = sorted({str(d.get(key)) for d in deployments.values() if d and d.get(key)})
    if not values:
        return MISSING
    return ", ".join(v[:width] if width else v for v in values)


def _date_range(sessions: Sequence[Mapping[str, Any]]) -> str:
    days = sorted({str(s.get("inicio_utc"))[:10] for s in sessions if s.get("inicio_utc")})
    if not days:
        return MISSING
    return days[0] if len(days) == 1 else f"{days[0]} a {days[-1]}"


def build_tables(results: Mapping[str, dict[str, Any]], *, out_dir: Path, h1: Mapping[str, Any],
                 gas_check: Mapping[str, Any] | None, identity: Mapping[str, Any], exclusions: Exclusions,
                 analysis: Analysis, root: Path, cost_scenarios: Sequence[Mapping[str, Any]] | None = None,
                 manifest_sha256: str | None = None) -> list[dict[str, Any]]:
    """T1 a T9 (5.12) em Markdown e LaTeX; T8 só com cenários de custo dados explicitamente."""
    tables: list[dict[str, Any]] = []
    names = [n for n in results if results[n]["env"].has_data]
    censor = exclusions.X1_censor_s

    # T1: condições
    rows_t1 = []
    for name in names:
        res = results[name]
        env = res["env"]
        sessions = [s for s in res["sessions"] if s.get("regras") or s.get("indice") is not None]
        hosts = sorted({h for s in res["sessions"] for h in (s.get("endpoints") or {}).values() if isinstance(h, str)}
                       | {str(r["endpoint_host"]) for r in res["rows"] if r.get("endpoint_host")})
        rules = sorted({str(s["regras"]) for s in res["sessions"] if s.get("regras")})
        code_ids = sorted({str(s["code_id"]) for s in res["sessions"] if s.get("code_id")})
        configs = sorted({str(s["config_sha256"])[:12] for s in res["sessions"] if s.get("config_sha256")})
        rows_t1.append([
            name, env.chain_id if env.chain_id is not None else MISSING, ", ".join(rules) or MISSING,
            len(sessions), _date_range(res["sessions"]), _block_range(res["rows"], chains=_local_chains(env)),
            ", ".join(hosts) or MISSING, _deployment_cell(env, "address"),
            _deployment_cell(env, "runtimeCodeKeccak256", 18),
            ", ".join(code_ids) or MISSING, ", ".join(configs) or MISSING, len(res["strata"]),
        ])
    notes_t1 = [f"Protocolo: hash da configuração congelada (12 primeiros dígitos); manifesto: {manifest_sha256[:16] if manifest_sha256 else MISSING}."]
    if identity.get("divergent"):
        notes_t1.append("ERRO: o keccak256 do código diverge entre as origens: " + "; ".join(
            f"{k} = {v[:18]}" for k, v in identity["sources"].items()))
    elif identity.get("distinct"):
        notes_t1.append(f"keccak256 do código igual em {len(identity['sources'])} origem(ns): {identity['distinct'][0]}.")
    tables.append(_write_table(out_dir, "t1_condicoes", [
        "Ambiente", "Chain ID", "Regras", "Sessões", "Datas (UTC)", "Blocos", "Pontos (host)", "Contrato",
        "keccak256 do código", "Código (IRISAUTH_CODE_ID)", "Protocolo", "Estratos"], rows_t1,
        "T1. Condições de cada ambiente", notes_t1))

    # T2: gás líquido por (passo ou variante, papel)
    columns = [n for n in (REFERENCE_ARM, "local-12s", "local-auto-unlocked", "local-1s", "hoodi", "sepolia") if n in names]
    columns += [n for n in names if n not in columns]
    keys: set[GasKey] = set(required_variant_keys())
    for name in columns:
        keys |= set(results[name]["stats"].get(1, {}).get("gas", {}))

    def key_order(key: GasKey) -> tuple:
        if key[0] == "passo":
            return (0, int(key[1]), str(key[2]), 0)
        if key[0] == "variante":
            idx = next((i for i, v in enumerate(GAS_VARIANTS) if v[0] == key[1] and v[2] == key[2]), 99)
            return (1, idx, str(key[1]), str(key[2]))
        return (2, 0, str(key[1]), str(key[2]))

    h1_main = h1.get(PRIMARY_NETWORK)
    h1_pairs = {(p["kind"], p["key"], p["role"]): p for p in (h1_main or {}).get("pairs", [])}
    rows_t2 = []
    for key in sorted(keys, key=key_order):
        cells = [_key_label(*key)]
        values = {}
        for name in columns:
            summary = gas_summary(results[name]["stats"].get(1, {}).get("gas", {}).get(key, []))
            values[name] = summary
            cells.append(_values_text(summary))
        ratio = MISSING
        sep, base = values.get("sepolia"), values.get("hoodi") or values.get(REFERENCE_ARM)
        if sep and base and sep["distinct"] == 1 and base["distinct"] == 1 and base["values"][0]:
            ratio = fmt_num(sep["values"][0] / base["values"][0], 3)
        pair = h1_pairs.get(key)
        cells += [ratio, MISSING if key[0] == "implantacao" or pair is None else fmt_bool(pair["equal"])]
        rows_t2.append(cells)
    notes_t2 = ["Gás líquido de calldata: gasUsed − (4·z + 16·nz), por (passo ou variante, papel do remetente); estrato 1 de cada ambiente.",
                "H1: igualdade exata do conjunto de valores na Hoodi e no controle local-auto, mesmo artefato; sem tolerância."]
    if h1_main is not None:
        notes_t2.append(f"Resultado de H1 (Hoodi contra local-auto): {_h1_text(h1_main['verdict'])} "
                        f"({h1_main['n_equal']} de {h1_main['n_pairs']} pares iguais, {h1_main['n_different']} diferentes, "
                        f"{h1_main['n_missing']} sem dados).")
    for name, item in h1.items():
        if name == PRIMARY_NETWORK or item.get("note") is None:
            continue
        notes_t2.append(f"H1 de {name} contra local-auto: {_h1_text(item['verdict'])}, {item['note']} "
                        f"({item['n_equal']} de {item['n_pairs']} pares iguais, {item['n_different']} diferentes, "
                        f"{item['n_missing']} sem dados).")
    if "sepolia" in names:
        sep_rows = results["sepolia"]["rows"]
        notes_t2.append(f"Sepolia: {SEPOLIA_LABEL}; datas {_date_range(results['sepolia']['sessions'])}, "
                        f"blocos {_block_range(sep_rows)}. As metas de gás do E2 não se aplicam a ela.")
    tables.append(_write_table(out_dir, "t2_gas", ["Passo ou variante, papel", *[_env_title(n) for n in columns],
                                                   "Razão Sepolia", "H1 igual"], rows_t2,
                               "T2. Gás líquido por passo ou variante e papel", notes_t2))

    # T2b: conferência cruzada com gas.json
    if gas_check is not None:
        rows_t2b = []
        for item in gas_check["rows"]:
            rows_t2b.append([f"{item['scenario']}, {item['role']}", item["n"],
                             f"{fmt_int(item['gas_used_min'])} a {fmt_int(item['gas_used_max'])}",
                             ", ".join(fmt_int(v) for v in item["net"]) or MISSING, fmt_bool(item["constant"]),
                             _values_text(item["reference"]), fmt_bool(item["equal"])])
        tables.append(_write_table(out_dir, "t2b_gas_json", [
            "Cenário de gas.json, papel", "Amostras", "gasUsed (mín. a máx.)", "Gás líquido recalculado",
            "Constante", "local-auto", "Igual"], rows_t2b,
            "T2b. Conferência cruzada do gás total com blockchain/reports/gas.json",
            ["Calldata de cada amostra recalculado pela receita idRecipe do próprio arquivo; em setOperator, que o idRecipe não cobre, "
             "o endereço vem das contas padrão do Hardhat (signers[2 + i mod 18] de gas-report.ts). O gás líquido tem de ser constante por cenário.",
             f"Implantação em gas.json: {fmt_int(gas_check.get('deployment_gas_used'))} de gás (não comparável sem o código de criação)."]))

    # T3: L_inc por ambiente
    rows_t3 = []
    for name in names:
        res = results[name]
        for sid, st in sorted(res["stats"].items()):
            lat = st["latency"]
            if not lat["n"]:
                continue
            poll = sorted({s["receipt_poll_ms"] for s in res["sessions"] if s.get("receipt_poll_ms") is not None})
            resolution = (fmt_num(poll[0], 0) + " ms") if (res["env"].kind == "local" and poll) else (
                PUBLIC_RESOLUTION if res["env"].kind == "publica" else MISSING)
            rows_t3.append([
                f"{name} (estrato {sid})", lat["n"], lat["censored"],
                _with_ci(lat["median"], lat.get("ci_median"), censor), f"{fmt_seconds(lat['p25'], censor_s=censor)} a {fmt_seconds(lat['p75'], censor_s=censor)}",
                fmt_seconds(lat["p90"], censor_s=censor), _with_ci(lat["p95"], lat.get("ci_p95"), censor),
                fmt_seconds(lat["max"], censor_s=censor),
                fmt_num((lat["median"] / 1000.0) / SLOT_SECONDS, 3) if math.isfinite(lat["median"]) else MISSING,
                resolution,
            ])
    tables.append(_write_table(out_dir, "t3_linc", [
        "Ambiente", "n", "Censuradas", "Mediana (s) [IC]", "p25 a p75 (s)", "p90 (s)", "p95 (s) [IC]", "Máximo (s)",
        "Mediana / T", "Resolução"], rows_t3,
        "T3. L_inc (envio até a primeira observação do recibo) por ambiente",
        [f"IC de {fmt_num(analysis.ci_level * 100, 0)}% por bootstrap de percentis, {fmt_int(analysis.n_boot)} reamostragens, "
         "estratificado por sessão, semente fixa; valem para as janelas observadas.",
         f"Censuradas (X1): sem recibo em {fmt_num(censor, 0)} s, entram como maiores que esse valor. "
         "p95 e máximo em laço fechado, com a rede sã pelos critérios prévios. T = 12 s."]))

    # T4: decomposição
    rows_t4 = []
    for name in names:
        for sid, st in sorted(results[name]["stats"].items()):
            if not st["latency"]["n"]:
                continue
            ks, arrival = st["kslot"], st["arrival"]
            chain = st["latency"].get("chain_delta") or {}
            rows_t4.append([
                f"{name} (estrato {sid})", fmt_pct(ks.get("fraction_ge2")),
                MISSING if arrival.get("missed_fraction") is None else fmt_pct(arrival["missed_fraction"]),
                fmt_seconds(chain.get("median")), fmt_seconds(st["d_obs"]["median"]), fmt_num(st["sub"]["median"], 0),
                fmt_num(st["rpc_floor"]["median"], 0), fmt_num(st["sign"]["median"], 1),
                MISSING if arrival.get("mean_s") is None else f"{fmt_num(arrival['mean_s'])} / {fmt_num(arrival['median_s'])}",
            ])
    tables.append(_write_table(out_dir, "t4_decomposicao", [
        "Ambiente", "k_slot ≥ 2 (%)", "Slots sem bloco (%)", "Δ_cadeia mediana (s)", "d_obs mediana (s)",
        "L_sub mediana (ms)", "Piso do RPC mediana (ms)", "L_sign mediana (ms)", "Chegada aleatória: média / mediana (s)"],
        rows_t4, "T4. Decomposição da espera", ["Δ_cadeia pode ser negativo e não é truncado."]))

    # T5: finalização
    rows_t5 = []
    for name in names:
        for sid, st in sorted(results[name]["stats"].items()):
            fin = st["finality"]
            if not fin["n"]:
                continue
            rows_t5.append([f"{name} (estrato {sid})", fin["n"], fin["epochs"], fmt_seconds(fin["min_ms"], digits=0),
                            fmt_seconds(fin["median_ms"], digits=0), fmt_seconds(fin["max_ms"], digits=0)])
    tables.append(_write_table(out_dir, "t5_finalizacao", ["Ambiente", "Transações", "Épocas (N efetivo)",
                                                           "L_fin mínimo (s)", "L_fin mediana (s)", "L_fin máximo (s)"],
                               rows_t5, "T5. Finalização", ["finalized com o mesmo hash em send e witness."]))

    # T6: decisões
    rows_t6 = []
    for step, name_step, function, expected in LIFECYCLE_STEPS:
        cells = [f"{step} {name_step}", function, MISSING if expected is None else ("aceita" if expected else "rejeitada")]
        for name in names:
            bucket = results[name]["stats"].get(1, {}).get("decisions", {}).get("by_step", {}).get(step)
            cells.append(_decision_cell(bucket))
        rows_t6.append(cells)
    probe_names = sorted({p for name in names for p in results[name]["stats"].get(1, {}).get("decisions", {}).get("probes", {})})
    for probe in probe_names:
        cells = [f"sonda negativa ({probe})", MISSING, f"reverte com {probe}"]
        for name in names:
            bucket = results[name]["stats"].get(1, {}).get("decisions", {}).get("probes", {}).get(probe)
            cells.append(f"{bucket['k']} de {bucket['n']}" if bucket else MISSING)
        rows_t6.append(cells)
    tables.append(_write_table(out_dir, "t6_decisoes", ["Passo", "Função", "Decisão esperada", *names], rows_t6,
                               "T6. Decisões do contrato por passo (k de k conformes)",
                               ["Na carga sintética a decisão é função determinística do estado: sem intervalo de confiança.",
                                "Linhas com X4 (erro do experimento) ficam fora da contagem e aparecem em T7.",
                                "Indeterminada: recibo com status 1 sem a decisão gravada e sem VerificationLogged legível "
                                "no recibo bruto; fica fora do k de n, contada à parte."]))

    # T7: contabilidade
    rows_t7 = []
    for name in names:
        acc = results[name]["accounting"]
        marks = ", ".join(f"{m}: {acc['by_mark'][m]}" for m in MARKS if acc["by_mark"][m]) or "nenhuma"
        rows_t7.append([name, acc["signed"], acc["with_receipt"], acc["reverted"], fmt_int(acc["gas_used"]),
                        fmt_num(acc["fees_eth"], 6), marks, f"{acc['preflights_refused']} de {acc['preflights']}",
                        acc["rpc_switches"], f"{acc['degraded_sessions']} de {acc['sessions']}"])
    tables.append(_write_table(out_dir, "t7_contabilidade", [
        "Ambiente", "Assinadas", "Com recibo", "Revertidas", "Gás usado", "ETH de teste pago", "Exclusões por código",
        "Pré-voos recusados", "Trocas de ponto", "Sessões degradadas"], rows_t7, "T7. Contabilidade",
        ["ETH de teste não tem valor: reportar gás; a coluna de ETH é só contabilidade."]))

    # T8: custo em cenários datados (opcional)
    if cost_scenarios:
        rows_t8 = []
        gas_by_function: dict[str, int] = {}
        source = results.get(PRIMARY_NETWORK) or results.get(REFERENCE_ARM)
        if source is not None:
            for row in source["rows"]:
                if row.get("status") == 1 and row.get("funcao") in CONTRACT_FUNCTIONS and row.get("gas_used") and not row.get("variante"):
                    gas_by_function[row["funcao"]] = max(gas_by_function.get(row["funcao"], 0), int(row["gas_used"]))
        for scenario in cost_scenarios:
            gwei = float(scenario["gas_price_gwei"])
            for function, gas in sorted(gas_by_function.items()):
                eth = gas * gwei * WEI_PER_GWEI / WEI_PER_ETH
                price = scenario.get("eth_price")
                rows_t8.append([str(scenario["name"]), str(scenario.get("date", MISSING)), function, fmt_int(gas),
                                fmt_num(gwei, 3), fmt_num(eth, 8), MISSING if price is None else fmt_num(eth * float(price), 4)])
        tables.append(_write_table(out_dir, "t8_custo_cenarios", ["Cenário", "Data", "Função", "Gás (Osaka)",
                                                                  "Preço do gás (gwei)", "ETH", "Moeda"], rows_t8,
                                   "T8. Custo em cenários datados para a mainnet (cálculo, não medida)",
                                   ["custo = gás × preço do gás; o gás é o da Hoodi (Osaka)."]))

    # T9: degrau 3 (braços de gorjeta e rajadas)
    rows_t9 = []
    for name in names:
        res = results[name]
        arms = sorted({str(r["tip_arm"]) for r in res["rows"] if r.get("tip_arm")})
        for arm in arms:
            lat = latency_summary([float(r["latency_ms"]) for r in res["rows"] if str(r.get("tip_arm")) == arm and r.get("in_latency")])
            rows_t9.append([name, f"gorjeta {arm}", lat["n"], fmt_seconds(lat["median"], censor_s=censor),
                            fmt_seconds(lat["p95"], censor_s=censor), MISSING])
        for burst in res["bursts"]:
            rows_t9.append([name, f"rajada {burst['rajada']}", burst["transacoes"], MISSING, MISSING,
                            f"{burst['blocos_ate_escoar']} blocos, até {burst['max_por_bloco']} por bloco"])
    if rows_t9:
        tables.append(_write_table(out_dir, "t9_degrau3", ["Ambiente", "Braço", "n", "Mediana (s)", "p95 (s)", "Escoamento"],
                                   rows_t9, "T9. Degrau 3: braços de gorjeta e escoamento das rajadas",
                                   ["Escoamento de carga declarada, caso a caso; não é capacidade."]))
    return tables


def _with_ci(value: float, ci: tuple[float, float] | None, censor: float) -> str:
    text = fmt_seconds(value, censor_s=censor)
    if ci is None:
        return text
    return f"{text} [{fmt_seconds(ci[0], censor_s=censor)}; {fmt_seconds(ci[1], censor_s=censor)}]"


def _decision_cell(bucket: Mapping[str, Any] | None) -> str:
    """Célula de T6: "k de n", com as indeterminadas à parte."""
    if not bucket:
        return MISSING
    text = f"{bucket['k']} de {bucket['n']}"
    if bucket.get("u"):
        text += f" (+{bucket['u']} indeterminada{'s' if bucket['u'] > 1 else ''})"
    return text


def _h1_text(verdict: bool | None) -> str:
    return "verdadeira" if verdict is True else ("falsa" if verdict is False else "indeterminada (faltam pares)")


# ---------------------------------------------------------------------------- figuras
def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _save(fig: Any, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = stem.with_suffix("." + ext)
        fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
        paths.append(path)
    return paths


def build_figures(results: Mapping[str, dict[str, Any]], *, out_dir: Path, censor_s: float = 600.0) -> list[Path]:
    """F1 a F4 (5.12) em PDF e PNG. Figura sem dado não é gravada."""
    names = [n for n in results if results[n]["env"].has_data]
    written: list[Path] = []
    plt = None

    def series(name: str) -> list[float]:
        return [float(r["latency_ms"]) for r in latency_rows(results[name]["rows"], stratum=1)]

    data = {n: series(n) for n in names}
    if any(data.values()):
        plt = plt or _pyplot()
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        for name, values in data.items():
            if not values:
                continue
            finite = np.sort(np.asarray([v for v in values if math.isfinite(v)])) / 1000.0
            if finite.size == 0:
                continue
            y = np.arange(1, finite.size + 1) / len(values)
            ax.step(np.maximum(finite, 1e-3), y, where="post", label=f"{name} (n = {len(values)})")
        ax.set_xscale("log")
        ax.set_xlabel("L_inc (s, escala logarítmica)")
        ax.set_ylabel("fração acumulada")
        ax.set_ylim(0, 1.02)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title(f"F1. Distribuição acumulada de L_inc (censuradas acima de {censor_s:.0f} s não somam)")
        written += _save(fig, out_dir / "f1_ecdf_linc")
        plt.close(fig)

    functions = sorted(CONTRACT_FUNCTIONS)
    rule_envs = [n for n in (REFERENCE_ARM, "hoodi", "sepolia") if n in names]
    def median_gas(name: str, function: str) -> float:
        values = [r["gas_used"] for r in results[name]["rows"] if r.get("funcao") == function and r.get("status") == 1
                  and r.get("gas_used") and not r.get("X4") and not r.get("expect_revert")]
        return float(np.median(values)) if values else float("nan")

    medians = {n: [median_gas(n, f) for f in functions] for n in rule_envs}
    if any(np.isfinite(v).any() for v in medians.values()):
        plt = plt or _pyplot()
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        width = 0.8 / max(1, len(rule_envs))
        for i, name in enumerate(rule_envs):
            xs = np.arange(len(functions)) + i * width
            ax.bar(xs, medians[name], width=width, label=_env_title(name))
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(functions)) + width * (len(rule_envs) - 1) / 2)
        ax.set_xticklabels(functions, rotation=20, fontsize=8)
        ax.set_ylabel("gasUsed mediano (escala logarítmica)")
        ax.legend(fontsize=8)
        ax.set_title("F2. Gás por função nas três regras")
        written += _save(fig, out_dir / "f2_gas_funcao")
        plt.close(fig)

    phase_envs = [n for n in names if any(r.get("phase_s") is not None for r in latency_rows(results[n]["rows"], stratum=1))]
    if phase_envs:
        plt = plt or _pyplot()
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        for name in phase_envs:
            rows = [r for r in latency_rows(results[name]["rows"], stratum=1) if r.get("phase_s") is not None]
            ys = [min(float(r["latency_ms"]), censor_s * 1000.0) / 1000.0 for r in rows]
            ax.scatter([float(r["phase_s"]) for r in rows], ys, s=8, alpha=0.6, label=name)
        ax.set_xlabel("fase do envio no slot (s)")
        ax.set_ylabel("L_inc (s)")
        ax.set_xlim(0, SLOT_SECONDS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title("F3. L_inc em função da fase do envio")
        written += _save(fig, out_dir / "f3_linc_fase")
        plt.close(fig)

    example = None
    for name in [PRIMARY_NETWORK, "sepolia", *names]:
        if name not in names:
            continue
        for row in latency_rows(results[name]["rows"], stratum=1):
            if all(row.get(k) is not None for k in ("sign_ms", "sub_ms", "inc_ms")) and not row.get("censored"):
                example = (name, row)
                if row.get("fin_ms") is not None:
                    break
        if example is not None:
            break
    if example is not None:
        plt = plt or _pyplot()
        name, row = example
        parts = [("assinatura", float(row["sign_ms"])), ("envio (L_sub)", float(row["sub_ms"])),
                 ("até a inclusão observada", max(0.0, float(row["inc_ms"]) - float(row["sub_ms"])))]
        if row.get("fin_ms") is not None:
            parts.append(("até a finalização", max(0.0, float(row["fin_ms"]) - float(row["inc_ms"]))))
        fig, ax = plt.subplots(figsize=(7.5, 2.2))
        left = -float(row["sign_ms"]) / 1000.0
        for label, ms in parts:
            ax.barh([0], [ms / 1000.0], left=[left], label=f"{label}: {fmt_num(ms / 1000.0, 3)} s")
            left += ms / 1000.0
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_yticks([])
        ax.set_xlabel("tempo desde t0 (s, escala simétrica-logarítmica)")
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=2)
        ax.set_title(f"F4. Linha do tempo de uma transação ({name}, {row.get('funcao')})")
        written += _save(fig, out_dir / "f4_linha_do_tempo")
        plt.close(fig)
    return written


# ---------------------------------------------------------------------------- CSV por ambiente
def write_environment_data(result: Mapping[str, Any], directory: Path) -> list[Path]:
    """``dados/operacoes.csv``, ``gas_variantes.csv``, ``leituras.csv``, ``sessoes.csv``, ``rajadas.csv`` e ``eventos_rpc.csv``."""
    data = directory / "dados"
    rows = result["rows"]
    out = [
        write_csv(data / "operacoes.csv", rows, OPERATION_COLUMNS),
        write_csv(data / "gas_variantes.csv", [r for r in rows if r.get("variante")], OPERATION_COLUMNS),
        write_csv(data / "leituras.csv", result["reads"], READ_COLUMNS),
        write_csv(data / "sessoes.csv", result["sessions"], SESSION_COLUMNS),
        write_csv(data / "rajadas.csv", result["bursts"], BURST_COLUMNS),
        write_csv(data / "eventos_rpc.csv", result["rpc_events"], RPC_EVENT_COLUMNS),
    ]
    return out


# ---------------------------------------------------------------------------- relatório completo
def _read_settings(config: Path | None) -> dict[str, Any]:
    if config is None or not Path(config).is_file():
        return {}
    import yaml

    data = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_report(environments: Sequence[str], *, root: Path | str | None = None, results_dir: Path | str | None = None,
               out_dir: Path | str | None = None, gas_json: Path | str | None = None, pinned_dir: Path | str | None = None,
               exclusions: Exclusions | None = None, analysis: Analysis | None = None,
               slot_seconds: float = SLOT_SECONDS, figures: bool = True, write_data: bool = True,
               cost_scenarios: Sequence[Mapping[str, Any]] | None = None,
               extra_code_hashes: Mapping[str, str | None] | None = None) -> dict[str, Any]:
    """Gera CSV, tabelas, figuras, ``relatorio_testnet.md`` e ``resumo.json`` e devolve o resumo.

    ``environments``: nomes de braços locais e de redes (``--networks``). Ambiente sem diário é
    listado como ausente e não interrompe (o relatório final usa o que houver na data de corte).
    H1 compara cada ambiente com ``local-auto`` (o veredito principal é o da Hoodi);
    ``gas.json`` entra como conferência cruzada do total.
    """
    root = Path(root).resolve() if root is not None else repo_root()
    results_dir = Path(results_dir) if results_dir is not None else root / "results" / "testnet"
    out_dir = Path(out_dir) if out_dir is not None else results_dir / "relatorio"
    gas_json = Path(gas_json) if gas_json is not None else root / "blockchain" / "reports" / "gas.json"
    pinned_dir = Path(pinned_dir) if pinned_dir is not None else root / "blockchain" / "deployments" / "pinned"
    exclusions = exclusions or Exclusions()
    analysis = analysis or Analysis()
    if not environments:
        raise ReportError("nenhum ambiente pedido (--networks)")
    if len(set(environments)) != len(environments):
        raise ReportError("ambiente repetido em --networks")

    envs = [load_environment(results_dir, name) for name in environments]
    results = {env.name: analyze_environment(env, exclusions=exclusions, analysis=analysis, slot_seconds=slot_seconds)
               for env in envs}
    missing = [env.name for env in envs if not env.has_data]
    written: list[Path] = []
    if write_data:
        for env in envs:
            if env.has_data:
                written += write_environment_data(results[env.name], env.directory)

    reference = results.get(REFERENCE_ARM)
    reference_groups = reference["stats"].get(1, {}).get("gas", {}) if reference and reference["env"].has_data else {}
    h1: dict[str, Any] = {}
    if reference_groups:
        for name, res in results.items():
            if name == REFERENCE_ARM or not res["env"].has_data:
                continue
            for sid, st in sorted(res["stats"].items()):
                key = name if sid == 1 else f"{name} (estrato {sid})"
                # braços locais além da referência não rodam o bloco de variantes do degrau 0, por
                # desenho: só os pares de passo (e as variantes que tiverem); redes públicas exigem as 15
                require_variants = not (name in LOCAL_ARMS and name != REFERENCE_ARM)
                h1[key] = h1_test(st["gas"], reference_groups, require_variants=require_variants)
    gas_check = None
    if gas_json.is_file():
        gas_check = cross_check_gas_json(json.loads(gas_json.read_text(encoding="utf-8")), reference_groups)
    identity = code_identity(envs, pinned_dir=pinned_dir, extra=extra_code_hashes)
    manifest_sha = _sha256_file(results_dir / "MANIFEST.sha256")

    tables_dir, figures_dir = out_dir / "tabelas", out_dir / "figuras"
    tables = build_tables(results, out_dir=tables_dir, h1=h1, gas_check=gas_check, identity=identity,
                          exclusions=exclusions, analysis=analysis, root=root, cost_scenarios=cost_scenarios,
                          manifest_sha256=manifest_sha)
    for table in tables:
        written += [table["markdown"], table["latex"]]
    figure_paths = build_figures(results, out_dir=figures_dir, censor_s=exclusions.X1_censor_s) if figures else []
    written += figure_paths

    summary = {
        "schema": "irisauth-testnet-report/1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "environments": {
            name: {
                "present": res["env"].has_data,
                "directory": _rel(res["env"].directory, root),
                "journal_problems": len(res["env"].problems),
                "operations": len(res["rows"]),
                "sessions": len(res["sessions"]),
                "strata": [{"id": s["id"], "rules": s["rules"], "code": s["code"], "sessions": s["sessions"]}
                           for s in res["strata"]],
                "accounting": res["accounting"],
                "latency": {str(sid): {k: v for k, v in st["latency"].items() if k != "chain_delta"}
                            for sid, st in res["stats"].items()},
                "decisions": {str(sid): st["decisions"] for sid, st in res["stats"].items()},
                "operation_sessions": [s["sessao"] for s in res["operation_sessions"]],
                "timing": res["timing"],
                "anomalies": res["anomalies"],
            }
            for name, res in results.items()
        },
        "missing_environments": missing,
        "timing_convention": TIMING_CONVENTION,
        "h1": {name: {"verdict": item["verdict"], "n_pairs": item["n_pairs"], "n_equal": item["n_equal"],
                      "n_different": item["n_different"], "n_missing": item["n_missing"],
                      "variants_required": item["variants_required"], "note": item["note"],
                      "different": [f"{p['kind']} {p['key']} {p['role']}" for p in item["pairs"] if p["equal"] is False],
                      "missing": [f"{p['kind']} {p['key']} {p['role']}" for p in item["pairs"] if p["equal"] is None]}
               for name, item in h1.items()},
        "gas_json": None if gas_check is None else {
            "all_constant": gas_check["all_constant"], "agrees": gas_check["agrees"],
            "n_compared": gas_check["n_compared"], "n_equal": gas_check["n_equal"],
            "file": _rel(gas_json, root),
        },
        "code_identity": identity,
        "tables": [_rel(t["markdown"], root) for t in tables],
        "figures": [_rel(p, root) for p in figure_paths],
    }
    report_md = _markdown_report(summary, tables, root=root, exclusions=exclusions)
    written.append(write_text(out_dir / "relatorio_testnet.md", report_md))
    summary["files"] = [_rel(p, root) for p in written] + [_rel(out_dir / "resumo.json", root)]
    write_json(out_dir / "resumo.json", summary)
    return summary


def _markdown_report(summary: Mapping[str, Any], tables: Sequence[Mapping[str, Any]], *, root: Path,
                     exclusions: Exclusions) -> str:
    lines = ["# Relatório da campanha em testnet", "",
             f"Gerado em {summary['generated_at']} por `irisauth.testnet.report`, sem acesso à rede. "
             "Caminhos relativos à raiz do repositório.", ""]
    lines.append("## Ambientes")
    lines.append("")
    for name, item in summary["environments"].items():
        state = "presente" if item["present"] else "sem diário (ausente)"
        lines.append(f"- `{name}`: {state}; {item['operations']} operações, {item['sessions']} sessões, "
                     f"{len(item['strata'])} estrato(s); pasta `{item['directory']}`"
                     + (f"; {item['journal_problems']} linha(s) danificada(s) ignorada(s)" if item["journal_problems"] else ""))
    lines.append("")
    lines.append("## H1 (gás líquido idêntico ao do controle local-auto)")
    lines.append("")
    if not summary["h1"]:
        lines.append("- Sem o controle `local-auto` (ou sem outro ambiente com dados): H1 não avaliada.")
    for name, item in summary["h1"].items():
        lines.append(f"- {name}: H1 {_h1_text(item['verdict'])}"
                     + (f" ({item['note']})" if item.get("note") else "")
                     + f"; {item['n_equal']} de {item['n_pairs']} pares iguais"
                     + (f"; diferentes: {', '.join(item['different'])}" if item["different"] else "")
                     + (f"; sem dados: {', '.join(item['missing'])}" if item["missing"] else ""))
    lines.append("")
    gas = summary.get("gas_json")
    lines.append("## Conferência cruzada com gas.json")
    lines.append("")
    if gas is None:
        lines.append("- `gas.json` ausente: conferência não feita.")
    else:
        lines.append(f"- `{gas['file']}`: gás líquido constante por cenário: {fmt_bool(gas['all_constant'])}; "
                     f"igual ao de local-auto em {gas['n_equal']} de {gas['n_compared']} cenários comparados.")
    lines.append("")
    identity = summary["code_identity"]
    lines.append("## Identidade do código do contrato")
    lines.append("")
    if identity["divergent"]:
        lines.append("- **ERRO: keccak256 divergente entre as origens.**")
    for source, value in identity["sources"].items():
        lines.append(f"- {source}: `{value}`")
    if not identity["sources"]:
        lines.append("- Nenhuma origem gravou o keccak256 do código.")
    lines.append("")
    lines.append("## Critérios de exclusão (fixados antes)")
    lines.append("")
    for mark, text in MARKS.items():
        lines.append(f"- {mark}: {text}")
    lines.append(f"- Limiares: censura em {fmt_num(exclusions.X1_censor_s, 0)} s; lacuna marcada acima de "
                 f"{fmt_num(exclusions.X7_gap_flag_s, 0)} s e excluída acima de {fmt_num(exclusions.X7_gap_exclude_s, 0)} s. "
                 "Não há exclusão por valor.")
    lines.append("")
    lines.append("## Tabelas")
    lines.append("")
    for table in tables:
        lines.append(f"- {table['caption']}: `{_rel(table['markdown'], root)}` e `{_rel(table['latex'], root)}`")
    lines.append("")
    if summary["figures"]:
        lines.append("## Figuras")
        lines.append("")
        for path in summary["figures"]:
            lines.append(f"- `{path}`")
        lines.append("")
    lines.append("## Leitura")
    lines.append("")
    lines.append("- Latência: inclusão vista por um cliente, por um provedor, com a gorjeta declarada, nas janelas observadas; "
                 "mediana, quartis e p95, nunca média com desvio. Não há hipótese entre operações.")
    lines.append(f"- Gás da Sepolia: {SEPOLIA_LABEL}, sempre com data e bloco (T2).")
    lines.append(f"- Tempos de cadeia: {summary.get('timing_convention', TIMING_CONVENTION)}")
    lines.append("- Latência de ponta a ponta em testnet é composição declarada (fora da cadeia medido localmente, mais leitura, "
                 "mais L_inc): composta, não medida.")
    lines.append("")
    for table in tables:
        lines.append(table["text"])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- linha de comando
def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Opções do subcomando ``report`` (para ``irisauth.testnet.cli`` registrar com importação tardia)."""
    parser.add_argument("--networks", nargs="+", default=list(LOCAL_ARMS[:3]) + list(PUBLIC_NETWORKS),
                        help="braços locais e redes, nesta ordem nas tabelas")
    parser.add_argument("--results", default=None, help="pasta de resultados (padrão: <raiz>/results/testnet)")
    parser.add_argument("--out", default=None, help="pasta do relatório (padrão: <results>/relatorio)")
    parser.add_argument("--gas-json", default=None, help="padrão: <raiz>/blockchain/reports/gas.json")
    parser.add_argument("--pinned-dir", default=None, help="padrão: <raiz>/blockchain/deployments/pinned")
    parser.add_argument("--n-boot", type=int, default=None, help="reamostragens do bootstrap (padrão: analysis.n_boot)")
    parser.add_argument("--no-figures", action="store_true", help="não desenha as figuras")
    if not any(action.dest == "config" for action in parser._actions):
        parser.add_argument("--config", default=None, help="configs/testnet.yaml (lê exclusions e analysis)")
    return parser


def command(args: argparse.Namespace) -> int:
    """Executa o subcomando ``report``; devolve o código de saída (0, ou 1 em erro ou código divergente)."""
    root = repo_root()
    config = getattr(args, "config", None)
    config_path = (root / config) if config and not Path(config).is_absolute() else (Path(config) if config else root / "configs" / "testnet.yaml")
    settings = _read_settings(config_path)
    try:
        exclusions = Exclusions.from_mapping(settings.get("exclusions"))
        analysis = Analysis.from_mapping(settings.get("analysis"))
        if args.n_boot is not None:
            analysis = Analysis(n_boot=int(args.n_boot), ci_level=analysis.ci_level, bootstrap_seed=analysis.bootstrap_seed)
        results_dir = Path(args.results) if args.results else root / str((settings.get("paths") or {}).get("results", "results/testnet"))
        if not results_dir.is_absolute():
            results_dir = root / results_dir
        summary = run_report(args.networks, root=root, results_dir=results_dir, out_dir=args.out, gas_json=args.gas_json,
                             pinned_dir=args.pinned_dir, exclusions=exclusions, analysis=analysis,
                             figures=not args.no_figures)
    except ReportError as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return exc.exit_code
    present = [n for n, item in summary["environments"].items() if item["present"]]
    print(f"relatório gravado em {_rel(Path(args.out) if args.out else results_dir / 'relatorio', root)}")
    for name in summary["missing_environments"]:
        print(f"aviso: {name} sem diário; fica fora das tabelas")
    for name, item in summary["h1"].items():
        note = f", {item['note']}" if item.get("note") else ""
        print(f"H1 {name}: {_h1_text(item['verdict'])} ({item['n_equal']} de {item['n_pairs']} pares iguais{note})")
    if summary["code_identity"]["divergent"]:
        print("erro: keccak256 do código do contrato diverge entre as origens", file=sys.stderr)
        return 1
    if not present:
        print("erro: nenhum ambiente pedido tem diário", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m irisauth.testnet.report", description=__doc__.splitlines()[0])
    add_arguments(parser)
    return command(parser.parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
