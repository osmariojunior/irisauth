"""Formatação de valores e rótulos em português para a interface (sem Streamlit)."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "STATUS_PT",
    "EVENT_PT",
    "OPERATION_PT",
    "CONTRACT_FUNCTION",
    "STAGE_LABELS",
    "POINT_LABELS",
    "REASON_HINTS",
    "REASON_SHORT",
    "STAGE_COLORS",
    "fmt_number",
    "fmt_ms",
    "fmt_int",
    "fmt_pct",
    "fmt_score",
    "fmt_timestamp",
    "short_hex",
    "status_pt",
    "point_label",
    "yes_no",
    "holder_address",
    "revoked_by_text",
]

#: Estado do registro no contrato (enum ``Status``) em português.
STATUS_PT = {"None": "sem registro", "Active": "ativo", "Revoked": "revogado"}

#: Eventos do contrato: nome em português e, entre parênteses, o nome emitido na cadeia.
EVENT_PT = {
    "Registered": "Cadastro (Registered)",
    "VerificationLogged": "Verificação (VerificationLogged)",
    "Revoked": "Revogação (Revoked)",
    "Reissued": "Reemissão (Reissued)",
    "OperatorSet": "Operadora autorizada (OperatorSet)",
}

#: Operações do serviço em português.
OPERATION_PT = {
    "enroll": "Cadastro",
    "verify": "Verificação",
    "revoke": "Revogação",
    "reissue": "Reemissão",
    "stale_hash": "Hash antigo direto ao contrato",
}

#: Função do contrato chamada por cada operação do serviço.
CONTRACT_FUNCTION = {
    "enroll": "registerTemplate",
    "verify": "logVerification",
    "revoke": "revokeTemplate",
    "reissue": "reissueTemplate",
    "stale_hash": "logVerification",
}

#: Etapas cronometradas pelo serviço (chave em ``timings`` -> rótulo), na ordem do fluxo.
STAGE_LABELS = {
    "preprocess_ms": "Pré-processamento",
    "embedding_ms": "Embedding (CNN)",
    "biohash_ms": "BioHash",
    "store_ms": "Cifragem/repositório",
    "chain_read_ms": "Cadeia: leitura do estado",
    "chain_tx_ms": "Cadeia: transação",
    "other_ms": "Outros",
}

#: Pontos de operação do limiar protegido.
POINT_LABELS = {
    "eer": "EER (FMR = FNMR na validação)",
    "fmr_0.01": "FMR = 1% na validação",
    "fmr_0.001": "FMR = 0,1% na validação",
}

#: Explicação curta, para quem assiste à demonstração, de cada motivo de uma verificação.
REASON_HINTS = {
    "accepted": "A comparação fora da cadeia casou e o contrato confirmou: template ativo e hash vigente.",
    "biometric_mismatch": (
        "A similaridade ficou abaixo do limiar. Acontece com outra íris, com o token errado ou com "
        "o token antigo depois de uma reemissão (a projeção do BioHash muda com o token)."
    ),
    "revoked": "O contrato registra o template como revogado: nenhuma amostra é aceita até a reemissão.",
    "not_registered": "Não há registro deste identificador no contrato. Nada foi gravado na cadeia.",
    "template_missing": "O contrato tem o registro, mas não há template fora da cadeia para a versão vigente.",
    "integrity_failed": (
        "O template guardado fora da cadeia não confere com o compromisso registrado na cadeia "
        "(registro adulterado ou cifrado com outra chave)."
    ),
    "model_mismatch": "O template foi emitido com outro modelo ou outro número de bits; reemita o template.",
    "invalid_sample": "Não foi possível extrair um embedding válido da imagem apresentada.",
    "rejected_by_contract": "O estado na cadeia mudou entre a leitura e o registro; o contrato recusou.",
    "stale_hash": (
        "O hash apresentado não é o compromisso vigente do usuário: ele foi substituído em uma reemissão, "
        "e o contrato só aceita o hash vigente de um template ativo."
    ),
}

#: Motivo em poucas palavras, para tabelas.
REASON_SHORT = {
    "accepted": "aceita",
    "biometric_mismatch": "similaridade abaixo do limiar",
    "revoked": "template revogado",
    "not_registered": "sem registro na cadeia",
    "template_missing": "sem template fora da cadeia",
    "integrity_failed": "integridade não confere",
    "model_mismatch": "outro modelo ou nº de bits",
    "invalid_sample": "amostra inválida",
    "rejected_by_contract": "recusada pelo contrato",
    "stale_hash": "hash não é o vigente",
}

#: Cores das etapas nos gráficos: tons de azul fora da cadeia e de laranja na cadeia (como na Figura 1).
STAGE_COLORS = {
    "Pré-processamento": "#9fb3c8",
    "Embedding (CNN)": "#2f5d8a",
    "BioHash": "#6b93bd",
    "Cifragem/repositório": "#b8c7d9",
    "Cadeia: leitura do estado": "#e3b27a",
    "Cadeia: transação": "#b4691f",
    "Outros": "#d5d9df",
}


def fmt_number(value: Any, digits: int = 2) -> str:
    """Número com vírgula decimal e ponto de milhar (``1.234,56``); ``n/d`` se ausente."""
    if value is None:
        return "n/d"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/d"
    text = f"{number:,.{int(digits)}f}"
    return text.replace(",", "\u0000").replace(".", ",").replace("\u0000", ".")


def fmt_ms(value: Any, digits: int = 1) -> str:
    """Tempo em milissegundos (``12,3 ms``)."""
    text = fmt_number(value, digits)
    return text if text == "n/d" else f"{text} ms"


def fmt_int(value: Any) -> str:
    """Inteiro com ponto de milhar (``94.120``)."""
    if value is None:
        return "n/d"
    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return str(value)


def fmt_pct(fraction: Any, digits: int = 2) -> str:
    """Fração em [0, 1] como porcentagem (``2,50%``)."""
    text = fmt_number(None if fraction is None else float(fraction) * 100.0, digits)
    return text if text == "n/d" else f"{text}%"


def fmt_score(value: Any) -> str:
    """Escore de similaridade com quatro casas (``0,8125``)."""
    return fmt_number(value, 4)


def fmt_timestamp(seconds: Any) -> str:
    """Carimbo de tempo da cadeia (segundos Unix) no fuso local (``11/11/2026 14:02:07``)."""
    try:
        value = int(seconds)
    except (TypeError, ValueError):
        return "n/d"
    if value <= 0:
        return "n/d"
    return datetime.fromtimestamp(value, tz=timezone.utc).astimezone().strftime("%d/%m/%Y %H:%M:%S")


def short_hex(value: Any, head: int = 10, tail: int = 6) -> str:
    """Abrevia um hexadecimal longo (``0x12345678…abcdef``); valores curtos ficam como estão."""
    if value is None:
        return "n/d"
    text = str(value)
    if len(text) <= head + tail + 1:
        return text
    return f"{text[:head]}…{text[-tail:]}"


def status_pt(status: Any) -> str:
    """Estado do contrato em português (aceita o nome do enum)."""
    return STATUS_PT.get(str(status), str(status))


def point_label(name: str) -> str:
    """Rótulo de um ponto de operação (``fmr_0.001`` -> ``FMR = 0,1% na validação``)."""
    if name in POINT_LABELS:
        return POINT_LABELS[name]
    if name.startswith("fmr_"):
        try:
            return f"FMR = {fmt_number(float(name[4:]) * 100.0, 3).rstrip('0').rstrip(',')}% na validação"
        except ValueError:
            pass
    return name


def holder_address(value: Any) -> str | None:
    """Titular de um registro (campo ``holder`` do contrato): o endereço, ou ``None`` sem titular.

    O contrato grava o endereço zero quando o registro não tem titular; eventos e registros de
    versões anteriores do cliente não trazem o campo (``None``).
    """
    if value is None:
        return None
    text = str(value).strip()
    try:
        return None if int(text, 16) == 0 else text
    except ValueError:
        return text or None


def revoked_by_text(by_holder: Any) -> str:
    """Quem enviou a revogação, a partir de ``by_holder`` do evento ``Revoked``."""
    if by_holder is None:
        return "não informado"
    return "pelo titular" if bool(by_holder) else "pela operadora/proprietária"


def yes_no(value: Any) -> str:
    """``sim``/``não`` (``n/d`` para ausente)."""
    if value is None:
        return "n/d"
    return "sim" if bool(value) else "não"
