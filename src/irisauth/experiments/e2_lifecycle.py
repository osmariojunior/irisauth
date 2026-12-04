"""E2, variáveis (iii) renovabilidade, (iv) latência e (v) gás, medidas pelo MVP real.

Uma única execução do ciclo de vida completo, por usuário de teste, alimenta as três
variáveis (cada linha do CSV é uma operação, com decisão, tempos por etapa e gás):

    1. enroll                        cadastro (token 1)
    2. verify_genuine                outra captura da mesma íris, token 1        -> espera-se ACEITA
    3. verify_impostor_stolen_token  íris de OUTRO indivíduo, token 1 (roubado)  -> espera-se REJEITADA
    4. revoke                        revogação na cadeia + remoção do template
    5. verify_after_revoke           mesma íris, token 1                         -> REJEITADA
    6. contract_stale_revoked        chamada direta ao contrato com o hash antigo e matched = true,
                                     simulando um operador com cópia do template  -> contrato REJEITA
    7. reissue_from_revoked          novo token (2), novo template, reemissão
    8. verify_new_token              mesma íris, token 2                         -> espera-se ACEITA
    9. verify_old_token              mesma íris, token 1 (antigo)                -> espera-se REJEITADA
    10. contract_stale_replaced      chamada direta com o hash antigo e matched = true -> contrato REJEITA
    11. reissue_from_active          rotação de token sem revogar (token 3)
    12. verify_after_rotation        mesma íris, token 3                         -> espera-se ACEITA

Usuário = uma classe biométrica (um olho) de um indivíduo do conjunto de TESTE do
fold (bloco de teste da validação cruzada por indivíduo: o modelo do fold nunca o viu).
As imagens de cadastro, de verificação e de reemissão são capturas diferentes da mesma
classe (quando há pelo menos três), sorteadas com a semente ``e2.lifecycle.seed`` somada à
semente do fold (``protocol.fold_seeds[k]``). A imagem do impostor é de outro INDIVÍDUO do teste.

Antes de medir, o modelo do fold é conferido contra a configuração, a partição e os pares
atuais (``assert_model_matches_partition``): divergência é ERRO, nada é medido.

Titular: os registros do ciclo de vida medido são feitos SEM titular (endereço zero), como
decidido para o protocolo do E2; o gás de ``registerTemplate`` medido aqui é o dessa variante.

Renovabilidade (iii): as taxas de 5, 6, 8, 9 e 10. As decisões 5, 6 e 10 dependem
só do contrato e devem ser 100%; 8 depende também da FNMR do modelo no limiar de
operação, por isso é reportada ao lado de 2 (aceitação antes da revogação).

Latência (iv): tempo de relógio de parede de cada operação do serviço, do arquivo de
imagem até o recibo da transação, com a decomposição por etapa. Os primeiros
``e2.lifecycle.warmup_users`` usuários são descartados de TODAS as análises. Em automine,
os tempos de cadeia são um limite inferior (melhor caso), sem consenso, rede nem intervalo
de bloco; só o gás é transferível para outra rede EVM, apenas sob a mesma tabela de gás
(mesmo fork da EVM; aqui, osaka; revisão de 19/11/2026, BC-7). Não há portão de carga antes do
ciclo de vida: uma interferência da máquina num fold entra nos percentis altos reunidos
(``fold_interference_note``; parecer final de 18/11/2026, seção 3.4).

Gás (v): campo ``gasUsed`` do recibo de cada transação, por função e variante.

Cada fold usa um nó Hardhat novo (cadeia vazia, automine) na porta
``e2.node_port`` e um repositório de templates temporário com chave efêmera, apagado
ao final. As funções ``plan_users``, ``run_flow``, ``renewability_rates``,
``latency_rows`` e ``gas_rows`` não dependem do TensorFlow nem dos arquivos do
projeto e são usadas nos testes.
"""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.experiments import e2_common as common
from irisauth.experiments.e2_performance import fold_dir
from irisauth.mvp.settings import e2_settings, experiment_port, work_dir

__all__ = [
    "STEPS",
    "EXPECTED",
    "ROW_COLUMNS",
    "UserPlan",
    "plan_users",
    "run_flow",
    "wilson_interval",
    "renewability_rates",
    "latency_rows",
    "chain_latency_rows",
    "gas_rows",
    "run_fold",
    "operations_file",
]

log = logging.getLogger(__name__)

#: Passos do ciclo de vida, na ordem de execução.
STEPS: tuple[str, ...] = (
    "enroll", "verify_genuine", "verify_impostor_stolen_token", "revoke", "verify_after_revoke",
    "contract_stale_revoked", "reissue_from_revoked", "verify_new_token", "verify_old_token",
    "contract_stale_replaced", "reissue_from_active", "verify_after_rotation",
)
#: Decisão esperada de cada passo de verificação (True = aceita).
EXPECTED: dict[str, bool] = {
    "verify_genuine": True,
    "verify_impostor_stolen_token": False,
    "verify_after_revoke": False,
    "contract_stale_revoked": False,
    "verify_new_token": True,
    "verify_old_token": False,
    "contract_stale_replaced": False,
    "verify_after_rotation": True,
}
#: Grupo de latência de cada passo do serviço (os passos ``contract_*`` não passam pelo serviço).
LATENCY_GROUP: dict[str, str] = {
    "enroll": "enroll",
    "verify_genuine": "verify",
    "verify_impostor_stolen_token": "verify",
    "verify_new_token": "verify",
    "verify_old_token": "verify",
    "verify_after_rotation": "verify",
    "verify_after_revoke": "verify_revoked",
    "revoke": "revoke",
    "reissue_from_revoked": "reissue",
    "reissue_from_active": "reissue",
}
LATENCY_LABELS = {
    "enroll": "Cadastro (enroll)",
    "verify": "Verificação (pipeline completo)",
    "verify_revoked": "Verificação de usuário revogado (sem comparação)",
    "revoke": "Revogação (revoke)",
    "reissue": "Reemissão (reissue)",
}
#: Variante de gás de cada passo: (função do contrato, descrição).
GAS_VARIANT: dict[str, tuple[str, str]] = {
    "enroll": ("registerTemplate", "primeiro registro do usuário (sem titular)"),
    "verify_genuine": ("logVerification", "verificação, template ativo"),
    "verify_impostor_stolen_token": ("logVerification", "verificação, template ativo"),
    "verify_new_token": ("logVerification", "verificação, template ativo"),
    "verify_old_token": ("logVerification", "verificação, template ativo"),
    "verify_after_rotation": ("logVerification", "verificação, template ativo"),
    "verify_after_revoke": ("logVerification", "verificação, template revogado"),
    "contract_stale_revoked": ("logVerification", "hash antigo com matched = true, template revogado"),
    "contract_stale_replaced": ("logVerification", "hash antigo com matched = true, template substituído"),
    "revoke": ("revokeTemplate", "revogação de template ativo"),
    "reissue_from_revoked": ("reissueTemplate", "reemissão a partir de revogado"),
    "reissue_from_active": ("reissueTemplate", "reemissão a partir de ativo"),
}
_TIMING_KEYS = (
    "preprocess_ms", "embedding_ms", "biohash_ms", "store_ms", "chain_read_ms", "chain_tx_ms",
    "chain_ms", "other_ms", "total_ms",
)
ROW_COLUMNS: tuple[str, ...] = (
    "fold", "user_index", "class_id", "warmup", "step", "operation", "contract_function", "gas_variant",
    "expected", "accepted", "matched", "outcome_ok", "score", "threshold", "reason", "status", "version",
    "integrity_ok", "gas_used", "block_number", "tx_hash", "chain_latency_ms", "chain_submit_ms",
) + _TIMING_KEYS


# ---------------------------------------------------------------------------- plano de usuários
@dataclass(frozen=True)
class UserPlan:
    """Imagens usadas no ciclo de vida de um usuário (caminhos de arquivo ou arrays)."""

    class_id: str
    enroll_image: Any
    probe_image: Any
    reissue_image: Any
    impostor_image: Any
    warmup: bool = False


def plan_users(manifest, test_subjects: Sequence[str], n_users: int, seed: int, n_warmup: int = 0,
               image_root: Path | None = None) -> list[UserPlan]:
    """Sorteia os usuários (classes do teste) e as imagens de cada passo, com semente fixa.

    Args:
        manifest: DataFrame do manifesto do Thousand (``class_id``, ``subject_id``, ``image_id``, ``rel_path``).
        test_subjects: indivíduos do conjunto de teste do fold.
        n_users: usuários medidos (limitado ao número de classes com >= 2 imagens).
        seed: semente do sorteio.
        n_warmup: usuários extras no início, marcados como aquecimento (descartados da análise).
        image_root: pasta que prefixa ``rel_path`` (``cfg.paths.raw``); ``None`` mantém o valor.

    Cada usuário recebe imagens DIFERENTES para cadastro e verificação; a reemissão usa uma
    terceira captura quando existe. O impostor é uma imagem de outro indivíduo do teste.
    """
    rng = np.random.default_rng(int(seed))
    rows = manifest[manifest["subject_id"].isin(set(test_subjects))].sort_values("image_id")
    by_class = {cid: group for cid, group in rows.groupby("class_id", sort=True) if len(group) >= 2}
    classes = sorted(by_class)
    if len({by_class[c]["subject_id"].iloc[0] for c in classes}) < 2:
        raise ValueError("são necessários ao menos dois indivíduos de teste com duas imagens por classe")
    order = [classes[i] for i in rng.permutation(len(classes))]
    total = min(len(order), int(n_users) + int(n_warmup))
    if total < int(n_users) + int(n_warmup):
        log.warning("apenas %d classes de teste disponíveis para %d usuários + %d de aquecimento",
                    len(order), n_users, n_warmup)
    n_warm = min(int(n_warmup), max(total - 1, 0))

    def path_of(rel: str) -> Any:
        return Path(image_root) / rel if image_root is not None else rel

    plans = []
    for index, class_id in enumerate(order[:total]):
        group = by_class[class_id]
        subject = group["subject_id"].iloc[0]
        picks = rng.permutation(len(group))
        rels = group["rel_path"].tolist()
        enroll, probe = rels[picks[0]], rels[picks[1]]
        reissue = rels[picks[2]] if len(picks) >= 3 else enroll
        others = rows[rows["subject_id"] != subject]
        impostor = others["rel_path"].iloc[int(rng.integers(len(others)))]
        plans.append(UserPlan(
            class_id=str(class_id), enroll_image=path_of(enroll), probe_image=path_of(probe),
            reissue_image=path_of(reissue), impostor_image=path_of(impostor), warmup=index < n_warm,
        ))
    return plans


# ---------------------------------------------------------------------------- execução do fluxo
def _row(fold: int, index: int, plan: UserPlan, step: str, operation: str, result: Any = None,
         tx: Any = None) -> dict:
    """Uma linha organizada a partir de um resultado do serviço ou de uma transação direta."""
    function, variant = GAS_VARIANT[step]
    row: dict[str, Any] = {key: None for key in ROW_COLUMNS}
    row.update({
        "fold": fold, "user_index": index, "class_id": plan.class_id, "warmup": bool(plan.warmup),
        "step": step, "operation": operation, "contract_function": function, "gas_variant": variant,
        "expected": EXPECTED.get(step),
    })
    chain = None
    if result is not None:
        for key in _TIMING_KEYS:
            row[key] = result.timings.get(key)
        chain = result.chain
        for name in ("accepted", "matched", "score", "threshold", "reason", "status", "version", "integrity_ok"):
            if hasattr(result, name):
                row[name] = getattr(result, name)
    elif tx is not None:
        chain = {"gas_used": tx.gas_used, "block_number": tx.block_number, "tx_hash": tx.tx_hash,
                 "latency_ms": tx.latency_ms, "submit_ms": tx.submit_ms}
        row["accepted"] = tx.accepted
        row["matched"] = True
        row["reason"] = "direct_contract_call"
    if chain:
        row.update({
            "gas_used": chain.get("gas_used"), "block_number": chain.get("block_number"),
            "tx_hash": chain.get("tx_hash"), "chain_latency_ms": chain.get("latency_ms"),
            "chain_submit_ms": chain.get("submit_ms"),
        })
    if row["expected"] is not None and row["accepted"] is not None:
        row["outcome_ok"] = bool(row["accepted"]) == bool(row["expected"])
    return row


def run_flow(service, client, plans: Sequence[UserPlan], fold: int = 0, progress_every: int = 20) -> list[dict]:
    """Executa o ciclo de vida completo de cada usuário e devolve as linhas (uma por operação).

    Args:
        service: ``IrisAuthService`` ligado a ``client``.
        client: ``IrisRegistryClient`` do mesmo contrato (usado nas chamadas diretas).
        plans: usuários e imagens (``plan_users``).
        fold: índice do fold, gravado em cada linha.
        progress_every: intervalo de usuários entre mensagens de progresso.
    """
    from irisauth.protection.commitment import from_hex, generate_user_id

    rows: list[dict] = []
    for index, plan in enumerate(plans):
        user = generate_user_id()

        def add(step: str, operation: str, result: Any = None, tx: Any = None) -> Any:
            rows.append(_row(fold, index, plan, step, operation, result, tx))
            return result if result is not None else tx

        enrolled = add("enroll", "enroll", service.enroll(user, plan.enroll_image))
        old_hash = from_hex(enrolled.template_hash)
        uid = from_hex(enrolled.user_id_hash)
        add("verify_genuine", "verify", service.verify(user, plan.probe_image, enrolled.token))
        add("verify_impostor_stolen_token", "verify", service.verify(user, plan.impostor_image, enrolled.token))
        add("revoke", "revoke", service.revoke(user))
        add("verify_after_revoke", "verify", service.verify(user, plan.probe_image, enrolled.token))
        add("contract_stale_revoked", "contract_check", tx=client.log_verification(uid, old_hash, True))
        reissued = add("reissue_from_revoked", "reissue", service.reissue(user, plan.reissue_image))
        add("verify_new_token", "verify", service.verify(user, plan.probe_image, reissued.token))
        add("verify_old_token", "verify", service.verify(user, plan.probe_image, enrolled.token))
        add("contract_stale_replaced", "contract_check", tx=client.log_verification(uid, old_hash, True))
        rotated = add("reissue_from_active", "reissue", service.reissue(user, plan.enroll_image))
        add("verify_after_rotation", "verify", service.verify(user, plan.probe_image, rotated.token))
        if progress_every and (index + 1) % progress_every == 0:
            log.info("  ciclo de vida: %d/%d usuários", index + 1, len(plans))
    return rows


# ---------------------------------------------------------------------------- análises (linhas -> tabelas)
def _truthy(value: Any) -> bool | None:
    """Interpreta booleanos lidos de CSV (``"1"``, ``"0"``, ``""``) ou nativos."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "sim")
    return bool(value)


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _measured(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if not _truthy(row.get("warmup"))]


def wilson_interval(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Intervalo de Wilson para uma proporção (``(nan, nan)`` se ``n == 0``)."""
    if n <= 0:
        return float("nan"), float("nan")
    from scipy.stats import norm

    z = float(norm.ppf(1.0 - (1.0 - level) / 2.0))
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # Nos extremos o limite é exato (0 ou 1); sem isto o arredondamento deixaria 0,9999999999999999.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


#: Taxas de renovabilidade: nome -> (passo, decisão contada como sucesso, descrição).
RATES: dict[str, tuple[tuple[str, ...], bool, str]] = {
    "genuine_accept_rate": (("verify_genuine",), True, "Genuíno aceito antes da revogação"),
    "impostor_stolen_token_reject_rate": (
        ("verify_impostor_stolen_token",), False, "Impostor com token roubado rejeitado"),
    "revoked_rejected_rate": (("verify_after_revoke",), False, "Template revogado rejeitado (serviço)"),
    "contract_rejects_stale_rate": (
        ("contract_stale_revoked", "contract_stale_replaced"), False,
        "Hash antigo com matched = true rejeitado pelo contrato"),
    "reissued_accept_rate": (("verify_new_token",), True, "Novo template (novo token) aceito"),
    "old_token_rejected_rate": (("verify_old_token",), False, "Token antigo rejeitado após a reemissão"),
    "rotation_accept_rate": (("verify_after_rotation",), True, "Aceito após rotação de token sem revogar"),
}


def renewability_rates(rows: Sequence[Mapping[str, Any]], level: float = 0.95) -> dict[str, dict]:
    """Taxas de renovabilidade a partir das linhas do ciclo de vida (aquecimento excluído).

    Returns:
        ``{nome: {description, successes, n, rate, ci_low, ci_high}}``. Além das taxas de
        ``RATES``, inclui ``reissued_accept_given_genuine_rate`` (aceitação do novo template entre
        os usuários aceitos antes da revogação, que isola o mecanismo de reemissão da FNMR) e
        ``full_cycle_rate`` (revogado rejeitado E token antigo rejeitado E novo template aceito).
    """
    measured = _measured(rows)
    out: dict[str, dict] = {}

    def entry(description: str, successes: int, n: int) -> dict:
        low, high = wilson_interval(successes, n, level)
        return {"description": description, "successes": successes, "n": n,
                "rate": successes / n if n else float("nan"), "ci_low": low, "ci_high": high, "ci_level": level}

    for name, (steps, success_value, description) in RATES.items():
        decisions = [_truthy(r.get("accepted")) for r in measured if r.get("step") in steps]
        decisions = [d for d in decisions if d is not None]
        out[name] = entry(description, sum(1 for d in decisions if d == success_value), len(decisions))

    by_user: dict[tuple, dict[str, bool | None]] = {}
    for row in measured:
        key = (str(row.get("fold")), str(row.get("user_index")))
        by_user.setdefault(key, {})[str(row.get("step"))] = _truthy(row.get("accepted"))
    accepted_before = [u for u in by_user.values() if u.get("verify_genuine") is True]
    out["reissued_accept_given_genuine_rate"] = entry(
        "Novo template aceito, entre os usuários aceitos antes da revogação",
        sum(1 for u in accepted_before if u.get("verify_new_token") is True), len(accepted_before),
    )
    complete = [u for u in by_user.values()
                if all(u.get(s) is not None for s in ("verify_after_revoke", "verify_old_token", "verify_new_token"))]
    out["full_cycle_rate"] = entry(
        "Ciclo completo: revogado rejeitado, token antigo rejeitado e novo template aceito",
        sum(1 for u in complete if u["verify_after_revoke"] is False and u["verify_old_token"] is False
            and u["verify_new_token"] is True),
        len(complete),
    )
    return out


def latency_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Latência ponta a ponta por operação do serviço, com a decomposição média por etapa (ms)."""
    from irisauth.metrics.stats import describe_latency

    measured = _measured(rows)
    out = []
    for group, label in LATENCY_LABELS.items():
        selected = [r for r in measured if LATENCY_GROUP.get(str(r.get("step"))) == group]
        totals = [v for v in (_number(r.get("total_ms")) for r in selected) if v is not None]
        if not totals:
            continue
        stats = describe_latency(totals)
        row = {"group": group, "label": label, "n": stats["n"], "mean_ms": stats["mean"], "std_ms": stats["std"],
               "median_ms": stats["p50"], "p90_ms": stats["p90"], "p95_ms": stats["p95"], "p99_ms": stats["p99"],
               "min_ms": stats["min"], "max_ms": stats["max"]}
        for key in _TIMING_KEYS:
            if key == "total_ms":
                continue
            values = [v for v in (_number(r.get(key)) for r in selected) if v is not None]
            row[f"stage_{key}"] = float(np.mean(values)) if values else None
        out.append(row)
    return out


def chain_latency_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Latência da TRANSAÇÃO (envio até o recibo) por função do contrato, em ms."""
    from irisauth.metrics.stats import describe_latency

    measured = _measured(rows)
    out = []
    for function in ("registerTemplate", "logVerification", "revokeTemplate", "reissueTemplate"):
        values = [v for v in (_number(r.get("chain_latency_ms")) for r in measured
                              if r.get("contract_function") == function) if v is not None]
        if not values:
            continue
        stats = describe_latency(values)
        out.append({"contract_function": function, "n": stats["n"], "mean_ms": stats["mean"], "std_ms": stats["std"],
                    "median_ms": stats["p50"], "p95_ms": stats["p95"], "min_ms": stats["min"], "max_ms": stats["max"]})
    return out


#: Um fold cujo ciclo de vida demora mais que este múltiplo do mais lento dos demais ganha a nota de interferência.
INTERFERENCE_FACTOR = 1.25


def fold_interference_note(seconds_by_fold: Mapping[Any, Any], rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Nota de TEXTO para a tabela de latência: um fold do ciclo de vida muito mais lento que os demais.

    O ciclo de vida não tem portão de carga, e uma interferência da máquina num fold entra nos percentis altos
    reunidos (parecer final de 18/11/2026, seção 3.4). A nota cita a duração de cada fold (``seconds`` de
    ``ciclo_de_vida.json``) e a mediana e o p95 da verificação ponta a ponta POR FOLD, calculados com a mesma
    ``latency_rows`` da tabela sobre as linhas de cada fold; os números reunidos da tabela não mudam. ``None``
    se há menos de três folds ou nenhum fold destoa.
    """
    seconds = {int(k): float(v) for k, v in seconds_by_fold.items() if v is not None}
    if len(seconds) < 3:
        return None
    slow = max(seconds, key=lambda k: seconds[k])
    others = [v for k, v in seconds.items() if k != slow]
    if seconds[slow] < INTERFERENCE_FACTOR * max(others):
        return None
    per_fold = []
    for fold in sorted(seconds):
        selected = [r for r in rows if r.get("fold") not in (None, "") and int(float(r["fold"])) == fold]
        verify = next((x for x in latency_rows(selected) if x["group"] == "verify"), None)
        if verify is not None:
            per_fold.append(f"{common.fold_label(fold)}: {common.fmt_num(verify['median_ms'], 1)} / "
                            f"{common.fmt_num(verify['p95_ms'], 1)} ms")
    text = (f"O ciclo de vida do {common.fold_label(slow)} levou {common.fmt_num(seconds[slow], 1)} s, contra "
            f"{common.fmt_num(min(others), 1)} a {common.fmt_num(max(others), 1)} s nos demais folds, o que indica "
            "interferência da máquina nesse fold (não há registro de temperatura nem de processos, e o ciclo de vida "
            "não tem portão de carga). Os percentis altos reunidos (p95) incluem esse trecho.")
    if per_fold:
        text += " Verificação ponta a ponta por fold, mediana / p95: " + "; ".join(per_fold) + "."
    return text


def gas_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Gás por função do contrato e por variante: n, média, mínimo, máximo (aquecimento excluído).

    A primeira linha de cada função (``gas_variant == "todas"``) agrega todas as variantes.
    """
    measured = [r for r in _measured(rows) if _number(r.get("gas_used")) is not None]
    out = []

    def stats(function: str, variant: str, values: list[float]) -> dict:
        array = np.asarray(values, dtype=np.float64)
        return {"contract_function": function, "gas_variant": variant, "n": int(array.size),
                "mean": float(array.mean()), "min": int(array.min()), "max": int(array.max()),
                "median": float(np.median(array)), "std": float(array.std(ddof=1)) if array.size > 1 else None}

    for function in ("registerTemplate", "logVerification", "revokeTemplate", "reissueTemplate"):
        selected = [r for r in measured if r.get("contract_function") == function]
        if not selected:
            continue
        out.append(stats(function, "todas", [float(r["gas_used"]) for r in selected]))
        variants: dict[str, list[float]] = {}
        for r in selected:
            variant = str(r.get("gas_variant"))
            if function == "logVerification" and variant == "verificação, template ativo":
                matched = _truthy(r.get("matched"))
                variant += " (comparação casou)" if matched else " (comparação não casou)"
            variants.setdefault(variant, []).append(float(r["gas_used"]))
        if len(variants) > 1:
            for variant in sorted(variants):
                out.append(stats(function, variant, variants[variant]))
    return out


# ---------------------------------------------------------------------------- execução por fold
def operations_file(cfg, fold: int) -> Path:
    """``<results>/e2/dados/operacoes_fold<K>.csv`` (uma linha por operação)."""
    from irisauth.data import layout

    return common.paths(cfg).data / f"operacoes_{layout.rep_tag(layout.check_fold(cfg, fold))}.csv"


def _artifact_hash(client) -> str:
    code = str(client._artifact["deployedBytecode"])  # noqa: SLF001 - identificação do contrato medido
    return hashlib.sha256(code.encode("ascii")).hexdigest()


def run_fold(cfg, fold: int, force: bool = False, embedder=None) -> dict:
    """Executa o ciclo de vida dos usuários de teste de um fold (retomável).

    Confere o modelo do fold (F1: divergência = ``RuntimeError``, nada é medido), sobe um nó
    Hardhat novo (automine) na porta ``e2.node_port``, monta o serviço com o modelo e o limiar
    calibrado do fold e grava ``dados/operacoes_fold<K>.csv`` e
    ``dados/por_repeticao/fold<K>/ciclo_de_vida.json``.

    Args:
        cfg: configuração carregada.
        fold: índice do fold (não é a semente).
        force: refaz mesmo que a saída exista e as entradas não tenham mudado.
        embedder: extrator já carregado (testes); por padrão o modelo do fold é carregado.
    """
    from irisauth.chain.client import load_artifact
    from irisauth.config import resolve_path
    from irisauth.data import layout, load_manifest, load_split, manifest_path
    from irisauth.data.layout import file_sha256
    from irisauth.models.embedder import MODEL_FILENAME
    from irisauth.mvp import runtime, thresholds
    from irisauth.mvp.service import IrisAuthService
    from irisauth.protection.crypto import TemplateCipher, generate_key
    from irisauth.protection.store import TemplateStore

    fold = layout.check_fold(cfg, fold)
    settings = e2_settings(cfg)
    life = settings["lifecycle"]
    p = common.paths(cfg)
    tag = layout.rep_tag(fold)
    label_text = common.fold_ref(fold)  # mensagens de log
    model_meta = common.check_model(cfg, fold)  # F1: falha dura
    model_dir = layout.e1_dir(cfg, fold)
    thresholds.calibrate(cfg, fold)  # reaproveita se já existir e conferir
    artifact = load_artifact(resolve_path(cfg, cfg.chain.get("project_dir", "blockchain")))
    split = load_split(cfg, fold)
    inputs = {
        "fold": fold,
        "fold_seed": layout.fold_seed(cfg, fold),
        "variant": layout.variant(cfg),
        "model_sha256": file_sha256(model_dir / MODEL_FILENAME),
        "model_fingerprint": model_meta.get("fingerprint"),
        # o VALOR do limiar (e não o hash do arquivo, que muda a cada recalibração idêntica)
        "threshold": thresholds.operating_threshold(
            model_dir, int(settings["biohash_bits"]), str(settings["mvp"]["operating_point"]),
            str(settings["mvp"]["threshold_scenario"]))[0],
        "manifest_sha256": file_sha256(manifest_path(cfg, "thousand")),
        "split_content_sha256": layout.split_content_sha256(split),
        "contract_sha256": hashlib.sha256(str(artifact["deployedBytecode"]).encode("ascii")).hexdigest(),
        "n_bits": int(settings["biohash_bits"]),
        "operating_point": str(settings["mvp"]["operating_point"]),
        "threshold_scenario": str(settings["mvp"]["threshold_scenario"]),
        "holder": None,  # decisão do protocolo do E2: registros sem titular (endereço zero)
        "lifecycle": {"n_users": int(life["n_users"]), "warmup_users": int(life["warmup_users"]),
                      "seed": int(life["seed"])},
    }
    step = f"ciclo_de_vida_{tag}"
    csv_path = operations_file(cfg, fold)
    summary_path = fold_dir(cfg, fold) / "ciclo_de_vida.json"
    if common.step_done(p, step, inputs, [csv_path, summary_path], force):
        log.info("ciclo de vida do %s já medido; pulando", label_text)
        return common.read_json(summary_path)

    watch = common.Stopwatch()
    plans = plan_users(
        load_manifest(cfg, "thousand"), split["test_subjects"], int(life["n_users"]),
        seed=int(life["seed"]) + inputs["fold_seed"], n_warmup=int(life["warmup_users"]),
        image_root=Path(cfg.paths.raw),
    )
    inference = None
    if embedder is None:
        from irisauth.config import configure_tensorflow
        from irisauth.models.embedder import load_embedder

        inference = configure_tensorflow(cfg)
        embedder = load_embedder(model_dir, batch_size=1, warm_up=True)
    store_file = work_dir(cfg) / f"lifecycle_store_{tag}.sqlite"
    store_file.parent.mkdir(parents=True, exist_ok=True)
    store_file.unlink(missing_ok=True)
    load_before = common.load_average()
    store = TemplateStore(store_file, TemplateCipher(generate_key()))
    try:
        with runtime.local_chain(cfg, experiment_port(cfg), mining="auto") as (node, client):
            service = IrisAuthService.from_config(cfg, fold=fold, client=client, store=store, embedder=embedder,
                                                  check_partition=False)
            description = service.describe()
            node_info = client.check_connection()
            roundtrip = client.rpc_roundtrip_ms()
            log.info(
                "ciclo de vida, %s: %d usuários (+%d de aquecimento), limiar %.4f (%s), nó em %s",
                label_text, sum(1 for u in plans if not u.warmup), sum(1 for u in plans if u.warmup),
                service.threshold, service.threshold_info.get("operating_point"), node.rpc_url,
            )
            rows = run_flow(service, client, plans, fold=fold)
            contract_hash = _artifact_hash(client)
    finally:
        store.close()
        store_file.unlink(missing_ok=True)  # templates de teste não ficam em disco

    common.write_csv(csv_path, rows, ROW_COLUMNS)
    rates = renewability_rates(rows, float(settings["ci_level"]))
    summary = {
        "fold": fold,
        "fold_seed": inputs["fold_seed"],
        "profile": str(cfg.profile),
        "inputs": inputs,
        "n_users": sum(1 for u in plans if not u.warmup),
        "n_warmup_users": sum(1 for u in plans if u.warmup),
        "n_operations": len(rows),
        "holder": "nenhum: registros sem titular (endereço zero), decisão do protocolo do E2",
        "service": description,
        "node": node_info,
        "mining": "auto",
        "rpc_roundtrip_ms": roundtrip,
        "contract_sha256": contract_hash,
        "inference_runtime": inference,
        "rates": rates,
        "latency": latency_rows(rows),
        "chain_latency": chain_latency_rows(rows),
        "gas": gas_rows(rows),
        "operations_csv": csv_path.name,
        "load_average_before": load_before,
        "load_average_after": common.load_average(),
        "seconds": watch.seconds,
        "finished_at": common.now_iso(),
    }
    common.write_json(summary_path, summary)
    common.mark_step(p, step, inputs, {name: r["rate"] for name, r in rates.items()}, watch.seconds)
    log.info(
        "%s: genuíno aceito %.1f%%, revogado rejeitado %.1f%%, novo template aceito %.1f%%, "
        "token antigo rejeitado %.1f%% (%.1f s)",
        label_text, 100 * rates["genuine_accept_rate"]["rate"], 100 * rates["revoked_rejected_rate"]["rate"],
        100 * rates["reissued_accept_rate"]["rate"], 100 * rates["old_token_rejected_rate"]["rate"], watch.seconds,
    )
    return common.read_json(summary_path)
