"""C05 — E1: anatomia das falhas do open-iris e erros de A por condição de captura, sem rodar o open-iris.

**COMPLEMENTAR, post hoc.** A especificação, que este módulo implementa sem mudar nenhuma definição, é
``docs/registros/plano_analises_complementares_20261119/C05_e1_falhas.md``; o plano fechado é
``docs/registros/plano_analises_complementares_20261119.md`` (seções 1, 3, 5.1 e 5.2) e os parâmetros ficam na
seção ``e1_falhas`` de ``configs/complementar.yaml``.

Cada função que implementa uma definição numerada da especificação traz o número na docstring
("Definição 13"). O módulo:

* não roda o open-iris nem o ambiente ``.venv-openiris`` (o ``contouring.py`` do pacote é lido só como texto,
  para prender pelo SHA-256 o trecho citado no rascunho da nota, definição 32);
* não abre nem grava imagem; do Thousand lê só o cache numérico 150 × 150 (``numpy.load(mmap_mode="r")``),
  para calcular q (definição 13);
* calcula tudo em memória (:func:`calcular`) e só depois grava (:func:`gravar`): os 13 controles de
  regressão da especificação rodam antes de qualquer número novo ir para o disco, e um controle que falha
  para a execução (``Execucao.controle``).

Execução oficial (cópia congelada, um processo, sem outra carga)::

    VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 \\
        scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.complementar.e1_falhas \\
        --config configs/full.yaml

Rascunho (não é resultado)::

    nice -n 10 .venv/bin/python -m irisauth.experiments.complementar.e1_falhas --config configs/full.yaml \\
        --rascunho <pasta> --folds 0
"""
from __future__ import annotations

import gc
import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from irisauth.baseline.codes import failure_rows, load_codes
from irisauth.config import cli_errors, load_config, setup_logging
from irisauth.data import layout
from irisauth.experiments.complementar import comum
from irisauth.metrics import biometric, bootstrap
from irisauth.models.augment import content_box

log = logging.getLogger("irisauth.experiments.complementar.e1_falhas")

MODULO = "e1_falhas"
BLOCO = 5
DESCRICAO = "C05 — E1: anatomia das falhas do open-iris e erros de A por condição de captura"
SISTEMA_A, SISTEMA_R, SISTEMA_B = "cnn", "resnet50", "openiris"
NOME_BASE = {"thousand": "Thousand", "interval": "Interval", "lamp": "Lamp"}
NOME_SISTEMA = {SISTEMA_A: "A (CNN)", SISTEMA_R: "ResNet50 (exploratória)", SISTEMA_B: "B (open-iris)"}
ESTADOS = (0, 1, 2)
TODOS = "todos"
AGREGADO = "agregado"
SUBPASTA_INSPECAO = "inspecao"
NOME_CURVA = {
    "A_q_apriori": "A, ordem q, limiar a priori",
    "A_q_recalibrado": "A, ordem q, limiar recalibrado no teste",
    "A_ordemB_recalibrado": "A, ordem B, limiar recalibrado no teste",
    "B_ordemB_recalibrado": "B, ordem B, limiar recalibrado no teste",
}
FRASES_FIXAS = {
    "a": "A falha de extração zero de A não é medida de robustez: A não tem etapa de controle de qualidade e "
         "produz template para qualquer imagem, inclusive as que B recusa.",
    "b": "As medianas dos campos de qualidade do open-iris descrevem só as imagens em que B gerou template.",
    "c": "Associação entre a falha de B e propriedades da imagem não identifica a causa física; óculos, reflexos, "
         "iluminação ou foco seguem como hipótese até a inspeção do autor, e a base não tem rótulo de óculos.",
    "d": "q é uma medida de nitidez e contraste da entrada de A, escolhida antes do cálculo; não é a medida de "
         "qualidade de nenhum dos dois sistemas, outra medida poderia dar outra curva, e a relação de uma medida "
         "parecida (lapvar em resolução cheia) com a falha de B já tinha sido vista.",
    "e": "Quadros da mesma sessão não substituem nova sessão de captura.",
    "f": "Os intervalos são marginais, de 95%, sem correção para comparações múltiplas; o bloco produziu {n} "
         "intervalos e designou 14 resultados principais antes do cálculo.",
}
FRASE_F16 = ("a F16 pré-registrada continua sendo a sensibilidade registrada; as faixas e os blocos são "
             "complementares")
FRASE_D1 = ("nenhum ponto da curva é critério de decisão nem substitui a política de par sem escore registrada "
            "(D1)")
FRASE_OCULOS = ("o manifesto do Thousand não traz rótulo de óculos nem de sessão, e a hipótese de óculos ou "
                "reflexos não pode ser testada com os dados do repositório")
MARCA_NAO_CONFERIDO = "[NÃO CONFERIDO: ler o cartão do modelo antes de citar]"


def _agora() -> str:
    return time.strftime("%H:%M:%S")


def _fracao(num: float, den: float) -> float:
    return float(num) / float(den) if den else float("nan")


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produto de matrizes sem os avisos espúrios do Accelerate (ver ``bootstrap._matmul``), com resultado finito."""
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("produto de matrizes com resultado não finito")
    return out


def _razao_vetor(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _teto_exato(p: float, n: int) -> int:
    """⌈p · n⌉ em aritmética exata (p decimal, como no YAML)."""
    return int(math.ceil(Fraction(str(p)) * int(n)))


# =============================================================================
# Incerteza: grandezas com réplicas, contrastes e agregação (definição 7 e seção "Incerteza")
# =============================================================================

@dataclass
class Grandeza:
    """Estimativa pontual (de um fold ou agregada) e as réplicas do bootstrap por indivíduo.

    ``com_ic`` é a regra dos 30 ("Poucos agrupamentos"); ``replicas`` é ``None`` quando a grandeza não tem
    bootstrap. Réplicas ``NaN`` são as de denominador zero (descartadas no intervalo).
    """

    valor: float
    replicas: np.ndarray | None = None
    com_ic: bool = True
    motivo_sem_ic: str = ""


def regra_dos_30(n_individuos: int, minimo: int) -> tuple[bool, str]:
    """"Poucos agrupamentos": intervalo só com pelo menos ``minimo`` indivíduos distintos."""
    ok = int(n_individuos) >= int(minimo)
    return ok, ("" if ok else f"menos de {int(minimo)} indivíduos ({int(n_individuos)})")


def _juntar_motivos(*gs: Grandeza) -> tuple[bool, str]:
    com = all(g.com_ic for g in gs)
    motivos = [g.motivo_sem_ic for g in gs if g.motivo_sem_ic]
    if com:
        return True, ""
    return False, "; ".join(dict.fromkeys(motivos)) or "parcela sem IC"


def diferenca(a: Grandeza, b: Grandeza) -> Grandeza:
    """Contraste ``a − b``; a réplica do contraste é a diferença das réplicas (pareado por indivíduo).

    Só recebe intervalo se as duas parcelas recebem ("Poucos agrupamentos").
    """
    reps = None if a.replicas is None or b.replicas is None else a.replicas - b.replicas
    com, motivo = _juntar_motivos(a, b)
    return Grandeza(float(a.valor) - float(b.valor), reps, com, motivo)


def razao(a: Grandeza, b: Grandeza) -> Grandeza:
    """Razão ``a / b`` de um fold (``NaN`` com denominador zero)."""
    valor = float(a.valor) / float(b.valor) if b.valor != 0 and np.isfinite(b.valor) else float("nan")
    reps = None if a.replicas is None or b.replicas is None else _razao_vetor(a.replicas, b.replicas)
    com, motivo = _juntar_motivos(a, b)
    return Grandeza(valor, reps, com, motivo)


def agregar_media(gs: Sequence[Grandeza]) -> Grandeza:
    """Definição 7: agregado = média dos folds; a réplica b do agregado é a média das réplicas b dos folds.

    Uma réplica agregada só é válida se for válida em todos os folds (``NaN`` propaga), e o agregado só
    recebe intervalo se todos os folds recebem.
    """
    gs = list(gs)
    if not gs:
        return Grandeza(float("nan"), None, False, "nenhum fold")
    valor = float(np.mean([g.valor for g in gs]))
    reps = None
    if all(g.replicas is not None for g in gs):
        reps = np.vstack([g.replicas for g in gs]).mean(axis=0)
    com = all(g.com_ic for g in gs)
    return Grandeza(valor, reps, com, "" if com else "algum fold sem IC")


def agregar_razao(nums: Sequence[Grandeza], dens: Sequence[Grandeza]) -> Grandeza:
    """Definição 7: razão agregada = razão das médias dos folds (ρ = média numerador / média denominador).

    A réplica b é calculada da mesma forma; a média das razões por fold não é usada.
    """
    num = agregar_media(nums)
    den = agregar_media(dens)
    return razao(num, den)


def intervalo(g: Grandeza, nivel: float) -> tuple[float, float, int | None]:
    """IC percentil (``bootstrap.percentile_ci``, que ignora réplicas ``NaN``) e o número de réplicas válidas."""
    if g.replicas is None:
        return float("nan"), float("nan"), None
    n_validas = int(np.isfinite(g.replicas).sum())
    if not g.com_ic or n_validas == 0:
        return float("nan"), float("nan"), n_validas
    lo, hi = bootstrap.percentile_ci(g.replicas, nivel)
    return lo, hi, n_validas


class Reamostragem:
    """Multiplicidades ``M_k`` de um fold e as somas ponderadas da seção "Pesos".

    O genuíno do indivíduo s pesa ``m_s``; o impostor entre s e t pesa ``m_s · m_t``. Uma taxa num limiar
    fixo é a razão das somas ponderadas (o que equivale a ``fnmr_at_threshold``/``fmr_at_threshold`` com
    ``weights``; conferido nos testes).
    """

    def __init__(self, multiplicidades: np.ndarray, bloco: int = 128) -> None:
        self.M = np.ascontiguousarray(multiplicidades, dtype=np.float64)
        self.n_replicas, self.n_individuos = self.M.shape
        self.tri_a, self.tri_b = np.triu_indices(self.n_individuos, k=1)
        self._bloco = int(bloco)

    def massa_genuina(self, contagens: np.ndarray) -> np.ndarray:
        """``contagens`` (S,) ou (S, c) por indivíduo → massa ponderada (R,) ou (R, c)."""
        return _matmul(self.M, np.asarray(contagens, dtype=np.float64))

    def massa_impostora(self, contagens: np.ndarray) -> np.ndarray:
        """``contagens`` (P,) ou (P, c) por par de indivíduos (ordem de ``triu_indices``) → (R,) ou (R, c)."""
        c = np.asarray(contagens, dtype=np.float64)
        partes = []
        for r0 in range(0, self.n_replicas, self._bloco):
            Mb = self.M[r0:r0 + self._bloco]
            W = Mb[:, self.tri_a] * Mb[:, self.tri_b]
            partes.append(_matmul(W, c))
        return np.concatenate(partes, axis=0)


def indice_par_de_individuos(lo: np.ndarray, hi: np.ndarray, n: int) -> np.ndarray:
    """Índice do par não ordenado (lo < hi) na ordem de ``numpy.triu_indices(n, 1)``."""
    lo = np.asarray(lo, dtype=np.int64)
    hi = np.asarray(hi, dtype=np.int64)
    return (lo * n - (lo * (lo + 1)) // 2 + (hi - lo - 1)).astype(np.int32)


def taxa_ponderada(erros: np.ndarray, totais: np.ndarray, reamostragem: Reamostragem | None, *,
                   impostores: bool = False, n_individuos: int = 0, minimo: int = 30) -> Grandeza:
    """Taxa num limiar fixo (FNMR, FMR ou fração) por contagens por indivíduo (ou por par de indivíduos).

    Estimativa pontual = Σ erros / Σ totais (pesos 1); réplica b = Σ w_b · erros / Σ w_b · totais, com os
    pesos da seção "Pesos". Réplica de denominador zero = ``NaN``.
    """
    e = np.asarray(erros, dtype=np.float64)
    t = np.asarray(totais, dtype=np.float64)
    valor = _fracao(e.sum(), t.sum())
    if reamostragem is None:
        return Grandeza(valor, None, False, "sem réplicas")
    pilha = np.stack([e, t], axis=1)
    massa = reamostragem.massa_impostora(pilha) if impostores else reamostragem.massa_genuina(pilha)
    com, motivo = regra_dos_30(n_individuos, minimo)
    return Grandeza(valor, _razao_vetor(massa[:, 0], massa[:, 1]), com, motivo)


def _grandeza_de_estimativa(est: bootstrap.Estimate, n_individuos: int, minimo: int) -> Grandeza:
    com, motivo = regra_dos_30(n_individuos, minimo)
    return Grandeza(float(est.estimate), np.asarray(est.samples, dtype=np.float64), com, motivo)


# =============================================================================
# Convenções do bloco (definições 1 a 6)
# =============================================================================

def identificar(image_ids: Sequence[str]) -> dict[str, np.ndarray]:
    """Definição 1: indivíduo e lado (``comum.sujeito_e_olho``), índice de quadro f (``comum.indice_de_quadro``)
    e olho = (indivíduo, lado)."""
    individuo, lado, _ = comum.sujeito_e_olho(image_ids)
    indice = comum.indice_de_quadro(image_ids)
    olho = np.char.add(np.char.add(individuo.astype(str), "/"), lado.astype(str))
    return {"individuo": individuo.astype(str), "lado": lado.astype(str), "olho": olho, "indice": indice}


def ok_das_imagens(ids_codigos: Sequence[str], ok_codigos: np.ndarray, ids: Sequence[str]) -> tuple[np.ndarray, int]:
    """Definição 2: ``ok`` de ``codes.npz`` buscado pelo ``image_id``. Devolve ``(ok, n_ausentes)``.

    Uma imagem ausente fica com ``ok`` falso e é contada; quem chama para a execução se houver ausentes.
    """
    base = np.asarray(ids_codigos).astype(str)
    alvo = np.asarray(ids).astype(str)
    ordem = np.argsort(base, kind="stable")
    ordenados = base[ordem]
    pos = np.clip(np.searchsorted(ordenados, alvo), 0, max(len(ordenados) - 1, 0))
    achou = ordenados[pos] == alvo if len(ordenados) else np.zeros(len(alvo), dtype=bool)
    ok = np.zeros(len(alvo), dtype=bool)
    ok[achou] = np.asarray(ok_codigos, dtype=bool)[ordem[pos[achou]]]
    return ok, int((~achou).sum())


def estado_b(ok_imagens: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
    """Definição 2: estado do par = número de imagens do par sem template em B (0, 1 ou 2)."""
    falha = ~np.asarray(ok_imagens, dtype=bool)
    return falha[idx_a].astype(np.int8) + falha[idx_b].astype(np.int8)


def erro_genuino(escore: np.ndarray, limiar: float, politica: str = "reject") -> np.ndarray:
    """Definição 3: falsa não correspondência (escore < t). Com ``reject``, o genuíno sem escore é erro.

    Com ``omit`` o genuíno sem escore não é erro, mas também não entra no denominador (quem chama o retira).
    """
    s = np.asarray(escore, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        err = s < float(limiar)
    if politica == "reject":
        err = err | np.isnan(s)
    return err


def aceite_impostor(escore: np.ndarray, limiar: float) -> np.ndarray:
    """Definição 3: falsa correspondência (escore ≥ t); o impostor sem escore nunca é aceito."""
    s = np.asarray(escore, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return (s >= float(limiar)) & ~np.isnan(s)


def mascarar_pares_em_comum(escore: np.ndarray, escore_b: np.ndarray) -> np.ndarray:
    """Definição 4: o escore vira ``NaN`` onde B não tem escore (avaliado depois com ``omit``)."""
    return np.where(np.isnan(np.asarray(escore_b)), np.nan, np.asarray(escore, dtype=np.float64))


def limiar_recalibrado(genuinos: np.ndarray, impostores: np.ndarray, alvo: float, politica: str) -> float:
    """Definição 5(b): ``biometric.threshold_at_fmr(genuínos, impostores, alvo, política)["threshold"]``."""
    return float(biometric.threshold_at_fmr(genuinos, impostores, float(alvo), politica)["threshold"])


# =============================================================================
# C05.1 Taxonomia das falhas de B (definições 8 a 11)
# =============================================================================

def normalizar_mensagem(mensagem: str, regex: str, marcador: str) -> str:
    """Definição 8: troca cada número da mensagem pelo marcador (``re.sub`` com ``taxonomia.regex_numero``)."""
    return re.sub(regex, marcador, str(mensagem))


def tabela_mensagens(base: str, ok: np.ndarray, origem: np.ndarray, etapa: np.ndarray, tipo: np.ndarray,
                     mensagem: np.ndarray, regex: str, marcador: str) -> list[dict]:
    """Definição 8: falhas por (origem, etapa, tipo, mensagem normalizada), com o exemplo lexicográfico.

    Linhas em ordem de número de falhas decrescente e depois pela chave (quem chama junta as bases na ordem
    Thousand, Interval, Lamp).
    """
    falha = ~np.asarray(ok, dtype=bool)
    n_imagens = int(len(falha))
    grupos: dict[tuple[str, str, str, str], list[str]] = {}
    for o, e, t, m in zip(origem[falha], etapa[falha], tipo[falha], mensagem[falha]):
        chave = (str(o), str(e), str(t), normalizar_mensagem(str(m), regex, marcador))
        grupos.setdefault(chave, []).append(str(m))
    linhas = []
    for chave, msgs in sorted(grupos.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        exatas = sorted(set(msgs))
        linhas.append({
            "base": base, "origem": chave[0], "etapa": chave[1], "tipo": chave[2],
            "mensagem_normalizada": chave[3], "mensagem_exemplo": exatas[0], "n": len(msgs),
            "n_mensagens_exatas": len(exatas), "n_imagens": n_imagens, "taxa": len(msgs) / n_imagens,
        })
    return linhas


def tabela_por_indice(base: str, indice: np.ndarray, ok: np.ndarray, origem: np.ndarray,
                      lote_piloto: np.ndarray | None = None) -> list[dict]:
    """Definição 9: por índice f, imagens, falhas, taxa, falhas por origem e (Thousand) falhas no lote do piloto."""
    falha = ~np.asarray(ok, dtype=bool)
    linhas = []
    for f in sorted(set(int(v) for v in indice)):
        sel = indice == f
        n = int(sel.sum())
        nf = int((sel & falha).sum())
        linhas.append({
            "base": base, "indice": f, "n_imagens": n, "n_falhas": nf, "taxa": _fracao(nf, n),
            "n_algoritmo": int((sel & falha & (origem == "algoritmo")).sum()),
            "n_validador": int((sel & falha & (origem == "validador")).sum()),
            "n_lote_piloto": None if lote_piloto is None else int((sel & falha & lote_piloto).sum()),
        })
    return linhas


def tabela_por_lado(base: str, lado: np.ndarray, ok: np.ndarray) -> list[dict]:
    """Definição 9: por lado do olho (L, R), imagens, falhas e taxa."""
    falha = ~np.asarray(ok, dtype=bool)
    linhas = []
    for s in sorted(set(str(v) for v in lado)):
        sel = lado == s
        n, nf = int(sel.sum()), int((sel & falha).sum())
        linhas.append({"base": base, "lado": s, "n_imagens": n, "n_falhas": nf, "taxa": _fracao(nf, n)})
    return linhas


def codificar(valores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Códigos 0..U−1 em ordem crescente do valor (texto): ``(únicos, código de cada elemento)``."""
    unicos, codigos = np.unique(np.asarray(valores).astype(str), return_inverse=True)
    return unicos, codigos.astype(np.int64)


def histograma_unidades(base: str, unidade: str, codigo_unidade: np.ndarray, falha: np.ndarray) -> list[dict]:
    """Definição 10: histograma conjunto de (n, k) por unidade (olho ou indivíduo).

    n = imagens da unidade, k = imagens dela sem template. Para cada n observado entram todos os k de 0 até o
    máximo de k observado na base (k ≤ n), inclusive os de contagem zero.
    """
    n_u = np.bincount(codigo_unidade)
    k_u = np.bincount(codigo_unidade, weights=np.asarray(falha, dtype=np.float64)).astype(np.int64)
    k_max = int(k_u.max()) if k_u.size else 0
    linhas = []
    for n in sorted(set(int(v) for v in n_u)):
        for k in range(0, min(n, k_max) + 1):
            linhas.append({"base": base, "unidade": unidade, "n_imagens_da_unidade": n, "k": k,
                           "n_unidades": int(((n_u == n) & (k_u == k)).sum())})
    return linhas


def parcela_topo(contagens: np.ndarray, p: float) -> float:
    """Definições 10 e 25: S(p), fração do total nas ⌈p · I⌉ unidades com mais ocorrências (I = todas)."""
    c = np.sort(np.asarray(contagens, dtype=np.float64))[::-1]
    total = c.sum()
    if total <= 0:
        return float("nan")
    k = _teto_exato(p, c.size)
    return float(c[:k].sum() / total)


def n50(contagens: np.ndarray) -> float:
    """Definições 10 e 25: menor número de unidades cujas ocorrências somam pelo menos metade do total."""
    c = np.sort(np.asarray(contagens, dtype=np.float64))[::-1]
    total = c.sum()
    if total <= 0:
        return float("nan")
    return float(int(np.searchsorted(2.0 * np.cumsum(c), total, side="left")) + 1)


def concordancia_no_olho(falhas_por_olho: np.ndarray, imagens_por_olho: np.ndarray) -> float:
    """Definição 10: κ = Σ_c f_c(f_c − 1) / Σ_c f_c(n_c − 1) (não é o kappa de Cohen)."""
    f = np.asarray(falhas_por_olho, dtype=np.float64)
    n = np.asarray(imagens_por_olho, dtype=np.float64)
    den = float(np.sum(f * (n - 1.0)))
    return float(np.sum(f * (f - 1.0)) / den) if den > 0 else float("nan")


def estatisticas_falhas(falha: np.ndarray, cod_individuo: np.ndarray, n_individuos: int, cod_olho: np.ndarray,
                        n_olhos: int, parcelas: Sequence[float]) -> dict[str, float]:
    """Definição 10: S(p) para cada p, n50, olhos com falha, κ e olhos com todas as imagens sem template."""
    w = np.asarray(falha, dtype=np.float64)
    por_ind = np.bincount(cod_individuo, weights=w, minlength=n_individuos)
    por_olho = np.bincount(cod_olho, weights=w, minlength=n_olhos)
    n_olho = np.bincount(cod_olho, minlength=n_olhos)
    out = {f"parcela_topo_{p:.2f}": parcela_topo(por_ind, p) for p in parcelas}
    out["n50"] = n50(por_ind)
    out["olhos_com_falha"] = float((por_olho > 0).sum())
    out["concordancia_no_olho"] = concordancia_no_olho(por_olho, n_olho)
    out["olhos_todas_sem_template"] = float(((por_olho == n_olho) & (n_olho > 0)).sum())
    return out


def estratos_de_permutacao(image_ids: np.ndarray, estrato: np.ndarray | None) -> list[np.ndarray]:
    """Definições 11 e 26: posições de cada estrato, estratos em ordem crescente e, dentro deles, a ordem dada.

    Na definição 11 a ordem dentro do estrato é a de ``image_id``; sem estrato (Interval e Lamp), um único
    estrato com a base inteira.
    """
    ordem = np.argsort(np.asarray(image_ids).astype(str), kind="stable")
    if estrato is None:
        return [ordem]
    e = np.asarray(estrato)[ordem]
    return [ordem[e == v] for v in np.unique(e)]


def permutar(rotulos: np.ndarray, estratos: Sequence[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Definições 11 e 26: em cada estrato, na ordem dada, ``rótulos_do_estrato[rng.permutation(n_estrato)]``."""
    novo = np.array(rotulos, copy=True)
    for idx in estratos:
        lab = rotulos[idx]
        novo[idx] = lab[rng.permutation(idx.size)]
    return novo


def violacoes_de_total(original: np.ndarray, permutado: np.ndarray, estratos: Sequence[np.ndarray]) -> int:
    """Controle 13: número de estratos em que a permutação mudou o total."""
    return int(sum(float(original[idx].sum()) != float(permutado[idx].sum()) for idx in estratos))


def referencia_permutacao_falhas(falha: np.ndarray, estratos: Sequence[np.ndarray], rng: np.random.Generator,
                                 n_permutacoes: int, cod_individuo: np.ndarray, n_individuos: int,
                                 cod_olho: np.ndarray, n_olhos: int, parcela: float) -> tuple[dict[str, np.ndarray], int]:
    """Definição 11: S(10%), olhos com falha e κ em cada uma das permutações; devolve também as violações."""
    w = np.asarray(falha, dtype=np.float64)
    n_olho = np.bincount(cod_olho, minlength=n_olhos)
    out = {"parcela": np.empty(n_permutacoes), "olhos": np.empty(n_permutacoes), "kappa": np.empty(n_permutacoes)}
    violacoes = 0
    for p in range(int(n_permutacoes)):
        novo = permutar(w, estratos, rng)
        violacoes += violacoes_de_total(w, novo, estratos)
        por_ind = np.bincount(cod_individuo, weights=novo, minlength=n_individuos)
        por_olho = np.bincount(cod_olho, weights=novo, minlength=n_olhos)
        out["parcela"][p] = parcela_topo(por_ind, parcela)
        out["olhos"][p] = float((por_olho > 0).sum())
        out["kappa"][p] = concordancia_no_olho(por_olho, n_olho)
    return out, violacoes


def percentis_referencia(valores: np.ndarray, percentis: Sequence[float]) -> list[float]:
    """Definições 11 e 26: ``numpy.percentile(..., [2.5, 50, 97.5])``, método linear."""
    v = np.asarray(valores, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float("nan")] * len(percentis)
    return [float(x) for x in np.percentile(v, list(percentis), method="linear")]


def posicao_na_faixa(observado: float, ref_inf: float, ref_sup: float) -> str:
    """Leitura prevista: ``acima`` (> 97,5%), ``abaixo`` (< 2,5%) ou ``dentro`` da faixa de permutação."""
    valores = [float("nan") if v is None else float(v) for v in (observado, ref_inf, ref_sup)]
    if not all(np.isfinite(v) for v in valores):
        return "sem_referencia"
    observado, ref_inf, ref_sup = valores
    if observado > ref_sup:
        return "acima"
    if observado < ref_inf:
        return "abaixo"
    return "dentro"


# =============================================================================
# C05.2 Medidas de qualidade e propriedades da imagem (definições 12 a 14)
# =============================================================================

def _quantis(valores: np.ndarray, quantis: Sequence[float]) -> list[float]:
    v = np.asarray(valores, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float("nan")] * len(quantis)
    return [float(x) for x in np.quantile(v, list(quantis), method="linear")]


def tabela_qualidade(base: str, indice: np.ndarray, ok: np.ndarray, campos: Mapping[str, np.ndarray],
                     por_indice: bool, quantis: Sequence[float]) -> list[dict]:
    """Definição 12: valores finitos, mediana e quantis de 25% e 75% nas imagens com template.

    Por índice f no Thousand; sem separar por índice no Interval e no Lamp. ``n_falhas_com_valor`` é o número
    de imagens SEM template com valor finito (no Thousand, o do índice da linha; o da base é a soma).
    """
    ok = np.asarray(ok, dtype=bool)
    q25, q50, q75 = quantis
    estratos: list[tuple[Any, np.ndarray]]
    if por_indice:
        estratos = [(int(f), indice == f) for f in sorted(set(int(v) for v in indice))]
    else:
        estratos = [(TODOS, np.ones(len(ok), dtype=bool))]
    linhas = []
    for nome, valores in campos.items():
        v = np.asarray(valores).astype(np.float64)
        finito = np.isfinite(v)
        for f, sel in estratos:
            com = sel & ok
            med = _quantis(v[com], [q25, q50, q75])
            linhas.append({
                "base": base, "indice": f, "campo": nome, "n_com_template": int(com.sum()),
                "n_finitos": int((com & finito).sum()), "mediana": med[1], "q25": med[0], "q75": med[2],
                "n_falhas_com_valor": int((sel & ~ok & finito).sum()),
            })
    return linhas


def laplaciano_interior(x: np.ndarray) -> np.ndarray:
    """Definição 13: L(r, c) = x(r−1, c) + x(r+1, c) + x(r, c−1) + x(r, c+1) − 4·x(r, c).

    Só nos pixels do recorte cujos quatro vizinhos ficam dentro dele (``[..., 1:-1, 1:-1]``); aceita um lote
    ``(..., h, w)``.
    """
    x = np.asarray(x, dtype=np.float64)
    return (x[..., :-2, 1:-1] + x[..., 2:, 1:-1] + x[..., 1:-1, :-2] + x[..., 1:-1, 2:]
            - 4.0 * x[..., 1:-1, 1:-1])


def medida_q(imagens: np.ndarray, caixa: Sequence[int]) -> np.ndarray:
    """Definição 13: q = ``numpy.var(L, ddof=0)`` do laplaciano no interior da caixa de conteúdo.

    ``imagens`` é um lote ``(B, H, W)`` em níveis de cinza (convertido para float64); ``caixa`` =
    ``(x0, y0, x1, y1)`` com x1 e y1 exclusivos: o recorte é ``x[y0:y1, x0:x1]``.
    """
    x0, y0, x1, y1 = (int(v) for v in caixa)
    recorte = np.asarray(imagens)[:, y0:y1, x0:x1].astype(np.float64)
    L = laplaciano_interior(recorte)
    return np.array([np.var(L[i].ravel(), ddof=0) for i in range(L.shape[0])], dtype=np.float64)


def fora_da_caixa(altura: int, largura: int, caixa: Sequence[int]) -> np.ndarray:
    """Máscara ``(H, W)`` dos pixels fora da caixa de conteúdo (controle 9)."""
    x0, y0, x1, y1 = (int(v) for v in caixa)
    m = np.ones((altura, largura), dtype=bool)
    m[y0:y1, x0:x1] = False
    return m


def calcular_q_cache(cache: np.ndarray, caixas: np.ndarray, bloco: int, pad: int) -> tuple[np.ndarray, int]:
    """Definição 13 sobre o cache inteiro, em blocos de ``bloco`` imagens. Devolve ``(q, n_imagens_com_pixel
    fora da caixa diferente de pad)`` (controle 9)."""
    n, altura, largura = cache.shape
    q = np.empty(n, dtype=np.float64)
    violacoes = 0
    mascaras: dict[tuple[int, ...], np.ndarray] = {}
    for i0 in range(0, n, int(bloco)):
        i1 = min(n, i0 + int(bloco))
        lote = np.asarray(cache[i0:i1])
        cx = caixas[i0:i1]
        for caixa in {tuple(int(v) for v in c) for c in cx}:
            sel = np.flatnonzero(np.all(cx == np.asarray(caixa), axis=1))
            q[i0 + sel] = medida_q(lote[sel], caixa)
            m = mascaras.setdefault(caixa, fora_da_caixa(altura, largura, caixa))
            if m.any():
                violacoes += int((~np.all(lote[sel][:, m] == pad, axis=1)).sum())
        del lote
    return q, violacoes


def medianas_propriedades(base: str, variavel: str, v: np.ndarray, ok: np.ndarray, origem: np.ndarray,
                          indice: np.ndarray | None) -> list[dict]:
    """Definição 14: medianas nos grupos falha e sucesso (e por origem da falha), na base e, no Thousand, por f."""
    v = np.asarray(v, dtype=np.float64)
    finito = np.isfinite(v)
    falha = ~np.asarray(ok, dtype=bool)
    estratos: list[tuple[Any, np.ndarray]] = [(TODOS, np.ones(len(v), dtype=bool))]
    if indice is not None:
        estratos += [(int(f), indice == f) for f in sorted(set(int(x) for x in indice))]
    grupos = (("falha", falha), ("sucesso", ~falha), ("falha_algoritmo", falha & (origem == "algoritmo")),
              ("falha_validador", falha & (origem == "validador")))
    linhas = []
    for estrato, sel in estratos:
        for nome, g in grupos:
            m = sel & g & finito
            linhas.append({"base": base, "variavel": variavel, "estrato": estrato, "grupo": nome, "n": int(m.sum()),
                           "mediana": float(np.median(v[m])) if m.any() else float("nan")})
    return linhas


def auc_falha_sucesso(v: np.ndarray, falha: np.ndarray, cod_individuo: np.ndarray, n_individuos: int,
                      estrato: np.ndarray | None = None, multiplicidades: np.ndarray | None = None
                      ) -> tuple[float, np.ndarray | None, int]:
    """Definição 14: AUC_e = Σ_f Σ_{i∈F_f} Σ_{j∈S_f} K(v_i, v_j) / Σ_f |F_f|·|S_f|.

    K = 1 se v_i > v_j, ½ se iguais e 0 se v_i < v_j (i falha, j sucesso). Só entram estratos com ao menos uma
    falha e um sucesso; sem ``estrato``, a AUC global. Valores não finitos saem só desta variável. Nas
    réplicas, o par (i, j) pesa m_s(i)·m_s(j), e o denominador soma os mesmos pesos. Devolve
    ``(auc, réplicas, n_individuos_com_falha)``.
    """
    v = np.asarray(v, dtype=np.float64)
    finito = np.isfinite(v)
    falha = np.asarray(falha, dtype=bool)
    I = int(n_individuos)
    H = np.zeros((I, I))
    D = np.zeros((I, I))
    rotulos = np.zeros(len(v), dtype=np.int64) if estrato is None else np.asarray(estrato)
    for s in np.unique(rotulos[finito]):
        F = np.flatnonzero(finito & falha & (rotulos == s))
        S = np.flatnonzero(finito & ~falha & (rotulos == s))
        if F.size == 0 or S.size == 0:
            continue
        vs = v[S]
        subj_s = cod_individuo[S]
        D += np.outer(np.bincount(cod_individuo[F], minlength=I), np.bincount(subj_s, minlength=I))
        for i in F:
            k = (v[i] > vs).astype(np.float64) + 0.5 * (v[i] == vs)
            H[cod_individuo[i]] += np.bincount(subj_s, weights=k, minlength=I)
    n_ind_falha = int(np.unique(cod_individuo[finito & falha]).size)
    den = D.sum()
    valor = float(H.sum() / den) if den > 0 else float("nan")
    if multiplicidades is None:
        return valor, None, n_ind_falha
    M = np.asarray(multiplicidades, dtype=np.float64)
    num = np.einsum("bs,bs->b", _matmul(M, H), M)
    dd = np.einsum("bs,bs->b", _matmul(M, D), M)
    return valor, _razao_vetor(num, dd), n_ind_falha


# =============================================================================
# C05.4 Índice de quadro (definições 20 a 23) e C05.6 descarte (definições 27 a 31)
# =============================================================================

def celulas(n_indices: int) -> list[tuple[int, int]]:
    """Definição 20: as células (i, j) com i < j, em ordem lexicográfica."""
    return [(i, j) for i in range(n_indices) for j in range(i + 1, n_indices)]


def celula_dos_genuinos(f_a: np.ndarray, f_b: np.ndarray, n_indices: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Definição 20: (i, j) = (menor, maior) índice de quadro do par e o código da célula (ordem lexicográfica).

    Um genuíno com i = j (ou fora de 0..n−1) recebe código −1.
    """
    i = np.minimum(f_a, f_b).astype(np.int64)
    j = np.maximum(f_a, f_b).astype(np.int64)
    n = int(n_indices)
    valido = (i < j) & (i >= 0) & (j < n)
    # posição lexicográfica de (i, j): soma das linhas anteriores + deslocamento na linha
    codigo = i * n - (i * (i + 1)) // 2 + (j - i - 1)
    return i, j, np.where(valido, codigo, -1)


def bloco_da_celula(i: int, j: int, iniciais: Sequence[int], finais: Sequence[int]) -> str:
    """Definição 20: ``iniciais`` (i e j até 4), ``finais`` (i e j a partir de 5) ou ``mistos``."""
    if iniciais[0] <= i and j <= iniciais[1]:
        return "iniciais"
    if finais[0] <= i and j <= finais[1]:
        return "finais"
    return "mistos"


def faixa_de_distancia(d: np.ndarray, faixas: Sequence[Sequence[int]]) -> np.ndarray:
    """Definição 23: índice da faixa de d = |i − j| ({1}, {2}, {3}, {4, 5}, {6 a 9}); −1 fora delas."""
    d = np.asarray(d)
    out = np.full(d.shape, -1, dtype=np.int64)
    for n, (lo, hi) in enumerate(faixas):
        out[(d >= lo) & (d <= hi)] = n
    return out


def nome_faixa(faixa: Sequence[int]) -> str:
    lo, hi = int(faixa[0]), int(faixa[1])
    return f"{{{lo}}}" if lo == hi else (f"{{{lo}, {hi}}}" if hi == lo + 1 else f"{{{lo} a {hi}}}")


def contraste_ajustado(n0: np.ndarray, e0: np.ndarray, n1: np.ndarray, e1: np.ndarray,
                       reamostragem: Reamostragem | None) -> tuple[Grandeza, int, np.ndarray]:
    """Definição 19: Δ₁ᵃ = Σ_c w_c [FNMR_c(1) − FNMR_c(0)] / Σ_c w_c.

    ``n*``/``e*`` são matrizes (células × indivíduos) de genuínos e de erros nos estados 0 e 1. Entram as
    células em que os dois estados têm genuínos na amostra observada; w_c = genuínos do estado 1 na célula.
    Nas réplicas, o conjunto de células é o observado, w_c^(b) = Σ_s m_s n_{c,s}(1), e uma célula em que um
    estado fica com massa zero sai da soma daquela réplica. Devolve ``(Δ₁ᵃ sem a regra dos 30, células
    excluídas, máscara das células incluídas)``.
    """
    N0, E0, N1, E1 = (np.asarray(x, dtype=np.float64) for x in (n0, e0, n1, e1))
    inclui = (N0.sum(axis=1) > 0) & (N1.sum(axis=1) > 0)
    excluidas = int((~inclui).sum())

    def delta(n0c, e0c, n1c, e1c, mascara):
        ok = mascara & (n0c > 0) & (n1c > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.where(ok, e1c / np.where(ok, n1c, 1.0) - e0c / np.where(ok, n0c, 1.0), 0.0)
        w = np.where(ok, n1c, 0.0)
        sw = w.sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(sw > 0, (w * d).sum(axis=-1) / np.where(sw > 0, sw, 1.0), np.nan)

    valor = float(delta(N0.sum(1), E0.sum(1), N1.sum(1), E1.sum(1), inclui))
    reps = None
    if reamostragem is not None:
        Mt = reamostragem.M
        reps = delta(_matmul(Mt, N0.T), _matmul(Mt, E0.T), _matmul(Mt, N1.T), _matmul(Mt, E1.T), inclui[None, :])
    return Grandeza(valor, reps), excluidas, inclui


def ordem_q(q: np.ndarray, image_ids: np.ndarray) -> np.ndarray:
    """Definição 27: O_q, q crescente com empate por ``image_id`` crescente."""
    return np.lexsort((np.asarray(image_ids).astype(str), np.asarray(q, dtype=np.float64)))


def ordem_b(q: np.ndarray, image_ids: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Definição 27: O_B, primeiro as imagens sem template em B (em O_q), depois as com template (em O_q)."""
    return np.lexsort((np.asarray(image_ids).astype(str), np.asarray(q, dtype=np.float64),
                       np.asarray(ok, dtype=bool)))


def n_descartadas(r: float, n_imagens: int) -> int:
    """Definição 28: n = ⌊r · N + 0,5⌋."""
    return int(math.floor(float(r) * int(n_imagens) + 0.5))


def posicoes_na_ordem(ordem: np.ndarray) -> np.ndarray:
    """Posição de cada imagem na ordem de descarte."""
    pos = np.empty(ordem.size, dtype=np.int32)
    pos[ordem] = np.arange(ordem.size, dtype=np.int32)
    return pos


def chave_de_descarte(pos: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
    """Definição 28: o par sai quando uma das imagens está entre as n primeiras: resta se min(pos) ≥ n."""
    return np.minimum(pos[idx_a], pos[idx_b])


def quartis_no_par(v: np.ndarray, quantis: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Definição 31: cortes c₁, c₂, c₃ (``numpy.quantile``, linear, sem peso) e o quartil de cada genuíno.

    Q1 é v ≤ c₁, Q2 c₁ < v ≤ c₂, Q3 c₂ < v ≤ c₃ e Q4 v > c₃.
    """
    cortes = np.quantile(np.asarray(v, dtype=np.float64), list(quantis), method="linear")
    return cortes, np.searchsorted(cortes, np.asarray(v, dtype=np.float64), side="left") + 1


def dif_abs_ln_q(q_a: np.ndarray, q_b: np.ndarray, piso: float) -> np.ndarray:
    """Definição 31: Δ_q = |ln q_a − ln q_b|, com q limitado por baixo ao piso antes do logaritmo."""
    return np.abs(np.log(np.maximum(q_a, piso)) - np.log(np.maximum(q_b, piso)))


# =============================================================================
# C05.8 Listas para a inspeção visual do autor (definições 33 a 35)
# =============================================================================

def alocar_inspecao(falhas_por_indice: Mapping[int, int], n_total: int, minimo: int = 1) -> dict[int, int]:
    """Definição 33: cada índice com falha recebe ``minimo``; o resto vai por maiores restos, proporcional a
    (falhas − 1), com empate de resto para o índice menor. Conta exata (frações)."""
    indices = sorted(int(f) for f, n in falhas_por_indice.items() if int(n) > 0)
    cotas = {f: int(minimo) for f in indices}
    resto = int(n_total) - int(minimo) * len(indices)
    if resto < 0:
        raise comum.ErroComplementar("mais índices com falha do que vagas na lista de inspeção")
    pesos = {f: int(falhas_por_indice[f]) - 1 for f in indices}
    soma = sum(pesos.values())
    if resto and soma <= 0:
        raise comum.ErroComplementar("sem falhas excedentes para distribuir na lista de inspeção")
    if resto:
        exatas = {f: Fraction(resto * pesos[f], soma) for f in indices}
        base = {f: int(math.floor(exatas[f])) for f in indices}
        sobra = resto - sum(base.values())
        ordem = sorted(indices, key=lambda f: (-(exatas[f] - base[f]), f))
        for f in ordem[:sobra]:
            base[f] += 1
        for f in indices:
            cotas[f] += base[f]
    return cotas


def sortear_por_indice(candidatos: Mapping[int, Sequence[str]], cotas: Mapping[int, int],
                       rng: np.random.Generator) -> dict[int, list[str]]:
    """Definição 33: em cada índice (ordem crescente), candidatos em ordem de ``image_id`` e
    ``rng.choice(n, size, replace=False)``; um único gerador. A execução para se a cota passar do disponível."""
    out: dict[int, list[str]] = {}
    for f in sorted(cotas):
        lista = sorted(str(x) for x in candidatos.get(f, []))
        if cotas[f] > len(lista):
            raise comum.ErroComplementar(
                f"a cota do índice {f} ({cotas[f]}) passa das imagens disponíveis ({len(lista)})")
        escolha = rng.choice(len(lista), size=int(cotas[f]), replace=False)
        out[f] = sorted(lista[int(i)] for i in escolha)
    return out


def lista_cega(falhas: Mapping[int, Sequence[str]], controles: Mapping[int, Sequence[str]],
               rng: np.random.Generator, prefixo: str) -> list[dict]:
    """Definição 34: falhas (índice, ``image_id``) seguidas dos controles na mesma ordem, embaralhadas por
    ``rng.permutation(n)``, com os códigos I001… nessa ordem."""
    itens = [("falha", f, i) for f in sorted(falhas) for i in falhas[f]]
    itens += [("controle", f, i) for f in sorted(controles) for i in controles[f]]
    perm = rng.permutation(len(itens))
    largura = max(3, len(str(len(itens))))
    return [{"codigo": f"{prefixo}{n + 1:0{largura}d}", "grupo": itens[j][0], "indice": itens[j][1],
             "image_id": itens[j][2]} for n, j in enumerate(perm)]


def ordenar_extremos(linhas: list[dict], n: int) -> list[dict]:
    """Definição 35: maior margem primeiro; empate por fold, ``image_id`` a e ``image_id`` b."""
    return sorted(linhas, key=lambda r: (-r["margem"], r["fold"], r["image_id_a"], r["image_id_b"]))[:int(n)]


# =============================================================================
# Leitura das entradas e controles 1, 2, 3, 7, 9, 10 e 11
# =============================================================================

@dataclass
class Base:
    """Uma base com os campos de ``codes.npz`` e a identificação das imagens (definição 1)."""

    nome: str
    ids: np.ndarray
    ok: np.ndarray
    origem: np.ndarray
    etapa: np.ndarray
    tipo: np.ndarray
    mensagem: np.ndarray
    extra: dict
    meta: dict
    ident: dict
    cod_individuo: np.ndarray | None = None
    individuos: np.ndarray | None = None
    cod_olho: np.ndarray | None = None
    olhos: np.ndarray | None = None
    codes: Any = None


def _txt(a: np.ndarray) -> np.ndarray:
    return np.asarray(a).astype(str)


def carregar_bases(ex: comum.Execucao, p: Mapping) -> dict[str, Base]:
    """Lê os três ``codes.npz`` (``load_codes``); os campos de qualidade chegam em ``IrisCodes.extra``."""
    ent = p["entradas"]
    out = {}
    for b in p["bases"]:
        codes = load_codes(ex.entrada(ent["codes"].format(base=b)))
        ids = _txt(codes.image_ids)
        base = Base(nome=b, ids=ids, ok=np.asarray(codes.ok, dtype=bool), origem=_txt(codes.error_kind),
                    etapa=_txt(codes.error_stage), tipo=_txt(codes.error_type), mensagem=_txt(codes.error),
                    extra={k: np.asarray(codes.extra[k]) for k in p["qualidade_openiris"]["campos"]},
                    meta=dict(codes.meta), ident=identificar(ids), codes=codes)
        base.individuos, base.cod_individuo = codificar(base.ident["individuo"])
        base.olhos, base.cod_olho = codificar(base.ident["olho"])
        out[b] = base
    return out



def controles_codes(ex: comum.Execucao, p: Mapping, bases: Mapping[str, Base]) -> None:
    """Controles 1, 2 e 11."""
    c = p["controles"]
    tol = float(c["tolerancia_taxas"])
    fonte1 = c["falhas_publicadas"]
    publicadas = comum.linhas_csv(ex.entrada(fonte1))
    l0, l1 = (int(v) for v in c["falhas_publicadas_linhas"])
    alvo = publicadas[l0 - 2:l1 - 1]  # linha 2 do arquivo = primeira linha de dados
    obtidas = [r for b in p["bases"] for r in failure_rows(bases[b].codes, b)]
    ex.controle("controle 1: número de linhas de falhas_openiris.csv reproduzidas", len(obtidas), len(alvo),
                fonte=f"{fonte1}, linhas {l0} a {l1}")
    for n, (o, e) in enumerate(zip(obtidas, alvo)):
        linha = l0 + n
        texto_o = "|".join(str(o[k]) for k in ("system", "dataset", "reason", "kind", "stage", "n_images", "count"))
        texto_e = "|".join(str(e[k]) for k in ("system", "dataset", "reason", "kind", "stage", "n_images", "count"))
        ex.controle(f"controle 1: falhas_openiris.csv linha {linha} (campos e contagens)", texto_o, texto_e,
                    fonte=f"{fonte1}, linha {linha}")
        ex.controle(f"controle 1: falhas_openiris.csv linha {linha} (taxa)", float(o["rate"]),
                    comum.numero(e["rate"]), tolerancia=tol, fonte=f"{fonte1}, linha {linha}")
    for b in p["bases"]:
        base = bases[b]
        esperado = int(c["n_falhas_por_base"][b])
        ex.controle(f"controle 1: total de falhas de {b}", int((~base.ok).sum()), esperado,
                    fonte="configs/complementar.yaml (n_falhas_por_base)")
        # controle 2
        caminho = p["entradas"]["falhas"].format(base=b)
        linhas = comum.linhas_csv(ex.entrada(caminho))
        falha = ~base.ok
        esperadas = list(zip(base.ids[falha], base.origem[falha], base.etapa[falha], base.tipo[falha],
                             base.mensagem[falha]))
        lidas = [(r["image_id"], r["error_kind"], r["error_stage"], r["error_type"], r["error"]) for r in linhas]
        ex.controle(f"controle 2: {b}: linhas de failures.csv", len(lidas), len(esperadas), fonte=caminho)
        diverg = sum(1 for x, y in zip(lidas, esperadas) if tuple(map(str, x)) != tuple(map(str, y)))
        ex.controle(f"controle 2: {b}: linhas de failures.csv diferentes de codes.npz (mesma ordem)", diverg, 0,
                    fonte=caminho)
        ex.controle(f"controle 2: {b}: meta.n_failed", int(base.meta.get("n_failed", -1)), int(falha.sum()),
                    fonte=p["entradas"]["codes"].format(base=b))
        ex.controle(f"controle 2: {b}: meta.n_images", int(base.meta.get("n_images", -1)), int(base.ok.size),
                    fonte=p["entradas"]["codes"].format(base=b))
        # controle 11
        est = c["estrutura_bases"][b]
        fonte11 = "docs/protocolo.md, seção 2 (configs/complementar.yaml, estrutura_bases)"
        ex.controle(f"controle 11: {b}: image_ids únicos", int(np.unique(base.ids).size), int(base.ids.size),
                    fonte=fonte11)
        ex.controle(f"controle 11: {b}: imagens", int(base.ids.size), int(est["n_imagens"]), fonte=fonte11)
        ex.controle(f"controle 11: {b}: indivíduos", int(base.individuos.size), int(est["n_individuos"]),
                    fonte=fonte11)
        ex.controle(f"controle 11: {b}: olhos", int(base.olhos.size), int(est["n_olhos"]), fonte=fonte11)
        f = base.ident["indice"]
        ex.controle(f"controle 11: {b}: menor índice", int(f.min()), int(est["indices"][0]), fonte=fonte11)
        ex.controle(f"controle 11: {b}: maior índice", int(f.max()), int(est["indices"][1]), fonte=fonte11)
        if "imagens_por_indice" in est:
            por_f = np.bincount(f - int(est["indices"][0]))
            ex.controle(f"controle 11: {b}: índices com {est['imagens_por_indice']} imagens",
                        int((por_f == int(est["imagens_por_indice"])).sum()),
                        int(est["indices"][1]) - int(est["indices"][0]) + 1, fonte=fonte11)
        if "imagens_por_olho" in est:
            por_olho = np.bincount(base.cod_olho)
            ex.controle(f"controle 11: {b}: olhos com {est['imagens_por_olho']} imagens",
                        int((por_olho == int(est["imagens_por_olho"])).sum()), int(base.olhos.size), fonte=fonte11)


def _contem(linha: str, texto: str) -> bool:
    """``texto`` na linha, sem dígito imediatamente antes (``0 imagens`` não casa com ``200 imagens``)."""
    return re.search(r"(?<![\d.,])" + re.escape(texto), linha) is not None


def controles_lote_piloto(ex: comum.Execucao, p: Mapping, th: Base) -> np.ndarray:
    """Controle 3; devolve a máscara das imagens do Thousand que estão no lote do piloto (definição 9)."""
    c = p["controles"]
    ent = p["entradas"]
    caminho = ex.entrada(ent["lote_piloto"])
    with np.load(caminho, allow_pickle=False) as d:
        ids_lote = _txt(d["image_ids"])
        ok_lote = np.asarray(d["ok"], dtype=bool)
        impressao = str(d["fingerprint"])
    n_lote = int(th.meta.get("n_images", 0)) - int(th.meta.get("images_processed_this_run", 0))
    ex.controle("controle 3: tamanho do lote do piloto = imagens − meta.images_processed_this_run", int(ids_lote.size),
                n_lote, fonte=ent["lote_piloto"])
    ex.controle("controle 3: image_ids do lote = primeiras linhas de codes.npz do Thousand",
                int(np.sum(ids_lote != th.ids[:ids_lote.size])) if ids_lote.size <= th.ids.size else -1, 0,
                fonte=ent["lote_piloto"])
    ex.controle("controle 3: ok do lote = ok de codes.npz", int(np.sum(ok_lote != th.ok[:ok_lote.size])), 0,
                fonte=ent["lote_piloto"])
    ex.controle("controle 3: fingerprint do lote = meta.fingerprint", impressao, str(th.meta.get("fingerprint")),
                fonte=ent["lote_piloto"])
    ex.controle("controle 3: meta.fingerprint", str(th.meta.get("fingerprint")), str(c["lote_piloto_fingerprint"]),
                fonte="configs/complementar.yaml")
    linhas = ex.entrada(ent["log_extracao"]).read_text(encoding="utf-8").splitlines()
    for numero, texto in sorted((int(k), str(v)) for k, v in c["log_extracao_linhas"].items()):
        conteudo = linhas[numero - 1] if numero <= len(linhas) else ""
        ex.controle(f"controle 3: extract.log, linha {numero} contém {texto!r}", _contem(conteudo, texto), True,
                    fonte=f"{ent['log_extracao']}, linha {numero}")
    ex.controle("controle 3: meta.images_processed_this_run", int(th.meta.get("images_processed_this_run", -1)),
                int(c["lote_piloto_imagens_processadas_na_extracao"]), fonte=p["entradas"]["codes"].format(base="thousand"))
    return np.isin(th.ids, ids_lote)


def controle_sementes(ex: comum.Execucao, p: Mapping, linhas_boot: list[dict]) -> list[int]:
    """Controle 7: ``fold_bootstrap_seeds(20261215, 5)`` = sementes esperadas = coluna ``bootstrap_seed``."""
    pb = p["bootstrap"]
    n_folds = layout.n_folds(ex.cfg)
    sementes = bootstrap.fold_bootstrap_seeds(int(pb["semente_e1"]), n_folds)
    ex.controle("controle 7: fold_bootstrap_seeds(semente do E1, n_folds)", json.dumps(sementes),
                json.dumps([int(s) for s in pb["sementes_por_fold_esperadas"]]), fonte="configs/complementar.yaml")
    # DESVIO DA ESPECIFICAÇÃO: o controle 7 diz "a coluna bootstrap_seed de bootstrap.csv", mas as linhas da análise
    # "joint" (modo conjunto, sensibilidade do E1) trazem a semente conjunta, igual em todos os folds, e não a do fold.
    # A conferência usa só as linhas das análises estratificadas por fold cujas réplicas este bloco reproduz
    # ("independent", que é a decisão do E1, e as do controle 6: F16 e pares em comum).
    analises = {"independent", *p["controles"]["analises_bootstrap"]}
    for k in p["folds"]:
        lidas = {r["bootstrap_seed"] for r in linhas_boot
                 if r["scope"] == f"fold{k}" and r["dataset"] == "thousand" and r["analysis"] in analises}
        ex.controle(f"controle 7: bootstrap_seed do fold {k} em bootstrap.csv", json.dumps(sorted(lidas)),
                    json.dumps([str(sementes[k])]), fonte=p["controles"]["bootstrap"])
    return sementes


def ler_cache_e_q(ex: comum.Execucao, p: Mapping, th: Base) -> dict:
    """Controles 9 e 12 e a medida q (definição 13)."""
    c = p["controles"]
    ent = p["entradas"]
    mq = p["medida_q"]
    cfg = ex.cfg
    meta_cache = ex.json_entrada(ent["cache_json"])
    npy = ex.entrada(ent["cache_npy"])
    sha_npy = comum.sha256_arquivo(npy)
    ex.controle("controle 9: SHA-256 do cache = npy_sha256 do JSON", sha_npy, str(meta_cache.get("npy_sha256")),
                fonte=ent["cache_json"])
    ex.controle("controle 9: SHA-256 do cache = valor fixado", sha_npy, str(c["cache_npy_sha256"]),
                fonte="configs/complementar.yaml")
    man_path = ex.entrada(ent["manifesto"])
    sha_man = comum.sha256_arquivo(man_path)
    ex.controle("controle 9: manifest_sha256 do JSON = SHA-256 do manifesto", str(meta_cache.get("manifest_sha256")),
                sha_man, fonte=ent["manifesto"])
    ex.controle("controle 9: meta.manifest_sha256 de codes.npz = SHA-256 do manifesto",
                str(th.meta.get("manifest_sha256")), sha_man, fonte=ent["codes"].format(base="thousand"))
    ex.controle("controle 9: SHA-256 do manifesto = valor fixado", sha_man, str(c["manifesto_thousand_sha256"]),
                fonte="configs/complementar.yaml")
    manifesto = comum.linhas_csv(man_path)
    ids_man = np.asarray([r["image_id"] for r in manifesto]).astype(str)
    ids_json = np.asarray(meta_cache.get("image_ids", [])).astype(str)
    for nome, outro in (("codes.npz", th.ids), ("manifesto", ids_man)):
        ex.controle(f"controle 9: número de image_ids do JSON = {nome}", int(ids_json.size), int(outro.size),
                    fonte=ent["cache_json"])
        ex.controle(f"controle 9: image_ids do JSON = {nome} (mesma ordem)",
                    int(np.sum(ids_json != outro)) if ids_json.size == outro.size else -1, 0, fonte=ent["cache_json"])
    altura, largura, pad = int(cfg.preprocess.height), int(cfg.preprocess.width), int(cfg.preprocess.pad_value)
    cache = np.load(npy, mmap_mode="r")
    ex.controle("controle 9: formato do cache", json.dumps(list(cache.shape)),
                json.dumps([int(ids_json.size), altura, largura]), fonte=ent["cache_npy"])
    ex.controle("controle 9: dtype do cache", str(cache.dtype), "uint8", fonte=ent["cache_npy"])
    ex.controle("controle 9: dtype no JSON", str(meta_cache.get("dtype")), "uint8", fonte=ent["cache_json"])
    ex.controle("controle 9: pad_value do JSON", int(meta_cache.get("pad_value", -1)), pad, fonte=ent["cache_json"])
    ex.controle("controle 9: pad_value = 255", pad, 255, fonte="configs/base.yaml (preprocess.pad_value)")
    larg = np.asarray([int(r["width"]) for r in manifesto])
    alt = np.asarray([int(r["height"]) for r in manifesto])
    w0, h0 = (int(v) for v in c["tamanho_imagens_thousand"])
    ex.controle(f"controle 9: imagens do manifesto com {w0} × {h0}", int(np.sum((larg == w0) & (alt == h0))),
                int(len(manifesto)), fonte=ent["manifesto"])
    caixa0 = content_box(w0, h0, altura, largura)
    ex.controle(f"controle 9: content_box({w0}, {h0}, {altura}, {largura})", json.dumps(list(caixa0)),
                json.dumps([int(v) for v in c["caixa_640x480"]]), fonte="irisauth.models.augment.content_box")
    caixas = np.asarray([content_box(int(w), int(h), altura, largura) for w, h in zip(larg, alt)], dtype=np.int64)
    log.info("%s calculando q em %d imagens do cache (blocos de %d)", _agora(), cache.shape[0],
             int(mq["bloco_leitura_imagens"]))
    q, violacoes = calcular_q_cache(cache, caixas, int(mq["bloco_leitura_imagens"]), pad)
    ex.controle("controle 9: imagens com pixel fora da caixa de conteúdo diferente de 255", violacoes, 0,
                fonte=ent["cache_npy"])
    # controle 12
    cq = c["conferencia_nucleo_q"]
    import cv2

    for i in range(int(cq["n_imagens"])):
        x0, y0, x1, y1 = (int(v) for v in caixas[i])
        recorte = np.asarray(cache[i], dtype=np.float64)[y0:y1, x0:x1]
        ref = cv2.Laplacian(recorte, cv2.CV_64F, ksize=1)[1:-1, 1:-1]
        q_ref = float(np.var(ref, ddof=0))
        ex.controle(f"controle 12: q da imagem {i} do cache contra cv2.Laplacian (tolerância relativa)",
                    float(q[i]), q_ref, tolerancia=float(cq["tolerancia_relativa"]) * abs(q_ref),
                    fonte="cv2.Laplacian(recorte, cv2.CV_64F, ksize=1)[1:-1, 1:-1]")
    n_interior = (int(caixa0[3]) - int(caixa0[1]) - 2) * (int(caixa0[2]) - int(caixa0[0]) - 2)
    ex.controle("definição 13: pixels do interior da caixa 640 × 480", n_interior,
                int(mq["interior_640x480"]["n_pixels"]), fonte="configs/complementar.yaml (medida_q)")
    del cache
    return {"q": q, "ids": ids_json, "caixas": caixas, "sha_cache": sha_npy, "sha_manifesto": sha_man,
            "manifesto": manifesto}


def ler_image_props(ex: comum.Execucao, p: Mapping, bases: Mapping[str, Base]) -> dict[str, dict[str, np.ndarray]]:
    """Controle 10; devolve, por base, as variáveis de ``image_props.csv`` alinhadas aos ``image_ids`` de codes."""
    c = p["controles"]
    ent = p["entradas"]
    caminho = ex.entrada(ent["image_props"])
    sha = comum.sha256_arquivo(caminho)
    ex.controle("controle 10: SHA-256 de image_props.csv", sha, str(c["image_props_sha256"]),
                fonte="configs/complementar.yaml")
    manifesto = ex.entrada(ent["manifesto_conferencias"]).read_text(encoding="utf-8").splitlines()
    numero = int(c["image_props_linha_manifesto"])
    partes = manifesto[numero - 1].split() if numero <= len(manifesto) else ["", ""]
    ex.controle(f"controle 10: MANIFESTO_SHA256.txt, linha {numero} (hash)", partes[0], sha,
                fonte=f"{ent['manifesto_conferencias']}, linha {numero}")
    ex.controle(f"controle 10: MANIFESTO_SHA256.txt, linha {numero} (arquivo)", partes[-1], ent["image_props"],
                fonte=f"{ent['manifesto_conferencias']}, linha {numero}")
    linhas = comum.linhas_csv(caminho)
    n_codes = sum(int(bases[b].ids.size) for b in p["bases"])
    ex.controle("controle 10: linhas de image_props.csv", len(linhas), int(c["image_props_linhas"]), fonte=ent["image_props"])
    ex.controle("controle 10: linhas de image_props.csv = imagens dos três codes.npz", len(linhas), n_codes,
                fonte=ent["image_props"])
    por_id = {r["image_id"]: r for r in linhas}
    ex.controle("controle 10: image_ids únicos em image_props.csv", len(por_id), len(linhas), fonte=ent["image_props"])
    variaveis = list(p["propriedades_imagem"]["variaveis"])
    out: dict[str, dict[str, np.ndarray]] = {}
    for b in p["bases"]:
        base = bases[b]
        ausentes = [i for i in base.ids if i not in por_id]
        ex.controle(f"controle 10: {b}: imagens de codes.npz ausentes de image_props.csv", len(ausentes), 0,
                    fonte=ent["image_props"])
        rows = [por_id[i] for i in base.ids]
        ok_txt = np.asarray([r["ok"] for r in rows])
        ex.controle(f"controle 10: {b}: ok de image_props.csv diferente de codes.npz",
                    int(np.sum(ok_txt != np.where(base.ok, "True", "False"))), 0, fonte=ent["image_props"])
        tipo_txt = np.asarray([r["error_type"] for r in rows]).astype(str)
        ex.controle(f"controle 10: {b}: error_type de image_props.csv diferente de codes.npz",
                    int(np.sum(tipo_txt != np.where(base.ok, "", base.tipo))), 0, fonte=ent["image_props"])
        frame = np.asarray([int(r["frame"]) for r in rows])
        ex.controle(f"controle 10: {b}: frame diferente de comum.indice_de_quadro",
                    int(np.sum(frame != base.ident["indice"])), 0, fonte=ent["image_props"])
        out[b] = {v: np.asarray([comum.numero(r[v]) for r in rows], dtype=np.float64) for v in variaveis}
    return out


def _ler_tabelas_de_controle(ex: comum.Execucao, p: Mapping) -> dict:
    c = p["controles"]
    met = comum.linhas_csv(ex.entrada(c["metricas_por_fold"]))
    boot = comum.linhas_csv(ex.entrada(c["bootstrap"]))
    vmet = comum.linhas_csv(ex.entrada(c["variantes_metricas"]))
    vboot = comum.linhas_csv(ex.entrada(c["variantes_bootstrap"]))
    falhas_extracao_path = ex.entrada(c["falhas_extracao"])
    linhas_fe = falhas_extracao_path.read_text(encoding="utf-8").splitlines()
    import csv as _csv

    cab = next(_csv.reader([linhas_fe[0]]))
    fe = {}
    for numero in c["falhas_extracao_linhas"]:
        valores = next(_csv.reader([linhas_fe[int(numero) - 1]]))
        fe[int(numero)] = dict(zip(cab, valores))
    return {
        "metricas": {(r["fold"], r["dataset"], r["system"], r["nan_policy"], r["metric"]): r for r in met},
        "bootstrap_linhas": boot,
        "bootstrap": {(r["scope"], r["dataset"], r["analysis"], r["nan_policy"], r["group"], r["metric"]): r
                      for r in boot},
        "variantes_metricas": {(r["variant"], r["fold"], r["dataset"], r["nan_policy"], r["metric"]): r for r in vmet},
        "variantes_bootstrap": {(r["variant"], r["scope"], r["dataset"], r["comparison"], r["nan_policy"], r["group"],
                                 r["metric"]): r for r in vboot},
        "falhas_extracao": fe,
    }


# =============================================================================
# C05.1 e C05.2 (as três bases)
# =============================================================================

def analisar_falhas(ex: comum.Execucao, p: Mapping, bases: Mapping[str, Base], lote: np.ndarray) -> dict:
    """C05.1: definições 8 a 11, com o controle 13 das permutações."""
    tx = p["taxonomia"]
    out: dict[str, list] = {"mensagens": [], "por_indice": [], "por_lado": [], "hist": [], "concentracao": []}
    estatisticas: dict[str, dict] = {}
    referencias: dict[str, dict] = {}
    n_perm = int(tx["n_permutacoes"])
    pcts = list(tx["percentis_referencia"])
    parcelas = [float(v) for v in tx["parcelas_topo"]]
    for b in p["bases"]:
        base = bases[b]
        out["mensagens"] += tabela_mensagens(b, base.ok, base.origem, base.etapa, base.tipo, base.mensagem,
                                             tx["regex_numero"], tx["marcador_numero"])
        out["por_indice"] += tabela_por_indice(b, base.ident["indice"], base.ok, base.origem,
                                               lote if b == "thousand" else None)
        out["por_lado"] += tabela_por_lado(b, base.ident["lado"], base.ok)
        falha = ~base.ok
        out["hist"] += histograma_unidades(b, "olho", base.cod_olho, falha)
        out["hist"] += histograma_unidades(b, "individuo", base.cod_individuo, falha)
        est = estatisticas_falhas(falha, base.cod_individuo, base.individuos.size, base.cod_olho, base.olhos.size,
                                  parcelas)
        estatisticas[b] = est
        estrato_nome = tx["estrato_permutacao"][b]
        estrato = base.ident["indice"] if estrato_nome == "indice_de_quadro" else None
        estratos = estratos_de_permutacao(base.ids, estrato)
        rng = comum.gerador(BLOCO, int(p["sementes"]["permutacao_falhas"][0]), int(p["codigo_base"][b]))
        log.info("%s permutações das falhas de %s (%d)", _agora(), b, n_perm)
        perm, viol = referencia_permutacao_falhas(falha, estratos, rng, n_perm, base.cod_individuo,
                                                  base.individuos.size, base.cod_olho, base.olhos.size, 0.10)
        ex.controle(f"controle 13: permutações das falhas de {b} conservam o total de cada estrato", viol, 0,
                    fonte="definição 11")
        referencias[b] = perm
        refs = {"parcela_topo_0.10": perm["parcela"], "olhos_com_falha": perm["olhos"],
                "concordancia_no_olho": perm["kappa"]}
        for nome, valor in est.items():
            r = refs.get(nome)
            pc = percentis_referencia(r, pcts) if r is not None else [None, None, None]
            out["concentracao"].append({
                "base": b, "estatistica": nome, "observado": valor, "ref_p025": pc[0], "ref_p50": pc[1],
                "ref_p975": pc[2], "n_permutacoes": n_perm if r is not None else None, "estrato": estrato_nome,
            })
        out["concentracao"].append({"base": b, "estatistica": "n_falhas", "observado": float(falha.sum()),
                                    "ref_p025": None, "ref_p50": None, "ref_p975": None, "n_permutacoes": None,
                                    "estrato": estrato_nome})
    out["estatisticas"] = estatisticas
    out["referencias"] = referencias
    return out


def analisar_qualidade(ex: comum.Execucao, p: Mapping, bases: Mapping[str, Base], props: Mapping[str, dict],
                       q: np.ndarray) -> dict:
    """C05.2: definições 12 e 14 (a definição 13 está em :func:`ler_cache_e_q`)."""
    pq = p["qualidade_openiris"]
    pp = p["propriedades_imagem"]
    pb = p["bootstrap"]
    minimo = int(pb["auc_imagens"]["min_individuos_com_falha_para_ic"])
    linhas_q, linhas_m, linhas_auc = [], [], []
    for b in p["bases"]:
        base = bases[b]
        linhas_q += tabela_qualidade(b, base.ident["indice"], base.ok, base.extra, b == pq["por_indice_so_em"],
                                     list(pq["quantis"]))
        variaveis = dict(props[b])
        if b == "thousand" and pp["incluir_q_thousand"]:
            variaveis["q"] = q
        falha = ~base.ok
        I = int(base.individuos.size)
        M = bootstrap.draw_multiplicities(I, int(pb["n_boot"]),
                                          comum.semente(BLOCO, int(p["sementes"]["bootstrap_auc_imagens"][0]),
                                                        int(p["codigo_base"][b])))
        for nome, v in variaveis.items():
            linhas_m += medianas_propriedades(b, nome, v, base.ok, base.origem,
                                              base.ident["indice"] if b == "thousand" else None)
            tipos = [("global", None)]
            if b == pp["auc_estratificada_por_indice_so_em"]:
                tipos.insert(0, ("estratificada", base.ident["indice"]))
            for tipo, estrato in tipos:
                valor, reps, n_ind = auc_falha_sucesso(v, falha, base.cod_individuo, I, estrato, M)
                com, motivo = regra_dos_30(n_ind, minimo)
                g = Grandeza(valor, reps, com, motivo)
                linhas_auc.append({"base": b, "variavel": nome, "tipo": tipo, "grandeza": g,
                                   "n_individuos_com_falha": n_ind,
                                   "n_retiradas": int((~np.isfinite(np.asarray(v, dtype=np.float64))).sum())})
        log.info("%s propriedades da imagem de %s", _agora(), b)
    return {"qualidade": linhas_q, "medianas": linhas_m, "auc": linhas_auc}


# =============================================================================
# C05.3 a C05.6 em cada fold
# =============================================================================

@dataclass
class Fold:
    """Dados de um fold de teste do Thousand (pares, escores, estados de B, q) e as multiplicidades M_k."""

    k: int
    nome: str
    subjects: np.ndarray
    ids: np.ndarray
    ok_img: np.ndarray
    q_img: np.ndarray
    indice_img: np.ndarray
    subj_img: np.ndarray
    idx_a: np.ndarray
    idx_b: np.ndarray
    label: np.ndarray
    subj_a: np.ndarray
    subj_b: np.ndarray
    gen: np.ndarray
    imp: np.ndarray
    escores: dict
    sem_b: np.ndarray
    estado: np.ndarray
    limiares: dict
    semente: int
    M: np.ndarray
    ream: Reamostragem
    g: dict = field(default_factory=dict)
    i: dict = field(default_factory=dict)

    @property
    def S(self) -> int:
        return int(self.subjects.size)


def _limiar_nome(alvo: float) -> str:
    return f"fmr_{float(alvo):g}"


def preparar_fold(ex: comum.Execucao, p: Mapping, k: int, th: Base, q: np.ndarray, sementes: list[int],
                  tabs: dict) -> Fold:
    """Lê o fold k e roda os controles 4 e 5 (e a parte de r = 0 das curvas recalibradas)."""
    c = p["controles"]
    pb = p["bootstrap"]
    tol = float(c["tolerancia_taxas"])
    nome = layout.thousand_pairset_name("test", k)
    pares = ex.pares(nome)
    ids = _txt(pares.image_ids)
    ok_img, ausentes = ok_das_imagens(th.ids, th.ok, ids)
    ex.controle(f"controle 4: fold {k}: image_ids dos pares ausentes de codes.npz", ausentes, 0,
                fonte=p["entradas"]["codes"].format(base="thousand"))
    q_img, _ = _alinhar(th.ids, q, ids)
    subjects = _txt(pares.subjects)
    ex.controle(f"controle 4: fold {k}: indivíduos do fold", int(subjects.size), int(pb["n_individuos_por_fold"]),
                fonte="configs/complementar.yaml")
    individuo_img = comum.sujeito_e_olho(ids)[0].astype(str)
    subj_img = np.searchsorted(subjects, individuo_img)
    ex.controle(f"controle 4: fold {k}: imagens cujo indivíduo não está em subjects",
                int(np.sum(subjects[np.clip(subj_img, 0, subjects.size - 1)] != individuo_img)), 0, fonte=nome)
    label = np.asarray(pares.label)
    gen = label == 1
    imp = label == 0
    escores = {
        SISTEMA_A: ex.escores(k, SISTEMA_A, nome)[0],
        SISTEMA_R: ex.escores(k, SISTEMA_R, nome, variante=p["sistemas"]["resnet50"]["variante"])[0],
        SISTEMA_B: ex.escores(k, SISTEMA_B, nome)[0],
    }
    limiares = {
        SISTEMA_A: ex.json_entrada(p["entradas"]["model_meta_A"].format(k=k))["thresholds"],
        SISTEMA_R: ex.json_entrada(p["entradas"]["model_meta_resnet50"].format(k=k))["thresholds"],
    }
    estado = estado_b(ok_img, pares.idx_a, pares.idx_b)
    sem_b = np.isnan(escores[SISTEMA_B])
    met = tabs["metricas"]
    fonte_m = c["metricas_por_fold"]
    n_gen, n_imp = int(gen.sum()), int(imp.sum())
    ex.controle(f"controle 4: fold {k}: genuínos", n_gen, int(c["n_genuinos_por_fold"][k]), fonte="configs/complementar.yaml")
    ex.controle(f"controle 4: fold {k}: impostores", n_imp, int(c["n_impostores_por_fold"]), fonte="configs/complementar.yaml")
    linha = met[(str(k), "thousand", SISTEMA_A, "reject", "eer")]
    ex.controle(f"controle 4: fold {k}: genuínos em metricas_por_fold.csv", n_gen, int(linha["n_genuine"]), fonte=fonte_m)
    ex.controle(f"controle 4: fold {k}: impostores em metricas_por_fold.csv", n_imp, int(linha["n_impostor"]), fonte=fonte_m)
    for s in (SISTEMA_A, SISTEMA_R):
        ex.controle(f"controle 4: fold {k}: escores ausentes de {s}", int(np.isnan(escores[s]).sum()), 0, fonte=nome)
    ex.controle(f"controle 4: fold {k}: pares com 'B sem escore' diferente de 'estado 1 ou 2'",
                int(np.sum(sem_b != (estado > 0))), 0, fonte=nome)
    fe = tabs["falhas_extracao"][int(c["falhas_extracao_linhas"][p["folds"].index(k)])]
    fonte_fe = f"{c['falhas_extracao']}, linha {c['falhas_extracao_linhas'][p['folds'].index(k)]}"
    n_sem = int((~ok_img).sum())
    ex.controle(f"controle 4: fold {k}: linha de falhas_extracao.csv é do fold e do open-iris",
                f"{fe['fold']}|{fe['system']}", f"{k}|{SISTEMA_B}", fonte=fonte_fe)
    ex.controle(f"controle 4: fold {k}: imagens de teste sem template", n_sem, int(c["imagens_sem_template_por_fold"][k]),
                fonte="configs/complementar.yaml")
    ex.controle(f"controle 4: fold {k}: imagens sem template (falhas_extracao.csv)", n_sem,
                int(fe["n_images_without_template"]), fonte=fonte_fe)
    n_gsem, n_isem = int((gen & sem_b).sum()), int((imp & sem_b).sum())
    ex.controle(f"controle 4: fold {k}: genuínos sem comparação", n_gsem, int(c["genuinos_sem_comparacao_por_fold"][k]),
                fonte="configs/complementar.yaml")
    ex.controle(f"controle 4: fold {k}: impostores sem comparação", n_isem,
                int(c["impostores_sem_comparacao_por_fold"][k]), fonte="configs/complementar.yaml")
    ex.controle(f"controle 4: fold {k}: genuínos sem comparação (falhas_extracao.csv)", n_gsem,
                int(fe["n_genuine_not_compared"]), fonte=fonte_fe)
    ex.controle(f"controle 4: fold {k}: impostores sem comparação (falhas_extracao.csv)", n_isem,
                int(fe["n_impostor_not_compared"]), fonte=fonte_fe)
    M = bootstrap.draw_multiplicities(int(subjects.size), int(pb["n_boot"]), int(sementes[k]))
    fold = Fold(k=k, nome=nome, subjects=subjects, ids=ids, ok_img=ok_img, q_img=q_img,
                indice_img=comum.indice_de_quadro(ids), subj_img=subj_img, idx_a=pares.idx_a, idx_b=pares.idx_b,
                label=label, subj_a=pares.subj_a, subj_b=pares.subj_b, gen=gen, imp=imp, escores=escores, sem_b=sem_b,
                estado=estado, limiares=limiares, semente=int(sementes[k]), M=M, ream=Reamostragem(M))
    del pares
    # controle 5 e limiares recalibrados no conjunto inteiro (definição 5(b), política do sistema)
    alvos = [float(a) for a in p["alvos_fmr"]]
    fold.limiares["recal_todos"] = {}
    for sistema, politicas in ((SISTEMA_A, ("reject",)), (SISTEMA_B, ("reject", "omit"))):
        s = escores[sistema]
        gs, is_ = s[gen], s[imp]
        for pol in politicas:
            eer = biometric.eer(gs, is_, pol)
            ex.controle(f"controle 5: fold {k}: EER de {sistema} ({pol})", eer,
                        comum.numero(met[(str(k), "thousand", sistema, pol, "eer")]["value"]), tolerancia=tol, fonte=fonte_m)
            for alvo in alvos:
                pt = biometric.threshold_at_fmr(gs, is_, alvo, pol)
                nome_m = bootstrap.fnmr_at_fmr_name(alvo)
                ex.controle(f"controle 5: fold {k}: {nome_m} de {sistema} ({pol})", float(pt["fnmr"]),
                            comum.numero(met[(str(k), "thousand", sistema, pol, nome_m)]["value"]), tolerancia=tol,
                            fonte=fonte_m)
                if pol == "reject":
                    fold.limiares["recal_todos"].setdefault(sistema, {})[alvo] = float(pt["threshold"])
    # limiares recalibrados nos pares em comum (definições 4 e 5(b), omit)
    fold.limiares["recal_comum"] = {}
    for sistema in (SISTEMA_A, SISTEMA_R, SISTEMA_B):
        s = mascarar_pares_em_comum(escores[sistema], escores[SISTEMA_B])
        gs, is_ = s[gen], s[imp]
        fold.limiares["recal_comum"][sistema] = {
            alvo: limiar_recalibrado(gs, is_, alvo, p["politica_pares_em_comum"]) for alvo in alvos}
        del s, gs, is_
    # visões compactas dos genuínos e dos impostores
    gi = np.flatnonzero(gen)
    ga, gb = fold.idx_a[gi], fold.idx_b[gi]
    n_ind = int(p["controles"]["estrutura_bases"]["thousand"]["indices"][1]) + 1
    ci, cj, ccel = celula_dos_genuinos(fold.indice_img[ga], fold.indice_img[gb], n_ind)
    lado_img = comum.sujeito_e_olho(ids)[1].astype(str)
    fold.g = {
        "pos": gi, "a": ga, "b": gb, "subj": np.asarray(fold.subj_a[gi], dtype=np.int64), "estado": estado[gi],
        "i": ci, "j": cj, "d": cj - ci, "celula": ccel, "lado": lado_img[ga], "lado_b": lado_img[gb],
        "sem_b": sem_b[gi], **{s: escores[s][gi] for s in escores},
    }
    lo = np.minimum(fold.subj_a[imp], fold.subj_b[imp])
    hi = np.maximum(fold.subj_a[imp], fold.subj_b[imp])
    fold.i = {"tri": indice_par_de_individuos(lo, hi, fold.S), "estado": estado[imp], "sem_b": sem_b[imp]}
    del lo, hi
    return fold


def _alinhar(ids_ref: np.ndarray, valores: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, int]:
    ordem = np.argsort(ids_ref, kind="stable")
    ordenados = ids_ref[ordem]
    pos = np.clip(np.searchsorted(ordenados, ids), 0, ordenados.size - 1)
    achou = ordenados[pos] == ids
    out = np.full(ids.size, np.nan)
    out[achou] = np.asarray(valores, dtype=np.float64)[ordem[pos[achou]]]
    return out, int((~achou).sum())


def _distintos_impostores(contagem_por_par: np.ndarray, ream: Reamostragem) -> int:
    nz = contagem_por_par > 0
    return int(np.union1d(ream.tri_a[nz], ream.tri_b[nz]).size)


def c053_estados(ex: comum.Execucao, p: Mapping, f: Fold) -> dict:
    """C05.3: definições 15 a 19 (taxas por estado nos limiares a priori, EER por estado, contrastes, Δ₁ᵃ)."""
    pb = p["bootstrap"]
    minimo = int(pb["min_individuos_para_ic"])
    S, P = f.S, f.S * (f.S - 1) // 2
    g, i = f.g, f.i
    out = {"taxas": {}, "eer": {}, "ajustado": {}}
    g_n = {st: np.bincount(g["subj"][g["estado"] == st], minlength=S) for st in ESTADOS}
    g_n[TODOS] = np.bincount(g["subj"], minlength=S)
    i_n = {st: np.bincount(i["tri"][i["estado"] == st], minlength=P) for st in ESTADOS}
    i_n[TODOS] = np.bincount(i["tri"], minlength=P)
    for sistema in (SISTEMA_A, SISTEMA_R):
        i_score = f.escores[sistema][f.imp]
        for lim in p["limiares_a_priori"]:
            t = float(f.limiares[sistema][lim])
            err = erro_genuino(g[sistema], t)
            acc = aceite_impostor(i_score, t)
            for st in (*ESTADOS, TODOS):
                sel_g = np.ones(err.size, dtype=bool) if st == TODOS else g["estado"] == st
                e_s = np.bincount(g["subj"][sel_g & err], minlength=S)
                n_ind = int((g_n[st] > 0).sum())
                gr = taxa_ponderada(e_s, g_n[st], f.ream, n_individuos=n_ind, minimo=minimo)
                out["taxas"][(sistema, lim, "genuino", st)] = (gr, {"n_pares": int(g_n[st].sum()), "n_individuos": n_ind,
                                                                   "n_erros": int(e_s.sum())})
                sel_i = np.ones(acc.size, dtype=bool) if st == TODOS else i["estado"] == st
                a_p = np.bincount(i["tri"][sel_i & acc], minlength=P)
                n_ind_i = _distintos_impostores(i_n[st], f.ream)
                gr = taxa_ponderada(a_p, i_n[st], f.ream, impostores=True, n_individuos=n_ind_i, minimo=minimo)
                out["taxas"][(sistema, lim, "impostor", st)] = (gr, {"n_pares": int(i_n[st].sum()),
                                                                    "n_individuos": n_ind_i, "n_erros": int(a_p.sum())})
            for tipo in ("genuino", "impostor"):
                soma_n = sum(out["taxas"][(sistema, lim, tipo, st)][1]["n_pares"] for st in ESTADOS)
                soma_e = sum(out["taxas"][(sistema, lim, tipo, st)][1]["n_erros"] for st in ESTADOS)
                todos = out["taxas"][(sistema, lim, tipo, TODOS)][1]
                ex.controle(f"controle 13: fold {f.k}: {sistema} {lim} {tipo}: 'todos' = soma dos estados (pares)",
                            todos["n_pares"], soma_n, fonte="definição 15")
                ex.controle(f"controle 13: fold {f.k}: {sistema} {lim} {tipo}: 'todos' = soma dos estados (erros)",
                            todos["n_erros"], soma_e, fonte="definição 15")
        del i_score
    # definição 17: EER por estado (genuínos do estado contra todos os impostores, item 6)
    metricas = ("eer",)
    for sistema in (SISTEMA_A, SISTEMA_R):
        s = f.escores[sistema]
        for st in (*ESTADOS, TODOS):
            keep = None if st == TODOS else ((f.gen & (f.estado == st)) | f.imp)
            res = _boot_um(f, s, keep, "reject", metricas, p)
            n_ind = int((g_n[st] > 0).sum())
            out["eer"][(sistema, st)] = (_grandeza_de_estimativa(res["eer"], n_ind, minimo),
                                         {"n_genuinos": int(g_n[st].sum()), "n_individuos": n_ind}, res)
        log.info("%s fold %d: EER por estado de %s", _agora(), f.k, sistema)
    # definição 19: contraste ajustado pelo par de índices
    n_cel = len(celulas(int(p["controles"]["estrutura_bases"]["thousand"]["indices"][1]) + 1))
    for sistema in (SISTEMA_A, SISTEMA_R):
        for lim in p["contraste_ajustado"]["limiares"]:
            err = erro_genuino(g[sistema], float(f.limiares[sistema][lim]))
            mats = {}
            for st in (0, 1):
                sel = (g["estado"] == st) & (g["celula"] >= 0)
                cod = g["celula"][sel] * S + g["subj"][sel]
                mats[("n", st)] = np.bincount(cod, minlength=n_cel * S).reshape(n_cel, S)
                cod_e = g["celula"][sel & err] * S + g["subj"][sel & err]
                mats[("e", st)] = np.bincount(cod_e, minlength=n_cel * S).reshape(n_cel, S)
            gr, excluidas, inclui = contraste_ajustado(mats[("n", 0)], mats[("e", 0)], mats[("n", 1)], mats[("e", 1)],
                                                       f.ream)
            n_ind = int((mats[("n", 1)][inclui].sum(axis=0) > 0).sum())
            gr.com_ic, gr.motivo_sem_ic = regra_dos_30(n_ind, minimo)
            out["ajustado"][(sistema, lim)] = (gr, {"n_celulas_excluidas": excluidas, "n_individuos": n_ind})
    return out


def _boot_um(f: Fold, score: np.ndarray, keep: np.ndarray | None, politica: str, metricas: Sequence[str],
             p: Mapping) -> bootstrap.BootstrapResult:
    """EER de subconjunto (definição 6) por ``bootstrap.bootstrap_metrics`` com ``multiplicities=M_k``."""
    pb = p["bootstrap"]
    sel = slice(None) if keep is None else keep
    return bootstrap.bootstrap_metrics(score[sel], f.label[sel], f.subj_a[sel], f.subj_b[sel], metrics=tuple(metricas),
                                       n_boot=int(pb["n_boot"]), seed=f.semente, ci_level=float(pb["nivel"]),
                                       nan_policy=politica, n_subjects=f.S, multiplicities=f.M)


def _boot_par(f: Fold, sa: np.ndarray, sb: np.ndarray, keep: np.ndarray | None, politica: str,
              metricas: Sequence[str], p: Mapping) -> bootstrap.PairedBootstrapResult:
    """``bootstrap.paired_bootstrap`` com ``multiplicities=M_k`` (como em ``e1_analysis._analyse_pairset``)."""
    pb = p["bootstrap"]
    sel = slice(None) if keep is None else keep
    return bootstrap.paired_bootstrap(sa[sel], sb[sel], f.label[sel], f.subj_a[sel], f.subj_b[sel],
                                      metrics=tuple(metricas), n_boot=int(pb["n_boot"]), seed=f.semente,
                                      ci_level=float(pb["nivel"]), nan_policy=politica, n_subjects=f.S,
                                      multiplicities=f.M)


def c054_quadros(ex: comum.Execucao, p: Mapping, f: Fold, tabs: dict) -> dict:
    """C05.4: definições 20 a 23, com os controles 6 e 13 (células)."""
    pb = p["bootstrap"]
    pq = p["quadros"]
    c = p["controles"]
    tol = float(c["tolerancia_taxas"])
    minimo = int(pb["min_individuos_para_ic"])
    S = f.S
    g = f.g
    n_ind = int(c["estrutura_bases"]["thousand"]["indices"][1]) + 1
    lista_cel = celulas(n_ind)
    n_cel = len(lista_cel)
    ex.controle(f"definição 20: fold {f.k}: genuínos com i = j ou fora das 45 células", int((g["celula"] < 0).sum()), 0,
                fonte="definição 20")
    n_por_cel = np.bincount(g["celula"][g["celula"] >= 0], minlength=n_cel)
    ex.controle(f"controle 13: fold {f.k}: soma dos genuínos das células = genuínos do fold", int(n_por_cel.sum()),
                int(f.gen.sum()), fonte="definição 20")
    ex.controle(f"definição 24: fold {f.k}: genuínos com lados diferentes", int(np.sum(g["lado"] != g["lado_b"])), 0,
                fonte="definição 24")
    blocos = np.asarray([bloco_da_celula(i, j, pq["bloco_iniciais"], pq["bloco_finais"]) for i, j in lista_cel])
    nomes_bloco = ["iniciais", "mistos", "finais"]

    def por_cel_subj(mask):
        cod = g["celula"][mask] * S + g["subj"][mask]
        return np.bincount(cod, minlength=n_cel * S).reshape(n_cel, S)

    todos = g["celula"] >= 0
    comum_g = todos & ~g["sem_b"]
    N = por_cel_subj(todos)
    NC = por_cel_subj(comum_g)
    SEM = por_cel_subj(todos & g["sem_b"])
    alvo_mapa = float(p["alvo_fmr_mapas"])
    lim_mapa = _limiar_nome(alvo_mapa)
    mapa = []
    blocos_out = {}
    # (a) fração sem comparação
    for ci, (i, j) in enumerate(lista_cel):
        mapa.append({"sistema": SISTEMA_B, "conjunto": "todos", "limiar": "", "valor_limiar": None, "i": i, "j": j,
                     "n_genuinos": int(N[ci].sum()), "n_erros": int(SEM[ci].sum()),
                     "fnmr": None, "fracao_sem_comparacao_B": _fracao(SEM[ci].sum(), N[ci].sum())})

    def bloco_grandeza(E, D):
        res = {}
        for nb in nomes_bloco:
            sel = blocos == nb
            e_s, d_s = E[sel].sum(axis=0), D[sel].sum(axis=0)
            n_i = int((d_s > 0).sum())
            res[nb] = (taxa_ponderada(e_s, d_s, f.ream, n_individuos=n_i, minimo=minimo),
                       {"n_genuinos": int(d_s.sum()), "n_erros": int(e_s.sum()), "n_individuos": n_i})
        return res

    blocos_out[("a", SISTEMA_B, "todos", None, "")] = bloco_grandeza(SEM, N)
    # (b) limiares a priori, todos os genuínos
    for sistema in (SISTEMA_A, SISTEMA_R):
        for alvo in p["alvos_fmr"]:
            lim = _limiar_nome(alvo)
            t = float(f.limiares[sistema][lim])
            E = por_cel_subj(todos & erro_genuino(g[sistema], t))
            blocos_out[("b", sistema, "todos", float(alvo), lim)] = bloco_grandeza(E, N)
            blocos_out[("b", sistema, "todos", float(alvo), lim)]["_t"] = t
            if float(alvo) == alvo_mapa:
                for ci, (i, j) in enumerate(lista_cel):
                    mapa.append({"sistema": sistema, "conjunto": "todos", "limiar": f"a_priori:{lim}", "valor_limiar": t,
                                 "i": i, "j": j, "n_genuinos": int(N[ci].sum()), "n_erros": int(E[ci].sum()),
                                 "fnmr": _fracao(E[ci].sum(), N[ci].sum()),
                                 "fracao_sem_comparacao_B": _fracao(SEM[ci].sum(), N[ci].sum())})
    # (c) pares em comum, limiar recalibrado nos pares em comum do fold inteiro (omit)
    boot = tabs["bootstrap"]
    for sistema in (SISTEMA_A, SISTEMA_R, SISTEMA_B):
        for alvo in p["alvos_fmr"]:
            t = float(f.limiares["recal_comum"][sistema][float(alvo)])
            rot = f"recalibrado_no_teste:pares_em_comum:{_limiar_nome(alvo)}"
            E = por_cel_subj(comum_g & erro_genuino(g[sistema], t, "omit"))
            chave = ("c", sistema, "comum", float(alvo), rot)
            blocos_out[chave] = bloco_grandeza(E, NC)
            blocos_out[chave]["_t"] = t
            if sistema in (SISTEMA_A, SISTEMA_B):
                grupo = "a" if sistema == SISTEMA_A else "b"
                linha = boot[(f"fold{f.k}", "thousand", "common", "omit", grupo, bootstrap.fnmr_at_fmr_name(alvo))]
                ex.controle(f"controle 13: fold {f.k}: FNMR de {sistema} nos pares em comum somada nas células "
                            f"(alvo {alvo:g}) = linha common", _fracao(E.sum(), NC.sum()), comum.numero(linha["estimate"]),
                            tolerancia=tol, fonte=c["bootstrap"])
            if float(alvo) == alvo_mapa:
                for ci, (i, j) in enumerate(lista_cel):
                    mapa.append({"sistema": sistema, "conjunto": "comum", "limiar": rot, "valor_limiar": t,
                                 "i": i, "j": j, "n_genuinos": int(NC[ci].sum()), "n_erros": int(E[ci].sum()),
                                 "fnmr": _fracao(E[ci].sum(), NC[ci].sum()),
                                 "fracao_sem_comparacao_B": _fracao(SEM[ci].sum(), N[ci].sum())})
    # definição 23: faixas de distância
    faixas = [list(v) for v in pq["faixas_distancia"]]
    fx = faixa_de_distancia(g["d"], faixas)
    fx_full = np.full(f.label.size, -1, dtype=np.int64)
    fx_full[g["pos"]] = fx
    metricas3 = tuple(p["controles"]["metricas_bootstrap"])
    sA, sB, sR = f.escores[SISTEMA_A], f.escores[SISTEMA_B], f.escores[SISTEMA_R]
    cA = mascarar_pares_em_comum(sA, sB)
    cR = mascarar_pares_em_comum(sR, sB)
    dist = {}
    f16 = {}
    for n, faixa in enumerate(faixas):
        sel_g = fx == n
        keep = (fx_full == n) | f.imp
        n_todos = np.bincount(g["subj"][sel_g], minlength=S)
        n_com = np.bincount(g["subj"][sel_g & ~g["sem_b"]], minlength=S)
        ni_t, ni_c = int((n_todos > 0).sum()), int((n_com > 0).sum())
        frac = _fracao((sel_g & g["sem_b"]).sum(), sel_g.sum())
        mets = metricas3 if faixa == [1, 1] else ("eer",)
        r_ab = _boot_par(f, sA, sB, keep, p["politica_B"], mets, p)
        if faixa == [1, 1]:
            f16["frame_gap_adjacent"] = r_ab
        r_abc = _boot_par(f, cA, sB, keep, p["politica_pares_em_comum"], ("eer",), p)
        r_r = _boot_um(f, sR, keep, p["politica_B"], ("eer",), p)
        r_rc = _boot_um(f, cR, keep, p["politica_pares_em_comum"], ("eer",), p)
        nome = nome_faixa(faixa)
        for sistema, conj, est, ni, ng in (
                (SISTEMA_A, "todos_reject", r_ab.a["eer"], ni_t, int(n_todos.sum())),
                (SISTEMA_B, "todos_reject", r_ab.b["eer"], ni_t, int(n_todos.sum())),
                (SISTEMA_A, "comum_omit", r_abc.a["eer"], ni_c, int(n_com.sum())),
                (SISTEMA_B, "comum_omit", r_abc.b["eer"], ni_c, int(n_com.sum())),
                (SISTEMA_R, "todos_reject", r_r["eer"], ni_t, int(n_todos.sum())),
                (SISTEMA_R, "comum_omit", r_rc["eer"], ni_c, int(n_com.sum()))):
            dist[(nome, sistema, conj)] = (_grandeza_de_estimativa(est, ni, minimo),
                                           {"n_genuinos": ng, "fracao_sem_comparacao_B": frac})
        del keep
        log.info("%s fold %d: faixa de distância %s", _agora(), f.k, nome)
    # controle 6: F16 (d = 1 e d ≥ 2) e pares em comum, como em e1_analysis._analyse_pairset
    nao_adj = np.zeros(f.label.size, dtype=bool)
    nao_adj[g["pos"][g["d"] >= 2]] = True
    f16["frame_gap_non_adjacent"] = _boot_par(f, sA, sB, nao_adj | f.imp, p["politica_B"], metricas3, p)
    f16["common"] = _boot_par(f, cA, sB, None, p["politica_pares_em_comum"], metricas3, p)
    _controle_6(ex, p, f"fold{f.k}", f16, boot)
    del cA, cR, nao_adj, fx_full
    return {"mapa": mapa, "blocos": blocos_out, "distancia": dist, "f16": f16, "faixas": [nome_faixa(v) for v in faixas]}


def _controle_6(ex: comum.Execucao, p: Mapping, escopo: str, resultados: Mapping[str, Any], boot: Mapping) -> None:
    c = p["controles"]
    tol = float(c["tolerancia_taxas"])
    for analise in c["analises_bootstrap"]:
        res = resultados[analise]
        politica = p["politica_pares_em_comum"] if analise == "common" else p["politica_B"]
        for grupo in ("a", "b"):
            ests = res.a if grupo == "a" else res.b
            for metrica in c["metricas_bootstrap"]:
                linha = boot[(escopo, "thousand", analise, politica, grupo, metrica)]
                est = ests[metrica]
                nome = f"controle 6: {escopo} {analise} grupo {grupo} {metrica}"
                ex.controle(f"{nome} (estimativa)", est.estimate, comum.numero(linha["estimate"]), tolerancia=tol,
                            fonte=c["bootstrap"])
                ex.controle(f"{nome} (ic_low)", est.ci_low, comum.numero(linha["ci_low"]), tolerancia=tol, fonte=c["bootstrap"])
                ex.controle(f"{nome} (ic_high)", est.ci_high, comum.numero(linha["ci_high"]), tolerancia=tol, fonte=c["bootstrap"])
                if analise != "common":
                    ex.controle(f"{nome} (n_valid)", int(est.n_valid), int(linha["n_valid"]), fonte=c["bootstrap"])


def c055_individuos(ex: comum.Execucao, p: Mapping, f: Fold) -> dict:
    """C05.5: definições 24 a 26."""
    pb = p["bootstrap"]
    pc = p["concentracao_A"]
    minimo = int(pb["min_individuos_para_ic"])
    S = f.S
    g = f.g
    n_gen_s = np.bincount(g["subj"], minlength=S)
    sem_img = np.bincount(f.subj_img[~f.ok_img], minlength=S)
    out = {"individuo": [], "lado": {}, "concentracao": {}, "curvas": {}, "perm": {}}
    fnm = {}
    for sistema in (SISTEMA_A, SISTEMA_R):
        for lim in pc["limiares"]:
            err = erro_genuino(g[sistema], float(f.limiares[sistema][lim]))
            fnm[(sistema, lim)] = (err, np.bincount(g["subj"][err], minlength=S))
        for s in range(S):
            linha = {"sistema": sistema, "individuo": str(f.subjects[s]), "n_genuinos": int(n_gen_s[s])}
            for lim in pc["limiares"]:
                linha[f"n_fnm_{lim}"] = int(fnm[(sistema, lim)][1][s])
            linha["n_imagens_sem_template_B"] = int(sem_img[s])
            out["individuo"].append(linha)
    # FNMR por lado e L − R
    for (sistema, lim), (err, _) in fnm.items():
        lados = {}
        for lado in ("L", "R"):
            sel = g["lado"] == lado
            n_s = np.bincount(g["subj"][sel], minlength=S)
            e_s = np.bincount(g["subj"][sel & err], minlength=S)
            lados[lado] = taxa_ponderada(e_s, n_s, f.ream, n_individuos=int((n_s > 0).sum()), minimo=minimo)
        out["lado"][(sistema, lim)] = {"L": lados["L"], "R": lados["R"], "L−R": diferenca(lados["L"], lados["R"])}
    # concentração e referência por permutação dentro das células (i, j)
    n_cel = len(celulas(int(p["controles"]["estrutura_bases"]["thousand"]["indices"][1]) + 1))
    estratos = [np.flatnonzero(g["celula"] == c) for c in range(n_cel)]
    n_perm = int(pc["n_permutacoes"])
    for (sistema, lim), (err, por_s) in fnm.items():
        est = {f"parcela_topo_{pp:.2f}": parcela_topo(por_s, pp) for pp in pc["parcelas_topo"]}
        est["n50"] = n50(por_s)
        ordenado = np.sort(por_s.astype(np.float64))[::-1]
        total = ordenado.sum()
        out["curvas"][(sistema, lim)] = (np.cumsum(ordenado) / total) if total > 0 else np.full(S, np.nan)
        rng = comum.gerador(BLOCO, int(p["sementes"]["permutacao_erros_A"][0]), int(p["codigo_sistema"][sistema]),
                            int(p["indice_limiar"][lim]), int(f.k))
        w = err.astype(np.float64)
        ref = {"parcela_topo_0.10": np.empty(n_perm), "n50": np.empty(n_perm)}
        viol = 0
        for b in range(n_perm):
            novo = permutar(w, estratos, rng)
            viol += violacoes_de_total(w, novo, estratos)
            ps = np.bincount(g["subj"], weights=novo, minlength=S)
            ref["parcela_topo_0.10"][b] = parcela_topo(ps, 0.10)
            ref["n50"][b] = n50(ps)
        ex.controle(f"controle 13: fold {f.k}: permutações dos erros de {sistema} ({lim}) conservam o total de cada célula",
                    viol, 0, fonte="definição 26")
        out["concentracao"][(sistema, lim)] = est
        out["perm"][(sistema, lim)] = ref
    return out


def c056_descarte(ex: comum.Execucao, p: Mapping, f: Fold, tabs: dict) -> dict:
    """C05.6: definições 27 a 31, com o controle 13 (r = r_B) e a parte de r = 0 do controle 5."""
    pb = p["bootstrap"]
    pd = p["descarte"]
    c = p["controles"]
    tol = float(c["tolerancia_taxas"])
    minimo = int(pb["min_individuos_para_ic"])
    S = f.S
    g = f.g
    N = int(f.ids.size)
    ex.controle(f"definição 27: fold {f.k}: imagens de teste do fold", N, int(pd["n_imagens_por_fold"]),
                fonte="configs/complementar.yaml (descarte)")
    ordens = {"q": ordem_q(f.q_img, f.ids), "B": ordem_b(f.q_img, f.ids, f.ok_img)}
    r_B = _fracao((~f.ok_img).sum(), N)
    grade = [(str(m), m / float(pd["divisor_r"])) for m in range(int(pd["m_inicio"]), int(pd["m_fim"]) + 1)]
    if pd["incluir_r_B"]:
        grade.append(("r_B", r_B))
    chaves_g, chaves_i = {}, {}
    for nome, ordem in ordens.items():
        pos = posicoes_na_ordem(ordem)
        chaves_g[nome] = chave_de_descarte(pos, g["a"], g["b"])
        chaves_i[nome] = chave_de_descarte(pos, f.idx_a[f.imp], f.idx_b[f.imp])
    n_rB = n_descartadas(r_B, N)
    resta_g = chaves_g["B"] >= n_rB
    resta_i = chaves_i["B"] >= n_rB
    ex.controle(f"controle 13: fold {f.k}: em r = r_B, genuínos restantes da ordem O_B ≠ pares em comum",
                int(np.sum(resta_g != ~g["sem_b"])), 0, fonte="definição 29")
    ex.controle(f"controle 13: fold {f.k}: em r = r_B, impostores restantes da ordem O_B ≠ pares em comum",
                int(np.sum(resta_i != ~f.i["sem_b"])), 0, fonte="definição 29")
    del resta_g, resta_i
    curvas = {}
    n_g_total, n_i_total = int(g["subj"].size), int(f.imp.sum())
    met = tabs["metricas"]
    for nome_curva, cfg_curva in pd["curvas"].items():
        sistema = cfg_curva["sistema"]
        ordem = cfg_curva["ordem"]
        for alvo in p["alvos_fmr"]:
            if cfg_curva["limiar"] == "a_priori":
                t = float(f.limiares[sistema][_limiar_nome(alvo)])
            else:
                t = float(f.limiares["recal_todos"][sistema][float(alvo)])
            err = erro_genuino(g[sistema], t, "reject")
            acc = aceite_impostor(f.escores[sistema][f.imp], t)
            hist_i = np.bincount(chaves_i[ordem], minlength=N + 1)
            hist_a = np.bincount(chaves_i[ordem][acc], minlength=N + 1)
            suf_i = np.cumsum(hist_i[::-1])[::-1]
            suf_a = np.cumsum(hist_a[::-1])[::-1]
            del acc
            for m, r in grade:
                n = n_descartadas(r, N)
                resta = chaves_g[ordem] >= n
                n_s = np.bincount(g["subj"][resta], minlength=S)
                e_s = np.bincount(g["subj"][resta & err], minlength=S)
                gr = taxa_ponderada(e_s, n_s, f.ream, n_individuos=int((n_s > 0).sum()), minimo=minimo)
                restantes_i = int(suf_i[n]) if n <= N else 0
                aceitos_i = int(suf_a[n]) if n <= N else 0
                curvas[(nome_curva, float(alvo), m)] = (gr, {
                    "r": float(r), "n_descartadas": n, "fracao_imagens": n / N,
                    "fracao_genuinos_restantes": _fracao(int(resta.sum()), n_g_total),
                    "fracao_impostores_restantes": _fracao(restantes_i, n_i_total),
                    "limiar": t, "fmr_restante": _fracao(aceitos_i, restantes_i)})
            if cfg_curva["limiar"] != "a_priori":
                gr0 = curvas[(nome_curva, float(alvo), "0")][0]
                nome_m = bootstrap.fnmr_at_fmr_name(alvo)
                pub = comum.numero(met[(str(f.k), "thousand", sistema, cfg_curva.get("politica", "reject"), nome_m)]["value"])
                ex.controle(f"controle 5: fold {f.k}: curva {nome_curva}, r = 0, alvo {alvo:g} = FNMR publicada",
                            gr0.valor, pub, tolerancia=tol, fonte=c["metricas_por_fold"])
    # definição 31: quartis de q no par
    pqq = p["quartis_q"]
    qa, qb = f.q_img[g["a"]], f.q_img[g["b"]]
    variaveis = {"q_min": np.minimum(qa, qb), "dif_abs_ln_q": dif_abs_ln_q(qa, qb, float(p["medida_q"]["piso_log"]))}
    quartis = {}
    for nome_v in pqq["variaveis"]:
        cortes, quartil = quartis_no_par(variaveis[nome_v], pqq["quantis"])
        for sistema in (SISTEMA_A, SISTEMA_R):
            for lim in pqq["limiares"]:
                err = erro_genuino(g[sistema], float(f.limiares[sistema][lim]))
                res = {}
                for qq in (1, 2, 3, 4):
                    sel = quartil == qq
                    n_s = np.bincount(g["subj"][sel], minlength=S)
                    e_s = np.bincount(g["subj"][sel & err], minlength=S)
                    res[f"Q{qq}"] = (taxa_ponderada(e_s, n_s, f.ream, n_individuos=int((n_s > 0).sum()), minimo=minimo),
                                     {"n_genuinos": int(sel.sum())})
                alto, baixo = (f"Q{int(v)}" for v in pqq["contraste"])
                res[f"{alto}−{baixo}"] = (diferenca(res[alto][0], res[baixo][0]),
                                          {"n_genuinos": res[alto][1]["n_genuinos"] + res[baixo][1]["n_genuinos"]})
                quartis[(sistema, nome_v, lim)] = (res, [float(x) for x in cortes])
    return {"curvas": curvas, "r_B": r_B, "n_rB": n_rB, "grade": [m for m, _ in grade], "quartis": quartis}


def extremos_do_fold(p: Mapping, f: Fold) -> dict[str, list[dict]]:
    """Definição 35 (parte do fold): candidatos a pares mais distantes do limiar a priori ``fmr_0.001`` de A."""
    pi = p["inspecao"]
    t = float(f.limiares[SISTEMA_A][pi["limiar_extremos"]])
    n = int(pi["n_extremos_por_tipo"])
    out = {"genuino": [], "impostor": []}
    for tipo, mask_tipo in (("genuino", f.gen), ("impostor", f.imp)):
        s = f.escores[SISTEMA_A]
        if tipo == "genuino":
            cand = np.flatnonzero(mask_tipo & (s < t))
            margem = t - s[cand]
        else:
            cand = np.flatnonzero(mask_tipo & (s >= t))
            margem = s[cand] - t
        linhas = [{"fold": f.k, "tipo": tipo, "image_id_a": str(f.ids[f.idx_a[c]]), "image_id_b": str(f.ids[f.idx_b[c]]),
                   "escore": float(s[c]), "limiar": t, "margem": float(mg), "estado_B": int(f.estado[c])}
                  for c, mg in zip(cand, margem)]
        out[tipo] = ordenar_extremos(linhas, n)
    return out


def analisar_fold(ex: comum.Execucao, p: Mapping, k: int, th: Base, q: np.ndarray, sementes: list[int],
                  tabs: dict) -> dict:
    """C05.3 a C05.6 e a parte da definição 35 no fold k; libera os vetores grandes no fim."""
    t0 = time.time()
    log.info("%s fold %d: leitura e controles 4 e 5", _agora(), k)
    f = preparar_fold(ex, p, k, th, q, sementes, tabs)
    out = {"k": k, "limiares": {s: dict(f.limiares[s]) for s in (SISTEMA_A, SISTEMA_R)},
           "recal_todos": f.limiares["recal_todos"], "recal_comum": f.limiares["recal_comum"],
           "subjects": f.subjects}
    out["c053"] = c053_estados(ex, p, f)
    log.info("%s fold %d: C05.3 pronto", _agora(), k)
    out["c054"] = c054_quadros(ex, p, f, tabs)
    log.info("%s fold %d: C05.4 pronto", _agora(), k)
    out["c055"] = c055_individuos(ex, p, f)
    log.info("%s fold %d: C05.5 pronto", _agora(), k)
    out["c056"] = c056_descarte(ex, p, f, tabs)
    out["extremos"] = extremos_do_fold(p, f)
    # resultados do R50 "todos" para o controle 8
    res_r = out["c053"]["eer"][(SISTEMA_R, TODOS)][2]
    _controle_8_fold(ex, p, k, res_r, tabs)
    out["boot_r50_todos"] = res_r
    del f
    gc.collect()
    log.info("%s fold %d concluído em %.0f s", _agora(), k, time.time() - t0)
    return out


def _controle_8_fold(ex: comum.Execucao, p: Mapping, k: int, res: bootstrap.BootstrapResult, tabs: dict) -> None:
    c = p["controles"]
    tol = float(c["tolerancia_taxas"])
    variante = p["sistemas"]["resnet50"]["variante"]
    linha = tabs["variantes_metricas"][(variante, str(k), "thousand", "reject", "eer")]
    est = res["eer"]
    ex.controle(f"controle 8: fold {k}: EER da ResNet50 (reject)", est.estimate, comum.numero(linha["value"]),
                tolerancia=tol, fonte=c["variantes_metricas"])
    lb = tabs["variantes_bootstrap"][(variante, f"fold{k}", "thousand", "vs_cnn", "reject", "a", "eer")]
    for campo, valor in (("estimate", est.estimate), ("ci_low", est.ci_low), ("ci_high", est.ci_high)):
        ex.controle(f"controle 8: fold {k}: bootstrap da ResNet50 ({campo})", valor, comum.numero(lb[campo]),
                    tolerancia=tol, fonte=c["variantes_bootstrap"])
    ex.controle(f"controle 8: fold {k}: bootstrap da ResNet50 (n_valid)", int(est.n_valid), int(lb["n_valid"]),
                fonte=c["variantes_bootstrap"])


def controles_agregados(ex: comum.Execucao, p: Mapping, folds_res: Mapping[int, dict], tabs: dict) -> list[str]:
    """Partes agregadas dos controles 6 e 8 (só com os cinco folds). Devolve os controles não conferidos."""
    n_folds = layout.n_folds(ex.cfg)
    todos = sorted(folds_res) == list(range(n_folds))
    if not todos:
        return ["controle 6 (linhas aggregate)", "controle 8 (linha aggregate)"]
    c = p["controles"]
    tol = float(c["tolerancia_taxas"])
    agregados = {}
    for analise in c["analises_bootstrap"]:
        agregados[analise] = bootstrap.aggregate_folds({k: r["c054"]["f16"][analise] for k, r in folds_res.items()},
                                                       mode=p["bootstrap"]["modo_agregado"], n_folds=n_folds)
    boot = tabs["bootstrap"]
    for analise, agg in agregados.items():
        politica = p["politica_pares_em_comum"] if analise == "common" else p["politica_B"]
        for grupo in ("a", "b"):
            for metrica in c["metricas_bootstrap"]:
                est = agg.groups[grupo][metrica]
                linha = boot[("aggregate", "thousand", analise, politica, grupo, metrica)]
                nome = f"controle 6: aggregate {analise} grupo {grupo} {metrica}"
                ex.controle(f"{nome} (estimativa)", est.estimate, comum.numero(linha["estimate"]), tolerancia=tol,
                            fonte=c["bootstrap"])
                ex.controle(f"{nome} (ic_low)", est.ci_low, comum.numero(linha["ci_low"]), tolerancia=tol, fonte=c["bootstrap"])
                ex.controle(f"{nome} (ic_high)", est.ci_high, comum.numero(linha["ci_high"]), tolerancia=tol,
                            fonte=c["bootstrap"])
                if analise != "common":
                    ex.controle(f"{nome} (n_valid)", int(est.n_valid), int(linha["n_valid"]), fonte=c["bootstrap"])
    agg = bootstrap.aggregate_folds({k: r["boot_r50_todos"] for k, r in folds_res.items()},
                                    mode=p["bootstrap"]["modo_agregado"], n_folds=n_folds)
    est = agg.groups["value"]["eer"]
    variante = p["sistemas"]["resnet50"]["variante"]
    lb = tabs["variantes_bootstrap"][(variante, "aggregate", "thousand", "vs_cnn", "reject", "a", "eer")]
    for campo, valor in (("estimate", est.estimate), ("ci_low", est.ci_low), ("ci_high", est.ci_high)):
        ex.controle(f"controle 8: aggregate: bootstrap da ResNet50 ({campo})", valor, comum.numero(lb[campo]),
                    tolerancia=tol, fonte=c["variantes_bootstrap"])
    return []


def analisar_listas(ex: comum.Execucao, p: Mapping, th: Base, folds_res: Mapping[int, dict]) -> dict:
    """C05.8: definições 33 a 35, com o controle 13 das listas."""
    pi = p["inspecao"]
    sem = p["sementes"]
    f = th.ident["indice"]
    falha = ~th.ok
    por_indice = {int(v): int((falha & (f == v)).sum()) for v in sorted(set(int(x) for x in f))}
    cotas = alocar_inspecao(por_indice, int(pi["n_falhas"]), int(pi["minimo_por_indice_com_falha"]))
    alocacao = [cotas.get(v, 0) for v in sorted(por_indice)]
    ex.controle("controle 13: alocação das falhas da lista de inspeção", json.dumps(alocacao),
                json.dumps([int(v) for v in pi["alocacao_esperada"]]), fonte="configs/complementar.yaml (inspecao)")
    cand_f = {v: list(th.ids[falha & (f == v)]) for v in cotas}
    cand_c = {v: list(th.ids[~falha & (f == v)]) for v in cotas}
    for v in cotas:
        if cotas[v] > len(cand_c[v]):
            raise comum.ErroComplementar(f"a cota do índice {v} passa dos sucessos disponíveis")
    falhas = sortear_por_indice(cand_f, cotas, comum.gerador(BLOCO, *[int(x) for x in sem["inspecao_falhas"]]))
    controles = sortear_por_indice(cand_c, cotas, comum.gerador(BLOCO, *[int(x) for x in sem["inspecao_controles"]]))
    ok_por_id = dict(zip(th.ids, th.ok))
    tipo_por_id = dict(zip(th.ids, th.tipo))
    todas = [i for v in falhas.values() for i in v] + [i for v in controles.values() for i in v]
    ex.controle("controle 13: falhas sorteadas com ok verdadeiro",
                sum(1 for v in falhas.values() for i in v if ok_por_id[i]), 0, fonte="definição 33")
    ex.controle("controle 13: controles sorteados com ok falso",
                sum(1 for v in controles.values() for i in v if not ok_por_id[i]), 0, fonte="definição 33")
    ex.controle("controle 13: imagens repetidas nas listas", len(todas) - len(set(todas)), 0, fonte="definição 33")
    n_total = int(pi["n_falhas"]) + int(pi["n_controles"])
    ex.controle("controle 13: tamanho da lista cega", len(todas), n_total, fonte="definição 34")
    cega = lista_cega(falhas, controles, comum.gerador(BLOCO, *[int(x) for x in sem["inspecao_ordem_cega"]]),
                      str(pi["prefixo_codigo"]))
    for linha in cega:
        linha["tipo_erro"] = tipo_por_id[linha["image_id"]] if linha["grupo"] == "falha" else ""
    n_ext = int(pi["n_extremos_por_tipo"])
    extremos = []
    for tipo in ("genuino", "impostor"):
        todas_ext = [linha for r in folds_res.values() for linha in r["extremos"][tipo]]
        extremos += ordenar_extremos(todas_ext, n_ext)
    return {"cotas": cotas, "alocacao": alocacao, "cega": cega, "extremos": extremos, "falhas_por_indice": por_indice}


def folds_de_teste_das_imagens(ex: comum.Execucao, p: Mapping) -> dict[str, int]:
    """Fold de teste de cada imagem do Thousand (``image_ids`` dos conjuntos de teste de todos os folds)."""
    out = {}
    for k in p["folds"]:
        caminho = ex.entrada(layout.pairs_path(ex.cfg, layout.thousand_pairset_name("test", int(k))))
        with np.load(caminho, allow_pickle=False) as d:
            for i in _txt(d["image_ids"]):
                out[str(i)] = int(k)
    return out


def registrar_contouring(ex: comum.Execucao, p: Mapping) -> dict:
    """Definição 32: registra ``contouring.py`` (SHA-256) e lê as linhas citadas, conferindo o seu conteúdo."""
    caminho = ex.entrada(p["entradas"]["contouring_openiris"])
    linhas = caminho.read_text(encoding="utf-8").splitlines()

    def linha(n: int) -> str:
        return linhas[n - 1] if n <= len(linhas) else ""

    citacoes = {14: linha(14), 32: linha(32), 116: linha(116), 117: linha(117)}
    esperado = {14: "rel_tr: NonNegativeFloat = 0.03", 32: "area_factor > rel_tr", 116: "if len(contours) != 1:",
                117: "Number of contours must be equal to 1."}
    for n, txt in esperado.items():
        ex.controle(f"definição 32: contouring.py, linha {n} contém {txt!r}", txt in citacoes[n], True,
                    fonte=p["entradas"]["contouring_openiris"])
    ex.controle("definição 32: contouring.py, linha 13 abre filter_polygon_areas",
                linha(13).startswith("def filter_polygon_areas("), True, fonte=p["entradas"]["contouring_openiris"])
    return {"sha256": comum.sha256_arquivo(caminho), "citacoes": citacoes}


# =============================================================================
# Orquestração
# =============================================================================

def calcular(ex: comum.Execucao, p: Mapping, folds: Sequence[int]) -> dict:
    """Calcula tudo em memória; todos os controles de regressão rodam aqui, antes de qualquer gravação."""
    t0 = time.time()
    tabs = _ler_tabelas_de_controle(ex, p)
    sementes = controle_sementes(ex, p, tabs["bootstrap_linhas"])
    bases = carregar_bases(ex, p)
    controles_codes(ex, p, bases)
    th = bases["thousand"]
    lote = controles_lote_piloto(ex, p, th)
    cache = ler_cache_e_q(ex, p, th)
    q = cache["q"]
    props = ler_image_props(ex, p, bases)
    contouring = registrar_contouring(ex, p)
    fold_img = folds_de_teste_das_imagens(ex, p)
    log.info("%s C05.1", _agora())
    c051 = analisar_falhas(ex, p, bases, lote)
    log.info("%s C05.2", _agora())
    c052 = analisar_qualidade(ex, p, bases, props, q)
    folds_res = {}
    for k in folds:
        folds_res[int(k)] = analisar_fold(ex, p, int(k), th, q, sementes, tabs)
    nao_conferidos = controles_agregados(ex, p, folds_res, tabs)
    listas = analisar_listas(ex, p, th, folds_res)
    log.info("%s cálculo concluído em %.0f s", _agora(), time.time() - t0)
    for b in bases.values():
        b.codes = None  # os códigos de íris não são usados depois dos controles 1 e 2
    return {"bases": bases, "lote": lote, "cache": cache, "props": props, "contouring": contouring,
            "fold_img": fold_img, "c051": c051, "c052": c052, "folds": folds_res, "listas": listas,
            "nao_conferidos": nao_conferidos, "sementes": sementes}


# =============================================================================
# Gravação: tabelas
# =============================================================================

class Contador:
    """Conta os intervalos produzidos pelo bloco (frase fixa (f))."""

    def __init__(self) -> None:
        self.n = 0

    def ic(self, g: Grandeza, nivel: float) -> dict:
        lo, hi, nv = intervalo(g, nivel)
        if np.isfinite(lo) and np.isfinite(hi):
            self.n += 1
        return {"ic_inf": lo, "ic_sup": hi, "n_validas": nv}


def _motivo(g: Grandeza) -> str:
    return "" if g.com_ic else (g.motivo_sem_ic or "sem IC")


def _soma_contagens(extras: Sequence[Mapping], chaves: Sequence[str]) -> dict:
    out = {}
    for ch in chaves:
        vals = [e.get(ch) for e in extras]
        out[ch] = int(sum(vals)) if vals and all(isinstance(v, (int, np.integer)) for v in vals) else None
    return out


def _agregar_serie(por_fold: Mapping[int, Grandeza]) -> Grandeza:
    return agregar_media([por_fold[k] for k in sorted(por_fold)])


def tabelas_estado(R: dict, p: Mapping, cont: Contador) -> dict:
    """Tabelas das definições 16 a 19 e as grandezas agregadas usadas na leitura."""
    nivel = float(p["bootstrap"]["nivel"])
    folds = sorted(R["folds"])
    linhas, linhas_eer, linhas_c = [], [], []
    agregados: dict = {}
    chaves = list(R["folds"][folds[0]]["c053"]["taxas"].keys())
    for ch in chaves:
        sistema, lim, tipo, st = ch
        gs = {k: R["folds"][k]["c053"]["taxas"][ch][0] for k in folds}
        ex_ = {k: R["folds"][k]["c053"]["taxas"][ch][1] for k in folds}
        for k in folds:
            linhas.append({"fold": k, "sistema": sistema, "limiar": lim, "tipo_par": tipo, "estado": st, **ex_[k],
                           "taxa": gs[k].valor, **cont.ic(gs[k], nivel), "motivo_sem_ic": _motivo(gs[k])})
        ag = _agregar_serie(gs)
        agregados[("taxa", *ch)] = ag
        linhas.append({"fold": AGREGADO, "sistema": sistema, "limiar": lim, "tipo_par": tipo, "estado": st,
                       **_soma_contagens(list(ex_.values()), ["n_pares", "n_individuos", "n_erros"]),
                       "taxa": ag.valor, **cont.ic(ag, nivel), "motivo_sem_ic": _motivo(ag)})
    for ch in R["folds"][folds[0]]["c053"]["eer"]:
        sistema, st = ch
        gs = {k: R["folds"][k]["c053"]["eer"][ch][0] for k in folds}
        ex_ = {k: R["folds"][k]["c053"]["eer"][ch][1] for k in folds}
        for k in folds:
            linhas_eer.append({"fold": k, "sistema": sistema, "estado": st, "eer": gs[k].valor, **cont.ic(gs[k], nivel),
                               **ex_[k]})
        ag = _agregar_serie(gs)
        agregados[("eer", sistema, st)] = ag
        linhas_eer.append({"fold": AGREGADO, "sistema": sistema, "estado": st, "eer": ag.valor, **cont.ic(ag, nivel),
                           **_soma_contagens(list(ex_.values()), ["n_genuinos", "n_individuos"])})
    # contrastes (definição 18)
    grupos = []
    for sistema in (SISTEMA_A, SISTEMA_R):
        for lim in p["limiares_a_priori"]:
            grupos.append(("fnmr", sistema, lim, lambda k, st, s=sistema, l=lim: R["folds"][k]["c053"]["taxas"][(s, l, "genuino", st)][0]))
            grupos.append(("fmr", sistema, lim, lambda k, st, s=sistema, l=lim: R["folds"][k]["c053"]["taxas"][(s, l, "impostor", st)][0]))
        grupos.append(("eer", sistema, "", lambda k, st, s=sistema: R["folds"][k]["c053"]["eer"][(s, st)][0]))
    for grandeza, sistema, lim, pega in grupos:
        for alto, baixo in p["contrastes_estado"]:
            nome_d = f"Δ{_sub(alto)}"
            nome_r = f"ρ{_sub(alto)}"
            dif = {k: diferenca(pega(k, alto), pega(k, baixo)) for k in folds}
            raz = {k: razao(pega(k, alto), pega(k, baixo)) for k in folds}
            for k in folds:
                for nome, gr in ((nome_d, dif[k]), (nome_r, raz[k])):
                    linhas_c.append({"fold": k, "sistema": sistema, "grandeza": grandeza, "limiar": lim, "contraste": nome,
                                     "valor": gr.valor, **cont.ic(gr, nivel), "n_celulas_excluidas": None})
            ag_d = _agregar_serie(dif)
            ag_r = agregar_razao([pega(k, alto) for k in folds], [pega(k, baixo) for k in folds])
            agregados[("contraste", grandeza, sistema, lim, nome_d)] = ag_d
            agregados[("contraste", grandeza, sistema, lim, nome_r)] = ag_r
            for nome, gr in ((nome_d, ag_d), (nome_r, ag_r)):
                linhas_c.append({"fold": AGREGADO, "sistema": sistema, "grandeza": grandeza, "limiar": lim,
                                 "contraste": nome, "valor": gr.valor, **cont.ic(gr, nivel), "n_celulas_excluidas": None})
    for (sistema, lim) in R["folds"][folds[0]]["c053"]["ajustado"]:
        gs = {k: R["folds"][k]["c053"]["ajustado"][(sistema, lim)][0] for k in folds}
        exc = {k: R["folds"][k]["c053"]["ajustado"][(sistema, lim)][1]["n_celulas_excluidas"] for k in folds}
        for k in folds:
            linhas_c.append({"fold": k, "sistema": sistema, "grandeza": "fnmr", "limiar": lim, "contraste": "Δ₁ᵃ",
                             "valor": gs[k].valor, **cont.ic(gs[k], nivel), "n_celulas_excluidas": exc[k]})
        ag = _agregar_serie(gs)
        agregados[("contraste", "fnmr", sistema, lim, "Δ₁ᵃ")] = ag
        linhas_c.append({"fold": AGREGADO, "sistema": sistema, "grandeza": "fnmr", "limiar": lim, "contraste": "Δ₁ᵃ",
                         "valor": ag.valor, **cont.ic(ag, nivel), "n_celulas_excluidas": None})
    return {"linhas": linhas, "eer": linhas_eer, "contrastes": linhas_c, "agregados": agregados}


def _sub(n: int) -> str:
    return "₀₁₂₃₄₅₆₇₈₉"[int(n)]


def tabelas_quadros(R: dict, p: Mapping, cont: Contador) -> dict:
    """Tabelas das definições 21 a 23."""
    nivel = float(p["bootstrap"]["nivel"])
    folds = sorted(R["folds"])
    mapa = []
    por_chave: dict = {}
    for k in folds:
        for linha in R["folds"][k]["c054"]["mapa"]:
            mapa.append({"fold": k, **linha})
            por_chave.setdefault((linha["sistema"], linha["conjunto"], linha["limiar"].split(":", 1)[0] if linha["limiar"] else "",
                                  linha["i"], linha["j"]), []).append(linha)
    for (sistema, conjunto, _, i, j), lst in por_chave.items():
        mapa.append({"fold": "media", "sistema": sistema, "conjunto": conjunto, "limiar": lst[0]["limiar"],
                     "valor_limiar": None, "i": i, "j": j, "n_genuinos": int(sum(x["n_genuinos"] for x in lst)),
                     "n_erros": int(sum(x["n_erros"] for x in lst)),
                     "fnmr": None if lst[0]["fnmr"] is None else float(np.mean([x["fnmr"] for x in lst])),
                     "fracao_sem_comparacao_B": float(np.mean([x["fracao_sem_comparacao_B"] for x in lst]))})
    blocos = []
    agregados: dict = {}
    for chave in R["folds"][folds[0]]["c054"]["blocos"]:
        grandeza, sistema, conjunto, alvo, lim = chave
        por_bloco = {nb: {k: R["folds"][k]["c054"]["blocos"][chave][nb][0] for k in folds}
                     for nb in ("iniciais", "mistos", "finais")}
        limiares_k = {k: R["folds"][k]["c054"]["blocos"][chave].get("_t") for k in folds}
        def linha_base(k, nome, gr):
            return {"fold": k, "sistema": sistema, "grandeza": grandeza, "conjunto": conjunto, "alvo": alvo,
                    "limiar": lim, "valor_limiar": limiares_k[k] if k != AGREGADO else None, "bloco": nome,
                    "valor": gr.valor, **cont.ic(gr, nivel)}
        for k in folds:
            for nb, d in por_bloco.items():
                blocos.append(linha_base(k, nb, d[k]))
            for x, y in p["quadros"]["contrastes_bloco"]:
                blocos.append(linha_base(k, f"{x} − {y}", diferenca(por_bloco[x][k], por_bloco[y][k])))
        for nb, d in por_bloco.items():
            ag = _agregar_serie(d)
            agregados[(chave, nb)] = ag
            blocos.append(linha_base(AGREGADO, nb, ag))
        for x, y in p["quadros"]["contrastes_bloco"]:
            ag = _agregar_serie({k: diferenca(por_bloco[x][k], por_bloco[y][k]) for k in folds})
            agregados[(chave, f"{x} − {y}")] = ag
            blocos.append(linha_base(AGREGADO, f"{x} − {y}", ag))
    dist = []
    faixas = R["folds"][folds[0]]["c054"]["faixas"]
    alto, baixo = (nome_faixa(v) for v in p["quadros"]["contraste_faixas"])
    combos = sorted({(s, c_) for (_, s, c_) in R["folds"][folds[0]]["c054"]["distancia"]},
                    key=lambda x: ((SISTEMA_A, SISTEMA_B, SISTEMA_R).index(x[0]), x[1]))
    for sistema, conj in combos:
        for nome in faixas:
            gs = {k: R["folds"][k]["c054"]["distancia"][(nome, sistema, conj)][0] for k in folds}
            ex_ = {k: R["folds"][k]["c054"]["distancia"][(nome, sistema, conj)][1] for k in folds}
            for k in folds:
                dist.append({"fold": k, "faixa": nome, "sistema": sistema, "conjunto_politica": conj, "eer": gs[k].valor,
                             **cont.ic(gs[k], nivel), **ex_[k]})
            ag = _agregar_serie(gs)
            agregados[("faixa", sistema, conj, nome)] = ag
            dist.append({"fold": AGREGADO, "faixa": nome, "sistema": sistema, "conjunto_politica": conj, "eer": ag.valor,
                         **cont.ic(ag, nivel), "n_genuinos": int(sum(e["n_genuinos"] for e in ex_.values())),
                         "fracao_sem_comparacao_B": float(np.mean([e["fracao_sem_comparacao_B"] for e in ex_.values()]))})
        difs = {k: diferenca(R["folds"][k]["c054"]["distancia"][(alto, sistema, conj)][0],
                             R["folds"][k]["c054"]["distancia"][(baixo, sistema, conj)][0]) for k in folds}
        nome_c = f"EER({alto}) − EER({baixo})"
        for k in folds:
            dist.append({"fold": k, "faixa": nome_c, "sistema": sistema, "conjunto_politica": conj, "eer": difs[k].valor,
                         **cont.ic(difs[k], nivel), "n_genuinos": None, "fracao_sem_comparacao_B": None})
        ag = _agregar_serie(difs)
        agregados[("faixa", sistema, conj, nome_c)] = ag
        dist.append({"fold": AGREGADO, "faixa": nome_c, "sistema": sistema, "conjunto_politica": conj, "eer": ag.valor,
                     **cont.ic(ag, nivel), "n_genuinos": None, "fracao_sem_comparacao_B": None})
    return {"mapa": mapa, "blocos": blocos, "distancia": dist, "agregados": agregados, "contraste_faixas": nome_c_geral(p)}


def nome_c_geral(p: Mapping) -> str:
    alto, baixo = (nome_faixa(v) for v in p["quadros"]["contraste_faixas"])
    return f"EER({alto}) − EER({baixo})"


def tabelas_individuos(R: dict, p: Mapping, cont: Contador) -> dict:
    """Tabelas das definições 24 a 26."""
    nivel = float(p["bootstrap"]["nivel"])
    pcts = list(p["concentracao_A"]["percentis_referencia"])
    folds = sorted(R["folds"])
    ind = [{"fold": k, **linha} for k in folds for linha in R["folds"][k]["c055"]["individuo"]]
    lado = []
    agregados: dict = {}
    for chave in R["folds"][folds[0]]["c055"]["lado"]:
        sistema, lim = chave
        for nome in ("L", "R", "L−R"):
            gs = {k: R["folds"][k]["c055"]["lado"][chave][nome] for k in folds}
            for k in folds:
                lado.append({"fold": k, "sistema": sistema, "limiar": lim, "lado": nome, "fnmr": gs[k].valor,
                             **cont.ic(gs[k], nivel)})
            ag = _agregar_serie(gs)
            agregados[("lado", sistema, lim, nome)] = ag
            lado.append({"fold": AGREGADO, "sistema": sistema, "limiar": lim, "lado": nome, "fnmr": ag.valor,
                         **cont.ic(ag, nivel)})
    conc = []
    for chave in R["folds"][folds[0]]["c055"]["concentracao"]:
        sistema, lim = chave
        nomes = list(R["folds"][folds[0]]["c055"]["concentracao"][chave])
        for nome in nomes:
            obs = {k: R["folds"][k]["c055"]["concentracao"][chave][nome] for k in folds}
            refs = {k: R["folds"][k]["c055"]["perm"][chave].get(nome) for k in folds}
            for k in folds:
                pc = percentis_referencia(refs[k], pcts) if refs[k] is not None else [None] * 3
                conc.append({"fold": k, "sistema": sistema, "limiar": lim, "estatistica": nome, "observado": obs[k],
                             "ref_p025": pc[0], "ref_p50": pc[1], "ref_p975": pc[2]})
            obs_ag = float(np.mean(list(obs.values())))
            if all(r is not None for r in refs.values()):
                ref_ag = np.vstack([refs[k] for k in folds]).mean(axis=0)
                pc = percentis_referencia(ref_ag, pcts)
            else:
                pc = [None] * 3
            agregados[("conc", sistema, lim, nome)] = {"observado": obs_ag, "ref": pc}
            conc.append({"fold": AGREGADO, "sistema": sistema, "limiar": lim, "estatistica": nome, "observado": obs_ag,
                         "ref_p025": pc[0], "ref_p50": pc[1], "ref_p975": pc[2]})
        for k in folds:
            curva = R["folds"][k]["c055"]["curvas"][chave]
            for n, v in enumerate(curva, start=1):
                conc.append({"fold": k, "sistema": sistema, "limiar": lim, "estatistica": f"L({n}/{curva.size})",
                             "observado": float(v), "ref_p025": None, "ref_p50": None, "ref_p975": None})
    return {"individuo": ind, "lado": lado, "concentracao": conc, "agregados": agregados}


def tabelas_descarte(R: dict, p: Mapping, cont: Contador) -> dict:
    """Tabelas das definições 27 a 31."""
    nivel = float(p["bootstrap"]["nivel"])
    pd = p["descarte"]
    folds = sorted(R["folds"])
    grade = R["folds"][folds[0]]["c056"]["grade"]
    curvas_l, contr_l = [], []
    agregados: dict = {}
    for nome_curva in pd["curvas"]:
        for alvo in p["alvos_fmr"]:
            for m in grade:
                ch = (nome_curva, float(alvo), m)
                gs = {k: R["folds"][k]["c056"]["curvas"][ch][0] for k in folds}
                ex_ = {k: R["folds"][k]["c056"]["curvas"][ch][1] for k in folds}
                for k in folds:
                    e = ex_[k]
                    curvas_l.append({"fold": k, "curva": nome_curva, "alvo": float(alvo), "m": m, "r": e["r"],
                                     "n_descartadas": e["n_descartadas"], "fracao_imagens": e["fracao_imagens"],
                                     "fracao_genuinos_restantes": e["fracao_genuinos_restantes"],
                                     "fracao_impostores_restantes": e["fracao_impostores_restantes"], "limiar": e["limiar"],
                                     "fnmr": gs[k].valor, **cont.ic(gs[k], nivel), "fmr_restante": e["fmr_restante"]})
                ag = _agregar_serie(gs)
                media = {c_: float(np.mean([ex_[k][c_] for k in folds])) for c_ in
                         ("r", "fracao_imagens", "fracao_genuinos_restantes", "fracao_impostores_restantes", "fmr_restante")}
                agregados[("curva", *ch)] = (ag, media)
                curvas_l.append({"fold": AGREGADO, "curva": nome_curva, "alvo": float(alvo), "m": m, "r": media["r"],
                                 "n_descartadas": None, "fracao_imagens": media["fracao_imagens"],
                                 "fracao_genuinos_restantes": media["fracao_genuinos_restantes"],
                                 "fracao_impostores_restantes": media["fracao_impostores_restantes"], "limiar": None,
                                 "fnmr": ag.valor, **cont.ic(ag, nivel), "fmr_restante": media["fmr_restante"]})
    for x, y in pd["contrastes"]:
        for alvo in p["alvos_fmr"]:
            for m in grade:
                difs = {k: diferenca(R["folds"][k]["c056"]["curvas"][(x, float(alvo), m)][0],
                                     R["folds"][k]["c056"]["curvas"][(y, float(alvo), m)][0]) for k in folds}
                nome = f"{x} − {y}"
                for k in folds:
                    contr_l.append({"fold": k, "contraste": nome, "alvo": float(alvo), "m": m,
                                    "r": R["folds"][k]["c056"]["curvas"][(x, float(alvo), m)][1]["r"], "valor": difs[k].valor,
                                    **cont.ic(difs[k], nivel)})
                ag = _agregar_serie(difs)
                agregados[("contraste", nome, float(alvo), m)] = ag
                contr_l.append({"fold": AGREGADO, "contraste": nome, "alvo": float(alvo), "m": m,
                                "r": agregados[("curva", x, float(alvo), m)][1]["r"], "valor": ag.valor, **cont.ic(ag, nivel)})
    red = pd["reducao"]
    m_fim = str(int(round(float(red["r_final"]) * float(pd["divisor_r"]))))
    m_ini = str(int(round(float(red["r_inicial"]) * float(pd["divisor_r"]))))
    for alvo in red["alvos"]:
        difs = {k: diferenca(R["folds"][k]["c056"]["curvas"][(red["curva"], float(alvo), m_fim)][0],
                             R["folds"][k]["c056"]["curvas"][(red["curva"], float(alvo), m_ini)][0]) for k in folds}
        nome = f"reducao {red['curva']}: FNMR(r = {float(red['r_final']):.2f}) − FNMR(r = {float(red['r_inicial']):g})"
        for k in folds:
            contr_l.append({"fold": k, "contraste": nome, "alvo": float(alvo), "m": f"{m_fim}−{m_ini}",
                            "r": float(red["r_final"]), "valor": difs[k].valor, **cont.ic(difs[k], nivel)})
        ag = _agregar_serie(difs)
        agregados[("reducao", float(alvo))] = ag
        contr_l.append({"fold": AGREGADO, "contraste": nome, "alvo": float(alvo), "m": f"{m_fim}−{m_ini}",
                        "r": float(red["r_final"]), "valor": ag.valor, **cont.ic(ag, nivel)})
    quart = []
    for chave in R["folds"][folds[0]]["c056"]["quartis"]:
        sistema, nome_v, lim = chave
        nomes = list(R["folds"][folds[0]]["c056"]["quartis"][chave][0])
        for nq in nomes:
            gs = {k: R["folds"][k]["c056"]["quartis"][chave][0][nq][0] for k in folds}
            ns = {k: R["folds"][k]["c056"]["quartis"][chave][0][nq][1]["n_genuinos"] for k in folds}
            for k in folds:
                cortes = R["folds"][k]["c056"]["quartis"][chave][1]
                quart.append({"fold": k, "sistema": sistema, "variavel": nome_v, "limiar": lim, "quartil": nq,
                              "cortes": json.dumps([float(x) for x in cortes]), "n_genuinos": ns[k], "fnmr": gs[k].valor,
                              **cont.ic(gs[k], nivel)})
            ag = _agregar_serie(gs)
            agregados[("quartil", sistema, nome_v, lim, nq)] = ag
            quart.append({"fold": AGREGADO, "sistema": sistema, "variavel": nome_v, "limiar": lim, "quartil": nq,
                          "cortes": "", "n_genuinos": int(sum(ns.values())), "fnmr": ag.valor, **cont.ic(ag, nivel)})
    r_b = {k: R["folds"][k]["c056"]["r_B"] for k in folds}
    return {"curvas": curvas_l, "contrastes": contr_l, "quartis": quart, "agregados": agregados, "r_B": r_b}


def tabela_auc(R: dict, p: Mapping, cont: Contador) -> list[dict]:
    nivel = float(p["bootstrap"]["nivel"])
    linhas = []
    for item in R["c052"]["auc"]:
        g = item["grandeza"]
        linhas.append({"base": item["base"], "variavel": item["variavel"], "tipo": item["tipo"], "auc": g.valor,
                       **{k: v for k, v in cont.ic(g, nivel).items()},
                       "n_individuos_com_falha": item["n_individuos_com_falha"], "n_retiradas": item["n_retiradas"]})
    return linhas


def tabela_falhas_imagens(R: dict, p: Mapping) -> list[dict]:
    """``falhas_imagens.csv``: uma linha por imagem sem template (q e fold_teste só no Thousand)."""
    tx = p["taxonomia"]
    linhas = []
    q = R["cache"]["q"]
    for b in p["bases"]:
        base = R["bases"][b]
        for n in np.flatnonzero(~base.ok):
            iid = str(base.ids[n])
            linhas.append({
                "base": b, "image_id": iid, "individuo": str(base.ident["individuo"][n]), "lado": str(base.ident["lado"][n]),
                "indice": int(base.ident["indice"][n]), "origem": str(base.origem[n]), "etapa": str(base.etapa[n]),
                "tipo": str(base.tipo[n]), "mensagem_normalizada": normalizar_mensagem(base.mensagem[n], tx["regex_numero"],
                                                                                       tx["marcador_numero"]),
                "lote_piloto": bool(R["lote"][n]) if b == "thousand" else None,
                "q": float(q[n]) if b == "thousand" else None,
                "fold_teste": R["fold_img"].get(iid) if b == "thousand" else None,
            })
    return linhas


COLUNAS = {
    "falhas_mensagens": ["base", "origem", "etapa", "tipo", "mensagem_normalizada", "mensagem_exemplo", "n",
                         "n_mensagens_exatas", "n_imagens", "taxa"],
    "falhas_por_indice": ["base", "indice", "n_imagens", "n_falhas", "taxa", "n_algoritmo", "n_validador", "n_lote_piloto"],
    "falhas_por_lado": ["base", "lado", "n_imagens", "n_falhas", "taxa"],
    "falhas_por_olho_hist": ["base", "unidade", "n_imagens_da_unidade", "k", "n_unidades"],
    "falhas_concentracao": ["base", "estatistica", "observado", "ref_p025", "ref_p50", "ref_p975", "n_permutacoes", "estrato"],
    "falhas_imagens": ["base", "image_id", "individuo", "lado", "indice", "origem", "etapa", "tipo", "mensagem_normalizada",
                       "lote_piloto", "q", "fold_teste"],
    "qualidade_openiris": ["base", "indice", "campo", "n_com_template", "n_finitos", "mediana", "q25", "q75",
                           "n_falhas_com_valor"],
    "propriedades_imagem": ["base", "variavel", "estrato", "grupo", "n", "mediana"],
    "propriedades_auc": ["base", "variavel", "tipo", "auc", "ic_inf", "ic_sup", "n_validas", "n_individuos_com_falha",
                         "n_retiradas"],
    "erros_estado": ["fold", "sistema", "limiar", "tipo_par", "estado", "n_pares", "n_individuos", "n_erros", "taxa", "ic_inf",
                     "ic_sup", "n_validas", "motivo_sem_ic"],
    "erros_estado_eer": ["fold", "sistema", "estado", "eer", "ic_inf", "ic_sup", "n_validas", "n_genuinos", "n_individuos"],
    "erros_estado_contrastes": ["fold", "sistema", "grandeza", "limiar", "contraste", "valor", "ic_inf", "ic_sup", "n_validas",
                                "n_celulas_excluidas"],
    "quadros_mapa": ["fold", "sistema", "conjunto", "limiar", "valor_limiar", "i", "j", "n_genuinos", "n_erros", "fnmr",
                     "fracao_sem_comparacao_B"],
    "quadros_blocos": ["fold", "sistema", "grandeza", "conjunto", "alvo", "limiar", "valor_limiar", "bloco", "valor", "ic_inf",
                       "ic_sup", "n_validas"],
    "quadros_distancia": ["fold", "faixa", "sistema", "conjunto_politica", "eer", "ic_inf", "ic_sup", "n_validas",
                          "n_genuinos", "fracao_sem_comparacao_B"],
    "erros_por_individuo": ["fold", "sistema", "individuo", "n_genuinos", "n_fnm_fmr_0.01", "n_fnm_fmr_0.001",
                            "n_imagens_sem_template_B"],
    "erros_por_olho": ["fold", "sistema", "limiar", "lado", "fnmr", "ic_inf", "ic_sup", "n_validas"],
    "concentracao_erros_A": ["fold", "sistema", "limiar", "estatistica", "observado", "ref_p025", "ref_p50", "ref_p975"],
    "erro_descarte": ["fold", "curva", "alvo", "m", "r", "n_descartadas", "fracao_imagens", "fracao_genuinos_restantes",
                      "fracao_impostores_restantes", "limiar", "fnmr", "ic_inf", "ic_sup", "n_validas", "fmr_restante"],
    "erro_descarte_contrastes": ["fold", "contraste", "alvo", "m", "r", "valor", "ic_inf", "ic_sup", "n_validas"],
    "erros_quartil_q": ["fold", "sistema", "variavel", "limiar", "quartil", "cortes", "n_genuinos", "fnmr", "ic_inf", "ic_sup",
                        "n_validas"],
    "inspecao_lista_cega": ["codigo", "image_id"],
    "inspecao_chave": ["codigo", "grupo", "indice", "tipo_erro"],
    "inspecao_extremos": ["fold", "tipo", "image_id_a", "image_id_b", "escore", "limiar", "margem", "estado_B"],
}


def _gravar_csv(ex: comum.Execucao, nome: str, linhas: Sequence[Mapping], colunas: Sequence[str]) -> Path:
    """CSV com as colunas da especificação e, por último, a coluna ``rotulo`` (o rótulo da execução)."""
    cols = list(colunas) + ["rotulo"]
    return ex.csv(nome, [{**{c: r.get(c) for c in colunas}, "rotulo": ex.rotulo} for r in linhas], cols)


# =============================================================================
# Gravação: leituras previstas, relatório, nota, figuras
# =============================================================================

def _pct(v: Any) -> str:
    return "n/d" if v is None or not np.isfinite(v) else "{:.2f}".format(100.0 * float(v))


def _pp(v: Any) -> str:
    return _pct(v)


def _rz(v: Any) -> str:
    return "n/d" if v is None or not np.isfinite(v) else "{:.2f}".format(float(v))


def _um_decimal(v: Any) -> str:
    return "n/d" if v is None or not np.isfinite(v) else "{:.1f}".format(float(v))


def _tres_decimais(v: Any) -> str:
    return "n/d" if v is None or not np.isfinite(v) else "{:.3f}".format(float(v))


def _auc(v: Any) -> str:
    return "n/d" if v is None or not np.isfinite(v) else "{:.3f}".format(float(v))


def _ic_txt(g: Grandeza, nivel: float, fmt) -> str:
    lo, hi, _ = intervalo(g, nivel)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "sem IC"
    return f"[{fmt(lo)}; {fmt(hi)}]"


def posicao_ic(g: Grandeza, nivel: float, referencia: float = 0.0) -> str:
    """Leitura prevista: ``acima``, ``contem`` ou ``abaixo`` da referência, pelo IC de 95%; ``sem_ic`` sem intervalo."""
    lo, hi, _ = intervalo(g, nivel)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "sem_ic"
    if lo > referencia:
        return "acima"
    if hi < referencia:
        return "abaixo"
    return "contem"


def leituras(R: dict, p: Mapping, T: dict) -> dict:
    """Resultados principais R1 a R14 com as frases da Leitura prevista (regra mecânica, preenchida com os números)."""
    nivel = float(p["bootstrap"]["nivel"])
    out: dict[str, dict] = {}
    # R1
    est = R["c051"]["estatisticas"]["thousand"]
    conc = {r["estatistica"]: r for r in T["falhas_concentracao"] if r["base"] == "thousand"}

    def faixa(nome):
        r = conc[nome]
        return posicao_na_faixa(r["observado"], r["ref_p025"], r["ref_p975"]), r

    pos_s, r_s = faixa("parcela_topo_0.10")
    pos_k, r_k = faixa("concordancia_no_olho")
    pos_o, r_o = faixa("olhos_com_falha")
    f_s = {"acima": "as falhas de B se concentram nos indivíduos com mais falhas além do que a distribuição das falhas "
                    "por índice de quadro produziria com rótulos independentes do olho",
           "dentro": "a concentração por indivíduo é compatível com a que a distribuição por índice produz sozinha",
           "abaixo": "as falhas são menos concentradas do que essa referência"}
    f_k = {"acima": "dado que uma imagem de um olho falhou, outra imagem do mesmo olho falha mais do que a referência "
                    "produziria", "dentro": "compatível com a referência", "abaixo": "menos do que a referência"}
    f_o = {"abaixo": "as falhas ocupam menos olhos do que a referência produziria, o que indica agrupamento por olho",
           "dentro": "compatível", "acima": "ocupam mais olhos do que a referência"}
    out["R1"] = {
        "analise": "C05.1", "base": "thousand", "estatistica": "S(10%)", "observado": r_s["observado"],
        "referencia": [r_s["ref_p025"], r_s["ref_p50"], r_s["ref_p975"]], "posicao": pos_s,
        "kappa": {"observado": r_k["observado"], "referencia": [r_k["ref_p025"], r_k["ref_p50"], r_k["ref_p975"]],
                  "posicao": pos_k, "frase": f_k.get(pos_k, "")},
        "olhos_com_falha": {"observado": r_o["observado"], "referencia": [r_o["ref_p025"], r_o["ref_p50"], r_o["ref_p975"]],
                            "posicao": pos_o, "frase": f_o.get(pos_o, "")},
        "n_falhas": int((~R["bases"]["thousand"].ok).sum()),
        "frase": (f"S(10%) = {_pct(r_s['observado'])}% (referência {_pct(r_s['ref_p025'])} a {_pct(r_s['ref_p975'])}%): "
                  f"{f_s.get(pos_s, '')}. κ = {_rz(r_k['observado'])} (referência {_rz(r_k['ref_p025'])} a "
                  f"{_rz(r_k['ref_p975'])}): {f_k.get(pos_k, '')}. Olhos com falha: {int(r_o['observado'])} (referência "
                  f"{r_o['ref_p025']:.1f} a {r_o['ref_p975']:.1f}): {f_o.get(pos_o, '')}."),
    }
    del est
    # R2
    item = next(a for a in R["c052"]["auc"] if a["base"] == "thousand" and a["variavel"] == "q" and a["tipo"] == "estratificada")
    g = item["grandeza"]
    pos = posicao_ic(g, nivel, 0.5)
    ic = _ic_txt(g, nivel, _auc)
    f2 = {"acima": f"no mesmo índice de quadro, as imagens sem template de B têm q maior que as com template (AUC {_auc(g.valor)} {ic})",
          "contem": f"no mesmo índice de quadro, as imagens sem template de B e as com template não se distinguem por q nesta "
                    f"amostra (AUC {_auc(g.valor)} {ic})",
          "abaixo": f"no mesmo índice de quadro, as imagens sem template de B têm q menor que as com template (AUC {_auc(g.valor)} {ic})",
          "sem_ic": f"sem IC (regra dos 30): {item['n_individuos_com_falha']} indivíduos com falha; AUC {_auc(g.valor)}"}
    out["R2"] = _r(g, nivel, pos, f2[pos], analise="C05.2", grandeza="AUC estratificada de q (Thousand)")
    # R3 e R4
    A = SISTEMA_A
    lim = p["limiar_principal"]
    ag = T["estado"]["agregados"]
    d1 = ag[("contraste", "fnmr", A, lim, "Δ₁")]
    r1 = ag[("contraste", "fnmr", A, lim, "ρ₁")]
    f1 = ag[("taxa", A, lim, "genuino", 1)]
    f0 = ag[("taxa", A, lim, "genuino", 0)]
    pos3 = posicao_ic(d1, nivel)
    nums = (f"(FNMR {_pct(f1.valor)}% contra {_pct(f0.valor)}%; diferença {_pp(d1.valor)} p.p. {_ic_txt(d1, nivel, _pp)}; "
            f"razão {_rz(r1.valor)} {_ic_txt(r1, nivel, _rz)})")
    f3 = {"acima": f"nos genuínos em que B não extrai uma das imagens, A erra mais que nos genuínos em que B extrai as duas {nums}",
          "contem": f"a FNMR de A não se distingue entre os dois estados nesta amostra {nums}",
          "abaixo": f"nos genuínos em que B não extrai uma das imagens, A erra menos que nos genuínos em que B extrai as duas {nums}",
          "sem_ic": f"sem IC (regra dos 30); contagens nas tabelas {nums}"}
    out["R3"] = _r(d1, nivel, pos3, f3[pos3], analise="C05.3", grandeza=f"Δ₁ de A no limiar a priori {lim}",
                   fnmr_estado1=f1.valor, fnmr_estado0=f0.valor, razao=r1.valor, razao_ic=list(intervalo(r1, nivel)[:2]))
    d1a = ag[("contraste", "fnmr", A, lim, "Δ₁ᵃ")]
    pos4 = posicao_ic(d1a, nivel)
    if pos3 == "acima" and pos4 == "acima":
        f4 = "a diferença persiste entre pares do mesmo par de índices de quadro"
    elif pos3 == "acima" and pos4 == "contem":
        f4 = ("depois da padronização pelo par de índices, a diferença não se distingue de zero nesta amostra; o estado de B "
              "e o par de índices não se separam com estes dados")
    else:
        f4 = "os dois valores são relatados sem leitura adicional"
    f4 = f"{f4} (Δ₁ᵃ {_pp(d1a.valor)} p.p. {_ic_txt(d1a, nivel, _pp)}; Δ₁ {_pp(d1.valor)} p.p. {_ic_txt(d1, nivel, _pp)})"
    out["R4"] = _r(d1a, nivel, pos4, f4, analise="C05.3", grandeza=f"Δ₁ᵃ de A no limiar a priori {lim}")
    # R5
    qa = T["quadros"]["agregados"]
    ch_b = ("b", A, "todos", float(p["alvo_fmr_mapas"]), lim)
    mi = qa[(ch_b, "mistos − iniciais")]
    pos5 = posicao_ic(mi, nivel)
    nums5 = (f"(mistos {_pct(qa[(ch_b, 'mistos')].valor)}%, iniciais {_pct(qa[(ch_b, 'iniciais')].valor)}%; diferença "
             f"{_pp(mi.valor)} p.p. {_ic_txt(mi, nivel, _pp)})")
    f5 = {"acima": "A erra mais em pares mistos que em pares iniciais", "contem": "A não se distingue em pares mistos e em pares iniciais",
          "abaixo": "A erra menos em pares mistos que em pares iniciais", "sem_ic": "sem IC (regra dos 30)"}
    out["R5"] = _r(mi, nivel, pos5, f"{f5[pos5]} {nums5}", analise="C05.4", grandeza=f"mistos − iniciais, FNMR de A ({lim})")
    # R6 e R7
    nome_c = nome_c_geral(p)
    for rr, sistema, conj, sujeito in (("R6", A, "todos_reject", "o EER de A"),
                                       ("R7", SISTEMA_B, "comum_omit", "o EER de B nos pares em comum")):
        gd = qa[("faixa", sistema, conj, nome_c)]
        pos_ = posicao_ic(gd, nivel)
        verbo = {"acima": "cresce", "contem": "não se distingue", "abaixo": "diminui", "sem_ic": "sem IC"}[pos_]
        frase = (f"{sujeito} {verbo} da distância de 1 quadro para a de 6 a 9 quadros ({_pp(gd.valor)} p.p. "
                 f"{_ic_txt(gd, nivel, _pp)})")
        out[rr] = _r(gd, nivel, pos_, frase, analise="C05.4", grandeza=f"{nome_c}, {sistema}, {conj}")
    # R8
    ia = T["individuos"]["agregados"]
    cc = ia[("conc", A, lim, "parcela_topo_0.10")]
    pos8 = posicao_na_faixa(cc["observado"], cc["ref"][0], cc["ref"][2])
    f8 = {"acima": "os erros de A se concentram nos indivíduos com mais erros além do que a taxa de erro de cada par de "
                   "índices produziria com erros independentes do indivíduo; como a referência permuta pares e cada imagem "
                   "entra em nove genuínos do mesmo olho, a concentração pode vir de imagens difíceis, e não só do indivíduo",
          "dentro": "compatível com a referência", "abaixo": "menos concentrados do que a referência",
          "sem_referencia": "sem referência"}
    out["R8"] = {"analise": "C05.5", "grandeza": f"S(10%) de A no limiar a priori {lim}", "observado": cc["observado"],
                 "referencia": cc["ref"], "posicao": pos8,
                 "frase": f"S(10%) = {_pct(cc['observado'])}% (referência {_pct(cc['ref'][0])} a {_pct(cc['ref'][2])}%): {f8[pos8]}"}
    # R9
    lr = ia[("lado", A, lim, "L−R")]
    pos9 = posicao_ic(lr, nivel)
    f9 = {"acima": "a FNMR de A é maior no olho esquerdo", "contem": "a FNMR de A não se distingue entre os lados",
          "abaixo": "a FNMR de A é maior no olho direito", "sem_ic": "sem IC (regra dos 30)"}
    out["R9"] = _r(lr, nivel, pos9, f"{f9[pos9]} (L − R {_pp(lr.valor)} p.p. {_ic_txt(lr, nivel, _pp)})",
                   analise="C05.5", grandeza=f"L − R de A ({lim})")
    # R10 e R11
    da = T["descarte"]["agregados"]
    alvo = 0.001
    c10 = da[("contraste", "A_q_recalibrado − B_ordemB_recalibrado", alvo, "r_B")]
    fmr_a = da[("curva", "A_q_recalibrado", alvo, "r_B")][1]["fmr_restante"]
    fmr_b = da[("curva", "B_ordemB_recalibrado", alvo, "r_B")][1]["fmr_restante"]
    pos10 = posicao_ic(c10, nivel)
    f10 = {"acima": "com a mesma fração de imagens descartada, A, descartando por q, tem FNMR maior que B descartando as "
                    "imagens que ele próprio recusa",
           "contem": "com a mesma fração de imagens descartada, os dois não se distinguem",
           "abaixo": "com a mesma fração de imagens descartada, A tem FNMR menor", "sem_ic": "sem IC (regra dos 30)"}
    out["R10"] = _r(c10, nivel, pos10, f"{f10[pos10]} ({_pp(c10.valor)} p.p. {_ic_txt(c10, nivel, _pp)}) (limiares fixados "
                                       f"em r = 0; FMR realizada nos impostores restantes: A {_pct(fmr_a)}%, B {_pct(fmr_b)}%)",
                    analise="C05.6", grandeza="A_q_recalibrado − B_ordemB_recalibrado em r_B, FMR 0,1%",
                    fmr_restante_A=fmr_a, fmr_restante_B=fmr_b)
    c11 = da[("contraste", "A_ordemB_recalibrado − A_q_recalibrado", alvo, "r_B")]
    pos11 = posicao_ic(c11, nivel)
    f11 = {"abaixo": "descartar as imagens que B recusa reduz a FNMR de A mais que descartar a mesma quantidade por q",
           "contem": "descartar as imagens que B recusa e descartar a mesma quantidade por q não se distinguem na FNMR de A",
           "acima": "descartar as imagens que B recusa reduz a FNMR de A menos que descartar a mesma quantidade por q",
           "sem_ic": "sem IC (regra dos 30)"}
    out["R11"] = _r(c11, nivel, pos11, f"{f11[pos11]} ({_pp(c11.valor)} p.p. {_ic_txt(c11, nivel, _pp)})", analise="C05.6",
                    grandeza="A_ordemB_recalibrado − A_q_recalibrado em r_B, FMR 0,1%")
    c12 = da[("reducao", alvo)]
    pos12 = posicao_ic(c12, nivel)
    f12 = {"abaixo": "descartar 10% das imagens de menor q reduz a FNMR de A no limiar de validação",
           "contem": "descartar 10% das imagens de menor q não altera a FNMR de A no limiar de validação de modo distinguível "
                     "nesta amostra",
           "acima": "descartar 10% das imagens de menor q aumenta a FNMR de A no limiar de validação",
           "sem_ic": "sem IC (regra dos 30)"}
    out["R12"] = _r(c12, nivel, pos12, f"{f12[pos12]} ({_pp(c12.valor)} p.p. {_ic_txt(c12, nivel, _pp)})", analise="C05.6",
                    grandeza="FNMR(0,10) − FNMR(0) de A_q_apriori, FMR 0,1%")
    qd = T["descarte"]["agregados"]
    alto, baixo = (f"Q{int(v)}" for v in p["quartis_q"]["contraste"])
    nq = f"{alto}−{baixo}"
    g13 = qd[("quartil", A, "q_min", lim, nq)]
    pos13 = posicao_ic(g13, nivel)
    f13 = {"abaixo": "A erra menos nos pares cujo pior q está no quartil superior do que nos do quartil inferior",
           "contem": "a FNMR de A não se distingue entre os pares cujo pior q está no quartil superior e os do quartil inferior",
           "acima": "A erra mais nos pares cujo pior q está no quartil superior do que nos do quartil inferior",
           "sem_ic": "sem IC (regra dos 30)"}
    out["R13"] = _r(g13, nivel, pos13, f"{f13[pos13]} ({_pp(g13.valor)} p.p. {_ic_txt(g13, nivel, _pp)})", analise="C05.6",
                    grandeza=f"Q4 − Q1 de q_min (A, {lim})")
    g14 = qd[("quartil", A, "dif_abs_ln_q", lim, nq)]
    pos14 = posicao_ic(g14, nivel)
    f14 = {"acima": "A erra mais nos pares com maior diferença de q entre as duas imagens do que nos de menor diferença",
           "contem": "a FNMR de A não se distingue entre os pares de maior e de menor diferença de q entre as duas imagens",
           "abaixo": "A erra menos nos pares com maior diferença de q entre as duas imagens do que nos de menor diferença",
           "sem_ic": "sem IC (regra dos 30)"}
    out["R14"] = _r(g14, nivel, pos14, f"{f14[pos14]} ({_pp(g14.valor)} p.p. {_ic_txt(g14, nivel, _pp)})", analise="C05.6",
                    grandeza=f"Q4 − Q1 de Δ_q (A, {lim})")
    return out


def _r(g: Grandeza, nivel: float, pos: str, frase: str, **extra) -> dict:
    lo, hi, nv = intervalo(g, nivel)
    return {**extra, "valor": g.valor, "ic_inf": lo, "ic_sup": hi, "n_validas": nv, "posicao": pos,
            "com_ic": bool(g.com_ic), "frase": frase}


def leituras_secundarias(R: dict, p: Mapping, T: dict) -> dict[str, list[str]]:
    """Frases "secundário" (mesma regra mecânica, só em nota de tabela)."""
    nivel = float(p["bootstrap"]["nivel"])
    out: dict[str, list[str]] = {"C05.1": [], "C05.3": [], "C05.5": []}
    for b in ("interval", "lamp"):
        conc = {r["estatistica"]: r for r in T["falhas_concentracao"] if r["base"] == b}
        r = conc["parcela_topo_0.10"]
        pos = posicao_na_faixa(r["observado"], r["ref_p025"], r["ref_p975"])
        f = {"acima": "as falhas de B se concentram nos indivíduos com mais falhas além do que a taxa de falha da base "
                      "produziria com rótulos independentes do olho",
             "dentro": "a concentração por indivíduo é compatível com a que a taxa de falha da base produz sozinha",
             "abaixo": "as falhas são menos concentradas do que essa referência", "sem_referencia": "sem referência"}[pos]
        out["C05.1"].append(f"Secundário ({NOME_BASE[b]}): S(10%) = {_pct(r['observado'])}% (referência "
                            f"{_pct(r['ref_p025'])} a {_pct(r['ref_p975'])}%): {f}.")
    ag = T["estado"]["agregados"]
    for lim in p["limiares_a_priori"]:
        g = ag[("contraste", "fmr", SISTEMA_A, lim, "Δ₁")]
        pos = posicao_ic(g, nivel)
        verbo = {"acima": "aceita mais", "contem": "não se distingue", "abaixo": "aceita menos", "sem_ic": "sem IC"}[pos]
        out["C05.3"].append(f"Secundário ({lim}): nos impostores em que B não extrai uma das imagens, A {verbo} que nos "
                            f"impostores do estado 0 (Δ₁ da FMR {_pp(g.valor)} p.p. {_ic_txt(g, nivel, _pp)}).")
    ia = T["individuos"]["agregados"]
    for lim in p["concentracao_A"]["limiares"]:
        cc = ia[("conc", SISTEMA_A, lim, "n50")]
        pos = posicao_na_faixa(cc["observado"], cc["ref"][0], cc["ref"][2])
        f = {"abaixo": "mais concentrado do que a referência", "dentro": "compatível com a referência",
             "acima": "menos concentrado do que a referência", "sem_referencia": "sem referência"}[pos]
        out["C05.5"].append(f"Secundário ({lim}): n50 de A = {_um_decimal(cc['observado'])} (referência "
                            f"{_um_decimal(cc['ref'][0])} a {_um_decimal(cc['ref'][2])}): {f}.")
    return out


def nota_baseline(ex: comum.Execucao, p: Mapping, R: dict, T: dict) -> str:
    """Definição 32: rascunho da nota para ``docs/baseline_openiris.md`` (não altera esse documento)."""
    th = R["bases"]["thousand"]
    ent = p["entradas"]
    cont = R["contouring"]
    linhas = [f"Execução de {time.strftime('%d/%m/%Y')} (módulo `{MODULO}`, bloco C05). Rascunho para o autor; o módulo não "
              "altera `docs/baseline_openiris.md`.", "",
              "## Falhas do open-iris 1.11.2 (configuração padrão) por base, origem, etapa e tipo", ""]
    por_base: dict = {}
    for r in T["falhas_mensagens"]:
        por_base.setdefault(r["base"], []).append(r)
    for b in p["bases"]:
        base = R["bases"][b]
        n = int((~base.ok).sum())
        linhas.append(f"- **{NOME_BASE[b]}**: {n} de {base.ok.size} imagens sem template ({_pct(n / base.ok.size)}%).")
        for r in por_base.get(b, []):
            linhas.append(f"  - {r['n']}: origem `{r['origem']}`, etapa `{r['etapa']}`, tipo `{r['tipo']}`, mensagem "
                          f"`{_md_linha(r['mensagem_normalizada'])}`.")
    # definição 32: "e por índice (item 9)" — o item 9 é por (base, f); no Interval e no Lamp f é só a posição no nome
    # do arquivo e não estratifica nada (definição 1)
    linhas.append("")
    for b in p["bases"]:
        rs = [r for r in T["falhas_por_indice"] if r["base"] == b]
        rotulo = ("índice de quadro" if b == "thousand" else "posição no nome do arquivo (não estratifica)")
        linhas.append(f"Falhas por {rotulo}, {NOME_BASE[b]} (índices {rs[0]['indice']} a {rs[-1]['indice']}): "
                      + ", ".join(f"{r['indice']}: {r['n_falhas']}" for r in rs) + ".")
    linhas += ["",
        "**Unidade da taxa de falha.** É por imagem: uma tentativa por imagem, sem nova captura.", "",
        "## Regra que produz as falhas `VectorizationError`", "",
        f"Citada do pacote instalado: `{ent['contouring_openiris']}` (SHA-256 `{cont['sha256']}`).", "",
        "- Filtro de área (linhas 13 a 35): descarta os contornos com área de até 3% da maior. O `pipeline.yaml` do pacote "
        "passa `params: {}`, e vale o padrão `rel_tr = 0.03`:", "",
        "```python", f"{cont['citacoes'][14].rstrip()}    # linha 14", f"{cont['citacoes'][32].rstrip()}    # linha 32", "```",
        "",
        "- Exigência de exatamente um contorno de primeiro nível por classe (linhas 107 a 118; a exceção está nas linhas "
        "116 e 117). Esta exigência não é configurável; só o filtro de área é:", "",
        "```python", f"{cont['citacoes'][116].rstrip()}    # linha 116", f"{cont['citacoes'][117].rstrip()}    # linha 117",
        "```", "",
        "## Lote de 200 imagens do piloto reaproveitado", "",
        f"O lote `{ent['lote_piloto']}` foi extraído no piloto de 11/11/2026 e reaproveitado na extração de 16/11/2026 "
        f"(`{ent['log_extracao']}`, linhas 1, 16 e 24; `meta.images_processed_this_run` = "
        f"{th.meta.get('images_processed_this_run')}; mesmo `fingerprint`, `{th.meta.get('fingerprint')}`). Das "
        f"{int(R['lote'].sum())} imagens do lote, {int((R['lote'] & ~th.ok).sum())} estão sem template.", "",
        "## Óculos e dados de treino do segmentador", "",
        f"- {FRASE_OCULOS[0].upper() + FRASE_OCULOS[1:]}.",
        f"- Dados de treino do modelo de segmentação do open-iris: uma diferença entre eles e as imagens do CASIA-Iris-Thousand "
        f"é ameaça possível à validade, não verificada aqui. {MARCA_NAO_CONFERIDO}", "",
        "A duração e as taxas da extração de 16/11/2026 já estão na versão de trabalho do documento e não se repetem aqui.", ""]
    return "\n".join(linhas)


def _md_linha(texto: Any) -> str:
    """Mensagem numa linha de Markdown (a mensagem exata do cv2 traz quebra de linha; o CSV guarda a original)."""
    return " ".join(str(texto).splitlines()).strip()


def _tabela_md(ex: comum.Execucao, cab: Sequence[str], linhas: Sequence[Sequence[Any]], legenda: str) -> str:
    return ex.tabela_md(cab, linhas, legenda)


def relatorio(ex: comum.Execucao, p: Mapping, R: dict, T: dict, L: dict, Ls: dict, n_intervalos: int) -> str:
    """Corpo do ``relatorio.md``."""
    nivel = float(p["bootstrap"]["nivel"])
    folds = sorted(R["folds"])
    partes = []
    partes += ["## Resumo (resultados principais R1 a R14, agregado dos folds)", ""]
    for chave in [f"R{n}" for n in range(1, 15)]:
        partes.append(f"- **{chave}.** {L[chave]['frase']}")
    partes += ["", "Frases fixas:", ""]
    for letra in "abcde":
        partes.append(f"- ({letra}) {FRASES_FIXAS[letra]}")
    partes.append(f"- (f) {FRASES_FIXAS['f'].format(n=n_intervalos)}")
    partes += ["", "Nenhuma destas leituras é posta acima da análise confirmatória do E1, que não muda (EER, política "
               "`reject`, δ = 1 p.p.), nem a F16 pré-registrada. A ResNet50 é sempre exploratória. As frases valem para "
               "\"open-iris 1.11.2, configuração padrão, CASIA-Iris-Thousand\", e não para métodos segmentados em geral. "
               "Os números de cada leitura estão em `resumo.json` e nas tabelas.", ""]
    if not ex.oficial or len(folds) < layout.n_folds(ex.cfg):
        partes += [f"> Folds processados: {', '.join(comum.rotulo_fold(k) for k in folds)}. Controles não conferidos nesta "
                   f"execução: {', '.join(R['nao_conferidos']) or 'nenhum'}.", ""]
    ctrl = ex.controles
    partes += ["## Controles de regressão", "",
               f"{len(ctrl)} conferências, todas aprovadas antes de qualquer número novo ser gravado "
               f"({sum(1 for x in ctrl if x['ok'])} de {len(ctrl)}). A lista completa, com fonte e diferença, está em "
               "`PROCEDENCIA.json`.", ""]
    # C05.1
    partes += ["## C05.1 Taxonomia das falhas de B (as três bases)", ""]
    for b in p["bases"]:
        rs = [r for r in T["falhas_mensagens"] if r["base"] == b]
        n = int((~R["bases"][b].ok).sum())
        for r in rs:
            partes.append(f"- {NOME_BASE[b]}: das {n} falhas, {r['n']} têm a mensagem `{_md_linha(r['mensagem_normalizada'])}`, origem "
                          f"`{r['origem']}`, etapa `{r['etapa']}`.")
    partes.append("")
    linhas = [[r["indice"], r["n_imagens"], r["n_falhas"], _pct(r["taxa"]), r["n_algoritmo"], r["n_validador"],
               r["n_lote_piloto"]] for r in T["falhas_por_indice"] if r["base"] == "thousand"]
    partes.append(_tabela_md(ex, ["Índice", "Imagens", "Falhas", "Taxa (%)", "Algoritmo", "Validador", "Lote do piloto"],
                             linhas, "Falhas de B por índice de quadro, Thousand (definição 9)"))
    linhas = [[NOME_BASE[r["base"]], r["lado"], r["n_imagens"], r["n_falhas"], _pct(r["taxa"])] for r in T["falhas_por_lado"]]
    partes.append(_tabela_md(ex, ["Base", "Lado", "Imagens", "Falhas", "Taxa (%)"], linhas, "Falhas de B por lado do olho"))
    linhas = []
    for r in T["falhas_concentracao"]:
        if r["estatistica"] in ("parcela_topo_0.10", "olhos_com_falha", "concordancia_no_olho", "n50", "olhos_todas_sem_template"):
            fmt = _pct if r["estatistica"].startswith("parcela") else _tres_decimais
            linhas.append([NOME_BASE[r["base"]], r["estatistica"], fmt(r["observado"]),
                           "" if r["ref_p025"] is None else f"{fmt(r['ref_p025'])} a {fmt(r['ref_p975'])}"])
    partes.append(_tabela_md(ex, ["Base", "Estatística", "Observado", "Referência (2,5 a 97,5%)"], linhas,
                             "Concentração das falhas e referência por permutação (definições 10 e 11; S em %)"))
    partes += [f"- {s}" for s in Ls["C05.1"]] + [""]
    # C05.2
    partes += ["## C05.2 Medidas de qualidade e propriedades da imagem", "", f"- {FRASES_FIXAS['b']}",
               f"- {FRASES_FIXAS['c']}", f"- {FRASES_FIXAS['d']}", ""]
    linhas = [[NOME_BASE[r["base"]], r["variavel"], r["tipo"], _auc(r["auc"]),
               "sem IC" if r["ic_inf"] is None or not np.isfinite(r["ic_inf"]) else f"[{_auc(r['ic_inf'])}; {_auc(r['ic_sup'])}]",
               r["n_individuos_com_falha"], r["n_retiradas"]] for r in T["propriedades_auc"]]
    partes.append(_tabela_md(ex, ["Base", "Variável", "Tipo", "AUC", "IC 95%", "Indivíduos com falha", "Retiradas"], linhas,
                             "AUC falha > sucesso das propriedades da imagem (definição 14; > 0,5: falhas com valores maiores)"))
    # C05.3
    partes += ["## C05.3 Erros de A por estado do par em B (teste do Thousand)", ""]
    ag = T["estado"]["agregados"]
    linhas = []
    for sistema in (SISTEMA_A, SISTEMA_R):
        for lim in p["limiares_a_priori"]:
            for tipo in ("genuino", "impostor"):
                cel = [NOME_SISTEMA[sistema], lim, "FNMR" if tipo == "genuino" else "FMR"]
                for st in (*ESTADOS, TODOS):
                    g = ag[("taxa", sistema, lim, tipo, st)]
                    cel.append(f"{_pct(g.valor)} {_ic_txt(g, nivel, _pct)}")
                linhas.append(cel)
    partes.append(_tabela_md(ex, ["Sistema", "Limiar a priori", "Taxa", "Duas com template", "Uma falha", "Duas falham", "Todos"],
                             linhas, "Taxas (%) por estado de B nos limiares a priori, agregado dos folds (definição 16)"))
    contagens = [r for r in T["erros_estado"] if r["fold"] == AGREGADO and r["sistema"] == SISTEMA_A and r["estado"] == 2
                 and r["limiar"] == p["limiar_principal"]]
    for r in contagens:
        partes.append(f"- \"Duas falham\" ({r['tipo_par']}, A, {r['limiar']}), como descrição: {r['n_pares']} pares, "
                      f"{r['n_erros']} erros, {r['n_individuos']} indivíduos (soma dos folds).")
    partes += [f"- {s}" for s in Ls["C05.3"]] + [""]
    # C05.4
    partes += ["## C05.4 Índice de quadro", "", f"- {FRASE_F16[0].upper() + FRASE_F16[1:]}.", ""]
    qa = T["quadros"]["agregados"]
    linhas = []
    for chave_nb, g in qa.items():
        if chave_nb[0] == "faixa":
            continue
        chave, nb = chave_nb
        grandeza, sistema, conj, alvo, lim = chave
        linhas.append([grandeza, NOME_SISTEMA[sistema], conj, "" if alvo is None else f"{alvo:g}", nb,
                       f"{_pct(g.valor)}", _ic_txt(g, nivel, _pct)])
    partes.append(_tabela_md(ex, ["Grandeza", "Sistema", "Conjunto", "Alvo", "Bloco", "Valor (%)", "IC 95%"], linhas,
                             "Blocos de quadros, agregado dos folds (definição 22; (c) com limiar recalibrado no teste nos "
                             "pares em comum, IC condicional ao limiar)"))
    linhas = []
    for chave, g in qa.items():
        if chave[0] != "faixa":
            continue
        _, sistema, conj, nome = chave
        linhas.append([NOME_SISTEMA[sistema], conj, nome, _pct(g.valor), _ic_txt(g, nivel, _pct)])
    partes.append(_tabela_md(ex, ["Sistema", "Conjunto e política", "Faixa", "EER (%)", "IC 95%"], linhas,
                             "EER por distância entre quadros, agregado dos folds (definição 23)"))
    partes += ["![Mapas por célula](fig_mapas_quadros.png)", ""]
    # C05.5
    partes += ["## C05.5 Indivíduo e lado do olho", ""]
    ia = T["individuos"]["agregados"]
    linhas = []
    for chave, g in ia.items():
        if chave[0] != "lado":
            continue
        _, sistema, lim, lado = chave
        linhas.append([NOME_SISTEMA[sistema], lim, lado, _pct(g.valor), _ic_txt(g, nivel, _pct)])
    partes.append(_tabela_md(ex, ["Sistema", "Limiar a priori", "Lado", "FNMR (%)", "IC 95%"], linhas,
                             "FNMR por lado do olho, agregado dos folds (definição 24)"))
    linhas = []
    for chave, d in ia.items():
        if chave[0] != "conc":
            continue
        _, sistema, lim, nome = chave
        fmt = _pct if nome.startswith("parcela") else _um_decimal
        linhas.append([NOME_SISTEMA[sistema], lim, nome, fmt(d["observado"]),
                       "" if d["ref"][0] is None else f"{fmt(d['ref'][0])} a {fmt(d['ref'][2])}"])
    partes.append(_tabela_md(ex, ["Sistema", "Limiar a priori", "Estatística", "Observado", "Referência (2,5 a 97,5%)"], linhas,
                             "Concentração das falsas não correspondências e referência por permutação, agregado (definições "
                             "25 e 26; S em %)"))
    partes += [f"- {s}" for s in Ls["C05.5"]] + ["", "![Curvas L(x)](fig_concentracao_erros_A.png)", ""]
    # C05.6
    rb = T["descarte"]["r_B"]
    partes += ["## C05.6 Erro contra descarte e quartis de q", "",
               f"- r_B(k): {', '.join(f'{comum.rotulo_fold(k)} {_pct(v)}%' for k, v in rb.items())}; média {_pct(np.mean(list(rb.values())))}%.",
               "- Limiares fixados em r = 0. O recalibrado é o do conjunto inteiro de teste do fold (limiar recalibrado no "
               "teste); o intervalo é condicional ao limiar e não inclui a incerteza da estimação dele, de modo que em r = 0 "
               "não coincide com o IC publicado da FNMR em FMR fixa. Todo intervalo é condicional aos cinco modelos treinados.",
               f"- {FRASE_D1[0].upper() + FRASE_D1[1:]}.", "", "![Erro contra descarte](fig_erro_descarte.png)", ""]
    da = T["descarte"]["agregados"]
    linhas = []
    for nome_curva in p["descarte"]["curvas"]:
        for alvo in p["alvos_fmr"]:
            for m in ("0", "20", "r_B"):
                g, media = da[("curva", nome_curva, float(alvo), m)]
                linhas.append([NOME_CURVA[nome_curva], f"{float(alvo):g}", m, _pct(media["r"]), _pct(g.valor),
                               _ic_txt(g, nivel, _pct), _pct(media["fmr_restante"]), _pct(media["fracao_genuinos_restantes"])])
    partes.append(_tabela_md(ex, ["Curva", "Alvo", "m", "r (%)", "FNMR (%)", "IC 95%", "FMR restante (%)", "Genuínos restantes (%)"],
                             linhas, "Erro contra descarte, agregado dos folds (definições 27 a 29; limiar recalibrado no "
                             "teste nas curvas recalibradas)"))
    linhas = []
    for chave, g in da.items():
        if chave[0] != "quartil":
            continue
        _, sistema, nome_v, lim, nq = chave
        linhas.append([NOME_SISTEMA[sistema], nome_v, lim, nq, _pct(g.valor), _ic_txt(g, nivel, _pct)])
    partes.append(_tabela_md(ex, ["Sistema", "Variável", "Limiar a priori", "Quartil", "FNMR (%)", "IC 95%"], linhas,
                             "FNMR por quartil de q no par, agregado dos folds (definição 31)"))
    # C05.7 e C05.8
    li = R["listas"]
    partes += ["## C05.7 Rascunho da nota", "", "O rascunho está em `nota_baseline_openiris_rascunho.md`; não tem leitura.", "",
               "## C05.8 Listas para a inspeção visual do autor", "",
               f"- Alocação das {p['inspecao']['n_falhas']} falhas por índice: {li['alocacao']}; os controles têm a mesma "
               f"composição por índice. Arquivos em `{SUBPASTA_INSPECAO}/`.",
               "- A lista só é cega se o autor fizer a inspeção antes de abrir a chave (`inspecao_chave.csv`), "
               "`falhas_imagens.csv`, as demais tabelas de falha do bloco e `failures.csv`.",
               "- As listas não têm leitura; o resultado de uma inspeção, se houver, entra com data e autoria.", ""]
    partes += ["## Incerteza", "",
               "Bootstrap por indivíduo dentro do fold, com as multiplicidades do E1 (`draw_multiplicities(200, 1000, "
               "semente_k)`, sementes `fold_bootstrap_seeds(20261215, 5)`), as mesmas para todos os sistemas e subconjuntos "
               "do fold; agregado = média dos folds, réplica agregada = média das réplicas. Subconjunto com menos de 30 "
               "indivíduos não recebe intervalo. S(p) e n50 não têm intervalo (referência por permutação no lugar). "
               + FRASES_FIXAS["f"].format(n=n_intervalos), ""]
    return "\n".join(partes)


def figuras(ex: comum.Execucao, p: Mapping, R: dict, T: dict) -> None:
    """As quatro figuras da especificação, todas com a média dos folds."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nivel = float(p["bootstrap"]["nivel"])
    # 1. falhas por índice
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, b in zip(axes, p["bases"]):
        rs = [r for r in T["falhas_por_indice"] if r["base"] == b]
        x = [r["indice"] for r in rs]
        alg = [r["n_algoritmo"] / r["n_imagens"] * 100 for r in rs]
        val = [r["n_validador"] / r["n_imagens"] * 100 for r in rs]
        ax.bar(x, alg, label="algoritmo", color="#4c72b0")
        ax.bar(x, val, bottom=alg, label="validador", color="#dd8452")
        ax.set_title(NOME_BASE[b])
        ax.set_xlabel("índice de quadro")
        ax.set_ylabel("taxa de falha (%)")
        ax.legend()
    fig.suptitle(ex.legenda("Taxa de falha de B por índice de quadro, por origem"))
    ex.figura(fig, "fig_falhas_por_indice.png")
    plt.close(fig)
    # 2. mapas
    mapa = [r for r in T["quadros_mapa"] if r["fold"] == "media"]
    n_ind = int(p["controles"]["estrutura_bases"]["thousand"]["indices"][1]) + 1

    def matriz(sel):
        m = np.full((n_ind, n_ind), np.nan)
        for r in mapa:
            if sel(r):
                m[r["i"], r["j"]] = r["fracao_sem_comparacao_B"] if r["fnmr"] is None else r["fnmr"]
        return m

    paineis = [("(a) fração sem comparação em B", lambda r: r["sistema"] == SISTEMA_B and r["conjunto"] == "todos"),
               ("(b) A, a priori fmr_0.001", lambda r: r["sistema"] == SISTEMA_A and r["conjunto"] == "todos"),
               ("(b) ResNet50, a priori fmr_0.001", lambda r: r["sistema"] == SISTEMA_R and r["conjunto"] == "todos"),
               ("(c) A, pares em comum, recalibrado", lambda r: r["sistema"] == SISTEMA_A and r["conjunto"] == "comum"),
               ("(c) ResNet50, pares em comum, recalibrado", lambda r: r["sistema"] == SISTEMA_R and r["conjunto"] == "comum"),
               ("(c) B, pares em comum, recalibrado", lambda r: r["sistema"] == SISTEMA_B and r["conjunto"] == "comum")]
    mats = [matriz(s) for _, s in paineis]
    vmax_fnmr = float(np.nanmax(np.concatenate([m.ravel() for m in mats[1:]]))) if any(np.isfinite(m).any() for m in mats[1:]) else 1.0
    vmax_a = float(np.nanmax(mats[0])) if np.isfinite(mats[0]).any() else 1.0
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (titulo, _), m, n in zip(axes.ravel(), paineis, mats, range(6)):
        im = ax.imshow(m * 100, vmin=0, vmax=(vmax_a if n == 0 else vmax_fnmr) * 100, cmap="viridis", origin="upper")
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("j (maior índice)")
        ax.set_ylabel("i (menor índice)")
        ax.set_xticks(range(n_ind))
        ax.set_yticks(range(n_ind))
        fig.colorbar(im, ax=ax, label="%")
    fig.suptitle(ex.legenda("Mapas por par de índices de quadro, FMR 0,1%, média dos folds (limiar recalibrado no teste em (c))"))
    ex.figura(fig, "fig_mapas_quadros.png")
    plt.close(fig)
    # 3. erro contra descarte
    da = T["descarte"]["agregados"]
    rb = float(np.mean(list(T["descarte"]["r_B"].values())))
    grade = [m for m in R["folds"][sorted(R["folds"])[0]]["c056"]["grade"] if m != "r_B"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, alvo in zip(axes, p["alvos_fmr"]):
        for nome_curva in p["descarte"]["curvas"]:
            xs, ys, lo, hi = [], [], [], []
            for m in grade:
                g, media = da[("curva", nome_curva, float(alvo), m)]
                a, b_, _ = intervalo(g, nivel)
                xs.append(media["r"] * 100)
                ys.append(g.valor * 100)
                lo.append(a * 100)
                hi.append(b_ * 100)
            linha, = ax.plot(xs, ys, label=NOME_CURVA[nome_curva])
            ax.fill_between(xs, lo, hi, alpha=0.15, color=linha.get_color())
            g, media = da[("curva", nome_curva, float(alvo), "r_B")]
            ax.plot([media["r"] * 100], [g.valor * 100], marker="o", color=linha.get_color())
        ax.axvline(rb * 100, color="gray", linestyle="--", label="média de r_B")
        ax.set_title(f"FMR alvo {float(alvo) * 100:g}%")
        ax.set_xlabel("imagens descartadas (%)")
        ax.set_ylabel("FNMR nos genuínos restantes (%)")
        ax.legend(fontsize=7)
    fig.suptitle(ex.legenda("Erro contra descarte, média dos folds, IC agregado condicional ao limiar fixado em r = 0"))
    ex.figura(fig, "fig_erro_descarte.png")
    plt.close(fig)
    # 4. concentração
    lim = p["concentracao_A"]["limiar_figura"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, sistema in zip(axes, (SISTEMA_A, SISTEMA_R)):
        for k in sorted(R["folds"]):
            curva = R["folds"][k]["c055"]["curvas"][(sistema, lim)]
            x = np.arange(1, curva.size + 1) / curva.size
            ax.plot(x, curva, label=comum.rotulo_fold(k))
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="diagonal")
        ax.set_title(f"{NOME_SISTEMA[sistema]}, a priori {lim}")
        ax.set_xlabel("fração dos indivíduos (do que mais erra para o que menos erra)")
        ax.set_ylabel("fração das falsas não correspondências")
        ax.legend(fontsize=7)
    fig.suptitle(ex.legenda("Concentração das falsas não correspondências por indivíduo, L(x)"))
    ex.figura(fig, "fig_concentracao_erros_A.png")
    plt.close(fig)


def gravar(ex: comum.Execucao, p: Mapping, folds: Sequence[int], R: dict) -> dict:
    """Grava as saídas da especificação (só depois de :func:`calcular`, com todos os controles aprovados)."""
    s = p["saidas"]
    cont = Contador()
    T: dict = {}
    T["falhas_mensagens"] = R["c051"]["mensagens"]
    T["falhas_por_indice"] = R["c051"]["por_indice"]
    T["falhas_por_lado"] = R["c051"]["por_lado"]
    T["falhas_concentracao"] = R["c051"]["concentracao"]
    T["propriedades_auc"] = tabela_auc(R, p, cont)
    T["estado"] = tabelas_estado(R, p, cont)
    T["quadros"] = tabelas_quadros(R, p, cont)
    T["quadros_mapa"] = T["quadros"]["mapa"]
    T["individuos"] = tabelas_individuos(R, p, cont)
    T["descarte"] = tabelas_descarte(R, p, cont)
    T["erros_estado"] = T["estado"]["linhas"]
    _gravar_csv(ex, s["falhas_mensagens"], T["falhas_mensagens"], COLUNAS["falhas_mensagens"])
    _gravar_csv(ex, s["falhas_por_indice"], T["falhas_por_indice"], COLUNAS["falhas_por_indice"])
    _gravar_csv(ex, s["falhas_por_lado"], T["falhas_por_lado"], COLUNAS["falhas_por_lado"])
    _gravar_csv(ex, s["falhas_por_olho_hist"], R["c051"]["hist"], COLUNAS["falhas_por_olho_hist"])
    _gravar_csv(ex, s["falhas_concentracao"], T["falhas_concentracao"], COLUNAS["falhas_concentracao"])
    _gravar_csv(ex, s["falhas_imagens"], tabela_falhas_imagens(R, p), COLUNAS["falhas_imagens"])
    _gravar_csv(ex, s["qualidade_openiris"], R["c052"]["qualidade"], COLUNAS["qualidade_openiris"])
    _gravar_csv(ex, s["propriedades_imagem"], R["c052"]["medianas"], COLUNAS["propriedades_imagem"])
    _gravar_csv(ex, s["propriedades_auc"], T["propriedades_auc"], COLUNAS["propriedades_auc"])
    _gravar_csv(ex, s["erros_estado"], T["estado"]["linhas"], COLUNAS["erros_estado"])
    _gravar_csv(ex, s["erros_estado_eer"], T["estado"]["eer"], COLUNAS["erros_estado_eer"])
    _gravar_csv(ex, s["erros_estado_contrastes"], T["estado"]["contrastes"], COLUNAS["erros_estado_contrastes"])
    _gravar_csv(ex, s["quadros_mapa"], T["quadros"]["mapa"], COLUNAS["quadros_mapa"])
    _gravar_csv(ex, s["quadros_blocos"], T["quadros"]["blocos"], COLUNAS["quadros_blocos"])
    _gravar_csv(ex, s["quadros_distancia"], T["quadros"]["distancia"], COLUNAS["quadros_distancia"])
    _gravar_csv(ex, s["erros_por_individuo"], T["individuos"]["individuo"], COLUNAS["erros_por_individuo"])
    _gravar_csv(ex, s["erros_por_olho"], T["individuos"]["lado"], COLUNAS["erros_por_olho"])
    _gravar_csv(ex, s["concentracao_erros_A"], T["individuos"]["concentracao"], COLUNAS["concentracao_erros_A"])
    _gravar_csv(ex, s["erro_descarte"], T["descarte"]["curvas"], COLUNAS["erro_descarte"])
    _gravar_csv(ex, s["erro_descarte_contrastes"], T["descarte"]["contrastes"], COLUNAS["erro_descarte_contrastes"])
    _gravar_csv(ex, s["erros_quartil_q"], T["descarte"]["quartis"], COLUNAS["erros_quartil_q"])
    li = R["listas"]
    _gravar_csv(ex, f"{SUBPASTA_INSPECAO}/{s['inspecao_lista_cega']}", li["cega"], COLUNAS["inspecao_lista_cega"])
    _gravar_csv(ex, f"{SUBPASTA_INSPECAO}/{s['inspecao_chave']}", li["cega"], COLUNAS["inspecao_chave"])
    _gravar_csv(ex, f"{SUBPASTA_INSPECAO}/{s['inspecao_extremos']}", li["extremos"], COLUNAS["inspecao_extremos"])
    # artefato q
    a = p["artefatos"]
    caminho_q = ex.caminho_artefato(a["q"])
    meta_q = {"rotulo": ex.rotulo, "definicao": "C05, definição 13", **{k: v for k, v in p["medida_q"].items()},
              "cache_npy": p["entradas"]["cache_npy"], "cache_npy_sha256": R["cache"]["sha_cache"],
              "manifesto_sha256": R["cache"]["sha_manifesto"]}
    np.savez_compressed(caminho_q, image_ids=R["cache"]["ids"], q=R["cache"]["q"].astype(np.float64),
                        caixa=R["cache"]["caixas"].astype(np.int32), meta=np.asarray(json.dumps(meta_q, ensure_ascii=False)))
    # nota, figuras, leituras, relatório, resumo
    ex.relatorio("Rascunho de nota para docs/baseline_openiris.md (C05.7)", nota_baseline(ex, p, R, T),
                 nome=s["nota_baseline"])
    figuras(ex, p, R, T)
    L = leituras(R, p, T)
    Ls = leituras_secundarias(R, p, T)
    n_int = cont.n
    ex.relatorio("C05 — E1: anatomia das falhas do open-iris e erros de A por condição de captura",
                 relatorio(ex, p, R, T, L, Ls, n_int))
    resumo = {
        "resultados_principais": L, "secundarios": Ls, "n_intervalos": n_int,
        "r_B": {"por_fold": {str(k): v for k, v in T["descarte"]["r_B"].items()},
                "media": float(np.mean(list(T["descarte"]["r_B"].values())))},
        "contagens": {b: {"n_imagens": int(R["bases"][b].ok.size), "n_falhas": int((~R["bases"][b].ok).sum())}
                      for b in p["bases"]},
        "folds": [int(k) for k in folds], "controles": len(ex.controles),
        "controles_nao_conferidos": R["nao_conferidos"], "alocacao_inspecao": li["alocacao"],
        "frases_fixas": {k: (v.format(n=n_int) if k == "f" else v) for k, v in FRASES_FIXAS.items()},
    }
    ex.json(s["resumo"], resumo)
    return resumo


# =============================================================================
# Linha de comando
# =============================================================================

def criar_parser():
    return comum.criar_parser(MODULO, DESCRICAO)


@cli_errors
def main(argv: list[str] | None = None) -> int:
    args = criar_parser().parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    p = comum.carregar_parametros(cfg, MODULO)
    folds = comum.folds_pedidos(cfg, args.folds)
    fora = [k for k in folds if k not in [int(v) for v in p["folds"]]]
    if fora:
        raise comum.ErroComplementar(f"folds fora da seção e1_falhas: {fora}")
    if args.rascunho is None and sorted(folds) != sorted(int(v) for v in p["folds"]):
        raise comum.ErroComplementar("a execução oficial do C05 usa os cinco folds; --folds parcial só com --rascunho")
    ex = comum.Execucao(cfg, MODULO, parametros=p, rascunho=args.rascunho)
    R = calcular(ex, p, folds)
    resumo = gravar(ex, p, folds, R)
    ex.finalizar({"n_intervalos": resumo["n_intervalos"], "r_B": resumo["r_B"],
                  "controles_nao_conferidos": resumo["controles_nao_conferidos"],
                  "resultados_principais": {k: {"valor": v.get("valor", v.get("observado")), "posicao": v["posicao"]}
                                            for k, v in resumo["resultados_principais"].items()}})
    print(f"saída: {ex.dir_saida}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
