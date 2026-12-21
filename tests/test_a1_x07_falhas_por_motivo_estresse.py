"""Estresse das linhas por motivo de ``falhas_por_base.csv`` do bloco X07 [EXTENSÃO, post hoc].

Teste escrito por agente de IA (Claude), não por humano, a partir do estresse sintético que um agente de IA verificador
rodou em 21/11/2026 sobre a correção do adendo 4 da seção 8 do ``PLANO.md`` (``Avaliacao.itens_fte``): cada motivo
entra com um item em todo conjunto da base, com taxa 0 e réplicas 0 nos folds em que não aparece. O teste que já existe
(``test_falhas_por_base_por_motivo_com_zero_nos_folds_sem_o_motivo``) só exercita motivos que aparecem num fold só.
Aqui há motivos em 0, 1, 2, 3, 4 e 5 dos folds do Thousand, mais o Interval e o Lamp (um conjunto cada).

Dados SINTÉTICOS gerados aqui: identificadores de imagem inventados, motivo de falha por imagem, sucesso do open-iris
por imagem e multiplicidades do bootstrap. Nenhuma imagem, nenhum escore real, nenhum arquivo e nenhuma rede. Os folds
têm números diferentes de indivíduos, e os indivíduos têm números diferentes de imagens. Assim a média dos folds não se
confunde com a taxa agregada, e a razão de somas das réplicas não se confunde com a média de razões. A ordem das
imagens no conjunto e nos templates é embaralhada. Nenhum número daqui é resultado.

A conta esperada é refeita sem as funções do módulo do X07 e sem BLAS: contagens em inteiros do Python, taxas e
réplicas em frações exatas (``fractions.Fraction``), e só o intervalo percentil em ``numpy.quantile``. Tolerâncias:
contagens exatas, taxa 1e-15, limites do intervalo 1e-12.

O ``matmul`` do numpy 2.1.3 com o Accelerate (macOS arm64) solta avisos espúrios ("divide by zero", "overflow" e
"invalid value" ... "encountered in matmul") com operandos e resultado finitos, dentro de ``taxa_falha_replicas``. O
teste aceita só esses três avisos, e só quando vêm do arquivo do módulo do X07. Qualquer outro aviso reprova, e os
valores seguem conferidos contra a conta exata.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from irisauth.experiments.a1 import x07_comparadores as x07

BASES = ("thousand", "interval", "lamp")
N_FOLDS = 5
SUJ_POR_FOLD = (6, 4, 7, 5, 6)  # indivíduos de teste em cada fold do Thousand (de propósito diferentes)
SUJ_OUTRAS = {"interval": 5, "lamp": 7}
SISTEMAS = ("hdbif", "hdbif_semregra", "arciris", "openiris")
STATUS_LOCAL = ("excecao", "leitura", "infra")  # motivos que tiram o código também na leitura sem a regra R-H

# Em quais folds do Thousand cada motivo aparece, por comparador. Lista vazia: o motivo não aparece em fold nenhum do
# Thousand (mas aparece em outra base, em MOTIVOS_OUTRAS).
PADRAO_THOUSAND = {
    "hdbif": {"codigo_zerado": [], "excecao": [0], "leitura": [4], "pupila_pequena": [0, 2],
              "centros_distantes": [1, 3], "iris_pequena": [1, 2, 3], "infra": [0, 2, 4],
              "razao_fora": [0, 1, 2, 3], "mascara_pequena": [0, 1, 2, 3, 4]},
    "arciris": {"leitura": [], "centros_distantes": [3], "razao_fora": [1, 4], "vetor_invalido": [2, 3],
                "pupila_pequena": [0, 1, 3], "excecao": [0, 1, 2, 4], "iris_pequena": [0, 1, 2, 3, 4]},
}
MOTIVOS_OUTRAS = {
    ("hdbif", "interval"): ["excecao", "razao_fora", "mascara_pequena"],
    ("arciris", "interval"): ["iris_pequena", "leitura"],
    ("hdbif", "lamp"): ["codigo_zerado", "leitura", "pupila_pequena", "infra"],
    ("arciris", "lamp"): ["centros_distantes", "razao_fora", "vetor_invalido"],
}
AVISOS_ESPURIOS = {f"{tipo} encountered in matmul" for tipo in ("divide by zero", "overflow", "invalid value")}


# ============================================================================
# Casos (estáticos): uma linha esperada de falhas_por_base.csv por (sistema, base, motivo)
# ============================================================================

@dataclass(frozen=True)
class Caso:
    sistema: str
    base: str
    motivo: str
    conjuntos_com: int | None  # em quantos conjuntos da base o motivo aparece; None na linha "total"

    @property
    def chave(self) -> tuple[str, str, str]:
        return (self.sistema, self.base, self.motivo)

    @property
    def nome(self) -> str:
        if self.conjuntos_com is None:
            return f"{self.sistema}-{self.base}-total"
        onde = f"{self.conjuntos_com}de{N_FOLDS}folds" if self.base == "thousand" else "conjunto_unico"
        return f"{self.sistema}-{self.base}-{self.motivo}-{onde}"


def _motivos_do_desenho(comparador: str, base: str) -> dict[str, int]:
    """Motivo -> em quantos conjuntos da base ele aparece (só os que aparecem em algum)."""
    if base == "thousand":
        return {m: len(fl) for m, fl in PADRAO_THOUSAND[comparador].items() if fl}
    return {m: 1 for m in MOTIVOS_OUTRAS[(comparador, base)]}


def _casos() -> list[Caso]:
    out = []
    for base in BASES:
        for sis in SISTEMAS:
            out.append(Caso(sis, base, "total", None))
            if sis == "openiris":
                continue
            for mot, k in sorted(_motivos_do_desenho("hdbif" if sis.startswith("hdbif") else sis, base).items()):
                if sis == "hdbif_semregra" and mot not in STATUS_LOCAL:
                    continue
                out.append(Caso(sis, base, mot, k))
    return out


CASOS = _casos()


# ============================================================================
# Cenário sintético
# ============================================================================

@dataclass
class Conjunto:
    base: str
    nome: str
    fold: int | None
    image_ids: list[str]  # ordem do conjunto (embaralhada)
    sujeitos: list[str]  # ordenados, como em PairSet.subjects
    M: np.ndarray  # multiplicidades (n_boot, n_sujeitos), int32 como draw_multiplicities


@dataclass
class Cenario:
    semente: int
    n_boot: int
    ci: float
    conjuntos: list[Conjunto] = field(default_factory=list)
    ids_da_base: dict[str, list[str]] = field(default_factory=dict)
    motivo: dict[tuple[str, str], dict[str, str]] = field(default_factory=dict)  # (comparador, base) -> id -> motivo
    ok_openiris: dict[str, dict[str, bool]] = field(default_factory=dict)
    linhas: dict[tuple[str, str, str], dict] = field(default_factory=dict)  # saída do módulo
    avisos: list = field(default_factory=list)
    esperado: dict[tuple[str, str, str], dict] = field(default_factory=dict)  # conta refeita


def _imagens(rng: np.random.Generator, base: str, sujeitos: list[str]) -> list[str]:
    """2 a 4 imagens por olho: os indivíduos têm números diferentes de imagens."""
    return [f"{base}/{s}/{olho}/sint{s}{olho}{k:02d}" for s in sujeitos for olho in "LR"
            for k in range(int(rng.integers(2, 5)))]


def _marcar(rng: np.random.Generator, motivo: dict[str, str], ids: list[str], mot: str) -> None:
    livres = [i for i in ids if motivo[i] == ""]
    n = int(rng.integers(1, 4))
    assert len(livres) >= n, "desenho sintético sem imagens livres suficientes"
    for i in rng.choice(np.asarray(livres), size=n, replace=False).tolist():
        motivo[i] = mot


def _multiplicidades(rng: np.random.Generator, S: int, n_boot: int) -> np.ndarray:
    return rng.multinomial(S, np.full(S, 1.0 / S), size=n_boot).astype(np.int32)


def _gerar(semente: int, n_boot: int, ci: float) -> Cenario:
    rng = np.random.default_rng(semente)
    cen = Cenario(semente=semente, n_boot=n_boot, ci=ci)
    inicio, folds = 0, []
    for k, S in enumerate(SUJ_POR_FOLD):
        suj = [f"{inicio + j:03d}" for j in range(S)]
        inicio += S
        folds.append((suj, _imagens(rng, "thousand", suj)))
    cen.ids_da_base["thousand"] = [i for _s, ids in folds for i in ids]
    outras = {}
    for base, S in SUJ_OUTRAS.items():
        suj = [f"{j:03d}" for j in range(S)]
        outras[base] = (suj, _imagens(rng, base, suj))
        cen.ids_da_base[base] = outras[base][1]

    for c, padrao in PADRAO_THOUSAND.items():
        m = {i: "" for i in cen.ids_da_base["thousand"]}
        for mot, fl in padrao.items():
            for k in fl:
                _marcar(rng, m, folds[k][1], mot)
        cen.motivo[(c, "thousand")] = m
    for (c, base), lista in MOTIVOS_OUTRAS.items():
        m = {i: "" for i in cen.ids_da_base[base]}
        for mot in lista:
            _marcar(rng, m, cen.ids_da_base[base], mot)
        cen.motivo[(c, base)] = m
    for base in BASES:
        cen.ok_openiris[base] = {i: bool(rng.random() > 0.2) for i in cen.ids_da_base[base]}

    for k, (suj, ids) in enumerate(folds):
        cen.conjuntos.append(Conjunto("thousand", f"thousand_test_fold{k}", k, rng.permutation(ids).tolist(), suj,
                                      _multiplicidades(rng, len(suj), n_boot)))
    for base, (suj, ids) in outras.items():
        cen.conjuntos.append(Conjunto(base, f"{base}_all", None, rng.permutation(ids).tolist(), suj,
                                      _multiplicidades(rng, len(suj), n_boot)))
    return cen


# ============================================================================
# Módulo do X07
# ============================================================================

def _templates(cen: Cenario, comparador: str, base: str, rng: np.random.Generator) -> x07.Templates:
    ids = [cen.ids_da_base[base][j] for j in rng.permutation(len(cen.ids_da_base[base]))]
    mot = [cen.motivo[(comparador, base)][i] for i in ids]
    status = [m if m in STATUS_LOCAL else "ok" for m in mot]
    n = len(ids)
    return x07.Templates(metodo=comparador, base=base, image_ids=np.asarray(ids),
                         status=np.asarray(status, dtype="<U16"), motivo=np.asarray(mot, dtype="<U24"),
                         pupil_xyr=np.zeros((n, 3)), iris_xyr=np.zeros((n, 3)), extract_ms=np.zeros(n))


def _rodar_modulo(cen: Cenario) -> dict[tuple[str, str, str], dict]:
    rng = np.random.default_rng(cen.semente + 1)
    tmpl = {(c, b): _templates(cen, c, b, rng) for c in ("hdbif", "arciris") for b in BASES}
    inc = {"n_boot": cen.n_boot, "ci_level": cen.ci, "n_folds": N_FOLDS, "semente_bootstrap": cen.semente,
           "metricas": (), "metricas_semregra": (), "metricas_mesmo_lado": (), "metrica_ilustrativa": ""}
    av = x07.Avaliacao(SimpleNamespace(parametros={"incerteza": inc}), tmpl, {})
    av.codes_b = {b: dict(v) for b, v in cen.ok_openiris.items()}
    npar = 6
    for conj in cen.conjuntos:
        pares = SimpleNamespace(name=conj.nome, image_ids=np.asarray(conj.image_ids),
                                subjects=np.asarray(conj.sujeitos), label=np.asarray([1, 0] * (npar // 2)))
        C = {s: np.full(npar, 0.5) for s in ("hdbif", "hdbif_semregra", "arciris")}
        av.fte(conj.base, conj.nome, conj.fold, pares, conj.M.copy(), C, np.full(npar, 0.5))
    return {(r["sistema"], r["base"], r["motivo"]): r for r in av.linhas_falhas_por_base()}


# ============================================================================
# Conta refeita sem as funções do módulo e sem BLAS
# ============================================================================

def _motivos_por_imagem(cen: Cenario, sis: str, conj: Conjunto) -> list[str]:
    if sis == "openiris":
        return ["" if cen.ok_openiris[conj.base][i] else "falha" for i in conj.image_ids]
    m = [cen.motivo[("hdbif" if sis.startswith("hdbif") else sis, conj.base)][i] for i in conj.image_ids]
    return [x if x in STATUS_LOCAL else "" for x in m] if sis == "hdbif_semregra" else m


def _conta_refeita(cen: Cenario) -> dict[tuple[str, str, str], dict]:
    out = {}
    for base in BASES:
        conjs = [c for c in cen.conjuntos if c.base == base]
        for sis in SISTEMAS:
            partes = []
            for conj in conjs:
                pos = {s: j for j, s in enumerate(conj.sujeitos)}
                sidx = [pos[i.split("/")[1]] for i in conj.image_ids]
                partes.append((conj, sidx, _motivos_por_imagem(cen, sis, conj)))
            motivos = sorted({x for _c, _s, m in partes for x in m} - {""})
            for alvo in ["total"] + ([] if sis == "openiris" else motivos):
                taxas, reps, n_img, n_fal = [], [], 0, 0
                for conj, sidx, mots in partes:
                    S = len(conj.sujeitos)
                    f, n = [0] * S, [0] * S
                    for s, x in zip(sidx, mots):
                        n[s] += 1
                        if (x != "") if alvo == "total" else (x == alvo):
                            f[s] += 1
                    taxas.append(Fraction(sum(f), sum(n)))
                    rep = []
                    for linha in conj.M.tolist():
                        den = sum(mb * nb for mb, nb in zip(linha, n))
                        assert den > 0
                        rep.append(Fraction(sum(mb * fb for mb, fb in zip(linha, f)), den))
                    reps.append(rep)
                    n_img += sum(n)
                    n_fal += sum(f)
                J = len(partes)
                media = np.asarray([float(sum(r[b] for r in reps) / J) for b in range(cen.n_boot)], dtype=np.float64)
                lo, hi = np.quantile(media, [(1.0 - cen.ci) / 2.0, 1.0 - (1.0 - cen.ci) / 2.0])
                out[(sis, base, alvo)] = {"n_imagens": n_img, "n_falhas": n_fal, "taxa": float(sum(taxas) / J),
                                          "ic_baixo": float(lo), "ic_alto": float(hi)}
    return out


# ============================================================================
# Fixture: dois cenários (sementes, número de réplicas e nível do intervalo diferentes)
# ============================================================================

CENARIOS = [(20261121, 200, 0.95), (5, 157, 0.90)]


@pytest.fixture(scope="module", params=CENARIOS, ids=[f"semente{s}_boot{b}_ic{c}" for s, b, c in CENARIOS])
def cenario(request) -> Cenario:
    cen = _gerar(*request.param)
    with warnings.catch_warnings(record=True) as avisos, \
            np.errstate(divide="warn", over="warn", invalid="warn", under="ignore"):
        warnings.simplefilter("always")
        cen.linhas = _rodar_modulo(cen)
    cen.avisos = list(avisos)
    cen.esperado = _conta_refeita(cen)
    return cen


# ============================================================================
# Testes
# ============================================================================

def test_desenho_sintetico_cobre_motivos_em_0_a_5_folds(cenario):
    """Confere o próprio gerador: cada motivo do Thousand aparece exatamente nos folds do desenho."""
    thousand = [c for c in cenario.conjuntos if c.base == "thousand"]
    assert [c.fold for c in thousand] == list(range(N_FOLDS))
    for c, padrao in PADRAO_THOUSAND.items():
        m = cenario.motivo[(c, "thousand")]
        for mot, fl in padrao.items():
            assert [k for k, conj in enumerate(thousand) if any(m[i] == mot for i in conj.image_ids)] == fl, (c, mot)
        assert {len(fl) for fl in padrao.values()} == {0, 1, 2, 3, 4, 5}, c
    for (c, base), lista in MOTIVOS_OUTRAS.items():
        assert sorted(set(cenario.motivo[(c, base)].values()) - {""}) == sorted(lista)
    # um conjunto por base fora do Thousand; folds com números diferentes de indivíduos e de imagens
    assert [c.base for c in cenario.conjuntos if c.base != "thousand"] == ["interval", "lamp"]
    assert len({len(c.image_ids) for c in thousand}) > 1 and len({len(c.sujeitos) for c in thousand}) > 1
    for conj in cenario.conjuntos:
        por_suj = {s: sum(i.split("/")[1] == s for i in conj.image_ids) for s in conj.sujeitos}
        assert min(por_suj.values()) >= 4 and sum(por_suj.values()) == len(conj.image_ids)
    # toda linha esperada conta todas as imagens da base (por motivo também)
    for (_s, base, _m), e in cenario.esperado.items():
        assert e["n_imagens"] == len(cenario.ids_da_base[base])


def test_so_avisos_espurios_do_matmul(cenario):
    arq = Path(x07.__file__).resolve()
    outros = [f"{w.category.__name__}: {w.message} ({w.filename}:{w.lineno})" for w in cenario.avisos
              if not (w.category is RuntimeWarning and str(w.message) in AVISOS_ESPURIOS
                      and Path(w.filename).resolve() == arq)]
    assert outros == []
    # os avisos aceitos são espúrios: nenhuma linha sai com valor não finito
    nao_finitos = [k for k, r in cenario.linhas.items()
                   if not all(math.isfinite(float(r[c])) for c in ("taxa", "ic_baixo", "ic_alto"))]
    assert nao_finitos == []


def test_mesmas_linhas_que_a_conta_refeita(cenario):
    assert sorted(cenario.linhas) == sorted(cenario.esperado) == sorted(c.chave for c in CASOS)


def test_motivo_ausente_em_todos_os_folds_nao_gera_linha(cenario):
    for c, padrao in PADRAO_THOUSAND.items():
        for mot in [m for m, fl in padrao.items() if not fl]:
            assert (c, "thousand", mot) not in cenario.linhas
            # o mesmo motivo aparece em outra base e lá tem linha: a ausência é por base
            assert any((c, b, mot) in cenario.linhas for b in ("interval", "lamp"))
    # codigo_zerado não é falta de código: não entra na leitura sem a regra em base nenhuma
    assert not any(k[0] == "hdbif_semregra" and k[2] == "codigo_zerado" for k in cenario.linhas)
    # nenhuma linha por motivo com zero falhas
    assert [k for k, r in cenario.linhas.items() if k[2] != "total" and int(r["n_falhas"]) == 0] == []


@pytest.mark.parametrize("caso", CASOS, ids=[c.nome for c in CASOS])
def test_linha_igual_a_conta_refeita(cenario, caso):
    esp = cenario.esperado[caso.chave]
    obt = cenario.linhas.get(caso.chave)
    assert obt is not None, f"{caso.chave}: linha ausente"
    problemas = []
    for campo in ("n_imagens", "n_falhas"):
        if int(obt[campo]) != esp[campo]:
            problemas.append(f"{campo}: {obt[campo]} != {esp[campo]}")
    for campo, tol in (("taxa", 1e-15), ("ic_baixo", 1e-12), ("ic_alto", 1e-12)):
        v = float(obt[campo])
        if not (math.isfinite(v) and abs(v - esp[campo]) <= tol):
            problemas.append(f"{campo}: {v!r} != {esp[campo]!r} (tolerância {tol})")
    assert problemas == [], f"{caso.chave}: " + "; ".join(problemas)
