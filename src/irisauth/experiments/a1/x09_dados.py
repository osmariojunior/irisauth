"""X09 — dados das bases externas: inventário, extração segura, rótulos, manifesto e cache [EXTENSÃO, post hoc].

Especificação fixada por SHA-256: ``docs/registros/extensao_a1_20261120/X09_bases_externas.md`` (seções 4.3 a 4.8 e
4.16). Este módulo não carrega modelo, não chama o open-iris e não calcula escore. Ele:

* lê só o diretório central de cada arquivo compactado (nome, tamanho e CRC-32) e classifica cada membro
  (seção 4.4, item 3): selecionado, ignorado (``__MACOSX``, arquivo que começa por ponto, ``Thumbs.db``), fora da
  regra, não imagem, inseguro (caminho absoluto, ``..``, vínculo simbólico) ou outro arquivo compactado;
* aplica as regras de rótulo da seção 4.5 (U1 e U2 na UTIRIS; C1 e C2 na CUST-Iris), parametrizadas pelo YAML do
  bloco, e classifica cada diferença como divergência de contagem ou de regra (seção 4.6);
* com as regras corrigidas do ADENDO 2 da seção 8 do plano (``REGRAS_DO_ADENDO_2``, que só valem com o de acordo do
  autor e ``regra.adendo``), exclui e conta à parte, por pessoa, a imagem da UTIRIS com pessoa ou olho diferente entre
  pasta e nome (U2 corrigida) e o BMP que não tem 1000×776 (U1 corrigida), e seleciona na CUST-Iris só a pasta
  imediata ``CUST-Iris-V1`` (C1 corrigida);
* com as regras do ADENDO 5 da seção 8 do plano (21/11/2026, ``REGRAS_DO_ADENDO_5``, de acordo do autor), aceita na
  UTIRIS uma lista de dimensões (BMP de exatamente 1000×776 ou exatamente 960×752); qualquer outra sai e é contada à
  parte, por dimensão e por pessoa, e as imagens que ficam são contadas por dimensão (``contagens_por_dimensao``);
* extrai só os membros rotulados, um a um, para uma pasta nova; nada de dentro dos arquivos é executado nem
  importado;
* monta o manifesto (colunas de ``irisauth.data.layout.MANIFEST_COLUMNS``) com o SHA-256 dos bytes de cada imagem,
  confere que ``cv2.imread`` (sistema A) e ``cv2.imdecode`` (manifesto e sistema B) dão a mesma matriz (seção 4.7) e
  monta o cache 150×150 com ``irisauth.data.preprocess.preprocess_uint8`` (seção 4.8).

O código lê bytes de imagem; nenhuma imagem é aberta, exibida ou descrita. Nenhuma função daqui grava fora da pasta
que recebe como argumento: quem decide onde se grava é :mod:`irisauth.experiments.a1.x09_bases_externas`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import stat
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
import pandas as pd

from irisauth.data import index as data_index
from irisauth.data import layout
from irisauth.data import preprocess

#: As mesmas extensões de ``irisauth.data.index.IMAGE_EXTENSIONS`` (seção 4.4, item 4).
EXTENSOES_DE_IMAGEM: tuple[str, ...] = tuple(sorted(data_index.IMAGE_EXTENSIONS))
#: Extensões tratadas como "outro arquivo compactado" (seção 4.4, item 3).
EXTENSOES_COMPACTADAS: frozenset[str] = frozenset({
    ".zip", ".rar", ".7z", ".tar", ".gz", ".tgz", ".bz2", ".tbz", ".tbz2", ".xz", ".txz", ".zst", ".lz", ".lzma",
    ".z", ".cab", ".iso", ".jar", ".war", ".apk", ".dmg",
})
CONTAGEM, REGRA = "contagem", "regra"
UTIRIS, CUST = "utiris", "cust_iris"
ARQUIVO_E_PASTAS, SO_ARQUIVO = "arquivo_e_pastas", "so_arquivo"
#: ADENDO 2 (seção 8 do plano, "Regras corrigidas do X09"): o que a etapa preparo faz com uma imagem em conflito entre
#: pasta e nome (U2) e com um BMP fora das dimensões da regra (U1). ``bloquear`` é a regra da especificação (divergência
#: de regra, a base fica bloqueada, seção 4.6); ``excluir`` é a regra corrigida (a imagem sai da base e é contada à
#: parte, por pessoa). A troca de um pelo outro muda a regra e por isso só passa pela trava de ``regra.adendo``.
BLOQUEAR, EXCLUIR = "bloquear", "excluir"
#: ADENDO 2 (U2 corrigida): motivo, no inventário, do membro em conflito entre pasta e nome. Texto do adendo.
MOTIVO_CONFLITO = "excluída: pessoa ou olho diferente entre pasta e nome"

#: Regras como a especificação as escreve (seção 4.5). Uma regra diferente no YAML só vale com adendo (seção 4.6).
REGRAS_DA_ESPECIFICACAO: dict[str, dict[str, Any]] = {
    UTIRIS: {
        "tipo": UTIRIS,
        "extensoes": [".bmp"],
        "pastas_de_imagem": None,
        "expressao": r"(?<![A-Za-z0-9])(\d{1,4})\s*[_\-. ]?\s*(L|R|LEFT|RIGHT)(?![A-Za-z])",
        "componentes_do_rotulo": ARQUIVO_E_PASTAS,
        "codigos_de_olho": None,
        "dimensoes": [1000, 776],
        "conflito_pasta_nome": BLOQUEAR,   # U2: "Todo outro componente que também case tem de dar a mesma pessoa e olho"
        "dimensoes_fora": BLOQUEAR,        # U1: "Todo BMP tem de decodificar com largura 1000 e altura 776"
    },
    CUST: {
        "tipo": CUST,
        "extensoes": list(EXTENSOES_DE_IMAGEM),
        "pastas_de_imagem": None,
        "expressao": r"^(\d{1,4})_([0-9])_(\d{1,3})$",
        "componentes_do_rotulo": SO_ARQUIVO,
        "codigos_de_olho": ["1", "2"],
        "dimensoes": None,
        "conflito_pasta_nome": BLOQUEAR,   # sem efeito: a C2 não lê as pastas
        "dimensoes_fora": BLOQUEAR,        # sem efeito: a C1 não inclui a dimensão (480×480 é contagem, seção 4.6)
    },
}
CAMPOS_DA_REGRA = tuple(REGRAS_DA_ESPECIFICACAO[UTIRIS])

#: ADENDO 2 (seção 8 do plano, "Regras corrigidas do X09"): as regras propostas pelo assistente. Só valem com o de acordo
#: do autor registrado na seção 8 e com ``regra.adendo`` igual à data dele (seção 4.6); sem isso, a etapa preparo grava
#: a divergência ``regra_sem_adendo`` e a base fica bloqueada. Mudam só: na UTIRIS, ``conflito_pasta_nome`` (U2
#: corrigida) e ``dimensoes_fora`` (U1 corrigida); na CUST-Iris, ``pastas_de_imagem`` (C1 corrigida, pasta imediata
#: exatamente ``CUST-Iris-V1``). As expressões, a ordem dos componentes, U3, C2, C3 e as dimensões não mudam.
REGRAS_DO_ADENDO_2: dict[str, dict[str, Any]] = {
    UTIRIS: {**copy.deepcopy(REGRAS_DA_ESPECIFICACAO[UTIRIS]), "conflito_pasta_nome": EXCLUIR, "dimensoes_fora": EXCLUIR},
    CUST: {**copy.deepcopy(REGRAS_DA_ESPECIFICACAO[CUST]), "pastas_de_imagem": ["CUST-Iris-V1"]},
}

#: ADENDO 5 (seção 8 do plano, 21/11/2026, "Regras que passam a valer"): as regras com o de acordo do autor. Na UTIRIS,
#: as do ADENDO 2 com a U1 de dimensão trocada: fica na base todo BMP de exatamente 1000×776 ou exatamente 960×752
#: (largura × altura); qualquer outra dimensão sai e é contada à parte. A ordem da lista conta: a primeira dimensão é a
#: da especificação (seção 4.5), e a sensibilidade descritiva do ADENDO 5 fica só com ela
#: (:func:`dimensao_da_sensibilidade`). Na CUST-Iris, a C1 do ADENDO 2, sem mudança. U2, U3, C2 e C3 não mudam.
REGRAS_DO_ADENDO_5: dict[str, dict[str, Any]] = {
    UTIRIS: {**copy.deepcopy(REGRAS_DO_ADENDO_2[UTIRIS]), "dimensoes": [[1000, 776], [960, 752]]},
    CUST: copy.deepcopy(REGRAS_DO_ADENDO_2[CUST]),
}


class ErroDados(RuntimeError):
    """Erro de uso ou de integridade na etapa de dados do X09."""


def _inteiro_positivo(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) and int(v) > 0


def ler_dimensoes(valor: Any) -> tuple[tuple[int, int], ...] | None:
    """ADENDO 5: dimensões aceitas por uma regra, como tupla de pares ``(largura, altura)``, na ordem dada.

    Aceita ``None`` (regra sem dimensão, como a C1), um par ``[largura, altura]`` (a forma da especificação e do
    ADENDO 2, que vira uma lista de um par) ou uma lista de pares ``[[largura, altura], ...]`` (a forma do ADENDO 5).
    Qualquer outra forma, valor que não seja inteiro positivo, lista vazia ou dimensão repetida é recusada, para que a
    leitura não fique ambígua.
    """
    if valor is None:
        return None
    if isinstance(valor, (str, bytes)) or not isinstance(valor, Sequence):
        raise ErroDados(f"dimensoes inválido: {valor!r} (use [largura, altura] ou [[largura, altura], ...])")
    itens = list(valor)
    if len(itens) == 2 and all(_inteiro_positivo(x) for x in itens):
        pares = [itens]
    elif itens and all(isinstance(x, Sequence) and not isinstance(x, (str, bytes)) and len(x) == 2 for x in itens):
        pares = [list(x) for x in itens]
    else:
        raise ErroDados(f"dimensoes inválido: {valor!r} (use [largura, altura] ou [[largura, altura], ...])")
    out: list[tuple[int, int]] = []
    for w, h in pares:
        if not (_inteiro_positivo(w) and _inteiro_positivo(h)):
            raise ErroDados(f"dimensoes inválido: {valor!r} (largura e altura têm de ser inteiros positivos)")
        out.append((int(w), int(h)))
    if len(set(out)) != len(out):
        raise ErroDados(f"dimensoes inválido: {valor!r} (dimensão repetida)")
    return tuple(out)


def chave_da_dimensao(dim: Sequence[int]) -> str:
    """``"<largura>x<altura>"``, a chave das contagens por dimensão (a mesma de ``tamanhos`` no resumo)."""
    return f"{int(dim[0])}x{int(dim[1])}"


def texto_das_dimensoes(dims: Sequence[Sequence[int]], conjuncao: str = "nem") -> str:
    """ADENDO 5: ``"1000×776"`` ou ``"1000×776 nem 960×752"`` (com ``conjuncao``), na ordem da regra."""
    partes_ = [f"{int(w)}×{int(h)}" for w, h in dims]
    if not partes_:
        raise ErroDados("lista de dimensões vazia")
    if len(partes_) == 1:
        return partes_[0]
    return ", ".join(partes_[:-1]) + f" {conjuncao} " + partes_[-1]


# ============================================================================
# Regra, membro e divergência
# ============================================================================

@dataclass(frozen=True)
class Regra:
    """Regra de seleção e de rótulo de uma base (seção 4.5), como está no YAML do bloco."""

    tipo: str
    extensoes: tuple[str, ...]
    pastas_de_imagem: tuple[str, ...] | None
    expressao: str
    componentes_do_rotulo: str
    codigos_de_olho: tuple[str, ...] | None
    #: ADENDO 5: tupla de pares ``(largura, altura)`` aceitos, na ordem do YAML (a primeira é a da especificação); a
    #: forma de um par só, da especificação e do ADENDO 2, vira uma tupla de um par (:func:`ler_dimensoes`).
    dimensoes: tuple[tuple[int, int], ...] | None
    #: ADENDO 2 (U2 corrigida): ``bloquear`` (especificação) ou ``excluir`` (regra corrigida).
    conflito_pasta_nome: str = BLOQUEAR
    #: ADENDO 2 (U1 corrigida): ``bloquear`` (especificação) ou ``excluir`` (regra corrigida).
    dimensoes_fora: str = BLOQUEAR
    adendo: str | None = None

    @classmethod
    def de_parametros(cls, d: Mapping[str, Any]) -> "Regra":
        tipo = str(d["tipo"])
        if tipo not in REGRAS_DA_ESPECIFICACAO:
            raise ErroDados(f"tipo de regra desconhecido: {tipo!r}")
        esp = REGRAS_DA_ESPECIFICACAO[tipo]
        comp = str(d.get("componentes_do_rotulo") or esp["componentes_do_rotulo"])
        if comp not in (ARQUIVO_E_PASTAS, SO_ARQUIVO):
            raise ErroDados(f"componentes_do_rotulo inválido: {comp!r}")
        dims = ler_dimensoes(d.get("dimensoes"))      # ADENDO 5: um par ou uma lista de pares
        pastas = d.get("pastas_de_imagem")
        olhos = d.get("codigos_de_olho")
        # ADENDO 2: campo ausente vale como na especificação (bloquear); só "bloquear" e "excluir" são aceitos, e
        # "excluir" só onde tem efeito (conflito: UTIRIS com rótulo pelo arquivo e pelas pastas; dimensão: regra com
        # dimensoes), para que um YAML com a troca num lugar sem efeito não pareça regra nova aprovada.
        conflito = str(d.get("conflito_pasta_nome") or esp["conflito_pasta_nome"])
        fora = str(d.get("dimensoes_fora") or esp["dimensoes_fora"])
        for nome, valor in (("conflito_pasta_nome", conflito), ("dimensoes_fora", fora)):
            if valor not in (BLOQUEAR, EXCLUIR):
                raise ErroDados(f"{nome} inválido: {valor!r} (use {BLOQUEAR!r} ou {EXCLUIR!r})")
        if conflito == EXCLUIR and (tipo != UTIRIS or comp != ARQUIVO_E_PASTAS):
            raise ErroDados("conflito_pasta_nome: excluir só vale na UTIRIS com componentes_do_rotulo arquivo_e_pastas")
        if fora == EXCLUIR and dims is None:
            raise ErroDados("dimensoes_fora: excluir exige dimensoes na regra")
        return cls(
            tipo=tipo,
            extensoes=tuple(str(e).lower() for e in d["extensoes"]),
            pastas_de_imagem=None if pastas is None else tuple(str(p) for p in pastas),
            expressao=str(d["expressao"]),
            componentes_do_rotulo=comp,
            codigos_de_olho=None if olhos is None else tuple(str(o) for o in olhos),
            dimensoes=dims,
            conflito_pasta_nome=conflito,
            dimensoes_fora=fora,
            adendo=None if not d.get("adendo") else str(d["adendo"]),
        )

    def como_dict(self) -> dict[str, Any]:
        return {
            "tipo": self.tipo, "extensoes": list(self.extensoes),
            "pastas_de_imagem": None if self.pastas_de_imagem is None else list(self.pastas_de_imagem),
            "expressao": self.expressao, "componentes_do_rotulo": self.componentes_do_rotulo,
            "codigos_de_olho": None if self.codigos_de_olho is None else list(self.codigos_de_olho),
            # ADENDO 5: sempre lista de pares [[largura, altura], ...], também quando a regra tem uma dimensão só.
            "dimensoes": None if self.dimensoes is None else [list(x) for x in self.dimensoes],
            "conflito_pasta_nome": self.conflito_pasta_nome, "dimensoes_fora": self.dimensoes_fora,
        }

    def igual_a(self, referencia: Mapping[str, Mapping[str, Any]]) -> bool:
        """True se a regra é a de ``referencia[tipo]`` em todos os campos (a ordem das extensões não importa; a das
        dimensões importa, porque a primeira é a da sensibilidade do ADENDO 5)."""
        ref = referencia[self.tipo]
        atual = self.como_dict()
        for chave in CAMPOS_DA_REGRA:
            a, b = atual[chave], ref[chave]
            if chave == "extensoes":
                a, b = sorted(a), sorted(str(x).lower() for x in b)
            if chave == "dimensoes":
                # ADENDO 5: [w, h] e [[w, h]] são a mesma regra.
                d = ler_dimensoes(b)
                b = None if d is None else [list(x) for x in d]
            if a != b:
                return False
        return True

    def igual_a_especificacao(self) -> bool:
        """True se a regra é a da seção 4.5, sem mudança. Os campos do ADENDO 2 (``conflito_pasta_nome`` e
        ``dimensoes_fora``) entram na comparação: com ``excluir``, a regra é nova e exige ``regra.adendo``."""
        return self.igual_a(REGRAS_DA_ESPECIFICACAO)

    def igual_ao_adendo_2(self) -> bool:
        """True se a regra é a regra corrigida do ADENDO 2 para este tipo de base."""
        return self.igual_a(REGRAS_DO_ADENDO_2)

    def igual_ao_adendo_5(self) -> bool:
        """ADENDO 5: True se a regra é a que passa a valer pelo ADENDO 5 para este tipo de base."""
        return self.igual_a(REGRAS_DO_ADENDO_5)

    def aceita_dimensao(self, largura: Any, altura: Any) -> bool:
        """ADENDO 5: True se ``(largura, altura)`` é exatamente uma das dimensões da regra (776×1000 não é 1000×776).
        Regra sem dimensões aceita qualquer uma."""
        if self.dimensoes is None:
            return True
        return (int(largura), int(altura)) in self.dimensoes

    @property
    def rx(self) -> re.Pattern:
        return re.compile(self.expressao, re.IGNORECASE)


@dataclass
class Divergencia:
    """Uma diferença entre o que a etapa ``preparo`` encontrou e o que a especificação descreve (seção 4.6)."""

    tipo: str                     # "contagem" ou "regra"
    item: str
    detalhe: str
    obtido: Any = None
    esperado: Any = None
    exemplos: list = field(default_factory=list)

    def como_dict(self) -> dict[str, Any]:
        return {"tipo": self.tipo, "item": self.item, "detalhe": self.detalhe, "obtido": self.obtido,
                "esperado": self.esperado, "exemplos": list(self.exemplos)[:20], "n_exemplos": len(self.exemplos)}


def partes(nome: str) -> tuple[str, ...]:
    """Partes do caminho de um membro (barras ``/`` e ``\\``), sem partes vazias."""
    return tuple(p for p in re.split(r"[\\/]+", str(nome)) if p != "")


def padrao_de_nome(nome: str) -> str:
    """Padrão de um nome para agrupar sem listar: sequências de dígitos viram ``9`` e de letras viram ``A``."""
    return re.sub(r"[A-Za-z]+", "A", re.sub(r"\d+", "9", str(nome)))


def _modo(info: zipfile.ZipInfo) -> int:
    return (int(info.external_attr) >> 16) & 0xFFFF


def membro_inseguro(info: zipfile.ZipInfo) -> str | None:
    """Motivo de insegurança de um membro (seção 4.4, item 3), ou ``None``."""
    nome = str(info.filename)
    if nome.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", nome):
        return "inseguro: caminho absoluto"
    if ".." in partes(nome):
        return "inseguro: contém .."
    if stat.S_ISLNK(_modo(info)):
        return "inseguro: vínculo simbólico"
    return None


def motivo_ignorado(p: Sequence[str]) -> str | None:
    """``__MACOSX``, arquivo que começa por ponto e ``Thumbs.db`` são ignorados e listados (seção 4.4, item 3)."""
    if not p:
        return "ignorado: nome vazio"
    if "__MACOSX" in p:
        return "ignorado: pasta __MACOSX"
    if p[-1].startswith("."):
        return "ignorado: arquivo que começa por ponto"
    if p[-1].lower() == "thumbs.db":
        return "ignorado: Thumbs.db"
    return None


def extensao(p: Sequence[str]) -> str:
    return PurePosixPath(p[-1]).suffix.lower() if p else ""


# ============================================================================
# Inventário (sem extrair)
# ============================================================================

@dataclass
class Inventario:
    """Lista de membros classificados e as divergências de regra que o inventário já mostra."""

    linhas: list[dict[str, Any]]
    selecionados: list[zipfile.ZipInfo]
    divergencias: list[Divergencia]
    bytes_selecionados: int

    @property
    def n_membros(self) -> int:
        return len(self.linhas)

    def contagem_por_motivo(self) -> dict[str, int]:
        return dict(Counter(str(l["motivo"]) for l in self.linhas))


def inventariar(caminho_zip: Path, regra: Regra, teto_bytes: int) -> Inventario:
    """Seção 4.4, item 3: lê o diretório central e classifica cada membro, sem extrair nem abrir nenhum.

    Divergência de regra: membro inseguro, outro arquivo compactado, nenhum membro selecionado, ou soma dos tamanhos
    descompactados declarados dos selecionados acima de ``teto_bytes``.
    """
    linhas: list[dict[str, Any]] = []
    selecionados: list[zipfile.ZipInfo] = []
    inseguros, compactados = [], []
    with zipfile.ZipFile(caminho_zip) as zf:
        infos = zf.infolist()
    for info in infos:
        p = partes(info.filename)
        motivo = membro_inseguro(info)
        if motivo is not None:
            inseguros.append(info.filename)
        elif info.is_dir():
            motivo = "pasta"
        else:
            motivo = motivo_ignorado(p)
            if motivo is None:
                ext = extensao(p)
                if ext in EXTENSOES_COMPACTADAS:
                    motivo = "outro arquivo compactado"
                    compactados.append(info.filename)
                elif ext not in EXTENSOES_DE_IMAGEM:
                    motivo = "não é imagem"
                elif ext not in regra.extensoes:
                    motivo = (f"fora da regra U1 (extensão {ext})" if regra.tipo == UTIRIS
                              else f"fora da regra C1 (extensão {ext})")
                elif regra.pastas_de_imagem is not None and (len(p) < 2 or p[-2] not in regra.pastas_de_imagem):
                    motivo = "fora das pastas da regra"
                else:
                    motivo = "selecionado"
                    selecionados.append(info)
        linhas.append({"membro": info.filename, "bytes": int(info.file_size), "crc32": f"{int(info.CRC) & 0xFFFFFFFF:08x}",
                       "extraido": False, "motivo": motivo})
    div: list[Divergencia] = []
    if inseguros:
        div.append(Divergencia(REGRA, "membro_inseguro", "membro com caminho absoluto, com .. ou vínculo simbólico",
                               obtido=len(inseguros), esperado=0, exemplos=inseguros))
    if compactados:
        div.append(Divergencia(REGRA, "arquivo_compactado_dentro", "membro que é outro arquivo compactado",
                               obtido=len(compactados), esperado=0, exemplos=compactados))
    total = int(sum(int(i.file_size) for i in selecionados))
    if not selecionados:
        div.append(Divergencia(REGRA, "nenhum_membro_selecionado",
                               f"a regra {'U1' if regra.tipo == UTIRIS else 'C1'} não seleciona nenhum membro",
                               obtido=0, esperado="pelo menos 1"))
    if total > int(teto_bytes):
        div.append(Divergencia(REGRA, "teto_de_tamanho", "soma dos tamanhos descompactados declarados acima do teto",
                               obtido=total, esperado=f"<= {int(teto_bytes)}"))
    return Inventario(linhas=linhas, selecionados=selecionados, divergencias=div, bytes_selecionados=total)


# ============================================================================
# Rótulos (seção 4.5)
# ============================================================================

@dataclass(frozen=True)
class Rotulo:
    membro: str
    rel_path: str
    pessoa: str
    olho: str
    nome: str             # nome do arquivo sem extensão
    image_id: str
    class_id: str


def numero_da_pessoa(texto: str) -> str:
    """Inteiro escrito com zeros à esquerda até completar pelo menos três dígitos (seção 4.5)."""
    return f"{int(texto):03d}"


def _casamento_u2(componente: str, rx: re.Pattern) -> tuple[str, str] | None:
    """Pessoa e olho da primeira ocorrência da expressão da U2 num componente do caminho, ou ``None``."""
    m = rx.search(componente)
    if not m:
        return None
    return numero_da_pessoa(m.group(1)), m.group(2)[0].upper()


def rotulo_utiris(p: Sequence[str], regra: Regra) -> tuple[tuple[str, str] | None, list[tuple[str, str, str]]]:
    """U2: pessoa e olho do primeiro componente que casa (nome sem extensão, depois as pastas, da mais próxima para a
    mais distante); em cada componente vale a primeira ocorrência. Devolve ``(rótulo ou None, casamentos)``, em que
    ``casamentos`` lista ``(componente, pessoa, olho)`` de todo componente que casou."""
    rx = regra.rx
    componentes = [PurePosixPath(p[-1]).stem]
    if regra.componentes_do_rotulo == ARQUIVO_E_PASTAS:
        componentes += list(reversed(p[:-1]))
    casamentos = []
    for comp in componentes:
        c = _casamento_u2(comp, rx)
        if c is not None:
            casamentos.append((comp, c[0], c[1]))
    if not casamentos:
        return None, []
    return (casamentos[0][1], casamentos[0][2]), casamentos


def excluida_por_conflito(membro: str, p: Sequence[str], regra: Regra, rotulo: tuple[str, str]) -> dict[str, Any]:
    """ADENDO 2 (U2 corrigida): registro de uma imagem que fica fora por pessoa ou olho diferente entre pasta e nome.

    Traz o membro, a pessoa e o olho pelo nome do arquivo e por cada pasta que casa com a expressão, e a pessoa e o olho
    de contagem, que são os do primeiro componente que casa (o que a U2 manda usar; nos 793 BMP da lista real, o nome
    do arquivo). A imagem não recebe rótulo e não é extraída; ``pessoa`` só serve à contagem à parte, por pessoa.
    """
    rx = regra.rx
    nome = _casamento_u2(PurePosixPath(p[-1]).stem, rx)
    pastas = []
    for pasta in reversed(p[:-1]):
        c = _casamento_u2(pasta, rx)
        if c is not None:
            pastas.append({"pasta": pasta, "pessoa": c[0], "olho": c[1]})
    return {"membro": membro, "motivo": MOTIVO_CONFLITO, "pessoa": rotulo[0], "olho": rotulo[1],
            "pelo_nome": None if nome is None else {"pessoa": nome[0], "olho": nome[1]}, "pelas_pastas": pastas}


def rotulo_cust(p: Sequence[str], regra: Regra) -> tuple[str, str, str] | None:
    """C2: ``^(\\d{1,4})_([0-9])_(\\d{1,3})$`` no nome sem extensão. Devolve ``(pessoa, código do olho, imagem)``."""
    m = re.match(regra.expressao, PurePosixPath(p[-1]).stem)
    if not m:
        return None
    return numero_da_pessoa(m.group(1)), m.group(2), m.group(3)


def rotular(inv: Inventario, regra: Regra,
            chave: str) -> tuple[list[Rotulo], list[Divergencia], dict[str, Any], list[dict[str, Any]]]:
    """Aplica U2 ou C2 a cada membro selecionado. Divergências de regra: nome sem casamento, pasta e arquivo com
    pessoa ou olho diferentes (só com ``conflito_pasta_nome = bloquear``, a regra da especificação), código de olho fora
    da lista e ``image_id`` repetido. Devolve ``(rótulos, divergências, padrões, excluídas)``: os padrões de nome
    encontrados (contagem por padrão), para o adendo da seção 4.6, e a lista das imagens excluídas por conflito entre
    pasta e nome (ADENDO 2, U2 corrigida, com ``conflito_pasta_nome = excluir``; vazia na regra da especificação)."""
    rotulos: list[Rotulo] = []
    sem, conflitos, olho_invalido = [], [], []
    excluidas: list[dict[str, Any]] = []
    for info in inv.selecionados:
        p = partes(info.filename)
        nome = PurePosixPath(p[-1]).stem
        if regra.tipo == UTIRIS:
            r, casamentos = rotulo_utiris(p, regra)
            if r is None:
                # Sem casamento em nenhum componente: divergência de regra também na regra corrigida (ADENDO 2).
                sem.append(info.filename)
                continue
            if any((c[1], c[2]) != r for c in casamentos[1:]):
                if regra.conflito_pasta_nome == EXCLUIR:
                    # ADENDO 2 (U2 corrigida): no conflito, a imagem não recebe rótulo, não é extraída, vai para o
                    # inventário com o motivo do adendo e é contada à parte, por pessoa; deixa de ser divergência de
                    # regra (pasta_e_arquivo_divergem).
                    excluidas.append(excluida_por_conflito(info.filename, p, regra, r))
                    continue
                conflitos.append(f"{info.filename} ({'; '.join(f'{c[0]}: {c[1]} {c[2]}' for c in casamentos)})")
            pessoa, olho = r
        else:
            r = rotulo_cust(p, regra)
            if r is None:
                sem.append(info.filename)
                continue
            pessoa, olho, _ = r
            if regra.codigos_de_olho is not None and olho not in regra.codigos_de_olho:
                olho_invalido.append(info.filename)
        rotulos.append(Rotulo(
            membro=info.filename, rel_path="/".join(p), pessoa=pessoa, olho=olho, nome=nome,
            image_id=layout.make_image_id(chave, pessoa, olho, nome), class_id=layout.make_class_id(chave, pessoa, olho),
        ))
    div: list[Divergencia] = []
    nome_regra = "U2" if regra.tipo == UTIRIS else "C2"
    if sem:
        div.append(Divergencia(REGRA, "nome_sem_casamento", f"arquivo de imagem que não casa com a expressão {nome_regra}",
                               obtido=len(sem), esperado=0, exemplos=sem))
    if conflitos:
        div.append(Divergencia(REGRA, "pasta_e_arquivo_divergem",
                               "pasta e arquivo dão pessoa ou olho diferentes (regra U2)", obtido=len(conflitos),
                               esperado=0, exemplos=conflitos))
    if olho_invalido:
        div.append(Divergencia(REGRA, "codigo_de_olho_invalido", "código de olho que não é 1 nem 2 (regra C2)",
                               obtido=len(olho_invalido), esperado=0, exemplos=olho_invalido))
    ids = Counter(r.image_id for r in rotulos)
    repetidos = sorted(i for i, n in ids.items() if n > 1)
    if repetidos:
        div.append(Divergencia(REGRA, "image_id_repetido", "dois arquivos dão o mesmo image_id",
                               obtido=len(repetidos), esperado=0,
                               exemplos=[f"{i}: {', '.join(r.membro for r in rotulos if r.image_id == i)}"
                                         for i in repetidos]))
    nomes = [partes(i.filename) for i in inv.selecionados]
    padroes = {
        "nome_do_arquivo": dict(Counter(padrao_de_nome(p[-1]) for p in nomes).most_common()),
        "caminho": dict(Counter("/".join(padrao_de_nome(x) for x in p) for p in nomes).most_common()),
        "pasta_imediata": dict(Counter(p[-2] if len(p) > 1 else "" for p in nomes).most_common(30)),
    }
    return rotulos, div, padroes, excluidas


def marcar_no_inventario(inv: Inventario, membros: Iterable[str], motivo: str) -> int:
    """ADENDO 2: troca o motivo ``selecionado`` pelo motivo da exclusão nas linhas do inventário desses membros.

    Só o motivo muda; a coluna ``extraido`` é decidida na gravação. Lança :class:`ErroDados` se algum membro não for uma
    linha ``selecionado`` do inventário (nenhuma exclusão pode ficar sem linha nem atingir membro de outro motivo).
    """
    alvo = set(membros)
    n = 0
    for linha in inv.linhas:
        if linha["membro"] in alvo:
            if linha["motivo"] != "selecionado":
                raise ErroDados(f"exclusão de um membro que não estava selecionado: {linha['membro']} ({linha['motivo']})")
            linha["motivo"] = motivo
            n += 1
    if n != len(alvo):
        raise ErroDados(f"exclusão de {len(alvo)} membros, mas {n} linhas do inventário foram marcadas")
    return n


# ============================================================================
# Extração (seção 4.4, item 4)
# ============================================================================

def pasta_vazia_ou_ausente(pasta: Path) -> bool:
    return (not pasta.exists()) or (pasta.is_dir() and not any(pasta.iterdir()))


def extrair(caminho_zip: Path, selecionados: Sequence[zipfile.ZipInfo], destino: Path) -> dict[str, str]:
    """Extrai os membros selecionados, um a um, para ``destino`` (que tem de estar vazio ou ausente).

    Cada arquivo é escrito com modo 0644 e nunca sobrescreve outro; a leitura completa do membro pelo ``zipfile``
    confere o CRC-32. Devolve ``{membro: SHA-256 dos bytes}``. Nada do arquivo é executado nem importado.
    """
    destino = Path(destino)
    if not pasta_vazia_ou_ausente(destino):
        raise ErroDados(f"a pasta de extração {destino} tem de estar vazia (seção 4.4, item 4)")
    destino.mkdir(parents=True, exist_ok=True)
    raiz = destino.resolve()
    hashes: dict[str, str] = {}
    with zipfile.ZipFile(caminho_zip) as zf:
        for info in selecionados:
            if membro_inseguro(info) is not None:
                raise ErroDados(f"membro inseguro não pode ser extraído: {info.filename}")
            alvo = raiz.joinpath(*partes(info.filename))
            if not str(alvo.resolve()).startswith(str(raiz) + os.sep):
                raise ErroDados(f"membro sairia da pasta de extração: {info.filename}")
            alvo.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            fd = os.open(alvo, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with zf.open(info) as origem, os.fdopen(fd, "wb") as saida:
                for bloco in iter(lambda: origem.read(1 << 20), b""):
                    h.update(bloco)
                    saida.write(bloco)
            hashes[info.filename] = h.hexdigest()
    return hashes


def arquivos_extraidos(pasta: Path) -> set[str]:
    """Caminhos relativos (com ``/``) de todos os arquivos dentro de ``pasta``."""
    raiz = Path(pasta)
    return {q.relative_to(raiz).as_posix() for q in raiz.rglob("*") if q.is_file() or q.is_symlink()}


def apagar_da_extracao(pasta: Path, rel_paths: Iterable[str]) -> int:
    """ADENDO 2 (U1 corrigida): apaga da pasta temporária de extração os arquivos excluídos depois da leitura (BMP fora
    das dimensões da regra), e as pastas que ficarem vazias, para que não cheguem a ``extraido/``.

    Só apaga dentro de ``pasta`` (a ``.extraido_XXXX`` criada pela execução); um caminho que sairia dela é recusado.
    """
    raiz = Path(pasta).resolve()
    n = 0
    for rel in rel_paths:
        alvo = raiz.joinpath(*partes(rel))
        if not str(alvo.resolve()).startswith(str(raiz) + os.sep) or not alvo.is_file():
            raise ErroDados(f"arquivo excluído fora da pasta de extração ou ausente: {rel}")
        alvo.unlink()
        n += 1
        d = alvo.parent
        while d != raiz and d.is_dir() and not any(d.iterdir()):
            d.rmdir()
            d = d.parent
    return n


# ============================================================================
# Leitura das imagens extraídas (seções 4.6 e 4.7)
# ============================================================================

def formato_pelos_bytes(raw: bytes) -> str:
    """Formato do arquivo pela assinatura dos primeiros bytes (só para o resumo e a conferência de formato)."""
    if raw[:2] == b"BM":
        return "bmp"
    if raw[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if raw[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    return "desconhecido"


@dataclass(frozen=True)
class InfoImagem:
    legivel: bool
    largura: int | None
    altura: int | None
    sha256: str
    formato: str
    canais: int | None
    profundidade: str | None
    leitores_iguais: bool | None


def ler_com_imdecode(raw: bytes) -> np.ndarray | None:
    """``cv2.imdecode(bytes, cv2.IMREAD_GRAYSCALE)``, como em ``irisauth.data.index._probe`` (manifesto e sistema B)."""
    if not raw:
        return None
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None or img.ndim != 2 or img.size == 0:
        return None
    return img


def ler_com_imread(caminho: Path) -> np.ndarray | None:
    """``irisauth.data.preprocess.read_gray`` (``cv2.imread`` sobre o caminho), o leitor do sistema A."""
    try:
        return preprocess.read_gray(caminho)
    except (OSError, ValueError):
        return None


def ler_imagem(caminho: Path, leitor_a=ler_com_imread, leitor_b=ler_com_imdecode) -> InfoImagem:
    """Largura, altura, legibilidade, SHA-256, formato, canais e profundidade; e se os dois leitores concordam.

    ``leitor_a`` e ``leitor_b`` existem para o teste trocar um deles por um substituto (seção 10).
    """
    raw = Path(caminho).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    fmt = formato_pelos_bytes(raw)
    cinza = leitor_b(raw)
    if cinza is None:
        return InfoImagem(False, None, None, sha, fmt, None, None, None)
    bruto = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    canais = None if bruto is None else (1 if bruto.ndim == 2 else int(bruto.shape[2]))
    profundidade = None if bruto is None else str(bruto.dtype)
    outro = leitor_a(Path(caminho))
    iguais = bool(outro is not None and outro.shape == cinza.shape and np.array_equal(outro, cinza))
    return InfoImagem(True, int(cinza.shape[1]), int(cinza.shape[0]), sha, fmt, canais, profundidade, iguais)


# ============================================================================
# Manifesto e resumo (seção 4.7)
# ============================================================================

def montar_manifesto(rotulos: Sequence[Rotulo], infos: Mapping[str, InfoImagem], chave: str) -> pd.DataFrame:
    """Manifesto com as colunas do projeto, ordenado por ``image_id``; imagens ilegíveis ficam fora."""
    linhas = []
    for r in rotulos:
        info = infos[r.membro]
        if not info.legivel:
            continue
        linhas.append({"image_id": r.image_id, "dataset": chave, "subject_id": r.pessoa, "eye": r.olho,
                       "class_id": r.class_id, "rel_path": r.rel_path, "width": int(info.largura),
                       "height": int(info.altura), "content_sha256": info.sha256})
    df = pd.DataFrame(linhas, columns=layout.MANIFEST_COLUMNS)
    df = df.sort_values("image_id", kind="stable").reset_index(drop=True)
    for col in layout.MANIFEST_TEXT_COLUMNS:
        df[col] = df[col].astype(object)
    for col in layout.MANIFEST_INT_COLUMNS:
        df[col] = df[col].astype("int32")
    return df[layout.MANIFEST_COLUMNS]


def ler_manifesto(caminho: Path) -> pd.DataFrame:
    """Lê um manifesto com as colunas de texto como texto (como ``layout.load_manifest``; seção 4.7)."""
    df = pd.read_csv(caminho, dtype={c: str for c in layout.MANIFEST_TEXT_COLUMNS}, keep_default_na=False)
    falta = [c for c in layout.MANIFEST_COLUMNS if c not in df.columns]
    if falta:
        raise ErroDados(f"{caminho}: colunas ausentes no manifesto: {falta}")
    for col in layout.MANIFEST_INT_COLUMNS:
        df[col] = df[col].astype("int32")
    for col in layout.MANIFEST_TEXT_COLUMNS:
        df[col] = df[col].astype(object)
    return df[layout.MANIFEST_COLUMNS]


def grupos_de_conteudo_identico(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Grupos de imagens com o mesmo ``content_sha256``, com a indicação de grupos que cruzam classes ou pessoas."""
    grupos = []
    for sha, g in df.groupby("content_sha256", sort=True):
        if len(g) < 2:
            continue
        grupos.append({"content_sha256": str(sha), "image_ids": sorted(g["image_id"].tolist()),
                       "cruza_classes": bool(g["class_id"].nunique() > 1),
                       "cruza_pessoas": bool(g["subject_id"].nunique() > 1)})
    return grupos


def imagens_por_classe(df: pd.DataFrame) -> dict[str, Any]:
    n = df.groupby("class_id").size()
    if n.empty:
        return {"minimo": None, "mediana": None, "maximo": None, "distribuicao": {}}
    return {"minimo": int(n.min()), "mediana": float(np.median(n.to_numpy())), "maximo": int(n.max()),
            "distribuicao": {str(k): int(v) for k, v in sorted(Counter(n.tolist()).items())}}


def resumo_da_base(df: pd.DataFrame, infos: Mapping[str, InfoImagem], rotulos: Sequence[Rotulo],
                   inv: Inventario, regra: Regra, exclusoes: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Conteúdo de ``manifestos/<chave>_resumo.json`` (seção 4.7): contagens, imagens por classe, tamanhos, formatos,
    ilegíveis e grupos de arquivos de conteúdo idêntico. Só números e nomes; nunca conteúdo de imagem.

    ``rotulos`` são as imagens que ficaram (depois das exclusões do ADENDO 2); ``exclusoes`` é o resultado de
    :func:`resumo_das_exclusoes`, gravado sob a chave ``exclusoes`` (ADENDO 2: dimensões lidas e contagem por pessoa).
    """
    ileg = sorted(r.image_id for r in rotulos if not infos[r.membro].legivel)
    leg = [infos[r.membro] for r in rotulos if infos[r.membro].legivel]
    grupos = grupos_de_conteudo_identico(df)
    return {
        "n_imagens": int(len(df)),
        "n_pessoas": int(df["subject_id"].nunique()),
        "n_classes": int(df["class_id"].nunique()),
        "imagens_por_classe": imagens_por_classe(df),
        "tamanhos": dict(Counter(f"{i.largura}x{i.altura}" for i in leg).most_common()),
        # ADENDO 5: imagens, pessoas e classes do manifesto por dimensão (na ordem da regra).
        "por_dimensao": contagens_por_dimensao(df, regra),
        "formatos": dict(Counter(i.formato for i in leg).most_common()),
        "canais": {str(k): v for k, v in Counter(i.canais for i in leg).most_common()},
        "profundidades": dict(Counter(str(i.profundidade) for i in leg).most_common()),
        "extensoes": dict(Counter(PurePosixPath(r.rel_path).suffix.lower() for r in rotulos).most_common()),
        "n_ilegiveis": len(ileg),
        "ilegiveis": ileg,
        "n_leitores_diferentes": int(sum(1 for i in leg if i.leitores_iguais is False)),
        "n_grupos_conteudo_identico": len(grupos),
        "n_grupos_que_cruzam_classes": int(sum(1 for g in grupos if g["cruza_classes"])),
        "grupos_conteudo_identico": grupos,
        "n_membros": inv.n_membros,
        "membros_por_motivo": inv.contagem_por_motivo(),
        "bytes_selecionados": inv.bytes_selecionados,
        "regra": regra.como_dict(),
        "regra_da_especificacao": regra.igual_a_especificacao(),
        "adendo_da_regra": regra.adendo,
        "exclusoes": None if exclusoes is None else dict(exclusoes),
    }


def motivo_fora_das_dimensoes(regra: Regra) -> str:
    """ADENDO 2 (U1 corrigida): motivo, no inventário, do BMP excluído por não ter as dimensões da regra.

    ADENDO 5: com mais de uma dimensão aceita, o motivo lista todas (``excluída: não tem 1000×776 nem 960×752``); o
    começo ``excluída: não tem `` não muda."""
    if regra.dimensoes is None:
        raise ErroDados("a regra não tem dimensões")
    return f"excluída: não tem {texto_das_dimensoes(regra.dimensoes, 'nem')}"


def fora_das_dimensoes(regra: Regra, info: InfoImagem) -> bool:
    """Imagem legível cujas largura e altura não são exatamente uma das dimensões da regra (776×1000 também está
    fora). ADENDO 5: a regra pode aceitar mais de uma dimensão (1000×776 e 960×752 na UTIRIS)."""
    return regra.dimensoes is not None and info.legivel and not regra.aceita_dimensao(info.largura, info.altura)


def dimensao_da_sensibilidade(regra: Regra | None) -> tuple[int, int] | None:
    """ADENDO 5 ("como sensibilidade descritiva, as leituras principais do sistema A e do sistema B só nas imagens de
    1000×776"): a primeira dimensão da regra (a da especificação), quando a regra aceita mais de uma; senão ``None`` (a
    sensibilidade não se aplica)."""
    if regra is None or regra.dimensoes is None or len(regra.dimensoes) < 2:
        return None
    return regra.dimensoes[0]


def contagens_por_dimensao(df: pd.DataFrame, regra: Regra | None = None) -> dict[str, dict[str, int]]:
    """ADENDO 5 ("o relatório traz as contagens por dimensão"): imagens, pessoas e classes do manifesto por dimensão
    ``"<largura>x<altura>"``. As dimensões da regra vêm primeiro, na ordem da regra (com zero se nenhuma imagem tiver
    aquela dimensão); as outras, se houver, depois, em ordem decrescente de imagens."""
    out: dict[str, dict[str, int]] = {}
    if df.empty:
        grupos: dict[str, pd.DataFrame] = {}
    else:
        chaves = [chave_da_dimensao((w, h)) for w, h in zip(df["width"], df["height"])]
        grupos = {k: g for k, g in df.assign(_dim=chaves).groupby("_dim", sort=True)}
    ordem = [] if regra is None or regra.dimensoes is None else [chave_da_dimensao(d) for d in regra.dimensoes]
    ordem += sorted((k for k in grupos if k not in ordem), key=lambda k: (-len(grupos[k]), k))
    for k in ordem:
        g = grupos.get(k)
        out[k] = {"n_imagens": 0 if g is None else int(len(g)),
                  "n_pessoas": 0 if g is None else int(g["subject_id"].nunique()),
                  "n_classes": 0 if g is None else int(g["class_id"].nunique())}
    return out


def excluidas_por_dimensao(rotulos: Sequence[Rotulo], infos: Mapping[str, InfoImagem],
                           regra: Regra) -> list[dict[str, Any]]:
    """ADENDO 2 (U1 corrigida): com ``dimensoes_fora = excluir``, a lista dos BMP legíveis que não têm exatamente a
    largura e a altura da regra (lidas com ``cv2.imdecode(bytes, cv2.IMREAD_GRAYSCALE)``), com as dimensões lidas.
    Na regra da especificação (``bloquear``) devolve lista vazia, e a diferença vira divergência de regra em
    :func:`divergencias_das_imagens`. Imagem ilegível não entra aqui: continua divergência de contagem."""
    if regra.dimensoes_fora != EXCLUIR:
        return []
    out = []
    for r in rotulos:
        i = infos[r.membro]
        if fora_das_dimensoes(regra, i):
            out.append({"membro": r.membro, "motivo": motivo_fora_das_dimensoes(regra), "image_id": r.image_id,
                        "pessoa": r.pessoa, "olho": r.olho, "largura": int(i.largura), "altura": int(i.altura),
                        "formato": i.formato, "canais": i.canais, "profundidade": i.profundidade})
    return out


def _contagem_por_pessoa(lista: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    por_pessoa = Counter(str(e["pessoa"]) for e in lista)
    return {"n_imagens": len(lista), "n_pessoas": len(por_pessoa), "por_pessoa": dict(sorted(por_pessoa.items())),
            "imagens": [dict(e) for e in lista]}


def resumo_das_exclusoes(regra: Regra, conflito: Sequence[Mapping[str, Any]],
                         dimensao: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    """ADENDO 2: o que vai para ``manifestos/<chave>_resumo.json`` e para o marcador ``PREPARO_OK`` sobre as imagens
    excluídas: por conflito entre pasta e nome (U2 corrigida) e por dimensão (U1 corrigida), cada uma com a lista, o
    total, o número de pessoas e a contagem por pessoa; na dimensão, também as dimensões lidas com a contagem.
    ``dimensao`` é ``None`` quando a base parou antes da extração (dimensões não lidas)."""
    out: dict[str, Any] = {
        "conflito_pasta_nome": {"regra": regra.conflito_pasta_nome, **_contagem_por_pessoa(conflito)},
    }
    if dimensao is None:
        out["dimensoes_fora"] = {"regra": regra.dimensoes_fora, "lidas": False}
    else:
        bloco = _contagem_por_pessoa(dimensao)
        por_dim = Counter(f"{e['largura']}x{e['altura']}" for e in dimensao)
        # ADENDO 5: dimensoes_da_regra é a lista de pares aceitos ([[1000, 776], [960, 752]] no YAML do bloco).
        out["dimensoes_fora"] = {"regra": regra.dimensoes_fora, "lidas": True,
                                 "dimensoes_da_regra": None if regra.dimensoes is None else [list(x) for x in
                                                                                             regra.dimensoes],
                                 "por_dimensao": dict(sorted(por_dim.items(), key=lambda kv: (-kv[1], kv[0]))), **bloco}
    return out


def divergencias_das_imagens(rotulos: Sequence[Rotulo], infos: Mapping[str, InfoImagem], regra: Regra,
                             esperado: Mapping[str, Any]) -> list[Divergencia]:
    """Divergências que só aparecem depois de ler os bytes: ilegível, formato/canais/profundidade e tamanho
    (contagem); leitores que discordam e BMP da UTIRIS fora de 1000×776 (regra).

    ADENDO 2 (U1 corrigida): com ``dimensoes_fora = excluir``, o BMP fora das dimensões não é divergência e não entra
    nas conferências desta função (leitores, formato, canais, profundidade), que valem para as imagens que ficam no
    manifesto ("as contagens esperadas são comparadas com o manifesto, depois das exclusões"); quem lista esses BMP é
    :func:`excluidas_por_dimensao`. Formato, profundidade e número de canais continuam divergência de contagem."""
    div: list[Divergencia] = []
    ileg = [r.membro for r in rotulos if not infos[r.membro].legivel]
    if ileg:
        div.append(Divergencia(CONTAGEM, "imagens_ilegiveis", "imagem que o OpenCV não decodifica", obtido=len(ileg),
                               esperado=0, exemplos=ileg))
    leg = [(r, infos[r.membro]) for r in rotulos if infos[r.membro].legivel]
    if regra.dimensoes_fora == EXCLUIR:
        leg = [(r, i) for r, i in leg if not fora_das_dimensoes(regra, i)]
    difer = [r.membro for r, i in leg if i.leitores_iguais is False]
    if difer:
        div.append(Divergencia(REGRA, "leitores_discordam", "cv2.imread e cv2.imdecode dão matrizes diferentes",
                               obtido=len(difer), esperado=0, exemplos=difer))
    if regra.dimensoes is not None and regra.dimensoes_fora == BLOQUEAR:
        # ADENDO 5: a regra pode aceitar mais de uma dimensão; fora de todas, é divergência de regra (bloquear).
        fora = [f"{r.membro} ({i.largura}x{i.altura})" for r, i in leg if not regra.aceita_dimensao(i.largura, i.altura)]
        if fora:
            div.append(Divergencia(REGRA, "dimensoes_fora_da_regra",
                                   f"BMP que não tem {texto_das_dimensoes(regra.dimensoes, 'nem')} (regra U1)",
                                   obtido=len(fora), esperado=0, exemplos=fora))
    esp_dims = esperado.get("dimensoes")
    if esp_dims is not None and regra.dimensoes is None:
        # Leitura da seção 4.6: na CUST-Iris o tamanho esperado (480×480, seção 4.5) não é parte da regra C1; uma
        # diferença entra como divergência de contagem ("formato"), e não de regra.
        fora = [f"{r.membro} ({i.largura}x{i.altura})" for r, i in leg if [i.largura, i.altura] != list(esp_dims)]
        if fora:
            div.append(Divergencia(CONTAGEM, "dimensoes", f"imagem que não tem {esp_dims[0]}×{esp_dims[1]}",
                                   obtido=len(fora), esperado=0, exemplos=fora))
    fmt = esperado.get("formato")
    if fmt:
        for campo, valor in (("formato", fmt.get("formato")), ("canais", fmt.get("canais")),
                             ("profundidade", fmt.get("profundidade"))):
            if valor is None:
                continue
            fora = [r.membro for r, i in leg if getattr(i, campo) != valor]
            if fora:
                div.append(Divergencia(CONTAGEM, f"{campo}", f"{campo} diferente do esperado ({valor})",
                                       obtido=len(fora), esperado=0, exemplos=fora))
    return div


def divergencias_de_contagem(df: pd.DataFrame, esperado: Mapping[str, Any]) -> list[Divergencia]:
    """Total de imagens, de pessoas e de classes; imagens por classe fora da faixa; arquivos de conteúdo idêntico."""
    div: list[Divergencia] = []
    for item, obtido in (("imagens", len(df)), ("pessoas", df["subject_id"].nunique()),
                         ("classes", df["class_id"].nunique())):
        esp = esperado.get(item)
        if esp is not None and int(obtido) != int(esp):
            div.append(Divergencia(CONTAGEM, f"n_{item}", f"número de {item} diferente do esperado",
                                   obtido=int(obtido), esperado=int(esp)))
    # ADENDO 5 ("Contagens esperadas ... das quais 612 de 1000×776 e 166 de 960×752"): imagens por dimensão do
    # manifesto contra ``esperado.por_dimensao`` ({"<largura>x<altura>": imagens}); dimensão ausente vale zero.
    esp_dim = esperado.get("por_dimensao")
    if esp_dim is not None:
        obtido = {k: v["n_imagens"] for k, v in contagens_por_dimensao(df).items()}
        chaves = sorted(set(obtido) | {str(k) for k in esp_dim})
        o = {k: int(obtido.get(k, 0)) for k in chaves}
        e = {k: int(dict(esp_dim).get(k, 0)) for k in chaves}
        if o != e:
            div.append(Divergencia(CONTAGEM, "n_imagens_por_dimensao", "número de imagens por dimensão diferente do "
                                   "esperado", obtido={k: v for k, v in o.items() if v or k in esp_dim},
                                   esperado={str(k): int(v) for k, v in dict(esp_dim).items()},
                                   exemplos=[f"{k}: {o[k]} (esperado {e[k]})" for k in chaves if o[k] != e[k]]))
    faixa = esperado.get("imagens_por_classe")
    if faixa is not None:
        n = df.groupby("class_id").size()
        fora = sorted(f"{c} ({int(v)})" for c, v in n.items() if not int(faixa[0]) <= int(v) <= int(faixa[1]))
        if fora:
            div.append(Divergencia(CONTAGEM, "imagens_por_classe", f"classe com imagens fora de {faixa[0]} a {faixa[1]}",
                                   obtido=len(fora), esperado=0, exemplos=fora))
    grupos = grupos_de_conteudo_identico(df)
    if grupos:
        div.append(Divergencia(CONTAGEM, "conteudo_identico", "arquivos de conteúdo idêntico",
                               obtido=len(grupos), esperado=0, exemplos=[", ".join(g["image_ids"]) for g in grupos]))
    return div


def hashes_repetidos(df: pd.DataFrame, outras: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """Seção 4.16: ``content_sha256`` desta base que aparecem nas outras (``{base: [image_id...]}``)."""
    meus = dict(zip(df["content_sha256"].astype(str), df["image_id"].astype(str)))
    out: dict[str, list[str]] = {}
    for nome, shas in outras.items():
        comuns = sorted(meus[s] for s in set(meus) & {str(x) for x in shas})
        if comuns:
            out[nome] = comuns
    return out


# ============================================================================
# Cache do sistema A (seção 4.8) e quadro 4:3 (seção 4.17)
# ============================================================================

def montar_cache(caminhos: Sequence[Path], altura: int = 150, largura: int = 150, preenchimento: int = 255) -> np.ndarray:
    """Matriz uint8 (N, altura, largura) com ``preprocess_uint8`` em cada imagem, na ordem dada (a do manifesto).

    É a mesma função que montou o cache do CASIA; o controle R2 confere que ela reproduz o cache do Interval.
    """
    out = np.empty((len(caminhos), int(altura), int(largura)), dtype=np.uint8)
    for i, c in enumerate(caminhos):
        out[i] = preprocess.preprocess_uint8(Path(c), int(altura), int(largura), int(preenchimento))
    return out


def meta_do_cache(chave: str, imagens: np.ndarray, image_ids: Sequence[str], manifesto_sha256: str,
                  npy_sha256: str, altura: int, largura: int, preenchimento: int) -> dict[str, Any]:
    """Os mesmos campos do ``.json`` do cache do projeto (``irisauth.data.preprocess.build_cache``)."""
    return {
        "format": preprocess.CACHE_FORMAT, "dataset": chave, "n_images": int(imagens.shape[0]), "height": int(altura),
        "width": int(largura), "pad_value": int(preenchimento), "dtype": "uint8", "manifest_sha256": manifesto_sha256,
        "npy_sha256": npy_sha256, "opencv_version": cv2.__version__,
        "canary_rows": preprocess.canary_rows(int(imagens.shape[0])), "image_ids": [str(i) for i in image_ids],
    }


def quadro_4x3(cinza: np.ndarray, preenchimento: int = 255) -> np.ndarray:
    """S1: imagem de largura w e altura h, com w/h < 4/3, no centro de um quadro h × round(4h/3) preenchido."""
    h, w = int(cinza.shape[0]), int(cinza.shape[1])
    if w * 3 >= h * 4:
        raise ErroDados(f"a sensibilidade S1 só se aplica a imagens com w/h < 4/3 (recebida {w}x{h})")
    nova = int(round(4 * h / 3))
    out = np.full((h, nova), int(preenchimento), dtype=np.uint8)
    x = (nova - w) // 2
    out[:, x:x + w] = cinza
    return out


def gravar_png(caminho: Path, cinza: np.ndarray) -> str:
    """Grava PNG de 8 bits sem perda (S1) e devolve o SHA-256 dos bytes. Não sobrescreve."""
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(cinza, dtype=np.uint8))
    if not ok:
        raise ErroDados(f"não foi possível codificar {caminho}")
    dados = buf.tobytes()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(caminho, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(dados)
    return hashlib.sha256(dados).hexdigest()


def remover_pasta_criada(pasta: Path) -> None:
    """Remove uma pasta temporária que esta execução criou (nunca uma pasta de dados existente antes)."""
    if Path(pasta).exists():
        shutil.rmtree(pasta)


def json_texto(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=False, default=str)
