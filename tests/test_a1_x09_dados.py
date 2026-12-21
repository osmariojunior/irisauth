"""Bloco X09: inventário, regras de rótulo, extração segura, manifesto e cache [EXTENSÃO, post hoc].

Especificação: ``docs/registros/extensao_a1_20261120/X09_bases_externas.md``, seções 4.4 a 4.8 e 4.17. Tudo aqui usa
arquivos compactados FABRICADOS em pasta temporária, com nomes no padrão das duas bases (inclusive os padrões que a
lista de membros dos arquivos reais mostrou em 20/11/2026: pasta e arquivo com olho trocado na UTIRIS e a pasta de
máscaras da CUST-Iris). As imagens são matrizes sintéticas geradas pelo teste; nenhuma imagem real é lida.
"""
from __future__ import annotations

import stat
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from irisauth.data import preprocess
from irisauth.experiments.a1 import x09_dados as xd

U = xd.Regra.de_parametros(xd.REGRAS_DA_ESPECIFICACAO[xd.UTIRIS])
C = xd.Regra.de_parametros(xd.REGRAS_DA_ESPECIFICACAO[xd.CUST])


def _png(h: int, w: int, semente: int) -> bytes:
    img = np.random.default_rng(semente).integers(0, 256, size=(h, w), dtype=np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def _bmp(h: int, w: int, semente: int) -> bytes:
    img = np.random.default_rng(semente).integers(0, 256, size=(h, w), dtype=np.uint8)
    return cv2.imencode(".bmp", img)[1].tobytes()


def _zip(caminho: Path, membros: dict[str, bytes], links: tuple[str, ...] = ()) -> Path:
    with zipfile.ZipFile(caminho, "w") as zf:
        for nome, dados in membros.items():
            zf.writestr(nome, dados)
        for nome in links:
            info = zipfile.ZipInfo(nome)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "alvo")
    return caminho


def _membro(nome: str) -> zipfile.ZipInfo:
    return zipfile.ZipInfo(nome)


# ----------------------------------------------------------------------------
# Regras da seção 4.5
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("caminho,esperado", [
    ("Infrared Images/001/Img_001_L_1.bmp", ("001", "L")),
    ("Infrared Images/001_L/IMG_3.bmp", ("001", "L")),           # só a pasta casa
    ("NIR/79R_2.bmp", ("079", "R")),                             # zeros à esquerda até três dígitos
    ("NIR/001_Left_1.bmp", ("001", "L")),
    ("NIR/1234_right.bmp", ("1234", "R")),                       # quatro dígitos ficam como estão
    ("Infrared Images/001/001_L/Img_001_L_1_1.bmp", ("001", "L")),  # estrutura real: pasta e arquivo concordam
    ("Infrared Images/961/961_L/Img_961_L_1_g_1.bmp", ("961", "L")),
    ("Infrared Images/954/954_L/Img_954_L_!_1.bmp", ("954", "L")),
    ("Infrared Images/943/943_R/Imh_943_R_1_1.bmp", ("943", "R")),
])
def test_u2_pessoa_e_olho(caminho, esperado):
    r, _ = xd.rotulo_utiris(xd.partes(caminho), U)
    assert r == esperado


def test_u2_primeiro_componente_e_primeira_ocorrencia():
    # No nome do arquivo vale a primeira ocorrência da esquerda para a direita.
    r, casamentos = xd.rotulo_utiris(xd.partes("x/002_R/Img_002_R_003_L.bmp"), U)
    assert r == ("002", "R") and casamentos[0][0] == "Img_002_R_003_L"
    # Letras coladas ao número não casam (lookbehind e lookahead).
    assert xd.rotulo_utiris(xd.partes("x/A001L/LR.bmp"), U) == (None, [])


def _inventario_de(tmp_path: Path, nomes: list[str], regra: xd.Regra, dados=b"x") -> xd.Inventario:
    z = _zip(tmp_path / "a.zip", {n: dados for n in nomes})
    return xd.inventariar(z, regra, 10 ** 9)


def test_u2_sem_casamento_e_conflito_viram_divergencia_de_regra(tmp_path):
    inv = _inventario_de(tmp_path, ["Infrared Images/sem_numero.bmp",
                                    "Infrared Images/908/908_L/Img_908_R_1_1.bmp",   # pasta e nome discordam
                                    "Infrared Images/908/908_R/Img_908_R_2_1.bmp"], U)
    rot, div, padroes, excl = xd.rotular(inv, U, "utiris_nir")
    itens = {d.item: d for d in div}
    assert set(itens) == {"nome_sem_casamento", "pasta_e_arquivo_divergem"}
    assert all(d.tipo == xd.REGRA for d in div)
    assert itens["pasta_e_arquivo_divergem"].obtido == 1
    assert "908 R" in itens["pasta_e_arquivo_divergem"].exemplos[0] and "908 L" in itens["pasta_e_arquivo_divergem"].exemplos[0]
    assert padroes["nome_do_arquivo"]  # a contagem por padrão de nome vai para o adendo da seção 4.6
    assert excl == []                  # na regra da especificação nada é excluído: o conflito bloqueia


def test_u2_so_arquivo_resolve_o_conflito_quando_a_regra_nova_for_aprovada(tmp_path):
    regra = xd.Regra.de_parametros({**xd.REGRAS_DA_ESPECIFICACAO[xd.UTIRIS], "componentes_do_rotulo": xd.SO_ARQUIVO})
    assert not regra.igual_a_especificacao()
    inv = _inventario_de(tmp_path, ["Infrared Images/908/908_L/Img_908_R_1_1.bmp"], regra)
    rot, div, _, excl = xd.rotular(inv, regra, "utiris_nir")
    assert div == [] and rot[0].olho == "R" and rot[0].image_id == "utiris_nir/908/R/Img_908_R_1_1" and excl == []


@pytest.mark.parametrize("nome,esperado", [("1_1_1", ("001", "1", "1")), ("360_2_4", ("360", "2", "4")),
                                           ("424_1_3", ("424", "1", "3"))])
def test_c2_identidade_olho_imagem(nome, esperado):
    assert xd.rotulo_cust(xd.partes(f"CUST-Iris/CUST-Iris-V1/{nome}.jpg"), C) == esperado


def test_c2_codigo_de_olho_3_e_nome_fora_do_padrao_sao_divergencia_de_regra(tmp_path):
    inv = _inventario_de(tmp_path, ["CUST-Iris/1_3_1.jpg", "CUST-Iris/1-1-1.jpg", "CUST-Iris/2_1_1.jpg"], C)
    rot, div, _, _ = xd.rotular(inv, C, "cust_iris")
    assert {d.item for d in div} == {"codigo_de_olho_invalido", "nome_sem_casamento"}
    assert {r.class_id for r in rot} == {"cust_iris:001:3", "cust_iris:002:1"}


def test_c1_com_a_pasta_de_mascaras_da_cust_real_da_image_id_repetido(tmp_path):
    """A lista de membros da CUST-Iris real tem ``CUST-Iris-V1/`` (JPEG) e ``CUST-Iris-V1-Masks/`` (PNG) com os mesmos
    nomes: a regra C1 como escrita seleciona os dois e o rótulo repete o ``image_id`` (divergência de regra)."""
    nomes = [f"CUST-Iris/CUST-Iris-V1/{p}_{e}_{i}.jpg" for p in (1, 2) for e in (1, 2) for i in (1, 2)]
    nomes += [n.replace("CUST-Iris-V1/", "CUST-Iris-V1-Masks/").replace(".jpg", ".png") for n in nomes]
    inv = _inventario_de(tmp_path, nomes, C)
    assert len(inv.selecionados) == 16
    _, div, _, _ = xd.rotular(inv, C, "cust_iris")
    assert [d.item for d in div] == ["image_id_repetido"] and div[0].obtido == 8
    corrigida = xd.Regra.de_parametros({**xd.REGRAS_DA_ESPECIFICACAO[xd.CUST], "pastas_de_imagem": ["CUST-Iris-V1"]})
    inv2 = xd.inventariar(tmp_path / "a.zip", corrigida, 10 ** 9)
    rot2, div2, _, excl2 = xd.rotular(inv2, corrigida, "cust_iris")
    assert div2 == [] and len(rot2) == 8 and excl2 == []
    assert sum(1 for l in inv2.linhas if l["motivo"] == "fora das pastas da regra") == 8
    # ADENDO 2 (C1 corrigida): é exatamente a regra do adendo, e ela não é a da especificação (passa pela trava).
    assert corrigida.igual_ao_adendo_2() and not corrigida.igual_a_especificacao()
    # ADENDO 5: a C1 que passa a valer é a mesma do adendo 2; as máscaras ficam fora com a regra do adendo 5.
    assert corrigida.igual_ao_adendo_5() and A5C.como_dict() == corrigida.como_dict()
    inv5 = xd.inventariar(tmp_path / "a.zip", A5C, 10 ** 9)
    rot5, div5, _, _ = xd.rotular(inv5, A5C, "cust_iris")
    assert div5 == [] and sorted(r.membro for r in rot5) == sorted(r.membro for r in rot2)
    assert all("/CUST-Iris-V1/" in r.membro and r.membro.endswith(".jpg") for r in rot5)


# ----------------------------------------------------------------------------
# ADENDO 2 da seção 8 do plano: regras corrigidas do X09 (U1, U2 e C1)
# ----------------------------------------------------------------------------

A2U = xd.Regra.de_parametros(xd.REGRAS_DO_ADENDO_2[xd.UTIRIS])
A2C = xd.Regra.de_parametros(xd.REGRAS_DO_ADENDO_2[xd.CUST])
# ADENDO 5: as regras que passam a valer (UTIRIS com 1000×776 e 960×752; CUST-Iris com a C1 do adendo 2).
A5U = xd.Regra.de_parametros(xd.REGRAS_DO_ADENDO_5[xd.UTIRIS])
A5C = xd.Regra.de_parametros(xd.REGRAS_DO_ADENDO_5[xd.CUST])
OK, OUTRA, TRANSPOSTA, FORA = (100, 78), (96, 75), (78, 100), (90, 70)


def membros_utiris_padroes() -> list[tuple[str, str, str, tuple[int, int]]]:
    """Membros FABRICADOS da parte NIR da UTIRIS com cada padrão de nome e cada conflito que o ADENDO 2 trata, como
    ``(pessoa da pasta, olho da pasta, nome do arquivo sem extensão, (largura, altura))``; o caminho é
    ``Infrared Images/<pessoa>/<pessoa>_<olho>/<nome>.bmp``. Nos testes, a dimensão da regra é ``OK`` (100×78), no
    lugar de 1000×776, e ``OUTRA`` faz o papel do grupo de 722.998 bytes (960×752, adendo 3), que sai na regra do
    adendo 2 e fica na do ADENDO 5 (regra fabricada ``[OK, OUTRA]``). ``TRANSPOSTA`` (78×100) e ``FORA`` (90×70, pessoa
    914, fabricada) saem nas duas. As pessoas (901 em diante) e os nomes
    são fabricados; só os formatos de nome imitam os da base."""
    m: list[tuple[str, str, str, tuple[int, int]]] = []
    for e in "LR":
        m += [("901", e, f"Img_901_{e}_{n}_1", OK) for n in range(1, 6)]            # Img_<p>_<o>_<n>_<m>
        m += [("902", e, f"Img_902_{e}_{n}", OK) for n in range(1, 6)]              # Img_<p>_<o>_<n>
        m += [("943", e, f"Imh_943_{e}_{n}_1", OK) for n in range(1, 6)]            # prefixo Imh_
        m += [("966", e, f"Imag_966_{e}_{n}_1", OK) for n in range(1, 6)]           # prefixo Imag_
        m += [("961", e, f"Img_961_{e}_{n}_1", OK) for n in range(1, 6)]            # 961: 5 no padrão comum
        m += [("961", e, f"Img_961_{e}_{n}_g_1", OK) for n in range(1, 6)]          # e 5 com _g_ (10 por classe)
        m += [("912", e, f"Img_912_{e}_{n}_1", OUTRA) for n in range(1, 6)]         # pessoa inteira fora da dimensão
        m += [("913", e, f"Img_913_{e}_{n}_1", TRANSPOSTA) for n in range(1, 5)]    # 776×1000 também sai
        m += [("914", e, f"Img_914_{e}_{n}_1", FORA) for n in range(1, 3)]          # ADENDO 5: outra dimensão sai
    m += [("954", "L", "Img_954_L_!_1", OK)] + [("954", "L", f"Img_954_L_{n}_1", OK) for n in range(2, 6)]
    m += [("954", "R", f"Img_954_R_{n}_1", OK) for n in range(1, 6)]
    m += [("975", "L", "Img_975_L_1_2", OK)] + [("975", "L", f"Img_975_L_{n}_1", OK) for n in range(1, 6)]
    m += [("975", "R", f"Img_975_R_{n}_1", OK) for n in range(1, 6)]
    m += [("922", "L", f"Img_922_L_{n}", OK) for n in (1, 2, 31, 4, 5)]            # _31 no lugar de _3
    m += [("922", "R", f"Img_922_R_{n}", OK) for n in range(1, 6)]
    # Conflitos (U2 corrigida). 908: a pasta 908_L tem um nome com R e nenhum com L_1.
    m += [("908", "L", "Img_908_R_6_1", OK)] + [("908", "L", f"Img_908_L_{n}_1", OK) for n in range(2, 6)]
    m += [("908", "R", f"Img_908_R_{n}_1", OK) for n in range(1, 6)]
    # 910: a pasta 910_L só tem nomes com R e a 910_R só tem nomes com L.
    m += [("910", "L", f"Img_910_R_{n}_1", OK) for n in range(1, 6)]
    m += [("910", "R", f"Img_910_L_{n}_1", OK) for n in range(1, 6)]
    # 936: os nomes _4 e _5 trocados entre 936_L e 936_R, e a pessoa no grupo fora da dimensão (sobram 3 por classe
    # pela U2, que saem depois pela U1).
    for e, o in (("L", "R"), ("R", "L")):
        m += [("936", e, f"Img_936_{e}_{n}_1", OUTRA) for n in (1, 2, 3)]
        m += [("936", e, f"Img_936_{o}_{n}_1", OUTRA) for n in (4, 5)]
    # 990: dois conflitos deixam a classe L com uma imagem só, que continua na base.
    # Nenhum image_id se repete mesmo rotulando pelo nome (regra da especificação).
    m += [("990", "L", "Img_990_L_1_1", OK), ("990", "L", "Img_990_R_2_1", OK), ("990", "L", "Img_990_R_3_1", OK)]
    m += [("990", "R", f"Img_990_R_{n}_1", OK) for n in (1, 4, 5, 6)]
    return m


def caminho_utiris(pessoa: str, olho: str, nome: str) -> str:
    return f"Infrared Images/{pessoa}/{pessoa}_{olho}/{nome}.bmp"


def esperado_dos_padroes(membros, aceitas=(OK,)) -> dict:
    """Cálculo independente do módulo: pessoa e olho pelo nome são o 2º e o 3º campo separados por ``_``. ``aceitas``
    são as dimensões da regra (ADENDO 5: ``(OK, OUTRA)`` faz o papel de 1000×776 e 960×752)."""
    conflito, dimensao, mantidos = [], [], []
    for pessoa, olho, nome, dims in membros:
        campos = nome.split("_")
        caminho = caminho_utiris(pessoa, olho, nome)
        if campos[1] != pessoa or campos[2] != olho:
            conflito.append((caminho, campos[1], campos[2], olho))
        elif dims not in aceitas:
            dimensao.append((caminho, pessoa, olho, dims))
        else:
            mantidos.append((caminho, pessoa, olho, nome))
    return {"conflito": conflito, "dimensao": dimensao, "mantidos": mantidos}


def test_regras_do_adendo_2_mudam_so_os_campos_declarados():
    for tipo, mudados in ((xd.UTIRIS, {"conflito_pasta_nome", "dimensoes_fora"}), (xd.CUST, {"pastas_de_imagem"})):
        esp, a2 = xd.REGRAS_DA_ESPECIFICACAO[tipo], xd.REGRAS_DO_ADENDO_2[tipo]
        assert set(esp) == set(a2) == set(xd.CAMPOS_DA_REGRA)
        assert {k for k in esp if esp[k] != a2[k]} == mudados
    assert xd.REGRAS_DA_ESPECIFICACAO[xd.UTIRIS]["conflito_pasta_nome"] == xd.BLOQUEAR
    assert A2U.conflito_pasta_nome == A2U.dimensoes_fora == xd.EXCLUIR and A2U.dimensoes == ((1000, 776),)
    assert A2C.pastas_de_imagem == ("CUST-Iris-V1",) and A2C.dimensoes is None
    for r in (A2U, A2C):
        assert r.igual_ao_adendo_2() and not r.igual_a_especificacao() and r.adendo is None
    # Campo ausente vale como na especificação; valor fora da lista ou sem efeito é recusado.
    sem_campos = {k: v for k, v in xd.REGRAS_DA_ESPECIFICACAO[xd.UTIRIS].items()
                  if k not in ("conflito_pasta_nome", "dimensoes_fora")}
    assert xd.Regra.de_parametros(sem_campos).igual_a_especificacao()
    for ruim in ({**xd.REGRAS_DO_ADENDO_2[xd.UTIRIS], "dimensoes_fora": "ignorar"},
                 {**xd.REGRAS_DO_ADENDO_2[xd.UTIRIS], "dimensoes": None},
                 {**xd.REGRAS_DO_ADENDO_2[xd.UTIRIS], "componentes_do_rotulo": xd.SO_ARQUIVO},
                 {**xd.REGRAS_DO_ADENDO_2[xd.CUST], "conflito_pasta_nome": xd.EXCLUIR}):
        with pytest.raises(xd.ErroDados):
            xd.Regra.de_parametros(ruim)
    assert U.como_dict()["conflito_pasta_nome"] == xd.BLOQUEAR and A2U.como_dict()["dimensoes_fora"] == xd.EXCLUIR


def test_u2_corrigida_exclui_cada_conflito_e_rotula_cada_padrao_de_nome(tmp_path):
    membros = membros_utiris_padroes()
    esp = esperado_dos_padroes(membros)
    nomes = [caminho_utiris(p, o, n) for p, o, n, _ in membros]
    extras = ["RGB Images/901/IMG_901_L_1.JPG", "Infrared Images/901/Thumbs.db", "Infrared Images/.DS_Store",
              "__MACOSX/Infrared Images/._.DS_Store", "__MACOSX/._Readme.rtf", "Readme.rtf"]
    inv = _inventario_de(tmp_path, nomes + extras, A2U)
    assert len(inv.selecionados) == len(membros)
    rot, div, padroes, excl = xd.rotular(inv, A2U, "utiris_nir")
    # Nenhuma divergência de regra: os conflitos viram exclusões, e todo nome casa com a expressão.
    assert div == []
    assert sorted(e["membro"] for e in excl) == sorted(c[0] for c in esp["conflito"])
    assert {e["pessoa"] for e in excl} == {"908", "910", "936", "990"}
    for e, (caminho, p_nome, o_nome, o_pasta) in zip(sorted(excl, key=lambda e: e["membro"]), sorted(esp["conflito"])):
        assert e["motivo"] == xd.MOTIVO_CONFLITO == "excluída: pessoa ou olho diferente entre pasta e nome"
        assert e["pelo_nome"] == {"pessoa": p_nome, "olho": o_nome} and (e["pessoa"], e["olho"]) == (p_nome, o_nome)
        assert e["pelas_pastas"] == [{"pasta": f"{p_nome}_{o_pasta}", "pessoa": p_nome, "olho": o_pasta}]
    # Os rotulados são todos os outros, com pessoa e olho do nome (iguais aos da pasta), e nenhum image_id se repete.
    assert len(rot) == len(membros) - len(esp["conflito"])
    assert all(r.rel_path.split("/")[2] == f"{r.pessoa}_{r.olho}" for r in rot)
    por_id = {r.image_id: r for r in rot}
    assert len(por_id) == len(rot)
    for iid, classe in (("utiris_nir/943/R/Imh_943_R_1_1", "utiris_nir:943:R"),
                        ("utiris_nir/966/L/Imag_966_L_3_1", "utiris_nir:966:L"),
                        ("utiris_nir/961/L/Img_961_L_2_g_1", "utiris_nir:961:L"),
                        ("utiris_nir/954/L/Img_954_L_!_1", "utiris_nir:954:L"),
                        ("utiris_nir/975/L/Img_975_L_1_2", "utiris_nir:975:L"),
                        ("utiris_nir/922/L/Img_922_L_31", "utiris_nir:922:L"),
                        ("utiris_nir/902/R/Img_902_R_5", "utiris_nir:902:R")):
        assert por_id[iid].class_id == classe
    classes = {}
    for r in rot:
        classes[r.class_id] = classes.get(r.class_id, 0) + 1
    # U3 e os campos do nome: _g_ fica na classe do nome e da pasta (10 imagens), 975_L tem 6, 990_L fica com 1.
    assert classes["utiris_nir:961:L"] == classes["utiris_nir:961:R"] == 10
    assert classes["utiris_nir:975:L"] == 6 and classes["utiris_nir:990:L"] == 1 and classes["utiris_nir:908:L"] == 4
    assert "utiris_nir:910:L" not in classes and "utiris_nir:910:R" not in classes
    assert classes["utiris_nir:936:L"] == classes["utiris_nir:936:R"] == 3
    # Inventário: o motivo do adendo nos membros em conflito; os outros continuam como estavam.
    assert xd.marcar_no_inventario(inv, [e["membro"] for e in excl], xd.MOTIVO_CONFLITO) == len(excl)
    motivos = {l["membro"]: l["motivo"] for l in inv.linhas}
    assert all(motivos[c[0]] == xd.MOTIVO_CONFLITO for c in esp["conflito"])
    assert sum(m == "selecionado" for m in motivos.values()) == len(rot)
    assert motivos["__MACOSX/._Readme.rtf"] == "ignorado: pasta __MACOSX" and motivos["Readme.rtf"] == "não é imagem"
    with pytest.raises(xd.ErroDados, match="não estava selecionado"):
        xd.marcar_no_inventario(inv, ["Readme.rtf"], xd.MOTIVO_CONFLITO)
    with pytest.raises(xd.ErroDados):
        xd.marcar_no_inventario(inv, ["nao/existe.bmp"], xd.MOTIVO_CONFLITO)
    # A mesma lista com a regra da especificação: os mesmos conflitos bloqueiam a base.
    inv_esp = xd.inventariar(tmp_path / "a.zip", U, 10 ** 9)
    _, div_esp, _, excl_esp = xd.rotular(inv_esp, U, "utiris_nir")
    assert [d.item for d in div_esp] == ["pasta_e_arquivo_divergem"] and div_esp[0].obtido == len(esp["conflito"])
    assert excl_esp == []


def test_u2_corrigida_nome_sem_casamento_continua_divergencia_de_regra(tmp_path):
    inv = _inventario_de(tmp_path, ["Infrared Images/sem_numero/IMG.bmp", "Infrared Images/001/001_L/Img_001_R_1.bmp"],
                         A2U)
    rot, div, _, excl = xd.rotular(inv, A2U, "utiris_nir")
    assert [d.item for d in div] == ["nome_sem_casamento"] and div[0].tipo == xd.REGRA
    assert [e["membro"] for e in excl] == ["Infrared Images/001/001_L/Img_001_R_1.bmp"] and rot == []
    # Só a pasta casa: o rótulo vem dela, sem conflito (há um único componente que casa).
    inv2 = xd.inventariar(_zip(tmp_path / "b.zip", {"NIR/001_L/IMG_3.bmp": b"x"}), A2U, 10 ** 9)
    rot2, div2, _, excl2 = xd.rotular(inv2, A2U, "utiris_nir")
    assert div2 == [] and excl2 == [] and rot2[0].class_id == "utiris_nir:001:L"


def _rotulo_de(caminho: str) -> xd.Rotulo:
    p = xd.partes(caminho)
    pessoa, olho = p[1], p[2].split("_")[1]
    nome = p[-1].rsplit(".", 1)[0]
    return xd.Rotulo(caminho, caminho, pessoa, olho, nome, f"utiris_nir/{pessoa}/{olho}/{nome}",
                     f"utiris_nir:{pessoa}:{olho}")


def test_u1_corrigida_exclui_bmp_fora_de_1000x776_e_conta_por_pessoa(tmp_path):
    casos = {"Infrared Images/001/001_L/Img_001_L_1_1.bmp": (1000, 776),
             "Infrared Images/012/012_L/Img_012_L_1_1.bmp": (900, 700),
             "Infrared Images/012/012_R/Img_012_R_1_1.bmp": (900, 700),
             "Infrared Images/013/013_L/Img_013_L_1_1.bmp": (776, 1000)}       # 776×1000 também sai
    infos, rotulos = {}, []
    for j, (cam, (w, h)) in enumerate(casos.items()):
        arq = tmp_path / f"{j}.bmp"
        arq.write_bytes(_bmp(h, w, 10 + j))
        infos[cam] = xd.ler_imagem(arq)
        rotulos.append(_rotulo_de(cam))
    fora = xd.excluidas_por_dimensao(rotulos, infos, A2U)
    assert [e["membro"] for e in fora] == list(casos)[1:]
    assert [(e["largura"], e["altura"]) for e in fora] == [(900, 700), (900, 700), (776, 1000)]
    assert all(e["motivo"] == "excluída: não tem 1000×776" == xd.motivo_fora_das_dimensoes(A2U) for e in fora)
    assert all((e["formato"], e["canais"], e["profundidade"]) == ("bmp", 1, "uint8") for e in fora)
    # Com a regra corrigida, a dimensão não é divergência; o formato continua contagem e vale para as que ficam.
    esperado = {"formato": {"formato": "jpeg"}}
    div = xd.divergencias_das_imagens(rotulos, infos, A2U, esperado)
    assert [(d.tipo, d.item, d.obtido) for d in div] == [(xd.CONTAGEM, "formato", 1)]
    # Na regra da especificação, a mesma lista é divergência de regra e nada é excluído.
    assert xd.excluidas_por_dimensao(rotulos, infos, U) == []
    assert {d.item for d in xd.divergencias_das_imagens(rotulos, infos, U, {})} == {"dimensoes_fora_da_regra"}
    res = xd.resumo_das_exclusoes(A2U, [], fora)
    assert res["dimensoes_fora"]["lidas"] is True and res["dimensoes_fora"]["dimensoes_da_regra"] == [[1000, 776]]
    assert res["dimensoes_fora"]["por_pessoa"] == {"012": 2, "013": 1} and res["dimensoes_fora"]["n_pessoas"] == 2
    assert list(res["dimensoes_fora"]["por_dimensao"].items()) == [("900x700", 2), ("776x1000", 1)]
    assert res["conflito_pasta_nome"] == {"regra": xd.EXCLUIR, "n_imagens": 0, "n_pessoas": 0, "por_pessoa": {},
                                          "imagens": []}
    assert xd.resumo_das_exclusoes(A2U, [], None)["dimensoes_fora"] == {"regra": xd.EXCLUIR, "lidas": False}
    # Imagem ilegível não é excluída pela dimensão: continua divergência de contagem.
    (tmp_path / "x.bmp").write_bytes(b"nao e imagem")
    r_ileg = _rotulo_de("Infrared Images/014/014_L/Img_014_L_1_1.bmp")
    infos_ileg = {r_ileg.membro: xd.ler_imagem(tmp_path / "x.bmp")}
    assert xd.excluidas_por_dimensao([r_ileg], infos_ileg, A2U) == []
    assert [d.item for d in xd.divergencias_das_imagens([r_ileg], infos_ileg, A2U, {})] == ["imagens_ilegiveis"]


def test_apagar_da_extracao_tira_os_excluidos_e_as_pastas_vazias(tmp_path):
    raiz = tmp_path / ".extraido_x"
    for rel in ("I/012/012_L/a.bmp", "I/012/012_R/b.bmp", "I/001/001_L/c.bmp", "I/001/001_L/d.bmp"):
        (raiz / rel).parent.mkdir(parents=True, exist_ok=True)
        (raiz / rel).write_bytes(b"x")
    assert xd.apagar_da_extracao(raiz, ["I/012/012_L/a.bmp", "I/012/012_R/b.bmp", "I/001/001_L/d.bmp"]) == 3
    assert xd.arquivos_extraidos(raiz) == {"I/001/001_L/c.bmp"}
    assert not (raiz / "I/012").exists() and (raiz / "I/001/001_L").is_dir()
    for ruim in ("../fora.bmp", "I/001/001_L/nao_existe.bmp"):
        with pytest.raises(xd.ErroDados):
            xd.apagar_da_extracao(raiz, [ruim])


# ----------------------------------------------------------------------------
# ADENDO 5 da seção 8 do plano (21/11/2026): UTIRIS com 1000×776 e 960×752
# ----------------------------------------------------------------------------

def test_regras_do_adendo_5_mudam_so_a_dimensao_da_utiris():
    a2, a5 = xd.REGRAS_DO_ADENDO_2, xd.REGRAS_DO_ADENDO_5
    assert set(a5[xd.UTIRIS]) == set(a5[xd.CUST]) == set(xd.CAMPOS_DA_REGRA)
    assert {k for k in a2[xd.UTIRIS] if a2[xd.UTIRIS][k] != a5[xd.UTIRIS][k]} == {"dimensoes"}
    assert a5[xd.CUST] == a2[xd.CUST]
    assert A5U.dimensoes == ((1000, 776), (960, 752)) and A5U.conflito_pasta_nome == A5U.dimensoes_fora == xd.EXCLUIR
    assert A5U.igual_ao_adendo_5() and not A5U.igual_ao_adendo_2() and not A5U.igual_a_especificacao()
    assert A5C.igual_ao_adendo_5() and A5C.igual_ao_adendo_2() and not A5C.igual_a_especificacao()
    assert A5U.como_dict()["dimensoes"] == [[1000, 776], [960, 752]]
    # A ordem conta: a primeira dimensão é a da especificação e a da sensibilidade.
    invertida = xd.Regra.de_parametros({**a5[xd.UTIRIS], "dimensoes": [[960, 752], [1000, 776]]})
    assert not invertida.igual_ao_adendo_5()
    assert xd.dimensao_da_sensibilidade(A5U) == (1000, 776) and xd.dimensao_da_sensibilidade(invertida) == (960, 752)
    assert xd.dimensao_da_sensibilidade(A2U) is None and xd.dimensao_da_sensibilidade(A5C) is None
    assert xd.dimensao_da_sensibilidade(None) is None
    # Um par só e uma lista com um par são a mesma regra (forma da especificação e do adendo 2).
    assert xd.Regra.de_parametros({**xd.REGRAS_DA_ESPECIFICACAO[xd.UTIRIS], "dimensoes": [[1000, 776]]}) \
        .igual_a_especificacao()
    assert xd.ler_dimensoes([1000, 776]) == xd.ler_dimensoes([[1000, 776]]) == ((1000, 776),)
    assert xd.ler_dimensoes((1000, 776)) == ((1000, 776),) and xd.ler_dimensoes(None) is None
    for ruim in ([1000], [], "1000x776", [[1000, 776], [1000, 776]], [[1000, -1]], [[1000, 776, 1]], [True, 776],
                 [[1000.0, 776]], [1000, 776, 960], 1000):
        with pytest.raises(xd.ErroDados):
            xd.ler_dimensoes(ruim)
    assert xd.texto_das_dimensoes(A5U.dimensoes) == "1000×776 nem 960×752"
    assert xd.texto_das_dimensoes([(1, 2), (3, 4), (5, 6)], "ou") == "1×2, 3×4 ou 5×6"
    assert xd.motivo_fora_das_dimensoes(A5U) == "excluída: não tem 1000×776 nem 960×752"
    assert xd.motivo_fora_das_dimensoes(A2U) == "excluída: não tem 1000×776"
    assert A5U.aceita_dimensao(960, 752) and A5U.aceita_dimensao(1000, 776) and not A5U.aceita_dimensao(752, 960)
    assert not A2U.aceita_dimensao(960, 752) and A5C.aceita_dimensao(1, 1)


def _bmp_grande(h: int, w: int, semente: int) -> bytes:
    """BMP de 8 bits nas dimensões reais da UTIRIS, com um bloco aleatório repetido (o arquivo compactado fica pequeno)."""
    bloco = np.random.default_rng(semente).integers(0, 256, size=(8, 8), dtype=np.uint8)
    img = np.tile(bloco, (h // 8 + 1, w // 8 + 1))[:h, :w]
    return cv2.imencode(".bmp", np.ascontiguousarray(img))[1].tobytes()


#: ADENDO 5: membros fabricados com as dimensões reais da parte NIR da UTIRIS (1000×776 e 960×752), uma pessoa com uma
#: imagem de outra dimensão (900×700), uma imagem transposta (776×1000) e um conflito entre pasta e nome.
MEMBROS_A5 = [
    ("001", "L", "Img_001_L_1_1", (1000, 776)), ("001", "L", "Img_001_L_2_1", (1000, 776)),
    ("001", "R", "Img_001_R_1_1", (1000, 776)), ("001", "R", "Img_001_R_2_1", (1000, 776)),
    ("002", "L", "Img_002_L_1_1", (960, 752)), ("002", "L", "Img_002_L_2_1", (960, 752)),
    ("002", "R", "Img_002_R_1_1", (960, 752)), ("002", "R", "Img_002_R_2_1", (960, 752)),
    ("003", "L", "Img_003_L_1_1", (900, 700)), ("003", "L", "Img_003_L_2_1", (1000, 776)),
    ("004", "L", "Img_004_R_1_1", (1000, 776)),                                        # conflito pasta × nome
    ("005", "R", "Img_005_R_1_1", (776, 1000)),                                        # transposta: sai
]


def test_adendo_5_zip_fabricado_com_1000x776_960x752_e_outra_dimensao(tmp_path):
    membros = {caminho_utiris(p, o, n): _bmp_grande(dim[1], dim[0], j) for j, (p, o, n, dim) in enumerate(MEMBROS_A5)}
    z = _zip(tmp_path / "u.zip", {**membros, "RGB Images/001/IMG_001_L_1.JPG": b"j", "Infrared Images/001/Thumbs.db": b"t"})
    inv = xd.inventariar(z, A5U, 10 ** 9)
    assert inv.divergencias == [] and len(inv.selecionados) == len(MEMBROS_A5)
    rot, div, _, excl = xd.rotular(inv, A5U, "utiris_nir")
    assert div == [] and [e["membro"] for e in excl] == [caminho_utiris("004", "L", "Img_004_R_1_1")]
    xd.marcar_no_inventario(inv, [e["membro"] for e in excl], xd.MOTIVO_CONFLITO)
    hashes = xd.extrair(z, [i for i in inv.selecionados if i.filename in {r.membro for r in rot}], tmp_path / "x")
    infos = {r.membro: xd.ler_imagem(tmp_path / "x" / r.rel_path) for r in rot}
    assert all(infos[m].sha256 == h for m, h in hashes.items())
    fora = xd.excluidas_por_dimensao(rot, infos, A5U)
    assert sorted((e["membro"], e["largura"], e["altura"]) for e in fora) == sorted([
        (caminho_utiris("003", "L", "Img_003_L_1_1"), 900, 700), (caminho_utiris("005", "R", "Img_005_R_1_1"), 776, 1000)])
    assert all(e["motivo"] == "excluída: não tem 1000×776 nem 960×752" for e in fora)
    mantidos = [r for r in rot if r.membro not in {e["membro"] for e in fora}]
    esperado = {"formato": {"formato": "bmp", "canais": 1, "profundidade": "uint8"},
                "por_dimensao": {"1000x776": 5, "960x752": 4}, "imagens": 9, "pessoas": 3, "classes": 5}
    # As de 960×752 ficam, sem divergência de regra nem de contagem (formato, canais e profundidade conferidos).
    assert xd.divergencias_das_imagens(mantidos, infos, A5U, esperado) == []
    df = xd.montar_manifesto(mantidos, infos, "utiris_nir")
    assert xd.divergencias_de_contagem(df, esperado) == []
    assert xd.contagens_por_dimensao(df, A5U) == {"1000x776": {"n_imagens": 5, "n_pessoas": 2, "n_classes": 3},
                                                  "960x752": {"n_imagens": 4, "n_pessoas": 1, "n_classes": 2}}
    # Contagem por dimensão diferente da esperada é divergência de contagem.
    div_c = xd.divergencias_de_contagem(df, {"por_dimensao": {"1000x776": 612, "960x752": 166}})
    assert [(d.tipo, d.item) for d in div_c] == [(xd.CONTAGEM, "n_imagens_por_dimensao")]
    assert div_c[0].obtido == {"1000x776": 5, "960x752": 4} and div_c[0].esperado == {"1000x776": 612, "960x752": 166}
    exc = xd.resumo_das_exclusoes(A5U, excl, fora)
    assert exc["dimensoes_fora"]["dimensoes_da_regra"] == [[1000, 776], [960, 752]]
    assert exc["dimensoes_fora"]["por_dimensao"] == {"776x1000": 1, "900x700": 1}
    assert exc["dimensoes_fora"]["por_pessoa"] == {"003": 1, "005": 1} and exc["conflito_pasta_nome"]["n_imagens"] == 1
    resumo = xd.resumo_da_base(df, infos, mantidos, inv, A5U, exc)
    assert resumo["por_dimensao"] == xd.contagens_por_dimensao(df, A5U) and resumo["n_imagens"] == 9
    assert resumo["tamanhos"] == {"1000x776": 5, "960x752": 4}
    # A mesma lista com a U1 do adendo 2 (só 1000×776): as de 960×752 também saem.
    fora2 = xd.excluidas_por_dimensao(rot, infos, A2U)
    assert {(e["largura"], e["altura"]) for e in fora2} == {(960, 752), (900, 700), (776, 1000)} and len(fora2) == 6
    # Com a regra da especificação (bloquear), a mesma lista é divergência de regra.
    div_esp = xd.divergencias_das_imagens(rot, infos, U, {})
    assert [d.item for d in div_esp] == ["dimensoes_fora_da_regra"] and div_esp[0].obtido == 6
    bloq5 = xd.Regra.de_parametros({**xd.REGRAS_DO_ADENDO_5[xd.UTIRIS], "dimensoes_fora": xd.BLOQUEAR})
    div_b5 = xd.divergencias_das_imagens(rot, infos, bloq5, {})
    assert [d.item for d in div_b5] == ["dimensoes_fora_da_regra"] and div_b5[0].obtido == 2
    assert "1000×776 nem 960×752" in div_b5[0].detalhe


def test_contagens_por_dimensao_poe_as_da_regra_primeiro():
    df = _df([("u/001/L/a", "u", "001", "L", "u:001:L", "a", 960, 752, "h1"),
              ("u/001/L/b", "u", "001", "L", "u:001:L", "b", 960, 752, "h2"),
              ("u/002/L/a", "u", "002", "L", "u:002:L", "c", 640, 480, "h3")])
    out = xd.contagens_por_dimensao(df, A5U)
    assert list(out) == ["1000x776", "960x752", "640x480"]
    assert out["1000x776"] == {"n_imagens": 0, "n_pessoas": 0, "n_classes": 0}
    assert list(xd.contagens_por_dimensao(df)) == ["960x752", "640x480"]
    assert xd.contagens_por_dimensao(df.iloc[0:0], A5U) == {k: {"n_imagens": 0, "n_pessoas": 0, "n_classes": 0}
                                                            for k in ("1000x776", "960x752")}


# ----------------------------------------------------------------------------
# Inventário: membros inseguros, ignorados, teto e nenhum selecionado (seção 4.4)
# ----------------------------------------------------------------------------

def test_inventario_lista_ignorados_e_nao_seleciona_jpeg_na_utiris(tmp_path):
    z = _zip(tmp_path / "u.zip", {
        "Infrared Images/001/001_L/Img_001_L_1.bmp": b"b",
        "RGB Images/001/IMG_001_L_1.JPG": b"j",
        "__MACOSX/Infrared Images/._x.bmp": b"m",
        "Infrared Images/.DS_Store": b"d",
        "Infrared Images/001/Thumbs.db": b"t",
        "Readme.rtf": b"r",
    })
    inv = xd.inventariar(z, U, 10 ** 9)
    motivos = {l["membro"]: l["motivo"] for l in inv.linhas}
    assert motivos["Infrared Images/001/001_L/Img_001_L_1.bmp"] == "selecionado"
    assert motivos["RGB Images/001/IMG_001_L_1.JPG"] == "fora da regra U1 (extensão .jpg)"
    assert motivos["__MACOSX/Infrared Images/._x.bmp"] == "ignorado: pasta __MACOSX"
    assert motivos["Infrared Images/.DS_Store"] == "ignorado: arquivo que começa por ponto"
    assert motivos["Infrared Images/001/Thumbs.db"] == "ignorado: Thumbs.db"
    assert motivos["Readme.rtf"] == "não é imagem"
    assert inv.divergencias == [] and len(inv.selecionados) == 1
    assert all(len(l["crc32"]) == 8 for l in inv.linhas)


@pytest.mark.parametrize("nome,item", [("../x.bmp", "membro_inseguro"), ("/abs/x.bmp", "membro_inseguro"),
                                       ("a/../../x.bmp", "membro_inseguro"), ("dados/interno.zip", "arquivo_compactado_dentro"),
                                       ("dados/interno.tar.gz", "arquivo_compactado_dentro")])
def test_membro_inseguro_ou_compactado_e_recusado(tmp_path, nome, item):
    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("Infrared Images/001_L/Img_001_L_1.bmp", b"b")
        zf.writestr(zipfile.ZipInfo(nome), b"x")
    inv = xd.inventariar(z, U, 10 ** 9)
    assert item in {d.item for d in inv.divergencias}
    assert all(d.tipo == xd.REGRA for d in inv.divergencias)
    assert nome not in {i.filename for i in inv.selecionados}


def test_vinculo_simbolico_e_recusado(tmp_path):
    z = _zip(tmp_path / "l.zip", {"Infrared Images/001_L/Img_001_L_1.bmp": b"b"},
             links=("Infrared Images/001_L/Img_001_L_2.bmp",))
    inv = xd.inventariar(z, U, 10 ** 9)
    assert [d.item for d in inv.divergencias] == ["membro_inseguro"]
    assert len(inv.selecionados) == 1


def test_nenhum_membro_selecionado_e_teto_de_tamanho(tmp_path):
    z = _zip(tmp_path / "n.zip", {"RGB Images/001/IMG_001_L_1.JPG": b"j"})
    assert [d.item for d in xd.inventariar(z, U, 10 ** 9).divergencias] == ["nenhum_membro_selecionado"]
    z2 = _zip(tmp_path / "t.zip", {"Infrared Images/001_L/Img_001_L_1.bmp": b"0123456789"})
    div = xd.inventariar(z2, U, 9).divergencias
    assert [d.item for d in div] == ["teto_de_tamanho"] and div[0].tipo == xd.REGRA


# ----------------------------------------------------------------------------
# Extração (seção 4.4, item 4)
# ----------------------------------------------------------------------------

def test_extracao_so_dos_selecionados_em_pasta_vazia(tmp_path):
    z = _zip(tmp_path / "e.zip", {"Infrared Images/001_L/Img_001_L_1.bmp": _bmp(8, 10, 1),
                                  "RGB Images/x.JPG": b"j", "codigo.py": b"print('nao')"})
    inv = xd.inventariar(z, U, 10 ** 9)
    destino = tmp_path / "extraido"
    hashes = xd.extrair(z, inv.selecionados, destino)
    arquivos = sorted(str(p.relative_to(destino)) for p in destino.rglob("*") if p.is_file())
    assert arquivos == ["Infrared Images/001_L/Img_001_L_1.bmp"]
    alvo = destino / arquivos[0]
    assert stat.S_IMODE(alvo.stat().st_mode) & 0o111 == 0
    assert hashes["Infrared Images/001_L/Img_001_L_1.bmp"] == xd.ler_imagem(alvo).sha256
    with pytest.raises(xd.ErroDados, match="vazia"):
        xd.extrair(z, inv.selecionados, destino)


def test_extracao_recusa_membro_inseguro_mesmo_se_passado(tmp_path):
    z = tmp_path / "i.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(zipfile.ZipInfo("../fora.bmp"), b"x")
    with zipfile.ZipFile(z) as zf:
        infos = zf.infolist()
    with pytest.raises(xd.ErroDados, match="inseguro"):
        xd.extrair(z, infos, tmp_path / "d")
    assert not (tmp_path / "fora.bmp").exists()


# ----------------------------------------------------------------------------
# Leitores, manifesto e divergências de contagem (seções 4.6 e 4.7)
# ----------------------------------------------------------------------------

def test_leitores_que_discordam_viram_divergencia_de_regra(tmp_path):
    cam = tmp_path / "a.png"
    cam.write_bytes(_png(6, 8, 3))
    assert xd.ler_imagem(cam).leitores_iguais is True
    substituto = lambda p: np.zeros((6, 8), dtype=np.uint8)      # noqa: E731 - leitor trocado pelo teste
    info = xd.ler_imagem(cam, leitor_a=substituto)
    assert info.leitores_iguais is False
    r = xd.Rotulo("m/a.png", "m/a.png", "001", "L", "a", "b/001/L/a", "b:001:L")
    div = xd.divergencias_das_imagens([r], {"m/a.png": info}, C, {})
    assert [(d.tipo, d.item) for d in div] == [(xd.REGRA, "leitores_discordam")]


def test_bmp_fora_de_1000x776_e_regra_e_formato_diferente_e_contagem(tmp_path):
    cam = tmp_path / "a.bmp"
    cam.write_bytes(_bmp(77, 100, 4))
    info = xd.ler_imagem(cam)
    assert (info.largura, info.altura, info.formato, info.canais, info.profundidade) == (100, 77, "bmp", 1, "uint8")
    r = xd.Rotulo("a.bmp", "a.bmp", "001", "L", "a", "u/001/L/a", "u:001:L")
    div = xd.divergencias_das_imagens([r], {"a.bmp": info}, U, {"formato": {"formato": "jpeg", "canais": 1}})
    assert {(d.tipo, d.item) for d in div} == {(xd.REGRA, "dimensoes_fora_da_regra"), (xd.CONTAGEM, "formato")}


def test_imagem_ilegivel_e_divergencia_de_contagem_e_fica_fora_do_manifesto(tmp_path):
    (tmp_path / "x.png").write_bytes(b"nao e imagem")
    info = xd.ler_imagem(tmp_path / "x.png")
    assert not info.legivel
    r = xd.Rotulo("x.png", "x.png", "001", "1", "x", "c/001/1/x", "c:001:1")
    assert [(d.tipo, d.item) for d in xd.divergencias_das_imagens([r], {"x.png": info}, C, {})] == \
        [(xd.CONTAGEM, "imagens_ilegiveis")]
    assert xd.montar_manifesto([r], {"x.png": info}, "c").empty


def _df(linhas):
    return pd.DataFrame(linhas, columns=["image_id", "dataset", "subject_id", "eye", "class_id", "rel_path", "width",
                                         "height", "content_sha256"])


def test_contagens_imagens_por_classe_e_conteudo_identico():
    df = _df([("c/001/1/a", "c", "001", "1", "c:001:1", "a", 4, 4, "h1"),
              ("c/001/1/b", "c", "001", "1", "c:001:1", "b", 4, 4, "h1"),
              ("c/002/1/a", "c", "002", "1", "c:002:1", "c", 4, 4, "h1"),
              ("c/002/2/a", "c", "002", "2", "c:002:2", "d", 4, 4, "h2")])
    div = xd.divergencias_de_contagem(df, {"imagens": 4, "pessoas": 3, "classes": 3, "imagens_por_classe": [2, 2]})
    assert {(d.tipo, d.item) for d in div} == {(xd.CONTAGEM, "n_pessoas"), (xd.CONTAGEM, "imagens_por_classe"),
                                              (xd.CONTAGEM, "conteudo_identico")}
    grupos = xd.grupos_de_conteudo_identico(df)
    assert grupos == [{"content_sha256": "h1", "image_ids": ["c/001/1/a", "c/001/1/b", "c/002/1/a"],
                       "cruza_classes": True, "cruza_pessoas": True}]
    assert xd.hashes_repetidos(df, {"thousand": {"h2"}, "lamp": {"zz"}}) == {"thousand": ["c/002/2/a"]}


def test_manifesto_le_colunas_de_texto_como_texto(tmp_path):
    df = _df([("c/001/1/a", "c", "001", "1", "c:001:1", "a.jpg", 4, 4, "h")])
    df.to_csv(tmp_path / "m.csv", index=False)
    lido = xd.ler_manifesto(tmp_path / "m.csv")
    assert lido["subject_id"].iloc[0] == "001" and lido["eye"].iloc[0] == "1"


# ----------------------------------------------------------------------------
# Cache do sistema A (seção 4.8) e quadro 4:3 (seção 4.17)
# ----------------------------------------------------------------------------

def test_cache_de_1000x776_e_480x480_igual_a_preprocess_uint8(tmp_path):
    u, c = tmp_path / "u.bmp", tmp_path / "c.png"
    u.write_bytes(_bmp(776, 1000, 5))
    c.write_bytes(_png(480, 480, 6))
    cache = xd.montar_cache([u, c], 150, 150, 255)
    assert cache.dtype == np.uint8 and cache.shape == (2, 150, 150)
    assert np.array_equal(cache[0], preprocess.preprocess_uint8(u, 150, 150, 255))
    assert np.array_equal(cache[1], preprocess.preprocess_uint8(c, 150, 150, 255))
    # UTIRIS: 150×116 nas linhas 17 a 132; o resto do quadro é 255.
    linhas_brancas = np.all(cache[0] == 255, axis=1)
    assert linhas_brancas[:17].all() and linhas_brancas[133:].all()
    assert not linhas_brancas[17] and not linhas_brancas[132]
    assert int(150 / (1000 / 776)) == 116 and (150 - 116) // 2 == 17
    # CUST-Iris: 150×150, sem faixa.
    assert not np.all(cache[1] == 255, axis=1).any()


def test_quadro_4x3_da_sensibilidade_s1(tmp_path):
    img = np.random.default_rng(7).integers(0, 255, size=(48, 48), dtype=np.uint8)
    q = xd.quadro_4x3(img)
    assert q.shape == (48, 64) and np.array_equal(q[:, 8:56], img)
    assert np.all(q[:, :8] == 255) and np.all(q[:, 56:] == 255)
    assert xd.quadro_4x3(np.zeros((480, 480), np.uint8)).shape == (480, 640)
    sha = xd.gravar_png(tmp_path / "q.png", q)
    assert np.array_equal(cv2.imread(str(tmp_path / "q.png"), cv2.IMREAD_GRAYSCALE), q) and len(sha) == 64
    with pytest.raises(xd.ErroDados):
        xd.quadro_4x3(np.zeros((30, 40), np.uint8))
    # A recebe 640×480 → 150×112 nas linhas 19 a 130, como no treino.
    a = preprocess.resize_keep_aspect(xd.quadro_4x3(np.zeros((480, 480), np.uint8)), 150, 150, 255)
    brancas = np.all(a == 255, axis=1)
    assert brancas[:19].all() and brancas[131:].all() and not brancas[19:131].any()


def test_regras_da_especificacao_e_comparacao():
    assert U.igual_a_especificacao() and C.igual_a_especificacao()
    assert U.dimensoes == ((1000, 776),) and C.codigos_de_olho == ("1", "2")
    outra = xd.Regra.de_parametros({**xd.REGRAS_DA_ESPECIFICACAO[xd.CUST], "extensoes": list(reversed(C.extensoes))})
    assert outra.igual_a_especificacao()
    assert not xd.Regra.de_parametros({**xd.REGRAS_DA_ESPECIFICACAO[xd.UTIRIS], "dimensoes": None}).igual_a_especificacao()
