"""Diagramas em SVG da interface (sem Streamlit e sem dependências).

Os SVG são exibidos com ``st.image`` (como imagem), porque o ``st.html`` do Streamlit
remove elementos SVG ao higienizar o HTML.

``flow_svg`` reproduz a Figura 1 do roteiro ("Fluxo do MVP: template cancelável fora
da cadeia; hash, status e trilha de auditoria na cadeia"), com os mesmos blocos e
ligações, e acrescenta sob cada operação da cadeia o nome real da função do contrato
``IrisRegistry``. ``score_svg`` desenha a similaridade de uma verificação frente ao limiar.
"""
from __future__ import annotations

from html import escape

__all__ = ["FLOW_CAPTION", "FLOW_ALT", "flow_svg", "score_svg"]

#: Texto alternativo do fluxo (acessibilidade).
FLOW_ALT = (
    "Fluxo do MVP. Fora da cadeia: imagem de íris, CNN, BioHashing com o token do usuário, repositório "
    "cifrado, comparação por distância de Hamming e decisão. Na cadeia: registrar (hash do template, "
    "identificador e estado), revogar ou reemitir (troca de token) e registrar verificação (evento de auditoria)."
)

FLOW_CAPTION = (
    "Figura 1 do roteiro. Fluxo do MVP: template cancelável fora da cadeia; hash, status e "
    "trilha de auditoria na cadeia."
)

_FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
_INK = "#1f2933"
_MUTED = "#55606e"
_OFF = "#2f5d8a"       # fora da cadeia (azul)
_OFF_BG = "#eef1f6"
_ON = "#b4691f"        # na cadeia (laranja)
_ON_BG = "#fdf3e7"
#: Atributos comuns das pontas de seta.
_MARKER = 'viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"'


def _text(x: float, y: float, content: str, size: int = 19, weight: str = "normal", fill: str = _MUTED,
          family: str = _FONT, anchor: str = "middle") -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}">{escape(content)}</text>'
    )


def _box(x: float, y: float, w: float, h: float, stroke: str, title: list[str], lines: list[str],
         code: str | None = None) -> str:
    """Caixa com título em negrito, linhas de descrição e, opcionalmente, um nome de função."""
    cx = x + w / 2
    # Altura ocupada pelo texto: títulos a 28 px, descrições a 25 px, código a 26 px.
    text_h = 28 * len(title) + 25 * len(lines) + (26 if code else 0) + (10 if lines else 0)
    cursor = y + (h - text_h) / 2 + 22
    parts = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="13" fill="#ffffff" stroke="{stroke}" stroke-width="3"/>'
    ]
    for row in title:
        parts.append(_text(cx, cursor, row, size=22, weight="700", fill=_INK))
        cursor += 28
    if lines:
        cursor += 10
    for row in lines:
        parts.append(_text(cx, cursor, row, size=19))
        cursor += 25
    if code:
        parts.append(_text(cx, cursor + 2, code, size=16, fill=stroke, family=_MONO))
    return "".join(parts)


def flow_svg() -> str:
    """SVG do fluxo do MVP (fora da cadeia x na cadeia), como na Figura 1 do roteiro."""
    solid = f'stroke="{_INK}" stroke-width="3" fill="none" marker-end="url(#seta)"'
    dashed = f'stroke="{_ON}" stroke-width="3" fill="none" stroke-dasharray="11 7" marker-end="url(#seta-cadeia)"'
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1750 822" width="1750" height="822" role="img" '
        'aria-label="Fluxo do MVP: fora da cadeia, imagem de íris, CNN, BioHashing, repositório cifrado, '
        'comparação e decisão; na cadeia, registrar, revogar ou reemitir e registrar verificação.">',
        "<title>Fluxo do MVP: fora da cadeia e na cadeia</title>",
        "<defs>"
        f'<marker id="seta" {_MARKER}><path d="M0,0 L10,5 L0,10 z" fill="{_INK}"/></marker>'
        f'<marker id="seta-cadeia" {_MARKER}><path d="M0,0 L10,5 L0,10 z" fill="{_ON}"/></marker>'
        "</defs>",
        # ---- painel fora da cadeia
        f'<rect x="30" y="30" width="1690" height="415" rx="18" fill="{_OFF_BG}"/>',
        _text(52, 70, "FORA DA CADEIA (off-chain)", size=24, weight="700", fill=_OFF, anchor="start"),
        _box(65, 115, 255, 160, _OFF, ["Imagem de íris"], ["NIR, sem", "segmentação"]),
        _box(388, 115, 290, 160, _OFF, ["CNN (E1)"], ["embedding via", "cabeça ArcFace"]),
        _box(746, 115, 307, 160, _OFF, ["BioHashing"], ["token do usuário →", "template cancelável"]),
        _box(1121, 115, 265, 160, _OFF, ["Comparação"], ["distância de", "Hamming"]),
        _box(1454, 115, 230, 160, _OFF, ["Decisão"], ["aceita /", "rejeita"]),
        _box(840, 310, 213, 118, _OFF, ["Repositório", "cifrado"], []),
        f'<path d="M320,195 L386,195" {solid}/>',
        f'<path d="M678,195 L744,195" {solid}/>',
        f'<path d="M1053,195 L1119,195" {solid}/>',
        f'<path d="M1386,195 L1452,195" {solid}/>',
        f'<path d="M947,275 L947,308" {solid}/>',
        f'<path d="M1053,369 L1254,369 L1254,277" {solid}/>',
        # ---- painel na cadeia
        f'<rect x="30" y="478" width="1690" height="315" rx="18" fill="{_ON_BG}"/>',
        _text(52, 515, "NA CADEIA (on-chain): contrato inteligente em rede EVM local", size=24, weight="700",
              fill=_ON, anchor="start"),
        _box(124, 563, 444, 187, _ON, ["registrar()"], ["hash do template,", "ID do usuário, status ativo"],
             code="registerTemplate"),
        _box(652, 563, 444, 187, _ON, ["revogar() / reemitir()"], ["troca de token →", "novo template"],
             code="revokeTemplate / reissueTemplate"),
        _box(1181, 563, 444, 187, _ON, ["registrarVerificação()"], ["evento de autenticação", "(trilha de auditoria)"],
             code="logVerification"),
        # ---- ligações fora da cadeia -> cadeia (tracejadas)
        f'<path d="M789,275 L789,454 L346,454 L346,561" {dashed}/>',
        _text(575, 441, "hash", size=19, fill=_ON),
        f'<path d="M1569,275 L1569,454 L1403,454 L1403,561" {dashed}/>',
        _text(1488, 441, "evento", size=19, fill=_ON),
        "</svg>",
    ]
    return "".join(parts)


def score_svg(score: float | None, threshold: float, accepted: bool) -> str:
    """Barra de similaridade (0 a 1) com a marca do limiar de operação.

    Args:
        score: similaridade de Hamming entre o template e o BioHash da amostra (``None`` se a
            comparação não foi feita, por exemplo com o template revogado).
        threshold: limiar de operação (aceitar se ``escore >= limiar``).
        accepted: decisão final (define a cor da barra).
    """
    width, left, right, top, height = 640, 20, 620, 34, 18
    span = right - left

    def position(value: float) -> float:
        return left + span * min(max(float(value), 0.0), 1.0)

    color = "#1b7f5a" if accepted else "#b3261e"
    comma = lambda v: f"{float(v):.4f}".replace(".", ",")  # noqa: E731
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 92" width="{width}" height="92" role="img" '
        f'aria-label="Similaridade {comma(score) if score is not None else "não calculada"}; limiar {comma(threshold)}.">',
        f'<rect x="{left}" y="{top}" width="{span}" height="{height}" rx="9" fill="#e4e8ee"/>',
    ]
    if score is not None:
        fill_w = max(position(score) - left, 2.0)
        parts.append(f'<rect x="{left}" y="{top}" width="{fill_w:.1f}" height="{height}" rx="9" fill="{color}"/>')
    tx = position(threshold)
    parts.append(f'<path d="M{tx:.1f},{top - 8} L{tx:.1f},{top + height + 8}" stroke="{_INK}" stroke-width="3"/>')
    # O rótulo do limiar fica acima da barra; o do escore, abaixo. Ambos presos às bordas do desenho.
    anchor_t = "end" if tx > width * 0.75 else ("start" if tx < width * 0.25 else "middle")
    parts.append(_text(tx, top - 14, f"limiar {comma(threshold)}", size=15, weight="600", fill=_INK, anchor=anchor_t))
    if score is not None:
        sx = position(score)
        anchor_s = "end" if sx > width * 0.75 else ("start" if sx < width * 0.25 else "middle")
        parts.append(_text(sx, top + height + 26, f"similaridade {comma(score)}", size=15, weight="600", fill=color,
                           anchor=anchor_s))
    else:
        parts.append(
            _text(left, top + height + 26, "comparação não realizada", size=15, fill=_MUTED, anchor="start")
        )
    parts.append("</svg>")
    return "".join(parts)
