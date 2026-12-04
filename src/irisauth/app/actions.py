"""Operações disparadas pela interface: cadastro, verificação, revogação e reemissão.

Cada função chama o serviço do MVP (``irisauth.mvp.service``), atualiza o estado da
sessão (usuários, carteira, registro de medições) e devolve um :class:`Outcome`. Erros
previsíveis (usuário já cadastrado, nó fora do ar, token malformado, imagem inválida)
viram uma mensagem em português em ``Outcome.error``; nenhuma exceção chega à tela.

Tratamento de segredos:

* o token de um cadastro ou de uma reemissão sai daqui em ``Outcome.token_hex`` para ser
  mostrado UMA única vez; ele não é gravado no registro de operações nem no resultado
  guardado para reexibição;
* ele só permanece na sessão se a opção da carteira foi marcada (``keep_token``);
* embeddings e templates em claro nunca saem do serviço.

O módulo não importa o Streamlit: recebe o ``st.session_state`` como um dicionário.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, MutableMapping

import numpy as np

from irisauth.app import session
from irisauth.app.backend import Backend, BackendError

__all__ = [
    "PickedImage",
    "Outcome",
    "parse_token",
    "decode_upload",
    "enroll",
    "verify",
    "revoke",
    "reissue",
    "claim_match",
    "image_from_path",
]

log = logging.getLogger(__name__)

TOKEN_HEX_DIGITS = 64


@dataclass(frozen=True)
class PickedImage:
    """Imagem escolhida na interface.

    Attributes:
        origin: ``"dataset"`` (navegador de imagens) ou ``"upload"`` (arquivo enviado).
        payload: o que vai para o serviço: caminho do arquivo (``dataset``) ou matriz em tons
            de cinza ``uint8`` (``upload``; o arquivo enviado nunca é gravado em disco).
        label: descrição curta para a tela.
        source: no caso ``dataset``, ``{dataset, subject, eye, image_id, rel_path, partition}``.
    """

    origin: str
    payload: Any
    label: str
    source: dict | None = None


@dataclass
class Outcome:
    """Resultado de uma ação da interface.

    Attributes:
        ok: a operação foi concluída (uma verificação REJEITADA também é ``ok``).
        kind: ``enroll``, ``verify``, ``revoke``, ``reissue`` ou ``stale_hash``.
        pid: identificador pseudônimo do usuário.
        data: resultado do serviço como dicionário, SEM token.
        token_hex: token recém-emitido (só em ``enroll``/``reissue``), para exibição única.
        in_wallet: o token foi guardado na carteira da sessão.
        error: mensagem de erro em português quando ``ok`` é falso.
        row: linha acrescentada ao registro de medições da sessão.
    """

    ok: bool
    kind: str
    pid: str | None = None
    data: dict | None = None
    token_hex: str | None = None
    in_wallet: bool = False
    error: str | None = None
    row: dict | None = None


# ---------------------------------------------------------------------------- entradas
def parse_token(text: str) -> bytes:
    """Converte o token digitado (64 dígitos hexadecimais, com ou sem ``0x``) em 32 bytes.

    Raises:
        ValueError: texto vazio, não hexadecimal ou de tamanho errado.
    """
    value = "".join(str(text or "").split())
    if value.lower().startswith("0x"):
        value = value[2:]
    if not value:
        raise ValueError("Informe o token do usuário (o valor entregue no cadastro).")
    if len(value) != TOKEN_HEX_DIGITS:
        raise ValueError(
            f"Token inválido: esperados {TOKEN_HEX_DIGITS} dígitos hexadecimais (32 bytes); foram lidos {len(value)}."
        )
    try:
        return bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError("Token inválido: use apenas dígitos hexadecimais (0-9, a-f).") from exc


def decode_upload(data: bytes) -> np.ndarray:
    """Decodifica, em memória, um arquivo de imagem enviado: matriz ``uint8`` em tons de cinza.

    Raises:
        ValueError: o conteúdo não é uma imagem legível ou é pequena demais.
    """
    import cv2

    if not data:
        raise ValueError("O arquivo enviado está vazio.")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2:
        raise ValueError("O arquivo enviado não é uma imagem legível (use JPEG, PNG, BMP ou TIFF).")
    if min(image.shape) < 32:
        raise ValueError(f"Imagem pequena demais ({image.shape[1]}×{image.shape[0]} pixels).")
    return np.ascontiguousarray(image, dtype=np.uint8)


def _clean_pid(pid: str | None) -> str:
    return str(pid or "").strip()


def _failure(kind: str, pid: str | None, exc: BaseException) -> Outcome:
    """Converte uma exceção em mensagem para a tela (o traceback vai só para o log)."""
    from irisauth.chain.client import ChainError
    from irisauth.mvp.service import MvpError

    expected = (BackendError, MvpError, ChainError, ValueError, FileNotFoundError, LookupError)
    if isinstance(exc, expected):
        message = str(exc)
    else:
        log.exception("falha inesperada em %s", kind)
        message = f"Falha inesperada ({type(exc).__name__}): {exc}"
    return Outcome(ok=False, kind=kind, pid=pid, error=message[:1].upper() + message[1:])


# ---------------------------------------------------------------------------- ações
def enroll(
    backend: Backend, state: MutableMapping[str, Any], pid: str | None, image: PickedImage,
    keep_token: bool = False, operating_point: str | None = None,
) -> Outcome:
    """Cadastra um usuário (sorteia o pseudônimo se ``pid`` vier vazio)."""
    from irisauth.protection.commitment import generate_user_id

    pid = _clean_pid(pid) or generate_user_id()
    try:
        result = backend.service(operating_point).enroll(pid, image.payload)
    except Exception as exc:  # noqa: BLE001 - toda falha vira mensagem na tela
        return _failure("enroll", pid, exc)
    return _issued(state, "enroll", pid, result, image, keep_token)


def reissue(
    backend: Backend, state: MutableMapping[str, Any], pid: str | None, image: PickedImage,
    keep_token: bool = False, operating_point: str | None = None,
) -> Outcome:
    """Emite um novo template com um NOVO token para um usuário já registrado."""
    pid = _clean_pid(pid)
    if not pid:
        return Outcome(ok=False, kind="reissue", error="Informe o identificador do usuário.")
    try:
        result = backend.service(operating_point).reissue(pid, image.payload)
    except Exception as exc:  # noqa: BLE001
        return _failure("reissue", pid, exc)
    return _issued(state, "reissue", pid, result, image, keep_token)


def _issued(state, kind: str, pid: str, result, image: PickedImage, keep_token: bool) -> Outcome:
    """Pós-processamento comum a cadastro e reemissão (o token só segue em ``token_hex``)."""
    data = result.to_dict()  # sem token
    session.remember_user(state, pid, result.user_id_hash, source=image.source, version=result.version)
    if keep_token:
        session.wallet_put(state, pid, result.version, result.token)
    row = session.record_operation(state, kind, pid, data, note=image.label)
    return Outcome(ok=True, kind=kind, pid=pid, data=data, token_hex=result.token.hex(),
                   in_wallet=bool(keep_token), row=row)


def verify(
    backend: Backend, state: MutableMapping[str, Any], pid: str | None, image: PickedImage, token: bytes,
    note: str = "", operating_point: str | None = None,
) -> Outcome:
    """Verifica uma amostra contra o template do usuário e registra a tentativa na cadeia."""
    pid = _clean_pid(pid)
    if not pid:
        return Outcome(ok=False, kind="verify", error="Informe o identificador do usuário.")
    try:
        point = backend.operating_point(operating_point)
        result = backend.service(point.name).verify(pid, image.payload, token)
    except Exception as exc:  # noqa: BLE001
        return _failure("verify", pid, exc)
    data = result.to_dict()
    # Proveniência do limiar usado, para a tela explicar a decisão.
    data.update(operating_point=point.name, val_fmr=point.fmr, val_fnmr=point.fnmr)
    row = session.record_operation(state, "verify", pid, data, note="; ".join(p for p in (image.label, note) if p))
    return Outcome(ok=True, kind="verify", pid=pid, data=data, row=row)


def revoke(backend: Backend, state: MutableMapping[str, Any], pid: str | None) -> Outcome:
    """Revoga o template vigente na cadeia e apaga o template fora da cadeia."""
    pid = _clean_pid(pid)
    if not pid:
        return Outcome(ok=False, kind="revoke", error="Informe o identificador do usuário.")
    try:
        result = backend.service(need_model=False).revoke(pid)
    except Exception as exc:  # noqa: BLE001
        return _failure("revoke", pid, exc)
    data = result.to_dict()
    row = session.record_operation(state, "revoke", pid, data)
    return Outcome(ok=True, kind="revoke", pid=pid, data=data, row=row)


def claim_match(backend: Backend, state: MutableMapping[str, Any], pid: str | None, template_hash: str) -> Outcome:
    """Apresenta ao contrato um hash (antigo) afirmando ``matched = true``; quem decide é o contrato."""
    pid = _clean_pid(pid)
    if not pid:
        return Outcome(ok=False, kind="stale_hash", error="Informe o identificador do usuário.")
    try:
        data = backend.claim_match(pid, template_hash)
    except Exception as exc:  # noqa: BLE001
        return _failure("stale_hash", pid, exc)
    row = session.record_operation(state, "stale_hash", pid, data, note="operador afirma matched = true")
    return Outcome(ok=True, kind="stale_hash", pid=pid, data=data, row=row)


def image_from_path(path: str | Path, label: str, source: dict | None = None) -> PickedImage:
    """``PickedImage`` de um arquivo do navegador de imagens (o serviço lê o arquivo)."""
    return PickedImage(origin="dataset", payload=Path(path), label=label, source=source)
