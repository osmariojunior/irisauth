"""Serviço de autenticação por íris do MVP (experimento E2), de ponta a ponta.

Fluxo (Figura 1 do roteiro): imagem -> CNN (embedding) -> BioHashing com o token do
usuário -> template cancelável. Fora da cadeia fica o template protegido e cifrado
(AES-256-GCM, ``irisauth.protection.store``); na cadeia ficam apenas o compromisso
``keccak256(salt || template)``, o estado (ativo/revogado), a versão e a trilha de
auditoria (contrato ``IrisRegistry``).

Operações de :class:`IrisAuthService`:

``enroll(id, imagem, holder=None)``
    Sorteia o token do usuário (devolvido SOMENTE a quem chamou; o serviço não o
    guarda), calcula embedding -> BioHash -> compromisso com salt, cifra e grava o
    template fora da cadeia e registra o compromisso na cadeia. ``holder`` (opcional) é a
    conta do TITULAR do registro, que também pode revogá-lo; sem ele o registro fica sem
    titular (endereço zero) e só a proprietária e as operadoras revogam.
``verify(id, imagem, token)``
    Lê o estado na cadeia; decifra o template e confere que ele ainda corresponde ao
    compromisso registrado (integridade); recalcula o BioHash da amostra com o token
    apresentado; compara por similaridade de Hamming com o limiar de operação; registra
    a tentativa na cadeia. A decisão final (``accepted``) é a do CONTRATO: ele só aceita
    se a comparação casou E o template está ativo E o hash é o vigente.
``revoke(id, sender=None)``
    Revoga na cadeia e apaga o template fora da cadeia. ``sender`` permite que a revogação
    seja enviada pela conta do titular (o evento ``Revoked`` registra ``by_holder``).
``reissue(id, imagem)``
    Novo token, novo template e reemissão na cadeia (a partir de ativo ou revogado).
``audit(id)``
    Trilha de auditoria decodificada (eventos do contrato para o usuário).

Cada operação devolve um resultado com os tempos por etapa (pré-processamento,
embedding, BioHash, cifragem/repositório, cadeia) e os dados da transação (hash, gás,
bloco).

O identificador recebido deve ser um PSEUDÔNIMO sorteado (``generate_user_id``); nunca
nome, CPF ou e-mail. O serviço nunca grava imagem, embedding, token nem o identificador
em claro: usa apenas ``user_id_hash(id)``.

Qualquer modelo pode ser plugado: basta um objeto com ``preprocess(imagem, rgb=False)``
(uint8 ``(H, W)``) e ``embed_preprocessed(uint8 (N, H, W))`` (float ``(N, D)``), como o
``IrisEmbedder`` de ``irisauth.models.embedder``. O limiar de operação vem da calibração
em dados de validação (``irisauth.mvp.thresholds``), nunca de um valor fixo no código.

O modelo padrão é o do fold ``e2.mvp.fold`` (fold 0). Ao montar o serviço a partir do fold,
o modelo é conferido contra a configuração, a partição e os pares atuais
(``irisauth.models.train.assert_model_matches_partition``); divergência gera um AVISO
(``partition_warning``, também em ``describe()``), não um erro: o MVP é demonstração. A
calibração do limiar, quando precisa ser feita, recusa um modelo divergente.

Exemplo:
    service = IrisAuthService.from_config(cfg, fold=0, client=client)
    cadastro = service.enroll(generate_user_id(), "olho.jpg")     # cadastro.token fica com o usuário
    resultado = service.verify(uid, "outra_captura.jpg", cadastro.token)
    resultado.accepted, resultado.score, resultado.timings["total_ms"], resultado.chain["gas_used"]
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from irisauth.protection import biohash as bh
from irisauth.protection.commitment import template_commitment, to_hex, user_id_hash, verify_commitment
from irisauth.protection.crypto import TemplateDecryptionError
from irisauth.protection.store import TemplateStore

__all__ = [
    "STAGES",
    "REASONS",
    "MvpError",
    "AlreadyEnrolledError",
    "NotEnrolledError",
    "NotActiveError",
    "EnrollResult",
    "VerifyResult",
    "RevokeResult",
    "AuditResult",
    "IrisAuthService",
]

log = logging.getLogger(__name__)

#: Etapas cronometradas em toda operação (chaves ``<etapa>_ms`` em ``timings``).
STAGES = ("preprocess", "embedding", "biohash", "store", "chain_read", "chain_tx")

#: Motivos possíveis de uma verificação (``VerifyResult.reason``) e sua descrição.
REASONS = {
    "accepted": "aceita: a amostra corresponde ao template vigente e ativo",
    "biometric_mismatch": "rejeitada: a amostra (com o token apresentado) não corresponde ao template",
    "revoked": "rejeitada: o template do usuário está revogado",
    "not_registered": "rejeitada: usuário sem registro na cadeia",
    "template_missing": "rejeitada: não há template fora da cadeia para a versão vigente",
    "integrity_failed": "rejeitada: o template armazenado não confere com o compromisso da cadeia",
    "model_mismatch": "rejeitada: o template foi emitido com outro modelo ou outro número de bits",
    "invalid_sample": "rejeitada: não foi possível extrair um embedding válido da amostra",
    "rejected_by_contract": "rejeitada pelo contrato: o estado mudou entre a leitura e o registro",
}


class MvpError(RuntimeError):
    """Erro de uso ou de estado do MVP."""


class AlreadyEnrolledError(MvpError):
    """O usuário já tem registro na cadeia (use ``reissue`` para trocar o template)."""


class NotEnrolledError(MvpError):
    """O usuário não tem registro na cadeia."""


class NotActiveError(MvpError):
    """A operação exige um template ativo (o do usuário está revogado)."""


# ---------------------------------------------------------------------------- resultados
def _chain_dict(tx) -> dict:
    """Campos da transação que entram nos resultados (variáveis de custo do E2)."""
    return {
        "operation": tx.operation,
        "tx_hash": tx.tx_hash,
        "block_number": tx.block_number,
        "gas_used": tx.gas_used,
        "latency_ms": tx.latency_ms,
        "submit_ms": tx.submit_ms,
        "sender": tx.sender,
    }


@dataclass
class EnrollResult:
    """Resultado de ``enroll`` e de ``reissue``.

    Attributes:
        operation: ``"enroll"`` ou ``"reissue"``.
        user_id_hash: identificador de 32 bytes do usuário na cadeia (``0x`` + hex).
        token: token do usuário (32 bytes). Só existe neste objeto: entregue ao usuário.
        version: versão do template na cadeia (1 no cadastro, +1 a cada reemissão).
        previous_version: versão substituída (``None`` no cadastro).
        template_hash: compromisso registrado na cadeia (``0x`` + hex).
        n_bits, template_bytes: tamanho do template protegido.
        model_id: identificador do modelo que gerou o embedding.
        holder: conta do titular gravada no registro (endereço com checksum; ``None`` = sem
            titular). Na reemissão o titular não muda e vem do registro na cadeia.
        timings: tempos por etapa em ms (``preprocess_ms`` ... ``chain_ms``, ``total_ms``).
        chain: dados da transação (``tx_hash``, ``gas_used``, ``block_number``, ``latency_ms``...).
    """

    operation: str
    user_id_hash: str
    token: bytes = field(repr=False)
    version: int = 0
    previous_version: int | None = None
    template_hash: str = ""
    n_bits: int = 0
    template_bytes: int = 0
    model_id: str = ""
    holder: str | None = None
    timings: dict = field(default_factory=dict)
    chain: dict | None = None

    @property
    def ok(self) -> bool:
        """Indica que o template foi registrado na cadeia."""
        return self.chain is not None

    def to_dict(self, include_token: bool = False) -> dict:
        """Dicionário serializável; o token só entra com ``include_token=True``."""
        data = {k: v for k, v in self.__dict__.items() if k != "token"}
        if include_token:
            data["token"] = self.token.hex()
        return data


@dataclass
class VerifyResult:
    """Resultado de ``verify``.

    Attributes:
        accepted: decisão FINAL, calculada pelo contrato (falsa se nada foi registrado).
        matched: resultado da comparação biométrica fora da cadeia (``escore >= limiar``).
        score: similaridade de Hamming entre o template e o BioHash da amostra (``None`` se
            a comparação não foi feita).
        threshold: limiar de operação usado.
        reason: código do motivo (chaves de ``REASONS``).
        status: estado do usuário na cadeia ANTES do registro (``None``, ``Active``, ``Revoked``).
        version: versão vigente na cadeia.
        integrity_ok: o template decifrado confere com o compromisso da cadeia (``None`` se
            não havia template para conferir).
        template_hash: hash enviado ao contrato junto com a decisão.
        logged: indica se a tentativa foi registrada na cadeia.
    """

    operation: str
    user_id_hash: str
    accepted: bool
    matched: bool
    score: float | None
    threshold: float
    reason: str
    status: str
    version: int
    integrity_ok: bool | None
    template_hash: str | None
    logged: bool
    timings: dict = field(default_factory=dict)
    chain: dict | None = None

    @property
    def message(self) -> str:
        """Descrição do motivo em português."""
        return REASONS.get(self.reason, self.reason)

    def to_dict(self) -> dict:
        data = dict(self.__dict__)
        data["message"] = self.message
        return data


@dataclass
class RevokeResult:
    """Resultado de ``revoke``: versão revogada e quantos templates saíram do repositório.

    ``by_holder`` vem do evento ``Revoked``: verdadeiro se a revogação foi enviada pela conta
    do titular do registro (``None`` se o evento não foi encontrado no recibo).
    """

    operation: str
    user_id_hash: str
    version: int
    template_hash: str
    deleted_templates: int
    by_holder: bool | None = None
    timings: dict = field(default_factory=dict)
    chain: dict | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class AuditResult:
    """Resultado de ``audit``: registro atual e eventos do usuário em ordem cronológica."""

    operation: str
    user_id_hash: str
    record: dict
    events: list[dict]
    stored_versions: list[int]
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class _Clock:
    """Acumula o tempo de cada etapa de uma operação."""

    def __init__(self) -> None:
        self.ms = {name: 0.0 for name in STAGES}
        self._start = time.perf_counter()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] += (time.perf_counter() - started) * 1000.0

    def finish(self) -> dict:
        total = (time.perf_counter() - self._start) * 1000.0
        timings = {f"{name}_ms": value for name, value in self.ms.items()}
        timings["chain_ms"] = self.ms["chain_read"] + self.ms["chain_tx"]
        timings["total_ms"] = total
        timings["other_ms"] = max(total - sum(self.ms.values()), 0.0)
        return timings


class _MetadataOnlyEmbedder:
    """Substituto do extrator para operações sem imagem (``revoke``, ``audit``).

    Lê apenas ``model_meta.json`` (dimensão e hash do modelo), sem carregar o TensorFlow.
    """

    def __init__(self, model_dir: str | os.PathLike) -> None:
        import json

        path = Path(model_dir) / "model_meta.json"
        if not path.is_file():
            raise FileNotFoundError(f"metadados do modelo não encontrados: {path}")
        self.meta = json.loads(path.read_text(encoding="utf-8"))
        self.embedding_dim = int(self.meta["embedding_dim"])
        self.model_dir = Path(model_dir)

    def preprocess(self, image, rgb: bool = False):
        raise MvpError("este serviço foi montado sem o modelo (load_model=False): não processa imagens")

    def embed_preprocessed(self, images):
        raise MvpError("este serviço foi montado sem o modelo (load_model=False): não processa imagens")


def _holder_or_none(value: Any) -> str | None:
    """Titular de um registro: endereço (texto) ou ``None`` quando é o endereço zero / ausente.

    Aceita um ``Record`` do cliente (campo ``holder``; clientes antigos não o têm) ou o próprio
    endereço.
    """
    holder = getattr(value, "holder", value)
    if holder is None:
        return None
    text = str(holder)
    try:
        return None if int(text, 16) == 0 else text
    except ValueError:
        return text


def _partition_warning(cfg, fold: int) -> str | None:
    """Confere o modelo do fold contra a configuração, a partição e os pares atuais (F1, carregadores).

    Devolve ``None`` se confere, ou o texto do AVISO (também registrado no log) se o modelo foi
    treinado com outra configuração/partição ou se a conferência não pôde ser feita. No MVP a
    divergência não impede a demonstração; no experimento E2 e na calibração ela é erro.
    """
    from irisauth.models.train import assert_model_matches_partition

    try:
        assert_model_matches_partition(cfg, fold)
    except (RuntimeError, ValueError, OSError) as exc:
        message = (
            f"o modelo do fold {fold} não pôde ser conferido contra a configuração e a partição atuais: {exc}. "
            "O MVP continua (demonstração), mas números medidos com este modelo não valem como resultado."
        )
        log.warning("%s", message)
        return message
    return None


# ---------------------------------------------------------------------------- serviço
class IrisAuthService:
    """Serviço de cadastro, verificação, revogação e reemissão do MVP.

    Args:
        embedder: extrator de embeddings (ver o docstring do módulo).
        store: repositório de templates cifrados (``TemplateStore`` aberto COM chave).
        client: ``irisauth.chain.IrisRegistryClient`` já apontado para um contrato implantado.
        threshold: limiar de operação do escore protegido (aceitar se ``escore >= limiar``),
            obtido de ``irisauth.mvp.thresholds.operating_threshold``.
        n_bits: número de bits do template (``e2.biohash_bits``; <= dimensão do embedding).
        model_id: identificador do modelo, gravado junto do template e conferido na verificação.
        threshold_info: proveniência do limiar (ponto de operação, cenário, taxas de validação).
        sender: conta operadora que envia as transações (padrão: a primeira do cliente).
    """

    def __init__(
        self,
        embedder,
        store: TemplateStore,
        client,
        threshold: float,
        n_bits: int,
        model_id: str = "modelo-desconhecido",
        threshold_info: dict | None = None,
        sender: str | None = None,
    ) -> None:
        threshold = float(threshold)
        # O escore fica em [0, 1]; um limiar calibrado pode ficar um ulp acima de 1 quando nenhum
        # ponto de operação atinge o alvo de FMR (nesse caso nada é aceito), por isso só se exige
        # que seja finito e não negativo.
        if not np.isfinite(threshold) or threshold < 0.0:
            raise ValueError(f"limiar inválido para o escore protegido (esperado finito e >= 0): {threshold}")
        if store.cipher is None:
            raise ValueError("o repositório de templates precisa ser aberto com a chave de cifragem")
        dim = int(getattr(embedder, "embedding_dim"))
        if not 1 <= int(n_bits) <= dim:
            raise ValueError(f"n_bits={n_bits} deve estar entre 1 e a dimensão do embedding ({dim})")
        self.embedder = embedder
        self.store = store
        self.client = client
        self.threshold = threshold
        self.n_bits = int(n_bits)
        self.model_id = str(model_id)
        self.threshold_info = dict(threshold_info or {})
        self.sender = sender
        #: Aviso da conferência do modelo contra a partição (``None`` = conferido ou não se aplica).
        self.partition_warning: str | None = None

    # ------------------------------------------------------------------ construção
    @classmethod
    def from_config(
        cls,
        cfg,
        fold: int | None = None,
        *,
        model_dir: str | os.PathLike | None = None,
        client=None,
        store: TemplateStore | None = None,
        embedder=None,
        operating_point: str | None = None,
        threshold: float | None = None,
        n_bits: int | None = None,
        calibrate_if_missing: bool = True,
        device: str | None = None,
        load_model: bool = True,
        check_partition: bool = True,
    ) -> "IrisAuthService":
        """Monta o serviço a partir do perfil.

        Args:
            cfg: configuração carregada.
            fold: índice do fold cujo modelo será usado (padrão: ``e2.mvp.fold``, isto é, o
                fold 0). Não é a semente do fold.
            model_dir: diretório de um modelo treinado qualquer (substitui ``fold``); precisa
                de ``model.keras`` e ``model_meta.json``. Sem calibração própria, informe ``threshold``.
            client: cliente do contrato já implantado (padrão: ``IrisRegistryClient.from_config``).
            store: repositório de templates (padrão: o do perfil, com a chave do perfil).
            embedder: extrator já carregado (evita recarregar o modelo).
            operating_point: ponto de operação do limiar (padrão: ``e2.mvp.operating_point``).
            threshold: limiar explícito (dispensa a calibração; para modelos provisórios).
            n_bits: tamanho do template (padrão: ``e2.biohash_bits``).
            calibrate_if_missing: calibra o limiar nos dados de validação se ainda não existir.
            device: dispositivo do TensorFlow (``auto``, ``cpu`` ou ``gpu``) ao carregar o modelo.
            load_model: ``False`` monta o serviço sem carregar a rede (só lê ``model_meta.json``);
                serve para ``revoke`` e ``audit``, que não processam imagem.
            check_partition: confere o modelo do fold contra a configuração, a partição e os
                pares atuais e, se divergirem, registra um AVISO (``partition_warning``). Só se
                aplica quando o modelo vem do fold (sem ``model_dir``). O experimento E2, que já
                fez a conferência com falha dura, passa ``False``.
        """
        from irisauth.mvp import thresholds as thr
        from irisauth.mvp.settings import e2_settings, mvp_fold

        settings = e2_settings(cfg)
        n_bits = int(n_bits if n_bits is not None else settings["biohash_bits"])
        point = str(operating_point or settings["mvp"]["operating_point"])
        scenario = str(settings["mvp"]["threshold_scenario"])

        partition_warning = None
        if model_dir is None:
            from irisauth.data import layout

            fold = layout.check_fold(cfg, fold) if fold is not None else mvp_fold(cfg)
            model_dir = layout.e1_dir(cfg, fold)
            if check_partition:
                partition_warning = _partition_warning(cfg, fold)
        else:
            fold = None  # modelo avulso: sem fold, sem calibração automática
        model_dir = Path(model_dir)

        if embedder is None and not load_model:
            embedder = _MetadataOnlyEmbedder(model_dir)
        elif embedder is None:
            from irisauth.config import configure_tensorflow
            from irisauth.models.embedder import load_embedder

            configure_tensorflow(cfg, device=device)
            embedder = load_embedder(model_dir, batch_size=1, warm_up=True)
        model_sha = str(getattr(embedder, "meta", {}).get("model_sha256", "") or "")
        model_id = f"A:{model_sha[:16]}" if model_sha else f"A:{model_dir.name}"

        if threshold is None:
            if calibrate_if_missing and fold is not None and not thr.thresholds_path(model_dir).is_file():
                thr.calibrate(cfg, fold)
            threshold, info = thr.operating_threshold(
                model_dir, n_bits, operating_point=point, scenario=scenario, model_sha256=model_sha or None
            )
        else:
            info = {"threshold": float(threshold), "operating_point": "explícito", "scenario": None,
                    "n_bits": n_bits, "source": "argumento threshold"}

        if client is None:
            from irisauth.chain import IrisRegistryClient

            client = IrisRegistryClient.from_config(cfg)
        if store is None:
            store = TemplateStore.from_config(cfg)
        service = cls(embedder, store, client, threshold, n_bits, model_id=model_id, threshold_info=info)
        service.partition_warning = partition_warning
        return service

    # ------------------------------------------------------------------ etapas comuns
    @staticmethod
    def _uid(pseudonymous_id: str) -> bytes:
        return user_id_hash(pseudonymous_id)

    @staticmethod
    def _onchain_hash(record) -> bytes:
        return bytes.fromhex(record.template_hash[2:])

    def _embed(self, image, clock: _Clock, rgb: bool = False) -> np.ndarray:
        """Imagem (caminho ou array) -> embedding, cronometrando pré-processamento e inferência."""
        with clock.stage("preprocess"):
            prepared = self.embedder.preprocess(image, rgb=rgb)
        with clock.stage("embedding"):
            embedding = np.asarray(self.embedder.embed_preprocessed(prepared[None, ...]))[0]
        return embedding

    def _new_template(self, image, clock: _Clock, rgb: bool) -> tuple[bytes, bytes, bytes, bytes]:
        """Gera token, template, salt e compromisso para um cadastro ou reemissão."""
        from irisauth.protection.commitment import generate_salt

        embedding = self._embed(image, clock, rgb)
        with clock.stage("biohash"):
            token = bh.generate_token()
            template = bh.biohash_bytes(embedding, token, self.n_bits)
            salt = generate_salt()
            commitment = template_commitment(template, salt)
        return token, template, salt, commitment

    # ------------------------------------------------------------------ cadastro
    def _chain_write(self, operation: str, uid: bytes, version: int, send):
        """Envia uma transação que acompanha um template recém-gravado no repositório.

        Se o CONTRATO recusar (``ContractRevert``), nada mudou na cadeia e o template novo sai
        do repositório. Em qualquer outra falha (tempo limite do recibo, conexão perdida,
        interrupção) a transação pode ter sido minerada mesmo assim: apagar o template deixaria
        na cadeia um compromisso sem template. Ele é MANTIDO e a falha é registrada; um novo
        ``enroll`` limpa a sobra se a cadeia não tiver o registro, e um novo ``reissue``
        sobrescreve a mesma versão.
        """
        from irisauth.chain.client import ContractRevert

        try:
            return send()
        except ContractRevert:
            self.store.delete(uid, version)  # recusada pelo contrato: nada na cadeia
            raise
        except BaseException as exc:
            log.warning(
                "%s do usuário %s: resultado incerto na cadeia (%s: %s); o template da versão %d foi mantido "
                "no repositório. Confira o registro (status/audit) antes de repetir.",
                operation, to_hex(uid)[:14], type(exc).__name__, exc, version,
            )
            raise

    def enroll(self, pseudonymous_id: str, image, rgb: bool = False, holder: str | None = None) -> EnrollResult:
        """Cadastra o usuário: template protegido fora da cadeia e compromisso na cadeia.

        Args:
            pseudonymous_id: identificador pseudônimo do usuário (texto sorteado).
            image: caminho da imagem ou array (tons de cinza ``HxW`` ou BGR ``HxWx3``).
            rgb: ``True`` se o array vier em RGB (PIL/Streamlit).
            holder: conta do titular do registro (pode revogá-lo); ``None`` = sem titular
                (endereço zero), como no experimento E2.

        Returns:
            :class:`EnrollResult`; ``token`` deve ser entregue ao usuário e descartado.

        Raises:
            AlreadyEnrolledError: o usuário já tem registro na cadeia.
        """
        clock = _Clock()
        uid = self._uid(pseudonymous_id)
        with clock.stage("chain_read"):
            record = self.client.get_record(uid)
        if record.exists:
            raise AlreadyEnrolledError(
                f"o usuário {to_hex(uid)[:14]}... já está registrado (estado {record.status}, "
                f"versão {record.version}); use reissue para trocar o template"
            )
        token, template, salt, commitment = self._new_template(image, clock, rgb)
        version = 1
        with clock.stage("store"):
            stale = self.store.delete(uid)  # sobras de uma cadeia anterior (o nó local não persiste)
            if stale:
                log.warning("removidos %d template(s) órfão(s) do usuário %s", stale, to_hex(uid)[:14])
            self.store.put(uid, version, template, salt=salt, n_bits=self.n_bits, model_id=self.model_id)

        def send():
            with clock.stage("chain_tx"):
                if holder is None:
                    return self.client.register(uid, commitment, sender=self.sender)
                return self.client.register(uid, commitment, sender=self.sender, holder=holder)

        tx = self._chain_write("enroll", uid, version, send)
        registered = [e for e in tx.events if e.get("event") == "Registered"]
        recorded_holder = _holder_or_none(registered[0].get("holder") if registered else holder)
        return EnrollResult(
            operation="enroll",
            user_id_hash=to_hex(uid),
            token=token,
            version=version,
            previous_version=None,
            template_hash=to_hex(commitment),
            n_bits=self.n_bits,
            template_bytes=len(template),
            model_id=self.model_id,
            holder=recorded_holder,
            timings=clock.finish(),
            chain=_chain_dict(tx),
        )

    # ------------------------------------------------------------------ verificação
    def verify(self, pseudonymous_id: str, image, token: bytes, rgb: bool = False) -> VerifyResult:
        """Verifica a identidade alegada e registra a tentativa na cadeia.

        Args:
            pseudonymous_id: identificador pseudônimo alegado.
            image: amostra apresentada (caminho ou array).
            token: token do usuário (32 bytes), apresentado por ele; não é armazenado.
            rgb: ``True`` se o array vier em RGB.

        Returns:
            :class:`VerifyResult`. Usuário sem registro não gera transação.
        """
        if not isinstance(token, (bytes, bytearray)) or len(token) != bh.TOKEN_BYTES:
            raise ValueError(f"o token deve ter {bh.TOKEN_BYTES} bytes (o valor entregue no cadastro)")
        clock = _Clock()
        uid = self._uid(pseudonymous_id)
        with clock.stage("chain_read"):
            record = self.client.get_record(uid)
        if not record.exists:
            return VerifyResult(
                operation="verify", user_id_hash=to_hex(uid), accepted=False, matched=False, score=None,
                threshold=self.threshold, reason="not_registered", status=record.status, version=0,
                integrity_ok=None, template_hash=None, logged=False, timings=clock.finish(), chain=None,
            )

        onchain_hash = self._onchain_hash(record)
        presented_hash = onchain_hash
        matched = False
        score: float | None = None
        integrity_ok: bool | None = None
        reason = "revoked" if not record.active else "template_missing"

        with clock.stage("store"):
            stored = self.store.get(uid, record.version)
            template = None
            if stored is not None:
                try:
                    template = self.store.decrypt(stored)
                except TemplateDecryptionError:
                    integrity_ok = False
                    reason = "integrity_failed"
                else:
                    # O hash enviado ao contrato é o do template REALMENTE usado: se o registro
                    # fora da cadeia foi trocado, o próprio contrato recusa (hash != vigente).
                    presented_hash = template_commitment(template, stored.salt)
                    integrity_ok = verify_commitment(template, stored.salt, onchain_hash)
                    if not integrity_ok:
                        reason = "integrity_failed"

        if template is not None and integrity_ok:
            if stored.n_bits != self.n_bits or stored.model_id != self.model_id:
                reason = "model_mismatch"
            else:
                embedding = self._embed(image, clock, rgb)
                with clock.stage("biohash"):
                    try:
                        probe = bh.biohash_bytes(embedding, bytes(token), self.n_bits)
                    except ValueError:
                        probe = None
                    if probe is None:
                        reason = "invalid_sample"
                    else:
                        score = bh.template_similarity(template, probe, self.n_bits)
                        matched = bool(score >= self.threshold)
                        reason = "accepted" if matched else "biometric_mismatch"

        with clock.stage("chain_tx"):
            tx = self.client.log_verification(uid, presented_hash, matched, sender=self.sender)
        accepted = bool(tx.accepted)
        if not accepted and reason == "accepted":
            reason = "revoked" if not record.active else "rejected_by_contract"
        elif not accepted and not record.active:
            reason = "revoked"
        return VerifyResult(
            operation="verify",
            user_id_hash=to_hex(uid),
            accepted=accepted,
            matched=matched,
            score=score,
            threshold=self.threshold,
            reason=reason,
            status=record.status,
            version=record.version,
            integrity_ok=integrity_ok,
            template_hash=to_hex(presented_hash),
            logged=True,
            timings=clock.finish(),
            chain=_chain_dict(tx),
        )

    # ------------------------------------------------------------------ revogação
    def revoke(self, pseudonymous_id: str, keep_template: bool = False, sender: str | None = None) -> RevokeResult:
        """Revoga o template vigente na cadeia e apaga o template fora da cadeia.

        Args:
            pseudonymous_id: identificador pseudônimo do usuário.
            keep_template: mantém o registro cifrado no repositório (apenas para testes que
                simulam uma réplica desatualizada; o padrão é apagar).
            sender: conta que envia a revogação (padrão: a operadora do serviço). Pode ser a
                conta do titular do registro; outra conta é recusada pelo contrato.

        Raises:
            NotEnrolledError: usuário sem registro.
            NotActiveError: o template já está revogado.
        """
        clock = _Clock()
        uid = self._uid(pseudonymous_id)
        with clock.stage("chain_read"):
            record = self.client.get_record(uid)
        if not record.exists:
            raise NotEnrolledError(f"o usuário {to_hex(uid)[:14]}... não tem registro na cadeia")
        if not record.active:
            raise NotActiveError(f"o template do usuário {to_hex(uid)[:14]}... já está revogado")
        with clock.stage("chain_tx"):
            tx = self.client.revoke(uid, sender=sender or self.sender)
        revoked = [e for e in tx.events if e.get("event") == "Revoked"]
        by_holder = bool(revoked[0]["by_holder"]) if revoked and "by_holder" in revoked[0] else None
        deleted = 0
        if not keep_template:
            with clock.stage("store"):
                deleted = self.store.delete(uid)
        return RevokeResult(
            operation="revoke",
            user_id_hash=to_hex(uid),
            version=record.version,
            template_hash=record.template_hash,
            deleted_templates=deleted,
            by_holder=by_holder,
            timings=clock.finish(),
            chain=_chain_dict(tx),
        )

    # ------------------------------------------------------------------ reemissão
    def reissue(self, pseudonymous_id: str, image, rgb: bool = False) -> EnrollResult:
        """Emite um novo template com um NOVO token (a partir de ativo ou revogado).

        O template antigo deixa de corresponder: o token muda, a projeção muda e o hash
        vigente na cadeia passa a ser o novo. Os registros antigos saem do repositório.

        Raises:
            NotEnrolledError: usuário sem registro (use ``enroll``).
        """
        clock = _Clock()
        uid = self._uid(pseudonymous_id)
        with clock.stage("chain_read"):
            record = self.client.get_record(uid)
        if not record.exists:
            raise NotEnrolledError(
                f"o usuário {to_hex(uid)[:14]}... não tem registro na cadeia; use enroll"
            )
        token, template, salt, commitment = self._new_template(image, clock, rgb)
        version = record.version + 1
        with clock.stage("store"):
            self.store.put(uid, version, template, salt=salt, n_bits=self.n_bits,
                           model_id=self.model_id, overwrite=True)

        def send():
            with clock.stage("chain_tx"):
                return self.client.reissue(uid, commitment, sender=self.sender)

        tx = self._chain_write("reissue", uid, version, send)
        issued = [e for e in tx.events if e.get("event") == "Reissued"]
        if issued and int(issued[0]["version"]) != version:
            # Outra reemissão concorrente mudou a versão: sem este ajuste o template ficaria
            # gravado sob uma versão que a cadeia não conhece.
            self.store.delete(uid, version)
            raise MvpError(
                f"a cadeia emitiu a versão {issued[0]['version']}, diferente da esperada ({version}); "
                "repita a reemissão"
            )
        with clock.stage("store"):
            for old in self.store.versions(uid):
                if old != version:
                    self.store.delete(uid, old)
        return EnrollResult(
            operation="reissue",
            user_id_hash=to_hex(uid),
            token=token,
            version=version,
            previous_version=record.version,
            template_hash=to_hex(commitment),
            n_bits=self.n_bits,
            template_bytes=len(template),
            model_id=self.model_id,
            holder=_holder_or_none(record),
            timings=clock.finish(),
            chain=_chain_dict(tx),
        )

    # ------------------------------------------------------------------ auditoria
    def audit(self, pseudonymous_id: str) -> AuditResult:
        """Trilha de auditoria do usuário: registro atual e eventos em ordem cronológica."""
        clock = _Clock()
        uid = self._uid(pseudonymous_id)
        with clock.stage("chain_read"):
            record = self.client.get_record(uid)
            events = self.client.events(uid)
        with clock.stage("store"):
            versions = self.store.versions(uid)
        return AuditResult(
            operation="audit",
            user_id_hash=to_hex(uid),
            record=record.to_dict(),
            events=events,
            stored_versions=versions,
            timings=clock.finish(),
        )

    def describe(self) -> dict[str, Any]:
        """Resumo da configuração em uso (para gravar junto aos resultados).

        Não expõe a URL completa do nó (só ``esquema://host:porta``, sem caminho nem consulta,
        onde um provedor poria a chave de acesso) nem caminhos absolutos (do repositório só o
        nome do arquivo).
        """
        from irisauth.chain.networks import redact_url

        meta = getattr(self.embedder, "meta", {}) or {}
        rpc_url = getattr(self.client, "rpc_url", None)
        info = dict(self.threshold_info)
        if info.get("source") and Path(str(info["source"])).is_absolute():
            info["source"] = Path(str(info["source"])).name
        return {
            "n_bits": self.n_bits,
            "template_bytes": bh.template_nbytes(self.n_bits),
            "algorithm": bh.ALGORITHM_ID,
            "threshold": self.threshold,
            "threshold_info": info,
            "model_id": self.model_id,
            "model_sha256": meta.get("model_sha256"),
            "embedding_dim": int(getattr(self.embedder, "embedding_dim")),
            "partition_warning": self.partition_warning,
            "contract": getattr(self.client, "address", None),
            "rpc_endpoint": redact_url(rpc_url) if rpc_url else None,
            "sender": self.sender or getattr(self.client, "operator", None),
            "store": Path(str(self.store.path)).name,
            "key_id": self.store.cipher.key_id if self.store.cipher is not None else None,
        }
