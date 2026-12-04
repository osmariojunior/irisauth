"""Camada de apoio da aplicação: tudo o que a interface precisa, sem depender do Streamlit.

Um :class:`Backend` é criado uma vez por processo (a interface o guarda em
``st.cache_resource``) e reúne, para o perfil ativo:

* os metadados do modelo treinado do fold ``app.fold`` (padrão 0), a conferência do modelo
  contra a configuração, a partição e os pares de validação atuais (AVISO, não erro: é uma
  demonstração) e os limiares protegidos calibrados na validação;
* a rede neural, carregada sob demanda na primeira operação que processa imagem;
* o nó EVM local e o contrato ``IrisRegistry`` (estado, conexão, partida e reinício);
* o repositório de templates cifrados DA DEMONSTRAÇÃO (``<artifacts>/app``), separado do
  repositório do experimento E2;
* o :class:`irisauth.mvp.service.IrisAuthService` montado com essas peças;
* o navegador de imagens (manifestos e partições) e o resumo da trilha de auditoria.

A aplicação não reimplementa nenhuma regra do MVP: cadastro, verificação, revogação e
reemissão são sempre as do serviço. O estado da cadeia vive só na memória do nó; quando o
nó é reiniciado, os templates fora da cadeia que ficaram sem registro são apagados
(``reconcile_store``), pois nunca mais poderiam ser verificados.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from irisauth.app.options import AppOptions
from irisauth.app.formatting import holder_address
from irisauth.app.settings import app_fold, app_settings, app_store_path

__all__ = [
    "BackendError",
    "ChainUnavailable",
    "ModelUnavailable",
    "ModelInfo",
    "OperatingPoint",
    "ChainStatus",
    "RegistrySummary",
    "Backend",
    "DATASET_TITLES",
    "PARTITION_LABELS",
]

log = logging.getLogger(__name__)

#: Nome de exibição de cada subconjunto.
DATASET_TITLES = {
    "thousand": "CASIA-Iris-Thousand",
    "interval": "CASIA-Iris-Interval",
    "lamp": "CASIA-Iris-Lamp",
    "syn": "CASIA-Iris-Syn",
}

#: Partições do Thousand no fold do modelo carregado.
PARTITION_LABELS = {
    "test": "teste (indivíduos não vistos no treino)",
    "val": "validação (usados só para calibrar o limiar)",
    "train": "treino (vistos pela rede)",
    "all": "todas",
}


class BackendError(RuntimeError):
    """Falha de pré-requisito ou de infraestrutura, com mensagem pronta para a interface."""


class ChainUnavailable(BackendError):
    """Não há nó respondendo, ou não há contrato implantado nele."""


class ModelUnavailable(BackendError):
    """O modelo treinado (ou a calibração do limiar) do perfil não está disponível."""


# ---------------------------------------------------------------------------- estruturas
@dataclass(frozen=True)
class ModelInfo:
    """Resumo do modelo do fold (lido de ``model_meta.json``, sem carregar a rede).

    ``fold`` é o índice do fold (0 a ``n_folds - 1``); ``fold_seed`` é a semente dos geradores
    aleatórios desse fold (``protocol.fold_seeds``). ``partition_warning`` traz o aviso da
    conferência do modelo contra a configuração, a partição e os pares atuais (``None`` =
    confere).
    """

    available: bool
    fold: int
    model_dir: Path
    fold_seed: int | None = None
    n_folds: int = 0
    model_id: str = ""
    model_sha256: str = ""
    embedding_dim: int = 0
    val_eer: float | None = None
    synthetic: bool = True
    trained_profile: str = ""
    epochs_run: int | None = None
    best_epoch: int | None = None
    finished_at: str = ""
    input_shape: tuple[int, ...] = ()
    stop_reason: str = ""
    partition_warning: str | None = None
    problem: str | None = None


@dataclass(frozen=True)
class OperatingPoint:
    """Ponto de operação do limiar protegido e as taxas observadas na validação."""

    name: str
    threshold: float
    fmr: float
    fnmr: float


@dataclass(frozen=True)
class ChainStatus:
    """Estado do nó local e do contrato na porta da demonstração."""

    rpc_url: str
    port: int
    alive: bool
    connected: bool = False
    contract: str | None = None
    owner: str | None = None
    operators: tuple[str, ...] = ()
    block_number: int | None = None
    client_version: str | None = None
    automine: bool | None = None
    managed: bool = False
    toolchain: bool = True
    problem: str | None = None


@dataclass(frozen=True)
class RegistrySummary:
    """Resumo da trilha de auditoria: usuários e contagens derivadas dos eventos do contrato."""

    n_users: int = 0
    n_active: int = 0
    n_revoked: int = 0
    n_verifications: int = 0
    n_accepted: int = 0
    n_revoked_by_holder: int = 0
    users: dict[str, dict] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)


def _signature(path: Path) -> tuple[int, int] | None:
    """Identidade barata de um arquivo (mtime em ns e tamanho); ``None`` se não existe."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _load_embedder(cfg, model_dir: Path, device: str | None):
    """Carrega a rede do fold: ``(embedder, informações do dispositivo)``.

    Função de módulo (e não método) para que os testes possam substituí-la por um extrator
    fabricado. O dispositivo do TensorFlow só pode ser escolhido antes da primeira operação
    do processo; se o runtime já estiver inicializado, o dispositivo atual é mantido.
    """
    from irisauth.config import configure_tensorflow
    from irisauth.models.embedder import load_embedder

    try:
        info = configure_tensorflow(cfg, device=device)
    except RuntimeError as exc:
        if "after being initialized" not in str(exc):
            raise
        log.warning("TensorFlow já inicializado neste processo; mantendo o dispositivo atual (%s)", exc)
        info = {"device": "já inicializado", "device_requested": device or "auto"}
    return load_embedder(model_dir, batch_size=1, warm_up=True), info


# ---------------------------------------------------------------------------- backend
class Backend:
    """Estado e serviços compartilhados por todas as sessões da aplicação.

    Args:
        options: opções de partida (perfil, fold, porta do nó, dispositivo).

    Raises:
        FileNotFoundError, ValueError: perfil inexistente ou inválido, fold fora do protocolo
            ou chave ``app.seed`` do esquema antigo.
    """

    def __init__(self, options: AppOptions) -> None:
        from irisauth.config import load_config
        from irisauth.data import layout
        from irisauth.mvp.settings import e2_settings, is_smoke

        self.options = options
        self.cfg = load_config(options.config_path)
        self.settings = app_settings(self.cfg)
        self.e2 = e2_settings(self.cfg)
        self.title = str(self.settings["title"])
        self.profile = str(self.cfg.profile)
        self.synthetic_profile = bool(is_smoke(self.cfg))

        # Repetição = fold (índice de 0 a n_folds - 1); a semente do fold só é exibida.
        self.fold = app_fold(self.cfg, options.fold)
        self.n_folds = layout.n_folds(self.cfg)
        self.fold_seed = layout.fold_seed(self.cfg, self.fold)
        self.model_dir = layout.e1_dir(self.cfg, self.fold)

        self.node_port = int(options.node_port if options.node_port is not None else self.settings["node_port"])
        self.device = options.device or self.settings["device"] or None
        self.n_bits = int(self.e2["biohash_bits"])
        self.scenario = str(self.e2["mvp"]["threshold_scenario"])
        self.default_operating_point = str(
            options.operating_point or self.settings["operating_point"] or self.e2["mvp"]["operating_point"]
        )
        self.store_path = app_store_path(self.cfg)
        self.results_dir = Path(self.cfg.paths.results)

        self._lock = threading.RLock()
        self._model_lock = threading.Lock()
        self._embedder = None
        self._preload_started = False
        self.model_error: str | None = None
        self.device_info: dict = {}
        self._store = None
        self._client = None
        self._client_signature: tuple[int, int] | None = None
        self._services: dict[tuple[str, bool], Any] = {}
        self._thresholds: tuple[Any, dict] | None = None
        self._manifests: dict[str, tuple[Any, Any]] = {}
        self._partitions: tuple[Any, dict[str, str]] | None = None
        self._partition_check: tuple[tuple, str | None] | None = None
        self.orphans_removed = 0

    @property
    def fold_label(self) -> str:
        """Rótulo do fold para a interface: índice dos arquivos e posição no texto (``fold 0, 1º de 5``)."""
        return f"fold {self.fold} ({self.fold + 1}º de {self.n_folds})"

    # ------------------------------------------------------------------ modelo e limiar
    def model_info(self) -> ModelInfo:
        """Metadados do modelo do fold (barato: não carrega o TensorFlow).

        Inclui o aviso da conferência contra a partição (``partition_warning``), calculado uma
        vez e refeito só quando o modelo, a partição, os pares de validação ou o manifesto mudam.
        """
        meta_path = self.model_dir / "model_meta.json"
        model_path = self.model_dir / "model.keras"
        common = {
            "fold": self.fold, "model_dir": self.model_dir, "fold_seed": self.fold_seed, "n_folds": self.n_folds,
        }
        if not meta_path.is_file() or not model_path.is_file():
            return ModelInfo(
                available=False, **common,
                problem=(
                    f"Modelo do fold {self.fold} não encontrado em {self.model_dir}. Treine com: "
                    f"python -m irisauth.models.train --config {self.cfg.config_path} --fold {self.fold}"
                ),
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return ModelInfo(available=False, **common, problem=f"Não foi possível ler {meta_path}: {exc}")
        sha = str(meta.get("model_sha256") or "")
        trained_profile = str(meta.get("profile") or "")
        synthetic = bool(meta.get("synthetic_data", trained_profile != "full"))
        val_eer = meta.get("val_eer")
        return ModelInfo(
            available=True,
            **common,
            model_id=f"A:{sha[:16]}" if sha else f"A:{self.model_dir.name}",
            model_sha256=sha,
            embedding_dim=int(meta.get("embedding_dim") or 0),
            val_eer=float(val_eer) if val_eer is not None else None,
            synthetic=synthetic,
            trained_profile=trained_profile,
            epochs_run=meta.get("epochs_run"),
            best_epoch=meta.get("best_epoch"),
            finished_at=str(meta.get("finished_at") or ""),
            input_shape=tuple(int(v) for v in (meta.get("input_shape") or ())),
            stop_reason=str(meta.get("stop_reason") or ""),
            partition_warning=self.partition_warning(meta),
        )

    def partition_warning(self, meta: dict | None = None) -> str | None:
        """Confere o modelo do fold contra a configuração, a partição e os pares de validação atuais.

        Usa ``irisauth.models.train.assert_model_matches_partition`` (a impressão digital do
        treino). Devolve ``None`` se o modelo confere (ou se ainda não há modelo) e, se não
        confere ou não pôde ser conferido, o texto do AVISO, também registrado no log. Na
        demonstração a divergência não é erro; nos experimentos ela é.
        """
        from irisauth.data import layout

        meta_path = self.model_dir / "model_meta.json"
        signature = (
            _signature(meta_path),
            _signature(layout.split_path(self.cfg, self.fold)),
            _signature(layout.pairs_path(self.cfg, layout.thousand_pairset_name("val", self.fold))),
            _signature(layout.manifest_path(self.cfg, "thousand")),
        )
        if signature[0] is None:
            return None
        with self._lock:
            cached = self._partition_check
            if cached is not None and cached[0] == signature:
                return cached[1]
        warning = None
        try:
            from irisauth.models.train import assert_model_matches_partition

            if meta is None:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            assert_model_matches_partition(self.cfg, self.fold, meta)
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            warning = (
                f"O modelo do fold {self.fold} não confere com a configuração, a partição e os pares de validação "
                f"atuais ({exc}). A demonstração continua, mas as decisões e os números desta sessão não valem "
                "como resultado."
            )
            log.warning("%s", warning)
        with self._lock:
            self._partition_check = (signature, warning)
        return warning

    @property
    def synthetic(self) -> bool:
        """Indica que os números desta sessão NÃO podem ser lidos como resultado experimental."""
        info = self.model_info()
        return self.synthetic_profile or (info.available and info.synthetic)

    @property
    def model_loaded(self) -> bool:
        """Indica se a rede já está na memória (a primeira operação com imagem a carrega)."""
        return self._embedder is not None

    @property
    def model_state(self) -> str:
        """Situação da rede: ``loaded``, ``loading``, ``failed`` ou ``idle`` (ainda não pedida)."""
        if self._embedder is not None:
            return "loaded"
        if self._model_lock.locked():
            return "loading"
        return "failed" if self.model_error else "idle"

    def preload_model(self) -> bool:
        """Carrega a rede em segundo plano, uma única vez, para a primeira operação não esperar.

        Returns:
            ``True`` se a carga foi disparada por esta chamada.
        """
        with self._lock:
            if self._preload_started or self._embedder is not None or not self.model_info().available:
                return False
            self._preload_started = True

        def work() -> None:
            try:
                self.embedder()
            except Exception as exc:  # noqa: BLE001 - registrada e mostrada na barra lateral
                log.warning("pré-carga da rede falhou: %s", exc)

        threading.Thread(target=work, name="irisauth-pre-carga-da-rede", daemon=True).start()
        return True

    def embedder(self):
        """Extrator de embeddings do fold, carregado na primeira chamada.

        Raises:
            ModelUnavailable: se o modelo não existe ou não pôde ser carregado.
        """
        if self._embedder is not None:
            return self._embedder
        with self._model_lock:
            if self._embedder is None:
                info = self.model_info()
                if not info.available:
                    raise ModelUnavailable(info.problem or "modelo indisponível")
                try:
                    self._embedder, self.device_info = _load_embedder(self.cfg, self.model_dir, self.device)
                except Exception as exc:  # noqa: BLE001 - arquivo corrompido, versão incompatível, dispositivo
                    self.model_error = f"{type(exc).__name__}: {exc}"
                    raise ModelUnavailable(f"não foi possível carregar o modelo de {self.model_dir}: {exc}") from exc
                self.model_error = None
                with self._lock:
                    self._services.clear()  # os serviços montados sem a rede são refeitos
        return self._embedder

    def thresholds(self) -> dict:
        """Limiares protegidos calibrados na validação (calibra agora se ainda não existirem).

        Raises:
            ModelUnavailable: sem modelo, sem embeddings de validação ou calibração inválida.
        """
        from irisauth.mvp import thresholds as thr

        with self._lock:
            signature = (_signature(self.model_dir / "model.keras"), _signature(thr.thresholds_path(self.model_dir)))
            if self._thresholds is not None and self._thresholds[0] == signature and signature[1] is not None:
                return self._thresholds[1]
            info = self.model_info()
            if not info.available:
                raise ModelUnavailable(info.problem or "modelo indisponível")
            try:
                document = thr.calibrate(self.cfg, self.fold)
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                document = self._calibration_despite_mismatch(info, exc)
            signature = (signature[0], _signature(thr.thresholds_path(self.model_dir)))
            self._thresholds = (signature, document)
            return document

    def _calibration_despite_mismatch(self, info: ModelInfo, exc: Exception) -> dict:
        """Calibração já gravada, quando a calibração recusou um modelo que não confere com a partição.

        A calibração (``irisauth.mvp.thresholds.calibrate``) recusa um modelo divergente. Na
        demonstração, se já existe uma calibração DESTE arquivo de modelo, ela é usada com o
        aviso de ``partition_warning`` (como faz o serviço do MVP); sem ela, nada a fazer.

        Raises:
            ModelUnavailable: a falha não é de partição, ou não há calibração deste modelo.
        """
        from irisauth.mvp import thresholds as thr

        failure = f"Não foi possível calibrar o limiar protegido do fold {self.fold}: {exc}"
        if info.partition_warning is None:
            raise ModelUnavailable(failure) from exc
        try:
            document = thr.load_thresholds(self.model_dir)
        except (FileNotFoundError, ValueError) as missing:
            raise ModelUnavailable(f"{failure} Também não há calibração anterior utilizável: {missing}") from exc
        if not info.model_sha256 or document.get("model_sha256") != info.model_sha256:
            raise ModelUnavailable(
                f"{failure} A calibração existente em {thr.thresholds_path(self.model_dir)} é de outro arquivo de "
                "modelo."
            ) from exc
        log.warning(
            "modelo do fold %d divergente da partição atual: usando a calibração já gravada em %s (demonstração)",
            self.fold, thr.thresholds_path(self.model_dir),
        )
        return document

    def calibration(self) -> dict:
        """Bloco da calibração para o tamanho de template e o cenário usados pelo MVP."""
        document = self.thresholds()
        entry = document.get("by_bits", {}).get(str(self.n_bits))
        if entry is None or self.scenario not in entry.get("scenarios", {}):
            raise ModelUnavailable(
                f"a calibração não tem limiar para {self.n_bits} bits no cenário {self.scenario!r}; "
                f"recalibre com: python -m irisauth.mvp.cli --config {self.cfg.config_path} "
                f"--fold {self.fold} calibrate --force"
            )
        block = dict(entry["scenarios"][self.scenario])
        block["unprotected_val_eer"] = document.get("unprotected_val_eer")
        block["pairset"] = document.get("pairset")
        return block

    def operating_points(self) -> list[OperatingPoint]:
        """Pontos de operação disponíveis (``eer`` e um por alvo de FMR), com as taxas de validação."""
        block = self.calibration()
        points = []
        for name, value in block["thresholds"].items():
            detail = block["details"].get(name, {})
            points.append(OperatingPoint(name, float(value), float(detail.get("fmr", float("nan"))),
                                         float(detail.get("fnmr", float("nan")))))
        return points

    def operating_point(self, name: str | None = None) -> OperatingPoint:
        """Ponto de operação pelo nome (padrão: o inicial da aplicação)."""
        wanted = name or self.default_operating_point
        points = self.operating_points()
        for point in points:
            if point.name == wanted:
                return point
        raise ModelUnavailable(
            f"ponto de operação {wanted!r} indisponível (existentes: {', '.join(p.name for p in points)})"
        )

    # ------------------------------------------------------------------ repositório fora da cadeia
    def store(self):
        """Repositório de templates cifrados da demonstração (aberto com a chave do perfil)."""
        with self._lock:
            if self._store is None:
                from irisauth.protection.crypto import cipher_from_config
                from irisauth.protection.store import TemplateStore

                self._store = TemplateStore(self.store_path, cipher_from_config(self.cfg))
            return self._store

    def stored_templates(self) -> int:
        """Quantidade de templates cifrados no repositório da demonstração."""
        return len(self.store())

    def reconcile_store(self, client=None) -> int:
        """Apaga do repositório os templates de usuários sem registro na cadeia atual.

        O nó local guarda a cadeia em memória: depois de um reinício, os templates da cadeia
        anterior não têm mais compromisso contra o qual conferir e nunca seriam aceitos.

        Returns:
            Quantos registros foram apagados.
        """
        from irisauth.chain.client import ChainError

        client = client if client is not None else self.client()
        store = self.store()
        removed = 0
        for uid in sorted({record.user_id_hash for record in store.list()}):
            try:
                exists = client.get_record(uid).exists
            except ChainError as exc:
                log.warning("conciliação do repositório interrompida: %s", exc)
                break
            if not exists:
                removed += store.delete(uid)
        if removed:
            log.info("apagados %d template(s) sem registro na cadeia atual", removed)
        return removed

    # ------------------------------------------------------------------ cadeia
    @property
    def rpc_url(self) -> str:
        from irisauth.mvp import runtime

        return runtime.rpc_url_for(self.cfg, self.node_port)

    def toolchain_available(self) -> bool:
        """Indica se o Hardhat está instalado (``npm ci`` em blockchain/) e há ``node`` no PATH."""
        from irisauth.mvp import runtime

        return bool(runtime.chain_available())

    def client(self):
        """Cliente do contrato implantado no nó da demonstração.

        A conexão é refeita quando o arquivo de implantação muda (nó reiniciado); nesse
        caso os serviços montados são descartados e o repositório é conciliado.

        Raises:
            ChainUnavailable: sem nó respondendo ou sem implantação válida.
        """
        from irisauth.chain.node import rpc_alive
        from irisauth.mvp import runtime

        with self._lock:
            if not rpc_alive(self.rpc_url, timeout=1.0):
                self._client, self._client_signature = None, None
                self._services.clear()
                raise ChainUnavailable(f"Nenhum nó EVM respondendo em {self.rpc_url}.")
            signature = _signature(runtime.deployment_file(self.cfg, self.node_port))
            if self._client is not None and signature is not None and signature == self._client_signature:
                return self._client
            try:
                client = runtime.connect(self.cfg, self.node_port)
            except RuntimeError as exc:
                self._client, self._client_signature = None, None
                self._services.clear()
                raise ChainUnavailable(str(exc)) from exc
            self._client, self._client_signature = client, signature
            self._services.clear()
            self.orphans_removed = self.reconcile_store(client)
            return client

    def chain_status(self) -> ChainStatus:
        """Estado do nó e do contrato (nunca levanta exceção: os problemas vêm em ``problem``)."""
        from irisauth.chain.client import ChainError
        from irisauth.chain.node import rpc_alive
        from irisauth.mvp import runtime

        url = self.rpc_url
        toolchain = self.toolchain_available()
        try:
            managed = runtime.background_node_state(self.cfg, self.node_port) is not None
        except OSError:
            managed = False
        if not rpc_alive(url, timeout=1.0):
            problem = "Nó fora do ar." if toolchain else (
                "Hardhat não instalado: rode `npm ci` dentro de blockchain/ para poder subir o nó local."
            )
            return ChainStatus(url, self.node_port, alive=False, managed=managed, toolchain=toolchain, problem=problem)
        try:
            client = self.client()
            info = client.check_connection()
        except (BackendError, ChainError) as exc:
            return ChainStatus(url, self.node_port, alive=True, managed=managed, toolchain=toolchain, problem=str(exc))
        return ChainStatus(
            rpc_url=url,
            port=self.node_port,
            alive=True,
            connected=True,
            contract=client.address,
            owner=client.owner,
            operators=tuple(client.operators),
            block_number=info.get("block_number"),
            client_version=info.get("client_version"),
            automine=info.get("automine"),
            managed=managed,
            toolchain=toolchain,
        )

    def start_node(self) -> dict:
        """Sobe o nó local em segundo plano e implanta o contrato (reaproveita um nó deste MVP)."""
        from irisauth.mvp import runtime

        if not self.toolchain_available():
            raise ChainUnavailable("Hardhat não instalado: rode `npm ci` dentro de blockchain/.")
        try:
            state = runtime.start_background_node(
                self.cfg, self.node_port, timeout_s=float(self.settings["startup_timeout_s"])
            )
        except RuntimeError as exc:
            raise ChainUnavailable(str(exc)) from exc
        with self._lock:
            self._client, self._client_signature = None, None
            self._services.clear()
        return state

    def stop_node(self) -> bool:
        """Encerra o nó local iniciado pelo MVP nesta porta (``False`` se não havia)."""
        from irisauth.mvp import runtime

        stopped = runtime.stop_background_node(self.cfg, self.node_port)
        with self._lock:
            self._client, self._client_signature = None, None
            self._services.clear()
        return bool(stopped)

    def restart_chain(self) -> dict:
        """Reinicia o nó: a cadeia volta vazia, com um contrato recém-implantado."""
        self.stop_node()
        return self.start_node()

    # ------------------------------------------------------------------ serviço do MVP
    def service(self, operating_point: str | None = None, need_model: bool = True):
        """``IrisAuthService`` do ponto de operação pedido.

        Args:
            operating_point: ``eer``, ``fmr_0.01`` ou ``fmr_0.001`` (padrão: o inicial).
            need_model: ``False`` para operações que não processam imagem (revogar e
                auditar); nesse caso a rede não é carregada só para isso.

        Raises:
            ChainUnavailable, ModelUnavailable: pré-requisitos ausentes.
        """
        from irisauth.mvp.service import IrisAuthService

        point = operating_point or self.default_operating_point
        self.operating_point(point)  # valida o nome e garante a calibração
        client = self.client()
        embedder = self.embedder() if need_model else self._embedder
        key = (point, embedder is not None)
        with self._lock:
            service = self._services.get(key)
            if service is None or service.client is not client:
                try:
                    # A conferência do modelo contra a partição já foi feita aqui (``partition_warning``,
                    # com cache); o serviço não a repete a cada montagem.
                    service = IrisAuthService.from_config(
                        self.cfg, fold=self.fold, client=client, store=self.store(), embedder=embedder,
                        operating_point=point, n_bits=self.n_bits, load_model=embedder is not None,
                        check_partition=False,
                    )
                except (FileNotFoundError, LookupError, ValueError) as exc:
                    raise ModelUnavailable(str(exc)) from exc
                service.partition_warning = self.partition_warning()
                self._services[key] = service
            return service

    # ------------------------------------------------------------------ trilha de auditoria
    def registry(self) -> RegistrySummary:
        """Usuários e contagens reconstruídos a partir dos eventos do contrato.

        ``Registered`` traz o titular do registro (``holder``; endereço zero = sem titular) e
        ``Revoked`` diz se a revogação foi enviada pela conta do titular (``by_holder``). Eventos
        sem esses campos (cliente ou contrato anteriores) são lidos como "sem titular" e "quem
        revogou: não informado" (``None``).
        """
        events = self.client().all_events()
        users: dict[str, dict] = {}
        n_verifications = n_accepted = n_by_holder = 0
        for event in events:
            name = event["event"]
            uid = event.get("user_id")
            if name == "Registered":
                users[uid] = {
                    "status": "Active", "version": int(event["version"]), "template_hash": event["template_hash"],
                    "registered_block": event["block_number"], "verifications": 0, "accepted": 0,
                    "holder": holder_address(event.get("holder")), "revoked_by_holder": None,
                }
            elif name == "Revoked":
                by_holder = event.get("by_holder")
                n_by_holder += int(bool(by_holder))
                if uid in users:
                    users[uid].update(status="Revoked", revoked_by_holder=None if by_holder is None else bool(by_holder))
            elif name == "Reissued" and uid in users:
                users[uid].update(status="Active", version=int(event["version"]),
                                  template_hash=event["new_template_hash"], revoked_by_holder=None)
            elif name == "VerificationLogged":
                n_verifications += 1
                n_accepted += int(bool(event["accepted"]))
                if uid in users:
                    users[uid]["verifications"] += 1
                    users[uid]["accepted"] += int(bool(event["accepted"]))
        active = sum(1 for user in users.values() if user["status"] == "Active")
        return RegistrySummary(
            n_users=len(users), n_active=active, n_revoked=len(users) - active,
            n_verifications=n_verifications, n_accepted=n_accepted, n_revoked_by_holder=n_by_holder,
            users=users, events=events,
        )

    def user_record(self, pid_or_hash: str) -> tuple[str, dict]:
        """Registro atual de um usuário: ``(hash do identificador, registro)``.

        ``pid_or_hash`` pode ser o identificador pseudônimo ou o próprio hash (``0x`` + 64 hex).
        """
        uid = self.user_hash(pid_or_hash)
        return uid, self.client().get_record(uid).to_dict()

    def last_revocation(self, pid_or_hash: str) -> dict | None:
        """Última revogação do usuário na trilha de auditoria (``None`` se nunca foi revogado).

        Devolve ``{"by_holder", "operator", "block_number", "tx_hash"}``; ``by_holder`` é verdadeiro
        se a revogação foi enviada pela conta do titular do registro (``None`` se o evento não
        traz o campo).
        """
        uid = self.user_hash(pid_or_hash)
        revoked = [event for event in self.client().events(uid) if event["event"] == "Revoked"]
        if not revoked:
            return None
        last = revoked[-1]
        by_holder = last.get("by_holder")
        return {
            "by_holder": None if by_holder is None else bool(by_holder), "operator": last.get("operator"),
            "block_number": last.get("block_number"), "tx_hash": last.get("tx_hash"),
        }

    @staticmethod
    def user_hash(pid_or_hash: str) -> str:
        """Hash de 32 bytes do usuário na cadeia (``0x`` + 64 hex)."""
        from irisauth.protection.commitment import to_hex, user_id_hash

        text = str(pid_or_hash).strip()
        body = text[2:] if text.lower().startswith("0x") else ""
        if len(body) == 64:
            try:
                return "0x" + bytes.fromhex(body).hex()
            except ValueError:
                pass
        return to_hex(user_id_hash(text))

    def previous_hashes(self, pid: str) -> list[dict]:
        """Compromissos ANTERIORES do usuário (já substituídos), do mais novo para o mais antigo.

        Vêm da própria trilha de auditoria (eventos ``Registered`` e ``Reissued``).
        """
        uid = self.user_hash(pid)
        client = self.client()
        current = client.get_record(uid)
        issued: list[dict] = []
        for event in client.events(uid):
            if event["event"] == "Registered":
                issued.append({"version": int(event["version"]), "template_hash": event["template_hash"]})
            elif event["event"] == "Reissued":
                issued.append({"version": int(event["version"]), "template_hash": event["new_template_hash"]})
        if current.active:
            issued = [item for item in issued if item["template_hash"] != current.template_hash]
        return sorted(issued, key=lambda item: item["version"], reverse=True)

    def claim_match(self, pid: str, template_hash: str) -> dict:
        """Envia ao contrato ``logVerification(usuário, hash, matched = true)`` sem comparação alguma.

        Simula um operador que AFIRMA que a comparação casou, apresentando um hash antigo. A
        decisão devolvida é a do contrato: ele só aceita se o template está ativo e o hash é o
        vigente. A tentativa fica gravada na trilha de auditoria.
        """
        import time

        from irisauth.chain.client import to_bytes32

        uid = self.user_hash(pid)
        client = self.client()
        started = time.perf_counter()
        record = client.get_record(uid)
        read_ms = (time.perf_counter() - started) * 1000.0
        tx = client.log_verification(to_bytes32(uid), to_bytes32(template_hash), True)
        total_ms = (time.perf_counter() - started) * 1000.0
        accepted = bool(tx.accepted)
        if accepted:
            reason = "accepted"
        elif not record.exists:
            reason = "not_registered"
        elif not record.active:
            reason = "revoked"
        else:
            reason = "stale_hash"
        return {
            "operation": "stale_hash", "user_id_hash": uid, "accepted": accepted, "matched": True,
            "score": None, "threshold": None, "reason": reason, "status": record.status,
            "version": record.version, "template_hash": template_hash, "logged": True,
            "timings": {
                "preprocess_ms": 0.0, "embedding_ms": 0.0, "biohash_ms": 0.0, "store_ms": 0.0,
                "chain_read_ms": read_ms, "chain_tx_ms": total_ms - read_ms, "chain_ms": total_ms,
                "other_ms": 0.0, "total_ms": total_ms,
            },
            "chain": {
                "operation": tx.operation, "tx_hash": tx.tx_hash, "block_number": tx.block_number,
                "gas_used": tx.gas_used, "latency_ms": tx.latency_ms, "submit_ms": tx.submit_ms,
                "sender": tx.sender,
            },
        }

    # ------------------------------------------------------------------ navegador de imagens
    def datasets(self) -> list[str]:
        """Subconjuntos com manifesto disponível no perfil (o Thousand vem primeiro)."""
        from irisauth.data import DATASETS, manifest_path

        return [name for name in DATASETS if manifest_path(self.cfg, name).is_file()]

    def manifest(self, dataset: str):
        """Manifesto de um subconjunto (relido se o arquivo mudar)."""
        from irisauth.data import load_manifest, manifest_path

        with self._lock:
            signature = _signature(manifest_path(self.cfg, dataset))
            cached = self._manifests.get(dataset)
            if cached is None or cached[0] != signature:
                cached = (signature, load_manifest(self.cfg, dataset))
                self._manifests[dataset] = cached
            return cached[1]

    def partitions(self) -> dict[str, str]:
        """Partição (``train``, ``val`` ou ``test``) de cada indivíduo do Thousand no fold do modelo.

        Os usuários de demonstração vêm do bloco de TESTE do fold (indivíduos que o modelo nunca
        viu). Vazio se a partição do fold ainda não foi gerada.
        """
        from irisauth.data import load_split, split_path

        with self._lock:
            signature = _signature(split_path(self.cfg, self.fold))
            if self._partitions is None or self._partitions[0] != signature:
                mapping: dict[str, str] = {}
                if signature is not None:
                    split = load_split(self.cfg, self.fold)
                    for part in ("train", "val", "test"):
                        for subject in split.get(f"{part}_subjects", []):
                            mapping[str(subject)] = part
                self._partitions = (signature, mapping)
            return self._partitions[1]

    def subjects(self, dataset: str, partition: str = "all") -> list[str]:
        """Indivíduos de um subconjunto; no Thousand, opcionalmente só os de uma partição."""
        subjects = sorted(self.manifest(dataset)["subject_id"].unique().tolist())
        if dataset == "thousand" and partition != "all":
            parts = self.partitions()
            subjects = [s for s in subjects if parts.get(s) == partition]
        return subjects

    def eyes(self, dataset: str, subject: str) -> list[str]:
        """Olhos (``L``/``R``; ``S`` no Syn) com imagem para o indivíduo."""
        frame = self.manifest(dataset)
        return sorted(frame.loc[frame["subject_id"] == subject, "eye"].unique().tolist())

    def images(self, dataset: str, subject: str, eye: str) -> list[dict]:
        """Imagens de uma classe (um olho de um indivíduo), em ordem: ``image_id``, ``rel_path``, ``name``."""
        frame = self.manifest(dataset)
        rows = frame[(frame["subject_id"] == subject) & (frame["eye"] == eye)].sort_values("image_id")
        return [
            {"image_id": row.image_id, "rel_path": row.rel_path, "name": str(row.image_id).rsplit("/", 1)[-1],
             "class_id": row.class_id, "width": int(row.width), "height": int(row.height)}
            for row in rows.itertuples(index=False)
        ]

    def image_file(self, rel_path: str) -> Path:
        """Caminho absoluto de uma imagem do manifesto."""
        from irisauth.data import image_path

        return image_path(self.cfg, rel_path)

    # ------------------------------------------------------------------ pré-requisitos
    def readiness(self, chain: ChainStatus | None = None) -> list[dict]:
        """Lista de pré-requisitos da demonstração: ``{item, ok, detail, fix}`` para cada um.

        ``fix`` traz o comando que resolve a pendência (vazio quando está tudo certo).
        """
        config = self.cfg.config_path
        items: list[dict] = []

        datasets = self.datasets()
        items.append({
            "item": "Dados preparados (manifestos)",
            "ok": "thousand" in datasets,
            "detail": ", ".join(DATASET_TITLES.get(d, d) for d in datasets) or "nenhum manifesto encontrado",
            "fix": "" if "thousand" in datasets else f"python -m irisauth.data.prepare --config {config}",
        })

        info = self.model_info()
        detail = info.model_id if info.available else "arquivo do modelo ausente"
        if info.available and info.partition_warning:
            detail += " (AVISO: não confere com a partição atual)"
        items.append({
            "item": f"Modelo treinado do {self.fold_label}",
            "ok": info.available,
            "detail": detail,
            "fix": "" if info.available else f"python -m irisauth.models.train --config {config} --fold {self.fold}",
        })

        try:
            point = self.operating_point()
            items.append({
                "item": "Limiar protegido calibrado na validação",
                "ok": True,
                "detail": f"{point.name} = " + f"{point.threshold:.4f}".replace(".", ","),
                "fix": "",
            })
        except BackendError as exc:
            items.append({
                "item": "Limiar protegido calibrado na validação",
                "ok": False,
                "detail": str(exc),
                "fix": (
                    f"python -m irisauth.models.embed --config {config} --fold {self.fold} --dataset thousand"
                    if info.available else ""
                ),
            })

        chain = chain if chain is not None else self.chain_status()
        items.append({
            "item": f"Nó EVM local em {chain.rpc_url}",
            "ok": chain.alive,
            "detail": (chain.client_version or "no ar") if chain.alive else (chain.problem or "fora do ar"),
            "fix": "" if chain.alive else (
                f"python -m irisauth.mvp.cli --config {config} --port {self.node_port} up"
                if chain.toolchain else "cd blockchain && npm ci"
            ),
        })
        items.append({
            "item": "Contrato IrisRegistry implantado",
            "ok": chain.connected,
            "detail": chain.contract or (chain.problem if chain.alive else "depende do nó") or "",
            "fix": "" if chain.connected or not chain.alive else (
                f"python -m irisauth.mvp.cli --config {config} --port {self.node_port} up"
            ),
        })
        return items

    # ------------------------------------------------------------------ encerramento
    def close(self) -> None:
        """Fecha o repositório (o nó local não é encerrado aqui: ver ``stop_node``)."""
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None
            self._services.clear()
            self._client, self._client_signature = None, None
