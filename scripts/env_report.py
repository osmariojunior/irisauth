#!/usr/bin/env python
"""Relatório do ambiente de execução (hardware, SO e bibliotecas) em JSON.

Este script é autocontido (só usa a biblioteca padrão para o relatório), de modo
que pode ser executado tanto no ambiente principal (.venv) quanto no ambiente do
open-iris (.venv-openiris). Os experimentos gravam a saída dele ao lado dos
resultados, para que cada número publicado possa ser associado ao ambiente
que o produziu.

Uso:
    python scripts/env_report.py                       # imprime o JSON
    python scripts/env_report.py --output env.json     # grava em arquivo
    python scripts/env_report.py --benchmark --device cpu --steps 300
    python scripts/env_report.py --benchmark --device gpu --mixed-precision

A opção --benchmark treina a CNN da prova de conceito (portada do notebook
docs/referencias/Iris_recognition_poc.ipynb) em dados artificiais, apenas para
medir passos/s e verificar se a perda é finita e decrescente no dispositivo
escolhido. Não é um resultado experimental.

Variáveis de ambiente: o relatório grava o VALOR apenas das variáveis cujo nome
exato está em ``ENV_ALLOWED``. Das demais variáveis com os prefixos observados
(``IRISAUTH_``, ``TF_`` e ``OMP_``) grava só o NOME, em ``env_omitted``. Assim
uma chave exportada no terminal (``IRISAUTH_TEMPLATE_KEY``, as variáveis
``IRISAUTH_TESTNET_*`` da carteira da testnet, ``TF_VAR_*`` e ``TF_TOKEN_*`` de
outras ferramentas) nunca vai parar em um JSON de resultados.

Gravação: a saída de ``--output`` é escrita em arquivo temporário na mesma pasta
e trocada por ``os.replace``; se a gravação falhar no meio, o arquivo anterior
fica intacto.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Variáveis de ambiente cujo VALOR entra no relatório: nomes exatos, sem curinga
# e sem filtro por trecho (um filtro por prefixo gravaria chaves e fichas de
# acesso exportadas no terminal). São os nomes não secretos que o projeto lê ou
# exporta: dispositivo, raiz, depuração, cópia congelada do código (exportada
# por scripts/run_frozen.sh), demonstração, protótipo e as duas variáveis de
# biblioteca que mudam o comportamento numérico ou o registro. Para acrescentar
# um nome, ele precisa ser de configuração, nunca de segredo.
ENV_ALLOWED = (
    "IRISAUTH_DEVICE",
    "IRISAUTH_ROOT",
    "IRISAUTH_DEBUG",
    "IRISAUTH_OPENIRIS_PYTHON",
    "IRISAUTH_RUN_FULL_LOG",
    "IRISAUTH_CODE_ID",
    "IRISAUTH_CODE_DIR",
    "IRISAUTH_DEMO_NODE_PORT",
    "IRISAUTH_DEMO_APP_PORT",
    "IRISAUTH_DEMO_TRAIN",
    "IRISAUTH_DEMO_HEADLESS",
    "IRISAUTH_DEMO_DEVICE",
    "IRISAUTH_DEMO_SEED",
    "IRISAUTH_APP_CONFIG",
    "IRISAUTH_APP_NODE_PORT",
    "IRISAUTH_APP_DEVICE",
    "IRISAUTH_APP_SEED",
    "IRISAUTH_APP_OPERATING_POINT",
    "TF_CPP_MIN_LOG_LEVEL",
    "OMP_NUM_THREADS",
)

# Prefixos observados: variável com um deles e fora de ENV_ALLOWED aparece só
# pelo nome, em "env_omitted" (serve para saber que estava definida).
ENV_PREFIXES = ("IRISAUTH_", "TF_", "OMP_")

# Segunda barreira, independente da lista: nome com um destes prefixos ou
# trechos nunca tem o valor gravado, mesmo que alguém o acrescente por engano a
# ENV_ALLOWED. IRISAUTH_TESTNET_* guarda a frase-semente, a chave da conta dona
# e as URLs de RPC (que podem trazer credencial); IRISAUTH_TEMPLATE_KEY é a
# chave AES dos templates.
ENV_NEVER_PREFIXES = ("IRISAUTH_TESTNET_",)
ENV_NEVER_FRAGMENTS = (
    "KEY", "SECRET", "MNEMONIC", "TOKEN", "PASSWORD", "PASSWD", "PRIVATE", "CREDENTIAL", "RPC_URL",
    "CHAVE", "SENHA", "SEGREDO",
)

# Pacotes destacados no resumo (a lista completa também é gravada).
KEY_PACKAGES = [
    "tensorflow", "tensorflow-metal", "keras", "numpy", "scipy", "pandas",
    "scikit-learn", "opencv-python-headless", "pillow", "matplotlib", "pyyaml",
    "tqdm", "psutil", "web3", "eth-account", "cryptography", "streamlit",
    "pytest", "h5py", "protobuf", "open-iris", "onnxruntime", "irisauth",
]


def _run(cmd: list[str], timeout: float = 15.0) -> str | None:
    """Executa um comando e devolve a saída (ou None se falhar)."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def _sysctl(name: str) -> str | None:
    return _run(["sysctl", "-n", name])


def _to_int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def hardware_info() -> dict:
    """Coleta CPU, memória, GPU e disco livre."""
    info: dict = {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
    }
    if sys.platform == "darwin":
        mem = _to_int(_sysctl("hw.memsize"))
        info.update(
            {
                "model_identifier": _sysctl("hw.model"),
                "cpu_brand": _sysctl("machdep.cpu.brand_string"),
                "cpu_physical_cores": _to_int(_sysctl("hw.physicalcpu")),
                "cpu_logical_cores": _to_int(_sysctl("hw.logicalcpu")),
                "cpu_performance_cores": _to_int(_sysctl("hw.perflevel0.physicalcpu")),
                "cpu_efficiency_cores": _to_int(_sysctl("hw.perflevel1.physicalcpu")),
                "memory_bytes": mem,
                "memory_gb": round(mem / 2**30, 2) if mem else None,
            }
        )
        raw = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=30.0)
        gpus = []
        if raw:
            try:
                for item in json.loads(raw).get("SPDisplaysDataType", []):
                    gpus.append(
                        {
                            "name": item.get("sppci_model") or item.get("_name"),
                            "cores": item.get("sppci_cores"),
                            "metal": item.get("spdisplays_mtlgpufamilysupport"),
                            "vendor": item.get("spdisplays_vendor"),
                        }
                    )
            except json.JSONDecodeError:
                pass
        info["gpus"] = gpus
    else:
        try:
            import psutil  # type: ignore

            mem = psutil.virtual_memory().total
            info["memory_bytes"] = mem
            info["memory_gb"] = round(mem / 2**30, 2)
            info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        except Exception:  # noqa: BLE001 - psutil é opcional aqui
            pass
    try:
        usage = shutil.disk_usage(PROJECT_ROOT)
        info["disk_free_gb"] = round(usage.free / 2**30, 2)
        info["disk_total_gb"] = round(usage.total / 2**30, 2)
    except OSError:
        pass
    return info


def os_info() -> dict:
    """Coleta sistema operacional e versão."""
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "platform": platform.platform(),
    }
    if sys.platform == "darwin":
        info["macos_version"] = platform.mac_ver()[0]
        info["macos_build"] = _run(["sw_vers", "-buildVersion"])
    return info


def python_info() -> dict:
    """Coleta dados do interpretador em uso."""
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        "prefix": sys.prefix,
        "virtual_env": os.environ.get("VIRTUAL_ENV"),
    }


def packages_info() -> dict:
    """Versões de todos os pacotes instalados no ambiente atual."""
    from importlib import metadata

    all_pkgs: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            all_pkgs[name.lower().replace("_", "-")] = dist.version
    key = {name: all_pkgs.get(name) for name in KEY_PACKAGES if all_pkgs.get(name)}
    return {"key": key, "all": dict(sorted(all_pkgs.items()))}


def tools_info() -> dict:
    """Versões das ferramentas externas (Node, npm, git)."""
    return {
        "node": _run(["node", "--version"]),
        "npm": _run(["npm", "--version"]),
        "git": _run(["git", "--version"]),
    }


def git_info() -> dict:
    """Estado do repositório (commit e se há alterações não versionadas)."""
    commit = _run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"])
    status = _run(["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"])
    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "branch": _run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "--abbrev-ref", "HEAD"]),
    }


def tensorflow_info() -> dict | None:
    """Dados do TensorFlow (dispositivos visíveis e política de precisão).

    Só é coletado quando o TensorFlow já está instalado; importa a biblioteca,
    por isso é opcional (--no-tensorflow evita o custo da importação).
    """
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf  # type: ignore
        import keras  # type: ignore
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "available": True,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "physical_gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
        "visible_gpus": [d.name for d in tf.config.get_visible_devices("GPU")],
        "mixed_precision_policy": keras.mixed_precision.global_policy().name,
        "irisauth_device_env": os.environ.get("IRISAUTH_DEVICE"),
    }


def env_value_allowed(name: str) -> bool:
    """Diz se o VALOR da variável ``name`` pode ser gravado no relatório.

    Exige o nome exato em ``ENV_ALLOWED`` e, além disso, que o nome não caia na
    segunda barreira (``ENV_NEVER_PREFIXES`` e ``ENV_NEVER_FRAGMENTS``).
    """
    if name not in ENV_ALLOWED:
        return False
    upper = name.upper()
    if upper.startswith(ENV_NEVER_PREFIXES):
        return False
    return not any(fragment in upper for fragment in ENV_NEVER_FRAGMENTS)


def environment_variables(environ=None) -> tuple[dict, list]:
    """Separa as variáveis de ambiente em (valores permitidos, nomes omitidos).

    O primeiro item traz nome e valor só das variáveis aceitas por
    ``env_value_allowed``. O segundo traz, em ordem alfabética, apenas os NOMES
    das demais variáveis com um dos prefixos de ``ENV_PREFIXES``; o valor delas
    não é lido para o relatório.
    """
    source = os.environ if environ is None else environ
    names = sorted(str(name) for name in source)
    allowed = {name: source[name] for name in names if env_value_allowed(name)}
    omitted = [name for name in names if name.startswith(ENV_PREFIXES) and name not in allowed]
    return allowed, omitted


def collect(include_tensorflow: bool = True) -> dict:
    """Monta o relatório completo do ambiente como dicionário serializável."""
    env, env_omitted = environment_variables()
    report = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "hardware": hardware_info(),
        "os": os_info(),
        "python": python_info(),
        "packages": packages_info(),
        "tools": tools_info(),
        "git": git_info(),
        "env": env,
        "env_omitted": env_omitted,
    }
    if include_tensorflow:
        report["tensorflow"] = tensorflow_info()
    return report


def write_text_atomic(path: str | os.PathLike, text: str) -> None:
    """Grava ``text`` em ``path`` sem nunca deixar o arquivo pela metade.

    Escreve em um arquivo temporário na mesma pasta, descarrega no disco e troca
    com ``os.replace`` (renomeação atômica no mesmo sistema de arquivos). Se
    qualquer passo falhar, o temporário é apagado, a exceção sobe e o arquivo
    que já existia em ``path`` fica como estava.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode = stat.S_IMODE(os.stat(target).st_mode)  # preserva a permissão do arquivo anterior
    except OSError:
        mode = 0o644
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_report(path: str | os.PathLike, payload: dict) -> None:
    """Grava o relatório em JSON (UTF-8, recuo de 2, linha final) de forma atômica."""
    write_text_atomic(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# Benchmark do dispositivo (CNN da prova de conceito em dados artificiais)
# --------------------------------------------------------------------------

def build_poc_cnn(input_shape=(150, 150, 1), num_classes=2000):
    """Porta fiel da CNN do notebook da prova de conceito (saída softmax)."""
    import keras
    from keras import layers

    act = "leaky_relu"
    model = keras.Sequential(
        [
            keras.Input(input_shape),
            layers.Conv2D(32, (5, 5), padding="same", activation=act, name="Conv1"),
            layers.BatchNormalization(axis=-1, name="BN1"),
            layers.MaxPooling2D(pool_size=(2, 2), padding="valid", name="Mpool1"),
            layers.GaussianNoise(0.1, name="GaussianNoise"),
            layers.Dropout(0.1, name="Dropout1"),
            layers.Conv2D(64, (5, 5), padding="same", activation=act, name="Conv2"),
            layers.BatchNormalization(axis=-1, name="BN2"),
            layers.MaxPooling2D(pool_size=(2, 2), padding="valid", name="Mpool2"),
            layers.Dropout(0.1, name="Dropout2"),
            layers.Conv2D(128, (5, 5), padding="same", activation=act, name="Conv3"),
            layers.BatchNormalization(axis=-1, name="BN3"),
            layers.MaxPooling2D(pool_size=(2, 2), padding="valid", name="Mpool3"),
            layers.Dropout(0.25, name="Dropout3"),
            layers.Conv2D(256, (3, 3), padding="same", activation=act, name="Conv4"),
            layers.BatchNormalization(axis=-1, name="BN4"),
            layers.MaxPooling2D(pool_size=(2, 2), padding="valid", name="Mpool4"),
            layers.Dropout(0.25, name="Dropout4"),
            layers.Conv2D(256, (3, 3), padding="same", activation=act, name="Conv5"),
            layers.BatchNormalization(axis=-1, name="BN5"),
            layers.MaxPooling2D(pool_size=(2, 2), padding="valid", name="Mpool5"),
            layers.Dropout(0.25, name="Dropout5"),
            layers.Conv2D(512, (3, 3), padding="same", activation=act, name="Conv6"),
            layers.BatchNormalization(axis=-1, name="BN6"),
            layers.MaxPooling2D(pool_size=(2, 2), padding="valid", name="Mpool6"),
            layers.Dropout(0.45, name="Dropout6"),
            layers.Conv2D(512, (2, 2), padding="same", activation=act, name="Conv7"),
            layers.BatchNormalization(axis=-1, name="BN7"),
            layers.MaxPooling2D(pool_size=(2, 2), padding="valid", name="Mpool7"),
            layers.Dropout(0.5, name="Dropout7"),
            layers.Flatten(),
            layers.Dense(128, activation=act, name="Dense1"),
            # A saída fica em float32 mesmo sob precisão mista (recomendação do Keras).
            layers.Dense(num_classes, activation="softmax", dtype="float32", name="SoftmaxClasses"),
        ],
        name="IRISRecognizer",
    )
    return model


def _benchmark_data(n_classes: int, per_class: int, seed: int):
    """Dados artificiais com sinal de classe (protótipo de baixa frequência + ruído)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    protos = rng.random((n_classes, 10, 10), dtype=np.float32)
    protos = np.kron(protos, np.ones((15, 15), dtype=np.float32))  # 150 x 150
    labels = np.repeat(np.arange(n_classes), per_class)
    x = protos[labels] + rng.normal(0.0, 0.10, size=(labels.size, 150, 150)).astype(np.float32)
    x = np.clip(x, 0.0, 1.0)[..., None]
    order = rng.permutation(labels.size)
    return x[order], labels[order].astype("int32")


def run_benchmark(
    device: str = "auto",
    steps: int = 300,
    batch: int = 32,
    mixed_precision: bool = False,
    seed: int = 1234,
    ref_save: str | None = None,
    ref_compare: str | None = None,
) -> dict:
    """Treina a CNN da prova de conceito por `steps` passos e mede passos/s.

    device: "cpu" esconde a GPU; "gpu" exige a GPU (Metal); "auto" usa o que houver.
    ref_save / ref_compare: grava (ou compara com) pesos e predições de referência,
    para verificar se o mesmo modelo produz as mesmas saídas em CPU e GPU.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf
    import keras

    gpus = tf.config.list_physical_devices("GPU")
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    elif device == "gpu" and not gpus:
        raise SystemExit("ERRO: --device gpu, mas o TensorFlow não enxerga nenhuma GPU.")
    used = "gpu" if (device != "cpu" and gpus) else "cpu"
    if mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")
    keras.utils.set_random_seed(seed)

    steps_per_epoch = 50
    epochs = max(2, steps // steps_per_epoch)
    n_classes, per_class = 64, (steps_per_epoch * batch) // 64
    x, y = _benchmark_data(n_classes, per_class, seed)

    model = build_poc_cnn()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class _Timer(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.times: list[float] = []

        def on_epoch_begin(self, epoch, logs=None):
            self._t0 = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            self.times.append(time.perf_counter() - self._t0)

    timer = _Timer()
    hist = model.fit(x, y, batch_size=batch, epochs=epochs, shuffle=True, verbose=2, callbacks=[timer])
    losses = [float(v) for v in hist.history["loss"]]
    steady = timer.times[1:]  # a 1ª época inclui a compilação do grafo
    steps_per_s = steps_per_epoch * len(steady) / sum(steady)
    eval_loss, eval_acc = model.evaluate(x, y, batch_size=batch, verbose=0)

    result = {
        "device_requested": device,
        "device_used": used,
        "mixed_precision": mixed_precision,
        "policy": keras.mixed_precision.global_policy().name,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "batch": batch,
        "input_shape": [150, 150, 1],
        "steps_total": epochs * steps_per_epoch,
        "epoch_seconds": [round(t, 3) for t in timer.times],
        "steps_per_s": round(steps_per_s, 2),
        "ms_per_step": round(1000.0 / steps_per_s, 2),
        "loss_per_epoch": [round(v, 4) for v in losses],
        "loss_finite": bool(np.all(np.isfinite(losses)) and np.isfinite(eval_loss)),
        "loss_decreasing": bool(losses[-1] < losses[0]),
        "eval_loss_inference_mode": round(float(eval_loss), 4),
        "eval_accuracy_inference_mode": round(float(eval_acc), 4),
    }

    probe = x[:64]
    if ref_save:
        ref = Path(ref_save)
        ref.mkdir(parents=True, exist_ok=True)
        model.save_weights(ref / "ref.weights.h5")
        np.save(ref / "ref_pred.npy", model.predict(probe, batch_size=batch, verbose=0))
        result["ref_saved_to"] = str(ref)
    if ref_compare:
        ref = Path(ref_compare)
        model.load_weights(ref / "ref.weights.h5")
        pred = model.predict(probe, batch_size=batch, verbose=0)
        expected = np.load(ref / "ref_pred.npy")
        result["ref_max_abs_diff"] = float(np.max(np.abs(pred - expected)))
        result["ref_argmax_agreement"] = float(np.mean(pred.argmax(1) == expected.argmax(1)))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Relatório do ambiente (hardware, SO e bibliotecas) em JSON.")
    parser.add_argument("--output", "-o", type=Path, default=None, help="arquivo JSON de saída (padrão: stdout)")
    parser.add_argument("--no-tensorflow", action="store_true", help="não importa o TensorFlow para o relatório")
    parser.add_argument("--benchmark", action="store_true", help="executa o benchmark da CNN da prova de conceito")
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto", help="dispositivo do benchmark")
    parser.add_argument("--steps", type=int, default=300, help="número de passos de treino do benchmark")
    parser.add_argument("--batch", type=int, default=32, help="tamanho do lote do benchmark")
    parser.add_argument("--mixed-precision", action="store_true", help="usa a política mixed_float16 no benchmark")
    parser.add_argument("--seed", type=int, default=1234, help="semente do benchmark")
    parser.add_argument("--ref-save", default=None, help="diretório para gravar pesos/predições de referência")
    parser.add_argument("--ref-compare", default=None, help="diretório com a referência para comparar predições")
    args = parser.parse_args(argv)

    if args.benchmark:
        payload = {
            "benchmark": run_benchmark(
                device=args.device,
                steps=args.steps,
                batch=args.batch,
                mixed_precision=args.mixed_precision,
                seed=args.seed,
                ref_save=args.ref_save,
                ref_compare=args.ref_compare,
            ),
            "hardware": hardware_info(),
            "os": os_info(),
            "python": python_info(),
        }
    else:
        payload = collect(include_tensorflow=not args.no_tensorflow)

    if args.output:
        write_report(args.output, payload)
        print(f"Relatório gravado em {args.output}")
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
