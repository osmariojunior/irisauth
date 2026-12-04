"""Testes da linha de comando do MVP (``python -m irisauth.mvp.cli``).

A primeira parte roda no próprio processo, sem cadeia e sem TensorFlow. O teste de
ponta a ponta executa os comandos como PROCESSOS separados, com um modelo Keras
minúsculo de pesos aleatórios (não treinado) e um nó Hardhat real na porta 8546, do
``up`` ao ``down``; é pulado, com o motivo, se o Hardhat não estiver instalado ou a
porta estiver ocupada.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from test_e2_support import PORT, chain_skip_reason, write_fabricated_profile

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg(tmp_path_factory, smoke_cfg_path):
    from irisauth.config import load_config

    return load_config(write_fabricated_profile(tmp_path_factory.mktemp("cli"), smoke_cfg_path))


def run_cli(cfg, *args: str, check: bool = True, timeout: float = 300.0) -> subprocess.CompletedProcess:
    env = dict(os.environ, IRISAUTH_DEVICE="cpu", TF_CPP_MIN_LOG_LEVEL="3")
    done = subprocess.run(
        [sys.executable, "-m", "irisauth.mvp.cli", "--config", str(cfg.config_path), *args],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=timeout,
    )
    if check and done.returncode != 0:
        raise AssertionError(f"comando {args} falhou ({done.returncode}):\n{done.stdout}\n{done.stderr}")
    return done


# ---------------------------------------------------------------------------- sem cadeia
def test_help_lists_all_commands(capsys):
    from irisauth.mvp import cli

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    text = capsys.readouterr().out
    for command in ("calibrate", "node", "up", "down", "status", "enroll", "verify", "revoke", "reissue", "audit", "demo"):
        assert command in text


def test_calibrate_command_runs_without_tensorflow(cfg, capsys):
    from irisauth.data import e1_dir
    from irisauth.mvp import cli
    from irisauth.mvp.thresholds import thresholds_path

    assert cli.main(["--config", str(cfg.config_path), "calibrate"]) == 0  # padrão: e2.mvp.fold = 0
    captured = capsys.readouterr()
    assert "Fold 0" in captured.out and "Fold 1" not in captured.out
    assert "cenário stolen" in captured.out and "fmr_0.001 = 0," in captured.out
    assert "SINTÉTICOS" in captured.err  # aviso de perfil de fumaça
    assert thresholds_path(e1_dir(cfg, 0)).is_file()
    assert cli.main(["--config", str(cfg.config_path), "calibrate", "--all-folds"]) == 0
    assert "Fold 0" in (out := capsys.readouterr().out) and "Fold 1" in out
    assert thresholds_path(e1_dir(cfg, 1)).is_file()
    # Uma SEMENTE no lugar do índice do fold é recusada com mensagem clara.
    assert cli.main(["--config", str(cfg.config_path), "--fold", "11", "calibrate"]) == 1
    assert "fold 11 fora do protocolo" in capsys.readouterr().err


def test_event_lines_show_holder_fields():
    from irisauth.mvp import cli

    zero = "0x" + "00" * 20
    holder = "0x" + "ab" * 20
    registered = {"event": "Registered", "block_number": 3, "version": 1, "template_hash": "0x" + "11" * 32,
                  "holder": zero}
    assert "titular=nenhum" in cli._event_line(registered)
    assert f"titular={holder}" in cli._event_line(dict(registered, holder=holder))
    revoked = {"event": "Revoked", "block_number": 4, "version": 1, "template_hash": "0x" + "11" * 32,
               "by_holder": True}
    assert "pelo titular=sim" in cli._event_line(revoked)
    assert "pelo titular=não" in cli._event_line(dict(revoked, by_holder=False))
    # Eventos sem os campos novos (cliente antigo) continuam legíveis.
    assert "titular" not in cli._event_line({k: v for k, v in registered.items() if k != "holder"})
    assert cli._holder_text(None) == "nenhum" and cli._holder_text(zero) == "nenhum"


def test_commands_without_a_node_explain_how_to_start_one(cfg, capsys):
    from irisauth.chain import node as chain_node
    from irisauth.mvp import cli

    if chain_node.port_in_use(chain_node.DEFAULT_HOST, PORT):
        pytest.skip(f"porta {PORT} ocupada por outro processo")
    base = ["--config", str(cfg.config_path)]
    assert cli.main(base + ["status"]) == 0
    assert "fora do ar" in capsys.readouterr().out
    assert cli.main(base + ["audit", "--user", "alguem"]) == 1
    message = capsys.readouterr().err
    assert "nenhum nó EVM respondendo" in message and " up" in message
    assert cli.main(base + ["down"]) == 0
    assert "Não havia nó" in capsys.readouterr().out


def test_token_files_are_private_and_never_overwritten(tmp_path):
    from argparse import Namespace

    from irisauth.mvp import cli

    token = bytes(range(32))
    path = tmp_path / "pasta" / "usuario.token"
    cli._write_token(path, token)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and path.read_text().strip() == token.hex()
    with pytest.raises(RuntimeError, match="já existe"):
        cli._write_token(path, token)
    assert cli._read_token(Namespace(token=None, token_file=str(path))) == token
    assert cli._read_token(Namespace(token="0x" + token.hex(), token_file=None)) == token
    with pytest.raises(ValueError, match="32 bytes"):
        cli._read_token(Namespace(token="abcd", token_file=None))
    with pytest.raises(ValueError, match="hexadecimal"):
        cli._read_token(Namespace(token="zz", token_file=None))
    with pytest.raises(ValueError, match="--token"):
        cli._read_token(Namespace(token=None, token_file=None))
    with pytest.raises(FileNotFoundError):
        cli._read_token(Namespace(token=None, token_file=str(tmp_path / "nao-existe")))


def test_missing_image_is_a_clean_error(cfg, capsys):
    from irisauth.mvp import cli

    code = cli.main(["--config", str(cfg.config_path), "verify", "--user", "u", "--image", "/nao/existe.jpg",
                     "--token", "00" * 32])
    assert code == 1 and "imagem não encontrada" in capsys.readouterr().err


# ---------------------------------------------------------------------------- ponta a ponta
_BUILD_MODEL = textwrap.dedent(
    """
    import sys, keras
    keras.utils.set_random_seed(7)
    inputs = keras.Input((150, 150, 1))
    x = keras.layers.Conv2D(4, 5, strides=4, activation="tanh")(inputs)
    x = keras.layers.Conv2D(8, 3, strides=2, activation="tanh")(x)
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dense(64)(x)
    outputs = keras.layers.UnitNormalization()(x)
    keras.Model(inputs, outputs).save(sys.argv[1])
    """
)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """Modelo Keras minúsculo, de pesos aleatórios, salvo por um processo separado."""
    directory = tmp_path_factory.mktemp("modelo_cli")
    env = dict(os.environ, IRISAUTH_DEVICE="cpu", TF_CPP_MIN_LOG_LEVEL="3", CUDA_VISIBLE_DEVICES="")
    done = subprocess.run([sys.executable, "-c", _BUILD_MODEL, str(directory / "model.keras")],
                          env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    sha = hashlib.sha256((directory / "model.keras").read_bytes()).hexdigest()
    (directory / "model_meta.json").write_text(json.dumps({
        # ``fold`` é exigido por load_embedder (metadados do esquema atual); --model-dir dispensa a
        # conferência contra a partição, então não há fingerprint_payload aqui.
        "fold": 0, "model_sha256": sha, "embedding_dim": 64, "synthetic_data": True, "thresholds": {},
        "preprocess": {"height": 150, "width": 150, "pad_value": 255},
    }), encoding="utf-8")
    return directory


def test_cli_end_to_end_with_a_real_node(cfg, model_dir, tmp_path):
    reason = chain_skip_reason()
    if reason:
        pytest.skip(reason)
    from irisauth.chain import node as chain_node
    from irisauth.data import image_path, load_manifest
    from irisauth.mvp import runtime
    from irisauth.protection.settings import key_file_path, store_path

    manifest = load_manifest(cfg, "thousand")
    image = str(image_path(cfg, manifest["rel_path"].iloc[0]))
    common = ("--model-dir", str(model_dir), "--threshold", "0.9")
    token_1, token_2 = tmp_path / "t1.token", tmp_path / "t2.token"
    try:
        up = json.loads(run_cli(cfg, "--json", "up").stdout)
        assert up["rpc_url"] == f"http://127.0.0.1:{PORT}" and up["contract"].startswith("0x")
        assert chain_node.rpc_alive(up["rpc_url"]) and runtime.deployment_file(cfg).is_file()
        again = json.loads(run_cli(cfg, "--json", "up").stdout)  # idempotente: reaproveita o nó
        assert again["pid"] == up["pid"] and again["contract"] == up["contract"]

        enrolled = json.loads(run_cli(cfg, *common, "--json", "enroll", "--image", image,
                                      "--token-file", str(token_1)).stdout)
        user = enrolled["pseudonymous_id"]
        assert len(user) == 32 and enrolled["version"] == 1 and enrolled["chain"]["gas_used"] > 21000
        assert "token" not in enrolled and enrolled["token_file"] == str(token_1)
        assert stat.S_IMODE(token_1.stat().st_mode) == 0o600 and len(token_1.read_text().strip()) == 64
        assert enrolled["timings"]["embedding_ms"] > 0 and enrolled["timings"]["chain_ms"] > 0

        ok = run_cli(cfg, *common, "verify", "--user", user, "--image", image, "--token-file", str(token_1))
        assert ok.returncode == 0 and "Verificação ACEITA" in ok.stdout and "Cadeia: transação 0x" in ok.stdout
        assert "SINTÉTICOS" in ok.stderr

        wrong = run_cli(cfg, *common, "--json", "verify", "--user", user, "--image", image,
                        "--token", "ab" * 32, check=False)
        assert wrong.returncode == 2
        rejected = json.loads(wrong.stdout)
        assert rejected["accepted"] is False and rejected["reason"] == "biometric_mismatch" and rejected["score"] < 0.9

        duplicate = run_cli(cfg, *common, "enroll", "--user", user, "--image", image, check=False)
        assert duplicate.returncode == 1 and "já está registrado" in duplicate.stderr

        revoked = run_cli(cfg, *common, "revoke", "--user", user)
        assert "Template revogado (versão 1)" in revoked.stdout and "1 registro(s) apagado(s)" in revoked.stdout
        after = run_cli(cfg, *common, "verify", "--user", user, "--image", image, "--token-file", str(token_1),
                        check=False)
        assert after.returncode == 2 and "revogado" in after.stdout

        reissued = run_cli(cfg, *common, "reissue", "--user", user, "--image", image, "--token-file", str(token_2))
        assert "versão 1 -> 2" in reissued.stdout and token_2.read_text() != token_1.read_text()
        new = run_cli(cfg, *common, "verify", "--user", user, "--image", image, "--token-file", str(token_2))
        assert "Verificação ACEITA" in new.stdout
        old = run_cli(cfg, *common, "verify", "--user", user, "--image", image, "--token-file", str(token_1),
                      check=False)
        assert old.returncode == 2

        audit = json.loads(run_cli(cfg, "--json", "audit", "--user", user).stdout)
        assert [e["event"] for e in audit["events"]] == [
            "Registered", "VerificationLogged", "VerificationLogged", "Revoked", "VerificationLogged", "Reissued",
            "VerificationLogged", "VerificationLogged"]
        assert [e["accepted"] for e in audit["events"] if e["event"] == "VerificationLogged"] == [
            True, False, False, True, False]
        assert audit["record"]["status"] == "Active" and audit["record"]["version"] == 2
        assert audit["stored_versions"] == [2]
        text = run_cli(cfg, "audit", "--user", user).stdout
        assert "Trilha de auditoria (8 evento(s))" in text and "Reissued" in text
        status = run_cli(cfg, "status", "--user", user).stdout
        assert "no ar" in status and "estado Active, versão 2" in status

        # A chave e o repositório ficaram nos caminhos do perfil de teste, não no repositório do projeto.
        assert key_file_path(cfg).is_file() and str(key_file_path(cfg)).startswith(str(cfg.config_path.parent))
        assert store_path(cfg).is_file()
        blob = store_path(cfg).read_bytes()
        assert token_2.read_text().strip().encode() not in blob and bytes.fromhex(token_2.read_text().strip()) not in blob
        assert user.encode() not in blob
    finally:
        down = run_cli(cfg, "down", check=False)
    assert down.returncode == 0 and "Nó local encerrado" in down.stdout
    assert not chain_node.port_in_use(chain_node.DEFAULT_HOST, PORT), "o nó continuou no ar depois de `down`"
    assert not runtime.node_state_file(cfg).exists() and not runtime.deployment_file(cfg).exists()
