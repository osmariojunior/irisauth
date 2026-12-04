"""Partida real da aplicação sem navegador: servidor, rota de saúde, execução do script e encerramento.

O lançador (``python -m irisauth.app``) é executado como um processo separado, na porta
8501, com um perfil fabricado e sem nó. O teste espera a rota ``/_stcore/health``, pede a
página, usa a verificação de script do próprio Streamlit para confirmar que o script da
aplicação roda sem erro dentro do servidor real e encerra tudo com SIGTERM. É pulado, com
o motivo, se a porta estiver ocupada.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from test_app_support import APP_PORT, NODE_PORT, REPO_ROOT, write_app_profile

HOST = "127.0.0.1"
STARTUP_TIMEOUT_S = 240.0  # a máquina pode estar muito carregada por outros trabalhos


def _get(path: str, timeout: float = 90.0) -> tuple[int, str]:
    """GET na aplicação: ``(código HTTP, corpo)``; erros HTTP viram o código correspondente."""
    try:
        with urllib.request.urlopen(f"http://{HOST}:{APP_PORT}{path}", timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def _stop(process: subprocess.Popen, sig: int = signal.SIGTERM, timeout: float = 60.0) -> int:
    """Envia o sinal ao lançador e espera o fim; mata o grupo inteiro se ele não sair."""
    if process.poll() is None:
        process.send_signal(sig)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        process.wait(timeout=30)
        raise AssertionError("o lançador não encerrou com o sinal e precisou ser morto") from None


def test_server_starts_serves_the_app_and_stops_cleanly(tmp_path_factory, smoke_cfg_path):
    from irisauth.app.launcher import health_url, wait_for_health
    from irisauth.chain import node as chain_node

    if chain_node.port_in_use(HOST, APP_PORT):
        pytest.skip(f"porta {APP_PORT} ocupada por outro processo")
    base = tmp_path_factory.mktemp("app_launch")
    # Sem pré-carga da rede: o "modelo" do perfil fabricado não é um arquivo Keras de verdade.
    config = write_app_profile(base, smoke_cfg_path, app={"preload_model": False})
    log_path = base / "servidor.log"
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3", IRISAUTH_DEVICE="cpu")
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "irisauth.app", "--config", str(config), "--port", str(APP_PORT),
             "--node-port", str(NODE_PORT), "--headless",
             "--streamlit-option", "server.scriptHealthCheckEnabled=true"],
            cwd=REPO_ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        ready = wait_for_health(health_url(HOST, APP_PORT), STARTUP_TIMEOUT_S, process)
        assert ready, f"o servidor não ficou pronto:\n{log_path.read_text(encoding='utf-8', errors='replace')[-3000:]}"

        status, body = _get("/_stcore/health")
        assert status == 200 and body.strip() == "ok"
        status, page = _get("/")
        assert status == 200 and "<html" in page.lower() and "streamlit" in page.lower()

        # O script da aplicação roda sem exceção dentro do servidor real (sem nó: só a página inicial).
        for attempt in range(3):
            status, body = _get("/_stcore/script-health-check", timeout=120.0)
            if status == 200 or body.strip() != "timeout":
                break
            time.sleep(1.0)  # máquina carregada: as importações já feitas tornam a nova tentativa rápida
        assert (status, body.strip()) == (200, "ok"), (
            f"o script da aplicação falhou no servidor ({status}: {body!r}):\n"
            f"{log_path.read_text(encoding='utf-8', errors='replace')[-3000:]}"
        )
        assert process.poll() is None, "o servidor terminou sozinho"
    finally:
        code = _stop(process)
    assert code == 0, f"código de saída {code}:\n{log_path.read_text(encoding='utf-8', errors='replace')[-2000:]}"
    deadline = time.monotonic() + 15.0
    while chain_node.port_in_use(HOST, APP_PORT) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not chain_node.port_in_use(HOST, APP_PORT), "a porta da aplicação continuou ocupada depois do encerramento"
    text = log_path.read_text(encoding="utf-8", errors="replace")
    assert f"Aplicação no ar em http://{HOST}:{APP_PORT}" in text and "Encerrando a aplicação." in text
    assert "Traceback" not in text, text[-3000:]
    # O servidor escuta só na máquina local e não envia telemetria.
    assert f"{HOST}:{APP_PORT}" in text and "0.0.0.0" not in text


def test_launcher_refuses_a_busy_port(tmp_path_factory, smoke_cfg_path, capsys):
    import socket

    from irisauth.app import launcher

    config = write_app_profile(tmp_path_factory.mktemp("app_busy"), smoke_cfg_path)
    with socket.socket() as busy:
        busy.bind((HOST, 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        assert launcher.main(["--config", str(config), "--port", str(port), "--headless"]) == 1
    assert f"a porta {port} já está em uso" in capsys.readouterr().err


def test_demo_script_is_valid_and_documents_itself():
    script = REPO_ROOT / "scripts" / "run_demo.sh"
    assert script.is_file() and os.access(script, os.X_OK), "scripts/run_demo.sh precisa ser executável"
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True).returncode == 0
    shown = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True, timeout=60)
    assert shown.returncode == 0
    for piece in ("scripts/run_demo.sh [smoke|full]", "8547", "8501", "SINTÉTICOS", "IRISAUTH_DEMO_HEADLESS"):
        assert piece in shown.stdout, piece
    assert "scripts/run_demo.sh CAMINHO/perfil.yaml" in shown.stdout and "IRISAUTH_DEMO_DRY_RUN" in shown.stdout
    wrong = subprocess.run(["bash", str(script), "producao"], capture_output=True, text=True, timeout=60)
    assert wrong.returncode == 2 and "perfil desconhecido" in wrong.stderr
    missing = subprocess.run(["bash", str(script), "nao_existe.yaml"], capture_output=True, text=True, timeout=60)
    assert missing.returncode == 2 and "arquivo de perfil não encontrado" in missing.stderr
    text = script.read_text(encoding="utf-8")
    # O nó é sempre encerrado na saída e nada demorado roda no perfil completo sem pedido.
    assert "trap cleanup EXIT" in text and " down" in text and "irisauth.app.bootstrap" in text


def test_demo_script_accepts_a_profile_name_or_the_path_of_a_profile_file(tmp_path):
    """``smoke``/``full`` resolvem para ``configs/<perfil>.yaml``; um caminho .yaml vale como está (absoluto)."""
    import shutil

    script = REPO_ROOT / "scripts" / "run_demo.sh"
    if not (REPO_ROOT / ".venv" / "bin" / "python").is_file() or shutil.which("node") is None \
            or not (REPO_ROOT / "blockchain" / "node_modules" / ".bin" / "hardhat").is_file():
        pytest.skip("o modo de ensaio do script confere .venv, Node.js e Hardhat, e algum deles falta")
    env = {key: value for key, value in os.environ.items() if not key.startswith("IRISAUTH_DEMO_")}
    env["IRISAUTH_DEMO_DRY_RUN"] = "1"

    def dry_run(argument: str, cwd) -> str:
        done = subprocess.run(["bash", str(script), argument], capture_output=True, text=True, timeout=60,
                              cwd=cwd, env=env)
        assert done.returncode == 0, done.stderr
        return done.stdout

    for name in ("smoke", "full"):
        out = dry_run(name, tmp_path)
        config = REPO_ROOT / "configs" / f"{name}.yaml"
        assert f"Perfil: {name}\n" in out and f"Configuração: {config}\n" in out
        assert out.count(f"--config {config}") == 4  # bootstrap, up, aplicação e down

    scratch = tmp_path / "rascunho" / "perfil_rascunho.yaml"
    scratch.parent.mkdir()
    scratch.write_text(f"_base_: {REPO_ROOT / 'configs' / 'full.yaml'}\n", encoding="utf-8")
    for argument, cwd in (("rascunho/perfil_rascunho.yaml", tmp_path), (str(scratch), REPO_ROOT)):
        out = dry_run(argument, cwd)
        assert "Perfil: perfil_rascunho\n" in out and f"Configuração: {scratch.resolve()}\n" in out
        assert out.count(f"--config {scratch.resolve()}") == 4
