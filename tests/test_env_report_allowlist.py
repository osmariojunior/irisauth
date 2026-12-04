"""Testes do despejo de ambiente de ``scripts/env_report.py``.

O relatório de ambiente é gravado ao lado dos resultados, e os resultados são versionados. Por
isso ele só pode trazer o VALOR das variáveis de uma lista de nomes exatos; das demais variáveis
com os prefixos observados, só o nome. Os testes exportam valores canário em nomes de segredo
(carteira da testnet, chave AES dos templates, variáveis de outras ferramentas) e conferem que
nenhum deles aparece em parte alguma do relatório, nem no arquivo, nem na saída padrão.

A gravação da saída é atômica (arquivo temporário e ``os.replace``): com a troca falhando, o
arquivo anterior fica intacto e nenhum temporário sobra.

O script é carregado do caminho dado em ``IRISAUTH_ENV_REPORT_UNDER_TEST`` (padrão:
``scripts/env_report.py``), para que a versão nova (``scripts/env_report.py.novo``) seja testada
antes de substituir, por ``mv``, o arquivo que o treino em curso carrega a cada chamada.

Nenhum teste lê ``secrets/``; os valores canário são fictícios e não têm formato de chave.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
UNDER_TEST_ENV = "IRISAUTH_ENV_REPORT_UNDER_TEST"

# Nomes de segredo com valores canário (fictícios). Nenhum valor pode sair no relatório.
SECRET_CANARIES = {
    "IRISAUTH_TESTNET_MNEMONIC": "canario-u0-frase-semente-7c1e",
    "IRISAUTH_TESTNET_OWNER_PRIVATE_KEY": "canario-u0-chave-da-dona-52ab",
    "IRISAUTH_TESTNET_RPC_URL": "https://canario-u0-rpc-9d04.invalid/v3/credencial",
    "IRISAUTH_TESTNET_ENV_FILE": "/canario-u0-arquivo-de-ambiente-ee31/testnet.env",
    "IRISAUTH_TEMPLATE_KEY": "canario-u0-chave-aes-dos-templates-18f6",
    "IRISAUTH_OUTRA_CHAVE": "canario-u0-outra-chave-a7d2",
    "IRISAUTH_NOME_DESCONHECIDO": "canario-u0-nome-desconhecido-4b90",
    "TF_VAR_x": "canario-u0-terraform-var-c3e8",
    "TF_TOKEN_y": "canario-u0-terraform-token-06fd",
    "OMP_CANARIO": "canario-u0-omp-61b7",
}

# Nomes de configuração (não secretos) cujo valor deve aparecer.
PUBLIC_VALUES = {
    "IRISAUTH_CODE_ID": "0123abcd-codigo-congelado",
    "IRISAUTH_CODE_DIR": "/tmp/execucoes/20261111_2300_testnet",
    "IRISAUTH_ROOT": "/tmp/raiz-do-repositorio",
    "IRISAUTH_DEVICE": "cpu",
    "TF_CPP_MIN_LOG_LEVEL": "3",
    "OMP_NUM_THREADS": "2",
}

# Nomes que a lista tem de conter (requisito da etapa de testnet e do roteiro de execução).
REQUIRED_ALLOWED = {
    "IRISAUTH_DEVICE", "IRISAUTH_ROOT", "IRISAUTH_DEBUG", "IRISAUTH_OPENIRIS_PYTHON",
    "IRISAUTH_RUN_FULL_LOG", "IRISAUTH_CODE_ID", "IRISAUTH_CODE_DIR",
    "IRISAUTH_DEMO_NODE_PORT", "IRISAUTH_DEMO_APP_PORT", "IRISAUTH_DEMO_TRAIN",
    "IRISAUTH_DEMO_HEADLESS", "IRISAUTH_DEMO_DEVICE", "IRISAUTH_DEMO_SEED",
    "IRISAUTH_APP_CONFIG", "IRISAUTH_APP_NODE_PORT", "IRISAUTH_APP_DEVICE", "IRISAUTH_APP_SEED",
    "IRISAUTH_APP_OPERATING_POINT", "TF_CPP_MIN_LOG_LEVEL", "OMP_NUM_THREADS",
}

SECRET_FRAGMENTS = (
    "KEY", "SECRET", "MNEMONIC", "TOKEN", "PASSWORD", "PRIVATE", "CREDENTIAL", "RPC_URL", "CHAVE", "SENHA", "SEGREDO",
)


def script_path() -> Path:
    """Caminho do script em teste (variável de ambiente ou o arquivo vivo)."""
    value = os.environ.get(UNDER_TEST_ENV)
    if not value:
        return REPO_ROOT / "scripts" / "env_report.py"
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_script() -> types.ModuleType:
    """Carrega o script pelo código-fonte, com qualquer extensão e sem gravar ``__pycache__``."""
    path = script_path()
    module = types.ModuleType("env_report_em_teste")
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)  # noqa: S102
    return module


@pytest.fixture()
def env_report() -> types.ModuleType:
    """Módulo recém-carregado do script em teste (cópia nova a cada teste)."""
    return load_script()


@pytest.fixture()
def canary_env(monkeypatch) -> dict[str, str]:
    """Ambiente com os canários de segredo e os valores públicos; devolve os canários."""
    for name in list(os.environ):
        if name.startswith(("IRISAUTH_", "TF_", "OMP_")) and name != UNDER_TEST_ENV:
            monkeypatch.delenv(name)
    for name, value in {**SECRET_CANARIES, **PUBLIC_VALUES}.items():
        monkeypatch.setenv(name, value)
    return dict(SECRET_CANARIES)


def assert_no_canary(text: str) -> None:
    for name, value in SECRET_CANARIES.items():
        assert value not in text, f"o valor de {name} vazou"
    assert "canario-u0" not in text


def tmp_leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.endswith(".tmp"))


# ---------------------------------------------------------------------------
# A lista de nomes
# ---------------------------------------------------------------------------

def test_script_under_test_exists():
    assert script_path().is_file(), f"script em teste não encontrado: {script_path()}"


def test_allowlist_has_exact_public_names(env_report):
    allowed = set(env_report.ENV_ALLOWED)
    assert REQUIRED_ALLOWED <= allowed, f"faltam na lista: {sorted(REQUIRED_ALLOWED - allowed)}"
    assert len(allowed) == len(env_report.ENV_ALLOWED), "nome repetido na lista"
    for name in allowed:
        # Nomes exatos: nada de curinga, espaço ou prefixo solto.
        assert name == name.strip() and name.replace("_", "").isalnum(), name
        assert not name.endswith("_"), f"{name} parece um prefixo, não um nome"
        assert name.startswith(tuple(env_report.ENV_PREFIXES)), name


def test_allowlist_has_no_secret_name(env_report):
    for name in env_report.ENV_ALLOWED:
        assert not name.startswith("IRISAUTH_TESTNET_"), f"{name}: variável da carteira da testnet na lista"
        assert name != "IRISAUTH_TEMPLATE_KEY"
        assert not any(fragment in name.upper() for fragment in SECRET_FRAGMENTS), f"{name} tem nome de segredo"
        assert env_report.env_value_allowed(name)
    for name in SECRET_CANARIES:
        assert not env_report.env_value_allowed(name), name


def test_environment_variables_keeps_only_allowed_values(env_report):
    environ = {**SECRET_CANARIES, **PUBLIC_VALUES, "PATH": "/usr/bin", "HOME": "/casa", "IRIS_MINING": "auto"}
    values, omitted = env_report.environment_variables(environ)
    assert values == PUBLIC_VALUES
    assert list(values) == sorted(values)
    # Os omitidos aparecem só pelo nome, em ordem; variáveis de outros prefixos ficam de fora.
    assert omitted == sorted(SECRET_CANARIES)
    assert_no_canary(json.dumps([values, omitted], ensure_ascii=False))


def test_environment_variables_reads_process_environment(env_report, canary_env):
    values, omitted = env_report.environment_variables()
    expected_values = dict(PUBLIC_VALUES)
    expected_omitted = set(canary_env)
    if UNDER_TEST_ENV in os.environ:  # a variável do próprio teste é omitida por nome
        expected_omitted.add(UNDER_TEST_ENV)
    assert values == expected_values
    assert set(omitted) == expected_omitted


def test_name_matching_is_exact_not_by_prefix_or_case(env_report):
    environ = {
        "IRISAUTH_DEVICE": "gpu",
        "IRISAUTH_DEVICE_EXTRA": "canario-u0-sufixo",
        "irisauth_device": "canario-u0-minusculas",
        "IRISAUTH_CODE_ID_BACKUP": "canario-u0-copia",
        "XIRISAUTH_DEVICE": "fora-do-prefixo",
    }
    values, omitted = env_report.environment_variables(environ)
    assert values == {"IRISAUTH_DEVICE": "gpu"}
    assert omitted == ["IRISAUTH_CODE_ID_BACKUP", "IRISAUTH_DEVICE_EXTRA"]


def test_second_barrier_blocks_secret_names_even_if_listed(env_report, monkeypatch):
    """Um nome de segredo acrescentado à lista por engano continua sem o valor gravado."""
    wrongly_listed = tuple(env_report.ENV_ALLOWED) + tuple(SECRET_CANARIES)
    monkeypatch.setattr(env_report, "ENV_ALLOWED", wrongly_listed)
    values, omitted = env_report.environment_variables({**SECRET_CANARIES, **PUBLIC_VALUES})
    blocked = {
        "IRISAUTH_TESTNET_MNEMONIC", "IRISAUTH_TESTNET_OWNER_PRIVATE_KEY", "IRISAUTH_TESTNET_RPC_URL",
        "IRISAUTH_TESTNET_ENV_FILE", "IRISAUTH_TEMPLATE_KEY", "IRISAUTH_OUTRA_CHAVE", "TF_TOKEN_y",
    }
    assert blocked.isdisjoint(values)
    assert blocked <= set(omitted)
    for name in blocked:
        assert SECRET_CANARIES[name] not in json.dumps(values, ensure_ascii=False)


# ---------------------------------------------------------------------------
# O relatório completo
# ---------------------------------------------------------------------------

def test_collect_never_dumps_secret_values(env_report, canary_env):
    report = env_report.collect(include_tensorflow=False)
    env = report["env"]
    for name, value in canary_env.items():
        assert name not in env
        assert value not in env.values()
    assert env["IRISAUTH_CODE_ID"] == PUBLIC_VALUES["IRISAUTH_CODE_ID"]
    assert env["IRISAUTH_CODE_DIR"] == PUBLIC_VALUES["IRISAUTH_CODE_DIR"]
    assert env == PUBLIC_VALUES
    # Os omitidos aparecem só por nome.
    omitted = report["env_omitted"]
    assert all(isinstance(name, str) for name in omitted)
    assert set(canary_env) <= set(omitted)
    assert set(omitted).isdisjoint(env)
    # Nenhum canário em parte alguma do relatório (não só no campo "env").
    assert_no_canary(json.dumps(report, ensure_ascii=False))
    # O restante do relatório continua lá.
    for section in ("generated_at", "project_root", "hardware", "os", "python", "packages", "tools", "git"):
        assert section in report
    assert "tensorflow" not in report


def test_cli_stdout_has_no_secret_value(canary_env):
    """O script rodado como programa, com os canários no ambiente, não os imprime."""
    env = {k: v for k, v in os.environ.items() if k != UNDER_TEST_ENV}
    proc = subprocess.run(
        [sys.executable, "-B", str(script_path()), "--no-tensorflow"],
        capture_output=True, text=True, timeout=120, env=env, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    assert_no_canary(proc.stdout)
    assert_no_canary(proc.stderr)
    report = json.loads(proc.stdout)
    assert report["env"] == PUBLIC_VALUES
    assert report["env_omitted"] == sorted(canary_env)


# ---------------------------------------------------------------------------
# Gravação atômica da saída
# ---------------------------------------------------------------------------

def fake_collect(include_tensorflow: bool = True) -> dict:
    return {"generated_at": "2026-11-11T00:00:00+00:00", "acentuação": "relatório novo", "n": 2}


def test_output_file_is_written_and_has_no_secret(env_report, canary_env, tmp_path, capsys):
    out = tmp_path / "sub" / "pasta" / "env.json"
    assert env_report.main(["--no-tensorflow", "--output", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert_no_canary(text)
    report = json.loads(text)
    assert report["env"] == PUBLIC_VALUES
    assert set(canary_env) <= set(report["env_omitted"])
    assert tmp_leftovers(out.parent) == []
    assert_no_canary(capsys.readouterr().out)


def test_output_replaces_previous_file_and_keeps_its_mode(env_report, tmp_path, monkeypatch):
    monkeypatch.setattr(env_report, "collect", fake_collect)
    out = tmp_path / "env.json"
    out.write_text('{"antigo": true}\n', encoding="utf-8")
    os.chmod(out, 0o640)
    assert env_report.main(["--output", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == fake_collect()
    assert "relatório novo" in out.read_text(encoding="utf-8")  # ensure_ascii=False preservado
    assert (out.stat().st_mode & 0o777) == 0o640
    assert tmp_leftovers(tmp_path) == []


def test_new_output_file_gets_default_mode(env_report, tmp_path):
    out = tmp_path / "novo.json"
    env_report.write_report(out, {"a": 1})
    assert out.read_text(encoding="utf-8") == '{\n  "a": 1\n}\n'
    assert (out.stat().st_mode & 0o777) == 0o644


def test_failed_replace_keeps_previous_file_intact(env_report, tmp_path, monkeypatch):
    """Falha simulada na troca: o arquivo anterior fica igual e o temporário é apagado."""
    monkeypatch.setattr(env_report, "collect", fake_collect)
    out = tmp_path / "env.json"
    previous = b'{"antigo": "conte\xc3\xbado anterior"}\n'
    out.write_bytes(previous)
    calls = []

    def failing_replace(src, dst):
        calls.append((str(src), str(dst)))
        # O temporário já está completo e na mesma pasta quando a troca é pedida.
        assert Path(src).parent == out.parent and Path(src).name != out.name
        assert json.loads(Path(src).read_text(encoding="utf-8")) == fake_collect()
        raise OSError("falha simulada na troca")

    monkeypatch.setattr(env_report.os, "replace", failing_replace)
    with pytest.raises(OSError, match="falha simulada na troca"):
        env_report.main(["--output", str(out)])
    assert len(calls) == 1 and calls[0][1] == str(out)
    assert out.read_bytes() == previous
    assert tmp_leftovers(tmp_path) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["env.json"]


def test_failed_write_keeps_previous_file_intact(env_report, tmp_path, monkeypatch):
    """Falha antes da troca (descarga no disco): mesmo resultado, e a troca nem é tentada."""
    out = tmp_path / "env.json"
    previous = b'{"antigo": 1}\n'
    out.write_bytes(previous)
    replaced = []
    real_replace = os.replace

    def failing_fsync(fd):
        raise OSError("falha simulada na descarga")

    def spy_replace(src, dst):
        replaced.append(dst)
        return real_replace(src, dst)

    monkeypatch.setattr(env_report.os, "fsync", failing_fsync)
    monkeypatch.setattr(env_report.os, "replace", spy_replace)
    with pytest.raises(OSError, match="falha simulada na descarga"):
        env_report.write_report(out, {"novo": True})
    assert replaced == []
    assert out.read_bytes() == previous
    assert sorted(p.name for p in tmp_path.iterdir()) == ["env.json"]


def test_unserializable_payload_does_not_touch_previous_file(env_report, tmp_path):
    out = tmp_path / "env.json"
    out.write_text("anterior\n", encoding="utf-8")
    with pytest.raises(TypeError):
        env_report.write_report(out, {"x": object()})
    assert out.read_text(encoding="utf-8") == "anterior\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["env.json"]
