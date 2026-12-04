# irisauth: atalhos de montagem, teste e execução.
#
#   make help          lista os alvos
#   make setup         monta os dois ambientes Python e o projeto Hardhat (idempotente)
#   make test          suíte completa (pytest + testes do contrato)
#   make smoke         verificação de ponta a ponta com dados SINTÉTICOS, a partir de um estado limpo
#                      (IRISAUTH_DEVICE=cpu make smoke: tudo em CPU, inclusive o treino)
#   make demo          protótipo de demonstração (perfil de fumaça)
#   make full-train FOLDS=0 FROZEN=execucoes/<cópia> BG=1   treino real de um fold (só o treino)
#   make full-status   situação do experimento com os dados reais
#
# A repetição é o FOLD da validação cruzada 5-fold por indivíduo (índices 0 a 4).
# Variáveis: FOLDS="0 1" (limita os folds dos alvos full-*; índices, não sementes),
# FROZEN=execucoes/<cópia> (código congelado, scripts/run_frozen.sh), BG=1 (segundo plano),
# ARGS="..." (argumentos extras repassados ao script ou ao pytest),
# PYTHON311 / PYTHON310 (interpretadores usados para CRIAR os ambientes, se ainda não existirem).
#
# Documentação: README.md e data/README.md.

SHELL := /bin/bash
.DEFAULT_GOAL := help

VENV := .venv
PY := $(VENV)/bin/python
VENV_OPENIRIS := .venv-openiris
PY_OPENIRIS := $(VENV_OPENIRIS)/bin/python
OPENIRIS_VERSION := 1.11.2

# Interpretadores para criar os ambientes (só são usados se o ambiente ainda não existe).
PYTHON311 ?= $(firstword $(wildcard $(HOME)/.pyenv/versions/3.11.*/bin/python3.11) $(shell command -v python3.11 2>/dev/null))
PYTHON310 ?= $(firstword $(wildcard /Library/Frameworks/Python.framework/Versions/3.10/bin/python3.10) $(wildcard $(HOME)/.pyenv/versions/3.10.*/bin/python3.10) $(shell command -v python3.10 2>/dev/null))

FOLDS ?=
FROZEN ?=
BG ?=
ARGS ?=
PROFILE ?= smoke

ifneq ($(strip $(SEEDS)),)
$(error SEEDS não existe mais: a repetição é o fold. Use FOLDS="0 1" (índices dos folds, não as sementes))
endif

RUN_FULL = scripts/run_full.sh $(1) $(if $(strip $(FOLDS)),--folds $(FOLDS)) $(if $(strip $(FROZEN)),--frozen $(FROZEN)) $(if $(strip $(BG)),--background) $(ARGS)

# Lista "pacote==versão" de um arquivo de congelamento, sem comentários nem linhas vazias.
lock_lines = grep -v '^[[:space:]]*\#' $(1) | grep -v '^[[:space:]]*$$' | sort -f

.PHONY: help setup setup-python setup-openiris setup-node check-env test test-python test-contract \
        test-chain smoke smoke-resume demo demo-full gas-report env-report \
        full-status full-train full-prepare full-pilot full-extract full-e1 full-e2 full-e3 full-analysis full-all full-stop

help: ## lista os alvos disponíveis
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-16s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo
	@echo "  Variáveis: FOLDS=\"0 1\" (índices dos folds)  FROZEN=execucoes/<cópia>  BG=1 (segundo plano)  ARGS=\"...\"  PROFILE=smoke|full (env-report)"

# ----------------------------------------------------------------------------------------------
# Montagem (idempotente: o que já está instalado e confere com os arquivos de versões é mantido)
# ----------------------------------------------------------------------------------------------

setup: setup-python setup-openiris setup-node check-env ## monta .venv, .venv-openiris e blockchain/node_modules

setup-python: ## ambiente principal .venv (Python 3.11, TensorFlow/Keras; irisauth em modo editável)
	@if [ ! -x $(PY) ]; then \
	  [ -n "$(PYTHON311)" ] || { echo "ERRO: Python 3.11 não encontrado; informe PYTHON311=/caminho/python3.11"; exit 1; }; \
	  echo ">> criando $(VENV) com $(PYTHON311)"; \
	  "$(PYTHON311)" -m venv $(VENV) || exit 1; \
	fi
	@if diff -q <($(PY) -m pip freeze --exclude-editable 2>/dev/null | sort -f) <($(call lock_lines,requirements/main.lock.txt)) >/dev/null; then \
	  echo ">> $(VENV): pacotes conferem com requirements/main.lock.txt (nada a instalar)"; \
	else \
	  echo ">> $(VENV): instalando requirements/main.lock.txt"; \
	  $(PY) -m pip install --no-cache-dir -r requirements/main.lock.txt || exit 1; \
	fi
	@if $(PY) -c "import pathlib, irisauth; raise SystemExit(0 if pathlib.Path('src').resolve() in pathlib.Path(irisauth.__file__).resolve().parents else 1)" 2>/dev/null; then \
	  echo ">> $(VENV): pacote irisauth já instalado em modo editável"; \
	else \
	  echo ">> $(VENV): instalando o pacote irisauth em modo editável"; \
	  $(PY) -m pip install --no-cache-dir -e . --no-deps || exit 1; \
	fi

setup-openiris: ## ambiente do baseline .venv-openiris (Python 3.10, open-iris)
	@if [ ! -x $(PY_OPENIRIS) ]; then \
	  [ -n "$(PYTHON310)" ] || { echo "ERRO: Python 3.10 não encontrado; informe PYTHON310=/caminho/python3.10"; exit 1; }; \
	  echo ">> criando $(VENV_OPENIRIS) com $(PYTHON310)"; \
	  "$(PYTHON310)" -m venv $(VENV_OPENIRIS) || exit 1; \
	  $(PY_OPENIRIS) -m pip install --no-cache-dir --upgrade pip || exit 1; \
	fi
	@if diff -q <($(PY_OPENIRIS) -m pip freeze 2>/dev/null | sort -f) <($(call lock_lines,requirements/openiris.lock.txt)) >/dev/null; then \
	  echo ">> $(VENV_OPENIRIS): pacotes conferem com requirements/openiris.lock.txt (nada a instalar)"; \
	else \
	  echo ">> $(VENV_OPENIRIS): instalando requirements/openiris.lock.txt"; \
	  $(PY_OPENIRIS) -m pip install --no-cache-dir -r requirements/openiris.lock.txt || exit 1; \
	fi
	@$(PY_OPENIRIS) -c "import iris; assert iris.__version__ == '$(OPENIRIS_VERSION)', iris.__version__" \
	  || { echo "ERRO: open-iris $(OPENIRIS_VERSION) não está instalado em $(VENV_OPENIRIS)"; exit 1; }

setup-node: ## projeto Hardhat: npm ci em blockchain/ (se faltar) e compilação do contrato
	@command -v node >/dev/null 2>&1 || { echo "ERRO: Node.js (>= 22.13) não encontrado no PATH"; exit 1; }
	@if [ -x blockchain/node_modules/.bin/hardhat ]; then \
	  echo ">> blockchain/node_modules já instalado (nada a instalar)"; \
	else \
	  echo ">> instalando as dependências do Hardhat (npm ci)"; \
	  cd blockchain && npm ci || exit 1; \
	fi
	@cd blockchain && npm run --silent compile

check-env: ## mostra as versões instaladas e confere a consistência dos ambientes
	@$(PY) -c "import sys, platform; print('>> .venv           Python', platform.python_version())"
	@$(PY) -c "import os; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3'); import tensorflow as tf, keras, numpy; print('>> TensorFlow', tf.__version__, '| Keras', keras.__version__, '| NumPy', numpy.__version__, '| GPU:', [g.name for g in tf.config.list_physical_devices('GPU')] or 'nenhuma')" 2>/dev/null
	@$(PY) -m pip check >/dev/null && echo ">> .venv           pip check sem conflitos"
	@$(PY_OPENIRIS) -c "import platform, iris, onnxruntime; print('>> .venv-openiris  Python', platform.python_version(), '| open-iris', iris.__version__, '| onnxruntime', onnxruntime.__version__)"
	@echo ">> Node $$(node --version) | npm $$(npm --version) | Hardhat $$(cd blockchain && node_modules/.bin/hardhat --version 2>/dev/null)"

# ----------------------------------------------------------------------------------------------
# Testes
# ----------------------------------------------------------------------------------------------

test: test-python test-contract ## suíte completa: pytest (Python) + testes do contrato (Hardhat)

test-python: ## testes Python (ARGS="tests/test_x.py -k nome" para filtrar)
	$(PY) -m pytest -o addopts= -q -W ignore -rfEs $(ARGS)

test-contract: ## testes do contrato IrisRegistry (Hardhat/mocha)
	cd blockchain && npm test

test-chain: ## testes da cadeia e da testnet com o nó Hardhat obrigatório (IRISAUTH_REQUIRE_NODE=1)
	IRISAUTH_REQUIRE_NODE=1 $(PY) -m pytest -o addopts= -q -W ignore -rfEs tests/test_env_report_allowlist.py \
	  $(wildcard tests/test_chain_*.py) $(wildcard tests/test_testnet_*.py) $(ARGS)

# ----------------------------------------------------------------------------------------------
# Perfil de fumaça (dados SINTÉTICOS: verifica o encanamento, não produz resultado)
# ----------------------------------------------------------------------------------------------

smoke: ## fumaça do zero: apaga as saídas de fumaça, gera dados, E1 (2 folds), E2, E3 e análises
	scripts/smoke.sh $(if $(strip $(IRISAUTH_DEVICE)),--device $(IRISAUTH_DEVICE)) $(ARGS)

smoke-resume: ## retoma uma fumaça interrompida, sem apagar nada
	scripts/smoke.sh --no-clean $(if $(strip $(IRISAUTH_DEVICE)),--device $(IRISAUTH_DEVICE)) $(ARGS)

demo: ## protótipo de demonstração no perfil de fumaça (http://127.0.0.1:8501)
	scripts/run_demo.sh smoke

demo-full: ## protótipo de demonstração com o modelo treinado nos dados reais
	scripts/run_demo.sh full

# ----------------------------------------------------------------------------------------------
# Perfil completo (dados reais em data/raw). Tudo é retomável; BG=1 roda em segundo plano.
# O treino vem primeiro e só pela fase train; full-e1 e full-all recusam treinar (ARGS=--allow-train).
# ----------------------------------------------------------------------------------------------

full-train: ## dados reais: SÓ o treino do sistema A, fold a fold (FOLDS=..., FROZEN=execucoes/<cópia>)
	$(call RUN_FULL,train)

full-status: ## situação do experimento real: o que está pronto, em curso e faltando
	@scripts/run_full.sh status $(ARGS)

full-prepare: ## dados reais: índice, partições, pares e caches
	$(call RUN_FULL,prepare)

full-pilot: ## piloto do open-iris com 10% das imagens de cada subconjunto
	$(call RUN_FULL,pilot)

full-extract: ## extração completa dos iris codes do open-iris (horas)
	$(call RUN_FULL,extract)

full-e1: ## E1 com os dados reais, um fold por vez, só folds já treinados (sem treino)
	$(call RUN_FULL,e1)

full-e2: ## E2 com os dados reais (exige os folds do E1 com modelo e embeddings)
	$(call RUN_FULL,e2)

full-e3: ## E3 com os dados reais, um fold por vez
	$(call RUN_FULL,e3)

full-analysis: ## análises e relatórios do perfil completo
	$(call RUN_FULL,analysis)

full-all: ## prepare -> e1 -> e2 -> (e3 se habilitado) -> analysis (exige os folds treinados)
	$(call RUN_FULL,all)

full-stop: ## encerra a execução em andamento do perfil completo
	@scripts/run_full.sh stop

# ----------------------------------------------------------------------------------------------
# Utilitários
# ----------------------------------------------------------------------------------------------

gas-report: ## refaz blockchain/reports/gas.json (gás por operação do contrato)
	cd blockchain && npm run gas

env-report: ## grava o relatório de ambiente em results/$(PROFILE)/env.json
	$(PY) scripts/env_report.py --output results/$(PROFILE)/env.json
