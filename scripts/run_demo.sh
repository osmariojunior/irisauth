#!/usr/bin/env bash
# Demonstração do protótipo (MVP) de ponta a ponta.
#
# Uso:
#   scripts/run_demo.sh [smoke|full]        (padrão: smoke; usa configs/<perfil>.yaml)
#   scripts/run_demo.sh CAMINHO/perfil.yaml (qualquer arquivo de perfil, por exemplo um rascunho que
#                                            herda configs/full.yaml e muda o repositório e a chave)
#
# O que faz, nesta ordem:
#   1. confere o ambiente (.venv, Node.js, portas livres);
#   2. garante os pré-requisitos do perfil (python -m irisauth.app.bootstrap):
#        smoke: gera os dados sintéticos e treina um modelo rápido se faltarem;
#        full:  exige os dados reais preparados e o modelo já treinado (não treina sozinho);
#      em ambos, extrai os embeddings do Thousand e calibra o limiar protegido se faltarem;
#   3. sobe o nó Hardhat local e implanta o contrato IrisRegistry (porta 8547);
#   4. inicia a aplicação em http://127.0.0.1:8501 e fica em primeiro plano;
#   5. ao sair (Ctrl+C, erro ou fim), encerra o nó e a aplicação.
#
# Variáveis de ambiente opcionais:
#   IRISAUTH_DEMO_FOLD        fold cujo modelo é usado: índice de 0 a n_folds - 1, não a semente
#                             (padrão: app.fold = 0); usuários de demonstração do teste desse fold
#   IRISAUTH_DEMO_APP_PORT    porta da aplicação (padrão: 8501)
#   IRISAUTH_DEMO_NODE_PORT   porta do nó Hardhat (padrão: 8547)
#   IRISAUTH_DEMO_DEVICE      dispositivo do TensorFlow: auto | cpu | gpu (padrão: o do perfil)
#   IRISAUTH_DEMO_HEADLESS    1 = não abre o navegador
#   IRISAUTH_DEMO_TRAIN       1 = no perfil full, treina o modelo se ele faltar (leva horas)
#   IRISAUTH_DEMO_DRY_RUN     1 = confere o ambiente e mostra o perfil e os comandos, sem executá-los
#                             (não consulta as portas)
#
# ATENÇÃO: o perfil smoke usa dados SINTÉTICOS; nada do que ele mostra é resultado experimental.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARG="${1:-smoke}"
case "$ARG" in
  -h|--help)
    # Cabeçalho de comentários (da linha 2 até a primeira linha que não é comentário).
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
    exit 0
    ;;
  smoke|full)
    PROFILE="$ARG"
    CONFIG="$ROOT/configs/$ARG.yaml"
    ;;
  *.yaml|*.yml|*/*)
    # Caminho de um arquivo de perfil, relativo ao diretório de onde o script foi chamado.
    [ -f "$ARG" ] || { echo "ERRO: arquivo de perfil não encontrado: '$ARG'" >&2; exit 2; }
    CONFIG="$(cd "$(dirname "$ARG")" && pwd -P)/$(basename "$ARG")"
    PROFILE="$(basename "$ARG")"
    PROFILE="${PROFILE%.*}"
    ;;
  *)
    echo "ERRO: perfil desconhecido: '$ARG' (use smoke, full ou o caminho de um arquivo .yaml)" >&2
    exit 2
    ;;
esac

cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"
APP_PORT="${IRISAUTH_DEMO_APP_PORT:-8501}"
NODE_PORT="${IRISAUTH_DEMO_NODE_PORT:-8547}"
FOLD="${IRISAUTH_DEMO_FOLD:-}"
DEVICE="${IRISAUTH_DEMO_DEVICE:-}"

fail() {
  echo "ERRO: $*" >&2
  exit 1
}

# Esquema antigo (repetições por semente): recusado com orientação, nunca ignorado em silêncio.
[ -z "${IRISAUTH_DEMO_SEED:-}" ] || fail "IRISAUTH_DEMO_SEED é do esquema antigo; a repetição agora é o fold: \
use IRISAUTH_DEMO_FOLD=K, com K de 0 a n_folds - 1 (índice do fold, não a semente; padrão 0)"
[ -z "$FOLD" ] || [[ "$FOLD" =~ ^[0-9]+$ ]] || fail "IRISAUTH_DEMO_FOLD deve ser o índice do fold (inteiro >= 0): '$FOLD'"
[ -x "$PYTHON" ] || fail "ambiente .venv não encontrado em $ROOT/.venv (ver README.md, Início rápido)"
[ -f "$CONFIG" ] || fail "configuração não encontrada: $CONFIG"
command -v node >/dev/null 2>&1 || fail "Node.js não encontrado no PATH (necessário para o nó Hardhat)"
[ -x "$ROOT/blockchain/node_modules/.bin/hardhat" ] || fail "Hardhat não instalado: rode (cd blockchain && npm ci)"

port_busy() {
  "$PYTHON" - "$1" <<'PY'
import socket, sys
with socket.socket() as probe:
    probe.settimeout(0.5)
    sys.exit(0 if probe.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
PY
}

COMMON=(--config "$CONFIG")
[ -n "$FOLD" ] && COMMON+=(--fold "$FOLD")
MVP=("$PYTHON" -m irisauth.mvp.cli "${COMMON[@]}" --port "$NODE_PORT")
BOOTSTRAP=("$PYTHON" -m irisauth.app.bootstrap "${COMMON[@]}")
[ -n "$DEVICE" ] && BOOTSTRAP+=(--device "$DEVICE")
[ "${IRISAUTH_DEMO_TRAIN:-0}" = "1" ] && BOOTSTRAP+=(--train)
APP=("$PYTHON" -m irisauth.app "${COMMON[@]}" --port "$APP_PORT" --node-port "$NODE_PORT")
[ -n "$DEVICE" ] && APP+=(--device "$DEVICE")
[ "${IRISAUTH_DEMO_HEADLESS:-0}" = "1" ] && APP+=(--headless)

if [ "${IRISAUTH_DEMO_DRY_RUN:-0}" = "1" ]; then
  echo "Perfil: $PROFILE"
  echo "Configuração: $CONFIG"
  echo "Comandos (não executados):"
  show() { printf '  %q' "$1"; shift; printf ' %q' "$@"; echo; }
  show "${BOOTSTRAP[@]}"
  show "${MVP[@]}" up
  show "${APP[@]}"
  show "${MVP[@]}" down
  exit 0
fi

if port_busy "$APP_PORT"; then
  fail "a porta $APP_PORT já está em uso; encerre o processo que a ocupa ou defina IRISAUTH_DEMO_APP_PORT"
fi

NODE_STARTED=0
APP_PID=""
cleanup() {
  status=$?
  trap - EXIT INT TERM
  if [ -n "$APP_PID" ] && kill -0 "$APP_PID" 2>/dev/null; then
    kill -TERM "$APP_PID" 2>/dev/null || true
    wait "$APP_PID" 2>/dev/null || true
  fi
  if [ "$NODE_STARTED" = "1" ]; then
    echo
    echo "Encerrando o nó local (porta $NODE_PORT)..."
    "${MVP[@]}" down || true
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "== 1/3  Pré-requisitos do perfil $PROFILE ($CONFIG) =="
"${BOOTSTRAP[@]}"

echo
echo "== 2/3  Nó Hardhat local e contrato IrisRegistry (porta $NODE_PORT) =="
# `up` reaproveita um nó deste MVP que já esteja no ar nessa porta; em qualquer caso, ele é
# encerrado quando este script termina.
NODE_STARTED=1
"${MVP[@]}" up

echo
echo "== 3/3  Aplicação em http://127.0.0.1:$APP_PORT =="
# Em segundo plano + wait: assim o script reage na hora a Ctrl+C e a SIGTERM, e o `cleanup`
# encerra a aplicação e o nó.
"${APP[@]}" &
APP_PID=$!
wait "$APP_PID"
