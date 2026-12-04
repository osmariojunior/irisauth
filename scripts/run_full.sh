#!/usr/bin/env bash
# Execução do experimento COMPLETO (dados reais do CASIA-IrisV4), retomável e registrada em log.
#
# Uso:
#   scripts/run_full.sh <fase> [opções]
#
# A repetição do experimento é o FOLD da validação cruzada 5-fold por indivíduo (índices 0 a 4 nos
# arquivos e nas opções; "fold 1" a "fold 5" no texto). As sementes 11, 23, 37, 53, 71 são as dos
# geradores aleatórios de cada fold (protocol.fold_seeds) e NÃO são aceitas no lugar dos folds.
#
# Fases (na ordem do plano de execução de docs/execucao_dados_reais.md):
#   train      SÓ o treino do sistema A, fold a fold, na ordem pedida; para no primeiro fold que
#              falhar. Depois do fold 0, se houver mais folds na fila, recalcula a EER de validação
#              do fold 0 em CPU (scripts/gpu_preflight.py --cpu-val-eer) e para se ela não conferir
#   status     mostra o que já foi feito e o que falta (não executa nem altera nada)
#   prepare    índice, partições, pares e caches de imagens (irisauth.data.prepare --cache; sem --force)
#   pilot      piloto do open-iris com 10% das imagens de cada subconjunto
#   extract    extração completa dos iris codes do open-iris (sistema B), uma vez
#   e1         E1 por fold, para folds JÁ TREINADOS: embeddings, escores A e B, métricas e latência
#              (irisauth.experiments.e1_run, que nunca treina); depois de cada fold, a análise parcial
#   e2         E2 para os folds que já têm modelo e embeddings do Thousand
#   e3         E3 (detector de íris sintéticas), um fold por vez
#   analysis   análises e relatórios (E1; E2 e E3 se já houver saídas)
#   all        prepare -> e1 -> e2 -> (e3, se e3.enabled no perfil) -> analysis
#   stop       encerra a execução em andamento (e todos os subprocessos dela)
#
# Opções:
#   --folds 0 1          limita os folds (índices; padrão: protocol.folds, na ordem do perfil)
#   --frozen COPIA       executa os módulos com o código da cópia congelada COPIA (execucoes/<...>, criada
#                        por scripts/freeze_code.sh), por scripts/run_frozen.sh; a configuração usada é a
#                        da cópia. Recomendado para o treino real. O script da própria cópia
#                        (execucoes/<cópia>/scripts/run_full.sh) faz isso sozinho, se a cópia for
#                        posterior à etapa 2 dos folds. e1, e2, e3, analysis e all recusam uma cópia
#                        anterior à etapa 2 (como a do treino do fold 0, que só serve ao treino):
#                        para elas, congele o código atual e use a cópia nova
#   --allow-train        e1 e all: permite TREINAR os folds pedidos que ainda não têm modelo (sem esta
#                        opção, e1 e all recusam começar se faltar algum modelo; o treino é a fase train)
#   --background         relança em segundo plano (nohup) e retorna; acompanhe com `status` e pelo log
#   --device D           dispositivo do TensorFlow: auto | cpu | gpu (exporta IRISAUTH_DEVICE)
#   --workers N          processos do open-iris nas fases pilot, extract, e1 e all (repassado também à
#                        extração iniciada dentro do e1_run; padrão: baseline.workers = 4). Nunca mais
#                        de 2 ao lado de um treino
#   --pilot-fraction F   fração das imagens no piloto (padrão: 0.10)
#   --min-free-gb N      espaço livre mínimo em disco para começar (padrão: 5)
#   --no-caffeinate      não usa caffeinate (por padrão o Mac é mantido acordado durante a execução)
#   --config ARQ         perfil (padrão: configs/full.yaml; precisa ser um perfil de dados reais)
#   -h, --help           mostra esta ajuda
#
# Garantias:
#   * RETOMÁVEL: todas as fases pulam o que já está pronto e confere com as entradas atuais. O
#     treino retoma da última época concluída; a extração do open-iris, do último bloco gravado.
#     Para retomar depois de uma interrupção (queda de energia, Ctrl+C, `stop`), repita o comando.
#   * UMA EXECUÇÃO POR VEZ: uma trava (results/<perfil>/.run_full.lock) impede duas execuções
#     simultâneas deste script; relançar com outra em andamento apenas avisa e sai. Com um treino em
#     andamento (trava <artifacts>/train.lock, de qualquer origem) só rodam status, stop e a extração
#     com --workers 2 ou menos.
#   * TREINO SÓ QUANDO PEDIDO: a fase train treina; e1 e all recusam começar se algum fold pedido
#     não tiver modelo, a menos que --allow-train seja dado.
#   * NADA É REFEITO À FORÇA: este script nunca passa --force aos módulos.
#   * LOG: tudo vai para results/<perfil>/logs/run_full_<fase>_<data>.log (além dos logs de cada
#     módulo); results/<perfil>/logs/run_full_history.tsv guarda início, fim e duração de cada fase.
#     Trava, log e caffeinate valem até o fim da fase (ou até o primeiro fold que falhar, no treino).
#
# Exemplos (o treino vem primeiro; ver docs/execucao_dados_reais.md):
#   scripts/run_full.sh train --folds 0 --frozen execucoes/<cópia> --background
#   scripts/run_full.sh train --folds 1 2 3 4 --frozen execucoes/<cópia> --background
#   scripts/run_full.sh status
#   scripts/run_full.sh extract --workers 4 --background
#   scripts/freeze_code.sh e1_avaliacao        # cópia nova, com o código da etapa 2, para e1/e2/e3/analysis
#   scripts/run_full.sh e1 --folds 0 --frozen execucoes/<cópia nova> --background
#   scripts/run_full.sh analysis
#   scripts/run_full.sh stop
#
# Medições de latência e vazão exigem a máquina ociosa (ver docs/execucao_dados_reais.md).

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SELF="$ROOT/scripts/run_full.sh"
# Cópia congelada (execucoes/<cópia>/scripts/run_full.sh): ambiente, dados, artefatos e resultados são os
# do repositório (dois níveis acima da cópia), e os módulos rodam com o código da própria cópia.
FROZEN_SELF=""
if [ -f "$ROOT/CODIGO_ID" ] && [ -f "$ROOT/pyproject.toml.congelado" ]; then
  FROZEN_SELF="$ROOT"
  ROOT="$(cd "$ROOT/../.." && pwd -P)"
fi
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"
CONFIG="$ROOT/configs/full.yaml"
PHASE=""
FOLDS_ARG=""
BACKGROUND=0
DEVICE=""
WORKERS=""
PILOT_FRACTION="0.10"
MIN_FREE_GB=5
USE_CAFFEINATE=1
FROZEN=""
ALLOW_TRAIN=0

usage() {
  awk 'NR == 1 {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "$SELF"
}

die() {
  echo "ERRO: $*" >&2
  exit 1
}

is_int() {
  case "$1" in
    ''|*[!0-9]*) return 1 ;;
    *) return 0 ;;
  esac
}

all_ints() {
  # verdadeiro se $1 é uma lista não vazia de inteiros separados por espaço (ex.: "0" ou "0 1")
  local word found=1
  for word in $1; do
    is_int "$word" || return 1
    found=0
  done
  return "$found"
}

# ---------------------------------------------------------------------------------------------
# Argumentos
# ---------------------------------------------------------------------------------------------
FORWARD=()   # argumentos repassados ao relançar em segundo plano (tudo menos --background)
while [ $# -gt 0 ]; do
  case "$1" in
    status|prepare|pilot|extract|train|e1|e2|e3|analysis|all|stop)
      [ -z "$PHASE" ] || die "mais de uma fase informada ('$PHASE' e '$1')"
      PHASE="$1"; FORWARD+=("$1") ;;
    --folds)
      shift
      while [ $# -gt 0 ] && all_ints "$1"; do
        FOLDS_ARG="$FOLDS_ARG $1"; shift
      done
      # shellcheck disable=SC2086,SC2116
      FOLDS_ARG="$(echo $FOLDS_ARG)"
      [ -n "$FOLDS_ARG" ] || die "--folds exige pelo menos um índice de fold (ex.: --folds 0 1)"
      # shellcheck disable=SC2086
      FORWARD+=(--folds $FOLDS_ARG)
      continue ;;
    --seeds|--seed|--fold)
      die "a opção $1 não existe mais: a repetição é o FOLD. Use --folds com os índices (ex.: --folds 0 1)" ;;
    --frozen)
      [ $# -ge 2 ] || die "--frozen exige a pasta da cópia congelada (execucoes/<...>)"
      FROZEN="$2"; shift ;;
    --allow-train) ALLOW_TRAIN=1; FORWARD+=(--allow-train) ;;
    --background) BACKGROUND=1 ;;
    --device)
      [ $# -ge 2 ] || die "--device exige um valor (auto, cpu ou gpu)"
      DEVICE="$2"; FORWARD+=(--device "$2"); shift ;;
    --workers)
      { [ $# -ge 2 ] && is_int "$2" && [ "$2" -ge 1 ]; } || die "--workers exige um inteiro >= 1"
      WORKERS="$2"; FORWARD+=(--workers "$2"); shift ;;
    --pilot-fraction)
      [ $# -ge 2 ] || die "--pilot-fraction exige um valor (ex.: 0.10)"
      PILOT_FRACTION="$2"; FORWARD+=(--pilot-fraction "$2"); shift ;;
    --min-free-gb)
      { [ $# -ge 2 ] && is_int "$2"; } || die "--min-free-gb exige um inteiro"
      MIN_FREE_GB="$2"; FORWARD+=(--min-free-gb "$2"); shift ;;
    --no-caffeinate) USE_CAFFEINATE=0; FORWARD+=(--no-caffeinate) ;;
    --config)
      [ $# -ge 2 ] || die "--config exige um arquivo"
      CONFIG="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "argumento desconhecido: '$1' (use --help)" ;;
  esac
  shift
done
[ -n "$PHASE" ] || { usage; exit 2; }
case "$DEVICE" in
  ""|auto|cpu|gpu) ;;
  *) die "--device deve ser auto, cpu ou gpu (recebido: '$DEVICE')" ;;
esac
[ -n "$DEVICE" ] && export IRISAUTH_DEVICE="$DEVICE"

# Opções que só valem para algumas fases: dadas em outra fase, seriam ignoradas em silêncio (F10).
if [ -n "$WORKERS" ]; then
  case "$PHASE" in
    pilot|extract|e1|all) ;;
    *) die "--workers só vale para as fases pilot, extract, e1 e all (a fase '$PHASE' não extrai iris codes)" ;;
  esac
fi
if [ "$ALLOW_TRAIN" = "1" ]; then
  case "$PHASE" in
    e1|all) ;;
    *) die "--allow-train só vale para as fases e1 e all (para treinar, use a fase train)" ;;
  esac
fi
if [ -n "$FROZEN_SELF" ] && [ -z "$FROZEN" ]; then
  case "$PHASE" in
    status|stop) ;;
    *) FROZEN="$FROZEN_SELF" ;;   # executado de dentro de uma cópia congelada: usa o código dela
  esac
elif [ -n "$FROZEN_SELF" ] && [ "$(cd "$FROZEN" 2>/dev/null && pwd -P)" != "$FROZEN_SELF" ]; then
  die "este script é da cópia congelada $FROZEN_SELF, mas --frozen aponta outra cópia ($FROZEN)"
fi
if [ -n "$FROZEN" ]; then
  case "$PHASE" in
    status|stop) die "--frozen não se aplica à fase '$PHASE'" ;;
  esac
fi

[ -x "$PYTHON" ] || die "ambiente .venv não encontrado (rode: make setup)"
[ -f "$CONFIG" ] || die "configuração não encontrada: $CONFIG"
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd -P)/$(basename "$CONFIG")"
FORWARD+=(--config "$CONFIG")

# ---------------------------------------------------------------------------------------------
# Código congelado (--frozen): os módulos rodam por scripts/run_frozen.sh, com a configuração da cópia
# ---------------------------------------------------------------------------------------------
RUN_CONFIG="$CONFIG"
MOD_PY=("$PYTHON")
CODE_ID=""
if [ -n "$FROZEN" ]; then
  FROZEN="$(cd "$FROZEN" 2>/dev/null && pwd -P)" || die "cópia congelada não encontrada: $FROZEN"
  [ -f "$FROZEN/CODIGO_ID" ] && [ -f "$FROZEN/MANIFESTO_SHA256.txt" ] && [ -d "$FROZEN/src/irisauth" ] \
    || die "$FROZEN não é uma cópia congelada (crie com scripts/freeze_code.sh)"
  case "$CONFIG" in
    "$ROOT"/*) RUN_CONFIG="$FROZEN/${CONFIG#"$ROOT"/}" ;;
    *) die "com --frozen, a configuração tem de estar dentro do repositório (recebido: $CONFIG)" ;;
  esac
  [ -f "$RUN_CONFIG" ] || die "a cópia congelada não tem a configuração $RUN_CONFIG"
  if ! cmp -s "$CONFIG" "$RUN_CONFIG"; then
    echo "AVISO: $CONFIG difere da cópia congelada; vale a da cópia ($RUN_CONFIG)." >&2
  fi
  # A cópia do treino do fold 0 foi congelada no fim da etapa 1: os seus módulos de E1/E2/E3/análise
  # ainda são do esquema por semente. Ela serve ao treino (mesmo código em todos os folds); as fases
  # seguintes exigem uma cópia nova, com o código da etapa 2 (marcador: aggregate_folds na métrica).
  case "$PHASE" in
    e1|e2|e3|analysis|all)
      grep -q "^def aggregate_folds" "$FROZEN/src/irisauth/metrics/bootstrap.py" 2>/dev/null \
        || die "a cópia congelada $FROZEN é anterior à etapa 2 dos folds e só serve ao treino. Para a fase" \
               "'$PHASE', congele o código atual (scripts/freeze_code.sh <rótulo>) e passe a cópia nova em --frozen" ;;
  esac
  CODE_ID="$(cat "$FROZEN/CODIGO_ID")"
  MOD_PY=("$ROOT/scripts/run_frozen.sh" "$FROZEN")
  [ -x "${MOD_PY[0]}" ] || MOD_PY=("$FROZEN/scripts/run_frozen.sh" "$FROZEN")
  FORWARD+=(--frozen "$FROZEN")
fi

# ---------------------------------------------------------------------------------------------
# Perfil: só dados reais. Caminhos e folds vêm da configuração.
# ---------------------------------------------------------------------------------------------
PROFILE_INFO="$("$PYTHON" - "$CONFIG" <<'PY'
import sys
from irisauth.config import load_config
from irisauth.data import layout

cfg = load_config(sys.argv[1])
if "synthetic" in cfg or cfg.profile == "smoke":
    sys.exit(
        "ERRO: scripts/run_full.sh só roda em perfis de dados reais (sem a seção `synthetic`). "
        "Para o perfil de fumaça use scripts/smoke.sh (make smoke)."
    )
print(f"PROFILE={cfg.profile}")
print(f"RESULTS={cfg.paths.results}")
print(f"ARTIFACTS={cfg.paths.artifacts}")
print(f"RAW={cfg.paths.raw}")
print(f"N_FOLDS={layout.n_folds(cfg)}")
print("FOLDS=" + " ".join(str(k) for k in layout.folds(cfg)))
print("FOLD_SEEDS=" + " ".join(f"{k}:{layout.fold_seed(cfg, k)}" for k in layout.folds(cfg)))
print(f"E3_ENABLED={1 if bool(cfg.e3.get('enabled', False)) else 0}")
PY
)" || exit 1
profile_value() {
  printf '%s\n' "$PROFILE_INFO" | sed -n "s/^$1=//p"
}
PROFILE="$(profile_value PROFILE)"
RESULTS="$(profile_value RESULTS)"
ARTIFACTS="$(profile_value ARTIFACTS)"
RAW="$(profile_value RAW)"
N_FOLDS="$(profile_value N_FOLDS)"
PROTOCOL_FOLDS="$(profile_value FOLDS)"
FOLD_SEEDS="$(profile_value FOLD_SEEDS)"
E3_ENABLED="$(profile_value E3_ENABLED)"
[ -n "$PROFILE" ] && [ -n "$RESULTS" ] && [ -n "$ARTIFACTS" ] && [ -n "$PROTOCOL_FOLDS" ] \
  || die "não foi possível ler o perfil em $CONFIG"

FOLDS="${FOLDS_ARG:-$PROTOCOL_FOLDS}"
SEEN=" "
for fold in $FOLDS; do
  case " $PROTOCOL_FOLDS " in
    *" $fold "*) ;;
    *) die "o fold $fold não faz parte do protocolo (protocol.folds = $PROTOCOL_FOLDS; os folds vão de 0 a $(( N_FOLDS - 1 )); as sementes dos folds não são índices)" ;;
  esac
  case "$SEEN" in
    *" $fold "*) die "fold $fold repetido em --folds" ;;
  esac
  SEEN="$SEEN$fold "
done

LOGDIR="$RESULTS/logs"
LOCKDIR="$RESULTS/.run_full.lock"
HISTORY="$LOGDIR/run_full_history.tsv"

# ---------------------------------------------------------------------------------------------
# Estado dos folds e trava do treino (somente leitura; nomes e caminhos vêm de irisauth.data.layout)
# ---------------------------------------------------------------------------------------------
fold_state() {
  # Uma linha por fold pedido: "<fold> <modelo pronto 0|1> <embeddings do Thousand 0|1> <escores do E3 0|1>"
  # shellcheck disable=SC2086
  "$PYTHON" - "$CONFIG" $FOLDS <<'PY'
import sys
from irisauth.config import load_config
from irisauth.data import layout
from irisauth.models.embedder import META_FILENAME, MODEL_FILENAME

cfg = load_config(sys.argv[1])
for fold in (int(k) for k in sys.argv[2:]):
    model_dir = layout.e1_dir(cfg, fold)
    model = (model_dir / MODEL_FILENAME).is_file() and (model_dir / META_FILENAME).is_file()
    emb = layout.embeddings_path(cfg, fold, "thousand").is_file()
    try:
        from irisauth.experiments.e3_data import e3_dir
        from irisauth.experiments.e3_run import SCORES_FILENAME

        e3 = (e3_dir(cfg, fold) / SCORES_FILENAME).is_file()
    except Exception:  # noqa: BLE001 - o estado do E3 é acessório
        e3 = False
    print(fold, int(model), int(emb), int(e3))
PY
}

folds_where() {
  # folds_where <coluna 2|3|4> <valor 0|1>: folds pedidos cuja coluna de fold_state vale o valor
  printf '%s\n' "$FOLD_STATE" | awk -v c="$1" -v v="$2" '$c == v {printf "%s%s", sep, $1; sep = " "}'
}

train_lock_holder() {
  # Imprime "PID fold" se a trava do treino (<artifacts>/train.lock) estiver tomada; nada se estiver livre.
  "$PYTHON" - "$CONFIG" <<'PY'
import sys
from irisauth.config import load_config
from irisauth.models.train import lock_status

status = lock_status(load_config(sys.argv[1]))
if status["held"]:
    holder = status.get("holder") or {}
    print(holder.get("pid", "?"), holder.get("fold", "?"))
PY
}

# ---------------------------------------------------------------------------------------------
# Trava (uma execução por vez)
# ---------------------------------------------------------------------------------------------
lock_pid() {
  [ -f "$LOCKDIR/pid" ] && cat "$LOCKDIR/pid" 2>/dev/null || true
}

lock_is_live() {
  local pid
  pid="$(lock_pid)"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

acquire_lock() {
  mkdir -p "$RESULTS"
  if mkdir "$LOCKDIR" 2>/dev/null; then
    :
  elif lock_is_live; then
    echo "Já existe uma execução em andamento (PID $(lock_pid), fase: $(cat "$LOCKDIR/phase" 2>/dev/null || echo '?'))." >&2
    echo "Acompanhe com: scripts/run_full.sh status   |   para encerrar: scripts/run_full.sh stop" >&2
    exit 3
  else
    echo "aviso: trava antiga sem processo (PID $(lock_pid)); removendo e continuando" >&2
    rm -rf "$LOCKDIR"
    mkdir "$LOCKDIR" || die "não foi possível criar a trava em $LOCKDIR"
  fi
  echo "$$" > "$LOCKDIR/pid"
  echo "$PHASE" > "$LOCKDIR/phase"
  date '+%Y-%m-%dT%H:%M:%S%z' > "$LOCKDIR/started_at"
  LOCK_HELD=1
}

release_lock() {
  if [ "${LOCK_HELD:-0}" = "1" ] && [ "$(lock_pid)" = "$$" ]; then
    rm -rf "$LOCKDIR"
  fi
  LOCK_HELD=0
}

# ---------------------------------------------------------------------------------------------
# Árvore de processos: usada para encerrar tudo (treino, extração e seus trabalhadores, nó Hardhat)
# ---------------------------------------------------------------------------------------------
descendants() {
  # imprime os PIDs de todos os descendentes de $1 (filhos antes dos netos)
  local child
  for child in $(pgrep -P "$1" 2>/dev/null); do
    echo "$child"
    descendants "$child"
  done
}

kill_tree() {
  # Encerra o processo $1 e todos os descendentes dele: TERM, espera de até 20 s e KILL nos que restarem.
  # A árvore é enumerada ANTES do primeiro sinal (depois que o pai morre, os filhos mudam de pai).
  local root_pid="$1" pids pid waited=0 alive=""
  pids="$root_pid $(descendants "$root_pid" | tr '\n' ' ')"
  # shellcheck disable=SC2086
  kill -TERM $pids 2>/dev/null
  while [ "$waited" -lt 20 ]; do
    alive=""
    for pid in $pids; do
      kill -0 "$pid" 2>/dev/null && alive="$alive $pid"
    done
    [ -z "$alive" ] && return 0
    sleep 1
    waited=$(( waited + 1 ))
  done
  # shellcheck disable=SC2086
  kill -KILL $alive 2>/dev/null
  return 0
}

# ---------------------------------------------------------------------------------------------
# Fases que não executam experimento: status e stop
# ---------------------------------------------------------------------------------------------
show_status() {
  if lock_is_live; then
    echo "Execução em andamento: PID $(lock_pid), fase '$(cat "$LOCKDIR/phase" 2>/dev/null)', desde $(cat "$LOCKDIR/started_at" 2>/dev/null)"
  elif [ -d "$LOCKDIR" ]; then
    echo "Nenhuma execução de run_full em andamento (há uma trava antiga, do PID $(lock_pid); será removida no próximo início)."
  else
    echo "Nenhuma execução de run_full em andamento."
  fi
  "$PYTHON" - "$CONFIG" <<'PY'
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.models.embedder import META_FILENAME, MODEL_FILENAME
from irisauth.models.train import lock_status

cfg = load_config(sys.argv[1])
results, raw = Path(cfg.paths.results), Path(cfg.paths.raw)
folds = layout.folds(cfg)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def npz_meta(path: Path) -> dict:
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["meta"])) if "meta" in data.files else {}
    except Exception:
        return {}


def last_history_row(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        return rows[-1] if rows else {}
    except OSError:
        return {}


def mark(flag: bool) -> str:
    return "ok" if flag else "--"


usage = shutil.disk_usage(cfg.project_root)
print(f"Perfil: {cfg.profile} | configuração: {cfg.config_path}")
print(f"Disco livre: {usage.free / 1e9:.1f} GB | carga do sistema: "
      + ", ".join(f"{v:.1f}" for v in os.getloadavg()) + f" ({os.cpu_count()} CPUs)")
lock = lock_status(cfg)
if lock["held"]:
    holder = lock.get("holder") or {}
    print(f"TREINO EM ANDAMENTO: PID {holder.get('pid', '?')}, fold {holder.get('fold', '?')}, desde "
          f"{holder.get('started_at', '?')} (trava {lock['path']})")
else:
    print("Nenhum treino em andamento (trava do treino livre).")

print("\n== Dados ==")
n_images: dict[str, int] = {}
for dataset in layout.DATASETS:
    summary = read_json(layout.summary_path(cfg, dataset))
    folder = raw / cfg.datasets[dataset]
    if summary:
        n_images[dataset] = int(summary.get("images", 0))
        flags = "" if all((summary.get("matches_official") or {}).get(k) in (True, None) for k in ("images", "subjects", "classes")) \
            else "  [DIVERGE da contagem oficial]"
        print(f"  {dataset:9s} manifesto ok: {summary.get('images')} imagens, {summary.get('subjects')} indivíduos, "
              f"{summary.get('classes')} classes{flags}")
    else:
        print(f"  {dataset:9s} manifesto AUSENTE ({'pasta existe' if folder.is_dir() else 'pasta ' + str(folder) + ' não existe'})")
n_folds = layout.n_folds(cfg)
splits_ok = sum(layout.split_path(cfg, k).is_file() for k in range(n_folds))
pair_names = layout.pairset_names(cfg)
pairs_ok = sum(layout.pairs_path(cfg, n).is_file() for n in pair_names)
cache = layout.cache_dir(cfg)
caches = sorted(p.name.split("_")[0] for p in cache.glob("*.npy")) if cache.is_dir() else []
print(f"  partições: {splits_ok}/{n_folds} folds | conjuntos de pares (folds {folds}): {pairs_ok}/{len(pair_names)} | "
      f"caches: {', '.join(caches) or 'nenhum'}")

print("\n== Sistema B (open-iris): iris codes ==")
for dataset in ("thousand", "interval", "lamp"):
    codes = layout.codes_path(cfg, dataset)
    folder = codes.parent
    total = n_images.get(dataset)
    done = 0
    for shard in (folder / "shards").glob("shard_*.npz") if (folder / "shards").is_dir() else []:
        match = re.fullmatch(r"shard_(\d+)_(\d+)\.npz", shard.name)
        if match:
            done += int(match.group(2)) - int(match.group(1))
    meta = npz_meta(codes) if codes.is_file() else {}
    manifest = layout.manifest_path(cfg, dataset)
    stale = ""
    if meta and meta.get("manifest_sha256") and manifest.is_file() \
            and meta.get("manifest_sha256") != layout.file_sha256(manifest):
        stale = " [codes.npz de OUTRO manifesto: será recusado pelo e1_run]"
    if meta and meta.get("limit") is None and total and meta.get("n_images") == total:
        state = f"COMPLETO: {meta.get('n_failed')} falhas em {meta.get('n_images')} imagens ({100 * float(meta.get('failure_rate', 0)):.2f}%)"
    elif meta:
        state = (f"codes.npz PARCIAL (piloto com {meta.get('n_images')} imagens; falhas "
                 f"{100 * float(meta.get('failure_rate', 0)):.2f}%)")
    else:
        state = "codes.npz ausente"
    progress = f"{done}/{total} imagens em blocos gravados ({100 * done / total:.1f}%)" if total else f"{done} imagens em blocos"
    print(f"  {dataset:9s} {progress} | {state}{stale}")

print("\n== E1 por fold ==")
print("  fold (semente)  treino                                        embeddings  escores A  escores B  métricas  latência")
for fold in folds:
    model_dir = layout.e1_dir(cfg, fold)
    meta = read_json(model_dir / META_FILENAME)
    if meta and (model_dir / MODEL_FILENAME).is_file():
        train = (f"ok: época {meta.get('best_epoch')}/{meta.get('epochs_run')} ({meta.get('stop_reason')}), "
                 f"EER val {100 * float(meta.get('val_eer', float('nan'))):.2f}%")
    else:
        row = last_history_row(model_dir / "history.csv")
        if row:
            best = row.get("val_eer")
            train = f"EM CURSO/INTERROMPIDO: {row.get('epoch')} épocas" + (
                f", EER val da última {100 * float(best):.2f}%" if best not in (None, "") else "")
        else:
            train = "--"
    pairsets = common.e1_pairsets(cfg, fold)
    emb = sum(layout.embeddings_path(cfg, fold, d).is_file() for d in ("thousand", "interval", "lamp"))
    score_a = sum(common.scores_file(cfg, fold, common.SYSTEM_A, n).is_file() for n in pairsets)
    score_b = sum(common.scores_file(cfg, fold, common.SYSTEM_B, n).is_file() for n in pairsets)
    fold_results = common.fold_results_dir(cfg, fold)
    metrics = len(list(fold_results.glob("metrics_*.json"))) if fold_results.is_dir() else 0
    latency = (fold_results / "latencia.json").is_file()
    label = f"{fold} ({layout.fold_seed(cfg, fold)})"
    print(f"  {label:14s}  {train:45s} {emb}/3         {score_a}/3        {score_b}/3        {metrics}/6       {mark(latency)}")
summary = read_json(common.e1_results_dir(cfg) / "e1_summary.json")
if summary:
    info = summary.get("folds", {})
    hyp = summary.get("hypothesis", {})
    print(f"  análise: folds {info.get('done')} de {info.get('planned')} | parcial: {info.get('partial')} | "
          f"conclusão: {hyp.get('conclusion')}")
else:
    print("  análise: ainda não gerada (e1_summary.json ausente)")

print("\n== E2 por fold ==")
state_dir = results / "e2" / "estado"
print("  fold  limiares  desempenho  desvinculação  ciclo de vida")
for fold in folds:
    try:
        from irisauth.mvp.thresholds import thresholds_path

        thresholds = thresholds_path(layout.e1_dir(cfg, fold)).is_file()
    except Exception:  # noqa: BLE001
        thresholds = False
    tag = layout.rep_tag(fold)
    row = [mark((state_dir / f"{name}_{tag}.json").is_file()) for name in ("desempenho", "desvinculacao", "ciclo_de_vida")]
    print(f"  {fold:<4d}  {mark(thresholds):8s}  {row[0]:10s}  {row[1]:13s}  {row[2]}")
e2 = read_json(results / "e2" / "e2_summary.json")
print(f"  vazão: {mark((state_dir / 'vazao.json').is_file())} | relatório: "
      + (f"ok (folds {e2.get('folds')}; etapas pendentes: {e2.get('pending_steps') or 'nenhuma'})" if e2 else "--"))

print(f"\n== E3 por fold (e3.enabled = {bool(cfg.e3.get('enabled', False))}) ==")
try:
    from irisauth.experiments.e3_data import e3_dir
    from irisauth.experiments.e3_run import MODEL_FILENAME as E3_MODEL, SCORES_FILENAME as E3_SCORES

    for fold in folds:
        folder = e3_dir(cfg, fold)
        print(f"  {fold:<4d}  modelo: {mark((folder / E3_MODEL).is_file())} | escores: {mark((folder / E3_SCORES).is_file())}")
except Exception as exc:  # noqa: BLE001
    print(f"  (estado do E3 indisponível: {exc})")
e3 = read_json(results / "e3" / "e3_summary.json")
print("  relatório: " + (f"ok (folds {e3.get('folds')}; faltando {e3.get('missing_folds')})" if e3 else "--"))

history = results / "logs" / "run_full_history.tsv"
if history.is_file():
    print("\n== Últimas fases executadas por scripts/run_full.sh ==")
    with history.open(encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    for row in rows[-8:]:
        print("  " + " | ".join(row))
PY
  local latest
  latest="$(ls -t "$LOGDIR"/run_full_*.log 2>/dev/null | head -1)"
  if [ -n "$latest" ]; then
    echo
    echo "== Log mais recente: $latest (últimas linhas) =="
    tail -n 8 "$latest" | cut -c 1-220
  fi
}

if [ "$PHASE" = "status" ]; then
  show_status
  exit 0
fi

if [ "$PHASE" = "stop" ]; then
  if ! lock_is_live; then
    echo "Nenhuma execução de run_full em andamento."
    [ -d "$LOCKDIR" ] && rm -rf "$LOCKDIR" && echo "(trava antiga removida)"
    echo "(um treino lançado fora deste script não é encerrado por aqui; veja: scripts/run_full.sh status)"
    exit 0
  fi
  target="$(lock_pid)"
  echo "Encerrando a execução em andamento (PID $target) e os subprocessos dela..."
  kill -TERM "$target" 2>/dev/null
  waited=0
  while kill -0 "$target" 2>/dev/null && [ "$waited" -lt 60 ]; do
    sleep 1
    waited=$(( waited + 1 ))
  done
  if kill -0 "$target" 2>/dev/null; then
    echo "o processo não respondeu em 60 s; forçando o encerramento"
    kill_tree "$target"
    kill -KILL "$target" 2>/dev/null
    rm -rf "$LOCKDIR"
  fi
  echo "Encerrada. Para retomar de onde parou, repita o comando original."
  exit 0
fi

# ---------------------------------------------------------------------------------------------
# Conferências antes de começar (nada é gravado até aqui)
# ---------------------------------------------------------------------------------------------
TRAIN_HOLDER="$(train_lock_holder)" || die "não foi possível ler a trava do treino"
if [ -n "$TRAIN_HOLDER" ]; then
  # shellcheck disable=SC2086
  set -- $TRAIN_HOLDER
  case "$PHASE" in
    pilot|extract)
      if [ -z "$WORKERS" ] || [ "$WORKERS" -gt 2 ]; then
        die "há um treino em andamento (PID $1, fold $2): ao lado dele a extração só roda com --workers 2 ou menos"
      fi
      echo "AVISO: extração ao lado de um treino em andamento (PID $1, fold $2), com $WORKERS processo(s). Pare a" \
           "extração se os segundos por época do treino subirem mais de 25% ou o swap passar de 2 GB." >&2 ;;
    *)
      die "há um treino em andamento (PID $1, fold $2; trava $ARTIFACTS/train.lock). Um trabalho real por vez:" \
          "espere o treino terminar (acompanhe com scripts/run_full.sh status)." ;;
  esac
fi

FOLD_STATE=""
case "$PHASE" in
  e1|all|e2|e3|analysis)
    FOLD_STATE="$(fold_state)" || die "não foi possível ler o estado dos folds"
    ;;
esac
if [ "$PHASE" = "e1" ] || [ "$PHASE" = "all" ]; then
  UNTRAINED="$(folds_where 2 0)"
  if [ -n "$UNTRAINED" ] && [ "$ALLOW_TRAIN" != "1" ]; then
    die "fold(s) sem modelo treinado: $UNTRAINED. A fase '$PHASE' não começa treinos por conta própria." \
        "Treine antes com: scripts/run_full.sh train --folds $UNTRAINED --frozen execucoes/<cópia>" \
        "(ou repita este comando com --allow-train)."
  fi
fi

# ---------------------------------------------------------------------------------------------
# Segundo plano: relança este script com nohup e retorna
# ---------------------------------------------------------------------------------------------
mkdir -p "$LOGDIR"
STAMP="$(date '+%Y%m%d_%H%M%S')"
if [ "$BACKGROUND" = "1" ]; then
  if lock_is_live; then
    echo "Já existe uma execução em andamento (PID $(lock_pid)). Use: scripts/run_full.sh status" >&2
    exit 3
  fi
  LOG="$LOGDIR/run_full_${PHASE}_${STAMP}.log"
  IRISAUTH_RUN_FULL_LOG="$LOG" nohup "$SELF" "${FORWARD[@]}" >> "$LOG" 2>&1 < /dev/null &
  child=$!
  sleep 3
  if kill -0 "$child" 2>/dev/null; then
    echo "Fase '$PHASE' em segundo plano: PID $child"
    echo "  log:        $LOG"
    echo "  acompanhar: scripts/run_full.sh status      (ou: tail -f \"$LOG\")"
    echo "  encerrar:   scripts/run_full.sh stop"
    exit 0
  fi
  wait "$child"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "A fase '$PHASE' terminou em poucos segundos (tudo já estava pronto?). Últimas linhas do log ($LOG):"
    tail -n 12 "$LOG"
    exit 0
  fi
  echo "A execução em segundo plano terminou logo no início, com código $rc. Últimas linhas do log ($LOG):" >&2
  tail -n 20 "$LOG" >&2
  exit "$rc"
fi

# ---------------------------------------------------------------------------------------------
# Execução em primeiro plano (ou o filho do --background)
# ---------------------------------------------------------------------------------------------
if [ -n "${IRISAUTH_RUN_FULL_LOG:-}" ]; then
  LOG="$IRISAUTH_RUN_FULL_LOG"          # a saída já foi redirecionada para o log pelo lançador
else
  LOG="$LOGDIR/run_full_${PHASE}_${STAMP}.log"
  exec > >(trap '' INT; tee -a "$LOG") 2>&1
fi

LOCK_HELD=0
CHILD_PID=""
CAFFEINATE_PID=""
PHASE_START="$(date +%s)"
PHASE_START_ISO="$(date '+%Y-%m-%dT%H:%M:%S%z')"
FAILURES=""
FINAL_STATUS="ok"

finish() {
  local status="$1" seconds
  seconds=$(( $(date +%s) - PHASE_START ))
  if [ ! -f "$HISTORY" ]; then
    printf 'inicio\tfim\tfase\tfolds\tstatus\tsegundos\tlog\n' > "$HISTORY"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$PHASE_START_ISO" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$PHASE" "$FOLDS" \
    "$status" "$seconds" "$LOG" >> "$HISTORY"
  [ -n "$CAFFEINATE_PID" ] && kill "$CAFFEINATE_PID" 2>/dev/null
  release_lock
  echo
  echo "== run_full: fase '$PHASE' encerrada com status '$status' em ${seconds} s ($(( seconds / 60 )) min) =="
  echo "   log: $LOG"
}

on_signal() {
  local name="$1" code="$2"
  trap - INT TERM
  echo
  echo "== run_full: sinal $name recebido; encerrando os subprocessos (treino, extração, nó) =="
  [ -n "$CHILD_PID" ] && kill_tree "$CHILD_PID"
  finish "interrompido ($name)"
  echo "   Para retomar de onde parou, repita o mesmo comando."
  exit "$code"
}
trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap 'release_lock' EXIT

acquire_lock

run_cmd() {
  # Executa um comando em segundo plano + wait, para que os sinais sejam tratados na hora.
  local rc=0
  echo
  echo "+ $*"
  "$@" &
  CHILD_PID=$!
  wait "$CHILD_PID" || rc=$?
  CHILD_PID=""
  return "$rc"
}

step() {
  # step <descrição> <comando...>: executa, mede e registra; devolve o código do comando.
  local description="$1"
  shift
  local t0 rc=0 seconds
  t0="$(date +%s)"
  echo
  echo "---- $description | início $(date '+%d/%m %H:%M:%S') | carga $(uptime | sed 's/.*load averages*: *//') ----"
  run_cmd "$@" || rc=$?
  seconds=$(( $(date +%s) - t0 ))
  if [ "$rc" -eq 0 ]; then
    echo "---- $description: concluída em ${seconds} s ($(( seconds / 60 )) min) ----"
  else
    echo "---- $description: FALHOU (código $rc) após ${seconds} s ----"
    FAILURES="$FAILURES [$description]"
  fi
  return "$rc"
}

free_gb() {
  df -Pk "$ROOT" | awk 'NR==2 {printf "%d", $4 / 1048576}'
}

swap_used_mb() {
  # "total = 2048.00M  used = 1130.25M  free = ..." -> 1130
  sysctl -n vm.swapusage 2>/dev/null | awk '{for (i = 1; i <= NF; i++) if ($i == "used") {v = $(i + 2); u = substr(v, length(v)); sub(/[A-Za-z]$/, "", v); if (u == "G") v *= 1024; printf "%d", v}}'
}

available_mb() {
  # memória livre + inativa + especulativa (páginas de vm_stat), em MB
  local page
  page="$(sysctl -n hw.pagesize 2>/dev/null || echo 16384)"
  vm_stat 2>/dev/null | awk -v ps="$page" '
    /^Pages free/ || /^Pages inactive/ || /^Pages speculative/ {gsub(/\./, "", $NF); n += $NF}
    END {if (n > 0) printf "%d", n * ps / 1048576}'
}

preflight() {
  local free load cpus swap avail
  free="$(free_gb)"
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    die "apenas ${free} GB livres em disco (mínimo exigido: ${MIN_FREE_GB} GB; ajuste com --min-free-gb)"
  fi
  load="$(sysctl -n vm.loadavg 2>/dev/null | awk '{print $2}')"
  cpus="$(sysctl -n hw.ncpu 2>/dev/null || echo 1)"
  swap="$(swap_used_mb)"
  avail="$(available_mb)"
  echo "disco livre: ${free} GB | carga média (1 min): ${load:-?} | CPUs: $cpus | swap em uso: ${swap:-?} MB |" \
       "memória disponível: ${avail:-?} MB"
  if [ -n "$load" ] && awk -v l="$load" 'BEGIN {exit !(l > 3)}'; then
    echo "AVISO: carga média ${load} (limite de lançamento do plano: 3). Um trabalho real por vez: o treino e a"
    echo "       extração ficam mais lentos, e latência e vazão medidas assim NÃO devem ser reportadas."
  fi
  if [ -n "$swap" ] && [ "$swap" -gt 1024 ]; then
    echo "AVISO: ${swap} MB de swap em uso (limite de lançamento do plano: 1 GB; esta máquina tem 16 GB e já"
    echo "       reiniciou sob carga). Feche outros processos antes de um trabalho longo; durante o trabalho,"
    echo "       se o swap passar de 6 GB, pare os OUTROS processos, não este."
  fi
  if [ -n "$avail" ] && [ "$avail" -lt 4096 ]; then
    echo "AVISO: só ${avail} MB de memória disponível; o treino e a extração precisam de vários GB."
  fi
  if [ -n "$FROZEN" ]; then
    echo "código congelado: $FROZEN (CODIGO_ID $CODE_ID) | configuração: $RUN_CONFIG"
  else
    echo "código: o do repositório (sem --frozen). Para o treino real, use uma cópia congelada (scripts/freeze_code.sh)."
  fi
  if [ "$USE_CAFFEINATE" = "1" ] && command -v caffeinate >/dev/null 2>&1; then
    # -i: sem suspensão por ociosidade; -m: disco; -s: sistema (na tomada). Sai sozinho quando este script termina.
    caffeinate -i -m -s -w "$$" &
    CAFFEINATE_PID=$!
    disown "$CAFFEINATE_PID" 2>/dev/null || true   # sem mensagem de "Terminated" quando ele for encerrado
    echo "caffeinate ativo (PID $CAFFEINATE_PID): o Mac não entra em repouso por ociosidade durante a execução"
  fi
}

fold_seed_of() {
  printf '%s\n' "$FOLD_SEEDS" | tr ' ' '\n' | sed -n "s/^$1://p"
}

train_fold() {
  # Treina (ou retoma, ou só confere, se já estiver pronto) o modelo do fold $1.
  step "treino do sistema A, fold $1 (semente do fold $(fold_seed_of "$1"))" \
    "${MOD_PY[@]}" -m irisauth.models.train --config "$RUN_CONFIG" --fold "$1"
}

cpu_check_fold0() {
  # Passo 7 do plano: EER de validação do fold 0 recalculada em CPU (0 PASS, 1 FAIL, 2 não executada).
  local script=("${MOD_PY[@]}" "$ROOT/scripts/gpu_preflight.py")
  [ -n "$FROZEN" ] && script=("${MOD_PY[@]}" scripts/gpu_preflight.py)   # run_frozen.sh entra na cópia
  step "conferência em CPU da EER de validação do fold 0 (passo 7)" \
    env IRISAUTH_DEVICE=cpu "${script[@]}" --config "$RUN_CONFIG" --fold 0 --cpu-val-eer
}

phase_train() {
  local fold remaining
  remaining="$FOLDS"
  for fold in $FOLDS; do
    # folds da fila depois deste
    remaining="$(printf '%s\n' "$remaining" | awk -v f="$fold" '{for (i = 1; i <= NF; i++) if ($i != f) {printf "%s%s", s, $i; s = " "}}')"
    if ! train_fold "$fold"; then
      echo "PARADO: o treino do fold $fold falhou.${remaining:+ Os folds seguintes ($remaining) não foram iniciados.}"
      echo "        Corrija a causa (veja o log e $ARTIFACTS/e1/) e repita o mesmo comando: o treino retoma."
      return 1
    fi
    if [ "$fold" = "0" ] && [ -n "$remaining" ]; then
      if ! cpu_check_fold0; then
        echo "PARADO: a EER de validação do fold 0 recalculada em CPU não conferiu (ou não pôde ser calculada)."
        echo "        Os folds $remaining não foram iniciados. Ver README.md (Início rápido)."
        return 1
      fi
    fi
  done
  return 0
}

phase_prepare() {
  [ -d "$RAW" ] || die "dados brutos não encontrados em $RAW (ver data/README.md)"
  step "preparação dos dados (índice, partições, pares, caches)" \
    "${MOD_PY[@]}" -m irisauth.data.prepare --config "$RUN_CONFIG" --cache
}

phase_pilot() {
  local dataset limit rc=0
  for dataset in thousand interval lamp; do
    limit="$("$PYTHON" - "$CONFIG" "$dataset" "$PILOT_FRACTION" <<'PY'
import sys
from irisauth.config import load_config
from irisauth.data import layout

cfg = load_config(sys.argv[1])
if not layout.manifest_path(cfg, sys.argv[2]).is_file():
    sys.exit(f"ERRO: manifesto de {sys.argv[2]} ausente; rode antes: scripts/run_full.sh prepare")
fraction = float(sys.argv[3])
if not 0.0 < fraction <= 1.0:
    sys.exit("ERRO: --pilot-fraction deve estar em (0, 1]")
n = len(layout.load_manifest(cfg, sys.argv[2]))
limit = max(1, min(n, round(fraction * n)))
codes = layout.codes_path(cfg, sys.argv[2])
if codes.is_file():
    import numpy as np

    with np.load(codes, allow_pickle=False) as data:
        if len(data["image_ids"]) >= limit:
            print(f"pronto:{len(data['image_ids'])}")
            raise SystemExit(0)
print(limit)
PY
)" || return 1
    case "$limit" in
      pronto:*)
        echo "piloto de $dataset dispensado: codes.npz já cobre ${limit#pronto:} imagens (mais que o piloto)"
        continue ;;
    esac
    local command=("${MOD_PY[@]}" -m irisauth.baseline.extract --config "$RUN_CONFIG" --dataset "$dataset" --limit "$limit")
    [ -n "$WORKERS" ] && command+=(--workers "$WORKERS")
    step "piloto do open-iris em $dataset ($limit primeiras imagens do manifesto)" "${command[@]}" || rc=1
  done
  echo
  echo "Relatório de falhas do piloto: $RESULTS/baseline/falhas_openiris.csv"
  [ -f "$RESULTS/baseline/falhas_openiris.csv" ] && head -n 20 "$RESULTS/baseline/falhas_openiris.csv" | cut -c 1-200
  return "$rc"
}

phase_extract() {
  local command=("${MOD_PY[@]}" -m irisauth.baseline.extract --config "$RUN_CONFIG" --dataset all)
  [ -n "$WORKERS" ] && command+=(--workers "$WORKERS")
  step "extração completa dos iris codes do open-iris (thousand, interval, lamp)" "${command[@]}"
}

phase_e1() {
  local fold rc=0 command
  for fold in $FOLDS; do
    case " $(folds_where 2 0) " in
      *" $fold "*)
        # Só chega aqui com --allow-train (conferido antes de começar).
        if ! train_fold "$fold"; then
          echo "PARADO: o treino do fold $fold falhou; o E1 não continua (repita o comando para retomar)."
          return 1
        fi ;;
    esac
    command=("${MOD_PY[@]}" -m irisauth.experiments.e1_run --config "$RUN_CONFIG" --folds "$fold")
    # F10: --workers chega à extração do open-iris iniciada dentro do e1_run (etapa extract_b).
    [ -n "$WORKERS" ] && command+=(--workers "$WORKERS")
    if step "E1, fold $fold (embeddings, escores A e B, métricas, latência; sem treino)" "${command[@]}"; then
      # A análise aceita qualquer subconjunto de folds concluídos e marca o resultado como parcial.
      step "E1: análise com os folds concluídos até aqui" \
        "${MOD_PY[@]}" -m irisauth.experiments.e1_analysis --config "$RUN_CONFIG" || true
    else
      rc=1
      echo "AVISO: o fold $fold falhou no E1; seguindo para o próximo. Repita o comando depois para retomá-lo."
    fi
  done
  return "$rc"
}

ready_folds() {
  # folds (dos pedidos) que já têm modelo treinado e embeddings do Thousand
  FOLD_STATE="$(fold_state)" || return 1
  printf '%s\n' "$FOLD_STATE" | awk '$2 == 1 && $3 == 1 {printf "%s%s", sep, $1; sep = " "}'
}

phase_e2() {
  local ready
  ready="$(ready_folds)" || return 1
  if [ -z "$ready" ]; then
    echo "ERRO: nenhum dos folds ($FOLDS) tem modelo e embeddings do Thousand; rode antes as fases train e e1." >&2
    FAILURES="$FAILURES [E2: sem folds prontos]"
    return 1
  fi
  [ "$ready" = "$FOLDS" ] || echo "AVISO: o E2 vai rodar só nos folds prontos ($ready); pedidos: $FOLDS"
  # shellcheck disable=SC2086
  step "E2 (folds $ready): limiares, desempenho protegido, desvinculação, ciclo de vida, vazão, relatório" \
    "${MOD_PY[@]}" -m irisauth.experiments.e2_run --config "$RUN_CONFIG" --folds $ready
}

phase_e3() {
  local fold rc=0
  for fold in $FOLDS; do
    step "E3, fold $fold (detector de íris sintéticas)" \
      "${MOD_PY[@]}" -m irisauth.experiments.e3_run --config "$RUN_CONFIG" --folds "$fold" || rc=1
  done
  return "$rc"
}

phase_analysis() {
  local rc=0 ready
  step "E1: análise estatística, tabelas e figuras" \
    "${MOD_PY[@]}" -m irisauth.experiments.e1_analysis --config "$RUN_CONFIG" || rc=1
  if ls "$RESULTS"/e2/estado/*.json >/dev/null 2>&1; then
    ready="$(ready_folds)"
    if [ -n "$ready" ]; then
      # shellcheck disable=SC2086
      step "E2: relatório (tabelas, figuras, metas)" \
        "${MOD_PY[@]}" -m irisauth.experiments.e2_run --config "$RUN_CONFIG" --folds $ready --steps report || rc=1
    fi
  else
    echo "(E2 ainda sem saídas: relatório não gerado)"
  fi
  FOLD_STATE="$(fold_state)" || return 1
  if [ -n "$(folds_where 4 1)" ]; then
    step "E3: relatório" "${MOD_PY[@]}" -m irisauth.experiments.e3_run --config "$RUN_CONFIG" --report-only || rc=1
  else
    echo "(E3 sem escores: relatório não gerado)"
  fi
  return "$rc"
}

echo "=============================================================================================="
echo " run_full: fase '$PHASE' | perfil '$PROFILE' (DADOS REAIS) | folds: $FOLDS"
echo " início: $PHASE_START_ISO | PID $$ | log: $LOG"
echo "=============================================================================================="
preflight

RC=0
case "$PHASE" in
  train) phase_train || RC=1 ;;
  prepare) phase_prepare || RC=1 ;;
  pilot) phase_pilot || RC=1 ;;
  extract) phase_extract || RC=1 ;;
  e1) phase_e1 || RC=1 ;;
  e2) phase_e2 || RC=1 ;;
  e3) phase_e3 || RC=1 ;;
  analysis) phase_analysis || RC=1 ;;
  all)
    if phase_prepare; then
      phase_e1 || RC=1
      phase_e2 || RC=1
      if [ "$E3_ENABLED" = "1" ]; then
        phase_e3 || RC=1
      else
        echo
        echo "(E3 fora da campanha: e3.enabled = false no perfil. Para rodá-lo: scripts/run_full.sh e3)"
      fi
      phase_analysis || RC=1
    else
      RC=1
    fi
    ;;
esac

if [ "$RC" -ne 0 ]; then
  FINAL_STATUS="com falhas:$FAILURES"
fi
trap - INT TERM
finish "$FINAL_STATUS"
if [ "$RC" -ne 0 ]; then
  echo "   Etapas com falha:$FAILURES"
  echo "   Corrija a causa (veja o log) e repita o mesmo comando: o que já está pronto não é refeito."
fi
exit "$RC"
