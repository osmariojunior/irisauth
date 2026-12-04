#!/usr/bin/env bash
# Verificação de ponta a ponta no perfil de FUMAÇA (dados SINTÉTICOS), a partir de um estado limpo.
#
# Uso:
#   scripts/smoke.sh [opções]            (ou: make smoke)
#
# O que faz, nesta ordem:
#   0. confere o ambiente (.venv, .venv-openiris, Hardhat) e a porta do nó do E2;
#   1. APAGA artifacts/smoke, results/smoke e data/smoke (somente o perfil de fumaça; ver "Segurança");
#   2. gera os dados sintéticos (irisauth.data.synthetic);
#   3. prepara manifestos, partições, pares e caches (irisauth.data.prepare --cache);
#   4. treino do sistema A em todos os folds do perfil (protocol.folds; irisauth.experiments.e1_run
#      --steps train). O e1_run só treina quando a etapa train é pedida, como no perfil completo;
#   5. E1 dos mesmos folds, sem treino: embeddings, escores A, open-iris (--workers 2), escores B,
#      métricas e latência (irisauth.experiments.e1_run);
#   6. análise do E1 (irisauth.experiments.e1_analysis);
#   7. E2 completo: limiares, desempenho protegido, desvinculação, ciclo de vida no nó Hardhat,
#      vazão e relatório (irisauth.experiments.e2_run);
#   8. E3 para todos os folds do perfil (irisauth.experiments.e3_run);
#   9. confere se as saídas esperadas existem e grava results/smoke/smoke_run.json (resumo desta
#      execução; o histórico de execuções fica em results/smoke/smoke_runs/).
#
# A repetição é o FOLD da validação cruzada por indivíduo; o perfil de fumaça executa os folds de
# protocol.folds (dois). Os nomes de arquivos e diretórios vêm de irisauth.data.layout (fold<K>).
#
# Opções:
#   --keep-data    não apaga nem regenera data/smoke (imagens sintéticas, manifestos, partições, pares)
#   --no-clean     não apaga nada: retoma uma execução anterior (cada etapa pula o que já está pronto)
#   --skip-e3      não executa o E3 (opcional no roteiro)
#   --device D     dispositivo do TensorFlow: auto | cpu | gpu (padrão: IRISAUTH_DEVICE, se definida, senão
#                  o do perfil; exporta IRISAUTH_DEVICE). Com IRISAUTH_DEVICE=cpu no ambiente (ex.:
#                  IRISAUTH_DEVICE=cpu make smoke), o treino e todos os módulos rodam em CPU
#   -h, --help     mostra esta ajuda
#
# Treino real em andamento: se a trava do treino do perfil completo (artifacts/full/train.lock)
# estiver tomada, a fumaça só roda em CPU (IRISAUTH_DEVICE=cpu ou --device cpu), com aviso; na GPU,
# recusa. Mesmo em CPU, o plano de execução pede que a fumaça rode só entre trabalhos reais.
#
# Segurança: a limpeza só acontece se o perfil carregado for "smoke", tiver a seção `synthetic`, e
# cada diretório a apagar estiver dentro do repositório, sob um componente de caminho chamado
# "smoke". As pastas de imagens só são apagadas se tiverem o marcador de dados sintéticos
# (LEIA-ME.txt). Os dados reais (data/raw) e o perfil completo (artifacts/full, results/full)
# nunca são tocados.
#
# ATENÇÃO: os números do perfil de fumaça verificam apenas o encanamento. NÃO são resultados
# experimentais e não devem ser publicados como resultado.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"
OPENIRIS_PYTHON="$ROOT/.venv-openiris/bin/python"
CONFIG="$ROOT/configs/smoke.yaml"

CLEAN=1
KEEP_DATA=0
RUN_E3=1
DEVICE=""

usage() {
  awk 'NR == 1 {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "$0"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --keep-data) KEEP_DATA=1 ;;
    --no-clean) CLEAN=0 ;;
    --skip-e3) RUN_E3=0 ;;
    --device)
      [ $# -ge 2 ] || { echo "ERRO: --device exige um valor (auto, cpu ou gpu)" >&2; exit 2; }
      DEVICE="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERRO: opção desconhecida: '$1' (use --help)" >&2; exit 2 ;;
  esac
  shift
done

case "$DEVICE" in
  ""|auto|cpu|gpu) ;;
  *) echo "ERRO: --device deve ser auto, cpu ou gpu (recebido: '$DEVICE')" >&2; exit 2 ;;
esac
[ -n "$DEVICE" ] && export IRISAUTH_DEVICE="$DEVICE"
case "${IRISAUTH_DEVICE:-}" in
  ""|auto|cpu|gpu) ;;
  *) echo "ERRO: IRISAUTH_DEVICE deve ser auto, cpu ou gpu (recebido: '$IRISAUTH_DEVICE')" >&2; exit 2 ;;
esac
OPENIRIS_WORKERS=2   # open-iris na fumaça: 2 processos (a máquina tem 16 GB e pode estar treinando)

fail() {
  echo "ERRO: $*" >&2
  exit 1
}

# ---------------------------------------------------------------------------------------------
# 0. Ambiente
# ---------------------------------------------------------------------------------------------
[ -x "$PYTHON" ] || fail "ambiente .venv não encontrado (rode: make setup)"
[ -x "$OPENIRIS_PYTHON" ] || fail "ambiente .venv-openiris não encontrado (rode: make setup)"
[ -f "$CONFIG" ] || fail "configuração não encontrada: $CONFIG"
command -v node >/dev/null 2>&1 || fail "Node.js não encontrado no PATH (necessário para o nó Hardhat do E2)"
[ -x "$ROOT/blockchain/node_modules/.bin/hardhat" ] || fail "Hardhat não instalado (rode: make setup)"

# Caminhos do perfil, lidos da própria configuração (uma linha "chave=valor" por caminho).
PROFILE_INFO="$("$PYTHON" - "$CONFIG" <<'PY'
import sys
from irisauth.config import load_config
from irisauth.data import layout

cfg = load_config(sys.argv[1])
if cfg.profile != "smoke" or "synthetic" not in cfg:
    sys.exit("ERRO: scripts/smoke.sh só roda no perfil de fumaça (profile: smoke, com a seção synthetic)")
print(f"RESULTS={cfg.paths.results}")
print(f"ARTIFACTS={cfg.paths.artifacts}")
print(f"E2_PORT={int(cfg.e2.get('node_port', 8546))}")
print("FOLDS=" + " ".join(str(k) for k in layout.folds(cfg)))
PY
)" || exit 1
RESULTS="$(printf '%s\n' "$PROFILE_INFO" | sed -n 's/^RESULTS=//p')"
ARTIFACTS="$(printf '%s\n' "$PROFILE_INFO" | sed -n 's/^ARTIFACTS=//p')"
E2_PORT="$(printf '%s\n' "$PROFILE_INFO" | sed -n 's/^E2_PORT=//p')"
FOLDS="$(printf '%s\n' "$PROFILE_INFO" | sed -n 's/^FOLDS=//p')"
[ -n "$RESULTS" ] && [ -n "$ARTIFACTS" ] && [ -n "$E2_PORT" ] && [ -n "$FOLDS" ] \
  || fail "não foi possível ler os caminhos do perfil em $CONFIG"

# Treino real em andamento (trava do perfil completo): só em CPU, com aviso.
REAL_TRAINING="$("$PYTHON" - "$ROOT/configs/full.yaml" <<'PY' 2>/dev/null || true
import sys
from pathlib import Path

from irisauth.config import load_config
from irisauth.models.train import lock_status

if Path(sys.argv[1]).is_file():
    status = lock_status(load_config(sys.argv[1]))
    if status["held"]:
        holder = status.get("holder") or {}
        print(f"PID {holder.get('pid', '?')}, fold {holder.get('fold', '?')}")
PY
)"
if [ -n "$REAL_TRAINING" ]; then
  if [ "${IRISAUTH_DEVICE:-}" != "cpu" ]; then
    fail "há um treino real em andamento ($REAL_TRAINING). A fumaça não disputa a GPU com ele: rode depois, ou em CPU com IRISAUTH_DEVICE=cpu make smoke (ou --device cpu)"
  fi
  echo "AVISO: há um treino real em andamento ($REAL_TRAINING); a fumaça roda em CPU e deixa o treino mais lento." >&2
fi

port_busy() {
  "$PYTHON" - "$1" <<'PY'
import socket, sys
with socket.socket() as probe:
    probe.settimeout(0.5)
    sys.exit(0 if probe.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
PY
}
if port_busy "$E2_PORT"; then
  fail "a porta $E2_PORT (e2.node_port) está ocupada; encerre o processo que a usa antes de rodar a fumaça"
fi

# ---------------------------------------------------------------------------------------------
# 1. Limpeza (somente o perfil de fumaça)
# ---------------------------------------------------------------------------------------------
if [ "$CLEAN" = "1" ]; then
  echo "== [limpeza] apagando as saídas do perfil de fumaça =="
  "$PYTHON" - "$CONFIG" "$KEEP_DATA" <<'PY'
import shutil
import sys
from pathlib import Path

from irisauth.config import load_config
from irisauth.data.index import is_synthetic_dir

cfg = load_config(sys.argv[1])
keep_data = sys.argv[2] == "1"
root = Path(cfg.project_root).resolve()
if cfg.profile != "smoke" or "synthetic" not in cfg:
    sys.exit("ERRO: limpeza recusada: o perfil carregado não é o de fumaça")

names = ["artifacts", "results"] + ([] if keep_data else ["pairs", "splits", "manifests", "raw"])
targets = []
for name in names:
    path = Path(cfg.paths[name]).resolve()
    try:
        relative = path.relative_to(root)
    except ValueError:
        sys.exit(f"ERRO: limpeza recusada: paths.{name} ({path}) fica fora do repositório")
    if "smoke" not in relative.parts:
        sys.exit(f"ERRO: limpeza recusada: paths.{name} ({path}) não está sob um diretório 'smoke'")
    if name == "raw" and path.is_dir():
        for child in sorted(path.iterdir()):
            if child.is_dir() and not is_synthetic_dir(child):
                sys.exit(f"ERRO: limpeza recusada: {child} não tem o marcador de dados sintéticos (LEIA-ME.txt)")
    targets.append(path)

for path in targets:
    if path.exists():
        shutil.rmtree(path)
        print(f"  apagado: {path}")
    else:
        print(f"  (não existia: {path})")
PY
fi

mkdir -p "$RESULTS"
LOG="$RESULTS/smoke_run.log"
STEPS_FILE="$RESULTS/.smoke_steps.tsv"
: > "$STEPS_FILE"
START_ISO="$(date '+%Y-%m-%dT%H:%M:%S%z')"
START_EPOCH="$(date +%s)"
RUN_RECORD="$RESULTS/smoke_runs/run_$(date '+%Y%m%d_%H%M%S').json"
mkdir -p "$RESULTS/smoke_runs"

write_summary() {
  # Grava o resumo desta execução (a partir das etapas registradas até aqui) no histórico
  # results/smoke/smoke_runs/ e o copia para results/smoke/smoke_run.json (execução mais recente).
  "$PYTHON" - "$STEPS_FILE" "$RUN_RECORD" "$START_ISO" "$START_EPOCH" "$1" "$CLEAN" "$KEEP_DATA" "$RUN_E3" <<'PY' || true
import json
import os
import sys
import time

steps_file, out, started, start_epoch, status, clean, keep_data, run_e3 = sys.argv[1:9]
steps = []
with open(steps_file, encoding="utf-8") as fh:
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 4:
            steps.append({"step": parts[0], "exit_code": int(parts[1]), "seconds": int(parts[2]), "description": parts[3]})
payload = {
    "aviso": "PERFIL DE FUMAÇA (dados sintéticos): verificação de encanamento; NÃO é resultado experimental.",
    "status": status,
    "started_at": started,
    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "seconds": int(time.time()) - int(start_epoch),
    "clean_start": clean == "1",
    "data_regenerated": clean == "1" and keep_data != "1",
    "e3_included": run_e3 == "1",
    "device_override": os.environ.get("IRISAUTH_DEVICE"),
    "load_average_end": list(os.getloadavg()),
    "steps": steps,
}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, ensure_ascii=False)
    fh.write("\n")
PY
  cp -f "$RUN_RECORD" "$RESULTS/smoke_run.json" 2>/dev/null || true
}

run_step() {
  # run_step <id> <descrição> <comando...>: executa, mede e registra; para tudo se falhar.
  local id="$1" description="$2"
  shift 2
  local t0 rc=0 seconds
  t0="$(date +%s)"
  echo
  echo "== [$id] $description =="
  echo "+ $*"
  "$@" || rc=$?
  seconds=$(( $(date +%s) - t0 ))
  printf '%s\t%s\t%s\t%s\n' "$id" "$rc" "$seconds" "$description" >> "$STEPS_FILE"
  if [ "$rc" -ne 0 ]; then
    echo
    echo "ERRO: a etapa [$id] falhou com código $rc após ${seconds} s (log: $LOG)" >&2
    write_summary "falhou em $id"
    exit "$rc"
  fi
  echo "-- [$id] concluída em ${seconds} s"
}

check_outputs() {
  "$PYTHON" - "$CONFIG" "$RUN_E3" <<'PY'
import json
import sys
from pathlib import Path

from irisauth.config import load_config
from irisauth.data import layout
from irisauth.experiments import common
from irisauth.experiments.e1_run import latency_file, metrics_file
from irisauth.models.embedder import META_FILENAME, MODEL_FILENAME
from irisauth.mvp.thresholds import thresholds_path
from irisauth.protection.settings import protected_scores_path

cfg = load_config(sys.argv[1])
with_e3 = sys.argv[2] == "1"
folds = layout.folds(cfg)
artifacts, results = Path(cfg.paths.artifacts), Path(cfg.paths.results)
expected: list[Path] = []
for fold in folds:
    model_dir = layout.e1_dir(cfg, fold)
    fold_results = common.fold_results_dir(cfg, fold)
    test_pairs = layout.thousand_pairset_name("test", fold)
    expected += [model_dir / MODEL_FILENAME, model_dir / META_FILENAME, model_dir / "history.csv",
                 thresholds_path(model_dir)]
    expected += [layout.embeddings_path(cfg, fold, d) for d in ("thousand", "interval", "lamp")]
    for pairset in common.e1_pairsets(cfg, fold):
        for system in (common.SYSTEM_A, common.SYSTEM_B):
            expected.append(common.scores_file(cfg, fold, system, pairset))
            expected.append(metrics_file(cfg, fold, system, pairset))
    expected += [latency_file(cfg, fold, common.SYSTEM_B, test_pairs), fold_results / "latencia.json",
                 fold_results / "metricas.csv"]
    for scenario in ("secret", "stolen", "unlinkability"):
        expected.append(protected_scores_path(cfg, fold, scenario, test_pairs))
    if with_e3:
        from irisauth.experiments.e3_data import e3_dir
        from irisauth.experiments.e3_run import META_FILENAME as E3_META, MODEL_FILENAME as E3_MODEL, SCORES_FILENAME

        e3 = e3_dir(cfg, fold)
        expected += [e3 / E3_MODEL, e3 / E3_META, e3 / SCORES_FILENAME]
expected += [layout.codes_path(cfg, d) for d in ("thousand", "interval", "lamp")]
e1_results = common.e1_results_dir(cfg)
expected += [e1_results / n for n in ("e1_summary.json", "e1_relatorio.md", "environment.json", "PERFIL.json")]
expected += [results / "e2" / n for n in ("e2_summary.json", "relatorio_e2.md", "ambiente.json")]
if with_e3:
    expected += [results / "e3" / n for n in ("e3_summary.json", "e3_tabelas.md", "e3_tabelas.tex")]

missing = [p for p in expected if not p.is_file() or p.stat().st_size == 0]
problems = [f"saída ausente ou vazia: {p}" for p in missing]
# Esquema antigo (repetições por semente): nada com "seed<N>" no nome pode ter sido gerado.
for root in (artifacts, results):
    old = sorted(p for p in root.rglob("*seed[0-9]*")) if root.is_dir() else []
    problems += [f"saída com nome do esquema antigo (semente): {p}" for p in old[:10]]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


e1 = load(e1_results / "e1_summary.json")
if e1:
    if e1.get("is_experimental_result") is not False or e1.get("synthetic_data") is not True:
        problems.append("e1_summary.json não está marcado como dado sintético / não resultado")
    done = (e1.get("folds") or {}).get("done")
    if done != folds:
        problems.append(f"E1: folds concluídos {done}, esperados {folds}")
e2 = load(results / "e2" / "e2_summary.json")
if e2:
    if e2.get("is_experimental_result") is not False:
        problems.append("e2_summary.json não está marcado como não resultado")
    if e2.get("pending_steps"):
        problems.append(f"E2: etapas pendentes {e2.get('pending_steps')}")
    if [int(k) for k in e2.get("folds", [])] != folds:
        problems.append(f"E2: folds {e2.get('folds')}, esperados {folds}")
if with_e3:
    e3 = load(results / "e3" / "e3_summary.json")
    if e3:
        if e3.get("synthetic_data") is not True:
            problems.append("e3_summary.json não está marcado como dado sintético")
        if [int(k) for k in e3.get("folds", [])] != folds or e3.get("missing_folds"):
            problems.append(f"E3: folds {e3.get('folds')} (faltando {e3.get('missing_folds')}), esperados {folds}")

print(f"saídas conferidas: {len(expected) - len(missing)} de {len(expected)} arquivos esperados presentes")
if problems:
    for line in problems:
        print("PROBLEMA: " + line)
    sys.exit(1)
PY
}

main() {
  echo "=============================================================================================="
  echo " PERFIL DE FUMAÇA: dados SINTÉTICOS. Verifica o encanamento; NÃO produz resultado experimental."
  echo "=============================================================================================="
  echo "início: $START_ISO | folds: $FOLDS | limpeza: $CLEAN | manter dados: $KEEP_DATA | E3: $RUN_E3 | dispositivo: ${IRISAUTH_DEVICE:-perfil} | open-iris: $OPENIRIS_WORKERS processos"
  echo "carga do sistema: $(uptime | sed 's/.*load averages*: *//')"

  run_step dados "dados sintéticos (irisauth.data.synthetic)" \
    "$PYTHON" -m irisauth.data.synthetic --config "$CONFIG"
  run_step preparo "manifestos, partições, pares e caches (irisauth.data.prepare --cache)" \
    "$PYTHON" -m irisauth.data.prepare --config "$CONFIG" --cache
  run_step e1_treino "E1: treino do sistema A (folds $FOLDS)" \
    "$PYTHON" -m irisauth.experiments.e1_run --config "$CONFIG" --steps train
  run_step e1 "E1: embeddings, escores A, open-iris, escores B, métricas e latência (folds $FOLDS)" \
    "$PYTHON" -m irisauth.experiments.e1_run --config "$CONFIG" --workers "$OPENIRIS_WORKERS"
  run_step e1_analise "E1: análise estatística, tabelas e figuras" \
    "$PYTHON" -m irisauth.experiments.e1_analysis --config "$CONFIG"
  run_step e2 "E2: BioHashing, desvinculação, ciclo de vida no nó Hardhat, vazão e relatório" \
    "$PYTHON" -m irisauth.experiments.e2_run --config "$CONFIG"
  if [ "$RUN_E3" = "1" ]; then
    run_step e3 "E3: detecção de íris sintéticas (folds $FOLDS)" \
      "$PYTHON" -m irisauth.experiments.e3_run --config "$CONFIG"
  fi
  run_step conferencia "conferência das saídas esperadas" check_outputs

  write_summary "ok"
  local total=$(( $(date +%s) - START_EPOCH ))
  echo
  echo "=============================================================================================="
  echo " FUMAÇA CONCLUÍDA em ${total} s ($(( total / 60 )) min). Resumo: $RESULTS/smoke_run.json"
  echo " Relatórios: $RESULTS/e1/e1_relatorio.md | $RESULTS/e2/relatorio_e2.md | $RESULTS/e3/e3_tabelas.md"
  echo " Lembrete: dados sintéticos. Nenhum número acima é resultado experimental."
  echo "=============================================================================================="
}

set +e
main 2>&1 | tee -a "$LOG"
STATUS="${PIPESTATUS[0]}"
set -e
rm -f "$STEPS_FILE"
exit "$STATUS"
