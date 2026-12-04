#!/usr/bin/env bash
# Executa o Python do projeto usando o código de uma cópia congelada (ver scripts/freeze_code.sh).
#
# Uso:
#   scripts/run_frozen.sh <pasta da cópia> <argumentos do python...>
#
# Exemplo:
#   scripts/run_frozen.sh execucoes/2026-11-11_2030_e1_treino -m irisauth.models.train \
#       --config configs/full.yaml --fold 0
#
# O que faz:
#   * confere a integridade da cópia (shasum -c MANIFESTO_SHA256.txt) e recusa se algo mudou;
#   * exporta PYTHONPATH=<cópia>/src (tem precedência sobre a instalação editável), IRISAUTH_ROOT=<raiz
#     do repositório> (dados, artefatos e resultados são os do repositório) e IRISAUTH_CODE_ID=<SHA-256
#     do manifesto>;
#   * entra na pasta da cópia, para que caminhos relativos como configs/full.yaml sejam os congelados;
#   * confere que `irisauth` foi mesmo importado da cópia e só então executa.
# Variáveis de ambiente já definidas (IRISAUTH_DEVICE etc.) são preservadas.

set -euo pipefail

die() { echo "ERRO: $*" >&2; exit 1; }

[ $# -ge 2 ] || { sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

FROZEN="$(cd "$1" 2>/dev/null && pwd -P)" || die "pasta não encontrada: $1"
shift
[ -f "$FROZEN/MANIFESTO_SHA256.txt" ] && [ -f "$FROZEN/CODIGO_ID" ] && [ -d "$FROZEN/src/irisauth" ] \
  || die "$FROZEN não é uma cópia congelada (faltam MANIFESTO_SHA256.txt, CODIGO_ID ou src/irisauth)"

# raiz do repositório: execucoes/<cópia>/ fica dois níveis abaixo dela
ROOT="$(cd "$FROZEN/../.." && pwd -P)"
[ -f "$ROOT/pyproject.toml" ] || die "raiz do repositório não encontrada a partir de $FROZEN"
PYTHON="$ROOT/.venv/bin/python"
[ -x "$PYTHON" ] || die "ambiente não encontrado: $PYTHON"

(
  cd "$FROZEN"
  shasum -a 256 -c --quiet MANIFESTO_SHA256.txt >/dev/null 2>&1
) || die "a cópia congelada foi alterada (shasum -c MANIFESTO_SHA256.txt falhou em $FROZEN)"
[ "$(shasum -a 256 "$FROZEN/MANIFESTO_SHA256.txt" | awk '{print $1}')" = "$(cat "$FROZEN/CODIGO_ID")" ] \
  || die "CODIGO_ID não confere com o manifesto em $FROZEN"

export PYTHONPATH="$FROZEN/src"
export IRISAUTH_ROOT="$ROOT"
export IRISAUTH_CODE_ID="$(cat "$FROZEN/CODIGO_ID")"
export IRISAUTH_CODE_DIR="$FROZEN"

cd "$FROZEN"
IMPORTED="$("$PYTHON" -c 'import irisauth, pathlib; print(pathlib.Path(irisauth.__file__).resolve().parent)')"
[ "$IMPORTED" = "$FROZEN/src/irisauth" ] \
  || die "irisauth seria importado de $IMPORTED, e não da cópia congelada"

exec "$PYTHON" "$@"
