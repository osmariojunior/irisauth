#!/usr/bin/env bash
# Congela uma cópia do código para uma execução longa (treino, extração, experimento completo).
#
# Por quê: o pacote `irisauth` está instalado em modo editável, então um processo iniciado horas depois
# (o treino do fold seguinte, uma retomada) importaria o código como estiver no disco naquele momento.
# A cópia congelada garante que todas as repetições de uma execução usem exatamente o mesmo código e a
# mesma configuração, mesmo que o repositório continue sendo editado, e deixa um manifesto SHA-256 que
# identifica esse código nos metadados dos resultados.
#
# Uso:
#   scripts/freeze_code.sh <rótulo>            # ex.: scripts/freeze_code.sh e1_treino
#
# Cria execucoes/<AAAA-MM-DD_HHMM>_<rótulo>/ com:
#   src/ configs/ scripts/ requirements/ pyproject.toml* Makefile   cópias somente leitura
#   docs/protocolo.md docs/execucao_dados_reais.md   o protocolo vigente no momento do congelamento
#   MANIFESTO_SHA256.txt   SHA-256 de cada arquivo copiado (ordenado por caminho)
#   CODIGO_ID              SHA-256 do manifesto: o identificador do código desta execução
#   LEIA-ME.txt            como usar e de onde veio
# (*) pyproject.toml é copiado como pyproject.toml.congelado, para que a cópia não seja confundida com a
#     raiz do projeto: dados, artefatos e resultados continuam sendo os do repositório.
#
# Para executar com o código congelado, use scripts/run_frozen.sh (do repositório ou da própria cópia).
# Nada sob data/, artifacts/, results/, secrets/ ou blockchain/ é copiado.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"

die() { echo "ERRO: $*" >&2; exit 1; }

[ $# -eq 1 ] || { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
LABEL="$1"
case "$LABEL" in
  *[!a-zA-Z0-9_-]*|"") die "rótulo inválido: use só letras, dígitos, '_' e '-'" ;;
esac
[ -f "$ROOT/pyproject.toml" ] || die "pyproject.toml não encontrado em $ROOT (rode a partir do repositório)"
[ -d "$ROOT/src/irisauth" ] || die "src/irisauth não encontrado em $ROOT"

STAMP="$(date +%Y-%m-%d_%H%M)"
DEST="$ROOT/execucoes/${STAMP}_${LABEL}"
[ ! -e "$DEST" ] || die "já existe: $DEST"
mkdir -p "$DEST"

copy_tree() {
  # copia um diretório sem caches nem artefatos de compilação
  rsync -a \
    --exclude '__pycache__/' --exclude '*.pyc' --exclude '.pytest_cache/' \
    --exclude '*.egg-info/' --exclude '.DS_Store' \
    "$ROOT/$1/" "$DEST/$1/"
}

for dir in src configs scripts requirements; do
  [ -d "$ROOT/$dir" ] || die "diretório ausente: $dir"
  copy_tree "$dir"
done
cp "$ROOT/pyproject.toml" "$DEST/pyproject.toml.congelado"
[ -f "$ROOT/Makefile" ] && cp "$ROOT/Makefile" "$DEST/Makefile"
# Protocolo e instruções de execução entram na cópia para ficarem datados junto com o código:
# o protocolo (inclusive o de convergência) tem de estar escrito antes do primeiro treino válido.
mkdir -p "$DEST/docs"
for doc in protocolo.md execucao_dados_reais.md; do
  if [ -f "$ROOT/docs/$doc" ]; then cp "$ROOT/docs/$doc" "$DEST/docs/$doc"; fi
done

(
  cd "$DEST"
  # manifesto: um SHA-256 por arquivo, em ordem estável de caminho
  find . -type f ! -name MANIFESTO_SHA256.txt ! -name CODIGO_ID ! -name LEIA-ME.txt -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 shasum -a 256 > MANIFESTO_SHA256.txt
  shasum -a 256 MANIFESTO_SHA256.txt | awk '{print $1}' > CODIGO_ID
)
CODE_ID="$(cat "$DEST/CODIGO_ID")"
N_FILES="$(wc -l < "$DEST/MANIFESTO_SHA256.txt" | tr -d ' ')"

cat > "$DEST/LEIA-ME.txt" <<EOF
Cópia congelada do código do projeto, criada em $(date '+%Y-%m-%d %H:%M:%S %z').
Origem: $ROOT
Rótulo: $LABEL
Arquivos: $N_FILES
Identificador do código (SHA-256 do manifesto): $CODE_ID

Para executar um módulo com este código (dados, artefatos e resultados continuam no repositório):

  scripts/run_frozen.sh $DEST -m irisauth.<módulo> --config configs/full.yaml ...

Para conferir que a cópia não foi alterada:

  cd $DEST && shasum -a 256 -c MANIFESTO_SHA256.txt

Não edite os arquivos desta pasta. Para mudar o código, edite o repositório e congele de novo.
EOF

chmod -R a-w "$DEST"

echo "Código congelado em: $DEST"
echo "Arquivos: $N_FILES"
echo "CODIGO_ID: $CODE_ID"
