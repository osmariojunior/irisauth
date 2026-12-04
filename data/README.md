# Dados

Este diretório **não é versionado** (ver `.gitignore`), exceto este arquivo. As
imagens do CASIA-IrisV4 não podem ser redistribuídas pelo repositório.

```
data/
├── README.md        este arquivo
├── raw/             pacote oficial CASIA-IrisV4 (você coloca aqui)
├── manifests/       <dataset>.csv + <dataset>_summary.json + prepare_summary.json + registro_sha256.txt (gerados)
├── splits/          thousand_fold<K>.json (um por fold) + thousand_folds.json (gerados)
├── pairs/           <nome>.npz (gerados)
└── smoke/           perfil de fumaça: dados SINTÉTICOS (gerados; não são CASIA)
    ├── raw/  manifests/  splits/  pairs/
```

## 1. Onde colocar o CASIA-IrisV4

Baixe o pacote oficial completo (arquivo único de cerca de 1,86 GB) diretamente do
CASIA e extraia os subconjuntos usados em `data/raw/`, um diretório por subconjunto:

```
data/raw/
├── CASIA-Iris-Thousand/YYY/E/S5YYYENN.jpg    640x480   treino e teste principal (E1, E2)
├── CASIA-Iris-Interval/YYY/E/S1YYYENN.jpg    320x280   teste entre sensores (E1)
├── CASIA-Iris-Lamp/YYY/E/S2YYYENN.jpg        640x480   teste entre sensores (E1)
└── CASIA-Iris-Syn/YYY/S6YYYSNN.jpg           640x480   opcional (E3)
```

`YYY` = indivíduo (no Syn, a classe), `E` = olho (`L` ou `R`), `NN` = índice da imagem.

O índice é tolerante ao que costuma aparecer em espelhos públicos: pasta aninhada
duas vezes (`CASIA-Iris-Thousand/CASIA-Iris-Thousand/...`), `Thumbs.db`, `.DS_Store`,
extensões `.jpg/.jpeg/.bmp/.png` e maiúsculas/minúsculas. Os nomes dos diretórios
dos subconjuntos são configuráveis em `configs/base.yaml` (seção `datasets`).
Apenas o Thousand é obrigatório; subconjuntos ausentes geram aviso e os
experimentos que dependem deles não rodam.

Os demais subconjuntos do V4 (Twins, Distance) não são usados.

## 2. Fonte e termos de uso (citar em toda publicação)

- **Fonte:** CASIA Iris Image Database V4.0 (CASIA-IrisV4), Center for Biometrics and
  Security Research (CBSR), National Laboratory of Pattern Recognition, Institute of
  Automation, Chinese Academy of Sciences (CASIA).
  Página oficial: <http://english.ia.cas.cn/db/201610/t20161026_169399.html>
  (distribuição histórica: <http://biometrics.idealtest.org/>).
- **Termos:** uso para pesquisa e ensino; não redistribuir as imagens; reconhecer a
  fonte em toda publicação. O texto de reconhecimento pedido pelo CASIA é, em
  essência: *"Portions of the research in this paper use the CASIA-IrisV4 collected
  by the Chinese Academy of Sciences' Institute of Automation (CASIA)"*, acompanhado
  da referência ao endereço da base. **Confira e copie a redação exata do termo
  exibido no momento do download** e registre na publicação a data do download e,
  de preferência, o hash do arquivo baixado (`shasum -a 256 <arquivo>`).
- Se o pacote vier de um espelho (ex.: Kaggle) em vez do site oficial, registre
  isso explicitamente; o recomendado é o download direto do CASIA.

## 3. Como preparar

```bash
# perfil completo (dados reais em data/raw)
.venv/bin/python -m irisauth.data.prepare --config configs/full.yaml

# perfil de fumaça (gera os dados sintéticos se ainda não existirem)
.venv/bin/python -m irisauth.data.prepare --config configs/smoke.yaml
```

`prepare` executa, nesta ordem, e imprime um resumo (também gravado em
`manifests/prepare_summary.json`):

1. `irisauth.data.index`: varre cada subconjunto, decodifica todas as imagens, calcula o
   SHA-256 dos bytes de cada arquivo (coluna `content_sha256`), grava
   `manifests/<dataset>.csv` e `manifests/<dataset>_summary.json` (indivíduos,
   classes, imagens, imagens por classe, resoluções, arquivos ilegíveis ou
   duplicados; os grupos de arquivos idênticos e se algum cruza classes ou indivíduos)
   e compara com as contagens oficiais, avisando sem falhar.
2. `irisauth.data.splits`: validação cruzada k-fold do Thousand, disjunta por indivíduo.
   Grava `splits/thousand_fold<K>.json` para TODOS os folds (qualquer que seja
   `protocol.folds`) e o mapa derivado `splits/thousand_folds.json`. Perfil completo:
   5 folds; em cada fold 200 indivíduos de teste (cada indivíduo é teste em exatamente um
   fold), 80 de validação (seleção de modelo) e 720 de treino. A construção exata está no
   topo de `src/irisauth/data/splits.py` e em `configs/base.yaml`.
3. `irisauth.data.pairs`: conjuntos de pares `thousand_test_fold<K>` e
   `thousand_val_fold<K>` (para os folds de `protocol.folds`), `interval_all` e `lamp_all`.
   Todo par cujas duas imagens têm o mesmo `content_sha256` é excluído, genuíno ou impostor,
   antes de contar e de amostrar; as contagens excluídas ficam nos metadados.
4. Conferência: cada arquivo de pares é reaberto e conferido contra o manifesto e a
   partição (classe, indivíduo e hash rederivados pelo `image_id`); as contagens por
   arquivo são impressas. O resumo também traz os indivíduos em comum entre cada par de folds.
5. Com `--cache`: cache de imagens pré-processadas (`artifacts/<perfil>/cache`), usado pelo
   treino, com o SHA-256 do `.npy` e a versão do OpenCV registrados e conferidos.

Tudo é retomável: o que já existe e confere é mantido. Se os dados ou o protocolo
mudarem, manifestos, partições e pares existentes **não** são sobrescritos em silêncio: o
comando falha e pede `--force`.

**Ordem obrigatória no perfil completo** (cada item amarra o seguinte por hash, e os pares de
validação e o cache entram na impressão digital do treino): manifestos com `content_sha256` →
partições → pares com a exclusão dos idênticos →
`python -m irisauth.data.prepare --config configs/full.yaml --force --cache` → registro do
SHA-256 de cada manifesto, partição, par e cache (`manifests/registro_sha256.txt`) →
congelamento do código → treino. Esse `--force` roda **uma vez**, antes do primeiro treino.
Depois que o fold 0 começa, ninguém roda `prepare --force` no perfil completo: rode sem
`--force`, que reconfere tudo e recusa qualquer divergência.

Artefatos do esquema antigo (repetições por semente: `splits/thousand_seed<SEED>.json`,
`pairs/thousand_<parte>_seed<SEED>.npz`, manifesto sem `content_sha256`, conjunto de pares sem
`identical_rule`) são recusados com mensagem clara; os arquivos com nome antigo devem ser apagados.

Cada etapa também tem CLI própria: `python -m irisauth.data.<index|splits|pairs|preprocess|synthetic> --config <yaml>`.

### Contagens de referência

| Subconjunto | Imagens | Indivíduos | Classes (olhos) | Resolução |
|-------------|--------:|-----------:|----------------:|-----------|
| Thousand    | 20.000  | 1.000      | 2.000           | 640x480   |
| Lamp        | 16.212  | 411        | 819             | 640x480   |
| Syn         | 10.000  | n/a        | 1.000           | 640x480   |
| Interval    | ver nota | 249       | 395             | 320x280   |

Notas sobre contagens que variam entre descrições do V4 (o índice relata o que
encontrar; **publique os números do resumo de integridade**):

- **Interval:** há descrições com 7.576 imagens; o V4 costuma ser descrito com 2.639
  imagens de 249 indivíduos.
- **Lamp:** há descrições com "819 indivíduos"; 819 é o número de classes (olhos), de
  411 indivíduos.

## 4. Formatos

A repetição do experimento é o **fold** (inteiro de 0 a `n_folds - 1`). Nomes e caminhos
derivados dela saem só de `irisauth.data.layout` (`rep_tag`, `thousand_pairset_name`,
`split_path`, `e1_dir` ...). A semente dos geradores aleatórios de um fold é
`protocol.fold_seeds[fold]` (`layout.fold_seed`); o índice do fold nunca é semente.

- **Manifesto** `manifests/<dataset>.csv`: `image_id, dataset, subject_id, eye,
  class_id, rel_path, width, height, content_sha256`. `image_id = <dataset>/<subject_id>/<eye>/<nome
  do arquivo sem extensão>`; `class_id = <dataset>:<subject_id>:<eye>`; `rel_path` é
  relativo a `paths.raw`; `content_sha256` é o SHA-256 dos bytes do arquivo da imagem (sempre a
  última coluna). Ordenado por `image_id`. Leia com `irisauth.data.load_manifest` (preserva os
  zeros à esquerda de `subject_id`).
- **Partição** `splits/thousand_fold<K>.json` (esquema final): `{dataset, fold, n_folds,
  partition_seed, n_val_subjects, subjects_sha256, train_subjects, val_subjects,
  test_subjects}`, com as três listas em ordem crescente. `n_val_subjects` é o número
  configurado (`protocol.cv.val_subjects`); `subjects_sha256` é o hash da lista ordenada de
  indivíduos do manifesto. Leia com `irisauth.data.load_split(cfg, fold)`, que confere chaves,
  fold, disjunção das listas e `protocol.cv`; quem tem o manifesto chama também
  `layout.validate_split(split, manifest)`. O conteúdo semântico de uma partição é identificado
  por `layout.split_content_sha256(split)` (não muda com indentação nem com chaves extras).
- **Mapa de folds** `splits/thousand_folds.json`: `{dataset, derived, note, n_folds,
  partition_seed, n_val_subjects, subjects_sha256, test_fold: {indivíduo: fold de teste}}`.
  Arquivo **derivado e não autoritativo**: a fonte de verdade são os arquivos por fold.
- **Pares** `pairs/<nome>.npz`: `image_ids`, `idx_a`, `idx_b` (int32, `idx_a < idx_b`),
  `label` (int8; 1 genuíno, 0 impostor), `subjects`, `subj_a`, `subj_b` (int32) e
  `meta` (JSON). Genuíno = mesma classe (mesmo olho do mesmo indivíduo); impostor = indivíduos
  diferentes (olho esquerdo x direito do mesmo indivíduo é excluído); pares de arquivos
  idênticos (mesmo `content_sha256`) nunca entram. Metadados: `name`, `dataset`, `fold` e `part`
  (conjuntos do Thousand), `n_images`, `n_subjects`, `n_classes`, `n_genuine`, `n_impostor`,
  `n_impostor_available` (já sem os idênticos), `max_impostor`, `impostor_sampled`,
  `impostor_rule`, `identical_rule` (`exclude_same_content_hash`),
  `n_genuine_identical_excluded`, `n_impostor_identical_excluded`, `pair_sampling_seed`,
  `image_ids_sha256` e `rows_content_sha256` (hash das linhas
  `image_id,class_id,subject_id,content_sha256` das imagens do conjunto). Leia com
  `irisauth.data.load_pairs`; o conteúdo é identificado por
  `layout.pairset_content_sha256(pairset)`.
- **Cache** `artifacts/<perfil>/cache/<dataset>_<H>x<W>_pad<P>.npy` (uint8, `(N, H, W)`, na
  ordem do manifesto) e `.json` com `image_ids`, `manifest_sha256`, `npy_sha256`,
  `opencv_version` e `canary_rows`. A cada carga (`irisauth.data.load_cache`) cerca de 16
  linhas são refeitas a partir dos arquivos brutos e comparadas; divergência ou outra versão do
  OpenCV geram erro (o cache nunca é refeito em silêncio por esses motivos). Se o manifesto
  mudou, a carga refaz o cache e registra um aviso (WARNING).
- **Registro de hashes** `manifests/registro_sha256.txt` (perfil completo): uma linha
  `<sha256>  <caminho relativo>` por manifesto, partição, par e cache, em ordem de caminho,
  gravado à mão, logo depois do `prepare --force --cache` que antecede o treino
  (por exemplo, `shasum -a 256` sobre esses arquivos, em ordem de caminho).

## 5. Perfil de fumaça (dados sintéticos)

`data/smoke/raw` contém desenhos procedurais de olhos gerados por
`irisauth.data.synthetic`, com o mesmo layout e a mesma nomenclatura do CASIA,
apenas para testar o encanamento. **Não são íris reais nem dados do CASIA, e
nenhum número obtido com eles é resultado experimental.** Cada pasta gerada tem um
`LEIA-ME.txt` dizendo isso, cada JPEG leva um comentário interno com o mesmo aviso
e os resumos de integridade trazem `"synthetic": true`.
