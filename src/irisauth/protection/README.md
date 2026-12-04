# irisauth.protection: proteção de template (E2)

Template cancelável por BioHashing, compromisso para a blockchain, cifragem em
repouso e repositório fora da cadeia. Tudo aqui é independente do TensorFlow.

| Módulo | Conteúdo |
| --- | --- |
| `biohash.py` | BioHashing com matriz de projeção determinística; empacotamento; Hamming |
| `scenarios.py` | Escores protegidos por par nos cenários do experimento E2 (função e CLI) |
| `commitment.py` | `keccak256(salt ‖ template)` e hash do identificador pseudônimo |
| `crypto.py` | AES-256-GCM e gestão da chave |
| `store.py` | Repositório SQLite de templates cifrados |
| `settings.py` | Chaves `e2.protection` da configuração e caminhos derivados |

Importe a função `biohash` pelo módulo (`from irisauth.protection.biohash import biohash`);
`irisauth.protection.biohash` é o módulo, não a função.

## BioHashing

`template[k] = 1` se `<q_k, x> > 0`, com `q_0..q_{n_bits-1}` ortonormais derivados do
token (32 bytes) e `x` o embedding. Escore de comparação:
`1 - distância de Hamming / n_bits` (maior = mais provável a mesma íris).

A matriz precisa ser a mesma em qualquer máquina. Especificação (`ALGORITHM_ID =
biohash/shake256-as241-mgs2/v1`):

1. Bytes: `SHAKE-256("irisauth/biohash/matrix/v1" ‖ 0x00 ‖ dim (uint32 BE) ‖ token)`,
   em palavras de 8 bytes big-endian; a palavra `i*dim + j` gera o elemento `(i, j)`.
2. Uniforme: `k` = 52 bits mais significativos; `J = 2k + 1 - 2^52`; `u - 1/2 = J / 2^53`.
3. Normal padrão: inversa da distribuição pelo AS241 (Wichura, 1988), regra de Horner;
   o logaritmo das caudas usa `frexp` e a série de `2·atanh(z)` com 13 termos.
4. Ortonormalização das linhas: Gram-Schmidt modificado, duas passadas, float64; cada
   produto interno é somado em árvore binária de ordem fixa.

Só entram operações que a IEEE 754 exige corretamente arredondadas (+, −, ×, ÷, √),
elemento a elemento. Não há `numpy.random`, BLAS nem funções da libm nesse caminho.
Como as linhas são geradas em ordem, o template de `m` bits é o prefixo do de
`n > m` bits com o mesmo token.

Os caminhos em lote (`biohash_batch`, `project_bits`, `score_pairs`) usam BLAS para a
projeção e refazem pelo caminho de referência toda projeção com módulo abaixo de
`1e-9·‖x‖`; os bits são os mesmos de `biohash`.

Formato do template: `numpy.packbits` (bit 0 no bit mais significativo do byte 0),
`ceil(n_bits / 8)` bytes; 128 bits ocupam 16 bytes.

## Cenários de avaliação

Em cada par `(a, b)`, `a` (`idx_a`) é a referência cadastrada e `b` a amostra. Cada
classe (um olho de um indivíduo) tem o token `derive_token(e2.protection.token_seed, class_id)`.

| Cenário | Escore | Uso |
| --- | --- | --- |
| `secret` | `sim(BH(e_a, t[a]), BH(e_b, t[b]))` | impostor com o próprio token |
| `stolen` | `sim(BH(e_a, t[a]), BH(e_b, t[a]))` | impostor com o token da vítima (hipótese principal do E2) |
| `unlinkability` | `sim(BH(e_a, t1[a]), BH(e_b, t2[b]))` | duas aplicações com tokens independentes: genuínos = *mated*, impostores = *non-mated* |

```
python -m irisauth.protection.scenarios --config configs/full.yaml [--folds ...] [--pairsets ...] [--scenarios ...] [--force]
```

A repetição é o FOLD da validação cruzada por indivíduo (`--folds 0 1`, índices de 0 a
`n_folds - 1`; padrão: `protocol.folds`). Lê `<artifacts>/e1/fold<K>/embeddings_<dataset>.npz`
e grava `<artifacts>/e2/fold<K>/scores_biohash_<cenário>_<pairset>.npz` (`score` float32
alinhado ao conjunto de pares, `system`, `pairset`, `n_bits`, `meta` com `fold`). Com uma
variante do sistema A (`variant`), as saídas vão para `<artifacts>/e2_variantes/<variante>/fold<K>`.
Saídas coerentes com as entradas são puladas; se embeddings, pares, semente dos tokens ou bits
mudaram, o comando pede `--force`.

## Compromisso, cifragem e repositório

* Na cadeia: `template_commitment = keccak256(salt ‖ template)` (igual a
  `keccak256(abi.encodePacked(bytes32, bytes))`) e `user_id_hash = keccak256(utf8(id))`,
  com `id` pseudônimo sorteado (`generate_user_id`). Nenhum dado pessoal.
* Fora da cadeia: `TemplateStore` (SQLite) guarda texto cifrado AES-256-GCM, nonce,
  salt, `n_bits`, modelo, impressão digital da chave e datas. Não guarda template em
  claro, embedding, imagem, token nem o identificador pseudônimo.
* O AAD amarra o texto cifrado a `(user_id_hash, versão, n_bits, model_id, salt)`.
* Chave: variável `IRISAUTH_TEMPLATE_KEY` (hex ou base64) ou arquivo
  `secrets/template_key.bin`, criado no primeiro uso com permissão 0600.

## Limitações conhecidas

* Com token E template comprometidos, o BioHashing não é irreversível: os sinais de
  uma projeção ortonormal com `n_bits = dim` determinam o ortante do embedding, e
  `Qᵀ(2b − 1)` aproxima a sua direção. A proteção depende do sigilo do token e da
  cifragem do template; o cenário `stolen` mede o efeito sobre o desempenho, não a
  irreversibilidade.
* Gestão de chave de MVP: uma chave por instalação, sem rotação nem cofre (HSM/KMS).
* O salt fica no repositório, ao lado do texto cifrado; ele impede a adivinhação
  offline a partir da cadeia, não a de quem já tem o repositório e a chave.
* `derive_token` existe para reprodutibilidade dos experimentos; usuários do MVP
  recebem `generate_token()`.
