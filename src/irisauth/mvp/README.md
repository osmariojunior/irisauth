# irisauth.mvp e experimento E2

MVP do experimento E2: template cancelável (BioHashing) derivado do
embedding da CNN, guardado cifrado fora da cadeia, com hash, estado e trilha de auditoria em
um contrato inteligente (`IrisRegistry`) em uma rede EVM local (Hardhat).

> Tudo o que roda com `configs/smoke.yaml` usa dados SINTÉTICOS e serve só para verificar o
> encanamento. Apenas `configs/full.yaml` produz resultado experimental.

## Fluxo

```
imagem ─► pré-processamento ─► CNN ─► embedding ─► BioHash(token) ─► template (128 bits)
                                                                        │
                    fora da cadeia: AES-256-GCM + SQLite  ◄─────────────┤
                    na cadeia: keccak256(salt ‖ template), estado, versão, eventos
```

| Operação | O que faz |
| --- | --- |
| `enroll(id, imagem, holder=None)` | sorteia o token (devolvido só a quem chamou), gera o template, cifra e grava fora da cadeia, registra o compromisso (`registerTemplate`); `holder` é a conta do titular, que também pode revogar o registro (sem ele: endereço zero, sem titular) |
| `verify(id, imagem, token)` | lê o estado na cadeia, confere a integridade do template contra o compromisso, compara o BioHash da amostra com o limiar e registra a tentativa (`logVerification`); a decisão final é a do contrato |
| `revoke(id, sender=None)` | revoga na cadeia (`revokeTemplate`) e apaga o template fora da cadeia; `sender` pode ser a conta do titular (`RevokeResult.by_holder`) |
| `reissue(id, imagem)` | novo token, novo template, `reissueTemplate`; o token antigo deixa de valer |
| `audit(id)` | eventos do usuário decodificados, em ordem |

Cada resultado traz `timings` (ms por etapa: `preprocess_ms`, `embedding_ms`, `biohash_ms`,
`store_ms`, `chain_read_ms`, `chain_tx_ms`, `chain_ms`, `other_ms`, `total_ms`) e `chain`
(`tx_hash`, `gas_used`, `block_number`, `latency_ms`, `submit_ms`, `sender`).

O serviço nunca grava imagem, embedding, token ou o identificador em claro. O identificador
deve ser um pseudônimo sorteado (`generate_user_id`), nunca dado pessoal.

Falha da transação depois de o template ser gravado fora da cadeia: se o CONTRATO recusar
(`ContractRevert`), o template novo é apagado; em qualquer outra falha (tempo limite do recibo,
conexão perdida, interrupção) a transação pode ter sido minerada, e o template é MANTIDO (um
novo `enroll` limpa a sobra se a cadeia não tiver o registro; um novo `reissue` sobrescreve a
mesma versão).

Motivos de uma verificação (`VerifyResult.reason`): `accepted`, `biometric_mismatch`,
`revoked`, `not_registered`, `template_missing`, `integrity_failed`, `model_mismatch`,
`invalid_sample`, `rejected_by_contract`.

## Limiar de operação do template protegido

A repetição é o FOLD da validação cruzada por indivíduo (índice de 0 a `n_folds - 1`, que não
é a semente do fold). O MVP usa por padrão o modelo do fold `e2.mvp.fold` (fold 0; `--fold K`
escolhe outro) e a `demo` sorteia as imagens entre os indivíduos do bloco de TESTE desse fold.

O limiar não é fixo no código. `irisauth.mvp.thresholds.calibrate(cfg, fold)` calcula-o no
conjunto de pares de VALIDAÇÃO do fold (`thousand_val_fold<K>`) e grava
`<artifacts>/e1/fold<K>/protected_thresholds.json`, ao lado de `model_meta.json`. Antes, o
modelo é conferido contra a configuração, a partição e os pares atuais
(`irisauth.models.train.assert_model_matches_partition`): um modelo divergente é RECUSADO pela
calibração e pelo experimento E2; ao montar o serviço do MVP a divergência gera só um AVISO
(`partition_warning`, também em `describe()`).

1. cada classe de validação recebe um token de experimento; os escores protegidos são
   calculados nos cenários `stolen` (o impostor usa o token da vítima) e `secret`;
2. `eer`: ponto de operação real mais próximo de FMR = FNMR; `fmr_<alvo>`: menor limiar
   cuja FMR de validação não excede o alvo (`e2.fmr_targets`);
3. o MVP usa `e2.mvp.operating_point` (padrão `fmr_0.001`) do cenário
   `e2.mvp.threshold_scenario` (padrão `stolen`, conservador: o alvo de FMR vale mesmo com o
   token vazado).

Para plugar um modelo provisório sem calibração: `--model-dir <dir> --threshold <valor>`. O
diretório precisa de `model.keras` e de `model_meta.json` com, no mínimo, `fold` (inteiro; sem ele
o modelo é tratado como do esquema antigo e recusado), `model_sha256` (SHA-256 de `model.keras`),
`embedding_dim` e `preprocess` (`height`, `width`, `pad_value`). Com `--model-dir` não há conferência
contra a partição do fold.

## Linha de comando

```
python -m irisauth.mvp.cli --config configs/smoke.yaml up                 # nó local + contrato
python -m irisauth.mvp.cli --config configs/smoke.yaml calibrate               # fold e2.mvp.fold (0)
python -m irisauth.mvp.cli --config configs/smoke.yaml calibrate --all-folds   # folds de protocol.folds
python -m irisauth.mvp.cli --config configs/smoke.yaml enroll  --image olho.jpg --token-file u.token
python -m irisauth.mvp.cli --config configs/smoke.yaml verify  --user <id> --image outra.jpg --token-file u.token
python -m irisauth.mvp.cli --config configs/smoke.yaml revoke  --user <id>
python -m irisauth.mvp.cli --config configs/smoke.yaml reissue --user <id> --image olho.jpg --token-file u2.token
python -m irisauth.mvp.cli --config configs/smoke.yaml audit   --user <id>
python -m irisauth.mvp.cli --config configs/smoke.yaml down
python -m irisauth.mvp.cli --config configs/smoke.yaml demo               # ciclo completo, nó efêmero
```

Opções globais (antes do subcomando): `--fold`, `--model-dir`, `--port`, `--operating-point`,
`--threshold`, `--device`, `--json`. `verify` devolve código 0 se aceita e 2 se rejeitada.
O estado da cadeia existe só enquanto o nó estiver no ar (o Hardhat guarda tudo em memória).

## Experimento E2

```
python -m irisauth.experiments.e2_run --config configs/full.yaml [--folds ...] [--steps ...] [--force]
```

| Etapa | Variável medida | Saídas principais em `<results>/e2` |
| --- | --- | --- |
| `thresholds` | — | `protected_thresholds.json` em cada diretório de modelo |
| `scores` | (i) EER protegido x não protegido (token secreto e comprometido), FNMR@FMR, DET, varredura de bits, hipótese | `tabelas/desempenho`, `hipotese`, `varredura_bits`; `figuras/det_fold*`, `escores_*`, `varredura_bits` |
| `unlinkability` | (ii) D↔sys | `tabelas/desvinculacao`; `figuras/desvinculacao_fold*` |
| `lifecycle` | (iii) renovabilidade, (iv) latência, (v) gás | `dados/operacoes_fold*.csv`; `tabelas/renovabilidade`, `latencia`, `latencia_transacoes`, `gas`; `figuras/latencia_etapas` |
| `throughput` | (vi) vazão | `dados/vazao.csv`; `tabelas/vazao` |
| `report` | metas e consolidação | `tabelas/metas`, `e2_summary.json`, `relatorio_e2.md`, `ambiente.json` |

Hipótese principal: `EER(protegido, token comprometido) − EER(não protegido) < δ₂`
(`e2.delta2_eer_pp`), decidida pelo limite superior do IC de 95% do bootstrap pareado sobre
indivíduos; com IC bilateral, o teste unilateral tem nível de 2,5%. A análise primária é por
fold; os agregados `independent` (indivíduos reamostrados dentro de cada fold) e `joint`
(reamostragem única na união dos indivíduos de teste; como cada indivíduo é teste em um só fold,
cada um entra avaliado pelo modelo do seu fold) são complementares. Os folds compartilham
indivíduos de TREINO (não são réplicas independentes): média e desvio entre folds são descritivos.

As etapas `lifecycle` e `throughput` sobem e encerram o próprio nó Hardhat na porta
`e2.node_port` (8546), que precisa estar livre. A execução é retomável: cada etapa grava
`estado/<etapa>.json` (por fold: `estado/<etapa>_fold<K>.json`) com a impressão digital das
entradas. Saídas por fold ficam em `dados/por_repeticao/fold<K>/`; os escores protegidos, em
`<artifacts>/e2/fold<K>/`. Saídas do esquema antigo (nomes `seed<SEED>`) são recusadas com
instrução para apagá-las. Com uma variante do sistema A (`variant`), os resultados vão para
`<results>/e2_variantes/<variante>`.

No ciclo de vida medido os registros são feitos SEM titular (endereço zero), como decidido para
o protocolo do E2; o caminho com titular (registro e revogação pelo titular) é exercitado pelos
testes do contrato e do serviço e aparece no relatório de gás do contrato.

Pontos a declarar junto dos números:

- as metas de `e2.targets` são PROPOSTAS (`status: proposta`) até serem confirmadas antes de uma execução com dados reais;
- o nó Hardhat é um processo único, sem consenso nem rede: latência e vazão não estimam uma
  rede permissionada ou pública; só o gás é transferível, e apenas sob a mesma tabela de gás
  (mesma versão da EVM e mesmas regras de cobrança);
- a etapa `lifecycle` usa tokens e salts sorteados (como no serviço real): as taxas de
  aceitação variam ligeiramente entre execuções; as etapas `scores` e `unlinkability` são
  determinísticas;
- medições de tempo devem ser feitas com a máquina ociosa (a carga média é gravada junto).
