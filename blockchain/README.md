# blockchain/: contrato IrisRegistry

Projeto Hardhat 3 com o contrato que serve de núcleo de confiança e auditoria do MVP.
O Hardhat só conhece redes EVM locais e nunca recebe chave privada; nenhum dado
biométrico ou pessoal vai para a cadeia. A execução do mesmo artefato em testnet pública
é feita pelo cliente Python (`irisauth.testnet`), com travas de segurança.

## Requisitos

- Node.js >= 22.13 (verificado com v24.13.0) e npm.
- `npm ci` nesta pasta (instala as versões fixadas em `package-lock.json`, cerca de 150 MB).
- Na primeira compilação o Hardhat baixa o compilador solc 0.8.38 (cerca de 40 MB em
  `~/Library/Caches/hardhat-nodejs`).

## Comandos

| Comando | O que faz |
|---|---|
| `npm run compile` | compila `contracts/IrisRegistry.sol` (solc 0.8.38, otimizador com 200 execuções, EVM `osaka`) |
| `npm test` | 64 testes do contrato: máquina de estados, acesso, eventos, regra de nunca reutilizar e bordas (33); titular do registro (16); armazenamento em dois slots, limites e metas de gás (8); invariantes em sequências aleatórias contra um modelo de referência (3); casos adversariais no mesmo bloco e rajada de verificações (4) |
| `npm run gas` | mede o gás por operação (inclusive cadastro com titular e revogação pelo titular) e grava `reports/gas.json` |
| `npm run node` | nó local em `127.0.0.1:8545`, automine (um bloco por transação) |
| `npm run node:interval` | nó local com um bloco a cada `IRIS_BLOCK_TIME_MS` ms (padrão 1000) |
| `npm run deploy` | implanta no nó local e grava `deployments/localhost.json` (endereço + caminho do ABI) |
| `npm run typecheck` | confere os tipos de `hardhat.config.ts`, `scripts/` e `test/` |

Variáveis de ambiente lidas por `hardhat.config.ts` e pelos scripts:

| Variável | Padrão | Efeito |
|---|---|---|
| `IRIS_MINING` | `auto` | `auto` ou `interval` (rede `node`) |
| `IRIS_BLOCK_TIME_MS` | `1000` | intervalo entre blocos no modo `interval` |
| `IRIS_BLOCK_GAS_LIMIT` | `30000000` | limite de gás por bloco do nó |
| `IRIS_RPC_URL` | `http://127.0.0.1:8545` | URL usada pela rede `localhost` |
| `IRIS_OPERATORS` | `1` | contas 1..N autorizadas como operadoras por `npm run deploy` |

## Arquivos

- `contracts/IrisRegistry.sol`: o contrato (NatSpec em português).
- `test/IrisRegistry.test.ts`: testes gerais (mocha + chai + ethers); registros sem titular.
- `test/IrisRegistry.holder.test.ts`: o titular revoga o próprio registro e nada mais.
- `test/IrisRegistry.layout.test.ts`: registro em exatamente dois slots (`eth_getStorageAt`),
  versão máxima (`Panic(0x11)`), carimbo de tempo máximo e metas de gás.
- `test/IrisRegistry.invariants.test.ts`: invariantes em sequências aleatórias contra um modelo de
  referência (rodada longa com `IRIS_INV_SEQUENCES` e `IRIS_INV_STEPS`).
- `test/IrisRegistry.adversarial.test.ts`: duas operadoras no mesmo bloco e rajada de verificações
  para usuário inexistente, com o gás de cada lado.
- `scripts/deploy.ts`, `scripts/gas-report.ts`, `scripts/common.ts`.
- `reports/gas.json`: relatório de gás versionado (esquema `irisauth-gas-report/2`);
  regenere se o contrato mudar. Um teste Python falha se ele não for o do bytecode atual.
- `deployments/localhost*.json` (e `default.json`, `node.json`): implantação em rede local
  (não versionada: vale só enquanto o nó estiver no ar).
- `deployments/pinned/`, `deployments/<testnet>.json` e `deployments/<testnet>.anchor.jsonl`:
  artefato fixado e registros de implantação em testnet pública (versionados; só dados
  públicos). São gravados pelas ferramentas de `irisauth.testnet`, nunca pelo
  Hardhat. Depois de fixado um artefato, `contracts/IrisRegistry.sol` e `hardhat.config.ts`
  ficam congelados: um teste Python falha se o artefato vivo divergir do fixado.
- `artifacts/`, `cache/`: gerados pelo Hardhat (não versionados). O cliente Python lê
  o ABI e o bytecode de `artifacts/contracts/IrisRegistry.sol/IrisRegistry.json` e
  recompila sozinho se o contrato mudou.

O uso a partir do Python está em `irisauth.chain` (cliente web3.py do contrato).
