// Mede o gás consumido por operação do IrisRegistry e grava blockchain/reports/gas.json.
//
// Uso:  npm run gas
//
// As medições rodam na rede simulada em processo (automine), com entradas
// determinísticas: para o cenário S, a conta remetente R e a amostra i,
//   userId       = keccak256(utf8("gas:S:R:user:i"))
//   templateHash = keccak256(utf8("gas:S:R:template:i:k"))   (k = 0, 1, ...)
//   holder       = endereço zero (registro sem titular), salvo nos cenários
//                  `registerTemplate_with_holder` e `revokeTemplate_by_holder`, que usam
//                  a conta 5 do nó (gravada em `accounts.holder` e em `idRecipe.holder`)
// O gás de uma transação é determinístico; a pequena variação entre amostras vem
// apenas da quantidade de bytes zero no calldata (4 gás por byte zero, 16 por
// byte não zero). O valor reportado é o `gasUsed` do recibo e, portanto, inclui
// o custo intrínseco de 21.000 e o custo do calldata.
//
// Em `revokeTemplate_by_holder` o cadastro (não medido) é enviado pela conta R e a
// transação medida é enviada pelo titular; o cenário só aparece em `operations`.
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";

import type { Contract, ContractTransactionResponse, Signer } from "ethers";
import { network } from "hardhat";

import {
  CONTRACT_NAME,
  PROJECT_DIR,
  compilerInfo,
  hexByteLength,
  readArtifact,
  toolingInfo,
} from "./common.js";

const SAMPLES = 20;

const connection = await network.create();
const { ethers, networkName, networkConfig } = connection;

type SenderKind = "operator" | "owner";

/** Índice, entre as contas do nó, da conta usada como titular nos cenários com titular. */
const HOLDER_ACCOUNT_INDEX = 5;
/** Terceiro argumento de registerTemplate para um registro sem titular. */
const NO_HOLDER = ethers.ZeroAddress;

interface Ids {
  user: string;
  template: (k: number) => string;
  /** Conta do titular (só usada pelos cenários com titular). */
  holder: string;
}

interface Scenario {
  name: string;
  operation: string;
  description: string;
  /** Quem envia a transação medida: a conta do bloco (operadora ou proprietária) ou o titular. */
  measuredSender?: "holder";
  /** Transações preparatórias (não medidas), enviadas pela conta do bloco. */
  setup?: (registry: Contract, ids: Ids) => Promise<void>;
  /** Transação medida; `registry` já está ligado a quem a envia. */
  run: (registry: Contract, ids: Ids) => Promise<ContractTransactionResponse>;
}

const scenarios: Scenario[] = [
  {
    name: "registerTemplate",
    operation: "registerTemplate",
    description: "primeiro registro de um usuário, sem titular (endereço zero)",
    run: (registry, ids) => registry.registerTemplate(ids.user, ids.template(0), NO_HOLDER),
  },
  {
    name: "registerTemplate_with_holder",
    operation: "registerTemplate",
    description: "primeiro registro de um usuário, com a conta do titular",
    run: (registry, ids) => registry.registerTemplate(ids.user, ids.template(0), ids.holder),
  },
  {
    name: "logVerification_accepted",
    operation: "logVerification",
    description: "verificação aceita (matched = true, template vigente e ativo)",
    setup: async (registry, ids) => {
      await (await registry.registerTemplate(ids.user, ids.template(0), NO_HOLDER)).wait();
    },
    run: (registry, ids) => registry.logVerification(ids.user, ids.template(0), true),
  },
  {
    name: "logVerification_rejected_no_match",
    operation: "logVerification",
    description: "verificação rejeitada porque a comparação fora da cadeia não correspondeu",
    setup: async (registry, ids) => {
      await (await registry.registerTemplate(ids.user, ids.template(0), NO_HOLDER)).wait();
    },
    run: (registry, ids) => registry.logVerification(ids.user, ids.template(0), false),
  },
  {
    name: "logVerification_rejected_hash_mismatch",
    operation: "logVerification",
    description: "verificação rejeitada na cadeia: hash diferente do vigente",
    setup: async (registry, ids) => {
      await (await registry.registerTemplate(ids.user, ids.template(0), NO_HOLDER)).wait();
    },
    run: (registry, ids) => registry.logVerification(ids.user, ids.template(1), true),
  },
  {
    name: "logVerification_rejected_revoked",
    operation: "logVerification",
    description: "verificação rejeitada na cadeia: template revogado",
    setup: async (registry, ids) => {
      await (await registry.registerTemplate(ids.user, ids.template(0), NO_HOLDER)).wait();
      await (await registry.revokeTemplate(ids.user)).wait();
    },
    run: (registry, ids) => registry.logVerification(ids.user, ids.template(0), true),
  },
  {
    name: "logVerification_rejected_unregistered",
    operation: "logVerification",
    description: "verificação rejeitada na cadeia: usuário nunca registrado",
    run: (registry, ids) => registry.logVerification(ids.user, ids.template(0), true),
  },
  {
    name: "revokeTemplate",
    operation: "revokeTemplate",
    description: "revogação de um template ativo pela conta autorizada (registro sem titular)",
    setup: async (registry, ids) => {
      await (await registry.registerTemplate(ids.user, ids.template(0), NO_HOLDER)).wait();
    },
    run: (registry, ids) => registry.revokeTemplate(ids.user),
  },
  {
    name: "revokeTemplate_by_holder",
    operation: "revokeTemplate",
    description: "revogação de um template ativo pelo titular do registro",
    measuredSender: "holder",
    setup: async (registry, ids) => {
      await (await registry.registerTemplate(ids.user, ids.template(0), ids.holder)).wait();
    },
    run: (registry, ids) => registry.revokeTemplate(ids.user),
  },
  {
    name: "reissueTemplate_from_active",
    operation: "reissueTemplate",
    description: "reemissão a partir de Active (troca direta de template)",
    setup: async (registry, ids) => {
      await (await registry.registerTemplate(ids.user, ids.template(0), NO_HOLDER)).wait();
    },
    run: (registry, ids) => registry.reissueTemplate(ids.user, ids.template(1)),
  },
  {
    name: "reissueTemplate_from_revoked",
    operation: "reissueTemplate",
    description: "reemissão a partir de Revoked (reativação com novo template)",
    setup: async (registry, ids) => {
      await (await registry.registerTemplate(ids.user, ids.template(0), NO_HOLDER)).wait();
      await (await registry.revokeTemplate(ids.user)).wait();
    },
    run: (registry, ids) => registry.reissueTemplate(ids.user, ids.template(1)),
  },
];

function makeIds(scenario: string, sender: SenderKind, sample: number, holder: string): Ids {
  return {
    user: ethers.id(`gas:${scenario}:${sender}:user:${sample}`),
    template: (k: number) => ethers.id(`gas:${scenario}:${sender}:template:${sample}:${k}`),
    holder,
  };
}

function summarize(samples: number[]) {
  const sorted = [...samples].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  const mean = samples.reduce((acc, value) => acc + value, 0) / samples.length;
  return {
    n: samples.length,
    min: sorted[0],
    max: sorted[sorted.length - 1],
    mean: Math.round(mean * 10) / 10,
    median,
    samples,
  };
}

async function gasOf(txPromise: Promise<ContractTransactionResponse>): Promise<number> {
  const receipt = await (await txPromise).wait();
  if (receipt === null || receipt.status !== 1) {
    throw new Error("transação medida não foi confirmada com sucesso");
  }
  return Number(receipt.gasUsed);
}

async function measure(registry: Contract, signer: Signer, sender: SenderKind, holderSigner: Signer) {
  const connected = registry.connect(signer) as Contract;
  const asHolder = registry.connect(holderSigner) as Contract;
  const holderAddress = await holderSigner.getAddress();
  const result: Record<string, unknown> = {};
  for (const scenario of scenarios) {
    // O cenário enviado pelo titular não depende de quem cadastrou: é medido uma vez,
    // no bloco da operadora.
    if (scenario.measuredSender === "holder" && sender !== "operator") {
      continue;
    }
    const samples: number[] = [];
    for (let i = 0; i < SAMPLES; i++) {
      const ids = makeIds(scenario.name, sender, i, holderAddress);
      if (scenario.setup !== undefined) {
        await scenario.setup(connected, ids);
      }
      samples.push(await gasOf(scenario.run(scenario.measuredSender === "holder" ? asHolder : connected, ids)));
    }
    result[scenario.name] = {
      operation: scenario.operation,
      description: scenario.description,
      ...(scenario.measuredSender === "holder" ? { measuredSender: "holder" } : {}),
      ...summarize(samples),
    };
  }
  return result;
}

const signers = await ethers.getSigners();
const owner = signers[0];
const operator = signers[1];
const holder = signers[HOLDER_ACCOUNT_INDEX];

// Implantação.
const registry = await ethers.deployContract(CONTRACT_NAME, [], owner);
await registry.waitForDeployment();
const deployTx = registry.deploymentTransaction();
if (deployTx === null) {
  throw new Error("transação de implantação indisponível");
}
const deployReceipt = await deployTx.wait();
if (deployReceipt === null) {
  throw new Error("recibo de implantação indisponível");
}

// Gestão de operadores (somente a proprietária).
const authorizeSamples: number[] = [];
const deauthorizeSamples: number[] = [];
for (let i = 0; i < SAMPLES; i++) {
  const account = signers[2 + (i % (signers.length - 2))].address;
  authorizeSamples.push(await gasOf(registry.setOperator(account, true)));
  deauthorizeSamples.push(await gasOf(registry.setOperator(account, false)));
}
await (await registry.setOperator(operator.address, true)).wait();

const byOperator = await measure(registry, operator, "operator", holder);
const byOwner = await measure(registry, owner, "owner", holder);

const artifact = readArtifact();
const report = {
  schema: "irisauth-gas-report/2",
  generatedAt: new Date().toISOString(),
  contract: CONTRACT_NAME,
  network: {
    name: networkName,
    type: networkConfig.type,
    chainId: Number((await ethers.provider.getNetwork()).chainId),
    hardfork: networkConfig.type === "edr-simulated" ? networkConfig.hardfork : null,
    mining: "automine (uma transação por bloco)",
  },
  compiler: compilerInfo(),
  tooling: toolingInfo(),
  bytecode: {
    creationBytes: hexByteLength(artifact.bytecode),
    deployedBytes: hexByteLength(artifact.deployedBytecode),
    deployedKeccak256: ethers.keccak256(artifact.deployedBytecode),
  },
  samplesPerScenario: SAMPLES,
  // Contas de desenvolvimento do nó usadas nas medições (chaves públicas; só rede local).
  accounts: {
    owner: owner.address,
    operator: operator.address,
    holder: holder.address,
    holderAccountIndex: HOLDER_ACCOUNT_INDEX,
  },
  idRecipe: {
    userId: 'keccak256(utf8("gas:<cenario>:<remetente>:user:<i>"))',
    templateHash: 'keccak256(utf8("gas:<cenario>:<remetente>:template:<i>:<k>"))',
    holder:
      "endereço zero; accounts.holder nos cenários registerTemplate_with_holder e revokeTemplate_by_holder",
  },
  deployment: { gasUsed: Number(deployReceipt.gasUsed) },
  administration: {
    setOperator_authorize: {
      operation: "setOperator",
      description: "proprietária autoriza uma conta operadora",
      ...summarize(authorizeSamples),
    },
    setOperator_deauthorize: {
      operation: "setOperator",
      description: "proprietária desautoriza uma conta operadora",
      ...summarize(deauthorizeSamples),
    },
  },
  // Remetente = conta operadora (o serviço de verificação): é o caso de uso do MVP.
  // Exceção: em revokeTemplate_by_holder a transação medida é enviada pelo titular.
  operations: byOperator,
  // Mesmos cenários enviados pela proprietária (dispensa a leitura do mapa de operadores);
  // o cenário enviado pelo titular não se repete aqui.
  operationsSentByOwner: byOwner,
  notes: [
    "gasUsed do recibo: inclui o custo intrínseco (21000) e o calldata.",
    "Valores em unidades de gás; em rede local não há custo monetário associado.",
    "A variação entre amostras de um mesmo cenário decorre apenas dos bytes zero do calldata.",
    "Registros sem titular usam o endereço zero como terceiro argumento de registerTemplate.",
    "revokeTemplate_by_holder: cadastro enviado pela operadora (não medido) e revogação enviada pelo titular.",
  ],
};

const outDir = path.join(PROJECT_DIR, "reports");
mkdirSync(outDir, { recursive: true });
const outPath = path.join(outDir, "gas.json");
writeFileSync(outPath, `${JSON.stringify(report, null, 2)}\n`, "utf-8");

const row = (name: string, entry: { min: number; max: number; mean: number }) =>
  `  ${name.padEnd(42)} min ${String(entry.min).padStart(7)}  média ${String(entry.mean).padStart(9)}  max ${String(entry.max).padStart(7)}`;
console.log(`Gás por operação (${SAMPLES} amostras por cenário, remetente = operadora):`);
console.log(`  ${"implantação".padEnd(42)} ${report.deployment.gasUsed}`);
for (const [name, entry] of Object.entries(report.administration)) {
  console.log(row(name, entry));
}
for (const [name, entry] of Object.entries(byOperator)) {
  console.log(row(name, entry as { min: number; max: number; mean: number }));
}
console.log(`Relatório gravado em ${path.relative(PROJECT_DIR, outPath)}`);

await connection.close();
