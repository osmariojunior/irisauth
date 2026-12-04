// Implanta o IrisRegistry e grava blockchain/deployments/<rede>.json com o endereço
// e a localização do ABI.
//
// Uso (com um nó local no ar: `npm run node` em outro terminal):
//   npm run deploy                     -> rede "localhost" (http://127.0.0.1:8545)
//
// Variáveis de ambiente opcionais:
//   IRIS_OPERATORS  quantas contas de desenvolvimento autorizar como operadoras (padrão 1);
//                   são as contas de índice 1..N do nó (a conta 0 é a proprietária).
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";

import { network } from "hardhat";

import {
  ARTIFACT_REL_PATH,
  CONTRACT_NAME,
  PROJECT_DIR,
  compilerInfo,
  hexByteLength,
  readArtifact,
  toolingInfo,
} from "./common.js";

function operatorCountFromEnv(): number {
  const raw = process.env.IRIS_OPERATORS ?? "1";
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`IRIS_OPERATORS deve ser um inteiro >= 0 (recebido: "${raw}")`);
  }
  return value;
}

const connection = await network.create();
const { ethers, networkName, networkConfig } = connection;

const signers = await ethers.getSigners();
const owner = signers[0];
const operatorCount = operatorCountFromEnv();
if (operatorCount > signers.length - 1) {
  throw new Error(`IRIS_OPERATORS=${operatorCount}, mas o nó só tem ${signers.length - 1} contas além da proprietária`);
}
const operators = signers.slice(1, 1 + operatorCount);

console.log(`Rede: ${networkName} (${networkConfig.type})`);
console.log(`Proprietária (conta 0): ${owner.address}`);

const registry = await ethers.deployContract(CONTRACT_NAME, [], owner);
await registry.waitForDeployment();
const address = await registry.getAddress();
const deployTx = registry.deploymentTransaction();
if (deployTx === null) {
  throw new Error("transação de implantação indisponível");
}
const deployReceipt = await deployTx.wait();
if (deployReceipt === null) {
  throw new Error("recibo de implantação indisponível");
}

for (const operator of operators) {
  await (await registry.setOperator(operator.address, true)).wait();
  console.log(`Operadora autorizada: ${operator.address}`);
}

const chainId = Number((await ethers.provider.getNetwork()).chainId);
const artifact = readArtifact();
const deployment = {
  schema: "irisauth-deployment/1",
  contract: CONTRACT_NAME,
  network: networkName,
  // Rede em processo: o endereço deixa de existir quando o script termina.
  ephemeral: networkConfig.type === "edr-simulated",
  chainId,
  rpcUrl: networkConfig.type === "http" ? await networkConfig.url.getUrl() : null,
  address,
  owner: owner.address,
  operators: operators.map((operator) => operator.address),
  txHash: deployReceipt.hash,
  blockNumber: deployReceipt.blockNumber,
  gasUsed: Number(deployReceipt.gasUsed),
  deployedBytecodeBytes: hexByteLength(artifact.deployedBytecode),
  // Caminho relativo à pasta blockchain/.
  abiPath: ARTIFACT_REL_PATH,
  compiler: compilerInfo(),
  tooling: toolingInfo(),
  deployedBy: "hardhat scripts/deploy.ts",
  deployedAt: new Date().toISOString(),
};

const outDir = path.join(PROJECT_DIR, "deployments");
mkdirSync(outDir, { recursive: true });
const outPath = path.join(outDir, `${networkName}.json`);
writeFileSync(outPath, `${JSON.stringify(deployment, null, 2)}\n`, "utf-8");

console.log(`IrisRegistry implantado em ${address} (bloco ${deployReceipt.blockNumber}, gás ${deployReceipt.gasUsed})`);
console.log(`Implantação gravada em ${path.relative(PROJECT_DIR, outPath)}`);

await connection.close();
