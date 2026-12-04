// Utilitários compartilhados pelos scripts de implantação e de relatório de gás.
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { CHAIN_ID, EVM_VERSION, OPTIMIZER_RUNS, SOLC_VERSION } from "../hardhat.config.js";

/** Raiz do projeto Hardhat (pasta blockchain/). */
export const PROJECT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export const CONTRACT_NAME = "IrisRegistry";

/** Caminho do artefato do contrato, relativo a blockchain/ (ABI + bytecode). */
export const ARTIFACT_REL_PATH = `artifacts/contracts/${CONTRACT_NAME}.sol/${CONTRACT_NAME}.json`;

export interface ContractArtifact {
  abi: unknown[];
  bytecode: string;
  deployedBytecode: string;
}

/** Lê o artefato gerado por `hardhat compile`. */
export function readArtifact(): ContractArtifact {
  const raw = readFileSync(path.join(PROJECT_DIR, ARTIFACT_REL_PATH), "utf-8");
  return JSON.parse(raw) as ContractArtifact;
}

/** Versão instalada de um pacote do node_modules. */
export function packageVersion(name: string): string {
  const raw = readFileSync(path.join(PROJECT_DIR, "node_modules", name, "package.json"), "utf-8");
  return (JSON.parse(raw) as { version: string }).version;
}

/** Tamanho em bytes de uma string hexadecimal com prefixo 0x. */
export function hexByteLength(hex: string): number {
  return (hex.length - 2) / 2;
}

/** Parâmetros de compilação fixados em hardhat.config.ts. */
export function compilerInfo() {
  return {
    solc: SOLC_VERSION,
    optimizer: { enabled: true, runs: OPTIMIZER_RUNS },
    evmVersion: EVM_VERSION,
    viaIR: false,
  };
}

/** Versões das ferramentas usadas na execução. */
export function toolingInfo() {
  return {
    hardhat: packageVersion("hardhat"),
    ethers: packageVersion("ethers"),
    node: process.version,
  };
}

export { CHAIN_ID };
