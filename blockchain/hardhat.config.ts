// Configuração do Hardhat 3 para o contrato IrisRegistry (experimento E2).
//
// Somente EVM local: a rede simulada em processo ("default", usada por testes e
// pelo relatório de gás), o nó local ("node", usado por `hardhat node`) e a rede
// HTTP "localhost", que aponta para esse nó. Não há testnet nem mainnet, como
// fixa o roteiro.
//
// Variáveis de ambiente (todas opcionais):
//   IRIS_MINING          auto (padrão) | interval   modo de mineração do nó local
//   IRIS_BLOCK_TIME_MS   intervalo entre blocos em ms no modo interval (padrão 1000)
//   IRIS_BLOCK_GAS_LIMIT limite de gás por bloco (padrão 30000000)
//   IRIS_RPC_URL         URL do nó para a rede "localhost" (padrão http://127.0.0.1:8545)
import hardhatEthers from "@nomicfoundation/hardhat-ethers";
import hardhatEthersChaiMatchers from "@nomicfoundation/hardhat-ethers-chai-matchers";
import hardhatMocha from "@nomicfoundation/hardhat-mocha";
import hardhatNetworkHelpers from "@nomicfoundation/hardhat-network-helpers";
import { defineConfig } from "hardhat/config";

/** Versões e parâmetros fixados (reprodutibilidade das medições de gás). */
export const SOLC_VERSION = "0.8.38";
export const EVM_VERSION = "osaka";
export const OPTIMIZER_RUNS = 200;
export const CHAIN_ID = 31337;
const DEFAULT_BLOCK_GAS_LIMIT = 30_000_000;
const DEFAULT_BLOCK_TIME_MS = 1000;

function positiveIntFromEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === "") {
    return fallback;
  }
  const value = Number(raw);
  if (!Number.isInteger(value) || value <= 0) {
    throw new Error(`${name} deve ser um inteiro positivo (recebido: "${raw}")`);
  }
  return value;
}

function miningFromEnv(): { auto: boolean; interval: number } {
  const mode = (process.env.IRIS_MINING ?? "auto").trim().toLowerCase();
  if (mode === "auto") {
    // Um bloco por transação, minerado imediatamente (interval 0 = desligado).
    return { auto: true, interval: 0 };
  }
  if (mode === "interval") {
    // Blocos em intervalos fixos; as transações aguardam na mempool.
    return { auto: false, interval: positiveIntFromEnv("IRIS_BLOCK_TIME_MS", DEFAULT_BLOCK_TIME_MS) };
  }
  throw new Error(`IRIS_MINING deve ser "auto" ou "interval" (recebido: "${mode}")`);
}

const blockGasLimit = positiveIntFromEnv("IRIS_BLOCK_GAS_LIMIT", DEFAULT_BLOCK_GAS_LIMIT);
const mining = miningFromEnv();

export default defineConfig({
  plugins: [hardhatEthers, hardhatMocha, hardhatEthersChaiMatchers, hardhatNetworkHelpers],
  solidity: {
    version: SOLC_VERSION,
    settings: {
      optimizer: { enabled: true, runs: OPTIMIZER_RUNS },
      evmVersion: EVM_VERSION,
    },
  },
  networks: {
    // Rede em processo: testes e relatório de gás (sempre automine, determinística).
    default: {
      type: "edr-simulated",
      chainType: "l1",
      chainId: CHAIN_ID,
      hardfork: EVM_VERSION,
      blockGasLimit: DEFAULT_BLOCK_GAS_LIMIT,
    },
    // Rede servida por `hardhat node` (JSON-RPC em 127.0.0.1:8545).
    node: {
      type: "edr-simulated",
      chainType: "l1",
      chainId: CHAIN_ID,
      hardfork: EVM_VERSION,
      blockGasLimit,
      mining,
      // Vários blocos podem cair no mesmo segundo (automine sob carga ou intervalos
      // menores que 1 s). Sem esta opção o Hardhat soma 1 s a cada bloco e o relógio da
      // cadeia, que carimba os registros e eventos, se adianta em relação ao real.
      allowBlocksWithSameTimestamp: true,
    },
    // Cliente HTTP do nó local; usa as contas de desenvolvimento desbloqueadas do nó.
    localhost: {
      type: "http",
      chainType: "l1",
      chainId: CHAIN_ID,
      url: process.env.IRIS_RPC_URL ?? "http://127.0.0.1:8545",
    },
  },
  test: {
    mocha: {
      timeout: 60_000,
    },
  },
});
