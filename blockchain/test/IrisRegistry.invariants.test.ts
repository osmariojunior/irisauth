// Testes de propriedade do IrisRegistry: sequências pseudoaleatórias de chamadas,
// conferidas passo a passo contra um modelo de referência e contra os invariantes do
// contrato (lista em docs/registros/contrato_invariantes_e_testes.md).
//
// O modelo (classe Model) reproduz a tabela de transições de docs/contrato.md (seção 4)
// e as regras de acesso da seção 5, conferindo as condições na mesma ordem do contrato,
// para prever também QUAL erro customizado cada chamada recebe. O gerador (classe
// Generator) usa um gerador pseudoaleatório próprio (mulberry32) com semente fixa. Os
// atores são a proprietária, 3 operadoras, 2 titulares e 1 estranho; pseudônimos e hashes
// saem de conjuntos pequenos (4 pseudônimos e o zero; 6 hashes fixos, o hash vigente de
// algum usuário, o zero e hashes novos), para forçar colisões. Toda chamada é enviada com
// limite de gás fixo, de modo que também as que revertem viram transação minerada (com
// recibo de falha).
//
// Depois de cada operação o teste confere:
//   1. o resultado contra o modelo: evento e argumentos (com o carimbo de tempo do bloco),
//      ou erro customizado e argumentos; o retorno de logVerification (staticCall);
//   2. o estado lido do contrato contra o modelo: getRecord, isActive, isCurrentTemplate,
//      templateHashUsed, isOperator e isAuthorized;
//   3. os invariantes, sobre os valores lidos do contrato (sem passar pelo modelo);
//   4. a raiz do armazenamento da conta (eth_getProof): muda se e somente se o modelo muda;
//   5. nas operações bem-sucedidas, os slots gravados (SSTORE no rastreio de
//      debug_traceTransaction): exatamente os previstos para a operação.
//
// Tamanho padrão curto, para o npm test continuar rápido. Rodada longa, por exemplo:
//   IRIS_INV_SEQUENCES=200 IRIS_INV_STEPS=300 npx hardhat test mocha test/IrisRegistry.invariants.test.ts
// Outra semente: IRIS_INV_SEED=<inteiro de 0 a 4294967295>. Uma falha informa a semente, a
// sequência, o passo e a operação, o que basta para reproduzi-la.
// Executar com: npm test   (rede simulada em processo, automine).
import { expect } from "chai";
import type { Contract, ErrorDescription, Signer, TransactionReceipt, TransactionResponse } from "ethers";
import { network } from "hardhat";

const { ethers, networkHelpers } = await network.create();

/** Estados do enum Status do contrato. */
const Status = { None: 0n, Active: 1n, Revoked: 2n } as const;
const STATUS_NAME = new Map<bigint, string>([
  [Status.None, "None"],
  [Status.Active, "Active"],
  [Status.Revoked, "Revoked"],
]);

const ZERO = ethers.ZeroHash;
const ZERO_ADDRESS = ethers.ZeroAddress;

/** Posições das variáveis de estado (`owner` é immutable e não ocupa slot). */
const SLOT_IS_OPERATOR = 0n;
const SLOT_TEMPLATE_HASH_USED = 1n;
const SLOT_RECORDS = 2n;

const DEFAULT_SEED = 20261119;
const DEFAULT_SEQUENCES = 8;
const DEFAULT_STEPS = 150;
/** A cada quantos passos o teste confere templateHashUsed para todos os hashes já sorteados. */
const FULL_CHECK_EVERY = 20;
/** Limite de gás fixo: evita a estimativa e faz a chamada que reverte virar transação minerada. */
const TX_GAS_LIMIT = 500_000;

function intFromEnv(name: string, fallback: number, min: number, max: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === "") {
    return fallback;
  }
  const value = Number(raw);
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new Error(`${name} deve ser um inteiro entre ${min} e ${max} (recebido: "${raw}")`);
  }
  return value;
}

const SEED = intFromEnv("IRIS_INV_SEED", DEFAULT_SEED, 0, 0xffffffff);
const SEQUENCES = intFromEnv("IRIS_INV_SEQUENCES", DEFAULT_SEQUENCES, 1, 100_000);
const STEPS = intFromEnv("IRIS_INV_STEPS", DEFAULT_STEPS, 1, 100_000);

// ---------------------------------------------------------------------------------------
// Gerador pseudoaleatório determinístico (mulberry32, 32 bits de estado).
// ---------------------------------------------------------------------------------------

class Rng {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  /** Número em [0, 1). */
  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  int(n: number): number {
    return Math.floor(this.next() * n);
  }

  chance(p: number): boolean {
    return this.next() < p;
  }

  pick<T>(items: readonly T[]): T {
    return items[this.int(items.length)];
  }

  weighted<T>(entries: readonly (readonly [T, number])[]): T {
    const total = entries.reduce((sum, [, weight]) => sum + weight, 0);
    let r = this.next() * total;
    for (const [value, weight] of entries) {
      r -= weight;
      if (r < 0) {
        return value;
      }
    }
    return entries[entries.length - 1][0];
  }
}

/** Semente da sequência `index`, derivada da semente base. */
function sequenceSeed(base: number, index: number): number {
  return (base ^ Math.imul(index + 1, 0x9e3779b9)) >>> 0;
}

// ---------------------------------------------------------------------------------------
// Atores, rótulos e operações.
// ---------------------------------------------------------------------------------------

const ACTOR_NAMES = ["owner", "op1", "op2", "op3", "holder1", "holder2", "stranger"] as const;
type ActorName = (typeof ACTOR_NAMES)[number];
/** Conta passada como argumento: um ator ou o endereço zero. */
type AccountRef = ActorName | "zero";
const ACCOUNT_REFS: readonly AccountRef[] = [...ACTOR_NAMES, "zero"];

const USER_LABELS = ["u0", "u1", "u2", "u3"] as const;
/** Pseudônimos observados a cada passo (inclui o zero, que nunca pode ser registrado). */
const OBSERVED_USERS: readonly string[] = [...USER_LABELS, "zero"];
const POOL_LABELS = ["p0", "p1", "p2", "p3", "p4", "p5"] as const;
const FIXED_HASH_LABELS: readonly string[] = ["zero", ...POOL_LABELS];

/** Operação sorteada, descrita só por rótulos (é o que entra na impressão digital). */
type Op =
  | { fn: "setOperator"; caller: ActorName; target: AccountRef; authorized: boolean }
  | { fn: "registerTemplate"; caller: ActorName; user: string; hash: string; holder: AccountRef }
  | { fn: "logVerification"; caller: ActorName; user: string; hash: string; matched: boolean }
  | { fn: "revokeTemplate"; caller: ActorName; user: string }
  | { fn: "reissueTemplate"; caller: ActorName; user: string; hash: string };

/** A mesma operação com os valores que vão para a cadeia. */
type Call =
  | { fn: "setOperator"; sender: string; target: string; authorized: boolean }
  | { fn: "registerTemplate"; sender: string; userId: string; templateHash: string; holder: string }
  | { fn: "logVerification"; sender: string; userId: string; templateHash: string; matched: boolean }
  | { fn: "revokeTemplate"; sender: string; userId: string }
  | { fn: "reissueTemplate"; sender: string; userId: string; templateHash: string };

/** Traduz rótulos em valores e de volta. */
class World {
  private readonly nameByAddress = new Map<string, ActorName>();
  private readonly hashByLabel = new Map<string, string>();
  private readonly labelByHash = new Map<string, string>();

  constructor(readonly addresses: Readonly<Record<ActorName, string>>) {
    for (const name of ACTOR_NAMES) {
      this.nameByAddress.set(addresses[name], name);
    }
  }

  account(ref: AccountRef): string {
    return ref === "zero" ? ZERO_ADDRESS : this.addresses[ref];
  }

  actorAt(address: string): ActorName | undefined {
    return this.nameByAddress.get(address);
  }

  userId(label: string): string {
    return label === "zero" ? ZERO : ethers.id(`invariante:usuario:${label}`);
  }

  templateHash(label: string): string {
    let value = this.hashByLabel.get(label);
    if (value === undefined) {
      value = label === "zero" ? ZERO : ethers.id(`invariante:template:${label}`);
      this.hashByLabel.set(label, value);
      this.labelByHash.set(value, label);
    }
    return value;
  }

  hashLabel(value: string): string | undefined {
    return this.labelByHash.get(value);
  }

  resolve(op: Op): Call {
    const sender = this.addresses[op.caller];
    switch (op.fn) {
      case "setOperator":
        return { fn: op.fn, sender, target: this.account(op.target), authorized: op.authorized };
      case "registerTemplate":
        return {
          fn: op.fn,
          sender,
          userId: this.userId(op.user),
          templateHash: this.templateHash(op.hash),
          holder: this.account(op.holder),
        };
      case "logVerification":
        return {
          fn: op.fn,
          sender,
          userId: this.userId(op.user),
          templateHash: this.templateHash(op.hash),
          matched: op.matched,
        };
      case "revokeTemplate":
        return { fn: op.fn, sender, userId: this.userId(op.user) };
      case "reissueTemplate":
        return { fn: op.fn, sender, userId: this.userId(op.user), templateHash: this.templateHash(op.hash) };
    }
  }
}

// ---------------------------------------------------------------------------------------
// Modelo de referência.
// ---------------------------------------------------------------------------------------

interface RecordState {
  templateHash: string;
  status: bigint;
  version: bigint;
  registeredAt: bigint;
  updatedAt: bigint;
  holder: string;
}

const EMPTY_RECORD: Readonly<RecordState> = Object.freeze({
  templateHash: ZERO,
  status: Status.None,
  version: 0n,
  registeredAt: 0n,
  updatedAt: 0n,
  holder: ZERO_ADDRESS,
});

/** O contrato guarda os 32 bits baixos de block.timestamp (uint32). */
function ts32(blockTimestamp: bigint): bigint {
  return blockTimestamp & 0xffffffffn;
}

type Prediction =
  | { ok: false; label: string; error: string; args: unknown[] }
  | {
      ok: true;
      label: string;
      event: string;
      eventArgs: (blockTimestamp: bigint) => unknown[];
      /** Retorno previsto de logVerification. */
      accepted?: boolean;
      /** Se o armazenamento do contrato muda (setOperator com o mesmo valor não muda). */
      changesStorage: boolean;
      apply: (blockTimestamp: bigint) => void;
    };

class Model {
  readonly operators = new Map<string, boolean>();
  readonly records = new Map<string, RecordState>();
  readonly used = new Set<string>();

  constructor(readonly owner: string) {}

  record(userId: string): RecordState {
    return this.records.get(userId) ?? { ...EMPTY_RECORD };
  }

  isOperator(account: string): boolean {
    return this.operators.get(account) ?? false;
  }

  isAuthorized(account: string): boolean {
    return account === this.owner || this.isOperator(account);
  }

  /** Prevê o resultado de `call` sem alterar o modelo; `apply` aplica o efeito. */
  predict(call: Call): Prediction {
    const revert = (label: string, error: string, ...args: unknown[]): Prediction => ({
      ok: false,
      label: `${call.fn}: ${label}`,
      error,
      args,
    });
    switch (call.fn) {
      case "setOperator": {
        // onlyOwner, depois ZeroAddress (IrisRegistry.sol:175-177).
        if (call.sender !== this.owner) return revert("NotOwner", "NotOwner", call.sender);
        if (call.target === ZERO_ADDRESS) return revert("ZeroAddress", "ZeroAddress");
        const changes = this.isOperator(call.target) !== call.authorized;
        return {
          ok: true,
          label: `setOperator: ${call.authorized ? "autoriza" : "desautoriza"}${changes ? "" : " (sem mudança)"}`,
          event: "OperatorSet",
          eventArgs: () => [call.target, call.authorized],
          changesStorage: changes,
          apply: () => {
            this.operators.set(call.target, call.authorized);
          },
        };
      }
      case "registerTemplate": {
        // onlyAuthorized, ZeroUserId, ZeroTemplateHash, AlreadyRegistered, TemplateHashAlreadyUsed (190-195).
        if (!this.isAuthorized(call.sender)) return revert("NotAuthorized", "NotAuthorized", call.sender);
        if (call.userId === ZERO) return revert("ZeroUserId", "ZeroUserId");
        if (call.templateHash === ZERO) return revert("ZeroTemplateHash", "ZeroTemplateHash");
        const rec = this.record(call.userId);
        if (rec.status !== Status.None) {
          return revert(`AlreadyRegistered (${STATUS_NAME.get(rec.status)})`, "AlreadyRegistered", call.userId);
        }
        if (this.used.has(call.templateHash)) {
          return revert("TemplateHashAlreadyUsed", "TemplateHashAlreadyUsed", call.templateHash);
        }
        return {
          ok: true,
          label: `registerTemplate: None -> Active (${call.holder === ZERO_ADDRESS ? "sem" : "com"} titular)`,
          event: "Registered",
          eventArgs: (ts) => [call.userId, call.templateHash, 1n, call.sender, ts32(ts), call.holder],
          changesStorage: true,
          apply: (ts) => {
            this.used.add(call.templateHash);
            this.records.set(call.userId, {
              templateHash: call.templateHash,
              status: Status.Active,
              version: 1n,
              registeredAt: ts32(ts),
              updatedAt: ts32(ts),
              holder: call.holder,
            });
          },
        };
      }
      case "logVerification": {
        // onlyAuthorized, ZeroUserId; accepted = matched && Active && hash vigente (219-227).
        if (!this.isAuthorized(call.sender)) return revert("NotAuthorized", "NotAuthorized", call.sender);
        if (call.userId === ZERO) return revert("ZeroUserId", "ZeroUserId");
        const rec = this.record(call.userId);
        const accepted = call.matched && rec.status === Status.Active && rec.templateHash === call.templateHash;
        let label: string;
        if (rec.status !== Status.Active) {
          label = `${STATUS_NAME.get(rec.status)} (rejeitada)`;
        } else if (accepted) {
          label = "Active: aceita";
        } else if (!call.matched) {
          label = "Active: rejeitada (matched = false)";
        } else {
          label = "Active: rejeitada (hash diferente do vigente)";
        }
        return {
          ok: true,
          label: `logVerification: ${label}`,
          event: "VerificationLogged",
          eventArgs: (ts) => [
            call.userId,
            call.templateHash,
            call.matched,
            accepted,
            rec.status,
            rec.version,
            call.sender,
            ts,
          ],
          accepted,
          changesStorage: false,
          apply: () => {},
        };
      }
      case "revokeTemplate": {
        // Autorização (proprietária, operadora ou titular) antes do estado (249-255).
        const rec = this.record(call.userId);
        const byHolder = call.sender === rec.holder;
        if (!byHolder && call.sender !== this.owner && !this.isOperator(call.sender)) {
          return revert("NotAuthorized", "NotAuthorized", call.sender);
        }
        if (rec.status === Status.None) return revert("NotRegistered", "NotRegistered", call.userId);
        if (rec.status === Status.Revoked) return revert("AlreadyRevoked", "AlreadyRevoked", call.userId);
        return {
          ok: true,
          label: `revokeTemplate: Active -> Revoked (${byHolder ? "pelo titular" : "pela proprietária ou operadora"})`,
          event: "Revoked",
          eventArgs: (ts) => [call.userId, rec.templateHash, rec.version, call.sender, ts32(ts), byHolder],
          changesStorage: true,
          apply: (ts) => {
            this.records.set(call.userId, { ...rec, status: Status.Revoked, updatedAt: ts32(ts) });
          },
        };
      }
      case "reissueTemplate": {
        // onlyAuthorized, ZeroTemplateHash, NotRegistered, TemplateHashAlreadyUsed (271-275).
        // O estouro da versão (Panic 0x11 em 16.777.215) não é alcançável aqui; está em
        // IrisRegistry.layout.test.ts.
        if (!this.isAuthorized(call.sender)) return revert("NotAuthorized", "NotAuthorized", call.sender);
        if (call.templateHash === ZERO) return revert("ZeroTemplateHash", "ZeroTemplateHash");
        const rec = this.record(call.userId);
        if (rec.status === Status.None) return revert("NotRegistered", "NotRegistered", call.userId);
        if (this.used.has(call.templateHash)) {
          return revert("TemplateHashAlreadyUsed", "TemplateHashAlreadyUsed", call.templateHash);
        }
        return {
          ok: true,
          label: `reissueTemplate: ${STATUS_NAME.get(rec.status)} -> Active`,
          event: "Reissued",
          eventArgs: (ts) => [call.userId, rec.templateHash, call.templateHash, rec.version + 1n, call.sender, ts32(ts)],
          changesStorage: true,
          apply: (ts) => {
            this.used.add(call.templateHash);
            this.records.set(call.userId, {
              ...rec,
              templateHash: call.templateHash,
              status: Status.Active,
              version: rec.version + 1n,
              updatedAt: ts32(ts),
            });
          },
        };
      }
    }
  }
}

/** Modelo no estado inicial da fixture: as três operadoras autorizadas. */
function initialModel(world: World): Model {
  const model = new Model(world.addresses.owner);
  for (const name of ["op1", "op2", "op3"] as const) {
    model.operators.set(world.addresses[name], true);
  }
  return model;
}

// ---------------------------------------------------------------------------------------
// Gerador de operações.
// ---------------------------------------------------------------------------------------

const OP_WEIGHTS = [
  ["registerTemplate", 22],
  ["logVerification", 28],
  ["revokeTemplate", 20],
  ["reissueTemplate", 20],
  ["setOperator", 10],
] as const;
const CALLER_WEIGHTS = [
  ["owner", 15],
  ["op1", 20],
  ["op2", 20],
  ["op3", 15],
  ["holder1", 10],
  ["holder2", 10],
  ["stranger", 10],
] as const;
const HOLDER_WEIGHTS = [
  ["zero", 40],
  ["holder1", 22],
  ["holder2", 22],
  ["op1", 6],
  ["owner", 5],
  ["stranger", 5],
] as const;
const TARGET_WEIGHTS = [
  ["op1", 25],
  ["op2", 20],
  ["op3", 25],
  ["holder1", 7],
  ["holder2", 7],
  ["stranger", 6],
  ["owner", 5],
  ["zero", 5],
] as const;
const NON_OWNER: readonly ActorName[] = ACTOR_NAMES.filter((name) => name !== "owner");

class Generator {
  private fresh = 0;
  /** Todos os rótulos de hash que esta sequência pode ter usado. */
  readonly hashLabels = new Set<string>(FIXED_HASH_LABELS);

  constructor(
    private readonly rng: Rng,
    private readonly world: World,
    private readonly model: Model,
  ) {}

  next(): Op {
    const fn = this.rng.weighted(OP_WEIGHTS);
    switch (fn) {
      case "setOperator": {
        const caller = this.rng.chance(0.6) ? "owner" : this.rng.pick(NON_OWNER);
        return { fn, caller, target: this.rng.weighted(TARGET_WEIGHTS), authorized: this.rng.chance(0.65) };
      }
      case "registerTemplate":
        return { fn, caller: this.caller(), user: this.user(), hash: this.hash(), holder: this.rng.weighted(HOLDER_WEIGHTS) };
      case "logVerification": {
        const caller = this.caller();
        const user = this.user();
        const current = this.currentHashLabel(user);
        const hash = this.rng.chance(0.5) && current !== undefined ? current : this.hash();
        return { fn, caller, user, hash, matched: this.rng.chance(0.7) };
      }
      case "revokeTemplate": {
        const user = this.user();
        const holder = this.holderOf(user);
        const caller = this.rng.chance(0.35) && holder !== undefined ? holder : this.caller();
        return { fn, caller, user };
      }
      case "reissueTemplate":
        return { fn, caller: this.caller(), user: this.user(), hash: this.hash() };
    }
  }

  private caller(): ActorName {
    return this.rng.weighted(CALLER_WEIGHTS);
  }

  private user(): string {
    return this.rng.chance(0.04) ? "zero" : this.rng.pick(USER_LABELS);
  }

  /** Zero, um dos 6 hashes fixos, o hash vigente de um usuário ou um hash novo. */
  private hash(): string {
    const r = this.rng.next();
    if (r < 0.04) return "zero";
    if (r < 0.4) return this.rng.pick(POOL_LABELS);
    if (r < 0.62) {
      const other = this.rng.pick(USER_LABELS);
      return this.currentHashLabel(other) ?? this.rng.pick(POOL_LABELS);
    }
    const label = `f${this.fresh++}`;
    this.hashLabels.add(label);
    return label;
  }

  private currentHashLabel(user: string): string | undefined {
    const rec = this.model.record(this.world.userId(user));
    return rec.status === Status.None ? undefined : this.world.hashLabel(rec.templateHash);
  }

  private holderOf(user: string): ActorName | undefined {
    const rec = this.model.record(this.world.userId(user));
    return rec.holder === ZERO_ADDRESS ? undefined : this.world.actorAt(rec.holder);
  }
}

/**
 * Resultados que o tamanho padrão tem de exercitar: as 12 células da tabela e os 9 erros
 * customizados, em cada função que pode devolvê-los.
 */
const REQUIRED_LABELS = [
  "setOperator: NotOwner",
  "setOperator: ZeroAddress",
  "setOperator: autoriza",
  "setOperator: desautoriza",
  "registerTemplate: NotAuthorized",
  "registerTemplate: ZeroUserId",
  "registerTemplate: ZeroTemplateHash",
  "registerTemplate: None -> Active (sem titular)",
  "registerTemplate: None -> Active (com titular)",
  "registerTemplate: AlreadyRegistered (Active)",
  "registerTemplate: AlreadyRegistered (Revoked)",
  "registerTemplate: TemplateHashAlreadyUsed",
  "logVerification: NotAuthorized",
  "logVerification: ZeroUserId",
  "logVerification: None (rejeitada)",
  "logVerification: Active: aceita",
  "logVerification: Active: rejeitada (matched = false)",
  "logVerification: Active: rejeitada (hash diferente do vigente)",
  "logVerification: Revoked (rejeitada)",
  "revokeTemplate: NotAuthorized",
  "revokeTemplate: NotRegistered",
  "revokeTemplate: Active -> Revoked (pelo titular)",
  "revokeTemplate: Active -> Revoked (pela proprietária ou operadora)",
  "revokeTemplate: AlreadyRevoked",
  "reissueTemplate: NotAuthorized",
  "reissueTemplate: ZeroTemplateHash",
  "reissueTemplate: NotRegistered",
  "reissueTemplate: TemplateHashAlreadyUsed",
  "reissueTemplate: Active -> Active",
  "reissueTemplate: Revoked -> Active",
] as const;

interface SimulationResult {
  fingerprint: string;
  stats: Map<string, number>;
}

/** Roda só o gerador e o modelo (sem cadeia), com carimbos de tempo fictícios. */
function simulate(world: World, seed: number, sequences: number, steps: number): SimulationResult {
  const lines: string[] = [];
  const stats = new Map<string, number>();
  for (let s = 0; s < sequences; s++) {
    const model = initialModel(world);
    const generator = new Generator(new Rng(sequenceSeed(seed, s)), world, model);
    for (let step = 0; step < steps; step++) {
      const op = generator.next();
      lines.push(JSON.stringify(op));
      const prediction = model.predict(world.resolve(op));
      stats.set(prediction.label, (stats.get(prediction.label) ?? 0) + 1);
      if (prediction.ok) {
        prediction.apply(BigInt(step + 1));
      }
    }
  }
  return { fingerprint: ethers.id(lines.join("\n")), stats };
}

// ---------------------------------------------------------------------------------------
// Execução na rede em processo.
// ---------------------------------------------------------------------------------------

type Account = Awaited<ReturnType<typeof ethers.getSigners>>[number];

function asSigner(contract: Contract, signer: Signer): Contract {
  return contract.connect(signer) as Contract;
}

async function deployFixture() {
  const signers = await ethers.getSigners();
  const accounts = Object.fromEntries(ACTOR_NAMES.map((name, i) => [name, signers[i]])) as Record<ActorName, Account>;
  const registry = await ethers.deployContract("IrisRegistry", [], accounts.owner);
  await registry.waitForDeployment();
  for (const name of ["op1", "op2", "op3"] as const) {
    await (await asSigner(registry, accounts.owner).setOperator(accounts[name].address, true)).wait();
  }
  return { registry, address: await registry.getAddress(), accounts };
}

/** Slot de `mapa[chave]` para um mapeamento declarado na posição `position`. */
function mappingSlot(keyType: "bytes32" | "address", key: string, position: bigint): bigint {
  return BigInt(ethers.keccak256(ethers.AbiCoder.defaultAbiCoder().encode([keyType, "uint256"], [key, position])));
}

/** Slots que cada operação bem-sucedida grava (SSTORE), pelo leiaute de IrisRegistry.layout.test.ts. */
function expectedSlots(call: Call): bigint[] {
  switch (call.fn) {
    case "setOperator":
      return [mappingSlot("address", call.target, SLOT_IS_OPERATOR)];
    case "registerTemplate":
    case "reissueTemplate": {
      const base = mappingSlot("bytes32", call.userId, SLOT_RECORDS);
      return [mappingSlot("bytes32", call.templateHash, SLOT_TEMPLATE_HASH_USED), base, base + 1n];
    }
    case "revokeTemplate":
      return [mappingSlot("bytes32", call.userId, SLOT_RECORDS) + 1n];
    case "logVerification":
      return [];
  }
}

function sortedUnique(values: Iterable<bigint>): bigint[] {
  return [...new Set(values)].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}

/** Slots gravados pela transação, lidos do rastreio (o topo da pilha do SSTORE é a chave). */
async function storedSlots(txHash: string): Promise<bigint[]> {
  const trace = await ethers.provider.send("debug_traceTransaction", [
    txHash,
    { disableMemory: true, disableStorage: true },
  ]);
  const slots: bigint[] = [];
  for (const log of trace.structLogs as { op: string; stack: string[] }[]) {
    if (log.op === "SSTORE") {
      slots.push(BigInt(log.stack[log.stack.length - 1]));
    }
  }
  return sortedUnique(slots);
}

async function storageRoot(address: string): Promise<string> {
  return (await ethers.provider.send("eth_getProof", [address, [], "latest"])).storageHash as string;
}

function sendCall(registry: Contract, signer: Signer, call: Call): Promise<TransactionResponse> {
  const contract = asSigner(registry, signer);
  const overrides = { gasLimit: TX_GAS_LIMIT };
  switch (call.fn) {
    case "setOperator":
      return contract.setOperator(call.target, call.authorized, overrides);
    case "registerTemplate":
      return contract.registerTemplate(call.userId, call.templateHash, call.holder, overrides);
    case "logVerification":
      return contract.logVerification(call.userId, call.templateHash, call.matched, overrides);
    case "revokeTemplate":
      return contract.revokeTemplate(call.userId, overrides);
    case "reissueTemplate":
      return contract.reissueTemplate(call.userId, call.templateHash, overrides);
  }
}

type Executed =
  | { ok: true; receipt: TransactionReceipt }
  | { ok: false; receipt: TransactionReceipt; error: ErrorDescription };

/** Envia a chamada; uma reversão vira `ok: false`, com o recibo da transação minerada. */
async function execute(registry: Contract, signer: Signer, call: Call): Promise<Executed> {
  try {
    const receipt = await (await sendCall(registry, signer, call)).wait();
    if (receipt === null) {
      throw new Error("recibo indisponível");
    }
    return { ok: true, receipt };
  } catch (e) {
    const err = e as { data?: unknown; transactionHash?: unknown };
    if (typeof err.data !== "string" || typeof err.transactionHash !== "string") {
      throw e;
    }
    const error = registry.interface.parseError(err.data);
    if (error === null) {
      throw new Error(`reversão com dados desconhecidos: ${err.data}`);
    }
    const receipt = await ethers.provider.getTransactionReceipt(err.transactionHash);
    if (receipt === null) {
      throw new Error(`transação revertida sem recibo: ${err.transactionHash}`);
    }
    return { ok: false, receipt, error };
  }
}

interface Observation {
  /** Por rótulo de usuário. */
  records: Map<string, RecordState>;
  /** templateHashUsed por rótulo de hash (só os conferidos neste passo). */
  used: Map<string, boolean>;
  operators: Map<AccountRef, boolean>;
  authorized: Map<AccountRef, boolean>;
}

/**
 * Lê o estado do contrato no domínio do teste e confere a coerência das consultas:
 * isActive ⇔ Active; isCurrentTemplate(u, h) ⇔ Active e h vigente; isAuthorized(a) ⇔
 * a é a proprietária ou isOperator(a).
 */
async function observe(
  registry: Contract,
  world: World,
  extraHashLabels: Iterable<string>,
  probeHash: string | undefined,
  where: string,
): Promise<Observation> {
  const records = new Map<string, RecordState>();
  for (const label of OBSERVED_USERS) {
    const userId = world.userId(label);
    const r = await registry.getRecord(userId);
    const rec: RecordState = {
      templateHash: r.templateHash,
      status: r.status,
      version: r.version,
      registeredAt: r.registeredAt,
      updatedAt: r.updatedAt,
      holder: r.holder,
    };
    records.set(label, rec);
    const active = rec.status === Status.Active;
    expect(await registry.isActive(userId), `${where}: isActive(${label})`).to.equal(active);
    expect(await registry.isCurrentTemplate(userId, rec.templateHash), `${where}: isCurrentTemplate(${label}, vigente)`).to.equal(
      active,
    );
    if (probeHash !== undefined) {
      expect(await registry.isCurrentTemplate(userId, probeHash), `${where}: isCurrentTemplate(${label}, hash da operação)`).to.equal(
        active && rec.templateHash === probeHash,
      );
    }
  }

  const hashLabels = new Set<string>([...FIXED_HASH_LABELS, ...extraHashLabels]);
  for (const rec of records.values()) {
    if (rec.status !== Status.None) {
      const label = world.hashLabel(rec.templateHash);
      expect(label, `${where}: hash vigente fora do domínio do teste: ${rec.templateHash}`).to.not.equal(undefined);
      hashLabels.add(label as string);
    }
  }
  const used = new Map<string, boolean>();
  for (const label of hashLabels) {
    used.set(label, await registry.templateHashUsed(world.templateHash(label)));
  }

  const operators = new Map<AccountRef, boolean>();
  const authorized = new Map<AccountRef, boolean>();
  for (const ref of ACCOUNT_REFS) {
    const account = world.account(ref);
    const isOp: boolean = await registry.isOperator(account);
    const isAuth: boolean = await registry.isAuthorized(account);
    operators.set(ref, isOp);
    authorized.set(ref, isAuth);
    expect(isAuth, `${where}: isAuthorized(${ref})`).to.equal(account === world.addresses.owner || isOp);
  }
  return { records, used, operators, authorized };
}

function userOf(op: Op): string | undefined {
  return op.fn === "setOperator" ? undefined : op.user;
}

function hashOf(op: Op): string | undefined {
  return op.fn === "registerTemplate" || op.fn === "logVerification" || op.fn === "reissueTemplate" ? op.hash : undefined;
}

/** Invariantes sobre valores lidos do contrato (antes e depois da operação), sem o modelo. */
function checkInvariants(
  where: string,
  world: World,
  op: Op,
  call: Call,
  executed: Executed,
  before: Observation,
  after: Observation,
  everUsed: Set<string>,
  rootChanged: boolean,
  eventArgs: unknown[] | undefined,
): void {
  const changesRecord = executed.ok && (op.fn === "registerTemplate" || op.fn === "revokeTemplate" || op.fn === "reissueTemplate");

  // Reversão é atômica: nada no armazenamento muda e nenhum evento sai.
  if (!executed.ok) {
    expect(rootChanged, `${where}: reversão alterou o armazenamento`).to.equal(false);
    expect(executed.receipt.logs.length, `${where}: reversão emitiu evento`).to.equal(0);
  }
  // logVerification não altera o armazenamento.
  if (op.fn === "logVerification") {
    expect(rootChanged, `${where}: logVerification alterou o armazenamento`).to.equal(false);
  }

  const currentHashes = new Map<string, string>();
  for (const label of OBSERVED_USERS) {
    const prev = before.records.get(label) as RecordState;
    const cur = after.records.get(label) as RecordState;
    const touched = changesRecord && userOf(op) === label;
    const w = `${where}: usuário ${label}`;

    // Só a operação bem-sucedida sobre o próprio usuário muda o seu registro.
    if (!touched) {
      expect(cur, `${w}: registro mudou sem operação sobre ele`).to.deep.equal(prev);
    }
    // O pseudônimo zero nunca tem registro.
    if (label === "zero") {
      expect(cur, `${w}: pseudônimo zero com registro`).to.deep.equal({ ...EMPTY_RECORD });
    }
    // Estado nunca volta a None; registro em None é todo zero.
    if (prev.status !== Status.None) {
      expect(cur.status, `${w}: estado voltou a None`).to.not.equal(Status.None);
    }
    if (cur.status === Status.None) {
      expect(cur, `${w}: registro em None com campos não nulos`).to.deep.equal({ ...EMPTY_RECORD });
    }
    // Versão: >= 1 se e somente se registrado; nunca diminui; depois do cadastro só muda na reemissão, de +1.
    expect(cur.status !== Status.None, `${w}: versão ${cur.version} incoerente com o estado`).to.equal(cur.version >= 1n);
    expect(cur.version >= prev.version, `${w}: versão diminuiu de ${prev.version} para ${cur.version}`).to.equal(true);
    if (prev.status !== Status.None && cur.version !== prev.version) {
      expect(op.fn === "reissueTemplate" && touched && cur.version === prev.version + 1n, `${w}: versão mudou fora da reemissão`).to.equal(
        true,
      );
    }
    if (prev.status === Status.None && cur.status !== Status.None) {
      expect(op.fn === "registerTemplate" && cur.version === 1n, `${w}: saiu de None sem registerTemplate`).to.equal(true);
    }
    // Titular e registeredAt não mudam depois do cadastro.
    if (prev.status !== Status.None) {
      expect(cur.holder, `${w}: titular mudou`).to.equal(prev.holder);
      expect(cur.registeredAt, `${w}: registeredAt mudou`).to.equal(prev.registeredAt);
    }
    // revokeTemplate só muda o estado (para Revoked) e updatedAt.
    if (touched && op.fn === "revokeTemplate") {
      expect(cur.status, `${w}: revogação não levou a Revoked`).to.equal(Status.Revoked);
      expect({ ...cur, status: prev.status, updatedAt: prev.updatedAt }, `${w}: revogação mexeu em outro campo`).to.deep.equal(prev);
    }
    if (cur.status !== Status.None) {
      expect(cur.updatedAt >= cur.registeredAt, `${w}: updatedAt anterior a registeredAt`).to.equal(true);
      // Todo hash vigente está em templateHashUsed.
      const hashLabel = world.hashLabel(cur.templateHash) ?? `desconhecido:${cur.templateHash}`;
      expect(after.used.get(hashLabel), `${w}: hash vigente ${hashLabel} não consta como usado`).to.equal(true);
      // Dois usuários nunca têm o mesmo hash vigente.
      const other = currentHashes.get(cur.templateHash);
      expect(other, `${w}: hash vigente compartilhado com ${other}`).to.equal(undefined);
      currentHashes.set(cur.templateHash, label);
    }
  }

  // Hash usado nunca deixa de ser usado; o hash zero nunca é usado.
  for (const [label, used] of after.used) {
    if (everUsed.has(label)) {
      expect(used, `${where}: hash ${label} deixou de constar como usado`).to.equal(true);
    }
    if (used) {
      everUsed.add(label);
    }
  }
  expect(after.used.get("zero"), `${where}: hash zero consta como usado`).to.equal(false);

  // Só a proprietária altera isOperator, e só para a conta alvo de setOperator.
  const changedOperators = ACCOUNT_REFS.filter((ref) => before.operators.get(ref) !== after.operators.get(ref));
  if (changedOperators.length > 0) {
    expect(
      op.fn === "setOperator" && executed.ok && op.caller === "owner" && changedOperators.length === 1 && changedOperators[0] === op.target,
      `${where}: isOperator mudou para ${changedOperators.join(", ")}`,
    ).to.equal(true);
  }
  expect(after.operators.get("zero"), `${where}: endereço zero como operadora`).to.equal(false);

  // accepted ⇔ matched, Active e hash vigente, sobre o registro lido ANTES da chamada.
  if (call.fn === "logVerification" && executed.ok && eventArgs !== undefined) {
    const prev = before.records.get(op.fn === "logVerification" ? op.user : "") as RecordState;
    const accepted = eventArgs[3];
    expect(accepted, `${where}: accepted incoerente com o registro`).to.equal(
      call.matched && prev.status === Status.Active && prev.templateHash === call.templateHash,
    );
    expect([eventArgs[4], eventArgs[5]], `${where}: estado e versão no evento`).to.deep.equal([prev.status, prev.version]);
  }
}

/** Estado lido do contrato igual ao do modelo. */
function compareWithModel(where: string, world: World, model: Model, observation: Observation): void {
  for (const [label, rec] of observation.records) {
    expect(rec, `${where}: getRecord(${label}) difere do modelo`).to.deep.equal(model.record(world.userId(label)));
  }
  for (const [label, used] of observation.used) {
    expect(used, `${where}: templateHashUsed(${label}) difere do modelo`).to.equal(model.used.has(world.templateHash(label)));
  }
  for (const [ref, isOp] of observation.operators) {
    expect(isOp, `${where}: isOperator(${ref}) difere do modelo`).to.equal(model.isOperator(world.account(ref)));
  }
  for (const [ref, isAuth] of observation.authorized) {
    expect(isAuth, `${where}: isAuthorized(${ref}) difere do modelo`).to.equal(model.isAuthorized(world.account(ref)));
  }
}

function formatStats(stats: Map<string, number>): string {
  return [...stats.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([label, count]) => `      ${String(count).padStart(6)}  ${label}`)
    .join("\n");
}

describe("IrisRegistry: invariantes em sequências aleatórias", function () {
  it("o modelo de referência reproduz a tabela de transições e as regras de acesso de docs/contrato.md", async function () {
    const signers = await ethers.getSigners();
    const world = new World(Object.fromEntries(ACTOR_NAMES.map((name, i) => [name, signers[i].address])) as Record<ActorName, string>);
    const op1 = world.addresses.op1;
    const u = world.userId("u0");
    const current = world.templateHash("p0");
    const fresh = world.templateHash("p1");
    const states = [Status.None, Status.Active, Status.Revoked];

    function modelIn(status: bigint): Model {
      const model = initialModel(world);
      if (status !== Status.None) {
        model.used.add(current);
        model.records.set(u, {
          templateHash: current,
          status,
          version: 3n,
          registeredAt: 10n,
          updatedAt: 20n,
          holder: world.addresses.holder1,
        });
      }
      return model;
    }
    function outcome(p: Prediction): string {
      return p.ok ? `ok:${p.event}${p.accepted === undefined ? "" : `:${p.accepted}`}` : `erro:${p.error}`;
    }

    // Linhas: None, Active, Revoked. Colunas da tabela da seção 4 de docs/contrato.md.
    const table: Record<string, string[]> = {
      registerTemplate: ["ok:Registered", "erro:AlreadyRegistered", "erro:AlreadyRegistered"],
      revokeTemplate: ["erro:NotRegistered", "ok:Revoked", "erro:AlreadyRevoked"],
      reissueTemplate: ["erro:NotRegistered", "ok:Reissued", "ok:Reissued"],
      logVerification: ["ok:VerificationLogged:false", "ok:VerificationLogged:true", "ok:VerificationLogged:false"],
    };
    const calls: Record<string, Call> = {
      registerTemplate: { fn: "registerTemplate", sender: op1, userId: u, templateHash: fresh, holder: ZERO_ADDRESS },
      revokeTemplate: { fn: "revokeTemplate", sender: op1, userId: u },
      reissueTemplate: { fn: "reissueTemplate", sender: op1, userId: u, templateHash: fresh },
      logVerification: { fn: "logVerification", sender: op1, userId: u, templateHash: current, matched: true },
    };
    for (const [fn, expected] of Object.entries(table)) {
      states.forEach((status, i) => {
        expect(outcome(modelIn(status).predict(calls[fn])), `${fn} em ${STATUS_NAME.get(status)}`).to.equal(expected[i]);
      });
    }

    // Efeitos: registro em Active versão 1 com titular; revogação só muda estado e updatedAt;
    // reemissão leva a Active com versão + 1 e preserva titular e registeredAt.
    let model = modelIn(Status.None);
    let p = model.predict({ ...calls.registerTemplate, holder: world.addresses.holder2 } as Call);
    expect(p.ok).to.equal(true);
    if (p.ok) p.apply(1000n);
    expect(model.record(u)).to.deep.equal({
      templateHash: fresh,
      status: Status.Active,
      version: 1n,
      registeredAt: 1000n,
      updatedAt: 1000n,
      holder: world.addresses.holder2,
    });
    model = modelIn(Status.Active);
    p = model.predict(calls.revokeTemplate);
    if (p.ok) p.apply(1000n);
    expect(model.record(u)).to.deep.include({ status: Status.Revoked, version: 3n, registeredAt: 10n, updatedAt: 1000n });
    for (const status of [Status.Active, Status.Revoked]) {
      model = modelIn(status);
      p = model.predict(calls.reissueTemplate);
      if (p.ok) p.apply(1000n);
      expect(model.record(u)).to.deep.equal({
        templateHash: fresh,
        status: Status.Active,
        version: 4n,
        registeredAt: 10n,
        updatedAt: 1000n,
        holder: world.addresses.holder1,
      });
      expect(model.used.has(current) && model.used.has(fresh)).to.equal(true);
    }

    // Acesso: o estranho não faz nada; o titular só revoga o próprio registro; só a
    // proprietária gerencia operadoras; a autorização é conferida antes do estado.
    const stranger = world.addresses.stranger;
    const holder1 = world.addresses.holder1;
    model = modelIn(Status.Active);
    for (const fn of Object.keys(calls)) {
      expect(outcome(model.predict({ ...calls[fn], sender: stranger } as Call)), `${fn} pelo estranho`).to.equal("erro:NotAuthorized");
    }
    expect(outcome(model.predict({ ...calls.revokeTemplate, sender: holder1 }))).to.equal("ok:Revoked");
    expect(outcome(model.predict({ ...calls.reissueTemplate, sender: holder1 } as Call))).to.equal("erro:NotAuthorized");
    expect(outcome(modelIn(Status.None).predict({ ...calls.revokeTemplate, sender: holder1 }))).to.equal("erro:NotAuthorized");
    expect(outcome(model.predict({ fn: "setOperator", sender: op1, target: stranger, authorized: true }))).to.equal("erro:NotOwner");
    expect(
      outcome(model.predict({ fn: "setOperator", sender: world.addresses.owner, target: ZERO_ADDRESS, authorized: true })),
    ).to.equal("erro:ZeroAddress");
  });

  it("o gerador é determinístico e, no tamanho padrão, exercita todas as células da tabela e todos os erros customizados", async function () {
    const signers = await ethers.getSigners();
    const world = new World(Object.fromEntries(ACTOR_NAMES.map((name, i) => [name, signers[i].address])) as Record<ActorName, string>);
    const first = simulate(world, DEFAULT_SEED, DEFAULT_SEQUENCES, DEFAULT_STEPS);
    const second = simulate(world, DEFAULT_SEED, DEFAULT_SEQUENCES, DEFAULT_STEPS);
    expect(second.fingerprint).to.equal(first.fingerprint);
    expect(simulate(world, DEFAULT_SEED + 1, DEFAULT_SEQUENCES, DEFAULT_STEPS).fingerprint).to.not.equal(first.fingerprint);
    const missing = REQUIRED_LABELS.filter((label) => (first.stats.get(label) ?? 0) === 0);
    expect(missing, "resultados nunca sorteados no tamanho padrão").to.deep.equal([]);
  });

  it("sequências aleatórias com semente fixa: contrato igual ao modelo e invariantes preservados a cada operação", async function () {
    this.timeout(Math.max(60_000, SEQUENCES * STEPS * 50));
    const started = performance.now();
    const { registry, address, accounts } = await networkHelpers.loadFixture(deployFixture);
    const world = new World(Object.fromEntries(ACTOR_NAMES.map((name) => [name, accounts[name].address])) as Record<ActorName, string>);
    const expected = simulate(world, SEED, SEQUENCES, STEPS);
    const lines: string[] = [];
    const stats = new Map<string, number>();
    let operations = 0;

    for (let s = 0; s < SEQUENCES; s++) {
      if (s > 0) {
        await networkHelpers.loadFixture(deployFixture); // volta ao estado da implantação
      }
      const seed = sequenceSeed(SEED, s);
      const model = initialModel(world);
      const generator = new Generator(new Rng(seed), world, model);
      const everUsed = new Set<string>();
      let successfulHashWrites = 0;
      let before = await observe(registry, world, [], undefined, `sequência ${s}, início`);
      compareWithModel(`sequência ${s}, início`, world, model, before);
      let root = await storageRoot(address);

      for (let step = 0; step < STEPS; step++) {
        const op = generator.next();
        lines.push(JSON.stringify(op));
        const where = `semente ${SEED}, sequência ${s} (semente ${seed}), passo ${step}, ${JSON.stringify(op)}`;
        const call = world.resolve(op);
        const prediction = model.predict(call);
        stats.set(prediction.label, (stats.get(prediction.label) ?? 0) + 1);
        const signer = accounts[op.caller];

        if (prediction.ok && prediction.accepted !== undefined && call.fn === "logVerification") {
          const returned = await asSigner(registry, signer).logVerification.staticCall(call.userId, call.templateHash, call.matched);
          expect(returned, `${where}: retorno de logVerification`).to.equal(prediction.accepted);
        }

        const executed = await execute(registry, signer, call);
        let eventArgs: unknown[] | undefined;
        if (prediction.ok) {
          expect(executed.ok, `${where}: o contrato reverteu (${executed.ok ? "" : executed.error.name}) e o modelo previa sucesso`).to.equal(
            true,
          );
          expect(executed.receipt.status, `${where}: status do recibo`).to.equal(1);
          const block = await ethers.provider.getBlock(executed.receipt.blockNumber);
          if (block === null) {
            throw new Error(`${where}: bloco indisponível`);
          }
          const blockTimestamp = BigInt(block.timestamp);
          const logs = executed.receipt.logs.filter((log) => log.address.toLowerCase() === address.toLowerCase());
          expect(logs.length, `${where}: número de eventos`).to.equal(1);
          expect(executed.receipt.logs.length, `${where}: evento de outro endereço`).to.equal(1);
          const parsed = registry.interface.parseLog(logs[0]);
          expect(parsed?.name, `${where}: evento emitido`).to.equal(prediction.event);
          eventArgs = parsed?.args.toArray();
          expect(eventArgs, `${where}: argumentos de ${prediction.event}`).to.deep.equal(prediction.eventArgs(blockTimestamp));
          expect(await storedSlots(executed.receipt.hash), `${where}: slots gravados`).to.deep.equal(
            sortedUnique(expectedSlots(call)),
          );
          prediction.apply(blockTimestamp);
          if (call.fn === "registerTemplate" || call.fn === "reissueTemplate") {
            successfulHashWrites += 1;
          }
        } else {
          expect(executed.ok, `${where}: o contrato aceitou e o modelo previa ${prediction.error}`).to.equal(false);
          if (!executed.ok) {
            expect(executed.error.name, `${where}: erro customizado`).to.equal(prediction.error);
            expect(executed.error.args.toArray(), `${where}: argumentos de ${prediction.error}`).to.deep.equal(prediction.args);
          }
          expect(executed.receipt.status, `${where}: status do recibo da reversão`).to.equal(0);
        }

        const newRoot = await storageRoot(address);
        const rootChanged = newRoot !== root;
        expect(rootChanged, `${where}: a raiz do armazenamento ${rootChanged ? "mudou" : "não mudou"}`).to.equal(
          prediction.ok && prediction.changesStorage,
        );
        root = newRoot;

        const fullCheck = (step + 1) % FULL_CHECK_EVERY === 0 || step === STEPS - 1;
        const opHash = hashOf(op);
        const extra = fullCheck ? generator.hashLabels : opHash === undefined ? [] : [opHash];
        const after = await observe(registry, world, extra, opHash === undefined ? undefined : world.templateHash(opHash), where);
        checkInvariants(where, world, op, call, executed, before, after, everUsed, rootChanged, eventArgs);
        compareWithModel(where, world, model, after);
        if (fullCheck) {
          // Número de hashes usados = cadastros + reemissões bem-sucedidos.
          const usedCount = [...after.used.values()].filter(Boolean).length;
          expect(usedCount, `${where}: hashes usados contra cadastros e reemissões`).to.equal(successfulHashWrites);
        }
        before = after;
        operations += 1;
      }
      expect(await registry.owner(), `sequência ${s}: proprietária`).to.equal(world.addresses.owner);
    }

    // A cadeia executou exatamente a sequência que o gerador produz sem cadeia.
    expect(ethers.id(lines.join("\n")), "impressão digital das operações").to.equal(expected.fingerprint);
    expect(stats).to.deep.equal(expected.stats);
    const seconds = (performance.now() - started) / 1000;
    console.log(
      `      semente ${SEED}; ${SEQUENCES} sequências x ${STEPS} operações = ${operations} operações em ${seconds.toFixed(1)} s` +
        `\n      impressão digital das operações: ${expected.fingerprint}\n${formatStats(stats)}`,
    );
    if (SEED === DEFAULT_SEED && SEQUENCES * STEPS >= DEFAULT_SEQUENCES * DEFAULT_STEPS) {
      const missing = REQUIRED_LABELS.filter((label) => (stats.get(label) ?? 0) === 0);
      expect(missing, "resultados nunca exercitados").to.deep.equal([]);
    }
  });
});
