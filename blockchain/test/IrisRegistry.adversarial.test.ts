// Testes adversariais do IrisRegistry que faltavam nos outros arquivos (achado BC-5 da
// revisão de 19/11/2026): corrida entre duas operadoras no mesmo bloco e rajada de
// logVerification para um pseudônimo nunca registrado. Cada caso imprime o gás de cada
// lado (linhas "gás:"), lido do recibo (inclui os 21.000 intrínsecos e o calldata).
//
// O que já estava coberto e não se repete aqui: operadora desautorizada, segundo registro
// do mesmo pseudônimo, hash já usado por outro usuário e tentativa contra usuário
// desconhecido (IrisRegistry.test.ts), e o laço "titular revoga, operadora reemite"
// (IrisRegistry.holder.test.ts).
//
// Nos casos de mesmo bloco a mineração automática é desligada (evm_setAutomine) só dentro
// do teste e religada no fim. Na rede em processo a ordem dentro do bloco segue a gorjeta
// (taxa de prioridade): a operadora que envia depois e paga mais entra antes. Isso reproduz
// uma operadora que se adianta à outra; não diz como uma rede pública ordena as transações.
// Toda transação leva limite de gás fixo, para não depender da estimativa feita sobre o
// estado pendente. Executar com: npm test   (rede simulada em processo).
import { expect } from "chai";
import type { Contract, Signer, TransactionReceipt, TransactionResponse } from "ethers";
import { network } from "hardhat";

const { ethers, networkHelpers } = await network.create();

/** Estados do enum Status do contrato. */
const Status = { None: 0n, Active: 1n, Revoked: 2n } as const;

const NO_HOLDER = ethers.ZeroAddress;
const uid = (label: string): string => ethers.id(`adversarial:usuario:${label}`);
const tpl = (label: string): string => ethers.id(`adversarial:template:${label}`);

const TX_GAS_LIMIT = 300_000n;
const MAX_FEE = ethers.parseUnits("20", "gwei");
/** Gorjeta da transação "vítima" e da que se adianta a ela. */
const LOW_TIP = ethers.parseUnits("1", "gwei");
const HIGH_TIP = ethers.parseUnits("2", "gwei");
const BURST = 100;

function asSigner(contract: Contract, signer: Signer): Contract {
  return contract.connect(signer) as Contract;
}

async function deployFixture() {
  const [owner, operatorA, operatorB, holder, stranger] = await ethers.getSigners();
  const registry = await ethers.deployContract("IrisRegistry", [], owner);
  await registry.waitForDeployment();
  for (const operator of [operatorA, operatorB]) {
    await (await asSigner(registry, owner).setOperator(operator.address, true)).wait();
  }
  return { registry, address: await registry.getAddress(), owner, operatorA, operatorB, holder, stranger };
}

function overrides(tip: bigint) {
  return { gasLimit: TX_GAS_LIMIT, maxFeePerGas: MAX_FEE, maxPriorityFeePerGas: tip };
}

/** Executa `send` com a mineração automática desligada e minera um único bloco no fim. */
async function inOneBlock(send: () => Promise<TransactionResponse[]>): Promise<TransactionReceipt[]> {
  await ethers.provider.send("evm_setAutomine", [false]);
  let sent: TransactionResponse[];
  try {
    sent = await send();
    await networkHelpers.mine();
  } finally {
    await ethers.provider.send("evm_setAutomine", [true]);
  }
  const receipts: TransactionReceipt[] = [];
  for (const tx of sent) {
    const receipt = await ethers.provider.getTransactionReceipt(tx.hash);
    if (receipt === null) {
      throw new Error(`transação não minerada: ${tx.hash}`);
    }
    receipts.push(receipt);
  }
  return receipts;
}

/** Nome e argumentos do erro customizado de uma transação revertida, pelo rastreio. */
async function revertReason(registry: Contract, txHash: string): Promise<[string, unknown[]]> {
  const trace = await ethers.provider.send("debug_traceTransaction", [
    txHash,
    { disableMemory: true, disableStorage: true, disableStack: true },
  ]);
  expect(trace.failed, `a transação ${txHash} não reverteu`).to.equal(true);
  const raw = String(trace.returnValue);
  const parsed = registry.interface.parseError(raw.startsWith("0x") ? raw : `0x${raw}`);
  if (parsed === null) {
    throw new Error(`reversão sem erro conhecido: ${raw}`);
  }
  return [parsed.name, parsed.args.toArray()];
}

async function storageRoot(address: string): Promise<string> {
  return (await ethers.provider.send("eth_getProof", [address, [], "latest"])).storageHash as string;
}

function logGas(line: string): void {
  console.log(`      gás: ${line}`);
}

describe("IrisRegistry: casos adversariais", function () {
  describe("duas operadoras no mesmo bloco", function () {
    it("mesmo userId e mesmo hash: a que paga mais gorjeta registra e a outra reverte com AlreadyRegistered", async function () {
      const { registry, operatorA, operatorB } = await networkHelpers.loadFixture(deployFixture);
      // A envia primeiro; B envia o mesmo cadastro com gorjeta maior.
      const [rA, rB] = await inOneBlock(async () => [
        await asSigner(registry, operatorA).registerTemplate(uid("a"), tpl("a1"), NO_HOLDER, overrides(LOW_TIP)),
        await asSigner(registry, operatorB).registerTemplate(uid("a"), tpl("a1"), NO_HOLDER, overrides(HIGH_TIP)),
      ]);

      expect(rA.blockNumber).to.equal(rB.blockNumber);
      expect([rB.index, rB.status]).to.deep.equal([0, 1]);
      expect([rA.index, rA.status]).to.deep.equal([1, 0]);
      // O contrato confere o pseudônimo antes do hash (IrisRegistry.sol:194-195): o erro é AlreadyRegistered.
      expect(await revertReason(registry, rA.hash)).to.deep.equal(["AlreadyRegistered", [uid("a")]]);
      expect(rA.logs.length).to.equal(0);

      const registered = registry.interface.parseLog(rB.logs[0]);
      expect(registered?.name).to.equal("Registered");
      expect(registered?.args.operator).to.equal(operatorB.address);
      const record = await registry.getRecord(uid("a"));
      expect([record.templateHash, record.status, record.version]).to.deep.equal([tpl("a1"), Status.Active, 1n]);
      expect(await registry.templateHashUsed(tpl("a1"))).to.equal(true);

      logGas(`cadastro que entrou primeiro (operadora B) = ${rB.gasUsed}; cadastro que reverteu (operadora A) = ${rA.gasUsed}`);
      expect(rA.gasUsed < rB.gasUsed).to.equal(true);
    });

    it("mesmo hash com outro userId: a operadora que se adianta gasta o hash e o cadastro original reverte com TemplateHashAlreadyUsed", async function () {
      const { registry, operatorA, operatorB } = await networkHelpers.loadFixture(deployFixture);
      const [rVictim, rAttacker] = await inOneBlock(async () => [
        await asSigner(registry, operatorA).registerTemplate(uid("vitima"), tpl("h"), NO_HOLDER, overrides(LOW_TIP)),
        await asSigner(registry, operatorB).registerTemplate(uid("ocupante"), tpl("h"), NO_HOLDER, overrides(HIGH_TIP)),
      ]);

      expect([rAttacker.index, rAttacker.status]).to.deep.equal([0, 1]);
      expect([rVictim.index, rVictim.status]).to.deep.equal([1, 0]);
      expect(await revertReason(registry, rVictim.hash)).to.deep.equal(["TemplateHashAlreadyUsed", [tpl("h")]]);
      // O hash fica queimado para sempre: é o vigente do outro pseudônimo.
      expect(await registry.isCurrentTemplate(uid("ocupante"), tpl("h"))).to.equal(true);
      expect((await registry.getRecord(uid("vitima"))).status).to.equal(Status.None);

      // A vítima só se recupera com outro hash, calculado fora da cadeia.
      const retry = await (
        await asSigner(registry, operatorA).registerTemplate(uid("vitima"), tpl("h-novo"), NO_HOLDER, overrides(LOW_TIP))
      ).wait();
      expect(retry?.status).to.equal(1);
      expect(await registry.isCurrentTemplate(uid("vitima"), tpl("h-novo"))).to.equal(true);

      logGas(
        `cadastro que gastou o hash (operadora B) = ${rAttacker.gasUsed}; cadastro que reverteu (operadora A) = ${rVictim.gasUsed}; ` +
          `novo cadastro da vítima com outro hash = ${retry?.gasUsed}`,
      );
    });

    it("revogação e verificação no mesmo bloco: a ordem dentro do bloco decide accepted", async function () {
      const { registry, operatorA, holder } = await networkHelpers.loadFixture(deployFixture);
      const asA = asSigner(registry, operatorA);
      await (await asA.registerTemplate(uid("x"), tpl("x1"), holder.address)).wait();
      await (await asA.registerTemplate(uid("y"), tpl("y1"), holder.address)).wait();

      // x: a revogação pelo titular paga mais e entra antes da verificação.
      const [vX, rX] = await inOneBlock(async () => [
        await asA.logVerification(uid("x"), tpl("x1"), true, overrides(LOW_TIP)),
        await asSigner(registry, holder).revokeTemplate(uid("x"), overrides(HIGH_TIP)),
      ]);
      // y: a verificação paga mais e entra antes da revogação.
      const [vY, rY] = await inOneBlock(async () => [
        await asA.logVerification(uid("y"), tpl("y1"), true, overrides(HIGH_TIP)),
        await asSigner(registry, holder).revokeTemplate(uid("y"), overrides(LOW_TIP)),
      ]);

      for (const receipt of [vX, rX, vY, rY]) {
        expect(receipt.status).to.equal(1);
      }
      expect([rX.index, vX.index]).to.deep.equal([0, 1]);
      expect([vY.index, rY.index]).to.deep.equal([0, 1]);
      const eventX = registry.interface.parseLog(vX.logs[0]);
      const eventY = registry.interface.parseLog(vY.logs[0]);
      expect([eventX?.args.accepted, eventX?.args.status]).to.deep.equal([false, Status.Revoked]);
      expect([eventY?.args.accepted, eventY?.args.status]).to.deep.equal([true, Status.Active]);
      // No fim do bloco os dois registros estão revogados; só a ordem mudou a decisão.
      expect(await registry.isActive(uid("x"))).to.equal(false);
      expect(await registry.isActive(uid("y"))).to.equal(false);

      logGas(
        `verificação depois da revogação no mesmo bloco = ${vX.gasUsed}; antes da revogação = ${vY.gasUsed}; ` +
          `revogação pelo titular = ${rX.gasUsed} e ${rY.gasUsed}`,
      );
    });
  });

  describe("rajada de logVerification para pseudônimo nunca registrado", function () {
    it(`${BURST} chamadas num só bloco: gás igual em todas, evento com accepted = false e nenhum slot gravado`, async function () {
      const { registry, address, operatorA } = await networkHelpers.loadFixture(deployFixture);
      const ghost = uid("fantasma");
      const asA = asSigner(registry, operatorA);

      // Custo do cadastro posterior SEM a rajada, num instantâneo descartado depois.
      const snapshot = await ethers.provider.send("evm_snapshot", []);
      const baseline = await (await asA.registerTemplate(ghost, tpl("g1"), NO_HOLDER, overrides(LOW_TIP))).wait();
      await ethers.provider.send("evm_revert", [snapshot]);

      const rootBefore = await storageRoot(address);
      const receipts = await inOneBlock(async () => {
        const sent: TransactionResponse[] = [];
        for (let i = 0; i < BURST; i++) {
          sent.push(await asA.logVerification(ghost, tpl(`tentativa:${i % 2}`), i % 3 !== 0, overrides(LOW_TIP)));
        }
        return sent;
      });
      const rootAfter = await storageRoot(address);

      expect(new Set(receipts.map((r) => r.blockNumber)).size, "todas no mesmo bloco").to.equal(1);
      expect(receipts.every((r) => r.status === 1)).to.equal(true);
      for (const receipt of receipts) {
        expect(receipt.logs.length).to.equal(1);
        const event = registry.interface.parseLog(receipt.logs[0]);
        expect([event?.name, event?.args.accepted, event?.args.status, event?.args.version]).to.deep.equal([
          "VerificationLogged",
          false,
          Status.None,
          0n,
        ]);
      }
      // Nenhum slot do contrato muda e o pseudônimo continua sem registro.
      expect(rootAfter).to.equal(rootBefore);
      const record = await registry.getRecord(ghost);
      expect([record.status, record.version, record.templateHash]).to.deep.equal([Status.None, 0n, ethers.ZeroHash]);
      expect(await registry.templateHashUsed(tpl("tentativa:0"))).to.equal(false);

      // Gás por chamada: igual entre chamadas com os mesmos argumentos, qualquer que seja o número de chamadas anteriores.
      const byShape = new Map<string, bigint[]>();
      receipts.forEach((r, i) => {
        const key = `${i % 2}:${i % 3 !== 0}`;
        byShape.set(key, [...(byShape.get(key) ?? []), r.gasUsed]);
      });
      for (const [key, values] of byShape) {
        expect(new Set(values).size, `gás variou entre chamadas iguais (${key})`).to.equal(1);
      }
      const gas = receipts.map((r) => r.gasUsed);
      const total = gas.reduce((sum, g) => sum + g, 0n);
      const min = gas.reduce((a, b) => (a < b ? a : b));
      const max = gas.reduce((a, b) => (a > b ? a : b));

      // O cadastro posterior do mesmo pseudônimo custa o mesmo que sem a rajada.
      const after = await (await asA.registerTemplate(ghost, tpl("g1"), NO_HOLDER, overrides(LOW_TIP))).wait();
      expect(after?.gasUsed).to.equal(baseline?.gasUsed);

      const shapes = [...byShape.entries()]
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([key, values]) => {
          const [hash, matched] = key.split(":");
          return `hash ${hash}, matched = ${matched}: ${values[0]} (${values.length} chamadas)`;
        })
        .join("; ");
      logGas(
        `logVerification para pseudônimo nunca registrado: mín. ${min}, máx. ${max} por chamada; ${BURST} chamadas = ${total} ` +
          `(pagos pela operadora que envia). Por formato: ${shapes}`,
      );
      logGas(`cadastro posterior do mesmo pseudônimo: ${after?.gasUsed} com a rajada antes, ${baseline?.gasUsed} sem a rajada`);
    });
  });
});
