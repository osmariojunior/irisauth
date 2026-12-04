// Testes de armazenamento e de limites do IrisRegistry.
//
// O registro por usuário tem de caber em exatamente dois slots (um terceiro levaria o
// cadastro para além da meta de 100.000 de gás): o hash em um e, no outro, titular
// (160 bits), estado (8), versão (24) e os dois carimbos de tempo (32 + 32), somando 256.
// Os limites que esse empacotamento impõe são conferidos aqui: versão até 16.777.215
// (a reemissão seguinte reverte com Panic(0x11)) e carimbos de tempo até 2106.
// Executar com: npm test   (rede simulada em processo, automine).
import { expect } from "chai";
import type { Contract, Signer } from "ethers";
import { network } from "hardhat";

const { ethers, networkHelpers } = await network.create();

/** Estados do enum Status do contrato. */
const Status = { None: 0n, Active: 1n, Revoked: 2n } as const;

/** Posições das variáveis de estado (`owner` é immutable e não ocupa slot). */
const SLOT_IS_OPERATOR = 0n;
const SLOT_TEMPLATE_HASH_USED = 1n;
const SLOT_RECORDS = 2n;

const MAX_VERSION = 0xffffffn; // 16.777.215
const MAX_TIMESTAMP = 0xffffffffn; // 7 de fevereiro de 2106
const GAS_TARGET_REGISTER = 100_000n;

const NO_HOLDER = ethers.ZeroAddress;
const uid = (label: string): string => ethers.id(`usuario:${label}`);
const tpl = (label: string): string => ethers.id(`template:${label}`);

function asSigner(contract: Contract, signer: Signer): Contract {
  return contract.connect(signer) as Contract;
}

async function deployFixture() {
  const [owner, operator, stranger, holder] = await ethers.getSigners();
  const registry = await ethers.deployContract("IrisRegistry", [], owner);
  await registry.waitForDeployment();
  await (await asSigner(registry, owner).setOperator(operator.address, true)).wait();
  return { registry, address: await registry.getAddress(), owner, operator, stranger, holder };
}

/** Slot de `mapa[chave]` para um mapeamento declarado na posição `position`. */
function mappingSlot(keyType: "bytes32" | "address", key: string, position: bigint): bigint {
  return BigInt(ethers.keccak256(ethers.AbiCoder.defaultAbiCoder().encode([keyType, "uint256"], [key, position])));
}

async function readSlot(address: string, slot: bigint): Promise<bigint> {
  return BigInt(await ethers.provider.getStorage(address, slot));
}

interface Packed {
  holder: string;
  status: bigint;
  version: bigint;
  registeredAt: bigint;
  updatedAt: bigint;
}

/** Decodifica o segundo slot do registro (campos empacotados a partir do bit menos significativo). */
function unpack(word: bigint): Packed {
  return {
    holder: ethers.getAddress(ethers.toBeHex(word & ((1n << 160n) - 1n), 20)),
    status: (word >> 160n) & 0xffn,
    version: (word >> 168n) & 0xffffffn,
    registeredAt: (word >> 192n) & 0xffffffffn,
    updatedAt: (word >> 224n) & 0xffffffffn,
  };
}

function pack(fields: Packed): bigint {
  return (
    BigInt(fields.holder) |
    (fields.status << 160n) |
    (fields.version << 168n) |
    (fields.registeredAt << 192n) |
    (fields.updatedAt << 224n)
  );
}

async function gasUsed(tx: Promise<{ wait: () => Promise<{ gasUsed: bigint } | null> }>): Promise<bigint> {
  const receipt = await (await tx).wait();
  if (receipt === null) {
    throw new Error("recibo indisponível");
  }
  return receipt.gasUsed;
}

describe("IrisRegistry: armazenamento e limites", function () {
  describe("leiaute do registro", function () {
    it("ocupa exatamente dois slots, com titular, estado, versão e carimbos no segundo", async function () {
      const { registry, address, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const base = mappingSlot("bytes32", uid("a"), SLOT_RECORDS);
      for (const offset of [0n, 1n, 2n, 3n]) {
        expect(await readSlot(address, base + offset)).to.equal(0n);
      }

      const ts = (await networkHelpers.time.latest()) + 100;
      await networkHelpers.time.setNextBlockTimestamp(ts);
      await (await asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();

      expect(await readSlot(address, base)).to.equal(BigInt(tpl("a1")));
      const packed = await readSlot(address, base + 1n);
      expect(unpack(packed)).to.deep.equal({
        holder: holder.address,
        status: Status.Active,
        version: 1n,
        registeredAt: BigInt(ts),
        updatedAt: BigInt(ts),
      });
      // O segundo slot é preenchido por inteiro e nada transborda para o terceiro.
      expect(pack(unpack(packed))).to.equal(packed);
      expect(await readSlot(address, base + 2n)).to.equal(0n);
      expect(await readSlot(address, base + 3n)).to.equal(0n);
      // O cadastro cria três slots novos: os dois do registro e o do hash usado.
      expect(await readSlot(address, mappingSlot("bytes32", tpl("a1"), SLOT_TEMPLATE_HASH_USED))).to.equal(1n);
      expect(await readSlot(address, mappingSlot("address", operator.address, SLOT_IS_OPERATOR))).to.equal(1n);
      expect(await readSlot(address, mappingSlot("address", holder.address, SLOT_IS_OPERATOR))).to.equal(0n);
    });

    it("registro sem titular deixa os 160 bits do titular zerados", async function () {
      const { registry, address, operator } = await networkHelpers.loadFixture(deployFixture);
      await (await asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      const base = mappingSlot("bytes32", uid("a"), SLOT_RECORDS);
      const packed = await readSlot(address, base + 1n);
      expect(packed & ((1n << 160n) - 1n)).to.equal(0n);
      expect(unpack(packed).status).to.equal(Status.Active);
      expect(unpack(packed).version).to.equal(1n);
      expect(await readSlot(address, base + 2n)).to.equal(0n);
    });

    it("revogação e reemissão só alteram os campos previstos do segundo slot", async function () {
      const { registry, address, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      const base = mappingSlot("bytes32", uid("a"), SLOT_RECORDS);
      const t0 = (await networkHelpers.time.latest()) + 100;
      await networkHelpers.time.setNextBlockTimestamp(t0);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();

      await networkHelpers.time.setNextBlockTimestamp(t0 + 50);
      await (await asSigner(registry, holder).revokeTemplate(uid("a"))).wait();
      expect(unpack(await readSlot(address, base + 1n))).to.deep.equal({
        holder: holder.address,
        status: Status.Revoked,
        version: 1n,
        registeredAt: BigInt(t0),
        updatedAt: BigInt(t0 + 50),
      });
      expect(await readSlot(address, base)).to.equal(BigInt(tpl("a1")));

      await networkHelpers.time.setNextBlockTimestamp(t0 + 90);
      await (await asOperator.reissueTemplate(uid("a"), tpl("a2"))).wait();
      expect(unpack(await readSlot(address, base + 1n))).to.deep.equal({
        holder: holder.address,
        status: Status.Active,
        version: 2n,
        registeredAt: BigInt(t0),
        updatedAt: BigInt(t0 + 90),
      });
      expect(await readSlot(address, base)).to.equal(BigInt(tpl("a2")));
      expect(await readSlot(address, base + 2n)).to.equal(0n);
    });
  });

  describe("limite da versão (uint24)", function () {
    it("chega a 16.777.215 e a reemissão seguinte reverte com Panic(0x11)", async function () {
      const { registry, address, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      const slot = mappingSlot("bytes32", uid("a"), SLOT_RECORDS) + 1n;
      const before = unpack(await readSlot(address, slot));

      // Penúltima versão gravada direto no armazenamento (16 milhões de reemissões não cabem no teste).
      await networkHelpers.setStorageAt(address, slot, pack({ ...before, version: MAX_VERSION - 1n }));
      expect((await registry.getRecord(uid("a"))).version).to.equal(MAX_VERSION - 1n);
      await expect(asOperator.reissueTemplate(uid("a"), tpl("a2")))
        .to.emit(registry, "Reissued")
        .withArgs(uid("a"), tpl("a1"), tpl("a2"), MAX_VERSION, operator.address, (ts: bigint) => ts > 0n);
      const atMax = await registry.getRecord(uid("a"));
      expect(atMax.version).to.equal(MAX_VERSION);
      expect(atMax.holder).to.equal(holder.address);
      expect(atMax.status).to.equal(Status.Active);

      // Na versão máxima o incremento estoura o uint24: aritmética verificada, sem truncar.
      await expect(asOperator.reissueTemplate(uid("a"), tpl("a3"))).to.be.revertedWithPanic(0x11);
      const after = await registry.getRecord(uid("a"));
      expect(after.toArray()).to.deep.equal(atMax.toArray());
      expect(await registry.templateHashUsed(tpl("a3"))).to.equal(false);

      // O registro continua utilizável: verificação e revogação não mexem na versão.
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a2"), true)).to.equal(true);
      await (await asSigner(registry, holder).revokeTemplate(uid("a"))).wait();
      await expect(asOperator.reissueTemplate(uid("a"), tpl("a3"))).to.be.revertedWithPanic(0x11);
      expect((await registry.getRecord(uid("a"))).version).to.equal(MAX_VERSION);
    });

    it("grava a versão máxima direto no armazenamento e reverte na reemissão", async function () {
      const { registry, address, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("b"), tpl("b1"), NO_HOLDER)).wait();
      const slot = mappingSlot("bytes32", uid("b"), SLOT_RECORDS) + 1n;
      const before = unpack(await readSlot(address, slot));
      await networkHelpers.setStorageAt(address, slot, pack({ ...before, version: MAX_VERSION }));
      expect((await registry.getRecord(uid("b"))).version).to.equal(16_777_215n);
      await expect(asOperator.reissueTemplate(uid("b"), tpl("b2"))).to.be.revertedWithPanic(0x11);
    });
  });

  describe("limite dos carimbos de tempo (uint32)", function () {
    it("guarda sem perda o último segundo representável (ano de 2106)", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      await networkHelpers.time.setNextBlockTimestamp(MAX_TIMESTAMP);
      await expect(asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), holder.address))
        .to.emit(registry, "Registered")
        .withArgs(uid("a"), tpl("a1"), 1, operator.address, MAX_TIMESTAMP, holder.address);
      const record = await registry.getRecord(uid("a"));
      expect(record.registeredAt).to.equal(MAX_TIMESTAMP);
      expect(record.updatedAt).to.equal(MAX_TIMESTAMP);
    });
  });

  describe("gás", function () {
    it("registerTemplate com titular fica dentro da meta de 100.000", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      const withHolder = await gasUsed(asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address));
      const withoutHolder = await gasUsed(asOperator.registerTemplate(uid("b"), tpl("b1"), NO_HOLDER));
      expect(withHolder <= GAS_TARGET_REGISTER, `com titular: ${withHolder}`).to.equal(true);
      expect(withoutHolder <= GAS_TARGET_REGISTER, `sem titular: ${withoutHolder}`).to.equal(true);
      // O titular custa só calldata e dados do evento: o slot já seria escrito de qualquer modo.
      expect(withHolder - withoutHolder < 1_000n, `diferença: ${withHolder - withoutHolder}`).to.equal(true);
    });

    it("a revogação pelo titular é mais barata que pela operadora", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      await (await asOperator.registerTemplate(uid("b"), tpl("b1"), holder.address)).wait();
      const byHolder = await gasUsed(asSigner(registry, holder).revokeTemplate(uid("a")));
      const byOperator = await gasUsed(asOperator.revokeTemplate(uid("b")));
      // O titular dispensa a leitura fria do mapa de operadoras.
      expect(byHolder < byOperator, `titular ${byHolder}, operadora ${byOperator}`).to.equal(true);
    });
  });
});
