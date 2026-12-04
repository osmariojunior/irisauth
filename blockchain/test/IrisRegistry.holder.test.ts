// Testes do titular do registro no IrisRegistry ("o titular também revoga").
//
// O titular é uma conta opcional, gravada em registerTemplate e imutável depois. O único
// poder que ela tem é revogar o PRÓPRIO registro: não cadastra, não reemite, não registra
// verificação e não revoga registro alheio. Registro sem titular (endereço zero) só é
// revogado pela proprietária ou por uma operadora.
// Executar com: npm test   (rede simulada em processo, automine).
import { expect } from "chai";
import type { Contract, Signer } from "ethers";
import { network } from "hardhat";

const { ethers, networkHelpers } = await network.create();

/** Estados do enum Status do contrato. */
const Status = { None: 0n, Active: 1n, Revoked: 2n } as const;

const NO_HOLDER = ethers.ZeroAddress;
const uid = (label: string): string => ethers.id(`usuario:${label}`);
const tpl = (label: string): string => ethers.id(`template:${label}`);

/** Mesma instância do contrato, assinando como `signer`. */
function asSigner(contract: Contract, signer: Signer): Contract {
  return contract.connect(signer) as Contract;
}

async function deployFixture() {
  const [owner, operator, otherOperator, stranger, holder, otherHolder] = await ethers.getSigners();
  const registry = await ethers.deployContract("IrisRegistry", [], owner);
  await registry.waitForDeployment();
  await (await asSigner(registry, owner).setOperator(operator.address, true)).wait();
  await (await asSigner(registry, owner).setOperator(otherOperator.address, true)).wait();
  return { registry, owner, operator, otherOperator, stranger, holder, otherHolder };
}

/** Fixa o timestamp do próximo bloco e o devolve, para conferir os eventos com exatidão. */
async function nextTimestamp(): Promise<number> {
  const ts = (await networkHelpers.time.latest()) + 100;
  await networkHelpers.time.setNextBlockTimestamp(ts);
  return ts;
}

describe("IrisRegistry: titular do registro", function () {
  describe("registro com titular", function () {
    it("grava o titular e o expõe em Registered e em getRecord", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const ts = await nextTimestamp();
      await expect(asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), holder.address))
        .to.emit(registry, "Registered")
        .withArgs(uid("a"), tpl("a1"), 1, operator.address, ts, holder.address);

      const record = await registry.getRecord(uid("a"));
      expect(record.holder).to.equal(holder.address);
      expect(record.templateHash).to.equal(tpl("a1"));
      expect(record.status).to.equal(Status.Active);
      expect(record.version).to.equal(1n);
      expect(record.registeredAt).to.equal(BigInt(ts));
      expect(record.updatedAt).to.equal(BigInt(ts));
      // O titular é o último campo de getRecord e o último de Registered (não indexado).
      expect(record.toArray()[5]).to.equal(holder.address);
      const fragment = registry.interface.getEvent("Registered");
      if (fragment === null) {
        throw new Error("evento Registered ausente");
      }
      const last = fragment.inputs[fragment.inputs.length - 1];
      expect([last.name, last.type, last.indexed]).to.deep.equal(["holder", "address", false]);
    });

    it("não dá ao titular nenhuma autorização de operadora", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      await (await asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      expect(await registry.isAuthorized(holder.address)).to.equal(false);
      expect(await registry.isOperator(holder.address)).to.equal(false);
    });

    it("aceita a mesma conta como titular de vários usuários", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      await (await asOperator.registerTemplate(uid("b"), tpl("b1"), holder.address)).wait();
      await (await asSigner(registry, holder).revokeTemplate(uid("a"))).wait();
      expect(await registry.isActive(uid("a"))).to.equal(false);
      expect(await registry.isActive(uid("b"))).to.equal(true);
      await (await asSigner(registry, holder).revokeTemplate(uid("b"))).wait();
      expect(await registry.isActive(uid("b"))).to.equal(false);
    });
  });

  describe("revogação pelo titular", function () {
    it("o titular revoga o próprio registro: byHolder = true e operator = titular", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const tsRegister = await nextTimestamp();
      await (await asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      const tsRevoke = await nextTimestamp();
      await expect(asSigner(registry, holder).revokeTemplate(uid("a")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("a"), tpl("a1"), 1, holder.address, tsRevoke, true);

      const record = await registry.getRecord(uid("a"));
      expect(record.status).to.equal(Status.Revoked);
      expect(record.templateHash).to.equal(tpl("a1"));
      expect(record.version).to.equal(1n);
      expect(record.registeredAt).to.equal(BigInt(tsRegister));
      expect(record.updatedAt).to.equal(BigInt(tsRevoke));
      expect(record.holder).to.equal(holder.address);
      // A revogação pelo titular vale como qualquer outra: a cadeia passa a rejeitar o template.
      expect(await asSigner(registry, operator).logVerification.staticCall(uid("a"), tpl("a1"), true)).to.equal(false);
    });

    it("a operadora e a proprietária revogam registro com titular: byHolder = false", async function () {
      const { registry, owner, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      await (await asOperator.registerTemplate(uid("b"), tpl("b1"), holder.address)).wait();
      let ts = await nextTimestamp();
      await expect(asOperator.revokeTemplate(uid("a")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("a"), tpl("a1"), 1, operator.address, ts, false);
      ts = await nextTimestamp();
      await expect(asSigner(registry, owner).revokeTemplate(uid("b")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("b"), tpl("b1"), 1, owner.address, ts, false);
    });

    it("o titular não revoga registro alheio", async function () {
      const { registry, operator, holder, otherHolder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      await (await asOperator.registerTemplate(uid("b"), tpl("b1"), otherHolder.address)).wait();
      await (await asOperator.registerTemplate(uid("c"), tpl("c1"), NO_HOLDER)).wait();
      for (const user of ["b", "c"]) {
        await expect(asSigner(registry, holder).revokeTemplate(uid(user)))
          .to.be.revertedWithCustomError(registry, "NotAuthorized")
          .withArgs(holder.address);
        expect(await registry.isActive(uid(user))).to.equal(true);
      }
      // E continua podendo revogar o seu.
      await (await asSigner(registry, holder).revokeTemplate(uid("a"))).wait();
      expect(await registry.isActive(uid("a"))).to.equal(false);
    });

    it("o titular não cadastra, não reemite e não registra verificação", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      await (await asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      const asHolder = asSigner(registry, holder);
      await expect(asHolder.registerTemplate(uid("b"), tpl("b1"), holder.address))
        .to.be.revertedWithCustomError(registry, "NotAuthorized")
        .withArgs(holder.address);
      await expect(asHolder.reissueTemplate(uid("a"), tpl("a2")))
        .to.be.revertedWithCustomError(registry, "NotAuthorized")
        .withArgs(holder.address);
      await expect(asHolder.logVerification(uid("a"), tpl("a1"), true))
        .to.be.revertedWithCustomError(registry, "NotAuthorized")
        .withArgs(holder.address);
      await expect(asHolder.setOperator(holder.address, true))
        .to.be.revertedWithCustomError(registry, "NotOwner")
        .withArgs(holder.address);
      // Nada mudou.
      const record = await registry.getRecord(uid("a"));
      expect(record.status).to.equal(Status.Active);
      expect(record.version).to.equal(1n);
      expect(await registry.isActive(uid("b"))).to.equal(false);
      expect(await registry.templateHashUsed(tpl("a2"))).to.equal(false);
    });

    it("o titular que revoga duas vezes recebe AlreadyRevoked", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      await (await asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      const asHolder = asSigner(registry, holder);
      await (await asHolder.revokeTemplate(uid("a"))).wait();
      await expect(asHolder.revokeTemplate(uid("a")))
        .to.be.revertedWithCustomError(registry, "AlreadyRevoked")
        .withArgs(uid("a"));
    });

    it("operadora que também é titular revoga com byHolder = true", async function () {
      const { registry, operator, otherOperator } = await networkHelpers.loadFixture(deployFixture);
      await (await asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), otherOperator.address)).wait();
      const ts = await nextTimestamp();
      await expect(asSigner(registry, otherOperator).revokeTemplate(uid("a")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("a"), tpl("a1"), 1, otherOperator.address, ts, true);
      // Desautorizada como operadora, a conta continua titular do registro.
      await (await asSigner(registry, operator).reissueTemplate(uid("a"), tpl("a2"))).wait();
      await (await registry.setOperator(otherOperator.address, false)).wait();
      const ts2 = await nextTimestamp();
      await expect(asSigner(registry, otherOperator).revokeTemplate(uid("a")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("a"), tpl("a2"), 2, otherOperator.address, ts2, true);
    });

    it("proprietária que também é titular revoga com byHolder = true", async function () {
      const { registry, owner, operator } = await networkHelpers.loadFixture(deployFixture);
      await (await asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), owner.address)).wait();
      const ts = await nextTimestamp();
      await expect(asSigner(registry, owner).revokeTemplate(uid("a")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("a"), tpl("a1"), 1, owner.address, ts, true);
    });
  });

  describe("registro sem titular", function () {
    it("só a proprietária e as operadoras revogam", async function () {
      const { registry, owner, operator, stranger, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOperator.registerTemplate(uid("b"), tpl("b1"), NO_HOLDER)).wait();
      expect((await registry.getRecord(uid("a"))).holder).to.equal(NO_HOLDER);
      for (const account of [stranger, holder]) {
        await expect(asSigner(registry, account).revokeTemplate(uid("a")))
          .to.be.revertedWithCustomError(registry, "NotAuthorized")
          .withArgs(account.address);
      }
      let ts = await nextTimestamp();
      await expect(asOperator.revokeTemplate(uid("a")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("a"), tpl("a1"), 1, operator.address, ts, false);
      ts = await nextTimestamp();
      await expect(asSigner(registry, owner).revokeTemplate(uid("b")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("b"), tpl("b1"), 1, owner.address, ts, false);
    });
  });

  describe("usuário inexistente", function () {
    it("devolve NotAuthorized a estranhos e NotRegistered a operadoras e à proprietária", async function () {
      const { registry, owner, operator, stranger, holder } = await networkHelpers.loadFixture(deployFixture);
      // O titular de um usuário inexistente é o endereço zero, que nunca é msg.sender:
      // a autorização é conferida antes do estado e nada sobre o registro é revelado.
      for (const account of [stranger, holder]) {
        await expect(asSigner(registry, account).revokeTemplate(uid("fantasma")))
          .to.be.revertedWithCustomError(registry, "NotAuthorized")
          .withArgs(account.address);
        await expect(asSigner(registry, account).revokeTemplate(ethers.ZeroHash))
          .to.be.revertedWithCustomError(registry, "NotAuthorized")
          .withArgs(account.address);
      }
      for (const account of [operator, owner]) {
        await expect(asSigner(registry, account).revokeTemplate(uid("fantasma")))
          .to.be.revertedWithCustomError(registry, "NotRegistered")
          .withArgs(uid("fantasma"));
      }
    });
  });

  describe("titular e reemissão", function () {
    it("preserva o titular na reemissão a partir de Active e de Revoked", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      const tsRegister = await nextTimestamp();
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();

      // A partir de Active.
      await (await asOperator.reissueTemplate(uid("a"), tpl("a2"))).wait();
      let record = await registry.getRecord(uid("a"));
      expect(record.holder).to.equal(holder.address);
      expect(record.version).to.equal(2n);
      expect(record.status).to.equal(Status.Active);
      expect(record.registeredAt).to.equal(BigInt(tsRegister));

      // A partir de Revoked (revogado pela operadora).
      await (await asOperator.revokeTemplate(uid("a"))).wait();
      const tsReissue = await nextTimestamp();
      await (await asOperator.reissueTemplate(uid("a"), tpl("a3"))).wait();
      record = await registry.getRecord(uid("a"));
      expect(record.holder).to.equal(holder.address);
      expect(record.version).to.equal(3n);
      expect(record.status).to.equal(Status.Active);
      expect(record.templateHash).to.equal(tpl("a3"));
      expect(record.registeredAt).to.equal(BigInt(tsRegister));
      expect(record.updatedAt).to.equal(BigInt(tsReissue));
    });

    it("titular revoga, operadora reemite, titular revoga de novo", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      const asHolder = asSigner(registry, holder);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();

      let ts = await nextTimestamp();
      await expect(asHolder.revokeTemplate(uid("a")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("a"), tpl("a1"), 1, holder.address, ts, true);
      ts = await nextTimestamp();
      await expect(asOperator.reissueTemplate(uid("a"), tpl("a2")))
        .to.emit(registry, "Reissued")
        .withArgs(uid("a"), tpl("a1"), tpl("a2"), 2, operator.address, ts);
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a2"), true)).to.equal(true);
      ts = await nextTimestamp();
      await expect(asHolder.revokeTemplate(uid("a")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("a"), tpl("a2"), 2, holder.address, ts, true);

      const record = await registry.getRecord(uid("a"));
      expect(record.status).to.equal(Status.Revoked);
      expect(record.version).to.equal(2n);
      expect(record.holder).to.equal(holder.address);
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a2"), true)).to.equal(false);
    });

    it("um novo registro do mesmo usuário não troca o titular", async function () {
      const { registry, operator, holder, otherHolder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      await expect(asOperator.registerTemplate(uid("a"), tpl("a2"), otherHolder.address))
        .to.be.revertedWithCustomError(registry, "AlreadyRegistered")
        .withArgs(uid("a"));
      expect((await registry.getRecord(uid("a"))).holder).to.equal(holder.address);
      await expect(asSigner(registry, otherHolder).revokeTemplate(uid("a")))
        .to.be.revertedWithCustomError(registry, "NotAuthorized")
        .withArgs(otherHolder.address);
    });
  });

  describe("trilha de auditoria", function () {
    it("distingue quem revogou pelo campo byHolder", async function () {
      const { registry, operator, holder } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), holder.address)).wait();
      await (await asSigner(registry, holder).revokeTemplate(uid("a"))).wait();
      await (await asOperator.reissueTemplate(uid("a"), tpl("a2"))).wait();
      await (await asOperator.revokeTemplate(uid("a"))).wait();

      const logs = await ethers.provider.getLogs({
        address: await registry.getAddress(),
        fromBlock: 0,
        toBlock: "latest",
        topics: [null, uid("a")],
      });
      const trail = logs.map((log) => {
        const parsed = registry.interface.parseLog(log);
        if (parsed === null) {
          throw new Error("evento desconhecido na trilha");
        }
        return parsed.name === "Revoked" ? `${parsed.name}:${parsed.args.byHolder}` : parsed.name;
      });
      expect(trail).to.deep.equal(["Registered", "Revoked:true", "Reissued", "Revoked:false"]);

      const fragment = registry.interface.getEvent("Revoked");
      if (fragment === null) {
        throw new Error("evento Revoked ausente");
      }
      const last = fragment.inputs[fragment.inputs.length - 1];
      expect([last.name, last.type, last.indexed]).to.deep.equal(["byHolder", "bool", false]);
    });
  });
});
