// Testes do contrato IrisRegistry: máquina de estados completa, controle de acesso,
// eventos, regra de nunca reutilizar um hash e casos de borda.
// Todos os registros deste arquivo são feitos sem titular (endereço zero); o titular
// é exercitado em IrisRegistry.holder.test.ts e o armazenamento em IrisRegistry.layout.test.ts.
// Executar com: npm test   (rede simulada em processo, automine).
import { expect } from "chai";
import type { Contract, Signer } from "ethers";
import { network } from "hardhat";

const { ethers, networkHelpers } = await network.create();

/** Estados do enum Status do contrato. */
const Status = { None: 0n, Active: 1n, Revoked: 2n } as const;

const ZERO = ethers.ZeroHash;
/** Terceiro argumento de registerTemplate para um registro sem titular. */
const NO_HOLDER = ethers.ZeroAddress;
const uid = (label: string): string => ethers.id(`usuario:${label}`);
const tpl = (label: string): string => ethers.id(`template:${label}`);

/** Mesma instância do contrato, assinando como `signer` (mantém o tipo dinâmico `Contract`). */
function asSigner(contract: Contract, signer: Signer): Contract {
  return contract.connect(signer) as Contract;
}

async function deployFixture() {
  const [owner, operator, otherOperator, stranger] = await ethers.getSigners();
  const registry = await ethers.deployContract("IrisRegistry", [], owner);
  await registry.waitForDeployment();
  await (await asSigner(registry, owner).setOperator(operator.address, true)).wait();
  return { registry, owner, operator, otherOperator, stranger };
}

/** Fixa o timestamp do próximo bloco e o devolve, para conferir os eventos com exatidão. */
async function nextTimestamp(): Promise<number> {
  const ts = (await networkHelpers.time.latest()) + 100;
  await networkHelpers.time.setNextBlockTimestamp(ts);
  return ts;
}

describe("IrisRegistry", function () {
  describe("implantação e superfície do contrato", function () {
    it("define quem implanta como proprietário e não cria operadores implícitos", async function () {
      const { registry, owner, operator, stranger } = await networkHelpers.loadFixture(deployFixture);
      expect(await registry.owner()).to.equal(owner.address);
      expect(await registry.isAuthorized(owner.address)).to.equal(true);
      expect(await registry.isOperator(owner.address)).to.equal(false);
      expect(await registry.isOperator(operator.address)).to.equal(true);
      expect(await registry.isAuthorized(operator.address)).to.equal(true);
      expect(await registry.isOperator(stranger.address)).to.equal(false);
      expect(await registry.isAuthorized(stranger.address)).to.equal(false);
    });

    it("expõe somente as quatro operações, a gestão de operadores e as consultas", async function () {
      const { registry } = await networkHelpers.loadFixture(deployFixture);
      const mutating: string[] = [];
      const views: string[] = [];
      registry.interface.forEachFunction((fn) => {
        (fn.stateMutability === "view" || fn.stateMutability === "pure" ? views : mutating).push(fn.name);
      });
      expect(mutating.sort()).to.deep.equal(
        ["logVerification", "registerTemplate", "reissueTemplate", "revokeTemplate", "setOperator"].sort(),
      );
      expect(views.sort()).to.deep.equal(
        ["getRecord", "isActive", "isAuthorized", "isCurrentTemplate", "isOperator", "owner", "templateHashUsed"].sort(),
      );
      const events: string[] = [];
      registry.interface.forEachEvent((ev) => events.push(ev.name));
      expect(events.sort()).to.deep.equal(
        ["OperatorSet", "Registered", "Reissued", "Revoked", "VerificationLogged"].sort(),
      );
    });

    it("não aceita ether nem chamadas desconhecidas", async function () {
      const { registry, owner } = await networkHelpers.loadFixture(deployFixture);
      const address = await registry.getAddress();
      await expect(owner.sendTransaction({ to: address, value: 1n })).to.revert(ethers);
      await expect(owner.sendTransaction({ to: address, data: "0xdeadbeef" })).to.revert(ethers);
    });

    it("devolve registro zerado para usuário desconhecido", async function () {
      const { registry } = await networkHelpers.loadFixture(deployFixture);
      const record = await registry.getRecord(uid("ninguem"));
      expect(record.templateHash).to.equal(ZERO);
      expect(record.status).to.equal(Status.None);
      expect(record.version).to.equal(0n);
      expect(record.registeredAt).to.equal(0n);
      expect(record.updatedAt).to.equal(0n);
      expect(record.holder).to.equal(ethers.ZeroAddress);
      expect(await registry.isActive(uid("ninguem"))).to.equal(false);
      expect(await registry.isCurrentTemplate(uid("ninguem"), ZERO)).to.equal(false);
    });
  });

  describe("controle de acesso", function () {
    it("somente o proprietário gerencia operadores", async function () {
      const { registry, operator, otherOperator, stranger } = await networkHelpers.loadFixture(deployFixture);
      await expect(asSigner(registry, stranger).setOperator(stranger.address, true))
        .to.be.revertedWithCustomError(registry, "NotOwner")
        .withArgs(stranger.address);
      // Um operador não consegue autorizar outro operador.
      await expect(asSigner(registry, operator).setOperator(otherOperator.address, true))
        .to.be.revertedWithCustomError(registry, "NotOwner")
        .withArgs(operator.address);
    });

    it("autoriza e desautoriza operadores emitindo OperatorSet", async function () {
      const { registry, owner, otherOperator } = await networkHelpers.loadFixture(deployFixture);
      await expect(asSigner(registry, owner).setOperator(otherOperator.address, true))
        .to.emit(registry, "OperatorSet")
        .withArgs(otherOperator.address, true);
      expect(await registry.isOperator(otherOperator.address)).to.equal(true);
      await (await asSigner(registry, otherOperator).registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();

      await expect(asSigner(registry, owner).setOperator(otherOperator.address, false))
        .to.emit(registry, "OperatorSet")
        .withArgs(otherOperator.address, false);
      expect(await registry.isOperator(otherOperator.address)).to.equal(false);
      await expect(asSigner(registry, otherOperator).logVerification(uid("a"), tpl("a1"), true))
        .to.be.revertedWithCustomError(registry, "NotAuthorized")
        .withArgs(otherOperator.address);
    });

    it("rejeita o endereço zero como operador", async function () {
      const { registry, owner } = await networkHelpers.loadFixture(deployFixture);
      await expect(asSigner(registry, owner).setOperator(ethers.ZeroAddress, true)).to.be.revertedWithCustomError(
        registry,
        "ZeroAddress",
      );
    });

    it("bloqueia as quatro operações para contas não autorizadas", async function () {
      const { registry, operator, stranger } = await networkHelpers.loadFixture(deployFixture);
      await (await asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      const asStranger = asSigner(registry, stranger);
      await expect(asStranger.registerTemplate(uid("b"), tpl("b1"), NO_HOLDER))
        .to.be.revertedWithCustomError(registry, "NotAuthorized")
        .withArgs(stranger.address);
      await expect(asStranger.logVerification(uid("a"), tpl("a1"), true))
        .to.be.revertedWithCustomError(registry, "NotAuthorized")
        .withArgs(stranger.address);
      await expect(asStranger.revokeTemplate(uid("a")))
        .to.be.revertedWithCustomError(registry, "NotAuthorized")
        .withArgs(stranger.address);
      await expect(asStranger.reissueTemplate(uid("a"), tpl("a2")))
        .to.be.revertedWithCustomError(registry, "NotAuthorized")
        .withArgs(stranger.address);
      // Nada mudou.
      expect(await registry.isActive(uid("a"))).to.equal(true);
      expect(await registry.isActive(uid("b"))).to.equal(false);
    });

    it("permite ao proprietário executar as quatro operações", async function () {
      const { registry, owner } = await networkHelpers.loadFixture(deployFixture);
      const asOwner = asSigner(registry, owner);
      await (await asOwner.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOwner.logVerification(uid("a"), tpl("a1"), true)).wait();
      await (await asOwner.revokeTemplate(uid("a"))).wait();
      await (await asOwner.reissueTemplate(uid("a"), tpl("a2"))).wait();
      expect(await registry.isCurrentTemplate(uid("a"), tpl("a2"))).to.equal(true);
    });
  });

  describe("registerTemplate", function () {
    it("registra o primeiro template: estado, versão 1, timestamps e evento", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const ts = await nextTimestamp();
      await expect(asSigner(registry, operator).registerTemplate(uid("a"), tpl("a1"), NO_HOLDER))
        .to.emit(registry, "Registered")
        .withArgs(uid("a"), tpl("a1"), 1, operator.address, ts, NO_HOLDER);

      const record = await registry.getRecord(uid("a"));
      expect(record.templateHash).to.equal(tpl("a1"));
      expect(record.status).to.equal(Status.Active);
      expect(record.version).to.equal(1n);
      expect(record.registeredAt).to.equal(BigInt(ts));
      expect(record.updatedAt).to.equal(BigInt(ts));
      expect(record.holder).to.equal(NO_HOLDER);
      expect(await registry.isActive(uid("a"))).to.equal(true);
      expect(await registry.isCurrentTemplate(uid("a"), tpl("a1"))).to.equal(true);
      expect(await registry.templateHashUsed(tpl("a1"))).to.equal(true);
      expect(await registry.templateHashUsed(tpl("a2"))).to.equal(false);
    });

    it("rejeita identificador ou hash zero", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await expect(asOperator.registerTemplate(ZERO, tpl("a1"), NO_HOLDER)).to.be.revertedWithCustomError(
        registry,
        "ZeroUserId",
      );
      await expect(asOperator.registerTemplate(uid("a"), ZERO, NO_HOLDER)).to.be.revertedWithCustomError(
        registry,
        "ZeroTemplateHash",
      );
      expect(await registry.templateHashUsed(ZERO)).to.equal(false);
    });

    it("rejeita segundo registro do mesmo usuário, ativo ou revogado", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await expect(asOperator.registerTemplate(uid("a"), tpl("a2"), NO_HOLDER))
        .to.be.revertedWithCustomError(registry, "AlreadyRegistered")
        .withArgs(uid("a"));
      await (await asOperator.revokeTemplate(uid("a"))).wait();
      // Registrar de novo não é um atalho para reativar um usuário revogado.
      await expect(asOperator.registerTemplate(uid("a"), tpl("a2"), NO_HOLDER))
        .to.be.revertedWithCustomError(registry, "AlreadyRegistered")
        .withArgs(uid("a"));
      expect(await registry.templateHashUsed(tpl("a2"))).to.equal(false);
    });

    it("rejeita hash já usado por outro usuário", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("compartilhado"), NO_HOLDER)).wait();
      await expect(asOperator.registerTemplate(uid("b"), tpl("compartilhado"), NO_HOLDER))
        .to.be.revertedWithCustomError(registry, "TemplateHashAlreadyUsed")
        .withArgs(tpl("compartilhado"));
      expect(await registry.isActive(uid("b"))).to.equal(false);
    });

    it("mantém usuários independentes entre si", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOperator.registerTemplate(uid("b"), tpl("b1"), NO_HOLDER)).wait();
      await (await asOperator.revokeTemplate(uid("a"))).wait();
      expect(await registry.isActive(uid("a"))).to.equal(false);
      expect(await registry.isActive(uid("b"))).to.equal(true);
      // O hash de um usuário não vale para outro.
      expect(await registry.isCurrentTemplate(uid("b"), tpl("a1"))).to.equal(false);
      expect(await asOperator.logVerification.staticCall(uid("b"), tpl("a1"), true)).to.equal(false);
    });
  });

  describe("logVerification", function () {
    it("aceita quando houve correspondência, o estado é Active e o hash é o vigente", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a1"), true)).to.equal(true);
      const ts = await nextTimestamp();
      await expect(asOperator.logVerification(uid("a"), tpl("a1"), true))
        .to.emit(registry, "VerificationLogged")
        .withArgs(uid("a"), tpl("a1"), true, true, Status.Active, 1, operator.address, ts);
    });

    it("rejeita quando a comparação fora da cadeia não correspondeu", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a1"), false)).to.equal(false);
      const ts = await nextTimestamp();
      await expect(asOperator.logVerification(uid("a"), tpl("a1"), false))
        .to.emit(registry, "VerificationLogged")
        .withArgs(uid("a"), tpl("a1"), false, false, Status.Active, 1, operator.address, ts);
    });

    it("rejeita hash diferente do vigente mesmo com matched = true", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("outro"), true)).to.equal(false);
      const ts = await nextTimestamp();
      await expect(asOperator.logVerification(uid("a"), tpl("outro"), true))
        .to.emit(registry, "VerificationLogged")
        .withArgs(uid("a"), tpl("outro"), true, false, Status.Active, 1, operator.address, ts);
      // Hash zero nunca é vigente: é registrado, mas rejeitado.
      expect(await asOperator.logVerification.staticCall(uid("a"), ZERO, true)).to.equal(false);
    });

    it("rejeita template revogado independentemente do que o serviço afirma", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOperator.revokeTemplate(uid("a"))).wait();
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a1"), true)).to.equal(false);
      const ts = await nextTimestamp();
      await expect(asOperator.logVerification(uid("a"), tpl("a1"), true))
        .to.emit(registry, "VerificationLogged")
        .withArgs(uid("a"), tpl("a1"), true, false, Status.Revoked, 1, operator.address, ts);
    });

    it("rejeita template substituído e aceita o novo após a reemissão", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOperator.reissueTemplate(uid("a"), tpl("a2"))).wait();
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a1"), true)).to.equal(false);
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a2"), true)).to.equal(true);
      const ts = await nextTimestamp();
      await expect(asOperator.logVerification(uid("a"), tpl("a1"), true))
        .to.emit(registry, "VerificationLogged")
        .withArgs(uid("a"), tpl("a1"), true, false, Status.Active, 2, operator.address, ts);
    });

    it("registra tentativa contra usuário desconhecido sem aceitar nem criar estado", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      const ts = await nextTimestamp();
      await expect(asOperator.logVerification(uid("fantasma"), tpl("x"), true))
        .to.emit(registry, "VerificationLogged")
        .withArgs(uid("fantasma"), tpl("x"), true, false, Status.None, 0, operator.address, ts);
      const record = await registry.getRecord(uid("fantasma"));
      expect(record.status).to.equal(Status.None);
      expect(record.version).to.equal(0n);
      expect(await registry.templateHashUsed(tpl("x"))).to.equal(false);
      // O usuário continua podendo ser registrado normalmente depois.
      await (await asOperator.registerTemplate(uid("fantasma"), tpl("x"), NO_HOLDER)).wait();
      expect(await registry.isActive(uid("fantasma"))).to.equal(true);
    });

    it("não altera o registro do usuário", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      const before = await registry.getRecord(uid("a"));
      await nextTimestamp();
      await (await asOperator.logVerification(uid("a"), tpl("a1"), true)).wait();
      await (await asOperator.logVerification(uid("a"), tpl("outro"), false)).wait();
      const after = await registry.getRecord(uid("a"));
      expect(after.toArray()).to.deep.equal(before.toArray());
    });

    it("rejeita identificador zero", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      await expect(asSigner(registry, operator).logVerification(ZERO, tpl("a1"), true)).to.be.revertedWithCustomError(
        registry,
        "ZeroUserId",
      );
    });
  });

  describe("revokeTemplate", function () {
    it("revoga o template ativo: estado, timestamps e evento", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      const tsRegister = await nextTimestamp();
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      const tsRevoke = await nextTimestamp();
      await expect(asOperator.revokeTemplate(uid("a")))
        .to.emit(registry, "Revoked")
        .withArgs(uid("a"), tpl("a1"), 1, operator.address, tsRevoke, false);

      const record = await registry.getRecord(uid("a"));
      // O hash revogado fica visível para auditoria, mas não é mais o vigente.
      expect(record.templateHash).to.equal(tpl("a1"));
      expect(record.status).to.equal(Status.Revoked);
      expect(record.version).to.equal(1n);
      expect(record.registeredAt).to.equal(BigInt(tsRegister));
      expect(record.updatedAt).to.equal(BigInt(tsRevoke));
      expect(await registry.isActive(uid("a"))).to.equal(false);
      expect(await registry.isCurrentTemplate(uid("a"), tpl("a1"))).to.equal(false);
    });

    it("rejeita revogar usuário desconhecido ou já revogado", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await expect(asOperator.revokeTemplate(uid("fantasma")))
        .to.be.revertedWithCustomError(registry, "NotRegistered")
        .withArgs(uid("fantasma"));
      await expect(asOperator.revokeTemplate(ZERO)).to.be.revertedWithCustomError(registry, "NotRegistered").withArgs(ZERO);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOperator.revokeTemplate(uid("a"))).wait();
      await expect(asOperator.revokeTemplate(uid("a")))
        .to.be.revertedWithCustomError(registry, "AlreadyRevoked")
        .withArgs(uid("a"));
    });
  });

  describe("reissueTemplate", function () {
    it("reemite a partir de Active: nova versão, hash antigo descartado, evento", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      const tsRegister = await nextTimestamp();
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      const tsReissue = await nextTimestamp();
      await expect(asOperator.reissueTemplate(uid("a"), tpl("a2")))
        .to.emit(registry, "Reissued")
        .withArgs(uid("a"), tpl("a1"), tpl("a2"), 2, operator.address, tsReissue);

      const record = await registry.getRecord(uid("a"));
      expect(record.templateHash).to.equal(tpl("a2"));
      expect(record.status).to.equal(Status.Active);
      expect(record.version).to.equal(2n);
      expect(record.registeredAt).to.equal(BigInt(tsRegister));
      expect(record.updatedAt).to.equal(BigInt(tsReissue));
      expect(await registry.isCurrentTemplate(uid("a"), tpl("a1"))).to.equal(false);
      expect(await registry.isCurrentTemplate(uid("a"), tpl("a2"))).to.equal(true);
      expect(await registry.templateHashUsed(tpl("a1"))).to.equal(true);
      expect(await registry.templateHashUsed(tpl("a2"))).to.equal(true);
    });

    it("reemite a partir de Revoked: volta a Active com o novo template", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOperator.revokeTemplate(uid("a"))).wait();
      const ts = await nextTimestamp();
      await expect(asOperator.reissueTemplate(uid("a"), tpl("a2")))
        .to.emit(registry, "Reissued")
        .withArgs(uid("a"), tpl("a1"), tpl("a2"), 2, operator.address, ts);
      const record = await registry.getRecord(uid("a"));
      expect(record.status).to.equal(Status.Active);
      expect(record.version).to.equal(2n);
      // Renovabilidade: o revogado é rejeitado e o novo é aceito.
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a1"), true)).to.equal(false);
      expect(await asOperator.logVerification.staticCall(uid("a"), tpl("a2"), true)).to.equal(true);
    });

    it("incrementa a versão a cada reemissão", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      for (let version = 2; version <= 6; version++) {
        await (await asOperator.reissueTemplate(uid("a"), tpl(`a${version}`))).wait();
        expect((await registry.getRecord(uid("a"))).version).to.equal(BigInt(version));
      }
      await (await asOperator.revokeTemplate(uid("a"))).wait();
      // A revogação não mexe na versão.
      expect((await registry.getRecord(uid("a"))).version).to.equal(6n);
    });

    it("rejeita usuário desconhecido e hash zero", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await expect(asOperator.reissueTemplate(uid("fantasma"), tpl("x")))
        .to.be.revertedWithCustomError(registry, "NotRegistered")
        .withArgs(uid("fantasma"));
      expect(await registry.templateHashUsed(tpl("x"))).to.equal(false);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await expect(asOperator.reissueTemplate(uid("a"), ZERO)).to.be.revertedWithCustomError(
        registry,
        "ZeroTemplateHash",
      );
    });
  });

  describe("regra de nunca reutilizar um hash", function () {
    it("não aceita reemitir com o próprio hash vigente", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await expect(asOperator.reissueTemplate(uid("a"), tpl("a1")))
        .to.be.revertedWithCustomError(registry, "TemplateHashAlreadyUsed")
        .withArgs(tpl("a1"));
      expect((await registry.getRecord(uid("a"))).version).to.equal(1n);
    });

    it("não ressuscita um template revogado, nem pelo dono nem por outro usuário", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOperator.revokeTemplate(uid("a"))).wait();
      await expect(asOperator.reissueTemplate(uid("a"), tpl("a1")))
        .to.be.revertedWithCustomError(registry, "TemplateHashAlreadyUsed")
        .withArgs(tpl("a1"));
      await expect(asOperator.registerTemplate(uid("b"), tpl("a1"), NO_HOLDER))
        .to.be.revertedWithCustomError(registry, "TemplateHashAlreadyUsed")
        .withArgs(tpl("a1"));
      expect((await registry.getRecord(uid("a"))).status).to.equal(Status.Revoked);
    });

    it("não volta a um template substituído, mesmo várias versões depois", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOperator.reissueTemplate(uid("a"), tpl("a2"))).wait();
      await (await asOperator.reissueTemplate(uid("a"), tpl("a3"))).wait();
      for (const old of ["a1", "a2"]) {
        await expect(asOperator.reissueTemplate(uid("a"), tpl(old)))
          .to.be.revertedWithCustomError(registry, "TemplateHashAlreadyUsed")
          .withArgs(tpl(old));
      }
      await (await asOperator.registerTemplate(uid("b"), tpl("b1"), NO_HOLDER)).wait();
      await expect(asOperator.reissueTemplate(uid("b"), tpl("a1")))
        .to.be.revertedWithCustomError(registry, "TemplateHashAlreadyUsed")
        .withArgs(tpl("a1"));
      expect(await registry.isCurrentTemplate(uid("a"), tpl("a3"))).to.equal(true);
    });
  });

  describe("trilha de auditoria", function () {
    it("reconstrói o ciclo de vida completo de um usuário a partir dos eventos", async function () {
      const { registry, operator } = await networkHelpers.loadFixture(deployFixture);
      const asOperator = asSigner(registry, operator);
      await (await asOperator.registerTemplate(uid("a"), tpl("a1"), NO_HOLDER)).wait();
      await (await asOperator.registerTemplate(uid("b"), tpl("b1"), NO_HOLDER)).wait();
      await (await asOperator.logVerification(uid("a"), tpl("a1"), true)).wait(); // aceita
      await (await asOperator.logVerification(uid("a"), tpl("a1"), false)).wait(); // sem correspondência
      await (await asOperator.revokeTemplate(uid("a"))).wait();
      await (await asOperator.logVerification(uid("a"), tpl("a1"), true)).wait(); // revogado
      await (await asOperator.reissueTemplate(uid("a"), tpl("a2"))).wait();
      await (await asOperator.logVerification(uid("a"), tpl("a1"), true)).wait(); // substituído
      await (await asOperator.logVerification(uid("a"), tpl("a2"), true)).wait(); // aceita

      const address = await registry.getAddress();
      const logs = await ethers.provider.getLogs({
        address,
        fromBlock: 0,
        toBlock: "latest",
        topics: [null, uid("a")],
      });
      const trail = logs.map((log) => {
        const parsed = registry.interface.parseLog(log);
        if (parsed === null) {
          throw new Error("evento desconhecido na trilha");
        }
        return parsed.name === "VerificationLogged" ? `${parsed.name}:${parsed.args.accepted}` : parsed.name;
      });
      expect(trail).to.deep.equal([
        "Registered",
        "VerificationLogged:true",
        "VerificationLogged:false",
        "Revoked",
        "VerificationLogged:false",
        "Reissued",
        "VerificationLogged:false",
        "VerificationLogged:true",
      ]);

      // O filtro por usuário isola a trilha: o usuário b só tem o próprio registro.
      const logsB = await ethers.provider.getLogs({ address, fromBlock: 0, toBlock: "latest", topics: [null, uid("b")] });
      expect(logsB.length).to.equal(1);
    });

    it("indexa userId em todos os eventos de usuário", async function () {
      const { registry } = await networkHelpers.loadFixture(deployFixture);
      for (const name of ["Registered", "VerificationLogged", "Revoked", "Reissued"]) {
        const fragment = registry.interface.getEvent(name);
        if (fragment === null) {
          throw new Error(`evento ${name} ausente`);
        }
        expect(fragment.inputs[0].name).to.equal("userId");
        expect(fragment.inputs[0].indexed).to.equal(true);
      }
    });
  });
});
