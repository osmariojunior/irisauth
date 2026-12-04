// SPDX-License-Identifier: MIT
pragma solidity 0.8.38;

/// @title IrisRegistry: registro de templates canceláveis de íris
/// @author Projeto irisauth (experimento E2)
/// @notice Núcleo de confiança e auditoria do MVP (experimento E2). O contrato guarda,
/// por usuário, apenas o HASH do template protegido, o estado (ativo/revogado), a versão,
/// carimbos de tempo e, opcionalmente, a conta do titular, e emite eventos que formam a
/// trilha de auditoria.
/// @dev Nenhum dado biométrico ou pessoal é gravado na cadeia: `userId` é um pseudônimo
/// opaco de 32 bytes e `templateHash` é um compromisso (hash com sal) calculado fora da
/// cadeia sobre o template cancelável. Extração de características, BioHashing, comparação
/// e armazenamento cifrado do template ficam fora da cadeia. O escopo é fixado em quatro
/// operações: registrar, registrar verificação, revogar e reemitir. A conta do titular
/// (`holder`) é opcional porque um endereço é um identificador permanente e público; o
/// único poder que ela dá é revogar o próprio registro.
contract IrisRegistry {
    /// @notice Estado do template de um usuário.
    /// @dev `None` = nunca registrado; `Active` = template vigente; `Revoked` = revogado.
    enum Status {
        None,
        Active,
        Revoked
    }

    /// @notice Registro mantido por usuário (ocupa dois slots de armazenamento).
    /// @dev O segundo slot é preenchido por inteiro: 160 + 8 + 24 + 32 + 32 = 256 bits. Por
    /// isso a versão vai até 16.777.215 (a reemissão seguinte reverte com `Panic(0x11)`) e os
    /// carimbos de tempo, em segundos, até o ano de 2106. Eventos e `getRecord` continuam
    /// expondo `uint32` e `uint64`.
    /// @param templateHash Hash do template vigente (ou do último, se revogado).
    /// @param holder Conta do titular, que pode revogar o próprio registro; `address(0)` = sem titular.
    /// @param status Estado atual.
    /// @param version Versão do template: 1 no registro, +1 a cada reemissão.
    /// @param registeredAt Instante (timestamp do bloco) do primeiro registro.
    /// @param updatedAt Instante da última mudança de estado (registro, revogação ou reemissão).
    struct Record {
        bytes32 templateHash;
        address holder;
        Status status;
        uint24 version;
        uint32 registeredAt;
        uint32 updatedAt;
    }

    /// @notice Conta que implantou o contrato; única que autoriza ou desautoriza operadores.
    address public immutable owner;

    /// @notice Contas operadoras autorizadas (o serviço de verificação fora da cadeia).
    mapping(address account => bool authorized) public isOperator;

    /// @notice Hashes de template que já foram usados alguma vez (por qualquer usuário).
    /// @dev Um hash usado nunca volta a ser aceito: um template revogado ou substituído
    /// não pode ser "ressuscitado" por um novo registro ou por uma reemissão.
    mapping(bytes32 templateHash => bool used) public templateHashUsed;

    mapping(bytes32 userId => Record record) private _records;

    /// @notice Um operador foi autorizado ou desautorizado pelo proprietário.
    /// @param operator Conta afetada.
    /// @param authorized Novo estado da autorização.
    event OperatorSet(address indexed operator, bool authorized);

    /// @notice Um template foi registrado pela primeira vez para o usuário.
    /// @param userId Pseudônimo do usuário.
    /// @param templateHash Hash do template registrado.
    /// @param version Versão do template (sempre 1 no registro).
    /// @param operator Conta que enviou a transação.
    /// @param timestamp Timestamp do bloco.
    /// @param holder Conta do titular gravada no registro (`address(0)` = sem titular).
    event Registered(
        bytes32 indexed userId,
        bytes32 indexed templateHash,
        uint32 version,
        address indexed operator,
        uint64 timestamp,
        address holder
    );

    /// @notice Uma tentativa de verificação foi registrada na trilha de auditoria.
    /// @param userId Pseudônimo do usuário reivindicado.
    /// @param templateHash Hash do template contra o qual a comparação foi feita fora da cadeia.
    /// @param matched Resultado da comparação biométrica informado pelo serviço fora da cadeia.
    /// @param accepted Decisão final calculada NA CADEIA: `matched` E estado `Active`
    /// E `templateHash` igual ao hash vigente.
    /// @param status Estado do usuário no momento da verificação.
    /// @param version Versão vigente do template no momento da verificação (0 se não registrado).
    /// @param operator Conta que enviou a transação.
    /// @param timestamp Timestamp do bloco.
    event VerificationLogged(
        bytes32 indexed userId,
        bytes32 indexed templateHash,
        bool matched,
        bool accepted,
        Status status,
        uint32 version,
        address indexed operator,
        uint64 timestamp
    );

    /// @notice O template vigente do usuário foi revogado.
    /// @param userId Pseudônimo do usuário.
    /// @param templateHash Hash do template revogado.
    /// @param version Versão do template revogado.
    /// @param operator Conta que enviou a transação (proprietária, operadora ou titular).
    /// @param timestamp Timestamp do bloco.
    /// @param byHolder `true` se quem enviou é a conta do titular do registro (vale também
    /// quando a mesma conta é operadora).
    event Revoked(
        bytes32 indexed userId,
        bytes32 indexed templateHash,
        uint32 version,
        address indexed operator,
        uint64 timestamp,
        bool byHolder
    );

    /// @notice Um novo template foi emitido para o usuário, substituindo o anterior.
    /// @param userId Pseudônimo do usuário.
    /// @param oldTemplateHash Hash do template substituído (deixa de ser aceito para sempre).
    /// @param newTemplateHash Hash do novo template vigente.
    /// @param version Nova versão do template.
    /// @param operator Conta que enviou a transação.
    /// @param timestamp Timestamp do bloco.
    event Reissued(
        bytes32 indexed userId,
        bytes32 indexed oldTemplateHash,
        bytes32 indexed newTemplateHash,
        uint32 version,
        address operator,
        uint64 timestamp
    );

    /// @notice A conta chamadora não é a proprietária do contrato.
    error NotOwner(address caller);
    /// @notice A conta chamadora não é a proprietária nem um operador autorizado (em
    /// `revokeTemplate`, tampouco o titular do registro).
    error NotAuthorized(address caller);
    /// @notice Endereço zero não pode ser operador.
    error ZeroAddress();
    /// @notice O identificador de usuário zero é inválido.
    error ZeroUserId();
    /// @notice O hash de template zero é inválido.
    error ZeroTemplateHash();
    /// @notice O usuário já possui registro (use reemissão para trocar o template).
    error AlreadyRegistered(bytes32 userId);
    /// @notice O usuário nunca foi registrado.
    error NotRegistered(bytes32 userId);
    /// @notice O template do usuário já está revogado.
    error AlreadyRevoked(bytes32 userId);
    /// @notice O hash de template já foi usado alguma vez e não pode ser reutilizado.
    error TemplateHashAlreadyUsed(bytes32 templateHash);

    /// @dev Restringe a chamada à conta proprietária.
    modifier onlyOwner() {
        if (msg.sender != owner) revert NotOwner(msg.sender);
        _;
    }

    /// @dev Restringe a chamada à conta proprietária ou a um operador autorizado.
    modifier onlyAuthorized() {
        if (msg.sender != owner && !isOperator[msg.sender]) revert NotAuthorized(msg.sender);
        _;
    }

    /// @notice Implanta o registro; quem implanta passa a ser o proprietário.
    constructor() {
        owner = msg.sender;
    }

    /// @notice Autoriza ou desautoriza uma conta operadora.
    /// @dev Somente o proprietário. O evento é emitido mesmo que o estado não mude.
    /// @param operator Conta do serviço de verificação.
    /// @param authorized `true` para autorizar, `false` para desautorizar.
    function setOperator(address operator, bool authorized) external onlyOwner {
        if (operator == address(0)) revert ZeroAddress();
        isOperator[operator] = authorized;
        emit OperatorSet(operator, authorized);
    }

    /// @notice Registra o primeiro template de um usuário (operação 1 de 4).
    /// @dev Reverte se o usuário já tiver registro (ativo ou revogado) ou se o hash já
    /// tiver sido usado alguma vez. O titular é gravado aqui e não muda depois: a reemissão
    /// o preserva. O contrato não confere se `holder` é uma conta controlada pelo usuário;
    /// quem escolhe o valor é a conta autorizada que envia o registro.
    /// @param userId Pseudônimo do usuário (32 bytes, diferente de zero).
    /// @param templateHash Hash do template protegido (32 bytes, diferente de zero).
    /// @param holder Conta do titular, que passa a poder revogar este registro;
    /// `address(0)` para um registro sem titular.
    function registerTemplate(bytes32 userId, bytes32 templateHash, address holder) external onlyAuthorized {
        if (userId == bytes32(0)) revert ZeroUserId();
        if (templateHash == bytes32(0)) revert ZeroTemplateHash();
        Record storage record = _records[userId];
        if (record.status != Status.None) revert AlreadyRegistered(userId);
        if (templateHashUsed[templateHash]) revert TemplateHashAlreadyUsed(templateHash);

        uint32 nowTs = uint32(block.timestamp);
        templateHashUsed[templateHash] = true;
        record.templateHash = templateHash;
        record.holder = holder;
        record.status = Status.Active;
        record.version = 1;
        record.registeredAt = nowTs;
        record.updatedAt = nowTs;

        emit Registered(userId, templateHash, 1, msg.sender, nowTs, holder);
    }

    /// @notice Registra uma tentativa de verificação e devolve a decisão final (operação 2 de 4).
    /// @dev A decisão é calculada na cadeia: `accepted = matched && status == Active &&
    /// templateHash == hash vigente`. Assim, um template revogado ou substituído é rejeitado
    /// pelo contrato independentemente do que o serviço fora da cadeia afirme. A função não
    /// altera o estado do usuário; tentativas contra usuários não registrados também são
    /// registradas (com `accepted = false`), pois interessam à auditoria.
    /// @param userId Pseudônimo do usuário reivindicado (diferente de zero).
    /// @param templateHash Hash do template usado na comparação fora da cadeia.
    /// @param matched Resultado da comparação biométrica fora da cadeia.
    /// @return accepted Decisão final de autenticação.
    function logVerification(
        bytes32 userId,
        bytes32 templateHash,
        bool matched
    ) external onlyAuthorized returns (bool accepted) {
        if (userId == bytes32(0)) revert ZeroUserId();
        Record storage record = _records[userId];
        Status status = record.status;
        accepted = matched && status == Status.Active && record.templateHash == templateHash;

        emit VerificationLogged(
            userId,
            templateHash,
            matched,
            accepted,
            status,
            record.version,
            msg.sender,
            uint64(block.timestamp)
        );
    }

    /// @notice Revoga o template vigente do usuário (operação 3 de 4).
    /// @dev Pode ser chamada pela proprietária, por uma operadora ou pela conta do titular do
    /// registro (só para o próprio registro). A autorização é conferida antes do estado: uma
    /// conta estranha recebe `NotAuthorized` até para um usuário inexistente, cujo titular é
    /// `address(0)`, valor que `msg.sender` nunca assume. Reverte se o usuário não tiver
    /// registro ou já estiver revogado. O hash revogado permanece no registro para auditoria,
    /// mas nenhuma verificação é aceita até a reemissão.
    /// @param userId Pseudônimo do usuário.
    function revokeTemplate(bytes32 userId) external {
        Record storage record = _records[userId];
        bool byHolder = msg.sender == record.holder;
        if (!byHolder && msg.sender != owner && !isOperator[msg.sender]) revert NotAuthorized(msg.sender);
        Status status = record.status;
        if (status == Status.None) revert NotRegistered(userId);
        if (status == Status.Revoked) revert AlreadyRevoked(userId);

        uint32 nowTs = uint32(block.timestamp);
        record.status = Status.Revoked;
        record.updatedAt = nowTs;

        emit Revoked(userId, record.templateHash, record.version, msg.sender, nowTs, byHolder);
    }

    /// @notice Emite um novo template para o usuário e incrementa a versão (operação 4 de 4).
    /// @dev Permitida a partir de `Active` (troca direta) ou de `Revoked` (reativação com novo
    /// template). O novo hash precisa ser inédito; o antigo nunca mais é aceito. O titular do
    /// registro é preservado. O incremento da versão é aritmética verificada em `uint24`: na
    /// versão 16.777.215 a chamada reverte com `Panic(0x11)`.
    /// @param userId Pseudônimo do usuário.
    /// @param newTemplateHash Hash do novo template protegido (diferente de zero e inédito).
    function reissueTemplate(bytes32 userId, bytes32 newTemplateHash) external onlyAuthorized {
        if (newTemplateHash == bytes32(0)) revert ZeroTemplateHash();
        Record storage record = _records[userId];
        if (record.status == Status.None) revert NotRegistered(userId);
        if (templateHashUsed[newTemplateHash]) revert TemplateHashAlreadyUsed(newTemplateHash);

        uint32 nowTs = uint32(block.timestamp);
        bytes32 oldTemplateHash = record.templateHash;
        uint24 newVersion = record.version + 1;
        templateHashUsed[newTemplateHash] = true;
        record.templateHash = newTemplateHash;
        record.status = Status.Active;
        record.version = newVersion;
        record.updatedAt = nowTs;

        emit Reissued(userId, oldTemplateHash, newTemplateHash, newVersion, msg.sender, nowTs);
    }

    /// @notice Devolve o registro completo de um usuário.
    /// @dev Para um usuário nunca registrado, todos os campos são zero (`status = None`).
    /// @param userId Pseudônimo do usuário.
    /// @return templateHash Hash do template vigente (ou do último, se revogado).
    /// @return status Estado atual.
    /// @return version Versão do template.
    /// @return registeredAt Timestamp do primeiro registro.
    /// @return updatedAt Timestamp da última mudança de estado.
    /// @return holder Conta do titular (`address(0)` se o registro não tem titular).
    function getRecord(
        bytes32 userId
    )
        external
        view
        returns (
            bytes32 templateHash,
            Status status,
            uint32 version,
            uint64 registeredAt,
            uint64 updatedAt,
            address holder
        )
    {
        Record storage record = _records[userId];
        return (
            record.templateHash,
            record.status,
            record.version,
            record.registeredAt,
            record.updatedAt,
            record.holder
        );
    }

    /// @notice Indica se o usuário tem um template ativo.
    /// @param userId Pseudônimo do usuário.
    /// @return `true` se o estado for `Active`.
    function isActive(bytes32 userId) external view returns (bool) {
        return _records[userId].status == Status.Active;
    }

    /// @notice Indica se `templateHash` é o template vigente e ativo do usuário.
    /// @dev Mesma condição usada por `logVerification`, sem gravar na trilha de auditoria.
    /// @param userId Pseudônimo do usuário.
    /// @param templateHash Hash a conferir.
    /// @return `true` se o estado for `Active` e o hash for o vigente.
    function isCurrentTemplate(bytes32 userId, bytes32 templateHash) external view returns (bool) {
        Record storage record = _records[userId];
        return record.status == Status.Active && record.templateHash == templateHash;
    }

    /// @notice Indica se a conta pode executar as quatro operações do registro.
    /// @dev Não inclui titulares: o titular só revoga o próprio registro.
    /// @param account Conta a conferir.
    /// @return `true` para a proprietária e para operadores autorizados.
    function isAuthorized(address account) external view returns (bool) {
        return account == owner || isOperator[account];
    }
}
