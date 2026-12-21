# irisauth

**Autenticação por íris sem segmentação, com templates canceláveis e registro de estado e revogação em blockchain.**

*Segmentation-free iris authentication with cancelable templates and an auditable blockchain
registry for template state and revocation. Open-source research code (Python, TensorFlow,
Solidity). Documentation in Portuguese; issues and pull requests in English or Portuguese are
welcome.*

> **Fase inicial.** Este repositório é o ponto de partida de um projeto de código aberto que
> nasceu de uma pesquisa de mestrado em Ciência da Computação (Universidade Federal de Sergipe) e
> que vai continuar ao longo do tempo. O código é de pesquisa: serve para reproduzir e estender os
> experimentos e para demonstrar a arquitetura, **não** para proteger identidades em produção.

## O que é

Um sistema de verificação de íris em que:

1. **uma rede convolucional gera o vetor de características direto da imagem do olho**, sem a
   etapa de segmentação da íris (localização da pupila e do limbo, normalização *rubber sheet*)
   que os sistemas clássicos exigem, e que, quando falha, impede gerar o template;
2. **o vetor é protegido por um esquema cancelável** (BioHashing com *token* do usuário), de modo
   que o template guardado pode ser revogado e reemitido sem trocar de olho;
3. **o estado de cada template vive num contrato inteligente** (`IrisRegistry`): a cadeia guarda
   um compromisso com sal (`keccak256(sal ‖ template)`), o hash de um identificador pseudônimo, a
   versão, o estado (ativo ou revogado), os carimbos de tempo, o endereço opcional do titular e a
   trilha de eventos, inclusive o resultado de cada verificação e a conta operadora que a registrou.
   O template cifrado (AES-256-GCM) fica fora da cadeia. Nenhuma imagem, vetor ou template vai para
   a blockchain; os metadados gravados, porém, podem ligar registros entre si.

```
imagem ─► pré-processamento ─► CNN (ArcFace) ─► vetor ─► BioHash(token) ─► template (128 bits)
                                                                              │
                   fora da cadeia: AES-256-GCM + SQLite  ◄────────────────────┤
                   na cadeia: keccak256(sal ‖ template), estado, versão, eventos
```

Operações do serviço (`irisauth.mvp`): **cadastro**, **verificação**, **revogação**,
**reemissão** e **auditoria**. Uma aplicação web local (`irisauth.app`, Streamlit) executa o ciclo
completo sobre um nó EVM local (Hardhat).

## Metodologia

A pesquisa que deu origem ao código combinou estudos secundários e experimentos controlados.

**Estudos secundários.** Uma revisão sistemática com meta-análise sobre reconhecimento de íris com
aprendizagem profunda e tecnologias de preservação de privacidade, e um mapeamento sistemático
sobre a integração entre autenticação por íris e blockchain. Eles situaram o problema: a
literatura não relatava o custo, em acurácia, de dispensar a segmentação diante de um sistema
segmentado, e tratava a revogação de templates em blockchain como desafio em aberto.

**Experimento E1: sem segmentação × segmentado.** Avaliação pareada, nos mesmos pares de imagens,
de dois sistemas de verificação em conjunto aberto:

- **Sistema A** (`irisauth.models`): CNN treinada do zero com perda ArcFace, sobre o olho inteiro;
- **Sistema B** (`irisauth.baseline`): a biblioteca [open-iris](https://github.com/worldcoin/open-iris)
  na configuração padrão, com segmentação e *iris codes*.

Protocolo:

- Base: CASIA-Iris-Thousand, em **validação cruzada de 5 folds disjunta por indivíduo**: em cada
  fold, 720 indivíduos de treino, 80 de validação e 200 de teste.
- Pares: genuínos são o mesmo olho do mesmo indivíduo; impostores são indivíduos diferentes; pares
  de arquivos idênticos são excluídos.
- Hipótese: **não inferioridade** de A em relação a B na taxa de erro igual (EER), com margem de
  1 ponto percentual. O intervalo de confiança de 95% vem de *bootstrap* pareado por indivíduo,
  estratificado por fold.
- O plano de análise foi fixado numa cópia local, com hash, antes dos escores de teste, sem
  registro externo. Esse plano faz parte da pesquisa original e não está neste repositório; as
  regras de decisão estão em `configs/base.yaml` e em `irisauth.experiments.e1_analysis`.
- Duas leituras, sempre apresentadas juntas:
  - a de **sistema de captura única**: o par em que um sistema não gera template conta como erro
    (política `reject`);
  - a de **comparador**: só os pares que os dois sistemas pontuam.
- Medidas secundárias:
  - degradação entre sensores (Interval e Lamp, sem novo treino);
  - FNMR em FMR fixa e curvas DET;
  - latência e tamanho do template.

**Experimento E2: template cancelável + contrato inteligente.** Os vetores de A são protegidos por
BioHashing de 128 bits (matriz de projeção determinística, especificada em
[`src/irisauth/protection/README.md`](src/irisauth/protection/README.md)). Mede-se:

1. desempenho protegido, com *token* secreto e com *token* comprometido (hipótese de não
   inferioridade em relação ao vetor sem proteção);
2. desvinculação (*unlinkability*, métrica D↔sys);
3. renovabilidade: o template revogado é recusado e o reemitido é aceito;
4. latência por operação e de ponta a ponta;
5. gás por operação;
6. vazão sob carga sintética.

O ciclo de vida roda num nó Hardhat local.

**Experimento E3 (opcional): íris sintéticas como ataque.** Um detector à parte, com a arquitetura
do sistema A, separa imagens do CASIA-Iris-Syn das reais, entregues em formato digital. É
detecção de imagem sintética injetada, com uma única espécie de ataque, e não detecção de ataque
de apresentação nem de vivacidade; o detector não faz parte do fluxo de cadastro e verificação.
O experimento-ponte (`irisauth.experiments.ponte_*`) reproduz, no código novo, a prova de conceito
anterior (identificação em conjunto fechado).

**Análises post hoc do E1.** O código das análises feitas depois dos resultados principais (origem das
falhas do open-iris, variante com o maior contorno, outros comparadores segmentados, réplicas de
treino, rede sobre a íris localizada, oclusão e bases externas) está em
`irisauth.experiments.complementar` e `irisauth.experiments.a1`. O que cada módulo faz, e o que ficou
de fora, está em [`docs/analises_post_hoc.md`](docs/analises_post_hoc.md). As extensões do E2 (outros
esquemas de proteção, registros sem blockchain e rede com consenso entre validadores) não fazem parte
desta versão.

**Princípios de execução**, mantidos no código:

- partições, pares e caches amarrados por SHA-256;
- cópias congeladas do código para as execuções longas (`scripts/freeze_code.sh`);
- perfis separados para dados sintéticos (`smoke`) e reais (`full`), que nunca se misturam;
- nenhuma chave privada no repositório, no log ou em argumento de linha de comando;
- nenhum envio a rede pública sem confirmação explícita, e nunca à *mainnet*.

## Início rápido

Requisitos: Python 3.11 (e 3.10 para o open-iris), Node.js ≥ 22.13 e cerca de 5 GB livres.
Desenvolvido e testado em macOS com Apple Silicon.

```bash
make setup     # .venv (Python 3.11), .venv-openiris (Python 3.10) e blockchain/node_modules
make test      # pytest + testes do contrato
make smoke     # ponta a ponta com dados SINTÉTICOS (não são íris reais nem resultado)
make demo      # aplicação em http://127.0.0.1:8501 sobre um nó Hardhat local; Ctrl+C encerra
make help      # todos os alvos
```

Com os dados reais, prepare o CASIA-IrisV4 como em [`data/README.md`](data/README.md) e use o
perfil `configs/full.yaml` (`make full-status`, `make full-train FOLDS=0`, `make full-e1`,
`make full-e2`, `make full-analysis`). Todo comando é `python -m irisauth.<módulo> --config <yaml>`.

## Estrutura

```
configs/            base.yaml (parâmetros), smoke.yaml, full.yaml, testnet.yaml e variants/
docs/               guia das análises post hoc
data/               README.md (como obter e preparar as bases); o resto não é versionado
src/irisauth/
  data/             índice, partições por indivíduo, pares, pré-processamento, gerador sintético
  models/           sistema A: CNN + ArcFace, treino, extração de vetores
  baseline/         sistema B: extração com open-iris, casador de Hamming, latência
  metrics/          FMR/FNMR/EER/DET, bootstrap por indivíduo, desvinculação, APCER/BPCER, figuras
  protection/       BioHashing, compromisso keccak, AES-256-GCM, repositório de templates
  chain/            nó Hardhat, cliente web3.py do contrato, guarda de RPC e carteira
  mvp/              serviço de cadastro, verificação, revogação, reemissão e auditoria; CLI
  app/              aplicação de demonstração (Streamlit)
  experiments/      E1, E2, E3, experimento-ponte e análises post hoc do E1 (complementar/ e a1/)
  testnet/          ferramentas para rede de teste pública (com travas de segurança; opcionais)
blockchain/         projeto Hardhat: contracts/IrisRegistry.sol, testes, relatório de gás
scripts/            fumaça, execução com dados reais, congelamento do código, demonstração, relatório de ambiente
tests/              testes (pytest)
```

## Dados

As imagens do **CASIA-IrisV4** são liberadas para pesquisa e ensino e **não podem ser
redistribuídas**: este repositório não contém nenhuma imagem de olho, nem manifestos, partições,
pares, vetores, escores ou resultados por imagem. Os arquivos de parâmetros das análises post hoc trazem
alguns valores agregados da pesquisa (médias e taxas), usados só como controle de regressão.
Cada usuário obtém a base diretamente do CASIA e reconhece a fonte nas publicações (ver
[`data/README.md`](data/README.md)). O perfil `smoke` usa desenhos procedurais gerados pelo
próprio código, marcados como sintéticos.

## Limitações conhecidas

- O sistema A foi treinado e avaliado com imagens de um único sensor de treino.
- O contrato torna revogação e reemissão executáveis e auditáveis, mas não dá garantia contra o
  operador do nó nem preserva, por si, o desempenho biométrico.
- As medições foram feitas em nó local. Nenhuma estima o comportamento de uma rede pública, e nada
  aqui sustenta alegação de descentralização.
- O BioHashing tem fragilidades conhecidas com *token* comprometido (inversão aproximada do vetor).

## Próximos passos

O projeto segue aberto a contribuições. Frentes previstas:

- comparadores segmentados adicionais e bases independentes;
- outros esquemas de proteção (IoM, MLP-Hash e afins) e avaliação de segurança formal;
- execução em rede de teste pública e redes permissionadas (por exemplo, QBFT);
- detecção de ataque de apresentação;
- empacotamento como biblioteca e API estável.

Abra uma *issue* para discutir ideias antes de pull requests grandes. Alguns comentários do
código ainda citam documentos da pesquisa original que não fazem parte deste repositório; eles
serão revistos aos poucos.

## Como citar

> GÓIS JÚNIOR, José Osmário Batista de. *Segurança e Descentralização na Autenticação por Íris:
> Uma Arquitetura Baseada em Aprendizagem Profunda e Blockchain*. Dissertação (Mestrado em Ciência
> da Computação), Universidade Federal de Sergipe, São Cristóvão, 2026.

## Licença

[Apache License 2.0](LICENSE). O projeto do contrato em `blockchain/` (contrato, scripts e testes
TypeScript) declara a licença MIT. Dependências e bases de terceiros mantêm as suas próprias licenças e
termos de uso, em especial o open-iris e o CASIA-IrisV4.
