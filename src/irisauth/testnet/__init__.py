"""Etapa on-chain do E2 em testnet pública (Hoodi e Sepolia): configuração, plano, protocolo e campanha.

Módulos (importados pelo caminho completo; este pacote não importa nenhum deles, para que
``import irisauth.testnet.report`` continue sem carregar web3, carteira nem ``irisauth.mvp``):

- :mod:`irisauth.testnet.config`: leitor estrito de ``configs/testnet.yaml`` e ``resolve(rede)``
  (YAML mais o adendo de lista fechada);
- :mod:`irisauth.testnet.plan`: plano de gravação única com papéis simbólicos (``plano.json``);
- :mod:`irisauth.testnet.protocol`: ``PROTOCOLO.json``, ``ADENDO.json``, ``DESVIOS.md`` e a trava A19;
- :mod:`irisauth.testnet.report`: relatório (sem rede);
- pré-voo, operações, linha de comando, sessão, fechamento e controles locais nos módulos das
  unidades seguintes.
"""

__all__ = ["config", "plan", "protocol", "report"]
