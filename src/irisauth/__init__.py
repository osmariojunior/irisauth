"""irisauth: código da etapa experimental da dissertação.

"Segurança e Descentralização na Autenticação por Íris: Uma Arquitetura Baseada
em Aprendizagem Profunda e Blockchain" (UFS/PROCC).

Subpacotes:
    data         índice, partições, pares, pré-processamento e dados sintéticos de fumaça
    models       CNN livre de segmentação com cabeça ArcFace (sistema A)
    baseline     pipeline segmentado open-iris (sistema B)
    metrics      métricas biométricas (ISO/IEC 19795-1)
    protection   templates canceláveis (BioHashing)
    chain        integração com o contrato inteligente (web3.py)
    mvp          fluxo ponta a ponta do protótipo
    experiments  experimentos E1, E2 e E3
    app          interface de demonstração
"""

__version__ = "0.1.0"
