"""Protótipo funcional para demonstração (o "MVP funcionando" do roteiro, seção 4.4).

Aplicação web local (Streamlit) sobre ``irisauth.mvp.service``: cadastro, verificação,
revogação, reemissão e auditoria de autenticação por íris com template cancelável
(BioHashing) e contrato inteligente em rede EVM local.

    python -m irisauth.app --config configs/smoke.yaml --start-node
    scripts/run_demo.sh smoke          # dados, modelo, calibração, nó e aplicação

Módulos:
    launcher      linha de comando: sobe o servidor (e, se pedido, o nó) e limpa ao sair.
    bootstrap     garante os pré-requisitos da demonstração (dados, modelo, calibração).
    main          script executado pelo Streamlit (só chama ``ui.run``).
    ui            cabeçalho, aviso de dados sintéticos, barra lateral e abas.
    views         páginas: visão geral, cadastro, verificação, revogação/reemissão,
                  auditoria e medições.
    backend       apoio sem Streamlit: modelo, limiar, nó, contrato, repositório, serviço.
    actions       operações disparadas pela interface e o tratamento do token.
    session       estado de uma sessão do navegador (usuários, carteira, medições).
    options       opções de partida (perfil, fold, porta do nó, dispositivo).
    settings      seção ``app`` da configuração.
    results       localização das tabelas e figuras dos experimentos.
    diagram       diagramas em SVG (fluxo da Figura 1 e barra de similaridade).
    formatting    formatação de números e rótulos em português.

Importar ``irisauth.app`` não carrega Streamlit, web3 nem TensorFlow. Tudo o que roda com
``configs/smoke.yaml`` usa dados SINTÉTICOS e não é resultado experimental; ver
``docs/prototipo.md``.
"""
