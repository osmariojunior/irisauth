"""Análises complementares (post hoc) da revisão de 19/11/2026.

O plano fechado destas análises está em ``docs/registros/plano_analises_complementares_20261119.md``
e os parâmetros em ``configs/complementar.yaml``. Nenhuma delas é confirmatória: o protocolo
(``docs/protocolo.md``, seções 1 a 18) não muda, nenhum teste de hipótese novo é criado e nenhuma
decisão registrada é refeita. Um módulo por bloco do plano; a base comum está em ``comum``.

Execução oficial (grava em ``results/<perfil>/complementar/<módulo>/``)::

    scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.complementar.<módulo> --config configs/full.yaml

Execução de rascunho (qualquer pasta fora de ``results/`` e de ``artifacts/``)::

    .venv/bin/python -m irisauth.experiments.complementar.<módulo> --config configs/full.yaml --rascunho <pasta>
"""
