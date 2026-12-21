"""Extensão experimental post hoc de 20/11/2026 [EXTENSÃO, post hoc].

O plano está em ``docs/registros/extensao_a1_20261120/PLANO.md``; cada bloco tem a sua especificação na
mesma pasta e os seus parâmetros em ``configs/extensao_a1.yaml``. Nada aqui é confirmatório: as seções 1 a
18 de ``docs/protocolo.md`` não mudam, nenhum teste de hipótese novo é criado e nenhuma decisão registrada
é refeita. Um módulo por bloco; a base comum está em ``base``.

Execução oficial (grava em ``results/a1/<bloco>/``; exige cópia congelada)::

    scripts/run_frozen.sh execucoes/<cópia> -m irisauth.experiments.a1.<módulo> --config configs/a1.yaml ...

Execução de rascunho (qualquer pasta fora de ``results/`` e de ``artifacts/``)::

    .venv/bin/python -m irisauth.experiments.a1.<módulo> --config configs/a1.yaml --rascunho <pasta> ...
"""
