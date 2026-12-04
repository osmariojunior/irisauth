"""Sistema B do experimento E1: baseline segmentado com o open-iris (Worldcoin).

Módulos do ambiente principal (``.venv``; só numpy/pandas):

* ``extract``  — CLI que lança a extração dos iris codes em ``.venv-openiris``;
* ``score``    — CLI que calcula os escores de um conjunto de pares;
* ``hamming``  — casador vetorizado, equivalente a ``iris.HammingDistanceMatcher``;
* ``latency``  — latência por verificação e tamanho do template;
* ``codes``    — leitura de ``codes.npz``, caminhos e relatório de falhas.

Scripts AUTÔNOMOS, executados com o interpretador de ``.venv-openiris`` (Python
3.10 + open-iris) e que não importam o pacote ``irisauth``:

* ``openiris_extract.py``   — pipeline do open-iris sobre um manifesto (multiprocesso, retomável);
* ``openiris_latency.py``   — medição de latência em processo único;
* ``openiris_reference.py`` — distâncias do casador oficial, para validar ``hamming``.

Detalhes, versões e decisões: ``docs/baseline_openiris.md``.
"""
